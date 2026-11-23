# Plan: the vendor-style MXFP4 loop in our template (256-K stages, 4-slot ring, one continuous fragment stream)

Goal: 16384^2 x 8192 is the largest gap (bf16 1.14 x, f32 1.2 x the vendor; per tile ~37 k cycles against the vendor's ~26 k: 17.5 - 19 against 13 - 14 cycles per WMMA, see section 9 of `docs/mxfp4-gemm-vendor-structure-map.md`). This document is the design for building the vendor's loop shape in
`TdmF4Body` / `Pipeline`, the evidence collected so far that argues for a staged approach, and the protocol obligations for the verifier.

## 1. Target structure (from the structure map)

* Stage = 256-K (ks 2: two 128-K sub-steps, 64 WMMAs per wave), ring of 4 slots, 2 tensor operations per wave per stage (A or B role), issued right after the stage's split barrier.
* One CONTINUOUS software-pipelined fragment stream: two static fragment sets (A: 2 x 4 blocks + 1 spare, B: 2 x 8 blocks, scales 2 x 8 registers); the 40 loads of sub-step s + 1 are spread (20 over WMMAs 0 .. 7, 20 over 16 .. 23 of sub-step s) and CROSS the stage boundary: the last sub-step of stage k loads the first sub-step of stage k + 1.
* Split workgroup barrier every 64 WMMAs: `s_wait_tensorcnt 2` (two stages still in flight), `s_barrier_signal -1`, 4 WMMAs, `s_barrier_wait`, 1 WMMA, the stage issue (2 tensor loads), the cluster barrier one wait per 1,024 K.
* Mode 2 (compiler's verified `s_wait_alu` plan), per-slot base VGPRs formed before the loop (`_static`), VGPR-window grouping (`_msbg`), pre-shuffled scales (`_sshuf_row1`).

## 2. LDS map (327,680 B)

| region | ks 2, padded rows (A / B row 144 B) | ks 2, pre3 tiles |
|---|---|---|
| A tile of a slot (256 rows x 128 K) | 36,864 | 32,768 |
| B tile of a slot | 36,864 | 32,768 |
| A / B scales of a slot (256 rows x 8 B each) | 2 x 2,048 | 2 x 2,048 |
| one slot | 77,824 | 69,632 |
| 4 slots | 311,296 (measured) | 278,528 |
| free | 16,384 | 49,152 |
| bf16 staging (4 waves x 2 halves x 17,408 B = 139,264 B) | aliases the A / B regions of TWO consumed slots (2 x 73,728 B = 147,456 B) | same (2 x 65,536 B = 131,072 B: the pad272 staging needs the padded slices: 139,264 B > 131,072: use the padded form) |

The epilogue therefore needs two dead slots: the persistent carry may keep at most 2 next-tile stages in flight during the epilogue (the steady loop keeps 3).

## 3. Per-64-WMMA schedule (one stage, vendor shape)

`[sub-step 0: WMMA 0 .. 31 on set X, loads of sub-step 1 (set Y) spread: items 0 .. 19 over WMMAs 0 .. 7, 20 .. 39 over 16 .. 23] [sub-step 1: WMMA 32 .. 63 on set Y, loads of the NEXT STAGE's sub-step 0 (set X) spread the same way, from slot (k + 1) mod 4] ... WMMA 58: s_wait_tensorcnt 2; s_barrier_signal -1 | WMMA 59 .. 62 | s_barrier_wait | WMMA 63 | tensor loads of stage k + 3 into slot (k - 1) mod 4 (both A and B roles) | next stage`

## 4. Protocol obligations (for the verifier)

(a) per-slot generation proofs for multicast reuse: slot s is rewritten by the multicast load of stage k + 4 only after every workgroup of the cluster passed the barrier that ends its reads of stage k (cluster-wide arrival, version = stage mod 4);
(b) landed-stage proof for a counted `s_wait_tensorcnt 2`: the stage read is older than the two youngest tensor operations on every path, the R - 1 stage carry across the tile boundary included;
(c) the split barrier inside the WMMA stream: BAR-COUNT alternation across roles, plus publication (the LDS reads of a slot done before the signal that lets the next load in);
(d) fragment carry across the stage boundary: the read of slot (k + 1) mod 4 belongs to generation k + 1 (its tensor wait and barrier precede it).
The ks 1 `xpipe` path of the template (`TdmF4Body::window`, `Pipeline` carry) declares (a), (b), (d) for 128-K stages in a 5-slot ring and passes the strict checks; the ks 2 generalisation changes the stage size and the fragment-carry period (two sub-steps), not the proof shape.

## 5. Evidence collected before building (node3 quiet, 4096^2 x 8192 one tile per CU, loop cycles per 16 x 512 K, wave 0)

| form | loop cycles | per 512 K |
|---|---|---|
| shipped 512-K, 2 slots, split, mode 0 | 40.5 k | 2.53 k |
| 256-K, 4 slots, relax, burst loads, mode 0 | 41.9 k | 2.62 k |
| same + static + spread + split + mode 2 + msbg | 48.1 k | 3.0 k |
| same + timing-only bubble removal (carry of the first fragment set) | 45.8 k | 2.86 k |
| 128-K stages (ks 1), 5 slots, `xpipe2` (cross-window fragment carry, split barrier hidden under the first group), pre-shuffled scales, mode 2 + msbg | 56.1 k | 3.5 k |
| the persistent production loop (512-K, window kernel) | - | ~1.9 - 2.1 k |
| vendor | - | ~1.7 k (13 cycles per WMMA all-in) |

Every 64- / 32-WMMA window form we can build today is SLOWER than the 512-K window, and the nearest existing implementation of the vendor's pipeline (`xpipe2`, ks 1) is 2 x off the vendor. The generalisation to ks 2 + persistent carry + window features is a multi-day change whose expected outcome from these data is 2.5 - 3.0 k per 512 K, not 1.7 k: something in the vendor's loop that we have not identified carries the difference.

## 6. Recommendation and estimate

1. Do NOT start with the full build: take the replica ladder's rung results first (kernel-opt releases one property of the byte-identical replica at a time to our compiler: registers / order / coalescer): the property that moves the replica from 1.0 x to 1.4 - 1.5 x is the one the template must reproduce, and it can be found in days, not by trial in the template.
2. If the ladder shows the cross-stage fragment stream + counted tensor wait is the property, the build is: generalise `xpipe` (ks 1 only today) to ks 2: `window` for two sub-steps with the next-stage loads in the last sub-step (the code path of `load_next` exists), static per-slot bases (the xpipe assert on dynamic slots goes), persistent carry of R - 1 = 2 stages (`Pipeline` multi-stage carry exists for the ks 1 R = 4 kernel), the bf16 staging on two consumed slots. Estimate 4 - 6 days including the protocol work with backend; the expected gain if the vendor's 13 cycles per WMMA is reached: 37 k -> 28 k cycles per tile (-25 %), wall time ~ -12 .. -15 % (the part would reach its power cap like the vendor and throttle).
3. Probability that the template reaches the vendor's cycles without knowing which property carries it: low (~20 %) given section 5.

## 7. The vendor loop skeleton (kernel-opt's extraction from the replica; positions = WMMA index inside a 64-WMMA K-step; counts only)

* One back edge = 4 K-steps = 256 WMMAs per wave (1,024 K), the ring unrolled by 4 with an early-exit branch after every step; each unrolled step uses its OWN address VGPRs (same offsets in every step): 15 - 16 loads per base per back edge.
* Per K-step: `s_wait_dscnt` 0x8 @0, 0x14 @8, 0x8 @16, 0x14 @24 (one counted wait per 8 WMMAs, never 0 inside the compute); **@32: `s_wait_dscnt 0` + `s_wait_tensorcnt 2` + `s_barrier_signal -1` (mid-step)**; 4 WMMAs; @36 `s_barrier_wait -1`; **@37 the step's single `tensor_load_to_lds` (ONE TDM per wave per K-step)**; @56 - 60 the scalar loop control; @64 the exit test. The TDM of a step goes out right after the workgroup barrier that proves every wave has read the slot being overwritten; `tensorcnt 2` = two further stages in flight (ring depth 4: one being read, one landing, two in flight).
* **Cluster barrier: one signal (one wave) @192 and one wait @256 per 4 steps**: slot reuse is guarded per 4 stages, not per stage.
* Loads per step: 32 `ds_load_b128` (A 16 + B 16) + 8 `ds_load_b32` per wave (0.5 b128 + 0.125 b32 per WMMA); inside a step the next batch (6 + 6 + 4 b128) is issued between WMMA pairs (W L L W L L W ...), followed by 8 WMMAs without loads after each 0x14 wait.
* Accumulator order: a serpentine over 8 D blocks (each A fragment reused 4 x, each B 2 x in a row), against our i-major order (A reused 8 x, B once).
* Open: the per-step TDM descriptors (which matrix each role loads, the multicast mask) and the persistent carry at the tile boundary (4 TDMs with a barrier each before the jump back into the loop).

Differences to our template that the generalisation must carry: (1) the synchronisation (landing wait, workgroup barrier, stage issue) sits in the MIDDLE of the step, with the next stage's first fragments loaded after it (the xpipe ks 1 window puts the wait / signal at the window start and loads the next fragments before the first WMMA group); (2) one TDM per wave per step; (3) the cluster barrier per 4 stages (1,024 K) with 4 unrolled steps and per-step address registers; (4) counted `dscnt` every 8 WMMAs; (5) the serpentine WMMA order. Each is a template knob except (3): the multicast slot-reuse proof over a 4-stage cluster generation is the new protocol work for backend.

## 8. Result of the timing-first build (node3 quiet, 2026-11-23): `vloop`, non-persistent 4 x 4 cluster

`TdmF4Body::vloop` (exp name `exp_gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_static_vloop[_mode2][_msbg]_sshuf_row1[_stamps]`) authors the vendor's loop skeleton directly (no `Pipeline`): ks 2, a 4-slot ring unrolled by 4 with static per-slot bases, the two fragment sets carried across steps (loads of sub-step 1 spread over WMMAs 0 .. 23, the next stage's sub-step 0 loaded after the mid-step synchronisation), per step `wait_dscnt 0` + `s_wait_tensorcnt 4` (2 stages in flight) + the workgroup barrier split around 4 WMMAs + the step's stage issue (stage k + 4 into slot k % 4) right after it, ONE cluster barrier (pacing) per back edge of 4 steps. **The strict verifier accepts it** (tile protocol, BAR-COUNT, multicast request model: per-workgroup slot reuse), with two trusted facts (the clamped stage index / key range and K >= 1024, a multiple of 1024). **Bit-exact** at 1024^2 x 2048, 2048^2 x 2048, 4096^2 x 1024 / 4096 / 8192, 3072^2 x 6144.

Loop cycles over 16 x 512 K at 4096^2 x 8192 (one tile per CU, wave 0): **mode 2: 28.7 - 28.8 k = 1.80 k per 512 K (14.1 cycles per WMMA)**; mode 0: 62.5 k (3.9 k per 512 K); mode 2 + msbg 31.4 k; the shipped structure measured before: 40.5 k (2.53 k, mode 0, natural scales; ~2.0 k with the shipped sshuf kernel). Mode 2 is essential: the same schedule in mode 0 is 2.2 x slower. Wall time of the non-persistent kernel (f32, min of 8): 4096^2 x 2048 11.66 vs shipped M4-S 10.87 us, x 4096 15.83 vs 15.35, x 8192 26.96 vs 27.16, 3072^2 x 8192 21.57 vs 22.03 (vendor bf16: 8.58 / 12.70 / 21.55 / 16.35): the loop gain (~3 k cycles of ~45 k) is offset by the prologue of four stages and the f32 epilogue (9.9 k cycles against the vendor's ~4 k) and by a lower achieved clock (1.57 against 1.65 GHz). The non-loop part (prologue 3.7 k + epilogue 9.9 k) is now the lever; the persistent form must carry stages across tiles and overlap the epilogue (the 4-slot ring leaves no dead slot: the next tile's first two stages are carried, the epilogue stages into slots 2 and 3, stages 2 and 3 of the next tile are issued once its stores have read the staging).

## 9. The persistent vloop (node3 quiet, 2026-11-23): bit-exact, strict-clean, and an instruction-cache wall

* **`_persist ... _vcarry`** (exp `exp_..._ks2_s4_epit_roles_c4x4_lock_bf16_cw128_pad272_persist_static_vloop_vcarry_mode2_sshuf_row1`): the tile loop around the vendor-shaped loop with the 2-stage carry and the pad272 bf16 staging over slots 2 and 3. To satisfy the tile protocol (no runtime `if` inside a loop, one prologue / carry `if` per carried stage, carried versions = prologue's + constant) the K loop is split in THREE straight-line / loop sections: the special first edge (refills the ring behind the carried stages and the stores: `tensorcnt` 1 / 0 / 0 waits, stage 2 and 3 issued in steps 0 and 1, stages 4 - 6 in step 2), the steady edges 1 .. nb - 2 (a loop), the last edge (carries the next tile's stages 0 and 1 in its steps 0 and 1, nothing in steps 2 and 3, `tensorcnt 2` in step 3, no next-stage fragment loads in step 3). **The strict verifier accepts it; bit-exact at 2048 x 1024 x 3072 / 4096 (2 tiles per workgroup), 4096 x 1024 x 4096 (4 tiles), 4096^2 x 4096, 8192^2 x 4096 / 8192, 16384^2 x 4096 (full persistent grid).**
* **But it is 2 x SLOWER than the shipped persistent kernel** (8192^3 190 vs 92 us; 16384^2 x 8192 753 vs 390): per tile ~47 us (1 / 2 / 4 tiles per workgroup at N = 4096, K = 8192: 49.6 / 96.6 / 189.7 us; K = 4096: 38.4 / 73.7 / 145.8): a fixed ~27 us per tile on top of ~2.8 us per 1,024 K. **Cause: instruction fetch.** The kernel is 13,414 instructions (two role arms of ~6.7 k: prologue, THREE copies of the 1,260-instruction edge, the pad272 epilogue): ~100 KiB of code against a 64 KiB-class instruction cache: the once-per-tile special and last edges and the epilogue are fetched cold every tile. **The same loop WITHOUT the carry (`_vnocarry`: persistent tiles, prologue of 4 stages per tile, one steady loop, wait_tensor(0) after the epilogue; 6,200 instructions) is bit-exact and equals the shipped kernel: 1 / 2 / 4 tiles per workgroup at K = 8192: 28.69 / 49.33 / 96.88 us against 28.85 / 48.74 / 91.79 (K = 4096: 18.72 vs 18.70, 54.77 vs 49.77 at 4 tiles)**: the loop gain (1.80 k vs ~2.0 k cycles per 512 K) is spent on the non-overlapped tile boundary (~7.5 k cycles: 4-stage prologue, staging, store tail).
* **Instruction budget of one edge (256 WMMAs):** ours 1,260 (352 `ds_load`, 374 `s_set_vgpr_msb`, 176 VALU, 174 SALU, 177 waits; with `msbg` 110 switches / 1,000 instructions), the vendor's 762. The VALU are the loop-control and stage-key arithmetic of the (VGPR) loop counter; the vendor keeps them scalar.
* **Next levers (not built):** (1) scalarise the loop counter / stage keys (`read_first_lane`) and group by VGPR window: ~1,260 -> ~800 instructions per edge, ~8 k instructions in the persistent kernel; (2) share the two role arms' common code (the arms differ in the stage issue and the staging slices only); (3) the carry-lite form (stages 0 and 1 issued right after the last edge, stages 2 and 3 after a full store wait: one loop copy, no special edge; gain ~2 k cycles per tile from the overlapped landing of stages 0 and 1).

### 9.1 Code-size trims and where the persistent vloop's time goes (node3, 2026-11-23)

Trims in the template (all variants): the fragment sets of the next step are carried as SSA values inside an edge (the loop-carried variables only at the edge boundary: 96 `v_dual_mov` + 36 `v_mov` per edge gone), a stage issue builds only the descriptors its role issues (SALU per edge 174 -> 102); per edge 1,448 -> ~1,100 instructions (`msbg`: 378 -> ~110 vgpr-window switches: ~850). Persistent `_vcarry` kernel: 13,414 -> 11,614 -> 10,172 instructions (with `msbg`); bit-exact at every shape checked; 8192^3 189 -> 181 -> 165 us (shipped 92), 1 / 2 / 4 tiles per workgroup at K = 8192: 42.7 / 82.8 / 163 us (shipped 28.7 / 48.7 / 91.8). **Stamps (loop cycles, wave 0, 1 tile per workgroup) against K: `_vcarry` 42.6 k (K = 3072), 51.6 k (4096), 69.7 k (8192), 106.0 k (16384): a slope of 4.5 k cycles per steady edge and a fixed ~34 k cycles for the special and the last edge; `_vnocarry` 11.4 k, 14.9 k, 29.1 k, 57.6 k: slope 3.56 k per edge, no fixed part.** The once-per-tile peeled edges cost ~17 k cycles each against 3.6 k for a steady edge: a cold instruction fetch of ~1,000 instructions per edge (plus the refill stalls of the special edge, ~4 k at most) fits; the steady edge is also 27 % slower than in the carry-less kernel (a shared-cache effect of the larger program). An in-loop `s_prefetch_inst` of the once-per-tile code (and the kernel-start `ring.iprefetch` form in this kernel) is refused by `GV-1250-PREFETCH-BOUNDS` ("the window is not provably inside the code: its soffset is not a constant of the same block"): the zero soffset of the prefetch is a hoisted / shared constant in these blocks.