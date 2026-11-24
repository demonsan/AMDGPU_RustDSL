# MXFP4 GEMM (gfx1250): design for the vendor's loop structure (cross-stage fragment pipeline, 128-K ring, dedicated bf16 staging)

Status: design only (2026-11-22). It follows from the measurements in [`mxfp4-gemm-gfx1250-plan.md`](mxfp4-gemm-gfx1250-plan.md) ("Consolidated state", the deep-ring study)
and from the static structure of the vendor code object (`tools/vendor_struct.py`, counts only). Decision input: the numbers of section 2; the decision itself is open.

## 1. What the vendor kernel does (static counts + timing on node C / node B)

| property | vendor `f4gemm_bf16_mxfp4_BpreShuffle_256x256_4x4_ps` | ours (PCC-S) |
|---|---|---|
| workgroup | 128 threads = 4 waves, 1 WG per CU, 1,024 VGPRs, 106 SGPRs | same |
| LDS (descriptor) | 327,680 B (the whole CU) | 294,912 B |
| stage / barrier granularity | one 128-K sub-step: `s_barrier_wait` every **32 WMMAs** | one 512-K window (128 WMMAs) |
| tensor ops per stage | 1 per wave, `s_wait_tensorcnt 2` (two stages outstanding), issued right after the barrier | 2 per wave, issued at the window start, drained with `wait_tensor(0)` |
| fragment reads | groups of **20 `ds_load` (16 b128 + 4 b32) between runs of 8 WMMAs**, continuing ACROSS the stage barrier | bursts of 40 - 80 loads at each sub-step start inside a window; the pipeline restarts at every window |
| barrier | split: `s_barrier_signal` early, `s_barrier_wait` ~25 instructions later | one full workgroup barrier + one cluster lock wait per window (355 cycles measured) |
| output | bf16, ~150 KiB of LDS left for staging (170 KiB ring of 5 x 34 KiB stages) | f32; slot 1 of the ring is the staging area |
| per 512-K iteration, all-in (node C, 8192^3) | **70.86 us / 64 = 1.107 us = ~2.0 - 2.2 k cycles** (incl. prologue / epilogue / transitions) | 2,116 cycles loop only + ~12 k cycles per tile outside the loop |

Per 8192-K tile at the same clock the vendor needs ~32 - 35 k cycles, we need 41 - 46 k: **the vendor's loop is not faster than ours (2.0 - 2.2 k against 2.12 k per 512 K); it hides the prologue and the epilogue (7 - 14 k cycles per tile)**,
which needs the LDS room of a small-stage ring.

## 2. Measurements that bound the design (node C, stamped, cycles per window)

| variant (M kernel, 4 x 4 cluster) | window | wait | barrier | total per window | per 512 K | loop of an 8192^3 tile |
|---|---:|---:|---:|---:|---:|---:|
| ks4 x 2 slots (shipped) | 1,673 | 11 | 355 | 2,116 | 2,116 | 33.7 k |
| ks2 x 3, lock | 970 | 610 | 269 | 1,925 | 3,850 | 60.9 k |
| ks2 x 3, relax | 972 | 11 | 261 | 1,320 | 2,640 | 42.1 k |
| ks2 x 3, relax + split | 1,034 | 11 - 27 | 133 - 192 | 1,254 - 1,328 | 2,510 - 2,660 | 39.9 - 42.2 k |
| ks2 x 4, relax + split | 1,042 | 11 | 133 | 1,262 | 2,520 | 40.2 k |
| ks1 x 5, lock | 1,152 | 360 | 269 | 1,857 | 7,430 | 117.9 k |
| ks1 x 5, relax | 1,154 | 11 | 289 | 1,530 | 6,120 | 97.3 k |
| ks1 x 5, relax + split | 1,208 | 11 | 121 | 1,416 | 5,660 | 90.0 k |
| ks1 x 5, relax, **xpipe** (M1, first form: barrier at the window start) | - | - | - | 2,290 | 9,160 | 149 k |
| ks1 x 5, relax, **xpipe, lagged rendezvous** (signal at the window start, wait after the WMMAs) | - | - | - | 2,250 | 9,000 | 143.8 k |
| ks1 x 4, relax, **xpipe, lagged rendezvous** | - | - | - | 2,090 | 8,360 | 133.5 k |
| ks1 x 5, relax + split, **nowin** (no WMMA, no fragment loads: ingest + sync only), row-major scales | 1,209 | 11 | 121 | 1,417 | 5,670 | 90.0 k (= the full kernel) |
| same + shuffled scales (`_sshuf`) | 925 | 11 | 134 | 1,147 | 4,590 | 72.9 k (= the full kernel) |
| same + shuffled scales + pre-shuffled A / B (`_sshuf_pre3`) | 685 | 11 | 120 | 894 | 3,580 | 57.0 k |
| ks1 x 5, relax, **xpipe2** (two static fragment sets, copy-free) + `_sshuf` | - | - | - | 934 | 3,740 | 59.8 k |
| ks1 x 5, relax, **xpipe2 + `_sshuf` + `_pre3`** | - | - | - | **731** | **2,930** | **46.8 k** |
| ks1 x 4, relax, xpipe2 + `_sshuf` + `_pre3` | - | - | - | 820 | 3,280 | 52.5 k |

Reading: ring depth alone changes nothing (the lock path drains everything); `relax` (depth - 2 stages stay in flight) removes the tensor wait; `split` halves the barrier; but the **window of a one- or two-sub-step stage costs
1.0 - 1.2 k cycles instead of 0.42 k per sub-step** because the software pipeline of the fragment loads restarts at every stage boundary (loads after the barrier, first WMMA operands exposed). Consequence: smaller stages in the
present template are 20 % (ks2) to 170 % (ks1) slower per K. A smaller-stage ring is only worth building together with the cross-stage fragment pipeline of section 3.

## 3. Target structure

### 3.1 Loop (per wave, 4 x 8 WMMA blocks per sub-step of 128 K, 32 WMMAs)

```
state: fragments of sub-step s in registers (A 4 x 16 + B 8 x 8 VGPRs = 128), the loads of sub-step s + 1 partly issued
for s = 0 .. nsteps-1:                       # one iteration = one 128-K sub-step = one stage
    group g = 0..3 (8 WMMAs each):
        issue the 20 ds_loads of group g of sub-step s+1   # 16 b128 fragment pieces + 4 b32 scales (into the second fragment set)
        8 WMMAs of group g of sub-step s
    at group 1:  s_wait_tensorcnt(2); s_barrier_signal         # stage s+1 landed (own); every wave of the WG has issued its reads of sub-step s - 1
    at group 3:  s_barrier_wait; tensor_load stage s + R       # the slot of stage s - 1 is free in every peer once the cluster wait returns
```

* Register budget: 512 accumulators + 2 fragment sets x (128 + ~12 scales) = ~800 of 1,024. The second set is the "next sub-step" set: the template's `Frags` already has one prefetched set (`load(b, s + 1)`); the new part is that it
  is carried across the window boundary (the loop state of the pipeline gains two `Frags`).
* WMMA operand order: A reused across the 8 j blocks (i outer) as today; groups = one i block (8 WMMAs) so a group needs the 4 A fragments of one i and all 8 B fragments: loads of group g of s + 1 interleave with the WMMAs of group g of s.
* No `s_wait_dscnt` inside a group; one before the group whose fragments it feeds (mode 2 places it).

### 3.2 LDS map (327,680 B)

| region | bytes | |
|---|---:|---|
| ring: R = 4 stages x (A 256 x 64 + B 256 x 64 + scales 2 x 1,024) | 4 x 34,816 = 139,264 | pre-shuffled A / B (`pre3`): no padding, conflict-free fragment reads; shuffled scales |
| bf16 staging: 4 waves x 128 x 128 x 2 B | 131,072 | one region, written once per tile, drained by the tensor stores while the next tile runs |
| free | ~57 k | |

(R = 5 stages = 174 k leaves 126 k for staging: just short of 128 KiB; R = 4 is the design point, which keeps `wait_tensorcnt 2` + 1 issue slack.)

### 3.3 Barrier / cluster protocol per stage

* Stage s + R is issued after the barrier that follows the last read of the slot of stage s + R - 4... i.e. `slots - 2` stages stay in flight (the `relax` of the experiment).
* Cluster rendezvous: one `s_barrier_signal -3` per stage by the leader wave after the workgroup barrier; the wait (`-3`) is placed ~25 instructions later (split). Peers drift by at most `slots - 2` stages: the multicast of stage s + R
  into a peer's slot is safe once the peer's signal for stage s - 1 has been seen (needs the proof of section 5).
* Tile start: the first R - 1 stages of the next tile are issued during the last R - 1 sub-steps of the current tile (carry of R - 1 stages, today 1).

### 3.4 Epilogue (bf16)

* 256 `v_cvt_pk_bf16_f32` + 64 `ds_store_b128` per wave into the staging region (swap + pre-shuffled B give 16 contiguous columns per lane; the measured 64-column chunk layout, 4 x 4 B bank groups), ~1.2 - 2.3 k cycles;
* 2 tensor stores per wave from the staging region (`wait_tensor` is NOT issued before the next tile's first stage: the stores only read the staging region and write global memory);
* the staging region is reused only after the previous tile's stores have read it (one `wait_tensor(2 loads in flight)` per tile, a full tile later).

For f32 output the region would have to be 256 KiB: not supported by this design (the f32 kernel keeps the shipped structure).

## 4. Estimate (cycles per 8192-K tile, node C clock 1.8 GHz)

| part | today (PCC-S) | design |
|---|---:|---:|
| loop (16 x 4 sub-steps) | 33.7 k | 31 - 34 k (barrier 4 x ~100 + pipeline across stages; parity is the target, a loss is the risk) |
| prologue | 2.1 k (carried: ~0.3 k) | ~0.3 k (R - 1 stages carried) |
| epilogue exposed | 6 - 10 k | ~1.5 - 2.5 k (staging only) |
| tile transition | ~1 k | ~0.5 k |
| **total** | **41 - 46 k** | **34 - 38 k** (vendor 32 - 35 k) |

= PCC-S bf16 8192^3: ~91 us -> ~78 - 84 us on node C (vendor 71 us), 1.28 x -> 1.1 - 1.18 x. The same shape on node B: 100.9 -> ~88 us. One-tile-per-CU shapes: the prologue is not carried (it is the first tile): gain from the shorter
epilogue only (~ -1 .. -2 us of 6 - 10).

## 5. Protocol / backend pieces (`amdgpu-tile` GV-TILE-*, `amdgpu-stage::Pipeline`, check.rs)

1. **R-slot ring with static slots in a carried loop:** `Pipeline::iter_static` runs pairs (slots 0 / 1); generalise to R static slots per loop pass (R windows peeled per pass; K a multiple of R sub-steps x 128).
2. **GV-TILE-CARRY with R - 1 carried stages:** today one carried stage (`persistent_tile_carry`); the verifier must treat the first R - 1 stages of the next tile as in flight at the loop's back edge, with their ring slots owned by the carry,
   and require the loop's consumer events of the previous tile to be complete for those slots.
3. **Per-stage cluster rendezvous proof:** GV-1250 multicast rules assume one barrier generation per window; with a split barrier and `slots - 2` stages in flight the rule "a multicast writes a slot only after every peer's signal for the
   previous reader generation" needs generation counters per slot (or a bound on drift derived from the signal / wait counts).
4. **Staging region as a private region over a dedicated LDS range** (`LdsPlan::private`) with produce / consume markers per tile and a cross-iteration obligation: the consume (tensor store reading the region) of tile t must complete before
   the produce of tile t + 1 (one `wait_tensor` of exactly the stores): a new "carried store" notion next to the carried loads (also needed for the `dov` drain overlap that was measured slower for other reasons).
5. **`wait_tensor(n)` count model:** stages (1 op per wave) and stores (2 per wave) interleave in one in-order counter: the verifier must derive `n` from the issue order (today hand counted).
6. **Mode 2 (`s_wait_alu` / `s_wait_dscnt` placement) in the new schedule** (backend): no `v_add` between a WMMA and the loads of the next group (the precomputed static slot bases of `_static` already remove them).

## 6. Milestones (each with an exit criterion; all measured on node C with stamps, 1 WG / 1 cluster first)

| # | milestone | exit criterion | est. |
|---|---|---|---|
| M1 | cross-stage fragment pipeline on the existing ks1 experiment kernel (`exp_..._ks1_s5_..._relax_split`): the loads of the next sub-step`s first group are issued before the stage barrier and the group-of-8 schedule continues across it (the second fragment set is carried in the window loop state) | per-window cycles of ks1 x 5 relax + split fall from 1,416 to <= 600 (the 418 + barrier target); loop of an 8192^3 tile <= 38 k | 3 days |
| M2 | 4-slot ks1 ring with `pre3` layout, `relax` + `split`, persistent + carry (R - 1 = 3 carried stages) with the protocol pieces 1 - 3 | f32 output PCC-S parity: <= 91 us at 8192^3 on node C with the epilogue still in the ring (no gain expected, proves the loop) | 4 days (+ backend: pieces 1 - 3) |
| M3 | dedicated bf16 staging region + overlapped epilogue (pieces 4 - 5) | 8192^3 bf16 <= 84 us on node C (-8 % vs PCC-S f32 91) | 3 days |
| M4 | dispatch rows (`choose_bf16_shuffled`: multi-tile shapes), launch contract, docs | paired table vs vendor on node C and node B | 1 day |

**M1 CORRECTION (same day, after the ablation): the stop above was premature.** The `nowin` variants (no WMMA, no fragment loads) have exactly the loop time of the full kernels: the ks1 ring was INGEST-bound, not scheduling-bound. A 128-K stage of the row-major layouts is 256 four-byte scale rows (x 2) + 256 sixty-four-byte rows (x 2): ~1,000 tiny TDM row requests per stage per workgroup. With the vendor's layouts (aiter shuffled scales, contiguous 128-byte lines; A / B in 16 x 16-byte tiles with 1 KiB TDM rows, `pre3`) the window falls from 2,200 to 934 (sshuf) to **731 cycles (xpipe2 + sshuf + pre3: two static fragment sets, no copies, bit-exact)**, i.e. 2.9 k per 512 K against the shipped ks4 loop's 2.12 k (+38 %), with NO scheduler pass yet. The weave (backend) now has a meaningful target: `exp_..._ks1_s5_..._relax_xpipe2_sshuf_pre3`; the target of <= 600 per window stays. Everything below the next paragraph describes the first, row-major-layout measurements.

**M2a result (node A, 2026-11-22): the persistent R = 4 ks1 carry kernel works and is bit-exact, but its per-tile cycles are 45 % ABOVE PCC-S: STOP (the stop criterion was a net gain of more than 3 %).** Kernel `exp_..._ks1_s4_epit_roles_c4x4_lock_relax_xpipe2_sshuf_pre3_persist_bf16_rcarry[_cw64]` (host `OUT_BF16=1 BPRESHUF=4 SCALE_SHUF=1 CLUSTER=4,4`; BPRESHUF=4 = B rows 3 / 4 exchanged then A and B in 16 x 16-byte tiles): passes of 4 windows with static slots and parity, the last 4 windows peeled with the next tile's stages 0 .. 2 carried (both arms of the carry `if` issue the stage: the clamped dummy of the last tile keeps the tensor-op counts the windows wait on path independent), the bf16 epilogue into a dedicated 128 KiB region with `wait_tensor(2 (R - 1))` at its start and no wait at its end; strict protocol clean (trusted: `persistent_tile_overlap_stores`, `persistent_tile_carry_stages(3)` declaration, roles trip match; no `tile_trust_periodic`); one cluster (16 workgroups) first launch and every checked shape bit-exact (`bad = 0`: 1024^2 x 1024 / 2048, 2048^2 x 2048, 4096 x 2048 x 2048, 4096^2 x 1024, 4096^3, 8192^3). **Time (node A, medians, us):** 4096^3 vendor 12.2 / PCC-S f32 15.5 / single-tile bf16 M-S 13.7 / **rcarry 17.7 (cw64 16.8)**; 8192^2 x 4096 vendor 49.1 / PCC-S 58.1 / rcarry 84.9 (83.8); **8192^3 vendor 85.0 / PCC-S 103.7 / rcarry 155.5 (cw64 154.1)**. Per-tile stamps (8192^3, 1.84 GHz): **68 k cycles per tile** (gap between tiles ~1 k) against PCC-S ~47 k (103.7 us / 4 tiles). Ablations of the same kernel (8192^3): no fragment loads 139 us, no loads and no WMMAs (stage ingest + synchronisation + epilogue only) **119.7 us — already more than the whole PCC-S kernel**; the non-persistent f32 xpipe2 kernel on this node takes 135 - 142 us. The ks1 floor measured on node C (~400 cycles per window) is ~700 cycles per window here: the 128-K stage ingest and synchronisation of the whole cluster grid cost more than the shipped 512-K ring's, so no schedule of the window can bring the persistent form below PCC-S on this node. `sweave` + `ifskip` could not be applied to the persistent kernel (out of SGPRs: the persistent tile loop's scalars + the scheduler). **The design is closed: the vendor-structure line (ks1 ring + cross-stage pipeline + hidden bf16 epilogue) is not a win on node A / node B-class nodes; PCC-S (512-K ring) and the bf16 single-tile kernel stay.**

**Window floor split and the weave (node C, 8192^3 stamped, cycles per 128-K window, `..._ks1_s5_..._xpipe2_sshuf_pre3`; all bit-exact except the timing-only ablations):** authored with a full `s_barrier` 731; with the workgroup barrier split and hidden under the first WMMA group (`s_barrier_signal -1`, 8 WMMAs, `s_barrier_wait -1`, leader `s_barrier_signal -3`, 24 WMMAs + 44 loads, `s_barrier_wait -3`) **681**; backend's `sweave` grouping of the 44 loads between the WMMA groups (`AMDC_SCHED=1 AMDC_SCHED_OPTS=sweave=44/32`) 655 - 665 (20/8: 670). Ablations: sync + ingest only (no WMMAs, no fragment loads) **386 - 408**; + WMMAs 479 - 506; + the fragment loads 681 (the ~190 cycles the 32 WMMAs cannot hide: 64 KiB of fragment reads per workgroup per window); issuing the loads before WMMA group 0 is worse (726). Expected floor of this instruction mix: 600 - 650.

**LDS sizing for the overlapped bf16 epilogue (ks1, pre3, shuffled scales):** a stage slot is A 16 KiB + B 16 KiB + A / B scales 1 KiB each = 34 KiB; R = 5 slots 170 KiB, R = 4 slots 136 KiB; the 256 x 256 bf16 tile is 128 KiB: **R = 5 + staging = 298 KiB of the 320 KiB (22 KiB spare), R = 4 + staging = 264 KiB (56 KiB spare)** — both fit; the shipped f32 tile (256 KiB) does not, so the overlap exists for bf16 output only (the present ks1 experiment kernels still reserve the 256 KiB f32 staging inside the dead ring).

**M1 result with the row-major layouts (node C, 2026-11-22): STOP (superseded by the correction above).** The cross-stage fragment pipeline was built on the ks1 experiment kernels (`exp_..._ks1_s<N>_epit_roles_c4x4_lock_relax_xpipe`: the next window's fragments are loop-carried and read while the current window's WMMAs run; the stage landing wait + workgroup barrier + cluster rendezvous are taken at the window start, the lagged form signals at the start and waits after the WMMAs with the stage-1 rendezvous done once in window 0). It is strict-clean (no new protocol errors), 816 VGPRs, bit-exact (stage 0 and 4096^3, `bad = 0`), and **2,090 - 2,290 cycles per 128-K window (8,400 - 9,200 per 512 K) against the target <= 600 and the non-pipelined ks1 x 5 relax + split kernel at 1,416**: the carried fragments are copied at the end of every window (136 `v_mov` + per-load `s_wait_dscnt`, the loop variables cannot be loaded into directly while the WMMAs still read them), and the window then still contains the workgroup barrier, the tensor-count wait and the cluster handshake. Eliminating the copies needs two static fragment sets (a loop pass of two windows) — worth at most the copy cost (~300 - 500 cycles) — which leaves ~1.6 k - 1.8 k per window, nowhere near 600; the vendor's 128-K window is ~500 cycles because its barrier, tensor wait and fragment loads are issued inside the WMMA stream (groups of 8) with no workgroup barrier between the loads and the WMMAs that need them. Reproducing that needs the backend scheduler to interleave the barrier / tensor-count instructions into the WMMA stream (a software-pipelined window with the stage sync as a floating operation), not a template change. **The design stays on paper; M2 / M3 are not started.**

Stop criteria: M1 does not reach <= 800 cycles per window (the pipeline across the barrier does not remove the restart cost) -> stop, the structure cannot reach loop parity and nothing else of the design pays;
M2 loses more than 3 % against the shipped loop -> stop (the gain of M3 is at most ~12 %).

## 7. Cheaper alternatives already measured (do not repeat)

* ks2 x 3 slots + half-tile bf16 staging rounds: the ks2 loop is +19 - 25 % (section 2), more than the epilogue it could hide (2 - 4 k cycles).
* Drain overlap without a staging region (`dov`): +3.5 %; separate staging with the 512-K ring: no room (32 KiB free).
* bf16 output with the shipped ring: staging bank-conflict bound (7.3 - 8.9 k cycles), the bf16 kernel only wins with one tile per CU.
