# Structure map: the vendor `f4gemm` 256 x 256 persistent kernel against our PCC-S

Static comparison for designing the replica ladder (one property of the vendor kernel released at a time to our compiler). Counts and classes only, produced by
`tools/vendor_map.py` on `llvm-objdump -d --mcpu=gfx1250` listings (the listings themselves stay on the node: nothing of the vendor's instruction stream is copied here).
Kernels: the vendor `f4gemm_bf16_mxfp4_BpreShuffle_256x256_4x4_ps.co`; ours `gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry_sshuf_row1`
(PCC-S, f32 output) and its bf16 sibling `..._persist_carry_bf16_cw128_diag_sshuf_row1`. Both are 4 waves (128 threads), 1,024 VGPRs, one workgroup per CU, 4 x 4 clusters;
every wave owns a 128 x 128 output block = 32 WMMAs (`v_wmma_scale_f32_32x16x128_f4`) per 128-K sub-step. Timing facts for the same kernels: PCC-S loop ~2.12 k cycles per
512-K window (LDS-bandwidth-bound: 262 KiB of fragment reads + 147 KiB of stage writes per window), vendor all-in ~85 us at 8192^3 against our 95 us (bf16) / 100 us (f32).

## 1. What one K-loop iteration is

| | vendor | PCC-S |
|---|---|---|
| WMMAs per loop iteration (per wave) | 256 (= 1,024-K, eight 128-K sub-steps) | 256 (= two 512-K windows) |
| stage size (K per ring slot) | **256-K**: a workgroup barrier every **64 WMMAs** | 512-K: a barrier pair every 128 WMMAs |
| stages (tensor-load pairs) per iteration | 4 (2 tensor ops per wave per stage, issued right after the barrier wait) | 2 (2 per wave per window, issued after the barrier pair, before the load burst) |
| cluster barrier | **one wait per 1,024-K iteration** (plus the signal in the stream) | one signal + wait per 512-K window |
| LDS | 327,680 B (all of it) | 294,912 B |
| loop instructions per iteration | **762** | 871 |
| classes per iteration | ds_load 320 (256 b128 + 64 b32), s_wait 24, barrier 9, s_set_vgpr_msb 68, SALU 68, VALU 4 | ds_load 320 (256 + 64), s_wait 43, barrier 12, s_set_vgpr_msb 110, SALU 107, VALU 8 |
| before / after the loop | 5,081 (with 512 WMMAs, 1,280 ds_loads, 256 `v_wmma_ld_scale_paired_b32`: the peeled pipeline fill) / 775 | 749 / ~4,450 (role arms and peeled windows duplicated) |

## 2. The order of operations in one stage (one 64-WMMA barrier interval, vendor)

`... D(0x14) | W (L L) W (L L) W (L x6) WW (L x6) WW (L x4) W | D | W x8 | D | the same 20 + 8 pattern for the second 128-K sub-step | D C(tensor 2) S(signal -1) | W x4 | B(wait -1) | W | T x2 (the next stage) | W (L L) ...`

* **Fragment loads are spread**: per 32-WMMA sub-step 40 loads in two bursts of 20, each burst interleaved with ~8 WMMAs (one load group every 1 - 2 WMMAs), followed by 8 WMMAs without loads;
  the wait counts are `s_wait_dscnt 0x14` (20 loads may stay in flight) and `0x8`: the loads of sub-step s + 1 are in flight while sub-step s computes. Per group of 8 WMMAs: [20, 0, 20, 0, 4, 16, 20, 0, ...] loads.
  Ours: bursts of 80 / 40 / 40 loads at the start of the sub-steps with no WMMA between them, waits at 0x2b .. 0x28 (all loads) and 0 before the barrier.
* **The workgroup barrier is split and hidden**: `s_wait_tensorcnt 2` (the next stage's landing; the following stage stays in flight), `s_barrier_signal -1`, **4 WMMAs**, `s_barrier_wait`, one more WMMA, then the 2 tensor loads of the stage after next.
  Ours: `s_wait_tensorcnt 0`, signal, wait, signal, wait, wait (cluster) back to back with no WMMA between them (the window's WMMAs are all finished), then the stage issue and the 80-load burst.
* Per 256 WMMAs: vendor 4 x (signal, wait) + 1 cluster wait; ours 4 x (signal, wait) + 2 x (cluster signal, wait).

## 3. Register file (physical VGPRs, resolved through `s_set_vgpr_msb`; four 256-register banks)

| | vendor | PCC-S |
|---|---|---|
| accumulators | 512 registers = 32 blocks of 16, **128 in each of the 4 banks** (v100 .. v227 within every bank) | 512, banks {1: 240, 2: 256, 3: 16} (concentrated in two banks) |
| A fragments | 9 blocks of 16 regs (4 per set x 2 sets + 1) = 144 regs | 8 blocks of 16 = 128 regs (2 sets) |
| B fragments | 16 blocks of 8 regs = 128 regs (2 sets) | 16 blocks of 8 = 128 regs (2 sets) |
| scales | 8 + 8 registers (`ds_load_b32` into 16 regs; two sets) | 9 + 11 registers |
| touched per bank | {208, 202, 202, 192} (balanced) | {32, 248, 256, 256} |
| `s_set_vgpr_msb` per iteration | 68 (0.27 per WMMA) | 110 (0.43 per WMMA) |
| WMMA operands | 6 vector operands (dst, A, B, C, scale A, scale B); the peeled code uses the `v_wmma_ld_scale_paired_b32` form (256 in the prologue, none in the loop) | 6 vector operands, same form |
| WMMA modifiers | `matrix_a_reuse` on 144 / 256, `matrix_b_reuse` on 80 / 256, `ROW1` on 128 / 256 | `matrix_a_reuse` 160 / 256, no b_reuse, `ROW1` 128 / 256 |

## 4. LDS reads

* Both: 256 `ds_load_b128` + 64 `ds_load_b32` per 256 WMMAs, i.e. 40 loads (32 + 8) per 128-K sub-step (A: 4 fragments x 4 pieces = 16, B: 8 x 2 = 16, scales 8).
* Addressing: vendor 16 distinct address registers for the b128 loads (per-stage bases) and 4 for the b32, immediate offsets up to 16,224 (b128, strides 32 / 512 / 416 / 256 / 160) and 7,040 (b32, stride 128);
  ours 2 address registers and offsets up to 30,688 (b128, strides 32 / 4,128) and 1,920 (b32, stride 128): a stage layout with padded rows (our 4,128 = 16 rows x 258 B) against the vendor's pre-shuffled tiles.

## 5. Epilogue (bf16 output)

| | vendor | ours (`_bf16_cw128_diag_sshuf_row1`) |
|---|---|---|
| after the loop | 775 instructions: **cvt 260, `ds_store_b128` 64**, VALU 48, SALU 351, barriers 5 | the epilogue is inside ~5,700 instructions of peeled windows + staging: **cvt 512, `ds_store` 128, VALU 2,278** |
| reading | the accumulator pairs go through `v_cvt_pk_bf16_f32` (~256) and straight into 64 b128 stores: no lane exchange, no permute | per-lane diagonal rotation + byte permutes (the conflict-free staging layout): ~6 x the VALU of the vendor's |

(The vendor output layout needs the operand-swapped WMMA mapping with B pre-shuffled; ours uses the same swap plus the diagonal staging.)

## 6. Candidate ladder steps (one property each; measured effect on the loop in the last column is what to verify)

1. **Register-file layout**: spread the accumulators over the four banks (128 per bank), keep fragments / scales in the other half of each bank: expect `s_set_vgpr_msb` 110 -> ~68 per 256 WMMAs and fewer SALU.
2. **Fragment-load spreading + wait counts**: two bursts of 20 loads interleaved with 8 WMMAs each; `s_wait_dscnt 0x14` / `0x8` instead of all-outstanding: the LDS-bound loop may gain only a few percent, but this is what the vendor's schedule looks like (backend's sweave `GL/GW` = 20 / 8 is the same shape).
3. **Split barrier hidden under 4 WMMAs, stage issue right after the wait**, per 256-K (or per 512-K) stage: our `xpipe` window does this for 128-K stages; at 512-K the window needs the sub-step structure.
4. **One cluster barrier per 1,024-K** instead of per 512-K (needs a 4-stage ring of 256-K stages or a deeper lag; the ring is 327,680 B in the vendor kernel).
5. **256-K stages** (vendor) vs 512-K (ours): 128 KiB less per stage in flight; the barrier count doubles but each is hidden under 4 WMMAs.
6. **WMMA reuse hints** (`matrix_b_reuse` on 80 / 256 in addition to `matrix_a_reuse`): `AMDC_WMMA_REUSE` alone was neutral on PCC; try with the new register layout.
7. **Epilogue**: `cvt_pk` + 64 `ds_store_b128` without lane permutes (needs the vendor's output mapping; saves ~1,800 VALU per tile of ~40 k cycles of which the VALU staging is ~2.1 - 2.7 k).
8. **Prologue**: the vendor peels the first stages (512 WMMAs + 256 scale-pair instructions before the loop) so the loop starts in steady state.
9. **Address registers**: 16 per-stage base registers with immediate offsets instead of 2 bases (frees SALU / VALU slots; our loop has ~40 more SALU per iteration).

Open points that the byte-identical replica should settle: what the vendor's tensor descriptors and stage ring look like (slots, per-slot layout, multicast masks), where the 256-K stage's scales live, and whether its stage issue uses
the same two tensor ops per wave as ours (2 per stage, per role).

## 7. Wait audit of our shipped loops (static, `tools/wait_audit.py`, 2026-11-23)

Question: do our loops carry the pattern that costs the vendor kernel +46 - 53 % under our wait plan (full drains `s_wait_dscnt 0` / `s_wait_kmcnt 0` / `s_wait_loadcnt 0` at loop heads and joins instead of counted waits at the consumers)? The audit simulates the counters over two iterations of every innermost WMMA loop of the shipped GEMM kernels (18 kernels, 28 loops incl. the duplicated role arms) and lists every full drain with what is in flight, plus a rough exposed-cycle estimate (remaining latency of the youngest outstanding operation: LDS 180, SMEM 250, global 700, tensor 2,000 cycles; WMMA 16 cycles).

* **No GEMM loop has a wait at its head** (none of the first 40 instructions), **no `s_wait_kmcnt` / `loadcnt` / `storecnt` drain anywhere in a GEMM loop** (those are prologue / epilogue code), and the fragment waits inside the windows are already counted (`s_wait_dscnt 0x2b .. 0x28` / `0x14` ... at the consumers, 4 per sub-step).
* **Exactly two full drains per window** (four per 256-WMMA PCC iteration): (1) `s_wait_dscnt 0` with ONE ds operation in flight (the last scale load, issued >= 25 WMMAs earlier): ~0 exposed cycles; (2) `s_wait_tensorcnt 0` with the window's two stage loads in flight, immediately before the `s_barrier_signal`: this is the landing wait of the next stage (a protocol requirement, nothing a counted wait can replace without a deeper ring); estimated exposure ~0 for the 256 x 256 kernels (the stage was issued ~2 k cycles earlier), ~570 - 600 cycles per 64-WMMA iteration for the 256 x 128 kernels and ~1,200 for the 128 x 128 kernel (windows too short for the TDM latency: ring depth, not the wait plan).
* **Skinny kernels:** 64 x 64 / 64 x 32 with a 2-slot ring: the same tensor landing wait before the barrier (est. 1.7 - 1.8 k cycles per 4 - 8-WMMA iteration: these loops are TDM-latency bound by design); 64 x 32 with the 4-slot lazy ring: no tensor drain, one `s_wait_dscnt 0` with 8 loads in flight that the next WMMAs consume (a counted wait would be identical, ~160 cycles of load latency).
* **Where the pattern IS present:** the MLA decode loops (`mla_g1250_qh16_ws*`, not GEMM): `s_wait_dscnt 0; s_wait_kmcnt 0` at the loop head (with an SMEM load in flight: ~250 cycles), and three `dscnt 0` drains with 2 - 4 loads in flight; ~670 - 690 estimated cycles per iteration of about 1,300 - 1,500 instructions.

So a precise wait pass buys ~0 cycles per iteration for our shipped GEMM loops (their waits are already counted and the only drains are protocol-required landing waits) and is of interest for the MLA kernels and for the vendor replica ladder.

## 8. The vendor-pattern window with scheduling mode 2 (node3 quiet, 2026-11-23, bit-exact `bad = 0` at 1024^2 / 2048^2 x 2048 before any timing)

Exp kernels `exp_..._c4x4_lock_persist_carry_sshuf_row1` + `_spread` (the 40 fragment loads of sub-step s + 1 issued BETWEEN the WMMAs of sub-step s: 20 over the first 8 WMMAs, 20 over WMMAs 16 .. 23, instead of one burst), `_split` (the cluster-barrier signal before the last sub-step's WMMAs, wait at the window end), `_mode2` (the compiler's verified relaxed scheduling mode 2: `SCHED_MODE` write in the prologue + the `s_wait_alu` waits of `check::mode2_plan`, `GV-1250-MODE2-WAIT`). 8192^3, min of 10 alternating reps, us: vendor 88.27; **PCC-S shipped (mode 0) 101.24; PCC-S + mode2 101.30**; spread (mode 0) 124.99 (+23 %: the mode-0 interlocks on every load / WMMA dependency); **spread + mode2 102.53; spread + split + mode2 100.53 (-0.7 %)**; 8192^2 x 4096: shipped 58.27, + mode2 60.32, spread + split + mode2 59.66 (+2.4 %). Per-tile cycles (stamps, wave 0): shipped 40.1 - 41.5 k; mode2 38.3 - 40.5 k; spread (mode 0) 57.4 - 59.8 k; **spread + split + mode2 35.3 - 36.8 k (-10.5 %)**. The cycle gain does NOT reach the clock: the achieved clock estimate falls with the cycles (shipped 1.62 - 1.66 GHz, mode2 1.58 - 1.59, spread + split + mode2 1.51 - 1.52): 4 tiles per CU x 36.5 k cycles at 1.52 GHz ~ 97 us against 4 x 40.8 k at 1.64 GHz ~ 99.5 us, i.e. a wall-time gain of 0 - 3 % depending on the shape (power-limited). The spread loop also issues 256 `s_set_vgpr_msb` per 256 WMMAs (the shipped loop 110, the vendor 68): the fragment / accumulator bank layout is the next thing to match.

### 8.1 Per-slot address registers and VGPR-window grouping (node3 quiet, bit-exact at 1024^2 / 2048^2 x 2048 before timing)

`_static` (per-slot A / B / scale base VGPRs formed before the loop: no address VALU in the window: loop VALU 8 -> 0) and `msbgroup` (lowering token `_msbg` / `AMDC_MSB_GROUP`: 256 -> ~94 `s_set_vgpr_msb` per iteration, 1,044 -> ~874 loop instructions) on `spread + split + mode2`. Paired min of 10, us: **f32 8192^3: shipped 101.32, spread+split+mode2 100.77, + static 99.09, + static + msbg 97.79 (-3.5 %), msbg only 98.84 (vendor 88.74); 8192^2 x 4096: shipped 58.28, spread+split+mode2 59.64, + static 59.51, + static + msbg 56.14 (-3.7 %), msbg only 56.81 (vendor 51.22). bf16 diag 8192^3: shipped 95.31, + static 93.94, + msbg 93.41 (-2.0 %; vendor 88.13); 8192^2 x 4096: shipped 52.29, + static 55.49, + msbg 50.85 (-2.8 %; vendor 51.61).** Per-tile cycles / est. clock (stamps): shipped 39.2 - 42.7 k at 1.62 - 1.72 GHz, static 34.7 - 36.7 k at 1.48 - 1.54, static + msbg 38.7 - 40.3 k at 1.61 - 1.72: the cycle count and the achieved clock trade against each other (power-limited), the wall time is what moves. The 37 `s_wait_alu` left in the loop are counted `va_vdst(4 .. 14)` waits between consecutive fragment loads (the new fragment registers were read by WMMAs issued a few instructions earlier), not address-VALU waits.

## 9. Why 16384^2 x 8192 is the largest gap (node3 quiet, 2026-11-23)

* **Clock / power (amd-smi, sustained >= 5 s, GPU 0):** the vendor kernel runs at the POWER CAP: GFX_CLK 1.22 - 1.28 GHz at 2.44 - 2.49 kW (cap 2.5 kW); ours (bf16 window kernel) at 1.54 GHz and 2.35 kW (not capped). So the "power-limited" reading of section 8 was wrong for our kernels: the achieved clock differs per kernel but we are below the cap. Per tile (K = 8192, 16 tiles per CU at 16384^2): vendor 21.2 us x 1.22 GHz = ~26 k cycles (13 - 14 cycles per WMMA all-in, i.e. at the WMMA peak), ours 24.4 us x 1.54 GHz = ~37.6 k (17.5 - 19 cycles per WMMA). **The gap is cycles, not clock**; the vendor would hit the cap and throttle, we do not.
* The earlier "the 512-K loop is LDS-bandwidth-bound at ~85 % of the LDS rate" is contradicted: the vendor moves the same LDS bytes per WMMA in ~28 % fewer cycles. Conflict-free contiguous fragment reads (`pre3` tiles, stride-512 ds_loads like the vendor's) in the spread + mode-2 window: 8192^3 97.83 (padded rows) vs 98.52 us, 16384^2 x 8192 411.64 vs 412.14 us: neutral.
* **Not a working-set / tile-order effect:** the same 4,096 tiles at K = 8192 with different aspect (16384^2: B 64 MB live, 65536 x 4096: B 16 MB live) take 390.4 / 391.9 / 392.1 us for ours (flat) while the vendor takes 339.6 / 353.7 / 356.6 (it benefits from the large-N layout, we do not care): an L2 swizzle of the persistent tile order is not our lever.
* **Per-tile cycles (stamps, wave 0), bf16:** 8192^3 37.5 - 39.8 k (mean 38.4 - 38.9 k); 16384^2 x 8192 38.1 - 50.5 k (mean 40.7 - 42.6 k, outlier tiles of 44 - 50 k); without the C stores (`_nostore`): 8192^3 34.7 - 34.8 k, 16384^2 x 8192 34.4 - 47.1 k (mean 37.2 k): the stores cost the same ~9 % at both shapes (375.8 vs 411 us), the extra ~7 % per tile at 16384^2 is on the READ side and arrives as clumps of slow tiles: stage landing exposed to L2 / memory latency spikes because our stage has zero slack (issued at window start, lands ~1.95 k cycles later, window 2.1 k) and only ONE stage is in flight, while the vendor keeps three 256-K stages in flight.
* **Levers (not built):** (1) deeper prefetch: 256-K stages in a 4-slot ring (vendor: 4 x ~68 KiB) with the barrier hidden under 4 WMMAs (the replica ladder's steps 3 / 5); (2) matching the vendor's ~13 cycles per WMMA in the window itself (unknown: the replica ladder); (3) a GL2C / EA PMC session (TCC hit / miss and read latency for 8192^3 vs 16384^2 x 8192) to confirm that the slow tiles coincide with L2 misses.

### 9.1 PMC (GL2C / EA, `tools/mi450/pmc_longk.sh`, node3, per dispatch) and the deeper-prefetch attempt

* **L2 / memory counters, ours (bf16 window kernel) vs the vendor:** 8192^3: GL2C_MISS 0.527 M vs 0.526 M (equal), GL2C_HIT 2.23 M vs 3.51 M, READ_SECTORS 17.8 M vs 19.1 M, WRITE_SECTORS 4.195 M both, GL2C_REQ 2.75 M vs 4.04 M, GRBM_GUI_ACTIVE 1.70 M vs 1.33 M. 16384^2 x 8192: MISS 2.49 M vs 2.51 M (equal), HIT 8.60 M vs 13.63 M, READ_SECTORS 72.0 M vs 76.7 M, WRITE 16.78 M both, EA read requests 416 k vs 422 k, GL2C_REQ 11.1 M vs 16.2 M, SQ_BUSY_CYCLES 180 M vs 119 M (8192^3: 54 M vs 42.5 M: the busy-cycle ratio grows from 1.27 to 1.51 with the problem). **The memory system sees the same traffic (identical misses, EA reads, writes); the vendor issues ~1.45 x more, smaller L2 requests (its 256-K stages: twice the tensor operations, more hits) and needs ~1.3 - 1.5 x fewer cycles.** The slow tiles of 16384^2 are therefore latency exposure of a one-stage-lookahead pipeline, not extra misses.
* **Deeper prefetch with the window features, non-persistent 4 x 4 cluster, 4096^2 x 8192 (one tile per CU), loop cycles per 16 x 512 K (wave 0):** `ks4 s2 split` (shipped structure, mode 0) 40.5 k (2.53 k per 512 K); `ks2 s4 relax` (256-K stages, 4-slot ring, mode 0, burst windows) 41.9 k (2.62 k); the same + static + spread + split + mode 2 + msbg: 48.1 k (3.0 k, +15 %); 3-slot 47.6 k; without the split 49.2 k; the timing-only bubble removal (`_xbub`) on the burst ring 48.2 k and on the window ring 45.8 k (2.86 k). All bit-exact except the timing-only ones; the 5-slot ring does not fit the LDS (389,120 B > 327,680). **The 256-K ring does not approach the vendor's ~1.7 k per 512 K (13 cycles per WMMA) in our template: every window of 64 WMMAs pays its own barrier / stage-issue / first-fragment latency, and the spread-load window needs 128 WMMAs of room per window to pay.** The vendor's per-stage cost is hidden by what the template cannot yet author (loads of the next stage's first sub-step issued inside the previous window, signal / wait inside the WMMA stream with a counted tensor wait): the replica ladder's job.

### 9.2 SQ / LDS / WMMA counters (PME armed, `tools/mi450/pmc_sq_gemm.sh`, node3, 8192^3 bf16, 1,024 waves, per dispatch; ours = the window kernel)

SQ_INSTS_LDS 10.75 M (ours) vs 10.79 M (vendor); SQ_INST_CYCLES_LDS 11.27 M vs 11.31 M; SQ_INSTS_VEC32_VALU_WMMA 16.78 M both; SQ_INSTS_SALU 3.63 M vs 3.52 M: **the LDS, WMMA and scalar instruction streams are the same size**. Differences: SQ_WAIT_ANY 64.1 M vs 28.6 M (2.2 x), SQ_WAIT_INST_ANY 50.6 M vs 35.9 M (1.4 x), SQ_WAVE_CYCLES 156 M vs 99 M (1.57 x), SQ_BUSY_CYCLES 44.0 M vs 32.8 M (1.34 x), SQ_INSTS_VALU 23.6 M vs 18.0 M (non-WMMA VALU 6.9 M vs 1.2 M per dispatch = ~1.7 k vs ~0.3 k per wave per tile: the bf16 diagonal-rotation epilogue against the vendor's `cvt_pk` + `ds_store_b128`), SQ_INST_CYCLES_VALU_WMMA 67.1 M (exactly 4.0 per WMMA for every variant of ours, whatever the operand-reuse mix) vs 9.15 M (0.55 per WMMA) for the vendor (unexplained: not the reuse hints, the WMMA order 1 with the vendor's alternating A / B reuse mix gives -0.5 .. -0.9 % in time and the same counter). The vendor's waves wait half as long for the same instruction mix: the gap is waiting (barriers / tensor landing / dependencies), not instruction count.

## 10. The vendor's bf16 staging, decoded and ported (node3 quiet, 2026-11-23)

From the vendor epilogue (address chain of its first `ds_store_b128` and the group-1 words of its two tensor stores): lane address `(lane & 15) x 0x110 + (lane >> 4) x 16 + base(wave)`: **a row pitch of 272 bytes (256 + 16), no rotation**, 64 `ds_store_b128` with immediates 0 / 32 / 64 / 96 and +4,352 (16 rows x 272) per 16-row group; two tensor stores of 64 rows per wave. The descriptor: data_size = bytes, NO pad bit, **tile_dim0 = 272 bytes (word 3 [31:16]), tile_dim1 = 64, tensor_dim0 = 256 bytes**: the TDM store reads the LDS rows contiguously at the tile width (the 272-byte pitch) and the hardware drops everything beyond the tensor extent, so the 16 pad bytes never reach C (this is why the pad bits of a store had no effect in the `AMDC_ALLOW_STORE_PAD` experiment: they only apply to loads; the store-pad rule stays). G5 models the clip (min(tile_dim0, tensor_dim0) per row, `check_tdm`). Port: `..._bf16_cw128_pad272_sshuf_row1` (two 64-row halves in two private 17,408-byte slices per wave, 128 -> ~0 rotation VALU: -1.1 k VALU per epilogue), bit-exact. Alone (no window): 8192^2 x 2048 31.30 vs hv 31.84 / diag 33.40 us, 8192^2 x 4096 50.58 vs 51.11, 8192^3 94.40 vs 95.33 (per-tile cycles 36.8 - 38.3 k vs 37.6 - 38.9 k). **On top of the window kernel (static + spread + split + mode 2 + msbg), shipped by the dispatch -> new, min of 8, us: 8192^2 x 2048 32.27 -> 31.74, x 4096 51.27 -> 49.68, 8192^3 93.87 -> 92.25, 16384^2 x 2048 126.10 -> 122.46, x 4096 200.28 -> 197.09, x 8192 392.42 -> 387.41 (-1.3 .. -3.1 %)**; promoted for bf16 PCC shapes at K = 2048 and K >= 4096 (`choose_bf16_shuffled`; K in (2048, 4096) keeps the old kernel).

### 10.1 K = 2048 and K = 3072 rows (node3 quiet, min of 8, us; bit-exact)

f32 window kernel against the shipped PCC-S: 8192^2 x 2048 37.71 -> 37.58, 16384^2 x 2048 147.73 -> 146.87, 8192^2 x 3072 46.98 -> 46.70, 16384^2 x 3072 183.45 -> 182.42 (-0.3 .. -0.6 %: not promoted; vendor 33.41 / 127.41 / 43.77 / 160.67). bf16 pad272 + window against the shipped kernels: K = 2048 (hv 31.94 / 125.79 -> 31.63 / 121.81, already promoted), **K = 3072: diag 42.15 -> 40.89 (8192^2), 166.97 -> 162.06 (16384^2): -3.0 %, promoted**: `choose_bf16_shuffled` now returns the pad272 + window kernel for every PCC shape (K a multiple of 1024). 12288^2 is not a persistent launch (N / BN = 48 is not a power of two).

### 10.2 The power cap: energy per WMMA, `sp3` + `wo2` + `sega` for the 16384^2 class (node3 docker, 2026-11-24)

Sustained (>= 6 s) 16384^2 x K runs sit at the 2.5 kW socket cap for every kernel (amd-smi at ~0.3 s: SOCKET_POWER 2.49 - 2.50 kW, loaded samples only), so time = energy per WMMA / power and a kernel that does the same work with fewer joules wins even with more cycles per tile. At K = 8192: shipped 31.4 nJ per WMMA (421.3 us per launch, 4096 tiles of 8192 WMMAs), the vendor 25.7 nJ (346.4 us), `_vlite` 31.1 nJ (417.1: -9 % cycles per tile, no gain in energy); `_sega` 30.7, `_wo2_sega` 30.6, `_segb` 31.2, `_sp3` 30.1 (-4.3 % time), `_sp3_sega` 29.4, `_sp3_wo2_sega` 29.3 nJ (-6.5 %: 394.9 us); `ralru` 31.4. `sp3` = three live fragment sets in the spread window (the WAR `s_wait_alu` 30 -> 12 per 256 WMMAs), `wo2` the transposed wave order, `sega` the A ring at offset 30,720 (the two row halves in different 64 KiB LDS segments; segment-conflict stall 33.8 -> 18 %). Sustained times, shipped -> `sp3_wo2_sega` (vendor), us: K = 4096 232.4 -> 213.2 (195.4), 6144 325.5 -> 302.2 (274.6), 8192 422 -> 394.9 (346.4), 12288 613.7 -> 572.9 (528.9), 16384 814.2 -> 757.8 (678.6): -6.5 .. -8.3 %; short bursts (12 launches, min of 6) shipped -> `sp3_wo2_sega` (vendor): 4096 198.85 -> 204.59 (193.6), 6144 314.64 -> 308.70 (271.4), 8192 391.57 -> 385.66 (345.2), 12288 606.43 -> 580.50 (526.9), 16384 786.28 -> 760.55 (676.4). The sustained shipped kernel loses 8 - 17 % against its burst time (the vendor 1 - 2 %). Promoted for bf16 PCC shapes with M x N >= 16384^2 and K >= 6144 (`PCC_BF16_P_S3`); not for the 8192^2 class (8192^2 x 4096 +4 %, 8192^3 -1 % .. +1 %).

### 10.3 Sustained results over the whole persistent bf16 domain; promotion widened (node3 docker, 2026-11-24)

`tools/mi450/energy_ab.sh` (>= 6 s per run, 2 alternating rounds, loaded samples at the 2.5 kW cap). `sp3_wo2_sega` against the previous kernel (vendor B), us: 8192^2 x K 2048 35.4 -> 33.0 (34.1), 3072 46.8 -> 43.5 (44.0), 4096 58.0 -> 53.4 (52.1), 6144 80.9 -> 74.4 (73.2), 8192 104.2 -> 94.4 (90.4); 16384 x 8192 x 8192 210.2 -> 194.0 (174.4); 16384^2 x 2048 141.1 -> 130.1 (131.5), 3072 186.3 -> 171.8 (163.0), 4096 232.4 -> 213.2 (195.4), 6144 325.5 -> 302.2 (274.6), 8192 422 -> 394.9 (346.4), 12288 613.7 -> 572.9 (528.9), 16384 814.2 -> 757.8 (678.6): -6.7 .. -9.4 % everywhere (nJ per WMMA 42.1 -> 39.3 at K = 2048, 31.0 -> 28.1 at 8192^2 x 8192); bit-exact on 17 shapes of the domain (8192 x 4096 .. 16384^2, K 2048 .. 8192). Further energy cuts tried on top (16384^2 x 8192, sustained nJ per WMMA, base 29.3): `ord1` (serpentine WMMA order) 29.5 / 29.5, per-pipe phase skew (`skew`: the B-role waves load B first) 29.2 / 29.5, both 29.5: nothing. The dispatch now returns `sp3_wo2_sega` for every persistent bf16 shape (`PCC_BF16_P_S3`); the previous kernel stays registered.