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

## 8. The vendor-pattern window with scheduling mode 2 (quiet, 2026-11-23, bit-exact `bad = 0` at 1024^2 / 2048^2 x 2048 before any timing)

Exp kernels `exp_..._c4x4_lock_persist_carry_sshuf_row1` + `_spread` (the 40 fragment loads of sub-step s + 1 issued BETWEEN the WMMAs of sub-step s: 20 over the first 8 WMMAs, 20 over WMMAs 16 .. 23, instead of one burst), `_split` (the cluster-barrier signal before the last sub-step's WMMAs, wait at the window end), `_mode2` (the compiler's verified relaxed scheduling mode 2: `SCHED_MODE` write in the prologue + the `s_wait_alu` waits of `check::mode2_plan`, `GV-1250-MODE2-WAIT`). 8192^3, min of 10 alternating reps, us: vendor 88.27; **PCC-S shipped (mode 0) 101.24; PCC-S + mode2 101.30**; spread (mode 0) 124.99 (+23 %: the mode-0 interlocks on every load / WMMA dependency); **spread + mode2 102.53; spread + split + mode2 100.53 (-0.7 %)**; 8192^2 x 4096: shipped 58.27, + mode2 60.32, spread + split + mode2 59.66 (+2.4 %). Per-tile cycles (stamps, wave 0): shipped 40.1 - 41.5 k; mode2 38.3 - 40.5 k; spread (mode 0) 57.4 - 59.8 k; **spread + split + mode2 35.3 - 36.8 k (-10.5 %)**. The cycle gain does NOT reach the clock: the achieved clock estimate falls with the cycles (shipped 1.62 - 1.66 GHz, mode2 1.58 - 1.59, spread + split + mode2 1.51 - 1.52): 4 tiles per CU x 36.5 k cycles at 1.52 GHz ~ 97 us against 4 x 40.8 k at 1.64 GHz ~ 99.5 us, i.e. a wall-time gain of 0 - 3 % depending on the shape (power-limited). The spread loop also issues 256 `s_set_vgpr_msb` per 256 WMMAs (the shipped loop 110, the vendor 68): the fragment / accumulator bank layout is the next thing to match.

### 8.1 Per-slot address registers and VGPR-window grouping (quiet, bit-exact at 1024^2 / 2048^2 x 2048 before timing)

`_static` (per-slot A / B / scale base VGPRs formed before the loop: no address VALU in the window: loop VALU 8 -> 0) and `msbgroup` (lowering token `_msbg` / `AMDC_MSB_GROUP`: 256 -> ~94 `s_set_vgpr_msb` per iteration, 1,044 -> ~874 loop instructions) on `spread + split + mode2`. Paired min of 10, us: **f32 8192^3: shipped 101.32, spread+split+mode2 100.77, + static 99.09, + static + msbg 97.79 (-3.5 %), msbg only 98.84 (vendor 88.74); 8192^2 x 4096: shipped 58.28, spread+split+mode2 59.64, + static 59.51, + static + msbg 56.14 (-3.7 %), msbg only 56.81 (vendor 51.22). bf16 diag 8192^3: shipped 95.31, + static 93.94, + msbg 93.41 (-2.0 %; vendor 88.13); 8192^2 x 4096: shipped 52.29, + static 55.49, + msbg 50.85 (-2.8 %; vendor 51.61).** Per-tile cycles / est. clock (stamps): shipped 39.2 - 42.7 k at 1.62 - 1.72 GHz, static 34.7 - 36.7 k at 1.48 - 1.54, static + msbg 38.7 - 40.3 k at 1.61 - 1.72: the cycle count and the achieved clock trade against each other (power-limited), the wall time is what moves. The 37 `s_wait_alu` left in the loop are counted `va_vdst(4 .. 14)` waits between consecutive fragment loads (the new fragment registers were read by WMMAs issued a few instructions earlier), not address-VALU waits.

## 9. Why 16384^2 x 8192 is the largest gap (quiet, 2026-11-23)

* **Clock / power (amd-smi, sustained >= 5 s, GPU 0):** the vendor kernel runs at the POWER CAP: GFX_CLK 1.22 - 1.28 GHz at 2.44 - 2.49 kW (cap 2.5 kW); ours (bf16 window kernel) at 1.54 GHz and 2.35 kW (not capped). So the "power-limited" reading of section 8 was wrong for our kernels: the achieved clock differs per kernel but we are below the cap. Per tile (K = 8192, 16 tiles per CU at 16384^2): vendor 21.2 us x 1.22 GHz = ~26 k cycles (13 - 14 cycles per WMMA all-in, i.e. at the WMMA peak), ours 24.4 us x 1.54 GHz = ~37.6 k (17.5 - 19 cycles per WMMA). **The gap is cycles, not clock**; the vendor would hit the cap and throttle, we do not.
* The earlier "the 512-K loop is LDS-bandwidth-bound at ~85 % of the LDS rate" is contradicted: the vendor moves the same LDS bytes per WMMA in ~28 % fewer cycles. Conflict-free contiguous fragment reads (`pre3` tiles, stride-512 ds_loads like the vendor's) in the spread + mode-2 window: 8192^3 97.83 (padded rows) vs 98.52 us, 16384^2 x 8192 411.64 vs 412.14 us: neutral.
* **Not a working-set / tile-order effect:** the same 4,096 tiles at K = 8192 with different aspect (16384^2: B 64 MB live, 65536 x 4096: B 16 MB live) take 390.4 / 391.9 / 392.1 us for ours (flat) while the vendor takes 339.6 / 353.7 / 356.6 (it benefits from the large-N layout, we do not care): an L2 swizzle of the persistent tile order is not our lever.
* **Per-tile cycles (stamps, wave 0), bf16:** 8192^3 37.5 - 39.8 k (mean 38.4 - 38.9 k); 16384^2 x 8192 38.1 - 50.5 k (mean 40.7 - 42.6 k, outlier tiles of 44 - 50 k); without the C stores (`_nostore`): 8192^3 34.7 - 34.8 k, 16384^2 x 8192 34.4 - 47.1 k (mean 37.2 k): the stores cost the same ~9 % at both shapes (375.8 vs 411 us), the extra ~7 % per tile at 16384^2 is on the READ side and arrives as clumps of slow tiles: stage landing exposed to L2 / memory latency spikes because our stage has zero slack (issued at window start, lands ~1.95 k cycles later, window 2.1 k) and only ONE stage is in flight, while the vendor keeps three 256-K stages in flight.
* **Levers (not built):** (1) deeper prefetch: 256-K stages in a 4-slot ring (vendor: 4 x ~68 KiB) with the barrier hidden under 4 WMMAs (the replica ladder's steps 3 / 5); (2) matching the vendor's ~13 cycles per WMMA in the window itself (unknown: the replica ladder); (3) a GL2C / EA PMC session (TCC hit / miss and read latency for 8192^3 vs 16384^2 x 8192) to confirm that the slow tiles coincide with L2 misses.

### 9.1 PMC (GL2C / EA, `tools/mi450/pmc_longk.sh`, per dispatch) and the deeper-prefetch attempt

* **L2 / memory counters, ours (bf16 window kernel) vs the vendor:** 8192^3: GL2C_MISS 0.527 M vs 0.526 M (equal), GL2C_HIT 2.23 M vs 3.51 M, READ_SECTORS 17.8 M vs 19.1 M, WRITE_SECTORS 4.195 M both, GL2C_REQ 2.75 M vs 4.04 M, GRBM_GUI_ACTIVE 1.70 M vs 1.33 M. 16384^2 x 8192: MISS 2.49 M vs 2.51 M (equal), HIT 8.60 M vs 13.63 M, READ_SECTORS 72.0 M vs 76.7 M, WRITE 16.78 M both, EA read requests 416 k vs 422 k, GL2C_REQ 11.1 M vs 16.2 M, SQ_BUSY_CYCLES 180 M vs 119 M (8192^3: 54 M vs 42.5 M: the busy-cycle ratio grows from 1.27 to 1.51 with the problem). **The memory system sees the same traffic (identical misses, EA reads, writes); the vendor issues ~1.45 x more, smaller L2 requests (its 256-K stages: twice the tensor operations, more hits) and needs ~1.3 - 1.5 x fewer cycles.** The slow tiles of 16384^2 are therefore latency exposure of a one-stage-lookahead pipeline, not extra misses.
* **Deeper prefetch with the window features, non-persistent 4 x 4 cluster, 4096^2 x 8192 (one tile per CU), loop cycles per 16 x 512 K (wave 0):** `ks4 s2 split` (shipped structure, mode 0) 40.5 k (2.53 k per 512 K); `ks2 s4 relax` (256-K stages, 4-slot ring, mode 0, burst windows) 41.9 k (2.62 k); the same + static + spread + split + mode 2 + msbg: 48.1 k (3.0 k, +15 %); 3-slot 47.6 k; without the split 49.2 k; the timing-only bubble removal (`_xbub`) on the burst ring 48.2 k and on the window ring 45.8 k (2.86 k). All bit-exact except the timing-only ones; the 5-slot ring does not fit the LDS (389,120 B > 327,680). **The 256-K ring does not approach the vendor's ~1.7 k per 512 K (13 cycles per WMMA) in our template: every window of 64 WMMAs pays its own barrier / stage-issue / first-fragment latency, and the spread-load window needs 128 WMMAs of room per window to pay.** The vendor's per-stage cost is hidden by what the template cannot yet author (loads of the next stage's first sub-step issued inside the previous window, signal / wait inside the WMMA stream with a counted tensor wait): the replica ladder's job.

### 9.2 SQ / LDS / WMMA counters (`tools/mi450/pmc_sq_gemm.sh`, 8192^3 bf16, 1,024 waves, per dispatch; ours = the window kernel)

SQ_INSTS_LDS 10.75 M (ours) vs 10.79 M (vendor); SQ_INST_CYCLES_LDS 11.27 M vs 11.31 M; SQ_INSTS_VEC32_VALU_WMMA 16.78 M both; SQ_INSTS_SALU 3.63 M vs 3.52 M: **the LDS, WMMA and scalar instruction streams are the same size**. Differences: SQ_WAIT_ANY 64.1 M vs 28.6 M (2.2 x), SQ_WAIT_INST_ANY 50.6 M vs 35.9 M (1.4 x), SQ_WAVE_CYCLES 156 M vs 99 M (1.57 x), SQ_BUSY_CYCLES 44.0 M vs 32.8 M (1.34 x), SQ_INSTS_VALU 23.6 M vs 18.0 M (non-WMMA VALU 6.9 M vs 1.2 M per dispatch = ~1.7 k vs ~0.3 k per wave per tile: the bf16 diagonal-rotation epilogue against the vendor's `cvt_pk` + `ds_store_b128`), SQ_INST_CYCLES_VALU_WMMA 67.1 M (exactly 4.0 per WMMA for every variant of ours, whatever the operand-reuse mix) vs 9.15 M (0.55 per WMMA) for the vendor (unexplained: not the reuse hints, the WMMA order 1 with the vendor's alternating A / B reuse mix gives -0.5 .. -0.9 % in time and the same counter). The vendor's waves wait half as long for the same instruction mix: the gap is waiting (barriers / tensor landing / dependencies), not instruction count.

## 10. The vendor's bf16 staging, decoded and ported (quiet, 2026-11-23)

From the vendor epilogue (address chain of its first `ds_store_b128` and the group-1 words of its two tensor stores): lane address `(lane & 15) x 0x110 + (lane >> 4) x 16 + base(wave)`: **a row pitch of 272 bytes (256 + 16), no rotation**, 64 `ds_store_b128` with immediates 0 / 32 / 64 / 96 and +4,352 (16 rows x 272) per 16-row group; two tensor stores of 64 rows per wave. The descriptor: data_size = bytes, NO pad bit, **tile_dim0 = 272 bytes (word 3 [31:16]), tile_dim1 = 64, tensor_dim0 = 256 bytes**: the TDM store reads the LDS rows contiguously at the tile width (the 272-byte pitch) and the hardware drops everything beyond the tensor extent, so the 16 pad bytes never reach C (this is why the pad bits of a store had no effect in the `AMDC_ALLOW_STORE_PAD` experiment: they only apply to loads; the store-pad rule stays). G5 models the clip (min(tile_dim0, tensor_dim0) per row, `check_tdm`). Port: `..._bf16_cw128_pad272_sshuf_row1` (two 64-row halves in two private 17,408-byte slices per wave, 128 -> ~0 rotation VALU: -1.1 k VALU per epilogue), bit-exact. Alone (no window): 8192^2 x 2048 31.30 vs hv 31.84 / diag 33.40 us, 8192^2 x 4096 50.58 vs 51.11, 8192^3 94.40 vs 95.33 (per-tile cycles 36.8 - 38.3 k vs 37.6 - 38.9 k). **On top of the window kernel (static + spread + split + mode 2 + msbg), shipped by the dispatch -> new, min of 8, us: 8192^2 x 2048 32.27 -> 31.74, x 4096 51.27 -> 49.68, 8192^3 93.87 -> 92.25, 16384^2 x 2048 126.10 -> 122.46, x 4096 200.28 -> 197.09, x 8192 392.42 -> 387.41 (-1.3 .. -3.1 %)**; promoted for bf16 PCC shapes at K = 2048 and K >= 4096 (`choose_bf16_shuffled`; K in (2048, 4096) keeps the old kernel).

### 10.1 K = 2048 and K = 3072 rows (quiet, min of 8, us; bit-exact)

f32 window kernel against the shipped PCC-S: 8192^2 x 2048 37.71 -> 37.58, 16384^2 x 2048 147.73 -> 146.87, 8192^2 x 3072 46.98 -> 46.70, 16384^2 x 3072 183.45 -> 182.42 (-0.3 .. -0.6 %: not promoted; vendor 33.41 / 127.41 / 43.77 / 160.67). bf16 pad272 + window against the shipped kernels: K = 2048 (hv 31.94 / 125.79 -> 31.63 / 121.81, already promoted), **K = 3072: diag 42.15 -> 40.89 (8192^2), 166.97 -> 162.06 (16384^2): -3.0 %, promoted**: `choose_bf16_shuffled` now returns the pad272 + window kernel for every PCC shape (K a multiple of 1024). 12288^2 is not a persistent launch (N / BN = 48 is not a power of two).

### 10.2 The power cap: energy per WMMA, `sp3` + `wo2` + `sega` for the 16384^2 class (docker, 2026-11-24)

Sustained (>= 6 s) 16384^2 x K runs sit at the 2.5 kW socket cap for every kernel (amd-smi at ~0.3 s: SOCKET_POWER 2.49 - 2.50 kW, loaded samples only), so time = energy per WMMA / power and a kernel that does the same work with fewer joules wins even with more cycles per tile. At K = 8192: shipped 31.4 nJ per WMMA (421.3 us per launch, 4096 tiles of 8192 WMMAs), the vendor 25.7 nJ (346.4 us), `_vlite` 31.1 nJ (417.1: -9 % cycles per tile, no gain in energy); `_sega` 30.7, `_wo2_sega` 30.6, `_segb` 31.2, `_sp3` 30.1 (-4.3 % time), `_sp3_sega` 29.4, `_sp3_wo2_sega` 29.3 nJ (-6.5 %: 394.9 us); `ralru` 31.4. `sp3` = three live fragment sets in the spread window (the WAR `s_wait_alu` 30 -> 12 per 256 WMMAs), `wo2` the transposed wave order, `sega` the A ring at offset 30,720 (the two row halves in different 64 KiB LDS segments; segment-conflict stall 33.8 -> 18 %). Sustained times, shipped -> `sp3_wo2_sega` (vendor), us: K = 4096 232.4 -> 213.2 (195.4), 6144 325.5 -> 302.2 (274.6), 8192 422 -> 394.9 (346.4), 12288 613.7 -> 572.9 (528.9), 16384 814.2 -> 757.8 (678.6): -6.5 .. -8.3 %; short bursts (12 launches, min of 6) shipped -> `sp3_wo2_sega` (vendor): 4096 198.85 -> 204.59 (193.6), 6144 314.64 -> 308.70 (271.4), 8192 391.57 -> 385.66 (345.2), 12288 606.43 -> 580.50 (526.9), 16384 786.28 -> 760.55 (676.4). The sustained shipped kernel loses 8 - 17 % against its burst time (the vendor 1 - 2 %). Promoted for bf16 PCC shapes with M x N >= 16384^2 and K >= 6144 (`PCC_BF16_P_S3`); not for the 8192^2 class (8192^2 x 4096 +4 %, 8192^3 -1 % .. +1 %).

### 10.3 Sustained results over the whole persistent bf16 domain; promotion widened (docker, 2026-11-24)

`tools/mi450/energy_ab.sh` (>= 6 s per run, 2 alternating rounds, loaded samples at the 2.5 kW cap). `sp3_wo2_sega` against the previous kernel (vendor B), us: 8192^2 x K 2048 35.4 -> 33.0 (34.1), 3072 46.8 -> 43.5 (44.0), 4096 58.0 -> 53.4 (52.1), 6144 80.9 -> 74.4 (73.2), 8192 104.2 -> 94.4 (90.4); 16384 x 8192 x 8192 210.2 -> 194.0 (174.4); 16384^2 x 2048 141.1 -> 130.1 (131.5), 3072 186.3 -> 171.8 (163.0), 4096 232.4 -> 213.2 (195.4), 6144 325.5 -> 302.2 (274.6), 8192 422 -> 394.9 (346.4), 12288 613.7 -> 572.9 (528.9), 16384 814.2 -> 757.8 (678.6): -6.7 .. -9.4 % everywhere (nJ per WMMA 42.1 -> 39.3 at K = 2048, 31.0 -> 28.1 at 8192^2 x 8192); bit-exact on 17 shapes of the domain (8192 x 4096 .. 16384^2, K 2048 .. 8192). Further energy cuts tried on top (16384^2 x 8192, sustained nJ per WMMA, base 29.3): `ord1` (serpentine WMMA order) 29.5 / 29.5, per-pipe phase skew (`skew`: the B-role waves load B first) 29.2 / 29.5, both 29.5: nothing. The dispatch now returns `sp3_wo2_sega` for every persistent bf16 shape (`PCC_BF16_P_S3`); the previous kernel stays registered.

### 10.4 One tile per CU judged sustained; scale preload and the 4-slot window kernel (docker, 2026-11-24)

* **256-tile (one tile per CU) shapes: the energy-lean persistent kernel beats the single-tile `M4_BF16_S` sustained** (>= 5 s per run, 2 alternating rounds, us, M4-S -> `sp3_wo2_sega` (vendor B)): 4096^2 x K 2048 9.55 -> 9.00 (8.79), 3072 12.5 -> 11.48 (11.1), 4096 15.4 -> 13.95 (12.83), 6144 21.6 -> 19.13 (17.67), 8192 27.5 -> 24.0 (21.9); 2048 x 8192 x 4096 15.34 -> 13.92 (12.87), x 8192 27.53 -> 24.00 (21.94); 8192 x 2048 x 4096 15.5 -> 13.94 (12.8): -6 .. -13 % (nJ per WMMA 45.4 -> 42.9 at K = 2048, 32.8 -> 28.6 at K = 8192); bit-exact at all ten shapes. `choose_bf16_shuffled` now returns it for exactly 256 tiles on a persistent grid the carry accepts (K a multiple of 1024, 2048 .. 8192, TX x GYS = 256); 144 .. 255 tiles (TX = 12), K = 1536 / 2560 keep `M4_BF16_S`.
* **The 4-slot 256-K window kernel (Pipeline, `ks2_s4`, spread / static / mode 2) is far worse in energy:** 4096^2 x 8192 39.8 nJ per WMMA against 28.6 (P_S3) and 32.8 (M4-S); x 4096 47.5 vs 33.3: its fragment burst at every 256-K stage (every 64 WMMAs) costs +22 .. +30 %.
* **Scale registers:** loading the scale dwords of ALL sub-steps at the window start into separate registers (`scw`) removes the scale WAR waits and moves the same number of waits onto the fragment loads at the same positions (176 -> 168 waits per 1024 WMMAs): the allocator's first-fit reuse of just-freed blocks at WMMA 0 / 14 / 31 / 63 of the window is the floor of this template (only a compiler pass: modulo variable expansion, or pinned registers, can go below it).

### 10.5 Memory-side levers: block-raster tile walk (`rast`) and de-burst start delay (`dbs`) (docker, 2026-11-24)

* **`rast`** (`..._sp3_wo2_sega_rast`): the persistent 256-workgroup walk takes 16 x 16 tile BLOCKS (BW = min(TX, 16), BH = 256 / BW; the block raster along N; a 4 x 4 cluster stays a 4 x 4 block of tiles; the multicast requests stay independent of the cluster position along the axis their mask does not span: the row group comes from the cluster base column, the block step from a separate tile counter) instead of the whole row group (TX B panels + 256 / TX A panels at a time). Tile coordinates are CLAMPED into the grid (no trusted claims: GV-ASSUME-COMPUTED), a launch whose block does not tile the grid is refused by the host. The first form (with range claims) faulted; with the clamps it runs: bit-exact at 4096^2 x 2048 (identity map), 8192^2 x 2048 and 8192^3. **Sustained energy (6 s, 3 rounds, nJ per WMMA; the GPU is shared and bimodal: clean rounds only): 16384^2 x 8192 plain 29.1 / 29.2 / 29.5, rast 30.3 / 32.0 / 30.5 (+3 .. +10 %); 8192^3 plain 30.8, rast 30.5 (-1.2 %, one clean round): no gain; the compact blocks do not help the L2 hit rate here (the swizzle also changes the C write pattern) and cost more at 16384^2.**
* **`dbs`** (`..._dbs`): the clusters with an odd (cluster id x + cluster id y) start half a tile later (finite `s_sleep 1` x K / 32 before the tile loop) so the epilogue stores of the 256 workgroups no longer coincide: 16384^2 x 8192 29.5 (+0.1 %) / 29.5 (+0.8 %) in the two clean rounds (the delay costs about half a tile = 3 %: the relief pays for it, but nothing is gained); 8192^3 +3.7 %. Not promoted.

### 10.6 The vendor's A-operand request shape (128-byte requests): `hreqb` promoted where it wins (docker, 2026-11-24)

Decoded from the replica (kernel-opt): the vendor loads the activation tile as 128 B x 256 rows per 256-K step (LDS pitch 144 B), i.e. 128-byte L2 requests, the weights as 2048-B rows, the scales as 256-B rows; ours loads 256 B x 256 rows per 512-K stage. `hreqb` = the activation ring (ring B of the swapped bf16 kernels) is loaded by TWO half-row TDMs (the second at global + 128 B, LDS + 128 B, the pad widened to 144 B so the LDS row pitch is unchanged: 272 B); `hreq2` = both rings (the weights ring is 2048-B rows in the vendor, not 128-B: +36 .. +49 % energy, dropped). Bit-exact on 9 shapes. Sustained (>= 5 s, 2 rounds, plain -> `hreqb`, us): 4096^2 x 8192 26.3 -> 23.6 (-10 %), x 4096 14.4 -> 13.7 (-4.7 %), x 2048 / 3072 / 6144 +0.5 .. +1.9 %; 2048 x 8192 x 8192 26.2 -> 23.8 (-9 %), 8192 x 2048 x 8192 26.3 -> 23.6 (-10 %), x 4096 -4.5 %; 4096 x 8192 x 8192 -2.9 %; 8192^3 99.5 -> 94.2 (-5 %); 8192^2 x 2048 / 4096 / 6144 +1.0 / ~0 / +1.5 %; 8192 x 16384 x 8192 -0.8 .. -2.3 %; 16384 x 8192 x 8192 +1.2 %; 16384^2 x 4096 +1 %, x 8192 +3.5 %, x 12288 +5 %; 8192^2 x 16384 +8.4 %. The effect is K = 4096 / 8192 at few tiles per CU. **WITHDRAWN from the dispatch (2026-11-24, evening): a kernel-opt PMC pass hung the `hreqb` code object at 16384^2 x 8192 (and the node then stopped answering ssh); `hreqb` stays registered as `exp_..._hreqb`, `choose_bf16_shuffled` is back to `PCC_BF16_P_S3` for those rows until the hang is understood (statically with backend; the energy runs of the same kernel at the same shape completed for minutes before).**

### 10.7 The vendor's persistent tile walk (`rastc`): no robust energy effect (docker, 2026-11-24)

The vendor walk (decoded by kernel-opt: cluster tiles of 1024 x 1024, 4 cluster columns = a 4096-column band swept top to bottom, then the next band; at any time a 4096 x 4096 output square is in flight) is `rastc` here: the 16 x 16 tile blocks of `rast` visited down the tile rows first, then the next column band (`lg_tiles_y` at kernarg 60 from the host; clamped coordinates, host refusal when the block does not tile the grid or TY is not a power of two); bit-exact at 4096^2, 8192^2, 8192^3, 16384^2. Sustained, plain -> `rastc` (nJ per WMMA, 2 - 3 rounds): 16384^2 x 8192 -0.4 / 0 / +0.2 %; x 4096 +0.6 .. +1.9 %; x 6144 -0.5 / -0.2 %; x 10240 -0.2 %; x 12288 -2.3 / -2.6 %; x 16384 +1.0 / +0.8 %; 8192^3 -0.1 / -0.6 / -2.0 %; 8192^2 x 12288 +1 / +5 %; 8192^2 x 16384 +0.6 %; 16384 x 8192 x 8192 +0.5 / -0.9 %; x 12288 +4.4 / +3.6 %; 8192 x 16384 x 12288 -2.6 / -3.8 %; 32768 x 8192 x 8192 -0.7 / -0.1 %: noise-level except a few +-3 % cases of both signs, so not promoted. The first (N-major) block raster `rast` is +0.1 .. +1.9 % worse. With `hreqb` the walk cancels hreqb's loss at 16384^2 x 8192 (hreqb +3.7 / +4.2 / +4.2 %, hreqb_rastc -0.5 / 0 / -0.3 %), but loses 6 - 9 % at K >= 12288 as hreqb alone does; at K = 8192 / 8192 x 16384 it is -3.6 %: the current dispatch (hreqb for K = 8192 up to 1024 tiles) is kept. Conclusion: the walk order is not the energy lever; the L2 hit-rate gap is not explained by the order of the 256 workgroups' tiles.

**Re-run after a node reboot (no profiler): no hang (stage 0 at 1 cluster and 10 shapes up to 16384^2 x 8192 bit-exact) but NO gain either: plain vs `hreqb` sustained 4096^2 x 8192 23.49 vs 23.53 us (+0.2 %), x 4096 13.56 vs 13.73 / 13.84 (+1.3 / +2.1 %), 2048 x 8192 x 8192 +0.3 / +1.1 %, 8192^3 +4.1 / +0.4 %, 16384^2 x 8192 373 vs 409 us (+9.7 %). The plain kernel itself is 5 - 11 % faster after the reboot (4096^2 x 8192 23.5 us against 26.3 before): the earlier -3 .. -10 % of `hreqb` was measured against a degraded node state (co-tenant / clock state of the shared GPU), not a property of the kernel; the paired comparisons of the other promotions (same run, same GPU) are unaffected. `hreqb` is not restored.**

### 10.8 Where the energy gap is NOT, and where it is: replica mutants, zero-data cycles, stage depth (MI450 node, docker, 2026-11-25)

Method: the vendor kernel's replica (bit-exact code object) is mutated TOWARD the shipped kernel one feature at a time (each mutant bit-exact, barrier-checked) and timed in the same alternating run as the vendor and the shipped kernel (nJ per WMMA at the power cap and microseconds; 16384^2 x 8192, 2 s x 2 rounds). `_z` legs use all-zero fp4 data (accounting only: no matrix-core data power, the clock rises to ~1 GHz for every kernel, so time = cycles).

| experiment | random data | zero data (cycles) |
|---|---|---|
| vendor / replica base | 25.3 / 25.5 nJ, 343 us | 18.4 nJ, 249 us, 247 k cycles |
| shipped kernel | 28.9 nJ, 391 us (+14 %) | 23.2 nJ, 312 us, 348 k cycles (+41 % cycles) |
| replica + 12 `s_wait_alu` / +13 msb / +6 dscnt waits / +4 barrier pairs / all three | +1.5 / +0.8 / +0.7 / +0.9 / +1.6 % | within +-1 % |
| replica with its LDS rings moved to the shipped kernel's contiguous layout / A and B interleaved | +0.5 / +2.0 % | +0 / +0.2 % |
| replica + 1 extra cluster-barrier phase per 256 WMMAs | -0.6 % | -2.5 % |
| replica with stage depth 2 / 1 (`s_wait_tensorcnt` 1 / 0 instead of 2) | +13 .. +30 % / +25 % | **324 k / 384 k cycles (+31 % / +55 %)** |
| 4-slot loop (`vlite`, phi coalescing: no copies, 0 VALU) | 30.5 nJ, 412 us (+20 %) | 317 k cycles (+29 %) |
| shipped / 4-slot loop with every `s_wait_alu` removed | -1 .. -3 % | -1 .. -3 % cycles |

Reading: the instruction stream (waits, msb switches, dscnt waits, barriers, copies), the LDS ring placement and the cluster-barrier frequency are not the gap; the number of stages in flight is the dominant cycle lever (depth 3 -> 1 costs 55 % of the cycles), and the shipped 2 x 512-K window sits at about depth 1.4 (one stage, one window of lead). The 4-slot loop has the vendor's depth (its wait leaves two stages in flight) and still needs 29 % more cycles: what it does per stage that the vendor does not is two serialized tensor operations per wave (tile half + scale half; the vendor issues one op per wave: A tile, B tile, A scales, B scales on the four waves, completing in parallel). Matrix-core data power is a separate, data-dependent term (zero data: -19 % time for the shipped kernel, -27 % for the vendor).

### 10.9 One tensor operation per wave, and the full ruled-out / established table (MI450 node, docker, 2026-11-25)

`op1` (exp-only token; `op1b` = branch form, `op1` = `tdmsel` select form, both bit-exact on hardware): in a role arm the wave with `wave_in_role == 0` loads the WHOLE operand tile and the other wave the WHOLE scale tile (`tensor_load_by_wave`), so a wave issues ONE tensor operation per stage as the vendor's loop does; the counted tensor waits follow `ops_per_stage`. Paired, 16384^2 x 8192, 2 s x 2 rounds (all-zero data legs: accounting only):

| kernel | random data nJ per WMMA (us) | zero data cycles (us at clock) |
|---|---|---|
| vendor | 25.3 (344) | 247 k (249 us at 990 MHz) |
| shipped window kernel | 28.7 - 29.1 (391) | 348 k (316 us at 1100 MHz) |
| window kernel + `op1b` | 31.2 (424) | 390 k (+11 %) |
| 4-slot loop (phi coalescing) | 30.3 (412) | 317 k |
| 4-slot loop + `op1b` | 31.3 (424) | 341 k (+8 %) |

Both configurations that copy the vendor's one-operation-per-wave arrangement are slower: the stage latency is set by the bytes of the busiest queue (one whole tile per wave: twice the bytes in the 512-K window), not by the number of operations per wave.

Ruled out (each measured paired on one node, bit-exact, short legs; effect on nJ per WMMA at the power cap):

| experiment | effect |
|---|---|
| WMMA order: the vendor's 4 x 4 serpentine (`ord3`), reuse hints removed | within +-1 % |
| DS loads as a just-in-time ramp instead of the window-start burst (`jit`) | 0 to +1 % |
| TDM issue deferred into a DS-quiet slot of the window (`tdmq`, Pipeline hook `stage_steady`) | +6 to +15 % (the 2-slot ring has one window of slack) |
| copies at the loop back edge removed (phi coalescing, VALU 44 -> 0) | -0.2 to -0.4 % (-0.5 to -1.1 % on the shipped kernel) |
| `s_wait_alu` waits stripped | -1 to -3 % (cycles too) |
| replica + 12 `s_wait_alu` / 13 msb sets / 6 dscnt waits / 4 barrier pairs | +0.7 to +1.6 % |
| replica + 1 extra cluster-barrier phase per 256 WMMAs | -0.6 % |
| replica with the LDS rings placed like the shipped kernel's | 0 to +2 % |
| scale range 124 .. 130 instead of 125 .. 129 | 0 |
| one tensor operation per wave per stage (window and 4-slot loop) | worse (above) |

Established: (1) the number of stages in flight is a very large cycle lever (replica: depth 3 / 2 / 1 = 247 k / 324 k / 384 k cycles at zero data), the shipped window sits at about depth 1.4 and the 4-slot loop, which has the vendor's depth, still needs 29 % more cycles than the vendor; (2) matrix-core data power is a separate term (all-zero data: -27 % time for the vendor, -19 % for the shipped kernel); (3) the instruction stream, register copies, waits, barriers, ring placement and the tensor-operation structure of the shipped kernels are within a few percent of the vendor's or worse when changed toward it, so the remaining difference is in what feeds the matrix core (the lane-to-LDS read pattern and the global layout of the operands), not in what the loop issues.

### 10.10 The gap is the steady K loop: K scaling at zero data, register-window rename, lane-linear reads in the window kernel (MI450 node, docker, 2026-11-25)

All-zero fp4 data (accounting only; the clock is ~1 GHz for every kernel, so time = cycles), 16384^2 x K, paired in one run:

| kernel | K = 4096 (us) | K = 8192 | K = 16384 | slope per 4096 of K (us / k cycles) | intercept (us) |
|---|---|---|---|---|---|
| vendor BpreShuffle | 144.6 | 249.7 | 480.3 | 112 / 111 | 33 |
| vendor ABpreShuffle | 135.6 | 225.7 | 427.6 | 97 / 94 | 38 |
| 4-slot loop, tiled operands (`vfour`) | 172.5 | 304.5 | 565.2 | 131 / 135 | 42 |
| shipped window kernel | 159.6 | 315.0 | 594.9 | 145 / 157 | 15 |

The per-tile prologue + epilogue of the shipped kernel is twice as cheap as the vendor's; the whole difference is the steady loop: 41 % (vs BpreShuffle) to 67 % (vs ABpreShuffle) more cycles per K step at the same grid (16 x 16 workgroups, clusters 4 x 4), bytes and WMMA count.

Further features moved toward the vendor, bit-exact, no effect on the loop:

| experiment | result |
|---|---|
| replica with its registers renamed so that the A fragment set shares the window of the accumulators it feeds (msb switches 68 -> 117; control: msb re-planning only) | +0.2 % (control +0.1 %); zero data 246 us in all three |
| window kernel with lane-linear (tile16) fragment reads (`pre3`, host BPRESHUF = 4, no row pad) | zero-data cycles +3 .. +8 %, random data +24 .. 25 % vs the vendor (shipped +19 %): slightly worse |
| kernel descriptor: instruction prefetch size 255 (the vendor's rsrc3 = 0xff0; the shipped kernel has none), FP32 denormal mode 0 (the vendor's rsrc1) | +0.3 .. +1.1 % |
| launch geometry | identical (grid 16 x 16, cluster 4 x 4, persistent) |

What this leaves: no single instruction-stream, layout, structure or descriptor feature of the vendor's loop reproduces its cycle count when moved into ours, and none of them slows the vendor's loop when moved toward ours; the remaining difference is in the combination that the vendor's own instruction text realises (instruction order within the WMMA stream, register assignment and waits as decided by its compiler).

### 10.11 The vendor's structure through our compiler, the scheduled 4-slot loop, and the promotion grid (MI450 node, docker, 2026-11-25)

Compiling the vendor's own loop structure through our compiler (our register assignment, waits and scheduler) lands within +2 .. 3 % of the vendor, so the ~40 % of our kernels is authored structure, not backend. Two scheduler fixes make the 4-slot loop (`vlite`) approach the shipped kernel: `wmmawar=L` (a load overwriting a register a matrix op reads stays L cycles behind it in mode 2: L = 32 removed the `va_vdst` drains on the replica) and `limitfile` (VGPR pressure limit = the register file instead of 240), together with `ldshoist` and `reorder`. The kernel token `_vsch` = phi coalescing + `sched_opts "reorder,ldshoist,limit=1000,wmmawar=32"` (identical code to the `AMDC_SCHED` environment recipe). `_vrow1` (S1) row-packs the loop's scale loads (the ks1 / ks2 cluster constructor never set `row1`: 96 -> 64 `ds_load_b32` per edge).

16384^2 x 8192, paired, 2 s x 2 rounds (nJ per WMMA; all-zero-data cycles):

| kernel | random data | zero-data cycles |
|---|---|---|
| vendor BpreShuffle | 25.3 | 247 k |
| shipped window kernel | 28.6 .. 29.1 | 348 k |
| 4-slot loop + phi coalescing | 30.4 (+20 %) | 318 k |
| + scheduler recipe | 28.9 .. 29.0 | 291 k |
| + `vrow1` (S1) | alone 30.5; with the scheduler **28.3 (+11.5 %)** | **281 k** |
| + one tensor op per wave per step (S2, select or branch form) | 30.2 .. 30.6 | 326 k (worse) |

Promotion grid (scheduled row-packed loop vs the shipped kernel, bit-exact on 7 shapes): 8192^2 x 6144 +0.5 / +0.7 %, 8192^2 x 4096 +1.6 / +1.9 %, 8192^3 +1.3 / +1.8 %, 4096^2 x 8192 (one tile per workgroup) +4 % time, 16384^2 x 4096 0 / +0.3 %, x 8192 -1.8 / -2.3 %, x 16384 0 / -1.2 %: no shape wins by more than 2 % in both rounds, so nothing is promoted. The vendor is 8.5 .. 12 % below both from 8192^2 x 4096 up.

S3 (the vendor's fragment-set rotation and load / wait placement): the authored step of the loop already has the vendor's structure at the granularity its event list shows (sub-step sets X / Y of 16 + 16 `ds_load_b128`, the next set's loads spread over WMMAs 0 .. 7 and 16 .. 23 and after the step barrier, the stage issue right after the barrier); what remains in the scheduled loop is 9 `va_vdst`-0 drains per edge (the vendor's loop has none; stripping every `s_wait_alu` is worth only 1 .. 3 %), two tensor-issue groups per step instead of one (one-op-per-wave is worse, S2) and 54 waits per edge: no single remaining feature is worth more than a few percent, and the zero-data cycle gap that is left (281 k vs 247 k) is spread over them.

### 10.12 Fixed VGPR groups for the fragment sets (`vrg`; MI450 node, docker, 2026-11-25)

`FnBuilder::reg_group` pins a value or loop variable into one 256-register VGPR group; `_vrg` (exp-only token) uses it on the scheduled row-packed 4-slot loop in the vendor's layout: the 32 accumulator tiles 8 per group (128 registers per group), the A fragments of the carried / next set in group 1 and of the in-step set in group 2, the B fragments in groups 3 and 0, every scale register in group 0 (the scale operands of a WMMA are read without the VGPR MSBs and must be in v0 .. v255). Bit-exact on 5 shapes. Effect on the loop: `s_set_vgpr_msb` 135 -> 91 per edge (vendor 68), waits 54 -> 42, `s_wait_alu` 28 -> 16, the loads evenly spaced (`D.......D.......`). 16384^2 x 8192, paired: random data 28.20 / 28.15 nJ per WMMA vs 28.36 / 28.35 without (-0.6 %), zero-data cycles 289.5 / 288.1 us at 1016 / 1012 MHz vs 279.7 / 279.3 us at 1005 MHz (+3.5 %: worse): no gain; the vendor 25.3 nJ / 245 - 252 us. The register-window layout is not the missing factor of the loop either (the replica rename experiment of 10.10 said the same from the other side).

### 10.13 One tensor op per wave is slower; the scheduler recipe is exhausted; the tiled-operand loop wins at the 16384^2 class (MI450 node, docker, 2026-11-26)

With the race fixed (the mode-2 wait plan no longer completes a dependency by counter saturation; see the wait-model notes), the one-operation-per-wave arrangement (`op1b`, `op1m`) was re-timed against the scheduled loop (`vsch`), the shipped kernel and the vendor at 16384^2 x 8192 and 8192^3 (paired sustained, zero-data cycles): `op1b` +17 % cycles, `op1m` +4.6 % cycles over `vsch` (random data +1 .. +2 % energy): the vendor's wave -> operand split is not a lever for our loop. The scheduler tokens on top of the recipe (`wmmawar` 16 / 48 / 64, `hoist` 16 / 128, `hzfill`, `ldahead32` 4 / 8, `wsink`, `slotfill`, `ldsink` 8; all bit-exact) change nothing (+-0.5 % cycles; `ldsink` +13 %). `vsch` against the shipped kernel is -1.6 .. -2.9 % at 16384^2 x 8192 and level or slightly behind elsewhere: not promoted.

What does move the loop is the operand layout of the A matrix: `vfour` (the 4-slot loop on A in 16 x 16-byte tiles - aiter-compatible - and B in our own layout, rows 3 / 4 exchanged per 32-row block then tiled - not aiter's `shuffle_weight_f4`; host `BPRESHUF=4`) with row-packed scales and the scheduler recipe (`..._vfour_mode2_msbg_sshuf_row1_vrow1_vsch`), bit-exact on 9 shapes and the hardware band check. Sustained, 2 sessions x 2 rounds, nJ per WMMA (shipped kernel / this loop / vendor BpreShuffle / vendor ABpreShuffle):

| shape | shipped | tiled loop | vendor B | vendor AB | tiled vs shipped |
|---|---|---|---|---|---|
| 8192^3 | 27.0 .. 27.3 | 26.8 .. 27.1 | 26.2 .. 26.7 | 24.3 .. 24.7 | -0.6 .. -1.2 % |
| 16384^2 x 4096 | 30.9 .. 31.1 | 30.6 .. 30.9 | 28.0 .. 28.4 | 27.5 .. 27.6 | -0.3 .. -0.8 % |
| 16384^2 x 8192 | 28.7 .. 29.1 | 27.7 .. 27.8 | 25.2 .. 25.5 | 24.1 .. 24.2 | -3.2 .. -4.3 % |
| 16384^2 x 12288 | 28.1 .. 28.2 | 26.5 .. 26.6 | 25.7 .. 25.8 | 23.4 .. 23.5 | -5.6 .. -5.8 % |
| 16384^2 x 16384 | 27.8 .. 28.0 | 26.3 .. 26.4 | 24.7 .. 24.9 | 23.0 .. 23.2 | -6.0 .. -6.2 % |

(zero-data cycles at 16384^2 x 8192: shipped 349 k, scheduled row-gather loop 282 k, tiled loop 295 k at a higher clock, vendor B 247 k, vendor AB 227 k). The tiled loop needs A (the activations) in the same tiles as the vendor's ABpreShuffle API: `choose_bf16_ab_shuffled` is the opt-in dispatch for such callers (at least 4 tiles per workgroup; the measured win is the 16384^2 class with K >= 8192, level with the shipped kernel elsewhere; `None` = no kernel of ours takes a tiled A there). Its loops are 8 KB each (two role loops, more than the 4 KB per-SIMD instruction store): the placement tuning (`tools/mi450/place_tune.sh`) is still to be done on hardware.

### 10.14 WMMA operand-reuse hints and the energy at the power cap (MI450 node, docker, 2026-11-26)

`matrix_a_reuse` / `matrix_b_reuse` let the matrix core keep an operand for the next WMMA. The vendor flags every pair that shares an operand (576 A + 320 B hints over the 1,024 WMMAs of its two role loops); the replica text derived from it had none. Paired sustained at 16384^2 x 8192, random data (nJ per WMMA; the all-zero-data control shows no difference, as expected): replica without hints 25.55 / 25.59, with the vendor's hint set 25.38 / 25.21 / 25.31 (-0.7 / -1.5 / -1.1 %, time -0.8 %), vendor 25.3.

Our emitter sets a hint only when the next line is a WMMA sharing a register (P_S3 674 A + 30 B hints, the scheduled loops 682 A + 8 B); `AMDC_WMMA_REUSE=wide` also flags pairs across LDS loads / waits (836 + 38, 828 + 10, 824 + 10 respectively); with the serpentine order (`_ord3`: A held for 4 WMMAs, B reversed at every turn; now also honoured by the 4-slot loops) the B hints rise to 146 .. 160. Measured (2 sessions x 2 rounds, nJ per WMMA, bit-exact first): no hints at all -> the emitter's hints: P_S3 29.00 -> 28.9 (-0.1 .. -0.9 %), scheduled loop 28.49 -> 28.2 (-0.7 .. -1.2 %); emitter -> wide: shipped kernel 28.97 -> 28.93, scheduled loop 28.20 -> 28.21, tiled-operand loop 27.76 -> 27.77 (0 %); wide + `_ord3`: shipped kernel 28.90 (-0.2 %), scheduled loop 28.56 (+1.3 %), tiled loop 28.10 (+1.2 %: the serpentine order shortens the fragment lifetimes the loop's schedule relies on). The extra hints are worth nothing on our kernels; the ~1 % of the replica is the first 70 % of the hints, which we already have.

### 10.15 Where the cycles go (by deletion), the tiled loop with fixed groups, and the aiter layouts (MI450 node, docker, 2026-11-26)

Stall attribution by deletion (accounting only: the result is wrong, only the time is read; zero data, 16384^2 x 8192, cycles = us x MHz; the replica variants are the vendor text with one instruction class removed from its two steady role loops):

| loop | base (k cycles) | no dscnt | no tensorcnt | no alu | no TDM issues | no TDM and no tensorcnt |
|---|---|---|---|---|---|---|
| vendor text (replica) | 249.8 | +2.5 % | +1.1 % | n/a | -12.4 % | |
| released replica (our compiler, vendor structure) | 255.7 | +5.6 % | +4.0 % | -0.4 % | -13.3 % | |
| row-gather scheduled loop | 280.4 | -0.2 % | 0.0 % | -1.3 % | -15.2 % | -17.5 % |
| tiled-operand loop + fixed groups | 286.1 | -2.1 % | **-16.5 %** | -2.0 % | -14.5 % | -20.7 % |

The vendor kernels with their steady-loop TDM issues removed: BpreShuffle 218.6 k (-12.5 %), ABpreShuffle 216.6 k (only -4 % of its 225.8 k). All the extras of our instruction stream together (+55 SALU, +27 `s_wait_alu`, +66 `s_set_vgpr_msb` per edge, inserted into the replica) cost +2.2 %. On the tiled-operand loop the `tensorcnt` waits cost 16.5 %, i.e. the stage landing is exposed (the TDM traffic costs 14.5 % against the vendor AB's 4 %); its stage depth equals the vendor's (3 stages in flight after each issue, 2 at the wait, ~190 WMMAs of lead time), a TDM cache policy per operand (activations `th 2`, weights `th 5`, `_thv`) is a null (-0.2 %), and one operation per wave (`op1m`) is +1.5 % slower. The fixed VGPR groups (`_vrg`: accumulators 8 per window, A sets in groups 1 / 2, B in 3 / 0, scales in group 0 because a WMMA reads its scale operands without the VGPR MSBs) cut `s_set_vgpr_msb` from 135 to 91 per edge and give -2.2 .. -2.4 % energy and -3.7 % cycles on the tiled loop (on the row-gather loop: -0.6 % energy, +3.5 % cycles).

The aiter layouts. The tiled-operand kernel takes aiter's ABpreShuffle inputs as they are (host `BPRESHUF=3`, metadata `.amdc_b_preshuffle: 3`: A and B in 16 x 16-byte tiles in natural row order, plain `shuffle_scale_f4` scales): the exchange of bits 3 / 4 of the row index that the swapped epilogue needs is folded into the epilogue's staging addresses (the lane's two 16-byte pieces at 16 g + 32 h instead of 32 g + 16 h), not into the weights' fragment reads (that variant is bit-exact but its b128 reads are 2-way bank-conflicted: +11.5 % energy); it costs nothing (27.18 vs 27.27 nJ per WMMA). The B-only kernel on aiter's BpreShuffle layout (host mode 6: tiled natural weights, row-major activations, plain SB) is bit-exact and 5.7 % behind the shipped kernel on our own layout (30.5 vs 28.8 nJ): the whole difference is its epilogue staging (the row-major activations ring's padding leaves 2 KB too little LDS for the normal chunk staging, the fallback `vchunk2` costs +10 % on any loop). A pad every two rows to fit the normal staging hangs on hardware (under analysis); a per-row pad of 8 bytes fits but has 2-way read conflicts.

### 10.16 Closing the large-shape TDM / epilogue gap and shipping aiter BpreShuffle & ABpreShuffle (MI450 / gfx1250, docker, 2026-11-28)

Four root-cause changes close the epilogue penalty on `BpreShuffle` (mode 6) and most of the 16384^2 steady-loop gap on both `BpreShuffle` and `ABpreShuffle` (mode 3), all verified bit-exact (including 16384^2 x 8192 512-row band checks):

1. **2-stage carry + dead-slot `pad272` epilogue (`_vcarry_vlite` on `pre3` rings)**: `_vfour` carried 4 stages across tile boundaries, keeping all 4 ring slots live during the epilogue and forcing a dedicated `EPIC` staging region (`_vchunk`: 8 small TDM stores with 6 `s_wait_tensorcnt 1` drains that serialized behind carried TDM loads in the single in-order `TENSORcnt` FIFO; `_vchunk2`: 16 half-width stores, +10 % penalty). Carrying 2 stages instead leaves slots 2 and 3 dead during the epilogue: widening `pre3` ring slots from 32 KiB to 34 KiB (`0x8800`, matching the vendor's stride) fits two `64 x 272`-byte staging halves directly in slots 2 and 3 (total LDS 288 KiB for `ABpreShuffle`, 296 KiB for `BpreShuffle`, <= 320 KiB; 2 TDM stores per wave instead of 8 or 16, 0 rotation VALU). On `16384^2 x 8192` zero-data attribution, `s_wait_tensorcnt` exposure drops from -16.5 % (47.2 k cycles) down to -4.3 % (12.8 k cycles).
2. **In-place peeled zero-C first step (`_zc`, `dead_moves_local` `VWriteSub` fix)**: passing `C = None` on the peeled first step's 32 WMMAs (`v_wmma_scale_f32_32x16x128_f4 ..., 0, ...`) and mutating the `declare_vars_undef` accumulator variables in place across the steady loop eliminates 1,024 (`P_S3`) to 1,674 (`vloop`) `v_mov_b32` zeroing and loop-copy instructions per workgroup (-1.3 .. -2.6 % sustained time, -1.0 .. -4.0 % energy).
3. **16 x 16 column-first block tile walk (`_rastc`) on 4-slot tiled loops**: at `16384^2` (`TX = 64, GYS = 4`), the plain row-strip walk streams all 64 weight column panels per pass and misses L2/MALL; `_rastc` walks `16 x 16` tile blocks down tile rows first (per-role `g1` descriptor emission frees 16 SGPRs so `ABpreShuffle` fits in 96 SGPRs), cutting zero-data steady cycles by -5.2 % (`299.8 -> 284.3 k` cycles) and sustained `16384^2 x 8192` time from `359.4` to `351.1 us`.
4. **`SCHED_MODE` bit 2 (`DISABLE_XDL_ARB_STALL = 1`, `kd` `sched_xdl_nostall` / `_xb2`)**: matching the vendor preamble (`hwreg(HW_REG_WAVE_SCHED_MODE, 2, 1), 1`) enables back-to-back XDL WMMA issue while preserving all `mode2` `s_wait_alu` waits, saving another -2.8 .. -3.2 % sustained time (`351.1 -> 341.3 us` on `ABpreShuffle`, `361.0 -> 354.3 us` on `BpreShuffle`).

Hardware probe of the 320 KiB LDS top (`probe_g1250_ldstop_c0..c3`, 1 and 20 launches, plus `bnat_vchunkd` at `327,680 B` on 4 x 4 clusters up to `8192^3`): all bit-exact (`bad = 0`), zero hangs — the earlier `_vchunkd` timeout was a wedged GPU left by the preceding `_padp` cross-row padding run; the interim `LDS_TOP` guard is retired.

Sustained paired measurements on MI450 / gfx1250 (docker, 2 s x 2 rounds, >= 10 s cool-down, microseconds per launch):

| shape | `P_S3` (old mode 1) | `P_S3_ZC` (`_zc_xb2`, mode 1) | `choose_bf16_aiter_b_shuffled` (mode 6) | vendor `BpreShuffle` | mode 6 vs vendor B | old `AB_V4` (mode 3) | `choose_bf16_ab_shuffled` (mode 3) | vendor `ABpreShuffle` | mode 3 vs vendor AB |
|---|---|---|---|---|---|---|---|---|---|
| 4096^3 | 13.53 | 13.13 | **13.48** | 12.84 | +5.0 % | n/a | **12.62** | 12.37 | **+2.0 %** |
| 8192^3 | 93.87 | 91.24 | **87.83** | 89.15 | **-1.5 %** | 90.70 | **84.38** | 82.91 | **+1.8 %** |
| 16384^2 x 4096 | 210.78 | 207.60* | **194.97** | 191.60 | **+1.8 %** | 204.37 | **188.69** | 186.88 | **+1.0 %** |
| 16384^2 x 8192 | 395.61 | 388.06* | **354.27** | 343.94 | **+3.0 %** | 370.56 | **341.31** | 329.06 | **+3.7 %** |
| 16384^3 | 753.85 | 741.93 | **679.75** | 673.06 | **+1.0 %** | — | **656.15** | 627.67 | **+4.5 %** |

(*`P_S3 + _zc` prior to `_xb2`.) `choose_bf16_aiter_b_shuffled` (`BPRESHUF=6`) accepts aiter's `BpreShuffle` weights directly, beats `P_S3` by 6.4 - 10.5 %, ties/beats vendor `BpreShuffle` at `8192^3` (-1.5 %), and stays within 1.0 - 3.0 % at `16384^2`; `choose_bf16_ab_shuffled` (`BPRESHUF=3`) cuts the `16384^2 x 8192` gap from +12.6 % down to +3.7 % (+1.0 % at K = 4096).

### 10.17 Compiler codegen & weaver pass optimizations: eliminating redundant branches, multiplies, MSB switches, and WAR drains (MI450 / gfx1250, docker, 2026-11-28)

Auditing the emitted assembly of `PCC_BF16_AB_RASTC` (6,839 instruction lines, 58 basic blocks, 34 `s_branch`, 73 `s_mul_i32`, 16 `v_mul_lo_u32`, 674 `s_set_vgpr_msb`, 291 `s_wait_alu` incl. 38 full `va_vdst == 0` drains) and `PCC_BF16_BNAT_RASTC` (6,921 lines, 85 `s_mul_i32`, 48 `va_vdst == 0` drains) exposed five compiler/codegen redundancies, fixed behind opt-in tokens (`_cfe`, `_cfopt`, `_mulshl`, `_tdmh`, `_whold8`, `_msbtie`):

1. **Empty-block forwarding, fallthrough branch inversion, and `bweave` cross-block passes (`kd` `cfclean`, `bweave::merge_linear_blocks`, `bweave::cross_block_cse`, atomic `SBarrierSignalSkip`)**: `gfx1250/emit.rs` previously gated empty-block forwarding (`thru`) and `CondGoto` fallthrough inversion (`next_label == Some(*target)`) on `exact` mode only, leaving 12 empty `else` blocks and 29 redundant `s_branch` instructions (`34 -> 5` `s_branch`, `-85.3 %`), while `bweave::cross_block_cse` eliminates duplicate pure single-def SSA operations across strictly dominating blocks on the unit graph.
2. **Power-of-two multiply strength-reduction & shift-chain folding (lowering token `mulshl`, `gfx1250::cse::fold_shifts`)**: `Op::MulI32` by $2^k$ lowers to 1-cycle `s_lshl_b32` / `v_lshlrev_b32` (`s_mul_i32` `73 -> 21` on mode 3 and `85 -> 30` on mode 6; `v_mul_lo_u32` `16 -> 6/7`) and consecutive constant left shifts `(x << k1) << k2` (`k1 + k2 < 32`, dead `SCC`) fold into one shift.
3. **Hoisting steady-loop TDM SGPR descriptor math ahead of `s_barrier_wait -1` (`_tdmh`)**: splitting `stage_prep` (before `s_barrier_wait -1`, inside the 4-WMMA barrier shadow) from `stage_fire` (immediately after `s_barrier_wait -1`) and single-clamping `key` removes ~20 SALU instructions from the post-barrier critical path (-2.0 % sustained time on both mode 3 and mode 6).
4. **Holding WMMA source registers (`wmmahold=8` / `_whold8`) + scheduler VGPR-window tie-breaking (`msbtie` / `_msbtie`)**: holding matrix source VGPRs across 8 WMMAs prevents LIFO scale-VGPR reuse (`va_vdst == 0` full matrix-core drains cut from `38 -> 22` on mode 3 and `48 -> 26` on mode 6), while `msbtie` clusters same-window `ds_load`s at equal `(start_cycle, height)` (`s_set_vgpr_msb` `694 -> 642` on mode 6, `674 -> 656` on mode 3; total lines `-167` on mode 3, `-257` on mode 6).

Sustained paired measurements on MI450 / gfx1250 (docker, 2.5 kW socket power cap, 2 s x 2 rounds, >= 10 s cool-down, microseconds per launch and nJ/WMMA; 512-row x 16384-col band checks at `16384^2 x 8192` = 0 wrong elements):

| shape | `choose_bf16_aiter_b_shuffled` (mode 6) | vendor `BpreShuffle` | **mode 6 vs vendor B** | `choose_bf16_ab_shuffled` (mode 3) | vendor `ABpreShuffle` | **mode 3 vs vendor AB** |
|---|---:|---:|---:|---:|---:|---:|
| 4096^3 | 13.30 us | 12.74 us | +4.4 % | **12.39 us** | 12.42 us | **-0.2 %** |
| 8192^3 | **85.01 us (24.98 nJ)** | 89.31 us (26.39 nJ) | **-4.8 % (faster)** | **82.90 us (24.37 nJ)** | 82.75 us (24.42 nJ) | **+0.2 % (-0.2 % nJ)** |
| 16384^2 x 4096 | **190.13 us (27.97 nJ)** | 191.41 us (28.20 nJ) | **-0.7 % (faster)** | **184.34 us (27.23 nJ)** | 186.15 us (27.51 nJ) | **-1.0 % (faster)** |
| 16384^2 x 8192 | **344.20 us (25.46 nJ)** | 343.58 us (25.41 nJ) | **+0.2 % (parity)** | **334.28 us (24.68 nJ)** | 327.49 us (24.18 nJ) | **+2.1 %** |
| 16384^3 | **666.86 us (24.71 nJ)** | 673.90 us (24.91 nJ) | **-1.0 % (faster)** | **642.83 us (23.87 nJ)** | 627.70 us (23.24 nJ) | **+2.4 %** |

### 10.18 Closing the remaining `4096^3` mode 6 and `16384^2` mode 3 gaps + non-persistent `< 256`-tile / `K < 2048` coverage (MI450 / gfx1250, docker, 2026-11-29)

Five targeted changes close the last gaps in the aiter `BpreShuffle` (mode 6) and `ABpreShuffle` (mode 3) tables and extend both dispatches to `< 256` tiles and `K < 2048` (`K >= 512`):

1. **1-tile/WGP non-persistent `vloop` (`M4_BF16_{AB,BNAT}_1T`, `4096^3`) + generalized `defer_g1_role`**: deferring group-1 descriptor construction into each role arm for `b_rowmajor` eliminates the SGPR preload retry (`G1250_NO_PRELOAD = &[]`), and dispatching `4096^3` (256 tiles = 1 tile/WGP) to non-persistent `vloop` drops mode 6 `4096^3` from `13.30 us` (`+4.4 %`) to **`12.49 us` vs vendor B `12.71 us` (`-1.7 %`, faster)**.
2. **Per-substep VGPR window pinning (`_sbg`, `regalloc.rs` `TwoPhase` `group_of` window bounds on `singles`) + serpentine B-reuse order (`_ord4`) + wide WMMA reuse hints (`_rwide`)**: pinning `slot_bases_y` to group 1 and `slot_bases` to group 2 cuts steady-loop `s_set_vgpr_msb` down to `70` (mode 3) / `68` (mode 6) and adds `matrix_b_reuse` hints at every row-group turn (`1,318` A + `142` B hints).
3. **Hoisting lean `stage_prep` out of the `s_barrier_signal -1 .. s_barrier_wait -1` shadow (`tdmh`, `whold12`)**: pre-adding tile base pointers (`pa + a_org`, `psa + sa_org`) once before the K-loop, collapsing `(key >> 1) << 4` to `key << 3`, hoisting `e_k = (e + 1) * 4 * ks_stage` once per 4-stage edge, and preparing descriptors during the quiet 8-WMMA tail of sub-step 0 (`wi = 24..31`) removes all SALU instructions from the 4-WMMA barrier shadow (`s_barrier_signal -1; 4x WMMA; s_barrier_wait -1; 2x tensor_load_to_lds`) and cuts steady-loop SALU from `107 -> 82` (`wmmahold=12` reduces `s_wait_alu` from `23 -> 15`).
4. **Pure-cycle (`DATA_ZERO=1`) and sustained paired results on MI450 / gfx1250 (`16384^2 x 8192` and `16384^3`, bit-exact 512-row band check = 0 wrong elements)**:
   - Pure cycles (`DATA_ZERO=1`, `16384^2 x 8192`): mode 3 **`212.88 .. 214.70 us` (`20.5 - 20.7 PF/s`) vs vendor AB `239.74 .. 240.96 us` (`-11.0 %`)**; mode 6 **`232.06 .. 234.48 us` (`18.8 - 19.0 PF/s`) vs vendor B `267.08 .. 267.37 us` (`-12.7 %`)**.
   - Sustained 2.5 kW power-cap (`SCALE_LO=124 SCALE_N=7`, 2 s x 2 rounds, 10 s cool-down, matched thermal state): mode 3 `16384^2 x 8192` **`333.9 .. 334.7 us` vs vendor AB `335.3 us` (`-0.3 .. +0.6 %`, parity)**, `16384^3` **`652.4 .. 655.9 us` vs vendor AB `647.0 us` (`+0.7 .. +0.8 %`)**; mode 6 `16384^2 x 8192` **`345.6 .. 348.6 us` vs vendor B `349.0 us` (`-0.5 %`)**, `16384^3` **`686.3 .. 689.4 us` vs vendor B `689.9 us` (`-0.3 %`)**.
5. **Non-persistent `< 256`-tile & `K < 2048` coverage for `choose_bf16_ab_shuffled` (mode 3) and `choose_bf16_aiter_b_shuffled` (mode 6)**: added `T256X128_BF16_{AB,BNAT}` (`256 x 128` 4 x 4 cluster for `4096 x 2048` / `2048 x 4096`), `T128_BF16_{AB,BNAT}` (`128 x 128`), `M4_BF16_{AB,BNAT}` (`256 x 256` 4 x 4 cluster), and `D_BF16_{AB,BNAT}` (`256 x 256` non-cluster), fixing `PipeBody` `pre3b_c` and `EPIW` `128x128` / `256x128` bounds; all verified bit-exact (`bad = 0`, including `K = 512` safe non-persistent).