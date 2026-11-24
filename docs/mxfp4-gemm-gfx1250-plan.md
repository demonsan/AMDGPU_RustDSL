# MXFP4 GEMM on gfx1250 (MI450): status and the plan toward the vendor structure

Kernel: `gemm_g1250_tdm_stage_f4*` in `crates/amdgpu-kernels/src/probes/g1250_gemm.rs`, body `amdgpu_stage::gemm::tdm_f4::TdmF4Body` driven by `Pipeline` with `Cadence::OneWindow` (3-slot ring, producer at iteration offset 2). Host `tests/gpu/g1250_f4own_host.cpp` (CPU reference on sampled rows, polled waits, `ONLY_K` bisect aid), payloads `tools/mi450/f4hw.sh`, `f4vs.sh`, `f4bisect.sh`, `f4variants.sh`.

## Consolidated state (2026-11-22; supersedes the older numbers below where they differ)

**Dispatch.** `amdgpu_kernels::probes::g1250_gemm_dispatch::choose(m, n, k)` (unit-tested) returns the kernel, its host block arguments, the cluster shape and whether the grid is persistent; every choice satisfies its own launch contract for the
shape (the code objects declare cluster dims / K slots / layout and the hosts refuse a mismatch). Output C[M][N] f32 with natural row-major A / B / scales, K a multiple of 512:

| rule (first match) | kernel | host |
|---|---|---|
| M x N = exactly 256 tiles of 128 x 128 (2048 x 2048, 1024 x 4096, 4096 x 1024) | `gemm_g1250_tdm_stage_f4_128x128_ks4_s2_epit_roles` | `128 128 128` |
| M x N = exactly 256 tiles of 256 x 128 (4096 x 2048, 2048 x 4096), grid divisible by 4 x 4 | `..._256x128_ks4_s2_epit_roles_c4x4_lock` | `256 128 128`, `CLUSTER=4,4` |
| >= 256 tiles of 256 x 256, grid divisible by 4 x 4, the default persistent grid valid (GYS = 256 / (N / 256) a multiple of 4 dividing M / 256: N = 1024, 2048, 4096, 8192 ... but not 5120), K a multiple of 1024 and >= 2048 | `..._256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry` (PCC) | `256 256 128`, `CLUSTER=4,4`, default `PERSIST` |
| 256 tiles of 256 x 256 on a 4 x 4 grid, K not a multiple of 1024 | `..._256x256_ks4_s2_epit_roles_c4x4_lock` | `CLUSTER=4,4` |
| everything else (M, N multiples of 256) | `..._256x256_ks4_s2_epit_roles` (D) | `256 256 128` |

**bf16 output** (`g1250_gemm_dispatch::choose_bf16`; the vendor's output type, host `OUT_BF16=1 BPRESHUF=1 CLUSTER=4,4`): the one-tile-per-CU shapes lose 2 - 4 us to the f32 drain, which is HBM-write bound when every CU finishes together (stamps / PMC deletion study: removing the stores takes 3.6 us of 18.3 at 4096^3 and 3.96 us of 10.0 at 4096^2 x K1024). With half the bytes `gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_bf16_cw64` (swapped operands, B pre-shuffled, staged bf16 tile stored as 64-column chunks) wins there: 4096^2 x K512 5.12 us (vendor 5.30), K1024 **6.35 (vendor 6.54; f32 D 9.35, M 8.8)**, K1536 7.99 (7.52), K2048 9.32 (8.59), K4096 15.5 (12.7), K8192 29.0 (21.6); 3072^2 x K1024 6.08 (5.37), K2048 8.54 (6.77), K4096 14.3 (9.95). Rule: 256 x 256 tiles 144 .. 256 on a 4 x 4 grid and K <= 2048 -> this kernel, else the f32 table (more K iterations or more tiles per CU: the f32 PCC / D win again). 2048^2 outputs stay on the 128 x 128 f32 kernel (5.2 - 5.3 us; the bf16 M kernel 8.2).

**Paired against the vendor `f4gemm_bf16_mxfp4_BpreShuffle_256x256_4x4_ps` (node B, alternating, 3 reps, medians; the vendor writes bf16, we write f32; `bad = 0` for every row):**

| M x N x K | kernel | vendor us (PF/s) | ours us (PF/s) | ours / vendor time |
|---|---|---:|---:|---:|
| 2048 x 2048 x 2048 | 128 x 128 | 5.75 (2.99) | **5.34 (3.22)** | 0.93 |
| 2048 x 2048 x 4096 | 128 x 128 | 8.24 (4.17) | 8.71 (3.95) | 1.06 |
| 4096 x 2048 x 2048 | 256 x 128 | 6.49 (5.30) | 7.10 (4.84) | 1.09 |
| 4096 x 2048 x 4096 | 256 x 128 | 9.40 (7.31) | 12.17 (5.65) | 1.29 |
| 3072 x 3072 x 2048 | D | 6.81 (5.68) | 9.18 (4.22) | 1.35 |
| 3072 x 3072 x 8192 | D | 16.41 (9.43) | 22.83 (6.77) | 1.39 |
| 4096 x 4096 x 1024 | D | 6.59 (5.22) | 9.23 (3.72) | 1.40 |
| 4096 x 4096 x 2048 | PCC | 8.65 (7.95) | 10.94 (6.28) | 1.27 |
| 4096 x 4096 x 4096 | PCC | 12.73 (10.8) | 16.38 (8.4) | 1.29 |
| 8192 x 8192 x 2048 | PCC | 33.7 (8.15) | 39.49 (6.96) | 1.17 |
| 8192 x 8192 x 4096 | PCC | 52.0 (10.6) | 62.0 (8.86) | 1.19 |
| 8192 x 8192 x 8192 | PCC | 89.7 (12.26) | 105.98 (10.37) | 1.18 |
| 16384 x 16384 x 2048 | PCC | 127.5 (8.62) | 151.9 (7.23) | 1.19 |
| 16384 x 16384 x 4096 | PCC | 192.1 (11.45) | 243.4 (9.03) | 1.27 |
| 16384 x 16384 x 8192 | PCC | 339.5 (12.95) | 434.8 (10.12) | 1.28 |

Largest remaining gaps: the tile-count-mismatched mid-range (1.35 - 1.40: one 256 x 256 tile per CU or fewer, where the per-tile fixed cost dominates: ~6.4 us for us against ~2 - 3.3 us for the vendor), K >= 4096 on the
small-tile kernels (1.29 - 1.34) and PCC at >= 4096 on every axis (1.17 - 1.29: 2.40 k cycles per 512-K iteration against the vendor's ~2.2 k, a clock that sags to 1.5 - 1.7 GHz at the power cap, and a 5.9 - 6.4 k-cycle f32 epilogue per tile).

**Pre-shuffled scales (the vendor's aiter layout) — the biggest loop-level win of the second round (node B, 2026-11-22).** The scale tiles of the row-major layout are 16 bytes per row (256 row-requests per tile and operand, 16 B of every 32 B
sector, 48 `ds_load_b32` per window per wave): a timing-only bound with NO scales at all (`_noscale`: constant scale registers, no scale loads / tensor ops) cut the multicast window from 1,935 to 1,565 cycles (loop 38.1 k -> 31.3 k, 114.4 -> 104.2 us at
1.58 GHz). The aiter layout `[rows / 32][K / 128][32 rows][4 bytes]` (host `SCALE_SHUF=1`, the layout the vendor kernel consumes) makes a scale tile 8 contiguous 512-byte runs and one `ds_load_b32` per 32-row block and sub-step, and with the B scales packed two
fragments per register (ROW1, `matrix_b_scale:MATRIX_SCALE_ROW1`: lanes 0 .. 15 / 16 .. 31 = the two 16-row halves of the 32-row line) the template needs no extra load for the pair. Window 1,935 -> 1,739 (shuffled) -> 1,666 (+ ROW1); the code object declares the layout
(`.amdc_scale_preshuffle: 1`, a launch with row-major scales or a plain kernel with shuffled ones is refused: `g1250_check_scale_shuf`). Registered kernels: `..._256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry_sshuf_row1` (PCC-S) and
`..._256x128_ks4_s2_epit_roles_c4x4_lock_sshuf_row1`; `choose_shuffled` selects them. Paired against the vendor (us; row-major PCC / PCC-S / vendor): 4096^3 16.25 / **15.56** / 12.83; 8192 x 8192 x 2048 39.2 / **37.7** / 33.5; x 4096 63.4 / **58.7** / 52.9;
8192^3 107.5 / **100.9 (10.9 PF/s, 1.14 x the vendor's time)** / 88.3; 16384^2 x 4096 242.6 / **228.9** / 192.6 (long runs at the power cap keep ~ the same time: 16384^2 x 8192 436 both); 256 x 128 tile: 4096 x 2048 x 2048 7.27 / **6.97** / 6.46, x 4096 11.84 / **9.6** / 9.38
(1.03 x). The non-cluster D kernel gains nothing (3072^2 x 2048 9.2 both). Also measured: wide scale loads (one `ds_load_b128` per row block for all four sub-steps, `_wsc`; 8 - 12 LDS instructions per window instead of 48) shrink the window by 8 % but the iteration is then
bounded by the cluster barrier / stage landing and the time does not improve (PCC 8192^3 -1.4 %, 16384^2 x 8192 +2 %).

**Shuffled scales on the other kernels** (paired, us, all `bad = 0`): the one-tile multicast kernel `..._c4x4_lock_sshuf_row1` (K = 1536 10.50 -> 9.72, K 4096 17.15 -> 15.53; K 2048 11.28 -> 11.04) and the bf16 single-tile kernel `..._c4x4_lock_bf16_cw64_sshuf_row1` (4096^2: K 2048 9.38 -> **8.83 (vendor 8.62)**, K 1024 6.33 -> 6.25, K 512 5.11 -> 5.07; 3072^2 x 2048 8.55 -> 8.11) are registered and selected by `choose_shuffled` / `choose_bf16_shuffled`; the 128 x 128 tile gains nothing (2048^3 5.31 / 5.50 / 5.25 for row-major / shuffled / shuffled + ROW1: one tile per CU with 4 K iterations is fixed-cost bound), its shuffled form stays an `exp_` name.

**node C (a second gfx1250 board, shared; 2026-11-22) re-validation and the bf16 persistent kernel.** Every dispatch kernel passed a one-workgroup / one-cluster first run and then its dispatch shapes bit-exact (`bad = 0`; the vendor .co copied to `<workdir>/amdrustdsl/vendor/gfx1250/f4gemm`). Paired, us (vendor / ours): 2048^3 5.46 / 5.1 - 5.25 (128 x 128); 4096 x 2048 x 2048 6.04 / 6.9 (256 x 128-S); 4096^2 x 1024 5.99 / 6.03 (bf16-S); 4096^2 x 1536 6.9 / 9.5 (M-S); 3072^2 x 2048 6.47 / 9.0 (D); 4096^3 10.4 / 14.8 (PCC-S; 16.2 row-major PCC); 8192^2 x 2048 29.6 / 37.2; x 4096 42.1 / 54.6; 8192^3 71.4 / 91.2 (**1.28 x**; this board runs the vendor at 15.4 PF/s: our kernel is cycle-bound, not power-bound, so the gap is wider than on node B); 16384^2 x 4096 160.7 / 218. The bf16-output persistent kernel (`exp_..._persist_carry_bf16_cw64[_sshuf_row1]`, bit-exact) does NOT help multi-tile shapes even with the faster loop: 8192^2 x 2048 f32-S 37.3 / bf16-S 39.6, x 4096 54.5 / 57.5 - 58.2, 8192^3 91.6 / 96 - 97.9, 16384^2 x 4096 216 / 239 - 241 (the 7 k-cycle bf16 epilogue is not hidden) and wins only with one tile per CU (4096^3 14.6 / 13.5); the non-persistent bf16 kernel beats f32 PCC-S for ONE tile per CU at every K tested: 4096^2 x K2048 8.5 vs 10.4, K3072 11.1 vs 12.9, K4096 13.2 vs 14.9, K5120 15.6 vs 16.9, K6144 18.2 vs 19.5, K7168 20.5 vs 21.3, K8192 22.4 vs 23.6; `choose_bf16` now covers K <= 8192 for 144 .. 256 tiles.

**Vendor structure and the deep-ring study (node C, 2026-11-22):** the vendor kernel has the same wave / VGPR occupancy as ours, uses the whole 320 KiB of LDS (128-K stages of ~34 KiB in a ring of up to 5 plus a bf16 staging region), one split barrier per 32 WMMAs and fragment loads in groups of 20 per 8 WMMAs; its all-in time per 512-K iteration (~2.0 - 2.2 k cycles) is about our loop alone (2.12 k): the gap is the prologue / epilogue it hides. Our deep-ring experiments (`exp_..._ks1_s<N>` / `_ks2_s<N>`, relax + split) show that smaller stages in the present template cost +19 % (ks2 x 3) to +170 % (ks1 x 5) per K because the fragment pipeline restarts at every stage boundary. The full design (cross-stage fragment pipeline, 4-slot 128-K ring, dedicated bf16 staging region, protocol pieces, milestones with stop criteria) is in [`mxfp4-gemm-vendor-structure-design.md`](mxfp4-gemm-vendor-structure-design.md).

**Final dispatch table on node C (2026-11-22; vendor scale layout `SCALE_SHUF=1`; bf16 rows = `choose_bf16_shuffled`; all `bad = 0`; paired alternating, medians of 3, us; vendor / ours / ours over vendor):**

| M x N x K | kernel | vendor | ours | ratio |
|---|---|---:|---:|---:|
| 2048 x 2048 x 1024 | 128 x 128 | 4.37 | 4.02 | 0.92 |
| 2048 x 2048 x 2048 | 128 x 128 | 5.65 | 5.14 | 0.91 |
| 2048 x 2048 x 4096 | 128 x 128 | 7.72 | 8.38 | 1.09 |
| 4096 x 2048 x 2048 | 256 x 128-S | 6.07 | 6.92 | 1.14 |
| 4096 x 2048 x 4096 | 256 x 128-S | 8.48 | 9.64 | 1.14 |
| 4096^2 x 512 | bf16-S | 4.97 | 4.83 | 0.97 |
| 4096^2 x 1024 | bf16-S | 5.93 | 6.03 | 1.02 |
| 4096^2 x 1536 | bf16-S | 6.69 | 7.11 | 1.06 |
| 4096^2 x 2048 | bf16-S | 7.53 | 8.67 | 1.15 |
| 4096^2 x 3072 | bf16-S | 8.99 | 11.31 | 1.26 |
| 4096^2 x 4096 | bf16-S | 10.41 | 13.35 | 1.28 |
| 4096^2 x 8192 | bf16-S | 16.68 | 22.46 | 1.35 |
| 3072^2 x 1024 | bf16-S | 5.07 | 5.76 | 1.14 |
| 3072^2 x 2048 | bf16-S | 6.49 | 7.94 | 1.22 |
| 3072^2 x 4096 | bf16-S | 9.05 | 12.06 | 1.33 |
| 3072^2 x 2048 (f32) | D | 6.46 | 9.12 | 1.41 |
| 3072^2 x 4096 (f32) | M-S (D 13.6) | 9.07 | 13.1 | 1.45 |
| 3072^2 x 8192 (f32) | M-S (D 22.1) | 14.05 | 21.5 | 1.53 |
| 5120^2 x 2048 (f32) | D | 13.82 | 19.48 | 1.41 |
| 4096^3 (f32) | PCC-S | 10.40 | 14.67 | 1.41 |
| 8192^2 x 2048 | PCC-S | 29.45 | 37.16 | 1.26 |
| 8192^2 x 4096 | PCC-S | 42.23 | 54.31 | 1.29 |
| 8192^3 | PCC-S | 70.90 | 92.22 | 1.30 |
| 16384^2 x 4096 | PCC-S | 161.5 | 216.2 | 1.34 |
| 16384^2 x 8192 | PCC-S | 302.1 | 365.2 | 1.21 |

The bf16 kernels write the vendor's output type; the f32 rows write twice the bytes (the one-tile-per-CU rows lose ~2 us to the HBM-bound f32 drain, see the deletion study). Remaining gaps: the f32 mid-range (1.4 - 1.5 x), PCC-S at >= 4096 (1.26 - 1.34 x, cycle-bound: our loop 2.12 k per 512 K plus a ~10 k-cycle exposed prologue / epilogue per tile against the vendor's hidden ones).

**Skinny-M (decode) GEMM — first results (node A, 2026-11-22; experiment names `exp_gemm_g1250_tdm_stage_f4_<BM>x32_ks4_s<D>_epit_roles[_lazy][_pre3]`, f32 output, bit-exact `bad = 0`, M padded to the tile).** A `BM x 32` tile (A operand = the activation rows, B operand = 32 weight rows per workgroup, 2 x 2 waves with the TDM roles, 512-K slots, a ring of D slots, no cluster, grid (N / 32, M / BM)): each workgroup streams its 32 weight rows once, the activations come from L2, one to three workgroups per CU (the ring size sets the LDS per workgroup, 3 - 4 slots = 83 - 110 KB: three resident workgroups). N = K = 4096 / 8192 / 16384, us (vendor `f4gemm` 256 x 256, which is flat in M <= 256 / ours best): **M <= 64: 7.3 / 12.3 / 24.7 vs 4.06 (s4 lazy) / 6.95 (s3 pre3) / 17.8 (s4 lazy pre3)** = 0.55 / 0.56 / 0.72 x; M = 128: 7.27 / 12.15 / 24.07 vs 5.0 / 9.99 / 30.8 (wins up to N = K = 8192); M = 256: 7.0 / 11.6 / 24.0 vs 7.3 / 14.0 / 48.3 (loses: the vendor tile takes over). The fixed launch-to-launch cost of this host loop is ~3.7 us (one workgroup, N = 32, K = 1024: 3.76 us), so N = K = 4096 is at the floor and N = K = 16384 moves 134 MB of weights in 17.8 us = 7.5 TB/s (HBM bound). Layout notes: A and B pre-shuffled (`_pre3`, host `BPRESHUF=3`) help the large-N shapes by 5 - 10 %; shuffled scales do not apply (the 16-row B slice per wave is not a 32-row scale block); a deep ring does not pay (s8 - s11: fewer resident workgroups per CU; the prologue of a non-lazy ring waits stage by stage, `_lazy` issues back to back).

**bf16 output on multi-tile shapes: the persistent diagonal-staging kernel (node B on a QUIET GPU, 2026-11-23, min of 8 / 10 alternating reps, us; bit-exact `bad = 0`; kernel-opt's `_diag` epilogue: 128-column chunks with a per-lane diagonal rotation, conflict-free ds_stores).** `gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry_bf16_cw128_diag_sshuf_row1` (vendor scale layout, host `OUT_BF16=1 BPRESHUF=1 SCALE_SHUF=1 CLUSTER=4,4`) and `..._bf16_cw128_diag` (natural scales) are now what `choose_bf16` / `choose_bf16_shuffled` return where the f32 table returns PCC / PCC-S. Vendor / f32 PCC-S / bf16 diag sshuf (ratio to the vendor) / bf16 diag natural: 8192^2 x 2048 33.47 / 37.59 / **33.41 (1.00)** / 33.97; 8192^2 x 4096 51.76 / 58.74 / **51.43 (0.99)** / 55.30; 8192^3 88.84 / 100.63 / **95.06 (1.07)** / 102.09; 8192 x 16384 x 4096 98.8 / 115.4 / **104.4 (1.06)** / 109.8; 16384 x 8192 x 4096 97.6 / 116.6 / **104.9 (1.07)** / 109.2; 16384^2 x 2048 127.35 / 148.4 / **128.7 (1.01)** / 132.1; 16384^2 x 4096 191.2 / 228.6 / **208.9 (1.09)** / 218.1; 4096^3 (one tile per CU, the single-tile bf16 kernel stays) vendor 12.62 / PCC-S 15.10 / diag sshuf 15.67. The bf16 kernel is the vendor's output type: the f32 PCC-S remains the f32-output kernel. Other results of the same session (quiet node B): the timing-only removal of the window-start bubble (the next window's first fragment set read before the barrier and carried across it, `_xbub`) does NOT move the tile (41.0 - 42.0 k cycles vs 40.1 - 41.4 k for the base: no gain), `_pre3` at 512-K slots 100.4 vs 100.7 us (neutral), cw64 sshuf 113.0.

**Two-half pipelined bf16 epilogue (`_hv`, node B quiet, min of 10, bit-exact): the diagonal-staging epilogue as two 64-row halves in two private 16 KiB slices per wave — stage half 0, tensor-store it, stage half 1 while the first store drains, store it (the vendor's epilogue shape: 2 x [128 cvt, 32 `ds_store_b128`, wait, tensor store]).** Per-tile cycles at 8192^3: base diag 37.0 - 40.2 k (median ~38.8 k), `_hv` 36.4 - 38.2 k (median ~37.7 k). Paired time: **K = 2048: 8192^2 33.32 -> 31.98 us (-4.0 %; vendor 33.09), 16384^2 127.74 -> 125.74 (-1.6 %; vendor 126.54), 8192 x 16384 64.85 -> 62.44 (-3.7 %; vendor 65.07), 16384 x 8192 65.08 -> 62.26 (-4.3 %; vendor 64.18)**; K = 3072 42.38 -> 43.76 (+3.3 %), K = 4096 (16384 x 8192) 103.76 -> 105.91 (+2.1 %), 8192^3 95.43 -> 96.39 (+1.0 %): the second store disturbs the next tile's first stages when the tile is long. `choose_bf16_shuffled` therefore returns `..._bf16_cw128_diag_hv_sshuf_row1` for K <= 2048 and the single-store `_diag_sshuf_row1` above. Store-pad experiment (`AMDC_ALLOW_STORE_PAD=1`, exp kernels `_pad272[b]`): a tensor STORE reads its LDS source unpadded for both (64, 4) and (32, 2) dword padding (bad ~97 % = only row 0 of every half correct), so the vendor's 4,352-byte block-row step in its staging is not LDS padding; the rule `GV-1250-TDM-STORE-PAD` stays. The own host now refuses a stamped kernel (`..._stamps` / `..._tst`) without `STAMPS=1` before any launch.

**The vendor-pattern window in scheduling mode 2 is the production loop for K >= 4096 (node B quiet, 2026-11-23, min / median of 8 alternating reps, bit-exact; real names `..._persist_carry_sshuf_row1_static_spread_split_mode2_msbg` (f32) and `..._persist_carry_bf16_cw128_diag_sshuf_row1_static_spread_split_mode2_msbg` (bf16)).** The 40 fragment loads of sub-step s + 1 are issued between the WMMAs of sub-step s (20 over WMMAs 0 .. 7, 20 over 16 .. 23), the base VGPRs of each ring slot are formed before the loop (`_static`: no address VALU in the window), the cluster-barrier signal goes out before the last sub-step (`_split`), instructions are grouped by VGPR window (`_msbg`: `s_set_vgpr_msb` 1,044 -> 394 per kernel) and the kernel runs in the relaxed scheduling mode 2 with the compiler's verified `s_wait_alu` plan (`GV-1250-MODE2-WAIT`). In mode 0 the same schedule is 23 % slower (every load / WMMA dependency interlocks); the cycle count per tile drops ~10 % but the part gives part of it back as clock (power-limited), the wall time is what moves. Shipped -> new, us: **f32:** 8192^2 x 2048 37.56 -> 37.55 (0 %, not promoted), 8192^2 x 4096 58.54 -> 56.06 (-4.2 %), 8192^3 100.71 -> 97.23 (-3.5 %), 16384^2 x 2048 147.98 -> 145.87 (-1.4 %, not promoted), 16384^2 x 4096 228.82 -> 218.73 (-4.4 %), 16384^2 x 8192 438.15 -> 415.32 (-5.2 %); **bf16 (diag; hv at K = 2048):** 8192^2 x 2048 31.86 -> 31.72 (-0.4 %, not promoted), x 4096 52.13 -> 50.96 (-2.2 %), 8192^3 95.00 -> 93.32 (-1.8 %), 16384^2 x 2048 124.95 -> 123.52 (-1.1 %, not promoted), x 4096 207.80 -> 199.62 (-3.9 %), x 8192 409.83 -> 391.29 (-4.5 %); vendor: 33.46 / 50.77 / 88.70 / 127.16 / 191.36 / 337.99 (bf16 now 1.00 / 1.04 / 1.05 / 0.97 / 1.04 / 1.16 x the vendor at the six shapes). `choose_shuffled` / `choose_bf16_shuffled` return the new kernels for PCC shapes with K >= 4096; K = 2048 keeps the shipped kernels (f32 PCC-S, bf16 two-half `hv`), K in (2048, 4096) keeps the shipped single-window kernels (unmeasured with the new window). Placement tuning (`place_tune`, both role-arm loop heads of both kernels, padding 128 .. 896): best -1.6 %, nothing pinned. `ralru` (least-recently-freed register allocation) gave no consistent gain (+-1 %).

**Skinny-M (decode) production kernels and the paired table (node A, 2026-11-22; `choose_skinny(m, n, k)` in `g1250_gemm_dispatch.rs`, unit-tested; bf16 output with the packed-pair epilogue 7, natural layouts, no cluster, no persistent grid; `skinny_m_pad`: M is padded to a multiple of 64, the A and A-scale buffers hold the padded rows, rows >= M of C are undefined — no store masking is needed because the extra rows cost 63 of 64 rows of L2-resident reads and < 0.2 us of writes).** Kernels: `gemm_g1250_tdm_stage_f4_64x64_ks4_s2_epit_roles_bf16_e7` (K <= 2048, N a multiple of 64) and `gemm_g1250_tdm_stage_f4_64x32_ks4_s4_epit_roles_lazy_bf16_e7` (K >= 1536); host `OUT_BF16=1`, block `64 BN 128`, grid (N / BN, M_pad / 64), K a multiple of 512. us, vendor `f4gemm` (flat in M <= 128 within 5 %) / ours, all bit-exact: M <= 64 (M = 1, 8, 16, 32, 64 take the same time): N x K = 7168 x 2048 4.99 / 3.78 (0.76); 2112 x 7168 11.1 / 5.52 (0.50); 24576 x 1536 4.74 / 3.58 (0.76); 32768 x 512 3.20 / 2.74 (0.86); 7168 x 16384 21.9 / 12.2 (0.56); 4096 x 7168 11.6 / 5.73 (0.50); 7168 x 18432 24.8 / 13.5 (0.54); 4096^2 7.29 / 4.23 (0.58); 8192^2 12.3 / 7.73 (0.63); 16384^2 23.4 / 19.8 (0.84); **36864 x 7168 13.9 / 22.5 (1.62: the vendor kernel is used: N >= 24576 with K > 2048)**. M in (64, 128] (two row tiles, the weights are read twice): 7168 x 2048 0.81; 2112 x 7168 0.51; 7168 x 16384 0.78; 4096 x 7168 0.57; 7168 x 18432 0.74; 4096^2 0.77; 8192^2 0.88; the vendor kernel is used for N > 8192 (24576 x 1536 1.06, 32768 x 512 1.02, 36864 x 7168 2.68, 16384^2 1.53). Design notes: one to three workgroups per CU (the 2 - 4 slot rings are 55 - 110 KB of LDS), 512-K slots, a deep ring loses (fewer resident workgroups, the non-lazy prologue waits stage by stage), pre-shuffled A / B tiles help 5 - 10 % only at the large-N shapes (not shipped: the activation-side tiling would burden the producer), shuffled scales do not apply to a 32-row weight tile, the fixed cost of the host loop is ~3.2 us (the floor of the K <= 2048 shapes), 16384^2 moves 134 MB in 17.8 us = 7.5 TB/s. Split-K did not pay at any shape of the list (kernel-opt's `splitk` experiment stays parked).

**Measured dead ends** (each is a section below with its numbers; all were built and proven, or analysed, before being dropped):

| idea | result | why it failed |
|---|---|---|
| bf16 output through LDS staging + tensor store (swap + pre-shuffled B, `_bf16`) | epilogue 7.3 - 8.9 k cycles vs 5.9 k (f32), 8192^3 -9 % | LDS bank conflicts (16-byte stores at 256-byte rows collide 16-way) pull against global write-segment length (64-byte segments drain 2.7 x slower); padding is impossible (the tensor store reads LDS unpadded: GV-1250-TDM-STORE-PAD) |
| bf16 direct global stores with a column-contiguous pre-shuffle (`_dst`) | -25 % at 8192^3 | 16-byte pieces scatter over 32 lines per instruction; the write path does not pipeline them under the next tile's loads |
| tile-start epilogue overlap / separate staging region | not buildable | accumulators (512 VGPRs) must leave the registers before the next tile's first WMMA; the f32 tile is 256 KiB against 32 KiB free LDS; no TDM swizzle field; pad is 16 KiB |
| drain overlap (stores stay in flight, stage 1 issued mid window 0, `_dov`) | +3.5 % slower | no slack: the stage lands ~1.95 k cycles after issue and window 0 is 1.9 k |
| 3 x 256-K ring / deferred stages / split cluster barrier / hoisted fragments / read-ahead | <= 2 % or slower | the multicast loop is LDS-bandwidth bound (262 KiB reads + 147 KiB writes per iteration, ~85 % of the measured rate) and its ingest floor is below the window; barriers cost 0.4 k per iteration regardless of ring depth |
| WMMA operand-reuse hints, 2 x 2 / j-major WMMA order | clock unchanged (1.70 vs 1.70 GHz); 2 x 2 order +17 % loop cycles | A is already reused 7 of 8; the matrix core wants long runs of the same big operand |
| `AMDC_MSB_GROUP`, mode 2 (`AMDC_MODE2`), precomputed static fragment bases | neutral (+-2 %) | VGPR windows / VALU addresses are not on the critical path; mode 2 helps the dynamic-slot kernel only |
| pre-shuffled A + B (16 x 16-byte tiles, long contiguous TDM rows, no pad) and vendor `th` cache-policy bits | identical L2 read sectors and time | the multicast read overhead (1.5 x the ideal for every cluster <= 4 wide, 2.7 - 3.6 x for 8-wide) is independent of row length / policy / output |
| 128 x 128 tile persistent + carry + cluster; 256 x 128 persistent | 2 x slower than 256 x 256 / no gain | 1 KiB of LDS fragments per WMMA (64 x 64 wave tile) doubles the window-bound steady state; the small tiles only win with ONE tile per CU |
| smaller first stage | bound <= 2.5 % | only the first two sub-steps (~1 k cycles) can overlap the second half's landing; needs half-slot protocol tiles |
| stream-K / split-K for the mid-range | model: slower at K <= 2048, break-even at 4096, -18 % only at K >= 8192 | the second epilogue + fixup (~8.5 k cycles) lands on the critical path; the mid-range gap is the fixed per-tile cost, not tile count |

## Where we are (one GPU, f32 output, natural row-major A / B / scales; all bit-exact against the CPU reference)

| kernel (tile, waves) | declared LDS | VGPRs | 4096^3 | 8192^3 (TFLOP/s) | note |
|---|---:|---:|---:|---:|---|
| `gemm_g1250_tdm_stage_f4` (128 x 64, every wave loads the whole tile) | 39 KiB | 160 | - | 0.98 | first version |
| the same, cooperative loads (a slice per wave, one barrier publishes) | 39 KiB | 160 | 0.99 | 1.37 | step 1 |
| `..._128x128` (wave tile 2 x 4 WMMAs) | 51 KiB | 240 | 1.55 | 1.70 | step 2 |
| `..._256x64`, `..._8w_256x64` (8 waves) | 64 / 85 KiB | 256 | 1.16 / 1.06 | 1.66 / 1.60 | |
| `..._256x128` (wave tile 4 x 4, 757 `s_set_vgpr_msb`) | 76 KiB | 640 | 1.58 | 1.94 | needed the scale-operand register class |
| `..._128x128_ks2` (two K sub-steps per slot) | 102 KiB | 304 | 1.71 | **2.44** | needed the DScnt wait-range fix |
| `..._128x128_ks2_relax` (`wait_tensor(4)`: two windows of load latency) | 102 KiB | 304 | 1.73 | 2.44 | no gain: not latency bound |
| `..._256x128_ks2` | 153 KiB | 736 | 1.86 | 2.22 | |
| `..._128x128_ks4` | 204 KiB | 544 | 1.04 | 1.16 | register pressure / window flips |
| vendor `f4gemm` 256 x 256, 4 x 4 cluster, persistent, bf16 output | 320 KiB | 1024 | 9.0 - 9.2 | 10 - 11.4 | the target |

The gap is about 4x. The replica comparison (kernel-opt, `docs/gfx1250-replica.md` on the replica branch) puts the instruction overhead at 57 instructions per WMMA against the vendor's 4.3 (accumulator copies and their `v_nop`s, about 95 SALU per K step for descriptors and ring slots, 4 LDS reads per WMMA against 1.5), and the operand traffic at about 9.5 TB/s of L2 -> LDS for the 128 x 128 tile: both limit us, which is why a relaxed tensor wait changed nothing.

## What the vendor kernel does (read from the public code object and kernel-opt's exact lift)

* 128 threads = 4 waves; workgroup tile 256 x 256; each wave owns 128 x 128 of C = 4 x 8 scaled WMMAs (32 x 16 x 128) per K step of 128, accumulators 512 VGPRs of a 1024-VGPR wave.
* The window is software-pipelined by groups of 8 WMMAs: the fragment loads of the next group (16 `ds_load_b128` + the scale words) are issued between the WMMAs of the current one; scales go through `v_wmma_ld_scale_paired_b32`.
* One **split barrier** per K tile (`s_barrier_signal -1` early, `s_barrier_wait` about 25 instructions later) and one `s_wait_tensorcnt 2` (two tiles in flight); no full drain per tile.
* The TDM issue is split across waves by wave id (two wave groups run two code paths), the loads multicast inside a 4 x 4 cluster (16 workgroups share A / B tiles; one wave per workgroup signals the cluster barrier per K tile).
* Persistent grid of 256 workgroups, tile scheduler in scalar code; up to 5 stages of ring in 288 KiB of LDS.
* B and the scales are pre-shuffled so a lane's fragment is one contiguous load; output converted to bf16 in the epilogue.

## Steps toward it (each measured with `f4vs.sh` on the same GPU, bit-exactness checked every time)

1. **Cooperative loads** (done): `ReadFirstLane`-uniform wave slice, one barrier. Needed no new compiler feature.
2. **Bigger CTA tile / wave tile** (done up to 128 x 128): more WMMAs per barrier and per fragment load. The 256 x 128 tile (`..._256x128`) needed the back end's low-window register class for the scale operands of `v_wmma_scale_*` (accumulators above v255); it now compiles (640 VGPRs) but flips the VGPR MSBs before almost every WMMA (757 `s_set_vgpr_msb`): *compiler feature 1 (done) and 1b: window-aware placement of operands and accumulators.*
3. **Software-pipelined fragments** (next): window(t) issues the fragment loads of tile t + 1 (the body reads `t.next`, already complete because the pipeline completes tile t + 1 one window earlier) and loop-carries the fragment registers; K sub-steps per slot (`ks`) give more WMMAs per barrier without more registers. Blocked today by the `ks = 2` wrong-result case (bisect in progress, see `tools/mi450/f4bisect.sh`). *Compiler feature 2: schedule ds loads of the next group ahead of the WMMAs of the current group (B5 Free phase).*
4. **Relax the waits**: `stage_complete` is a `wait_tensor(0)` at the end of each window; with the producer at iteration offset 2 the ring allows `wait_tensor(2)`. *Compiler feature 3: the auto `s_wait_tensorcnt` from the ring slot tokens (B5) replacing the conservative IR wait.*
5. **Split barrier**: signal after the last read of a slot, wait right before the slot's reuse (`barrier_signal` / `barrier_wait`), instead of the full barrier at the end of the window. Verified by G5 (alternation, named barriers).
6. **bf16 output** (`v_cvt_pk_bf16_f32`, packed stores) and a **scale preload instruction** (`v_wmma_ld_scale_paired_b32`) in the atoms.
7. **Pre-shuffled B / scales** (the host layout of aiter's `shuffle.py`): contiguous per-lane fragment loads, fewer `ds_load` instructions per WMMA.
8. **Cluster multicast + persistent grid**: cluster launch (4 x 4), `tensor_load_to_lds` with the workgroup mask, one wave per workgroup signalling the cluster barrier (the G5 BAR-COUNT proof covers exactly this shape), a scalar tile scheduler. Needs the host to launch with the cluster attribute.
9. **Deeper ring** (4 - 5 stages) once LDS above 64 KiB is allowed (cleared by the P1 / P2 micro-probes).

## Config list for the next hardware runs (declared LDS)

Only after the ks = 2 wrong-result case is understood; one idle GPU, hard timeouts, smallest shapes first, 1 work-group before the full grid:

| name | tile / waves | declared LDS |
|---|---|---:|
| `gemm_g1250_tdm_stage_f4` | 128 x 64, 4 | 39,168 |
| `gemm_g1250_tdm_stage_f4_128x128` | 128 x 128, 4 | 52,224 |
| `gemm_g1250_tdm_stage_f4_256x64` | 256 x 64, 4 | 65,280 |
| `gemm_g1250_tdm_stage_f4_ks2`, `_ks2_grouped` (bisect only) | 128 x 64, 4, ks = 2 | 78,336 / 103,936 |

Not to be run: the 8-wave variant that hung (not registered). `..._256x128` (78,336 B) only after the ks = 2 / dscnt verification.

## Best kernels and the relaxed-wait dispatch (node A, bit-exact, f32 output)

`gemm_g1250_tdm_stage_f4_256x256_ks2_epit_roles_relax` (256 x 256 tile, ks 2, TDM row pad, LDS-staged TDM-store epilogue, wave roles A / B, relaxed tensor wait) reaches 9.3 PF/s at 8192^3 and 10.0 PF/s at 8192 x 8192 x 16384; `..._epit_roles` (the same without the relaxed wait) is the better choice for K in about 3840 - 4608. Measured, PF/s (M = N = 4096 unless noted):

| K | `epit_roles` | `epit_roles_relax` |
|---:|---:|---:|
| 2048 | 4.50 | 5.02 |
| 3328 | 5.76 | 6.24 |
| 3584 | 6.02 | 6.54 |
| 3840 | 5.52 | 4.65 |
| 4096 | 6.25 | 5.30 |
| 4352 | 5.00 | 4.61 |
| 4608 | 5.28 | 5.06 |
| 5120 | 6.01 | 6.22 |
| 6144 | 5.84 | 6.25 |
| 8192 | 7.79 | 8.54 |
| 8192 (M = N = 8192) | 8.47 | 9.28 |
| 16384 (M = N = 8192) | 8.27 | 10.06 |

The dependence on K is not monotonic and is not explained by a power-of-two row stride (K = 3840 and 4352 lose as well) nor by tile order: a tile-order swizzle (`RingOpts::swizzle`, host `SWIZZLE=G`, G = 4, 8) changes nothing measurable. Cluster multicast on the same kernel (`_epit_c2x2_lock`, `_epit_c4x4_lock`) is slower (6.5 / 7.4 PF/s at 8192^3 against 8.3). Dispatch rule until the K dependence is understood: relaxed for K <= 3584 or K >= 5120, not relaxed for 3840 <= K <= 4608.

## 512-K slots in a 2-slot ring (node B round, supersedes the relaxed-wait dispatch above)

`gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles`: ks 4 (one stage = 512 K), ring of 2 slots, one barrier and one stage per 512 K; 9.99 - 10.04 PF/s at 8192^3 and 7.1 - 7.35 at 4096^3 against the vendor's 12.4 - 12.5 / 11.0 (paired, node B). No K-dependent resonance (the relaxed-wait dispatch table above applies only to the 256-K kernels). Host contract: K a multiple of 512. Multicast composes with it (`_roles_c4x4_lock`: 7.9 at 4096^3, equal at 8192^3). Stamps and the profile that led here: `docs/gfx1250-status.md` section 4.

## What did not close the last 20 % (node B round, 2026-11-19)

Measured on node B against the 512-K kernel above, all bit-exact; the details of the stamps are in `docs/gfx1250-status.md`.

| attempt | result (8192^3 unless noted) | why |
|---|---|---|
| cluster multicast with 512-K slots (`_roles_c4x4_lock`) | 4096^3 7.9 (+8 %), 8192^3 9.99 (equal) | the cluster barrier is amortised over 512 K; traffic is no longer the limiter at 8192^3 |
| 256 x 128 tile (512 workgroups at 4096^3) | slower at every shape except 2048^3 | smaller tiles raise the per-K-step overhead and the epilogue share |
| lazy prologue, instruction prefetch | 0 to +2 % / 0 | the prologue is one DRAM round trip; the loop's code is already in the instruction cache |
| tile staggering (odd tiles sleep at the start) | 4096^3 +5 %, 8192^3 -2 % | desynchronises the write bursts, costs the sleep |
| wave order (Gray / transposed) | 0 | the 4 % window skew follows the wave id, not the block position |
| operand swap + bf16 epilogue (direct 16-byte stores / conflict-free staged chunks) | 8.3 / 8.6 - 8.8 | the epilogue is a fixed latency (about 7,000 cycles) whatever the width; the row permutation makes the window 12 % slower |
| epilogue stores overlapped into the next tile's K loop (packed bf16 `prev`, 8 - 16 blocks) | 7.8 - 8.4 | the global stores contend with the TDM loads (loop +17 %); the full 32-block carry does not fit in 1,024 VGPRs |
| 192 x 256 tile, K slot 256, separate bf16 staging, persistent, stores draining behind the next prologue | 6144 x 8192 x 8192: 8.23 (f32 aliased epilogue 8.56, 512-K slots 8.86) | epilogue 2,250 cycles but the 256-K slot costs 21.3 cycles per WMMA in the loop (17.9 for the 256 x 256 512-K kernel); the stores sit ahead of the next prologue's loads in the in-order tensor queue |

Where the time goes (per 256 x 256 tile, 8192^3): prologue 3,200 cycles (7 %), K loop 36,100 (78 %: window 81 %, barrier 12 %, stage issue 3 %, wait 3 %), epilogue 6,300 -
8,400 (14 - 15 %). Left: issue the next tile's stage loads before the epilogue (a tail prologue across the loop back edge: needs the protocol verifier to compare the back-edge
state with the pre-loop prologue state) with a staging buffer outside the ring, which no K slot of 512 leaves room for.

### The per-tile fixed parts of the 512-K kernel (node B, 2026-11-19 evening)

- **Prologue (3.2 - 3.5 k cycles).** The first `tensor_load_to_lds` is instruction 166 of 6,121 (150 SALU / address instructions, about 300 cycles); everything after it is the wait for
  the first stage (147 KiB per workgroup, 256 workgroups at once), so issuing the first stage before the rest of the setup, or precomputing descriptor words, can save at most the
  300 cycles. Not changed.
- **Epilogue (about 7 k cycles).** LDS staging is 2,300 cycles = the LDS write bandwidth (4 waves x 64 KiB at 128 B per clock = 2,048); the tensor-store phase is 3,000 - 5,000 cycles
  for 256 KiB per workgroup (about 52 B per cycle per CU, the L2 write rate), the two waves served first finish at 3,000, the other two at 5,000, so it is throughput-bound, not
  latency-bound.
- **Banded epilogue** (`RingOpts::epi_bands` = 2 or 4: each 32 / 64-row band of the wave's block is stored by its own tensor store as soon as it is staged, so the staging of the next band
  overlaps the drain of the previous): node B, alternating with the default kernel, 2 reps. 4096 x 4096 x K: K = 2048 +5 %, 4096 **-12 %**, 8192 +3 %, 16384 +1 - 2 %; 8192 x 8192 x K:
  K = 2048 +3 - 4 %, 4096 -3 %, 8192 +0 - 2 %, 12288 -3 %, 16384 +2 - 3 %, 32768 about 0. Mixed and shape-dependent (the K = 3840 - 4608 region that the relaxed-wait dispatch also
  sees), so it stays opt-in (archive tag `archive/g1250-gemm-variants-2026-11-19d`); the default kernel is unchanged.
- **Where it could still come from:** fewer bytes through the store phase (bf16 output with a conflict-free staging whose tensor-store rows are full width: the padded layout that
  makes `ds_store_b128` conflict-free cannot be stored, since the tensor store reads its LDS rows contiguously) or overlapping the store phase with the next tile's loads (the ring is the
  staging buffer: see the 192 x 256 prototype above).
- **bf16 output on the 512-K kernel without the operand swap** (node B, paired with the f32 default, bit-exact; archive tag `archive/g1250-gemm-variants-2026-11-19e`). The tensor-store phase does halve (3,000 - 5,000 -> about 1,500 cycles), but the f32 accumulators of a lane are different rows of ONE column, so packing needs either per-element 16-bit stores or a neighbour-lane exchange: (a) `v_cvt_pk_bf16_f32` + 512 `ds_store_b16` per wave: staging 13,000 cycles (f32: 2,300), epilogue 14,700, 8192^3 8.3 PF/s; (b) a `quad_perm` DPP swap + two cvt + a select per pair + one `ds_store_b32` per pair (the lane-pair exchange): staging 15,000 cycles, 7.7 PF/s (VALU work with accumulator registers in the upper VGPR windows costs about 12 cycles per instruction in this phase, and `v_mov_b32_dpp` needed an MSB-table entry that the encoder tables do not have yet). Versus the f32 default 10.0 PF/s: **both lose**; bf16 with the operand swap (16-byte pieces, no shuffles) is the layout that fits, and it has the 12 % window cost (row permutation) or the 64-byte-chunk store cost measured above.
- **bf16 staging with a cheaper lane-pair exchange (2026-11-20, node B, archive tag `archive/g1250-gemm-variants-2026-11-20`, kernel `_bf16q`, `epilogue_lds: 7`).** Rounding first (all `v_cvt_pk_bf16_f32` of a block in one MSB window), then a `quad_perm` DPP swap of the packed pairs and ONE `v_perm_b32` per stored dword (per-lane byte selector: the even lane builds {E[r], O[r]}, the odd lane {E[r + 1], O[r + 1]}): 3 VALU per dword, 3 `s_set_vgpr_msb` per block instead of about 40. Bit-exact. Staging **7,400 cycles** (the DPP / select version 15,000, per-element `ds_store_b16` 13,000, the f32 staging 2,300); the store phase is still 2,300 - 3,300 cycles (not half of the f32's 2,800 - 4,500: all four waves store at once). 8192^3 **9.14 - 9.22 PF/s vs 9.76 - 9.86** for the f32 default in the same alternating run (-6 %), 4096^3 5.9 vs 6.2, 8192 x 8192 x 16384 9.1 - 9.2 vs 9.4 - 9.5. The remaining cost is the VALU issue rate: the 1,120 instructions of the staging take 7,400 cycles, about 6.6 cycles per instruction (a wave32 VALU is not single-cycle on this part), so ANY cross-lane pairing, `v_permlane*` included (one VALU per dword like the DPP swap), costs about 768 VALU = 3,000+ cycles per wave, more than the half-sized store phase saves. A smaller ring (ks2 2-slot, 156 KiB) with a separate 128 KiB bf16 staging plus the tail-prologue overlap would hide the prologue behind this staging (per-tile non-loop 10.2 k -> about 7.4 k, +6 %) but the 256-K slot costs about 4 % in the loop: no net gain, so it was not built.

### 4096^3 (one tile per CU): stamps and the K = 4096 anomaly (node B, 2026-11-20)

- **Stamps, default kernel, 4096^3** (per workgroup, about 31.8 k cycles = 19.5 us of the 22 us kernel): prologue **4,960** (15.6 %; 2,900 - 3,300 at 8192^3: all 256 workgroups cold-load their first
  147 KiB stage at once), K loop 19,100 (60 %: 2,455 cycles per 512-K iteration vs 2,285 at 8192^3: barrier 325 - 500 vs 220 - 300, tensor wait 60 - 180), epilogue 5,600 - 7,700 (24 %, fully exposed: nothing follows
  it). `..._roles_c4x4_lock_stamps`: prologue 3,260 (multicast cuts the cold-start traffic), loop 20,500, epilogue the same.
- **The K dependence** (4096 x 4096 x K, default kernel, us): K = 2048 12.5, 3072 15.4, **4096 22.3**, 5120 22.8, 6144 27.4, 7168 30.0, 8192 30.7, 9216 35.4, 10240 39.5, 12288 47: K = 4096 sits about 3.5 us above
  the line through its neighbours. It is NOT the row pitch: a kernarg pitch (`RingOpts::pitch`, host `LDA_PAD`, K / 2 + pad bytes) gives 21.8 - 22.1 us at K = 4096 with pads of 256 B, 1 KiB and 4 KiB (a 64-byte pad is
  worse, 28 us: a misaligned row start), and the same curve elsewhere.
- **4 x 4 lockstep multicast removes most of it** (paired alternating, 2 reps, 4096 x 4096 x K, default / `_roles_c2x2_lock` / `_roles_c4x4_lock`, us): K = 2048 12.4 / 11.8 / **11.4**; 3072 15.0 / 14.6 / **14.4**;
  **4096 21.9 / 20.6 / 17.3** (7.9 PF/s vs 6.3: -21 %); 5120 **22.9** / 24.7 / 24.6 (+7 %); 6144 **27.7** / 28.6 / 28.9 (+4 %); 8192 30.3 / 30.7 / **28.8** (-5 %). At 8192 x 8192 it is neutral or worse (K = 6144 +14 %,
  12288 +4 %, 4096 -1 %, 16384 -3 %). Dispatch rule for the output shapes with one tile per CU (256 tiles, grid divisible by the 4 x 4 cluster): `_roles_c4x4_lock` for K <= 4096 and K = 8192, the default
  kernel for K = 5120 - 6144 and for larger outputs.
- **Occupancy 2 does not help** (two 256 x 128 workgroups per CU, so that one fills the other's prologue / barrier / epilogue bubbles): the LDS fits (131,072 B each, ks2 2-slot ring) and, with backend's `racompact` allocation
  (`RingOpts::racompact`: 496 VGPRs for a kernel whose peak live set is 477, the default scan emits 720), two waves per SIMD are possible. Measured on node B at 4096^3 / 8192^3 (PF/s): default allocation (720 VGPRs, one workgroup per CU) 4.94 / 5.57; **compact allocation, two workgroups per CU 3.99 / 5.08 (-19 % / -9 %)**;
  compact allocation with the LDS declared at 176 KiB (one workgroup per CU, `RingOpts::lds_pad`) 4.90 / 5.74. So the allocation is fine and it is the co-residency that loses: the K loop of one wave per SIMD is already
  WMMA-bound (the window is 81 % of the iteration), a second wave only adds LDS / TDM / L2 contention. (The 256 x 128 tile itself is far below the 256 x 256 kernel, 4.9 vs 6.2 PF/s at 4096^3.)

### Tail prologue + slot-staged epilogue in a persistent loop (node B, 2026-11-21): the cycles drop 5.5 %, the time does not

Idea (lead): in a persistent loop with the 2-slot 512-K ring, the peeled last window of tile t issues tile t + 1's first stage into the free slot, and tile t's epilogue is staged through the CONSUMED slot
only (the A and B regions of the slot, two 32-row bands deep per wave, each band's tensor store drained by `wait_tensor(1)` before band i + 2 is staged), so the stores are finished before the next tile's
stage 1 reuses the slot, and the next tile starts with its stage 0 already landed. Built as `RingOpts::carry` (`exp_gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_persist_carry`, the `exp_` family is not enumerated by the manifests; `Pipeline::carry`,
`PipeBody::stage_tile0` / `stage_next_tile`, a second set of operand origins for the next tile with its row clamped, no stage after the last tile; host PERSIST = G, K a multiple of 1024). It is a measuring build:
the tile-protocol data-race findings are warnings (`AMDC_TILE_PROTO_WARN`), every hang rule, bound and wait check stays enforced, and the output is bit-exact on every run (host check). `..._persist_rot` = the epilogue
alone, `..._persist_tst` / `..._persist_carry_tst` = per-tile shader-clock stamps (`RingOpts::tstamps`, host `TSTAMPS=1`).

- **The persistent loop alone costs 1 - 3 %** against the default (one tile per workgroup launched by the hardware): 8192^3 9.88 vs 10.08 PF/s, 8192 x 8192 x 4096 7.75 vs 8.01, 4096^3 6.12 vs 6.29 (the next stage's load queues
  behind the epilogue stores in the in-order tensor queue).
- **Per-workgroup cycles do improve** (8192^3, 256 workgroups x 4 tiles, wave 0, every workgroup): persistent 184.4 k cycles for the tile sequence (median; the K loop plus prologue wait 38 k, epilogue 5.6 - 6.7 k, 380 between tiles)
  vs carry **174.3 k (-5.5 %)** (tiles 1 - 3: loop 35.0 - 35.6 k, epilogue 5.0 - 6.6 k; the first tile is 40 k in both: a cold instruction cache and the first stage), as the model said (the 3.0 k prologue is gone).
- **The time does not follow.** 8192^3 on 256 workgroups, paired alternating: default 10.1, persistent 9.82 - 9.89, **carry 9.0 - 9.23 PF/s (-7 % against persistent)**; on another GPU of the node carry equals persistent. The cycles-per-microsecond
  of the stamped runs show why: persistent 184 k cycles in 113 us = 1.63 GHz, carry 174 k in 119.4 us = **1.46 GHz** - at full occupancy the kernel is power / bandwidth limited, and the schedule that keeps the machine busier gets
  the lower clock. With fewer workgroups (less power, less contention) the cycles show up in the time: PG = 64 **-3.4 %** (316.9 vs 327.7 us), PG = 128 **-3.9 %** (172.5 vs 179.1 us), PG = 256 +7 %.
- **The shapes that were the second target do not win either** (us, default / persistent / carry): 8192 x 8192 x 4096 69.0 / 69.5 / 69.9; 8192 x 8192 x 2048 42.2 / 44.1 / 44.4; 8192 x 4096 x 4096 35.1 / 36.5 / 38.1; 16384 x 8192 x 4096 135.9 / 134.2 / 138.8.
- **Verdict:** projected 4 - 5 % at 8192^3 and 8 % at K <= 4096 from the cycle model, measured -2 % ... -9 % against the default at full occupancy: no dispatch rule, and the protocol extension (the back-edge state, slot-level
  tile aliasing) was not written. Lessons: (1) at 1.5 - 1.6 GHz this GEMM is limited by something other than the cycles of one workgroup (the L2 / HBM traffic at about 28 TB/s of tile loads, or the power cap), so hiding a fixed
  cost of a workgroup is worth less than its cycles; (2) a clock estimate (cycles / us) belongs next to every stamp comparison.

### The core clock the GEMM holds, with and without multicast (node B, 2026-11-21)

The stamp host now prints `"clock":{"est_ghz":...}` next to the phase stamps: the per-tile cycles of the stamped kernel times the tiles per CU, over the kernel's microseconds (`g1250_f4own_host`; for the persistent
tile stamps: the median workgroup's tile sequence over the microseconds). Default `..._ks4_s2_epit_roles` (D) against the 4 x 4 lockstep multicast `..._roles_c4x4_lock` (M), 2 reps each, same GPU, us and the clock:

| shape | D us | M us | D clock | M clock | D loop cycles / 512 K | M loop cycles / 512 K |
|---|---:|---:|---:|---:|---:|---:|
| 4096^3 | 22.0 - 22.4 | **17.3 - 17.4** | 1.36 GHz | 1.64 - 1.66 | 18.8 k per tile loop (8 iterations) | 20.6 k |
| 8192^3 | 109.8 - 111.0 | 112.6 - 113.3 | 1.60 - 1.65 | **1.75 - 1.77** | 35.7 k per tile (2,233 per iteration) | 42.1 - 42.5 k (2,634 per iteration) |
| 8192 x 8192 x 4096 | 69.1 - 69.7 | **67.3 - 67.5** | 1.45 - 1.51 | 1.69 - 1.70 | 17.7 k | 20.4 - 20.5 k |
| 16384 x 8192 x 4096 | 135.0 - 136.5 | **130.8 - 131.2** | 1.51 - 1.53 | 1.71 - 1.73 | 17.6 k | 20.5 k |

So the multicast raises the clock by 7 - 20 % (less L2 -> LDS traffic: the A tile is fetched once per cluster row, the B tile once per cluster column, 4 x less L2 read traffic per WMMA than the 272 bytes per 32 x 16 x 128
WMMA of a lone 256 x 256 tile), but its K loop is 15 - 18 % longer in cycles (the lockstep cluster barrier per 512 K: window 1,900 as in the default, barrier + wait +400 cycles per iteration: with a 2-slot ring there
is no slack for the slowest of 16 workgroups), so the time is a wash at 8192^3 and 3 - 4 % better at K = 4096 and 21 % better at 4096^3. The clock of the lone-workgroup kernel is what the earlier cycle comparisons
missed (persistent loop with a carried first stage: 184 k -> 174 k cycles per workgroup (-5.5 %) at 1.63 -> 1.46 GHz).

**Per-FLOP traffic (ours vs the vendor's `f4gemm_bf16_mxfp4_ABpreShuffle_256x256_4x4_ps`).** Both are 256 x 256 tiles of four waves with 128 x 128 per wave: L2 -> LDS fill is 34 KiB per 128 K per workgroup =
272 bytes per WMMA (A 16 KiB + B 16 KiB + the 1 + 1 KiB scales) without multicast, about 70 with the 4 x 4 cluster. LDS reads: ours 1.0 `ds_load_b128` + 0.375 `ds_load_b32` per WMMA over the whole kernel (768 + 288 for 768
WMMAs), the vendor 1.25 + 0.31 (1,280 + 320 for 1,024 WMMAs of several forms): the LDS read traffic per FLOP is the same, it is NOT the difference. What differs is (1) the cluster (L2 traffic / clock above), (2) the
vendor hides the prologue and epilogue (persistent: our 3.0 k + 5.3 - 6.9 k cycles of a 43.6 k tile), (3) its loop iteration does not pay a lockstep barrier on a 2-slot ring (it runs more stages in flight). Putting these
together: a vendor tile of about 38.5 k cycles at 1.75 GHz = 22 us per tile reproduces 12.4 PF/s; ours with the multicast is 50.5 k cycles (2.6 prologue + 42.1 loop + 5.8 epilogue) at 1.75 GHz.

### Persistent 4 x 4 cluster, with and without the carried first stage (node B, 2026-11-21)

`RingOpts::persistent` now composes with a cluster: the grid is (TX, GYS) work-groups in clusters of 4 x 4, every work-group loops over the tile rows gy, gy + GYS, .. (GYS a multiple of the cluster rows, dividing the tile rows: host
PERSIST = G gives GYS = G / TX); the cluster barrier at every tile start (after the previous epilogue, before any peer multicasts into the LDS) keeps a peer's multicast out of a ring still used for staging. The contract is
declared (grid x = TX, grid y = GYS, tiles_y = GYS x NR, ystep = GYS), the tile row is a checked `assume`: **the kernel compiles strict, G5 and the tile protocol accept it with no trusted fact beyond the multicast kernel's**
(`exp_..._c4x4_lock_persist`); `..._persist_carry` adds the carried first stage and the slot-staged epilogue of the previous section (`PipeBody::stage_next_tile`, multicast: every work-group of the cluster issues the next
tile's stage 0 at the same point, into a slot every peer freed at the last cluster barrier). All runs bit-exact (`bad = 0`). Cycles and clock at 8192^3 (stamps, median work-group's tile sequence): PC 197.3 k cycles at
**1.74 GHz** (113 us; the loop 39.1 k per tile against 42.1 k for the non-persistent multicast); the carry variant was not stamped (the scalar register budget is full: out of SGPRs with two stamps), its time is
108.1 - 108.5 us. The carry composes better with the multicast than with the lone work-group (where it lost 7 % to the clock sag): with 4 x less L2 read traffic the saved cycles are not paid back by the clock.

**The strict acceptance of the carry kernels is NOT a proof.** A negative test (epilogue staging deliberately into the slot that holds the carried stage in flight) also compiles: the epilogue's staging stores are plain `ds_store`s
outside any declared tile, and the next tile's first stage sits under a wave-uniform `if` (first tile / a next tile exists), so the protocol does not see the hazard. Before this kernel ships the epilogue staging must be a
declared tile aliasing one ring SLOT (A and B slot regions, two bands deep, drained by `wait_tensor(1)`), the stage under the `if` must be seen by the protocol, and the persistent tile loop must check that the end-of-body
state (stage 0 of the next tile in flight in slot 0) equals the state after the pre-loop prologue; with backend.

### The persistent cluster with the carried first stage, proven and promoted (node B, 2026-11-21)

With backend's g54 protocol work (GV-TILE-UNTAGGED-OVERLAP, GV-TILE-CARRY, `tile_over_slots`) the carry kernel is proven rather than accepted vacuously: every GEMM epilogue's staging is a declared region (`EPIW`, private slices over the dead
rings; `EPIA` / `EPIB`, `LdsPlan::private_over_slots` over the A / B regions of ring slot 1 only) with produce / consume markers; the pipeline's carry mode runs pairs of windows in the static slots 0 / 1 and peels the steady and the last
window (the carried stage goes to the static slot 0, the epilogue stages in slot 1; K is declared as 2 ks KQ x 128, KQ >= 2, so the host refuses other K); the verifier's role descent checks the prologue / carry `if` of each role arm
(GV-TILE-CARRY) and the negative case (epilogue regions over slot 0) is rejected with GV-TILE-ALIAS-RACE on both the lone and the cluster kernel. Paired alternating, 2 reps, us (default D / multicast M / **PCC**):
4096^3 22.0 / 17.3 / **16.7 - 17.3**; 8192^2 x 2048 41.6 - 43.3 / 43.8 - 44.1 / **39.5 - 39.9**; 8192^2 x 4096 67.3 - 68.9 / 66.7 - 68.3 / **63.4 - 64.1**; 8192^3 108.8 - 112.7 / 111.2 - 111.4 / **106.6 - 107.6** (10.2 - 10.3 PF/s);
16384 x 8192 x 4096 135.0 - 136.8 / 129.4 - 131.7 / **124.6 - 126.2**. Without the cluster the carry loses (9.1 - 9.2 PF/s at 8192^3: the clock sag): the multicast's lower L2 traffic is what lets the saved cycles show up in the time.
Registered as `gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry`; regression and A/B script `tools/mi450/f4pcc.sh`.

### The cluster loop's barrier and the epilogue overlap, after the promotion (node B, 2026-11-21)

**Where the +211 cycles per 512-K iteration of the cluster loop go** (stamps now cover the lock path; 8192^3, wave 0, cycles per iteration: issue / window / tensor wait / barriers = total): default D 76 / 1,915 / 62 / 200 = 2,253;
lockstep multicast M 76 / 1,936 / **12** / **376** = 2,400. The data has landed (the tensor wait is 12, shorter than D's), the extra is the cluster barrier: +176 cycles on top of the workgroup barrier. Splitting it (`F4Shape::split`, kernel
`exp_..._c4x4_lock_persist_carry_split`): every workgroup signals the cluster barrier as soon as all its waves have read their fragments (a workgroup barrier + one `s_barrier_signal -3` before the last sub-step's WMMAs of a staged
window) and waits at the end of the window after its tensor wait and the workgroup barrier: 76 / 2,018 / 12 / 209 = **2,316 (-84 cycles, -3.5 %)**: the barrier phase drops to D's level, but the mid-window workgroup barrier costs 82 cycles inside the
window. The kernel compiles strict (the protocol follows the split cluster barrier across the role copies) and is bit-exact, but the wall time moves by only about -1 % on average (4096^3 17.2 -> 16.8 us, 8192^3 107.1 -> 104.9, 16384 x 8192 x 4096
124.2 -> 123.2, 8192^2 x 2048 39.7 -> 40.2, 8192^2 x 4096 63.4 -> 62.9, 3 paired reps, run-to-run noise +-3 %): not promoted. Lockstep every N iterations is not possible with a 2-slot ring: the rendezvous of the next stage's multicast needs the peers' reads of
the slot to be finished.

**Overlapping the epilogue with the next tile's compute does not fit the LDS.** The epilogue needs the accumulators out of the registers before the next tile's first WMMA (they are the same 512 VGPRs), so the staging (2.3 k cycles) is exposed whatever
the layout; only the tensor-store drain (2.8 - 3.0 k cycles, of the 5 - 6 k) could run under window 0. The f32 tile is 256 KiB; the 2-slot ring is 288 KiB of the 320 KiB, i.e. 32 KiB are free: staging has to go through slot 1 in two rounds, and slot 1
is exactly where the next tile's stage 1 lands at the start of window 0, so the drain must finish before it, i.e. before window 0. Delaying stage 1 until the drain is done pushes its landing (about one window of latency) into window 1 and costs as much
as the drain saves; a bf16 tile (128 KiB) fits one slot but the slot is the same one. The overlap needs either a third slot (no room), bf16 staging into the 32 KiB plus 128 KiB of a slot that the stage does not need until later (no such slot with 512-K stages)
or accumulators held in a smaller footprint; not built.

### Profiles of the K loop: ingest floor, window, ring depth (node B, 2026-11-21; per tile, 8192^3, loop cycles)

| kernel (all stamped, same GPU) | loop | per 512 K: issue / window / tensor wait / barriers |
|---|---:|---|
| default D (2 slots, 512 K) | 35.7 k | 76 / 1,916 / 62 / 205 = 2,257 |
| D, no window at all (ingest only, wrong results) | **35.8 k** | - |
| D, fragments read once per window (wrong results) | 35.7 k | 76 / 1,364 / 545 / 297 = 2,282 |
| multicast M (lock) | 38.1 k | 76 / 1,935 / 12 / 376 = 2,400 |
| M, no window (ingest only) | **29.8 k** | (1,865 per iteration) |
| M, fragments read once per window | **30.7 k** | 76 / 1,365 / 186 / 312 = 1,938 |
| M, fragments read two sub-steps ahead (`ahead2`, bit-exact) | 37.4 k | 76 / 1,891 / 12 / 366 = 2,345 |
| M split cluster barrier | - | 76 / 2,018 / 12 / 209 = 2,316 |
| 3-slot 256-K ring, no cluster (`ks2` relax) | 37.8 k | per 256 K: 76 / 977 / 12 / 120 = 1,185 |
| same, workgroup barrier deleted (wrong results) | **35.7 k** | per 256 K: 83 / 896 / 42 / 106 = 1,127 |
| 3-slot 256-K ring, multicast, existing lock path | 61.3 k | per 256 K: 76 / 966 / 606 / 290 = 1,938 (the lock path waits for ALL stages) |
| same, deferred stage + early cluster signal (prototype, bit-exact, strict) | 44.2 k | per 256 K ~ 1,385 |

* **D is bound by the ingest** (L2 -> LDS, 147 KiB in about 2.24 k cycles = 66 B/clk per CU): its loop is 35.8 k with or without the window, with or without a deeper ring (the 3-slot loop with its barrier deleted is again 35.7 k).
* **The multicast loop is bound by the WINDOW**, not the ingest: its ingest floor is 29.8 k (4 x less L2 traffic), its window is 1.9 k cycles (LDS-read bound: 262 KiB of fragment reads plus 147 KiB of stage writes per iteration is about 85 % of the
  LDS bandwidth the microbenchmarks give), and reading a quarter of the fragments brings the loop to 30.7 k (-19 %). Reading two sub-steps ahead only cuts the window by 2 % (the latency is already hidden), so what would pay is fewer LDS bytes per
  WMMA, not scheduling: the 4 x 8 fragment grid of a 128 x 128 wave tile already reuses every A fragment 8 x and every B fragment 4 x (512 bytes per WMMA); a larger per-wave tile does not fit the registers (512 accumulator VGPRs + two fragment sets).
* **A deeper ring does not help the multicast loop either:** the 256-K slots double the barriers and issues per K (about 420 cycles of overhead per 256 K against 450 per 512 K), the existing 3-slot lock path serialises on a full tensor wait, and
  a deferred-issue prototype (stage t + 2 issued in the middle of window t after the cluster wait of the previous window's signal, workgroup barrier and relaxed tensor wait at the window end) is correct but 16 % slower (44.2 k).
* Where the vendor wins, then, is not in the loop (its 12.4 PF/s needs about 2.4 k cycles per 512 K including everything, our PCC loop is 2.32 k) but in the 5 - 6.5 k cycles per tile of epilogue and the ~1 k of tile transitions that stay exposed.

### The vendor kernel's epilogue, by instruction class (node B disassembly, 2026-11-21; counts only)

`f4gemm_bf16_mxfp4_ABpreShuffle_256x256_4x4_ps` (6,238 instructions: many tile-edge and K-remainder copies of the same loop): 1,024 `v_wmma_scale_f32_32x16x128_f4` (+ 256 `v_wmma_ld_scale_paired_b32`), 1,280 `ds_load_b128` + 320 `ds_load_b32`
(1.25 + 0.31 per WMMA, the same read traffic as ours), 154 `s_barrier_*`, 30 `s_wait_tensorcnt`, 6 `global_prefetch_b8` (the next tile's operands into L2), the tensor operations as raw encodings the installed objdump does not name.
**Epilogue** (the code after the last window of a tile): **256 `v_cvt_pk_bf16_f32`** (one per accumulator pair, in four runs of 64 with ONE `s_set_vgpr_msb` per run), **64 `ds_store_b128`** (four runs of 16, one MSB switch per run; two
halves of 128 cvt + 32 stores with a single `s_wait_dscnt` between them), then `s_wait_dscnt 0`, a workgroup barrier and the tensor store(s) from LDS; no `v_perm`, no DPP, no `v_permlane`, no per-element stores. About 370 instructions
in total against our 512 `ds_store_b32` plus ~600 address / MSB instructions (f32) or the 1,120-instruction bf16 pair staging (7.4 k cycles). The reason is the layout: both operands are pre-shuffled on the host (`ABpreShuffle`) and the WMMA
operands are swapped, so a lane's 8 accumulator registers of a row segment are 8 CONSECUTIVE output columns: pack four pairs, one 16-byte LDS store, no lane exchange, and the VGPR-window switches (`s_set_vgpr_msb`, about 12 cycles of
issue each) happen once per 64 instructions instead of once per few. Our own archived swap + bf16 staged variant (`_bf16`, tag `archive/g1250-gemm-variants-2026-11-20`) had the same epilogue structure (2,250 cycles) but reads the swapped
operand with a row permutation (rows (m & 7) + 16 (m >> 3)) that cost 12 % of the window; the vendor avoids it by pre-shuffling the operand in memory.

### bf16 output with a pre-shuffled B: built, proven, slower (node B, 2026-11-21)

`exp_..._epit_roles_c4x4_lock_persist_carry_bf16`: the persistent multicast kernel with the carried first stage, the WMMA operands swapped (A operand = the B matrix, so a lane's 16 accumulator registers are 16 CONSECUTIVE output columns),
**B and its scales pre-shuffled on the host** (bits 3 and 4 of the row index exchanged within every 32-row block, host `BPRESHUF=1`; the swap mode then reads plain rows: the window is 1,931 cycles like the f32 kernel's, the 12 % permutation
cost of the archived swap kernels is gone), 256 `v_cvt_pk_bf16_f32` + 64 `ds_store_b128` per wave into the slot-1 regions (one 32 KiB slice per wave, declared with `private_over_slots` and the produce / consume markers) and tensor stores of
the staged tile. The code object declares the layout (`.amdc_b_preshuffle: 1`, a new launch-ABI key: the hosts refuse a launch whose B is not pre-shuffled, and a plain kernel launched with a shuffled B), the multicast masks follow the swapped
operands, the carried next-tile origins follow the swap. It compiles strict (carry + markers + bounds), the negative cases of the f32 kernel apply unchanged, and the output is bit-exact against a bf16 reference at 2048^3 - 8192^3.
**It is slower than the f32 kernel**: 8192^3 116.4 - 117.1 us vs 105.7 - 105.9 (-9 % PF/s), 4096^3 16.4 - 16.6 vs 16.7 - 17.1 (equal), because the bf16 epilogue is 7.3 - 8.9 k cycles against 5.9 k for f32 (stamps, 8192^3):

| staging chunk width (columns per tensor store) | LDS staging | tensor-store issue | drain | epilogue |
|---|---:|---:|---:|---:|
| 32 (4 stores of 64-byte rows; conflict factor 4) | 2.1 k | 1.6 k | 5.2 k | 8.9 k |
| 64 (2 stores of 128-byte rows) | 2.7 k | 0.15 k | 4.6 k | 7.5 k |
| 128 (1 store of 256-byte rows; conflict factor 16) | **5.4 k** | 0.09 k | **1.9 k** | 7.3 k |
| f32 reference (1 store of 512-byte rows) | 2.3 k | 0.08 k | 3.4 k | 5.9 k |

The staging is limited by LDS bank conflicts and the drain by the length of the global write segments, and the two pull in opposite directions: the 16-byte stores of a lane's 8 columns hit the same banks in every row (bank = column offset only: rows
are a multiple of 256 bytes apart), a padded row cannot be used because the tensor store reads its LDS source unpadded (rule GV-1250-TDM-STORE-PAD; the earlier measurement of shifted rows), and 64-byte write segments drain 2.7 x slower than 256-byte
ones. So the bf16 output through the LDS cannot beat the f32 tile (which stores 512-byte rows with 2-way conflicts); the vendor's 64 `ds_store_b128` must use a layout this analysis does not reproduce. Tried afterwards (`exp_..._persist_carry_dst`, host `BPRESHUF=2`, metadata `.amdc_b_preshuffle: 2`): direct `global_store_b128` from the registers (no LDS staging, no tensor store, 64 stores per wave) with a B pre-shuffle
that makes a lane's four 16-column pieces 64 contiguous columns (the (block, lane-group) order exchanged within every 128-row group): bit-exact, compiles strict, and **much slower**: 8192^3 142.9 - 143.2 us vs 107.5 for f32 (-25 % PF/s), 4096^3 26.6 us
vs 16.5 - 17.1: the stores of a wave scatter 16-byte pieces over 32 different 128-byte lines per instruction and the write path does not pipeline them under the next tile's loads. bf16 output is therefore a net loss in every form measured
here (tensor store 7.3 - 8.9 k epilogue cycles, direct stores +33 % per kernel); f32 PCC stays the shipped kernel.

### The K loop at the instruction level: ours against the vendor's (static counts, node B, 2026-11-21)

`tools/analyze_loop.py own|objdump FILE` takes the innermost backward-branch loop with at least 200 WMMAs and prints the instruction classes and the VGPR-bank statistics (bank = register index % 8: the `s_set_vgpr_msb` windows are
multiples of 256, so they do not move it); counts only. Per 512-K iteration of one wave (128 WMMAs; our loop is a pair of windows = 937 instructions per 256 WMMAs, the vendor's loop 2,686 instructions for 264 WMMAs = 2.06 iterations):

| per iteration | ours (PCC) | vendor |
|---|---:|---:|
| instructions | **468** | ~1,300 |
| `v_wmma` (+ `v_wmma_ld_scale_paired`) | 128 | 128 (+124 ld_scale) |
| LDS loads (`ds_load_*`) | 176 | ~300 |
| scalar ALU | 60 | ~425 |
| `s_set_vgpr_msb` | 55 | ~144 |
| other VALU | 4 | ~72 |
| `s_wait_dscnt` | 33 | ~40 |
| barriers (signal + wait) | 3 + 3 | ~19 + 20 |
| `s_nop` | 0 | ~14 |
| `s_wait_tensorcnt` / tensor ops | 1 / 2 | ~9 / n.a. |

* **We execute 2.8 x fewer instructions per iteration than the vendor** (its loop carries ~425 scalar instructions of address / edge-predicate arithmetic, 2 x our LDS loads and 2.6 x our VGPR-window switches), so instruction issue is not what limits our loop.
* **VGPR banks:** every A (16 registers), B (8) and accumulator (16) block of every WMMA starts at bank 0 in both kernels (8-register aligned blocks): there is nothing to rebalance there. Scale operands (single registers): ours 80 of 256 WMMAs have a scale
  register in the same bank as the A / B / C start (31 %), 30 of 256 have both scales in one bank; the vendor loads its scales with a separate `v_wmma_ld_scale_paired_b32` (25 % of the pairs in one bank) and flags the reuse of A on 144 and of B on 80 of 256
  of them (`matrix_a_reuse` / `matrix_b_reuse`). Consecutive WMMAs share the A operand in 87 % of ours (i outer, j inner) against 62 % (A) + 38 % (B) in the vendor's order.
* **A / B tests of the instruction-level options on PCC** (paired alternating, 3 reps, 8192^3 and 8192 x 8192 x 4096): `AMDC_WMMA_REUSE=1` (544 `matrix_a_reuse` hints) 105.8 - 107.1 vs 105.8 - 108.9 us base: neutral; `AMDC_MSB_GROUP=1` (the loop's switches 110 -> 82 per pair
  of windows, 462 -> 350 in the kernel) 107.4 - 108.1 vs 106.3 - 106.8 base at 8192^3: neutral to slightly worse, K = 4096 neutral. Register-file bank conflicts, window switches and instruction count are therefore not where the 1.9 k cycles of a window go; they go to
  the LDS bandwidth (262 KiB of fragment reads + 147 KiB of stage writes per iteration, 85 % of the measured LDS rate) and the WMMA issue (10.7 cycles each) as measured with the hoist / no-window profiles above.

### Separate epilogue staging region and the drain overlap (node B, 2026-11-21)

**LDS budget.** 327,680 B; the 2-slot 512-K ring is 294,912 (A and B rows of 272 B x 256, two 4 KiB scale tiles, per slot), free 32,768. The TDM descriptor (ISA Table 63) has no LDS swizzle field (workgroup mask, data size,
atomic barrier, iterate, pad enable / interval / amount, tile dims, strides), the padding is load-direction only (a padded STORE reads its LDS source unpadded: GV-1250-TDM-STORE-PAD), and the pad is 16 B per 256 B row = 16 KiB in the
whole ring; the scales cannot leave LDS (64 KiB per operand at K = 8192). Overlapping the whole epilogue with the next tile's compute needs the old tile's accumulators out of the registers before the new tile's first WMMA (512 + 512 + ~250
VGPRs > 1,024): either the whole tile staged (256 KiB f32, 128 KiB bf16: no room) or window 0 split into half / quarter windows that write new accumulators only as the old ones are freed (B fragments re-read: +1.0 .. +2 k cycles
per tile) with staging rounds of at most 48 - 64 KiB that each wait for the previous drain (~1.5 k): not feasible. Structures that do free LDS (slot K = 384, 3 x 256-K slots) cost as much in barriers / issues as they could hide.

**Drain overlap without extra LDS** (`exp_..._persist_carry_dov`): the epilogue's tensor stores stay in flight into the next tile (the final `wait_tensor(0)` is gone, the prologue waits only down to the 4 stores), the tile-start
cluster barrier is dropped for the later tiles, and window 0 (`it == 0` of the pair loop) issues its stage in the MIDDLE of the window after the drain, a workgroup barrier and one cluster barrier (the stage multicasts into the slot the
stores read). Bit-exact; the tile protocol reports exactly one finding (`GV-TILE-CARRY: a tensor operation other than the carried stage can be outstanding at the end of the body`: the carried-store form is not modelled yet). **It is
slower**: 8192^3 109.1 - 111.9 us vs 105.5 - 106.9 for PCC (+3.5 %), 4096^3 17.1 - 17.6 vs 16.7, 8192 x 8192 x 4096 equal: the stage lands about 1.95 k cycles after its issue and window 0 is 1.9 k, so issuing it half a window late
(plus the extra barriers) stalls window 1 by about what the overlapped drain saves, and the draining stores compete with that stage's loads. Not promoted.

### Small outputs: the 128 x 128 tile (node B, 2026-11-22)

Shapes with 64 tiles of 256 x 256 (2048^3) leave 192 of the 256 CUs idle, and a single tile per CU has no carry to hide its prologue / epilogue, so the fixed cost (F = 6.4 us for PCC against the vendor's 3.3 us, fitted from the
4096^3 / 8192^3 times) dominates. `gemm_g1250_tdm_stage_f4_128x128_ks4_s2_epit_roles` (registered): the same template with a 128 x 128 tile (4 waves 2 x 2, each 64 x 64 = 2 x 4 WMMA blocks), 512-K slots in a 2-slot ring (144 KiB of LDS),
wave roles and the staged f32 epilogue; no cluster, not persistent: output M x N = 256 tiles of 128 x 128 (2048 x 2048, 1024 x 4096, 4096 x 1024), K a multiple of 512; host args `128 128 128`. Strict proof, bit-exact on every shape below
(`bad = 0`, 64 checked rows). Paired alternating against the vendor and the 256 x 256 default (D) on the same GPU (us; vendor / 128 x 128 / D):

| M x N x K | vendor | 128 x 128 | D (256 x 256) |
|---|---:|---:|---:|
| 2048 x 2048 x 512 | 3.72 | 3.5 - 3.8 | 4.9 |
| 2048 x 2048 x 1024 | 4.45 | **4.12** | 5.8 |
| 2048 x 2048 x 1536 | 5.08 | 5.1 | 6.9 - 7.1 |
| 2048 x 2048 x 2048 | 5.73 | **5.3 - 5.4** | 8.0 |
| 2048 x 2048 x 3072 | 6.97 | 7.1 - 7.25 | 10.0 |
| 2048 x 2048 x 4096 | 8.18 | 8.6 - 8.85 | 12.2 |
| 2048 x 2048 x 6144 | 10.8 | 11.9 - 12.4 | 16.8 |
| 2048 x 2048 x 8192 | 13.2 | 14.5 - 15.2 | 20.7 |
| 1024 x 4096 x 2048 | 5.71 | **5.4 - 5.6** | 7.9 - 8.0 |
| 4096 x 1024 x 2048 | 5.72 | 5.6 | 7.9 - 8.3 |

It beats the vendor for K <= 2048 (6 - 8 %), matches it at K = 1536 / 3072, trails it by 5 - 15 % for K >= 4096, and is 28 - 35 % faster than D everywhere. It is the wrong kernel for more than 256 tiles (4096 x 2048 x 2048: 9.5 - 9.9 us against
the vendor's 6.4 and D's 9.05; 3072^2 and 4096^2 x 1024 likewise): with 2 tiles per CU the 128 x 128 tile loses its advantage (one resident workgroup per CU: 144 KiB of LDS and 528 VGPRs).

Persistent / carry / cluster forms of the 128 x 128 tile (exp_..._128x128_ks4_s2_epit_roles_c4x4_lock[_persist_carry], c2x2; strict proof, bit-exact) do not help: 4096 x 4096 x 2048 17.2 us (cluster + carry) and 18.8 (cluster only) against PCC 11.0, D 12.4 and the vendor 8.5; K = 4096 32.8 / 36.2 against 17.4 / 21.7 / 12.7. The small tile reads 1 KiB of LDS fragments per WMMA (a 64 x 64 wave tile: 2 A + 4 B blocks per 8 WMMAs) against 0.5 KiB for the 128 x 128 wave tile of the 256 x 256 kernel, so its steady state is ~2 x slower per FLOP; it wins only where one tile per CU removes the carry / overlap question (256 tiles).

### The 256 x 128 tile for 4096 x 2048-class outputs (node B, 2026-11-22)

`gemm_g1250_tdm_stage_f4_256x128_ks4_s2_epit_roles_c4x4_lock` (registered): the 2-slot 512-K pipeline with wave roles and the staged f32 epilogue on a 256 x 128 tile (waves 2 x 2, each 128 x 64 = 4 x 4 WMMA blocks: 0.75 KiB of LDS
fragments per WMMA between the 128 x 128 tile's 1 KiB and the 256 x 256 tile's 0.5), in a lockstep 4 x 4 multicast cluster, not persistent; output M x N = exactly 256 tiles (4096 x 2048, 2048 x 4096), K a multiple of 512, host args
`256 128 128` with `CLUSTER=4,4`. Strict proof, bit-exact on every shape. Paired alternating (us; vendor / 256 x 128 / PCC / D):

| M x N x K | vendor | 256 x 128 | PCC | D |
|---|---:|---:|---:|---:|
| 4096 x 2048 x 1024 | 5.15 | 5.6 | (K odd slots: refused) | 6.85 |
| 4096 x 2048 x 2048 | 6.51 | **7.1 - 7.2** | 8.9 | 9.1 - 9.4 |
| 4096 x 2048 x 3072 | 7.84 | 10.3 | 11.7 | 11.3 |
| 4096 x 2048 x 4096 | 9.32 | 11.7 - 12.1 | 13.9 - 14.1 | 13.8 - 14.0 |
| 4096 x 2048 x 8192 | 15.5 | 20.8 | 23.6 - 23.7 | 22.4 - 22.7 |
| 2048 x 4096 x 2048 | 6.50 | 7.0 | 8.9 - 9.2 | 9.0 - 9.2 |

It is 12 - 22 % faster than the best of PCC / D at every K and 1.09 x (K = 2048) to 1.34 x (K = 8192) the vendor's time. The persistent + carry form (4096 x 2048 x 2048 7.10 us, 4096 x 2048 x 4096 12.3) gains nothing over the non-persistent one
(one tile per CU), and the shapes with more than 256 tiles (4096^2 x 1024: 512 tiles, 10.5 us against D's 9.4; 3072^2 x 2048: 288 tiles, 12.2 against 9.3) stay on D: a tile count that is not 256 does not suit any of the three tile shapes.

### Smaller first stage (analysis, not built)

The idea: split the first stage's loads into K halves, wait for the first half only, and run the first two sub-steps while the second half lands (peeling tile 0's window into the prologue). A layout-compatible
split exists (half-width tiles written with a pad of 36 dwords per 32-dword interval land in the same 272-byte rows; the scales as 8-byte tiles padded to 16), but the compute overlap needs (a) a peeled window of two sub-steps
plus a second barrier in the prologue, and (b) the tile protocol to know that a consumer reads only the first half of a slot (half-slot tile regions for A / B / SA / SB, i.e. eight rings instead of four, and every
window read declared per half): the protocol's granule is the slot. The bound: the prologue's data wait is about 4.7 k cycles of the 4,960 at 4096^3 (3,260 with the 4 x 4 multicast), the first two sub-steps are about 960 cycles of
compute, so at most 960 cycles = 3.0 % of the 31.8 k-cycle tile (about 1.5 - 2 % after the extra descriptors, the second barrier and the unchanged exposed epilogue) and about 2 % with the multicast variant. Below the
2 % bar that was set for it, against a restructure of the pipeline driver, the body and the protocol contract, so it was not built.

### Dispatch table (MXFP4 GEMM, node B, 2026-11-20)

| output tiles (256 x 256) | K | kernel | PF/s |
|---|---|---|---|
| 256 (e.g. 4096 x 4096), grid divisible by 4 x 4 | <= 4096 and 8192 | `..._ks4_s2_epit_roles_c4x4_lock` | 4096^3 7.9 (default 6.3 - 7.1); K = 2048 / 3072 6.0 / 7.2 (default 5.5 / 6.9); K = 8192 9.5 (default 9.1) |
| 256 | 5120 - 6144, other K | `..._ks4_s2_epit_roles` | 7.5 (default) |
| 256 tiles of 128 x 128 (2048 x 2048, 1024 x 4096, 4096 x 1024), K a multiple of 512 | any (best <= 3072) | `gemm_g1250_tdm_stage_f4_128x128_ks4_s2_epit_roles` | 2048^3 5.3 us = 3.2 PF/s (vendor 5.73 us; D 8.0 us) |
| 256 tiles of 256 x 128 (4096 x 2048, 2048 x 4096), K a multiple of 512 | any | `gemm_g1250_tdm_stage_f4_256x128_ks4_s2_epit_roles_c4x4_lock` (CLUSTER=4,4) | 4096 x 2048 x 2048 7.1 us (vendor 6.5; PCC 8.9, D 9.1) |
| >= 1,024 (8192 x 8192 and larger) | any multiple of 512 | `..._ks4_s2_epit_roles` | 9.9 - 10.1 (8192^3, K = 16384) |
| **any output divisible by 4 x 4 tiles (>= 256 tiles; 4096^2 and larger)** | multiple of 1024, >= 2048 | **`..._ks4_s2_epit_roles_c4x4_lock_persist_carry`** (persistent 4 x 4 cluster, carried first stage, slot-staged epilogue; fully proven: GV-TILE-CARRY, negative case rejected; host PERSIST defaults to 256) | 4096^3 7.9 - 8.25 (multicast 7.95, default 6.25); 8192^2 x 2048 6.9 (6.3 / 6.5); 8192^2 x 4096 8.6 - 8.7 (8.05 - 8.25 / 8.0 - 8.2); 8192^3 **10.2 - 10.3** (9.9 / 9.8 - 10.1); 16384 x 8192 x 4096 8.7 - 8.8 (8.35 - 8.5 / 8.0 - 8.15) |
| outputs NOT divisible by 4 x 4 tiles, or K a multiple of 512 but not of 1024 | | the rows below | |

Clock-aware update (2026-11-21, same GPU, paired alternating, 2 reps; us of the default D / multicast M / persistent cluster PC / persistent cluster + carry PCC): 4096^3 21.95 / **17.36** / 17.6 / **16.9 - 17.1**;
8192 x 8192 x 4096 68.4 / 66.4 / 66.5 / **64.6**; 16384 x 8192 x 4096 134.5 / 136.8 / 131.8 / **127.2**; 8192^3 112.1 / 112.9 / 112.3 / **108.3**; 8192 x 8192 x 2048 42.1 / 44.3 / 43.4 / **40.4**.
So M still wins 4096^3 (-21 % against D) and the K = 4096 outputs by 2.8 - 3.4 % where D sags to 1.45 - 1.53 GHz, D wins 8192^3 and 16384 x 8192 x 4096 against M; PCC is the best everywhere:
-22 % at 4096^3, **-5.5 % / -5.3 %** at 8192 x 8192 x 4096 / 16384 x 8192 x 4096, -3.4 % at 8192^3 (10.15 PF/s), -4.1 % at K = 2048.
| any, K = 256 mod 512 | | the 256-K kernels (`..._ks2_epit_roles[_relax]`) | 9.3 (relaxed for K <= 3584 or >= 5120, plain for 3840 - 4608) |

Vendor reference on the same node: 11.0 at 4096^3, 12.4 - 12.5 at 8192^3 (so the best of the table is 72 % / 80 %).
