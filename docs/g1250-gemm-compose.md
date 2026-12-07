# gfx1250 TDM + WMMA GEMM and epilogue stage library, and the G1 kernel families

The composable GEMM stages of `amdgpu-stage` (`gemm/tdm_mx.rs`), their instantiation into the gfx1250 GEMM kernels of `amdgpu-kernels` (`gemm/g1250.rs`), and the
S / M / L dispatch, composition and fusion rules of `amdgpu-graph`. Host-side only, like [`g1250-rows.md`](g1250-rows.md): everything below is checked by the
compiler's verifiers, the in-process encoder against `llvm-mc`, and the Lean 4 export, and every kernel family below has been run on MI450 (`gfx1250`): numerical checks against torch references and the S / M / L
measurements against the vendor ASM / FlyDSL / hipBLASLt kernels are in section 5. Section 6 describes the opt-in 2 x 2-wave, pre-shuffled-B, persistent and fast-batched kernels, which are CPU-verified only (silicon timing pending).

## 1. Stage library (`amdgpu_stage::gemm::tdm_mx`)

`C[M][N] = A[M][K] B[N][K]^T` on the four 16 x 16 matrix atoms of MI450 (`MxGemmKind`). Operand tiles are streamed by the tensor data mover into a 2-slot LDS ring
(`Pipeline` with `Cadence::OneWindow`, `slots = 2`: the producer runs one K slot ahead), the window reads the fragments of the current slot and issues the WMMAs.

| `MxGemmKind` | atom | A / B bytes per row and slot | scales | K per slot |
|---|---|---|---|---|
| `MxFp8` | `v_wmma_scale_f32_16x16x128_f8f6f4` (FP8 x FP8) | 128 / 128 | E8M0 1x32, one dword per row and 128 K | 128 |
| `MxFp8Fp4` | same, `matrix_b_fmt:MATRIX_FMT_FP4` | 128 / 64 | same | 128 |
| `MxFp4_16x16` | same, both FP4 | 128 / 128 (two atoms per slot) | 8 bytes per row | 256 (`K % 256 == 0`: K = 1280, 2304; no padding to 512) |
| `Bf16` | `v_wmma_f32_16x16x32_bf16` | 128 / 128 (two atoms per slot) | none | 64 |

Lane layout (docs/target-gfx1250.md section 3; `h = lane / 16`, `m = lane % 16`; the FP8 operand follows the block-scale table `F8x128` (ISA p. 105), which that section flags as
conflicting with the dense 8-bit table (p. 100): CONFIRMED on hardware, every FP8 GEMM of section 5 matches its reference; FP4 and BF16 have no such conflict): a lane holds row `m` of the 16-dword (FP8) / 8-dword (FP4, BF16) operand as 16-byte chunks at
the K bytes `16 h + 32 c` of the atom's row slice (`ds_load_b128` each); the scale VGPR of a block row is the dword of row `m` (read by all 32 lanes, so either lane half
selected by the atom sees it); accumulator dword `r` is row `r + 8 h`, column `m`. Every operand row has 16 bytes of TDM LDS padding (`pad = (row dwords, 4)`): the row pitch is
144 B (128 B rows) or 80 B (64 B rows), so the 16 lanes of a fragment read hit 16 distinct 16-byte bank groups of the 256-byte bank period.

### Tiles (`MxTile`)

| regime | tile | waves (M x N) | threads | blocks per wave |
|---|---|---|---|---|
| S (skinny / decode / split-K) | `32x128` | 2 x 2 | 128 | 1 x 4 |
| S | `64x128` | 2 x 4 | 256 | 2 x 2 |
| M (mid-batch) | `128x128` | 4 x 2 | 256 | 2 x 4 |
| L (prefill) | `256x128` | 4 x 4 | 512 | 4 x 2 |
| L | `256x256`, `256x256_c4x4` | 4 x 4 | 512 | 4 x 4 |
| L | `256x256w8`, `256x256w8_c4x4` | 2 x 4 | 256 | 8 x 4 |

`256x256` MxFP8: one slot is A `256 x 144` + B `256 x 144` + scales `2 x 1 KiB` = 75,776 B, two slots 151,552 B (+ the declared extents of the interleaved ring group: the kernel's `lds_bytes` is
226,304 B), under the 320 KiB of a workgroup (`MxGemmCfg::check` asserts the ring and the epilogue scratch fit; the compose test asserts `lds_bytes <= 320 KiB` for every kernel).
`c4x4`: a 4 x 4 cluster of workgroups shares the operand tiles by multicast (the A tile and its scales go to the workgroups of the same cluster row, B to those of the same column;
`TensorTile::wg_mask` is 0 outside a cluster, the masks are computed from the TTMP cluster position inside one; the kernel declares `cluster_dims = 16`), every K slot is closed by a
cluster barrier after the wave's LDS reads completed (`MxGemmCfg::lock`, lockstep). A cluster launch has no grid z (`WorkgroupIdZ` is not the workgroup position there): no split-K / batch form of the cluster tile.

`256x256w8[_c4x4]` (a8w8 / a16w16, unbatched, no split-K): the same `256x256` tile over 8 waves (2 x 4, 256 threads: 512 VGPRs per wave instead of the 256 of the 16-wave tile, where the 128 accumulator
VGPRs plus the operand fragments sit on the 256-VGPR cliff). Its 32 accumulator blocks are 256 VGPRs; the loop entry copies ONE shared zero fragment into them (32 separate zero tuples are kept apart by the allocator: 624 VGPRs
with `_la`). Compiled (`amdc emit .. --target gfx1250`): `gemm_a8w8_mxfp8_g1250_256x256w8_c4x4_la_seg` 384 VGPRs, `..._c4x4_seg` 368, `..._w8_la_seg` 384, a16w16 `..._c4x4_la_seg` 336, no scratch / LDS spill.

**LDS segment separation (`_seg`, `MxGemmCfg::seg_sep`)**: each 64 KB window `[64K s, 64K (s + 1))` of the LDS is a physical segment that serves one LDS pipe at a time (256 B / clk / WGP); with A and B in the SAME
window the `ds_load_b128` fragment reads of the two operands queue on one segment, in different windows they run on two (512 B / clk / WGP). `_seg` (2-slot rings whose A and B slot are at most 64 KB; not with `_k2`: its `256 x 272` slot is
69,632 B) places the A slots at `[0, 64K)` and `[64K, 128K)`, the B slots at `[128K, 192K)` and `[192K, 256K)` and the scale tiles behind (`[256K, ..)`): every (A slot, B slot) pair is in two different segments. `256x256w8_c4x4_seg`:
`lds_bytes` = 267,264 (the 4 x 64 KB windows + the scale ring group with its declared extents), under the 320 KiB. The epilogue scratch (`EPIW`) stays over the first A slot.

### Stage instances (all `StageInst`, sequentially `emit`ted: GV-STAGE checks the hand-overs)

| key | prim | builder | what |
|---|---|---|---|
| `mma.tdm_mx_tile` | A | `mainloop_stage` | the pipeline around `MxGemmBody`: per window `tm x tn` WMMAs per atom step into loop-carried accumulators; hands the accumulators over as `acc` (one `Frag8` per 16 x 16 block) |
| `move.tdm_mx_ring` | M | `MxGemmBody::stage` (the producer of the main loop) | one tensor load per operand per wave per K slot (every wave a row slice of A / B / SA / SB, `wait_tensor(0)` completes the wave's slice, the loop barrier publishes it), descriptors group 1 built once, group 0 per load |
| `map.tdm_mx_gather` | E | `epi_gather_stage` | the accumulators of each block row through a per-wave private LDS scratch (`EPIW`, overlaid on the dead rings: `lds_reuse`, checked by `gpu_protocol`) into row-contiguous chunks of 8 f32 per wave step (lane `l`: row `l / (2 tn)` of the pass, columns `8 (l % (2 tn))`) |
| `move.tdm_mx_gather_store` | M | `epi_gather_store_bf16_stage` | the plain bf16 epilogue (`G1250GemmEpi::Bf16`): `epi_gather_stage` + `store_bf16_stage` fused per block row (write row `i` to the scratch, read back its `tn` steps of 8 f32, pack, store, then row `i + 1`): at most `8 tn` gathered f32 live next to the accumulators still to be written instead of all `8 tm tn` (256 more VGPRs on a `256x256` tile over 8 waves) |
| `map.tdm_mx_bias_add` | E | `bias_add_stage` | `y = x + bias[n] (+ res[m, n])` in f32 (one bias chunk load per lane, one residual chunk per step) |
| `move.tdm_mx_store` | M | `store_bf16_stage`, `store_f32_stage` | `v_cvt_pk_bf16_f32` + one 16-byte store per step (row-contiguous 32-byte segments per 2 lanes), or two 16-byte f32 stores (split-K partials); rows past `M` dropped by the descriptor |
| `quant.mx_block32` | Q | `mx_quant_stage` | `block32_e8m0` + `v_cvt_scalef32_pk8_{fp8,fp4}_f32` on the gathered rows: the 4 lanes of a quad hold one 32-column block (no bf16 round trip) |
| `move.mx_store` | M | `mx_store_stage` | quantized data (b64 FP8 / b32 FP4) + one E8M0 byte per quad (leader lane), natural `[M, N / 32]` layout |

Epilogues (`G1250GemmEpi`; `Bf16` is emitted as the fused `move.tdm_mx_gather_store` stage, the others as `map.tdm_mx_gather` + their stages): `Bf16`, `Fp32SplitK` (partial `[S, M, N]`), `Bf16SplitKAtomic` (`_splitka`: packed-bf16 atomics into the zeroed `C`, section 6.10), `BiasAddBf16 { has_residual }` (the sum in f32, one rounding), `MxQuant { out_dtype }` (`tn` even).
The builders take `seq`: sequential emission (a contract with `live_in` and a hand-over, GV-STAGE) or `compose`d units (no contract).

Main-loop options (name suffixes after the epilogue suffix, `MxGemmCfg`; `_k4` 512 K per slot for the batched FP8 GEMM and `_ssh` shuffled 128-byte scale tiles: section 6.10): `_r<3..6>` a deeper ring (`slots`) with relaxed tensor waits (`relax`: each window completes the stage issued two windows before and leaves the
`slots - 2` newest stages in flight; the K of the launch must have at least `slots` K slots, a host contract declared to the verifier; `256x256_c4x4` fits `_r3` only: 227 KiB of ring); `_la` the A-fragment look-ahead
(the fragments of block row `i + 1` are loaded before the WMMAs of row `i`: two register sets, 256 VGPRs per wave in a 512-thread workgroup); `_sp` (cluster tiles) the split cluster barrier of `tdm_f4` (the signal goes
out once the slot's fragments are read, the wait is at the end of the window); `_k2` (`a8w8` / `a8w4`, `MxFp8K256` / `MxFp8Fp4K256`) 256 K per ring slot (two atoms, half the K-slot barriers; K and every
split a multiple of 256); `_co` cooperative whole-tile tensor loads (below); `_m2` / `_xb` the `mode2` scheduling mode and `SCHED_MODE.DISABLE_XDL_ARB_STALL`; `_seg` (the last suffix) the LDS segment separation above. Measured in section 5; the dispatch uses `_r3_la`, and `_k2` where it fits.

### Kernel ABI and host contract (`MxAbi`, `build_mx_gemm`)

Pointers `a @0, b @8, [sa, sb], c`, then `[bias, [res]] | [qscale]`, then the i32 `m, n, k`, `[ksplit]`, `[bsa, bsb, bssa, bssb, bsc]` (batched: dense `[B][rows][K]` batches,
the strides in bytes). `N = grid x * BN`, `grid y = ceil(M / BM)`, A / SA are allocated for `grid y * BM` rows (the pad rows may hold anything: the output descriptors cover `M` rows and drop the
rest), `K` a multiple of the slot's K; split-K: grid z = S, `ksplit = K / S` (a multiple of the slot's K), the partials `[S, M, N]` f32. Ranges (checked as host contracts so that every tile
offset fits 32 bits): `M <= 16384` (split-K 8192, batch 2048), K slots <= 256 (64 / 32), batch <= 128, S <= 16.

## 2. Kernel families (`amdgpu_kernels::gemm::g1250`)

* `gemm_a8w8_mxfp8_g1250_<tile>[_splitk|_bias|_bias_add|_qfp8|_qfp4]` (#2), `gemm_a8w4_mxfp_g1250_<tile>[_splitk|_bias|_bias_add]` (#3),
  `gemm_a4w4_mxfp4_g1250_{32x128,64x128,128x128}[_splitk|_bias|_bias_add]` (#1), `gemm_a16w16_bf16_g1250_<tile>[_splitk|_bias|_bias_add]` (#4a); `<tile>` = `32x128`, `64x128`,
  `128x128`, `256x128`, `256x256_c4x4`.
* `router_gemv_bf16_g1250_n<N>_k<K>[_bf16]` (#4b), `N` in 128 / 256 / 384, `K` in 2560 / 5120 / 7168, `M <= 16`: one wave32 per (row, expert), 8 experts per CTA. The lane's 16-byte chunks are
  multiplied and summed by an `fma` chain in step order, then the fixed DPP all-reduce tree of `wave_allreduce_w` sums the wave: no atomics, no split reductions, so the logits are bit-identical
  run to run whatever the launch shape. f32 logits, or bf16 with `_bf16`.
* `bmm_a8w8_mxfp8_g1250_<tile>`, `bmm_a16w16_bf16_g1250_<tile>` (#5), `tile` in `32x128`, `64x128`, `128x128`: grid z = the batch (MLA `W_UK`: B = 64 / 128, N = 512, K = 128; `W_UV`: N = 128,
  K = 512; the `o_groups` projection as grouped batches).
* `gemm_splitk_reduce_g1250_s<S>` (`S` in 2 ..= 16, `M <= 256`, `N <= 16384`): a lane sums the S f32 partials of 4 consecutive elements in split order (S 16-byte loads) and stores 4 bf16 (one 8-byte store).

## 3. Graph layer (`amdgpu-graph`)

* `dispatch::g1250_gemm_config_epi(kind, epi, m, n, k, wgps)` (`g1250_gemm_config` without an epilogue): the router GEMV for `kind = bf16_router` and `m <= 16`; **S** (`m <= 64`): `32x128`
  (`m <= 32`) or `64x128`; **M** (`m <= 512`): `128x128`, narrowed to `64x128` / `32x128` while the tiles would fill fewer than `wgps / 8` workgroup processors (`128 x 512 x 512` -> `32x128`); split-K
  (S, and M up to `m = 128`; unfused epilogues keep S = 1): S in 8 / 4 / 3 / 2, the largest with `tiles * S <= wgps`, `K / S` a whole number of K slots of at least 640 elements and 3 slots (DSv4: `16 x 2560 x 5120`
  S = 8, `128 x 4608 x 5120` S = 4, `16 x 5120 x 2304` mxfp4 S = 3) into `<kernel>_splitk` + `gemm_splitk_reduce_g1250_s<S>`; **L**: `256x256_c4x4` when `n % 1024 == 0` and `ceil(m / 256) % 4 == 0`, else
  `256x128` (`a8w4`: `256x128`, which beat the cluster tile on `4096 x 6144 x 7168`; `mxfp4`: `128x128`; the 512-aligned persistent f4 kernels of `probes::g1250_gemm_dispatch` stay selectable:
  `G1250GemmPlan::shipped_f4`); the ring `_r3_la` (below) on every unsplit kernel with at least 3 K slots and on the FP8 split-K kernels; `_k2` (256 K per slot) on the non-cluster `a8w8` / `a8w4` kernels whose (split) K is a whole number of >= 3 slots of 256 (`a8w8` `128 x 4608 x 5120` S = 4; `a8w4` `16 x 4608 x 5120` S = 4, `128 x 5120 x 2304` S = 3 on `64x128`, `4096 x 6144 x 7168` `256x128` without the ring: `_la_k2`). `g1250_bmm_kernel(kind, b, m, n, k)`.
* `compose::g1250_gemm`, `g1250_gemm_epi`, `g1250_bmm`: the `Composition` (family `gemm_g1250` / `bmm_g1250`, the kernels with the reduce kernel when `splits > 1`, the tile).
* `fusion/rules_1250.rs`: `Gemm + Bias + Add` -> `*_bias_add`, `Gemm + Bias` -> `*_bias`, `Gemm(mxfp8) + QuantMx(natural layout)` -> `*_qfp8` / `*_qfp4`, a single `Gemm` (`mxfp8`, `a8w4`,
  `mxfp4`, `bf16`, `bf16_router`) and `BatchedGemm` (`kind` `mxfp8` | `bf16`); two new ops: `bias` (`x [M, N]`, `bias [N]`) and `bmm`. `canonical::graphs_1250` has the multi-stage DSv4 sub-graphs
  `Add + RmsNorm + QuantMx(fp8) -> Gemm(mxfp8)` and `Gemm(mxfp8) + Bias + Add + RmsNorm + QuantMx(fp4)`.

## 4. Checks (host)

`crates/amdgpu-kernels/tests/g1250_gemm_compose.rs`: every canonical kernel (all families x tiles x epilogues, the 9 router shapes in both output types, the reduce kernels S = 2 ..= 16) passes
`verify_ir` (GV-STAGE, the tile protocol of the TDM rings, tensor / buffer bounds), compiles for `gfx1250` through the G5 hang rules (`GV-1250-TDM-DESC`, `GV-1250-MCAST`, ...), assembles
in-process, and every emitted instruction line encodes like `llvm-mc`; representative kernels match clang's `.text`; ten representative kernels pass the Lean 4 export and machine check
(`ProtoSafe` of the TDM rings and the scratch, `AsmPathSafe` of the emitted assembly); every name of the dispatch rules over a shape grid and of the canonical graph plans builds.
`crates/amdgpu-graph/tests/fusion.rs`, `dispatch` / `compose` unit tests: the rules, regimes and fusions.

Not checked by the host gates: numerical results and performance (section 5 runs them on MI450), and the `K % 512` persistent kernels' schedule (not touched).

## 5. Hardware results (MI450, `gfx1250`)

Harness: `tools/mi450/g1250_run.py` (`g1250_bench.py`, `g1250_fam_gemm.py`, `g1250_baselines.py`, launcher library `g1250_pylaunch.cpp`): every kernel is compiled by `amdc emit <name> --target gfx1250
--backend own`, validated against its formal contract (`Kern.check_contract`) and launched under a polled watchdog (`libg1250_pylaunch.so`; cluster kernels only with
their `4 x 4` cluster dims), and compared with `dequant(A) @ dequant(B)^T` in f32 (random FP8 / FP4 / BF16 operands, E8M0 scales 2^-2 .. 2^2). Tolerance: `|err| <= 0.0045 |ref| + 0.004 rms(ref)` (bf16 output).

**Numerics: every kernel passed on the first run: 0 NaN, 0 out-of-tolerance elements** - `gemm_a8w8_mxfp8` (S `16 x 2560 x 5120`, M `128 x 4608 x 5120`, L `4096 x 7168 x 7168`; `32x128`, `64x128`, `128x128`,
`256x128`, `256x256_c4x4`; unsplit, split-K S = 2 / 4 / 8 + reduce), `gemm_a8w4_mxfp` (`16 x 4608 x 5120`, `128 x 5120 x 2304`, `4096 x 6144 x 7168`), `gemm_a4w4_mxfp4` (`16 x 5120 x 2304`, `128 x 4608 x 5120`,
`4096 x 7168 x 7168`; K = 2304 = 9 x 256 with S = 3), `gemm_a16w16_bf16` (`128 x 512 x 512`, `4096 x 8192 x 5120`), the fused epilogues `_bias`, `_bias_add`, `_qfp8`, `_qfp4` (the quantized output through the MX
check; the WMMA accumulation noise is ~1e-4 of the row rms, which is why the FP8 check carries an absolute term of `5e-4 rms`), `router_gemv_bf16` (`N = 384, K = 5120`, `M = 1 / 4 / 16`, f32 and bf16 logits,
bit-identical across repeated launches), `bmm_a8w8_mxfp8` / `bmm_a16w16_bf16` (`B = 16 / 32 / 64`: `32 x 512 x 128`, `64 x 512 x 128`, `1024 x 128 x 512`), and the `_r3` / `_la` / `_sp` options. The shipped `K % 512`
MXFP4 kernels of `probes::g1250_gemm_dispatch` (B pre-shuffled in the vendor layout) also pass on `128 x 4608 x 5120` and `4096 x 7168 x 7168` (`bad = 0`, max relative error 5.6e-4 / 4.2e-4).

Timing: median of back-to-back launches, **warm** = same buffers, **cold** = rotating through >= 1.5 GB of operand sets; the split-K rows time the GEMM + reduce kernel pair. Vendor baselines: the best (lowest cold)
of the vendor ASM kernels (`f8gemm_bf16_mxfp8fp8` / `mxfp8fp4` `_BpreShuffle` tiles `64x512_4x1`, `128x128_4x4`, `256x256_4x2`, `256x256_4x4`, split-K 1 / 2 / 4 / 8, and its tuned default; the `f4gemm`
default for MXFP4), FlyDSL (`gemm_a16w16`, `batched_gemm_a8w8`) and hipBLASLt (`torch.matmul` / `torch.bmm`); the vendor operands are not pre-shuffled for the timing (the layout does not change the time).
"vendor / ours" > 1 = ours is faster. The first row of each case is the kernel the first hardware dispatch chose, the last row the current choice (`dispatch::g1250_gemm_config`), with the intermediate steps in between.

### #2 `gemm_a8w8_mxfp8` (`16 x 2560 x 5120`, `128 x 4608 x 5120`, `4096 x 7168 x 7168`)

| case | kernel | shape | ours warm / cold (us) | TFLOPS (cold) | vendor warm / cold (us) | vendor / ours (cold) | best vendor candidate |
|---|---|---|---|---|---|---|---|
| S | `32x128_splitk + reduce s8` | M=16 N=2560 K=5120 | 6.84 / 9.08 | 46 | 6.18 / 7.10 | 0.78x | vendor ASM 64x512_4x1 split-K 8 |
| S | `32x128_splitk_r3_la + reduce s8` | M=16 N=2560 K=5120 | 6.72 / 8.81 | 48 | 6.18 / 7.10 | 0.81x | vendor ASM 64x512_4x1 split-K 8 |
| M | `128x128` | M=128 N=4608 K=5120 | 18.30 / 30.69 | 197 | 8.15 / 9.29 | 0.30x | vendor ASM 256x256_4x2 split-K 4 |
| M | `128x128_splitk_r3_la + reduce s4` | M=128 N=4608 K=5120 | 10.56 / 12.68 | 476 | 8.15 / 9.29 | 0.73x | vendor ASM 256x256_4x2 split-K 4 |
| M | `128x128_splitk_r3_la_k2 + reduce s4` | M=128 N=4608 K=5120 | 9.67 / 11.31 | 534 | 8.15 / 9.29 | 0.82x | vendor ASM 256x256_4x2 split-K 4 |
| L | `256x256_c4x4` | M=4096 N=7168 K=7168 | 178.50 / 178.87 | 2353 | 63.81 / 67.39 | 0.38x | vendor ASM 256x256_4x4 split-K 1 |
| L | `256x256_c4x4_r3_la` | M=4096 N=7168 K=7168 | 140.39 / 143.16 | 2940 | 63.81 / 67.39 | 0.47x | vendor ASM 256x256_4x4 split-K 1 |

### #3 `gemm_a8w4_mxfp` (`16 x 4608 x 5120`, `128 x 5120 x 2304`, `4096 x 6144 x 7168`)

| case | kernel | shape | ours warm / cold (us) | TFLOPS (cold) | vendor warm / cold (us) | vendor / ours (cold) | best vendor candidate |
|---|---|---|---|---|---|---|---|
| S | `32x128_splitk + reduce s4` | M=16 N=4608 K=5120 | 6.98 / 9.77 | 77 | 7.26 / 7.82 | 0.80x | vendor ASM 64x512_4x1 split-K 4 |
| S | `32x128_splitk_r3_la + reduce s4` | M=16 N=4608 K=5120 | 6.40 / 8.82 | 86 | 7.26 / 7.82 | 0.89x | vendor ASM 64x512_4x1 split-K 4 |
| S | `32x128_splitk_r3_la_k2 + reduce s4` | M=16 N=4608 K=5120 | 5.90 / 7.91 | 95 | 7.26 / 7.82 | 0.99x | vendor ASM 64x512_4x1 split-K 4 |
| M | `128x128` | M=128 N=5120 K=2304 | 8.49 / 13.57 | 223 | 5.14 / 6.79 | 0.50x | vendor ASM 64x512_4x1 split-K 1 |
| M | `128x128_splitk_r3_la + reduce s3` | M=128 N=5120 K=2304 | 8.30 / 9.60 | 315 | 5.14 / 6.79 | 0.71x | vendor ASM 64x512_4x1 split-K 1 |
| M | `64x128_splitk_r3_la_k2 + reduce s3` | M=128 N=5120 K=2304 | 7.30 / 8.54 | 354 | 5.14 / 6.79 | 0.80x | vendor ASM 64x512_4x1 split-K 1 |
| L | `256x256_c4x4` | M=4096 N=6144 K=7168 | 182.66 / 191.32 | 1886 | 46.64 / 57.91 | 0.30x | vendor ASM 256x256_4x4 split-K 1 |
| L | `256x128_r3_la` | M=4096 N=6144 K=7168 | 129.40 / 141.09 | 2557 | 46.64 / 57.91 | 0.41x | vendor ASM 256x256_4x4 split-K 1 |
| L | `256x128_la_k2` | M=4096 N=6144 K=7168 | 99.63 / 114.95 | 3139 | 46.64 / 57.91 | 0.50x | vendor ASM 256x256_4x4 split-K 1 |

### #1 `gemm_a4w4_mxfp4` (`16 x 5120 x 2304`, `128 x 4608 x 5120`, `4096 x 7168 x 7168`)

| case | kernel | shape | ours warm / cold (us) | TFLOPS (cold) | vendor warm / cold (us) | vendor / ours (cold) | best vendor candidate |
|---|---|---|---|---|---|---|---|
| S | `32x128` | M=16 N=5120 K=2304 | 3.84 / 9.01 | 42 | - | - |  |
| S | `32x128_splitk + reduce s3` | M=16 N=5120 K=2304 | 4.71 / 6.18 | 61 | - | - |  |
| M | `128x128` | M=128 N=4608 K=5120 | 11.24 / 17.15 | 352 | 10.03 / 11.62 | 0.68x | vendor ASM / FlyDSL (tuned default) |
| M | `128x128_splitk + reduce s4` | M=128 N=4608 K=5120 | 8.70 / 10.97 | 551 | 10.03 / 11.62 | 1.06x | vendor ASM / FlyDSL (tuned default) |
| L | `128x128` | M=4096 N=7168 K=7168 | 98.06 / 108.06 | 3895 | 35.06 / 42.22 | 0.39x | vendor ASM / FlyDSL (tuned default) |
| L | `128x128_r3_la` | M=4096 N=7168 K=7168 | 97.98 / 104.31 | 4035 | 35.06 / 42.22 | 0.40x | vendor ASM / FlyDSL (tuned default) |

(The vendor `f4gemm` path does not run `M = 16`.) The shipped persistent / non-persistent `K % 512` kernels (B pre-shuffled in the vendor layout, `dispatch::choose_bf16_aiter_b_shuffled`) on the same host
harness (`tests/gpu/g1250_f4own_host.cpp`, warm): `128 x 4608 x 5120` **5.75 us** (vendor ASM warm 10.0 us: 1.7x faster), `4096 x 7168 x 7168` **46.6 us** (vendor warm 35.1 us: 0.75x; `n / 256 = 28` tiles do not
divide the 256 persistent workgroups, so the non-persistent `256x256_c4x4` kernel runs two rounds of 224 / 224 tiles).

### #4 `gemm_a16w16_bf16` and `router_gemv_bf16` (`128 x 512 x 512`, `4096 x 8192 x 5120`; `4 x 384 x 5120`)

| case | kernel | shape | ours warm / cold (us) | TFLOPS (cold) | vendor warm / cold (us) | vendor / ours (cold) | best vendor candidate |
|---|---|---|---|---|---|---|---|
| M | `128x128` | M=128 N=512 K=512 | 4.43 / 4.64 | 14 | 4.24 / 4.27 | 0.92x | hipBLASLt |
| M | `32x128_r3_la` | M=128 N=512 K=512 | 3.16 / 3.33 | 20 | 4.24 / 4.27 | 1.28x | hipBLASLt |
| L | `256x256_c4x4` | M=4096 N=8192 K=5120 | 188.00 / 202.45 | 1697 | 425.48 / 400.56 | 1.98x | FlyDSL |
| L | `256x256_c4x4_r3_la` | M=4096 N=8192 K=5120 | 173.64 / 186.46 | 1843 | 425.48 / 400.56 | 2.15x | FlyDSL |

(hipBLASLt on gfx1250 is slow at the L shape - 400 us - and FlyDSL's default policy equals it; the vendor columns above are the best of hipBLASLt, FlyDSL `gemm_a16w16` and its TDM kernels.)

| kernel | shape | ours warm / cold (us) | GB/s (cold) | hipBLASLt warm / cold (us) | hipBLASLt / ours (cold) |
|---|---|---|---|---|---|
| `router_gemv_bf16_n384_k5120` | M=1 N=384 K=5120 | 4.78 / 10.97 | 359 | 26.57 / 42.64 | 3.89x |
| `router_gemv_bf16_n384_k5120_bf16` | M=1 N=384 K=5120 | 4.77 / 10.95 | 360 | 26.38 / 42.44 | 3.88x |
| `router_gemv_bf16_n384_k5120` | M=4 N=384 K=5120 | 5.04 / 10.77 | 369 | 26.67 / 42.75 | 3.97x |
| `router_gemv_bf16_n384_k5120_bf16` | M=4 N=384 K=5120 | 4.95 / 10.65 | 374 | 26.65 / 42.90 | 4.03x |
| `router_gemv_bf16_n384_k5120` | M=16 N=384 K=5120 | 5.96 / 11.40 | 361 | 26.61 / 43.33 | 3.80x |
| `router_gemv_bf16_n384_k5120_bf16` | M=16 N=384 K=5120 | 5.79 / 11.83 | 348 | 26.57 / 42.51 | 3.59x |

### #5 batched GEMM (`B = 16, M = 32, N = 512, K = 128` / `B = 32, M = 64` / `B = 64, M = 1024, N = 128, K = 512`)

| case | kernel | shape | ours warm / cold (us) | TFLOPS (cold) | vendor warm / cold (us) | vendor / ours (cold) | best vendor candidate |
|---|---|---|---|---|---|---|---|
| S | `bmm_a8w8_mxfp8_32x128` | B=16 M=32 N=512 K=128 | 2.15 / 2.69 | 24.9 | 3.15 / 3.13 | 1.16x | hipBLASLt |
| S | `bmm_a8w8_mxfp8_64x128` | B=16 M=32 N=512 K=128 | 2.47 / 2.88 | 23.3 | 3.30 / 3.47 | 1.20x | hipBLASLt |
| S | `bmm_a8w8_mxfp8_128x128` | B=16 M=32 N=512 K=128 | 2.67 / 3.38 | 19.9 | 3.18 / 3.52 | 1.04x | hipBLASLt |
| S | `bmm_a8w8_mxfp8_128x128_r3` | B=16 M=32 N=512 K=128 | 2.89 / 3.59 | 18.7 | 3.03 / 3.64 | 1.01x | hipBLASLt |
| S | `bmm_a8w8_mxfp8_64x128_r3` | B=16 M=32 N=512 K=128 | 2.63 / 3.09 | 21.7 | 3.09 / 3.44 | 1.11x | hipBLASLt |
| S | `bmm_a16w16_bf16_32x128` | B=16 M=32 N=512 K=128 | 1.76 / 2.63 | 25.5 | 3.18 / 3.58 | 1.36x | hipBLASLt |
| S | `bmm_a16w16_bf16_64x128` | B=16 M=32 N=512 K=128 | 1.93 / 2.95 | 22.7 | 3.19 / 3.46 | 1.17x | hipBLASLt |
| S | `bmm_a16w16_bf16_128x128` | B=16 M=32 N=512 K=128 | 2.25 / 3.33 | 20.2 | 3.31 / 3.59 | 1.08x | hipBLASLt |
| S | `bmm_a16w16_bf16_128x128_r3` | B=16 M=32 N=512 K=128 | 2.49 / 3.57 | 18.8 | 3.04 / 3.60 | 1.01x | hipBLASLt |
| S | `bmm_a16w16_bf16_64x128_r3` | B=16 M=32 N=512 K=128 | 2.13 / 3.14 | 21.4 | 3.04 / 3.51 | 1.12x | hipBLASLt |
| M | `bmm_a8w8_mxfp8_32x128` | B=32 M=64 N=512 K=128 | 2.27 / 3.84 | 70.0 | 5.57 / 5.96 | 1.55x | hipBLASLt |
| M | `bmm_a8w8_mxfp8_64x128` | B=32 M=64 N=512 K=128 | 2.50 / 3.93 | 68.3 | 5.55 / 5.94 | 1.51x | hipBLASLt |
| M | `bmm_a8w8_mxfp8_128x128` | B=32 M=64 N=512 K=128 | 2.72 / 4.22 | 63.6 | 5.77 / 6.22 | 1.47x | hipBLASLt |
| M | `bmm_a8w8_mxfp8_128x128_r3` | B=32 M=64 N=512 K=128 | 2.96 / 4.41 | 60.8 | 5.82 / 6.20 | 1.41x | hipBLASLt |
| M | `bmm_a8w8_mxfp8_64x128_r3` | B=32 M=64 N=512 K=128 | 2.72 / 4.15 | 64.6 | 5.57 / 5.95 | 1.43x | hipBLASLt |
| M | `bmm_a16w16_bf16_32x128` | B=32 M=64 N=512 K=128 | 1.86 / 3.59 | 74.7 | 5.57 / 5.95 | 1.66x | hipBLASLt |
| M | `bmm_a16w16_bf16_64x128` | B=32 M=64 N=512 K=128 | 2.11 / 3.60 | 74.6 | 5.58 / 5.94 | 1.65x | hipBLASLt |
| M | `bmm_a16w16_bf16_128x128` | B=32 M=64 N=512 K=128 | 2.33 / 3.92 | 68.4 | 5.58 / 5.96 | 1.52x | hipBLASLt |
| M | `bmm_a16w16_bf16_128x128_r3` | B=32 M=64 N=512 K=128 | 2.56 / 4.17 | 64.3 | 5.57 / 5.95 | 1.43x | hipBLASLt |
| M | `bmm_a16w16_bf16_64x128_r3` | B=32 M=64 N=512 K=128 | 2.29 / 3.83 | 70.1 | 5.56 / 5.96 | 1.56x | hipBLASLt |
| L | `bmm_a8w8_mxfp8_32x128` | B=64 M=1024 N=128 K=512 | 9.04 / 12.32 | 697.5 | 4.76 / 6.20 | 0.50x | FlyDSL batched mxfp8 |
| L | `bmm_a8w8_mxfp8_64x128` | B=64 M=1024 N=128 K=512 | 8.90 / 12.30 | 698.1 | 4.74 / 6.20 | 0.50x | FlyDSL batched mxfp8 |
| L | `bmm_a8w8_mxfp8_128x128` | B=64 M=1024 N=128 K=512 | 6.59 / 8.70 | 987.3 | 4.72 / 6.22 | 0.71x | FlyDSL batched mxfp8 |
| L | `bmm_a8w8_mxfp8_128x128_r3` | B=64 M=1024 N=128 K=512 | 6.74 / 8.76 | 980.9 | 4.75 / 6.18 | 0.71x | FlyDSL batched mxfp8 |
| L | `bmm_a8w8_mxfp8_64x128_r3` | B=64 M=1024 N=128 K=512 | 9.26 / 12.10 | 710.1 | 4.77 / 6.17 | 0.51x | FlyDSL batched mxfp8 |
| L | `bmm_a16w16_bf16_32x128` | B=64 M=1024 N=128 K=512 | 14.63 / 19.60 | 438.2 | 67.17 / 72.34 | 3.69x | hipBLASLt |
| L | `bmm_a16w16_bf16_64x128` | B=64 M=1024 N=128 K=512 | 10.21 / 13.12 | 654.9 | 67.89 / 72.75 | 5.54x | hipBLASLt |
| L | `bmm_a16w16_bf16_128x128` | B=64 M=1024 N=128 K=512 | 9.04 / 11.31 | 759.2 | 68.51 / 72.35 | 6.40x | hipBLASLt |
| L | `bmm_a16w16_bf16_128x128_r3` | B=64 M=1024 N=128 K=512 | 8.67 / 11.96 | 718.0 | 68.39 / 72.93 | 6.10x | hipBLASLt |
| L | `bmm_a16w16_bf16_64x128_r3` | B=64 M=1024 N=128 K=512 | 12.18 / 15.86 | 541.5 | 68.91 / 73.02 | 4.60x | hipBLASLt |

(FlyDSL's batched FP8 kernel needs at least 2 K tiles: it runs only at the L shape, where it takes 6.2 us cold against 8.7 us for `128x128` - `0.71x`; at S / M the vendor column is hipBLASLt `torch.bmm`.)

### Large tiles: the 8-wave tile (`256x256w8`) and the split LDS segments (`_seg`)

The Large-regime options of section 3 that were added after the first sweep, measured on `#2` (`a8w8` `4096 x 7168 x 7168`) and `#4` (`a16w16` `4096 x 8192 x 5120`) against the shipped `256x256_c4x4` and
`256x256_c4x4_r3_la` (all `c4x4` cluster kernels, every cell passes the numerical check: 0 NaN, 0 out of tolerance; ours warm / cold us):

| kernel | `#2` `a8w8` | `#4` `a16w16` |
|---|---|---|
| `256x256w8_c4x4_la_seg` (8 waves, A / B ring slots in different 64 KB LDS segments, A look-ahead) | 173.8 / 178.0 | 174.7 / 186.2 |
| `256x256w8_c4x4_seg` | 176.3 / 179.6 | 213.1 / 215.3 |
| `256x256_c4x4_la_seg` (4 waves) | 176.0 / 177.6 | 186.6 / 201.3 |
| `256x256w8_c4x4_la` | 175.2 / 178.2 | 177.8 / 194.6 |
| `256x256w8_c4x4` | 176.5 / 179.1 | 212.2 / 215.9 |
| `256x256_c4x4` (the 2-slot ring) | 177.3 / 178.4 | 190.0 / 207.6 |
| **`256x256_c4x4_r3_la`** (the 3-slot ring: the dispatch) | **139.7 / 143.3** | **172.0 / 185.0** |
| vendor (best candidate) | 62.0 / 67.7 (ASM `256x256_4x4`) | 416.3 / 394.5 (FlyDSL policy) |

The 8-wave tile and the segment placement only exist for 2-slot rings (a 3-slot ring needs ~3 x 96 KB), and on `a8w8` a 2-slot ring is limited by the K-slot barrier, not by the register file or the LDS bank
layout: all six 2-slot variants sit within 2 % of each other (173.8 .. 177.3 us warm), 20 % behind the 3-slot `256x256_c4x4_r3_la`. On `a16w16` (K = 5120 = 80 slots of 64) the best 2-slot variant,
`256x256w8_c4x4_la_seg`, gets within 1 % cold (186.2 against 185.0 us) of the 3-slot kernel and the segment placement matters (`_seg` without `_la` is 15 % slower, the plain 4-wave 2-slot kernel 12 % slower), but it
does not beat it. `dispatch::g1250_gemm_config` therefore keeps `256x256_c4x4_r3_la` for both; the `256x256w8*` / `_seg` kernels stay available (covered by the compose checks). The `a16w16` L kernel is 2.1x the vendor,
the `a8w8` L kernel 0.47x.

### What the measurements changed, and what is left

* **Split-K in the Medium regime** (`m = 128`): `128 x 4608 x 5120` 30.7 -> 12.7 us (mxfp8), `128 x 5120 x 2304` 13.5 -> 9.6 us (a8w4), `128 x 4608 x 5120` mxfp4 17.2 -> 11.0 us (**1.06x** the vendor);
  mxfp4 `16 x 5120 x 2304` 9.0 -> 6.2 us at S = 3 (K = 2304 has no power-of-two split); the M tile narrows when the grid is tiny (`128 x 512 x 512` bf16: `32x128` 3.3 us, **1.28x** hipBLASLt).
* **256 K per ring slot (`_k2`, `nsub = 2`)**: halves the K-slot barriers (56 -> 28 for K = 7168) and the stage count; it composes with `_la` / `_r3`: `128 x 4608 x 5120` mxfp8 split-K 12.7 -> 11.3 us, `16 x 4608 x 5120` a8w4
  8.8 -> 7.9 us (**0.99x** the vendor), `128 x 5120 x 2304` a8w4 9.6 -> 8.5 us (`64x128`), `4096 x 6144 x 7168` a8w4 `256x128` 141 -> 115 us (0.50x). It does not fit the `256x256_c4x4` tile: the ring is 287 KB and the kernel
  also declares **~73 KiB of LDS for spilled VGPRs** (`lds_bytes` 226 304 = 151 552 ring + 74 752; the 512-thread workgroup has 256 VGPRs per wave): `lds-spill: needs 428 032 bytes (limit 327 680)`, and a8w4 `c4x4_k2` misses by 2 KB.
  The first hardware sweep of this change also showed that a split-K whose K / S is not a multiple of 256 (`16 x 2560 x 5120`, S = 8: 640) is NOT valid for `_k2` (the dispatch checks it).
* **Cooperative tensor loads (`_co`), `mode2`, `SCHED_MODE.DISABLE_XDL_ARB_STALL` (`_m2`, `_xb`)** - tested as proposed (per-wave tensor-operation count and the per-SIMD tensor-issue / `VA_VDST` hypotheses) and **refuted**:
  `_co` (waves 0 / 1 load the halves of A, 2 / 3 of B, wave 4 all of SA, wave 5 all of SB: one 18 KB / 1 KB tensor load per wave per slot instead of four 2 KB ones, the roles identical in all 16 workgroups of the cluster)
  verifies, runs and is numerically correct, but is slower: `256x256_c4x4` 178 -> 194 us (2 slots) and 141 -> 150 us (`_r3_la`), `256x128` a8w4 138 -> 145 us, no change at M and S (split-K `128x128` 12.8 vs 12.8, `32x128`
  8.8 vs 8.9); one wave issuing a larger tile serializes the issue and leaves the other waves waiting. `_m2` (`mode2`) and `_xb` on `256x256_c4x4_r3_la`: 141.3 -> 142.6 / 142.3 / 143.3 us (both): no gain (the K loop is not
  limited by `VA_VDST` drains or WMMA arbitration, unlike the FP4 `tdm_f4` loop where `_xb2` gave 3 %). The per-operation tensor-unit cost is therefore not what limits the loop.
* **Deeper ring with relaxed tensor waits (`_r3`) + A look-ahead (`_la`)**: the L tiles 178 -> 143 us (`256x256_c4x4` mxfp8), 191 -> 141 us (a8w4 `256x128`), 202 -> 186 us (bf16), the split-K tiles 5 - 10 %.
  `_la` alone does nothing on the 2-slot ring (the window waits for the stage), `_r3` alone gives 10 %, together 20 %. A 4-slot ring does not fit LDS (378 KB), `_sp` (split cluster barrier) gives 5 % on the
  2-slot ring and nothing on the 3-slot one, and a 4-wave `256x256` tile (2 x 2 waves of 8 x 8 blocks, 928 VGPRs) was no faster (192 us): dropped.
* **Where we still trail the vendor ASM**: the L tiles (`0.47x` mxfp8, `0.50x` a8w4, `0.40x` generic mxfp4) and S / M by 0.7 - 1.0x. The root cause is visible in the disassembly of the main loop: one K slot (128 K,
  16 WMMAs per wave) is `4 x { ds_load fragments; s_wait_dscnt 0; 4 WMMAs }` followed by `s_wait_tensorcnt`, a workgroup barrier and the cluster rendezvous - the fragment loads of the next group / slot start only
  after the previous WMMAs and the barriers, so about half of each ~1.2 us window (ideal ~0.5 us) is exposed LDS / barrier latency. The vendor loop (and our MXFP4 `tdm_f4` kernels, which match it) software-pipelines the
  fragments ACROSS the stage boundary (two static fragment sets, `s_wait_tensorcnt` two stages ahead, signal / wait split around 4 WMMAs); porting that cross-stage fragment pipeline (`xpipe`, `pre3`, `whold`) from
  `tdm_f4.rs` to `tdm_mx.rs` is the next step, together with a persistent tile loop for the `n / 256` tile counts that do not divide 256 workgroups (`4096 x 7168`: 448 tiles in two rounds).
* **Fragment loads in the order of first use (`fb_first_use`, tested and dropped)**: the disassembly of the `_r3_la` window issues the 16 B fragment loads, the B scales and only then the A row 0 fragments, so the first
  WMMA waits (`s_wait_dscnt 0x5`) for ~25 of the ~30 LDS loads of the step. A variant that loaded A row 0 and its scales first, then the B scales and the B fragments block by block (so the first WMMA waits for 10
  loads and the other B blocks arrive while it runs) verified and ran correctly (0 NaN, 0 out of tolerance) and was **not faster**: `a8w8` L `256x256_c4x4_r3_la` 137.9 / 139.8 us against 136.3 / 146.4 us with the new
  order, `a8w4` L `256x128_la_k2` 98.8 / 116.4 against 99.1 / 118.1, `256x128_r3_la` 132.6 / 148.0 against 133.1 / 147.8, M `128x128_splitk_r3_la_k2` 9.47 / 11.35 against 9.53 / 11.33, `64x128_splitk_r3_la_k2` (a8w4)
  7.04 / 8.60 against 7.03 / 8.58. The first-WMMA LDS wait is therefore not what limits the loop (the barrier / cluster rendezvous after the window is); the option was removed again and the kernels are unchanged
  (the golden hashes are untouched).
* Batched FP8 at the L shape (`0.71x` FlyDSL): 8 x 1 tiles x 64 batches with only 4 K slots per tile are dominated by the prologue and epilogue of each tile (a persistent batch loop is the remedy).

## 6. Opt-in 2 x 2-wave, pre-shuffled-B, persistent and fast-batched kernels (CPU-verified, silicon timing pending)

Everything in this section is **built and checked on the host only** (no GPU command was run for it): no dispatch rule of section 3 chooses these kernels, `dispatch::g1250_gemm_config*` and
`g1250_bmm_kernel` are unchanged, the golden hash manifests are untouched, and the harness runs them only behind `--bps` / `--fast-bmm` (`tools/mi450/g1250_fam_gemm.py`). The reference profile is the vendor FlyDSL
kernel `gemm_a8w8_256x256_gfx1250` (`tile 256x256x128`, **2 x 2 waves**, **4 buffers**, B pre-shuffled, B ring first in the LDS, persistent N tiles) and its batched user `batched_gemm_a8w8_gfx1250`.

### 6.1 What was added to `tdm_mx` (`MxGemmCfg`, kernel-name suffixes)

| option | name | what |
|---|---|---|
| 2 x 2-wave tiles (`MxTile::T..W4`, `T64X64`) | `64x128w4`, `64x256w4`, `128x128w4`, `128x256w4`, `256x128w4`, `256x256w4`, `64x64` | 128 threads: every wave owns `tm x tn` blocks of up to `8 x 8` (`256x256w4`: a `128 x 128` quadrant = 64 blocks = **512 accumulator VGPRs**): per FLOP half the LDS fragment bytes of a 4 x 2-wave tile |
| 4-slot ring | `_r4` (existing `_r<3..6>` rule: relaxed tensor waits, K >= 4 slots) | `256x256w4` fits: 4 x (36,864 A + 32,768 B + 2 x 1 KiB scales) = 286,720 B |
| `bpre` | `_bps` | **B pre-shuffled**, planar ring with **B first** (see 6.2) |
| `persist` | `_ps` | a tile loop over any number of tiles (see 6.3) |

All are `StageInst` configurations of the same `MxGemmBody` / `build_mx_gemm`: the epilogue stages, split-K, batch, bias / residual / quantizing epilogues and the verifiers are shared. Parsing rules (`gemm::g1250::gemm_spec_of`): `_ps` then `_bps` are the LAST suffixes
(`gemm_a8w8_mxfp8_g1250_256x256w4_r4_la_bps_ps`); `_bps` needs `bn % (16 x waves) == 0` (no 16-wave `256x128`, no cluster tile, no `_seg` / `_co`), `_ps` no cluster / split-K / batch; the `w4` tiles are available for `a8w8`, `a8w4`, `a4w4`
(`#2`, `#3`, `#1`; `a4w4` = `MxFp4_16x16`, 256 K per slot) and `a16w16`.

### 6.2 The pre-shuffled B (`bpre_offset`)

`B` is the vendor `shuffle_weight(x, layout = (16, 16))` of the byte rows (FP8: K bytes = K; FP4: K / 2): `x.view(N / 16, 16, K_bytes / 32, 2, 16).permute(0, 2, 3, 1, 4)` = `[N / 16][K_bytes / 16][16 rows][16 B]`
(the task text's `[N / 16, K / 128, 16, 128]` is the same data viewed per 128-K slot; the 16-byte K chunks of the 16 rows are consecutive 256-byte runs). A lane `(h = lane / 16, m = lane % 16)` reads chunk `c` of atom `s` of a 16-row block at
`block + 16 s (atom row bytes) + 512 c + 256 h + 16 m`: the 32 lanes of every `ds_load_b128` cover ONE contiguous 512-byte run (conflict free), so the 16-byte LDS pad of the plain layout is dropped. One tensor row = one 16-row block of a K slot
(`16 x b_bytes` contiguous bytes, row stride `16 K_b`, K offset `16 koff`), each wave loads its `bn / (16 waves)` blocks. The ring is **planar with B first** (`[0, slots x B slot)`, then A, then the scale pairs), as the vendor kernel
does: the B slots of a 256-wide tile fill LDS segments 0 .. 1 and the A slots start at 128 KiB, so the fragment reads of A and B of a K slot never share a 64 KB segment (the `_seg` separation of section 1 needs a 2-slot ring; this one
works for any ring depth). The code object declares `.amdc_b_preshuffle: 7` (weights only; natural E8M0 scales and row-major activations, unlike value 6 of the FP4 kernels, which also expects the vendor's shuffled scales). The host does
`shuffle_weight_16x16(b)` (harness: `g1250_fam_gemm.shuffle_weight_16x16`).

### 6.3 The persistent tile loop (`_ps`)

Grid `(N / BN, GYS)`, kernargs `ty = ceil(M / BM)` and `ystep = GYS` after the batch strides (offsets 52 / 56 for the plain ABI). Every workgroup runs the outermost loop `y = workgroup y; y += ystep while y < ty` (`persistent_tile_loop`: the protocol
verifier simulates one tile body and checks it ends quiescent; the row is clamped to `ty - 1`, proved not claimed) over the complete tile body (prologue, K loop, epilogue; a barrier after the epilogue scratch reads protects the ring of the next tile). Any `TX`, `TY`, any
`GYS <= TY`: no divisibility of the tile count by the workgroup count, no power of two. `dispatch::g1250_mx_gemm_ps_plan` balances the rounds: with `R = ceil(TY / min(TY, wgps / TX))`, `GYS = ceil(TY / R)`. DSv4 L (`4096 x 7168 x 7168`, 28 x 16 = 448
tiles of 256 x 256): grid `(28, 8)`, every workgroup runs exactly 2 tiles (the non-persistent `256x256_c4x4` runs the 448 tiles as two rounds of 224 workgroups). `a8w4` L (`4096 x 6144 x 7168`): `(24, 8)`. This removes the launch-quantization of the cluster
tile and the `n % 1024` / `ceil(m / 256) % 4` conditions; it does NOT overlap tile `t + 1`'s prologue with tile `t`'s epilogue (the vendor kernel's carry): the tile body is self-contained, the next tile's TDM prologue starts after the barrier.

### 6.4 Skinny (`S`, `M`) and the opt-in plans

`_bps` composes with the existing split-K / `_r3_la` / `_k2` forms of the `32x128`, `64x128`, `128x128` tiles (the K offset of a split into the pre-shuffled rows is `16 x ksplit` bytes), and with the `w4` tiles (`64x128w4` .. `128x256w4`). `dispatch::g1250_mx_gemm_ps_plan(kind, m, n, k, wgps)`:
Large (`m > 512`, `n % 256 == 0`, `>= 4` K slots) = `256x256w4_r3_la_bps_ps` on the balanced persistent grid (the 4-slot `_r4` form is an alternative); otherwise the shipped kernel of `g1250_gemm_config_epi` + `_bps` (same split-K `S`, same ring), with the `w4` tiles as `alternatives` for the silicon sweep.
Task shapes (`S = 4 x 4096 x 7168`, `M = 128 x 7168 x 7168`, `L = 4096 x 7168 x 7168`; vendor ASM 7.4 / 11.4 / 67 us `a8w8`, 6.8 / 9.7 / 58 us `a8w4`) are the cases of `--bps`; their silicon timings are in section 6.8.

**Default dispatch (Sprint 2 silicon):** `g1250_gemm_config_epi` returns the pre-shuffled persistent `256x256w4_r3_la_bps_ps` (plan fields `b_preshuffled`, `persistent`; launch = `g1250_mx_gemm_ps_plan`) for Large `mxfp8` where the cluster tile applies and for Large `mxfp4` from `M = 2048`: the weight is shuffled once offline,
like the vendor's `BpreShuffle` kernels. Everything else keeps the plain-B kernels. The `S = 7` split of `K = 7168` (`_k2` ring) replaces `S = 8` for `a8w8` / `a8w4` decode.

### 6.5 Batched `#5` (`dispatch::g1250_bmm_fast_plan`, `--fast-bmm`)

FlyDSL's tile rule for `bmm_a8w8` (`pick_bmm_kernel_name` of `batched_gemm_a8w8_gfx1250.py`: minimal last-round tail, then the M tile nearest `m`, then the widest N tile; at most 4 waves, `tile_k` 128, `nb` 2 .. 4) lands on a `64 x 64` tile for
`(B = 128, M = 64, N = 128, K = 512)`: **256 workgroups = one round on 256 WGPs**, against the 128 workgroups of the shipped `64x128` / `128x128` tile (half the machine idle). `bmm_a8w8_mxfp8_g1250_64x64_r4_bps` (new tile `T64X64`: 2 x 2 waves, `2 x 2` blocks per wave, 112 VGPRs, 71,936 B of LDS)
keeps all `K / 128 = 4` slots in flight from the prologue (`_r4`: the prologue issues the first stages, the loop is the K drain) and reads the pre-shuffled weight (`WQ [B, N, K]`, `shuffle_weight`). The plan returns the tile, grid `(N / BN, ceil(M / BM), B)`, workgroups and rounds.

### 6.6 Host evidence (all CPU)

* `tools/mi450/g1250_model_gemm_ps.py` (numpy; no GPU, torch optional): `bpre_offset` equals `shuffle_weight(layout = (16, 16))`; the kernel's TDM slices (A with pad, pre-shuffled B blocks, scales) + lane fragment addresses + the scaled `16x16x128` atom reproduce `dequant(A) dequant(B)^T`
  exactly (float64; `a8w8`, `a8w4`, `a4w4`, `_k2`, tiles `32x128`, `64x64`, `64x128(w4)`, `128x128w4`, `256x256w4`, rings of 2 .. 4 slots; the `a8w8` tile also against `torch._scaled_mm` on the CPU, `2e-7`; a negative control with an un-shuffled B fails); LDS segment disjointness and the 320 KiB budget; the persistent walk
  visits every tile exactly once on 9 grids including `28 x 16` tiles on `28 x 9` and `28 x 16` workgroups.
* `g1250_gemm_compose` (canonical names: every `w4` tile x `_r3` / `_r4` / `_bps` / `_ps` for the three FP families, the skinny `_bps` split-K kernels, the bias / bias_add / quantizing epilogues on the `w4` tiles, the batched forms; plus the names of the two opt-in plans over the shape grid): IR verifiers (GV-STAGE, tile protocol, TDM extents, G5 hang rules), in-process `.co`,
  every instruction line against `llvm-mc`, clang `.text` of three of them, **Lean 4** (`ProtoSafe` / `AsmPathSafe`) on `256x256w4_r4_la_bps_ps` of all three families, the skinny split-K `_bps` kernel and the fast batched kernel; the rejected combinations (`256x128_bps`, cluster `_bps` / `_ps`, split-K `_ps`, `_seg` / `_co` + `_bps`, ...) are names outside the set.
* Compiled (`amdc emit --target gfx1250 --backend own`, then `llvm-objdump -d --mcpu=gfx1250` of the code object; 0 spill / scratch, no `ds_permute` / `ds_bpermute`):

| kernel | VGPRs | LDS bytes | `tensor_load_to_lds` | `ds_load_b128` | `v_wmma_scale_..16x16x128_f8f6f4` | `s_set_vgpr_msb` | `.co` bytes |
|---|---|---|---|---|---|---|---|
| `gemm_a8w8_mxfp8_g1250_256x256w4_r4_la_bps_ps` (#2) | 944 | 287,744 | 16 | 320 | 192 | 107 | 26,256 |
| `gemm_a8w4_mxfp_g1250_256x256w4_r4_la_bps_ps` (#3) | 880 | 222,208 | 16 | 272 | 192 | 107 | 25,872 |
| `gemm_a4w4_mxfp4_g1250_256x256w4_r4_la_bps_ps` (#1) | 864 | 296,960 | 16 | 320 | 384 | 185 | 30,096 |
| `gemm_a8w8_mxfp8_g1250_128x256w4_r4_la_bps_ps` | 688 | 211,456 | 16 | 208 | 96 | 60 | 16,656 |
| `gemm_a8w8_mxfp8_g1250_32x128_splitk_r3_la_k2_bps` (S) | 144 | 128,512 | 12 | 128 | 24 | 0 | 8,320 |
| `gemm_a8w8_mxfp8_g1250_128x128_splitk_r3_la_k2_bps` (M) | 192 | 209,920 | 12 | 160 | 48 | 0 | 9,800 |
| `gemm_a8w4_mxfp_g1250_64x128_splitk_r3_la_k2_bps` (M) | 112 | 106,496 | 12 | 80 | 24 | 0 | 7,936 |
| `bmm_a8w8_mxfp8_g1250_64x64_r4_bps` (#5) | 112 | 71,936 | 16 | 56 | 12 | 0 | 7,912 |
| `gemm_a8w8_mxfp8_g1250_256x256_c4x4_r3_la` (the dispatched L kernel, for comparison) | 256 | 302,080 | 12 | 128 | 48 | 0 | 11,128 |

(The `bmm` kernels use the scaled `v_wmma_scale_f32_16x16x128_f8f6f4` atom: the `bmm_a8w8_mxfp8` family carries E8M0 block scales. The `256x256w4` tile needs 944 of the 1024 VGPRs of a one-wave-per-SIMD workgroup: the earlier 2 x 2-wave experiment of section 5 measured 928 and no gain with a 2-slot ring; what is new here is
the 4-slot relaxed ring, the contiguous B reads and the segment placement; section 6.8 has the silicon verdict.)

### 6.7 Not done / open

* The vendor loop's cross-stage fragment pipeline (section 5, "Where we still trail") is NOT ported: the `w4` window is the same `4 x { fragment reads; WMMAs }` window of `MxGemmBody` (with `_la`), only with 64 blocks per wave per step.
* E8M0 scales stay in the natural `[rows, K / 32]` layout (the vendor kernels read pre-shuffled scales); only B is pre-shuffled.
* `bmm`: the dense `[B][rows][K]` layout of this repository, not the vendor's `[M, B, K]`.
* The `a4w4` persistent kernels of `tdm_f4` (power-of-two tile columns, `K % 512`) are untouched; `#1` gets the general `_ps` loop through the `MxFp4_16x16` kind.
* No `4 x 4` cluster multicast on the persistent kernel (`_ps` has no cluster form, `tdm_f4` / `gemm_a8w8_256x256_gfx1250` multicast needs complete clusters and a cluster-wide barrier per tile: not a quick change; the `L` gap to the vendor kernel is 2x, not close).
* Cross-CTA arrival atomics (`mhc` WMMA split, MoE multi-CTA sort / top-K): the ticket and every poll are now `buffer_atomic_add_u32 .. th:TH_ATOMIC_RETURN scope:SCOPE_DEV` (`FnBuilder::buffer_atomic_add_ret_dev`, `CachePolicy::sc1`), the device scope of `mega_mhc_gfx1250.cu` (`DEV = 2 << 3`); the indexer's counters keep the default scope until measured.

### 6.8 Silicon results (MI450, Sprint 2)

Every case below: **0 NaN, 0 out-of-tolerance elements** against the exact dequantized reference. Cold timings (median of back-to-back launches rotating through >= 1.5 GB of operand sets, hipGraph replay, microseconds; "warm" in parentheses = one operand set); vendor = the best prebuilt aiter ASM kernel
(`f8gemm_*_BpreShuffle_*_ps.co` / `64x512_4x1` split-K) or hipBLASLt / FlyDSL; `x` = vendor / ours.

| case | shipped (before) | best new | vendor | x (shipped -> new) |
|---|---|---|---|---|
| `a8w8` S `4 x 4096 x 7168` | `32x128_splitk_r3_la` S = 8 10.57 (7.94) | `32x128_splitk_r3_la_k2` S = 7 **9.26** (7.46); `_k2_bps` 9.26 (7.49) | 7.98 (7.20) | 0.76 -> 0.86 |
| `a8w8` M `128 x 7168 x 7168` | `128x128_splitk_r3_la_k2` S = 4 14.14 (12.54) | `_k2_bps` 14.20 (12.40); `128x128w4` / `64x128w4` / `64x256w4_bps` 16.1 .. 22.8; `128x256w4_ps` 34.8 | 12.01 (10.70) | 0.85 -> 0.85 |
| `a8w8` L `4096 x 7168 x 7168` | `256x256_c4x4_r3_la` 142.28 (140.46) | `256x256w4_r3_la_bps_ps` **124.44** (120.07); `_r4_la_bps_ps` 126.34; `_r4_la_bps` 125.51; `_r4_bps_ps` (no `_la`) 141.74; `128x256w4` 154.0; `256x128w4` 173.8 | 63.37 (58.51) | 0.45 -> 0.51 |
| `a8w4` S | `32x128_splitk_r3_la` S = 7 9.20 (7.59); S = 8 9.59 | `_k2` S = 7 **8.71** (7.25); `_k2_bps` 8.84 | 7.68 (7.04) | 0.80 (S = 8) -> 0.88 |
| `a8w4` M | `64x128_splitk_r3_la_k2` S = 4 13.78 (12.42) | `_k2_bps` 13.22 (11.53); `128x128(w4)_bps` 15.7 .. 16.0; `128x256w4_ps` 31.7 | 12.96 (11.00) | 0.94 -> 0.98 (not promoted: 4 %) |
| `a8w4` L `4096 x 6144 x 7168` | `256x128_la_k2` 110.71 (96.83) | `256x256w4_r3_la_bps_ps` 113.06; `_r4_la_bps_ps` 114.72; `128x256w4` 135.5 | 52.90 (42.50) | 0.48 -> 0.47: **no win, stays** |
| `a4w4` S (harness S = 7) | `32x128_splitk` 8.35 (6.79) | `32x128_r3_la_bps` 8.73 | none | - |
| `a4w4` M | `128x128_splitk_r3_la` S = 4 12.83 (11.22) | `_bps` 12.72; `128x128w4_bps` 13.22; `128x256w4_ps` 21.4 | 9.53 (5.89) | 0.74 -> 0.75 |
| `a4w4` L `4096 x 7168 x 7168` | `128x128_r3_la` 99.80 (96.75) | `256x256w4_r3_la_bps_ps` **77.52** (74.80); `_r4_la_bps_ps` 79.24; `128x256w4` 93.0 | 39.63 (33.79) | 0.40 -> 0.51 |

Shape sweep of the promoted Large kernel against the shipped one (`N = K = 7168` unless noted; cold us shipped -> `_bps_ps`): `a8w8` (shipped = `256x256_c4x4_r3_la`) `M = 1024` 67.1 -> 58.1, `2048` 71.7 -> 64.5, `3000` 136.2 -> 114.8, `4096` 141.7 -> 124.3, `8192` 279.8 -> 243.6,
`4096 x 4096 x 4096` 40.3 -> 37.4; `a4w4` (shipped = `128x128_r3_la`) `M = 1024` 27.4 -> **37.9 (slower: 1.39x)**, `2048` 51.8 -> 40.9, `3000` 76.2 -> 74.1, `4096` 99.8 -> 77.5, `8192` 190.6 -> 150.9, `4096 x 4096 x 4096` 38.7 -> 24.6. This is the rule of `G1250_GEMM_PS_MIN_M`
(`a4w4` from `M = 2048`) and of the `a8w8` condition (the cluster-tile shapes; `256x128` shapes are unmeasured and keep the shipped kernel). The pre-shuffled Small / Medium tiles run at the speed of the plain-B ones (the `_k2` ring of the `S = 7` split, not the shuffle, gave the `S` gain), the `w4` tiles are slower there.

Batched `#5` (`--fast-bmm`, `bmm_a8w8_mxfp8`, vendor = FlyDSL `batched_a8w8` / hipBLASLt `torch.bmm`): `B = 128, M = 64, N = 128, K = 512`: shipped `64x128` 5.37 (2.91), `128x128` 5.90, `64x64_r3_bps` 5.20 (2.83), `64x64_r4_bps` 6.25, `64x64_bps` 5.79, `32x128_r4_bps` 5.99,
vendor 3.46 .. 4.14 (2.08): 0.65x -> 0.67x (**not a win, stays opt-in**; the 256-workgroup single round did not pay: the 64-row tile pays more per-workgroup latency than the second round it removes). `B = 64, M = 1024`: shipped `128x128` 8.46 (5.85) is the best form (`64x128` 12.1, `64x64_bps` 9.50, `128x128_r4_bps` 9.53), vendor 6.45 (4.78): 0.76x.

The remaining 2x at Large is the vendor loop (cross-stage fragment pipeline, section 5) and its cluster multicast; neither is in the persistent kernel.

### 6.9 Silicon Rewrite C: G1 (`#1`, `#2`, `#3`, `#5`) on a quiet MI450 (cold = hipGraph replay rotating >= 1.5 GB of operand sets, bit-exact checks: 0 NaN, 0 out of tolerance in every row)

Clean baseline of the shipped kernels (ours / best vendor, us, cold): `#1` `a4w4` S `4x4096x7168` 6.55 / 7.05 (1.08x; the FlyDSL baseline now gets its A scale padded to 32 rows), M `128x7168x7168` 8.97 / 9.44 (1.05x), L `4096x7168x7168`
50.39 / 40.44 (**0.80x**); `#2` `a8w8` S 9.17 / 7.98 (0.87x), M 14.0 / 11.9 (0.85x), L 130.8 / 65.3 (0.50x); `#3` `a8w4` S 8.77 / 7.51 (0.86x), M 13.2 / 12.6 (0.96x), L 112.4 / 54.2 (0.48x); `#5` `bmm` `128x64x128x512` 5.3 / 3.8 (0.71x), `64x1024x128x512` 11.9 / 6.0 (0.50x).

**`#1` L: fixed, 1.03x.** `pick_aiter` sent `4096x7168x7168` (`28 x 16 = 448` tiles; `256 % 28 != 0`, so no persistent kernel applies) to the old non-persistent `M4_BF16_BNAT` (two rounds, 50.4 us cold). Two answers were measured on silicon:
the persistent `PCC_BF16_BNAT_VL_ZC` on the grid `(TX, GYS) = (28, 8)` (224 workgroups = 14 `4 x 4` clusters, `16 / 8 = 2` tile rows each, the kernel's contract `TY = GYS x NR` holds) is correct and takes 50.4 -> **41.0** us cold (0.97x .. 0.99x; the `whold12_msbtie_sbg_ord4_rwide` window 40.4 .. 40.7), and the
non-persistent one-tile-per-workgroup `vloop` kernel `M4_BF16_BNAT_1T` (grid `(28, 16)`, 448 workgroups, the kernel that already served `256` tiles) takes it to **38.5 .. 38.9** us against the aiter ASM 40.0 .. 40.1 (**1.03x .. 1.04x**; warm 32.8 .. 33.6 vs 33.3). The one-tile kernel is the new default of
`choose_bf16_aiter_b_shuffled` for `257 .. 512` tiles with `K >= 3072` when the persistent grid does not apply, and from `K >= 5120` also where it does (BpreShuffle layout only; the ABpreShuffle table is unchanged: that form has no silicon run here). Generality (us 1-tile / persistent / old / aiter): `4096x8192x7168` 39.0 / 44.4 / 52.0 / 44.2 (1.13x),
`2048x14336x7168` 39.1 / 41.5 / 50.8 / 40.4 (1.03x), `4096x7168x3072` 20.0 / 21.5 / 29.0 / 22.0 (1.10x), `4096x7168x4096` 25.5 / 24.7 / 34.5 / 25.6 (1.00x; at `K = 4096` the persistent kernel is 4 % faster where it applies, so it keeps that case), `3072x7168x7168` 36.6 / 47.0 / 46.3 / 32.4 (0.89x: better than before, not a win).
The persistent kernels' grid is not a free parameter: the harness takes `GYS` = the largest multiple of 4 that divides `TY` with `TX x GYS <= 256` (`--gys` overrides). `S` 6.55 / 7.05 and `M` 8.97 / 9.44 stay (skinny kernels, already above 1.0x).

**What did not help `#2` / `#3` / `#5` (all measured, all bit-exact, none promoted):**

* `_opt` (new last suffix of `gemm_{a8w8,a8w4,a4w4,a16w16}_g1250_*`: `mode2` + `SCHED_MODE` bit 2 + `zeroc` + `msbgroup` + `phicoalesce` + the scheduler recipe `reorder,ldshoist,limit=1000,wmmawar=32,msbtie` + `wmma_reuse 2`, the pipeline of the `tdm_f4` loops): `a8w4` L `256x256w4_r3_la_bps_ps` 112.5 -> **104.7** us cold (-7 %, 0.51x of the vendor, not promoted), `a8w8` L 130.3 -> 127.7 (neutral), S / M neutral. **`_opt` is refused on the batched kernels: every `bmm_..._opt` form misses the tolerance on silicon** (`gemm_spec_of` returns `None`).
* The `4 x 4` cluster for the `w4` tile with the pre-shuffled B and the persistent loop (`256x256w4_c4x4_r3_la[_bps[_ps]]`; `MxTile::T256X256W4_C4X4`, `MxGemmCfg::bpre` / `persist` now accept a cluster tile, the persistent cluster loop runs `TY = GYS x NR` tile rows in lockstep): correct on silicon (0 NaN) but 148 .. 153 us cold against 130.3 for the non-cluster `256x256w4_r3_la_bps_ps` (0.43x of the vendor). A split-load multicast (each workgroup loading 1/4 of the tile and multicasting it) is NOT a legal form: the verifier's `GV-1250-MCAST-REQ` rule states that the workgroups named by a mask must issue the SAME request (the hardware matches the requests and fetches once), so the redundant-looking loads are the multicast and the L2 traffic is already shared; the gap to the vendor loop at L is therefore the loop schedule (section 5), not the operand traffic.
* Fused split-K (`gemm_{a8w8,a8w4}_mxfp8_g1250_<tile>_splitkf<S>[..]`, opt-in; `MxGemmCfg::fused_splits`, harness `<tile>@f<opts>:S`): every wave stores its partial rows (device-coherent), takes a ticket on a per-(tile, wave) counter (one lane, device-scope atomic), and the wave holding the last ticket reloads the `S` partials in split order, rounds once and stores bf16 (verified by `buf_last_arriver`; correct on silicon). It is NOT faster than the reduce kernel: `S` `4x4096x7168` `S = 7` 7.57 / 10.09 us (warm / cold) against 7.46 / 9.18 with the reduce kernel, `M` `S = 4` 15.2 / 18.7 against 12.5 / 14.1: the store -> release -> ticket -> reload chain costs about four device-scope round trips, as much as the second launch it saves. The split-K kernel alone (no reduce) takes 3.3 / 5.6 us (S) and 8.4 / 10.5 us (M), i.e. the reduce launch is 3.5 .. 4 us of the S / M times (a8w8 S 9.2 -> 5.6, M 14.0 -> 10.5: the pair is 0.86x / 0.85x of the vendor, the kernel alone 1.4x / 1.1x).
* `_co` (cooperative tensor loads: 1 tensor operation per wave per K slot instead of 4, i.e. within the 3 outstanding tensor operations per wave of the hardware) on `256x256w4` (`r3`; `r4` does not fit the LDS without `_bps`, and `_bps` excludes `_co`): `a8w8` L 123.7 (`_co`) / 126.0 (`_co_ps`) / 122.7 (`_co_ps_opt`) us cold against 130.3 without, `a8w4` L 145 .. 155 (slower); batched `bmm` `64x64_co` 4.97 us (L), `64x64_r4_la_co` 5.26, `64x128w4_r4_co` 6.0 against FlyDSL 3.8 .. 4.2: the tensor-operation count is not the limit.
* Deeper rings / other tiles for S / M (`_r4`, `64x128`, `64x64`, `S = 14`, unsplit `64x64`): all slower (ring 4: +0 .. 5 us, 14 splits: the reduce reads 2x the partials, unsplit `64x64` / `32x128` tiles take 10 .. 11 us warm).
* `bmm` (`--fast-bmm --v ...`): `64x64_r4` 5.27 .. 5.72 us cold (warm 2.98 .. 3.02, FlyDSL warm 2.9 .. 3.0, cold 3.8 .. 4.4); the warm times equal FlyDSL's, the 1.5 .. 2 us cold gap is not diagnosed (`_opt` does not close it). `L2` `128x128` 8.7 / 6.0.

**`#2` / `#3` S, M: the reduce kernel was the loss (promoted).** `gemm_splitk_reduce_g1250_s<S>` consumed each split's load before issuing the next. The new `gemm_splitk_reduce_g1250_s<S>_w8` gives a lane 8 consecutive elements, issues all `2 S` 16-byte loads before the first add and stores 16 bytes (the sums are taken in the same split order: bit-identical to the 4-element kernel); it is now the reduce kernel of `g1250_gemm_config_epi` where `N % 8 == 0`. Silicon (cold, ours / vendor, us; the fused form of the previous bullets is not used): `a8w8` S `4x4096x7168` `32x128_splitk_r3_la_k2_bps`, `S = 7`: 9.13 -> **7.18** / 7.96 (**1.11x**); `a8w4` S 8.70 -> **6.76** / 7.50 (**1.11x**); `a8w8` M `128x7168x7168` `128x128_splitk_r3_la_k2`, `S = 4`: 14.06 -> 13.73 / 12.03 (0.88x); `a8w4` M `64x128_splitk_r3_la_k2_bps` 13.10 -> **12.81** / 12.69 (1.01x, a tie). Sweeping the M case over `S` 2 / 4 / 8, `64x128` / `128x128` / `64x256w4`, `_k2`, `_bps`: none is faster than those (the split-K kernel alone is 10.5 us: the vendor kernel's whole time is 11.9).

Remaining for `#2` / `#3` / `#5`: the vendor loop's cross-stage fragment pipeline for FP8 operands (the FP8 fragment is twice the FP4 one: the 4-quadrant `pad272` window of `tdm_f4` has no FP8 form here), and a split-K combine cheaper than a second launch.

### 6.10 Silicon Rewrite D: atomic split-K, shuffled scales, one-slot batched K = 512 (MI450, cold = hipGraph replay rotating >= 1.5 GB of operand sets; every row passed its numerical check)

**Atomic split-K (`_splitka`, `G1250GemmEpi::Bf16SplitKAtomic`, opt-in via `allow_atomic = true` / `g1250_gemm_config_atomic` for wide Medium FP8 shapes; deterministic `g1250_gemm_config` keeps `_splitk` + reduce).** Every split of a tile packs its rows to bf16 pairs and ADDS them into the zeroed `C [M, N]` with `global_atomic_pk_add_bf16`
(`store_bf16_atomic_stage`, rows past `M` add zeros to the clamped row `M - 1`), the way the vendor split-K ASM does: no `[S, M, N]` f32 partials (14.7 MB written + read at `128 x 7168 x 7168`, S = 4) and no reduce kernel. `C` is zeroed by
`gemm_zero_g1250_bf16` (4 KiB per CTA, the launch BEFORE the GEMM; a `hipMemsetAsync` node in the captured graph was measured as well and is 0.4 us slower: `g1250_pylaunch.cpp` `g1250_pl_memset`, harness `G1250_ZERO=memset`). Ours / aiter ASM, cold us:
`a8w8` `128 x 7168 x 7168` (`128x128_splitka_r3_la_k2`, S = 4) **10.86 / 11.82 (1.09x)**, was 13.7 with the reduce kernel; `a8w4` (same tile) **10.14 / 12.64 (1.25x)**, was 12.8; the split-K GEMM alone (`G1250_NOZERO=1`) is 9.64 us.
The form is not universally faster, so `dispatch::g1250_gemm_config_epi_ex(..., allow_atomic = true)` uses it only where measured (`G1250_SPLITKA_MIN_N_A8W8 = 6144`, `_A8W4 = 5120`, Medium `m <= 128`): `a8w8` `128 x 4608 x 5120` atomic 12.2 vs reduce 11.0 us (stays), `a8w4`
`128 x 5120 x 2304` S = 3 atomic **7.0** vs 8.2 (0.96x of aiter 6.8), the Small regime `4 x 4096 x 7168` atomic 8.7 / 8.3 vs reduce 7.2 / 6.6 us (stays).
**Numerics.** The sum is in arrival order (not bit-reproducible) and every add rounds the running bf16 sum, so the atomic kernels do NOT meet the single-rounding tolerance of the other kernels (`|err| <= 0.0045 |ref| + 0.004 rms`: 1.5 % of the elements
of `128 x 7168 x 7168`, S = 4, exceed it; max error 0.032 rms). `g1250_fam_gemm.check_bf16_atomic` therefore checks the rigorous rounding bound instead: `S` roundings of the partials and `S - 1` of the running sums, each at most 2^-8 of the value
(bf16 has 8 significant bits), i.e. `|err| <= S 2^-8 sum_s |p_s| (+ 2 %)` with the exact f32 partial products `p_s`, valid for ANY arrival order: 0 NaN, 0 elements out of bound, max error / bound 0.66 .. 0.71 (`a8w8`, `a8w4`); the
strict-tolerance count is printed next to it. `Kern.check_contract` is untouched. (The vendor split-K ASM kernels add bf16 tiles the same way; their output could not be compared here: the harness times them on unshuffled operands, `G1250_VENDOR_ERR`.)

**Shuffled scales (`_ssh`, `MxGemmCfg::sshuf`, promoted for the Large FP8 kernels).** The scale tile of a ring slot is `[rows][4 B]` (TDM first tile dimension of 4 bytes). With the scales in the vendor's shuffled layout
`[rows / 32][K / 128][32][4]` (`shuffle_scale_f4`) one 32-row chunk of a slot is a contiguous 128-byte run: the tile is `rows / 32` contiguous 128-byte rows, the LDS tile is the same `[rows][4 B]` (the fragment reads are unchanged). A wave whose row
slice is below 32 rows loads ONE chunk (`w % chunks`; the waves above the chunk count repeat a chunk: identical bytes to the same LDS place, and every wave keeps the same number of tensor loads per slot for the relaxed waits); one atom per slot (`nsub = 1`:
no `_k2`, no `a4w4`), no cluster / `_co`. Large `256x256w4_r3_la_bps_ps`, cold us without -> with (`_ssh`; a8w4 `_ssh_opt`, the `tdm_f4` pipeline options), aiter ASM in brackets: `a8w8` `4096 x 7168 x 7168` 124.8 -> **106.2** (65.1; 0.52x -> 0.61x),
`M = 1024` 57.6 -> 49.0 (28.1), `2048` 64.7 -> 57.8, `3000` 113.5 -> 99.9, `8192` 241.9 -> 219.3, `4096^3` 37.0 -> 36.6; `a8w4` `4096 x 6144 x 7168` 112.6 -> **87.6** (54.1; 0.48x -> 0.62x; the shipped `256x128_la_k2` took 110.7), `M = 1024` 53.7 -> 39.9,
`2048` 58.0 -> 44.0, `4096^3` 34.6 -> 31.3. The a8w8 form does not gain from `_opt` / `_r4` (106.2 / 107.1 / 113.2). `g1250_gemm_config_epi` returns them for the cluster-tile shapes (`n % 1024 == 0`, `ceil(m / 256) % 4 == 0`) of `mxfp8` AND `a8w4`
(`G1250GemmPlan::scales_shuffled`: the host shuffles the weight scale once offline and the activation scale in the quantizer). Other tiles (`128x256w4`, `256x128w4`) with `_ssh` are 143 / 157 us (`a8w8`): slower.

**Batched K = 512 in one ring slot (`_k4`, `MxGemmKind::MxFp8K512`, promoted for `m <= 64, n = 128`).** `bmm_a8w8_mxfp8_g1250_<tile>_k4`: 512 K per slot (four atoms), so a `K = 512` batch item is ONE slot: one tensor load per operand per wave, no K loop, no ring barrier
(`64x128`: 71 KB of LDS per slot, 2 slots allocated). `L` (`B = 128, M = 64, N = 128, K = 512`): `64x128` 5.3 -> **4.4** cold (warm 2.88 -> 2.55), `32x128_k4` **4.2 .. 4.4** (warm 2.44), `64x64_k4` 4.8, FlyDSL in the same runs 3.7 .. 4.4 (the
vendor column varies by 0.6 us between candidates / allocations), i.e. 0.9x .. 1.04x: the form closes the gap but is not a reproducible win, the 3.7 us goal is NOT met. `L2` (`B = 64, M = 1024, N = 128, K = 512`): the one-slot forms are slower (`64x128_k4` 14.5, `32x128_k4` 22.6),
`128x128` 8.4 stays the best (`256x128_la_k2` 8.9, `256x128w4_la_k2` 8.7, `128x128_la_k2` 10.5; FlyDSL 6.2): not closed. The harness guards the hipBLASLt `torch.bmm` baseline with `try/except`.

**Not done (honest status).** `#2` / `#3` `M` are closed (1.09x / 1.25x) by the atomic split-K; `#2` / `#3` `L` are NOT: 106 vs 65 us (0.61x) and 88 vs 54 us (0.62x). The 4-quadrant `vloop` / `pad272` `tensor_store_from_lds` loop of `tdm_f4` has no FP8 form (the FP8
fragment is twice the FP4 one; 944 VGPRs and the `s_set_vgpr_msb` traffic of the full-fragment window stay) and was not ported; the shuffled scales (one of the three structural differences) took 15 .. 21 % off the gap. `#5` `L` is at parity with FlyDSL within its run-to-run
variation and `L2` is 1.35x slower.

### 6.11 Silicon Rewrite E: the 4-quadrant cluster window (`_q4`), the tensor-store epilogue (`_etdm`) (MI450, cold = hipGraph replay rotating >= 1.5 GB of operand sets; every row passed its check: 0 NaN, 0 out of tolerance)

**What the time of `#2` L was made of.** K scaling of the shipped `256x256w4_r3_la_bps_ps_ssh` (`4096 x 7168 x 7168`, 2 tiles per workgroup; K = 1024 / 2048 / 7168: 24.9 / 38.0 / 106.8 us): 1.70 us per K slot and about 5.6 us per tile of
prologue + epilogue, against the vendor's 1.04 us per slot and 3.6 us per tile (K = 1024 / 7168: 15.5 / 65.3): 90 % of the gap is the main loop. The emitted window showed why: 32 B-fragment, 8 scale and 4 A loads before the first WMMA
(`s_wait_dscnt 5`), a whole LDS round trip exposed at the head of every window (and 944 VGPRs). Two probes on the new kernel isolated the rest (wrong-result timing probes, removed again): no fragment loads in the window
(only WMMAs + barriers + tensor loads) 82.6 us, i.e. the LDS reads are free; no fragment loads and no tensor loads 58 us (the WMMA + epilogue ceiling): what is left of the gap to the vendor's 65 us is the tensor data mover's
feed of the LDS (64 KB per window and workgroup; the vendor loop streams it at 0.52 us per window and workgroup), not the matrix pipe.

**`_q4` (`MxGemmCfg::q4`, name suffix between `_ps` and `_ssh`; `tdm_mx::MxGemmBody::window_q4`).** The schedule of FlyDSL's `_compute_stage_lean`: the `8 x 8` wave tile as four `4 x 4` quadrants `(A0, B0) -> (A0, B1) -> (A1, B1) -> (A1, B0)`;
B1 is loaded behind the first quadrant, A1 behind the second; then this wave's reads of the slot are complete, the tensor load of the NEXT slot is waited for (`s_wait_tensorcnt`, relaxed: `slots - 2` stages stay in flight) and the workgroup meets
at a SPLIT barrier (`s_barrier_signal -1`; the wait follows `tm tn / 16` WMMAs later); behind it the next window's first halves (`A0`, `B0` + their scales, loaded from the next slot) are read and CARRIED in the loop state (two fragment
sets, two windows per loop pass: `Pipeline::pair`, no register copies at the back edge). The body owns the synchronisation (`Pipeline::body_sync`: no end-of-window `wait + barrier`; the prologue loads the first seeds); an even number
of K slots (host contract `K % 256 == 0`, symbol `KT2`). Verified by the existing G5 tile protocol (the split barrier is modelled as arrival / pass) and the bounds prover. Cold us, `4096 x 7168 x 7168` `a8w8`, `r3_la_bps_ps_ssh`
106.8 -> `_q4_ssh` without the `_opt` pipeline 158 (the scheduler is what makes the window: its recipe is required) -> `_q4_ssh_opt` 94.4. The compiler options of the `tdm_f4` loops measured on top of it (`cfe`, `mulshl`, `wmmahold`,
`ralru`, `racompact`, scheduler-recipe variants): all within the 3 us run-to-run noise.

**Cluster + one tensor load per wave + a 4-slot ring.** With the window fixed the loop is bound by the tensor data mover: `_c4x4` (4 x 4 multicast WITHOUT the per-slot cluster barrier: `lock` off, the multicast rendezvous of identical
requests is the only coupling; split-load multicast stays illegal, `GV-1250-MCAST-REQ`), `_co` (one whole-operand tensor load per wave: 4 per slot per workgroup; now allowed with `_bps` / `_ssh` for `_q4`) and `_r4` (3 stages in flight):
94.4 -> `r4` 92.2 -> `c4x4_r4` 92.5 -> `c4x4_r4_co` 83.7; the tensor descriptors of a cooperative load are built only by the wave that issues it (before: every wave built all four, ~100 SALU per window): 83.7 -> **80.2**.
The `early_timeout` bit of the multicast descriptors (D# group 1 word 0 bit 21, set by FlyDSL), the TH / SCOPE cache-policy fields of the loads, a refill of the just-consumed slot at mid window (the FlyDSL order: 3 windows of landing
time instead of 2.5) and the quadrant load spread were each measured and are NOT faster (all within noise): removed again. A non-persistent cluster launch (448 workgroups, 2 rounds) is 78.8 us, the same as the persistent one:
`28 x 8 = 224` of 256 WGPs does not cost anything because the critical path is 2 tiles either way.

**`_etdm` (`MxGemmCfg::etdm`, the very last suffix; `epi_tdm_store_bf16_stage`).** The vendor's `pad272` epilogue for FP8 x FP8 and `G1250GemmEpi::Bf16`: the WMMAs take the operands SWAPPED (`D^T = B A^T`, scales swapped with them), so a lane
holds 8 consecutive output columns of one row: the accumulators are packed (`v_cvt_pk_bf16_f32`) and written with one `ds_store_b128` per block into a staging region at the 272-byte row pitch (`32 tn + 16`: the 16 rows of a block start on
different 16-byte bank groups), per wave in two chunks of 4 block rows, each chunk in its own region over dead ring slots (`LdsPlan::private_over_slots`: two (B slot + A slot) pairs of the 4-slot ring = 4 waves x 2 x 17,408 B), stored with
ONE `tensor_store_from_lds` per chunk (`tile_dim0` 272 = the LDS pitch, `tensor_dim0` 256 = the data bytes: the padding is clipped; no pad bit, `GV-1250-TDM-STORE-PAD`) and drained by `s_wait_tensorcnt 0` before the next tile
reuses the ring. Host contract: `M % BM == 0` (whole tiles; the bounds prover then proves every store). 80.2 -> about 77 (-3 .. -5 us of 2 tiles per workgroup); `a8w4` had no form on silicon (the swapped operands need `v_wmma_scale ... matrix_a_fmt:FP4
matrix_b_fmt:FP8`: a new WMMA kind through the back end): `WmmaKind::ScaleF4F8_16x16x128` and the `a8w4` `_etdm` / `_carry` forms exist since, silicon-validated (section 6.12).

**Results (ours / best vendor, cold us, `a8w8` `N = K = 7168`, `a8w4` `N = 6144, K = 7168`; before = the shipped `r3_la_bps_ps_ssh[_opt]`):**

| case | before | `c4x4_r4_la_co_bps_ps_q4_ssh_opt[_etdm]` | vendor | ratio |
|---|---|---|---|---|
| `#2` `a8w8` L `4096` | 106.9 | **79.9 .. 80.4** (warm 74 .. 78; best run 76.7) | 65.2 | 0.81x (was 0.61x) |
| `#2` `M = 1024` / `2048` / `8192` | 49.1 / 54.6 / 213.4 | 33.8 / 40.8 / 156.5 | 28.2 / 34.6 / 126.8 | 0.83x / 0.85x / 0.81x |
| `#2` `4096^3` | 35.3 | 27.5 | 22.4 | 0.82x |
| `#3` `a8w4` L `4096` | 84.5 | **72.0 .. 72.4** | 54.1 | 0.75x (was 0.64x) |
| `#3` `M = 1024` / `2048` / `8192` | 39.8 / 42.9 / 167.9 | 32.9 / 37.2 / 143.7 | 22.1 / 28.7 / 90.8 | 0.67x / 0.77x / 0.63x |
| `#5` `bmm` L `128x64x128x512` | `64x128_k4` 4.36 | `32x128_k4_etdm` 4.10 (`64x128_k4_etdm` 4.27) | 4.35 / 4.13 | 0.95x .. 1.06x (noise) |
| `#5` `bmm` L2 `64x1024x128x512` | `128x128` 8.31 | `128x128_etdm` 8.08 | 6.17 | 0.76x |

`g1250_gemm_config_epi` now returns the cluster kernel for the cluster-tile shapes of `a8w8` / `a8w4` (`n % 1024 == 0`, `ceil(m / 256) % 4 == 0`, `K % 256 == 0`; `_etdm` for `a8w8` with `m % 256 == 0`) where the cluster grid
(`g1250_q4_cluster_gys`: GYS = the largest multiple of 4 dividing the tile rows with `TX x GYS <= wgps`) needs no more rounds than the plain persistent grid; `M = 3000` (3 rounds of 112 workgroups) and `5120 x 4096 x 4096` (5 rounds of 64:
100 us against 61) keep the plain kernel. The `bmm` forms stay as shipped: `_etdm` changes them by -0.2 us (within the run-to-run variation of the vendor column), `L2` stays 0.76x.

**Not closed (honest status).** `#2` L is 0.81x, `#3` L 0.75x, `#5` L ~1.0x (parity within noise), `#5` L2 0.76x: none of the three goals (`< 64` / `< 53` / `< 3.7` us) is met. The per-slot cost is 0.61 us per workgroup against the vendor's
0.52 (= 64 KB per window at 64 B / clk: the vendor loop is AT the tensor-mover feed rate and ours is 15 % under it), and the fixed cost per tile is about 4.8 us against 3.6. What is left to try: the vendor's carry of the next tile's first stages
across the epilogue (a store-in-flight overlap, `_vnocarry2` of `tdm_f4`: built as `_carry`, section 6.12: 1.3 .. 3.0 us faster, now the default), a new WMMA kind for the FP4 x FP8 swapped form (`a8w4` `_etdm`: built as `ScaleF4F8_16x16x128`, section 6.12, CPU-verified only), and per-cycle stamps of the window (no stamps exist in `tdm_mx`).

### 6.12 Silicon-validated and promoted: `a8w4` `_etdm` (`WmmaKind::ScaleF4F8_16x16x128`) and the cross-tile `_carry` of the persistent q4 kernels

**Silicon** (MI450, hipGraph replay rotating >= 1.5 GB of operand sets, one-cluster smoke launch first; every row: 0 NaN, 0 out of tolerance, `maxerr / rms` 0.015 .. 0.019 as the plain kernels): the swapped FP4 x FP8 atom `ScaleF4F8_16x16x128` and the 4-bit A-operand lane layout that the lane model only assumed (below) are CORRECT on the first run (`a8w4` `_etdm` and `_etdm_carry`, `M = 1024 .. 8192`), no lane-mapping fix was needed.
`_etdm_carry` is faster than `_etdm` on every shape and is now the DEFAULT of `dispatch::g1250_gemm_config_epi` for both FP8 families wherever the q4 cluster kernel applies and `M % 256 == 0` (cold us; vendor = the best vendor kernel on the same operands):

| shape | `a8w8` `N = K = 7168`: `_etdm` -> `_etdm_carry` (vendor) | `a8w4` `N = 6144`, `K = 7168`: plain / `_etdm` -> `_etdm_carry` (vendor) |
|---|---|---|
| `M = 1024` | 33.7 -> **31.7** (28.3) | 33.0 / 31.0 -> **29.7** (22.5) |
| `M = 2048` | 40.3 -> **39.0** (35.0) | 36.4 / 35.7 -> **34.6** (29.4) |
| `M = 4096` (`#2` / `#3` L) | 79.2 -> **76.2** (65.4; 0.83x -> 0.86x) | 71.3 / 70.4 -> **68.4** (56.3; 0.79x -> 0.82x) |
| `M = 8192` | 152.6 -> **150.7** (127.0) | 142.5 / 139.7 -> **135.5** (90.4) |
| `4096^3` | 27.1 -> **25.7** (22.5) | - |

Not closed: `#2` L is 0.86x of the vendor kernel (goal `< 64` us), `#3` L 0.82x (goal `< 53` us). The non-persistent `_etdm` forms (grid `(28, 16)` / `(24, 16)`, `..._r4_la_co_bps_q4_ssh_opt_etdm` / `..._r4_la_bps_q4_ssh_opt_etdm`) are slower (86.7 / 80.1 us); what is left is the per-tile main loop (about 38 us per two tiles against the vendor's 32), not the tile boundary.
The plain `_etdm` forms stay as the `alternatives` of `g1250_mx_gemm_ps_plan` (`dispatch::g1250_q4_cluster_opt_kernels`, the `--bps` sweep of `tools/mi450/g1250_fam_gemm.py`).

CPU gates of the build (kept): the verifier (every `amdc emit` runs it: `GV-TILE-*` incl. `GV-TILE-CARRY`, the bounds prover), Lean 4 (`lean-verify`, `ProtoSafe` + `AsmPathSafe`), llvm-mc, the lane model and the compose tests; `md5-manifest --check` is unchanged (the manifest holds the gfx950 kernels only).

* **`WmmaKind::ScaleF4F8_16x16x128`** (`v_wmma_scale_f32_16x16x128_f8f6f4 .. matrix_a_fmt:MATRIX_FMT_FP4`, `matrix_b_fmt` FP8: A 8 dwords, B 16 dwords, C / D 8): the operand-swapped form of `ScaleF8F4_16x16x128`. `MxGemmCfg::etdm` computes `D^T = B A^T` with the scales swapped with the operands, so for
  `MxFp8Fp4` the window issues the FP4 weights as the atom's A operand and the FP8 activations as its B operand (`MxGemmCfg::issue_kind`). New MOp pair `VWmmaScaleF32_16x16x128F4F8(Z)` (mir, lower, the gfx1250 emitter + hazards (co-execution window (4, 3) like the other FP8 forms) + scheduler model, the gfx950 op tables), `ir_codec.rs`
  regenerated (`tools/gen_ir_codec.py`). Encoding: `gfx1250_encoder` checks the lines `.. v[24:39], v[0:7], v40, v41 matrix_a_fmt:MATRIX_FMT_FP4` (C form, zero-C form, with `matrix_a_reuse`) byte for byte against llvm-mc and pins the bytes `00 00 35 cc 28 53 02 02 00 20 33 cc 08 31 02 04` /
  `.. 02 02` (only d2 bit 13 differs from the FP8 x FP8 atom). Lane model (`tools/mi450/g1250_model_gemm_ps.py`, section 2b): the swapped tile programs of `a8w8` and `a8w4` (`64x128w4`, `128x256w4`, `256x256w4`) reproduce the float64 dequantisation reference with a maximum relative error of 0.00e+00, and the `pad272`
  staging image of `epi_tdm_store_bf16_stage` (the lane `(h, m)` of block `(i, j)` holds `C[16 i + m, 16 j + 8 h .. + 8]`: one 16-byte `ds_store_b128` at `(16 ii + m) 272 + 32 j + 16 h`) equals the bf16 rounding of the reference in every byte. The 4-bit A-operand lane layout of the mixed form is the F4 x F4 atom's
  (`MmaAtom::wmma_scale_f32_16x16x128_f4f4`): proven by the first silicon run (0 NaN, 0 out of tolerance).
* **`a8w4` `_etdm`** (`gemm_a8w4_mxfp_g1250_256x256w4_c4x4_r4_la_co_bps_ps_q4_ssh_opt_etdm`; `FP8 x FP4` only with one atom per slot: no `_k2`, no batch): same epilogue, same host contract (`M % 256 == 0`), 222,208 B of LDS, 0 spills. Silicon: 70.4 us against 71.3 us of the kernel without `_etdm` at `M = 4096` (the plain `_etdm` alternative; the default is `_etdm_carry` below).
* **`_carry`** (`MxGemmCfg::carry`; `..._q4_ssh_opt_etdm_carry`, persistent `256x256w4` + `_q4` + `_etdm` + `_bps`, 4-slot ring; `a8w8` and `a8w4`). Without it tile `t` ends with the epilogue's `wait_tensor(0)` + barrier and only then tile `t + 1` issues its first K slots (and waits for each of three prologue stages in turn):
  about 4.8 us per tile of dead gap. With it: (1) the epilogue's two staging chunks (4 waves x 4 block rows x 16 rows x 272 B = 69,632 B each) lie over the DEAD slots 2 and 3 of the A ring (chunk 0) and of the B ring (chunk 1): the A / B slots are padded to `carry_slot_min` = 34,816 B so that two slots hold one chunk (the
  B slots of the plain kernel are 32,768 / 16,384 B), LDS 295,936 B (<= 320 KiB); (2) right after the K loop's drain + workgroup / cluster barrier, BEFORE the epilogue, every wave issues the NEXT tile's K slots 0 and 1 (one `if has_next` per stage: the last two top-level stage `if`s of the tile body, `persistent_tile_carry_stages(2)`; the
  generation shift `CARRY_GEN`), so the tile's HBM -> LDS fill runs under this tile's LDS gather and `tensor_store_from_lds`; (3) the tile prologue (`Pipeline::lazy_prologue`) issues only the K slots the previous tile did not carry (slot 2; slots 0 and 1 under `if first tile`, the first two top-level stage `if`s) and waits for slot 0 only
  (`stage_complete_keep`: the first window's relaxed wait completes slot 1 behind its own stage). `GV-TILE-CARRY` proves that the carried stages equal the prologue's (same slots, one constant version shift), that nothing of the body touches the LDS before the prologue `if`s and that the later tile retires and publishes the carried loads
  before its first read of them. Emitted: 0 spills, `lds_bytes` 295,936, Lean 4 verified (`a8w8` carry, `a8w4` etdm, `a8w4` carry: `proto` 26 / 13 / 26 scenarios, the same 6 trusted items as the shipped `_etdm` kernel). Measured gain: 1.3 .. 3.0 us (`a8w8`) and 1.0 .. 2.9 us (`a8w4`) cold per launch, of the ~9.6 us per workgroup (2 tiles) that the fill of the next tile's slots 0 and 1 could hide; the cluster multicast rendezvous of the carried loads waits for the
  slowest workgroup of the cluster.

### 6.13 Sprint E3: an XCD-aware cluster-tile remap of the persistent `a8w8` / `a8w4` L kernels - measured, slower, not shipped

Hypothesis: our cold `L` time is the warm loop (`a8w8` 67.7 .. 68.1 us, within 2 us of the vendor's cold 66.4 .. 66.9) plus 7 us of cold fill, so a different cluster-to-tile assignment could cut the L2 / MALL fill. The launch is `(28, 8)` workgroups = 14 `4 x 4` clusters (`7 x 2`) of the persistent
`256x256w4_c4x4_r4_la_co_bps_ps_q4_ssh_opt_etdm_carry` kernel (`a8w4`: `(24, 8)`, 12 clusters). With the clusters handed to the 8 XCDs round-robin, a remap `r = x floor(NC / 8) + min(x, NC % 8) + L / 8` (`L` the cluster id, `x = L % 8`, `NC` the clusters) puts the two clusters of one XCD on neighbouring
tile blocks that share ONE operand panel: `_rast1` = the two cluster rows of a cluster column (the same B panel), `_rast2` = two neighbouring cluster columns (the same A panel); a bijection of the cluster grid, a host contract `GYS = 8`, the cluster ids clamped into the grid for the verifier. Silicon, paired runs, cold us
(0 NaN, 0 out of tolerance, vendor in the same run):

| kernel | `a8w8` L (vendor 66.4 .. 66.9) | `a8w4` L (vendor 56.5 .. 56.8) |
|---|---|---|
| shipped (hardware cluster order) | **75.0 / 74.9** | **68.3 / 68.0** |
| `_rast1` | 76.8 / 76.9 | 68.8 / 68.4 |
| `_rast2` | 77.9 / 77.5 | 68.6 / 68.9 |

Both remaps are 0.5 .. 2.9 us slower: the shared-panel pairing does not help the cold fill (the cluster-to-XCD hand-out is assumed round-robin as on the earlier parts; the clusters already multicast their panels), so the hardware order stays and the experiment (`MxGemmCfg::rast`, the `_rast<N>`
spelling) was removed again. The wide-reuse (`rwide`) and half-row-request (`hreq`) options of the BF16 `tdm_f4` probes have no counterpart in `tdm_mx` (the FP8 / FP4 loops issue 256-byte row runs and one WMMA per fragment pair), so they were not tried on `#2` / `#3`. `#2` / `#3` L stay 0.89x / 0.83x.

### 6.14 Sprint E4: 4-slot static ring unroll (`_u4`), precomputed `slot_bases`, and `MATRIX_SCALE_ROW1` paired scale loads - shipped default

Root-cause disassembly comparison against vendor `f8gemm_bf16_mxfp8fp4_BpreShuffle_256x256_4x4_ps.co` revealed two codegen bottlenecks in `tdm_mx`:
1. Ring slot bases `>= 65,536 B` (`139,264` .. `286,720 B`) overflowed `VDS` `offset:u16` and were re-materialized inside every quadrant of the dynamic-slot K-loop as `v_add_nc_u32`, forcing `mode2` to emit `s_wait_alu 0xf9f` (`va_vdst == 0`) XDL pipeline drains. Unrolling the 4-slot ring (`Pipeline::unroll_r`, `_u4` for `K % 512 == 0`) and materializing `slot_bases[0..4]` once before the loop keeps all in-loop DS offsets `<= 16,224 B`.
2. `_ssh` `[rows / 32][K / 128][32][4]` tiles previously loaded only `mlane = lane & 15` and issued 16 `ds_load_b32` per K-slot; `MxGemmCfg::scale_row1` loads all 32 lanes (`ROW0` + `ROW1` via `matrix_{a,b}_scale:MATRIX_SCALE_ROW1`), cutting `ds_load_b32` count in half (`72 -> 36`).

Silicon (`0` NaN, `0` out-of-tolerance, Lean 4 verified):
* **`#2` `gemm_a8w8_mxfp8` L (`4096 x 7168 x 7168`, `_etdm_carry_u4`)**: `75.0 ->` **`65.00 / 69.15` us** warm/cold (**`6,086 TFLOPS` cold**, **`0.97x`** of vendor `64.19 / 67.00` us).
* **`#3` `gemm_a8w4_mxfp` L (`4096 x 6144 x 7168`, `_etdm_carry_u4_a14`)**: `68.3 ->` **`50.83 / 61.04` us** warm/cold (**`5,911 TFLOPS` cold**, **`0.92x`** cold, warm loop `48.79` vs vendor `47.44` us).

Promoted in `dispatch::g1250_gemm_config_epi_ex` whenever `g1250_q4_cluster_gys` applies, `m % 256 == 0`, and `k % 512 == 0` (when activation scales are produced in natural layout in a graph, `g1250_gemm_config_epi_opts` selects the natural-scale persistent `256x256w4_r3_la_bps_ps` kernel instead).
