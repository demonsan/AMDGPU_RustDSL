# gfx1250 row / token stage library and its G5 kernel families

The composable wave32 row stages of `amdgpu-stage` (`g1250_rows.rs`), their instantiation into the gfx1250 row kernels of `amdgpu-kernels`
(`rows/g1250.rs`, `rope/g1250.rs`), and the target-parametric fusion / dispatch of `amdgpu-graph`. Host-side only: everything below is checked by
the compiler's verifiers, the in-process encoder against `llvm-mc`, and the Lean 4 export, and every kernel of the three families has now run on MI450 (`gfx1250`): numerical checks and the S / M / L
measurements against the vendor kernels are in section 5.

## 1. Stage library (`amdgpu_stage::g1250_rows`)

A stage builder returns a [`StageInst`](../crates/amdgpu-stage/src/stage.rs) (units, boundary contract, hand-over) plus the values it produces.
Stages compose two ways (`docs/fusion-stage-library-design.md` §7):

* **sequentially** with `StageInst::emit`: a `Node::Stage` region per stage, its `StageContract` (`live_in` / `live_out` `StageVal`, `scalars_in` /
  `scalars_out` `StageScalar`, roles) checked by GV-STAGE: loads, residual add, the row reduction;
* **interleaved** with `stage::compose` + `Weaver::order(step_order(..))`: the elementwise / quantize / store stages have one unit per wave step and are
  woven `scale_i -> quant_i -> store_i` (a step's registers die before the next step's are born); `Weaver::hoist_consts` emits the units' constants ahead
  of the weave (the expression layer interns constants per function, so a unit built first defines values later-built units share), and the back end
  (`bweave`) may reorder further within the dependences. All code a woven stage needs is inside one of its units (a `setup` unit first), never emitted
  at construction time between the units.

Fragment model (wave32): a lane holds one 16-byte chunk (8 bf16 = 4 packed dwords, `elem_bits` 128; or 8 f32) per step; the 4 lanes of a quad hold the
32 elements of one MX block; a step covers 256 elements = 8 blocks. Geometry (`RowGeom`): `row(n, w)` (w waves per row, `8 / w` rows per 256-thread CTA;
a lane holds chunk `32 (wave + w i) + lane` of step `i`), `tile(n, p)` (SwiGLU: a wave handles `p` steps of one row's columns over a 2-D grid) and
`head(n)` (one wave per head row of `n` elements, `n % 32 == 0`). Chunks past the row end are masked: loads return zero (buffer out of range) or a
clamped chunk (global), their contribution to a reduction is selected to zero, their stores get an offset past every descriptor (`OOB`); rows past `M`
read zeros and their stores are dropped by the descriptors (`num_records = M x row bytes`). DSL branches are wave-level, so per-lane validity is always
predicated through descriptors / offsets, never through `if_`.

| key | prim | builder | what |
|---|---|---|---|
| `move.row_load_g1250` | M | `row_load_bf16_stage` | coalesced `b128` loads of one bf16 row operand (`RowSrc::Buffer` or 64-bit `RowSrc::Global`), `CachePolicy::NONE` (Small / Medium) or `NT` (`th:TH_LOAD_NT`, Large) |
| `map.residual_add` | E | `residual_add_stage` | `r = bf16(x + res)`, handed to the norm and optionally stored (`res_out`) |
| `reduce.row_sumsq_w` | R | `rms_sumsq_stage` | `inv_rms = rsqrt(mean(x^2) + eps)`: lane squares (FMA chain), DPP wave all-reduce (`wave_allreduce_w`), for `w in {2 .. 32}` the waves exchange partial sums through the declared 1 KB LDS tile `RS` (checked by `gpu_protocol`): every wave stores its sum to ONE dword, then reads the `w` dwords with ONE `ds_load_b32` per lane (lane `l` takes wave `l mod w` of its row; `w = 5` / `7` of the lane-block form pad to the next power of two with zeros) and finishes with the DPP / permlane all-reduce over `w` lanes |
| `map.rms_scale` | E | `rms_scale_stage` | `y = x * inv_rms * gamma` per step (f32) |
| `map.swiglu_limit` | E | `swiglu_limit_stage` | `silu(min(gate, L)) * clamp(up, -L, L)`; without a limit `silu(gate) * up` |
| `move.row_store_bf16` | M | `row_store_bf16_stage` | f32 -> bf16 and store |
| `quant.mx_block32` | Q | `mx_quant_stage` | per quad block: amax, E8M0 scale in `MxRoundMode` (FP8 `RoundUp`, FP4 `Even`), `v_cvt_scalef32_pk8_{fp8,fp4}_{f32,bf16}` (the bf16 form is the fast path of the pure quantizers) |
| `move.mx_store` | M | `mx_store_stage` | quantized data + one E8M0 byte per quad in `ScaleLayout::Natural` (`[M, K/32]`) or `AiterPreshuffle` (`ms/32` groups of `K/256` blocks of 256 bytes); rows past `M` write nothing |
| `map.rope` | E | `rope_stage` | NeoX / GPT-J rotation of the rotary part (`D_rope = 64`, last); the NeoX partner is lane `l ^ 4` (DPP `row_xmask`) |
| `move.paged_kv_store` | M | `paged_kv_store_stage` | head row to the paged cache: bf16, static FP8, or MXFP4 + E8M0 scales |

`qknorm_rope_stage` returns `rms_scale_stage` + `rope_stage` as two instances for `compose`; `dual_rmsnorm` is ONE `rms_sumsq_pair_stage` (both slices' partial sums leave through their two declared
tiles `RS0` / `RS1` and are read back after a single barrier: one LDS exchange instead of two serialized ones) + two woven tails in one kernel (`rows/g1250.rs` `build_dual`). The cross-wave exchange of `rms_sumsq_stage` / `rms_sumsq_pair_stage` is ONE `ds_load_b32` per lane plus a DPP all-reduce over `w` lanes (it was `w` loads, `w` address computations and `w - 1` adds per wave, after an earlier version that also waited after every read): `M = 4`, `N = 5120`, `_w8`: 1.88 -> 1.76 -> **1.67 us**; the dual `q1280 + kv512` `_w8`: 1.77 -> 1.44 us. `RowGeom::row` also takes `w = 16` / `32` (512 / 1024-thread CTAs, one row each: measured SLOWER than `_w8`, below) and `RowGeom::lane_block(n)` (`n` a multiple of 1024, `_lb` kernels: a lane owns one whole 32-element MX block, the amax is in-lane, one E8M0 byte per lane, the block leaves as 32 contiguous bytes in `b128` stores; `n / 1024` waves per row).

`RowCtx::row_group` / `head_group` give the context of the `idx`-th row / head slot of a CTA that runs several slots back to back (`_r<R>` kernels below).

## 2. Kernel families

All kernels: 256 threads (8 wave32); the `_one` forms: `32 w` threads, one row per CTA. Names, ABI (kernarg byte offsets) and regimes are documented at the top of `rows/g1250.rs` / `rope/g1250.rs`.

* **#18 norm + MX quantization**: `quant_mxfp{8,4}_g1250_[preshuf_]k<K>[_nt]`, `[add_]rmsnorm_bf16_g1250_n<N>[_w<W>|_nt]`,
  `[add_]rmsnorm_quant_mxfp{8,4}_g1250_[preshuf_]n<N>[_w<W>|_nt]` (plus `_r<R>` after `_w4` / `_w8`: `R` row slots per CTA; and the trailing `_pk` (packed-f32 math, instruction-offset addresses, dispatched for `5120 <= n <= 7168`) / `_one` (one row per `32 w`-thread CTA, `w` in 2 ..= 8) flags: `..._n7168_w4_r2_pk_one`; Silicon Rewrite C), `dual_rmsnorm_quant_mxfp{8,4}[_kbf16]_g1250_[preshuf_]q<Q>_kv<KV>[_w<W>|_nt]` (`_kbf16`: the
  contract of aiter's `fused_dual_rmsnorm_mxfp8_quant`: the first slice is normalised + MXFP8-quantized (E8M0 scales), the second is normalised and stays bf16; 7 pointers `x0 x1 g0 g1 q0 s0 k1` + `m` + `eps` = 16 dwords); widths
  `N, K` multiples of 256 (256 ..= 32768). The pre-shuffled variants take one more kernarg `ms` after `M`: the rows of the scale tensor (a multiple of 32,
  `>= M`; the descriptor covers `ms x K/32` bytes and the kernel still writes only rows `< M`).
* **#19 clamped SwiGLU + MX quantization**: `swiglu_limit_bf16_g1250_d<D>[_s|_nt|_t{1,2,4}]`, `swiglu_limit_quant_mxfp{8,4}_g1250_[preshuf_]d<D>[_s|_nt|_t{1,2,4}]` over
  `x [M, 2 D]` (gate | up) with the runtime `limit` kernarg (`+inf` = no clamp); 2-D grid (`M <= 65535`).
* **#20 QK-norm + RoPE + cache**: `qknorm_rope_kvcache_g1250_{neox,gptj}_{bf16,fp8,mxfp4}_h<H>_dn<DN>_dr64[_r<R>]` (`_r<R>`, `R` in 2, 4, 8: every wave runs `R` head rows of its token back to back, the CTA covers `8 R` heads, the position / slot are loaded once per wave with scalar `s_load`s; paged K / latent / SWA cache; V is not written:
  the MLA latent cache is K only) and the contiguous `qknorm_rope_g1250_{neox,gptj}_bf16_h<H>_dn<DN>_dr64`; `DN` in 0, 64, 128, 512. The norm covers the whole
  head row `[D_nope | D_rope]`. The cache is addressed per token: `ptr_mad(cache, slot, H x row bytes)` (64-bit scalar base, pools past 4 GiB) bound as the
  wave's buffer descriptor over the token's `H` rows (`num_records = 0` for a negative / out-of-range slot or a head past `H`: padding tokens write nothing).

Every kernel of this family sets `kd preload_max = 30`: a kernarg segment past the 16 preloaded dwords (the dual kernel: 8 pointers + `M` + `eps` = 18 dwords, the FP8 cache form 17) turned `M` / `eps` into a dependent
`s_load` whose latency gated every input load; preloading the whole segment took the dual kernel from 2.75 to 2.08 us at `M = 4` (`q1280 + kv512`, cold).

Dispatch (`amdgpu_graph::dispatch`, measured on MI450 in section 5). A lone wave32 streaming a 5120-column row is latency bound (about 5 us whatever `M` is below ~1000 rows), so the row-reduction kernels
(`rmsnorm*`, `rmsnorm_quant*`, `dual_rmsnorm_quant*`) spread every row over more waves until the grid fills the machine, `g1250_row_waves(m, n)`: wide rows (`n >= 4096`) **8** waves (`_w8`) up to
`M = 128`, **4** (`_w4`) up to `M = 1024`, **2** (`_w2`) past it; narrow rows (`512 <= n < 4096`, the dual `q1280 + kv512`) **8** waves up to `M = 128` (`n >= 1024`: one step per wave), 2 waves up to `M = 512`, then one wave per row (`_nt`, the streaming form, when `M` is a
multiple of 8 and `M > 512`, else the base kernel). SwiGLU: the one-step-per-wave tile `_s` at **every** `M` (the 8-steps-per-wave base kernel and its `_nt` form were 1.5 - 2.6x slower on every shape; `_t2` /
`_t4` / `_nt_t1` / `_nt_t2` are kept as sweep forms). `g1250_row_regime` (Small `M <= 16`, Medium `M <= 512`, Large) still names the regimes of the quantizer-only kernels and the docs. The fused QK-norm + RoPE + cache kernel takes the token count
into account (`g1250_qknorm_rope_cache_kernel_t`): `R = 8` head slots per wave from 131072 head rows (`T x H`), 4 from 32768, 2 from 16384, else 1 (section 5.4); `g1250_dual_rmsnorm_quant_kbf16_kernel` names the `_kbf16` form with the same width rule as the
dual quantizing kernel.

## 3. Graph layer

`fusion::plan_for_target(&ModelGraph, "gfx950" | "gfx1250")`: `gfx950` is exactly `plan`. `gfx1250` (`fusion/rules_1250.rs`) fuses `Add + RmsNorm + QuantMx`,
`RmsNorm + QuantMx`, `Add + RmsNorm`, `ActMul(silu[, limit]) + QuantMx`, `DualRmsNorm + QuantMx + QuantMx`, `QkNorm + Rope + KvCacheWrite(latent)` and
`QkNorm + Rope`, picking the regime kernel with `dispatch::g1250_*`; `QuantMx` attributes `to` (`mxfp8` | `mxfp4`) and `layout` (`natural` | `preshuffle`),
`ActMul` attribute `limit`. `compose::g1250_rmsnorm_quant` / `g1250_dual_rmsnorm_quant` / `g1250_swiglu_quant` / `g1250_qknorm_rope_cache` return the
`Composition` (waves per row as `splits`, the CTA tile).

## 4. Checks (`crates/amdgpu-kernels/tests/g1250_rows_compose.rs`)

Every canonical kernel (260: the DSv4 / DSv3 widths in the three regimes) compiles for `gfx1250`, passes `gpu_verify::verify_ir` (GV-STAGE hand-overs,
tile protocol, descriptor / global bounds) and the G5 rules, assembles in-process to a code object, and its instruction lines encode like `llvm-mc`;
representative kernels' `.text` equals clang's; 12 representative kernels pass Lean 4 (`export_kernel_lean` + `check_lean_with_env`); every name of
`plan_for_target` over the canonical graphs and of the `g1250_*` dispatch rules over a shape grid resolves and compiles.

## 5. Hardware results (MI450, `gfx1250`)

Harness: `tools/mi450/g1250_run.py` (`g1250_bench.py`, `g1250_fam_rows.py`, the launcher library `g1250_pylaunch.cpp`). Every kernel is compiled by `amdc emit <name> --target gfx1250 --backend own` (code object +
kernel info), launched with the launch ABI of its info file (grid from the kernel's own contract, one launch plus a polled watchdog before any loop), and compared with a torch reference:

* **#18**: `y = x * rsqrt(mean(x^2) + eps) * gamma` (optionally of the bf16 sum `x + res`, whose stored sum must be bit-exact) in f32, then the MX reference: per 32-block the E8M0 exponent of the rounding mode
  (FP8 `RoundUp` = `ceil(log2(amax / 448))`, FP4 `Even`), the dequantized bytes compared with `y` (FP8: `|err| <= 0.0635 |y| + scale 2^-8`, FP4: `|err| <= 1.001 scale`, and every NaN is an error); scale bytes
  must equal the reference exponent (a block whose amax sits within `3e-5` of an exponent boundary may round either way); the pre-shuffled scale layout is un-shuffled with the aiter formula and rows
  `>= M` must stay untouched;
* **#19**: `silu(min(gate, 10)) * clamp(up, -10, 10)` (inputs `N(0, 4^2)`, so the clamp acts) through the same MX check;
* **#20**: the RMSNorm of the whole head row, the NeoX rotation of the last 64 elements by `cos_sin[pos[t]]`, compared with the cache rows of the written slots (bf16: `|err| <= 0.01 |y| + 0.01`; FP8: the dequantized
  byte `x k_scale`, `|err| <= 0.0635 |y| + k_scale 2^-8`); a padding token (`slot = -1`) and every unwritten slot must stay untouched.

**Result: every kernel of #18 (62 measured forms: mxfp8 / mxfp4, natural / pre-shuffled scales, with / without residual add, `_w8` `_w2` `_nt` and base, plus the dual kernel), #19 (28 forms) and #20
(`neox` `fp8` / `bf16`, `h64` / `h128`, `dn128` and `dn64`, `T = 2 / 128 / 4096`) passed on the first hardware run: 0 NaN, 0 out-of-tolerance elements, 0 scale mismatches.**

Timing: median of 7 samples of back-to-back launches replayed from ONE captured hipGraph on BOTH sides (the torch side by `torch.cuda.CUDAGraph`, ours by `g1250_pylaunch.cpp` `g1250_pl_seq_graph`: `hipStreamBeginCapture` over the rotating launches, `hipGraphLaunch`; before Sprint 3A ours was a host `hipModuleLaunchKernel` loop, still printed as `[loop warm/cold]` next to every number and selectable with `G1250_TIMING=loop`: the two protocols agree within 0.05 us on every row measured, so the host loop was NOT a handicap), **warm** = the same buffers every launch, **cold** = launches rotate through enough buffer sets (>= 1.5 GB of
tensors) to leave the caches. Vendor baselines: the best of the vendor library's fused Triton / HIP kernels (`fused_rms_mxfp8_quant`, `fused_rms_mxfp4_quant` with `res1=` / `shuffle=`,
`fused_dual_rmsnorm_mxfp8_quant`; its MXFP8 quantizer has no residual form (the add is a separate torch op) and no pre-shuffled scale layout), `silu_and_mul(limit)` + the MX quantizer for SwiGLU, and, for #20,
a PyTorch + vendor-RMSNorm composite (the vendor's fused QK-norm + RoPE + cache op rejects a 192-wide partial-rotary head row; at `D = 128` it runs and is listed). "vendor / ours" > 1 = ours is faster.

### #18 norm + MX quantization (`N = 5120` S / M, `N = 7168` L)

| case | kernel | shape | ours warm / cold (us) | GB/s (cold) | vendor warm / cold (us) | vendor / ours (cold) |
|---|---|---|---|---|---|---|
| S | `rmsnorm_quant_mxfp8_n5120_w8` | M=4 N=5120 | 1.93 / 1.92 | 32 | 1.65 / 1.63 | 0.85x |
| S | `add_rmsnorm_quant_mxfp8_n5120_w8` | M=4 N=5120 | 2.15 / 2.13 | 68 | 8.21 / 8.09 | 3.80x |
| S | `rmsnorm_quant_mxfp8_preshuf_n5120_w8` | M=4 N=5120 | 2.13 / 2.12 | 29 | - | - |
| S | `add_rmsnorm_quant_mxfp8_preshuf_n5120_w8` | M=4 N=5120 | 2.30 / 2.33 | 62 | - | - |
| S | `rmsnorm_quant_mxfp4_n5120_w8` | M=4 N=5120 | 2.06 / 2.05 | 25 | 2.44 / 2.36 | 1.15x |
| S | `add_rmsnorm_quant_mxfp4_n5120_w8` | M=4 N=5120 | 2.24 / 2.23 | 60 | 2.63 / 2.61 | 1.17x |
| S | `rmsnorm_quant_mxfp4_preshuf_n5120_w8` | M=4 N=5120 | 2.11 / 2.12 | 24 | 2.44 / 2.37 | 1.12x |
| S | `add_rmsnorm_quant_mxfp4_preshuf_n5120_w8` | M=4 N=5120 | 2.27 / 2.31 | 58 | 2.73 / 2.75 | 1.19x |
| S | `rmsnorm_quant_mxfp8_n5120` | M=4 N=5120 | 5.07 / 5.05 | 12 | 1.66 / 1.62 | 0.32x |
| S | `add_rmsnorm_quant_mxfp8_n5120` | M=4 N=5120 | 6.02 / 5.99 | 24 | 8.08 / 8.00 | 1.34x |
| S | `rmsnorm_quant_mxfp8_preshuf_n5120` | M=4 N=5120 | 5.89 / 5.96 | 10 | - | - |
| S | `add_rmsnorm_quant_mxfp8_preshuf_n5120` | M=4 N=5120 | 6.90 / 6.89 | 21 | - | - |
| S | `rmsnorm_quant_mxfp4_n5120` | M=4 N=5120 | 4.93 / 4.91 | 11 | 2.40 / 2.35 | 0.48x |
| S | `add_rmsnorm_quant_mxfp4_n5120` | M=4 N=5120 | 5.95 / 5.90 | 23 | 2.74 / 2.56 | 0.43x |
| S | `rmsnorm_quant_mxfp4_preshuf_n5120` | M=4 N=5120 | 5.82 / 5.79 | 9 | 2.55 / 2.43 | 0.42x |
| S | `add_rmsnorm_quant_mxfp4_preshuf_n5120` | M=4 N=5120 | 6.80 / 6.75 | 20 | 2.60 / 2.62 | 0.39x |
| S | `dual_rmsnorm_quant_mxfp8_q1280_kv512_w2` | M=4 q=1280 kv=512 | 2.72 / 2.67 | 8 | 1.61 / 1.47 | 0.55x |
| S | `dual_rmsnorm_quant_mxfp8_q1280_kv512` | M=4 q=1280 kv=512 | 2.99 / 3.07 | 7 | 1.59 / 1.46 | 0.48x |
| M | `rmsnorm_quant_mxfp8_n5120_w8` | M=128 N=5120 | 2.89 / 2.26 | 879 | 1.95 / 1.95 | 0.86x |
| M | `add_rmsnorm_quant_mxfp8_n5120_w8` | M=128 N=5120 | 2.40 / 2.69 | 1714 | 9.83 / 10.71 | 3.98x |
| M | `rmsnorm_quant_mxfp8_preshuf_n5120_w8` | M=128 N=5120 | 2.45 / 2.46 | 808 | - | - |
| M | `add_rmsnorm_quant_mxfp8_preshuf_n5120_w8` | M=128 N=5120 | 2.65 / 3.39 | 1360 | - | - |
| M | `rmsnorm_quant_mxfp4_n5120_w8` | M=128 N=5120 | 2.07 / 2.28 | 727 | 6.70 / 6.61 | 2.90x |
| M | `add_rmsnorm_quant_mxfp4_n5120_w8` | M=128 N=5120 | 2.26 / 2.86 | 1499 | 7.78 / 7.92 | 2.77x |
| M | `rmsnorm_quant_mxfp4_preshuf_n5120_w8` | M=128 N=5120 | 2.36 / 2.44 | 681 | 7.40 / 8.30 | 3.40x |
| M | `add_rmsnorm_quant_mxfp4_preshuf_n5120_w8` | M=128 N=5120 | 2.56 / 3.59 | 1192 | 9.35 / 8.66 | 2.41x |
| M | `rmsnorm_quant_mxfp8_n5120` | M=128 N=5120 | 5.48 / 5.48 | 362 | 1.95 / 1.99 | 0.36x |
| M | `add_rmsnorm_quant_mxfp8_n5120` | M=128 N=5120 | 6.53 / 6.73 | 684 | 10.00 / 10.21 | 1.52x |
| M | `rmsnorm_quant_mxfp8_preshuf_n5120` | M=128 N=5120 | 6.54 / 6.47 | 307 | - | - |
| M | `add_rmsnorm_quant_mxfp8_preshuf_n5120` | M=128 N=5120 | 7.72 / 7.74 | 595 | - | - |
| M | `rmsnorm_quant_mxfp4_n5120` | M=128 N=5120 | 5.18 / 5.65 | 294 | 6.63 / 6.59 | 1.17x |
| M | `add_rmsnorm_quant_mxfp4_n5120` | M=128 N=5120 | 6.30 / 6.90 | 620 | 7.68 / 7.97 | 1.16x |
| M | `rmsnorm_quant_mxfp4_preshuf_n5120` | M=128 N=5120 | 6.35 / 6.34 | 262 | 7.47 / 7.37 | 1.16x |
| M | `add_rmsnorm_quant_mxfp4_preshuf_n5120` | M=128 N=5120 | 8.25 / 8.50 | 504 | 8.46 / 8.64 | 1.02x |
| M | `dual_rmsnorm_quant_mxfp8_q1280_kv512_w2` | M=128 q=1280 kv=512 | 3.26 / 3.01 | 231 | 1.70 / 1.66 | 0.55x |
| M | `dual_rmsnorm_quant_mxfp8_q1280_kv512` | M=128 q=1280 kv=512 | 3.30 / 3.30 | 211 | 1.71 / 1.66 | 0.50x |
| L | `rmsnorm_quant_mxfp8_n7168_w2` | M=4096 N=7168 | 14.51 / 15.65 | 5688 | 9.65 / 12.28 | 0.78x |
| L | `add_rmsnorm_quant_mxfp8_n7168_w2` | M=4096 N=7168 | 18.47 / 22.27 | 9270 | 87.04 / 87.03 | 3.91x |
| L | `rmsnorm_quant_mxfp8_preshuf_n7168_w2` | M=4096 N=7168 | 18.03 / 19.81 | 4492 | - | - |
| L | `add_rmsnorm_quant_mxfp8_preshuf_n7168_w2` | M=4096 N=7168 | 23.20 / 26.85 | 7689 | - | - |
| L | `rmsnorm_quant_mxfp4_n7168_w2` | M=4096 N=7168 | 14.05 / 15.76 | 4714 | 18.76 / 20.30 | 1.29x |
| L | `add_rmsnorm_quant_mxfp4_n7168_w2` | M=4096 N=7168 | 19.11 / 22.37 | 8571 | 22.09 / 23.59 | 1.05x |
| L | `rmsnorm_quant_mxfp4_preshuf_n7168_w2` | M=4096 N=7168 | 17.25 / 19.64 | 3784 | 20.08 / 21.24 | 1.08x |
| L | `add_rmsnorm_quant_mxfp4_preshuf_n7168_w2` | M=4096 N=7168 | 22.07 / 26.86 | 7138 | 23.99 / 24.95 | 0.93x |
| L | `rmsnorm_quant_mxfp8_n7168_nt` | M=4096 N=7168 | 16.34 / 17.37 | 5123 | 9.37 / 12.20 | 0.70x |
| L | `add_rmsnorm_quant_mxfp8_n7168_nt` | M=4096 N=7168 | 23.40 / 25.55 | 8080 | 87.07 / 87.55 | 3.43x |
| L | `rmsnorm_quant_mxfp8_preshuf_n7168_nt` | M=4096 N=7168 | 19.09 / 20.46 | 4350 | - | - |
| L | `add_rmsnorm_quant_mxfp8_preshuf_n7168_nt` | M=4096 N=7168 | 27.13 / 28.10 | 7345 | - | - |
| L | `rmsnorm_quant_mxfp4_n7168_nt` | M=4096 N=7168 | 15.42 / 16.73 | 4442 | 19.07 / 20.29 | 1.21x |
| L | `add_rmsnorm_quant_mxfp4_n7168_nt` | M=4096 N=7168 | 24.62 / 25.41 | 7547 | 22.25 / 23.66 | 0.93x |
| L | `rmsnorm_quant_mxfp4_preshuf_n7168_nt` | M=4096 N=7168 | 18.16 / 19.91 | 3732 | 20.03 / 21.47 | 1.08x |
| L | `add_rmsnorm_quant_mxfp4_preshuf_n7168_nt` | M=4096 N=7168 | 26.75 / 27.69 | 6925 | 21.46 / 24.61 | 0.89x |
| L | `rmsnorm_quant_mxfp8_n7168` | M=4096 N=7168 | 15.82 / 17.49 | 5089 | 9.66 / 12.35 | 0.71x |
| L | `add_rmsnorm_quant_mxfp8_n7168` | M=4096 N=7168 | 21.02 / 25.80 | 8001 | 86.93 / 87.33 | 3.38x |
| L | `rmsnorm_quant_mxfp8_preshuf_n7168` | M=4096 N=7168 | 18.77 / 20.62 | 4315 | - | - |
| L | `add_rmsnorm_quant_mxfp8_preshuf_n7168` | M=4096 N=7168 | 23.58 / 29.02 | 7114 | - | - |
| L | `rmsnorm_quant_mxfp4_n7168` | M=4096 N=7168 | 15.08 / 17.58 | 4227 | 19.05 / 20.34 | 1.16x |
| L | `add_rmsnorm_quant_mxfp4_n7168` | M=4096 N=7168 | 21.62 / 26.10 | 7346 | 22.00 / 23.63 | 0.91x |
| L | `rmsnorm_quant_mxfp4_preshuf_n7168` | M=4096 N=7168 | 17.61 / 20.04 | 3708 | 18.59 / 21.52 | 1.07x |
| L | `add_rmsnorm_quant_mxfp4_preshuf_n7168` | M=4096 N=7168 | 24.06 / 29.16 | 6575 | 23.89 / 24.95 | 0.86x |
| L | `dual_rmsnorm_quant_mxfp8_q1280_kv512_nt` | M=4096 q=1280 kv=512 | 5.23 / 5.67 | 3925 | 4.55 / 5.44 | 0.96x |
| L | `dual_rmsnorm_quant_mxfp8_q1280_kv512` | M=4096 q=1280 kv=512 | 6.30 / 6.76 | 3289 | 4.59 / 5.51 | 0.82x |

Before / after of the dispatch (`N = 5120`, cold, `rmsnorm_quant_mxfp8`): `M = 4` base 5.05 us -> `_w8` 1.92 us; `M = 128` base 5.48 -> `_w8` 2.26 (the vendor kernel: 1.95); `M = 4096, N = 7168` base 17.5 -> `_w2`
15.7 us. The width sweep (cold, `rmsnorm_quant_mxfp8`, `N = 5120`; us, `w8 / w4 / w2 / base`): `M = 1`: 1.9 / 2.0 / 3.0 / 5.2, `M = 128`: 2.2 / 2.3 / 3.3 / 5.5, `M = 256`: 2.8 / 2.7 / 3.6 / 5.5, `M = 512`:
4.1 / 3.2 / 3.9 / 6.0, `M = 1024`: 5.6 / 4.2 / 4.2 / 6.2, `M = 2048`: 9.4 / 6.6 / 6.6 / 6.7, `M = 4096`: 16.8 / 11.8 / 11.6 / 11.7 (`_nt` 11.9) - the switch points of `g1250_row_waves`. mxfp4 is the same
within 10 %. Dual `q1280 + kv512` (us, `w8 / w4 / w2 / base / nt`): `M = 4`: 2.90 / 2.92 / 2.84 / 2.95, `M = 512`: 3.74 / 3.66 / 3.15 / 3.41 / 3.41, `M = 2048`: 8.8 / 6.6 / 5.3 / 4.2 / 4.0, `M = 4096`: 15.4 / 10.5 /
7.1 / 5.7 / 5.7.

Where we still trail the vendor (not closed in this change): the plain **mxfp8** norm quantizer (0.78 - 0.86x of the vendor's one-program-per-row Triton kernel at every `M`; ours is 7 us/step-chain limited
at `M <= 256` and reaches 5.1 TB/s against its 7.2 TB/s at `M = 4096`), the **dual** kernel at `M <= 512` (2.9 - 3.3 us against 1.5 - 1.7: two serialized row reductions with two LDS exchanges; a single exchange of
both partial sums is the next step) and the residual-add **mxfp4** forms at `M = 4096` (0.86 - 0.93x). Against the vendor's unfused add + norm + quantize, the residual forms are 2.4 - 4x faster; the mxfp4
natural / pre-shuffled quantizers are 1.0 - 3.4x faster.

### #19 clamped SwiGLU + MX quantization (`D = 2304` S / M, `D = 18432` L, `limit = 10`)

| case | kernel | shape | ours warm / cold (us) | GB/s (cold) | vendor (silu_and_mul + quantizer) warm / cold (us) | vendor / ours (cold) |
|---|---|---|---|---|---|---|
| S | `swiglu_limit_quant_mxfp8_d2304_s` | M=4 D=2304 | 1.40 / 1.41 | 33 | 3.25 / 3.73 | 2.65x |
| S | `swiglu_limit_quant_mxfp8_preshuf_d2304_s` | M=4 D=2304 | 1.44 / 1.47 | 32 | 3.41 / 3.63 | 2.47x |
| S | `swiglu_limit_quant_mxfp4_d2304_s` | M=4 D=2304 | 1.39 / 1.38 | 30 | 3.50 / 3.29 | 2.38x |
| S | `swiglu_limit_quant_mxfp4_preshuf_d2304_s` | M=4 D=2304 | 1.50 / 1.49 | 28 | - | - |
| S | `swiglu_limit_quant_mxfp8_d2304` | M=4 D=2304 | 3.67 / 3.67 | 13 | 3.49 / 3.40 | 0.93x |
| S | `swiglu_limit_quant_mxfp8_preshuf_d2304` | M=4 D=2304 | 4.08 / 4.08 | 11 | 3.49 / 3.38 | 0.83x |
| S | `swiglu_limit_quant_mxfp4_d2304` | M=4 D=2304 | 3.61 / 3.61 | 12 | 3.41 / 3.24 | 0.90x |
| S | `swiglu_limit_quant_mxfp4_preshuf_d2304` | M=4 D=2304 | 3.95 / 3.95 | 11 | - | - |
| M | `swiglu_limit_quant_mxfp8_d2304_s` | M=128 D=2304 | 1.68 / 1.70 | 871 | 3.91 / 4.07 | 2.39x |
| M | `swiglu_limit_quant_mxfp8_preshuf_d2304_s` | M=128 D=2304 | 1.75 / 1.74 | 852 | 3.57 / 4.02 | 2.31x |
| M | `swiglu_limit_quant_mxfp4_d2304_s` | M=128 D=2304 | 1.58 / 1.79 | 745 | 4.41 / 4.77 | 2.66x |
| M | `swiglu_limit_quant_mxfp4_preshuf_d2304_s` | M=128 D=2304 | 1.70 / 1.73 | 772 | - | - |
| M | `swiglu_limit_quant_mxfp8_d2304` | M=128 D=2304 | 3.83 / 3.84 | 386 | 3.90 / 3.95 | 1.03x |
| M | `swiglu_limit_quant_mxfp8_preshuf_d2304` | M=128 D=2304 | 4.16 / 4.16 | 357 | 3.45 / 3.88 | 0.93x |
| M | `swiglu_limit_quant_mxfp4_d2304` | M=128 D=2304 | 3.75 / 3.76 | 355 | 4.30 / 4.84 | 1.29x |
| M | `swiglu_limit_quant_mxfp4_preshuf_d2304` | M=128 D=2304 | 4.09 / 4.10 | 326 | - | - |
| L | `swiglu_limit_quant_mxfp8_d18432_s` | M=4096 D=18432 | 69.59 / 69.60 | 5458 | 69.39 / 65.89 | 0.95x |
| L | `swiglu_limit_quant_mxfp8_preshuf_d18432_s` | M=4096 D=18432 | 82.81 / 83.20 | 4565 | 69.45 / 66.01 | 0.79x |
| L | `swiglu_limit_quant_mxfp4_d18432_s` | M=4096 D=18432 | 69.14 / 69.10 | 4950 | 68.08 / 65.15 | 0.94x |
| L | `swiglu_limit_quant_mxfp4_preshuf_d18432_s` | M=4096 D=18432 | 81.58 / 81.85 | 4179 | - | - |
| L | `swiglu_limit_quant_mxfp8_d18432_nt` | M=4096 D=18432 | 109.74 / 109.85 | 3458 | 68.87 / 66.39 | 0.60x |
| L | `swiglu_limit_quant_mxfp8_preshuf_d18432_nt` | M=4096 D=18432 | 120.41 / 120.73 | 3146 | 68.86 / 65.82 | 0.55x |
| L | `swiglu_limit_quant_mxfp4_d18432_nt` | M=4096 D=18432 | 107.36 / 107.67 | 3177 | 68.01 / 65.64 | 0.61x |
| L | `swiglu_limit_quant_mxfp4_preshuf_d18432_nt` | M=4096 D=18432 | 118.18 / 118.53 | 2886 | - | - |
| L | `swiglu_limit_quant_mxfp8_d18432` | M=4096 D=18432 | 104.77 / 104.82 | 3624 | 68.75 / 66.04 | 0.63x |
| L | `swiglu_limit_quant_mxfp8_preshuf_d18432` | M=4096 D=18432 | 116.70 / 116.77 | 3253 | 68.92 / 65.85 | 0.56x |
| L | `swiglu_limit_quant_mxfp4_d18432` | M=4096 D=18432 | 103.11 / 103.13 | 3317 | 68.08 / 65.17 | 0.63x |
| L | `swiglu_limit_quant_mxfp4_preshuf_d18432` | M=4096 D=18432 | 114.94 / 115.11 | 2972 | - | - |

`_s` (one step per wave) wins every regime: `M = 4`: 1.4 us (base 3.7, vendor pair 3.3); `M = 128`: 1.7 (base 3.8, vendor 4.0); `M = 4096, D = 18432`: 70.9 us (base 105, `_nt` 110, vendor pair 68.6 us for its two kernels:
0.97x). Both vendor kernels run back to back, so their intermediate bf16 tensor stays in the last-level cache.

### #20 fused QK-norm + RoPE + paged KV cache (`H = 64 / 128` heads of `D = 192`, `T = 2 / 128 / 4096`)

| case | kernel | shape | ours warm / cold (us) | GB/s (cold) | PyTorch + vendor RMSNorm warm / cold (us) | vendor fused op, in place bf16 (D = 128 only) warm / cold (us) |
|---|---|---|---|---|---|---|
| S | `neox_fp8_h64_dn128_dr64` | T=2 H=64 D=192 | 2.92 / 2.91 | 25 | 32.53 / 32.51 | n/a (rejects D = 192) |
| S | `neox_bf16_h64_dn128_dr64` | T=2 H=64 D=192 | 2.28 / 2.33 | 42 | 26.66 / 27.62 | n/a (rejects D = 192) |
| S | `neox_bf16_h64_dn64_dr64` | T=2 H=64 D=128 | 1.82 / 1.83 | 36 | 25.69 / 25.68 | 2.85/2.82 |
| S | `neox_fp8_h128_dn128_dr64` | T=2 H=128 D=192 | 2.91 / 2.91 | 51 | 34.39 / 34.36 | n/a (rejects D = 192) |
| S | `neox_bf16_h128_dn128_dr64` | T=2 H=128 D=192 | 2.28 / 2.33 | 84 | 29.00 / 29.23 | n/a (rejects D = 192) |
| S | `neox_bf16_h128_dn64_dr64` | T=2 H=128 D=128 | 1.84 / 1.84 | 71 | 30.75 / 28.43 | 2.86/2.88 |
| M | `neox_fp8_h64_dn128_dr64` | T=128 H=64 D=192 | 4.46 / 4.64 | 1018 | 45.73 / 46.25 | n/a (rejects D = 192) |
| M | `neox_bf16_h64_dn128_dr64` | T=128 H=64 D=192 | 3.55 / 3.78 | 1666 | 41.85 / 43.02 | n/a (rejects D = 192) |
| M | `neox_bf16_h64_dn64_dr64` | T=128 H=64 D=128 | 3.48 / 3.71 | 1129 | 36.74 / 37.55 | 5.42/5.35 |
| M | `neox_fp8_h128_dn128_dr64` | T=128 H=128 D=192 | 6.59 / 6.57 | 1436 | 58.69 / 66.61 | n/a (rejects D = 192) |
| M | `neox_bf16_h128_dn128_dr64` | T=128 H=128 D=192 | 5.63 / 6.00 | 2099 | 53.30 / 58.64 | n/a (rejects D = 192) |
| M | `neox_bf16_h128_dn64_dr64` | T=128 H=128 D=128 | 5.51 / 5.84 | 1437 | 46.51 / 50.85 | 6.98/6.63 |
| L | `neox_fp8_h64_dn128_dr64` | T=4096 H=64 D=192 | 72.91 / 73.42 | 2056 | 456.36 / 456.21 | n/a (rejects D = 192) |
| L | `neox_bf16_h64_dn128_dr64` | T=4096 H=64 D=192 | 68.96 / 69.22 | 2908 | 476.76 / 474.77 | n/a (rejects D = 192) |
| L | `neox_bf16_h64_dn64_dr64` | T=4096 H=64 D=128 | 67.38 / 67.70 | 1982 | 362.72 / 360.08 | 66.09/66.68 |
| L | `neox_fp8_h128_dn128_dr64` | T=4096 H=128 D=192 | 144.02 / 144.20 | 2094 | 865.90 / 867.99 | n/a (rejects D = 192) |
| L | `neox_bf16_h128_dn128_dr64` | T=4096 H=128 D=192 | 135.16 / 135.34 | 2975 | 920.69 / 922.29 | n/a (rejects D = 192) |
| L | `neox_bf16_h128_dn64_dr64` | T=4096 H=128 D=128 | 131.82 / 132.85 | 2021 | 688.76 / 689.78 | 126.60/126.66 |

The fused kernel reads the rows once and writes the (bf16 / FP8) cache rows: 5.4 - 15x faster than the PyTorch + vendor-RMSNorm composite, 1.55x / 1.43x faster than the vendor's fused op at `D = 128`
(`T = 2 / 128`) and at parity at `T = 4096` (67.8 against 67.0 us, ~2 TB/s cold for both).

### 5.4 Against the fastest native aiter kernel (MI450, cold, ours / best native, "x" = native / ours)

The vendor reference of every family is now the best of ALL native candidates the harness can build (`tools/mi450/g1250_fam_rows.py`, `g1250_baselines.best_of`, same cold / warm protocol as ours): Triton `fused_rms_mxfp8_quant` /
`fused_rms_mxfp4_quant` / `fused_dual_rmsnorm_mxfp8_quant`, HIP `rmsnorm_quant` / `add_rmsnorm_quant` (E8M0 scales, `group_size = 32`; `scale_layout_m32k4` is the gfx1250 pre-shuffled layout), HIP `silu_and_mul` + Triton
quantizer and the fused HIP `silu_and_mul_quant` (f32 scales, `d <= 8192`: a timing point), and for `#20` the PyTorch + HIP-RMSNorm composite and the fused HIP `fused_qk_norm_rope_cache_quant_shuffle` (`D = 128` in place). The
dual kernel is compared on aiter's own contract (`_kbf16`: the second slice stays bf16). `tools/mi450/g1250_node_run.sh` stages the code objects, warms the vendor JIT caches OUTSIDE the GPU lock (`warm`, only while the lock is free)
and runs one short locked invocation (`run <family> <case> [--only <kernel substrings>]`). Numerics: 0 NaN, 0 out-of-tolerance elements in every row below.

| # | kernel (dispatched) | S | M | L |
|---|---|---|---|---|
| 18 | `rmsnorm_quant_mxfp8_n5120_w4_pk_one` / `n7168_w4_r2_pk_one` vs Triton | 1.48 vs 1.60 (1.08x) | 1.65 vs 1.89 (1.13x) | 11.55 vs 12.35 (1.07x) |
| 18 | `rmsnorm_quant_mxfp4` (`_w4_pk_one` / `_w4_r2_pk_one`) vs HIP `rmsnorm_quant` | 1.43 vs 1.92 (1.34x) | 1.82 vs 2.35 (1.29x) | 11.8 vs 14.5 (1.23x) |
| 18 | `add_rmsnorm_quant_mxfp8` (`_w4_pk_one` / `_w2_pk`) vs HIP / torch + Triton | 1.60 vs 2.38 (1.49x) | 2.19 vs 3.23 (1.48x) | 19.3 vs 35.3 (1.83x) |
| 18 | `dual_rmsnorm_quant_mxfp8_kbf16` (`_w4_pk_one` / `_w4_pk_one` / `_pk`) vs Triton `fused_dual_rmsnorm_mxfp8_quant` | 1.33 vs 1.54 (1.16x) | 1.58 vs 1.70 (1.07x) | 4.34 vs 5.34 (1.23x) |
| 18 | `dual_rmsnorm_quant_mxfp8` (both slices quantized, a timing point; same forms) | 1.46 vs 1.48 (1.01x) | 1.63 vs 1.68 (1.03x) | 5.3 vs 5.34 (1.01x) |
| 19 | `swiglu_limit_quant_mxfp8_d<D>_s` (`_sn` from `M >= 2048`) vs the best of (`silu_and_mul` + Triton, fused HIP) | 1.40 vs 1.91 (1.36x) | 1.65 vs 2.26 (1.37x) | 67.5 vs 68.2 (1.01x, `_sn`; `_s` 68.7: 0.99x) |
| 19 | `swiglu_limit_quant_mxfp4_d<D>_s` | 1.41 vs 1.75 (1.25x) | 1.80 vs 2.39 (1.32x) | 68.9 vs 67.1 (0.97x; not re-measured with `_sn`) |
| 20 | `qknorm_rope_kvcache_neox_bf16_h128_dn64` (`D = 128`) vs fused HIP | 1.65 vs 2.87 (1.74x) | 5.17 vs 6.68 (1.29x, `_r2`) | 98.4 vs 126.7 (1.29x, `_r8`) |
| 20 | same, `H = 64` | 1.65 vs 2.87 (1.74x) | 3.48 vs 5.34 (1.53x) | 50.7 vs 66.6 (1.31x, `_r8`) |
| 20 | `D = 192` (`dn128`) bf16 / fp8 vs the composite (aiter's fused op rejects 192) | 12 .. 16x | 11 .. 12x | 7.2 .. 9.2x |

What the measurements showed (kept so the same dead ends are not walked again):

* **Launch rate bounds the small row kernels.** `#19` `_s` (36864 CTAs, 69 us), `#20` (65536 CTAs, 131 us) and `#13` `_s` (16384 CTAs, 24 us) all ran at 1.5 .. 2 ns per CTA. Running `R` head / row slots per wave (`qknorm` `_r<R>`, rotate `_s_r<R>`) is the
  lever: `#20` `T = 4096, H = 128, D = 128`: 133 -> 109 (R = 2) -> 102 (4) -> 98.4 us (8), aiter 126.7; at `T <= 128` the slots only lengthen a small grid (R = 8 at `T = 2`: 5.4 against 1.65 us), hence the `T x H` rule.
  Two or more steps per wave do NOT help SwiGLU (`_t2` 71.8, `_t4` 81.7 us against 70.8): its CTA count is not what bounds it.
* **The kernarg preload** (`preload_max = 30`) and the single LDS exchange / batched read-back are the S / M wins of the dual and norm kernels (2.75 -> 2.08 -> 1.75 us for the dual `kbf16` form at `M = 4`).
* **Dead ends, measured:** `R` row slots per CTA for the norm kernels (`_w8_r<R>` / `_w4_r<R>`: gamma loaded once, one HBM pass per row) are not faster than `_w2` (`N = 7168`: 15.2 .. 18.0 us against 15.9); gathering the 8 E8M0 bytes of a wave step into one
  dword / `b64` store (8 `v_readlane`s, or two DPP row shifts) is SLOWER than the 8 one-byte quad-leader stores (SwiGLU `L` 77.8 / 94.5 us against 70.8, norm 18.6 / 25.8 against 15.9); removing the scale stores altogether bounds the gain at
  5 .. 8 % (swiglu 67.1, rotate 19.0, norm 14.9 us). The plain `mxfp8` norm quantizer still trails Triton's one-program-per-row kernel (0.78 .. 0.84x) and the `L` `swiglu` kernel the cached `silu_and_mul` + quantizer pair (0.97x):
  both are latency / residency bound (224 VGPRs at `_w2`; the vendor pair keeps its intermediate in the last-level cache) and are the open gaps of this document.
* **Sprint 2B (compiler + dispatch).** Two lowering changes cut VALU instructions of every MX kernel (gfx1250 only): a DPP exchange whose control is a full lane permutation no longer copies `old` first (`v_mov_b32_dpp d, x`), and the E8M0
  exponent is `(bits + 0x7fffff) >> 23` clamped by one `v_med3_i32` (`amdgpu_tile::mx::e8m0_from_amax`). The norm kernels are latency bound and moved by a few percent (`N = 5120`: S 1.79 -> 1.77, M 2.19 -> 2.07; the plain
  mxfp8 quantizer is 0.85x / 0.85x / 0.78x of Triton at S / M / L, the dual `kbf16` form 0.89x / 0.79x at S / M, 1.25x at L), the VALU-bound rotate kernels by 10 .. 15 % (docs/g1250-indexer.md 2.3). The SwiGLU `L` shape is
  bandwidth bound (380 MB per call in 67.5 us = 5.6 TB/s; `_s`, `_t2`, `_t4`, `_nt_t1/2` all 68 .. 78 us): the non-temporal stores (`_sn`, dispatched from `M >= 2048`) are the 1 % that is left. Measured and dropped: a variant in
  which EVERY wave of a row loads the whole row and reduces its own sum of squares with DPP only (no LDS exchange / barrier: `_x<W>`) is 1.3x SLOWER at S / M (2.3 .. 2.5 us against 1.73 .. 1.8, the per-step instruction chain
  of 20 steps costs more than the barrier it saves); `_w4` / `_w2` rows are slower than `_w8` below `M = 256`. Per-step cost (one wave: 4.7 us for the 20 steps of `N = 5120`, ~0.17 us per step of 8 elements per lane) is what a 16 / 32-wave row
  (2 / 1 steps per wave) would cut; that regime is built in Sprint 3A (`RowGeom::row(n, 16 | 32)`, 512 / 1024-thread CTAs) and measured SLOWER, below.
* **Sprint 3A (what the Triton kernel actually is, and what did not help).** The vendor `_fused_rms_mxfp8_kernel` is launched with the Triton default `num_warps = 4` (its cache metadata: `num_warps 4`, `BLOCK_SIZE_K 8192`, 231 VGPRs, 128 threads): a CTA is
  FOUR waves per row, every lane holds 16 contiguous elements of a 32-element block (the amax is in-lane, the scale is one byte per lane, the data leaves as `buffer_store_b128`). Rows of 16 / 32 waves (`_w16` / `_w32`, 512 / 1024-thread CTAs, one
  `ds_load_b32` + a DPP / permlane all-reduce for the cross-wave sum) are numerically exact and SLOWER than the 8-wave row at every shape (S `N = 5120` 1.94 / 2.00 us against 1.71, M 2.25 / 2.32 against 1.92, L `N = 7168` 21.6 / 28.9 against 14.9 for `_w2`): a barrier
  over more waves and a larger launch outweigh the shorter per-lane chain. What did move the S / M numbers: (1) the cross-wave sum as ONE `ds_load_b32` per lane + an all-reduce over `w` lanes (S 1.75 -> 1.67 us, M 2.05 -> 1.92; the dual `_w8` S
  1.77 -> 1.44 us, M 1.94 -> 1.71, so the dual dispatch takes `_w8` up to `M = 128`); (2) ablations on `N = 5120, M = 4` (not kept): removing the LDS exchange saves 0.19 us, removing the scale stores 0.06 .. 0.1 us, both 0.28 us. The lane-block
  geometry (`_lb`, Triton's layout: no quad exchange, one scale byte per lane, 32 B per lane as two `b128` stores instead of four `b64`) is exact; the `b128` store form took `N = 7168, M = 4096` from 16.6 to 15.4 us (the store width is worth ~7 %), it ties Triton at
  `M = 1..4` (1.55 .. 1.57 us against 1.58 .. 1.60), loses at `M >= 32` (2.2 against 1.95 us at `M = 128`) and at L (15.4 against 12.3 us), so it is a sweep form, not dispatched. The instruction-prefetch size of the kernel descriptor and `AMDC_MODE2`
  changed nothing. Timing protocol: ours is now replayed from a captured hipGraph like the vendor side (the old host launch loop agrees within 0.05 us on every row: it was not the handicap). L (`N = 7168`) stays 0.82x: 12.3 us is 7.2 TB/s
  for Triton against 5.9 for ours; the instruction count per element (the unpack of the bf16 pairs twice, the 8 `v_mov` that gather a `cvt_scalef32_pk8` source, no `v_dot2_f32_bf16` in the DSL) is the open lever.

* **Silicon Rewrite B (`#18`, `rmsnorm_quant_mxfp8`: measured, no new dispatch; MI450 cold, Triton `_fused_rms_mxfp8_kernel` = grid `M`, one 4-wave row per program, `BLOCK_SIZE_K 8192`, no persistent loop).** `N = 7168, M = 4096`, ours / Triton (us): base / `_nt` 16.3 / 16.2 vs 12.5, `_w2` 15.2, `_w4` 15.3, `_w8` 18.5, `_w16` 21.7, `_lb` 15.5, `_w4_r2` **14.4** (best: 0.87x), `_w4_r4` 15.6, `_w8_r2` / `_r4` 16.6 / 16.5.
  What was tested and did NOT help: (1) `s_clause` on every norm kernel (`kd clause`: no clause forms, the address arithmetic between the loads breaks the runs; and the `_nt` global form with / without the NT hint is the same 16.2 .. 16.4); (2) one row per CTA of `32 w` threads (the Triton launch shape,
  128-thread CTAs at `w = 4`): `_w4` 15.3 -> 15.3, `_w2` 15.1 -> 15.1; (3) the `v_mul_lo_u32` -> shift change (`RowCtx::base`, natural scale offset: `rotate` 18.2 -> 17.7 us) does not touch these kernels (14336-byte rows, 224 scale bytes: not powers of two). An ablation that removes the gamma loads
  (`gamma = x`) saves 1.3 us at `_w2` (15.2 -> 13.9) and 0.6 us at `_w4_r2`: the per-row re-read of the 14 KB gamma (58.7 MB per call from the cache) is 8 % of the time, but Triton re-reads it per row too. Instruction counts do not explain the gap: Triton executes MORE instructions per row (4 waves x ~1100, 256 `v_pk_mul_f32`)
  than `_w2` (2 waves x 1369); the remaining 2.7 us is latency / occupancy structure (both are 224 .. 231 VGPR kernels), not store width (the `_lb` form already stores `b128` and ties `_w2`) nor load layout (`_lb`: 64 B contiguous per lane, 2 KB per wave step). The dual `q1280 + kv512` `_kbf16`, `M = 128`: `_w8` 1.69 .. 1.73 us
  against Triton 1.63 .. 1.71 (0.94x .. 0.99x), `_w4` 1.86, `_w2` 2.0, one wave per row 3.3 (7 serial steps of ~0.17 us per wave): fewer steps per wave is the only lever that moved it, and it stops at the barrier.

* **Silicon Rewrite C (`#18`: the packed forms `_pk` / `_one`, DISPATCHED; MI450 cold unless noted).** Re-reading the vendor `_fused_rms_mxfp8_kernel` (`fused_mxfp8_quant.py`, cached `.amdgcn`): `NUM_PRGMS = M`, so one program per row (4 waves, 231 VGPRs, 128-thread CTAs, every lane 16 contiguous elements = two `buffer_load_b128`
  per step, four steps at 2048-element stride), but the cached assembly holds the loop body TWICE (the software-pipelined prologue and the loop), so its 1211 static instructions are ~600 per wave and ~2400 per row: ours (`_w2`, 1298 per wave, 2 waves) was 2600 per row. The vendor kernel is NOT executing more instructions than ours (the sentence above is
  wrong); warm it runs 9.4 us against our 13.0 at `M = 4096, N = 7168`. The 4 waves per SIMD of a 192 .. 232-VGPR kernel (the VGPR file is 1024 per lane and SIMD) leave the row kernels in the instruction-issue / dependency regime (warm 13.0 us for 2600 instructions per row on 1024 SIMDs is ~30 % issue utilisation), and every instruction removed from the per-chunk path paid. In the order measured (`N = 7168, M = 4096`, cold us, `_w4_r2`, Triton 12.4): scalar 14.18 -> (1) `_pk`: `v_pk_mul_f32` / `v_pk_fma_f32` on bf16 pairs unpacked straight into register pairs (`bf16x8_to_f32_pairs`) for the
  sum of squares and for `x * inv * gamma` 13.38 -> (2) `x` unpacked ONCE (the pairs are handed from `rms_sumsq_pk_stage` to `rms_scale_pk_stage` as a `RowPairs` hand-over) and the four `v_pk_mul_f32` results of a chunk written straight into one `Frag8` (`RowF32::cat`, the convert's source: `frag_cat` takes over single-use producers, so the 8 gathering `v_mov`
  per chunk vanish; `mx_quant_stage` feeds `cvt_scale_pk8_frag`) 12.65 -> (3) the step addresses as INSTRUCTION offsets (`row_load_bf16_imm_stage`, `mx_store_stage_imm`: the 12-bit offset field replaces a `v_mov` + `v_add_nc_u32` per load and the per-step scale-store address / predicate arithmetic: the masked scale base is computed once, `0x80000000`
  for a lane that must not write) 12.47 -> (4) ONE ROW PER `32 w`-THREAD CTA (`RowGeom::row_solo`, `_one`: the vendor launch shape: 128-thread CTAs at `w = 4`; a CTA's waves are its own row's, a CTA frees its VGPRs as soon as ITS row ends) `_w4_r2_pk_one` **11.65 us** (`_w4_pk_one` 11.9). Per-wave instructions of `_w4_pk` : 542 (scalar `_w4`: 1226 / 2
  rows). The static instruction count alone did not decide it (the first step changed 5 % of the count and took 6 % of the time because the pk instructions are single-issue); the ablation that deleted stores from the emitted assembly (`_w4_pk`, cold 12.3: no `buffer_store_b64` 11.3, no scale `buffer_store_b8` 12.0, none 11.2; warm 9.8) shows the READ side
  (58.7 MB at the rate of a cold HBM stream) is the floor of this kernel: the store width is not the lever.
  What does NOT help (measured): 8 waves per row (`_w8_pk(_one)` 14.4 .. 15.6), 2 waves per row (`_w2_pk_one` 11.9 .. 12.4: the 128-thread CTA of `_w4` wins), `_w4_r4` 13.0, rows of one wave; at `N = 4096` / `8192` the packed forms are 0.8x .. 0.97x of Triton at `M >= 1025` (they are not dispatched there).
  Dispatch (`dispatch::g1250_norm_pk_suffix`, `5120 <= n <= 7168`, `rmsnorm_quant` and `add_rmsnorm_quant`, MXFP8 / MXFP4, natural / pre-shuffled): `M <= 1024` `_w4_pk_one`; past it `_w4_r2_pk_one` (plain) / `_w2_pk` (residual add; `M = 4096, N = 7168` pre-shuffled MXFP8 22.5 us against 27.0 for `_w4_pk_one`). The narrow dual (`512 <= max(q, kv) < 4096`, `dispatch::g1250_dual_pk_suffix`,
  both the aiter-contract `_kbf16` and the both-quantized MXFP8 form): `M <= 128` `_w4_pk_one`, `M <= 512` `_w2_pk`, past it `_pk` (one wave per row, 8 rows per CTA: `M = 4096` 4.2 us against Triton 5.3). The dual kernel builds its output descriptors AFTER the loads are issued (`_pk` forms only: the scalar set-up of six descriptors no longer precedes the first load). Every form also passed the correctness check at odd `M`
  (7, 129, 1025, 4097) and at `q` = 1536 / 2048 / 3072 / `kv` = 1024: 0 NaN, 0 out-of-tolerance elements, 0 scale mismatches (the residual-add sum bit-exact). Cold us, ours vs vendor, final dispatched forms (3 repeats agree within 0.03 us at S / M, 0.1 us at L):
  plain MXFP8 `N = 5120`: `M = 4` 1.48 vs Triton 1.60 (1.08x), `M = 128` 1.65 vs 1.89 (1.13x .. 1.17x), `M = 1024` 3.7 vs 3.85 (1.04x), `M = 4096` 9.3 vs 11.5 (1.23x); `N = 7168`: `M = 4` 1.59 vs 1.60 (1.00x), `M = 128` 1.91 vs 1.97 (1.03x), `M = 4096` **11.55 vs 12.35 (1.07x)**; the unmeasured gaps: `M = 256 .. 512` (0.93x .. 1.01x, `N = 5120`) and `M = 512` at `N = 7168` (0.90x);
  plain MXFP4 vs HIP `rmsnorm_quant`: S / M / L 1.43x / 1.29x / 1.23x; pre-shuffled MXFP8 / MXFP4 `M = 4096` 1.41x / 1.26x; `add_rmsnorm_quant` S / M / L 1.49x / 1.48x / 1.83x (MXFP8), 1.36x / 1.25x / 1.26x (MXFP4); `dual_kbf16` `q1280 + kv512` vs Triton: `M = 4` 1.16x (1.33 vs 1.54), `M = 128` 1.07x (1.58 vs 1.70), `M = 4096` 1.23x (4.34 vs 5.34);
  the both-quantized dual form (a timing point against the `_kbf16` vendor kernel, which does less work) 1.01x / 1.03x / 1.01x. Tools: `g1250_run.py normsweep` (env `G1250_N`, `G1250_MS`, `G1250_SUFS`, `G1250_DUAL`, `G1250_KV`, `G1250_MX`, `G1250_PS`, `G1250_ADD`) sweeps any form list over any `M`; the default `norm` family lists the dispatched forms first.
