# gfx1250 MoE and hyper-connection stage libraries and their kernel families

The composable stages of the DSv4 mixture-of-experts pipeline (`amdgpu-stage`: `g1250_moe.rs`) and of the `hc = 4` hyper-connection residual seam (`g1250_mhc.rs`), the kernel
families `#14` expert gate, `#15` route sort + quantizing scatter, `#16` grouped stage 1 (clamped SwiGLU + MX quantization), `#17` grouped stage 2 + weighted combine and `#21`
`hc_sinkhorn_mix` that instantiate them in `amdgpu-kernels` (`moe/g1250.rs`, `moe/g1250/grouped.rs`, `rows/g1250_mhc.rs`), and the dispatch / compose / fusion rules and the full DSv4
decoder-block canonical graph of `amdgpu-graph`. Host-side only: everything below is checked by the compiler's verifiers (IR verify with GV-STAGE and the LDS tile protocol, global /
tensor bounds, the G5 hang rules), the in-process encoder against `llvm-mc` / clang, and the Lean 4 export, and (section 8) run on MI450 silicon: every kernel variant is numerically checked, S / M / L timed.

One MoE layer of a decode / prefill step: `moe_fused_gate` (scores -> weights + ids) -> `moe_sorting` (ids -> the expert-sorted, tile-padded slot list) -> `moe_quant_scatter` (token rows ->
contiguous MX-quantized `sorted_x`) -> `grouped_moe_stage1` (gate / up GEMM + clamped SwiGLU + MX quantization) -> `grouped_moe_stage2` (down GEMM x routing weight, scattered or added
atomically) -> `moe_gather_reduce` (the K rows of a token summed, + the shared expert).

## 1. Stage library (`amdgpu_stage::g1250_moe`)

All stages are `StageInst`s emitted one after the other (a `Node::Stage` region each; the hand-overs are `StageVal`s with layout fingerprints, checked by GV-STAGE). The Q / M stages of
[`g1250_rows`](g1250-rows.md) (`row_load_bf16_stage`, `mx_quant_stage`, `mx_store_stage`) and the GEMM stages of `gemm::tdm_mx` (`mainloop_stage`, `epi_gather_stage`, `mx_quant_stage`,
`mx_store_stage`, `store_bf16_stage`) are reused unchanged.

| key | prim | builder | what |
|---|---|---|---|
| `move.moe_gate_load_g1250` | M | `moe_gate_load_stage` | the lane's `E / G` logits (b128, streaming) and bias chunks; the dual-bias form also `bias_alt` and the row's `alt_mask` dword |
| `map.moe_gate_score_g1250` | E | `moe_gate_score_stage` | `sqrtsoftplus`: `sp = x > 20 ? x : ln 2 log2(1 + 2^(x log2 e))`, `s = sqrt(max(sp, 0))`; `sigmoid`: `1 / (1 + 2^(-x log2 e))`; NaN -> 0; `b = s + bias` (dual: `bias_alt` where `alt_mask != 0`) |
| `select.moe_gate_group_mask_g1250` | S | `moe_gate_group_mask_stage` | grouped `noaux_tc`: group score = the two largest `b`, the `G - TG` lowest groups dropped (lowest group index first on ties) |
| `select.moe_gate_topk_g1250` | S | `moe_gate_topk_stage` | `K` rounds of `group_allreduce_w(.., 32, G, ..)`: max of `b`, `min` of the expert index among the lanes holding it (ties -> lowest index), the owner clears the element, the group sum hands over its `s` |
| `move.moe_gate_store_g1250` | M | `moe_gate_store_stage` | `w = routed_scale * s / sum(s of the chosen)` (sum clamped away from 0), `weights f32 [M, K]`, `ids i32 [M, K]` |
| `map.moe_swiglu_acc_g1250` | E | `moe_swiglu_acc_stage` | the clamped SwiGLU on the accumulators (section 3): `silu(min(gate, L)) * clamp(up, -L, L)` |
| `map.moe_row_scale_g1250` | E | `moe_row_scale_stage` | stage-2 rows `* sorted_weights[p]` |
| `move.moe_scatter_store_g1250` | M | `moe_scatter_store_stage` | bf16 rows to `out [M, K, D]` at row `token * K + slot` (`sorted_token_ids[p] = (slot << 24) \| token`), padding masked |
| `move.moe_atomic_store_g1250` | M | `moe_atomic_store_stage` | Small-M combine: four `global_atomic_pk_add_bf16` per lane and step into `out [M, D]` |
| `reduce.moe_gather_reduce_g1250` | R | `moe_gather_reduce_stage` | the K expert rows (+ shared) loaded, summed in f32, one bf16 rounding |

## 2. Kernel families

* **#14 gate**: `moe_fused_gate_g1250_sqrtsoftplus_e<E>_k<K>[_dualbias]` (`E` in 128 ..= 512 multiples of 128, `K` 1 ..= 8) and `moe_fused_gate_g1250_sigmoid_e<E>_g<G>_tg<TG>_k<K>` (`G` 8 | 16,
  `E / G` in {8, 16, 24, 32}). 256 threads, a row spread over `G` (16) lanes: `E = 384` holds 24 experts per lane, `E = 256` 16, `E = 128` 8; 2 rows per wave32, 16 per CTA. ABI: scores @0
  (bf16 `[M, E]`), bias @8 (bf16 `[E]`), [bias_alt @16, alt_mask @24 (i32 `[M]`)], weights, ids, `M` (i32), `routed_scale` (f32).
* **#15 sort + scatter**: `moe_sorting_g1250_e<E>_k<K>_b<BM>` is the 1024-thread (32 wave32) counting sort of `moe_sorting_e<E>_k<K>_b<BM>` (same ABI, outputs and padding sentinels) with its LDS
  arrays `A`, `S0`, `C` and the wave-total tile `WT` placed by an `LdsPlan` (declared tiles, no untracked LDS; `A` and `C` hold 32 dwords more: the masked pairs of a wave add into 32 different dummy words
  `1024 + lane` instead of 32-way into one). The inclusive scan of the padded counts is a two-level wave32 scan: the DPP `row_shr` 1 / 2 / 4 / 8 row scan, row 0's total (`v_readlane` 15) into the lanes 16 .. 31, the
  32 wave totals through `WT`, ONE barrier, then every thread adds the totals of the waves below its own (the experts live in the waves 0 .. 15; a thread past `E` gets the grand total, which the tile-expert binary
  search reads): the old 9-step Hillis-Steele ping-pong (2 LDS round trips and a barrier per step) is gone. The id / weight loads of an iteration are issued back to back and the padding loop handles 4 slots per
  thread and iteration with the 3 LDS reads of every slot issued before the single wait (section 8.1: what each change bought). `moe_quant_scatter_g1250_{mxfp8,mxfp4}_k<K>_d<D>` gathers, per routed slot `p` of the padded list, the token
  row `sorted_token_ids[p] & 0x00ff_ffff` (padding slots have `token >= M`: the descriptor over `M x D` returns zeros), runs the `g1250_rows` MX 1x32 E8M0 quantizer (natural scale layout) and
  writes `sorted_x [rows, D]` / `sorted_scale [rows, D / 32]` contiguously (rows `>= num_valid_ids[0]` masked). ABI: x @0, sorted_ids @8, num_valid @16, sorted_x @24, sorted_scale @32, `M` @40, `rows` @44.
* **Silicon-measured fast forms (sections 8.6, 8.7):** `moe_fused_gate_g1250_e256_g8_k8_1w[_sigmoid][_r<R>]` (one wave32 per token row, 4 lanes = one DPP quad per expert group, 8 experts per lane; `_sigmoid_r4` is the
  default of the grouped sigmoid gate up to `M` 512) and `moe_fused_gate_g1250_e256_g8_k8_4r[_sigmoid][_w<N>]` (4 rows per wave32, 8 lanes per row; `_sigmoid_w4` is the default above `M` 512), both through
  `dispatch::g1250_moe_gate_kernel_m`; **the default sort from `M K + E BM >= 512` (section 8.10; 4096 before): `moe_sorting_g1250_e<E>_k<K>_m<BM>_x<N>`** (the same sort over `N` independent CTAs, NO cross-CTA exchange, `moe::sort2`, section 8.9;
  `dispatch::g1250_moe_sort_x_ctas`); opt-in, slower than aiter at M / L: `moe_sorting_g1250_e<E>_k<K>_m<BM>_mcta[<N>]` (the same sort over `N` co-resident CTAs, one device-scope arrival rendezvous).
* **#16 / #17 grouped GEMMs** (`moe/g1250/grouped.rs`): see section 3.
* **combine**: `moe_gather_reduce_g1250_k<K>_d<D>[_shared]`: grid `(ceil(D / 2048), M)`, 256 threads, one b128 per lane and route (all `K` loads in flight), f32 accumulation, descriptors moved to the
  token's row with a 64-bit `ptr_mad` (`x [M, K, D]` may exceed 4 GiB).

## 3. The grouped expert GEMMs

`grouped_moe_stage1_g1250_{a8w4,a4w4}_bm<BM>_d<D>_i<I>[_qfp8|_qfp4]` and `grouped_moe_stage2_g1250_{a8w4,a4w4}_bm<BM>_i<I>_d<D>[_atomic]`, `BM` in {16, 32, 64, 128}. `a8w4` is the DSv4
reference (`WmmaKind::ScaleF8F4_16x16x128`: FP8 activations, FP4 weights, `K` slot 128), `a4w4` uses `ScaleF4F4_16x16x128` (`K` slot 256). Both run the 2-slot TDM ring + WMMA main loop of
`amdgpu_stage::gemm::tdm_mx` (`MxGemmBody`; only a `b_up` field was added for the gate / up B tile) with tiles (the legacy forms of this section; the DEFAULT kernels are the pre-shuffled, K-shuffled-scale, `_opt` forms of section 8.10)

| `BM` | waves (m x n) | stage 1 MMA tile | stage 2 tile |
|---|---|---|---|
| 16 | 1 x 4 | 16 x (128 gate + 128 up) | 16 x 128 |
| 32 | 2 x 2 | 32 x 256 | 32 x 128 |
| 64 | 2 x 4 | 64 x 256 | 64 x 128 |
| 128 | 4 x 2 | 128 x 256 | 128 x 128 |

* **Tile / expert**: grid `(N / 128, tiles)`, `N` = `I` (stage 1) or `D` (stage 2). A CTA with `tile >= num_valid_ids[0] / BM` skips the whole body (a wave-uniform branch around the pipeline);
  otherwise `e = sorted_expert_ids[tile]` (clamped into `0 .. E - 1`) selects the weights. Every operand pointer is moved with a 64-bit `ptr_mad` (A / scales to the tile, W / scales to the expert, the output
  to the tile), so no 32-bit offset exceeds one tile or one expert (`PtrMadU32` of uniform operands is a scalar pointer: `lower.rs` `uniform_analysis`).
* **Stage 1**: `W_gate_up [E, 2 I, D]`: the B tile of a CTA is the 128 gate rows `n0 ..` then the 128 up rows `I + n0 ..` of the same columns (each wave's TDM slice is a contiguous row range of one half;
  the window reads the up blocks at a byte offset: `MxGemmBody::b_up`). A wave's accumulators are `tn_out` gate blocks then `tn_out` up blocks, so the gate and the up value of an output element sit in the
  same lane of two fragments: `moe_swiglu_acc_stage` applies `silu(min(g, L)) clamp(u, -L, L)` (`limit` kernarg, `+inf` = unclamped) to the accumulators with no exchange, and the existing gather /
  `store_bf16_stage` / `mx_quant_stage` + `mx_store_stage` epilogue stages (epilogue config = the output tile) write bf16 `[rows, I]` or MXFP8 / MXFP4 + E8M0 `[rows, I / 32]` directly: no bf16 round trip.
  Natural scale layout, so stage 2 reads the output as a plain 2-D TDM tile.
* **Stage 2**: `[BM, I] x W_down[e] [D, I]^T`, then `moe_row_scale_stage` and either the scatter store to `out [M, K, D]` (`K` = the `topk` kernarg, the combine kernel sums the rows) or, `_atomic`
  (Small `M <= 16`), four packed-bf16 global atomics per lane and step into `out [M, D]` (padding slots add zeros to a clamped row; `out` zero-initialised; the clamp is an `assume_trusted` because the
  verifier does not relate a symbolic `min`).
* **ABI** (kernarg byte offsets), stage 1: sorted_x @0, w @8, sorted_x_scale @16, w_scale @24, expert_ids @32, num_valid_ids @40, out @48 [out_scale @56], then `tiles` (= grid y), `experts`, `limit`
  (f32). Stage 2: a @0, w @8, a_scale @16, w_scale @24, expert_ids @32, num_valid_ids @40, sorted_ids @48, sorted_weights @56, out @64, then `tiles`, `experts`, `m`, `topk`. Tensors are sized for
  `tiles x BM` rows (the sort's `max_padded`); the verifier proves every tile load and store against these extents.

## 4. Hyper-connections (`amdgpu_stage::g1250_mhc`, `hc_sinkhorn_mix_g1250_hc4_d<D>[_rmsnorm_mxfp8[_preshuf]]`)

One token per 256-thread CTA (grid x = T; `D % 256 == 0`): `h_in [T, 4, D]` bf16 + `sublayer_out [T, D]` -> `h_out [T, 4, D]` and `x_next [T, D]` (or the quantized next input).

| key | prim | stage | what |
|---|---|---|---|
| `reduce.mhc_proj_g1250` | R | `mhc_proj_stage` | the 24 dot products of the flattened `h_in` row (`RowGeom::row(4 D, 8)`, or the tile form of the split kernel) with `hc_fn [24, 4 D]` f32 (two b128 per row and step; the 12 rows of a unit are loaded first, then their FMA chains: `MHC_PROJ_GROUP`) and the sum of squares |
| `move.mhc_ws_store_g1250` | M | `mhc_ws_store_stage` | split form: wave 0 of CTA `(slice, token)` stores the 25 reduced sums to `ws [T, S, 25]` f32 |
| `reduce.mhc_ws_sums_g1250` | R | `mhc_ws_sums_stage` | split form: lane `k < 25` loads quantity `k` of the `S` slice partials of its token and adds them in slice order (the sums of the whole row, no `hc_fn` read) |
| `reduce.mhc_wave_exchange` | R | `mhc_reduce_stage` | `wave_allreduce_w` of the 25 partials, the declared 1 KB LDS tile `DOT` (lane `k` of a wave holds quantity `k`; produce / barrier / consume checked by `gpu_protocol`), the sum over the 8 waves |
| `map.mhc_coef_g1250` | E | `mhc_coef_stage` | `z = dot rsqrt(mean(h^2) + rms_eps) hc_scale + hc_base`, `pre = sigmoid(z)`, `post = 2 sigmoid(z)`, `M = exp(z)` then 20 x (row `M /= sum + hc_eps`, column `M /= sum + hc_eps`; the four sums of a half-iteration as a 2-level tree and issued breadth first: the dependent chain of one row after the other stalled on every instruction), in registers; the 24 values come from `v_readlane`, every wave computes the same coefficients: no second LDS publication |
| `map.mhc_stream_mix_g1250` | E | `mhc_stream_mix_stage` | `h_out[c] = sum_j M[c, j] h_in[j] + post[c] sublayer_out` (bf16 store), `x_next = sum_c pre[c] h_out[c]` (f32 + packed bf16 in registers) over b128 column chunks |
| (`g1250_rows`) | R, E, Q, M | `rms_sumsq_stage`, `rms_scale_stage`, `mx_quant_stage`, `mx_store_stage` | `_rmsnorm_mxfp8[_preshuf]`: `x_next * rsqrt(mean(x_next^2) + rms_eps) * gamma` on `bf16(x_next)` (register rounding, no memory round trip), MXFP8, natural or aiter pre-shuffled E8M0 |

ABI: h_in @0, sublayer_out @8, hc_fn @16 (rows: 4 `pre`, 4 `post`, 16 matrix mixes `4 i + j`), hc_scale @24 (f32 `[3]`: pre, post, matrix), hc_base @32 (f32 `[24]`), h_out @40, then x_next @48 or gamma @48, q @56,
q_scale @64; `T`, [`ms`: pre-shuffled scale rows], `rms_eps`, `hc_eps`.

### 4.1 The split form for small `T` (`hc_sinkhorn_dot_part_g1250_hc4_d<D>` + `hc_sinkhorn_apply_g1250_hc4_d<D>[_rmsnorm_mxfp8[_preshuf]]`)

`hc_fn [24, 4 D]` f32 is 1.97 MB (`D = 5120`) / 2.75 MB (`D = 7168`) and one CTA per token reads all of it: at `T = 2` two WGPs of 256 carry the whole kernel. `dispatch::g1250_mhc_plan` therefore launches, for
`T <= 64` (`G1250_MHC_SPLIT_MAX_T`), two kernels through a plan-owned workspace:

1. `hc_sinkhorn_dot_part_g1250_hc4_d<D>`, grid `(S, T)` with `S = ceil(D / 512)` (10 for `D = 5120`, 14 for `7168`), 256 threads: CTA `(s, t)` runs the tile-mode projection of slice `s` (2048 elements = one step of 8
   waves) of the flattened `h_in[t]` against `hc_fn`, reduces the 25 partial sums over its 8 waves (`DOT`), and wave 0 stores them to `ws [T, S, 25]` f32 (ABI: h_in @0, hc_fn @8, ws @16, `T` (i32) @24).
2. `hc_sinkhorn_apply_g1250_hc4_d<D>[_rmsnorm_mxfp8[_preshuf]]`, grid `T`: the ABI of the single kernel with `ws` in place of `hc_fn` @16. Lane `k < 25` adds the `S` partials of quantity `k` in slice order, then the same
   coefficient / Sinkhorn / stream-mix / fused norm stages as the single kernel. The loads of the four streams and of the sublayer output are issued before the workspace read (they do not depend on it).

No atomics and no zero-initialisation: every `(token, slice)` word is written exactly once and added in a fixed order, so the result is deterministic (the task's atomic-add formulation would need a zeroing launch
and gives an order that varies from run to run). The workspace (`T * S * 100` bytes) is declared by the launch (`hc_ws`) with its two `KStep`s. From about `T = 100` the `T x 2 MB` of `hc_fn` L2 traffic is the bound
and the second launch only adds latency (section 8.4), hence the threshold.

### 4.3 The WMMA form: 16 tokens per CTA, prepacked `hc_fn`, one launch (`hc_sinkhorn_wmma_g1250_hc4_d<D>[_s<SPLIT>][_rmsnorm_mxfp8[_preshuf]]`)

The structural answer to section 8.5 (status: **correct on silicon, slower than the vendor kernel (section 8.7)**, so it is opt-in and `dispatch::g1250_mhc_plan` still plans the hardware-proven kernels). One 256-thread CTA owns a 16-token tile and
a `1 / SPLIT` slice of every stream's `D` columns (`SPLIT` in 1, 2, 4, 8, 16, 32; grid `ceil(T / 16) x SPLIT`), so `hc_fn` is read 16x less often than by the one-token kernel and `T = 2` / 128 fill 32 / 256 WGPs in ONE launch.

* **`fnp`, the prepacked weight** (`tools/mi450/g1250_mhc_wmma.py` `pack_fn`, once per weight outside every timed loop, like `aiter.ops.mega_mhc.mega_mhc_shuffle_fn` and the GEMM pre-shuffled weights): `hc_fn [24, 4 D]` f32 -> `hi = bf16(f)`, `lo = bf16(f - hi)`; per (stream `j`, 32-column block
  `kb`) three 1 KiB `16 x 32` A operands: operand 0 = hi of the projections 0 .. 15, operand 1 = lo of 0 .. 15, operand 2 = rows 0 .. 7 hi of the projections 16 .. 23, rows 8 .. 15 lo of them (24 rows x hi / lo = 48 rows = 3 tiles, 3 WMMAs per block instead of 4). A lane's operand (row `l % 16`, half
  `l / 16`) is the 32 contiguous bytes of the columns `32 kb + 16 half + e`: `[4, D / 32, 3, 32 lanes, 16]` bf16 (`384 D` bytes). `h_in` is the B operand with the same K mapping (the dot product sums over K, so any shared bijection is correct): two `buffer_load_b128` of the lane's token row.
* **Stages** (`amdgpu_stage::g1250_mhc`, all `StageInst`s with GV-STAGE hand-overs): `mhc.wmma_proj` (R/A: wave `w` runs the tasks `n = w, w + 8, ..` of the slice's `4 nkb` (stream, block) pairs, 3 tasks of loads in flight, per task `op0 x h + op1 x h -> acc0`, `op2 x h -> acc1`, and the Gram `h x h` whose
  diagonal is the token's sum of squares: no VALU square-sum), `mhc.wmma_reduce` (the 8 waves' accumulators through the declared LDS tile `RED`, summed per `(token, slot)`: the lo halves of the projections 16 .. 23 and the Gram diagonal are folded here), `mhc.split_sync` (SPLIT > 1, below),
  `mhc.wmma_coef` (wave `w` = tokens `2 w`, `2 w + 1`, a 16-lane row each, lane `e = 4 i + j`: `z`, `pre`, `post`, `exp`, then the 20 Sinkhorn steps in **DPP only**: the row sums are `quad_perm [1,0,3,2]` then `[2,3,0,1]`, the column sums `row_xmask:4` then `row_xmask:8`, `M *= rcp(sum + eps)`; the
  24 coefficients go to the LDS tile `COEF`; **no `ds_permute` / `ds_bpermute`**), `mhc.wmma_mix_prefetch` + `mhc.wmma_mix` (a lane = token + 16 columns of one 32-column block, all 4 streams: `h_out[c] = sum_j M[c, j] h[j] + post[c] sub` in f32 FMAs, bf16 `b128` stores, non-temporal at `SPLIT = 1`;
  `x_next` as bf16 stores or staged in the LDS tile `XB`; the loads of the first task are issued BEFORE the exchange / Sinkhorn: they do not depend on the coefficients), and for the fused forms `mhc.wmma_rms` (per-lane sums of squares of the bf16-rounded `x_next`, lane `l ^ 16` by `v_permlane_xor_b32`, the 8 waves through `SQ`,
  the splits through the workspace) and `mhc.wmma_norm_quant` (`y = bf16(x) rstd gamma`, the 32-column block amax from the lane's 16 values and the other half's, `e8m0_from_amax` `RoundUp`, two `v_cvt_scalef32_pk8_fp8_f32`, one `b128` of codes, the scale byte in the natural or aiter pre-shuffled layout: rows past `T` write nothing).
* **`SPLIT = 1` (L)**: `ceil(T / 16)` CTAs, no workspace, no counters, no atomics (`T = 4096`: 256 CTAs = one per WGP); the mix loop is rolled (the next task's loads are the loop-carried registers).
* **`SPLIT > 1` (S, M), the single-launch distributed protocol**: every CTA of a token tile publishes its `16 x 32` f32 partials (`b128` stores, `scope:SCOPE_DEV`) to `ws[tile][split]`, `fence_release_lite` (`s_wait_storecnt`; no `global_wb`: the stores are device-scope `SC1`), a workgroup barrier, then wave 0 lane 0 takes a ticket on the tile's arrival counter
  (`buffer_atomic_add_u32 .. th:TH_ATOMIC_RETURN scope:SCOPE_DEV`, returning, device scope like the `DEV = 2 << 3` of `mega_mhc_gfx1250.cu`: `FnBuilder::buffer_atomic_add_ret_dev`; the same form is the ticket and the poll of `g1250_moe::xcta_arrive_wait`), the target is the end of the ticket's generation `(ticket & ~(SPLIT - 1)) + SPLIT` (the counters are never reset: a launch adds `SPLIT` to each used word), and it polls with atomic adds of zero (a plain load could be hoisted out of the loop) until the generation is complete or `WM_SPIN_MAX`
  polls passed; barrier, `fence_acquire_lite` (no `global_inv`: the loads are device-scope `SC1`), then every CTA reduces the `SPLIT` partials itself (thread `(g = tid / 128, v = tid % 128)` adds the vectors of the splits `g, g + 2, ..` into slab `g`; the consumers add the two slabs) and runs the identical Sinkhorn: no second publication, no last-arriver tail. The fused norm needs the sum of squares of
  `x_next` over the whole row, a second exchange of the same kind (counter word 1, 16 f32 per `(tile, split)` after the projection slabs). The verifier region `ws` is a counted trust item (`buf_trust`): the protocol is a co-residency one, not the last-arriver pattern of `docs/last-arriver-memory-model.md`.
* **Launch contract** (the host owns it; the kernel cannot check it): `tiles x SPLIT <= WGPs` (all CTAs of a tile resident; `dispatch::g1250_mhc_wmma_split` picks 32 / 32 / 4 / 1 for `T` = 2 / 128 / 1024 / 4096), no CU mask, `ws` = `tiles x SPLIT x 2112` bytes (the harness poisons it with NaN: an unwritten partial shows), `ctr` = `tiles x 128` bytes **zeroed once at
  allocation** and used by ONE `(shape, SPLIT)` on ONE stream at a time (a launch that does not run every CTA, e.g. a 1-CTA smoke, leaves the counters off by a generation: re-zero them; a spin that hits `WM_SPIN_MAX` gives a wrong result, not a hang). kernarg `tiles = ceil(T / 16)` (host contract, `ka_is`). ABI: `h_in @0, sub @8, fnp @16, scale @24, base @32, h_out @40`, then
  `x_next @48` or `gamma @48, q @56, qscale @64`, then (SPLIT > 1) `ws, ctr`, then `T`, [`ms`], `rms_eps`, `hc_eps`, [`tiles`].
* **What the host gates established (CPU only)**: every name compiles for gfx1250, passes `verify_ir` (GV-STAGE hand-overs, the LDS tile protocol, descriptor / tensor bounds incl. `GV-BUF-OVER` of the workspace descriptors, G5) and assembles in-process; the instruction text encodes like `llvm-mc` / clang; the signature test asserts `v_wmma_f32_16x16x32_bf16`, `row_xmask`, `quad_perm`,
  `v_permlane_xor_b32`, the returning device-scope atomic (and the ABSENCE of `global_wb` / `global_inv`), `v_cvt_scalef32_pk8_fp8_f32` and the absence of `ds_permute` / `ds_bpermute` / `tensor_load_to_lds`. Emitted sizes (`amdc emit`): `d5120` 224 VGPRs / 30 KiB LDS, `d5120_s32` 144 VGPRs / 32 KiB, `d5120_rmsnorm_mxfp8` 224 VGPRs / 191 KiB (the staged `x_next`), `d7168_rmsnorm_mxfp8_preshuf` 255 KiB LDS.
  `python3 tools/mi450/g1250_mhc_wmma.py` replays the lane mapping on the CPU (the `pack_fn` layout, the three WMMAs, the Gram diagonal, the `RED` slot mapping against `h @ fn^T` and the sums of squares: 2e-6 relative).
* **What the hardware run must still show** (`g1250_node_run.sh run mhc T|S|M|L --wmma`: the numerical check against the same reference, `ws` fully written, the speed against the HIP `mega_mhc` of section 8.5): the `row_xmask` Sinkhorn and the WMMA operand mapping on silicon; the spin protocol's behaviour under `T = 128` x `SPLIT = 32` (256 of 256 WGPs); the L loop's bandwidth (the plain loads read 32 B runs per lane pair: a 128-byte-per-lane
  packing of `fnp` and the `h` tile is the next lever), and the `h_in` re-read of the mix (a second pass over the tile; only the first task's loads are prefetched at S / M).

### 4.4 The delayed seam: one pass over `h_in`, one exchange (`hc_mega_wmma_g1250_hc4_d<D>[_s<SPLIT>][_rmsnorm_mxfp8[_preshuf]]`, `amdgpu_stage::g1250_mega`)

Why a second WMMA family: aiter's HIP `mega_mhc` is NOT the operator of sections 4.1 .. 4.3. `tools/mi450/g1250_fam_moe_mhc.py` (`aiter_mhc_native`) calls it with `sublayer_out`, `post_layer_mix`, `comb_res_mix` and `pre_mix` given, i.e. `HAS_POST = true`, the DELAYED seam: the post-mix and the collapse use the coefficients of the previous layer
(inputs), `residual_out = comb^T h_in + post sub` (bf16), `collapse = sum_j pre[j] residual_out[j]` (bf16), and the projection / Sinkhorn / RMSNorm are computed on the NEW residual in the same pass: `h_in` is read ONCE, the sums of squares of the collapse travel in the same
partial slot as the 24 projections (ONE cross-CTA exchange), and the outputs are `residual_out`, `norm` (`bf16(collapse rstd gamma)`, plus the MXFP8 codes / E8M0 scales in the fused forms), `next_pre = sigmoid + pre_eps`, `post_out = post_mult sigmoid`, `comb_out` (row softmax + eps, then
19 column / row normalisations). Our non-delayed form (4.3) needs the coefficients of `h_in` before it can mix, so it reads `h_in` twice and the fused norm needs a second exchange: it cannot reach the vendor's byte count at L (585 MB against 418 MB) however the loads are shaped, which is why the delayed form is a separate, additive family
(the non-delayed kernels and their ABI are unchanged). The harness (`--mega`) checks it against a torch reference of the operator AND against the vendor kernel on identical operands (`h_out` bit for bit, gates 1e-7, norm bit for bit).

* **Stages** (`g1250_mega`, all `StageInst`s): `mega_gate_const_stage` / `mega_coef_stage` (the scale / base words and the lane's `post` / `comb` / `pre` rows, loaded before the column loop), `mega_main_stage` (below), `mega_reduce_stage` (the waves' partials through `RED`, which overlays the operand slots), the exchange of 4.3
  (`mhc_wmma_sync_stage`, `SLOTS = 32`: 24 projections, `sum h_out^2` at 24, `sum x^2` at 25), `mega_gates_stage` (the DPP Sinkhorn of 4.3 with the vendor's math; the tokens of a tile are shared between the splits: token `t` is stored by the CTA with split id `t % SPLIT`), `mega_norm_stage` (a wave per row pair, lanes = consecutive 8-column vectors: 512-byte row runs, batches of loads before the stores; the group32 E8M0 / FP8 codes from the bf16-rounded values).
* **The column loop** (`mega_main_stage`): wave `w` runs the 32-column chunks `w, w + 8, ..` (split-1 forms: 4 consecutive chunks per wave: 256-byte runs of a row leave back to back). A chunk's inputs (`h_in` as the matrix `[4 T rows (token * 4 + stream), D columns]`: ONE 64-row tile, then the 16 sublayer rows) arrive by the tensor data mover into a per-wave LDS ring of two
  slots (80-byte padded rows; `wait_tensor`, the slot is read into registers and refilled two chunks ahead): no data VGPRs, no loop-carried fragments. The elementwise pass runs two rows per register pair on `v_pk_fma_f32` (coefficient pairs `(row 0, row 1)`, no duplicated scalars): `h_out`, the bf16 collapse (staged in the LDS tile `XB`), the sums of squares of the bf16-rounded values;
  the new residual is written to a private operand slot, and the 24 projections run as 3 WMMAs per stream against the vendor's own prepacked hi / lo `fn` (`mega_mhc_shuffle_fn`, `fnp`: the A operands, 24 `b128` loads per chunk).
* **Launch contract**: grid `(SPLIT, MT)` (x = column split, y = token tile), `M = 16 MT` for EVERY tensor (`ka_is(M, 16 MT)`: the tensor data mover's tile origins are then provably inside their tensors, the verifier cannot prove them otherwise: pad the token count; the rows past `T` are computed and ignored), `tiles x SPLIT <= WGPs`, `ws` / `ctr` as in 4.3. ABI: `h_in @0, sub @8, post_mix @16, comb_mix @24, pre_mix @32, fnp @40, scale @48, base @56, gamma @64, h_out @72, norm @80`, [`q`, `qscale`], `next_pre, post_out, comb_out`, [`ws, ctr`],
  then `M`, [`ms`], `rms_eps, pre_eps, sinkhorn_eps, post_mult, norm_eps`, [`tiles`]. `dispatch::g1250_mhc_mega_plan` / `compose::g1250_mhc_mega` (opt-in). LDS: `8 (2 x 6400 + 5120) + 16 (2 D / SPLIT + 16) + 4 KB` bytes: `SPLIT = 1` fits up to `D = 5568` with the two input slots per wave. `D = 7168` at L (`SPLIT = 1`) fits with ONE input slot per wave (`MegaCfg::ring_slots`: two slots need 377,088 B, one 325,888 B = 229,632 staged collapse + 8 x (6,400 + 5,120) + 4 KB; each chunk's loads are issued once the previous chunk's slot was read into registers, i.e. one chunk ahead instead of two). The dispatched plan `g1250_mhc_mega_plan` still returns `None` there (opt-in: `g1250_mhc_mega_kernel_opt` / `_plan_opt`, see 4.4.1). Compile options: `scalarize`, `scalarize2` (the descriptor words are wave-uniform).

#### 4.4.1 The low-register form `_v256` and `D = 7168` at L (silicon-validated, not faster than the vendor kernel: opt-in, section 8.8.1)

Measured on the node's compiler (CPU only; `amdc emit .. --target gfx1250`): the shipped column loop takes **400 VGPRs and 727 `s_set_vgpr_msb`** at `d5120` (`SPLIT = 1`), 336 VGPRs / 163 `s_set_vgpr_msb` at `d5120_s32` (the 8-wave workgroup gets 2 waves per SIMD). `kc` is already 32 columns, not 64; the pressure is the 96 VGPRs of `fn` fragments issued at the chunk start, the unpacked `h_in` / `sub` arrays (64 + 16) and the four `h_out` rows (64) live together next to the 48 VGPRs of coefficient pairs and 20 of state.
`hc_mega_wmma_g1250_hc4_d<D>[_s<SPLIT>][_rmsnorm_mxfp8[_preshuf]]_v256` (`MegaCfg::lo`, the LAST canonical suffix, opt-in; the experiment suffixes `_xr<G>`, `_m2`, `_xb`, `_sr` of 8.12 may follow; the shipped names and their assembly are unchanged) restructures the chunk step: the mix accumulates stream by stream (`vals[j] = sub post_j`, then `+= comb[h][j] h_h` for `h = 0 .. 3`: the per-element operation order of the shipped form),
every output row is packed, stored to `h_out`, written to the WMMA operand slot, unpacked and folded into the collapse and the sum of squares the moment it exists (`sum h_out^2` is accumulated j-major instead of e-major: equal within f32 rounding, not bit-identical; `h_out`, `x`, `sum x^2` are bit-identical, `tools/mi450/g1250_mhc_wmma.py`), the `fn` fragments are issued group by group as the output streams retire (24 VGPRs per group), the operand fragments are read one stream ahead (16 instead of 32 VGPRs), and the kernel compiles with
the `racompact` lowering option (the register allocator packs the WMMA tuples into the low 256 registers). Result: **`.vgpr_count` 256, 0 `s_set_vgpr_msb`** at `d5120` and `d7168` (`SPLIT = 1`, all three forms), **208 / 0** at every `_s32` form (every valid name of `g1250_moe_mhc_compose` is checked: <= 256 VGPRs, 0 bank switches, 0 scratch, <= 320 KiB of LDS). The LDS is the shipped size (`d5120` 311,552 B, `d5120_s32` 154,880 B); `d7168` at `SPLIT = 1` 325,888 B. Lean 4 verified (6 kernels: `ProtoSafe` of the one-slot ring included).
Whether the 2x occupancy shows up is open: at `SPLIT = 1` the LDS (311 / 326 KB) keeps ONE workgroup per WGP anyway; the `_s32` forms (155 KB) can now hold two (4 waves per SIMD). The exposed latency of the `fn` loads (issued 1 .. 4 streams, not a whole step, ahead of their WMMAs) and of the single input slot is the price: timing is tomorrow's run (`--mega --v256`).
* **Verifier**: two counted trust items beyond 4.3's `ws` region: the loop counter's range (`assume_trusted`, bounded by the exit test just above it).

## 5. Graph layer

`fusion::plan_for_target(&ModelGraph, "gfx1250")` (`fusion/rules_1250.rs`; the gfx950 `plan` rejects the new ops):

| op | rule | kernels |
|---|---|---|
| `moe_gate` (attrs `score`, `routed_scale`, `groups`, `topk_groups`) | `moe_gate.g1250` | `dispatch::g1250_moe_gate_kernel` |
| `fused_moe` (attrs `experts`, `inter`, `act`: `a8w4` \| `a4w4`, `limit`) | `fused_moe.g1250` | `dispatch::g1250_moe_plan_ex`: fused `moe_sort_quant_scatter` (default where `M K <= 262144` and `D <= 16384`; else sort + quantizing scatter), stage 1, stage 2 [, combine], the `moe_*` workspaces and the per-kernel read / write steps |
| `hc_sinkhorn_mix` | `hc_sinkhorn_mix.g1250` | `dispatch::g1250_mhc_plan`: `hc_sinkhorn_mix_..` for `T > 64`; else `hc_sinkhorn_dot_part_..` + `hc_sinkhorn_apply_..` and the workspace `hc_ws` (section 4.1) |
| `hc_sinkhorn_mix` + `rmsnorm` + `quant_mx(mxfp8)` | `hc_sinkhorn_mix+rmsnorm+quant_mx.g1250` | `..._rmsnorm_mxfp8[_preshuf]` (the interior `x_next` / `y` tensors are not written); `T <= 64`: `dot_part` + `apply_.._rmsnorm_mxfp8[_preshuf]` |

MoE regimes (`dispatch::g1250_moe_regime` / `g1250_moe_plan_ex`): **Small** `M <= 16`: `BM = 16` + `moe_gather_reduce` (the `_atomic` stage 2 - no combine kernel, `y` zeroed (`zero_out`), the shared expert added into `y` beforehand - is
kept behind `dispatch::G1250_MOE_SMALL_ATOMIC` = false: the whole layer is 6 .. 12 % slower with it, section 8.3); **Medium** `17 <= M <= 256`: `BM = 32` (64 before section 8.10) + `moe_gather_reduce` (`_shared` with a shared-expert input); **Large** `M > 256`: `BM = 128` (`2x2` wave tile, `w4`) for dense `a4w4` (`m * k >= 256 * e`, section 8.12) and `BM = 64` (with Stage 1 `_n256` and Stage 2 `_n512`) otherwise + `moe_gather_reduce`. Stage 1 always fuses the quantizer
of the next GEMM's activation format (`a8w4` -> `_qfp8`, `a4w4` -> `_qfp4`). `compose::g1250_fused_moe[_ex]` / `compose::g1250_mhc` return the `Composition`.

`canonical::graphs_1250()` now also holds the MoE gate, grouped MoE (all regimes), `hc_sinkhorn_mix` graphs and `decoder_block_graph` (`T` = 8, 128, 2048): mHC + RmsNorm + MXFP8 -> the low-rank q / kv
projections, dual RMSNorm + MXFP8 -> q projection -> the DSA indexer (inverse RoPE + rotate + MXFP4, paged MQA logits, top-512) -> sparse MLA decode -> output projection -> mHC -> RmsNorm -> router GEMM,
expert gate, shared expert (GEMM, clamped SwiGLU + MXFP8, GEMM) and the grouped MoE.

## 6. Checks (`crates/amdgpu-kernels/tests/g1250_moe_mhc_compose.rs`, `crates/amdgpu-graph`)

Every canonical kernel (gate x 24, sort x 33, scatter x 8, grouped GEMMs x 152, combine x 8, mHC x 28: single, `dot_part`, `apply`) compiles for `gfx1250`, passes `gpu_verify::verify_ir` (GV-STAGE hand-overs, tile protocol, descriptor /
global / tensor bounds) and the G5 rules, assembles in-process to a code object, and its instruction lines encode like `llvm-mc`; representative kernels' `.text` equals clang's and pass Lean 4
(`ProtoSafe` + `AsmPathSafe` + ledger); every name of `plan_for_target` over all canonical graphs and of the `g1250_moe_*` / `g1250_mhc_kernel` rules over a shape grid resolves and compiles. The numerical
reference is the algorithm in this document (no hardware run). The WMMA mHC form adds its canonical names (4 widths x 6 splits x 3 forms with `D % (32 SPLIT) == 0`), three representative kernels (clang `.text`, Lean 4) and the signature assertions of section 4.3.

## 7. GPU harness (`tools/mi450/g1250_fam_moe_mhc.py`)

`tools/mi450/g1250_run.py <dir> moe_gate | moe_sort_scatter | moe_grouped | mhc [--case T|S|M|L|all] [--time] [--sweep] [--full]` (the launch protocol of `g1250_bench.py`: code object + info per kernel from
`amdc emit <name> --target gfx1250 --backend own`, one watchdog launch before the full grid, `--time` = warm / cold median of back-to-back launches rotating through buffer sets). Cases: `T` the numerical
smoke of EVERY kernel variant on a tiny shape (no timing), `S` = 4 tokens (mHC 2), `M` = 128, `L` = 4096. Results: section 8.

| family | kernels | reference of the numerical check |
|---|---|---|
| `moe_gate` (#14) | `moe_fused_gate_g1250_sqrtsoftplus_e384_k6[_dualbias]`, `..._sigmoid_e256_g8_tg4_k8`; with `--fast-gate` also `moe_fused_gate_g1250_e256_g8_k8_1w[_sigmoid][_r8]` (the sqrt-softplus form with the same group-limited selection: reference mode `sqrtg`) | torch: `sqrt(softplus)` / `sigmoid`, `+ bias` (dual: `bias_alt` where `alt_mask`), the group mask (sigmoid), a stable descending sort (ties: lowest index), `w = routed_scale s / sum(s)`; a near tie at the K-th place may go either way (chosen scores must lie within `2e-3` of the K-th), weights are recomputed from the kernel's ids |
| `moe_sort_scatter` (#15) | `moe_sorting_g1250_e384_k6_b{16,64,128}`, `moe_quant_scatter_g1250_{mxfp8,mxfp4}_k6_d5120`; with `--mcta-sort` also `moe_sorting_g1250_e384_k6_m{16,64,128}_mcta<N>` (M / L and T; `ws` / `ctr` allocated once, shared by all launches) | the torch counting sort: `num_valid_ids`, `tile_start`, `sorted_expert_ids` (E past the used tiles), per-expert MULTISET of `sorted_token_ids` (the arrival order inside an expert is free), weights per id; the scatter: the MX check of `x[token]`, padding rows quantize to zero, rows past the padded total untouched |
| `moe_grouped` (#16, #17) | `grouped_moe_stage1_g1250_{a8w4,a4w4}_bm{16,64,128}_d5120_i2304[_qfp8\|_qfp4]`, `grouped_moe_stage2_g1250_{a8w4,a4w4}_bm{16,64,128}_i2304_d5120[_atomic]`, `moe_gather_reduce_g1250_k6_d5120[_shared]` | per expert (`E_local = 48`): the dequantized A rows (padding rows included) times the dequantized FP4 weights in f32, clamped SwiGLU (`limit` 10) / the routing-weight row scale and the `[M, K, D]` scatter or the atomic sum; the quantized outputs through the MX check with a one-exponent tolerance at the scale boundaries; the combine: the f32 sum rounded once |
| `mhc` (#21) | `hc_sinkhorn_mix_g1250_hc4_d{5120,7168}[_rmsnorm_mxfp8[_preshuf]]`, and with `--split` / `--both` the split pair `hc_sinkhorn_dot_part_..` -> `hc_sinkhorn_apply_..` (every `(token, slice)` word of `ws` must be written: it starts as NaN) | the algorithm of section 4 in f32 (`h_out`, `x_next`; the fused forms the RMSNorm of `bf16(x_next)` and the MX check, pre-shuffled scale rows `>= T` untouched) |

Timing baselines (never a pass / fail criterion; one that cannot run prints one line): **PyTorch** (the op composition of the reference; for the grouped GEMMs the per-expert loop of bf16 matmuls over the
dequantized operands), **aiter** (`biased_grouped_topk`, `moe_sorting`, the MX quantizers, `fused_moe` on FP4 expert weights for the whole layer chain: sort, scatter, stage 1, stage 2, combine, with the unclamped
`Silu`, timing only), **FlyDSL** (opt-in: `G1250_FLY=1` after its JIT cache was warmed OUTSIDE the GPU lock; it compiles for minutes on first use). The grouped GEMMs run the regime's `BM` (S 16, M 64,
L 128; `--sweep`: all three, `T`: all three); M / L check 8 spread experts (`--full`: all). Tuning flags: `--gate-rows 2,4,8` / `--gate-4r 1,2,4` (rows per CTA / waves per CTA of the fast sigmoid gates, with `--fast-gate`), `--gate-m N` (the L row count),
`--mcta-n N` (CTAs of the multi-CTA sort), `--wsplit S` (the column split of the WMMA mHC), `--layer` (only the layer chain against aiter / FlyDSL `fused_moe`), `--stage1` / `--stage2` with `--gbm BM` and `--gsuf _r3_la` (one grouped stage and its option suffix).

## 8. Hardware results (MI450, gfx1250)

The first hardware run of these families (`g1250_run.py <dir> moe_gate | moe_sort_scatter | moe_grouped | mhc --case T`, then `--case S | M | L --time`; FlyDSL JIT off). Every kernel variant of the families passed its numerical check:
**0 NaN and 0 out-of-tolerance elements** in `#14` (3 gate kernels), `#15` (3 sorts + 6 scatters), `#16` / `#17` (26 `T` cases: stage 1 `{a8w4, a4w4}` x `bm 16 / 64 / 128` x bf16 / quantized, stage 2 x scatter / `_atomic`, both
combines) and `#21` (3 kernels x `d5120`), and again at S / M / L (and the `bm` sweeps) with the timing runs. The harness needed four fixes on first contact with silicon, none of a kernel: the sigmoid gate reference built its
`-FLT_MAX` fill from a Python float that overflows `float32` (`torch.finfo(torch.float32).min` now); the sort check compared `sorted_expert_ids` past the used tiles up to the allocated length, but the sort writes the `max_padded / BM`
whole tiles (a trailing partial tile can never be used: `total <= M K + E (BM - 1) < max_padded - BM + 1`); the atomic stage-2 tolerance did not account for the K bf16 roundings of the running sum (the bound is now `K 2^-9` of
the sum of the magnitudes of the K terms: a near-cancelling `a4w4` token at `M = 4096` was 4 elements out of 21 M); and the per-expert PyTorch baseline loop (hipBLASLt) took an intermittent memory fault on the skinny per-expert shapes of
the L `bm` sweep (our kernels, run alone under `AMD_SERIALIZE_KERNEL=3`, passed; the baseline now runs only at the regime's tile and not in `--sweep`).

Timing: ours warm / cold us (median of back-to-back launches; cold = rotating operand sets), the baseline cold.

### 8.1 `#14` expert gate, `#15` sort + quantizing scatter

| kernel | S `M = 4` | M `M = 128` | L `M = 4096` | baseline |
|---|---|---|---|---|
| `moe_fused_gate_..._sqrtsoftplus_e384_k6` | 4.18 / 4.18 | 4.63 / 4.66 | 5.22 / 5.33 | PyTorch 40.4 / 45.6 / 94.6 (9.7x / 9.8x / 17.8x) |
| `..._sqrtsoftplus_e384_k6_dualbias` | 4.38 / 4.37 | 4.82 / 4.86 | 5.44 / 5.53 | PyTorch 43.7 / 50.8 / 104.5 |
| `..._sigmoid_e256_g8_tg4_k8` | 6.00 / 5.99 | 6.25 / 6.24 | 6.58 / 6.96 | aiter `biased_grouped_topk` 1.74 / 2.27 / 3.24 (0.29x / 0.36x / 0.47x) |
| `moe_sorting_g1250_e384_k6_b<BM>` (`BM` 16 / 64 / 128), before | 27.44 / 27.44 | 28.58 / 28.65 | 48.73 / 49.34 | aiter `moe_sorting` 8.28 / 5.86 / 15.87 (0.30x / 0.20x / 0.32x); PyTorch 295 / 328 / 324 |
| `moe_sorting_g1250_e384_k6_b<BM>`, after (wave32 scan, per-lane dummy slots, batched loads) | **6.96 / 6.96** (3.9x) | **10.45 / 10.44** (2.7x) | **44.62 / 45.44** (1.09x) | aiter 8.28 / 5.57 / 15.63: S 1.2x faster than aiter, M 0.56x, L 0.34x |
| `moe_quant_scatter_g1250_mxfp8_k6_d5120` | 9.94 / 10.00 | 31.43 / 31.42 | 87.56 / 87.53 | torch gather + aiter quant 23.7 / 79.4 / 218.5 (2.4x / 2.5x / 2.5x) |
| `moe_quant_scatter_g1250_mxfp4_k6_d5120` | 9.24 / 9.30 | 29.19 / 29.63 | 82.15 / 83.06 | 30.6 / 97.8 / 243.5 (3.3x / 3.3x / 2.9x) |

The sqrt-softplus gate is latency-bound (4 .. 5 us at every `M`); the grouped sigmoid gate is 2 .. 3x slower than aiter's.

**What the sort time was** (the Hillis-Steele scan was the suspected cause; replacing it was the first change and moved nothing: 27.4 -> 27.2 us at S). Disabling one loop at a time in a scratch build located it: the
pairs past `M K` (all 1000 threads at `M = 4`) and the invalid ids add into ONE dummy LDS word (`A[1023]`, `C[1023]`), a 32-way serialised atomic per wave instruction, 4 instructions x 32 waves in the count loop and
again in the scatter loop (the scatter loop alone was 11 us at S, 27 us at L). Giving every lane its own dummy word (`1024 + lane`, 32 more dwords per array) took S from 27.2 to 6.8 us and M from 28.3 to 11.4 us.
The remaining changes are second-order: the wave32 scan replaces 9 barriers and 18 LDS round trips by one barrier, batching the 8 global loads of an iteration (ids and weights; the per-pair load -> clamp -> load chain
waited for a ~2 us global load four times per iteration) and 4 padding slots per thread and iteration cost / save 2 .. 3 us at L. At L (`M = 4096`) the 24576 scattered 4-byte stores of ids and weights from one CTA
(about 45 us, ~1 per clock) are the bound: a multi-CTA sort or an LDS-staged coalesced write is the next step (aiter's is 15.6 us).

### 8.2 `#16` / `#17` grouped GEMMs and the combine (`E_local = 48`, `K = 6`, `D = 5120`, `I = 2304`; the regime's `BM`: S 16, M 64, L 128; PyTorch = the per-expert loop of bf16 matmuls over the dequantized operands)

| kernel | S `M = 4` | M `M = 128` | L `M = 4096` | PyTorch loop (S / M / L) |
|---|---|---|---|---|
| stage 1 `a8w4` (+ SwiGLU) | 59.49 / 59.61 | 175.9 / 177.7 | 825.1 / 863.8 | 1478 / 3329 / 10800 (24.8x / 18.7x / 12.5x) |
| stage 1 `a8w4` + `_qfp8` | 60.53 / 60.51 | 177.5 / 177.0 | 842.7 / 893.0 | 1445 / 3336 / 10841 |
| stage 2 `a8w4` | 26.20 / 26.08 | 76.6 / 76.8 | 400.6 / 415.4 | 639 / 1395 / 5389 (24.5x / 18.2x / 13.0x) |
| stage 2 `a8w4` `_atomic` | 31.62 / 33.68 | | | |
| stage 1 `a4w4` | 26.85 / 26.98 | 85.3 / 86.2 | 369.8 / 396.2 | 1482 / 3334 / 10807 (55x / 38.7x / 27.3x) |
| stage 1 `a4w4` + `_qfp4` | 28.05 / 28.13 | 88.0 / 88.4 | 382.7 / 404.5 | 1509 / 3337 / 10814 |
| stage 2 `a4w4` | 10.84 / 11.10 | 44.6 / 44.8 | 265.0 / 268.0 | 646 / 1436 / 5370 (58x / 32x / 20x) |
| stage 2 `a4w4` `_atomic` | 21.24 / 21.17 | | | |
| `moe_gather_reduce_g1250_k6_d5120` (`_shared`) | 1.33 / 1.39 (1.31 / 1.23) | 1.53 / 2.06 (1.60 / 2.15) | 21.42 / 19.94 (22.13 / 22.08) | PyTorch 8.1 / 13.9 / 138.9 (6x .. 8.6x) |
| the whole layer `a8w4` (sort, scatter, stage 1 `_qfp8`, stage 2, combine) | 119.0 / 113.1 | 285.8 / 285.6 | 1387 / 1406 | aiter `fused_moe`: not run (below) |
| the whole layer `a4w4` | 73.0 / 71.0 | 162.1 / 162.7 | 726.9 / 755.7 | |

The tile sweep (`--sweep`, ours cold us, stage 1 + stage 2): M `a8w4` `BM` 16: 197.1 + 76.1, **64: 175.1 + 76.8**, 128: 200.0 + 106.0; `a4w4` 16: 87.0 + 40.8, 64: 86.8 + 44.7, 128: 101.1 + 63.9; L `a8w4`
16: 3784 + 1571, 64: 1289 + 633, **128: 886 + 427**; `a4w4` 16: 1621 + 538, 64: 674 + 294, **128: 398 + 270**: the regime's tile is the best everywhere except `a4w4` at M, where `BM = 16` is 3 % faster in the two stages (not worth a
second sort tile). At L the grouped GEMMs run at 1.4 PFLOP/s (`a8w4`) and 2.6 PFLOP/s (`a4w4`) of the padded rows. aiter's `fused_moe` on gfx1250 takes only the gate / up row-interleaved weight layout of its FlyDSL grouped
GEMM (`gate_mode = interleave`), whose JIT compile must not run inside the GPU lock, so there is no whole-layer vendor number.

### 8.3 Small-regime combine: scatter + `moe_gather_reduce` against the atomic stage 2

The Small regime combined with packed-bf16 atomics (`_atomic`: no combine kernel). Measured: stage 2 alone `a8w4` 26.2 us (scatter) against 31.6 us (atomic), `a4w4` 10.8 against 21.2 us; at `M = 128` (`BM = 16`) 76.1 against 90.3 and 40.8 against 48.5 us; at L
(`BM = 16`, `a8w4`) 1563 against 1673 us; the combine kernel costs 1.3 us, the atomic form also needs `y` zeroed, and the whole layer (cold us, `E = 48`, `D = 5120`, `I = 2304`) is faster with scatter + combine: `M = 4`
`a8w4` 113.1 against 119.8 (atomic), `a4w4` 71.2 against 77.5; `M = 16` 197.6 against 214.1, 116.6 against 130.4. The dispatch therefore plans every regime with the combine kernel
(`G1250_MOE_SMALL_ATOMIC = false`), which also admits the shared-expert input in the Small regime.

### 8.4 `#21` hyper-connections `hc_sinkhorn_mix_g1250_hc4_d<D>[_rmsnorm_mxfp8[_preshuf]]`

| kernel | S `T = 2` | M `T = 128` | L `T = 4096` | baseline (S / M / L) |
|---|---|---|---|---|
Before (one 256-thread CTA per token), ours warm / cold us:

| kernel | S `T = 2` | M `T = 128` | L `T = 4096` | baseline (S / M / L) |
|---|---|---|---|---|
| `d5120` | 50.34 / 50.39 | 54.27 / 54.29 | 440.2 / 498.6 | PyTorch 457 / 713 / 2792 (9.1x / 13.1x / 5.6x) |
| `d5120_rmsnorm_mxfp8` | 51.87 / 51.82 | 56.00 / 56.04 | 545.4 / 604.5 | torch mix + aiter norm / quant 455 / 710 / 2781 (8.8x / 12.7x / 4.6x) |
| `d5120_rmsnorm_mxfp8_preshuf` | 52.09 / 52.12 | 56.06 / 56.10 | 546.0 / 605.6 | PyTorch 481 / 744 / 2864 |
| `d7168` | 67.65 / 67.66 | 73.23 / 73.23 | 699.3 / 774.1 | PyTorch 530 / 811 / 3681 (7.8x / 11.1x / 4.8x) |
| `d7168_rmsnorm_mxfp8` | 70.19 / 70.38 | 74.99 / 75.21 | 725.1 / 796.9 | 553 / 862 / 3692 |
| `d7168_rmsnorm_mxfp8_preshuf` | 69.92 / 70.25 | 75.37 / 75.42 | 728.2 / 800.6 | 548 / 911 / 3821 |

After (`dispatch::g1250_mhc_plan`: the split pair `dot_part` + `apply` for `S`; the single kernel with the faster projection and Sinkhorn for `M` and `L`), ours warm / cold us:

| kernel | S `T = 2` (split pair) | M `T = 128` (single) | L `T = 4096` (single) | speed-up S / M / L (cold) |
|---|---|---|---|---|
| `d5120` | **10.11 / 10.10** | **19.79 / 19.88** | **313.6 / 315.6** | 5.0x / 2.7x / 1.58x |
| `d5120_rmsnorm_mxfp8` | **11.76 / 11.78** | **21.44 / 21.45** | **325.4 / 326.0** | 4.4x / 2.6x / 1.85x |
| `d5120_rmsnorm_mxfp8_preshuf` | **11.79 / 11.86** | **22.94 / 23.04** | **326.7 / 327.1** | 4.4x / 2.4x / 1.85x |
| `d7168` | **11.09 / 11.10** | **25.35 / 26.66** | **416.2 / 423.6** | 6.2x / 2.8x / 1.82x |
| `d7168_rmsnorm_mxfp8` | **12.91 / 12.90** | **27.12 / 27.97** | **429.2 / 439.7** | 5.4x / 2.7x / 1.81x |
| `d7168_rmsnorm_mxfp8_preshuf` | **13.13 / 13.08** | **28.70 / 28.27** | **430.6 / 442.8** | 5.3x / 2.7x / 1.80x |

Numerically every case passes the same check (0 NaN, 0 out of tolerance; `ws_nan = 0` for the split pair). **What the time was.** The projection loop issued two `b128` loads per `hc_fn` row and waited for them before the
FMA chain of the row: 24 serial memory round trips per step (`T = 2`: dot-part 6.9 -> 3.9 us once the 12 rows of a unit are loaded first), and the 20 Sinkhorn rounds as one row / column after the other cost 3.7 us in
dependent-instruction stalls (2 us with the breadth-first tree: apply 7.9 -> 6.2 us). That alone takes the single kernel from 50.6 to 18.2 us (S), 54.2 to 19.8 us (M) and 438 to 316 us (L). The split pair
(`dot_part` 3.8 + `apply` 6.2 us at `T = 2`) then reads `hc_fn` from 10 .. 14 CTAs per token: 10.1 us (S, 1.8x over the improved single kernel). The crossover is about `T = 100`: `T = 64` split 16.0 us vs single 19.8, `T = 128`
split 21.7 vs single 19.9 (the `dot_part` kernel scales with `T` x 2 MB of L2 traffic: 6.9 / 7.2 / 10.5 / 16.0 us at `T = 2 / 16 / 64 / 128` before the load fix, 3.8 / 4.1 / 9.3 / 14.8 after).
L (`T = 4096`) is bound by streaming the 2 MB `hc_fn` through L2 once per token (8.1 GB in 316 us = 25.6 TB/s); batching several tokens per CTA so that one `hc_fn` load feeds several tokens is the open optimisation there. The RMSNorm
+ MXFP8 fusion costs 8 % (S / M, single kernels; the split pair 16 % at S) and 4 % (L) over the plain mix and saves the separate norm / quantizer launches.

### 8.5 `#21` against the native aiter hyper-connection kernels (MI450, cold, ours / best native)

The native candidates (`g1250_fam_moe_mhc.py`, `aiter_mhc_native`): the HIP `mega_mhc` (`csrc/kernels/mega_mhc_gfx1250.cu`: WMMA multi-token tiles, `bf16` hi / lo `fn` packing, a split-`S` workspace; the `mxfp8` form writes the
quantized norm and the gfx1250 pre-shuffled E8M0 scales, `scale_row_major` the natural ones), the Gluon `mhc_post_pre`, and the PyTorch mix + Triton norm / quantizer. They implement the DELAYED seam (the previous layer's post-mix of
`sublayer_out`, then the pre-mix / Sinkhorn / RMSNorm of the next layer: the same operand traffic and arithmetic as our fused mix), so they are timing points at the identical `(T, 4, D)` shape, not numerical comparisons. The FlyDSL
`flydsl_mega_mhc` supports `gfx950` only (it raises on gfx1250), so there is no FlyDSL reference on this architecture. The HIP modules are JIT-built (`g1250_node_run.sh warm mhc`, 4.5 minutes for the two hidden sizes) outside the GPU lock.

| form | S (`T = 2`) | M (`T = 128`) | L (`T = 4096`) |
|---|---|---|---|
| `hc_sinkhorn_mix_d5120` vs `mega_mhc` | 18.0 vs 5.8 (0.32x) | 19.8 vs 8.1 (0.41x) | 315 vs 49.4 (0.16x) |
| `_d5120_rmsnorm_mxfp8` vs `mega_mhc` (mxfp8) | 19.6 vs 5.9 (0.30x) | 21.2 vs 8.1 (0.38x) | 330 vs 52.9 (0.16x) |
| `_d7168` vs `mega_mhc` | 23.3 vs 6.1 (0.26x) | 26.5 vs 8.8 (0.33x) | 420 vs 67.8 (0.16x) |

**Our fused mix is 3 .. 6x slower than the native kernel, i.e. the 28 .. 49x over the PyTorch composition of section 8.4 is NOT a win over the vendor.** At `L` the native kernel is at the HBM roofline (`h_in` 168 MB read + `h_out` 168 MB written in
49 us); ours streams `hc_fn` through L2 once per token on VALU dot products. The next step (not built here) is the native design: `BM = 16` tokens per CTA with `WmmaKind::Bf16_16x16x32` (`[16 tokens, 4 D] x [32 padded slots, 4 D]^T`,
`hc_fn` loaded 16x less often) and, for `T <= 64`, a split of `4 D` across CTAs with a last-arriver finish (arrival counter in the workspace) in ONE launch instead of `dot_part` + `apply`.

**Sprint 3A re-measurement (hipGraph replay on both sides, unchanged kernels; cold us, ours vs HIP `mega_mhc`):** S (`T = 2`, `d5120`) split pair 9.97 vs 5.75 (**0.58x**), single kernel 17.7 vs 5.82 (0.33x); M (`T = 128`) single 19.6 vs 7.89 (**0.40x**), split pair 20.4 vs 8.46; L
(`T = 4096`) single 316 vs 48.7 (**0.15x**), split pair 445 vs 49.0. The gap is structural, not a tuning knob: the native kernel keeps the 16-token WMMA tile (`hc_fn` read 16x less often), splits `4 D` over CTAs with a workspace protocol in ONE launch (`LAST_SPLIT` /
`DISTRIBUTED`) and streams `h_in` / `h_out` at the HBM roofline (336 MB in 49 us); a VALU projection per token (our kernel) reads `hc_fn` (2 MB) once per token from L2 and is bound there. The `BM = 16` `WmmaKind::Bf16_16x16x32` kernel (the `hc_fn` f32 -> bf16 hi / lo split,
two WMMAs per 32 columns of a 16-token tile, `SPLIT` column parallelism) was NOT built in this sprint: the projection is only the first of its three phases (the Sinkhorn and the stream mix would have to keep up at the roofline too).

**Sprint 4 (CPU-only session: the GPU window closed before the first run).** The WMMA form of section 4.3 is implemented (`hc_sinkhorn_wmma_g1250_hc4_d<D>[_s<SPLIT>][_rmsnorm_mxfp8[_preshuf]]`, 6 splits x 2 widths x 3 forms), planned by the opt-in `dispatch::g1250_mhc_wmma_plan` / `compose::g1250_mhc_wmma`, wired into the harness (`--wmma`) and checked by every host gate;
its S / M / L numbers against HIP `mega_mhc` (5.75 / 7.89 / 48.7 us cold, `d5120`) are **not measured yet**, so the `0.58x / 0.40x / 0.15x` rows above stay the status of the dispatched kernels.

### 8.6 Sprint 5 (CPU-only session, GPU window closed): the 1-wave gate and the multi-CTA sort (`#14`, `#15`)

**Status: built and host-verified when written; the silicon results are in 8.7.** Every number below that is not an instruction / register count was a prediction; the dispatch rules (`g1250_moe_gate_kernel`, `g1250_moe_plan_ex`) were unchanged
and keep the hardware-proven kernels. The opt-in plans are `dispatch::g1250_moe_gate_fast_plan` / `dispatch::g1250_moe_sort_mcta_plan`, the harness flags `--fast-gate` / `--mcta-sort`.

**Why the sigmoid gate is 2 .. 3x behind aiter (a correction of the first hypothesis).** The dispatched `moe_fused_gate_g1250_sigmoid_e256_g8_tg4_k8` already runs on DPP groups with no LDS and no barrier; what it costs is the
dependent VALU chain of one wave: 8 lanes per row, 32 experts per lane (32 sigmoids, 32-element in-lane scans), 4 exclusion rounds and 8 selection rounds with three group all-reduces each: 3558 instructions and 128 VGPRs per wave.
aiter's `moe_fused_gate.cu` has the same structure (`THREADS_PER_ROW` = the group count = 8, 4 rows per warp, iterative selection with argmax / argmin reductions, scores kept in registers; no bitonic network, no
bf16 packing trick), so there is no trick to copy: the lever is the chain length and the wave count.

**`moe_fused_gate_g1250_e256_g8_k8_1w[_sigmoid][_r8]`** (`amdgpu_stage::g1250_moe`: `GateCfg::fast_1w`, `GateCtx::new_1w`, `moe_gate1w_{group_mask,topk,store}_stage`; the load and score stages are the existing ones with 32 lanes per row).
`E = 256`, 8 groups of 32 experts, `TG = 4`, `K = 8`; default = the `sqrt(softplus)` score with the group-limited selection, `_sigmoid` = the DSv3 `noaux_tc` score; `_r8` = 8 waves = 8 rows per CTA (`ceil(M / 8)` CTAs: 1 at
`M = 4`, 16 at 128, 512 at 4096), without it 1 wave = 1 row per CTA. Same ABI as the non-dual gate (scores @0, bias @8, weights @16, ids @24, `M` @32, `routed_scale` @36).
* Lane `l` holds the experts `8 l .. 8 l + 7`: ONE `b128` of the logits and ONE of the bias; the quad `g = l / 4` is the group `g`. Scores and `bi = s + bias` in registers.
* Group score: the lane's two largest (4 pair sorts + 3 top-2 merges: 20 VALU ops, depth 9), then TWO `quad_perm` DPP exchanges (`[1,0,3,2]`, `[2,3,0,1]`: `new = top2(own, partner)`, which is exact for a multiset) give every lane of
  the quad the group's two largest: no LDS, no traffic between quads. The `8 - TG` lowest groups (lowest score, lowest group index first on ties: the reference and the dispatched kernel) are excluded in 4 rounds of
  `min` all-reduces over the 8 quads (`amdgpu_tile::tileop::quad_allreduce_w32`: `row_xmask` 4, `row_xmask` 8, `v_permlane_xor_b32` 16: 3 VALU ops).
* Selection: 8 rounds; each: the lane's largest and its lowest index (a tournament, depth 9), a `max` all-reduce over the wave (`quad_perm` x2, `row_ror` 4 / 8, `v_permlane_xor_b32` 16: 5 ops), the `min` all-reduce of the expert index
  among the lanes that hold the maximum (lowest index on ties: EXACT, where a packed `(biased, index)` u32 key would round the score), the owner lane clears its element and keeps its own score `s`; no third all-reduce per round.
* Store: ONE add all-reduce of the owners' scores gives `sum(s)`; `w = routed_scale s / max(sum, 1e-20)`; the owner lane of entry `r` stores `(weight, id)` at `[row, r]` (other lanes and rows `>= M` are masked past the descriptor).
* Measured by the compiler, not the hardware: **1187 .. 1234 instructions and 64 VGPRs per wave (3558 / 128 for the dispatched sigmoid kernel), 0 LDS bytes, 0 barriers, 0 `ds_permute` / `ds_bpermute`, 0 spills**.
* CPU model `tools/mi450/g1250_model_gate.py` (numpy, no torch): the LANE program on 32 simulated lanes with the DPP permutations (`l ^ 1`, `l ^ 2`, `l ^ 4`, `l ^ 8`, `l ^ 16`) against the `g1250_fam_moe_mhc.py` reference (`gate_ref`): ids exact,
  weights within 2e-5, on random, heavily tied, equal-group-score, all-equal, NaN-logit and one-dominant-group rows, both score functions.

**`moe_sorting_g1250_e<E>_k<K>_m<BM>_mcta[<N>]`** (`amdgpu_kernels::moe::mcta`, `amdgpu_stage::g1250_moe::xcta_arrive_wait[_at]`). The one-CTA sort writes every id, weight and padding slot from 1024 threads (45 us at `M = 4096`: the 24576
scattered stores of one CTA). Here `N` (a power of two, default 32; the plan picks the largest power of two `<= (M K + E BM) / 1024`, at most 64, none below 8192 work: S stays on the one-CTA sort) co-resident CTAs split the work. Same outputs
as the one-CTA sort (per-expert multiset order), ABI = the one-CTA sort's + `ws` @64 (u32 `[N, E]`, any contents) + `ctr` @72 (u32 `[32]`, ZEROED ONCE AT ALLOCATION, NEVER RESET: every launch adds exactly `N` to word 0).
1. CTA `c` counts the pairs `[c chunk, (c + 1) chunk)`, `chunk = ceil(M K / N)`, into the LDS histogram and publishes it as `ws[c, e]` (device-scope `SC1` stores).
2. `fence_release`, barrier, ONE arrival barrier over the `N` CTAs (ticket on the counter, target = the end of the ticket's generation `(ticket & ~(N - 1)) + N`, polls with atomic adds of zero, bounded by `XCTA_SPIN_MAX = 20000`: a launch whose
   CTAs are not all resident ends in a WRONG RESULT, not a hung device; the counter is then misaligned for every later launch, so a rendezvous kernel is never smoke-launched with a single CTA), barrier, `fence_acquire`: the same protocol as
   `mhc_wmma_sync_stage`, trusted region `ws` in the ledger (`buf_trust`).
3. Every CTA reads the `N x E` counts (all loads in flight): `total[e] = sum_p ws[p, e]` (the padded wave32 DPP scan, identical in every CTA), `before[e] = sum_{p < c} ws[p, e]`; the cursor of expert `e` in CTA `c` is `expert_start[e] + before[e]`: the CTAs scatter their
   slices into disjoint contiguous ranges in parallel (LDS-atomic arrival order inside a CTA).
4. The padding sentinels, the tail slots and `sorted_expert_ids` are split over all `N 1024` threads (global thread id = `1024 c + tid`); CTA 0 writes `tile_start` and `num_valid_ids`.
* Host contract: grid `N`, all `N` CTAs resident at once (`N <= 256` WGPs, one CTA per WGP: 16.8 KB of LDS, 1024 threads), one launch at a time per `ctr`.
* Compiler report: `E = 384, K = 6, BM = 64, N = 16`: 858 instructions, 48 VGPRs, 16768 LDS bytes, 14 barrier instructions (the one-CTA sort: 669 / 48 / 12672 / 10), 0 spills, 0 `ds_permute`.
* CPU model `tools/mi450/g1250_model_sort.py` (numpy): the THREAD program (per-CTA counts, `ws`, totals, `before`, cursors, padding / tail / `sorted_expert_ids` over the global thread ids, CTA 0's outputs, the scatter in a random arrival
  order) against the one-CTA reference: 480 configurations (`E` 8 .. 512, `K` 1 .. 8, `BM` 16 .. 128, `N` 2 .. 64, `M` 1 .. 300, skewed / empty-expert / out-of-range-id routings), every output position written exactly once, multisets, weights, expert ids, `tile_start`, `num_valid_ids` equal.
* Checks: `g1250_moe_mhc_compose` (canonical names, `llvm-mc` encodings, clang `.text`, Lean 4 on one kernel of each form, signature instructions: `buffer_atomic_add_u32` + `scope:SCOPE_DEV` + `global_wb` / `global_inv`, EVERY arrival atomic of the WMMA mHC and multi-CTA sort kernels carries `th:TH_ATOMIC_RETURN scope:SCOPE_DEV`, no `ds_permute`; `gfx1250_encoder`: the returning device-scope buffer atomic against `llvm-mc`) and
  `dispatch::g1250_moe_sort_mcta_plan` / `g1250_moe_gate_fast_plan` (names, grids, workspace bytes; the dispatched plan is unchanged).
* **First silicon run (tomorrow), in this order:** `g1250_run.py <dir> moe_gate --case T --fast-gate`, `moe_sort_scatter --case T --mcta-sort` (4 CTAs, M = 5: the rendezvous itself), then `S / M / L --time`.

### 8.7 Sprint 1 (MI450 silicon): the opt-in kernels measured, the 4-rows-per-wave gate, the dispatch of `#14`

Every opt-in kernel of 8.5 / 8.6 was run on silicon for the first time (`g1250_run.py <dir> moe_gate | moe_sort_scatter | mhc | moe_grouped`, the `T` smoke first, then S / M / L; cold microseconds, ours / the vendor's best native kernel, vendor =
aiter's HIP `moe_fused_gate`, `moe_sorting`, `mega_mhc`; `fused_moe` with its FlyDSL grouped GEMMs for `#16 / #17`). All of them passed their numerical checks (0 NaN, 0 out of tolerance). The harness needed three fixes, none of a kernel: kernarg
packing ignored operands that exist only in the reference (the f32 `fn` next to the prepacked `fnp`) and rejected the alignment-pad words of a kernarg layout; and the aiter / FlyDSL `fused_moe` baseline was built for the gfx950 weight layout (the gfx1250
path requires the gate / up row-interleaved weights, the WMMA tile shuffle, `n32k4` scales and `gate_mode = interleave`).

**`#14` expert gate: promoted to the default (`dispatch::g1250_moe_gate_kernel_m`).** The 1-wave kernels of 8.6 are correct and, with `R_CTA` 4 (`_r4`, any of 2 / 4 / 8 / 16 / 32 is now accepted), beat aiter up to `M` = 512 (S 2.0 vs 2.2, M 2.4 vs 2.5 - 3.0,
`M` = 256 2.1 vs 2.6, 512 2.2 vs 2.8) but cost about 1100 VALU instructions per ROW: from `M` = 1024 four waves per SIMD queue (3.2 vs 2.8 at 1024, 4.2 vs 3.0 at 2048, 7.8 at 4096). The compiler report of the dispatched 8-lane kernel
(3491 instructions per wave, a dependent select chain of 32 experts per round, 6.2 us at S) said the same from the other side. The new
`moe_fused_gate_g1250_e256_g8_k8_4r[_sigmoid][_w<N>]` (`GateCtx::new_4r`, `moe_gate4r_{group_mask,topk,store}_stage`; `N` waves per CTA, 1 / 2 / 4 / 8) is the aiter layout (8 lanes per row, one group of 32 experts per lane, 4 rows per wave32) with a different
instruction mix, 1244 VALU instructions per wave for 4 rows (`_w4`):
* the group score is a TREE of (largest, second) merges (16 pair sorts + 15 merges: no 32-deep chain), the exclusion rounds are the `group_allreduce_w` DPP all-reduces over the 8 lanes of the row (`quad_perm` x2 + `row_half_mirror`);
* the selection keys are an order-preserving signed integer of the selection score with its low 8 bits replaced by `255 - expert` (`v_bfi_b32`): keys are unique, the larger key is the higher score and the lower expert wins a tie, so a round is ONE
  all-reduce (`v_max_i32` DPP) of a 3-input-maximum TREE (`v_max3_i32`), with no index search, no election and no per-element select of the weight. The price is a RELATIVE SCORE RESOLUTION OF 2^-15 in the final top-K (the group scores stay exact
  f32): two selection scores closer than that may swap places (the harness checks the chosen scores against the K-th within 2e-3; `exact_ids` is 99.90 % at `M` = 4096 on random bf16 data, 0 bad rows, weights within 4e-7);
* rounds after the first do NOT clear the selected key: the next maximum is the nearest key BELOW the previous winner, `min` over `(cap - 1 + 2^31) - key` (one subtract per key, `v_min3_i32` tree; as a signed number it orders like the unsigned difference
  `cap - 1 - key`, which wraps past every valid difference for the keys above `cap`), instead of a compare + select per key and round (about 250 instructions);
* the selected experts' `s` (the weight basis, EXACT) come from the wave's private LDS region (`LdsPlan::private`, declared slices: 8 `ds_store_b128` of the lane's 32 `s` values once, one `ds_load_b32` per round by expert id, no barrier: a wave only reads its own slice);
* the sigmoid score keeps a NaN logit at 0 with one `v_max_f32` (the non-NaN operand wins) instead of a compare + select (the sqrt form keeps the select); one store of `(weight, id)` per lane.

| `#14` sigmoid `E` 256, `K` 8 (cold us) | S (`M` 4) | M (128) | 512 | 1024 | 2048 | L (4096) |
|---|---|---|---|---|---|---|
| aiter `moe_fused_gate` | 2.2 | 2.5 | 2.8 | 2.7 | 2.7 | 3.5 |
| dispatched before (`..sigmoid_e256_g8_tg4_k8`) | 6.2 | 6.3 | | | | 7.2 |
| `..1w_sigmoid_r4` | 2.0 (1.10x) | 2.4 (1.04x .. 1.06x) | 2.2 (1.28x) | 3.2 | 4.2 | 7.8 |
| `..4r_sigmoid_w4` | 2.4 | 2.6 | 2.7 (1.03x) | 2.7 (1.01x) | 2.8 (0.94x) | 3.0 - 3.2 (**1.09x .. 1.15x**) |

`g1250_moe_gate_kernel_m(m, ..)` (and the `moe_gate.g1250` graph rule, which knows `M` from the shape) picks `_1w_sigmoid_r4` for `M <= G1250_GATE_1W_MAX_M` (512) and `_4r_sigmoid_w4` above; the sqrt-softplus gates (no aiter kernel) and the other sigmoid shapes keep
the shape-independent kernels. Larger CTAs of the 1-wave form do not help (`r8` 2.9 at S, `r16` 5.0, `r32` 9.1: the waves of a CTA queue on the 4 SIMDs of one WGP; the one-wave-per-CTA launch rate costs as much at `M` = 4096).

**`#15` sort: the co-resident multi-CTA kernel (`_mcta`) is correct on silicon and still slower than aiter at M and L (it stays opt-in); the exchange-free `_x<N>` sort of section 8.9 replaced it as the default.** `moe_sorting_g1250_e384_k6_m<BM>_mcta<N>`: the 4-CTA smoke shape (`M` = 5) 11.1 .. 14.5 us (the one-CTA sort, 7.2 vs aiter 8.5 at S, stays the default there), M (`BM` 64) `N` = 4 / 8 / 16: 12.6 / 11.8 / 12.1 vs aiter 5.6 (0.49x),
L (`BM` 128) `N` = 8 / 16 / 32 / 64: 25.9 / 22.3 / 22.5 / 29.2 vs 15.6 (best 0.70x; the one-CTA sort 46). The rendezvous itself costs about 10 us at every `N`: replacing the atomic-add-of-zero poll by an `SC1` load plus `s_sleep` changed nothing (12.1 / 29.4 before, the same
after), so the arrival storm is not the cost; the latency of publish, fence, ticket, poll, acquire and `N x E` count reads in series is.

**`#21` mHC WMMA: correct on silicon (`d5120`, `d7168`, base / `_rmsnorm_mxfp8` / `_preshuf`, 0 NaN, 0 out of tolerance, every `ws` slot written), 0.14x .. 0.45x of HIP `mega_mhc`, so still opt-in.** Cold us, ours / `mega_mhc`: S (`T` = 2) `d5120` 14.2 / 5.8, rmsnorm 23.5 / 6.0,
`d7168` 14.4 / 6.4; M (`T` = 128) 28.3 / 8.0, rmsnorm 48.7 / 8.4; L (`T` = 4096) 328 / 44.4, rmsnorm 296 / 58, `d7168` 448 / 59.9. `flydsl_mega_mhc` does not run on gfx1250 (`supports ('gfx950',)`). What the sweeps show: `SPLIT` at S (`d5120`, us) 1: 52.8, 2: 29.7,
4: 17.5, 8: 13.4, 16: 12.3, 32: 14.2 (a per-CTA streaming time of about `53 us / SPLIT`, i.e. one CTA streams `fnp` at about 40 GB/s, plus a fixed 9 us of synchronisation and dependent latency), at M 4: 28.1, 8: 21.0, 16: 21.2, 32: 28.4 (so 8 is the best split at
`T` = 128, the dispatch rule `tiles x SPLIT <= WGPs / 2` is too wide). The same cold time with the arrival poll replaced by an `SC1` load plus `s_sleep` (S 14.2, M 28.5) rules the atomic poll out as the cost. At L the kernel reads `h_in` twice (the
dataflow needs the coefficients of the whole row before the mix), with 16 lanes of a wave on 16 different token rows 40 KB apart (the B operand layout), for 0.5 TB/s of the 7.6 TB/s that `mega_mhc` reaches with its single delayed-seam pass; the open work
is the coalesced LDS-staged tile (TDM `[16, KC]`, WMMA operands from LDS, coalesced `h_out` stores).

**(Superseded by section 8.10: the dtype of this baseline was wrong, the gaps below are the state BEFORE the pre-shuffled kernels.) `#16` / `#17` grouped GEMMs against FlyDSL: far behind (the grouped kernels stay the default; FlyDSL is only the timing reference).** `fused_moe` on the same FP4 expert weights with its FlyDSL grouped GEMMs (the gfx1250 path:
GUGU weights, `gate_mode = interleave`; NOT fp8 activations: `aiter.fused_moe.resolve_activation_dtype` returns FP4 activations (`a4w4`) on gfx1250 unless `AITER_FORCE_A8W4=1`, see 8.10) takes S 43, M 74, L 387 us for the layer; its stage times are quant 40 / `gemm1` 226 / `gemm2` 124 us at L. Ours, layer chain cold: `a8w4` 93 / 269 / 1318 us (0.46x / 0.28x / 0.29x), `a4w4`
51 / 142 / 718 (0.84x / 0.52x / 0.55x; the FlyDSL reference is the same fp8-activation call). Option sweeps of the stage-1 kernel at L (us, `a8w4` / `a4w4`): default 845 / 355, `_r3` (3-slot ring, relaxed waits) 852 / 360, `_r3_la` 848 / 354, `_la` 843 / 373, `_co` 844 / 378
(`MxGemmCfg::{slots, relax, ldahead, coop}` through the `_r3` / `_la` / `_co` name suffixes of `grouped_moe_stage*`); `bm` 64 is 1.5x slower than 128 (1270 / 645). None of the ring knobs moves it: the gap to FlyDSL (3.8x at stage 1) is not the pipeline depth.

### 8.8 `#21` session on MI450 silicon: the exchange fixes, and the delayed seam against `mega_mhc` on identical operands (cold us, ours / vendor; min over three paired runs on a shared node)

**Non-delayed WMMA form (4.3), three changes, same results (0 NaN, 0 out of tolerance):** the `ws` partial loads of the split exchange and of the norm statistic were issued one at a time (`load; s_wait_loadcnt 0` x `SPLIT / 2`, then x `SPLIT` again for the norm): they are now ALL issued before the first add; the exchange uses `fence_release_lite` / `fence_acquire_lite` (the partials are device-scope `SC1` stores and loads: `global_wb` / `global_inv` flushed the L2 for nothing);
the cold times moved S (`d5120`, base) 14.0 -> 7.3, rmsnorm_mxfp8 23.4 -> 10.7; M (`T = 128`) 28.5 -> 8.8 (base), 48.7 -> 13.9 (rmsnorm); L is unchanged (324 / 294 vs 45 / 58 us: two passes over `h_in`, 16 lanes on 16 token rows 40 KB apart). Still below the vendor (S 0.77x .. 0.54x, M 0.92x .. 0.56x, L 0.14x .. 0.20x): the opt-in plan stays.

**Delayed form (4.4), numerics:** `h_out` bit-identical to `mega_mhc` (100.00 %), `norm` bit-identical, `next_pre` / `post_out` / `comb_out` within 1e-7 (L: 1.2e-4 for the f32 reference), the MXFP8 codes / scales within the fuzzy check of `check_mx_fuzzy` (0 scales off by 2, at most 1 off by 1 in 900 K), T = 1, 37 (a partial last tile), S, M and L, both widths, base and both MXFP8 forms.

| `hc_mega_wmma_g1250_hc4_d<D>` | S (`T` = 2, `SPLIT` 32) | M (`T` = 128, `SPLIT` 32) | L (`T` = 4096, `SPLIT` 1) |
|---|---|---|---|
| `d5120` | 8.2 vs 5.8 (0.70x) | 9.6 vs 7.9 (0.82x) | 74.2 vs 46.8 (0.63x) |
| `d5120_rmsnorm_mxfp8[_preshuf]` | 8.4 .. 8.5 vs 5.7 .. 5.8 (0.68x) | 9.9 .. 10.0 vs 7.7 .. 7.8 (0.77x) | 80.5 .. 82.2 vs 57.2 .. 57.6 (0.70x .. 0.72x) |
| `d7168` | 8.3 vs 6.0 (0.72x) | 9.2 vs 8.5 (0.92x) | one-input-slot form: 108.7 vs 64.2 (0.59x), section 8.8.1 |
| `d7168_rmsnorm_mxfp8[_preshuf]` | 8.6 vs 6.0 .. 6.2 (0.70x) | 9.5 vs 8.5 .. 8.7 (0.89x .. 0.91x) | no kernel on silicon yet (same) |

**Not promoted: no shape beats the vendor kernel.** What the silicon measurements established (per-wave `s_get_shader_cycles` stamps at the stage boundaries and ablations of the loop, none of it shipped):
* S: the stages are serial and each costs 1.5 .. 4 K cycles: loop 4 K, reduce 2.4 K, exchange 4.4 K, gates 2.5 K, norm 1.5 K (the norm was 5.4 K with one wave doing 16 rows; it is now a wave per row pair). The vendor overlaps them; ours is `~ 8.2 us` against its `5.8`.
* L: the loop is 80 % of the time (104 K of 130 K cycles; reduce 8 % including the wave skew, norm 8 %, gates 2 %). Replacing the register-fragment prefetch by the tensor data mover ring (no data VGPRs, no loop-carried copies, separate counters) changed nothing (75 us before and after); batching `h_in` into one 64-row tile changed nothing; `v_pk_fma_f32` pairs, `scalarize2`, `msbgroup`, `mode2` changed nothing measurable.
  The loop with no stores and no WMMA is ~65 % of the full loop, the stores add ~12 us and the `fn` loads + WMMAs ~12 us, NOT overlapped: the kernel is neither memory-bound (the vendor does the same 418 MB in 44 us) nor VALU-bound at the instruction counts (~550 VALU per 32-column chunk, 480 -> 400 VGPRs, `s_set_vgpr_msb` windows above 256 VGPRs), it is the per-wave serialisation of load wait -> VALU -> store -> `fn` / WMMA with 2 waves per SIMD.
* The first candidate for the next sprint is a kernel under 256 VGPRs (no VGPR window switches, 4 waves per SIMD) and one with the collapse spilled to global memory for `D = 7168` at L; the S stages overlap (gates and norm on disjoint waves) is the second. (Built since: `_v256` and the one-input-slot `D = 7168` L form, 4.4.1; the collapse stays in the LDS: no global spill; measured in 8.8.1: correct, not faster than the vendor kernel.)

#### 8.8.1 Sprint E1 (MI450 silicon, idle node): `_v256`, the one-input-slot `d7168` L form and the split sweep against `mega_mhc` (cold us, ours / HIP `mega_mhc`)

Correctness: `T` (`T = 1` and `37`, `d5120`, base + `_rmsnorm_mxfp8` + `_preshuf`, shipped form and `_v256`): 12 of 12 pass with 0 NaN and 0 out of tolerance (`h_out`, `norm`, `next_pre`, `post_out`, `comb_out`, the MXFP8 codes and scales); `S`, `M` and `L` (both widths, all three forms, shipped and `_v256`): every case passes (the `_v256` kernels run at 256 / 240 / 208 VGPRs and 0 `s_set_vgpr_msb`, 8 waves per workgroup).

| case | shipped form | `_v256` | vendor | best ratio |
|---|---|---|---|---|
| `S` `T = 2`, `d5120` base / `rmsnorm` / `preshuf` | 8.20 / 8.61 / 8.65 | **8.08 / 8.37 / 8.46** (warm 7.91 / 7.88 / 7.88) | 5.5 / 5.7 / 5.9 | 0.68x |
| `S` `T = 2`, `d7168` base | 8.45 | 8.18 | 6.3 | 0.77x |
| `M` `T = 128`, `d5120` base / `rmsnorm` | 9.48 / 10.42 | 9.87 / 9.73 (warm 8.87 / 9.23) | 8.0 / 7.9 | 0.80x .. 0.83x |
| `M` `T = 128`, `d7168` base / `rmsnorm` | 10.54 / 11.23 | 10.64 / 11.41 | 9.0 / 9.0 | 0.84x |
| `L` `T = 4096`, `d5120` base / `rmsnorm` / `preshuf` | 78.3 / 84.9 / 86.0 | 81.5 / 86.1 / 87.4 | 46.9 / 60.0 / 58.7 | 0.58x .. 0.71x |
| `L` `T = 4096`, `d7168` (one input slot per wave) base / `rmsnorm` / `preshuf` | 108.7 / 116.0 / 117.8 | 110.3 / 116.6 / 118.3 | 64.2 / 83.1 / 82.1 | 0.58x .. 0.72x |

* `_v256` is 0.1 .. 0.5 us (1 .. 6 %) faster at `S` (`d5120`, consistent over `T = 1`, `2`, `37`), equal within the run-to-run variation at `M`, and 1 .. 3 us SLOWER at `L` (`SPLIT = 1`: the 311 / 326 KB of LDS keep one workgroup per WGP, so the freed registers buy no occupancy and the exposed `fn` latency costs). No variant reaches the vendor kernel: the delayed seam stays opt-in (`g1250_mhc_mega_kernel_opt`).
* The one-input-slot `d7168` L kernel (325,888 B of LDS) runs correctly on silicon (0 NaN, 0 out of tolerance, vendor bit-for-bit `h_out`).
* Split sweep (`--wsplit`): `SPLIT = 32` is the best at `S` and `M` for every form (`d5120` `S` base: 8.2 at 32, 9.9 at 16; `_v256` 8.1 / 8.8; `d7168` `S` 8.5 / 10.1 / 13.7 at 32 / 16 / 8, `_v256` 8.2 / 9.4 / 11.6; `M` `d7168` 10.5 / 10.8 / 14.1): fewer, longer column loops lose more than the smaller exchange saves. (`d5120` has no `SPLIT = 8` kernel: its loop count is odd.)
* The `S` stage budget (loop 4 K, reduce 2.4 K, exchange 4.4 K, gates 2.5 K, norm 1.5 K cycles) bounds what overlapping the Sinkhorn gates with the norm can gain (both follow the exchange and are independent) to at most 1.5 K cycles (about 0.7 us) of the 2.5 us gap to the vendor kernel: not built.

Harness: `--mega` (add `--v256` to run every case also with the low-register form; `mhc_mega_case`: torch reference of the delayed operator + `mega_mhc` on the same operands; the reference's host GEMM is f64: the GPU GEMMs of the torch build drifted run to run on the loaded node while the two kernels agreed to 1e-7), `--wsplit`. Host gates: `g1250_moe_mhc_compose` (every valid name of both families compiles, verifies, assembles; the mega signature: `tensor_load_to_lds`, `v_pk_fma_f32`, `v_wmma_f32_16x16x32_bf16`, DPP, device-scope atomics, no `ds_permute`), `stage_registry`, `dispatch` / `compose` unit tests.


### 8.9 `#15` the exchange-free multi-CTA sort `moe_sorting_g1250_e<E>_k<K>_m<BM>_x<N>` (default from `M K + E BM >= 512` since 8.10; 4096 when measured)

`amdgpu_kernels::moe::sort2`. What was measured on the way (MI450 silicon, E = 384, K = 6, cold hipGraph replay, vs aiter `moe_sorting` 8.6 / 5.9 / 15.7 us at S / M / L):

* **A zero-spin TWO-kernel sort** (`count`: every CTA counts its slice into `ws[c, e]` and pre-fills the sentinels / `E` tiles; `emit`: every CTA reads the `N x E` counts, scans, scatters its slice; one graph, no spin, no fence) is correct (0 wrong rows) but
  cannot win: each kernel is a launch + a dependent global round trip (`count` 1.9 us, `emit` 3.7 .. 4.6 us, a 2nd graph node 0.6 us): M 6.3 us (0.93x of aiter at best `N`), 7.1 / 7.7 us with the padding loops left in `emit`. Moving the padding loops
  and the `sorted_expert_ids` binary search out of the critical path (pre-fill in `count`, a wave-DPP-max loop in `emit`) took `emit` 5.8 -> 3.7 us, but two launches stay ~6.3 us. It was removed again.
* **The no-exchange single launch (`_x<N>`) wins.** The counts exchange of `_mcta` / `count + emit` exists only because every CTA needs the per-expert totals and the counts of the CTAs below it. They are cheap to REPEAT: every CTA counts ALL `M K` pairs into an LDS
  histogram `TOT[e]` (4 LDS atomics per thread at M, 24 at L) and, in the same pass, the pairs before its own slice into `BEF[e]`; the padded prefix scan (wave DPP scan + 32 wave totals, ONE barrier), the cursor `expert start + BEF[e]` and the tile table
  follow with no exchange, so the CTAs of a launch are independent (`N` is any power of two 1 ..= 256, no co-residency, a busy GPU cannot stall them). The id / weight loads of a CTA's own slice are issued BEFORE the counting; the padding slots are written
  slot-parallel (coalesced: scattering them expert-parallel was 3x SLOWER, 14 .. 32 us), the tail slots and unused tiles over all `N 1024` threads, the live tiles by the expert lanes (a wave-uniform loop to the DPP max of the tile counts).
* **Silicon (cold, us, ours vs aiter; all 0 wrong rows: every `T` / `S` / `M` / `L` shape plus `E = 256, K = 8` and `E = 16, K = 2`)**:

| shape | one-CTA `_b<BM>` | `_x<N>` | aiter | aiter / ours |
|---|---|---|---|---|
| S `M = 4`, `BM = 16` | 7.19 | **4.80** (`N` 16; `N` 1: 6.3, 2: 5.4, 4: 5.15, 8: 4.8) | 8.61 | **1.79x** |
| M `M = 128`, `BM = 64` | 10.79 | **5.15** (`N` 32 .. 128: 5.13 .. 5.17; 8: 5.55, 16: 5.31) | 6.03 | **1.17x** |
| L `M = 4096`, `BM = 128` | 46.5 | **11.73** (`N` 256; 128: 12.2, 64: 13.9, 32: 17.2) | 16.09 | **1.37x** |

  `N = pow2 <= (M K + E BM) / 256`, in 2 ..= 256 (`dispatch::g1250_moe_sort_x_ctas`). `E = 256, K = 8, M = 4096`: 14.97 us (aiter 13.6 .. 16.1: a tie); a tiny `E = 16` keeps the one-CTA sort (work `< 4096`). The aiter number includes the zero-fill of its `moe_buf`.


### 8.10 `#16` / `#17` session on MI450 silicon: pre-shuffled weights, K-shuffled scales, 256-K slots and the 1 x 4-wave tiles (MI450 node, cold us, `E_local` 48, `K` 6, `D` 5120, `I` 2304)

**The baseline was a4w4, not a8w4.** `fused_moe` on gfx1250 picks the activation dtype in `resolve_activation_dtype`: FP4 activations (`a4w4`) unless `AITER_FORCE_A8W4=1`. Everything before this section timed our `a8w4` AND our `a4w4` against what is
the FlyDSL `a4w4` call. The harness now times each family against its own dtype (`AITER_FORCE_A8W4` per family; `fly_stage_breakdown` per family). FlyDSL's call is `tile_m 64 x tile_n 256`, `m_warp 1 x n_warp 4` (4 waves, wave tile 64 x 64), `tile_k 128`,
`num_buffers 3`, no cluster, no persistent workers (the defaults of `_grouped_a8w4_tdm_moe`; no CSV row matches `E = 48`); its gemm2 writes the grouped `[rows, D]` bf16 rows and `flydsl_moe_gather_reduce` sums them
(there is NO weighted `pk_add_bf16` combine and NO input-gather fusion: its `quant_a1` is a scatter + quantize into `[contiguous_m, D]` exactly like `moe_quant_scatter`). So the atomic stage 2 (measured again: 19.6 us against 12.0 us at S, 113 against 41 us at M) and the
`[M, D]`-once quantization are not what FlyDSL does; the gap was the kernels. FlyDSL cold, whole layer / its stages (warm us):

| | S `M = 4` | M `M = 128` | L `M = 4096` |
|---|---|---|---|
| FlyDSL `a4w4` layer (cold) | 44.4 .. 45.3 | 75.4 .. 76.1 | 390 .. 420 |
| FlyDSL `a4w4` quant_a1 / gemm1 / gemm2 | 1.7 / 22.0 / 9.4 | 2.6 / 41.5 / 21.0 .. 22.3 | 39.5 / 226 .. 231 / 126 .. 134 |
| FlyDSL `a8w4` layer (cold) | 45.2 .. 45.9 | 79.1 .. 79.8 | 484 .. 508 |
| FlyDSL `a8w4` quant_a1 / gemm1 / gemm2 | 1.5 / 23.8 .. 24.2 / 9.7 .. 10.0 | 3.2 .. 3.3 / 43.6 .. 43.8 / 23.2 .. 23.6 | 46.9 .. 47.7 / 278 .. 294 / 166 .. 170 |
| ours before, `a4w4` / `a8w4` layer | 50.6 / 92 | 142 / 266 | 715 / 1318 |

(The L numbers of FlyDSL vary ~5 % across paired runs on a shared node; outlier runs where both sides slowed together were repeated.)

**What was wrong, in the order it was found (each row measured alone on the stage kernels, cold us):**
1. `a8w4` used `MxGemmKind::MxFp8Fp4` (128 K per slot): a 64-byte B row instead of a 128-byte cacheline-sized row, twice the K slots. The 256-K slot form `_k2` (`MxFp8Fp4K256`, 128-byte rows): stage 1 `BM` 128 L 847 -> 420, M `BM` 64 177 -> 93 us.
   (The claim that the grouped kernels were missing dce / scalar passes was measured: `_dce` changes nothing, the scalar defaults are on for every kernel; the dense `_opt` pipeline `mode2 / zeroc / msbgroup / phicoalesce / reorder scheduler` is worth 4 .. 15 %: a4w4 stage 1 L 395 -> 335.)
2. The weights were streamed as 64 / 128-byte pieces of rows 2560 bytes apart (`B` tile rows) and the E8M0 scales as 4 / 8-byte pieces of rows 160 bytes apart (`SA` / `SB`): the M and S regimes stream the whole `W` (566 + 283 MB) and were at 8 TB/s.
   **`_bps`** (the vendor `shuffle_weight` layout, `MxGemmCfg::bpre`: a tensor row = a 16-row block, 1 KB per 128 K slot contiguous, no LDS pad, the B ring first in the LDS) and **`_ssh`** (the vendor `shuffle_scale_f4` layout `[rows / 32][K / 128][32][4]`,
   `MxGemmCfg::sshuf`: contiguous 128-byte scale tiles; `ScaleLayout::KShuffled` also for the stage-1 quantizer's output scales and `moe_quant_scatter_..._ssh`) bring M stage 1 (`a4w4`) 71.5 -> 65 (`_bps`) -> 49.5 (`_ssh`) -> **40.5** us (`_r3`, `_opt`; FlyDSL gemm1 41.5),
   stage 2 31.4 -> 27.3. `_ssh` needs one atom per slot: `a4w4` runs on the new `MxGemmKind::MxFp4K128` (128 K per slot, 64-byte rows) with it.
3. **`gu_interleave`**: with the gate and up rows block-interleaved (`gu_interleave` in the weights: block `2 j` = gate rows `16 j ..`, block `2 j + 1` = up rows `I + 16 j ..`) the B tile of a CTA is ONE contiguous bpre tile (no `b_up` halves) and
   `moe_swiglu_acc_stage(.., interleaved)` pairs the adjacent accumulator blocks of a wave (this is also aiter's `gate_mode = interleave` idea at 16-row granularity).
4. Tiles: FlyDSL's `tile_m 64 x n_warp 4` is a 1 x 4-wave tile (`_w14`; the old 2 x 4 / 4 x 2 8-wave tiles of `BM` 64 / 128): L stage 1 (a4w4) 279 -> 271.6, stage 2 217 -> 203.8, and with `_n256` (256 output columns per CTA: FlyDSL's `tile_n 256`) 195.5, with `_nt`
   (the scattered `[rows, D]` bf16 stores non-temporal: written once, read once by the combine) **187.8**. `_n256` on the 2 x 2 / 4 x 2-wave tiles is SLOWER (265 / 357 us): 8 N blocks per wave.
5. `moe_quant_scatter`: `_np` (waves whose slot is padding or past the total do nothing; they only feed output rows the stage-2 store drops), `_w<N>` (N waves per row: S 2.5 -> 1.6 us), `_ssh` (the K-shuffled A scales). The exchange-free route sort `_x<N>` from work 512
   (`E` 48: S 4.6, M 4.8 us against the one-CTA sort's 5.8 / 6.0; L 16.2 .. 17.4 us, `E` 48 has more LDS histogram conflicts than `E` 384's 11.7 us).

**What did NOT help (measured, not shipped as default):** the atomic stage 2 (above); deeper rings `_r4 .. _r6` (M stage 1 40.5 -> 54, stage 2 25 -> 46: LDS occupancy), cooperative loads `_co` with deeper rings (the in-flight tensor-op count is not the limit: `_bps_ssh_q4_opt_w14_co_r4` 276 / 218 at L);
the 4-quadrant `_q4` on the 2 x 2 tile (L 279 / 217 against `_w14_r3` 272 / 204); 256 rows per tile; `BM` 128 at L (`a4w4` 295 / 224 us); `_dce` alone. `_co` was a no-op load assignment before this section (the grouped kernels never set `MxGemmBody::act`): it is real now and only valid with `_q4` for `_bps` / `_ssh`.

**Diagnosis of the L gap (stage 2, `_bps_ssh_q4_w4_opt` `BM` 64, a4w4; `K` = 1152 / 2304 / 4608: 215 us at 2304, 346 at 4608):** the main loop is 131 us per 2304 of `K` (FlyDSL's whole gemm2 is 132), the fixed cost of the kernel 84 us; storing every row to row 0 (no HBM
write traffic, `_x1` probe, removed) is 192 us, so 28 us of it is the 251 MB row store and 56 us the per-CTA prologue + epilogue + tail of 19200 CTAs with 4 resident per WGP. Stage 1 (`K` 2560 / 5120 / 7680: 156 / 263 / 379 us): main loop 216 us, fixed 48 us.
The 16 x 16 x 128 FP4 WMMA at 4 cycles needs 2x the LDS operand bandwidth of the vendor 32 x 16 x 128 atom (8 cycles): the dense `tdm_mx` a4w4 kernels are at 0.5x of the `tdm_f4` kernels for the same reason (section 6.9 of the GEMM document). Closing L needs a persistent
tile loop that overlaps the next tile's tensor loads with the epilogue (`FlyDSL persistent_workers`) and the 32 x 16 atom engine of `tdm_f4`; neither exists for the grouped kernels yet.

**Silicon (cold us; ours / FlyDSL of the same activation dtype; ours = the dispatched defaults of `dispatch::g1250_moe_plan_ex`, the layer = sort, scatter, stage 1 `_qfp`, stage 2, `moe_gather_reduce`, one hipGraph):**

| layer | S `M = 4` (`BM` 16) | M `M = 128` (`BM` 32) | L `M = 4096` (`BM` 64) |
|---|---|---|---|
| `a4w4` ours | **43.3 .. 43.5** vs FlyDSL 44.4 .. 45.3 (**1.02 .. 1.05x**) | 77.5 .. 79.7 vs 75.5 .. 76.1 (0.95x .. 0.97x) | 535 .. 539 vs 390 .. 420 (0.73x) |
| `a8w4` ours | **43.4 .. 44.2** vs 45.2 .. 45.9 (**1.03 .. 1.05x**) | 82.3 .. 84.5 vs 79.1 .. 79.8 (0.94x .. 0.96x) | 613 .. 622 vs 484 .. 508 (0.78x) |
| before (`a4w4` / `a8w4`) | 0.88x / 0.50x | 0.54x / 0.30x | 0.56x / 0.37x |
| ours breakdown `a4w4` (sort, scatter, stage 1, stage 2, combine) | 4.7 + 1.7 + 24.4 + 9.2 + 1.2 | 4.9 + 4.2 + 40.8 + 26.6 + 1.9 | 17.3 + 41 + 274 + 185 + 19.9 |
| FlyDSL `a4w4` quant_a1 / gemm1 / gemm2 | 1.7 / 22.0 / 9.4 | 2.7 / 41.5 / 21.0 | 39.5 / 226 .. 231 / 126 .. 134 |

Stage kernels alone (cold us, ours / FlyDSL): S `a4w4` stage 1 24.1 / 22.0, stage 2 8.1 / 9.4; M stage 1 40.5 / 41.5, stage 2 25 .. 27 / 21.0; L stage 1 271 / 227, stage 2 188 / 130. **S beats FlyDSL for both dtypes; M is 3 .. 5 % behind (stage 2: 4 .. 5 us, and the two route kernels the harness
cannot remove); L is 1.3x .. 1.4x behind (the fixed per-CTA cost above).** The task goals S < 42 us, M < 73 us, L < 386 us (the FlyDSL numbers of a quieter node) are NOT met: S 43.3, M 77.5, L 535 us.

**Numerics:** every dispatched kernel and every option form of this section passed the stage checks (`g1250_run.py moe_grouped --case T | S | M | L --stage1 --stage2 --gsuf <suffix>`: 0 NaN, 0 out of tolerance, the quantized outputs through the MX check with the one-exponent tolerance), and the
WHOLE chain of each regime (`--layer --cmp` against `--dump` of the legacy natural-layout chain on the same routing, weights and activations: T, S, M, L x `a4w4` / `a8w4`) is **bit-identical** to the legacy chain (`rel_l2 = 0`, 0 of 20 971 520 outputs different at L: the K loop accumulates the same atoms in the same
order, and the intermediate quantization sees the same f32). The pre-shuffled weights and K-shuffled scales are the host contract of the default kernels (`tools/mi450/g1250_fam_moe_mhc.py`: `gu_interleave`, `shuffle_weight_16x16`, `scale_shuffle`).

**Dispatch (`dispatch::g1250_moe_plan_ex` / `g1250_moe_opts`):** Small (`M <= 16`) `BM` 16, `_bps_opt_r3` (`a8w4`: `_k2_bps_opt_r3`), scatter `_np_w4`; Medium (`17 ..= 256`) `BM` 32, stage 1 `_bps_ssh_opt_r3`, stage 2 `_bps_ssh_opt_w14_r3`, scatter `_ssh_np`; Large `BM` 64, stage 1
`_bps_ssh_opt_w14_r3`, stage 2 `_bps_ssh_opt_w14_r3_n256_nt`, scatter `_ssh_np`; the sort `_x<N>` from work 512. The `fused_moe.g1250` fusion rule allocates the tile-padded workspaces (`rows = ntile BM`) and documents the pre-shuffled weight layout.
Harness: `--layer` runs the dispatched kernels (`--gbm`, `--s1suf`, `--s2suf`, `--scat`, `--sortk`, `--fam` override them; `--noref`, `--breakdown`, `--dump FILE` / `--cmp FILE`); `--stage1 --stage2 --gsuf <suffix> --gbm BM --fam F` the stage kernels;
the contract-allocation bug of the layer harness after the `_x<N>` sort (the sorted-id tensors were `maxp`, not `tiles x BM` bytes) is fixed.

### 8.11 `#15` + `#16` / `#17` Sprint E2 (MI450 silicon): the quantizing scatter fused into the route sort (`moe_sort_quant_scatter_g1250_*`, default)

**Kernel.** `moe_sort_quant_scatter_g1250_e<E>_k<K>_m<BM>_x<N>_{mxfp8,mxfp4}_d<D>[_ssh][_w<W>]` (`moe::sort2::moe_sort_quant_scatter`) is the exchange-free `_x<N>` sort (8.9: every CTA counts every pair, no cross-CTA exchange) with the work of `moe_quant_scatter_g1250_*_np[_ssh]` added to the CTA's own slice of the pairs.
The scatter of the slice already knows the slot `pos` of each of its pairs (the LDS cursor it just took); it also records `pos` in an LDS table `POS` (`FQ_CHUNK` = 1024 words: `M K <= 1024 N`, so `N = 256` serves `M <= 43690` at `K = 6`), then a barrier, then every wave quantizes the activation row of the TOKEN of a pair (`pair / K`) into slot `pos` of `sorted_x` / `sorted_scale`
(the stages of the row library: `row_load_bf16_stage`, `mx_quant_stage`, `mx_store_stage`, `W` waves per row, a CTA of 32 waves quantizes `32 / W` rows per round). The token of a pair is known before the sort starts, so the rows of the first round are loaded ahead of the counting and are in flight during it; later rounds (only when a CTA has more than `32 / W` pairs: `L`) load inside the round loop.
Padding slots are not written (the `_np` semantics: the rows only feed output rows stage 2 drops). ABI: the sort's (`topk_ids` @0 .. `m` @56) + `x` @64 (bf16 `[M, D]`), `sorted_x` @72, `sorted_scale` @80; grid `N`, 1024 threads, 96 VGPRs (`W = 4`, the budget of 8 waves per SIMD is 128), 21 KB of LDS.
`dispatch::g1250_moe_sort_qs_kernel` picks `N = 256`, `W = 4` (`D <= 8192`) / 8 (`D <= 16384`), only where the `_x<N>` sort is the default (work `M K + E BM >= 512`), `M K <= 1024 256` and `D <= 16384`; `G1250MoePlan::fused_sort_qs` carries it and `kernels()` lists it INSTEAD of the sort + scatter pair (the fusion rule
`fused_moe.g1250` then has one step reading `topk_ids`, `topk_weights`, `x` and writing the route tensors and `moe_xq` / `moe_xs`).

**Correctness (host + silicon).** CPU: the verifier (GV-1250 LDS bounds of the `POS` accesses need clamped indices: `min` / `max` before the address), 219 shapes compile (`E` 48 / 384 / 512, `K` 6 / 8, `BM` 16 / 64 / 128, `N` 1 / 256, both MX formats, both scale layouts, `D` 5120 / 7168 / 16384) and every one fits 128 VGPRs (`the_fused_sort_quantizing_scatter_fits_the_register_budget_of_a_1024_thread_cta`).
Silicon (`g1250_run.py moe_sort_scatter T|S|M|L --fused-sqs`, `sqs_case`): the sort outputs against the torch sort (`num_valid_ids`, `tile_start`, `sorted_expert_ids`, the per-expert multiset of `sorted_token_ids`, the weights) AND `sorted_x` / `sorted_scale` BYTE-EXACT against `moe_quant_scatter_g1250_*_np[_ssh]` run on the fused kernel's own sorted ids (the whole tensors are compared: the live rows
are the same bytes, the padding rows keep their fill in both): `T` 16 cases (`E` 48 and 384, `N` 4 and 256, MXFP4 / MXFP8, natural / K-shuffled scales), `S` 2, `M` 2, `L` 2: 0 FAIL, 0 differing bytes of data and of scales. Layer chain `finite` and `nonzero` on S / M / L.

**Timing** (cold us; `--layer`, the whole chain of 5 launches becomes 4; each pair is the unfused / fused chain of the same run, 5 repetitions, spread below 1 us):

| shape | stand-alone | whole layer unfused -> fused | vendor `fused_moe` |
|---|---|---|---|
| `S` (`M` 4, `BM` 16), `a4w4` | fused 5.0 | 44.0 -> **42.0** | 45.5 (1.03x -> **1.09x**) |
| `S`, `a8w4` | | 44.2 -> **42.2** | 46.3 (1.05x -> **1.10x**) |
| `M` (`M` 128, `BM` 32), `a4w4` | sort 4.2 + scatter 2.7 = 6.9 -> fused 7.1 | 82.7 -> **81.0** | 78.4 .. 79.0 (**1.04x** in the run that measured 75.7 fused / 78.7 vendor; the vendor and ours both move 3 % between runs) |
| `M`, `a8w4` | | 86.0 -> **84.1** | 82.3 (0.96x -> 0.98x .. 0.99x) |
| `L` (`M` 4096, `BM` 64), `a8w4` | fused 42.8 | 611 -> **606** | 500 (0.81x -> 0.83x) |

The fused kernel alone (7.1 us at `M`) is not faster than the sort + scatter pair it replaces (6.9 us: the sort is 4.4 .. 4.6 us at every CTA count 8 .. 256, the quantizing phase adds 2.5 us of barrier, LDS read, quantization and the store acknowledgement); what the chain gains is the launch of the second kernel: **1.7 .. 2.0 us** at `S` / `M`, 5 us at `L`.
`N` 64 / 128 / 256 and `W` 2 / 4 / 8 are within the 2 us run-to-run spread of the chain at `M` (`N` 256, `W` 4 or 8 best); `a4w4` `M` is the shape the target of "above 1.01x" named: 1.04x measured, `a8w4` stays below the vendor (its stage 1 / 2 are 2 .. 4 us slower than FlyDSL's, 8.2).
Harness: `--layer` fuses by default where the dispatch does (`--no-fused-sqs`: the pair; `--sqs-n`, `--sqs-w`); `moe_sort_scatter --fused-sqs` runs the checks above.

### 8.12 `#21` Sprint E3 (MI450 silicon): the XCD-local workgroup raster `_xr8` and the mode-2 scheduler options, on the split delayed seam

**What the exchange of a split launch pays for.** The 32 splits of a 16-token tile publish partials through `ws` and wait for each other. The hardware hands the linear workgroup ids `l = y SPLIT + x` out to the 8 XCDs round-robin (`l % 8`), so the 32 splits of one tile land on all 8 XCDs
(separate L2s). `WmmaCtx::new_2d_xcd(.., groups)` (the name suffix `_xr<G>`, `_xr` = `_xr8`) remaps the workgroup to `q = (l % G) (N / G) + l / G` (`N = SPLIT tiles`, tile `q / SPLIT`, split `q % SPLIT`): a bijection of the grid (`wg_bijection`; the tile index is clamped into the
grid so the verifier proves the tile origins inside their tensors; the clamp never fires), the co-resident set of workgroups is unchanged, and at `M` (`T = 128`: 8 tiles x 32 splits = 256 workgroups) the 32 splits of tile `t` run on XCD `t`. Only a power-of-two `G <= SPLIT` is a name.
Moduli `G = 2` / `4` (a tile spread over 2 / 4 XCDs) are WORSE than the hardware order, `G = 8` / `16` (the same XCD set) win: `M` `d5120` `_v256` cold us `G` = 2 10.26, 4 10.74, 8 **8.83**, 16 9.12 (the hardware order 9.8).

**Scheduler options on top** (experiment suffixes after the canonical name, any order, `MegaOpts` in `rows::g1250_mhc`): `_m2` = `mode2` + `ralru` + `msbgroup`, `_xb` = `kd sched_xdl_nostall`, `_sr` = `sched_opts reorder,ldshoist,limit=256`. `g1250_mhc_mega_kernel_opt(.., v256 = true)` returns
`hc_mega_wmma_g1250_hc4_d<D>_s32[..]_xr8_v256_m2_xb_sr` for the 32-way split launches (S / M) and `_v256` otherwise. Silicon (idle node, cold us, ours / HIP `mega_mhc` in the same run; every case: `h_out` bit-identical to the vendor, `next_pre` / `post_out` / `comb_out` within 1e-4, 0 NaN, 0 out of tolerance; `T = 1` and `37` pass for the three forms, `ws` fully written):

| `d5120` | shipped | `_v256` | `_xr8` | `_xr8_v256` | `_xr8_v256_m2_xb_sr` | vendor |
|---|---|---|---|---|---|---|
| S `T = 2` base | 8.20 | 8.08 .. 8.16 | 8.04 .. 8.32 (the splits of the one tile are permuted inside the XCDs: no effect) | - | **6.89** (0.83x) | 5.6 .. 5.75 |
| S `T = 2` `rmsnorm` / `preshuf` | - | - | - | - | **7.17 / 6.99 .. 7.19** | 5.9 |
| M `T = 128` base | 9.43 .. 9.60 | 9.81 .. 9.83 | 9.10 .. 9.23 | 8.79 .. 8.92 | **8.27 .. 8.53** (0.97x .. 1.0x) | 8.1 .. 8.3 |
| M `T = 128` `rmsnorm` / `preshuf` | - | - | - | - | 8.56 .. 8.63 / 8.55 .. 9.02 | 8.2 |
| L `T = 4096` (`SPLIT = 1`) | 78.7 | 81.4 | n/a | - | 78.4 (`_v256_m2_xb_sr`: 272 VGPRs, above the 256 of `_v256`; not dispatched) | 47.1 .. 47.8 |

`d7168`: S 8.47 / 7.75 .. 8.15 (`_v256`) -> **7.11 .. 7.27** (vendor 6.2), M 10.5 -> 9.34 .. 9.63 (vendor 9.13 .. 9.22). Warm, the refined `M` kernel is 7.4 .. 7.6 us against the vendor's 8.05: the remaining ~0.9 us cold penalty (the vendor kernel's is 0.2) is therefore not the exchange; it was not attributed further. **`M` ties the vendor kernel (not the < 7.9 us goal) and `S` / `L` are still 0.83x / 0.60x, so the delayed seam stays opt-in**; the refined forms are 1.15x (`M`) and 1.2x (`S`) faster than the forms that were opt-in before.
The scheduler options do nothing for the single-CTA `L` form (74 .. 80 us for every combination, `_v256` alone 81.4). Harness: `mhc <case> --mega --v256 --xr 8 --msuf _m2_xb_sr`.

### 8.13 `#16` / `#17` Sprint E4 (MI450 silicon): `Cadence::RegStaged` `_rs`, `gfx1250` `32x16x128` FP4 atom `_f4`, `_n256` / `_n512` wide output tiles, and `_xr_a14`

Four root-cause bottlenecks in `tdm_mx` and `moe::g1250::grouped` were resolved:

1. **Precomputed per-slot LDS lane bases + static-slot ring unrolling (`MxGemmBody::bind_slot_bases`, `Pipeline::static_nkv`):** materializes each ring slot's LDS base once before the K-loop so all DS offsets stay `<= 16,224 B` in `offset:u16`, eliminating in-loop `v_add_nc_u32` + `s_wait_alu va_vdst(0)` (`0xf9f`) XDL pipeline drains.
2. **Paired `MATRIX_SCALE_ROW1` scale loads (`MxGemmCfg::scale_row1`):** loads two 16-row scale blocks per `ds_load_b32` (`lanes 0..15` = `ROW0`, `lanes 16..31` = `ROW1`) on `_ssh` tiles, halving `ds_load_b32` count and low-VGPR scale pressure.
3. **`gfx1250` `v_wmma_scale_f32_32x16x128_f4` (`_f4`) + `Cadence::RegStaged` (`_rs`) + shared zero accumulators:** halves `a4w4` WMMA + `ld_scale` count (8-cycle repeat, 2x LDS bandwidth slack), pipelines `slot t+1` `ds_load`s in-place behind `slot t` WMMAs with zero top-of-loop `s_wait_dscnt`, and shares one zero tuple so `BN = 512` / `BM = 128` stay `<= 448` VGPRs (`2` WGs/WGP).
4. **Wide output tiles (`_n256` on Stage 1 = `BN = 512`, `_n512` on Stage 2 = `BN = 512`), `BM = 128` (`>= 256` routes/expert on `a4w4`), `_xr` 8-XCD swizzle, and `any_lane(valid)` dead-wave skip in `moe_gather_reduce` (`20.2 -> 18.3 us`):**

| shape (`E_local = 48, K = 6, D = 5120, I = 2304`) | ours cold us (warm loop) | `aiter` cold us | `FlyDSL` cold us | speedup |
|---|---|---|---|---|
| `S` (`M = 4`), `a4w4` / `a8w4` | **44.09 / 44.54** | 45.27 / 46.01 | 45.09 / 47.22 | **1.03x / 1.03x-1.06x** |
| `M` (`M = 128`), `a4w4` / `a8w4` | **73.26 / 77.87** | 77.33 / 82.81 | 77.30 / 83.72 | **1.06x / 1.06x-1.08x** |
| `L` (`M = 4096`), `a4w4` (`BM = 128`, `_rs_f4`) | **408.11** (`392.98` standalone, `loop = 395.0`, `4.80-4.98 PF`) | 411.52 | 423.77 | **1.01x / 1.04x** |
| `L` (`M = 4096`), `a8w4` (`BM = 64`, `_rs_n256` + `_rs_n512`) | **519.90** (`513.37` standalone, `loop = 494.8`, `3.56-3.60 PF`) | 494.6 .. 505.1 | 516.35 (`518.0` warm) | **0.99x** (`1.05x` warm loop) |

Promoted in `dispatch::g1250_moe_plan_ex` / `g1250_moe_opts_ex` (`0` NaN, `0` out-of-tolerance, Lean 4 `ProtoSafe` + `AsmPathSafe` verified).
