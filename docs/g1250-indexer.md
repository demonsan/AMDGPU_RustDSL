# gfx1250 DSA indexer stage library and its G3 kernel families

The composable stages of a sparse-attention (DSA) indexer in `amdgpu-stage` (`g1250_indexer.rs`), the kernel families `#11` paged MQA logits, `#12` per-row top-K
(+ vocabulary argmax) and `#13` rotate + MX quantization that instantiate them in `amdgpu-kernels` (`topk/g1250.rs`, `topk/g1250/mqa.rs`), the wave32 L2 radix-select
template they share (`templates/select.rs`, `DescScan::scan_find_w32`), and the dispatch / compose / fusion rules of `amdgpu-graph`. Host-side only: everything below is
checked by the compiler's verifiers (IR verify with GV-STAGE and the LDS tile protocol, global / tensor bounds, the G5 hang rules), the in-process encoder against
`llvm-mc` / clang, and the Lean 4 export, and (section 5) every family has been run on MI450 silicon and checked against exact references; the timings are in section 5.

The indexer of one decode step: `rotate_quant` (inverse RoPE + Walsh-Hadamard rotation + MX quantization of the indexer queries) -> `paged_mqa_logits` (the weighted
multi-head scores of every cached key) -> `topk_per_row` (the K best keys per row) -> the sparse MLA decode (docs/g1250-mla-v4.md) over the selected tokens.

## 1. The wave32 radix select (`DescScan::scan_find_w32`)

`DescScan::scan_find` (gfx950, wave64) finishes its in-wave scan with the gfx9-only DPP controls `row_bcast:15` / `row_bcast:31`; it is untouched (every gfx950 golden
hash is unchanged). `scan_find_w32` has the same contract - `(bin, cumulative count before the bin)` of the bin of the 256-bin descending histogram where the
cumulative count reaches `tgt`, the same `SelectVer` bookkeeping, the same `RB` result words - built from wave32 operations only. Bin `255 - t` is owned by thread
`t < 256` = the 8 waves 0 .. 7:

1. the inclusive scan of each 16-lane row: DPP `row_shr:1 / 2 / 4 / 8` (valid on gfx1250);
2. row 0's total (lane 15, `v_readlane_b32`) is added to the lanes 16 .. 31 by a `lane >= 16` select: no `row_bcast`;
3. the wave total (lane 31) of the waves 0 .. 7 goes to the `WT` tile (8 dwords; the waves >= 8 of a 1024-thread CTA write a ninth sink word, so the tile holds 36 bytes), barrier;
4. every thread adds the totals of the waves below its own (7 loads), the owner of the threshold bin publishes `(bin, before)` through `RB`.

All LDS accesses are inside the tile markers (the `gpu_protocol` engine reports no untracked LDS). `scan_find_w32_ex(.., trailing_barrier)` drops the barrier after the result reads for a caller whose next scan is separated from
this one by barriers of its own (the candidate passes of section 2.2.1); `SelectVer::next_hist` opens a histogram version that a kernel fills itself (the reduction of the lane-private histogram).

Cross-lane exchanges INSIDE a wave32 are VALU instructions, never LDS (`ds_bpermute` / a private LDS round trip costs the LDS pipe and a `s_wait_dscnt`): DPP controls for the 16-lane row (`row_shr`, `quad_perm`,
`row_xmask`, `row_ror`, mirrors) and `v_permlane*` across rows. The DSL has all of them as ordinary (non-exact) ops: `Op::Dpp` / `dpp_alu` / `dpp_quad_perm` and `FnBuilder::permlane` with the kinds `P16`, `X16`, `P16Var`,
`X16Var`, `Bcast`, `Up`, `Down`, `Xor` (+ `permlane16_swap`, and the helpers `permlane_xor(x, mask, group)` / `permlane_bcast(x, lane, group)`). A permutation whose every lane has a valid source overwrites its
destination, so the lowering drops the initialising copy of `old` (DPP `quad_perm` / `row_xmask` / mirrors / `row_share` / `dpp8` with all rows and banks enabled, `permlane_xor`, `permlane_bcast`): one VALU instruction per
exchange. `tileop::group_allreduce_w` (and with it `wave_allreduce_w`, the row sums of `g1250_rows`, the mHC / gate / argmax reductions) closes a 32-lane reduction with ONE `v_permlane_xor_b32 d, v, 16, 32` + the
combining instruction (it was `permlane16_swap`, a lane-id compare, a select and the combine); the MQA logits head sum of the unpacked kernels does the same (`add_row_pair`). Checked on MI450 (`g1250_run.py norm / mhc /
moe_gate / moe_sort_scatter / mqa / topk`: 0 failures). The inter-WAVE exchanges (the 8 waves of a norm row, the wave totals of `scan_find_w32`) still go through LDS: that is a different wave.

## 2. Stage library (`amdgpu_stage::g1250_indexer`)

| key | prim | builder | what |
|---|---|---|---|
| `move.mqa_q_load` | M | `mqa_q_stage` | the query row's WMMA A fragments per 16-head tile, the E8M0 Q scales (MXFP4) and the lane's 8 head weights per tile, held in registers for every K page |
| `mma.mqa_logits` | A | `mqa_main_stage` | the main loop (`Cadence::OneWindow`, 2 slots): TDM producer, scoring window, logit store |
| `select.topk_copy_all` | M | `topk_short_stage` | a row of `L <= K` columns returned whole in column order, `-1` after it |
| `select.radix_topk_w32` | S | `topk_radix_stage` | the radix select on 1024 threads = 32 wave32 (4 x 8-bit passes, or 2 for `_fast`) and the emit pass |
| `map.wht32` | E | `wht32_stage` | the orthonormal 32-point Walsh-Hadamard rotation of every MX block |
| `map.widen_bf16` | E | `widen_bf16_stage` | packed bf16 row -> f32 per step |

and, from `g1250_rows`: `move.row_load_g1250`, `reduce.row_sumsq_w` + `map.rms_scale` (optional per-head RMSNorm), `map.rope` (`rope_stage_dir(.., inverse, pack)`: the inverse
rotation by the opposite angle, `pack = 2` for a row of two 128-wide heads), `quant.mx_block32`, `move.mx_store`.

### 2.1 Paged MQA logits (`#11`)

`out[t, k] = sum_h head_w[t, h] * relu(dot(q[t, h, 0..128], K[page_table[t, k / 64], k % 64, 0..128]) * scale)` for `k < ctx_lens[t]`; page size 64 keys, D = 128,
H in 16 / 32 / 64.

* **Operands.** FP8: `q` FP8 `[T, H, 128]`, `k_cache` FP8 `[P, 64, 128]`, per-key f32 scales `k_scale [P, 64]` (the dot product is multiplied by `k_scale[key] * scale`).
  MXFP4: `q` FP4 `[T, H, 64]` bytes + E8M0 `q_scale [T, H, 4]`, `k_cache` FP4 `[P, 64, 64]` + E8M0 `k_scale [P, 64, 4]`; the block-scaled WMMA applies the scales inside the dot
  product, `scale` multiplies the result.
* **Dataflow.** 4 wave32 per CTA. Wave `w` owns the 16 keys `16 w ..` of every page: each wave's tensor-data-mover load brings its 16 key rows (rows padded by 16 bytes: the
  16 rows a wave reads at one K offset fall into different LDS banks) into one of 2 ring slots; the page of tile `t + 1` is staged while tile `t` is scored. `D = Q K^T` per
  16-head tile: the rows of the accumulator are heads, the columns the 16 keys (FP8: two `v_wmma_f32_16x16x64_fp8_fp8`; MXFP4: one `v_wmma_scale_f32_16x16x128_f8f6f4`, FP4 x FP4).
  A lane `(m, g)` holds key `16 w + m` and heads `16 ht + 8 g + r`: `relu(D scale) * w` is accumulated over the 8 rows and the head tiles in registers; the two lane
  halves are added with one `v_permlane16_swap`; the first half stores the finished logit (a coalesced 64-byte row per wave). Keys past the context are not stored (offset
  past the descriptor).
* **Regimes** (`dispatch::g1250_mqa_logits_kernel`):

| name | when | CTA |
|---|---|---|
| `paged_mqa_logits_g1250_<t>_h<H>_d128_s` | every `T`, `ctx >= 512` (the dispatch) | `(token, context chunk)`: `grid.y` chunks of `chunk_pages` pages write the disjoint column tiles `[k0, k0 + 64 chunk_pages)`, so a few tokens fill many WGPs; `dispatch::g1250_mqa_split` cuts the pages into about `32 x WGPs / T` chunks (at least 2 pages each): 32 chunks of 2 pages for `T = 1`, 4096 keys; 128 chunks of 8 pages for `T = 64`, 65536 keys; one chunk (= the base kernel) from `T = 8192` |
| `paged_mqa_logits_g1250_<t>_h<H>_d128` | `ctx < 512` | one CTA per query token streaming all its pages |
| `paged_mqa_logits_g1250_<t>_h<H>_d128_rowgrp` | never selected (a kernel for prefill batches that share a page table) | 16 consecutive query rows per CTA share every K page load; the Q data of each row is read per page from L2 (16 rows of registers do not fit); no context split, so `T / 16` CTAs: on MI450 it is 8x .. 100x slower than `_s` at every `T` (section 5) |

  `<t>` = `fp8` | `mxfp4`. Row-group host contract: the 16 rows share the page table row of the first one, each row has its own `ctx_lens` entry, and the per-row tensors (`q`, `q_scale`,
  `head_w`, `ctx_lens`, `out`) are allocated for a whole number of 16-row groups with `ctx_lens = 0` in the padding rows.
* **ABI** (kernarg byte offsets). FP8: q @0, k_cache @8, k_scale @16, head_w @24, page_table @32, ctx_lens @40, out @48, then i32 `t`, `max_pages`, `stride` (output elements per
  row), f32 `scale`, i32 `chunk_pages` (`_s`). MXFP4: q @0, q_scale @8, k_cache @16, k_scale @24, head_w @32, page_table @40, ctx_lens @48, out @56, then the same scalars.
  Page ids are bounded by the host (`< P`, the declared page count of `k_cache`); a context fits its table row (`ceil(ctx / 64) <= max_pages <= 4096`).

#### 2.1.1 Preshuffled-cache kernel (`paged_mqa_logits_g1250_fp8_preshuf_h<H>_d128[_s]`)

The vendor's gfx1250 indexer (FlyDSL `fp8_paged_mqa_logits`, `aiter/ops/flydsl/kernels/mqa_logits/fp8_paged_mqa_logits_gfx1250.py`) reads a PACKED PRESHUFFLED cache: a page is `64 x 128` FP8 bytes shuffled in groups
of 16 keys (`[kc 0..3][half 0..1][key 0..15][16 B]` per group, so the 16 keys of a WMMA B operand are `4 x 512` contiguous bytes: lane `(n, half)` loads `d = 32 kc + 16 half + [0, 16)` of key `n` with four
`global_load_b128`) followed by the 64 per-key f32 scales (8448 bytes per page). `amdgpu_stage::g1250_indexer::{mqa_pre_q_stage, mqa_pre_main_stage}` run that layout with no tensor data mover, no LDS and no barrier:

* **Operands.** `D[head, key] = Q K^T` with ONE `v_wmma_f32_16x16x128_fp8_fp8` per head tile and 16-key tile (A = the 16 Q bytes `32 kc + 16 g` of head `16 ht + m`, the same d-permutation as the key operand); the lane's 8 accumulator
  rows are the heads `16 ht + 8 g + [0, 8)`, whose weights it holds in registers. `relu(D ks) w` is summed over the 8 rows and the head tiles; because the scale is non-negative (host contract `k_scale >= 0`, `scale >= 0`:
  `relu(D ks) = ks relu(D)`) the per-key factor is applied once per tile, not per element (2 instead of 3 VALU per accumulator element, which took `L` from 56.8 to 44.8 us).
* **Pairs of tiles.** Two tiles' lane-half partials are added with ONE `v_permlane16_swap_b32` (lanes 0 .. 15 end with tile `2 j`, lanes 16 .. 31 with tile `2 j + 1`): one 128-byte store of 32 consecutive logits per pair.
* **Pipeline.** A wave takes the pages `w`, `w + 4`, ... of its CTA's chunk. An iteration is one page: pair 1 is loaded, pair 0 (carried in registers) is scored, the NEXT page's pair 0 is loaded, pair 1 is scored, and only then are
  the carried registers written (the copy waits for the loads, which have the whole pair-1 scoring to land); the page ids are scalar loads (`s_load_b32`) requested two pages ahead (a wait-free carried SGPR).
  (A load wait of the in-order wait planner drains older stores: the stores of an iteration are younger than the loads the next one waits for.)
* **Dispatch.** `dispatch::g1250_mqa_logits_kernel(.., "fp8_preshuf")`, chunk = `ceil(T pages / 1024)` pages clamped to 2 .. 16 (`g1250_mqa_pre_split`: S 2 pages x 8 chunks, M 4 x 64, L 16 x 64).
* **ABI.** q @0 (FP8 `[T, H, 128]`), kv @8 (packed pages, bytes `[P, 8448]`), head_w @16 (f32 `[T, H]`), page_table @24, ctx_lens @32, out @40, then i32 `t`, `max_pages`, `stride`, f32 `scale`, i32 `chunk_pages`.
  The `fp8` / `mxfp4` kernels above keep their unpacked ABI.

### 2.2 Per-row top-K and argmax (`#12`)

* `topk_per_row_g1250_{decode,prefill,plain}_f32_k<K>[_fast]` (K in 1 ..= 2048): the kernarg ABI and the output of `topk/perrow.rs` (decode: logits @0, seq_lens @8, indices @16,
  stride @24, next_n @28, rows @32; prefill: logits @0, row_starts @8, row_ends @16, indices @24, stride @32, rows @36; plain: logits @0, indices @8, len @16, stride @20, rows @24),
  one CTA of 1024 threads = 32 wave32 per row. A row of `L <= K` columns is copied whole (column order, `-1` after it); otherwise the radix select finds the K-th largest key `T`
  and `rem` = the elements equal to `T` that are needed, and the emit pass writes every element `> T` (LDS counter) and the first `rem` equal ones (an arbitrary subset: ties are
  taken lowest-slot-first).
* The base form is the exact order-preserving 32-bit select: 4 passes of 8 bits, `ctx` up to `2^26`. **Rows of more than 8192 columns run it as an exact LDS candidate compaction** (section 2.2.1): the row is read from
  global memory twice instead of five times, the result is bit-identical. **`_fast`** (Small `ctx <= 4096`, `S` is declared `<= 4096`) runs 2 passes (bits 31 ..
  24 and 23 .. 16): the key is the bf16-quantized float, elements that differ only below bit 16 tie and the tie is broken lowest-slot-first - half the histogram passes
  (`dispatch::g1250_topk_per_row_kernel` picked it for `ctx <= 4096`; it is still a valid name, but the dispatch now picks the exact register-resident form `_reg<E>` of section 2.2.2 up to 16384 columns).
#### 2.2.2 Register-resident exact select (`topk_per_row_g1250_*_f32_k<K>_reg<E>[x<T>]`, rows of at most `T E` columns)

`amdgpu_stage::g1250_indexer::topk_reg_stage`: `E` keys per thread of `T` threads (default 1024; `_reg2` = 2048 columns, `_reg16` = 16384, `_reg8x256`, `_reg32x512` ...), the row is read from memory ONCE
(`E` coalesced `b32` loads, issued before anything else), the keys stay in VGPRs through THREE radix passes of 11 + 11 + 10 bits (`REG_DIGITS`; it was four 8-bit passes). Every pass has its OWN LDS histogram tile
(2048 bins + 32 sink words; all three plus the result words and the emit counters are zeroed while the loads are in flight: no clear barrier), the elements add themselves with `ds_add_u32` (a masked /
non-candidate element goes to one of 32 sink words), ONE barrier makes the histogram complete, then ONE wave scans the bins in two levels (level 1: lane `l` owns the `nb / 32` bins `nb - per (l + 1) ..` and sums them 16
words at a time, a DPP row scan + the row-0 tail finds the owner lane of the target and its range as wave-uniform values; level 2: the 32 lanes scan the owner's range, the owner of the target walks its 1 .. 2 bins)
and publishes `(bin, before)`, ONE barrier makes the result visible (two barriers per pass instead of the six of the block-wide scan, no global re-read between passes). The emit pass runs over the registers
(`> thr` through one LDS counter, the first `rem` `== thr` through a second). The result is exactly that of the 4-pass select (checked on 57 cases: gaussian, heavily tied, dense top byte, negative, mixed
magnitudes, ragged / next_n = 2 rows, `K` up to 1024). Host contract: `stride <= T E` (declared as the symbol range of `S`).

Where the time goes (MI450, `R = 16`, `ctx = 16384`, `K = 512`, 16 keys per thread): the row loads + setup 3.4 us; **every histogram pass is ~5.5 us because of the LDS ATOMIC UNIT**, not of bank conflicts (about 32 cycles
per wave-wide `ds_add`, 16 per thread and pass: with the atomics removed the four passes take 1.5 us in all; eight lane-private copies of every bin, which remove the conflicts, did not move the time, a 32-lane-private
histogram with a reduction made S 2.4x slower); the emit pass 4.4 us. After the first pass of the 8-bit form the threshold bin is a whole octave of a gaussian row (25 % of the keys), so the later passes cost as much as
the first; with 11 first bits it holds ~1.6 %, and the atomics of the later passes (and of the emit pass) sit behind a wave-level branch (`any_lane`) that skips the waves holding none: `M` 29.7 -> **20.7 us**, `S`
(`E = 2`, latency bound: 3 x 2 barriers + the scans) 6.9 -> 7.5 us. What the native `top_k_per_row_decode` does at 11.7 us (M) and 36 us (L) is the same RAFT-style radix (`BitsPerPass = 11` or 13 / 13 / 6 on gfx1250,
`radix_topk_one_block.py`; the multi-block path is one kernel LAUNCH per pass with a global histogram and a last-block scan, `topk_per_row_kernels.cu` `standalone_stable_radix_topk_`), whose first pass also costs 16 atomics
per thread at M: beating it needs the row split over several CTAs inside one launch (a cross-CTA histogram exchange), section 2.2.3; not built.

#### 2.2.3 The one-pass finish (`S`) and why `M` / `L` are not built (Sprint 3A)

`topk_reg_stage` (rows of at most 4096 columns, `reg_tie_cap`) stops after the 11-bit first pass when the threshold bin holds at most `REG_TIE_CAP = 128` keys: every key whose top 11 bits are ABOVE the bin goes straight to its output slot (the `>` counter, as before),
the keys IN the bin are compacted into a 1 KB LDS buffer (`REG_TIE`: key, column) by a second counter, one barrier, and then ONE wave selects the `rem = K - above` largest of them: a binary radix select over the 21 low key bits, 21 rounds of "how many still-candidates
have this bit set" (a per-lane indicator sum and the DPP / permlane all-reduce; no LDS, no barrier, no `ds_permute`) with the three uniform scalars `(threshold low part, need, candidate flags)`, then the keys above the found low part and the first `need` equal ones take
the slots after the `>` keys (DPP inclusive scans give the ranks). A bin with more keys (a clustered / dense row) takes the unchanged 11 + 11 + 10 bit passes behind a wave-uniform branch, so the select stays exact (57 `_reg` cases on silicon: gaussian, heavily tied, dense top
byte, negative, mixed magnitudes, ragged, `next_n = 2`: 0 wrong rows). The three histograms are now zeroed with `b128` stores (the `_reg<E>x<T>` forms with `T < 1024` zeroed too few words and were wrong: fixed). `S` (`R = 1`, `ctx = 2048`, `k = 512`): 7.6 -> **6.5 us** (native 4.5 us; `T = 256` / `512` the same).
What is left at `S` is one histogram pass (64 wave-wide `ds_add`, ~1 us at 32 cycles each), its two barriers and the two-level scan of 2048 bins by wave 0, and the second barrier of the finish.

At `M` (`ctx = 16384`, ~280 keys in the threshold bin) the same finish with 12 candidates per lane saves nothing (19.7 against 20.5 us: the two later passes it replaces cost ~2.5 us, the select ~2.5 us) and needs more than the 128 VGPRs of a 1024-thread CTA, so it is not
generated above 4096 columns. What the native kernels do (read from `topk_per_row_kernels.cu`): `M` (`R = 16`) is their ONE-block kernel (`MainBits = 12`, `TailBits = 8`, sampled / staged variants); `L` (`R = 64`, `ctx = 131072`) is the multi-block form
(`should_use_mulblocks`: `batch <= 64` from `seq_len >= 131072`), one persistent-kernel launch with a global histogram, a last-arriver scan and a self-resetting zeroed workspace that the caller owns. The split we would need is the same exchange INSIDE one launch (partial
histograms to a workspace, an arrival counter, the last CTA scans): a launch per pass is out, a launch costs ~1.4 us at this size (the four launches of a histogram / merge / emit / tie-select pipeline cost more than the vendor's whole `M` kernel), and a co-resident
spin-wait rendezvous needs the hang-rule study of `docs/gfx1250-hang-rules.md` first. Not built.

#### 2.2.1 Exact LDS candidate compaction (rows of more than 8192 columns)

The 4-pass select used to read the row from global memory five times (four histogram passes and the emit pass). Its time was not the memory traffic (L: 263 us for 512 KB per CTA, 10 GB/s per WGP) but the
histogram: 32 lanes of a wave that add into the same bin (a skewed key distribution puts most of a row into a handful of top-byte bins) serialise 32-fold on the LDS atomic. Two changes:

1. **Lane-private histogram for the passes over the global row.** `LH[bin * 32 + lane]` (256 bins x 32 lanes + one sink row, 32.9 KB): the 32 lanes of a wave always touch 32 different banks, whatever the keys. A pass
   clears the tile, adds, and reduces the 32 lane columns into the 256 bins of `HIST` (thread `t` owns bin `255 - t` and reads the columns in a rotation by `t`: a different bank per lane) for `scan_find_w32`.
   Global loads: 8 elements per thread and iteration (`TK_GU`).
2. **Candidate compaction.** After pass 0 (bits 31 .. 24) the K-th largest key has the top byte `b0`, so every element with `key >> 24 < b0` is below it: `cand_total = before0 + hist[b0]` elements (`key >> 24 >= b0`)
   remain. When `cand_total <= 8192` one more pass over the row compacts `(key, column)` of those elements into the declared LDS tiles `CK` / `CC` (an LDS counter hands out the slots, the other lanes write their
   own sink slot `8192 + tid`, addresses clamped into the tile for the verifier), and the passes 16 / 8 / 0 and the emit pass read the candidates only: **2 reads of the row instead of 5, the same exact 32-bit select**. A
   row with more candidates (a dense top byte: `cand_total > 8192`) takes the old passes over the row (on the lane-private histogram). The exact kernels use 110 KB of LDS (`_fast`: 5.5 KB, unchanged: its rows hold at
   most 4096 columns and run the plain 2-pass select).

Rows of at most 8192 columns (the `_fast` form and the exact form at S) keep the plain passes: the compaction adds ~19 us of phases that a row of one or two iterations does not repay (exact `R = 16`, `ctx = 8192`: 21.2 us on
the plain passes and 21.3 us on the compaction path; a 5000-column row takes 19.0 us on the compaction path, a 4096-column row 13.3 us on the plain passes). Validated on silicon with every distribution that reaches the new paths (gaussian, heavy ties, negative, huge outliers, all keys in one top-byte bin
and 16-valued ties in it), `K` 512 / 1024 / 2048, ragged prefill rows, `next_n = 2` decode: 0 wrong rows in 65 `T` cases.

* `argmax_bf16_g1250_v<V>` (V % 8 == 0, 8 ..= 131072): ABI logits @0 (bf16 `[B][V]`), out @8 (i32 `[B]`), B @16. The lowest index of the maximum (a NaN never wins; an all-NaN row
  gives 0). Block reduction = the wave32 all-reduce (`wave_allreduce_w`: row all-reduce + `v_permlane16_swap`) + one LDS dword per wave (32 waves) + a barrier; two rounds (the maximum, the
  lowest index among the threads holding it).

### 2.3 Rotate + MX quantization (`#13`)

`rotate_quant_g1250_{mxfp8,mxfp4}_h<H>_d128[_rms][_invrope][_s|_nt]` (H in 1, 16, 32, 64): x bf16 `[T, H, 128]` ->
`[per-head RMSNorm (_rms)] -> [inverse NeoX RoPE of the last 64 dims (_invrope)] -> 32-point Walsh-Hadamard rotation of every MX block -> MX 1x32 quantization -> stores`
(E8M0 scales `[T * H, 4]`, natural layout). The rotation is the orthonormal Sylvester WHT of the 32 elements of a block, which a lane quad holds (8 per lane): 3 butterfly stages
inside the lane (strides 1, 2, 4), then the two quad exchanges (DPP `quad_perm:[1,0,3,2]`, `quad_perm:[2,3,0,1]`, `new = sign * x + partner`, `-` for the upper lane of the pair),
scaled by `1 / sqrt(32)` (the lane signs of the two quad exchanges are built once per kernel, `wht32_signs`). The `_invrope` rotation uses a per-token factor table `RopeTab` (`rope_tab_load`: the lane's 8 `cos` and 8 `+-sin`
values, `cos = 1`, `sin = 0` on the non-rotary lanes, so the stage applies `own cos + partner sin` with no per-element select): the slots of a wave that share a token (2 tokens per wave at `H = 64, R = 8`) load the position
(an `s_load_b32`, all issued before the row loads) and the table ONCE. The compiler lowers a DPP exchange whose control is a full lane permutation (`quad_perm`, `row_xmask`, mirrors, `row_share`, `dpp8`) without the initialising copy
of `old` (`v_mov_b32_dpp d, x` only; gfx1250), and the E8M0 exponent of the MX quantizer is `(bits + 0x7fffff) >> 23` clamped by one `v_med3_i32` (4 VALU instead of 11): both together took the `_s_r8` row from 112 to 100
VALU per slot (the kernels are VALU-bound: `T = 4096, H = 64` mxfp8 20.7 -> 17.9 us). Regimes (`dispatch::g1250_rotate_quant_kernel`): base = one head per wave (grid `(ceil(H / 8), T)`, 16 of 32 lanes active); `_s` (`H >= 16`, every `T`) = two
heads per wave (rows of 256 elements, 8 rows per CTA; no `_rms`); `_s_r<R>` (`R` in 2, 4, 8) = `_s` with `R` packed-row slots per wave (the loads of every slot first, one woven phase per slot: `R` times fewer CTAs for the same bytes; dispatched as `_s_r8` from 32768 packed rows); `_nt` (`H = 1`, `T >= 16`) = the base with the non-temporal hints. The token position of `_invrope` is a wave-uniform scalar load (`s_load_b32`).
ABI: x @0, q @8 (FP8 `[T*H, 128]` / FP4 `[T*H, 64]`), scale @16, then [gamma @24 (`_rms`)] [pos, cos_sin (`_invrope`)], then i32 `t`, [`p`], [f32 `eps`].

## 3. Graph layer

* `dispatch::g1250_mqa_logits_kernel(t, h, ctx, dtype)`, `g1250_mqa_split`, `g1250_topk_per_row_kernel(rows, ctx, k, mode)` (the kernel name of `g1250_topk_plan`, which also hands out the `ws` / `ctr` bytes of the multi-CTA `_msamp<G>` launch, 2.2.9), `g1250_argmax_kernel(v)`,
  `g1250_rotate_quant_kernel(t, h, dtype, invrope)`.
* `compose::g1250_mqa_logits`, `g1250_topk_per_row`, `g1250_rotate_quant` and `g1250_dsa_indexer(t, h, ctx, k, dtype, rotate, wgps)`: the whole indexer as one composition with the kernels
  `[rotate_quant, paged_mqa_logits, topk_per_row]` in launch order.
* New ops `paged_mqa_logits` and `rotate_quant` (`OpKind::PagedMqaLogits`, `OpKind::RotateQuant`); `fusion/rules_1250.rs`: the single-op rules `paged_mqa_logits.g1250`,
  `topk_per_row.g1250`, `argmax.g1250`, `rotate_quant.g1250` and the fusion `rope_inverse+rotate_quant.g1250` (`Rope` with the attribute `inverse` followed by `RotateQuant` ->
  the `_invrope` kernel). `canonical::graphs_1250()` has the per-family graphs and the end-to-end DSv4 indexer -> sparse MLA decode graph (inverse RoPE + rotate + MXFP4 quantization ->
  logits -> top-1024 -> `mla_decode_sparse_g1250_*`).

## 4. Verification (host only)

`crates/amdgpu-kernels/tests/g1250_indexer_compose.rs`: every canonical variant compiles for `gfx1250` through the verifiers, assembles in-process, its instruction lines encode like
`llvm-mc`, representative kernels encode like clang's `.text` and pass the Lean 4 export / check (`ProtoSafe` + `AsmPathSafe` + ledger); the regime kernels have their signature
instructions; every kernel the dispatch rules and the canonical graphs name resolves and compiles. `crates/amdgpu-graph/tests/fusion.rs` plans the families and the end-to-end graph.
`amdc md5-manifest --check`, `--co --check` and `loop-heads --shipped --check` are unchanged (241 gfx950 hashes, 102 shipped gfx1250 loop heads).

## 5. Hardware validation (MI450, gfx1250)

Harness: `tools/mi450/g1250_run.py` (`mqa`, `topk`, `rotate`) with `g1250_fam_indexer.py`, on the hang-safe launcher `g1250_pylaunch.cpp` (polled-event deadlines, the code object's launch contract
checked before every launch). Every case launches ONE workgroup first, then the full grid, and compares with an exact reference computed from the same quantized operands; 0 NaN and 0 out-of-tolerance elements
are required. **91 of 91 cases pass**:

| family | cases | what is checked | result |
|---|---|---|---|
| #11 paged MQA logits, `fp8` / `mxfp4` x `h16 / 32 / 64` x `_s` / base / `_rowgrp` | 18 (ragged contexts, partial last pages, 20-row row-group batches with padding rows) | every logit against `sum_h w * relu(q . k * scale)` of the dequantized operands; no write past a row's context | max error 7e-5 (fp8) / 2e-7 (mxfp4) of the row maximum; 0 stray writes |
| #12 per-row top-K `decode / prefill / plain` x `k512 / 1024 / 2048` x exact / `_fast`, `argmax_bf16_g1250_v129280` | 41 (gaussian, heavily tied, bf16-distinct keys; rows shorter than K, equal to K, just above K; ragged lengths; `next_n = 2`) | the multiset of the chosen values equals the K largest (exact membership up to ties), unique in-range indices, a short row = the whole row in column order + `-1`; `_fast`: the same on the top-16-bit key; argmax: the lowest index of the maximum, NaN never wins | 0 wrong rows; `_fast` recall against the fp32 top-K 0.9966 .. 0.9998 on gaussian rows (1.0 on distinct bf16 keys) |
| #13 rotate + MX quantization `mxfp8` / `mxfp4` x `h32 / 64` x base / `_nt` / `_s` x `_rms` / `_invrope` | 32 | every element and E8M0 scale against RMSNorm -> inverse NeoX RoPE -> orthonormal 32-point Walsh-Hadamard -> MX 1x32 quantization | 0 scale mismatches, 0 out of tolerance |

The block-scaled WMMA of the MXFP4 logits uses the K order measured on silicon (`k = j + 8 (v % 4) + 32 h + 64 (v / 4)`), the dense FP8 WMMA the one of the GEMM families; both logits families match the reference
with random per-block scales, so no lane-to-K offset needed a fix. The top-K prefill form returns ABSOLUTE columns (`start + column`), as the gfx950 form does.

Timings: median of back-to-back launches, **warm** = same buffers, **cold** = rotating through >= 1.5 GB of operand sets (ours warm / cold us); the vendor baselines run with the FlyDSL JIT off (aiter's prebuilt ASM and PyTorch
only): there is no non-JIT vendor kernel for the paged MQA logits, so that family has no vendor column (FlyDSL's `fp8_paged_mqa_logits` / `pa_mqa_logits_fp4` are opt-in, `G1250_FLY=1`, after a warm-up outside the GPU lock).
Every timed case passed its numerical check (0 NaN, 0 out of tolerance) before it was timed.

#### #11 paged MQA logits (`H = 32`, `ctx = 1024` at S; `T = 16, H = 32, ctx = 16384` at M; `T = 64, H = 64, ctx = 65536` at L)

| case | kernel | `fp8` | `mxfp4` |
|---|---|---|---|
| S `T = 1` | `_s` (2 pages per chunk, 8 chunks) | **3.19 / 3.12** | **2.93 / 2.96** |
| S | base | 5.67 / 5.56 | 5.23 / 5.31 |
| S | `_rowgrp` | 39.98 / 41.01 | 26.75 / 26.78 |
| M `T = 16` | `_s` (2 pages, 128 chunks) | **6.95 / 9.12** | **5.20 / 7.47** |
| M | base | 169.7 / 277.5 | 160.8 / 268.6 |
| M | `_rowgrp` | 1800.5 / 2121.7 | 1146.6 / 1806.4 |
| L `T = 64` | `_s` (8 pages, 128 chunks: the dispatch) | **94.2 / 95.3** | **71.6 / 76.1** |
| L | base | 1209.1 / 1213.2 | 1049.1 / 1160.0 |
| L | `_rowgrp` | 11407.1 / 11287.3 | 7169.6 / 9368.3 |

The first dispatch (`_s` for `T <= 4`, base for `T` 5 .. 15, `_rowgrp` for `T >= 16`) put the M and L shapes on the two slowest kernels (`_rowgrp` has no context split: `T / 16` CTAs): the split kernel is 30x (M) and
12.7x (L) faster than the base kernel and 8x .. 100x faster than `_rowgrp`, so **`_s` is now the kernel of every `T` with `ctx >= 512`**. The chunk size follows the CTA count: about 32 chunk-CTAs per WGP
(`G1250_MQA_CHUNKS_PER_WGP`); the L shape (`fp8`, cold us) by pages per chunk: 2 -> 125.8 (512 chunks), 4 -> 102.6, **8 -> 95.4**, 16 -> 96.5, 64 -> 128.5, 256 -> 323.4; M and `T = 4`, `ctx = 16384` (H = 32): 2 pages is the best
(9.1 / 6.2 us against 10.9 / 8.2 at 4 pages and 77.6 / 75.4 at 64). Other token counts (`H = 64`, `ctx = 4096`, shared pages, `fp8`, cold): `T = 256` `_s` 32.4 vs base 66.2 vs `_rowgrp` 725.0; `T = 1024` `_s` (8 pages) 76.1
vs 93.3 vs 737.5; `T = 2048` `_s` (16 pages) 140.1 vs 164.1 vs 758.6; one chunk per token (`T >= 8192`) equals the base kernel (164.2 = 164.2).

Preshuffled-cache kernel (2.1.1; operands = the vendor's packed pages; cold us, ours / FlyDSL `fp8_paged_mqa_logits`; every case passes the numerical check, 0 stray writes):

| case | pages per chunk | ours | FlyDSL |
|---|---|---|---|
| S `T = 1, H = 32, ctx = 1024` | 2 (8 chunks) | **1.62 .. 1.81** (1 page: 2.03, 4 pages: 1.88) | 2.15 |
| M `T = 16, H = 32, ctx = 16384` | 4 (64 chunks) | **4.80** (8 pages: 5.04, 16: 6.7) | 5.69 |
| L `T = 64, H = 64, ctx = 65536` | 16 (64 chunks) | **44.8** (8 pages: 49.5, 24: 44.8, 4: 81) | 48.4 |

Where it came from (L, cold us): TDM ring kernel 95; direct loads + one `16x16x128` WMMA per tile 60.9; the four head-tile WMMAs of a key tile issued before their reductions, two FMA chains 56.8; the scale applied once per
tile (2 VALU per element) 44.8. Memory alone (the scoring removed) is 37.5 us, so the scoring is what the loads overlap with.

#### #12 per-row top-K and argmax (S `R = 1`, `ctx = 2048`, `k = 512`; M `R = 16`, `ctx = 16384`, `k = 512`; L `R = 64`, `ctx = 131072`, `k = 1024`)

| case | kernel | ours | aiter `top_k_per_row_*` | torch |
|---|---|---|---|---|
| S decode | exact (4 passes; unchanged: the plain passes) | 11.60 / 11.59 | 4.50 / 4.53 | |
| S decode | `_fast` (2 passes; the dispatch for `ctx <= 4096`) | **7.86 / 7.85** | 5.74 / 5.74 | |
| S prefill | exact / `_fast` | 11.74 / 11.72, **7.86 / 8.03** | 4.44 / 4.46, 5.50 / 5.52 | |
| S plain | exact / `_fast` | 11.61 / 11.74, **7.94 / 7.78** | 4.72 / 4.70, 5.55 / 5.56 | |
| M decode | exact, before (plain 4 passes) | 37.30 / 37.34 | 11.72 / 11.78 | |
| M decode | exact, LDS candidates | **32.89 / 32.89** (1.13x) | 12.03 / 11.75 | |
| M prefill / plain | exact, before -> after | 37.24 / 37.24, 37.20 / 37.27 -> **32.68 / 32.69, 32.68 / 32.72** | 11.65 / 11.63, 9.84 / 9.88 | |
| L decode | exact, before (plain 4 passes) | 263.3 / 263.5 | 40.94 / 42.70 | |
| L decode | exact, LDS candidates | **70.33 / 73.99** (3.7x / 3.6x) | 40.90 / 42.70 | |
| L prefill / plain | exact, before -> after | 263.2 / 263.5, 263.5 / 263.6 -> **70.54 / 73.63, 70.48 / 73.66** | 34.84 / 36.27, 39.53 / 41.46 | |
| L decode clustered keys | exact, before -> after | 275.8 / 275.9 -> **74.68 / 77.80** (3.7x) | 62.69 / 64.08 | |
| argmax `V = 129280`, `B = 1 / 16 / 64` | `argmax_bf16_g1250_v129280` | **8.10 / 7.92, 8.48 / 9.36, 8.59 / 9.87** | | 26.52 / 26.34, 27.56 / 40.39, 27.64 / 44.37 |

The `_fast` form wins at every length it is declared for (cold us, `k = 512`: `ctx = 1024` 7.65 vs 11.31, `ctx = 2048` 7.85 vs 11.58, `ctx = 4096` 10.08 vs 13.76; `R = 64, k = 2048, ctx = 4096`: 14.24 vs 17.87), so
the `ctx <= 4096` threshold of `dispatch::g1250_topk_per_row_kernel` stays (`S` is declared `<= 4096`: longer rows take the exact 4-pass form); against the vendor's top-K the 2-pass form is within 1.4x at S
and the exact form is now 2.6x (S, unchanged), 2.8x (M) and 1.7x (L, gaussian; 1.2x clustered) slower (it was 2.5x .. 7.3x).
Where the exact form's time goes after the change: L (`ctx = 131072`): 29 us is pass 0 over the global row and its phases, 41 us the compaction pass, the three candidate passes and the emit pass; M (`ctx = 16384`): 10.8 us
is pass 0, 22 us the candidate stage, which grows with the candidate count (about 5100 of 16384 elements at M: the K-th key of a gaussian row at `K / ctx = 3 %` sits in the broad `[0.5, 2)` top-byte bin;
`ctx = 32768` with 750 candidates takes 26.7 us). What is left is the chain of block-wide phases (about 23 barriers and the LDS round trips between them), the next target. The argmax is 3.3x .. 4.5x faster than `torch.argmax`.

#### #13 rotate + MX quantization (`H = 32`: S `T = 2`, M `T = 128`; L `H = 64`, `T = 4096`; vendor = aiter `rope_rotate_activation` / `rotate_activation` with the MX quantizer, cold)

| case | variant | `mxfp8` | `mxfp8` + `invrope` | `mxfp4` | `mxfp4` + `invrope` |
|---|---|---|---|---|---|
| S | `_s` | **1.36 / 1.35** | **1.60 / 1.61** | **1.14 / 1.11** | **1.53 / 1.47** |
| S | base | 1.33 / 1.35 | 1.72 / 1.72 | 1.33 / 1.35 | 1.69 / 1.72 |
| S | vendor | 1.75 / 1.76 | 1.68 / 1.74 | 1.37 / 1.38 | 1.78 / 1.82 |
| M | `_s` | **1.55 / 1.64** | **1.85 / 1.85** | **1.50 / 1.64** | **1.66 / 1.80** |
| M | base | 1.80 / 1.93 | 2.55 / 2.64 | 1.79 / 1.87 | 2.51 / 2.59 |
| M | `_nt` | 1.79 / 1.85 | 2.59 / 2.60 | 2.01 / 2.11 | 2.87 / 2.94 |
| M | vendor | 1.92 / 1.95 | 2.00 / 2.08 | 1.67 / 1.72 | 2.12 / 2.20 |
| L | `_s` (64 heads) | **25.35 / 26.83** | **38.44 / 39.52** | **23.61 / 24.77** | **38.03 / 39.28** |
| L | base | 51.29 / 54.88 | 75.41 / 82.43 | 49.70 / 53.20 | 73.66 / 81.80 |
| L | `_nt` | 52.58 / 54.67 | 75.88 / 80.95 | 52.64 / 55.11 | 77.83 / 83.43 |
| L | vendor | 21.41 / 23.87 | 21.66 / 23.85 | 16.44 / 19.92 | 22.28 / 25.59 |

The packed two-heads-per-wave kernel `_s` was selected only for `T <= 8`; it is as fast or faster than the base / `_nt` kernels at every token count (`T = 16` `invrope` 1.91 vs 1.90 us; `T = 128` 1.64 vs 1.93 / 1.85;
`T = 4096` 26.8 vs 54.9 / 54.7; `T = 16384` `invrope` 152.9 vs 291.7 (`_nt`) us), so **`_s` is now the kernel of every `T` for `H >= 16`** (`H = 1` keeps base / `_nt`). Against the vendor: S 1.1x .. 1.3x faster, M 1.05x
.. 1.2x faster, L 0.9x (`mxfp8`) .. 0.6x (`invrope`, `mxfp4`) after the change (it was 0.3x .. 0.45x).

### 5.1 Against the fastest native kernel (MI450, cold, ours / best native; "x" = native / ours)

The native candidates are built and timed by the same protocol (`g1250_base_idx.py`): for `#12` `aiter.top_k_per_row_{decode,prefill}` (the library's own dispatch), `aiter.ops.flydsl.topk.flydsl_top_k_per_row_decode` and
`flydsl_radix_topk_one_block`, `torch.topk`; for `#13` `aiter.rope_rotate_activation` / `aiter.rotate_activation`; for `#11` the FlyDSL `fp8_paged_mqa_logits` (`SplitKV = None / 8`) on our operands folded into its
preshuffled 64-key page layout (`G1250_FLY=1`). The FlyDSL `pa_mqa_logits_fp4` is an MFMA (`mfma.scale.f32.16x16x128.f8f6f4`, gfx950) kernel: LLVM aborts the whole process selecting it for gfx1250, so on this
architecture **no vendor MXFP4 logits kernel runs** and that family has no native reference. All the FlyDSL / HIP JIT modules are built by `tools/mi450/g1250_node_run.sh warm` outside the GPU lock (nothing is compiled in a locked run).

| # | kernel | S | M | L |
|---|---|---|---|---|
| 11 | `paged_mqa_logits_fp8_preshuf_h<H>_d128_s` (2.1.1) vs FlyDSL `fp8_paged_mqa_logits` | **1.63 .. 1.81 vs 2.15 (1.19x .. 1.32x)** | **4.8 vs 5.7 (1.19x)** | **44.8 vs 48.4 (1.08x)** |
| 11 | `paged_mqa_logits_fp8_h<H>_d128_s` (unpacked cache, TDM ring) vs FlyDSL | 3.07 vs 2.15 (0.70x) | 9.0 vs 5.7 (0.63x) | ~95 vs 41 (0.43x) |
| 12 | exact top-K (`_reg2` / `_reg16` / the exact 4-pass form), `k = 512 / 512 / 1024` | 6.5 vs 4.5 (0.70x; 7.5 before the one-pass finish, 11.6 before the register-resident form) | 20.5 vs 11.6 (0.56x; was 29.7) | 73.9 vs 36.3 (0.49x .. 0.56x; unchanged) |
| 12 | `argmax_bf16_g1250_v129280` vs `torch.argmax` | 7.9 vs 26.5 (3.3x) | 9.4 vs 40 (4.3x) | 9.8 vs 44 (4.5x) |
| 13 | `rotate_quant_mxfp8_h<H>_d128_s[_r8]` vs `rope_rotate_activation` | 1.33 vs 1.76 (1.32x) | 1.62 vs 2.13 (1.31x) | 17.9 vs 23.9 (1.34x, `_s_r8`) |
| 13 | `rotate_quant_mxfp4_..._s[_r8]` vs `rotate_activation` | 1.41 vs 1.40 (1.00x) | 1.51 vs 1.72 (1.14x) | 18.1 vs 20.0 (1.11x) |
| 13 | `_invrope` mxfp8 / mxfp4 | 1.55 vs 1.74 (1.12x) / 1.42 vs 1.82 (1.28x) | 1.71 vs 2.16 (1.26x) / 1.69 vs 2.18 (1.29x) | **23.6 vs 25.3 (1.07x) / 23.9 vs 26.0 (1.09x)** (`_s_r8`; was 25.1 vs 23.8 / 25.5 vs 25.6) |

* `#12`: the register-resident select takes the 2048-column row from 11.6 to 7.5 us (and is exact, where `_fast` is not: 7.9 us), but one CTA per row and three dependent histogram passes (two barriers and a two-level scan
  each) still trail the native one-block kernels (4.5 us); at `ctx = 16384` the first pass's 16 `ds_add` per thread (the LDS atomic unit, section 2.2.2) bound it (20.7 us, was 29.7). The `L` rows (`ctx = 131072`) need several
  CTAs per row (a cross-CTA histogram exchange or a launch per pass) or an 11-bit first digit of the global form (its top-byte bin holds more than the 8192 candidates of the LDS compaction), neither built.
* `#13`: `_s_r8` (8 packed-row slots per wave) takes `T = 4096, H = 64` from 25.1 to 17.9 us (mxfp8). The `_invrope` kernel was bound by 8 serial scalar position loads and a cos / sin row load per slot (34.5 us); one position
  load per token (all issued up front) and one table per token took it to 31 us, the table with the select folded into its factors to 27, the DPP / exponent lowering to 25.1 us. **Sprint "Silicon Rewrite B" (L: 25.6 -> 23.6 us, 1.07x of the vendor's 25.3):**
  the kernel is straight-line VALU-bound (time followed the instruction count: plain `_s_r8` 1035 instructions / 18.2 us, `_invrope` 1448 / 25.6, +40 % both), so the rotation was rebuilt cheaper: (1) the factor table (`rope_tab_load`) no longer
  compares + selects per element: the non-rotary lanes' table loads are masked out of range (they return 0), so `ssgn = +-sin` is already 0 there and `cos = cos_loaded + nr` is ONE add of a lane constant (was `v_cmp` + `v_cndmask` per element: ~100 instructions per token);
  (2) the partner term is ONE `v_mul_f32_dpp` (the `row_xmask:4` exchange fused into the multiply) + one FMA per element instead of exchange + multiply + FMA (-8 VALU per slot); (3) the loads: the load counter retires in order, so a cos / sin table behind ALL
  the row loads made slot 0 wait for every row of the wave, and ahead of them delayed the row loads behind the position `s_load`: the table of the first group is now issued behind the first two slots' row loads (`rope_tab_issue`) and its factors are built
  (`rope_tab_finish`) only after every row load of the wave; (4) `RowCtx::base` and the natural scale offset use a shift for a power-of-two row stride (`v_mul_lo_u32` is quarter rate: 31 of them per kernel -> 7; every `g1250` row kernel).
  Result (cold, 2 GPUs): `_invrope_s_r8` mxfp8 23.6, mxfp4 23.9 us against `rope_rotate_activation` 25.3 / 26.0 (1.07x / 1.09x), plain `_s_r8` 17.7 us (was 18.2); S / M / every dtype and `_nt` / base / `_s` / `_s_r<R>` / `_rms` form still 0 NaN, 0 out of
  tolerance, 0 scale mismatches (56 forms over T / S / M / L). Not the store width: the plain kernel already writes b64 and is 17.7 us. `_s_r8` at `T <= 128` is slower (R = 8 on 2048 rows: 3.2 against 1.6 us), the dispatch uses it from 32768 packed rows. (Folding
  the `1 / sqrt(32)` of the rotation into the conversion's scale operand does NOT work: the `v_cvt_scalef32_*` scale uses its exponent only.)
* `#11`: the preshuffled-page, direct-load `16x16x128` kernel of 2.1.1 beats the FlyDSL kernel at S, M and L (run to run: S 1.6 .. 2.4 us, 8 CTAs, noisy; 24 of 24 stress runs of the three shapes passed the numerical check).

#### 2.2.4 Single-launch multi-CTA select (`topk_per_row_g1250_{decode,prefill,plain}_f32_k<K>_mcta<G>`, opt-in, silicon-validated, not faster)

Section 2.2.3 left the multi-CTA form unbuilt: a launch per radix pass costs more than the vendor's whole `M` kernel, and a co-resident rendezvous needed the hang-rule study. The vendor's own `M` / `L` path is a single-launch
persistent kernel (`radix_kernel_persistent`: all passes in one launch, the blocks synchronise with an atomic-increment barrier), so the rendezvous is the right shape; the form below needs ONE rendezvous.
`amdgpu_stage::g1250_indexer::{topk_mc_stage, topk_mc_short_stage}` (`G` CTAs of 256 threads per row, `G` a power of two 2 .. 64; `dispatch::g1250_topk_mcta_plan`: the largest power of two with `rows G <= 256` WGPs, at most 64,
none for `ctx < 8192`: `M` `R = 16` -> `G = 16`, `L` `R = 64` -> `G = 4`; S keeps the register-resident select). NOT chosen by `g1250_topk_per_row_kernel`; the harness runs it with `--mcta-topk` (`T` smoke over every mode and
distribution including a whole row in one tie bin, `S` probe at `G = 16`, `M`, `L`).

**Silicon (MI450, Sprint 2):** `T` 66 `_mcta` cases (7 distributions x 3 modes x `G` 4 / 8 / 16, short rows, `L == K`, `L = K + 76`) + the 120 other cases of the family: **0 wrong rows, 0 duplicates, 0 out of range, recall 1.0**. Timing (cold us, exact kernels; vendor = aiter `top_k_per_row_*` / FlyDSL `radix_topk_one_block`):
`S` (`R = 1, ctx = 2048, K = 512`, `G = 16` probe) 11.8 .. 12.0 (decode / prefill / plain) vs `_reg2` 6.6 .. 6.9 vs vendor 4.7 (0.40x); `M` (`R = 16, ctx = 16384, K = 512`, `G = 16`) 31.4 .. 31.6 vs the exact 4-pass form 32.9 vs the shipped `_reg16` **20.7** vs vendor 7.1 .. 7.2
(0.23x vs 0.35x); `L` (`R = 64, ctx = 131072, K = 1024`, `G = 4`) 79.8 .. 80.9 vs the exact 4-pass form with the LDS compaction **74.8 .. 75.2** vs vendor 22.7 .. 24.1 (0.28x vs 0.30x). The single rendezvous costs more than the one-CTA passes it removes at these row counts
(256 CTAs of 256 threads, one atomic round trip + the tie reservation), so the multi-CTA form is **not promoted**: `g1250_topk_per_row_kernel` keeps `_reg<E>` up to 16384 columns and the 4-pass form above.
* ABI: the one-CTA forms' + `ws` @40 (any contents, `rows (16384 + 8 stride)` bytes: per row the two ping-pong `2048`-word histograms, the tie keys, the tie columns) + `ctr` @48 (`rows 128` bytes, ZEROED ONCE at allocation, never reset). Grid: plain / prefill
  `(G, rows)`, decode `(G, B, next_n)`. Launch contract: all `rows G` CTAs resident at once (a violation ends in the bounded spin = a wrong result, not a hang, and leaves the row's counter misaligned: NEVER smoke-launch it with one CTA); one launch at a time per `ws` / `ctr`.
* CTA `(row, g)` reads the column slice `[g ceil(len / G), ..)` (1024 floats at `M`: 4 per thread) and builds the 11-bit pass-0 histogram in LDS; the row's generation (`arrival counter >> log2 G`, read before the CTA arrives, so every CTA of the row sees the same one)
  picks the ping-pong parity; the CTA adds its histogram into `ws_hist[row][parity]` with buffer atomics and zeroes the OTHER parity (histogram and output / tie cursors) for the next launch, then `fence_release`, ONE arrival rendezvous on the row's counter
  (`xcta_arrive_wait_at`, bounded spin), `fence_acquire`. A launch that skips a row (a short row) does not advance its generation, so the next rendezvous finds the clean parity.
* Every CTA reads the 2048 global bins (8 per thread), scans them (wave32 DPP prefix + 8 wave totals through LDS: 2 barriers) -> `bin0`, `above0` (keys above the bin), `tie0` (keys in it), `rem = K - above0`. From its LOCAL histogram it reserves its output slots with
  ONE global atomic (the keys above `bin0`, plus the keys in it when `tie0 == rem`: then every key of the bin is selected and the row is DONE) and re-reads its slice (L2-hot) to write the selected columns (LDS tickets inside the CTA).
* `tie0 > rem`: the CTA appends its `(key, column)` pairs of the bin to the row's tie list (`SC1` stores), `fence_release`, a ticket on the row's second counter; ONLY the last arriver (zero spin) acquires and selects the `rem` largest of the
  `tie0` candidates with two more radix passes (11 + 10 bits) over the list (chunks of 1024 candidates, LDS histograms, the same scan), the keys above the threshold in the slots `above0 ..`, the first `rem2` equal ones in the last `rem2` slots. Exact K-th key,
  ties by arrival (the semantics of the one-CTA forms, which `check_topk` compares by sorted values). The tie list has room for a whole row (`tie0 <= len`: a row of equal keys works, slowly).
* Compiler report: 2412 .. 2465 instructions, 64 VGPRs, 29376 LDS bytes, 30 barrier instructions, 0 spills, 0 `ds_permute` / `ds_bpermute` (the register-resident `_reg16`: 2741 / 96 / 30224 / 14).
* CPU model `tools/mi450/g1250_model_topk.py` (numpy): the CTA program for `G` CTAs in a random interleaving of every atomic, over FOUR consecutive launches on the same workspace (the second skips a row): 320 launches over 8 distributions (gaussian, clustered
  ties, dense top byte, 16 plateaus, one plateau for the whole row, negatives, huge outliers, two plateaus), `K` 512 .. 2048, `G` 2 .. 64, ragged rows, short rows, `len = K + 1`; checks distinct in-row columns, every slot written once, sorted values = the K largest, and the
  invariants the next launch relies on (the unused parity all zero, the cursors of the used parity = `above0 (+ tie0)` / `tie0`).
* **S (`R = 1`, `ctx = 2048`): no separate variant built.** The vendor's one-block register kernel (`radix_topk_one_block_reg_kernel`, gfx950 numbers 4.6 us at 4096 columns, 7.0 at 8192) uses 12 + 12 + 8 bit digits, an LDS candidate staging area of 2048 elements and the exact pass-2 path when it overflows; our `_reg2` has the 11-bit
  first digit plus the one-pass wave-0 finish (section 2.2.3). A multi-CTA select pays a rendezvous (a device-scope round trip) and the reservation atomics before it writes anything, so it cannot beat a one-CTA select on 2048 columns on
  paper; whether a 12-bit first digit (fewer tie candidates, 4096 bins) in the one-CTA kernel is worth it needs a measurement, not a guess. The `S` probe of `--mcta-topk` times `G = 16` at `R = 1` so that the answer is one run away.


#### 2.2.5 `#12` Silicon Rewrite B: a sampled-threshold candidate filter (measured, NOT promoted: slower than the native kernels)

Built and run on silicon (`R = 64`, `ctx = 131072`, `K = 1024`, gaussian and `clustered`; the experiment was removed again): kernel 1 (grid `(G, R)`, 256 threads) samples the SAME 2048 keys of the row in every CTA (64 chunks of 32 columns), builds a 4096-bin histogram of their top 12 key bits, picks the
lowest bin whose scaled cumulative count reaches `1.3 K + 6 len / 2048` and streams the CTA's slice once with ONE compare per element (no LDS atomic per element: an LDS ticket per hit behind a wave-level branch, one device-scope add per CTA reserving its range of a per-row list of 4096 `(value, column)`
entries); kernel 2 = the register-resident exact select (`prefill` ABI, `_reg4`) over the list; the exactness invariant is `K <= count <= 4096` (else the row would go to the exact kernel). The candidate filter was EXACT on every input of the harness (0 wrong rows; 1519 .. 3897 candidates gaussian, 1754 .. 3576 clustered) -
but too slow: kernel 1 **19.4 us** (stage ablation: sample histogram 0.9, threshold scan + 4 barriers 2.0, the streaming filter 10 (loads + 64 elements per thread through key / compare / branch), the reservation 0.5, the list copy 4.7; the per-CTA fixed chain, not the bytes, dominates: `E = 8` columns per thread
(4096 CTAs) 38.7 us, `E = 16` 24.4) and kernel 2 **18 us** (the candidates are all above the threshold, so the top-11-bit pass puts hundreds of keys into the threshold bin and the 11 + 11 + 10 bit passes all run). 38 us against the native 22.7 (0.60x) before a third kernel for the rows the list cannot answer. The native
kernel's `lds_tail_sampled_stage` does this sampling INSIDE one block with fused stages; reaching it needs that stage structure, not a launch pipeline.


#### 2.2.6 `#12` Sprint 4: the 256-thread register select (`S`, promoted) and the sampled-pivot select (`M`, opt-in) — superseded by 2.2.9: promoted to the default at `M` for K 512 .. 1024

**The native baseline today.** Read from the library the harness imports (`rocprofv3 --kernel-trace` of `aiter.top_k_per_row_decode`, `top_k_per_row.py`, `radix_topk_one_block.py`; cold, back-to-back, the fastest numerically valid candidate):
`S` (`R = 1`, `ctx = 2048`, `K = 512`) is the FlyDSL `radix_topk_one_block_decode_short_k512_b1024_w32` (1024 threads, 33 KB LDS, 11 + 10 + 11 bit digits over keys cached in LDS) at **4.62 .. 4.65 us**; `M` (`R = 16`, `ctx = 16384`) the `..._mixed_k512_b1024_w32`
(one block per row, 162 KB LDS, 13 + 13 + 6 bit digits with an LDS candidate buffer) at **11.6 .. 11.8 us**; `L` (`R = 64`, `ctx = 131072`, `K = 1024`) the FlyDSL multi-block `topk_per_row_decode_k1024_w32` (256 blocks of 1024 threads = 4 per row, 162 KB LDS)
at **38.0 us** (the library's own dispatch takes the one-block `mixed` kernel: 42.7 us; the direct HIP `radix_topk_one_block_kernel<.., 12, 1024>` 7.6 / 21.2 / 65.4 us). The 7.2 / 22.9 us of the `M` / `L` vendor rows of section 2.2.4 belong to an earlier state of that library and were not reproduced.

**Where `_reg2` spent its time at `S`** (a `_tm` kernel: `topk_per_row_g1250_*_k<K>_reg<E>[x<T>]_tm` stores shader-clock stamps behind the row outputs; one CTA, cycles of the stage deltas; about 2.2 cycles per ns):
zero + loads 953, histogram + barrier 1566, bin scan 3377, fill 3666, one-wave tie finish 4543 = 14 142 cycles. The one wave's 21-round ballot-free select was the single largest block: its dependent chain, not the keys, was the time.

What changed (all inside `topk_reg_stage`, exact, bit-identical results):
* **the rank finish**: the keys of the threshold bin carry a composite `(key & 0x1fffff) << 7 | (127 - ticket)` (distinct, so the rank is a permutation); thread `i = tid & 127` counts the greater composites of its block of entries (`tid >> 7`, the entries
  read with broadcast `b128` loads), the partial counts are summed by LDS atomics into rank words behind ONE barrier, and the `rem` best ranks store their column: 4543 -> 1341 cycles (a first form with every thread ranking all 128 entries ran 5962: the VALU chain per thread, so the entries are split over the threads);
* **the block-parallel bin scan** (`blk_find`): every thread owns `nb / threads` bins, a DPP wave scan, the wave totals through LDS behind one barrier, each wave scans the totals in its lanes: 3377 -> 2895 cycles at 1024 threads;
* **the no-atomics fill**: every thread counts its keys above / in the threshold bin (packed `above << 16 | in`), one block scan hands out the output slots and tie tickets: the sequential LDS-atomic round trips are gone;
* **the CTA width**: a block collective runs in EVERY wave, so its instruction stream is multiplied by the waves per SIMD. `S` cold: `_reg2` (1024 threads) 5.2 us (6.7 before), `_reg4x512` 4.4, **`_reg8x256` 4.07**, `_reg16x128` 5.6 (128 threads: the per-thread loops dominate).
  `dispatch::g1250_topk_per_row_kernel` now chooses `_reg<E>x256` for 1025 .. 2048 columns with `K <= 512`.

**Silicon (MI450, gfx1250):** `S` decode `R = 1`, `ctx = 2048`, `K = 512`: **4.07 us against 4.62 .. 4.65 us (1.13x .. 1.16x)**, 0 wrong rows, recall 1.0; `T`: the 55 older `_reg` cases + 8 `_reg8x256` cases per mode and distribution (gaussian, clustered, dense, dense-tied, equal,
negative, mixed; ragged rows, `next_n = 2`) pass; **harness note**: the `decode` kernels declare `seq_lens` per row (`R` entries); the harness allocates `R` (it allocated `B`, which the launch contract check refuses for `next_n = 2`).

**The sampled-pivot select** (`topk_samp_stage`, `_regs<E>x<T>`, opt-in `dispatch::g1250_topk_fast_plan`, harness `--fast-topk`): the exact select of rows of at most `T E` columns by a sample of every 8th column (thread `t` holds the `E` consecutive columns `t E ..` as 16-byte loads, so the sample is the
same registers in every thread: no divergence, exactly `ceil(len / 8)` samples). (1) The 11-bit histogram of the samples; one block scan finds the bin `pb` of the `ceil(1.45 K / 8) + 8`-th largest sample. (2) Every key with a top-11-bit bin `>= pb` survives (about `1.45 K` plus the pivot bin) and is appended to an LDS
list (a block scan of the per-thread counts gives the slots; `K <= n_c <= 2048` is checked). (3) The survivors are selected exactly (`list_select`): the offset digit `min((key - (pb << 21)) >> 15, 2047)` resolves the keys near the pivot to 2^-8 of an octave, so the threshold bin holds a handful
of keys (checked: at most 128 and not the clamp bin 2047), then the no-atomics fill and the rank finish. A failed check leaves the done flag set and the SAME kernel runs the exact `topk_reg_stage` on the row (a clustered / dense / equal row; 28 us at `M`), so the select is always exact (CPU model
`tools/mi450/g1250_model_topk_samp.py`: 490 cases, 0 wrong). Stage cycles of a single CTA at `ctx = 16384`, 32 keys per thread, 512 threads: zero + loads 4045, sample histogram + pivot scan 3768, **the survivor filter 9494** (2 loops of about 24 instructions per key: the next target; a ballot / `mbcnt` form
needs about a third), list histogram + scan 3355, fill + rank 4111 = 24 800 cycles.
**Silicon:** `M` (`R = 16`, `ctx = 16384`, `K = 512`, `_regs32x512`) **11.2 us against 11.6 .. 11.8 us (1.02x .. 1.04x)**; the exact `_reg16` / `_reg32x512` take 20.1 .. 20.6 us; `T`: 63 cases (the 7 distributions x 3 modes, 12000 and 16384 columns, `next_n = 2`) with 0 wrong rows;
clustered rows take the exact fallback (28 .. 30 us, 2.4x slower than the vendor on them), which is why the form is opt-in.

#### 2.2.7 `#12` the multi-CTA sampled-pivot select for `L` (`topk_per_row_g1250_*_f32_k<K>_msamp<G>`, opt-in, silicon-validated: 0.91x .. 0.96x of the vendor kernel at `L`, section 2.2.8) — superseded by 2.2.9: promoted to the default at `L` for K 512 .. 1024

`topk_msamp_stage` (`G = ceil(ctx / 32768)` CTAs of 1024 threads, 32 columns each; `dispatch::g1250_topk_msamp_plan`; harness `--fast-topk`): the cross-CTA rendezvous of 2.2.4 is replaced by a pivot every CTA computes alone from the SAME sample (64 chunks of 64 consecutive columns at
`chunk len / 64`, 4 keys per thread, L2-hot after the first CTA; the target is `1.45 K 4096 / len + 8` in float). Each CTA filters its slice, publishes the survivors `(key, column)` and their count in its own region of the row's global lists (device-scope stores, the slots from one block scan: no
reservation atomic), releases, and takes ONE ticket (device-scope atomic); the CTA that takes `G - 1` (no spin, no co-residency: it resets the counter) acquires, sums the counts and selects exactly among the candidates (`list_select`, the code of the one-CTA form); `n_c < K`, an overflowed region (more than 1024
survivors of a CTA), `len < 8192`, a threshold bin of more than 128 keys or the clamp bin take the exact whole-row select of the last CTA (`ms_exact_row`: three 11 + 11 + 10 bit passes over the row in global memory and an emit pass: slow but exact). ABI: the one-CTA kernarg ABI + `ws` @40
(`rows (256 + 8192 G)` bytes, any contents) + `ctr` @48 (`rows 128` bytes, zeroed once; reset by the last CTA); grid `(G, rows)` / decode `(G, B, next_n)`; one launch at a time per `ws` / `ctr`. A lone CTA must not be smoke-launched (it would leave its row's counter at 1).
**Host evidence:** GV-1250 clean (tile protocol, hang-safety, buffer protocol with the counted `buf_trust` of the last-arriver publication), Lean 4 `ProtoSafe` / `AsmPathSafe` bundle (`representative_kernels_pass_lean`), 0 spills, 0 `ds_permute`, 128 VGPRs, 89 KB of LDS, 25 barriers; the CPU model runs the
`msamp` algorithm (the shared sample, the float target, the per-CTA regions and caps, the offset digit, the composite ranks, the fallbacks) over 490 cases with exact results (gaussian `R = 64` rows of 131072 columns: the fast path in 30 of 30 rows, `G = 4` or `8`; clustered and trending rows take the fallback).
Open for the next GPU window (`g1250_run.py topk L --fast-topk`, `T --fast-topk`): the `L` timing against the vendor's 38.0 us, the survivor-filter cost (2.2.6), the ticket latency; clustered rows (ties of more than 128 keys in the threshold bin) would need the two extra digit passes over the candidate list instead of the whole-row fallback.

#### 2.2.8 `#12` Sprint E1 (MI450 silicon, idle node): the two sampled-pivot selects measured and sped up (cold us, ours / best vendor kernel) — the "stay opt-in" verdict below is superseded by 2.2.9

**Correctness:** `T --fast-topk`: `_regs32x512` 44 cases, `_msamp<G>` 68 cases (7 distributions x 3 modes, ragged rows, `next_n = 2`, 8191 .. 100000 columns, G 2 .. 4, K 512 / 1024), and every other `topk` kernel of the harness (about 330 cases): 0 wrong rows, `recall_vs_fp32` 1.000000, 0 duplicate / out-of-range indices.

**Three changes** (CPU gates: the verifier incl. the tile-race and hang-safety checks, `g1250_indexer_compose -- --skip lean`; the Lean 4 bundle was NOT re-run on the changed `_regs32x512` / `_msamp<G>` kernels):
* **Release / acquire without the L2 write-back (`_msamp`)**: the CTA's survivors are device-scope `SC1` stores, so the ticket needs `fence_release_lite` / `fence_acquire_lite` (the exchange fix of 8.8 of [`g1250-moe-mhc.md`](g1250-moe-mhc.md)); the full `fence_release` wrote back the whole L2 before every ticket. `L` (`R = 64`, `ctx = 131072`, `K = 1024`, `G = 4`): **63.6 -> 24.2 us** (the exact 4-pass form 73.5; vendor 22.5).
* **Tie fast path (`list_select`)**: a threshold bin of more than 128 keys used to send the row to the exact whole-row select (clustered rows: a quantised distribution puts hundreds of exactly EQUAL keys at the threshold). Now, when every key in the bin is equal (two block scans: the sum of the keys' low 15 bits gives the mean `m` of equal keys exactly, the count of keys with a different value must be zero), the keys above the bin and the first `K - above` keys of the bin are stored straight to the output: no tie buffer, no rank finish, no fallback. Clustered `L`: **243 -> 28.8 us** (vendor 25.7), clustered `M`: 28 -> 11.8 us. A non-uniform bin of more than 128 keys still takes the exact select, and so does the 64-CTA form `_msamp64` (64 candidate entries per thread: the unrolled passes would push the register allocator past v255).
* **Cheaper survivor test (`survivor_hits`)**: `h1 = top 11 bits + 1` (0 past the row) and ONE compare `h1 > pb` replace the range compare + two selects + AND, and the slot clamps drop a compare: `M` 11.25 -> 10.3 us. A `ballot` / `v_mbcnt` / `v_bcnt` form (one scan of the wave totals instead of the per-thread counts) was tried and is NOT possible yet: the G1 re-spelling table has no gfx1250 spelling of `v_bcnt_u32_b32` and of the 64-bit ballot masks, and the encoder, hazard and lane-model entries would have to be added first. The VGPR count of `_msamp<G>` at `K = 512` fell from 144 to 128, so the `G = 2` `K = 512` kernel (1024 threads, 8 waves per SIMD) is launchable now (the host launch gate refused it before: 144 > 128).

| case | exact (default) | sampled-pivot | vendor | ratio |
|---|---|---|---|---|
| `S` `R = 1`, `ctx = 2048`, `K = 512` | `_reg8x256` **4.20** (default) | - | 4.75 | **1.13x** |
| `M` `R = 16`, `ctx = 16384`, `K = 512` gaussian | `_reg16` 20.6 | `_regs32x512` **10.3** | 7.17 | 0.70x |
| `M` clustered | - (`_regs32x512` took the 28 us fallback before) | `_regs32x512` **11.8** | 8.7 | 0.74x |
| `L` `R = 64`, `ctx = 131072`, `K = 1024` gaussian | 4-pass 73.5 | `_msamp4` **23.5 .. 24.7** | 22.5 | 0.91x .. 0.96x |
| `L` clustered | 77.7 | `_msamp4` **28.8** | 25.7 | 0.89x |

**Why they stay opt-in:** rows whose top 11 bits are shared by more survivors than the list holds (`dense`: values in [1, 1.9]; `dense_tied`; `equal`) still take the exact fallback: `M` dense 38.7 / dense_tied 42 / equal 196 us (the exact `_reg16` takes about 20), `L` dense 224 / equal 1131 us (4-pass 74). A finer pivot digit for such rows is the open work; until then the plan functions `g1250_topk_fast_plan` / `g1250_topk_msamp_plan` stay opt-in (`--fast-topk`) and the default `g1250_topk_per_row_kernel` is unchanged. (The earlier vendor reference of this section, 11.6 us at `M` and 38 us at `L`, came from a loaded node: on the idle node the vendor kernel takes 7.2 / 22.5 us.)


#### 2.2.9 `#12` Sprint E2 (MI450 silicon): the exact-pivot refinement in the one-CTA select, and the sampled-pivot forms promoted to the default (cold us, ours / vendor in the same run)

**1. `topk_samp_stage` (`_regs32x512`, `M`) refines a crowded pivot bin to the exact pivot key.** The multi-CTA form already ran `refine_pivot_masks` (`pivot_u32`: two more radix passes of 11 + 10 bits over the SAMPLE only, one block collective each, then the filter `key > pivot_u32` plus the first `MS_EQ_CAP` keys equal to it
of every thread, and the offset digit of the survivor select scaled to the sample span: `shift = clamp(floor(log2(max sample - pivot)) - 10, 0, 15)`, the exact adaptive `shift` of `list_select`). The one-CTA form now takes the same path when the sample count of the first-pass pivot bin and above exceeds two targets
(`2 samp_target(K, 8)`: 202 samples at `K = 512`; a gaussian row has a little more than the target (101) and keeps the bin-bounded filter with `shift = 15`, the same instruction path as before plus one LDS read of the base / shift words that both branches publish): a dense row (values in [1, 1.9]) puts about 340 samples in the pivot bin, a tied / equal row all 2048. The two filters differ only in the masks they hand to
the list writer, which both branches share (`emit_list`); `list_select` reads the base and the shift from LDS (`SAMP_FL + 8` / `+ 12`) instead of taking the constants `pb << 21` / 15. A row the refined filter still cannot finish (fewer than K survivors, more than the list holds, a non-uniform threshold bin of more than 128 keys) takes the exact register-resident select of the same kernel, as before.
(Threshold 3 targets, as in the multi-CTA form, left one dense row of the 16 at 342 samples against 303 and the whole launch at 35 us: the survivors of such a row are about 8 times the sample count and overflow the 2048-entry list, so the refinement starts at 2 targets here.)

**2. A latent bug of the 512 / 128-thread forms, fixed: `topk_short_stage` (rows of `L <= K` columns are copied whole, `-1` after them) stepped by 1024 threads.** In `_msamp<G>` / `_regs32x512` (512 threads) and `_reg16x128` the positions `512 ..= K - 1` of such a row were never written
(`T --fast-topk`: `topk_per_row_g1250_decode_f32_k1024_msamp4`, `R = 4`, `ctx = 700`, `short_row_bad = 4`); the stage takes the thread count of the kernel now (`topk_short_stage(b, cx, threads)`; the 1024-thread forms emit the same code as before).

**3. Promotion.** `dispatch::g1250_topk_plan` (`g1250_topk_per_row_kernel` is its kernel name, `compose::g1250_topk_per_row` its composition with `splits` = CTAs per row) chooses, for K in 512 ..= 1024 (`G1250_TOPK_SAMP_K`: the validated range): `_regs32x512` for rows of 8192 ..= 16384 columns; the multi-CTA `_msamp<G>` for rows of 65536 ..= 2^21 columns
(`G = ceil(ctx / 32768)`, `ws` `rows (256 + 8192 G)` bytes and `ctr` `rows 128` bytes: the launch rule `topk_ws` / `topk_ctr` of the graph layer, `ctr` zeroed once at allocation, returned to zero by the kernel; a launch whose `ws` or logits would overflow the 2 GiB buffer descriptors keeps the exact form); every other shape keeps the exact select
(`_reg<E>[x256]` up to 16384 columns, the 4-pass LDS-compaction select above; K = 2048 and K < 512 included). The graph layer (`fusion/rules_1250.rs`, `topk_per_row.g1250`) binds `ws` / `ctr` to those plan-owned workspaces.

| case (cold us) | before (default) | `_regs32x512` / `_msamp4` now | vendor (same run) | ratio |
|---|---|---|---|---|
| `S` `R = 1`, `ctx = 2048`, `K = 512` (default `_reg8x256`, unchanged) | - | 3.66 .. 3.80 | 4.58 .. 4.60 | **1.19x .. 1.25x** |
| `M` `R = 16`, `ctx = 16384`, `K = 512` gaussian | `_reg16` 18.9 | 8.4 | 9.8 | **1.17x** |
| `M` clustered | 19.7 | 10.3 | 14.0 | **1.36x** |
| `M` dense | 30.1 (sampled: 35.8) | 14.0 | 15.3 | **1.09x** |
| `M` dense_tied | 34.5 (sampled: 40.2) | 18.5 | 18.8 | **1.01x .. 1.03x** |
| `M` equal | 185 (sampled: 194) | 31.9 | 60.0 (`torch.topk`) | **1.88x** |
| `L` `R = 64`, `ctx = 131072`, `K = 1024` gaussian | 4-pass 73.7 | 18.4 | 41.3 | **2.25x** |
| `L` clustered | 77.6 | 22.9 | 63.0 | **2.76x** |
| `L` dense | 185.6 | 26.8 | 72.7 | **2.71x** |
| `L` dense_tied | 185.9 | 39.8 | 107.4 | **2.70x** |
| `L` equal | 502 | 67.7 | 515 (`torch.topk`) | **7.6x** |

(The vendor kernel of this run is slower than the 7.2 / 22.5 us of section 2.2.8's quieter node: another job was running on a different GPU of the same node; every row above compares the two kernels inside the same run, 5 distributions each.) `S` / `M` / `L` rows of the five distributions: 0 wrong rows, `recall_vs_fp32` 1.000000.
**Correctness (`T --fast-topk`, 0 FAIL, 0 wrong rows, 0 duplicate / out-of-range indices in every case):** `_regs32x512` 42 cases at `K = 512` and 42 at `K = 1024` (12000 / 16384 / 9000 columns, 7 distributions x 3 modes, ragged rows, `next_n = 2`), `_msamp<G>` 66 cases at `K = 512 / 1024` + 21 at `K = 512`, `G = 3` (70000 columns), after the short-row fix, the 256-thread `_reg8x256` (21) and the 1 / 2 / 4 / 8-register exact forms (76).
The distribution that sets the margin is `dense_tied` at `M` (18.5 vs 18.8 us): sixteen distinct values, each held by about 1024 of the 16384 keys, so the refined filter stores `min(count, 2)` of the equal keys of each thread and the survivor select works on a list that is almost all ties.
