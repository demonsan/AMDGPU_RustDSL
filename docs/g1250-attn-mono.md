# gfx1250 Attention Mono (experimental)

Use the smallest covering kernel: `dsv41_attn_mono_g1250_bm{16,48,80,96,128}` for 1–128 rows, optionally with `_w8`, `_nopf` or diagnostic `_stamps`.
The unsuffixed alias still means BM96. The argument buffer is 288 bytes. Allocate per stream:

* **68 MiB** for BM16 through BM96, **90 MiB** for BM128. Size by compiled bucket, not the actual number of rows. When sharing the allocation across buckets on one stream, allocate the maximum.
* 64 zero-initialized int32 synchronization words. Reuse tickets only for consecutive launches on the same stream with the same ticket layout. Do not share counters, workspace or writable SWA rows between concurrent launches.
* Distinct valid SWA output slots; a negative slot skips the write.

## Optimization overview (W16)

**Keep stock as the default.** BM128 `route_hw` is opt-in only. It was faster in all 40 standalone crossed samples without repacking. No weight placement established a net gain over routing alone. See the [standalone timings](#standalone-stock-vs-route_hw) and the [Simplified Chinese walkthrough of AID-aware scheduling and inter-stage affinity](g1250-attn-mono-aid.md#aid-感知调度与阶段间亲和性).

One persistent dispatch runs all seven [stages](../crates/amdgpu-stage/src/g1250_attn_mono.rs). The [kernel builder](../crates/amdgpu-kernels/src/mono/mod.rs) connects them with full or half-grid rendezvous. Projections issue non-temporal weight loads before waiting on activation transfers so the two streams can overlap.

| Stage | Fused work | Ownership and reuse |
|---|---|---|
| S0 | Attention mHC: mix four streams, project gates with BF16 high/residual weights, apply attention RMSNorm (5,120) and pack MXFP8. | Each cluster reduces ten 32-column tiles locally. Producers keep their columns in registers until global row statistics arrive. |
| S1 | WQKV_A, Q (1,280) and KV (512) RMSNorms, Q packing, KV RoPE and SWA write. | 14 clusters project while two finish S0 gates (separate 20,480-wide gate RMS and Sinkhorn). Row owners sum ten K splits into norm registers and save rotation phases for reuse. |
| S2 | WQ_B expands Q to 64 heads and applies RoPE inline. | Four workgroups (a Quad) share Q input and scales by TDM multicast. Contiguous 16-head outputs feed S3. |
| S3 | Sparse MLA: masked, max-shifted softmax; combine four splits in FP32 with the sink in the denominator, then inverse RoPE and block-32 quantization. | Multicast Q across KV splits. Share gathers only for compatible rows, preserving each mask down to a single-row fallback. BM128 limits PV work to two rows at a time. |
| S4 | Grouped WO_A and inline MXFP8 quantization. | Keep all four K splits of each output tile in one cluster. Pad LDS rows to avoid bank conflicts and pack six slabs for S5. |
| S5 | WO_B produces FP32 partials; a uniform branch skips unused K-tail work. | Each logical half owns three K splits × 40 output tiles. Quads multicast each input slab and its scales. |
| S6 | Fuse the six-way FP32 sum across both halves into the BF16 seam, FFN mHC and FFN RMSNorm (5,120). | Tile owners normalize their columns; spare workgroups compute the gate RMS and 20-round Sinkhorn. No separate WO_B reduction launch. |

**Routing window.** Only S2–S5 [remap logical cluster IDs](../crates/amdgpu-stage/src/g1250_attn_mono/aid.rs) under `route_hw`. Each eight-cluster half keeps its own heads and reuses its own scratch between half-grid rendezvous. Physical Quads stay intact; raw IDs return before the full S5→S6 rendezvous. Only strictly intra-cluster scratch uses SE scope, not cross-cluster data or SWA.

**Upper PV (BM128 W16, split API only).** The opt-in `dsv41_attn_mono_g1250_bm128_pv_hi_hw` changes only the upper part of S3's internal FP32 handoff, not grouped S3→S4 activations or weights. Verification succeeded; both timing processes were excluded in full. See the [address map, `run_pv_only` API and evidence limits](g1250-attn-mono-aid.md#upper-pv-only-implemented-opt-in).

* **[Joint AID placement](g1250-attn-mono-aid.md#joint-aid-placement) (BM128 W16).** One verify-only attempt for 9-TDM `_joint_hw` completed **19 in-process parity calls against the [local reference](#numerics-and-validation)**: five shared cases (including the adversarial case), two BM128 controls (stock and `route_hw`) and six per orientation (`local`, `remote`). Immediate postflight showed another client and its queues, so exclusive access could not be confirmed. **EXCLUDED from qualification.** No timed process ran. The observation establishes neither contention nor any performance effect.

  The 27-TDM `_joint_qy_hw` is static only and was never loaded or run. The [v2 shim](../tools/mi450/g1250_fam_attn_mono.py#L262) rejects the static-only name on load and dispatch. Before calibration, [`run_joint_only`](../tools/mi450/g1250_mono_joint.py#L148) checks the actual HIP kernel name of each of seven distinct, valid live handles (stock BM16/48/80/96/128, BM128 `route_hw` and BM128 `joint_hw`) against its expected symbol. The caller must still verify and retain each expected code object (CO) and its loaded module throughout the run.

**Evidence limits.** Timings compare whole kernels, not isolated gains from fusion, multicast, scheduling or cache locality. BM128 W16 uses `reorder,ldshoist` and register compaction; check cluster metadata, 320 KiB LDS, ≤256 VGPRs and zero private scratch. Passing these checks or reducing static instruction counts does not predict latency.

### Numerics and validation

The four learned RMSNorms above use `1e-20`. Q normalization happens **before WQ_B**. There is no additional per-head norm after it.

**Uncorrected discrepancy: mHC gate statistics only.** The separate gate RMS over 4 × 5,120 = 20,480 values uses `rsqrt(mean(r²) + 1e-6)` in both [Rust](../crates/amdgpu-stage/src/g1250_attn_mono.rs#L810-L813) and the [local `delayed_seam_mhc_ref`](../tools/mi450/g1250_fam_attn_mono.py#L614). The published DeepSeek-V4.1-Flash reference (revision `314113f8a7da`, `inference/model.py` lines 950–957 and `config.json`) uses `norm_eps=1e-20` here; `hc_eps=1e-6` is for HC/Sinkhorn. Local parity cannot detect this shared discrepancy. It is independent of BF16 approximation and routing; no fix, model equivalence or timing effect is claimed.

[`verify_bucket`](../tools/mi450/g1250_fam_attn_mono.py#L1328) requires exact repeat outputs and untouched SWA rows; weight placement checks W/SW byte round trips. Stock and candidates use the same local reference. Agreement is tolerance-based (output cosine thresholds and worst-token MLA relative L2 < 0.05), not bitwise FP32 agreement.

## Mandatory launch protocol

Use the dedicated launcher in `tools/mi450/g1250_fam_attn_mono.py` on an exclusively available compatible GPU. Hold the common shared-node lock exclusively and enforce hard timeouts for **all** device work, including probes and verification. The grid is 256 workgroups of 512 threads by default (256 threads for `_w8`), 320 KiB LDS per workgroup, cluster shape **(16,1,1)**. The generic `amdc gen-host` refuses cluster-only kernels: the group count alone does not specify shape or residency requirements. There is no non-cluster fallback.

1. Check metadata including cluster count, the per-wave VGPR limit (256 by default, 512 for `_w8`) and zero private scratch. Run the no-TDM coordinate and 16-leader rendezvous probe directly and in a graph. This screens for an incompatible launch; it cannot guarantee residency of a later dispatch.
2. The Mono kernel uses the same bounded rendezvous. A timeout increments sticky word 63. All participants continue through the remaining barriers to avoid stranding peers. On any timeout, discard **all** outputs, including modified SWA slots, and reinitialize the affected state before reuse. The harness checks the error word and the variant's ticket pairs after verification launches and replay batches.
3. Verify repeated identical inputs and graph replay with changed inputs on the same allocations. One query in the changed-input test reads only a newly written SWA slot. Device-scope reads of the selected tail descriptor match the device-scope SWA publication.

## Work ownership

The default 512-thread family enables `mode2` (`SCHED_MODE = 2` with `s_wait_alu`), `sched_xdl_nostall` and `wmma_reuse`. The optional `_w8` variant runs 8 waves per workgroup and uses `s_set_vgpr_msb` to address up to 512 VGPRs per wave. It keeps Q in 128 VGPRs across MLA passes so `MLA_P` and `MLA_KV` can reuse Q's LDS space.

* The older default W16 BM128 kernel managed register lifetimes and kept LDS immediate offsets constant and `< 65536` using paired A-tile bases, lazy weight-offset emission, shared scalar `soffset` for reduction loads and a workgroup-uniform WO_B K-tail branch. This kept BM128 within the 256-VGPR budget under `reorder,ldshoist` and cut full-drain `s_wait_alu` instructions (`va_vdst(0)` + `vm_vsrc(0)`) from 1,027 to 266 (-74.1%). This historical count covers only full drains, not total `s_wait_alu` instructions or a measured speedup.
* The default 512-thread family spreads 160 mHC column tiles evenly across all 16 clusters. Each cluster reduces partials from 10 workgroups, one per tile. Stage 6 runs the 20-round Sinkhorn on the remaining 6 workgroups per cluster. `_w8` retains the 10-cluster mHC layout. The projection approximates FP32 weights with BF16 high and residual parts. Parity is tolerance-based, not bitwise against FP32 GEMM.
* By default in Stage 1, clusters 14 and 15 run the deferred attention Sinkhorn while the other 14 compute QKV. Default DualRMSNorm then stripes rows across all 16 clusters (`wg_in_cluster * 16 + cluster_id`).
* In the default family, strictly intra-cluster scratch handoffs (`SCR_MHC_PART`, `SCR_MLA_O`, `SCR_MLA_ML`, `SCR_WOA_PART`) use `SCOPE_SE` (`RW_SE`) with `cluster_barrier`. Cross-cluster scratch and `win_kv` retain `SCOPE_DEV` (`RW_DEV`).
* By default, Stage 2 writes `SCR_Q_ROPED` in contiguous 16-head slabs so Stage 3 can multicast each group in a single TDM tile. Stage 3 gathers ten KV row slots per wave per pass, issuing 20 B128 loads before the first dependent LDS store (160 slots per WG, including masked slots). Stage 4 uses `(256, 8)` TDM row padding to avoid 4-way LDS bank conflicts.
* By default, projection tensor loads are scheduled to overlap non-temporal weight streams. Stages 2, 3 and 5 use 4-WG Quad TDM multicast for QR and its scales, 16 heads of Q per row, and the WO_A output and its scales, respectively. Only `wave == 0` in each workgroup issues requests, with identical contiguous 2D slices and the same Quad mask across all four workgroups. Cluster barriers bracket these regions. The compiler checks cluster declarations and descriptor dependencies; this is not a measurement of multicast savings.
* **Multicast safety:** For `tensor_load_to_lds` with a nonzero `wg_mask`, keep `TdmCpol` at `th = 0, scope = 2`. Never use `TH_LOAD_RT_NT` (`th = 5`) for multicast: it can hang the GPU.
* Two logical groups of eight clusters own heads 0–31 and 32–63. Each reuses only its own half of the dead FP32 split workspace. This does not imply physical placement or guaranteed L2 residency.
* Each MLA group covers 1 row (BM16), 6 (BM48/80/96) or 8 (BM128). For each 160-key split, the largest compatible aligned group is chosen: 8/4/2/1 or 6/2/1 rows. Masked indices do not constrain sharing. Each query retains its own mask. Default BM128 computes PV in two-row windows restricted to the current pass. The Stage 3 split-combine uses coalesced reads to combine four outputs in FP32 with the attention sink before inverse rotation and block-32 quantization.

## Opt-in BM128 W16 experiments

`--bm128-experiment MODE` selects `dsv41_attn_mono_g1250_bm128_MODE` only for the compiled BM128 bucket. Smaller buckets stay stock. Do not combine with `--suffix` (including `_w8`, `_nopf`, `_stamps`) or `--cluster-check-only`.
With an experiment, `--compile-only` builds and checks just that symbol without reading a profile, probing or launching. Use `--verify-only` for parity without timing.

| MODE | Change from default W16 |
|---|---|
| `route` | Route logical clusters in S2–S5 only; keep stock layouts. |
| `aid` | Route and place WoA weights, activations and both sets of scales. |
| `gl2` | Change only WoA W/SW buffer loads from `COLD_NT` to `RW_DEV`. No TDM policy change or cache pinning. |
| `aid_gl2` | `aid` plus the `gl2` load policy. |
| `s5` | Redistribute WO_B work by whole Quads within each half. |
| `aid_s5` | `aid` plus the `s5` schedule. |
| `kcluster` | Separate S0→1 K ownership experiment; stock layouts, no routing. |

### Routing and placement

`--aid-profile PATH` is required at runtime for the three placed modes (`aid`, `aid_gl2`, `aid_s5`) and optional only for `route`. Without it, `route` uses identity `(b,F) = (3,0)` as an overhead control, not evidence of locality.
Measure cluster homes externally under the same SPX/NPS1 execution conditions, matching direct launches, streams and graph replay. TTMP IDs, pointers and ordinary grid rotation do not identify homes.

* JSON fields: `schema` = `mono.cluster-home/1`, `basis` = `aiter.probe_phase`, `grid` = 256, `threads` = 512, `cluster` = `[16,1,1]`. `direct` and `replay` each contain at least two samples. All samples must agree exactly: 16 integer bits in cluster order, split 8:8.
* Cluster pairs differing only in bit `b` must have opposite homes. Deleting `b` gives the rank; `F` flips domains per rank. All 1,024 keys are permutations, but only 942 of 12,870 balanced partitions fit. `--aid-reverse` (placed modes only) complements `F` without changing placement.
* **All or nothing:** the launcher decides before candidate capture. A missing required profile, invalid supplied profile, unrepresentable route or failed confidence check on any allocation triggers `[SKIP]`, as does a missing page probe for placement. Every rotation then uses the original clustered BM128 kernel and stock layouts. Check `candidate_skipped` in timed results. HIP errors and failures after selection are not retried.

The 288-byte kernarg keeps the first 284 bytes unchanged. Routed symbols take `aid_control` (i32) at byte 284: `b[29:28]`, `F[27:20]`, page phases `W[15:0]`, `SW[16]`, `A[18:17]`, `SA[19]`, high two bits zero. `route` zeros the phases; unrouted symbols retain zero padding. The launcher checks argument metadata and rejects legacy `aid_phases` table binaries despite the same padded size.

* Placement assumes aligned 2 MiB pages with paired 16 KiB granules. The optional AITER `probe_phase` must return one bit per page (first page low), zero weak pages and eight finite class agreements in `[0.90, 1]`.
* Probe the live 90 MiB scratch allocation (three pages starting at 80 MiB) and a distinct 17-page store per cold rotation (16 pages of preshuffled W, then 32 KiB of SW). Pack each rotation's control from its own store and the matching scratch phases. Reprobe on reallocation, never during capture.
* The host scatters W/SW and checks the byte round trip. S3 writes and S4 reads the same placed A `[8,4,128,1024]` and SA `[8,128,128]` at 80 and 84 MiB. For parity, gather both by logical granule and transpose A's split and row axes before reshaping to `[8,128,4096]` and dequantizing.

### First calibration gate (BM128 W16, diagnostic only)

**Gate rejected: default-stream replay labels drifted despite repeatable page readings.** No calibrated profile was assigned, no `aid*` kernel was run or timed, and unplaced behavior is unchanged.

`tools/mi450/g1250_mono_calibrate.py` provides observer and page diagnostics only. CPU preflight: check `python/tests/test_mono_calibrate.py` and the nearby Mono tests; build `tools/mi450/g1250_mono_observer.hip` separately with `clang++ -O3 -x hip --offload-arch=gfx1250 -fPIC -shared --hip-link`. Inspect the device object for 327,680 B static LDS, 512-thread bounds, no spills/private scratch and the ID message immediately followed by its wait. The 288 B explicit argument is not Mono's ABI; HIP can append implicit arguments.

The original `hipLaunchKernelExC` direct checks passed, but graph replay reported `[256, 240, 0]` (arrivals, coordinate errors, timeouts). That batch was excluded. A documented ROCm runtime capture issue can cause the capture hook to lose cluster dimensions. Mono's `hipDrvLaunchKernelEx` path with explicit `(16,1,1)` clusters for direct launch and capture restored coverage with unchanged observer device `.text` and metadata. Each collection resolves `observe` with `hipGetFuncBySymbol` on the current device before capture and retains the handle, packed arguments and output buffers through replay. Require exactly one hit per expected coordinate and `TTMP6[15:12] = 15` (`nwg_x − 1`) in every record, even when all workgroups arrive.

Under the [exclusive lock and hard timeouts](#mandatory-launch-protocol), keep the actual Mono `verify_cluster_launch` preflight separate. Use an indexed current CUDA device and sample each current stream independently:

* `lib = load_observer(path)` binds a prebuilt library. `observe_smoke(lib, device)` checks one direct cluster first. `observe(lib, device, *, samples=4)` includes that smoke, then ≥4 direct and ≥4 real graph replays of 256 WGs. Each dispatch resets contiguous int32 slots `[groups,4]` (hits, TTMP9, TTMP6, observation) and status `[3]` (arrivals, errors, timeouts) outside capture. All 16 WGs per cluster must agree on bit 18. `direct` and `replay` report `labels` `[samples,16]`, `stable_slots` and `fit`; the joint `key` is only a candidate after 16 stable slots and a representable 8:8 split.
* `probe = load_probe(path)` requires the separately supplied MIT-licensed AITER probe `aiter/ops/flydsl/kernels/iod_loc_probe.py` at `9dc743fd25b3f2514d78e5761055db91982e1af0` (SHA-256 pinned) and compatible installed dependencies. Call `m.probe_store(device, probe, scratch=...)` serially outside capture. Each `probe(window)` sweeps 1 GiB, then returns `(phase, weak, agree, rotations)` with every page XORed by that call's fresh `label_xor` into the observer basis. `probe.evidence` retains successful readings. Compare repeat readings on the **same live** flat, aligned uint8 windows: scratch `data[80<<20:86<<20]` and weights `data` (34 MiB).
* `check_current_path(lib, device, probe_path, *, samples=8)` (host-tested only) loads the pinned source with `load_probe(probe_path)` and uses the sibling launcher's `probe_store` internally. On one stream it calls `observe`, reads scratch twice and one weight store twice with the same probe, then calls `observe` with both stores live. It returns `before` and `after` observations only if both complete series agree on one key and both trusted readings per window match in address, byte extent, device and phases. This checks viability only. Never reuse bits after reallocation, pool streams or promote a snapshot to a profile.
* Keep stock on `CalibrationUnavailable`; the wrapper's `.report` retains available observations for comparison. Stop on HIP, coverage or residency errors (`RuntimeError`); do not retry.

**Measured with the split calls, not the wrapper.** Three streams sampled separately (8 direct + 8 graph replays each) had 16, 8 and 4 stable cluster slots out of 16 respectively. A separate default-stream series used the same counts before and after the page checks. Both reads of each live window matched: 3 scratch pages at `[80,86)` MiB in the 90 MiB allocation (`0x0`) and 17 weight pages (`0xf0f0`), low page first. All four reads had zero weak pages, minimum class agreement 1.0 and fresh `label_xor=1`.

All 80 checked full observer launches individually fit `b=2`, but `F` varied. On the default stream both paths initially gave `F=0x11` and all eight subsequent direct launches still did. The final eight replays gave `0x11` five times, `0xff` once and `0x33` twice, leaving only **4/16** slots stable. For those replays alone, fixing `F=0x11` would mismatch **20/128 observer cluster visits** (12 + 4 + 4). This is a label comparison, not measured traffic or production placement. It establishes neither the cause of drift nor a universal mapping.

### Dynamic F falsification (BM128 W16, diagnostic only)

**Frozen prediction, not admission.** The paired bit `b=2` came from 80 earlier independent cluster-observer dispatches that did not record HW_ID2. The polarity `xor=1` was frozen before collection based on earlier AITER page probes. Neither set of observations counted as predictor tests. Constant-key runs alone do not validate dynamic prediction. For each wave read `v = HW_ID2[5:0]` (queue and pipe), set `t = (4 - (v >> 4) - (v << 2)) & 7` and predict `(((c + t) & 7) >> 2) ^ 1` for cluster `c`. Compare with the same dispatch's independent `(SE_AID_ID >> 18) & 1` for that WG. Never infer `v` from labels or tune the rotation, paired bit or sign.

For `b=2` and polarity `1`, the equivalent direct domain calculation is `d = (((c - (v >> 4)) & 7) >> 2) ^ (v & 1)` (subtraction modulo 8). Deleting bit 2 gives `rank = (c & 3) | ((c >> 1) & 4)`.

Use `load_observer` with the updated binary, the same offline object checks, exclusive lock and hard timeouts as above. Also verify wave32 and `s_getreg_b32` (`hwreg(24, 0, 6)`, encoding `0x2818`) on the all-wave path before the first barrier. Only the explicit `(16,1,1)` driver launch is supported: 512 threads, 320 KiB live LDS, unchanged bounded agent-scope arrival hold, no TDM or timestamps. In the 288-byte observer argument `reserved[0]` at byte 20 selects exactly 0 or 16 extra words per WG. The default stays `[groups,4]`; dynamic slots are `[groups,20]` with the same header followed by `((wave + 1) << 8) | v` for waves 0–15. A zero reading is valid; a zero word is missing.

`g1250_mono_calibrate.py` exposes Python functions, not a CLI. Import `g1250_mono_calibrate` and call its functions outside capture on one indexed current device and current stream. The reported runs first used the original no-TDM `verify_cluster_launch` preflight separately. They did not import AITER or launch an AITER page probe or production Mono kernel.

* `observe_dynamic_smoke(lib, device)` checks one direct 16-WG cluster, including uniform `v` over 256 tags, and returns `{v, labels}`. This is not a predictor test.
* `observe_dynamic(lib, device, *, samples=8, graph_nodes=1)` automatically runs that smoke first. It returns `{smoke, direct, replay}`. For integer `samples` in 1–16, collect that many direct 256-WG dispatches and that many replays of **one** graph with exactly 1 or 16 consecutive observer nodes (at most 272 full dispatches). Each node has distinct slots, status and packed arguments retained through graph reset. Zero all outputs outside capture before each replay, synchronize and check every node before the next replay. `direct` records have a zero-based `sample`; `replay` is flat in zero-based `(replay, node)` order.
* Full records compare **4,096 wave tags and 256 WG observations**. Require one raw `v`, even when different tags predict identical bits. For nonuniform readings `v` and `predicted_f` are null and `v_histogram` gives counts by decimal value. `labels` contains 16 observed bits, each unanimous across 16 WGs. `predicted_f` repeats the first four predicted bits in both nibbles, cluster 0 low. `observed_f` packs actual clusters `0–3,8–11` low to high only for an 8:8 split with every `c` opposite `c ^ 4`; otherwise it is null. `wave_mismatches` counts wrong individual predictions and `wg_mismatches` counts WGs with any wrong wave.
* `decision` is `match` with null `reason`, or `counterexample` with `nonuniform_v`, `not_paired_b2` or `prediction_mismatch`. Retain counterexamples and continue. Stop on HIP, coordinate, shape, duplicate, timeout, malformed/missing tag, smoke or within-cluster agreement failures; never use a majority or retry.

**Observer results.** The primary process used a single-node graph and the independent holdout process a 16-node graph. Each used 3 streams, with 8 direct dispatches and 8 graph replays per stream. Counts include each replayed node as one full dispatch.

| Raw `v` → observed `F` | Primary (48) | Holdout (408) |
|---|---:|---:|
| `0x01` → `0xff` | 5 | 66 |
| `0x10` → `0x11` | 34 | 212 |
| `0x20` → `0x33` | 2 | 112 |
| `0x30` → `0x77` | 7 | 18 |

All **456 full dispatches** matched the frozen test, with 0 within-dispatch raw `v` disagreements across 1,867,776 checked wave tags. In the holdout, `v` changed between **0/360** adjacent node pairs within the 24 replays but between **7/21** adjacent replay pairs on the same stream.

Fixing `F=0x11` would mismatch **1,508/7,296 observer cluster visits**. This counterfactual compares labels, not traffic or speedup.

The 4 distinct raw `v` values covered only 4 of 8 rotations. No pipe appeared with both queue parities, so the observations cannot isolate the parity effect or guarantee a universal mapping. The static gate remains rejected. These results authorize no profile or launch. No production path changed.

### Dynamic HW routing and placement (`route_hw`, `aid_hw`, split API only)

This earlier BM128 W16 comparison used two split-API symbols from `g1250_mono_queue.HW_MODES` with `g1250_mono_dynamic.run_placed`. The legacy single-kernel CLI accepts neither.

* `dsv41_attn_mono_g1250_bm128_route_hw`: 284 B payload, 288 B padded, no extra argument.
* `dsv41_attn_mono_g1250_bm128_aid_hw`: `hw_placement` (i32) at byte 284, range `0..(1<<21)-1` inclusive. The low 20 bits hold W/SW/A/SA page phases; bit 20 reverses direction on the same binary.

Before S0, only raw WG0 wave 0 reads `v = HW_ID2[5:0]` once with `s_getreg_b32 hwreg(24, 0, 6)`. One `SCOPE_DEV` B32 store writes `0x400 + 8*v + rotation` to words 0 (current tag) and `1 + v` (sticky seen slot) in 65 reserved dwords at `90 MiB - 512 B` in scratch. After the existing full S0→1 rendezvous, each wave loads word 0 once and masks it with `& 7`. All 4,096 waves use one permutation with no new atomics or barriers.

`check_sync` checks tickets first, then calls `queue.validate_hw_history` on all 65 words. Only the observer-validated keys `{0, 1, 16, 32, 48}` are accepted (rotations `{0, 4, 7, 6, 5}` respectively). Any of the other 59 keys or any mismatch discards the batch.

Initial placement runs rejected `v=0` (pipe 0, queue 0, tag `1024`). In a diagnostic replay an extra observer node followed the candidate. All 4,096 **observer** waves read `v=0` and all 256 observer WGs matched `F=0x00`. This extends the observations to both queue parities on pipe 0 (`0x00` → `0x00`, `0x01` → `0xff`). The candidate recorded only the elected wave's key, not per-WG placement. That diagnostic run was not timed for comparison.

#### Standalone `stock` vs `route_hw`

All standalone comparisons used a single gfx1250 device environment (ROCm 10.1 userspace, no profiler), M = BM = 128, W16. Each run compared stock to itself (A/A) and stock (A) to `route_hw` (B) with 16 weight rotations, six graph replays per block and 16 pairs crossed over two activation endpoints. A and B are the **separate event-block medians** in us per dispatch from A/B, not times inferred from percentages.

| `seq_len` | A: stock (us) | B: `route_hw` (us) | Crossed B/A (%) | Stock A/A signed (%) | A/A noise (%) |
|---|---:|---:|---:|---:|---:|
| 8 (primary) | 112.70 | 109.77 | -2.691 | -0.079 | 0.079 |
| 8 (repeat) | 112.45 | 109.69 | -2.442 | -0.104 | 0.148 |
| 4 | 119.09 | 117.17 | -1.268 | +0.005 | 0.065 |
| 2 | 131.89 | 130.68 | -1.098 | +0.084 | 0.120 |
| 1 | 160.87 | 159.55 | -0.918 | +0.049 | 0.161 |

Here and in `run_placed`, signed percentages are medians of eight geometrically matched crossed changes computed from unrounded blocks, not ratios of the displayed medians. **Positive means B was slower.** Noise is the median absolute crossed change, not subtracted. `route_hw` was faster in 40/40 crosses. This is a whole-variant comparison: [stock and routed code differ](#bm128-w16-wq_b-and-wo_b-weight-only-placement-split-api-only), so the timing difference cannot be attributed to locality alone.

#### `run_placed`, `seq_len=8`

Three independent processes, each with 19 parity calls. The reported ~1.72–1.76 s of calibration includes five observer checkpoints, loading the probe, allocating the stores and probing each live store twice. It excludes repacking and is outside the timed intervals. `route` denotes `route_hw`; forward and reverse use `aid_hw`.

| Comparison (A vs B) | Run 1 | Run 2 | Run 3 | Timing notes |
|---|---:|---:|---:|---|
| `stock_aa` | -0.178 | -0.450 | +0.033 | Stock control |
| `forward_aa` | -0.058 | -0.050 | +0.034 | Forward control |
| `forward_vs_reverse` | +1.811 | +1.244 | +1.482 | Reverse slower in 24/24 crossed pairs |
| `stock_vs_forward` | -2.171 | -2.721 | -2.457 | 1 spike in run 1 only |
| `route_vs_forward` | +0.685 | -0.192 | -0.165 | 1–3 transient ~149–167 us blocks per run |

**Routing without repacking** (`_route_hw`) reduced latency by 2.44–2.69% at `seq_len=8` and 0.92–1.27% at `seq_len=4/2/1` without page probing or ABI expansion. With the same `_aid_hw` binary and weights, reversing direction raised latency by 1.24–1.81%. This is consistent with the WoA locality hypothesis, not proof of the mechanism. Every `route_vs_forward` run contained spikes; the data do not establish an incremental gain from repacking. The last timed tag and cumulative keys cannot identify the cause of a slow block. Assembly and CO SHA-256 hashes were unchanged for the 15 pre-existing kernels checked in that comparison. Stock remains the default.

CPU tests: `python/tests/test_mono_hw.py`, `python/tests/test_mono_dynamic.py`, `crates/amdgpu-stage/src/g1250_attn_mono/aid.rs` and `crates/amdgpu-kernels/tests/attn_mono_1250.rs`.

### BM128 W16 WoA weight-only placement (split API only)

The earlier `aid_hw` test could not isolate W/SW placement: it also changed the activation layout, and its reverse bit reversed logical task routing.
The AITER MoE principle (`iod_locality.py`, revision `11f655c68703`) is to place weights at load time according to which domain is scheduled to consume each output column.
WoA keeps its native MXFP8 format, not the MoE packing: each preshuffled W granule spans 16 outputs × 1024 K (16 KiB). The host scatters W and its scales (SW) in 16 KiB units to the predicted domain (`local`).

`dsv41_attn_mono_g1250_bm128_woa_w_hw` keeps the `route_hw` dynamic S2–S5 scheduling algorithm, baseline linear S3/S4 A/SA scratch, TDM and cache policies.
Only S4 W/SW addressing changes. The 17-bit `woa_weight_map` (i32 at byte 284) holds W page phases in bits 0–15 and SW in bit 16.
The opposite-domain control (`remote`) complements all 17 bits for **both host scatter and kernel decode**, using the same binary without reversing task direction.

After the dedicated no-TDM `verify_cluster_launch` preflight, call `run_weight_only` in `tools/mi450/g1250_mono_weight.py` with exactly seven distinct, verified handles: stock BM16/48/80/96/128 plus BM128 `route_hw` and `woa_w_hw`.
Each process passed 19 parity calls covering both orientations, including changed SWA. Host tests: `python/tests/test_mono_weight.py`.

* **Initialization, not per inference:** 1.468 s (primary) and 1.452 s (holdout) included probe loading, aligned allocation and two probes of each of 32 measurement stores, excluding scatter and observer checks.
* Two independent 16-store banks stay with activation endpoints X/Y, not roles A/B. At crossover, retire both graphs before repacking and byte-checking both banks in place outside capture and timing. `route_hw` uses aligned linear W/SW in those same pools; all other weights are shared unchanged.

Two independent processes on one shared gfx1250, M = BM = 128, `seq_len=8`. Each comparison produced eight crossed samples from 16 pairs.
Route A/A noise is the median absolute crossed change. A/B reports the median signed change from geometrically matched B/A ratios, not a ratio of medians. **Positive means B was slower.** No A/A subtraction. Counts show how often `local` was faster.

| Process | Route A/A noise | `route_vs_local` (local = B) | `local_vs_remote` (local = A) |
|---|---:|---:|---:|
| Primary | 0.125% | −0.053% (5/8) | +0.450% (7/8) |
| Holdout | 0.158% | −0.118% (6/8) | +0.367% (6/8) |

Local beat remote in 13/16 crossed samples and linear routing in 11/16, but both net reductions including map decoding were smaller than A/A noise. **No net gain over routing alone was established.** These timings identify no causal mechanism and do not generalize beyond the tested shape, device and observed keys.

### BM128 W16 WQ_B and WO_B weight-only placement (split API only)

After `verify_cluster_launch`, call [`run_weight_only(shim, handles, device, observer, probe_path, *, projection="woa", verify_only=False, seq_len=8)`](../tools/mi450/g1250_mono_weight.py) with `projection="wqb"` or `projection="wob"` separately. Pass exactly seven distinct verified handles per call: stock BM16/48/80/96/128, BM128 `route_hw` and the selected symbol. No combined mode or CLI aliases.

| `projection` | Exact symbol | i32 at byte 284 | W ownership for placement |
|---|---|---|---|
| `"wqb"` | `dsv41_attn_mono_g1250_bm128_wqb_w_hw` | `wqb_weight_map` | S2 output-head half; pack four 4 KiB K tails per 16 KiB unit. |
| `"wob"` | `dsv41_attn_mono_g1250_bm128_wob_w_hw` | `wob_weight_map` | S5 input K half; keep the split-tail and inactive-workgroup masks. |

Only the selected W and SW move. Routing, linear activation scratch, other weights, TDM and cache policies stay as in `route_hw`. Timed X/Y endpoints each keep an independent bank of 16 double-probed stores. Retire graphs before swapping roles and repacking in place; check bytes outside timing. Each store has 21 aligned 2 MiB pages: 40 MiB W followed by a dedicated SW page. Linear SW is **40 KiB**; placed SW is **64 KiB** including zero padding. The [launch word](../tools/mi450/g1250_mono_queue.py) uses bits 0–19 for W phases and bit 20 for SW, all higher bits zero. `remote` complements all 21 bits at **both host scatter and kernel decode**, never the task route.

**Historical static assembly manifest (before the backend update), not timings.** `asm_lines` counts recognized static instruction lines, not bytes. `wait_alu` counts all `s_wait_alu` instructions, not just full drains. In that manifest, ordinary BM128 W16 stock used 256/80 VGPR/SGPR, 11,432 such lines and 561 total `s_wait_alu` instructions.

| BM128 W16 | `asm_lines` | VGPR/SGPR | `wait_alu` | `s_load` |
|---|---:|---:|---:|---:|
| `route_hw` | 11,543 | 256/75 | 566 | 36 |
| `woa_w_hw` | 11,561 | 256/75 | 566 | 37 |
| `wqb_w_hw` | 11,568 | 256/75 | 571 | 37 |
| `wob_w_hw` | 11,576 | 256/75 | 570 | 37 |

All four use 512 threads/WG, 320 KiB LDS and zero private scratch. Static counts also match: 341 buffer loads, 73 buffer stores, 9 TDM, 27 `buffer_atomic_add_u32`, one `s_getreg_b32` and 127 `s_barrier_wait` instructions (not dynamic rendezvous). In that earlier weight-only 20-object comparison, **18/18** prior objects matched both assembly and code-object hashes.

**Timing admission (M = BM = 128, W16, `seq_len=8`).** Each completed process passed 19 local parity calls, including both placements and changed SWA. One verify-only process per projection preceded timing. Timed processes used 16 pairs × six replays per block for each of `route_aa`, `route_vs_local` (net, including decode) and `local_vs_remote` (same binary).

The predeclared rule required every event-block mean ≤130 us per dispatch, finite positive times and clocks, a wall/event median gap **<10%** of the event median per leg, and route A/A median absolute crossed change ≤1%. A net win required two qualified processes per projection, **each** with a negative `route_vs_local` crossed median larger in magnitude than its own A/A noise and a negative majority of crosses.

| Projection | Timed process | Route A/A max (us) | A/A noise | Additional diagnostics (us) |
|---|---:|---:|---:|---|
| WQ_B | 1 | 176.49 | 0.252% | — |
| WQ_B | 2 | 162.86 | 0.592% | Second A/A spike 143.69 |
| WQ_B | 3 | 156.20 | 0.275% | `local_vs_remote` 166.14 |
| WO_B | 1 | 165.73 | **1.068%** | `route_vs_local` 139.99; A/A noise also failed |
| WO_B | 2 | 143.90 | 0.868% | — |

**All five timing processes EXCLUDED in full** (admitted: WQ_B 0/3, WO_B 0/2). Every A/A maximum exceeded the cap. An anomalous 0.132 GHz reading came from the **post-replay** clock proxy, not an in-kernel measurement. It does not establish the cause of the spikes. These timings establish neither a net effect nor an orientation effect. Timing stopped when machine time ended; no pooling across nodes or counting unexecuted runs.

### Work distribution and synchronization

Keep DEV scope for cross-cluster handoffs and SWA, and follow the multicast rules above for every variant.

* **S5 (`s5`, `aid_s5`):** The multicast mask stays `15 << (4*q)` for physical Quad `q = wg_in_cluster >> 2`, not its logical task. Each half has 30 valid Quads (3 splits × 40 workgroups) and two dummy Quads, one each on ranks 2 and 3. All eight dummy workgroups use the last legal slab with output stores masked.
* **K-cluster:** Clusters 0–4 and 8–12 own compact splits 0–9. Each produces 16 × 32 columns in S0 and consumes its own 512-column X and scales by unicast for 14 QKV N tiles in S1. Clusters 7 and 15 run deferred Sinkhorn over ten sums. Regrouping the S0 floating-point reductions can change rounding.
* In `kcluster` only, the S0→1 X/scales handoff replaces a full rendezvous with fences and workgroup/cluster barriers. All 16 leaders still synchronize for S0 statistics and S1 QKV partials. `kcluster` uses eight ticket pairs instead of nine (last pair stays zero). Persistent and frequency-aware SOL are six-sync references only; a positive `--min-persist-fraction` is rejected. The flat gate remains available.

All seven fixed-profile candidates compiled and assembled. Assembly SHA-256 hashes were unchanged for all seven existing kernels in the scoped comparison. Only unplaced fixed-profile modes were measured; static calibrated placement remains unavailable (see Dynamic HW routing and placement above). Stock remains the default.

CPU tests: `python/tests/test_mono_queue.py`, `crates/amdgpu-stage/src/g1250_attn_mono/aid.rs`, `crates/amdgpu-stage/src/g1250_attn_mono.rs` and `crates/amdgpu-kernels/tests/attn_mono_1250.rs`.

## Same-process BM128 pairs (opt-in)

Pass `--pair-bm128 8` to the dedicated launcher for stock versus stock (A/A). Add, for example, `--bm128-experiment gl2` to run A/A **first**, then stock versus `gl2` (A/B) in the same process. The argument is the sequence length (`8`, `4`, `2` or `1`), not the number of sequences. Only M = BM = 128, W16 is timed. The other allowed candidates are `route` (identity `(3,0)` only), `s5` and `kcluster`. No placement, profile, reversal, suffix, compile/verify/cluster-only mode, positive SOL gate or rotation count other than 16 is accepted. Omitting `--pair-bm128` retains the single-kernel workflow.

* The CLI runs the mandatory direct and graph cluster probe and all 11 standard parity cases, including changed SWA, before timing. With a candidate it also checks stock at the timed shape: **12 parity calls, not 12 unique cases**. It skips the SOL streams and other timings. A failed check stops the run; there is no candidate fallback or retry.
* Both comparisons share the same 16 original, distinct read-only weight sets. Each comparison allocates two independent, same-seed activation sets **X and Y** once. Of 16 total pairs, the first eight use A=X, B=Y (`AB`, `BA`, …); the next eight use A=Y, B=X (`BA`, `AB`, …). Capture always visits X then Y, so symbol capture order also reverses.
* At crossover, check cumulative tickets through the last clock replay, synchronize and reset both graphs while their kernargs are live. On each endpoint restore `win_kv` from `win_kv_init`, zero `h_out`, `x_ffn`, `gates_out`, scratch and all 64 counter words in place, and select the new role's ticket layout (eight pairs for `kcluster`, nine otherwise). Check unchanged storage, including `kv_pool` and `h_in`, and synchronize before warmup.
* In **each phase**, each leg runs two checked direct launches, clears tickets, captures and warms up with three replays. Every replay visits **all 16 weights in order**; KV does not rotate. Each timed block contains six replays, followed outside the events by one more checked replay and the FMA clock proxy, not an in-kernel clock measurement.
* Each `JSON_PAIR:` line records one comparison. `pairs` gives phase, order, each leg's endpoint, event and wall microseconds per dispatch, post-replay clocks and `change_pct = 100 × (B/A − 1)` from event times. Negative means B was faster. `median_paired_change_pct` and `median_abs_paired_change_pct` summarize raw changes and their magnitudes; `phase_median_change_pct` gives the two raw half medians. Each leg's wall median must agree with its event median within 10%. `p95_block_mean_us_per_dispatch` is the nearest-rank p95 of **block means**, not a per-dispatch tail.
* For `h = n_pairs / 2` and event ratios `rᵢ = Bᵢ/Aᵢ`, `crossed_change_pct[i] = 100 × (sqrt(rᵢ × rᵢ₊ₕ) − 1)` for `0 ≤ i < h`. `median_crossed_change_pct` and `median_abs_crossed_change_pct` summarize these changes and their magnitudes. Matching opposite endpoints and positions cancels stable multiplicative biases, not necessarily drift or kernel-specific interactions. Inspect A/A separately for residual noise; there is no A/A subtraction, automatic winner or SOL claim.

Follow the [mandatory launch protocol](#mandatory-launch-protocol): hold the common shared-node lock exclusively and use hard timeouts for all device work, including the probe, parity and both comparisons. The launcher does not acquire locks. For a split host workflow, assemble and check the exact symbols with `compile_mono_kernel` before taking the GPU lock. Under the lock, call `verify_cluster_launch(shim, co, device)` with that checked no-TDM probe object, then perform the same parity checks before timing. `measure_bm128_pair(shim, stock_fn, other_fn, weight_sets, device, seq_len, *, experiment=STOCK, n_pairs=16, n_replays=6)` returns one report for already verified handles. Pass the stock handle twice for A/A; for A/B pass the corresponding `Experiment` and candidate handle. Use an integer pair count ≥ 4 divisible by four and a positive integer replay count. The CLI always compiles and checks its own objects.

Both split API calls require an indexed CUDA `torch.device` matching `torch.cuda.current_device()`; neither switches devices. Before graph construction, `measure_bm128_pair` checks that all 16 launch weights in each of the 16 unplaced rotations are on that device, with distinct non-null addresses across all 256 tensors, including scales and mHC weights. Function handles must have non-null addresses: equal for A/A and different for A/B. This checks addresses only; the caller must verify which code each handle names.

Host-only coverage: `python/tests/test_mono_pair.py`.

### BM128 W16 crossover results

On one shared gfx1250 device (ROCm 10.1, no profiler), the split probe/parity/timing API used the exact compiled objects. Stock and each of the four unplaced modes passed all 11 standard checks, including changed SWA.

M = BM = 128, W16, `seq_len=8`, 16 rotations. Primary and repeat ran in separate processes for each mode.
Median **crossed** changes in percent (`median_crossed_change_pct`, not `median_paired_change_pct`): B/A compares candidate to stock; A/A is the stock control, not subtracted. **Positive means slower.**

| Mode | Primary B/A | Primary A/A | Repeat B/A | Repeat A/A |
|---|---:|---:|---:|---:|
| `route` (identity) | +0.183 | -0.056 | +0.051 | -0.029 |
| `gl2` | +1.318 | +0.046 | +1.229 | -0.009 |
| `s5` | +0.269 | -0.126 | +0.326 | -0.044 |
| `kcluster` | +0.445 | +0.082 | +0.952 | +0.019 |

Initial fixed-endpoint A/A bias reached +1.38% (diagnostic only). The first `kcluster` run was noisy. No speedup was established. Identity routing measures overhead, not locality.

Excluded **timings only** for `seq_len=4/2/1`: another workload was visible at batch end and the length-1 A/A control was unstable. The short-sequence correctness checks still count.

## Reproduction and limits

~~~sh
graph=crates/amdgpu-kernels/src/mono/dsv41_attn_mono.graph.json
amdc opgraph "$graph" --roofline --m 128
amdc opgraph "$graph" --kloop-contract
amdc skeleton "$graph" dsv41_attn_mono_g1250
# Under the shared GPU lock, in the ROCm environment:
python3 tools/mi450/g1250_fam_attn_mono.py --rotations 16 --min-persist-fraction 0.90
~~~

`post_replay_sclk_ghz` is a full-chip FMA clock proxy sampled by 256 workgroups of 512 threads immediately after an extra replay, outside the timed interval. It is not the in-kernel cycle measurement from `_stamps`. The harness checks the final replay's timeout word and tickets, and rejects failed samples rather than substituting a nominal clock.

The default graph contract keeps the mixed calibration (2.17 GHz WMMA, 2.40 GHz L2 and synchronization). The explicit-clock contract uses `HwRates::at_clock_ghz` even at 2.40 GHz. HBM streaming bandwidth depends on the memory clock (MCLK) and stays fixed as the core clock (SCLK) changes. WMMA throughput and on-chip L2 bandwidth scale with SCLK; synchronization time scales inversely.

The graph estimates live edge bytes plus any declared `stage_rw_bytes` and `stage_rw_bytes_per_row`, not undeclared scratch or measured cache traffic. In particular the BM128 FP32 MLA partials alone take 64 MiB. Hoists in the generated header are plans, not evidence that transfers overlap. By default the harness rotates 16 weight sets (>1 GiB), **not** the KV pool. It reports a measured flat Triton stream reference for logical per-row bytes, a sequence-shared reference and a persistent scenario adding 7.205 us (six modeled syncs and two 1.99 us Sinkhorn charges). The latter is **not** a measured hardware floor: computation can overlap. Use `--min-sol-fraction` for the flat gate or, except with `kcluster`, `--min-persist-fraction` for the model gate. Each enabled gate checks every timed case before rounding.

### Historical results (older default W16 only)

Neither gate reached 90%. The timings and counters below are not evidence for the opt-in candidates.

`Median` is the median of five timing-block means (us/dispatch), not the median of separately timed dispatches. Each mean is the block's elapsed event time divided by its Mono dispatch count (graph replays × 16 weight rotations) in the uninstrumented CUDAGraph run. `min` is the lowest block mean.

`Trace wall` is a separate historical 11-kernel wall time (us); no M=128 trace was recorded. Percentages derived from these historical medians are descriptive comparisons, not paired gains. Flat SOL is a stream reference; the persistent and frequency-aware columns are estimates, not kernel timings. Freq-aware SOL uses `compute_freq_aware_sol_us` at `post_replay_sclk_ghz`.

| M | Sequences × rows | Median | Flat SOL | Persistent model | Freq-aware SOL | Trace wall |
|---:|---:|---:|---:|---:|---:|---:|
| 36 | 6 × 6 | 69.45 | 14.72 | 21.93 | 22.50 (@2.22 GHz) | 103.50 |
| 72 | 12 × 6 | 83.62 | 16.34 | 23.54 | 24.30 (@2.17 GHz) | 109.00 |
| 96 | 16 × 6 | 93.47 (min 92.11) | 17.66 | 24.87 | 25.63 (@2.17 GHz) | 114.40 |
| 128 | 16 × 8 | 112.25 (min 110.72) | 20.03 | 27.23 | 27.93 (@2.19 GHz) | — |
| 128 | 32 × 4 | 118.52 | 20.04 | 27.25 | 27.94 (@2.19 GHz) | — |
| 128 | 64 × 2 | 130.60 | 20.02 | 27.23 | 27.83 (@2.21 GHz) | — |
| 128 | 128 × 1 | 157.56 | 19.98 | 27.18 | 27.76 (@2.22 GHz) | — |

A separate single-dispatch `rocprofv3` check for BM128 (16 × 8) reported `LDS_Block_Size = 327,680`, `Scratch_Size = 0`, `GL2C_READ_SECTORS = 647.33 MB`, `GL2C_WRITE_SECTORS = 257.98 MB` and request-side estimates of `GL2C_EA_RDREQ_DRAM * 32 = 218.65 MB` and `GL2C_EA_WRREQ_DRAM * 32 = 71.80 MB`.
