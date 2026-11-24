# Sync-aware window weaving for the ks1 MXFP4 loop (design note)

Status: design + estimate (2026-11-22). Input from sched's M1 ([`mxfp4-gemm-vendor-structure-design.md`](mxfp4-gemm-vendor-structure-design.md) on
`origin/sched-tdm-gemm`): a 128-K stage costs 2,090 - 2,250 cycles per window in the `ks1 ... _xpipe` kernels against the vendor's ~500, because the
stage synchronisation and the next stage's fragment loads sit in blocks around the 32 WMMAs instead of inside the WMMA stream. Target: at most 600 cycles per window
(`..._xpipe_stamps`, 8192^3, loop / 64), bit-exact.

## 1. What the window has to look like

Per wave, one window t (stage t, 32 WMMAs in 4 groups of 8; the fragments of stage t are already in registers, set `t mod 2`):

```
g0:  s_wait_tensorcnt (stage t+1 landed, own)   s_barrier_signal (wg)   [cluster signal by the leader]
     8 WMMAs (set t mod 2)
g1:  s_barrier_wait (wg)  [s_barrier_wait -3 (cluster), lagged]  tensor_load stage t+R-1 (2 per wave)
     8 WMMAs  interleaved with ~11 ds_load of stage t+1 (set (t+1) mod 2)
g2:  8 WMMAs  interleaved with ~11 ds_load
g3:  8 WMMAs  interleaved with ~11 ds_load       (+ the remaining loads; their s_wait_dscnt at the top of window t+1, by group)
```

The rules that make this legal are already the ones the tile protocol proves today:

* **ALU crosses every synchronisation op.** WMMAs read registers only. `sched::depgraph::build(.., alu_across = true)` already lets ALU cross
  fences (barriers, waits), so the WMMAs of group 0 can sit between `s_barrier_signal` and `s_barrier_wait`.
* **Memory never crosses a synchronisation op it is ordered by.** The `ds_load`s of stage t+1 stay after the workgroup `s_barrier_wait`: every
  wave's own `s_wait_tensorcnt` for stage t+1 precedes its signal. The tensor issue into slot (t-1) mod R stays after the barrier wait (every
  wave's reads of that slot are behind its signal) and after the lagged cluster wait (sched's generation argument). These are the existing
  `mem_must_order` / fence edges.
* **The fragment waits are recomputed after the move.** The wait pass (`sched::waits`, `rewait`) places one `s_wait_dscnt` before the first WMMA
  that reads a group's fragments. With two static sets there are no copies, and the waits move to the next window.

Nothing in the protocol changes. The pass only reorders a straight-line block whose sync ops keep their relative order and their order against
memory. The output is re-verified by the tile protocol, G5 and the hang rules as every scheduled kernel is (`sched` falls back to the unscheduled
code on any failure).

## 2. Inputs the pass needs

1. **Two static fragment sets (no loop-carried copies).** Today's `_xpipe` carries the fragments in loop variables: 136 `v_mov` and 44 waits per
   window. sched unrolls the loop by two windows (`_xpipe2`), so each window reads set A and loads set B (then the reverse) in straight-line
   code. The pass does not rename registers.
2. **The window as one block, marked as a weave region** (`UnitMark` / plan phase `Free`). The skeleton is the 32 WMMAs, the fillers are the next
   set's `ds_load`s and the sync ops. `bweave::interleave_density` already merges a skeleton with fillers under the dependence graph. What is new:
   * a **group policy**: up to N fillers after every k-th WMMA, as in the vendor's 20 loads per 8 WMMAs;
   * **sync placement**: the signal as early as its memory predecessors allow, the wait after a minimum distance (~25 instructions or one
     group), the tensor issue right after its waits.

## 3. The pass ("sync weave", opt-in `sweave` scheduler token)

For each block in a `Free` window region:

1. Build `depgraph(alu_across = true)` with the ring relaxations already in `interleave_with`: a ring DMA is independent of the LDS reads of other
   slots.
2. Classify the block: W (WMMAs, in program order), L (`ds_load` / scale loads), S (waits, barrier signal / wait, cluster signal / wait, the tensor
   issue and its SALU descriptor work), O (the rest: address VALU / SALU, kept with their consumers).
3. List-schedule in program order of W with priorities:
   * **(a)** an S op whose predecessors are placed goes first, except `s_barrier_wait`, which is held back until `gap` WMMAs (default 8) followed
     its matching signal;
   * **(b)** after each WMMA, up to `per` ready L ops, where `per` = ceil(|L| / (|W| - gap));
   * **(c)** O ops are pulled in by their consumers.
4. Accept the order only if every edge of the dependence graph holds (as `interleave_density` does). Strip the `s_wait_dscnt` / `s_wait_tensorcnt`
   counts and let `waits` recompute them, then run the verifiers.

## 4. Estimate and risks

| step | effort |
|---|---|
| `_xpipe2` (two static sets, sched) | ~1 day (sched) |
| the `sweave` policy in `bweave` (group interleave + sync placement), unit tests on a synthetic window | ~1 day |
| wiring (`sched_opts` token, region marking in the template), strict emit / G5 / tile-protocol clean on the 4 x 4 kernels | ~0.5 - 1 day |
| node C: 1 cluster K 1024 checked, 4096^3 checked, 8192^3 stamped; iterate on `gap` / `per` | ~0.5 day per round |

**Expected gain.** The present ks1 window is 1,416 cycles even without the pipeline (the non-pipelined `relax_split` kernel). The ~500-cycle
target needs:

* the barrier latency (121 - 289 cycles) hidden under group 0;
* the fragment-load latency hidden under groups 1 - 3: 44 loads, ~17 per 8 WMMAs;
* the 136 copies gone (two sets).

The WMMA issue alone is 32 x ~15 cycles = ~480 cycles. So ≤ 600 needs almost every non-WMMA cycle hidden: plausible but not certain.

**Risks.**

* **Register budget:** two sets of fragments plus scales (~280 VGPRs) and 512 accumulators: ~800 of 1,024.
* **LDS port contention:** the TDM writes of stage t+R-1 into the ring while the `ds_load`s run (12 - 17 % in the page-stream probes).
* **Back-edge wait:** with the second fragment set, `s_wait_dscnt` must hold across the back edge only for the last group.
* **Cluster barrier drift:** peers drift by up to one stage. sched's lagged rendezvous already bounds it.

## 5. Result (2026-11-22, node C, `..._ks1_s5_epit_roles_c4x4_lock_relax_xpipe2_sshuf_pre3`, branch `bk-sweave`)

**What reached the target** (8192^3 stamps, loop / 64, every run bad = 0; 4096^3 with the full check bad = 0, max_rel 0):

| configuration | per window |
|---|---:|
| sched's authored split-barrier window (loads after the workgroup wait) | 682 |
| + `ifskip`, so the window is one block | 668 |
| + scheduler on with `sweave=44/32` | 642 |
| loads-first window (the next set's 44 loads before WMMA group 0; protocol-verified IR form) + `ifskip` | 661 |
| **loads-first + `ifskip` + scheduler with `sweave=44/32`** | **583 - 591** |
| the list scheduler instead of `sweave` (2 loads per WMMA) | 812 |
| finer `sweave` groups on the loads-first form: 22/16, 11/8, 6/4 | 624 - 647 |

Non-stamped kernel, 8192^3: 114.5 us (9.60 PF/s) against 120.1 - 124.4 us without the three changes.

**The pieces:**

* **`ifskip`** (lowering token): `if (leader) s_barrier_signal -3` becomes `MOp::SBarrierSignalSkip`, a branch over the one signal to a local label inside the block. The IR, and so the tile protocol and the hang rules that read it, is unchanged; the asm-level checks see the same branch.
* **`sweave=GL/GW`** (scheduler token, `sched/sweave.rs`): the WMMA skeleton with anchored synchronisation. With 44/32 it keeps the authored order of the window. Its effect here is that the general list scheduler does NOT reorder the window, while the scheduler pipeline still recomputes the counted waits and the register / MSB assignment that follows.
* **Loads-first**, from sched's template: the 44 next-set loads before WMMA group 0. They need neither barrier (slot t + 1 is confirmed by the previous generation).

**Reading.**

* Spreading the loads finer (the vendor-like 20 / 8 groups) does not help on this form. One burst before group 0 overlaps best with the barrier latency.
* At 590 cycles per window, a 512-K iteration is about 2.36 k cycles against the shipped ks4 loop's 2.12 k: still +11 % per K.
* The ks1 structure's value is the prologue / epilogue hiding of the persistent design (sched's M2).