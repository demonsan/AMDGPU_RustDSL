//! The composable gfx1250 DSA indexer stage library (docs/g1250-indexer.md): the stage builders of the three kernel families of a sparse-attention
//! (DeepSeek-style "DSA") indexer, instantiated by `amdgpu_kernels::topk::g1250`:
//!
//! * `#11` paged MQA logits scoring ([`mqa_fp8_stages`], [`mqa_mxfp4_stages`]): `out[t, k] = sum_h w[t, h] relu(q[t, h] . K[k] * scale)` over a paged index-key cache
//!   (a page = 64 keys of 128 dims). A TDM-fed 2-slot ring (`Cadence::OneWindow`), the weighted heads as WMMA row tiles (`D = Q K^T`: the rows of a tile are heads, the columns are the
//!   16 keys of a wave), `relu` x head weight in the accumulator's own lane, the head sum as 8 in-lane adds plus one `v_permlane16_swap` pair.
//! * `#12` per-row top-K ([`topk_short_stage`], [`topk_radix_stage`]): the 256-bin radix select of `topk::perrow` on 1024 threads = 32 wave32, built on
//!   [`DescScan::scan_find_w32`](crate::templates::select::DescScan::scan_find_w32) (4 passes of 8 bits, or the `_fast` 2 passes on the top 16 bits of the key; long rows compact their candidates into LDS after pass 0, docs/g1250-indexer.md 2.2.1).
//! * `#13` rotate + MX quantization ([`wht32_stage`]): an orthonormal 32-point Walsh-Hadamard rotation of every MX block (a lane quad), composable with the row stages of
//!   [`crate::g1250_rows`] (`row_load_bf16_stage` -> [`crate::g1250_rows::rms_scale_stage`] -> `rope_stage` / [`rope_inverse_stage`] -> [`wht32_stage`] -> `mx_quant_stage` -> `mx_store_stage`).
//!
//! Every builder returns a [`StageInst`] (emission units, boundary contract, hand-over); the kernels emit them one after another (a `Node::Stage` region each, checked by GV-STAGE).

use amdgpu_dsl::{
    AtomicOp, BinOp, CachePolicy, CmpPred, CmpTy, DType, Dpp, DppAluOp, DppCtrl, Ext, FnBuilder, MemTy, Op, Opnd, StageContract, StageScalar, StageVal, TdmCpol, TriOp, UnOp, ValueId, VarId, WmmaKind, WmmaScale,
};
use amdgpu_tile::lane::{Role, TileIt};
use amdgpu_tile::shared::{Shared, SlotIdx};
use amdgpu_tile::ev;
use amdgpu_tile::tileop::wave_allreduce_w;
use amdgpu_dsl::I32;

use crate::gemm::tdm::tdm_group0;
use crate::pipeline::{Cadence, PipeBody, Pipeline};

use crate::g1250_moe::xcta_arrive_wait_at;
use crate::g1250_rows::{RowCtx, RowF32};
use crate::stage::{Prim, StageInst};
use crate::templates::select::{DescScan, ScanThreads, SelectVer};
use crate::weave::Units;

fn roles() -> Vec<String> {
    vec!["all".to_string()]
}

fn contract() -> StageContract {
    StageContract { barrier_phase: StageContract::ANY_PHASE, roles: roles(), ..Default::default() }
}

fn contract_in(live_in: Vec<StageVal>, scalars_in: Vec<StageScalar>) -> StageContract {
    StageContract { live_in, scalars_in, barrier_phase: StageContract::ANY_PHASE, roles: roles(), ..Default::default() }
}

fn sel_i32(b: &mut FnBuilder, cond: ValueId, x: ValueId, y: ValueId) -> ValueId {
    b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(cond), a: Opnd::Val(x), b: Opnd::Val(y) })
}

fn sel_f32(b: &mut FnBuilder, cond: ValueId, x: ValueId, y: ValueId) -> ValueId {
    b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(cond), a: Opnd::Val(x), b: Opnd::Val(y) })
}

// ------------------------------------------------------------------------------------------------------------------------------ #12: per-row top-K

/// The LDS layout of the top-K kernels (byte offsets; the declared tiles are `HIST` (one word early: the idle threads' "bin -1" read), `WT` (8 wave totals + a sink word), `RB` (bin, before, sink), `CS`
/// (two counters + one emit-sink word per thread)).
pub const TK_HIST: i32 = 64;
pub const TK_WT: i32 = 1344;
pub const TK_RES: i32 = 1408;
pub const TK_CNT: i32 = 1424;
pub const TK_SINK: i32 = 1440;
/// Threads of a top-K CTA: 32 wave32 (the `topk::perrow` ABI: one CTA of 1024 threads per row).
pub const TK_THREADS: u32 = 1024;
/// The LDS of the counter / sink tiles; the candidate tiles `CK` (keys) and `CC` (columns) follow (`tk_lds`).
pub const TK_LDS: u32 = 1440 + 4096;
/// Elements per thread and iteration of the passes over the row in global memory.
pub const TK_GU: i32 = 8;
/// First byte of the lane-private histogram tile `LH` of the passes over the global row: `LH[bin * 32 + lane]` (256 bins x 32 lanes, so the 32 lanes of a wave never meet in a bank / on an address, however
/// skewed the keys are) plus one sink row of 32 words for the masked elements; the 256 bins of the scan are the sums over the lane column (`TK_LH_WORDS` words).
pub const TK_LH: i32 = TK_LDS as i32;
pub const TK_LH_WORDS: i32 = 256 * 32 + 32;
/// First byte of the candidate key tile `CK`; `CC` follows it. Each holds `tk_cand_cap(fast) + 1024` words: the candidate slots and one sink slot per thread (the masked writes of the compaction).
pub const TK_CAND_BASE: i32 = TK_LH + 4 * TK_LH_WORDS;

/// The candidates the exact select compacts into LDS (a row with more takes the passes over global memory; a `_fast` row holds at most 4096 columns).
pub fn tk_cand_cap(fast: bool) -> i32 {
    if fast {
        4096
    } else {
        8192
    }
}

/// Words of each candidate tile (`CK`, `CC`).
pub fn tk_cand_words(fast: bool) -> i32 {
    tk_cand_cap(fast) + 1024
}

/// Byte offset of the candidate column tile `CC`.
pub fn tk_cc_base(fast: bool) -> i32 {
    TK_CAND_BASE + 4 * tk_cand_words(fast)
}

/// Total LDS bytes of a top-K kernel (a `_fast` kernel has no lane-private histogram and no candidate tiles).
pub fn tk_lds(fast: bool) -> u32 {
    if fast {
        TK_LDS
    } else {
        (TK_CAND_BASE + 8 * tk_cand_words(fast)) as u32
    }
}

/// The tiles of a top-K kernel (declared by the kernel with the byte layout above).
pub struct TopkTiles<'a> {
    pub hist: &'a Shared,
    pub wt: &'a Shared,
    pub rb: &'a Shared,
    pub cs: &'a Shared,
    /// the candidate keys / columns of the exact LDS compaction
    pub ck: Option<&'a Shared>,
    pub cc: Option<&'a Shared>,
    /// the lane-private histogram of the global passes (the exact form only)
    pub lh: Option<&'a Shared>,
}

/// The per-thread / per-row values of a top-K kernel (kernel glue, computed once before the stages).
#[derive(Clone, Copy, Debug)]
pub struct TopkRow {
    /// K (1 ..= 2048)
    pub k: i64,
    pub tid: ValueId,
    /// `min(tid, 256)` and `tcl << 2` (the owner of bin `255 - tcl`)
    pub tcl: ValueId,
    pub tcl4: ValueId,
    /// `tid >> 5`
    pub wave: ValueId,
    pub zero: ValueId,
    /// buffer descriptors of the logits / the indices
    pub r_l: ValueId,
    pub r_o: ValueId,
    /// byte offset of the row's first valid column / of the row's output
    pub rowb: ValueId,
    pub orow: ValueId,
    /// first valid column and the number of valid columns (uniform)
    pub start: ValueId,
    pub len: ValueId,
    /// `(len + 4095) >> 12` (the 4 x 1024-element steps of the histogram / emit loops)
    pub iters: ValueId,
    /// `256 + (tid & 31)`: the per-lane sink bin of the masked elements; `tid * 4 + SINK`: the thread's emit-sink word
    pub sink_bin: ValueId,
    pub sink_e: ValueId,
}

/// The order-preserving 32-bit key of an f32 (a larger float is a larger unsigned key).
fn key_of(b: &mut FnBuilder, x: ValueId) -> ValueId {
    let bits = b.bitcast_i32(x);
    let neg = b.cmp(CmpPred::Lt, CmpTy::I32, bits, 0);
    let m1 = b.c_i32(-1);
    let mn = b.c_i32(i32::MIN);
    let flip = sel_i32(b, neg, m1, mn);
    b.let_(Op::XorI32(Opnd::Val(bits), Opnd::Val(flip)))
}

/// `topk.copy_all` (M): a row of `len <= K` columns is returned whole in column order, `-1` after it (the `K` outputs of the row; the CTA of `threads` threads writes `threads` of them per step: the 512-thread `_regs32x512` / `_msamp<G>` forms and the 128-thread `_reg16x128` form need more than one step below K = 1024).
pub fn topk_short_stage(b: &mut FnBuilder, cx: &TopkRow, threads: u32) -> StageInst<'static> {
    let mut u = Units::new();
    let cx = *cx;
    u.capture(b, "topk.copy_all", |b| {
        let kc = b.c_i32(cx.k as i32);
        let oob = b.c_i32(0x7fff_ff00);
        let short_row = b.cmp(CmpPred::Le, CmpTy::I32, cx.len, kc);
        b.if_(short_row, |b| {
            for t in 0..((cx.k + threads as i64 - 1) / threads as i64) {
                let p = b.bind_i32(ev(cx.tid) + (t * threads as i64) as i32);
                let valid = b.cmp(CmpPred::Lt, CmpTy::I32, p, cx.len);
                let col = b.bind_i32(ev(cx.start) + ev(p));
                let m1 = b.c_i32(-1);
                let val = sel_i32(b, valid, col, m1);
                let inb = b.cmp(CmpPred::Lt, CmpTy::I32, p, kc);
                let off = b.bind_i32(ev(cx.orow) + (ev(p) << 2));
                let off = sel_i32(b, inb, off, oob);
                let vf = b.bitcast_f32(val);
                b.buffer_store_f32(cx.r_o, off, 0i32, 0, vf);
            }
        });
    });
    StageInst::new("select.topk_copy_all", Prim::M, "topk.copy_all", contract(), u).param("k", cx.k)
}

/// `topk.radix` (S): the radix select of the K-th largest key of a row with `len > K` columns and the emit pass: the K largest columns (every element > the threshold through an LDS counter, the first `rem`
/// elements equal to it). `fast`: 2 passes (bits 31..24, 23..16) on the top 16 bits of the key (a bf16-quantized key: elements that differ only below bit 16 tie, the tie is broken lowest-slot-first);
/// else 4 passes of 8 bits (an exact order). Every LDS access is inside the tile markers with the compile-time versions of [`SelectVer`].
///
/// Exact LDS candidate compaction: pass 0 (bits 31..24) reads the row from global memory and finds `(b0, before0)`; every element with `key >> 24 >= b0` (`cand_total = before0 + hist[b0]` of them) is a
/// candidate (the K-th largest key has the top byte `b0`, and every element with a lower top byte is below it). When `cand_total <= CAP` ([`tk_cand_cap`]) ONE more pass over the row compacts the
/// candidates `(key, column)` into the declared LDS tiles `CK` / `CC` (an LDS counter hands out the slots) and the remaining radix passes and the emit pass read the candidates only (no further global
/// traffic: the same exact 32-bit select, 2 row reads instead of 5); a row with more candidates takes the global-memory passes. The passes over the global row of a long row (more than 8192 columns) use the
/// lane-private histogram `LH` (the 32 lanes of a wave never share a bin word: skewed keys no longer serialise the atomics); rows of at most 8192 columns and every `_fast` row (at most 4096 columns) run the plain
/// passes on the shared bins, with no candidate buffer and no `LH` / `CK` / `CC` tiles in the `_fast` kernels.
pub fn topk_radix_stage(b: &mut FnBuilder, cx: &TopkRow, t: &TopkTiles<'_>, fast: bool) -> StageInst<'static> {
    let mut u = Units::new();
    let cx = *cx;
    u.capture(b, "topk.radix", |b| radix_body(b, &cx, t, fast));
    StageInst::new("select.radix_topk_w32", Prim::S, "topk.radix", contract(), u)
        .param("k", cx.k)
        .param("passes", if fast { "2 x 8 bit (top 16 bits)" } else { "4 x 8 bit" })
        .param("candidates", if fast { "none".to_string() } else { format!("LDS compaction for rows > 8192 columns (<= {} candidates)", tk_cand_cap(fast)) })
        .param("wave", 32)
}

/// The body of `topk.radix` (also the exact fallback of the multi-CTA sampled-pivot select).
pub fn radix_body(b: &mut FnBuilder, cx: &TopkRow, t: &TopkTiles<'_>, fast: bool) {
    let cx = *cx;
    let (t_hist, t_wt, t_rb, t_cs) = (t.hist, t.wt, t.rb, t.cs);
    // (the candidate / lane-private tiles exist in the exact form only: the closures below that use them run only there)
    let (t_ck, t_cc, t_lh) = (t.ck, t.cc, t.lh);
    {
        let kc = b.c_i32(cx.k as i32);
        let oob = b.c_i32(0x7fff_ff00);
        let long_row = b.cmp(CmpPred::Gt, CmpTy::I32, cx.len, kc);
        let ver = SelectVer::new();
        let (tid, rowb, len, r_l, sink_bin) = (cx.tid, cx.rowb, cx.len, cx.r_l, cx.sink_bin);
        let k = cx.k;
        let cap = tk_cand_cap(fast);
        let (ck_base, cc_base) = (TK_CAND_BASE, tk_cc_base(fast));
        b.if_(long_row, |b| {
            // the iterations of a pass over the global row with `gu` elements per thread each
            let iters_of = |b: &mut FnBuilder, gu: i32| b.bind_i32((ev(len) + ((1024 * gu) - 1)).lshr(10 + gu.trailing_zeros() as i32));
            // the `gu` loads of one iteration: (column, in-row flag, value)
            let gload = |b: &mut FnBuilder, vit_v: ValueId, gu: i32| {
                let gsh = 10 + gu.trailing_zeros() as i32;
                let mut loaded = Vec::new();
                for uu in 0..gu {
                    let idx = b.bind_i32((ev(vit_v) << gsh) + (uu * 1024) as i32 + ev(tid));
                    let off = b.bind_i32(ev(rowb) + (ev(idx) << 2));
                    let x = b.buffer_load_f32(r_l, off, 0i32, 0);
                    let ok = b.cmp(CmpPred::Lt, CmpTy::I32, idx, len);
                    loaded.push((idx, ok, x));
                }
                loaded
            };
            // the histogram update of one key: digit `s` (bits s .. s + 8) of the keys whose higher bits equal those of `thr`
            let hist_add = |b: &mut FnBuilder, s: i32, thr: ValueId, ok: ValueId, key: ValueId| {
                let bin = b.bind_i32(ev(key).lshr(s) & 255);
                let bsel = if s == 24 {
                    sel_i32(b, ok, bin, sink_bin)
                } else {
                    let hi_k = b.bind_i32(ev(key).lshr(s + 8));
                    let hi_t = b.bind_i32(ev(thr).lshr(s + 8));
                    let same = b.cmp(CmpPred::Eq, CmpTy::I32, hi_k, hi_t);
                    let b1 = sel_i32(b, same, bin, sink_bin);
                    sel_i32(b, ok, b1, sink_bin)
                };
                let addr = b.bind_i32((ev(bsel) << 2) + TK_HIST);
                t_hist.at(&SlotIdx::new(0, ver.hist())).write(b, |b| b.atomic_lds(AtomicOp::AddU32, addr, 1i32, false));
            };
            // one histogram pass over the row in global memory (into the shared 256 bins)
            let hist_plain = |b: &mut FnBuilder, s: i32, thr: ValueId, gu: i32| {
                let iters_g = iters_of(b, gu);
                b.loop_(&[(DType::I32, Opnd::I32(0))], |b, vv| {
                    let vit = vv[0];
                    let done = b.let_(Op::CmpGeI32(Opnd::Var(vit), Opnd::Val(iters_g)));
                    b.break_if(done);
                    let vit_v = b.let_(Op::AddI32(Opnd::Var(vit), Opnd::I32(0)));
                    let loaded = gload(b, vit_v, gu);
                    for (_, ok, x) in loaded {
                        let key = key_of(b, x);
                        hist_add(b, s, thr, ok, key);
                    }
                    let nx = b.let_(Op::AddI32(Opnd::Var(vit), Opnd::I32(1)));
                    b.set_var(vit, nx);
                });
            };
            // one histogram pass over the row in global memory into the lane-private tile `LH` (word `bin * 32 + lane`: the 32 lanes of a wave touch 32 different banks, whatever the keys: a skewed
            // key distribution serialises the atomics on the shared bins 32-fold), then the reduction of the 32 lane columns into the 256 bins of `HIST` (thread `t` owns bin `255 - t`; it reads the
            // columns in a rotation by `t`, a different bank per lane) for the scan
            let sink_row = b.c_i32(256);
            let lane_v = b.bind_i32(ev(tid) & 31);
            let lh_ver = std::cell::Cell::new(0);
            let hist_lane = |b: &mut FnBuilder, s: i32, thr: ValueId| {
                lh_ver.set(lh_ver.get() + 1);
                let lv = lh_ver.get();
                for j in 0..8i32 {
                    let a = b.bind_i32(((ev(tid) + (j << 10)) << 2) + TK_LH);
                    t_lh.expect("LH tile").at(&SlotIdx::new(0, lv)).write(b, |b| b.store_lds(a, cx.zero, MemTy::B32, false));
                }
                b.wait_lds(0);
                b.barrier();
                let iters_g = iters_of(b, TK_GU);
                b.loop_(&[(DType::I32, Opnd::I32(0))], |b, vv| {
                    let vit = vv[0];
                    let done = b.let_(Op::CmpGeI32(Opnd::Var(vit), Opnd::Val(iters_g)));
                    b.break_if(done);
                    let vit_v = b.let_(Op::AddI32(Opnd::Var(vit), Opnd::I32(0)));
                    let loaded = gload(b, vit_v, TK_GU);
                    for (_, ok, x) in loaded {
                        let key = key_of(b, x);
                        let bin = b.bind_i32(ev(key).lshr(s) & 255);
                        let valid = if s == 24 {
                            ok
                        } else {
                            let hi_k = b.bind_i32(ev(key).lshr(s + 8));
                            let hi_t = b.bind_i32(ev(thr).lshr(s + 8));
                            let same = b.cmp(CmpPred::Eq, CmpTy::I32, hi_k, hi_t);
                            let one = b.c_i32(1);
                            let zero = b.c_i32(0);
                            let same_i = sel_i32(b, same, one, zero);
                            let v = sel_i32(b, ok, same_i, zero);
                            b.cmp(CmpPred::Ne, CmpTy::I32, v, 0)
                        };
                        let row = sel_i32(b, valid, bin, sink_row);
                        let addr = b.bind_i32((ev(row) << 7) + (ev(lane_v) << 2) + TK_LH);
                        t_lh.expect("LH tile").at(&SlotIdx::new(0, lv)).write(b, |b| b.atomic_lds(AtomicOp::AddU32, addr, 1i32, false));
                    }
                    let nx = b.let_(Op::AddI32(Opnd::Var(vit), Opnd::I32(1)));
                    b.set_var(vit, nx);
                });
                b.wait_lds(0);
                b.barrier();
                // the reduction: 32 loads per thread (the idle threads >= 256 read bin 0 and write 0 to the word before the histogram)
                let bin_o = b.bind_i32((255 - ev(cx.tcl)).max(0));
                let mut vals = Vec::new();
                for i in 0..32i32 {
                    let col = b.bind_i32((ev(tid) + i) & 31);
                    let a = b.bind_i32((ev(bin_o) << 7) + (ev(col) << 2) + TK_LH);
                    vals.push(t_lh.expect("LH tile").at(&SlotIdx::new(0, lv)).read(b, |b| b.load_lds(a, MemTy::B32)));
                }
                b.wait_lds(0);
                let mut sum = vals[0];
                for &v in &vals[1..] {
                    sum = b.add_i32(sum, v);
                }
                let in256 = b.cmp(CmpPred::Lt, CmpTy::I32, tid, 256);
                let sum = sel_i32(b, in256, sum, cx.zero);
                ver.next_hist();
                let ha = b.bind_i32(((255 - ev(cx.tcl)) << 2) + TK_HIST);
                t_hist.at(&SlotIdx::new(0, ver.hist())).write(b, |b| b.store_lds(ha, sum, MemTy::B32, false));
                b.wait_lds(0);
                b.barrier();
            };
            let th = ScanThreads { tid, tcl: cx.tcl, tcl4: cx.tcl4, wave: cx.wave, zero: cx.zero };
            let desc = DescScan { hist: t_hist, wt: t_wt, rb: t_rb, hist_base: TK_HIST, wt_base: TK_WT, res_base: TK_RES, clamp_bin: false, norm_hit: false };
            let cgt = b.c_i32(TK_CNT);
            let ceq = b.c_i32(TK_CNT + 4);
            let (orow, start, r_o, sink_e) = (cx.orow, cx.start, cx.r_o, cx.sink_e);
            // the counters (words 0 / 1 of the emit pass, word 2 of the compaction) are zeroed once, ahead of the emit pass (and the compaction)
            let clear_counters = |b: &mut FnBuilder| {
                let is3 = b.cmp(CmpPred::Lt, CmpTy::I32, tid, 3);
                let ca = b.bind_i32(TK_CNT + (ev(tid) << 2));
                let ca = sel_i32(b, is3, ca, cx.sink_e);
                t_cs.at(&SlotIdx::new(0, 0)).write(b, |b| b.store_lds(ca, cx.zero, MemTy::B32, false));
                b.wait_lds(0);
                b.barrier();
            };
            // the emit pass body for one element: every key > thr through the `>` counter, the first `rem` equal ones through the `==` counter
            let emit_one = |b: &mut FnBuilder, thr: ValueId, rem: ValueId, kmr: ValueId, ok: ValueId, key0: ValueId, col: ValueId| {
                // `fast`: only the top 16 bits take part (the threshold has none below)
                let key = if fast { b.bind_i32(ev(key0) & (0xffff_0000u32 as i32)) } else { key0 };
                let gt0 = b.cmp(CmpPred::Gt, CmpTy::U32, key, thr);
                let eq0 = b.cmp(CmpPred::Eq, CmpTy::I32, key, thr);
                let one = b.c_i32(1);
                let zero = b.c_i32(0);
                let gt_i = sel_i32(b, gt0, one, zero);
                let eq_i = sel_i32(b, eq0, one, zero);
                let ok_i = sel_i32(b, ok, one, zero);
                let gt_ok = b.bind_i32(ev(gt_i) & ev(ok_i));
                let eq_ok = b.bind_i32(ev(eq_i) & ev(ok_i));
                let gt_c = b.cmp(CmpPred::Ne, CmpTy::I32, gt_ok, 0);
                let eq_c = b.cmp(CmpPred::Ne, CmpTy::I32, eq_ok, 0);
                let ag = sel_i32(b, gt_c, cgt, sink_e);
                let ae = sel_i32(b, eq_c, ceq, sink_e);
                // the returning counter atomics are read-modify-writes of the counter / sink words: produce (same version as the clear)
                let sg = t_cs.at(&SlotIdx::new(0, 0)).write(b, |b| b.atomic_lds(AtomicOp::AddU32, ag, 1i32, true)).unwrap();
                let se = t_cs.at(&SlotIdx::new(0, 0)).write(b, |b| b.atomic_lds(AtomicOp::AddU32, ae, 1i32, true)).unwrap();
                let (sg, se) = (b.bitcast_i32(sg), b.bitcast_i32(se));
                let eq_take = b.cmp(CmpPred::Lt, CmpTy::I32, se, rem);
                let eq_take_i = sel_i32(b, eq_take, one, zero);
                let eq_w = b.bind_i32(ev(eq_ok) & ev(eq_take_i));
                let pos_e = b.bind_i32(ev(kmr) + ev(se));
                let pos = sel_i32(b, gt_c, sg, pos_e);
                let wr_i = b.bind_i32(ev(gt_ok) | ev(eq_w));
                let wr = b.cmp(CmpPred::Ne, CmpTy::I32, wr_i, 0);
                let o = b.bind_i32(ev(orow) + (ev(pos) << 2));
                let o = sel_i32(b, wr, o, oob);
                let cf = b.bitcast_f32(col);
                b.buffer_store_f32(r_o, o, 0i32, 0, cf);
            };
            let emit_global = |b: &mut FnBuilder, thr: ValueId, rem: ValueId, gu: i32| {
                let kmr = b.bind_i32(k as i32 - ev(rem));
                let iters_g = iters_of(b, gu);
                b.loop_(&[(DType::I32, Opnd::I32(0))], |b, vv| {
                    let vit = vv[0];
                    let done = b.let_(Op::CmpGeI32(Opnd::Var(vit), Opnd::Val(iters_g)));
                    b.break_if(done);
                    let vit_v = b.let_(Op::AddI32(Opnd::Var(vit), Opnd::I32(0)));
                    let loaded = gload(b, vit_v, gu);
                    for (idx, ok, x) in loaded {
                        let key0 = key_of(b, x);
                        let col = b.bind_i32(ev(start) + ev(idx));
                        emit_one(b, thr, rem, kmr, ok, key0, col);
                    }
                    let nx = b.let_(Op::AddI32(Opnd::Var(vit), Opnd::I32(1)));
                    b.set_var(vit, nx);
                });
            };
            // the radix passes `s` over the global row, then the emit pass: `lane`: the lane-private histogram (long rows); else the shared bins (rows of one iteration: the cheaper clear)
            let global_passes = |b: &mut FnBuilder, passes: &[i32], lane: bool, thr0: ValueId, rem0: ValueId, gu: i32| {
                let (mut thr, mut rem) = (thr0, rem0);
                for &s in passes {
                    if lane {
                        hist_lane(b, s, thr);
                    } else {
                        desc.clear(b, &th, &ver);
                        hist_plain(b, s, thr, gu);
                        b.wait_lds(0);
                        b.barrier();
                    }
                    let (bin, bef) = desc.scan_find_w32(b, &th, &ver, rem, false);
                    let sh = b.bind_i32(ev(bin) << s);
                    thr = b.bind_i32(ev(thr) | ev(sh));
                    rem = b.bind_i32(ev(rem) - ev(bef));
                }
                emit_global(b, thr, rem, gu);
            };
            let all_passes: &[i32] = if fast { &[24, 16] } else { &[24, 16, 8, 0] };
            // rows of at most TK_GU * 1024 columns (one iteration of the global passes): the plain passes, no candidate buffer (the row is L2-resident, the extra phases of the compaction cost more)
            let small_path = |b: &mut FnBuilder| {
                let (thr0, rem0) = (b.c_i32(0), b.c_i32(k as i32));
                clear_counters(b);
                global_passes(b, all_passes, false, thr0, rem0, 4);
            };
            if fast {
                small_path(b);
            } else {
                // longer rows: pass 0 on the lane-private histogram, then the exact LDS candidate compaction
                let big_path = |b: &mut FnBuilder| {
                    let zero_thr = b.c_i32(0);
                    hist_lane(b, 24, zero_thr);
                    let (bin0, bef0) = desc.scan_find_w32_ex(b, &th, &ver, kc, false, false);
                    let sh0 = b.bind_i32(ev(bin0) << 24);
                    let thr0 = b.bind_i32(ev(zero_thr) | ev(sh0));
                    let rem0 = b.bind_i32(k as i32 - ev(bef0));
                    // the candidates: the elements of the bins `>= bin0` = `before0` + the count of bin `bin0` (the histogram of pass 0 is still the current version)
                    let a_hb = b.bind_i32((ev(bin0).max(0).min(255) << 2) + TK_HIST);
                    let hb = t_hist.at(&SlotIdx::new(0, ver.hist())).read(b, |b| b.load_lds(a_hb, MemTy::B32));
                    b.wait_lds(0);
                    let cand_v = b.bind_i32(ev(bef0) + ev(hb));
                    let cand_total = b.read_first_lane(cand_v);
                    let cand_total = b.let_(Op::AddI32(Opnd::Val(cand_total), Opnd::I32(0)));
                    clear_counters(b);
                    let rest: &[i32] = &[16, 8, 0];
                    let cand_ok = b.cmp(CmpPred::Le, CmpTy::I32, cand_total, cap);
                    let cand_path = |b: &mut FnBuilder| {
                        // the compaction pass: every element with `key >> 24 >= bin0` takes a slot of CK / CC (the others write the thread's sink slot `cap + tid`, past the candidates)
                        let ccnt = b.c_i32(TK_CNT + 8);
                        let iters_g = iters_of(b, TK_GU);
                        b.loop_(&[(DType::I32, Opnd::I32(0))], |b, vv| {
                            let vit = vv[0];
                            let done = b.let_(Op::CmpGeI32(Opnd::Var(vit), Opnd::Val(iters_g)));
                            b.break_if(done);
                            let vit_v = b.let_(Op::AddI32(Opnd::Var(vit), Opnd::I32(0)));
                            let loaded = gload(b, vit_v, TK_GU);
                            for (idx, ok, x) in loaded {
                                let key = key_of(b, x);
                                let top = b.bind_i32(ev(key).lshr(24));
                                let ge = b.cmp(CmpPred::Ge, CmpTy::I32, top, bin0);
                                let one = b.c_i32(1);
                                let zero = b.c_i32(0);
                                let ge_i = sel_i32(b, ge, one, zero);
                                let both = sel_i32(b, ok, ge_i, zero);
                                let take = b.cmp(CmpPred::Ne, CmpTy::I32, both, 0);
                                let ac = sel_i32(b, take, ccnt, sink_e);
                                let slot = t_cs.at(&SlotIdx::new(0, 0)).write(b, |b| b.atomic_lds(AtomicOp::AddU32, ac, 1i32, true)).unwrap();
                                let slot = b.bitcast_i32(slot);
                                let slot_c = b.bind_i32(ev(slot).max(0).min(cap - 1));
                                let sink_w = b.bind_i32(cap + ev(tid));
                                let word = sel_i32(b, take, slot_c, sink_w);
                                let a_k = b.bind_i32((ev(word) << 2) + ck_base);
                                let a_c = b.bind_i32((ev(word) << 2) + cc_base);
                                let col = b.bind_i32(ev(start) + ev(idx));
                                t_ck.expect("CK tile").at(&SlotIdx::new(0, 0)).write(b, |b| b.store_lds(a_k, key, MemTy::B32, false));
                                t_cc.expect("CC tile").at(&SlotIdx::new(0, 0)).write(b, |b| b.store_lds(a_c, col, MemTy::B32, false));
                            }
                            let nx = b.let_(Op::AddI32(Opnd::Var(vit), Opnd::I32(1)));
                            b.set_var(vit, nx);
                        });
                        b.wait_lds(0);
                        b.barrier();
                        // the iterations over the candidates (4 per thread each)
                        let citers = b.bind_i32((ev(cand_total) + 4095) >> 12);
                        // the candidate slot of (iteration, unroll): (in-range flag, clamped LDS byte offset)
                        let cslot = |b: &mut FnBuilder, vit_v: ValueId, uu: i32| {
                            let idx = b.bind_i32((ev(vit_v) << 12) + (uu * 1024) as i32 + ev(tid));
                            let ok = b.cmp(CmpPred::Lt, CmpTy::I32, idx, cand_total);
                            let w = b.bind_i32(ev(idx).max(0).min(cap - 1) << 2);
                            (ok, w)
                        };
                        let mut thr = thr0;
                        let mut rem = rem0;
                        for &s in rest {
                            desc.clear(b, &th, &ver);
                            b.loop_(&[(DType::I32, Opnd::I32(0))], |b, vv| {
                                let vit = vv[0];
                                let done = b.let_(Op::CmpGeI32(Opnd::Var(vit), Opnd::Val(citers)));
                                b.break_if(done);
                                let vit_v = b.let_(Op::AddI32(Opnd::Var(vit), Opnd::I32(0)));
                                let mut loaded = Vec::new();
                                for uu in 0..4i32 {
                                    let (ok, w) = cslot(b, vit_v, uu);
                                    let a = b.bind_i32(ev(w) + ck_base);
                                    let key = t_ck.expect("CK tile").at(&SlotIdx::new(0, 0)).read(b, |b| b.load_lds(a, MemTy::B32));
                                    loaded.push((ok, key));
                                }
                                b.wait_lds(0);
                                for (ok, key) in loaded {
                                    hist_add(b, s, thr, ok, key);
                                }
                                let nx = b.let_(Op::AddI32(Opnd::Var(vit), Opnd::I32(1)));
                                b.set_var(vit, nx);
                            });
                            b.wait_lds(0);
                            b.barrier();
                            // (no trailing barrier: the next scan follows a histogram clear + pass, each with a barrier of its own)
                            let (bin, bef) = desc.scan_find_w32_ex(b, &th, &ver, rem, false, false);
                            let sh = b.bind_i32(ev(bin) << s);
                            thr = b.bind_i32(ev(thr) | ev(sh));
                            rem = b.bind_i32(ev(rem) - ev(bef));
                        }
                        // the emit pass over the candidates
                        let kmr = b.bind_i32(k as i32 - ev(rem));
                        b.loop_(&[(DType::I32, Opnd::I32(0))], |b, vv| {
                            let vit = vv[0];
                            let done = b.let_(Op::CmpGeI32(Opnd::Var(vit), Opnd::Val(citers)));
                            b.break_if(done);
                            let vit_v = b.let_(Op::AddI32(Opnd::Var(vit), Opnd::I32(0)));
                            let mut loaded = Vec::new();
                            for uu in 0..4i32 {
                                let (ok, w) = cslot(b, vit_v, uu);
                                let ak = b.bind_i32(ev(w) + ck_base);
                                let ac = b.bind_i32(ev(w) + cc_base);
                                let key = t_ck.expect("CK tile").at(&SlotIdx::new(0, 0)).read(b, |b| b.load_lds(ak, MemTy::B32));
                                let col = t_cc.expect("CC tile").at(&SlotIdx::new(0, 0)).read(b, |b| b.load_lds(ac, MemTy::B32));
                                loaded.push((ok, key, col));
                            }
                            b.wait_lds(0);
                            for (ok, key, col) in loaded {
                                emit_one(b, thr, rem, kmr, ok, key, col);
                            }
                            let nx = b.let_(Op::AddI32(Opnd::Var(vit), Opnd::I32(1)));
                            b.set_var(vit, nx);
                        });
                    };
                    // more candidates than the buffer holds (a dense top byte): the remaining passes read the row from global memory
                    let global_rest = |b: &mut FnBuilder| global_passes(b, rest, true, thr0, rem0, TK_GU);
                    b.if_else(cand_ok, cand_path, global_rest);
                };
                let small = b.cmp(CmpPred::Le, CmpTy::I32, len, 8192);
                b.if_else(small, small_path, big_path);
            }
        });
    }
}

// ------------------------------------------------------------------------------------------------------------------------------ #12: register-resident top-K

/// Words of one pass histogram of the register-resident select: up to 2048 bins + 32 sink words (the masked elements of a wave spread over 32 words).
pub const REG_HIST_WORDS: i32 = 2048 + 32;
/// The radix digits of the register-resident select: `(shift, bits)` of the 3 passes (11 + 11 + 10 bits: after the first pass the threshold bin holds a few keys per wave, the later passes' atomics run in
/// the few waves that hold one).
pub const REG_DIGITS: [(i32, i32); 3] = [(21, 11), (10, 11), (0, 10)];
/// First byte of the three pass histograms (one tile per pass: no clear between the passes), of the result words (4 x 16 bytes: bin, before, sink, pad), of the emit counters (`>`, `==`) and of the
/// per-thread emit sink words.
pub const REG_H: i32 = 64;
pub const REG_HSZ: i32 = 4 * REG_HIST_WORDS;
pub const REG_RES: i32 = REG_H + 3 * REG_HSZ;
pub const REG_CNT: i32 = REG_RES + 128;
pub const REG_SINK: i32 = REG_CNT + 16;
/// LDS bytes of a register-resident top-K kernel.
/// The tie-candidate buffer of the one-pass finish: `REG_TIE_CAP` (key, column) pairs of 8 bytes after the sink words; the finish needs the threshold bin of the first pass to hold at most that many keys.
pub const REG_TIE: i32 = REG_SINK + 4096;
pub const REG_TIE_CAP: i32 = 128;
/// The candidates the one-pass finish takes for a row of at most `e * threads` columns: 0 (no finish: the 11 + 11 + 10 bit passes) above 4096 columns. A 2048-column gaussian row leaves ~80 keys in the threshold bin of the 11-bit
/// first pass (the finish: 7.6 -> 6.5 us at `S`); a 16384-column one ~280, and there the finish (12 candidates per lane, 21 ballot-free rounds, >128 VGPRs at 1024 threads) saves no time over the two later passes (19.7 against
/// 20.5 us), so it is not generated.
pub fn reg_tie_cap(e: u32, threads: u32) -> i32 {
    if e * threads <= 4096 {
        REG_TIE_CAP
    } else {
        0
    }
}
/// First byte of the wave-total words of the block scans (one 128-byte row per pass).
pub const REG_WT: i32 = REG_TIE + 12 * REG_TIE_CAP;
pub const REG_LDS: u32 = (REG_WT + 8 * 128) as u32;

/// The sampled-pivot variant (`topk_samp_stage`, docs/g1250-indexer.md 2.2.6): the LDS behind the register-resident layout: the sample histogram `HS` and the survivor-list histogram `LH` (2080 words each), the survivor list
/// (`SAMP_CAP` keys, `SAMP_CAP` columns), the tie composites + columns (128 + 128 words), the rank words (128) and the done flag (16 bytes).
pub const SAMP_CAP: i32 = 2048;
pub const SAMP_HS: i32 = REG_WT + 8 * 128;
pub const SAMP_LH: i32 = SAMP_HS + REG_HSZ;
/// (the list tiles hold `SAMP_CAP` entries plus one sink slot per thread: the masked lanes' writes; the flag tile holds the done flag, the survivor count and one sink word per thread)
pub const SAMP_LK: i32 = SAMP_LH + REG_HSZ;
pub const SAMP_LC: i32 = SAMP_LK + 4 * (SAMP_CAP + 1024);
pub const SAMP_FL: i32 = SAMP_LC + 4 * (SAMP_CAP + 1024);
pub const SAMP_FLS: i32 = SAMP_FL + 16;
pub const SAMP_LDS: u32 = (SAMP_FLS + 4096) as u32;
/// The multi-CTA form's three more one-word flag tiles (the pivot bin, the arrival ticket, the candidate check), each `16 + 4096` bytes: the word and one sink word per thread.
pub const fn ms_flag(i: i32) -> i32 {
    SAMP_FLS + 4096 + i * (16 + 4096)
}
pub const MS_LDS: u32 = (ms_flag(3)) as u32;

/// The declared tiles of the register-resident select.
pub struct RegTiles<'a> {
    pub h: [&'a Shared; 3],
    pub res: &'a Shared,
    pub cs: &'a Shared,
    /// the rank words of the parallel tie finish (`tie cap` words behind the tie composites and columns)
    pub rk: &'a Shared,
    /// the wave totals of the block scans (3 x 32 words)
    pub wt: &'a Shared,
    /// stage-timing probe (`_tm` kernels): the byte offset behind the row outputs where lane 0 of the CTA stores its shader-clock stamps
    pub tm: Option<ValueId>,
}

/// One shader-clock stamp of the stage-timing probe: thread 0 stores the low word of `s_get_shader_cycles_u64` at word `idx` behind the row outputs (every other lane stores out of range).
fn tm_stamp(b: &mut FnBuilder, cx: &TopkRow, tm: Option<ValueId>, idx: i32) {
    if let Some(base) = tm {
        let c = b.shader_cycles();
        let lo = b.let_(Op::PtrLo(Opnd::Val(c)));
        let is0 = b.cmp(CmpPred::Eq, CmpTy::I32, cx.tid, 0);
        let off = b.bind_i32(ev(base) + 4 * idx);
        let oob = b.c_i32(0x7fff_ff00);
        let off = sel_i32(b, is0, off, oob);
        let f = b.bitcast_f32(lo);
        b.buffer_store_f32(cx.r_o, off, 0i32, 0, f);
    }
}

/// `topk.reg` (S): the exact K-th largest key select of a row of `len > K` columns (`len <= threads * e`) with the whole row held in registers (`e` keys per each of `threads` threads): the row is read from memory ONCE, every radix
/// pass (4 x 8 bits) builds its histogram from the registers into its own LDS tile (all four zeroed ahead of the loads' arrival, no clear barrier), ONE wave scans the 256 bins (32 lanes x 8 bins, a DPP
/// inclusive scan, the owner lane walks its 8 bins) and every thread reads the `(bin, before)` result back: two barriers per pass (histogram complete, result visible) instead of the six of the
/// block-wide scan, no re-read of the row between passes, then the emit pass over the registers (every key > the threshold through an LDS counter, the first `rem` equal ones through a second counter).
pub fn topk_reg_stage(b: &mut FnBuilder, cx: &TopkRow, t: &RegTiles<'_>, e: u32, threads: u32) -> StageInst<'static> {
    let mut u = Units::new();
    let cx = *cx;
    u.capture(b, "topk.reg", |b| reg_body(b, &cx, t, e, threads));
    StageInst::new("select.radix_topk_reg", Prim::S, "topk.reg", contract(), u).param("k", cx.k).param("passes", "11-bit first pass + wave-0 tie finish (else 11 + 11 + 10 bit passes)").param("elements_per_thread", e).param("threads", threads).param("wave", 32)
}

/// The body of `topk.reg` (also the exact fallback of `topk_samp_stage`).
fn reg_body(b: &mut FnBuilder, cx: &TopkRow, t: &RegTiles<'_>, e: u32, threads: u32) {
    let cx = *cx;
    {
        let kc = b.c_i32(cx.k as i32);
        let oob = b.c_i32(0x7fff_ff00);
        let long_row = b.cmp(CmpPred::Gt, CmpTy::I32, cx.len, kc);
        let (k, tid) = (cx.k, cx.tid);
        b.if_(long_row, |b| {
            tm_stamp(b, &cx, t.tm, 0);
            // the row loads, issued first (the zeroing below overlaps their latency)
            let mut raw = Vec::new();
            for i in 0..e as i32 {
                let idx = b.bind_i32(ev(tid) + i * threads as i32);
                let off = b.bind_i32(ev(cx.rowb) + (ev(idx) << 2));
                let x = b.buffer_load_f32(cx.r_l, off, 0i32, 0);
                let ok = b.cmp(CmpPred::Lt, CmpTy::I32, idx, cx.len);
                raw.push((idx, ok, x));
            }
            // zero the three pass histograms with 16-byte stores (a tile is 2080 words = 520 chunks; thread `t` writes the chunks `t`, `t + T`, .. clamped to the last: redundant identical writers), the result words
            // and the counters (the three words at REG_CNT: `>`, `==` and the tie-candidate counter)
            let z4 = b.frag_cat(&[Opnd::I32(0); 4]);
            let zchunks = REG_HIST_WORDS / 4;
            let nz = (zchunks as u32).div_ceil(threads) as i32;
            for p in 0..3i32 {
                for j in 0..nz {
                    let w0 = b.bind_i32(ev(tid) + j * threads as i32);
                    let w = b.let_(Op::MinI32(Opnd::Val(w0), Opnd::I32(zchunks - 1)));
                    let a = b.bind_i32((ev(w) << 4) + REG_H + p * REG_HSZ);
                    t.h[p as usize].at(&SlotIdx::new(0, 1)).write(b, |b| b.store_lds(a, z4, MemTy::B128, false));
                }
            }
            let ar = b.bind_i32(((ev(tid) & 15) << 2) + REG_RES);
            t.res.at(&SlotIdx::new(0, 0)).write(b, |b| b.store_lds(ar, cx.zero, MemTy::B32, false));
            let sink_e = b.bind_i32((ev(tid) << 2) + REG_SINK);
            let is3 = b.cmp(CmpPred::Lt, CmpTy::I32, tid, 3);
            let ca = b.bind_i32(REG_CNT + (ev(tid) << 2));
            let ca = sel_i32(b, is3, ca, sink_e);
            t.cs.at(&SlotIdx::new(0, 0)).write(b, |b| b.store_lds(ca, cx.zero, MemTy::B32, false));
            // the tie composites and the rank words (128 + 128 words behind the columns) start zero
            if reg_tie_cap(e, threads) > 0 {
                let tc = reg_tie_cap(e, threads);
                let z4 = b.frag_cat(&[Opnd::I32(0); 4]);
                let w = b.bind_i32(ev(tid) & (tc / 4 - 1));
                let a = b.bind_i32((ev(w) << 4) + REG_TIE);
                t.cs.at(&SlotIdx::new(0, 0)).write(b, |b| b.store_lds(a, z4, MemTy::B128, false));
                let a = b.bind_i32((ev(w) << 4) + REG_TIE + 8 * tc);
                t.rk.at(&SlotIdx::new(0, 0)).write(b, |b| b.store_lds(a, z4, MemTy::B128, false));
            }
            b.wait_lds(0);
            b.barrier();
            tm_stamp(b, &cx, t.tm, 1);
            let keys: Vec<(ValueId, ValueId, ValueId)> = raw.iter().map(|&(idx, ok, x)| (idx, ok, key_of(b, x))).collect();
            // the radix passes (11 + 11 + 10 bits)
            let wave_u = b.read_first_lane(cx.wave);
            let is_w0 = b.cmp(CmpPred::Lt, CmpTy::I32, wave_u, 1);
            let sink_w = b.bind_i32(2048 + (ev(tid) & 31));
            let zero_c = b.c_i32(0);
            // the block collectives (every thread takes part): `lane_scan` = the wave32 inclusive scan over the lanes (DPP row scans + the row-0 tail), `block_scan(v, row, ver)` = the exclusive scan of one i32 per thread over
            // the whole block (wave scans, the wave totals through the LDS row `row` of `WT` behind ONE barrier, every wave scans the totals in its lanes) and the block total
            let lane_v = b.bind_i32(ev(tid) & 31);
            let lane_scan = |b: &mut FnBuilder, sum: ValueId| -> ValueId {
                let mut v = sum;
                for c in [DppCtrl::RowShr(1), DppCtrl::RowShr(2), DppCtrl::RowShr(4), DppCtrl::RowShr(8)] {
                    v = b.dpp_alu(DppAluOp::AddU32, Dpp { ctrl: c, row_mask: 0xf, bank_mask: 0xf, bound_zero: true }, v, v, v);
                }
                let hi_row = b.cmp(CmpPred::Ge, CmpTy::I32, lane_v, 16);
                let tail = b.read_lane(v, 15);
                let vt = b.add_i32(v, tail);
                sel_i32(b, hi_row, vt, v)
            };
            let block_scan = |b: &mut FnBuilder, v: ValueId, row: i32, ver: i32| -> (ValueId, ValueId) {
                let zero = b.c_i32(0);
                let incl_w = lane_scan(b, v);
                let wtot = b.read_lane(incl_w, 31);
                let a_wt = b.bind_i32((ev(wave_u) << 2) + REG_WT + 128 * row);
                t.wt.at(&SlotIdx::new(0, ver)).write(b, |b| b.store_lds(a_wt, wtot, MemTy::B32, false));
                b.wait_lds(0);
                b.barrier();
                let nwv = (threads / 32) as i32;
                let lw = b.let_(Op::MinI32(Opnd::Val(lane_v), Opnd::I32(nwv - 1)));
                let a_tot = b.bind_i32((ev(lw) << 2) + REG_WT + 128 * row);
                let tot0 = t.wt.at(&SlotIdx::new(0, ver)).read(b, |b| b.load_lds(a_tot, MemTy::B32));
                b.wait_lds(0);
                let live = b.cmp(CmpPred::Lt, CmpTy::I32, lane_v, nwv);
                let tot = sel_i32(b, live, tot0, zero);
                let incl_t = lane_scan(b, tot);
                let excl_t = b.bind_i32(ev(incl_t) - ev(tot));
                let mine = b.cmp(CmpPred::Eq, CmpTy::I32, lane_v, wave_u);
                let pre_l = sel_i32(b, mine, excl_t, zero);
                let pre = wave_allreduce_w(b, 32, DppAluOp::AddU32, pre_l);
                let grand = b.read_lane(incl_t, 31);
                let excl_thr = b.bind_i32(ev(incl_w) - ev(v) + ev(pre));
                (excl_thr, grand)
            };
            // ONE radix pass `p` (histogram, wave-0 scan, result publication): `(thr, rem)` in, `(thr', rem', tie)` out (`tie` = the number of keys in the threshold bin of this pass)
            let pass = |b: &mut FnBuilder, p: usize, thr: ValueId, rem: ValueId| -> (ValueId, ValueId, ValueId) {
                let (s, bits) = REG_DIGITS[p];
                let p = p as i32;
                let nb = 1i32 << bits;
                let mask = nb - 1;
                for &(_, ok, key) in &keys {
                    let bin = b.bind_i32(ev(key).lshr(s) & mask);
                    // pass 0: every key counts; later passes: only the keys that share the threshold prefix. Their atomic is skipped by the waves that hold none (a wave-level branch): the LDS atomic unit
                    // (~32 cycles per wave-wide instruction, 16 per thread and pass at 16 keys each) is the cost of a pass, and after the 11-bit first pass only a few keys per wave still count
                    let (valid_bin, hit) = if p == 0 {
                        (sel_i32(b, ok, bin, sink_w), None)
                    } else {
                        let hi_k = b.bind_i32(ev(key).lshr(s + bits));
                        let hi_t = b.bind_i32(ev(thr).lshr(s + bits));
                        let same = b.cmp(CmpPred::Eq, CmpTy::I32, hi_k, hi_t);
                        let b1 = sel_i32(b, same, bin, sink_w);
                        let one = b.c_i32(1);
                        let zero = b.c_i32(0);
                        let same_i = sel_i32(b, same, one, zero);
                        let ok_i = sel_i32(b, ok, one, zero);
                        let m_i = b.bind_i32(ev(same_i) & ev(ok_i));
                        let m = b.cmp(CmpPred::Ne, CmpTy::I32, m_i, 0);
                        (sel_i32(b, ok, b1, sink_w), Some(b.any_lane(m)))
                    };
                    let addr = b.bind_i32((ev(valid_bin) << 2) + REG_H + p * REG_HSZ);
                    match hit {
                        None => {
                            t.h[p as usize].at(&SlotIdx::new(0, 1)).write(b, |b| b.atomic_lds(AtomicOp::AddU32, addr, 1i32, false));
                        }
                        Some(any) => b.if_(any, |b| {
                            t.h[p as usize].at(&SlotIdx::new(0, 1)).write(b, |b| b.atomic_lds(AtomicOp::AddU32, addr, 1i32, false));
                        }),
                    }
                }
                b.wait_lds(0);
                b.barrier();
                if p == 0 {
                    tm_stamp(b, &cx, t.tm, 2);
                }
                // the block-parallel scan of the `nb` bins in descending order of the cumulative count: thread `t` owns the `q = nb / threads` bins `q t ..`; a DPP inclusive scan of the thread sums per wave, the wave totals
                // through LDS (ONE barrier), every wave scans the totals in its lanes (lane `l` = wave `l`), the owner thread of the target (the keys above its bins < target <= the keys in and above them) walks its `q` bins from
                // the highest and publishes `(bin, before, tie)`
                let tgt = rem;
                let q = nb / threads as i32;
                let one = b.c_i32(1);
                let zero = b.c_i32(0);
                let abase = b.bind_i32((ev(tid) * (4 * q)) + REG_H + p * REG_HSZ);
                let mut vals: Vec<ValueId> = Vec::new();
                if q % 4 == 0 {
                    for c in 0..q / 4 {
                        let a = b.bind_i32(ev(abase) + 16 * c);
                        let f = t.h[p as usize].at(&SlotIdx::new(0, 1)).read(b, |b| b.load_lds(a, MemTy::B128));
                        vals.push(f);
                    }
                } else {
                    for j in 0..q {
                        let a = b.bind_i32(ev(abase) + 4 * j);
                        vals.push(t.h[p as usize].at(&SlotIdx::new(0, 1)).read(b, |b| b.load_lds(a, MemTy::B32)));
                    }
                }
                b.wait_lds(0);
                if q % 4 == 0 {
                    let mut flat = Vec::new();
                    for &f in &vals {
                        for d in 0..4u8 {
                            let x = b.frag4_lane(f, d);
                            flat.push(b.bitcast_i32(x));
                        }
                    }
                    vals = flat;
                }
                let mut sum = vals[0];
                for &x in &vals[1..] {
                    sum = b.add_i32(sum, x);
                }
                let (excl_thr, grand) = block_scan(b, sum, p, p + 1);
                let incl_thr = b.add_i32(excl_thr, sum);
                let above_t = b.bind_i32(ev(grand) - ev(incl_thr));
                let suffix = b.bind_i32(ev(above_t) + ev(sum));
                let g1 = b.cmp(CmpPred::Ge, CmpTy::I32, suffix, tgt);
                let g2 = b.cmp(CmpPred::Lt, CmpTy::I32, above_t, tgt);
                let g1i = sel_i32(b, g1, one, zero);
                let g2i = sel_i32(b, g2, one, zero);
                let own = b.bind_i32(ev(g1i) & ev(g2i));
                let (mut cum, mut fbin, mut fbef, mut found, mut ftie) = (above_t, zero, zero, zero, zero);
                for j in (0..q as usize).rev() {
                    let c2 = b.add_i32(cum, vals[j]);
                    let ge = b.cmp(CmpPred::Ge, CmpTy::I32, c2, tgt);
                    let ge_i = sel_i32(b, ge, one, zero);
                    let nf = b.cmp(CmpPred::Eq, CmpTy::I32, found, 0);
                    let nf_i = sel_i32(b, nf, one, zero);
                    let hit_i = b.bind_i32(ev(ge_i) & ev(nf_i));
                    let hit = b.cmp(CmpPred::Ne, CmpTy::I32, hit_i, 0);
                    let binj = b.bind_i32((ev(tid) * q) + j as i32);
                    fbin = sel_i32(b, hit, binj, fbin);
                    fbef = sel_i32(b, hit, cum, fbef);
                    ftie = sel_i32(b, hit, vals[j], ftie);
                    found = b.bind_i32(ev(found) | ev(hit_i));
                    cum = c2;
                }
                let wr = b.cmp(CmpPred::Ne, CmpTy::I32, own, 0);
                let rp = REG_RES + 16 * p;
                let a_bin = {
                    let (x, y) = (b.c_i32(rp), b.c_i32(rp + 8));
                    sel_i32(b, wr, x, y)
                };
                t.res.at(&SlotIdx::new(0, p + 1)).write(b, |b| b.store_lds(a_bin, fbin, MemTy::B32, false));
                let a_bef = {
                    let (x, y) = (b.c_i32(rp + 4), b.c_i32(rp + 8));
                    sel_i32(b, wr, x, y)
                };
                t.res.at(&SlotIdx::new(0, p + 1)).write(b, |b| b.store_lds(a_bef, fbef, MemTy::B32, false));
                let a_tie = {
                    let (x, y) = (b.c_i32(rp + 12), b.c_i32(rp + 8));
                    sel_i32(b, wr, x, y)
                };
                t.res.at(&SlotIdx::new(0, p + 1)).write(b, |b| b.store_lds(a_tie, ftie, MemTy::B32, false));
                b.wait_lds(0);
                b.barrier();
                let (a_b, a_f, a_t) = (b.c_i32(REG_RES + 16 * p), b.c_i32(REG_RES + 16 * p + 4), b.c_i32(REG_RES + 16 * p + 12));
                let bin = t.res.at(&SlotIdx::new(0, p + 1)).read(b, |b| b.load_lds(a_b, MemTy::B32));
                let bef = t.res.at(&SlotIdx::new(0, p + 1)).read(b, |b| b.load_lds(a_f, MemTy::B32));
                let tie = t.res.at(&SlotIdx::new(0, p + 1)).read(b, |b| b.load_lds(a_t, MemTy::B32));
                b.wait_lds(0);
                if p == 0 {
                    tm_stamp(b, &cx, t.tm, 3);
                }
                let sh = b.bind_i32(ev(bin) << s);
                let thr = b.bind_i32(ev(thr) | ev(sh));
                let rem = b.bind_i32(ev(rem) - ev(bef));
                (thr, rem, tie)
            };
            // the emit pass over the registers: every key > thr takes a slot of the `>` counter (slots 0 .. K - rem), the first `rem` keys == thr a slot K - rem + (their ticket)
            let emit = |b: &mut FnBuilder, thr: ValueId, rem: ValueId| {
            let kmr = b.bind_i32(k as i32 - ev(rem));
            let cgt = b.c_i32(REG_CNT);
            let ceq = b.c_i32(REG_CNT + 4);
            for (ki, &(_, ok, key)) in keys.iter().enumerate() {
                let idx = b.bind_i32(ev(tid) + ki as i32 * threads as i32);
                let gt0 = b.cmp(CmpPred::Gt, CmpTy::U32, key, thr);
                let eq0 = b.cmp(CmpPred::Eq, CmpTy::I32, key, thr);
                let one = b.c_i32(1);
                let zero = b.c_i32(0);
                let gt_i = sel_i32(b, gt0, one, zero);
                let eq_i = sel_i32(b, eq0, one, zero);
                let ok_i = sel_i32(b, ok, one, zero);
                let gt_ok = b.bind_i32(ev(gt_i) & ev(ok_i));
                let eq_ok = b.bind_i32(ev(eq_i) & ev(ok_i));
                // only the waves that hold an element to emit run the counter atomics and the store (a wave-level branch: most waves hold none of the K of `len`)
                let any_i = b.bind_i32(ev(gt_ok) | ev(eq_ok));
                let any_c = b.cmp(CmpPred::Ne, CmpTy::I32, any_i, 0);
                let any_w = b.any_lane(any_c);
                b.if_(any_w, |b| {
                    let gt_c = b.cmp(CmpPred::Ne, CmpTy::I32, gt_ok, 0);
                    let eq_c = b.cmp(CmpPred::Ne, CmpTy::I32, eq_ok, 0);
                    let ag = sel_i32(b, gt_c, cgt, sink_e);
                    let ae = sel_i32(b, eq_c, ceq, sink_e);
                    let sg = t.cs.at(&SlotIdx::new(0, 0)).write(b, |b| b.atomic_lds(AtomicOp::AddU32, ag, 1i32, true)).unwrap();
                    let se = t.cs.at(&SlotIdx::new(0, 0)).write(b, |b| b.atomic_lds(AtomicOp::AddU32, ae, 1i32, true)).unwrap();
                    let (sg, se) = (b.bitcast_i32(sg), b.bitcast_i32(se));
                    let eq_take = b.cmp(CmpPred::Lt, CmpTy::I32, se, rem);
                    let eq_take_i = sel_i32(b, eq_take, one, zero);
                    let eq_w = b.bind_i32(ev(eq_ok) & ev(eq_take_i));
                    let pos_e = b.bind_i32(ev(kmr) + ev(se));
                    let pos = sel_i32(b, gt_c, sg, pos_e);
                    let wr_i = b.bind_i32(ev(gt_ok) | ev(eq_w));
                    let wr = b.cmp(CmpPred::Ne, CmpTy::I32, wr_i, 0);
                    let o = b.bind_i32(ev(cx.orow) + (ev(pos) << 2));
                    let o = sel_i32(b, wr, o, oob);
                    let col = b.bind_i32(ev(cx.start) + ev(idx));
                    let cf = b.bitcast_f32(col);
                    b.buffer_store_f32(cx.r_o, o, 0i32, 0, cf);
                });
            }
            };
            // the one-pass finish (the threshold bin of the 11-bit first pass holds at most `REG_TIE_CAP` keys): every key whose top 11 bits are above the threshold bin is emitted at once (slots 0 .. above - 1 of the
            // `>` counter), the keys IN the bin are compacted into the LDS tie buffer (`REG_TIE`: key, column), and ONE wave selects the `rem = K - above` largest of them with a ballot-driven binary radix select over the 21 low
            // key bits (no LDS, no barrier) and stores them: no second / third histogram pass (two barriers + a bin scan each)
            let tie_cap = reg_tie_cap(e, threads);
            let fast = |b: &mut FnBuilder, thr0: ValueId, rem0: ValueId, tie: ValueId| {
                let bin0 = b.bind_i32(ev(thr0).lshr(21));
                let above0 = b.bind_i32(k as i32 - ev(rem0));
                let one = b.c_i32(1);
                let zero = b.c_i32(0);
                // no LDS atomics: every thread counts its keys above the bin and in it (packed `above << 16 | in`), ONE block scan hands every thread its first output slot / tie ticket, the elements then take
                // consecutive ones in register order
                let mut fl: Vec<(ValueId, ValueId, ValueId, ValueId)> = Vec::new();
                let (mut cg, mut ce) = (zero, zero);
                for &(idx, ok, key) in keys.iter() {
                    let hi = b.bind_i32(ev(key).lshr(21));
                    let gt0 = b.cmp(CmpPred::Gt, CmpTy::U32, hi, bin0);
                    let eq0 = b.cmp(CmpPred::Eq, CmpTy::I32, hi, bin0);
                    let gt_i = sel_i32(b, gt0, one, zero);
                    let eq_i = sel_i32(b, eq0, one, zero);
                    let ok_i = sel_i32(b, ok, one, zero);
                    let gt_ok = b.bind_i32(ev(gt_i) & ev(ok_i));
                    let eq_ok = b.bind_i32(ev(eq_i) & ev(ok_i));
                    cg = b.add_i32(cg, gt_ok);
                    ce = b.add_i32(ce, eq_ok);
                    fl.push((idx, key, gt_ok, eq_ok));
                }
                let packed = b.bind_i32((ev(cg) << 16) + ev(ce));
                let (excl, _) = block_scan(b, packed, 3, 4);
                let mut pg = b.bind_i32(ev(excl).lshr(16));
                let mut pe = b.bind_i32(ev(excl) & 0xffff);
                for &(idx, key, gt_ok, eq_ok) in fl.iter() {
                    let gt_c = b.cmp(CmpPred::Ne, CmpTy::I32, gt_ok, 0);
                    let eq_c = b.cmp(CmpPred::Ne, CmpTy::I32, eq_ok, 0);
                    let col = b.bind_i32(ev(cx.start) + ev(idx));
                    // the keys above the bin: the column goes straight to its output slot
                    let o = b.bind_i32(ev(cx.orow) + (ev(pg) << 2));
                    let o = sel_i32(b, gt_c, o, oob);
                    let cf = b.bitcast_f32(col);
                    b.buffer_store_f32(cx.r_o, o, 0i32, 0, cf);
                    // the keys in the bin: (composite key, column) to the tie buffer (a lane without one writes its own sink word twice)
                    // (in range by construction: the fast path runs only when the bin holds at most REG_TIE_CAP keys; the clamp lets the verifier prove the LDS address)
                    let stm = b.let_(Op::MinI32(Opnd::Val(pe), Opnd::I32(tie_cap - 1)));
                    let stc = b.let_(Op::Bin(BinOp::MaxI32, Opnd::Val(stm), Opnd::I32(0)));
                    let ck0 = b.bind_i32((ev(key) & 0x1f_ffff) << 7);
                    let ck = b.bind_i32(ev(ck0) | (tie_cap - 1 - ev(stc)));
                    let ta = b.bind_i32((ev(stc) << 2) + REG_TIE);
                    let ta = sel_i32(b, eq_c, ta, sink_e);
                    let ta2 = b.bind_i32((ev(stc) << 2) + REG_TIE + 4 * tie_cap);
                    let ta2 = sel_i32(b, eq_c, ta2, sink_e);
                    t.cs.at(&SlotIdx::new(0, 0)).write(b, |b| {
                        b.store_lds(ta, ck, MemTy::B32, false);
                        b.store_lds(ta2, idx, MemTy::B32, false);
                    });
                    pg = b.add_i32(pg, gt_ok);
                    pe = b.add_i32(pe, eq_ok);
                }
                b.wait_lds(0);
                b.barrier();
                tm_stamp(b, &cx, t.tm, 4);
                let tie_u = b.read_first_lane(tie);
                let cap = tie_cap;
                // the parallel rank finish. The tie buffer holds one composite key per bin key, `(key & 0x1fffff) << 7 | (127 - ticket)`: all keys of the bin share the top 11 bits, the ticket (arrival order) breaks exact
                // ties, so the composites are all distinct and the rank `#{composites > mine}` is a permutation. Entries `i = tid & 127` x partial counts over the entry block `tid >> 7` of every thread (1024 threads: 8 blocks of
                // 16 entries), summed into `RANK[i]` by LDS atomics, one barrier, then the first `rem0` ranks store their column to the slot `above0 + rank` (the keys above the bin took the slots 0 .. above0 - 1).
                // Stale entries (>= tie_u) are zero (zeroed at kernel start) and never greater than a real composite.
                let tie_u = b.read_first_lane(tie);
                let cap = tie_cap;
                let nblk = (threads as i32) / cap;
                let epb = cap / nblk;
                let ti = b.bind_i32(ev(tid) & (cap - 1));
                let blk = b.bind_i32(ev(tid).lshr(cap.trailing_zeros() as i32));
                let ak = b.bind_i32((ev(ti) << 2) + REG_TIE);
                let mykey = t.cs.at(&SlotIdx::new(0, 0)).read(b, |b| b.load_lds(ak, MemTy::B32));
                let mut part = [zero, zero];
                let eb = b.bind_i32((ev(blk) * (4 * epb)) + REG_TIE);
                let mut fk = Vec::new();
                for q in 0..(epb / 4) {
                    let a = b.bind_i32(ev(eb) + 16 * q);
                    fk.push(t.cs.at(&SlotIdx::new(0, 0)).read(b, |b| b.load_lds(a, MemTy::B128)));
                }
                b.wait_lds(0);
                for (q, &f) in fk.iter().enumerate() {
                    for d in 0..4usize {
                        let kj = b.frag4_lane(f, d as u8);
                        let kj = b.bitcast_i32(kj);
                        let gt = b.cmp(CmpPred::Gt, CmpTy::U32, kj, mykey);
                        let g_i = sel_i32(b, gt, one, zero);
                        part[d & 1] = b.add_i32(part[d & 1], g_i);
                        let _ = q;
                    }
                }
                let pr = b.add_i32(part[0], part[1]);
                let ar = b.bind_i32((ev(ti) << 2) + REG_TIE + 8 * cap);
                t.rk.at(&SlotIdx::new(0, 0)).write(b, |b| b.atomic_lds(AtomicOp::AddU32, ar, pr, false));
                b.wait_lds(0);
                b.barrier();
                tm_stamp(b, &cx, t.tm, 5);
                let in_w = b.cmp(CmpPred::Lt, CmpTy::I32, wave_u, cap / 32);
                b.if_(in_w, |b| {
                    let tic = b.let_(Op::MinI32(Opnd::Val(tid), Opnd::I32(cap - 1)));
                    let ar = b.bind_i32((ev(tic) << 2) + REG_TIE + 8 * cap);
                    let rank = t.rk.at(&SlotIdx::new(0, 0)).read(b, |b| b.load_lds(ar, MemTy::B32));
                    let ac = b.bind_i32((ev(tic) << 2) + REG_TIE + 4 * cap);
                    let mycol = t.cs.at(&SlotIdx::new(0, 0)).read(b, |b| b.load_lds(ac, MemTy::B32));
                    b.wait_lds(0);
                    let own = b.cmp(CmpPred::Lt, CmpTy::I32, tid, tie_u);
                    let take = b.cmp(CmpPred::Lt, CmpTy::I32, rank, rem0);
                    let own_i = sel_i32(b, own, one, zero);
                    let take_i = sel_i32(b, take, one, zero);
                    let wr_i = b.bind_i32(ev(own_i) & ev(take_i));
                    let wr = b.cmp(CmpPred::Ne, CmpTy::I32, wr_i, 0);
                    let pos = b.bind_i32(ev(above0) + ev(rank));
                    let o = b.bind_i32(ev(cx.orow) + (ev(pos) << 2));
                    let o = sel_i32(b, wr, o, oob);
                    let col = b.bind_i32(ev(cx.start) + ev(mycol));
                    let cf = b.bitcast_f32(col);
                    b.buffer_store_f32(cx.r_o, o, 0i32, 0, cf);
                });
            };
            let (thr0, rem0, tie0) = pass(b, 0, zero_c, kc);
            let tie_u = b.read_first_lane(tie0);
            let fast_ok = b.cmp(CmpPred::Le, CmpTy::I32, tie_u, tie_cap.max(1));
            let slow = |b: &mut FnBuilder| {
                let (thr1, rem1, _) = pass(b, 1, thr0, rem0);
                let (thr2, rem2, _) = pass(b, 2, thr1, rem1);
                emit(b, thr2, rem2);
            };
            if tie_cap > 0 {
                b.if_else(fast_ok, |b| fast(b, thr0, rem0, tie0), slow);
            } else {
                slow(b);
            }
            tm_stamp(b, &cx, t.tm, 6);
        });
    }
}

// ------------------------------------------------------------------------------------------------------------------------------ #12: sampled-pivot top-K

/// The per-thread block context of the free block collectives below.
#[derive(Clone, Copy)]
struct BlkCtx {
    tid: ValueId,
    lane: ValueId,
    /// the wave id (wave-uniform)
    wave_u: ValueId,
    threads: u32,
}

/// The wave32 inclusive scan over the lanes (DPP row scans + the row-0 tail).
fn blk_lane_scan(b: &mut FnBuilder, bk: &BlkCtx, sum: ValueId) -> ValueId {
    let mut v = sum;
    for c in [DppCtrl::RowShr(1), DppCtrl::RowShr(2), DppCtrl::RowShr(4), DppCtrl::RowShr(8)] {
        v = b.dpp_alu(DppAluOp::AddU32, Dpp { ctrl: c, row_mask: 0xf, bank_mask: 0xf, bound_zero: true }, v, v, v);
    }
    let hi_row = b.cmp(CmpPred::Ge, CmpTy::I32, bk.lane, 16);
    let tail = b.read_lane(v, 15);
    let vt = b.add_i32(v, tail);
    sel_i32(b, hi_row, vt, v)
}

/// The exclusive scan of one i32 per thread over the whole block and the block total: wave scans, the wave totals through the LDS row `row` of `WT` behind ONE barrier, every wave scans the totals in its lanes.
fn blk_scan(b: &mut FnBuilder, bk: &BlkCtx, wt: &Shared, v: ValueId, row: i32, ver: i32) -> (ValueId, ValueId) {
    let zero = b.c_i32(0);
    let incl_w = blk_lane_scan(b, bk, v);
    let wtot = b.read_lane(incl_w, 31);
    let a_wt = b.bind_i32((ev(bk.wave_u) << 2) + REG_WT + 128 * row);
    wt.at(&SlotIdx::new(0, ver)).write(b, |b| b.store_lds(a_wt, wtot, MemTy::B32, false));
    b.wait_lds(0);
    b.barrier();
    let nwv = (bk.threads / 32) as i32;
    let lw = b.let_(Op::MinI32(Opnd::Val(bk.lane), Opnd::I32(nwv - 1)));
    let a_tot = b.bind_i32((ev(lw) << 2) + REG_WT + 128 * row);
    let tot0 = wt.at(&SlotIdx::new(0, ver)).read(b, |b| b.load_lds(a_tot, MemTy::B32));
    b.wait_lds(0);
    let live = b.cmp(CmpPred::Lt, CmpTy::I32, bk.lane, nwv);
    let tot = sel_i32(b, live, tot0, zero);
    let incl_t = blk_lane_scan(b, bk, tot);
    let excl_t = b.bind_i32(ev(incl_t) - ev(tot));
    let mine = b.cmp(CmpPred::Eq, CmpTy::I32, bk.lane, bk.wave_u);
    let pre_l = sel_i32(b, mine, excl_t, zero);
    let pre = wave_allreduce_w(b, 32, DppAluOp::AddU32, pre_l);
    let grand = b.read_lane(incl_t, 31);
    let excl_thr = b.bind_i32(ev(incl_w) - ev(v) + ev(pre));
    (excl_thr, grand)
}

/// The survivor test of a thread's keys: key `i` of the thread (column `cbase + i`) survives when it is a column of the row (`i < len - cbase`) and its top 11 bits are at least `pb`. With `h1 = top bits + 1` for a column of the
/// row and 0 past it, `h1 > pb` <=> `hi >= pb` and the column exists (one select and one compare instead of a range compare, two selects and an AND). Returns the wave masks `ballot(hit_i)` of the keys (one SGPR per key; wave32: the
/// low half of the ballot is the mask), `chunk` keys at a time phase by phase (the dependent chains of different keys interleave in the instruction stream).
fn survivor_masks(b: &mut FnBuilder, keys: &[ValueId], cbase: ValueId, len: ValueId, pb: ValueId, chunk: usize) -> Vec<ValueId> {
    let zero = b.c_i32(0);
    let one = b.c_i32(1);
    let nv0 = b.bind_i32(ev(len) - ev(cbase));
    let nv = b.bin(BinOp::MaxI32, nv0, 0i32);
    let mut masks = Vec::new();
    for c0 in (0..keys.len()).step_by(chunk) {
        let c1 = (c0 + chunk).min(keys.len());
        let oks: Vec<ValueId> = (c0..c1).map(|i| b.cmp(CmpPred::Gt, CmpTy::I32, nv, i as i32)).collect();
        let h1s: Vec<ValueId> = (c0..c1).map(|i| b.bind_i32((ev(keys[i]).lshr(21)) + 1)).collect();
        let h1s: Vec<ValueId> = (0..oks.len()).map(|j| sel_i32(b, oks[j], h1s[j], zero)).collect();
        let hits: Vec<ValueId> = h1s.iter().map(|&h| b.cmp(CmpPred::Gt, CmpTy::U32, h, pb)).collect();
        let his: Vec<ValueId> = hits.iter().map(|&h| sel_i32(b, h, one, zero)).collect();
        for &h in &his {
            masks.push(b.let_(Op::Ballot { cond: Opnd::Val(h), hi: false }));
        }
    }
    masks
}

/// The survivor list slots by wave ballot (wave32): per key `i` the wave mask `m_i = ballot(hit_i)` (`v_cmp_ne_u32_e64` into one SGPR); a wave's survivors take consecutive slots in key order, lane order inside a key
/// (`slot = base + sum_{j < i} popcount(m_j) + mbcnt_lo(m_i)`: `v_mbcnt_lo_u32_b32` / `v_bcnt_u32_b32` with the running count as the accumulator, 2 instructions per key, no per-thread count and no per-thread scan);
/// the wave totals go through the LDS row `row` of `WT` behind ONE barrier and every wave scans them in its lanes (the second half of `blk_scan`). Returns the wave's base slot and the block total; the slots are
/// made key by key with `ballot_next` (the masks are SGPRs, only the running slot is a VGPR).
fn ballot_slots(b: &mut FnBuilder, bk: &BlkCtx, wt: &Shared, masks: &[Opnd], row: i32, ver: i32) -> (ValueId, ValueId) {
    let zero = b.c_i32(0);
    let mut wtot = zero;
    for &m in masks {
        wtot = b.bin(BinOp::BcntAdd, m, wtot);
    }
    let a_wt = b.bind_i32((ev(bk.wave_u) << 2) + REG_WT + 128 * row);
    wt.at(&SlotIdx::new(0, ver)).write(b, |b| b.store_lds(a_wt, wtot, MemTy::B32, false));
    b.wait_lds(0);
    b.barrier();
    let nwv = (bk.threads / 32) as i32;
    let lw = b.let_(Op::MinI32(Opnd::Val(bk.lane), Opnd::I32(nwv - 1)));
    let a_tot = b.bind_i32((ev(lw) << 2) + REG_WT + 128 * row);
    let tot0 = wt.at(&SlotIdx::new(0, ver)).read(b, |b| b.load_lds(a_tot, MemTy::B32));
    b.wait_lds(0);
    let live = b.cmp(CmpPred::Lt, CmpTy::I32, bk.lane, nwv);
    let tot = sel_i32(b, live, tot0, zero);
    let incl_t = blk_lane_scan(b, bk, tot);
    let excl_t = b.bind_i32(ev(incl_t) - ev(tot));
    let mine = b.cmp(CmpPred::Eq, CmpTy::I32, bk.lane, bk.wave_u);
    let pre_l = sel_i32(b, mine, excl_t, zero);
    let pre = wave_allreduce_w(b, 32, DppAluOp::AddU32, pre_l);
    let grand = b.read_lane(incl_t, 31);
    (pre, grand)
}

/// The slot of the next key of `ballot_slots` (`run` = the wave's running slot, starting at the wave base): `(slot of this lane, the running slot after the key)`.
fn ballot_next(b: &mut FnBuilder, mask: Opnd, run: ValueId) -> (ValueId, ValueId) {
    (b.bin(BinOp::MbcntLo, mask, run), b.bin(BinOp::BcntAdd, mask, run))
}

/// The bin of the `tgt`-th largest key of a histogram of `nb` bins (a block-parallel scan in descending order of the cumulative count: thread `t` owns the `nb / threads` bins `q t ..`, the owner of the target walks its bins) as
/// `(bin, keys above the bin, keys in it)`, uniform; the histogram has been completed by a barrier; `row` selects the WT row / RES row (`REG_RES + 16 row`) and `ver` their tile version. A target above the total leaves `(0, 0, 0)`
/// (the RES words start zero).
fn blk_find(b: &mut FnBuilder, bk: &BlkCtx, wt: &Shared, res: &Shared, hist: &Shared, hist_base: i32, nb: i32, tgt: ValueId, row: i32, ver: i32) -> (ValueId, ValueId, ValueId) {
    let q = nb / bk.threads as i32;
    let one = b.c_i32(1);
    let zero = b.c_i32(0);
    let abase = b.bind_i32((ev(bk.tid) * (4 * q)) + hist_base);
    let mut vals: Vec<ValueId> = Vec::new();
    if q % 4 == 0 {
        for c in 0..q / 4 {
            let a = b.bind_i32(ev(abase) + 16 * c);
            let f = hist.at(&SlotIdx::new(0, 1)).read(b, |b| b.load_lds(a, MemTy::B128));
            vals.push(f);
        }
    } else {
        for j in 0..q {
            let a = b.bind_i32(ev(abase) + 4 * j);
            vals.push(hist.at(&SlotIdx::new(0, 1)).read(b, |b| b.load_lds(a, MemTy::B32)));
        }
    }
    b.wait_lds(0);
    if q % 4 == 0 {
        let mut flat = Vec::new();
        for &f in &vals {
            for d in 0..4u8 {
                let x = b.frag4_lane(f, d);
                flat.push(b.bitcast_i32(x));
            }
        }
        vals = flat;
    }
    let mut sum = vals[0];
    for &x in &vals[1..] {
        sum = b.add_i32(sum, x);
    }
    let (excl_thr, grand) = blk_scan(b, bk, wt, sum, row, ver);
    let incl_thr = b.add_i32(excl_thr, sum);
    let above_t = b.bind_i32(ev(grand) - ev(incl_thr));
    let suffix = b.bind_i32(ev(above_t) + ev(sum));
    let g1 = b.cmp(CmpPred::Ge, CmpTy::I32, suffix, tgt);
    let g2 = b.cmp(CmpPred::Lt, CmpTy::I32, above_t, tgt);
    let g1i = sel_i32(b, g1, one, zero);
    let g2i = sel_i32(b, g2, one, zero);
    let own = b.bind_i32(ev(g1i) & ev(g2i));
    let (mut cum, mut fbin, mut fbef, mut found, mut ftie) = (above_t, zero, zero, zero, zero);
    for j in (0..q as usize).rev() {
        let c2 = b.add_i32(cum, vals[j]);
        let ge = b.cmp(CmpPred::Ge, CmpTy::I32, c2, tgt);
        let ge_i = sel_i32(b, ge, one, zero);
        let nf = b.cmp(CmpPred::Eq, CmpTy::I32, found, 0);
        let nf_i = sel_i32(b, nf, one, zero);
        let hit_i = b.bind_i32(ev(ge_i) & ev(nf_i));
        let hit = b.cmp(CmpPred::Ne, CmpTy::I32, hit_i, 0);
        let binj = b.bind_i32((ev(bk.tid) * q) + j as i32);
        fbin = sel_i32(b, hit, binj, fbin);
        fbef = sel_i32(b, hit, cum, fbef);
        ftie = sel_i32(b, hit, vals[j], ftie);
        found = b.bind_i32(ev(found) | ev(hit_i));
        cum = c2;
    }
    let wr = b.cmp(CmpPred::Ne, CmpTy::I32, own, 0);
    let rp = REG_RES + 16 * row;
    for (w, val) in [(0, fbin), (4, fbef), (12, ftie)] {
        let (x, y) = (b.c_i32(rp + w), b.c_i32(rp + 8));
        let a = sel_i32(b, wr, x, y);
        res.at(&SlotIdx::new(0, ver)).write(b, |b| b.store_lds(a, val, MemTy::B32, false));
    }
    b.wait_lds(0);
    b.barrier();
    let (a_b, a_f, a_t) = (b.c_i32(rp), b.c_i32(rp + 4), b.c_i32(rp + 12));
    let bin = res.at(&SlotIdx::new(0, ver)).read(b, |b| b.load_lds(a_b, MemTy::B32));
    let bef = res.at(&SlotIdx::new(0, ver)).read(b, |b| b.load_lds(a_f, MemTy::B32));
    let tie = res.at(&SlotIdx::new(0, ver)).read(b, |b| b.load_lds(a_t, MemTy::B32));
    b.wait_lds(0);
    (bin, bef, tie)
}

/// The declared tiles of the sampled-pivot select.
pub struct SampTiles<'a> {
    /// the sample histogram and the survivor-list histogram (2080 words each)
    pub hs: &'a Shared,
    pub lh: &'a Shared,
    /// the survivor list: keys and columns (`SAMP_CAP` words each)
    pub lk: &'a Shared,
    pub lc: &'a Shared,
    /// the done flag (`SAMP_FL`)
    pub fl: &'a Shared,
    /// the result words (`REG_RES`, 8 rows), the wave totals (`REG_WT`, 8 rows) and the counter / sink tile (`REG_CNT ..`)
    pub res: &'a Shared,
    pub wt: &'a Shared,
    pub cs: &'a Shared,
    /// stage-timing probe offset (see `RegTiles::tm`)
    pub tm: Option<ValueId>,
    /// the tiles of the exact register-resident select that finishes the rows this stage does not
    pub reg: &'a RegTiles<'a>,
}

/// The target rank of the sample scan: the sample (every `stride`-th column of the row) holds `len / stride` keys, so the `K / stride` largest of it stand for the `K` largest of the row; `1.45 K / stride + 8` leaves the
/// pivot below the K-th key with a margin of more than three standard deviations of the sampled rank (the survivor count is checked, so a miss costs time, never exactness).
pub fn samp_target(k: i64, stride: i32) -> i32 {
    ((k as f64) * 1.45 / stride as f64).ceil() as i32 + 8
}

/// The tiles of the survivor-list select.
struct ListSel<'a> {
    lh: &'a Shared,
    wt: &'a Shared,
    res: &'a Shared,
    cs: &'a Shared,
    rk: &'a Shared,
    fl: &'a Shared,
}

/// The exact select of a survivor list (`topk_samp_stage` step 3, shared with the multi-CTA form): `raw` = the `(valid, column, key)` entries of every thread (all keys >= the pivot key `pb << 21`; the valid ones together hold the
/// survivors of the row, at least K of them), the offset digit `min((key - (pb << 21)) >> 15, 2047)`, one block scan, the no-atomics fill and the rank finish; on success the done flag (`SAMP_FL`) is cleared (a failed check - a threshold
/// bin with more than 128 keys or the clamp bin - leaves it set). Block-uniform control flow only; every thread of the block calls it.
fn list_select(b: &mut FnBuilder, cx: &TopkRow, bk: &BlkCtx, ls: &ListSel<'_>, base: ValueId, shift: ValueId, raw: &[(ValueId, ValueId, ValueId)], tm: Option<ValueId>) {
    let (tid, threads, k, wave_u) = (bk.tid, bk.threads, cx.k, bk.wave_u);
    let kc = b.c_i32(k as i32);
    let oob = b.c_i32(0x7fff_ff00);
    let one = b.c_i32(1);
    let zero = b.c_i32(0);
    let sink_w = b.bind_i32(2048 + (ev(tid) & 31));
    let sink_e = b.bind_i32((ev(tid) << 2) + REG_SINK);
    let fl_sink = b.bind_i32((ev(tid) << 2) + SAMP_FLS);
    let is0 = b.cmp(CmpPred::Eq, CmpTy::I32, tid, 0);
    // (the offset digit of a key: `min((key - base) >> shift, 2047)`: `base` = `pb << 21`, `shift` = 15 for the bin-bounded pivot, `base` = the exact pivot and `shift` chosen from the sample span for a refined one)
    let vmask = {
        let sh1 = b.shl_i32(one, shift);
        b.bind_i32(ev(sh1) - 1)
    };
    let mut ents: Vec<(ValueId, ValueId, ValueId, ValueId)> = Vec::new(); // (ok, col, key', digit)
        for &(ok, c2, k2) in raw {
            let kp = b.bind_i32(ev(k2) - ev(base));
            let d0 = b.bind_i32(ev(kp).lshr(ev(shift)));
            let dg = b.bin(BinOp::MinU32, d0, 2047i32);
            ents.push((ok, c2, kp, dg));
        }
        for &(ok, _, _, dg) in &ents {
            let bin = sel_i32(b, ok, dg, sink_w);
            let addr = b.bind_i32((ev(bin) << 2) + SAMP_LH);
            ls.lh.at(&SlotIdx::new(0, 1)).write(b, |b| b.atomic_lds(AtomicOp::AddU32, addr, 1i32, false));
        }
        b.wait_lds(0);
        b.barrier();
        let (bin0, bef0, tie0) = blk_find(b, bk, ls.wt, ls.res, ls.lh, SAMP_LH, 2048, kc, 6, 7);
        tm_stamp(b, &cx, tm, 12);
        let rem0 = b.bind_i32(k as i32 - ev(bef0));
        let _ = rem0;
        let tie_u = b.read_first_lane(tie0);
        let bin_u = b.read_first_lane(bin0);
        let c1 = b.cmp(CmpPred::Le, CmpTy::I32, tie_u, REG_TIE_CAP);
        let c2 = b.cmp(CmpPred::Lt, CmpTy::I32, bin_u, 2047);
        let f1 = sel_i32(b, c1, one, zero);
        let f2 = sel_i32(b, c2, one, zero);
        let fast_i = b.bind_i32(ev(f1) & ev(f2));
        let fast_ok = b.cmp(CmpPred::Ne, CmpTy::I32, fast_i, 0);
        b.if_(fast_ok, |b| {
            let cap = REG_TIE_CAP;
            // the no-atomics fill: the keys above the bin take consecutive output slots, the keys in it consecutive tie tickets (one block scan of the packed counts `above << 16 | in`)
            let mut fl: Vec<(ValueId, ValueId, ValueId, ValueId, ValueId)> = Vec::new();
            let (mut cg, mut ce) = (zero, zero);
            for &(ok, c2, kp, dg) in &ents {
                let gt0 = b.cmp(CmpPred::Gt, CmpTy::I32, dg, bin0);
                let eq0 = b.cmp(CmpPred::Eq, CmpTy::I32, dg, bin0);
                let gt_i = sel_i32(b, gt0, one, zero);
                let eq_i = sel_i32(b, eq0, one, zero);
                let ok_i = sel_i32(b, ok, one, zero);
                let gt_ok = b.bind_i32(ev(gt_i) & ev(ok_i));
                let eq_ok = b.bind_i32(ev(eq_i) & ev(ok_i));
                cg = b.add_i32(cg, gt_ok);
                ce = b.add_i32(ce, eq_ok);
                fl.push((c2, kp, gt_ok, eq_ok, ok));
            }
            let packed = b.bind_i32((ev(cg) << 16) + ev(ce));
            let (excl2, _) = blk_scan(b, bk, ls.wt, packed, 7, 8);
            let mut pg = b.bind_i32(ev(excl2).lshr(16));
            let mut pe = b.bind_i32(ev(excl2) & 0xffff);
            for &(c2, kp, gt_ok, eq_ok, _) in fl.iter() {
                let gt_c = b.cmp(CmpPred::Ne, CmpTy::I32, gt_ok, 0);
                let eq_c = b.cmp(CmpPred::Ne, CmpTy::I32, eq_ok, 0);
                let col = b.bind_i32(ev(cx.start) + ev(c2));
                let o = b.bind_i32(ev(cx.orow) + (ev(pg) << 2));
                let o = sel_i32(b, gt_c, o, oob);
                let cf = b.bitcast_f32(col);
                b.buffer_store_f32(cx.r_o, o, 0i32, 0, cf);
                let stm = b.let_(Op::MinI32(Opnd::Val(pe), Opnd::I32(cap - 1)));
                let stc = b.let_(Op::Bin(BinOp::MaxI32, Opnd::Val(stm), Opnd::I32(0)));
                let ck0 = b.bind_i32((ev(kp) & 0x1f_ffff) << 7);
                let ck = b.bind_i32(ev(ck0) | (cap - 1 - ev(stc)));
                let ta = b.bind_i32((ev(stc) << 2) + REG_TIE);
                let ta = sel_i32(b, eq_c, ta, sink_e);
                let ta2 = b.bind_i32((ev(stc) << 2) + REG_TIE + 4 * cap);
                let ta2 = sel_i32(b, eq_c, ta2, sink_e);
                ls.cs.at(&SlotIdx::new(0, 0)).write(b, |b| {
                    b.store_lds(ta, ck, MemTy::B32, false);
                    b.store_lds(ta2, c2, MemTy::B32, false);
                });
                pg = b.add_i32(pg, gt_ok);
                pe = b.add_i32(pe, eq_ok);
            }
            b.wait_lds(0);
            b.barrier();
            // the rank finish (`topk_reg_stage`): composites `(key' & 0x1fffff) << 7 | (127 - ticket)` are distinct; thread `i = tid & 127` counts the greater composites of the entry block `tid >> 7`
            let nblk = (threads as i32) / cap;
            let epb = cap / nblk;
            let ti = b.bind_i32(ev(tid) & (cap - 1));
            let blk = b.bind_i32(ev(tid).lshr(cap.trailing_zeros() as i32));
            let ak = b.bind_i32((ev(ti) << 2) + REG_TIE);
            let mykey = ls.cs.at(&SlotIdx::new(0, 0)).read(b, |b| b.load_lds(ak, MemTy::B32));
            let eb = b.bind_i32((ev(blk) * (4 * epb)) + REG_TIE);
            let mut fk = Vec::new();
            for q in 0..(epb / 4) {
                let a = b.bind_i32(ev(eb) + 16 * q);
                fk.push(ls.cs.at(&SlotIdx::new(0, 0)).read(b, |b| b.load_lds(a, MemTy::B128)));
            }
            b.wait_lds(0);
            let mut part = [zero, zero];
            for &f in fk.iter() {
                for d in 0..4usize {
                    let kj = b.frag4_lane(f, d as u8);
                    let kj = b.bitcast_i32(kj);
                    let gt = b.cmp(CmpPred::Gt, CmpTy::U32, kj, mykey);
                    let g_i = sel_i32(b, gt, one, zero);
                    part[d & 1] = b.add_i32(part[d & 1], g_i);
                }
            }
            let pr = b.add_i32(part[0], part[1]);
            let ar = b.bind_i32((ev(ti) << 2) + REG_TIE + 8 * cap);
            ls.rk.at(&SlotIdx::new(0, 0)).write(b, |b| b.atomic_lds(AtomicOp::AddU32, ar, pr, false));
            b.wait_lds(0);
            b.barrier();
            let in_w = b.cmp(CmpPred::Lt, CmpTy::I32, wave_u, cap / 32);
            b.if_(in_w, |b| {
                let tic = b.let_(Op::MinI32(Opnd::Val(tid), Opnd::I32(cap - 1)));
                let ar = b.bind_i32((ev(tic) << 2) + REG_TIE + 8 * cap);
                let rank = ls.rk.at(&SlotIdx::new(0, 0)).read(b, |b| b.load_lds(ar, MemTy::B32));
                let ac = b.bind_i32((ev(tic) << 2) + REG_TIE + 4 * cap);
                let mycol = ls.cs.at(&SlotIdx::new(0, 0)).read(b, |b| b.load_lds(ac, MemTy::B32));
                b.wait_lds(0);
                let own = b.cmp(CmpPred::Lt, CmpTy::I32, tid, tie_u);
                let rem_c = b.bind_i32(k as i32 - ev(bef0));
                let take = b.cmp(CmpPred::Lt, CmpTy::I32, rank, rem_c);
                let own_i = sel_i32(b, own, one, zero);
                let take_i = sel_i32(b, take, one, zero);
                let wr_i = b.bind_i32(ev(own_i) & ev(take_i));
                let wr = b.cmp(CmpPred::Ne, CmpTy::I32, wr_i, 0);
                let pos = b.bind_i32(ev(bef0) + ev(rank));
                let o = b.bind_i32(ev(cx.orow) + (ev(pos) << 2));
                let o = sel_i32(b, wr, o, oob);
                let col = b.bind_i32(ev(cx.start) + ev(mycol));
                let cf = b.bitcast_f32(col);
                b.buffer_store_f32(cx.r_o, o, 0i32, 0, cf);
            });
            // the row is done
            let a0 = b.c_i32(SAMP_FL);
            let a0 = sel_i32(b, is0, a0, fl_sink);
            ls.fl.at(&SlotIdx::new(0, 0)).write(b, |b| b.store_lds(a0, zero, MemTy::B32, false));
        });
        // the tie fast path: a threshold bin of MORE than `REG_TIE_CAP` keys (clustered rows: a quantised distribution puts hundreds of EXACTLY EQUAL keys at the threshold) whose keys are all equal needs no tie
        // select: ANY `rem = K - above` of them complete the row. The offset digit's bin spans 2^15 key units, so keys of one bin that agree in the low 15 bits of `key - (pb << 21)` are equal. Test: every thread sums the low
        // 15 bits `v` of its in-bin keys, one block scan gives `S`; `m = round(S / n)` (`n` = the keys in the bin) is the mean of equal keys EXACTLY (`v` < 2^15, `n` <= 2048: the float quotient is within 0.01 of the integer),
        // and a second block scan counts the in-bin keys with `v != m`: zero if and only if all are equal (for unequal keys it cannot be zero whatever `m` is). Then the keys above the bin and the first `rem` keys in it
        // (one block scan of the packed counts hands out the slots) are stored straight to the output: no tie buffer, no rank finish. Otherwise the done flag stays set (the exact select takes the row).
        // (the entries of a thread are unrolled four times here: the 64-CTA form `_msamp64`, 64 entries per thread, keeps the exact fallback: the register allocator cannot place its LDS atomics below v256 otherwise)
        if raw.len() <= 32 {
            let c1n = b.cmp(CmpPred::Gt, CmpTy::I32, tie_u, REG_TIE_CAP);
            let tn_i = sel_i32(b, c1n, one, zero);
            let tie_big_i = b.bind_i32(ev(tn_i) & ev(f2));
            let tie_big = b.cmp(CmpPred::Ne, CmpTy::I32, tie_big_i, 0);
            b.if_(tie_big, |b| {
                // (the per-entry flags are recomputed in every pass: with 64 entries per thread (`_msamp64`) a vector of them would not fit the 256 VGPRs)
                let flags = |b: &mut FnBuilder, ok: ValueId, kp: ValueId, dg: ValueId| {
                    let gt0 = b.cmp(CmpPred::Gt, CmpTy::I32, dg, bin0);
                    let eq0 = b.cmp(CmpPred::Eq, CmpTy::I32, dg, bin0);
                    let gt_i = sel_i32(b, gt0, one, zero);
                    let eq_i = sel_i32(b, eq0, one, zero);
                    let ok_i = sel_i32(b, ok, one, zero);
                    let gt_ok = b.bind_i32(ev(gt_i) & ev(ok_i));
                    let eq_ok = b.bind_i32(ev(eq_i) & ev(ok_i));
                    let v = b.bind_i32(ev(kp) & ev(vmask));
                    (gt_ok, eq_ok, v)
                };
                let mut sv = zero;
                for &(ok, _, kp, dg) in &ents {
                    let (_, eq_ok, v) = flags(b, ok, kp, dg);
                    let ve = b.bind_i32(ev(v) * ev(eq_ok));
                    sv = b.add_i32(sv, ve);
                }
                let (_, s_tot) = blk_scan(b, bk, ls.wt, sv, 0, 9);
                b.barrier();   // (every wave has read the wave totals of this scan before the next one overwrites them)
                let sf = b.un(UnOp::CvtF32I32, s_tot);
                let nf = b.un(UnOp::CvtF32I32, tie_u);
                let rn = b.rcp_f32(nf);
                let qf = b.mul_f32(sf, rn);
                let half = b.c_f32(0.5);
                let qh = b.add_f32(qf, half);
                let mean = b.un(UnOp::CvtI32F32, qh);
                let mut dv = zero;
                for &(ok, _, kp, dg) in &ents {
                    let (_, eq_ok, v) = flags(b, ok, kp, dg);
                    let ne = b.cmp(CmpPred::Ne, CmpTy::I32, v, mean);
                    let ne_i = sel_i32(b, ne, one, zero);
                    let d1 = b.bind_i32(ev(ne_i) & ev(eq_ok));
                    dv = b.add_i32(dv, d1);
                }
                let (_, d_tot) = blk_scan(b, bk, ls.wt, dv, 1, 10);
                // the count of unequal keys, published through LDS so that every wave branches on the same (provably uniform) value
                let au = b.c_i32(SAMP_FL + 8);
                let au = sel_i32(b, is0, au, fl_sink);
                ls.fl.at(&SlotIdx::new(0, 0)).write(b, |b| b.store_lds(au, d_tot, MemTy::B32, false));
                b.wait_lds(0);
                b.barrier();
                let a_u = b.c_i32(SAMP_FL + 8);
                let d_pub = ls.fl.at(&SlotIdx::new(0, 0)).read(b, |b| b.load_lds(a_u, MemTy::B32));
                b.wait_lds(0);
                let d_u = b.read_first_lane(d_pub);
                b.barrier();
                // (no `if uni` here: the stores and the done flag below are predicated by `uni`, so the control flow keeps one path fewer for the tile-protocol simulation)
                let uni = b.cmp(CmpPred::Eq, CmpTy::I32, d_u, 0);
                let uni_i = sel_i32(b, uni, one, zero);
                {
                    let (mut cg, mut ce) = (zero, zero);
                    for &(ok, _, kp, dg) in &ents {
                        let (gt_ok, eq_ok, _) = flags(b, ok, kp, dg);
                        cg = b.add_i32(cg, gt_ok);
                        ce = b.add_i32(ce, eq_ok);
                    }
                    let packed = b.bind_i32((ev(cg) << 16) + ev(ce));
                    let (excl3, _) = blk_scan(b, bk, ls.wt, packed, 3, 11);
                    let mut pg = b.bind_i32(ev(excl3).lshr(16));
                    let mut pe = b.bind_i32(ev(excl3) & 0xffff);
                    let rem_t = b.bind_i32(k as i32 - ev(bef0));
                    for &(ok, c2, kp, dg) in &ents {
                        let (gt_ok, eq_ok, _) = flags(b, ok, kp, dg);
                        let gt_u = b.bind_i32(ev(gt_ok) & ev(uni_i));
                        let gt_c = b.cmp(CmpPred::Ne, CmpTy::I32, gt_u, 0);
                        let eq_c = b.cmp(CmpPred::Ne, CmpTy::I32, eq_ok, 0);
                        let take = b.cmp(CmpPred::Lt, CmpTy::I32, pe, rem_t);
                        let eq_i2 = sel_i32(b, eq_c, one, zero);
                        let tk_i = sel_i32(b, take, one, zero);
                        let wr_i = b.bind_i32(ev(eq_i2) & ev(tk_i) & ev(uni_i));
                        let wr = b.cmp(CmpPred::Ne, CmpTy::I32, wr_i, 0);
                        let col = b.bind_i32(ev(cx.start) + ev(c2));
                        let cf = b.bitcast_f32(col);
                        let og = b.bind_i32(ev(cx.orow) + (ev(pg) << 2));
                        let og = sel_i32(b, gt_c, og, oob);
                        b.buffer_store_f32(cx.r_o, og, 0i32, 0, cf);
                        let pos = b.bind_i32(ev(bef0) + ev(pe));
                        let oe = b.bind_i32(ev(cx.orow) + (ev(pos) << 2));
                        let oe = sel_i32(b, wr, oe, oob);
                        b.buffer_store_f32(cx.r_o, oe, 0i32, 0, cf);
                        pg = b.add_i32(pg, gt_ok);
                        pe = b.add_i32(pe, eq_ok);
                    }
                    let a1 = b.c_i32(SAMP_FL);
                    let a1 = sel_i32(b, is0, a1, fl_sink);
                    // (the done flag is cleared only when `uni`: the write is the old value 1 otherwise)
                    let fl_val = b.bind_i32(1 - ev(uni_i));
                    ls.fl.at(&SlotIdx::new(0, 0)).write(b, |b| b.store_lds(a1, fl_val, MemTy::B32, false));
                }
            });
        }
}

/// The block maximum (signed: the gfx1250 spelling table has `v_max_i32` / `v_max3_i32`, no unsigned 3-operand form) of one value per thread: the wave32 DPP all-reduce, the wave results through the LDS row `row` of `WT` behind ONE barrier, and every wave reduces them in its lanes (uniform result).
fn blk_max_i32(b: &mut FnBuilder, bk: &BlkCtx, wt: &Shared, x: ValueId, row: i32, ver: i32) -> ValueId {
    let w = wave_allreduce_w(b, 32, DppAluOp::MaxI32, x);
    let a_wt = b.bind_i32((ev(bk.wave_u) << 2) + REG_WT + 128 * row);
    wt.at(&SlotIdx::new(0, ver)).write(b, |b| b.store_lds(a_wt, w, MemTy::B32, false));
    b.wait_lds(0);
    b.barrier();
    let nwv = (bk.threads / 32) as i32;
    let lw = b.let_(Op::MinI32(Opnd::Val(bk.lane), Opnd::I32(nwv - 1)));
    let a_tot = b.bind_i32((ev(lw) << 2) + REG_WT + 128 * row);
    let tot = wt.at(&SlotIdx::new(0, ver)).read(b, |b| b.load_lds(a_tot, MemTy::B32));
    b.wait_lds(0);
    b.barrier();   // (every wave has read the wave results before the next block collective overwrites them)
    wave_allreduce_w(b, 32, DppAluOp::MaxI32, tot)
}

/// The tiles of the pivot refinement ([`refine_pivot_masks`]): the wave-total / result words and the two histograms it reuses (the sample histogram `hs` and the list tile `lk`, both free at that point).
pub struct RefineTiles<'a> {
    pub wt: &'a Shared,
    pub res: &'a Shared,
    pub hs: &'a Shared,
    pub lk: &'a Shared,
}

/// The exact-pivot filter of tied / dense rows (`pivot_u32`): `samples` = the sampled keys (with their validity flag: `None` = valid), `pb` / `bef1` the first-pass bin of the `tgt`-th largest sample and the samples above it. Two more
/// radix passes over the samples (digits of bits 10 .. 20 and 0 .. 9, a histogram + one `blk_find` each) give the EXACT key of the `tgt`-th largest sample, `pivot_u32`; then, per key of the thread, the wave mask of the survivors
/// `key > pivot_u32` or (the first `MS_EQ_CAP` keys of the thread) `key == pivot_u32` (the keys equal to the pivot are interchangeable: any `K - above` of them complete the row, and the caller's check `n_c >= K` sends a row with
/// too few stored to the exact select). Block-uniform control flow, 3 barriers + 2 block scans; the masks are in the order of `keys`.
fn refine_pivot_masks(b: &mut FnBuilder, bk: &BlkCtx, rt: &RefineTiles<'_>, pb: ValueId, bef1: ValueId, tgt: ValueId, samples: &[(ValueId, Option<ValueId>)], keys: &[ValueId], cbase: ValueId, len: ValueId) -> (Vec<Opnd>, ValueId, ValueId) {
    let (tid, threads) = (bk.tid, bk.threads);
    let one = b.c_i32(1);
    let zero = b.c_i32(0);
    let sink_w = b.bind_i32(2048 + (ev(tid) & 31));
    let z4 = b.frag_cat(&[Opnd::I32(0); 4]);
    let zchunks = REG_HIST_WORDS / 4;
    let nz = (zchunks as u32).div_ceil(threads) as i32;
    for (tile, base) in [(rt.lk, SAMP_LK), (rt.hs, SAMP_HS)] {
        for j in 0..nz {
            let w0 = b.bind_i32(ev(tid) + j * threads as i32);
            let w = b.let_(Op::MinI32(Opnd::Val(w0), Opnd::I32(zchunks - 1)));
            let a = b.bind_i32((ev(w) << 4) + base);
            tile.at(&SlotIdx::new(0, 1)).write(b, |b| b.store_lds(a, z4, MemTy::B128, false));
        }
    }
    b.wait_lds(0);
    b.barrier();
    // pass 2: the samples of bin `pb` by bits 10 .. 20 (and the maximum sample key, for the digit width of the survivor select)
    let digit = |b: &mut FnBuilder, key: ValueId, okv: Option<ValueId>, pre: ValueId, sh: i32, dsh: i32, mask: i32, base: i32, tile: &Shared| {
        let hi = b.bind_i32(ev(key).lshr(sh));
        let same = b.cmp(CmpPred::Eq, CmpTy::I32, hi, pre);
        let d = if dsh == 0 { b.bind_i32(ev(key) & mask) } else { b.bind_i32(ev(key).lshr(dsh) & mask) };
        let bin = sel_i32(b, same, d, sink_w);
        let bin = match okv {
            Some(ok) => sel_i32(b, ok, bin, sink_w),
            None => bin,
        };
        let addr = b.bind_i32((ev(bin) << 2) + base);
        tile.at(&SlotIdx::new(0, 1)).write(b, |b| b.atomic_lds(AtomicOp::AddU32, addr, 1i32, false));
    };
    // (the maximum sample key as a signed value: the sign bit flipped)
    let mut smax = b.c_i32(i32::MIN);
    for &(key, okv) in samples {
        digit(b, key, okv, pb, 21, 10, 2047, SAMP_LK, rt.lk);
        let km = match okv {
            Some(ok) => sel_i32(b, ok, key, zero),
            None => key,
        };
        let kf = b.let_(Op::XorI32(Opnd::Val(km), Opnd::I32(i32::MIN)));
        smax = b.bin(BinOp::MaxI32, smax, kf);
    }
    b.wait_lds(0);
    b.barrier();
    let t2 = b.bind_i32(ev(tgt) - ev(bef1));
    let (bin2, bef2, _) = blk_find(b, bk, rt.wt, rt.res, rt.lk, SAMP_LK, 2048, t2, 5, 12);
    // pass 3: the samples of bin (`pb`, `bin2`) by bits 0 .. 9
    let pre22 = b.bind_i32((ev(pb) << 11) | ev(bin2));
    for &(key, okv) in samples {
        digit(b, key, okv, pre22, 10, 0, 1023, SAMP_HS, rt.hs);
    }
    b.wait_lds(0);
    b.barrier();
    let t3 = b.bind_i32(ev(t2) - ev(bef2));
    let (bin3, _, _) = blk_find(b, bk, rt.wt, rt.res, rt.hs, SAMP_HS, 2048, t3, 7, 13);
    let thr = b.bind_i32((ev(pre22) << 10) | ev(bin3));
    // the digit width of the survivor select: the survivors lie in `[pivot, max sample key]` (plus a few outliers: the clamp digit), so `shift = clamp(floor(log2(span)) - 10, 0, 15)` makes about 1024 .. 2048 digits cover them
    // (a dense row's top K keys are then ~1 per digit; a tied row has span 0: shift 0)
    let mxf = blk_max_i32(b, bk, rt.wt, smax, 2, 14);
    let mx = b.let_(Op::XorI32(Opnd::Val(mxf), Opnd::I32(i32::MIN)));
    let span = b.bin(BinOp::SubU32, mx, thr);
    let sf = b.un(UnOp::CvtF32U32, span);
    let sb = b.bitcast_i32(sf);
    let fl = b.bind_i32(ev(sb).lshr(23) - 127);
    let sh0 = b.bind_i32(ev(fl) - 10);
    let sh1 = b.bin(BinOp::MaxI32, sh0, 0i32);
    let shift = b.let_(Op::MinI32(Opnd::Val(sh1), Opnd::I32(15)));
    // the filter: `key > pivot_u32`, or one of the first `MS_EQ_CAP` keys of the thread equal to it
    let nv0 = b.bind_i32(ev(len) - ev(cbase));
    let nv = b.bin(BinOp::MaxI32, nv0, 0i32);
    let mut eqc = zero;
    let mut masks: Vec<Opnd> = Vec::new();
    for (i, &key) in keys.iter().enumerate() {
        let ok = b.cmp(CmpPred::Gt, CmpTy::I32, nv, i as i32);
        let kk = sel_i32(b, ok, key, zero);
        let gt = b.cmp(CmpPred::Gt, CmpTy::U32, kk, thr);
        let eqk = b.cmp(CmpPred::Eq, CmpTy::I32, key, thr);
        let ok_i = sel_i32(b, ok, one, zero);
        let eq_i = sel_i32(b, eqk, one, zero);
        let eq_ok = b.bind_i32(ev(eq_i) & ev(ok_i));
        let room = b.cmp(CmpPred::Lt, CmpTy::I32, eqc, MS_EQ_CAP);
        let room_i = sel_i32(b, room, one, zero);
        let take = b.bind_i32(ev(eq_ok) & ev(room_i));
        eqc = b.add_i32(eqc, eq_ok);
        let gt_i = sel_i32(b, gt, one, zero);
        let hit = b.bind_i32(ev(gt_i) | ev(take));
        let mk = b.let_(Op::Ballot { cond: Opnd::Val(hit), hi: false });
        masks.push(Opnd::Val(mk));
    }
    (masks, thr, shift)
}

/// `topk.samp` (S): the exact top-K of a row of `len > K` columns (`len <= threads * e`) held in registers, by a sampled pivot (docs/g1250-indexer.md 2.2.6):
///
/// 1. the row is read once; the threads whose column index is a multiple of `stride` (every `stride`-th column of the row) build an 11-bit histogram of THEIR keys (`len / stride` samples), one block scan finds the bin `pb` that holds the
///    `samp_target(K, stride)`-th largest sample (the pivot: every key with a top-11-bit bin >= `pb` survives, about `1.45 K` of the row plus the pivot bin);
/// 2. every thread appends its survivors to an LDS list in register order (one block scan of the per-thread counts hands out the slots, no atomics); the list holds `n_c` entries, `K <= n_c <= SAMP_CAP` is checked;
/// 3. the survivors are selected exactly: an 11-bit histogram of `min((key - (pb << 21)) >> 15, 2047)` (the offset digit resolves the keys near the pivot to 2^-8 of an octave: the threshold bin holds a handful of keys), one block scan,
///    then the no-atomics fill (the keys above the bin take their output slots from one block scan, the keys in it go to the tie buffer) and the rank finish of `topk_reg_stage`;
///
/// any failed check (too few / too many survivors, a threshold bin with more than 128 keys or the clamp bin 2047: clustered / equal / dense rows) leaves the done flag set and `topk_reg_stage` selects the row the exact way.
pub fn topk_samp_stage(b: &mut FnBuilder, cx: &TopkRow, t: &SampTiles<'_>, e: u32, threads: u32, stride: i32) -> StageInst<'static> {
    let mut u = Units::new();
    let cx = *cx;
    u.capture(b, "topk.samp", |b| {
        let kc = b.c_i32(cx.k as i32);
        let oob = b.c_i32(0x7fff_ff00);
        let long_row = b.cmp(CmpPred::Gt, CmpTy::I32, cx.len, kc);
        let (k, tid) = (cx.k, cx.tid);
        b.if_(long_row, |b| {
            tm_stamp(b, &cx, t.tm, 8);
            let wave_u = b.read_first_lane(cx.wave);
            let lane = b.bind_i32(ev(tid) & 31);
            let bk = BlkCtx { tid, lane, wave_u, threads };
            let one = b.c_i32(1);
            let zero = b.c_i32(0);
            // thread `t` holds the `e` consecutive columns `t e ..` (`e` a multiple of `stride`, so the sample of every `stride`-th column is the same registers in every thread: no divergence, exactly `ceil(len / stride)`
            // samples), read as `e / 4` 16-byte loads
            let cbase = b.bind_i32(ev(tid) * (e as i32));
            let mut raw = Vec::new();
            for q in 0..(e / 4) as i32 {
                let off = b.bind_i32(ev(cx.rowb) + ((ev(cbase) + 4 * q) << 2));
                let f = b.buffer_load_c(cx.r_l, Some(Opnd::Val(off)), 0i32, 0, MemTy::B128, CachePolicy::default());
                for d in 0..4u8 {
                    raw.push(b.frag4_lane(f, d));
                }
            }
            // zero: the two histograms (520 chunks of 16 bytes each), the RES rows 4 .. 7, the tie composites and the rank words; the done flag := 1 (not done)
            let z4 = b.frag_cat(&[Opnd::I32(0); 4]);
            let zchunks = REG_HIST_WORDS / 4;
            let nz = (zchunks as u32).div_ceil(threads) as i32;
            for (tile, base) in [(t.hs, SAMP_HS), (t.lh, SAMP_LH)] {
                for j in 0..nz {
                    let w0 = b.bind_i32(ev(tid) + j * threads as i32);
                    let w = b.let_(Op::MinI32(Opnd::Val(w0), Opnd::I32(zchunks - 1)));
                    let a = b.bind_i32((ev(w) << 4) + base);
                    tile.at(&SlotIdx::new(0, 1)).write(b, |b| b.store_lds(a, z4, MemTy::B128, false));
                }
            }
            let sink_e = b.bind_i32((ev(tid) << 2) + REG_SINK);
            let ar = b.bind_i32(((ev(tid) & 15) << 2) + REG_RES + 64);
            t.res.at(&SlotIdx::new(0, 0)).write(b, |b| b.store_lds(ar, zero, MemTy::B32, false));
            let w32 = b.bind_i32(ev(tid) & 31);
            let ak = b.bind_i32((ev(w32) << 4) + REG_TIE);
            t.cs.at(&SlotIdx::new(0, 0)).write(b, |b| b.store_lds(ak, z4, MemTy::B128, false));
            let ar2 = b.bind_i32((ev(w32) << 4) + REG_TIE + 8 * REG_TIE_CAP);
            t.reg.rk.at(&SlotIdx::new(0, 0)).write(b, |b| b.store_lds(ar2, z4, MemTy::B128, false));
            let is0 = b.cmp(CmpPred::Eq, CmpTy::I32, tid, 0);
            let fl_sink = b.bind_i32((ev(tid) << 2) + SAMP_FLS);
            let afl = b.c_i32(SAMP_FL);
            let afl = sel_i32(b, is0, afl, fl_sink);
            t.fl.at(&SlotIdx::new(0, 0)).write(b, |b| b.store_lds(afl, one, MemTy::B32, false));
            b.wait_lds(0);
            b.barrier();
            tm_stamp(b, &cx, t.tm, 9);
            let keys: Vec<ValueId> = raw.iter().map(|&x| key_of(b, x)).collect();
            let col_of = |b: &mut FnBuilder, i: i32| b.bind_i32(ev(cbase) + i);
            // 1. the sample histogram: the threads whose column index is a multiple of `stride` (idx = tid + i T, T a multiple of `stride`)
            let sink_w = b.bind_i32(2048 + (ev(tid) & 31));
            for (i, &key) in keys.iter().enumerate() {
                if i as i32 % stride != 0 {
                    continue;
                }
                let idx = col_of(b, i as i32);
                let ok = b.cmp(CmpPred::Lt, CmpTy::I32, idx, cx.len);
                let bin = b.bind_i32(ev(key).lshr(21) & 2047);
                let bin = sel_i32(b, ok, bin, sink_w);
                let addr = b.bind_i32((ev(bin) << 2) + SAMP_HS);
                t.hs.at(&SlotIdx::new(0, 1)).write(b, |b| b.atomic_lds(AtomicOp::AddU32, addr, 1i32, false));
            }
            b.wait_lds(0);
            b.barrier();
            let m = b.c_i32(samp_target(k, stride));
            let (pb, bef1, c1) = blk_find(b, &bk, t.wt, t.res, t.hs, SAMP_HS, 2048, m, 4, 5);
            tm_stamp(b, &cx, t.tm, 10);
            // 2. the survivors (top-11-bit bin >= pb) into the list: one block scan of the per-thread counts. A slot past the list (`pos >= SAMP_CAP`: only a row with more survivors than the list holds, which
            // the count check sends to the exact select) is clamped onto the last slot.
            // the survivor list of the wave masks `masks` (the slots of one block scan, no atomics) and the survivor count, published through LDS so that every wave branches on the same (provably uniform) value
            let emit_list = |b: &mut FnBuilder, masks: &[Opnd]| {
                tm_stamp(b, &cx, t.tm, 14);
                let (pre, total) = ballot_slots(b, &bk, t.wt, masks, 5, 6);
                tm_stamp(b, &cx, t.tm, 15);
                let mut run = pre;
                // (eight keys at a time, phase by phase: the dependent chains of different keys interleave in the instruction stream)
                let sk = b.bind_i32((ev(tid) << 2) + SAMP_LK + 4 * SAMP_CAP);
                for c0 in (0..keys.len()).step_by(8) {
                    let c1 = (c0 + 8).min(keys.len());
                    let mut st: Vec<(ValueId, ValueId)> = Vec::new();
                    for i in c0..c1 {
                        let hit_b = b.tri(TriOp::BfeU32, masks[i], bk.lane, 1i32);
                        let (slot, run2) = ballot_next(b, masks[i], run);
                        run = run2;
                        st.push((hit_b, slot));
                    }
                    let pcs: Vec<ValueId> = st.iter().map(|&(_, slot)| b.bin(BinOp::MinU32, slot, SAMP_CAP - 1)).collect();
                    let aks: Vec<ValueId> = pcs.iter().map(|&pc| b.bind_i32((ev(pc) << 2) + SAMP_LK)).collect();
                    let hcs: Vec<ValueId> = st.iter().map(|&(hb, _)| b.cmp(CmpPred::Ne, CmpTy::I32, hb, 0)).collect();
                    let aks: Vec<ValueId> = (0..aks.len()).map(|j| sel_i32(b, hcs[j], aks[j], sk)).collect();
                    let acs: Vec<ValueId> = aks.iter().map(|&ak| b.bind_i32(ev(ak) + (SAMP_LC - SAMP_LK))).collect();
                    for (j, i) in (c0..c1).enumerate() {
                        let idx = col_of(b, i as i32);
                        t.lk.at(&SlotIdx::new(0, 0)).write(b, |b| b.store_lds(aks[j], keys[i], MemTy::B32, false));
                        t.lc.at(&SlotIdx::new(0, 0)).write(b, |b| b.store_lds(acs[j], idx, MemTy::B32, false));
                    }
                }
                let anc = b.c_i32(SAMP_FL + 4);
                let anc = sel_i32(b, is0, anc, fl_sink);
                t.fl.at(&SlotIdx::new(0, 0)).write(b, |b| b.store_lds(anc, total, MemTy::B32, false));
            };
            // the offset-digit base / shift of the survivor select (`list_select`), published through LDS too: `pb << 21` / 15 for the bin-bounded pivot, the exact pivot / the sample-span shift of the refined one
            let put_base_shift = |b: &mut FnBuilder, base: ValueId, shift: ValueId| {
                let a_b = b.c_i32(SAMP_FL + 8);
                let a_b = sel_i32(b, is0, a_b, fl_sink);
                t.fl.at(&SlotIdx::new(0, 0)).write(b, |b| b.store_lds(a_b, base, MemTy::B32, false));
                let a_s = b.c_i32(SAMP_FL + 12);
                let a_s = sel_i32(b, is0, a_s, fl_sink);
                t.fl.at(&SlotIdx::new(0, 0)).write(b, |b| b.store_lds(a_s, shift, MemTy::B32, false));
            };
            // the exact pivot (`pivot_u32`, as the multi-CTA form): a pivot bin that holds more than 2 targets of samples (dense / tied / equal rows: it would hold about 8 times that many survivors, close to or past the list) is refined to the
            // exact 32-bit key of the target-th largest sample by two more radix passes over the sample; the filter is then `key > pivot_u32` plus the first `MS_EQ_CAP` keys EQUAL to it of every thread
            let tot1 = b.bind_i32(ev(bef1) + ev(c1));
            let tot1 = b.read_first_lane(tot1);
            let mt3 = b.c_i32(2 * samp_target(k, stride));
            let refine = b.cmp(CmpPred::Gt, CmpTy::I32, tot1, mt3);
            b.if_else(
                refine,
                |b| {
                    let rt = RefineTiles { wt: t.wt, res: t.res, hs: t.hs, lk: t.lk };
                    let mut samples: Vec<(ValueId, Option<ValueId>)> = Vec::new();
                    for (i, &key) in keys.iter().enumerate() {
                        if i as i32 % stride != 0 {
                            continue;
                        }
                        let idx = col_of(b, i as i32);
                        let ok = b.cmp(CmpPred::Lt, CmpTy::I32, idx, cx.len);
                        samples.push((key, Some(ok)));
                    }
                    let (rmasks, thr, shift) = refine_pivot_masks(b, &bk, &rt, pb, bef1, m, &samples, &keys, cbase, cx.len);
                    put_base_shift(b, thr, shift);
                    emit_list(b, &rmasks);
                },
                |b| {
                    let masks = survivor_masks(b, &keys, cbase, cx.len, pb, 8);
                    let masks: Vec<Opnd> = masks.iter().map(|&m| Opnd::Val(m)).collect();
                    let base0 = b.bind_i32(ev(pb) << 21);
                    let sh15 = b.c_i32(15);
                    put_base_shift(b, base0, sh15);
                    emit_list(b, &masks);
                },
            );
            b.wait_lds(0);
            b.barrier();
            tm_stamp(b, &cx, t.tm, 11);
            let a_nc = b.c_i32(SAMP_FL + 4);
            let total = t.fl.at(&SlotIdx::new(0, 0)).read(b, |b| b.load_lds(a_nc, MemTy::B32));
            let a_bs = b.c_i32(SAMP_FL + 8);
            let base_l = t.fl.at(&SlotIdx::new(0, 0)).read(b, |b| b.load_lds(a_bs, MemTy::B32));
            let a_sh = b.c_i32(SAMP_FL + 12);
            let shift_l = t.fl.at(&SlotIdx::new(0, 0)).read(b, |b| b.load_lds(a_sh, MemTy::B32));
            b.wait_lds(0);
            let total = b.read_first_lane(total);
            let base_s = b.read_first_lane(base_l);
            let shift_s = b.read_first_lane(shift_l);
            let ge_k = b.cmp(CmpPred::Ge, CmpTy::I32, total, kc);
            let le_cap = b.cmp(CmpPred::Le, CmpTy::I32, total, SAMP_CAP);
            let g1 = sel_i32(b, ge_k, one, zero);
            let g2 = sel_i32(b, le_cap, one, zero);
            let good_i = b.bind_i32(ev(g1) & ev(g2));
            let good = b.cmp(CmpPred::Ne, CmpTy::I32, good_i, 0);
            b.if_(good, |b| {
                let ec = (SAMP_CAP as u32 / threads) as i32;
                let mut raw: Vec<(ValueId, ValueId, ValueId)> = Vec::new();
                for j in 0..ec {
                    let li = b.bind_i32(ev(tid) + j * threads as i32);
                    let ok = b.cmp(CmpPred::Lt, CmpTy::I32, li, total);
                    let lic0 = b.let_(Op::MinI32(Opnd::Val(li), Opnd::I32(SAMP_CAP - 1)));
                    let lic = b.let_(Op::Bin(BinOp::MaxI32, Opnd::Val(lic0), Opnd::I32(0)));
                    let ak = b.bind_i32((ev(lic) << 2) + SAMP_LK);
                    let ac = b.bind_i32((ev(lic) << 2) + SAMP_LC);
                    let k2 = t.lk.at(&SlotIdx::new(0, 0)).read(b, |b| b.load_lds(ak, MemTy::B32));
                    let c2 = t.lc.at(&SlotIdx::new(0, 0)).read(b, |b| b.load_lds(ac, MemTy::B32));
                    raw.push((ok, c2, k2));
                }
                b.wait_lds(0);
                let ls = ListSel { lh: t.lh, wt: t.wt, res: t.res, cs: t.cs, rk: t.reg.rk, fl: t.fl };
                list_select(b, &cx, &bk, &ls, base_s, shift_s, &raw, t.tm);
            });
            b.wait_lds(0);
            b.barrier();
            tm_stamp(b, &cx, t.tm, 13);
            // the rows this stage did not finish take the exact select
            let a_fl = b.c_i32(SAMP_FL);
            let fl_v = t.fl.at(&SlotIdx::new(0, 0)).read(b, |b| b.load_lds(a_fl, MemTy::B32));
            b.wait_lds(0);
            let fl_v = b.read_first_lane(fl_v);
            let undone = b.cmp(CmpPred::Ne, CmpTy::I32, fl_v, 0);
            b.if_(undone, |b| reg_body(b, &cx, t.reg, e, threads));
        });
    });
    StageInst::new("select.radix_topk_samp", Prim::S, "topk.samp", contract(), u)
        .param("k", cx.k)
        .param("stride", stride)
        .param("passes", "sampled pivot + survivor list + offset-digit select (else the exact register-resident select)")
        .param("elements_per_thread", e)
        .param("threads", threads)
        .param("wave", 32)
}

// ------------------------------------------------------------------------------------------------------------------------------ #12: multi-CTA sampled-pivot top-K

/// Survivors one CTA of the multi-CTA sampled-pivot select can publish (its region of the row's candidate lists), the bytes of the per-row counts at the start of the row workspace, and the row workspace layout:
/// `[counts: G words (256 bytes)] [keys: G MS_CAPG words] [columns: G MS_CAPG words]`.
pub const MS_CAPG: i32 = 1024;
pub const MS_KEYS_OFF: i32 = 256;
pub fn ms_cols_off(g: u32) -> i32 {
    MS_KEYS_OFF + 4 * g as i32 * MS_CAPG
}
/// Bytes of one row's workspace of `g` CTAs.
pub fn ms_row_ws_bytes(g: u32) -> i32 {
    MS_KEYS_OFF + 8 * g as i32 * MS_CAPG
}
/// Threads of a multi-CTA sampled-pivot CTA and the columns of the row each CTA takes (`threads * e`).
pub const MS_THREADS: u32 = 512;
/// Samples every CTA reads of its row (64 chunks of 64 consecutive columns, 4 per thread).
pub const MS_SAMPLES: i32 = 4096;
/// Keys EQUAL to the exact pivot every thread of a CTA stores besides the keys above it (the refined-pivot filter of tied rows).
pub const MS_EQ_CAP: i32 = 2;

/// The per-CTA values of the multi-CTA sampled-pivot kernel (kernel glue): the CTA `gx` of the `g` CTAs of a row (`top` = the row values of the one-CTA forms: `len`, `start`, the buffer descriptors, ...).
#[derive(Clone, Copy, Debug)]
pub struct MsRow {
    pub top: TopkRow,
    pub g: u32,
    pub gx: ValueId,
    /// descriptors of the row workspaces / the control blocks, the byte offsets of this row's workspace / control block
    pub r_ws: ValueId,
    pub r_ctr: ValueId,
    pub wsrow: ValueId,
    pub ctl: ValueId,
}

/// The declared tiles of the multi-CTA sampled-pivot select (the layout of `SAMP_*`; the survivor-list tiles `LK` / `LC` are not used by the CTAs except as a third histogram of the exact fallback).
pub struct MsTiles<'a> {
    pub hs: &'a Shared,
    pub lh: &'a Shared,
    pub lk: &'a Shared,
    pub fl: &'a Shared,
    /// the pivot-bin / ticket / candidate-check flag tiles (`ms_flag(0 .. 3)`)
    pub fx: [&'a Shared; 3],
    pub res: &'a Shared,
    pub wt: &'a Shared,
    pub cs: &'a Shared,
    pub rk: &'a Shared,
}

/// The exact select of a whole row by ONE CTA reading it from global memory (the rare fallback of the multi-CTA sampled-pivot select: ties, dense / equal rows, a sample that misses): three radix passes of 11 + 11 + 10 bits (each a
/// pass over the row into an LDS histogram + a block scan), then an emit pass (every key above the threshold through one LDS counter, the first `rem` keys equal to it through a second). Block-uniform control flow.
fn ms_exact_row(b: &mut FnBuilder, cx: &TopkRow, bk: &BlkCtx, t: &MsTiles<'_>) {
    let (tid, threads, k) = (bk.tid, bk.threads, cx.k);
    let kc = b.c_i32(k as i32);
    let oob = b.c_i32(0x7fff_ff00);
    let one = b.c_i32(1);
    let zero = b.c_i32(0);
    let sink_w = b.bind_i32(2048 + (ev(tid) & 31));
    let sink_e = b.bind_i32((ev(tid) << 2) + REG_SINK);
    // zero the three histograms and the two emit counters, then one barrier
    let z4 = b.frag_cat(&[Opnd::I32(0); 4]);
    let zchunks = REG_HIST_WORDS / 4;
    let nz = (zchunks as u32).div_ceil(threads) as i32;
    for (tile, base) in [(t.hs, SAMP_HS), (t.lh, SAMP_LH), (t.lk, SAMP_LK)] {
        for j in 0..nz {
            let w0 = b.bind_i32(ev(tid) + j * threads as i32);
            let w = b.let_(Op::MinI32(Opnd::Val(w0), Opnd::I32(zchunks - 1)));
            let a = b.bind_i32((ev(w) << 4) + base);
            tile.at(&SlotIdx::new(0, 1)).write(b, |b| b.store_lds(a, z4, MemTy::B128, false));
        }
    }
    let is2 = b.cmp(CmpPred::Lt, CmpTy::I32, tid, 2);
    let ca = b.bind_i32(REG_CNT + (ev(tid) << 2));
    let ca = sel_i32(b, is2, ca, sink_e);
    t.cs.at(&SlotIdx::new(0, 0)).write(b, |b| b.store_lds(ca, zero, MemTy::B32, false));
    b.wait_lds(0);
    b.barrier();
    let tsh = threads.trailing_zeros() as i32;
    let it_n = b.bind_i32((ev(cx.len) + (threads as i32 - 1)) >> tsh);
    let hists: [(&Shared, i32); 3] = [(t.hs, SAMP_HS), (t.lh, SAMP_LH), (t.lk, SAMP_LK)];
    let (mut thr, mut rem) = (zero, kc);
    for p in 0..3usize {
        let (s, bits) = REG_DIGITS[p];
        let (tile, base) = hists[p];
        let (thr_p, _rem_p) = (thr, rem);
        b.loop_(&[(DType::I32, Opnd::I32(0))], |b, vars| {
            let it = vars[0];
            let done = b.let_(Op::CmpGeI32(Opnd::Var(it), Opnd::Val(it_n)));
            b.break_if(done);
            let base_i = b.let_(Op::MulI32(Opnd::Var(it), Opnd::I32(threads as i32)));
            let idx = b.bind_i32(ev(base_i) + ev(tid));
            let ok = b.cmp(CmpPred::Lt, CmpTy::I32, idx, cx.len);
            let off = b.bind_i32(ev(cx.rowb) + (ev(idx) << 2));
            let off = sel_i32(b, ok, off, oob);
            let x = b.buffer_load_f32(cx.r_l, off, 0i32, 0);
            let key = key_of(b, x);
            let bin = b.bind_i32(ev(key).lshr(s) & ((1 << bits) - 1));
            let bin = if p == 0 {
                sel_i32(b, ok, bin, sink_w)
            } else {
                let hi_k = b.bind_i32(ev(key).lshr(s + bits));
                let hi_t = b.bind_i32(ev(thr_p).lshr(s + bits));
                let same = b.cmp(CmpPred::Eq, CmpTy::I32, hi_k, hi_t);
                let b1 = sel_i32(b, same, bin, sink_w);
                sel_i32(b, ok, b1, sink_w)
            };
            let addr = b.bind_i32((ev(bin) << 2) + base);
            tile.at(&SlotIdx::new(0, 1)).write(b, |b| b.atomic_lds(AtomicOp::AddU32, addr, 1i32, false));
            let nx = b.let_(Op::AddI32(Opnd::Var(it), Opnd::I32(1)));
            b.set_var(it, nx);
        });
        b.wait_lds(0);
        b.barrier();
        let (bin, bef, _tie) = blk_find(b, bk, t.wt, t.res, tile, base, 2048, rem, p as i32, p as i32 + 1);
        let sh = b.bind_i32(ev(bin) << s);
        thr = b.bind_i32(ev(thr) | ev(sh));
        rem = b.bind_i32(ev(rem) - ev(bef));
    }
    // the emit pass: every key > thr takes a slot of the `>` counter (slots 0 .. K - rem), the first `rem` keys == thr a slot K - rem + their ticket
    let kmr = b.bind_i32(k as i32 - ev(rem));
    let cgt = b.c_i32(REG_CNT);
    let ceq = b.c_i32(REG_CNT + 4);
    b.loop_(&[(DType::I32, Opnd::I32(0))], |b, vars| {
        let it = vars[0];
        let done = b.let_(Op::CmpGeI32(Opnd::Var(it), Opnd::Val(it_n)));
        b.break_if(done);
        let base_i = b.let_(Op::MulI32(Opnd::Var(it), Opnd::I32(threads as i32)));
        let idx = b.bind_i32(ev(base_i) + ev(tid));
        let ok = b.cmp(CmpPred::Lt, CmpTy::I32, idx, cx.len);
        let off = b.bind_i32(ev(cx.rowb) + (ev(idx) << 2));
        let off = sel_i32(b, ok, off, oob);
        let x = b.buffer_load_f32(cx.r_l, off, 0i32, 0);
        let key = key_of(b, x);
        let gt0 = b.cmp(CmpPred::Gt, CmpTy::U32, key, thr);
        let eq0 = b.cmp(CmpPred::Eq, CmpTy::I32, key, thr);
        let gt_i = sel_i32(b, gt0, one, zero);
        let eq_i = sel_i32(b, eq0, one, zero);
        let ok_i = sel_i32(b, ok, one, zero);
        let gt_ok = b.bind_i32(ev(gt_i) & ev(ok_i));
        let eq_ok = b.bind_i32(ev(eq_i) & ev(ok_i));
        let any_i = b.bind_i32(ev(gt_ok) | ev(eq_ok));
        let any_c = b.cmp(CmpPred::Ne, CmpTy::I32, any_i, 0);
        let any_w = b.any_lane(any_c);
        b.if_(any_w, |b| {
            let gt_c = b.cmp(CmpPred::Ne, CmpTy::I32, gt_ok, 0);
            let eq_c = b.cmp(CmpPred::Ne, CmpTy::I32, eq_ok, 0);
            let ag = sel_i32(b, gt_c, cgt, sink_e);
            let ae = sel_i32(b, eq_c, ceq, sink_e);
            let sg = t.cs.at(&SlotIdx::new(0, 0)).write(b, |b| b.atomic_lds(AtomicOp::AddU32, ag, 1i32, true)).unwrap();
            let se = t.cs.at(&SlotIdx::new(0, 0)).write(b, |b| b.atomic_lds(AtomicOp::AddU32, ae, 1i32, true)).unwrap();
            let (sg, se) = (b.bitcast_i32(sg), b.bitcast_i32(se));
            let eq_take = b.cmp(CmpPred::Lt, CmpTy::I32, se, rem);
            let eq_take_i = sel_i32(b, eq_take, one, zero);
            let eq_w = b.bind_i32(ev(eq_ok) & ev(eq_take_i));
            let pos_e = b.bind_i32(ev(kmr) + ev(se));
            let pos = sel_i32(b, gt_c, sg, pos_e);
            let wr_i = b.bind_i32(ev(gt_ok) | ev(eq_w));
            let wr = b.cmp(CmpPred::Ne, CmpTy::I32, wr_i, 0);
            let o = b.bind_i32(ev(cx.orow) + (ev(pos) << 2));
            let o = sel_i32(b, wr, o, oob);
            let col = b.bind_i32(ev(cx.start) + ev(idx));
            let cf = b.bitcast_f32(col);
            b.buffer_store_f32(cx.r_o, o, 0i32, 0, cf);
        });
        let nx = b.let_(Op::AddI32(Opnd::Var(it), Opnd::I32(1)));
        b.set_var(it, nx);
    });
}

/// `topk.msamp` (S): the exact top-K of a row of `len > K` columns over `g` CTAs of 1024 threads (docs/g1250-indexer.md 2.2.7): NO rendezvous and no spin; one atomic ticket per CTA.
///
/// 1. every CTA reads the SAME sample of the row (64 chunks of 64 consecutive columns at `chunk len / 64`: `MS_SAMPLES` keys, L2-hot after the first CTA), builds the 11-bit sample histogram and finds the pivot bin `pb` that holds the
///    `1.45 K MS_SAMPLES / len + 8`-th largest sample (every CTA of the row computes the identical pivot);
/// 2. it filters ITS slice of the row (columns `gx 1024 e ..`, `e` per thread, read once as 16-byte loads) for the keys whose top-11-bit bin is >= `pb` and publishes the survivors `(key, column)` in its own region of the row's candidate
///    lists (global, device-scope stores; the slots come from one block scan, no atomics) and its survivor count; release, then ONE ticket on the row's counter (device-scope atomic);
/// 3. the LAST CTA of the row (ticket == g - 1: zero spin; it resets the counter) acquires, sums the counts and, when `K <= n_c` and no region overflowed, selects the K largest of the candidates exactly (`list_select`: the offset-digit
///    histogram, one block scan, the no-atomics fill and the rank finish); any failed check leaves the done flag set and the last CTA selects the whole row exactly (`ms_exact_row`: three global passes + an emit pass: slow, correct).
pub fn topk_msamp_stage(b: &mut FnBuilder, m: &MsRow, t: &MsTiles<'_>, e: u32) -> StageInst<'static> {
    let mut u = Units::new();
    let m = *m;
    let g = m.g as i32;
    u.capture(b, "topk.msamp", |b| {
        let cx = m.top;
        let threads = MS_THREADS;
        let kc = b.c_i32(cx.k as i32);
        let oob = b.c_i32(0x7fff_ff00);
        let long_row = b.cmp(CmpPred::Gt, CmpTy::I32, cx.len, kc);
        let (k, tid) = (cx.k, cx.tid);
        b.if_(long_row, |b| {
            let wave_u = b.read_first_lane(cx.wave);
            let lane = b.bind_i32(ev(tid) & 31);
            let bk = BlkCtx { tid, lane, wave_u, threads };
            let one = b.c_i32(1);
            let zero = b.c_i32(0);
            let sink_e = b.bind_i32((ev(tid) << 2) + REG_SINK);
            let fl_sink = b.bind_i32((ev(tid) << 2) + SAMP_FLS);
            let is0 = b.cmp(CmpPred::Eq, CmpTy::I32, tid, 0);
            // zero: the sample / list histograms, the RES rows 4 .. 7, the tie composites and the rank words; the done flag := 1
            let z4 = b.frag_cat(&[Opnd::I32(0); 4]);
            let zchunks = REG_HIST_WORDS / 4;
            let nz = (zchunks as u32).div_ceil(threads) as i32;
            for (tile, base) in [(t.hs, SAMP_HS), (t.lh, SAMP_LH)] {
                for j in 0..nz {
                    let w0 = b.bind_i32(ev(tid) + j * threads as i32);
                    let w = b.let_(Op::MinI32(Opnd::Val(w0), Opnd::I32(zchunks - 1)));
                    let a = b.bind_i32((ev(w) << 4) + base);
                    tile.at(&SlotIdx::new(0, 1)).write(b, |b| b.store_lds(a, z4, MemTy::B128, false));
                }
            }
            let ar = b.bind_i32(((ev(tid) & 15) << 2) + REG_RES + 64);
            t.res.at(&SlotIdx::new(0, 0)).write(b, |b| b.store_lds(ar, zero, MemTy::B32, false));
            let w32 = b.bind_i32(ev(tid) & 31);
            let ak = b.bind_i32((ev(w32) << 4) + REG_TIE);
            t.cs.at(&SlotIdx::new(0, 0)).write(b, |b| b.store_lds(ak, z4, MemTy::B128, false));
            let ar2 = b.bind_i32((ev(w32) << 4) + REG_TIE + 8 * REG_TIE_CAP);
            t.rk.at(&SlotIdx::new(0, 0)).write(b, |b| b.store_lds(ar2, z4, MemTy::B128, false));
            let afl = b.c_i32(SAMP_FL);
            let afl = sel_i32(b, is0, afl, fl_sink);
            t.fl.at(&SlotIdx::new(0, 0)).write(b, |b| b.store_lds(afl, one, MemTy::B32, false));
            // (the pivot-bin word starts 0: the cheap path of a row that is not `big` leaves it)
            let a_pb0 = b.c_i32(ms_flag(0));
            let s_pb0 = b.bind_i32((ev(tid) << 2) + ms_flag(0) + 16);
            let a_pb0 = sel_i32(b, is0, a_pb0, s_pb0);
            t.fx[0].at(&SlotIdx::new(0, 0)).write(b, |b| b.store_lds(a_pb0, zero, MemTy::B32, false));
            // (no `if big` around the sampling and the publication: a row of fewer than 8192 columns runs them on whatever the sample reads - every access is in range or an out-of-range buffer
            // read, every publication is clamped into the CTA's own region - and `good` below sends it to the exact whole-row select; one control-flow path fewer for the tile-protocol simulation)
            {
                // the loads: the CTA's slice (thread `t` holds the `e` consecutive columns `c0 + t e ..`) and the thread's 4 sample columns
                let c0 = b.let_(Op::MulI32(Opnd::Val(m.gx), Opnd::I32((threads * e) as i32)));
                let cbase = b.bind_i32(ev(c0) + ev(tid) * (e as i32));
                let mut raw = Vec::new();
                for q in 0..(e / 4) as i32 {
                    let off = b.bind_i32(ev(cx.rowb) + ((ev(cbase) + 4 * q) << 2));
                    let f = b.buffer_load_c(cx.r_l, Some(Opnd::Val(off)), 0i32, 0, MemTy::B128, CachePolicy::default());
                    for d in 0..4u8 {
                        raw.push(b.frag4_lane(f, d));
                    }
                }
                // (the sample: 64 chunks of 64 consecutive columns; thread `t` takes `spt = MS_SAMPLES / threads` consecutive columns of chunk `t / (64 / spt)`)
                let spt = MS_SAMPLES / threads as i32;
                let lpc = 64 / spt;
                let chunk = b.bind_i32(ev(tid).lshr(lpc.trailing_zeros() as i32));
                let cl = b.let_(Op::MulI32(Opnd::Val(chunk), Opnd::Val(cx.len)));
                let scol = b.bind_i32(ev(cl).lshr(6) + ((ev(tid) & (lpc - 1)) * spt));
                let mut sraw: Vec<ValueId> = Vec::new();
                for q in 0..spt / 4 {
                    let soff = b.bind_i32(ev(cx.rowb) + ((ev(scol) + 4 * q) << 2));
                    let sf = b.buffer_load_c(cx.r_l, Some(Opnd::Val(soff)), 0i32, 0, MemTy::B128, CachePolicy::default());
                    for d in 0..4u8 {
                        sraw.push(b.frag4_lane(sf, d));
                    }
                }
                b.wait_lds(0);
                b.barrier();
                let sink_w = b.bind_i32(2048 + (ev(tid) & 31));
                let skeys: Vec<ValueId> = sraw.iter().map(|&x| key_of(b, x)).collect();
                for &key in &skeys {
                    let bin = b.bind_i32(ev(key).lshr(21) & 2047);
                    let addr = b.bind_i32((ev(bin) << 2) + SAMP_HS);
                    t.hs.at(&SlotIdx::new(0, 1)).write(b, |b| b.atomic_lds(AtomicOp::AddU32, addr, 1i32, false));
                }
                let _ = sink_w;
                b.wait_lds(0);
                b.barrier();
                // the target rank: 1.45 K MS_SAMPLES / len + 8 (float arithmetic on the uniform row length)
                let lenf = b.un(UnOp::CvtF32I32, cx.len);
                let rcp = b.rcp_f32(lenf);
                let sc = b.c_f32((k as f64 * 1.45 * MS_SAMPLES as f64) as f32);
                let mf = b.mul_f32(rcp, sc);
                let mi = b.un(UnOp::CvtI32F32, mf);
                let mt = b.bind_i32(ev(mi) + 8);
                let (pb, bef1, c1) = blk_find(b, &bk, t.wt, t.res, t.hs, SAMP_HS, 2048, mt, 4, 5);
                let a_pbs = b.c_i32(ms_flag(0));
                let s_pbs = b.bind_i32((ev(tid) << 2) + ms_flag(0) + 16);
                let a_pbs = sel_i32(b, is0, a_pbs, s_pbs);
                let base0 = b.bind_i32(ev(pb) << 21);
                t.fx[0].at(&SlotIdx::new(0, 0)).write(b, |b| b.store_lds(a_pbs, base0, MemTy::B32, false));
                let a_sh = b.c_i32(ms_flag(0) + 4);
                let a_sh = sel_i32(b, is0, a_sh, s_pbs);
                let sh15 = b.c_i32(15);
                t.fx[0].at(&SlotIdx::new(0, 0)).write(b, |b| b.store_lds(a_sh, sh15, MemTy::B32, false));
                // the slice's survivors: one block scan of the per-thread counts hands out the slots of this CTA's region (a slot past the region, `pos >= MS_CAPG`: only a CTA whose count the last CTA
                // rejects as overflowed, is clamped onto the last slot: no store leaves the CTA's own region)
                let keys: Vec<ValueId> = raw.iter().map(|&x| key_of(b, x)).collect();
                // the exact pivot (`pivot_u32`): a pivot bin that holds more than 3 targets of samples (tied / dense rows: the bin would hold more survivors than a CTA's region) is refined to the exact 32-bit key of the
                // target-th largest sample by two more radix passes over the sample (digits of 11 and 10 bits). The filter is then `key > pivot_u32` plus the first `MS_EQ_CAP` keys EQUAL to it of every thread
                // (a quantised / equal row: the keys equal to the pivot are interchangeable, any `K - above` of them complete the row; the last CTA checks `n_c >= K`, so a row with too few stored falls back)
                let tot1 = b.bind_i32(ev(bef1) + ev(c1));
                let tot1 = b.read_first_lane(tot1);
                let mt3 = b.bind_i32(ev(mt) * 3);
                let mt3 = b.read_first_lane(mt3);
                let refine = b.cmp(CmpPred::Gt, CmpTy::I32, tot1, mt3);
                // the filter + publication of a CTA's survivors with the masks `masks` (one block scan, the slots of the CTA's region, the count)
                let publish = |b: &mut FnBuilder, masks: &[Opnd]| {
                    let (pre, total) = ballot_slots(b, &bk, t.wt, masks, 5, 6);
                    let mut run = pre;
                    let reg_k = b.bind_i32(ev(m.wsrow) + MS_KEYS_OFF + (ev(m.gx) << 12));
                    let reg_c = b.bind_i32(ev(m.wsrow) + ms_cols_off(m.g) + (ev(m.gx) << 12));
                    b.buf_produce("ws", m.gx);
                    for c0 in (0..keys.len()).step_by(4) {
                        let c1 = (c0 + 4).min(keys.len());
                        let mut st: Vec<(ValueId, ValueId)> = Vec::new();
                        for i in c0..c1 {
                            let hit_b = b.tri(TriOp::BfeU32, masks[i], bk.lane, 1i32);
                            let (slot, run2) = ballot_next(b, masks[i], run);
                            run = run2;
                            st.push((hit_b, slot));
                        }
                        let pcs: Vec<ValueId> = st.iter().map(|&(_, slot)| b.bin(BinOp::MinU32, slot, MS_CAPG - 1)).collect();
                        let hcs: Vec<ValueId> = st.iter().map(|&(hb, _)| b.cmp(CmpPred::Ne, CmpTy::I32, hb, 0)).collect();
                        let oks: Vec<ValueId> = (0..pcs.len()).map(|j| b.bind_i32(ev(reg_k) + (ev(pcs[j]) << 2))).collect();
                        let ocs: Vec<ValueId> = (0..pcs.len()).map(|j| b.bind_i32(ev(reg_c) + (ev(pcs[j]) << 2))).collect();
                        let oks: Vec<ValueId> = (0..pcs.len()).map(|j| sel_i32(b, hcs[j], oks[j], oob)).collect();
                        let ocs: Vec<ValueId> = (0..pcs.len()).map(|j| sel_i32(b, hcs[j], ocs[j], oob)).collect();
                        for (j, i) in (c0..c1).enumerate() {
                            let idx = b.bind_i32(ev(cbase) + i as i32);
                            b.buffer_store_c(m.r_ws, Some(Opnd::Val(oks[j])), 0i32, 0, keys[i], MemTy::B32, false, SC1_POLICY);
                            b.buffer_store_c(m.r_ws, Some(Opnd::Val(ocs[j])), 0i32, 0, idx, MemTy::B32, false, SC1_POLICY);
                        }
                    }
                    // the CTA's survivor count
                    let co = b.bind_i32(ev(m.wsrow) + (ev(m.gx) << 2));
                    let co = sel_i32(b, is0, co, oob);
                    b.buffer_store_c(m.r_ws, Some(Opnd::Val(co)), 0i32, 0, total, MemTy::B32, false, SC1_POLICY);
                    b.tile_end();
                };
                b.if_else(
                    refine,
                    |b| {
                        let rt = RefineTiles { wt: t.wt, res: t.res, hs: t.hs, lk: t.lk };
                        let samples: Vec<(ValueId, Option<ValueId>)> = skeys.iter().map(|&k2| (k2, None)).collect();
                        let (masks, thr, shift) = refine_pivot_masks(b, &bk, &rt, pb, bef1, mt, &samples, &keys, cbase, cx.len);
                        // the survivor select of the last CTA digits `key - pivot` by `shift` instead of `key - (pb << 21)` by 15
                        let a_b = b.c_i32(ms_flag(0));
                        let a_b = sel_i32(b, is0, a_b, s_pbs);
                        t.fx[0].at(&SlotIdx::new(0, 0)).write(b, |b| b.store_lds(a_b, thr, MemTy::B32, false));
                        let a_s = b.c_i32(ms_flag(0) + 4);
                        let a_s = sel_i32(b, is0, a_s, s_pbs);
                        t.fx[0].at(&SlotIdx::new(0, 0)).write(b, |b| b.store_lds(a_s, shift, MemTy::B32, false));
                        publish(b, &masks);
                    },
                    |b| {
                        let masks_n = survivor_masks(b, &keys, cbase, cx.len, pb, 4);
                        let masks: Vec<Opnd> = masks_n.iter().map(|&x| Opnd::Val(x)).collect();
                        publish(b, &masks);
                    },
                );
            }
            // the ticket: release, then one device-scope atomic on the row's counter; the CTA that takes `g - 1` is the last
            b.fence_release_lite();   // (every store to the row workspace is a device-scope SC1 store: no L2 write-back needed)
            b.barrier();
            let tk_off = sel_i32(b, is0, m.ctl, oob);
            let prev = b.buffer_atomic_add_ret_dev(m.r_ctr, tk_off, 0i32, 0, one);
            let prev = b.bitcast_i32(prev);
            let a_p = b.c_i32(ms_flag(1));
            let s_p = b.bind_i32((ev(tid) << 2) + ms_flag(1) + 16);
            let a_p = sel_i32(b, is0, a_p, s_p);
            t.fx[1].at(&SlotIdx::new(0, 0)).write(b, |b| b.store_lds(a_p, prev, MemTy::B32, false));
            b.wait_lds(0);
            b.barrier();
            let a_pr = b.c_i32(ms_flag(1));
            let pv = t.fx[1].at(&SlotIdx::new(0, 0)).read(b, |b| b.load_lds(a_pr, MemTy::B32));
            b.wait_lds(0);
            let pv = b.read_first_lane(pv);
            let is_last = b.cmp(CmpPred::Eq, CmpTy::I32, pv, g - 1);
            b.if_(is_last, |b| {
                b.fence_acquire_lite();
                // the survivor counts of the row's CTAs
                b.buf_consume("ws", 1i32);
                let mut cnts = Vec::new();
                for gi in 0..g {
                    let o = b.bind_i32(ev(m.wsrow) + 4 * gi);
                    cnts.push(b.buffer_load_c(m.r_ws, Some(Opnd::Val(o)), 0i32, 0, MemTy::B32, SC1_POLICY));
                }
                b.tile_end();
                let mut n_c = zero;
                let mut ovf = zero;
                let cnts: Vec<ValueId> = cnts.iter().map(|&c| b.bitcast_i32(c)).collect();
                for &c in &cnts {
                    n_c = b.add_i32(n_c, c);
                    let over = b.bind_i32(ev(c) - MS_CAPG);
                    let over = b.bin(BinOp::MaxI32, over, 0i32);
                    ovf = b.add_i32(ovf, over);
                }
                let big_i = {
                    let bg = b.cmp(CmpPred::Ge, CmpTy::I32, cx.len, 8192);
                    sel_i32(b, bg, one, zero)
                };
                let ge_k = b.cmp(CmpPred::Ge, CmpTy::I32, n_c, kc);
                let no_ovf = b.cmp(CmpPred::Eq, CmpTy::I32, ovf, 0);
                let g1 = sel_i32(b, ge_k, one, zero);
                let g2 = sel_i32(b, no_ovf, one, zero);
                let good_i = b.bind_i32(ev(g1) & ev(g2) & ev(big_i));
                let a_g = b.c_i32(ms_flag(2));
                let s_g = b.bind_i32((ev(tid) << 2) + ms_flag(2) + 16);
                let a_g = sel_i32(b, is0, a_g, s_g);
                t.fx[2].at(&SlotIdx::new(0, 0)).write(b, |b| b.store_lds(a_g, good_i, MemTy::B32, false));
                b.wait_lds(0);
                b.barrier();
                let a_gr = b.c_i32(ms_flag(2));
                let gv = t.fx[2].at(&SlotIdx::new(0, 0)).read(b, |b| b.load_lds(a_gr, MemTy::B32));
                b.wait_lds(0);
                let gv = b.read_first_lane(gv);
                let good = b.cmp(CmpPred::Ne, CmpTy::I32, gv, 0);
                b.if_(good, |b| {
                    // the candidates: thread `t` reads slot `t` of every CTA's region (valid when `t` < that CTA's count)
                    let mut raw: Vec<(ValueId, ValueId, ValueId)> = Vec::new();
                    b.buf_consume("ws", 1i32);
                    for (gi, &c) in cnts.iter().enumerate() {
                        for j in 0..(MS_CAPG / threads as i32) {
                            let slot = b.bind_i32(ev(tid) + j * threads as i32);
                            let ok = b.cmp(CmpPred::Lt, CmpTy::I32, slot, c);
                            let ko = b.bind_i32(ev(m.wsrow) + MS_KEYS_OFF + (gi as i32) * 4 * MS_CAPG + (ev(slot) << 2));
                            let ko = sel_i32(b, ok, ko, oob);
                            let co = b.bind_i32(ev(m.wsrow) + ms_cols_off(m.g) + (gi as i32) * 4 * MS_CAPG + (ev(slot) << 2));
                            let co = sel_i32(b, ok, co, oob);
                            let key = b.buffer_load_c(m.r_ws, Some(Opnd::Val(ko)), 0i32, 0, MemTy::B32, SC1_POLICY);
                            let col = b.buffer_load_c(m.r_ws, Some(Opnd::Val(co)), 0i32, 0, MemTy::B32, SC1_POLICY);
                            raw.push((ok, col, key));
                        }
                    }
                    b.tile_end();
                    b.wait_vm(0);
                    let raw: Vec<(ValueId, ValueId, ValueId)> = raw.iter().map(|&(ok, c, k2)| (ok, b.bitcast_i32(c), b.bitcast_i32(k2))).collect();
                    // the pivot bin of this CTA (identical in every CTA of the row), published through LDS in the sampling phase
                    let a_pb = b.c_i32(ms_flag(0));
                    let base = t.fx[0].at(&SlotIdx::new(0, 0)).read(b, |b| b.load_lds(a_pb, MemTy::B32));
                    let a_sh = b.c_i32(ms_flag(0) + 4);
                    let shift = t.fx[0].at(&SlotIdx::new(0, 0)).read(b, |b| b.load_lds(a_sh, MemTy::B32));
                    b.wait_lds(0);
                    let base = b.read_first_lane(base);
                    let shift = b.read_first_lane(shift);
                    let ls = ListSel { lh: t.lh, wt: t.wt, res: t.res, cs: t.cs, rk: t.rk, fl: t.fl };
                    list_select(b, &cx, &bk, &ls, base, shift, &raw, None);
                });
                b.wait_lds(0);
                b.barrier();
                // the rows the candidate select did not finish take the exact select of the whole row
                let a_fl = b.c_i32(SAMP_FL);
                let fl_v = t.fl.at(&SlotIdx::new(0, 0)).read(b, |b| b.load_lds(a_fl, MemTy::B32));
                b.wait_lds(0);
                let fl_v = b.read_first_lane(fl_v);
                let undone = b.cmp(CmpPred::Ne, CmpTy::I32, fl_v, 0);
                b.if_(undone, |b| ms_exact_row(b, &cx, &bk, t));
                // the counter is zero again for the next launch
                let rs = sel_i32(b, is0, m.ctl, oob);
                b.buffer_store_c(m.r_ctr, Some(Opnd::Val(rs)), 0i32, 0, zero, MemTy::B32, false, SC1_POLICY);
            });
        });
    });
    StageInst::new("select.radix_topk_msamp", Prim::S, "topk.msamp", contract(), u)
        .param("k", cx_k(&m))
        .param("ctas_per_row", m.g)
        .param("passes", "sampled pivot + per-CTA survivor lists + last-arriver offset-digit select (else the exact whole-row select)")
        .param("elements_per_thread", e)
        .param("threads", MS_THREADS)
        .param("wave", 32)
}

fn cx_k(m: &MsRow) -> i64 {
    m.top.k
}

// ------------------------------------------------------------------------------------------------------------------------------ #12: single-launch multi-CTA top-K

const SC1_POLICY: CachePolicy = CachePolicy { sc0: false, sc1: true, nt: false };

/// Threads of a multi-CTA top-K CTA: 8 wave32.
pub const MC_THREADS: u32 = 256;
/// Words of one radix histogram of the multi-CTA select: 2048 bins + 32 sink words (the masked elements of a wave spread over 32 words).
pub const MC_HIST_WORDS: i32 = 2048 + 32;
pub const MC_HSZ: i32 = 4 * MC_HIST_WORDS;
/// LDS layout (bytes): the pass-0 histogram of the CTA's slice `H0`, the two candidate-pass histograms `H1` / `H2` (the last arriver), the result words (4 scans x 16 bytes: bin, before, sink, tie), the wave totals of the
/// scans (4 x 8 words), the counters / broadcast words (16 words) and the per-thread sink words.
pub const MC_H0: i32 = 64;
pub const MC_H1: i32 = MC_H0 + MC_HSZ;
pub const MC_H2: i32 = MC_H1 + MC_HSZ;
pub const MC_RES: i32 = MC_H2 + MC_HSZ;
pub const MC_WT: i32 = MC_RES + 64;
/// Four small tiles of 16 bytes of words followed by one sink word per thread (the lanes that must not write point at their own sink word: every access of a tile is inside it): tile 0 the counters (`>` / tie slot tickets
/// of the CTA, the last arriver's `>` / `==` tickets), tile 1 the generation read, tile 2 the reserved output / tie bases, tile 3 the last-arriver ticket. A tile is `MC_TILE` bytes.
pub const MC_TILE: i32 = 16 + 4 * MC_THREADS as i32;
pub const MC_CB: i32 = MC_WT + 128;
pub const MC_LDS: u32 = (MC_CB + 4 * MC_TILE) as u32;
/// Byte offset of tile `i`'s words / of its sink words.
pub const fn mc_tile(i: i32) -> i32 {
    MC_CB + i * MC_TILE
}
pub const fn mc_sink(i: i32) -> i32 {
    MC_CB + i * MC_TILE + 16
}
/// Words (byte offsets inside their tile).
pub const MC_CS_SEL: i32 = 0;
pub const MC_CS_TIE: i32 = 4;
pub const MC_CS_GT: i32 = 8;
pub const MC_CS_EQ: i32 = 12;
/// Bytes of a row's control block in `ctr` (one 128-byte cache line per row: the polls of one row never share a line with another row's counters): word 0 the arrival counter, word 1 the last-arriver counter, words 2 / 3 the output cursors and words 4 / 5 the tie cursors of the two parities (the parity = the row's
/// generation & 1; a launch zeroes the cursors and the histogram of the parity it does NOT use).
pub const MC_CTL_BYTES: i32 = 128;
/// Bytes of the two ping-pong `ws_hist` buffers (2 x 2048 words) at the start of a row's workspace; the tie keys (`4 stride` bytes) and the tie columns (`4 stride` bytes) follow.
pub const MC_WS_HIST: i32 = 16384;

/// The declared tiles of the multi-CTA select.
pub struct McTiles<'a> {
    pub h: [&'a Shared; 3],
    pub res: &'a Shared,
    pub wt: &'a Shared,
    /// the counters, the generation word, the reserved bases, the last-arriver ticket (`mc_tile(0 .. 4)`)
    pub cs: [&'a Shared; 4],
}

/// The per-CTA values of a multi-CTA top-K kernel (kernel glue): the CTA `gx` of the `g` CTAs of the row.
#[derive(Clone, Copy, Debug)]
pub struct McRow {
    pub k: i64,
    pub g: u32,
    pub tid: ValueId,
    pub lane: ValueId,
    /// the wave id (wave-uniform)
    pub wave: ValueId,
    pub gx: ValueId,
    pub zero: ValueId,
    /// descriptors: logits, indices, the row workspaces, the control blocks
    pub r_l: ValueId,
    pub r_o: ValueId,
    pub r_ws: ValueId,
    pub r_ctr: ValueId,
    /// byte offset of the row's first valid column / of the row's output / of the row's workspace / of the row's control block
    pub rowb: ValueId,
    pub orow: ValueId,
    pub wsrow: ValueId,
    pub ctl: ValueId,
    /// first valid column and the number of valid columns (uniform); the row stride in columns
    pub start: ValueId,
    pub len: ValueId,
    pub stride: ValueId,
}

/// The 8 dwords of two `Frag4` halves (the 8 bins of a thread).
fn mc_eight(b: &mut FnBuilder, f0: ValueId, f1: ValueId) -> Vec<ValueId> {
    let mut v: Vec<ValueId> = Vec::with_capacity(8);
    for f in [f0, f1] {
        for d in 0..4u8 {
            let x = b.frag4_lane(f, d);
            v.push(b.bitcast_i32(x));
        }
    }
    v
}

/// `topk.mc_copy_all` (M): a row of `len <= K` columns is returned whole in column order, `-1` after it (CTA 0 of the row; the other CTAs of the row do nothing).
pub fn topk_mc_short_stage(b: &mut FnBuilder, cx: &McRow) -> StageInst<'static> {
    let mut u = Units::new();
    let cx = *cx;
    u.capture(b, "topk.mc_copy_all", |b| {
        let kc = b.c_i32(cx.k as i32);
        let oob = b.c_i32(0x7fff_ff00);
        let short_row = b.cmp(CmpPred::Le, CmpTy::I32, cx.len, kc);
        let is_g0 = b.cmp(CmpPred::Eq, CmpTy::I32, cx.gx, 0);
        b.if_(short_row, |b| {
            for t in 0..((cx.k + MC_THREADS as i64 - 1) / MC_THREADS as i64) {
                let p = b.bind_i32(ev(cx.tid) + (t * MC_THREADS as i64) as i32);
                let valid = b.cmp(CmpPred::Lt, CmpTy::I32, p, cx.len);
                let col = b.bind_i32(ev(cx.start) + ev(p));
                let m1 = b.c_i32(-1);
                let val = sel_i32(b, valid, col, m1);
                let inb = b.cmp(CmpPred::Lt, CmpTy::I32, p, kc);
                let off = b.bind_i32(ev(cx.orow) + (ev(p) << 2));
                let off = sel_i32(b, inb, off, oob);
                let off = sel_i32(b, is_g0, off, oob);
                let vf = b.bitcast_f32(val);
                b.buffer_store_f32(cx.r_o, off, 0i32, 0, vf);
            }
        });
    });
    StageInst::new("select.topk_mc_copy_all", Prim::M, "topk.mc_copy_all", contract(), u).param("k", cx.k)
}

/// `topk.mc` (S): the exact top-K of a row of `len > K` columns over `g` co-resident CTAs (docs/g1250-indexer.md, section 2.2.4):
///
/// 1. CTA `gx` histograms its column slice `[gx ceil(len / g), ..)` on the top 11 bits of the key into LDS (`H0`) and adds the histogram into the row's global `ws_hist` (buffer atomics; the buffer of the row's
///    generation parity, the other parity is zeroed for the next launch), release, ONE arrival barrier over the `g` CTAs of the row (`xcta_arrive_wait_at`), acquire;
/// 2. every CTA reads the 2048 global bins and scans them (the threshold bin `bin0`, `above0` keys above it, `tie0` keys in it); the output cursors of the row are reserved with ONE atomic per CTA from the local
///    histogram (`>` keys, and the `==` keys too when `tie0 == K - above0`), and the CTA re-reads its slice and writes the selected columns to their slots;
/// 3. `tie0 > K - above0`: the CTA appends its bin keys `(key, column)` to the row's tie list, release, a ticket on the last-arriver counter; ONLY the last arriver (zero spin) acquires and selects the
///    `K - above0` largest of the list with two more radix passes (11 + 10 bits) over the list and writes them. Exact K-th key, ties broken by arrival order (the exact semantics of the one-CTA forms).
pub fn topk_mc_stage(b: &mut FnBuilder, cx: &McRow, t: &McTiles<'_>) -> StageInst<'static> {
    let mut u = Units::new();
    let cx = *cx;
    u.capture(b, "topk.mc", |b| {
        let k = cx.k;
        let kc = b.c_i32(k as i32);
        let oob = b.c_i32(0x7fff_ff00);
        let g = cx.g as i32;
        let lg = cx.g.trailing_zeros() as i32;
        let long_row = b.cmp(CmpPred::Gt, CmpTy::I32, cx.len, kc);
        b.if_(long_row, |b| {
            let (tid, lane, wave, zero) = (cx.tid, cx.lane, cx.wave, cx.zero);
            let sinks: Vec<ValueId> = (0..4).map(|i| b.bind_i32((ev(tid) << 2) + mc_sink(i))).collect();
            let sink_bin = b.bind_i32(2048 + (ev(tid) & 31));
            let is_t0 = b.cmp(CmpPred::Eq, CmpTy::I32, tid, 0);
            let is_w0 = b.cmp(CmpPred::Lt, CmpTy::I32, wave, 1);
            let one = b.c_i32(1);
            let zero_c = b.c_i32(0);
            // the CTA's slice [c0, c1) of the row's columns
            let cs = b.bind_i32((ev(cx.len) + (g - 1)).lshr(lg));
            let c0 = b.let_(Op::MulI32(Opnd::Val(cx.gx), Opnd::Val(cs)));
            let c1a = b.bind_i32(ev(c0) + ev(cs));
            let c1 = b.let_(Op::MinI32(Opnd::Val(c1a), Opnd::Val(cx.len)));
            let nloc0 = b.bind_i32(ev(c1) - ev(c0));
            let nloc = b.bin(BinOp::MaxI32, nloc0, 0i32);
            let it_n = b.bind_i32((ev(nloc) + 1023) >> 10);
            // 0. zero the three histograms (16-byte stores: a tile is 520 chunks), the counter words; read the row's generation (the arrival counter, before this CTA arrives)
            let z4 = b.frag_cat(&[Opnd::I32(0); 4]);
            let zchunks = MC_HIST_WORDS / 4;
            let nz = (zchunks as u32).div_ceil(MC_THREADS) as i32;
            for p in 0..3i32 {
                for j in 0..nz {
                    let w0 = b.bind_i32(ev(tid) + j * MC_THREADS as i32);
                    let w = b.let_(Op::MinI32(Opnd::Val(w0), Opnd::I32(zchunks - 1)));
                    let a = b.bind_i32((ev(w) << 4) + MC_H0 + p * MC_HSZ);
                    t.h[p as usize].at(&SlotIdx::new(0, 1)).write(b, |b| b.store_lds(a, z4, MemTy::B128, false));
                }
            }
            let lt4 = b.cmp(CmpPred::Lt, CmpTy::I32, tid, 4);
            let ca = b.bind_i32(mc_tile(0) + (ev(tid) << 2));
            let ca = sel_i32(b, lt4, ca, sinks[0]);
            t.cs[0].at(&SlotIdx::new(0, 0)).write(b, |b| b.store_lds(ca, zero, MemTy::B32, false));
            let voff = sel_i32(b, is_t0, cx.ctl, oob);
            let cur0 = b.buffer_atomic_add_ret(cx.r_ctr, voff, 0i32, 0, zero_c);
            let cur0 = b.bitcast_i32(cur0);
            let a_gen = b.c_i32(mc_tile(1));
            let a_gen = sel_i32(b, is_t0, a_gen, sinks[1]);
            t.cs[1].at(&SlotIdx::new(0, 0)).write(b, |b| b.store_lds(a_gen, cur0, MemTy::B32, false));
            b.wait_lds(0);
            b.barrier();
            // the loads of one 1024-element step of the slice: element `j` of the thread is slice position `1024 it + 256 j + tid`
            let load_step = |b: &mut FnBuilder, it: amdgpu_dsl::VarId| -> Vec<(ValueId, ValueId, ValueId)> {
                let base = b.let_(Op::MulI32(Opnd::Var(it), Opnd::I32(1024)));
                (0..4)
                    .map(|j| {
                        let rel = b.bind_i32(ev(base) + ev(tid) + 256 * j);
                        let valid = b.cmp(CmpPred::Lt, CmpTy::I32, rel, nloc);
                        let col = b.bind_i32(ev(c0) + ev(rel));
                        let off = b.bind_i32(ev(cx.rowb) + (ev(col) << 2));
                        let off = sel_i32(b, valid, off, oob);
                        let x = b.buffer_load_f32(cx.r_l, off, 0i32, 0);
                        (rel, valid, x)
                    })
                    .collect()
            };
            // 1. pass 0 on the CTA's slice: the top 11 bits of the key
            b.loop_(&[(DType::I32, Opnd::I32(0))], |b, vars| {
                let it = vars[0];
                let done = b.let_(Op::CmpGeI32(Opnd::Var(it), Opnd::Val(it_n)));
                b.break_if(done);
                let els = load_step(b, it);
                for (_, valid, x) in els {
                    let key = key_of(b, x);
                    let bin = b.bind_i32(ev(key).lshr(21) & 2047);
                    let bin = sel_i32(b, valid, bin, sink_bin);
                    let addr = b.bind_i32((ev(bin) << 2) + MC_H0);
                    t.h[0].at(&SlotIdx::new(0, 1)).write(b, |b| b.atomic_lds(AtomicOp::AddU32, addr, 1i32, false));
                }
                let nx = b.let_(Op::AddI32(Opnd::Var(it), Opnd::I32(1)));
                b.set_var(it, nx);
            });
            b.wait_lds(0);
            b.barrier();
            let a_g = b.c_i32(mc_tile(1));
            let cur = t.cs[1].at(&SlotIdx::new(0, 0)).read(b, |b| b.load_lds(a_g, MemTy::B32));
            // the thread's 8 bins of the local histogram (bins 8 tid ..)
            let a_h = b.bind_i32((ev(tid) << 5) + MC_H0);
            let (f0, f1) = t.h[0].at(&SlotIdx::new(0, 1)).read(b, |b| {
                let f0 = b.load_lds(a_h, MemTy::B128);
                let a2 = b.bind_i32(ev(a_h) + 16);
                (f0, b.load_lds(a2, MemTy::B128))
            });
            b.wait_lds(0);
            let lv: Vec<ValueId> = mc_eight(b, f0, f1);
            let par = b.bind_i32(ev(cur).lshr(lg) & 1);
            // the row's histogram of this generation's parity: add the local one; zero the other parity (the next launch's) and its cursors
            let wsh = b.bind_i32(ev(cx.wsrow) + (ev(par) << 13));
            b.buf_produce("ws", cx.gx);
            let hoff = b.bind_i32(ev(wsh) + (ev(tid) << 5));
            for (j, &v) in lv.iter().enumerate() {
                let nz = b.cmp(CmpPred::Ne, CmpTy::I32, v, 0);
                let off = b.bind_i32(ev(hoff) + 4 * j as i32);
                let off = sel_i32(b, nz, off, oob);
                b.buffer_atomic(AtomicOp::AddU32, cx.r_ws, Some(Opnd::Val(off)), 0i32, 0, v);
            }
            let other = b.bind_i32(ev(cx.wsrow) + MC_WS_HIST / 2 - (ev(par) << 13));
            for s in 0..(8 / g).max(1) {
                let w = b.bind_i32(ev(cx.gx) * 256 + ev(tid) + s * g * 256);
                let ok = b.cmp(CmpPred::Lt, CmpTy::I32, w, 2048);
                let off = b.bind_i32(ev(other) + (ev(w) << 2));
                let off = sel_i32(b, ok, off, oob);
                b.buffer_store_c(cx.r_ws, Some(Opnd::Val(off)), 0i32, 0, zero, MemTy::B32, false, SC1_POLICY);
            }
            b.tile_end();
            let lt2 = b.cmp(CmpPred::Lt, CmpTy::I32, tid, 2);
            let is_g0 = b.cmp(CmpPred::Eq, CmpTy::I32, cx.gx, 0);
            let coff = b.bind_i32(ev(cx.ctl) + 8 + (ev(tid) << 3) + 4 - (ev(par) << 2));
            let coff = sel_i32(b, lt2, coff, oob);
            let coff = sel_i32(b, is_g0, coff, oob);
            b.buffer_store_c(cx.r_ctr, Some(Opnd::Val(coff)), 0i32, 0, zero, MemTy::B32, false, SC1_POLICY);
            // the arrival barrier over the row's CTAs
            b.fence_release();
            b.barrier();
            xcta_arrive_wait_at(b, wave, lane, cx.r_ctr, cx.ctl, cx.g);
            b.barrier();
            b.fence_acquire();
            // the radix scan of a thread's 8 bins (`vals`, bins 8 tid ..): the threshold bin of the `target`-th largest key and the counts above / in it; scan `si` of the CTA's 4 (its own WT / RES words)
            let scan = |b: &mut FnBuilder, vals: &[ValueId], target: ValueId, si: i32| -> (ValueId, ValueId, ValueId) {
                let mut s = vals[0];
                for &v in &vals[1..] {
                    s = b.add_i32(s, v);
                }
                let mut v = s;
                for c in [DppCtrl::RowShr(1), DppCtrl::RowShr(2), DppCtrl::RowShr(4), DppCtrl::RowShr(8)] {
                    v = b.dpp_alu(DppAluOp::AddU32, Dpp { ctrl: c, row_mask: 0xf, bank_mask: 0xf, bound_zero: true }, v, v, v);
                }
                let hi_row = b.cmp(CmpPred::Ge, CmpTy::I32, lane, 16);
                let tail = b.read_lane(v, 15);
                let vt = b.add_i32(v, tail);
                v = sel_i32(b, hi_row, vt, v);
                let wtot = b.read_lane(v, 31);
                let a_wt = b.bind_i32((ev(wave) << 2) + MC_WT + 32 * si);
                t.wt.at(&SlotIdx::new(0, si + 1)).write(b, |b| b.store_lds(a_wt, wtot, MemTy::B32, false));
                b.wait_lds(0);
                b.barrier();
                let mut tots = Vec::new();
                for q in 0..2i32 {
                    let a = b.c_i32(MC_WT + 32 * si + 16 * q);
                    let f = t.wt.at(&SlotIdx::new(0, si + 1)).read(b, |b| b.load_lds(a, MemTy::B128));
                    for d in 0..4u8 {
                        let x = b.frag4_lane(f, d);
                        tots.push(b.bitcast_i32(x));
                    }
                }
                b.wait_lds(0);
                let (mut pre, mut grand) = (b.c_i32(0), b.c_i32(0));
                for (j, &tj) in tots.iter().enumerate() {
                    let below = b.cmp(CmpPred::Gt, CmpTy::I32, wave, j as i32);
                    let with = b.add_i32(pre, tj);
                    pre = sel_i32(b, below, with, pre);
                    grand = b.add_i32(grand, tj);
                }
                let incl = b.add_i32(v, pre);
                // `above_t`: the keys of the bins past this thread's; `suffix`: the keys in bins >= 8 tid
                let above_t = b.bind_i32(ev(grand) - ev(incl));
                let suffix = b.bind_i32(ev(above_t) + ev(s));
                let g1 = b.cmp(CmpPred::Ge, CmpTy::I32, suffix, target);
                let g2 = b.cmp(CmpPred::Lt, CmpTy::I32, above_t, target);
                let g1i = sel_i32(b, g1, one, zero_c);
                let g2i = sel_i32(b, g2, one, zero_c);
                let own = b.bind_i32(ev(g1i) & ev(g2i));
                let (mut cum, mut fbin, mut fbef, mut found, mut ftie) = (above_t, zero_c, zero_c, zero_c, zero_c);
                for j in (0..8usize).rev() {
                    let c2 = b.add_i32(cum, vals[j]);
                    let ge = b.cmp(CmpPred::Ge, CmpTy::I32, c2, target);
                    let ge_i = sel_i32(b, ge, one, zero_c);
                    let nf = b.cmp(CmpPred::Eq, CmpTy::I32, found, 0);
                    let nf_i = sel_i32(b, nf, one, zero_c);
                    let hit_i = b.bind_i32(ev(ge_i) & ev(nf_i));
                    let hit = b.cmp(CmpPred::Ne, CmpTy::I32, hit_i, 0);
                    let binj = b.bind_i32((ev(tid) << 3) + j as i32);
                    fbin = sel_i32(b, hit, binj, fbin);
                    fbef = sel_i32(b, hit, cum, fbef);
                    ftie = sel_i32(b, hit, vals[j], ftie);
                    found = b.bind_i32(ev(found) | ev(hit_i));
                    cum = c2;
                }
                let wr = b.cmp(CmpPred::Ne, CmpTy::I32, own, 0);
                let rp = MC_RES + 16 * si;
                for (w, val) in [(0, fbin), (4, fbef), (12, ftie)] {
                    let (x, y) = (b.c_i32(rp + w), b.c_i32(rp + 8));
                    let a = sel_i32(b, wr, x, y);
                    t.res.at(&SlotIdx::new(0, si + 1)).write(b, |b| b.store_lds(a, val, MemTy::B32, false));
                }
                b.wait_lds(0);
                b.barrier();
                let (a_b, a_f, a_t) = (b.c_i32(rp), b.c_i32(rp + 4), b.c_i32(rp + 12));
                let bin = t.res.at(&SlotIdx::new(0, si + 1)).read(b, |b| b.load_lds(a_b, MemTy::B32));
                let bef = t.res.at(&SlotIdx::new(0, si + 1)).read(b, |b| b.load_lds(a_f, MemTy::B32));
                let tie = t.res.at(&SlotIdx::new(0, si + 1)).read(b, |b| b.load_lds(a_t, MemTy::B32));
                b.wait_lds(0);
                (bin, bef, tie)
            };
            // 2. the row's histogram -> (bin0, above0, tie0)
            b.buf_consume("ws", 0i32);
            let goff = b.bind_i32(ev(wsh) + (ev(tid) << 5));
            let x0 = b.buffer_load_c(cx.r_ws, Some(Opnd::Val(goff)), 0i32, 0, MemTy::B128, SC1_POLICY);
            let x1 = b.buffer_load_c(cx.r_ws, Some(Opnd::Val(goff)), 0i32, 16, MemTy::B128, SC1_POLICY);
            b.tile_end();
            let gv: Vec<ValueId> = mc_eight(b, x0, x1);
            let (bin0, above0, tie0) = scan(b, &gv, kc, 0);
            let rem = b.bind_i32(k as i32 - ev(above0));
            let direct = b.cmp(CmpPred::Eq, CmpTy::I32, tie0, rem);
            let direct_i = sel_i32(b, direct, one, zero_c);
            // 3. reserve the CTA's output (and tie) slots with one atomic each (wave 0: the local histogram's keys above bin0 and in it)
            b.if_(is_w0, |b| {
                let mut acc = zero_c;
                for q in 0..16i32 {
                    let a = b.bind_i32((ev(lane) << 8) + MC_H0 + 16 * q);
                    let f = t.h[0].at(&SlotIdx::new(0, 1)).read(b, |b| b.load_lds(a, MemTy::B128));
                    b.wait_lds(0);
                    for d in 0..4u8 {
                        let v = b.frag4_lane(f, d);
                        let v = b.bitcast_i32(v);
                        let binid = b.bind_i32((ev(lane) << 6) + 4 * q + d as i32);
                        let gt = b.cmp(CmpPred::Gt, CmpTy::I32, binid, bin0);
                        let vv = sel_i32(b, gt, v, zero_c);
                        acc = b.add_i32(acc, vv);
                    }
                }
                let gt_local = wave_allreduce_w(b, 32, DppAluOp::AddU32, acc);
                let bin0m = b.let_(Op::MinI32(Opnd::Val(bin0), Opnd::I32(2047)));
                let bin0c = b.bin(BinOp::MaxI32, bin0m, 0i32);
                let a_eq = b.bind_i32((ev(bin0c) << 2) + MC_H0);
                let eq_local = t.h[0].at(&SlotIdx::new(0, 1)).read(b, |b| b.load_lds(a_eq, MemTy::B32));
                b.wait_lds(0);
                let eq_d = b.let_(Op::MulI32(Opnd::Val(eq_local), Opnd::Val(direct_i)));
                let n_out = b.bind_i32(ev(gt_local) + ev(eq_d));
                let n_tie = b.bind_i32(ev(eq_local) - ev(eq_d));
                let lane0 = b.cmp(CmpPred::Eq, CmpTy::I32, lane, 0);
                let mut bases = Vec::new();
                for (n, w) in [(n_out, 8), (n_tie, 16)] {
                    let pos = b.cmp(CmpPred::Gt, CmpTy::I32, n, 0);
                    let off = b.bind_i32(ev(cx.ctl) + w + (ev(par) << 2));
                    let off = sel_i32(b, lane0, off, oob);
                    let off = sel_i32(b, pos, off, oob);
                    let base = b.buffer_atomic_add_ret(cx.r_ctr, off, 0i32, 0, n);
                    bases.push(b.bitcast_i32(base));
                }
                for (base, w) in bases.into_iter().zip([0, 4]) {
                    let a = b.c_i32(mc_tile(2) + w);
                    let a = sel_i32(b, lane0, a, sinks[2]);
                    t.cs[2].at(&SlotIdx::new(0, 0)).write(b, |b| b.store_lds(a, base, MemTy::B32, false));
                }
            });
            b.wait_lds(0);
            b.barrier();
            let (a_bo, a_bt) = (b.c_i32(mc_tile(2)), b.c_i32(mc_tile(2) + 4));
            let base_o = t.cs[2].at(&SlotIdx::new(0, 0)).read(b, |b| b.load_lds(a_bo, MemTy::B32));
            let base_t = t.cs[2].at(&SlotIdx::new(0, 0)).read(b, |b| b.load_lds(a_bt, MemTy::B32));
            b.wait_lds(0);
            // 4. the CTA re-reads its slice and writes its selected columns: the keys above bin0 (and in it when `tie0 == K - above0`) to their reserved output slots, else the keys in bin0 to the tie list
            let tie_k = b.bind_i32(ev(cx.wsrow) + MC_WS_HIST);
            let tie_c = b.bind_i32(ev(tie_k) + (ev(cx.stride) << 2));
            b.loop_(&[(DType::I32, Opnd::I32(0))], |b, vars| {
                let it = vars[0];
                let done = b.let_(Op::CmpGeI32(Opnd::Var(it), Opnd::Val(it_n)));
                b.break_if(done);
                let els = load_step(b, it);
                for (rel, valid, x) in els {
                    let key = key_of(b, x);
                    let hi = b.bind_i32(ev(key).lshr(21));
                    let gt0 = b.cmp(CmpPred::Gt, CmpTy::U32, hi, bin0);
                    let eq0 = b.cmp(CmpPred::Eq, CmpTy::I32, hi, bin0);
                    let gt_i = sel_i32(b, gt0, one, zero_c);
                    let eq_i = sel_i32(b, eq0, one, zero_c);
                    let ok_i = sel_i32(b, valid, one, zero_c);
                    let eq_dir = b.bind_i32(ev(eq_i) & ev(direct_i));
                    let sel_o = b.bind_i32((ev(gt_i) | ev(eq_dir)) & ev(ok_i));
                    let eq_ok = b.bind_i32(ev(eq_i) & ev(ok_i));
                    let sel_t = b.bind_i32(ev(eq_ok) - (ev(eq_ok) & ev(direct_i)));
                    let any_i = b.bind_i32(ev(sel_o) | ev(sel_t));
                    let any_c = b.cmp(CmpPred::Ne, CmpTy::I32, any_i, 0);
                    let any_w = b.any_lane(any_c);
                    b.if_(any_w, |b| {
                        let so = b.cmp(CmpPred::Ne, CmpTy::I32, sel_o, 0);
                        let st = b.cmp(CmpPred::Ne, CmpTy::I32, sel_t, 0);
                        let c_sel = b.c_i32(mc_tile(0) + MC_CS_SEL);
                        let c_tie = b.c_i32(mc_tile(0) + MC_CS_TIE);
                        let ao = sel_i32(b, so, c_sel, sinks[0]);
                        let at = sel_i32(b, st, c_tie, sinks[0]);
                        let to = t.cs[0].at(&SlotIdx::new(0, 0)).write(b, |b| b.atomic_lds(AtomicOp::AddU32, ao, 1i32, true)).unwrap();
                        let tt = t.cs[0].at(&SlotIdx::new(0, 0)).write(b, |b| b.atomic_lds(AtomicOp::AddU32, at, 1i32, true)).unwrap();
                        let (to, tt) = (b.bitcast_i32(to), b.bitcast_i32(tt));
                        let col = b.bind_i32(ev(cx.start) + ev(c0) + ev(rel));
                        // (a) the output slot
                        let slot = b.bind_i32(ev(base_o) + ev(to));
                        let o = b.bind_i32(ev(cx.orow) + (ev(slot) << 2));
                        let o = sel_i32(b, so, o, oob);
                        let cf = b.bitcast_f32(col);
                        b.buffer_store_f32(cx.r_o, o, 0i32, 0, cf);
                        // (b) the tie list: key and column (device-scope stores: the last arriver reads them)
                        let slot2 = b.bind_i32(ev(base_t) + ev(tt));
                        let ok_off = b.bind_i32(ev(tie_k) + (ev(slot2) << 2));
                        let ok_off = sel_i32(b, st, ok_off, oob);
                        let oc_off = b.bind_i32(ev(tie_c) + (ev(slot2) << 2));
                        let oc_off = sel_i32(b, st, oc_off, oob);
                        b.buf_produce("ws", cx.gx);
                        b.buffer_store_c(cx.r_ws, Some(Opnd::Val(ok_off)), 0i32, 0, key, MemTy::B32, false, SC1_POLICY);
                        b.buffer_store_c(cx.r_ws, Some(Opnd::Val(oc_off)), 0i32, 0, col, MemTy::B32, false, SC1_POLICY);
                        b.tile_end();
                    });
                }
                let nx = b.let_(Op::AddI32(Opnd::Var(it), Opnd::I32(1)));
                b.set_var(it, nx);
            });
            // 5. the keys of the threshold bin do not all fit: the LAST CTA of the row to finish selects the `rem` largest of the tie list
            let need_tie = b.cmp(CmpPred::Ne, CmpTy::I32, tie0, rem);
            b.if_(need_tie, |b| {
                b.fence_release();
                b.barrier();
                let off = b.bind_i32(ev(cx.ctl) + 4);
                let off = sel_i32(b, is_t0, off, oob);
                let prev = b.buffer_atomic_add_ret(cx.r_ctr, off, 0i32, 0, one);
                let prev = b.bitcast_i32(prev);
                let a_l = b.c_i32(mc_tile(3));
                let a_l = sel_i32(b, is_t0, a_l, sinks[3]);
                t.cs[3].at(&SlotIdx::new(0, 0)).write(b, |b| b.store_lds(a_l, prev, MemTy::B32, false));
                b.wait_lds(0);
                b.barrier();
                let a_lr = b.c_i32(mc_tile(3));
                let pv = t.cs[3].at(&SlotIdx::new(0, 0)).read(b, |b| b.load_lds(a_lr, MemTy::B32));
                b.wait_lds(0);
                let pv = b.read_first_lane(pv);
                let pm = b.bind_i32(ev(pv) & (g - 1));
                let is_last = b.cmp(CmpPred::Eq, CmpTy::I32, pm, g - 1);
                b.if_(is_last, |b| {
                    b.fence_acquire();
                    let nch = b.bind_i32((ev(tie0) + 1023) >> 10);
                    // one 1024-candidate step of the tie list: (valid, tie-list index, key, column)
                    let load_cand = |b: &mut FnBuilder, it: amdgpu_dsl::VarId, with_col: bool| -> Vec<(ValueId, ValueId, ValueId, Option<ValueId>)> {
                        let base = b.let_(Op::MulI32(Opnd::Var(it), Opnd::I32(1024)));
                        (0..4)
                            .map(|j| {
                                let ci = b.bind_i32(ev(base) + ev(tid) + 256 * j);
                                let valid = b.cmp(CmpPred::Lt, CmpTy::I32, ci, tie0);
                                let ko = b.bind_i32(ev(tie_k) + (ev(ci) << 2));
                                let ko = sel_i32(b, valid, ko, oob);
                                let co = b.bind_i32(ev(tie_c) + (ev(ci) << 2));
                                let co = sel_i32(b, valid, co, oob);
                                b.buf_consume("ws", 1i32);
                                let key = b.buffer_load_c(cx.r_ws, Some(Opnd::Val(ko)), 0i32, 0, MemTy::B32, SC1_POLICY);
                                let col = with_col.then(|| b.buffer_load_c(cx.r_ws, Some(Opnd::Val(co)), 0i32, 0, MemTy::B32, SC1_POLICY));
                                b.tile_end();
                                (valid, ci, key, col)
                            })
                            .collect()
                    };
                    // pass 1: bits 10 .. 20 over the list
                    b.loop_(&[(DType::I32, Opnd::I32(0))], |b, vars| {
                        let it = vars[0];
                        let done = b.let_(Op::CmpGeI32(Opnd::Var(it), Opnd::Val(nch)));
                        b.break_if(done);
                        for (valid, _, key, _) in load_cand(b, it, false) {
                            let d1 = b.bind_i32(ev(key).lshr(10) & 2047);
                            let d1 = sel_i32(b, valid, d1, sink_bin);
                            let addr = b.bind_i32((ev(d1) << 2) + MC_H1);
                            t.h[1].at(&SlotIdx::new(0, 1)).write(b, |b| b.atomic_lds(AtomicOp::AddU32, addr, 1i32, false));
                        }
                        let nx = b.let_(Op::AddI32(Opnd::Var(it), Opnd::I32(1)));
                        b.set_var(it, nx);
                    });
                    b.wait_lds(0);
                    b.barrier();
                    let a1 = b.bind_i32((ev(tid) << 5) + MC_H1);
                    let (h0, h1) = t.h[1].at(&SlotIdx::new(0, 1)).read(b, |b| {
                        let h0 = b.load_lds(a1, MemTy::B128);
                        let a2 = b.bind_i32(ev(a1) + 16);
                        (h0, b.load_lds(a2, MemTy::B128))
                    });
                    b.wait_lds(0);
                    let hv: Vec<ValueId> = mc_eight(b, h0, h1);
                    let (d1, bef1, _) = scan(b, &hv, rem, 1);
                    let rem1 = b.bind_i32(ev(rem) - ev(bef1));
                    // pass 2: bits 0 .. 9 over the candidates that share the threshold's bits 10 .. 20
                    let hi22 = b.bind_i32((ev(bin0) << 11) + ev(d1));
                    b.loop_(&[(DType::I32, Opnd::I32(0))], |b, vars| {
                        let it = vars[0];
                        let done = b.let_(Op::CmpGeI32(Opnd::Var(it), Opnd::Val(nch)));
                        b.break_if(done);
                        for (valid, _, key, _) in load_cand(b, it, false) {
                            let same = b.bind_i32(ev(key).lshr(10));
                            let same = b.cmp(CmpPred::Eq, CmpTy::I32, same, hi22);
                            let same_i = sel_i32(b, same, one, zero_c);
                            let ok_i = sel_i32(b, valid, one, zero_c);
                            let m_i = b.bind_i32(ev(same_i) & ev(ok_i));
                            let m = b.cmp(CmpPred::Ne, CmpTy::I32, m_i, 0);
                            let d2 = b.bind_i32(ev(key) & 1023);
                            let d2 = sel_i32(b, m, d2, sink_bin);
                            let addr = b.bind_i32((ev(d2) << 2) + MC_H2);
                            t.h[2].at(&SlotIdx::new(0, 1)).write(b, |b| b.atomic_lds(AtomicOp::AddU32, addr, 1i32, false));
                        }
                        let nx = b.let_(Op::AddI32(Opnd::Var(it), Opnd::I32(1)));
                        b.set_var(it, nx);
                    });
                    b.wait_lds(0);
                    b.barrier();
                    let a1 = b.bind_i32((ev(tid) << 5) + MC_H2);
                    let (h0, h1) = t.h[2].at(&SlotIdx::new(0, 1)).read(b, |b| {
                        let h0 = b.load_lds(a1, MemTy::B128);
                        let a2 = b.bind_i32(ev(a1) + 16);
                        (h0, b.load_lds(a2, MemTy::B128))
                    });
                    b.wait_lds(0);
                    let hv: Vec<ValueId> = mc_eight(b, h0, h1);
                    let (d2, bef2, _) = scan(b, &hv, rem1, 2);
                    let rem2 = b.bind_i32(ev(rem1) - ev(bef2));
                    // the full threshold key; emit: the keys above it take the slots above0 .. above0 + (rem - rem2), the first `rem2` keys equal to it the last `rem2` slots of the row
                    let thr = b.bind_i32((ev(hi22) << 10) + ev(d2));
                    let kmr = b.bind_i32(k as i32 - ev(rem2));
                    b.loop_(&[(DType::I32, Opnd::I32(0))], |b, vars| {
                        let it = vars[0];
                        let done = b.let_(Op::CmpGeI32(Opnd::Var(it), Opnd::Val(nch)));
                        b.break_if(done);
                        for (valid, _, key, col) in load_cand(b, it, true) {
                            let col = col.expect("columns");
                            let gt0 = b.cmp(CmpPred::Gt, CmpTy::U32, key, thr);
                            let eq0 = b.cmp(CmpPred::Eq, CmpTy::I32, key, thr);
                            let gt_i = sel_i32(b, gt0, one, zero_c);
                            let eq_i = sel_i32(b, eq0, one, zero_c);
                            let ok_i = sel_i32(b, valid, one, zero_c);
                            let gt_ok = b.bind_i32(ev(gt_i) & ev(ok_i));
                            let eq_ok = b.bind_i32(ev(eq_i) & ev(ok_i));
                            let any_i = b.bind_i32(ev(gt_ok) | ev(eq_ok));
                            let any_c = b.cmp(CmpPred::Ne, CmpTy::I32, any_i, 0);
                            let any_w = b.any_lane(any_c);
                            b.if_(any_w, |b| {
                                let gc = b.cmp(CmpPred::Ne, CmpTy::I32, gt_ok, 0);
                                let ec = b.cmp(CmpPred::Ne, CmpTy::I32, eq_ok, 0);
                                let c_gt = b.c_i32(mc_tile(0) + MC_CS_GT);
                                let c_eq = b.c_i32(mc_tile(0) + MC_CS_EQ);
                                let ag = sel_i32(b, gc, c_gt, sinks[0]);
                                let ae = sel_i32(b, ec, c_eq, sinks[0]);
                                let tg = t.cs[0].at(&SlotIdx::new(0, 0)).write(b, |b| b.atomic_lds(AtomicOp::AddU32, ag, 1i32, true)).unwrap();
                                let te = t.cs[0].at(&SlotIdx::new(0, 0)).write(b, |b| b.atomic_lds(AtomicOp::AddU32, ae, 1i32, true)).unwrap();
                                let (tg, te) = (b.bitcast_i32(tg), b.bitcast_i32(te));
                                let take = b.cmp(CmpPred::Lt, CmpTy::I32, te, rem2);
                                let take_i = sel_i32(b, take, one, zero_c);
                                let eq_w = b.bind_i32(ev(eq_ok) & ev(take_i));
                                let pos_g = b.bind_i32(ev(above0) + ev(tg));
                                let pos_e = b.bind_i32(ev(kmr) + ev(te));
                                let pos = sel_i32(b, gc, pos_g, pos_e);
                                let wr_i = b.bind_i32(ev(gt_ok) | ev(eq_w));
                                let wr = b.cmp(CmpPred::Ne, CmpTy::I32, wr_i, 0);
                                let o = b.bind_i32(ev(cx.orow) + (ev(pos) << 2));
                                let o = sel_i32(b, wr, o, oob);
                                let cf = b.bitcast_f32(col);
                                b.buffer_store_f32(cx.r_o, o, 0i32, 0, cf);
                            });
                        }
                        let nx = b.let_(Op::AddI32(Opnd::Var(it), Opnd::I32(1)));
                        b.set_var(it, nx);
                    });
                });
            });
        });
    });
    StageInst::new("select.radix_topk_mcta", Prim::S, "topk.mc", contract(), u)
        .param("k", cx.k)
        .param("ctas_per_row", cx.g)
        .param("passes", "11-bit global histogram (1 arrival rendezvous) + last-arriver 11 + 10 bit tie select")
        .param("threads", MC_THREADS)
        .param("wave", 32)
}

// ------------------------------------------------------------------------------------------------------------------------------ #13: Walsh-Hadamard rotation

fn sval(name: &str, values: Vec<ValueId>, bits: u32, table: Vec<i64>) -> StageVal {
    StageVal { name: name.into(), values, table, elem_bits: bits, storage: "vgpr".into(), layout: String::new() }
}

/// The in-lane butterflies and the two quad exchanges of one orthonormal 32-point Walsh-Hadamard transform (Sylvester order) of the 8 values of a lane: 3 butterfly stages over the lane's
/// elements (strides 1, 2, 4), then the two cross-lane stages of the quad (`quad_perm [1,0,3,2]`, `quad_perm [2,3,0,1]`: `new = sign * x + partner`, the sign `-` for the upper lane of the
/// pair), scaled by `1 / sqrt(32)`.
fn wht32(b: &mut FnBuilder, signs: &[ValueId; 2], x: &[ValueId], normalize: bool) -> Vec<ValueId> {
    assert_eq!(x.len(), 8);
    let mut v: Vec<ValueId> = x.to_vec();
    for stride in [1usize, 2, 4] {
        let mut w = v.clone();
        for i in 0..8 {
            if i & stride == 0 {
                let (p, q) = (v[i], v[i | stride]);
                w[i] = b.add_f32(p, q);
                w[i | stride] = b.sub_f32(p, q);
            }
        }
        v = w;
    }
    for (perm, &sgn) in [[1u8, 0, 3, 2], [2u8, 3, 0, 1]].into_iter().zip(signs.iter()) {
        let mut w = Vec::with_capacity(8);
        for &e in &v {
            let pw = b.dpp(Dpp::new(DppCtrl::QuadPerm(perm)), e, e);
            let partner = b.bitcast_f32(pw);
            w.push(b.let_(Op::FmaF32(Opnd::Val(e), Opnd::Val(sgn), Opnd::Val(partner))));
        }
        v = w;
    }
    if !normalize {
        return v;
    }
    let inv = b.c_f32(WHT32_NORM);
    v.iter().map(|&e| b.mul_f32(e, inv)).collect()
}

/// The orthonormal factor `1 / sqrt(32)` of the 32-point Walsh-Hadamard transform.
pub const WHT32_NORM: f32 = std::f32::consts::FRAC_1_SQRT_2 / 4.0;

/// The two cross-lane signs of [`wht32`] (`-1` for the upper lane of the exchanged pair, else `+1`, for the quad exchanges `[1,0,3,2]` and `[2,3,0,1]`): lane-only values, built ONCE per kernel and
/// shared by every row slot (a slot would otherwise recompute them: 8 instructions per wave step).
pub fn wht32_signs(b: &mut FnBuilder, lane: ValueId) -> [ValueId; 2] {
    let (m1, p1) = (b.c_f32(-1.0), b.c_f32(1.0));
    let mut out = [m1; 2];
    for (k, bit) in [1i32, 2i32].into_iter().enumerate() {
        let lbit = b.bind_i32(ev(lane) & bit);
        let upper = b.cmp(CmpPred::Ne, CmpTy::I32, lbit, 0);
        out[k] = sel_f32(b, upper, m1, p1);
    }
    out
}

/// `wht32_stage` (E): the orthonormal 32-point Walsh-Hadamard rotation of every MX block of the row held in `y` (a lane quad holds the 32 elements of a block: 8 per lane), per step, as f32.
/// The rotation spreads an outlier over its block (the quantization error of the MX block then follows the block's energy, not its peak) and is its own inverse up to the quantization. Handed over
/// with `with_handover` (sequential `emit`), else meant for [`crate::stage::compose`].
pub fn wht32_stage(b: &mut FnBuilder, cx: &RowCtx, y: &RowF32, with_handover: bool) -> (StageInst<'static>, RowF32) {
    let signs = wht32_signs(b, cx.lane.lane);
    wht32_stage_signs(b, cx, y, with_handover, &signs, true)
}

/// `wht32_stage` with the lane signs of [`wht32_signs`] built by the caller (once for all the row slots of a kernel).
pub fn wht32_stage_signs(b: &mut FnBuilder, cx: &RowCtx, y: &RowF32, with_handover: bool, signs: &[ValueId; 2], normalize: bool) -> (StageInst<'static>, RowF32) {
    let steps = cx.geom.steps();
    let mut u = Units::new();
    let mut vals: Vec<ValueId> = Vec::with_capacity(8 * steps);
    for i in 0..steps {
        let (_, r) = u.capture(b, format!("wht.{i}"), |b| wht32(b, signs, &y.vals[8 * i..8 * i + 8], normalize));
        vals.extend(r);
    }
    let sv = sval("w", vals.clone(), 32, cx.geom.table(8));
    let mut inst = StageInst::new("map.wht32", Prim::E, "wht32", contract_in(vec![y.sv.clone()], Vec::new()), u).param("block", 32).param("norm", "1/sqrt(32)");
    if with_handover {
        let sv = sv.clone();
        inst = inst.handover(move |_b| (vec![sv.clone()], Vec::new()));
    }
    (inst, RowF32 { vals, sv, cat: Vec::new() })
}

/// `rope_inverse_stage` (E): the NeoX rotation of the rotary part by the OPPOSITE angle (the inverse RoPE of an attention output ahead of its quantization): `crate::g1250_rows::rope_stage_dir` with
/// `inverse`; `pack` = heads per wave step (1: one head per row; 2: a row of two 128-wide heads). Returns the instance, the rotated row and the rotary step.
#[allow(clippy::too_many_arguments)]
pub fn rope_inverse_stage(
    b: &mut FnBuilder,
    cx: &RowCtx,
    y: &RowF32,
    cfg: crate::g1250_rows::RopeCfg,
    cs: ValueId,
    pos: ValueId,
    with_handover: bool,
    pack: u32,
) -> (StageInst<'static>, RowF32, usize) {
    crate::g1250_rows::rope_stage_dir(b, cx, y, cfg, cs, pos, with_handover, true, pack)
}

/// `widen_bf16_stage` (E): the packed-bf16 row as f32 per step (the exact widening, 8 values per lane and step): the head of the rotate + quantize chain when no norm precedes it.
pub fn widen_bf16_stage(b: &mut FnBuilder, cx: &RowCtx, x: &crate::g1250_rows::RowFrag, with_handover: bool) -> (StageInst<'static>, RowF32) {
    let steps = cx.geom.steps();
    let mut u = Units::new();
    let mut vals: Vec<ValueId> = Vec::with_capacity(8 * steps);
    for i in 0..steps {
        let (_, y) = u.capture(b, format!("widen.{i}"), |b| amdgpu_tile::prims::bf16x8_to_f32(b, x.frags[i]).to_vec());
        vals.extend(y);
    }
    let sv = sval("y", vals.clone(), 32, cx.geom.table(8));
    let mut inst = StageInst::new("map.widen_bf16", Prim::E, "widen", contract_in(vec![x.sv.clone()], Vec::new()), u);
    if with_handover {
        let sv = sv.clone();
        inst = inst.handover(move |_b| (vec![sv.clone()], Vec::new()));
    }
    (inst, RowF32 { vals, sv, cat: Vec::new() })
}

// ------------------------------------------------------------------------------------------------------------------------------ #11: paged MQA logits

/// The launch regime of a paged MQA logits kernel (docs/g1250-indexer.md).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MqaRegime {
    /// Small `T` (1 .. 4): a CTA is `(token, context chunk)`: `grid.y` chunks of `chunk_pages` pages write disjoint column tiles `[k0, k0 + 64 chunk_pages)`, so one query token fills many WGPs
    Small,
    /// Medium: one CTA per query token, streaming every K page of its context through the TDM ring
    Medium,
    /// Large / prefill: 16 consecutive query rows (sharing one page table) per CTA, every K page loaded ONCE and scored against the 16 rows
    RowGrp,
}

/// One paged MQA logits kernel: `out[t, k] = sum_h w[t, h] relu(q[t, h] . K[k] * scale)`, `K[k]` = row `k % 64` of page `table[t, k / 64]`; D = 128.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MqaCfg {
    /// MXFP4 queries / keys (E8M0 block scales: `ScaleF4F4_16x16x128`), else FP8 (`Fp8_16x16x64` x 2, a per-key f32 scale)
    pub fp4: bool,
    /// heads: 16, 32 or 64 (`H / 16` WMMA row tiles)
    pub h: u32,
    pub regime: MqaRegime,
}

/// Threads of an MQA CTA: 4 wave32, wave `w` scores the 16 keys `16 w ..` of each page.
pub const MQA_THREADS: u32 = 128;
/// Keys per page and the contract bound on the pages of one query (ctx <= 262144).
pub const MQA_PAGE: i32 = 64;
pub const MQA_MAX_PAGES: i64 = 4096;
/// Query rows per CTA of the `RowGrp` regime.
pub const MQA_ROWGRP: u32 = 16;

impl MqaCfg {
    pub fn ht(&self) -> u32 {
        self.h / 16
    }
    /// Bytes of a K row / of a Q head row: FP8 128, FP4 64.
    pub fn row_bytes(&self) -> i32 {
        if self.fp4 {
            64
        } else {
            128
        }
    }
    /// Bytes of a K page in the cache.
    pub fn page_bytes(&self) -> i32 {
        MQA_PAGE * self.row_bytes()
    }
    /// The LDS pitch of a K row: the tensor data mover pads every row by 4 dwords (16 bytes), so the 16 rows a wave reads at one k offset fall into different banks.
    pub fn pitch(&self) -> i32 {
        self.row_bytes() + 16
    }
    /// The LDS padding of the TDM tile: `(interval, amount)` in dwords = one row, 4 dwords.
    pub fn pad(&self) -> (u16, u16) {
        ((self.row_bytes() / 4) as u16, 4)
    }
    /// Query rows of a CTA.
    pub fn rows(&self) -> u32 {
        if self.regime == MqaRegime::RowGrp {
            MQA_ROWGRP
        } else {
            1
        }
    }
    /// Bytes of one LDS ring slot (one page).
    pub fn slot_bytes(&self) -> i64 {
        (MQA_PAGE * self.pitch()) as i64
    }
}

/// The scalar glue of a paged MQA kernel (computed once by the kernel before the stages).
#[derive(Clone, Debug)]
pub struct MqaGlue {
    pub cfg: MqaCfg,
    /// kernarg pointers: Q, Q scales (FP4), K cache, K scales (per-key f32 FP8 / E8M0 dwords FP4), head weights, page table, ctx lens, output
    pub pq: ValueId,
    pub pqs: Option<ValueId>,
    pub pk: ValueId,
    pub pks: ValueId,
    pub phw: ValueId,
    pub ptab: ValueId,
    pub pout: ValueId,
    /// T (rows of the launch), the CTA's first query row, `max_pages` (page table pitch), the output row pitch in BYTES, the softmax-free scale (f32)
    pub t_v: ValueId,
    pub t0: ValueId,
    pub mp: ValueId,
    pub stride4: ValueId,
    pub scale: ValueId,
    /// wave id, lane / 16 (the half), lane % 16
    pub w: ValueId,
    pub g: ValueId,
    pub m: ValueId,
    pub lane: ValueId,
    /// the CTA's first page, its page count (>= 1), the last page of the sequence group, whether the chunk holds any page (`Small`: a chunk past the end writes nothing)
    pub pg0: ValueId,
    pub nkv: ValueId,
    pub page_last: ValueId,
    pub chunk_ok: Option<ValueId>,
    /// the context length of each row of the CTA (uniform; a row past `T` has 0)
    pub ctx: Vec<ValueId>,
    /// group 1 of the K page tensor descriptor (a wave's 16 rows)
    pub g1: ValueId,
}

/// The Q data of one query row: per head tile the A fragments, the E8M0 scale dword (FP4) and the 8 head weights of the lane's accumulator rows.
#[derive(Clone, Debug)]
pub struct MqaQ {
    pub frags: Vec<ValueId>,
    pub qs: Vec<ValueId>,
    pub hw: Vec<ValueId>,
}

impl MqaQ {
    fn sv(&self) -> Vec<StageVal> {
        let mut v = vec![sval("q", self.frags.clone(), 8, Vec::new())];
        if !self.qs.is_empty() {
            v.push(sval("qscale", self.qs.clone(), 8, Vec::new()));
        }
        v.push(sval("head_w", self.hw.clone(), 32, Vec::new()));
        v
    }
}

fn f32_of(b: &mut FnBuilder, v: ValueId) -> ValueId {
    b.let_(Op::BitcastF32(Opnd::Val(v)))
}

/// One query row's Q fragments (A operands of `D = Q K^T`: lane `(m, g)` holds head row `16 ht + m`, FP8: bytes `32 g + 64 c` of the 128-byte row (c = 0, 1), FP4: the 16-byte chunks `16 g + 32 c`),
/// the Q scales and the head weights `w[t, 16 ht + 8 g + r]` (r = 0..8, the accumulator rows of the lane).
pub fn mqa_load_q(b: &mut FnBuilder, gl: &MqaGlue, trow: ValueId) -> MqaQ {
    let cfg = gl.cfg;
    let h = cfg.h as i32;
    let rb = cfg.row_bytes();
    let (mut frags, mut qs, mut hw) = (Vec::new(), Vec::new(), Vec::new());
    for ht in 0..cfg.ht() as i32 {
        let hrow = b.bind_i32((ev(trow) * h + 16 * ht) + ev(gl.m));
        if cfg.fp4 {
            let off = b.bind_i32(ev(hrow) * rb + ev(gl.g) * 16);
            let rq = b.ptr_add(gl.pq, off);
            let parts: Vec<Opnd> = (0..2u32).map(|c| Opnd::Val(b.load_global(rq, 32 * c, MemTy::B128))).collect();
            frags.push(b.frag_cat(&parts));
            let so = b.bind_i32(ev(hrow) << 2);
            let rs = b.ptr_add(gl.pqs.expect("FP4 Q scales"), so);
            qs.push(b.load_global(rs, 0, MemTy::B32));
        } else {
            let off = b.bind_i32(ev(hrow) * rb + ev(gl.g) * 32);
            let rq = b.ptr_add(gl.pq, off);
            for c in 0..2u32 {
                let parts: Vec<Opnd> = (0..2u32).map(|j| Opnd::Val(b.load_global(rq, 64 * c + 16 * j, MemTy::B128))).collect();
                frags.push(b.frag_cat(&parts));
            }
        }
        let wo = b.bind_i32(((ev(trow) * h + 16 * ht) + ev(gl.g) * 8) << 2);
        let rw = b.ptr_add(gl.phw, wo);
        for j in 0..2u32 {
            let f = b.load_global(rw, 16 * j, MemTy::B128);
            for d in 0..4u8 {
                let w = b.frag4_lane(Opnd::Val(f), d);
                hw.push(f32_of(b, w));
            }
        }
    }
    MqaQ { frags, qs, hw }
}

/// The sum over the two 16-lane rows of a wave32 (the lanes `l` and `l ^ 16` hold the partial head sums of the same key): one `v_permlane_xor_b32` (mask 16), one add.
fn add_row_pair(b: &mut FnBuilder, _lane: ValueId, v: ValueId) -> ValueId {
    let p = b.permlane_xor(v, 16, 32);
    let p = b.let_(Op::BitcastF32(Opnd::Val(p)));
    b.add_f32(v, p)
}

/// The window body of the MQA pipeline: a 64-key page of K staged by the tensor data mover (each wave its 16 rows) into one of 2 ring slots; the wave scores its 16 keys against every head:
/// `D[head, key] = Q K^T` per head tile (FP8: two `16x16x64` WMMAs, FP4: one block-scaled `16x16x128`), `relu(D scale) w[head]` accumulated over the 8 accumulator rows of the lane and the head tiles,
/// the two lane halves added by a lane swap, the finished logit of key `16 w + m` stored by the lanes of the first half (a coalesced 64-byte row per wave). Keys past the context are not stored.
struct MqaBody {
    gl: MqaGlue,
    kv: Shared,
    depth: u8,
    /// Small / Medium: the row's Q data (loaded once) and its output row descriptor; RowGrp: loaded per row inside the window
    pre: Option<(MqaQ, ValueId)>,
}

impl MqaBody {
    /// The page id of the local page `p` (clamped into the sequence's pages): a uniform global load of the table entry.
    fn page_id(&self, b: &mut FnBuilder, p: ValueId) -> ValueId {
        let gl = &self.gl;
        let pc0 = b.let_(Op::MinI32(Opnd::Val(p), Opnd::Val(gl.page_last)));
        let pc = b.bind_i32(ev(pc0).max(0));
        let tp = if gl.cfg.regime == MqaRegime::RowGrp {
            let tm1 = b.bind_i32(ev(gl.t_v) - 1);
            b.let_(Op::MinI32(Opnd::Val(gl.t0), Opnd::Val(tm1)))
        } else {
            gl.t0
        };
        let ent = b.bind_i32((ev(tp) * ev(gl.mp) + ev(pc)) << 2);
        let pe = b.ptr_add(gl.ptab, ent);
        let v = b.load_global(pe, 0, MemTy::B32);
        let pid = b.read_first_lane(v);
        b.assume_trusted(pid, Ext::c(0), Ext::sym("P") - Ext::c(1), "host contract: every page-table entry < P, the K cache's page count");
        pid
    }

    /// The page tile index and the local page of the tile `key0 / 64`.
    fn local_page(&self, b: &mut FnBuilder, key0: &I32) -> ValueId {
        let t = b.bind_i32(key0.clone() >> 6);
        b.bind_i32(ev(self.gl.pg0) + ev(t))
    }
}

impl PipeBody for MqaBody {
    fn stage(&mut self, b: &mut FnBuilder, _role: Role, key0: &I32, slot: &SlotIdx) {
        let gl = self.gl.clone();
        let rb = gl.cfg.row_bytes();
        let p = self.local_page(b, key0);
        let pid = self.page_id(b, p);
        let r = self.kv.at(slot);
        let off = b.bind_i32(ev(pid) * gl.cfg.page_bytes() + ev(gl.w) * (16 * rb));
        let kslot = b.bind_i32(r.base());
        let lds = b.bind_i32(ev(kslot) + ev(gl.w) * (16 * gl.cfg.pitch()));
        let g0 = tdm_group0(b, gl.pk, off, Opnd::Val(lds));
        let g1 = gl.g1;
        r.write(b, |b| b.tensor_load_to_lds(Opnd::Val(g0), Opnd::Val(g1), None, TdmCpol::default()));
    }

    fn stage_complete(&mut self, b: &mut FnBuilder, _role: Role, _slot: &SlotIdx) {
        // a 2-slot ring: the next page is complete at the end of the window (one tensor load per stage)
        b.wait_tensor((self.depth as i32 - 2) as u8);
    }

    fn set_ring_depth(&mut self, slots: u8) {
        self.depth = slots;
    }

    fn prologue_compute(&mut self, _b: &mut FnBuilder, _role: Role, _t0: &TileIt) {}

    fn loop_state(&mut self, _b: &mut FnBuilder) -> Vec<(DType, Opnd)> {
        Vec::new()
    }

    fn bind_state(&mut self, _vars: &[VarId]) {}

    fn window(&mut self, b: &mut FnBuilder, _role: Role, t: &TileIt) {
        let gl = self.gl.clone();
        let cfg = gl.cfg;
        let rb = cfg.row_bytes();
        let kv = self.kv.at(&t.cur);
        let sb = b.bind_i32(kv.base());
        let p = self.local_page(b, &t.key0());
        let pid = self.page_id(b, p);
        // ---- the wave's K fragments: row 16 w + m of the slot, the chunks of lane half g
        let krow = b.bind_i32((ev(gl.w) * 16 + ev(gl.m)) * cfg.pitch());
        let kf: Vec<ValueId> = kv.read(b, |b| {
            if cfg.fp4 {
                let lo = b.bind_i32(ev(sb) + ev(krow) + ev(gl.g) * 16);
                let hi = b.bind_i32(ev(lo) + 32);
                let (c0, c1) = (b.load_lds_b128(lo), b.load_lds_b128(hi));
                vec![b.frag_cat(&[Opnd::Val(c0), Opnd::Val(c1)])]
            } else {
                (0..2i32)
                    .map(|ci| {
                        let lo = b.bind_i32(ev(sb) + ev(krow) + ev(gl.g) * 32 + 64 * ci);
                        let hi = b.bind_i32(ev(lo) + 16);
                        b.load_lds_b128x2(lo, hi)
                    })
                    .collect()
            }
        });
        // ---- the key's scale: FP8 the per-key f32 (times the logit scale), FP4 the E8M0 dword
        let ko = b.bind_i32((ev(pid) * MQA_PAGE + ev(gl.w) * 16 + ev(gl.m)) << 2);
        let pks = b.ptr_add(gl.pks, ko);
        let ksc = b.load_global(pks, 0, MemTy::B32);
        let kscale = if cfg.fp4 { ksc } else { let f = f32_of(b, ksc); b.mul_f32(f, gl.scale) };
        // ---- the keys of the lane
        let key = b.bind_i32(ev(p) * MQA_PAGE + ev(gl.w) * 16 + ev(gl.m));
        let first_half = b.cmp(CmpPred::Eq, CmpTy::I32, gl.g, 0);
        let zero = b.c_f32(0.0);
        let oob = b.c_i32(0x7fff_ff00);
        let nrows = cfg.rows() as usize;
        for r in 0..nrows {
            // the row, its Q data and its output descriptor
            let (qd, rout, ctx) = match &self.pre {
                Some((q, d)) => (q.clone(), *d, gl.ctx[0]),
                None => {
                    // (rows past T read / write the padding rows of the per-row tensors: the host allocates them for a multiple of 16 rows; their context is 0, so nothing is stored)
                    let trow = b.bind_i32(ev(gl.t0) + r as i32);
                    let q = mqa_load_q(b, &gl, trow);
                    let base = b.ptr_mad(gl.pout, trow, gl.stride4);
                    let d = b.buffer_desc_dyn(base, gl.stride4);
                    (q, d, gl.ctx[r])
                }
            };
            // D[head, key] per head tile, relu(D * scale) * w[head] summed over the accumulator rows
            let mut s: Option<ValueId> = None;
            for ht in 0..cfg.ht() as usize {
                let acc = if cfg.fp4 {
                    let sc = WmmaScale { sa: Opnd::Val(qd.qs[ht]), sb: Opnd::Val(kscale), b_row1: false };
                    b.wmma_scaled(WmmaKind::ScaleF4F4_16x16x128, qd.frags[ht], kf[0], None, sc)
                } else {
                    let a0 = b.wmma(WmmaKind::Fp8_16x16x64, qd.frags[2 * ht], kf[0], None);
                    b.wmma(WmmaKind::Fp8_16x16x64, qd.frags[2 * ht + 1], kf[1], Some(Opnd::Val(a0)))
                };
                for r8 in 0..8u8 {
                    let e = b.frag_slice(Opnd::Val(acc), r8, 1);
                    let x = f32_of(b, e);
                    let x = if cfg.fp4 { b.mul_f32(x, gl.scale) } else { b.mul_f32(x, kscale) };
                    let x = b.max_f32(x, zero);
                    let w = qd.hw[8 * ht + r8 as usize];
                    s = Some(match s {
                        None => b.mul_f32(x, w),
                        Some(a) => b.let_(Op::FmaF32(Opnd::Val(x), Opnd::Val(w), Opnd::Val(a))),
                    });
                }
            }
            let tot = add_row_pair(b, gl.lane, s.expect("at least one head tile"));
            // the store: the first half's lanes, the keys inside the context (and the chunk)
            let in_ctx = b.cmp(CmpPred::Lt, CmpTy::I32, key, ctx);
            let off = b.bind_i32(ev(key) << 2);
            let off = sel_i32(b, first_half, off, oob);
            let mut off = sel_i32(b, in_ctx, off, oob);
            if let Some(c) = gl.chunk_ok {
                off = sel_i32(b, c, off, oob);
            }
            b.buffer_store_f32(rout, off, 0i32, 0, tot);
        }
    }

    fn finish(&mut self, b: &mut FnBuilder, _role: Role) {
        b.wait_tensor(0); // the last steady window's clamped stage is still in flight
    }
}

/// `move.mqa_q_load` (M): the Q fragments, the Q scales and the head weights of the CTA's query row (Small / Medium: loaded once and held in registers for every page).
pub fn mqa_q_stage(b: &mut FnBuilder, gl: &MqaGlue) -> (StageInst<'static>, MqaQ) {
    let mut u = Units::new();
    let g2 = gl.clone();
    let (_, q) = u.capture(b, "q_load", |b| mqa_load_q(b, &g2, g2.t0));
    let svs = q.sv();
    let inst = StageInst::new("move.mqa_q_load", Prim::M, "mqa.q_load", contract(), u).param("heads", gl.cfg.h).param("dtype", if gl.cfg.fp4 { "mxfp4" } else { "fp8" }).handover({
        let svs = svs.clone();
        move |_b| (svs.clone(), Vec::new())
    });
    (inst, q)
}

/// `mma.mqa_logits` (A): the main loop over the pages of the CTA: the TDM ring producer, the scoring window (WMMA + `relu x head weight` + head sum) and the logit store. `pre`: the Q data and the output row
/// descriptor of a one-row CTA (Small / Medium); `None` (`RowGrp`): each of the 16 rows is loaded and stored inside the window.
pub fn mqa_main_stage(b: &mut FnBuilder, gl: &MqaGlue, kv: &Shared, pre: Option<(&MqaQ, ValueId)>) -> StageInst<'static> {
    let mut u = Units::new();
    let live_in = pre.as_ref().map(|(q, _)| q.sv()).unwrap_or_default();
    let mut body = MqaBody { gl: gl.clone(), kv: kv.clone(), depth: 2, pre: pre.map(|(q, d)| (q.clone(), d)) };
    let (nkv, cfg) = (gl.nkv, gl.cfg);
    u.capture(b, "mainloop", |b| {
        let klen = b.bind_i32(ev(nkv) * MQA_PAGE);
        let mut pipe = Pipeline::new(Cadence::OneWindow, nkv, klen, MQA_PAGE, Ext::c(MQA_MAX_PAGES));
        pipe.slots = 2;
        pipe.run(b, Role::All, &mut body);
    });
    StageInst::new("mma.mqa_logits", Prim::A, "mqa.logits", contract_in(live_in, Vec::new()), u)
        .param("atom", if cfg.fp4 { "scale_f4f4_16x16x128" } else { "fp8_16x16x64 x2" })
        .param("heads", cfg.h)
        .param("regime", format!("{:?}", cfg.regime))
        .param("producer", "tdm 2-slot ring")
}

// ------------------------------------------------------------------------------------------------------------------------------ #11: paged MQA logits over the preshuffled cache (direct loads)

/// One preshuffled-cache MQA logits kernel (docs/g1250-indexer.md 2.1.1): the K cache is the packed, preshuffled page layout of the vendor's FlyDSL / Triton indexer (`[P, 64 x 128 + 64 x 4]` bytes: the
/// 64 key rows shuffled in groups of 16 so that a wave32 WMMA B operand of 16 keys is `4 x 512` contiguous bytes, then the 64 per-key f32 scales), read straight into VGPRs (`global_load_b128`): no tensor
/// data mover, no LDS, no barrier; the scores come from ONE `v_wmma_f32_16x16x128_fp8_fp8` per 16-head tile and 16-key tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MqaPreCfg {
    /// heads: 16, 32 or 64 (`H / 16` WMMA row tiles)
    pub h: u32,
    /// `_s`: the context is split over grid y (`chunk_pages` pages per CTA)
    pub split: bool,
}

/// Waves of a preshuffled-cache CTA (a wave scores whole 64-key pages: page `w`, `w + 4`, ... of the CTA's chunk).
pub const MQA_PRE_WAVES: u32 = 4;
/// Threads of a preshuffled-cache CTA.
pub const MQA_PRE_THREADS: u32 = 32 * MQA_PRE_WAVES;
/// Bytes of a preshuffled page: 64 key rows of 128 FP8 bytes, then 64 f32 scales.
pub const MQA_PRE_PAGE_BYTES: i32 = 64 * 132;
/// Byte offset of the scales inside a page.
pub const MQA_PRE_SCALE_OFF: i32 = 64 * 128;

/// The scalar glue of a preshuffled-cache MQA kernel (computed once by the kernel before the stages).
#[derive(Clone, Debug)]
pub struct MqaPreGlue {
    pub cfg: MqaPreCfg,
    /// kernarg pointers: Q (FP8 `[T, H, 128]`), the packed K cache, head weights, page table, output
    pub pq: ValueId,
    pub pkv: ValueId,
    pub phw: ValueId,
    pub ptab: ValueId,
    pub pout: ValueId,
    /// the CTA's query row (grid x), `max_pages` (page table pitch), the output row pitch in BYTES, the logit scale (f32)
    pub t0: ValueId,
    pub mp: ValueId,
    pub stride4: ValueId,
    pub scale: ValueId,
    /// the wave id (uniform), lane / 16 (the half), lane % 16
    pub w: ValueId,
    pub g: ValueId,
    pub m: ValueId,
    /// the CTA's first page, its page count (>= 1), the last page of the sequence, whether the chunk holds any page
    pub pg0: ValueId,
    pub nkv: ValueId,
    pub page_last: ValueId,
    pub chunk_ok: Option<ValueId>,
    /// the context length of the row (uniform)
    pub ctx: ValueId,
}

/// `mqa_pre_q_stage` (M): the row's Q fragments (A operands of `D = Q K^T`: lane `(m, g)` holds head `16 ht + m` and, for `kc = 0..3`, the 16 bytes `32 kc + 16 g ..` of its 128-byte row: the SAME
/// d-permutation as the preshuffled key operand) and the lane's 8 head weights per tile (`w[t, 16 ht + 8 g + r]`, the accumulator rows of the lane), held in registers for every page.
pub fn mqa_pre_q_stage(b: &mut FnBuilder, gl: &MqaPreGlue) -> (StageInst<'static>, MqaQ) {
    let mut u = Units::new();
    let gl2 = gl.clone();
    let (_, q) = u.capture(b, "q_load", |b| {
        let h = gl2.cfg.h as i32;
        let (mut frags, mut hw) = (Vec::new(), Vec::new());
        for ht in 0..(gl2.cfg.h / 16) as i32 {
            let hrow = b.bind_i32((ev(gl2.t0) * h + 16 * ht) + ev(gl2.m));
            let off = b.bind_i32(ev(hrow) * 128 + ev(gl2.g) * 16);
            let rq = b.ptr_add(gl2.pq, off);
            let parts: Vec<Opnd> = (0..4u32).map(|kc| Opnd::Val(b.load_global(rq, 32 * kc, MemTy::B128))).collect();
            frags.push(b.frag_cat(&parts));
            let wo = b.bind_i32(((ev(gl2.t0) * h + 16 * ht) + ev(gl2.g) * 8) << 2);
            let rw = b.ptr_add(gl2.phw, wo);
            for j in 0..2u32 {
                let f = b.load_global(rw, 16 * j, MemTy::B128);
                for d in 0..4u8 {
                    let w = b.frag4_lane(Opnd::Val(f), d);
                    hw.push(f32_of(b, w));
                }
            }
        }
        MqaQ { frags, qs: Vec::new(), hw }
    });
    let svs = q.sv();
    let inst = StageInst::new("move.mqa_pre_q_load", Prim::M, "mqa.pre_q_load", contract(), u).param("heads", gl.cfg.h).param("dtype", "fp8").handover({
        let svs = svs.clone();
        move |_b| (svs.clone(), Vec::new())
    });
    (inst, q)
}

/// `mqa_pre_main_stage` (A): the page loop of the preshuffled-cache MQA kernel. Wave `w` of the CTA takes the pages `w`, `w + 4`, ... of the CTA's chunk; per page it reads the 4 key tiles of 16 keys (4 x
/// `global_load_b128` each, the 16 dwords of a `16x16x128` B operand) and the 4 per-key scales, scores every tile against every head tile with one WMMA (`relu(D scale) * w[head]` summed over the 8
/// accumulator rows and the head tiles in registers), adds the two lane halves of TWO tiles with one `v_permlane16_swap` (lanes 0..15 end up with tile `2 j`, lanes 16..31 with tile `2 j + 1`: one 128-byte
/// store of 32 consecutive logits per pair). Keys past the context are not stored.
pub fn mqa_pre_main_stage(b: &mut FnBuilder, gl: &MqaPreGlue, q: &MqaQ, rout: ValueId) -> StageInst<'static> {
    let mut u = Units::new();
    let live_in = q.sv();
    let gl2 = gl.clone();
    let q2 = q.clone();
    u.capture(b, "mainloop", |b| {
        let cfg = gl2.cfg;
        let ht = (cfg.h / 16) as usize;
        let waves = MQA_PRE_WAVES as i32;
        let zero = b.c_f32(0.0);
        let oob = b.c_i32(0x7fff_ff00);
        // the lane's byte offset inside a 16-key group (half g: 256 bytes, key m: 16 bytes) and of its scale
        let lane_off = b.bind_i32(ev(gl2.g) * 256 + ev(gl2.m) * 16);
        let scale_off = b.bind_i32(ev(gl2.m) * 4);
        let page_bytes = b.c_i32(MQA_PRE_PAGE_BYTES);
        // iterations of this wave: ceil((nkv - w) / 4) (a wave past the chunk runs none); its last local page
        let rem = b.bind_i32((ev(gl2.nkv) - ev(gl2.w)).max(0));
        let iters = b.bind_i32((ev(rem) + (waves - 1)).lshr(2));
        let last_it = b.bind_i32((ev(iters) - 1).max(0));
        let last_pl = b.bind_i32(ev(gl2.w) + (ev(last_it) << 2));
        let key_of_lane = b.bind_i32(ev(gl2.g) * 16 + ev(gl2.m));
        // the vector pointers of the local page `pl` (clamped into the sequence for the table read): the key groups 0 .. 1, 2 .. 3 and the scales (the global immediate offset is 13 bits signed: three scalar
        // bases 4 KB apart carry the 8448-byte page)
        // the page id of the local page `pl`: a SCALAR load of the (wave-uniform) table entry, clamped into the sequence; issued ahead of its use (nothing waits for it here)
        let page_id = |b: &mut FnBuilder, pl: ValueId| -> ValueId {
            let pg = b.bind_i32(ev(gl2.pg0) + ev(pl));
            let pc0 = b.let_(Op::MinI32(Opnd::Val(pg), Opnd::Val(gl2.page_last)));
            let pc = b.bind_i32(ev(pc0).max(0));
            let pc = b.read_first_lane(pc);
            let ent = b.bind_i32((ev(gl2.t0) * ev(gl2.mp) + ev(pc)) << 2);
            let pe = b.ptr_add(gl2.ptab, ent);
            let pu = b.let_(Op::LoadScalar { base: Opnd::Val(pe), byte_off: 0 });
            b.assume_trusted(pu, Ext::c(0), Ext::sym("P") - Ext::c(1), "host contract: every page-table entry < P, the K cache's page count");
            pu
        };
        // the vector pointers of a page: the key groups 0 .. 1, 2 .. 3 and the scales (the global immediate offset is 13 bits signed: three scalar bases 4 KB apart carry the 8448-byte page)
        let page_ptrs = |b: &mut FnBuilder, pu: Opnd| -> [ValueId; 3] {
            let page = b.ptr_mad(gl2.pkv, pu, page_bytes);
            let page_hi = b.ptr_add(page, 4096i32);
            let page_sc = b.ptr_add(page, MQA_PRE_SCALE_OFF);
            [b.ptr_add(page, lane_off), b.ptr_add(page_hi, lane_off), b.ptr_add(page_sc, scale_off)]
        };
        // the loads of one PAIR of key tiles (32 keys): per tile 4 x b128 (the B operand) and the per-key scale
        let load_pair = |b: &mut FnBuilder, ptrs: &[ValueId; 3], pair: usize| -> (Vec<ValueId>, Vec<ValueId>) {
            let (mut keys, mut scales) = (Vec::new(), Vec::new());
            for t in 0..2usize {
                let parts: Vec<Opnd> = (0..4i32).map(|kc| Opnd::Val(b.load_global(ptrs[pair], (t as i32 * 2048 + kc * 512) as u32, MemTy::B128))).collect();
                keys.push(b.frag_cat(&parts));
                scales.push(b.load_global(ptrs[2], ((2 * pair + t) * 64) as u32, MemTy::B32));
            }
            (keys, scales)
        };
        // the scores of a pair (D[head, key] per head tile, relu(D ks) * w[head] summed over the lane's 8 rows and the head tiles), its lane-half swap and the store of 32 consecutive logits
        let score_pair = |b: &mut FnBuilder, keys: [Opnd; 2], scales: [Opnd; 2], pg: ValueId, pair: usize, valid: Option<ValueId>| {
            let mut part = Vec::new();
            for t2 in 0..2usize {
                let ks = {
                    let f = b.let_(Op::BitcastF32(scales[t2]));
                    b.mul_f32(f, gl2.scale)
                };
                // every head tile's WMMA of this key tile first (independent accumulators: the matrix unit works while the first results are reduced), then the weighted relu sums
                let accs: Vec<ValueId> = (0..ht).map(|t| b.wmma(WmmaKind::Fp8_16x16x128, q2.frags[t], keys[t2], None)).collect();
                // two independent FMA chains (even / odd rows): the chain is the critical path of a wave
                let mut s: [Option<ValueId>; 2] = [None, None];
                for (t, &acc) in accs.iter().enumerate() {
                    for r8 in 0..8u8 {
                        let e = b.frag_slice(Opnd::Val(acc), r8, 1);
                        let x = f32_of(b, e);
                        // (host contract `k_scale >= 0`, `scale >= 0`: relu(D ks) = ks relu(D), so the per-key factor is applied ONCE per tile below, not per element)
                        let x = b.max_f32(x, zero);
                        let w = q2.hw[8 * t + r8 as usize];
                        let c = (r8 & 1) as usize;
                        s[c] = Some(match s[c] {
                            None => b.mul_f32(x, w),
                            Some(a) => b.let_(Op::FmaF32(Opnd::Val(x), Opnd::Val(w), Opnd::Val(a))),
                        });
                    }
                }
                let s = b.add_f32(s[0].expect("a head tile"), s[1].expect("a head tile"));
                let s = Some(b.mul_f32(s, ks));
                part.push(s.expect("a head tile"));
            }
            // lanes 0..15 hold tile 2 j, lanes 16..31 tile 2 j + 1 after one lane-half swap: one store of 32 consecutive logits
            let (sa, sb) = (b.bitcast_i32(part[0]), b.bitcast_i32(part[1]));
            let f2 = b.permlane16_swap(sa, sb);
            let (xa, xb) = (b.frag2_lane(f2, 0), b.frag2_lane(f2, 1));
            let (xa, xb) = (f32_of(b, xa), f32_of(b, xb));
            let tot = b.add_f32(xa, xb);
            let key0 = b.bind_i32(ev(pg) << 6);
            let col = b.bind_i32(ev(key0) + (32 * pair as i32) + ev(key_of_lane));
            let in_ctx = b.cmp(CmpPred::Lt, CmpTy::I32, col, gl2.ctx);
            let off = b.bind_i32(ev(col) << 2);
            let mut off = sel_i32(b, in_ctx, off, oob);
            if let Some(c) = gl2.chunk_ok {
                off = sel_i32(b, c, off, oob);
            }
            if let Some(v) = valid {
                off = sel_i32(b, v, off, oob);
            }
            b.buffer_store_f32(rout, off, 0i32, 0, tot);
        };
        // software pipeline over the PAIRS of a page: iteration = one page: pair 1 (B) is loaded, then pair 0 (A, carried in registers from the previous iteration) is scored, then the NEXT page's pair 0 is
        // loaded straight into the carried registers (no copy to wait for at the back edge) while pair 1 is scored
        let first_pl = b.bind_i32(ev(gl2.w) + 0);
        let first_n0 = b.bind_i32(ev(gl2.w) + waves);
        let first_n = b.let_(Op::MinI32(Opnd::Val(first_n0), Opnd::Val(last_pl)));
        let (pid0, pid1) = (page_id(b, first_pl), page_id(b, first_n));
        let p0 = page_ptrs(b, Opnd::Val(pid0));
        let (k0, s0) = load_pair(b, &p0, 0);
        // loop state: the iteration, pair 0 of the current page (2 key operands + 2 scales), the page id of the current and of the next page
        let mut inits: Vec<(DType, Opnd)> = vec![(DType::I32, Opnd::I32(0))];
        inits.extend(k0.iter().map(|&k| (DType::Frag16, Opnd::Val(k))));
        inits.extend(s0.iter().map(|&k| (DType::I32, Opnd::Val(k))));
        inits.push((DType::I32, Opnd::Val(pid0)));
        inits.push((DType::I32, Opnd::Val(pid1)));
        b.loop_(&inits, |b, vv| {
            let vit = vv[0];
            let done = b.let_(Op::CmpGeI32(Opnd::Var(vit), Opnd::Val(iters)));
            b.break_if(done);
            let it = b.let_(Op::AddI32(Opnd::Var(vit), Opnd::I32(0)));
            let pl = b.bind_i32(ev(gl2.w) + (ev(it) << 2));
            let pg = b.bind_i32(ev(gl2.pg0) + ev(pl));
            // the page id TWO pages ahead is requested now (the last page repeats itself: no traffic past the chunk); the current and the next page's ids arrived in the previous iterations
            let pl_n0 = b.bind_i32(ev(pl) + 2 * waves);
            let pl_n = b.let_(Op::MinI32(Opnd::Val(pl_n0), Opnd::Val(last_pl)));
            let pid_nn = page_id(b, pl_n);
            let cur = page_ptrs(b, Opnd::Var(vv[5]));
            let nxt = page_ptrs(b, Opnd::Var(vv[6]));
            let (kb, sb) = load_pair(b, &cur, 1);
            score_pair(b, [Opnd::Var(vv[1]), Opnd::Var(vv[2])], [Opnd::Var(vv[3]), Opnd::Var(vv[4])], pg, 0, None);
            let (kn, sn) = load_pair(b, &nxt, 0);
            score_pair(b, [Opnd::Val(kb[0]), Opnd::Val(kb[1])], [Opnd::Val(sb[0]), Opnd::Val(sb[1])], pg, 1, None);
            // (the carried registers are written AFTER the pair-1 scores: the copy of the next pair waits for its loads, which have the whole pair-1 scoring to land)
            for (i, &k) in kn.iter().enumerate() {
                b.set_var(vv[1 + i], k);
            }
            for (i, &k) in sn.iter().enumerate() {
                b.set_var(vv[3 + i], k);
            }
            b.set_var(vv[5], Opnd::Var(vv[6]));
            b.set_var(vv[6], pid_nn);
            let nx = b.let_(Op::AddI32(Opnd::Var(vit), Opnd::I32(1)));
            b.set_var(vit, nx);
        });
    });
    StageInst::new("mma.mqa_logits_preshuf", Prim::A, "mqa.logits_preshuf", contract_in(live_in, Vec::new()), u)
        .param("atom", "fp8_16x16x128")
        .param("heads", gl.cfg.h)
        .param("producer", "global_load_b128 (direct, no LDS), pair-level software pipeline")
}
