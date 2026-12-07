//! Sampling from logits (docs/op-coverage-memtemplates.md T5 / T6), one 1024-thread block per row, the whole row register-resident (each thread owns `C = ceil(V / 8192)` consecutive 16-byte chunks, so a
//! thread's elements are contiguous in index order, which the cumulative-sum search needs).
//!
//! * `argmax_bf16_v<V>`  greedy: `out[b] = argmax_v logits[b][v]` (torch.argmax: the first NaN if the row has one, else the lowest index of
//!   the maximum). ABI logits @0 (bf16 [B][V]), out @8 (i32 [B]), B @16 (i32).
//! * `sample_bf16_v<V>`  temperature sampling: `p = softmax(logits / T)`, `out[b]` = the smallest index whose cumulative probability reaches `u[b] * sum` (inverse-CDF / multinomial with the caller's uniform
//!   random number). ABI logits @0, u @8 (f32 [B], in [0, 1)), out @16 (i32 [B]), inv_temperature @24 (f32), B @28 (i32).
//!
//! V a multiple of 8, 8..=131072. A block reduction = DPP quads + the wave's LDS exchange, then one slot per wave and a barrier (a fresh slot per reduction, so no barrier is needed to reuse them).

use amdgpu_dsl::{AtomicOp, CachePolicy, CmpPred, Dpp, DppAluOp, DppCtrl, CmpTy, CompileProfile, DType, Ext, FnBuilder, Function, MemTy, Op, Opnd, ValueId};
use amdgpu_tile::prims::{bf16x8_to_f32, lane_reduce, RedOp};
use crate::lds_decl::{private_at, ring_at, tile_at};
use amdgpu_stage::templates::select::{DescScan, ScanThreads, SelectVer};
use amdgpu_stage::templates::scan::{HsScan, ScanElem};
use amdgpu_tile::{ev, Shared, SlotIdx};

const T: i32 = 1024;

pub fn by_name(name: &str) -> Option<Function> {
    // the gfx1250 wave32 greedy sampler (docs/g1250-indexer.md): `argmax_bf16_g1250_v<V>`
    if name.contains("_g1250_") {
        return crate::topk::g1250::argmax_by_name(name);
    }
    let (rest, sample, filtered) = if let Some(r) = name.strip_prefix("sample_topkp_bf16_v") {
        (r, true, true)
    } else if let Some(r) = name.strip_prefix("sample_bf16_v") {
        (r, true, false)
    } else if let Some(r) = name.strip_prefix("argmax_bf16_v") {
        (r, false, false)
    } else {
        return None;
    };
    let v: i64 = rest.parse().ok()?;
    (v % 8 == 0 && (8..=131072).contains(&v)).then(|| sampling(name, v, sample, filtered))
}

/// The order-preserving 16-bit key of an f32 that holds a bf16 value (raw bits flipped so that integer order = value order).
fn key_of2(b: &mut FnBuilder, xf: ValueId) -> ValueId {
    let bits = b.bitcast_i32(xf);
    let raw = b.bind_i32(ev(bits).lshr(16));
    let sign = b.bind_i32(ev(raw) & 0x8000);
    let neg = b.cmp(CmpPred::Ne, CmpTy::I32, sign, 0);
    let flip = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(neg), a: Opnd::I32(0xffff), b: Opnd::I32(0x8000) });
    b.let_(Op::XorI32(Opnd::Val(raw), Opnd::Val(flip)))
}

fn sel_f32(b: &mut FnBuilder, cond: ValueId, x: ValueId, y: ValueId) -> ValueId {
    b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(cond), a: Opnd::Val(x), b: Opnd::Val(y) })
}

/// The declared LDS tiles of the sampling kernels (every access is inside a tile marker, so the protocol engine checks the cross-wave order and visibility: `lds-untracked` is 0). The byte layout is the
/// historical one (the asm is unchanged): wave exchange 1024 B, 4 reduction slots (256 B), scan ping-pong 2 x 4096 B, the radix histogram (257 bins + 63 per-lane sink bins), the result words and the wave totals.
struct Tiles {
    /// per-wave private slice (16 quad values) of the block reductions
    ws: Shared,
    /// one 64-byte slot per reduction round (16 wave results): 0 / 1 the maximum and its index, 2 the sample, 3 the top-p mass, 4 / 5 / 6 the
    /// first NaN, the maximum and its index of a row with a NaN or +inf (searched again)
    blk: Shared,
    sc0: Shared,
    sc1: Shared,
    hist: Shared,
    /// radix-select result words {bin, cumulative-before, dummy sink}
    rb: Shared,
    /// the top-k / top-p threshold words
    rk: Shared,
    rp: Shared,
    /// the wave totals of the descending scan (16 dwords)
    wt: Shared,
}

fn declare_tiles(b: &mut FnBuilder) -> Tiles {
    Tiles {
        ws: private_at(b, "WS", 0, 64, 16),
        blk: ring_at(b, "BLK", 1024, 64, 7),
        sc0: tile_at(b, "SC0", 1536, 4096),
        sc1: tile_at(b, "SC1", 5632, 4096),
        hist: tile_at(b, "HIST", 9728, 1280),
        rb: tile_at(b, "RB", 12848, 12),
        rk: tile_at(b, "RK", 12860, 4),
        rp: tile_at(b, "RP", 12864, 4),
        wt: tile_at(b, "WT", 12880, 64),
    }
}

/// Block-wide reduction of one f32 per thread (all `T` threads): the wave's private slice of `WS` (16 waves x 64 B, a fresh version per round) and `BLK` slot `round` (16 wave results).
fn block_reduce(b: &mut FnBuilder, t: &Tiles, op: RedOp, x: ValueId, wave: ValueId, lane: ValueId, round: i32) -> ValueId {
    let comb = |b: &mut FnBuilder, p: ValueId, q: ValueId| match op {
        RedOp::Sum => b.add_f32(p, q),
        RedOp::Max => b.max_f32(p, q),
    };
    let wr = {
        let mut v = x;
        for perm in [[1u8, 0, 3, 2], [2, 3, 0, 1]] {
            let y = b.dpp_quad_perm(v, perm);
            let y = b.bitcast_f32(y);
            v = comb(b, v, y);
        }
        // wave exchange: the 16 quad values of the wave (the wave's own slice: no barrier)
        let pr = t.ws.mine(wave);
        let wa = b.bind_i32(ev(wave) * 64 + (ev(lane).lshr(2) << 2));
        let vi = b.bitcast_i32(v);
        pr.write(b, round, |b| b.store_lds(wa, vi, MemTy::B32, false));
        b.wait_lds(0);
        let ra = b.bind_i32(ev(wave) * 64);
        let mut vals = Vec::new();
        for q in 0..4i32 {
            let a = b.bind_i32(ev(ra) + 16 * q);
            let f = pr.read_back(b, round, |b| b.load_lds(a, MemTy::B128));
            for d in 0..4u8 {
                let w = b.frag4_lane(Opnd::Val(f), d);
                vals.push(b.bitcast_f32(w));
            }
        }
        b.wait_lds(0);
        lane_reduce(b, op, &vals)
    };
    // one slot per wave, then every thread reduces the 16 slots
    let slot = SlotIdx::new(round, 0);
    let sa = b.bind_i32(ev(wave) * 4 + 1024 + 64 * round);
    let wri = b.bitcast_i32(wr);
    t.blk.at(&slot).write(b, |b| b.store_lds(sa, wri, MemTy::B32, false));
    b.wait_lds(0);
    b.barrier();
    let mut vals2 = Vec::new();
    for q in 0..4i32 {
        let a = b.c_i32(1024 + 64 * round + 16 * q);
        let f = t.blk.at(&slot).read(b, |b| b.load_lds(a, MemTy::B128));
        for d in 0..4u8 {
            let w = b.frag4_lane(Opnd::Val(f), d);
            vals2.push(b.bitcast_f32(w));
        }
    }
    b.wait_lds(0);
    lane_reduce(b, op, &vals2)
}

pub fn sampling(name: &str, v: i64, sample: bool, filtered: bool) -> Function {
    let nchunk = v / 8;
    let c = ((((nchunk + (T as i64) - 1) / T as i64) as i32 + 3) / 4) * 4;   // chunks per thread (a multiple of 4: the passes take 4 chunks per iteration)
    let mut fb = FnBuilder::new(name, T as u32);
    fb.compile_profile(CompileProfile::Default);
    let b = &mut fb;
    b.arg("logits", DType::Ptr, 0, 8);
    let (out_off, b_off) = if sample {
        b.arg("u", DType::Ptr, 8, 8);
        b.arg("out", DType::Ptr, 16, 8);
        b.arg("inv_t", DType::F32, 24, 4);
        if filtered {
            b.arg("top_p", DType::F32, 28, 4);
            b.arg("top_k", DType::I32, 32, 4);
            (16, 36)
        } else {
            (16, 28)
        }
    } else {
        b.arg("out", DType::Ptr, 8, 8);
        (8, 16)
    };
    b.arg("b", DType::I32, b_off, 4);
    let bb = Ext::sym("B");
    b.sym_range("B", 1, 1 << 20);
    b.ka_is(b_off, bb.clone());
    b.grid_is(0, bb.clone());
    b.arg_tensor("logits", bb.clone() * Ext::c(2 * v));
    if sample {
        b.arg_tensor("u", bb.clone() * Ext::c(4));
    }
    b.arg_tensor("out", bb * Ext::c(4));
    // LDS: wave exchange 1024 B, 4 reduction slots (256 B), scan ping-pong 2 x 4096 B
    let (ws, blk, sc0, sc1) = (0i32, 1024i32, 1536i32, 5632i32);
    b.lds(12944);
    let tl = declare_tiles(b);
    let p_l = b.let_(Op::KernargPtr { offset: 0 });
    let p_out = b.let_(Op::KernargPtr { offset: out_off });
    let p_u = if sample { Some(b.let_(Op::KernargPtr { offset: 8 })) } else { None };
    let inv_t = if sample { Some(b.let_(Op::KernargF32 { offset: 24 })) } else { None };
    let b_v = b.let_(Op::KernargI32 { offset: b_off });
    let tid = b.let_(Op::WorkitemId);
    let row = b.let_(Op::WorkgroupIdX);
    let wave = b.bind_i32(ev(tid).lshr(6));
    let lane = b.bind_i32(ev(tid) & 63);
    let r_l = { let n = b.bind_i32(ev(b_v) * (2 * v) as i32); let n = b.read_first_lane(n); b.buffer_desc_dyn(p_l, n) };
    let r_o = { let n = b.bind_i32(ev(b_v) << 2); let n = b.read_first_lane(n); b.buffer_desc_dyn(p_out, n) };
    let rowb = b.bind_i32(ev(row) * (2 * v) as i32);
    // -FLT_MAX: below every bf16 number (the lowest is -3.39e38) and above -inf, so an element past the row never wins, a row of -inf keeps
    // its first index (nothing compares greater than the start value) and the NaN witness below stays clean (no infinity)
    let neg = b.c_f32(f32::MIN);
    let zero = b.c_f32(0.0);
    let big = b.c_f32(-1.0e9);
    // the passes are runtime loops of 4 chunks per iteration: the row is read once per pass (2nd / 3rd read from L2); a 1024-thread block can hold <= 128 VGPRs per thread, so
    // the row cannot stay in registers for a 128 K vocabulary, and unrolled passes would have all their loads hoisted to the top
    let c4 = c / 4;                                                        // loop iterations
    // chunk of this thread: `coalesced` (pass 1: chunk = 1024 * ci + tid) or contiguous (passes 2 / 3: chunk = tid * C + ci, so a thread's elements ascend in index order)
    let chunk_of = |b: &mut FnBuilder, ci: ValueId, coalesced: bool| -> (ValueId, ValueId) {
        let ch = if coalesced { b.bind_i32((ev(ci) << 10) + ev(tid)) } else { b.bind_i32(ev(tid) * c + ev(ci)) };
        let ok = b.let_(Op::CmpLtI32(Opnd::Val(ch), Opnd::I32(nchunk as i32)));
        (ch, ok)
    };
    // ---- pass 1 (coalesced): the lowest-index maximum, and a NaN witness w = sum of x 2^-100 (one fma per element: NaN once an element is NaN,
    // or +inf and -inf are both present; finite otherwise, -inf / +inf for infinite elements of one sign)
    let res1 = b.loop_(&[(DType::F32, Opnd::F32(f32::MIN)), (DType::I32, Opnd::I32(0)), (DType::I32, Opnd::I32(0)), (DType::F32, Opnd::F32(0.0))], |b, vars| {
        let (vb, vi, vit, vw) = (vars[0], vars[1], vars[2], vars[3]);
        let done = b.let_(Op::CmpGeI32(Opnd::Var(vit), Opnd::I32(c4)));
        b.break_if(done);
        let mut best = b.let_(Op::AddF32(Opnd::Var(vb), Opnd::F32(0.0)));
        let mut bidx = b.let_(Op::AddI32(Opnd::Var(vi), Opnd::I32(0)));
        let mut wit = b.let_(Op::AddF32(Opnd::Var(vw), Opnd::F32(0.0)));
        let mut loaded = Vec::new();
        for u in 0..4i32 {
            let ci = b.let_(Op::AddI32(Opnd::Var(vit), Opnd::I32(0)));
            let ci = b.bind_i32(ev(ci) * 4 + u);
            let (ch, ok) = chunk_of(b, ci, true);
            let off = b.bind_i32(ev(rowb) + (ev(ch) << 4));
            let frag = b.buffer_load_c(r_l, Some(Opnd::Val(off)), 0i32, 0, MemTy::B128, CachePolicy::NT);
            loaded.push((ch, ok, frag));
        }
        for (ch, ok, frag) in loaded {
            let mut x = bf16x8_to_f32(b, frag);
            if let Some(it) = inv_t {
                for k in 0..8 {
                    x[k] = b.mul_f32(x[k], it);
                }
            }
            for k in 0..8usize {
                let xk = sel_f32(b, ok, x[k], neg);
                let gt = b.cmp(CmpPred::Gt, CmpTy::F32, xk, best);
                let idx = b.bind_i32((ev(ch) << 3) + k as i32);
                // the running maximum as the hardware max (author's op, not a compiler fold): it differs from select(xk > best, xk, best)
                // only for a NaN best (impossible: best starts at -inf and only takes values that compared greater, never a NaN) and in
                // the sign of an equal zero (the index below keeps the compare's choice; the value only feeds `best == block max`, which
                // treats +0 and -0 alike)
                best = b.let_(Op::MaxF32(Opnd::Val(xk), Opnd::Val(best)));
                bidx = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(gt), a: Opnd::Val(idx), b: Opnd::Val(bidx) });
                wit = b.let_(Op::FmaF32(Opnd::Val(xk), Opnd::F32(7.888609e-31), Opnd::Val(wit)));
            }
        }
        b.set_var(vb, best);
        b.set_var(vi, bidx);
        b.set_var(vw, wit);
        let nx = b.let_(Op::AddI32(Opnd::Var(vit), Opnd::I32(1)));
        b.set_var(vit, nx);
        (vb, vi, vw)
    });
    let best = b.let_(Op::AddF32(Opnd::Var(res1.0), Opnd::F32(0.0)));
    let bidx = b.let_(Op::AddI32(Opnd::Var(res1.1), Opnd::I32(0)));
    let wit = b.let_(Op::AddF32(Opnd::Var(res1.2), Opnd::F32(0.0)));
    // a thread whose witness is NaN reports +inf as its maximum: the row's maximum is then +inf exactly when the row has a NaN (on some thread)
    // or a +inf element - the rows whose answer is decided apart (no extra block reduction for every other row)
    let pinf = b.c_f32(f32::INFINITY);
    let wnan = b.cmp(CmpPred::Uno, CmpTy::F32, wit, wit);
    let best_w = sel_f32(b, wnan, pinf, best);
    let m = block_reduce(b, &tl, RedOp::Max, best_w, wave, lane, 0);
    // the lowest index among the threads holding the maximum: the maximum of the negated indices
    let at_max = b.cmp(CmpPred::Eq, CmpTy::F32, best_w, m);
    let nidx_i = b.bind_i32(ev(bidx) * (-1));
    let nidx = b.un(amdgpu_dsl::UnOp::CvtF32I32, nidx_i);
    let cand = sel_f32(b, at_max, nidx, big);
    let min_neg = block_reduce(b, &tl, RedOp::Max, cand, wave, lane, 1);
    let argmax_f = b.sub_f32(zero, min_neg);
    let argmax_v = b.un(amdgpu_dsl::UnOp::CvtI32F32, argmax_f);
    // ---- a row with a NaN or a +inf (maximum +inf, a block-uniform branch): torch.argmax semantics searched exactly - the index of the FIRST
    // NaN (x unordered with itself) if there is one, else the lowest index of the maximum (the +inf, or the real maximum when the witness was
    // a +inf / -inf pair). Sampling treats such rows as undefined (below)
    let rv = b.declare_vars(&[(DType::I32, Opnd::Val(argmax_v))]);
    let undef = b.cmp(CmpPred::Eq, CmpTy::F32, m, pinf);
    b.if_(undef, |b| {
        let st = b.loop_(&[(DType::I32, Opnd::I32(i32::MAX)), (DType::F32, Opnd::F32(f32::MIN)), (DType::I32, Opnd::I32(0)), (DType::I32, Opnd::I32(0))], |b, vars| {
            let (vn, vb2, vi2, vit) = (vars[0], vars[1], vars[2], vars[3]);
            let done = b.let_(Op::CmpGeI32(Opnd::Var(vit), Opnd::I32(c4)));
            b.break_if(done);
            let mut nmin = b.let_(Op::AddI32(Opnd::Var(vn), Opnd::I32(0)));
            let mut bst = b.let_(Op::AddF32(Opnd::Var(vb2), Opnd::F32(0.0)));
            let mut bix = b.let_(Op::AddI32(Opnd::Var(vi2), Opnd::I32(0)));
            let mut loaded = Vec::new();
            for u in 0..4i32 {
                let ci = b.let_(Op::AddI32(Opnd::Var(vit), Opnd::I32(0)));
                let ci = b.bind_i32(ev(ci) * 4 + u);
                let (ch, ok) = chunk_of(b, ci, true);
                let off = b.bind_i32(ev(rowb) + (ev(ch) << 4));
                let frag = b.buffer_load_c(r_l, Some(Opnd::Val(off)), 0i32, 0, MemTy::B128, CachePolicy::NT);
                loaded.push((ch, ok, frag));
            }
            for (ch, ok, frag) in loaded {
                let x = bf16x8_to_f32(b, frag);
                for k in 0..8usize {
                    let idx = b.bind_i32((ev(ch) << 3) + k as i32);
                    let un = b.cmp(CmpPred::Uno, CmpTy::F32, x[k], x[k]);
                    let c1 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(un), a: Opnd::Val(idx), b: Opnd::I32(i32::MAX) });
                    let c2 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(ok), a: Opnd::Val(c1), b: Opnd::I32(i32::MAX) });
                    nmin = b.min_i32(nmin, c2);
                    // (the order of the raw logits: a positive temperature does not change it)
                    let xk = sel_f32(b, ok, x[k], neg);
                    let gt = b.cmp(CmpPred::Gt, CmpTy::F32, xk, bst);
                    bst = b.let_(Op::MaxF32(Opnd::Val(xk), Opnd::Val(bst)));
                    bix = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(gt), a: Opnd::Val(idx), b: Opnd::Val(bix) });
                }
            }
            b.set_var(vn, nmin);
            b.set_var(vb2, bst);
            b.set_var(vi2, bix);
            let nx = b.let_(Op::AddI32(Opnd::Var(vit), Opnd::I32(1)));
            b.set_var(vit, nx);
            (vn, vb2, vi2)
        });
        let nm = b.let_(Op::AddI32(Opnd::Var(st.0), Opnd::I32(0)));
        let nneg = b.bind_i32(ev(nm) * (-1));
        let nf = b.un(amdgpu_dsl::UnOp::CvtF32I32, nneg);
        let nred = block_reduce(b, &tl, RedOp::Max, nf, wave, lane, 4);
        let bst = b.let_(Op::AddF32(Opnd::Var(st.1), Opnd::F32(0.0)));
        let bix = b.let_(Op::AddI32(Opnd::Var(st.2), Opnd::I32(0)));
        let m2 = block_reduce(b, &tl, RedOp::Max, bst, wave, lane, 5);
        let at2 = b.cmp(CmpPred::Eq, CmpTy::F32, bst, m2);
        let ni2 = b.bind_i32(ev(bix) * (-1));
        let nf2 = b.un(amdgpu_dsl::UnOp::CvtF32I32, ni2);
        let cand2 = sel_f32(b, at2, nf2, big);
        let mn2 = block_reduce(b, &tl, RedOp::Max, cand2, wave, lane, 6);
        let nan_lim = b.c_f32(-0.5e9);
        let has_nan = b.cmp(CmpPred::Gt, CmpTy::F32, nred, nan_lim);
        let pick = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(has_nan), a: Opnd::Val(nred), b: Opnd::Val(mn2) });
        let pf = b.sub_f32(zero, pick);
        let pi = b.un(amdgpu_dsl::UnOp::CvtI32F32, pf);
        b.set_var(rv[0], pi);
    });
    let argmax = b.let_(Op::AddI32(Opnd::Var(rv[0]), Opnd::I32(0)));
    let result = if !sample {
        argmax
    } else {
        let l2e = b.c_f32(std::f32::consts::LOG2_E);
        // ---- top-k / top-p: the threshold as an order-preserving 16-bit KEY of the bf16 logit (no sort): a two-pass radix select (histogram of the high byte, then of the low byte
        // inside the selected bin), once on the element counts (top-k) and once on the exp mass (top-p); histograms in LDS (`ds_add_u32` / `ds_add_f32`)
        let thr: Option<ValueId> = if filtered {
            let top_p = b.let_(Op::KernargF32 { offset: 28 });
            let top_k = b.let_(Op::KernargI32 { offset: 32 });
            let (hist, scan_a, scan_b, resl) = (9728i32, 10768i32, 11808i32, 12848i32);
            let tid4 = b.bind_i32(ev(tid) << 2);
            let tcl = b.let_(Op::MinI32(Opnd::Val(tid), Opnd::I32(256)));     // threads >= 256 work on the dummy slot 256
            let tcl4 = b.bind_i32(ev(tcl) << 2);
            let zero_i = b.c_i32(0);
            // protocol versions (compile-time counters): a fresh HIST version per histogram build, a fresh RB / WT version per scan_find
            let ver = SelectVer::new();   // the histogram / scan-result versions (clear and scan_find bump them; the template L2 select)
            // the key of an f32 that holds a bf16 value: raw bits, flipped so that integer order = value order
            let key_of = |b: &mut FnBuilder, xf: ValueId| -> ValueId {
                let bits = b.bitcast_i32(xf);
                let raw = b.bind_i32(ev(bits).lshr(16));
                let sign = b.bind_i32(ev(raw) & 0x8000);
                let neg = b.cmp(CmpPred::Ne, CmpTy::I32, sign, 0);
                let flip = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(neg), a: Opnd::I32(0xffff), b: Opnd::I32(0x8000) });
                b.let_(Op::XorI32(Opnd::Val(raw), Opnd::Val(flip)))
            };
            // one histogram pass over the row: the elements with key >= kmin (and, `second`, with high byte == bsel); bins by the high byte or the low byte; weight 1 or exp(x - m)
            let hist_pass = |b: &mut FnBuilder, second: bool, kmin: ValueId, bsel: ValueId, weighted: bool| {
                b.loop_(&[(DType::I32, Opnd::I32(0))], |b, vv| {
                    let vit = vv[0];
                    let done = b.let_(Op::CmpGeI32(Opnd::Var(vit), Opnd::I32(c4)));
                    b.break_if(done);
                    let mut loaded = Vec::new();
                    for u in 0..4i32 {
                        let ci = b.let_(Op::AddI32(Opnd::Var(vit), Opnd::I32(0)));
                        let ci = b.bind_i32(ev(ci) * 4 + u);
                        let (ch, ok) = chunk_of(b, ci, true);
                        let off = b.bind_i32(ev(rowb) + (ev(ch) << 4));
                        let frag = b.buffer_load_c(r_l, Some(Opnd::Val(off)), 0i32, 0, MemTy::B128, CachePolicy::NT);
                        loaded.push((ok, frag));
                    }
                    // the elements that do not count go to a per-lane sink bin (256 + lane): 64 lanes on one address would serialise the LDS atomic
                    let dm = b.bind_i32(256 + (ev(tid) & 63));
                    for (ok, frag) in loaded {
                        let x = bf16x8_to_f32(b, frag);
                        for k in 0..8usize {
                            let key = key_of(b, x[k]);
                            let ge = b.cmp(CmpPred::Ge, CmpTy::I32, key, kmin);
                            let hi = b.bind_i32(ev(key).lshr(8));
                            let bin = if second { b.bind_i32(ev(key) & 255) } else { hi };
                            // the dummy bin (256) takes everything that does not count
                            let b1 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(ge), a: Opnd::Val(bin), b: Opnd::Val(dm) });
                            let b2 = if second {
                                let same = b.cmp(CmpPred::Eq, CmpTy::I32, hi, bsel);
                                b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(same), a: Opnd::Val(b1), b: Opnd::Val(dm) })
                            } else {
                                b1
                            };
                            let b3 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(ok), a: Opnd::Val(b2), b: Opnd::Val(dm) });
                            let addr = b.bind_i32((ev(b3) << 2) + hist);
                            if weighted {
                                let xs = match inv_t { Some(it) => b.mul_f32(x[k], it), None => x[k] };
                                let t = b.sub_f32(xs, m);
                                let u = b.mul_f32(t, l2e);
                                let e = b.exp2_f32(u);
                                tl.hist.at(&SlotIdx::new(0, ver.hist())).write(b, |b| b.atomic_lds(AtomicOp::AddF32, addr, e, false));
                            } else {
                                tl.hist.at(&SlotIdx::new(0, ver.hist())).write(b, |b| b.atomic_lds(AtomicOp::AddU32, addr, 1i32, false));
                            }
                        }
                    }
                    let nx = b.let_(Op::AddI32(Opnd::Var(vit), Opnd::I32(1)));
                    b.set_var(vit, nx);
                });
            };
            // the histogram clear and the descending cumulative scan (L2 template `select`, docs/l2-templates.md T9). `clamp_bin`: threads >= 256 own no bin, their index clamps to 0 so the read stays inside the HIST
            // tile; `norm_hit`: the redundant 0/1 normalisation of the hit flag this kernel always carried (kept: md5-neutral)
            let wt = resl + 32;                                     // 16 dwords: the wave totals
            let th = ScanThreads { tid, tcl, tcl4, wave, zero: zero_i };
            let desc = DescScan { hist: &tl.hist, wt: &tl.wt, rb: &tl.rb, hist_base: hist, wt_base: wt, res_base: resl, clamp_bin: true, norm_hit: true };
            let clear = |b: &mut FnBuilder| desc.clear(b, &th, &ver);
            let scan_find = |b: &mut FnBuilder, tgt: ValueId, float: bool| -> (ValueId, ValueId) { desc.scan_find(b, &th, &ver, tgt, float) };
            // the radix select: the largest key T (>= kmin) with weight(key >= T) >= tgt
            let select = |b: &mut FnBuilder, tgt: ValueId, float: bool, kmin: ValueId| -> ValueId {
                clear(b);
                hist_pass(b, false, kmin, zero_i, float);
                b.wait_lds(0);
                b.barrier();
                let (bin, bef) = scan_find(b, tgt, float);
                let tgt2 = if float {
                    let (bf, tf) = (b.bitcast_f32(bef), tgt);
                    b.sub_f32(tf, bf)
                } else {
                    b.bind_i32(ev(tgt) - ev(bef))
                };
                clear(b);
                hist_pass(b, true, kmin, bin, float);
                b.wait_lds(0);
                b.barrier();
                let (low, _b2) = scan_find(b, tgt2, float);
                let hi8 = b.bind_i32(ev(bin) << 8);
                let t = b.bind_i32(ev(hi8) + ev(low));
                b.bin(amdgpu_dsl::BinOp::MaxI32, t, kmin)
            };
            let k_on = b.let_(Op::CmpLtI32(Opnd::I32(0), Opnd::Val(top_k)));
            let (res_k, res_p) = (resl + 12, resl + 16);
            let ak = b.c_i32(res_k);
            let ap = b.c_i32(res_p);
            let (vk, vp) = (SlotIdx::new(0, 0), SlotIdx::new(0, 0));
            tl.rk.at(&vk).write(b, |b| b.store_lds(ak, zero_i, MemTy::B32, false));
            b.wait_lds(0);
            // top-k (counts): the largest key whose count(key >= T) >= k; off: key 0 keeps everything (a uniform `if`: nothing runs when the filter is off)
            b.if_(k_on, |b| {
                let k_tgt = b.bin(amdgpu_dsl::BinOp::MaxI32, top_k, 1i32);
                let tk = select(b, k_tgt, false, zero_i);
                tl.rk.at(&vk).write(b, |b| b.store_lds(ak, tk, MemTy::B32, false));
                b.wait_lds(0);
            });
            b.barrier();
            let thr_k = tl.rk.at(&vk).read(b, |b| b.load_lds(ak, MemTy::B32));
            b.wait_lds(0);
            tl.rp.at(&vp).write(b, |b| b.store_lds(ap, thr_k, MemTy::B32, false));
            b.wait_lds(0);
            // top-p (mass): over what top-k kept
            let one_c2 = b.c_f32(1.0);
            let p_on = b.cmp(CmpPred::Lt, CmpTy::F32, top_p, one_c2);
            b.if_(p_on, |b| {
                let r = b.loop_(&[(DType::F32, Opnd::F32(0.0)), (DType::I32, Opnd::I32(0))], |b, v3| {
                    let (vs, vit) = (v3[0], v3[1]);
                    let done = b.let_(Op::CmpGeI32(Opnd::Var(vit), Opnd::I32(c4)));
                    b.break_if(done);
                    let mut sm = b.let_(Op::AddF32(Opnd::Var(vs), Opnd::F32(0.0)));
                    let mut loaded = Vec::new();
                    for u in 0..4i32 {
                        let ci = b.let_(Op::AddI32(Opnd::Var(vit), Opnd::I32(0)));
                        let ci = b.bind_i32(ev(ci) * 4 + u);
                        let (ch, ok) = chunk_of(b, ci, true);
                        let off = b.bind_i32(ev(rowb) + (ev(ch) << 4));
                        let frag = b.buffer_load_c(r_l, Some(Opnd::Val(off)), 0i32, 0, MemTy::B128, CachePolicy::NT);
                        loaded.push((ok, frag));
                    }
                    for (ok, frag) in loaded {
                        let x = bf16x8_to_f32(b, frag);
                        for k in 0..8usize {
                            let key = key_of(b, x[k]);
                            let keep = b.cmp(CmpPred::Ge, CmpTy::I32, key, thr_k);
                            let xs = match inv_t { Some(it) => b.mul_f32(x[k], it), None => x[k] };
                            let t = b.sub_f32(xs, m);
                            let u = b.mul_f32(t, l2e);
                            let pe = b.exp2_f32(u);
                            let p1 = sel_f32(b, keep, pe, zero);
                            let p2 = sel_f32(b, ok, p1, zero);
                            sm = b.add_f32(sm, p2);
                        }
                    }
                    b.set_var(vs, sm);
                    let nx = b.let_(Op::AddI32(Opnd::Var(vit), Opnd::I32(1)));
                    b.set_var(vit, nx);
                    vs
                });
                let st = b.let_(Op::AddF32(Opnd::Var(r), Opnd::F32(0.0)));
                let sk = block_reduce(b, &tl, RedOp::Sum, st, wave, lane, 3);
                b.barrier();
                let target_p = b.mul_f32(top_p, sk);
                let tp = select(b, target_p, true, thr_k);
                tl.rp.at(&vp).write(b, |b| b.store_lds(ap, tp, MemTy::B32, false));
                b.wait_lds(0);
            });
            b.barrier();
            let thr_f = tl.rp.at(&vp).read(b, |b| b.load_lds(ap, MemTy::B32));
            b.wait_lds(0);
            Some(thr_f)
        } else {
            None
        };
        // ---- pass 2 (contiguous): the thread sum of exp(x - m)
        let st_v = b.loop_(&[(DType::F32, Opnd::F32(0.0)), (DType::I32, Opnd::I32(0))], |b, vars| {
            let (vs, vit) = (vars[0], vars[1]);
            let done = b.let_(Op::CmpGeI32(Opnd::Var(vit), Opnd::I32(c4)));
            b.break_if(done);
            let mut acc = b.let_(Op::AddF32(Opnd::Var(vs), Opnd::F32(0.0)));
            let mut loaded = Vec::new();
            for u in 0..4i32 {
                let ci = b.let_(Op::AddI32(Opnd::Var(vit), Opnd::I32(0)));
                let ci = b.bind_i32(ev(ci) * 4 + u);
                let (ch, ok) = chunk_of(b, ci, false);
                let off = b.bind_i32(ev(rowb) + (ev(ch) << 4));
                let frag = b.buffer_load_c(r_l, Some(Opnd::Val(off)), 0i32, 0, MemTy::B128, CachePolicy::NT);
                loaded.push((ok, frag));
            }
            for (ok, frag) in loaded {
                let mut x = bf16x8_to_f32(b, frag);
                let keys: Vec<ValueId> = if thr.is_some() { (0..8).map(|k| key_of2(b, x[k])).collect() } else { Vec::new() };
                for k in 0..8usize {
                    if let Some(it) = inv_t {
                        x[k] = b.mul_f32(x[k], it);
                    }
                    let t = b.sub_f32(x[k], m);
                    let u = b.mul_f32(t, l2e);
                    let p = b.exp2_f32(u);
                    let mut pm = sel_f32(b, ok, p, zero);
                    if let Some(th) = thr {
                        let keep = b.cmp(CmpPred::Ge, CmpTy::I32, keys[k], th);
                        pm = sel_f32(b, keep, pm, zero);
                    }
                    acc = b.add_f32(acc, pm);
                }
            }
            b.set_var(vs, acc);
            let nx = b.let_(Op::AddI32(Opnd::Var(vit), Opnd::I32(1)));
            b.set_var(vit, nx);
            vs
        });
        let st = b.let_(Op::AddF32(Opnd::Var(st_v), Opnd::F32(0.0)));
        // inclusive scan of the thread sums (Hillis-Steele in LDS)
        let tid4 = b.bind_i32(ev(tid) << 2);
        let a0 = b.bind_i32(ev(tid4) + sc0);
        let sti = b.bitcast_i32(st);
        tl.sc0.at(&SlotIdx::new(0, 0)).write(b, |b| b.store_lds(a0, sti, MemTy::B32, false));
        b.wait_lds(0);
        b.barrier();
        // (L2 template `scan`: Hillis-Steele ping-pong over SC0 / SC1)
        let hs = HsScan { s0: &tl.sc0, s1: &tl.sc1, base0: sc0, base1: sc1, n: T, elem: ScanElem::F32 };
        let sc = hs.steps(b, tid, tid4, Some(zero));
        let (incl_i, tot_i) = sc.incl_total(b, tid4, T - 1);
        b.wait_lds(0);
        let incl = b.bitcast_f32(incl_i);
        let total = b.bitcast_f32(tot_i);
        let excl = b.sub_f32(incl, st);
        // the caller's uniform number (clamped below 1) times the total
        let uo = b.bind_i32(ev(row) << 2);
        let r_u = { let n = b.bind_i32(ev(b_v) << 2); let n = b.read_first_lane(n); b.buffer_desc_dyn(p_u.unwrap(), n) };
        let uf = b.buffer_load_f32(r_u, uo, 0i32, 0);
        let one_m = b.c_f32(0.99999994);
        let uc = b.bin(amdgpu_dsl::BinOp::MinF32, uf, one_m);
        let target = b.mul_f32(uc, total);
        // ---- pass 3 (contiguous): the first element whose cumulative value reaches the target; -(index), so that a Max picks the lowest index
        let fnd = b.loop_(&[(DType::F32, Opnd::F32(-1.0e9)), (DType::F32, Opnd::F32(0.0)), (DType::I32, Opnd::I32(0))], |b, vars| {
            let (vf, va, vit) = (vars[0], vars[1], vars[2]);
            let done = b.let_(Op::CmpGeI32(Opnd::Var(vit), Opnd::I32(c4)));
            b.break_if(done);
            let mut found = b.let_(Op::AddF32(Opnd::Var(vf), Opnd::F32(0.0)));
            let ca = b.let_(Op::AddF32(Opnd::Var(va), Opnd::F32(0.0)));
            let mut acc = b.add_f32(ca, excl);
            let mut loaded = Vec::new();
            for u in 0..4i32 {
                let ci = b.let_(Op::AddI32(Opnd::Var(vit), Opnd::I32(0)));
                let ci = b.bind_i32(ev(ci) * 4 + u);
                let (ch, ok) = chunk_of(b, ci, false);
                let off = b.bind_i32(ev(rowb) + (ev(ch) << 4));
                let frag = b.buffer_load_c(r_l, Some(Opnd::Val(off)), 0i32, 0, MemTy::B128, CachePolicy::NT);
                loaded.push((ch, ok, frag));
            }
            for (ch, ok, frag) in loaded {
                let mut x = bf16x8_to_f32(b, frag);
                let keys: Vec<ValueId> = if thr.is_some() { (0..8).map(|k| key_of2(b, x[k])).collect() } else { Vec::new() };
                for k in 0..8usize {
                    if let Some(it) = inv_t {
                        x[k] = b.mul_f32(x[k], it);
                    }
                    let t = b.sub_f32(x[k], m);
                    let u = b.mul_f32(t, l2e);
                    let p = b.exp2_f32(u);
                    let mut pm = sel_f32(b, ok, p, zero);
                    let mut keep_c = None;
                    if let Some(th) = thr {
                        let keep = b.cmp(CmpPred::Ge, CmpTy::I32, keys[k], th);
                        pm = sel_f32(b, keep, pm, zero);
                        keep_c = Some(keep);
                    }
                    acc = b.add_f32(acc, pm);
                    let ge = b.cmp(CmpPred::Ge, CmpTy::F32, acc, target);
                    let idx_i = b.bind_i32(ev(ch) * (-8) - k as i32);
                    let nf = b.un(amdgpu_dsl::UnOp::CvtF32I32, idx_i);
                    let c1 = sel_f32(b, ge, nf, big);
                    let c1 = if let Some(kc) = keep_c { sel_f32(b, kc, c1, big) } else { c1 };
                    let cand_k = sel_f32(b, ok, c1, big);
                    found = b.max_f32(found, cand_k);
                }
            }
            let ncum = b.sub_f32(acc, excl);
            b.set_var(vf, found);
            b.set_var(va, ncum);
            let nx = b.let_(Op::AddI32(Opnd::Var(vit), Opnd::I32(1)));
            b.set_var(vit, nx);
            vf
        });
        let found_neg = b.let_(Op::AddF32(Opnd::Var(fnd), Opnd::F32(0.0)));
        let mn = block_reduce(b, &tl, RedOp::Max, found_neg, wave, lane, 2);
        // fallback (rounding: nothing reached the target): the argmax
        let half = b.c_f32(-0.5e9);
        let none = b.cmp(CmpPred::Lt, CmpTy::F32, mn, half);
        let pick_f = b.sub_f32(zero, mn);
        let pick = b.un(amdgpu_dsl::UnOp::CvtI32F32, pick_f);
        let s = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(none), a: Opnd::Val(argmax), b: Opnd::Val(pick) });
        // a row with a NaN or a +inf: the argmax (torch's softmax is NaN there and torch.multinomial rejects the row - undefined)
        b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(undef), a: Opnd::Val(argmax), b: Opnd::Val(s) })
    };
    let is0 = b.let_(Op::CmpLtI32(Opnd::Val(tid), Opnd::I32(1)));
    let oo = b.bind_i32(ev(row) << 2);
    let oob = b.c_i32(0x7fff_ff00);
    let o = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(is0), a: Opnd::Val(oo), b: Opnd::Val(oob) });
    let rf = b.bitcast_f32(result);
    b.buffer_store_f32(r_o, o, 0i32, 0, rf);
    fb.finish()
}

