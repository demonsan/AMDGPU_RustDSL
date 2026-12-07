//! `moe_sorting_g1250_e<E>_k<K>_m<BM>_mcta[<N>]`: the single-launch MULTI-CTA route sort (docs/g1250-moe-mhc.md, section 8.6; opt-in, `dispatch::g1250_moe_sort_mcta_plan`).
//!
//! The one-CTA sort (`moe_sorting_g1250_*`) loops 1024 threads over all `M K` pairs and writes every sorted id, weight and padding slot itself (`M = 4096`: 24576 scattered stores from one CTA, ~45 us). Here
//! `N` co-resident CTAs (`N` a power of two, default 32, `N <= WGPs`) split the work of the SAME ABI:
//!
//! 1. CTA `c` counts the pairs `[c chunk, (c + 1) chunk)` (`chunk = ceil(M K / N)`) into an LDS histogram and publishes it as `ws_counts[c, e]` (device-scope `SC1` stores);
//! 2. `fence_release`, a workgroup barrier, ONE arrival barrier over the `N` CTAs (`xcta_arrive_wait`: ticket + generation target on a never-reset counter, bounded spin), a barrier, `fence_acquire`;
//! 3. every CTA reads the `N x E` counts (device-scope loads): `total[e] = sum_p counts[p, e]` (the padded prefix scan, identical in every CTA) and `before[e] = sum_{p < c} counts[p, e]`; the cursor of
//!    expert `e` in CTA `c` is `expert_base[e] + before[e]`, so the CTAs scatter their slices into disjoint contiguous ranges IN PARALLEL (LDS-atomic arrival order inside a CTA, the multiset order of the
//!    one-CTA sort);
//! 4. the padding sentinels (`(K << 24) | M`, weight 0), the tail slots, `sorted_expert_ids` are split over all `N 1024` threads; CTA 0 writes `tile_start` and `num_valid_ids`.
//!
//! ABI: the one-CTA sort's (topk_ids @0, topk_weights @8, sorted_token_ids @16, sorted_weights @24, sorted_expert_ids @32, num_valid_ids @40, tile_start @48, M @56) + `ws` @64 (u32 `[N, E]`, any contents) and
//! `ctr` @72 (u32 `[32]`, zeroed ONCE at allocation, NEVER reset: every launch adds exactly `N` to word 0). Launch contract: grid `N`, all `N` CTAs resident at once (`N <= WGPs`; a violation ends in the
//! bounded spin, a wrong result, not a hang); one launch at a time per `ctr`.

use amdgpu_dsl::{AtomicOp, CachePolicy, CmpPred, CmpTy, CompileProfile, DType, Dpp, DppAluOp, DppCtrl, Ext, FnBuilder, Function, MemTy, Op, Opnd};
use amdgpu_stage::g1250_moe::xcta_arrive_wait;
use amdgpu_tile::{ev, Layout, LdsPlan, SlotIdx};

use super::T;

const SC1: CachePolicy = CachePolicy { sc0: false, sc1: true, nt: false };

/// `moe_sorting_g1250_e<E>_k<K>_m<BM>_mcta[<N>]` (`E` 8 ..= 512, `K` 1 ..= 16, `BM` in {16, 32, 64, 128}, `N` in {2, 4, 8, 16, 32, 64, 128, 256}, default 32).
pub fn by_name(name: &str) -> Option<Function> {
    let rest = name.strip_prefix("moe_sorting_g1250_e")?;
    let (e, rest) = rest.split_once("_k")?;
    let (k, rest) = rest.split_once("_m")?;
    let (bm, rest) = rest.split_once("_mcta")?;
    let n: u32 = if rest.is_empty() { 32 } else { rest.parse().ok()? };
    let (e, k, bm): (i64, i64, i64) = (e.parse().ok()?, k.parse().ok()?, bm.parse().ok()?);
    ((8..=512).contains(&e) && (1..=16).contains(&k) && [16, 32, 64, 128].contains(&bm) && n.is_power_of_two() && (2..=256).contains(&n)).then(|| moe_sorting_mcta(name, e, k, bm, n))
}

pub fn moe_sorting_mcta(name: &str, e: i64, k: i64, bm: i64, nc: u32) -> Function {
    let mut fb = FnBuilder::new(name, T as u32);
    fb.compile_profile(CompileProfile::Default);
    let b = &mut fb;
    for (i, nm) in ["topk_ids", "topk_weights", "sorted_token_ids", "sorted_weights", "sorted_expert_ids", "num_valid_ids", "tile_start"].iter().enumerate() {
        b.arg(nm, DType::Ptr, 8 * i as u32, 8);
    }
    b.arg("m", DType::I32, 56, 4);
    b.arg("ws", DType::Ptr, 64, 8);
    b.arg("ctr", DType::Ptr, 72, 8);
    let mm = Ext::sym("M");
    b.sym_range("M", 1, 1 << 22);
    b.ka_is(56, mm.clone());
    b.grid_is(0, Ext::c(nc as i64));
    let maxp = mm.clone() * Ext::c(k) + Ext::c(e * bm - k);
    b.arg_tensor("topk_ids", mm.clone() * Ext::c(4 * k));
    b.arg_tensor("topk_weights", mm.clone() * Ext::c(4 * k));
    b.arg_tensor("sorted_token_ids", maxp.clone() * Ext::c(4));
    b.arg_tensor("sorted_weights", maxp.clone() * Ext::c(4));
    b.arg_tensor("sorted_expert_ids", maxp.ceil_div(bm) * Ext::c(4));
    b.arg_tensor("num_valid_ids", Ext::c(8));
    b.arg_tensor("tile_start", Ext::c(4 * (e + 1)));
    let ws_bytes = 4 * nc as i64 * e;
    b.arg_tensor("ws", Ext::c(ws_bytes));
    b.arg_tensor("ctr", Ext::c(128));
    b.buf_region("ws", "ws", Ext::c(0), Ext::c(ws_bytes));
    b.buf_trust("ws", "all N CTAs are co-resident (launch contract: N <= WGPs); every CTA publishes its per-expert counts with device-scope stores, a release, a ticket on a monotonically increasing counter and waits (bounded) for the whole generation before an acquire and device-scope loads");
    // LDS (declared tiles): A = the CTA's counts (+ 32 per-lane dummy words), S0 = the inclusive padded scan, C = the cursors (+ dummy words), WT = the 32 wave totals, NT = the total counts per expert
    let mut lds = LdsPlan::new();
    let t = [lds.tile("A", 4224, Layout::Linear), lds.tile("S0", 4096, Layout::Linear), lds.tile("C", 4224, Layout::Linear), lds.tile("WT", 128, Layout::Linear), lds.tile("NT", 4096, Layout::Linear)];
    lds.commit(b);
    let [t_a, t_s0, t_c, t_wt, t_n] = t;
    let (offa, offs0, offc, offwt, offn) = (t_a.base as i32, t_s0.base as i32, t_c.base as i32, t_wt.base as i32, t_n.base as i32);
    let ptr: Vec<_> = (0..7).map(|i| b.let_(Op::KernargPtr { offset: 8 * i })).collect();
    let p_ws = b.let_(Op::KernargPtr { offset: 64 });
    let p_ctr = b.let_(Op::KernargPtr { offset: 72 });
    let m_v = b.let_(Op::KernargI32 { offset: 56 });
    let tid = b.let_(Op::WorkitemId);
    let bx = b.let_(Op::WorkgroupIdX);
    let n_el = b.bind_i32(ev(m_v) * k as i32);
    let maxp_v = b.bind_i32(ev(n_el) + (e * bm - k) as i32);
    let bsh = bm.trailing_zeros() as i32;
    let ntiles_max = b.bind_i32(ev(maxp_v).lshr(bsh));
    let dsc = |b: &mut FnBuilder, p, bytes| {
        let v = b.read_first_lane(bytes);
        b.buffer_desc_dyn(p, v)
    };
    let sz_ids = b.bind_i32(ev(n_el) << 2);
    let r_ids = dsc(b, ptr[0], sz_ids);
    let r_w = dsc(b, ptr[1], sz_ids);
    let sz_maxp = b.bind_i32(ev(maxp_v) << 2);
    let r_sid = dsc(b, ptr[2], sz_maxp);
    let r_sw = dsc(b, ptr[3], sz_maxp);
    let sz_t = b.bind_i32(ev(ntiles_max) << 2);
    let r_eid = dsc(b, ptr[4], sz_t);
    let r_nv = b.buffer_desc(ptr[5], 8);
    let r_ts = b.buffer_desc(ptr[6], (4 * (e + 1)) as u32);
    let r_ws = b.buffer_desc(p_ws, ws_bytes as u32);
    let r_ctr = b.buffer_desc(p_ctr, 128);
    let oob = b.c_i32(0x7fff_ff00);
    let tid4 = b.bind_i32(ev(tid) << 2);
    let zero = b.c_i32(0);
    let lane = b.bind_i32(ev(tid) & 31);
    let wave_v = b.bind_i32(ev(tid).lshr(5));
    let wave = b.read_first_lane(wave_v);
    let is_c0 = b.cmp(CmpPred::Eq, CmpTy::I32, bx, 0);
    // the CTA's slice of the pairs: [i0, i1)
    let lg = nc.trailing_zeros() as i32;
    let chunk = b.bind_i32((ev(n_el) + (nc as i32 - 1)).lshr(lg));
    let i0 = b.let_(Op::MulI32(Opnd::Val(bx), Opnd::Val(chunk)));
    let i1a = b.bind_i32(ev(i0) + ev(chunk));
    let i1 = b.let_(Op::MinI32(Opnd::Val(i1a), Opnd::Val(n_el)));
    // 0. zero the counts
    let a_cnt = b.bind_i32(ev(tid4) + offa);
    t_a.at(&SlotIdx::new(0, 0)).write(b, |b| b.store_lds(a_cnt, zero, MemTy::B32, false));
    b.wait_lds(0);
    b.barrier();
    // 1. count the CTA's pairs
    let magic = ((1u64 << 32) + k as u64 - 1) / k as u64;
    let unr = 4;
    let elems_per_iter = T * unr;
    let it_count = b.bind_i32((ev(chunk) + (elems_per_iter - 1)).lshr(10 + unr.trailing_zeros() as i32));
    let dummy = b.bind_i32(1024 + (ev(tid) & 31));
    let clamp_id = |b: &mut FnBuilder, i, f| {
        let inb = b.let_(Op::CmpLtI32(Opnd::Val(i), Opnd::Val(i1)));
        let id0 = b.bitcast_i32(f);
        let id1 = b.let_(Op::MinI32(Opnd::Val(id0), Opnd::I32(1023)));
        let id = b.bin(amdgpu_dsl::BinOp::MaxI32, id1, 0i32);
        let ge = b.cmp(CmpPred::Ge, CmpTy::I32, id0, 0);
        let lt = b.cmp(CmpPred::Lt, CmpTy::I32, id0, e as i32);
        let v1 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(inb), a: Opnd::Val(id), b: Opnd::Val(dummy) });
        let v2 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(ge), a: Opnd::Val(v1), b: Opnd::Val(dummy) });
        let v3 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(lt), a: Opnd::Val(v2), b: Opnd::Val(dummy) });
        (v3, inb)
    };
    b.loop_(&[(DType::I32, Opnd::I32(0))], |b, vars| {
        let it = vars[0];
        let done = b.let_(Op::CmpGeI32(Opnd::Var(it), Opnd::Val(it_count)));
        b.break_if(done);
        let base = b.let_(Op::MulI32(Opnd::Var(it), Opnd::I32(elems_per_iter)));
        let mut raw = Vec::new();
        for u in 0..unr {
            let i = b.bind_i32(ev(i0) + ev(base) + ev(tid) + u * T);
            let off = b.bind_i32(ev(i) << 2);
            raw.push((i, b.buffer_load_f32(r_ids, off, 0i32, 0)));
        }
        let mut eids = Vec::new();
        for (i, f) in raw {
            eids.push(clamp_id(b, i, f).0);
        }
        for eid in eids {
            let a = b.bind_i32((ev(eid) << 2) + offa);
            t_a.at(&SlotIdx::new(0, 0)).write(b, |b| b.atomic_lds(AtomicOp::AddU32, a, 1i32, false));
        }
        let nx = b.let_(Op::AddI32(Opnd::Var(it), Opnd::I32(1)));
        b.set_var(it, nx);
    });
    b.wait_lds(0);
    b.barrier();
    // 2. publish the CTA's counts, the arrival barrier over the N CTAs
    let in_e = b.cmp(CmpPred::Lt, CmpTy::I32, tid, e as i32);
    let a_cnt2 = b.bind_i32(ev(tid4) + offa);
    let cnt_l = t_a.at(&SlotIdx::new(0, 0)).read(b, |b| b.load_lds(a_cnt2, MemTy::B32));
    b.wait_lds(0);
    let wso = b.bind_i32(((ev(bx) * e as i32) + ev(tid)) << 2);
    let wso = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(in_e), a: Opnd::Val(wso), b: Opnd::Val(oob) });
    b.buf_produce("ws", bx);
    b.buffer_store_c(r_ws, Some(Opnd::Val(wso)), 0i32, 0, cnt_l, MemTy::B32, false, SC1);
    b.tile_end();
    b.fence_release();
    b.barrier();
    xcta_arrive_wait(b, wave, lane, r_ctr, 0, nc);
    b.barrier();
    b.fence_acquire();
    // 3. the totals and this CTA's offset inside each expert: the N counts of the thread's expert (all loads in flight)
    let mut loads = Vec::new();
    b.buf_consume("ws", 0i32);
    for p in 0..nc as i32 {
        let o = b.bind_i32(ev(tid4) + p * 4 * e as i32);
        let o = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(in_e), a: Opnd::Val(o), b: Opnd::Val(oob) });
        loads.push(b.buffer_load_c(r_ws, Some(Opnd::Val(o)), 0i32, 0, MemTy::B32, SC1));
    }
    b.tile_end();
    let (mut tot, mut before) = (zero, zero);
    for (p, x) in loads.into_iter().enumerate() {
        tot = b.add_i32(tot, x);
        let below = b.cmp(CmpPred::Gt, CmpTy::I32, bx, p as i32);
        let with = b.add_i32(before, x);
        before = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(below), a: Opnd::Val(with), b: Opnd::Val(before) });
    }
    // 4. padded totals and their inclusive prefix scan (the wave32 DPP scan + the 32 wave totals through LDS, ONE barrier)
    let padded0 = b.bind_i32(((ev(tot) + (bm - 1) as i32) >> bsh) << bsh);
    let padded = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(in_e), a: Opnd::Val(padded0), b: Opnd::I32(0) });
    let mut v = padded;
    for c in [DppCtrl::RowShr(1), DppCtrl::RowShr(2), DppCtrl::RowShr(4), DppCtrl::RowShr(8)] {
        v = b.dpp_alu(DppAluOp::AddU32, Dpp { ctrl: c, row_mask: 0xf, bank_mask: 0xf, bound_zero: true }, v, v, v);
    }
    let hi_row = b.cmp(CmpPred::Ge, CmpTy::I32, lane, 16);
    let tail = b.read_lane(v, 15);
    let sum = b.add_i32(v, tail);
    v = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(hi_row), a: Opnd::Val(sum), b: Opnd::Val(v) });
    let wtot = b.read_lane(v, 31);
    let a_wt = b.bind_i32((ev(wave) << 2) + offwt);
    t_wt.at(&SlotIdx::new(0, 0)).write(b, |b| b.store_lds(a_wt, wtot, MemTy::B32, false));
    b.wait_lds(0);
    b.barrier();
    let mut tots = Vec::new();
    for q in 0..4i32 {
        let a = b.c_i32(offwt + 16 * q);
        let f = t_wt.at(&SlotIdx::new(0, 0)).read(b, |b| b.load_lds(a, MemTy::B128));
        for d in 0..4u8 {
            tots.push(b.frag4_lane(Opnd::Val(f), d));
        }
    }
    b.wait_lds(0);
    let mut pre = b.c_i32(0);
    let mut grand = b.c_i32(0);
    for (j, &tj) in tots.iter().enumerate() {
        let below = b.cmp(CmpPred::Gt, CmpTy::I32, wave, j as i32);
        let with = b.add_i32(pre, tj);
        pre = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(below), a: Opnd::Val(with), b: Opnd::Val(pre) });
        grand = b.add_i32(grand, tj);
    }
    let incl = b.add_i32(v, pre);
    let total = grand;
    let a_s0 = b.bind_i32(ev(tid4) + offs0);
    t_s0.at(&SlotIdx::new(0, 0)).write(b, |b| b.store_lds(a_s0, incl, MemTy::B32, false));
    b.wait_lds(0);
    // the cursor of this CTA's slice of the thread's expert and the expert's total count
    let off_e = b.bind_i32(ev(incl) - ev(padded));
    let cursor = b.bind_i32(ev(off_e) + ev(before));
    let a_c = b.bind_i32(ev(tid4) + offc);
    t_c.at(&SlotIdx::new(0, 0)).write(b, |b| b.store_lds(a_c, cursor, MemTy::B32, false));
    let a_n = b.bind_i32(ev(tid4) + offn);
    t_n.at(&SlotIdx::new(0, 0)).write(b, |b| b.store_lds(a_n, tot, MemTy::B32, false));
    // CTA 0 writes tile_start and num_valid_ids
    let tile0 = b.bind_i32(ev(off_e).lshr(bsh));
    let ts_ok = b.cmp(CmpPred::Lt, CmpTy::I32, tid, e as i32);
    let ts_o = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(ts_ok), a: Opnd::Val(tid4), b: Opnd::Val(oob) });
    let ts_o = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(is_c0), a: Opnd::Val(ts_o), b: Opnd::Val(oob) });
    let tile0_f = b.bitcast_f32(tile0);
    b.buffer_store_f32(r_ts, ts_o, 0i32, 0, tile0_f);
    let is_e = b.cmp(CmpPred::Eq, CmpTy::I32, tid, e as i32);
    let tot_tiles = b.bind_i32(ev(total).lshr(bsh));
    let te_o = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(is_e), a: Opnd::I32(4 * e as i32), b: Opnd::Val(oob) });
    let te_o = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(is_c0), a: Opnd::Val(te_o), b: Opnd::Val(oob) });
    let tt_f = b.bitcast_f32(tot_tiles);
    b.buffer_store_f32(r_ts, te_o, 0i32, 0, tt_f);
    let is0 = b.cmp(CmpPred::Eq, CmpTy::I32, tid, 0);
    let nv_o = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(is0), a: Opnd::I32(0), b: Opnd::Val(oob) });
    let nv_o = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(is_c0), a: Opnd::Val(nv_o), b: Opnd::Val(oob) });
    let total_f = b.bitcast_f32(total);
    let m_f = b.bitcast_f32(m_v);
    b.buffer_store_f32(r_nv, nv_o, 0i32, 0, total_f);
    b.buffer_store_f32(r_nv, nv_o, 0i32, 4, m_f);
    // the padding loop reads other threads' words (the expert of its slot): publish S0, NT and C
    b.wait_lds(0);
    b.barrier();
    // 5. padding entries: the slots q = expert * BM + s over all N 1024 threads (every CTA holds the same scan: no cross-CTA traffic)
    let gid = b.bind_i32((ev(bx) << 10) + ev(tid));
    let stride = nc as i32 * T;
    let sent = b.bind_i32(((k as i32) << 24) + ev(m_v));
    let fzero = b.c_f32(0.0);
    let sent_f = b.bitcast_f32(sent);
    let pad_iters = ((e * bm) as i32 + stride - 1) / stride;
    b.loop_(&[(DType::I32, Opnd::I32(0))], |b, vars| {
        let it = vars[0];
        let done = b.let_(Op::CmpGeI32(Opnd::Var(it), Opnd::I32(pad_iters)));
        b.break_if(done);
        let q0 = b.let_(Op::MulI32(Opnd::Var(it), Opnd::I32(stride)));
        let q = b.bind_i32(ev(q0) + ev(gid));
        let ex = b.bind_i32(ev(q).lshr(bsh));
        let sl = b.bind_i32(ev(q) & (bm as i32 - 1));
        let exc1 = b.let_(Op::MinI32(Opnd::Val(ex), Opnd::I32(1023)));
        let exc = b.bin(amdgpu_dsl::BinOp::MaxI32, exc1, 0i32);
        let a_n = b.bind_i32((ev(exc) << 2) + offn);
        let a_s = b.bind_i32((ev(exc) << 2) + offs0);
        let ce = t_n.at(&SlotIdx::new(0, 0)).read(b, |b| b.load_lds(a_n, MemTy::B32));
        let ie = t_s0.at(&SlotIdx::new(0, 0)).read(b, |b| b.load_lds(a_s, MemTy::B32));
        b.wait_lds(0);
        // pad slot s of an expert is real iff cnt + s < padded; its position = expert start + cnt + s
        let pe = b.bind_i32(((ev(ce) + (bm - 1) as i32) >> bsh) << bsh);
        let oe = b.bind_i32(ev(ie) - ev(pe));
        let cs = b.bind_i32(ev(ce) + ev(sl));
        let pos = b.bind_i32(ev(oe) + ev(cs));
        let in_ex = b.cmp(CmpPred::Lt, CmpTy::I32, ex, e as i32);
        let in_p = b.cmp(CmpPred::Lt, CmpTy::I32, cs, pe);
        let o0 = b.bind_i32(ev(pos) << 2);
        let o1 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(in_ex), a: Opnd::Val(o0), b: Opnd::Val(oob) });
        let o = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(in_p), a: Opnd::Val(o1), b: Opnd::Val(oob) });
        b.buffer_store_f32(r_sid, o, 0i32, 0, sent_f);
        b.buffer_store_f32(r_sw, o, 0i32, 0, fzero);
        let nx = b.let_(Op::AddI32(Opnd::Var(it), Opnd::I32(1)));
        b.set_var(it, nx);
    });
    // tail: positions total .. max_padded over the N 1024 threads
    let span = b.bind_i32(ev(maxp_v) - ev(total));
    b.loop_(&[(DType::I32, Opnd::I32(0))], |b, vars| {
        let r = vars[0];
        let done = b.let_(Op::CmpGeI32(Opnd::Var(r), Opnd::Val(span)));
        b.break_if(done);
        let r0 = b.let_(Op::AddI32(Opnd::Var(r), Opnd::Val(gid)));
        let p = b.bind_i32(ev(total) + ev(r0));
        let ok = b.cmp(CmpPred::Lt, CmpTy::I32, p, maxp_v);
        let o0 = b.bind_i32(ev(p) << 2);
        let o = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(ok), a: Opnd::Val(o0), b: Opnd::Val(oob) });
        b.buffer_store_f32(r_sid, o, 0i32, 0, sent_f);
        b.buffer_store_f32(r_sw, o, 0i32, 0, fzero);
        let nx = b.let_(Op::AddI32(Opnd::Var(r), Opnd::I32(stride)));
        b.set_var(r, nx);
    });
    // sorted_expert_ids: tile j belongs to the number of experts whose inclusive padded end is <= j BM (binary search in the scan), E past the used part
    b.loop_(&[(DType::I32, Opnd::I32(0))], |b, vars| {
        let r = vars[0];
        let done = b.let_(Op::CmpGeI32(Opnd::Var(r), Opnd::Val(ntiles_max)));
        b.break_if(done);
        let j = b.let_(Op::AddI32(Opnd::Var(r), Opnd::Val(gid)));
        let x = b.bind_i32(ev(j) << bsh);
        let mut pos = b.c_i32(0);
        for step in [512, 256, 128, 64, 32, 16, 8, 4, 2, 1] {
            let cand = b.bind_i32(ev(pos) + step);
            let ca = b.bind_i32(((ev(cand) - 1) << 2) + offs0);
            let v = t_s0.at(&SlotIdx::new(0, 0)).read(b, |b| b.load_lds(ca, MemTy::B32));
            b.wait_lds(0);
            let le = b.cmp(CmpPred::Le, CmpTy::I32, v, x);
            pos = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(le), a: Opnd::Val(cand), b: Opnd::Val(pos) });
        }
        let ex = b.let_(Op::MinI32(Opnd::Val(pos), Opnd::I32(e as i32)));
        let ex_f = b.bitcast_f32(ex);
        let ok = b.cmp(CmpPred::Lt, CmpTy::I32, j, ntiles_max);
        let o0 = b.bind_i32(ev(j) << 2);
        let o = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(ok), a: Opnd::Val(o0), b: Opnd::Val(oob) });
        b.buffer_store_f32(r_eid, o, 0i32, 0, ex_f);
        let nx = b.let_(Op::AddI32(Opnd::Var(r), Opnd::I32(stride)));
        b.set_var(r, nx);
    });
    b.wait_lds(0);
    b.barrier();
    // 6. scatter the CTA's pairs: the position of a pair = its expert's cursor (expert start + the counts of the CTAs below + the arrival order inside this CTA)
    b.loop_(&[(DType::I32, Opnd::I32(0))], |b, vars| {
        let it = vars[0];
        let done = b.let_(Op::CmpGeI32(Opnd::Var(it), Opnd::Val(it_count)));
        b.break_if(done);
        let base = b.let_(Op::MulI32(Opnd::Var(it), Opnd::I32(elems_per_iter)));
        let mut raw = Vec::new();
        for u in 0..unr {
            let i = b.bind_i32(ev(i0) + ev(base) + ev(tid) + u * T);
            let off = b.bind_i32(ev(i) << 2);
            let f = b.buffer_load_f32(r_ids, off, 0i32, 0);
            let wf = b.buffer_load_f32(r_w, off, 0i32, 0);
            raw.push((i, f, wf));
        }
        let mut items = Vec::new();
        for (i, f, wf) in raw {
            let (eid, inb) = clamp_id(b, i, f);
            let a = b.bind_i32((ev(eid) << 2) + offc);
            let pos = t_c.at(&SlotIdx::new(0, 1)).write(b, |b| b.atomic_lds(AtomicOp::AddU32, a, 1i32, true)).unwrap();
            items.push((i, eid, inb, wf, pos));
        }
        b.wait_lds(0);
        for (i, eid, inb, wf, pos) in items {
            let q = if k == 1 {
                i
            } else {
                let mg = b.c_i32(magic as u32 as i32);
                b.bin(amdgpu_dsl::BinOp::MulHiU32, i, mg)
            };
            let slot = b.bind_i32(ev(i) - ev(q) * k as i32);
            let packed = b.bind_i32((ev(slot) << 24) + ev(q));
            let valid = b.cmp(CmpPred::Lt, CmpTy::I32, eid, 1024);
            let o0 = b.bind_i32(ev(pos) << 2);
            let o1 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(valid), a: Opnd::Val(o0), b: Opnd::Val(oob) });
            let o = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(inb), a: Opnd::Val(o1), b: Opnd::Val(oob) });
            let pf = b.bitcast_f32(packed);
            b.buffer_store_f32(r_sid, o, 0i32, 0, pf);
            b.buffer_store_f32(r_sw, o, 0i32, 0, wf);
        }
        let nx = b.let_(Op::AddI32(Opnd::Var(it), Opnd::I32(1)));
        b.set_var(it, nx);
    });
    fb.finish()
}
