//! MoE alignment / sorting (docs/op-coverage-memtemplates.md T5 + T7), the "oneshot" single-block kernel: a counting sort of the routed (token, slot) pairs by expert, each expert's group padded to a multiple of
//! `BM` (the grouped GEMM's M tile), in aiter's `moe_sorting` convention. One 1024-thread block; LDS histogram with `ds_add_u32`, LDS prefix scan (Hillis-Steele), positions from `ds_add_rtn_u32`.
//!
//! `moe_sorting_e<E>_k<K>_b<BM>`  (E experts 8..=512, K top-k 1..=16, BM in {16, 32, 64, 128}; M tokens at run time, M * K <= 2^22 elements -- the single block loops over them).
//! ABI: topk_ids @0 (i32 [M][K]; ids outside 0..E are ignored), topk_weights @8 (f32 [M][K]), sorted_token_ids @16 (u32 [max_padded]), sorted_weights @24 (f32 [max_padded]), sorted_expert_ids @32
//! (i32 [max_padded / BM]), num_valid_ids @40 (i32 [2]), tile_start @48 (i32 [E + 1]), M @56 (i32).  `max_padded = M * K + E * BM - K`.
//!
//! Outputs: `sorted_token_ids[p] = (slot << 24) | token` grouped by expert (ascending), each group padded with `(K << 24) | M`; `sorted_weights[p]` the weight (0 on padding); `sorted_expert_ids[j]` the expert of tile
//! j (E past the used tiles); `num_valid_ids = [padded_total, M]`; `tile_start[e]` = first tile of expert e, `tile_start[E]` = padded_total / BM. Order inside an expert's group = atomic arrival order (a multiset).

pub mod g1250;
pub mod mcta;
pub mod multi;
pub mod reduce;
pub mod sort2;

use amdgpu_dsl::{AtomicOp, CmpPred, CmpTy, CompileProfile, DType, Dpp, DppAluOp, DppCtrl, Ext, FnBuilder, Function, MemTy, Op, Opnd, ValueId};
use crate::lds_decl::tile_at;
use amdgpu_stage::templates::scan::{HsScan, ScanElem};
use amdgpu_tile::{ev, Layout, LdsPlan, SlotIdx};

pub fn by_name(name: &str) -> Option<Function> {
    let rest = name.strip_prefix("moe_sorting_e")?;
    let (e, rest) = rest.split_once("_k")?;
    let (k, bm) = rest.split_once("_b")?;
    let (e, k, bm): (i64, i64, i64) = (e.parse().ok()?, k.parse().ok()?, bm.parse().ok()?);
    ((8..=512).contains(&e) && (1..=16).contains(&k) && [16, 32, 64, 128].contains(&bm)).then(|| moe_sorting(name, e, k, bm))
}

const T: i32 = 1024; // threads

pub fn moe_sorting(name: &str, e: i64, k: i64, bm: i64) -> Function {
    moe_sorting_x(name, e, k, bm, true, false)
}

/// The gfx1250 form (`moe_sorting_g1250_e<E>_k<K>_b<BM>`, docs/g1250-moe-mhc.md): the same sort with the four LDS arrays placed by an `LdsPlan` (declared tiles `A`, `S0`, `S1`, `C`: no untracked LDS) on
/// the 32 wave32 of the 1024-thread block.
pub fn moe_sorting_plan(name: &str, e: i64, k: i64, bm: i64) -> Function {
    moe_sorting_x(name, e, k, bm, true, true)
}

/// TEST ONLY (`tests/lds_tracked.rs`): the single-block sort WITHOUT the barrier that publishes the exclusive-offset (cursor) words before the padding loop reads other threads' words - the race the tile
/// protocol found; `gpu-verify --strict` must reject it.
pub fn moe_sorting_unpublished(name: &str, e: i64, k: i64, bm: i64) -> Function {
    moe_sorting_x(name, e, k, bm, false, false)
}

fn moe_sorting_x(name: &str, e: i64, k: i64, bm: i64, publish_cursors: bool, lds_plan: bool) -> Function {
    let mut fb = FnBuilder::new(name, T as u32);
    fb.compile_profile(CompileProfile::Default);
    let b = &mut fb;
    for (i, nm) in ["topk_ids", "topk_weights", "sorted_token_ids", "sorted_weights", "sorted_expert_ids", "num_valid_ids", "tile_start"].iter().enumerate() {
        b.arg(nm, DType::Ptr, 8 * i as u32, 8);
    }
    b.arg("m", DType::I32, 56, 4);
    let mm = Ext::sym("M");
    b.sym_range("M", 1, 1 << 22);
    b.ka_is(56, mm.clone());
    b.grid_is(0, Ext::c(1));
    let maxp = mm.clone() * Ext::c(k) + Ext::c(e * bm - k);
    b.arg_tensor("topk_ids", mm.clone() * Ext::c(4 * k));
    b.arg_tensor("topk_weights", mm.clone() * Ext::c(4 * k));
    b.arg_tensor("sorted_token_ids", maxp.clone() * Ext::c(4));
    b.arg_tensor("sorted_weights", maxp.clone() * Ext::c(4));
    b.arg_tensor("sorted_expert_ids", maxp.ceil_div(bm) * Ext::c(4));
    b.arg_tensor("num_valid_ids", Ext::c(8));
    b.arg_tensor("tile_start", Ext::c(4 * (e + 1)));
    // LDS: A = counts / padded counts, S0 / S1 = scan ping-pong, C = cursors; 1024 dwords each (entries >= E stay 0, entry 1023 is the dummy target of masked atomics).
    // The gfx1250 form (`lds_plan`) scans with wave32 DPP instead of the ping-pong (docs/g1250-moe-mhc.md): S0 holds the inclusive padded counts, C the cursors, `WT` the 32 wave totals (no S1)
    // (the gfx1250 form: A and C hold 32 more dwords, 1024 + lane: the masked pairs of a wave add into 32 different words instead of 32-way into one)
    let (offa, offs0, offs1, offc) = if lds_plan { (0i32, 4224i32, 8192i32, 8320i32) } else { (0i32, 4096i32, 8192i32, 12288i32) };
    let offwt = 12544i32;
    // the arrays are declared tiles (every access is inside a protocol marker); versions: A 0 (zero + counts), S0 / S1 ping-pong (step j writes the other tile as version j + 1; the wave32 form: S0 version 0 =
    // the inclusive scan), C 0 (the exclusive offsets), C 1 (the scatter cursors)
    let (t_a, t_s0, t_s1, t_c, t_wt) = if lds_plan {
        let mut lds = LdsPlan::new();
        let t = [lds.tile("A", 4224, Layout::Linear), lds.tile("S0", 4096, Layout::Linear), lds.tile("C", 4224, Layout::Linear), lds.tile("WT", 128, Layout::Linear)];
        lds.commit(b);
        let [t_a, t_s0, t_c, t_wt] = t;
        assert_eq!((t_a.base, t_s0.base, t_c.base, t_wt.base), (offa as i64, offs0 as i64, offc as i64, offwt as i64));
        let t_s1 = t_s0.clone();
        (t_a, t_s0, t_s1, t_c, Some(t_wt))
    } else {
        b.lds(4 * 4 * 1024);
        (tile_at(b, "A", offa as i64, 4096), tile_at(b, "S0", offs0 as i64, 4096), tile_at(b, "S1", offs1 as i64, 4096), tile_at(b, "C", offc as i64, 4096), None)
    };
    let ptr: Vec<ValueId> = (0..7).map(|i| b.let_(Op::KernargPtr { offset: 8 * i })).collect();
    let m_v = b.let_(Op::KernargI32 { offset: 56 });
    let tid = b.let_(Op::WorkitemId);
    let n_el = b.bind_i32(ev(m_v) * k as i32);                              // routed pairs
    let maxp_v = b.bind_i32(ev(n_el) + (e * bm - k) as i32);
    let ntiles_max = b.bind_i32(ev(maxp_v).lshr(bm.trailing_zeros() as i32));
    let ntiles_max_el = maxp_v;   // (positions are < max_padded)
    let dsc = |b: &mut FnBuilder, p: ValueId, bytes: ValueId| { let v = b.read_first_lane(bytes); b.buffer_desc_dyn(p, v) };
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
    let oob = b.c_i32(0x7fff_ff00);
    let tid4 = b.bind_i32(ev(tid) << 2);
    let zero = b.c_i32(0);
    // 0. zero the counts (and the dummy slot)
    let a_cnt = b.bind_i32(ev(tid4) + offa);
    t_a.at(&SlotIdx::new(0, 0)).write(b, |b| b.store_lds(a_cnt, zero, MemTy::B32, false));
    b.wait_lds(0);
    b.barrier();
    // 1. count the routed pairs per expert
    let magic = ((1u64 << 32) + k as u64 - 1) / k as u64;                    // ceil(2^32 / K): floor(i * magic / 2^32) = i / K exactly for i < 2^28
    let unr = 4;                                                             // elements per thread per iteration
    let elems_per_iter = T * unr;
    let it_count = b.bind_i32((ev(n_el) + (elems_per_iter - 1)).lshr(10 + unr.trailing_zeros() as i32));    // ceil(n / (1024 * unr))
    // the masked pairs' per-lane dummy expert (gfx1250 form)
    let dummy = lds_plan.then(|| b.bind_i32(1024 + (ev(tid) & 31)));
    // the expert id of the loaded dword `f` of pair `i`: (expert id or the lane's dummy 1024 + lane when invalid, valid flag)
    let clamp_id = |b: &mut FnBuilder, i: ValueId, f: ValueId| -> (ValueId, ValueId) {
        let dm = dummy.expect("gfx1250 form");
        let inb = b.let_(Op::CmpLtI32(Opnd::Val(i), Opnd::Val(n_el)));
        let id0 = b.bitcast_i32(f);
        // clamp to 0..=1023 (the verifier needs the bound; ids outside 0..E are masked to the dummy slot below anyway)
        let id1 = b.let_(Op::MinI32(Opnd::Val(id0), Opnd::I32(1023)));
        let id = b.bin(amdgpu_dsl::BinOp::MaxI32, id1, 0i32);
        let ge = b.cmp(CmpPred::Ge, CmpTy::I32, id0, 0);
        let lt = b.cmp(CmpPred::Lt, CmpTy::I32, id0, e as i32);
        let v1 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(inb), a: Opnd::Val(id), b: Opnd::Val(dm) });
        let v2 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(ge), a: Opnd::Val(v1), b: Opnd::Val(dm) });
        let v3 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(lt), a: Opnd::Val(v2), b: Opnd::Val(dm) });
        (v3, inb)
    };
    let load_ids = |b: &mut FnBuilder, i: ValueId| -> (ValueId, ValueId) {
        // (expert id or 1023 when invalid, valid flag)
        let inb = b.let_(Op::CmpLtI32(Opnd::Val(i), Opnd::Val(n_el)));
        let off = b.bind_i32(ev(i) << 2);
        let f = b.buffer_load_f32(r_ids, off, 0i32, 0);
        let id0 = b.bitcast_i32(f);
        let id1 = b.let_(Op::MinI32(Opnd::Val(id0), Opnd::I32(1023)));
        let id = b.bin(amdgpu_dsl::BinOp::MaxI32, id1, 0i32);
        let ge = b.cmp(CmpPred::Ge, CmpTy::I32, id0, 0);
        let lt = b.cmp(CmpPred::Lt, CmpTy::I32, id0, e as i32);
        let v1 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(inb), a: Opnd::Val(id), b: Opnd::I32(1023) });
        let v2 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(ge), a: Opnd::Val(v1), b: Opnd::I32(1023) });
        let v3 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(lt), a: Opnd::Val(v2), b: Opnd::I32(1023) });
        (v3, inb)
    };
    b.loop_(&[(DType::I32, Opnd::I32(0))], |b, vars| {
        let it = vars[0];
        let done = b.let_(Op::CmpGeI32(Opnd::Var(it), Opnd::Val(it_count)));
        b.break_if(done);
        let base = b.let_(Op::MulI32(Opnd::Var(it), Opnd::I32(elems_per_iter)));
        let mut eids = Vec::new();
        if lds_plan {
            // the gfx1250 form issues the 4 id loads back to back (a global load is ~2 us: the per-pair load -> clamp -> load chain of the other form costs 4 latencies per iteration)
            let mut raw = Vec::new();
            for u in 0..unr {
                let i = b.bind_i32(ev(base) + ev(tid) + u * T);
                let off = b.bind_i32(ev(i) << 2);
                raw.push((i, b.buffer_load_f32(r_ids, off, 0i32, 0)));
            }
            for (i, f) in raw {
                eids.push(clamp_id(b, i, f).0);
            }
        } else {
            for u in 0..4 {
                let i = b.bind_i32(ev(base) + ev(tid) + u * T);
                eids.push(load_ids(b, i).0);
            }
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
    // 2. padded counts and their inclusive prefix scan (Hillis-Steele in LDS)
    let a_cnt2 = b.bind_i32(ev(tid4) + offa);
    let cnt = t_a.at(&SlotIdx::new(0, 0)).read(b, |b| b.load_lds(a_cnt2, MemTy::B32));
    b.wait_lds(0);
    let in_e = b.cmp(CmpPred::Lt, CmpTy::I32, tid, e as i32);
    let padded0 = b.bind_i32(((ev(cnt) + (bm - 1) as i32) >> (bm.trailing_zeros() as i32)) << (bm.trailing_zeros() as i32));
    let padded = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(in_e), a: Opnd::Val(padded0), b: Opnd::I32(0) });
    let (cur, ver, cur_t, incl, total) = if let Some(t_wt) = &t_wt {
        // the two-level wave32 inclusive scan of the padded counts: the 16-lane row scan (DPP row_shr 1 / 2 / 4 / 8), row 0's total into the lanes 16 .. 31, the 32 wave totals through the `WT` tile
        // (the experts are in the waves 0 .. 15; the others hold 0), ONE barrier, then every thread adds the totals of the waves below its own; a thread >= E gets the grand total (the search below
        // reads past the last expert). The inclusive values go to S0 and are published by the barrier ahead of the padding loop.
        let mut v = padded;
        for c in [DppCtrl::RowShr(1), DppCtrl::RowShr(2), DppCtrl::RowShr(4), DppCtrl::RowShr(8)] {
            v = b.dpp_alu(DppAluOp::AddU32, Dpp { ctrl: c, row_mask: 0xf, bank_mask: 0xf, bound_zero: true }, v, v, v);
        }
        let lane = b.bind_i32(ev(tid) & 31);
        let hi_row = b.cmp(CmpPred::Ge, CmpTy::I32, lane, 16);
        let tail = b.read_lane(v, 15);
        let sum = b.add_i32(v, tail);
        v = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(hi_row), a: Opnd::Val(sum), b: Opnd::Val(v) });
        let wtot = b.read_lane(v, 31);
        let wave = b.bind_i32(ev(tid).lshr(5));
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
        let a_s0 = b.bind_i32(ev(tid4) + offs0);
        t_s0.at(&SlotIdx::new(0, 0)).write(b, |b| b.store_lds(a_s0, incl, MemTy::B32, false));
        (offs0, 0, &t_s0, incl, grand)
    } else {
        let a_s0 = b.bind_i32(ev(tid4) + offs0);
        t_s0.at(&SlotIdx::new(0, 0)).write(b, |b| b.store_lds(a_s0, padded, MemTy::B32, false));
        b.wait_lds(0);
        b.barrier();
        // the inclusive scan over the experts (L2 template `scan`, Hillis-Steele ping-pong over the declared tiles S0 / S1; docs/l2-templates.md T9)
        let hs = HsScan { s0: &t_s0, s1: &t_s1, base0: offs0, base1: offs1, n: 512, elem: ScanElem::U32 };
        let sc = hs.steps(b, tid, tid4, None);
        let (cur, ver, cur_t) = (sc.base, sc.ver, sc.tile);
        let (incl, total) = sc.incl_total(b, tid4, e as i32 - 1);
        (cur, ver, cur_t, incl, total)
    };
    b.wait_lds(0);
    let off_e = b.bind_i32(ev(incl) - ev(padded));                                     // this expert's first padded position
    let a_c = b.bind_i32(ev(tid4) + offc);
    t_c.at(&SlotIdx::new(0, 0)).write(b, |b| b.store_lds(a_c, off_e, MemTy::B32, false));
    // outputs that need only the scan: tile_start, num_valid_ids
    let tile0 = b.bind_i32(ev(off_e).lshr(bm.trailing_zeros() as i32));
    let ts_off = b.bind_i32(ev(tid4));
    let ts_ok = b.cmp(CmpPred::Lt, CmpTy::I32, tid, e as i32);
    let ts_o = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(ts_ok), a: Opnd::Val(ts_off), b: Opnd::Val(oob) });
    let tile0_f = b.bitcast_f32(tile0);
    b.buffer_store_f32(r_ts, ts_o, 0i32, 0, tile0_f);
    let is_e = b.cmp(CmpPred::Eq, CmpTy::I32, tid, e as i32);
    let tot_tiles = b.bind_i32(ev(total).lshr(bm.trailing_zeros() as i32));
    let te_o = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(is_e), a: Opnd::I32(4 * e as i32), b: Opnd::Val(oob) });
    let tt_f = b.bitcast_f32(tot_tiles);
    b.buffer_store_f32(r_ts, te_o, 0i32, 0, tt_f);
    let is0 = b.cmp(CmpPred::Eq, CmpTy::I32, tid, 0);
    let nv_o = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(is0), a: Opnd::I32(0), b: Opnd::Val(oob) });
    let total_f = b.bitcast_f32(total);
    let m_f = b.bitcast_f32(m_v);
    b.buffer_store_f32(r_nv, nv_o, 0i32, 0, total_f);
    b.buffer_store_f32(r_nv, nv_o, 0i32, 4, m_f);
    // the padding loop below reads OTHER threads' cursor words (the expert of its slot): the exclusive offsets must be published first (a barrier the tile protocol demanded: without it
    // the cross-wave read was an unsynchronised race that only worked because the writer waves ran ahead)
    if publish_cursors {
        b.wait_lds(0);
        b.barrier();
    }
    // padding entries (positions off_e + cnt .. off_e + padded of every expert, < BM each): slot q = e * BM + s over all the threads, the loop bound is uniform
    let sent = b.bind_i32(((k as i32) << 24) + ev(m_v));
    let fzero = b.c_f32(0.0);
    let sent_f = b.bitcast_f32(sent);
    let bsh = bm.trailing_zeros() as i32;
    let pad_iters = ((e * bm) as i32 + T - 1) / T;
    if lds_plan {
        // the gfx1250 form: PU slots per thread and iteration, the 3 LDS reads of every slot issued before the single wait (the one-slot loop pays an LDS round trip per 1024 slots)
        const PU: i32 = 4;
        let pad_iters_p = (pad_iters + PU - 1) / PU;
        b.loop_(&[(DType::I32, Opnd::I32(0))], |b, vars| {
            let it = vars[0];
            let done = b.let_(Op::CmpGeI32(Opnd::Var(it), Opnd::I32(pad_iters_p)));
            b.break_if(done);
            let base = b.let_(Op::MulI32(Opnd::Var(it), Opnd::I32(PU * T)));
            let mut slots = Vec::new();
            for u in 0..PU {
                let q = b.bind_i32(ev(base) + ev(tid) + u * T);
                let ex = b.bind_i32(ev(q).lshr(bsh));
                let sl = b.bind_i32(ev(q) & (bm as i32 - 1));
                let exc1 = b.let_(Op::MinI32(Opnd::Val(ex), Opnd::I32(1023)));
                let exc = b.bin(amdgpu_dsl::BinOp::MaxI32, exc1, 0i32);
                let a_c = b.bind_i32((ev(exc) << 2) + offc);
                let a_n = b.bind_i32((ev(exc) << 2) + offa);
                let a_s = b.bind_i32((ev(exc) << 2) + cur);
                let oe = t_c.at(&SlotIdx::new(0, 0)).read(b, |b| b.load_lds(a_c, MemTy::B32));
                let ce = t_a.at(&SlotIdx::new(0, 0)).read(b, |b| b.load_lds(a_n, MemTy::B32));
                let ie = cur_t.at(&SlotIdx::new(0, ver)).read(b, |b| b.load_lds(a_s, MemTy::B32));
                slots.push((ex, sl, oe, ce, ie));
            }
            b.wait_lds(0);
            for (ex, sl, oe, ce, ie) in slots {
                // the expert's padded size = incl - off; pad slot s is real iff cnt + s < padded
                let pe = b.bind_i32(ev(ie) - ev(oe));
                let pos = b.bind_i32(ev(oe) + ev(ce) + ev(sl));
                let lim = b.bind_i32(ev(oe) + ev(pe));
                let in_e = b.cmp(CmpPred::Lt, CmpTy::I32, ex, e as i32);
                let in_p = b.cmp(CmpPred::Lt, CmpTy::I32, pos, lim);
                let o0 = b.bind_i32(ev(pos) << 2);
                let o1 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(in_e), a: Opnd::Val(o0), b: Opnd::Val(oob) });
                let o = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(in_p), a: Opnd::Val(o1), b: Opnd::Val(oob) });
                b.buffer_store_f32(r_sid, o, 0i32, 0, sent_f);
                b.buffer_store_f32(r_sw, o, 0i32, 0, fzero);
            }
            let nx = b.let_(Op::AddI32(Opnd::Var(it), Opnd::I32(1)));
            b.set_var(it, nx);
        });
    } else {
        b.loop_(&[(DType::I32, Opnd::I32(0))], |b, vars| {
            let it = vars[0];
            let done = b.let_(Op::CmpGeI32(Opnd::Var(it), Opnd::I32(pad_iters)));
            b.break_if(done);
            let q = b.let_(Op::MulI32(Opnd::Var(it), Opnd::I32(T)));
            let q = b.bind_i32(ev(q) + ev(tid));
            let ex = b.bind_i32(ev(q).lshr(bsh));
            let sl = b.bind_i32(ev(q) & (bm as i32 - 1));
            let exc1 = b.let_(Op::MinI32(Opnd::Val(ex), Opnd::I32(1023)));
            let exc = b.bin(amdgpu_dsl::BinOp::MaxI32, exc1, 0i32);
            let a_c = b.bind_i32((ev(exc) << 2) + offc);
            let a_n = b.bind_i32((ev(exc) << 2) + offa);
            let a_s = b.bind_i32((ev(exc) << 2) + cur);
            let oe = t_c.at(&SlotIdx::new(0, 0)).read(b, |b| b.load_lds(a_c, MemTy::B32));
            let ce = t_a.at(&SlotIdx::new(0, 0)).read(b, |b| b.load_lds(a_n, MemTy::B32));
            let ie = cur_t.at(&SlotIdx::new(0, ver)).read(b, |b| b.load_lds(a_s, MemTy::B32));
            b.wait_lds(0);
            // the expert's padded size = incl - off; pad slot s is real iff cnt + s < padded
            let pe = b.bind_i32(ev(ie) - ev(oe));
            let pos = b.bind_i32(ev(oe) + ev(ce) + ev(sl));
            let lim = b.bind_i32(ev(oe) + ev(pe));
            let in_e = b.cmp(CmpPred::Lt, CmpTy::I32, ex, e as i32);
            let in_p = b.cmp(CmpPred::Lt, CmpTy::I32, pos, lim);
            let o0 = b.bind_i32(ev(pos) << 2);
            let o1 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(in_e), a: Opnd::Val(o0), b: Opnd::Val(oob) });
            let o = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(in_p), a: Opnd::Val(o1), b: Opnd::Val(oob) });
            b.buffer_store_f32(r_sid, o, 0i32, 0, sent_f);
            b.buffer_store_f32(r_sw, o, 0i32, 0, fzero);
            let nx = b.let_(Op::AddI32(Opnd::Var(it), Opnd::I32(1)));
            b.set_var(it, nx);
        });
    }
    // tail: positions total .. max_padded, strided over the threads (the bound is uniform: total is the same in every thread)
    let span = b.bind_i32(ev(maxp_v) - ev(total));
    b.loop_(&[(DType::I32, Opnd::I32(0))], |b, vars| {
        let r = vars[0];
        let done = b.let_(Op::CmpGeI32(Opnd::Var(r), Opnd::Val(span)));
        b.break_if(done);
        let r0 = b.let_(Op::AddI32(Opnd::Var(r), Opnd::Val(tid)));
        let p = b.bind_i32(ev(total) + ev(r0));
        let ok = b.cmp(CmpPred::Lt, CmpTy::I32, p, ntiles_max_el);
        let o0 = b.bind_i32(ev(p) << 2);
        let o = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(ok), a: Opnd::Val(o0), b: Opnd::Val(oob) });
        b.buffer_store_f32(r_sid, o, 0i32, 0, sent_f);
        b.buffer_store_f32(r_sw, o, 0i32, 0, fzero);
        let nx = b.let_(Op::AddI32(Opnd::Var(r), Opnd::I32(T)));
        b.set_var(r, nx);
    });
    // sorted_expert_ids: tile j belongs to the number of experts whose inclusive padded end is <= j * BM (binary search in the scan), E past the used part
    b.loop_(&[(DType::I32, Opnd::I32(0))], |b, vars| {
        let r = vars[0];
        let done = b.let_(Op::CmpGeI32(Opnd::Var(r), Opnd::Val(ntiles_max)));
        b.break_if(done);
        let r0 = b.let_(Op::AddI32(Opnd::Var(r), Opnd::Val(tid)));
        let j = b.bind_i32(ev(r0));
        let x = b.bind_i32(ev(j) << bsh);
        let mut pos = b.c_i32(0);
        for step in [512, 256, 128, 64, 32, 16, 8, 4, 2, 1] {
            let cand = b.bind_i32(ev(pos) + step);
            let ca = b.bind_i32(((ev(cand) - 1) << 2) + cur);
            let v = cur_t.at(&SlotIdx::new(0, ver)).read(b, |b| b.load_lds(ca, MemTy::B32));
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
        let nx = b.let_(Op::AddI32(Opnd::Var(r), Opnd::I32(T)));
        b.set_var(r, nx);
    });
    b.wait_lds(0);
    b.barrier();
    // 3. scatter: the position of a pair = its expert's cursor, advanced atomically
    b.loop_(&[(DType::I32, Opnd::I32(0))], |b, vars| {
        let it = vars[0];
        let done = b.let_(Op::CmpGeI32(Opnd::Var(it), Opnd::Val(it_count)));
        b.break_if(done);
        let base = b.let_(Op::MulI32(Opnd::Var(it), Opnd::I32(elems_per_iter)));
        let mut items = Vec::new();
        if lds_plan {
            // the gfx1250 form: the 8 global loads (4 ids, 4 weights) are issued back to back, then the clamps and the cursor atomics
            let mut raw = Vec::new();
            for u in 0..unr {
                let i = b.bind_i32(ev(base) + ev(tid) + u * T);
                let off = b.bind_i32(ev(i) << 2);
                let f = b.buffer_load_f32(r_ids, off, 0i32, 0);
                let wf = b.buffer_load_f32(r_w, off, 0i32, 0);
                raw.push((i, f, wf));
            }
            for (i, f, wf) in raw {
                let (eid, inb) = clamp_id(b, i, f);
                let a = b.bind_i32((ev(eid) << 2) + offc);
                let pos = t_c.at(&SlotIdx::new(0, 1)).write(b, |b| b.atomic_lds(AtomicOp::AddU32, a, 1i32, true)).unwrap();
                items.push((i, eid, inb, wf, pos));
            }
        } else {
            for u in 0..4 {
                let i = b.bind_i32(ev(base) + ev(tid) + u * T);
                let (eid, inb) = load_ids(b, i);
                let wo = b.bind_i32(ev(i) << 2);
                let wf = b.buffer_load_f32(r_w, wo, 0i32, 0);
                let a = b.bind_i32((ev(eid) << 2) + offc);
                let pos = t_c.at(&SlotIdx::new(0, 1)).write(b, |b| b.atomic_lds(AtomicOp::AddU32, a, 1i32, true)).unwrap();
                items.push((i, eid, inb, wf, pos));
            }
        }
        b.wait_lds(0);
        for (i, eid, inb, wf, pos) in items {
            // token = i / K, slot = i - token * K
            let q = if k == 1 {
                i
            } else {
                let mg = b.c_i32(magic as u32 as i32);
                b.bin(amdgpu_dsl::BinOp::MulHiU32, i, mg)
            };
            let slot = b.bind_i32(ev(i) - ev(q) * k as i32);
            let packed = b.bind_i32((ev(slot) << 24) + ev(q));
            let valid = if lds_plan { b.cmp(CmpPred::Lt, CmpTy::I32, eid, 1024) } else { b.cmp(CmpPred::Ne, CmpTy::I32, eid, 1023) };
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

fn zero_plus(b: &mut FnBuilder, v: i32) -> ValueId {
    b.c_i32(v)
}