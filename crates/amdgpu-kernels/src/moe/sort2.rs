//! `moe_sorting_g1250_e<E>_k<K>_m<BM>_x<N>`: the single-launch, NO-EXCHANGE multi-CTA route sort (docs/g1250-moe-mhc.md, section 8.6; the default of `dispatch::g1250_moe_sort_x_plan`).
//!
//! The one-CTA sort (`moe_sorting_g1250_*_b<BM>`) loops 1024 threads over all `M K` pairs and writes every sorted id, weight and padding slot itself (`M = 4096`: 24576 scattered stores of one CTA, 46 us), and
//! the co-resident multi-CTA form ([`super::mcta`]) needs a device-scope arrival rendezvous with L2 write-back / invalidate fences (12 / 22 us). Here `N` independent CTAs (`N` a power of two, 1 ..= 256, any
//! number: nothing waits for another CTA, so there is no spin, no fence, no co-residency hazard, and a busy GPU only delays CTAs, never stalls them) split the WRITES of the one-CTA sort and REPEAT its cheap
//! part: every CTA counts ALL `M K` pairs into an LDS histogram (`TOT[e]`) and, in the same pass, the pairs before its own slice (`BEF[e]`, the slice being `[c chunk, (c + 1) chunk)`, `chunk = ceil(M K / N)`).
//! From the two histograms every CTA derives, with no exchange, the padded prefix scan (identical in every CTA) and the cursor of ITS slice in every expert (`expert start + BEF[e]`), then
//!
//! 1. scatters its slice of pairs (LDS-atomic arrival order inside the CTA: the multiset order of the one-CTA sort), its ids / weights loaded BEFORE the counting so they are in flight during it;
//! 2. writes the padding sentinels (`(K << 24) | M`, weight 0): the slot `q = expert * BM + s` over all `N 1024` threads (coalesced), the tail slots `total .. max_padded`, the unused tiles of
//!    `sorted_expert_ids` (`E`) and the live ones (the lane of expert `e` writes its `padded / BM` tiles, the CTAs splitting them round robin); CTA 0 writes `tile_start` and `num_valid_ids`.
//!
//! The slice scatter and the padding stores of different CTAs touch disjoint slots (a slot is either one expert's live pair or its padding). ABI: the one-CTA sort's (topk_ids @0, topk_weights @8,
//! sorted_token_ids @16, sorted_weights @24, sorted_expert_ids @32, num_valid_ids @40, tile_start @48, M @56); launch contract: grid `N`, 1024 threads.

use amdgpu_dsl::{AtomicOp, CachePolicy, CmpPred, CmpTy, CompileProfile, DType, Dpp, DppAluOp, DppCtrl, Ext, FnBuilder, Function, MemTy, Op, Opnd};
use amdgpu_stage::g1250_rows::*;
use amdgpu_stage::stage::compose;
use amdgpu_tile::mx::{MxDtype, ScaleLayout};
use amdgpu_tile::tileop::wave_allreduce_w;
use amdgpu_tile::{ev, Layout, LdsPlan, SlotIdx};

use super::T;
use crate::rows::g1250::{desc_rows, q_row_bytes};

/// The quantizing scatter fused into the route sort (`moe_sort_quant_scatter_g1250_e<E>_k<K>_m<BM>_x<N>_{mxfp8,mxfp4}_d<D>[_ssh][_w<W>]`, [`moe_sort_quant_scatter`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FusedQs {
    pub dtype: MxDtype,
    pub d: u32,
    /// the E8M0 scales in the K-shuffled layout of the `_ssh` grouped GEMMs
    pub ssh: bool,
    /// waves per quantized row (2 | 4 | 8: a CTA of 32 waves quantizes `32 / w` rows per round)
    pub w: u32,
}

/// Pairs per CTA the fused kernel keeps the sorted slot of in LDS (`POS`): `M K <= FQ_CHUNK N`.
pub const FQ_CHUNK: i64 = 1024;

/// `moe_sort_quant_scatter_g1250_e<E>_k<K>_m<BM>_x<N>_{mxfp8,mxfp4}_d<D>[_ssh][_w<W>][_idx]` (`W` default 4).
pub fn fused_by_name(name: &str) -> Option<Function> {
    let rest = name.strip_prefix("moe_sort_quant_scatter_g1250_e")?;
    let (rest, emit_idx) = match rest.strip_suffix("_idx") {
        Some(r) => (r, true),
        None => (rest, false),
    };
    let (e, rest) = rest.split_once("_k")?;
    let (k, rest) = rest.split_once("_m")?;
    let (bm, rest) = rest.split_once("_x")?;
    let (n, rest) = rest.split_once('_')?;
    let (t, rest) = rest.split_once("_d")?;
    let dtype = match t {
        "mxfp8" => MxDtype::Fp8E4m3,
        "mxfp4" => MxDtype::Fp4E2m1,
        _ => return None,
    };
    let (rest, w) = match rest.rsplit_once("_w") {
        Some((r, n)) if matches!(n, "2" | "4" | "8") => (r, n.parse::<u32>().ok()?),
        _ => (rest, 4),
    };
    let (rest, ssh) = match rest.strip_suffix("_ssh") {
        Some(r) => (r, true),
        None => (rest, false),
    };
    let d: u32 = rest.parse().ok()?;
    let (e, k, bm, n): (i64, i64, i64, u32) = (e.parse().ok()?, k.parse().ok()?, bm.parse().ok()?, n.parse().ok()?);
    if !((8..=512).contains(&e)
        && (1..=16).contains(&k)
        && [16, 32, 64, 128].contains(&bm)
        && n.is_power_of_two()
        && (1..=256).contains(&n)
        && d % 256 == 0
        && (256..=32768).contains(&d))
    {
        return None;
    }
    let qrow = q_row_bytes(dtype, d).max((d / 32) as i64).max(4);
    let pad = e * bm - k + if ssh { 31 } else { 0 };
    (crate::rows::g1250::mmax_for(qrow) >= pad + k).then(|| build_sort(name, e, k, bm, n, Some(FusedQs { dtype, d, ssh, w }), emit_idx))
}

type V = amdgpu_dsl::ValueId;

/// The values of the fused quantizing scatter shared by its rounds.
struct FusedCtx {
    cx: RowCtx,
    cfg: MxCfg,
    r_x: V,
    dst: MxDst,
    /// the wave's row inside a round (wave-uniform)
    rj: V,
    /// rows per round
    rpr: i32,
    d: u32,
}

/// `moe_sorting_g1250_e<E>_k<K>_m<BM>_x<N>[_idx]` (`E` 8 ..= 512, `K` 1 ..= 16, `BM` in {16, 32, 64, 128}, `N` in {1, 2, 4, ..., 256}).
pub fn by_name(name: &str) -> Option<Function> {
    let rest = name.strip_prefix("moe_sorting_g1250_e")?;
    let (rest, emit_idx) = match rest.strip_suffix("_idx") {
        Some(r) => (r, true),
        None => (rest, false),
    };
    let (e, rest) = rest.split_once("_k")?;
    let (k, rest) = rest.split_once("_m")?;
    let (bm, n) = rest.split_once("_x")?;
    let (e, k, bm, n): (i64, i64, i64, u32) = (e.parse().ok()?, k.parse().ok()?, bm.parse().ok()?, n.parse().ok()?);
    ((8..=512).contains(&e) && (1..=16).contains(&k) && [16, 32, 64, 128].contains(&bm) && n.is_power_of_two() && (1..=256).contains(&n)).then(|| build_sort(name, e, k, bm, n, None, emit_idx))
}

pub fn moe_sorting_x(name: &str, e: i64, k: i64, bm: i64, nc: u32) -> Function {
    build_sort(name, e, k, bm, nc, None, false)
}

/// The route sort `_x<N>` with the MX quantizing scatter of the sorted activations fused in (docs/g1250-moe-mhc.md 8.11): the scatter of this CTA's slice already knows the slot (`pos`) of each of its pairs; the CTA keeps them in an LDS table
/// (`POS`), every wave quantizes the activation row of the TOKEN of a pair (`pair / K`: known before the sort starts, so the rows of the first round are loaded ahead of the counting) and writes it to the pair's slot of
/// `sorted_x` / `sorted_scale`: the `moe_quant_scatter_g1250_*_np` kernel's job (padding slots are not written), minus its launch and the sort's tail. ABI: the sort's + x @64 (bf16 `[M, D]`), sorted_x @72, sorted_scale @80.
pub fn moe_sort_quant_scatter(name: &str, e: i64, k: i64, bm: i64, nc: u32, fq: FusedQs) -> Function {
    build_sort(name, e, k, bm, nc, Some(fq), false)
}

fn build_sort(name: &str, e: i64, k: i64, bm: i64, nc: u32, fq: Option<FusedQs>, emit_idx: bool) -> Function {
    let mut fb = FnBuilder::new(name, T as u32);
    fb.compile_profile(CompileProfile::Default);
    let b = &mut fb;
    for (i, nm) in ["topk_ids", "topk_weights", "sorted_token_ids", "sorted_weights", "sorted_expert_ids", "num_valid_ids", "tile_start"].iter().enumerate() {
        b.arg(nm, DType::Ptr, 8 * i as u32, 8);
    }
    b.arg("m", DType::I32, 56, 4);
    let mm = Ext::sym("M");
    let off_t2p = if let Some(fq) = &fq {
        for (i, nm) in ["x", "sorted_x", "sorted_scale"].iter().enumerate() {
            b.arg(nm, DType::Ptr, 64 + 8 * i as u32, 8);
        }
        let qrow = q_row_bytes(fq.dtype, fq.d).max((fq.d / 32) as i64).max(4);
        let x_cap = crate::rows::g1250::mmax_for(2 * fq.d as i64);
        let pad = e * bm - k + if fq.ssh { 31 } else { 0 };
        let maxp_cap = crate::rows::g1250::mmax_for(qrow).saturating_sub(pad) / k;
        b.sym_range("M", 1, (FQ_CHUNK * nc as i64 / k).min(x_cap).min(maxp_cap).min(1 << 22).max(1));
        88u32
    } else {
        b.sym_range("M", 1, 1 << 22);
        64u32
    };
    if emit_idx {
        b.arg("tok_to_pos", DType::Ptr, off_t2p, 8);
    }
    b.ka_is(56, mm.clone());
    b.grid_is(0, Ext::c(nc as i64));
    let maxp = mm.clone() * Ext::c(k) + Ext::c(e * bm - k);
    b.arg_tensor("topk_ids", mm.clone() * Ext::c(4 * k));
    b.arg_tensor("topk_weights", mm.clone() * Ext::c(4 * k));
    b.arg_tensor("sorted_token_ids", maxp.clone() * Ext::c(4));
    b.arg_tensor("sorted_weights", maxp.clone() * Ext::c(4));
    b.arg_tensor("sorted_expert_ids", maxp.clone().ceil_div(bm) * Ext::c(4));
    b.arg_tensor("num_valid_ids", Ext::c(8));
    b.arg_tensor("tile_start", Ext::c(4 * (e + 1)));
    if let Some(fq) = &fq {
        let qrow = q_row_bytes(fq.dtype, fq.d);
        let s_ext = if fq.ssh { maxp.clone().ceil_div(32) * Ext::c(32) } else { maxp.clone() };
        b.arg_tensor("x", mm.clone() * Ext::c(2 * fq.d as i64));
        b.arg_tensor("sorted_x", maxp.clone() * Ext::c(qrow));
        b.arg_tensor("sorted_scale", s_ext * Ext::c(fq.d as i64 / 32));
    }
    if emit_idx {
        b.arg_tensor("tok_to_pos", mm.clone() * Ext::c(4 * k));
    }
    // LDS (declared tiles): TOT = the counts of ALL pairs per expert, BEF = the counts of the pairs before this CTA's slice (+ 32 per-lane dummy words each), C = the cursors (+ dummy words), WT = the 32 wave totals
    let mut lds = LdsPlan::new();
    let t = [lds.tile("TOT", 4224, Layout::Linear), lds.tile("BEF", 4224, Layout::Linear), lds.tile("C", 4224, Layout::Linear), lds.tile("WT", 128, Layout::Linear), lds.tile("S0", 4096, Layout::Linear)];
    // (the fused quantizing scatter: the slots of this CTA's pairs, `FQ_CHUNK` words + 32 dummy words)
    let t_pos = fq.map(|_| lds.tile("POS", 4 * (FQ_CHUNK + 32), Layout::Linear));
    lds.commit(b);
    let [t_tot, t_bef, t_c, t_wt, t_s0] = t;
    let (offt, offb, offc, offwt, offs0) = (t_tot.base as i32, t_bef.base as i32, t_c.base as i32, t_wt.base as i32, t_s0.base as i32);
    let offpos = t_pos.as_ref().map(|p| p.base as i32).unwrap_or(0);
    let ptr: Vec<_> = (0..7).map(|i| b.let_(Op::KernargPtr { offset: 8 * i })).collect();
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
    let r_t2p = emit_idx.then(|| {
        let p = b.let_(Op::KernargPtr { offset: off_t2p });
        dsc(b, p, sz_ids)
    });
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
    let magic = ((1u64 << 32) + k as u64 - 1) / k as u64;
    let unr = 4;
    let elems_per_iter = T * unr;
    let it_count = b.bind_i32((ev(chunk) + (elems_per_iter - 1)).lshr(10 + unr.trailing_zeros() as i32));
    let dummy = b.bind_i32(1024 + (ev(tid) & 31));
    let in_e = b.cmp(CmpPred::Lt, CmpTy::I32, tid, e as i32);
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
    // the scatter of one iteration (`raw`: the loaded (pair index, expert id, weight) of the 4 pairs a thread owns): the position of a pair = its expert's cursor (expert start + the counts of the CTAs
    // below + the arrival order inside this CTA)
    let load_iter = |b: &mut FnBuilder, base: V| {
        let mut raw = Vec::new();
        for u in 0..unr {
            let i = b.bind_i32(ev(i0) + ev(base) + ev(tid) + u * T);
            let off = b.bind_i32(ev(i) << 2);
            let f = b.buffer_load_f32(r_ids, off, 0i32, 0);
            let wf = b.buffer_load_f32(r_w, off, 0i32, 0);
            raw.push((i, f, wf));
        }
        raw
    };
    let scatter_iter = |b: &mut FnBuilder, raw: Vec<(V, V, V)>| {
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
            if let Some(rt) = r_t2p {
                let oi0 = b.bind_i32(ev(i) << 2);
                let oi = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(inb), a: Opnd::Val(oi0), b: Opnd::Val(oob) });
                let pos_i = b.bind_i32(ev(pos) + 0);
                let neg1 = b.c_i32(-1);
                let pos_o = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(valid), a: Opnd::Val(pos_i), b: Opnd::Val(neg1) });
                let pos_f = b.bitcast_f32(pos_o);
                b.buffer_store_f32(rt, oi, 0i32, 0, pos_f);
            }
            // the fused quantizing scatter: the slot of the pair into the CTA's table (a pair outside the slice or with an invalid expert writes a dummy word)
            if let Some(tp) = &t_pos {
                let li0 = b.bind_i32(ev(i) - ev(i0));
                let li1 = b.let_(Op::MinI32(Opnd::Val(li0), Opnd::I32(FQ_CHUNK as i32 - 1)));
                let li = b.bin(amdgpu_dsl::BinOp::MaxI32, li1, 0i32);
                let a0 = b.bind_i32((ev(li) << 2) + offpos);
                let ad = b.bind_i32((ev(dummy) << 2) + offpos);
                let a1 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(valid), a: Opnd::Val(a0), b: Opnd::Val(ad) });
                let a2 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(inb), a: Opnd::Val(a1), b: Opnd::Val(ad) });
                tp.at(&SlotIdx::new(0, 0)).write(b, |b| b.store_lds(a2, pos, MemTy::B32, false));
            }
        }
    };
    // A. the first iteration's ids / weights are loaded BEFORE the counts (they do not depend on them)
    let base0 = b.c_i32(0);
    let raw0 = load_iter(b, base0);
    // A'. (fused quantizing scatter) the activation rows of the first round, loaded ahead of the counting: wave `w` takes the pair `i0 + w / W` of the slice; the token of a pair is `pair / K`, known before the sort
    let fused = fq.map(|f| {
        let geom = RowGeom::row(f.d, f.w);
        let cfg = MxCfg::new(f.dtype, if f.ssh { ScaleLayout::KShuffled } else { ScaleLayout::Natural });
        let cx = RowCtx::row_mode(b, geom, maxp_v);
        let (p_x, p_q, p_s) = (b.let_(Op::KernargPtr { offset: 64 }), b.let_(Op::KernargPtr { offset: 72 }), b.let_(Op::KernargPtr { offset: 80 }));
        let qrow = q_row_bytes(f.dtype, f.d);
        let r_x = desc_rows(b, p_x, m_v, 2 * f.d as i64);
        let s_rows = if f.ssh { b.bind_i32((ev(maxp_v) + 31).lshr(5) << 5) } else { maxp_v };
        let dst = MxDst { q: desc_rows(b, p_q, maxp_v, qrow), s: desc_rows(b, p_s, s_rows, f.d as i64 / 32) };
        let lgw = f.w.trailing_zeros() as i32;
        let rj = b.bind_i32(ev(wave).lshr(lgw));
        FusedCtx { cx, cfg, r_x, dst, rj, rpr: 32 / f.w as i32, d: f.d }
    });
    // (the token row of the pair `i0 + j` of the slice: `m` (reads zeros) past the slice)
    let tok_row = |b: &mut FnBuilder, j: V| -> (V, V) {
        let i = b.bind_i32(ev(i0) + ev(j));
        let ok = b.let_(Op::CmpLtI32(Opnd::Val(i), Opnd::Val(i1)));
        let tok = if k == 1 {
            i
        } else {
            let mg = b.c_i32(magic as u32 as i32);
            b.bin(amdgpu_dsl::BinOp::MulHiU32, i, mg)
        };
        let te = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(ok), a: Opnd::Val(tok), b: Opnd::Val(m_v) });
        (ok, te)
    };
    let x0 = fused.as_ref().map(|f| {
        let (_, te) = tok_row(b, f.rj);
        let cxl = RowCtx { row: te, token: te, ..f.cx };
        let (ld, x) = row_load_bf16_stage(b, &cxl, "x", RowSrc::Buffer { rsrc: f.r_x }, 2 * f.d as i64, 0, CachePolicy::NONE);
        ld.emit(b);
        x
    });
    // B. count ALL pairs (every CTA does: no cross-CTA exchange): TOT[e] += 1 for every pair, BEF[e] += 1 for the pairs before this CTA's slice
    let a_z = b.bind_i32(ev(tid4) + offt);
    t_tot.at(&SlotIdx::new(0, 0)).write(b, |b| b.store_lds(a_z, zero, MemTy::B32, false));
    let a_zb = b.bind_i32(ev(tid4) + offb);
    t_bef.at(&SlotIdx::new(0, 0)).write(b, |b| b.store_lds(a_zb, zero, MemTy::B32, false));
    if let Some(tp) = &t_pos {
        // (every slot of the table starts invalid: the pairs of the slice overwrite theirs)
        let a_zp = b.bind_i32(ev(tid4) + offpos);
        let m1 = b.c_i32(-1);
        tp.at(&SlotIdx::new(0, 0)).write(b, |b| b.store_lds(a_zp, m1, MemTy::B32, false));
    }
    b.wait_lds(0);
    b.barrier();
    let all_iters = b.bind_i32((ev(n_el) + (elems_per_iter - 1)).lshr(12));
    b.loop_(&[(DType::I32, Opnd::I32(0))], |b, vars| {
        let it = vars[0];
        let done = b.let_(Op::CmpGeI32(Opnd::Var(it), Opnd::Val(all_iters)));
        b.break_if(done);
        let base = b.let_(Op::MulI32(Opnd::Var(it), Opnd::I32(elems_per_iter)));
        let mut raw = Vec::new();
        for u in 0..unr {
            let i = b.bind_i32(ev(base) + ev(tid) + u * T);
            let off = b.bind_i32(ev(i) << 2);
            raw.push((i, b.buffer_load_f32(r_ids, off, 0i32, 0)));
        }
        let mut items = Vec::new();
        for (i, f) in raw {
            let inb = b.let_(Op::CmpLtI32(Opnd::Val(i), Opnd::Val(n_el)));
            let id0 = b.bitcast_i32(f);
            let id1 = b.let_(Op::MinI32(Opnd::Val(id0), Opnd::I32(1023)));
            let id = b.bin(amdgpu_dsl::BinOp::MaxI32, id1, 0i32);
            let ge = b.cmp(CmpPred::Ge, CmpTy::I32, id0, 0);
            let lt = b.cmp(CmpPred::Lt, CmpTy::I32, id0, e as i32);
            let v1 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(inb), a: Opnd::Val(id), b: Opnd::Val(dummy) });
            let v2 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(ge), a: Opnd::Val(v1), b: Opnd::Val(dummy) });
            let eid = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(lt), a: Opnd::Val(v2), b: Opnd::Val(dummy) });
            let pre = b.let_(Op::CmpLtI32(Opnd::Val(i), Opnd::Val(i0)));
            let eid_b = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(pre), a: Opnd::Val(eid), b: Opnd::Val(dummy) });
            items.push((eid, eid_b));
        }
        for (eid, eid_b) in items {
            let a = b.bind_i32((ev(eid) << 2) + offt);
            t_tot.at(&SlotIdx::new(0, 0)).write(b, |b| b.atomic_lds(AtomicOp::AddU32, a, 1i32, false));
            let ab = b.bind_i32((ev(eid_b) << 2) + offb);
            t_bef.at(&SlotIdx::new(0, 0)).write(b, |b| b.atomic_lds(AtomicOp::AddU32, ab, 1i32, false));
        }
        let nx = b.let_(Op::AddI32(Opnd::Var(it), Opnd::I32(1)));
        b.set_var(it, nx);
    });
    b.wait_lds(0);
    b.barrier();
    let a_rt = b.bind_i32(ev(tid4) + offt);
    let tot_l = t_tot.at(&SlotIdx::new(0, 0)).read(b, |b| b.load_lds(a_rt, MemTy::B32));
    let a_rb = b.bind_i32(ev(tid4) + offb);
    let bef_l = t_bef.at(&SlotIdx::new(0, 0)).read(b, |b| b.load_lds(a_rb, MemTy::B32));
    b.wait_lds(0);
    let tot = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(in_e), a: Opnd::Val(tot_l), b: Opnd::I32(0) });
    let before = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(in_e), a: Opnd::Val(bef_l), b: Opnd::I32(0) });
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
    // C. publish the cursor of this CTA's slice of the thread's expert (C); CTA 0 writes tile_start and num_valid_ids
    let off_e = b.bind_i32(ev(incl) - ev(padded));
    let cursor = b.bind_i32(ev(off_e) + ev(before));
    let a_c = b.bind_i32(ev(tid4) + offc);
    t_c.at(&SlotIdx::new(0, 0)).write(b, |b| b.store_lds(a_c, cursor, MemTy::B32, false));
    let a_s0 = b.bind_i32(ev(tid4) + offs0);
    t_s0.at(&SlotIdx::new(0, 0)).write(b, |b| b.store_lds(a_s0, incl, MemTy::B32, false));
    let tile0 = b.bind_i32(ev(off_e).lshr(bsh));
    let ts_o = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(in_e), a: Opnd::Val(tid4), b: Opnd::Val(oob) });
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
    // the scatter reads other threads' words: ONE barrier publishes C
    b.wait_lds(0);
    b.barrier();
    // D. the scatter: the peeled first iteration (its loads are in flight), then the rest of the slice
    scatter_iter(b, raw0);
    b.loop_(&[(DType::I32, Opnd::I32(1))], |b, vars| {
        let it = vars[0];
        let done = b.let_(Op::CmpGeI32(Opnd::Var(it), Opnd::Val(it_count)));
        b.break_if(done);
        let base = b.let_(Op::MulI32(Opnd::Var(it), Opnd::I32(elems_per_iter)));
        let raw = load_iter(b, base);
        scatter_iter(b, raw);
        let nx = b.let_(Op::AddI32(Opnd::Var(it), Opnd::I32(1)));
        b.set_var(it, nx);
    });
    // D'. (fused quantizing scatter) quantize the rows of the pairs of the slice into their slots: `FQ_CHUNK` pairs at most, `32 / W` rows per round (the rows of round 0 are in flight since the start)
    if let (Some(f), Some(tp), Some(x0)) = (fused.as_ref(), t_pos.as_ref(), x0) {
        let cfg = f.cfg;
        let quant_round = |b: &mut FnBuilder, j: V, ok: V, x: RowFrag| {
            let jc1 = b.let_(Op::MinI32(Opnd::Val(j), Opnd::I32(FQ_CHUNK as i32 + 31)));
            let jc = b.bin(amdgpu_dsl::BinOp::MaxI32, jc1, 0i32);
            let a = b.bind_i32((ev(jc) << 2) + offpos);
            let p = tp.at(&SlotIdx::new(0, 0)).read(b, |b| b.load_lds(a, MemTy::B32));
            b.wait_lds(0);
            let pos_u = b.read_first_lane(p);
            let ge0 = b.cmp(CmpPred::Ge, CmpTy::I32, pos_u, 0);
            let g_i = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(ge0), a: Opnd::I32(1), b: Opnd::I32(0) });
            let o_i = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(ok), a: Opnd::I32(1), b: Opnd::I32(0) });
            let live_i = b.bind_i32(ev(g_i) & ev(o_i));
            let live = b.cmp(CmpPred::Ne, CmpTy::I32, live_i, 0);
            b.begin_if(live);
            let cxs = RowCtx { row: pos_u, token: pos_u, ..f.cx };
            let (q, mx) = mx_quant_stage(b, &cxs, &MxIn::Bf16(x), cfg, false);
            let st = mx_store_stage(b, &cxs, &mx, f.dst, cfg, CachePolicy::NONE, false);
            let spec: Vec<(usize, usize, usize)> = [&q, &st].iter().map(|i| step_spec(i, f.cx.geom.steps())).collect();
            let (w, _) = compose("quant_scatter", vec![q, st]);
            w.hoist_consts().order(step_order(&spec)).emit(b);
            b.end_if();
        };
        b.wait_lds(0);
        b.barrier();
        let (ok0, _) = tok_row(b, f.rj);
        quant_round(b, f.rj, ok0, x0);
        let lgr = (f.rpr as u32).trailing_zeros() as i32;
        let rounds = b.bind_i32((ev(chunk) + (f.rpr - 1)).lshr(lgr));
        b.loop_(&[(DType::I32, Opnd::I32(1))], |b, vars| {
            let r = vars[0];
            let done = b.let_(Op::CmpGeI32(Opnd::Var(r), Opnd::Val(rounds)));
            b.break_if(done);
            let rb = b.let_(Op::MulI32(Opnd::Var(r), Opnd::I32(f.rpr)));
            let j = b.let_(Op::AddI32(Opnd::Val(rb), Opnd::Val(f.rj)));
            let (ok, te) = tok_row(b, j);
            let cxl = RowCtx { row: te, token: te, ..f.cx };
            let (ld, x) = row_load_bf16_stage(b, &cxl, "x", RowSrc::Buffer { rsrc: f.r_x }, 2 * f.d as i64, 0, CachePolicy::NONE);
            ld.emit(b);
            quant_round(b, j, ok, x);
            let nx = b.let_(Op::AddI32(Opnd::Var(r), Opnd::I32(1)));
            b.set_var(r, nx);
        });
    }
    // E. the padding slots, slot-parallel (coalesced stores): the slot `q = expert * BM + s` is a pad slot iff `count + s < padded`, at `expert start + count + s`
    let sent = b.bind_i32(((k as i32) << 24) + ev(m_v));
    let sent_f = b.bitcast_f32(sent);
    let fzero = b.c_f32(0.0);
    let gid = b.bind_i32((ev(bx) << 10) + ev(tid));
    let stride = nc as i32 * T;
    let pad_iters = ((e * bm) as i32 + stride - 1) / stride;
    for it in 0..pad_iters {
        let q = b.bind_i32(ev(gid) + it * stride);
        let ex = b.bind_i32(ev(q).lshr(bsh));
        let sl = b.bind_i32(ev(q) & (bm as i32 - 1));
        let exc1 = b.let_(Op::MinI32(Opnd::Val(ex), Opnd::I32(1023)));
        let exc = b.bin(amdgpu_dsl::BinOp::MaxI32, exc1, 0i32);
        let a_n = b.bind_i32((ev(exc) << 2) + offt);
        let a_s = b.bind_i32((ev(exc) << 2) + offs0);
        let ce = t_tot.at(&SlotIdx::new(0, 0)).read(b, |b| b.load_lds(a_n, MemTy::B32));
        let ie = t_s0.at(&SlotIdx::new(0, 0)).read(b, |b| b.load_lds(a_s, MemTy::B32));
        b.wait_lds(0);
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
    }
    // the tail slots `total .. max_padded` and the unused tiles `total / BM .. max_tiles` over all N 1024 threads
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
    let e_i = b.c_i32(e as i32);
    let e_f = b.bitcast_f32(e_i);
    let tspan = b.bind_i32(ev(ntiles_max) - ev(tot_tiles));
    b.loop_(&[(DType::I32, Opnd::I32(0))], |b, vars| {
        let r = vars[0];
        let done = b.let_(Op::CmpGeI32(Opnd::Var(r), Opnd::Val(tspan)));
        b.break_if(done);
        let r0 = b.let_(Op::AddI32(Opnd::Var(r), Opnd::Val(gid)));
        let j = b.bind_i32(ev(tot_tiles) + ev(r0));
        let ok = b.cmp(CmpPred::Lt, CmpTy::I32, j, ntiles_max);
        let o0 = b.bind_i32(ev(j) << 2);
        let o = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(ok), a: Opnd::Val(o0), b: Opnd::Val(oob) });
        b.buffer_store_f32(r_eid, o, 0i32, 0, e_f);
        let nx = b.let_(Op::AddI32(Opnd::Var(r), Opnd::I32(stride)));
        b.set_var(r, nx);
    });
    // the live tiles: expert `e` owns the tiles `tile0 .. tile0 + padded / BM` (its lane writes them, the CTAs split them round robin; the wave loops to the largest tile count of its lanes)
    let tiles_e = b.bind_i32(ev(padded).lshr(bsh));
    let tmax = wave_allreduce_w(b, 32, DppAluOp::MaxI32, tiles_e);
    let tmax = b.read_first_lane(tmax);
    let e_val = b.bitcast_f32(tid);
    b.loop_(&[(DType::I32, Opnd::Val(bx))], |b, vars| {
        let i = vars[0];
        let done = b.let_(Op::CmpGeI32(Opnd::Var(i), Opnd::Val(tmax)));
        b.break_if(done);
        let ok = b.cmp(CmpPred::Lt, CmpTy::I32, i, tiles_e);
        let j = b.let_(Op::AddI32(Opnd::Var(i), Opnd::Val(tile0)));
        let o0 = b.bind_i32(ev(j) << 2);
        let o = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(ok), a: Opnd::Val(o0), b: Opnd::Val(oob) });
        b.buffer_store_f32(r_eid, o, 0i32, 0, e_val);
        let nx = b.let_(Op::AddI32(Opnd::Var(i), Opnd::I32(nc as i32)));
        b.set_var(i, nx);
    });
    fb.finish()
}
