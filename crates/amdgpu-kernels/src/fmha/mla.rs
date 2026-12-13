//! MLA decode (DeepSeek latent attention), bf16, with 16x16x32 MFMAs: `mla_decode_bf16_p<P>` (the 32-row first version is archived as tag
//! archive/mla-decode-v1). One latent KV head: cache rows of 576 bf16 (512 latent + 64 rope), K = the row, V = its first 512 dims; ABI
//! (0 ptr_po, 1 ptr_q, 2 ptr_kv [num_pages, P, 576], 3 ptr_bt, 4 ptr_cl, 5 scale, 6 H, 7 max_pages, 8 num_pages, 9 S, 10 ptr_plse), but:
//! * a CTA owns 16 heads (the 16 columns of S^T / O^T: no wasted rows at H = 16) and every wave its own key range: grid (ceil(H / 16), B, S),
//!   NS = 4 S partials per (b, h) ([B, H, NS, 512] fp32 + LSE [B, H, NS], split-minor: `attn_combine_bf16_hd512` with NS);
//! * each wave runs the whole 576-dim QK and 512-dim PV of its 32-key tiles out of a private 36 KB LDS region (the tile's rows, chunk j of
//!   key k at chunk (j & !7) + ((j ^ k) & 7)): no cross-wave S reduction, no barriers;
//! * the DMA writes the tile linearly (chunk c = 72 key + position); the row base of key k comes from lane k (one block-table load per lane
//!   and tile, `ds_bpermute` per issue).
use amdgpu_dsl::{CompileProfile, DType, Ext, FnBuilder, Function, MmaKind, MmaShape, MmaTy, Op, Opnd, ValueId, VarId};
use amdgpu_stage::templates::grid;
use amdgpu_stage::templates::pair_ring::PairRing;
use amdgpu_tile::{ev, LdsPlan, Lane, Layout as TLayout, SlotIdx};

const DK: i32 = 576;
const DV: i32 = 512;
const ROW: i32 = 2 * DK;
const KT: i32 = 32;
const CHUNKS: i32 = ROW / 16; // 72
/// QK d chunks of 32 dims
const QC: usize = (DK / 32) as usize; // 18
/// PV d blocks of 16 dims
const DB: usize = (DV / 16) as usize; // 32

/// max / sum over the 4 lane groups (lanes l, l ^ 16, l ^ 32, l ^ 48)
fn group4(b: &mut FnBuilder, x: ValueId, max: bool) -> ValueId {
    let f = |b: &mut FnBuilder, a: ValueId, c: ValueId| if max { b.max_f32(a, c) } else { b.add_f32(a, c) };
    let p = b.permlane16_swap(x, x);
    let (p0, p1) = (b.frag2_lane(p, 0), b.frag2_lane(p, 1));
    let (p0, p1) = (b.bitcast_f32(p0), b.bitcast_f32(p1));
    let y = f(b, p0, p1);
    let (a, c) = b.permlane32_swap(y, y);
    let (a, c) = (b.bitcast_f32(a), b.bitcast_f32(c));
    f(b, a, c)
}

pub fn mla_decode_bf16(name: &str, page: i32) -> Function {
    assert!(page.count_ones() == 1, "page size: a power of two");
    let mut b = FnBuilder::new(name, 256);
    b.compile_profile(CompileProfile::Gemm);
    for (n, i) in [("ptr_po", 0u32), ("ptr_q", 1), ("ptr_kv", 2), ("ptr_bt", 3), ("ptr_cl", 4), ("ptr_plse", 10)] {
        b.arg(n, DType::Ptr, 16 * i, 8);
    }
    b.arg("scale", DType::F32, 80, 4);
    for (n, i) in [("H", 6u32), ("max_pages", 7), ("num_pages", 8), ("S", 9)] {
        b.arg(n, DType::I32, 16 * i, 4);
    }
    let (hh, mp, np, ss) = (Ext::ka(96), Ext::ka(112), Ext::ka(128), Ext::ka(144));
    b.sym_range("B", 1, 1 << 16);
    b.ka_range(96, 1, 256);
    b.ka_range(112, 1, 1 << 20);
    b.ka_range(128, 1, 1 << 20);
    b.ka_range(144, 1, 64);
    b.grid_is(0, hh.clone().ceil_div(16));
    b.grid_is(1, Ext::sym("B"));
    b.grid_is(2, ss.clone());
    let bb = Ext::sym("B");
    b.arg_tensor("ptr_q", bb.clone() * hh.clone() * Ext::c(ROW as i64));
    b.arg_tensor("ptr_kv", np * Ext::c((page * ROW) as i64));
    b.arg_tensor("ptr_bt", bb.clone() * mp * Ext::c(4));
    b.arg_tensor("ptr_cl", bb.clone() * Ext::c(4));
    b.arg_tensor("ptr_po", bb.clone() * hh.clone() * ss.clone() * Ext::c(4 * 4 * DV as i64));
    b.arg_tensor("ptr_plse", bb * hh * ss * Ext::c(16));

    let kp = |b: &mut FnBuilder, i: u32| b.let_(Op::KernargPtr { offset: 16 * i });
    let ki = |b: &mut FnBuilder, i: u32| b.let_(Op::KernargI32 { offset: 16 * i });
    let (p_po, p_q, p_kv, p_bt, p_cl, p_lse) = (kp(&mut b, 0), kp(&mut b, 1), kp(&mut b, 2), kp(&mut b, 3), kp(&mut b, 4), kp(&mut b, 10));
    let scale = b.let_(Op::KernargF32 { offset: 80 });
    let (hq, maxp, npages, s_n) = (ki(&mut b, 6), ki(&mut b, 7), ki(&mut b, 8), ki(&mut b, 9));
    let hg = b.let_(Op::WorkgroupIdX);
    let bat = b.let_(Op::WorkgroupIdY);
    let z = b.let_(Op::WorkgroupIdZ);
    let lane = Lane::new(&mut b);
    let wv = { let v = b.bind_i32(lane.wave()); b.read_first_lane(v) };
    let c0 = b.c_i32(0);
    let l16 = b.bind_i32(lane.lane() & 15);
    let grp = b.bind_i32(lane.lane().lshr(4));
    let head_r = b.bind_i32((ev(hg) << 4) + ev(l16));
    let row_live = b.bind_cond(ev(head_r).lt(ev(hq)));
    let head = b.bind_i32(ev(head_r).min(ev(hq) - 1));
    // context length; this wave's key part [k_lo, k_hi) of NS = 4 S parts (S a power of two <= 64)
    let ncl = { let v = b.bind_i32((ev(bat) + 1) << 2); b.read_first_lane(v) };
    let r_cl = b.buffer_desc_dyn(p_cl, ncl);
    let cl_so = { let v = b.bind_i32(ev(bat) << 2); b.read_first_lane(v) };
    let ctx = { let v = b.buffer_load_f32(r_cl, c0, cl_so, 0); let v = b.bitcast_i32(v); b.read_first_lane(v) };
    b.assume_trusted(ctx, Ext::c(0), Ext::ka(112) * Ext::c(page as i64), "MLA decode: a context length lies in [0, max_pages P] (host contract)");
    let lg = grid::split_lg(&mut b, s_n, 6);
    let (nsplit, ns) = grid::wave_split_index(&mut b, z, wv, s_n);
    let (k_lo, k_hi) = grid::key_chunk(&mut b, ctx, ns, nsplit, lg, 5);

    // ---- descriptors ----
    let r_q = { let n = b.bind_i32((ev(bat) + 1) * ev(hq) * ROW); let n = b.read_first_lane(n); b.buffer_desc_dyn(p_q, n) };
    let r_kv = { let n = b.bind_i32(ev(npages) * (page * ROW)); let n = b.read_first_lane(n); b.buffer_desc_dyn(p_kv, n) };
    let r_bt = { let n = b.bind_i32((ev(bat) + 1) * ev(maxp) << 2); let n = b.read_first_lane(n); b.buffer_desc_dyn(p_bt, n) };
    let bt_so = { let v = b.bind_i32(ev(bat) * ev(maxp) << 2); b.read_first_lane(v) };
    let maxk = b.bind_i32(ev(maxp) * page - 1);

    // ---- Q^T (B operand of 16x16x32: lane = head column, k = dims 32 c + 8 g): 18 x 16 bytes ----
    let q_vo = b.bind_i32((ev(bat) * ev(hq) + ev(head)) * ROW + (ev(grp) << 4));
    let qf: Vec<ValueId> = (0..QC).map(|c| b.buffer_load_b128(r_q, q_vo, c0, (64 * c) as u32)).collect();

    // ---- private LDS: per wave one 32-key tile (36 KB) ----
    let mut lds = LdsPlan::new();
    // the tile as two 16-key halves in separate private regions: QK of half 0 runs while half 1 lands
    let kv0 = lds.private("KV0", (16 * ROW) as i64, 4, &[]);
    let kv1 = lds.private("KV1", (16 * ROW) as i64, 4, &[]);
    lds.commit(&mut b);
    let mes = [kv0.mine(wv), kv1.mine(wv)];
    let mbases = [mes[0].base(), mes[1].base()];
    for c in 0..2304i64 {
        assert_eq!((c * 1821) >> 17, c / 72, "c / 72 multiply-shift");
    }
    // K reads (A: lane row = key l % 16 of a 16-key block, k = dims 32 c + 8 g -> chunk 4 c + g, swizzled by key % 8)
    let kr: Vec<ValueId> = (0..QC as i32)
        .map(|c| {
            let ch = b.bind_i32(ev(grp) + 4 * c);
            b.bind_i32(ev(l16) * ROW + (((ev(ch).lshr(3) << 3) + ((ev(ch) ^ ev(l16)) & 7)) << 4))
        })
        .collect();
    // V^T reads (tr_b16: lane s = l % 16 at key row 16 r + 4 g + s / 4, dims 16 db + 4 (s % 4) -> chunk 2 db + (s % 4) / 2, byte 8 (s % 2));
    // the swizzle depends on 2 db % 8 (4 offsets) and the row % 8
    let vrow = b.bind_i32(ev(grp) * 4 + ev(l16).lshr(2));
    let c0v = b.bind_i32((ev(l16) & 3).lshr(1));
    let vr: Vec<ValueId> = (0..4)
        .map(|q| {
            let lo = b.bind_i32(((2 * q + ev(c0v)) ^ ev(vrow)) & 7);
            b.bind_i32(ev(vrow) * ROW + (ev(lo) << 4) + ((ev(l16) & 1) << 3))
        })
        .collect();
    let c_l2e = b.c_f32(std::f32::consts::LOG2_E);
    let csc = b.mul_f32(scale, c_l2e);
    let neg_inf = b.c_f32(f32::NEG_INFINITY);
    let kind = MmaKind::new(MmaShape::M16N16K32, MmaTy::Bf16);
    let zero4 = b.frag_zero(DType::Frag4);
    let m_init = b.c_f32(-1.0e30);
    let l_init = b.c_f32(0.0);
    let mut inits: Vec<(DType, Opnd)> = vec![(DType::I32, Opnd::I32(0)), (DType::F32, Opnd::Val(m_init)), (DType::F32, Opnd::Val(l_init))];
    inits.extend((0..DB + 2).map(|_| (DType::Frag4, Opnd::Val(zero4))));
    // no branch around the loop: an empty part runs one fully masked tile (P = 0, l = 0) and the epilogue writes O = 0, LSE = -inf (the
    // previous if / else form hit a backend bug: a constant register materialised only on the then path was read on the else path)
    let nloop = { let v = b.bind_i32((ev(k_hi) - ev(k_lo) + (KT - 1)).max(0).lshr(5).max(1)); b.read_first_lane(v) };
    let vars = b.begin_loop(&inits);
    let (it, m_v, l_v) = (vars[0], vars[1], vars[2]);
    let ov: Vec<VarId> = vars[3..3 + DB].to_vec();
    let sv_: Vec<VarId> = vars[3 + DB..5 + DB].to_vec();
    let itx = amdgpu_dsl::varx(it);
    let mut units = amdgpu_dsl::units::Units::new();
    let (_, key_t) = units.capture(&mut b, "mla.issue", |b| {
    let key_t = { let v = b.bind_i32(ev(k_lo) + (itx.clone() << 5)); b.read_first_lane(v) };
    b.wait_lds(0);
    // the row base of key l % 32 of the tile (one block-table load per lane), shared by ds_bpermute
    let kl = b.bind_i32((ev(key_t) + (lane.lane() & 31)).min(ev(k_hi) - 1).max(0).min(ev(maxk)));
    let bvo = b.bind_i32(ev(kl).lshr(page.trailing_zeros() as i32) << 2);
    let pv = b.buffer_load_f32(r_bt, bvo, bt_so, 0);
    let pg = b.bitcast_i32(pv);
    let pg = b.bind_i32(ev(pg).max(0).min(ev(npages) - 1));
    let rowb = b.bind_i32((ev(pg) * page + (ev(kl) & (page - 1))) * ROW);
    // per half: 18 issues of 1 KB (chunk c = 72 key + position, key < 16), row bases by ds_bpermute from lane 16 h + key
    for (h, me) in mes.iter().enumerate() {
        let mb = mbases[h].clone();
        me.write(b, Opnd::Var(it), |b| {
            for g0 in (0..18i32).step_by(9) {
                let parts: Vec<(ValueId, ValueId)> = (g0..g0 + 9)
                    .map(|i| {
                        let c = b.bind_i32((i << 6) + lane.lane());
                        let key = b.bind_i32((ev(c) * 1821).lshr(17));
                        let pos = b.bind_i32(ev(c) - ev(key) * CHUNKS);
                        let src = b.bind_i32((ev(pos).lshr(3) << 3) + ((ev(pos) ^ ev(key)) & 7));
                        let addr = b.bind_i32((ev(key) + 16 * h as i32) << 2);
                        (b.bpermute(addr, rowb), src)
                    })
                    .collect();
                for (k, (rb, src)) in parts.into_iter().enumerate() {
                    let i = g0 + k as i32;
                    let rb = b.bitcast_i32(rb);
                    let vo = b.bind_i32(ev(rb) + (ev(src) << 4));
                    let m0 = b.bind_i32(mb.clone() + (i << 10));
                    b.buffer_load_lds_b128(r_kv, vo, c0, m0, 0);
                }
            }
        });
    }
    key_t
    });
    // ---- S^T: block (half) 0 after its 18 DMAs complete (half 1 in flight), then block 1 ----
    for blk in 0..2usize {
        units.anchor(&mut b, format!("mla.wait{blk}"), |b| b.wait_vm(if blk == 0 { 18 } else { 0 }));
        units.capture(&mut b, format!("mla.qk{blk}"), |b| {
        let kb = b.bind_i32(mbases[blk].clone());
        mes[blk].read_back(b, Opnd::Var(it), |b| {
            for c in 0..QC {
                let a = b.bind_i32(ev(kr[c]) + ev(kb));
                let kf = b.load_lds_b128(a);
                b.var_mfma(sv_[blk], kind, kf, qf[c], c == 0);
            }
        });
        });
    }
    // ---- softmax: values key_t + 16 blk + 4 g + r ----
    let (_, (p, zf)) = units.capture(&mut b, "mla.softmax", |b| {
    let key0 = b.bind_i32(ev(key_t) + (ev(grp) << 2));
    let mut s: Vec<ValueId> = Vec::with_capacity(8);
    for blk in 0..2usize {
        for r in 0..4u8 {
            let x = b.frag4_lane(Opnd::Var(sv_[blk]), r);
            let x = b.bitcast_f32(x);
            let keep = b.bind_cond((ev(key0) + (16 * blk as i32 + r as i32)).lt(ev(k_hi)));
            s.push(b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(keep), a: Opnd::Val(x), b: Opnd::Val(neg_inf) }));
        }
    }
    let mut mx = s[0];
    for pair in s[1..].chunks(2) {
        mx = if pair.len() == 2 { b.max3_f32(mx, pair[0], pair[1]) } else { b.max_f32(mx, pair[0]) };
    }
    let mt = group4(b, mx, true);
    let mt = b.mul_f32(mt, csc);
    let thr = b.c_f32(8.0);
    let mlim = b.add_f32(Opnd::Var(m_v), thr);
    let grow = b.cmp_lt_f32(mlim, mt);
    let grow = b.any_lane(grow);
    b.begin_if(Opnd::Val(grow));
    {
        let mn = b.max_f32(Opnd::Var(m_v), mt);
        let dm = b.sub_f32(Opnd::Var(m_v), mn);
        let alpha = b.exp2_f32(dm);
        for v in &ov {
            for r in 0..4u8 {
                let x = b.frag4_lane(Opnd::Var(*v), r);
                let x = b.bitcast_f32(x);
                let y = b.mul_f32(x, alpha);
                b.var_set_lane(*v, r, y);
            }
        }
        let l2 = b.mul_f32(Opnd::Var(l_v), alpha);
        b.set_var(l_v, l2);
        b.set_var(m_v, mn);
    }
    b.end_if();
    let zf = b.c_f32(0.0);
    let nm = b.sub_f32(zf, Opnd::Var(m_v));
    let p: Vec<ValueId> = s
        .iter()
        .map(|x| {
            let t = b.let_(Op::FmaF32(Opnd::Val(*x), Opnd::Val(csc), Opnd::Val(nm)));
            b.exp2_f32(t)
        })
        .collect();
    let mut ps = p[0];
    for x in &p[1..] {
        ps = b.add_f32(ps, *x);
    }
    let l_new = b.add_f32(Opnd::Var(l_v), ps);
    b.set_var(l_v, l_new);
    (p, zf)
    });
    // ---- O^T += V^T P^T: one 32-key step x 32 blocks of 16 d ----
    units.capture(&mut b, "mla.pv", |b| {
    let w: Vec<ValueId> = [(0usize, 0usize), (0, 2), (1, 0), (1, 2)].iter().map(|&(blk, r)| b.cvt_pk_bf16_f32(p[4 * blk + r], p[4 * blk + r + 1])).collect();
    let pf = b.pack4(w[0], w[1], w[2], w[3]);
    let vb0: Vec<ValueId> = vr.iter().map(|v| b.bind_i32(mbases[0].clone() + ev(*v))).collect();
    let vb1: Vec<ValueId> = vr.iter().map(|v| b.bind_i32(mbases[1].clone() + ev(*v))).collect();
    // the two halves are read inside one region each: the 32 MFMAs need both, so the reads are split per half (A halves cat'ed)
    for db in 0..DB as i32 {
        let q = (db % 4) as usize;
        let hi = ((2 * db) & !7) << 4;
        let x0 = mes[0].read_back(b, Opnd::Var(it), |b| { let a = b.bind_i32(ev(vb0[q]) + hi); b.load_lds_tr_b16(a) });
        let x1 = mes[1].read_back(b, Opnd::Var(it), |b| { let a = b.bind_i32(ev(vb1[q]) + hi); b.load_lds_tr_b16(a) });
        let vf = b.cat_frag4(x0, x1);
        b.var_mfma(ov[db as usize], kind, vf, pf, false);
    }
    });
    // the loop body as Weaver units in the authored order (docs/w6-laggards.md): plan units for the back-end Weaver, no code change
    amdgpu_stage::weave::Weaver::new(units).plan_label("mla.loop").seq().emit(&mut b);
    let it1 = b.bind_i32(itx.clone() + 1);
    b.set_var(it, it1);
    let done = b.bind_cond(ev(it1).ge(ev(nloop)));
    b.break_if(done);
    b.end_loop();
    // ---- the part's partial: O / l (fp32, 4 consecutive d per lane and block) and LSE ----
    let lv = { let z0 = b.c_f32(0.0); b.add_f32(Opnd::Var(l_v), z0) };
    let l_tot = group4(&mut b, lv, false);
    let lbits = b.bitcast_i32(l_tot);
    let pos = b.bind_cond(ev(lbits).gt(0));
    let inv0 = b.rcp_f32(l_tot);
    let inv = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(pos), a: Opnd::Val(inv0), b: Opnd::Val(zf) });
    let row_po = b.bind_i32(((ev(bat) * ev(hq) + ev(head)) * ev(nsplit) + ev(ns)) * (4 * DV));
    let big = b.c_i32(0x7fff_fff0);
    let po_vo_r = b.bind_i32(ev(row_po) + (ev(grp) << 4));
    let po_vo = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(row_live), a: Opnd::Val(po_vo_r), b: Opnd::Val(big) });
    let r_po = { let n = b.bind_i32((ev(bat) + 1) * ev(hq) * ev(nsplit) * (4 * DV)); let n = b.read_first_lane(n); b.buffer_desc_dyn(p_po, n) };
    for db in 0..DB {
        let v: Vec<ValueId> = (0..4u8)
            .map(|k| {
                let x = b.frag4_lane(Opnd::Var(ov[db]), k);
                let x = b.bitcast_f32(x);
                let y = b.mul_f32(x, inv);
                b.bitcast_i32(y)
            })
            .collect();
        let f4 = b.frag4(v[0], v[1], v[2], v[3]);
        b.buffer_store_b128(r_po, po_vo, c0, (16 * db as u32) * 4, f4);
    }
    let lg2 = b.log2_f32(l_tot);
    let x = b.add_f32(Opnd::Var(m_v), lg2);
    let ln2 = b.c_f32(std::f32::consts::LN_2);
    let lse0 = b.mul_f32(x, ln2);
    let lse = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(pos), a: Opnd::Val(lse0), b: Opnd::Val(neg_inf) });
    let r_l = { let n = b.bind_i32((ev(bat) + 1) * ev(hq) * ev(nsplit) * 4); let n = b.read_first_lane(n); b.buffer_desc_dyn(p_lse, n) };
    let l_vo_r = b.bind_i32(((ev(bat) * ev(hq) + ev(head)) * ev(nsplit) + ev(ns)) << 2);
    let l_vo = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(row_live), a: Opnd::Val(l_vo_r), b: Opnd::Val(big) });
    b.buffer_store_f32(r_l, l_vo, c0, 0, lse);
    // W6 (docs/w6-laggards.md §6): the list scheduler with reordering on the MLA body (perf_ab: +7 .. +23 %)
    let mut f = b.finish();
    f.sched_opts = Some("reorder".to_string());
    f
}

/// Head-parallel MLA decode for many heads (`mla_decode_bf16_hp_p<P>`, H >= 64): the CTA's 4 waves are 4 groups of 16 heads that SHARE the
/// key tiles of the CTA's key part (a 2-slot 36 KB ring, each wave issuing 9 of the 36 1-KB DMAs; the tile t + 1 DMA overlaps tile t), so
/// the KV is read once per 64 heads instead of once per 16. Grid (ceil(H / 64), B, S), partials [B, H, S, 512] + LSE [B, H, S] (NS = S).
/// Same ABI as `mla_decode_bf16`; per-wave math as there (16x16x32, one head per lane column).
pub fn mla_decode_bf16_hp(name: &str, page: i32) -> Function {
    assert!(page.count_ones() == 1, "page size: a power of two");
    let mut b = FnBuilder::new(name, 256);
    b.compile_profile(CompileProfile::Gemm);
    for (n, i) in [("ptr_po", 0u32), ("ptr_q", 1), ("ptr_kv", 2), ("ptr_bt", 3), ("ptr_cl", 4), ("ptr_plse", 10)] {
        b.arg(n, DType::Ptr, 16 * i, 8);
    }
    b.arg("scale", DType::F32, 80, 4);
    for (n, i) in [("H", 6u32), ("max_pages", 7), ("num_pages", 8), ("S", 9)] {
        b.arg(n, DType::I32, 16 * i, 4);
    }
    let (hh, mp, np, ss) = (Ext::ka(96), Ext::ka(112), Ext::ka(128), Ext::ka(144));
    b.sym_range("B", 1, 1 << 16);
    b.ka_range(96, 1, 256);
    b.ka_range(112, 1, 1 << 20);
    b.ka_range(128, 1, 1 << 20);
    b.ka_range(144, 1, 64);
    b.grid_is(0, hh.clone().ceil_div(64));
    b.grid_is(1, Ext::sym("B"));
    b.grid_is(2, ss.clone());
    let bb = Ext::sym("B");
    b.arg_tensor("ptr_q", bb.clone() * hh.clone() * Ext::c(ROW as i64));
    b.arg_tensor("ptr_kv", np * Ext::c((page * ROW) as i64));
    b.arg_tensor("ptr_bt", bb.clone() * mp * Ext::c(4));
    b.arg_tensor("ptr_cl", bb.clone() * Ext::c(4));
    b.arg_tensor("ptr_po", bb.clone() * hh.clone() * ss.clone() * Ext::c(4 * DV as i64));
    b.arg_tensor("ptr_plse", bb * hh * ss * Ext::c(4));

    let kp = |b: &mut FnBuilder, i: u32| b.let_(Op::KernargPtr { offset: 16 * i });
    let ki = |b: &mut FnBuilder, i: u32| b.let_(Op::KernargI32 { offset: 16 * i });
    let (p_po, p_q, p_kv, p_bt, p_cl, p_lse) = (kp(&mut b, 0), kp(&mut b, 1), kp(&mut b, 2), kp(&mut b, 3), kp(&mut b, 4), kp(&mut b, 10));
    let scale = b.let_(Op::KernargF32 { offset: 80 });
    let (hq, maxp, npages, s_n) = (ki(&mut b, 6), ki(&mut b, 7), ki(&mut b, 8), ki(&mut b, 9));
    let hg = b.let_(Op::WorkgroupIdX);
    let bat = b.let_(Op::WorkgroupIdY);
    let z = b.let_(Op::WorkgroupIdZ);
    let lane = Lane::new(&mut b);
    let wv = { let v = b.bind_i32(lane.wave()); b.read_first_lane(v) };
    let c0 = b.c_i32(0);
    let l16 = b.bind_i32(lane.lane() & 15);
    let grp = b.bind_i32(lane.lane().lshr(4));
    let head_r = b.bind_i32((ev(hg) << 6) + (ev(wv) << 4) + ev(l16));
    let row_live = b.bind_cond(ev(head_r).lt(ev(hq)));
    let head = b.bind_i32(ev(head_r).min(ev(hq) - 1));
    let ncl = { let v = b.bind_i32((ev(bat) + 1) << 2); b.read_first_lane(v) };
    let r_cl = b.buffer_desc_dyn(p_cl, ncl);
    let cl_so = { let v = b.bind_i32(ev(bat) << 2); b.read_first_lane(v) };
    let ctx = { let v = b.buffer_load_f32(r_cl, c0, cl_so, 0); let v = b.bitcast_i32(v); b.read_first_lane(v) };
    b.assume_trusted(ctx, Ext::c(0), Ext::ka(112) * Ext::c(page as i64), "MLA decode: a context length lies in [0, max_pages P] (host contract)");
    let lg = {
        let sv = ev(s_n);
        let mut acc = amdgpu_dsl::I32::c(0);
        for (thr, val) in [(1, 1), (2, 2), (4, 3), (8, 4), (16, 5), (32, 6)] {
            acc = sv.clone().gt(thr).select_i32(val, acc);
        }
        let v = b.bind_i32(acc);
        b.read_first_lane(v)
    };
    let ntt = b.bind_i32((ev(ctx) + (KT - 1)).lshr(5));
    let per = b.bind_i32(((ev(ntt) + ev(s_n) - 1).lshr(ev(lg))) << 5);
    let k_lo = { let v = b.bind_i32(ev(z) * ev(per)); b.read_first_lane(v) };
    let k_hi = { let v = b.bind_i32((ev(k_lo) + ev(per)).min(ev(ctx))); b.read_first_lane(v) };
    // tiles of this part (at least one: an empty part runs a fully masked tile), two per loop pass
    let npair = { let v = b.bind_i32(((ev(k_hi) - ev(k_lo) + (KT - 1)).max(0).lshr(5).max(1) + 1).lshr(1)); b.read_first_lane(v) };

    let r_q = { let n = b.bind_i32((ev(bat) + 1) * ev(hq) * ROW); let n = b.read_first_lane(n); b.buffer_desc_dyn(p_q, n) };
    let r_kv = { let n = b.bind_i32(ev(npages) * (page * ROW)); let n = b.read_first_lane(n); b.buffer_desc_dyn(p_kv, n) };
    let r_bt = { let n = b.bind_i32((ev(bat) + 1) * ev(maxp) << 2); let n = b.read_first_lane(n); b.buffer_desc_dyn(p_bt, n) };
    let bt_so = { let v = b.bind_i32(ev(bat) * ev(maxp) << 2); b.read_first_lane(v) };
    let maxk = b.bind_i32(ev(maxp) * page - 1);
    let q_vo = b.bind_i32((ev(bat) * ev(hq) + ev(head)) * ROW + (ev(grp) << 4));
    // Pin Q (18 Frag4 = 72 AGPRs) in AGPRs -> eliminates the 8-value LDS spill on `mla_decode_bf16_hp`!
    let qf: Vec<ValueId> = (0..QC)
        .map(|c| {
            let v = b.buffer_load_b128(r_q, q_vo, c0, (64 * c) as u32);
            b.agpr(v)
        })
        .collect();

    // ---- the shared ring: 2 slots of one 32-key tile ----
    let mut lds = LdsPlan::new();
    let kvs = lds.ring("KV", (KT * ROW) as i64, 2, TLayout::Linear);
    lds.commit(&mut b);
    for c in 0..2304i64 {
        assert_eq!((c * 1821) >> 17, c / 72, "c / 72 multiply-shift");
    }
    // wave w stages blocks 9 w + i (i < 9) of the tile: chunk c = 64 block + lane = 72 key + position (source chunk swizzled by key % 8)
    // When `page >= KT` (e.g. page = 64, KT = 32), all 32 keys lie on ONE single page -> 1 scalar `bt` load, 0 `ds_bpermute`,
    // and all 9 `voff` byte offsets are loop-invariant!
    let dma_lane: Vec<(ValueId, ValueId, ValueId)> = (0..9)
        .map(|i| {
            let c = b.bind_i32(((ev(wv) * 9 + i) << 6) + lane.lane());
            let key = b.bind_i32((ev(c) * 1821).lshr(17));
            let pos = b.bind_i32(ev(c) - ev(key) * CHUNKS);
            let src = b.bind_i32((ev(pos).lshr(3) << 3) + ((ev(pos) ^ ev(key)) & 7));
            let voff_const = b.bind_i32(ev(key) * ROW + (ev(src) << 4));
            (b.bind_i32(ev(key) << 2), src, voff_const)
        })
        .collect();
    let stage = |b: &mut FnBuilder, tile: ValueId, slot: i32, gen: Opnd| {
        let key_t = { let v = b.bind_i32(ev(k_lo) + (ev(tile) << 5)); b.read_first_lane(v) };
        let base = kvs.base as i32 + slot * KT * ROW;
        if page >= KT {
            // Fast path (`page >= 32`): single scalar page-table load, 0 `ds_bpermute`, constant `voff`!
            let k_cl = b.bind_i32(ev(key_t).min(ev(k_hi) - 1).max(0).min(ev(maxk)));
            let bvo = b.bind_i32(ev(k_cl).lshr(page.trailing_zeros() as i32) << 2);
            let pv = b.buffer_load_f32(r_bt, bvo, bt_so, 0);
            let pg = { let v = b.bitcast_i32(pv); let v = b.bind_i32(ev(v).max(0).min(ev(npages) - 1)); b.read_first_lane(v) };
            let tile_so = { let v = b.bind_i32((ev(pg) * page + (ev(k_cl) & (page - 1))) * ROW); b.read_first_lane(v) };
            kvs.at(&SlotIdx::new(slot, gen)).write(b, |b| {
                for (i, (_, _, vo)) in dma_lane.iter().enumerate() {
                    let m0 = { let x = b.bind_i32(((ev(wv) * 9 + i as i32) << 10) + base); b.read_first_lane(x) };
                    b.buffer_load_lds_b128(r_kv, *vo, tile_so, m0, 0);
                }
            });
        } else {
            let kl = b.bind_i32((ev(key_t) + (lane.lane() & 31)).min(ev(k_hi) - 1).max(0).min(ev(maxk)));
            let bvo = b.bind_i32(ev(kl).lshr(page.trailing_zeros() as i32) << 2);
            let pv = b.buffer_load_f32(r_bt, bvo, bt_so, 0);
            let pg = b.bitcast_i32(pv);
            let pg = b.bind_i32(ev(pg).max(0).min(ev(npages) - 1));
            let rowb = b.bind_i32((ev(pg) * page + (ev(kl) & (page - 1))) * ROW);
            let parts: Vec<(ValueId, ValueId)> = dma_lane.iter().map(|(addr, src, _)| (b.bpermute(*addr, rowb), *src)).collect();
            kvs.at(&SlotIdx::new(slot, gen)).write(b, |b| {
                for (i, (rb, src)) in parts.into_iter().enumerate() {
                    let rb = b.bitcast_i32(rb);
                    let vo = b.bind_i32(ev(rb) + (ev(src) << 4));
                    let m0 = { let x = b.bind_i32(((ev(wv) * 9 + i as i32) << 10) + base); b.read_first_lane(x) };
                    b.buffer_load_lds_b128(r_kv, vo, c0, m0, 0);
                }
            });
        }
    };
    let kr: Vec<ValueId> = (0..QC as i32)
        .map(|c| {
            let ch = b.bind_i32(ev(grp) + 4 * c);
            b.bind_i32(ev(l16) * ROW + (((ev(ch).lshr(3) << 3) + ((ev(ch) ^ ev(l16)) & 7)) << 4))
        })
        .collect();
    let vrow = b.bind_i32(ev(grp) * 4 + ev(l16).lshr(2));
    let c0v = b.bind_i32((ev(l16) & 3).lshr(1));
    let vr: Vec<ValueId> = (0..4)
        .map(|q| {
            let lo = b.bind_i32(((2 * q + ev(c0v)) ^ ev(vrow)) & 7);
            b.bind_i32(ev(vrow) * ROW + (ev(lo) << 4) + ((ev(l16) & 1) << 3))
        })
        .collect();
    let c_l2e = b.c_f32(std::f32::consts::LOG2_E);
    let csc = b.mul_f32(scale, c_l2e);
    let neg_inf = b.c_f32(f32::NEG_INFINITY);
    let kind = MmaKind::new(MmaShape::M16N16K32, MmaTy::Bf16);
    let zero4 = b.frag_zero(DType::Frag4);
    let m_init = b.c_f32(-1.0e30);
    let l_init = b.c_f32(0.0);
    let t0 = b.c_i32(0);
    stage(&mut b, t0, 0, Opnd::I32(0));
    let mut inits: Vec<(DType, Opnd)> = vec![(DType::I32, Opnd::I32(0)), (DType::F32, Opnd::Val(m_init)), (DType::F32, Opnd::Val(l_init))];
    inits.extend((0..DB + 2).map(|_| (DType::Frag4, Opnd::Val(zero4))));
    let vars = b.begin_loop(&inits);
    let (it, m_v, l_v) = (vars[0], vars[1], vars[2]);
    let ov: Vec<VarId> = vars[3..3 + DB].to_vec();
    let sv_: Vec<VarId> = vars[3 + DB..5 + DB].to_vec();
    // the 2-slot KV ring over tile pairs (L2 template T1, `PairRing`)
    let ring = PairRing { npair, first: None, stage_region: None, next_first: false };
    ring.run(&mut b, it, &stage, |b, slot, tile| {
        let kbase = kvs.base as i32 + slot * KT * ROW;
        let sl = kvs.at(&SlotIdx::new(slot, Opnd::Var(it)));
        let mut units = amdgpu_dsl::units::Units::new();
        units.capture(b, "mla_hp.qk", |b| {
        sl.read(b, |b| {
            for c in 0..QC {
                for blk in 0..2i32 {
                    let a = b.bind_i32(ev(kr[c]) + kbase + blk * 16 * ROW);
                    let kf = b.load_lds_b128(a);
                    b.var_mfma(sv_[blk as usize], kind, kf, qf[c], c == 0);
                }
            }
        });
        });
        let (_, p) = units.capture(b, "mla_hp.softmax", |b| {
        let key_t = b.bind_i32(ev(k_lo) + (ev(tile) << 5));
        let key0 = b.bind_i32(ev(key_t) + (ev(grp) << 2));
        let mut s: Vec<ValueId> = Vec::with_capacity(8);
        for blk in 0..2usize {
            for r in 0..4u8 {
                let x = b.frag4_lane(Opnd::Var(sv_[blk]), r);
                let x = b.bitcast_f32(x);
                let keep = b.bind_cond((ev(key0) + (16 * blk as i32 + r as i32)).lt(ev(k_hi)));
                s.push(b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(keep), a: Opnd::Val(x), b: Opnd::Val(neg_inf) }));
            }
        }
        let mut mx = s[0];
        for pair in s[1..].chunks(2) {
            mx = if pair.len() == 2 { b.max3_f32(mx, pair[0], pair[1]) } else { b.max_f32(mx, pair[0]) };
        }
        let mt = group4(b, mx, true);
        let mt = b.mul_f32(mt, csc);
        let thr = b.c_f32(8.0);
        let mlim = b.add_f32(Opnd::Var(m_v), thr);
        let grow = b.cmp_lt_f32(mlim, mt);
        let grow = b.any_lane(grow);
        b.begin_if(Opnd::Val(grow));
        {
            let mn = b.max_f32(Opnd::Var(m_v), mt);
            let dm = b.sub_f32(Opnd::Var(m_v), mn);
            let alpha = b.exp2_f32(dm);
            for v in &ov {
                for r in 0..4u8 {
                    let x = b.frag4_lane(Opnd::Var(*v), r);
                    let x = b.bitcast_f32(x);
                    let y = b.mul_f32(x, alpha);
                    b.var_set_lane(*v, r, y);
                }
            }
            let l2 = b.mul_f32(Opnd::Var(l_v), alpha);
            b.set_var(l_v, l2);
            b.set_var(m_v, mn);
        }
        b.end_if();
        let zf = b.c_f32(0.0);
        let nm = b.sub_f32(zf, Opnd::Var(m_v));
        let p: Vec<ValueId> = s
            .iter()
            .map(|x| {
                let t = b.let_(Op::FmaF32(Opnd::Val(*x), Opnd::Val(csc), Opnd::Val(nm)));
                b.exp2_f32(t)
            })
            .collect();
        let mut ps = p[0];
        for x in &p[1..] {
            ps = b.add_f32(ps, *x);
        }
        let l_new = b.add_f32(Opnd::Var(l_v), ps);
        b.set_var(l_v, l_new);
        p
        });
        units.capture(b, "mla_hp.pv", |b| {
        let w: Vec<ValueId> = [(0usize, 0usize), (0, 2), (1, 0), (1, 2)].iter().map(|&(blk, r)| b.cvt_pk_bf16_f32(p[4 * blk + r], p[4 * blk + r + 1])).collect();
        let pf = b.pack4(w[0], w[1], w[2], w[3]);
        let vbase: Vec<ValueId> = vr.iter().map(|v| b.bind_i32(ev(*v) + kbase)).collect();
        sl.read(b, |b| {
            for db in 0..DB as i32 {
                let q = (db % 4) as usize;
                let hi = ((2 * db) & !7) << 4;
                let a0 = b.bind_i32(ev(vbase[q]) + hi);
                let a1 = b.bind_i32(ev(vbase[q]) + hi + 16 * ROW);
                let vf = b.load_lds_tr_b16x2(a0, a1);
                b.var_mfma(ov[db as usize], kind, vf, pf, false);
            }
        });
        });
        amdgpu_stage::weave::Weaver::new(units).plan_label("mla_hp.tile").seq().emit(b);
    });
    b.end_loop();
    // ---- the part's partial (as mla_decode_bf16, NS = S) ----
    let zf = b.c_f32(0.0);
    let lv = { let z0 = b.c_f32(0.0); b.add_f32(Opnd::Var(l_v), z0) };
    let l_tot = group4(&mut b, lv, false);
    let lbits = b.bitcast_i32(l_tot);
    let pos = b.bind_cond(ev(lbits).gt(0));
    let inv0 = b.rcp_f32(l_tot);
    let inv = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(pos), a: Opnd::Val(inv0), b: Opnd::Val(zf) });
    let row_po = b.bind_i32(((ev(bat) * ev(hq) + ev(head)) * ev(s_n) + ev(z)) * (4 * DV));
    let big = b.c_i32(0x7fff_fff0);
    let po_vo_r = b.bind_i32(ev(row_po) + (ev(grp) << 4));
    let po_vo = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(row_live), a: Opnd::Val(po_vo_r), b: Opnd::Val(big) });
    let r_po = { let n = b.bind_i32((ev(bat) + 1) * ev(hq) * ev(s_n) * (4 * DV)); let n = b.read_first_lane(n); b.buffer_desc_dyn(p_po, n) };
    for db in 0..DB {
        let v: Vec<ValueId> = (0..4u8)
            .map(|k| {
                let x = b.frag4_lane(Opnd::Var(ov[db]), k);
                let x = b.bitcast_f32(x);
                let y = b.mul_f32(x, inv);
                b.bitcast_i32(y)
            })
            .collect();
        let f4 = b.frag4(v[0], v[1], v[2], v[3]);
        b.buffer_store_b128(r_po, po_vo, c0, (16 * db as u32) * 4, f4);
    }
    let lg2 = b.log2_f32(l_tot);
    let x = b.add_f32(Opnd::Var(m_v), lg2);
    let ln2 = b.c_f32(std::f32::consts::LN_2);
    let lse0 = b.mul_f32(x, ln2);
    let lse = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(pos), a: Opnd::Val(lse0), b: Opnd::Val(neg_inf) });
    let r_l = { let n = b.bind_i32((ev(bat) + 1) * ev(hq) * ev(s_n) * 4); let n = b.read_first_lane(n); b.buffer_desc_dyn(p_lse, n) };
    let l_vo_r = b.bind_i32(((ev(bat) * ev(hq) + ev(head)) * ev(s_n) + ev(z)) << 2);
    let l_vo = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(row_live), a: Opnd::Val(l_vo_r), b: Opnd::Val(big) });
    b.buffer_store_f32(r_l, l_vo, c0, 0, lse);
    // W6 (docs/w6-laggards.md §6): the list scheduler with reordering on the MLA body (perf_ab: +7 .. +23 %)
    let mut f = b.finish();
    f.sched_opts = Some("reorder".to_string());
    f
}

/// Full-collaborative (`DK/4` QK + `DV/4` PV) MLA decode for `H <= 16` (`mla_decode_bf16_dv4_p<P>`):
/// all 4 waves of a 256-thread CTA collaborate on the SAME 16 heads using a 2-slot `PairRing` (`80 KB` LDS = 2 CTAs/CU = 8 waves/CU!):
/// - Each wave issues 9 of the 36 1-KB KV DMAs (1 scalar `bt` load per 64-key pair when `page == 64`, 0 `ds_bpermute`, constant `voff`!);
/// - QK (`DK = 576` = 18 chunks) is split across all 4 waves (`c = 4*k + wv` -> only 5 chunks = 10 QK MFMAs & 20 Q AGPRs per wave!)
///   followed by a 2-KB/wave (`8 KB` total) cross-wave LDS sum of `S`;
/// - PV (`DV = 512` = 32 blocks) is split across all 4 waves (`DB_W = 8` blocks = 8 PV MFMAs & 32 O VGPRs/AGPRs per wave!);
/// - Total `<= 180` unified regs and `81,920 B` LDS -> guaranteed 2 CTAs/CU = 8 waves/CU, zero spills!
pub fn mla_decode_bf16_dv4(name: &str, page: i32) -> Function {
    assert!(page.count_ones() == 1, "page size: a power of two");
    const DB_W: usize = DB / 4; // 8 blocks of 16 dims = 128 dims per wave
    const QC_W: usize = 5;      // ceil(18 / 4) = 5 chunks of 32 dims per wave (`c = 4 * k + wv`)
    let mut b = FnBuilder::new(name, 256);
    b.compile_profile(CompileProfile::Gemm);
    for (n, i) in [("ptr_po", 0u32), ("ptr_q", 1), ("ptr_kv", 2), ("ptr_bt", 3), ("ptr_cl", 4), ("ptr_plse", 10)] {
        b.arg(n, DType::Ptr, 16 * i, 8);
    }
    b.arg("scale", DType::F32, 80, 4);
    for (n, i) in [("H", 6u32), ("max_pages", 7), ("num_pages", 8), ("S", 9)] {
        b.arg(n, DType::I32, 16 * i, 4);
    }
    let (hh, mp, np, ss) = (Ext::ka(96), Ext::ka(112), Ext::ka(128), Ext::ka(144));
    b.sym_range("B", 1, 1 << 16);
    b.ka_range(96, 1, 256);
    b.ka_range(112, 1, 1 << 20);
    b.ka_range(128, 1, 1 << 20);
    b.ka_range(144, 1, 64);
    b.grid_is(0, hh.clone().ceil_div(16));
    b.grid_is(1, Ext::sym("B"));
    b.grid_is(2, ss.clone());
    let bb = Ext::sym("B");
    b.arg_tensor("ptr_q", bb.clone() * hh.clone() * Ext::c(ROW as i64));
    b.arg_tensor("ptr_kv", np * Ext::c((page * ROW) as i64));
    b.arg_tensor("ptr_bt", bb.clone() * mp * Ext::c(4));
    b.arg_tensor("ptr_cl", bb.clone() * Ext::c(4));
    b.arg_tensor("ptr_po", bb.clone() * hh.clone() * ss.clone() * Ext::c(4 * DV as i64));
    b.arg_tensor("ptr_plse", bb * hh * ss * Ext::c(4));

    let kp = |b: &mut FnBuilder, i: u32| b.let_(Op::KernargPtr { offset: 16 * i });
    let ki = |b: &mut FnBuilder, i: u32| b.let_(Op::KernargI32 { offset: 16 * i });
    let (p_po, p_q, p_kv, p_bt, p_cl, p_lse) = (kp(&mut b, 0), kp(&mut b, 1), kp(&mut b, 2), kp(&mut b, 3), kp(&mut b, 4), kp(&mut b, 10));
    let scale = b.let_(Op::KernargF32 { offset: 80 });
    let (hq, maxp, npages, s_n) = (ki(&mut b, 6), ki(&mut b, 7), ki(&mut b, 8), ki(&mut b, 9));
    let hg = b.let_(Op::WorkgroupIdX);
    let bat = b.let_(Op::WorkgroupIdY);
    let z = b.let_(Op::WorkgroupIdZ);
    let lane = Lane::new(&mut b);
    let wv = { let v = b.bind_i32(lane.wave()); b.read_first_lane(v) };
    let c0 = b.c_i32(0);
    let l16 = b.bind_i32(lane.lane() & 15);
    let grp = b.bind_i32(lane.lane().lshr(4));
    let head_r = b.bind_i32((ev(hg) << 4) + ev(l16));
    let row_live = b.bind_cond(ev(head_r).lt(ev(hq)));
    let head = b.bind_i32(ev(head_r).min(ev(hq) - 1));
    let ncl = { let v = b.bind_i32((ev(bat) + 1) << 2); b.read_first_lane(v) };
    let r_cl = b.buffer_desc_dyn(p_cl, ncl);
    let cl_so = { let v = b.bind_i32(ev(bat) << 2); b.read_first_lane(v) };
    let ctx = { let v = b.buffer_load_f32(r_cl, c0, cl_so, 0); let v = b.bitcast_i32(v); b.read_first_lane(v) };
    b.assume_trusted(ctx, Ext::c(0), Ext::ka(112) * Ext::c(page as i64), "MLA decode: a context length lies in [0, max_pages P] (host contract)");
    let lg = {
        let sv = ev(s_n);
        let mut acc = amdgpu_dsl::I32::c(0);
        for (thr, val) in [(1, 1), (2, 2), (4, 3), (8, 4), (16, 5), (32, 6)] {
            acc = sv.clone().gt(thr).select_i32(val, acc);
        }
        let v = b.bind_i32(acc);
        b.read_first_lane(v)
    };
    let fast_pair_page = page >= 2 * KT;
    let per = if fast_pair_page {
        // Align every split to 64 keys (1 full 64-key page = 2 tiles) so every pair `(2*it, 2*it+1)`
        // starts at offset 0 of a single page (`k_lo % 64 == 0`) -> `so_odd = so_cur + 32 * ROW` is exact!
        let npp = b.bind_i32((ev(ctx) + (2 * KT - 1)).lshr(6));
        b.bind_i32(((ev(npp) + ev(s_n) - 1).lshr(ev(lg))) << 6)
    } else {
        let ntt = b.bind_i32((ev(ctx) + (KT - 1)).lshr(5));
        b.bind_i32(((ev(ntt) + ev(s_n) - 1).lshr(ev(lg))) << 5)
    };
    let k_lo = { let v = b.bind_i32(ev(z) * ev(per)); b.read_first_lane(v) };
    let k_hi = { let v = b.bind_i32((ev(k_lo) + ev(per)).min(ev(ctx))); b.read_first_lane(v) };
    let npair = { let v = b.bind_i32(((ev(k_hi) - ev(k_lo) + (KT - 1)).max(0).lshr(5).max(1) + 1).lshr(1)); b.read_first_lane(v) };

    let r_q = { let n = b.bind_i32((ev(bat) + 1) * ev(hq) * ROW); let n = b.read_first_lane(n); b.buffer_desc_dyn(p_q, n) };
    let r_kv = { let n = b.bind_i32(ev(npages) * (page * ROW)); let n = b.read_first_lane(n); b.buffer_desc_dyn(p_kv, n) };
    let r_bt = { let n = b.bind_i32((ev(bat) + 1) * ev(maxp) << 2); let n = b.read_first_lane(n); b.buffer_desc_dyn(p_bt, n) };
    let bt_so = { let v = b.bind_i32(ev(bat) * ev(maxp) << 2); b.read_first_lane(v) };
    let maxk = b.bind_i32(ev(maxp) * page - 1);

    // Each wave loads ONLY its 5 strided Q chunks (`c = 4*k + wv`, with `k=4` zeroed for `wv >= 2`) -> 20 AGPRs instead of 72!
    let zero4 = b.frag_zero(DType::Frag4);
    let q_vo_base = b.bind_i32((ev(bat) * ev(hq) + ev(head)) * ROW + (ev(grp) << 4));
    let qf: Vec<ValueId> = (0..QC_W as i32)
        .map(|k| {
            let c_idx = b.bind_i32(4 * k + ev(wv));
            let c_cl = b.bind_i32(ev(c_idx).min(QC as i32 - 1));
            let q_so = { let v = b.bind_i32(ev(c_cl) << 6); b.read_first_lane(v) };
            let raw = b.buffer_load_b128(r_q, q_vo_base, q_so, 0);
            let v = if k == 4 {
                let live = b.bind_cond(ev(c_idx).lt(QC as i32));
                let t0 = b.frag4_lane(raw, 0); let l0 = b.bitcast_i32(t0);
                let t1 = b.frag4_lane(raw, 1); let l1 = b.bitcast_i32(t1);
                let t2 = b.frag4_lane(raw, 2); let l2 = b.bitcast_i32(t2);
                let t3 = b.frag4_lane(raw, 3); let l3 = b.bitcast_i32(t3);
                let m0 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(live), a: Opnd::Val(l0), b: Opnd::I32(0) });
                let m1 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(live), a: Opnd::Val(l1), b: Opnd::I32(0) });
                let m2 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(live), a: Opnd::Val(l2), b: Opnd::I32(0) });
                let m3 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(live), a: Opnd::Val(l3), b: Opnd::I32(0) });
                b.frag4(m0, m1, m2, m3)
            } else {
                raw
            };
            b.agpr(v)
        })
        .collect();

    // ---- 2-slot shared KV ring (`73,728 B`) + 4-wave S partial reduce (`8,192 B`) = `81,920 B` (EXACT 2 CTAs/CU = 8 waves/CU!) ----
    let mut lds = LdsPlan::new();
    let kvs = lds.ring("KV", (KT * ROW) as i64, 2, TLayout::Linear);
    let s_red = lds.ring("SRED", (4 * 2048) as i64, 1, TLayout::Linear);
    lds.commit(&mut b);

    // Precompute constant DMA voffs & the 9 scalar `m0` bases per slot outside the loop (0 address SALU inside loop!)
    let dma_lane: Vec<(ValueId, ValueId, ValueId)> = (0..9)
        .map(|i| {
            let c = b.bind_i32(((ev(wv) * 9 + i) << 6) + lane.lane());
            let key = b.bind_i32((ev(c) * 1821).lshr(17));
            let pos = b.bind_i32(ev(c) - ev(key) * CHUNKS);
            let src = b.bind_i32((ev(pos).lshr(3) << 3) + ((ev(pos) ^ ev(key)) & 7));
            let voff_const = b.bind_i32(ev(key) * ROW + (ev(src) << 4));
            (b.bind_i32(ev(key) << 2), src, voff_const)
        })
        .collect();
    let m0_slots: [[ValueId; 9]; 2] = std::array::from_fn(|slot| {
        let base = kvs.base as i32 + (slot as i32) * KT * ROW;
        std::array::from_fn(|i| {
            let x = b.bind_i32(((ev(wv) * 9 + i as i32) << 10) + base);
            b.read_first_lane(x)
        })
    });
    // Helper: issue 9 KV DMAs into `slot` using an already-resolved scalar `tile_so` (ZERO `bt` load -> ZERO `vmcnt(0)` stall!)
    let stage_fast = |b: &mut FnBuilder, tile_so: ValueId, slot: usize, gen: Opnd| {
        kvs.at(&SlotIdx::new(slot as i32, gen)).write(b, |b| {
            for (i, (_, _, vo)) in dma_lane.iter().enumerate() {
                b.buffer_load_lds_b128(r_kv, *vo, tile_so, m0_slots[slot][i], 0);
            }
        });
    };
    let stage_slow = |b: &mut FnBuilder, tile: ValueId, slot: usize, gen: Opnd| {
        let key_t = { let v = b.bind_i32(ev(k_lo) + (ev(tile) << 5)); b.read_first_lane(v) };
        let kl = b.bind_i32((ev(key_t) + (lane.lane() & 31)).min(ev(k_hi) - 1).max(0).min(ev(maxk)));
        let bvo = b.bind_i32(ev(kl).lshr(page.trailing_zeros() as i32) << 2);
        let pv = b.buffer_load_f32(r_bt, bvo, bt_so, 0);
        let pg = b.bitcast_i32(pv);
        let pg = b.bind_i32(ev(pg).max(0).min(ev(npages) - 1));
        let rowb = b.bind_i32((ev(pg) * page + (ev(kl) & (page - 1))) * ROW);
        let parts: Vec<(ValueId, ValueId)> = dma_lane.iter().map(|(addr, src, _)| (b.bpermute(*addr, rowb), *src)).collect();
        kvs.at(&SlotIdx::new(slot as i32, gen)).write(b, |b| {
            for (i, (rb, src)) in parts.into_iter().enumerate() {
                let rb = b.bitcast_i32(rb);
                let vo = b.bind_i32(ev(rb) + (ev(src) << 4));
                b.buffer_load_lds_b128(r_kv, vo, c0, m0_slots[slot][i], 0);
            }
        });
    };
    let load_tile_so = |b: &mut FnBuilder, key_t: ValueId| -> ValueId {
        let k_cl = b.bind_i32(ev(key_t).min(ev(k_hi) - 1).max(0).min(ev(maxk)));
        let bvo = b.bind_i32(ev(k_cl).lshr(page.trailing_zeros() as i32) << 2);
        let pv = b.buffer_load_f32(r_bt, bvo, bt_so, 0);
        let pg = { let v = b.bitcast_i32(pv); let v = b.bind_i32(ev(v).max(0).min(ev(npages) - 1)); b.read_first_lane(v) };
        let so = b.bind_i32((ev(pg) * page + (ev(k_cl) & (page - 1))) * ROW);
        b.read_first_lane(so)
    };
    // Only 5 K read offsets per wave (`c = 4*k + wv`, clamped to 17 for k=4)!
    let kr: Vec<ValueId> = (0..QC_W as i32)
        .map(|k| {
            let c_cl = b.bind_i32((4 * k + ev(wv)).min(QC as i32 - 1));
            let ch = b.bind_i32(ev(grp) + (ev(c_cl) << 2));
            b.bind_i32(ev(l16) * ROW + (((ev(ch).lshr(3) << 3) + ((ev(ch) ^ ev(l16)) & 7)) << 4))
        })
        .collect();
    // Each wave `wv` owns `DB_W = 8` output blocks (`db = 8 * wv + 0..8`, byte base `+ 256 * wv` in V)!
    let vrow = b.bind_i32(ev(grp) * 4 + ev(l16).lshr(2));
    let c0v = b.bind_i32((ev(l16) & 3).lshr(1));
    let v_wave_off = b.bind_i32(ev(wv) << 8);
    let vr: Vec<ValueId> = (0..4)
        .map(|q| {
            let lo = b.bind_i32(((2 * q + ev(c0v)) ^ ev(vrow)) & 7);
            b.bind_i32(ev(vrow) * ROW + (ev(lo) << 4) + ((ev(l16) & 1) << 3) + ev(v_wave_off))
        })
        .collect();
    let sred_w_addr = b.bind_i32(s_red.base as i32 + (ev(wv) << 11) + (lane.lane() << 4));
    let sred_r_base = b.bind_i32(s_red.base as i32 + (lane.lane() << 4));

    let c_l2e = b.c_f32(std::f32::consts::LOG2_E);
    let csc = b.mul_f32(scale, c_l2e);
    let neg_inf = b.c_f32(f32::NEG_INFINITY);
    let kind = MmaKind::new(MmaShape::M16N16K32, MmaTy::Bf16);
    let m_init = b.c_f32(-1.0e30);
    let l_init = b.c_f32(0.0);

    // Prologue: when `page >= 64` (2 tiles per page!), prefetch BOTH `so0` (pair 0) AND `so1` (pair 1) before the loop,
    // and stage tile 0 into slot 0 so the main loop NEVER stalls `vmcnt(0)` on a block-table load!
    let (so0_init, so1_init) = if fast_pair_page {
        let k0 = k_lo;
        let k2 = b.bind_i32(ev(k_lo) + 2 * KT);
        let k0_cl = b.bind_i32(ev(k0).min(ev(k_hi) - 1).max(0).min(ev(maxk)));
        let k2_cl = b.bind_i32(ev(k2).min(ev(k_hi) - 1).max(0).min(ev(maxk)));
        let bvo0 = b.bind_i32(ev(k0_cl).lshr(page.trailing_zeros() as i32) << 2);
        let bvo2 = b.bind_i32(ev(k2_cl).lshr(page.trailing_zeros() as i32) << 2);
        let pv0 = b.buffer_load_f32(r_bt, bvo0, bt_so, 0);
        let pv2 = b.buffer_load_f32(r_bt, bvo2, bt_so, 0);
        let pg0 = { let v = b.bitcast_i32(pv0); let v = b.bind_i32(ev(v).max(0).min(ev(npages) - 1)); b.read_first_lane(v) };
        let pg2 = { let v = b.bitcast_i32(pv2); let v = b.bind_i32(ev(v).max(0).min(ev(npages) - 1)); b.read_first_lane(v) };
        let s0 = { let v = b.bind_i32((ev(pg0) * page + (ev(k0_cl) & (page - 1))) * ROW); b.read_first_lane(v) };
        let s2 = { let v = b.bind_i32((ev(pg2) * page + (ev(k2_cl) & (page - 1))) * ROW); b.read_first_lane(v) };
        stage_fast(&mut b, s0, 0, Opnd::I32(0));
        (s0, s2)
    } else if page >= KT {
        let s0 = load_tile_so(&mut b, k_lo);
        stage_fast(&mut b, s0, 0, Opnd::I32(0));
        (s0, c0)
    } else {
        let t0 = b.c_i32(0);
        stage_slow(&mut b, t0, 0, Opnd::I32(0));
        (c0, c0)
    };

    let mut inits: Vec<(DType, Opnd)> = vec![
        (DType::I32, Opnd::I32(0)),
        (DType::F32, Opnd::Val(m_init)),
        (DType::F32, Opnd::Val(l_init)),
        (DType::I32, Opnd::Val(so0_init)),
        (DType::I32, Opnd::Val(so1_init)),
    ];
    inits.extend((0..DB_W + 2).map(|_| (DType::Frag4, Opnd::Val(zero4))));
    let vars = b.begin_loop(&inits);
    let (it, m_v, l_v, v_so_cur, v_so_nxt) = (vars[0], vars[1], vars[2], vars[3], vars[4]);
    let ov: Vec<VarId> = vars[5..5 + DB_W].to_vec();
    let sv_: Vec<VarId> = vars[5 + DB_W..7 + DB_W].to_vec();

    // Emit compute body for one 32-key tile in `slot`
    let emit_tile_compute = |b: &mut FnBuilder, slot: usize, tile: ValueId, gen_kv: Opnd| {
        let kbase = kvs.base as i32 + (slot as i32) * KT * ROW;
        let sl = kvs.at(&SlotIdx::new(slot as i32, gen_kv));
        let sr = s_red.at(&SlotIdx::new(0, Opnd::Val(tile)));
        let mut units = amdgpu_dsl::units::Units::new();
        units.capture(b, "mla_dv4.qk", |b| {
            sl.read(b, |b| {
                for k in 0..QC_W {
                    for blk in 0..2i32 {
                        let a = b.bind_i32(ev(kr[k]) + kbase + blk * 16 * ROW);
                        let kf = b.load_lds_b128(a);
                        b.var_mfma(sv_[blk as usize], kind, kf, qf[k], k == 0);
                    }
                }
            });
            sr.write(b, |b| {
                b.store_lds_b128(sred_w_addr, Opnd::Var(sv_[0]));
                let a1 = b.bind_i32(ev(sred_w_addr) + 1024);
                b.store_lds_b128(a1, Opnd::Var(sv_[1]));
            });
        });
        units.anchor(b, "mla_dv4.sred_bar", |b| {
            b.wait_lds(0);
            b.barrier();
        });
        let (_, p) = units.capture(b, "mla_dv4.softmax", |b| {
            let mut s_f: Vec<Vec<ValueId>> = vec![Vec::with_capacity(4); 2];
            sr.read(b, |b| {
                for blk in 0..2i32 {
                    let parts: Vec<ValueId> = (0..4i32)
                        .map(|w| {
                            let a = b.bind_i32(ev(sred_r_base) + w * 2048 + blk * 1024);
                            b.load_lds_b128(a)
                        })
                        .collect();
                    for r in 0..4u8 {
                        let x0 = b.frag4_lane(parts[0], r); let v0 = b.bitcast_f32(x0);
                        let x1 = b.frag4_lane(parts[1], r); let v1 = b.bitcast_f32(x1);
                        let x2 = b.frag4_lane(parts[2], r); let v2 = b.bitcast_f32(x2);
                        let x3 = b.frag4_lane(parts[3], r); let v3 = b.bitcast_f32(x3);
                        let s01 = b.add_f32(v0, v1);
                        let s23 = b.add_f32(v2, v3);
                        s_f[blk as usize].push(b.add_f32(s01, s23));
                    }
                }
            });
            let key_t = b.bind_i32(ev(k_lo) + (ev(tile) << 5));
            let key0 = b.bind_i32(ev(key_t) + (ev(grp) << 2));
            let mut s: Vec<ValueId> = Vec::with_capacity(8);
            for blk in 0..2usize {
                for r in 0..4usize {
                    let keep = b.bind_cond((ev(key0) + (16 * blk as i32 + r as i32)).lt(ev(k_hi)));
                    s.push(b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(keep), a: Opnd::Val(s_f[blk][r]), b: Opnd::Val(neg_inf) }));
                }
            }
            let mut mx = s[0];
            for pair in s[1..].chunks(2) {
                mx = if pair.len() == 2 { b.max3_f32(mx, pair[0], pair[1]) } else { b.max_f32(mx, pair[0]) };
            }
            let mt = group4(b, mx, true);
            let mt = b.mul_f32(mt, csc);
            let thr = b.c_f32(8.0);
            let mlim = b.add_f32(Opnd::Var(m_v), thr);
            let grow = b.cmp_lt_f32(mlim, mt);
            let grow = b.any_lane(grow);
            b.begin_if(Opnd::Val(grow));
            {
                let mn = b.max_f32(Opnd::Var(m_v), mt);
                let dm = b.sub_f32(Opnd::Var(m_v), mn);
                let alpha = b.exp2_f32(dm);
                for v in &ov {
                    for r in 0..4u8 {
                        let x = b.frag4_lane(Opnd::Var(*v), r);
                        let x = b.bitcast_f32(x);
                        let y = b.mul_f32(x, alpha);
                        b.var_set_lane(*v, r, y);
                    }
                }
                let l2 = b.mul_f32(Opnd::Var(l_v), alpha);
                b.set_var(l_v, l2);
                b.set_var(m_v, mn);
            }
            b.end_if();
            let zf = b.c_f32(0.0);
            let nm = b.sub_f32(zf, Opnd::Var(m_v));
            let p: Vec<ValueId> = s
                .iter()
                .map(|x| {
                    let t = b.let_(Op::FmaF32(Opnd::Val(*x), Opnd::Val(csc), Opnd::Val(nm)));
                    b.exp2_f32(t)
                })
                .collect();
            let mut ps = p[0];
            for x in &p[1..] {
                ps = b.add_f32(ps, *x);
            }
            let l_new = b.add_f32(Opnd::Var(l_v), ps);
            b.set_var(l_v, l_new);
            p
        });
        units.capture(b, "mla_dv4.pv", |b| {
            let w: Vec<ValueId> = [(0usize, 0usize), (0, 2), (1, 0), (1, 2)]
                .iter()
                .map(|&(blk, r)| b.cvt_pk_bf16_f32(p[4 * blk + r], p[4 * blk + r + 1]))
                .collect();
            let pf = b.pack4(w[0], w[1], w[2], w[3]);
            let vbase: Vec<ValueId> = vr.iter().map(|v| b.bind_i32(ev(*v) + kbase)).collect();
            sl.read(b, |b| {
                for db in 0..DB_W as i32 {
                    let q = (db % 4) as usize;
                    let hi = ((2 * db) & !7) << 4;
                    let a0 = b.bind_i32(ev(vbase[q]) + hi);
                    let a1 = b.bind_i32(ev(vbase[q]) + hi + 16 * ROW);
                    let vf = b.load_lds_tr_b16x2(a0, a1);
                    b.var_mfma(ov[db as usize], kind, vf, pf, false);
                }
            });
        });
        amdgpu_stage::weave::Weaver::new(units).plan_label("mla_dv4.tile").seq().emit(b);
    };

    // 2-slot double-buffered loop with ZERO `vmcnt(0)` stalls on `bt` when `page >= 64`!
    let itx = amdgpu_dsl::varx(it);
    let t_even = b.bind_i32(itx.clone() << 1);
    let t_odd = b.bind_i32((itx.clone() << 1) + 1);
    let t_next = b.bind_i32((itx.clone() + 1) << 1);

    // ---- Half 0: stage tile `2*it + 1` into slot 1, wait_vm(9) for slot 0, prefetch `pv_p2`, compute tile `2*it` ----
    if fast_pair_page {
        let so_odd = b.add_i32(Opnd::Var(v_so_cur), KT * ROW);
        stage_fast(&mut b, so_odd, 1, Opnd::Var(it));
        b.wait_vm(9);
        b.barrier();
        // Prefetch pair `it + 2`'s block-table entry RIGHT HERE (hidden behind BOTH tile `2*it` AND tile `2*it+1` = ~1500 cycles!)
        let k_p2 = b.bind_i32(ev(k_lo) + ((itx.clone() + 2) << 6));
        let k_p2_cl = b.bind_i32(ev(k_p2).min(ev(k_hi) - 1).max(0).min(ev(maxk)));
        let bvo_p2 = b.bind_i32(ev(k_p2_cl).lshr(page.trailing_zeros() as i32) << 2);
        let pv_p2 = b.buffer_load_f32(r_bt, bvo_p2, bt_so, 0);
        emit_tile_compute(&mut b, 0, t_even, Opnd::Var(it));
        b.wait_lds(0);
        b.barrier();

        // ---- Half 1: stage tile `2*(it + 1)` into slot 0 (using ALREADY-RESOLVED `v_so_nxt`!), wait_vm(9) for slot 1 + `pv_p2`, compute tile `2*it + 1` ----
        let it1 = b.bind_i32(itx.clone() + 1);
        let so_next_pair = b.add_i32(Opnd::Var(v_so_nxt), 0i32);
        stage_fast(&mut b, so_next_pair, 0, Opnd::Val(it1));
        b.wait_vm(9);
        b.barrier();
        emit_tile_compute(&mut b, 1, t_odd, Opnd::Var(it));
        b.wait_lds(0);
        b.barrier();

        // Consume `pv_p2` (issued ~1500 cycles ago -> 0-cycle!) and shift `(v_so_cur, v_so_nxt)`
        let pg_p2 = { let v = b.bitcast_i32(pv_p2); let v = b.bind_i32(ev(v).max(0).min(ev(npages) - 1)); b.read_first_lane(v) };
        let so_p2 = { let v = b.bind_i32((ev(pg_p2) * page + (ev(k_p2_cl) & (page - 1))) * ROW); b.read_first_lane(v) };
        b.set_var(v_so_cur, so_next_pair);
        b.set_var(v_so_nxt, so_p2);
        b.set_var(it, it1);
        let done = b.bind_cond(ev(it1).ge(ev(npair)));
        b.break_if(done);
    } else {
        if page >= KT {
            let k_odd = b.bind_i32(ev(k_lo) + (ev(t_odd) << 5));
            let so_odd = load_tile_so(&mut b, k_odd);
            stage_fast(&mut b, so_odd, 1, Opnd::Var(it));
        } else {
            stage_slow(&mut b, t_odd, 1, Opnd::Var(it));
        }
        b.wait_vm(9);
        b.barrier();
        emit_tile_compute(&mut b, 0, t_even, Opnd::Var(it));
        b.wait_lds(0);
        b.barrier();

        let it1 = b.bind_i32(itx.clone() + 1);
        if page >= KT {
            let k_nxt = b.bind_i32(ev(k_lo) + (ev(t_next) << 5));
            let so_nxt = load_tile_so(&mut b, k_nxt);
            stage_fast(&mut b, so_nxt, 0, Opnd::Val(it1));
        } else {
            stage_slow(&mut b, t_next, 0, Opnd::Val(it1));
        }
        b.wait_vm(9);
        b.barrier();
        emit_tile_compute(&mut b, 1, t_odd, Opnd::Var(it));
        b.wait_lds(0);
        b.barrier();

        b.set_var(it, it1);
        let done = b.bind_cond(ev(it1).ge(ev(npair)));
        b.break_if(done);
    }
    b.end_loop();

    // ---- Epilogue: each wave writes its 128 dims (`DB_W = 8` b128 stores); wave 0 writes LSE ----
    let zf = b.c_f32(0.0);
    let lv = { let z0 = b.c_f32(0.0); b.add_f32(Opnd::Var(l_v), z0) };
    let l_tot = group4(&mut b, lv, false);
    let lbits = b.bitcast_i32(l_tot);
    let pos = b.bind_cond(ev(lbits).gt(0));
    let inv0 = b.rcp_f32(l_tot);
    let inv = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(pos), a: Opnd::Val(inv0), b: Opnd::Val(zf) });
    let row_po = b.bind_i32(((ev(bat) * ev(hq) + ev(head)) * ev(s_n) + ev(z)) * (4 * DV) + (ev(wv) << 9));
    let big = b.c_i32(0x7fff_fff0);
    let po_vo_r = b.bind_i32(ev(row_po) + (ev(grp) << 4));
    let po_vo = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(row_live), a: Opnd::Val(po_vo_r), b: Opnd::Val(big) });
    let r_po = { let n = b.bind_i32((ev(bat) + 1) * ev(hq) * ev(s_n) * (4 * DV)); let n = b.read_first_lane(n); b.buffer_desc_dyn(p_po, n) };
    for db in 0..DB_W {
        let v: Vec<ValueId> = (0..4u8)
            .map(|k| {
                let x = b.frag4_lane(Opnd::Var(ov[db]), k);
                let x = b.bitcast_f32(x);
                let y = b.mul_f32(x, inv);
                b.bitcast_i32(y)
            })
            .collect();
        let f4 = b.frag4(v[0], v[1], v[2], v[3]);
        b.buffer_store_b128(r_po, po_vo, c0, (16 * db as u32) * 4, f4);
    }
    let is_w0 = b.bind_cond(ev(wv).eq(0));
    b.begin_if(is_w0);
    {
        let lg2 = b.log2_f32(l_tot);
        let x = b.add_f32(Opnd::Var(m_v), lg2);
        let ln2 = b.c_f32(std::f32::consts::LN_2);
        let lse0 = b.mul_f32(x, ln2);
        let lse = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(pos), a: Opnd::Val(lse0), b: Opnd::Val(neg_inf) });
        let r_l = { let n = b.bind_i32((ev(bat) + 1) * ev(hq) * ev(s_n) * 4); let n = b.read_first_lane(n); b.buffer_desc_dyn(p_lse, n) };
        let l_vo_r = b.bind_i32(((ev(bat) * ev(hq) + ev(head)) * ev(s_n) + ev(z)) << 2);
        let l_vo = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(row_live), a: Opnd::Val(l_vo_r), b: Opnd::Val(big) });
        b.buffer_store_f32(r_l, l_vo, c0, 0, lse);
    }
    b.end_if();
    let mut f = b.finish();
    f.sched_opts = Some("reorder".to_string());
    f
}