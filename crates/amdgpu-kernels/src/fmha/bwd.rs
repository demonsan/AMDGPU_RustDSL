//! Attention backward, bf16, D = 128 (batch 5 of docs/op-coverage-design.md), FlashAttention-2 split into three kernels without atomics:
//! * `fmha_bwd_dot_hd128_bf16`: Dot[b, h, q] = sum_d dO O (fp32);
//! * `fmha_bwd_dq_hd128_bf16[_causal]`: per 128-query tile (the forward orientation, one query per lane): S^T = K Q^T, P^T = exp(scale S^T -
//!   LSE), dP^T = V dO^T, dS^T = P^T (dP^T - Dot), dQ^T += K^T dS^T; dQ = scale dQ (bf16);
//! * `fmha_bwd_dkdv_hd128_bf16[_causal]`: per 128-key tile (one key per lane), over the queries of every head of the GQA group: S = Q K^T,
//!   P = exp(scale S - LSE), dV += P^T dO, dP = dO V^T, dS = P (dP - Dot), dK += dS^T Q; dK = scale dK.
//!
//! ABI (16-byte slots): 0 q, 1 k, 2 v, 3 do, 4 lse (fp32 [B, H, SQ], natural log, the forward's), 5 dot (fp32 [B, H, SQ]), 6 dq, 7 dk, 8 dv,
//! 9 scale (f32), 10 SQ, 11 SK, 12 H, 13 HK, 14 o (the dot kernel). Q / dO / O / dQ [B, SQ, H, 128], K / V [B, SK, HK, 128], dK / dV per Q head
//! [B, SK, H, 128] (dense),
//! causal = bottom-right (key k visible to query q iff k <= q + SK - SQ).
use amdgpu_stage::components::gqa_kv_head;
use amdgpu_dsl::{CompileProfile, DType, Ext, FnBuilder, Function, MmaKind, MmaShape, MmaTy, Op, Opnd, ValueId, VarId};
use amdgpu_stage::templates::grid;
use amdgpu_stage::templates::pair_ring::PairRing;
use amdgpu_tile::{ev, LdsPlan, Lane, Layout as TLayout, SlotIdx};

const D: i32 = 128;
const ROW: i32 = 2 * D;
const KT: i32 = 64;

fn abi(b: &mut FnBuilder) {
    for (n, i) in [("q", 0u32), ("k", 1), ("v", 2), ("do", 3), ("lse", 4), ("dot", 5), ("dq", 6), ("dk", 7), ("dv", 8), ("o", 14)] {
        b.arg(n, DType::Ptr, 16 * i, 8);
    }
    b.arg("scale", DType::F32, 144, 4);
    for (n, i) in [("SQ", 10u32), ("SK", 11), ("H", 12), ("HK", 13)] {
        b.arg(n, DType::I32, 16 * i, 4);
    }
    b.ka_range(160, 1, 1 << 20);
    b.ka_range(176, 1, 1 << 20);
    b.sym_range("G", 1, 16);
    b.sym_range("B", 1, 1 << 12);
    b.ka_range(208, 1, 64);
    b.ka_is(192, Ext::ka(208) * Ext::sym("G"));
    let (bb, sq, sk, hh, hk) = (Ext::sym("B"), Ext::ka(160), Ext::ka(176), Ext::ka(192), Ext::ka(208));
    for n in ["q", "do", "dq", "o"] {
        b.arg_tensor(n, bb.clone() * sq.clone() * hh.clone() * Ext::c(ROW as i64));
    }
    for n in ["k", "v"] {
        b.arg_tensor(n, bb.clone() * sk.clone() * hk.clone() * Ext::c(ROW as i64));
    }
    // dK / dV per Q head (the vendor convention; a GQA group is summed afterwards)
    for n in ["dk", "dv"] {
        b.arg_tensor(n, bb.clone() * sk.clone() * hh.clone() * Ext::c(ROW as i64));
    }
    for n in ["lse", "dot"] {
        b.arg_tensor(n, bb.clone() * hh.clone() * sq.clone() * Ext::c(4));
    }
}

struct Args {
    p: Vec<ValueId>,
    scale: ValueId,
    sq: ValueId,
    sk: ValueId,
    hq: ValueId,
    hkn: ValueId,
}

fn args(b: &mut FnBuilder) -> Args {
    let p: Vec<ValueId> = [0u32, 1, 2, 3, 4, 5, 6, 7, 8, 14].iter().map(|i| b.let_(Op::KernargPtr { offset: 16 * i })).collect();
    let ki = |b: &mut FnBuilder, i: u32| b.let_(Op::KernargI32 { offset: 16 * i });
    Args { p, scale: b.let_(Op::KernargF32 { offset: 144 }), sq: ki(b, 10), sk: ki(b, 11), hq: ki(b, 12), hkn: ki(b, 13) }
}

/// Dot[b, h, q] = sum_d dO[b, q, h, d] O[b, q, h, d]. Grid (ceil(SQ / 256), H, B), 256 threads = 32 groups of 8 threads,
/// 8 consecutive threads read one contiguous 256-byte row (100% coalesced, 2 x b128 per thread) and reduce via 3 bpermute XOR hops.
pub fn fmha_bwd_dot(name: &str) -> Function {
    let mut b = FnBuilder::new(name, 256);
    b.compile_profile(CompileProfile::Gemm);
    abi(&mut b);
    b.grid_is(0, Ext::ka(160).ceil_div(256));
    b.grid_is(1, Ext::ka(192));
    b.grid_is(2, Ext::sym("B"));
    let a = args(&mut b);
    let (qt, h, bat) = (b.let_(Op::WorkgroupIdX), b.let_(Op::WorkgroupIdY), b.let_(Op::WorkgroupIdZ));
    let tid = b.let_(Op::WorkitemId);
    let lane = b.bind_i32(ev(tid) & 63);
    let grp = b.bind_i32(ev(tid).lshr(3)); // 0..31 (32 row-groups per CTA)
    let l8 = b.bind_i32(ev(tid) & 7);      // 0..7 (8 threads per 256B row: 32B/thread = 2 x b128)
    let is_l0 = b.bind_cond(ev(l8).lt(1));
    let nrow = { let v = b.bind_i32((ev(bat) + 1) * ev(a.sq) * ev(a.hq) * ROW); b.read_first_lane(v) };
    let (r_do, r_o) = (b.buffer_desc_dyn(a.p[3], nrow), b.buffer_desc_dyn(a.p[9], nrow));
    let nl = { let v = b.bind_i32((ev(bat) + 1) * ev(a.hq) * ev(a.sq) << 2); b.read_first_lane(v) };
    let r_dot = b.buffer_desc_dyn(a.p[5], nl);
    let c0 = b.c_i32(0);
    let big = b.c_i32(0x7fff_fff0);
    let bp_addrs: [ValueId; 3] = [
        b.bind_i32((ev(lane) ^ 1) << 2),
        b.bind_i32((ev(lane) ^ 2) << 2),
        b.bind_i32((ev(lane) ^ 4) << 2),
    ];
    let col_off = b.bind_i32(ev(l8) << 4); // 16B per lane -> 8 lanes cover 128B (chunk 0) and +128B (chunk 1)
    let base_row = b.bind_i32((ev(qt) << 8) + ev(grp));
    let batch_q_off = { let v = b.bind_i32(ev(bat) * ev(a.sq)); b.read_first_lane(v) };
    let dot_bh_off = { let v = b.bind_i32((ev(bat) * ev(a.hq) + ev(h)) * ev(a.sq)); b.read_first_lane(v) };
    // 8 rows per group (stride 32 rows): pre-issue loads for 2 rows at a time to hide HBM latency
    for pass in 0..8i32 {
        let row = b.bind_i32(ev(base_row) + 32 * pass);
        let live = b.bind_cond(ev(row).lt(ev(a.sq)));
        let rc = b.bind_i32(ev(row).min(ev(a.sq) - 1));
        let vo = b.bind_i32(((ev(batch_q_off) + ev(rc)) * ev(a.hq) + ev(h)) * ROW + ev(col_off));
        let x0 = b.buffer_load_b128(r_do, vo, c0, 0);
        let y0 = b.buffer_load_b128(r_o, vo, c0, 0);
        let x1 = b.buffer_load_b128(r_do, vo, c0, 128);
        let y1 = b.buffer_load_b128(r_o, vo, c0, 128);
        let mut acc = b.c_f32(0.0);
        for (x, y) in [(x0, y0), (x1, y1)] {
            for w in 0..4u8 {
                let (xw, yw) = (b.frag4_lane(x, w), b.frag4_lane(y, w));
                for hi in [false, true] {
                    let f = |b: &mut FnBuilder, v: ValueId| {
                        let u = b.bitcast_i32(v);
                        let s = if hi { b.bind_i32(ev(u) & (0xffff_0000u32 as i32)) } else { b.bind_i32(ev(u) << 16) };
                        b.bitcast_f32(s)
                    };
                    let (xf, yf) = (f(&mut b, xw), f(&mut b, yw));
                    acc = b.let_(Op::FmaF32(Opnd::Val(xf), Opnd::Val(yf), Opnd::Val(acc)));
                }
            }
        }
        // 8-lane XOR butterfly reduction (zero LDS!)
        for &ba in &bp_addrs {
            let ai = b.bitcast_i32(acc);
            let peer = b.bpermute(ba, ai);
            let pf = b.bitcast_f32(peer);
            acc = b.add_f32(acc, pf);
        }
        let lo_raw = b.bind_i32((ev(dot_bh_off) + ev(row)) << 2);
        let lo_l = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(live), a: Opnd::Val(lo_raw), b: Opnd::Val(big) });
        let lo = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(is_l0), a: Opnd::Val(lo_l), b: Opnd::Val(big) });
        b.buffer_store_f32(r_dot, lo, c0, 0, acc);
    }
    b.finish()
}

/// dQ per 128-query tile (see the module doc). Grid (ceil(SQ / 128), H, B), 4 waves x 32 queries.
pub fn fmha_bwd_dq(name: &str, causal: bool) -> Function {
    let mut b = FnBuilder::new(name, 256);
    b.compile_profile(CompileProfile::Vs128);
    abi(&mut b);
    grid::tile_grid(&mut b, causal, Ext::ka(160).ceil_div(128), Ext::ka(192));
    let a = args(&mut b);
    // causal: longest first - the highest query tile (it sees the most keys) launches first
    let nqt = causal.then(|| { let v = b.bind_i32((ev(a.sq) + 127).lshr(7)); b.read_first_lane(v) });
    let (qt, h, bat) = grid::tile_ids(&mut b, causal, nqt);
    let lane = Lane::new(&mut b);
    // GQA group G = H / HK (power of two): the KV head
    let gqa = {
        // H / HK by shifts (power of two up to 16)
        let mut q = b.c_i32(1);
        for s in 1..=4 {
            let t = b.bind_i32((ev(a.hkn) << s).le(ev(a.hq)).select_i32(1 << s, ev(q)));
            q = t;
        }
        b.read_first_lane(q)
    };
    let hkv = gqa_kv_head(&mut b, h, gqa, "HK");
    let hkv = b.read_first_lane(hkv);
    let half = b.bind_i32(lane.half());
    let row = b.bind_i32((ev(qt) << 7) + (lane.wave() << 5) + lane.j());
    let row_c = b.bind_i32(ev(row).min(ev(a.sq) - 1));
    let c0 = b.c_i32(0);
    let qbytes = { let v = b.bind_i32((ev(bat) + 1) * ev(a.sq) * ev(a.hq) * ROW); b.read_first_lane(v) };
    let kbytes = { let v = b.bind_i32((ev(bat) + 1) * ev(a.sk) * ev(a.hkn) * ROW); b.read_first_lane(v) };
    let (r_q, r_do, r_dq) = (b.buffer_desc_dyn(a.p[0], qbytes), b.buffer_desc_dyn(a.p[3], qbytes), b.buffer_desc_dyn(a.p[6], qbytes));
    let (r_k, r_v) = (b.buffer_desc_dyn(a.p[1], kbytes), b.buffer_desc_dyn(a.p[2], kbytes));
    // Q^T / dO^T fragments (B operand: lane = query, k = d 16 c + 8 h)
    let q_vo = b.bind_i32(((ev(bat) * ev(a.sq) + ev(row_c)) * ev(a.hq) + ev(h)) * ROW + (ev(half) << 4));
    let qf: Vec<ValueId> = (0..8).map(|c| b.buffer_load_b128(r_q, q_vo, c0, (32 * c) as u32)).collect();
    let dof: Vec<ValueId> = (0..8).map(|c| b.buffer_load_b128(r_do, q_vo, c0, (32 * c) as u32)).collect();
    // LSE (natural) -> log2 units, Dot
    let nl = { let v = b.bind_i32((ev(bat) + 1) * ev(a.hq) * ev(a.sq) << 2); b.read_first_lane(v) };
    let (r_l, r_d) = (b.buffer_desc_dyn(a.p[4], nl), b.buffer_desc_dyn(a.p[5], nl));
    let lo = b.bind_i32(((ev(bat) * ev(a.hq) + ev(h)) * ev(a.sq) + ev(row_c)) << 2);
    let lse = b.buffer_load_f32(r_l, lo, c0, 0);
    let dot = b.buffer_load_f32(r_d, lo, c0, 0);
    let l2e = b.c_f32(std::f32::consts::LOG2_E);
    let lse2 = b.mul_f32(lse, l2e);
    let csc = b.mul_f32(a.scale, l2e);
    let nlse = { let z = b.c_f32(0.0); b.sub_f32(z, lse2) };

    // LDS: K / V rings (2 x 16 KB), both XOR-swizzled (16-byte chunk c of key k at c ^ (k % 16))
    let mut lds = LdsPlan::new();
    let ks = lds.ring("K", (KT * ROW) as i64, 2, TLayout::Linear);
    let vs = lds.ring("V", (KT * ROW) as i64, 2, TLayout::Linear);
    lds.commit(&mut b);
    let k_so0 = { let v = b.bind_i32((ev(bat) * ev(a.sk) * ev(a.hkn) + ev(hkv)) * ROW); b.read_first_lane(v) };
    let kseq = { let v = b.bind_i32(ev(a.hkn) * ROW); b.read_first_lane(v) };
    let l16 = b.bind_i32(lane.lane() & 15);
    let dvo: Vec<ValueId> = (0..4)
        .map(|i| {
            let key = b.bind_i32(((lane.wave() + 4 * i) << 2) + lane.lane().lshr(4));
            b.bind_i32(ev(key) * ev(kseq) + ((ev(l16) ^ (ev(key) & 15)) << 4))
        })
        .collect();
    let stage = |b: &mut FnBuilder, tile: ValueId, slot: i32, gen: Opnd| {
        let so = { let v = b.bind_i32(ev(k_so0) + ev(tile) * KT * ev(kseq)); b.read_first_lane(v) };
        for (sh, r) in [(&ks, r_k), (&vs, r_v)] {
            let base = sh.base as i32 + slot * KT * ROW;
            sh.at(&SlotIdx::new(slot, gen.clone())).write(b, |b| {
                for (i, v) in dvo.iter().enumerate() {
                    let m0 = { let x = b.bind_i32(((lane.wave() + 4 * i as i32) << 10) + base); b.read_first_lane(x) };
                    b.buffer_load_lds_b128(r, *v, so, m0, 0);
                }
            });
        }
    };
    // per-lane read offsets: K / V rows as A operands (key l % 32, chunk (2 c + h) ^ (l % 16)); K^T by tr_b16 (key row 8 r + 4 h + s / 4,
    // s = l % 16; dims 32 e + 16 ((l % 32) / 16) + 4 (s % 4), swizzled)
    let kr: Vec<ValueId> = (0..8).map(|c| b.bind_i32(lane.j() * ROW + (((ev(half) + 2 * c) ^ (lane.lane() & 15)) << 4))).collect();
    let ktr: Vec<Vec<ValueId>> = (0..4)
        .map(|e| {
            (0..2)
                .map(|r| {
                    let krow = b.bind_i32(8 * r + ev(half) * 4 + (lane.lane() & 15).lshr(2));
                    let dim = b.bind_i32(32 * e + ((lane.lane() & 31).lshr(4) << 4) + ((lane.lane() & 3) << 2));
                    b.bind_i32(ev(krow) * ROW + (((ev(dim).lshr(3) ^ ev(krow)) & 15) << 4) + ((lane.lane() & 1) << 3))
                })
                .collect()
        })
        .collect();
    // key range: causal keys <= last query of the tile + SK - SQ
    let kv_end = if causal {
        let v = b.bind_i32((((ev(qt) + 1) << 7) - 1 + ev(a.sk) - ev(a.sq) + 1).min(ev(a.sk)).max(0));
        b.read_first_lane(v)
    } else {
        a.sk
    };
    let npair = { let v = b.bind_i32((ev(kv_end) + 127).lshr(7)); b.read_first_lane(v) };
    let lim = b.bind_i32(if causal { (ev(row) + ev(a.sk) - ev(a.sq)).min(ev(a.sk) - 1) } else { ev(a.sk) - 1 });
    // the wave's smallest limit (its first query row; wave-uniform)
    let lim_min = {
        let v = b.bind_i32(if causal { ((ev(qt) << 7) + (lane.wave() << 5) + ev(a.sk) - ev(a.sq)).min(ev(a.sk) - 1) } else { ev(a.sk) - 1 });
        b.read_first_lane(v)
    };
    let neg_inf = b.c_f32(f32::NEG_INFINITY);
    let kind = MmaKind::new(MmaShape::M32N32K16, MmaTy::Bf16);
    let zero16 = b.frag_zero(DType::Frag16);

    let any = b.bind_cond(ev(npair).gt(0));
    b.begin_if(Opnd::Val(any));
    let t0 = b.c_i32(0);
    stage(&mut b, t0, 0, Opnd::I32(0));
    let mut inits: Vec<(DType, Opnd)> = vec![(DType::I32, Opnd::I32(0))];
    inits.extend((0..8).map(|_| (DType::Frag16, Opnd::Val(zero16))));
    let vars = b.begin_loop(&inits);
    let it = vars[0];
    let dqv: Vec<VarId> = vars[1..5].to_vec();
    let sv_vars: Vec<VarId> = vars[5..7].to_vec();
    let dp_vars: Vec<VarId> = vars[7..9].to_vec();
    // the 2-slot K / V ring over key-tile pairs (L2 template T1, `PairRing`)
    let ring = PairRing { npair, first: None, stage_region: None, next_first: false };
    ring.run(&mut b, it, &stage, |b, slot, tile| {
        let kbase = ks.base as i32 + slot * KT * ROW;
        let vbase = vs.base as i32 + slot * KT * ROW;
        let (kslot, vslot) = (ks.at(&SlotIdx::new(slot, Opnd::Var(it))), vs.at(&SlotIdx::new(slot, Opnd::Var(it))));
        // S^T = K Q^T, dP^T = V dO^T (2 blocks of 32 keys)
        for c in 0..8usize {
            kslot.read(b, |b| {
                for sb in 0..2usize {
                    let ad = b.bind_i32(ev(kr[c]) + kbase + sb as i32 * 32 * ROW);
                    let kf = b.load_lds_b128(ad);
                    b.var_mfma(sv_vars[sb], kind, kf, qf[c], c == 0);
                }
            });
            vslot.read(b, |b| {
                for sb in 0..2usize {
                    let ad = b.bind_i32(ev(kr[c]) + vbase + sb as i32 * 32 * ROW);
                    let vf = b.load_lds_b128(ad);
                    b.var_mfma(dp_vars[sb], kind, vf, dof[c], c == 0);
                }
            });
        }
        // P^T = exp2(csc S - lse2) (masked keys 0), dS^T = P^T (dP^T - Dot). The key mask only on the tiles that reach the wave's smallest
        // limit (uniform branch): masked S = -inf in place (P = 0); the other tiles carry no per-element compare / select
        let key0 = b.bind_i32(ev(tile) * KT + (ev(half) << 2));
        let partial = b.bind_cond((ev(tile) * KT + (KT - 1)).gt(ev(lim_min)));
        b.begin_if(Opnd::Val(partial));
        for sb in 0..2usize {
            for r in 0..16u8 {
                let off = 32 * sb as i32 + 8 * (r as i32 / 4) + (r as i32 % 4);
                let s = b.frag16_lane(Opnd::Var(sv_vars[sb]), r);
                let s = b.bitcast_f32(s);
                let keep = b.bind_cond((ev(key0) + off).le(ev(lim)));
                let y = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(keep), a: Opnd::Val(s), b: Opnd::Val(neg_inf) });
                b.var_set_lane(sv_vars[sb], r, y);
            }
        }
        b.end_if();
        let mut ds: Vec<ValueId> = Vec::with_capacity(32);
        for sb in 0..2usize {
            for r in 0..16u8 {
                let s = b.frag16_lane(Opnd::Var(sv_vars[sb]), r);
                let s = b.bitcast_f32(s);
                let t = b.let_(Op::FmaF32(Opnd::Val(s), Opnd::Val(csc), Opnd::Val(nlse)));
                let p = b.exp2_f32(t);
                let dp = b.frag16_lane(Opnd::Var(dp_vars[sb]), r);
                let dp = b.bitcast_f32(dp);
                let x = b.sub_f32(dp, dot);
                ds.push(b.mul_f32(p, x));
            }
        }
        // dQ^T += K^T dS^T: 4 steps of 16 keys x 4 blocks of 32 d
        kslot.read(b, |b| {
            for t in 0..4usize {
                let (sb, tt) = (t / 2, t % 2);
                let i0 = 16 * sb + 8 * tt;
                let w: Vec<ValueId> = (0..4).map(|j| b.cvt_pk_bf16_f32(ds[i0 + 2 * j], ds[i0 + 2 * j + 1])).collect();
                let pf = b.pack4(w[0], w[1], w[2], w[3]);
                for e in 0..4usize {
                    let a0 = b.bind_i32(ev(ktr[e][0]) + kbase + (32 * sb as i32 + 16 * tt as i32) * ROW);
                    let a1 = b.bind_i32(ev(ktr[e][1]) + kbase + (32 * sb as i32 + 16 * tt as i32) * ROW);
                    let kf = b.load_lds_tr_b16x2(a0, a1);
                    b.var_mfma(dqv[e], kind, kf, pf, false);
                }
            }
        });
    });
    b.end_loop();
    // dQ = scale dQ^T^T (bf16, 4 consecutive d per 8-byte store)
    let live = b.bind_cond(ev(row).lt(ev(a.sq)));
    let big = b.c_i32(0x7fff_fff0);
    let o_vo = b.bind_i32(((ev(bat) * ev(a.sq) + ev(row)) * ev(a.hq) + ev(h)) * ROW + (ev(half) << 3));
    let o_vo = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(live), a: Opnd::Val(o_vo), b: Opnd::Val(big) });
    for e in 0..4usize {
        for u in 0..4u8 {
            let v: Vec<ValueId> = (0..4u8)
                .map(|k| {
                    let x = b.frag16_lane(Opnd::Var(dqv[e]), 4 * u + k);
                    let x = b.bitcast_f32(x);
                    b.mul_f32(x, a.scale)
                })
                .collect();
            let w0 = b.cvt_pk_bf16_f32(v[0], v[1]);
            let w1 = b.cvt_pk_bf16_f32(v[2], v[3]);
            let f2 = b.frag2(w0, w1);
            b.buffer_store_b64(r_dq, o_vo, c0, ((32 * e as u32) + 8 * u as u32) * 2, f2);
        }
    }
    b.end_if();
    let mut f = b.finish();
    // (as dkdv: Vs128 + the scheduler tokens; dq 224 -> 222 us)
    f.sched_opts = Some("ldsink=1,wsink,ldahead32=1".to_string());
    f
}

/// dK / dV per 128-key tile and query head (dK, dV written per Q head [B, SK, H, 128] like the vendor: the host / a reduce sums a GQA group).
/// Grid (ceil(SK / 128), H, B), 4 waves x 32 keys; loop over 64-query tiles (Q and dO through a 2-slot LDS ring).
/// Causal launch order: LONGEST FIRST. The hardware takes workgroups in linear-id order and deals them to the 8 XCDs round-robin (32 CUs each, one CTA per CU at a time at this register budget). With the tile
/// index on x (fastest) the long and short tiles interleave in every XCD queue and a long tile can start late: at 512 CTAs on 256 CUs the causal dkdv took 244 us where longest-first takes 144 us (the same dispatch
/// model reproduces both: 237 vs 126 us; per-pair cost measured by ATT is the same isolated and under full load). So the causal kernels launch (H, B, tiles) with the tile index slowest and the heaviest tile first
/// (dq: the highest query tile, dkdv: key tile 0). Non-causal tiles have equal work: unchanged (tiles, H, B).
pub fn fmha_bwd_dkdv(name: &str, causal: bool) -> Function {
    let mut b = FnBuilder::new(name, 256);
    b.compile_profile(CompileProfile::Vs128);
    abi(&mut b);
    let lpt = causal;   // longest first (see above)
    grid::tile_grid(&mut b, lpt, Ext::ka(176).ceil_div(128), Ext::ka(192));
    // (sched's per-region strategies - reorder,ldshoist on the MFMA regions, reorder,hzfill on softmax / pack: 139.5 -> 114.4 us on the Gemm profile -
    // measured 102.2 vs 98.0 us on top of the Vs128 profile + tokens below: not declared; the region markers stay)

    let a = args(&mut b);
    // causal: longest first - key tile 0 (it sees the most queries) launches first
    let (kt0, h, bat) = grid::tile_ids(&mut b, lpt, None);
    let lane = Lane::new(&mut b);
    let gqa = {
        let mut q = b.c_i32(1);
        for s in 1..=4 {
            let t = b.bind_i32((ev(a.hkn) << s).le(ev(a.hq)).select_i32(1 << s, ev(q)));
            q = t;
        }
        b.read_first_lane(q)
    };
    let hkv = gqa_kv_head(&mut b, h, gqa, "HK");
    let hkv = b.read_first_lane(hkv);
    let half = b.bind_i32(lane.half());
    // LDS: Q / dO rings (2 x 16 KB), XOR-swizzled rows
    let mut lds = LdsPlan::new();
    let qs = lds.ring("Q", (KT * ROW) as i64, 2, TLayout::Linear);
    let ds_ = lds.ring("dO", (KT * ROW) as i64, 2, TLayout::Linear);
    // the tile's LSE / Dot (64 queries x 4 bytes each), staged with Q / dO: a private copy per wave (512 bytes: LSE, then Dot)
    let lds_ld = lds.ring("LD", 4 * 2 * KT as i64 * 4, 2, TLayout::Linear);
    lds.commit(&mut b);
    let kt = kt0;
    {
    let key = b.bind_i32((ev(kt) << 7) + (lane.wave() << 5) + lane.j());
    let key_c = b.bind_i32(ev(key).min(ev(a.sk) - 1));
    let c0 = b.c_i32(0);
    let qbytes = { let v = b.bind_i32((ev(bat) + 1) * ev(a.sq) * ev(a.hq) * ROW); b.read_first_lane(v) };
    let kbytes = { let v = b.bind_i32((ev(bat) + 1) * ev(a.sk) * ev(a.hkn) * ROW); b.read_first_lane(v) };
    let dkbytes = { let v = b.bind_i32((ev(bat) + 1) * ev(a.sk) * ev(a.hq) * ROW); b.read_first_lane(v) };
    let (r_q, r_do) = (b.buffer_desc_dyn(a.p[0], qbytes), b.buffer_desc_dyn(a.p[3], qbytes));
    let (r_k, r_v) = (b.buffer_desc_dyn(a.p[1], kbytes), b.buffer_desc_dyn(a.p[2], kbytes));
    let (r_dk, r_dv) = (b.buffer_desc_dyn(a.p[7], dkbytes), b.buffer_desc_dyn(a.p[8], dkbytes));
    // K / V fragments (B operands: lane = key, k = d 16 c + 8 h)
    // K and V fragments stay in VGPRs (64 VGPRs; zero extra VMEM in loop!).
    let k_vo = b.bind_i32(((ev(bat) * ev(a.sk) + ev(key_c)) * ev(a.hkn) + ev(hkv)) * ROW + (ev(half) << 4));
    let kf: Vec<ValueId> = (0..8).map(|c| b.buffer_load_b128(r_k, k_vo, c0, (32 * c) as u32)).collect();
    let vf: Vec<ValueId> = (0..8).map(|c| b.buffer_load_b128(r_v, k_vo, c0, (32 * c) as u32)).collect();
    let nl = { let v = b.bind_i32((ev(bat) + 1) * ev(a.hq) * ev(a.sq) << 2); b.read_first_lane(v) };
    let (r_l, r_d) = (b.buffer_desc_dyn(a.p[4], nl), b.buffer_desc_dyn(a.p[5], nl));
    let l_so = { let v = b.bind_i32((ev(bat) * ev(a.hq) + ev(h)) * ev(a.sq) << 2); b.read_first_lane(v) };
    let l2e = b.c_f32(std::f32::consts::LOG2_E);
    let csc = b.mul_f32(a.scale, l2e);

    let q_so0 = { let v = b.bind_i32((ev(bat) * ev(a.sq) * ev(a.hq) + ev(h)) * ROW); b.read_first_lane(v) };
    let qseq = { let v = b.bind_i32(ev(a.hq) * ROW); b.read_first_lane(v) };
    let l16 = b.bind_i32(lane.lane() & 15);
    let dvo: Vec<ValueId> = (0..4)
        .map(|i| {
            let r = b.bind_i32(((lane.wave() + 4 * i) << 2) + lane.lane().lshr(4));
            // rows past SQ read inside the batch (finite data; their P is masked to 0)
            b.bind_i32(ev(r) * ev(qseq) + ((ev(l16) ^ (ev(r) & 15)) << 4))
        })
        .collect();
    let ld_vo = b.bind_i32(lane.lane() << 2);
    let stage = |b: &mut FnBuilder, tile: ValueId, slot: i32, gen: Opnd| {
        // LSE / Dot of the tile: one 4-byte DMA per lane each (lane = query), into this wave's private 512 bytes of the slot
        {
            let lso = { let v = b.bind_i32(ev(l_so) + (ev(tile) * KT << 2)); b.read_first_lane(v) };
            let base = lds_ld.base as i32 + slot * 4 * 2 * KT * 4;
            lds_ld.at(&SlotIdx::new(slot, gen.clone())).write(b, |b| {
                for (j, r) in [r_l, r_d].into_iter().enumerate() {
                    let m0 = { let x = b.bind_i32((lane.wave() << 9) + base + (j as i32) * KT * 4); b.read_first_lane(x) };
                    b.buffer_load_lds_b32(r, ld_vo, lso, m0, 0);
                }
            });
        }
        let so = { let v = b.bind_i32(ev(q_so0) + ev(tile) * KT * ev(qseq)); b.read_first_lane(v) };
        for (sh, r) in [(&qs, r_q), (&ds_, r_do)] {
            let base = sh.base as i32 + slot * KT * ROW;
            sh.at(&SlotIdx::new(slot, gen.clone())).write(b, |b| {
                for (i, v) in dvo.iter().enumerate() {
                    let m0 = { let x = b.bind_i32(((lane.wave() + 4 * i as i32) << 10) + base); b.read_first_lane(x) };
                    b.buffer_load_lds_b128(r, *v, so, m0, 0);
                }
            });
        }
    };
    let rr: Vec<ValueId> = (0..8).map(|c| b.bind_i32(lane.j() * ROW + (((ev(half) + 2 * c) ^ (lane.lane() & 15)) << 4))).collect();
    let tr: Vec<Vec<ValueId>> = (0..4)
        .map(|e| {
            (0..2)
                .map(|r| {
                    let krow = b.bind_i32(8 * r + ev(half) * 4 + (lane.lane() & 15).lshr(2));
                    let dim = b.bind_i32(32 * e + ((lane.lane() & 31).lshr(4) << 4) + ((lane.lane() & 3) << 2));
                    b.bind_i32(ev(krow) * ROW + (((ev(dim).lshr(3) ^ ev(krow)) & 15) << 4) + ((lane.lane() & 1) << 3))
                })
                .collect()
        })
        .collect();
    // query range: causal queries q >= key - (SK - SQ) for the first key of the CTA
    let qt0 = if causal {
        let v = b.bind_i32(((ev(kt) << 7) - ev(a.sk) + ev(a.sq)).max(0).lshr(6));
        b.read_first_lane(v)
    } else {
        b.c_i32(0)
    };
    let npair = { let v = b.bind_i32((((ev(a.sq) + (KT - 1)).lshr(6) - ev(qt0)).max(0) + 1).lshr(1)); b.read_first_lane(v) };
    let qoff = b.bind_i32(ev(a.sk) - ev(a.sq));
    // the wave's largest key (wave-uniform) and the masking constants
    let kmax_w = { let v = b.bind_i32(ev(key) - lane.j() + 31); b.read_first_lane(v) };
    let neg_inf = b.c_f32(f32::NEG_INFINITY);
    let nl2e = b.c_f32(-std::f32::consts::LOG2_E);
    let kind = MmaKind::new(MmaShape::M32N32K16, MmaTy::Bf16);
    let zero16 = b.frag_zero(DType::Frag16);
    let big = b.c_i32(0x7fff_fff0);
    let live = b.bind_cond(ev(key).lt(ev(a.sk)));
    let o_vo = b.bind_i32(((ev(bat) * ev(a.sk) + ev(key)) * ev(a.hq) + ev(h)) * ROW + (ev(half) << 3));
    let o_vo = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(live), a: Opnd::Val(o_vo), b: Opnd::Val(big) });

    let mut inits: Vec<(DType, Opnd)> = vec![(DType::I32, Opnd::I32(0))];
    // Reuse a SINGLE pair of 32x32 scratch accumulators `tmp_vars[0..2]` for S (Phase 1) then dP (Phase 2),
    // keeping total VGPR + AGPR <= 256 so `fmha_bwd_dkdv` runs at 2 CTAs/CU = 8 waves/CU (2x occupancy)!
    inits.extend((0..10).map(|_| (DType::Frag16, Opnd::Val(zero16))));
    let any = b.bind_cond(ev(npair).gt(0));
    b.begin_if(Opnd::Val(any));
    stage(&mut b, qt0, 0, Opnd::I32(0));
    let vars = b.begin_loop(&inits);
    let it = vars[0];
    let dkv: Vec<VarId> = vars[1..5].to_vec();
    let dvv: Vec<VarId> = vars[5..9].to_vec();
    let tmp_vars: Vec<VarId> = vars[9..11].to_vec();
    for v in dkv.iter().chain(dvv.iter()) {
        b.pin_agpr(*v);
    }
    // the 2-slot Q / dO / LSE-Dot ring over query-tile pairs (L2 template T1, `PairRing`)
    let ring = PairRing { npair, first: Some(qt0), stage_region: Some("dkdv_stage"), next_first: false };
    ring.run(&mut b, it, &stage, |b, slot, tile| {
        let qbase = qs.base as i32 + slot * KT * ROW;
        let dbase = ds_.base as i32 + slot * KT * ROW;
        let (qsl, dsl) = (qs.at(&SlotIdx::new(slot, Opnd::Var(it))), ds_.at(&SlotIdx::new(slot, Opnd::Var(it))));
        let ldb = b.bind_i32((lane.wave() << 9) + (ev(half) << 4) + (lds_ld.base as i32 + slot * 4 * 2 * KT * 4));
        let ldsl = lds_ld.at(&SlotIdx::new(slot, Opnd::Var(it)));

        // ---- Phase 1: S = Q K^T -> mask -> P (bf16 packed `p[0..16]`) -> dV += dO^T P ----
        b.weave_region_begin("dkdv_s_mma");
        for c in 0..8usize {
            qsl.read(b, |b| {
                for sb in 0..2usize {
                    let ad = b.bind_i32(ev(rr[c]) + qbase + sb as i32 * 32 * ROW);
                    let x = b.load_lds_b128(ad);
                    b.var_mfma(tmp_vars[sb], kind, x, kf[c], c == 0);
                }
            });
        }
        b.weave_region_end();

        b.weave_region_begin("dkdv_p_pack");
        let q0 = b.bind_i32(ev(tile) * KT + (ev(half) << 2));
        let qhi = b.bind_i32(ev(a.sq) - ev(q0));
        let dlo = b.bind_i32(ev(key) - ev(qoff) - ev(q0));
        let tail = b.bind_i32((ev(tile) * KT + (KT - 1)).ge(ev(a.sq)).select_i32(1, 0));
        let diag = if causal { b.bind_i32((ev(tile) * KT).lt(ev(kmax_w) - ev(qoff)).select_i32(1, 0)) } else { b.bind_i32(amdgpu_dsl::I32::c(0)) };
        let partial = b.bind_cond((ev(tail) + ev(diag)).gt(0));
        b.begin_if(Opnd::Val(partial));
        for sb in 0..2usize {
            for r in 0..16u8 {
                let cst = 32 * sb as i32 + 8 * (r as i32 / 4) + (r as i32 % 4);
                let s = b.frag16_lane(Opnd::Var(tmp_vars[sb]), r);
                let s = b.bitcast_f32(s);
                let in_q = b.bind_cond(amdgpu_dsl::I32::c(cst).lt(ev(qhi)));
                let y = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(in_q), a: Opnd::Val(s), b: Opnd::Val(neg_inf) });
                let y = if causal {
                    let in_k = b.bind_cond(amdgpu_dsl::I32::c(cst).ge(ev(dlo)));
                    b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(in_k), a: Opnd::Val(y), b: Opnd::Val(neg_inf) })
                } else {
                    y
                };
                b.var_set_lane(tmp_vars[sb], r, y);
            }
        }
        b.end_if();
        let mut p: Vec<ValueId> = Vec::with_capacity(16);
        ldsl.read(b, |b| {
            for sb in 0..2usize {
                for g in 0..4usize {
                    let a0 = b.bind_i32(ev(ldb) + ((32 * sb + 8 * g) * 4) as i32);
                    let lv = b.load_lds_b128(a0);
                    let mut pg: Vec<ValueId> = Vec::with_capacity(4);
                    for u in 0..4usize {
                        let r = (4 * g + u) as u8;
                        let lse = { let x = b.frag4_lane(lv, u as u8); b.bitcast_f32(x) };
                        let s = b.frag16_lane(Opnd::Var(tmp_vars[sb]), r);
                        let s = b.bitcast_f32(s);
                        let nlse2 = b.mul_f32(lse, nl2e);
                        let x = b.let_(Op::FmaF32(Opnd::Val(s), Opnd::Val(csc), Opnd::Val(nlse2)));
                        pg.push(b.exp2_f32(x));
                    }
                    p.push(b.cvt_pk_bf16_f32(pg[0], pg[1]));
                    p.push(b.cvt_pk_bf16_f32(pg[2], pg[3]));
                }
            }
        });
        b.weave_region_end();

        b.weave_region_begin("dkdv_dv_mma");
        dsl.read(b, |b| {
            for t in 0..4usize {
                let (sb, tt) = (t / 2, t % 2);
                let w0 = 8 * sb + 4 * tt;
                let bf = b.frag4(p[w0], p[w0 + 1], p[w0 + 2], p[w0 + 3]);
                for e in 0..4usize {
                    let a0 = b.bind_i32(ev(tr[e][0]) + dbase + (32 * sb as i32 + 16 * tt as i32) * ROW);
                    let a1 = b.bind_i32(ev(tr[e][1]) + dbase + (32 * sb as i32 + 16 * tt as i32) * ROW);
                    let af = b.load_lds_tr_b16x2(a0, a1);
                    b.var_mfma(dvv[e], kind, af, bf, false);
                }
            }
        });
        b.weave_region_end();

        // ---- Phase 2: dP = dO V^T (reusing `tmp_vars[0..2]`!) -> dS -> dK += Q^T dS ----
        b.weave_region_begin("dkdv_dp_mma");
        for c in 0..8usize {
            dsl.read(b, |b| {
                for sb in 0..2usize {
                    let ad = b.bind_i32(ev(rr[c]) + dbase + sb as i32 * 32 * ROW);
                    let x = b.load_lds_b128(ad);
                    b.var_mfma(tmp_vars[sb], kind, x, vf[c], c == 0);
                }
            });
        }
        b.weave_region_end();

        b.weave_region_begin("dkdv_ds_pack");
        let mut dsv: Vec<ValueId> = Vec::with_capacity(16);
        ldsl.read(b, |b| {
            for sb in 0..2usize {
                for g in 0..4usize {
                    let a1 = b.bind_i32(ev(ldb) + KT * 4 + ((32 * sb + 8 * g) * 4) as i32);
                    let dv = b.load_lds_b128(a1);
                    let mut dg: Vec<ValueId> = Vec::with_capacity(4);
                    for u in 0..4usize {
                        let r = (4 * g + u) as u8;
                        let dot = { let x = b.frag4_lane(dv, u as u8); b.bitcast_f32(x) };
                        let dp = b.frag16_lane(Opnd::Var(tmp_vars[sb]), r);
                        let dp = b.bitcast_f32(dp);
                        let pw = p[8 * sb + 2 * g + (u / 2)];
                        let pu = b.bitcast_i32(pw);
                        let pbits = if u % 2 == 0 { b.bind_i32(ev(pu) << 16) } else { b.bind_i32(ev(pu) & (0xffff_0000u32 as i32)) };
                        let pv = b.bitcast_f32(pbits);
                        let y = b.sub_f32(dp, dot);
                        dg.push(b.mul_f32(pv, y));
                    }
                    dsv.push(b.cvt_pk_bf16_f32(dg[0], dg[1]));
                    dsv.push(b.cvt_pk_bf16_f32(dg[2], dg[3]));
                }
            }
        });
        b.weave_region_end();

        b.weave_region_begin("dkdv_dk_mma");
        qsl.read(b, |b| {
            for t in 0..4usize {
                let (sb, tt) = (t / 2, t % 2);
                let w0 = 8 * sb + 4 * tt;
                let bf = b.frag4(dsv[w0], dsv[w0 + 1], dsv[w0 + 2], dsv[w0 + 3]);
                for e in 0..4usize {
                    let a0 = b.bind_i32(ev(tr[e][0]) + qbase + (32 * sb as i32 + 16 * tt as i32) * ROW);
                    let a1 = b.bind_i32(ev(tr[e][1]) + qbase + (32 * sb as i32 + 16 * tt as i32) * ROW);
                    let af = b.load_lds_tr_b16x2(a0, a1);
                    b.var_mfma(dkv[e], kind, af, bf, false);
                }
            }
        });
        b.weave_region_end();
    });
    b.end_loop();
    // dK = scale dK^T^T, dV (bf16; lane = key, 4 consecutive d per 8-byte store)
    for (acc, r_out, sc) in [(&dkv, r_dk, Some(a.scale)), (&dvv, r_dv, None)] {
        for e in 0..4usize {
            for u in 0..4u8 {
                let v: Vec<ValueId> = (0..4u8)
                    .map(|k| {
                        let x = b.frag16_lane(Opnd::Var(acc[e]), 4 * u + k);
                        let x = b.bitcast_f32(x);
                        match sc { Some(s) => b.mul_f32(x, s), None => x }
                    })
                    .collect();
                let w0 = b.cvt_pk_bf16_f32(v[0], v[1]);
                let w1 = b.cvt_pk_bf16_f32(v[2], v[3]);
                let f2 = b.frag2(w0, w1);
                b.buffer_store_b64(r_out, o_vo, c0, ((32 * e as u32) + 8 * u as u32) * 2, f2);
            }
        }
    }
    b.else_();
    // no visible query: dK = dV = 0
    {
        let zw = b.c_i32(0);
        let f2 = b.frag2(zw, zw);
        for r_out in [r_dk, r_dv] {
            for e in 0..4u32 {
                for u in 0..4u32 {
                    b.buffer_store_b64(r_out, o_vo, c0, (32 * e + 8 * u) * 2, f2);
                }
            }
        }
    }
    b.end_if();
    }
    let mut f = b.finish();
    f.sched_opts = Some("ldsink=1,wsink,ldahead32=1".to_string());
    f
}

