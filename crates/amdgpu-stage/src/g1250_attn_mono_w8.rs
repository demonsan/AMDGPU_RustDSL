//! `gfx1250` `256`-thread (`8` waves/WG = `2` waves/SIMD, `<= 512` VGPRs/wave via `s_set_vgpr_msb`)
//! persistent Attention Mono stage implementations (`dsv41_attn_mono_g1250*_w8`).
//!
//! Exploits `gfx1250`'s `1,024`-VGPR physical register file per SIMD (`2` co-resident waves x `512` VGPRs = `100%` pool utilization)
//! while maintaining `100%` persistent co-residency of all `256` `(16, 1, 1)` hardware-cluster workgroups:
//! * Eliminates `wave_k` 2-half cross-wave LDS reduction in all 4 MXFP8 GEMM stages (`w_depth = 4`, `67.5 KiB` 1-way transpose).
//! * Eliminates cross-wave `MLA_EXCHANGE` softmax barriers and `windowed_p` inner-loop barriers in `bm128` MLA (`1` wave/token `QK^T`, `128`-VGPR `4x4` `PV` tile).

use amdgpu_dsl::{
    CachePolicy, CmpPred, CmpTy, DType, DppAluOp, FnBuilder, MemTy, Op, Opnd, TensorTile, UnOp, ValueId,
    WmmaKind, WmmaScale,
};
use amdgpu_tile::ev;
use amdgpu_tile::mx::{block32_e8m0, MxDtype, MxRoundMode};
use amdgpu_tile::prims::bf16x8_to_f32;
use amdgpu_tile::shared::SlotIdx;
use amdgpu_tile::tileop::group_allreduce_w;

use crate::g1250_attn_mono::{
    cluster_quad_mask, cond_and, cond_or, decompose_f32x4_hilo, desc_rows_dyn, emit_cluster_sync,
    emit_mhc_sinkhorn_wave, emit_stamp, f32_lane, frag4_f32, lds_addr_off, load_lds_b128_off, load_mxfp8_a_row,
    rotate_bf16, scr_load_c, scr_store_c,
    sel_f32, sel_i32, swap_lane16_f32, win_store_c, MonoCtx, COLD_NT, KA_ATTN_NORM_W, KA_ATTN_SINK, KA_COMB_MIX,
    KA_COS_SIN, KA_FFN_NORM_W, KA_HC_ATTN_FN, KA_HC_ATTN_SB, KA_HC_FFN_FN, KA_HC_FFN_SB, KA_H_IN, KA_H_OUT,
    KA_KV_IDX_P, KA_KV_IDX_W, KA_KV_POOL, KA_POSITIONS, KA_POST_MIX, KA_PRE_MIX, KA_QK_NORM_W, KA_SUB_PREV,
    KA_SWA_SLOTS, KA_WIN_KV, KA_WO_A_S, KA_WO_A_W, KA_WO_B_S, KA_WO_B_W, KA_WQKV_A_S, KA_WQKV_A_W, KA_WQ_B_S,
    KA_WQ_B_W, KA_X_FFN, MAX_BM, MHC_WG_STRIDE, MONO_TDM_CPOL, OOB_OFF, RW_DEV, SCR_GATES_MID, SCR_H_MID,
    SCR_MHC_CLUS, SCR_MHC_PART, SCR_QKV_PART, SCR_QR_FP8, SCR_QR_SCALE, SCR_Q_ROPED, SCR_ROPE, SCR_X_FP8, SCR_X_SCALE,
    SCR_Y_WOA_FP8, SCR_Y_WOA_SCALE, WOA_BYTES, WOB_BYTES,
};
use crate::g1250_rows::pack_bf16x8;

pub const MONO_W8_THREADS: u32 = 256;

pub fn emit_mhc_delayed_seam_w8(b: &mut FnBuilder, cx: &mut MonoCtx, is_stage0: bool) {
    let p_fn = b.let_(Op::KernargPtr { offset: if is_stage0 { KA_HC_ATTN_FN } else { KA_HC_FFN_FN } });
    let p_sb = b.let_(Op::KernargPtr { offset: if is_stage0 { KA_HC_ATTN_SB } else { KA_HC_FFN_SB } });
    let p_gam = b.let_(Op::KernargPtr { offset: if is_stage0 { KA_ATTN_NORM_W } else { KA_FFN_NORM_W } });
    let r_fn = b.buffer_desc(p_fn, 24 * 20480 * 4);
    let r_sb = b.buffer_desc(p_sb, 27 * 4);
    let r_gam = b.buffer_desc(p_gam, 5120 * 2);
    let r_part = cx.scratch_desc(b, SCR_MHC_PART, 160 * MHC_WG_STRIDE);
    let r_clus = cx.scratch_desc(b, SCR_MHC_CLUS, 10 * MHC_WG_STRIDE);

    let (r_hin, r_sub0, r_wob_k, r_pre, r_post, r_comb, r_gates_mid, r_hout) = if is_stage0 {
        let ph = b.let_(Op::KernargPtr { offset: KA_H_IN });
        let ps = b.let_(Op::KernargPtr { offset: KA_SUB_PREV });
        let ppre = b.let_(Op::KernargPtr { offset: KA_PRE_MIX });
        let ppost = b.let_(Op::KernargPtr { offset: KA_POST_MIX });
        let pcomb = b.let_(Op::KernargPtr { offset: KA_COMB_MIX });
        (
            desc_rows_dyn(b, ph, cx.m_rows, 4 * 5120 * 2),
            Some(desc_rows_dyn(b, ps, cx.m_rows, 5120 * 2)),
            None,
            Some(desc_rows_dyn(b, ppre, cx.m_rows, 16)),
            Some(desc_rows_dyn(b, ppost, cx.m_rows, 16)),
            Some(desc_rows_dyn(b, pcomb, cx.m_rows, 64)),
            None,
            cx.scratch_desc(b, SCR_H_MID, MAX_BM * 4 * 5120 * 2),
        )
    } else {
        let ph_out = b.let_(Op::KernargPtr { offset: KA_H_OUT });
        (
            cx.scratch_desc(b, SCR_H_MID, MAX_BM * 4 * 5120 * 2),
            None,
            Some(cx.scratch_desc(b, cx.workspace.partial + WOA_BYTES, cx.workspace.half_bytes + WOB_BYTES)),
            None,
            None,
            None,
            Some(cx.scratch_desc(b, SCR_GATES_MID, MAX_BM * 24 * 4)),
            desc_rows_dyn(b, ph_out, cx.m_rows, 4 * 5120 * 2),
        )
    };

    let bm = cx.cfg.bm as i32;
    let m_tiles = cx.cfg.m_tiles() as i32;
    let lds_base = cx.lds.base as i32;
    let c_lt10 = b.cmp(CmpPred::Lt, CmpTy::I32, cx.cluster_id, 10);
    let col_base = b.bind_i32(ev(cx.wg) * 32);

    let row_sub = b.bind_i32(ev(cx.tid).lshr(2)); // `0..63`
    let c8 = b.bind_i32((ev(cx.tid) & 3) * 8);
    let col_e = b.bind_i32(ev(col_base) + ev(c8));

    // `256` threads = `8` waves -> `3` exact 8-row fetches cover all `24` rows of `hc_fn` (`0` wasted waves).
    let p0_fn = b.bind_i32(ev(cx.tid).lshr(5));
    let p1_fn = b.bind_i32(ev(p0_fn) + 8);
    let p2_fn = b.bind_i32(ev(p0_fn) + 16);
    let p3_fn = b.bind_i32(ev(p0_fn) + 24);
    let c4_fn = b.bind_i32((ev(cx.tid) & 31) * 4);
    let j_fn = b.bind_i32(ev(c4_fn).lshr(5));
    let in32_fn = b.bind_i32(ev(c4_fn) & 31);
    let fn_col_abs = b.bind_i32(ev(j_fn) * 5120 + ev(col_base) + ev(in32_fn));
    let _t0 = b.bind_i32((ev(p0_fn) * 20480 + ev(fn_col_abs)) * 4);
    let fn_o0 = sel_i32(b, c_lt10, _t0, OOB_OFF);
    let _t1 = b.bind_i32((ev(p1_fn) * 20480 + ev(fn_col_abs)) * 4);
    let fn_o1 = sel_i32(b, c_lt10, _t1, OOB_OFF);
    let _t2 = b.bind_i32((ev(p2_fn) * 20480 + ev(fn_col_abs)) * 4);
    let fn_o2 = sel_i32(b, c_lt10, _t2, OOB_OFF);
    let _t3 = b.bind_i32(ev(col_e) * 2);
    let go = sel_i32(b, c_lt10, _t3, OOB_OFF);

    let n_rpass = ((bm + 63) / 64) as usize;
    let mut rp_addrs = Vec::with_capacity(n_rpass);
    for rp in 0..n_rpass {
        let row_m = b.bind_i32(ev(row_sub) + (rp as i32 * 64));
        let in_bm = b.cmp(CmpPred::Lt, CmpTy::I32, row_m, bm);
        let row_valid = b.cmp(CmpPred::Lt, CmpTy::I32, row_m, cx.m_rows);
        let act_row = cond_and(b, c_lt10, row_valid);
        let h_row_base = b.bind_i32(ev(row_m) * (4 * 5120 * 2) + ev(col_e) * 2);
        let h_offs: [ValueId; 4] = std::array::from_fn(|h| {
            let _t4 = b.bind_i32(ev(h_row_base) + (h as i32 * 5120 * 2));
            sel_i32(b, act_row, _t4, OOB_OFF)
        });
        rp_addrs.push((row_m, in_bm, row_valid, act_row, h_row_base, h_offs));
    }

    let wq0 = b.buffer_load_c(r_fn, Some(Opnd::Val(fn_o0)), 0i32, 0, MemTy::B128, COLD_NT);
    let wq1 = b.buffer_load_c(r_fn, Some(Opnd::Val(fn_o1)), 0i32, 0, MemTy::B128, COLD_NT);
    let wq2 = b.buffer_load_c(r_fn, Some(Opnd::Val(fn_o2)), 0i32, 0, MemTy::B128, COLD_NT);
    let gam_pk = b.buffer_load_c(r_gam, Some(Opnd::Val(go)), 0i32, 0, MemTy::B128, CachePolicy::NONE);

    let mut rp_loaded = Vec::with_capacity(n_rpass);
    for (row_m, in_bm, row_valid, act_row, h_row_base, h_offs) in rp_addrs {
        if is_stage0 {
            let _t5 = b.bind_i32(ev(row_m) * 16);
            let off16 = sel_i32(b, act_row, _t5, OOB_OFF);
            let _t6 = b.bind_i32(ev(row_m) * 64);
            let off64 = sel_i32(b, act_row, _t6, OOB_OFF);
            let _t7 = b.bind_i32((ev(row_m) * 5120 + ev(col_e)) * 2);
            let so = sel_i32(b, act_row, _t7, OOB_OFF);
            let vp = b.buffer_load_c(r_pre.unwrap(), Some(Opnd::Val(off16)), 0i32, 0, MemTy::B128, CachePolicy::NONE);
            let vpo = b.buffer_load_c(r_post.unwrap(), Some(Opnd::Val(off16)), 0i32, 0, MemTy::B128, CachePolicy::NONE);
            let c0v = b.buffer_load_c(r_comb.unwrap(), Some(Opnd::Val(off64)), 0i32, 0, MemTy::B128, CachePolicy::NONE);
            let c1v = b.buffer_load_c(r_comb.unwrap(), Some(Opnd::Val(off64)), 0i32, 16, MemTy::B128, CachePolicy::NONE);
            let c2v = b.buffer_load_c(r_comb.unwrap(), Some(Opnd::Val(off64)), 0i32, 32, MemTy::B128, CachePolicy::NONE);
            let c3v = b.buffer_load_c(r_comb.unwrap(), Some(Opnd::Val(off64)), 0i32, 48, MemTy::B128, CachePolicy::NONE);
            let h_raw: [ValueId; 4] = std::array::from_fn(|h| {
                b.buffer_load_c(r_hin, Some(Opnd::Val(h_offs[h])), 0i32, 0, MemTy::B128, CachePolicy::NONE)
            });
            let sb = b.buffer_load_c(r_sub0.unwrap(), Some(Opnd::Val(so)), 0i32, 0, MemTy::B128, CachePolicy::NONE);
            rp_loaded.push((row_m, in_bm, row_valid, act_row, h_row_base, vp, vpo, [c0v, c1v, c2v, c3v], h_raw, bf16x8_to_f32(b, sb)));
        } else {
            let rg = r_gates_mid.unwrap();
            let rw = r_wob_k.unwrap();
            let _t8 = b.bind_i32(ev(row_m) * 96);
            let base_g = sel_i32(b, act_row, _t8, OOB_OFF);
            let bf = b.bind_i32((ev(row_m) * 5120 + ev(col_e)) * 4);
            let wob_offs: [ValueId; 6] = std::array::from_fn(|ks| {
                let split_off = (ks / 3) as i32 * cx.workspace.half_bytes as i32 + (ks % 3) as i32 * (bm * 5120 * 4);
                let _t9 = b.bind_i32(ev(bf) + split_off);
                sel_i32(b, act_row, _t9, OOB_OFF)
            });
            let vp = scr_load_c(b, rg, Some(Opnd::Val(base_g)), 0, MemTy::B128);
            let vpo = scr_load_c(b, rg, Some(Opnd::Val(base_g)), 16, MemTy::B128);
            let c0v = scr_load_c(b, rg, Some(Opnd::Val(base_g)), 32, MemTy::B128);
            let c1v = scr_load_c(b, rg, Some(Opnd::Val(base_g)), 48, MemTy::B128);
            let c2v = scr_load_c(b, rg, Some(Opnd::Val(base_g)), 64, MemTy::B128);
            let c3v = scr_load_c(b, rg, Some(Opnd::Val(base_g)), 80, MemTy::B128);
            let h_raw: [ValueId; 4] = std::array::from_fn(|h| scr_load_c(b, r_hin, Some(Opnd::Val(h_offs[h])), 0, MemTy::B128));
            let wob_parts: [(ValueId, ValueId); 6] = std::array::from_fn(|ks| (
                scr_load_c(b, rw, Some(Opnd::Val(wob_offs[ks])), 0, MemTy::B128),
                scr_load_c(b, rw, Some(Opnd::Val(wob_offs[ks])), 16, MemTy::B128),
            ));
            let mut acc_s: Option<[ValueId; 8]> = None;
            for &(p0, p1) in &wob_parts {
                let pf = [
                    f32_lane(b, p0, 0), f32_lane(b, p0, 1), f32_lane(b, p0, 2), f32_lane(b, p0, 3),
                    f32_lane(b, p1, 0), f32_lane(b, p1, 1), f32_lane(b, p1, 2), f32_lane(b, p1, 3),
                ];
                acc_s = Some(match acc_s {
                    None => pf,
                    Some(prev) => std::array::from_fn(|q| b.add_f32(prev[q], pf[q])),
                });
            }
            let pk = pack_bf16x8(b, &acc_s.unwrap());
            rp_loaded.push((row_m, in_bm, row_valid, act_row, h_row_base, vp, vpo, [c0v, c1v, c2v, c3v], h_raw, bf16x8_to_f32(b, pk)));
        }
    }

    let (hi0_f2, lo0_f2) = decompose_f32x4_hilo(b, wq0);
    let (hi1_f2, lo1_f2) = decompose_f32x4_hilo(b, wq1);
    let (hi2_f2, lo2_f2) = decompose_f32x4_hilo(b, wq2);
    let z0 = b.c_i32(0);
    let z_f2 = b.frag2(z0, z0);
    let z_q4 = b.frag4(z0, z0, z0, z0);
    let zf = b.c_f32(0.0);

    let mut lds_rows = Vec::with_capacity(n_rpass);
    let mut xf_passes = Vec::with_capacity(n_rpass);
    for (row_m, in_bm, row_valid, act_row, h_row_base, vp, vpo, cs_arr, h_raw, sub_f) in rp_loaded {
        let pre4: [ValueId; 4] = std::array::from_fn(|k| f32_lane(b, vp, k as u8));
        let post4: [ValueId; 4] = std::array::from_fn(|k| f32_lane(b, vpo, k as u8));
        let comb16: [ValueId; 16] = std::array::from_fn(|k| f32_lane(b, cs_arr[k / 4], (k % 4) as u8));
        let h_streams: [[ValueId; 8]; 4] = std::array::from_fn(|h| bf16x8_to_f32(b, h_raw[h]));

        let mut r2_acc = zf;
        let mut x_acc = [zf; 8];
        let mut r_pks = [z_q4; 4];
        for j in 0..4usize {
            let mut rj = [zf; 8];
            for q in 0..8usize {
                let mut v = b.mul_f32(sub_f[q], post4[j]);
                for h in 0..4usize {
                    v = b.let_(Op::FmaF32(Opnd::Val(h_streams[h][q]), Opnd::Val(comb16[4 * h + j]), Opnd::Val(v)));
                }
                rj[q] = v;
            }
            let r_pk0 = pack_bf16x8(b, &rj);
            let _t10 = b.bind_i32(ev(h_row_base) + (j as i32 * 5120 * 2));
            let hoff_out = sel_i32(b, act_row, _t10, OOB_OFF);
            if is_stage0 {
                scr_store_c(b, r_hout, Some(Opnd::Val(hoff_out)), 0, r_pk0, MemTy::B128);
            } else {
                b.buffer_store_c(r_hout, Some(Opnd::Val(hoff_out)), 0i32, 0, r_pk0, MemTy::B128, false, CachePolicy::NONE);
            }
            let rf = bf16x8_to_f32(b, r_pk0);
            for q in 0..8usize {
                r2_acc = b.let_(Op::FmaF32(Opnd::Val(rf[q]), Opnd::Val(rf[q]), Opnd::Val(r2_acc)));
                x_acc[q] = if j == 0 {
                    b.mul_f32(rf[q], pre4[0])
                } else {
                    b.let_(Op::FmaF32(Opnd::Val(rf[q]), Opnd::Val(pre4[j]), Opnd::Val(x_acc[q])))
                };
            }
            let r_ws: [ValueId; 4] = std::array::from_fn(|w| {
                let rw = b.frag_slice(Opnd::Val(r_pk0), w as u8, 1);
                sel_i32(b, act_row, rw, 0i32)
            });
            r_pks[j] = b.frag4(r_ws[0], r_ws[1], r_ws[2], r_ws[3]);
        }
        let x_pk = pack_bf16x8(b, &x_acc);
        let xf = bf16x8_to_f32(b, x_pk);
        let mut x2_acc = zf;
        for q in 0..8usize {
            x2_acc = b.let_(Op::FmaF32(Opnd::Val(xf[q]), Opnd::Val(xf[q]), Opnd::Val(x2_acc)));
        }
        let _t12 = sel_f32(b, act_row, r2_acc, zf);
        let r2_row = group_allreduce_w(b, 32, 4, DppAluOp::AddF32, _t12);
        let _t13 = sel_f32(b, act_row, x2_acc, zf);
        let x2_row = group_allreduce_w(b, 32, 4, DppAluOp::AddF32, _t13);
        let _t14 = b.bitcast_i32(r2_row);
        let _t15 = b.bitcast_i32(x2_row);
        let rx_pair = b.frag2(_t14, _t15);
        lds_rows.push((row_m, in_bm, r_pks, rx_pair));
        xf_passes.push((row_m, in_bm, row_valid, act_row, xf));
    }

    let slot_w = cx.next_slot();
    let is_c0 = b.cmp(CmpPred::Eq, CmpTy::I32, c8, 0);
    cx.lds.at(&slot_w).write(b, |b| {
        for (p_fn, hi_f, lo_f) in [(p0_fn, hi0_f2, lo0_f2), (p1_fn, hi1_f2, lo1_f2), (p2_fn, hi2_f2, lo2_f2), (p3_fn, z_f2, z_f2)] {
            let wa = b.bind_i32(lds_base + ev(p_fn) * 272 + ev(c4_fn) * 2);
            let wlo = b.bind_i32(ev(wa) + 8704);
            b.store_lds(wa, hi_f, MemTy::B64, false);
            b.store_lds(wlo, lo_f, MemTy::B64, false);
        }
        for (row_m, in_bm, r_pks, rx_pair) in lds_rows {
            for j in 0..4usize {
                let ra_raw = b.bind_i32(lds_base + 17408 + ev(row_m) * 272 + (j as i32 * 64) + ev(c8) * 2);
                let ra = sel_i32(b, in_bm, ra_raw, lds_base + 52352);
                b.store_lds_b128(ra, r_pks[j]);
            }
            let rx_ok = cond_and(b, in_bm, is_c0);
            let rxa_raw = b.bind_i32(lds_base + 53248 + ev(row_m) * 8);
            let rxa = sel_i32(b, rx_ok, rxa_raw, lds_base + 54400);
            b.store_lds(rxa, rx_pair, MemTy::B64, false);
        }
    });
    b.wait_lds(0);
    b.barrier();

    // `8` waves: each wave `w` computes ONE 16-row M-tile across BOTH 16-col N-subtiles (`rf` loaded ONCE!).
    let w_mt = cx.wave;
    let w_mt_clamped = b.bind_i32(ev(w_mt).min(m_tiles - 1));
    let (acc0, acc1, rx_ld) = cx.lds.at(&slot_w).read(b, |b| {
        let r_base = b.bind_i32(lds_base + 17408 + (ev(w_mt_clamped) * 16 + ev(cx.lane_m)) * 272 + ev(cx.lane_g) * 32);
        let w0_base = b.bind_i32(lds_base + ev(cx.lane_m) * 272 + ev(cx.lane_g) * 32);
        let w1_base = b.bind_i32(lds_base + (16 + ev(cx.lane_m)) * 272 + ev(cx.lane_g) * 32);
        let mut a0: Option<Opnd> = None;
        let mut a1: Option<Opnd> = None;
        for ci in 0..4i32 {
            let ra = b.bind_i32(ev(r_base) + (ci * 64));
            let wa0 = b.bind_i32(ev(w0_base) + (ci * 64));
            let wa1 = b.bind_i32(ev(w1_base) + (ci * 64));
            let _t16 = load_lds_b128_off(b, ra, 0);
            let _t17 = load_lds_b128_off(b, ra, 16);
            let rf = b.frag_cat(&[Opnd::Val(_t16), Opnd::Val(_t17)]);
            let _t18 = load_lds_b128_off(b, wa0, 0);
            let _t19 = load_lds_b128_off(b, wa0, 16);
            let whi0 = b.frag_cat(&[Opnd::Val(_t18), Opnd::Val(_t19)]);
            let _t20 = load_lds_b128_off(b, wa0, 8704);
            let _t21 = load_lds_b128_off(b, wa0, 8720);
            let wlo0 = b.frag_cat(&[Opnd::Val(_t20), Opnd::Val(_t21)]);
            let _t22 = load_lds_b128_off(b, wa1, 0);
            let _t23 = load_lds_b128_off(b, wa1, 16);
            let whi1 = b.frag_cat(&[Opnd::Val(_t22), Opnd::Val(_t23)]);
            let _t24 = load_lds_b128_off(b, wa1, 8704);
            let _t25 = load_lds_b128_off(b, wa1, 8720);
            let wlo1 = b.frag_cat(&[Opnd::Val(_t24), Opnd::Val(_t25)]);
            let d0_hi = b.wmma(WmmaKind::Bf16_16x16x32, rf, whi0, a0);
            a0 = Some(Opnd::Val(b.wmma(WmmaKind::Bf16_16x16x32, rf, wlo0, Some(Opnd::Val(d0_hi)))));
            let d1_hi = b.wmma(WmmaKind::Bf16_16x16x32, rf, whi1, a1);
            a1 = Some(Opnd::Val(b.wmma(WmmaKind::Bf16_16x16x32, rf, wlo1, Some(Opnd::Val(d1_hi)))));
        }
        let r_cl = b.bind_i32(ev(cx.tid).min(bm - 1));
        let _t26 = b.bind_i32(lds_base + 53248 + ev(r_cl) * 8);
        let rx = b.load_lds(_t26, MemTy::B64);
        b.wait_lds(0);
        let (Some(Opnd::Val(v0)), Some(Opnd::Val(v1))) = (a0, a1) else { unreachable!() };
        (v0, v1, rx)
    });
    b.barrier();

    let slot_tr = cx.next_slot();
    cx.lds.at(&slot_tr).write(b, |b| {
        let w_active = b.cmp(CmpPred::Lt, CmpTy::I32, w_mt, m_tiles);
        let col_b0 = b.bind_i32(ev(cx.lane_m) * 4);
        let col_b1 = b.bind_i32((16 + ev(cx.lane_m)) * 4);
        let row0 = b.bind_i32(ev(w_mt) * 16 + ev(cx.lane_g) * 8);
        for r in 0..8u8 {
            let v0 = b.frag_slice(Opnd::Val(acc0), r, 1);
            let v1 = b.frag_slice(Opnd::Val(acc1), r, 1);
            let r_off = b.bind_i32(lds_base + 55296 + (ev(row0) + r as i32) * 136);
            let _t27 = b.bind_i32(ev(r_off) + ev(col_b0));
            let la0 = sel_i32(b, w_active, _t27, lds_base + 73216);
            let _t28 = b.bind_i32(ev(r_off) + ev(col_b1));
            let la1 = sel_i32(b, w_active, _t28, lds_base + 73280);
            b.store_lds_b32(la0, v0);
            b.store_lds_b32(la1, v1);
        }
    });
    b.wait_lds(0);
    b.barrier();

    let slot_rx = cx.next_slot();
    cx.lds.at(&slot_rx).write(b, |b| {
        let t_lt_bm = b.cmp(CmpPred::Lt, CmpTy::I32, cx.tid, bm);
        let _t29 = b.bind_i32(lds_base + 55296 + ev(cx.tid) * 136 + 96);
        let dst = sel_i32(b, t_lt_bm, _t29, lds_base + 73344);
        b.store_lds(dst, rx_ld, MemTy::B64, false);
    });
    b.wait_lds(0);
    b.barrier();

    let passes_p = (bm + 31) / 32;
    let mut part_q = Vec::with_capacity(passes_p as usize);
    cx.lds.at(&slot_rx).read(b, |b| {
        for pp in 0..passes_p {
            let rr = b.bind_i32((pp * 32) + ev(cx.tid).lshr(3));
            let cc4 = b.bind_i32((ev(cx.tid) & 7) * 16);
            let rr_cl = b.bind_i32(ev(rr).min(bm - 1));
            let la = b.bind_i32(lds_base + 55296 + ev(rr_cl) * 136 + ev(cc4));
            part_q.push((rr, cc4, b.load_lds_b128(la)));
        }
        b.wait_lds(0);
    });
    b.barrier();
    for (rr, cc4, qv) in part_q {
        let rr_ok = b.cmp(CmpPred::Lt, CmpTy::I32, rr, cx.m_rows);
        let ok = cond_and(b, c_lt10, rr_ok);
        let _t30 = b.bind_i32((ev(cx.wg) * bm + ev(rr)) * 128 + ev(cc4));
        let go_sel = sel_i32(b, ok, _t30, OOB_OFF);
        scr_store_c(b, r_part, Some(Opnd::Val(go_sel)), 0, qv, MemTy::B128);
    }

    b.fence_release_lite();
    b.barrier();
    b.cluster_barrier();
    b.fence_acquire_lite();

    let tid_lt128 = b.cmp(CmpPred::Lt, CmpTy::I32, cx.tid, 128);
    let wg_lt_mt = b.cmp(CmpPred::Lt, CmpTy::I32, cx.wg_in_cluster, m_tiles);
    let r_red = b.bind_i32(ev(cx.wg_in_cluster) * 16 + ev(cx.tid).lshr(3));
    let c_red = b.bind_i32((ev(cx.tid) & 7) * 16);
    let _t31 = cond_and(b, tid_lt128, wg_lt_mt);
    let _t32 = cond_and(b, c_lt10, _t31);
    let _t33 = b.cmp(CmpPred::Lt, CmpTy::I32, r_red, cx.m_rows);
    let red_ok = cond_and(b, _t32, _t33);
    let cl_offs: Vec<_> = (0..16i32).map(|w16| {
        let wg_src = b.bind_i32(ev(cx.cluster_id) * 16 + w16);
        let _t34 = b.bind_i32((ev(wg_src) * bm + ev(r_red)) * 128 + ev(c_red));
        sel_i32(b, red_ok, _t34, OOB_OFF)
    }).collect();
    let cl_loads: Vec<_> = cl_offs.into_iter().map(|po| scr_load_c(b, r_part, Some(Opnd::Val(po)), 0, MemTy::B128)).collect();
    let mut cl_sum: Option<[ValueId; 4]> = None;
    for qv in cl_loads {
        let cur = [f32_lane(b, qv, 0), f32_lane(b, qv, 1), f32_lane(b, qv, 2), f32_lane(b, qv, 3)];
        cl_sum = Some(match cl_sum {
            None => cur,
            Some(prev) => std::array::from_fn(|k| b.add_f32(prev[k], cur[k])),
        });
    }
    let cs4 = cl_sum.unwrap();
    let cq = frag4_f32(b, cs4[0], cs4[1], cs4[2], cs4[3]);
    let _t35 = b.bind_i32((ev(cx.cluster_id) * bm + ev(r_red)) * 128 + ev(c_red));
    let co = sel_i32(b, red_ok, _t35, OOB_OFF);
    scr_store_c(b, r_clus, Some(Opnd::Val(co)), 0, cq, MemTy::B128);

    emit_cluster_sync(b, cx, false);

    if !is_stage0 {
        let wg_rel = b.bind_i32(ev(cx.wg) - 160);
        let wg_ok = b.cmp(CmpPred::Ge, CmpTy::I32, wg_rel, 0);
        let w_lt2 = b.cmp(CmpPred::Lt, CmpTy::I32, cx.wave, 2);
        let m_sink = b.bind_i32(ev(wg_rel) * 2 + ev(cx.wave));
        let role = cond_and(b, wg_ok, w_lt2);
        emit_mhc_sinkhorn_wave(b, cx, r_clus, r_sb, m_sink, role, false);
    }

    let c_any = b.any_lane(c_lt10);
    b.begin_if(c_any);
    {
        let gam_f = bf16x8_to_f32(b, gam_pk);
        let inv_d = b.c_f32(1.0 / 5120.0);
        let norm_eps = b.c_f32(1e-20);
        for (row_m, in_bm, row_valid, act_row, xf) in xf_passes {
            let x2_offs: Vec<_> = (0..10i32).map(|c| {
                let _t36 = b.bind_i32((c * bm + ev(row_m)) * 128 + 25 * 4);
                sel_i32(b, act_row, _t36, OOB_OFF)
            }).collect();
            let x2_loads: Vec<_> = x2_offs.into_iter().map(|xo| scr_load_c(b, r_clus, Some(Opnd::Val(xo)), 0, MemTy::B32)).collect();
            let mut x2_sum = zf;
            for xw in x2_loads {
                let _t37 = b.bitcast_f32(xw);
                x2_sum = b.add_f32(x2_sum, _t37);
            }
            let mx2 = b.let_(Op::FmaF32(Opnd::Val(x2_sum), Opnd::Val(inv_d), Opnd::Val(norm_eps)));
            let rstd = b.un(UnOp::RsqF32, mx2);
            let mut yf = [zf; 8];
            for q in 0..8 {
                let _t38 = b.mul_f32(xf[q], rstd);
                let yv = b.mul_f32(_t38, gam_f[q]);
                yf[q] = sel_f32(b, act_row, yv, zf);
            }
            let y_bf16 = pack_bf16x8(b, &yf);
            if is_stage0 {
                let r_xq = cx.scratch_desc(b, SCR_X_FP8, MAX_BM * 5120);
                let r_xs = cx.scratch_desc(b, SCR_X_SCALE, MAX_BM * 160);
                let y_rounded = bf16x8_to_f32(b, y_bf16);
                let (fwd, e8_raw) = block32_e8m0(b, &y_rounded, MxDtype::Fp8E4m3, MxRoundMode::RoundUp);
                let q8 = b.cvt_scale_pk8_fp8_f32(&y_rounded, fwd);
                let st_bm = cond_and(b, c_lt10, in_bm);
                let _t39 = b.bind_i32(ev(row_m) * 5120 + ev(col_e));
                let qo = sel_i32(b, st_bm, _t39, OOB_OFF);
                scr_store_c(b, r_xq, Some(Opnd::Val(qo)), 0, q8, MemTy::B64);
                let sc_bm = cond_and(b, st_bm, is_c0);
                let e8 = sel_i32(b, row_valid, e8_raw, 0x7fi32);
                let _t40 = b.bind_i32(ev(row_m) * 160 + ev(cx.wg));
                let so = sel_i32(b, sc_bm, _t40, OOB_OFF);
                scr_store_c(b, r_xs, Some(Opnd::Val(so)), 0, e8, MemTy::U8);
            } else {
                let px = b.let_(Op::KernargPtr { offset: KA_X_FFN });
                let r_xffn = desc_rows_dyn(b, px, cx.m_rows, 5120 * 2);
                let _t41 = b.bind_i32((ev(row_m) * 5120 + ev(col_e)) * 2);
                let xo = sel_i32(b, act_row, _t41, OOB_OFF);
                b.buffer_store_c(r_xffn, Some(Opnd::Val(xo)), 0i32, 0, y_bf16, MemTy::B128, false, CachePolicy::NONE);
            }
        }
    }
    b.end_if();
    b.barrier();
}

// ==============================================================================================================================
// `w8` (`256` threads = `8` waves/WG, `<= 512` VGPRs/wave) Dual-Engine MXFP8 GEMM:
// Zero `wave_k` cross-wave K-reduction (`67.5 KiB` 1-way LDS transpose) + `w_depth = 4` (`16 MiB` HBM bytes in flight)!
// ==============================================================================================================================

#[allow(clippy::too_many_arguments)]
fn run_mxfp8_1m_bn128_w8(
    b: &mut FnBuilder,
    cx: &mut MonoCtx,
    active_wg: ValueId,
    a_off_u: ValueId,
    k_cols: i32,
    sa_off_u: ValueId,
    a_mcast_mask: Option<ValueId>,
    r_w: ValueId,
    r_sw: ValueId,
    n_tile_id: ValueId,
    n_total_tiles_k: i32,
    k_blk_start: ValueId,
    k_blk_count_v: ValueId,
    max_k_blks: i32,
    stamp_after_a: Option<u32>,
) -> Vec<amdgpu_dsl::VarId> {
    assert!(max_k_blks >= 2 && max_k_blks <= 12 && max_k_blks % 2 == 0);
    let bm = cx.cfg.bm as i32;
    let m_tiles = cx.cfg.m_tiles() as usize;
    let rows_w8 = bm / 8;
    let gemm_a_base = cx.gemm_a.base as i32;
    let k_bytes = max_k_blks * 128;
    let a_pitch = max_k_blks * 136;
    let sa_bytes = max_k_blks * 4;
    let sa_lds_base = gemm_a_base + bm * a_pitch;
    assert!((sa_lds_base + bm * sa_bytes) as i64 <= cx.gemm_a.base + cx.gemm_a.bytes);

    let zf = b.c_f32(0.0);
    let zi = b.bitcast_i32(zf);
    let z_acc = b.frag8(zi, zi, zi, zi, zi, zi, zi, zi);
    let mut acc_vars = Vec::with_capacity(m_tiles);
    for _ in 0..m_tiles {
        acc_vars.push(b.declare_vars(&[(DType::Frag8, Opnd::Val(z_acc))])[0]);
    }

    let wave_u = b.read_first_lane(cx.wave);
    let wave_s = b.bind_i32(ev(wave_u) & 7);
    let wave_n = b.bind_i32(ev(cx.wave) & 7);
    let n_sub = b.bind_i32(ev(n_tile_id) * 8 + ev(wave_n));
    let k_scale_stride = k_cols / 32;

    let tile_2d = |width: i32, height: i32, stride: i32, pad| TensorTile {
        data_size: 1,
        tensor_dim: [Opnd::I32(width), Opnd::I32(height)],
        stride0: Opnd::I32(stride),
        tile: [width as u16, height as u16],
        pad,
        wg_mask: 0,
    };

    let a_src = b.bind_i32(ev(a_off_u) + ev(wave_s) * (rows_w8 * k_cols));
    let a_dst = b.bind_i32(gemm_a_base + ev(wave_s) * (rows_w8 * a_pitch));
    let sa_src = b.bind_i32(ev(sa_off_u) + ev(wave_s) * (rows_w8 * k_scale_stride));
    let sa_dst = b.bind_i32(sa_lds_base + ev(wave_s) * (rows_w8 * sa_bytes));

    let slot_a = cx.next_gemm_a();
    let coherent = MONO_TDM_CPOL;
    if let Some(mask) = a_mcast_mask {
        assert_eq!((k_bytes, sa_bytes), (max_k_blks * 128, max_k_blks * 4));
        b.cluster_barrier();
        let producer = b.bind_cond(ev(wave_s).eq(0));
        b.begin_if(producer);
        cx.gemm_a.at(&slot_a).write(b, |b| {
            const ROWS_PER_REQUEST: i32 = 16;
            for row in (0..bm).step_by(ROWS_PER_REQUEST as usize) {
                if row >= 2 * ROWS_PER_REQUEST {
                    b.wait_tensor(1);
                }
                let row_src = b.bind_i32(ev(a_off_u) + row * k_bytes);
                let (g0, g1) = b.tensor_desc_2d_m(
                    &tile_2d(k_bytes, ROWS_PER_REQUEST, k_bytes, Some((32, 2))),
                    cx.p_scratch.into(),
                    row_src.into(),
                    (gemm_a_base + row * a_pitch).into(),
                    Some(mask.into()),
                );
                b.tensor_load_to_lds(g0.into(), g1.into(), None, coherent);
            }
            b.wait_tensor(1);
            let (g0, g1) = b.tensor_desc_2d_m(
                &tile_2d(sa_bytes, bm, sa_bytes, None),
                cx.p_scratch.into(),
                sa_off_u.into(),
                sa_lds_base.into(),
                Some(mask.into()),
            );
            b.tensor_load_to_lds(g0.into(), g1.into(), None, coherent);
        });
        b.end_if();
    } else {
        cx.gemm_a.at(&slot_a).write(b, |b| {
            let (g0, g1) = b.tensor_desc_2d(
                &tile_2d(k_bytes, rows_w8, k_cols, Some((32, 2))),
                cx.p_scratch.into(),
                a_src.into(),
                a_dst.into(),
            );
            b.tensor_load_to_lds(g0.into(), g1.into(), None, coherent);
            let (g0, g1) = b.tensor_desc_2d(
                &tile_2d(sa_bytes, rows_w8, k_scale_stride, None),
                cx.p_scratch.into(),
                sa_src.into(),
                sa_dst.into(),
            );
            b.tensor_load_to_lds(g0.into(), g1.into(), None, coherent);
        });
    }

    let max_my = max_k_blks as usize;
    let sb_row = b.bind_i32((ev(n_tile_id) * 128 + ev(wave_n) * 16 + ev(cx.lane_m)).lshr(5));
    let w_lane_off = b.bind_i32(ev(cx.lane) * 16);

    let weight_offsets = |b: &mut FnBuilder, t: usize| {
        let dynamic_tail = max_k_blks == 12 && t >= 8;
        let (ok, has_t) = if dynamic_tail {
            let ht = b.cmp(CmpPred::Lt, CmpTy::I32, Opnd::I32(t as i32), k_blk_count_v);
            (cond_and(b, active_wg, ht), Some(ht))
        } else {
            (active_wg, None)
        };
        let k_blk = b.bind_i32(ev(k_blk_start) + t as i32);
        let tile_flat = b.bind_i32(ev(n_sub) * n_total_tiles_k + ev(k_blk));
        let _t42 = b.bind_i32(ev(tile_flat) * 2048 + ev(w_lane_off));
        let w_voff = sel_i32(b, ok, _t42, OOB_OFF);
        let _t43 = b.bind_i32(ev(sb_row) * k_scale_stride + ev(k_blk) * 4);
        let sb_off = sel_i32(b, ok, _t43, OOB_OFF);
        (w_voff, sb_off, has_t)
    };
    let issue_w_step = |b: &mut FnBuilder, (w_voff, sb_off, has_t)| {
        let wb0 = b.buffer_load_c(r_w, Some(Opnd::Val(w_voff)), 0i32, 0, MemTy::B128, COLD_NT);
        let wb1 = b.buffer_load_c(r_w, Some(Opnd::Val(w_voff)), 0i32, 512, MemTy::B128, COLD_NT);
        let wb2 = b.buffer_load_c(r_w, Some(Opnd::Val(w_voff)), 0i32, 1024, MemTy::B128, COLD_NT);
        let wb3 = b.buffer_load_c(r_w, Some(Opnd::Val(w_voff)), 0i32, 1536, MemTy::B128, COLD_NT);
        let sb_word = b.buffer_load_c(r_sw, Some(Opnd::Val(sb_off)), 0i32, 0, MemTy::B32, COLD_NT);
        (b.frag_cat(&[Opnd::Val(wb0), Opnd::Val(wb1), Opnd::Val(wb2), Opnd::Val(wb3)]), sb_word, has_t)
    };

    let mut w_ring = vec![None; max_my];
    let depth = cx.cfg.w_depth as usize;
    let all_w_addrs: Vec<_> = (0..max_my).map(|t| weight_offsets(b, t)).collect();
    for t in 0..max_my.min(depth) {
        w_ring[t] = Some(issue_w_step(b, all_w_addrs[t]));
    }

    // W8 owns the entire K slice: step t selects block t for weights, A and SA.
    let a_mt_bases: Vec<_> = (0..m_tiles).map(|mt| {
        b.bind_i32(gemm_a_base + (mt as i32 * 16 + ev(cx.lane_m)) * a_pitch + ev(cx.lane_g) * 16)
    }).collect();
    let sa_base = b.bind_i32(sa_lds_base + ev(cx.lane_m) * sa_bytes);

    b.wait_tensor(0);
    b.barrier();
    if let Some(st) = stamp_after_a {
        emit_stamp(b, cx, st);
    }

    for t in 0..max_my {
        if t + depth < max_my {
            w_ring[t + depth] = Some(issue_w_step(b, all_w_addrs[t + depth]));
        }
        let (w_frag, sb_word, has_t) = w_ring[t].take().unwrap();
        let k_off = t as i32 * 136;

        let (sa_words, mut cur_a) = cx.gemm_a.at(&slot_a).read(b, |b| {
            let mut sws = Vec::with_capacity(m_tiles);
            for mt in 0..m_tiles {
                let sa_imm = mt as i32 * 16 * sa_bytes + t as i32 * 4;
                let sa_a = lds_addr_off(b, sa_base, sa_imm);
                sws.push(b.load_lds_b32(sa_a));
            }
            (sws, load_mxfp8_a_row(b, a_mt_bases[0], k_off, t + 1 == max_my && m_tiles == 1))
        });

        for mt in 0..m_tiles {
            let next_a = if mt + 1 < m_tiles {
                Some(cx.gemm_a.at(&slot_a).read(b, |b| {
                    load_mxfp8_a_row(b, a_mt_bases[mt + 1], k_off, t + 1 == max_my && mt + 2 == m_tiles)
                }))
            } else {
                None
            };
            let prev = acc_vars[mt];
            let d = b.wmma_scaled(
                WmmaKind::ScaleF8F8_16x16x128,
                cur_a,
                w_frag,
                Some(Opnd::Var(prev)),
                WmmaScale { sa: Opnd::Val(sa_words[mt]), sb: Opnd::Val(sb_word), b_row1: false },
            );
            if let Some(ht) = has_t {
                let mut sel_d = [d; 8];
                for r in 0..8usize {
                    let dr = b.frag_slice(Opnd::Val(d), r as u8, 1);
                    let pr = b.frag_slice(Opnd::Var(prev), r as u8, 1);
                    sel_d[r] = sel_i32(b, ht, dr, pr);
                }
                let _t45 = b.frag8(sel_d[0], sel_d[1], sel_d[2], sel_d[3], sel_d[4], sel_d[5], sel_d[6], sel_d[7]);
                b.set_var(prev, Opnd::Val(_t45));
            } else {
                b.set_var(prev, Opnd::Val(d));
            }
            if let Some(na) = next_a {
                cur_a = na;
            }
        }
    }
    b.barrier();
    if a_mcast_mask.is_some() {
        b.cluster_barrier();
    }

    acc_vars
}

fn transpose_acc_all_mt_w8(b: &mut FnBuilder, cx: &mut MonoCtx, acc_frags: &[amdgpu_dsl::VarId]) -> Vec<[ValueId; 8]> {
    let lds_base = cx.lds.base as i32;
    let m_tiles = acc_frags.len();
    let slot = cx.next_slot();
    let wave_n = b.bind_i32(ev(cx.wave) & 7);
    cx.lds.at(&slot).write(b, |b| {
        let col_byte = b.bind_i32((ev(wave_n) * 16 + ev(cx.lane_m)) * 4);
        let row_base = b.bind_i32(ev(cx.lane_g) * 8);
        let wr_base = b.bind_i32(lds_base + ev(row_base) * 528 + ev(col_byte));
        for (mt, &frag) in acc_frags.iter().enumerate() {
            for r in 0..8u8 {
                let v = b.frag_slice(Opnd::Var(frag), r, 1);
                let imm = mt as i32 * 8448 + r as i32 * 528;
                let la = lds_addr_off(b, wr_base, imm);
                b.store_lds_b32(la, v);
            }
        }
    });
    b.wait_lds(0);
    b.barrier();

    let mut reads = Vec::with_capacity(m_tiles);
    cx.lds.at(&slot).read(b, |b| {
        let r = b.bind_i32(ev(cx.wave) * 2 + ev(cx.lane_g));
        let col = b.bind_i32(ev(cx.lane_m) * 32);
        let rd_base = b.bind_i32(lds_base + ev(r) * 528 + ev(col));
        for mt in 0..m_tiles {
            let imm = mt as i32 * 8448;
            reads.push([load_lds_b128_off(b, rd_base, imm), load_lds_b128_off(b, rd_base, imm + 16)]);
        }
        b.wait_lds(0);
    });
    b.barrier();
    reads
        .into_iter()
        .map(|v| std::array::from_fn(|i| f32_lane(b, v[i / 4], (i % 4) as u8)))
        .collect()
}

pub fn emit_wqkv_a_norm_w8(b: &mut FnBuilder, cx: &mut MonoCtx) {
    let p_w = b.let_(Op::KernargPtr { offset: KA_WQKV_A_W });
    let p_s = b.let_(Op::KernargPtr { offset: KA_WQKV_A_S });
    let p_qkw = b.let_(Op::KernargPtr { offset: KA_QK_NORM_W });
    let p_cs = b.let_(Op::KernargPtr { offset: KA_COS_SIN });
    let p_pos = b.let_(Op::KernargPtr { offset: KA_POSITIONS });
    let p_win = b.let_(Op::KernargPtr { offset: KA_WIN_KV });
    let p_swa = b.let_(Op::KernargPtr { offset: KA_SWA_SLOTS });

    let r_w = b.buffer_desc(p_w, 1792 * 5120);
    let r_sw = b.buffer_desc(p_s, 56 * 160);
    let r_part = cx.scratch_desc(b, SCR_QKV_PART, 10 * MAX_BM * 1792 * 4);

    {
        let p_sb0 = b.let_(Op::KernargPtr { offset: KA_HC_ATTN_SB });
        let r_sb0 = b.buffer_desc(p_sb0, 27 * 4);
        let r_clus0 = cx.scratch_desc(b, SCR_MHC_CLUS, 10 * MHC_WG_STRIDE);
        let wg_rel = b.bind_i32(ev(cx.wg) - 224);
        let c_ge14 = b.cmp(CmpPred::Ge, CmpTy::I32, wg_rel, 0);
        let w_lt4 = b.cmp(CmpPred::Lt, CmpTy::I32, cx.wave, 4);
        let m_sink0 = b.bind_i32(ev(wg_rel) * 4 + ev(cx.wave));
        let role = cond_and(b, c_ge14, w_lt4);
        emit_mhc_sinkhorn_wave(b, cx, r_clus0, r_sb0, m_sink0, role, true);
    }

    let bm = cx.cfg.bm as i32;
    let c_lt14 = b.cmp(CmpPred::Lt, CmpTy::I32, cx.cluster_id, 14);
    let wic_lt10 = b.cmp(CmpPred::Lt, CmpTy::I32, cx.wg_in_cluster, 10);
    let active = cond_and(b, c_lt14, wic_lt10);
    let ks_cl = b.let_(Op::MinI32(Opnd::Val(cx.wg_in_cluster), Opnd::I32(9)));
    let k_start = b.mul_i32(ks_cl, Opnd::I32(4));
    let a_off_u = b.bind_i32(SCR_X_FP8 as i32 + ev(k_start) * 128);
    let sa_off_u = b.bind_i32(SCR_X_SCALE as i32 + ev(k_start) * 4);
    let c4_blk = b.c_i32(4);

    let acc_frags = run_mxfp8_1m_bn128_w8(
        b, cx, active, a_off_u, 5120, sa_off_u, None, r_w, r_sw, cx.cluster_id, 40, k_start, c4_blk, 4, None,
    );
    let tr_tiles = transpose_acc_all_mt_w8(b, cx, &acc_frags);

    let r_in_tile = b.bind_i32(ev(cx.wave) * 2 + ev(cx.lane_g));
    let col = b.bind_i32(ev(cx.cluster_id) * 128 + ev(cx.lane_m) * 8);

    let qkv_st: Vec<_> = tr_tiles.into_iter().enumerate().map(|(mt, vals)| {
        let m_idx = b.bind_i32(ev(r_in_tile) + (mt as i32 * 16));
        let _t46 = b.cmp(CmpPred::Lt, CmpTy::I32, m_idx, cx.m_rows);
        let st_ok = cond_and(b, active, _t46);
        let _t47 = b.bind_i32(((ev(cx.wg_in_cluster) * bm + ev(m_idx)) * 1792 + ev(col)) * 4);
        let poff = sel_i32(b, st_ok, _t47, OOB_OFF);
        (poff, frag4_f32(b, vals[0], vals[1], vals[2], vals[3]), frag4_f32(b, vals[4], vals[5], vals[6], vals[7]))
    }).collect();
    for (poff, q0, q1) in qkv_st {
        scr_store_c(b, r_part, Some(Opnd::Val(poff)), 0, q0, MemTy::B128);
        scr_store_c(b, r_part, Some(Opnd::Val(poff)), 16, q1, MemTy::B128);
    }

    emit_cluster_sync(b, cx, false);

    let r_qkw = b.buffer_desc(p_qkw, 1792 * 2);
    let r_qr_q = cx.scratch_desc(b, SCR_QR_FP8, MAX_BM * 1280);
    let r_qr_s = cx.scratch_desc(b, SCR_QR_SCALE, MAX_BM * 40);
    let r_cs = desc_rows_dyn(b, p_cs, cx.max_pos, 128);
    let r_pos = desc_rows_dyn(b, p_pos, cx.m_rows, 4);
    let r_swa = desc_rows_dyn(b, p_swa, cx.m_rows, 4);
    let r_win = desc_rows_dyn(b, p_win, cx.win_rows, 1024);

    let slot_n = cx.next_slot();
    let lds_base = cx.lds.base as i32;
    let wg_lt_bm = b.cmp(CmpPred::Lt, CmpTy::I32, cx.wg, bm);
    let wg_valid = b.cmp(CmpPred::Lt, CmpTy::I32, cx.wg, cx.m_rows);
    let tid_lt224 = b.cmp(CmpPred::Lt, CmpTy::I32, cx.tid, 224);
    let ld_act = cond_and(b, wg_valid, tid_lt224);
    let col_n = b.bind_i32(ev(cx.tid) * 8);
    let ks_offs: Vec<_> = (0..10i32).map(|ks| {
        let _t48 = b.bind_i32(((ks * bm + ev(cx.wg)) * 1792 + ev(col_n)) * 4);
        sel_i32(b, ld_act, _t48, OOB_OFF)
    }).collect();
    let ks_loads: Vec<_> = ks_offs.into_iter().map(|po| (
        scr_load_c(b, r_part, Some(Opnd::Val(po)), 0, MemTy::B128),
        scr_load_c(b, r_part, Some(Opnd::Val(po)), 16, MemTy::B128),
    )).collect();
    let mut sum8: Option<[ValueId; 8]> = None;
    for (p0, p1) in ks_loads {
        let cur = [
            f32_lane(b, p0, 0), f32_lane(b, p0, 1), f32_lane(b, p0, 2), f32_lane(b, p0, 3),
            f32_lane(b, p1, 0), f32_lane(b, p1, 1), f32_lane(b, p1, 2), f32_lane(b, p1, 3),
        ];
        sum8 = Some(match sum8 {
            None => cur,
            Some(prev) => std::array::from_fn(|q| b.add_f32(prev[q], cur[q])),
        });
    }
    let x_pk_n = pack_bf16x8(b, &sum8.unwrap());
    let _t49 = b.bind_i32(ev(col_n) * 2);
    let _t50 = sel_i32(b, tid_lt224, _t49, OOB_OFF);
    let g_pk_n = b.buffer_load_c(r_qkw, Some(Opnd::Val(_t50)), 0i32, 0, MemTy::B128, CachePolicy::NONE);

    let xf_n = bf16x8_to_f32(b, x_pk_n);
    let zf = b.c_f32(0.0);
    let mut sq = zf;
    for q in 0..8 {
        sq = b.let_(Op::FmaF32(Opnd::Val(xf_n[q]), Opnd::Val(xf_n[q]), Opnd::Val(sq)));
    }
    let _t51 = sel_f32(b, ld_act, sq, zf);
    let w_sum = group_allreduce_w(b, 32, 32, DppAluOp::AddF32, _t51);

    let _t52 = b.cmp(CmpPred::Eq, CmpTy::I32, cx.lane, 0);
    let _t53 = b.cmp(CmpPred::Lt, CmpTy::I32, cx.wave, 7);
    let w_st = cond_and(b, _t52, _t53);
    cx.lds.at(&slot_n).write(b, |b| {
        let _t54 = b.bind_i32(lds_base + ev(cx.wave) * 4);
        let la = sel_i32(b, w_st, _t54, lds_base + 128);
        let _t55 = b.bitcast_i32(w_sum);
        b.store_lds_b32(la, _t55);
    });
    b.wait_lds(0);
    b.barrier();

    let (rstd_q, rstd_kv) = cx.lds.at(&slot_n).read(b, |b| {
        let _t56 = b.c_i32(lds_base);
        let q0123 = b.load_lds_b128(_t56);
        let _t57 = b.c_i32(lds_base + 16);
        let q4_kv = b.load_lds_b128(_t57);
        b.wait_lds(0);
        let _t58 = f32_lane(b, q0123, 0);
        let _t59 = f32_lane(b, q0123, 1);
        let mut sq_q = b.add_f32(_t58, _t59);
        let _t60 = f32_lane(b, q0123, 2);
        sq_q = b.add_f32(sq_q, _t60);
        let _t61 = f32_lane(b, q0123, 3);
        sq_q = b.add_f32(sq_q, _t61);
        let _t62 = f32_lane(b, q4_kv, 0);
        sq_q = b.add_f32(sq_q, _t62);
        let _t63 = f32_lane(b, q4_kv, 1);
        let _t64 = f32_lane(b, q4_kv, 2);
        let sq_kv = b.add_f32(_t63, _t64);
        let eps = b.c_f32(1e-20);
        let _t65 = b.c_f32(1.0 / 1280.0);
        let mq = b.let_(Op::FmaF32(Opnd::Val(sq_q), Opnd::Val(_t65), Opnd::Val(eps)));
        let _t66 = b.c_f32(1.0 / 512.0);
        let mk = b.let_(Op::FmaF32(Opnd::Val(sq_kv), Opnd::Val(_t66), Opnd::Val(eps)));
        (b.un(UnOp::RsqF32, mq), b.un(UnOp::RsqF32, mk))
    });

    let is_q = b.cmp(CmpPred::Lt, CmpTy::I32, cx.tid, 160);
    let rstd = sel_f32(b, is_q, rstd_q, rstd_kv);
    let gf_n = bf16x8_to_f32(b, g_pk_n);
    let yn: [ValueId; 8] = std::array::from_fn(|q| {
        let t = b.mul_f32(xf_n[q], rstd);
        let yv = b.mul_f32(t, gf_n[q]);
        sel_f32(b, wg_valid, yv, zf)
    });

    let (fwd_q, e8_q_raw) = block32_e8m0(b, &yn, MxDtype::Fp8E4m3, MxRoundMode::RoundUp);
    let q8 = b.cvt_scale_pk8_fp8_f32(&yn, fwd_q);
    let st_qr = cond_and(b, wg_lt_bm, is_q);
    let _t69 = b.bind_i32(ev(cx.wg) * 1280 + ev(col_n));
    let _t70 = sel_i32(b, st_qr, _t69, OOB_OFF);
    scr_store_c(b, r_qr_q, Some(Opnd::Val(_t70)), 0, q8, MemTy::B64);

    let _t71 = b.bind_i32(ev(cx.lane) & 3);
    let _t72 = b.cmp(CmpPred::Eq, CmpTy::I32, _t71, 0);
    let st_qs = cond_and(b, st_qr, _t72);
    let e8_q = sel_i32(b, wg_valid, e8_q_raw, 0x7fi32);
    let _t73 = b.bind_i32(ev(cx.wg) * 40 + ev(cx.tid).lshr(2));
    let _t74 = sel_i32(b, st_qs, _t73, OOB_OFF);
    scr_store_c(b, r_qr_s, Some(Opnd::Val(_t74)), 0, e8_q, MemTy::U8);

    let _t75 = b.cmp(CmpPred::Ge, CmpTy::I32, cx.tid, 160);
    let is_kv_t = cond_and(b, _t75, tid_lt224);
    let kv_act = cond_and(b, wg_valid, is_kv_t);
    let _t76 = b.any_lane(kv_act);
    b.begin_if(_t76);
    {
        let kv_col = b.bind_i32((ev(cx.tid) - 160) * 8);
        let _t77 = b.bind_i32(ev(cx.wg) * 4);
        let pos_off = sel_i32(b, kv_act, _t77, OOB_OFF);
        let pos = b.buffer_load_c(r_pos, Some(Opnd::Val(pos_off)), 0i32, 0, MemTy::B32, CachePolicy::NONE);
        let swa_slot = b.buffer_load_c(r_swa, Some(Opnd::Val(pos_off)), 0i32, 0, MemTy::B32, CachePolicy::NONE);
        let pos_b = b.bind_i32(ev(pos).max(0i32) * 128);
        let _t78 = b.cmp(CmpPred::Ge, CmpTy::I32, kv_col, 448);
        let rope_ok = cond_and(b, kv_act, _t78);
        let pair_b = b.bind_i32(ev(kv_col) - 448);
        let _t79 = b.bind_i32(ev(pos_b) + ev(pair_b));
        let ca = sel_i32(b, rope_ok, _t79, OOB_OFF);
        let cos = b.buffer_load_c(r_cs, Some(ca.into()), 0i32, 0, MemTy::B64, CachePolicy::NONE);
        let sin = b.buffer_load_c(r_cs, Some(ca.into()), 0i32, 64, MemTy::B64, CachePolicy::NONE);
        let phase = b.frag_cat(&[cos.into(), sin.into()]);
        let table = cx.scratch_desc(b, SCR_ROPE, MAX_BM * 128);
        let _t80 = b.bind_i32(ev(cx.wg) * 128 + ev(pair_b) * 2);
        let _t81 = sel_i32(b, rope_ok, _t80, OOB_OFF);
        scr_store_c(b, table, Some(_t81.into()), 0, phase, MemTy::B128);
        let kv_out = rotate_bf16(b, &yn, phase, rope_ok, false);
        let _t82 = b.cmp(CmpPred::Ge, CmpTy::I32, swa_slot, 0);
        let _t83 = b.cmp(CmpPred::Lt, CmpTy::I32, swa_slot, cx.win_rows);
        let _t84 = cond_and(b, _t82, _t83);
        let swa_ok = cond_and(b, kv_act, _t84);
        let _t85 = b.bind_i32(ev(swa_slot) * 1024 + ev(kv_col) * 2);
        let _t86 = sel_i32(b, swa_ok, _t85, OOB_OFF);
        win_store_c(b, r_win, Some(Opnd::Val(_t86)), 0, kv_out, MemTy::B128);
    }
    b.end_if();
    b.barrier();
}

pub fn emit_wq_b_rope_w8(b: &mut FnBuilder, cx: &mut MonoCtx) {
    let p_w = b.let_(Op::KernargPtr { offset: KA_WQ_B_W });
    let p_s = b.let_(Op::KernargPtr { offset: KA_WQ_B_S });
    let r_w = b.buffer_desc(p_w, 32768 * 1280);
    let r_sw = b.buffer_desc(p_s, 1024 * 40);
    let r_q_out = cx.scratch_desc(b, SCR_Q_ROPED, cx.workspace.rows * 64 * 512 * 2);
    let table = cx.scratch_desc(b, SCR_ROPE, MAX_BM * 128);

    let mask_q = cluster_quad_mask(b, cx);
    let a_off_u = b.c_i32(SCR_QR_FP8 as i32);
    let sa_off_u = b.c_i32(SCR_QR_SCALE as i32);
    let z0 = b.c_i32(0);
    let c10 = b.c_i32(10);
    let active = b.cmp(CmpPred::Lt, CmpTy::I32, cx.wg, 256);

    let acc_frags = run_mxfp8_1m_bn128_w8(
        b, cx, active, a_off_u, 1280, sa_off_u, Some(mask_q), r_w, r_sw, cx.wg, 10, z0, c10, 10, Some(19),
    );
    emit_stamp(b, cx, 20);

    let m_tiles = acc_frags.len();
    let r_in_tile = b.bind_i32(ev(cx.wave) * 2 + ev(cx.lane_g));
    let col_global = b.bind_i32(ev(cx.wg) * 128 + ev(cx.lane_m) * 8);
    let col_in_head = b.bind_i32(ev(col_global) & 511);
    let is_rope_col = b.cmp(CmpPred::Ge, CmpTy::I32, col_in_head, 448);
    let pair_b = b.bind_i32(ev(col_in_head) - 448);

    let mut phase_offs = Vec::with_capacity(m_tiles);
    for mt in 0..m_tiles {
        let row = b.bind_i32(ev(r_in_tile) + (mt as i32 * 16));
        let valid = b.cmp(CmpPred::Lt, CmpTy::I32, row, cx.m_rows);
        let rope = cond_and(b, valid, is_rope_col);
        let _t87 = b.bind_i32(ev(row) * 128 + ev(pair_b) * 2);
        let offset = sel_i32(b, rope, _t87, OOB_OFF);
        phase_offs.push((row, valid, rope, offset));
    }
    let phases: Vec<_> = phase_offs
        .into_iter()
        .map(|(row, valid, rope, offset)| (row, valid, rope, scr_load_c(b, table, Some(offset.into()), 0, MemTy::B128)))
        .collect();

    let tr_tiles = transpose_acc_all_mt_w8(b, cx, &acc_frags);
    emit_stamp(b, cx, 21);

    let q_stores: Vec<_> = tr_tiles
        .into_iter()
        .zip(phases)
        .map(|(vals, (m_idx, st_ok, rope, phase))| {
            let q_pk = rotate_bf16(b, &vals, phase, rope, false);
            let _t88 = b.bind_i32((ev(m_idx) * 32768 + ev(col_global)) * 2);
            let q_off = sel_i32(b, st_ok, _t88, OOB_OFF);
            (q_off, q_pk)
        })
        .collect();
    for (q_off, q_pk) in q_stores {
        scr_store_c(b, r_q_out, Some(Opnd::Val(q_off)), 0, q_pk, MemTy::B128);
    }
    b.barrier();
}

// ==============================================================================================================================
// Stage 3 (`w8`, `256` threads = `8` waves, `<= 512` VGPRs/wave):
// * `1` wave per query token (`0..7`) computes all `160` `QK^T` scores in registers (`0` cross-wave `MLA_EXCHANGE` barriers!).
// * All `8` tokens' `P` fit in `MLA_P` (`40 KiB`), eliminating `windowed_p` inner loop & barriers on `bm128`!
// * `PV` holds `4 tokens x 4 D-subtiles = 128` accumulator VGPRs in `v256..v511` (`s_set_vgpr_msb`)!
// ==============================================================================================================================


pub fn emit_mla_h64_bf16_w8(b: &mut FnBuilder, cx: &mut MonoCtx) {
    let p_kv = b.let_(Op::KernargPtr { offset: KA_KV_POOL });
    let p_idx_p = b.let_(Op::KernargPtr { offset: KA_KV_IDX_P });
    let p_win = b.let_(Op::KernargPtr { offset: KA_WIN_KV });
    let p_idx_w = b.let_(Op::KernargPtr { offset: KA_KV_IDX_W });

    let r_kv = desc_rows_dyn(b, p_kv, cx.kv_rows, 1024);
    let r_win = desc_rows_dyn(b, p_win, cx.win_rows, 1024);
    let r_ip = desc_rows_dyn(b, p_idx_p, cx.m_rows, 512 * 4);
    let r_iw = desc_rows_dyn(b, p_idx_w, cx.m_rows, 128 * 4);

    let bm = cx.cfg.bm as i32;
    let m_cap = cx.workspace.rows as i32;
    let m_og_cap = MAX_BM as i32;
    let rows_per_seq: i32 = if bm <= 16 { 1 } else if bm <= 96 { 6 } else { 8 };

    let cl_in_half_raw = b.let_(Op::AndI32(Opnd::Val(cx.cluster_id), Opnd::I32(7)));
    let cl_in_half_u = b.let_(Op::MinI32(Opnd::Val(cl_in_half_raw), Opnd::I32(7)));
    let wic_hi_raw = b.let_(Op::LshrI32(Opnd::Val(cx.wg_in_cluster), Opnd::I32(3)));
    let wic_hi_u = b.let_(Op::MinI32(Opnd::Val(wic_hi_raw), Opnd::I32(1)));
    let seq = b.bind_i32(ev(cl_in_half_u) * 2 + ev(wic_hi_u));
    let max_seqs = (bm + rows_per_seq - 1) / rows_per_seq;
    let seq_cl_u = b.bind_i32(ev(seq).max(0i32).min(max_seqs - 1));
    let m_base = b.bind_i32(ev(seq) * rows_per_seq);
    let m_base_cl_u = b.bind_i32(ev(seq_cl_u) * rows_per_seq);

    let half_raw = b.let_(Op::LshrI32(Opnd::Val(cx.cluster_id), Opnd::I32(3)));
    let half_u = b.let_(Op::MinI32(Opnd::Val(half_raw), Opnd::I32(1)));
    let hg_local_raw = b.let_(Op::LshrI32(Opnd::Val(cx.wg_in_cluster), Opnd::I32(2)));
    let hg_local_u = b.let_(Op::AndI32(Opnd::Val(hg_local_raw), Opnd::I32(1)));
    let hg_local_c = b.let_(Op::MinI32(Opnd::Val(hg_local_u), Opnd::I32(1)));
    let h_grp = b.bind_i32(ev(half_u) * 2 + ev(hg_local_c));
    let split = b.let_(Op::AndI32(Opnd::Val(cx.wg_in_cluster), Opnd::I32(3)));
    let head_0 = b.bind_i32(ev(h_grp) * 16);

    let q_slot = cx.wave;
    let q_slot_cl = b.bind_i32(ev(q_slot).min(rows_per_seq - 1));
    let q_tok = b.bind_i32(ev(m_base) + ev(q_slot));
    let q_slot_ok = b.cmp(CmpPred::Lt, CmpTy::I32, q_slot, rows_per_seq);
    let q_tok_ok = b.cmp(CmpPred::Lt, CmpTy::I32, q_tok, cx.m_rows);
    let wave_active = cond_and(b, q_slot_ok, q_tok_ok);

    let q_lds_base = cx.mla_q.base as i32;
    let kv_lds_base = cx.mla_kv.base as i32;
    let meta_lds_base = cx.mla_meta.base as i32;
    const META_STRIDE: i32 = 640;

    b.cluster_barrier();
    let mask_q_mla = cluster_quad_mask(b, cx);
    let wave_u = b.read_first_lane(cx.wave);
    let wave_s = b.bind_i32(ev(wave_u) & 7);
    let producer = b.bind_cond(ev(wave_s).eq(0));
    let q_tile = TensorTile {
        data_size: 1,
        tensor_dim: [Opnd::I32(1024), Opnd::I32(16)],
        stride0: Opnd::I32(1024),
        tile: [1024, 16],
        pad: Some((256, 4)),
        wg_mask: 0,
    };
    let slot_q = SlotIdx::new(0, 0);
    b.begin_if(producer);
    cx.mla_q.at(&slot_q).write(b, |b| {
        for part in 0..rows_per_seq {
            if part >= 2 {
                b.wait_tensor(1);
            }
            let src = b.bind_i32(SCR_Q_ROPED as i32 + ((ev(m_base_cl_u) + part) * 64 + ev(head_0)) * 1024);
            let dst = q_lds_base + part * 16 * 1040;
            let (g0, g1) = b.tensor_desc_2d_m(&q_tile, cx.p_scratch.into(), src.into(), dst.into(), Some(mask_q_mla.into()));
            b.tensor_load_to_lds(g0.into(), g1.into(), None, MONO_TDM_CPOL);
        }
    });
    b.end_if();

    let neg_inf = b.c_f32(-1.0e30);
    let zf = b.c_f32(0.0);
    let l2e = b.c_f32(std::f32::consts::LOG2_E);
    let sm_l2 = b.mul_f32(cx.sm_scale, l2e);
    let r_ml = cx.scratch_desc(b, cx.workspace.ml, 4 * cx.workspace.rows * 64 * 8);
    let r_o = cx.scratch_desc(b, cx.workspace.partial, 2 * cx.workspace.half_bytes);
    let slot = SlotIdx::new(0, 0);
    let ord = b.bind_i32(ev(split) * 160 + ev(cx.tid));
    let used = b.cmp(CmpPred::Lt, CmpTy::I32, cx.tid, 160);
    let is_win = b.cmp(CmpPred::Ge, CmpTy::I32, ord, 512);
    let limit = sel_i32(b, is_win, cx.win_rows, cx.kv_rows);

    let mut idx_reqs = Vec::with_capacity(rows_per_seq as usize);
    for t in 0..rows_per_seq {
        let tok = b.bind_i32(ev(m_base) + t);
        let live = b.cmp(CmpPred::Lt, CmpTy::I32, tok, cx.m_rows);
        let ok = cond_and(b, live, used);
        let po0 = b.bind_i32((ev(tok) * 512 + ev(ord)) * 4);
        let wo0 = b.bind_i32((ev(tok) * 128 + ev(ord) - 512) * 4);
        let po1 = sel_i32(b, is_win, OOB_OFF, po0);
        let wo1 = sel_i32(b, is_win, wo0, OOB_OFF);
        let po = sel_i32(b, ok, po1, OOB_OFF);
        let wo = sel_i32(b, ok, wo1, OOB_OFF);
        idx_reqs.push((ok, po, wo));
    }
    let mut raw = Vec::with_capacity(rows_per_seq as usize);
    for (ok, po, wo) in idx_reqs {
        let ip = b.buffer_load_c(r_ip, Some(Opnd::Val(po)), 0i32, 0, MemTy::B32, CachePolicy::NONE);
        let iw = b.buffer_load_c(r_iw, Some(Opnd::Val(wo)), 0i32, 0, MemTy::B32, CachePolicy::NONE);
        raw.push((ok, ip, iw));
    }

    let mut indices = Vec::with_capacity(rows_per_seq as usize);
    for (ok, ip, iw) in raw {
        let id0 = sel_i32(b, is_win, iw, ip);
        let within = b.cmp(CmpPred::Lt, CmpTy::I32, id0, limit);
        let id1 = sel_i32(b, within, id0, -1i32);
        indices.push(sel_i32(b, ok, id1, -1i32));
    }

    let mut entries: Vec<_> = indices.iter().copied().enumerate().collect();
    let mut conflicts = b.c_i32(0);
    let mut level = indices;
    let widths: &[usize] = match rows_per_seq {
        8 => &[2, 4, 8],
        6 => &[2, 6],
        1 => &[],
        _ => unreachable!(),
    };
    for &width in widths {
        let fan_in = level.len() / (rows_per_seq as usize / width);
        let mut mismatch = b.c_i32(0);
        let mut next = Vec::new();
        for group in level.chunks_exact(fan_in) {
            let mut union = group[0];
            for &id in &group[1..] {
                let seen = b.cmp(CmpPred::Ge, CmpTy::I32, union, 0);
                let valid = b.cmp(CmpPred::Ge, CmpTy::I32, id, 0);
                let both = cond_and(b, seen, valid);
                let dx = b.bind_i32(ev(id) ^ ev(union));
                let dx = sel_i32(b, both, dx, 0i32);
                mismatch = b.bind_i32(ev(mismatch) | ev(dx));
                union = sel_i32(b, valid, id, union);
            }
            let base = match width { 2 => 8, 4 => 12, _ => 14 };
            entries.push((base + next.len(), union));
            next.push(union);
        }
        let ne0 = b.cmp(CmpPred::Ne, CmpTy::I32, mismatch, 0);
        let bf = sel_f32(b, ne0, Opnd::F32(1.0), zf);
        let bad = group_allreduce_w(b, 32, 32, DppAluOp::MaxF32, bf);
        let gt = b.cmp(CmpPred::Gt, CmpTy::F32, bad, 0.5f32);
        let bit = sel_i32(b, gt, if width == 6 { 8 } else { width as i32 }, 0i32);
        conflicts = b.bind_i32(ev(conflicts) | ev(bit));
        level = next;
    }

    let flags_base = cx.mla_exchange.base as i32;
    let flags_slot = SlotIdx::new(0, 0);
    let wr_cond = b.bind_cond(ev(wave_s).lt(5));
    b.begin_if(wr_cond);
    cx.mla_meta.at(&slot).write(b, |b| {
        let col = b.bind_i32((ev(cx.tid) & 255).min(159) * 4);
        for (tbl, val) in entries {
            let a = b.bind_i32(meta_lds_base + tbl as i32 * META_STRIDE + ev(col));
            b.store_lds_b32(a, val);
        }
    });
    cx.mla_exchange.at(&flags_slot).write(b, |b| {
        let a = b.bind_i32(flags_base + ev(cx.tid) * 4);
        b.store_lds_b32(a, conflicts);
    });
    b.end_if();
    b.wait_tensor(0);
    b.wait_lds(0);
    b.barrier();
    emit_stamp(b, cx, 22);

    let flag = cx.mla_exchange.at(&flags_slot).read(b, |b| {
        let flags: Vec<_> = (0..5).map(|w| {
            let a = b.c_i32(flags_base + w * 128);
            b.load_lds_b32(a)
        }).collect();
        b.wait_lds(0);
        flags.into_iter().reduce(|x, y| b.bind_i32(ev(x) | ev(y))).unwrap()
    });
    let flag_u = b.read_first_lane(flag);
    let pair = b.bind_cond((ev(flag_u) & 2).eq(0));
    let quad = b.bind_cond((ev(flag_u) & 6).eq(0));
    let share_all = b.bind_cond(ev(flag_u).eq(0));
    let mut passes = b.c_i32(rows_per_seq);
    let mut table_base = b.c_i32(0);
    if rows_per_seq > 1 {
        passes = sel_i32(b, pair, rows_per_seq / 2, passes);
        table_base = sel_i32(b, pair, 8i32, table_base);
        if rows_per_seq == 8 {
            passes = sel_i32(b, quad, 2i32, passes);
            table_base = sel_i32(b, quad, 12i32, table_base);
        }
        passes = sel_i32(b, share_all, 1i32, passes);
        table_base = sel_i32(b, share_all, 14i32, table_base);
    }

    let is_split3_u = b.let_(Op::CmpGeI32(Opnd::Val(split), Opnd::I32(3)));
    let r_tail = b.select_uniform_rsrc(is_split3_u, r_win, r_kv);

    // Keep all 16 Q fragments (128 VGPRs) across passes. Retire every wave's reads before P/KV reuse the LDS.
    let q_regs: [ValueId; 16] = cx.mla_q.at(&slot_q).read(b, |b| {
        let qaddr = b.bind_i32(q_lds_base + (ev(q_slot_cl) * 16 + ev(cx.lane_m)) * 1040 + ev(cx.lane_g) * 32);
        let regs = std::array::from_fn(|d| {
            let off = d as i32 * 64;
            let lo = load_lds_b128_off(b, qaddr, off);
            let hi = load_lds_b128_off(b, qaddr, off + 16);
            b.frag_cat(&[Opnd::Val(lo), Opnd::Val(hi)])
        });
        b.wait_lds(0);
        regs
    });
    b.barrier();

    let pass_var = b.begin_loop(&[(DType::I32, Opnd::I32(0))])[0];
    let pass = b.let_(Op::AddI32(Opnd::Var(pass_var), Opnd::I32(0)));
    let table = b.bind_i32((ev(table_base) + ev(pass)).max(0i32).min(14));

    let ids = cx.mla_meta.at(&slot).read(b, |b| {
        let base = b.bind_i32(meta_lds_base + ev(table) * META_STRIDE + ev(cx.wave) * 4);
        let ids: Vec<_> = (0..20).map(|i| {
            let a = b.bind_i32(ev(base) + i * 32);
            b.load_lds_b32(a)
        }).collect();
        b.wait_lds(0);
        ids
    });

    let lane_bytes = b.bind_i32(ev(cx.lane) * 16);
    let dst_wave_base = b.bind_i32(kv_lds_base + ev(cx.wave) * 1040 + ev(lane_bytes));
    for batch in 0..2usize {
        let mut reqs = Vec::with_capacity(10);
        for i in 10 * batch..10 * batch + 10 {
            let id = b.bitcast_i32(ids[i]);
            let valid = b.cmp(CmpPred::Ge, CmpTy::I32, id, 0);
            let off0 = b.bind_i32(ev(id) * 1024 + ev(lane_bytes));
            let off = sel_i32(b, valid, off0, OOB_OFF);
            let dst = b.bind_i32(ev(dst_wave_base) + (i as i32) * (8 * 1040));
            let (rsrc, pol) = if i < 4 { (r_kv, CachePolicy::NONE) } else { (r_tail, RW_DEV) };
            reqs.push((dst, rsrc, off, pol));
        }
        let mut loaded = Vec::with_capacity(10);
        for (dst, rsrc, off, pol) in reqs {
            let v0 = b.buffer_load_c(rsrc, Some(Opnd::Val(off)), 0i32, 0, MemTy::B128, pol);
            let v1 = b.buffer_load_c(rsrc, Some(Opnd::Val(off)), 0i32, 512, MemTy::B128, pol);
            loaded.push((dst, v0, v1));
        }
        cx.mla_kv.at(&slot).write(b, |b| {
            for (dst, v0, v1) in loaded {
                b.store_lds_b128(dst, v0);
                let dst_hi = b.bind_i32(ev(dst) + 512);
                b.store_lds_b128(dst_hi, v1);
            }
        });
    }
    b.wait_lds(0);
    b.barrier();

    let kaddr = b.bind_i32(kv_lds_base + ev(cx.lane_m) * 1040 + ev(cx.lane_g) * 32);
    let mut dots = [None; 10];
    for d in 0..16i32 {
        let q = q_regs[d as usize];
        for j_pair in (0..10).step_by(2) {
            let ks: [ValueId; 2] = cx.mla_kv.at(&slot).read(b, |b| std::array::from_fn(|j| {
                let off = d * 64 + (j_pair + j) as i32 * 16 * 1040;
                let lo = load_lds_b128_off(b, kaddr, off);
                let hi = load_lds_b128_off(b, kaddr, off + 16);
                b.frag_cat(&[Opnd::Val(lo), Opnd::Val(hi)])
            }));
            for (dot, k) in dots[j_pair..j_pair + 2].iter_mut().zip(ks) {
                *dot = Some(Opnd::Val(b.wmma(WmmaKind::Bf16_16x16x32, k, q, *dot)));
            }
        }
    }

    let mask_base = b.bind_i32(meta_lds_base + ev(q_slot_cl) * META_STRIDE + ev(cx.lane_g) * 32);
    let mut scores = [zf; 80];
    for j_tile in 0..10 {
        let masks = cx.mla_meta.at(&slot).read(b, |b| {
            let off = j_tile as i32 * 64;
            let lo = load_lds_b128_off(b, mask_base, off);
            let hi = load_lds_b128_off(b, mask_base, off + 16);
            if j_tile == 9 {
                b.wait_lds(0);
            }
            [lo, hi]
        });
        let dot = dots[j_tile].unwrap();
        for j in 0..8 {
            let bits = b.frag_slice(dot, j as u8, 1);
            let xf = b.bitcast_f32(bits);
            let score = b.mul_f32(xf, sm_l2);
            let id = b.frag_slice(masks[j / 4], (j % 4) as u8, 1);
            let valid = b.cmp(CmpPred::Ge, CmpTy::I32, id, 0);
            scores[j_tile * 8 + j] = sel_f32(b, valid, score, neg_inf);
        }
    }

    let mx_local = scores.into_iter().reduce(|x, y| b.max_f32(x, y)).unwrap();
    let mx_other = swap_lane16_f32(b, cx, mx_local);
    let mx = b.max_f32(mx_local, mx_other);
    let mut sums = [zf; 8];
    let mut packed = Vec::with_capacity(10);
    for row in scores.chunks_exact(8) {
        let p: [ValueId; 8] = std::array::from_fn(|j| {
            let dx = b.sub_f32(row[j], mx);
            let px0 = b.exp2_f32(dx);
            let valid = b.cmp(CmpPred::Gt, CmpTy::F32, row[j], -1.0e29f32);
            let px = sel_f32(b, valid, px0, zf);
            sums[j] = b.add_f32(sums[j], px);
            px
        });
        packed.push(pack_bf16x8(b, &p));
    }
    let sum_local = sums.into_iter().reduce(|x, y| b.add_f32(x, y)).unwrap();
    let sum_other = swap_lane16_f32(b, cx, sum_local);
    let sum = b.add_f32(sum_local, sum_other);

    let pbase = cx.mla_p.base as i32;
    cx.mla_p.at(&slot).write(b, |b| {
        for (j, &p) in packed.iter().enumerate() {
            let a = b.bind_i32(pbase + (ev(q_slot) * 10 + j as i32) * 512 + ev(cx.lane) * 16);
            b.store_lds_b128(a, p);
        }
    });
    b.wait_lds(0);
    b.barrier();

    let low = b.cmp(CmpPred::Eq, CmpTy::I32, cx.lane_g, 0);
    let writer = cond_and(b, low, wave_active);
    let q_pair = b.bind_i32(ev(q_slot).lshr(1));
    let mut q_target = sel_i32(b, pair, q_pair, q_slot);
    if rows_per_seq == 8 {
        let q_quad = b.bind_i32(ev(q_slot).lshr(2));
        q_target = sel_i32(b, quad, q_quad, q_target);
    }
    let mine_sub = b.cmp(CmpPred::Eq, CmpTy::I32, pass, q_target);
    let emit0 = cond_or(b, share_all, mine_sub);
    let emit_ml = cond_and(b, writer, emit0);
    let mlo0 = b.bind_i32(((ev(split) * m_cap + ev(q_tok)) * 64 + ev(head_0) + ev(cx.lane_m)) * 8);
    let mlo = sel_i32(b, emit_ml, mlo0, OOB_OFF);
    let mx_i = b.bitcast_i32(mx);
    let sum_i = b.bitcast_i32(sum);
    let ml_frag = b.frag2(mx_i, sum_i);
    scr_store_c(b, r_ml, Some(Opnd::Val(mlo)), 0, ml_frag, MemTy::B64);

    let vl = b.bind_i32((ev(cx.lane_g) * 8 + (ev(cx.lane) & 7)) * 1040 + (ev(cx.lane) & 8) * 2);
    let va = b.bind_i32(kv_lds_base + ev(vl) + ev(cx.wave) * 128);
    let pa = b.bind_i32(pbase + ev(cx.lane) * 16);
    let chunk_base = b.bind_i32(ev(cx.wave) * 8 + ev(cx.lane_g));

    // Unroll one exact divisor of the token count; no partial PV tile or tail predicate.
    let pv_step = match rows_per_seq { 8 => 4, 6 => 3, _ => 1 };
    let pv_var = b.begin_loop(&[(DType::I32, Opnd::I32(0))])[0];
    {
        let pv_base = b.add_i32(Opnd::Var(pv_var), 0i32);
        // Make the induction bound explicit for the LDS address verifier.
        let p_row = b.bind_i32(ev(pv_base).max(0i32).min(rows_per_seq - pv_step));
        let pa_tile = b.bind_i32(ev(pa) + ev(p_row) * 5120);
        let mut acc = vec![[None; 4]; pv_step as usize];
        for k in 0..5 {
            let vs: [ValueId; 4] = cx.mla_kv.at(&slot).read(b, |b| std::array::from_fn(|j| {
                let a = b.bind_i32(ev(va) + k * 32 * 1040 + j as i32 * 32);
                let c = b.bind_i32(ev(a) + 16 * 1040);
                let lo = b.load_lds_tr16_b128(a);
                let hi = b.load_lds_tr16_b128(c);
                b.frag_cat(&[Opnd::Val(lo), Opnd::Val(hi)])
            }));
            let ps: Vec<ValueId> = cx.mla_p.at(&slot).read(b, |b| {
                let res: Vec<_> = (0..pv_step).map(|t_rel| {
                    let off = t_rel * 5120 + k * 1024;
                    let lo = load_lds_b128_off(b, pa_tile, off);
                    let hi = load_lds_b128_off(b, pa_tile, off + 512);
                    b.frag_cat(&[Opnd::Val(lo), Opnd::Val(hi)])
                }).collect();
                if k == 4 {
                    b.wait_lds(0);
                }
                res
            });
            for (row_acc, p) in acc.iter_mut().zip(ps) {
                for (a, v) in row_acc.iter_mut().zip(vs) {
                    *a = Some(Opnd::Val(b.wmma(WmmaKind::Bf16_16x16x32, v, p, *a)));
                }
            }
        }
        let mut pv_stores = Vec::with_capacity(pv_step as usize * 4);
        for (t_rel, pv_quad) in acc.into_iter().enumerate() {
            let t = b.bind_i32(ev(pv_base) + t_rel as i32);
            let t_pair = b.bind_i32(ev(t).lshr(1));
            let mut target = sel_i32(b, pair, t_pair, t);
            if rows_per_seq == 8 {
                let t_quad = b.bind_i32(ev(t).lshr(2));
                target = sel_i32(b, quad, t_quad, target);
            }
            let eq_t = b.cmp(CmpPred::Eq, CmpTy::I32, pass, target);
            let mine = cond_or(b, share_all, eq_t);
            let m = b.bind_i32(ev(m_base) + ev(t));
            let valid = b.cmp(CmpPred::Lt, CmpTy::I32, m, cx.m_rows);
            let emit = cond_and(b, valid, mine);
            let row_head_base = b.bind_i32((ev(h_grp) * (4 * m_cap) + ev(split) * m_cap + ev(m)) * 64);
            let row_off = b.bind_i32(((ev(row_head_base) + ev(chunk_base)) * 16 + ev(cx.lane_m)) * 32);
            for (j, a) in pv_quad.into_iter().enumerate() {
                let off0 = b.bind_i32(ev(row_off) + j as i32 * (2 * 16 * 32));
                let off = sel_i32(b, emit, off0, OOB_OFF);
                let av = a.unwrap();
                let d0 = b.frag_slice(av, 0, 4);
                let d1 = b.frag_slice(av, 4, 4);
                pv_stores.push((off, d0, d1));
            }
        }
        for (off, d0, d1) in pv_stores {
            scr_store_c(b, r_o, Some(Opnd::Val(off)), 0, d0, MemTy::B128);
            scr_store_c(b, r_o, Some(Opnd::Val(off)), 16, d1, MemTy::B128);
        }
        let pv_next = b.bind_i32(ev(pv_base) + pv_step);
        let pv_done = b.cmp(CmpPred::Ge, CmpTy::I32, pv_next, rows_per_seq);
        b.break_if(pv_done);
        b.set_var(pv_var, pv_next);
    }
    b.end_loop();
    b.barrier();

    let next = b.bind_i32(ev(pass) + 1);
    let done = b.cmp(CmpPred::Ge, CmpTy::I32, next, passes);
    b.break_if(done);
    b.set_var(pass_var, next);
    b.end_loop();

    b.fence_release_lite();
    b.barrier();
    b.cluster_barrier();
    b.fence_acquire_lite();
    emit_stamp(b, cx, 23);

    let p_sink = b.let_(Op::KernargPtr { offset: KA_ATTN_SINK });
    let r_sink = b.buffer_desc(p_sink, 64 * 4);
    let table_r = cx.scratch_desc(b, SCR_ROPE, MAX_BM * 128);
    let r_og_q = cx.scratch_desc(b, cx.workspace.grouped, 8 * MAX_BM * 4096);
    let r_og_s = cx.scratch_desc(b, cx.workspace.scales, 8 * MAX_BM * 128);

    let hd_rd = cx.lane_m;
    let d8_loc_rd = b.bind_i32(ev(cx.wave) * 2 + ev(cx.lane_g));
    let head_rd = b.bind_i32(ev(head_0) + ev(hd_rd));
    let d8_rd = b.bind_i32(ev(split) * 16 + ev(d8_loc_rd));
    let col_in_head_rd = b.bind_i32(ev(d8_rd) * 8);
    let pair_b_rd = b.bind_i32(ev(col_in_head_rd) - 448);
    let rope_rd = b.cmp(CmpPred::Ge, CmpTy::I32, col_in_head_rd, 448);
    let so_rd = b.bind_i32(ev(head_rd) * 4);
    let sink_raw = b.buffer_load_c(r_sink, Some(Opnd::Val(so_rd)), 0i32, 0, MemTy::B32, CachePolicy::NONE);
    let sink_f = b.bitcast_f32(sink_raw);
    let sink = b.mul_f32(sink_f, l2e);

    let hd_q = b.bind_i32(ev(cx.tid).lshr(4) & 15);
    let d8_loc_q = b.bind_i32(ev(cx.tid) & 15);
    let head_q = b.bind_i32(ev(head_0) + ev(hd_q));
    let d8_q = b.bind_i32(ev(split) * 16 + ev(d8_loc_q));
    let col_in_head_q = b.bind_i32(ev(d8_q) * 8);
    let group_q = b.bind_i32(ev(head_q).lshr(3));
    let grp_col_q = b.bind_i32((ev(head_q) & 7) * 512 + ev(col_in_head_q));
    let blk_g_q = b.bind_i32(ev(grp_col_q).lshr(5));
    let sc_lane = b.bind_i32(ev(cx.lane) & 3);
    let is_c0 = b.cmp(CmpPred::Eq, CmpTy::I32, sc_lane, 0);
    let lds_ct_base = cx.lds.base as i32;

    // [3c] Each iteration drains the corner-turn reads before reusing the LDS slot.
    let ct_slot = cx.next_slot();
    let ep_step = if rows_per_seq >= 2 { 2 } else { 1 };
    let chunk_rp = ep_step as usize;
    let ep_var = b.begin_loop(&[(DType::I32, Opnd::I32(0))])[0];
    {
        let rp_base = b.add_i32(Opnd::Var(ep_var), 0i32);
        let mut batch_meta = Vec::with_capacity(chunk_rp);
        let mut split_offs = Vec::with_capacity(chunk_rp);
        for tok_rel in 0..ep_step {
            let m_out = b.bind_i32(ev(m_base) + ev(rp_base) + tok_rel);
            let m_in_bm = b.cmp(CmpPred::Lt, CmpTy::I32, m_out, bm);
            let valid = b.cmp(CmpPred::Lt, CmpTy::I32, m_out, cx.m_rows);
            let m_valid = cond_and(b, m_in_bm, valid);
            let rope_ok = cond_and(b, m_valid, rope_rd);
            let s_offs: [(ValueId, ValueId); 4] = std::array::from_fn(|s_idx| {
                let row = b.bind_i32(ev(m_out) + (s_idx as i32) * m_cap);
                let mlo0 = b.bind_i32((ev(row) * 64 + ev(head_rd)) * 8);
                let mlo = sel_i32(b, m_valid, mlo0, OOB_OFF);
                let off0 = b.bind_i32((((ev(h_grp) * (4 * m_cap) + ev(row)) * 64 + ev(d8_rd)) * 16 + ev(hd_rd)) * 32);
                let off = sel_i32(b, m_valid, off0, OOB_OFF);
                (mlo, off)
            });
            batch_meta.push((m_out, m_in_bm, m_valid, rope_ok));
            split_offs.push(s_offs);
        }

        let mut all_parts = Vec::with_capacity(chunk_rp);
        for s_offs in split_offs {
            let parts: Vec<_> = s_offs
                .into_iter()
                .map(|(mlo, off)| (
                    scr_load_c(b, r_ml, Some(Opnd::Val(mlo)), 0, MemTy::B64),
                    scr_load_c(b, r_o, Some(Opnd::Val(off)), 0, MemTy::B128),
                    scr_load_c(b, r_o, Some(Opnd::Val(off)), 16, MemTy::B128),
                ))
                .collect();
            all_parts.push(parts);
        }

        let mut combined = Vec::with_capacity(chunk_rp);
        for ((m_out, m_in_bm, m_valid, rope_ok), parts) in batch_meta.into_iter().zip(all_parts) {
            let mut mx = sink;
            let mut stats = Vec::with_capacity(4);
            for (ml, lo, hi) in parts {
                let m = f32_lane(b, ml, 0);
                let l = f32_lane(b, ml, 1);
                mx = b.max_f32(mx, m);
                stats.push((m, l, lo, hi));
            }
            let d0 = b.sub_f32(sink, mx);
            let mut denom = b.exp2_f32(d0);
            let mut out = [zf; 8];
            for (m, l, lo, hi) in stats {
                let dm = b.sub_f32(m, mx);
                let w = b.exp2_f32(dm);
                denom = b.let_(Op::FmaF32(l.into(), w.into(), denom.into()));
                for (j, acc) in out.iter_mut().enumerate() {
                    let v = f32_lane(b, if j < 4 { lo } else { hi }, (j % 4) as u8);
                    *acc = b.let_(Op::FmaF32(v.into(), w.into(), (*acc).into()));
                }
            }
            let inv = b.rcp_f32(denom);
            let o_norm: [ValueId; 8] = out.map(|x| {
                let v = b.mul_f32(x, inv);
                sel_f32(b, m_valid, v, zf)
            });
            let r_addr = b.bind_i32(ev(m_out) * 128 + ev(pair_b_rd) * 2);
            let r_off = sel_i32(b, rope_ok, r_addr, OOB_OFF);
            combined.push((m_out, m_in_bm, m_valid, rope_ok, r_off, o_norm));
        }

        let phases: Vec<_> = combined.iter().map(|&(_, _, _, _, r_off, _)| {
            scr_load_c(b, table_r, Some(r_off.into()), 0, MemTy::B128)
        }).collect();

        let mut meta_q = Vec::with_capacity(chunk_rp);
        cx.lds.at(&ct_slot).write(b, |b| {
            let mut wrs = Vec::with_capacity(chunk_rp);
            for (sub_i, ((m_out, m_in_bm, m_valid, rope_ok, _, o_norm), phase)) in combined.into_iter().zip(phases).enumerate() {
                let inv_bf16 = rotate_bf16(b, &o_norm, phase, rope_ok, true);
                let wr_a = b.bind_i32(lds_ct_base + ((sub_i as i32 * 16 + ev(hd_rd)) * 17 + ev(d8_loc_rd)) * 16);
                wrs.push((wr_a, inv_bf16));
                meta_q.push((m_out, m_in_bm, m_valid));
            }
            for (wr_a, inv_bf16) in wrs {
                b.store_lds_b128(wr_a, inv_bf16);
            }
        });
        b.wait_lds(0);
        b.barrier();

        let q_frags: Vec<ValueId> = cx.lds.at(&ct_slot).read(b, |b| {
            let rds: Vec<_> = (0..chunk_rp)
                .map(|sub_i| {
                    let rd_a = b.bind_i32(lds_ct_base + ((sub_i as i32 * 16 + ev(hd_q)) * 17 + ev(d8_loc_q)) * 16);
                    b.load_lds_b128(rd_a)
                })
                .collect();
            b.wait_lds(0);
            rds
        });
        b.barrier();

        let mut og_stores = Vec::with_capacity(chunk_rp);
        for ((m_out, m_in_bm, m_valid), q_bf16) in meta_q.into_iter().zip(q_frags) {
            let inv_rounded = bf16x8_to_f32(b, q_bf16);
            let (fwd_o, e8_o_raw) = block32_e8m0(b, &inv_rounded, MxDtype::Fp8E4m3, MxRoundMode::RoundUp);
            let q8 = b.cvt_scale_pk8_fp8_f32(&inv_rounded, fwd_o);
            let qo0 = b.bind_i32((ev(group_q) * m_og_cap + ev(m_out)) * 4096 + ev(grp_col_q));
            let q_off = sel_i32(b, m_in_bm, qo0, OOB_OFF);
            let st_sc = cond_and(b, m_in_bm, is_c0);
            let e8_o = sel_i32(b, m_valid, e8_o_raw, 0x7fi32);
            let so0 = b.bind_i32((ev(group_q) * m_og_cap + ev(m_out)) * 128 + ev(blk_g_q));
            let s_off = sel_i32(b, st_sc, so0, OOB_OFF);
            og_stores.push((q_off, q8, s_off, e8_o));
        }
        for (q_off, q8, s_off, e8_o) in og_stores {
            scr_store_c(b, r_og_q, Some(Opnd::Val(q_off)), 0, q8, MemTy::B64);
            scr_store_c(b, r_og_s, Some(Opnd::Val(s_off)), 0, e8_o, MemTy::U8);
        }

        let ep_next = b.bind_i32(ev(rp_base) + ep_step);
        let ep_done = b.cmp(CmpPred::Ge, CmpTy::I32, ep_next, rows_per_seq);
        b.break_if(ep_done);
        b.set_var(ep_var, ep_next);
    }
    b.end_loop();
    b.barrier();
}

pub fn emit_wo_a_quant_w8(b: &mut FnBuilder, cx: &mut MonoCtx) {
    let p_w = b.let_(Op::KernargPtr { offset: KA_WO_A_W });
    let p_s = b.let_(Op::KernargPtr { offset: KA_WO_A_S });

    let r_w = b.buffer_desc(p_w, 8 * 1024 * 4096);
    let r_sw = b.buffer_desc(p_s, 8 * 32 * 128);
    let r_part = cx.scratch_desc(b, cx.workspace.partial, cx.workspace.half_bytes + WOA_BYTES);
    let r_yq = cx.scratch_desc(b, SCR_Y_WOA_FP8, 6 * MAX_BM * 1536);
    let r_ys = cx.scratch_desc(b, SCR_Y_WOA_SCALE, 6 * MAX_BM * 48);

    let bm = cx.cfg.bm as i32;
    let grp_raw = b.let_(Op::LshrI32(Opnd::Val(cx.cluster_id), Opnd::I32(1)));
    let grp = b.let_(Op::MinI32(Opnd::Val(grp_raw), Opnd::I32(7)));
    let cl_odd = b.bind_i32(ev(cx.cluster_id) & 1);
    let nt_in_grp = b.bind_i32(ev(cl_odd) * 4 + ev(cx.wg_in_cluster).lshr(2));
    let ks_raw = b.let_(Op::AndI32(Opnd::Val(cx.wg_in_cluster), Opnd::I32(3)));
    let ks = b.let_(Op::MinI32(Opnd::Val(ks_raw), Opnd::I32(3)));
    let n_tile_global = b.bind_i32(ev(grp) * 8 + ev(nt_in_grp));
    let k_blk_start = b.bind_i32(ev(ks) * 8);
    let a_off_u = b.bind_i32(cx.workspace.grouped as i32 + ev(grp) * (MAX_BM as i32 * 4096) + ev(ks) * 1024);
    let sa_off_u = b.bind_i32(cx.workspace.scales as i32 + ev(grp) * (MAX_BM as i32 * 128) + ev(ks) * 32);
    let active = b.cmp(CmpPred::Lt, CmpTy::I32, cx.wg, 256);
    let c8_blk = b.c_i32(8);

    let acc_frags = run_mxfp8_1m_bn128_w8(
        b, cx, active, a_off_u, 4096, sa_off_u, None, r_w, r_sw, n_tile_global, 32, k_blk_start, c8_blk, 8, None,
    );
    let tr_tiles = transpose_acc_all_mt_w8(b, cx, &acc_frags);

    let r_in_tile = b.bind_i32(ev(cx.wave) * 2 + ev(cx.lane_g));
    let col_global = b.bind_i32(ev(n_tile_global) * 128 + ev(cx.lane_m) * 8);

    let woa_st: Vec<_> = tr_tiles.into_iter().enumerate().map(|(mt, vals)| {
        let m_idx = b.bind_i32(ev(r_in_tile) + (mt as i32 * 16));
        let st_ok = b.cmp(CmpPred::Lt, CmpTy::I32, m_idx, cx.m_rows);
        let po0 = b.bind_i32(ev(cx.half_id) * cx.workspace.half_bytes as i32 + ((ev(ks) * bm + ev(m_idx)) * 4096 + (ev(col_global) & 4095)) * 4);
        let poff = sel_i32(b, st_ok, po0, OOB_OFF);
        let q0 = frag4_f32(b, vals[0], vals[1], vals[2], vals[3]);
        let q1 = frag4_f32(b, vals[4], vals[5], vals[6], vals[7]);
        (poff, q0, q1)
    }).collect();
    for (poff, q0, q1) in woa_st {
        scr_store_c(b, r_part, Some(Opnd::Val(poff)), 0, q0, MemTy::B128);
        scr_store_c(b, r_part, Some(Opnd::Val(poff)), 16, q1, MemTy::B128);
    }

    b.fence_release_lite();
    b.barrier();
    b.cluster_barrier();
    b.fence_acquire_lite();

    let thr_cl = b.bind_i32(ev(cx.wg_in_cluster) * 256 + ev(cx.tid));
    let r_sub = b.bind_i32(ev(thr_cl).lshr(6));
    let c8_cl = b.bind_i32((ev(thr_cl) & 63) * 8);
    let col_cl = b.bind_i32(ev(cx.cluster_id) * 512 + ev(c8_cl));
    let half_y_raw = b.let_(Op::LshrI32(Opnd::Val(cx.cluster_id), Opnd::I32(3)));
    let half_y = b.let_(Op::MinI32(Opnd::Val(half_y_raw), Opnd::I32(1)));
    let cl_h = b.bind_i32(ev(cx.cluster_id) & 7);
    let col_half = b.bind_i32(ev(col_cl) & 4095);
    let ge3 = b.cmp(CmpPred::Ge, CmpTy::I32, cl_h, 3);
    let ge6 = b.cmp(CmpPred::Ge, CmpTy::I32, cl_h, 6);
    let slab_t = sel_i32(b, ge3, 1i32, 0i32);
    let slab = sel_i32(b, ge6, 2i32, slab_t);
    let col_s = b.bind_i32((ev(col_half) - ev(slab) * 1536).max(0i32).min(1528));
    let slab6 = b.bind_i32(ev(half_y) * 3 + ev(slab));
    let blk_s = b.bind_i32(ev(col_s).lshr(5));
    let lane_m3 = b.bind_i32(ev(cx.lane) & 3);
    let is_c0 = b.cmp(CmpPred::Eq, CmpTy::I32, lane_m3, 0);
    let zf = b.c_f32(0.0);

    let n_sub_p = (bm + 63) / 64;
    for sp in 0..n_sub_p {
        let r_m = b.bind_i32(ev(r_sub) + sp * 64);
        let in_bm = b.cmp(CmpPred::Lt, CmpTy::I32, r_m, bm);
        let lt_m = b.cmp(CmpPred::Lt, CmpTy::I32, r_m, cx.m_rows);
        let m_valid = cond_and(b, in_bm, lt_m);
        let ks4_offs: Vec<_> = (0..4i32).map(|s_idx| {
            let po0 = b.bind_i32(ev(cx.half_id) * cx.workspace.half_bytes as i32 + ((s_idx * bm + ev(r_m)) * 4096 + (ev(col_cl) & 4095)) * 4);
            sel_i32(b, m_valid, po0, OOB_OFF)
        }).collect();
        let ks4: Vec<_> = ks4_offs.into_iter().map(|po| (
            scr_load_c(b, r_part, Some(Opnd::Val(po)), 0, MemTy::B128),
            scr_load_c(b, r_part, Some(Opnd::Val(po)), 16, MemTy::B128),
        )).collect();
        let mut sum8 = [zf; 8];
        for (s, (p0, p1)) in ks4.into_iter().enumerate() {
            let cur = [
                f32_lane(b, p0, 0), f32_lane(b, p0, 1), f32_lane(b, p0, 2), f32_lane(b, p0, 3),
                f32_lane(b, p1, 0), f32_lane(b, p1, 1), f32_lane(b, p1, 2), f32_lane(b, p1, 3),
            ];
            for q in 0..8usize {
                sum8[q] = if s == 0 { cur[q] } else { b.add_f32(sum8[q], cur[q]) };
            }
        }
        for q in 0..8usize {
            sum8[q] = sel_f32(b, m_valid, sum8[q], zf);
        }
        let y_pk = pack_bf16x8(b, &sum8);
        let y_rounded = bf16x8_to_f32(b, y_pk);
        let (fwd, e8_raw) = block32_e8m0(b, &y_rounded, MxDtype::Fp8E4m3, MxRoundMode::RoundUp);
        let q8 = b.cvt_scale_pk8_fp8_f32(&y_rounded, fwd);

        let yo0 = b.bind_i32((ev(slab6) * MAX_BM as i32 + ev(r_m)) * 1536 + ev(col_s));
        let y_off = sel_i32(b, in_bm, yo0, OOB_OFF);
        scr_store_c(b, r_yq, Some(Opnd::Val(y_off)), 0, q8, MemTy::B64);

        let st_s = cond_and(b, in_bm, is_c0);
        let e8 = sel_i32(b, m_valid, e8_raw, 0x7fi32);
        let so0 = b.bind_i32((ev(slab6) * MAX_BM as i32 + ev(r_m)) * 48 + ev(blk_s));
        let s_off = sel_i32(b, st_s, so0, OOB_OFF);
        scr_store_c(b, r_ys, Some(Opnd::Val(s_off)), 0, e8, MemTy::U8);
    }
    b.barrier();
}

pub fn emit_wo_b_split_w8(b: &mut FnBuilder, cx: &mut MonoCtx) {
    let bm = cx.cfg.bm as i32;
    let p_w = b.let_(Op::KernargPtr { offset: KA_WO_B_W });
    let p_s = b.let_(Op::KernargPtr { offset: KA_WO_B_S });

    let r_w = b.buffer_desc(p_w, 5120 * 8192);
    let r_sw = b.buffer_desc(p_s, 160 * 256);
    let r_out = cx.scratch_desc(b, cx.workspace.partial + WOA_BYTES, cx.workspace.half_bytes + WOB_BYTES);

    let active = b.cmp(CmpPred::Lt, CmpTy::I32, cx.wg_in_half, 120);
    let ge40 = b.cmp(CmpPred::Ge, CmpTy::I32, cx.wg_in_half, 40);
    let ge80 = b.cmp(CmpPred::Ge, CmpTy::I32, cx.wg_in_half, 80);
    let ks_t = sel_i32(b, ge40, 1i32, 0i32);
    let ks_sub = sel_i32(b, ge80, 2i32, ks_t);
    let n_tile_c = b.bind_i32((ev(cx.wg_in_half) - ev(ks_sub) * 40).max(0i32).min(39));

    let half_raw = b.let_(Op::LshrI32(Opnd::Val(cx.cluster_id), Opnd::I32(3)));
    let half_u = b.let_(Op::MinI32(Opnd::Val(half_raw), Opnd::I32(1)));
    let k_blk_start = b.bind_i32(ev(half_u) * 32 + ev(ks_sub) * 12);
    let is_ks2 = b.cmp(CmpPred::Eq, CmpTy::I32, ks_sub, 2);
    let k_cnt_v = sel_i32(b, is_ks2, 8i32, 12i32);

    let quad_loc_raw = b.let_(Op::LshrI32(Opnd::Val(cx.wg_in_cluster), Opnd::I32(2)));
    let quad_loc = b.let_(Op::MinI32(Opnd::Val(quad_loc_raw), Opnd::I32(3)));
    let cl_h_u = b.let_(Op::AndI32(Opnd::Val(cx.cluster_id), Opnd::I32(7)));
    let quad_in_half = b.bind_i32(ev(cl_h_u) * 4 + ev(quad_loc));
    let q_mul = b.mul_i32(quad_in_half, Opnd::I32(205));
    let ks_q_u = b.let_(Op::LshrI32(Opnd::Val(q_mul), Opnd::I32(11)));
    let ks_u = b.let_(Op::MinI32(Opnd::Val(ks_q_u), Opnd::I32(2)));
    let slab6_u = b.bind_i32(ev(half_u) * 3 + ev(ks_u));
    let a_off_u = b.bind_i32(SCR_Y_WOA_FP8 as i32 + ev(slab6_u) * (MAX_BM as i32 * 1536));
    let sa_off_u = b.bind_i32(SCR_Y_WOA_SCALE as i32 + ev(slab6_u) * (MAX_BM as i32 * 48));
    let mask_q5 = cluster_quad_mask(b, cx);

    let acc_frags = run_mxfp8_1m_bn128_w8(
        b, cx, active, a_off_u, 8192, sa_off_u, Some(mask_q5), r_w, r_sw, n_tile_c, 64, k_blk_start, k_cnt_v, 12, None,
    );
    let tr_tiles = transpose_acc_all_mt_w8(b, cx, &acc_frags);

    let r_in_tile = b.bind_i32(ev(cx.wave) * 2 + ev(cx.lane_g));
    let col_global = b.bind_i32(ev(n_tile_c) * 128 + ev(cx.lane_m) * 8);

    let wob_st: Vec<_> = tr_tiles.into_iter().enumerate().map(|(mt, vals)| {
        let m_idx = b.bind_i32(ev(r_in_tile) + (mt as i32 * 16));
        let m_ok = b.cmp(CmpPred::Lt, CmpTy::I32, m_idx, cx.m_rows);
        let st_ok = cond_and(b, active, m_ok);
        let oo0 = b.bind_i32(ev(cx.half_id) * cx.workspace.half_bytes as i32 + ((ev(ks_sub) * bm + ev(m_idx)) * 5120 + ev(col_global)) * 4);
        let o_off = sel_i32(b, st_ok, oo0, OOB_OFF);
        let q0 = frag4_f32(b, vals[0], vals[1], vals[2], vals[3]);
        let q1 = frag4_f32(b, vals[4], vals[5], vals[6], vals[7]);
        (o_off, q0, q1)
    }).collect();
    for (o_off, q0, q1) in wob_st {
        scr_store_c(b, r_out, Some(Opnd::Val(o_off)), 0, q0, MemTy::B128);
        scr_store_c(b, r_out, Some(Opnd::Val(o_off)), 16, q1, MemTy::B128);
    }
    b.barrier();
}
