//! 8-wave (`512`-thread, 2 waves/SIMD) half-tile ping-pong FP8 PTPC GEMM + Ulysses All-to-All (`gfx950` / MI355X).
//!
//! Architecture:
//! - Identical kernarg ABI (`0..148`) and host contract to `gemm_a2a.rs`, with 8 waves/CU (`48 VGPR + 192 AGPR = 240 <= 256`,
//!   `133,120 B` LDS) for high-K / L2-oversubscribed shapes like Llama-3.1-405B (`4096x18432x16384`).
//! - Contiguous `[M, K]` A and preshuffled `[N, K]` B -> zero branches inside the 4-phase half-wave ping-pong K-loop
//!   (only `a_off += 128; b_off += 2048;`, unscaled 8-byte `v_mfma_f32_16x16x128_f8f6f4`).
//! - Register-only `v_permlane16_swap_b32` + `ds_bpermute_b32` coalesced `buffer_store_c(..., CachePolicy::SYSTEM)` (`sc0 sc1`)
//!   directly into bounded `ptr_c` (`2 * P * cap_slab_bytes`, zero `RemotePtr` exemption, zero LDS epilogue).
//! - Chunk-major + intra-chunk XCD column-major swizzle + rank-rotated self-last ordering + last-tile SDMA submit +
//!   optional single-kernel inline `drain`.

#![allow(clippy::too_many_arguments)]

use amdgpu_dsl::{
    AtomicOp, BinOp, CachePolicy, CmpPred, CmpTy, CompileProfile, DType, Ext, FnBuilder,
    Function, MemTy, MmaKind, MmaShape, MmaTy, Op, Opnd, ValueId, VarId,
};
use amdgpu_isa::{MmaAtom, DS_READ_B128X2};
use amdgpu_layout::{make_layout, tup, ComposedLayout, IssuePlan, Ix, Swizzle};
use amdgpu_stage::mori_cco::{
    acquire_lock, call_epoch, local_store_u32, post_credit, release_lock, signal_store_u32,
    spin_reach_u32, wait_credit, with_lane0, with_mask_lo, MoriCcoAbi, SdmaCtx, Window,
};
use amdgpu_tile::dma_plan::{dma_plan, dma_plan_rows_pad, smem_block, Dma};
use amdgpu_tile::{
    ev, make_tiled_copy_a, make_tiled_copy_b, make_tiled_mma, Ctx, Lane, LdsPlan, Shared, SlotIdx,
};

#[derive(Clone, Copy)]
pub struct GemmA2a8wCfg {
    pub fuse: bool,
    pub wt_staging: bool,
    pub xcd_swizzle: bool,
    pub inline_drain: bool,
}

pub fn by_name(name: &str) -> Option<Function> {
    match name {
        "gemm_a2a_fp8_256x256_8w_fused_1k" => Some(build(name, GemmA2a8wCfg { fuse: true, wt_staging: true, xcd_swizzle: true, inline_drain: true })),
        "gemm_a2a_fp8_256x256_8w_fused_wt" => Some(build(name, GemmA2a8wCfg { fuse: true, wt_staging: true, xcd_swizzle: true, inline_drain: false })),
        "gemm_a2a_fp8_256x256_8w_split" => Some(build(name, GemmA2a8wCfg { fuse: false, wt_staging: false, xcd_swizzle: true, inline_drain: false })),
        _ => None,
    }
}

fn udiv_small(b: &mut FnBuilder, n: ValueId, d: ValueId) -> ValueId {
    let nf = b.un(amdgpu_dsl::UnOp::CvtF32I32, n);
    let df = b.un(amdgpu_dsl::UnOp::CvtF32I32, d);
    let r = b.rcp_f32(df);
    let qf = b.mul_f32(nf, r);
    let qf = b.un(amdgpu_dsl::UnOp::FloorF32, qf);
    let q = b.un(amdgpu_dsl::UnOp::CvtI32F32, qf);
    let rem = b.bind_i32(ev(n) - ev(q) * ev(d));
    b.bind_i32(ev(q) + ev(rem).ge(ev(d)).select_i32(1, 0) - ev(rem).lt(0).select_i32(1, 0))
}

fn declare_abi_and_contract(b: &mut FnBuilder) {
    // Exact same kernarg ABI (`0..148`) as `gemm_a2a.rs`.
    b.arg("ptr_a", DType::Ptr, 0, 8);
    b.arg("ptr_b", DType::Ptr, 8, 8);
    b.arg("ptr_c", DType::Ptr, 16, 8);
    b.arg("m", DType::I32, 24, 4);
    b.arg("n_dim", DType::I32, 28, 4);
    b.arg("k", DType::I32, 32, 4);
    b.arg("kb", DType::I32, 36, 4);
    b.arg("ptr_sfa", DType::Ptr, 40, 8);
    b.arg("ptr_sfb", DType::Ptr, 48, 8);
    b.arg("dev_comm", DType::Ptr, 56, 8);
    b.arg("win", DType::Ptr, 64, 8);
    b.arg("rank", DType::I32, 72, 4);
    b.arg("world_size", DType::I32, 76, 4);
    b.arg("queues", DType::I32, 80, 4);
    b.arg("chunks", DType::I32, 84, 4);
    b.arg("m_tiles_per_chunk", DType::I32, 88, 4);
    b.arg("n_blocks_per_peer", DType::I32, 92, 4);
    b.arg("shard_n", DType::I32, 96, 4);
    b.arg("cap_slab_bytes", DType::I32, 100, 4);
    b.arg("chunk_bytes", DType::I32, 104, 4);
    b.arg("staging_off", DType::I32, 108, 4);
    b.arg("my_recv_slot", DType::I32, 112, 4);
    b.arg("recv_rel_off", DType::I32, 116, 4);
    b.arg("counter_off", DType::I32, 120, 4);
    b.arg("lock_off", DType::I32, 124, 4);
    b.arg("flag_off", DType::I32, 128, 4);
    b.arg("credit_off", DType::I32, 132, 4);
    b.arg("war_credit", DType::I32, 136, 4);
    b.arg("self_to_recv", DType::I32, 140, 4);
    b.arg("start_off", DType::I32, 144, 4);

    let (mt, kt) = (Ext::sym("MT"), Ext::sym("KT"));
    let (rk, rp, mpad, sn_t) = (Ext::sym("RK"), Ext::sym("RP"), Ext::sym("MPAD"), Ext::sym("SNT"));
    b.sym_range("MT", 1, 16384 / 256);
    b.sym_range("MPAD", 0, 16384 / 256);
    b.sym_range("RK", 0, 7);
    b.sym_range("RP", 0, 7);
    b.sym_range("SNT", 1, 24576 / 256 / 2);
    b.sym_range("KT", 4, 256); // 2-tile unrolled + 2 peeled tail -> kb >= 4 (K >= 512)
    let p = rk.clone() + Ext::c(1) + rp;
    let m = mt.clone() * Ext::c(256);
    let shard_n = sn_t.clone() * Ext::c(256);
    let n = p.clone() * shard_n.clone();
    let k = kt.clone() * Ext::c(128);
    let cap_slab = Ext::c(2) * (mt.clone() + mpad) * Ext::c(256) * shard_n.clone();
    b.ka_is(24, m.clone());
    b.ka_is(28, n.clone());
    b.ka_is(32, k.clone());
    b.ka_is(36, kt);
    b.ka_is(72, rk.clone());
    b.ka_is(76, p.clone());
    b.ka_range(76, 2, 8);
    b.ka_is(92, sn_t.clone());
    b.ka_is(96, shard_n);
    b.ka_is(100, cap_slab.clone());
    b.ka_is(116, (p.clone() + rk) * cap_slab.clone());
    b.grid_is(0, mt * p.clone() * sn_t);
    b.arg_tensor("ptr_a", m.clone() * k.clone());
    b.arg_tensor("ptr_b", n.clone() * k);
    b.arg_tensor("ptr_sfa", Ext::c(4) * m);
    b.arg_tensor("ptr_sfb", Ext::c(4) * n);
    b.arg_tensor("ptr_c", Ext::c(2) * p * cap_slab);
}

fn stage_half(b: &mut FnBuilder, sh: &Shared, dma: &Dma, rsrc: ValueId, wave_off: ValueId, g_org: ValueId, slot: &SlotIdx) {
    let o = sh.at(slot).off_v(b);
    let m0 = {
        let v = b.bind_i32(o + sh.base as i32 + ev(wave_off));
        b.read_first_lane(v)
    };
    sh.at(slot).write(b, |b| {
        for &(g, lds) in &dma.issues {
            let (grp_off, imm) = dma.act(lds);
            let m0_i = if grp_off == 0 {
                m0
            } else {
                let v = b.bind_i32(ev(m0) + grp_off);
                b.read_first_lane(v)
            };
            b.load_buffer_lds(rsrc, g, g_org, m0_i, imm, 4);
        }
    });
}

pub fn build(name: &str, cfg: GemmA2a8wCfg) -> Function {
    let abi = MoriCcoAbi::default();
    let mut b = FnBuilder::new(name, 512);
    b.compile_profile(CompileProfile::Gemm);
    b.sched_opts("noreorder");
    declare_abi_and_contract(&mut b);

    let ptr_a = b.let_(Op::KernargPtr { offset: 0 });
    let ptr_b = b.let_(Op::KernargPtr { offset: 8 });
    let ptr_c = b.let_(Op::KernargPtr { offset: 16 });
    let m_v = b.let_(Op::KernargI32 { offset: 24 });
    let n_v = b.let_(Op::KernargI32 { offset: 28 });
    let k_v = b.let_(Op::KernargI32 { offset: 32 });
    let kb_v = b.let_(Op::KernargI32 { offset: 36 });
    let ptr_sfa = b.let_(Op::KernargPtr { offset: 40 });
    let ptr_sfb = b.let_(Op::KernargPtr { offset: 48 });

    let tid = b.let_(Op::WorkitemId);
    let lane = Lane::from_tid(&mut b, tid);
    let t_lin = b.let_(Op::WorkgroupIdX);

    // ---- WAR credit post (Block 0, wave 0, lanes 0..P-1 != rank) ----
    if cfg.fuse {
        let is_b0 = b.cmp(CmpPred::Eq, CmpTy::I32, t_lin, 0i32);
        let is_w0 = b.bind_cond(lane.wave().eq(0));
        let war_credit = b.let_(Op::KernargI32 { offset: 136 });
        let wc_on = b.cmp(CmpPred::Ne, CmpTy::I32, war_credit, 0i32);
        let m0 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(is_b0), a: Opnd::I32(1), b: Opnd::I32(0) });
        let m1 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(is_w0), a: Opnd::I32(1), b: Opnd::I32(0) });
        let m2 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(wc_on), a: Opnd::I32(1), b: Opnd::I32(0) });
        let m01 = b.let_(Op::AndI32(Opnd::Val(m0), Opnd::Val(m1)));
        let m012 = b.let_(Op::AndI32(Opnd::Val(m01), Opnd::Val(m2)));
        let do_post = b.cmp(CmpPred::Ne, CmpTy::U32, m012, 0i32);
        b.begin_if(do_post);
        {
            let win_ptr = b.let_(Op::KernargPtr { offset: 64 });
            let rank = b.let_(Op::KernargI32 { offset: 72 });
            let ws = b.let_(Op::KernargI32 { offset: 76 });
            let flag_off = b.let_(Op::KernargI32 { offset: 128 });
            let credit_off = b.let_(Op::KernargI32 { offset: 132 });
            let lt = b.cmp(CmpPred::Lt, CmpTy::U32, tid, ws);
            let ne = b.cmp(CmpPred::Ne, CmpTy::I32, tid, rank);
            let a0 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(lt), a: Opnd::I32(1), b: Opnd::I32(0) });
            let a1 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(ne), a: Opnd::I32(1), b: Opnd::I32(0) });
            let ab = b.let_(Op::AndI32(Opnd::Val(a0), Opnd::Val(a1)));
            let act = b.cmp(CmpPred::Ne, CmpTy::U32, ab, 0i32);
            let pmask = b.ballot(act).0;
            let w = Window::load(&mut b, win_ptr, &abi);
            let (ep, _) = call_epoch(&mut b, &w, rank, flag_off);
            with_mask_lo(&mut b, pmask, |b| {
                post_credit(b, &w, rank, tid, credit_off, ep);
            });
        }
        b.end_if();
    }

    // ---- Chunk-major + intra-chunk XCD column-major swizzle + rank-rotated self-last ordering ----
    let nt = b.bind_i32(ev(n_v).lshr(8));
    let mtpc = b.let_(Op::KernargI32 { offset: 88 });
    let tpc = b.bind_i32(ev(mtpc) * ev(nt));
    let chunk = udiv_small(&mut b, t_lin, tpc);
    let rem = b.bind_i32(ev(t_lin) - ev(chunk) * ev(tpc));
    let (local_m, bx_unrot) = if cfg.xcd_swizzle {
        let xcd = b.bind_i32(ev(rem) & 7);
        let slot = b.bind_i32(ev(rem).lshr(3));
        let q8 = b.bind_i32(ev(tpc).lshr(3));
        let r8 = b.bind_i32(ev(tpc) & 7);
        let min_xr = b.bind_i32(ev(xcd).min(ev(r8)));
        let swiz = b.bind_i32(ev(xcd) * ev(q8) + ev(min_xr) + ev(slot));
        let n_idx = udiv_small(&mut b, swiz, mtpc);
        let m_idx = b.bind_i32(ev(swiz) - ev(n_idx) * ev(mtpc));
        (m_idx, n_idx)
    } else {
        let m_idx = udiv_small(&mut b, rem, nt);
        let n_idx = b.bind_i32(ev(rem) - ev(m_idx) * ev(nt));
        (m_idx, n_idx)
    };
    let rank0 = b.let_(Op::KernargI32 { offset: 72 });
    let nbpp0 = b.let_(Op::KernargI32 { offset: 92 });
    let shift_n = b.bind_i32((ev(rank0) + 1) * ev(nbpp0));
    let bx_sum = b.bind_i32(ev(bx_unrot) + ev(shift_n));
    let bx_raw = b.bind_i32(ev(bx_sum) - ev(bx_sum).ge(ev(nt)).select_i32(ev(nt), 0));
    let mt = b.bind_i32(ev(m_v).lshr(8));
    let by_raw = b.bind_i32(ev(chunk) * ev(mtpc) + ev(local_m));
    let by = { let v = b.bind_i32(ev(by_raw).max(0).min(ev(mt) - 1)); b.read_first_lane(v) };
    let bx = { let v = b.bind_i32(ev(bx_raw).max(0).min(ev(nt) - 1)); b.read_first_lane(v) };

    // 8-wave grid: `wm = wave_id >> 2` (0..1), `wn = wave_id & 3` (0..3) -> 4 quadrants of 64x32 per wave.
    let wm = b.bind_i32(lane.wave().lshr(2));
    let wn = b.bind_i32(lane.wave() & 3);

    let mut ctx = Ctx::new();
    let s_lane = ctx.sym("lane", 0, 63, lane.lane());
    let s_tid = ctx.sym("tid", 0, 511, ev(tid));
    let s_k = ctx.sym("K", 128, 1 << 20, ev(k_v));
    let s_wm = ctx.sym("wm", 0, 1, ev(wm));
    let s_wn = ctx.sym("wn", 0, 3, ev(wn));

    let mma = make_tiled_mma(MmaAtom::mfma_scale_16x16x128_f8(), true);
    let copy_a = make_tiled_copy_a(DS_READ_B128X2, &mma);
    let copy_b = make_tiled_copy_b(DS_READ_B128X2, &mma);

    // ---- 4 half-tile 2-slot LDS rings (`133,120 B <= 160 KB`; register-only epilogue!) ----
    let mut lds = LdsPlan::new();
    let a_half_bytes = 128 / 8 * 1056; // 16,896 B
    let b_half_bytes = 128 * 128;      // 16,384 B
    let a0_s = lds.ring("A0", a_half_bytes, 2, amdgpu_tile::Layout::Linear);
    let a1_s = lds.ring("A1", a_half_bytes, 2, amdgpu_tile::Layout::Linear);
    let b0_s = lds.ring("B0", b_half_bytes, 2, amdgpu_tile::Layout::Linear);
    let b1_s = lds.ring("B1", b_half_bytes, 2, amdgpu_tile::Layout::Linear);
    lds.commit(&mut b);

    // ---- Half-tile DMA plans (2 DMAs per wave per half-tile!) ----
    let a_half_glob = make_layout(tup![128, 128], tup![s_k.clone(), 1]);
    let b_half_glob = make_layout(tup![tup![16, 8], tup![16, 8]], tup![tup![16, s_k.mul_c(16)], tup![1, 256]]);
    let a_dma = dma_plan_rows_pad(&mut b, &ctx, &s_tid, 128, &a_half_glob, 8192, 8);
    let b_dma = dma_plan(&mut b, &ctx, &s_tid, 128, &b_half_glob, 8192, 8);
    let a_wave = b.bind_i32(lane.wave() * (a_half_bytes / 8) as i32);
    let b_wave = b.bind_i32(lane.wave() * (b_half_bytes / 8) as i32);

    // ---- LDS read partitions ----
    let view = ComposedLayout::new(Swizzle::none(), smem_block());
    let a_view = ComposedLayout::new(Swizzle::none(), make_layout(tup![tup![8, 2], 128], tup![tup![128, 1056], 1]));
    let a_place: Vec<i64> = (0..4).map(|i| 2112 * i).collect();
    let b_place: Vec<i64> = (0..2).map(|j| 2048 * j).collect();
    let mut a0_rd = copy_a.partition_lds(&mut b, &ctx, &s_lane, &a0_s, &a_view, &a_place);
    let mut a1_rd = copy_a.partition_lds(&mut b, &ctx, &s_lane, &a1_s, &a_view, &a_place);
    let mut b0_rd = copy_b.partition_lds(&mut b, &ctx, &s_lane, &b0_s, &view, &b_place);
    let mut b1_rd = copy_b.partition_lds(&mut b, &ctx, &s_lane, &b1_s, &view, &b_place);
    let a_wo = ctx.lower(&s_wm.mul_c(4 * 2112));
    let b_wo = ctx.lower(&s_wn.mul_c(2 * 2048));
    a0_rd.bases = a0_rd.bases.iter().map(|x| b.let_i32(x + &a_wo)).collect();
    a1_rd.bases = a1_rd.bases.iter().map(|x| b.let_i32(x + &a_wo)).collect();
    b0_rd.bases = b0_rd.bases.iter().map(|x| b.let_i32(x + &b_wo)).collect();
    b1_rd.bases = b1_rd.bases.iter().map(|x| b.let_i32(x + &b_wo)).collect();

    // ---- Bounds-proven global descriptors (matching contract under any `--specialize` subset) ----
    let ws_0 = b.let_(Op::KernargI32 { offset: 76 });
    let shard_n_0 = b.let_(Op::KernargI32 { offset: 96 });
    let n_extent = { let v = b.bind_i32(ev(ws_0) * ev(shard_n_0)); b.read_first_lane(v) };
    let rsrc_a = { let n = b.bind_i32(ev(m_v) * ev(k_v)); let n = b.read_first_lane(n); b.buffer_desc_dyn(ptr_a, n) };
    let rsrc_b = { let n = b.bind_i32(ev(n_extent) * ev(k_v)); let n = b.read_first_lane(n); b.buffer_desc_dyn(ptr_b, n) };
    let rsrc_sfa = { let n = b.bind_i32(ev(m_v) << 2); let n = b.read_first_lane(n); b.buffer_desc_dyn(ptr_sfa, n) };
    let rsrc_sfb = { let n = b.bind_i32(ev(n_extent) << 2); let n = b.read_first_lane(n); b.buffer_desc_dyn(ptr_sfb, n) };

    let a0_org = { let v = b.bind_i32((ev(by) << 8) * ev(k_v)); b.read_first_lane(v) };
    let a1_org = { let v = b.bind_i32(((ev(by) << 8) + 128) * ev(k_v)); b.read_first_lane(v) };
    let b0_org = { let v = b.bind_i32((ev(bx) << 8) * ev(k_v)); b.read_first_lane(v) };
    let b1_org = { let v = b.bind_i32(((ev(bx) << 8) + 128) * ev(k_v)); b.read_first_lane(v) };

    let zero4 = b.frag_zero(DType::Frag4);
    let kind = MmaKind { shape: MmaShape::M16N16K128, a: MmaTy::Fp8, b: MmaTy::Fp8, scaled: false };
    let acc_inits = vec![(DType::Frag4, Opnd::Val(zero4)); 32];
    let acc = b.declare_vars(&acc_inits);
    for &v in &acc {
        b.pin_agpr(v);
    }

    let emit_16mfma = |b: &mut FnBuilder, acc0: &[VarId], acc1: &[VarId], af: &[ValueId], bf0: &[ValueId], bf1: &[ValueId]| {
        b.set_prio(1);
        for i in 0..4 {
            for j in 0..2 {
                b.var_mfma(acc0[i * 2 + j], kind, bf0[j], af[i], false);
            }
        }
        for i in 0..4 {
            for j in 0..2 {
                b.var_mfma(acc1[i * 2 + j], kind, bf1[j], af[i], false);
            }
        }
        b.set_prio(0);
    };

    // ---- True 4-phase half-wave ping-pong (ZERO branches inside K-loop, only `a_off += 128; b_off += 2048;`) ----
    let emit_pingpong_body = |b: &mut FnBuilder, is_late_half: bool| {
        let s0 = SlotIdx::new(0, 0);
        let s1 = SlotIdx::new(1, 1);

        // Prologue: stage tile 0 (B0, A0, B1, A1) into slot 0, then tile 1 (B0, A0, B1) into slot 1.
        stage_half(b, &b0_s, &b_dma, rsrc_b, b_wave, b0_org, &s0);
        stage_half(b, &a0_s, &a_dma, rsrc_a, a_wave, a0_org, &s0);
        stage_half(b, &b1_s, &b_dma, rsrc_b, b_wave, b1_org, &s0);
        stage_half(b, &a1_s, &a_dma, rsrc_a, a_wave, a1_org, &s0);

        let g_b0_1 = b.add_i32(b0_org, 2048i32);
        let g_a0_1 = b.add_i32(a0_org, 128i32);
        let g_b1_1 = b.add_i32(b1_org, 2048i32);
        stage_half(b, &b0_s, &b_dma, rsrc_b, b_wave, g_b0_1, &s1);
        stage_half(b, &a0_s, &a_dma, rsrc_a, a_wave, g_a0_1, &s1);
        stage_half(b, &b1_s, &b_dma, rsrc_b, b_wave, g_b1_1, &s1);
        b.wait_vm(6);
        b.barrier();

        if is_late_half {
            b.barrier();
        }

        // Main loop: 2-tile unrolled, `k = 0, 2, ..., kb - 4`, purely linear `a_off += 128; b_off += 2048;`!
        let k_limit = b.bind_i32(ev(kb_v) - 2);
        let vs = b.begin_loop(&[
            (DType::I32, Opnd::I32(0)),
            (DType::I32, Opnd::I32(128)),
            (DType::I32, Opnd::I32(2048)),
        ]);
        let (vk, v_aoff, v_boff) = (vs[0], vs[1], vs[2]);
        let done_main = b.cmp(CmpPred::Ge, CmpTy::I32, Opnd::Var(vk), k_limit);
        b.break_if(done_main);

        for half_idx in 0..2i32 {
            let k_cur = b.add_i32(Opnd::Var(vk), half_idx);
            let k_p1 = b.add_i32(Opnd::Var(vk), half_idx + 1);
            let k_p2 = b.add_i32(Opnd::Var(vk), half_idx + 2);
            let cur_rd = SlotIdx::new(half_idx, k_cur);
            let nxt_wr = SlotIdx::new(1 - half_idx, k_p1);
            let cur_wr = SlotIdx::new(half_idx, k_p2);

            // Phase A (Memory): read B0, A0, B1 from `cur`; stage A1(k+1) into `next`
            let b0_p = b0_rd.at(b, &b0_s.at(&cur_rd));
            let a0_p = a0_rd.at(b, &a0_s.at(&cur_rd));
            let b1_p = b1_rd.at(b, &b1_s.at(&cur_rd));
            let b0_f: Vec<ValueId> = (0..2).map(|j| { let v = b0_p.read(b, j); b.agpr(v) }).collect();
            let a0_f: Vec<ValueId> = (0..4).map(|i| { let v = a0_p.read(b, i); b.agpr(v) }).collect();
            let b1_f: Vec<ValueId> = (0..2).map(|j| { let v = b1_p.read(b, j); b.agpr(v) }).collect();
            let g_a1_p1 = b.add_i32(a1_org, Opnd::Var(v_aoff));
            stage_half(b, &a1_s, &a_dma, rsrc_a, a_wave, g_a1_p1, &nxt_wr);
            b.wait_lds(0);
            b.barrier();

            // Phase B (Compute): 16 MFMAs (c00 + c01)
            emit_16mfma(b, &acc[0..8], &acc[8..16], &a0_f, &b0_f, &b1_f);
            b.barrier();

            // Phase C (Memory): read A1(cur); advance `a_off += 128`, `b_off += 2048`; stage B0+A0+B1(k+2) into `cur`
            let a1_p = a1_rd.at(b, &a1_s.at(&cur_rd));
            let a1_f: Vec<ValueId> = (0..4).map(|i| { let v = a1_p.read(b, i); b.agpr(v) }).collect();
            let aoff_n = b.add_i32(Opnd::Var(v_aoff), 128i32);
            let boff_n = b.add_i32(Opnd::Var(v_boff), 2048i32);
            b.set_var(v_aoff, aoff_n);
            b.set_var(v_boff, boff_n);
            let g_b0_p2 = b.add_i32(b0_org, Opnd::Var(v_boff));
            let g_a0_p2 = b.add_i32(a0_org, Opnd::Var(v_aoff));
            let g_b1_p2 = b.add_i32(b1_org, Opnd::Var(v_boff));
            stage_half(b, &b0_s, &b_dma, rsrc_b, b_wave, g_b0_p2, &cur_wr);
            stage_half(b, &a0_s, &a_dma, rsrc_a, a_wave, g_a0_p2, &cur_wr);
            stage_half(b, &b1_s, &b_dma, rsrc_b, b_wave, g_b1_p2, &cur_wr);
            b.wait_vm(6);
            b.wait_lds(0);
            b.barrier();

            // Phase D (Compute): 16 MFMAs (c10 + c11)
            emit_16mfma(b, &acc[16..24], &acc[24..32], &a1_f, &b0_f, &b1_f);
            b.barrier();
        }

        let knxt = b.add_i32(Opnd::Var(vk), 2i32);
        b.set_var(vk, knxt);
        b.end_loop();

        // Peeled tail: tile `kb - 2` (slot 0, version `vk`) and tile `kb - 1` (slot 1, version `vk + 1`)
        let k_m1 = b.add_i32(Opnd::Var(vk), 1i32);
        let s_m2 = SlotIdx::new(0, Opnd::Var(vk));
        let s_m1 = SlotIdx::new(1, k_m1);
        {
            let b0_p = b0_rd.at(b, &b0_s.at(&s_m2));
            let a0_p = a0_rd.at(b, &a0_s.at(&s_m2));
            let b1_p = b1_rd.at(b, &b1_s.at(&s_m2));
            let b0_f: Vec<ValueId> = (0..2).map(|j| { let v = b0_p.read(b, j); b.agpr(v) }).collect();
            let a0_f: Vec<ValueId> = (0..4).map(|i| { let v = a0_p.read(b, i); b.agpr(v) }).collect();
            let b1_f: Vec<ValueId> = (0..2).map(|j| { let v = b1_p.read(b, j); b.agpr(v) }).collect();
            let g_a1_l = b.add_i32(a1_org, Opnd::Var(v_aoff));
            stage_half(b, &a1_s, &a_dma, rsrc_a, a_wave, g_a1_l, &s_m1);
            b.wait_lds(0);
            b.barrier();

            emit_16mfma(b, &acc[0..8], &acc[8..16], &a0_f, &b0_f, &b1_f);
            b.barrier();

            let a1_p = a1_rd.at(b, &a1_s.at(&s_m2));
            let a1_f: Vec<ValueId> = (0..4).map(|i| { let v = a1_p.read(b, i); b.agpr(v) }).collect();
            b.wait_vm(0);
            b.wait_lds(0);
            b.barrier();

            emit_16mfma(b, &acc[16..24], &acc[24..32], &a1_f, &b0_f, &b1_f);
            b.barrier();
        }
        {
            let b0_p = b0_rd.at(b, &b0_s.at(&s_m1));
            let a0_p = a0_rd.at(b, &a0_s.at(&s_m1));
            let b1_p = b1_rd.at(b, &b1_s.at(&s_m1));
            let b0_f: Vec<ValueId> = (0..2).map(|j| { let v = b0_p.read(b, j); b.agpr(v) }).collect();
            let a0_f: Vec<ValueId> = (0..4).map(|i| { let v = a0_p.read(b, i); b.agpr(v) }).collect();
            let b1_f: Vec<ValueId> = (0..2).map(|j| { let v = b1_p.read(b, j); b.agpr(v) }).collect();
            b.wait_lds(0);
            b.barrier();

            emit_16mfma(b, &acc[0..8], &acc[8..16], &a0_f, &b0_f, &b1_f);
            b.barrier();

            let a1_p = a1_rd.at(b, &a1_s.at(&s_m1));
            let a1_f: Vec<ValueId> = (0..4).map(|i| { let v = a1_p.read(b, i); b.agpr(v) }).collect();
            b.wait_lds(0);
            b.barrier();

            emit_16mfma(b, &acc[16..24], &acc[24..32], &a1_f, &b0_f, &b1_f);
        }

        if !is_late_half {
            b.barrier();
        }
    };

    let is_late = b.bind_cond(ev(wm).eq(1));
    b.begin_if(is_late);
    emit_pingpong_body(&mut b, true);
    b.else_();
    emit_pingpong_body(&mut b, false);
    b.end_if();

    // ---- Destination slab mapping (`ptr_c` bounded `2 * P * cap_slab_bytes`, zero `RemotePtr`!) ----
    let rank = b.let_(Op::KernargI32 { offset: 72 });
    let nbpp = b.let_(Op::KernargI32 { offset: 92 });
    let shard_n = b.let_(Op::KernargI32 { offset: 96 });
    let cap_slab_bytes = b.let_(Op::KernargI32 { offset: 100 });
    let self_to_recv = b.let_(Op::KernargI32 { offset: 140 });
    let dest = {
        let d = udiv_small(&mut b, bx, nbpp);
        let dc = b.bind_i32(ev(d).max(0).min(ev(ws_0) - 1));
        let u = b.read_first_lane(dc);
        b.bitcast_i32(u)
    };
    let local_bx = {
        let l = b.bind_i32(ev(bx) - ev(dest) * ev(nbpp));
        let u = b.read_first_lane(l);
        b.bitcast_i32(u)
    };
    let is_self_rec = {
        let eq = b.cmp(CmpPred::Eq, CmpTy::I32, dest, rank);
        let s2r = b.cmp(CmpPred::Ne, CmpTy::I32, self_to_recv, 0i32);
        let a0 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(eq), a: Opnd::I32(1), b: Opnd::I32(0) });
        let a1 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(s2r), a: Opnd::I32(1), b: Opnd::I32(0) });
        let ab = b.let_(Op::AndI32(Opnd::Val(a0), Opnd::Val(a1)));
        b.cmp(CmpPred::Ne, CmpTy::U32, ab, 0i32)
    };
    let self_slot = b.add_i32(ws_0, rank);
    let slot_idx = b.let_(Op::Select {
        ty: DType::I32,
        cond: Opnd::Val(is_self_rec),
        a: Opnd::Val(self_slot),
        b: Opnd::Val(dest),
    });
    let slab_off = { let v = b.bind_i32(ev(slot_idx) * ev(cap_slab_bytes)); b.read_first_lane(v) };

    // ---- Register-only `permlane16_swap + ds_bpermute` epilogue with `sc0 sc1` into bounded `ptr_c` ----
    let d = &ctx.dyns;
    let c_idx = IssuePlan::new(mma.c_tv(), 4).offsets(&make_layout(tup![16, 16], tup![1024, 1]), &s_lane, &Ix::C(0), d);
    let co = b.bind_i32(ctx.lower(&c_idx[0]));
    let row0 = b.bind_i32((ev(by) << 8) + ev(wm) * 64 + ev(co).lshr(10));
    let col0 = b.bind_i32((ev(bx) << 8) + ev(wn) * 32 + (ev(co) & 1023)); // global column for b_scale!
    let va0 = b.bind_i32(ev(row0) << 2);
    let va1 = b.bind_i32((ev(row0) + 128) << 2);
    let vb0 = b.bind_i32(ev(col0) << 2);
    let vb1 = b.bind_i32((ev(col0) + 128) << 2);

    let sa0: Vec<ValueId> = (0..4).map(|i| b.buffer_load_f32(rsrc_sfa, va0, 0i32, (64 * i) as u32)).collect();
    let sa1: Vec<ValueId> = (0..4).map(|i| b.buffer_load_f32(rsrc_sfa, va1, 0i32, (64 * i) as u32)).collect();
    let sb0: Vec<ValueId> = (0..2).map(|j| b.buffer_load_b128(rsrc_sfb, vb0, 0i32, (64 * j) as u32)).collect();
    let sb1: Vec<ValueId> = (0..2).map(|j| b.buffer_load_b128(rsrc_sfb, vb1, 0i32, (64 * j) as u32)).collect();
    b.wait_vm(0);

    let q_lane = b.bind_i32(lane.lane() & 3);
    let src_grp = b.bind_i32(((ev(q_lane) & 1) << 1) | ev(q_lane).lshr(1));
    let bperm_addr = b.bind_i32(((ev(src_grp) << 4) | lane.lane().lshr(2)) << 2);
    let out_row_base = b.bind_i32((ev(by) << 8) + ev(wm) * 64 + lane.lane().lshr(2));
    let out_col_base = b.bind_i32((ev(local_bx) << 8) + ev(wn) * 32 + (ev(q_lane) << 3));
    let voff_c = b.bind_i32((ev(out_row_base) * ev(shard_n) + ev(out_col_base)) << 1);
    let rsrc_c = {
        let nr = b.bind_i32((ev(ws_0) * ev(cap_slab_bytes)) << 1);
        let nr = b.read_first_lane(nr);
        b.buffer_desc_dyn(ptr_c, nr)
    };
    let store_cache = if cfg.wt_staging { CachePolicy::SYSTEM } else { CachePolicy::NONE };

    let quads: [(&[VarId], &[ValueId], &[ValueId], i32, i32); 4] = [
        (&acc[0..8], &sa0, &sb0, 0, 0),
        (&acc[8..16], &sa0, &sb1, 0, 128),
        (&acc[16..24], &sa1, &sb0, 128, 0),
        (&acc[24..32], &sa1, &sb1, 128, 128),
    ];

    for (q_acc, q_sa, q_sb, r_off, c_off) in quads {
        let mut perm_rows = Vec::with_capacity(4);
        for i in 0..4usize {
            let mut dws = [(0u32, 0u32); 2];
            for j in 0..2usize {
                let n = i * 2 + j;
                let mut v: Vec<ValueId> = (0..4u8)
                    .map(|r| { let l = b.frag4_lane(Opnd::Var(q_acc[n]), r); b.bitcast_f32(l) })
                    .collect();
                for (r, x) in v.iter_mut().enumerate() {
                    let cl = b.frag4_lane(Opnd::Val(q_sb[j]), r as u8);
                    let c = b.bitcast_f32(cl);
                    let s = b.mul_f32(q_sa[i], c);
                    *x = b.mul_f32(*x, s);
                }
                let w0 = b.cvt_pk_bf16_f32(v[0], v[1]);
                let w1 = b.cvt_pk_bf16_f32(v[2], v[3]);
                dws[j] = (w0, w1);
            }
            let p0 = b.permlane16_swap(dws[0].0, dws[1].0);
            let p1 = b.permlane16_swap(dws[0].1, dws[1].1);
            let a0 = b.frag2_lane(Opnd::Val(p0), 0);
            let b0 = b.frag2_lane(Opnd::Val(p0), 1);
            let c0 = b.frag2_lane(Opnd::Val(p1), 0);
            let d0 = b.frag2_lane(Opnd::Val(p1), 1);
            let ba = b.bpermute(bperm_addr, a0);
            let bc = b.bpermute(bperm_addr, c0);
            let bb = b.bpermute(bperm_addr, b0);
            let bd = b.bpermute(bperm_addr, d0);
            perm_rows.push((i, ba, bc, bb, bd));
        }
        b.wait_lds(0);
        for (i, ba, bc, bb, bd) in perm_rows {
            let f4 = b.frag4(ba, bc, bb, bd);
            let so_row = {
                let v = b.bind_i32(ev(slab_off) + (((r_off + 16 * (i as i32)) * ev(shard_n) + c_off) << 1));
                b.read_first_lane(v)
            };
            if store_cache.is_coherent() {
                b.buffer_store_c(rsrc_c, Some(Opnd::Val(voff_c)), so_row, 0, f4, MemTy::B128, false, store_cache);
            } else {
                b.buffer_store_b128(rsrc_c, voff_c, so_row, 0, f4);
            }
        }
    }

    // ---- Chunk election + SDMA put + optional single-kernel inline `drain` ----
    b.wait_vm(0);
    b.barrier();

    if cfg.fuse {
        let is_w0 = b.bind_cond(lane.wave().eq(0));
        b.begin_if(is_w0);
        with_lane0(&mut b, |b| {
            if !cfg.wt_staging {
                b.fence_system_release();
            }

            let win_ptr = b.let_(Op::KernargPtr { offset: 64 });
            let chunks = b.let_(Op::KernargI32 { offset: 84 });
            let counter_off = b.let_(Op::KernargI32 { offset: 120 });
            let w = Window::load(b, win_ptr, &abi);

            let ch = udiv_small(b, by, mtpc);
            let slot = b.bind_i32((ev(dest) * ev(chunks) + ev(ch)) << 2);
            let ctr_base = w.lsa_ptr(b, rank, counter_off);
            let ctr_ptr = b.ptr_add(ctr_base, slot);
            let ctr_ptr = b.remote_ptr(ctr_ptr, "mori gemm_a2a 8w chunk counter");

            let old = b.atomic_global(AtomicOp::AddU32, ctr_ptr, 0, 1i32, true).unwrap();
            let old = b.read_first_lane(old);
            let seq = b.add_i32(old, 1i32);
            let c_tiles = b.mul_i32(mtpc, nbpp);
            let is_last = b.cmp(CmpPred::Eq, CmpTy::I32, seq, c_tiles);
            b.begin_if(is_last);
            {
                let neg_ct = b.bin(BinOp::SubU32, 0i32, c_tiles);
                b.atomic_global(AtomicOp::AddU32, ctr_ptr, 0, neg_ct, false);

                let not_self = b.cmp(CmpPred::Ne, CmpTy::I32, dest, rank);
                b.begin_if(not_self);
                {
                    let dev_comm = b.let_(Op::KernargPtr { offset: 56 });
                    let queues = b.let_(Op::KernargI32 { offset: 80 });
                    let chunk_bytes = b.let_(Op::KernargI32 { offset: 104 });
                    let staging_off = b.let_(Op::KernargI32 { offset: 108 });
                    let my_recv_slot = b.let_(Op::KernargI32 { offset: 112 });
                    let lock_off = b.let_(Op::KernargI32 { offset: 124 });
                    let flag_off = b.let_(Op::KernargI32 { offset: 128 });
                    let credit_off = b.let_(Op::KernargI32 { offset: 132 });
                    let war_credit = b.let_(Op::KernargI32 { offset: 136 });

                    let use_wc = b.cmp(CmpPred::Ne, CmpTy::I32, war_credit, 0i32);
                    b.begin_if(use_wc);
                    let (ep, _) = call_epoch(b, &w, rank, flag_off);
                    wait_credit(b, &w, rank, dest, credit_off, ep);
                    b.end_if();

                    let multi_ch = b.cmp(CmpPred::Gt, CmpTy::I32, chunks, 1i32);
                    let d4 = b.shl_i32(dest, 2);
                    let lock_base = w.lsa_ptr(b, rank, lock_off);
                    let lock_ptr = b.ptr_add(lock_base, d4);
                    let lock_ptr = b.remote_ptr(lock_ptr, "mori gemm_a2a 8w peer lock");
                    b.begin_if(multi_ch);
                    acquire_lock(b, lock_ptr);
                    b.end_if();

                    let sdma = SdmaCtx::load(b, dev_comm, &abi);
                    let is1 = b.cmp(CmpPred::Eq, CmpTy::I32, queues, 1i32);
                    let qm1 = b.bin(BinOp::SubU32, queues, 1i32);
                    let masked = b.let_(Op::AndI32(Opnd::Val(dest), Opnd::Val(qm1)));
                    let qid = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(is1), a: Opnd::I32(0), b: Opnd::Val(masked) });

                    let c_off = b.mul_i32(ch, chunk_bytes);
                    let dst_off = b.add_i32(my_recv_slot, c_off);
                    let dst_ptr = w.lsa_ptr(b, dest, dst_off);
                    let src_slab = w.lsa_ptr_indexed(b, rank, staging_off, dest, cap_slab_bytes);
                    let src_ptr = b.ptr_add(src_slab, c_off);
                    let src_ptr = b.remote_ptr(src_ptr, "mori gemm_a2a 8w chunk src");
                    sdma.put(b, dest, qid, dst_ptr, src_ptr, chunk_bytes, false, None);

                    b.begin_if(multi_ch);
                    release_lock(b, lock_ptr);
                    b.end_if();
                }
                b.end_if();

                if cfg.inline_drain {
                    b.wait_vm(0);
                    let flag_off = b.let_(Op::KernargI32 { offset: 128 });
                    let ws = b.let_(Op::KernargI32 { offset: 76 });
                    let done_off = b.add_i32(flag_off, 64i32);
                    let done_ptr = w.lsa_ptr(b, rank, done_off);
                    let done_old = b.atomic_global(AtomicOp::AddU32, done_ptr, 0, 1i32, true).unwrap();
                    let done_old = b.read_first_lane(done_old);
                    let done_seq = b.add_i32(done_old, 1i32);
                    let total_chunks = b.mul_i32(chunks, ws);
                    let all_chunks = b.cmp(CmpPred::Eq, CmpTy::I32, done_seq, total_chunks);
                    b.begin_if(all_chunks);
                    {
                        let neg_tc = b.bin(BinOp::SubU32, 0i32, total_chunks);
                        b.atomic_global(AtomicOp::AddU32, done_ptr, 0, neg_tc, false);
                        b.exec_all();
                        let dev_comm = b.let_(Op::KernargPtr { offset: 56 });
                        let queues = b.let_(Op::KernargI32 { offset: 80 });
                        let start_off = b.let_(Op::KernargI32 { offset: 144 });
                        let w_d = Window::load(b, win_ptr, &abi);
                        let sdma_d = SdmaCtx::load(b, dev_comm, &abi);
                        let (flag_v, flag_ptr) = call_epoch(b, &w_d, rank, flag_off);
                        let lt = b.cmp(CmpPred::Lt, CmpTy::U32, tid, ws);
                        let ne = b.cmp(CmpPred::Ne, CmpTy::I32, tid, rank);
                        let a0 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(lt), a: Opnd::I32(1), b: Opnd::I32(0) });
                        let a1 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(ne), a: Opnd::I32(1), b: Opnd::I32(0) });
                        let ab = b.let_(Op::AndI32(Opnd::Val(a0), Opnd::Val(a1)));
                        let act = b.cmp(CmpPred::Ne, CmpTy::U32, ab, 0i32);
                        let pmask = b.ballot(act).0;
                        let amask = b.ballot(lt).0;

                        with_mask_lo(b, pmask, |b| {
                            let is1 = b.cmp(CmpPred::Eq, CmpTy::I32, queues, 1i32);
                            let qm1 = b.bin(BinOp::SubU32, queues, 1i32);
                            let masked = b.let_(Op::AndI32(Opnd::Val(tid), Opnd::Val(qm1)));
                            let qid = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(is1), a: Opnd::I32(0), b: Opnd::Val(masked) });
                            sdma_d.quiet_queue(b, tid, qid);
                        });
                        b.wait_vm(0);
                        with_mask_lo(b, amask, |b| {
                            let r4 = b.shl_i32(rank, 2);
                            let pb = w_d.lsa_ptr(b, tid, start_off);
                            let ps = b.ptr_add(pb, r4);
                            let ps = b.remote_ptr(ps, "mori inline drain 8w arrival store");
                            signal_store_u32(b, ps, flag_v);
                            let t4 = b.shl_i32(tid, 2);
                            let sb = w_d.lsa_ptr(b, rank, start_off);
                            let ss = b.ptr_add(sb, t4);
                            let ss = b.remote_ptr(ss, "mori inline drain 8w arrival wait");
                            spin_reach_u32(b, ss, flag_v);
                        });
                        with_lane0(b, |b| {
                            local_store_u32(b, flag_ptr, flag_v);
                        });
                        b.exec_set(1);
                    }
                    b.end_if();
                }
            }
            b.end_if();
        });
        b.end_if();
        b.barrier();
    }

    b.finish()
}
