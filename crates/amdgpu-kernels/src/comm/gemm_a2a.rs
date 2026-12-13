//! Fused FP8 PTPC GEMM + Ulysses All-to-All over Mori CCO SDMA (`gfx950` / MI355X).
//!
//! Architecture:
//! - Reuses the 4-wave pin-AGPR, MUBUF LDS-DMA, `Cadence::RegStaged` + `slotfill` GEMM mainloop
//!   (`amdgpu_stage::gemm::body::Body`) in both `256x256` and `128x256` CTA tiles.
//! - Zero peak-VGPR/AGPR overhead across the K-loop: `dev_comm` and `win` stay in kernargs and
//!   are loaded only in Block-0's WAR-credit prologue and in post-epilogue `tid == 0` (after all
//!   accumulators are dead).
//! - Chunk-major tile dispatch (with intra-chunk XCD locality) completes chunks in order so SDMA
//!   transfers overlap with subsequent GEMM chunks while maintaining high L2 hit rates.
//! - Supports `fused` (in-epilogue chunk-election SDMA push), `fused_wt` (write-through `sc0 sc1`
//!   staging stores, skipping per-tile full-L2 writeback for A/B comparison), and `split`
//!   (staging-only GEMM baseline).

use amdgpu_dsl::{
    AtomicOp, BinOp, CachePolicy, CmpPred, CmpTy, CompileProfile, DType, Ext, FnBuilder, Function,
    MemTy, Op, Opnd, ValueId, VarId,
};
use amdgpu_isa::{MmaAtom, DS_READ_B128X2};
use amdgpu_layout::{
    layout_to_offsets, make_layout, tup, ComposedLayout, ImmRange, IssuePlan, Ix, Swizzle,
};
use amdgpu_stage::gemm::body::{Body, BodyParams};
use amdgpu_stage::gemm::{Elem, Scales};
use amdgpu_stage::mori_cco::{
    acquire_lock, call_epoch, local_store_u32, post_credit, release_lock, signal_store_u32,
    spin_reach_u32, wait_credit, with_lane0, with_mask_lo, MoriCcoAbi, SdmaCtx, Window,
};
use amdgpu_stage::{Cadence, Pipeline};
use amdgpu_tile::dma_plan::{dma_plan, dma_plan_rows_pad, smem_block};
use amdgpu_tile::mma::TiledMma;
use amdgpu_tile::{ev, make_tiled_copy_a, make_tiled_copy_b, make_tiled_mma, Ctx, Lane, LdsPlan, Role, Shared};

const EPI_PITCH: i64 = 272;

#[derive(Clone, Copy, Debug)]
pub struct GemmA2aCfg {
    pub cta_m: i64,
    pub cta_n: i64,
    pub waves: i64,
    pub acc_agpr: usize,
    pub pre_sync_mmas: usize,
    pub mid_sync_mmas: usize,
    pub epi_phases: usize,
    pub fuse: bool,
    /// If true, staging stores use system-scope write-through (`sc0 sc1`) instead of plain stores + `buffer_wbl2 sc0 sc1`.
    pub wt_staging: bool,
    /// If true, apply intra-chunk XCD-aware tile swizzle for L2 panel reuse.
    pub xcd_swizzle: bool,
    /// If true, fuse the SDMA `drain` + cross-rank arrival barrier into the last-completing chunk CTA (single kernel launch!).
    pub inline_drain: bool,
}

impl GemmA2aCfg {
    pub fn c256(fuse: bool, wt_staging: bool, xcd_swizzle: bool, inline_drain: bool) -> Self {
        Self {
            cta_m: 256,
            cta_n: 256,
            waves: 4,
            acc_agpr: 24,
            pre_sync_mmas: 5,
            mid_sync_mmas: 3,
            epi_phases: 8,
            fuse,
            wt_staging,
            xcd_swizzle,
            inline_drain,
        }
    }
    pub fn c128(fuse: bool, wt_staging: bool, xcd_swizzle: bool, inline_drain: bool) -> Self {
        Self {
            cta_m: 128,
            cta_n: 256,
            waves: 4,
            acc_agpr: 24,
            pre_sync_mmas: 4,
            mid_sync_mmas: 2,
            epi_phases: 4,
            fuse,
            wt_staging,
            xcd_swizzle,
            inline_drain,
        }
    }
}

pub fn by_name(name: &str) -> Option<Function> {
    match name {
        "gemm_a2a_fp8_256x256_fused" => Some(build(name, GemmA2aCfg::c256(true, false, true, false))),
        "gemm_a2a_fp8_256x256_fused_noswiz" => Some(build(name, GemmA2aCfg::c256(true, false, false, false))),
        "gemm_a2a_fp8_256x256_fused_wt" => Some(build(name, GemmA2aCfg::c256(true, true, true, false))),
        "gemm_a2a_fp8_256x256_fused_1k" => Some(build(name, GemmA2aCfg::c256(true, true, true, true))),
        "gemm_a2a_fp8_256x256_split" => Some(build(name, GemmA2aCfg::c256(false, false, true, false))),
        "gemm_a2a_fp8_128x256_fused" => Some(build(name, GemmA2aCfg::c128(true, false, true, false))),
        "gemm_a2a_fp8_128x256_fused_noswiz" => Some(build(name, GemmA2aCfg::c128(true, false, false, false))),
        "gemm_a2a_fp8_128x256_fused_wt" => Some(build(name, GemmA2aCfg::c128(true, true, true, false))),
        "gemm_a2a_fp8_128x256_fused_1k" => Some(build(name, GemmA2aCfg::c128(true, true, true, true))),
        "gemm_a2a_fp8_128x256_split" => Some(build(name, GemmA2aCfg::c128(false, false, true, false))),
        _ => None,
    }
}

/// Exact integer division `n / d` (for `0 <= n < 2^22`, `d >= 1`) via fp32 reciprocal + 1 correction step.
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

fn declare_abi_and_contract(b: &mut FnBuilder, cfg: GemmA2aCfg) {
    // 0..56: GEMM operands & scales
    b.arg("ptr_a", DType::Ptr, 0, 8);
    b.arg("ptr_b", DType::Ptr, 8, 8);
    b.arg("ptr_c", DType::Ptr, 16, 8); // local Mori window at staging_off: spans staging + recv
    b.arg("m", DType::I32, 24, 4);
    b.arg("n_dim", DType::I32, 28, 4);
    b.arg("k", DType::I32, 32, 4);
    b.arg("kb", DType::I32, 36, 4);
    b.arg("ptr_sfa", DType::Ptr, 40, 8);
    b.arg("ptr_sfb", DType::Ptr, 48, 8);
    // 56..144: Mori CCO control & chunk geometry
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

    // Host contract: supports up to Llama-3.1-405B (M=16384, N=18432, K=16384) and beyond.
    // Express `P = RK + 1 + RP` (with RK, RP >= 0, P in 2..=8) and `cap_slab_bytes = 2 * (MT + MPAD) * cta_m * shard_n`
    // so `gpu_verify --strict` algebraically proves every payload store into `ptr_c` stays inside its allocated extent
    // without wrapping `ptr_c` in `RemotePtr`.
    let (mt, nt, kt) = (Ext::sym("MT"), Ext::sym("NT"), Ext::sym("KT"));
    let (rk, rp, mpad, sn_t) = (Ext::sym("RK"), Ext::sym("RP"), Ext::sym("MPAD"), Ext::sym("SNT"));
    b.sym_range("MT", 1, 16384 / cfg.cta_m);
    b.sym_range("MPAD", 0, 16384 / cfg.cta_m);
    b.sym_range("RK", 0, 7);
    b.sym_range("RP", 0, 7);
    b.sym_range("SNT", 1, 24576 / cfg.cta_n / 2);
    b.sym_range("KT", 2, 256);
    let p = rk.clone() + Ext::c(1) + rp;
    let m = mt.clone() * Ext::c(cfg.cta_m);
    let shard_n = sn_t.clone() * Ext::c(cfg.cta_n);
    let n = p.clone() * shard_n.clone();
    let k = kt.clone() * Ext::c(128);
    let cap_slab = Ext::c(2) * (mt.clone() + mpad) * Ext::c(cfg.cta_m) * shard_n.clone();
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
    b.grid_is(0, mt.clone() * p.clone() * sn_t);
    b.arg_tensor("ptr_a", m.clone() * k.clone());
    b.arg_tensor("ptr_b", n.clone() * k);
    b.arg_tensor("ptr_sfa", Ext::c(4) * m);
    b.arg_tensor("ptr_sfb", Ext::c(4) * n);
    b.arg_tensor("ptr_c", Ext::c(2) * p * cap_slab);
    let _ = nt;
}

/// Build the fused (or split) FP8 PTPC GEMM + A2A kernel.
pub fn build(name: &str, cfg: GemmA2aCfg) -> Function {
    let abi = MoriCcoAbi::default();
    let (cta_m, cta_n) = (cfg.cta_m, cfg.cta_n);
    let (wm_cnt, wn_cnt) = if cfg.waves == 8 { (4i64, 2i64) } else { (2i64, 2i64) };
    let (wave_m, wave_n) = (cta_m / wm_cnt, cta_n / wn_cnt);
    let (lg_m, lg_n) = (cta_m.trailing_zeros() as i32, cta_n.trailing_zeros() as i32);
    let threads = (cfg.waves * 64) as u32;

    let mut b = FnBuilder::new(name, threads);
    b.compile_profile(CompileProfile::Gemm);
    b.sched_opts("rewait,slotfill");
    declare_abi_and_contract(&mut b, cfg);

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

    // ---- Block 0 prologue: post WAR credit to every peer (before any GEMM tile finishes) ----
    // Kept strictly inside `if t_lin == 0 && wave == 0` so ZERO CCO registers stay live across the K-loop.
    if cfg.fuse {
        let war_credit = b.let_(Op::KernargI32 { offset: 136 });
        let is_b0 = b.cmp(CmpPred::Eq, CmpTy::I32, t_lin, 0i32);
        let is_w0 = b.bind_cond(lane.wave().eq(0));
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

    // ---- Chunk-major (+ optional intra-chunk XCD-aware) tile mapping: t_lin -> (bx, by) ----
    let nt = b.bind_i32(ev(n_v).lshr(lg_n));
    let mtpc = b.let_(Op::KernargI32 { offset: 88 });
    let tpc = b.bind_i32(ev(mtpc) * ev(nt));
    let chunk = udiv_small(&mut b, t_lin, tpc);
    let rem = b.bind_i32(ev(t_lin) - ev(chunk) * ev(tpc));
    let (local_m, bx_unrot) = if cfg.xcd_swizzle {
        // MI355X dispatches workgroups round-robin across 8 XCDs (t_lin % 8).
        // Remap intra-chunk index `rem` so each XCD receives a contiguous slice of `rem`:
        //   tpc = 8 * q + r -> xcd = rem & 7, slot = rem >> 3,
        //   swiz = xcd * q + min(xcd, r) + slot
        // Column-major within the chunk: n_idx = swiz / mtpc, m_idx = swiz % mtpc, so every XCD
        // reuses the same B panels across all mtpc rows of the chunk.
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
        // Plain row-major within chunk: local_m = rem / nt, bx = rem % nt.
        let m_idx = udiv_small(&mut b, rem, nt);
        let n_idx = b.bind_i32(ev(rem) - ev(m_idx) * ev(nt));
        (m_idx, n_idx)
    };
    // Rank-rotated destination order: shift N-blocks by `(rank + 1) * nbpp` mod `nt` so
    // (1) all ranks send to distinct peers at every instant (eliminating P-to-1 xGMI incast), and
    // (2) self-slab (dest == rank, no SDMA transfer) finishes LAST, hiding the tail of remote SDMA puts!
    let rank0 = b.let_(Op::KernargI32 { offset: 72 });
    let nbpp0 = b.let_(Op::KernargI32 { offset: 92 });
    let shift_n = b.bind_i32((ev(rank0) + 1) * ev(nbpp0));
    let bx_sum = b.bind_i32(ev(bx_unrot) + ev(shift_n));
    let bx_raw = b.bind_i32(ev(bx_sum) - ev(bx_sum).ge(ev(nt)).select_i32(ev(nt), 0));
    let mt = b.bind_i32(ev(m_v).lshr(lg_m));
    let by_raw = b.bind_i32(ev(chunk) * ev(mtpc) + ev(local_m));
    // Clamp by/bx for verifier interval proof (no-op at runtime: t_lin < MT * NT).
    let by = {
        let v = b.bind_i32(ev(by_raw).max(0).min(ev(mt) - 1));
        b.read_first_lane(v)
    };
    let bx = {
        let v = b.bind_i32(ev(bx_raw).max(0).min(ev(nt) - 1));
        b.read_first_lane(v)
    };

    let wm = b.bind_i32(lane.wave() & ((wm_cnt - 1) as i32));
    let wn = b.bind_i32(lane.wave().lshr(wm_cnt.trailing_zeros() as i32));

    // ---- Layout symbols & MMA ----
    let mut ctx = Ctx::new();
    let s_lane = ctx.sym("lane", 0, 63, lane.lane());
    let s_tid = ctx.sym("tid", 0, (threads as i64) - 1, ev(tid));
    let s_k = ctx.sym("K", 128, 1 << 20, ev(k_v));
    let s_wm = ctx.sym("wm", 0, wm_cnt - 1, ev(wm));
    let s_wn = ctx.sym("wn", 0, wn_cnt - 1, ev(wn));

    let mma = make_tiled_mma(MmaAtom::mfma_scale_16x16x128_f8(), true);
    let copy_a = make_tiled_copy_a(DS_READ_B128X2, &mma);
    let copy_b = make_tiled_copy_b(DS_READ_B128X2, &mma);

    // ---- LDS ring (2 slots of padded A + B + epilogue staging reusing dead ring) ----
    let mut lds = LdsPlan::new();
    let a_bytes = cta_m / 8 * 1056;
    let a_s = lds.ring("A", a_bytes, 2, amdgpu_tile::Layout::Linear);
    let b_s = lds.ring("B", cta_n * 128, 2, amdgpu_tile::Layout::Linear);
    let sc_s = lds.ring("SC", 4 * 512, 2, amdgpu_tile::Layout::Linear);
    let per_wave = wave_m * EPI_PITCH;
    assert!((cfg.waves as i64) * per_wave <= 160 * 1024 - 16, "gemm_a2a epilogue does not fit LDS");
    let epi = lds.private("EPI", per_wave, cfg.waves as u32, &[&a_s, &b_s, &sc_s]);
    lds.commit(&mut b);

    // ---- Operand LDS views & DMA plans ----
    let view = ComposedLayout::new(Swizzle::none(), smem_block());
    let a_view = ComposedLayout::new(Swizzle::none(), make_layout(tup![tup![8, 2], 128], tup![tup![128, 1056], 1]));
    let a_blk = 2112;
    let a_place: Vec<i64> = (0..wave_m / 16).map(|i| a_blk * i).collect();
    let b_place: Vec<i64> = (0..wave_n / 16).map(|j| 2048 * j).collect();
    let a_glob = make_layout(tup![cta_m, 128], tup![s_k.clone(), 1]);
    let b_glob = make_layout(tup![tup![16, cta_n / 16], tup![16, 8]], tup![tup![16, s_k.mul_c(16)], tup![1, 256]]);
    let a_dma = dma_plan_rows_pad(&mut b, &ctx, &s_tid, cta_m, &a_glob, 8192, cfg.waves);
    let b_dma = dma_plan(&mut b, &ctx, &s_tid, cta_n, &b_glob, 8192, cfg.waves);
    let a_wave = b.bind_i32(lane.wave() * (a_bytes / cfg.waves) as i32);
    let b_wave = b.bind_i32(lane.wave() * (cta_n * 128 / cfg.waves) as i32);

    let ws_0 = b.let_(Op::KernargI32 { offset: 76 });
    let shard_n_0 = b.let_(Op::KernargI32 { offset: 96 });
    let n_extent = { let v = b.bind_i32(ev(ws_0) * ev(shard_n_0)); b.read_first_lane(v) };
    let rsrc_a = { let n = b.bind_i32(ev(m_v) * ev(k_v)); let n = b.read_first_lane(n); b.buffer_desc_dyn(ptr_a, n) };
    let rsrc_b = { let n = b.bind_i32(ev(n_extent) * ev(k_v)); let n = b.read_first_lane(n); b.buffer_desc_dyn(ptr_b, n) };
    let rsrc_sfa = { let n = b.bind_i32(ev(m_v) << 2); let n = b.read_first_lane(n); b.buffer_desc_dyn(ptr_sfa, n) };
    let rsrc_sfb = { let n = b.bind_i32(ev(n_extent) << 2); let n = b.read_first_lane(n); b.buffer_desc_dyn(ptr_sfb, n) };
    let a_org = b.bind_i32((ev(by) << lg_m) * ev(k_v));
    let b_org = b.bind_i32((ev(bx) << lg_n) * ev(k_v));

    let mut pipe = Pipeline::new(Cadence::RegStaged, kb_v, k_v, 128, Ext::ka(36));
    pipe.late_tile1_vm = (a_dma.issues.len() + b_dma.issues.len()) as u8;
    pipe.scalar_exit = true;

    let mut a_rd = copy_a.partition_lds(&mut b, &ctx, &s_lane, &a_s, &a_view, &a_place);
    let mut b_rd = copy_b.partition_lds(&mut b, &ctx, &s_lane, &b_s, &view, &b_place);
    let a_wo = ctx.lower(&s_wm.mul_c(wave_m / 16 * a_blk));
    let b_wo = ctx.lower(&s_wn.mul_c(wave_n / 16 * 2048));
    a_rd.bases = a_rd.bases.iter().map(|x| b.let_i32(x + &a_wo)).collect();
    b_rd.bases = b_rd.bases.iter().map(|x| b.let_i32(x + &b_wo)).collect();
    let zero4 = b.frag_zero(DType::Frag4);
    let unit = Some((b.bind_i32(lane.lane().lshr(6) + 0x7F7F_7F7F), b.bind_i32(lane.lane().lshr(6) + 0x7F)));

    let mut body = Body {
        params: BodyParams {
            elem: Elem::Fp8,
            scales: Scales::RowCol,
            wave_m,
            wave_n,
            pre_sync_mmas: cfg.pre_sync_mmas,
            mid_sync_mmas: cfg.mid_sync_mmas,
        },
        kb_v,
        panel: None,
        mma: mma.clone(),
        a_s,
        b_s,
        a_dma,
        b_dma,
        a_org,
        b_org,
        a_wave,
        b_wave,
        rsrc_a,
        rsrc_b,
        rsrc_sfa,
        rsrc_sfb,
        a_rd_x: Vec::new(),
        a_hi: a_bytes as i32,
        w4_shift: None,
        a_rd,
        b_rd,
        zero4,
        acc: Vec::new(),
        staged: None,
        rv: None,
        npre_done: 0,
        stamp: None,
        unit,
        mx32: None,
        bs128: None,
        conv: None,
        pending: Default::default(),
        defer_stage: Default::default(),
        shuf_prefetched: Default::default(),
        zb: None,
        odd_by: std::cell::Cell::new(0),
        tail_shifted: std::cell::Cell::new(false),
        sc_dma: None,
    };

    // ---- Run the full RegStaged GEMM mainloop ----
    pipe.run(&mut b, Role::All, &mut body);

    for v in body.acc.iter().take(cfg.acc_agpr) {
        b.pin_agpr(*v);
    }
    if let Some((bv, av, _, _)) = &body.rv {
        if cfg.waves == 8 {
            // Keep 8-wave total VGPR + AGPR <= 256 (2 waves/SIMD = 8 waves/CU).
            for v in av.iter().chain(bv.iter().take(4)) {
                b.pin_agpr(*v);
            }
        } else {
            for v in bv.iter().chain(av.iter()) {
                b.pin_agpr(*v);
            }
        }
    }

    // ---- Staged LDS Epilogue: write directly into dest's compact [M, shard_n] slab ----
    let nbpp = b.let_(Op::KernargI32 { offset: 92 });
    let shard_n = b.let_(Op::KernargI32 { offset: 96 });
    let cap_slab_bytes = b.let_(Op::KernargI32 { offset: 100 });
    let _recv_rel_off = b.let_(Op::KernargI32 { offset: 116 });
    let rank = b.let_(Op::KernargI32 { offset: 72 });
    let ws = b.let_(Op::KernargI32 { offset: 76 });
    let self_to_recv = b.let_(Op::KernargI32 { offset: 140 });

    let dest = {
        let v = udiv_small(&mut b, bx, nbpp);
        let vc = b.bind_i32(ev(v).max(0).min(ev(ws) - 1));
        let u = b.read_first_lane(vc);
        b.bitcast_i32(u)
    };
    let local_bx = {
        let v = b.bind_i32(ev(bx) - ev(dest) * ev(nbpp));
        let u = b.read_first_lane(v);
        b.bitcast_i32(u)
    };
    let is_self = b.cmp(CmpPred::Eq, CmpTy::I32, dest, rank);
    let use_s2r = b.cmp(CmpPred::Ne, CmpTy::I32, self_to_recv, 0i32);
    let ms0 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(is_self), a: Opnd::I32(1), b: Opnd::I32(0) });
    let ms1 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(use_s2r), a: Opnd::I32(1), b: Opnd::I32(0) });
    let ms = b.let_(Op::AndI32(Opnd::Val(ms0), Opnd::Val(ms1)));
    let ms = b.read_first_lane(ms);
    let direct_recv = b.bind_cond(ev(ms).ne(0));

    // Move into destination slab (or self recv slot) via scalar soffset inside `ptr_c` directly
    // (NO `RemotePtr` -> `gpu_verify --strict` proves every payload store stays inside `ptr_c`!).
    let recv_idx = b.bind_i32(ev(ws) + ev(rank));
    let slab_idx = b.let_(Op::Select {
        ty: DType::I32,
        cond: Opnd::Val(direct_recv),
        a: Opnd::Val(recv_idx),
        b: Opnd::Val(dest),
    });
    let slab_off = b.bind_i32(ev(slab_idx) * ev(cap_slab_bytes));
    let slab_off = b.read_first_lane(slab_off);

    staged_lds_epilogue(
        &mut b,
        &mut ctx,
        &mma,
        &epi,
        &body.acc,
        &lane,
        &s_lane,
        ptr_c,
        slab_off,
        ws,
        cap_slab_bytes,
        shard_n,
        bx,
        local_bx,
        by,
        wm,
        wn,
        lg_m,
        lg_n,
        wave_m,
        wave_n,
        cfg.epi_phases,
        body.rsrc_sfa,
        body.rsrc_sfb,
        if cfg.wt_staging && cfg.fuse { CachePolicy::SYSTEM } else { CachePolicy::NONE },
    );

    // ---- Post-epilogue fused SDMA chunk election (all accumulators are dead -> 0 peak VGPR increase!) ----
    b.wait_vm(0);
    b.barrier();

    if cfg.fuse {
        let is_w0 = b.bind_cond(lane.wave().eq(0));
        b.begin_if(is_w0);
        with_lane0(&mut b, |b| {
            // Publish this block's staging stores to the SDMA copy engine (one lane per block!).
            if !cfg.wt_staging {
                b.fence_system_release();
            }

            let win_ptr = b.let_(Op::KernargPtr { offset: 64 });
            let chunks = b.let_(Op::KernargI32 { offset: 84 });
            let counter_off = b.let_(Op::KernargI32 { offset: 120 });
            let w = Window::load(b, win_ptr, &abi);

            // Chunk index of this tile: by / mtpc (recomputed cheaply; avoids keeping `chunk` live across K-loop!).
            let ch = udiv_small(b, by, mtpc);
            let slot = b.bind_i32((ev(dest) * ev(chunks) + ev(ch)) << 2);
            let ctr_base = w.lsa_ptr(b, rank, counter_off);
            let ctr_ptr = b.ptr_add(ctr_base, slot);
            let ctr_ptr = b.remote_ptr(ctr_ptr, "mori gemm_a2a chunk counter");

            let old = b.atomic_global(AtomicOp::AddU32, ctr_ptr, 0, 1i32, true).unwrap();
            let old = b.read_first_lane(old);
            let seq = b.add_i32(old, 1i32);
            let c_tiles = b.mul_i32(mtpc, nbpp);
            let is_last = b.cmp(CmpPred::Eq, CmpTy::I32, seq, c_tiles);
            b.begin_if(is_last);
            {
                // Reset counter to 0 for CUDA-graph replay safety.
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

                    // WAR credit wait (before acquiring peer lock so waiting never holds the lock).
                    let use_wc = b.cmp(CmpPred::Ne, CmpTy::I32, war_credit, 0i32);
                    b.begin_if(use_wc);
                    let (ep, _) = call_epoch(b, &w, rank, flag_off);
                    wait_credit(b, &w, rank, dest, credit_off, ep);
                    b.end_if();

                    // Per-destination spin lock when chunks > 1 (two chunks can be elected concurrently).
                    let multi_ch = b.cmp(CmpPred::Gt, CmpTy::I32, chunks, 1i32);
                    let d4 = b.shl_i32(dest, 2);
                    let lock_base = w.lsa_ptr(b, rank, lock_off);
                    let lock_ptr = b.ptr_add(lock_base, d4);
                    let lock_ptr = b.remote_ptr(lock_ptr, "mori gemm_a2a peer lock");
                    b.begin_if(multi_ch);
                    acquire_lock(b, lock_ptr);
                    b.end_if();

                    // Issue SDMA linear copy for this chunk: staging[dest][ch] -> peer.recv[rank][ch].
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
                    let src_ptr = b.remote_ptr(src_ptr, "mori gemm_a2a chunk src");
                    sdma.put(b, dest, qid, dst_ptr, src_ptr, chunk_bytes, false, None);

                    b.begin_if(multi_ch);
                    release_lock(b, lock_ptr);
                    b.end_if();
                }
                b.end_if();

                // Single-kernel inline drain: every chunk (remote after doorbell + committedWptr, or self)
                // increments `done_ctr` at `flag_off + 64`. The very last chunk runs `drain` right here!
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
                        // Switch from lane 0 back to full wave 0 so lanes 0..P-1 drain & barrier in parallel!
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
                            let ps = b.remote_ptr(ps, "mori inline drain arrival store");
                            signal_store_u32(b, ps, flag_v);
                            let t4 = b.shl_i32(tid, 2);
                            let sb = w_d.lsa_ptr(b, rank, start_off);
                            let ss = b.ptr_add(sb, t4);
                            let ss = b.remote_ptr(ss, "mori inline drain arrival wait");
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
        // Closing workgroup barrier (matches Mori's deadlock-prevention rule).
        b.barrier();
    }

    b.finish()
}

/// LDS-staged bf16 epilogue writing into a compact `[M, shard_n]` destination slab while reading
/// per-channel `b_scale` by global column `(bx << lg_n) + wn * wave_n + col`.
#[allow(clippy::too_many_arguments)]
fn staged_lds_epilogue(
    b: &mut FnBuilder,
    ctx: &mut Ctx,
    mma: &TiledMma,
    epi: &Shared,
    acc: &[VarId],
    lane: &Lane,
    s_lane: &Ix,
    ptr_c: ValueId,
    slab_off: ValueId,
    ws: ValueId,
    cap_slab_bytes: ValueId,
    shard_n: ValueId,
    bx_global: ValueId,
    bx_local: ValueId,
    by: ValueId,
    wm: ValueId,
    wn: ValueId,
    lg_m: i32,
    lg_n: i32,
    wave_m: i64,
    wave_n: i64,
    phases: usize,
    rsrc_sfa: ValueId,
    rsrc_sfb: ValueId,
    store_cache: CachePolicy,
) {
    let s_sn = ctx.sym("SHARD_N", 256, 1 << 20, ev(shard_n));
    let d = &ctx.dyns;
    let (nm, nn) = ((wave_m / 16) as usize, (wave_n / 16) as usize);

    // Load A scales (by global row) and B scales (by GLOBAL column bx_global!).
    let idx = IssuePlan::new(mma.c_tv(), 4).offsets(&make_layout(tup![16, 16], tup![1024, 1]), s_lane, &Ix::C(0), d);
    let o = b.bind_i32(ctx.lower(&idx[0]));
    let row = b.bind_i32((ev(by) << lg_m) + ev(wm) * (wave_m as i32) + ev(o).lshr(10));
    let col = b.bind_i32((ev(bx_global) << lg_n) + ev(wn) * (wave_n as i32) + (ev(o) & 1023));
    let va = b.bind_i32(ev(row) << 2);
    let vb = b.bind_i32(ev(col) << 2);
    let sa: Vec<ValueId> = (0..nm).map(|i| b.buffer_load_f32(rsrc_sfa, va, 0i32, (64 * i) as u32)).collect();
    let sb: Vec<ValueId> = (0..nn).map(|j| b.buffer_load_b128(rsrc_sfb, vb, 0i32, (64 * j) as u32)).collect();

    b.wait_vm(0);
    b.wait_lds(0);
    b.barrier();

    let wid = b.bind_i32(lane.wave());
    let me = epi.mine(wid);
    let base = b.bind_i32(me.base());

    let e_blk = make_layout(tup![16, 16], tup![EPI_PITCH, 2]);
    let w_plan = IssuePlan::new(mma.c_tv(), 4);
    let mut exprs = Vec::new();
    for i in 0..nm as i64 {
        for j in 0..nn as i64 {
            exprs.extend(w_plan.offsets(&e_blk, s_lane, &Ix::C(16 * i * EPI_PITCH + 32 * j), d));
        }
    }
    let wp = layout_to_offsets(&exprs, &Swizzle::none(), ImmRange::DS, d);
    let wbases: Vec<ValueId> = wp.bases.iter().map(|e| b.bind_i32(ev(base) + ctx.lower(e))).collect();

    let rows_per = 64 / (wave_n / 8);
    let issues = wave_m / rows_per;
    let tv = make_layout(tup![tup![wave_n / 8, rows_per], tup![8, issues]], tup![tup![8, wave_n], tup![1, wave_n * rows_per]]);
    let e_blk2 = make_layout(tup![wave_n, wave_m], tup![2, EPI_PITCH]);
    let rp = IssuePlan::new(tv, 8);
    let rexprs = rp.offsets(&e_blk2, s_lane, &Ix::C(0), d);
    let rpl = layout_to_offsets(&rexprs, &Swizzle::none(), ImmRange::DS, d);
    let rbases: Vec<ValueId> = rpl.bases.iter().map(|e| b.bind_i32(ev(base) + ctx.lower(e))).collect();

    // Global staging slab layout: [M, shard_n] bf16 at `ptr_c + slab_off`, column offset uses bx_local!
    let g_blk = make_layout(tup![wave_n, wave_m], tup![2, s_sn.mul_c(2)]);
    let gofs = rp.offsets(&g_blk, s_lane, &Ix::C(0), d);
    let voff = b.bind_i32(ctx.lower(&gofs[0]) + (ev(wm) * (wave_m as i32) * ev(shard_n) + ev(wn) * (wave_n as i32)) * 2);
    let c_org = {
        let v = b.bind_i32(ev(slab_off) + ((((ev(by) << lg_m) * ev(shard_n)) + (ev(bx_local) << lg_n)) << 1));
        b.read_first_lane(v)
    };
    // Bounds-checked MUBUF descriptor directly over `ptr_c` (`2 * P * cap_slab_bytes`, proven by `gpu_verify`!).
    let rsrc_c = {
        let nr = b.bind_i32((ev(ws) * ev(cap_slab_bytes)) << 1);
        let nr = b.read_first_lane(nr);
        b.buffer_desc_dyn(ptr_c, nr)
    };

    let mut phases = phases.clamp(1, nm);
    while nm % phases != 0 {
        phases -= 1;
    }
    let accs_per = acc.len() / phases;
    let iss_per = issues as usize / phases;

    let write_phase = |b: &mut FnBuilder, p: usize| {
        me.write(b, p as i32, |b| {
            for n in p * accs_per..(p + 1) * accs_per {
                let a = acc[n];
                let mut v: Vec<ValueId> = (0..4u8)
                    .map(|r| {
                        let l = b.frag4_lane(Opnd::Var(a), r);
                        b.bitcast_f32(l)
                    })
                    .collect();
                let (i, j) = (n / nn, n % nn);
                for (r, x) in v.iter_mut().enumerate() {
                    let cl = b.frag4_lane(Opnd::Val(sb[j]), r as u8);
                    let c = b.bitcast_f32(cl);
                    let s = b.mul_f32(sa[i], c);
                    *x = b.mul_f32(*x, s);
                }
                let w0 = b.cvt_pk_bf16_f32(v[0], v[1]);
                let w1 = b.cvt_pk_bf16_f32(v[2], v[3]);
                let f2 = b.frag2(w0, w1);
                let (bi, imm) = wp.issues[n];
                let ad = b.bind_i32(ev(wbases[bi]) + imm as i32);
                b.store_lds_b64(ad, f2);
            }
        });
    };

    write_phase(b, 0);
    for p in 0..phases {
        b.wait_lds(0);
        let vals: Vec<ValueId> = me.read_back(b, p as i32, |b| {
            rpl.issues[p * iss_per..(p + 1) * iss_per]
                .iter()
                .map(|&(bi, imm)| {
                    let ad = b.bind_i32(ev(rbases[bi]) + imm as i32);
                    b.load_lds_b128(ad)
                })
                .collect()
        });
        if p + 1 < phases {
            write_phase(b, p + 1);
        }
        for (k, v) in vals.iter().enumerate() {
            let q = p * iss_per + k;
            let dq = gofs[q].sub(&gofs[0]);
            let dv = b.bind_i32(ev(c_org) + ctx.lower(&dq));
            let so = b.read_first_lane(dv);
            if store_cache.is_coherent() {
                b.buffer_store_c(rsrc_c, Some(Opnd::Val(voff)), so, 0, *v, MemTy::B128, false, store_cache);
            } else {
                b.buffer_store_b128(rsrc_c, voff, so, 0, *v);
            }
        }
    }
}
