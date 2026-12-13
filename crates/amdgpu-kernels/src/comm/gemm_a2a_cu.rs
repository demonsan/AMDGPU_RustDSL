//! Zero-copy CU xGMI P2P direct-push FP8 PTPC GEMM + Ulysses All-to-All (`gfx950` / MI355X).
//!
//! Inspired by Plugin POC's SP small-shape CU communication scheme (`r19`/`r22`/`r23`):
//! - **Zero-copy direct `push16` epilogue**: each GEMM CTA writes its bf16 output rows directly
//!   into the destination peer's symmetric LSA receive window (`Window::lsa_ptr(dest, my_recv_slot)`)
//!   via 16-byte system-coherent MUBUF stores (`CachePolicy::SYSTEM` = `sc0 sc1`, aux=17).
//!   Eliminates 100% of local staging HBM write + SDMA HBM re-read + SDMA queue lock + doorbell + `quiet_queue`!
//! - **Exact W4-C1 system release + single-kernel cross-rank arrival barrier**: the last-completing
//!   CTA runs `cu_all_to_all_barrier` (`buffer_wbl2 sc0 sc1` -> parallel `lanes 0..P-1` xGMI flag
//!   publish & `spin_reach_u32` -> `buffer_inv sc0 sc1`), CUDA-graph replay safe, zero `MORI_ENABLE_SDMA` needed.
//! - **Small-M SP tile support**: provides `64x128` (3-slot ring `rs_depth=3`), `128x256`, and `256x256`
//!   tiles under the exact same 152-byte kernarg ABI as `gemm_a2a.rs`.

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
    call_epoch, cu_all_to_all_barrier, local_store_u32, post_credit, wait_credit, with_lane0,
    with_mask_lo, MoriCcoAbi, Window,
};
use amdgpu_stage::{Cadence, Pipeline};
use amdgpu_tile::dma_plan::{dma_plan, dma_plan_rows_pad, smem_block};
use amdgpu_tile::mma::TiledMma;
use amdgpu_tile::{ev, make_tiled_copy_a, make_tiled_copy_b, make_tiled_mma, Ctx, Lane, LdsPlan, Role, Shared};

const EPI_PITCH: i64 = 272;

#[derive(Clone, Copy, Debug)]
pub struct GemmA2aCuCfg {
    pub cta_m: i64,
    pub cta_n: i64,
    pub acc_agpr: usize,
    pub pre_sync_mmas: usize,
    pub mid_sync_mmas: usize,
    pub epi_phases: usize,
    pub depth3: bool,
    pub xcd_swizzle: bool,
}

impl GemmA2aCuCfg {
    pub fn c64x128() -> Self {
        Self {
            cta_m: 64,
            cta_n: 128,
            acc_agpr: 8,
            pre_sync_mmas: 2,
            mid_sync_mmas: 1,
            epi_phases: 2,
            depth3: true,
            xcd_swizzle: false,
        }
    }
    pub fn c128x256() -> Self {
        Self {
            cta_m: 128,
            cta_n: 256,
            acc_agpr: 24,
            pre_sync_mmas: 4,
            mid_sync_mmas: 2,
            epi_phases: 4,
            depth3: false,
            xcd_swizzle: true,
        }
    }
    pub fn c256x256() -> Self {
        Self {
            cta_m: 256,
            cta_n: 256,
            acc_agpr: 24,
            pre_sync_mmas: 5,
            mid_sync_mmas: 3,
            epi_phases: 8,
            depth3: false,
            xcd_swizzle: true,
        }
    }
}

pub fn by_name(name: &str) -> Option<Function> {
    match name {
        "gemm_a2a_fp8_64x128_cu_1k" => Some(build(name, GemmA2aCuCfg::c64x128())),
        "gemm_a2a_fp8_128x256_cu_1k" => Some(build(name, GemmA2aCuCfg::c128x256())),
        "gemm_a2a_fp8_256x256_cu_1k" => Some(build(name, GemmA2aCuCfg::c256x256())),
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

fn declare_abi_and_contract(b: &mut FnBuilder, cfg: GemmA2aCuCfg) {
    // Exact 152-byte ABI of `gemm_a2a.rs` (drop-in compatible with `RustGemmA2AOp`!)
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
    b.sym_range("MT", 1, 16384 / cfg.cta_m);
    b.sym_range("MPAD", 0, 16384 / cfg.cta_m);
    b.sym_range("RK", 0, 7);
    b.sym_range("RP", 0, 7);
    b.sym_range("SNT", 1, 24576 / cfg.cta_n / 2);
    b.sym_range("KT", if cfg.depth3 { 3 } else { 2 }, 256);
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
}

pub fn build(name: &str, cfg: GemmA2aCuCfg) -> Function {
    let abi = MoriCcoAbi::default();
    let (cta_m, cta_n) = (cfg.cta_m, cfg.cta_n);
    let (wave_m, wave_n) = (cta_m / 2, cta_n / 2);
    let (lg_m, lg_n) = (cta_m.trailing_zeros() as i32, cta_n.trailing_zeros() as i32);

    let mut b = FnBuilder::new(name, 256);
    b.compile_profile(CompileProfile::Gemm);
    b.sched_opts("rewait,slotfill");
    declare_abi_and_contract(&mut b, cfg);

    let ptr_a = b.let_(Op::KernargPtr { offset: 0 });
    let ptr_b = b.let_(Op::KernargPtr { offset: 8 });
    let m_v = b.let_(Op::KernargI32 { offset: 24 });
    let n_v = b.let_(Op::KernargI32 { offset: 28 });
    let k_v = b.let_(Op::KernargI32 { offset: 32 });
    let kb_v = b.let_(Op::KernargI32 { offset: 36 });
    let ptr_sfa = b.let_(Op::KernargPtr { offset: 40 });
    let ptr_sfb = b.let_(Op::KernargPtr { offset: 48 });

    let tid = b.let_(Op::WorkitemId);
    let lane = Lane::from_tid(&mut b, tid);
    let t_lin = b.let_(Op::WorkgroupIdX);

    // ---- Block 0 prologue: post WAR credit when `war_credit != 0` (no-op in `no_credit` mode!) ----
    {
        let war_credit = b.let_(Op::KernargI32 { offset: 136 });
        let is_b0 = b.cmp(CmpPred::Eq, CmpTy::I32, t_lin, 0i32);
        let is_w0 = b.bind_cond(lane.wave().eq(0));
        let wc_on = b.cmp(CmpPred::Ne, CmpTy::I32, war_credit, 0i32);
        let m0 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(is_b0), a: Opnd::I32(1), b: Opnd::I32(0) });
        let m1 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(is_w0), a: Opnd::I32(1), b: Opnd::I32(0) });
        let m2 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(wc_on), a: Opnd::I32(1), b: Opnd::I32(0) });
        let m01 = b.let_(Op::AndI32(Opnd::Val(m0), Opnd::Val(m1)));
        let m012 = b.let_(Op::AndI32(Opnd::Val(m01), Opnd::Val(m2)));
        let post_ok = b.cmp(CmpPred::Ne, CmpTy::I32, m012, 0i32);
        b.begin_if(post_ok);
        {
            let win_ptr = b.let_(Op::KernargPtr { offset: 64 });
            let rank = b.let_(Op::KernargI32 { offset: 72 });
            let ws = b.let_(Op::KernargI32 { offset: 76 });
            let flag_off = b.let_(Op::KernargI32 { offset: 128 });
            let credit_off = b.let_(Op::KernargI32 { offset: 132 });
            let w = Window::load(&mut b, win_ptr, &abi);
            let (ep, _) = call_epoch(&mut b, &w, rank, flag_off);
            let lt = b.cmp(CmpPred::Lt, CmpTy::U32, tid, ws);
            let ne = b.cmp(CmpPred::Ne, CmpTy::I32, tid, rank);
            let a0 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(lt), a: Opnd::I32(1), b: Opnd::I32(0) });
            let a1 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(ne), a: Opnd::I32(1), b: Opnd::I32(0) });
            let ab = b.let_(Op::AndI32(Opnd::Val(a0), Opnd::Val(a1)));
            let act = b.cmp(CmpPred::Ne, CmpTy::U32, ab, 0i32);
            let pmask = b.ballot(act).0;
            with_mask_lo(&mut b, pmask, |b| {
                post_credit(b, &w, rank, tid, credit_off, ep);
            });
        }
        b.end_if();
    }

    // ---- Rank-rotated tile dispatch (self-last, eliminates P-to-1 xGMI incast across peers!) ----
    let nbpp = b.let_(Op::KernargI32 { offset: 92 });
    let mtpc = b.let_(Op::KernargI32 { offset: 88 });
    let ws_0 = b.let_(Op::KernargI32 { offset: 76 });
    let shard_n_0 = b.let_(Op::KernargI32 { offset: 96 });
    let (bx, by) = {
        let rank0 = b.let_(Op::KernargI32 { offset: 72 });
        let nt_v = b.bind_i32(ev(n_v).lshr(lg_n));
        let mt_v = b.bind_i32(ev(m_v).lshr(lg_m));
        let c_tiles = b.bind_i32(ev(mtpc) * ev(nbpp));
        let g = udiv_small(&mut b, t_lin, c_tiles);
        let r = b.bind_i32(ev(t_lin) - ev(g) * ev(c_tiles));
        let ch = udiv_small(&mut b, g, ws_0);
        let p_idx = b.bind_i32(ev(g) - ev(ch) * ev(ws_0));
        let d_raw = b.bind_i32(ev(rank0) + ev(p_idx) + 1);
        let dest_i = b.bind_i32(ev(d_raw).ge(ev(ws_0)).select_i32(ev(d_raw) - ev(ws_0), ev(d_raw)));
        let (in_m, in_n) = if cfg.xcd_swizzle {
            let group_m = b.bind_i32(ev(mtpc).min(4));
            let gw = b.bind_i32(ev(group_m) * ev(nbpp));
            let grp = udiv_small(&mut b, r, gw);
            let rem = b.bind_i32(ev(r) - ev(grp) * ev(gw));
            let m0 = b.bind_i32(ev(grp) * ev(group_m));
            let gm = b.bind_i32((ev(mtpc) - ev(m0)).min(ev(group_m)));
            let in_n = udiv_small(&mut b, rem, gm);
            let in_m = b.bind_i32(ev(m0) + ev(rem) - ev(in_n) * ev(gm));
            (in_m, in_n)
        } else {
            let in_m = udiv_small(&mut b, r, nbpp);
            let in_n = b.bind_i32(ev(r) - ev(in_m) * ev(nbpp));
            (in_m, in_n)
        };
        let bx_r = b.bind_i32((ev(dest_i) * ev(nbpp) + ev(in_n)).max(0).min(ev(nt_v) - 1));
        let by_r = b.bind_i32((ev(ch) * ev(mtpc) + ev(in_m)).max(0).min(ev(mt_v) - 1));
        let bx_u = b.read_first_lane(bx_r);
        let by_u = b.read_first_lane(by_r);
        (b.bitcast_i32(bx_u), b.bitcast_i32(by_u))
    };

    let wm = b.bind_i32(lane.wave() & 1);
    let wn = b.bind_i32(lane.wave().lshr(1));

    // ---- Layout symbols & LDS rings ----
    let mut ctx = Ctx::new();
    let s_lane = ctx.sym("lane", 0, 63, lane.lane());
    let s_tid = ctx.sym("tid", 0, 255, ev(tid));
    let s_k = ctx.sym("K", 128, 1 << 20, ev(k_v));
    let s_wm = ctx.sym("wm", 0, 1, ev(wm));
    let s_wn = ctx.sym("wn", 0, 1, ev(wn));

    let mma = make_tiled_mma(MmaAtom::mfma_scale_16x16x128_f8(), true);
    let copy_a = make_tiled_copy_a(DS_READ_B128X2, &mma);
    let copy_b = make_tiled_copy_b(DS_READ_B128X2, &mma);

    let slots = if cfg.depth3 { 3 } else { 2 };
    let mut lds = LdsPlan::new();
    let a_bytes = cta_m / 8 * 1056;
    let a_s = lds.ring("A", a_bytes, slots, amdgpu_tile::Layout::Linear);
    let b_s = lds.ring("B", cta_n * 128, slots, amdgpu_tile::Layout::Linear);
    let sc_s = lds.ring("SC", 4 * 512, slots, amdgpu_tile::Layout::Linear);
    let per_wave = wave_m * EPI_PITCH;
    let epi = lds.private("EPI", per_wave, 4, &[&a_s, &b_s, &sc_s]);
    lds.commit(&mut b);

    let view = ComposedLayout::new(Swizzle::none(), smem_block());
    let a_view = ComposedLayout::new(Swizzle::none(), make_layout(tup![tup![8, 2], 128], tup![tup![128, 1056], 1]));
    let a_blk = 2112i64;
    let a_place: Vec<i64> = (0..wave_m / 16).map(|i| a_blk * i).collect();
    let b_place: Vec<i64> = (0..wave_n / 16).map(|j| 2048 * j).collect();
    let a_glob = make_layout(tup![cta_m, 128], tup![s_k.clone(), 1]);
    let b_glob = make_layout(tup![tup![16, cta_n / 16], tup![16, 8]], tup![tup![16, s_k.mul_c(16)], tup![1, 256]]);
    let a_dma = dma_plan_rows_pad(&mut b, &ctx, &s_tid, cta_m, &a_glob, 8192, 4);
    let b_dma = dma_plan(&mut b, &ctx, &s_tid, cta_n, &b_glob, 8192, 4);
    let a_wave = b.bind_i32(lane.wave() * (a_bytes / 4) as i32);
    let b_wave = b.bind_i32(lane.wave() * (cta_n * 128 / 4) as i32);

    let n_extent = { let v = b.bind_i32(ev(ws_0) * ev(shard_n_0)); b.read_first_lane(v) };
    let rsrc_a = { let n = b.bind_i32(ev(m_v) * ev(k_v)); let n = b.read_first_lane(n); b.buffer_desc_dyn(ptr_a, n) };
    let rsrc_b = { let n = b.bind_i32(ev(n_extent) * ev(k_v)); let n = b.read_first_lane(n); b.buffer_desc_dyn(ptr_b, n) };
    let rsrc_sfa = { let n = b.bind_i32(ev(m_v) << 2); let n = b.read_first_lane(n); b.buffer_desc_dyn(ptr_sfa, n) };
    let rsrc_sfb = { let n = b.bind_i32(ev(n_extent) << 2); let n = b.read_first_lane(n); b.buffer_desc_dyn(ptr_sfb, n) };
    let a_org = b.bind_i32((ev(by) << lg_m) * ev(k_v));
    let b_org = b.bind_i32((ev(bx) << lg_n) * ev(k_v));

    let mut pipe = Pipeline::new(Cadence::RegStaged, kb_v, k_v, 128, Ext::ka(36));
    if cfg.depth3 {
        pipe.rs_depth = 3;
    }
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

    pipe.run(&mut b, Role::All, &mut body);
    for v in body.acc.iter().take(cfg.acc_agpr) {
        b.pin_agpr(*v);
    }
    if let Some((bv, av, _, _)) = &body.rv {
        for v in bv.iter().chain(av.iter()) {
            b.pin_agpr(*v);
        }
    }

    // ---- Zero-copy CU direct-push epilogue: write straight into `dest`'s symmetric recv[rank] window! ----
    let win_ptr = b.let_(Op::KernargPtr { offset: 64 });
    let rank = b.let_(Op::KernargI32 { offset: 72 });
    let ws = b.let_(Op::KernargI32 { offset: 76 });
    let shard_n = b.let_(Op::KernargI32 { offset: 96 });
    let cap_slab_bytes = b.let_(Op::KernargI32 { offset: 100 });
    let my_recv_slot = b.let_(Op::KernargI32 { offset: 112 });
    let flag_off = b.let_(Op::KernargI32 { offset: 128 });
    let credit_off = b.let_(Op::KernargI32 { offset: 132 });
    let war_credit = b.let_(Op::KernargI32 { offset: 136 });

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
    let w = Window::load(&mut b, win_ptr, &abi);

    // Optional WAR credit check before overwriting `dest.recv[rank]` (skipped when `war_credit == 0` = no_credit mode!).
    let not_self = b.cmp(CmpPred::Ne, CmpTy::I32, dest, rank);
    let use_wc = b.cmp(CmpPred::Ne, CmpTy::I32, war_credit, 0i32);
    let w0 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(not_self), a: Opnd::I32(1), b: Opnd::I32(0) });
    let w1 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(use_wc), a: Opnd::I32(1), b: Opnd::I32(0) });
    let w01 = b.let_(Op::AndI32(Opnd::Val(w0), Opnd::Val(w1)));
    let need_wc = b.cmp(CmpPred::Ne, CmpTy::I32, w01, 0i32);
    b.begin_if(need_wc);
    {
        let is_w0 = b.bind_cond(lane.wave().eq(0));
        b.begin_if(is_w0);
        with_lane0(&mut b, |b| {
            let (ep, _) = call_epoch(b, &w, rank, flag_off);
            wait_credit(b, &w, rank, dest, credit_off, ep);
        });
        b.end_if();
        b.barrier();
    }
    b.end_if();

    let dst_base = w.lsa_ptr(&mut b, dest, my_recv_slot);

    staged_lds_cu_push_epilogue(
        &mut b,
        &mut ctx,
        &mma,
        &epi,
        &body.acc,
        &lane,
        &s_lane,
        dst_base,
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
    );

    // ---- W4-C1 retire + single-kernel last-CTA cross-rank arrival barrier ----
    b.wait_vm(0);
    b.barrier();

    let is_w0 = b.bind_cond(lane.wave().eq(0));
    b.begin_if(is_w0);
    with_lane0(&mut b, |b| {
        let done_off = b.add_i32(flag_off, 64i32);
        let done_ptr = w.lsa_ptr(b, rank, done_off);
        let done_old = b.atomic_global(AtomicOp::AddU32, done_ptr, 0, 1i32, true).unwrap();
        let done_old = b.read_first_lane(done_old);
        let done_seq = b.add_i32(done_old, 1i32);
        let mt_v = b.bind_i32(ev(m_v).lshr(lg_m));
        let nt_v = b.bind_i32(ev(n_v).lshr(lg_n));
        let total_tiles = b.mul_i32(mt_v, nt_v);
        let all_done = b.cmp(CmpPred::Eq, CmpTy::I32, done_seq, total_tiles);
        b.begin_if(all_done);
        {
            let neg_tt = b.bin(BinOp::SubU32, 0i32, total_tiles);
            b.atomic_global(AtomicOp::AddU32, done_ptr, 0, neg_tt, false);
            b.exec_all();
            let start_off = b.let_(Op::KernargI32 { offset: 144 });
            let w_d = Window::load(b, win_ptr, &abi);
            let (flag_v, flag_ptr) = call_epoch(b, &w_d, rank, flag_off);
            cu_all_to_all_barrier(b, &w_d, rank, ws, start_off, flag_v, tid, true);
            with_lane0(b, |b| {
                local_store_u32(b, flag_ptr, flag_v);
            });
            b.exec_set(1);
        }
        b.end_if();
    });
    b.end_if();
    b.barrier();

    b.finish()
}

/// LDS-staged bf16 epilogue pushing 16-byte system-coherent (`SC0 | SC1` = Plugin POC `push16`)
/// vectors directly into `dst_base` (`dest.recv[rank]` over xGMI P2P).
#[allow(clippy::too_many_arguments)]
fn staged_lds_cu_push_epilogue(
    b: &mut FnBuilder,
    ctx: &mut Ctx,
    mma: &TiledMma,
    epi: &Shared,
    acc: &[VarId],
    lane: &Lane,
    s_lane: &Ix,
    dst_base: ValueId,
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
) {
    let s_sn = ctx.sym("SHARD_N", 128, 1 << 20, ev(shard_n));
    let d = &ctx.dyns;
    let (nm, nn) = ((wave_m / 16) as usize, (wave_n / 16) as usize);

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

    let g_blk = make_layout(tup![wave_n, wave_m], tup![2, s_sn.mul_c(2)]);
    let gofs = rp.offsets(&g_blk, s_lane, &Ix::C(0), d);
    let voff = b.bind_i32(ctx.lower(&gofs[0]) + (ev(wm) * (wave_m as i32) * ev(shard_n) + ev(wn) * (wave_n as i32)) * 2);
    let c_org = {
        let v = b.bind_i32((((ev(by) << lg_m) * ev(shard_n)) + (ev(bx_local) << lg_n)) << 1);
        b.read_first_lane(v)
    };
    let _ = cap_slab_bytes;
    let lane_off = b.bind_i32(ev(c_org) + ev(voff));
    let lane_base = b.ptr_add(dst_base, lane_off);
    let lane_base = b.remote_ptr(lane_base, "mori cu push16 lane dst base");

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
            let dv = b.bind_i32(ctx.lower(&dq));
            let dst_p = b.ptr_add(lane_base, dv);
            let dst_p = b.remote_ptr(dst_p, "mori cu push16 dst");
            // System-coherent 16-byte direct xGMI P2P push (`global_store_dwordx4 ... sc0 sc1`, aux=17 = Plugin POC `push16`!)
            b.store_global_c(dst_p, 0, *v, MemTy::B128, false, CachePolicy::SYSTEM);
        }
    }
}
