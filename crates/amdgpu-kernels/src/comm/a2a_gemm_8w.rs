//! 8-wave (512-thread, 2 waves/SIMD) half-tile ping-pong FP8 PTPC A2A+GEMM (`gfx950` / MI355X).
//!
//! Architecture:
//! - Splits each `256x256` CTA into four `128x128` quadrants (`A0/A1` x `B0/B1`) on a 2-slot
//!   double-buffered LDS ring (`133 KB <= 160 KB`), with `2x4` waves (`wave_m in 0..1`,
//!   `wave_n in 0..3`) each owning a `64x32` sub-tile per quadrant (`32` accumulators = `128` AGPRs).
//! - Half-wave ping-pong (`wave_m == 1` staggered by 1 barrier via a verifier-balanced `if/else`):
//!   while waves `0..3` execute `s_setprio(1)` MFMAs, waves `4..7` stream uncached-window HBM
//!   LDS-DMAs (`2` DMAs per half-tile) and LDS reads, keeping `6` of `8` HBM DMAs in flight
//!   across `s_waitcnt vmcnt(6)` — hiding uncached HBM latency across 2 full K-tiles!
//! - Peak register footprint: `<= 64 VGPR + 192 AGPR = <= 256` registers/wave -> guaranteed
//!   full 8-wave/CU occupancy (2 waves/SIMD) with zero spill.
//! - Includes Block-0 hoisted-handle SDMA remote-signal poster, pure-SALU multiply-shift
//!   rank-rotated K-segments (`send[rank]` first, then `recv[src]`), `wait="tile"` & `wait="segment"`,
//!   and single-kernel inline last-arriver `barrier1`.

use amdgpu_dsl::{
    AtomicOp, BinOp, CmpPred, CmpTy, CompileProfile, DType, Ext, FnBuilder, Function,
    MmaKind, MmaShape, MmaTy, Op, Opnd, ValueId, VarId,
};
use amdgpu_isa::{MmaAtom, DS_READ_B128X2};
use amdgpu_layout::{make_layout, tup, ComposedLayout, IssuePlan, Ix, Swizzle};
use amdgpu_stage::mori_cco::{
    call_epoch, local_load_u32, local_store_u32, signal_load_u32, signal_store_u32,
    spin_reach_u32, with_lane0, with_mask_lo, MoriCcoAbi, SdmaCtx, Window,
};
use amdgpu_tile::dma_plan::{dma_plan, dma_plan_rows_pad, smem_block, Dma};
use amdgpu_tile::{
    ev, make_tiled_copy_a, make_tiled_copy_b, make_tiled_mma, Ctx, Lane, LdsPlan, Shared, SlotIdx,
};

use super::a2a_gemm::WaitMode;

#[derive(Clone, Copy, Debug)]
pub struct A2aGemm8wCfg {
    pub fuse: bool,
    pub wait: WaitMode,
    pub acquire_inv: bool,
    pub inline_bar1: bool,
}

pub fn by_name(name: &str) -> Option<Function> {
    match name {
        "a2a_gemm_fp8_256x256_8w_tile_1k" => Some(build(name, A2aGemm8wCfg { fuse: true, wait: WaitMode::Tile, acquire_inv: false, inline_bar1: true })),
        "a2a_gemm_fp8_256x256_8w_tile_1k_inv" => Some(build(name, A2aGemm8wCfg { fuse: true, wait: WaitMode::Tile, acquire_inv: true, inline_bar1: true })),
        "a2a_gemm_fp8_256x256_8w_seg_1k" => Some(build(name, A2aGemm8wCfg { fuse: true, wait: WaitMode::Segment, acquire_inv: false, inline_bar1: true })),
        "a2a_gemm_fp8_256x256_8w_seg_1k_inv" => Some(build(name, A2aGemm8wCfg { fuse: true, wait: WaitMode::Segment, acquire_inv: true, inline_bar1: true })),
        "a2a_gemm_fp8_256x256_8w_plain" => Some(build(name, A2aGemm8wCfg { fuse: false, wait: WaitMode::Tile, acquire_inv: false, inline_bar1: false })),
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

fn qid_for(b: &mut FnBuilder, idx: ValueId, queues: ValueId) -> ValueId {
    let is1 = b.cmp(CmpPred::Eq, CmpTy::I32, queues, 1i32);
    let qm1 = b.bin(BinOp::SubU32, queues, 1i32);
    let masked = b.let_(Op::AndI32(Opnd::Val(idx), Opnd::Val(qm1)));
    b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(is1), a: Opnd::I32(0), b: Opnd::Val(masked) })
}

fn peer_mask_lo(b: &mut FnBuilder, tid: ValueId, ws: ValueId, rank: ValueId) -> ValueId {
    let lt = b.cmp(CmpPred::Lt, CmpTy::U32, tid, ws);
    let ne = b.cmp(CmpPred::Ne, CmpTy::I32, tid, rank);
    let m0 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(lt), a: Opnd::I32(1), b: Opnd::I32(0) });
    let m1 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(ne), a: Opnd::I32(1), b: Opnd::I32(0) });
    let both = b.let_(Op::AndI32(Opnd::Val(m0), Opnd::Val(m1)));
    let active = b.cmp(CmpPred::Ne, CmpTy::U32, both, 0i32);
    b.ballot(active).0
}

fn declare_abi_and_contract(b: &mut FnBuilder) {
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
    b.arg("k_shard", DType::I32, 92, 4);
    b.arg("slab_bytes", DType::I32, 96, 4);
    b.arg("chunk_bytes", DType::I32, 100, 4);
    b.arg("send_off", DType::I32, 104, 4);
    b.arg("my_recv_slot", DType::I32, 108, 4);
    b.arg("sig_base_off", DType::I32, 112, 4);
    b.arg("recv_rel_off", DType::I32, 116, 4);
    b.arg("epoch_off", DType::I32, 120, 4);
    b.arg("bar_off", DType::I32, 124, 4);

    let (mt, nt, kt) = (Ext::sym("MT"), Ext::sym("NT"), Ext::sym("KT"));
    b.sym_range("MT", 1, 16384 / 256);
    b.sym_range("NT", 1, 24576 / 256);
    b.sym_range("KT", 4, 256);
    let m = mt.clone() * Ext::c(256);
    let n = nt.clone() * Ext::c(256);
    let k = kt.clone() * Ext::c(128);
    b.ka_is(24, m.clone());
    b.ka_is(28, n.clone());
    b.ka_is(32, k.clone());
    b.ka_is(36, kt);
    b.ka_range(76, 2, 8);
    b.grid_is(0, mt * nt);
    b.arg_tensor("ptr_a", Ext::c(2) * m.clone() * k.clone());
    b.arg_tensor("ptr_b", n.clone() * k);
    b.arg_tensor("ptr_c", Ext::c(2) * m.clone() * n.clone());
    b.arg_tensor("ptr_sfa", Ext::c(4) * m);
    b.arg_tensor("ptr_sfb", Ext::c(4) * n);
}

/// Emit 2 MUBUF LDS-DMA loads for one `128x128` half-tile (`A0`, `A1`, `B0`, or `B1`).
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

pub fn build(name: &str, cfg: A2aGemm8wCfg) -> Function {
    let abi = MoriCcoAbi::default();
    let mut b = FnBuilder::new(name, 512);
    // Keep explicit hand-scheduled ping-pong order (`rewait` off -> exact counted `vmcnt(6)` preserved, no scheduler fallback!).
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
    let dev_comm = b.let_(Op::KernargPtr { offset: 56 });
    let win_ptr = b.let_(Op::KernargPtr { offset: 64 });
    let rank = b.let_(Op::KernargI32 { offset: 72 });
    let ws = b.let_(Op::KernargI32 { offset: 76 });
    let queues = b.let_(Op::KernargI32 { offset: 80 });
    let chunks = b.let_(Op::KernargI32 { offset: 84 });
    let mtpc = b.let_(Op::KernargI32 { offset: 88 });
    let k_shard = b.let_(Op::KernargI32 { offset: 92 });
    let slab_bytes = b.let_(Op::KernargI32 { offset: 96 });
    let sig_base_off = b.let_(Op::KernargI32 { offset: 112 });
    let recv_rel_off = b.let_(Op::KernargI32 { offset: 116 });

    let tid = b.let_(Op::WorkitemId);
    let lane = Lane::from_tid(&mut b, tid);
    let t_lin = b.let_(Op::WorkgroupIdX);

    // ---- Block 0 poster (wave 0 lanes 0..P-1 push all `chunks` bands with remote atomic signal) ----
    if cfg.fuse {
        let is_b0 = b.cmp(CmpPred::Eq, CmpTy::I32, t_lin, 0i32);
        let is_w0 = b.bind_cond(lane.wave().eq(0));
        let m0 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(is_b0), a: Opnd::I32(1), b: Opnd::I32(0) });
        let m1 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(is_w0), a: Opnd::I32(1), b: Opnd::I32(0) });
        let mb = b.let_(Op::AndI32(Opnd::Val(m0), Opnd::Val(m1)));
        let mb = b.read_first_lane(mb);
        let do_post = b.cmp(CmpPred::Ne, CmpTy::I32, mb, 0i32);
        b.begin_if(do_post);
        {
            let chunk_bytes = b.let_(Op::KernargI32 { offset: 100 });
            let send_off = b.let_(Op::KernargI32 { offset: 104 });
            let my_recv_slot = b.let_(Op::KernargI32 { offset: 108 });
            let pmask = peer_mask_lo(&mut b, tid, ws, rank);
            if cfg.acquire_inv {
                b.fence_system_release();
            } else {
                b.wait_vm(0);
            }
            with_mask_lo(&mut b, pmask, |b| {
                let w = Window::load(b, win_ptr, &abi);
                let sdma = SdmaCtx::load(b, dev_comm, &abi);
                let qid = qid_for(b, tid, queues);
                let q = sdma.load_queue(b, tid, qid);
                let rsig = sdma.remote_signal_slot(b, tid, qid);
                let src_base = w.lsa_ptr_indexed(b, rank, send_off, tid, slab_bytes);
                let dst_base = w.lsa_ptr(b, tid, my_recv_slot);
                sdma.put_chunks_sole_producer(b, &q, rsig, dst_base, src_base, chunk_bytes, chunks);
            });
        }
        b.end_if();
    }

    // ---- Band-major + intra-chunk XCD column-major tile mapping ----
    // When `inline_bar1` is enabled, `sdma.quiet_queue()` runs on the LAST-arriving CTA (`is_last`, where all
    // chunks already retired long ago), so Block 0 takes `tile = 0` (Chunk 0) instead of stalling CU 0 on the
    // last chunk! Intra-chunk XCD column-major swizzle keeps each 2 MB `B` panel resident in per-XCD 4 MB L2.
    let mt = b.bind_i32(ev(m_v).lshr(8));
    let nt = b.bind_i32(ev(n_v).lshr(8));
    let tiles = b.bind_i32(ev(mt) * ev(nt));
    let tile = if cfg.fuse && !cfg.inline_bar1 {
        let is0 = b.cmp(CmpPred::Eq, CmpTy::I32, t_lin, 0i32);
        let tm1 = b.bind_i32(ev(tiles) - 1);
        let dm1 = b.bind_i32(ev(t_lin) - 1);
        b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(is0), a: Opnd::Val(tm1), b: Opnd::Val(dm1) })
    } else {
        t_lin
    };
    let tpc = b.bind_i32(ev(mtpc) * ev(nt));
    let chunk_raw = udiv_small(&mut b, tile, tpc);
    let rem = b.bind_i32(ev(tile) - ev(chunk_raw) * ev(tpc));
    let xcd = b.bind_i32(ev(rem) & 7);
    let slot = b.bind_i32(ev(rem).lshr(3));
    let q8 = b.bind_i32(ev(tpc).lshr(3));
    let r8 = b.bind_i32(ev(tpc) & 7);
    let min_xr = b.bind_i32(ev(xcd).min(ev(r8)));
    let swiz = b.bind_i32(ev(xcd) * ev(q8) + ev(min_xr) + ev(slot));
    let bx_raw = udiv_small(&mut b, swiz, mtpc);
    let local_m = b.bind_i32(ev(swiz) - ev(bx_raw) * ev(mtpc));
    let by_raw = b.bind_i32(ev(chunk_raw) * ev(mtpc) + ev(local_m));
    let by = { let v = b.bind_i32(ev(by_raw).max(0).min(ev(mt) - 1)); b.read_first_lane(v) };
    let bx = { let v = b.bind_i32(ev(bx_raw).max(0).min(ev(nt) - 1)); b.read_first_lane(v) };
    let chunk = b.read_first_lane(chunk_raw);

    // Pre-resolved pointers for in-loop waiting (`wait="tile"` waits all P-1 peers ONCE at `seg == 1`
    // so `seg == 0` computes local `send[rank]` immediately at t=0; `wait="segment"` waits per peer at each segment).
    let inloop_wait = cfg.fuse.then(|| {
        let w_pre = Window::load(&mut b, win_ptr, &abi);
        let sdma_pre = SdmaCtx::load(&mut b, dev_comm, &abi);
        let my_qid = qid_for(&mut b, rank, queues);
        let sb_base = w_pre.lsa_ptr(&mut b, rank, sig_base_off);
        let sb_lo = { let x = b.ptr_lo(sb_base); b.read_first_lane(x) };
        let sb_hi = { let x = b.ptr_hi(sb_base); b.read_first_lane(x) };
        let sb_cat = b.ptr_cat(sb_lo, sb_hi);
        let sb_base_s = b.remote_ptr(sb_cat, "mori a2a_gemm 8w pre sb");
        let sig_lo = { let x = b.ptr_lo(sdma_pre.signal_buf); b.read_first_lane(x) };
        let sig_hi = { let x = b.ptr_hi(sdma_pre.signal_buf); b.read_first_lane(x) };
        let sig_cat = b.ptr_cat(sig_lo, sig_hi);
        let sig_buf_s = b.remote_ptr(sig_cat, "mori a2a_gemm 8w pre sig");
        let num_q_s = b.read_first_lane(sdma_pre.num_queue);
        let my_qid_s = b.read_first_lane(my_qid);
        let lid_v = b.bind_i32(lane.lane());
        let pmask = peer_mask_lo(&mut b, lid_v, ws, rank);
        (sb_base_s, sig_buf_s, num_q_s, my_qid_s, pmask)
    });

    // ---- 2x4 wave organization: wave_m in 0..1 (half-wave ping-pong group!), wave_n in 0..3 ----
    let wm = b.bind_i32(lane.wave().lshr(2));
    let wn = b.bind_i32(lane.wave() & 3);

    let mut ctx = Ctx::new();
    let s_lane = ctx.sym("lane", 0, 63, lane.lane());
    let s_tid = ctx.sym("tid", 0, 511, ev(tid));
    let s_ks = ctx.sym("K_SHARD", 128, 1 << 20, ev(k_shard));
    let s_k = ctx.sym("K", 128, 1 << 20, ev(k_v));
    let _s_n = ctx.sym("N", 256, 1 << 20, ev(n_v));
    let s_wm = ctx.sym("wm", 0, 1, ev(wm));
    let s_wn = ctx.sym("wn", 0, 3, ev(wn));

    let mma = make_tiled_mma(MmaAtom::mfma_scale_16x16x128_f8(), true);
    let copy_a = make_tiled_copy_a(DS_READ_B128X2, &mma);
    let copy_b = make_tiled_copy_b(DS_READ_B128X2, &mma);

    // ---- 4 half-tile 2-slot LDS rings (`133 KB <= 160 KB`; epilogue uses register-only `permlane16_swap + ds_bpermute`!) ----
    let mut lds = LdsPlan::new();
    let a_half_bytes = 128 / 8 * 1056; // 16,896 B
    let b_half_bytes = 128 * 128;      // 16,384 B
    let a0_s = lds.ring("A0", a_half_bytes, 2, amdgpu_tile::Layout::Linear);
    let a1_s = lds.ring("A1", a_half_bytes, 2, amdgpu_tile::Layout::Linear);
    let b0_s = lds.ring("B0", b_half_bytes, 2, amdgpu_tile::Layout::Linear);
    let b1_s = lds.ring("B1", b_half_bytes, 2, amdgpu_tile::Layout::Linear);
    lds.commit(&mut b);

    // ---- Half-tile DMA plans (2 DMAs per wave per half-tile!) ----
    let a_half_glob = make_layout(tup![128, 128], tup![s_ks.clone(), 1]);
    let b_half_glob = make_layout(tup![tup![16, 8], tup![16, 8]], tup![tup![16, s_k.mul_c(16)], tup![1, 256]]);
    let a_dma = dma_plan_rows_pad(&mut b, &ctx, &s_tid, 128, &a_half_glob, 8192, 8);
    let b_dma = dma_plan(&mut b, &ctx, &s_tid, 128, &b_half_glob, 8192, 8);
    let a_wave = b.bind_i32(lane.wave() * (a_half_bytes / 8) as i32);
    let b_wave = b.bind_i32(lane.wave() * (b_half_bytes / 8) as i32);

    // ---- LDS read partitions (each wave reads 4 A-blocks = 64 rows, 2 B-blocks = 32 cols per half-tile!) ----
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

    // ---- Buffer descriptors & scalar origins ----
    let rsrc_a = { let n = b.bind_i32((ev(m_v) * ev(k_v)) << 1); let n = b.read_first_lane(n); b.buffer_desc_dyn(ptr_a, n) };
    let rsrc_b = { let n = b.bind_i32(ev(n_v) * ev(k_v)); let n = b.read_first_lane(n); b.buffer_desc_dyn(ptr_b, n) };
    let rsrc_sfa = { let n = b.bind_i32(ev(m_v) << 2); let n = b.read_first_lane(n); b.buffer_desc_dyn(ptr_sfa, n) };
    let rsrc_sfb = { let n = b.bind_i32(ev(n_v) << 2); let n = b.read_first_lane(n); b.buffer_desc_dyn(ptr_sfb, n) };

    let a0_org = { let v = b.bind_i32((ev(by) << 8) * ev(k_shard)); b.read_first_lane(v) };
    let a1_org = { let v = b.bind_i32(((ev(by) << 8) + 128) * ev(k_shard)); b.read_first_lane(v) };
    let b0_org = { let v = b.bind_i32((ev(bx) << 8) * ev(k_v)); b.read_first_lane(v) };
    let b1_org = { let v = b.bind_i32(((ev(bx) << 8) + 128) * ev(k_v)); b.read_first_lane(v) };

    let ks_tiles = b.bind_i32(ev(k_shard).lshr(7));
    let ks_magic = {
        let num = b.bind_i32(ev(ks_tiles) + 65535);
        let q = udiv_small(&mut b, num, ks_tiles);
        b.read_first_lane(q)
    };

    let send_p = b.mul_i32(rank, slab_bytes);

    let tile_offs = |b: &mut FnBuilder, kt: Opnd| -> (ValueId, ValueId, ValueId, ValueId, ValueId) {
        let t_v = b.add_i32(kt, 0i32);
        let seg = b.bind_i32((ev(t_v) * ev(ks_magic)).lshr(16));
        let in_seg_t = b.bind_i32(ev(t_v) - ev(seg) * ev(ks_tiles));
        let in_seg = b.bind_i32(ev(in_seg_t) << 7);
        let src_sum = b.bind_i32(ev(rank) + ev(seg));
        let src = b.bind_i32(ev(src_sum) - ev(src_sum).ge(ev(ws)).select_i32(ev(ws), 0));
        let recv_p = b.bind_i32(ev(recv_rel_off) + ev(src) * ev(slab_bytes));
        let a_seg = b.bind_i32(ev(seg).eq(0).select_i32(ev(send_p), ev(recv_p)));
        let a_off = { let v = b.bind_i32(ev(a_seg) + ev(in_seg)); b.read_first_lane(v) };
        let b_off = { let v = b.bind_i32((ev(src) * ev(k_shard) + ev(in_seg)) << 4); b.read_first_lane(v) };
        (a_off, b_off, seg, in_seg_t, src)
    };

    let maybe_wait_seg = |b: &mut FnBuilder, seg: ValueId, in_seg_t: ValueId, src: ValueId| {
        if let Some((sb_base_s, sig_buf_s, num_q_s, my_qid_s, pmask)) = inloop_wait {
            let is_start = b.cmp(CmpPred::Eq, CmpTy::I32, in_seg_t, 0i32);
            let is_target_seg = if cfg.wait == WaitMode::Tile {
                b.cmp(CmpPred::Eq, CmpTy::I32, seg, 1i32)
            } else {
                b.cmp(CmpPred::Ne, CmpTy::I32, seg, 0i32)
            };
            let m0 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(is_start), a: Opnd::I32(1), b: Opnd::I32(0) });
            let m1 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(is_target_seg), a: Opnd::I32(1), b: Opnd::I32(0) });
            let m = b.let_(Op::AndI32(Opnd::Val(m0), Opnd::Val(m1)));
            let m = b.read_first_lane(m);
            let do_wait = b.cmp(CmpPred::Ne, CmpTy::I32, m, 0i32);
            b.begin_if(do_wait);
            {
                if cfg.wait == WaitMode::Tile {
                    with_mask_lo(b, pmask, |b| {
                        let lid = b.bind_i32(lane.lane());
                        let l4 = b.shl_i32(lid, 2);
                        let sb_a = b.ptr_add(sb_base_s, l4);
                        let sb_ptr = b.remote_ptr(sb_a, "mori a2a_gemm 8w tile1 sb");
                        let base_cnt = local_load_u32(b, sb_ptr);
                        let tgt = b.bind_i32(ev(base_cnt) + ev(chunk) + 1);
                        let sig_off = b.bind_i32((ev(lid) * ev(num_q_s) + ev(my_qid_s)) << 3);
                        let sig_a = b.ptr_add(sig_buf_s, sig_off);
                        let sig_ptr = b.remote_ptr(sig_a, "mori a2a_gemm 8w tile1 sig");
                        spin_reach_u32(b, sig_ptr, tgt);
                    });
                    if cfg.acquire_inv {
                        with_lane0(b, |b| {
                            b.fence_system_acquire();
                        });
                    }
                } else {
                    let src_u = b.read_first_lane(src);
                    with_lane0(b, |b| {
                        let s4 = b.shl_i32(src_u, 2);
                        let sb_a = b.ptr_add(sb_base_s, s4);
                        let sb_ptr = b.remote_ptr(sb_a, "mori a2a_gemm 8w seg sb");
                        let base_cnt = local_load_u32(b, sb_ptr);
                        let tgt = b.bind_i32(ev(base_cnt) + ev(chunk) + 1);
                        let sig_off = b.bind_i32((ev(src_u) * ev(num_q_s) + ev(my_qid_s)) << 3);
                        let sig_a = b.ptr_add(sig_buf_s, sig_off);
                        let sig_ptr = b.remote_ptr(sig_a, "mori a2a_gemm 8w seg sig");
                        spin_reach_u32(b, sig_ptr, tgt);
                        if cfg.acquire_inv {
                            b.fence_system_acquire();
                        }
                    });
                }
            }
            b.end_if();
        }
    };

    let zero4 = b.frag_zero(DType::Frag4);
    let kind = MmaKind { shape: MmaShape::M16N16K128, a: MmaTy::Fp8, b: MmaTy::Fp8, scaled: false };

    // 32 accumulators (c00[8], c01[8], c10[8], c11[8]), all pinned in AGPRs (128 AGPRs)!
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

    // True 4-phase half-wave ping-pong (4 barriers/tile, unscaled 8B `v_mfma_f32_16x16x128_f8f6f4`,
    // `40 VGPR + 192 AGPR = 232 <= 256` -> full 8 waves/CU, uncached `A0` staged FIRST in Phase C!):
    //   Phase A (Mem):  ds_read(B0, A0, B1 of cur) + stage A1(k+1 into next) + wait_lds(0) + barrier
    //   Phase B (Comp): s_setprio(1); 16 MFMAs (c00 + c01); s_setprio(0); barrier
    //   Phase C (Mem):  ds_read(A1 of cur) + advance(k+2) + [optional seg/tile1 wait] + stage A0, B0, B1(k+2 into cur) + wait_vm(6) + wait_lds(0) + barrier
    //   Phase D (Comp): s_setprio(1); 16 MFMAs (c10 + c11); s_setprio(0); barrier
    let emit_pingpong_body = |b: &mut FnBuilder, is_late_half: bool| {
        let s0 = SlotIdx::new(0, 0);
        let s1 = SlotIdx::new(1, 1);

        // Prologue: stage tile 0 (A0, A1, B0, B1) into slot 0, then tile 1 (B0, A0, B1) into slot 1.
        let (a_off0, b_off0, _, _, _) = tile_offs(b, Opnd::I32(0));
        let g_b0_0 = b.add_i32(b0_org, b_off0);
        let g_a0_0 = b.add_i32(a0_org, a_off0);
        let g_b1_0 = b.add_i32(b1_org, b_off0);
        let g_a1_0 = b.add_i32(a1_org, a_off0);
        stage_half(b, &b0_s, &b_dma, rsrc_b, b_wave, g_b0_0, &s0);
        stage_half(b, &a0_s, &a_dma, rsrc_a, a_wave, g_a0_0, &s0);
        stage_half(b, &b1_s, &b_dma, rsrc_b, b_wave, g_b1_0, &s0);
        stage_half(b, &a1_s, &a_dma, rsrc_a, a_wave, g_a1_0, &s0);

        let (a_off1, b_off1, seg1, ins1, src1) = tile_offs(b, Opnd::I32(1));
        let g_b0_1 = b.add_i32(b0_org, b_off1);
        stage_half(b, &b0_s, &b_dma, rsrc_b, b_wave, g_b0_1, &s1);
        maybe_wait_seg(b, seg1, ins1, src1);
        let g_a0_1 = b.add_i32(a0_org, a_off1);
        let g_b1_1 = b.add_i32(b1_org, b_off1);
        stage_half(b, &a0_s, &a_dma, rsrc_a, a_wave, g_a0_1, &s1);
        stage_half(b, &b1_s, &b_dma, rsrc_b, b_wave, g_b1_1, &s1);
        // Retire all 8 DMAs of tile 0 while keeping tile 1's 6 DMAs (B0+A0+B1) in flight!
        b.wait_vm(6);
        b.barrier();

        if is_late_half {
            b.barrier(); // Half-wave ping-pong skew: waves 4..7 trail waves 0..3 by 1 barrier (Memory <-> Compute)!
        }

        // ---- Main loop: 2-tile unrolled (static slot 0 then slot 1), `k = 0, 2, ..., kb - 4` ----
        let k_limit = b.bind_i32(ev(kb_v) - 2);
        let vs = b.begin_loop(&[
            (DType::I32, Opnd::I32(0)),
            (DType::I32, Opnd::Val(a_off1)),
            (DType::I32, Opnd::Val(b_off1)),
            (DType::I32, Opnd::Val(ins1)),
            (DType::I32, Opnd::Val(seg1)),
        ]);
        let (vk, v_aoff, v_boff, v_ins, v_seg) = (vs[0], vs[1], vs[2], vs[3], vs[4]);
        let done_main = b.cmp(CmpPred::Ge, CmpTy::I32, Opnd::Var(vk), k_limit);
        b.break_if(done_main);

        for half_idx in 0..2i32 {
            let k_cur = b.add_i32(Opnd::Var(vk), half_idx);
            let k_p1 = b.add_i32(Opnd::Var(vk), half_idx + 1);
            let k_p2 = b.add_i32(Opnd::Var(vk), half_idx + 2);
            let cur_rd = SlotIdx::new(half_idx, k_cur);
            let nxt_wr = SlotIdx::new(1 - half_idx, k_p1);
            let cur_wr = SlotIdx::new(half_idx, k_p2);

            // Phase A (Memory only): read B0, A0, B1 from `cur`; stage A1(k+1) into `next`!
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

            // Phase B (Compute only — 16 back-to-back unscaled MFMAs: c00 + c01!)
            emit_16mfma(b, &acc[0..8], &acc[8..16], &a0_f, &b0_f, &b1_f);
            b.barrier();

            // Phase C (Memory only): read A1(cur); advance (a_off, b_off) -> k+2;
            // stage uncached A0(k+2) FIRST, then L2-cached B0+B1(k+2); wait_vm(6) retires tile k+1!
            let a1_p = a1_rd.at(b, &a1_s.at(&cur_rd));
            let a1_f: Vec<ValueId> = (0..4).map(|i| { let v = a1_p.read(b, i); b.agpr(v) }).collect();

            let ins_n = b.add_i32(Opnd::Var(v_ins), 1i32);
            let aoff_n = b.add_i32(Opnd::Var(v_aoff), 128i32);
            let boff_n = b.add_i32(Opnd::Var(v_boff), 2048i32);
            b.set_var(v_ins, ins_n);
            b.set_var(v_aoff, aoff_n);
            b.set_var(v_boff, boff_n);
            let at_boundary = b.bind_cond(amdgpu_dsl::varx(v_ins).ge(ev(ks_tiles)));
            b.begin_if(at_boundary);
            {
                b.set_var(v_ins, Opnd::I32(0));
                let seg_n = b.add_i32(Opnd::Var(v_seg), 1i32);
                b.set_var(v_seg, seg_n);
                let src_sum = b.bind_i32(ev(rank) + amdgpu_dsl::varx(v_seg));
                let src = b.bind_i32(ev(src_sum) - ev(src_sum).ge(ev(ws)).select_i32(ev(ws), 0));
                let new_a = { let v = b.bind_i32(ev(recv_rel_off) + ev(src) * ev(slab_bytes)); b.read_first_lane(v) };
                let new_b = { let v = b.bind_i32((ev(src) * ev(k_shard)) << 4); b.read_first_lane(v) };
                b.set_var(v_aoff, new_a);
                b.set_var(v_boff, new_b);
                if let Some((sb_base_s, sig_buf_s, num_q_s, my_qid_s, pmask)) = inloop_wait {
                    if cfg.wait == WaitMode::Tile {
                        let is_s1 = b.cmp(CmpPred::Eq, CmpTy::I32, Opnd::Var(v_seg), 1i32);
                        b.begin_if(is_s1);
                        {
                            with_mask_lo(b, pmask, |b| {
                                let lid = b.bind_i32(lane.lane());
                                let l4 = b.shl_i32(lid, 2);
                                let sb_a = b.ptr_add(sb_base_s, l4);
                                let sb_ptr = b.remote_ptr(sb_a, "mori a2a_gemm 8w tile1 sb");
                                let base_cnt = local_load_u32(b, sb_ptr);
                                let tgt = b.bind_i32(ev(base_cnt) + ev(chunk) + 1);
                                let sig_off = b.bind_i32((ev(lid) * ev(num_q_s) + ev(my_qid_s)) << 3);
                                let sig_a = b.ptr_add(sig_buf_s, sig_off);
                                let sig_ptr = b.remote_ptr(sig_a, "mori a2a_gemm 8w tile1 sig");
                                spin_reach_u32(b, sig_ptr, tgt);
                            });
                            if cfg.acquire_inv {
                                with_lane0(b, |b| {
                                    b.fence_system_acquire();
                                });
                            }
                        }
                        b.end_if();
                    } else {
                        let src_u = b.read_first_lane(src);
                        with_lane0(b, |b| {
                            let s4 = b.shl_i32(src_u, 2);
                            let sb_a = b.ptr_add(sb_base_s, s4);
                            let sb_ptr = b.remote_ptr(sb_a, "mori a2a_gemm 8w seg sb");
                            let base_cnt = local_load_u32(b, sb_ptr);
                            let tgt = b.bind_i32(ev(base_cnt) + ev(chunk) + 1);
                            let sig_off = b.bind_i32((ev(src_u) * ev(num_q_s) + ev(my_qid_s)) << 3);
                            let sig_a = b.ptr_add(sig_buf_s, sig_off);
                            let sig_ptr = b.remote_ptr(sig_a, "mori a2a_gemm 8w seg sig");
                            spin_reach_u32(b, sig_ptr, tgt);
                            if cfg.acquire_inv {
                                b.fence_system_acquire();
                            }
                        });
                    }
                }
            }
            b.end_if();

            let g_b0_p2 = b.add_i32(b0_org, Opnd::Var(v_boff));
            let g_a0_p2 = b.add_i32(a0_org, Opnd::Var(v_aoff));
            let g_b1_p2 = b.add_i32(b1_org, Opnd::Var(v_boff));
            stage_half(b, &b0_s, &b_dma, rsrc_b, b_wave, g_b0_p2, &cur_wr);
            stage_half(b, &a0_s, &a_dma, rsrc_a, a_wave, g_a0_p2, &cur_wr);
            stage_half(b, &b1_s, &b_dma, rsrc_b, b_wave, g_b1_p2, &cur_wr);
            b.wait_vm(6);
            b.wait_lds(0);
            b.barrier();

            // Phase D (Compute only — 16 back-to-back unscaled MFMAs: c10 + c11!)
            emit_16mfma(b, &acc[16..24], &acc[24..32], &a1_f, &b0_f, &b1_f);
            b.barrier();
        }

        let knxt = b.add_i32(Opnd::Var(vk), 2i32);
        b.set_var(vk, knxt);
        b.end_loop();

        // ---- Peeled tail: tile `kb - 2` (slot 0, version `vk`) and tile `kb - 1` (slot 1, version `vk + 1`) ----
        let k_m1 = b.add_i32(Opnd::Var(vk), 1i32);
        let s_m2 = SlotIdx::new(0, Opnd::Var(vk));
        let s_m1 = SlotIdx::new(1, k_m1);
        // Tile `kb - 2` (in slot 0): stage A1(kb - 1) into slot 1, drain remaining loads at Phase C.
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
        // Tile `kb - 1` (in slot 1): final 32 MFMAs.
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
            b.barrier(); // Close half-wave skew: waves 0..3 match waves 4..7's barrier count!
        }
    };

    // Balanced wave-group if/else: BOTH arms execute the exact same number of barriers!
    let is_late = b.bind_cond(ev(wm).eq(1));
    b.begin_if(is_late);
    emit_pingpong_body(&mut b, true);
    b.else_();
    emit_pingpong_body(&mut b, false);
    b.end_if();

    // ---- Register-only `permlane16_swap` + `ds_bpermute` coalesced `buffer_store_b128` epilogue ----
    let d = &ctx.dyns;
    let c_idx = IssuePlan::new(mma.c_tv(), 4).offsets(&make_layout(tup![16, 16], tup![1024, 1]), &s_lane, &Ix::C(0), d);
    let co = b.bind_i32(ctx.lower(&c_idx[0]));
    let row0 = b.bind_i32((ev(by) << 8) + ev(wm) * 64 + ev(co).lshr(10));
    let col0 = b.bind_i32((ev(bx) << 8) + ev(wn) * 32 + (ev(co) & 1023));
    let va0 = b.bind_i32(ev(row0) << 2);
    let va1 = b.bind_i32((ev(row0) + 128) << 2);
    let vb0 = b.bind_i32(ev(col0) << 2);
    let vb1 = b.bind_i32((ev(col0) + 128) << 2);

    let q_lane = b.bind_i32(lane.lane() & 3);
    let src_grp = b.bind_i32(((ev(q_lane) & 1) << 1) | ev(q_lane).lshr(1));
    let bperm_addr = b.bind_i32(((ev(src_grp) << 4) | lane.lane().lshr(2)) << 2);
    let out_row_base = b.bind_i32((ev(by) << 8) + ev(wm) * 64 + lane.lane().lshr(2));
    let out_col_base = b.bind_i32((ev(bx) << 8) + ev(wn) * 32 + (ev(q_lane) << 3));
    let voff_c = b.bind_i32((ev(out_row_base) * ev(n_v) + ev(out_col_base)) << 1);
    let rsrc_c = { let nr = b.bind_i32((ev(m_v) * ev(n_v)) << 1); let nr = b.read_first_lane(nr); b.buffer_desc_dyn(ptr_c, nr) };

    // Batch all 4 rows' `ds_bpermute` per quadrant -> only 4 `wait_lds(0)` total in the entire epilogue!
    let emit_quad = |b: &mut FnBuilder, q_acc: &[VarId], q_sa: &[ValueId], q_sb: &[ValueId], r_off: i32, c_off: i32| {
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
                let v = b.bind_i32(((r_off + 16 * (i as i32)) * ev(n_v) + c_off) << 1);
                b.read_first_lane(v)
            };
            b.buffer_store_b128(rsrc_c, voff_c, so_row, 0, f4);
        }
    };

    let sa0: Vec<ValueId> = (0..4).map(|i| b.buffer_load_f32(rsrc_sfa, va0, 0i32, (64 * i) as u32)).collect();
    let sa1: Vec<ValueId> = (0..4).map(|i| b.buffer_load_f32(rsrc_sfa, va1, 0i32, (64 * i) as u32)).collect();
    let sb0: Vec<ValueId> = (0..2).map(|j| b.buffer_load_b128(rsrc_sfb, vb0, 0i32, (64 * j) as u32)).collect();
    let sb1: Vec<ValueId> = (0..2).map(|j| b.buffer_load_b128(rsrc_sfb, vb1, 0i32, (64 * j) as u32)).collect();
    b.wait_vm(0);
    emit_quad(&mut b, &acc[0..8], &sa0, &sb0, 0, 0);
    emit_quad(&mut b, &acc[8..16], &sa0, &sb1, 0, 128);
    emit_quad(&mut b, &acc[16..24], &sa1, &sb0, 128, 0);
    emit_quad(&mut b, &acc[24..32], &sa1, &sb1, 128, 128);

    // ---- Overlapped Block-(tiles-1) SDMA drain + single-kernel last-arriver inline `barrier1` ----
    // Block 0 posted SDMA and executed `tile = 0` (Chunk 0, zero CU-0 stall!).
    // Block `tiles - 1` executed the last chunk and drains outgoing SDMA queues in parallel with other CTAs
    // (before incrementing `ctr_ptr`), keeping `is_last`'s `barrier1` completely free of `quiet_queue` latency!
    if cfg.fuse {
        let drain_blk = if cfg.inline_bar1 { b.bind_i32(ev(tiles) - 1) } else { b.c_i32(0) };
        let is_drain_b = b.cmp(CmpPred::Eq, CmpTy::I32, t_lin, drain_blk);
        let is_w0 = b.bind_cond(lane.wave().eq(0));
        let m0 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(is_drain_b), a: Opnd::I32(1), b: Opnd::I32(0) });
        let m1 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(is_w0), a: Opnd::I32(1), b: Opnd::I32(0) });
        let mb = b.let_(Op::AndI32(Opnd::Val(m0), Opnd::Val(m1)));
        let mb = b.read_first_lane(mb);
        let do_drain = b.cmp(CmpPred::Ne, CmpTy::I32, mb, 0i32);
        b.begin_if(do_drain);
        {
            let pmask = peer_mask_lo(&mut b, tid, ws, rank);
            with_mask_lo(&mut b, pmask, |b| {
                let sdma = SdmaCtx::load(b, dev_comm, &abi);
                let qid = qid_for(b, tid, queues);
                sdma.quiet_queue(b, tid, qid);
            });
        }
        b.end_if();

        if cfg.inline_bar1 {
            let is_w0_b = b.bind_cond(lane.wave().eq(0));
            b.begin_if(is_w0_b);
            {
                let epoch_off = b.let_(Op::KernargI32 { offset: 120 });
                let bar_off = b.let_(Op::KernargI32 { offset: 124 });
                let w_b = Window::load(&mut b, win_ptr, &abi);
                let ctr_off = b.add_i32(bar_off, 64i32);
                let ctr_ptr = w_b.lsa_ptr(&mut b, rank, ctr_off);
                let mut old_val = 0u32;
                with_lane0(&mut b, |b| {
                    let o = b.atomic_global(AtomicOp::AddU32, ctr_ptr, 0, 1i32, true).unwrap();
                    old_val = o;
                });
                let old_u = { let u = b.read_first_lane(old_val); b.bitcast_i32(u) };
                let seq = b.add_i32(old_u, 1i32);
                let is_last = b.cmp(CmpPred::Eq, CmpTy::I32, seq, tiles);
                b.begin_if(is_last);
                {
                    with_lane0(&mut b, |b| {
                        let neg_t = b.bin(BinOp::SubU32, 0i32, tiles);
                        b.atomic_global(AtomicOp::AddU32, ctr_ptr, 0, neg_t, false);
                    });
                    let sdma_b = SdmaCtx::load(&mut b, dev_comm, &abi);
                    let (ep, ep_ptr) = call_epoch(&mut b, &w_b, rank, epoch_off);
                    let pmask = peer_mask_lo(&mut b, tid, ws, rank);
                    let my_qid = qid_for(&mut b, rank, queues);
                    let bar1_off = b.add_i32(bar_off, 32i32);
                    with_mask_lo(&mut b, pmask, |b| {
                        let slot = sdma_b.signal_slot(b, tid, my_qid);
                        let now = signal_load_u32(b, slot);
                        let sb_b = w_b.lsa_ptr(b, rank, sig_base_off);
                        let t4 = b.shl_i32(tid, 2);
                        let dst = b.ptr_add(sb_b, t4);
                        let dst = b.remote_ptr(dst, "mori inline bar1 sig_base");
                        local_store_u32(b, dst, now);
                    });
                    b.wait_vm(0);
                    with_mask_lo(&mut b, pmask, |b| {
                        let r4 = b.shl_i32(rank, 2);
                        let pb = w_b.lsa_ptr(b, tid, bar1_off);
                        let ps = b.ptr_add(pb, r4);
                        let ps = b.remote_ptr(ps, "mori inline bar1 store");
                        signal_store_u32(b, ps, ep);
                        let t4 = b.shl_i32(tid, 2);
                        let sb = w_b.lsa_ptr(b, rank, bar1_off);
                        let ss = b.ptr_add(sb, t4);
                        let ss = b.remote_ptr(ss, "mori inline bar1 wait");
                        spin_reach_u32(b, ss, ep);
                    });
                    with_lane0(&mut b, |b| {
                        local_store_u32(b, ep_ptr, ep);
                    });
                }
                b.end_if();
            }
            b.end_if();
        }
    }

    b.finish()
}
