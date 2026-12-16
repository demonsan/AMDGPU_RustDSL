//! Native MI450 (`gfx1250`, wave32) intranode Mori CCO communication & fused TDM+WMMA GEMM+Comm kernels.
//!
//! ## Standalone Intranode Communication (all `gfx1250` wave32, zero LLVM/FlyDSL dependency)
//! - **`mori_g1250_lsa_barrier`**: lightweight 1-CTA cross-GPU LSA xGMI barrier (`cu_all_to_all_barrier_w`).
//! - **`mori_g1250_a2a_cu`**: multi-CTA CU xGMI P2P All-to-All (`global_load_b128 ... th:TH_LOAD_NT` ->
//!   `global_store_b128 ... scope:SCOPE_SYS`) + last-CTA LSA barrier (works with `MORI_ENABLE_SDMA=0`).
//! - **`mori_g1250_a2a_sdma`**: single-CTA hardware SDMA All-to-All using `gfx1250` `CCO_SDMA_SCOPE_FIELDS`
//!   packets (`COPY_LINEAR` `npd=1, scope=SYS` + `ATOMIC_ADD64` `scope=SYS`) + WAR credit + `quiet_queue`.
//! - **`mori_g1250_ag_cu`**: multi-CTA CU xGMI P2P All-Gather (`local.src` -> `peer.dst[rank]`) + last-CTA barrier.
//! - **`mori_g1250_ag_sdma_start` / `mori_g1250_ag_sdma_wait`**: split-phase hardware SDMA All-Gather
//!   (matching Mori `SdmaAllGatherOp`'s overlap contract: compute queued between `start` and `wait` keeps all 256 CUs).
//! - **`mori_g1250_ar_bf16_1shot`**: 1-shot LSA xGMI BF16 All-Reduce (`B128` `8x bf16` pull -> FP32 sum -> BF16) +
//!   last-CTA barrier (low-latency for small/medium payloads).
//! - **`mori_g1250_ar_bf16_2stage`**: single-kernel fused Reduce-Scatter + Broadcast All-Reduce: rank `r` reduces
//!   shard `r` across all `P` peers and pushes each reduced `B128` directly to all `P` peers' `out[shard_r]`
//!   (`2(P-1)/P` optimal xGMI traffic, zero intermediate staging, zero mid-kernel barrier!).
//!
//! ## Fused Compute-Communication Kernels (`amdgpu_stage::gemm::tdm_mx::build_mx_gemm_comm`)
//! - **`gemm_a2a_{mxfp8,bf16}_g1250_{128x128w4,256x256w4}_cu_1k`**: zero-copy fused TDM+WMMA GEMM + Column-Sharded A2A.
//! - **`gemm_ag_{mxfp8,bf16}_g1250_128x128w4_cu_1k`**: zero-copy fused TDM+WMMA GEMM + All-Gather.
//! - **`gemm_ar_{mxfp8,bf16}_g1250_128x128w4_1k`**: zero-copy fused TDM+WMMA GEMM + symmetric LSA partial + inline barrier.

use amdgpu_dsl::{
    AtomicOp, BinOp, CachePolicy, CmpPred, CmpTy, DType, FnBuilder, Function, MemTy, Op, Opnd,
    ValueId,
};
use amdgpu_stage::gemm::tdm_mx::{
    build_mx_gemm_comm, G1250CommEpi, MxGemmCfg, MxGemmKind, MxTile,
};
use amdgpu_stage::mori_cco::{
    call_epoch, cu_all_to_all_barrier_w, cu_copy_b128, local_store_u32, post_credit,
    spin_until_u64_w, wait_credit_w, with_lane0, with_mask_lo, MoriCcoAbi, SdmaCtx, SdmaPktCfg,
    Window, U64,
};
use amdgpu_tile::ev;
use amdgpu_tile::prims::bf16x8_to_f32;

pub fn by_name(name: &str) -> Option<Function> {
    match name {
        // Standalone intranode comm (gfx1250 wave32)
        "mori_g1250_lsa_barrier" => Some(build_lsa_barrier(name)),
        "mori_g1250_a2a_cu" => Some(build_a2a_cu(name)),
        "mori_g1250_a2a_sdma" => Some(build_a2a_sdma(name)),
        "mori_g1250_ag_cu" => Some(build_ag_cu(name)),
        "mori_g1250_ag_sdma_start" => Some(build_ag_sdma_start(name)),
        "mori_g1250_ag_sdma_wait" => Some(build_ag_sdma_wait(name)),
        "mori_g1250_ar_bf16_1shot" => Some(build_ar_bf16_1shot(name)),
        "mori_g1250_ar_bf16_2stage" => Some(build_ar_bf16_2stage(name)),

        // Fused MI450 TDM+WMMA GEMM + Comm (zero-copy epilogue -> peer LSA xGMI + inline barrier)
        "gemm_a2a_mxfp8_g1250_128x128w4_cu_1k" => Some(build_mx_gemm_comm(
            name,
            MxGemmCfg::new(MxGemmKind::MxFp8, MxTile::T128X128W4),
            G1250CommEpi::A2aCu,
        )),
        "gemm_a2a_mxfp8_g1250_256x256w4_cu_1k" => Some(build_mx_gemm_comm(
            name,
            MxGemmCfg::new(MxGemmKind::MxFp8, MxTile::T256X256W4),
            G1250CommEpi::A2aCu,
        )),
        "gemm_a2a_bf16_g1250_128x128w4_cu_1k" => Some(build_mx_gemm_comm(
            name,
            MxGemmCfg::new(MxGemmKind::Bf16, MxTile::T128X128W4),
            G1250CommEpi::A2aCu,
        )),
        "gemm_a2a_bf16_g1250_256x256w4_cu_1k" => Some(build_mx_gemm_comm(
            name,
            MxGemmCfg::new(MxGemmKind::Bf16, MxTile::T256X256W4),
            G1250CommEpi::A2aCu,
        )),
        "gemm_ag_mxfp8_g1250_128x128w4_cu_1k" => Some(build_mx_gemm_comm(
            name,
            MxGemmCfg::new(MxGemmKind::MxFp8, MxTile::T128X128W4),
            G1250CommEpi::AgCu,
        )),
        "gemm_ag_bf16_g1250_128x128w4_cu_1k" => Some(build_mx_gemm_comm(
            name,
            MxGemmCfg::new(MxGemmKind::Bf16, MxTile::T128X128W4),
            G1250CommEpi::AgCu,
        )),
        "gemm_ar_mxfp8_g1250_128x128w4_1k" => Some(build_mx_gemm_comm(
            name,
            MxGemmCfg::new(MxGemmKind::MxFp8, MxTile::T128X128W4),
            G1250CommEpi::ArPartial,
        )),
        "gemm_ar_bf16_g1250_128x128w4_1k" => Some(build_mx_gemm_comm(
            name,
            MxGemmCfg::new(MxGemmKind::Bf16, MxTile::T128X128W4),
            G1250CommEpi::ArPartial,
        )),
        _ => None,
    }
}

fn ptr_add_r(b: &mut FnBuilder, base: ValueId, off: ValueId, reason: &str) -> ValueId {
    let p = b.ptr_add(base, off);
    b.remote_ptr(p, reason)
}

fn rem_peer_mask(b: &mut FnBuilder, tid: ValueId, ws: ValueId, rank: ValueId) -> ValueId {
    let lt = b.cmp(CmpPred::Lt, CmpTy::U32, tid, ws);
    let ne = b.cmp(CmpPred::Ne, CmpTy::U32, tid, rank);
    let m0 = b.ballot(lt).0;
    let m1 = b.ballot(ne).0;
    let both = b.let_(Op::AndI32(Opnd::Val(m0), Opnd::Val(m1)));
    b.read_first_lane(both)
}

fn pack_bf16x8_local(b: &mut FnBuilder, vals: &[ValueId; 8]) -> ValueId {
    let p0 = b.cvt_pk_bf16_f32(vals[0], vals[1]);
    let p1 = b.cvt_pk_bf16_f32(vals[2], vals[3]);
    let p2 = b.cvt_pk_bf16_f32(vals[4], vals[5]);
    let p3 = b.cvt_pk_bf16_f32(vals[6], vals[7]);
    b.frag4(p0, p1, p2, p3)
}

/// Helper: last-CTA election + wave32 cross-GPU LSA barrier + epoch store.
#[allow(clippy::too_many_arguments)]
fn emit_last_cta_barrier_w32(
    b: &mut FnBuilder,
    win_ptr: ValueId,
    w: &Window,
    rank: ValueId,
    ws: ValueId,
    bar_off: ValueId,
    epoch_off: ValueId,
    total_ctas: ValueId,
    tid: ValueId,
    inv_after: bool,
) {
    let abi = MoriCcoAbi::default();
    b.wait_vm(0);
    b.barrier();
    let wave_v = b.bind_i32(ev(tid).lshr(5));
    let wave = b.read_first_lane(wave_v);
    let is_w0 = b.cmp(CmpPred::Eq, CmpTy::I32, wave, 0i32);
    b.begin_if(is_w0);
    with_lane0(b, |b| {
        // Flush this CTA's SE/L2 remote xGMI writes to system scope before signaling CTA completion.
        b.fence_system_release();
        let done_off = b.add_i32(bar_off, 64i32);
        let done_ptr = w.lsa_ptr(b, rank, done_off);
        let done_old = b.atomic_global(AtomicOp::AddU32, done_ptr, 0, 1i32, true).unwrap();
        let done_old = b.read_first_lane(done_old);
        let done_seq = b.add_i32(done_old, 1i32);
        let all_done = b.cmp(CmpPred::Eq, CmpTy::I32, done_seq, total_ctas);
        b.begin_if(all_done);
        {
            let neg_t = b.bin(BinOp::SubU32, 0i32, total_ctas);
            b.atomic_global(AtomicOp::AddU32, done_ptr, 0, neg_t, false);
            b.exec_all();
            let w_b = Window::load(b, win_ptr, &abi);
            let (ep_b, ep_ptr) = call_epoch(b, &w_b, rank, epoch_off);
            cu_all_to_all_barrier_w(b, &w_b, rank, ws, bar_off, ep_b, tid, inv_after, true);
            with_lane0(b, |b| {
                local_store_u32(b, ep_ptr, ep_b);
            });
            b.exec_set(1);
        }
        b.end_if();
    });
    b.end_if();
    b.barrier();
}

/// Lightweight 1-CTA cross-GPU LSA xGMI barrier (`gfx1250`, wave32).
/// Launch: grid `(1, 1, 1)`, block `(32, 1, 1)`.
fn build_lsa_barrier(name: &str) -> Function {
    let abi = MoriCcoAbi::default();
    let mut b = FnBuilder::new(name, 32);
    b.arg("win", DType::Ptr, 0, 8);
    b.arg("rank", DType::I32, 8, 4);
    b.arg("world_size", DType::I32, 12, 4);
    b.arg("bar_off", DType::I32, 16, 4);
    b.arg("epoch_off", DType::I32, 20, 4);

    let win_ptr = b.let_(Op::KernargPtr { offset: 0 });
    let rank = b.let_(Op::KernargI32 { offset: 8 });
    let ws = b.let_(Op::KernargI32 { offset: 12 });
    let bar_off = b.let_(Op::KernargI32 { offset: 16 });
    let epoch_off = b.let_(Op::KernargI32 { offset: 20 });
    let tid = b.let_(Op::WorkitemId);

    let w = Window::load(&mut b, win_ptr, &abi);
    let (ep, ep_ptr) = call_epoch(&mut b, &w, rank, epoch_off);
    cu_all_to_all_barrier_w(&mut b, &w, rank, ws, bar_off, ep, tid, true, true);
    with_lane0(&mut b, |b| {
        local_store_u32(b, ep_ptr, ep);
    });
    b.barrier();
    b.finish()
}

/// Multi-CTA CU xGMI P2P All-to-All (`gfx1250`, wave32).
///
/// Launch: grid `(world_size * ctas_per_peer, 1, 1)`, block `(256, 1, 1)`.
/// Requirement: `slice_bytes = slab_bytes / ctas_per_peer` is a multiple of 4096 bytes.
fn build_a2a_cu(name: &str) -> Function {
    let abi = MoriCcoAbi::default();
    let mut b = FnBuilder::new(name, 256);
    b.arg("win", DType::Ptr, 0, 8);
    b.arg("rank", DType::I32, 8, 4);
    b.arg("world_size", DType::I32, 12, 4);
    b.arg("ctas_per_peer", DType::I32, 16, 4);
    b.arg("slab_bytes", DType::I32, 20, 4);
    b.arg("slice_bytes", DType::I32, 24, 4);
    b.arg("send_off", DType::I32, 28, 4);
    b.arg("recv_off", DType::I32, 32, 4);
    b.arg("bar_off", DType::I32, 36, 4);
    b.arg("epoch_off", DType::I32, 40, 4);

    let win_ptr = b.let_(Op::KernargPtr { offset: 0 });
    let rank = b.let_(Op::KernargI32 { offset: 8 });
    let ws = b.let_(Op::KernargI32 { offset: 12 });
    let cpp = b.let_(Op::KernargI32 { offset: 16 });
    let slab_bytes = b.let_(Op::KernargI32 { offset: 20 });
    let slice_bytes = b.let_(Op::KernargI32 { offset: 24 });
    let send_off = b.let_(Op::KernargI32 { offset: 28 });
    let recv_off = b.let_(Op::KernargI32 { offset: 32 });
    let bar_off = b.let_(Op::KernargI32 { offset: 36 });
    let epoch_off = b.let_(Op::KernargI32 { offset: 40 });

    let tid = b.let_(Op::WorkitemId);
    let bid = b.let_(Op::WorkgroupIdX);
    let total_ctas = b.mul_i32(ws, cpp);

    // Decompose `bid = peer * cpp + sub` (wave-uniform loop, P <= 8)
    let dv = b.begin_loop(&[(DType::I32, Opnd::I32(0)), (DType::I32, Opnd::Val(bid))]);
    let (vp, vs) = (dv[0], dv[1]);
    let lt = b.cmp(CmpPred::Lt, CmpTy::I32, Opnd::Var(vs), cpp);
    b.break_if(lt);
    let np = b.add_i32(Opnd::Var(vp), 1i32);
    let ns = b.bin(BinOp::SubU32, Opnd::Var(vs), cpp);
    b.set_var(vp, np);
    b.set_var(vs, ns);
    b.end_loop();
    let dst_peer = {
        let v = b.add_i32(Opnd::Var(vp), 0i32);
        let u = b.read_first_lane(v);
        b.bitcast_i32(u)
    };
    let sub_idx = {
        let v = b.add_i32(Opnd::Var(vs), 0i32);
        let u = b.read_first_lane(v);
        b.bitcast_i32(u)
    };

    let w = Window::load(&mut b, win_ptr, &abi);
    let sub_off = b.mul_i32(sub_idx, slice_bytes);
    let src_slab = w.lsa_ptr_indexed(&mut b, rank, send_off, dst_peer, slab_bytes);
    let src_ptr = ptr_add_r(&mut b, src_slab, sub_off, "mori g1250 a2a_cu src");
    let dst_slab = w.lsa_ptr_indexed(&mut b, dst_peer, recv_off, rank, slab_bytes);
    let dst_ptr = ptr_add_r(&mut b, dst_slab, sub_off, "mori g1250 a2a_cu dst");

    cu_copy_b128(&mut b, src_ptr, dst_ptr, slice_bytes, tid, 256, true);
    emit_last_cta_barrier_w32(&mut b, win_ptr, &w, rank, ws, bar_off, epoch_off, total_ctas, tid, true);
    b.finish()
}

/// Hardware SDMA All-to-All (`gfx1250`, wave32) using `SdmaPktCfg::gfx1250()` (`CCO_SDMA_SCOPE_FIELDS`).
///
/// Launch: grid `(1, 1, 1)`, block `(256, 1, 1)` (wave 0 drives SDMA queues; all 8 waves copy local self-slab).
fn build_a2a_sdma(name: &str) -> Function {
    let abi = MoriCcoAbi::default();
    let mut b = FnBuilder::new(name, 256);
    b.arg("dev_comm", DType::Ptr, 0, 8);
    b.arg("win", DType::Ptr, 8, 8);
    b.arg("rank", DType::I32, 16, 4);
    b.arg("world_size", DType::I32, 20, 4);
    b.arg("slab_bytes", DType::I32, 24, 4);
    b.arg("send_off", DType::I32, 28, 4);
    b.arg("recv_off", DType::I32, 32, 4);
    b.arg("credit_off", DType::I32, 36, 4);
    b.arg("epoch_off", DType::I32, 40, 4);

    let dev_comm = b.let_(Op::KernargPtr { offset: 0 });
    let win_ptr = b.let_(Op::KernargPtr { offset: 8 });
    let rank = b.let_(Op::KernargI32 { offset: 16 });
    let ws = b.let_(Op::KernargI32 { offset: 20 });
    let slab_bytes = b.let_(Op::KernargI32 { offset: 24 });
    let send_off = b.let_(Op::KernargI32 { offset: 28 });
    let recv_off = b.let_(Op::KernargI32 { offset: 32 });
    let credit_off = b.let_(Op::KernargI32 { offset: 36 });
    let epoch_off = b.let_(Op::KernargI32 { offset: 40 });
    let tid = b.let_(Op::WorkitemId);

    let w = Window::load(&mut b, win_ptr, &abi);
    let sdma = SdmaCtx::load_for(&mut b, dev_comm, &abi, SdmaPktCfg::gfx1250());
    let wave_v = b.bind_i32(ev(tid).lshr(5));
    let wave = b.read_first_lane(wave_v);
    let is_w0 = b.cmp(CmpPred::Eq, CmpTy::I32, wave, 0i32);

    // Wave 0: WAR credit + post P-1 concurrent hardware SDMA copies to remote peers
    b.begin_if(is_w0);
    {
        let (ep, _ep_ptr) = call_epoch(&mut b, &w, rank, epoch_off);
        b.fence_system_release();
        let lt_ws = b.cmp(CmpPred::Lt, CmpTy::U32, tid, ws);
        let all_mask = b.ballot(lt_ws).0;
        with_mask_lo(&mut b, all_mask, |b| {
            post_credit(b, &w, rank, tid, credit_off, ep);
            wait_credit_w(b, &w, rank, tid, credit_off, ep, true);
        });
        let rem_mask = rem_peer_mask(&mut b, tid, ws, rank);
        let q0 = b.c_i32(0);
        with_mask_lo(&mut b, rem_mask, |b| {
            let src_p = w.lsa_ptr_indexed(b, rank, send_off, tid, slab_bytes);
            let dst_p = w.lsa_ptr_indexed(b, tid, recv_off, rank, slab_bytes);
            sdma.put(b, tid, q0, dst_p, src_p, slab_bytes, true, Some(rem_mask));
        });
    }
    b.end_if();

    // All 256 threads (8 waves): local self-copy `send[rank] -> recv[rank]` overlapped with SDMA in flight
    let self_src = w.lsa_ptr_indexed(&mut b, rank, send_off, rank, slab_bytes);
    let self_dst = w.lsa_ptr_indexed(&mut b, rank, recv_off, rank, slab_bytes);
    cu_copy_b128(&mut b, self_src, self_dst, slab_bytes, tid, 256, false);
    b.wait_vm(0);
    b.barrier();

    // Wave 0: wait for all remote peers' SDMA signals + quiet outgoing SDMA queues + epoch bump
    b.begin_if(is_w0);
    {
        let (ep, ep_ptr) = call_epoch(&mut b, &w, rank, epoch_off);
        let ep64 = U64 { lo: ep, hi: b.c_i32(0) };
        let rem_mask = rem_peer_mask(&mut b, tid, ws, rank);
        let q0 = b.c_i32(0);
        with_mask_lo(&mut b, rem_mask, |b| {
            let lsig = sdma.signal_slot(b, tid, q0);
            spin_until_u64_w(b, lsig, ep64, true);
            sdma.quiet_queue(b, tid, q0);
        });
        b.fence_system_acquire();
        with_lane0(&mut b, |b| {
            local_store_u32(b, ep_ptr, ep);
        });
    }
    b.end_if();
    b.barrier();
    b.finish()
}

/// Multi-CTA CU xGMI P2P All-Gather (`gfx1250`, wave32).
///
/// Copies `local.win[src_off]` (`slab_bytes`) to every peer `p`'s `win[dst_off + rank * slab_bytes]`.
/// Launch: grid `(world_size * ctas_per_peer, 1, 1)`, block `(256, 1, 1)`.
fn build_ag_cu(name: &str) -> Function {
    let abi = MoriCcoAbi::default();
    let mut b = FnBuilder::new(name, 256);
    b.arg("win", DType::Ptr, 0, 8);
    b.arg("rank", DType::I32, 8, 4);
    b.arg("world_size", DType::I32, 12, 4);
    b.arg("ctas_per_peer", DType::I32, 16, 4);
    b.arg("slab_bytes", DType::I32, 20, 4);
    b.arg("slice_bytes", DType::I32, 24, 4);
    b.arg("src_off", DType::I32, 28, 4);
    b.arg("dst_off", DType::I32, 32, 4);
    b.arg("bar_off", DType::I32, 36, 4);
    b.arg("epoch_off", DType::I32, 40, 4);

    let win_ptr = b.let_(Op::KernargPtr { offset: 0 });
    let rank = b.let_(Op::KernargI32 { offset: 8 });
    let ws = b.let_(Op::KernargI32 { offset: 12 });
    let cpp = b.let_(Op::KernargI32 { offset: 16 });
    let slab_bytes = b.let_(Op::KernargI32 { offset: 20 });
    let slice_bytes = b.let_(Op::KernargI32 { offset: 24 });
    let src_off = b.let_(Op::KernargI32 { offset: 28 });
    let dst_off = b.let_(Op::KernargI32 { offset: 32 });
    let bar_off = b.let_(Op::KernargI32 { offset: 36 });
    let epoch_off = b.let_(Op::KernargI32 { offset: 40 });

    let tid = b.let_(Op::WorkitemId);
    let bid = b.let_(Op::WorkgroupIdX);
    let total_ctas = b.mul_i32(ws, cpp);

    let dv = b.begin_loop(&[(DType::I32, Opnd::I32(0)), (DType::I32, Opnd::Val(bid))]);
    let (vp, vs) = (dv[0], dv[1]);
    let lt = b.cmp(CmpPred::Lt, CmpTy::I32, Opnd::Var(vs), cpp);
    b.break_if(lt);
    let np = b.add_i32(Opnd::Var(vp), 1i32);
    let ns = b.bin(BinOp::SubU32, Opnd::Var(vs), cpp);
    b.set_var(vp, np);
    b.set_var(vs, ns);
    b.end_loop();
    let dst_peer = {
        let v = b.add_i32(Opnd::Var(vp), 0i32);
        let u = b.read_first_lane(v);
        b.bitcast_i32(u)
    };
    let sub_idx = {
        let v = b.add_i32(Opnd::Var(vs), 0i32);
        let u = b.read_first_lane(v);
        b.bitcast_i32(u)
    };

    let w = Window::load(&mut b, win_ptr, &abi);
    let sub_off = b.mul_i32(sub_idx, slice_bytes);
    let src_base = w.lsa_ptr(&mut b, rank, src_off);
    let src_ptr = ptr_add_r(&mut b, src_base, sub_off, "mori g1250 ag_cu src");
    let dst_slab = w.lsa_ptr_indexed(&mut b, dst_peer, dst_off, rank, slab_bytes);
    let dst_ptr = ptr_add_r(&mut b, dst_slab, sub_off, "mori g1250 ag_cu dst");

    cu_copy_b128(&mut b, src_ptr, dst_ptr, slice_bytes, tid, 256, true);
    emit_last_cta_barrier_w32(&mut b, win_ptr, &w, rank, ws, bar_off, epoch_off, total_ctas, tid, true);
    b.finish()
}

/// Split-phase hardware SDMA All-Gather: **START** (`gfx1250`, wave32).
///
/// Mirrors Mori `SdmaAllGatherOp::start()`: posts WAR credit, waits peer credits, then issues
/// `P - 1` asynchronous hardware SDMA `COPY_LINEAR + ATOMIC_ADD64` packets (`local.dst[rank]` ->
/// `peer.dst[rank]`) and returns immediately so compute queued before `wait` keeps all 256 CUs!
/// Launch: grid `(1, 1, 1)`, block `(32, 1, 1)`.
fn build_ag_sdma_start(name: &str) -> Function {
    let abi = MoriCcoAbi::default();
    let mut b = FnBuilder::new(name, 32);
    b.arg("dev_comm", DType::Ptr, 0, 8);
    b.arg("win", DType::Ptr, 8, 8);
    b.arg("rank", DType::I32, 16, 4);
    b.arg("world_size", DType::I32, 20, 4);
    b.arg("qid", DType::I32, 24, 4);
    b.arg("slab_bytes", DType::I32, 28, 4);
    b.arg("dst_off", DType::I32, 32, 4);
    b.arg("credit_off", DType::I32, 36, 4);
    b.arg("epoch_off", DType::I32, 40, 4);

    let dev_comm = b.let_(Op::KernargPtr { offset: 0 });
    let win_ptr = b.let_(Op::KernargPtr { offset: 8 });
    let rank = b.let_(Op::KernargI32 { offset: 16 });
    let ws = b.let_(Op::KernargI32 { offset: 20 });
    let qid = b.let_(Op::KernargI32 { offset: 24 });
    let slab_bytes = b.let_(Op::KernargI32 { offset: 28 });
    let dst_off = b.let_(Op::KernargI32 { offset: 32 });
    let credit_off = b.let_(Op::KernargI32 { offset: 36 });
    let epoch_off = b.let_(Op::KernargI32 { offset: 40 });
    let tid = b.let_(Op::WorkitemId);

    let w = Window::load(&mut b, win_ptr, &abi);
    let sdma = SdmaCtx::load_for(&mut b, dev_comm, &abi, SdmaPktCfg::gfx1250());
    let (ep, ep_ptr) = call_epoch(&mut b, &w, rank, epoch_off);

    b.fence_system_release();
    let lt_ws = b.cmp(CmpPred::Lt, CmpTy::U32, tid, ws);
    let all_mask = b.ballot(lt_ws).0;
    with_mask_lo(&mut b, all_mask, |b| {
        post_credit(b, &w, rank, tid, credit_off, ep);
        wait_credit_w(b, &w, rank, tid, credit_off, ep, true);
    });

    let rem_mask = rem_peer_mask(&mut b, tid, ws, rank);
    with_mask_lo(&mut b, rem_mask, |b| {
        // In-place all-gather: rank's own shard sits at `dst_off + rank * slab_bytes`
        let src_p = w.lsa_ptr_indexed(b, rank, dst_off, rank, slab_bytes);
        let dst_p = w.lsa_ptr_indexed(b, tid, dst_off, rank, slab_bytes);
        sdma.put(b, tid, qid, dst_p, src_p, slab_bytes, true, Some(rem_mask));
    });
    with_lane0(&mut b, |b| {
        local_store_u32(b, ep_ptr, ep);
    });
    b.barrier();
    b.finish()
}

/// Split-phase hardware SDMA All-Gather: **WAIT** (`gfx1250`, wave32).
///
/// Waits for all `P - 1` remote peers' SDMA signals to reach `wait_epoch` + `quiet_queue` +
/// `fence_system_acquire` (`global_inv scope:SCOPE_SYS`). Launch: grid `(1, 1, 1)`, block `(32, 1, 1)`.
fn build_ag_sdma_wait(name: &str) -> Function {
    let abi = MoriCcoAbi::default();
    let mut b = FnBuilder::new(name, 32);
    b.arg("dev_comm", DType::Ptr, 0, 8);
    b.arg("win", DType::Ptr, 8, 8);
    b.arg("rank", DType::I32, 16, 4);
    b.arg("world_size", DType::I32, 20, 4);
    b.arg("qid", DType::I32, 24, 4);
    b.arg("wait_epoch_off", DType::I32, 28, 4);

    let dev_comm = b.let_(Op::KernargPtr { offset: 0 });
    let win_ptr = b.let_(Op::KernargPtr { offset: 8 });
    let rank = b.let_(Op::KernargI32 { offset: 16 });
    let ws = b.let_(Op::KernargI32 { offset: 20 });
    let qid = b.let_(Op::KernargI32 { offset: 24 });
    let wait_ep_off = b.let_(Op::KernargI32 { offset: 28 });
    let tid = b.let_(Op::WorkitemId);

    let w = Window::load(&mut b, win_ptr, &abi);
    let sdma = SdmaCtx::load_for(&mut b, dev_comm, &abi, SdmaPktCfg::gfx1250());
    let (ep, ep_ptr) = call_epoch(&mut b, &w, rank, wait_ep_off);
    let ep64 = U64 { lo: ep, hi: b.c_i32(0) };

    let rem_mask = rem_peer_mask(&mut b, tid, ws, rank);
    with_mask_lo(&mut b, rem_mask, |b| {
        let lsig = sdma.signal_slot(b, tid, qid);
        spin_until_u64_w(b, lsig, ep64, true);
        sdma.quiet_queue(b, tid, qid);
    });
    b.fence_system_acquire();
    with_lane0(&mut b, |b| {
        local_store_u32(b, ep_ptr, ep);
    });
    b.barrier();
    b.finish()
}

/// 1-Shot LSA xGMI BF16 All-Reduce (`gfx1250`, wave32).
///
/// Assumes every rank's input already lives in `win[p][in_off]` (either after `mori_g1250_lsa_barrier`
/// or directly after fused `gemm_ar_*_g1250_*_1k`!). Every CTA pulls `B128` (`8x bf16`) from all
/// `world_size` peers via `global_load_b128 ... scope:SCOPE_SYS`, sums in FP32, writes BF16 to local
/// `win[rank][out_off]`, and the last CTA executes an exit LSA barrier for WAR safety.
///
/// Launch: grid `(num_ctas, 1, 1)`, block `(256, 1, 1)`. `total_bytes % 4096 == 0`.
fn build_ar_bf16_1shot(name: &str) -> Function {
    let abi = MoriCcoAbi::default();
    let mut b = FnBuilder::new(name, 256);
    b.arg("win", DType::Ptr, 0, 8);
    b.arg("rank", DType::I32, 8, 4);
    b.arg("world_size", DType::I32, 12, 4);
    b.arg("num_ctas", DType::I32, 16, 4);
    b.arg("total_bytes", DType::I32, 20, 4);
    b.arg("in_off", DType::I32, 24, 4);
    b.arg("out_off", DType::I32, 28, 4);
    b.arg("bar_off", DType::I32, 32, 4);
    b.arg("epoch_off", DType::I32, 36, 4);

    let win_ptr = b.let_(Op::KernargPtr { offset: 0 });
    let rank = b.let_(Op::KernargI32 { offset: 8 });
    let ws = b.let_(Op::KernargI32 { offset: 12 });
    let num_ctas = b.let_(Op::KernargI32 { offset: 16 });
    let total_bytes = b.let_(Op::KernargI32 { offset: 20 });
    let in_off = b.let_(Op::KernargI32 { offset: 24 });
    let out_off = b.let_(Op::KernargI32 { offset: 28 });
    let bar_off = b.let_(Op::KernargI32 { offset: 32 });
    let epoch_off = b.let_(Op::KernargI32 { offset: 36 });

    let tid = b.let_(Op::WorkitemId);
    let bid = b.let_(Op::WorkgroupIdX);
    let w = Window::load(&mut b, win_ptr, &abi);
    let out_base = w.lsa_ptr(&mut b, rank, out_off);

    // Wave-uniform 4 KiB chunk loop across CTAs: `chunk_off = bid * 4096 + k * (num_ctas * 4096)`
    let cta_bytes = 256 * 16; // 4096 bytes per CTA step
    let grid_stride = b.mul_i32(num_ctas, cta_bytes);
    let init_off = b.mul_i32(bid, cta_bytes);
    let lane_off = b.bind_i32(ev(tid) << 4);

    let lv = b.begin_loop(&[(DType::I32, Opnd::Val(init_off))]);
    let voff = lv[0];
    let done = b.cmp(CmpPred::Ge, CmpTy::I32, Opnd::Var(voff), total_bytes);
    b.break_if(done);
    let byte_off = b.add_i32(Opnd::Var(voff), lane_off);

    // Start with peer 0's BF16x8 in FP32, then accumulate peers `1..world_size-1`
    let p0_base = w.lsa_ptr(&mut b, 0i32, in_off);
    let p0_ptr = ptr_add_r(&mut b, p0_base, byte_off, "mori g1250 ar1 p0");
    let raw0 = b.load_global_c(p0_ptr, 0, MemTy::B128, CachePolicy::SYSTEM);
    let acc0 = bf16x8_to_f32(&mut b, raw0);

    let pv = b.begin_loop(&[
        (DType::I32, Opnd::I32(1)),
        (DType::F32, Opnd::Val(acc0[0])),
        (DType::F32, Opnd::Val(acc0[1])),
        (DType::F32, Opnd::Val(acc0[2])),
        (DType::F32, Opnd::Val(acc0[3])),
        (DType::F32, Opnd::Val(acc0[4])),
        (DType::F32, Opnd::Val(acc0[5])),
        (DType::F32, Opnd::Val(acc0[6])),
        (DType::F32, Opnd::Val(acc0[7])),
    ]);
    let vp = pv[0];
    let pdone = b.cmp(CmpPred::Ge, CmpTy::I32, Opnd::Var(vp), ws);
    b.break_if(pdone);
    let pcur = b.add_i32(Opnd::Var(vp), 0i32);
    let pi_base = w.lsa_ptr(&mut b, pcur, in_off);
    let pi_ptr = ptr_add_r(&mut b, pi_base, byte_off, "mori g1250 ar1 pi");
    let rawi = b.load_global_c(pi_ptr, 0, MemTy::B128, CachePolicy::SYSTEM);
    let xi = bf16x8_to_f32(&mut b, rawi);
    for k in 0..8 {
        let sum = b.add_f32(Opnd::Var(pv[1 + k]), xi[k]);
        b.set_var(pv[1 + k], sum);
    }
    let pnext = b.add_i32(pcur, 1i32);
    b.set_var(vp, pnext);
    b.end_loop();

    let mut fin = [acc0[0]; 8];
    for k in 0..8 {
        fin[k] = b.add_f32(Opnd::Var(pv[1 + k]), 0.0f32);
    }
    let packed = pack_bf16x8_local(&mut b, &fin);
    let dst_ptr = ptr_add_r(&mut b, out_base, byte_off, "mori g1250 ar1 out");
    b.store_global_c(dst_ptr, 0, packed, MemTy::B128, false, CachePolicy::NONE);

    let next_off = b.add_i32(Opnd::Var(voff), grid_stride);
    b.set_var(voff, next_off);
    b.end_loop();

    emit_last_cta_barrier_w32(&mut b, win_ptr, &w, rank, ws, bar_off, epoch_off, num_ctas, tid, false);
    b.finish()
}

/// Single-kernel Fused 2-Stage Reduce-Scatter + Broadcast BF16 All-Reduce (`gfx1250`, wave32).
///
/// Rank `r` reduces ONLY its owned shard `[r * shard_bytes .. (r + 1) * shard_bytes)` across all
/// `P` peers' `win[p][in_off]` and broadcasts each reduced `B128` (`8x bf16`) directly to ALL
/// `P` peers' `win[p][out_off + r * shard_bytes]` via `global_store_b128 ... scope:SCOPE_SYS`.
/// Achieves optimal `2(P-1)/P` xGMI bandwidth in **1 kernel launch** with zero intermediate buffer!
///
/// Launch: grid `(num_ctas, 1, 1)`, block `(256, 1, 1)`. `shard_bytes % 4096 == 0`.
fn build_ar_bf16_2stage(name: &str) -> Function {
    let abi = MoriCcoAbi::default();
    let mut b = FnBuilder::new(name, 256);
    b.arg("win", DType::Ptr, 0, 8);
    b.arg("rank", DType::I32, 8, 4);
    b.arg("world_size", DType::I32, 12, 4);
    b.arg("num_ctas", DType::I32, 16, 4);
    b.arg("shard_bytes", DType::I32, 20, 4);
    b.arg("in_off", DType::I32, 24, 4);
    b.arg("out_off", DType::I32, 28, 4);
    b.arg("bar_off", DType::I32, 32, 4);
    b.arg("epoch_off", DType::I32, 36, 4);

    let win_ptr = b.let_(Op::KernargPtr { offset: 0 });
    let rank = b.let_(Op::KernargI32 { offset: 8 });
    let ws = b.let_(Op::KernargI32 { offset: 12 });
    let num_ctas = b.let_(Op::KernargI32 { offset: 16 });
    let shard_bytes = b.let_(Op::KernargI32 { offset: 20 });
    let in_off = b.let_(Op::KernargI32 { offset: 24 });
    let out_off = b.let_(Op::KernargI32 { offset: 28 });
    let bar_off = b.let_(Op::KernargI32 { offset: 32 });
    let epoch_off = b.let_(Op::KernargI32 { offset: 36 });

    let tid = b.let_(Op::WorkitemId);
    let bid = b.let_(Op::WorkgroupIdX);
    let w = Window::load(&mut b, win_ptr, &abi);

    let my_shard_off = b.mul_i32(rank, shard_bytes);
    let my_in_off = b.add_i32(in_off, my_shard_off);
    let my_out_off = b.add_i32(out_off, my_shard_off);

    let cta_bytes = 256 * 16; // 4096 bytes per CTA step
    let grid_stride = b.mul_i32(num_ctas, cta_bytes);
    let init_off = b.mul_i32(bid, cta_bytes);
    let lane_off = b.bind_i32(ev(tid) << 4);

    let lv = b.begin_loop(&[(DType::I32, Opnd::Val(init_off))]);
    let voff = lv[0];
    let done = b.cmp(CmpPred::Ge, CmpTy::I32, Opnd::Var(voff), shard_bytes);
    b.break_if(done);
    let byte_off = b.add_i32(Opnd::Var(voff), lane_off);

    // 1. Reduce-Scatter pull across all peers for rank's owned shard
    let p0_base = w.lsa_ptr(&mut b, 0i32, my_in_off);
    let p0_ptr = ptr_add_r(&mut b, p0_base, byte_off, "mori g1250 ar2 p0");
    let raw0 = b.load_global_c(p0_ptr, 0, MemTy::B128, CachePolicy::SYSTEM);
    let acc0 = bf16x8_to_f32(&mut b, raw0);

    let pv = b.begin_loop(&[
        (DType::I32, Opnd::I32(1)),
        (DType::F32, Opnd::Val(acc0[0])),
        (DType::F32, Opnd::Val(acc0[1])),
        (DType::F32, Opnd::Val(acc0[2])),
        (DType::F32, Opnd::Val(acc0[3])),
        (DType::F32, Opnd::Val(acc0[4])),
        (DType::F32, Opnd::Val(acc0[5])),
        (DType::F32, Opnd::Val(acc0[6])),
        (DType::F32, Opnd::Val(acc0[7])),
    ]);
    let vp = pv[0];
    let pdone = b.cmp(CmpPred::Ge, CmpTy::I32, Opnd::Var(vp), ws);
    b.break_if(pdone);
    let pcur = b.add_i32(Opnd::Var(vp), 0i32);
    let pi_base = w.lsa_ptr(&mut b, pcur, my_in_off);
    let pi_ptr = ptr_add_r(&mut b, pi_base, byte_off, "mori g1250 ar2 pi");
    let rawi = b.load_global_c(pi_ptr, 0, MemTy::B128, CachePolicy::SYSTEM);
    let xi = bf16x8_to_f32(&mut b, rawi);
    for k in 0..8 {
        let sum = b.add_f32(Opnd::Var(pv[1 + k]), xi[k]);
        b.set_var(pv[1 + k], sum);
    }
    let pnext = b.add_i32(pcur, 1i32);
    b.set_var(vp, pnext);
    b.end_loop();

    let mut fin = [acc0[0]; 8];
    for k in 0..8 {
        fin[k] = b.add_f32(Opnd::Var(pv[1 + k]), 0.0f32);
    }
    let packed = pack_bf16x8_local(&mut b, &fin);

    // 2. Direct All-Gather broadcast of reduced shard to all `P` peers' `out[rank]`
    let bv = b.begin_loop(&[(DType::I32, Opnd::I32(0))]);
    let vbp = bv[0];
    let bdone = b.cmp(CmpPred::Ge, CmpTy::I32, Opnd::Var(vbp), ws);
    b.break_if(bdone);
    let bcur = b.add_i32(Opnd::Var(vbp), 0i32);
    let dst_base = w.lsa_ptr(&mut b, bcur, my_out_off);
    let dst_ptr = ptr_add_r(&mut b, dst_base, byte_off, "mori g1250 ar2 bcast");
    b.store_global_c(dst_ptr, 0, packed, MemTy::B128, false, CachePolicy::SYSTEM);
    let bnext = b.add_i32(bcur, 1i32);
    b.set_var(vbp, bnext);
    b.end_loop();

    let next_off = b.add_i32(Opnd::Var(voff), grid_stride);
    b.set_var(voff, next_off);
    b.end_loop();

    emit_last_cta_barrier_w32(&mut b, win_ptr, &w, rank, ws, bar_off, epoch_off, num_ctas, tid, true);
    b.finish()
}
