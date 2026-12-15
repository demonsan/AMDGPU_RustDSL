//! Native cross-node RDMA kernels over Mori CCO (`gfx950` / MI355X).
//!
//! Supports both **rail-only** and **full-mesh** multi-node RDMA fabrics (e.g., multi-node
//! MI355X clusters with 8× 400 Gb/s AMD Pollara `ionic_0..ionic_7` RoCEv2 NICs):
//!
//! - **`mori_rdma_proxy_put_signal`**: point-to-point cross-node GPUDirect RDMA Write
//!   + fused `WindowSignalSet` (on the same QP) + optional reciprocal signal wait + `flush`
//!   via `ccoProxy` (KIWI SPSC LL8 ring). Works without `amd-peermem`.
//! - **`mori_rdma_proxy_rail_barrier`**: cross-node 2-stage Hybrid World Barrier
//!   (intra-node LSA + inter-node Same-Rail RDMA).
//! - **`mori_rdma_proxy_hier_a2a`**: single-kernel **Hierarchical 2-Stage Rail-Only
//!   Multi-Node All-to-All** (`N` nodes × `L` GPUs/node, e.g. 2×8 = 16× MI355X):
//!   1. Intra-node xGMI P2P (`cu_copy_b128` `push16`): local slices go directly to
//!      `local_peer.recv[rank]`; remote-node slices gather into `local_peer.stage[rnode][lsa_rank]`.
//!   2. Inter-node same-rail GPUDirect RDMA (`ProxyCtx::put_signal`): each GPU fires one
//!      contiguous `L * slab_bytes` RDMA Put directly from `stage` into
//!      `rail_peer.recv[my_node * L .. (my_node + 1) * L]` — **zero Step-3 copy!**
//! - **`mori_rdma_ionic_put_signal_{ccqe,ring}`**: direct GPU-initiated AMD Pollara /
//!   Pensando Ionic IBGDA (`ionic_v1_wqe` + doorbell + `IONIC_CCQE` / ring CQE poll).

use amdgpu_dsl::{
    AtomicOp, BinOp, CmpPred, CmpTy, DType, FnBuilder, Function, Op, Opnd,
};
use amdgpu_stage::mori_cco::{
    call_epoch, cu_all_to_all_barrier, cu_copy_b128, local_store_u32, with_lane0, MoriCcoAbi,
    Window, U64,
};
use amdgpu_stage::mori_rdma::{
    lane0_cond, wait_window_signal_u64, IbgdaWin, IonicEndpoint, MoriRdmaAbi, ProxyCtx,
};
use amdgpu_tile::{ev, Lane};

pub fn by_name(name: &str) -> Option<Function> {
    match name {
        "mori_rdma_proxy_put_signal" => Some(build_proxy_put_signal(name)),
        "mori_rdma_proxy_rail_barrier" => Some(build_proxy_rail_barrier(name)),
        "mori_rdma_proxy_hier_a2a" => Some(build_proxy_hier_a2a(name)),
        "mori_rdma_ionic_put_signal_ccqe" => Some(build_ionic_put_signal(name, true, false)),
        "mori_rdma_ionic_put_signal_ring" => Some(build_ionic_put_signal(name, false, false)),
        "mori_rdma_ionic_put_signal_fast_ccqe" => Some(build_ionic_put_signal(name, true, true)),
        "mori_rdma_ionic_put_signal_fast_ring" => Some(build_ionic_put_signal(name, false, true)),
        "mori_rdma_ionic_hier_a2a_ccqe" => Some(build_ionic_hier_a2a(name, true)),
        "mori_rdma_ionic_hier_a2a_ring" => Some(build_ionic_hier_a2a(name, false)),
        _ => None,
    }
}

/// Point-to-point cross-node GPUDirect RDMA Put + fused WindowSignalSet + optional wait + Flush.
///
/// Launch: grid `(1, 1, 1)`, block `(64, 1, 1)`.
fn build_proxy_put_signal(name: &str) -> Function {
    let abi = MoriCcoAbi::default();
    let rabi = MoriRdmaAbi::default();
    let mut b = FnBuilder::new(name, 64);

    b.arg("dev_comm", DType::Ptr, 0, 8);
    b.arg("win", DType::Ptr, 8, 8);
    b.arg("lsa_rank", DType::I32, 16, 4);
    b.arg("peer_rank", DType::I32, 20, 4);
    b.arg("queue_id", DType::I32, 24, 4);
    b.arg("src_off", DType::I32, 28, 4);
    b.arg("dst_off", DType::I32, 32, 4);
    b.arg("bytes", DType::I32, 36, 4);
    b.arg("sig_off", DType::I32, 40, 4);
    b.arg("epoch_off", DType::I32, 44, 4);
    b.arg("wait_peer", DType::I32, 48, 4);
    b.arg("do_flush", DType::I32, 52, 4);

    let dev_comm = b.let_(Op::KernargPtr { offset: 0 });
    let win_ptr = b.let_(Op::KernargPtr { offset: 8 });
    let lsa_rank = b.let_(Op::KernargI32 { offset: 16 });
    let peer_rank = b.let_(Op::KernargI32 { offset: 20 });
    let queue_id = b.let_(Op::KernargI32 { offset: 24 });
    let src_off = b.let_(Op::KernargI32 { offset: 28 });
    let dst_off = b.let_(Op::KernargI32 { offset: 32 });
    let bytes = b.let_(Op::KernargI32 { offset: 36 });
    let sig_off = b.let_(Op::KernargI32 { offset: 40 });
    let epoch_off = b.let_(Op::KernargI32 { offset: 44 });
    let wait_peer = b.let_(Op::KernargI32 { offset: 48 });
    let do_flush = b.let_(Op::KernargI32 { offset: 52 });

    with_lane0(&mut b, |b| {
        let w = Window::load(b, win_ptr, &abi);
        let iw = IbgdaWin::load(b, win_ptr, &rabi);
        let (ep, ep_ptr) = call_epoch(b, &w, lsa_rank, epoch_off);
        let ep64 = U64 { lo: ep, hi: b.c_i32(0) };

        let proxy = ProxyCtx::load(b, dev_comm, queue_id, &rabi);
        proxy.put_signal(
            b, &iw, dst_off, &iw, src_off, bytes, &iw, sig_off, ep64, true, peer_rank,
        );

        let wp = b.cmp(CmpPred::Ne, CmpTy::I32, wait_peer, 0i32);
        let do_w = lane0_cond(b, wp);
        b.begin_if(do_w);
        let local_sig = w.lsa_ptr(b, lsa_rank, sig_off);
        wait_window_signal_u64(b, local_sig, ep64);
        b.end_if();

        let fp = b.cmp(CmpPred::Ne, CmpTy::I32, do_flush, 0i32);
        let do_f = lane0_cond(b, fp);
        b.begin_if(do_f);
        proxy.flush(b);
        b.end_if();

        local_store_u32(b, ep_ptr, ep);
    });
    b.barrier();
    b.finish()
}

/// Cross-node 2-stage Hybrid World Barrier (intra-node LSA + inter-node Same-Rail RDMA).
///
/// Launch: grid `(1, 1, 1)`, block `(64, 1, 1)`.
fn build_proxy_rail_barrier(name: &str) -> Function {
    let abi = MoriCcoAbi::default();
    let rabi = MoriRdmaAbi::default();
    let mut b = FnBuilder::new(name, 64);

    b.arg("dev_comm", DType::Ptr, 0, 8);
    b.arg("win", DType::Ptr, 8, 8);
    b.arg("my_node", DType::I32, 16, 4);
    b.arg("lsa_rank", DType::I32, 20, 4);
    b.arg("lsa_size", DType::I32, 24, 4);
    b.arg("num_nodes", DType::I32, 28, 4);
    b.arg("queue_id", DType::I32, 32, 4);
    b.arg("bar_off", DType::I32, 36, 4);
    b.arg("sig_off", DType::I32, 40, 4);
    b.arg("epoch_off", DType::I32, 44, 4);

    let dev_comm = b.let_(Op::KernargPtr { offset: 0 });
    let win_ptr = b.let_(Op::KernargPtr { offset: 8 });
    let my_node = b.let_(Op::KernargI32 { offset: 16 });
    let lsa_rank = b.let_(Op::KernargI32 { offset: 20 });
    let lsa_size = b.let_(Op::KernargI32 { offset: 24 });
    let num_nodes = b.let_(Op::KernargI32 { offset: 28 });
    let queue_id = b.let_(Op::KernargI32 { offset: 32 });
    let bar_off = b.let_(Op::KernargI32 { offset: 36 });
    let sig_off = b.let_(Op::KernargI32 { offset: 40 });
    let epoch_off = b.let_(Op::KernargI32 { offset: 44 });
    let tid = b.let_(Op::WorkitemId);

    let w = Window::load(&mut b, win_ptr, &abi);
    let (ep, ep_ptr) = call_epoch(&mut b, &w, lsa_rank, epoch_off);
    let multi_gpu = b.cmp(CmpPred::Gt, CmpTy::I32, lsa_size, 1i32);

    // Stage 1: intra-node barrier
    b.begin_if(multi_gpu);
    cu_all_to_all_barrier(&mut b, &w, lsa_rank, lsa_size, bar_off, ep, tid, false);
    b.end_if();

    // Stage 2: inter-node same-rail RDMA barrier
    with_lane0(&mut b, |b| {
        let iw = IbgdaWin::load(b, win_ptr, &rabi);
        let proxy = ProxyCtx::load(b, dev_comm, queue_id, &rabi);
        let ep64 = U64 { lo: ep, hi: b.c_i32(0) };
        let my_sig_sh = b.shl_i32(my_node, 3);
        let my_sig_off = b.add_i32(sig_off, my_sig_sh);

        // Send RDMA signal to every remote node's same-rail peer
        let sv = b.begin_loop(&[(DType::I32, Opnd::I32(0))]);
        let vrn = sv[0];
        let done_s = b.cmp(CmpPred::Ge, CmpTy::I32, Opnd::Var(vrn), num_nodes);
        b.break_if(done_s);
        let rn = b.add_i32(Opnd::Var(vrn), 0i32);
        let ne_s = b.cmp(CmpPred::Ne, CmpTy::I32, rn, my_node);
        let is_rem = lane0_cond(b, ne_s);
        b.begin_if(is_rem);
        let rbase = b.mul_i32(rn, lsa_size);
        let peer = b.add_i32(rbase, lsa_rank);
        proxy.signal(b, &iw, my_sig_off, ep64, true, peer);
        b.end_if();
        let rn1 = b.add_i32(rn, 1i32);
        b.set_var(vrn, rn1);
        b.end_loop();

        // Wait for every remote node's reciprocal signal
        let wv = b.begin_loop(&[(DType::I32, Opnd::I32(0))]);
        let wrn = wv[0];
        let done_w = b.cmp(CmpPred::Ge, CmpTy::I32, Opnd::Var(wrn), num_nodes);
        b.break_if(done_w);
        let rn = b.add_i32(Opnd::Var(wrn), 0i32);
        let ne_w = b.cmp(CmpPred::Ne, CmpTy::I32, rn, my_node);
        let is_rem = lane0_cond(b, ne_w);
        b.begin_if(is_rem);
        let rsh = b.shl_i32(rn, 3);
        let r_sig_off = b.add_i32(sig_off, rsh);
        let sp = w.lsa_ptr(b, lsa_rank, r_sig_off);
        wait_window_signal_u64(b, sp, ep64);
        b.end_if();
        let rn1 = b.add_i32(rn, 1i32);
        b.set_var(wrn, rn1);
        b.end_loop();

        proxy.flush(b);
    });

    // Stage 3: final intra-node barrier + epoch bump
    let bar2_off = b.add_i32(bar_off, 128i32);
    b.begin_if(multi_gpu);
    cu_all_to_all_barrier(&mut b, &w, lsa_rank, lsa_size, bar2_off, ep, tid, false);
    b.end_if();
    with_lane0(&mut b, |b| {
        local_store_u32(b, ep_ptr, ep);
    });
    b.barrier();
    b.finish()
}

/// Single-kernel **Hierarchical 2-Stage Rail-Only Multi-Node All-to-All** (`N` nodes × `L` GPUs/node).
///
/// Launch: grid `(world_size, 1, 1)` CTAs, block `(256, 1, 1)` threads.
/// Requirement: `slab_bytes % 4096 == 0`.
fn build_proxy_hier_a2a(name: &str) -> Function {
    let abi = MoriCcoAbi::default();
    let rabi = MoriRdmaAbi::default();
    let mut b = FnBuilder::new(name, 256);

    b.arg("dev_comm", DType::Ptr, 0, 8);
    b.arg("win", DType::Ptr, 8, 8);
    b.arg("rank", DType::I32, 16, 4);
    b.arg("world_size", DType::I32, 20, 4);
    b.arg("lsa_rank", DType::I32, 24, 4);
    b.arg("lsa_size", DType::I32, 28, 4);
    b.arg("my_node", DType::I32, 32, 4);
    b.arg("num_nodes", DType::I32, 36, 4);
    b.arg("queue_id", DType::I32, 40, 4);
    b.arg("slab_bytes", DType::I32, 44, 4);
    b.arg("send_off", DType::I32, 48, 4);
    b.arg("stage_off", DType::I32, 52, 4);
    b.arg("recv_off", DType::I32, 56, 4);
    b.arg("bar_off", DType::I32, 60, 4);
    b.arg("sig_off", DType::I32, 64, 4);
    b.arg("epoch_off", DType::I32, 68, 4);

    let dev_comm = b.let_(Op::KernargPtr { offset: 0 });
    let win_ptr = b.let_(Op::KernargPtr { offset: 8 });
    let rank = b.let_(Op::KernargI32 { offset: 16 });
    let world_size = b.let_(Op::KernargI32 { offset: 20 });
    let lsa_rank = b.let_(Op::KernargI32 { offset: 24 });
    let lsa_size = b.let_(Op::KernargI32 { offset: 28 });
    let my_node = b.let_(Op::KernargI32 { offset: 32 });
    let num_nodes = b.let_(Op::KernargI32 { offset: 36 });
    let queue_id = b.let_(Op::KernargI32 { offset: 40 });
    let slab_bytes = b.let_(Op::KernargI32 { offset: 44 });
    let send_off = b.let_(Op::KernargI32 { offset: 48 });
    let stage_off = b.let_(Op::KernargI32 { offset: 52 });
    let recv_off = b.let_(Op::KernargI32 { offset: 56 });
    let bar_off = b.let_(Op::KernargI32 { offset: 60 });
    let sig_off = b.let_(Op::KernargI32 { offset: 64 });
    let epoch_off = b.let_(Op::KernargI32 { offset: 68 });

    let tid = b.let_(Op::WorkitemId);
    let lane = Lane::from_tid(&mut b, tid);
    let bid = b.let_(Op::WorkgroupIdX); // destination world rank `0..world_size-1`

    let w = Window::load(&mut b, win_ptr, &abi);

    // Decompose `bid = d_node * lsa_size + d_lsa` (wave-uniform loop over small `num_nodes`)
    let dv = b.begin_loop(&[(DType::I32, Opnd::I32(0)), (DType::I32, Opnd::Val(bid))]);
    let (v_dn, v_dl) = (dv[0], dv[1]);
    let lt = b.cmp(CmpPred::Lt, CmpTy::I32, Opnd::Var(v_dl), lsa_size);
    b.break_if(lt);
    let ndn = b.add_i32(Opnd::Var(v_dn), 1i32);
    let ndl = b.bin(BinOp::SubU32, Opnd::Var(v_dl), lsa_size);
    b.set_var(v_dn, ndn);
    b.set_var(v_dl, ndl);
    b.end_loop();
    let d_node = {
        let v = b.add_i32(Opnd::Var(v_dn), 0i32);
        let u = b.read_first_lane(v);
        b.bitcast_i32(u)
    };
    let d_lsa = {
        let v = b.add_i32(Opnd::Var(v_dl), 0i32);
        let u = b.read_first_lane(v);
        b.bitcast_i32(u)
    };

    // Stage 1: Intra-node xGMI P2P copy (`local.send[bid]` -> local peer `recv[rank]` OR `stage[d_node][lsa_rank]`)
    let src_ptr = w.lsa_ptr_indexed(&mut b, lsa_rank, send_off, bid, slab_bytes);
    let is_local_node = b.cmp(CmpPred::Eq, CmpTy::I32, d_node, my_node);
    let node_slab = b.mul_i32(lsa_size, slab_bytes);
    let stage_dst_off = b.bind_i32(
        ev(stage_off) + ev(d_node) * ev(node_slab) + ev(lsa_rank) * ev(slab_bytes),
    );
    let recv_dst_off = b.bind_i32(ev(recv_off) + ev(rank) * ev(slab_bytes));
    let dst_off_r = b.let_(Op::Select {
        ty: DType::I32,
        cond: Opnd::Val(is_local_node),
        a: Opnd::Val(recv_dst_off),
        b: Opnd::Val(stage_dst_off),
    });
    let dst_off = {
        let u = b.read_first_lane(dst_off_r);
        b.bitcast_i32(u)
    };
    let dst_ptr = w.lsa_ptr(&mut b, d_lsa, dst_off);

    cu_copy_b128(&mut b, src_ptr, dst_ptr, slab_bytes, tid, 256, true);
    b.wait_vm(0);
    b.barrier();

    // Last-CTA election for Stage 2 (intra-node barrier -> same-rail RDMA put+signal -> wait -> flush -> final barrier)
    let is_w0 = b.bind_cond(lane.wave().eq(0));
    b.begin_if(is_w0);
    with_lane0(&mut b, |b| {
        let done_off = b.add_i32(bar_off, 64i32);
        let done_ptr = w.lsa_ptr(b, lsa_rank, done_off);
        let done_old = b.atomic_global(AtomicOp::AddU32, done_ptr, 0, 1i32, true).unwrap();
        let done_old = b.read_first_lane(done_old);
        let done_seq = b.add_i32(done_old, 1i32);
        let all_done = b.cmp(CmpPred::Eq, CmpTy::I32, done_seq, world_size);
        b.begin_if(all_done);
        {
            let neg_w = b.bin(BinOp::SubU32, 0i32, world_size);
            b.atomic_global(AtomicOp::AddU32, done_ptr, 0, neg_w, false);
            b.exec_all();

            let w_b = Window::load(b, win_ptr, &abi);
            let (ep, ep_ptr) = call_epoch(b, &w_b, lsa_rank, epoch_off);
            let multi_gpu = b.cmp(CmpPred::Gt, CmpTy::I32, lsa_size, 1i32);
            b.begin_if(multi_gpu);
            cu_all_to_all_barrier(b, &w_b, lsa_rank, lsa_size, bar_off, ep, tid, false);
            b.end_if();

            // Stage 2: Inter-node Same-Rail GPUDirect RDMA Put+Signal (one contiguous `L * slab_bytes` per remote node!)
            with_lane0(b, |b| {
                let iw = IbgdaWin::load(b, win_ptr, &rabi);
                let proxy = ProxyCtx::load(b, dev_comm, queue_id, &rabi);
                let ep64 = U64 { lo: ep, hi: b.c_i32(0) };
                let my_sig_sh = b.shl_i32(my_node, 3);
                let my_sig_off = b.add_i32(sig_off, my_sig_sh);
                let my_node_off = b.mul_i32(my_node, node_slab);
                let rdma_dst_off = b.add_i32(recv_off, my_node_off);

                // Post RDMA Put+Signal to every remote node's same-rail peer
                let sv = b.begin_loop(&[(DType::I32, Opnd::I32(0))]);
                let vrn = sv[0];
                let done_s = b.cmp(CmpPred::Ge, CmpTy::I32, Opnd::Var(vrn), num_nodes);
                b.break_if(done_s);
                let rn = b.add_i32(Opnd::Var(vrn), 0i32);
                let ne_s = b.cmp(CmpPred::Ne, CmpTy::I32, rn, my_node);
                let is_rem = lane0_cond(b, ne_s);
                b.begin_if(is_rem);
                let rbase = b.mul_i32(rn, lsa_size);
                let rail_peer = b.add_i32(rbase, lsa_rank);
                let rn_off = b.mul_i32(rn, node_slab);
                let rdma_src_off = b.add_i32(stage_off, rn_off);
                proxy.put_signal(
                    b,
                    &iw,
                    rdma_dst_off,
                    &iw,
                    rdma_src_off,
                    node_slab,
                    &iw,
                    my_sig_off,
                    ep64,
                    true,
                    rail_peer,
                );
                b.end_if();
                let rn1 = b.add_i32(rn, 1i32);
                b.set_var(vrn, rn1);
                b.end_loop();

                // Wait for every remote node's reciprocal RDMA Put+Signal
                let wv = b.begin_loop(&[(DType::I32, Opnd::I32(0))]);
                let wrn = wv[0];
                let done_w = b.cmp(CmpPred::Ge, CmpTy::I32, Opnd::Var(wrn), num_nodes);
                b.break_if(done_w);
                let rn = b.add_i32(Opnd::Var(wrn), 0i32);
                let ne_w = b.cmp(CmpPred::Ne, CmpTy::I32, rn, my_node);
                let is_rem = lane0_cond(b, ne_w);
                b.begin_if(is_rem);
                let rsh = b.shl_i32(rn, 3);
                let r_sig_off = b.add_i32(sig_off, rsh);
                let sp = w_b.lsa_ptr(b, lsa_rank, r_sig_off);
                wait_window_signal_u64(b, sp, ep64);
                b.end_if();
                let rn1 = b.add_i32(rn, 1i32);
                b.set_var(wrn, rn1);
                b.end_loop();

                proxy.flush(b);
            });

            // Final intra-node barrier ensures every GPU's remote RDMA recv landed before kernel exits
            let bar2_off = b.add_i32(bar_off, 128i32);
            b.begin_if(multi_gpu);
            cu_all_to_all_barrier(b, &w_b, lsa_rank, lsa_size, bar2_off, ep, tid, false);
            b.end_if();
            with_lane0(b, |b| {
                local_store_u32(b, ep_ptr, ep);
            });
            b.exec_set(1);
        }
        b.end_if();
    });
    b.end_if();
    b.barrier();
    b.finish()
}

/// Direct GPU-initiated Pensando Ionic / AMD Pollara IBGDA Put + Signal + Doorbell + Quiet.
///
/// - `fast = false`: multi-producer locked baseline (`reserve_wqe` atomic + `ATOMIC_FA` + `postSendLock`).
/// - `fast = true`: single-owner batch fast path (`post_batch_put_inline_signal`: 0 atomics, 0 locks,
///   6× `global_store_dwordx4` B128 WQE stores, 1× `buffer_wbl2 sc0 sc1`, 1× 64-bit PCIe MMIO doorbell).
///
/// Launch: grid `(1, 1, 1)`, block `(64, 1, 1)`.
fn build_ionic_put_signal(name: &str, ccqe: bool, fast: bool) -> Function {
    let abi = MoriCcoAbi::default();
    let rabi = MoriRdmaAbi::default();
    let mut b = FnBuilder::new(name, 64);

    b.arg("dev_comm", DType::Ptr, 0, 8);
    b.arg("win", DType::Ptr, 8, 8);
    b.arg("lsa_rank", DType::I32, 16, 4);
    b.arg("peer_rank", DType::I32, 20, 4);
    b.arg("qp_idx", DType::I32, 24, 4);
    b.arg("src_off", DType::I32, 28, 4);
    b.arg("dst_off", DType::I32, 32, 4);
    b.arg("bytes", DType::I32, 36, 4);
    b.arg("sig_off", DType::I32, 40, 4);
    b.arg("epoch_off", DType::I32, 44, 4);
    b.arg("wait_peer", DType::I32, 48, 4);
    b.arg("do_flush", DType::I32, 52, 4);

    let dev_comm = b.let_(Op::KernargPtr { offset: 0 });
    let win_ptr = b.let_(Op::KernargPtr { offset: 8 });
    let lsa_rank = b.let_(Op::KernargI32 { offset: 16 });
    let peer_rank = b.let_(Op::KernargI32 { offset: 20 });
    let qp_idx = b.let_(Op::KernargI32 { offset: 24 });
    let src_off = b.let_(Op::KernargI32 { offset: 28 });
    let dst_off = b.let_(Op::KernargI32 { offset: 32 });
    let bytes = b.let_(Op::KernargI32 { offset: 36 });
    let sig_off = b.let_(Op::KernargI32 { offset: 40 });
    let epoch_off = b.let_(Op::KernargI32 { offset: 44 });
    let wait_peer = b.let_(Op::KernargI32 { offset: 48 });
    let do_flush = b.let_(Op::KernargI32 { offset: 52 });

    with_lane0(&mut b, |b| {
        let w = Window::load(b, win_ptr, &abi);
        let iw = IbgdaWin::load(b, win_ptr, &rabi);
        let ep_dev = IonicEndpoint::load(b, dev_comm, peer_rank, qp_idx, &rabi);
        let (ep, ep_ptr) = call_epoch(b, &w, lsa_rank, epoch_off);
        let ep64 = U64 { lo: ep, hi: b.c_i32(0) };

        let laddr = iw.mr_addr(b, src_off);
        let raddr = iw.mr_addr(b, dst_off);
        let sig_raddr = iw.mr_addr(b, sig_off);
        let rkey = iw.rkey(b, peer_rank);

        let end_idx = if fast {
            ep_dev.post_batch_put_inline_signal(
                b, laddr, iw.lkey, raddr, rkey, bytes, sig_raddr, rkey, ep64, ccqe, &rabi,
            )
        } else {
            let idx0 = ep_dev.reserve_wqe(b, 2, &rabi);
            ep_dev.ensure_sq_credit(b, idx0, 2, ccqe, &rabi);
            let idx1 = b.add_i32(idx0, 1i32);
            let idx2 = b.add_i32(idx0, 2i32);
            let _ = ep_dev.post_rdma_rw(b, idx0, false, false, laddr, iw.lkey, raddr, rkey, bytes);
            let one = U64 { lo: b.c_i32(1), hi: b.c_i32(0) };
            let dbr_val = ep_dev.post_atomic_fa(b, idx1, true, sig_raddr, rkey, one);
            ep_dev.ring_doorbell(b, dbr_val, idx2, &rabi);
            idx2
        };

        let wp = b.cmp(CmpPred::Ne, CmpTy::I32, wait_peer, 0i32);
        let do_w = lane0_cond(b, wp);
        b.begin_if(do_w);
        let local_sig = w.lsa_ptr(b, lsa_rank, sig_off);
        wait_window_signal_u64(b, local_sig, ep64);
        b.end_if();

        let fp = b.cmp(CmpPred::Ne, CmpTy::I32, do_flush, 0i32);
        let do_f = lane0_cond(b, fp);
        b.begin_if(do_f);
        ep_dev.quiet_until(b, end_idx, ccqe, &rabi);
        b.end_if();

        local_store_u32(b, ep_ptr, ep);
    });
    b.barrier();
    b.finish()
}

/// Direct GPU-initiated Pensando Ionic IBGDA **Single-Kernel Hierarchical 2-Stage Multi-Node All-to-All**.
///
/// Same 2-stage zero-Stage-3-copy architecture and exact 72-byte ABI as `mori_rdma_proxy_hier_a2a`,
/// replacing `ccoProxy` with direct GPU-to-NIC `IonicEndpoint::post_batch_put_inline_signal`
/// (zero CPU proxy thread, 0 atomics/locks on SQ, `B128` WQE stores, 1× `buffer_wbl2` + 1× doorbell).
fn build_ionic_hier_a2a(name: &str, ccqe: bool) -> Function {
    let abi = MoriCcoAbi::default();
    let rabi = MoriRdmaAbi::default();
    let mut b = FnBuilder::new(name, 256);

    b.arg("dev_comm", DType::Ptr, 0, 8);
    b.arg("win", DType::Ptr, 8, 8);
    b.arg("rank", DType::I32, 16, 4);
    b.arg("world_size", DType::I32, 20, 4);
    b.arg("lsa_rank", DType::I32, 24, 4);
    b.arg("lsa_size", DType::I32, 28, 4);
    b.arg("my_node", DType::I32, 32, 4);
    b.arg("num_nodes", DType::I32, 36, 4);
    b.arg("qp_idx", DType::I32, 40, 4);
    b.arg("slab_bytes", DType::I32, 44, 4);
    b.arg("send_off", DType::I32, 48, 4);
    b.arg("stage_off", DType::I32, 52, 4);
    b.arg("recv_off", DType::I32, 56, 4);
    b.arg("bar_off", DType::I32, 60, 4);
    b.arg("sig_off", DType::I32, 64, 4);
    b.arg("epoch_off", DType::I32, 68, 4);

    let dev_comm = b.let_(Op::KernargPtr { offset: 0 });
    let win_ptr = b.let_(Op::KernargPtr { offset: 8 });
    let rank = b.let_(Op::KernargI32 { offset: 16 });
    let world_size = b.let_(Op::KernargI32 { offset: 20 });
    let lsa_rank = b.let_(Op::KernargI32 { offset: 24 });
    let lsa_size = b.let_(Op::KernargI32 { offset: 28 });
    let my_node = b.let_(Op::KernargI32 { offset: 32 });
    let num_nodes = b.let_(Op::KernargI32 { offset: 36 });
    let qp_idx = b.let_(Op::KernargI32 { offset: 40 });
    let slab_bytes = b.let_(Op::KernargI32 { offset: 44 });
    let send_off = b.let_(Op::KernargI32 { offset: 48 });
    let stage_off = b.let_(Op::KernargI32 { offset: 52 });
    let recv_off = b.let_(Op::KernargI32 { offset: 56 });
    let bar_off = b.let_(Op::KernargI32 { offset: 60 });
    let sig_off = b.let_(Op::KernargI32 { offset: 64 });
    let epoch_off = b.let_(Op::KernargI32 { offset: 68 });

    let tid = b.let_(Op::WorkitemId);
    let lane = Lane::from_tid(&mut b, tid);
    let bid = b.let_(Op::WorkgroupIdX);

    let w = Window::load(&mut b, win_ptr, &abi);

    let dv = b.begin_loop(&[(DType::I32, Opnd::I32(0)), (DType::I32, Opnd::Val(bid))]);
    let (v_dn, v_dl) = (dv[0], dv[1]);
    let lt = b.cmp(CmpPred::Lt, CmpTy::I32, Opnd::Var(v_dl), lsa_size);
    b.break_if(lt);
    let ndn = b.add_i32(Opnd::Var(v_dn), 1i32);
    let ndl = b.bin(BinOp::SubU32, Opnd::Var(v_dl), lsa_size);
    b.set_var(v_dn, ndn);
    b.set_var(v_dl, ndl);
    b.end_loop();
    let d_node = {
        let v = b.add_i32(Opnd::Var(v_dn), 0i32);
        let u = b.read_first_lane(v);
        b.bitcast_i32(u)
    };
    let d_lsa = {
        let v = b.add_i32(Opnd::Var(v_dl), 0i32);
        let u = b.read_first_lane(v);
        b.bitcast_i32(u)
    };

    // Stage 1: Intra-node xGMI P2P push16 (CachePolicy::SYSTEM -> globally visible in HBM across all 8 XCDs!)
    let src_ptr = w.lsa_ptr_indexed(&mut b, lsa_rank, send_off, bid, slab_bytes);
    let is_local_node = b.cmp(CmpPred::Eq, CmpTy::I32, d_node, my_node);
    let node_slab = b.mul_i32(lsa_size, slab_bytes);
    let stage_dst_off = b.bind_i32(
        ev(stage_off) + ev(d_node) * ev(node_slab) + ev(lsa_rank) * ev(slab_bytes),
    );
    let recv_dst_off = b.bind_i32(ev(recv_off) + ev(rank) * ev(slab_bytes));
    let dst_off_r = b.let_(Op::Select {
        ty: DType::I32,
        cond: Opnd::Val(is_local_node),
        a: Opnd::Val(recv_dst_off),
        b: Opnd::Val(stage_dst_off),
    });
    let dst_off = {
        let u = b.read_first_lane(dst_off_r);
        b.bitcast_i32(u)
    };
    let dst_ptr = w.lsa_ptr(&mut b, d_lsa, dst_off);

    cu_copy_b128(&mut b, src_ptr, dst_ptr, slab_bytes, tid, 256, true);
    b.wait_vm(0);
    b.barrier();

    let is_w0 = b.bind_cond(lane.wave().eq(0));
    b.begin_if(is_w0);
    with_lane0(&mut b, |b| {
        let done_off = b.add_i32(bar_off, 64i32);
        let done_ptr = w.lsa_ptr(b, lsa_rank, done_off);
        let done_old = b.atomic_global(AtomicOp::AddU32, done_ptr, 0, 1i32, true).unwrap();
        let done_old = b.read_first_lane(done_old);
        let done_seq = b.add_i32(done_old, 1i32);
        let all_done = b.cmp(CmpPred::Eq, CmpTy::I32, done_seq, world_size);
        b.begin_if(all_done);
        {
            let neg_w = b.bin(BinOp::SubU32, 0i32, world_size);
            b.atomic_global(AtomicOp::AddU32, done_ptr, 0, neg_w, false);
            b.exec_all();

            let w_b = Window::load(b, win_ptr, &abi);
            let (ep, ep_ptr) = call_epoch(b, &w_b, lsa_rank, epoch_off);
            let multi_gpu = b.cmp(CmpPred::Gt, CmpTy::I32, lsa_size, 1i32);
            b.begin_if(multi_gpu);
            cu_all_to_all_barrier(b, &w_b, lsa_rank, lsa_size, bar_off, ep, tid, false);
            b.end_if();

            // Stage 2: Direct GPU-Initiated Ionic IBGDA Single-Owner Batch Fast Path!
            with_lane0(b, |b| {
                let iw = IbgdaWin::load(b, win_ptr, &rabi);
                let ep64 = U64 { lo: ep, hi: b.c_i32(0) };
                let my_sig_sh = b.shl_i32(my_node, 3);
                let my_sig_off = b.add_i32(sig_off, my_sig_sh);
                let sig_raddr = iw.mr_addr(b, my_sig_off);
                let my_node_off = b.mul_i32(my_node, node_slab);
                let rdma_dst_off = b.add_i32(recv_off, my_node_off);
                let raddr = iw.mr_addr(b, rdma_dst_off);

                // Post direct IBGDA RDMA Write + Inline Signal to every remote node's same-rail peer
                let sv = b.begin_loop(&[(DType::I32, Opnd::I32(0))]);
                let vrn = sv[0];
                let done_s = b.cmp(CmpPred::Ge, CmpTy::I32, Opnd::Var(vrn), num_nodes);
                b.break_if(done_s);
                let rn = b.add_i32(Opnd::Var(vrn), 0i32);
                let ne_s = b.cmp(CmpPred::Ne, CmpTy::I32, rn, my_node);
                let is_rem = lane0_cond(b, ne_s);
                b.begin_if(is_rem);
                let rbase = b.mul_i32(rn, lsa_size);
                let rail_peer = b.add_i32(rbase, lsa_rank);
                let rn_off = b.mul_i32(rn, node_slab);
                let rdma_src_off = b.add_i32(stage_off, rn_off);
                let laddr = iw.mr_addr(b, rdma_src_off);
                let rkey = iw.rkey(b, rail_peer);
                let ep_dev = IonicEndpoint::load(b, dev_comm, rail_peer, qp_idx, &rabi);
                let _ = ep_dev.post_batch_put_inline_signal(
                    b, laddr, iw.lkey, raddr, rkey, node_slab, sig_raddr, rkey, ep64, ccqe, &rabi,
                );
                b.end_if();
                let rn1 = b.add_i32(rn, 1i32);
                b.set_var(vrn, rn1);
                b.end_loop();

                // Wait for every remote node's reciprocal signal AND drain our outgoing QP CQ (Hazard #6!)
                let wv = b.begin_loop(&[(DType::I32, Opnd::I32(0))]);
                let wrn = wv[0];
                let done_w = b.cmp(CmpPred::Ge, CmpTy::I32, Opnd::Var(wrn), num_nodes);
                b.break_if(done_w);
                let rn = b.add_i32(Opnd::Var(wrn), 0i32);
                let ne_w = b.cmp(CmpPred::Ne, CmpTy::I32, rn, my_node);
                let is_rem = lane0_cond(b, ne_w);
                b.begin_if(is_rem);
                let rsh = b.shl_i32(rn, 3);
                let r_sig_off = b.add_i32(sig_off, rsh);
                let sp = w_b.lsa_ptr(b, lsa_rank, r_sig_off);
                wait_window_signal_u64(b, sp, ep64);
                let rbase = b.mul_i32(rn, lsa_size);
                let rail_peer = b.add_i32(rbase, lsa_rank);
                let ep_dev = IonicEndpoint::load(b, dev_comm, rail_peer, qp_idx, &rabi);
                let tgt = amdgpu_stage::mori_rdma::load_u32_sys(b, ep_dev.wq_ptr, rabi.wq_post_idx);
                ep_dev.quiet_until(b, tgt, ccqe, &rabi);
                b.end_if();
                let rn1 = b.add_i32(rn, 1i32);
                b.set_var(wrn, rn1);
                b.end_loop();
            });

            let bar2_off = b.add_i32(bar_off, 128i32);
            b.begin_if(multi_gpu);
            cu_all_to_all_barrier(b, &w_b, lsa_rank, lsa_size, bar2_off, ep, tid, false);
            b.end_if();
            with_lane0(b, |b| {
                local_store_u32(b, ep_ptr, ep);
            });
            b.exec_set(1);
        }
        b.end_if();
    });
    b.end_if();
    b.barrier();
    b.finish()
}
