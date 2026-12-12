//! 1-block Mori CCO SDMA/LSA phase kernels for `gemm_a2a` (`drain`, `scatter`) and
//! `a2a_gemm` (`arm`, `push`, `barrier0`, `barrier1`).
//!
//! One compiled `.co` serves all ranks `0..world_size` and all shapes via runtime kernargs.

use amdgpu_dsl::{BinOp, CmpPred, CmpTy, DType, FnBuilder, Function, Op, Opnd, ValueId};
use amdgpu_stage::mori_cco::{
    call_epoch, local_store_u32, post_credit, signal_load_u32, signal_store_u32,
    spin_reach_u32, wait_credit, with_lane0, with_mask_lo, MoriCcoAbi, SdmaCtx, Window,
};
use amdgpu_tile::ev;

pub fn by_name(name: &str) -> Option<Function> {
    match name {
        "mori_a2a_sdma_drain" => Some(build_gemm_a2a_phase(name, false)),
        "mori_a2a_sdma_scatter" => Some(build_gemm_a2a_phase(name, true)),
        "mori_a2a_gemm_arm" => Some(build_a2a_gemm_arm(name)),
        "mori_a2a_gemm_push" => Some(build_a2a_gemm_push(name)),
        "mori_a2a_gemm_barrier0" => Some(build_a2a_gemm_barrier(name, 0, false)),
        "mori_a2a_gemm_barrier1" => Some(build_a2a_gemm_barrier(name, 1, true)),
        _ => None,
    }
}

/// Modulo for small positive `q` (`1` -> 0; general power-of-two or small `q` via fast path).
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

fn all_mask_lo(b: &mut FnBuilder, tid: ValueId, ws: ValueId) -> ValueId {
    let lt = b.cmp(CmpPred::Lt, CmpTy::U32, tid, ws);
    b.ballot(lt).0
}

/// `gemm_a2a` 1-block SDMA phase kernel (`pushes = false`: `drain`; `pushes = true`: `scatter`).
///
/// Exact match to `mori/ops/gemm_a2a/kernels_sdma.py` over Mori's `A2aConfig` window layout.
pub fn build_gemm_a2a_phase(name: &str, pushes: bool) -> Function {
    let abi = MoriCcoAbi::default();
    let mut b = FnBuilder::new(name, 64);
    b.arg("dev_comm", DType::Ptr, 0, 8);
    b.arg("win", DType::Ptr, 8, 8);
    b.arg("rank", DType::I32, 16, 4);
    b.arg("world_size", DType::I32, 20, 4);
    b.arg("queues", DType::I32, 24, 4);
    b.arg("start_off", DType::I32, 28, 4);
    b.arg("flag_off", DType::I32, 32, 4);
    b.arg("credit_off", DType::I32, 36, 4);
    b.arg("staging_off", DType::I32, 40, 4);
    b.arg("my_recv_slot", DType::I32, 44, 4);
    b.arg("slab_bytes", DType::I32, 48, 4);
    b.arg("cap_slab_bytes", DType::I32, 52, 4);
    b.arg("war_credit", DType::I32, 56, 4);

    let dc = b.let_(Op::KernargPtr { offset: 0 });
    let win_ptr = b.let_(Op::KernargPtr { offset: 8 });
    let rank = b.let_(Op::KernargI32 { offset: 16 });
    let ws = b.let_(Op::KernargI32 { offset: 20 });
    let queues = b.let_(Op::KernargI32 { offset: 24 });
    let start_off = b.let_(Op::KernargI32 { offset: 28 });
    let flag_off = b.let_(Op::KernargI32 { offset: 32 });
    let credit_off = b.let_(Op::KernargI32 { offset: 36 });
    let staging_off = b.let_(Op::KernargI32 { offset: 40 });
    let my_recv_slot = b.let_(Op::KernargI32 { offset: 44 });
    let slab_bytes = b.let_(Op::KernargI32 { offset: 48 });
    let cap_slab_bytes = b.let_(Op::KernargI32 { offset: 52 });
    let war_credit = b.let_(Op::KernargI32 { offset: 56 });
    let tid = b.let_(Op::WorkitemId);

    let w = Window::load(&mut b, win_ptr, &abi);
    let sdma = SdmaCtx::load(&mut b, dc, &abi);
    let (flag, flag_ptr) = call_epoch(&mut b, &w, rank, flag_off);
    let pmask = peer_mask_lo(&mut b, tid, ws, rank);
    let amask = all_mask_lo(&mut b, tid, ws);

    with_mask_lo(&mut b, pmask, |b| {
        let qid = qid_for(b, tid, queues);
        if pushes {
            let use_wc = b.cmp(CmpPred::Ne, CmpTy::I32, war_credit, 0i32);
            b.begin_if(use_wc);
            post_credit(b, &w, rank, tid, credit_off, flag);
            wait_credit(b, &w, rank, tid, credit_off, flag);
            b.end_if();

            let dst = w.lsa_ptr(b, tid, my_recv_slot);
            let src = w.lsa_ptr_indexed(b, rank, staging_off, tid, cap_slab_bytes);
            sdma.put(b, tid, qid, dst, src, slab_bytes, false, Some(pmask));
        }
        sdma.quiet_queue(b, tid, qid);
    });

    // Wait for SDMA drain to complete before publishing arrival flags (`sc0 sc1`).
    // Payload bytes were moved by the SDMA engine (not this CU), so no whole-L2 `buffer_wbl2` is needed.
    b.wait_vm(0);

    with_mask_lo(&mut b, amask, |b| {
        let r4 = b.shl_i32(rank, 2);
        let peer_base = w.lsa_ptr(b, tid, start_off);
        let peer_slot = b.ptr_add(peer_base, r4);
        let peer_slot = b.remote_ptr(peer_slot, "mori a2a arrival store");
        signal_store_u32(b, peer_slot, flag);

        let t4 = b.shl_i32(tid, 2);
        let self_base = w.lsa_ptr(b, rank, start_off);
        let self_slot = b.ptr_add(self_base, t4);
        let self_slot = b.remote_ptr(self_slot, "mori a2a arrival wait");
        spin_reach_u32(b, self_slot, flag);
    });

    b.barrier();
    with_lane0(&mut b, |b| {
        local_store_u32(b, flag_ptr, flag);
    });

    b.finish()
}

fn declare_a2a_gemm_phase_abi(b: &mut FnBuilder) -> (ValueId, ValueId, ValueId, ValueId, ValueId, ValueId, ValueId, ValueId, ValueId, ValueId, ValueId, ValueId, ValueId) {
    b.arg("dev_comm", DType::Ptr, 0, 8);
    b.arg("win", DType::Ptr, 8, 8);
    b.arg("rank", DType::I32, 16, 4);
    b.arg("world_size", DType::I32, 20, 4);
    b.arg("queues", DType::I32, 24, 4);
    b.arg("epoch_off", DType::I32, 28, 4);
    b.arg("sig_base_off", DType::I32, 32, 4);
    b.arg("bar_off", DType::I32, 36, 4);
    b.arg("send_off", DType::I32, 40, 4);
    b.arg("my_recv_slot", DType::I32, 44, 4);
    b.arg("slab_bytes", DType::I32, 48, 4);
    b.arg("chunks", DType::I32, 52, 4);
    b.arg("chunk_bytes", DType::I32, 56, 4);

    let dc = b.let_(Op::KernargPtr { offset: 0 });
    let win_ptr = b.let_(Op::KernargPtr { offset: 8 });
    let rank = b.let_(Op::KernargI32 { offset: 16 });
    let ws = b.let_(Op::KernargI32 { offset: 20 });
    let queues = b.let_(Op::KernargI32 { offset: 24 });
    let epoch_off = b.let_(Op::KernargI32 { offset: 28 });
    let sig_base_off = b.let_(Op::KernargI32 { offset: 32 });
    let bar_off = b.let_(Op::KernargI32 { offset: 36 });
    let send_off = b.let_(Op::KernargI32 { offset: 40 });
    let my_recv_slot = b.let_(Op::KernargI32 { offset: 44 });
    let slab_bytes = b.let_(Op::KernargI32 { offset: 48 });
    let chunks = b.let_(Op::KernargI32 { offset: 52 });
    let chunk_bytes = b.let_(Op::KernargI32 { offset: 56 });
    (dc, win_ptr, rank, ws, queues, epoch_off, sig_base_off, bar_off, send_off, my_recv_slot, slab_bytes, chunks, chunk_bytes)
}

fn snapshot_sig_base(b: &mut FnBuilder, sdma: &SdmaCtx, w: &Window, rank: ValueId, sig_base_off: ValueId, src: ValueId, qid: ValueId) {
    let slot = sdma.signal_slot(b, src, qid);
    let now = signal_load_u32(b, slot);
    let base = w.lsa_ptr(b, rank, sig_base_off);
    let off = b.shl_i32(src, 2);
    let dst = b.ptr_add(base, off);
    let dst = b.remote_ptr(dst, "mori a2a_gemm sig_base[src]");
    local_store_u32(b, dst, now);
}

/// `a2a_gemm` `arm`: snapshots current SDMA signal counters into `sig_base[peer]`.
pub fn build_a2a_gemm_arm(name: &str) -> Function {
    let abi = MoriCcoAbi::default();
    let mut b = FnBuilder::new(name, 64);
    let (dc, win_ptr, rank, ws, queues, _, sig_base_off, _, _, _, _, _, _) = declare_a2a_gemm_phase_abi(&mut b);
    let tid = b.let_(Op::WorkitemId);
    let w = Window::load(&mut b, win_ptr, &abi);
    let sdma = SdmaCtx::load(&mut b, dc, &abi);
    let pmask = peer_mask_lo(&mut b, tid, ws, rank);
    let my_qid = qid_for(&mut b, rank, queues);

    with_mask_lo(&mut b, pmask, |b| {
        snapshot_sig_base(b, &sdma, &w, rank, sig_base_off, tid, my_qid);
    });
    b.finish()
}

/// `a2a_gemm` `push` (split path): posts `chunks` bands with remote atomic signal, then drains.
pub fn build_a2a_gemm_push(name: &str) -> Function {
    let abi = MoriCcoAbi::default();
    let mut b = FnBuilder::new(name, 64);
    let (dc, win_ptr, rank, ws, queues, _, _, _, send_off, my_recv_slot, slab_bytes, chunks, chunk_bytes) = declare_a2a_gemm_phase_abi(&mut b);
    let tid = b.let_(Op::WorkitemId);
    let w = Window::load(&mut b, win_ptr, &abi);
    let sdma = SdmaCtx::load(&mut b, dc, &abi);
    let pmask = peer_mask_lo(&mut b, tid, ws, rank);

    // Ensure caller's send writes are visible to SDMA before posting.
    b.fence_system_release();

    with_mask_lo(&mut b, pmask, |b| {
        let qid = qid_for(b, tid, queues);
        let q = sdma.load_queue(b, tid, qid);
        let rsig = sdma.remote_signal_slot(b, tid, qid);
        let src_base = w.lsa_ptr_indexed(b, rank, send_off, tid, slab_bytes);
        let dst_base = w.lsa_ptr(b, tid, my_recv_slot);
        let vs = b.begin_loop(&[(DType::I32, Opnd::I32(0))]);
        let vc = vs[0];
        let done = b.cmp(CmpPred::Ge, CmpTy::I32, Opnd::Var(vc), chunks);
        b.break_if(done);
        let coff = b.bind_i32(amdgpu_dsl::varx(vc) * ev(chunk_bytes));
        let src = b.ptr_add(src_base, coff);
        let src = b.remote_ptr(src, "mori a2a_gemm push src");
        let dst = b.ptr_add(dst_base, coff);
        let dst = b.remote_ptr(dst, "mori a2a_gemm push dst");
        sdma.put_loaded(b, &q, Some(rsig), dst, src, chunk_bytes, Some(pmask));
        let nxt = b.add_i32(Opnd::Var(vc), 1i32);
        b.set_var(vc, nxt);
        b.end_loop();
        sdma.quiet_queue(b, tid, qid);
    });
    b.finish()
}

/// `a2a_gemm` `barrier0` (`which=0, bump=false`) and `barrier1` (`which=1, bump=true`).
pub fn build_a2a_gemm_barrier(name: &str, which: i32, bump: bool) -> Function {
    let abi = MoriCcoAbi::default();
    let mut b = FnBuilder::new(name, 64);
    let (dc, win_ptr, rank, ws, queues, epoch_off, sig_base_off, bar_off, _, _, _, _, _) = declare_a2a_gemm_phase_abi(&mut b);
    let tid = b.let_(Op::WorkitemId);
    let w = Window::load(&mut b, win_ptr, &abi);
    let sdma = SdmaCtx::load(&mut b, dc, &abi);
    let (ep, epoch_ptr) = call_epoch(&mut b, &w, rank, epoch_off);
    let pmask = peer_mask_lo(&mut b, tid, ws, rank);
    let my_qid = qid_for(&mut b, rank, queues);

    // MAX_WORLD = 8 -> which * 8 * 4 = which * 32
    let bar_which_off = b.add_i32(bar_off, which * 32);

    if bump {
        // Re-arm sig_base BEFORE telling peers this call is over (prevents racing with next call's band 0).
        with_mask_lo(&mut b, pmask, |b| {
            snapshot_sig_base(b, &sdma, &w, rank, sig_base_off, tid, my_qid);
        });
    }

    // Drain snapshot stores before publishing barrier flags (`sc0 sc1`); no whole-L2 writeback needed.
    b.wait_vm(0);

    with_mask_lo(&mut b, pmask, |b| {
        let r4 = b.shl_i32(rank, 2);
        let peer_bar_base = w.lsa_ptr(b, tid, bar_which_off);
        let peer_slot = b.ptr_add(peer_bar_base, r4);
        let peer_slot = b.remote_ptr(peer_slot, "mori a2a_gemm bar store");
        signal_store_u32(b, peer_slot, ep);

        let t4 = b.shl_i32(tid, 2);
        let self_bar_base = w.lsa_ptr(b, rank, bar_which_off);
        let self_slot = b.ptr_add(self_bar_base, t4);
        let self_slot = b.remote_ptr(self_slot, "mori a2a_gemm bar wait");
        spin_reach_u32(b, self_slot, ep);
    });

    b.barrier();
    if bump {
        with_lane0(&mut b, |b| {
            local_store_u32(b, epoch_ptr, ep);
        });
    }
    b.finish()
}
