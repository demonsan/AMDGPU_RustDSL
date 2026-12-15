//! Native `gfx950` device-side cross-node RDMA primitives for Mori CCO scale-out.
//!
//! Directly binary-compatible with live Mori host objects (`mori/cco/cco.hpp`,
//! `mori/cco/cco_scale_out.hpp`, `mori/cco/proxy/queue/device_to_host_queue.hip.hpp`,
//! `mori/core/transport/rdma/core_device_types.hpp`, and
//! `mori/core/transport/rdma/providers/ionic/ionic_fw.h`).
//!
//! Provides **both** Mori CCO cross-node RDMA device transports over one shared
//! [`IbgdaWin`] window ABI (`peerRkeys`, `lkey`, `iovaBias`):
//!
//! 1. **[`ProxyCtx`] (`ccoProxy` SPSC GPU→Host-Proxy RDMA over KIWI LL8 ring)**:
//!    - Zero-copy GPUDirect RDMA data plane (`ibv_reg_dmabuf_mr` GPU HBM windows),
//!      host-memory CQ/SQ rings — works on every Pollara / Mellanox / Broadcom NIC
//!      cluster **without requiring `amd-peermem` or dmabuf CQ rings** (e.g. multi-node
//!      MI355X clusters with 8× 400 Gb/s AMD Pollara `ionic_0..ionic_7`).
//!    - Lock-free 64-byte LL8 ring lines (`global_store_dwordx4 ... sc0 sc1`):
//!      `put` (1 line), `put_signal` (2 lines, fused RDMA Write + WindowSignal),
//!      `signal` (1 line), `put_value` (1 line), `flush` (ticket + 1 line + spin).
//! 2. **[`IonicEndpoint`] (`ccoGda` direct GPU-initiated IBGDA for AMD Pollara / Pensando Ionic)**:
//!    - Direct 64-byte big-endian `ionic_v1_wqe` posting (`RDMA_WRITE`, `RDMA_READ`,
//!      `WRITE_INLINE`, `ATOMIC_FA`), serialized system-scope 64-bit doorbell ring,
//!      and both collapsed CQ (`IONIC_CCQE`) and ring CQ (`ionic_v1_cqe`) completion polling.
//!
//! All struct offsets are centralized in [`MoriRdmaAbi`] and fail-closed verified at
//! runtime against the installed Mori headers by `amdgpu_jit.mori_rdma.verify_mori_rdma_abi()`.

use amdgpu_dsl::{
    AtomicOp, BinOp, CachePolicy, CmpPred, CmpTy, DType, FnBuilder, MemTy, Op, Opnd, ValueId,
};

use crate::mori_cco::{acquire_lock, U64};

// ── ccoProxy opcodes (mori::cco::ccoProxyOp) ─────────────────────────────────
pub const CCO_PROXY_OP_PUT: i32 = 0;
pub const CCO_PROXY_OP_PUT_SIGNAL: i32 = 1;
pub const CCO_PROXY_OP_SIGNAL: i32 = 2;
pub const CCO_PROXY_OP_FLUSH: i32 = 3;
pub const CCO_PROXY_OP_PUT_VALUE: i32 = 4;
pub const CCO_PROXY_OP_PUT_VALUE_SIGNAL: i32 = 5;

// ── Pensando Ionic WQE / CQE constants (ionic_fw.h) ──────────────────────────
pub const IONIC_V2_OP_RDMA_READ: i32 = 0x02;
pub const IONIC_V2_OP_ATOMIC_CS: i32 = 0x04;
pub const IONIC_V2_OP_ATOMIC_FA: i32 = 0x05;
pub const IONIC_V2_OP_RDMA_WRITE: i32 = 0x21;

/// Big-endian 16-bit WQE flags (`HTOBE16(IONIC_V1_FLAG_*)`).
pub const IONIC_FLAG_COLOR_BE16: i32 = 0x1000;
pub const IONIC_FLAG_SIG_BE16: i32 = 0x0800;
pub const IONIC_FLAG_INL_BE16: i32 = 0x0400;

/// CQE `qid_type_flags` bits (host order after BE32TOH).
pub const IONIC_CQE_COLOR: i32 = 0x1;
pub const IONIC_CQE_ERROR: i32 = 0x2;

/// Machine-verified byte offsets of Mori CCO scale-out (`ccoProxy` + `ccoGda` Ionic) structs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoriRdmaAbi {
    // ccoWindowDevice::ibgdaWin (inside ccoWindowDevice)
    pub win_ibgda: u32,
    pub ibgda_win_peer_rkeys: u32,
    pub ibgda_win_lkey: u32,
    pub ibgda_win_iova_bias: u32,

    // ccoDevComm scale-out fields
    pub devcomm_my_node_start: u32,
    pub devcomm_gda_conn_type: u32,
    pub devcomm_res_win_inlined: u32,
    pub devcomm_ibgda: u32,
    pub devcomm_rail_gda_bar: u32,
    pub devcomm_proxy: u32,

    // ccoProxyContext (at devcomm_proxy)
    pub proxy_num_spsc: u32,
    pub proxy_spsc_ctx: u32,
    pub proxy_flush_done: u32,
    pub proxy_flush_ticket: u32,
    pub proxy_max_put_bytes: u32,
    pub proxy_conn_type: u32,

    // DeviceContext<SPSCD2HQueue> & SPSCD2HQueue::DeviceHandle
    pub dctx_handles: u32,
    pub qh_stride: u32,
    pub qh_chunks: u32,
    pub qh_consumer_index: u32,
    pub qh_producer_index: u32,
    pub qh_consumer_cached: u32,
    pub qh_log2_capacity: u32,

    // ccoIbgdaContext (at devcomm_ibgda)
    pub ibgda_endpoints: u32,
    pub ibgda_num_qp_per_pe: u32,
    pub ibgda_signal_count: u32,
    pub ibgda_signal_buf: u32,
    pub ibgda_signal_shadows: u32,

    // core::RdmaEndpointDevice (stride = 224)
    pub ep_stride: u32,
    pub ep_vendor_id: u32,
    pub ep_qpn: u32,
    pub ep_wq: u32,
    pub ep_cq: u32,
    pub ep_ibuf: u32,

    // core::WorkQueueHandle (relative to ep_wq)
    pub wq_post_idx: u32,
    pub wq_db_touch_idx: u32,
    pub wq_done_idx: u32,
    pub wq_sq_addr: u32,
    pub wq_dbr_addr: u32,
    pub wq_sq_wqe_num: u32,
    pub wq_post_send_lock: u32,
    pub wq_sq_dbval: u32,

    // core::CompletionQueueHandle (relative to ep_cq)
    pub cq_addr: u32,
    pub cq_dbr_rec_addr: u32,
    pub cq_need_cons_idx: u32,
    pub cq_consumer: u32,
    pub cq_cqe_num: u32,
    pub cq_poll_lock: u32,
    pub cq_dbval: u32,

    // core::IbufHandle (relative to ep_ibuf)
    pub ibuf_addr: u32,
    pub ibuf_lkey: u32,
}

impl Default for MoriRdmaAbi {
    fn default() -> Self {
        Self {
            win_ibgda: 16,
            ibgda_win_peer_rkeys: 0,
            ibgda_win_lkey: 8,
            ibgda_win_iova_bias: 12,

            devcomm_my_node_start: 16,
            devcomm_gda_conn_type: 20,
            devcomm_res_win_inlined: 56,
            devcomm_ibgda: 88,
            devcomm_rail_gda_bar: 144,
            devcomm_proxy: 200,

            proxy_num_spsc: 0,
            proxy_spsc_ctx: 8,
            proxy_flush_done: 24,
            proxy_flush_ticket: 32,
            proxy_max_put_bytes: 40,
            proxy_conn_type: 44,

            dctx_handles: 0,
            qh_stride: 40,
            qh_chunks: 0,
            qh_consumer_index: 8,
            qh_producer_index: 16,
            qh_consumer_cached: 24,
            qh_log2_capacity: 32,

            ibgda_endpoints: 0,
            ibgda_num_qp_per_pe: 8,
            ibgda_signal_count: 12,
            ibgda_signal_buf: 16,
            ibgda_signal_shadows: 24,

            ep_stride: 224,
            ep_vendor_id: 0,
            ep_qpn: 4,
            ep_wq: 8,
            ep_cq: 128,
            ep_ibuf: 192,

            wq_post_idx: 0,
            wq_db_touch_idx: 4,
            wq_done_idx: 8,
            wq_sq_addr: 24,
            wq_dbr_addr: 56,
            wq_sq_wqe_num: 76,
            wq_post_send_lock: 88,
            wq_sq_dbval: 96,

            cq_addr: 0,
            cq_dbr_rec_addr: 8,
            cq_need_cons_idx: 28,
            cq_consumer: 36,
            cq_cqe_num: 44,
            cq_poll_lock: 52,
            cq_dbval: 56,

            ibuf_addr: 0,
            ibuf_lkey: 8,
        }
    }
}

// ── Low-level helpers ────────────────────────────────────────────────────────

fn sub_u32(b: &mut FnBuilder, a: impl Into<Opnd>, c: impl Into<Opnd>) -> ValueId {
    b.bin(BinOp::SubU32, a.into(), c.into())
}
fn and_u32(b: &mut FnBuilder, a: impl Into<Opnd>, c: impl Into<Opnd>) -> ValueId {
    b.let_(Op::AndI32(a.into(), c.into()))
}
fn or_u32(b: &mut FnBuilder, a: impl Into<Opnd>, c: impl Into<Opnd>) -> ValueId {
    b.bin(BinOp::OrB32, a.into(), c.into())
}
fn shl_u32(b: &mut FnBuilder, a: impl Into<Opnd>, s: impl Into<Opnd>) -> ValueId {
    b.shl_i32(a.into(), s.into())
}
fn shr_u32(b: &mut FnBuilder, a: impl Into<Opnd>, s: impl Into<Opnd>) -> ValueId {
    b.let_(Op::LshrI32(a.into(), s.into()))
}
fn not_i1(b: &mut FnBuilder, c: impl Into<Opnd>) -> ValueId {
    b.let_(Op::NotI1(c.into()))
}
fn ptr_add_remote(b: &mut FnBuilder, base: ValueId, off: impl Into<Opnd>, reason: &str) -> ValueId {
    let p = b.ptr_add(base, off.into());
    b.remote_ptr(p, reason)
}

/// Wave-uniform predicate from lane 0 (`pred != 0`, safe inside `with_lane0`).
pub fn lane0_cond(b: &mut FnBuilder, pred: ValueId) -> ValueId {
    let s = b.let_(Op::Select {
        ty: DType::I32,
        cond: Opnd::Val(pred),
        a: Opnd::I32(1),
        b: Opnd::I32(0),
    });
    let u = b.read_first_lane(s);
    b.cmp(CmpPred::Ne, CmpTy::U32, u, 0i32)
}

/// Byte-swap a 32-bit word (`HTOBE32` / `BE32TOH`).
pub fn bswap32(b: &mut FnBuilder, v: ValueId) -> ValueId {
    let m0 = and_u32(b, v, 0x0000_00ff_i32);
    let b0 = shl_u32(b, m0, 24);
    let m1 = and_u32(b, v, 0x0000_ff00_i32);
    let b1 = shl_u32(b, m1, 8);
    let s2 = shr_u32(b, v, 8);
    let b2 = and_u32(b, s2, 0x0000_ff00_i32);
    let s3 = shr_u32(b, v, 24);
    let b3 = and_u32(b, s3, 0x0000_00ff_i32);
    let p01 = or_u32(b, b0, b1);
    let p23 = or_u32(b, b2, b3);
    or_u32(b, p01, p23)
}

/// `(u64)a + (u64)c` where both are unsigned 32-bit values.
fn add_u32_to_u64(b: &mut FnBuilder, a: ValueId, c: ValueId) -> U64 {
    let lo = b.add_i32(a, c);
    let carry = b.cmp(CmpPred::Lt, CmpTy::U32, lo, a);
    let hi = b.let_(Op::Select {
        ty: DType::I32,
        cond: Opnd::Val(carry),
        a: Opnd::I32(1),
        b: Opnd::I32(0),
    });
    U64 { lo, hi }
}

/// System-coherent 64-bit load (`SC0 | SC1`).
pub fn load_u64_sys(b: &mut FnBuilder, ptr: ValueId, off: u32) -> U64 {
    let v = b.load_global_c(ptr, off, MemTy::B64, CachePolicy::SYSTEM);
    U64::from_frag2(b, v)
}

/// System-coherent 64-bit store (`SC0 | SC1`).
pub fn store_u64_sys(b: &mut FnBuilder, ptr: ValueId, off: u32, val: U64) {
    let f = val.to_frag2(b);
    b.store_global_c(ptr, off, f, MemTy::B64, false, CachePolicy::SYSTEM);
}

/// System-coherent 32-bit load (`SC0 | SC1`).
pub fn load_u32_sys(b: &mut FnBuilder, ptr: ValueId, off: u32) -> ValueId {
    b.load_global_c(ptr, off, MemTy::B32, CachePolicy::SYSTEM)
}

/// System-coherent 32-bit store (`SC0 | SC1`).
pub fn store_u32_sys(b: &mut FnBuilder, ptr: ValueId, off: u32, val: impl Into<Opnd>) {
    b.store_global_c(ptr, off, val.into(), MemTy::B32, false, CachePolicy::SYSTEM);
}

fn load_ptr_remote(b: &mut FnBuilder, base: ValueId, off: u32, reason: &str) -> ValueId {
    let v = b.load_global_c(base, off, MemTy::B64, CachePolicy::NONE);
    U64::from_frag2(b, v).to_remote_ptr(b, reason)
}

// ── Shared Window RDMA Metadata (ccoWindowDevice::ibgdaWin) ──────────────────

/// Cached `ccoIbgdaWin` fields (`peerRkeys`, `lkey`, `iovaBias`) from a `ccoWindowDevice*`.
#[derive(Clone, Copy, Debug)]
pub struct IbgdaWin {
    pub peer_rkeys: ValueId,
    pub lkey: ValueId,
    pub iova_bias: ValueId,
}

impl IbgdaWin {
    /// Load `ccoWindowDevice::ibgdaWin` from `win_ptr`.
    pub fn load(b: &mut FnBuilder, win_ptr: ValueId, abi: &MoriRdmaAbi) -> Self {
        let w = b.remote_ptr(win_ptr, "mori ccoWindowDevice (ibgdaWin)");
        let base = abi.win_ibgda;
        let peer_rkeys = load_ptr_remote(
            b,
            w,
            base + abi.ibgda_win_peer_rkeys,
            "mori ibgdaWin.peerRkeys",
        );
        let lkey = b.load_global_c(w, base + abi.ibgda_win_lkey, MemTy::B32, CachePolicy::NONE);
        let iova_bias = b.load_global_c(
            w,
            base + abi.ibgda_win_iova_bias,
            MemTy::B32,
            CachePolicy::NONE,
        );
        Self { peer_rkeys, lkey, iova_bias }
    }

    /// Remote memory key `peerRkeys[world_peer]`.
    pub fn rkey(&self, b: &mut FnBuilder, world_peer: ValueId) -> ValueId {
        let off = shl_u32(b, world_peer, 2);
        let p = ptr_add_remote(b, self.peer_rkeys, off, "mori ibgdaWin.peerRkeys[peer]");
        b.load_global_c(p, 0, MemTy::B32, CachePolicy::NONE)
    }

    /// 64-bit MR address `offset + iovaBias` (window-relative offset, 0-based MR IOVA).
    pub fn mr_addr(&self, b: &mut FnBuilder, byte_off: ValueId) -> U64 {
        add_u32_to_u64(b, byte_off, self.iova_bias)
    }
}

// ── Transport A: ccoProxy (KIWI SPSC GPU→Host-Proxy RDMA) ───────────────────

/// Lane-0 handle to one `ccoProxy<ccoProxySpsc>` KIWI LL8 D2H queue.
///
/// All methods MUST be invoked by a single active lane (e.g. inside `with_lane0`).
/// `producer_index` and `consumer_index_cached` are persisted in `handles_[queue_id]`
/// (`CachePolicy::SYSTEM`) after every push so they work cleanly across both
/// straight-line calls and dynamic `begin_loop` loops without extra loop-carried `VarId`s.
#[derive(Clone, Copy, Debug)]
pub struct ProxyCtx {
    pub abi: MoriRdmaAbi,
    pub handle_ptr: ValueId,
    pub chunks: ValueId,
    pub consumer_index_ptr: ValueId,
    pub flush_done_ptr: ValueId,
    pub flush_ticket_ptr: ValueId,
    pub log2_cap: ValueId,
    pub cap: ValueId,
    pub cap_mask: ValueId,
}

impl ProxyCtx {
    /// Load SPSC proxy queue `queue_id` from `dev_comm` (`ccoDevComm*`).
    pub fn load(
        b: &mut FnBuilder,
        dev_comm: ValueId,
        queue_id: impl Into<Opnd>,
        abi: &MoriRdmaAbi,
    ) -> Self {
        let qid = queue_id.into();
        let dc = b.remote_ptr(dev_comm, "mori ccoDevComm (proxy)");
        let pbase = abi.devcomm_proxy;

        let spsc_ctx = load_ptr_remote(b, dc, pbase + abi.proxy_spsc_ctx, "mori proxy.spscContext");
        let handles = load_ptr_remote(b, spsc_ctx, abi.dctx_handles, "mori proxy spsc handles[]");
        let h_off = b.mul_i32(qid, abi.qh_stride as i32);
        let handle_ptr = ptr_add_remote(b, handles, h_off, "mori proxy spsc DeviceHandle");

        let chunks = load_ptr_remote(b, handle_ptr, abi.qh_chunks, "mori proxy chunks ring");
        let consumer_index_ptr = load_ptr_remote(
            b,
            handle_ptr,
            abi.qh_consumer_index,
            "mori proxy consumer_index",
        );
        let log2_cap = b.load_global_c(
            handle_ptr,
            abi.qh_log2_capacity,
            MemTy::B32,
            CachePolicy::NONE,
        );
        let cap = shl_u32(b, 1i32, log2_cap);
        let cap_mask = sub_u32(b, cap, 1i32);

        let fd_base = load_ptr_remote(b, dc, pbase + abi.proxy_flush_done, "mori proxy flushDone");
        let ft_base = load_ptr_remote(
            b,
            dc,
            pbase + abi.proxy_flush_ticket,
            "mori proxy flushTicket",
        );
        let q8 = shl_u32(b, qid, 3);
        let flush_done_ptr = ptr_add_remote(b, fd_base, q8, "mori proxy flushDone[q]");
        let flush_ticket_ptr = ptr_add_remote(b, ft_base, q8, "mori proxy flushTicket[q]");

        Self {
            abi: *abi,
            handle_ptr,
            chunks,
            consumer_index_ptr,
            flush_done_ptr,
            flush_ticket_ptr,
            log2_cap,
            cap,
            cap_mask,
        }
    }

    /// Spin until `cap - (prod - cons_cached) >= lines`, refreshing `consumer_index` over PCIe.
    fn wait_credit(&self, b: &mut FnBuilder, prod: U64, lines: i32) {
        let cons = load_u64_sys(b, self.handle_ptr, self.abi.qh_consumer_cached);
        let used = sub_u32(b, prod.lo, cons.lo);
        let need = b.add_i32(used, lines);
        let gt = b.cmp(CmpPred::Gt, CmpTy::U32, need, self.cap);
        let full = lane0_cond(b, gt);
        b.begin_if(full);
        {
            b.begin_loop(&[]);
            let fresh = load_u64_sys(b, self.consumer_index_ptr, 0);
            store_u64_sys(b, self.handle_ptr, self.abi.qh_consumer_cached, fresh);
            let used2 = sub_u32(b, prod.lo, fresh.lo);
            let need2 = b.add_i32(used2, lines);
            let le = b.cmp(CmpPred::Le, CmpTy::U32, need2, self.cap);
            let ok = lane0_cond(b, le);
            b.break_if(ok);
            b.sleep(1);
            b.end_loop();
        }
        b.end_if();
    }

    /// Compute 8-bit lap epoch `(line >> log2_cap) & 0xff` and write one 64-byte LL8 line
    /// (`4 × 16B` chunks `{data_lo, sig0, data_hi, sig1}`).
    fn write_ll8_line(
        &self,
        b: &mut FnBuilder,
        line: U64,
        words: [(ValueId, ValueId); 4],
        hdr0: i32,
    ) {
        let s_hi = sub_u32(b, 32i32, self.log2_cap);
        let ep_lo = shr_u32(b, line.lo, self.log2_cap);
        let ep_hi = shl_u32(b, line.hi, s_hi);
        let ep_all = or_u32(b, ep_lo, ep_hi);
        let epoch = and_u32(b, ep_all, 0xff_i32);

        let slot = and_u32(b, line.lo, self.cap_mask);
        let byte_off = shl_u32(b, slot, 6); // 64 bytes/line
        let line_ptr = ptr_add_remote(b, self.chunks, byte_off, "mori proxy LL8 line");

        for (k, (dlo, dhi)) in words.iter().enumerate() {
            let sig0 = if k == 0 && hdr0 != 0 {
                or_u32(b, epoch, hdr0)
            } else {
                epoch
            };
            let chunk = b.frag4(*dlo, sig0, *dhi, epoch);
            b.store_global_c(
                line_ptr,
                (k * 16) as u32,
                chunk,
                MemTy::B128,
                false,
                CachePolicy::SYSTEM,
            );
        }
    }

    /// Push a 1-line (32-byte payload) `ccoProxy` message after an optional system release fence.
    fn push_1line(
        &self,
        b: &mut FnBuilder,
        op: i32,
        bytes: i32,
        words: [(ValueId, ValueId); 4],
        release_fence: bool,
    ) {
        if release_fence {
            b.fence_system_release();
        }
        let cur = load_u64_sys(b, self.handle_ptr, self.abi.qh_producer_index);
        self.wait_credit(b, cur, 1);
        let hdr0 = ((op & 0xff) << 8) | ((bytes & 0xffff) << 16);
        self.write_ll8_line(b, cur, words, hdr0);
        let next = cur.add_u32(b, 1i32);
        store_u64_sys(b, self.handle_ptr, self.abi.qh_producer_index, next);
        b.wait_vm(0);
    }

    /// Push a 2-line (64-byte payload) `ccoProxy` message after an optional system release fence.
    fn push_2lines(
        &self,
        b: &mut FnBuilder,
        op: i32,
        bytes: i32,
        line0: [(ValueId, ValueId); 4],
        line1: [(ValueId, ValueId); 4],
        release_fence: bool,
    ) {
        if release_fence {
            b.fence_system_release();
        }
        let cur0 = load_u64_sys(b, self.handle_ptr, self.abi.qh_producer_index);
        self.wait_credit(b, cur0, 2);
        let cur1 = cur0.add_u32(b, 1i32);
        let hdr0 = ((op & 0xff) << 8) | ((bytes & 0xffff) << 16);
        self.write_ll8_line(b, cur0, line0, hdr0);
        self.write_ll8_line(b, cur1, line1, 0);
        let next = cur0.add_u32(b, 2i32);
        store_u64_sys(b, self.handle_ptr, self.abi.qh_producer_index, next);
        b.wait_vm(0);
    }

    /// Issue a cross-node RDMA Write (`ccoProxyOpPut`, 32B = 1 LL8 line).
    pub fn put(
        &self,
        b: &mut FnBuilder,
        dst_win: &IbgdaWin,
        dst_off: ValueId,
        src_win: &IbgdaWin,
        src_off: ValueId,
        bytes: ValueId,
        world_peer: ValueId,
    ) {
        let laddr = src_win.mr_addr(b, src_off);
        let raddr = dst_win.mr_addr(b, dst_off);
        let rkey = dst_win.rkey(b, world_peer);
        self.push_1line(
            b,
            CCO_PROXY_OP_PUT,
            32,
            [
                (laddr.lo, laddr.hi),
                (raddr.lo, raddr.hi),
                (src_win.lkey, rkey),
                (bytes, world_peer),
            ],
            true,
        );
    }

    /// Issue a fused cross-node RDMA Write + Window Signal on the SAME QP
    /// (`ccoProxyOpPutSignal`, 64B = 2 LL8 lines).
    #[allow(clippy::too_many_arguments)]
    pub fn put_signal(
        &self,
        b: &mut FnBuilder,
        dst_win: &IbgdaWin,
        dst_off: ValueId,
        src_win: &IbgdaWin,
        src_off: ValueId,
        bytes: ValueId,
        sig_win: &IbgdaWin,
        sig_off: ValueId,
        sig_val: U64,
        is_set: bool,
        world_peer: ValueId,
    ) {
        let laddr = src_win.mr_addr(b, src_off);
        let raddr = dst_win.mr_addr(b, dst_off);
        let rkey = dst_win.rkey(b, world_peer);
        let sig_raddr = sig_win.mr_addr(b, sig_off);
        let sig_rkey = sig_win.rkey(b, world_peer);
        let set_v = b.c_i32(if is_set { 1 } else { 0 });
        let slot_v = b.c_i32(0); // 0 = window signal (not resourceWindow slot)
        self.push_2lines(
            b,
            CCO_PROXY_OP_PUT_SIGNAL,
            64,
            [
                (laddr.lo, laddr.hi),
                (raddr.lo, raddr.hi),
                (src_win.lkey, rkey),
                (bytes, world_peer),
            ],
            [
                (sig_raddr.lo, sig_raddr.hi),
                (sig_val.lo, sig_val.hi),
                (sig_rkey, world_peer),
                (set_v, slot_v),
            ],
            true,
        );
    }

    /// Issue a cross-node RDMA signal-only op (`ccoProxyOpSignal`, 32B = 1 LL8 line).
    pub fn signal(
        &self,
        b: &mut FnBuilder,
        sig_win: &IbgdaWin,
        sig_off: ValueId,
        sig_val: U64,
        is_set: bool,
        world_peer: ValueId,
    ) {
        let sig_raddr = sig_win.mr_addr(b, sig_off);
        let sig_rkey = sig_win.rkey(b, world_peer);
        let set_v = b.c_i32(if is_set { 1 } else { 0 });
        let slot_v = b.c_i32(0);
        self.push_1line(
            b,
            CCO_PROXY_OP_SIGNAL,
            32,
            [
                (sig_raddr.lo, sig_raddr.hi),
                (sig_val.lo, sig_val.hi),
                (sig_rkey, world_peer),
                (set_v, slot_v),
            ],
            true,
        );
    }

    /// Issue a cross-node 1..8-byte inline RDMA Write (`ccoProxyOpPutValue`, 32B = 1 LL8 line).
    pub fn put_value(
        &self,
        b: &mut FnBuilder,
        dst_win: &IbgdaWin,
        dst_off: ValueId,
        val: U64,
        bytes: ValueId,
        world_peer: ValueId,
    ) {
        let raddr = dst_win.mr_addr(b, dst_off);
        let rkey = dst_win.rkey(b, world_peer);
        let zero = b.c_i32(0);
        self.push_1line(
            b,
            CCO_PROXY_OP_PUT_VALUE,
            32,
            [
                (raddr.lo, raddr.hi),
                (val.lo, val.hi),
                (rkey, bytes),
                (world_peer, zero),
            ],
            true,
        );
    }

    /// Begin a register-cached batch of pushes on this SPSC queue: emits **one** upfront
    /// `fence_system_release()` and keeps `producer_index` / `consumer_index_cached` in
    /// registers until [`ProxyBatch::finish`] persists them once.
    pub fn begin_batch(&self, b: &mut FnBuilder) -> ProxyBatch {
        b.fence_system_release();
        let prod = load_u64_sys(b, self.handle_ptr, self.abi.qh_producer_index);
        let cons = load_u64_sys(b, self.handle_ptr, self.abi.qh_consumer_cached);
        ProxyBatch { ctx: *self, prod, cons }
    }

    /// Drain all previously pushed ops on this SPSC queue until the host proxy confirms
    /// NIC completion (`ccoProxyOpFlush` + `flushDone >= target`), followed by system acquire.
    pub fn flush(&self, b: &mut FnBuilder) {
        let one = b.frag2(1i32, 0i32);
        let old_f = b.atomic_add_u64(self.flush_ticket_ptr, 0, one);
        let target = U64::from_frag2(b, old_f).add_u32(b, 1i32);

        let z = b.c_i32(0);
        self.push_1line(b, CCO_PROXY_OP_FLUSH, 0, [(z, z), (z, z), (z, z), (z, z)], false);

        b.begin_loop(&[]);
        let done = load_u64_sys(b, self.flush_done_ptr, 0);
        // Note: ccoProxyFailedBit = 1<<63 makes done >= any realistic target so failed DevComm exits cleanly.
        let less = done.lt(b, target);
        let nl = not_i1(b, less);
        let ok = lane0_cond(b, nl);
        b.break_if(ok);
        b.sleep(1);
        b.end_loop();

        b.fence_system_acquire();
    }
}

/// Register-cached batch writer over a single-owner [`ProxyCtx`] SPSC queue.
///
/// Eliminates per-op `buffer_wbl2 sc0 sc1` and per-op `producer_index` global reloads/stores
/// when issuing multiple RDMA ops in sequence; call [`ProxyBatch::finish`] before `flush` or exit.
pub struct ProxyBatch {
    ctx: ProxyCtx,
    prod: U64,
    cons: U64,
}

impl ProxyBatch {
    fn ensure_credit(&mut self, b: &mut FnBuilder, lines: i32) {
        let used = sub_u32(b, self.prod.lo, self.cons.lo);
        let need = b.add_i32(used, lines);
        let gt = b.cmp(CmpPred::Gt, CmpTy::U32, need, self.ctx.cap);
        let full = lane0_cond(b, gt);
        b.begin_if(full);
        {
            b.begin_loop(&[]);
            let fresh = load_u64_sys(b, self.ctx.consumer_index_ptr, 0);
            store_u64_sys(b, self.ctx.handle_ptr, self.ctx.abi.qh_consumer_cached, fresh);
            let used2 = sub_u32(b, self.prod.lo, fresh.lo);
            let need2 = b.add_i32(used2, lines);
            let le = b.cmp(CmpPred::Le, CmpTy::U32, need2, self.ctx.cap);
            let ok = lane0_cond(b, le);
            b.break_if(ok);
            b.sleep(1);
            b.end_loop();
        }
        b.end_if();
        // Refresh register cache only if slow path ran (single cheap load when needed).
        let fresh_c = load_u64_sys(b, self.ctx.handle_ptr, self.ctx.abi.qh_consumer_cached);
        self.cons = fresh_c;
    }

    /// Enqueue a fused RDMA Write + WindowSignal (`ccoProxyOpPutSignal`, 2 LL8 lines) with zero extra fence.
    #[allow(clippy::too_many_arguments)]
    pub fn put_signal(
        &mut self,
        b: &mut FnBuilder,
        dst_win: &IbgdaWin,
        dst_off: ValueId,
        src_win: &IbgdaWin,
        src_off: ValueId,
        bytes: ValueId,
        sig_win: &IbgdaWin,
        sig_off: ValueId,
        sig_val: U64,
        is_set: bool,
        world_peer: ValueId,
    ) {
        self.ensure_credit(b, 2);
        let laddr = src_win.mr_addr(b, src_off);
        let raddr = dst_win.mr_addr(b, dst_off);
        let rkey = dst_win.rkey(b, world_peer);
        let sig_raddr = sig_win.mr_addr(b, sig_off);
        let sig_rkey = sig_win.rkey(b, world_peer);
        let set_v = b.c_i32(if is_set { 1 } else { 0 });
        let slot_v = b.c_i32(0);
        let cur0 = self.prod;
        let cur1 = cur0.add_u32(b, 1i32);
        let hdr0 = ((CCO_PROXY_OP_PUT_SIGNAL & 0xff) << 8) | ((64 & 0xffff) << 16);
        self.ctx.write_ll8_line(
            b,
            cur0,
            [
                (laddr.lo, laddr.hi),
                (raddr.lo, raddr.hi),
                (src_win.lkey, rkey),
                (bytes, world_peer),
            ],
            hdr0,
        );
        self.ctx.write_ll8_line(
            b,
            cur1,
            [
                (sig_raddr.lo, sig_raddr.hi),
                (sig_val.lo, sig_val.hi),
                (sig_rkey, world_peer),
                (set_v, slot_v),
            ],
            0,
        );
        self.prod = cur0.add_u32(b, 2i32);
    }

    /// Persist final `producer_index` back to `handles_[q]` (`CachePolicy::SYSTEM` + `wait_vm(0)`).
    pub fn finish(self, b: &mut FnBuilder) {
        store_u64_sys(b, self.ctx.handle_ptr, self.ctx.abi.qh_producer_index, self.prod);
        b.wait_vm(0);
    }
}

/// Spin on a 64-bit window signal slot until `*sig_ptr >= target` (unsigned 64-bit),
/// then run `fence_system_acquire` (`buffer_inv sc0 sc1`) so subsequent reads observe freshly
/// arrived remote RDMA payload bytes.
pub fn wait_window_signal_u64(b: &mut FnBuilder, sig_ptr: ValueId, target: U64) {
    let sp = b.remote_ptr(sig_ptr, "mori rdma window signal u64");
    b.begin_loop(&[]);
    let cur = load_u64_sys(b, sp, 0);
    let less = cur.lt(b, target);
    let nl = not_i1(b, less);
    let ok = lane0_cond(b, nl);
    b.break_if(ok);
    b.sleep(1);
    b.end_loop();
    b.fence_system_acquire();
}

// ── Transport B: IonicEndpoint (Direct GPU-Initiated Pensando/Pollara IBGDA) ─

/// Loaded AMD Pollara / Pensando Ionic `core::RdmaEndpointDevice` pointers for direct
/// GPU-initiated RDMA WQE posting, doorbell ringing, and CQ polling (`ProviderType::PSD`).
#[derive(Clone, Copy, Debug)]
pub struct IonicEndpoint {
    pub ep_ptr: ValueId,
    pub wq_ptr: ValueId,
    pub cq_ptr: ValueId,
    pub sq_addr: ValueId,
    pub dbr_addr: ValueId,
    pub sq_wqe_num: ValueId,
    pub sq_wqe_mask: ValueId,
    pub sq_dbval: U64,
    pub cq_addr: ValueId,
    pub cqe_num: ValueId,
    pub ibuf_va: U64,
    pub ibuf_lkey: ValueId,
}

impl IonicEndpoint {
    /// Load `dev_comm->ibgda.endpoints[world_peer * numQpPerPe + qp_idx]`.
    pub fn load(
        b: &mut FnBuilder,
        dev_comm: ValueId,
        world_peer: ValueId,
        qp_idx: impl Into<Opnd>,
        abi: &MoriRdmaAbi,
    ) -> Self {
        let dc = b.remote_ptr(dev_comm, "mori ccoDevComm (ibgda)");
        let ib = abi.devcomm_ibgda;
        let eps = load_ptr_remote(b, dc, ib + abi.ibgda_endpoints, "mori ibgda.endpoints");
        let nqp = b.load_global_c(dc, ib + abi.ibgda_num_qp_per_pe, MemTy::B32, CachePolicy::NONE);
        let p_nqp = b.mul_i32(world_peer, nqp);
        let ep_idx = b.add_i32(p_nqp, qp_idx.into());
        let ep_off = b.mul_i32(ep_idx, abi.ep_stride as i32);
        let ep_ptr = ptr_add_remote(b, eps, ep_off, "mori RdmaEndpointDevice");

        let wq_ptr = ptr_add_remote(b, ep_ptr, abi.ep_wq as i32, "mori WorkQueueHandle");
        let cq_ptr = ptr_add_remote(b, ep_ptr, abi.ep_cq as i32, "mori CompletionQueueHandle");
        let ibuf_ptr = ptr_add_remote(b, ep_ptr, abi.ep_ibuf as i32, "mori IbufHandle");

        let sq_addr = load_ptr_remote(b, wq_ptr, abi.wq_sq_addr, "mori ionic sqAddr");
        let dbr_addr = load_ptr_remote(b, wq_ptr, abi.wq_dbr_addr, "mori ionic dbrAddr");
        let sq_wqe_num = b.load_global_c(wq_ptr, abi.wq_sq_wqe_num, MemTy::B32, CachePolicy::NONE);
        let sq_wqe_mask = sub_u32(b, sq_wqe_num, 1i32);
        let dbv_f = b.load_global_c(wq_ptr, abi.wq_sq_dbval, MemTy::B64, CachePolicy::NONE);
        let sq_dbval = U64::from_frag2(b, dbv_f);

        let cq_addr = load_ptr_remote(b, cq_ptr, abi.cq_addr, "mori ionic cqAddr");
        let cqe_num = b.load_global_c(cq_ptr, abi.cq_cqe_num, MemTy::B32, CachePolicy::NONE);

        let ibv_f = b.load_global_c(ibuf_ptr, abi.ibuf_addr, MemTy::B64, CachePolicy::NONE);
        let ibuf_va = U64::from_frag2(b, ibv_f);
        let ibuf_lkey = b.load_global_c(ibuf_ptr, abi.ibuf_lkey, MemTy::B32, CachePolicy::NONE);

        Self {
            ep_ptr,
            wq_ptr,
            cq_ptr,
            sq_addr,
            dbr_addr,
            sq_wqe_num,
            sq_wqe_mask,
            sq_dbval,
            cq_addr,
            cqe_num,
            ibuf_va,
            ibuf_lkey,
        }
    }

    /// Construct directly from pre-extracted kernarg pointers/scalars (0-hop fast path,
    /// eliminating `dev_comm` -> `endpoints[]` indirection on latency-critical kernels).
    #[allow(clippy::too_many_arguments)]
    pub fn from_raw(
        b: &mut FnBuilder,
        wq_ptr: ValueId,
        cq_ptr: ValueId,
        sq_addr: ValueId,
        dbr_addr: ValueId,
        sq_wqe_num: ValueId,
        sq_dbval: U64,
        cq_addr: ValueId,
        cqe_num: ValueId,
        ibuf_va: U64,
        ibuf_lkey: ValueId,
    ) -> Self {
        let wq_ptr = b.remote_ptr(wq_ptr, "mori raw WorkQueueHandle");
        let cq_ptr = b.remote_ptr(cq_ptr, "mori raw CompletionQueueHandle");
        let sq_addr = b.remote_ptr(sq_addr, "mori raw ionic sqAddr");
        let dbr_addr = b.remote_ptr(dbr_addr, "mori raw ionic dbrAddr");
        let cq_addr = b.remote_ptr(cq_addr, "mori raw ionic cqAddr");
        let sq_wqe_mask = sub_u32(b, sq_wqe_num, 1i32);
        Self {
            ep_ptr: wq_ptr,
            wq_ptr,
            cq_ptr,
            sq_addr,
            dbr_addr,
            sq_wqe_num,
            sq_wqe_mask,
            sq_dbval,
            cq_addr,
            cqe_num,
            ibuf_va,
            ibuf_lkey,
        }
    }

    /// Atomically reserve `count` consecutive SQ slots (`wq.postIdx`, multi-producer safe).
    pub fn reserve_wqe(&self, b: &mut FnBuilder, count: i32, abi: &MoriRdmaAbi) -> ValueId {
        let p = ptr_add_remote(b, self.wq_ptr, abi.wq_post_idx as i32, "mori wq.postIdx");
        b.atomic_global(AtomicOp::AddU32, p, 0, count, true)
            .expect("AddU32 returns old postIdx")
    }

    /// Guard against SQ ring wrap-around overwrite (`WAR` Hazard #4): if fewer than `count`
    /// SQ slots are free (`cur_idx + count - doneIdx >= sqWqeNum`), drain CQ just far enough.
    pub fn ensure_sq_credit(
        &self,
        b: &mut FnBuilder,
        cur_idx: ValueId,
        count: i32,
        ccqe: bool,
        abi: &MoriRdmaAbi,
    ) {
        let done = load_u32_sys(b, self.wq_ptr, abi.wq_done_idx);
        let in_flight = sub_u32(b, cur_idx, done);
        let need = b.add_i32(in_flight, count);
        let full = b.cmp(CmpPred::Ge, CmpTy::U32, need, self.sq_wqe_num);
        let do_drain = lane0_cond(b, full);
        b.begin_if(do_drain);
        let free_tgt0 = b.add_i32(cur_idx, count + 1);
        let free_tgt = sub_u32(b, free_tgt0, self.sq_wqe_num);
        self.quiet_until(b, free_tgt, ccqe, abi);
        b.end_if();
    }

    fn wqe_ptr(&self, b: &mut FnBuilder, post_idx: ValueId) -> ValueId {
        let idx = and_u32(b, post_idx, self.sq_wqe_mask);
        let off = shl_u32(b, idx, 6); // sizeof(ionic_v1_wqe) == 64
        ptr_add_remote(b, self.sq_addr, off, "mori ionic_v1_wqe")
    }

    fn wqe_flags_be16(&self, b: &mut FnBuilder, post_idx: ValueId, extra_be16: i32) -> ValueId {
        let cbit = and_u32(b, self.sq_wqe_num, post_idx);
        let is_zero = b.cmp(CmpPred::Eq, CmpTy::U32, cbit, 0i32);
        let col = b.let_(Op::Select {
            ty: DType::I32,
            cond: Opnd::Val(is_zero),
            a: Opnd::I32(IONIC_FLAG_COLOR_BE16),
            b: Opnd::I32(0),
        });
        or_u32(b, col, extra_be16)
    }

    fn dbr_val_for(&self, b: &mut FnBuilder, next_idx: ValueId) -> U64 {
        let slot = and_u32(b, next_idx, self.sq_wqe_mask);
        U64 { lo: or_u32(b, self.sq_dbval.lo, slot), hi: self.sq_dbval.hi }
    }

    /// Vectorized `B128` (`global_store_dwordx4`) body writer for `RDMA_WRITE` / `RDMA_READ`:
    /// writes `off 16..31` and `off 32..47` in 2× 16B stores (replaces 8 scalar stores).
    #[allow(clippy::too_many_arguments)]
    fn write_rdma_rw_body(
        &self,
        b: &mut FnBuilder,
        wqe: ValueId,
        laddr: U64,
        lkey: ValueId,
        raddr: U64,
        rkey: ValueId,
        bytes: ValueId,
    ) {
        let rhi_be = bswap32(b, raddr.hi);
        let rlo_be = bswap32(b, raddr.lo);
        let rkey_be = bswap32(b, rkey);
        let len_be = bswap32(b, bytes);
        let lhi_be = bswap32(b, laddr.hi);
        let llo_be = bswap32(b, laddr.lo);
        let lkey_be = bswap32(b, lkey);

        let q1 = b.frag4(rhi_be, rlo_be, rkey_be, len_be);
        let q2 = b.frag4(lhi_be, llo_be, len_be, lkey_be);
        b.store_global_c(wqe, 16, q1, MemTy::B128, false, CachePolicy::SYSTEM);
        b.store_global_c(wqe, 32, q2, MemTy::B128, false, CachePolicy::SYSTEM);
    }

    /// Vectorized `B128` body writer for 1..8-byte `RDMA_WRITE` inline (`IONIC_V1_FLAG_INL`):
    /// writes `off 16..31` (BE header) and `off 32..47` (raw LE inline payload) in 2× 16B stores.
    #[allow(clippy::too_many_arguments)]
    fn write_inline_body(
        &self,
        b: &mut FnBuilder,
        wqe: ValueId,
        raddr: U64,
        rkey: ValueId,
        val: U64,
        bytes: ValueId,
    ) {
        let zero = b.c_i32(0);
        let rhi_be = bswap32(b, raddr.hi);
        let rlo_be = bswap32(b, raddr.lo);
        let rkey_be = bswap32(b, rkey);
        let len_be = bswap32(b, bytes);

        let q1 = b.frag4(rhi_be, rlo_be, rkey_be, len_be);
        let q2 = b.frag4(val.lo, val.hi, zero, zero);
        b.store_global_c(wqe, 16, q1, MemTy::B128, false, CachePolicy::SYSTEM);
        b.store_global_c(wqe, 32, q2, MemTy::B128, false, CachePolicy::SYSTEM);
    }

    /// Vectorized `B128` body writer for 64-bit `IONIC_V2_OP_ATOMIC_FA`:
    /// writes `off 16..63` in 3× 16B stores (replaces 10 scalar stores).
    fn write_atomic_fa_body(
        &self,
        b: &mut FnBuilder,
        wqe: ValueId,
        raddr: U64,
        rkey: ValueId,
        add_val: U64,
    ) {
        let zero = b.c_i32(0);
        let rhi_be = bswap32(b, raddr.hi);
        let rlo_be = bswap32(b, raddr.lo);
        let rkey_be = bswap32(b, rkey);
        let ahi_be = bswap32(b, add_val.hi);
        let alo_be = bswap32(b, add_val.lo);
        let ilkey_be = bswap32(b, self.ibuf_lkey);
        let ihi_be = bswap32(b, self.ibuf_va.hi);
        let ilo_be = bswap32(b, self.ibuf_va.lo);

        let q1 = b.frag4(rhi_be, rlo_be, rkey_be, ahi_be);
        let q2 = b.frag4(alo_be, zero, zero, ilkey_be);
        let q3 = b.frag4(ihi_be, ilo_be, zero, zero);
        b.store_global_c(wqe, 16, q1, MemTy::B128, false, CachePolicy::SYSTEM);
        b.store_global_c(wqe, 32, q2, MemTy::B128, false, CachePolicy::SYSTEM);
        b.store_global_c(wqe, 48, q3, MemTy::B128, false, CachePolicy::SYSTEM);
    }

    /// Vectorized `B128` header writer (`off 0..15`: `[wqe_idx_lo, 0, op|nsge|flags_be16, 0]`).
    /// Caller MUST drain body stores with `wait_vm(0)` BEFORE calling this so speculative
    /// NIC SQ prefetch never observes a flipped `COLOR` bit alongside stale body bytes (Hazard #2).
    fn write_wqe_hdr(
        &self,
        b: &mut FnBuilder,
        wqe: ValueId,
        post_idx: ValueId,
        op: i32,
        nsge: ValueId,
        extra_flags_be16: i32,
    ) {
        let zero = b.c_i32(0);
        let flags_be16 = self.wqe_flags_be16(b, post_idx, extra_flags_be16);
        let nsge_sh = shl_u32(b, nsge, 8);
        let op_nsge = or_u32(b, op, nsge_sh);
        let fl_sh = shl_u32(b, flags_be16, 16);
        let dw2 = or_u32(b, op_nsge, fl_sh);
        let q0 = b.frag4(post_idx, zero, dw2, zero);
        b.store_global_c(wqe, 0, q0, MemTy::B128, false, CachePolicy::SYSTEM);
    }

    /// Write one 64-byte `IONIC_V2_OP_RDMA_WRITE` (or `RDMA_READ`) WQE at `post_idx` using
    /// 3× `global_store_dwordx4` (`B128`) and return its 64-bit doorbell value.
    #[allow(clippy::too_many_arguments)]
    pub fn post_rdma_rw(
        &self,
        b: &mut FnBuilder,
        post_idx: ValueId,
        is_read: bool,
        cqe_signal: bool,
        laddr: U64,
        lkey: ValueId,
        raddr: U64,
        rkey: ValueId,
        bytes: ValueId,
    ) -> U64 {
        let wqe = self.wqe_ptr(b, post_idx);
        self.write_rdma_rw_body(b, wqe, laddr, lkey, raddr, rkey, bytes);
        // Drain body stores before publishing COLOR bit in header (Hazard #2, zero L2 writeback).
        b.wait_vm(0);

        let has_sge = b.cmp(CmpPred::Ne, CmpTy::U32, bytes, 0i32);
        let nsge = b.let_(Op::Select {
            ty: DType::I32,
            cond: Opnd::Val(has_sge),
            a: Opnd::I32(1),
            b: Opnd::I32(0),
        });
        let op = if is_read { IONIC_V2_OP_RDMA_READ } else { IONIC_V2_OP_RDMA_WRITE };
        let extra = if cqe_signal { IONIC_FLAG_SIG_BE16 } else { 0 };
        self.write_wqe_hdr(b, wqe, post_idx, op, nsge, extra);

        let next = b.add_i32(post_idx, 1i32);
        self.dbr_val_for(b, next)
    }

    /// Write one 64-byte `IONIC_V2_OP_RDMA_WRITE` inline WQE (1..8 bytes) using 3× `B128`.
    #[allow(clippy::too_many_arguments)]
    pub fn post_write_inline(
        &self,
        b: &mut FnBuilder,
        post_idx: ValueId,
        cqe_signal: bool,
        raddr: U64,
        rkey: ValueId,
        val: U64,
        bytes: ValueId,
    ) -> U64 {
        let wqe = self.wqe_ptr(b, post_idx);
        self.write_inline_body(b, wqe, raddr, rkey, val, bytes);
        b.wait_vm(0);
        let zero = b.c_i32(0);
        let extra = IONIC_FLAG_INL_BE16 | if cqe_signal { IONIC_FLAG_SIG_BE16 } else { 0 };
        self.write_wqe_hdr(b, wqe, post_idx, IONIC_V2_OP_RDMA_WRITE, zero, extra);
        let next = b.add_i32(post_idx, 1i32);
        self.dbr_val_for(b, next)
    }

    /// Write one 64-byte `IONIC_V2_OP_ATOMIC_FA` (64-bit remote fetch-add) WQE using 4× `B128`.
    #[allow(clippy::too_many_arguments)]
    pub fn post_atomic_fa(
        &self,
        b: &mut FnBuilder,
        post_idx: ValueId,
        cqe_signal: bool,
        raddr: U64,
        rkey: ValueId,
        add_val: U64,
    ) -> U64 {
        let wqe = self.wqe_ptr(b, post_idx);
        self.write_atomic_fa_body(b, wqe, raddr, rkey, add_val);
        b.wait_vm(0);
        let one = b.c_i32(1);
        let extra = if cqe_signal { IONIC_FLAG_SIG_BE16 } else { 0 };
        self.write_wqe_hdr(b, wqe, post_idx, IONIC_V2_OP_ATOMIC_FA, one, extra);
        let next = b.add_i32(post_idx, 1i32);
        self.dbr_val_for(b, next)
    }

    /// **Single-Owner / Caller-Ordered Batch Fast Path** (`RDMA_WRITE` + 8-byte inline
    /// `RDMA_WRITE_INLINE` ready/signal on the SAME RC QP).
    ///
    /// Eliminates per-post `atomic_add(postIdx)`, `postSendLock` (`SwapU32`), and redundant
    /// `buffer_wbl2` fences while preserving every hardware ordering invariant:
    /// - Hazard #1 (payload visibility): 1× `fence_system_release` + `wait_vm(0)` before doorbell.
    /// - Hazard #2 (speculative SQ prefetch): all WQE bodies (`off 16..47`) drained via `wait_vm(0)`
    ///   BEFORE either WQE header (`off 0..15`, carrying `COLOR`) is written.
    /// - Hazard #3 (MMIO coalescing): caller invokes from a single active lane (`with_lane0`).
    /// - Hazard #4 (SQ ring wrap-around): `ensure_sq_credit(idx0, 2)` drains CQ if SQ is full.
    /// - Hazard #5 (remote ordering): both WQEs posted on the same RC QP -> strict posted-write order.
    /// - Hazard #7 (persistence): `postIdx` and `dbTouchIdx` persisted (`SYSTEM` + `wait_vm(0)`).
    ///
    /// Returns `end_idx = idx0 + 2` for optional caller `quiet_until(end_idx)`.
    #[allow(clippy::too_many_arguments)]
    pub fn post_batch_put_inline_signal(
        &self,
        b: &mut FnBuilder,
        laddr: U64,
        lkey: ValueId,
        raddr: U64,
        rkey: ValueId,
        bytes: ValueId,
        sig_raddr: U64,
        sig_rkey: ValueId,
        sig_val: U64,
        ccqe: bool,
        abi: &MoriRdmaAbi,
    ) -> ValueId {
        let idx0 = load_u32_sys(b, self.wq_ptr, abi.wq_post_idx);
        self.ensure_sq_credit(b, idx0, 2, ccqe, abi);

        let idx1 = b.add_i32(idx0, 1i32);
        let idx2 = b.add_i32(idx0, 2i32);
        let wqe0 = self.wqe_ptr(b, idx0);
        let wqe1 = self.wqe_ptr(b, idx1);

        // 1. Write BOTH 64B WQE bodies back-to-back (4x global_store_dwordx4 in flight!).
        let eight = b.c_i32(8);
        self.write_rdma_rw_body(b, wqe0, laddr, lkey, raddr, rkey, bytes);
        self.write_inline_body(b, wqe1, sig_raddr, sig_rkey, sig_val, eight);
        // 2. Drain body stores BEFORE flipping COLOR bit in headers (Hazard #2, zero L2 flush).
        b.wait_vm(0);

        // 3. Write BOTH WQE headers back-to-back (2x global_store_dwordx4; CQE_SIG on last WQE).
        let has_sge = b.cmp(CmpPred::Ne, CmpTy::U32, bytes, 0i32);
        let nsge0 = b.let_(Op::Select {
            ty: DType::I32,
            cond: Opnd::Val(has_sge),
            a: Opnd::I32(1),
            b: Opnd::I32(0),
        });
        let zero = b.c_i32(0);
        self.write_wqe_hdr(b, wqe0, idx0, IONIC_V2_OP_RDMA_WRITE, nsge0, 0);
        self.write_wqe_hdr(
            b,
            wqe1,
            idx1,
            IONIC_V2_OP_RDMA_WRITE,
            zero,
            IONIC_FLAG_INL_BE16 | IONIC_FLAG_SIG_BE16,
        );

        // 4. ONE system release fence + wait_vm(0) flushes BOTH payload L2 + both WQEs (Hazard #1).
        b.fence_system_release();
        b.wait_vm(0);

        // 5. ONE 64-bit PCIe MMIO doorbell write (single-owner: zero lock / zero atomic!).
        let dbr_val = self.dbr_val_for(b, idx2);
        store_u64_sys(b, self.dbr_addr, 0, dbr_val);

        // 6. Persist postIdx & dbTouchIdx for next launch / CUDA Graph replay (Hazard #7).
        let both_idx = U64 { lo: idx2, hi: idx2 }; // off 0 = postIdx, off 4 = dbTouchIdx (adjacent!)
        store_u64_sys(b, self.wq_ptr, abi.wq_post_idx, both_idx);
        b.wait_vm(0);

        idx2
    }

    /// Serialized system-scope doorbell ring (`wq.dbrAddr`, multi-producer safe) + `dbTouchIdx` update.
    pub fn ring_doorbell(
        &self,
        b: &mut FnBuilder,
        dbr_val: U64,
        to_idx: ValueId,
        abi: &MoriRdmaAbi,
    ) {
        let lock_ptr =
            ptr_add_remote(b, self.wq_ptr, abi.wq_post_send_lock as i32, "mori wq.postSendLock");
        acquire_lock(b, lock_ptr);
        b.fence_system_release();
        b.wait_vm(0);
        store_u64_sys(b, self.dbr_addr, 0, dbr_val);
        b.wait_vm(0);
        store_u32_sys(b, self.wq_ptr, abi.wq_db_touch_idx, to_idx);
        b.wait_vm(0);
        // Release with SYSTEM (`sc0 sc1`) store so all XCDs observe unlock immediately.
        store_u32_sys(b, lock_ptr, 0, 0i32);
        b.wait_vm(0);
    }

    /// Poll Ionic CQ until `doneIdx` reaches `target_idx`.
    /// - `ccqe = true`: collapsed CQ (`IONIC_CCQE` — single 32-bit BE `msg_msn` at `cqAddr + 4`).
    /// - `ccqe = false`: standard ring CQ (`ionic_v1_cqe` color-bit alternation).
    pub fn quiet_until(
        &self,
        b: &mut FnBuilder,
        target_idx: ValueId,
        ccqe: bool,
        abi: &MoriRdmaAbi,
    ) {
        b.begin_loop(&[]);
        let done = load_u32_sys(b, self.wq_ptr, abi.wq_done_idx);
        let diff = sub_u32(b, done, target_idx);
        let pend = and_u32(b, diff, 0x0080_0000_i32);
        let eq_p = b.cmp(CmpPred::Eq, CmpTy::U32, pend, 0i32);
        let is_done = lane0_cond(b, eq_p);
        b.break_if(is_done);

        if ccqe {
            let raw_msn = load_u32_sys(b, self.cq_addr, 4);
            let msn = bswap32(b, raw_msn);
            let mdiff = sub_u32(b, msn, target_idx);
            let reached = and_u32(b, mdiff, 0x0080_0000_i32);
            let eq_r = b.cmp(CmpPred::Eq, CmpTy::U32, reached, 0i32);
            let do_adv = lane0_cond(b, eq_r);
            b.begin_if(do_adv);
            let d0 = sub_u32(b, msn, done);
            let delta = and_u32(b, d0, 0x00ff_ffff_i32);
            let new_done = b.add_i32(done, delta);
            store_u32_sys(b, self.wq_ptr, abi.wq_done_idx, new_done);
            b.end_if();
        } else {
            let cons = load_u32_sys(b, self.cq_ptr, abi.cq_consumer);
            let cmask = sub_u32(b, self.cqe_num, 1i32);
            let cidx = and_u32(b, cons, cmask);
            let cqe_off = shl_u32(b, cidx, 5); // sizeof(ionic_v1_cqe) == 32
            let cqe_p = ptr_add_remote(b, self.cq_addr, cqe_off, "mori ionic_v1_cqe");
            let raw_qtf = load_u32_sys(b, cqe_p, 28);
            let qtf = bswap32(b, raw_qtf);
            let cbit = and_u32(b, cons, self.cqe_num);
            let nz = b.cmp(CmpPred::Ne, CmpTy::U32, cbit, 0i32);
            let exp_col = b.let_(Op::Select {
                ty: DType::I32,
                cond: Opnd::Val(nz),
                a: Opnd::I32(0),
                b: Opnd::I32(IONIC_CQE_COLOR),
            });
            let qcol = and_u32(b, qtf, IONIC_CQE_COLOR);
            let eq_c = b.cmp(CmpPred::Eq, CmpTy::U32, qcol, exp_col);
            let do_adv = lane0_cond(b, eq_c);
            b.begin_if(do_adv);
            let raw_msn = load_u32_sys(b, cqe_p, 4);
            let msn = bswap32(b, raw_msn);
            let d0 = sub_u32(b, msn, done);
            let delta = and_u32(b, d0, 0x00ff_ffff_i32);
            let new_done = b.add_i32(done, delta);
            store_u32_sys(b, self.wq_ptr, abi.wq_done_idx, new_done);
            let next_cons = b.add_i32(cons, 1i32);
            store_u32_sys(b, self.cq_ptr, abi.cq_consumer, next_cons);
            b.end_if();
        }
        b.sleep(1);
        b.end_loop();
        b.fence_system_acquire();
    }
}
