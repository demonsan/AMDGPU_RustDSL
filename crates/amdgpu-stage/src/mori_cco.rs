//! Native gfx950 device-side Mori CCO (Collective Communication Operations) primitives.
//!
//! Directly binary-compatible with live Mori host objects (`mori::cco::ccoDevComm`,
//! `mori::cco::ccoWindowDevice`, `mori::cco::ccoSdmaQueueDeviceHandle`) so RustDSL kernels
//! can fuse intra-node SDMA copy-engine transfers and LSA atomic signaling with zero LLVM
//! CodeGen dependency and zero external-call register overhead.
//!
//! All struct field byte offsets are centralized in [`MoriCcoAbi`] (defaulting to the
//! machine-verified offsets of `mori/cco/cco.hpp`) and checked at runtime by the Python
//! integration layer against the installed `mori` headers.

use amdgpu_dsl::{AtomicOp, BinOp, CachePolicy, CmpPred, CmpTy, DType, FnBuilder, MemTy, Op, Opnd, ValueId};
use amdgpu_tile::ev;

fn sub_u32(b: &mut FnBuilder, a: impl Into<Opnd>, c: impl Into<Opnd>) -> ValueId {
    b.bin(BinOp::SubU32, a.into(), c.into())
}
fn and_u32(b: &mut FnBuilder, a: impl Into<Opnd>, c: impl Into<Opnd>) -> ValueId {
    b.let_(Op::AndI32(a.into(), c.into()))
}
fn or_u32(b: &mut FnBuilder, a: impl Into<Opnd>, c: impl Into<Opnd>) -> ValueId {
    b.bin(BinOp::OrB32, a.into(), c.into())
}
fn not_i1(b: &mut FnBuilder, c: impl Into<Opnd>) -> ValueId {
    b.let_(Op::NotI1(c.into()))
}
/// Wave-uniform SGPR: non-zero iff ANY active lane has `cond != 0`.
/// On wave32 (`gfx1250`), only the low 32-bit ballot register is defined.
fn any_active_mask_w(b: &mut FnBuilder, cond: ValueId, wave32: bool) -> ValueId {
    let (lo, hi) = b.ballot(cond);
    if wave32 { lo } else { or_u32(b, lo, hi) }
}
fn any_active_mask(b: &mut FnBuilder, cond: ValueId) -> ValueId {
    any_active_mask_w(b, cond, false)
}

/// SDMA hardware ring size in bytes (`CCO_SDMA_QUEUE_SIZE = 256 KiB`).
pub const SDMA_QUEUE_SIZE: i32 = 256 * 1024;
/// Byte mask for wrapping an offset into the power-of-two 256 KiB SDMA ring.
pub const SDMA_RING_MASK: i32 = SDMA_QUEUE_SIZE - 1;
/// SDMA ring allocation unit in bytes (`CCO_SDMA_UNIT = 32`).
pub const SDMA_UNIT: i32 = 32;
/// gfx950 SDMA linear copy packet DW0 (`op = 1, sub_op = 0`).
pub const SDMA_COPY_HDR: i32 = 0x0000_0001;
/// gfx1250 SDMA linear copy packet DW0 (`op = 1, sub_op = 0, npd = 1` per `CCO_SDMA_SCOPE_FIELDS`).
pub const SDMA_COPY_HDR_GFX1250: i32 = 0x1000_0001;
/// gfx1250 SDMA linear copy packet DW2 (`dst_scope = SYS(3) << 18 | src_scope = SYS(3) << 26`).
pub const SDMA_COPY_PARAM_GFX1250: i32 = 0x0c0c_0000;
/// gfx950 SDMA atomic add64 packet DW0 (`op = 10, operation = 47 << 25`).
pub const SDMA_ATOMIC_ADD64_HDR: i32 = 0x5e00_000a;
/// gfx1250 SDMA atomic add64 packet DW0 (`op = 10, scope = SYS(3) << 20, operation = 47 << 25`).
pub const SDMA_ATOMIC_ADD64_HDR_GFX1250: i32 = 0x5e30_000a;
/// High-dword mask clearing `CCO_SDMA_RINGING = 1 << 63`.
pub const SDMA_RINGING_HI_MASK: i32 = 0x7fff_ffff;

/// Architecture-specific SDMA packet header/parameter words (`gfx950` vs `gfx1250`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SdmaPktCfg {
    pub copy_hdr: i32,
    pub copy_param: i32,
    pub atomic_hdr: i32,
    pub wave32: bool,
}

impl SdmaPktCfg {
    pub const fn gfx950() -> Self {
        Self { copy_hdr: SDMA_COPY_HDR, copy_param: 0, atomic_hdr: SDMA_ATOMIC_ADD64_HDR, wave32: false }
    }
    pub const fn gfx1250() -> Self {
        Self {
            copy_hdr: SDMA_COPY_HDR_GFX1250,
            copy_param: SDMA_COPY_PARAM_GFX1250,
            atomic_hdr: SDMA_ATOMIC_ADD64_HDR_GFX1250,
            wave32: true,
        }
    }
}

/// Byte offsets of Mori CCO device structures (`include/mori/cco/cco.hpp`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoriCcoAbi {
    pub win_base: u32,
    pub win_stride4g: u32,
    pub win_lsa_rank: u32,
    pub devcomm_rank: u32,
    pub devcomm_world_size: u32,
    pub devcomm_lsa_size: u32,
    pub devcomm_lsa_rank: u32,
    pub devcomm_sdma: u32,
    pub sdma_num_queue: u32,
    pub sdma_dev_handles: u32,
    pub sdma_signal_buf: u32,
    pub sdma_peer_sig_ptrs: u32,
    pub qh_queue_buf: u32,
    pub qh_rptr: u32,
    pub qh_wptr: u32,
    pub qh_doorbell: u32,
    pub qh_cached_wptr: u32,
    pub qh_committed_wptr: u32,
    pub qh_cached_hw_read: u32,
}

impl Default for MoriCcoAbi {
    fn default() -> Self {
        Self {
            win_base: 0,
            win_stride4g: 8,
            win_lsa_rank: 12,
            devcomm_rank: 0,
            devcomm_world_size: 4,
            devcomm_lsa_size: 8,
            devcomm_lsa_rank: 12,
            devcomm_sdma: 168,
            sdma_num_queue: 0,
            sdma_dev_handles: 8,
            sdma_signal_buf: 16,
            sdma_peer_sig_ptrs: 24,
            qh_queue_buf: 0,
            qh_rptr: 8,
            qh_wptr: 16,
            qh_doorbell: 24,
            qh_cached_wptr: 32,
            qh_committed_wptr: 40,
            qh_cached_hw_read: 48,
        }
    }
}

/// 64-bit unsigned value represented as two 32-bit registers `(lo, hi)`.
#[derive(Clone, Copy, Debug)]
pub struct U64 {
    pub lo: ValueId,
    pub hi: ValueId,
}

impl U64 {
    pub fn from_frag2(b: &mut FnBuilder, f: impl Into<Opnd>) -> Self {
        let f = f.into();
        let lo = b.frag2_lane(f, 0);
        let hi = b.frag2_lane(f, 1);
        Self { lo, hi }
    }

    pub fn from_ptr(b: &mut FnBuilder, p: impl Into<Opnd>) -> Self {
        let p = p.into();
        let lo = b.ptr_lo(p);
        let hi = b.ptr_hi(p);
        Self { lo, hi }
    }

    pub fn to_frag2(self, b: &mut FnBuilder) -> ValueId {
        b.frag2(self.lo, self.hi)
    }

    pub fn to_remote_ptr(self, b: &mut FnBuilder, reason: &str) -> ValueId {
        let p = b.ptr_cat(self.lo, self.hi);
        b.remote_ptr(p, reason)
    }

    pub fn add_u32(self, b: &mut FnBuilder, delta: impl Into<Opnd>) -> Self {
        let delta = delta.into();
        let nlo = b.add_i32(self.lo, delta);
        let carry = b.cmp(CmpPred::Lt, CmpTy::U32, nlo, self.lo);
        let c1 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(carry), a: Opnd::I32(1), b: Opnd::I32(0) });
        let nhi = b.add_i32(self.hi, c1);
        Self { lo: nlo, hi: nhi }
    }

    pub fn sub(self, b: &mut FnBuilder, rhs: Self) -> Self {
        let borrow = b.cmp(CmpPred::Lt, CmpTy::U32, self.lo, rhs.lo);
        let br = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(borrow), a: Opnd::I32(1), b: Opnd::I32(0) });
        let dlo = sub_u32(b, self.lo, rhs.lo);
        let h0 = sub_u32(b, self.hi, rhs.hi);
        let dhi = sub_u32(b, h0, br);
        Self { lo: dlo, hi: dhi }
    }

    pub fn lt(self, b: &mut FnBuilder, rhs: Self) -> ValueId {
        let hi_lt = b.cmp(CmpPred::Lt, CmpTy::U32, self.hi, rhs.hi);
        let hi_eq = b.cmp(CmpPred::Eq, CmpTy::U32, self.hi, rhs.hi);
        let lo_lt = b.cmp(CmpPred::Lt, CmpTy::U32, self.lo, rhs.lo);
        let m_hi_lt = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(hi_lt), a: Opnd::I32(1), b: Opnd::I32(0) });
        let m_hi_eq = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(hi_eq), a: Opnd::I32(1), b: Opnd::I32(0) });
        let m_lo_lt = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(lo_lt), a: Opnd::I32(1), b: Opnd::I32(0) });
        let both = and_u32(b, m_hi_eq, m_lo_lt);
        let any = or_u32(b, m_hi_lt, both);
        b.cmp(CmpPred::Ne, CmpTy::U32, any, 0)
    }

    pub fn eq(self, b: &mut FnBuilder, rhs: Self) -> ValueId {
        let lo_eq = b.cmp(CmpPred::Eq, CmpTy::U32, self.lo, rhs.lo);
        let hi_eq = b.cmp(CmpPred::Eq, CmpTy::U32, self.hi, rhs.hi);
        let m0 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(lo_eq), a: Opnd::I32(1), b: Opnd::I32(0) });
        let m1 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(hi_eq), a: Opnd::I32(1), b: Opnd::I32(0) });
        let both = and_u32(b, m0, m1);
        b.cmp(CmpPred::Ne, CmpTy::U32, both, 0)
    }

    /// `end - read_idx < SDMA_QUEUE_SIZE` (unsigned 64-bit).
    pub fn can_write_upto(end: Self, read_idx: Self, b: &mut FnBuilder) -> ValueId {
        let diff = end.sub(b, read_idx);
        let hi0 = b.cmp(CmpPred::Eq, CmpTy::U32, diff.hi, 0);
        let lo_ok = b.cmp(CmpPred::Lt, CmpTy::U32, diff.lo, SDMA_QUEUE_SIZE);
        let m0 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(hi0), a: Opnd::I32(1), b: Opnd::I32(0) });
        let m1 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(lo_ok), a: Opnd::I32(1), b: Opnd::I32(0) });
        let ok = and_u32(b, m0, m1);
        b.cmp(CmpPred::Ne, CmpTy::U32, ok, 0)
    }
}

/// Execute `body` with only lane 0 active (`exec = 1`), then restore `exec = -1`.
pub fn with_lane0(b: &mut FnBuilder, body: impl FnOnce(&mut FnBuilder)) {
    b.exec_set(1);
    body(b);
    b.exec_all();
}

/// Execute `body` with `exec_lo = mask_lo, exec_hi = 0` (when `mask_lo != 0`), then restore `exec = -1`.
pub fn with_mask_lo(b: &mut FnBuilder, mask_lo: ValueId, body: impl FnOnce(&mut FnBuilder)) {
    let any = b.cmp(CmpPred::Ne, CmpTy::U32, mask_lo, 0);
    b.begin_if(any);
    b.exec_from_mask(mask_lo);
    body(b);
    b.exec_all();
    b.end_if();
}

/// Cached `ccoWindowDevice` fields (`winBase`, `stride4G`, `lsaRank`).
#[derive(Clone, Copy, Debug)]
pub struct Window {
    pub base_lo: ValueId,
    pub base_hi: ValueId,
    pub stride4g: ValueId,
    pub lsa_rank: ValueId,
}

impl Window {
    /// Load `ccoWindowDevice` fields from `win_ptr` (a kernarg or `RemotePtr`).
    ///
    /// Scalarize via `read_first_lane` right after loading so the metadata load drains once in
    /// the prologue (never triggering an auto `s_wait_loadcnt` inside a downstream store loop)
    /// and stays in SGPRs.
    pub fn load(b: &mut FnBuilder, win_ptr: ValueId, abi: &MoriCcoAbi) -> Self {
        let w = b.remote_ptr(win_ptr, "mori ccoWindowDevice");
        let wb = b.load_global_c(w, abi.win_base, MemTy::B64, CachePolicy::NONE);
        let base_lo_v = b.frag2_lane(wb, 0);
        let base_hi_v = b.frag2_lane(wb, 1);
        let stride4g_v = b.load_global_c(w, abi.win_stride4g, MemTy::B32, CachePolicy::NONE);
        let lsa_rank_v = b.load_global_c(w, abi.win_lsa_rank, MemTy::B32, CachePolicy::NONE);
        b.wait_vm(0);
        let base_lo_u = b.read_first_lane(base_lo_v);
        let base_hi_u = b.read_first_lane(base_hi_v);
        let stride4g_u = b.read_first_lane(stride4g_v);
        let lsa_rank_u = b.read_first_lane(lsa_rank_v);
        let base_lo = b.bitcast_i32(base_lo_u);
        let base_hi = b.bitcast_i32(base_hi_u);
        let stride4g = b.bitcast_i32(stride4g_u);
        let lsa_rank = b.bitcast_i32(lsa_rank_u);
        Self { base_lo, base_hi, stride4g, lsa_rank }
    }

    /// Peer LSA pointer: `winBase + ((u64)(peer * stride4G) << 32) + byte_off` (`byte_off` unsigned u32).
    pub fn lsa_ptr(&self, b: &mut FnBuilder, peer: impl Into<Opnd>, byte_off: impl Into<Opnd>) -> ValueId {
        let peer_s = b.mul_i32(peer.into(), self.stride4g);
        let hi1 = b.add_i32(self.base_hi, peer_s);
        let p = U64 { lo: self.base_lo, hi: hi1 }.add_u32(b, byte_off);
        p.to_remote_ptr(b, "mori cco lsa_ptr")
    }

    /// Wave-uniform (SGPR) peer LSA pointer suitable for `gfx1250` TDM descriptors (`tensor_desc_2d`).
    pub fn lsa_ptr_uniform(&self, b: &mut FnBuilder, peer: impl Into<Opnd>, byte_off: impl Into<Opnd>) -> ValueId {
        let p = self.lsa_ptr(b, peer, byte_off);
        let plo = b.ptr_lo(p);
        let phi = b.ptr_hi(p);
        let lo = b.read_first_lane(plo);
        let hi = b.read_first_lane(phi);
        let pu = b.ptr_cat(lo, hi);
        b.remote_ptr(pu, "mori cco lsa_ptr_uniform")
    }

    /// Peer LSA pointer with 32-bit `base_off + idx * stride_bytes` (handles `idx * stride_bytes` up to 4 GiB via unsigned u32 add).
    pub fn lsa_ptr_indexed(&self, b: &mut FnBuilder, peer: impl Into<Opnd>, base_off: impl Into<Opnd>, idx: impl Into<Opnd>, stride_bytes: impl Into<Opnd>) -> ValueId {
        let off0 = self.lsa_ptr(b, peer, base_off);
        let p = b.ptr_mad(off0, idx.into(), stride_bytes.into());
        b.remote_ptr(p, "mori cco lsa_ptr_indexed")
    }
}

/// Cached `ccoDevComm` SDMA fields.
#[derive(Clone, Copy, Debug)]
pub struct SdmaCtx {
    pub abi: MoriCcoAbi,
    pub pkt: SdmaPktCfg,
    pub lsa_rank: ValueId,
    pub num_queue: ValueId,
    pub dev_handles: ValueId,
    pub signal_buf: ValueId,
    pub peer_sig_ptrs: ValueId,
}

/// Loaded `ccoSdmaQueueDeviceHandle` pointers + cached read index.
#[derive(Clone, Copy, Debug)]
pub struct SdmaQueue {
    pub handle_ptr: ValueId,
    pub queue_buf: ValueId,
    pub rptr: ValueId,
    pub wptr: ValueId,
    pub doorbell: ValueId,
    pub cached_wptr: ValueId,
    pub committed_wptr: ValueId,
    pub cached_hw_read: U64,
}

impl SdmaCtx {
    /// Load `ccoSdmaContext` from `dev_comm` (`ccoDevComm*`) using gfx950 packet format.
    pub fn load(b: &mut FnBuilder, dev_comm: ValueId, abi: &MoriCcoAbi) -> Self {
        Self::load_for(b, dev_comm, abi, SdmaPktCfg::gfx950())
    }

    /// Load `ccoSdmaContext` from `dev_comm` (`ccoDevComm*`) for an explicit target packet config (`gfx950` or `gfx1250`).
    pub fn load_for(b: &mut FnBuilder, dev_comm: ValueId, abi: &MoriCcoAbi, pkt: SdmaPktCfg) -> Self {
        let dc = b.remote_ptr(dev_comm, "mori ccoDevComm");
        let lsa_rank = b.load_global_c(dc, abi.devcomm_lsa_rank, MemTy::B32, CachePolicy::NONE);
        let sbase = abi.devcomm_sdma;
        let num_queue = b.load_global_c(dc, sbase + abi.sdma_num_queue, MemTy::B32, CachePolicy::NONE);
        let dh = b.load_global_c(dc, sbase + abi.sdma_dev_handles, MemTy::B64, CachePolicy::NONE);
        let sb = b.load_global_c(dc, sbase + abi.sdma_signal_buf, MemTy::B64, CachePolicy::NONE);
        let ps = b.load_global_c(dc, sbase + abi.sdma_peer_sig_ptrs, MemTy::B64, CachePolicy::NONE);
        let dev_handles = U64::from_frag2(b, dh).to_remote_ptr(b, "mori sdma deviceHandles");
        let signal_buf = U64::from_frag2(b, sb).to_remote_ptr(b, "mori sdma signalBuf");
        let peer_sig_ptrs = U64::from_frag2(b, ps).to_remote_ptr(b, "mori sdma peerSignalPtrs");
        Self { abi: *abi, pkt, lsa_rank, num_queue, dev_handles, signal_buf, peer_sig_ptrs }
    }

    /// Local signal slot address: `&signalBuf[src_rank * num_queue + qid]`.
    pub fn signal_slot(&self, b: &mut FnBuilder, src_rank: impl Into<Opnd>, qid: impl Into<Opnd>) -> ValueId {
        let idx = b.bind_i32((ev_opnd(src_rank.into()) * ev(self.num_queue) + ev_opnd(qid.into())) << 3);
        let p = b.ptr_add(self.signal_buf, idx);
        b.remote_ptr(p, "mori sdma local signal slot")
    }

    /// Remote signal slot address on `peer`: `&peerSignalPtrs[peer][my_lsa_rank * num_queue + qid]`.
    pub fn remote_signal_slot(&self, b: &mut FnBuilder, peer: impl Into<Opnd>, qid: impl Into<Opnd>) -> ValueId {
        let peer_off = b.bind_i32(ev_opnd(peer.into()) << 3);
        let pp = b.ptr_add(self.peer_sig_ptrs, peer_off);
        let pp = b.remote_ptr(pp, "mori sdma peerSignalPtrs[peer]");
        let peer_base_f2 = b.load_global_c(pp, 0, MemTy::B64, CachePolicy::NONE);
        let peer_base = U64::from_frag2(b, peer_base_f2).to_remote_ptr(b, "mori sdma peer signalBuf");
        let idx = b.bind_i32((ev(self.lsa_rank) * ev(self.num_queue) + ev_opnd(qid.into())) << 3);
        let p = b.ptr_add(peer_base, idx);
        b.remote_ptr(p, "mori sdma remote signal slot")
    }

    /// Pointer to `ccoSdmaQueueDeviceHandle` for `(peer, qid)`.
    pub fn handle_ptr(&self, b: &mut FnBuilder, peer: impl Into<Opnd>, qid: impl Into<Opnd>) -> ValueId {
        let idx = b.bind_i32((ev_opnd(peer.into()) * ev(self.num_queue) + ev_opnd(qid.into())) << 3);
        let slot = b.ptr_add(self.dev_handles, idx);
        let slot = b.remote_ptr(slot, "mori sdma deviceHandles[peer,qid]");
        let h_f2 = b.load_global_c(slot, 0, MemTy::B64, CachePolicy::NONE);
        U64::from_frag2(b, h_f2).to_remote_ptr(b, "mori sdma queue handle")
    }

    /// Vectorized load of `ccoSdmaQueueDeviceHandle` (3× B128 + 1× B64 = 56 bytes).
    pub fn load_queue(&self, b: &mut FnBuilder, peer: impl Into<Opnd>, qid: impl Into<Opnd>) -> SdmaQueue {
        let hp = self.handle_ptr(b, peer, qid);
        let f0 = b.load_global_c(hp, self.abi.qh_queue_buf, MemTy::B128, CachePolicy::NONE);
        let f1 = b.load_global_c(hp, self.abi.qh_wptr, MemTy::B128, CachePolicy::NONE);
        let f2 = b.load_global_c(hp, self.abi.qh_cached_wptr, MemTy::B128, CachePolicy::NONE);
        let r_f2 = b.load_global_c(hp, self.abi.qh_cached_hw_read, MemTy::B64, CachePolicy::NONE);

        let ptr2 = |b: &mut FnBuilder, f: ValueId, i: u8, tag: &str| {
            let lo = b.frag4_lane(f, i);
            let hi = b.frag4_lane(f, i + 1);
            U64 { lo, hi }.to_remote_ptr(b, tag)
        };
        SdmaQueue {
            handle_ptr: hp,
            queue_buf: ptr2(b, f0, 0, "mori sdma queueBuf"),
            rptr: ptr2(b, f0, 2, "mori sdma rptr"),
            wptr: ptr2(b, f1, 0, "mori sdma wptr"),
            doorbell: ptr2(b, f1, 2, "mori sdma doorbell"),
            cached_wptr: ptr2(b, f2, 0, "mori sdma cachedWptr"),
            committed_wptr: ptr2(b, f2, 2, "mori sdma committedWptr"),
            cached_hw_read: U64::from_frag2(b, r_f2),
        }
    }

    /// Post one SDMA linear copy (`src_ptr -> dst_ptr`, `bytes` bytes) on queue `(peer, qid)`.
    #[allow(clippy::too_many_arguments)]
    pub fn put(
        &self,
        b: &mut FnBuilder,
        peer: ValueId,
        qid: ValueId,
        dst_ptr: ValueId,
        src_ptr: ValueId,
        bytes: ValueId,
        remote_signal: bool,
        active_mask_lo: Option<ValueId>,
    ) {
        let q = self.load_queue(b, peer, qid);
        let rsig = remote_signal.then(|| self.remote_signal_slot(b, peer, qid));
        self.put_loaded(b, &q, rsig, dst_ptr, src_ptr, bytes, active_mask_lo);
    }

    /// Post one SDMA linear copy using an already-loaded [`SdmaQueue`] and optional pre-resolved
    /// `remote_sig_ptr` (avoids reloading the 56B queue handle on every band in multi-band loops).
    #[allow(clippy::too_many_arguments)]
    pub fn put_loaded(
        &self,
        b: &mut FnBuilder,
        q: &SdmaQueue,
        remote_sig_ptr: Option<ValueId>,
        dst_ptr: ValueId,
        src_ptr: ValueId,
        bytes: ValueId,
        active_mask_lo: Option<ValueId>,
    ) {
        let remote_signal = remote_sig_ptr.is_some();
        let slot_bytes = if remote_signal { 2 * SDMA_UNIT } else { SDMA_UNIT };
        let inc = b.frag2(slot_bytes, 0i32);
        let base_f2 = b.atomic_add_u64(q.cached_wptr, 0, inc);
        let base = U64::from_frag2(b, base_f2);
        let end = base.add_u32(b, slot_bytes);

        // 1. ReserveSlot ring-space check: poll uncached SYSTEM rptr only if cachedHwReadIndex is stale.
        let need_poll = {
            let ok0 = U64::can_write_upto(end, q.cached_hw_read, b);
            not_i1(b, ok0)
        };
        let any_need = any_active_mask_w(b, need_poll, self.pkt.wave32);
        let do_poll = b.cmp(CmpPred::Ne, CmpTy::U32, any_need, 0i32);
        b.begin_if(do_poll);
        {
            let vs = b.begin_loop(&[
                (DType::I32, Opnd::Val(q.cached_hw_read.lo)),
                (DType::I32, Opnd::Val(q.cached_hw_read.hi)),
            ]);
            let (v_lo, v_hi) = (vs[0], vs[1]);
            let r_f2 = b.load_global_c(q.rptr, 0, MemTy::B64, CachePolicy::SYSTEM);
            let r = U64::from_frag2(b, r_f2);
            b.set_var(v_lo, r.lo);
            b.set_var(v_hi, r.hi);
            let ok = U64::can_write_upto(end, r, b);
            let waiting = not_i1(b, ok);
            let any_w = any_active_mask_w(b, waiting, self.pkt.wave32);
            let all_ok = b.cmp(CmpPred::Eq, CmpTy::U32, any_w, 0i32);
            b.break_if(all_ok);
            b.sleep(1);
            b.end_loop();
            // Publish refreshed rptr back to shared handle so next put avoids uncached SYSTEM rptr load.
            let r_final = b.frag2(Opnd::Var(v_lo), Opnd::Var(v_hi));
            b.store_global_c(q.handle_ptr, self.abi.qh_cached_hw_read, r_final, MemTy::B64, false, CachePolicy::AGENT);
        }
        b.end_if();

        // 2. Write 32B COPY_LINEAR packet (2x global_store_dwordx4).
        let src_u = U64::from_ptr(b, src_ptr);
        let dst_u = U64::from_ptr(b, dst_ptr);
        let ring_off = and_u32(b, base.lo, SDMA_RING_MASK);
        let pkt_ptr = b.ptr_add(q.queue_buf, ring_off);
        let pkt_ptr = b.remote_ptr(pkt_ptr, "mori sdma copy pkt");
        let cnt = sub_u32(b, bytes, 1i32);
        let dw0 = b.frag4(self.pkt.copy_hdr, cnt, self.pkt.copy_param, src_u.lo);
        let dw1 = b.frag4(src_u.hi, dst_u.lo, dst_u.hi, 0i32);
        b.store_global_c(pkt_ptr, 0, dw0, MemTy::B128, false, CachePolicy::NONE);
        b.store_global_c(pkt_ptr, 16, dw1, MemTy::B128, false, CachePolicy::NONE);

        // 3. Optional trailing 32B ATOMIC_ADD64 packet into peer's signalBuf.
        if let Some(rsig) = remote_sig_ptr {
            let rsig_u = U64::from_ptr(b, rsig);
            let base_next = b.add_i32(base.lo, SDMA_UNIT);
            let ring_off2 = and_u32(b, base_next, SDMA_RING_MASK);
            let apkt_ptr = b.ptr_add(q.queue_buf, ring_off2);
            let apkt_ptr = b.remote_ptr(apkt_ptr, "mori sdma atomic pkt");
            let adw0 = b.frag4(self.pkt.atomic_hdr, rsig_u.lo, rsig_u.hi, 1i32);
            let adw1 = b.frag4(0i32, 0i32, 0i32, 0i32);
            b.store_global_c(apkt_ptr, 0, adw0, MemTy::B128, false, CachePolicy::NONE);
            b.store_global_c(apkt_ptr, 16, adw1, MemTy::B128, false, CachePolicy::NONE);
        }

        // 4. In-order publish chain: wait for committedWptr == base, publish packet stores, write wptr -> doorbell -> committedWptr.
        let end_f2 = end.to_frag2(b);
        match active_mask_lo {
            None => {
                // Single active lane (`with_lane0`): direct submitPacket loop.
                b.begin_loop(&[]);
                let cur_f2 = b.load_global_c(q.committed_wptr, 0, MemTy::B64, CachePolicy::AGENT);
                let cur = U64::from_frag2(b, cur_f2);
                let eq = cur.eq(b, base);
                let eq_w = if self.pkt.wave32 {
                    let m = any_active_mask_w(b, eq, true);
                    b.cmp(CmpPred::Ne, CmpTy::U32, m, 0i32)
                } else {
                    b.any_lane(eq)
                };
                b.break_if(eq_w);
                b.sleep(1);
                b.end_loop();
                b.wait_vm(0);
                b.store_global_c(q.wptr, 0, end_f2, MemTy::B64, false, CachePolicy::AGENT);
                b.store_global_c(q.doorbell, 0, end_f2, MemTy::B64, false, CachePolicy::SYSTEM);
                b.store_global_c(q.committed_wptr, 0, end_f2, MemTy::B64, false, CachePolicy::AGENT);
            }
            Some(active_mask) => {
                // Multi-lane distinct queues (`ccoSdmaPublishInChainOrder`): wave-uniform SGPR bitmask `left`.
                let tid = b.let_(Op::WorkitemId);
                let lane_mask = if self.pkt.wave32 { 31i32 } else { 63i32 };
                let lane_id = and_u32(b, tid, lane_mask);
                let lane_bit = b.shl_i32(1i32, lane_id);
                let vs = b.begin_loop(&[(DType::I32, Opnd::Val(active_mask))]);
                let v_left = vs[0];
                let cur_f2 = b.load_global_c(q.committed_wptr, 0, MemTy::B64, CachePolicy::AGENT);
                let cur = U64::from_frag2(b, cur_f2);
                let is_eq = cur.eq(b, base);
                let in_left = and_u32(b, Opnd::Var(v_left), lane_bit);
                let not_done = b.cmp(CmpPred::Ne, CmpTy::U32, in_left, 0i32);
                let m0 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(is_eq), a: Opnd::I32(1), b: Opnd::I32(0) });
                let m1 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(not_done), a: Opnd::I32(1), b: Opnd::I32(0) });
                let ready_i = and_u32(b, m0, m1);
                let ready = b.cmp(CmpPred::Ne, CmpTy::U32, ready_i, 0i32);
                let go = b.ballot(ready).0;
                let has_go = b.cmp(CmpPred::Ne, CmpTy::U32, go, 0i32);
                b.begin_if(has_go);
                {
                    b.exec_from_mask(go);
                    b.wait_vm(0);
                    b.store_global_c(q.wptr, 0, end_f2, MemTy::B64, false, CachePolicy::AGENT);
                    b.store_global_c(q.doorbell, 0, end_f2, MemTy::B64, false, CachePolicy::SYSTEM);
                    b.store_global_c(q.committed_wptr, 0, end_f2, MemTy::B64, false, CachePolicy::AGENT);
                    b.exec_from_mask(active_mask);
                }
                b.end_if();
                let next_left = b.xor_i32(Opnd::Var(v_left), go);
                b.set_var(v_left, next_left);
                let all_done = b.cmp(CmpPred::Eq, CmpTy::U32, next_left, 0i32);
                b.break_if(all_done);
                b.sleep(1);
                b.end_loop();
            }
        }
    }

    /// Fast multi-chunk SDMA post for a sole producer wave (one active lane per distinct peer queue,
    /// e.g. `a2a_gemm` Block-0 poster): reserves all `chunks` slots in ONE `atomic_add_u64` and waits
    /// for `committedWptr == base` ONCE before the loop, then writes each chunk's COPY_LINEAR + ATOMIC_ADD64
    /// packets and rings the doorbell immediately per chunk so Chunk 0 starts transferring at cycle 0,
    /// publishing `committedWptr = base + chunks * 64` once at loop exit.
    #[allow(clippy::too_many_arguments)]
    pub fn put_chunks_sole_producer(
        &self,
        b: &mut FnBuilder,
        q: &SdmaQueue,
        remote_sig_ptr: ValueId,
        dst_base: ValueId,
        src_base: ValueId,
        chunk_bytes: ValueId,
        chunks: ValueId,
    ) {
        let slot_bytes = 2 * SDMA_UNIT; // 64B per chunk (32B COPY_LINEAR + 32B ATOMIC_ADD64)
        let total_bytes = b.shl_i32(chunks, 6i32);
        let inc = b.frag2(total_bytes, 0i32);
        let base_f2 = b.atomic_add_u64(q.cached_wptr, 0, inc);
        let base = U64::from_frag2(b, base_f2);
        let end_all = base.add_u32(b, total_bytes);

        // 1. ReserveSlot ring-space check ONCE for all `chunks` slots.
        let need_poll = {
            let ok0 = U64::can_write_upto(end_all, q.cached_hw_read, b);
            not_i1(b, ok0)
        };
        let any_need = any_active_mask(b, need_poll);
        let do_poll = b.cmp(CmpPred::Ne, CmpTy::U32, any_need, 0i32);
        b.begin_if(do_poll);
        {
            let vs = b.begin_loop(&[
                (DType::I32, Opnd::Val(q.cached_hw_read.lo)),
                (DType::I32, Opnd::Val(q.cached_hw_read.hi)),
            ]);
            let (v_lo, v_hi) = (vs[0], vs[1]);
            let r_f2 = b.load_global_c(q.rptr, 0, MemTy::B64, CachePolicy::SYSTEM);
            let r = U64::from_frag2(b, r_f2);
            b.set_var(v_lo, r.lo);
            b.set_var(v_hi, r.hi);
            let ok = U64::can_write_upto(end_all, r, b);
            let waiting = not_i1(b, ok);
            let any_w = any_active_mask(b, waiting);
            let all_ok = b.cmp(CmpPred::Eq, CmpTy::U32, any_w, 0i32);
            b.break_if(all_ok);
            b.sleep(1);
            b.end_loop();
            let r_final = b.frag2(Opnd::Var(v_lo), Opnd::Var(v_hi));
            b.store_global_c(q.handle_ptr, self.abi.qh_cached_hw_read, r_final, MemTy::B64, false, CachePolicy::AGENT);
        }
        b.end_if();

        // 2. Wait ONCE for prior call's committedWptr == base (all active lanes own distinct peer queues).
        b.begin_loop(&[]);
        let cur_f2 = b.load_global_c(q.committed_wptr, 0, MemTy::B64, CachePolicy::AGENT);
        let cur = U64::from_frag2(b, cur_f2);
        let eq = cur.eq(b, base);
        let waiting = not_i1(b, eq);
        let any_w = any_active_mask(b, waiting);
        let all_ready = b.cmp(CmpPred::Eq, CmpTy::U32, any_w, 0i32);
        b.break_if(all_ready);
        b.end_loop();

        // Publish `committedWptr = end_all` BEFORE ringing any doorbell (safe because this wave is the sole producer)
        // so `quiet_queue` on any other CTA (e.g. `Block tiles-1`) is guaranteed to see the final `committedWptr`
        // before any peer's incoming signal can possibly arrive!
        let end_all_f2 = end_all.to_frag2(b);
        b.store_global_c(q.committed_wptr, 0, end_all_f2, MemTy::B64, false, CachePolicy::AGENT);

        // 3. Emit each chunk's COPY_LINEAR + ATOMIC_ADD64 packet and ring doorbell immediately!
        let cnt = sub_u32(b, chunk_bytes, 1i32);
        let rsig_u = U64::from_ptr(b, remote_sig_ptr);

        let vs = b.begin_loop(&[
            (DType::I32, Opnd::I32(0)),
            (DType::I32, Opnd::I32(0)),
            (DType::I32, Opnd::Val(base.lo)),
            (DType::I32, Opnd::Val(base.hi)),
        ]);
        let (vc, v_coff, v_blo, v_bhi) = (vs[0], vs[1], vs[2], vs[3]);
        let done = b.cmp(CmpPred::Ge, CmpTy::I32, Opnd::Var(vc), chunks);
        b.break_if(done);

        let src_p = b.ptr_add(src_base, Opnd::Var(v_coff));
        let dst_p = b.ptr_add(dst_base, Opnd::Var(v_coff));
        let src_u = U64::from_ptr(b, src_p);
        let dst_u = U64::from_ptr(b, dst_p);
        let cur_b = U64 { lo: b.add_i32(Opnd::Var(v_blo), 0i32), hi: b.add_i32(Opnd::Var(v_bhi), 0i32) };
        let next_b = cur_b.add_u32(b, slot_bytes);
        let ring_off = and_u32(b, cur_b.lo, SDMA_RING_MASK);
        let pkt_ptr = b.ptr_add(q.queue_buf, ring_off);
        let pkt_ptr = b.remote_ptr(pkt_ptr, "mori sdma batch copy pkt");
        let dw0 = b.frag4(self.pkt.copy_hdr, cnt, self.pkt.copy_param, src_u.lo);
        b.store_global_c(pkt_ptr, 0, dw0, MemTy::B128, false, CachePolicy::NONE);
        let dw1 = b.frag4(src_u.hi, dst_u.lo, dst_u.hi, 0i32);
        b.store_global_c(pkt_ptr, 16, dw1, MemTy::B128, false, CachePolicy::NONE);

        let base_next = b.add_i32(cur_b.lo, SDMA_UNIT);
        let ring_off2 = and_u32(b, base_next, SDMA_RING_MASK);
        let apkt_ptr = b.ptr_add(q.queue_buf, ring_off2);
        let apkt_ptr = b.remote_ptr(apkt_ptr, "mori sdma batch atomic pkt");
        let adw0 = b.frag4(self.pkt.atomic_hdr, rsig_u.lo, rsig_u.hi, 1i32);
        b.store_global_c(apkt_ptr, 0, adw0, MemTy::B128, false, CachePolicy::NONE);
        let adw1 = b.frag4(0i32, 0i32, 0i32, 0i32);
        b.store_global_c(apkt_ptr, 16, adw1, MemTy::B128, false, CachePolicy::NONE);

        b.wait_vm(0);
        let end_f2 = next_b.to_frag2(b);
        b.store_global_c(q.wptr, 0, end_f2, MemTy::B64, false, CachePolicy::AGENT);
        b.store_global_c(q.doorbell, 0, end_f2, MemTy::B64, false, CachePolicy::SYSTEM);

        let nc = b.add_i32(Opnd::Var(vc), 1i32);
        let ncoff = b.add_i32(Opnd::Var(v_coff), chunk_bytes);
        b.set_var(vc, nc);
        b.set_var(v_coff, ncoff);
        b.set_var(v_blo, next_b.lo);
        b.set_var(v_bhi, next_b.hi);
        b.end_loop();
    }

    /// Drain queue `(peer, qid)` until `rptr >= (committedWptr & ~CCO_SDMA_RINGING)`.
    /// Works for both 1 active lane and multiple active lanes on distinct queues.
    pub fn quiet_queue(&self, b: &mut FnBuilder, peer: impl Into<Opnd>, qid: impl Into<Opnd>) {
        let hp = self.handle_ptr(b, peer, qid);
        let rptr_f2 = b.load_global_c(hp, self.abi.qh_rptr, MemTy::B64, CachePolicy::NONE);
        let comm_f2 = b.load_global_c(hp, self.abi.qh_committed_wptr, MemTy::B64, CachePolicy::NONE);
        let rptr = U64::from_frag2(b, rptr_f2).to_remote_ptr(b, "mori sdma quiet rptr");
        let comm = U64::from_frag2(b, comm_f2).to_remote_ptr(b, "mori sdma quiet committedWptr");

        let tgt_f2 = b.load_global_c(comm, 0, MemTy::B64, CachePolicy::AGENT);
        let tgt_raw = U64::from_frag2(b, tgt_f2);
        let tgt_hi = and_u32(b, tgt_raw.hi, SDMA_RINGING_HI_MASK);
        let target = U64 { lo: tgt_raw.lo, hi: tgt_hi };

        b.begin_loop(&[]);
        let cur_f2 = b.load_global_c(rptr, 0, MemTy::B64, CachePolicy::SYSTEM);
        let cur = U64::from_frag2(b, cur_f2);
        let behind = cur.lt(b, target);
        let any_behind = any_active_mask_w(b, behind, self.pkt.wave32);
        let all_done = b.cmp(CmpPred::Eq, CmpTy::U32, any_behind, 0i32);
        b.break_if(all_done);
        b.sleep(1);
        b.end_loop();
    }
}

fn ev_opnd(o: Opnd) -> amdgpu_dsl::I32 {
    match o {
        Opnd::Val(v) => ev(v),
        Opnd::I32(k) => amdgpu_dsl::I32::c(k),
        Opnd::Var(v) => amdgpu_dsl::varx(v),
        _ => panic!("mori_cco: expected integer operand"),
    }
}

// ------------------------------------------------------------------------------------------------
// LSA signal / credit / barrier / spin-lock primitives (mirroring mori/cco/device/flydsl/signals.py)
// ------------------------------------------------------------------------------------------------

/// Rank-private coherent u32 load (agent scope, never hoisted/DCE'd).
pub fn local_load_u32(b: &mut FnBuilder, ptr: ValueId) -> ValueId {
    b.load_global_c(ptr, 0, MemTy::B32, CachePolicy::AGENT)
}

/// Rank-private coherent u32 store (agent scope).
pub fn local_store_u32(b: &mut FnBuilder, ptr: ValueId, val: impl Into<Opnd>) {
    b.store_global_c(ptr, 0, val, MemTy::B32, false, CachePolicy::AGENT);
}

/// Poll a peer-written local signal slot (agent scope: reads our own HBM).
pub fn signal_load_u32(b: &mut FnBuilder, ptr: ValueId) -> ValueId {
    b.load_global_c(ptr, 0, MemTy::B32, CachePolicy::AGENT)
}

/// Publish a u32 signal to a peer over xGMI (system scope: `sc0 sc1`).
pub fn signal_store_u32(b: &mut FnBuilder, ptr: ValueId, val: impl Into<Opnd>) {
    b.store_global_c(ptr, 0, val, MemTy::B32, false, CachePolicy::SYSTEM);
}

/// Spin until `*ptr >=u target` (unsigned 32-bit, wave-uniform exit across active lanes).
pub fn spin_until_u32(b: &mut FnBuilder, ptr: ValueId, target: impl Into<Opnd>) {
    let target = target.into();
    b.begin_loop(&[]);
    let cur = signal_load_u32(b, ptr);
    let behind = b.cmp(CmpPred::Lt, CmpTy::U32, cur, target);
    let any_w = any_active_mask(b, behind);
    let done = b.cmp(CmpPred::Eq, CmpTy::U32, any_w, 0i32);
    b.break_if(done);
    b.sleep(1);
    b.end_loop();
}

/// Spin until `(i32)(*ptr - target) >= 0` (wrap-safe modulo 2^32, wave32 / gfx1250 safe).
/// On `gfx1250` (`wave32 == true`), peer xGMI stores land at system scope (`SCOPE_SYS`), so
/// polling MUST use `CachePolicy::SYSTEM` (`scope:SCOPE_SYS`) instead of `SCOPE_DEV` (L2-cached).
pub fn spin_reach_u32_w(b: &mut FnBuilder, ptr: ValueId, target: impl Into<Opnd>, wave32: bool) {
    let target = target.into();
    let pol = if wave32 { CachePolicy::SYSTEM } else { CachePolicy::AGENT };
    b.begin_loop(&[]);
    let cur = b.load_global_c(ptr, 0, MemTy::B32, pol);
    let diff = sub_u32(b, cur, target);
    let behind = b.cmp(CmpPred::Lt, CmpTy::I32, diff, 0i32);
    let any_w = any_active_mask_w(b, behind, wave32);
    let done = b.cmp(CmpPred::Eq, CmpTy::U32, any_w, 0i32);
    b.break_if(done);
    b.end_loop();
}

/// Spin until `(i32)(*ptr - target) >= 0` (wrap-safe modulo 2^32, wave-uniform exit across active lanes).
pub fn spin_reach_u32(b: &mut FnBuilder, ptr: ValueId, target: impl Into<Opnd>) {
    spin_reach_u32_w(b, ptr, target, false);
}

/// Spin until `*ptr >=u target` (unsigned 64-bit, system-coherent load, wave32 / wave64 safe).
pub fn spin_until_u64_w(b: &mut FnBuilder, ptr: ValueId, target: U64, wave32: bool) {
    b.begin_loop(&[]);
    let cur_f2 = b.load_global_c(ptr, 0, MemTy::B64, CachePolicy::SYSTEM);
    let cur = U64::from_frag2(b, cur_f2);
    let behind = cur.lt(b, target);
    let any_w = any_active_mask_w(b, behind, wave32);
    let done = b.cmp(CmpPred::Eq, CmpTy::U32, any_w, 0i32);
    b.break_if(done);
    b.sleep(1);
    b.end_loop();
}

/// Test-and-set spin lock on a u32 slot (for serializing concurrent chunk submits to one SDMA queue).
/// Must be called by a single active lane (`with_lane0`).
pub fn acquire_lock(b: &mut FnBuilder, lock_ptr: ValueId) {
    b.begin_loop(&[]);
    let old = b.atomic_global(AtomicOp::SwapU32, lock_ptr, 0, 1i32, true).unwrap();
    let old = b.read_first_lane(old);
    let got = b.cmp(CmpPred::Eq, CmpTy::U32, old, 0i32);
    b.break_if(got);
    b.sleep(1);
    b.end_loop();
}

/// Release a u32 spin lock acquired by [`acquire_lock`].
pub fn release_lock(b: &mut FnBuilder, lock_ptr: ValueId) {
    b.wait_vm(0);
    local_store_u32(b, lock_ptr, 0i32);
}

/// Read this call's monotonic epoch (`*flag_ptr + 1`).
pub fn call_epoch(b: &mut FnBuilder, w: &Window, rank: impl Into<Opnd>, flag_off: impl Into<Opnd>) -> (ValueId, ValueId) {
    let fp = w.lsa_ptr(b, rank, flag_off);
    let cur = local_load_u32(b, fp);
    let next = b.add_i32(cur, 1i32);
    (next, fp)
}

/// Post WAR credit (`epoch`) into `peer`'s `credit[rank]` slot.
pub fn post_credit(b: &mut FnBuilder, w: &Window, rank: ValueId, peer: impl Into<Opnd>, credit_off: impl Into<Opnd>, epoch: impl Into<Opnd>) {
    let base = w.lsa_ptr(b, peer, credit_off);
    let off = b.shl_i32(rank, 2);
    let slot = b.ptr_add(base, off);
    let slot = b.remote_ptr(slot, "mori war credit post");
    signal_store_u32(b, slot, epoch);
}

/// Wait until `peer` has posted WAR credit reaching `epoch` (wrap-safe modulo 2^32, wave32 / gfx1250 safe).
pub fn wait_credit_w(b: &mut FnBuilder, w: &Window, rank: impl Into<Opnd>, peer: ValueId, credit_off: impl Into<Opnd>, epoch: impl Into<Opnd>, wave32: bool) {
    let base = w.lsa_ptr(b, rank, credit_off);
    let off = b.shl_i32(peer, 2);
    let slot = b.ptr_add(base, off);
    let slot = b.remote_ptr(slot, "mori war credit wait");
    spin_reach_u32_w(b, slot, epoch, wave32);
}

/// Wait until `peer` has posted WAR credit reaching `epoch` (wrap-safe modulo 2^32).
pub fn wait_credit(b: &mut FnBuilder, w: &Window, rank: impl Into<Opnd>, peer: ValueId, credit_off: impl Into<Opnd>, epoch: impl Into<Opnd>) {
    wait_credit_w(b, w, rank, peer, credit_off, epoch, false);
}

// ------------------------------------------------------------------------------------------------
// CU-side xGMI P2P direct-push communication primitives (inspired by Plugin POC SP small-shape r19/r22):
// - 16-byte system-coherent (`SC0 | SC1`, aux=17) MUBUF direct xGMI stores (`push16`)
// - Exact W4-C1 system-scope release (`fence_system(wb=true)` -> `signal_store_u32`)
// - System-coherent acquire (`spin_reach_u32` -> `fence_system(inv=true)` / `rx_bypass` loads)
// - Zero SDMA queue lock / packet / doorbell overhead; works even when `MORI_ENABLE_SDMA=0`.
// ------------------------------------------------------------------------------------------------

/// High-throughput CTA-wide 16-byte (`b128`) CU copy from `src_ptr` to `dst_ptr` (`total_bytes`,
/// 16-byte aligned). Uses 4x-unrolled pipelined `global_load_dwordx4 ... nt` reads and
/// `global_store_dwordx4 ... sc0 sc1` (`CachePolicy::SYSTEM`, Plugin POC `push16`) remote xGMI P2P writes.
pub fn cu_copy_b128(
    b: &mut FnBuilder,
    src_ptr: ValueId,
    dst_ptr: ValueId,
    total_bytes: ValueId,
    tid: ValueId,
    nthreads: i32,
    remote_dst: bool,
) {
    let dst_pol = if remote_dst { CachePolicy::SYSTEM } else { CachePolicy::NONE };
    let v0 = b.bind_i32(ev(tid) << 4);
    let step_1 = nthreads * 16;
    let step_4 = step_1 * 4;
    // Fast 4x-unrolled full-block loop (`off + step_4 <= total_bytes`: 64B/thread in flight, zero tail check!)
    let iv = b.begin_loop(&[(DType::I32, Opnd::I32(0))]);
    let off = iv[0];
    let end4 = b.add_i32(Opnd::Var(off), step_4);
    let can4 = b.cmp(CmpPred::Le, CmpTy::I32, end4, total_bytes);
    let not4 = not_i1(b, can4);
    b.break_if(not4);
    let o0 = b.add_i32(Opnd::Var(off), v0);
    let mut xs = [o0; 4];
    let mut ds = [o0; 4];
    for k in 0..4usize {
        let ok = if k == 0 { o0 } else { b.add_i32(o0, (k as i32) * step_1) };
        let sp = b.ptr_add(src_ptr, ok);
        let sp = b.remote_ptr(sp, "mori cu copy src4");
        let dp = b.ptr_add(dst_ptr, ok);
        let dp = b.remote_ptr(dp, "mori cu copy dst4");
        xs[k] = b.load_global_c(sp, 0, MemTy::B128, CachePolicy::NT);
        ds[k] = dp;
    }
    for k in 0..4usize {
        b.store_global_c(ds[k], 0, xs[k], MemTy::B128, false, dst_pol);
    }
    b.set_var(off, end4);
    b.end_loop();

    // Tail loop (wave-uniform 4 KiB steps for remaining `< step_4` bytes; exact for all 4 KiB-aligned chunks!)
    let tv = b.begin_loop(&[(DType::I32, Opnd::Var(off))]);
    let toff = tv[0];
    let tend = b.add_i32(Opnd::Var(toff), step_1);
    let tcan = b.cmp(CmpPred::Le, CmpTy::I32, tend, total_bytes);
    let tnot = not_i1(b, tcan);
    b.break_if(tnot);
    let cur = b.add_i32(Opnd::Var(toff), v0);
    let sp = b.ptr_add(src_ptr, cur);
    let sp = b.remote_ptr(sp, "mori cu copy src tail");
    let dp = b.ptr_add(dst_ptr, cur);
    let dp = b.remote_ptr(dp, "mori cu copy dst tail");
    let x = b.load_global_c(sp, 0, MemTy::B128, CachePolicy::NT);
    b.store_global_c(dp, 0, x, MemTy::B128, false, dst_pol);
    b.set_var(toff, tend);
    b.end_loop();
}

/// W4-C1 exact system-scope release store: `buffer_wbl2 sc0 sc1` + `s_waitcnt vmcnt(0)` ->
/// system-scope `global_store_dword ... sc0 sc1` publishing `val` to `remote_flag_ptr`.
/// Caller must ensure all CTA waves have retired their `push16` stores (`wait_vm(0)` + `barrier()`).
pub fn cu_release_signal_u32(b: &mut FnBuilder, remote_flag_ptr: ValueId, val: impl Into<Opnd>) {
    b.fence_system_release();
    signal_store_u32(b, remote_flag_ptr, val);
}

/// System-scope acquire wait: spins on `local_flag_ptr` until `(i32)(*ptr - target) >= 0`,
/// then optionally invalidates L1/L2 (`buffer_inv sc0 sc1`) so subsequent reads see fresh peer data.
pub fn cu_acquire_signal_u32(b: &mut FnBuilder, local_flag_ptr: ValueId, target: impl Into<Opnd>, inv_cache: bool) {
    spin_reach_u32(b, local_flag_ptr, target);
    if inv_cache {
        b.fence_system_acquire();
    }
}

/// Wave-0 parallel cross-rank all-to-all barrier over LSA flags at `start_off[0..world_size]`:
/// flushes prior writes (`fence_system_release`), signals all `P` ranks (`lanes 0..P-1`),
/// waits for all `P` ranks to reach `epoch`, and optionally invalidates caches (`inv_after`).
pub fn cu_all_to_all_barrier_w(
    b: &mut FnBuilder,
    w: &Window,
    rank: ValueId,
    world_size: ValueId,
    start_off: ValueId,
    epoch: ValueId,
    tid: ValueId,
    inv_after: bool,
    wave32: bool,
) {
    b.fence_system_release();
    let lt = b.cmp(CmpPred::Lt, CmpTy::U32, tid, world_size);
    let amask = b.ballot(lt).0;
    with_mask_lo(b, amask, |b| {
        let r4 = b.shl_i32(rank, 2);
        let pb = w.lsa_ptr(b, tid, start_off);
        let ps = b.ptr_add(pb, r4);
        let ps = b.remote_ptr(ps, "mori cu barrier arrival store");
        signal_store_u32(b, ps, epoch);
        let t4 = b.shl_i32(tid, 2);
        let sb = w.lsa_ptr(b, rank, start_off);
        let ss = b.ptr_add(sb, t4);
        let ss = b.remote_ptr(ss, "mori cu barrier arrival wait");
        spin_reach_u32_w(b, ss, epoch, wave32);
    });
    if inv_after {
        b.fence_system_acquire();
    }
}

/// Wave-0 parallel cross-rank all-to-all barrier (wave64 / gfx950).
pub fn cu_all_to_all_barrier(
    b: &mut FnBuilder,
    w: &Window,
    rank: ValueId,
    world_size: ValueId,
    start_off: ValueId,
    epoch: ValueId,
    tid: ValueId,
    inv_after: bool,
) {
    cu_all_to_all_barrier_w(b, w, rank, world_size, start_off, epoch, tid, inv_after, false);
}
