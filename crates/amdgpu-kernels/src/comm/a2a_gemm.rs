//! Fused Ulysses All-to-All + FP8 PTPC GEMM over Mori CCO SDMA (`gfx950` / MI355X).
//!
//! Optimized architecture:
//! - Reuses the 4-wave pin-AGPR, MUBUF LDS-DMA, `Cadence::RegStaged` + `slotfill` GEMM mainloop
//!   (`256x256` CTA) with rank-rotated K-segment addressing (`send[rank]` first, then `recv[src]`).
//! - Zero division / zero VALU / zero `v_rcp_f32` inside the K-loop:
//!   - `wait="tile"` and `plain`: single unbroken `RegStaged` K-loop using precomputed pure-SALU
//!     multiply-shift `(t * magic) >> 16` to map K-tile -> `(seg, in_seg)` with zero pipeline bubbles.
//!   - `wait="segment"`: **2-level K-segment loop** (`for seg in 0..P { if seg > 0 { wait_band };
//!     inner RegStaged(ks); }`) accumulating directly into persistent `acc[0..63]` so EVERY segment
//!     runs the completely branch-free `RegStaged + slotfill + rewait` pipeline while overlapping
//!     local `send[rank]` compute with remote SDMA transfer, and using pre-resolved `signal_buf` /
//!     `sig_base` pointers (1 global load per remote segment, zero handle reloads).
//! - Intra-band XCD-aware tile swizzle maximizes L2 B-panel reuse within each band while keeping
//!   band-major completion order (Block 0 posts all bands with hoisted `SdmaQueue` handle, takes
//!   the last tile, and drains after its own epilogue).

use amdgpu_dsl::{
    AtomicOp, BinOp, CmpPred, CmpTy, CompileProfile, DType, Ext, FnBuilder, Function, I32, Op,
    Opnd, ValueId, VarId,
};
use amdgpu_isa::{MmaAtom, DS_READ_B128X2};
use amdgpu_layout::{make_layout, tup, ComposedLayout, Swizzle};
use amdgpu_stage::gemm::body::{Body, BodyParams};
use amdgpu_stage::gemm::{Elem, Scales};
use amdgpu_stage::mori_cco::{
    call_epoch, local_load_u32, local_store_u32, signal_load_u32, signal_store_u32,
    spin_reach_u32, with_lane0, with_mask_lo, MoriCcoAbi, SdmaCtx, Window,
};
use amdgpu_stage::{Cadence, PipeBody, Pipeline};
use amdgpu_tile::dma_plan::{dma_plan, dma_plan_rows_pad, smem_block};
use amdgpu_tile::{
    ev, make_tiled_copy_a, make_tiled_copy_b, make_tiled_mma, Ctx, Lane, LdsPlan, Role, SlotIdx,
    TileIt,
};

const EPI_PITCH: i64 = 272;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitMode {
    Tile,
    Segment,
}

#[derive(Clone, Copy, Debug)]
pub struct A2aGemmCfg {
    pub cta_m: i64,
    pub waves: i64,
    pub fuse: bool,
    pub wait: WaitMode,
    pub acquire_inv: bool,
    pub self_from_send: bool,
    pub xcd_swizzle: bool,
    /// If true, fuse `barrier1` (sig_base snapshot + cross-rank barrier + epoch bump) into the last-arriving CTA!
    pub inline_bar1: bool,
}

pub fn by_name(name: &str) -> Option<Function> {
    match name {
        "a2a_gemm_fp8_256x256_tile" => Some(build(name, A2aGemmCfg { cta_m: 256, waves: 4, fuse: true, wait: WaitMode::Tile, acquire_inv: true, self_from_send: true, xcd_swizzle: false, inline_bar1: false })),
        "a2a_gemm_fp8_256x256_tile_an" => Some(build(name, A2aGemmCfg { cta_m: 256, waves: 4, fuse: true, wait: WaitMode::Tile, acquire_inv: false, self_from_send: true, xcd_swizzle: false, inline_bar1: false })),
        "a2a_gemm_fp8_256x256_tile_1k" => Some(build(name, A2aGemmCfg { cta_m: 256, waves: 4, fuse: true, wait: WaitMode::Tile, acquire_inv: false, self_from_send: true, xcd_swizzle: false, inline_bar1: true })),
        "a2a_gemm_fp8_256x256_tile_1k_inv" => Some(build(name, A2aGemmCfg { cta_m: 256, waves: 4, fuse: true, wait: WaitMode::Tile, acquire_inv: true, self_from_send: true, xcd_swizzle: false, inline_bar1: true })),
        "a2a_gemm_fp8_256x256_seg" => Some(build(name, A2aGemmCfg { cta_m: 256, waves: 4, fuse: true, wait: WaitMode::Segment, acquire_inv: true, self_from_send: true, xcd_swizzle: false, inline_bar1: false })),
        "a2a_gemm_fp8_256x256_seg_an" => Some(build(name, A2aGemmCfg { cta_m: 256, waves: 4, fuse: true, wait: WaitMode::Segment, acquire_inv: false, self_from_send: true, xcd_swizzle: false, inline_bar1: false })),
        "a2a_gemm_fp8_256x256_seg_1k" => Some(build(name, A2aGemmCfg { cta_m: 256, waves: 4, fuse: true, wait: WaitMode::Segment, acquire_inv: false, self_from_send: true, xcd_swizzle: false, inline_bar1: true })),
        "a2a_gemm_fp8_256x256_seg_1k_inv" => Some(build(name, A2aGemmCfg { cta_m: 256, waves: 4, fuse: true, wait: WaitMode::Segment, acquire_inv: true, self_from_send: true, xcd_swizzle: false, inline_bar1: true })),
        "a2a_gemm_fp8_128x256_tile_1k" => Some(build(name, A2aGemmCfg { cta_m: 128, waves: 4, fuse: true, wait: WaitMode::Tile, acquire_inv: false, self_from_send: true, xcd_swizzle: false, inline_bar1: true })),
        "a2a_gemm_fp8_128x256_tile_1k_inv" => Some(build(name, A2aGemmCfg { cta_m: 128, waves: 4, fuse: true, wait: WaitMode::Tile, acquire_inv: true, self_from_send: true, xcd_swizzle: false, inline_bar1: true })),
        "a2a_gemm_fp8_128x256_seg_1k" => Some(build(name, A2aGemmCfg { cta_m: 128, waves: 4, fuse: true, wait: WaitMode::Segment, acquire_inv: false, self_from_send: true, xcd_swizzle: false, inline_bar1: true })),
        "a2a_gemm_fp8_128x256_seg_1k_inv" => Some(build(name, A2aGemmCfg { cta_m: 128, waves: 4, fuse: true, wait: WaitMode::Segment, acquire_inv: true, self_from_send: true, xcd_swizzle: false, inline_bar1: true })),
        "a2a_gemm_fp8_256x256_plain" => Some(build(name, A2aGemmCfg { cta_m: 256, waves: 4, fuse: false, wait: WaitMode::Tile, acquire_inv: false, self_from_send: true, xcd_swizzle: false, inline_bar1: false })),
        "a2a_gemm_fp8_256x256_plain_rv" => Some(build(name, A2aGemmCfg { cta_m: 256, waves: 4, fuse: false, wait: WaitMode::Tile, acquire_inv: false, self_from_send: false, xcd_swizzle: false, inline_bar1: false })),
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

fn declare_abi_and_contract(b: &mut FnBuilder, cta_m: i64) {
    // 0..56: GEMM operands (ptr_a = local window starting at send_off, spanning send + recv = 2 * M * K bytes)
    b.arg("ptr_a", DType::Ptr, 0, 8);
    b.arg("ptr_b", DType::Ptr, 8, 8);
    b.arg("ptr_c", DType::Ptr, 16, 8);
    b.arg("m", DType::I32, 24, 4);
    b.arg("n_dim", DType::I32, 28, 4);
    b.arg("k", DType::I32, 32, 4);
    b.arg("kb", DType::I32, 36, 4);
    b.arg("ptr_sfa", DType::Ptr, 40, 8);
    b.arg("ptr_sfb", DType::Ptr, 48, 8);
    // 56..120: Mori CCO & A2A segment geometry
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
    b.sym_range("MT", 1, 16384 / cta_m);
    b.sym_range("NT", 1, 24576 / 256);
    b.sym_range("KT", 2, 256);
    let m = mt.clone() * Ext::c(cta_m);
    let n = nt.clone() * Ext::c(256);
    let k = kt.clone() * Ext::c(128);
    b.ka_is(24, m.clone());
    b.ka_is(28, n.clone());
    b.ka_is(32, k.clone());
    b.ka_is(36, kt);
    b.ka_range(76, 2, 8);
    b.grid_is(0, mt.clone() * nt.clone());
    b.arg_tensor("ptr_a", Ext::c(2) * m.clone() * k.clone());
    b.arg_tensor("ptr_b", n.clone() * k);
    b.arg_tensor("ptr_c", Ext::c(2) * m.clone() * n.clone());
    b.arg_tensor("ptr_sfa", Ext::c(4) * m);
    b.arg_tensor("ptr_sfb", Ext::c(4) * n);
}

/// Emit one combined `move.ab_stage` (A DMAs + B DMAs) for wave-uniform SGPR origins `(ka, kb)`.
fn emit_combined_ab_stage(b: &mut FnBuilder, inner: &Body, slot: &SlotIdx, ka: ValueId, kb: ValueId) {
    let phase = amdgpu_dsl::StageContract::ANY_PHASE;
    let _ = inner.a_s.at(slot).off_v(b);
    let _ = inner.b_s.at(slot).off_v(b);
    let mut u = amdgpu_stage::weave::Units::new();
    let passes = [
        (&inner.a_s, &inner.a_dma, inner.rsrc_a, inner.a_wave, ka),
        (&inner.b_s, &inner.b_dma, inner.rsrc_b, inner.b_wave, kb),
    ];
    for (sh, dma, rsrc, wave, org) in passes {
        let uname = sh.name.to_string();
        let (_, mine) = u.capture(b, format!("ab.{uname}.setup"), |b| {
            let o = sh.at(slot).off_v(b);
            let sbase = b.bind_i32(o + sh.base as i32 + ev(wave));
            let mut m0s: Vec<(i32, ValueId)> = Vec::new();
            let mut mine: Vec<(ValueId, i32, ValueId)> = Vec::new();
            for (g, lds) in dma.issues.iter() {
                let grp = dma.group(*lds);
                if !m0s.iter().any(|x| x.0 == grp) {
                    let v = b.bind_i32(ev(sbase) + dma.act(*lds).0);
                    let v = b.read_first_lane(v);
                    m0s.push((grp, v));
                }
                mine.push((*g, *lds, m0s.iter().find(|x| x.0 == grp).unwrap().1));
            }
            mine
        });
        for (q, &(g, lds, m0)) in mine.iter().enumerate() {
            u.capture(b, format!("ab.{uname}.{q}"), |b| {
                sh.at(slot).write(b, |b| b.load_buffer_lds(rsrc, g, org, m0, dma.act(lds).1, 4))
            });
        }
    }
    let contract = amdgpu_dsl::StageContract { barrier_phase: phase, roles: vec!["all".to_string()], ..Default::default() };
    amdgpu_stage::stage::StageInst::new("move.ab_stage", amdgpu_stage::stage::Prim::M, "gemm.ab_stage", contract, u)
        .param("slots", 2)
        .emit(b);
}

/// Pure-SALU single-loop segmented PipeBody for `wait="tile"` and `plain`:
/// maps K-tile `t = key0 >> 7` -> `(seg, in_seg)` via precomputed multiply-shift `(t * ks_magic) >> 16`
/// (zero division, zero VALU, zero branches inside the K-loop -> 100% full `slotfill`!).
struct TileSegBody {
    inner: Body,
    self_from_send: bool,
    rank: ValueId,
    ws: ValueId,
    ks_tiles: ValueId,
    ks_magic: ValueId,
    k_shard: ValueId,
    slab_bytes: ValueId,
    recv_rel_off: ValueId,
    a_row_org: ValueId,
    b_org: ValueId,
    /// Optional per-segment wait (`wait="segment"` inside single unbroken RegStaged loop — zero ring drain bubbles!).
    seg_wait: Option<(ValueId, ValueId, ValueId, ValueId, ValueId, bool)>,
}

impl PipeBody for TileSegBody {
    fn stage(&mut self, b: &mut FnBuilder, _role: Role, key0: &I32, slot: &SlotIdx) {
        // Pure scalar multiply-shift inside `ab.setup`: seg = ((key0 >> 7) * ks_magic) >> 16.
        // All operands (`key0`, `ks_magic`, `ks_tiles`, `rank`, `ws`, `k_shard`, `slab_bytes`,
        // `recv_rel_off`, `a_row_org`, `b_org`) are wave-uniform SGPRs -> 0 VALU in K-loop!
        let t = b.bind_i32(key0.clone().lshr(7));
        let seg = b.bind_i32((ev(t) * ev(self.ks_magic)).lshr(16));
        let in_seg_t = b.bind_i32(ev(t) - ev(seg) * ev(self.ks_tiles));
        let in_seg = b.bind_i32(ev(in_seg_t) << 7);
        let src_sum = b.bind_i32(ev(self.rank) + ev(seg));
        let src = b.bind_i32(ev(src_sum) - ev(src_sum).ge(ev(self.ws)).select_i32(ev(self.ws), 0));

        if let Some((sb_base_s, sig_buf_s, num_q_s, my_qid_s, chunk, acq_inv)) = self.seg_wait {
            let is_start = b.cmp(CmpPred::Eq, CmpTy::I32, in_seg_t, 0i32);
            let is_remote = b.cmp(CmpPred::Ne, CmpTy::I32, seg, 0i32);
            let m0 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(is_start), a: Opnd::I32(1), b: Opnd::I32(0) });
            let m1 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(is_remote), a: Opnd::I32(1), b: Opnd::I32(0) });
            let m = b.let_(Op::AndI32(Opnd::Val(m0), Opnd::Val(m1)));
            let m = b.read_first_lane(m);
            let do_wait = b.cmp(CmpPred::Ne, CmpTy::I32, m, 0i32);
            b.begin_if(do_wait);
            {
                let src_u = b.read_first_lane(src);
                with_lane0(b, |b| {
                    let s4 = b.shl_i32(src_u, 2);
                    let sb_a = b.ptr_add(sb_base_s, s4);
                    let sb_ptr = b.remote_ptr(sb_a, "mori a2a_gemm seg sb");
                    let base_cnt = local_load_u32(b, sb_ptr);
                    let tgt = b.bind_i32(ev(base_cnt) + ev(chunk) + 1);
                    let sig_off = b.bind_i32((ev(src_u) * ev(num_q_s) + ev(my_qid_s)) << 3);
                    let sig_a = b.ptr_add(sig_buf_s, sig_off);
                    let sig_ptr = b.remote_ptr(sig_a, "mori a2a_gemm seg sig");
                    spin_reach_u32(b, sig_ptr, tgt);
                    if acq_inv {
                        b.fence_system_acquire();
                    }
                });
            }
            b.end_if();
        }

        let a_seg_base = if self.self_from_send {
            let send_p = b.bind_i32(ev(self.rank) * ev(self.slab_bytes));
            let recv_p = b.bind_i32(ev(self.recv_rel_off) + ev(src) * ev(self.slab_bytes));
            b.bind_i32(ev(seg).eq(0).select_i32(ev(send_p), ev(recv_p)))
        } else {
            b.bind_i32(ev(self.recv_rel_off) + ev(src) * ev(self.slab_bytes))
        };
        let ka = { let v = b.bind_i32(ev(a_seg_base) + ev(self.a_row_org) + ev(in_seg)); b.read_first_lane(v) };
        let kb = { let v = b.bind_i32(ev(self.b_org) + ((ev(src) * ev(self.k_shard) + ev(in_seg)) << 4)); b.read_first_lane(v) };
        emit_combined_ab_stage(b, &self.inner, slot, ka, kb);
    }
    fn prologue_stores(&mut self, b: &mut FnBuilder, role: Role) { self.inner.prologue_stores(b, role); }
    fn prologue_compute(&mut self, b: &mut FnBuilder, role: Role, t0: &TileIt) { self.inner.prologue_compute(b, role, t0); }
    fn loop_state(&mut self, b: &mut FnBuilder) -> Vec<(DType, Opnd)> { self.inner.loop_state(b) }
    fn bind_state(&mut self, vars: &[VarId]) { self.inner.bind_state(vars); }
    fn m_phase(&mut self, b: &mut FnBuilder, role: Role, t: &TileIt) { self.inner.m_phase(b, role, t); }
    fn pre_sync(&mut self, b: &mut FnBuilder, role: Role, t: &TileIt) { self.inner.pre_sync(b, role, t); }
    fn post_wait(&mut self, b: &mut FnBuilder, role: Role, t: &TileIt) { self.inner.post_wait(b, role, t); }
}

pub fn build(name: &str, cfg: A2aGemmCfg) -> Function {
    let abi = MoriCcoAbi::default();
    let (cta_m, cta_n) = (cfg.cta_m, 256i64);
    let (wm_cnt, wn_cnt) = (2i64, 2i64);
    let (wave_m, wave_n) = (cta_m / wm_cnt, cta_n / wn_cnt);
    let (lg_m, lg_n) = (cta_m.trailing_zeros() as i32, 8i32);
    let threads = (cfg.waves * 64) as u32;

    let mut b = FnBuilder::new(name, threads);
    b.compile_profile(CompileProfile::Gemm);
    b.sched_opts("rewait,slotfill");
    declare_abi_and_contract(&mut b, cta_m);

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

    // ---- Block 0 poster: wave 0 lanes 0..P-1 push all `chunks` bands with HOISTED SdmaQueue handle ----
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
            // When `acquire_inv` is set (safe for cached CCO windows / CCO_UNCACHED_WINDOW=0),
            // emit a full system release fence so SDMA sees any L2-cached send writes; on the
            // uncached-window fast path (`acquire="none"`), `wait_vm(0)` avoids stalling Band 0 on L2 flush.
            if cfg.acquire_inv {
                b.fence_system_release();
            } else {
                b.wait_vm(0);
            }
            with_mask_lo(&mut b, pmask, |b| {
                let w = Window::load(b, win_ptr, &abi);
                let sdma = SdmaCtx::load(b, dev_comm, &abi);
                let qid = qid_for(b, tid, queues);
                // Hoist queue handle & remote signal slot outside the band loop!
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
                let src = b.remote_ptr(src, "mori a2a_gemm post src");
                let dst = b.ptr_add(dst_base, coff);
                let dst = b.remote_ptr(dst, "mori a2a_gemm post dst");
                sdma.put_loaded(b, &q, Some(rsig), dst, src, chunk_bytes, Some(pmask));
                let nxt = b.add_i32(Opnd::Var(vc), 1i32);
                b.set_var(vc, nxt);
                b.end_loop();
            });
        }
        b.end_if();
    }

    // ---- Band-major (+ optional intra-band XCD-aware) tile mapping (Block 0 takes last tile) ----
    let mt = b.bind_i32(ev(m_v).lshr(lg_m));
    let nt = b.bind_i32(ev(n_v).lshr(lg_n));
    let tiles = b.bind_i32(ev(mt) * ev(nt));
    let tile = if cfg.fuse {
        let is0 = b.cmp(CmpPred::Eq, CmpTy::I32, t_lin, 0i32);
        let tm1 = b.bind_i32(ev(tiles) - 1);
        let dm1 = b.bind_i32(ev(t_lin) - 1);
        b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(is0), a: Opnd::Val(tm1), b: Opnd::Val(dm1) })
    } else {
        t_lin
    };
    let tpc = b.bind_i32(ev(mtpc) * ev(nt));
    let ch_raw = udiv_small(&mut b, tile, tpc);
    let rem = b.bind_i32(ev(tile) - ev(ch_raw) * ev(tpc));
    let (local_m, bx_raw) = if cfg.xcd_swizzle {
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
    let by_raw = b.bind_i32(ev(ch_raw) * ev(mtpc) + ev(local_m));
    let by = { let v = b.bind_i32(ev(by_raw).max(0).min(ev(mt) - 1)); b.read_first_lane(v) };
    let bx = { let v = b.bind_i32(ev(bx_raw).max(0).min(ev(nt) - 1)); b.read_first_lane(v) };
    let chunk = b.read_first_lane(ch_raw);

    // ---- `wait="tile"`: wave 0 waits for ALL P-1 peers' band `chunk` IN PARALLEL across P-1 lanes! ----
    if cfg.fuse && cfg.wait == WaitMode::Tile {
        let is_w0 = b.bind_cond(lane.wave().eq(0));
        b.begin_if(is_w0);
        {
            let pmask = peer_mask_lo(&mut b, tid, ws, rank);
            with_mask_lo(&mut b, pmask, |b| {
                let w = Window::load(b, win_ptr, &abi);
                let sdma = SdmaCtx::load(b, dev_comm, &abi);
                let my_qid = qid_for(b, rank, queues);
                let sb_base = w.lsa_ptr(b, rank, sig_base_off);
                let t4 = b.shl_i32(tid, 2);
                let sb_ptr = b.ptr_add(sb_base, t4);
                let sb_ptr = b.remote_ptr(sb_ptr, "mori a2a_gemm tile sig_base");
                let base_cnt = local_load_u32(b, sb_ptr);
                let tgt = b.bind_i32(ev(base_cnt) + ev(chunk) + 1);
                let sig_slot = sdma.signal_slot(b, tid, my_qid);
                spin_reach_u32(b, sig_slot, tgt);
            });
            if cfg.acquire_inv {
                with_lane0(&mut b, |b| {
                    b.fence_system_acquire();
                });
            }
        }
        b.end_if();
        b.barrier();
    }

    let wm = b.bind_i32(lane.wave() & ((wm_cnt - 1) as i32));
    let wn = b.bind_i32(lane.wave().lshr(wm_cnt.trailing_zeros() as i32));

    // ---- Layout symbols ----
    let mut ctx = Ctx::new();
    let s_lane = ctx.sym("lane", 0, 63, lane.lane());
    let s_tid = ctx.sym("tid", 0, (threads as i64) - 1, ev(tid));
    let s_ks = ctx.sym("K_SHARD", 128, 1 << 20, ev(k_shard));
    let s_k = ctx.sym("K", 128, 1 << 20, ev(k_v));
    let s_n = ctx.sym("N", 256, 1 << 20, ev(n_v));
    let s_wm = ctx.sym("wm", 0, wm_cnt - 1, ev(wm));
    let s_wn = ctx.sym("wn", 0, wn_cnt - 1, ev(wn));

    let mma = make_tiled_mma(MmaAtom::mfma_scale_16x16x128_f8(), true);
    let copy_a = make_tiled_copy_a(DS_READ_B128X2, &mma);
    let copy_b = make_tiled_copy_b(DS_READ_B128X2, &mma);

    // ---- LDS ring + epilogue staging ----
    let mut lds = LdsPlan::new();
    let a_bytes = cta_m / 8 * 1056;
    let a_s = lds.ring("A", a_bytes, 2, amdgpu_tile::Layout::Linear);
    let b_s = lds.ring("B", cta_n * 128, 2, amdgpu_tile::Layout::Linear);
    let sc_s = lds.ring("SC", 4 * 512, 2, amdgpu_tile::Layout::Linear);
    let per_wave = wave_m * EPI_PITCH;
    let epi = lds.private("EPI", per_wave, cfg.waves as u32, &[&a_s, &b_s, &sc_s]);
    lds.commit(&mut b);

    let view = ComposedLayout::new(Swizzle::none(), smem_block());
    let a_view = ComposedLayout::new(Swizzle::none(), make_layout(tup![tup![8, 2], 128], tup![tup![128, 1056], 1]));
    let a_blk = 2112;
    let a_place: Vec<i64> = (0..wave_m / 16).map(|i| a_blk * i).collect();
    let b_place: Vec<i64> = (0..wave_n / 16).map(|j| 2048 * j).collect();
    let a_glob = make_layout(tup![cta_m, 128], tup![s_ks.clone(), 1]);
    let b_glob = make_layout(tup![tup![16, cta_n / 16], tup![16, 8]], tup![tup![16, s_k.mul_c(16)], tup![1, 256]]);
    let a_dma = dma_plan_rows_pad(&mut b, &ctx, &s_tid, cta_m, &a_glob, 8192, cfg.waves);
    let b_dma = dma_plan(&mut b, &ctx, &s_tid, cta_n, &b_glob, 8192, cfg.waves);
    let a_wave = b.bind_i32(lane.wave() * (a_bytes / cfg.waves) as i32);
    let b_wave = b.bind_i32(lane.wave() * (cta_n * 128 / cfg.waves) as i32);

    let rsrc_a = { let n = b.bind_i32((ev(m_v) * ev(k_v)) << 1); let n = b.read_first_lane(n); b.buffer_desc_dyn(ptr_a, n) };
    let rsrc_b = { let n = b.bind_i32(ev(n_v) * ev(k_v)); let n = b.read_first_lane(n); b.buffer_desc_dyn(ptr_b, n) };
    let rsrc_sfa = { let n = b.bind_i32(ev(m_v) << 2); let n = b.read_first_lane(n); b.buffer_desc_dyn(ptr_sfa, n) };
    let rsrc_sfb = { let n = b.bind_i32(ev(n_v) << 2); let n = b.read_first_lane(n); b.buffer_desc_dyn(ptr_sfb, n) };
    let a_row_org = { let v = b.bind_i32((ev(by) << lg_m) * ev(k_shard)); b.read_first_lane(v) };
    let b_org = { let v = b.bind_i32((ev(bx) << lg_n) * ev(k_v)); b.read_first_lane(v) };
    let late_vm = (a_dma.issues.len() + b_dma.issues.len()) as u8;

    let mut a_rd = copy_a.partition_lds(&mut b, &ctx, &s_lane, &a_s, &a_view, &a_place);
    let mut b_rd = copy_b.partition_lds(&mut b, &ctx, &s_lane, &b_s, &view, &b_place);
    let a_wo = ctx.lower(&s_wm.mul_c(wave_m / 16 * a_blk));
    let b_wo = ctx.lower(&s_wn.mul_c(wave_n / 16 * 2048));
    a_rd.bases = a_rd.bases.iter().map(|x| b.let_i32(x + &a_wo)).collect();
    b_rd.bases = b_rd.bases.iter().map(|x| b.let_i32(x + &b_wo)).collect();
    let zero4 = b.frag_zero(DType::Frag4);
    let unit = Some((b.bind_i32(lane.lane().lshr(6) + 0x7F7F_7F7F), b.bind_i32(lane.lane().lshr(6) + 0x7F)));

    let ks_tiles = b.bind_i32(ev(k_shard).lshr(7));

    let acc_vars: Vec<VarId> = {
        // Single unbroken `RegStaged` K-loop for ALL modes (`tile`, `segment`, `plain`) — zero segment-boundary ring drain bubbles!
        let seg_wait = (cfg.fuse && cfg.wait == WaitMode::Segment).then(|| {
            let w_pre = Window::load(&mut b, win_ptr, &abi);
            let sdma_pre = SdmaCtx::load(&mut b, dev_comm, &abi);
            let my_qid = qid_for(&mut b, rank, queues);
            let sb_base = w_pre.lsa_ptr(&mut b, rank, sig_base_off);
            let sb_lo = { let x = b.ptr_lo(sb_base); b.read_first_lane(x) };
            let sb_hi = { let x = b.ptr_hi(sb_base); b.read_first_lane(x) };
            let sb_cat = b.ptr_cat(sb_lo, sb_hi);
            let sb_base_s = b.remote_ptr(sb_cat, "mori a2a_gemm pre sig_base");
            let sig_lo = { let x = b.ptr_lo(sdma_pre.signal_buf); b.read_first_lane(x) };
            let sig_hi = { let x = b.ptr_hi(sdma_pre.signal_buf); b.read_first_lane(x) };
            let sig_cat = b.ptr_cat(sig_lo, sig_hi);
            let sig_buf_s = b.remote_ptr(sig_cat, "mori a2a_gemm pre signalBuf");
            let num_q_s = b.read_first_lane(sdma_pre.num_queue);
            let my_qid_s = b.read_first_lane(my_qid);
            (sb_base_s, sig_buf_s, num_q_s, my_qid_s, chunk, cfg.acquire_inv)
        });
        let ks_magic = {
            let num = b.bind_i32(ev(ks_tiles) + 65535);
            let q = udiv_small(&mut b, num, ks_tiles);
            b.read_first_lane(q)
        };
        let (pre_sync_mmas, mid_sync_mmas) = if wave_m == 64 { (4, 2) } else { (5, 3) };
        let inner = Body {
            params: BodyParams { elem: Elem::Fp8, scales: Scales::RowCol, wave_m, wave_n, pre_sync_mmas, mid_sync_mmas },
            kb_v, panel: None, mma: mma.clone(), a_s, b_s, a_dma, b_dma,
            a_org: a_row_org, b_org, a_wave, b_wave, rsrc_a, rsrc_b, rsrc_sfa, rsrc_sfb,
            a_rd_x: Vec::new(), a_hi: a_bytes as i32, w4_shift: None, a_rd, b_rd, zero4,
            acc: Vec::new(), staged: None, rv: None, npre_done: 0, stamp: None, unit,
            mx32: None, bs128: None, conv: None, pending: Default::default(), defer_stage: Default::default(), shuf_prefetched: Default::default(), zb: None,
            odd_by: std::cell::Cell::new(0), tail_shifted: std::cell::Cell::new(false), sc_dma: None,
        };
        let mut pipe = Pipeline::new(Cadence::RegStaged, kb_v, k_v, 128, Ext::ka(36));
        pipe.late_tile1_vm = late_vm;
        pipe.scalar_exit = true;
        let mut tbody = TileSegBody {
            inner,
            self_from_send: cfg.self_from_send,
            rank,
            ws,
            ks_tiles,
            ks_magic,
            k_shard,
            slab_bytes,
            recv_rel_off,
            a_row_org,
            b_org,
            seg_wait,
        };
        pipe.run(&mut b, Role::All, &mut tbody);
        for v in tbody.inner.acc.iter().take(24) {
            b.pin_agpr(*v);
        }
        if let Some((bv, av, _, _)) = &tbody.inner.rv {
            for v in bv.iter().chain(av.iter()) {
                b.pin_agpr(*v);
            }
        }
        tbody.inner.acc
    };

    // ---- Standard LDS-staged bf16 epilogue into local C [M, N] ----
    let epi_phases = if wave_m == 64 { 4 } else { 8 };
    crate::gemm::epilogue::lds_epilogue(
        &mut b, &ctx, &mma, &epi, &acc_vars, &lane, &s_lane, &s_n,
        ptr_c, m_v, n_v, bx, by, wm, wn, lg_m, lg_n, wave_m, wave_n, epi_phases,
        Some((rsrc_sfa, rsrc_sfb)), false,
    );

    // ---- Block 0 drain (+ optional single-kernel last-arriver inline `barrier1`!) ----
    if cfg.fuse {
        b.wait_vm(0);
        b.barrier();
        let is_b0 = b.cmp(CmpPred::Eq, CmpTy::I32, t_lin, 0i32);
        let is_w0 = b.bind_cond(lane.wave().eq(0));
        let m0 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(is_b0), a: Opnd::I32(1), b: Opnd::I32(0) });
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
            // Ensure Block 0's quiet_queue has finished before Block 0 signals CTA completion.
            b.barrier();
            let is_w0_b = b.bind_cond(lane.wave().eq(0));
            b.begin_if(is_w0_b);
            {
                let epoch_off = b.let_(Op::KernargI32 { offset: 120 });
                let bar_off = b.let_(Op::KernargI32 { offset: 124 });
                let w_b = Window::load(&mut b, win_ptr, &abi);
                // Control slot at `bar_off + 64` (inside Mori's 4 KiB zeroed control header).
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
                    // 1. Re-snapshot sig_base[peer] BEFORE publishing barrier1!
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
                    // 2. Cross-rank barrier1 (`sc0 sc1` publish + wrap-safe spin)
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
                    // 3. Advance epoch
                    with_lane0(&mut b, |b| {
                        local_store_u32(b, ep_ptr, ep);
                    });
                }
                b.end_if();
            }
            b.end_if();
            b.barrier();
        }
    }

    b.finish()
}
