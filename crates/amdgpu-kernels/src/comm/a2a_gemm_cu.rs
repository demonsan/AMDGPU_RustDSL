//! Fused Ulysses All-to-All + FP8 PTPC GEMM over native CU xGMI P2P push (`gfx950` / MI355X).
//!
//! Inspired by Plugin POC's SP small-shape CU communication scheme (`r19`/`r22`/`r23`):
//! - **Dedicated XCD-balanced CU Push CTAs** (`t_lin < (P - 1) * chunks`): each push CTA handles one
//!   `(peer, chunk)` slice using 4x-unrolled 16-byte `NT` reads + system-coherent `SC0 | SC1` (`push16`)
//!   MUBUF stores directly into `peer.recv[rank]`, followed by exact W4-C1 `cu_release_signal_u32`.
//!   Zero SDMA queue lock / packet / doorbell / `quiet_queue` latency; works without `MORI_ENABLE_SDMA=1`.
//! - **Single unbroken `RegStaged + slotfill` GEMM K-loop**: GEMM CTAs (`t_lin >= num_push_ctas`)
//!   immediately compute on local `send[rank]` (`seg == 0`) at `t = 0` concurrently with CU Push CTAs,
//!   then at the start of each remote segment `seg = 1..P-1` (`in_seg_t == 0`) run `cu_acquire_signal_u32`
//!   (`spin_reach_u32` + `buffer_inv sc0 sc1` `rx_bypass`) with ZERO pipeline drain bubbles!
//! - **Single-kernel WAR-safe inline barrier**: the last-completing GEMM CTA runs `cu_all_to_all_barrier`
//!   and bumps `epoch`, guaranteeing every rank finished reading `recv` before epoch `e + 1` pushes.
//! - Supports `64x128` (small-M SP specialist), `128x256`, and `256x256` tiles.

use amdgpu_dsl::{
    AtomicOp, BinOp, CmpPred, CmpTy, CompileProfile, DType, Ext, FnBuilder, Function, I32, Op,
    Opnd, ValueId, VarId,
};
use amdgpu_isa::{MmaAtom, DS_READ_B128X2};
use amdgpu_layout::{make_layout, tup, ComposedLayout, Swizzle};
use amdgpu_stage::gemm::body::{Body, BodyParams};
use amdgpu_stage::gemm::{Elem, Scales};
use amdgpu_stage::mori_cco::{
    call_epoch, cu_acquire_signal_u32, cu_all_to_all_barrier, cu_copy_b128, cu_release_signal_u32,
    local_store_u32, with_lane0, MoriCcoAbi, Window,
};
use amdgpu_stage::{Cadence, PipeBody, Pipeline};
use amdgpu_tile::dma_plan::{dma_plan, dma_plan_rows_pad, smem_block};
use amdgpu_tile::{
    ev, make_tiled_copy_a, make_tiled_copy_b, make_tiled_mma, Ctx, Lane, LdsPlan, Role, SlotIdx,
    TileIt,
};

const EPI_PITCH: i64 = 272;

#[derive(Clone, Copy, Debug)]
pub struct A2aGemmCuCfg {
    pub cta_m: i64,
    pub cta_n: i64,
    pub acc_agpr: usize,
    pub pre_sync_mmas: usize,
    pub mid_sync_mmas: usize,
    pub acquire_inv: bool,
}

impl A2aGemmCuCfg {
    pub fn c64x128(acquire_inv: bool) -> Self {
        Self { cta_m: 64, cta_n: 128, acc_agpr: 8, pre_sync_mmas: 2, mid_sync_mmas: 1, acquire_inv }
    }
    pub fn c128x256(acquire_inv: bool) -> Self {
        Self { cta_m: 128, cta_n: 256, acc_agpr: 24, pre_sync_mmas: 4, mid_sync_mmas: 2, acquire_inv }
    }
    pub fn c256x256(acquire_inv: bool) -> Self {
        Self { cta_m: 256, cta_n: 256, acc_agpr: 24, pre_sync_mmas: 5, mid_sync_mmas: 3, acquire_inv }
    }
}

pub fn by_name(name: &str) -> Option<Function> {
    match name {
        "a2a_gemm_fp8_64x128_cu_1k" => Some(build(name, A2aGemmCuCfg::c64x128(true))),
        "a2a_gemm_fp8_64x128_cu_1k_an" => Some(build(name, A2aGemmCuCfg::c64x128(false))),
        "a2a_gemm_fp8_128x256_cu_1k" => Some(build(name, A2aGemmCuCfg::c128x256(true))),
        "a2a_gemm_fp8_128x256_cu_1k_an" => Some(build(name, A2aGemmCuCfg::c128x256(false))),
        "a2a_gemm_fp8_256x256_cu_1k" => Some(build(name, A2aGemmCuCfg::c256x256(true))),
        "a2a_gemm_fp8_256x256_cu_1k_an" => Some(build(name, A2aGemmCuCfg::c256x256(false))),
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

fn declare_abi_and_contract(b: &mut FnBuilder, cfg: A2aGemmCuCfg) {
    // Exact 128-byte ABI of `a2a_gemm.rs` (drop-in compatible!)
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

    let (mt, nt, kt, npush) = (Ext::sym("MT"), Ext::sym("NT"), Ext::sym("KT"), Ext::sym("NPUSH"));
    b.sym_range("MT", 1, 16384 / cfg.cta_m);
    b.sym_range("NT", 1, 24576 / cfg.cta_n);
    b.sym_range("KT", 2, 256);
    b.sym_range("NPUSH", 1, 128);
    let m = mt.clone() * Ext::c(cfg.cta_m);
    let n = nt.clone() * Ext::c(cfg.cta_n);
    let k = kt.clone() * Ext::c(128);
    b.ka_is(24, m.clone());
    b.ka_is(28, n.clone());
    b.ka_is(32, k.clone());
    b.ka_is(36, kt);
    b.ka_range(76, 2, 8);
    b.grid_is(0, mt.clone() * nt.clone() + npush);
    b.arg_tensor("ptr_a", Ext::c(2) * m.clone() * k.clone());
    b.arg_tensor("ptr_b", n.clone() * k);
    b.arg_tensor("ptr_c", Ext::c(2) * m.clone() * n.clone());
    b.arg_tensor("ptr_sfa", Ext::c(4) * m);
    b.arg_tensor("ptr_sfb", Ext::c(4) * n);
}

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

/// Single unbroken RegStaged PipeBody with per-segment CU arrival spin (`cu_acquire_signal_u32` at `in_seg_t == 0 && seg != 0`).
struct CuSegBody {
    inner: Body,
    rank: ValueId,
    ws: ValueId,
    ks_tiles: ValueId,
    ks_magic: ValueId,
    k_shard: ValueId,
    slab_bytes: ValueId,
    recv_rel_off: ValueId,
    a_row_org: ValueId,
    b_org: ValueId,
    ch_sig_ptr: ValueId,
    epoch: ValueId,
    acquire_inv: bool,
}

impl PipeBody for CuSegBody {
    fn stage(&mut self, b: &mut FnBuilder, _role: Role, key0: &I32, slot: &SlotIdx) {
        let t = b.bind_i32(key0.clone().lshr(7));
        let seg = b.bind_i32((ev(t) * ev(self.ks_magic)).lshr(16));
        let in_seg_t = b.bind_i32(ev(t) - ev(seg) * ev(self.ks_tiles));
        let in_seg = b.bind_i32(ev(in_seg_t) << 7);
        let src_sum = b.bind_i32(ev(self.rank) + ev(seg));
        let src = b.bind_i32(ev(src_sum) - ev(src_sum).ge(ev(self.ws)).select_i32(ev(self.ws), 0));

        // Wait for remote peer `src`'s CU push CTA once at the start of segment `seg > 0` (`in_seg_t == 0`)!
        let is_start = b.cmp(CmpPred::Eq, CmpTy::I32, in_seg_t, 0i32);
        let is_remote = b.cmp(CmpPred::Ne, CmpTy::I32, seg, 0i32);
        let m0 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(is_start), a: Opnd::I32(1), b: Opnd::I32(0) });
        let m1 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(is_remote), a: Opnd::I32(1), b: Opnd::I32(0) });
        let m = b.let_(Op::AndI32(Opnd::Val(m0), Opnd::Val(m1)));
        let m = b.read_first_lane(m);
        let do_wait = b.cmp(CmpPred::Ne, CmpTy::I32, m, 0i32);
        b.begin_if(do_wait);
        {
            let src_u = { let u = b.read_first_lane(src); b.bitcast_i32(u) };
            let seg_u = { let u = b.read_first_lane(seg); b.bitcast_i32(u) };
            let ch_sig_ptr = self.ch_sig_ptr;
            let ep = self.epoch;
            let acq_inv = self.acquire_inv;
            with_lane0(b, |b| {
                let s4 = b.shl_i32(src_u, 2);
                let sp = b.ptr_add(ch_sig_ptr, s4);
                let sp = b.remote_ptr(sp, "mori cu a2a_gemm wait peer sig");
                cu_acquire_signal_u32(b, sp, ep, false);
                // Invalidate L1+L2 ONCE on the first remote segment (`seg == 1`):
                // `seg == 0` reads only local `send`, so a single `buffer_inv sc0 sc1` here
                // evicts every stale epoch `e - 1` line of `recv[0..P-1]` without thrashing the
                // shared B-matrix out of L2 on every subsequent remote segment (`seg = 2..P-1`).
                if acq_inv {
                    let is_seg1 = b.cmp(CmpPred::Eq, CmpTy::I32, seg_u, 1i32);
                    b.begin_if(is_seg1);
                    b.fence_system_acquire();
                    b.end_if();
                }
            });
        }
        b.end_if();

        let send_p = b.bind_i32(ev(self.rank) * ev(self.slab_bytes));
        let recv_p = b.bind_i32(ev(self.recv_rel_off) + ev(src) * ev(self.slab_bytes));
        let a_seg_base = b.bind_i32(ev(seg).eq(0).select_i32(ev(send_p), ev(recv_p)));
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

pub fn build(name: &str, cfg: A2aGemmCuCfg) -> Function {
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
    let ptr_c = b.let_(Op::KernargPtr { offset: 16 });
    let m_v = b.let_(Op::KernargI32 { offset: 24 });
    let n_v = b.let_(Op::KernargI32 { offset: 28 });
    let k_v = b.let_(Op::KernargI32 { offset: 32 });
    let kb_v = b.let_(Op::KernargI32 { offset: 36 });
    let ptr_sfa = b.let_(Op::KernargPtr { offset: 40 });
    let ptr_sfb = b.let_(Op::KernargPtr { offset: 48 });
    let win_ptr = b.let_(Op::KernargPtr { offset: 64 });
    let rank = b.let_(Op::KernargI32 { offset: 72 });
    let ws = b.let_(Op::KernargI32 { offset: 76 });
    let chunks = b.let_(Op::KernargI32 { offset: 84 });
    let mtpc = b.let_(Op::KernargI32 { offset: 88 });
    let k_shard = b.let_(Op::KernargI32 { offset: 92 });
    let slab_bytes = b.let_(Op::KernargI32 { offset: 96 });
    let chunk_bytes = b.let_(Op::KernargI32 { offset: 100 });
    let send_off = b.let_(Op::KernargI32 { offset: 104 });
    let my_recv_slot = b.let_(Op::KernargI32 { offset: 108 });
    let recv_rel_off = b.let_(Op::KernargI32 { offset: 116 });
    let epoch_off = b.let_(Op::KernargI32 { offset: 120 });
    let bar_off = b.let_(Op::KernargI32 { offset: 124 });

    let tid = b.let_(Op::WorkitemId);
    let lane = Lane::from_tid(&mut b, tid);
    let t_lin = b.let_(Op::WorkgroupIdX);

    // Dedicated CU Push CTAs: `num_push = (P - 1) * chunks` (1 CTA per (remote_peer, chunk), round-robin across peers/XCDs!)
    let pm1 = b.bin(BinOp::SubU32, ws, 1i32);
    let num_push = b.mul_i32(pm1, chunks);
    let is_push_cta = b.cmp(CmpPred::Lt, CmpTy::U32, t_lin, num_push);
    // CU arrival signals inside the 4 KiB zeroed control header at `bar_off + 256` (= 512): `[chunks][world_size]` u32.
    let cu_sig_off = b.add_i32(bar_off, 256i32);

    // Commit LDS layout before branch
    let mut lds = LdsPlan::new();
    let a_bytes = cta_m / 8 * 1056;
    let a_s = lds.ring("A", a_bytes, 2, amdgpu_tile::Layout::Linear);
    let b_s = lds.ring("B", cta_n * 128, 2, amdgpu_tile::Layout::Linear);
    let sc_s = lds.ring("SC", 4 * 512, 2, amdgpu_tile::Layout::Linear);
    let epi = lds.private("EPI", wave_m * EPI_PITCH, 4, &[&a_s, &b_s, &sc_s]);
    lds.commit(&mut b);

    b.begin_if(is_push_cta);
    {
        // ---- Dedicated CU Push CTA: 16B NT load -> 16B SYSTEM (sc0 sc1) push16 -> W4-C1 release signal! ----
        let w = Window::load(&mut b, win_ptr, &abi);
        let (ep, _) = call_epoch(&mut b, &w, rank, epoch_off);
        let ch = udiv_small(&mut b, t_lin, pm1);
        let p_idx = b.bind_i32(ev(t_lin) - ev(ch) * ev(pm1));
        let d_raw = b.bind_i32(ev(rank) + 1 + ev(p_idx));
        let dest = {
            let v = b.bind_i32(ev(d_raw).ge(ev(ws)).select_i32(ev(d_raw) - ev(ws), ev(d_raw)));
            let u = b.read_first_lane(v);
            b.bitcast_i32(u)
        };
        let c_off = b.mul_i32(ch, chunk_bytes);
        let src_slab = w.lsa_ptr_indexed(&mut b, rank, send_off, dest, slab_bytes);
        let src_ptr = b.ptr_add(src_slab, c_off);
        let src_ptr = b.remote_ptr(src_ptr, "mori cu a2a_gemm push src");
        let dst_off = b.add_i32(my_recv_slot, c_off);
        let dst_ptr = w.lsa_ptr(&mut b, dest, dst_off);

        cu_copy_b128(&mut b, src_ptr, dst_ptr, chunk_bytes, tid, 256, true);
        b.wait_vm(0);
        b.barrier();

        let is_w0 = b.bind_cond(lane.wave().eq(0));
        b.begin_if(is_w0);
        with_lane0(&mut b, |b| {
            let idx = b.bind_i32((ev(ch) * ev(ws) + ev(rank)) << 2);
            let sbase = w.lsa_ptr(b, dest, cu_sig_off);
            let sptr = b.ptr_add(sbase, idx);
            let sptr = b.remote_ptr(sptr, "mori cu a2a_gemm peer chunk sig");
            cu_release_signal_u32(b, sptr, ep);
        });
        b.end_if();
    }
    b.else_();
    {
        // ---- GEMM CTA: immediate `seg == 0` local compute, then per-segment CU acquire wait inside unbroken RegStaged! ----
        let nt_v = b.bind_i32(ev(n_v).lshr(lg_n));
        let mt_v = b.bind_i32(ev(m_v).lshr(lg_m));
        let tiles = b.bind_i32(ev(mt_v) * ev(nt_v));
        let g_idx = b.bin(BinOp::SubU32, t_lin, num_push);
        let by_r = udiv_small(&mut b, g_idx, nt_v);
        let bx_r = b.bind_i32(ev(g_idx) - ev(by_r) * ev(nt_v));
        let bx = { let v = b.bind_i32(ev(bx_r).max(0).min(ev(nt_v) - 1)); let u = b.read_first_lane(v); b.bitcast_i32(u) };
        let by = { let v = b.bind_i32(ev(by_r).max(0).min(ev(mt_v) - 1)); let u = b.read_first_lane(v); b.bitcast_i32(u) };
        let chunk = { let v = udiv_small(&mut b, by, mtpc); let u = b.read_first_lane(v); b.bitcast_i32(u) };

        let wm = b.bind_i32(lane.wave() & 1);
        let wn = b.bind_i32(lane.wave().lshr(1));
        let mut ctx = Ctx::new();
        let s_lane = ctx.sym("lane", 0, 63, lane.lane());
        let s_tid = ctx.sym("tid", 0, 255, ev(tid));
        let s_ks = ctx.sym("KSH", 128, 1 << 20, ev(k_shard));
        let s_k = ctx.sym("K", 128, 1 << 20, ev(k_v));
        let s_n = ctx.sym("N", 128, 1 << 20, ev(n_v));
        let s_wm = ctx.sym("wm", 0, 1, ev(wm));
        let s_wn = ctx.sym("wn", 0, 1, ev(wn));

        let mma = make_tiled_mma(MmaAtom::mfma_scale_16x16x128_f8(), true);
        let copy_a = make_tiled_copy_a(DS_READ_B128X2, &mma);
        let copy_b = make_tiled_copy_b(DS_READ_B128X2, &mma);

        let view = ComposedLayout::new(Swizzle::none(), smem_block());
        let a_view = ComposedLayout::new(Swizzle::none(), make_layout(tup![tup![8, 2], 128], tup![tup![128, 1056], 1]));
        let a_blk = 2112i64;
        let a_place: Vec<i64> = (0..wave_m / 16).map(|i| a_blk * i).collect();
        let b_place: Vec<i64> = (0..wave_n / 16).map(|j| 2048 * j).collect();
        let a_glob = make_layout(tup![cta_m, 128], tup![s_ks.clone(), 1]);
        let b_glob = make_layout(tup![tup![16, cta_n / 16], tup![16, 8]], tup![tup![16, s_k.mul_c(16)], tup![1, 256]]);
        let a_dma = dma_plan_rows_pad(&mut b, &ctx, &s_tid, cta_m, &a_glob, 1024, 4);
        let b_dma = dma_plan(&mut b, &ctx, &s_tid, cta_n, &b_glob, 8192, 4);
        let a_wave = b.bind_i32(lane.wave() * (a_bytes / 4) as i32);
        let b_wave = b.bind_i32(lane.wave() * (cta_n * 128 / 4) as i32);

        let rsrc_a = { let n = b.bind_i32((ev(m_v) * ev(k_v)) << 1); let n = b.read_first_lane(n); b.buffer_desc_dyn(ptr_a, n) };
        let rsrc_b = { let n = b.bind_i32(ev(n_v) * ev(k_v)); let n = b.read_first_lane(n); b.buffer_desc_dyn(ptr_b, n) };
        let rsrc_sfa = { let n = b.bind_i32(ev(m_v) << 2); let n = b.read_first_lane(n); b.buffer_desc_dyn(ptr_sfa, n) };
        let rsrc_sfb = { let n = b.bind_i32(ev(n_v) << 2); let n = b.read_first_lane(n); b.buffer_desc_dyn(ptr_sfb, n) };
        let a_row_org = { let v = b.bind_i32((ev(by) << lg_m) * ev(k_shard)); b.read_first_lane(v) };
        let b_org = { let v = b.bind_i32((ev(bx) << lg_n) * ev(k_v)); b.read_first_lane(v) };

        let mut a_rd = copy_a.partition_lds(&mut b, &ctx, &s_lane, &a_s, &a_view, &a_place);
        let mut b_rd = copy_b.partition_lds(&mut b, &ctx, &s_lane, &b_s, &view, &b_place);
        let a_wo = ctx.lower(&s_wm.mul_c(wave_m / 16 * a_blk));
        let b_wo = ctx.lower(&s_wn.mul_c(wave_n / 16 * 2048));
        a_rd.bases = a_rd.bases.iter().map(|x| b.let_i32(x + &a_wo)).collect();
        b_rd.bases = b_rd.bases.iter().map(|x| b.let_i32(x + &b_wo)).collect();
        let zero4 = b.frag_zero(DType::Frag4);
        let unit = Some((b.bind_i32(lane.lane().lshr(6) + 0x7F7F_7F7F), b.bind_i32(lane.lane().lshr(6) + 0x7F)));

        // Precompute pure-SALU multiply-shift magic `ceil(65536 / ks_tiles)` so `seg = (t * magic) >> 16`!
        let ks_tiles = { let v = b.bind_i32(ev(k_shard).lshr(7)); let u = b.read_first_lane(v); b.bitcast_i32(u) };
        let ks_magic = {
            let num = b.bind_i32(ev(ks_tiles) + 65535);
            let q = udiv_small(&mut b, num, ks_tiles);
            let u = b.read_first_lane(q);
            b.bitcast_i32(u)
        };

        let w = Window::load(&mut b, win_ptr, &abi);
        let (ep, _) = call_epoch(&mut b, &w, rank, epoch_off);
        let local_cu_sig_base = w.lsa_ptr(&mut b, rank, cu_sig_off);
        let ch_sig_off = b.bind_i32((ev(chunk) * ev(ws)) << 2);
        let ch_sig_ptr = b.ptr_add(local_cu_sig_base, ch_sig_off);
        let ch_sig_ptr = b.remote_ptr(ch_sig_ptr, "mori cu a2a_gemm local chunk sig base");

        let inner = Body {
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
            a_org: a_row_org,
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

        let mut pipe = Pipeline::new(Cadence::RegStaged, kb_v, k_v, 128, Ext::ka(36));
        pipe.late_tile1_vm = (inner.a_dma.issues.len() + inner.b_dma.issues.len()) as u8;
        pipe.scalar_exit = true;
        let mut tbody = CuSegBody {
            inner,
            rank,
            ws,
            ks_tiles,
            ks_magic,
            k_shard,
            slab_bytes,
            recv_rel_off,
            a_row_org,
            b_org,
            ch_sig_ptr,
            epoch: ep,
            acquire_inv: cfg.acquire_inv,
        };
        pipe.run(&mut b, Role::All, &mut tbody);
        for v in tbody.inner.acc.iter().take(cfg.acc_agpr) {
            b.pin_agpr(*v);
        }
        if let Some((bv, av, _, _)) = &tbody.inner.rv {
            for v in bv.iter().chain(av.iter()) {
                b.pin_agpr(*v);
            }
        }
        let acc_vars = tbody.inner.acc;

        // ---- Standard LDS-staged bf16 epilogue into local `C[M, N]` ----
        let epi_phases = if wave_m == 128 { 8 } else if wave_m == 64 { 4 } else { 2 };
        crate::gemm::epilogue::lds_epilogue(
            &mut b,
            &ctx,
            &mma,
            &epi,
            &acc_vars,
            &lane,
            &s_lane,
            &s_n,
            ptr_c,
            m_v,
            n_v,
            bx,
            by,
            wm,
            wn,
            lg_m,
            lg_n,
            wave_m,
            wave_n,
            epi_phases,
            Some((rsrc_sfa, rsrc_sfb)),
            false,
        );

        // ---- Single-kernel WAR-safe last-GEMM-CTA cross-rank barrier + epoch bump ----
        b.wait_vm(0);
        b.barrier();
        let is_w0 = b.bind_cond(lane.wave().eq(0));
        b.begin_if(is_w0);
        with_lane0(&mut b, |b| {
            let done_off = b.add_i32(bar_off, 64i32);
            let done_ptr = w.lsa_ptr(b, rank, done_off);
            let done_old = b.atomic_global(AtomicOp::AddU32, done_ptr, 0, 1i32, true).unwrap();
            let done_old = b.read_first_lane(done_old);
            let done_seq = b.add_i32(done_old, 1i32);
            let all_done = b.cmp(CmpPred::Eq, CmpTy::I32, done_seq, tiles);
            b.begin_if(all_done);
            {
                let neg_t = b.bin(BinOp::SubU32, 0i32, tiles);
                b.atomic_global(AtomicOp::AddU32, done_ptr, 0, neg_t, false);
                b.exec_all();
                let w_b = Window::load(b, win_ptr, &abi);
                let (ep_b, ep_ptr) = call_epoch(b, &w_b, rank, epoch_off);
                cu_all_to_all_barrier(b, &w_b, rank, ws, bar_off, ep_b, tid, false);
                with_lane0(b, |b| {
                    local_store_u32(b, ep_ptr, ep_b);
                });
                b.exec_set(1);
            }
            b.end_if();
        });
        b.end_if();
    }
    b.end_if();
    b.barrier();

    b.finish()
}
