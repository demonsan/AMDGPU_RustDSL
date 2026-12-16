//! `gfx1250` persistent `4,096`-wave (`256` WGs x `512` threads, `<= 256` VGPRs, `cluster = (16, 1, 1)`)
//! Attention Mono stage library (`dsv41_attn_mono_g1250`).
//!
//! Reuse-layer attention stages (tolerance checked against the reference):
//! * `attn_mhc`  : 1-pass `160`-WG (`32`-col block) Delayed-Seam `mHC` (`D = 5120, hc = 4`, `Bf16_16x16x32` hi/lo WMMA, `20`-iter DPP Sinkhorn, `RoundUp` MXFP8)
//! * `wqkv_a`    : `BM >= M` (`1.0x` `NT` weight) `[M, 5120] x [1792, 5120]^T` MXFP8 GEMM (`14` N-owner clusters or `10` K owners for `_bm128_kcluster`) + `DualRMSNormMXFP8` + KV GPT-J RoPE + `SWA` write
//! * `wq_b_rope` : `BM >= M` (`1.0x` `NT` weight) `[M, 1280] x [32768, 1280]^T` MXFP8 GEMM (`256` WGs, `16` waves) + inline GPT-J RoPE (`cols 448..511`)
//! * `mla_h64`   : Sequence-Cluster `bf16` 2-source sparse MLA (`H = 64, D = 512, topk = 512 + SWA = 128 + sink[64]`, shared-seq KV fast path + exact per-row fallback, `s_barrier -3` 4-split combine) + inline Inverse-RoPE + Group-32 MXFP8 quant
//! * `wo_a_quant`: `BM >= M` (`1.0x` `NT` weight) `[8, M, 4096] x [8, 1024, 4096]^T` MXFP8 BMM (`256` WGs, `s_barrier -3` 4-split combine, half-chip local) + inline Group-32 MXFP8 quant
//! * `wo_b_split`: `BM >= M` (`1.0x` `NT` weight) `[M, 8192] x [5120, 8192]^T` MXFP8 GEMM (`2` half-chips x `3` K-splits x `40` N-tiles = `240` WGs)
//! * `ffn_mhc`   : Fused `6`-way `wo_b` K-split sum + 1-pass `160`-WG Delayed-Seam `mHC` (`bf16` `h_out` + `x_ffn` + `gates_out`)

use amdgpu_dsl::{
    CachePolicy, CmpPred, CmpTy, Cond, DType, Dpp, DppAluOp, DppCtrl, Ext, FnBuilder, MemTy, Op, Opnd, UnOp, ValueId,
    TdmCpol, TensorTile, WmmaKind, WmmaScale, I32,
};
use amdgpu_tile::mx::{block32_e8m0, MxDtype, MxRoundMode};
use amdgpu_tile::prims::bf16x8_to_f32;
use amdgpu_tile::shared::{LdsPlan, Shared, SlotIdx};
use amdgpu_tile::tileop::group_allreduce_w;
use amdgpu_tile::{ev, Layout};

use crate::g1250_rows::pack_bf16x8;

mod aid;
use aid::{Weight, ML_PAIR, PAIR_BYTES, Q_PAIR, YS_PAIR, Y_PAIR};
pub use aid::WoaMode;

pub const RW_DEV: CachePolicy = CachePolicy { sc0: false, sc1: true, nt: false };
pub const RW_SE: CachePolicy = CachePolicy { sc0: true, sc1: false, nt: false };
pub const COLD_NT: CachePolicy = CachePolicy::NT;
// Cluster multicast (tensor_load_to_lds with nonzero wg_mask) requires th == 0 and scope == 2.
// Never use TH_LOAD_RT_NT (th == 5) for multicast: it can hang the GPU.
pub(crate) const MONO_TDM_CPOL: TdmCpol = TdmCpol { th: 0, scope: 2, nv: false };
pub const OOB_OFF: i32 = 0x7fff_fff0;
// Beyond every scratch descriptor, with room for a 64 MiB split offset plus the immediate.
const OOB_BASE: i32 = 0x7000_0000;
pub const MONO_SPIN_MAX: i32 = 1_048_576;
pub const MONO_THREADS: u32 = 512;
/// LDS bytes allocated per persistent workgroup.
pub const MONO_LDS_BYTES: i64 = 327_680;
/// Maximum token batch tile supported by `dsv41_attn_mono_g1250_bm*`.
pub const MAX_BM: u32 = 128;
/// Reserved bytes per WG. The active row stride is BM-dependent.
pub const MHC_WG_STRIDE: u32 = MAX_BM * 128 + 256;
/// Persistent RW `scratch` workspace (`90 MiB`, allocated once per stream, disjoint live intervals for `BM <= 128`).
pub const MONO_SCRATCH_BYTES: u32 = 90 * 1024 * 1024;

// ---- Static 256-byte-aligned `scratch` offsets (`BM <= 128`, disjoint live intervals) ----
pub const SCR_H_MID: u32 = 0; // [128, 4, 5120] bf16 = 5,242,880 B (Stage 0 -> 6)
pub const SCR_GATES_MID: u32 = 5_242_880; // [128, 24] f32 = 12,288 B (Stage 0/1 -> 6)
pub const SCR_ROPE: u32 = 5_255_168; // [128, 8, 8] bf16 = 16,384 B (Stage 1 -> 2, 3)
pub const SCR_MHC_PART: u32 = 5_271_552; // [160, MHC_WG_STRIDE] = 2,662,400 B (Stage 0 & 6)
const MHC_CLUSTERS: i32 = 16;
const MHC_CLUS_BYTES: u32 = MHC_CLUSTERS as u32 * MHC_WG_STRIDE;
pub const SCR_MHC_CLUS: u32 = SCR_MHC_PART + 160 * MHC_WG_STRIDE; // Stage 0 -> 1 Sinkhorn & Stage 6
pub const SCR_X_FP8: u32 = SCR_MHC_CLUS + MHC_CLUS_BYTES; // [128, 5120] fp8 (Stage 0 -> 1)
pub const SCR_X_SCALE: u32 = SCR_X_FP8 + MAX_BM * 5120; // [128, 160] u8 (Stage 0 -> 1)
pub const SCR_QKV_PART: u32 = SCR_X_SCALE + MAX_BM * 160; // [10, 128, 1792] f32 (Stage 1)

// Reuse SCR_MHC_PART for Y and QR. Stage 3 -> 4 sync is half-local, so Y must
// not overwrite the other half's Q, even for W8's token-major layout.
pub const SCR_Y_WOA_FP8: u32 = SCR_MHC_PART; // [6 slabs, 128, 1536] fp8 (Stage 4 -> 5 Quad Multicast)
pub const SCR_Y_WOA_SCALE: u32 = SCR_Y_WOA_FP8 + 6 * MAX_BM * 1536; // [6 slabs, 128, 48] u8 (Stage 4 -> 5 Quad Multicast)
pub const SCR_QR_FP8: u32 = SCR_Y_WOA_SCALE + 6 * MAX_BM * 48; // [128, 1280] fp8 (Stage 1 -> 2)
pub const SCR_QR_SCALE: u32 = SCR_QR_FP8 + MAX_BM * 1280; // [128, 40] u8 (Stage 1 -> 2)
pub const SCR_Q_ROPED: u32 = (SCR_QR_SCALE + MAX_BM * 40).next_multiple_of(256); // Stage 2 -> 3: W8 token-major, W16 head-group-major
pub(crate) const WOA_BYTES: u32 = 4 * MAX_BM * 4096 * 4;
pub(crate) const WOB_BYTES: u32 = 3 * MAX_BM * 5120 * 4;
const _: () = assert!(SCR_Q_ROPED <= SCR_MHC_CLUS);

/// Split results stay in two disjoint half-chip partitions up to the WO_B handoff.
/// The small family retains its original 68 MiB allocation; only BM128 needs more.
#[derive(Clone, Copy)]
pub(crate) struct Workspace {
    pub(crate) bytes: u32,
    pub(crate) rows: u32,
    pub(crate) ml: u32,
    pub(crate) partial: u32,
    pub(crate) half_bytes: u32,
    pub(crate) grouped: u32,
    pub(crate) scales: u32,
    pub(crate) stamps: u32,
}

impl Workspace {
    const fn new(cfg: MonoCfg) -> Self {
        let (rows, bytes) = if cfg.bm <= 96 { (96, 68 * 1024 * 1024) } else { (128, MONO_SCRATCH_BYTES) };
        let ml = SCR_Q_ROPED + rows * 64 * 512 * 2;
        let ml_end = (ml + 4 * rows * 64 * 8).next_multiple_of(1024 * 1024);
        // Const-compatible max: preserve the grouped-output ABI when Q moves earlier.
        let partial_floor = (if rows <= 96 { 14 } else { 16 }) * 1024 * 1024;
        let partial = if ml_end > partial_floor { ml_end } else { partial_floor };
        let half_bytes = 4 * rows * 32 * 512 * 4;
        let grouped = partial + 2 * half_bytes;
        let scales = grouped + 8 * MAX_BM * 4096;
        let stamps = bytes - 1024 * 1024;
        assert!(WOA_BYTES + WOB_BYTES <= half_bytes);
        assert!(scales + 8 * MAX_BM * 128 <= stamps);
        Self { bytes, rows, ml, partial, half_bytes, grouped, scales, stamps }
    }
}

// g1250_fam_attn_mono.py reads grouped outputs at these fixed byte offsets.
const _: () = assert!(Workspace::new(MonoCfg::new(96)).grouped == 62 * 1024 * 1024);
const _: () = assert!(Workspace::new(MonoCfg::new(128)).grouped == 80 * 1024 * 1024);

// ---- Kernarg ABI byte offsets (`284` payload bytes, padded to `288`; optional control in the last word) ----
pub const KA_H_IN: u32 = 0;
pub const KA_SUB_PREV: u32 = 8;
pub const KA_PRE_MIX: u32 = 16;
pub const KA_POST_MIX: u32 = 24;
pub const KA_COMB_MIX: u32 = 32;
pub const KA_HC_ATTN_FN: u32 = 40;
pub const KA_HC_ATTN_SB: u32 = 48;
pub const KA_ATTN_NORM_W: u32 = 56;
pub const KA_WQKV_A_W: u32 = 64;
pub const KA_WQKV_A_S: u32 = 72;
pub const KA_QK_NORM_W: u32 = 80;
pub const KA_WQ_B_W: u32 = 88;
pub const KA_WQ_B_S: u32 = 96;
pub const KA_COS_SIN: u32 = 104;
pub const KA_POSITIONS: u32 = 112;
pub const KA_KV_POOL: u32 = 120;
pub const KA_KV_IDX_P: u32 = 128;
pub const KA_WIN_KV: u32 = 136;
pub const KA_KV_IDX_W: u32 = 144;
pub const KA_SWA_SLOTS: u32 = 152;
pub const KA_ATTN_SINK: u32 = 160;
pub const KA_WO_A_W: u32 = 168;
pub const KA_WO_A_S: u32 = 176;
pub const KA_WO_B_W: u32 = 184;
pub const KA_WO_B_S: u32 = 192;
pub const KA_HC_FFN_FN: u32 = 200;
pub const KA_HC_FFN_SB: u32 = 208;
pub const KA_FFN_NORM_W: u32 = 216;
pub const KA_H_OUT: u32 = 224;
pub const KA_X_FFN: u32 = 232;
pub const KA_GATES_OUT: u32 = 240;
pub const KA_SCRATCH: u32 = 248;
pub const KA_SYNC_CTR: u32 = 256;
pub const KA_M_ROWS: u32 = 264;
pub const KA_KV_ROWS: u32 = 268;
pub const KA_WIN_ROWS: u32 = 272;
pub const KA_MAX_POS: u32 = 276;
pub const KA_SM_SCALE: u32 = 280;

#[derive(Clone, Copy, Debug)]
pub struct MonoCfg {
    pub bm: u32,
    pub w_depth: u32,
    pub inst_prefetch: bool,
    pub stamps: bool,
    /// `true`: `256`-thread (`8` waves/WG = `2` waves/SIMD) `512`-VGPR (`s_set_vgpr_msb`) pipeline.
    pub w8: bool,
}

impl MonoCfg {
    pub const fn new(bm: u32) -> Self {
        assert!(bm >= 16 && bm <= MAX_BM && bm % 16 == 0);
        Self { bm, w_depth: 2, inst_prefetch: true, stamps: false, w8: false }
    }
    pub const fn new_w8(bm: u32) -> Self {
        assert!(bm >= 16 && bm <= MAX_BM && bm % 16 == 0);
        Self { bm, w_depth: 4, inst_prefetch: true, stamps: false, w8: true }
    }
    pub const fn m_tiles(&self) -> u32 {
        self.bm / 16
    }
}

pub struct MonoCtx {
    pub cfg: MonoCfg,
    /// BM128 W16 only: match S0 column ownership to S1's unicast K splits.
    pub kcluster: bool,
    pub(crate) workspace: Workspace,
    raw_ids: Option<[ValueId; 4]>,
    hw_rotation: Option<ValueId>,
    prelude_mode: WoaMode,
    // S2 through S6, including after restoration of the raw workgroup IDs.
    joint_slot_off: Option<ValueId>,
    pv_hi: bool,
    woa_phases: Option<ValueId>,
    weight_only: Option<Weight>,
    woa_policy: CachePolicy,
    balance_s5: bool,
    pub wg: ValueId,
    pub tid: ValueId,
    pub wave: ValueId,
    pub lane: ValueId,
    pub lane_m: ValueId,
    pub lane_g: ValueId,
    pub cluster_id: ValueId,
    pub wg_in_cluster: ValueId,
    pub half_id: ValueId,
    pub wg_in_half: ValueId,
    pub m_rows: ValueId,
    pub kv_rows: ValueId,
    pub win_rows: ValueId,
    pub max_pos: ValueId,
    pub sm_scale: ValueId,
    pub p_scratch: ValueId,
    pub r_sync: ValueId,
    pub lds: Shared,
    pub mla_q: Shared,
    pub mla_kv: Shared,
    pub mla_meta: Shared,
    pub mla_exchange: Shared,
    pub mla_p: Shared,
    pub gemm_a: Shared,
    pub lds_gen: i32,
    pub gemm_a_gen: i32,
    pub sync_step: u32,
}

impl MonoCtx {
    pub fn next_slot(&mut self) -> SlotIdx {
        let g = self.lds_gen;
        self.lds_gen += 1;
        SlotIdx::new(0, g)
    }

    pub fn next_gemm_a(&mut self) -> SlotIdx {
        let g = self.gemm_a_gen;
        self.gemm_a_gen += 1;
        SlotIdx::new(0, g)
    }

    pub fn scratch_desc(&self, b: &mut FnBuilder, off: u32, bytes: u32) -> ValueId {
        assert!(off + bytes <= self.workspace.bytes, "scratch overflow: {off} + {bytes} > {}", self.workspace.bytes);
        let p = if off == 0 {
            self.p_scratch
        } else {
            b.ptr_add(self.p_scratch, Opnd::I32(off as i32))
        };
        b.buffer_desc(p, bytes)
    }
}

#[inline]
pub(crate) fn sel_i32(b: &mut FnBuilder, cond: ValueId, a: impl Into<Opnd>, c: impl Into<Opnd>) -> ValueId {
    b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(cond), a: a.into(), b: c.into() })
}

#[inline]
pub(crate) fn sel_f32(b: &mut FnBuilder, cond: ValueId, a: impl Into<Opnd>, c: impl Into<Opnd>) -> ValueId {
    b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(cond), a: a.into(), b: c.into() })
}

#[inline]
pub(crate) fn f32_lane(b: &mut FnBuilder, frag: ValueId, idx: u8) -> ValueId {
    let w = b.frag_slice(Opnd::Val(frag), idx, 1);
    b.bitcast_f32(w)
}

#[inline]
pub(crate) fn cond_and(b: &mut FnBuilder, a: ValueId, c: ValueId) -> ValueId {
    let ci = sel_i32(b, c, 1i32, 0i32);
    let ai = sel_i32(b, a, ci, 0i32);
    b.cmp(CmpPred::Eq, CmpTy::I32, ai, 1i32)
}

#[inline]
pub(crate) fn cond_or(b: &mut FnBuilder, a: ValueId, c: ValueId) -> ValueId {
    let ci = sel_i32(b, c, 1i32, 0i32);
    let ai = sel_i32(b, a, 1i32, ci);
    b.cmp(CmpPred::Eq, CmpTy::I32, ai, 1i32)
}

#[inline]
fn bf16x4_to_f32(b: &mut FnBuilder, f2: ValueId) -> [ValueId; 4] {
    let w0 = b.frag_slice(Opnd::Val(f2), 0, 1);
    let w1 = b.frag_slice(Opnd::Val(f2), 1, 1);
    let lo0_i = b.bind_i32(ev(w0) << 16);
    let hi0_i = b.bind_i32(ev(w0) & -65536i32);
    let lo1_i = b.bind_i32(ev(w1) << 16);
    let hi1_i = b.bind_i32(ev(w1) & -65536i32);
    [b.bitcast_f32(lo0_i), b.bitcast_f32(hi0_i), b.bitcast_f32(lo1_i), b.bitcast_f32(hi1_i)]
}

#[inline]
fn bf16_pair_to_f32(b: &mut FnBuilder, pk: ValueId) -> (ValueId, ValueId) {
    let lo_i = b.bind_i32(ev(pk) << 16);
    let hi_i = b.bind_i32(ev(pk) & -65536i32);
    (b.bitcast_f32(lo_i), b.bitcast_f32(hi_i))
}

#[inline]
pub(crate) fn frag4_f32(b: &mut FnBuilder, v0: ValueId, v1: ValueId, v2: ValueId, v3: ValueId) -> ValueId {
    let i0 = b.bitcast_i32(v0);
    let i1 = b.bitcast_i32(v1);
    let i2 = b.bitcast_i32(v2);
    let i3 = b.bitcast_i32(v3);
    b.frag4(i0, i1, i2, i3)
}

#[inline]
pub(crate) fn lds_addr_off(b: &mut FnBuilder, base: ValueId, byte_off: i32) -> ValueId {
    if byte_off == 0 { base } else { b.add_i32(Opnd::Val(base), Opnd::I32(byte_off)) }
}

#[inline]
pub(crate) fn load_lds_b128_off(b: &mut FnBuilder, base: ValueId, byte_off: i32) -> ValueId {
    let addr = lds_addr_off(b, base, byte_off);
    b.load_lds_b128(addr)
}

#[inline]
fn store_lds_b32_off(b: &mut FnBuilder, base: ValueId, byte_off: i32, val: ValueId) {
    let addr = lds_addr_off(b, base, byte_off);
    b.store_lds_b32(addr, val);
}

#[inline]
fn store_lds_b128_off(b: &mut FnBuilder, base: ValueId, byte_off: i32, val: ValueId) {
    let addr = lds_addr_off(b, base, byte_off);
    b.store_lds_b128(addr, val);
}

#[inline]
pub(crate) fn scr_load_c(b: &mut FnBuilder, rsrc: ValueId, voff: Option<Opnd>, imm: u32, ty: MemTy) -> ValueId {
    scr_load_scoped(b, rsrc, voff, 0, imm, ty, RW_DEV)
}

#[inline]
fn scr_load_se(b: &mut FnBuilder, rsrc: ValueId, voff: Option<Opnd>, imm: u32, ty: MemTy) -> ValueId {
    scr_load_scoped(b, rsrc, voff, 0, imm, ty, RW_SE)
}

#[inline]
fn scr_load_soff(b: &mut FnBuilder, rsrc: ValueId, voff: ValueId, soff_bytes: i32, imm: u32, ty: MemTy) -> ValueId {
    scr_load_scoped(b, rsrc, Some(voff.into()), soff_bytes, imm, ty, RW_DEV)
}

#[inline]
fn scr_load_soff_se(b: &mut FnBuilder, rsrc: ValueId, voff: ValueId, soff_bytes: i32, imm: u32, ty: MemTy) -> ValueId {
    scr_load_scoped(b, rsrc, Some(voff.into()), soff_bytes, imm, ty, RW_SE)
}

// Share one masked vector address across a reduction; only the scalar split offset changes.
#[inline]
fn scr_load_scoped(
    b: &mut FnBuilder, rsrc: ValueId, voff: Option<Opnd>, soff_bytes: i32, imm: u32, ty: MemTy, policy: CachePolicy,
) -> ValueId {
    let soff = if soff_bytes == 0 {
        Opnd::I32(0)
    } else {
        debug_assert!((1..=64 * 1024 * 1024).contains(&soff_bytes));
        let ttmp = b.let_(Op::ReadTtmp { idx: 9 });
        let z_u = b.let_(Op::AndI32(Opnd::Val(ttmp), Opnd::I32(0)));
        Opnd::Val(b.let_(Op::AddI32(Opnd::Val(z_u), Opnd::I32(soff_bytes))))
    };
    b.buf_consume("scratch", 0);
    let v = b.buffer_load_c(rsrc, voff, soff, imm, ty, policy);
    b.tile_end();
    v
}

#[inline]
pub(crate) fn scr_store_c(b: &mut FnBuilder, rsrc: ValueId, voff: Option<Opnd>, imm: u32, val: ValueId, ty: MemTy) {
    b.buf_produce("scratch", 0);
    b.buffer_store_c(rsrc, voff, 0i32, imm, val, ty, false, RW_DEV);
    b.tile_end();
}

#[inline]
fn scr_store_se(b: &mut FnBuilder, rsrc: ValueId, voff: Option<Opnd>, imm: u32, val: ValueId, ty: MemTy) {
    b.buf_produce("scratch", 0);
    b.buffer_store_c(rsrc, voff, 0i32, imm, val, ty, false, RW_SE);
    b.tile_end();
}

#[inline]
pub(crate) fn win_store_c(b: &mut FnBuilder, rsrc: ValueId, voff: Option<Opnd>, imm: u32, val: ValueId, ty: MemTy) {
    b.buf_produce("win_kv", 0);
    b.buffer_store_c(rsrc, voff, 0i32, imm, val, ty, false, RW_DEV);
    b.tile_end();
}

#[inline]
pub(crate) fn desc_rows_dyn(b: &mut FnBuilder, ptr: ValueId, rows: ValueId, row_bytes: i32) -> ValueId {
    let bytes = b.bind_i32(ev(rows) * row_bytes);
    let u = b.read_first_lane(bytes);
    b.buffer_desc_dyn(ptr, u)
}

pub fn emit_prelude(b: &mut FnBuilder, cfg: MonoCfg) -> MonoCtx {
    emit_prelude_for_mode(b, cfg, WoaMode::Baseline)
}

/// Select padded scale extents before declaring the kernel arguments.
pub fn emit_prelude_for_mode(b: &mut FnBuilder, cfg: MonoCfg, mode: WoaMode) -> MonoCtx {
    let weight_only = mode.weight_only();
    let ptrs: [(&str, u32); 33] = [
        ("h_in", KA_H_IN),
        ("sub_prev", KA_SUB_PREV),
        ("pre_mix", KA_PRE_MIX),
        ("post_mix", KA_POST_MIX),
        ("comb_mix", KA_COMB_MIX),
        ("hc_attn_fn", KA_HC_ATTN_FN),
        ("hc_attn_sb", KA_HC_ATTN_SB),
        ("attn_norm_w", KA_ATTN_NORM_W),
        ("wqkv_a_w", KA_WQKV_A_W),
        ("wqkv_a_s", KA_WQKV_A_S),
        ("qk_norm_w", KA_QK_NORM_W),
        ("wq_b_w", KA_WQ_B_W),
        ("wq_b_s", KA_WQ_B_S),
        ("cos_sin", KA_COS_SIN),
        ("positions", KA_POSITIONS),
        ("kv_pool", KA_KV_POOL),
        ("kv_idx_p", KA_KV_IDX_P),
        ("win_kv", KA_WIN_KV),
        ("kv_idx_w", KA_KV_IDX_W),
        ("swa_slots", KA_SWA_SLOTS),
        ("attn_sink", KA_ATTN_SINK),
        ("wo_a_w", KA_WO_A_W),
        ("wo_a_s", KA_WO_A_S),
        ("wo_b_w", KA_WO_B_W),
        ("wo_b_s", KA_WO_B_S),
        ("hc_ffn_fn", KA_HC_FFN_FN),
        ("hc_ffn_sb", KA_HC_FFN_SB),
        ("ffn_norm_w", KA_FFN_NORM_W),
        ("h_out", KA_H_OUT),
        ("x_ffn", KA_X_FFN),
        ("gates_out", KA_GATES_OUT),
        ("scratch", KA_SCRATCH),
        ("sync_ctr", KA_SYNC_CTR),
    ];
    for (name, off) in ptrs {
        b.arg(name, DType::Ptr, off, 8);
    }
    b.arg("m_rows", DType::I32, KA_M_ROWS, 4);
    b.arg("kv_rows", DType::I32, KA_KV_ROWS, 4);
    b.arg("win_rows", DType::I32, KA_WIN_ROWS, 4);
    b.arg("max_pos", DType::I32, KA_MAX_POS, 4);
    b.arg("sm_scale", DType::F32, KA_SM_SCALE, 4);

    b.ka_range(KA_M_ROWS, 1, cfg.bm as i64);
    b.ka_range(KA_KV_ROWS, 1, 1_048_576);
    b.ka_range(KA_WIN_ROWS, 1, 1_048_576);
    b.ka_range(KA_MAX_POS, 1, 1_048_576);
    b.grid_is(0, Ext::c(256));
    b.grid_is(1, Ext::c(1));
    b.grid_is(2, Ext::c(1));

    let m_ext = Ext::ka(KA_M_ROWS);
    b.arg_tensor("h_in", m_ext.clone() * Ext::c(4 * 5120 * 2));
    b.arg_tensor("sub_prev", m_ext.clone() * Ext::c(5120 * 2));
    b.arg_tensor("pre_mix", m_ext.clone() * Ext::c(16));
    b.arg_tensor("post_mix", m_ext.clone() * Ext::c(16));
    b.arg_tensor("comb_mix", m_ext.clone() * Ext::c(64));
    b.arg_tensor("hc_attn_fn", Ext::c(24 * 20480 * 4));
    b.arg_tensor("hc_attn_sb", Ext::c(28 * 4));
    b.arg_tensor("attn_norm_w", Ext::c(5120 * 2));
    b.arg_tensor("wqkv_a_w", Ext::c(1792 * 5120));
    b.arg_tensor("wqkv_a_s", Ext::c(56 * 160));
    b.arg_tensor("qk_norm_w", Ext::c(1792 * 2));
    b.arg_tensor("wq_b_w", Ext::c(32768 * 1280));
    b.arg_tensor("wq_b_s", Ext::c(Weight::Wqb.scale_bytes(mode) as i64));
    b.arg_tensor("cos_sin", Ext::ka(KA_MAX_POS) * Ext::c(128));
    b.arg_tensor("positions", m_ext.clone() * Ext::c(4));
    b.arg_tensor("kv_pool", Ext::ka(KA_KV_ROWS) * Ext::c(1024));
    b.arg_tensor("kv_idx_p", m_ext.clone() * Ext::c(512 * 4));
    b.arg_tensor("win_kv", Ext::ka(KA_WIN_ROWS) * Ext::c(1024));
    b.arg_tensor("kv_idx_w", m_ext.clone() * Ext::c(128 * 4));
    b.arg_tensor("swa_slots", m_ext.clone() * Ext::c(4));
    b.arg_tensor("attn_sink", Ext::c(64 * 4));
    b.arg_tensor("wo_a_w", Ext::c(8 * 1024 * 4096));
    b.arg_tensor("wo_a_s", Ext::c(8 * 32 * 128));
    b.arg_tensor("wo_b_w", Ext::c(5120 * 8192));
    b.arg_tensor("wo_b_s", Ext::c(Weight::Wob.scale_bytes(mode) as i64));
    b.arg_tensor("hc_ffn_fn", Ext::c(24 * 20480 * 4));
    b.arg_tensor("hc_ffn_sb", Ext::c(28 * 4));
    b.arg_tensor("ffn_norm_w", Ext::c(5120 * 2));
    b.arg_tensor("h_out", m_ext.clone() * Ext::c(4 * 5120 * 2));
    b.arg_tensor("x_ffn", m_ext.clone() * Ext::c(5120 * 2));
    b.arg_tensor("gates_out", m_ext * Ext::c(24 * 4));
    let workspace = Workspace::new(cfg);
    b.arg_tensor("scratch", Ext::c(workspace.bytes as i64));
    b.arg_tensor("sync_ctr", Ext::c(64 * 4));

    b.buf_region("scratch", "scratch", Ext::c(0), Ext::c(workspace.bytes as i64));
    b.buf_trust(
        "scratch",
        "all 256 persistent workgroups are co-resident; W16 intra-cluster partials use RW_SE + cluster_barrier within one 16-WG SE cluster; cross-cluster tables use RW_DEV + arrival barriers; fence_release_lite and fence_acquire_lite bracket publication",
    );
    b.buf_region("win_kv", "win_kv", Ext::c(0), Ext::ka(KA_WIN_ROWS) * Ext::c(1024));
    b.buf_trust(
        "win_kv",
        "Stage 1 writes win_kv[swa_slots[m]] with RW_DEV stores and executes two cluster arrival barriers + fences before Stage 3 reads win_kv",
    );

    let rps: i64 = if cfg.bm <= 16 { 1 } else if cfg.bm <= 96 { 6 } else { 8 };
    let mla_q_bytes = (rps * 16 * 1040).max(16 * 1040);
    let mla_meta_bytes = 15 * 640; // eight rows, four pairs, two quads and a full-group union
    let mla_exch_bytes = 2_048;
    let mla_p_bytes = if cfg.w8 || cfg.bm <= 96 { 8 * 10 * 512 } else { (4 * 5 + 12) * 512 }; // w8 512-VGPR holds all 8 tokens directly!
    let mla_kv_bytes = 160 * 1040; // 166,400 B
    let mla_used = mla_meta_bytes + mla_exch_bytes + mla_p_bytes + mla_kv_bytes + if cfg.w8 { 0 } else { mla_q_bytes };
    assert!(mla_used <= MONO_LDS_BYTES);
    let mla_tail_bytes = MONO_LDS_BYTES - mla_used;
    let gemm_a_bytes = (cfg.bm as i64) * (12 * 136 + 48); // up to 215,040 B at BM=128

    let mut lds_plan = LdsPlan::new();
    // Only W8 retires Q into registers before P/KV writes. Metadata and exchange are live during Q staging.
    let standalone_q = (!cfg.w8).then(|| lds_plan.tile("MLA_Q", mla_q_bytes, Layout::Linear));
    let mla_meta = lds_plan.tile("MLA_META", mla_meta_bytes, Layout::Linear);
    let mla_exchange = lds_plan.tile("MLA_EXCHANGE", mla_exch_bytes, Layout::Linear);
    let mla_p = lds_plan.tile("MLA_P", mla_p_bytes, Layout::Linear);
    let mla_kv = lds_plan.tile("MLA_KV", mla_kv_bytes, Layout::Linear);
    let mla_q = standalone_q.unwrap_or_else(|| {
        assert!(mla_q_bytes <= mla_p_bytes + mla_kv_bytes);
        lds_plan.tile_over("MLA_Q", mla_q_bytes, &[&mla_p, &mla_kv])
    });
    let mla_tail = (mla_tail_bytes > 0).then(|| lds_plan.tile("MLA_TAIL", mla_tail_bytes, Layout::Linear));
    let mut overlays = if cfg.w8 {
        vec![&mla_meta, &mla_exchange, &mla_p, &mla_kv, &mla_q]
    } else {
        vec![&mla_q, &mla_meta, &mla_exchange, &mla_p, &mla_kv]
    };
    let gemm_a = lds_plan.tile_over("GEMM_A", gemm_a_bytes, &overlays);
    overlays.push(&gemm_a);
    overlays.extend(mla_tail.iter());
    let lds = lds_plan.ring_over("MONO_LDS", MONO_LDS_BYTES, 1, &overlays);
    lds_plan.commit(b);

    let t6 = b.let_(Op::ReadTtmp { idx: 6 });
    let t9 = b.let_(Op::ReadTtmp { idx: 9 });
    let wg_in_cluster = b.let_(Op::AndI32(Opnd::Val(t6), Opnd::I32(15)));
    let cluster_id = b.let_(Op::AndI32(Opnd::Val(t9), Opnd::I32(15)));
    b.assume_trusted(wg_in_cluster, Ext::c(0), Ext::c(15), "cluster position x < 16 (TTMP6[3:0])");
    b.assume_trusted(cluster_id, Ext::c(0), Ext::c(15), "cluster id x < 16 (TTMP9)");
    let wg = b.bind_i32(ev(cluster_id) * 16 + ev(wg_in_cluster));
    b.assume_trusted(wg, Ext::c(0), Ext::c(255), "flat workgroup index < 256");

    let tid = b.let_(Op::WorkitemId);
    let wave = b.bind_i32(ev(tid).lshr(5));
    let lane = b.bind_i32(ev(tid) & 31);
    let lane_m = b.bind_i32(ev(lane) & 15);
    let lane_g = b.bind_i32(ev(lane).lshr(4));
    let half_id = b.bind_i32(ev(wg).lshr(7));
    let wg_in_half = b.bind_i32(ev(wg) & 127);

    if cfg.inst_prefetch {
        let pc = b.get_pc();
        b.prefetch_inst_len(pc, 0, Opnd::I32(0), 31);
    }
    b.cluster_barrier();

    let m_rows = b.let_(Op::KernargI32 { offset: KA_M_ROWS });
    let kv_rows = b.let_(Op::KernargI32 { offset: KA_KV_ROWS });
    let win_rows = b.let_(Op::KernargI32 { offset: KA_WIN_ROWS });
    let max_pos = b.let_(Op::KernargI32 { offset: KA_MAX_POS });
    let sm_scale = b.let_(Op::KernargF32 { offset: KA_SM_SCALE });
    let p_scratch = b.let_(Op::KernargPtr { offset: KA_SCRATCH });
    let p_sync = b.let_(Op::KernargPtr { offset: KA_SYNC_CTR });
    let r_sync = b.buffer_desc(p_sync, 64 * 4);

    MonoCtx {
        cfg,
        kcluster: false,
        workspace,
        raw_ids: None,
        hw_rotation: None,
        prelude_mode: mode,
        joint_slot_off: None,
        pv_hi: false,
        woa_phases: None,
        weight_only,
        woa_policy: COLD_NT,
        balance_s5: false,
        wg,
        tid,
        wave,
        lane,
        lane_m,
        lane_g,
        cluster_id,
        wg_in_cluster,
        half_id,
        wg_in_half,
        m_rows,
        kv_rows,
        win_rows,
        max_pos,
        sm_scale,
        p_scratch,
        r_sync,
        lds,
        mla_q,
        mla_kv,
        mla_meta,
        mla_exchange,
        mla_p,
        gemm_a,
        lds_gen: 0,
        gemm_a_gen: 0,
        sync_step: 0,
    }
}

pub fn emit_cluster_sync(b: &mut FnBuilder, cx: &mut MonoCtx, half_local: bool) {
    let step = cx.sync_step;
    cx.sync_step += 1;
    assert!(2 * step + 1 < 63, "sync_ctr slot overflow");

    leader_rendezvous(b, cx.r_sync, cx.tid, cx.wave, cx.wg_in_cluster, cx.half_id, step, half_local);
}

/// The preflight uses the production wait, including the sticky error word at index 63.
#[allow(clippy::too_many_arguments)]
pub fn leader_rendezvous(
    b: &mut FnBuilder, r_sync: ValueId, tid: ValueId, wave: ValueId, wic: ValueId,
    half_id: ValueId, step: u32, half_local: bool,
) {
    assert!(step < 31);
    b.fence_release_lite();
    b.barrier();
    b.cluster_barrier();

    let is_c_lead = b.cmp(CmpPred::Eq, CmpTy::I32, wic, 0);
    let is_w0 = b.cmp(CmpPred::Eq, CmpTy::I32, wave, 0);
    let w_lead = cond_and(b, is_c_lead, is_w0);
    let w_any = b.any_lane(w_lead);
    b.begin_if(w_any);
    {
        let is_t0 = b.cmp(CmpPred::Eq, CmpTy::I32, tid, 0);
        let (leaders, base_off) = if half_local {
            let word = b.bind_i32(ev(half_id) + (2 * step as i32));
            (8i32, b.bind_i32(ev(word) << 2))
        } else {
            (16i32, b.c_i32((2 * step as i32) * 4))
        };
        let voff = sel_i32(b, is_t0, base_off, OOB_OFF);
        let one = b.c_i32(1);
        let ticket = b.buffer_atomic_add_ret_dev(r_sync, voff, 0i32, 0, one);
        let ticket = b.read_first_lane(ticket);
        let target = b.bind_i32((ev(ticket) & !(leaders - 1)) + leaders);
        let zero = b.c_i32(0);
        let spins = b.begin_loop(&[(DType::I32, Opnd::Val(zero))])[0];
        {
            let cur = b.buffer_atomic_add_ret_dev(r_sync, voff, 0i32, 0, zero);
            let cur = b.read_first_lane(cur);
            let diff = b.bind_i32(ev(cur) - ev(target));
            let done = b.cmp(CmpPred::Ge, CmpTy::I32, diff, 0);
            b.break_if(done);
            b.sleep(1);
            let n = b.let_(Op::AddI32(Opnd::Var(spins), Opnd::I32(1)));
            let over = b.cmp(CmpPred::Ge, CmpTy::I32, n, MONO_SPIN_MAX);
            b.set_var(spins, n);
            b.break_if(over);
        }
        b.end_loop();
        // Use the actual exit reason, not a fresh poll that can hide a late arrival.
        // No early return: all peers must still reach every cluster barrier.
        let timed_out = b.cmp(CmpPred::Ge, CmpTy::I32, Opnd::Var(spins), MONO_SPIN_MAX);
        let p_cond = cond_and(b, is_t0, timed_out);
        let p_off = sel_i32(b, p_cond, 63 * 4, OOB_OFF);
        b.buffer_atomic_add_ret_dev(r_sync, p_off, 0i32, 0, one);
        b.wait_counter(amdgpu_dsl::WaitCtr::Load, 0);
    }
    b.end_if();

    b.cluster_barrier();
    b.barrier();
    b.fence_acquire_lite();
}

pub fn emit_stamp(b: &mut FnBuilder, cx: &MonoCtx, slot: u32) {
    if !cx.cfg.stamps {
        return;
    }
    assert!(slot < 32);
    // Record per-cluster leader (`wg_in_cluster == 0, tid == 0`) shader cycles across all 16 SE clusters:
    // `cluster_id == 0` stays at byte offset `slot * 4` (`0..128 B`) for backwards compatibility,
    // while `cluster_id = 0..15` spans `16 * 32 * 4 = 2,048 B` to expose critical-path & arrival skew.
    let r_st = cx.scratch_desc(b, cx.workspace.stamps, 2048);
    let cyc = b.shader_cycles();
    let lo = b.let_(Op::PtrLo(Opnd::Val(cyc)));
    let lead = b.cmp(CmpPred::Eq, CmpTy::I32, cx.wg_in_cluster, 0);
    let t0 = b.cmp(CmpPred::Eq, CmpTy::I32, cx.tid, 0);
    let ok = cond_and(b, lead, t0);
    let c_off = b.bind_i32((ev(cx.cluster_id) * 32 + slot as i32) * 4);
    let voff = sel_i32(b, ok, c_off, OOB_OFF);
    scr_store_c(b, r_st, Some(Opnd::Val(voff)), 0, lo, MemTy::B32);
}

fn apply_gptj_rope8_vals(
    b: &mut FnBuilder,
    vals: &[ValueId; 8],
    cv: &[ValueId; 4],
    sv: &[ValueId; 4],
    is_rope: ValueId,
    inverse: bool,
) -> [ValueId; 8] {
    let mut out = [vals[0]; 8];
    for i in 0..4 {
        let (x0, x1) = (vals[2 * i], vals[2 * i + 1]);
        let (c, s) = (cv[i], sv[i]);
        let t1 = b.mul_f32(x0, c);
        let t2 = b.mul_f32(x1, s);
        let t3 = b.mul_f32(x1, c);
        let t4 = b.mul_f32(x0, s);
        let (r0, r1) = if inverse {
            (b.add_f32(t1, t2), b.sub_f32(t3, t4))
        } else {
            (b.sub_f32(t1, t2), b.add_f32(t3, t4))
        };
        out[2 * i] = sel_f32(b, is_rope, r0, x0);
        out[2 * i + 1] = sel_f32(b, is_rope, r1, x1);
    }
    out
}

pub(crate) fn rotate_bf16(b: &mut FnBuilder, values: &[ValueId; 8], phase: ValueId, valid: ValueId, inverse: bool) -> ValueId {
    let cos = b.frag_slice(phase, 0, 2);
    let sin = b.frag_slice(phase, 2, 2);
    let cv = bf16x4_to_f32(b, cos);
    let sv = bf16x4_to_f32(b, sin);
    let pk = pack_bf16x8(b, values);
    let rounded = bf16x8_to_f32(b, pk);
    let rotated = apply_gptj_rope8_vals(b, &rounded, &cv, &sv, valid, inverse);
    pack_bf16x8(b, &rotated)
}

/// Approximate FP32 weights by BF16 high parts and BF16 residuals.
pub(crate) fn decompose_f32x4_hilo(b: &mut FnBuilder, q: ValueId) -> (ValueId, ValueId) {
    let w0 = f32_lane(b, q, 0);
    let w1 = f32_lane(b, q, 1);
    let w2 = f32_lane(b, q, 2);
    let w3 = f32_lane(b, q, 3);
    let hi01 = b.cvt_pk_bf16_f32(w0, w1);
    let hi23 = b.cvt_pk_bf16_f32(w2, w3);
    let (h0, h1) = bf16_pair_to_f32(b, hi01);
    let (h2, h3) = bf16_pair_to_f32(b, hi23);
    let d0 = b.sub_f32(w0, h0);
    let d1 = b.sub_f32(w1, h1);
    let d2 = b.sub_f32(w2, h2);
    let d3 = b.sub_f32(w3, h3);
    let lo01 = b.cvt_pk_bf16_f32(d0, d1);
    let lo23 = b.cvt_pk_bf16_f32(d2, d3);
    (b.frag2(hi01, hi23), b.frag2(lo01, lo23))
}

// ==============================================================================================================================
// Stage 0 & Stage 6: 1-Pass `160`-WG (`32`-Col Block) `Bf16_16x16x32` Hi/Lo WMMA Delayed-Seam `mHC` (`0` Loops, `1.0x` `hc_fn`!)
// ==============================================================================================================================

pub(crate) fn emit_mhc_sinkhorn_wave(
    b: &mut FnBuilder,
    cx: &MonoCtx,
    r_clus: ValueId,
    r_sb: ValueId,
    m_sink: ValueId,
    role_ok: ValueId,
    is_stage0: bool,
) {
    // W8 still publishes ten 16-WG cluster sums.
    emit_mhc_sinkhorn_wave_n(b, cx, r_clus, r_sb, m_sink, role_ok, is_stage0, 10);
}

#[allow(clippy::too_many_arguments)]
fn emit_mhc_sinkhorn_wave_n(
    b: &mut FnBuilder,
    cx: &MonoCtx,
    r_clus: ValueId,
    r_sb: ValueId,
    m_sink: ValueId,
    role_ok: ValueId,
    is_stage0: bool,
    n_clusters: i32,
) {
    let zf = b.c_f32(0.0);
    let ms_lt_m = b.cmp(CmpPred::Lt, CmpTy::I32, m_sink, cx.m_rows);
    let w_gate = cond_and(b, role_ok, ms_lt_m);
    let w_any = b.any_lane(w_gate);
    b.begin_if(w_any);
    {
        let mhc_st = cx.cfg.bm as i32 * 128;
        let sink_base = b.bind_i32(ev(m_sink) * 128 + ev(cx.lane) * 4);
        let base_voff = sel_i32(b, w_gate, sink_base, OOB_BASE);
        let cluster_sums: Vec<_> = (0..n_clusters).map(|c| {
            scr_load_soff(b, r_clus, base_voff, c * mhc_st, 0, MemTy::B32)
        }).collect();
        let lt24 = b.cmp(CmpPred::Lt, CmpTy::I32, cx.lane, 24);
        let boff0 = b.bind_i32(12 + ev(cx.lane) * 4);
        let boff = sel_i32(b, lt24, boff0, OOB_OFF);
        let l16 = b.bind_i32(ev(cx.lane) & 15);
        let abc = b.bind_i32(12 + (ev(l16) + 8) * 4);
        let sc_q = b.buffer_load_c(r_sb, None, 0i32, 0, MemTy::B128, CachePolicy::NONE);
        let bs_w = b.buffer_load_c(r_sb, Some(Opnd::Val(boff)), 0i32, 0, MemTy::B32, CachePolicy::NONE);
        let bc_w = b.buffer_load_c(r_sb, Some(Opnd::Val(abc)), 0i32, 0, MemTy::B32, CachePolicy::NONE);

        let mut s_tot = zf;
        for w in cluster_sums {
            let wf = b.bitcast_f32(w);
            s_tot = b.add_f32(s_tot, wf);
        }
        let sum_i = b.bitcast_i32(s_tot);
        let sh8_u = b.dpp(Dpp::new(DppCtrl::RowShare(8)), sum_i, sum_i);
        let sh8_f = b.bitcast_f32(sh8_u);
        let r2 = swap_lane16_f32(b, cx, sh8_f);

        let rot8_u = b.dpp(Dpp::new(DppCtrl::RowRor(8)), sum_i, sum_i);
        let rot8_f = b.bitcast_f32(rot8_u);
        let sw_rot8 = swap_lane16_f32(b, cx, rot8_f);
        let lt8 = b.cmp(CmpPred::Lt, CmpTy::I32, cx.lane, 8);
        let zc_f = sel_f32(b, lt8, rot8_f, sw_rot8);

        let inv_4d = b.c_f32(1.0 / 20480.0);
        let hc_eps = b.c_f32(1e-6);
        let mean_r2 = b.let_(Op::FmaF32(Opnd::Val(r2), Opnd::Val(inv_4d), Opnd::Val(hc_eps)));
        let inv_r = b.un(UnOp::RsqF32, mean_r2);
        let z_val = b.mul_f32(s_tot, inv_r);

        let sc0 = f32_lane(b, sc_q, 0);
        let sc1 = f32_lane(b, sc_q, 1);
        let sc2 = f32_lane(b, sc_q, 2);
        let bs = b.bitcast_f32(bs_w);

        let is_post = b.cmp(CmpPred::Ge, CmpTy::I32, cx.lane, 4);
        let sc_pp = sel_f32(b, is_post, sc1, sc0);
        let lin_pp = b.let_(Op::FmaF32(Opnd::Val(z_val), Opnd::Val(sc_pp), Opnd::Val(bs)));
        let neg_l2e = b.c_f32(-std::f32::consts::LOG2_E);
        let lin_l2 = b.mul_f32(lin_pp, neg_l2e);
        let ex_pp = b.exp2_f32(lin_l2);
        let one_f = b.c_f32(1.0);
        let den_pp = b.add_f32(one_f, ex_pp);
        let sig = b.rcp_f32(den_pp);
        let c_eps = b.c_f32(1e-6);
        let c_two = b.c_f32(2.0);
        let v_pre = b.add_f32(sig, c_eps);
        let v_post = b.mul_f32(sig, c_two);
        let out_pp = sel_f32(b, is_post, v_post, v_pre);

        let zc = b.mul_f32(zc_f, inv_r);
        let bc_f = b.bitcast_f32(bc_w);
        let mut cm = b.let_(Op::FmaF32(Opnd::Val(zc), Opnd::Val(sc2), Opnd::Val(bc_f)));

        let row_max = {
            let cmi = b.bitcast_i32(cm);
            let d1 = b.dpp(Dpp::new(DppCtrl::QuadPerm([1, 0, 3, 2])), cmi, cmi);
            let q1 = b.bitcast_f32(d1);
            let m1 = b.max_f32(cm, q1);
            let m1i = b.bitcast_i32(m1);
            let d2 = b.dpp(Dpp::new(DppCtrl::QuadPerm([2, 3, 0, 1])), m1i, m1i);
            let q2 = b.bitcast_f32(d2);
            b.max_f32(m1, q2)
        };
        let l2e = b.c_f32(std::f32::consts::LOG2_E);
        let diff_c = b.sub_f32(cm, row_max);
        let diff_l2 = b.mul_f32(diff_c, l2e);
        let ex_c = b.exp2_f32(diff_l2);
        let row_sum0 = group_allreduce_w(b, 32, 4, DppAluOp::AddF32, ex_c);
        let sink_eps = b.c_f32(1e-6);
        let inv_rs0 = b.rcp_f32(row_sum0);
        let cm_div0 = b.mul_f32(ex_c, inv_rs0);
        cm = b.add_f32(cm_div0, sink_eps);

        let col_norm = |b: &mut FnBuilder, v: ValueId| -> ValueId {
            let vi = b.bitcast_i32(v);
            let d4 = b.dpp(Dpp::new(DppCtrl::RowXmask(4)), vi, vi);
            let s4 = b.bitcast_f32(d4);
            let t4 = b.add_f32(v, s4);
            let t4i = b.bitcast_i32(t4);
            let d8 = b.dpp(Dpp::new(DppCtrl::RowXmask(8)), t4i, t4i);
            let s8 = b.bitcast_f32(d8);
            let csum = b.add_f32(t4, s8);
            let cden = b.add_f32(csum, sink_eps);
            let cinv = b.rcp_f32(cden);
            b.mul_f32(v, cinv)
        };
        cm = col_norm(b, cm);
        for _ in 0..19 {
            let rsum = group_allreduce_w(b, 32, 4, DppAluOp::AddF32, cm);
            let rden = b.add_f32(rsum, sink_eps);
            let rinv = b.rcp_f32(rden);
            cm = b.mul_f32(cm, rinv);
            cm = col_norm(b, cm);
        }
        let lt16 = b.cmp(CmpPred::Lt, CmpTy::I32, cx.lane, 16);
        let w_pp = cond_and(b, w_gate, lt8);
        let w_cm = cond_and(b, w_gate, lt16);
        let opp0 = b.bind_i32(ev(m_sink) * 96 + ev(cx.lane) * 4);
        let ocm0 = b.bind_i32(ev(m_sink) * 96 + 32 + ev(cx.lane) * 4);
        let off_pp = sel_i32(b, w_pp, opp0, OOB_OFF);
        let off_cm = sel_i32(b, w_cm, ocm0, OOB_OFF);
        let out_pp_i = b.bitcast_i32(out_pp);
        let cm_i = b.bitcast_i32(cm);
        if is_stage0 {
            let r_go = cx.scratch_desc(b, SCR_GATES_MID, MAX_BM * 24 * 4);
            scr_store_c(b, r_go, Some(Opnd::Val(off_pp)), 0, out_pp_i, MemTy::B32);
            scr_store_c(b, r_go, Some(Opnd::Val(off_cm)), 0, cm_i, MemTy::B32);
        } else {
            let p_go = b.let_(Op::KernargPtr { offset: KA_GATES_OUT });
            let r_go = desc_rows_dyn(b, p_go, cx.m_rows, 24 * 4);
            b.buffer_store_c(r_go, Some(Opnd::Val(off_pp)), 0i32, 0, out_pp_i, MemTy::B32, false, CachePolicy::NONE);
            b.buffer_store_c(r_go, Some(Opnd::Val(off_cm)), 0i32, 0, cm_i, MemTy::B32, false, CachePolicy::NONE);
        }
    }
    b.end_if();
}

// S0 and S1 share one compact split per participating physical cluster. The
// clamp bounds placeholder addresses; only the unclamped predicate grants ownership.
const K_CLUSTERS: i32 = 10;

fn kcluster_split(c: ValueId) -> (Cond, I32) {
    let local = ev(c) & 7;
    (local.lt(5), (ev(c).lshr(3) * 5 + local).min(K_CLUSTERS - 1))
}

fn mhc_tile_index(cluster: ValueId, wic: ValueId, tiles_per_cluster: i32) -> I32 {
    ev(cluster) * tiles_per_cluster + ev(wic)
}

fn kcluster_projection(ks: ValueId, wic: ValueId) -> (Cond, I32, I32) {
    (ev(wic).lt(14), ev(wic).min(13), ev(ks) * 4)
}

fn kcluster_sinkhorn(c: ValueId, wic: ValueId, wave: ValueId) -> (Cond, Cond, I32) {
    let row = ev(wic) * 8 + ev(c).lshr(3) * 4 + ev(wave);
    ((ev(c) & 7).ge(7), ev(wave).lt(4), row)
}

pub fn emit_mhc_delayed_seam(b: &mut FnBuilder, cx: &mut MonoCtx, is_stage0: bool) {
    let p_fn = b.let_(Op::KernargPtr { offset: if is_stage0 { KA_HC_ATTN_FN } else { KA_HC_FFN_FN } });
    let p_sb = b.let_(Op::KernargPtr { offset: if is_stage0 { KA_HC_ATTN_SB } else { KA_HC_FFN_SB } });
    let p_gam = b.let_(Op::KernargPtr { offset: if is_stage0 { KA_ATTN_NORM_W } else { KA_FFN_NORM_W } });
    let r_fn = b.buffer_desc(p_fn, 24 * 20480 * 4);
    let r_sb = b.buffer_desc(p_sb, 27 * 4);
    let r_gam = b.buffer_desc(p_gam, 5120 * 2);
    let r_part = cx.scratch_desc(b, SCR_MHC_PART, 160 * MHC_WG_STRIDE);
    let r_clus = cx.scratch_desc(b, SCR_MHC_CLUS, MHC_CLUS_BYTES);

    let (r_hin, r_sub0, r_wob_k, r_pre, r_post, r_comb, r_gates_mid, r_hout) = if is_stage0 {
        let ph = b.let_(Op::KernargPtr { offset: KA_H_IN });
        let ps = b.let_(Op::KernargPtr { offset: KA_SUB_PREV });
        let ppre = b.let_(Op::KernargPtr { offset: KA_PRE_MIX });
        let ppost = b.let_(Op::KernargPtr { offset: KA_POST_MIX });
        let pcomb = b.let_(Op::KernargPtr { offset: KA_COMB_MIX });
        (
            desc_rows_dyn(b, ph, cx.m_rows, 4 * 5120 * 2),
            Some(desc_rows_dyn(b, ps, cx.m_rows, 5120 * 2)),
            None,
            Some(desc_rows_dyn(b, ppre, cx.m_rows, 16)),
            Some(desc_rows_dyn(b, ppost, cx.m_rows, 16)),
            Some(desc_rows_dyn(b, pcomb, cx.m_rows, 64)),
            None,
            cx.scratch_desc(b, SCR_H_MID, MAX_BM * 4 * 5120 * 2),
        )
    } else {
        let ph_out = b.let_(Op::KernargPtr { offset: KA_H_OUT });
        (
            cx.scratch_desc(b, SCR_H_MID, MAX_BM * 4 * 5120 * 2),
            None,
            Some(cx.wob_desc(b)),
            None,
            None,
            None,
            Some(cx.scratch_desc(b, SCR_GATES_MID, MAX_BM * 24 * 4)),
            desc_rows_dyn(b, ph_out, cx.m_rows, 4 * 5120 * 2),
        )
    };

    let bm = cx.cfg.bm as i32;
    let m_tiles = cx.cfg.m_tiles() as i32;
    let lds_base = cx.lds.base as i32;
    let kcluster = is_stage0 && cx.kcluster;
    let (owns_tile, mhc_cluster, tiles_per_cluster) = if kcluster {
        let (participates, ks) = kcluster_split(cx.cluster_id);
        (b.bind_cond(participates), b.bind_i32(ks), 16)
    } else {
        let owns = b.cmp(CmpPred::Lt, CmpTy::I32, cx.wg_in_cluster, 10);
        (owns, cx.cluster_id, 10)
    };
    let mhc_tile = b.bind_i32(mhc_tile_index(mhc_cluster, cx.wg_in_cluster, tiles_per_cluster));
    let col_base = b.bind_i32(ev(mhc_tile) * 32);

    // `512` threads = `128` rows (`row_m = tid >> 2`) x `4` col-chunks (`c8 = (tid & 3) * 8` = `32` cols)!
    let row_m = b.bind_i32(ev(cx.tid).lshr(2));
    let c8 = b.bind_i32((ev(cx.tid) & 3) * 8);
    let col_e = b.bind_i32(ev(col_base) + ev(c8));
    let in_bm = b.cmp(CmpPred::Lt, CmpTy::I32, row_m, bm);
    let row_valid = b.cmp(CmpPred::Lt, CmpTy::I32, row_m, cx.m_rows);
    let act_row = cond_and(b, owns_tile, row_valid);

    // 1A + 1B) Compute ALL global load offsets in one pure VALU group, then issue ALL VMEM loads back-to-back!
    let p0_fn = b.bind_i32(ev(cx.tid).lshr(5));
    let c4_fn = b.bind_i32((ev(cx.tid) & 31) * 4);
    let j_fn = b.bind_i32(ev(c4_fn).lshr(5));
    let in32_fn = b.bind_i32(ev(c4_fn) & 31);
    let fn_col_abs = b.bind_i32(ev(j_fn) * 5120 + ev(col_base) + ev(in32_fn));
    let fn_o0_raw = b.bind_i32((ev(p0_fn) * 20480 + ev(fn_col_abs)) * 4);
    let fn_o0 = sel_i32(b, owns_tile, fn_o0_raw, OOB_OFF);

    let tid_lt256 = b.cmp(CmpPred::Lt, CmpTy::I32, cx.tid, 256);
    let fn1_ok = cond_and(b, owns_tile, tid_lt256);
    let p1_fn = b.bind_i32(ev(p0_fn) + 16);
    let fn_o1_raw = b.bind_i32((ev(p1_fn) * 20480 + ev(fn_col_abs)) * 4);
    let fn_o1 = sel_i32(b, fn1_ok, fn_o1_raw, OOB_OFF);

    let go_raw = b.bind_i32(ev(col_e) * 2);
    let go = sel_i32(b, owns_tile, go_raw, OOB_OFF);

    let h_row_base = b.bind_i32(ev(row_m) * (4 * 5120 * 2) + ev(col_e) * 2);
    let h_offs: [ValueId; 4] = std::array::from_fn(|h| {
        let ho = b.bind_i32(ev(h_row_base) + (h as i32 * 5120 * 2));
        sel_i32(b, act_row, ho, OOB_OFF)
    });

    let (wq0, wq1, vp, vpo, c0v, c1v, c2v, c3v, gam_pk, h_raw, sub_f) = if is_stage0 {
        let m16 = b.bind_i32(ev(row_m) * 16);
        let m64 = b.bind_i32(ev(row_m) * 64);
        let off16 = sel_i32(b, act_row, m16, OOB_OFF);
        let off64 = sel_i32(b, act_row, m64, OOB_OFF);
        let so_raw = b.bind_i32((ev(row_m) * 5120 + ev(col_e)) * 2);
        let so = sel_i32(b, act_row, so_raw, OOB_OFF);

        let wq0 = b.buffer_load_c(r_fn, Some(Opnd::Val(fn_o0)), 0i32, 0, MemTy::B128, COLD_NT);
        let wq1 = b.buffer_load_c(r_fn, Some(Opnd::Val(fn_o1)), 0i32, 0, MemTy::B128, COLD_NT);
        let vp = b.buffer_load_c(r_pre.unwrap(), Some(Opnd::Val(off16)), 0i32, 0, MemTy::B128, CachePolicy::NONE);
        let vpo = b.buffer_load_c(r_post.unwrap(), Some(Opnd::Val(off16)), 0i32, 0, MemTy::B128, CachePolicy::NONE);
        let c0v = b.buffer_load_c(r_comb.unwrap(), Some(Opnd::Val(off64)), 0i32, 0, MemTy::B128, CachePolicy::NONE);
        let c1v = b.buffer_load_c(r_comb.unwrap(), Some(Opnd::Val(off64)), 0i32, 16, MemTy::B128, CachePolicy::NONE);
        let c2v = b.buffer_load_c(r_comb.unwrap(), Some(Opnd::Val(off64)), 0i32, 32, MemTy::B128, CachePolicy::NONE);
        let c3v = b.buffer_load_c(r_comb.unwrap(), Some(Opnd::Val(off64)), 0i32, 48, MemTy::B128, CachePolicy::NONE);
        let gam_pk = b.buffer_load_c(r_gam, Some(Opnd::Val(go)), 0i32, 0, MemTy::B128, CachePolicy::NONE);
        let h_raw: [ValueId; 4] = std::array::from_fn(|h| {
            b.buffer_load_c(r_hin, Some(Opnd::Val(h_offs[h])), 0i32, 0, MemTy::B128, CachePolicy::NONE)
        });
        let sb = b.buffer_load_c(r_sub0.unwrap(), Some(Opnd::Val(so)), 0i32, 0, MemTy::B128, CachePolicy::NONE);
        (wq0, wq1, vp, vpo, c0v, c1v, c2v, c3v, gam_pk, h_raw, bf16x8_to_f32(b, sb))
    } else {
        let rg = r_gates_mid.unwrap();
        let rw = r_wob_k.unwrap();
        let m96 = b.bind_i32(ev(row_m) * 96);
        let base_g = sel_i32(b, act_row, m96, OOB_OFF);
        let bf = b.bind_i32((ev(row_m) * 5120 + ev(col_e)) * 4);
        // The producer, not this raw S6 workgroup, owns each split. Keep only
        // three unmasked offsets live; the opposite producer flips bit 14.
        let bases = if let Some(phases) = cx.arena_phases(b) {
            [0, 1, 2].map(|ks_sub| {
                let x = b.bind_i32(WOA_BYTES as i32 + ks_sub * bm * 5120 * 4 + ev(bf));
                b.bind_i32(aid::arena_off(I32::c(0), x, phases))
            })
        } else {
            [sel_i32(b, act_row, bf, OOB_BASE); 3]
        };

        let wq0 = b.buffer_load_c(r_fn, Some(Opnd::Val(fn_o0)), 0i32, 0, MemTy::B128, COLD_NT);
        let wq1 = b.buffer_load_c(r_fn, Some(Opnd::Val(fn_o1)), 0i32, 0, MemTy::B128, COLD_NT);
        let vp = scr_load_c(b, rg, Some(Opnd::Val(base_g)), 0, MemTy::B128);
        let vpo = scr_load_c(b, rg, Some(Opnd::Val(base_g)), 16, MemTy::B128);
        let c0v = scr_load_c(b, rg, Some(Opnd::Val(base_g)), 32, MemTy::B128);
        let c1v = scr_load_c(b, rg, Some(Opnd::Val(base_g)), 48, MemTy::B128);
        let c2v = scr_load_c(b, rg, Some(Opnd::Val(base_g)), 64, MemTy::B128);
        let c3v = scr_load_c(b, rg, Some(Opnd::Val(base_g)), 80, MemTy::B128);
        let gam_pk = b.buffer_load_c(r_gam, Some(Opnd::Val(go)), 0i32, 0, MemTy::B128, CachePolicy::NONE);
        let h_raw: [ValueId; 4] = std::array::from_fn(|h| {
            scr_load_c(b, r_hin, Some(Opnd::Val(h_offs[h])), 0, MemTy::B128)
        });
        let wob_parts: [(ValueId, ValueId); 6] = std::array::from_fn(|ks| {
            let base_voff = bases[ks % 3];
            if cx.joint_slot_off.is_some() {
                let off = if ks < 3 { base_voff } else { b.bind_i32(ev(base_voff) ^ 16384) };
                let voff = sel_i32(b, act_row, off, OOB_OFF);
                let p0 = scr_load_c(b, rw, Some(voff.into()), 0, MemTy::B128);
                let p1 = scr_load_c(b, rw, Some(voff.into()), 16, MemTy::B128);
                return (p0, p1);
            }
            let split_off = (ks / 3) as i32 * cx.workspace.half_bytes as i32 + (ks % 3) as i32 * (bm * 5120 * 4);
            let p0 = scr_load_soff(b, rw, base_voff, split_off, 0, MemTy::B128);
            let p1 = scr_load_soff(b, rw, base_voff, split_off, 16, MemTy::B128);
            (p0, p1)
        });
        let mut acc_s: Option<[ValueId; 8]> = None;
        for &(p0, p1) in &wob_parts {
            let pf = [
                f32_lane(b, p0, 0), f32_lane(b, p0, 1), f32_lane(b, p0, 2), f32_lane(b, p0, 3),
                f32_lane(b, p1, 0), f32_lane(b, p1, 1), f32_lane(b, p1, 2), f32_lane(b, p1, 3),
            ];
            acc_s = Some(match acc_s {
                None => pf,
                Some(prev) => std::array::from_fn(|q| b.add_f32(prev[q], pf[q])),
            });
        }
        let pk = pack_bf16x8(b, &acc_s.unwrap());
        (wq0, wq1, vp, vpo, c0v, c1v, c2v, c3v, gam_pk, h_raw, bf16x8_to_f32(b, pk))
    };

    // Unpack & compute stream mix (`r[0..4]`, `x_pk` kept in registers!, `(r2_q, x2_q)` across 4-lane row quad!)
    let (hi0_f2, lo0_f2) = decompose_f32x4_hilo(b, wq0);
    let (hi1_f2, lo1_f2) = decompose_f32x4_hilo(b, wq1);
    let z0 = b.c_i32(0);
    let z_f2 = b.frag2(z0, z0);
    let z_q4 = b.frag4(z0, z0, z0, z0);
    // For `tid >= 256`, `p1_fn = 16 + (tid >> 5)` is `24..31` -> zero-pad rows `24..31` of `W_HI_LDS` & `W_LO_LDS`!
    let hi1_w0 = b.frag_slice(Opnd::Val(hi1_f2), 0, 1);
    let hi1_w1 = b.frag_slice(Opnd::Val(hi1_f2), 1, 1);
    let lo1_w0 = b.frag_slice(Opnd::Val(lo1_f2), 0, 1);
    let lo1_w1 = b.frag_slice(Opnd::Val(lo1_f2), 1, 1);
    let hi1_sel0 = sel_i32(b, tid_lt256, hi1_w0, 0i32);
    let hi1_sel1 = sel_i32(b, tid_lt256, hi1_w1, 0i32);
    let lo1_sel0 = sel_i32(b, tid_lt256, lo1_w0, 0i32);
    let lo1_sel1 = sel_i32(b, tid_lt256, lo1_w1, 0i32);
    let hi1_pad = b.frag2(hi1_sel0, hi1_sel1);
    let lo1_pad = b.frag2(lo1_sel0, lo1_sel1);
    let _ = z_f2;

    let pre4: [ValueId; 4] = std::array::from_fn(|k| f32_lane(b, vp, k as u8));
    let post4: [ValueId; 4] = std::array::from_fn(|k| f32_lane(b, vpo, k as u8));
    let cs_arr = [c0v, c1v, c2v, c3v];
    let comb16: [ValueId; 16] = std::array::from_fn(|k| f32_lane(b, cs_arr[k / 4], (k % 4) as u8));
    let h_streams: [[ValueId; 8]; 4] = std::array::from_fn(|h| bf16x8_to_f32(b, h_raw[h]));

    let zf = b.c_f32(0.0);
    let mut r2_acc = zf;
    let mut x_acc = [zf; 8];
    let mut r_pks = [z_q4; 4];
    let mut hout_stores = Vec::with_capacity(4);

    for j in 0..4usize {
        let mut rj = [zf; 8];
        for q in 0..8usize {
            let mut v = b.mul_f32(sub_f[q], post4[j]);
            for h in 0..4usize {
                v = b.let_(Op::FmaF32(Opnd::Val(h_streams[h][q]), Opnd::Val(comb16[4 * h + j]), Opnd::Val(v)));
            }
            rj[q] = v;
        }
        let r_pk0 = pack_bf16x8(b, &rj);
        // H in/out use the same masked [row, stream, column] offsets.
        hout_stores.push((h_offs[j], r_pk0));
        let rf = bf16x8_to_f32(b, r_pk0);
        for q in 0..8usize {
            r2_acc = b.let_(Op::FmaF32(Opnd::Val(rf[q]), Opnd::Val(rf[q]), Opnd::Val(r2_acc)));
            x_acc[q] = if j == 0 {
                b.mul_f32(rf[q], pre4[0])
            } else {
                b.let_(Op::FmaF32(Opnd::Val(rf[q]), Opnd::Val(pre4[j]), Opnd::Val(x_acc[q])))
            };
        }
        // Zero `r_pk` for `row_m >= m_rows` so `R_LDS` padded rows are exact `0`!
        let rw0_raw = b.frag_slice(Opnd::Val(r_pk0), 0, 1);
        let rw1_raw = b.frag_slice(Opnd::Val(r_pk0), 1, 1);
        let rw2_raw = b.frag_slice(Opnd::Val(r_pk0), 2, 1);
        let rw3_raw = b.frag_slice(Opnd::Val(r_pk0), 3, 1);
        let r_w0 = sel_i32(b, act_row, rw0_raw, 0i32);
        let r_w1 = sel_i32(b, act_row, rw1_raw, 0i32);
        let r_w2 = sel_i32(b, act_row, rw2_raw, 0i32);
        let r_w3 = sel_i32(b, act_row, rw3_raw, 0i32);
        r_pks[j] = b.frag4(r_w0, r_w1, r_w2, r_w3);
    }

    let x_pk = pack_bf16x8(b, &x_acc);
    let xf = bf16x8_to_f32(b, x_pk);
    let mut x2_acc = zf;
    for q in 0..8usize {
        x2_acc = b.let_(Op::FmaF32(Opnd::Val(xf[q]), Opnd::Val(xf[q]), Opnd::Val(x2_acc)));
    }
    let r2_m = sel_f32(b, act_row, r2_acc, zf);
    let x2_m = sel_f32(b, act_row, x2_acc, zf);
    let r2_row = group_allreduce_w(b, 32, 4, DppAluOp::AddF32, r2_m);
    let x2_row = group_allreduce_w(b, 32, 4, DppAluOp::AddF32, x2_m);

    // Two BF16 weight planes, up to 128 padded residual rows, then row statistics.
    let slot_w = cx.next_slot();
    cx.lds.at(&slot_w).write(b, |b| {
        let w0_a = b.bind_i32(lds_base + ev(p0_fn) * 272 + ev(c4_fn) * 2);
        let w1_a = b.bind_i32(lds_base + ev(p1_fn) * 272 + ev(c4_fn) * 2);
        let w0_lo_a = b.bind_i32(ev(w0_a) + 8704);
        let w1_lo_a = b.bind_i32(ev(w1_a) + 8704);
        b.store_lds(w0_a, hi0_f2, MemTy::B64, false);
        b.store_lds(w0_lo_a, lo0_f2, MemTy::B64, false);
        b.store_lds(w1_a, hi1_pad, MemTy::B64, false);
        b.store_lds(w1_lo_a, lo1_pad, MemTy::B64, false);

        for j in 0..4usize {
            let ra_raw = b.bind_i32(lds_base + 17408 + ev(row_m) * 272 + (j as i32 * 64) + ev(c8) * 2);
            let ra = sel_i32(b, in_bm, ra_raw, lds_base + 52352);
            b.store_lds_b128(ra, r_pks[j]);
        }
        let is_c0 = b.cmp(CmpPred::Eq, CmpTy::I32, c8, 0);
        let rx_ok = cond_and(b, in_bm, is_c0);
        let rxa_raw = b.bind_i32(lds_base + 53248 + ev(row_m) * 8);
        let rxa = sel_i32(b, rx_ok, rxa_raw, lds_base + 54400);
        let r2_i = b.bitcast_i32(r2_row);
        let x2_i = b.bitcast_i32(x2_row);
        let rx_pair = b.frag2(r2_i, x2_i);
        b.store_lds(rxa, rx_pair, MemTy::B64, false);
    });
    b.wait_lds(0);
    b.barrier();

    // Two waves per M tile, each computing 16 of the 32 output columns.
    let w_mt = b.bind_i32(ev(cx.wave).lshr(1));
    let w_nt = b.bind_i32(ev(cx.wave) & 1);
    let w_mt_clamped = b.bind_i32(ev(w_mt).min(m_tiles - 1));
    let (acc_wmma, rx_ld) = cx.lds.at(&slot_w).read(b, |b| {
        let r_base = b.bind_i32(lds_base + 17408 + (ev(w_mt_clamped) * 16 + ev(cx.lane_m)) * 272 + ev(cx.lane_g) * 32);
        let whi_base = b.bind_i32(lds_base + (ev(w_nt) * 16 + ev(cx.lane_m)) * 272 + ev(cx.lane_g) * 32);
        let mut acc: Option<Opnd> = None;
        for ci in 0..4i32 {
            let ra = b.bind_i32(ev(r_base) + (ci * 64));
            let wa = b.bind_i32(ev(whi_base) + (ci * 64));
            let r0 = load_lds_b128_off(b, ra, 0);
            let r1 = load_lds_b128_off(b, ra, 16);
            let whi0 = load_lds_b128_off(b, wa, 0);
            let whi1 = load_lds_b128_off(b, wa, 16);
            let wlo0 = load_lds_b128_off(b, wa, 8704);
            let wlo1 = load_lds_b128_off(b, wa, 8704 + 16);
            let rf = b.frag_cat(&[Opnd::Val(r0), Opnd::Val(r1)]);
            let whif = b.frag_cat(&[Opnd::Val(whi0), Opnd::Val(whi1)]);
            let wlof = b.frag_cat(&[Opnd::Val(wlo0), Opnd::Val(wlo1)]);
            let d1 = b.wmma(WmmaKind::Bf16_16x16x32, rf, whif, acc);
            let d2 = b.wmma(WmmaKind::Bf16_16x16x32, rf, wlof, Some(Opnd::Val(d1)));
            acc = Some(Opnd::Val(d2));
        }
        let r_cl = b.bind_i32(ev(cx.tid).min(bm - 1));
        let r_addr = b.bind_i32(lds_base + 53248 + ev(r_cl) * 8);
        let rx = b.load_lds(r_addr, MemTy::B64);
        b.wait_lds(0);
        let v_acc = match acc { Some(Opnd::Val(v)) => v, _ => unreachable!() };
        (v_acc, rx)
    });
    b.barrier();

    // Transpose `[BM, 32] f32` into `LDS [55296 .. 72704)` (`pitch = 136 B = 32*4 + 8`), overwrite cols `24, 25` with `(r2_row, x2_row)`,
    // write `[BM, 32] f32` to `SCR_MHC_PART`, and reduce local tiles after `cluster_barrier`.
    let slot_tr = cx.next_slot();
    cx.lds.at(&slot_tr).write(b, |b| {
        let w_active = b.cmp(CmpPred::Lt, CmpTy::I32, w_mt, m_tiles);
        let col_b = b.bind_i32((ev(w_nt) * 16 + ev(cx.lane_m)) * 4);
        let row0 = b.bind_i32(ev(w_mt) * 16 + ev(cx.lane_g) * 8);
        // Inactive stores span [73216, 74172), beyond the tile and below the stats dummy.
        let la_raw = b.bind_i32(lds_base + 55296 + ev(row0) * 136 + ev(col_b));
        let la_base = sel_i32(b, w_active, la_raw, lds_base + 73216);
        for r in 0..8u8 {
            let v = b.frag_slice(Opnd::Val(acc_wmma), r, 1);
            let la = lds_addr_off(b, la_base, r as i32 * 136);
            b.store_lds_b32(la, v);
        }
    });
    b.wait_lds(0);
    b.barrier();

    // Overwrite cols `24, 25` (`offset 96` in each `136`-byte row!) with `(r2_row, x2_row)`:
    let slot_rx = cx.next_slot();
    cx.lds.at(&slot_rx).write(b, |b| {
        let t_lt_bm = b.cmp(CmpPred::Lt, CmpTy::I32, cx.tid, bm);
        let dst_raw = b.bind_i32(lds_base + 55296 + ev(cx.tid) * 136 + 96);
        let dst = sel_i32(b, t_lt_bm, dst_raw, lds_base + 74496);
        b.store_lds(dst, rx_ld, MemTy::B64, false);
    });
    b.wait_lds(0);
    b.barrier();

    // `512` threads = `64` rows x `8` `f32x4` (`128 B` = `32` floats/row!) -> `<= 2` passes to write `[BM, 32] f32` to `SCR_MHC_PART`!
    let passes_p = (bm + 63) / 64;
    let mut part_q = Vec::with_capacity(passes_p as usize);
    cx.lds.at(&slot_rx).read(b, |b| {
        for pp in 0..passes_p {
            let rr = b.bind_i32((pp * 64) + ev(cx.tid).lshr(3));
            let cc4 = b.bind_i32((ev(cx.tid) & 7) * 16);
            let rr_cl = b.bind_i32(ev(rr).min(bm - 1));
            let la = b.bind_i32(lds_base + 55296 + ev(rr_cl) * 136 + ev(cc4));
            part_q.push((rr, cc4, b.load_lds_b128(la)));
        }
        b.wait_lds(0);
    });
    b.barrier();
    for (rr, cc4, qv) in part_q {
        let rr_ok = b.cmp(CmpPred::Lt, CmpTy::I32, rr, cx.m_rows);
        let ok = cond_and(b, owns_tile, rr_ok);
        let go0 = b.bind_i32((ev(mhc_tile) * bm + ev(rr)) * 128 + ev(cc4));
        let go_sel = sel_i32(b, ok, go0, OOB_OFF);
        scr_store_se(b, r_part, Some(Opnd::Val(go_sel)), 0, qv, MemTy::B128);
    }

    b.fence_release_lite();
    b.barrier();
    b.cluster_barrier();
    b.fence_acquire_lite();

    // Intra-cluster reduction using SE-scope mailboxes:
    let tid_lt128 = b.cmp(CmpPred::Lt, CmpTy::I32, cx.tid, 128);
    let wic_lt_mt = b.cmp(CmpPred::Lt, CmpTy::I32, cx.wg_in_cluster, m_tiles);
    let r_red = b.bind_i32(ev(cx.wg_in_cluster) * 16 + ev(cx.tid).lshr(3));
    let c_red = b.bind_i32((ev(cx.tid) & 7) * 16);
    let red_ok0 = cond_and(b, tid_lt128, wic_lt_mt);
    let r_lt_m = b.cmp(CmpPred::Lt, CmpTy::I32, r_red, cx.m_rows);
    let red_ok = cond_and(b, red_ok0, r_lt_m);
    // Inactive clusters cannot even read the placeholder split: it belongs to a different cluster.
    let red_ok = if kcluster { cond_and(b, owns_tile, red_ok) } else { red_ok };
    let cl_base = b.bind_i32((ev(mhc_cluster) * (tiles_per_cluster * bm) + ev(r_red)) * 128 + ev(c_red));
    let base_voff = sel_i32(b, red_ok, cl_base, OOB_BASE);
    let cl_loads: Vec<_> = (0..tiles_per_cluster).map(|tile| {
        scr_load_soff_se(b, r_part, base_voff, tile * bm * 128, 0, MemTy::B128)
    }).collect();
    let mut cl_sum: Option<[ValueId; 4]> = None;
    for qv in cl_loads {
        let cur = [f32_lane(b, qv, 0), f32_lane(b, qv, 1), f32_lane(b, qv, 2), f32_lane(b, qv, 3)];
        cl_sum = Some(match cl_sum {
            None => cur,
            Some(prev) => std::array::from_fn(|k| b.add_f32(prev[k], cur[k])),
        });
    }
    let cs4 = cl_sum.unwrap();
    let cq = frag4_f32(b, cs4[0], cs4[1], cs4[2], cs4[3]);
    let co0 = b.bind_i32((ev(mhc_cluster) * bm + ev(r_red)) * 128 + ev(c_red));
    let co = sel_i32(b, red_ok, co0, OOB_OFF);
    scr_store_c(b, r_clus, Some(Opnd::Val(co)), 0, cq, MemTy::B128);

    // All 16 leaders publish MHC_CLUS before either x² normalization or deferred Sinkhorn.
    emit_cluster_sync(b, cx, false);

    // 3A) Stage 0 defers Sinkhorn to S1. Stage 6 assigns two rows to each of WGs 10..15 per cluster.
    if !is_stage0 {
        let wic_rel = b.bind_i32(ev(cx.wg_in_cluster) - 10);
        let wg_ok = b.cmp(CmpPred::Ge, CmpTy::I32, wic_rel, 0);
        let wg_sink = b.bind_i32(ev(cx.cluster_id) * 6 + ev(wic_rel));
        let w_lt2 = b.cmp(CmpPred::Lt, CmpTy::I32, cx.wave, 2);
        let m_sink = b.bind_i32(ev(wg_sink) * 2 + ev(cx.wave));
        let role6 = cond_and(b, wg_ok, w_lt2);
        emit_mhc_sinkhorn_wave_n(b, cx, r_clus, r_sb, m_sink, role6, false, MHC_CLUSTERS);
    }

    // 3B) Each producer normalizes its own columns using all published sums.
    let producer = b.any_lane(owns_tile);
    b.begin_if(producer);
    {
        let x2_base = b.bind_i32(ev(row_m) * 128 + 25 * 4);
        let base_voff = sel_i32(b, act_row, x2_base, OOB_BASE);
        let n_clusters = if kcluster { K_CLUSTERS } else { MHC_CLUSTERS };
        let x2_loads: Vec<_> = (0..n_clusters).map(|c| {
            scr_load_soff(b, r_clus, base_voff, c * bm * 128, 0, MemTy::B32)
        }).collect();
        let mut x2_sum = zf;
        for xw in x2_loads {
            let xwf = b.bitcast_f32(xw);
            x2_sum = b.add_f32(x2_sum, xwf);
        }
        let inv_d = b.c_f32(1.0 / 5120.0);
        let norm_eps = b.c_f32(1e-20);
        let mx2 = b.let_(Op::FmaF32(Opnd::Val(x2_sum), Opnd::Val(inv_d), Opnd::Val(norm_eps)));
        let rstd = b.un(UnOp::RsqF32, mx2);

        let gam_f = bf16x8_to_f32(b, gam_pk);
        let mut yf = [zf; 8];
        for q in 0..8 {
            let t = b.mul_f32(xf[q], rstd);
            let yv = b.mul_f32(t, gam_f[q]);
            yf[q] = sel_f32(b, act_row, yv, zf);
        }
        let y_bf16 = pack_bf16x8(b, &yf);

        if is_stage0 {
            let r_xq = cx.scratch_desc(b, SCR_X_FP8, MAX_BM * 5120);
            let r_xs = cx.scratch_desc(b, SCR_X_SCALE, MAX_BM * 160);
            let y_rounded = bf16x8_to_f32(b, y_bf16);
            let (fwd, e8_raw) = block32_e8m0(b, &y_rounded, MxDtype::Fp8E4m3, MxRoundMode::RoundUp);
            let q8 = b.cvt_scale_pk8_fp8_f32(&y_rounded, fwd);
            let st_bm = cond_and(b, owns_tile, in_bm);
            let qo0 = b.bind_i32(ev(row_m) * 5120 + ev(col_e));
            let qo = sel_i32(b, st_bm, qo0, OOB_OFF);
            scr_store_c(b, r_xq, Some(Opnd::Val(qo)), 0, q8, MemTy::B64);

            let is_c0 = b.cmp(CmpPred::Eq, CmpTy::I32, c8, 0);
            let sc_bm = cond_and(b, st_bm, is_c0);
            let e8 = sel_i32(b, row_valid, e8_raw, 0x7fi32);
            let so0 = b.bind_i32(ev(row_m) * 160 + ev(mhc_tile));
            let so = sel_i32(b, sc_bm, so0, OOB_OFF);
            scr_store_c(b, r_xs, Some(Opnd::Val(so)), 0, e8, MemTy::U8);
        } else {
            let px = b.let_(Op::KernargPtr { offset: KA_X_FFN });
            let r_xffn = desc_rows_dyn(b, px, cx.m_rows, 5120 * 2);
            let xo0 = b.bind_i32((ev(row_m) * 5120 + ev(col_e)) * 2);
            let xo = sel_i32(b, act_row, xo0, OOB_OFF);
            b.buffer_store_c(r_xffn, Some(Opnd::Val(xo)), 0i32, 0, y_bf16, MemTy::B128, false, CachePolicy::NONE);
        }
    }
    b.end_if();

    // Neither reduction consumes H. Keep its stores out of the internal barrier drains.
    for (hoff_out, r_pk0) in hout_stores {
        if is_stage0 {
            scr_store_c(b, r_hout, Some(Opnd::Val(hoff_out)), 0, r_pk0, MemTy::B128);
        } else {
            b.buffer_store_c(r_hout, Some(Opnd::Val(hoff_out)), 0i32, 0, r_pk0, MemTy::B128, false, CachePolicy::NONE);
        }
    }
    b.barrier();
}

// ==============================================================================================================================
// MXFP8 projection: one M tile per workgroup, 128 columns, two K halves.
// ==============================================================================================================================

/// One K block per step (W8) or per wave half (W16). Only the last row drains LDS.
pub(crate) fn load_mxfp8_a_row(b: &mut FnBuilder, base: ValueId, k_off: i32, last: bool) -> ValueId {
    let parts = [0, 32, 64, 96].map(|sub| Opnd::Val(load_lds_b128_off(b, base, k_off + sub)));
    if last {
        b.wait_lds(0);
    }
    b.frag_cat(&parts)
}

#[derive(Clone, Copy)]
enum GemmInput {
    Offsets(ValueId, ValueId),
    SplitY { p7: ValueId, half_u: ValueId, ks_u: ValueId },
}

/// Hybrid Dual-Engine MXFP8 GEMM: TDM streams `A` + `SA` from L2 into `GEMM_A` LDS (`0` VGPRs, hardware padding),
/// overlapped with rolling-window weight streaming in VGPRs (normally `COLD_NT`).
#[allow(clippy::too_many_arguments)]
fn run_mxfp8_1m_bn128_w16(
    b: &mut FnBuilder,
    cx: &mut MonoCtx,
    active_wg: ValueId,
    input: GemmInput,
    k_cols: i32,
    a_mcast_mask: Option<ValueId>,
    r_w: ValueId,
    r_sw: ValueId,
    n_tile_id: ValueId,
    n_total_tiles_k: i32,
    k_blk_start: ValueId,
    tail_cond_u: Option<ValueId>,
    max_k_blks: i32,
    stamp_after_a: Option<u32>,
) -> Vec<amdgpu_dsl::VarId> {
    assert!(max_k_blks >= 2 && max_k_blks <= 12 && max_k_blks % 2 == 0);
    let bm = cx.cfg.bm as i32;
    let m_tiles = cx.cfg.m_tiles() as usize;
    let rows = m_tiles as i32;
    let gemm_a_base = cx.gemm_a.base as i32;
    let k_bytes = max_k_blks * 128;
    // Only WO_A has eight blocks per split. Its GL2 candidate changes the two
    // weight streams, not TDM or the other projections; residency isn't implied.
    let woa = max_k_blks == 8;
    let joint_weight = cx.joint_slot_off.map(|_| match k_cols {
        1280 => Weight::Wqb,
        4096 => Weight::Woa,
        8192 => Weight::Wob,
        _ => unreachable!(),
    });
    let weight_only = cx.weight_only.filter(|w| w.k_cols() == k_cols);
    let (activation_phases, weight_policy) = if woa {
        assert!(k_cols == 4096 && a_mcast_mask.is_none());
        (cx.woa_phases, cx.woa_policy)
    } else {
        (None, COLD_NT)
    };
    // WO_A pads once per 1024-byte row, advancing 32 bytes modulo 256 between lanes.
    let (a_pad, k_blk_pitch, a_pitch) = if woa {
        (Some((256u16, 8u16)), 128i32, 1056i32)
    } else {
        (Some((32u16, 2u16)), 136i32, max_k_blks * 136)
    };
    let sa_bytes = max_k_blks * 4;
    let sa_lds_base = gemm_a_base + bm * a_pitch;
    assert!((sa_lds_base + bm * sa_bytes) as i64 <= cx.gemm_a.base + cx.gemm_a.bytes);

    let zf = b.c_f32(0.0);
    let zi = b.bitcast_i32(zf);
    let z_acc = b.frag8(zi, zi, zi, zi, zi, zi, zi, zi);
    let mut acc_vars = Vec::with_capacity(m_tiles);
    for _ in 0..m_tiles {
        acc_vars.push(b.declare_vars(&[(DType::Frag8, Opnd::Val(z_acc))])[0]);
    }

    let wave_u = b.read_first_lane(cx.wave);
    let wave_s = b.bind_i32(ev(wave_u) & 15);
    let mapped_weights = joint_weight.is_some() || weight_only.is_some() || activation_phases.is_some();
    let wave_n = b.bind_i32(ev(if mapped_weights { wave_s } else { cx.wave }) & 7);
    let wave_k = b.bind_i32(ev(if mapped_weights && !woa { wave_s } else { cx.wave }).lshr(3));
    let n_sub = b.bind_i32(ev(n_tile_id) * 8 + ev(wave_n));
    let k_scale_stride = k_cols / 32;

    let tile_2d = |width: i32, height: i32, stride: i32, pad| TensorTile {
        data_size: 1,
        tensor_dim: [Opnd::I32(width), Opnd::I32(height)],
        stride0: Opnd::I32(stride),
        tile: [width as u16, height as u16],
        pad,
        wg_mask: 0,
    };

    // Phase A: Issue L2 -> `GEMM_A` TDM loads for `A` and `SA` (`0` VGPRs, runs on TDM engine while VMEM prefetches cold HBM weights!).
    let slot_a = cx.next_gemm_a();
    if let Some(mask) = a_mcast_mask {
        // Wave zero multicasts the entire padded input, including dummy Quads.
        b.cluster_barrier();
        let producer = b.bind_cond(ev(wave_s).eq(0));
        b.begin_if(producer);
        cx.gemm_a.at(&slot_a).write(b, |b| {
            let sa_off_u = match input {
                GemmInput::Offsets(a_off_u, sa_off_u) => {
                    let (g0, g1) = b.tensor_desc_2d_m(
                        &tile_2d(k_bytes, bm, k_bytes, a_pad), cx.p_scratch.into(),
                        a_off_u.into(), gemm_a_base.into(), Some(mask.into()),
                    );
                    b.tensor_load_to_lds(g0.into(), g1.into(), None, MONO_TDM_CPOL);
                    sa_off_u
                }
                GemmInput::SplitY { p7, half_u, ks_u } => {
                    assert!(cx.joint_qy() && k_cols == 8192);
                    let tile = tile_2d(128, 128, 128, a_pad);
                    let first = b.bind_i32(Y_PAIR + 12 * ev(ks_u));
                    for piece in 0..12 {
                        let src = b.bind_i32(aid::qy_slot_p7(p7, half_u, ev(first) + piece));
                        let dst = gemm_a_base + piece * 17408;
                        let (g0, g1) = b.tensor_desc_2d_m(
                            &tile, cx.p_scratch.into(), src.into(), dst.into(), Some(mask.into()),
                        );
                        b.tensor_load_to_lds(g0.into(), g1.into(), None, MONO_TDM_CPOL);
                    }
                    b.bind_i32(aid::ys_base(p7, half_u, ks_u))
                }
            };
            let (g0, g1) = b.tensor_desc_2d_m(
                &tile_2d(sa_bytes, bm, sa_bytes, None), cx.p_scratch.into(),
                sa_off_u.into(), sa_lds_base.into(), Some(mask.into()),
            );
            b.tensor_load_to_lds(g0.into(), g1.into(), None, MONO_TDM_CPOL);
        });
        b.end_if();
    } else {
        let GemmInput::Offsets(a_off_u, sa_off_u) = input else { unreachable!() };
        // In AID the input bases are array-relative. Map each wave's first
        // byte, not the WG base: two 8-row A tiles fit in each granule.
        let a_stride = if activation_phases.is_some() { k_bytes } else { k_cols };
        let a_src = b.bind_i32(ev(a_off_u) + ev(wave_s) * (rows * a_stride));
        let a_dst = b.bind_i32(gemm_a_base + ev(wave_s) * (rows * a_pitch));
        let sa_src = b.bind_i32(ev(sa_off_u) + ev(wave_s) * (rows * k_scale_stride));
        let sa_dst = b.bind_i32(sa_lds_base + ev(wave_s) * (rows * sa_bytes));
        let (a_src, sa_src) = if let Some(p) = activation_phases {
            let a = aid::activation(b, p, a_src, rows * k_bytes);
            let sa = aid::scale(b, p, sa_src, (rows - 1) * k_scale_stride + sa_bytes);
            (b.bind_i32(cx.workspace.grouped as i32 + ev(a)), b.bind_i32(cx.workspace.scales as i32 + ev(sa)))
        } else {
            (a_src, sa_src)
        };
        cx.gemm_a.at(&slot_a).write(b, |b| {
            let (g0, g1) = b.tensor_desc_2d(&tile_2d(k_bytes, rows, a_stride, a_pad),
                cx.p_scratch.into(), a_src.into(), a_dst.into());
            b.tensor_load_to_lds(g0.into(), g1.into(), None, MONO_TDM_CPOL);
            let (g0, g1) = b.tensor_desc_2d(&tile_2d(sa_bytes, rows, k_scale_stride, None),
                cx.p_scratch.into(), sa_src.into(), sa_dst.into());
            b.tensor_load_to_lds(g0.into(), g1.into(), None, MONO_TDM_CPOL);
        });
    }

    // Phase B: Launch `w_depth` weight requests on VMEM before `wait_tensor(0)`.
    let max_my = (max_k_blks / 2) as usize;
    // Only legacy WO_A placement shares a word with A/SA. Joint projections
    // fetch their own W/SW word after the last TDM issue.
    let weight_map = if let Some(w) = joint_weight {
        Some(cx.joint_word(b, w.joint_index()))
    } else {
        weight_only.map(|w| w.load_map(b)).or(activation_phases)
    };
    let sb_row = if mapped_weights {
        // lane_m < 16 cannot change (16*n_sub + lane_m) / 32.
        b.bind_i32(ev(n_sub).lshr(1))
    } else {
        b.bind_i32((ev(n_tile_id) * 128 + ev(wave_n) * 16 + ev(cx.lane_m)).lshr(5))
    };
    let w_lane_off = b.bind_i32(ev(cx.lane) * 16);
    let bases = weight_map.map(|p| match joint_weight.or(weight_only) {
        Some(Weight::Wqb) => aid::wqb_bases(b, p, n_sub, sb_row),
        Some(Weight::Wob) => aid::wob_bases(b, p, n_sub, k_blk_start, sb_row),
        _ => aid::weight_bases(b, p, n_sub, k_blk_start, sb_row, k_scale_stride),
    });

    let weight_offsets = |b: &mut FnBuilder, t: usize| {
        let s_raw = b.bind_i32(ev(wave_k) + t as i32 * 2);
        // Only WO_B has an optional tail: two more steps for the 12-block splits.
        let step_cond_u = tail_cond_u.filter(|_| t >= 4);
        let ok = if let Some(fu) = step_cond_u { cond_and(b, active_wg, fu) } else { active_wg };
        if let Some(bases) = bases {
            let (w_off, sw_off) = bases.offsets(b, t, wave_k, s_raw, w_lane_off);
            return (sel_i32(b, ok, w_off, OOB_OFF), sel_i32(b, ok, sw_off, OOB_OFF), step_cond_u);
        }
        let k_blk = b.bind_i32(ev(k_blk_start) + ev(s_raw));
        let tile_flat = b.bind_i32(ev(n_sub) * n_total_tiles_k + ev(k_blk));
        let w_base = b.bind_i32(ev(tile_flat) * 2048 + ev(w_lane_off));
        let w_voff = sel_i32(b, ok, w_base, OOB_OFF);
        let sbo0 = b.bind_i32(ev(sb_row) * k_scale_stride + ev(k_blk) * 4);
        let sb_off = sel_i32(b, ok, sbo0, OOB_OFF);
        (w_voff, sb_off, step_cond_u)
    };
    let issue_w_step = |b: &mut FnBuilder, t: usize| {
        let (w_voff, sb_off, step_cond_u) = weight_offsets(b, t);
        let wb0 = b.buffer_load_c(r_w, Some(Opnd::Val(w_voff)), 0i32, 0, MemTy::B128, weight_policy);
        let wb1 = b.buffer_load_c(r_w, Some(Opnd::Val(w_voff)), 0i32, 512, MemTy::B128, weight_policy);
        let wb2 = b.buffer_load_c(r_w, Some(Opnd::Val(w_voff)), 0i32, 1024, MemTy::B128, weight_policy);
        let wb3 = b.buffer_load_c(r_w, Some(Opnd::Val(w_voff)), 0i32, 1536, MemTy::B128, weight_policy);
        let sb_word = b.buffer_load_c(r_sw, Some(Opnd::Val(sb_off)), 0i32, 0, MemTy::B32, weight_policy);
        (b.frag_cat(&[Opnd::Val(wb0), Opnd::Val(wb1), Opnd::Val(wb2), Opnd::Val(wb3)]), sb_word, step_cond_u)
    };

    let mut w_ring = vec![None; max_my];
    let depth = cx.cfg.w_depth as usize;
    for (t, slot) in w_ring.iter_mut().take(depth).enumerate() {
        *slot = Some(issue_w_step(b, t));
    }

    // Share a base per tile pair; the odd tile and K step fit in the DS immediate.
    let a_pair_bases: Vec<_> = (0..m_tiles.div_ceil(2)).map(|pair| {
        b.bind_i32(gemm_a_base + (pair as i32 * 32 + ev(cx.lane_m)) * a_pitch + ev(cx.lane_g) * 16 + ev(wave_k) * k_blk_pitch)
    }).collect();
    let sa_base = b.bind_i32(sa_lds_base + ev(cx.lane_m) * sa_bytes + ev(wave_k) * 4);

    // Complete TDM `A` + `SA` staging while `w_ring[0..depth]` continue streaming from HBM!
    b.wait_tensor(0);
    b.barrier();
    if let Some(st) = stamp_after_a {
        emit_stamp(b, cx, st);
    }

    for t in 0..max_my {
        if t + depth < max_my {
            w_ring[t + depth] = Some(issue_w_step(b, t + depth));
        }
        let (w_frag, sb_word, step_cond_u) = w_ring[t].take().unwrap();
        if let Some(fu) = step_cond_u {
            b.begin_if(Opnd::Val(fu));
        }
        let k_step = t as i32 * 2;
        let k_off = k_step * k_blk_pitch;
        // The eight-block split skips both guarded steps, so drain its last row too.
        let last_step = t + 1 == max_my || (tail_cond_u.is_some() && t == 3);
        let load_a = |b: &mut FnBuilder, mt: usize| {
            let off = (mt % 2) as i32 * 16 * a_pitch + k_off;
            load_mxfp8_a_row(b, a_pair_bases[mt / 2], off, last_step && mt + 1 == m_tiles)
        };
        let (sa_words, mut ring) = cx.gemm_a.at(&slot_a).read(b, |b| {
            let mut sws = Vec::with_capacity(m_tiles);
            for mt in 0..m_tiles {
                let sa_imm = mt as i32 * 16 * sa_bytes + k_step * 4;
                let sa_a = lds_addr_off(b, sa_base, sa_imm);
                sws.push(b.load_lds_b32(sa_a));
            }
            let mut ring = [load_a(b, 0); 2];
            if m_tiles > 1 {
                ring[1] = load_a(b, 1);
            }
            (sws, ring)
        });

        for (mt, &prev) in acc_vars.iter().enumerate() {
            let d = b.wmma_scaled(
                WmmaKind::ScaleF8F8_16x16x128,
                ring[mt % 2],
                w_frag,
                Some(Opnd::Var(prev)),
                WmmaScale { sa: Opnd::Val(sa_words[mt]), sb: Opnd::Val(sb_word), b_row1: false },
            );
            b.set_var(prev, Opnd::Val(d));
            if mt + 2 < m_tiles {
                ring[mt % 2] = cx.gemm_a.at(&slot_a).read(b, |b| load_a(b, mt + 2));
            }
        }
        if step_cond_u.is_some() {
            b.end_if();
        }
    }
    b.barrier();
    if a_mcast_mask.is_some() {
        b.cluster_barrier();
    }

    acc_vars
}

/// Write the two FP32 K halves into disjoint regions, then let all 16 waves
/// reduce 32 rows per pass. Only reads in an odd final tile need clamping.
fn transpose_acc_all_mt_w16(b: &mut FnBuilder, cx: &mut MonoCtx, acc_frags: &[amdgpu_dsl::VarId]) -> Vec<[ValueId; 8]> {
    let lds_base = cx.lds.base as i32;
    let m_tiles = acc_frags.len();
    let slot = cx.next_slot();
    let wave_n = b.bind_i32(ev(cx.wave) & 7);
    let wave_k = b.bind_i32(ev(cx.wave).lshr(3));
    let hs = if m_tiles <= 6 { 65536 } else { 73728 };
    cx.lds.at(&slot).write(b, |b| {
        let half_off = b.bind_i32(ev(wave_k) * hs);
        let col_byte = b.bind_i32((ev(wave_n) * 16 + ev(cx.lane_m)) * 4);
        let row_base = b.bind_i32(ev(cx.lane_g) * 8);
        let wr_base = b.bind_i32(lds_base + ev(half_off) + ev(row_base) * 528 + ev(col_byte));
        for (mt, &frag) in acc_frags.iter().enumerate() {
            for r in 0..8u8 {
                let v = b.frag_slice(Opnd::Var(frag), r, 1);
                let imm = mt as i32 * 8448 + r as i32 * 528;
                let la = lds_addr_off(b, wr_base, imm);
                b.store_lds_b32(la, v);
            }
        }
    });
    b.wait_lds(0);
    b.barrier();

    let pairs = m_tiles.div_ceil(2);
    let mut reads = Vec::with_capacity(pairs);
    cx.lds.at(&slot).read(b, |b| {
        let r = b.bind_i32(ev(cx.wave) * 2 + ev(cx.lane_g));
        let col = b.bind_i32(ev(cx.lane_m) * 32);
        let rd_bases = |b: &mut FnBuilder, row: ValueId| {
            let lo = b.bind_i32(lds_base + ev(row) * 528 + ev(col));
            let hi = b.bind_i32((lds_base + hs) + ev(row) * 528 + ev(col));
            (lo, hi)
        };
        let full = rd_bases(b, r);
        let tail = if m_tiles % 2 == 1 {
            let r_odd = b.bind_i32(ev(r).min(15));
            rd_bases(b, r_odd)
        } else {
            full
        };
        for pair in 0..pairs {
            let (lo_b, hi_b) = if pair + 1 == pairs { tail } else { full };
            let imm = pair as i32 * 16896;
            reads.push([
                load_lds_b128_off(b, lo_b, imm), load_lds_b128_off(b, lo_b, imm + 16),
                load_lds_b128_off(b, hi_b, imm), load_lds_b128_off(b, hi_b, imm + 16),
            ]);
        }
        b.wait_lds(0);
    });
    b.barrier();
    let out = reads.into_iter().map(|v| std::array::from_fn(|i| {
        let index = (i % 4) as u8;
        let a = f32_lane(b, v[i / 4], index);
        let c = f32_lane(b, v[i / 4 + 2], index);
        b.add_f32(a, c)
    })).collect();
    out
}

// ==============================================================================================================================
// Stage 1: `wqkv_a [M, 5120] x [1792, 5120]^T` (`14` N tiles × `10` K splits) + `DualRMSNormMXFP8` + KV RoPE + `SWA` Write
// ==============================================================================================================================

pub fn emit_wqkv_a_norm(b: &mut FnBuilder, cx: &mut MonoCtx) {
    let p_w = b.let_(Op::KernargPtr { offset: KA_WQKV_A_W });
    let p_s = b.let_(Op::KernargPtr { offset: KA_WQKV_A_S });
    let p_qkw = b.let_(Op::KernargPtr { offset: KA_QK_NORM_W });
    let p_cs = b.let_(Op::KernargPtr { offset: KA_COS_SIN });
    let p_pos = b.let_(Op::KernargPtr { offset: KA_POSITIONS });
    let p_win = b.let_(Op::KernargPtr { offset: KA_WIN_KV });
    let p_swa = b.let_(Op::KernargPtr { offset: KA_SWA_SLOTS });

    let r_w = b.buffer_desc(p_w, 1792 * 5120);
    let r_sw = b.buffer_desc(p_s, 56 * 160);
    let r_part = cx.scratch_desc(b, SCR_QKV_PART, 10 * MAX_BM * 1792 * 4);

    // Deferred S0 Sinkhorn uses idle clusters: 7 and 15 for K ownership, otherwise 14 and 15.
    {
        let p_sb0 = b.let_(Op::KernargPtr { offset: KA_HC_ATTN_SB });
        let r_sb0 = b.buffer_desc(p_sb0, 27 * 4);
        let r_clus0 = cx.scratch_desc(b, SCR_MHC_CLUS, MHC_CLUS_BYTES);
        let (sink_cluster, w_lt4, m_sink0, n_clusters) = if cx.kcluster {
            let (owner, wave_ok, row) = kcluster_sinkhorn(cx.cluster_id, cx.wg_in_cluster, cx.wave);
            (b.bind_cond(owner), b.bind_cond(wave_ok), b.bind_i32(row), K_CLUSTERS)
        } else {
            let wg_rel = b.bind_i32(ev(cx.wg) - 224);
            let c_ge14 = b.cmp(CmpPred::Ge, CmpTy::I32, wg_rel, 0);
            let w_lt4 = b.cmp(CmpPred::Lt, CmpTy::I32, cx.wave, 4);
            let row = b.bind_i32(ev(wg_rel) * 4 + ev(cx.wave));
            (c_ge14, w_lt4, row, MHC_CLUSTERS)
        };
        let role0 = cond_and(b, sink_cluster, w_lt4);
        emit_mhc_sinkhorn_wave_n(b, cx, r_clus0, r_sb0, m_sink0, role0, true, n_clusters);
    }

    let bm = cx.cfg.bm as i32;
    let (active, n_tile, split, k_start_u) = if cx.kcluster {
        // Unicast TDM ignores `active`. Guard the entire WG-local projection on TTMP9 alone.
        let (participates, ks) = kcluster_split(cx.cluster_id);
        let participates = b.bind_cond(participates);
        b.begin_if(participates);
        let ks = b.bind_i32(ks);
        let (valid, n, start) = kcluster_projection(ks, cx.wg_in_cluster);
        (b.bind_cond(valid), b.bind_i32(n), ks, b.bind_i32(start))
    } else {
        let c_lt14 = b.cmp(CmpPred::Lt, CmpTy::I32, cx.cluster_id, 14);
        let wic_lt10 = b.cmp(CmpPred::Lt, CmpTy::I32, cx.wg_in_cluster, 10);
        let active = cond_and(b, c_lt14, wic_lt10);
        let wic_cl_u = b.let_(Op::MinI32(Opnd::Val(cx.wg_in_cluster), Opnd::I32(9)));
        let k_start_u = b.mul_i32(wic_cl_u, Opnd::I32(4));
        (active, cx.cluster_id, cx.wg_in_cluster, k_start_u)
    };
    let a_off_u = b.bind_i32(SCR_X_FP8 as i32 + ev(k_start_u) * 128);
    let sa_off_u = b.bind_i32(SCR_X_SCALE as i32 + ev(k_start_u) * 4);
    let k_start = if cx.kcluster { k_start_u } else { b.bind_i32(ev(split) * 4) };

    let acc_frags = run_mxfp8_1m_bn128_w16(
        b, cx, active, GemmInput::Offsets(a_off_u, sa_off_u), 5120, None, r_w, r_sw, n_tile, 40, k_start, None, 4, None,
    );
    let tr_tiles = transpose_acc_all_mt_w16(b, cx, &acc_frags);

    let r_in_tile = b.bind_i32(ev(cx.wave) * 2 + ev(cx.lane_g));
    let col = b.bind_i32(ev(n_tile) * 128 + ev(cx.lane_m) * 8);

    let qkv_st: Vec<_> = tr_tiles.into_iter().enumerate().map(|(mt, vals)| {
        let m_idx = b.bind_i32(ev(r_in_tile) + (mt as i32 * 32));
        let m_ok = b.cmp(CmpPred::Lt, CmpTy::I32, m_idx, cx.m_rows);
        let st_ok = cond_and(b, active, m_ok);
        let po0 = b.bind_i32(((ev(split) * bm + ev(m_idx)) * 1792 + ev(col)) * 4);
        let poff = sel_i32(b, st_ok, po0, OOB_OFF);
        let q0 = frag4_f32(b, vals[0], vals[1], vals[2], vals[3]);
        let q1 = frag4_f32(b, vals[4], vals[5], vals[6], vals[7]);
        (poff, q0, q1)
    }).collect();
    for (poff, q0, q1) in qkv_st {
        scr_store_c(b, r_part, Some(Opnd::Val(poff)), 0, q0, MemTy::B128);
        scr_store_c(b, r_part, Some(Opnd::Val(poff)), 16, q1, MemTy::B128);
    }

    if cx.kcluster {
        b.end_if();
    }

    // Switch from column owners to row owners once. Reduce K directly
    // into the registers used by dual RMSNorm, preserving the BF16 seam.
    emit_cluster_sync(b, cx, false);

    let r_qkw = b.buffer_desc(p_qkw, 1792 * 2);
    let r_qr_q = cx.scratch_desc(b, SCR_QR_FP8, MAX_BM * 1280);
    let r_qr_s = cx.scratch_desc(b, SCR_QR_SCALE, MAX_BM * 40);
    let r_cs = desc_rows_dyn(b, p_cs, cx.max_pos, 128);
    let r_pos = desc_rows_dyn(b, p_pos, cx.m_rows, 4);
    let r_swa = desc_rows_dyn(b, p_swa, cx.m_rows, 4);
    let r_win = desc_rows_dyn(b, p_win, cx.win_rows, 1024);

    let slot_n = cx.next_slot();
    let lds_base = cx.lds.base as i32;
    // Stripe consecutive rows across all 16 clusters for the QKV readback.
    let norm_row = b.bind_i32(ev(cx.wg_in_cluster) * 16 + ev(cx.cluster_id));
    let row_lt_bm = b.cmp(CmpPred::Lt, CmpTy::I32, norm_row, bm);
    let row_valid = b.cmp(CmpPred::Lt, CmpTy::I32, norm_row, cx.m_rows);
    let tid_lt224 = b.cmp(CmpPred::Lt, CmpTy::I32, cx.tid, 224); // `224 * 8 = 1792` cols in ONE pass!
    let ld_act = cond_and(b, row_valid, tid_lt224);
    let col_n = b.bind_i32(ev(cx.tid) * 8);
    let ks_base = b.bind_i32((ev(norm_row) * 1792 + ev(col_n)) * 4);
    let base_voff = sel_i32(b, ld_act, ks_base, OOB_BASE);
    let ks_loads: Vec<_> = (0..10i32).map(|ks| {
        let soff_bytes = ks * bm * 1792 * 4;
        let p0 = scr_load_soff(b, r_part, base_voff, soff_bytes, 0, MemTy::B128);
        let p1 = scr_load_soff(b, r_part, base_voff, soff_bytes, 16, MemTy::B128);
        (p0, p1)
    }).collect();
    let mut sum8: Option<[ValueId; 8]> = None;
    for (p0, p1) in ks_loads {
        let cur = [
            f32_lane(b, p0, 0), f32_lane(b, p0, 1), f32_lane(b, p0, 2), f32_lane(b, p0, 3),
            f32_lane(b, p1, 0), f32_lane(b, p1, 1), f32_lane(b, p1, 2), f32_lane(b, p1, 3),
        ];
        sum8 = Some(match sum8 {
            None => cur,
            Some(prev) => std::array::from_fn(|q| b.add_f32(prev[q], cur[q])),
        });
    }
    let x_pk_n = pack_bf16x8(b, &sum8.unwrap());
    let go_n0 = b.bind_i32(ev(col_n) * 2);
    let go_n = sel_i32(b, tid_lt224, go_n0, OOB_OFF);
    let g_pk_n = b.buffer_load_c(r_qkw, Some(Opnd::Val(go_n)), 0i32, 0, MemTy::B128, CachePolicy::NONE);

    let xf_n = bf16x8_to_f32(b, x_pk_n);
    let zf = b.c_f32(0.0);
    let mut sq = zf;
    for q in 0..8 {
        sq = b.let_(Op::FmaF32(Opnd::Val(xf_n[q]), Opnd::Val(xf_n[q]), Opnd::Val(sq)));
    }
    let sq_m = sel_f32(b, ld_act, sq, zf);
    let w_sum = group_allreduce_w(b, 32, 32, DppAluOp::AddF32, sq_m); // waves `0..4` = Q (`160` threads = `1280` cols), waves `5..6` = KV (`64` threads = `512` cols)!

    let is_l0 = b.cmp(CmpPred::Eq, CmpTy::I32, cx.lane, 0);
    let w_lt7 = b.cmp(CmpPred::Lt, CmpTy::I32, cx.wave, 7);
    let w_st = cond_and(b, is_l0, w_lt7);
    cx.lds.at(&slot_n).write(b, |b| {
        let la0 = b.bind_i32(lds_base + ev(cx.wave) * 4);
        let la = sel_i32(b, w_st, la0, lds_base + 128);
        let ws_i = b.bitcast_i32(w_sum);
        b.store_lds_b32(la, ws_i);
    });
    b.wait_lds(0);
    b.barrier();

    let (rstd_q, rstd_kv) = cx.lds.at(&slot_n).read(b, |b| {
        let c0 = b.c_i32(lds_base);
        let c16 = b.c_i32(lds_base + 16);
        let q0123 = b.load_lds_b128(c0);
        let q4_kv = b.load_lds_b128(c16);
        b.wait_lds(0);
        let q_l0 = f32_lane(b, q0123, 0);
        let q_l1 = f32_lane(b, q0123, 1);
        let q_l2 = f32_lane(b, q0123, 2);
        let q_l3 = f32_lane(b, q0123, 3);
        let q_l4 = f32_lane(b, q4_kv, 0);
        let kv_l0 = f32_lane(b, q4_kv, 1);
        let kv_l1 = f32_lane(b, q4_kv, 2);
        let mut sq_q = b.add_f32(q_l0, q_l1);
        sq_q = b.add_f32(sq_q, q_l2);
        sq_q = b.add_f32(sq_q, q_l3);
        sq_q = b.add_f32(sq_q, q_l4);
        let sq_kv = b.add_f32(kv_l0, kv_l1);
        let eps = b.c_f32(1e-20);
        let iq = b.c_f32(1.0 / 1280.0);
        let ik = b.c_f32(1.0 / 512.0);
        let mq = b.let_(Op::FmaF32(Opnd::Val(sq_q), Opnd::Val(iq), Opnd::Val(eps)));
        let mk = b.let_(Op::FmaF32(Opnd::Val(sq_kv), Opnd::Val(ik), Opnd::Val(eps)));
        (b.un(UnOp::RsqF32, mq), b.un(UnOp::RsqF32, mk))
    });

    let is_q = b.cmp(CmpPred::Lt, CmpTy::I32, cx.tid, 160);
    let rstd = sel_f32(b, is_q, rstd_q, rstd_kv);
    let gf_n = bf16x8_to_f32(b, g_pk_n);
    let mut yn = [zf; 8];
    for q in 0..8 {
        let t = b.mul_f32(xf_n[q], rstd);
        let yv = b.mul_f32(t, gf_n[q]);
        yn[q] = sel_f32(b, row_valid, yv, zf);
    }

    // Q: pad rows `m_rows..bm` with zero FP8 and scale `0x7f`.
    let (fwd_q, e8_q_raw) = block32_e8m0(b, &yn, MxDtype::Fp8E4m3, MxRoundMode::RoundUp);
    let q8 = b.cvt_scale_pk8_fp8_f32(&yn, fwd_q);
    let st_qr = cond_and(b, row_lt_bm, is_q);
    let qo0 = b.bind_i32(ev(norm_row) * 1280 + ev(col_n));
    let q_off = sel_i32(b, st_qr, qo0, OOB_OFF);
    scr_store_c(b, r_qr_q, Some(Opnd::Val(q_off)), 0, q8, MemTy::B64);

    let lane_m3 = b.bind_i32(ev(cx.lane) & 3);
    let is_g0 = b.cmp(CmpPred::Eq, CmpTy::I32, lane_m3, 0);
    let st_qs = cond_and(b, st_qr, is_g0);
    let e8_q = sel_i32(b, row_valid, e8_q_raw, 0x7fi32);
    let blk_q = b.bind_i32(ev(cx.tid).lshr(2));
    let so0 = b.bind_i32(ev(norm_row) * 40 + ev(blk_q));
    let s_off = sel_i32(b, st_qs, so0, OOB_OFF);
    scr_store_c(b, r_qr_s, Some(Opnd::Val(s_off)), 0, e8_q, MemTy::U8);

    // KV: apply GPT-J RoPE on columns 448..511 and write `win_kv[swa_slots[norm_row]]`.
    let ge160 = b.cmp(CmpPred::Ge, CmpTy::I32, cx.tid, 160);
    let is_kv_t = cond_and(b, ge160, tid_lt224);
    let kv_act = cond_and(b, row_valid, is_kv_t);
    let kv_any = b.any_lane(kv_act);
    b.begin_if(kv_any);
    {
        let kv_col = b.bind_i32((ev(cx.tid) - 160) * 8);
        let row4 = b.bind_i32(ev(norm_row) * 4);
        let pos_off = sel_i32(b, kv_act, row4, OOB_OFF);
        let pos = b.buffer_load_c(r_pos, Some(Opnd::Val(pos_off)), 0i32, 0, MemTy::B32, CachePolicy::NONE);
        let swa_slot = b.buffer_load_c(r_swa, Some(Opnd::Val(pos_off)), 0i32, 0, MemTy::B32, CachePolicy::NONE);
        let pos_c = b.bind_i32(ev(pos).max(0i32));
        let pos_b = b.bind_i32(ev(pos_c) * 128);
        let is_rope = b.cmp(CmpPred::Ge, CmpTy::I32, kv_col, 448);
        let rope_ok = cond_and(b, kv_act, is_rope);
        let pair_b = b.bind_i32(ev(kv_col) - 448);
        // Materialize this position once for every query head and inverse RoPE.
        let ca = b.bind_i32(ev(pos_b) + ev(pair_b));
        let ca = sel_i32(b, rope_ok, ca, OOB_OFF);
        let cos = b.buffer_load_c(r_cs, Some(ca.into()), 0i32, 0, MemTy::B64, CachePolicy::NONE);
        let sin = b.buffer_load_c(r_cs, Some(ca.into()), 0i32, 64, MemTy::B64, CachePolicy::NONE);
        let phase = b.frag_cat(&[cos.into(), sin.into()]);
        let table = cx.scratch_desc(b, SCR_ROPE, MAX_BM * 128);
        let addr = b.bind_i32(ev(norm_row) * 128 + ev(pair_b) * 2);
        let off = sel_i32(b, rope_ok, addr, OOB_OFF);
        scr_store_c(b, table, Some(off.into()), 0, phase, MemTy::B128);
        let kv_out = rotate_bf16(b, &yn, phase, rope_ok, false);

        let slot_ge0 = b.cmp(CmpPred::Ge, CmpTy::I32, swa_slot, 0);
        let slot_lt = b.cmp(CmpPred::Lt, CmpTy::I32, swa_slot, cx.win_rows);
        let swa_ok0 = cond_and(b, slot_ge0, slot_lt);
        let swa_ok = cond_and(b, kv_act, swa_ok0);
        let wo0 = b.bind_i32(ev(swa_slot) * 1024 + ev(kv_col) * 2);
        let w_off = sel_i32(b, swa_ok, wo0, OOB_OFF);
        win_store_c(b, r_win, Some(Opnd::Val(w_off)), 0, kv_out, MemTy::B128);
    }
    b.end_if();
    b.barrier();
}

// ==============================================================================================================================
// Stage 2: activation multicast to four projection WGs per head.
// ==============================================================================================================================

pub(crate) fn cluster_quad_mask(b: &mut FnBuilder, cx: &MonoCtx) -> ValueId {
    let quad = b.let_(Op::LshrI32(Opnd::Val(cx.wg_in_cluster), Opnd::I32(2)));
    quad_mask(b, quad)
}

fn quad_mask(b: &mut FnBuilder, quad: ValueId) -> ValueId {
    let sh = b.mul_i32(quad, Opnd::I32(4));
    let raw = b.let_(Op::ShlI32(Opnd::I32(0x000f), Opnd::Val(sh)));
    b.let_(Op::AndI32(Opnd::Val(raw), Opnd::I32(0xffff)))
}

pub fn emit_wq_b_rope(b: &mut FnBuilder, cx: &mut MonoCtx) {
    let p_w = b.let_(Op::KernargPtr { offset: KA_WQ_B_W });
    let p_s = b.let_(Op::KernargPtr { offset: KA_WQ_B_S });

    let r_w = b.buffer_desc(p_w, 32768 * 1280);
    let r_sw = b.buffer_desc(p_s, Weight::Wqb.scale_bytes(cx.prelude_mode));
    let q_base = if cx.joint_qy() { (Q_PAIR * PAIR_BYTES) as u32 } else { SCR_Q_ROPED };
    let r_q_out = cx.scratch_desc(b, q_base, cx.workspace.rows * 64 * 512 * 2);
    let table = cx.scratch_desc(b, SCR_ROPE, MAX_BM * 128);

    let mask_q = cluster_quad_mask(b, cx);
    let a_off_u = b.c_i32(SCR_QR_FP8 as i32);
    let sa_off_u = b.c_i32(SCR_QR_SCALE as i32);
    let z0 = b.c_i32(0);
    let active = b.cmp(CmpPred::Lt, CmpTy::I32, cx.wg, 256);

    let acc_frags = run_mxfp8_1m_bn128_w16(
        b,
        cx,
        active,
        GemmInput::Offsets(a_off_u, sa_off_u),
        1280,
        Some(mask_q),
        r_w,
        r_sw,
        cx.wg,
        10,
        z0,
        None,
        10,
        Some(19),
    );
    emit_stamp(b, cx, 20);

    let pairs = acc_frags.len().div_ceil(2);
    let r_in_tile = b.bind_i32(ev(cx.wave) * 2 + ev(cx.lane_g));
    let col_global = b.bind_i32(ev(cx.wg) * 128 + ev(cx.lane_m) * 8);
    let col_in_head = b.bind_i32(ev(col_global) & 511);
    let is_rope_col = b.cmp(CmpPred::Ge, CmpTy::I32, col_in_head, 448);
    let pair_b = b.bind_i32(ev(col_in_head) - 448);

    let mut phase_offs = Vec::with_capacity(pairs);
    for mt in 0..pairs {
        let row = b.bind_i32(ev(r_in_tile) + (mt as i32 * 32));
        let valid = b.cmp(CmpPred::Lt, CmpTy::I32, row, cx.m_rows);
        let rope = cond_and(b, valid, is_rope_col);
        let addr = b.bind_i32(ev(row) * 128 + ev(pair_b) * 2);
        let offset = sel_i32(b, rope, addr, OOB_OFF);
        phase_offs.push((row, valid, rope, offset));
    }
    let mut phases = Vec::with_capacity(pairs);
    for (row, valid, rope, offset) in phase_offs {
        let phase = scr_load_c(b, table, Some(offset.into()), 0, MemTy::B128);
        phases.push((row, valid, rope, phase));
    }

    let tr_tiles = transpose_acc_all_mt_w16(b, cx, &acc_frags);
    emit_stamp(b, cx, 21);

    // Each 16-head token fills one 16 KiB slot in the split multicast layout.
    let qy_phases = cx.joint_qy().then(|| {
        let aux = cx.joint_word(b, 4);
        b.bind_i32(ev(aux).lshr(3))
    });
    let h_grp_q = b.bind_i32(ev(col_global).lshr(13));
    let col_in_hg = b.bind_i32(ev(col_global) & 8191);
    let mut q_stores = Vec::with_capacity(pairs);
    for (vals, (m_idx, st_ok, rope, phase)) in tr_tiles.into_iter().zip(phases) {
        let q_pk = rotate_bf16(b, &vals, phase, rope, false);
        let qo0 = if let Some(p) = qy_phases {
            let u = b.let_i32(Q_PAIR + 128 * (ev(h_grp_q) & 1) + ev(m_idx));
            let base = aid::qy_slot(p, ev(h_grp_q).lshr(1), u);
            b.bind_i32(base - Q_PAIR * PAIR_BYTES + (ev(col_in_hg) << 1))
        } else {
            b.bind_i32(((ev(h_grp_q) * (cx.workspace.rows as i32) + ev(m_idx)) * 8192 + ev(col_in_hg)) * 2)
        };
        let q_off = sel_i32(b, st_ok, qo0, OOB_OFF);
        q_stores.push((q_off, q_pk));
    }
    for (q_off, q_pk) in q_stores {
        scr_store_c(b, r_q_out, Some(Opnd::Val(q_off)), 0, q_pk, MemTy::B128);
    }
    b.barrier();
}

// ==============================================================================================================================
// Stage 3: multicast Q to the four KV splits; choose a safe gather width per split.
// ==============================================================================================================================

pub fn emit_mla_h64_bf16(b: &mut FnBuilder, cx: &mut MonoCtx) {
    let p_kv = b.let_(Op::KernargPtr { offset: KA_KV_POOL });
    let p_idx_p = b.let_(Op::KernargPtr { offset: KA_KV_IDX_P });
    let p_win = b.let_(Op::KernargPtr { offset: KA_WIN_KV });
    let p_idx_w = b.let_(Op::KernargPtr { offset: KA_KV_IDX_W });

    let r_kv = desc_rows_dyn(b, p_kv, cx.kv_rows, 1024);
    let r_win = desc_rows_dyn(b, p_win, cx.win_rows, 1024);
    let r_ip = desc_rows_dyn(b, p_idx_p, cx.m_rows, 512 * 4);
    let r_iw = desc_rows_dyn(b, p_idx_w, cx.m_rows, 128 * 4);

    let bm = cx.cfg.bm as i32;
    // WO_A may overwrite its own half before the other half finishes MLA.
    // All BMs must use the same partition boundary as the next stage.
    let m_cap = cx.workspace.rows as i32;
    let m_og_cap = MAX_BM as i32;
    let rows_per_seq: i32 = if bm <= 16 { 1 } else if bm <= 96 { 6 } else { 8 };

    let cl_in_half_raw = b.let_(Op::AndI32(Opnd::Val(cx.cluster_id), Opnd::I32(7)));
    let cl_in_half_u = b.let_(Op::MinI32(Opnd::Val(cl_in_half_raw), Opnd::I32(7)));
    let wic_hi_raw = b.let_(Op::LshrI32(Opnd::Val(cx.wg_in_cluster), Opnd::I32(3)));
    let wic_hi_u = b.let_(Op::MinI32(Opnd::Val(wic_hi_raw), Opnd::I32(1)));
    let seq = b.bind_i32(ev(cl_in_half_u) * 2 + ev(wic_hi_u));
    let max_seqs = (bm + rows_per_seq - 1) / rows_per_seq;
    let seq_cl_u = b.bind_i32(ev(seq).max(0i32).min(max_seqs - 1));
    let m_base = b.bind_i32(ev(seq) * rows_per_seq);
    let m_base_cl_u = b.bind_i32(ev(seq_cl_u) * rows_per_seq);

    let half_raw = b.let_(Op::LshrI32(Opnd::Val(cx.cluster_id), Opnd::I32(3)));
    let half_u = b.let_(Op::MinI32(Opnd::Val(half_raw), Opnd::I32(1)));
    let hg_local_raw = b.let_(Op::LshrI32(Opnd::Val(cx.wg_in_cluster), Opnd::I32(2)));
    let hg_local_u = b.let_(Op::AndI32(Opnd::Val(hg_local_raw), Opnd::I32(1)));
    let hg_local_c = b.let_(Op::MinI32(Opnd::Val(hg_local_u), Opnd::I32(1)));
    let h_grp = b.bind_i32(ev(half_u) * 2 + ev(hg_local_c));
    let split_u = b.let_(Op::AndI32(Opnd::Val(cx.wg_in_cluster), Opnd::I32(3)));
    let split = split_u;
    let head_0 = b.bind_i32(ev(h_grp) * 16);

    let q_slot = b.bind_i32(ev(cx.wave).lshr(1));
    let half = b.bind_i32(ev(cx.wave) & 1);
    let q_slot_cl = b.bind_i32(ev(q_slot).min(rows_per_seq - 1));
    let q_tok = b.bind_i32(ev(m_base) + ev(q_slot));
    let q_slot_ok = b.cmp(CmpPred::Lt, CmpTy::I32, q_slot, rows_per_seq);
    let q_tok_ok = b.cmp(CmpPred::Lt, CmpTy::I32, q_tok, cx.m_rows);
    let wave_active = cond_and(b, q_slot_ok, q_tok_ok);

    let q_lds_base = cx.mla_q.base as i32;
    let kv_lds_base = cx.mla_kv.base as i32;
    let meta_lds_base = cx.mla_meta.base as i32;
    const META_STRIDE: i32 = 640;

    let qy_aux = cx.joint_qy().then(|| cx.joint_word(b, 4));
    let qy_phases = qy_aux.map(|aux| b.bind_i32(ev(aux).lshr(3)));
    // 1) Stage token-major `MLA_Q` via 4-WG Quad Cluster Multicast TDM overlapped with `kv_idx` metadata loads!
    b.cluster_barrier();
    let mask_q_mla = cluster_quad_mask(b, cx);
    let wave_u = b.read_first_lane(cx.wave);
    let wave_s = b.bind_i32(ev(wave_u) & 15);
    let producer = b.bind_cond(ev(wave_s).eq(0));
    let (q_rows, q_pieces) = if cx.joint_qy() { (16, 8) } else { (rows_per_seq * 16, 1) };
    let q_tile = TensorTile {
        data_size: 1,
        tensor_dim: [Opnd::I32(1024), Opnd::I32(q_rows)],
        stride0: Opnd::I32(1024),
        tile: [1024, q_rows as u16],
        pad: Some((256, 4)),
        wg_mask: 0,
    };
    let slot_q = SlotIdx::new(0, 0);
    b.begin_if(producer);
    cx.mla_q.at(&slot_q).write(b, |b| {
        let split_q = qy_phases.map(|p| (p, b.bind_i32(Q_PAIR + 128 * ev(hg_local_c) + ev(m_base_cl_u))));
        for r in 0..q_pieces {
            let src = if let Some((p, u)) = split_q {
                b.bind_i32(aid::qy_slot(p, ev(half_u), ev(u) + r))
            } else {
                b.bind_i32(SCR_Q_ROPED as i32 + (ev(h_grp) * m_cap + ev(m_base_cl_u)) * 16384)
            };
            let dst = q_lds_base + r * 16640;
            let (g0, g1) = b.tensor_desc_2d_m(
                &q_tile, cx.p_scratch.into(), src.into(), dst.into(), Some(mask_q_mla.into()),
            );
            b.tensor_load_to_lds(g0.into(), g1.into(), None, MONO_TDM_CPOL);
        }
    });
    b.end_if();

    let neg_inf = b.c_f32(-1.0e30);
    let zf = b.c_f32(0.0);
    let l2e = b.c_f32(std::f32::consts::LOG2_E);
    let sm_l2 = b.mul_f32(cx.sm_scale, l2e);
    let ml_base = if cx.joint_qy() { (ML_PAIR * PAIR_BYTES) as u32 } else { cx.workspace.ml };
    let r_ml = cx.scratch_desc(b, ml_base, 4 * cx.workspace.rows * 64 * 8);
    // Four FP32 PV splits fill both half-chip partitions up to `grouped`.
    let r_o = cx.partial_desc(b);
    let slot = SlotIdx::new(0, 0);
    let part_base = b.bind_i32(ev(split) * 160);
    let ord = b.bind_i32(ev(part_base) + ev(cx.tid));
    let used = b.cmp(CmpPred::Lt, CmpTy::I32, cx.tid, 160);
    let window = b.cmp(CmpPred::Ge, CmpTy::I32, ord, 512);
    let limit = sel_i32(b, window, cx.win_rows, cx.kv_rows);

    let mut idx_reqs = Vec::with_capacity(rows_per_seq as usize);
    for t in 0..rows_per_seq {
        let tok = b.bind_i32(ev(m_base) + t);
        let live = b.cmp(CmpPred::Lt, CmpTy::I32, tok, cx.m_rows);
        let ok = cond_and(b, live, used);
        let po = b.bind_i32((ev(tok) * 512 + ev(ord)) * 4);
        let wo = b.bind_i32((ev(tok) * 128 + ev(ord) - 512) * 4);
        let po = sel_i32(b, window, OOB_OFF, po);
        let wo = sel_i32(b, window, wo, OOB_OFF);
        let po = sel_i32(b, ok, po, OOB_OFF);
        let wo = sel_i32(b, ok, wo, OOB_OFF);
        idx_reqs.push((ok, po, wo));
    }
    let mut raw = Vec::with_capacity(rows_per_seq as usize);
    for (ok, po, wo) in idx_reqs {
        let ip = b.buffer_load_c(r_ip, Some(Opnd::Val(po)), 0i32, 0, MemTy::B32, CachePolicy::NONE);
        let iw = b.buffer_load_c(r_iw, Some(Opnd::Val(wo)), 0i32, 0, MemTy::B32, CachePolicy::NONE);
        raw.push((ok, ip, iw));
    }

    // Each lane builds a tree of matching indices at its key ordinal.
    // A masked entry contributes no constraint; its row mask remains separate.
    let mut indices = Vec::with_capacity(rows_per_seq as usize);
    for (ok, ip, iw) in raw {
        let id = sel_i32(b, window, iw, ip);
        let within = b.cmp(CmpPred::Lt, CmpTy::I32, id, limit);
        let id = sel_i32(b, within, id, -1i32);
        let id = sel_i32(b, ok, id, -1i32);
        indices.push(id);
    }
    // Tables 0..7 hold rows, 8..11 pairs, 12..13 quads and 14 the full group.
    // Each conflict bit is reduced across the whole workgroup before use.
    let mut entries: Vec<_> = indices.iter().copied().enumerate().collect();
    let mut conflicts = b.c_i32(0);
    let mut level = indices;
    let widths: &[usize] = match rows_per_seq {
        8 => &[2, 4, 8],
        6 => &[2, 6],
        1 => &[],
        _ => unreachable!(),
    };
    for &width in widths {
        let fan_in = level.len() / (rows_per_seq as usize / width);
        let mut mismatch = b.c_i32(0);
        let mut next = Vec::new();
        for group in level.chunks_exact(fan_in) {
            let mut union = group[0];
            for &id in &group[1..] {
                let seen = b.cmp(CmpPred::Ge, CmpTy::I32, union, 0);
                let valid = b.cmp(CmpPred::Ge, CmpTy::I32, id, 0);
                let both = cond_and(b, seen, valid);
                let diff = b.bind_i32(ev(id) ^ ev(union));
                let diff = sel_i32(b, both, diff, 0i32);
                mismatch = b.bind_i32(ev(mismatch) | ev(diff));
                union = sel_i32(b, valid, id, union);
            }
            let base = match width { 2 => 8, 4 => 12, _ => 14 };
            entries.push((base + next.len(), union));
            next.push(union);
        }
        let bad = b.cmp(CmpPred::Ne, CmpTy::I32, mismatch, 0);
        let bad = sel_f32(b, bad, Opnd::F32(1.0), zf);
        let bad = group_allreduce_w(b, 32, 32, DppAluOp::MaxF32, bad);
        let bad = b.cmp(CmpPred::Gt, CmpTy::F32, bad, 0.5f32);
        let bit = sel_i32(b, bad, if width == 6 { 8 } else { width as i32 }, 0i32);
        conflicts = b.bind_i32(ev(conflicts) | ev(bit));
        level = next;
    }
    // The KV publication barrier retires these flag reads before the softmax exchange.
    let flags_base = cx.mla_exchange.base as i32;
    let flags_slot = SlotIdx::new(0, 2);
    let writer = b.bind_cond(ev(wave_s).lt(5));
    b.begin_if(writer);
    cx.mla_meta.at(&slot).write(b, |b| {
        let col_meta = b.bind_i32(meta_lds_base + (ev(cx.tid) & 511).min(159) * 4);
        for (tbl, val) in entries {
            store_lds_b32_off(b, col_meta, tbl as i32 * META_STRIDE, val);
        }
    });
    cx.mla_exchange.at(&flags_slot).write(b, |b| {
        let a = b.bind_i32(flags_base + ev(cx.tid) * 4);
        b.store_lds_b32(a, conflicts);
    });
    b.end_if();
    b.wait_tensor(0);
    b.wait_lds(0);
    b.barrier();
    emit_stamp(b, cx, 22);

    let flag = cx.mla_exchange.at(&flags_slot).read(b, |b| {
        let flags: Vec<_> = (0..5).map(|w| {
            let a = b.c_i32(flags_base + w * 128);
            b.load_lds_b32(a)
        }).collect();
        b.wait_lds(0);
        flags.into_iter().reduce(|x, y| b.bind_i32(ev(x) | ev(y))).unwrap()
    });
    let flag_u = b.read_first_lane(flag);
    let pair = b.bind_cond((ev(flag_u) & 2).eq(0));
    let quad = b.bind_cond((ev(flag_u) & 6).eq(0));
    let share_all = b.bind_cond(ev(flag_u).eq(0));
    let mut passes = b.c_i32(rows_per_seq);
    let mut table_base = b.c_i32(0);
    if rows_per_seq > 1 {
        passes = sel_i32(b, pair, rows_per_seq / 2, passes);
        table_base = sel_i32(b, pair, 8i32, table_base);
        if rows_per_seq == 8 {
            passes = sel_i32(b, quad, 2i32, passes);
            table_base = sel_i32(b, quad, 12i32, table_base);
        }
        passes = sel_i32(b, share_all, 1i32, passes);
        table_base = sel_i32(b, share_all, 14i32, table_base);
    }

    let is_split3_u = b.let_(Op::CmpGeI32(Opnd::Val(split_u), Opnd::I32(3)));
    let r_tail = b.select_uniform_rsrc(is_split3_u, r_win, r_kv);

    let p7 = qy_phases.map(|p| b.bind_i32(ev(p).lshr(4) & 1));
    let pv_layout = if let Some(word) = cx.arena_phases(b) {
        Some(aid::PvLayout::arena(word, h_grp, seq, |e| b.let_i32(e)))
    } else {
        cx.pv_hi.then(|| aid::PvLayout::load(b, h_grp, seq))
    };
    let pv_split = pv_layout.as_ref().map(|p| (p, b.bind_i32(p.split(ev(split)))));
    let pass_var = b.begin_loop(&[(DType::I32, Opnd::I32(0))])[0];
    let pass = b.let_(Op::AddI32(Opnd::Var(pass_var), Opnd::I32(0)));
    let table = b.bind_i32((ev(table_base) + ev(pass)).max(0i32).min(14));

    let ids = cx.mla_meta.at(&slot).read(b, |b| {
        let base = b.bind_i32(meta_lds_base + ev(table) * META_STRIDE + ev(cx.wave) * 4);
        let ids: Vec<_> = (0..10).map(|i| {
            let a = lds_addr_off(b, base, i * 64);
            b.load_lds_b32(a)
        }).collect();
        b.wait_lds(0);
        ids
    });
    // Four stripes per base keep both stores within the 16-bit DS offset.
    const KV_STRIPE: i32 = 16 * 1040;
    let dst_row = b.bind_i32(ev(cx.wave) * 1040);
    let dst_col = b.bind_i32(ev(cx.lane) * 16);
    let dst_wave_base = [0, 4, 8].map(|i| {
        b.bind_i32((kv_lds_base + i * KV_STRIPE) + ev(dst_row) + ev(dst_col))
    });
    // Issue all 20 KV loads before the first dependent LDS store.
    let mut reqs = Vec::with_capacity(10);
    for i in 0..10usize {
        let id = b.bitcast_i32(ids[i]);
        let valid = b.cmp(CmpPred::Ge, CmpTy::I32, id, 0);
        let off0 = b.bind_i32(ev(id) * 1024 + ev(dst_col));
        let off = sel_i32(b, valid, off0, OOB_OFF);
        let (rsrc, pol) = if i < 2 { (r_kv, CachePolicy::NONE) } else { (r_tail, RW_DEV) };
        let wr_base = dst_wave_base[i / 4];
        let local_off = (i % 4) as i32 * KV_STRIPE;
        reqs.push((wr_base, local_off, rsrc, off, pol));
    }
    let mut loaded = Vec::with_capacity(10);
    for (wr_base, local_off, rsrc, off, pol) in reqs {
        let v0 = b.buffer_load_c(rsrc, Some(Opnd::Val(off)), 0i32, 0, MemTy::B128, pol);
        let v1 = b.buffer_load_c(rsrc, Some(Opnd::Val(off)), 0i32, 512, MemTy::B128, pol);
        loaded.push((wr_base, local_off, v0, v1));
    }
    cx.mla_kv.at(&slot).write(b, |b| {
        for (wr_base, local_off, v0, v1) in loaded {
            store_lds_b128_off(b, wr_base, local_off, v0);
            store_lds_b128_off(b, wr_base, local_off + 512, v1);
        }
    });
    b.wait_lds(0);
    b.barrier();

    let qaddr = b.bind_i32(q_lds_base + (ev(q_slot_cl) * 16 + ev(cx.lane_m)) * 1040 + ev(cx.lane_g) * 32);
    // lds_addr flattens trailing constant adds. Keep the 64-row shift inside the dynamic base.
    let k_row = b.bind_i32((ev(half) * 80 + ev(cx.lane_m)) * 1040);
    let k_col = b.bind_i32(ev(cx.lane_g) * 32);
    let kaddr = b.bind_i32(kv_lds_base + ev(k_row) + ev(k_col));
    let kaddr_hi = b.bind_i32((kv_lds_base + 4 * 16 * 1040) + ev(k_row) + ev(k_col));
    let mut dots = [None; 5];
    for d in 0..16 {
        let q = cx.mla_q.at(&slot_q).read(b, |b| {
            let a = load_lds_b128_off(b, qaddr, d * 64);
            let c = load_lds_b128_off(b, qaddr, d * 64 + 16);
            b.frag_cat(&[Opnd::Val(a), Opnd::Val(c)])
        });
        let ks: [ValueId; 5] = cx.mla_kv.at(&slot).read(b, |b| std::array::from_fn(|j| {
            let (base, off) = if j < 4 { (kaddr, d * 64 + j as i32 * 16 * 1040) } else { (kaddr_hi, d * 64) };
            let a = load_lds_b128_off(b, base, off);
            let c = load_lds_b128_off(b, base, off + 16);
            b.frag_cat(&[Opnd::Val(a), Opnd::Val(c)])
        }));
        for (dot, k) in dots.iter_mut().zip(ks) {
            *dot = Some(Opnd::Val(b.wmma(WmmaKind::Bf16_16x16x32, k, q, *dot)));
        }
    }
    let masks = cx.mla_meta.at(&slot).read(b, |b| {
        let a = b.bind_i32(meta_lds_base + ev(q_slot_cl) * META_STRIDE + ev(half) * 320 + ev(cx.lane_g) * 32);
        let vals: Vec<_> = (0..10).map(|j| load_lds_b128_off(b, a, j / 2 * 64 + j % 2 * 16)).collect();
        b.wait_lds(0);
        vals
    });
    let scores: [ValueId; 40] = std::array::from_fn(|j| {
        let bits = b.frag_slice(dots[j / 8].unwrap(), (j % 8) as u8, 1);
        let x = b.bitcast_f32(bits);
        let score = b.mul_f32(x, sm_l2);
        let id = b.frag_slice(masks[j / 4], (j % 4) as u8, 1);
        let valid = b.cmp(CmpPred::Ge, CmpTy::I32, id, 0);
        sel_f32(b, valid, score, neg_inf)
    });
    let exchange = |b: &mut FnBuilder, v: ValueId, generation: i32| {
        let idx = SlotIdx::new(0, generation);
        let base = cx.mla_exchange.base as i32;
        cx.mla_exchange.at(&idx).write(b, |b| {
            let a = b.bind_i32(base + ev(cx.tid) * 4);
            let bits = b.bitcast_i32(v);
            b.store_lds_b32(a, bits);
        });
        b.wait_lds(0);
        b.barrier();
        let bits = cx.mla_exchange.at(&idx).read(b, |b| {
            let a = b.bind_i32(base + ((ev(cx.tid) ^ 32) & 511) * 4);
            let bits = b.load_lds_b32(a);
            b.wait_lds(0);
            bits
        });
        b.barrier();
        b.bitcast_f32(bits)
    };
    let mx = scores.into_iter().reduce(|x, y| b.max_f32(x, y)).unwrap();
    let other = swap_lane16_f32(b, cx, mx);
    let mx = b.max_f32(mx, other);
    let peer = exchange(b, mx, 0);
    let mx = b.max_f32(mx, peer);
    let mut sums = [zf; 8];
    let mut packed = Vec::new();
    for row in scores.chunks_exact(8) {
        let p: [ValueId; 8] = std::array::from_fn(|j| {
            let dx = b.sub_f32(row[j], mx);
            let px = b.exp2_f32(dx);
            let valid = b.cmp(CmpPred::Gt, CmpTy::F32, row[j], -1.0e29f32);
            let px = sel_f32(b, valid, px, zf);
            sums[j] = b.add_f32(sums[j], px);
            px
        });
        packed.push(pack_bf16x8(b, &p));
    }
    let sum_half = sums.into_iter().reduce(|x, y| b.add_f32(x, y)).unwrap();
    let other_s = swap_lane16_f32(b, cx, sum_half);
    let sum_half = b.add_f32(sum_half, other_s);

    // Fuse `MLA_EXCHANGE` (gen 1) write with `MLA_P` write across a SINGLE workgroup barrier (eliminates 2 barriers)!
    let idx_ex1 = SlotIdx::new(0, 1);
    let ex_base = cx.mla_exchange.base as i32;
    cx.mla_exchange.at(&idx_ex1).write(b, |b| {
        let a = b.bind_i32(ex_base + ev(cx.tid) * 4);
        let bits = b.bitcast_i32(sum_half);
        b.store_lds_b32(a, bits);
    });
    let pbase = cx.mla_p.base as i32;
    let windowed_p = bm > 96;
    if !windowed_p {
        cx.mla_p.at(&slot).write(b, |b| {
            let p_wave_base = b.bind_i32(pbase + ev(cx.wave) * 2560 + ev(cx.lane) * 16);
            for (j, &p) in (0..).zip(&packed) {
                store_lds_b128_off(b, p_wave_base, j * 512, p);
            }
        });
    }
    b.wait_lds(0);
    b.barrier();

    let peer_bits = cx.mla_exchange.at(&idx_ex1).read(b, |b| {
        let a = b.bind_i32(ex_base + ((ev(cx.tid) ^ 32) & 511) * 4);
        let bits = b.load_lds_b32(a);
        b.wait_lds(0);
        bits
    });
    let peer_f = b.bitcast_f32(peer_bits);
    let sum = b.add_f32(sum_half, peer_f);

    let first = b.cmp(CmpPred::Eq, CmpTy::I32, half, 0);
    let low = b.cmp(CmpPred::Eq, CmpTy::I32, cx.lane_g, 0);
    let writer = cond_and(b, first, low);
    let active = cond_and(b, writer, wave_active);
    let q_pair = b.bind_i32(ev(q_slot).lshr(1));
    let mut q_target = sel_i32(b, pair, q_pair, q_slot);
    if rows_per_seq == 8 {
        let q_quad = b.bind_i32(ev(q_slot).lshr(2));
        q_target = sel_i32(b, quad, q_quad, q_target);
    }
    let mine_sub = b.cmp(CmpPred::Eq, CmpTy::I32, pass, q_target);
    let emit = cond_or(b, share_all, mine_sub);
    let emit = cond_and(b, active, emit);
    let mlo = if let Some(p7) = p7 {
        let head = (ev(head_0) + ev(cx.lane_m)) & 31;
        let x = b.bind_i32(((ev(split) * 128 + ev(q_tok)) * 32 + head) * 8);
        b.bind_i32(aid::ml_off(p7, half_u, x))
    } else {
        b.bind_i32(((ev(split) * m_cap + ev(q_tok)) * 64 + ev(head_0) + ev(cx.lane_m)) * 8)
    };
    let mlo = sel_i32(b, emit, mlo, OOB_OFF);
    let mx_i = b.bitcast_i32(mx);
    let sum_i = b.bitcast_i32(sum);
    let ml = b.frag2(mx_i, sum_i);
    scr_store_se(b, r_ml, Some(Opnd::Val(mlo)), 0, ml, MemTy::B64);

    let vl = b.bind_i32((ev(cx.lane_g) * 8 + (ev(cx.lane) & 7)) * 1040 + (ev(cx.lane) & 8) * 2);
    // As for K, keep each 64-row window's base out of the DS immediate chain.
    let v_col = b.bind_i32(ev(cx.wave) * 64);
    let va = b.bind_i32(kv_lds_base + ev(vl) + ev(v_col));
    let va_mid = b.bind_i32((kv_lds_base + 2 * 32 * 1040) + ev(vl) + ev(v_col));
    let va_top = b.bind_i32((kv_lds_base + 4 * 32 * 1040) + ev(vl) + ev(v_col));
    let pa = b.bind_i32(pbase + ev(cx.lane) * 16);

    // Keep the lane term out of the QK live set. Both j chunks share chunk bit 5.
    let pv_store = pv_split.map(|(p, base)| {
        let chunk = ev(cx.wave) * 4 + ev(cx.lane_g);
        (p, b.bind_i32(ev(base) + p.lane(chunk, cx.lane_m)))
    });

    // For eight-row groups iterate over only the active pass's token pairs.
    // Every wave sees the same flags. Finish the LDS reads before reusing P.
    let window = if windowed_p {
        let narrow = sel_i32(b, pair, 2i32, 1i32);
        let width = sel_i32(b, quad, 4i32, narrow);
        let width = sel_i32(b, share_all, 8i32, width);
        let start = b.bind_i32(ev(pass) * ev(width));
        let end = b.bind_i32(ev(start) + ev(width));
        let var = b.begin_loop(&[(DType::I32, Opnd::Val(start))])[0];
        let row = b.add_i32(Opnd::Var(var), 0i32);
        Some((var, row, end))
    } else {
        None
    };
    let pv_rows = if windowed_p { 2 } else { rows_per_seq };
    for (b_idx, start) in (0..pv_rows).step_by(3).enumerate() {
        let stop = (start + 3).min(pv_rows);
        let p_slot = if windowed_p { SlotIdx::new(0, b_idx as i32) } else { SlotIdx::new(0, 0) };
        if let Some((_, row, _)) = window {
            // Rotate whole wave pairs: slots 0..3 publish two tokens. Each
            // of the other 12 waves writes its own unconsumed 512-byte stripe.
            let owner = b.bind_i32((ev(cx.wave) - ev(row) * 2) & 15);
            let in_win = b.cmp(CmpPred::Lt, CmpTy::I32, owner, 4);
            let rel_w = b.bind_i32(ev(owner).min(3));
            let idle = b.bind_i32((ev(owner) - 4).max(0i32).min(11));
            let dummy_a = b.bind_i32(pbase + 10240 + ev(idle) * 512 + ev(cx.lane) * 16);
            cx.mla_p.at(&p_slot).write(b, |b| {
                let p_addrs: Vec<_> = (0..5i32).map(|j| {
                    let a0 = b.bind_i32(pbase + (ev(rel_w) * 5 + j) * 512 + ev(cx.lane) * 16);
                    sel_i32(b, in_win, a0, dummy_a)
                }).collect();
                for (a, &p) in p_addrs.into_iter().zip(&packed) {
                    b.store_lds_b128(a, p);
                }
            });
            b.wait_lds(0);
            b.barrier();
        }

        let mut acc = vec![[None; 2]; (stop - start) as usize];
        for k in 0..5 {
            let vbase = [va, va_mid, va_top][(k / 2) as usize];
            let vs: [ValueId; 2] = cx.mla_kv.at(&slot).read(b, |b| std::array::from_fn(|j| {
                let imm = (k % 2) * 32 * 1040 + j as i32 * 32;
                let a = lds_addr_off(b, vbase, imm);
                let c = lds_addr_off(b, vbase, imm + 16 * 1040);
                let lo = b.load_lds_tr16_b128(a);
                let hi = b.load_lds_tr16_b128(c);
                b.frag_cat(&[Opnd::Val(lo), Opnd::Val(hi)])
            }));
            let ps = cx.mla_p.at(&p_slot).read(b, |b| {
                let res: Vec<_> = (start..stop).map(|t| {
                    let p_tok = if windowed_p { t - start } else { t };
                    let off = p_tok * 5120 + k * 1024;
                    let lo = load_lds_b128_off(b, pa, off);
                    let hi = load_lds_b128_off(b, pa, off + 512);
                    b.frag_cat(&[Opnd::Val(lo), Opnd::Val(hi)])
                }).collect();
                if windowed_p && k == 4 {
                    b.wait_lds(0);
                }
                res
            });
            for (pair, p) in acc.iter_mut().zip(ps) {
                for (a, v) in pair.iter_mut().zip(vs) {
                    *a = Some(b.wmma(WmmaKind::Bf16_16x16x32, v, p, a.map(Opnd::Val)));
                }
            }
        }
        if !windowed_p && stop == rows_per_seq {
            b.wait_lds(0);
        } else if windowed_p {
            b.wait_lds(0);
            b.barrier();
        }
        let mut pv_stores = Vec::with_capacity(6);
        for (t, pv_pair) in acc.into_iter().enumerate() {
            let t = t as i32 + start;
            let (m, mine) = if let Some((_, row, end)) = window {
                let tok = b.bind_i32(ev(row) + t);
                (b.bind_i32(ev(m_base) + ev(tok)), b.cmp(CmpPred::Lt, CmpTy::I32, tok, end))
            } else {
                let target = sel_i32(b, pair, t / 2, t);
                let mine = b.cmp(CmpPred::Eq, CmpTy::I32, pass, target);
                (b.bind_i32(ev(m_base) + t), cond_or(b, share_all, mine))
            };
            let valid = b.cmp(CmpPred::Lt, CmpTy::I32, m, cx.m_rows);
            let emit = cond_and(b, valid, mine);
            let pv_row = pv_store.map(|(p, base)| b.bind_i32(ev(base) ^ p.row(m, None)));
            for (j, a) in pv_pair.into_iter().enumerate() {
                let off0 = if let Some(base) = pv_row {
                    if j == 0 { base } else { b.bind_i32(ev(base) + 1024) }
                } else {
                    let chunk = b.bind_i32(ev(cx.wave) * 4 + j as i32 * 2 + ev(cx.lane_g));
                    b.bind_i32((((ev(h_grp) * (4 * m_cap) + ev(split) * m_cap + ev(m)) * 64 + ev(chunk)) * 16 + ev(cx.lane_m)) * 32)
                };
                let off = sel_i32(b, emit, off0, OOB_OFF);
                let av = Opnd::Val(a.unwrap());
                let lo = b.frag_slice(av, 0, 4);
                let hi = b.frag_slice(av, 4, 4);
                pv_stores.push((off, lo, hi));
            }
        }
        for (off, lo, hi) in pv_stores {
            scr_store_se(b, r_o, Some(Opnd::Val(off)), 0, lo, MemTy::B128);
            scr_store_se(b, r_o, Some(Opnd::Val(off)), 16, hi, MemTy::B128);
        }
    }
    if let Some((var, row, end)) = window {
        let next = b.bind_i32(ev(row) + 2);
        let done = b.cmp(CmpPred::Ge, CmpTy::I32, next, end);
        b.break_if(done);
        b.set_var(var, next);
        b.end_loop();
    } else {
        b.barrier();
    }
    let next = b.bind_i32(ev(pass) + 1);
    let done = b.cmp(CmpPred::Ge, CmpTy::I32, next, passes);
    b.break_if(done);
    b.set_var(pass_var, next);
    b.end_loop();
    b.fence_release_lite();
    b.barrier();
    b.cluster_barrier();
    b.fence_acquire_lite();
    emit_stamp(b, cx, 23);

    let p_sink = b.let_(Op::KernargPtr { offset: KA_ATTN_SINK });
    let r_sink = b.buffer_desc(p_sink, 64 * 4);
    let table = cx.scratch_desc(b, SCR_ROPE, MAX_BM * 128);
    let r_og_q = cx.scratch_desc(b, cx.workspace.grouped, 8 * MAX_BM * 4096);
    let r_og_s = cx.scratch_desc(b, cx.workspace.scales, 8 * MAX_BM * 128);

    // Phase 3c.1: Each wave reads 1024 contiguous bytes of FP32 from
    // `SCR_MLA_O` per split: two adjacent d8 chunks across 16 heads.
    let tok_sub = b.bind_i32(ev(cx.wave).lshr(3));
    let w_in_tok = b.bind_i32(ev(cx.wave) & 7);
    let hd_rd = cx.lane_m;
    let d8_loc_rd = b.bind_i32(ev(w_in_tok) * 2 + ev(cx.lane_g));
    let head_rd = b.bind_i32(ev(head_0) + ev(hd_rd));
    let d8_rd = b.bind_i32(ev(split) * 16 + ev(d8_loc_rd));
    let col_in_head_rd = b.bind_i32(ev(d8_rd) * 8);
    let pair_b_rd = b.bind_i32(ev(col_in_head_rd) - 448);
    let rope_rd = b.cmp(CmpPred::Ge, CmpTy::I32, col_in_head_rd, 448);
    let so_rd = b.bind_i32(ev(head_rd) * 4);
    let sink_raw = b.buffer_load_c(r_sink, Some(Opnd::Val(so_rd)), 0i32, 0, MemTy::B32, CachePolicy::NONE);
    let sink_f = b.bitcast_f32(sink_raw);
    let sink = b.mul_f32(sink_f, l2e);

    // Phase 3c.2: Post-corner-turn coordinates (`lane & 3 = 0..3` spans 4 consecutive `d8` chunks = 32 dims of `hd_q` for `block32_e8m0`).
    let hd_q = b.bind_i32(ev(cx.tid).lshr(4) & 15);
    let d8_loc_q = b.bind_i32(ev(cx.tid) & 15);
    let head_q = b.bind_i32(ev(head_0) + ev(hd_q));
    let d8_q = b.bind_i32(ev(split) * 16 + ev(d8_loc_q));
    let col_in_head_q = b.bind_i32(ev(d8_q) * 8);
    let group_q = b.bind_i32(ev(head_q).lshr(3));
    let grp_col_q = b.bind_i32((ev(head_q) & 7) * 512 + ev(col_in_head_q));
    let blk_g_q = b.bind_i32(ev(grp_col_q).lshr(5));
    let sc_lane = b.bind_i32(ev(cx.lane) & 3);
    let is_c0 = b.cmp(CmpPred::Eq, CmpTy::I32, sc_lane, 0);
    let lds_ct_base = cx.lds.base as i32;

    // BM128: m_base = seq*8, so all eight rows share the same A granule
    // and SA granule. Fold the wave's token parity into the first pair once.
    let grouped_phases = if cx.joint_slot_off.is_some() {
        let aux = qy_aux.unwrap_or_else(|| cx.joint_word(b, 4));
        Some(b.bind_i32((ev(aux) & 7) << 17))
    } else {
        cx.woa_phases
    };
    let placed_bases = grouped_phases.map(|p| {
        let gk = ev(group_q) * 4 + ev(grp_col_q).lshr(10);
        let a = b.bind_i32((gk * m_og_cap + ev(m_base)) * 1024);
        let sa = b.bind_i32((ev(group_q) * m_og_cap + ev(m_base)) * 128);
        let a = aid::activation(b, p, a, 8 * 1024);
        let sa = aid::scale(b, p, sa, 8 * 128);
        let a = b.bind_i32(ev(a) + (ev(grp_col_q) & 1023) + ev(tok_sub) * 1024);
        let sa = b.bind_i32(ev(sa) + ev(blk_g_q) + ev(tok_sub) * 128);
        (a, sa)
    });
    // The reader's split selects columns in d8_rd, not the producer's phase.
    let pv_read = pv_layout.as_ref().map(|p| {
        let lane = b.bind_i32(p.lane(ev(d8_rd), hd_rd));
        let bases = [0, 1, 2, 3].map(|s| b.bind_i32(p.split(I32::c(s))));
        (p, lane, bases)
    });
    let total_rp = (rows_per_seq + 1) / 2;
    // One pair already uses all 512 threads. Retire its four splits before loading the next pair.
    const RP_BATCH: usize = 1;
    for rp_base in (0..total_rp).step_by(RP_BATCH) {
        let rp_end = (rp_base + RP_BATCH as i32).min(total_rp);
        let chunk_rp = (rp_end - rp_base) as usize;
        let mut batch_meta = Vec::with_capacity(chunk_rp);
        let mut split_offs = Vec::with_capacity(chunk_rp);
        for rp in rp_base..rp_end {
            let token = b.bind_i32(ev(tok_sub) + rp * 2);
            let m_out = b.bind_i32(ev(m_base) + ev(token));
            let owned = b.cmp(CmpPred::Lt, CmpTy::I32, token, rows_per_seq);
            let padded = b.cmp(CmpPred::Lt, CmpTy::I32, m_out, bm);
            let m_in_bm = cond_and(b, owned, padded);
            let valid = b.cmp(CmpPred::Lt, CmpTy::I32, m_out, cx.m_rows);
            let m_valid = cond_and(b, m_in_bm, valid);
            let rope_ok = cond_and(b, m_valid, rope_rd);
            let pv_row = pv_read.map(|(p, lane, bases)| (b.bind_i32(p.row(m_out, Some(rp)) + ev(lane)), bases));
            let s_offs: [(ValueId, ValueId); 4] = std::array::from_fn(|s_idx| {
                let row = b.bind_i32(ev(m_out) + (s_idx as i32) * m_cap);
                let mlo = if let Some(p7) = p7 {
                    let x = b.bind_i32((ev(row) * 32 + (ev(head_rd) & 31)) * 8);
                    b.bind_i32(aid::ml_off(p7, half_u, x))
                } else {
                    b.bind_i32((ev(row) * 64 + ev(head_rd)) * 8)
                };
                let mlo = sel_i32(b, m_valid, mlo, OOB_OFF);
                let off = if let Some((row_lane, bases)) = pv_row {
                    b.bind_i32(ev(bases[s_idx]) ^ ev(row_lane))
                } else {
                    b.bind_i32((((ev(h_grp) * (4 * m_cap) + ev(row)) * 64 + ev(d8_rd)) * 16 + ev(hd_rd)) * 32)
                };
                let off = sel_i32(b, m_valid, off, OOB_OFF);
                (mlo, off)
            });
            batch_meta.push((m_out, m_in_bm, m_valid, rope_ok));
            split_offs.push(s_offs);
        }

        let mut all_parts = Vec::with_capacity(chunk_rp);
        for s_offs in split_offs {
            let parts: Vec<_> = s_offs
                .into_iter()
                .map(|(mlo, off)| (
                    scr_load_se(b, r_ml, Some(Opnd::Val(mlo)), 0, MemTy::B64),
                    scr_load_se(b, r_o, Some(Opnd::Val(off)), 0, MemTy::B128),
                    scr_load_se(b, r_o, Some(Opnd::Val(off)), 16, MemTy::B128),
                ))
                .collect();
            all_parts.push(parts);
        }

        let mut combined = Vec::with_capacity(chunk_rp);
        for ((m_out, m_in_bm, m_valid, rope_ok), parts) in batch_meta.into_iter().zip(all_parts) {
            let mut mx = sink;
            let mut stats = Vec::with_capacity(4);
            for (ml, lo, hi) in parts {
                let m = f32_lane(b, ml, 0);
                let l = f32_lane(b, ml, 1);
                mx = b.max_f32(mx, m);
                stats.push((m, l, lo, hi));
            }
            let delta0 = b.sub_f32(sink, mx);
            let mut denom = b.exp2_f32(delta0);
            let mut out = [zf; 8];
            for (m, l, lo, hi) in stats {
                let delta = b.sub_f32(m, mx);
                let w = b.exp2_f32(delta);
                denom = b.let_(Op::FmaF32(l.into(), w.into(), denom.into()));
                for (j, acc) in out.iter_mut().enumerate() {
                    let v = f32_lane(b, if j < 4 { lo } else { hi }, (j % 4) as u8);
                    *acc = b.let_(Op::FmaF32(v.into(), w.into(), (*acc).into()));
                }
            }
            let inv = b.rcp_f32(denom);
            let o_norm: [ValueId; 8] = out.map(|x| {
                let v = b.mul_f32(x, inv);
                sel_f32(b, m_valid, v, zf)
            });
            let r_addr = b.bind_i32(ev(m_out) * 128 + ev(pair_b_rd) * 2);
            let r_off = sel_i32(b, rope_ok, r_addr, OOB_OFF);
            combined.push((m_out, m_in_bm, m_valid, rope_ok, r_off, o_norm));
        }

        let phases: Vec<_> = combined.iter().map(|&(_, _, _, _, r_off, _)| {
            scr_load_c(b, table, Some(r_off.into()), 0, MemTy::B128)
        }).collect();

        let ct_slot = cx.next_slot();
        let mut meta_q = Vec::with_capacity(chunk_rp);
        cx.lds.at(&ct_slot).write(b, |b| {
            let mut wrs = Vec::with_capacity(chunk_rp);
            for (sub_i, ((m_out, m_in_bm, m_valid, rope_ok, _, o_norm), phase)) in combined.into_iter().zip(phases).enumerate() {
                let inv_bf16 = rotate_bf16(b, &o_norm, phase, rope_ok, true);
                let wr_a = b.bind_i32(lds_ct_base + (((sub_i as i32 * 2 + ev(tok_sub)) * 16 + ev(hd_rd)) * 17 + ev(d8_loc_rd)) * 16);
                wrs.push((wr_a, inv_bf16));
                meta_q.push((m_out, m_in_bm, m_valid));
            }
            for (wr_a, inv_bf16) in wrs {
                b.store_lds_b128(wr_a, inv_bf16);
            }
        });
        b.wait_lds(0);
        b.barrier();

        let q_frags: Vec<ValueId> = cx.lds.at(&ct_slot).read(b, |b| {
            let rds: Vec<_> = (0..chunk_rp)
                .map(|sub_i| {
                    let rd_a = b.bind_i32(lds_ct_base + (((sub_i as i32 * 2 + ev(tok_sub)) * 16 + ev(hd_q)) * 17 + ev(d8_loc_q)) * 16);
                    b.load_lds_b128(rd_a)
                })
                .collect();
            b.wait_lds(0);
            rds
        });
        b.barrier();

        let mut og_stores = Vec::with_capacity(chunk_rp);
        for (rp, ((m_out, m_in_bm, m_valid), q_bf16)) in (rp_base..rp_end).zip(meta_q.into_iter().zip(q_frags)) {
            let inv_rounded = bf16x8_to_f32(b, q_bf16);
            let (fwd_o, e8_o_raw) = block32_e8m0(b, &inv_rounded, MxDtype::Fp8E4m3, MxRoundMode::RoundUp);
            let q8 = b.cvt_scale_pk8_fp8_f32(&inv_rounded, fwd_o);

            let qo0 = if let Some((a, _)) = placed_bases {
                b.bind_i32(ev(a) + rp * 2 * 1024)
            } else {
                b.bind_i32((ev(group_q) * m_og_cap + ev(m_out)) * 4096 + ev(grp_col_q))
            };
            let q_off = sel_i32(b, m_in_bm, qo0, OOB_OFF);
            let st_sc = cond_and(b, m_in_bm, is_c0);
            let e8_o = sel_i32(b, m_valid, e8_o_raw, 0x7fi32);
            let so0 = if let Some((_, sa)) = placed_bases {
                b.bind_i32(ev(sa) + rp * 2 * 128)
            } else {
                b.bind_i32((ev(group_q) * m_og_cap + ev(m_out)) * 128 + ev(blk_g_q))
            };
            let s_off = sel_i32(b, st_sc, so0, OOB_OFF);
            og_stores.push((q_off, q8, s_off, e8_o));
        }
        for (q_off, q8, s_off, e8_o) in og_stores {
            scr_store_c(b, r_og_q, Some(Opnd::Val(q_off)), 0, q8, MemTy::B64);
            scr_store_c(b, r_og_s, Some(Opnd::Val(s_off)), 0, e8_o, MemTy::U8);
        }
    }
    b.barrier();
}

pub(crate) fn swap_lane16_f32(b: &mut FnBuilder, cx: &MonoCtx, v: ValueId) -> ValueId {
    let vi = b.bitcast_i32(v);
    let f2 = b.permlane16_swap(vi, vi);
    let xa = b.frag_slice(Opnd::Val(f2), 0, 1);
    let xb = b.frag_slice(Opnd::Val(f2), 1, 1);
    let g0 = b.cmp(CmpPred::Eq, CmpTy::I32, cx.lane_g, 0);
    let p = sel_i32(b, g0, xb, xa);
    b.bitcast_f32(p)
}

// ==============================================================================================================================
// Stage 4: `wo_a` (`[8, M, 4096] x [8, 1024, 4096]^T`, `256` WGs, `s_barrier -3` 4-Split Combine, Half-Chip Local!) + MXFP8 Quant
// ==============================================================================================================================

pub fn emit_wo_a_quant(b: &mut FnBuilder, cx: &mut MonoCtx) {
    let p_w = b.let_(Op::KernargPtr { offset: KA_WO_A_W });
    let p_s = b.let_(Op::KernargPtr { offset: KA_WO_A_S });

    let r_w = b.buffer_desc(p_w, 8 * 1024 * 4096);
    let r_sw = b.buffer_desc(p_s, 8 * 32 * 128);
    let r_part = if cx.joint_slot_off.is_some() {
        cx.partial_desc(b)
    } else {
        cx.scratch_desc(b, cx.workspace.partial, cx.workspace.half_bytes + WOA_BYTES)
    };
    let (r_yq, r_ys) = if cx.joint_qy() {
        (
            cx.scratch_desc(b, (Y_PAIR * PAIR_BYTES) as u32, 36 * PAIR_BYTES as u32),
            cx.scratch_desc(b, (YS_PAIR * PAIR_BYTES) as u32, 2 * PAIR_BYTES as u32),
        )
    } else {
        (
            cx.scratch_desc(b, SCR_Y_WOA_FP8, 6 * MAX_BM * 1536),
            cx.scratch_desc(b, SCR_Y_WOA_SCALE, 6 * MAX_BM * 48),
        )
    };

    let bm = cx.cfg.bm as i32;
    let grp_raw = b.let_(Op::LshrI32(Opnd::Val(cx.cluster_id), Opnd::I32(1)));
    let grp = b.let_(Op::MinI32(Opnd::Val(grp_raw), Opnd::I32(7)));
    let cl_odd = b.bind_i32(ev(cx.cluster_id) & 1);
    let nt_in_grp = b.bind_i32(ev(cl_odd) * 4 + ev(cx.wg_in_cluster).lshr(2));
    let ks_raw = b.let_(Op::AndI32(Opnd::Val(cx.wg_in_cluster), Opnd::I32(3)));
    let ks = b.let_(Op::MinI32(Opnd::Val(ks_raw), Opnd::I32(3)));
    let n_tile_global = b.bind_i32(ev(grp) * 8 + ev(nt_in_grp));
    let k_blk_start = b.bind_i32(ev(ks) * 8);
    let aux = cx.joint_slot_off.map(|_| cx.joint_word(b, 4));
    if let Some(aux) = aux {
        cx.woa_phases = Some(b.bind_i32((ev(aux) & 7) << 17));
    }
    let (a_off_u, sa_off_u) = if cx.woa_phases.is_some() {
        let a = b.bind_i32((ev(grp) * 4 + ev(ks)) * (MAX_BM as i32 * 1024));
        let sa = b.bind_i32(ev(grp) * (MAX_BM as i32 * 128) + ev(ks) * 32);
        (a, sa)
    } else {
        let a = b.bind_i32(cx.workspace.grouped as i32 + ev(grp) * (MAX_BM as i32 * 4096) + ev(ks) * 1024);
        let sa = b.bind_i32(cx.workspace.scales as i32 + ev(grp) * (MAX_BM as i32 * 128) + ev(ks) * 32);
        (a, sa)
    };
    let active = b.cmp(CmpPred::Lt, CmpTy::I32, cx.wg, 256);

    let acc_frags = run_mxfp8_1m_bn128_w16(
        b,
        cx,
        active,
        GemmInput::Offsets(a_off_u, sa_off_u),
        4096,
        None,
        r_w,
        r_sw,
        n_tile_global,
        32,
        k_blk_start,
        None,
        8,
        None,
    );
    let tr_tiles = transpose_acc_all_mt_w16(b, cx, &acc_frags);

    let r_in_tile = b.bind_i32(ev(cx.wave) * 2 + ev(cx.lane_g));
    let col_global = b.bind_i32(ev(n_tile_global) * 128 + ev(cx.lane_m) * 8);

    let arena = cx.arena_phases(b);
    let woa_st: Vec<_> = tr_tiles.into_iter().enumerate().map(|(mt, vals)| {
        let m_idx = b.bind_i32(ev(r_in_tile) + (mt as i32 * 32));
        let st_ok = b.cmp(CmpPred::Lt, CmpTy::I32, m_idx, cx.m_rows);
        let x = ((ev(ks) * bm + ev(m_idx)) * 4096 + (ev(col_global) & 4095)) * 4;
        let po0 = if let Some(p) = arena {
            let x = b.bind_i32(x);
            b.bind_i32(aid::arena_off(ev(cx.half_id), x, p))
        } else {
            b.bind_i32(ev(cx.half_id) * cx.workspace.half_bytes as i32 + x)
        };
        let poff = sel_i32(b, st_ok, po0, OOB_OFF);
        let q0 = frag4_f32(b, vals[0], vals[1], vals[2], vals[3]);
        let q1 = frag4_f32(b, vals[4], vals[5], vals[6], vals[7]);
        (poff, q0, q1)
    }).collect();
    for (poff, q0, q1) in woa_st {
        scr_store_se(b, r_part, Some(Opnd::Val(poff)), 0, q0, MemTy::B128);
        scr_store_se(b, r_part, Some(Opnd::Val(poff)), 16, q1, MemTy::B128);
    }

    // Each cluster owns all four K splits of its output columns.
    b.fence_release_lite();
    b.barrier();
    b.cluster_barrier();
    b.fence_acquire_lite();

    // `8,192` threads/cluster = `128` rows (`r_m = thr_cl >> 6`) x `64` chunks of `8` floats (`512` cols of this cluster!): One pass covers up to 128 rows.
    let thr_cl = b.bind_i32(ev(cx.wg_in_cluster) * 512 + ev(cx.tid));
    let r_m = b.bind_i32(ev(thr_cl).lshr(6)); // `0..127`
    let c8_cl = b.bind_i32((ev(thr_cl) & 63) * 8); // `0..504` (`4` consecutive lanes = `32` consecutive cols!)
    let col_cl = b.bind_i32(ev(cx.cluster_id) * 512 + ev(c8_cl));
    let in_bm = b.cmp(CmpPred::Lt, CmpTy::I32, r_m, bm);
    let m_valid = b.cmp(CmpPred::Lt, CmpTy::I32, r_m, cx.m_rows);

    let ks4: Vec<_> = if let Some(p) = arena {
        (0..4i32).map(|s_idx| {
            let x = b.bind_i32(((s_idx * bm + ev(r_m)) * 4096 + (ev(col_cl) & 4095)) * 4);
            let off = b.bind_i32(aid::arena_off(ev(cx.half_id), x, p));
            let voff_s = sel_i32(b, m_valid, off, OOB_OFF);
            let p0 = scr_load_se(b, r_part, Some(voff_s.into()), 0, MemTy::B128);
            let p1 = scr_load_se(b, r_part, Some(voff_s.into()), 16, MemTy::B128);
            (p0, p1)
        }).collect()
    } else {
        let ks4_base = b.bind_i32(ev(cx.half_id) * cx.workspace.half_bytes as i32 + (ev(r_m) * 4096 + (ev(col_cl) & 4095)) * 4);
        let base_voff = sel_i32(b, m_valid, ks4_base, OOB_BASE);
        (0..4i32).map(|s_idx| {
            let soff_bytes = s_idx * bm * 4096 * 4;
            let p0 = scr_load_soff_se(b, r_part, base_voff, soff_bytes, 0, MemTy::B128);
            let p1 = scr_load_soff_se(b, r_part, base_voff, soff_bytes, 16, MemTy::B128);
            (p0, p1)
        }).collect()
    };
    let zf = b.c_f32(0.0);
    let mut sum8 = [zf; 8];
    for (s, (p0, p1)) in ks4.into_iter().enumerate() {
        let cur = [
            f32_lane(b, p0, 0), f32_lane(b, p0, 1), f32_lane(b, p0, 2), f32_lane(b, p0, 3),
            f32_lane(b, p1, 0), f32_lane(b, p1, 1), f32_lane(b, p1, 2), f32_lane(b, p1, 3),
        ];
        for q in 0..8usize {
            sum8[q] = if s == 0 { cur[q] } else { b.add_f32(sum8[q], cur[q]) };
        }
    }
    for q in 0..8usize {
        sum8[q] = sel_f32(b, m_valid, sum8[q], zf);
    }
    let y_bf16 = pack_bf16x8(b, &sum8);
    let y_rounded = bf16x8_to_f32(b, y_bf16);
    let (fwd, e8_raw) = block32_e8m0(b, &y_rounded, MxDtype::Fp8E4m3, MxRoundMode::RoundUp);
    let q8 = b.cvt_scale_pk8_fp8_f32(&y_rounded, fwd);

    // Three logical [MAX_BM, 1536] slabs per half for Stage 5 Quad multicast.
    let half_y_raw = b.let_(Op::LshrI32(Opnd::Val(cx.cluster_id), Opnd::I32(3)));
    let half_y = b.let_(Op::MinI32(Opnd::Val(half_y_raw), Opnd::I32(1)));
    let cl_h = b.bind_i32(ev(cx.cluster_id) & 7);
    let col_half = b.bind_i32(ev(col_cl) & 4095);
    let ge3 = b.cmp(CmpPred::Ge, CmpTy::I32, cl_h, 3);
    let ge6 = b.cmp(CmpPred::Ge, CmpTy::I32, cl_h, 6);
    let slab_t = sel_i32(b, ge3, 1i32, 0i32);
    let slab = sel_i32(b, ge6, 2i32, slab_t);
    let slab_col0 = b.bind_i32(ev(col_half) - ev(slab) * 1536);
    let col_s = b.bind_i32(ev(slab_col0).max(0i32).min(1528));
    let (yo0, ys_row) = if let Some(aux) = aux.filter(|_| cx.joint_qy()) {
        let p7 = b.bind_i32(ev(aux).lshr(7) & 1);
        let x = b.bind_i32(ev(r_m) * 1536 + ev(col_s));
        let yo0 = b.bind_i32(aid::y_off(p7, half_y, slab, x));
        let base = aid::ys_base(p7, half_y, slab) - YS_PAIR * PAIR_BYTES;
        (yo0, base + ev(r_m) * 48)
    } else {
        let slab6 = b.bind_i32(ev(half_y) * 3 + ev(slab));
        let yo0 = b.bind_i32((ev(slab6) * MAX_BM as i32 + ev(r_m)) * 1536 + ev(col_s));
        (yo0, (ev(slab6) * MAX_BM as i32 + ev(r_m)) * 48)
    };
    let y_off = sel_i32(b, in_bm, yo0, OOB_OFF);
    scr_store_c(b, r_yq, Some(Opnd::Val(y_off)), 0, q8, MemTy::B64);

    let lane_m3 = b.bind_i32(ev(cx.lane) & 3);
    let is_c0 = b.cmp(CmpPred::Eq, CmpTy::I32, lane_m3, 0);
    let st_s = cond_and(b, in_bm, is_c0);
    let e8 = sel_i32(b, m_valid, e8_raw, 0x7fi32);
    let blk_s = b.bind_i32(ev(col_s).lshr(5));
    let so0 = b.bind_i32(ys_row + ev(blk_s));
    let s_off = sel_i32(b, st_s, so0, OOB_OFF);
    scr_store_c(b, r_ys, Some(Opnd::Val(s_off)), 0, e8, MemTy::U8);
    b.barrier();
}

// ==============================================================================================================================
// Stage 5: `wo_b_split` (`[M, 8192] x [5120, 8192]^T`, `2` Half-Chips x `3` K-Splits (`12, 12, 8` K-Blocks) x `40` N-Tiles = `240` WGs!)
// ==============================================================================================================================

pub fn emit_wo_b_split(b: &mut FnBuilder, cx: &mut MonoCtx) {
    let bm = cx.cfg.bm as i32;
    let p_w = b.let_(Op::KernargPtr { offset: KA_WO_B_W });
    let p_s = b.let_(Op::KernargPtr { offset: KA_WO_B_S });

    let r_w = b.buffer_desc(p_w, 5120 * 8192);
    let r_sw = b.buffer_desc(p_s, Weight::Wob.scale_bytes(cx.prelude_mode));
    let r_out = cx.wob_desc(b);

    let (u, active, ks_sub, physical_quad) = if cx.balance_s5 {
        let q = b.bind_i32(ev(cx.wg_in_cluster).lshr(2));
        let j = b.bind_i32(aid::balanced_quad(cx.cluster_id, q));
        let u = b.bind_i32(aid::quad_task(j, cx.wg_in_cluster));
        let active = b.cmp(CmpPred::Lt, CmpTy::I32, u, 120);
        // floor(u/40) depends only on j = u>>2. Share it with multicast.
        let ks = b.bind_i32(aid::quad_split(j));
        (u, active, ks, Some(q))
    } else {
        let u = cx.wg_in_half;
        let active = b.cmp(CmpPred::Lt, CmpTy::I32, u, 120);
        let ge40 = b.cmp(CmpPred::Ge, CmpTy::I32, u, 40);
        let ge80 = b.cmp(CmpPred::Ge, CmpTy::I32, u, 80);
        let ks_t = sel_i32(b, ge40, 1i32, 0i32);
        (u, active, sel_i32(b, ge80, 2i32, ks_t), None)
    };
    let sub40 = b.bind_i32(ev(ks_sub) * 40);
    let n_tile = b.bind_i32(ev(u) - ev(sub40));
    let n_tile_c = b.bind_i32(ev(n_tile).max(0i32).min(39));

    let k_off_sub = b.bind_i32(ev(ks_sub) * 12);
    let half_raw = b.let_(Op::LshrI32(Opnd::Val(cx.cluster_id), Opnd::I32(3)));
    let half_u = b.let_(Op::MinI32(Opnd::Val(half_raw), Opnd::I32(1)));
    let k_blk_start = b.bind_i32(ev(half_u) * 32 + ev(k_off_sub));
    let ks_wg_u = if cx.balance_s5 { ks_sub } else { b.read_first_lane(ks_sub) };
    let full12_u = b.let_(Op::CmpLtI32(Opnd::Val(ks_wg_u), Opnd::I32(2)));

    let ks_u = if cx.balance_s5 {
        ks_sub
    } else {
        // Baseline: ten contiguous physical Quads per split.
        let quad_loc_raw = b.let_(Op::LshrI32(Opnd::Val(cx.wg_in_cluster), Opnd::I32(2)));
        let quad_loc = b.let_(Op::MinI32(Opnd::Val(quad_loc_raw), Opnd::I32(3)));
        let cl_h_u = b.let_(Op::AndI32(Opnd::Val(cx.cluster_id), Opnd::I32(7)));
        let quad_in_half = b.bind_i32(ev(cl_h_u) * 4 + ev(quad_loc));
        let q_mul = b.mul_i32(quad_in_half, Opnd::I32(205));
        let ks_q_u = b.let_(Op::LshrI32(Opnd::Val(q_mul), Opnd::I32(11)));
        b.let_(Op::MinI32(Opnd::Val(ks_q_u), Opnd::I32(2)))
    };
    let input = if cx.joint_qy() {
        let aux = cx.joint_word(b, 4);
        let p7 = b.bind_i32(ev(aux).lshr(7) & 1);
        GemmInput::SplitY { p7, half_u, ks_u }
    } else {
        let slab6_u = b.bind_i32(ev(half_u) * 3 + ev(ks_u));
        let a_off_u = b.bind_i32(SCR_Y_WOA_FP8 as i32 + ev(slab6_u) * (MAX_BM as i32 * 1536));
        let sa_off_u = b.bind_i32(SCR_Y_WOA_SCALE as i32 + ev(slab6_u) * (MAX_BM as i32 * 48));
        GemmInput::Offsets(a_off_u, sa_off_u)
    };
    let mask_q5 = match physical_quad {
        Some(q) => quad_mask(b, q),
        None => cluster_quad_mask(b, cx),
    };

    let acc_frags = run_mxfp8_1m_bn128_w16(
        b,
        cx,
        active,
        input,
        8192,
        Some(mask_q5),
        r_w,
        r_sw,
        n_tile_c,
        64,
        k_blk_start,
        Some(full12_u),
        12,
        None,
    );
    let tr_tiles = transpose_acc_all_mt_w16(b, cx, &acc_frags);

    let r_in_tile = b.bind_i32(ev(cx.wave) * 2 + ev(cx.lane_g));
    let col_global = b.bind_i32(ev(n_tile_c) * 128 + ev(cx.lane_m) * 8);

    let arena = cx.arena_phases(b);
    let wob_st: Vec<_> = tr_tiles.into_iter().enumerate().map(|(mt, vals)| {
        let m_idx = b.bind_i32(ev(r_in_tile) + (mt as i32 * 32));
        let m_ok = b.cmp(CmpPred::Lt, CmpTy::I32, m_idx, cx.m_rows);
        let st_ok = cond_and(b, active, m_ok);
        let x = ((ev(ks_sub) * bm + ev(m_idx)) * 5120 + ev(col_global)) * 4;
        let oo0 = if let Some(p) = arena {
            let x = b.bind_i32(WOA_BYTES as i32 + x);
            b.bind_i32(aid::arena_off(ev(cx.half_id), x, p))
        } else {
            b.bind_i32(ev(cx.half_id) * cx.workspace.half_bytes as i32 + x)
        };
        let o_off = sel_i32(b, st_ok, oo0, OOB_OFF);
        let q0 = frag4_f32(b, vals[0], vals[1], vals[2], vals[3]);
        let q1 = frag4_f32(b, vals[4], vals[5], vals[6], vals[7]);
        (o_off, q0, q1)
    }).collect();
    for (o_off, q0, q1) in wob_st {
        scr_store_c(b, r_out, Some(Opnd::Val(o_off)), 0, q0, MemTy::B128);
        scr_store_c(b, r_out, Some(Opnd::Val(o_off)), 16, q1, MemTy::B128);
    }
    b.barrier();
}

#[test]
fn kcluster_owns_each_tile_split_and_sinkhorn_row_once() {
    let (participates, split) = kcluster_split(0);
    let tile = mhc_tile_index(0, 1, 16);
    let (valid_n, n_tile, k_start) = kcluster_projection(0, 1);
    let (sink_cluster, sink_wave, row) = kcluster_sinkhorn(0, 1, 2);
    let mut tiles = [0; 160];
    let mut partials = [[0; 14]; 10];
    let mut rows = [0; 128];
    for c in 0..16 {
        let active = participates.eval(&|_| c);
        let ks = split.eval(&|_| c);
        assert_eq!(active, matches!(c, 0..=4 | 8..=12));
        assert!((0..10).contains(&ks));
        if active {
            assert_eq!(ks, if c < 8 { c } else { c - 3 });
        }
        for wic in 0..16 {
            let wg = |id: ValueId| [ks, wic][id as usize];
            let t = tile.eval(&wg);
            let n = n_tile.eval(&wg);
            let k = k_start.eval(&wg);
            assert!((0..160).contains(&t) && (0..14).contains(&n) && (0..=36).contains(&k));
            assert_eq!(valid_n.eval(&wg), wic < 14);
            // Even the two masked N owners issue TDM for this cluster's own X and scales.
            assert_eq!(k, ks * 4);
            assert_eq!(t * 32, k * 128 + wic * 32);
            assert_eq!(t, k * 4 + wic);
            if active {
                tiles[t as usize] += 1;
                if valid_n.eval(&wg) {
                    assert_eq!(n, wic);
                    partials[ks as usize][n as usize] += 1;
                }
            }
            for wave in 0..16 {
                let env = |id: ValueId| [c, wic, wave][id as usize];
                let owns = sink_cluster.eval(&env) && sink_wave.eval(&env);
                assert_eq!(owns, matches!(c, 7 | 15) && wave < 4);
                if owns {
                    let m = row.eval(&env);
                    assert_eq!(m, wic * 8 + (c / 8) * 4 + wave);
                    rows[m as usize] += 1;
                }
            }
        }
    }
    assert_eq!(tiles, [1; 160]);
    assert_eq!(partials, [[1; 14]; 10]);
    assert_eq!(rows, [1; 128]);
}
