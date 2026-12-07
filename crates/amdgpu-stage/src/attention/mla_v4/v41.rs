//! Composable `gfx1250` MLA v4.1 sparse prefill/decode stage library (`mla_v41_g1250_qh64_{a8w4,a8w8}[_c]`, `docs/g1250-mla-v4.md`).
//!
//! Aligns with the open-source `mla_sparse_prefill_v41` 120-byte ABI (`H = 64`, `D = 512`, `grid = (S, N, 1)`, `block = (128, 1, 1)`,
//! dynamic `cluster = (S, 1, 1)` when `S > 1`):
//! * **Inputs**: `q` (`[N, 64, 512]` FP8) + `q_scale` (`[N, 64, 16]` E8M0); paged prefix CSA `unified_kv` (`[Pc, 256]` NVFP4 + `[Pc, 32]` E4M3
//!   for `a8w4`, or `[Pc, 512]` FP8 + `[Pc, 16]` E8M0 for `a8w8`) indexed by CSR `(kv_indptr_prefix, kv_indices_prefix)`; flat extend SWA `kv`
//!   (`[Ps, 512]` FP8 + `[Ps, 16]` E8M0) indexed by CSR `(kv_indptr_extend, kv_indices_extend)`; per-head `attn_sink` (`[64]` f32); `softmax_scale`
//!   (`f32`, arbitrary positive scale); `passes` (`S` in `1..=16`); and split workspaces `partial_r` (`[N, S, 65, 512]` f32) + `partial_lse`
//!   (`[N, S, 64]` f32) when `S > 1`.
//! * **Staging (`move.mla_kv_gather`)**: each of the 4 waves gathers 16 of the 64 KV rows per ring slot via two 8-row 4-group TDM 2D Gather
//!   descriptors (`tensor_desc_2d_gather` + `tensor_load_to_lds`, `+16 B` row pad) and one coalesced `global_load_async_to_lds_b128` for the
//!   block scales (`tid * 16`), clamping out-of-range tail indices to the token's last valid CSR entry so unreferenced poisoned rows are never read.
//! * **Mainloop (`mma.mla_v41`)**:
//!   - `S^T = K Q^T` per 16-head wave across all 64 keys (`4 x v_wmma_scale16_f32_16x16x128_f8f6f4` with `MATRIX_FMT_FP4` + `MATRIX_SCALE_FMT_E4M3`
//!     and duplicated E8M0 Q scales for `a8w4` CSA; `4 x v_wmma_scale_f32_16x16x128_f8f6f4` for FP8 CSA/SWA).
//!   - Lazy base-2 online softmax (`v_permlane_xor_b32 .., 16, 32`, updating running max only when `m_tile - m_run > 8.0` so BF16 `P` loses zero
//!     mantissa bits while skipping the `128 x v_pk_mul_f32` `O` rescale on steady tiles).
//!   - Partitioned-`D` BF16 `PV` (`O^T += V^T P^T`): each wave dequantizes its own 16 already-in-register `K` rows to BF16 (`v_cvt_scale_pk8_bf16_fp4`
//!     + `v_pk_mul_bf16` for NVFP4, `v_cvt_scale_pk8_bf16_fp8` for FP8), publishes `V_BF16` and `P` / `alpha` across a single barrier, reads only
//!     its `128` dims of `V^T` via `32 x ds_load_tr16_b128` (4x lower LDS read traffic than full-D replication), and accumulates `64 x Bf16_16x16x32`.
//! * **Sink & Epilogue (`map.mla_finalize`, `move.mla_o_store`, `reduce.mla_v41_cluster`)**: split 0 folds `attn_sink` into the base-2 max and
//!   denominator; `S == 1` writes BF16 `out` directly; `S > 1` writes `SCOPE_SE` partials, synchronizes the `(S, 1, 1)` cluster via `cluster_barrier`,
//!   and partitions the 64 heads `S`-ways across the cluster CTAs (`128` threads x `4` dims = `512` dims coalesced per head).

use amdgpu_dsl::{
    ev, CachePolicy, CmpPred, CmpTy, DType, Ext, FnBuilder, Function, MemTy, Op, Opnd, StageVal, TdmCpol, TensorTile, UnOp, ValueId,
    VarId, WaitCtr, WmmaKind, WMMA_SCALE_E4M3, WMMA_SCALE_E8,
};
use amdgpu_tile::lane::{Role, TileIt};
use amdgpu_tile::shared::{Layout, LdsPlan, Shared, SlotIdx};

use super::fast::half_sum;
use super::{contract, contract_in, f32_of, sval};
use crate::stage::{Prim, StageInst};
use crate::weave::Units;
use crate::{Cadence, PipeBody, Pipeline};

const THREADS: u32 = 128;
const QH: i32 = 64;
const D: i32 = 512;
const PAGE: i32 = 64;

/// CSA NVFP4 row pitch in LDS: 256 B + 16 B TDM pad (64-dword interval, 4-dword pad).
const CSA_F4_ROW: i32 = 272;
const CSA_F4_SLOT: i32 = PAGE * CSA_F4_ROW;
/// FP8 KV row pitch in LDS: 512 B + 16 B TDM pad (128-dword interval, 4-dword pad).
const KV_F8_ROW: i32 = 528;
const KV_F8_SLOT: i32 = PAGE * KV_F8_ROW;
/// Scale slot bytes in LDS: 128 threads x 16 B = 2,048 B (`tid * 16`).
const SC_SLOT: i32 = 128 * 16;
/// Cooperative BF16 V transpose tile in LDS: 64 rows x (1024 B + 16 B pad) = 66,560 B.
const V_BF16_ROW: i32 = 1040;
const V_BF16_BYTES: i64 = (PAGE * V_BF16_ROW) as i64;
/// Cross-wave BF16 P exchange tile: 4 waves x 32 lanes x 80 B (64 B payload + 16 B 16B-aligned 0-conflict bank-skew pad) = 10,240 B; alpha / denom scalar exchange: 256 B.
const P_LANE_STRIDE: i32 = 80;
const P_WAVE_STRIDE: i32 = 32 * P_LANE_STRIDE;
const P_EXCH_BYTES: i64 = (4 * P_WAVE_STRIDE) as i64;
const A_EXCH_BYTES: i64 = 64 * 4;

/// Loop-carried state per wave: `m` (base-2 max of wave's 16 heads), `l` (half-wave partial sum), and `4 x 8 = 32` `Frag8` `O^T` tiles
/// (4 head-groups of 16 heads x 8 tiles of 16 dims = 128 dims per wave).
const O_HG: usize = 4;
const O_DT: usize = 8;
const O_TILES: usize = O_HG * O_DT;
const VARS: usize = 2 + O_TILES;

/// Lazy softmax threshold in base-2 units: only raise running max when `m_page - m_run > 8.0` (`2^8 = 256 << 65504` BF16 max, zero mantissa loss).
const LAZY_B2: f32 = 8.0;

/// Configuration of a `mla_v41_g1250_qh64_*` kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct V41Cfg {
    /// `true`: prefix CSA is NVFP4 `[Pc, 256]` + E4M3 `[Pc, 32]` (`a8w4`); `false`: FP8 `[Pc, 512]` + E8M0 `[Pc, 16]` (`a8w8`).
    pub a8w4: bool,
    /// `false`: `passes == 1` single-CTA kernel (`grid = (1, N, 1)`); `true`: `passes in 2..=16` dynamic cluster `(S, 1, 1)` fused-reduce kernel.
    pub cluster: bool,
    /// Ring depth for CSA and SWA (`2..=3`, default `2`).
    pub slots: u8,
    /// `.p2align 14` (`16 KiB` `.text` alignment, default `true`).
    pub p14: bool,
    /// Lazy `2^8` base-2 online softmax rescale (default `true`).
    pub lazy: bool,
}

impl V41Cfg {
    pub const fn new(a8w4: bool, cluster: bool) -> Self {
        // 2-slot double-buffered ring keeps TDM 2D Gathers bounded at 2 descriptors in flight per wave (4 per SIMD).
        Self { a8w4, cluster, slots: 2, p14: true, lazy: true }
    }
}

/// Exact 120-byte `MlaV41FusedArgs` ABI offsets.
pub mod abi {
    pub const Q: u32 = 0;
    pub const Q_SCALE: u32 = 8;
    pub const UKV: u32 = 16;
    pub const UKV_SCALE: u32 = 24;
    pub const KV: u32 = 32;
    pub const KV_SCALE: u32 = 40;
    pub const ATTN_SINK: u32 = 48;
    pub const OUT: u32 = 56;
    pub const INDPTR_PREFIX: u32 = 64;
    pub const INDICES_PREFIX: u32 = 72;
    pub const INDPTR_EXTEND: u32 = 80;
    pub const INDICES_EXTEND: u32 = 88;
    pub const SOFTMAX_SCALE: u32 = 96;
    pub const PASSES: u32 = 100;
    pub const PARTIAL_R: u32 = 104;
    pub const PARTIAL_LSE: u32 = 112;
    pub const SIZE: u32 = 120;
}

/// Exact integer `ceil_div(x, s)` for `x in 0..=65536` and `s in 1..=16` without an integer-divide table:
/// `trunc((f32(x + s - 1) + 1/32) * rcp_f32(f32(s)))`.
fn ceil_div_small(b: &mut FnBuilder, x: ValueId, s: ValueId) -> ValueId {
    let num_i = b.bind_i32(ev(x) + ev(s) - 1);
    let num_f = b.let_(Op::Un(UnOp::CvtF32I32, Opnd::Val(num_i)));
    let bias = b.add_f32(num_f, Opnd::F32(0.03125));
    let sf = b.let_(Op::Un(UnOp::CvtF32I32, Opnd::Val(s)));
    let inv = b.rcp_f32(sf);
    let qf = b.mul_f32(bias, inv);
    let qi = b.let_(Op::Un(UnOp::CvtI32F32, Opnd::Val(qf)));
    let qu = b.read_first_lane(qi);
    b.bitcast_i32(qu)
}

/// One stream's (`CSA` or `SWA`) pipelined `PipeBody` (either NVFP4+E4M3 or FP8+E8M0).
struct V41StreamBody {
    fp4: bool,
    lazy: bool,
    depth: u8,
    kv_ring: Shared,
    sc_ring: Shared,
    v_tile: Shared,
    p_tile: Shared,
    a_tile: Shared,
    /// Global pointers: data, scale, CSR indices.
    p_data: ValueId,
    p_scale: ValueId,
    p_indices: ValueId,
    /// Start/end offsets in `p_indices` (`[csr_start, csr_end)`) and this split's slice `(slice_off, slice_len >= 1)`.
    csr_start: ValueId,
    csr_end: ValueId,
    slice_off: ValueId,
    slice_len: ValueId,
    /// Static group-1 TDM 2D Gather descriptor (`[256, 8]` pad `(64, 4)` for FP4; `[512, 8]` pad `(128, 4)` for FP8).
    g1_gather: ValueId,
    /// Coordinates: `tid`, `w` (uniform `0..3`), `lane` (`0..31`), `m` (`lane & 15`), `h` (`lane >> 4`).
    tid: ValueId,
    w: ValueId,
    lane: ValueId,
    m: ValueId,
    h: ValueId,
    /// Precomputed LDS offsets within a tile.
    k_lds_off: ValueId,
    v_write_off: ValueId,
    v_read_off: ValueId,
    /// Q fragments (`4 x Frag16`) and scales (`4 x I32` E8M0 for FP8, `4 x Frag2` duplicated E8M0 for FP4).
    q_frags: Vec<ValueId>,
    qs_f8: Vec<ValueId>,
    qs_f4: Vec<ValueId>,
    /// `softmax_scale * log2(e)`.
    scale_b2: ValueId,
    /// Pool symbol name (`"PC"` or `"PS"`) and CSR symbol name (`"NNZP"` or `"NNZE"`) for sound provenance bounds.
    pool_sym: &'static str,
    /// Outer variables initialized before the `if has_stream` block and updated when the stream finishes.
    init_vars: Vec<VarId>,
    vars: Vec<VarId>,
    /// Prefetched tile-1 CSR index vector (prologue -> loop_state) and in-flight next-tile CSR index vector (`stage` -> end of `window`).
    idx_init: Option<ValueId>,
    idx_pending: Option<ValueId>,
}

impl V41StreamBody {
    fn row_pitch(&self) -> i32 {
        if self.fp4 { CSA_F4_ROW } else { KV_F8_ROW }
    }
    fn scale_row_bytes(&self) -> i32 {
        if self.fp4 { 32 } else { 16 }
    }

    fn load_idx(&self, b: &mut FnBuilder, key0: &amdgpu_dsl::I32) -> ValueId {
        let r_lane = if self.fp4 {
            b.let_(Op::LshrI32(Opnd::Val(self.lane), Opnd::I32(1)))
        } else {
            self.m
        };
        let pos_raw = b.bind_i32(key0.clone() + ev(self.w) * 16 + ev(r_lane));
        let last_rel = b.bind_i32((ev(self.slice_len) - 1).max(0));
        let pos_rel = b.let_(Op::MinI32(Opnd::Val(pos_raw), Opnd::Val(last_rel)));
        let idx_pos = b.bind_i32((ev(self.csr_start) + ev(self.slice_off) + ev(pos_rel)).max(0).min(ev(self.csr_end) - 1));
        let idx_byte = b.let_(Op::ShlI32(Opnd::Val(idx_pos), Opnd::I32(2)));
        let pidx = b.let_(Op::PtrAdd { base: Opnd::Val(self.p_indices), byte_off: Opnd::Val(idx_byte) });
        let idx_v = b.load_global(pidx, 0, MemTy::B32);
        b.assume_trusted(
            idx_v,
            Ext::c(0),
            Ext::sym(self.pool_sym) - Ext::c(1),
            "host CSR contract: every referenced index in [indptr[n], indptr[n+1]) lies in 0..pool_rows",
        );
        idx_v
    }

    fn issue_gather(&self, b: &mut FnBuilder, idx_v: ValueId, slot: &SlotIdx) {
        let pitch = self.row_pitch();
        let sbytes = self.scale_row_bytes();
        // 1) Coalesced scale gather into `sc_ring` at `slot_base + tid * 16` (linear in `tid` for `GV-LDS-ASYNC-OVERLAP`).
        let sc_sub = if self.fp4 {
            let odd = b.let_(Op::AndI32(Opnd::Val(self.lane), Opnd::I32(1)));
            b.let_(Op::ShlI32(Opnd::Val(odd), Opnd::I32(4)))
        } else {
            b.c_i32(0)
        };
        let sc_goff = b.bind_i32(ev(idx_v) * sbytes + ev(sc_sub));
        let psc = b.let_(Op::PtrAdd { base: Opnd::Val(self.p_scale), byte_off: Opnd::Val(sc_goff) });
        let sr = self.sc_ring.at(slot);
        let sbase = sr.base();
        let tid = self.tid;
        sr.write(b, |b| {
            let la = b.bind_i32(sbase + ev(tid) * 16);
            b.load_async_lds_b128(la, psc, 0);
        });

        // 2) Extract the wave's 16 row indices into SGPR groups `(g2, g3)` via `v_readlane_b32` and issue two 8-row TDM 2D Gathers.
        let mut s_idx = Vec::with_capacity(16);
        for r in 0..16u8 {
            let src_lane = if self.fp4 { 2 * r } else { r };
            let si = b.let_(Op::ReadLane { x: Opnd::Val(idx_v), lane: src_lane });
            s_idx.push(Opnd::Val(si));
        }
        let kr = self.kv_ring.at(slot);
        let kbase = kr.base();
        let p_data = self.p_data;
        let g1 = self.g1_gather;
        let w = self.w;
        kr.write(b, |b| {
            let lo = b.let_(Op::PtrLo(Opnd::Val(p_data)));
            let hi = b.let_(Op::PtrHi(Opnd::Val(p_data)));
            let hm = b.let_(Op::AndI32(Opnd::Val(hi), Opnd::I32(0x01ff_ffff)));
            let w3 = b.let_(Op::AddI32(Opnd::Val(hm), Opnd::I32(0x8000_0000u32 as i32)));
            for half in 0..2i32 {
                let lds_a = b.bind_i32(kbase.clone() + (ev(w) * 16 + half * 8) * pitch);
                let g0 = b.let_(Op::RsrcCat {
                    words: [Opnd::I32(0xc000_0001u32 as i32), Opnd::Val(lds_a), Opnd::Val(lo), Opnd::Val(w3)],
                });
                let base_r = (half * 8) as usize;
                let g2 = b.let_(Op::RsrcCat { words: [s_idx[base_r], s_idx[base_r + 1], s_idx[base_r + 2], s_idx[base_r + 3]] });
                let g3 = b.let_(Op::RsrcCat { words: [s_idx[base_r + 4], s_idx[base_r + 5], s_idx[base_r + 6], s_idx[base_r + 7]] });
                b.tensor_load_to_lds(Opnd::Val(g0), Opnd::Val(g1), Some((Opnd::Val(g2), Opnd::Val(g3))), TdmCpol::default());
            }
        });
    }

    fn emit_qk_part(&self, b: &mut FnBuilder, kv_slot: &SlotIdx, sc_slot: &SlotIdx) -> (Vec<ValueId>, Vec<ValueId>, Vec<ValueId>) {
        let pitch = self.row_pitch();
        let kv = self.kv_ring.at(kv_slot);
        let sc = self.sc_ring.at(sc_slot);
        let ksb = b.bind_i32(kv.base() + ev(self.k_lds_off));
        let ssb = b.bind_i32(sc.base());
        let (w, m, h) = (self.w, self.m, self.h);

        let mut s_blocks: Vec<ValueId> = Vec::with_capacity(4);
        let blk_scales: Vec<[ValueId; 2]> = sc.read(b, |b| {
            (0..4i32)
                .map(|jb| {
                    if self.fp4 {
                        let sa_addr = b.bind_i32(ev(ssb) + (jb * 16 + ev(m)) * 32 + ev(h) * 16);
                        let sc4 = b.load_lds_b128(sa_addr);
                        [b.frag_slice(Opnd::Val(sc4), 0, 2), b.frag_slice(Opnd::Val(sc4), 2, 2)]
                    } else {
                        let sa_addr = b.bind_i32(ev(ssb) + (jb * 32 + ev(m)) * 16 + ev(h) * 8);
                        let sc2 = b.load_lds_b64(sa_addr);
                        [b.frag_slice(Opnd::Val(sc2), 0, 1), b.frag_slice(Opnd::Val(sc2), 1, 1)]
                    }
                })
                .collect()
        });
        let my_kf: Vec<ValueId> = kv.read(b, |b| {
            for jb in 0..4i32 {
                let s_pair = blk_scales[jb as usize];
                if self.fp4 {
                    let kf: Vec<ValueId> = (0..4i32)
                        .map(|f| {
                            let a0 = b.add_i32(ksb, Opnd::I32(jb * 16 * pitch + f * 64));
                            let a1 = b.add_i32(ksb, Opnd::I32(jb * 16 * pitch + f * 64 + 32));
                            let p0 = b.load_lds_b128(a0);
                            let p1 = b.load_lds_b128(a1);
                            b.frag_cat(&[Opnd::Val(p0), Opnd::Val(p1)])
                        })
                        .collect();
                    let mut acc: Option<Opnd> = None;
                    for f in 0..4usize {
                        let d = b.wmma_scaled_ex(
                            WmmaKind::Scale16F4F8_16x16x128,
                            kf[f],
                            self.q_frags[f],
                            acc,
                            s_pair[f & 1],
                            self.qs_f4[f],
                            f >= 2,
                            false,
                            WMMA_SCALE_E4M3,
                            WMMA_SCALE_E8,
                        );
                        acc = Some(Opnd::Val(d));
                    }
                    s_blocks.push(acc.unwrap().as_val_or_panic());
                } else {
                    let kf: Vec<ValueId> = (0..4i32)
                        .map(|f| {
                            let parts: Vec<Opnd> = (0..4i32)
                                .map(|c| {
                                    let a = b.add_i32(ksb, Opnd::I32(jb * 16 * pitch + f * 128 + c * 32));
                                    Opnd::Val(b.load_lds_b128(a))
                                })
                                .collect();
                            b.frag_cat(&parts)
                        })
                        .collect();
                    let mut acc: Option<Opnd> = None;
                    for f in 0..4usize {
                        let d = b.wmma_scaled_ex(
                            WmmaKind::ScaleF8F8_16x16x128,
                            kf[f],
                            self.q_frags[f],
                            acc,
                            s_pair[f & 1],
                            self.qs_f8[f],
                            f >= 2,
                            false,
                            WMMA_SCALE_E8,
                            WMMA_SCALE_E8,
                        );
                        acc = Some(Opnd::Val(d));
                    }
                    s_blocks.push(acc.unwrap().as_val_or_panic());
                }
            }
            let wb = b.bind_i32(ev(ksb) + ev(w) * (16 * pitch));
            if self.fp4 {
                (0..4i32)
                    .map(|f| {
                        let a0 = b.add_i32(wb, Opnd::I32(f * 64));
                        let a1 = b.add_i32(wb, Opnd::I32(f * 64 + 32));
                        let p0 = b.load_lds_b128(a0);
                        let p1 = b.load_lds_b128(a1);
                        b.frag_cat(&[Opnd::Val(p0), Opnd::Val(p1)])
                    })
                    .collect()
            } else {
                (0..4i32)
                    .map(|f| {
                        let parts: Vec<Opnd> = (0..4i32)
                            .map(|c| {
                                let a = b.add_i32(wb, Opnd::I32(f * 128 + c * 32));
                                Opnd::Val(b.load_lds_b128(a))
                            })
                            .collect();
                        b.frag_cat(&parts)
                    })
                    .collect()
            }
        });
        let my_scales: Vec<ValueId> = sc.read(b, |b| {
            if self.fp4 {
                let a0 = b.bind_i32(ev(ssb) + (ev(w) * 16 + ev(m)) * 32);
                let a1 = b.add_i32(a0, Opnd::I32(16));
                vec![b.load_lds_b128(a0), b.load_lds_b128(a1)]
            } else {
                let a0 = b.bind_i32(ev(ssb) + (ev(w) * 32 + ev(m)) * 16);
                vec![b.load_lds_b128(a0)]
            }
        });
        (s_blocks, my_kf, my_scales)
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_softmax_store(
        &self,
        b: &mut FnBuilder,
        s_blocks: &[ValueId],
        key0: &amdgpu_dsl::I32,
        masked: bool,
        m_var: VarId,
        l_var: VarId,
        vpa_slot: &SlotIdx,
    ) {
        let (w, m, h, lane) = (self.w, self.m, self.h, self.lane);
        let ninf = b.c_f32(f32::NEG_INFINITY);
        let mut x: Vec<ValueId> = Vec::with_capacity(32);
        let mut ok_mask: Vec<ValueId> = Vec::new();
        for jb in 0..4i32 {
            let tok0 = b.bind_i32(key0.clone() + 16 * jb + ev(h) * 8);
            for r in 0..8u8 {
                let si = b.frag_slice(Opnd::Val(s_blocks[jb as usize]), r, 1);
                let sf = f32_of(b, si);
                let v = b.mul_f32(sf, self.scale_b2);
                if masked {
                    let tok = b.add_i32(tok0, Opnd::I32(r as i32));
                    let ok = b.cmp(CmpPred::Lt, CmpTy::I32, tok, self.slice_len);
                    ok_mask.push(ok);
                    x.push(b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(ok), a: Opnd::Val(v), b: Opnd::Val(ninf) }));
                } else {
                    x.push(v);
                }
            }
        }

        let m_old = Opnd::Var(m_var);
        let mut mx = b.max_f32(x[0], x[1]);
        for k in 2..32 {
            mx = b.max_f32(mx, x[k]);
        }
        let mo = b.permlane_xor(mx, 16, 32);
        let mof = b.let_(Op::BitcastF32(Opnd::Val(mo)));
        let m_tile = b.max_f32(mx, mof);
        let m_cand = b.max_f32(m_old, m_tile);
        let first_tile = b.cmp(CmpPred::Eq, CmpTy::F32, m_old, Opnd::Val(ninf));
        let m_new = if self.lazy {
            let thr = b.add_f32(m_old, Opnd::F32(LAZY_B2));
            let jump = b.cmp(CmpPred::Gt, CmpTy::F32, m_cand, thr);
            let m_jump = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(jump), a: Opnd::Val(m_cand), b: m_old });
            b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(first_tile), a: Opnd::Val(m_cand), b: Opnd::Val(m_jump) })
        } else {
            m_cand
        };
        let zero_f = b.c_f32(0.0);
        let dm = b.sub_f32(m_old, m_new);
        let exp_dm = b.exp2_f32(dm);
        let alpha = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(first_tile), a: Opnd::Val(zero_f), b: Opnd::Val(exp_dm) });
        let valid_row = b.cmp(CmpPred::Gt, CmpTy::F32, m_new, Opnd::Val(ninf));
        let m_sub = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(valid_row), a: Opnd::Val(m_new), b: Opnd::Val(zero_f) });

        let mut ls = b.mul_f32(Opnd::Var(l_var), alpha);
        let diffs: Vec<ValueId> = (0..32).map(|r| b.sub_f32(x[r], m_sub)).collect();
        let mut p: Vec<ValueId> = (0..32).map(|r| b.exp2_f32(diffs[r])).collect();
        if masked {
            for r in 0..32 {
                p[r] = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(ok_mask[r]), a: Opnd::Val(p[r]), b: Opnd::Val(zero_f) });
            }
        }
        for r in 0..32 {
            ls = b.add_f32(ls, p[r]);
        }
        let p_bf16: [ValueId; 2] = [0, 1].map(|e| {
            let dws: Vec<Opnd> = (0..8).map(|k| Opnd::Val(b.cvt_pk_bf16_f32(p[16 * e + 2 * k], p[16 * e + 2 * k + 1]))).collect();
            b.frag_cat(&dws)
        });

        let ps = self.p_tile.at(vpa_slot);
        let pw_base = b.bind_i32(ps.base() + ev(w) * P_WAVE_STRIDE + ev(lane) * P_LANE_STRIDE);
        ps.write(b, |b| {
            for e in 0..2usize {
                let lo4 = b.frag_slice(Opnd::Val(p_bf16[e]), 0, 4);
                let hi4 = b.frag_slice(Opnd::Val(p_bf16[e]), 4, 4);
                let a0 = b.add_i32(pw_base, Opnd::I32((e * 32) as i32));
                let a1 = b.add_i32(pw_base, Opnd::I32((e * 32 + 16) as i32));
                b.store_lds(a0, lo4, MemTy::B128, false);
                b.store_lds(a1, hi4, MemTy::B128, false);
            }
        });
        let aslot = self.a_tile.at(vpa_slot);
        let aw_addr = b.bind_i32(aslot.base() + (ev(w) * 16 + ev(m)) * 4);
        aslot.write(b, |b| {
            b.store_lds(aw_addr, alpha, MemTy::B32, false);
        });
        b.set_var(m_var, Opnd::Val(m_new));
        b.set_var(l_var, Opnd::Val(ls));
    }

    fn emit_v_dequant_frags(&self, b: &mut FnBuilder, my_kf: &[ValueId], my_scales: &[ValueId]) -> Vec<(i32, ValueId)> {
        let h = self.h;
        let unit_e8 = b.c_i32(0x7f7f_7f7f);
        let h_zero = b.cmp(CmpPred::Eq, CmpTy::I32, h, Opnd::I32(0));
        let mut out = Vec::with_capacity(32);
        if self.fp4 {
            for f in 0..4usize {
                let sc_src = my_scales[f >> 1];
                let sc8 = b.frag_slice(Opnd::Val(sc_src), ((f & 1) * 2) as u8, 2);
                let sc_bf = b.dequant_pk8_bf16(true, sc8, unit_e8, 0);
                let sb0 = b.frag_slice(Opnd::Val(sc_bf), 0, 1);
                let sb1 = b.frag_slice(Opnd::Val(sc_bf), 1, 1);
                let sb2 = b.frag_slice(Opnd::Val(sc_bf), 2, 1);
                let sb3 = b.frag_slice(Opnd::Val(sc_bf), 3, 1);
                let sp_lo = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(h_zero), a: Opnd::Val(sb0), b: Opnd::Val(sb1) });
                let sp_hi = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(h_zero), a: Opnd::Val(sb2), b: Opnd::Val(sb3) });
                for half in 0..2usize {
                    let sp = if half == 0 { sp_lo } else { sp_hi };
                    for c in 0..4usize {
                        let dw = b.frag_slice(Opnd::Val(my_kf[f]), (half * 4 + c) as u8, 1);
                        let raw4 = b.dequant_pk8_bf16(false, dw, unit_e8, 0);
                        let mut scaled_dws = [Opnd::I32(0); 4];
                        for d in 0..4u8 {
                            let u = b.frag_slice(Opnd::Val(raw4), d, 1);
                            let mul = if c < 2 {
                                b.pk_mul_bf16(u, sp, [0, 0], [1, 0])
                            } else {
                                b.pk_mul_bf16(u, sp, [0, 1], [1, 1])
                            };
                            scaled_dws[d as usize] = Opnd::Val(mul);
                        }
                        let out4 = b.frag_cat(&scaled_dws);
                        out.push(((f * 256 + half * 128 + c * 16) as i32, out4));
                    }
                }
            }
        } else {
            let sc4 = my_scales[0];
            for f in 0..4usize {
                let sf_dw = b.frag_slice(Opnd::Val(sc4), f as u8, 1);
                for c in 0..4usize {
                    let sel = (((c & 1) << 2) | (c & 2)) as u8;
                    for sub in 0..2usize {
                        let src2 = b.frag_slice(Opnd::Val(my_kf[f]), (c * 4 + sub * 2) as u8, 2);
                        let bf4 = b.dequant_pk8_bf16(true, src2, sf_dw, sel);
                        out.push(((f * 256 + c * 64 + sub * 16) as i32, bf4));
                    }
                }
            }
        }
        out
    }

    fn store_v_frags(&self, b: &mut FnBuilder, frags: &[(i32, ValueId)], vpa_slot: &SlotIdx) {
        let h = self.h;
        let vs = self.v_tile.at(vpa_slot);
        let h_stride = if self.fp4 { 64 } else { 32 };
        let vw_h = b.bind_i32(vs.base() + ev(self.v_write_off) + ev(h) * h_stride);
        vs.write(b, |b| {
            for &(off, val) in frags {
                let addr = b.add_i32(vw_h, Opnd::I32(off));
                b.store_lds(addr, val, MemTy::B128, false);
            }
        });
    }

    fn load_pa_and_rescale(&self, b: &mut FnBuilder, vpa_slot: &SlotIdx, o_vars: &[VarId]) -> Vec<[ValueId; 2]> {
        let (m, lane) = (self.m, self.lane);
        let ps = self.p_tile.at(vpa_slot);
        let p_all: Vec<[ValueId; 2]> = ps.read(b, |b| {
            let p_lane_base = b.bind_i32(ps.base() + ev(lane) * P_LANE_STRIDE);
            (0..O_HG)
                .map(|hg| {
                    let hg_off = (hg as i32) * P_WAVE_STRIDE;
                    [0, 1].map(|e| {
                        let a0 = b.add_i32(p_lane_base, Opnd::I32(hg_off + (e * 32) as i32));
                        let a1 = b.add_i32(p_lane_base, Opnd::I32(hg_off + (e * 32 + 16) as i32));
                        let lo4 = b.load_lds_b128(a0);
                        let hi4 = b.load_lds_b128(a1);
                        b.frag_cat(&[Opnd::Val(lo4), Opnd::Val(hi4)])
                    })
                })
                .collect()
        });
        let aslot = self.a_tile.at(vpa_slot);
        let alphas: Vec<ValueId> = aslot.read(b, |b| {
            let am_base = b.bind_i32(aslot.base() + ev(m) * 4);
            (0..O_HG)
                .map(|hg| {
                    let ar = b.add_i32(am_base, Opnd::I32((hg as i32) * 64));
                    let u = b.load_lds_b32(ar);
                    f32_of(b, u)
                })
                .collect()
        });

        let u0 = b.bitcast_i32(Opnd::Val(alphas[0]));
        let u1 = b.bitcast_i32(Opnd::Val(alphas[1]));
        let u2 = b.bitcast_i32(Opnd::Val(alphas[2]));
        let u3 = b.bitcast_i32(Opnd::Val(alphas[3]));
        let min01 = b.min_i32(Opnd::Val(u0), Opnd::Val(u1));
        let min23 = b.min_i32(Opnd::Val(u2), Opnd::Val(u3));
        let min_u = b.min_i32(Opnd::Val(min01), Opnd::Val(min23));
        let ch_any = b.cmp(CmpPred::Lt, CmpTy::I32, min_u, Opnd::I32(0x3f80_0000));
        let any_rescale = b.let_(Op::AnyLane(Opnd::Val(ch_any)));
        b.begin_if(any_rescale);
        for hg in 0..O_HG {
            let ap = b.let_(Op::Frag2Dup(Opnd::Val(alphas[hg])));
            for nt in 0..O_DT {
                let o_var = o_vars[hg * O_DT + nt];
                for r in 0..4u8 {
                    b.var_pk_mul(o_var, 2 * r, ap);
                }
            }
        }
        b.end_if();
        p_all
    }

    fn load_v_half(&self, b: &mut FnBuilder, vpa_slot: &SlotIdx, e: i32) -> Vec<ValueId> {
        let w = self.w;
        let vs = self.v_tile.at(vpa_slot);
        let vr_base = b.bind_i32(vs.base() + ev(self.v_read_off) + ev(w) * 256);
        vs.read(b, |b| {
            (0..O_DT as i32)
                .map(|nt| {
                    let a0 = b.add_i32(vr_base, Opnd::I32((2 * e) * 16 * V_BF16_ROW + 32 * nt));
                    let a1 = b.add_i32(vr_base, Opnd::I32((2 * e + 1) * 16 * V_BF16_ROW + 32 * nt));
                    let h0 = b.load_lds_tr16_b128(a0);
                    let h1 = b.load_lds_tr16_b128(a1);
                    b.frag_cat(&[Opnd::Val(h0), Opnd::Val(h1)])
                })
                .collect()
        })
    }

    fn emit_pv_only(&self, b: &mut FnBuilder, vpa_slot: &SlotIdx, o_vars: &[VarId]) {
        let p_all = self.load_pa_and_rescale(b, vpa_slot, o_vars);
        for e in 0..2i32 {
            let fvs = self.load_v_half(b, vpa_slot, e);
            for hg in 0..O_HG {
                for nt in 0..O_DT {
                    let o_var = o_vars[hg * O_DT + nt];
                    let d = b.wmma(WmmaKind::Bf16_16x16x32, fvs[nt], p_all[hg][e as usize], Some(Opnd::Var(o_var)));
                    b.set_var(o_var, Opnd::Val(d));
                }
            }
        }
    }
}

impl PipeBody for V41StreamBody {
    fn set_ring_depth(&mut self, slots: u8) {
        self.depth = slots;
    }

    fn stage_tile0(&mut self, b: &mut FnBuilder, _role: Role, slot: &SlotIdx) {
        let idx0 = self.load_idx(b, &amdgpu_dsl::I32::c(0));
        if self.depth == 2 {
            let idx1 = self.load_idx(b, &amdgpu_dsl::I32::c(PAGE));
            self.idx_init = Some(idx1);
        }
        self.issue_gather(b, idx0, slot);
    }

    fn stage(&mut self, b: &mut FnBuilder, _role: Role, key0: &amdgpu_dsl::I32, slot: &SlotIdx) {
        if self.vars.is_empty() {
            // Non-lazy prologue stage `k` (`1 <= k < depth - 1`, e.g. `k = 1` for `depth = 3`).
            let idx_v = self.load_idx(b, key0);
            let next_key = key0.clone() + PAGE;
            let idx_pref = self.load_idx(b, &next_key);
            self.idx_init = Some(idx_pref);
            self.issue_gather(b, idx_v, slot);
        } else if self.vars.len() > VARS {
            let idx_cur = b.add_i32(Opnd::Var(self.vars[VARS]), Opnd::I32(0));
            b.assume_trusted(
                idx_cur,
                Ext::c(0),
                Ext::sym(self.pool_sym) - Ext::c(1),
                "loop-carried prefetched CSR index lies in 0..pool_rows",
            );
            self.issue_gather(b, idx_cur, slot);
            let next_key = key0.clone() + PAGE;
            let idx_nxt = self.load_idx(b, &next_key);
            self.idx_pending = Some(idx_nxt);
        } else {
            let idx_v = self.load_idx(b, key0);
            self.issue_gather(b, idx_v, slot);
        }
    }

    fn stage_complete(&mut self, b: &mut FnBuilder, _role: Role, _slot: &SlotIdx) {
        let ahead = (self.depth as i32 - 2).max(0);
        b.wait_tensor((ahead * 2) as u8);
        b.wait_counter(WaitCtr::Async, ahead as u8);
    }

    fn stage_complete_keep(&mut self, b: &mut FnBuilder, _role: Role, _slot: &SlotIdx, keep: u8) {
        b.wait_tensor(keep * 2);
        b.wait_counter(WaitCtr::Async, keep);
    }

    fn prologue_compute(&mut self, _b: &mut FnBuilder, _role: Role, _t0: &TileIt) {}

    fn loop_state(&mut self, _b: &mut FnBuilder) -> Vec<(DType, Opnd)> {
        let mut st = vec![(DType::F32, Opnd::Var(self.init_vars[0])), (DType::F32, Opnd::Var(self.init_vars[1]))];
        for k in 0..O_TILES {
            st.push((DType::Frag8, Opnd::Var(self.init_vars[2 + k])));
        }
        if let Some(idx_init) = self.idx_init {
            st.push((DType::I32, Opnd::Val(idx_init)));
        }
        st
    }

    fn bind_state(&mut self, vars: &[VarId]) {
        self.vars = vars.to_vec();
    }

    fn window(&mut self, b: &mut FnBuilder, _role: Role, t: &TileIt) {
        let tix = SlotIdx::new(Opnd::I32(0), t.it);
        let (s_blocks, my_kf, my_scales) = self.emit_qk_part(b, &t.cur, &t.cur);
        self.emit_softmax_store(b, &s_blocks, &t.key0(), t.masked, self.vars[0], self.vars[1], &tix);
        let v_frags = self.emit_v_dequant_frags(b, &my_kf, &my_scales);
        self.store_v_frags(b, &v_frags, &tix);
        b.wait_lds(0);
        b.barrier();
        let o_vars = self.vars[2..2 + O_TILES].to_vec();
        self.emit_pv_only(b, &tix, &o_vars);
        if let Some(idx_nxt) = self.idx_pending.take() {
            b.set_var(self.vars[VARS], Opnd::Val(idx_nxt));
        }
    }
}

trait AsVal {
    fn as_val_or_panic(self) -> ValueId;
}
impl AsVal for Opnd {
    fn as_val_or_panic(self) -> ValueId {
        match self {
            Opnd::Val(v) => v,
            _ => unreachable!("expected ValueId operand"),
        }
    }
}

/// Build a composable `gfx1250` MLA v4.1 sparse prefill/decode kernel (`mla_v41_g1250_qh64_{a8w4,a8w8}[_c]`).
pub fn build_v41(name: &str, cfg: V41Cfg) -> Function {
    let mut b = FnBuilder::new(name, THREADS);
    b.compile_profile(amdgpu_dsl::CompileProfile::Gemm);

    // ---- 1) Exact 120-byte `MlaV41FusedArgs` ABI & host contract ----
    for (nm, off) in [
        ("q", abi::Q),
        ("q_scale", abi::Q_SCALE),
        ("unified_kv", abi::UKV),
        ("unified_kv_scale", abi::UKV_SCALE),
        ("kv", abi::KV),
        ("kv_scale", abi::KV_SCALE),
        ("attn_sink", abi::ATTN_SINK),
        ("out", abi::OUT),
        ("kv_indptr_prefix", abi::INDPTR_PREFIX),
        ("kv_indices_prefix", abi::INDICES_PREFIX),
        ("kv_indptr_extend", abi::INDPTR_EXTEND),
        ("kv_indices_extend", abi::INDICES_EXTEND),
    ] {
        b.arg(nm, DType::Ptr, off, 8);
    }
    b.arg("softmax_scale", DType::F32, abi::SOFTMAX_SCALE, 4);
    b.arg("passes", DType::I32, abi::PASSES, 4);
    b.arg("partial_r", DType::Ptr, abi::PARTIAL_R, 8);
    b.arg("partial_lse", DType::Ptr, abi::PARTIAL_LSE, 8);

    b.sym_range("NQ", 1, if cfg.cluster { 1000 } else { 16384 });
    b.grid_is(1, Ext::sym("NQ"));
    b.sym_range("PC", 0, 1 << 24);
    b.sym_range("PS", 0, 1 << 24);
    b.sym_range("NNZP", 0, 1 << 30);
    b.sym_range("NNZE", 0, 1 << 30);
    if cfg.cluster {
        b.ka_range(abi::PASSES, 2, 16);
        b.ka_is(abi::PASSES, Ext::grid_x());
    } else {
        b.ka_range(abi::PASSES, 1, 1);
        b.ka_is(abi::PASSES, Ext::c(1));
    }

    b.arg_tensor("q", Ext::grid_y() * Ext::c((QH * D) as i64));
    b.arg_tensor("q_scale", Ext::grid_y() * Ext::c((QH * 16) as i64));
    b.arg_tensor("unified_kv", Ext::sym("PC") * Ext::c(if cfg.a8w4 { 256 } else { 512 }));
    b.arg_tensor("unified_kv_scale", Ext::sym("PC") * Ext::c(if cfg.a8w4 { 32 } else { 16 }));
    b.arg_tensor("kv", Ext::sym("PS") * Ext::c(512));
    b.arg_tensor("kv_scale", Ext::sym("PS") * Ext::c(16));
    b.arg_tensor("attn_sink", Ext::c(64 * 4));
    b.arg_tensor("out", Ext::grid_y() * Ext::c((QH * D * 2) as i64));
    b.arg_tensor("kv_indptr_prefix", (Ext::grid_y() + Ext::c(1)) * Ext::c(4));
    b.arg_tensor("kv_indices_prefix", Ext::sym("NNZP") * Ext::c(4));
    b.arg_tensor("kv_indptr_extend", (Ext::grid_y() + Ext::c(1)) * Ext::c(4));
    b.arg_tensor("kv_indices_extend", Ext::sym("NNZE") * Ext::c(4));
    if cfg.cluster {
        let ws_r_bytes = Ext::grid_y() * Ext::grid_x() * Ext::c(65 * 512 * 4);
        let ws_l_bytes = Ext::grid_y() * Ext::grid_x() * Ext::c(64 * 4);
        b.arg_tensor("partial_r", ws_r_bytes.clone());
        b.arg_tensor("partial_lse", ws_l_bytes.clone());
        b.buf_region("ws_r", "partial_r", Ext::c(0), ws_r_bytes);
        b.buf_region("ws_l", "partial_lse", Ext::c(0), ws_l_bytes);
        b.buf_trust(
            "ws_r",
            "hardware cluster=(S,1,1): all S splits of token n_idx reside in one SE, publish SCOPE_SE stores, wait Storecnt(0) + WG barrier + cluster_barrier (-3) before S-way head-partitioned SCOPE_SE loads",
        );
        b.buf_trust(
            "ws_l",
            "hardware cluster=(S,1,1): all S splits of token n_idx reside in one SE, publish SCOPE_SE LSE stores, wait Storecnt(0) + WG barrier + cluster_barrier (-3) before S-way head-partitioned LSE loads",
        );
    } else {
        b.arg_tensor("partial_r", Ext::c(0));
        b.arg_tensor("partial_lse", Ext::c(0));
    }

    // ---- 2) Disjoint ring + phase-overlaid V/P/A LDS layout (`<= 240 KiB < 320 KiB` on both `a8w4` and `a8w8`) ----
    let mut lds = LdsPlan::new();
    let slots = cfg.slots as u32;
    let csa_slot_bytes = if cfg.a8w4 { CSA_F4_SLOT } else { KV_F8_SLOT };
    let kv_csa = lds.ring("KV_CSA", csa_slot_bytes as i64, slots, Layout::Linear);
    let sc_csa = lds.ring("SC_CSA", SC_SLOT as i64, slots, Layout::Linear);
    let kv_swa = lds.ring("KV_SWA", KV_F8_SLOT as i64, slots, Layout::Linear);
    let sc_swa = lds.ring("SC_SWA", SC_SLOT as i64, slots, Layout::Linear);
    let v_csa = lds.tile("V_CSA", V_BF16_BYTES, Layout::Linear);
    let p_csa = lds.tile("P_CSA", P_EXCH_BYTES, Layout::Linear);
    let a_csa = lds.tile("A_CSA", A_EXCH_BYTES, Layout::Linear);
    let v_swa = lds.tile_over("V_SWA", V_BF16_BYTES, &[&v_csa]);
    let p_swa = lds.tile_over("P_SWA", P_EXCH_BYTES, &[&p_csa]);
    let a_swa = lds.tile_over("A_SWA", A_EXCH_BYTES, &[&a_csa]);
    let a_fin = lds.tile_over("A_FIN", A_EXCH_BYTES, &[&a_csa, &a_swa]);
    lds.commit(&mut b);

    // ---- 3) Workgroup / cluster / lane coordinates & CSR bounds ----
    let kp = |b: &mut FnBuilder, off: u32| b.let_(Op::KernargPtr { offset: off });
    let (pq, pqs, pukv, pukvs, pkv, pkvs) = (
        kp(&mut b, abi::Q),
        kp(&mut b, abi::Q_SCALE),
        kp(&mut b, abi::UKV),
        kp(&mut b, abi::UKV_SCALE),
        kp(&mut b, abi::KV),
        kp(&mut b, abi::KV_SCALE),
    );
    let (psink, pout, pind_p, pidx_p, pind_e, pidx_e) = (
        kp(&mut b, abi::ATTN_SINK),
        kp(&mut b, abi::OUT),
        kp(&mut b, abi::INDPTR_PREFIX),
        kp(&mut b, abi::INDICES_PREFIX),
        kp(&mut b, abi::INDPTR_EXTEND),
        kp(&mut b, abi::INDICES_EXTEND),
    );
    let passes = b.let_(Op::KernargI32 { offset: abi::PASSES });
    let (split_idx, n_idx) = if cfg.cluster {
        let t6 = b.let_(Op::ReadTtmp { idx: 6 });
        let t7 = b.let_(Op::ReadTtmp { idx: 7 });
        let wx = b.let_(Op::AndI32(Opnd::Val(t6), Opnd::I32(15)));
        let ny = b.let_(Op::AndI32(Opnd::Val(t7), Opnd::I32(0xffff)));
        b.assume_trusted(wx, Ext::c(0), Ext::grid_x() - Ext::c(1), "cluster position x < passes = grid.x (TTMP6[3:0])");
        b.assume_trusted(ny, Ext::c(0), Ext::grid_y() - Ext::c(1), "query token index = TTMP7[15:0] < grid.y (cluster_y == 1)");
        (wx, ny)
    } else {
        (b.c_i32(0), b.let_(Op::WorkgroupIdY))
    };

    let tid = b.let_(Op::WorkitemId);
    let lane = b.let_(Op::AndI32(Opnd::Val(tid), Opnd::I32(31)));
    let wv = b.let_(Op::LshrI32(Opnd::Val(tid), Opnd::I32(5)));
    let w = b.read_first_lane(wv);
    let m = b.let_(Op::AndI32(Opnd::Val(lane), Opnd::I32(15)));
    let h = b.let_(Op::LshrI32(Opnd::Val(lane), Opnd::I32(4)));

    let sc_raw = b.let_(Op::KernargI32 { offset: abi::SOFTMAX_SCALE });
    let sc_f = b.let_(Op::BitcastF32(Opnd::Val(sc_raw)));
    let log2e = b.c_f32(std::f32::consts::LOG2_E);
    let scale_b2 = b.mul_f32(sc_f, log2e);

    // Load CSR indptrs `[ps, pe)` and `[es, ee)` for query token `n_idx`.
    let ld_scalar_i32 = |b: &mut FnBuilder, base: ValueId, byte_off: ValueId| -> ValueId {
        let p = b.let_(Op::PtrAdd { base: Opnd::Val(base), byte_off: Opnd::Val(byte_off) });
        b.let_(Op::LoadScalar { base: Opnd::Val(p), byte_off: 0 })
    };
    let n_off0 = b.let_(Op::ShlI32(Opnd::Val(n_idx), Opnd::I32(2)));
    let n_off1 = b.add_i32(n_off0, Opnd::I32(4));
    let ps = ld_scalar_i32(&mut b, pind_p, n_off0);
    let pe = ld_scalar_i32(&mut b, pind_p, n_off1);
    let es = ld_scalar_i32(&mut b, pind_e, n_off0);
    let ee = ld_scalar_i32(&mut b, pind_e, n_off1);
    b.assume_trusted(ps, Ext::c(0), Ext::sym("NNZP"), "host CSR contract: 0 <= kv_indptr_prefix[n] <= NNZP");
    b.assume_trusted(pe, Ext::c(0), Ext::sym("NNZP"), "host CSR contract: 0 <= kv_indptr_prefix[n+1] <= NNZP");
    b.assume_trusted(es, Ext::c(0), Ext::sym("NNZE"), "host CSR contract: 0 <= kv_indptr_extend[n] <= NNZE");
    b.assume_trusted(ee, Ext::c(0), Ext::sym("NNZE"), "host CSR contract: 0 <= kv_indptr_extend[n+1] <= NNZE");

    let nnz_p = b.bind_i32((ev(pe) - ev(ps)).max(0).min(65536));
    let nnz_e = b.bind_i32((ev(ee) - ev(es)).max(0).min(65536));

    // Partition prefix and extend 64-row tiles across `passes` splits (reverse split order on extend balances tail splits).
    let (p_lo, csa_len, e_lo, swa_len) = if cfg.cluster {
        let ntiles_p = b.bind_i32((ev(nnz_p) + 63) >> 6);
        let ntiles_e = b.bind_i32((ev(nnz_e) + 63) >> 6);
        let p_tps0 = ceil_div_small(&mut b, ntiles_p, passes);
        let e_tps0 = ceil_div_small(&mut b, ntiles_e, passes);
        let p_tps = b.bind_i32(ev(p_tps0).max(0).min(1024));
        let e_tps = b.bind_i32(ev(e_tps0).max(0).min(1024));
        let p_lo_raw = b.bind_i32(ev(split_idx) * ev(p_tps) * 64);
        let p_hi_raw = b.bind_i32((ev(split_idx) + 1) * ev(p_tps) * 64);
        let p_lo = b.let_(Op::MinI32(Opnd::Val(p_lo_raw), Opnd::Val(nnz_p)));
        let p_hi = b.let_(Op::MinI32(Opnd::Val(p_hi_raw), Opnd::Val(nnz_p)));
        let csa_len = b.bind_i32((ev(p_hi) - ev(p_lo)).max(0));

        let rev_s = b.bind_i32(ev(passes) - 1 - ev(split_idx));
        let e_lo_raw = b.bind_i32(ev(rev_s) * ev(e_tps) * 64);
        let e_hi_raw = b.bind_i32((ev(rev_s) + 1) * ev(e_tps) * 64);
        let e_lo = b.let_(Op::MinI32(Opnd::Val(e_lo_raw), Opnd::Val(nnz_e)));
        let e_hi = b.let_(Op::MinI32(Opnd::Val(e_hi_raw), Opnd::Val(nnz_e)));
        let swa_len = b.bind_i32((ev(e_hi) - ev(e_lo)).max(0));
        (p_lo, csa_len, e_lo, swa_len)
    } else {
        let z = b.c_i32(0);
        (z, nnz_p, z, nnz_e)
    };

    // ---- 4) Stage `move.mla_q_load`: load Q (`4 x Frag16`) + `q_scale` (E8M0 & duplicated scale16 pairs) straight into registers ----
    let q_sv: StageVal;
    let (q_frags, qs_f8, qs_f4): (Vec<ValueId>, Vec<ValueId>, Vec<ValueId>);
    {
        let mut u = Units::new();
        let (_, all_q) = u.capture(&mut b, "q_load_v41", |b| {
            let head = b.bind_i32(ev(n_idx) * QH + ev(w) * 16 + ev(m));
            let q_off = b.bind_i32(ev(head) * D + ev(h) * 16);
            let pqr = b.let_(Op::PtrAdd { base: Opnd::Val(pq), byte_off: Opnd::Val(q_off) });
            let qf: Vec<ValueId> = (0..4u32)
                .map(|f| {
                    let parts: Vec<Opnd> = (0..4u32).map(|c| Opnd::Val(b.load_global(pqr, 128 * f + 32 * c, MemTy::B128))).collect();
                    b.frag_cat(&parts)
                })
                .collect();
            let qs_off = b.bind_i32(ev(head) * 16);
            let pqsr = b.let_(Op::PtrAdd { base: Opnd::Val(pqs), byte_off: Opnd::Val(qs_off) });
            let qs_vec = b.load_global(pqsr, 0, MemTy::B128);
            let mut out = qf;
            for f in 0..4u8 {
                let s32 = b.frag_slice(Opnd::Val(qs_vec), f, 1);
                out.push(s32);
            }
            for f in 0..4usize {
                let s32 = out[4 + f];
                let lo = b.let_(Op::PermB32(Opnd::Val(s32), Opnd::Val(s32), Opnd::I32(0x0101_0000)));
                let hi = b.let_(Op::PermB32(Opnd::Val(s32), Opnd::Val(s32), Opnd::I32(0x0303_0202)));
                out.push(b.frag2(lo, hi));
            }
            out
        });
        q_frags = all_q[0..4].to_vec();
        qs_f8 = all_q[4..8].to_vec();
        qs_f4 = all_q[8..12].to_vec();
        q_sv = sval("q", all_q, 8);
        StageInst::new("move.mla_q_load", Prim::M, "mla.q_load", contract(), u)
            .param("qtiles", 4)
            .param("rows", 16)
            .param("form", "v41")
            .handover({
                let sv = q_sv.clone();
                move |_b| (vec![sv.clone()], Vec::new())
            })
            .emit(&mut b);
    }

    // Static group-1 TDM 2D Gather descriptors (`0x7fff_ffff` tensor height so hardware never prematurely clips valid 32-bit gather indices).
    let max_dim1 = Opnd::I32(0x7fff_ffff);
    let g1_csa = if cfg.a8w4 {
        let tile = TensorTile { data_size: 1, tensor_dim: [Opnd::I32(256), max_dim1], stride0: Opnd::I32(256), tile: [256, 8], pad: Some((64, 4)), wg_mask: 0 };
        b.tensor_desc_2d(&tile, Opnd::Val(pukv), Opnd::I32(0), Opnd::I32(0)).1
    } else {
        let tile = TensorTile { data_size: 1, tensor_dim: [Opnd::I32(512), max_dim1], stride0: Opnd::I32(512), tile: [512, 8], pad: Some((128, 4)), wg_mask: 0 };
        b.tensor_desc_2d(&tile, Opnd::Val(pukv), Opnd::I32(0), Opnd::I32(0)).1
    };
    let g1_swa = {
        let tile = TensorTile { data_size: 1, tensor_dim: [Opnd::I32(512), max_dim1], stride0: Opnd::I32(512), tile: [512, 8], pad: Some((128, 4)), wg_mask: 0 };
        b.tensor_desc_2d(&tile, Opnd::Val(pkv), Opnd::I32(0), Opnd::I32(0)).1
    };

    let k_lds_csa = b.bind_i32(ev(m) * (if cfg.a8w4 { CSA_F4_ROW } else { KV_F8_ROW }) + ev(h) * 16);
    let k_lds_swa = b.bind_i32(ev(m) * KV_F8_ROW + ev(h) * 16);
    let v_write_off = b.bind_i32((ev(w) * 16 + ev(m)) * V_BF16_ROW);
    let v_read_off = b.bind_i32(((ev(lane) >> 4) * 8 + (ev(lane) & 7)) * V_BF16_ROW + ((ev(lane) >> 3) & 1) * 16);

    // ---- 5) Stage `mma.mla_v41`: pipelined CSA (`a8w4`/`a8w8`) + SWA (`a8w8`) loops sharing `(m, l, O)` ----
    let state_sv: StageVal;
    {
        let mut u = Units::new();
        let (_, st) = u.capture(&mut b, "mainloop_v41", |b| {
            let ninf = b.c_f32(f32::NEG_INFINITY);
            let zf = b.c_f32(0.0);
            let mut init_decls = vec![(DType::F32, Opnd::Val(ninf)), (DType::F32, Opnd::Val(zf))];
            for _ in 0..O_TILES {
                let z8 = b.frag_cat(&[Opnd::I32(0); 8]);
                init_decls.push((DType::Frag8, Opnd::Val(z8)));
            }
            let outer_vars = b.declare_vars(&init_decls);

            // (a) Prefix CSA stream (`csa_len > 0`)
            let has_csa = b.cmp(CmpPred::Gt, CmpTy::I32, csa_len, Opnd::I32(0));
            b.begin_if(has_csa);
            {
                let one_pc = b.c_i32(1);
                b.assume_trusted(one_pc, Ext::c(1), Ext::sym("PC"), "non-empty prefix CSR implies PC >= 1");
                b.assume_trusted(pe, Ext::c(1), Ext::sym("NNZP"), "non-empty prefix CSR implies 1 <= indptr[n+1] <= NNZP");
                let n_csa = b.bind_i32(((ev(csa_len) + 63) >> 6).max(1));
                let mut body = V41StreamBody {
                    fp4: cfg.a8w4,
                    lazy: cfg.lazy,
                    depth: cfg.slots,
                    kv_ring: kv_csa.clone(),
                    sc_ring: sc_csa.clone(),
                    v_tile: v_csa.clone(),
                    p_tile: p_csa.clone(),
                    a_tile: a_csa.clone(),
                    p_data: pukv,
                    p_scale: pukvs,
                    p_indices: pidx_p,
                    csr_start: ps,
                    csr_end: pe,
                    slice_off: p_lo,
                    slice_len: csa_len,
                    g1_gather: g1_csa,
                    tid,
                    w,
                    lane,
                    m,
                    h,
                    k_lds_off: k_lds_csa,
                    v_write_off,
                    v_read_off,
                    q_frags: q_frags.clone(),
                    qs_f8: qs_f8.clone(),
                    qs_f4: qs_f4.clone(),
                    scale_b2,
                    pool_sym: "PC",
                    init_vars: outer_vars.clone(),
                    vars: Vec::new(),
                    idx_init: None,
                    idx_pending: None,
                };
                let mut pipe = Pipeline::new(Cadence::OneWindow, n_csa, csa_len, PAGE, Ext::c(1024));
                pipe.slots = cfg.slots;
                pipe.lazy_prologue = false;
                pipe.scalar_exit = true;
                pipe.run(b, Role::All, &mut body);
                b.wait_tensor(0);
                b.wait_counter(WaitCtr::Async, 0);
                b.wait_lds(0);
                b.barrier();
                let mv = b.add_f32(Opnd::Var(body.vars[0]), Opnd::F32(0.0));
                let lv = b.add_f32(Opnd::Var(body.vars[1]), Opnd::F32(0.0));
                b.set_var(outer_vars[0], Opnd::Val(mv));
                b.set_var(outer_vars[1], Opnd::Val(lv));
                for k in 0..O_TILES {
                    let ov = b.frag_slice(Opnd::Var(body.vars[2 + k]), 0, 8);
                    b.set_var(outer_vars[2 + k], Opnd::Val(ov));
                }
            }
            b.end_if();

            // (b) Extend SWA stream (`swa_len > 0`)
            let has_swa = b.cmp(CmpPred::Gt, CmpTy::I32, swa_len, Opnd::I32(0));
            b.begin_if(has_swa);
            {
                let one_ps = b.c_i32(1);
                b.assume_trusted(one_ps, Ext::c(1), Ext::sym("PS"), "non-empty extend CSR implies PS >= 1");
                b.assume_trusted(ee, Ext::c(1), Ext::sym("NNZE"), "non-empty extend CSR implies 1 <= indptr_extend[n+1] <= NNZE");
                let n_swa = b.bind_i32(((ev(swa_len) + 63) >> 6).max(1));
                let mut body = V41StreamBody {
                    fp4: false,
                    lazy: cfg.lazy,
                    depth: cfg.slots,
                    kv_ring: kv_swa.clone(),
                    sc_ring: sc_swa.clone(),
                    v_tile: v_swa.clone(),
                    p_tile: p_swa.clone(),
                    a_tile: a_swa.clone(),
                    p_data: pkv,
                    p_scale: pkvs,
                    p_indices: pidx_e,
                    csr_start: es,
                    csr_end: ee,
                    slice_off: e_lo,
                    slice_len: swa_len,
                    g1_gather: g1_swa,
                    tid,
                    w,
                    lane,
                    m,
                    h,
                    k_lds_off: k_lds_swa,
                    v_write_off,
                    v_read_off,
                    q_frags: q_frags.clone(),
                    qs_f8: qs_f8.clone(),
                    qs_f4: qs_f4.clone(),
                    scale_b2,
                    pool_sym: "PS",
                    init_vars: outer_vars.clone(),
                    vars: Vec::new(),
                    idx_init: None,
                    idx_pending: None,
                };
                let mut pipe = Pipeline::new(Cadence::OneWindow, n_swa, swa_len, PAGE, Ext::c(1024));
                pipe.slots = cfg.slots;
                pipe.lazy_prologue = false;
                pipe.scalar_exit = true;
                pipe.run(b, Role::All, &mut body);
                b.wait_tensor(0);
                b.wait_counter(WaitCtr::Async, 0);
                b.wait_lds(0);
                b.barrier();
                let mv = b.add_f32(Opnd::Var(body.vars[0]), Opnd::F32(0.0));
                let lv = b.add_f32(Opnd::Var(body.vars[1]), Opnd::F32(0.0));
                b.set_var(outer_vars[0], Opnd::Val(mv));
                b.set_var(outer_vars[1], Opnd::Val(lv));
                for k in 0..O_TILES {
                    let ov = b.frag_slice(Opnd::Var(body.vars[2 + k]), 0, 8);
                    b.set_var(outer_vars[2 + k], Opnd::Val(ov));
                }
            }
            b.end_if();

            let mut out = Vec::with_capacity(VARS);
            out.push(b.add_f32(Opnd::Var(outer_vars[0]), Opnd::F32(0.0)));
            out.push(b.add_f32(Opnd::Var(outer_vars[1]), Opnd::F32(0.0)));
            for k in 0..O_TILES {
                out.push(b.frag_slice(Opnd::Var(outer_vars[2 + k]), 0, 8));
            }
            out
        });
        state_sv = sval("state", st, 32);
        StageInst::new("mma.mla_v41", Prim::A, "mla.mainloop", contract_in(vec![q_sv.clone()]), u)
            .param("prec", if cfg.a8w4 { "a8w4" } else { "a8w8" })
            .param("slots", cfg.slots as i64)
            .param("producer", "move.mla_kv_gather")
            .handover({
                let sv = state_sv.clone();
                move |_b| (vec![sv.clone()], Vec::new())
            })
            .emit(&mut b);
    }

    // ---- 6) Stage `map.mla_finalize`: fold `attn_sink` (on split 0), compute natural-log LSE, and normalize `O` ----
    let fin_sv: StageVal;
    {
        let mut u = Units::new();
        let (_, fin_vals) = u.capture(&mut b, "finalize_v41", |b| {
            let ninf = b.c_f32(f32::NEG_INFINITY);
            let zero_f = b.c_f32(0.0);
            let one_f = b.c_f32(1.0);
            let m_tok = state_sv.values[0];
            let l_sum = half_sum(b, Opnd::Val(state_sv.values[1]));

            // Fold `attn_sink[16 * w + m]` into split 0's denominator (for `S > 1`, splits `1..S-1` treat sink as `-inf`).
            let sink_off = b.bind_i32((ev(w) * 16 + ev(m)) * 4);
            let psink_h = b.let_(Op::PtrAdd { base: Opnd::Val(psink), byte_off: Opnd::Val(sink_off) });
            let sink_raw = b.load_global(psink_h, 0, MemTy::B32);
            let sink_f = f32_of(b, sink_raw);
            let sink_eff = if cfg.cluster {
                let is_s0 = b.cmp(CmpPred::Eq, CmpTy::I32, split_idx, Opnd::I32(0));
                b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(is_s0), a: Opnd::Val(sink_f), b: Opnd::Val(ninf) })
            } else {
                sink_f
            };
            let sink_b2 = b.mul_f32(sink_eff, log2e);
            let m_comb = b.max_f32(m_tok, sink_b2);
            let tok_ok = b.cmp(CmpPred::Gt, CmpTy::F32, m_tok, Opnd::Val(ninf));
            let sink_ok = b.cmp(CmpPred::Gt, CmpTy::F32, sink_eff, Opnd::Val(ninf));
            let m_safe = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(tok_ok), a: Opnd::Val(m_comb), b: Opnd::Val(zero_f) });
            let dm_tok = b.sub_f32(m_tok, m_safe);
            let exp_tok = b.exp2_f32(dm_tok);
            let alpha_tok = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(tok_ok), a: Opnd::Val(exp_tok), b: Opnd::Val(zero_f) });

            let m_sink_safe = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(sink_ok), a: Opnd::Val(m_comb), b: Opnd::Val(zero_f) });
            let dm_sink = b.sub_f32(sink_b2, m_sink_safe);
            let exp_sink = b.exp2_f32(dm_sink);
            let w_sink = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(sink_ok), a: Opnd::Val(exp_sink), b: Opnd::Val(zero_f) });

            let l_scaled = b.mul_f32(l_sum, alpha_tok);
            let l_new = b.add_f32(l_scaled, w_sink);
            let pos_l = b.cmp(CmpPred::Gt, CmpTy::F32, l_new, Opnd::Val(zero_f));
            let l_safe = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(pos_l), a: Opnd::Val(l_new), b: Opnd::Val(one_f) });
            let rcp_l = b.rcp_f32(l_safe);
            let inv_raw = b.mul_f32(alpha_tok, rcp_l);
            let inv_denom = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(pos_l), a: Opnd::Val(inv_raw), b: Opnd::Val(zero_f) });

            let lg_l = b.log2_f32(l_safe);
            let lse_b2 = b.add_f32(m_comb, lg_l);
            let ln2 = b.c_f32(std::f32::consts::LN_2);
            let lse_raw = b.mul_f32(lse_b2, ln2);
            let lse = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(pos_l), a: Opnd::Val(lse_raw), b: Opnd::Val(ninf) });

            // Exchange `inv_denom` across the 4 head-groups so each wave normalizes its 128 dims of all 64 heads.
            let tix0 = SlotIdx::new(Opnd::I32(0), Opnd::I32(0));
            let aw = b.bind_i32(a_fin.base as i32 + (ev(w) * 16 + ev(m)) * 4);
            a_fin.at(&tix0).write(b, |b| b.store_lds(aw, inv_denom, MemTy::B32, false));
            b.wait_lds(0);
            b.barrier();
            let invs: Vec<ValueId> = a_fin.at(&tix0).read(b, |b| {
                (0..O_HG)
                    .map(|hg| {
                        let ar = b.bind_i32(a_fin.base as i32 + ((hg as i32) * 16 + ev(m)) * 4);
                        let ld = b.load_lds_b32(ar);
                        f32_of(b, ld)
                    })
                    .collect()
            });

            let mut out = vec![lse];
            for hg in 0..O_HG {
                let ip = b.let_(Op::Frag2Dup(Opnd::Val(invs[hg])));
                for nt in 0..O_DT {
                    let ov = state_sv.values[2 + hg * O_DT + nt];
                    let pairs: Vec<Opnd> = (0..4u8)
                        .map(|r| {
                            let p2 = b.frag_slice(Opnd::Val(ov), 2 * r, 2);
                            Opnd::Val(b.pk_mul_f32(p2, ip))
                        })
                        .collect();
                    out.push(b.frag_cat(&pairs));
                }
            }
            out
        });
        fin_sv = sval("finalized", fin_vals, 32);
        StageInst::new("map.mla_finalize", Prim::E, "mla.finalize", contract_in(vec![state_sv.clone()]), u)
            .param("dtype", if cfg.cluster { "f32 partial" } else { "bf16" })
            .param("form", "v41")
            .handover({
                let sv = fin_sv.clone();
                move |_b| (vec![sv.clone()], Vec::new())
            })
            .emit(&mut b);
    }

    // ---- 7) Stage `move.mla_o_store` (`S == 1`) or `reduce.mla_v41_cluster` (`S > 1`, cluster `(S, 1, 1)`) ----
    if !cfg.cluster {
        let mut u = Units::new();
        u.capture(&mut b, "o_store_v41", |b| {
            for hg in 0..O_HG {
                let head = b.bind_i32(ev(n_idx) * QH + (hg as i32) * 16 + ev(m));
                let col_base = b.bind_i32(ev(head) * (D * 2) + ev(w) * 256 + ev(h) * 16);
                let po = b.let_(Op::PtrAdd { base: Opnd::Val(pout), byte_off: Opnd::Val(col_base) });
                for nt in 0..O_DT {
                    let ov = fin_sv.values[1 + hg * O_DT + nt];
                    let dws: Vec<Opnd> = (0..4u8)
                        .map(|k| {
                            let s0 = b.frag_slice(Opnd::Val(ov), 2 * k, 1);
                            let s1 = b.frag_slice(Opnd::Val(ov), 2 * k + 1, 1);
                            let e0 = f32_of(b, s0);
                            let e1 = f32_of(b, s1);
                            Opnd::Val(b.cvt_pk_bf16_f32(e0, e1))
                        })
                        .collect();
                    let bf4 = b.frag_cat(&dws);
                    b.store_global(po, (nt as u32) * 32, bf4, MemTy::B128, false);
                }
            }
        });
        StageInst::new("move.mla_o_store", Prim::M, "mla.o_store", contract_in(vec![fin_sv]), u)
            .param("dtype", "bf16")
            .param("form", "v41")
            .emit(&mut b);
    } else {
        let mut u = Units::new();
        let se_pol = CachePolicy { sc0: true, sc1: false, nt: false };
        u.capture(&mut b, "cluster_reduce_v41", |b| {
            let pr = kp(b, abi::PARTIAL_R);
            let plse = kp(b, abi::PARTIAL_LSE);
            let split_slot = b.bind_i32(ev(n_idx) * ev(passes) + ev(split_idx));

            // 1) Store normalized partial `O [64, 512]` f32 (`[N, S, 65, 512]` stride) + `LSE [64]` f32 with `SCOPE_SE`.
            let lse_off = b.bind_i32((ev(split_slot) * QH + ev(w) * 16 + ev(m)) * 4);
            let pl = b.let_(Op::PtrAdd { base: Opnd::Val(plse), byte_off: Opnd::Val(lse_off) });
            b.buf_produce("ws_l", split_idx);
            b.store_global_c(pl, 0, fin_sv.values[0], MemTy::B32, false, se_pol);
            b.tile_end();

            b.buf_produce("ws_r", split_idx);
            for hg in 0..O_HG {
                let r_off = b.bind_i32((ev(split_slot) * 65 + (hg as i32) * 16 + ev(m)) * (D * 4) + ev(w) * 512 + ev(h) * 32);
                let pr_h = b.let_(Op::PtrAdd { base: Opnd::Val(pr), byte_off: Opnd::Val(r_off) });
                for nt in 0..O_DT {
                    let ov = fin_sv.values[1 + hg * O_DT + nt];
                    let lo4 = b.frag_slice(Opnd::Val(ov), 0, 4);
                    let hi4 = b.frag_slice(Opnd::Val(ov), 4, 4);
                    b.store_global_c(pr_h, (nt as u32) * 64, lo4, MemTy::B128, false, se_pol);
                    b.store_global_c(pr_h, (nt as u32) * 64 + 16, hi4, MemTy::B128, false, se_pol);
                }
            }
            b.tile_end();

            // 2) Drain stores to SE cache and synchronize all `S` workgroups of the `(S, 1, 1)` cluster.
            b.wait_counter(WaitCtr::Store, 0);
            b.barrier();
            b.cluster_barrier();

            // 3) 4-wave x S-CTA head-partitioned + 4-split batched reduction (`16x` fewer L2 round-trips, zero SMEM->VMEM XCNT stalls):
            //    worker `(split_idx * 4 + w)` reduces heads `hd = worker, worker + 4 * passes, ... < 64`, with wave `w`'s 32 lanes
            //    coalesced across the 512 dims in four 128-dim (`512 B`) `B128` chunks.
            let ninf = b.c_f32(f32::NEG_INFINITY);
            let zero_f = b.c_f32(0.0);
            let one_f = b.c_f32(1.0);
            let worker0 = b.bind_i32(ev(split_idx) * 4 + ev(w));
            let hd_step = b.bind_i32(ev(passes) * 4);
            let h_lv = b.begin_loop(&[(DType::I32, Opnd::Val(worker0))]);
            let hd_var = h_lv[0];
            let hd_raw = b.add_i32(Opnd::Var(hd_var), Opnd::I32(0));
            let hd_done = b.cmp(CmpPred::Ge, CmpTy::I32, hd_raw, Opnd::I32(QH));
            b.break_if(hd_done);
            let hd = b.bind_i32(ev(hd_raw).max(0).min(QH - 1));

            let z2 = b.let_(Op::Frag2Dup(Opnd::Val(zero_f)));
            let s0_val = b.c_i32(0);
            let mut s_inits = vec![
                (DType::I32, Opnd::Val(s0_val)),
                (DType::F32, Opnd::Val(ninf)),
                (DType::F32, Opnd::Val(zero_f)),
            ];
            for _ in 0..8 {
                s_inits.push((DType::Frag2, Opnd::Val(z2)));
            }
            let s_lv = b.begin_loop(&s_inits);
            let (s_var, m_acc, l_acc) = (s_lv[0], s_lv[1], s_lv[2]);
            let acc_chunks: [VarId; 8] = [s_lv[3], s_lv[4], s_lv[5], s_lv[6], s_lv[7], s_lv[8], s_lv[9], s_lv[10]];
            let s_cur = b.add_i32(Opnd::Var(s_var), Opnd::I32(0));
            let s_done = b.cmp(CmpPred::Ge, CmpTy::I32, s_cur, passes);
            b.break_if(s_done);

            // Phase A: Issue up to 4 splits x (1 LSE B32 + 4 O B128) = 20 `SCOPE_SE` loads in one burst (`<= 63 LOADcnt`).
            let mut batch_lse: Vec<(ValueId, ValueId)> = Vec::with_capacity(4);
            let mut batch_vec: Vec<[ValueId; 4]> = Vec::with_capacity(4);
            for k in 0..4i32 {
                let sk_raw = b.add_i32(s_cur, Opnd::I32(k));
                let sk_in = b.cmp(CmpPred::Lt, CmpTy::I32, sk_raw, passes);
                let sk = b.bind_i32(ev(sk_raw).max(0).min(ev(passes) - 1));
                let slot_s = b.bind_i32(ev(n_idx) * ev(passes) + ev(sk));
                let lse_s_off = b.bind_i32((ev(slot_s) * QH + ev(hd)) * 4);
                let pl_s = b.let_(Op::PtrAdd { base: Opnd::Val(plse), byte_off: Opnd::Val(lse_s_off) });
                b.buf_consume("ws_l", sk);
                let lse_u = b.load_global_c(pl_s, 0, MemTy::B32, se_pol);
                b.tile_end();

                let r_s_off = b.bind_i32((ev(slot_s) * 65 + ev(hd)) * (D * 4) + ev(lane) * 16);
                let pr_s = b.let_(Op::PtrAdd { base: Opnd::Val(pr), byte_off: Opnd::Val(r_s_off) });
                b.buf_consume("ws_r", sk);
                let v0 = b.load_global_c(pr_s, 0, MemTy::B128, se_pol);
                let v1 = b.load_global_c(pr_s, 512, MemTy::B128, se_pol);
                let v2 = b.load_global_c(pr_s, 1024, MemTy::B128, se_pol);
                let v3 = b.load_global_c(pr_s, 1536, MemTy::B128, se_pol);
                b.tile_end();
                batch_lse.push((sk_in, lse_u));
                batch_vec.push([v0, v1, v2, v3]);
            }

            // Phase B: Merge all 4 prefetched splits into `(m_cur, l_cur, c_cur[0..8])`.
            let mut m_cur = b.add_f32(Opnd::Var(m_acc), Opnd::F32(0.0));
            let mut l_cur = b.add_f32(Opnd::Var(l_acc), Opnd::F32(0.0));
            let mut c_cur: [ValueId; 8] = acc_chunks.map(|v| b.frag_slice(Opnd::Var(v), 0, 2));
            for k in 0..4usize {
                let (sk_in, lse_u) = batch_lse[k];
                let lse_raw = f32_of(b, lse_u);
                let lse_s = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(sk_in), a: Opnd::Val(lse_raw), b: Opnd::Val(ninf) });
                let lse_b2 = b.mul_f32(lse_s, log2e);

                let s_ok = b.cmp(CmpPred::Gt, CmpTy::F32, lse_s, Opnd::Val(ninf));
                let acc_ok = b.cmp(CmpPred::Gt, CmpTy::F32, m_cur, Opnd::Val(ninf));
                let m_next = b.max_f32(m_cur, lse_b2);
                let m_a_safe = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(acc_ok), a: Opnd::Val(m_next), b: Opnd::Val(zero_f) });
                let m_s_safe = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(s_ok), a: Opnd::Val(m_next), b: Opnd::Val(zero_f) });
                let da = b.sub_f32(m_cur, m_a_safe);
                let ds = b.sub_f32(lse_b2, m_s_safe);
                let ea = b.exp2_f32(da);
                let es_w = b.exp2_f32(ds);
                let wa = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(acc_ok), a: Opnd::Val(ea), b: Opnd::Val(zero_f) });
                let ws = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(s_ok), a: Opnd::Val(es_w), b: Opnd::Val(zero_f) });

                let l_scaled = b.mul_f32(l_cur, wa);
                l_cur = b.add_f32(l_scaled, ws);
                m_cur = m_next;
                let wa2 = b.let_(Op::Frag2Dup(Opnd::Val(wa)));
                let ws2 = b.let_(Op::Frag2Dup(Opnd::Val(ws)));
                for c in 0..4usize {
                    let v_lo = b.frag_slice(Opnd::Val(batch_vec[k][c]), 0, 2);
                    let v_hi = b.frag_slice(Opnd::Val(batch_vec[k][c]), 2, 2);
                    let a_lo = b.pk_mul_f32(c_cur[2 * c], wa2);
                    let a_hi = b.pk_mul_f32(c_cur[2 * c + 1], wa2);
                    c_cur[2 * c] = b.pk_fma_f32(v_lo, ws2, a_lo);
                    c_cur[2 * c + 1] = b.pk_fma_f32(v_hi, ws2, a_hi);
                }
            }

            let s_next = b.add_i32(s_cur, Opnd::I32(4));
            b.set_var(s_var, Opnd::Val(s_next));
            b.set_var(m_acc, Opnd::Val(m_cur));
            b.set_var(l_acc, Opnd::Val(l_cur));
            for c in 0..8usize {
                b.set_var(acc_chunks[c], Opnd::Val(c_cur[c]));
            }
            b.end_loop();

            let pos_tot = b.cmp(CmpPred::Gt, CmpTy::F32, Opnd::Var(l_acc), Opnd::Val(zero_f));
            let l_tot_safe = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(pos_tot), a: Opnd::Var(l_acc), b: Opnd::Val(one_f) });
            let inv_tot_raw = b.rcp_f32(l_tot_safe);
            let inv_tot = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(pos_tot), a: Opnd::Val(inv_tot_raw), b: Opnd::Val(zero_f) });
            let inv2 = b.let_(Op::Frag2Dup(Opnd::Val(inv_tot)));
            let out_base_off = b.bind_i32((ev(n_idx) * QH + ev(hd)) * (D * 2) + ev(lane) * 8);
            let po = b.let_(Op::PtrAdd { base: Opnd::Val(pout), byte_off: Opnd::Val(out_base_off) });
            for c in 0..4usize {
                let f_lo = b.pk_mul_f32(Opnd::Var(acc_chunks[2 * c]), inv2);
                let f_hi = b.pk_mul_f32(Opnd::Var(acc_chunks[2 * c + 1]), inv2);
                let s0 = b.frag_slice(Opnd::Val(f_lo), 0, 1);
                let s1 = b.frag_slice(Opnd::Val(f_lo), 1, 1);
                let s2 = b.frag_slice(Opnd::Val(f_hi), 0, 1);
                let s3 = b.frag_slice(Opnd::Val(f_hi), 1, 1);
                let e0 = f32_of(b, s0);
                let e1 = f32_of(b, s1);
                let e2 = f32_of(b, s2);
                let e3 = f32_of(b, s3);
                let bf_lo = b.cvt_pk_bf16_f32(e0, e1);
                let bf_hi = b.cvt_pk_bf16_f32(e2, e3);
                let bf_pair = b.frag_cat(&[Opnd::Val(bf_lo), Opnd::Val(bf_hi)]);
                b.store_global_c(po, (c as u32) * 256, bf_pair, MemTy::B64, false, CachePolicy::NT);
            }

            let hd_next = b.add_i32(hd, hd_step);
            b.set_var(hd_var, Opnd::Val(hd_next));
            b.end_loop();
        });
        StageInst::new("reduce.mla_v41_cluster", Prim::R, "mla.cluster_reduce", contract_in(vec![fin_sv]), u)
            .param("max_splits", 16)
            .param("scope", "se")
            .emit(&mut b);
    }

    let mut f = b.finish();
    if cfg.p14 {
        f.kd.push(("text_align".into(), 14));
    }
    f.kd.push(("inst_pref_size".into(), 255));
    f.kd.push(("sched_xdl_nostall".into(), 1));
    f.kd.push(("wmma_reuse".into(), 2));
    if cfg.cluster {
        f.kd.push(("cluster_dims".into(), 16));
        f.kd.push(("dynamic_cluster".into(), 1));
    }
    f.lower_opts.extend([
        "msblive".into(),
        "unpin_async".into(),
        "mode2".into(),
        "zeroc".into(),
        "ralru".into(),
        "msbgroup".into(),
        "racompact".into(),
    ]);
    f.sched_opts = Some("reorder,ldshoist,limit=512,wmmawar=32".into());
    f
}
