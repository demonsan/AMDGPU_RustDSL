//! Composable `gfx1250` MLA v4.1 sparse prefill/decode stage library (`mla_v41_g1250_qh64_{a8w4,a8w8}[_c]`, `docs/g1250-mla-v4.md`).

use amdgpu_dsl::{
    ev, varx, CachePolicy, CmpPred, CmpTy, DType, Ext, FnBuilder, Function, MemTy, Op, Opnd, StageVal, TdmCpol, TensorTile, UnOp,
    ValueId, VarId, WaitCtr, WmmaKind, WMMA_SCALE_E4M3, WMMA_SCALE_E8,
};
use amdgpu_tile::lane::{Role, TileIt};
use amdgpu_tile::shared::{Layout, LdsPlan, Shared, SlotIdx};

use super::fast::{half_sum, tree_max_f32, tree_sum_f32};
use super::{contract, contract_in, f32_of, sval};
use crate::stage::{Prim, StageInst};
use crate::weave::Units;
use crate::{Cadence, PipeBody, Pipeline};

const THREADS: u32 = 128;
const QH: i32 = 64;
const D: i32 = 512;
const PAGE: i32 = 64;

const CSA_F4_ROW: i32 = 272;
const CSA_F4_SLOT: i32 = PAGE * CSA_F4_ROW;
const KV_F8_ROW: i32 = 528;
const KV_F8_SLOT: i32 = PAGE * KV_F8_ROW;
const SC_SLOT: i32 = 128 * 16;
const V_BF16_ROW: i32 = 1040;
const V_BF16_BYTES: i64 = (PAGE * V_BF16_ROW) as i64;
const P_LANE_STRIDE: i32 = 80;
const P_WAVE_STRIDE: i32 = 32 * P_LANE_STRIDE;
const P_EXCH_BYTES: i64 = (4 * P_WAVE_STRIDE) as i64;
const A_EXCH_BYTES: i64 = 64 * 4;

const O_HG: usize = 4;
const O_DT: usize = 8;
const O_TILES: usize = O_HG * O_DT;
const VARS: usize = 2 + O_TILES;
const LAZY_B2: f32 = 8.0;

const V_FAST_ROW: i32 = 528;
const V_FAST_HALF_BYTES: i32 = PAGE * V_FAST_ROW;         // 33,792 B
const V_FAST_PARITY_OFF: i32 = 65_536;                    // +64 KiB flips ADDR[18:16] -> guaranteed distinct 64 KiB segment for every byte!
const V_FAST_SLOT_BYTES: i64 = (V_FAST_PARITY_OFF + V_FAST_HALF_BYTES) as i64; // 99,328 B per slot (`297,472 B <= 320 KiB` total LDS!)

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct V41Cfg {
    pub a8w4: bool,
    pub cluster: bool,
    pub kvsplit: bool,
    pub fused: bool,
    pub slots: u8,
    pub p14: bool,
    pub lazy: bool,
    pub xb: bool,
    pub fast: bool,
}

impl V41Cfg {
    pub const fn new(a8w4: bool, cluster: bool) -> Self {
        Self { a8w4, cluster, kvsplit: false, fused: false, slots: 4, p14: true, lazy: true, xb: true, fast: false }
    }
}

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
    pub const CTR: u32 = 120;
    pub const N_TOK: u32 = 128;
}

fn ceil_div_small(b: &mut FnBuilder, num: ValueId, den: ValueId) -> ValueId {
    let nm1 = b.bind_i32((ev(num) + ev(den) - 1).max(0));
    let nf = b.un(UnOp::CvtF32I32, nm1);
    let df = b.un(UnOp::CvtF32I32, den);
    let inv = b.rcp_f32(df);
    let prod = b.mul_f32(nf, inv);
    let eps = b.c_f32(1.0e-4);
    let nudged = b.add_f32(prod, eps);
    let q = b.un(UnOp::CvtI32F32, nudged);
    let pos = b.cmp(CmpPred::Gt, CmpTy::I32, num, Opnd::I32(0));
    let zero = b.c_i32(0);
    b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(pos), a: Opnd::Val(q), b: Opnd::Val(zero) })
}

struct V41StreamBody {
    fp4: bool,
    lazy: bool,
    fast: bool,
    v_parity: bool,
    depth: u8,
    compact_vgpr: bool,
    kv_ring: Shared,
    sc_ring: Shared,
    v_tile: Shared,
    p_tile: Shared,
    a_tile: Shared,
    p_data: ValueId,
    p_scale: ValueId,
    p_indices: ValueId,
    csr_start: ValueId,
    csr_end: ValueId,
    slice_off: ValueId,
    slice_len: ValueId,
    g1_gather: ValueId,
    tid: ValueId,
    w: ValueId,
    lane: ValueId,
    m: ValueId,
    h: ValueId,
    k_lds_off: ValueId,
    v_write_off: ValueId,
    v_read_off: ValueId,
    q_frags: Vec<ValueId>,
    q_vars: Vec<VarId>,
    qs_f8: Vec<ValueId>,
    qs_f4: Vec<ValueId>,
    scale_b2: ValueId,
    pool_sym: &'static str,
    nnz_sym: &'static str,
    v_fast_read_off: ValueId,
    init_vars: Vec<VarId>,
    vars: Vec<VarId>,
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

    fn q_frag_f(&self, b: &mut FnBuilder, f: usize) -> ValueId {
        if self.compact_vgpr {
            let lo8 = b.frag_slice(Opnd::Var(self.q_vars[f]), 0, 8);
            let hi8 = b.frag_slice(Opnd::Var(self.q_vars[f]), 8, 8);
            b.frag_cat(&[Opnd::Val(lo8), Opnd::Val(hi8)])
        } else {
            self.q_frags[f]
        }
    }

    fn ensure_q(&mut self, b: &mut FnBuilder) {
        if self.compact_vgpr {
            self.q_frags.clear();
        } else {
            self.q_frags = (0..4usize)
                .map(|f| {
                    let lo8 = b.frag_slice(Opnd::Var(self.q_vars[f]), 0, 8);
                    let hi8 = b.frag_slice(Opnd::Var(self.q_vars[f]), 8, 8);
                    b.frag_cat(&[Opnd::Val(lo8), Opnd::Val(hi8)])
                })
                .collect();
        }
        let qs_raw = b.frag_slice(Opnd::Var(self.q_vars[4]), 0, 4);
        self.qs_f8.clear();
        self.qs_f4.clear();
        for f in 0..4u8 {
            let s32 = b.frag_slice(Opnd::Val(qs_raw), f, 1);
            self.qs_f8.push(s32);
            if self.fp4 {
                let lo = b.let_(Op::PermB32(Opnd::Val(s32), Opnd::Val(s32), Opnd::I32(0x0101_0000)));
                let hi = b.let_(Op::PermB32(Opnd::Val(s32), Opnd::Val(s32), Opnd::I32(0x0303_0202)));
                self.qs_f4.push(b.frag2(lo, hi));
            }
        }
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

    fn load_idx_scalar8(&self, b: &mut FnBuilder, key0: &amdgpu_dsl::I32, half: i32) -> [Opnd; 8] {
        let base_idx = b.bind_i32((ev(self.csr_start) + ev(self.slice_off) + key0.clone() + ev(self.w) * 16 + half * 8).max(0).min(ev(self.csr_end) - 8));
        let base_byte = b.let_(Op::ShlI32(Opnd::Val(base_idx), Opnd::I32(2)));
        let base_byte_u = b.read_first_lane(base_byte);
        let pidx = b.let_(Op::PtrAdd { base: Opnd::Val(self.p_indices), byte_off: Opnd::Val(base_byte_u) });
        std::array::from_fn(|r| {
            let si = b.let_(Op::LoadScalar { base: Opnd::Val(pidx), byte_off: (4 * r) as u32 });
            b.assume_trusted(
                si,
                Ext::c(0),
                Ext::sym(self.pool_sym) - Ext::c(1),
                "host CSR contract: every referenced index in [indptr[n], indptr[n+1]) lies in 0..pool_rows",
            );
            Opnd::Val(si)
        })
    }

    fn issue_gather_ex(&self, b: &mut FnBuilder, idx_v: ValueId, unmasked_key0: Option<&amdgpu_dsl::I32>, slot: &SlotIdx) {
        let pitch = self.row_pitch();
        let sbytes = self.scale_row_bytes();
        let sc_sub = if self.fp4 {
            let odd = b.let_(Op::AndI32(Opnd::Val(self.lane), Opnd::I32(1)));
            b.let_(Op::ShlI32(Opnd::Val(odd), Opnd::I32(4)))
        } else {
            b.c_i32(0)
        };
        let sc_goff = b.bind_i32(ev(idx_v) * sbytes + ev(sc_sub));
        let psc = b.let_(Op::PtrAdd { base: Opnd::Val(self.p_scale), byte_off: Opnd::Val(sc_goff) });
        let sr = self.sc_ring.at(slot);
        let sbase = sr.base_v(b);
        let tid = self.tid;
        sr.write(b, |b| {
            let la = b.bind_i32(sbase + ev(tid) * 16);
            b.load_async_lds_b128(la, psc, 0);
        });

        let s_idx_vec: Vec<Opnd> = if unmasked_key0.is_none() {
            (0..16u8)
                .map(|r| {
                    let src_lane = if self.fp4 { 2 * r } else { r };
                    let si = b.let_(Op::ReadLane { x: Opnd::Val(idx_v), lane: src_lane });
                    Opnd::Val(si)
                })
                .collect()
        } else {
            Vec::new()
        };
        let kr = self.kv_ring.at(slot);
        let kbase = kr.base_v(b);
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
                let sh: [Opnd; 8] = if let Some(k0) = unmasked_key0 {
                    self.load_idx_scalar8(b, k0, half)
                } else {
                    let br = (half * 8) as usize;
                    std::array::from_fn(|k| s_idx_vec[br + k])
                };
                let g2 = b.let_(Op::RsrcCat { words: [sh[0], sh[1], sh[2], sh[3]] });
                let g3 = b.let_(Op::RsrcCat { words: [sh[4], sh[5], sh[6], sh[7]] });
                b.tensor_load_to_lds(Opnd::Val(g0), Opnd::Val(g1), Some((Opnd::Val(g2), Opnd::Val(g3))), TdmCpol::default());
            }
        });
    }

    fn issue_gather(&self, b: &mut FnBuilder, idx_v: ValueId, slot: &SlotIdx) {
        self.issue_gather_ex(b, idx_v, None, slot);
    }

    fn issue_gather_unmasked(&self, b: &mut FnBuilder, idx_v: ValueId, _key0: &amdgpu_dsl::I32, slot: &SlotIdx) {
        self.issue_gather_ex(b, idx_v, None, slot);
    }

    fn emit_qk_prefetch_all(
        &self,
        b: &mut FnBuilder,
        kv_slot: &SlotIdx,
        sc_slot: &SlotIdx,
    ) -> (ValueId, Vec<[ValueId; 2]>, Vec<ValueId>, Vec<ValueId>, Vec<[ValueId; 4]>) {
        let pitch = self.row_pitch();
        let kv = self.kv_ring.at(kv_slot);
        let sc = self.sc_ring.at(sc_slot);
        let kv_b = kv.base_v(b);
        let sc_b = sc.base_v(b);
        let ksb = b.bind_i32(kv_b + ev(self.k_lds_off));
        let ssb = b.bind_i32(sc_b);
        let (w, m, h) = (self.w, self.m, self.h);

        let (blk_scales, my_scales): (Vec<[ValueId; 2]>, Vec<ValueId>) = sc.read(b, |b| {
            let bs: Vec<[ValueId; 2]> = (0..4i32)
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
                .collect();
            let ms = if self.fp4 {
                let a0 = b.bind_i32(ev(ssb) + (ev(w) * 16 + ev(m)) * 32);
                let a1 = b.add_i32(a0, Opnd::I32(16));
                vec![b.load_lds_b128(a0), b.load_lds_b128(a1)]
            } else {
                let a0 = b.bind_i32(ev(ssb) + (ev(w) * 32 + ev(m)) * 16);
                vec![b.load_lds_b128(a0)]
            };
            (bs, ms)
        });
        if self.compact_vgpr {
            return (ksb, blk_scales, my_scales, Vec::new(), Vec::new());
        }
        let (my_kf, all_kf) = kv.read(b, |b| {
            let wb = b.bind_i32(ev(ksb) + ev(w) * (16 * pitch));
            if self.fp4 {
                if self.fast {
                    // Issue ONLY `f = 0..2` (`16` `ds_load_b128`s) up front so `QK` WMMA #0 starts ~70 cycles earlier;
                    // `f = 2..4` + `my_kf` issue interleaved behind `f = 0..2` WMMAs inside `v41_qk`!
                    let ak_lo: Vec<[ValueId; 4]> = (0..2usize)
                        .map(|f| {
                            [0i32, 1, 2, 3].map(|jb| {
                                let a0 = b.add_i32(ksb, Opnd::I32(jb * 16 * pitch + (f as i32) * 64));
                                let a1 = b.add_i32(ksb, Opnd::I32(jb * 16 * pitch + (f as i32) * 64 + 32));
                                let p0 = b.load_lds_b128(a0);
                                let p1 = b.load_lds_b128(a1);
                                b.frag_cat(&[Opnd::Val(p0), Opnd::Val(p1)])
                            })
                        })
                        .collect();
                    return (Vec::new(), ak_lo);
                }
                let mk: Vec<ValueId> = (0..4i32)
                    .map(|fk| {
                        let a0 = b.add_i32(wb, Opnd::I32(fk * 64));
                        let a1 = b.add_i32(wb, Opnd::I32(fk * 64 + 32));
                        let p0 = b.load_lds_b128(a0);
                        let p1 = b.load_lds_b128(a1);
                        let mv = b.frag_cat(&[Opnd::Val(p0), Opnd::Val(p1)]);
                        b.reg_group(amdgpu_dsl::RegRef::Val(mv), 0);
                        mv
                    })
                    .collect();
                let ak: Vec<[ValueId; 4]> = (0..4usize)
                    .map(|f| {
                        [0i32, 1, 2, 3].map(|jb| {
                            let a0 = b.add_i32(ksb, Opnd::I32(jb * 16 * pitch + (f as i32) * 64));
                            let a1 = b.add_i32(ksb, Opnd::I32(jb * 16 * pitch + (f as i32) * 64 + 32));
                            let p0 = b.load_lds_b128(a0);
                            let p1 = b.load_lds_b128(a1);
                            b.frag_cat(&[Opnd::Val(p0), Opnd::Val(p1)])
                        })
                    })
                    .collect();
                (mk, ak)
            } else {
                let mk: Vec<ValueId> = (0..4i32)
                    .map(|fk| {
                        let parts: Vec<Opnd> = (0..4i32)
                            .map(|c| {
                                let a = b.add_i32(wb, Opnd::I32(fk * 128 + c * 32));
                                Opnd::Val(b.load_lds_b128(a))
                            })
                            .collect();
                        let kvf = b.frag_cat(&parts);
                        b.reg_group(amdgpu_dsl::RegRef::Val(kvf), 1);
                        kvf
                    })
                    .collect();
                (mk, Vec::new())
            }
        });
        (ksb, blk_scales, my_scales, my_kf, all_kf)
    }

    fn emit_qk_mma_from(
        &self,
        b: &mut FnBuilder,
        kv_slot: &SlotIdx,
        ksb: ValueId,
        blk_scales: &[[ValueId; 2]],
        all_kf: &[[ValueId; 4]],
    ) -> (Vec<ValueId>, Option<Vec<ValueId>>) {
        let pitch = self.row_pitch();
        let kv = self.kv_ring.at(kv_slot);
        let mut my_kf_late: Option<Vec<ValueId>> = None;
        let sb = kv.read(b, |b| {
            if self.fp4 {
                let mut accs: [Option<Opnd>; 4] = [None; 4];
                if self.compact_vgpr {
                    for f in 0..4usize {
                        let kf_f: [ValueId; 4] = [0i32, 1, 2, 3].map(|jb| {
                            let a0 = b.add_i32(ksb, Opnd::I32(jb * 16 * pitch + (f as i32) * 64));
                            let a1 = b.add_i32(ksb, Opnd::I32(jb * 16 * pitch + (f as i32) * 64 + 32));
                            let p0 = b.load_lds_b128(a0);
                            let p1 = b.load_lds_b128(a1);
                            b.frag_cat(&[Opnd::Val(p0), Opnd::Val(p1)])
                        });
                        let qf_cur = self.q_frag_f(b, f);
                        for jb in 0..4usize {
                            let d = b.wmma_scaled_ex(
                                WmmaKind::Scale16F4F8_16x16x128,
                                kf_f[jb],
                                qf_cur,
                                accs[jb],
                                blk_scales[jb][f & 1],
                                self.qs_f4[f],
                                f >= 2,
                                false,
                                WMMA_SCALE_E4M3,
                                WMMA_SCALE_E8,
                            );
                            accs[jb] = Some(Opnd::Val(d));
                        }
                    }
                } else if all_kf.len() == 2 {
                    let wb = b.bind_i32(ev(ksb) + ev(self.w) * (16 * pitch));
                    let mut ak_hi: [Option<[ValueId; 4]>; 2] = [None, None];
                    for f in 0..4usize {
                        if f < 2 {
                            let nxt_f = f + 2;
                            ak_hi[f] = Some([0i32, 1, 2, 3].map(|jb| {
                                let a0 = b.add_i32(ksb, Opnd::I32(jb * 16 * pitch + (nxt_f as i32) * 64));
                                let a1 = b.add_i32(ksb, Opnd::I32(jb * 16 * pitch + (nxt_f as i32) * 64 + 32));
                                let p0 = b.load_lds_b128(a0);
                                let p1 = b.load_lds_b128(a1);
                                b.frag_cat(&[Opnd::Val(p0), Opnd::Val(p1)])
                            }));
                        } else if f == 2 {
                            let mk: Vec<ValueId> = (0..4i32)
                                .map(|fk| {
                                    let a0 = b.add_i32(wb, Opnd::I32(fk * 64));
                                    let a1 = b.add_i32(wb, Opnd::I32(fk * 64 + 32));
                                    let p0 = b.load_lds_b128(a0);
                                    let p1 = b.load_lds_b128(a1);
                                    let mv = b.frag_cat(&[Opnd::Val(p0), Opnd::Val(p1)]);
                                    b.reg_group(amdgpu_dsl::RegRef::Val(mv), 0);
                                    mv
                                })
                                .collect();
                            my_kf_late = Some(mk);
                        }
                        let kf_cur: [ValueId; 4] = if f < 2 { all_kf[f] } else { ak_hi[f - 2].take().unwrap() };
                        for jb in 0..4usize {
                            let d = b.wmma_scaled_ex(
                                WmmaKind::Scale16F4F8_16x16x128,
                                kf_cur[jb],
                                self.q_frags[f],
                                accs[jb],
                                blk_scales[jb][f & 1],
                                self.qs_f4[f],
                                f >= 2,
                                false,
                                WMMA_SCALE_E4M3,
                                WMMA_SCALE_E8,
                            );
                            accs[jb] = Some(Opnd::Val(d));
                        }
                    }
                } else {
                    for (f, kf_f) in all_kf.iter().enumerate() {
                        for jb in 0..4usize {
                            let d = b.wmma_scaled_ex(
                                WmmaKind::Scale16F4F8_16x16x128,
                                kf_f[jb],
                                self.q_frags[f],
                                accs[jb],
                                blk_scales[jb][f & 1],
                                self.qs_f4[f],
                                f >= 2,
                                false,
                                WMMA_SCALE_E4M3,
                                WMMA_SCALE_E8,
                            );
                            accs[jb] = Some(Opnd::Val(d));
                        }
                    }
                }
                accs.map(|a| a.unwrap().as_val_or_panic()).to_vec()
            } else if self.compact_vgpr {
                let mut accs: [Option<Opnd>; 4] = [None; 4];
                for f in 0..4usize {
                    let qf_cur = self.q_frag_f(b, f);
                    for jb in 0..4usize {
                        let parts: Vec<Opnd> = (0..4i32)
                            .map(|c| {
                                let a = b.add_i32(ksb, Opnd::I32((jb as i32) * 16 * pitch + (f as i32) * 128 + c * 32));
                                Opnd::Val(b.load_lds_b128(a))
                            })
                            .collect();
                        let kf_jb = b.frag_cat(&parts);
                        let d = b.wmma_scaled_ex(
                            WmmaKind::ScaleF8F8_16x16x128,
                            kf_jb,
                            qf_cur,
                            accs[jb],
                            blk_scales[jb][f & 1],
                            self.qs_f8[f],
                            f >= 2,
                            false,
                            WMMA_SCALE_E8,
                            WMMA_SCALE_E8,
                        );
                        accs[jb] = Some(Opnd::Val(d));
                    }
                }
                accs.map(|a| a.unwrap().as_val_or_panic()).to_vec()
            } else {
                // Prefetch 2 `f` blocks (`128` VGPRs) at a time on `FP8` (`a8w8` & `SWA`) to cut inner `s_wait_dscnt` stalls in half!
                let load_kf = |b: &mut FnBuilder, f: usize| -> [ValueId; 4] {
                    [0i32, 1, 2, 3].map(|jb| {
                        let parts: Vec<Opnd> = (0..4i32)
                            .map(|c| {
                                let a = b.add_i32(ksb, Opnd::I32(jb * 16 * pitch + (f as i32) * 128 + c * 32));
                                Opnd::Val(b.load_lds_b128(a))
                            })
                            .collect();
                        b.frag_cat(&parts)
                    })
                };
                let mut accs: [Option<Opnd>; 4] = [None; 4];
                let kf0 = load_kf(b, 0);
                let kf1 = load_kf(b, 1);
                for (f, cur_kf) in [(0usize, &kf0), (1usize, &kf1)] {
                    for jb in 0..4usize {
                        let d = b.wmma_scaled_ex(
                            WmmaKind::ScaleF8F8_16x16x128,
                            cur_kf[jb],
                            self.q_frags[f],
                            accs[jb],
                            blk_scales[jb][f & 1],
                            self.qs_f8[f],
                            false,
                            false,
                            WMMA_SCALE_E8,
                            WMMA_SCALE_E8,
                        );
                        accs[jb] = Some(Opnd::Val(d));
                    }
                }
                let kf2 = load_kf(b, 2);
                let kf3 = load_kf(b, 3);
                for (f, cur_kf) in [(2usize, &kf2), (3usize, &kf3)] {
                    for jb in 0..4usize {
                        let d = b.wmma_scaled_ex(
                            WmmaKind::ScaleF8F8_16x16x128,
                            cur_kf[jb],
                            self.q_frags[f],
                            accs[jb],
                            blk_scales[jb][f & 1],
                            self.qs_f8[f],
                            true,
                            false,
                            WMMA_SCALE_E8,
                            WMMA_SCALE_E8,
                        );
                        accs[jb] = Some(Opnd::Val(d));
                    }
                }
                accs.map(|a| a.unwrap().as_val_or_panic()).to_vec()
            }
        });
        (sb, my_kf_late)
    }

    fn emit_qk_part(&self, b: &mut FnBuilder, kv_slot: &SlotIdx, sc_slot: &SlotIdx) -> (Vec<ValueId>, Vec<ValueId>, Vec<ValueId>) {
        let (ksb, blk_scales, my_scales, mut my_kf, all_kf) = b.weave_region("v41_vld", |b| self.emit_qk_prefetch_all(b, kv_slot, sc_slot));
        let (s_blocks, mk_late) = b.weave_region("v41_qk", |b| {
            let res = self.emit_qk_mma_from(b, kv_slot, ksb, &blk_scales, &all_kf);
            if self.fast {
                b.sched_pattern(&[(amdgpu_dsl::SCHED_MFMA, 1), (amdgpu_dsl::SCHED_DS_READ, 2)], 16);
            }
            res
        });
        if let Some(mk) = mk_late {
            my_kf = mk;
        }
        (s_blocks, my_kf, my_scales)
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_softmax_compute(
        &self,
        b: &mut FnBuilder,
        s_blocks: &[ValueId],
        key0: &amdgpu_dsl::I32,
        masked: bool,
        m_var: VarId,
        l_var: VarId,
    ) -> ([ValueId; 2], ValueId) {
        let h = self.h;
        let ninf = b.c_f32(f32::NEG_INFINITY);
        let zero_f = b.c_f32(0.0);
        let m_old = Opnd::Var(m_var);
        let first_tile = b.cmp(CmpPred::Eq, CmpTy::F32, m_old, Opnd::Val(ninf));

        let (m_new, alpha, p) = if !masked {
            let mut raw: Vec<ValueId> = Vec::with_capacity(32);
            for &sb in s_blocks {
                for r in 0..8u8 {
                    let sl = b.frag_slice(Opnd::Val(sb), r, 1);
                    raw.push(f32_of(b, sl));
                }
            }
            let mx_raw = tree_max_f32(b, &raw);
            let mo = b.permlane_xor(mx_raw, 16, 32);
            let mof = b.let_(Op::BitcastF32(Opnd::Val(mo)));
            let mt_raw = b.max_f32(mx_raw, mof);
            let m_tile = b.mul_f32(mt_raw, self.scale_b2);
            let m_cand = b.max_f32(m_old, m_tile);
            let m_new = if self.lazy {
                let thr = b.add_f32(m_old, Opnd::F32(LAZY_B2));
                let jump = b.cmp(CmpPred::Gt, CmpTy::F32, m_cand, thr);
                let m_jump = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(jump), a: Opnd::Val(m_cand), b: m_old });
                b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(first_tile), a: Opnd::Val(m_cand), b: Opnd::Val(m_jump) })
            } else {
                m_cand
            };
            let dm = b.sub_f32(m_old, m_new);
            let exp_dm = b.exp2_f32(dm);
            let alpha = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(first_tile), a: Opnd::Val(zero_f), b: Opnd::Val(exp_dm) });
            let valid_row = b.cmp(CmpPred::Gt, CmpTy::F32, m_new, Opnd::Val(ninf));
            let m_sub = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(valid_row), a: Opnd::Val(m_new), b: Opnd::Val(zero_f) });
            let neg_m = b.sub_f32(zero_f, m_sub);
            let pk_sc = b.let_(Op::Frag2Dup(Opnd::Val(self.scale_b2)));
            let pk_nm = b.let_(Op::Frag2Dup(Opnd::Val(neg_m)));
            let mut p: Vec<ValueId> = Vec::with_capacity(32);
            for &sb in s_blocks {
                for k in 0..4u8 {
                    let sp = b.frag_slice(Opnd::Val(sb), 2 * k, 2);
                    let vp = b.pk_mul_f32(sp, pk_sc);
                    let dp = b.pk_add_f32(vp, pk_nm);
                    let dp0 = b.frag_slice(Opnd::Val(dp), 0, 1);
                    let dp1 = b.frag_slice(Opnd::Val(dp), 1, 1);
                    let d0 = f32_of(b, dp0);
                    let d1 = f32_of(b, dp1);
                    p.push(b.exp2_f32(d0));
                    p.push(b.exp2_f32(d1));
                }
            }
            (m_new, alpha, p)
        } else {
            let mut x: Vec<ValueId> = Vec::with_capacity(32);
            let mut ok_mask: Vec<ValueId> = Vec::with_capacity(32);
            for (jb, &sb) in s_blocks.iter().enumerate() {
                let tok0 = b.bind_i32(key0.clone() + 16 * (jb as i32) + ev(h) * 8);
                for r in 0..8u8 {
                    let si = b.frag_slice(Opnd::Val(sb), r, 1);
                    let sf = f32_of(b, si);
                    let v = b.mul_f32(sf, self.scale_b2);
                    let tok = b.add_i32(tok0, Opnd::I32(r as i32));
                    let ok = b.cmp(CmpPred::Lt, CmpTy::I32, tok, self.slice_len);
                    ok_mask.push(ok);
                    x.push(b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(ok), a: Opnd::Val(v), b: Opnd::Val(ninf) }));
                }
            }
            let mx = tree_max_f32(b, &x);
            let mo = b.permlane_xor(mx, 16, 32);
            let mof = b.let_(Op::BitcastF32(Opnd::Val(mo)));
            let m_tile = b.max_f32(mx, mof);
            let m_cand = b.max_f32(m_old, m_tile);
            let m_new = if self.lazy {
                let thr = b.add_f32(m_old, Opnd::F32(LAZY_B2));
                let jump = b.cmp(CmpPred::Gt, CmpTy::F32, m_cand, thr);
                let m_jump = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(jump), a: Opnd::Val(m_cand), b: m_old });
                b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(first_tile), a: Opnd::Val(m_cand), b: Opnd::Val(m_jump) })
            } else {
                m_cand
            };
            let dm = b.sub_f32(m_old, m_new);
            let exp_dm = b.exp2_f32(dm);
            let alpha = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(first_tile), a: Opnd::Val(zero_f), b: Opnd::Val(exp_dm) });
            let valid_row = b.cmp(CmpPred::Gt, CmpTy::F32, m_new, Opnd::Val(ninf));
            let m_sub = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(valid_row), a: Opnd::Val(m_new), b: Opnd::Val(zero_f) });
            let diffs: Vec<ValueId> = (0..32).map(|r| b.sub_f32(x[r], m_sub)).collect();
            let mut p: Vec<ValueId> = (0..32).map(|r| b.exp2_f32(diffs[r])).collect();
            for r in 0..32 {
                p[r] = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(ok_mask[r]), a: Opnd::Val(p[r]), b: Opnd::Val(zero_f) });
            }
            (m_new, alpha, p)
        };
        let p_sum = tree_sum_f32(b, &p);
        let ls_scaled = b.mul_f32(Opnd::Var(l_var), alpha);
        let ls = b.add_f32(ls_scaled, p_sum);
        let p_bf16: [ValueId; 2] = [0, 1].map(|e| {
            let dws: Vec<Opnd> = (0..8).map(|k| Opnd::Val(b.cvt_pk_bf16_f32(p[16 * e + 2 * k], p[16 * e + 2 * k + 1]))).collect();
            b.frag_cat(&dws)
        });
        b.set_var(m_var, Opnd::Val(m_new));
        b.set_var(l_var, Opnd::Val(ls));
        (p_bf16, alpha)
    }

    fn dequant_v_raw_range(
        &self,
        b: &mut FnBuilder,
        my_kf: &[ValueId],
        my_scales: &[ValueId],
        f_range: std::ops::Range<usize>,
        sp_pairs: &mut Vec<[ValueId; 2]>,
        raws: &mut Vec<[[ValueId; 4]; 2]>,
    ) {
        if !self.fp4 {
            return;
        }
        let unit_e8 = b.c_i32(0x7f7f_7f7f);
        let h_zero = b.cmp(CmpPred::Eq, CmpTy::I32, self.h, Opnd::I32(0));
        for f in f_range {
            let sc_src = my_scales[f >> 1];
            let sc8 = b.frag_slice(Opnd::Val(sc_src), ((f & 1) * 2) as u8, 2);
            let sc_bf = b.dequant_pk8_bf16(true, sc8, unit_e8, 0);
            let sb0 = b.frag_slice(Opnd::Val(sc_bf), 0, 1);
            let sb1 = b.frag_slice(Opnd::Val(sc_bf), 1, 1);
            let sb2 = b.frag_slice(Opnd::Val(sc_bf), 2, 1);
            let sb3 = b.frag_slice(Opnd::Val(sc_bf), 3, 1);
            let sp_lo = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(h_zero), a: Opnd::Val(sb0), b: Opnd::Val(sb1) });
            let sp_hi = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(h_zero), a: Opnd::Val(sb2), b: Opnd::Val(sb3) });
            if !self.compact_vgpr {
                b.reg_group(amdgpu_dsl::RegRef::Val(sp_lo), 0);
                b.reg_group(amdgpu_dsl::RegRef::Val(sp_hi), 0);
            }
            sp_pairs.push([sp_lo, sp_hi]);
            let pair_r = [0usize, 1usize].map(|half| {
                [0usize, 1, 2, 3].map(|c| {
                    let dw = b.frag_slice(Opnd::Val(my_kf[f]), (half * 4 + c) as u8, 1);
                    let raw4 = b.dequant_pk8_bf16(false, dw, unit_e8, 0);
                    if !self.compact_vgpr {
                        b.reg_group(amdgpu_dsl::RegRef::Val(raw4), 1);
                    }
                    raw4
                })
            });
            raws.push(pair_r);
        }
    }

    fn dequant_v_raw(&self, b: &mut FnBuilder, my_kf: &[ValueId], my_scales: &[ValueId]) -> (Vec<[ValueId; 2]>, Vec<[[ValueId; 4]; 2]>) {
        let mut sp_pairs: Vec<[ValueId; 2]> = Vec::with_capacity(4);
        let mut raws: Vec<[[ValueId; 4]; 2]> = Vec::with_capacity(4);
        self.dequant_v_raw_range(b, my_kf, my_scales, 0..4, &mut sp_pairs, &mut raws);
        (sp_pairs, raws)
    }

    fn dequant_v_scale_half(
        &self,
        b: &mut FnBuilder,
        sp_pairs: &[[ValueId; 2]],
        raws: &[[[ValueId; 4]; 2]],
        f_range: std::ops::Range<usize>,
        out: &mut Vec<ValueId>,
    ) {
        let base_f = if sp_pairs.len() == f_range.len() { f_range.start } else { 0usize };
        for f in f_range {
            let grp = if f < 2 { 2u8 } else { 3u8 };
            for half in 0..2usize {
                let sp = sp_pairs[f - base_f][half];
                for c in 0..4usize {
                    let raw4 = raws[f - base_f][half][c];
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
                    if !self.compact_vgpr {
                        b.reg_group(amdgpu_dsl::RegRef::Val(out4), grp);
                    }
                    out.push(out4);
                }
            }
        }
    }

    fn dequant_v_fp8_half(&self, b: &mut FnBuilder, my_kf: &[ValueId], my_scales: &[ValueId], f_range: std::ops::Range<usize>, out: &mut Vec<ValueId>) {
        let sc4 = my_scales[0];
        if !self.compact_vgpr {
            b.reg_group(amdgpu_dsl::RegRef::Val(sc4), 0);
        }
        for f in f_range {
            let grp = if f < 2 { 2u8 } else { 3u8 };
            let sf_dw = b.frag_slice(Opnd::Val(sc4), f as u8, 1);
            for c in 0..4usize {
                let sel = (((c & 1) << 2) | (c & 2)) as u8;
                for sub in 0..2usize {
                    let src2 = b.frag_slice(Opnd::Val(my_kf[f]), (c * 4 + sub * 2) as u8, 2);
                    let bf4 = b.dequant_pk8_bf16(true, src2, sf_dw, sel);
                    if !self.compact_vgpr {
                        b.reg_group(amdgpu_dsl::RegRef::Val(bf4), grp);
                    }
                    out.push(bf4);
                }
            }
        }
    }

    fn dequant_v_compute(&self, b: &mut FnBuilder, my_kf: &[ValueId], my_scales: &[ValueId]) -> Vec<ValueId> {
        let mut out = Vec::with_capacity(32);
        if self.fp4 {
            let (sp_pairs, raws) = self.dequant_v_raw(b, my_kf, my_scales);
            self.dequant_v_scale_half(b, &sp_pairs, &raws, 0..4, &mut out);
        } else {
            self.dequant_v_fp8_half(b, my_kf, my_scales, 0..4, &mut out);
        }
        out
    }

    fn store_v_lds_range(&self, b: &mut FnBuilder, v_out: &[ValueId], f_range: std::ops::Range<usize>, vpa_slot: &SlotIdx) {
        let vs = self.v_tile.at(vpa_slot);
        let vs_b = vs.base_v(b);
        let h_stride = if self.fp4 { 64 } else { 32 };
        if self.v_parity && !self.compact_vgpr {
            let vw_fast = b.bind_i32(vs_b + (ev(self.w) * 16 + ev(self.m)) * V_FAST_ROW + ev(self.h) * h_stride);
            vs.write(b, |b| {
                let mut idx = 0usize;
                if self.fp4 {
                    for f in f_range {
                        let f_off = ((f & 1) as i32) * V_FAST_PARITY_OFF + ((f >> 1) as i32) * 256;
                        for half in 0..2usize {
                            for c in 0..4usize {
                                let addr = b.add_i32(vw_fast, Opnd::I32(f_off + (half * 128 + c * 16) as i32));
                                b.store_lds(addr, v_out[idx], MemTy::B128, false);
                                idx += 1;
                            }
                        }
                    }
                } else {
                    for f in f_range {
                        let f_off = ((f & 1) as i32) * V_FAST_PARITY_OFF + ((f >> 1) as i32) * 256;
                        for c in 0..4usize {
                            for sub in 0..2usize {
                                let addr = b.add_i32(vw_fast, Opnd::I32(f_off + (c * 64 + sub * 16) as i32));
                                b.store_lds(addr, v_out[idx], MemTy::B128, false);
                                idx += 1;
                            }
                        }
                    }
                }
            });
            return;
        }
        let vw_h = b.bind_i32(vs_b + ev(self.v_write_off) + ev(self.h) * h_stride);
        vs.write(b, |b| {
            let mut idx = 0usize;
            if self.fp4 {
                for f in f_range {
                    for half in 0..2usize {
                        for c in 0..4usize {
                            let addr = b.add_i32(vw_h, Opnd::I32((f * 256 + half * 128 + c * 16) as i32));
                            b.store_lds(addr, v_out[idx], MemTy::B128, false);
                            idx += 1;
                        }
                    }
                }
            } else {
                for f in f_range {
                    for c in 0..4usize {
                        for sub in 0..2usize {
                            let addr = b.add_i32(vw_h, Opnd::I32((f * 256 + c * 64 + sub * 16) as i32));
                            b.store_lds(addr, v_out[idx], MemTy::B128, false);
                            idx += 1;
                        }
                    }
                }
            }
        });
    }

    fn store_v_lds(&self, b: &mut FnBuilder, v_out: &[ValueId], vpa_slot: &SlotIdx) {
        self.store_v_lds_range(b, v_out, 0..4, vpa_slot);
    }

    fn store_pa_lds(&self, b: &mut FnBuilder, p_bf16: &[ValueId; 2], alpha: ValueId, vpa_slot: &SlotIdx) {
        let (w, m, lane) = (self.w, self.m, self.lane);
        let ps = self.p_tile.at(vpa_slot);
        let ps_b = ps.base_v(b);
        let pw_base = b.bind_i32(ps_b + ev(w) * P_WAVE_STRIDE + ev(lane) * P_LANE_STRIDE);
        ps.write(b, |b| {
            for (e, &pb) in p_bf16.iter().enumerate() {
                let lo4 = b.frag_slice(Opnd::Val(pb), 0, 4);
                let hi4 = b.frag_slice(Opnd::Val(pb), 4, 4);
                let a0 = b.add_i32(pw_base, Opnd::I32((e * 32) as i32));
                let a1 = b.add_i32(pw_base, Opnd::I32((e * 32 + 16) as i32));
                b.store_lds(a0, lo4, MemTy::B128, false);
                b.store_lds(a1, hi4, MemTy::B128, false);
            }
        });
        let aslot = self.a_tile.at(vpa_slot);
        let as_b = aslot.base_v(b);
        let aw_addr = b.bind_i32(as_b + (ev(w) * 16 + ev(m)) * 4);
        aslot.write(b, |b| {
            b.store_lds(aw_addr, alpha, MemTy::B32, false);
        });
    }

    fn load_pa_and_rescale(&self, b: &mut FnBuilder, vpa_slot: &SlotIdx, o_vars: &[VarId]) -> Vec<[ValueId; 2]> {
        let (m, lane) = (self.m, self.lane);
        let ps = self.p_tile.at(vpa_slot);
        let ps_b = ps.base_v(b);
        let p_all: Vec<[ValueId; 2]> = ps.read(b, |b| {
            let p_lane_base = b.bind_i32(ps_b + ev(lane) * P_LANE_STRIDE);
            (0..O_HG)
                .map(|hg| {
                    let hg_off = (hg as i32) * P_WAVE_STRIDE;
                    [0, 1].map(|e| {
                        let a0 = b.add_i32(p_lane_base, Opnd::I32(hg_off + (e * 32) as i32));
                        let a1 = b.add_i32(p_lane_base, Opnd::I32(hg_off + (e * 32 + 16) as i32));
                        let lo4 = b.load_lds_b128(a0);
                        let hi4 = b.load_lds_b128(a1);
                        let pv = b.frag_cat(&[Opnd::Val(lo4), Opnd::Val(hi4)]);
                        if !self.compact_vgpr {
                            b.reg_group(amdgpu_dsl::RegRef::Val(pv), 0);
                        }
                        pv
                    })
                })
                .collect()
        });
        let aslot = self.a_tile.at(vpa_slot);
        let as_b = aslot.base_v(b);
        let alphas: Vec<ValueId> = aslot.read(b, |b| {
            let am_base = b.bind_i32(as_b + ev(m) * 4);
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
        b.begin_if_unlikely(any_rescale);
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
        let vs = self.v_tile.at(vpa_slot);
        let vs_b = vs.base_v(b);
        if self.v_parity && !self.compact_vgpr {
            let w_par = b.let_(Op::AndI32(Opnd::Val(self.w), Opnd::I32(1)));
            let w_hlf = b.let_(Op::LshrI32(Opnd::Val(self.w), Opnd::I32(1)));
            let vr_base = b.bind_i32(vs_b + ev(w_par) * V_FAST_PARITY_OFF + ev(w_hlf) * 256 + ev(self.v_fast_read_off));
            return vs.read(b, |b| {
                (0..O_DT as i32)
                    .map(|nt| {
                        let a0 = b.add_i32(vr_base, Opnd::I32((2 * e) * 16 * V_FAST_ROW + 32 * nt));
                        let a1 = b.add_i32(vr_base, Opnd::I32((2 * e + 1) * 16 * V_FAST_ROW + 32 * nt));
                        let h0 = b.load_lds_tr16_b128(a0);
                        let h1 = b.load_lds_tr16_b128(a1);
                        let fv = b.frag_cat(&[Opnd::Val(h0), Opnd::Val(h1)]);
                        b.reg_group(amdgpu_dsl::RegRef::Val(fv), 1);
                        fv
                    })
                    .collect()
            });
        }
        let vs_b = vs.base_v(b);
        let vr_base = b.bind_i32(vs_b + ev(self.v_read_off) + ev(self.w) * 256);
        vs.read(b, |b| {
            (0..O_DT as i32)
                .map(|nt| {
                    let a0 = b.add_i32(vr_base, Opnd::I32((2 * e) * 16 * V_BF16_ROW + 32 * nt));
                    let a1 = b.add_i32(vr_base, Opnd::I32((2 * e + 1) * 16 * V_BF16_ROW + 32 * nt));
                    let h0 = b.load_lds_tr16_b128(a0);
                    let h1 = b.load_lds_tr16_b128(a1);
                    let fv = b.frag_cat(&[Opnd::Val(h0), Opnd::Val(h1)]);
                    if !self.compact_vgpr {
                        b.reg_group(amdgpu_dsl::RegRef::Val(fv), 1);
                    }
                    fv
                })
                .collect()
        })
    }

    fn emit_pv_only(&self, b: &mut FnBuilder, vpa_slot: &SlotIdx, o_vars: &[VarId]) {
        let p_all = self.load_pa_and_rescale(b, vpa_slot, o_vars);
        if self.compact_vgpr {
            for e in 0..2usize {
                let fvs = self.load_v_half(b, vpa_slot, e as i32);
                for hg in 0..O_HG {
                    for nt in 0..O_DT {
                        let o_var = o_vars[hg * O_DT + nt];
                        let d = b.wmma(WmmaKind::Bf16_16x16x32, fvs[nt], p_all[hg][e], Some(Opnd::Var(o_var)));
                        b.set_var(o_var, Opnd::Val(d));
                    }
                }
            }
            return;
        }
        let fvs0 = self.load_v_half(b, vpa_slot, 0);
        // Overlap `fvs1` (`16 x ds_load_tr16_b128` + address ops) inside `e = 0`'s 32 BF16 WMMAs so `e = 0` starts 60 cycles earlier
        // and gets 32 co-execution fillers for free!
        let fvs1 = b.weave_region("v41_pv", |b| {
            for hg in 0..O_HG {
                for nt in 0..O_DT {
                    let o_var = o_vars[hg * O_DT + nt];
                    let d = b.wmma(WmmaKind::Bf16_16x16x32, fvs0[nt], p_all[hg][0], Some(Opnd::Var(o_var)));
                    b.set_var(o_var, Opnd::Val(d));
                }
            }
            self.load_v_half(b, vpa_slot, 1)
        });
        for hg in 0..O_HG {
            for nt in 0..O_DT {
                let o_var = o_vars[hg * O_DT + nt];
                let d = b.wmma(WmmaKind::Bf16_16x16x32, fvs1[nt], p_all[hg][1], Some(Opnd::Var(o_var)));
                b.set_var(o_var, Opnd::Val(d));
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_frontend_only(
        &self,
        b: &mut FnBuilder,
        kv_slot: &SlotIdx,
        vpa_slot: &SlotIdx,
        key0: &amdgpu_dsl::I32,
        masked: bool,
        m_var: VarId,
        l_var: VarId,
    ) {
        let (s_blocks, my_kf, my_scales) = self.emit_qk_part(b, kv_slot, kv_slot);
        let v_out = self.dequant_v_compute(b, &my_kf, &my_scales);
        b.s_nop(0);
        self.store_v_lds(b, &v_out, vpa_slot);
        let (p_bf16, alpha) = self.emit_softmax_compute(b, &s_blocks, key0, masked, m_var, l_var);
        self.store_pa_lds(b, &p_bf16, alpha, vpa_slot);
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_coexec_tile(
        &self,
        b: &mut FnBuilder,
        sp: &SlotIdx,
        sc_kv: &SlotIdx,
        sc_vp: &SlotIdx,
        key0: &amdgpu_dsl::I32,
        masked: bool,
        m_var: VarId,
        l_var: VarId,
        o_vars: &[VarId],
    ) {
        let (ksb, blk_scales, my_scales, mut my_kf, all_kf) = b.weave_region("v41_vld", |b| self.emit_qk_prefetch_all(b, sc_kv, sc_kv));
        let p_prev = self.load_pa_and_rescale(b, sp, o_vars);
        let (s_blocks, mk_late, fvs0) = b.weave_region("v41_qk", |b| {
            let (sb, mk_l) = self.emit_qk_mma_from(b, sc_kv, ksb, &blk_scales, &all_kf);
            let f0 = self.load_v_half(b, sp, 0);
            if self.fast {
                b.sched_pattern(&[(amdgpu_dsl::SCHED_MFMA, 1), (amdgpu_dsl::SCHED_DS_READ, 4)], 16);
            }
            (sb, mk_l, f0)
        });
        if let Some(mk) = mk_late {
            my_kf = mk;
        }
        // Co-execute Softmax + `fvs1` (`16 x ds_load_tr16_b128`) + `dequant_v_raw(0..2)` inside `e = 0`'s 32 BF16 WMMAs;
        // emit `store_pa_lds` OUTSIDE `sched_pattern` in one burst so VALU->DS_WRITE never triggers 5 intra-WMMA `0xf9f` drains!
        let (fvs1, p_bf16, alpha, sp0, raws0) = b.weave_region("v41_pv", |b| {
            let f1 = self.load_v_half(b, sp, 1);
            for hg in 0..O_HG {
                for nt in 0..O_DT {
                    let o_var = o_vars[hg * O_DT + nt];
                    let d = b.wmma(WmmaKind::Bf16_16x16x32, fvs0[nt], p_prev[hg][0], Some(Opnd::Var(o_var)));
                    b.set_var(o_var, Opnd::Val(d));
                }
            }
            let (p_bf16, alpha) = self.emit_softmax_compute(b, &s_blocks, key0, masked, m_var, l_var);
            let mut sp0 = Vec::with_capacity(2);
            let mut raws0 = Vec::with_capacity(2);
            self.dequant_v_raw_range(b, &my_kf, &my_scales, 0..2, &mut sp0, &mut raws0);
            if self.fast {
                b.sched_pattern(
                    &[
                        (amdgpu_dsl::SCHED_MFMA, 1),
                        (amdgpu_dsl::SCHED_DS_READ, 2),
                        (amdgpu_dsl::SCHED_VALU, 2),
                        (amdgpu_dsl::SCHED_TRANS, 1),
                        (amdgpu_dsl::SCHED_VALU, 2),
                    ],
                    32,
                );
            }
            (f1, p_bf16, alpha, sp0, raws0)
        });
        if self.fast {
            b.wait_lds(0);
        }
        self.store_pa_lds(b, &p_bf16, alpha, sc_vp);
        // Co-execute `dequant_v(0..2)` + `dequant_v_raw(2..4)` inside `e = 1, hg = 0..2` (`16` WMMAs), then burst `store_v_lds(0..2)`!
        let (v_out0, sp1, raws1) = b.weave_region("v41_pv", |b| {
            let mut v0 = Vec::with_capacity(16);
            for hg in 0..2usize {
                for nt in 0..O_DT {
                    let o_var = o_vars[hg * O_DT + nt];
                    let d = b.wmma(WmmaKind::Bf16_16x16x32, fvs1[nt], p_prev[hg][1], Some(Opnd::Var(o_var)));
                    b.set_var(o_var, Opnd::Val(d));
                }
            }
            if self.fp4 {
                self.dequant_v_scale_half(b, &sp0, &raws0, 0..2, &mut v0);
            } else {
                self.dequant_v_fp8_half(b, &my_kf, &my_scales, 0..2, &mut v0);
            }
            let mut sp1 = Vec::with_capacity(2);
            let mut raws1 = Vec::with_capacity(2);
            self.dequant_v_raw_range(b, &my_kf, &my_scales, 2..4, &mut sp1, &mut raws1);
            if self.fast {
                b.sched_pattern(&[(amdgpu_dsl::SCHED_MFMA, 1), (amdgpu_dsl::SCHED_VALU, 5)], 16);
            }
            (v0, sp1, raws1)
        });
        self.store_v_lds_range(b, &v_out0, 0..2, sc_vp);
        let v_out1 = b.weave_region("v41_pv", |b| {
            let mut v1 = Vec::with_capacity(16);
            for hg in 2..4usize {
                for nt in 0..O_DT {
                    let o_var = o_vars[hg * O_DT + nt];
                    let d = b.wmma(WmmaKind::Bf16_16x16x32, fvs1[nt], p_prev[hg][1], Some(Opnd::Var(o_var)));
                    b.set_var(o_var, Opnd::Val(d));
                }
            }
            if self.fp4 {
                self.dequant_v_scale_half(b, &sp1, &raws1, 2..4, &mut v1);
            } else {
                self.dequant_v_fp8_half(b, &my_kf, &my_scales, 2..4, &mut v1);
            }
            if self.fast {
                b.sched_pattern(&[(amdgpu_dsl::SCHED_MFMA, 1), (amdgpu_dsl::SCHED_VALU, 4)], 16);
            }
            v1
        });
        b.s_nop(0);
        self.store_v_lds_range(b, &v_out1, 2..4, sc_vp);
    }

    fn run_staggered(&mut self, b: &mut FnBuilder, n_tiles: ValueId) {
        let (m_var, l_var) = (self.init_vars[0], self.init_vars[1]);
        let o_vars: Vec<VarId> = self.init_vars[2..2 + O_TILES].to_vec();
        let n_u = b.read_first_lane(n_tiles);
        let only_one = b.cmp(CmpPred::Le, CmpTy::I32, n_u, Opnd::I32(1));
        b.begin_if(only_one);
        {
            let s0 = SlotIdx::new(Opnd::I32(0), Opnd::I32(0));
            let idx0 = self.load_idx(b, &amdgpu_dsl::I32::c(0));
            self.issue_gather(b, idx0, &s0);
            self.ensure_q(b);
            b.wait_tensor(0);
            b.wait_counter(WaitCtr::Async, 0);
            b.barrier();
            self.emit_frontend_only(b, &s0, &s0, &amdgpu_dsl::I32::c(0), true, m_var, l_var);
            b.wait_lds(0);
            b.barrier();
            self.emit_pv_only(b, &s0, &o_vars);
            b.wait_lds(0);
            b.barrier();
        }
        b.else_();
        {
            if self.fast {
                b.assume_trusted(
                    self.csr_end,
                    Ext::c(65),
                    Ext::sym(self.nnz_sym),
                    "n_tiles >= 2 implies slice_len >= 65 <= indptr[n+1]",
                );
            }
            let emit_2slot = |me: &mut Self, b: &mut FnBuilder| {
                let s0 = SlotIdx::new(Opnd::I32(0), Opnd::I32(0));
                let s1 = SlotIdx::new(Opnd::I32(1), Opnd::I32(1));
                let idx0 = me.load_idx(b, &amdgpu_dsl::I32::c(0));
                let idx1 = me.load_idx(b, &amdgpu_dsl::I32::c(PAGE));
                let idx2_init = me.load_idx(b, &amdgpu_dsl::I32::c(2 * PAGE));
                me.issue_gather(b, idx0, &s0);
                me.issue_gather(b, idx1, &s1);
                me.ensure_q(b);
                b.wait_tensor(2);
                b.wait_counter(WaitCtr::Async, 1);
                b.barrier();
                me.emit_frontend_only(b, &s0, &s0, &amdgpu_dsl::I32::c(0), false, m_var, l_var);
                b.wait_tensor(0);
                b.wait_counter(WaitCtr::Async, 0);
                b.wait_lds(0);
                b.barrier();

                let l_inits = [(DType::I32, Opnd::I32(1)), (DType::I32, Opnd::I32(1)), (DType::I32, Opnd::Val(idx2_init))];
                let lv = b.begin_loop(&l_inits);
                let (it, slot_cur, idx_pref_var) = (lv[0], lv[1], lv[2]);
                b.assume_trusted(it, Ext::c(1), Ext::c(1023), "staggered tile counter in 1 ..= 1023");
                b.assume(Opnd::Var(slot_cur), Ext::c(0), Ext::c(1));

                let nm1_v = b.bind_i32(ev(n_tiles) - 1);
                let nm1_u = b.read_first_lane(nm1_v);
                let stop = b.bind_cond(!varx(it).lt(ev(nm1_u)));
                b.break_if(stop);

                let slot_prev = b.bind_i32(varx(slot_cur) ^ 1);
                let it_prev = b.bind_i32(varx(it) - 1);
                let it_next = b.bind_i32(varx(it) + 1);
                let sp = SlotIdx::new(Opnd::Val(slot_prev), Opnd::Val(it_prev));
                let sc = SlotIdx::new(Opnd::Var(slot_cur), Opnd::Var(it));
                let sn = SlotIdx::new(Opnd::Val(slot_prev), Opnd::Val(it_next));

                let idx_c = b.add_i32(Opnd::Var(idx_pref_var), Opnd::I32(0));
                b.assume_trusted(
                    idx_c,
                    Ext::c(0),
                    Ext::sym(me.pool_sym) - Ext::c(1),
                    "loop-carried prefetched CSR index lies in 0..pool_rows",
                );
                let key_next = (varx(it) + 1) << 6;
                me.issue_gather_unmasked(b, idx_c, &key_next, &sn);
                let key_p2 = (varx(it) + 2) << 6;
                let idx_n2 = me.load_idx(b, &key_p2);

                let key_cur = varx(it) << 6;
                me.emit_coexec_tile(b, &sp, &sc, &sc, &key_cur, false, m_var, l_var, &o_vars);

                b.wait_tensor(0);
                b.wait_counter(WaitCtr::Async, 0);
                b.wait_lds(0);
                b.barrier();

                b.set_var(slot_cur, slot_prev);
                b.set_var(it, it_next);
                b.set_var(idx_pref_var, idx_n2);
                b.end_loop();

                let slot_prev_t = b.bind_i32(varx(slot_cur) ^ 1);
                let it_prev_t = b.bind_i32(varx(it) - 1);
                let sp_t = SlotIdx::new(Opnd::Val(slot_prev_t), Opnd::Val(it_prev_t));
                let sc_t = SlotIdx::new(Opnd::Var(slot_cur), Opnd::Var(it));
                let key_last = varx(it) << 6;
                me.emit_coexec_tile(b, &sp_t, &sc_t, &sc_t, &key_last, true, m_var, l_var, &o_vars);
                b.wait_lds(0);
                b.barrier();

                me.emit_pv_only(b, &sc_t, &o_vars);
                b.wait_lds(0);
                b.barrier();
            };

            if self.depth == 4 {
                let lt_four = b.cmp(CmpPred::Lt, CmpTy::I32, n_u, Opnd::I32(4));
                b.begin_if(lt_four);
                {
                    emit_2slot(self, b);
                }
                b.else_();
                {
                    let k0 = SlotIdx::new(Opnd::I32(0), Opnd::I32(0));
                    let k1 = SlotIdx::new(Opnd::I32(1), Opnd::I32(1));
                    let k2 = SlotIdx::new(Opnd::I32(2), Opnd::I32(2));
                    let k3 = SlotIdx::new(Opnd::I32(3), Opnd::I32(3));
                    let vp0 = SlotIdx::new(Opnd::I32(0), Opnd::I32(0));
                    let idx0 = self.load_idx(b, &amdgpu_dsl::I32::c(0));
                    let idx1 = self.load_idx(b, &amdgpu_dsl::I32::c(PAGE));
                    let idx2 = self.load_idx(b, &amdgpu_dsl::I32::c(2 * PAGE));
                    let idx3 = self.load_idx(b, &amdgpu_dsl::I32::c(3 * PAGE));
                    let idx4_init = self.load_idx(b, &amdgpu_dsl::I32::c(4 * PAGE));
                    self.issue_gather_unmasked(b, idx0, &amdgpu_dsl::I32::c(0), &k0);
                    self.issue_gather_unmasked(b, idx1, &amdgpu_dsl::I32::c(PAGE), &k1);
                    self.issue_gather_unmasked(b, idx2, &amdgpu_dsl::I32::c(2 * PAGE), &k2);
                    self.ensure_q(b);
                    b.wait_tensor(4);
                    b.wait_counter(WaitCtr::Async, 2);
                    self.issue_gather(b, idx3, &k3);
                    b.barrier();
                    self.emit_frontend_only(b, &k0, &vp0, &amdgpu_dsl::I32::c(0), false, m_var, l_var);
                    b.wait_tensor(4);
                    b.wait_counter(WaitCtr::Async, 2);
                    b.wait_lds(0);
                    b.barrier();

                    let l_inits = [
                        (DType::I32, Opnd::I32(1)),
                        (DType::I32, Opnd::I32(1)),
                        (DType::I32, Opnd::I32(1)),
                        (DType::I32, Opnd::Val(idx4_init)),
                    ];
                    let lv = b.begin_loop(&l_inits);
                    let (it, kv_cur_v, vp_cur_v, idx_pref_var) = (lv[0], lv[1], lv[2], lv[3]);
                    b.assume_trusted(it, Ext::c(1), Ext::c(1023), "staggered tile counter in 1 ..= 1023");
                    b.assume(Opnd::Var(kv_cur_v), Ext::c(0), Ext::c(3));
                    b.assume(Opnd::Var(vp_cur_v), Ext::c(0), Ext::c(1));

                    let nm3_v = b.bind_i32(ev(n_tiles) - 3);
                    let nm3_u = b.read_first_lane(nm3_v);
                    let stop = b.bind_cond(!varx(it).lt(ev(nm3_u)));
                    b.break_if(stop);

                    let kv_nxt3 = b.bind_i32((varx(kv_cur_v) + 3) & 3);
                    let kv_nxt1 = b.bind_i32((varx(kv_cur_v) + 1) & 3);
                    let vp_prev = b.bind_i32(varx(vp_cur_v) ^ 1);
                    let it_prev = b.bind_i32(varx(it) - 1);
                    let it_next = b.bind_i32(varx(it) + 1);
                    let it_nxt3 = b.bind_i32(varx(it) + 3);
                    let sp = SlotIdx::new(Opnd::Val(vp_prev), Opnd::Val(it_prev));
                    let sc_kv = SlotIdx::new(Opnd::Var(kv_cur_v), Opnd::Var(it));
                    let sc_vp = SlotIdx::new(Opnd::Var(vp_cur_v), Opnd::Var(it));
                    let sn_kv = SlotIdx::new(Opnd::Val(kv_nxt3), Opnd::Val(it_nxt3));

                    let idx_c = b.add_i32(Opnd::Var(idx_pref_var), Opnd::I32(0));
                    b.assume_trusted(
                        idx_c,
                        Ext::c(0),
                        Ext::sym(self.pool_sym) - Ext::c(1),
                        "loop-carried prefetched CSR index lies in 0..pool_rows",
                    );
                    let key_p3 = (varx(it) + 3) << 6;
                    self.issue_gather_unmasked(b, idx_c, &key_p3, &sn_kv);
                    let key_p4 = (varx(it) + 4) << 6;
                    let idx_n4 = self.load_idx(b, &key_p4);

                    let key_cur = varx(it) << 6;
                    self.emit_coexec_tile(b, &sp, &sc_kv, &sc_vp, &key_cur, false, m_var, l_var, &o_vars);

                    b.wait_tensor(4);
                    b.wait_counter(WaitCtr::Async, 2);
                    b.wait_lds(0);
                    b.barrier();

                    b.set_var(kv_cur_v, kv_nxt1);
                    b.set_var(vp_cur_v, vp_prev);
                    b.set_var(it, it_next);
                    b.set_var(idx_pref_var, idx_n4);
                    b.end_loop();

                    let vp_t0_prev = b.bind_i32(varx(vp_cur_v) ^ 1);
                    let it_t0_prev = b.bind_i32(varx(it) - 1);
                    let sp_t0 = SlotIdx::new(Opnd::Val(vp_t0_prev), Opnd::Val(it_t0_prev));
                    let sc_t0_kv = SlotIdx::new(Opnd::Var(kv_cur_v), Opnd::Var(it));
                    let sc_t0_vp = SlotIdx::new(Opnd::Var(vp_cur_v), Opnd::Var(it));
                    let key_t0 = varx(it) << 6;
                    self.emit_coexec_tile(b, &sp_t0, &sc_t0_kv, &sc_t0_vp, &key_t0, false, m_var, l_var, &o_vars);
                    b.wait_tensor(2);
                    b.wait_counter(WaitCtr::Async, 1);
                    b.wait_lds(0);
                    b.barrier();

                    let it_t1 = b.bind_i32(varx(it) + 1);
                    let kv_t1 = b.bind_i32((varx(kv_cur_v) + 1) & 3);
                    let sp_t1 = SlotIdx::new(Opnd::Var(vp_cur_v), Opnd::Var(it));
                    let sc_t1_kv = SlotIdx::new(Opnd::Val(kv_t1), Opnd::Val(it_t1));
                    let sc_t1_vp = SlotIdx::new(Opnd::Val(vp_t0_prev), Opnd::Val(it_t1));
                    let key_t1 = (varx(it) + 1) << 6;
                    self.emit_coexec_tile(b, &sp_t1, &sc_t1_kv, &sc_t1_vp, &key_t1, false, m_var, l_var, &o_vars);
                    b.wait_tensor(0);
                    b.wait_counter(WaitCtr::Async, 0);
                    b.wait_lds(0);
                    b.barrier();

                    let it_t2 = b.bind_i32(varx(it) + 2);
                    let kv_t2 = b.bind_i32((varx(kv_cur_v) + 2) & 3);
                    let sp_t2 = SlotIdx::new(Opnd::Val(vp_t0_prev), Opnd::Val(it_t1));
                    let sc_t2_kv = SlotIdx::new(Opnd::Val(kv_t2), Opnd::Val(it_t2));
                    let sc_t2_vp = SlotIdx::new(Opnd::Var(vp_cur_v), Opnd::Val(it_t2));
                    let key_t2 = (varx(it) + 2) << 6;
                    self.emit_coexec_tile(b, &sp_t2, &sc_t2_kv, &sc_t2_vp, &key_t2, true, m_var, l_var, &o_vars);
                    b.wait_lds(0);
                    b.barrier();

                    self.emit_pv_only(b, &sc_t2_vp, &o_vars);
                    b.wait_lds(0);
                    b.barrier();
                }
                b.end_if();
            } else {
                emit_2slot(self, b);
            }
        }
        b.end_if();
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
        self.ensure_q(b);
    }

    fn stage(&mut self, b: &mut FnBuilder, _role: Role, key0: &amdgpu_dsl::I32, slot: &SlotIdx) {
        if self.vars.is_empty() {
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
        let (p_bf16, alpha) = self.emit_softmax_compute(b, &s_blocks, &t.key0(), t.masked, self.vars[0], self.vars[1]);
        self.store_pa_lds(b, &p_bf16, alpha, &tix);
        if self.compact_vgpr {
            let pitch = self.row_pitch();
            let kv = self.kv_ring.at(&t.cur);
            let ksb_base = kv.base_v(b);
            let wb = b.bind_i32(ksb_base + ev(self.k_lds_off) + ev(self.w) * (16 * pitch));
            let my_kf_c: Vec<ValueId> = kv.read(b, |b| {
                if self.fp4 {
                    (0..4i32)
                        .map(|fk| {
                            let a0 = b.add_i32(wb, Opnd::I32(fk * 64));
                            let a1 = b.add_i32(wb, Opnd::I32(fk * 64 + 32));
                            let p0 = b.load_lds_b128(a0);
                            let p1 = b.load_lds_b128(a1);
                            b.frag_cat(&[Opnd::Val(p0), Opnd::Val(p1)])
                        })
                        .collect()
                } else {
                    (0..4i32)
                        .map(|fk| {
                            let parts: Vec<Opnd> = (0..4i32)
                                .map(|c| {
                                    let a = b.add_i32(wb, Opnd::I32(fk * 128 + c * 32));
                                    Opnd::Val(b.load_lds_b128(a))
                                })
                                .collect();
                            b.frag_cat(&parts)
                        })
                        .collect()
                }
            });
            for f in 0..4usize {
                let mut vf = Vec::with_capacity(8);
                if self.fp4 {
                    let mut sp = Vec::with_capacity(1);
                    let mut rw = Vec::with_capacity(1);
                    self.dequant_v_raw_range(b, &my_kf_c, &my_scales, f..f + 1, &mut sp, &mut rw);
                    self.dequant_v_scale_half(b, &sp, &rw, f..f + 1, &mut vf);
                } else {
                    self.dequant_v_fp8_half(b, &my_kf_c, &my_scales, f..f + 1, &mut vf);
                }
                self.store_v_lds_range(b, &vf, f..f + 1, &tix);
            }
        } else {
            let v_out = self.dequant_v_compute(b, &my_kf, &my_scales);
            self.store_v_lds(b, &v_out, &tix);
        }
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

pub fn build_v41(name: &str, cfg: V41Cfg) -> Function {
    assert!((2..=4).contains(&cfg.slots), "v41 ring depth must be in 2..=4");
    let mut b = FnBuilder::new(name, THREADS);
    b.compile_profile(amdgpu_dsl::CompileProfile::Gemm);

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
    if cfg.fused {
        b.arg("ctr", DType::Ptr, abi::CTR, 8);
        b.arg("n_tok", DType::I32, abi::N_TOK, 4);
    }

    let nq_max = if cfg.kvsplit {
        500
    } else if cfg.cluster || cfg.fused {
        1000
    } else {
        16384
    };
    b.sym_range("NQ", 1, nq_max);
    b.grid_is(1, Ext::sym("NQ"));
    b.sym_range("PC", 0, 1 << 24);
    b.sym_range("PS", 0, 1 << 24);
    b.sym_range("NNZP", 0, 1 << 30);
    b.sym_range("NNZE", 0, 1 << 30);
    if cfg.cluster {
        b.ka_range(abi::PASSES, 2, 16);
        b.ka_is(abi::PASSES, Ext::grid_x());
    } else if cfg.fused {
        b.ka_range(abi::PASSES, 2, 16);
        b.ka_is(abi::PASSES, Ext::grid_x());
    } else if cfg.kvsplit {
        b.ka_range(abi::PASSES, 2, 32);
        b.ka_is(abi::PASSES, Ext::grid_x());
    } else {
        b.ka_range(abi::PASSES, 1, 1);
        b.ka_is(abi::PASSES, Ext::c(1));
    }
    if cfg.fused {
        b.ka_is(abi::N_TOK, Ext::grid_y());
    }

    b.arg_tensor("q", Ext::grid_y() * Ext::c((QH * D) as i64));
    b.arg_tensor("q_scale", Ext::grid_y() * Ext::c((QH * 16) as i64));
    b.arg_tensor("unified_kv", Ext::sym("PC") * Ext::c(if cfg.a8w4 { 256 } else { 512 }));
    b.arg_tensor("unified_kv_scale", Ext::sym("PC") * Ext::c(if cfg.a8w4 { 32 } else { 16 }));
    b.arg_tensor("kv", Ext::sym("PS") * Ext::c(512));
    b.arg_tensor("kv_scale", Ext::sym("PS") * Ext::c(16));
    b.arg_tensor("attn_sink", Ext::c(64 * 4));
    b.arg_tensor("out", if cfg.kvsplit { Ext::c(0) } else { Ext::grid_y() * Ext::c((QH * D * 2) as i64) });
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
    } else if cfg.fused {
        let ws_r_bytes = Ext::grid_y() * Ext::grid_x() * Ext::c(64 * 512 * 4);
        let ws_l_bytes = Ext::grid_y() * Ext::grid_x() * Ext::c(64 * 4);
        b.arg_tensor("partial_r", ws_r_bytes.clone());
        b.arg_tensor("partial_lse", ws_l_bytes.clone());
        b.arg_tensor("ctr", Ext::grid_y() * Ext::c(4));
        b.buf_region("ws_r", "partial_r", Ext::c(0), ws_r_bytes);
        b.buf_region("ws_l", "partial_lse", Ext::c(0), ws_l_bytes);
        b.buf_trust(
            "ws_r",
            "last-arriver atomic protocol: all 4 waves publish SCOPE_DEV partial_r, execute fence_release + WG barrier before lane 0 increments SCOPE_DEV ticket, and the sole ticket == passes - 1 WG executes fence_acquire before reading all splits",
        );
        b.buf_trust(
            "ws_l",
            "last-arriver atomic protocol: all 4 waves publish SCOPE_DEV partial_lse, execute fence_release + WG barrier before lane 0 increments SCOPE_DEV ticket, and the sole ticket == passes - 1 WG executes fence_acquire before reading all splits",
        );
    } else if cfg.kvsplit {
        b.arg_tensor("partial_r", Ext::grid_y() * Ext::grid_x() * Ext::c(64 * 512 * 4));
        b.arg_tensor("partial_lse", Ext::grid_y() * Ext::grid_x() * Ext::c(64 * 4));
    } else {
        b.arg_tensor("partial_r", Ext::c(0));
        b.arg_tensor("partial_lse", Ext::c(0));
    }

    let mut lds = LdsPlan::new();
    let slots = cfg.slots as u32;
    let use_staggered = matches!(cfg.slots, 2 | 4);
    let vpa_slots = if use_staggered { 2u32 } else { 1u32 };
    let swa_slots = 2u32;
    let csa_slot_bytes = if cfg.a8w4 { CSA_F4_SLOT } else { KV_F8_SLOT };
    let (kv_csa, kv_swa) = if (csa_slot_bytes as i64) * (slots as i64) >= (KV_F8_SLOT as i64) * (swa_slots as i64) {
        let kc = lds.ring("KV_CSA", csa_slot_bytes as i64, slots, Layout::Linear);
        let ks = lds.ring_over("KV_SWA", KV_F8_SLOT as i64, swa_slots, &[&kc]);
        (kc, ks)
    } else {
        let ks = lds.ring("KV_SWA", KV_F8_SLOT as i64, swa_slots, Layout::Linear);
        let kc = lds.ring_over("KV_CSA", csa_slot_bytes as i64, slots, &[&ks]);
        (kc, ks)
    };
    let sc_csa = lds.ring("SC_CSA", SC_SLOT as i64, slots, Layout::Linear);
    let sc_swa = lds.ring_over("SC_SWA", SC_SLOT as i64, swa_slots, &[&sc_csa]);
    let use_v_parity = cfg.fast && cfg.a8w4 && use_staggered;
    let v_slot_bytes = if use_v_parity { V_FAST_SLOT_BYTES } else { V_BF16_BYTES };
    let v_csa = lds.ring("V_CSA", v_slot_bytes, vpa_slots, Layout::Linear);
    let p_csa = lds.ring("P_CSA", P_EXCH_BYTES, vpa_slots, Layout::Linear);
    let a_csa = lds.ring("A_CSA", A_EXCH_BYTES, vpa_slots, Layout::Linear);
    let v_swa = lds.ring_over("V_SWA", v_slot_bytes, vpa_slots, &[&v_csa]);
    let p_swa = lds.ring_over("P_SWA", P_EXCH_BYTES, vpa_slots, &[&p_csa]);
    let a_swa = lds.ring_over("A_SWA", A_EXCH_BYTES, vpa_slots, &[&a_csa]);
    let a_fin = lds.tile_over("A_FIN", A_EXCH_BYTES, &[&a_csa, &a_swa]);
    let o_per_wave = if cfg.cluster || cfg.kvsplit || cfg.fused { 64 * 528i64 } else { 64 * 272i64 };
    let o_stage = lds.private("O_STAGE", o_per_wave, 4, &[&kv_swa, &sc_swa, &v_csa, &kv_csa, &sc_csa, &v_swa]);
    lds.commit(&mut b);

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
    } else if cfg.kvsplit || cfg.fused {
        (b.let_(Op::WorkgroupIdX), b.let_(Op::WorkgroupIdY))
    } else {
        (b.c_i32(0), b.let_(Op::WorkgroupIdY))
    };

    let tid = b.let_(Op::WorkitemId);
    let lane = b.let_(Op::AndI32(Opnd::Val(tid), Opnd::I32(31)));
    let wv = b.let_(Op::LshrI32(Opnd::Val(tid), Opnd::I32(5)));
    let w = b.read_first_lane(wv);
    b.assume_trusted(w, Ext::c(0), Ext::c(3), "128 threads = 4 wave32s (w in 0..=3)");
    let m = b.let_(Op::AndI32(Opnd::Val(lane), Opnd::I32(15)));
    let h = b.let_(Op::LshrI32(Opnd::Val(lane), Opnd::I32(4)));

    let sc_raw = b.let_(Op::KernargI32 { offset: abi::SOFTMAX_SCALE });
    let sc_f = b.let_(Op::BitcastF32(Opnd::Val(sc_raw)));
    let log2e = b.c_f32(std::f32::consts::LOG2_E);
    let scale_b2 = b.mul_f32(sc_f, log2e);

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
    // Issue `attn_sink` global load (`0` SGPRs across `mainloop_v41`!) right alongside `indptr` so both HBM fetches overlap!
    let pre_cluster_sink_v = if cfg.cluster {
        let total_workers = b.bind_i32(ev(passes) * 4);
        let qh_v = b.c_i32(QH);
        let h_per_w0 = ceil_div_small(&mut b, qh_v, total_workers);
        let h_per_w = b.bind_i32(ev(h_per_w0).max(1).min(8));
        let worker = b.bind_i32(ev(split_idx) * 4 + ev(w));
        let wh_lo_v = b.bind_i32((ev(worker) * ev(h_per_w)).min(QH));
        let sink_lane = b.bind_i32((ev(wh_lo_v) + (ev(lane) & 7)).max(0).min(QH - 1));
        let sink_off = b.let_(Op::ShlI32(Opnd::Val(sink_lane), Opnd::I32(2)));
        let psink_v = b.let_(Op::PtrAdd { base: Opnd::Val(psink), byte_off: Opnd::Val(sink_off) });
        Some(b.load_global(psink_v, 0, MemTy::B32))
    } else {
        None
    };
    let pre_kvsplit_sink_v = if cfg.kvsplit || cfg.fused {
        let soff = b.bind_i32((ev(w) * 16 + ev(m)) * 4);
        let ps_h = b.let_(Op::PtrAdd { base: Opnd::Val(psink), byte_off: Opnd::Val(soff) });
        Some(b.load_global(ps_h, 0, MemTy::B32))
    } else {
        None
    };

    b.assume_trusted(ps, Ext::c(0), Ext::sym("NNZP"), "host CSR contract: 0 <= kv_indptr_prefix[n] <= NNZP");
    b.assume_trusted(pe, Ext::c(0), Ext::sym("NNZP"), "host CSR contract: 0 <= kv_indptr_prefix[n+1] <= NNZP");
    b.assume_trusted(es, Ext::c(0), Ext::sym("NNZE"), "host CSR contract: 0 <= kv_indptr_extend[n] <= NNZE");
    b.assume_trusted(ee, Ext::c(0), Ext::sym("NNZE"), "host CSR contract: 0 <= kv_indptr_extend[n+1] <= NNZE");

    let nnz_p = b.bind_i32((ev(pe) - ev(ps)).max(0).min(65536));
    let nnz_e = b.bind_i32((ev(ee) - ev(es)).max(0).min(65536));
    let tot_nnz = b.add_i32(nnz_p, Opnd::Val(nnz_e));

    // Disjoint-phase `CSA | SWA` split partition packed contiguously into `[0 .. active_splits)`!
    let (p_lo, csa_len, e_lo, swa_len, active_splits) = if cfg.cluster || cfg.kvsplit || cfg.fused {
        let ntiles_p = b.bind_i32((ev(nnz_p) + 63) >> 6);
        let ntiles_e = b.bind_i32((ev(nnz_e) + 63) >> 6);
        let tot_tiles = b.add_i32(ntiles_p, Opnd::Val(ntiles_e));
        let min_pe = b.let_(Op::MinI32(Opnd::Val(ntiles_p), Opnd::Val(ntiles_e)));
        let both = b.cmp(CmpPred::Gt, CmpTy::I32, min_pe, Opnd::I32(0));

        let tot_safe = b.bind_i32(ev(tot_tiles).max(1));
        let num_se = b.bind_i32(ev(ntiles_e) * ev(passes) + (ev(tot_safe) >> 1));
        let num_se_adj = b.bind_i32((ev(num_se) - ev(tot_safe) + 1).max(0));
        let se_q = ceil_div_small(&mut b, num_se_adj, tot_safe);
        let pm1 = b.bind_i32((ev(passes) - 1).max(1));
        let se_cap = b.let_(Op::MinI32(Opnd::Val(ntiles_e), Opnd::Val(pm1)));
        let s_e0 = b.bind_i32(ev(se_q).max(1).min(ev(se_cap)));
        let s_p0 = b.bind_i32((ev(passes) - ev(s_e0)).max(1));
        // Clamp active CSA/SWA splits to `ntiles_p` and `ntiles_e` so ALL non-empty splits pack contiguously in `[0 .. s_p + s_e)`!
        let s_p = b.bind_i32(ev(s_p0).min(ev(ntiles_p)).max(1));
        let s_e = b.bind_i32(ev(s_e0).min(ev(ntiles_e)).max(1));

        let p_ceil = ceil_div_small(&mut b, ntiles_p, s_p);
        let tot_ceil = ceil_div_small(&mut b, tot_tiles, passes);
        let tot_plus1 = b.add_i32(tot_ceil, Opnd::I32(1));
        let fit_disjoint = b.cmp(CmpPred::Le, CmpTy::I32, p_ceil, Opnd::Val(tot_plus1));
        let fit_i = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(fit_disjoint), a: Opnd::I32(1), b: Opnd::I32(0) });
        let use_disjoint = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(both), a: Opnd::Val(fit_i), b: Opnd::I32(0) });
        let is_disj = b.cmp(CmpPred::Ne, CmpTy::I32, use_disjoint, Opnd::I32(0));

        let bresenham = |b: &mut FnBuilder, idx: ValueId, count: ValueId, ways: ValueId| -> (ValueId, ValueId) {
            let cp1 = b.add_i32(count, Opnd::I32(1));
            let c_ceil = ceil_div_small(b, cp1, ways);
            let q = b.bind_i32((ev(c_ceil) - 1).max(0));
            let rem = b.bind_i32((ev(count) - ev(q) * ev(ways)).max(0));
            let lo = b.bind_i32(ev(idx) * ev(q) + ev(idx).min(ev(rem)));
            let idx1 = b.add_i32(idx, Opnd::I32(1));
            let hi = b.bind_i32(ev(idx1) * ev(q) + ev(idx1).min(ev(rem)));
            (lo, hi)
        };

        let in_p = b.cmp(CmpPred::Lt, CmpTy::I32, split_idx, Opnd::Val(s_p));
        let sp_idx = b.let_(Op::MinI32(Opnd::Val(split_idx), Opnd::Val(s_p)));
        let (dp_lo0, dp_hi0) = bresenham(&mut b, sp_idx, ntiles_p, s_p);
        let dp_lo = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(in_p), a: Opnd::Val(dp_lo0), b: Opnd::Val(ntiles_p) });
        let dp_hi = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(in_p), a: Opnd::Val(dp_hi0), b: Opnd::Val(ntiles_p) });

        let se_idx = b.bind_i32((ev(split_idx) - ev(s_p)).max(0).min(ev(s_e)));
        let (de_lo0, de_hi0) = bresenham(&mut b, se_idx, ntiles_e, s_e);
        let z0 = b.c_i32(0);
        let de_lo = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(in_p), a: Opnd::Val(z0), b: Opnd::Val(de_lo0) });
        let de_hi = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(in_p), a: Opnd::Val(z0), b: Opnd::Val(de_hi0) });

        let act_bal = b.bind_i32(ev(tot_tiles).min(ev(passes)).max(1));
        let bal_idx = b.let_(Op::MinI32(Opnd::Val(split_idx), Opnd::Val(act_bal)));
        let (bt_lo, bt_hi) = bresenham(&mut b, bal_idx, tot_tiles, act_bal);
        let bp_lo = b.let_(Op::MinI32(Opnd::Val(bt_lo), Opnd::Val(ntiles_p)));
        let bp_hi = b.let_(Op::MinI32(Opnd::Val(bt_hi), Opnd::Val(ntiles_p)));
        let be_lo = b.bind_i32((ev(bt_lo) - ev(ntiles_p)).max(0));
        let be_hi = b.bind_i32((ev(bt_hi) - ev(ntiles_p)).max(0));

        let act_disj = b.bind_i32((ev(s_p) + ev(s_e)).min(ev(passes)).max(1));
        let act_s = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(is_disj), a: Opnd::Val(act_disj), b: Opnd::Val(act_bal) });

        let c_tlo = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(is_disj), a: Opnd::Val(dp_lo), b: Opnd::Val(bp_lo) });
        let c_thi = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(is_disj), a: Opnd::Val(dp_hi), b: Opnd::Val(bp_hi) });
        let e_tlo = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(is_disj), a: Opnd::Val(de_lo), b: Opnd::Val(be_lo) });
        let e_thi = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(is_disj), a: Opnd::Val(de_hi), b: Opnd::Val(be_hi) });

        let p_lo_r = b.bind_i32(ev(c_tlo) * 64);
        let p_hi_r = b.bind_i32(ev(c_thi) * 64);
        let p_lo = b.let_(Op::MinI32(Opnd::Val(p_lo_r), Opnd::Val(nnz_p)));
        let p_hi = b.let_(Op::MinI32(Opnd::Val(p_hi_r), Opnd::Val(nnz_p)));
        let csa_len = b.bind_i32((ev(p_hi) - ev(p_lo)).max(0));

        let e_lo_r = b.bind_i32(ev(e_tlo) * 64);
        let e_hi_r = b.bind_i32(ev(e_thi) * 64);
        let e_lo = b.let_(Op::MinI32(Opnd::Val(e_lo_r), Opnd::Val(nnz_e)));
        let e_hi = b.let_(Op::MinI32(Opnd::Val(e_hi_r), Opnd::Val(nnz_e)));
        let swa_len = b.bind_i32((ev(e_hi) - ev(e_lo)).max(0));
        (p_lo, csa_len, e_lo, swa_len, act_s)
    } else {
        let z = b.c_i32(0);
        let one = b.c_i32(1);
        (z, nnz_p, z, nnz_e, one)
    };

    let tot_stream_len = b.add_i32(csa_len, Opnd::Val(swa_len));
    let has_any_tok = b.cmp(CmpPred::Gt, CmpTy::I32, tot_stream_len, Opnd::I32(0));

    let max_dim1 = Opnd::I32(0x7fff_ffff);
    let k_lds_csa = b.bind_i32(ev(m) * (if cfg.a8w4 { CSA_F4_ROW } else { KV_F8_ROW }) + ev(h) * 16);
    let k_lds_swa = b.bind_i32(ev(m) * KV_F8_ROW + ev(h) * 16);
    let v_write_off = b.bind_i32((ev(w) * 16 + ev(m)) * V_BF16_ROW);
    let v_read_off = b.bind_i32(((ev(lane) >> 4) * 8 + (ev(lane) & 7)) * V_BF16_ROW + ((ev(lane) >> 3) & 1) * 16);
    let v_fast_read_off = b.bind_i32(((ev(lane) >> 4) * 8 + (ev(lane) & 7)) * V_FAST_ROW + ((ev(lane) >> 3) & 1) * 16);

    let state_sv: StageVal;
    {
        let mut u = Units::new();
        let (_, st) = u.capture(&mut b, "mainloop_v41", |b| {
            let ninf = b.c_f32(f32::NEG_INFINITY);
            let zf = b.c_f32(0.0);
            let z8 = b.frag_cat(&[Opnd::I32(0); 8]);
            let mut init_decls = vec![(DType::F32, Opnd::Val(ninf)), (DType::F32, Opnd::Val(zf))];
            init_decls.extend(vec![(DType::Frag8, Opnd::Val(z8)); O_TILES]);
            let outer_vars = b.declare_vars(&init_decls);
            if use_staggered {
                for k in 0..O_TILES {
                    b.reg_group(amdgpu_dsl::RegRef::Var(outer_vars[2 + k]), if k < 16 { 2 } else { 3 });
                }
            }

            let zq16 = b.frag_cat(&[Opnd::I32(0); 16]);
            let zq4 = b.frag_cat(&[Opnd::I32(0); 4]);
            let zq1 = b.c_i32(0);
            let mut q_decls = vec![(DType::Frag16, Opnd::Val(zq16)); 4];
            q_decls.push((DType::Frag4, Opnd::Val(zq4)));
            q_decls.push((DType::I32, Opnd::Val(zq1)));
            let q_vars = b.declare_vars(&q_decls);
            if use_staggered {
                for (f, &qv) in q_vars[0..4].iter().enumerate() {
                    b.reg_group(amdgpu_dsl::RegRef::Var(qv), if f < 2 { 2 } else { 3 });
                }
                b.reg_group(amdgpu_dsl::RegRef::Var(q_vars[4]), 0);
            }
            let p_sink_q = (!cfg.cluster && !cfg.kvsplit && !cfg.fused).then_some(psink);

            b.begin_if(has_any_tok);
            {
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
                let qs_raw = b.load_global(pqsr, 0, MemTy::B128);
                let sink = p_sink_q.map(|ps| {
                    let sink_off = b.bind_i32((ev(w) * 16 + ev(m)) * 4);
                    let psink_h = b.let_(Op::PtrAdd { base: Opnd::Val(ps), byte_off: Opnd::Val(sink_off) });
                    b.load_global(psink_h, 0, MemTy::B32)
                });
                for (f, &v) in qf.iter().enumerate() {
                    b.set_var(q_vars[f], Opnd::Val(v));
                }
                b.set_var(q_vars[4], Opnd::Val(qs_raw));
                if let Some(s) = sink {
                    let si = b.bitcast_i32(Opnd::Val(s));
                    b.set_var(q_vars[5], Opnd::Val(si));
                }
            }
            b.end_if();

            let has_csa = b.cmp(CmpPred::Gt, CmpTy::I32, csa_len, Opnd::I32(0));
            b.begin_if(has_csa);
            {
                let g1_csa = if cfg.a8w4 {
                    let tile = TensorTile { data_size: 1, tensor_dim: [Opnd::I32(256), max_dim1], stride0: Opnd::I32(256), tile: [256, 8], pad: Some((64, 4)), wg_mask: 0 };
                    b.tensor_desc_2d(&tile, Opnd::Val(pukv), Opnd::I32(0), Opnd::I32(0)).1
                } else {
                    let tile = TensorTile { data_size: 1, tensor_dim: [Opnd::I32(512), max_dim1], stride0: Opnd::I32(512), tile: [512, 8], pad: Some((128, 4)), wg_mask: 0 };
                    b.tensor_desc_2d(&tile, Opnd::Val(pukv), Opnd::I32(0), Opnd::I32(0)).1
                };
                let one_pc = b.c_i32(1);
                b.assume_trusted(one_pc, Ext::c(1), Ext::sym("PC"), "non-empty prefix CSR implies PC >= 1");
                b.assume_trusted(pe, Ext::c(1), Ext::sym("NNZP"), "non-empty prefix CSR implies 1 <= indptr[n+1] <= NNZP");
                let n_csa = b.bind_i32(((ev(csa_len) + 63) >> 6).max(1));
                let mut body = V41StreamBody {
                    fp4: cfg.a8w4,
                    lazy: cfg.lazy,
                    fast: cfg.fast,
                    v_parity: use_v_parity,
                    depth: cfg.slots,
                    compact_vgpr: !use_staggered,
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
                    q_frags: Vec::new(),
                    q_vars: q_vars.clone(),
                    qs_f8: Vec::new(),
                    qs_f4: Vec::new(),
                    scale_b2,
                    pool_sym: "PC",
                    nnz_sym: "NNZP",
                    v_fast_read_off,
                    init_vars: outer_vars.clone(),
                    vars: Vec::new(),
                    idx_init: None,
                    idx_pending: None,
                };
                if use_staggered {
                    body.run_staggered(b, n_csa);
                } else {
                    let mut pipe = Pipeline::new(Cadence::OneWindow, n_csa, csa_len, PAGE, Ext::c(1024));
                    pipe.slots = cfg.slots;
                    pipe.lazy_prologue = false;
                    pipe.scalar_exit = true;
                    pipe.external_state = Some(outer_vars.clone());
                    pipe.run(b, Role::All, &mut body);
                    b.wait_tensor(0);
                    b.wait_counter(WaitCtr::Async, 0);
                    b.wait_lds(0);
                    b.barrier();
                }
            }
            b.end_if();

            let has_swa = b.cmp(CmpPred::Gt, CmpTy::I32, swa_len, Opnd::I32(0));
            b.begin_if(has_swa);
            {
                let g1_swa = {
                    let tile = TensorTile { data_size: 1, tensor_dim: [Opnd::I32(512), max_dim1], stride0: Opnd::I32(512), tile: [512, 8], pad: Some((128, 4)), wg_mask: 0 };
                    b.tensor_desc_2d(&tile, Opnd::Val(pkv), Opnd::I32(0), Opnd::I32(0)).1
                };
                let one_ps = b.c_i32(1);
                b.assume_trusted(one_ps, Ext::c(1), Ext::sym("PS"), "non-empty extend CSR implies PS >= 1");
                b.assume_trusted(ee, Ext::c(1), Ext::sym("NNZE"), "non-empty extend CSR implies 1 <= indptr_extend[n+1] <= NNZE");
                let n_swa = b.bind_i32(((ev(swa_len) + 63) >> 6).max(1));
                let mut body = V41StreamBody {
                    fp4: false,
                    lazy: cfg.lazy,
                    fast: cfg.fast,
                    v_parity: use_v_parity,
                    depth: swa_slots as u8,
                    compact_vgpr: !use_staggered,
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
                    q_frags: Vec::new(),
                    q_vars: q_vars.clone(),
                    qs_f8: Vec::new(),
                    qs_f4: Vec::new(),
                    scale_b2,
                    pool_sym: "PS",
                    nnz_sym: "NNZE",
                    v_fast_read_off,
                    init_vars: outer_vars.clone(),
                    vars: Vec::new(),
                    idx_init: None,
                    idx_pending: None,
                };
                if use_staggered {
                    body.run_staggered(b, n_swa);
                } else {
                    let mut pipe = Pipeline::new(Cadence::OneWindow, n_swa, swa_len, PAGE, Ext::c(1024));
                    pipe.slots = swa_slots as u8;
                    pipe.lazy_prologue = false;
                    pipe.scalar_exit = true;
                    pipe.external_state = Some(outer_vars.clone());
                    pipe.run(b, Role::All, &mut body);
                    b.wait_tensor(0);
                    b.wait_counter(WaitCtr::Async, 0);
                    b.wait_lds(0);
                    b.barrier();
                }
            }
            b.end_if();

            let mut out = Vec::with_capacity(VARS + 1);
            out.push(b.add_f32(Opnd::Var(outer_vars[0]), Opnd::F32(0.0)));
            out.push(b.add_f32(Opnd::Var(outer_vars[1]), Opnd::F32(0.0)));
            for k in 0..O_TILES {
                out.push(b.frag_slice(Opnd::Var(outer_vars[2 + k]), 0, 8));
            }
            out.push(b.add_i32(Opnd::Var(q_vars[5]), Opnd::I32(0)));
            out
        });
        state_sv = sval("state", st, 32);
        StageInst::new("mma.mla_v41", Prim::A, "mla.mainloop", contract(), u)
            .param("prec", if cfg.a8w4 { "a8w4" } else { "a8w8" })
            .param("slots", cfg.slots as i64)
            .param("producer", "move.mla_kv_gather")
            .handover({
                let sv = state_sv.clone();
                move |_b| (vec![sv.clone()], Vec::new())
            })
            .emit(&mut b);
    }

    // `finalize_v41` computes ONLY `(lse, inv0, inv1, inv2, inv3)` (`5` scalars instead of `257` VGPRs!), eliminating 256 `f_vars` VGPRs
    // and 512 cross-branch `v_mov_b32` copies; `o_store_v41` / `cluster_reduce_v41` apply `inv[hg]` on the fly!
    let fin_sv: StageVal;
    {
        let mut u = Units::new();
        let (_, fin_vals) = u.capture(&mut b, "finalize_v41", |b| {
            let ninf = b.c_f32(f32::NEG_INFINITY);
            let zero_f = b.c_f32(0.0);
            let one_f = b.c_f32(1.0);
            let f_vars = b.declare_vars(&[
                (DType::F32, Opnd::Val(ninf)),
                (DType::F32, Opnd::Val(zero_f)),
                (DType::F32, Opnd::Val(zero_f)),
                (DType::F32, Opnd::Val(zero_f)),
                (DType::F32, Opnd::Val(zero_f)),
            ]);

            let fin_cond = if cfg.kvsplit || cfg.fused {
                let sp0_i = b.bind_i32(1 - ev(split_idx).min(1).max(0));
                let active_i = b.bind_i32(ev(tot_stream_len).max(ev(sp0_i)));
                b.cmp(CmpPred::Gt, CmpTy::I32, active_i, Opnd::I32(0))
            } else {
                has_any_tok
            };
            b.begin_if(fin_cond);
            {
                let m_tok = state_sv.values[0];
                let l_sum = half_sum(b, Opnd::Val(state_sv.values[1]));
                let sink_eff = if cfg.cluster {
                    ninf
                } else if cfg.kvsplit || cfg.fused {
                    let sp0 = b.cmp(CmpPred::Eq, CmpTy::I32, split_idx, Opnd::I32(0));
                    let sf = f32_of(b, pre_kvsplit_sink_v.unwrap());
                    b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(sp0), a: Opnd::Val(sf), b: Opnd::Val(ninf) })
                } else {
                    f32_of(b, state_sv.values[VARS])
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
                b.set_var(f_vars[0], Opnd::Val(lse));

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
                for hg in 0..O_HG {
                    b.set_var(f_vars[1 + hg], Opnd::Val(invs[hg]));
                }
            }
            b.end_if();
            f_vars.iter().map(|&fv| b.add_f32(Opnd::Var(fv), Opnd::F32(0.0))).collect::<Vec<_>>()
        });
        fin_sv = sval("finalized", fin_vals, 32);
        StageInst::new("map.mla_finalize", Prim::E, "mla.finalize", contract_in(vec![state_sv.clone()]), u)
            .param("dtype", if cfg.cluster || cfg.kvsplit || cfg.fused { "f32 partial" } else { "bf16" })
            .param("form", "v41")
            .handover({
                let sv = fin_sv.clone();
                move |_b| (vec![sv.clone()], Vec::new())
            })
            .emit(&mut b);
    }

    if cfg.kvsplit || cfg.fused {
        let dev_pol = CachePolicy { sc0: false, sc1: true, nt: false };
        let pol_p = if cfg.fused { dev_pol } else { CachePolicy::default() };
        let mut u = Units::new();
        u.capture(&mut b, "kvsplit_store_v41", |b| {
            let pr = kp(b, abi::PARTIAL_R);
            let plse = kp(b, abi::PARTIAL_LSE);
            let split_slot = b.bind_i32(ev(n_idx) * ev(passes) + ev(split_idx));
            let lse_off = b.bind_i32((ev(split_slot) * QH + ev(w) * 16 + ev(m)) * 4);
            let pl = b.let_(Op::PtrAdd { base: Opnd::Val(plse), byte_off: Opnd::Val(lse_off) });
            if cfg.fused {
                b.buf_produce("ws_l", split_idx);
            }
            b.store_global_c(pl, 0, fin_sv.values[0], MemTy::B32, false, pol_p);
            if cfg.fused {
                b.tile_end();
            }

            b.begin_if(has_any_tok);
            {
                let wbase = b.bind_i32(o_stage.mine(w).base());
                let ow_base = b.bind_i32(ev(wbase) + ev(m) * 528 + ev(h) * 32);
                o_stage.mine(w).write(b, 0i32, |b| {
                    for hg in 0..O_HG {
                        let ip = b.let_(Op::Frag2Dup(Opnd::Val(fin_sv.values[1 + hg])));
                        for nt in 0..O_DT {
                            let ov = state_sv.values[2 + hg * O_DT + nt];
                            let p0 = b.frag_slice(Opnd::Val(ov), 0, 2);
                            let p1 = b.frag_slice(Opnd::Val(ov), 2, 2);
                            let p2 = b.frag_slice(Opnd::Val(ov), 4, 2);
                            let p3 = b.frag_slice(Opnd::Val(ov), 6, 2);
                            let s0 = b.pk_mul_f32(p0, ip);
                            let s1 = b.pk_mul_f32(p1, ip);
                            let s2 = b.pk_mul_f32(p2, ip);
                            let s3 = b.pk_mul_f32(p3, ip);
                            let lo4 = b.frag_cat(&[Opnd::Val(s0), Opnd::Val(s1)]);
                            let hi4 = b.frag_cat(&[Opnd::Val(s2), Opnd::Val(s3)]);
                            let a0 = b.add_i32(ow_base, Opnd::I32((hg as i32) * 16 * 528 + (nt as i32) * 64));
                            let a1 = b.add_i32(ow_base, Opnd::I32((hg as i32) * 16 * 528 + (nt as i32) * 64 + 16));
                            b.store_lds(a0, lo4, MemTy::B128, false);
                            b.store_lds(a1, hi4, MemTy::B128, false);
                        }
                    }
                });
                b.wait_lds(0);
                let l_rd = b.bind_i32(ev(wbase) + ev(lane) * 16);
                let g_wr = b.bind_i32(ev(split_slot) * (QH * D * 4) + ev(w) * 512 + ev(lane) * 16);
                for ch in 0..4i32 {
                    let rows16: Vec<ValueId> = o_stage.mine(w).read_back(b, 0i32, |b| {
                        (0..16i32)
                            .map(|sub| {
                                let hd = ch * 16 + sub;
                                let la = b.add_i32(l_rd, Opnd::I32(hd * 528));
                                b.load_lds_b128(la)
                            })
                            .collect()
                    });
                    if cfg.fused {
                        b.buf_produce("ws_r", split_idx);
                    }
                    for pair in 0..8usize {
                        let hd0 = ch * 16 + (2 * pair as i32);
                        let goff = b.add_i32(g_wr, Opnd::I32(hd0 * (D * 4)));
                        let p_pair = b.let_(Op::PtrAdd { base: Opnd::Val(pr), byte_off: Opnd::Val(goff) });
                        b.store_global_c(p_pair, 0, rows16[2 * pair], MemTy::B128, false, pol_p);
                        b.store_global_c(p_pair, (D * 4) as u32, rows16[2 * pair + 1], MemTy::B128, false, pol_p);
                    }
                    if cfg.fused {
                        b.tile_end();
                    }
                }
            }
            b.else_();
            {
                let z4 = b.frag_cat(&[Opnd::I32(0); 4]);
                let g_wr = b.bind_i32(ev(split_slot) * (QH * D * 4) + ev(w) * 512 + ev(lane) * 16);
                if cfg.fused {
                    b.buf_produce("ws_r", split_idx);
                }
                for hd0 in (0..64i32).step_by(2) {
                    let goff = b.add_i32(g_wr, Opnd::I32(hd0 * (D * 4)));
                    let p_pair = b.let_(Op::PtrAdd { base: Opnd::Val(pr), byte_off: Opnd::Val(goff) });
                    b.store_global_c(p_pair, 0, z4, MemTy::B128, false, pol_p);
                    b.store_global_c(p_pair, (D * 4) as u32, z4, MemTy::B128, false, pol_p);
                }
                if cfg.fused {
                    b.tile_end();
                }
            }
            b.end_if();
            if cfg.fused {
                b.fence_release_lite();
                b.barrier();

                let pctr = kp(b, abi::CTR);
                let n_tok_v = b.let_(Op::KernargI32 { offset: abi::N_TOK });
                let cbytes = b.bind_i32(ev(n_tok_v) * 4);
                let cbytes_u = b.read_first_lane(cbytes);
                let r_ctr = b.buffer_desc_dyn(pctr, cbytes_u);
                let co = b.bind_i32(ev(n_idx) * 4);
                let tid0 = b.cmp(CmpPred::Eq, CmpTy::I32, tid, Opnd::I32(0));
                let oob = b.c_i32(0x7fff_ff00);
                let voff = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(tid0), a: Opnd::Val(co), b: Opnd::Val(oob) });
                let one = b.c_i32(1);
                let is_w0 = b.cmp(CmpPred::Eq, CmpTy::I32, w, Opnd::I32(0));
                let tix0 = SlotIdx::new(Opnd::I32(0), Opnd::I32(0));
                b.begin_if(is_w0);
                {
                    let ticket = b.buffer_atomic_add_ret_dev(r_ctr, voff, 0i32, 0, one);
                    let aw_lane = b.bind_i32(a_fin.base as i32 + ev(lane) * 4);
                    a_fin.at(&tix0).write(b, |b| b.store_lds(aw_lane, ticket, MemTy::B32, false));
                }
                b.end_if();
                b.wait_lds(0);
                b.barrier();

                let ticket_ld = a_fin.at(&tix0).read(b, |b| {
                    let a0_addr = b.c_i32(a_fin.base as i32);
                    b.load_lds_b32(a0_addr)
                });
                let ticket_u = b.read_first_lane(ticket_ld);
                let sp_m1 = b.add_i32(passes, Opnd::I32(-1));
                let is_last = b.cmp(CmpPred::Eq, CmpTy::I32, ticket_u, Opnd::Val(sp_m1));
                b.begin_if(is_last);
                {
                    let z0 = b.c_i32(0);
                    b.buffer_store_c(r_ctr, Some(Opnd::Val(voff)), 0i32, 0, z0, MemTy::B32, false, dev_pol);
                    b.fence_acquire_lite();

                    let ninf = b.c_f32(f32::NEG_INFINITY);
                    let zero_f = b.c_f32(0.0);
                    let thresh = b.c_f32(-1.0e37);
                    let tiny_f = b.c_f32(1.0e-30);
                    let wbase_lse = b.bind_i32(o_stage.mine(w).base());
                    let s0_v = b.c_i32(0);
                    // Preload ALL `[passes (<= 16), 16]` LSEs for wave `w`'s 16 heads in ONE parallel `16`-load burst into `O_STAGE` LDS!
                    let mut pre_lse = Vec::with_capacity(16);
                    b.buf_consume("ws_l", s0_v);
                    for sk_i in 0..16i32 {
                        let sk_raw = b.c_i32(sk_i);
                        let sk_in = b.cmp(CmpPred::Lt, CmpTy::I32, sk_raw, Opnd::Val(passes));
                        let sk = b.bind_i32(ev(sk_raw).max(0).min(ev(passes) - 1));
                        let sl_row = b.bind_i32((ev(n_idx) * ev(passes) + ev(sk)) * QH + ev(w) * 16 + ev(m));
                        let loff = b.bind_i32(ev(sl_row) * 4);
                        let pl_s = b.let_(Op::PtrAdd { base: Opnd::Val(plse), byte_off: Opnd::Val(loff) });
                        let raw_l = b.load_global_c(pl_s, 0, MemTy::B32, dev_pol);
                        let raw_f = f32_of(b, raw_l);
                        let val_f = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(sk_in), a: Opnd::Val(raw_f), b: Opnd::Val(ninf) });
                        pre_lse.push((sk_i, val_f));
                    }
                    b.tile_end();
                    o_stage.mine(w).write(b, 1i32, |b| {
                        for &(sk_i, vf) in &pre_lse {
                            let la = b.bind_i32(ev(wbase_lse) + (sk_i * 32 + ev(lane)) * 4);
                            b.store_lds(la, vf, MemTy::B32, false);
                        }
                    });
                    b.wait_lds(0);

                    let h_start = b.bind_i32(ev(w) * 16);
                    let h_end = b.add_i32(h_start, Opnd::I32(16));
                    let h_lv = b.begin_loop(&[(DType::I32, Opnd::Val(h_start))]);
                    let h_var = h_lv[0];
                    let h_v0 = b.add_i32(Opnd::Var(h_var), Opnd::I32(0));
                    let h_u0 = b.read_first_lane(h_v0);
                    let h_u = b.bitcast_i32(h_u0);
                    let h_idx = b.bind_i32(ev(h_u).max(0).min(QH - 1));
                    let hd_loc = b.bind_i32((ev(h_idx) - ev(w) * 16).max(0).min(15));

                    let z2 = b.let_(Op::Frag2Dup(Opnd::Val(zero_f)));
                    let s0 = b.c_i32(0);
                    let mut s_inits = vec![(DType::I32, Opnd::Val(s0)), (DType::F32, Opnd::Val(ninf)), (DType::F32, Opnd::Val(zero_f))];
                    for _ in 0..8 {
                        s_inits.push((DType::Frag2, Opnd::Val(z2)));
                    }
                    let s_lv = b.begin_loop(&s_inits);
                    let s_var = s_lv[0];
                    let m_acc = s_lv[1];
                    let l_acc = s_lv[2];
                    let o_accs: [VarId; 8] = std::array::from_fn(|p| s_lv[3 + p]);
                    let s_cur0 = b.add_i32(Opnd::Var(s_var), Opnd::I32(0));

                    let mut po_loads = Vec::with_capacity(4);
                    b.buf_consume("ws_r", s_cur0);
                    for kb in 0..4i32 {
                        let sk = b.bind_i32((ev(s_cur0) + kb).max(0).min(ev(passes) - 1));
                        let sl_row = b.bind_i32((ev(n_idx) * ev(passes) + ev(sk)) * QH + ev(h_idx));
                        let poff = b.bind_i32(ev(sl_row) * 2048 + ev(lane) * 64);
                        let po_s = b.let_(Op::PtrAdd { base: Opnd::Val(pr), byte_off: Opnd::Val(poff) });
                        let v0 = b.load_global_c(po_s, 0, MemTy::B128, dev_pol);
                        let v1 = b.load_global_c(po_s, 16, MemTy::B128, dev_pol);
                        let v2 = b.load_global_c(po_s, 32, MemTy::B128, dev_pol);
                        let v3 = b.load_global_c(po_s, 48, MemTy::B128, dev_pol);
                        po_loads.push([v0, v1, v2, v3]);
                    }
                    b.tile_end();
                    let lse_lds_vals: Vec<ValueId> = o_stage.mine(w).read_back(b, 1i32, |b| {
                        (0..4i32)
                            .map(|kb| {
                                let sk_cl = b.bind_i32((ev(s_cur0) + kb).max(0).min(15));
                                let la = b.bind_i32(ev(wbase_lse) + (ev(sk_cl) * 32 + ev(hd_loc)) * 4);
                                b.load_lds_b32(la)
                            })
                            .collect()
                    });

                    let mut m_cur = b.add_f32(Opnd::Var(m_acc), Opnd::F32(0.0));
                    let mut l_cur = b.add_f32(Opnd::Var(l_acc), Opnd::F32(0.0));
                    let mut c_cur: [ValueId; 8] = o_accs.map(|v| b.frag_slice(Opnd::Var(v), 0, 2));
                    for kb in 0..4usize {
                        let lim_kb = b.add_i32(passes, Opnd::I32(-(kb as i32)));
                        let sk_in = b.cmp(CmpPred::Lt, CmpTy::I32, s_cur0, Opnd::Val(lim_kb));
                        let lse_raw = f32_of(b, lse_lds_vals[kb]);
                        let lse_s = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(sk_in), a: Opnd::Val(lse_raw), b: Opnd::Val(ninf) });
                        let s_ok = b.cmp(CmpPred::Gt, CmpTy::F32, lse_s, Opnd::Val(thresh));
                        let acc_ok = b.cmp(CmpPred::Gt, CmpTy::F32, m_cur, Opnd::Val(thresh));
                        let lse_b2 = b.mul_f32(lse_s, log2e);
                        let m_next = b.max_f32(m_cur, lse_b2);
                        let m_a_safe = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(acc_ok), a: Opnd::Val(m_next), b: Opnd::Val(zero_f) });
                        let m_s_safe = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(s_ok), a: Opnd::Val(m_next), b: Opnd::Val(zero_f) });
                        let da = b.sub_f32(m_cur, m_a_safe);
                        let ds = b.sub_f32(lse_b2, m_s_safe);
                        let ea = b.exp2_f32(da);
                        let es_w = b.exp2_f32(ds);
                        let wa = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(acc_ok), a: Opnd::Val(ea), b: Opnd::Val(zero_f) });
                        let ws = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(s_ok), a: Opnd::Val(es_w), b: Opnd::Val(zero_f) });
                        let mask_i = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(s_ok), a: Opnd::I32(-1), b: Opnd::I32(0) });
                        let wa2 = b.let_(Op::Frag2Dup(Opnd::Val(wa)));
                        let ws2 = b.let_(Op::Frag2Dup(Opnd::Val(ws)));
                        for p in 0..8usize {
                            let v4 = po_loads[kb][p / 2];
                            let b0 = (p % 2) as u8 * 2;
                            let r0 = b.frag_slice(Opnd::Val(v4), b0, 1);
                            let r1 = b.frag_slice(Opnd::Val(v4), b0 + 1, 1);
                            let m0 = b.let_(Op::AndI32(Opnd::Val(r0), Opnd::Val(mask_i)));
                            let m1 = b.let_(Op::AndI32(Opnd::Val(r1), Opnd::Val(mask_i)));
                            let rp = b.frag2(m0, m1);
                            let a_sc = b.pk_mul_f32(c_cur[p], wa2);
                            c_cur[p] = b.pk_fma_f32(rp, ws2, a_sc);
                        }
                        let la = b.mul_f32(l_cur, wa);
                        l_cur = b.add_f32(la, ws);
                        m_cur = m_next;
                    }
                    b.set_var(m_acc, Opnd::Val(m_cur));
                    b.set_var(l_acc, Opnd::Val(l_cur));
                    for p in 0..8usize {
                        b.set_var(o_accs[p], Opnd::Val(c_cur[p]));
                    }
                    let s_nxt = b.add_i32(s_cur0, Opnd::I32(4));
                    b.set_var(s_var, Opnd::Val(s_nxt));
                    let s_done = b.cmp(CmpPred::Ge, CmpTy::I32, s_nxt, Opnd::Val(passes));
                    b.break_if(s_done);
                    b.end_loop();

                    let l_fin = b.add_f32(Opnd::Var(l_acc), Opnd::F32(0.0));
                    let has_l = b.cmp(CmpPred::Gt, CmpTy::F32, l_fin, Opnd::Val(tiny_f));
                    let l_den = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(has_l), a: Opnd::Val(l_fin), b: Opnd::F32(1.0) });
                    let inv_l0 = b.rcp_f32(l_den);
                    let inv_l = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(has_l), a: Opnd::Val(inv_l0), b: Opnd::Val(zero_f) });
                    let inv2 = b.let_(Op::Frag2Dup(Opnd::Val(inv_l)));
                    let mut b_dws = [Opnd::I32(0); 8];
                    for p in 0..8usize {
                        let cp = b.frag_slice(Opnd::Var(o_accs[p]), 0, 2);
                        let fn_p = b.pk_mul_f32(cp, inv2);
                        let s0_i = b.frag_slice(Opnd::Val(fn_p), 0, 1);
                        let s1_i = b.frag_slice(Opnd::Val(fn_p), 1, 1);
                        let f0 = f32_of(b, s0_i);
                        let f1 = f32_of(b, s1_i);
                        b_dws[p] = Opnd::Val(b.cvt_pk_bf16_f32(f0, f1));
                    }
                    let b_lo = b.frag_cat(&b_dws[0..4]);
                    let b_hi = b.frag_cat(&b_dws[4..8]);
                    let out_off = b.bind_i32((ev(n_idx) * QH + ev(h_idx)) * 1024 + ev(lane) * 32);
                    let po_h = b.let_(Op::PtrAdd { base: Opnd::Val(pout), byte_off: Opnd::Val(out_off) });
                    b.store_global(po_h, 0, b_lo, MemTy::B128, false);
                    b.store_global(po_h, 16, b_hi, MemTy::B128, false);

                    let h_nxt = b.add_i32(h_v0, Opnd::I32(1));
                    b.set_var(h_var, Opnd::Val(h_nxt));
                    let h_done = b.cmp(CmpPred::Ge, CmpTy::I32, h_nxt, Opnd::Val(h_end));
                    b.break_if(h_done);
                    b.end_loop();
                }
                b.end_if();
            }
        });
        StageInst::new("move.mla_o_store", Prim::M, "mla.o_store", contract_in(vec![state_sv, fin_sv]), u)
            .param("dtype", if cfg.fused { "bf16" } else { "f32" })
            .param("form", if cfg.fused { "v41_kvsplitf" } else { "v41_kvsplit" })
            .emit(&mut b);
    } else if !cfg.cluster {
        let mut u = Units::new();
        u.capture(&mut b, "o_store_v41", |b| {
            let row_sub = b.let_(Op::LshrI32(Opnd::Val(tid), Opnd::I32(6)));
            let col_sub = b.bind_i32((ev(tid) & 63) * 16);
            let out_tok_off = b.bind_i32(ev(n_idx) * (QH * D * 2) + ev(row_sub) * 1024 + ev(col_sub));
            b.begin_if(has_any_tok);
            {
                let wbase = b.bind_i32(o_stage.mine(w).base());
                let ow_base = b.bind_i32(ev(wbase) + ev(m) * 272 + ev(h) * 16);
                o_stage.mine(w).write(b, 0i32, |b| {
                    for hg in 0..O_HG {
                        let ip = b.let_(Op::Frag2Dup(Opnd::Val(fin_sv.values[1 + hg])));
                        for nt in 0..O_DT {
                            let ov = state_sv.values[2 + hg * O_DT + nt];
                            let dws: Vec<Opnd> = (0..4u8)
                                .map(|k| {
                                    let p2 = b.frag_slice(Opnd::Val(ov), 2 * k, 2);
                                    let sp = b.pk_mul_f32(p2, ip);
                                    let s0 = b.frag_slice(Opnd::Val(sp), 0, 1);
                                    let s1 = b.frag_slice(Opnd::Val(sp), 1, 1);
                                    let e0 = f32_of(b, s0);
                                    let e1 = f32_of(b, s1);
                                    Opnd::Val(b.cvt_pk_bf16_f32(e0, e1))
                                })
                                .collect();
                            let bf4 = b.frag_cat(&dws);
                            let la = b.add_i32(ow_base, Opnd::I32((hg as i32) * 16 * 272 + (nt as i32) * 32));
                            b.store_lds(la, bf4, MemTy::B128, false);
                        }
                    }
                });
                b.wait_lds(0);
                // Remap `lane` (`0..31`) to `sub_row = h` (`0..1`) x `col16 = m * 16` (`256 B` contiguous per head!):
                // 32 conflict-free `ds_load_b128`s + 32 coalesced 256B `store_global_c(NT)`s (`0` page-boundary overhang!).
                let l_rd = b.bind_i32(ev(wbase) + ev(h) * 272 + ev(m) * 16);
                let g_wr = b.bind_i32(ev(n_idx) * (QH * D * 2) + ev(h) * (D * 2) + ev(w) * 256 + ev(m) * 16);
                for chunk in 0..2i32 {
                    let rows16: Vec<ValueId> = o_stage.mine(w).read_back(b, 0i32, |b| {
                        (0..16i32)
                            .map(|p| {
                                let pair = chunk * 16 + p;
                                let la = b.add_i32(l_rd, Opnd::I32(pair * 2 * 272));
                                b.load_lds_b128(la)
                            })
                            .collect()
                    });
                    for (p, &vec4) in rows16.iter().enumerate() {
                        let pair = chunk * 16 + (p as i32);
                        let goff = b.add_i32(g_wr, Opnd::I32(pair * 2 * (D * 2)));
                        let po = b.let_(Op::PtrAdd { base: Opnd::Val(pout), byte_off: Opnd::Val(goff) });
                        b.store_global_c(po, 0, vec4, MemTy::B128, false, CachePolicy::NT);
                    }
                }
            }
            b.else_();
            {
                let z4 = b.frag_cat(&[Opnd::I32(0); 4]);
                for pair in 0..32i32 {
                    let g_off = b.add_i32(out_tok_off, Opnd::I32(pair * 2048));
                    let po = b.let_(Op::PtrAdd { base: Opnd::Val(pout), byte_off: Opnd::Val(g_off) });
                    b.store_global_c(po, 0, z4, MemTy::B128, false, CachePolicy::NT);
                }
            }
            b.end_if();
        });
        StageInst::new("move.mla_o_store", Prim::M, "mla.o_store", contract_in(vec![state_sv, fin_sv]), u)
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

            let lse_off = b.bind_i32((ev(split_slot) * QH + ev(w) * 16 + ev(m)) * 4);
            let pl = b.let_(Op::PtrAdd { base: Opnd::Val(plse), byte_off: Opnd::Val(lse_off) });
            b.buf_produce("ws_l", split_idx);
            b.store_global_c(pl, 0, fin_sv.values[0], MemTy::B32, false, se_pol);
            b.tile_end();

            // Unconditionally publish `partial_r` for every split in `[0 .. passes)`: on empty splits (`!has_any_tok`), `state_sv` and `fin_sv`
            // are initialized to exact `0.0`, so `0.0 * 0.0 == 0.0` writes clean zeros before `cluster_barrier` with zero branch/code duplication!
            {
                let wbase = b.bind_i32(o_stage.mine(w).base());
                let ow_base = b.bind_i32(ev(wbase) + ev(m) * 528 + ev(h) * 32);
                o_stage.mine(w).write(b, 0i32, |b| {
                    for hg in 0..O_HG {
                        let ip = b.let_(Op::Frag2Dup(Opnd::Val(fin_sv.values[1 + hg])));
                        for nt in 0..O_DT {
                            let ov = state_sv.values[2 + hg * O_DT + nt];
                            let p0 = b.frag_slice(Opnd::Val(ov), 0, 2);
                            let p1 = b.frag_slice(Opnd::Val(ov), 2, 2);
                            let p2 = b.frag_slice(Opnd::Val(ov), 4, 2);
                            let p3 = b.frag_slice(Opnd::Val(ov), 6, 2);
                            let s0 = b.pk_mul_f32(p0, ip);
                            let s1 = b.pk_mul_f32(p1, ip);
                            let s2 = b.pk_mul_f32(p2, ip);
                            let s3 = b.pk_mul_f32(p3, ip);
                            let lo4 = b.frag_cat(&[Opnd::Val(s0), Opnd::Val(s1)]);
                            let hi4 = b.frag_cat(&[Opnd::Val(s2), Opnd::Val(s3)]);
                            let a0 = b.add_i32(ow_base, Opnd::I32((hg as i32) * 16 * 528 + (nt as i32) * 64));
                            let a1 = b.add_i32(ow_base, Opnd::I32((hg as i32) * 16 * 528 + (nt as i32) * 64 + 16));
                            b.store_lds(a0, lo4, MemTy::B128, false);
                            b.store_lds(a1, hi4, MemTy::B128, false);
                        }
                    }
                });
                b.wait_lds(0);
                let l_rd = b.bind_i32(ev(wbase) + ev(lane) * 16);
                let g_wr = b.bind_i32(ev(split_slot) * (65 * D * 4) + ev(w) * 512 + ev(lane) * 16);
                let c0_i = b.c_i32(0);
                let c_lv = b.begin_loop(&[(DType::I32, Opnd::Val(c0_i))]);
                let c_var = c_lv[0];
                let ch0 = b.add_i32(Opnd::Var(c_var), Opnd::I32(0));
                let ch = b.bind_i32(ev(ch0).max(0).min(3));
                let rows16: Vec<ValueId> = o_stage.mine(w).read_back(b, 0i32, |b| {
                    (0..16i32)
                        .map(|sub| {
                            let hd = b.bind_i32(ev(ch) * 16 + sub);
                            let la = b.bind_i32(ev(l_rd) + ev(hd) * 528);
                            b.load_lds_b128(la)
                        })
                        .collect()
                });
                b.buf_produce("ws_r", split_idx);
                for pair in 0..8usize {
                    let hd0 = b.bind_i32(ev(ch) * 16 + (2 * pair as i32));
                    let goff = b.bind_i32(ev(g_wr) + ev(hd0) * (D * 4));
                    let p_pair = b.let_(Op::PtrAdd { base: Opnd::Val(pr), byte_off: Opnd::Val(goff) });
                    b.store_global_c(p_pair, 0, rows16[2 * pair], MemTy::B128, false, se_pol);
                    b.store_global_c(p_pair, (D * 4) as u32, rows16[2 * pair + 1], MemTy::B128, false, se_pol);
                }
                b.tile_end();
                let ch_nx = b.add_i32(ch0, Opnd::I32(1));
                b.set_var(c_var, Opnd::Val(ch_nx));
                let ch_done = b.cmp(CmpPred::Ge, CmpTy::I32, ch_nx, Opnd::I32(4));
                b.break_if(ch_done);
                b.end_loop();
            }

            let sink_vec = pre_cluster_sink_v.unwrap();
            let total_workers = b.bind_i32(ev(passes) * 4);
            let qh_v = b.c_i32(QH);
            let h_per_w0 = ceil_div_small(b, qh_v, total_workers);
            let h_per_w = b.bind_i32(ev(h_per_w0).max(1).min(8));
            let worker = b.bind_i32(ev(split_idx) * 4 + ev(w));
            let wh_lo_v = b.bind_i32((ev(worker) * ev(h_per_w)).min(QH));
            let wh_hi_v = b.bind_i32((ev(wh_lo_v) + ev(h_per_w)).min(QH));
            let wh_lo = b.read_first_lane(wh_lo_v);
            let wh_hi = b.read_first_lane(wh_hi_v);
            b.assume_trusted(wh_lo, Ext::c(0), Ext::c(QH as i64), "worker head start in 0..=64");
            b.assume_trusted(wh_hi, Ext::c(0), Ext::c(QH as i64), "worker head end in 0..=64");
            let hds: [ValueId; 8] = std::array::from_fn(|q| b.bind_i32((ev(wh_lo) + (q as i32)).max(0).min(QH - 1)));
            let hd_valids: [ValueId; 8] = std::array::from_fn(|q| {
                let hq = b.add_i32(wh_lo, Opnd::I32(q as i32));
                b.cmp(CmpPred::Lt, CmpTy::I32, hq, Opnd::Val(wh_hi))
            });
            let sink_fs: [ValueId; 8] = std::array::from_fn(|q| {
                let su = b.read_lane(sink_vec, q as u8);
                f32_of(b, su)
            });

            let act_u = b.read_first_lane(active_splits);
            b.assume_trusted(act_u, Ext::c(1), Ext::grid_x(), "active splits in 1..=passes");
            let act_i = b.bitcast_i32(act_u);
            b.wait_counter(WaitCtr::Store, 0);
            b.barrier();
            b.cluster_barrier();
            b.buf_consume("ws_l", split_idx);
            b.tile_end();
            b.buf_consume("ws_r", split_idx);
            b.tile_end();

            let has_work = b.cmp(CmpPred::Lt, CmpTy::I32, wh_lo, Opnd::Val(wh_hi));
            b.begin_if(has_work);
            {
                let emit_spec_reduce = |b: &mut FnBuilder, q_cnt: usize, k_batch: usize| {
                    let ninf = b.c_f32(f32::NEG_INFINITY);
                    let zero_f = b.c_f32(0.0);
                    let one_f = b.c_f32(1.0);
                    let z2 = b.let_(Op::Frag2Dup(Opnd::Val(zero_f)));
                    let s0_val = b.c_i32(0);
                    let mut s_inits = vec![(DType::I32, Opnd::Val(s0_val))];
                    for _ in 0..q_cnt {
                        s_inits.push((DType::F32, Opnd::Val(ninf)));
                        s_inits.push((DType::F32, Opnd::Val(zero_f)));
                    }
                    for _ in 0..(q_cnt * 8) {
                        s_inits.push((DType::Frag2, Opnd::Val(z2)));
                    }
                    let s_lv = b.begin_loop(&s_inits);
                    let s_var = s_lv[0];
                    let m_accs: Vec<VarId> = (0..q_cnt).map(|q| s_lv[1 + 2 * q]).collect();
                    let l_accs: Vec<VarId> = (0..q_cnt).map(|q| s_lv[2 + 2 * q]).collect();
                    let o_accs: Vec<[VarId; 8]> = (0..q_cnt)
                        .map(|q| std::array::from_fn(|c| s_lv[1 + 2 * q_cnt + 8 * q + c]))
                        .collect();
                    let s_cur = b.add_i32(Opnd::Var(s_var), Opnd::I32(0));
                    // Exit immediately when the sequence has 0 tokens (`tot_nnz <= 0`) or `s_cur >= act_i`; tail lanes clamp `sk` to `passes - 1`
                    // (every split in `0 .. passes` unconditionally published `partial_lse` and `partial_r` before `cluster_barrier`!) and are masked out by `sk_in`.
                    let no_seq = b.cmp(CmpPred::Le, CmpTy::I32, tot_nnz, Opnd::I32(0));
                    let act_eff = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(no_seq), a: Opnd::I32(0), b: Opnd::Val(act_i) });
                    let s_done = b.cmp(CmpPred::Ge, CmpTy::I32, s_cur, Opnd::Val(act_eff));
                    b.break_if(s_done);

                    // Single-instruction multi-split LSE load when `q_cnt` is a power of 2 and `q_cnt * k_batch <= 32`!
                    let mut lse_vecs = Vec::with_capacity(k_batch);
                    let mut split_ins = Vec::with_capacity(k_batch);
                    let mut batch_vecs: Vec<Vec<[ValueId; 4]>> = Vec::with_capacity(k_batch);
                    let multi_lse = if q_cnt.is_power_of_two() && q_cnt * k_batch <= 32 {
                        let q_sh = q_cnt.trailing_zeros() as i32;
                        let kb_l = b.let_(Op::LshrI32(Opnd::Val(lane), Opnd::I32(q_sh)));
                        let q_l = b.let_(Op::AndI32(Opnd::Val(lane), Opnd::I32((q_cnt - 1) as i32)));
                        let sk_l = b.bind_i32((ev(s_cur) + ev(kb_l)).max(0).min(ev(passes) - 1));
                        let sl_l = b.bind_i32(ev(n_idx) * ev(passes) + ev(sk_l));
                        let hd_l = b.bind_i32((ev(wh_lo) + ev(q_l)).max(0).min(QH - 1));
                        let off_l = b.bind_i32((ev(sl_l) * QH + ev(hd_l)) * 4);
                        let pl_l = b.let_(Op::PtrAdd { base: Opnd::Val(plse), byte_off: Opnd::Val(off_l) });
                        Some(b.load_global_c(pl_l, 0, MemTy::B32, se_pol))
                    } else {
                        None
                    };
                    for kb in 0..k_batch {
                        let sk_raw = b.add_i32(s_cur, Opnd::I32(kb as i32));
                        let sk_in = b.cmp(CmpPred::Lt, CmpTy::I32, sk_raw, Opnd::Val(act_i));
                        let sk = b.bind_i32(ev(sk_raw).max(0).min(ev(passes) - 1));
                        let slot_s = b.bind_i32(ev(n_idx) * ev(passes) + ev(sk));
                        if multi_lse.is_none() {
                            let l_lane = b.bind_i32((ev(wh_lo) + (ev(lane) & 7)).max(0).min(QH - 1));
                            let lse_off_v = b.bind_i32((ev(slot_s) * QH + ev(l_lane)) * 4);
                            let pl_s = b.let_(Op::PtrAdd { base: Opnd::Val(plse), byte_off: Opnd::Val(lse_off_v) });
                            lse_vecs.push(b.load_global_c(pl_s, 0, MemTy::B32, se_pol));
                        }

                        let mut q_vecs = Vec::with_capacity(q_cnt);
                        for &hq in &hds[..q_cnt] {
                            let r_s_off = b.bind_i32((ev(slot_s) * 65 + ev(hq)) * (D * 4) + ev(lane) * 16);
                            let pr_s = b.let_(Op::PtrAdd { base: Opnd::Val(pr), byte_off: Opnd::Val(r_s_off) });
                            let v0 = b.load_global_c(pr_s, 0, MemTy::B128, se_pol);
                            let v1 = b.load_global_c(pr_s, 512, MemTy::B128, se_pol);
                            let v2 = b.load_global_c(pr_s, 1024, MemTy::B128, se_pol);
                            let v3 = b.load_global_c(pr_s, 1536, MemTy::B128, se_pol);
                            q_vecs.push([v0, v1, v2, v3]);
                        }
                        split_ins.push(sk_in);
                        batch_vecs.push(q_vecs);
                    }

                    for q in 0..q_cnt {
                        let mut m_cur = b.add_f32(Opnd::Var(m_accs[q]), Opnd::F32(0.0));
                        let mut l_cur = b.add_f32(Opnd::Var(l_accs[q]), Opnd::F32(0.0));
                        let mut c_cur: [ValueId; 8] = o_accs[q].map(|v| b.frag_slice(Opnd::Var(v), 0, 2));
                        for kb in 0..k_batch {
                            let lse_u = match multi_lse {
                                Some(ml) => b.read_lane(ml, (kb * q_cnt + q) as u8),
                                None => b.read_lane(lse_vecs[kb], q as u8),
                            };
                            let lse_raw = f32_of(b, lse_u);
                            let lse_s = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(split_ins[kb]), a: Opnd::Val(lse_raw), b: Opnd::Val(ninf) });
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
                            let mask_i = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(s_ok), a: Opnd::I32(-1), b: Opnd::I32(0) });

                            let l_scaled = b.mul_f32(l_cur, wa);
                            l_cur = b.add_f32(l_scaled, ws);
                            m_cur = m_next;
                            let wa2 = b.let_(Op::Frag2Dup(Opnd::Val(wa)));
                            let ws2 = b.let_(Op::Frag2Dup(Opnd::Val(ws)));
                            for c in 0..4usize {
                                let d0 = b.frag_slice(Opnd::Val(batch_vecs[kb][q][c]), 0, 1);
                                let d1 = b.frag_slice(Opnd::Val(batch_vecs[kb][q][c]), 1, 1);
                                let d2 = b.frag_slice(Opnd::Val(batch_vecs[kb][q][c]), 2, 1);
                                let d3 = b.frag_slice(Opnd::Val(batch_vecs[kb][q][c]), 3, 1);
                                let m0 = b.let_(Op::AndI32(Opnd::Val(d0), Opnd::Val(mask_i)));
                                let m1 = b.let_(Op::AndI32(Opnd::Val(d1), Opnd::Val(mask_i)));
                                let m2 = b.let_(Op::AndI32(Opnd::Val(d2), Opnd::Val(mask_i)));
                                let m3 = b.let_(Op::AndI32(Opnd::Val(d3), Opnd::Val(mask_i)));
                                let v_lo = b.frag2(m0, m1);
                                let v_hi = b.frag2(m2, m3);
                                let a_lo = b.pk_mul_f32(c_cur[2 * c], wa2);
                                let a_hi = b.pk_mul_f32(c_cur[2 * c + 1], wa2);
                                c_cur[2 * c] = b.pk_fma_f32(v_lo, ws2, a_lo);
                                c_cur[2 * c + 1] = b.pk_fma_f32(v_hi, ws2, a_hi);
                            }
                        }
                        b.set_var(m_accs[q], Opnd::Val(m_cur));
                        b.set_var(l_accs[q], Opnd::Val(l_cur));
                        for c in 0..8usize {
                            b.set_var(o_accs[q][c], Opnd::Val(c_cur[c]));
                        }
                    }

                    let s_next = b.add_i32(s_cur, Opnd::I32(k_batch as i32));
                    b.set_var(s_var, Opnd::Val(s_next));
                    b.end_loop();

                    for q in 0..q_cnt {
                        b.begin_if(hd_valids[q]);
                        let sink_f = sink_fs[q];
                        let sink_b2 = b.mul_f32(sink_f, log2e);
                        let m_tok = b.add_f32(Opnd::Var(m_accs[q]), Opnd::F32(0.0));
                        let l_tok = b.add_f32(Opnd::Var(l_accs[q]), Opnd::F32(0.0));
                        let tok_ok = b.cmp(CmpPred::Gt, CmpTy::F32, m_tok, Opnd::Val(ninf));
                        let sink_ok = b.cmp(CmpPred::Gt, CmpTy::F32, sink_f, Opnd::Val(ninf));
                        let m_comb = b.max_f32(m_tok, sink_b2);
                        let m_t_safe = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(tok_ok), a: Opnd::Val(m_comb), b: Opnd::Val(zero_f) });
                        let m_s_safe = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(sink_ok), a: Opnd::Val(m_comb), b: Opnd::Val(zero_f) });
                        let dt = b.sub_f32(m_tok, m_t_safe);
                        let ds = b.sub_f32(sink_b2, m_s_safe);
                        let et = b.exp2_f32(dt);
                        let es_s = b.exp2_f32(ds);
                        let alpha_tok = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(tok_ok), a: Opnd::Val(et), b: Opnd::Val(zero_f) });
                        let w_sink = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(sink_ok), a: Opnd::Val(es_s), b: Opnd::Val(zero_f) });

                        let l_scaled = b.mul_f32(l_tok, alpha_tok);
                        let l_tot = b.add_f32(l_scaled, w_sink);
                        let pos_tot = b.cmp(CmpPred::Gt, CmpTy::F32, l_tot, Opnd::Val(zero_f));
                        let l_tot_safe = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(pos_tot), a: Opnd::Val(l_tot), b: Opnd::Val(one_f) });
                        let rcp_tot = b.rcp_f32(l_tot_safe);
                        let inv_raw = b.mul_f32(alpha_tok, rcp_tot);
                        let inv_tot = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(pos_tot), a: Opnd::Val(inv_raw), b: Opnd::Val(zero_f) });
                        let inv2 = b.let_(Op::Frag2Dup(Opnd::Val(inv_tot)));

                        let out_base_off = b.bind_i32((ev(n_idx) * QH + ev(hds[q])) * (D * 2) + ev(lane) * 8);
                        let po = b.let_(Op::PtrAdd { base: Opnd::Val(pout), byte_off: Opnd::Val(out_base_off) });
                        for c in 0..4usize {
                            let f_lo = b.pk_mul_f32(Opnd::Var(o_accs[q][2 * c]), inv2);
                            let f_hi = b.pk_mul_f32(Opnd::Var(o_accs[q][2 * c + 1]), inv2);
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
                            let pair = b.frag_cat(&[Opnd::Val(bf_lo), Opnd::Val(bf_hi)]);
                            b.store_global_c(po, (c as u32) * 256, pair, MemTy::B64, false, CachePolicy::NT);
                        }
                        b.end_if();
                    }
                };

                let le2 = b.cmp(CmpPred::Le, CmpTy::I32, h_per_w, Opnd::I32(2));
                b.begin_if(le2);
                emit_spec_reduce(b, 2, 2);
                b.else_();
                emit_spec_reduce(b, 8, 1);
                b.end_if();
            }
            b.end_if();
        });
        StageInst::new("reduce.mla_v41_cluster", Prim::R, "mla.cluster_reduce", contract_in(vec![state_sv, fin_sv]), u)
            .param("max_splits", 16)
            .param("scope", "se")
            .emit(&mut b);
    }

    let rlim = if use_staggered { 960 } else { 512 };
    let rwar = if use_staggered { 96 } else { 32 };
    let rsched = format!("reorder,ldshoist,limit={rlim},wmmawar={rwar},msbtie");
    b.declare_region("v41_vld", true, "");
    b.declare_region("v41_qk", false, &rsched);
    b.declare_region("v41_sm", false, &rsched);
    b.declare_region("v41_vraw", false, &rsched);
    b.declare_region("v41_pv", false, &rsched);
    let mut f = b.finish();
    if cfg.p14 {
        f.kd.push(("text_align".into(), 14));
    }
    f.kd.push(("inst_pref_size".into(), -1));
    if cfg.xb {
        f.kd.push(("sched_xdl_nostall".into(), 1));
    }
    f.kd.push(("wmma_reuse".into(), 2));
    if cfg.cluster {
        f.kd.push(("cluster_dims".into(), 16));
        f.kd.push(("dynamic_cluster".into(), 1));
    }
    f.lower_opts.extend([
        "msblive".into(),
        "unpin_async".into(),
        "mode2".into(),
        "addrhoist".into(),
        "zeroc".into(),
        "ralru".into(),
        "msbgroup".into(),
        "racompact".into(),
        "coldlayout".into(),
        "mulshl".into(),
    ]);
    let flim = if use_staggered { 992 } else { 512 };
    f.sched_opts = Some(format!("reorder,ldshoist,limit={flim},wmmawar={rwar},msbtie"));
    f
}
