//! The gfx1250 MLA "fast" generation (docs/g1250-mla-v4.md section 9): decode with independent head waves, permlane softmax and K = 128 WMMAs, and the wide-tile prefill.
//!
//! **Decode (`mla_decode_g1250_qh<H>_ih[_p2]`, `mla_decode_sparse_g1250_qh<H>_ih`)**: a CTA of `H / 16` waves (qh16: 1 wave ... qh128: 8 waves); wave `w` owns the 16 heads `16 w ..` and runs
//! EVERY token of the KV tile for them, so nothing is split across waves: no cross-wave maximum / P / alpha exchange (the `RED` / `PBUF` / `ABUF` tiles of the shared-token form), no split-K
//! reduction, and the KV page sits in the LDS ring once for all the head waves.
//!
//! * `S^T = K Q^T` per 16-token block: lane `(m, g)` (`m = lane % 16` the head, `g = lane / 16`) holds the logits of tokens `16 j + 8 g + r`, `r = 0 .. 8`, in VGPR `r` of the block's
//!   accumulator (the C layout: column = lane % 16, row = VGPR + 8 g). The nope dims go through `4` x `Fp8_16x16x128` WMMAs (A = K: lane `(token m, g)` reads the 16-byte chunks of dims
//!   `128 f + 32 c + 16 g`, `c = 0 .. 4`; B = Q with the same chunk order), the 64 rope dims through one `Fp8_16x16x64` (dims `512 + 32 c + 16 g`, `c = 0, 1`).
//! * the softmax needs ONE exchange: the head's page maximum is the maximum of the lane's logits and of lane `l ^ 16`'s (`v_permlane_xor_b32 .., 16, 32`); the row sum stays a per-lane PARTIAL
//!   (both halves apply the same alpha) and is combined once, after the loop, by one more `permlane_xor`. No LDS, no `s_wait_dscnt`, no `ds_permute` / `ds_bpermute` in the softmax.
//! * `P` (fp8, 4 values per dword: dword `2 j + e` = tokens `16 j + 8 g + 4 e ..` of block `j`) is the B operand of `O^T += V^T P^T`: A = `V^T` straight from `ds_load_tr8_b64` (the same
//!   fetch mapping as the shared-token form, measured by `probe_g1250_tr8`), so the accumulator C has the head in `lane % 16` and the dims `16 d + 8 g + i` in VGPR `i`: the rescale is a
//!   per-lane scalar (`alpha`) and the final `O / l` needs no cross-lane broadcast either. (`_p2`: two pages per window, P and V^T as 16-dword fragments of one `Fp8_16x16x128`.)
//! * the KV ring (`slots` deep; the freed exchange tiles pay for it) is filled by one TDM tile per wave and page: the wave's `64 / waves` rows of the 512-byte nope plane at the row pitch 528
//!   (the TDM pad of 16 bytes per row), and its rows of the 64-byte rope plane at pitch 64 (a second tile); sparse: `global_load_async_to_lds_b128` token gathers into the same layout.
//!
//! **Prefill (`mla_prefill_g1250_{a8w8,bf16}_{bm128,m32x8}[_causal][_sparse]`)**: 8 waves; `_bm128`: wave `w` owns the 16 queries `16 w ..` of the CTA's 128, `_m32x8`: the 32
//! queries `32 w ..` (two 16-row Q tiles sharing every K / V fragment read) of the CTA's 256. The same softmax and `O^T` form as the decode; the output goes straight to global memory.

use amdgpu_dsl::{ev, CachePolicy, CmpPred, CmpTy, DType, Ext, FnBuilder, Function, MemTy, Op, Opnd, StageVal, TdmCpol, TensorTile, ValueId, VarId, WaitCtr, WmmaKind};
use amdgpu_tile::lane::{Role, TileIt};
use amdgpu_tile::shared::{Layout, LdsPlan, Shared, SlotIdx};

use super::super::mla::{D as DK, DV, PAGE_BYTES, PAGE_TOKENS, ROPE_OFF};
use super::{contract, contract_in, f32_of, kp_topk, ld_v_ptr, sval, DecodeAbi, DecodeCfg, KvSrc, MAX_PAGES, MAX_POS};
use crate::gemm::tdm::tdm_group0;
use crate::stage::{Prim, StageInst};
use crate::weave::Units;
use crate::{Cadence, PipeBody, Pipeline};

/// LDS row pitch of the nope plane (512 bytes + the 16-byte TDM pad) and the bytes of a page slot (64 nope rows, then the 64 rope rows of 64 bytes).
pub const ROW_LDS: i32 = 528;
const NOPE_LDS: i32 = PAGE_TOKENS * ROW_LDS;
const ROPE_LDS: i32 = PAGE_TOKENS * 64;
pub const PAGE_LDS: i32 = NOPE_LDS + ROPE_LDS;
/// loop-state variables: running maximum (base 2), the lane's partial row sum, the 32 O^T tiles of 16 dims
const VARS: usize = 34;
const O_TILES: usize = 32;

/// One fast decode kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FastDecodeCfg {
    /// query heads: dense 16 / 32 / 64 / 128, sparse 32 / 64 / 128 (`H / 16` waves)
    pub qh: u32,
    pub src: KvSrc,
    pub split: bool,
    /// ring depth
    pub slots: u8,
    /// KV pages per window (1, or 2 = `_p2`: the PV product as one `Fp8_16x16x128`; dense, qh <= 64)
    pub pages: u8,
    /// `qh128` as TWO head-group CTAs of 4 waves (64 heads, grid x = 2; `_hg`) instead of one 8-wave CTA: each CTA streams the KV pages for its 64 heads (the vendor's `NUM_HEAD_GROUPS = 2`)
    pub hg: bool,
    /// `kd sched_xdl_nostall = 1` (`_xb`; needs mode 2, dense only)
    pub xb: bool,
    /// `_tdm`: sparse decode staged via 4-group TDM 2D Gather (`[512, 8]` pad `(128, 4)` + `[64, 8]` at `+512`, 3/4-slot ring, unlocks `qh = 16` and `mode2`)
    pub tdm_sparse: bool,
    /// `_c`: single-launch dynamic `cluster = (S, 1, 1)` (`S in 2..=16`) with fused XCD-local `SCOPE_SE` reduction across all `S * nw` waves
    pub cluster: bool,
    /// 16-head query tiles per wave (`1` = `_ih`, `2` = `_m32x4` on `qh128` -> `4` waves = `1` wave/SIMD, `2x` KV LDS reuse, `1,024` VGPRs!)
    pub qtiles: u8,
    /// `_shuf`: `kv_shuffled` `[P, 4_tok16, 32_dim16, 16_tok, 16_dim]` + `[P, 4_tok16, 4_dim16, 16_tok, 16_dim]` page layout (`1` 256B-row TDM op/page, conflict-free `ds_load_tr8_b64`)
    pub shuf: bool,
    /// `_kvsplitf`: single-launch per-wave atomic last-arriver fused split-K combine (`grid = (1, B, S)`, zero second launch, hipGraph-replay self-resetting `[B * nw]` ticket counter)
    pub fused: bool,
}

impl FastDecodeCfg {
    pub fn new(qh: u32, src: KvSrc, split: bool, pages: u8) -> FastDecodeCfg {
        let sparse = matches!(src, KvSrc::Sparse { .. });
        if sparse {
            // (a gather page is 72 / waves async copies per lane: 36 for 2 waves; qh16's single wave would put 72 past the 6-bit ASYNCcnt)
            assert!([32, 64, 128].contains(&qh), "fast sparse MLA decode: qh 32 / 64 / 128");
            assert!(pages == 1, "fast sparse MLA decode: one page per window");
        } else {
            assert!([16, 32, 64, 128].contains(&qh), "fast MLA decode: qh 16 / 32 / 64 / 128");
            assert!(pages == 1 || pages == 2, "fast MLA decode: 1 or 2 pages per window");
        }
        FastDecodeCfg { qh, src, split, slots: if sparse { 2 } else { 4 }, pages, hg: false, xb: false, tdm_sparse: false, cluster: false, qtiles: 1, shuf: false, fused: false }
    }
    /// Sparse decode with 4-group TDM 2D Gather (`qh` in 16 / 32 / 64 / 128, optional dual-source and split-K / cluster reduction).
    /// At `qh == 64`, `slots = 3` keeps LDS at `131,072 B <= 163,840 B` (`320 KiB / 2`), unlocking 2-CTA/WGP co-residency and `<= 512` VGPRs!
    pub fn new_sparse_tdm(qh: u32, two_src: bool, split: bool) -> FastDecodeCfg {
        assert!([16, 32, 64, 128].contains(&qh), "fast TDM sparse MLA decode: qh 16 / 32 / 64 / 128");
        let slots = if qh == 64 { 3 } else { 4 };
        FastDecodeCfg { qh, src: KvSrc::Sparse { two_src }, split, slots, pages: 1, hg: false, xb: false, tdm_sparse: true, cluster: false, qtiles: 1, shuf: false, fused: false }
    }
    /// Single-launch per-wave atomic last-arriver fused split-K (`_kvsplitf`).
    pub fn with_fused(mut self) -> FastDecodeCfg {
        assert!(!self.split && !self.cluster && !self.hg, "fast MLA decode: _kvsplitf replaces _kvsplit on single-head-group CTAs");
        self.fused = true;
        self
    }
    /// Dense `kv_shuffled` page64 layout (`_shuf`).
    pub fn with_shuf(mut self) -> FastDecodeCfg {
        assert!(matches!(self.src, KvSrc::Dense), "fast MLA decode: shuf is the dense page64 layout");
        self.shuf = true;
        self
    }
    /// `qh128` as one 4-wave CTA (`128` threads = `1` wave/SIMD) with `2` 16-head Q tiles per wave (`32` heads/wave = `_m32x4`).
    pub fn with_m32x4(mut self) -> FastDecodeCfg {
        assert!(self.qh == 128 && !self.hg, "fast MLA decode: m32x4 is the 4-wave qh128 form");
        self.qtiles = 2;
        self
    }
    /// Single-launch dynamic `cluster = (S, 1, 1)` fused split-K (`_c`).
    pub fn with_cluster(mut self) -> FastDecodeCfg {
        assert!(!self.split && !self.hg, "fast MLA decode: _c replaces _kvsplit on single-head-group CTAs");
        self.cluster = true;
        self
    }
    /// the two-head-group form of a dense `qh128`
    pub fn with_hg(mut self) -> FastDecodeCfg {
        assert!(self.qh == 128 && matches!(self.src, KvSrc::Dense) && self.pages == 1, "fast MLA decode: head groups are the dense qh128 form");
        self.hg = true;
        self
    }
    /// the dense form with a `slots`-deep KV ring (`_r<N>`; 2 ..= 8 pages of 37.9 KB in the 320 KB LDS)
    pub fn with_slots(mut self, slots: u8) -> FastDecodeCfg {
        assert!(matches!(self.src, KvSrc::Dense) && (2..=8).contains(&slots), "fast MLA decode: a deeper ring is the dense form");
        self.slots = slots;
        self
    }
    /// the dense form with `sched_xdl_nostall` (`_xb`)
    pub fn with_xb(mut self) -> FastDecodeCfg {
        assert!(matches!(self.src, KvSrc::Dense), "fast MLA decode: xb is the dense form");
        self.xb = true;
        self
    }
    pub fn waves(&self) -> u32 {
        if self.hg { 4 } else { self.qh / (16 * self.qtiles as u32) }
    }
    /// the ABI of the shared-token form (the same kernel arguments)
    pub fn abi_cfg(&self) -> DecodeCfg {
        DecodeCfg::new(self.qh, self.src, self.split)
    }
    /// async copies per lane per page (sparse)
    pub fn gathers(&self) -> u32 {
        72 / self.waves()
    }
}

/// The window body of the fast decode.
pub struct FastBody {
    pub src: KvSrc,
    pub pages: i32,
    pub nw: i32,
    pub kv: Shared,
    pub q_nope: Vec<Vec<ValueId>>,
    pub q_rope: Vec<ValueId>,
    pub pkv: ValueId,
    /// dense: the page table; sparse: the token table
    pub tab: Shared,
    pub ctx: ValueId,
    pub g1n: ValueId,
    pub g1r: ValueId,
    pub w: ValueId,
    pub g: ValueId,
    pub lane: ValueId,
    pub tid: ValueId,
    /// lane offsets in a slot: K nope `m 528 + 16 g`, rope `NOPE_LDS + m 64 + 16 g`, V^T `vrow 528 + vcol`
    pub kb: ValueId,
    pub rb: ValueId,
    pub vb: ValueId,
    pub cscale: ValueId,
    pub page_lo: ValueId,
    pub page_last: ValueId,
    pub rows: Option<ValueId>,
    pub swa: Option<(ValueId, ValueId)>,
    pub last_start: Option<ValueId>,
    pub tdm_sparse: bool,
    pub shuf: bool,
    /// `true` when `tab` holds only this split's `[0 .. npl)` pages / `[0 .. npl * 64)` tokens (`S`x smaller prologue!)
    pub tab_rebased: bool,
    pub depth: u8,
    pub vars: Vec<VarId>,
}

impl FastBody {
    fn stage_dense(&mut self, b: &mut FnBuilder, key0: &amdgpu_dsl::I32, slot: &SlotIdx) {
        let t0 = b.bind_i32(key0.clone() >> 6);
        let r = self.kv.at(slot);
        let rows_w = PAGE_TOKENS / self.nw;
        for pg in 0..self.pages {
            let tp = if self.tab_rebased {
                b.bind_i32(ev(t0) + pg)
            } else {
                b.bind_i32(ev(t0) + ev(self.page_lo) + pg)
            };
            let tc0 = b.let_(Op::MinI32(Opnd::Val(tp), Opnd::Val(self.page_last)));
            let tc = b.bind_i32(ev(tc0).max(0).min(MAX_PAGES - 1));
            let ta = b.bind_i32((ev(tc) << 2) + self.tab.base as i32);
            let pidv = self.tab.at(&SlotIdx::new(Opnd::I32(0), Opnd::I32(0))).read(b, |b| b.load_lds(ta, MemTy::B32));
            let pid = b.read_first_lane(pidv);
            b.assume_trusted(pid, Ext::c(0), Ext::sym("P") - Ext::c(1), "host contract: every page-table entry < P, the KV pool's page count (KV holds P x 36864 bytes)");
            if self.shuf {
                // `kv_shuffled` page (`144` contiguous `256`-byte blocks = `36,864` bytes): ONE `256 B`-row `tensor_load_to_lds` per wave!
                let shuf_rows_w = 144 / self.nw;
                let off_s = b.bind_i32(ev(pid) * PAGE_BYTES + ev(self.w) * (shuf_rows_w * 256));
                let lds_s = b.bind_i32(r.base() + pg * PAGE_BYTES + ev(self.w) * (shuf_rows_w * 256));
                let g0s = tdm_group0(b, self.pkv, off_s, Opnd::Val(lds_s));
                let g1n = self.g1n;
                r.write(b, |b| {
                    b.tensor_load_to_lds(Opnd::Val(g0s), Opnd::Val(g1n), None, TdmCpol::default());
                });
            } else {
                // the wave's rows of the nope plane (pitch 512 -> 528 by the TDM pad) and of the rope plane (pitch 64)
                let off_n = b.bind_i32(ev(pid) * PAGE_BYTES + ev(self.w) * (rows_w * 512));
                let lds_n = b.bind_i32(r.base() + pg * PAGE_LDS + ev(self.w) * (rows_w * ROW_LDS));
                let off_r = b.bind_i32(ev(pid) * PAGE_BYTES + ROPE_OFF + ev(self.w) * (rows_w * 64));
                let lds_r = b.bind_i32(r.base() + pg * PAGE_LDS + NOPE_LDS + ev(self.w) * (rows_w * 64));
                let g0n = tdm_group0(b, self.pkv, off_n, Opnd::Val(lds_n));
                let g0r = tdm_group0(b, self.pkv, off_r, Opnd::Val(lds_r));
                let (g1n, g1r) = (self.g1n, self.g1r);
                r.write(b, |b| {
                    b.tensor_load_to_lds(Opnd::Val(g0n), Opnd::Val(g1n), None, TdmCpol::default());
                    b.tensor_load_to_lds(Opnd::Val(g0r), Opnd::Val(g1r), None, TdmCpol::default());
                });
            }
        }
    }

    /// The sparse producer: a page is 64 nope rows (one `global_load_async_to_lds_b128` per lane covers a 512-byte row: wave `w` takes the tokens `w + waves i`, an index that is
    /// wave-uniform) and 8 groups of 8 rope rows (64 bytes each, 4 lanes per row: wave `w` takes the groups `w + waves j`, a per-lane index): `72 / waves` copies per lane.
    fn stage_sparse(&mut self, b: &mut FnBuilder, key0: &amdgpu_dsl::I32, slot: &SlotIdx) {
        let r = self.kv.at(slot);
        let last_start = self.last_start.unwrap();
        let (w, lane) = (self.w, self.lane);
        let nw = self.nw;
        let cap = MAX_POS + 256;
        let tab_in = if self.tab_rebased {
            b.bind_i32(key0.clone())
        } else {
            b.bind_i32(ev(self.page_lo) * 64 + key0.clone())
        };
        let pc = b.let_(Op::MinI32(Opnd::Val(tab_in), Opnd::Val(last_start)));
        let abs_pc = if self.tab_rebased {
            b.bind_i32(ev(self.page_lo) * 64 + ev(pc))
        } else {
            pc
        };
        let tab0 = SlotIdx::new(Opnd::I32(0), Opnd::I32(0));
        let n_nope = PAGE_TOKENS / nw;
        let n_rope = 8 / nw;
        let (ents, rents): (Vec<ValueId>, Vec<ValueId>) = self.tab.at(&tab0).read(b, |b| {
            let e: Vec<ValueId> = (0..n_nope)
                .map(|i| {
                    let a = b.bind_i32(((ev(pc) + ev(w) + nw * i).max(0).min(cap - 64) << 2) + self.tab.base as i32);
                    let v = b.load_lds(a, MemTy::B32);
                    let u = b.read_first_lane(v);
                    b.bitcast_i32(u)
                })
                .collect();
            let rr: Vec<ValueId> = (0..n_rope)
                .map(|j| {
                    let a = b.bind_i32(((ev(pc) + (ev(w) + nw * j) * 8 + (ev(lane) >> 2)).max(0).min(cap - 64) << 2) + self.tab.base as i32);
                    let v = b.load_lds(a, MemTy::B32);
                    b.bitcast_i32(v)
                })
                .collect();
            (e, rr)
        });
        // the page's source pool (2-source: a wave-uniform select of the two kernarg pointers; the accesses are proven against both)
        let rows = self.rows.unwrap();
        let base: Opnd = match self.swa {
            Some((sp, ktop)) => {
                let pcu = b.read_first_lane(abs_pc);
                let in_swa = b.let_(Op::CmpGeI32(Opnd::Val(pcu), Opnd::Val(ktop)));
                Opnd::Val(b.select_uniform_ptr(in_swa, sp, self.pkv))
            }
            None => Opnd::Val(self.pkv),
        };
        let addr = |b: &mut FnBuilder, ent: ValueId, extra: amdgpu_dsl::I32| -> ValueId {
            let row = b.bind_i32(ev(ent).max(0).min(ev(rows) - 1));
            let goff = b.bind_i32(ev(row) * 576 + extra);
            b.let_(Op::PtrAdd { base, byte_off: Opnd::Val(goff) })
        };
        // the destinations are written as `slot + 16 tid + 16 w + c` (nope: row w + waves i at pitch 528 = 16 tid + 16 w + 528 waves i) and `slot + 16 tid + c` (rope: 8 rows of 64 bytes
        // per copy = 16 tid + 512 waves j): linear in the work-item id, so the async-overlap proof (`GV-LDS-ASYNC-OVERLAP`) sees constants no two work-items can bridge
        let lbase = r.base();
        let tid = self.tid;
        r.write(b, |b| {
            for i in 0..n_nope {
                let ga = addr(b, ents[i as usize], ev(lane) * 16);
                let la = b.bind_i32(lbase.clone() + ev(tid) * 16 + ev(w) * 16 + nw * i * ROW_LDS);
                b.load_async_lds_b128(la, ga, 0);
            }
        });
        r.write(b, |b| {
            for j in 0..n_rope {
                let ga = addr(b, rents[j as usize], (ev(lane) & 3) * 16 + 512);
                let la = b.bind_i32(lbase.clone() + NOPE_LDS + ev(tid) * 16 + nw * j * 512);
                b.load_async_lds_b128(la, ga, 0);
            }
        });
    }
    fn stage_sparse_tdm(&mut self, b: &mut FnBuilder, key0: &amdgpu_dsl::I32, slot: &SlotIdx) {
        let r = self.kv.at(slot);
        let last_start = self.last_start.unwrap();
        let w = self.w;
        let nw = self.nw;
        let rows_w = PAGE_TOKENS / nw;
        let groups = rows_w / 8;
        let cap = MAX_POS + 256;
        let tab_in = if self.tab_rebased {
            b.bind_i32(key0.clone())
        } else {
            b.bind_i32(ev(self.page_lo) * 64 + key0.clone())
        };
        let pc = b.let_(Op::MinI32(Opnd::Val(tab_in), Opnd::Val(last_start)));
        let abs_pc = if self.tab_rebased {
            b.bind_i32(ev(self.page_lo) * 64 + ev(pc))
        } else {
            pc
        };
        let tab0 = SlotIdx::new(Opnd::I32(0), Opnd::I32(0));
        let rows = self.rows.unwrap();
        let pkv_n = b.let_(Op::PtrAdd { base: Opnd::Val(self.pkv), byte_off: Opnd::I32(0) });
        let pkv_r = b.let_(Op::PtrAdd { base: Opnd::Val(self.pkv), byte_off: Opnd::I32(512) });
        let (p_nope, p_rope) = match self.swa {
            Some((sp, ktop)) => {
                let pcu = b.read_first_lane(abs_pc);
                let in_swa = b.let_(Op::CmpGeI32(Opnd::Val(pcu), Opnd::Val(ktop)));
                let sp_n = b.let_(Op::PtrAdd { base: Opnd::Val(sp), byte_off: Opnd::I32(0) });
                let sp_r = b.let_(Op::PtrAdd { base: Opnd::Val(sp), byte_off: Opnd::I32(512) });
                (b.select_uniform_ptr(in_swa, sp_n, pkv_n), b.select_uniform_ptr(in_swa, sp_r, pkv_r))
            }
            None => (pkv_n, pkv_r),
        };
        let (g1n, g1r) = (self.g1n, self.g1r);
        let lbase = r.base();
        for grp in 0..groups {
            let ents: Vec<ValueId> = self.tab.at(&tab0).read(b, |b| {
                (0..8i32)
                    .map(|i| {
                        let a = b.bind_i32(((ev(pc) + ev(w) * rows_w + grp * 8 + i).max(0).min(cap - 64) << 2) + self.tab.base as i32);
                        let v = b.load_lds(a, MemTy::B32);
                        let ec = b.bind_i32(ev(v).max(0).min(ev(rows) - 1));
                        b.read_first_lane(ec)
                    })
                    .collect()
            });
            r.write(b, |b| {
                let mk_w23 = |b: &mut FnBuilder, p: ValueId| -> (ValueId, ValueId) {
                    let lo = b.let_(Op::PtrLo(Opnd::Val(p)));
                    let hi = b.let_(Op::PtrHi(Opnd::Val(p)));
                    let hm = b.let_(Op::AndI32(Opnd::Val(hi), Opnd::I32(0x01ff_ffff)));
                    let w3 = b.let_(Op::AddI32(Opnd::Val(hm), Opnd::I32(0x8000_0000u32 as i32)));
                    (lo, w3)
                };
                let (lon, w3n) = mk_w23(b, p_nope);
                let (lor, w3r) = mk_w23(b, p_rope);
                let g2 = b.let_(Op::RsrcCat { words: [Opnd::Val(ents[0]), Opnd::Val(ents[1]), Opnd::Val(ents[2]), Opnd::Val(ents[3])] });
                let g3 = b.let_(Op::RsrcCat { words: [Opnd::Val(ents[4]), Opnd::Val(ents[5]), Opnd::Val(ents[6]), Opnd::Val(ents[7])] });
                let lds_n = b.bind_i32(lbase.clone() + (ev(w) * rows_w + grp * 8) * ROW_LDS);
                let lds_r = b.bind_i32(lbase.clone() + NOPE_LDS + (ev(w) * rows_w + grp * 8) * 64);
                let g0n = b.let_(Op::RsrcCat { words: [Opnd::I32(0xc000_0001u32 as i32), Opnd::Val(lds_n), Opnd::Val(lon), Opnd::Val(w3n)] });
                let g0r = b.let_(Op::RsrcCat { words: [Opnd::I32(0xc000_0001u32 as i32), Opnd::Val(lds_r), Opnd::Val(lor), Opnd::Val(w3r)] });
                b.tensor_load_to_lds(Opnd::Val(g0n), Opnd::Val(g1n), Some((Opnd::Val(g2), Opnd::Val(g3))), TdmCpol::default());
                b.tensor_load_to_lds(Opnd::Val(g0r), Opnd::Val(g1r), Some((Opnd::Val(g2), Opnd::Val(g3))), TdmCpol::default());
            });
        }
    }
}

impl PipeBody for FastBody {
    fn stage(&mut self, b: &mut FnBuilder, _role: Role, key0: &amdgpu_dsl::I32, slot: &SlotIdx) {
        match self.src {
            KvSrc::Dense => self.stage_dense(b, key0, slot),
            KvSrc::Sparse { .. } if self.tdm_sparse => self.stage_sparse_tdm(b, key0, slot),
            KvSrc::Sparse { .. } => self.stage_sparse(b, key0, slot),
        }
    }

    fn stage_complete(&mut self, b: &mut FnBuilder, _role: Role, _slot: &SlotIdx) {
        // the counters are in order: the tiles staged after the next one (depth - 2 of them) stay in flight
        let ahead = self.depth as i32 - 2;
        match self.src {
            KvSrc::Dense => {
                let ops_pg = if self.shuf { 1 } else { 2 };
                b.wait_tensor((ahead * ops_pg * self.pages) as u8);
            }
            KvSrc::Sparse { .. } if self.tdm_sparse => {
                let groups = (PAGE_TOKENS / self.nw) / 8;
                b.wait_tensor((ahead * 2 * groups) as u8);
            }
            KvSrc::Sparse { .. } => {
                let n = ahead * (72 / self.nw);
                assert!(n <= 63, "fast MLA sparse: {n} gathers in flight exceed ASYNCcnt (6 bits): use a shallower ring");
                b.wait_counter(WaitCtr::Async, n as u8);
            }
        }
    }

    fn stage_complete_keep(&mut self, b: &mut FnBuilder, _role: Role, _slot: &SlotIdx, keep: u8) {
        match self.src {
            KvSrc::Dense => {
                let ops_pg = if self.shuf { 1 } else { 2 };
                b.wait_tensor((keep as i32 * ops_pg * self.pages) as u8);
            }
            KvSrc::Sparse { .. } if self.tdm_sparse => {
                let groups = (PAGE_TOKENS / self.nw) / 8;
                b.wait_tensor((keep as i32 * 2 * groups) as u8);
            }
            KvSrc::Sparse { .. } => {
                let n = keep as i32 * (72 / self.nw);
                assert!(n <= 63, "fast MLA sparse: {n} gathers in flight exceed ASYNCcnt (6 bits)");
                b.wait_counter(WaitCtr::Async, n as u8);
            }
        }
    }

    fn set_ring_depth(&mut self, slots: u8) {
        self.depth = slots;
    }

    fn prologue_compute(&mut self, _b: &mut FnBuilder, _role: Role, _t0: &TileIt) {}

    fn loop_state(&mut self, b: &mut FnBuilder) -> Vec<(DType, Opnd)> {
        let neg = b.c_f32(-1.0e29);
        let zf = b.c_f32(0.0);
        let qt = self.q_nope.len();
        let mut v = Vec::with_capacity(qt * VARS);
        for _ in 0..qt {
            v.push((DType::F32, Opnd::Val(neg)));
            v.push((DType::F32, Opnd::Val(zf)));
            for _ in 0..O_TILES {
                let z = b.frag_cat(&[Opnd::I32(0); 8]);
                v.push((WmmaKind::Fp8_16x16x64.acc_ty(), Opnd::Val(z)));
            }
        }
        v
    }

    fn bind_state(&mut self, vars: &[VarId]) {
        self.vars = vars.to_vec();
    }

    fn window(&mut self, b: &mut FnBuilder, _role: Role, t: &TileIt) {
        let (g, pages) = (self.g, self.pages);
        let qt = self.q_nope.len();
        let nb = 4 * pages; // 16-token blocks of the window
        let kv = self.kv.at(&t.cur);
        let sb = b.bind_i32(kv.base());
        let neg = b.c_f32(-1.0e30);
        let sparse = matches!(self.src, KvSrc::Sparse { .. });
        // ---- S^T = K Q^T per 16-token block:
        // - `nw >= 8` (`qh128` 8-wave): chunk-2-ahead (`<= 32` VGPRs live -> `< 512` VGPRs!)
        // - `nw == 4 && qt == 1` (`qh64` 4-wave): `kf`-1-block-ahead (`<= 72` VGPRs live -> `<= 512` VGPRs = 2-CTA/WGP co-residency WITH full 16-load block overlap!)
        // - `nw < 4 || qt > 1` (`qh16`/`qh32` or `qh128_m32x4` with `1,024` VGPRs!): 2-block prefetch! ----
        let kbase = b.bind_i32(ev(sb) + ev(self.kb));
        let rbase = b.bind_i32(ev(sb) + ev(self.rb));
        let shuf = self.shuf;
        let qk_nope_off = |pg: i32, nt: i32, f: i32, c: i32| -> i32 {
            if shuf {
                pg * PAGE_BYTES + nt * 8192 + f * 2048 + c * 512
            } else {
                pg * PAGE_LDS + nt * 16 * ROW_LDS + f * 128 + c * 32
            }
        };
        let qk_rope_off = |pg: i32, nt: i32, c: i32| -> i32 {
            if shuf {
                pg * PAGE_BYTES + nt * 1024 + c * 512
            } else {
                pg * PAGE_LDS + nt * 16 * 64 + c * 32
            }
        };
        let s_all: Vec<Vec<ValueId>> = if self.nw >= 8 {
            let total_qk_steps = (5 * nb) as usize;
            let load_qk_step = |b: &mut FnBuilder, step: usize| -> ValueId {
                let jb = (step / 5) as i32;
                let f = step % 5;
                let (pg, nt) = (jb / 4, jb % 4);
                kv.read(b, |b| {
                    if f < 4 {
                        let parts: Vec<Opnd> = (0..4)
                            .map(|c| {
                                let a = b.add_i32(kbase, Opnd::I32(qk_nope_off(pg, nt, f as i32, c)));
                                Opnd::Val(b.load_lds_b128(a))
                            })
                            .collect();
                        b.frag_cat(&parts)
                    } else {
                        let rparts: Vec<Opnd> = (0..2)
                            .map(|c| {
                                let a = b.add_i32(rbase, Opnd::I32(qk_rope_off(pg, nt, c)));
                                Opnd::Val(b.load_lds_b128(a))
                            })
                            .collect();
                        b.frag_cat(&rparts)
                    }
                })
            };
            let mut qk_ring: Vec<Option<ValueId>> = vec![None; total_qk_steps];
            qk_ring[0] = Some(load_qk_step(b, 0));
            qk_ring[1] = Some(load_qk_step(b, 1));
            let mut out_s: Vec<Vec<ValueId>> = vec![Vec::with_capacity(nb as usize); qt];
            for jb in 0..nb as usize {
                let mut accs: Vec<Option<Opnd>> = vec![None; qt];
                for f in 0..5usize {
                    let step = jb * 5 + f;
                    let kf = qk_ring[step].take().unwrap();
                    for qi in 0..qt {
                        let d = if f < 4 {
                            b.wmma(WmmaKind::Fp8_16x16x128, kf, self.q_nope[qi][f], accs[qi])
                        } else {
                            b.wmma(WmmaKind::Fp8_16x16x64, kf, self.q_rope[qi], accs[qi])
                        };
                        accs[qi] = Some(Opnd::Val(d));
                    }
                    if step + 2 < total_qk_steps {
                        qk_ring[step + 2] = Some(load_qk_step(b, step + 2));
                    }
                }
                for qi in 0..qt {
                    out_s[qi].push(match accs[qi] {
                        Some(Opnd::Val(v)) => v,
                        _ => unreachable!(),
                    });
                }
            }
            out_s
        } else if self.nw == 4 && qt == 1 {
            let load_kf = |b: &mut FnBuilder, jb: i32| -> Vec<ValueId> {
                let (pg, nt) = (jb / 4, jb % 4);
                kv.read(b, |b| {
                    (0..4)
                        .map(|f| {
                            let parts: Vec<Opnd> = (0..4)
                                .map(|c| {
                                    let a = b.add_i32(kbase, Opnd::I32(qk_nope_off(pg, nt, f, c)));
                                    Opnd::Val(b.load_lds_b128(a))
                                })
                                .collect();
                            b.frag_cat(&parts)
                        })
                        .collect()
                })
            };
            let load_kr = |b: &mut FnBuilder, jb: i32| -> ValueId {
                let (pg, nt) = (jb / 4, jb % 4);
                kv.read(b, |b| {
                    let rparts: Vec<Opnd> = (0..2)
                        .map(|c| {
                            let a = b.add_i32(rbase, Opnd::I32(qk_rope_off(pg, nt, c)));
                            Opnd::Val(b.load_lds_b128(a))
                        })
                        .collect();
                    b.frag_cat(&rparts)
                })
            };
            let mut next_kf = Some(load_kf(b, 0));
            let mut out_s: Vec<ValueId> = Vec::with_capacity(nb as usize);
            for jb in 0..nb {
                let kf = next_kf.take().unwrap();
                let krope = load_kr(b, jb);
                let mut acc: Option<Opnd> = None;
                for f in 0..4usize {
                    let d = b.wmma(WmmaKind::Fp8_16x16x128, kf[f], self.q_nope[0][f], acc);
                    acc = Some(Opnd::Val(d));
                }
                if jb + 1 < nb {
                    next_kf = Some(load_kf(b, jb + 1));
                }
                let d = b.wmma(WmmaKind::Fp8_16x16x64, krope, self.q_rope[0], acc);
                out_s.push(d);
            }
            vec![out_s]
        } else {
            let load_qk_jb = |b: &mut FnBuilder, jb: i32| -> (Vec<ValueId>, ValueId) {
                kv.read(b, |b| {
                    let (pg, nt) = (jb / 4, jb % 4);
                    let kf: Vec<ValueId> = (0..4)
                        .map(|f| {
                            let parts: Vec<Opnd> = (0..4)
                                .map(|c| {
                                    let a = b.add_i32(kbase, Opnd::I32(qk_nope_off(pg, nt, f, c)));
                                    Opnd::Val(b.load_lds_b128(a))
                                })
                                .collect();
                            b.frag_cat(&parts)
                        })
                        .collect();
                    let rparts: Vec<Opnd> = (0..2)
                        .map(|c| {
                            let a = b.add_i32(rbase, Opnd::I32(qk_rope_off(pg, nt, c)));
                            Opnd::Val(b.load_lds_b128(a))
                        })
                        .collect();
                    (kf, b.frag_cat(&rparts))
                })
            };
            let qk_ahead = 2i32;
            let mut qk_q: Vec<Option<(Vec<ValueId>, ValueId)>> = (0..nb).map(|_| None).collect();
            for jb in 0..qk_ahead.min(nb) {
                qk_q[jb as usize] = Some(load_qk_jb(b, jb));
            }
            let mut out_s: Vec<Vec<ValueId>> = vec![Vec::with_capacity(nb as usize); qt];
            for jb in 0..nb {
                let (kf, krope) = qk_q[jb as usize].take().unwrap();
                for qi in 0..qt {
                    let mut acc: Option<Opnd> = None;
                    for f in 0..4usize {
                        let d = b.wmma(WmmaKind::Fp8_16x16x128, kf[f], self.q_nope[qi][f], acc);
                        acc = Some(Opnd::Val(d));
                    }
                    let d = b.wmma(WmmaKind::Fp8_16x16x64, krope, self.q_rope[qi], acc);
                    out_s[qi].push(d);
                }
                if jb + qk_ahead < nb {
                    qk_q[(jb + qk_ahead) as usize] = Some(load_qk_jb(b, jb + qk_ahead));
                }
            }
            out_s
        };
        // ---- sparse: the table entries of the lane's tokens 16 j + 8 g + r (each page clamped to `last_start`) ----
        let mut valid: Vec<Vec<ValueId>> = Vec::new();
        if sparse {
            let tab0 = SlotIdx::new(Opnd::I32(0), Opnd::I32(0));
            let last_start = self.last_start.unwrap();
            for jb in 0..nb {
                let pg = jb / 4;
                let jb_in_pg = jb % 4;
                let tab_pg = if self.tab_rebased {
                    b.bind_i32(t.key0() + (64 * pg))
                } else {
                    b.bind_i32(ev(self.page_lo) * 64 + t.key0() + (64 * pg))
                };
                let page_start = b.let_(Op::MinI32(Opnd::Val(tab_pg), Opnd::Val(last_start)));
                let a0 = b.bind_i32(((ev(page_start) + 16 * jb_in_pg + ev(g) * 8).max(0).min(MAX_POS + 256 - 8) << 2) + self.tab.base as i32);
                let ents: Vec<ValueId> = self.tab.at(&tab0).read(b, |b| {
                    let mut v = Vec::new();
                    for q in 0..2 {
                        let a = b.bind_i32(ev(a0) + 16 * q);
                        let f = b.load_lds_b128(a);
                        for d in 0..4u8 {
                            let x = b.frag_slice(Opnd::Val(f), d, 1);
                            v.push(b.bitcast_i32(x));
                        }
                    }
                    v
                });
                valid.push(ents);
            }
        }
        // ---- Pre-Softmax `V^T` prefetch (`v_ahead = 2` keeps `qh64` `<= 512` VGPRs = 2 CTAs/WGP; `v_ahead = 3` on `qt >= 2` / `shuf`) ----
        let vbase = b.bind_i32(ev(sb) + ev(self.vb));
        let load_v_sg = |b: &mut FnBuilder, sg: i32| -> Vec<ValueId> {
            kv.read(b, |b| {
                (0..4)
                    .map(|k| {
                        let dt = sg * 4 + k;
                        let halves: Vec<ValueId> = (0..pages)
                            .map(|pg| {
                                let a: Vec<ValueId> = (0..4)
                                    .map(|nt| {
                                        let off = if shuf {
                                            pg * PAGE_BYTES + nt * 8192 + dt * 256
                                        } else {
                                            pg * PAGE_LDS + nt * 16 * ROW_LDS + dt * 16
                                        };
                                        b.add_i32(vbase, Opnd::I32(off))
                                    })
                                    .collect();
                                b.load_lds_tr_b8x4(a[0], a[1], a[2], a[3])
                            })
                            .collect();
                        if pages == 1 {
                            halves[0]
                        } else {
                            let parts: Vec<Opnd> = halves.iter().map(|h| Opnd::Val(*h)).collect();
                            b.frag_cat(&parts)
                        }
                    })
                    .collect()
            })
        };
        let v_ahead = if (qt >= 2 || shuf) && self.nw <= 4 && pages == 1 {
            3i32
        } else if self.nw <= 4 && pages == 1 {
            2i32
        } else {
            1i32
        };
        let mut v_q: Vec<Option<Vec<ValueId>>> = (0..8).map(|_| None).collect();
        for sg in 0..v_ahead {
            v_q[sg as usize] = Some(load_v_sg(b, sg));
        }
        // ---- the base-2 logits & online softmax per Q-tile: packed `v_pk_mul_f32` + `v_pk_add_f32` + ternary `v_max3_num_f32` tree ----
        let pk_sc = b.let_(Op::Frag2Dup(Opnd::Val(self.cscale)));
        let vars = self.vars.clone();
        let kind_pv = if pages == 1 { WmmaKind::Fp8_16x16x64 } else { WmmaKind::Fp8_16x16x128 };
        if !sparse && !t.masked && qt >= 2 && pages == 1 {
            // Decouple `alpha = exp2(m_old - m_new)` from `exp2(x - m_new)` + `tree_sum` + `cvt_pk_fp8` on `qt >= 2 && pages == 1` (`992 <= 1,024` VGPRs):
            // 1) Block A (`same basic block as QK`): `pk_mul` + `tree_max` + `alpha` co-executes inside `QK`'s WMMAs!
            // 2) Cold rescale (`begin_if_unlikely`): skipped on ~99% of steady-state pages (`LAZY_DEC_B2 = 4.0`).
            // 3) Block B (`same basic block as PV`): on `qt == 2`, `Exp + PostExp(qi = 1)` co-executes directly inside `PV(qi = 0)`!
            let mut pre_q: Vec<(ValueId, ValueId, Vec<ValueId>)> = Vec::with_capacity(qt);
            for qi in 0..qt {
                let s = &s_all[qi];
                let voff_q = qi * VARS;
                let mut scaled: Vec<ValueId> = Vec::with_capacity(8 * nb as usize);
                let mut vps: Vec<ValueId> = Vec::with_capacity(4 * nb as usize);
                for jb in 0..nb {
                    for k in 0..4u8 {
                        let sp = b.frag_slice(Opnd::Val(s[jb as usize]), 2 * k, 2);
                        let vp = b.pk_mul_f32(sp, pk_sc);
                        let v0 = b.frag_slice(Opnd::Val(vp), 0, 1);
                        let v1 = b.frag_slice(Opnd::Val(vp), 1, 1);
                        scaled.push(f32_of(b, v0));
                        scaled.push(f32_of(b, v1));
                        vps.push(vp);
                    }
                }
                let mx = tree_max_f32(b, &scaled);
                let mo = b.permlane_xor(mx, 16, 32);
                let mof = b.let_(Op::BitcastF32(Opnd::Val(mo)));
                let mt = b.max_f32(mx, mof);
                let m_old = Opnd::Var(vars[voff_q]);
                let thr = b.add_f32(m_old, Opnd::F32(4.0));
                let jump = b.cmp(CmpPred::Gt, CmpTy::F32, mt, Opnd::Val(thr));
                let m_cand = b.max_f32(m_old, mt);
                let m_new = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(jump), a: Opnd::Val(m_cand), b: m_old });
                let dm = b.sub_f32(m_old, m_new);
                let alpha = b.exp2_f32(dm);
                pre_q.push((m_new, alpha, vps));
            }
            {
                let mut min_u = b.bitcast_i32(Opnd::Val(pre_q[0].1));
                for &(_, al, _) in &pre_q[1..] {
                    let u = b.bitcast_i32(Opnd::Val(al));
                    min_u = b.min_i32(Opnd::Val(min_u), Opnd::Val(u));
                }
                let grew = b.cmp(CmpPred::Lt, CmpTy::I32, min_u, Opnd::I32(0x3f80_0000));
                let any = b.let_(Op::AnyLane(Opnd::Val(grew)));
                b.begin_if_unlikely(any);
                for (qi, &(_, al, _)) in pre_q.iter().enumerate() {
                    let voff_q = qi * VARS;
                    let ap = b.let_(Op::Frag2Dup(Opnd::Val(al)));
                    for dt in 0..O_TILES {
                        for r in 0..4u8 {
                            b.var_pk_mul(vars[voff_q + 2 + dt], 2 * r, ap);
                        }
                    }
                }
                b.end_if();
            }
            let emit_exp_post = |b: &mut FnBuilder, qi: usize, m_new: ValueId, alpha: ValueId, vps: &[ValueId]| -> ValueId {
                let voff_q = qi * VARS;
                let zf = b.c_f32(0.0);
                let neg_m = b.sub_f32(zf, m_new);
                let pk_nm = b.let_(Op::Frag2Dup(Opnd::Val(neg_m)));
                let mut p: Vec<ValueId> = Vec::with_capacity(8 * nb as usize);
                for &vp in vps {
                    let dp = b.pk_add_f32(vp, pk_nm);
                    let dp0 = b.frag_slice(Opnd::Val(dp), 0, 1);
                    let dp1 = b.frag_slice(Opnd::Val(dp), 1, 1);
                    let d0 = f32_of(b, dp0);
                    let d1 = f32_of(b, dp1);
                    p.push(b.exp2_f32(d0));
                    p.push(b.exp2_f32(d1));
                }
                let p_sum = tree_sum_f32(b, &p);
                let ls_scaled = b.mul_f32(Opnd::Var(vars[voff_q + 1]), alpha);
                let ls = b.add_f32(ls_scaled, p_sum);
                let words: Vec<Opnd> = (0..2 * nb as usize).map(|k| Opnd::Val(b.cvt_pk_fp8x4_f32(p[4 * k], p[4 * k + 1], p[4 * k + 2], p[4 * k + 3]))).collect();
                let pf = b.frag_cat(&words);
                b.set_var(vars[voff_q], Opnd::Val(m_new));
                b.set_var(vars[voff_q + 1], Opnd::Val(ls));
                pf
            };
            if qt == 2 && self.nw <= 4 {
                let pf0 = emit_exp_post(b, 0, pre_q[0].0, pre_q[0].1, &pre_q[0].2);
                let mut fvs_all: Vec<Vec<ValueId>> = Vec::with_capacity(8);
                for sg in 0..8i32 {
                    let fvs = v_q[sg as usize].take().unwrap();
                    for k in 0..4usize {
                        let o = vars[2 + sg as usize * 4 + k];
                        let dv = b.wmma(kind_pv, fvs[k], pf0, Some(Opnd::Var(o)));
                        b.set_var(o, Opnd::Val(dv));
                    }
                    if sg + v_ahead < 8 {
                        v_q[(sg + v_ahead) as usize] = Some(load_v_sg(b, sg + v_ahead));
                    }
                    fvs_all.push(fvs);
                }
                let pf1 = emit_exp_post(b, 1, pre_q[1].0, pre_q[1].1, &pre_q[1].2);
                for sg in 0..8usize {
                    let fvs = &fvs_all[sg];
                    for k in 0..4usize {
                        let o = vars[VARS + 2 + sg * 4 + k];
                        let dv = b.wmma(kind_pv, fvs[k], pf1, Some(Opnd::Var(o)));
                        b.set_var(o, Opnd::Val(dv));
                    }
                }
            } else {
                let pfrags: Vec<ValueId> = pre_q.iter().enumerate().map(|(qi, (mn, al, vps))| emit_exp_post(b, qi, *mn, *al, vps)).collect();
                for sg in 0..8i32 {
                    let fvs = v_q[sg as usize].take().unwrap();
                    for qi in 0..qt {
                        let voff_q = qi * VARS;
                        for k in 0..4usize {
                            let o = vars[voff_q + 2 + sg as usize * 4 + k];
                            let dv = b.wmma(kind_pv, fvs[k], pfrags[qi], Some(Opnd::Var(o)));
                            b.set_var(o, Opnd::Val(dv));
                        }
                    }
                    if sg + v_ahead < 8 {
                        v_q[(sg + v_ahead) as usize] = Some(load_v_sg(b, sg + v_ahead));
                    }
                }
            }
            return;
        }
        let mut pfrags: Vec<ValueId> = Vec::with_capacity(qt);
        let mut alphas: Vec<ValueId> = Vec::with_capacity(qt);
        for qi in 0..qt {
            let s = &s_all[qi];
            let voff_q = qi * VARS;
            let (m_new, alpha, p) = if !sparse && !t.masked {
                // Multiply by `pk_sc` BEFORE `tree_max_f32` so negative `cscale` (`scale * q_scale * k_scale < 0`) never inverts `max`!
                let mut scaled: Vec<ValueId> = Vec::with_capacity(8 * nb as usize);
                let mut vps: Vec<ValueId> = Vec::with_capacity(4 * nb as usize);
                for jb in 0..nb {
                    for k in 0..4u8 {
                        let sp = b.frag_slice(Opnd::Val(s[jb as usize]), 2 * k, 2);
                        let vp = b.pk_mul_f32(sp, pk_sc);
                        let v0 = b.frag_slice(Opnd::Val(vp), 0, 1);
                        let v1 = b.frag_slice(Opnd::Val(vp), 1, 1);
                        scaled.push(f32_of(b, v0));
                        scaled.push(f32_of(b, v1));
                        vps.push(vp);
                    }
                }
                let mx = tree_max_f32(b, &scaled);
                let mo = b.permlane_xor(mx, 16, 32);
                let mof = b.let_(Op::BitcastF32(Opnd::Val(mo)));
                let mt = b.max_f32(mx, mof);
                let m_old = Opnd::Var(vars[voff_q]);
                let thr = b.add_f32(m_old, Opnd::F32(4.0));
                let jump = b.cmp(CmpPred::Gt, CmpTy::F32, mt, Opnd::Val(thr));
                let m_cand = b.max_f32(m_old, mt);
                let m_new = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(jump), a: Opnd::Val(m_cand), b: m_old });
                let dm = b.sub_f32(m_old, m_new);
                let alpha = b.exp2_f32(dm);
                let zf = b.c_f32(0.0);
                let neg_m = b.sub_f32(zf, m_new);
                let pk_nm = b.let_(Op::Frag2Dup(Opnd::Val(neg_m)));
                let mut p: Vec<ValueId> = Vec::with_capacity(8 * nb as usize);
                for vp in vps {
                    let dp = b.pk_add_f32(vp, pk_nm);
                    let dp0 = b.frag_slice(Opnd::Val(dp), 0, 1);
                    let dp1 = b.frag_slice(Opnd::Val(dp), 1, 1);
                    let d0 = f32_of(b, dp0);
                    let d1 = f32_of(b, dp1);
                    p.push(b.exp2_f32(d0));
                    p.push(b.exp2_f32(d1));
                }
                (m_new, alpha, p)
            } else {
                let mut x: Vec<ValueId> = Vec::with_capacity(8 * nb as usize);
                let mut ok_all: Vec<ValueId> = Vec::new();
                for jb in 0..nb {
                    let tok0 = b.bind_i32(t.key0() + 16 * jb + ev(g) * 8);
                    for k in 0..4u8 {
                        let sp = b.frag_slice(Opnd::Val(s[jb as usize]), 2 * k, 2);
                        let vp = b.pk_mul_f32(sp, pk_sc);
                        for sub in 0..2u8 {
                            let r = 2 * k + sub;
                            let vi = b.frag_slice(Opnd::Val(vp), sub, 1);
                            let v = f32_of(b, vi);
                            let mut ok: Option<ValueId> = None;
                            if sparse {
                                let mut e = valid[jb as usize][r as usize];
                                if t.masked {
                                    let tok = b.add_i32(tok0, Opnd::I32(r as i32));
                                    let inr = b.cmp(CmpPred::Lt, CmpTy::I32, tok, self.ctx);
                                    let m1 = b.c_i32(-1);
                                    e = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(inr), a: Opnd::Val(e), b: Opnd::Val(m1) });
                                }
                                ok = Some(b.cmp(CmpPred::Ge, CmpTy::I32, e, Opnd::I32(0)));
                            } else if t.masked {
                                let tok = b.add_i32(tok0, Opnd::I32(r as i32));
                                ok = Some(b.cmp(CmpPred::Lt, CmpTy::I32, tok, self.ctx));
                            }
                            match ok {
                                Some(o) => {
                                    ok_all.push(o);
                                    x.push(b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(o), a: Opnd::Val(v), b: Opnd::Val(neg) }));
                                }
                                None => x.push(v),
                            }
                        }
                    }
                }
                let mx = tree_max_f32(b, &x);
                let mo = b.permlane_xor(mx, 16, 32);
                let mof = b.let_(Op::BitcastF32(Opnd::Val(mo)));
                let mt = b.max_f32(mx, mof);
                let m_old = Opnd::Var(vars[voff_q]);
                let thr = b.add_f32(m_old, Opnd::F32(4.0));
                let jump = b.cmp(CmpPred::Gt, CmpTy::F32, mt, Opnd::Val(thr));
                let m_cand = b.max_f32(m_old, mt);
                let m_new = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(jump), a: Opnd::Val(m_cand), b: m_old });
                let dm = b.sub_f32(m_old, m_new);
                let alpha = b.exp2_f32(dm);
                let zf = b.c_f32(0.0);
                let neg_m = b.sub_f32(zf, m_new);
                let pk_nm = b.let_(Op::Frag2Dup(Opnd::Val(neg_m)));
                let mut p: Vec<ValueId> = Vec::with_capacity(x.len());
                for k in 0..(x.len() / 2) {
                    let u0 = b.let_(Op::BitcastI32(Opnd::Val(x[2 * k])));
                    let u1 = b.let_(Op::BitcastI32(Opnd::Val(x[2 * k + 1])));
                    let xp = b.frag2(u0, u1);
                    let dp = b.pk_add_f32(xp, pk_nm);
                    let dp0 = b.frag_slice(Opnd::Val(dp), 0, 1);
                    let dp1 = b.frag_slice(Opnd::Val(dp), 1, 1);
                    let d0 = f32_of(b, dp0);
                    let d1 = f32_of(b, dp1);
                    p.push(b.exp2_f32(d0));
                    p.push(b.exp2_f32(d1));
                }
                if !ok_all.is_empty() && sparse {
                    let z = b.c_f32(0.0);
                    for r in 0..p.len() {
                        p[r] = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(ok_all[r]), a: Opnd::Val(p[r]), b: Opnd::Val(z) });
                    }
                }
                (m_new, alpha, p)
            };
            let p_sum = tree_sum_f32(b, &p);
            let ls_scaled = b.mul_f32(Opnd::Var(vars[voff_q + 1]), alpha);
            let ls = b.add_f32(ls_scaled, p_sum);
            let words: Vec<Opnd> = (0..2 * nb as usize).map(|k| Opnd::Val(b.cvt_pk_fp8x4_f32(p[4 * k], p[4 * k + 1], p[4 * k + 2], p[4 * k + 3]))).collect();
            pfrags.push(b.frag_cat(&words));
            b.set_var(vars[voff_q], Opnd::Val(m_new));
            b.set_var(vars[voff_q + 1], Opnd::Val(ls));
            alphas.push(alpha);
        }
        {
            let mut min_u = b.bitcast_i32(Opnd::Val(alphas[0]));
            for &al in &alphas[1..] {
                let u = b.bitcast_i32(Opnd::Val(al));
                min_u = b.min_i32(Opnd::Val(min_u), Opnd::Val(u));
            }
            let grew = b.cmp(CmpPred::Lt, CmpTy::I32, min_u, Opnd::I32(0x3f80_0000));
            let any = b.let_(Op::AnyLane(Opnd::Val(grew)));
            b.begin_if_unlikely(any);
            for (qi, &al) in alphas.iter().enumerate() {
                let voff_q = qi * VARS;
                let ap = b.let_(Op::Frag2Dup(Opnd::Val(al)));
                for dt in 0..O_TILES {
                    for r in 0..4u8 {
                        b.var_pk_mul(vars[voff_q + 2 + dt], 2 * r, ap);
                    }
                }
            }
            b.end_if();
        }
        // ---- O^T += V^T P^T: rolling 8-subgroup `ds_load_tr8_b64` pipeline (`fvs` shared across all `qt` head tiles!) ----
        let kind_pv = if pages == 1 { WmmaKind::Fp8_16x16x64 } else { WmmaKind::Fp8_16x16x128 };
        for sg in 0..8i32 {
            let fvs = v_q[sg as usize].take().unwrap();
            for qi in 0..qt {
                let voff_q = qi * VARS;
                for k in 0..4usize {
                    let o = vars[voff_q + 2 + sg as usize * 4 + k];
                    let dv = b.wmma(kind_pv, fvs[k], pfrags[qi], Some(Opnd::Var(o)));
                    b.set_var(o, Opnd::Val(dv));
                }
            }
            if sg + v_ahead < 8 {
                v_q[(sg + v_ahead) as usize] = Some(load_v_sg(b, sg + v_ahead));
            }
        }
    }
}

/// Balanced ternary `v_max3_num_f32` tree over `x` (depth 4 for 32 elements instead of 31 serial `v_max_f32`s).
pub fn tree_max_f32<T: Into<Opnd> + Clone>(b: &mut FnBuilder, x: &[T]) -> ValueId {
    assert!(!x.is_empty());
    let mut cur: Vec<Opnd> = x.iter().cloned().map(Into::into).collect();
    while cur.len() > 1 {
        let mut nxt = Vec::with_capacity((cur.len() + 2) / 3);
        let mut i = 0;
        while i < cur.len() {
            let rem = cur.len() - i;
            if rem >= 3 {
                nxt.push(Opnd::Val(b.max3_f32(cur[i].clone(), cur[i + 1].clone(), cur[i + 2].clone())));
                i += 3;
            } else if rem == 2 {
                nxt.push(Opnd::Val(b.max_f32(cur[i].clone(), cur[i + 1].clone())));
                i += 2;
            } else {
                nxt.push(cur[i].clone());
                i += 1;
            }
        }
        cur = nxt;
    }
    match cur[0] {
        Opnd::Val(v) => v,
        o => b.add_f32(o, Opnd::F32(0.0)),
    }
}

/// Balanced binary `v_pk_add_f32` tree over an even-length slice `ps` of f32 `ValueId`s (15 `v_pk_add_f32`s + 1 `v_add_f32` of depth 5 for 32 elements).
pub fn tree_sum_f32(b: &mut FnBuilder, ps: &[ValueId]) -> ValueId {
    assert!(!ps.is_empty() && ps.len() % 2 == 0);
    let mut pairs: Vec<ValueId> = (0..ps.len() / 2)
        .map(|k| {
            let u0 = b.let_(Op::BitcastI32(Opnd::Val(ps[2 * k])));
            let u1 = b.let_(Op::BitcastI32(Opnd::Val(ps[2 * k + 1])));
            b.frag2(u0, u1)
        })
        .collect();
    while pairs.len() > 1 {
        let mut nxt = Vec::with_capacity((pairs.len() + 1) / 2);
        let mut i = 0;
        while i < pairs.len() {
            if i + 1 < pairs.len() {
                nxt.push(b.pk_add_f32(pairs[i], pairs[i + 1]));
                i += 2;
            } else {
                nxt.push(pairs[i]);
                i += 1;
            }
        }
        pairs = nxt;
    }
    let p0 = b.frag_slice(Opnd::Val(pairs[0]), 0, 1);
    let p1 = b.frag_slice(Opnd::Val(pairs[0]), 1, 1);
    let lo = f32_of(b, p0);
    let hi = f32_of(b, p1);
    b.add_f32(lo, hi)
}

/// The running maximum after a tile: `m_new = max(m, page maximum)`, the page maximum of the head = max over the lane's `x` and over lane `l ^ 16`'s (one `v_permlane_xor_b32`),
/// and `alpha = exp2(m - m_new)`.
pub fn online_max<T: Into<Opnd> + Clone>(b: &mut FnBuilder, x: &[T], m_old: Opnd) -> (ValueId, ValueId) {
    let mx = tree_max_f32(b, x);
    let mo = b.permlane_xor(mx, 16, 32);
    let mof = b.let_(Op::BitcastF32(Opnd::Val(mo)));
    let mt = b.max_f32(mx, mof);
    let m_new = b.max_f32(m_old, mt);
    let dm = b.sub_f32(m_old, m_new);
    let alpha = b.exp2_f32(dm);
    (m_new, alpha)
}

/// `l + l(lane ^ 16)`: the head's row sum from the two lane halves' partial sums (one `v_permlane_xor_b32`).
pub fn half_sum(b: &mut FnBuilder, l: Opnd) -> ValueId {
    let lo = match l {
        Opnd::Val(v) => v,
        Opnd::Var(v) => b.add_f32(Opnd::Var(v), Opnd::F32(0.0)),
        _ => unreachable!(),
    };
    let o = b.permlane_xor(lo, 16, 32);
    let of = b.let_(Op::BitcastF32(Opnd::Val(o)));
    b.add_f32(lo, of)
}

// ------------------------------------------------------------------------------------------------------------------------------ the decode kernel

fn zero_hb(b: &mut FnBuilder) -> ValueId {
    b.c_i32(0)
}

/// The fast decode kernel of `cfg`: grid `(1, B, splits)` (`_hg`: `(2, B, splits)`), `32 qh / 16` threads. The kernel arguments are those of `build_decode` (docs/g1250-mla-v4.md section 3).
pub fn build_decode_fast(name: &str, cfg: FastDecodeCfg) -> Function {
    let nw = cfg.waves() as i32;
    let th = 32 * nw;
    let qh = cfg.qh as i32;
    let pages = cfg.pages as i32;
    let abi = DecodeAbi::of(&cfg.abi_cfg());
    let sparse = matches!(cfg.src, KvSrc::Sparse { .. });
    let two_src = matches!(cfg.src, KvSrc::Sparse { two_src: true });
    let mut b = FnBuilder::new(name, th as u32);
    b.compile_profile(amdgpu_dsl::CompileProfile::Gemm);
    // ---- kernel arguments ----
    let ptr = |b: &mut FnBuilder, n: &str, off: u32| b.arg(n, DType::Ptr, off, 8);
    ptr(&mut b, "R", abi.out);
    ptr(&mut b, "LSE", abi.lse);
    ptr(&mut b, "Q", abi.q);
    ptr(&mut b, "KV", abi.kv);
    if sparse {
        ptr(&mut b, "TOPK", abi.ltp);
        ptr(&mut b, "KVSWA", abi.ltd);
    } else {
        ptr(&mut b, "LTP", abi.ltp);
        ptr(&mut b, "LTD", abi.ltd);
        ptr(&mut b, "LTL", abi.ltl);
    }
    ptr(&mut b, "QS", abi.qs);
    ptr(&mut b, "KS", abi.ks);
    b.arg("scale", DType::F32, abi.scale, 4);
    b.arg("pps", DType::I32, abi.pps, 4);
    b.arg("splits", DType::I32, abi.splits, 4);
    if sparse {
        b.arg("ktop", DType::I32, abi.ktop, 4);
        b.arg("swa_len", DType::I32, abi.swa_len, 4);
        b.arg("swa_cap", DType::I32, abi.swa_cap, 4);
        b.arg("ntok", DType::I32, abi.ntok, 4);
    }
    let po_off = abi.size;
    let pl_off = abi.size + 8;
    let ctr_off = abi.size + 16;
    let batch_off = abi.size + 24;
    if cfg.cluster {
        ptr(&mut b, "PO", po_off);
        ptr(&mut b, "PL", pl_off);
        b.ka_range(abi.splits, 2, 16);
        b.ka_is(abi.splits, Ext::grid_x());
    } else if cfg.fused {
        ptr(&mut b, "PO", po_off);
        ptr(&mut b, "PL", pl_off);
        ptr(&mut b, "CTR", ctr_off);
        b.arg("batch", DType::I32, batch_off, 4);
        b.ka_range(abi.splits, 2, 32);
        b.ka_is(abi.splits, Ext::grid_z());
        let max_b_fused = (0x7fff_ffff_i64 / (32 * qh as i64 * 512 * 4)).min(65535);
        b.ka_range(batch_off, 1, max_b_fused);
        b.ka_is(batch_off, Ext::grid_y());
    } else {
        b.ka_is(abi.splits, Ext::grid_z());
    }
    // ---- bounds: grid (1, B, splits) or cluster grid (splits, B, 1) ----
    let splits = if cfg.split { Ext::grid_z() } else { Ext::c(1) };
    let (orow, lrow) = if cfg.split { (512 * 4, 4) } else { (512 * 2, 4) };
    b.arg_tensor("R", Ext::grid_y() * splits.clone() * Ext::c(qh as i64 * orow));
    b.arg_tensor("LSE", Ext::grid_y() * splits.clone() * Ext::c(qh as i64 * lrow));
    if cfg.cluster {
        let ws_po = Ext::grid_y() * Ext::grid_x() * Ext::c(qh as i64 * 512 * 4);
        let ws_pl = Ext::grid_y() * Ext::grid_x() * Ext::c(qh as i64 * 4);
        b.arg_tensor("PO", ws_po.clone());
        b.arg_tensor("PL", ws_pl.clone());
        b.buf_region("ws_po", "PO", Ext::c(0), ws_po);
        b.buf_region("ws_pl", "PL", Ext::c(0), ws_pl);
        b.buf_trust("ws_po", "cluster=(S,1,1): all S splits of sequence bidx reside in one SE, publish SCOPE_SE stores, wait Storecnt(0) + WG barrier + cluster_barrier (-3) before cooperative SCOPE_SE loads");
        b.buf_trust("ws_pl", "cluster=(S,1,1): all S splits of sequence bidx reside in one SE, publish SCOPE_SE LSE stores, wait Storecnt(0) + WG barrier + cluster_barrier (-3) before cooperative SCOPE_SE loads");
    } else if cfg.fused {
        let ws_po = Ext::grid_y() * Ext::grid_z() * Ext::c(qh as i64 * 512 * 4);
        let ws_pl = Ext::grid_y() * Ext::grid_z() * Ext::c(qh as i64 * 4);
        b.arg_tensor("PO", ws_po.clone());
        b.arg_tensor("PL", ws_pl.clone());
        b.arg_tensor("CTR", Ext::grid_y() * Ext::c((nw * 4) as i64));
        b.buf_region("ws_po", "PO", Ext::c(0), ws_po);
        b.buf_region("ws_pl", "PL", Ext::c(0), ws_pl);
        b.buf_last_arriver("ws_po", "CTR", Ext::grid_z());
        b.buf_last_arriver("ws_pl", "CTR", Ext::grid_z());
    }
    b.arg_tensor("Q", Ext::grid_y() * Ext::c(qh as i64 * DK as i64));
    b.arg_tensor("QS", Ext::c(4));
    b.arg_tensor("KS", Ext::c(4));
    if sparse {
        let ktop_ext = if two_src {
            // `_2src` fast producer selects the KV pool per 64-token page: `ktop` must be page-aligned (`64 * KTOP64` in `64 ..= 2048`)
            b.sym_range("KTOP64", 1, 32);
            Ext::sym("KTOP64") * Ext::c(64)
        } else {
            b.sym_range("KTOP", 64, 2048);
            Ext::sym("KTOP")
        };
        b.sym_range("NTOK", 1, 1 << 24);
        b.ka_is(abi.ktop, ktop_ext.clone());
        b.ka_is(abi.ntok, Ext::sym("NTOK"));
        b.arg_tensor("KV", Ext::sym("NTOK") * Ext::c(DK as i64));
        b.arg_tensor("TOPK", Ext::grid_y() * ktop_ext * Ext::c(4));
        if two_src {
            b.ka_range(abi.swa_len, 0, (MAX_POS - 2048) as i64);
            b.ka_range(abi.swa_cap, 1, 1 << 24);
            b.arg_tensor("KVSWA", Ext::sym("NTOK") * Ext::c(DK as i64));
        } else {
            b.arg_tensor("KVSWA", Ext::c(4));
        }
    } else {
        b.arg_tensor("LTP", (Ext::grid_y() + Ext::c(1)) * Ext::c(4));
        b.arg_tensor("LTL", Ext::grid_y() * Ext::c(4));
        b.sym_range("P", 1, 1 << 24);
        b.sym_range("NPG", 1, 1 << 26);
        b.arg_tensor("KV", Ext::sym("P") * Ext::c(PAGE_BYTES as i64));
        b.arg_tensor("LTD", Ext::sym("NPG") * Ext::c(4));
    }
    let has_splits = cfg.split || cfg.cluster || cfg.fused;
    let write_f32 = cfg.split || cfg.cluster || cfg.fused;
    let qt = cfg.qtiles as usize;
    // ---- LDS: the KV ring, page / token table, and overlaid per-wave output stage ----
    let page_lds_bytes = if cfg.shuf { PAGE_BYTES } else { PAGE_LDS };
    let mut lds = LdsPlan::new();
    let kv = lds.ring("KV", (pages * page_lds_bytes) as i64, cfg.slots as u32, Layout::Linear);
    let tab = if sparse { lds.tile("ITAB", 4 * (MAX_POS as i64 + 256), Layout::Linear) } else { lds.tile("PTAB", 4 * MAX_PAGES as i64, Layout::Linear) };
    let o_dec_pitch: i32 = if write_f32 { 2064 } else { 1040 };
    let o_dec = lds.private("O_DEC", (qt as i32 * 16 * o_dec_pitch) as i64, nw as u32, &[&kv, &tab]);
    lds.commit(&mut b);
    // ---- lanes ----
    let kp = |b: &mut FnBuilder, off: u32| b.let_(Op::KernargPtr { offset: off });
    let (pr, plse, pq, pkv) = (kp(&mut b, abi.out), kp(&mut b, abi.lse), kp(&mut b, abi.q), kp(&mut b, abi.kv));
    let (pqs, pks) = (kp(&mut b, abi.qs), kp(&mut b, abi.ks));
    let tid = b.let_(Op::WorkitemId);
    let (bidx, zsp) = if cfg.cluster {
        let t6 = b.let_(Op::ReadTtmp { idx: 6 });
        let t7 = b.let_(Op::ReadTtmp { idx: 7 });
        let wx = b.let_(Op::AndI32(Opnd::Val(t6), Opnd::I32(15)));
        let ny = b.let_(Op::AndI32(Opnd::Val(t7), Opnd::I32(0xffff)));
        b.assume_trusted(wx, Ext::c(0), Ext::grid_x() - Ext::c(1), "cluster position x < splits = grid.x (TTMP6[3:0])");
        b.assume_trusted(ny, Ext::c(0), Ext::grid_y() - Ext::c(1), "batch index = TTMP7[15:0] < grid.y (cluster_y == 1)");
        (ny, wx)
    } else {
        (b.let_(Op::WorkgroupIdY), b.let_(Op::WorkgroupIdZ))
    };
    // the first head of the CTA (`_hg`: grid x = the head group of 64)
    let hbase = if cfg.hg {
        let hgx = b.let_(Op::WorkgroupIdX);
        b.assume_trusted(hgx, Ext::c(0), Ext::c(1), "host contract: grid.x = 2 head groups of 64 for the _hg qh128 form");
        b.bind_i32(ev(hgx) << 6)
    } else {
        zero_hb(&mut b)
    };
    let lane = b.let_(Op::AndI32(Opnd::Val(tid), Opnd::I32(31)));
    let wv = b.let_(Op::LshrI32(Opnd::Val(tid), Opnd::I32(5)));
    let w = b.read_first_lane(wv);
    b.assume_trusted(w, Ext::c(0), Ext::c((nw - 1) as i64), "wave index < nw");
    let m = b.let_(Op::AndI32(Opnd::Val(lane), Opnd::I32(15)));
    let g = b.let_(Op::LshrI32(Opnd::Val(lane), Opnd::I32(4)));
    let ld = |b: &mut FnBuilder, p: ValueId, off: ValueId| {
        let q = b.let_(Op::PtrAdd { base: Opnd::Val(p), byte_off: Opnd::Val(off) });
        b.let_(Op::LoadScalar { base: Opnd::Val(q), byte_off: 0 })
    };
    let ld_v = |b: &mut FnBuilder, p: ValueId, off: ValueId| {
        let q = b.let_(Op::PtrAdd { base: Opnd::Val(p), byte_off: Opnd::Val(off) });
        b.load_global(q, 0, MemTy::B32)
    };
    let zero = b.c_i32(0);
    let qs = ld(&mut b, pqs, zero);
    let ks = ld(&mut b, pks, zero);
    let qsf = b.let_(Op::BitcastF32(Opnd::Val(qs)));
    let ksf = b.let_(Op::BitcastF32(Opnd::Val(ks)));
    let sc = b.let_(Op::KernargI32 { offset: abi.scale });
    let scf = b.let_(Op::BitcastF32(Opnd::Val(sc)));
    let c1 = b.mul_f32(qsf, ksf);
    let c2 = b.mul_f32(c1, scf);
    let log2e = b.c_f32(std::f32::consts::LOG2_E);
    let cscale = b.mul_f32(c2, log2e);
    // the sequence's range: dense `npages` / the last page's token count from the tables; sparse `ctx` = ktop (+ swa_len)
    let pps = b.let_(Op::KernargI32 { offset: abi.pps });
    b.assume_trusted(pps, Ext::c(1), Ext::c(MAX_PAGES as i64), "host contract: pages per split in 1 ..= 1024");
    let (npages, ctx_tot, kv0, kv_end, ktop_v, swa_len_v) = if sparse {
        let ktop = b.let_(Op::KernargI32 { offset: abi.ktop });
        let ktop_hi = if two_src { Ext::sym("KTOP64") * Ext::c(64) } else { Ext::sym("KTOP") };
        b.assume_trusted(ktop, Ext::c(64), ktop_hi, "host contract: ktop is the declared KTOP");
        let swl = if two_src {
            let swl_raw = b.let_(Op::KernargI32 { offset: abi.swa_len });
            let cap_raw = b.let_(Op::KernargI32 { offset: abi.swa_cap });
            b.bind_i32(ev(swl_raw).max(0).min(ev(cap_raw)).min(MAX_POS - ev(ktop)))
        } else {
            b.c_i32(0)
        };
        let ctx = b.bind_i32((ev(ktop) + ev(swl)).min(MAX_POS));
        let np = b.bind_i32((ev(ctx) + 63) >> 6);
        (np, ctx, zero, zero, Some(ktop), Some(swl))
    } else {
        let pltp = kp(&mut b, abi.ltp);
        let pltl = kp(&mut b, abi.ltl);
        let bo = b.let_(Op::ShlI32(Opnd::Val(bidx), Opnd::I32(2)));
        let kv0 = ld(&mut b, pltp, bo);
        let bo4 = b.add_i32(bo, Opnd::I32(4));
        let kv1 = ld(&mut b, pltp, bo4);
        let last = ld(&mut b, pltl, bo);
        let npages = b.bind_i32(ev(kv1) - ev(kv0));
        b.assume_trusted(npages, Ext::c(1), Ext::c(MAX_PAGES as i64), "host contract: every sequence has 1 .. 1024 pages (ctx <= 65536)");
        b.assume_trusted(kv0, Ext::c(0), Ext::sym("NPG") - Ext::c(1), "host contract: LTP is monotone and LTP[B] <= NPG, the page table's entry count");
        let kv_end = b.bind_i32(ev(kv0) + ev(npages));
        b.assume_trusted(kv_end, Ext::c(1), Ext::sym("NPG"), "host contract: LTP[b + 1] <= NPG (a sequence's entries lie inside the page table)");
        b.assume_trusted(last, Ext::c(1), Ext::c(PAGE_TOKENS as i64), "host contract: the last page holds 1 .. 64 tokens");
        let full = b.add_i32(npages, Opnd::I32(-1));
        let ctx0 = b.let_(Op::ShlI32(Opnd::Val(full), Opnd::I32(6)));
        let ctx = b.add_i32(ctx0, last);
        (npages, ctx, kv0, kv_end, None, None)
    };
    let pswa = if two_src { kp(&mut b, abi.ltd) } else { pkv };
    let ntok_v = if sparse { Some(b.let_(Op::KernargI32 { offset: abi.ntok })) } else { None };
    // the CTA's pages [lo, hi) of the sequence (a split past the end clamps `page_lo` to `npages - 1` with `ctx_part == 0`, and publishes LSE = -inf)
    let np_m1 = b.bind_i32(ev(npages) - 1);
    let (lo_raw, lo, hi, empty) = if has_splits {
        let lr = b.bind_i32(ev(zsp) * ev(pps));
        let em = b.cmp(CmpPred::Ge, CmpTy::I32, lr, npages);
        let lo_c = b.let_(Op::MinI32(Opnd::Val(lr), Opnd::Val(np_m1)));
        let hi_raw = b.bind_i32(ev(lr) + ev(pps));
        let hi = b.let_(Op::MinI32(Opnd::Val(hi_raw), Opnd::Val(npages)));
        (lr, lo_c, hi, em)
    } else {
        let em = b.cmp(CmpPred::Lt, CmpTy::I32, npages, Opnd::I32(0));
        (zero, zero, npages, em)
    };
    let n_raw = b.bind_i32(ev(hi) - ev(lo_raw));
    let npl = b.bind_i32(ev(n_raw).max(1));
    let pend = b.bind_i32(ev(hi) * 64);
    let te = b.let_(Op::MinI32(Opnd::Val(ctx_tot), Opnd::Val(pend)));
    let ctx_part = b.bind_i32((ev(te) - ev(lo_raw) * 64).max(0));
    let page_last = if has_splits {
        b.bind_i32(ev(npl) - 1)
    } else {
        b.bind_i32(ev(lo) + ev(npl) - 1)
    };
    let last_start = b.bind_i32(ev(page_last) * 64);
    // ---- the Q stage: `qt` 16-head tiles per wave (`(w * qt + qi) * 16 + m`): 4 Frag16 (nope) + 1 Frag8 (rope) per Q tile ----
    let q_sv: StageVal;
    let mut q_nope: Vec<Vec<ValueId>> = Vec::with_capacity(qt);
    let mut q_rope: Vec<ValueId> = Vec::with_capacity(qt);
    {
        let mut u = Units::new();
        let (_, qf) = u.capture(&mut b, "q_load", |b| {
            let mut all = Vec::with_capacity(5 * qt);
            for qi in 0..qt {
                let qrow = b.bind_i32((ev(bidx) * qh + ev(hbase) + (ev(w) * (qt as i32) + qi as i32) * 16 + ev(m)) * DK + ev(g) * 16);
                let pqr = b.let_(Op::PtrAdd { base: Opnd::Val(pq), byte_off: Opnd::Val(qrow) });
                for f in 0..4u32 {
                    let parts: Vec<Opnd> = (0..4u32).map(|c| Opnd::Val(b.load_global(pqr, 128 * f + 32 * c, MemTy::B128))).collect();
                    all.push(b.frag_cat(&parts));
                }
                let rparts: Vec<Opnd> = (0..2u32).map(|c| Opnd::Val(b.load_global(pqr, 512 + 32 * c, MemTy::B128))).collect();
                all.push(b.frag_cat(&rparts));
            }
            all
        });
        for qi in 0..qt {
            q_nope.push(qf[5 * qi..5 * qi + 4].to_vec());
            q_rope.push(qf[5 * qi + 4]);
        }
        q_sv = sval("q", qf, 8);
        StageInst::new("move.mla_q_load", Prim::M, "mla.q_load", contract(), u).param("qtiles", qt).param("rows", 16).param("form", "ih").handover({
            let sv = q_sv.clone();
            move |_b| (vec![sv.clone()], Vec::new())
        }).emit(&mut b);
    }
    // ---- the lane offsets inside a page slot ----
    let rows_w = PAGE_TOKENS / nw;
    let max_d1 = Opnd::I32(0x7fff_ffff);
    let g1n = if sparse && !cfg.tdm_sparse {
        zero
    } else if cfg.tdm_sparse {
        let tile = TensorTile { data_size: 1, tensor_dim: [Opnd::I32(512), max_d1], stride0: Opnd::I32(576), tile: [512, 8], pad: Some((128, 4)), wg_mask: 0 };
        b.tensor_desc_2d(&tile, Opnd::Val(pkv), Opnd::I32(0), Opnd::I32(0)).1
    } else if cfg.shuf {
        let shuf_rows_w = 144 / nw;
        let tile = TensorTile { data_size: 1, tensor_dim: [Opnd::I32(256), Opnd::I32(shuf_rows_w)], stride0: Opnd::I32(256), tile: [256, shuf_rows_w as u16], pad: None, wg_mask: 0 };
        b.tensor_desc_2d(&tile, Opnd::Val(pkv), Opnd::I32(0), Opnd::I32(0)).1
    } else {
        let tile = TensorTile { data_size: 1, tensor_dim: [Opnd::I32(512), Opnd::I32(rows_w)], stride0: Opnd::I32(512), tile: [512, rows_w as u16], pad: Some((128, 4)), wg_mask: 0 };
        b.tensor_desc_2d(&tile, Opnd::Val(pkv), Opnd::I32(0), Opnd::I32(0)).1
    };
    let g1r = if (sparse && !cfg.tdm_sparse) || cfg.shuf {
        zero
    } else if cfg.tdm_sparse {
        let tile = TensorTile { data_size: 1, tensor_dim: [Opnd::I32(64), max_d1], stride0: Opnd::I32(576), tile: [64, 8], pad: None, wg_mask: 0 };
        b.tensor_desc_2d(&tile, Opnd::Val(pkv), Opnd::I32(0), Opnd::I32(0)).1
    } else {
        // Reshape `rows_w` contiguous 64-byte rope rows into `rows_w / 4` contiguous 256-byte rows (`tile_dim0 = 256 B` -> 256-byte aligned TDM tile!).
        let tile = TensorTile { data_size: 1, tensor_dim: [Opnd::I32(256), Opnd::I32(rows_w / 4)], stride0: Opnd::I32(256), tile: [256, (rows_w / 4) as u16], pad: None, wg_mask: 0 };
        b.tensor_desc_2d(&tile, Opnd::Val(pkv), Opnd::I32(0), Opnd::I32(0)).1
    };
    let (kb, rb, vb) = if cfg.shuf {
        let kb = b.bind_i32(ev(m) * 16 + ev(g) * 256);
        let rb = b.bind_i32(ROPE_OFF + ev(m) * 16 + ev(g) * 256);
        let vb = b.bind_i32(((ev(lane) >> 3) * 4 + (ev(lane) & 3)) * 16 + ((ev(lane) >> 2) & 1) * 8);
        (kb, rb, vb)
    } else {
        let kb = b.bind_i32(ev(m) * ROW_LDS + ev(g) * 16);
        let rb = b.bind_i32(ev(m) * 64 + ev(g) * 16 + NOPE_LDS);
        // V^T fetch lane: token 4 (lane >> 3) + (lane & 3) of the 16-token block, dims 8 ((lane >> 2) & 1) (+ 16 tile)
        let vb = b.bind_i32(((ev(lane) >> 3) * 4 + (ev(lane) & 3)) * ROW_LDS + ((ev(lane) >> 2) & 1) * 8);
        (kb, rb, vb)
    };
    // ---- the index stage: when `has_splits`, load ONLY this split's `[lo .. lo + npl)` window into `tab[0 ..]` (`S`x faster prologue!) ----
    {
        let mut u = Units::new();
        u.capture(&mut b, "index_stage", |b| {
            let tab0 = SlotIdx::new(Opnd::I32(0), Opnd::I32(0));
            if sparse {
                let ktop = ktop_v.unwrap();
                let swl = swa_len_v.unwrap();
                let win_pages = if has_splits { npl } else { npages };
                let base_tok = if has_splits { b.bind_i32(ev(lo) * 64) } else { zero };
                let nch = b.bind_i32(((ev(win_pages) * 64) + (th - 1)) >> th.trailing_zeros() as i32);
                let k0 = b.c_i32(0);
                let lv = b.begin_loop(&[(DType::I32, Opnd::Val(k0))]);
                let kk = lv[0];
                b.assume_trusted(kk, Ext::c(0), Ext::c((MAX_POS / th - 1) as i64), "table pass counter: the loop exits at k >= ceil(win_ctx / threads) <= MAX_POS / threads");
                let rel_pos = b.bind_i32(amdgpu_dsl::varx(kk) * th + ev(tid));
                let pos = if has_splits { b.bind_i32(ev(base_tok) + ev(rel_pos)) } else { rel_pos };
                let ptop = b.bind_i32(ev(pos).min(ev(ktop) - 1));
                let toff = b.bind_i32((ev(bidx) * ev(ktop) + ev(ptop)) * 4);
                let ptopk = kp_topk(b, abi.ltp);
                let tv0 = ld_v_ptr(b, ptopk, toff);
                let tv = b.bitcast_i32(tv0);
                let in_top = b.cmp(CmpPred::Lt, CmpTy::I32, pos, ktop);
                let sj = b.bind_i32(ev(pos) - ev(ktop));
                let sjv = if two_src {
                    let inw = b.cmp(CmpPred::Lt, CmpTy::U32, sj, swl);
                    let m1 = b.c_i32(-1);
                    let cap = b.let_(Op::KernargI32 { offset: abi.swa_cap });
                    let srow = b.bind_i32(ev(bidx) * ev(cap) + ev(sj));
                    b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(inw), a: Opnd::Val(srow), b: Opnd::Val(m1) })
                } else {
                    b.c_i32(-1)
                };
                let ent = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(in_top), a: Opnd::Val(tv), b: Opnd::Val(sjv) });
                let sa = b.bind_i32(ev(rel_pos) * 4 + tab.base as i32);
                tab.at(&tab0).write(b, |b| b.store_lds(sa, ent, MemTy::B32, false));
                let k1 = b.bind_i32(amdgpu_dsl::varx(kk) + 1);
                b.set_var(kk, Opnd::Val(k1));
                let done = b.cmp(CmpPred::Ge, CmpTy::I32, k1, nch);
                b.break_if(done);
                b.end_loop();
            } else {
                let pltd = b.let_(Op::KernargPtr { offset: abi.ltd });
                let win_pages = if has_splits { npl } else { npages };
                let base_pg = if has_splits { b.bind_i32(ev(kv0) + ev(lo)) } else { kv0 };
                let nch = b.bind_i32((ev(win_pages) + (th - 1)) >> th.trailing_zeros() as i32);
                let k0 = b.c_i32(0);
                let lv = b.begin_loop(&[(DType::I32, Opnd::Val(k0))]);
                let kk = lv[0];
                b.assume_trusted(kk, Ext::c(0), Ext::c((MAX_PAGES / th - 1) as i64), "table pass counter: the loop exits at k >= ceil(win_pages / threads) <= MAX_PAGES / threads");
                let idx = b.bind_i32(amdgpu_dsl::varx(kk) * th + ev(tid));
                let e_raw = b.bind_i32(ev(base_pg) + ev(idx));
                let e_last = b.bind_i32(ev(kv_end) - 1);
                let ci = b.let_(Op::MinI32(Opnd::Val(e_raw), Opnd::Val(e_last)));
                let eo = b.bind_i32(ev(ci) * 4);
                let pv = ld_v(b, pltd, eo);
                let sa = b.bind_i32(ev(idx) * 4 + tab.base as i32);
                tab.at(&tab0).write(b, |b| b.store_lds(sa, pv, MemTy::B32, false));
                let k1 = b.bind_i32(amdgpu_dsl::varx(kk) + 1);
                b.set_var(kk, Opnd::Val(k1));
                let done = b.cmp(CmpPred::Ge, CmpTy::I32, k1, nch);
                b.break_if(done);
                b.end_loop();
            }
        });
        StageInst::new("move.mla_index_stage", Prim::M, "mla.index_stage", contract(), u).param("table", if sparse { "topk" } else { "pages" }).emit(&mut b);
    }
    b.wait_lds(0);
    b.barrier();
    // ---- the main loop ----
    let state_sv;
    {
        let mut u = Units::new();
        let slots = cfg.slots;
        let (_, st) = u.capture(&mut b, "mainloop", |b| {
            let mut body = FastBody {
                src: if sparse { KvSrc::Sparse { two_src: false } } else { KvSrc::Dense },
                pages,
                nw,
                kv: kv.clone(),
                q_nope: q_nope.clone(),
                q_rope: q_rope.clone(),
                pkv,
                tab: tab.clone(),
                ctx: ctx_part,
                g1n,
                g1r,
                w,
                g,
                lane,
                tid,
                kb,
                rb,
                vb,
                cscale,
                page_lo: lo,
                page_last,
                rows: ntok_v,
                swa: if two_src { Some((pswa, ktop_v.unwrap())) } else { None },
                last_start: Some(last_start),
                tdm_sparse: cfg.tdm_sparse,
                shuf: cfg.shuf,
                tab_rebased: has_splits,
                depth: slots,
                vars: Vec::new(),
            };
            let ntiles = b.bind_i32((ev(npl) + (pages - 1)) >> (pages as u32).trailing_zeros() as i32);
            let mut pipe = Pipeline::new(Cadence::OneWindow, ntiles, ctx_part, PAGE_TOKENS * pages, Ext::c(1 << 16));
            pipe.slots = slots;
            pipe.bound_slot = slots > 5;
            pipe.lazy_prologue = has_splits && slots >= 3;
            pipe.run(b, Role::All, &mut body);
            // drain the tensor data mover and the async copies before the wave ends
            b.wait_tensor(0);
            b.wait_counter(WaitCtr::Async, 0);
            let vars = body.vars.clone();
            let mut vals: Vec<ValueId> = Vec::with_capacity(qt * VARS);
            for qi in 0..qt {
                let voff_q = qi * VARS;
                vals.push(b.add_f32(Opnd::Var(vars[voff_q]), Opnd::F32(0.0)));
                vals.push(b.add_f32(Opnd::Var(vars[voff_q + 1]), Opnd::F32(0.0)));
                for dt in 0..O_TILES {
                    vals.push(b.frag_slice(Opnd::Var(vars[voff_q + 2 + dt]), 0, 8));
                }
            }
            vals
        });
        debug_assert_eq!(st.len(), qt * VARS);
        state_sv = sval("state", st, 32);
        StageInst::new("mma.mla_v4", Prim::A, "mla.mainloop", contract_in(vec![q_sv.clone()]), u)
            .param("producer", if sparse { "move.mla_kv_gather" } else { "move.mla_kv_tdm" })
            .param("qtiles", qt)
            .param("parts", 1)
            .param("qk", "mma.mla_qk")
            .param("softmax", "online.softmax")
            .param("pv", "mma.mla_pv")
            .param("form", "ih")
            .handover({
                let sv = state_sv.clone();
                move |_b| (vec![sv.clone()], Vec::new())
            })
            .emit(&mut b);
    }
    // ---- the epilogue: stage `O_DEC` + coalesced bursts (or single-launch XCD-local `cluster=(S,1,1)` cooperative reduction when `cfg.cluster`) ----
    let lse_sv;
    let se_pol = CachePolicy { sc0: true, sc1: false, nt: false };
    let dev_pol = CachePolicy { sc0: false, sc1: true, nt: false };
    {
        let mut u = Units::new();
        let tiny = b.c_f32(1.0e-30);
        let out_elem = if write_f32 { 4 } else { 2 };
        let (_, ls) = u.capture(&mut b, "finalize", |b| {
            b.wait_lds(0);
            b.barrier();
            let brow = if has_splits {
                let sp = b.let_(Op::KernargI32 { offset: abi.splits });
                b.bind_i32(ev(bidx) * ev(sp) + ev(zsp))
            } else {
                bidx
            };
            let out_base_ptr = if cfg.cluster || cfg.fused { kp(b, po_off) } else { pr };
            let mut lses = Vec::with_capacity(qt);
            let mut invs = Vec::with_capacity(qt);
            let ln2 = b.c_f32(std::f32::consts::LN_2);
            for qi in 0..qt {
                let voff_q = qi * VARS;
                let l_tot = half_sum(b, Opnd::Val(state_sv.values[voff_q + 1]));
                let lc = b.max_f32(l_tot, tiny);
                let rl = b.rcp_f32(lc);
                let inv = b.mul_f32(rl, ksf);
                invs.push(inv);
                let lg = b.log2_f32(lc);
                let s2 = b.add_f32(Opnd::Val(state_sv.values[voff_q]), lg);
                lses.push(b.mul_f32(s2, ln2));
            }
            if has_splits {
                let not_empty = b.cmp(CmpPred::Lt, CmpTy::I32, lo_raw, npages);
                b.begin_if(not_empty);
            }
            {
                let wbase = b.bind_i32(o_dec.mine(w).base());
                let row_bytes = 512 * out_elem;
                let cpol = if cfg.cluster {
                    se_pol
                } else if cfg.fused {
                    dev_pol
                } else if cfg.split {
                    CachePolicy::default()
                } else {
                    CachePolicy::NT
                };
                let chunks = if write_f32 { 4i32 } else { 2i32 };
                for qi in 0..qt {
                    let voff_q = qi * VARS;
                    let ip = b.let_(Op::Frag2Dup(Opnd::Val(invs[qi])));
                    let tile_wbase = b.add_i32(wbase, Opnd::I32((qi as i32) * 16 * o_dec_pitch));
                    let ow_base = b.bind_i32(ev(tile_wbase) + ev(m) * o_dec_pitch + ev(g) * (8 * out_elem));
                    o_dec.mine(w).write(b, qi as i32, |b| {
                        for dt in 0..O_TILES {
                            let ov = state_sv.values[voff_q + 2 + dt];
                            let p0 = b.frag_slice(Opnd::Val(ov), 0, 2);
                            let p1 = b.frag_slice(Opnd::Val(ov), 2, 2);
                            let p2 = b.frag_slice(Opnd::Val(ov), 4, 2);
                            let p3 = b.frag_slice(Opnd::Val(ov), 6, 2);
                            let y0 = b.pk_mul_f32(p0, ip);
                            let y1 = b.pk_mul_f32(p1, ip);
                            let y2 = b.pk_mul_f32(p2, ip);
                            let y3 = b.pk_mul_f32(p3, ip);
                            let off = (dt as i32) * 16 * out_elem;
                            if write_f32 {
                                let lo4 = b.frag_cat(&[Opnd::Val(y0), Opnd::Val(y1)]);
                                let hi4 = b.frag_cat(&[Opnd::Val(y2), Opnd::Val(y3)]);
                                let a0 = b.add_i32(ow_base, Opnd::I32(off));
                                let a1 = b.add_i32(ow_base, Opnd::I32(off + 16));
                                b.store_lds(a0, lo4, MemTy::B128, false);
                                b.store_lds(a1, hi4, MemTy::B128, false);
                            } else {
                                let pairs = [y0, y1, y2, y3];
                                let dws: Vec<Opnd> = pairs
                                    .iter()
                                    .map(|&yp| {
                                        let s0 = b.frag_slice(Opnd::Val(yp), 0, 1);
                                        let s1 = b.frag_slice(Opnd::Val(yp), 1, 1);
                                        let e0 = f32_of(b, s0);
                                        let e1 = f32_of(b, s1);
                                        Opnd::Val(b.cvt_pk_bf16_f32(e0, e1))
                                    })
                                    .collect();
                                let bf4 = b.frag_cat(&dws);
                                let la = b.add_i32(ow_base, Opnd::I32(off));
                                b.store_lds(la, bf4, MemTy::B128, false);
                            }
                        }
                    });
                    b.wait_lds(0);
                    let l_rd_base = b.bind_i32(ev(tile_wbase) + ev(lane) * 16);
                    let row0 = b.bind_i32(ev(brow) * qh + ev(hbase) + (ev(w) * (qt as i32) + qi as i32) * 16);
                    let out_row_base = b.ptr_mad(out_base_ptr, row0, Opnd::I32(row_bytes));
                    let lane_b16 = b.bind_i32(ev(lane) * 16);
                    for r_grp in 0..4i32 {
                        let vals: Vec<ValueId> = o_dec.mine(w).read_back(b, qi as i32, |b| {
                            let mut v = Vec::with_capacity((4 * chunks) as usize);
                            for sub_r in 0..4i32 {
                                let r = r_grp * 4 + sub_r;
                                for c in 0..chunks {
                                    let la = b.add_i32(l_rd_base, Opnd::I32(r * o_dec_pitch + c * 512));
                                    v.push(b.load_lds_b128(la));
                                }
                            }
                            v
                        });
                        if cfg.cluster || cfg.fused {
                            b.buf_produce("ws_po", zsp);
                        }
                        for sub_r in 0..4i32 {
                            let r = r_grp * 4 + sub_r;
                            let goff = b.add_i32(lane_b16, Opnd::I32(r * row_bytes));
                            let po = b.let_(Op::PtrAdd { base: Opnd::Val(out_row_base), byte_off: Opnd::Val(goff) });
                            for c in 0..chunks {
                                let vec4 = vals[(sub_r * chunks + c) as usize];
                                b.store_global_c(po, (c * 512) as u32, vec4, MemTy::B128, false, cpol);
                            }
                        }
                        if cfg.cluster || cfg.fused {
                            b.tile_end();
                        }
                    }
                }
            }
            if has_splits {
                b.else_();
                {
                    // Publish zero partial rows for empty splits (`lo_raw >= npages`) so downstream `#10` `mla_reduce` and `_c` cluster reducers
                    // never load unpublished memory on trailing/empty splits!
                    let row_bytes = 512 * out_elem;
                    let cpol = if cfg.cluster { se_pol } else if cfg.fused { dev_pol } else { CachePolicy::default() };
                    let chunks = if write_f32 { 4i32 } else { 2i32 };
                    let z4 = b.frag_cat(&[Opnd::I32(0); 4]);
                    let lane_b16 = b.bind_i32(ev(lane) * 16);
                    for qi in 0..qt {
                        let row0 = b.bind_i32(ev(brow) * qh + ev(hbase) + (ev(w) * (qt as i32) + qi as i32) * 16);
                        let out_row_base = b.ptr_mad(out_base_ptr, row0, Opnd::I32(row_bytes));
                        if cfg.cluster || cfg.fused {
                            b.buf_produce("ws_po", zsp);
                        }
                        for r in 0..16i32 {
                            let goff = b.add_i32(lane_b16, Opnd::I32(r * row_bytes));
                            let po = b.let_(Op::PtrAdd { base: Opnd::Val(out_row_base), byte_off: Opnd::Val(goff) });
                            for c in 0..chunks {
                                b.store_global_c(po, (c * 512) as u32, z4, MemTy::B128, false, cpol);
                            }
                        }
                        if cfg.cluster || cfg.fused {
                            b.tile_end();
                        }
                    }
                }
                b.end_if();
            }
            lses
        });
        lse_sv = sval("lse", ls, 32);
        StageInst::new("map.mla_finalize", Prim::E, "mla.finalize", contract_in(vec![state_sv.clone()]), u)
            .param("dtype", if write_f32 { "f32" } else { "bf16" })
            .param("form", "ih")
            .handover({
                let sv = lse_sv.clone();
                move |_b| (vec![sv.clone()], Vec::new())
            })
            .emit(&mut b);
    }
    if !cfg.cluster && !cfg.fused {
        let mut u = Units::new();
        u.capture(&mut b, "o_store", |b| {
            let sp = b.let_(Op::KernargI32 { offset: abi.splits });
            let brow = if cfg.split { b.bind_i32(ev(bidx) * ev(sp) + ev(zsp)) } else { bidx };
            let ninf = b.c_f32(f32::NEG_INFINITY);
            for qi in 0..qt {
                let v = lse_sv.values[qi];
                let vv = if cfg.split { b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(empty), a: Opnd::Val(ninf), b: Opnd::Val(v) }) } else { v };
                let off = b.bind_i32((ev(brow) * qh + ev(hbase) + (ev(w) * (qt as i32) + qi as i32) * 16 + ev(m)) * 4);
                let pl = b.let_(Op::PtrAdd { base: Opnd::Val(plse), byte_off: Opnd::Val(off) });
                b.store_global(pl, 0, vv, MemTy::B32, false);
            }
        });
        StageInst::new("move.mla_o_store", Prim::M, "mla.o_store", contract_in(vec![lse_sv.clone()]), u).param("dtype", if cfg.split { "f32" } else { "bf16" }).param("form", "ih").emit(&mut b);
    } else if cfg.fused {
        let mut u = Units::new();
        u.capture(&mut b, "fused_reduce_decode", |b| {
            let sp = b.let_(Op::KernargI32 { offset: abi.splits });
            let batch_v = b.let_(Op::KernargI32 { offset: batch_off });
            let ppo = kp(b, po_off);
            let ppl = kp(b, pl_off);
            let pctr = kp(b, ctr_off);
            let brow = b.bind_i32(ev(bidx) * ev(sp) + ev(zsp));
            let ninf = b.c_f32(f32::NEG_INFINITY);
            b.buf_produce("ws_pl", zsp);
            for qi in 0..qt {
                let v = lse_sv.values[qi];
                let vv = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(empty), a: Opnd::Val(ninf), b: Opnd::Val(v) });
                let lse_off = b.bind_i32((ev(brow) * qh + (ev(w) * (qt as i32) + qi as i32) * 16 + ev(m)) * 4);
                let pl_w = b.let_(Op::PtrAdd { base: Opnd::Val(ppl), byte_off: Opnd::Val(lse_off) });
                b.store_global_c(pl_w, 0, vv, MemTy::B32, false, dev_pol);
            }
            b.tile_end();

            b.fence_release();
            let cbytes = b.bind_i32(ev(batch_v) * (nw * 4));
            let cbytes_u = b.read_first_lane(cbytes);
            let r_ctr = b.buffer_desc_dyn(pctr, cbytes_u);
            let co = b.bind_i32((ev(bidx) * nw + ev(w)) * 4);
            let lane0 = b.cmp(CmpPred::Eq, CmpTy::I32, lane, Opnd::I32(0));
            let oob = b.c_i32(0x7fff_ff00);
            let voff = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(lane0), a: Opnd::Val(co), b: Opnd::Val(oob) });
            let one = b.c_i32(1);
            let ticket = b.buffer_atomic_add_ret_dev(r_ctr, voff, 0i32, 0, one);
            let ticket_u = b.read_first_lane(ticket);
            let sp_m1 = b.add_i32(sp, Opnd::I32(-1));
            let is_last = b.cmp(CmpPred::Eq, CmpTy::I32, ticket_u, Opnd::Val(sp_m1));
            b.begin_if(is_last);
            {
                b.fence_acquire();
                let z0 = b.c_i32(0);
                b.buffer_store_c(r_ctr, Some(Opnd::Val(voff)), 0i32, 0, z0, MemTy::B32, false, dev_pol);

                let h_start = b.bind_i32(ev(w) * (qt as i32 * 16));
                let h_end = b.add_i32(h_start, Opnd::I32(qt as i32 * 16));
                let h_lv = b.begin_loop(&[(DType::I32, Opnd::Val(h_start))]);
                let h_var = h_lv[0];
                let h_v0 = b.add_i32(Opnd::Var(h_var), Opnd::I32(0));
                let h_u0 = b.read_first_lane(h_v0);
                let h_u = b.bitcast_i32(h_u0);
                let h_idx = b.bind_i32(ev(h_u).max(0).min(qh - 1));

                let zero_f = b.c_f32(0.0);
                let thresh = b.c_f32(-1.0e37);
                let tiny_f = b.c_f32(1.0e-30);
                let ln2 = b.c_f32(std::f32::consts::LN_2);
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

                let mut lse_loads = Vec::with_capacity(4);
                let mut split_ins = Vec::with_capacity(4);
                let mut po_loads = Vec::with_capacity(4);
                b.buf_consume("ws_pl", s_cur0);
                for kb in 0..4i32 {
                    let sk_raw = b.add_i32(s_cur0, Opnd::I32(kb));
                    let sk_in = b.cmp(CmpPred::Lt, CmpTy::I32, sk_raw, Opnd::Val(sp));
                    let sk = b.bind_i32(ev(sk_raw).max(0).min(ev(sp) - 1));
                    let sl_row = b.bind_i32((ev(bidx) * ev(sp) + ev(sk)) * qh + ev(h_idx));
                    let loff = b.bind_i32(ev(sl_row) * 4);
                    let pl_s = b.let_(Op::PtrAdd { base: Opnd::Val(ppl), byte_off: Opnd::Val(loff) });
                    lse_loads.push(b.load_global_c(pl_s, 0, MemTy::B32, dev_pol));
                    split_ins.push(sk_in);
                }
                b.tile_end();
                b.buf_consume("ws_po", s_cur0);
                let lane_b64 = b.bind_i32(ev(lane) * 64);
                for kb in 0..4i32 {
                    let sk = b.bind_i32((ev(s_cur0) + kb).max(0).min(ev(sp) - 1));
                    let sl_row = b.bind_i32((ev(bidx) * ev(sp) + ev(sk)) * qh + ev(h_idx));
                    let po_row = b.ptr_mad(ppo, sl_row, Opnd::I32(2048));
                    let po_s = b.let_(Op::PtrAdd { base: Opnd::Val(po_row), byte_off: Opnd::Val(lane_b64) });
                    let v0 = b.load_global_c(po_s, 0, MemTy::B128, dev_pol);
                    let v1 = b.load_global_c(po_s, 16, MemTy::B128, dev_pol);
                    let v2 = b.load_global_c(po_s, 32, MemTy::B128, dev_pol);
                    let v3 = b.load_global_c(po_s, 48, MemTy::B128, dev_pol);
                    po_loads.push([v0, v1, v2, v3]);
                }
                b.tile_end();

                let mut m_cur = b.add_f32(Opnd::Var(m_acc), Opnd::F32(0.0));
                let mut l_cur = b.add_f32(Opnd::Var(l_acc), Opnd::F32(0.0));
                let mut c_cur: [ValueId; 8] = o_accs.map(|v| b.frag_slice(Opnd::Var(v), 0, 2));
                for kb in 0..4usize {
                    let lse_u = b.read_first_lane(lse_loads[kb]);
                    let lse_raw = f32_of(b, lse_u);
                    let lse_s = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(split_ins[kb]), a: Opnd::Val(lse_raw), b: Opnd::Val(ninf) });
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

                    let l_scaled = b.mul_f32(l_cur, wa);
                    l_cur = b.add_f32(l_scaled, ws);
                    m_cur = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(s_ok), a: Opnd::Val(m_next), b: Opnd::Val(m_cur) });

                    let vecs = po_loads[kb];
                    for p in 0..8usize {
                        let src_v = vecs[p / 2];
                        let base_sl = ((p % 2) * 2) as u8;
                        let w0 = b.frag_slice(Opnd::Val(src_v), base_sl, 1);
                        let w1 = b.frag_slice(Opnd::Val(src_v), base_sl + 1, 1);
                        let m0 = b.let_(Op::AndI32(Opnd::Val(w0), Opnd::Val(mask_i)));
                        let m1 = b.let_(Op::AndI32(Opnd::Val(w1), Opnd::Val(mask_i)));
                        let sp2 = b.frag2(m0, m1);
                        let c_sc = b.pk_mul_f32(c_cur[p], wa2);
                        let x_sc = b.pk_mul_f32(sp2, ws2);
                        c_cur[p] = b.pk_add_f32(c_sc, x_sc);
                    }
                }
                for p in 0..8usize {
                    b.set_var(o_accs[p], Opnd::Val(c_cur[p]));
                }
                b.set_var(m_acc, Opnd::Val(m_cur));
                b.set_var(l_acc, Opnd::Val(l_cur));

                let s_nx = b.add_i32(s_cur0, Opnd::I32(4));
                b.set_var(s_var, Opnd::Val(s_nx));
                let s_done = b.cmp(CmpPred::Ge, CmpTy::I32, s_nx, Opnd::Val(sp));
                b.break_if(s_done);
                b.end_loop();

                let m_fin = b.add_f32(Opnd::Var(m_acc), Opnd::F32(0.0));
                let l_fin = b.add_f32(Opnd::Var(l_acc), Opnd::F32(0.0));
                let any_ok = b.cmp(CmpPred::Gt, CmpTy::F32, m_fin, Opnd::Val(thresh));
                let l_cl = b.max_f32(l_fin, tiny_f);
                let inv_l0 = b.rcp_f32(l_cl);
                let inv_l = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(any_ok), a: Opnd::Val(inv_l0), b: Opnd::Val(zero_f) });
                let inv2 = b.let_(Op::Frag2Dup(Opnd::Val(inv_l)));
                let r_row = b.bind_i32(ev(bidx) * qh + ev(h_idx));
                let pr_row = b.ptr_mad(pr, r_row, Opnd::I32(1024));
                let lane_b32 = b.bind_i32(ev(lane) * 32);
                let pr_out = b.let_(Op::PtrAdd { base: Opnd::Val(pr_row), byte_off: Opnd::Val(lane_b32) });
                for half in 0..2usize {
                    let mut dws: Vec<Opnd> = Vec::with_capacity(4);
                    for p in 0..4usize {
                        let cp = b.frag_slice(Opnd::Var(o_accs[half * 4 + p]), 0, 2);
                        let yp = b.pk_mul_f32(cp, inv2);
                        let s0 = b.frag_slice(Opnd::Val(yp), 0, 1);
                        let s1 = b.frag_slice(Opnd::Val(yp), 1, 1);
                        let e0 = f32_of(b, s0);
                        let e1 = f32_of(b, s1);
                        dws.push(Opnd::Val(b.cvt_pk_bf16_f32(e0, e1)));
                    }
                    let bf4 = b.frag_cat(&dws);
                    b.store_global_c(pr_out, (half * 16) as u32, bf4, MemTy::B128, false, CachePolicy::NT);
                }

                let lg_f = b.log2_f32(l_cl);
                let s2_f = b.add_f32(m_fin, lg_f);
                let lse_fin0 = b.mul_f32(s2_f, ln2);
                let lse_fin = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(any_ok), a: Opnd::Val(lse_fin0), b: Opnd::Val(ninf) });
                let foff = b.bind_i32((ev(bidx) * qh + ev(h_idx)) * 4);
                let pl_out = b.let_(Op::PtrAdd { base: Opnd::Val(plse), byte_off: Opnd::Val(foff) });
                b.store_global(pl_out, 0, lse_fin, MemTy::B32, false);

                let h_nx = b.add_i32(h_v0, Opnd::I32(1));
                b.set_var(h_var, Opnd::Val(h_nx));
                let h_done = b.cmp(CmpPred::Ge, CmpTy::I32, h_nx, Opnd::Val(h_end));
                b.break_if(h_done);
                b.end_loop();
            }
            b.end_if();
        });
        StageInst::new("reduce.mla_decode_fused", Prim::R, "mla.fused_reduce", contract_in(vec![state_sv.clone(), lse_sv]), u)
            .param("dtype", "bf16")
            .param("form", "ih_kvsplitf")
            .emit(&mut b);
    } else {
        let mut u = Units::new();
        u.capture(&mut b, "cluster_reduce_decode", |b| {
            let sp = b.let_(Op::KernargI32 { offset: abi.splits });
            let ppo = kp(b, po_off);
            let ppl = kp(b, pl_off);
            let brow = b.bind_i32(ev(bidx) * ev(sp) + ev(zsp));
            let ninf = b.c_f32(f32::NEG_INFINITY);
            b.buf_produce("ws_pl", zsp);
            for qi in 0..qt {
                let v = lse_sv.values[qi];
                let vv = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(empty), a: Opnd::Val(ninf), b: Opnd::Val(v) });
                let lse_off = b.bind_i32((ev(brow) * qh + (ev(w) * (qt as i32) + qi as i32) * 16 + ev(m)) * 4);
                let pl_w = b.let_(Op::PtrAdd { base: Opnd::Val(ppl), byte_off: Opnd::Val(lse_off) });
                b.store_global_c(pl_w, 0, vv, MemTy::B32, false, se_pol);
            }
            b.tile_end();

            b.wait_counter(WaitCtr::Store, 0);
            b.barrier();
            b.cluster_barrier();
            b.buf_consume("ws_pl", zsp);
            b.tile_end();
            b.buf_consume("ws_po", zsp);
            b.tile_end();

            // Cooperative single-burst `K_BATCH = 4` full-head cluster reduction:
            // All `4` `lse` loads + `16` `PO` `B128` loads (`20 <= 63` `LOADcnt`!) issue BEFORE any `read_first_lane` / `frag_slice` (`1` L2 flight per 4 splits!).
            let total_waves = b.bind_i32(ev(sp) * nw);
            let wid = b.bind_i32(ev(zsp) * nw + ev(w));
            let has_first = b.cmp(CmpPred::Lt, CmpTy::I32, wid, Opnd::I32(qh));
            b.begin_if(has_first);
            {
                let h_lv = b.begin_loop(&[(DType::I32, Opnd::Val(wid))]);
                let h_var = h_lv[0];
                let h_v0 = b.add_i32(Opnd::Var(h_var), Opnd::I32(0));
                let h_u0 = b.read_first_lane(h_v0);
                let h_u = b.bitcast_i32(h_u0);
                let h_idx = b.bind_i32(ev(h_u).max(0).min(qh - 1));

                let zero_f = b.c_f32(0.0);
                let thresh = b.c_f32(-1.0e37);
                let tiny_f = b.c_f32(1.0e-30);
                let ln2 = b.c_f32(std::f32::consts::LN_2);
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

                // Issue ALL 4 splits' `PL` (`4 x B32`) AND `PO` (`16 x B128`) loads UP FRONT (`20 <= 63` `LOADcnt` -> 1 single L2 flight!)
                let mut lse_loads = Vec::with_capacity(4);
                let mut split_ins = Vec::with_capacity(4);
                let mut po_loads = Vec::with_capacity(4);
                for kb in 0..4i32 {
                    let sk_raw = b.add_i32(s_cur0, Opnd::I32(kb));
                    let sk_in = b.cmp(CmpPred::Lt, CmpTy::I32, sk_raw, Opnd::Val(sp));
                    let sk = b.bind_i32(ev(sk_raw).max(0).min(ev(sp) - 1));
                    let sl_row = b.bind_i32((ev(bidx) * ev(sp) + ev(sk)) * qh + ev(h_idx));
                    let loff = b.bind_i32(ev(sl_row) * 4);
                    let pl_s = b.let_(Op::PtrAdd { base: Opnd::Val(ppl), byte_off: Opnd::Val(loff) });
                    lse_loads.push(b.load_global_c(pl_s, 0, MemTy::B32, se_pol));
                    split_ins.push(sk_in);
                }
                let lane_b64 = b.bind_i32(ev(lane) * 64);
                for kb in 0..4i32 {
                    let sk = b.bind_i32((ev(s_cur0) + kb).max(0).min(ev(sp) - 1));
                    let sl_row = b.bind_i32((ev(bidx) * ev(sp) + ev(sk)) * qh + ev(h_idx));
                    let po_row = b.ptr_mad(ppo, sl_row, Opnd::I32(2048));
                    let po_s = b.let_(Op::PtrAdd { base: Opnd::Val(po_row), byte_off: Opnd::Val(lane_b64) });
                    let v0 = b.load_global_c(po_s, 0, MemTy::B128, se_pol);
                    let v1 = b.load_global_c(po_s, 16, MemTy::B128, se_pol);
                    let v2 = b.load_global_c(po_s, 32, MemTy::B128, se_pol);
                    let v3 = b.load_global_c(po_s, 48, MemTy::B128, se_pol);
                    po_loads.push([v0, v1, v2, v3]);
                }

                let mut m_cur = b.add_f32(Opnd::Var(m_acc), Opnd::F32(0.0));
                let mut l_cur = b.add_f32(Opnd::Var(l_acc), Opnd::F32(0.0));
                let mut c_cur: [ValueId; 8] = o_accs.map(|v| b.frag_slice(Opnd::Var(v), 0, 2));
                for kb in 0..4usize {
                    let lse_u = b.read_first_lane(lse_loads[kb]);
                    let lse_raw = f32_of(b, lse_u);
                    let lse_s = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(split_ins[kb]), a: Opnd::Val(lse_raw), b: Opnd::Val(ninf) });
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

                    let l_scaled = b.mul_f32(l_cur, wa);
                    l_cur = b.add_f32(l_scaled, ws);
                    m_cur = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(s_ok), a: Opnd::Val(m_next), b: Opnd::Val(m_cur) });

                    let vecs = po_loads[kb];
                    for p in 0..8usize {
                        let src_v = vecs[p / 2];
                        let base_sl = ((p % 2) * 2) as u8;
                        let w0 = b.frag_slice(Opnd::Val(src_v), base_sl, 1);
                        let w1 = b.frag_slice(Opnd::Val(src_v), base_sl + 1, 1);
                        let m0 = b.let_(Op::AndI32(Opnd::Val(w0), Opnd::Val(mask_i)));
                        let m1 = b.let_(Op::AndI32(Opnd::Val(w1), Opnd::Val(mask_i)));
                        let sp2 = b.frag2(m0, m1);
                        let c_sc = b.pk_mul_f32(c_cur[p], wa2);
                        let x_sc = b.pk_mul_f32(sp2, ws2);
                        c_cur[p] = b.pk_add_f32(c_sc, x_sc);
                    }
                }
                for p in 0..8usize {
                    b.set_var(o_accs[p], Opnd::Val(c_cur[p]));
                }
                b.set_var(m_acc, Opnd::Val(m_cur));
                b.set_var(l_acc, Opnd::Val(l_cur));

                let s_nx = b.add_i32(s_cur0, Opnd::I32(4));
                b.set_var(s_var, Opnd::Val(s_nx));
                let s_done = b.cmp(CmpPred::Ge, CmpTy::I32, s_nx, Opnd::Val(sp));
                b.break_if(s_done);
                b.end_loop();

                let m_fin = b.add_f32(Opnd::Var(m_acc), Opnd::F32(0.0));
                let l_fin = b.add_f32(Opnd::Var(l_acc), Opnd::F32(0.0));
                let any_ok = b.cmp(CmpPred::Gt, CmpTy::F32, m_fin, Opnd::Val(thresh));
                let l_cl = b.max_f32(l_fin, tiny_f);
                let inv_l0 = b.rcp_f32(l_cl);
                let inv_l = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(any_ok), a: Opnd::Val(inv_l0), b: Opnd::Val(zero_f) });
                let inv2 = b.let_(Op::Frag2Dup(Opnd::Val(inv_l)));
                let r_row = b.bind_i32(ev(bidx) * qh + ev(h_idx));
                let pr_row = b.ptr_mad(pr, r_row, Opnd::I32(1024));
                let lane_b32 = b.bind_i32(ev(lane) * 32);
                let pr_out = b.let_(Op::PtrAdd { base: Opnd::Val(pr_row), byte_off: Opnd::Val(lane_b32) });
                for half in 0..2usize {
                    let mut dws: Vec<Opnd> = Vec::with_capacity(4);
                    for p in 0..4usize {
                        let cp = b.frag_slice(Opnd::Var(o_accs[half * 4 + p]), 0, 2);
                        let yp = b.pk_mul_f32(cp, inv2);
                        let s0 = b.frag_slice(Opnd::Val(yp), 0, 1);
                        let s1 = b.frag_slice(Opnd::Val(yp), 1, 1);
                        let e0 = f32_of(b, s0);
                        let e1 = f32_of(b, s1);
                        dws.push(Opnd::Val(b.cvt_pk_bf16_f32(e0, e1)));
                    }
                    let bf4 = b.frag_cat(&dws);
                    b.store_global_c(pr_out, (half * 16) as u32, bf4, MemTy::B128, false, CachePolicy::NT);
                }

                let lg_f = b.log2_f32(l_cl);
                let s2_f = b.add_f32(m_fin, lg_f);
                let lse_fin0 = b.mul_f32(s2_f, ln2);
                let lse_fin = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(any_ok), a: Opnd::Val(lse_fin0), b: Opnd::Val(ninf) });
                let foff = b.bind_i32((ev(bidx) * qh + ev(h_idx)) * 4);
                let pl_out = b.let_(Op::PtrAdd { base: Opnd::Val(plse), byte_off: Opnd::Val(foff) });
                b.store_global(pl_out, 0, lse_fin, MemTy::B32, false);

                let h_nx = b.add_i32(h_v0, Opnd::Val(total_waves));
                b.set_var(h_var, Opnd::Val(h_nx));
                let h_done = b.cmp(CmpPred::Ge, CmpTy::I32, h_nx, Opnd::I32(qh));
                b.break_if(h_done);
                b.end_loop();
            }
            b.end_if();
        });
        StageInst::new("reduce.mla_decode_cluster", Prim::R, "mla.cluster_reduce", contract_in(vec![state_sv, lse_sv]), u)
            .param("dtype", "bf16")
            .param("form", "ih_c")
            .emit(&mut b);
    }
    let mut f = b.finish();
    if cfg.cluster {
        f.kd.push(("cluster_dims".into(), 16));
        f.kd.push(("dynamic_cluster".into(), 1));
    }
    f.lower_opts.push("msblive".into());
    if sparse && !cfg.tdm_sparse {
        f.lower_opts.push("unpin_async".into());
    } else {
        f.kd.push(("text_align".into(), 14));
        f.kd.push(("inst_pref_size".into(), -1));
        f.kd.push(("wmma_reuse".into(), 2));
        f.lower_opts.extend([
            "mode2".into(),
            "zeroc".into(),
            "msbgroup".into(),
            "racompact".into(),
            "coldlayout".into(),
            "mulshl".into(),
        ]);
        if cfg.qh < 64 {
            f.lower_opts.push("ralru".into());
        } else if cfg.qtiles > 1 {
            // `qh128_m32x4`: 4 waves = 1 wave/SIMD -> full 1,024-VGPR budget!
            f.lower_opts.push("ralru".into());
            f.sched_opts = Some("reorder,ldshoist,limit=1024,wmmawar=16,msbtie".into());
        } else {
            f.sched_opts = Some("reorder,ldshoist,limit=512,wmmawar=16,msbtie".into());
        }
        if cfg.xb || !sparse {
            f.kd.push(("sched_xdl_nostall".into(), 1));
        }
    }
    f
}

// ------------------------------------------------------------------------------------------------------------------------------ the wide-tile prefill

/// Configuration of a wide-tile fast prefill stage (`nw` waves: `4` or `8`; `qt` 16-row Q tiles per wave: `1`, `2`, or `4`).
/// The block-sparse table of a fast prefill CTA has one row per query block of `BM` queries (`block_indices [B, S / BM, topk_blocks]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FastPrefillCfg {
    pub fp8: bool,
    pub causal: bool,
    pub sparse: bool,
    /// Q tiles of 16 queries per wave (1 or 2)
    pub qt: u8,
    /// waves per CTA (4 or 8)
    pub nw: u8,
}

/// default waves of a fast prefill CTA
pub const FPF_WAVES: i32 = 8;

impl FastPrefillCfg {
    /// queries per CTA
    pub fn bm(&self) -> i32 {
        16 * self.qt as i32 * self.nw as i32
    }
    fn as_base(&self) -> super::PrefillCfg {
        super::PrefillCfg { fp8: self.fp8, causal: self.causal, sparse: self.sparse }
    }
}

/// loop-state variables per Q tile: running maximum, the lane's partial row sum, 8 O^T tiles of 16 value dims
const PF_VARS: usize = 10;

/// The window body of the fast prefill: a 64-key tile of K (64 x 192) and V (64 x 128) in a 2-slot TDM ring (each of the 8 waves copies 8 rows of each), the K / V fragments read once per window
/// and used by every Q tile of the wave. Per Q tile: `S^T = K Q^T` (lane (m, g) = query m, keys 16 j + 8 g + r), the base-2 softmax with ONE `v_permlane_xor_b32` for the row maximum, P as the
/// B operand straight from registers, `O^T += V^T P^T` (A = the transposing V reads: the head / query is `lane % 16` of the accumulator, so alpha is one scalar per lane).
pub struct FastPrefillBody {
    pub cfg: FastPrefillCfg,
    pub kv: Shared,
    pub pk: ValueId,
    pub pv: ValueId,
    pub g1k: ValueId,
    pub g1v: ValueId,
    pub krow: i32,
    pub vrow: i32,
    pub kstride: ValueId,
    pub vstride: ValueId,
    pub w: ValueId,
    pub m: ValueId,
    pub g: ValueId,
    pub lane: ValueId,
    pub k_lane_off: ValueId,
    pub v_lane_off: ValueId,
    /// the first query (absolute) of each Q tile of the wave
    pub qw: Vec<ValueId>,
    /// Q fragments per tile: B operand, one Frag8 per 64-byte chunk of the row
    pub q: Vec<Vec<ValueId>>,
    pub cscale: ValueId,
    pub bidx: Option<ValueId>,
    pub bidx_off: Option<ValueId>,
    pub topk: Option<ValueId>,
    pub nblk: Option<ValueId>,
    pub depth: u8,
    pub vars: Vec<VarId>,
    /// dense causal: the first key tile that needs the mask
    pub diag0: Option<ValueId>,
    /// `true` on `bf16` dense/causal with `BM >= 128` (`m32x8`, `m32x4`, `bm128`): stages 2 `64`-key sub-tiles (`128` keys) per ring slot
    /// (`3 * 90,112 = 270,336 B <= 320 KiB` LDS) with zero loop-carried `Frag8` phi copies and full `QK(1)+Softmax(0)` / `PV(0)+Softmax(1)` co-execution!
    pub bn128: bool,
    /// `true` inside the strictly-below-diagonal unmasked mainloop of `bn128` causal prefill (`0 .. n_unmasked`).
    pub force_unmasked: bool,
    /// Loop-carried `K(sub = 0, j = 0)` seed (`6 x Frag8 = 48` VGPRs) for `bn128` `Pipeline::body_sync` split-barrier prefetch!
    pub k_seed_init: Vec<ValueId>,
    pub k_seed_vars: Vec<VarId>,
    /// Wave SIMD-pipe parity (`w & 1`) + `+64,128 B` (`501 * 128 B` aligned) intra-slot `HI` offset on 8-wave `bn128` (`m32x8`):
    /// places `97.0%` (`131,072 / 135,168` B) of lockstep `(LO[x], HI[x])` byte pairs across a `64 KiB` segment boundary inside `327,552 B <= 320 KiB` LDS,
    /// so even-parity (`SIMD {0,2}`) and odd-parity (`SIMD {1,3}`) waves read `(LO, HI)` vs `(HI, LO)` across separated segments!
    pub hi_off: i32,
    pub w_par: Option<ValueId>,
}

impl FastPrefillBody {
    fn nchunk(&self) -> usize {
        (self.krow / 64) as usize
    }
    fn tiles(&self) -> usize {
        self.q.len()
    }
    /// The first key of tile t: dense t * 64, sparse the table's block (clamped to a real block) * 64.
    fn key_base(&self, b: &mut FnBuilder, tile: amdgpu_dsl::I32) -> (ValueId, Option<ValueId>) {
        match (self.bidx, self.nblk) {
            (Some(bp), Some(nb)) => {
                let tk = self.topk.unwrap();
                let off = b.bind_i32(ev(self.bidx_off.unwrap()) + tile.max(0).min(ev(tk) - 1) * 4);
                let p = b.let_(Op::PtrAdd { base: Opnd::Val(bp), byte_off: Opnd::Val(off) });
                let v = b.load_global(p, 0, MemTy::B32);
                let blk = b.read_first_lane(v);
                let bi = b.bitcast_i32(blk);
                let ok = b.cmp(CmpPred::Ge, CmpTy::I32, bi, Opnd::I32(0));
                let kb0 = b.bind_i32(ev(bi).max(0).min(ev(nb) - 1) * 64);
                let kb = b.read_first_lane(kb0);
                (kb, Some(ok))
            }
            (_, Some(nb)) => (b.bind_i32(tile.max(0).min(ev(nb) - 1) * 64), None),
            _ => (b.bind_i32(tile * 64), None),
        }
    }

    fn slot_kbase(&self, b: &mut FnBuilder, slot: &SlotIdx) -> ValueId {
        let kv = self.kv.at(slot);
        let sb0 = b.bind_i32(kv.base());
        b.add_i32(sb0, Opnd::Val(self.k_lane_off))
    }

    fn slot_vbase(&self, b: &mut FnBuilder, slot: &SlotIdx) -> ValueId {
        let kv = self.kv.at(slot);
        let sb0 = b.bind_i32(kv.base());
        let total_k = if self.bn128 && self.hi_off == 0 { 128 * self.krow } else { 64 * self.krow };
        let sv0 = b.add_i32(sb0, Opnd::I32(total_k));
        b.add_i32(sv0, Opnd::Val(self.v_lane_off))
    }

    fn slot_kv_pair(&self, b: &mut FnBuilder, slot: &SlotIdx) -> (ValueId, ValueId, ValueId, ValueId) {
        if let Some(w_par) = self.w_par.filter(|_| self.hi_off > 0 && (!self.cfg.causal || self.force_unmasked)) {
            let sl_p0 = b.bind_i32(self.kv.at(slot).base() + ev(w_par) * self.hi_off);
            let sl_p1 = b.bind_i32(self.kv.at(slot).base() + (amdgpu_dsl::I32::c(1) - ev(w_par)) * self.hi_off);
            let kp0 = b.add_i32(sl_p0, Opnd::Val(self.k_lane_off));
            let kp1 = b.add_i32(sl_p1, Opnd::Val(self.k_lane_off));
            let vp0_0 = b.add_i32(sl_p0, Opnd::I32(64 * self.krow));
            let vp1_0 = b.add_i32(sl_p1, Opnd::I32(64 * self.krow));
            let vp0 = b.add_i32(vp0_0, Opnd::Val(self.v_lane_off));
            let vp1 = b.add_i32(vp1_0, Opnd::Val(self.v_lane_off));
            (kp0, kp1, vp0, vp1)
        } else if self.hi_off > 0 {
            let sl_lo = b.bind_i32(self.kv.at(slot).base());
            let sl_hi = b.add_i32(sl_lo, Opnd::I32(self.hi_off));
            let klo = b.add_i32(sl_lo, Opnd::Val(self.k_lane_off));
            let khi = b.add_i32(sl_hi, Opnd::Val(self.k_lane_off));
            let vlo0 = b.add_i32(sl_lo, Opnd::I32(64 * self.krow));
            let vhi0 = b.add_i32(sl_hi, Opnd::I32(64 * self.krow));
            let vlo = b.add_i32(vlo0, Opnd::Val(self.v_lane_off));
            let vhi = b.add_i32(vhi0, Opnd::Val(self.v_lane_off));
            (klo, khi, vlo, vhi)
        } else {
            let k0 = self.slot_kbase(b, slot);
            let k1 = b.add_i32(k0, Opnd::I32(64 * self.krow));
            let v0 = self.slot_vbase(b, slot);
            let v1 = b.add_i32(v0, Opnd::I32(64 * self.vrow));
            (k0, k1, v0, v1)
        }
    }

    fn read_kv_slot<R>(&self, b: &mut FnBuilder, slot: &SlotIdx, f: impl FnOnce(&mut FnBuilder) -> R) -> R {
        self.kv.at(slot).read(b, f)
    }

    fn load_k_j_at(&self, b: &mut FnBuilder, slot: &SlotIdx, kbase: ValueId, sub: i32, j: i32) -> Vec<ValueId> {
        let c = self.cfg;
        let nch = self.nchunk();
        let base_off = sub * 64 * self.krow + 16 * j * self.krow;
        self.read_kv_slot(b, slot, |b| {
            (0..nch as i32)
                .map(|ci| {
                    let ci_off = if c.fp8 { 80 * ci } else { (ci / 2) * 144 + (ci % 2) * 64 };
                    let off = base_off + ci_off;
                    let lo = if off == 0 { kbase } else { b.add_i32(kbase, Opnd::I32(off)) };
                    let hi = b.add_i32(kbase, Opnd::I32(off + 16));
                    b.load_lds_b128x2(lo, hi)
                })
                .collect()
        })
    }

    fn emit_qk_sub_range_at(
        &self,
        b: &mut FnBuilder,
        slot: &SlotIdx,
        kbase: ValueId,
        sub: i32,
        j_range: std::ops::Range<i32>,
    ) -> Vec<Vec<ValueId>> {
        self.emit_qk_sub_range_seeded(b, slot, kbase, sub, j_range, None, None).0
    }

    fn emit_qk_sub_range_seeded(
        &self,
        b: &mut FnBuilder,
        slot: &SlotIdx,
        kbase: ValueId,
        sub: i32,
        j_range: std::ops::Range<i32>,
        seed_j0: Option<Vec<ValueId>>,
        next_sub_kbase: Option<ValueId>,
    ) -> (Vec<Vec<ValueId>>, Option<Vec<ValueId>>) {
        let c = self.cfg;
        let nt_q = self.tiles();
        let nch = self.nchunk();
        let kind_qk = if c.fp8 { WmmaKind::Fp8_16x16x64 } else { WmmaKind::Bf16_16x16x32 };
        let load_k_j = |b: &mut FnBuilder, j: i32| -> Vec<ValueId> { self.load_k_j_at(b, slot, kbase, sub, j) };
        let two_ahead = c.nw == 4 || !self.bn128;
        let j0 = j_range.start;
        let j1 = j_range.end;
        let mut k_q: [Option<Vec<ValueId>>; 4] = [None, None, None, None];
        let mut next_sub_j0: Option<Vec<ValueId>> = None;
        if let Some(sj0) = seed_j0 {
            k_q[j0 as usize] = Some(sj0);
            if j0 + 1 < j1 {
                k_q[(j0 + 1) as usize] = Some(load_k_j(b, j0 + 1));
            }
        } else if sub == 0 && j0 == 0 && !self.k_seed_vars.is_empty() {
            let n_seed_j = self.k_seed_vars.len() / nch;
            for sj in 0..n_seed_j.min((j1 - j0) as usize) {
                let seeded: Vec<ValueId> = self.k_seed_vars[sj * nch..(sj + 1) * nch]
                    .iter()
                    .map(|&v| b.frag_slice(Opnd::Var(v), 0, 8))
                    .collect();
                k_q[sj] = Some(seeded);
            }
            if n_seed_j == 1 && j0 + 1 < j1 {
                // Issue `j = 1` immediately behind the already-seeded `j = 0` so `j = 1` hides behind `j = 0`'s 12 WMMAs!
                k_q[1] = Some(load_k_j(b, 1));
            }
        } else {
            k_q[j0 as usize] = Some(load_k_j(b, j0));
            if two_ahead && j0 + 1 < j1 {
                k_q[(j0 + 1) as usize] = Some(load_k_j(b, j0 + 1));
            }
        }
        let mut s: Vec<Vec<ValueId>> = vec![Vec::new(); nt_q];
        for j in j0..j1 {
            let fa = k_q[j as usize].take().unwrap();
            let mut accs: Vec<Option<Opnd>> = vec![None; nt_q];
            for ci in 0..nch {
                for i in 0..nt_q {
                    let d = b.wmma(kind_qk, fa[ci], self.q[i][ci], accs[i]);
                    accs[i] = Some(Opnd::Val(d));
                }
                if !two_ahead && ci + 1 == nch / 2 {
                    if j + 1 < j1 && k_q[(j + 1) as usize].is_none() {
                        k_q[(j + 1) as usize] = Some(load_k_j(b, j + 1));
                    } else if j + 1 == j1 && next_sub_kbase.is_some() && next_sub_j0.is_none() {
                        next_sub_j0 = Some(self.load_k_j_at(b, slot, next_sub_kbase.unwrap(), 0, 0));
                    }
                }
            }
            for i in 0..nt_q {
                s[i].push(match accs[i] {
                    Some(Opnd::Val(v)) => v,
                    _ => unreachable!(),
                });
            }
            if two_ahead && j + 2 < j1 && k_q[(j + 2) as usize].is_none() {
                k_q[(j + 2) as usize] = Some(load_k_j(b, j + 2));
            } else if !two_ahead && j + 1 < j1 && k_q[(j + 1) as usize].is_none() {
                k_q[(j + 1) as usize] = Some(load_k_j(b, j + 1));
            }
        }
        (s, next_sub_j0)
    }

    fn emit_qk_sub(&self, b: &mut FnBuilder, slot: &SlotIdx, sub: i32) -> Vec<Vec<ValueId>> {
        let kbase = self.slot_kbase(b, slot);
        self.emit_qk_sub_range_at(b, slot, kbase, sub, 0..4)
    }

    fn load_k_sub_all_at(&self, b: &mut FnBuilder, slot: &SlotIdx, kbase: ValueId, sub: i32) -> Vec<Vec<ValueId>> {
        (0..4i32).map(|j| self.load_k_j_at(b, slot, kbase, sub, j)).collect()
    }

    fn load_v_sub_sg_at(&self, b: &mut FnBuilder, slot: &SlotIdx, vbase: ValueId, sub: i32, sg: i32) -> Vec<ValueId> {
        let sub_off = sub * 64 * self.vrow;
        let e = sg / 2;
        let nt_base = (sg % 2) * 4;
        self.read_kv_slot(b, slot, |b| {
            (0..4i32)
                .map(|sc| {
                    let nt = nt_base + sc;
                    let halves: Vec<Opnd> = (0..2i32)
                        .map(|h| {
                            let off = sub_off + 16 * (2 * e + h) * self.vrow + 32 * nt;
                            let a = if off == 0 { vbase } else { b.add_i32(vbase, Opnd::I32(off)) };
                            Opnd::Val(b.load_lds_tr16_b128(a))
                        })
                        .collect();
                    b.frag_cat(&halves)
                })
                .collect()
        })
    }

    fn load_v_sub_sg(&self, b: &mut FnBuilder, slot: &SlotIdx, sub: i32, sg: i32) -> Vec<ValueId> {
        let vbase = self.slot_vbase(b, slot);
        self.load_v_sub_sg_at(b, slot, vbase, sub, sg)
    }

    fn emit_qk_tile_from_k(&self, b: &mut FnBuilder, k_all: &[Vec<ValueId>], i: usize) -> Vec<ValueId> {
        let nch = self.nchunk();
        let kind_qk = if self.cfg.fp8 { WmmaKind::Fp8_16x16x64 } else { WmmaKind::Bf16_16x16x32 };
        (0..4usize)
            .map(|j| {
                let mut acc: Option<Opnd> = None;
                for ci in 0..nch {
                    let d = b.wmma(kind_qk, k_all[j][ci], self.q[i][ci], acc);
                    acc = Some(Opnd::Val(d));
                }
                match acc {
                    Some(Opnd::Val(v)) => v,
                    _ => unreachable!(),
                }
            })
            .collect()
    }

    /// Non-transcendental pre-exp half of Softmax (`tree_max` + `pk_mul` + `pk_add` -> `(m_new, dm, d32, sparse_x)`).
    /// Zero `v_exp_f32` instructions -> 100% co-executable inside `Bf16_16x16x32` WMMAs with zero `FeatureTransCoexecutionHazard` `v_nop`s!
    fn emit_sm_pre_exp(
        &self,
        b: &mut FnBuilder,
        s: &[Vec<ValueId>],
        kb: ValueId,
        tile_ok: Option<ValueId>,
        i: usize,
    ) -> (ValueId, ValueId, Vec<ValueId>, Option<Vec<ValueId>>) {
        let c = self.cfg;
        let (m, g) = (self.m, self.g);
        let neg = b.c_f32(-1.0e30);
        let zf = b.c_f32(0.0);
        let keyl = b.bind_i32(ev(kb) + ev(g) * 8);
        let pk_sc = b.let_(Op::Frag2Dup(Opnd::Val(self.cscale)));
        let vars = &self.vars;
        if (!c.causal || self.force_unmasked) && !c.sparse && !c.fp8 && (self.bn128 || c.nw == 8) {
            // BF16 `bn128` fused `v_pk_fma_f32`: saves 16 `v_pk_mul_f32`s + 32 live `vps` VGPRs per Q-tile!
            let mut sps: Vec<ValueId> = Vec::with_capacity(16);
            let mut raw: Vec<ValueId> = Vec::with_capacity(32);
            for j in 0..4usize {
                for k in 0..4u8 {
                    let sp = b.frag_slice(Opnd::Val(s[i][j]), 2 * k, 2);
                    let r0 = b.frag_slice(Opnd::Val(sp), 0, 1);
                    let r1 = b.frag_slice(Opnd::Val(sp), 1, 1);
                    raw.push(f32_of(b, r0));
                    raw.push(f32_of(b, r1));
                    sps.push(sp);
                }
            }
            let mx_r = tree_max_f32(b, &raw);
            let mo_r = b.permlane_xor(mx_r, 16, 32);
            let mof_r = b.let_(Op::BitcastF32(Opnd::Val(mo_r)));
            let mt_r = b.max_f32(mx_r, mof_r);
            let mt = b.mul_f32(mt_r, self.cscale);
            let m_old = Opnd::Var(vars[PF_VARS * i]);
            let thr = b.add_f32(m_old, Opnd::F32(8.0));
            let jump = b.cmp(CmpPred::Gt, CmpTy::F32, mt, Opnd::Val(thr));
            let m_cand = b.max_f32(m_old, mt);
            let m_new = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(jump), a: Opnd::Val(m_cand), b: m_old });
            let dm = b.sub_f32(m_old, m_new);
            let neg_m = b.sub_f32(zf, m_new);
            let pk_nm = b.let_(Op::Frag2Dup(Opnd::Val(neg_m)));
            let mut d32: Vec<ValueId> = Vec::with_capacity(32);
            for sp in sps {
                let dp = b.pk_fma_f32(sp, pk_sc, pk_nm);
                let dp0 = b.frag_slice(Opnd::Val(dp), 0, 1);
                let dp1 = b.frag_slice(Opnd::Val(dp), 1, 1);
                d32.push(f32_of(b, dp0));
                d32.push(f32_of(b, dp1));
            }
            (m_new, dm, d32, None)
        } else if (!c.causal || self.force_unmasked) && !c.sparse {
            // Multiply by `pk_sc` BEFORE `tree_max_f32` so negative `cscale` (`scale * q_scale * k_scale < 0`) never inverts `max`!
            let mut scaled: Vec<ValueId> = Vec::with_capacity(32);
            let mut vps: Vec<ValueId> = Vec::with_capacity(16);
            for j in 0..4usize {
                for k in 0..4u8 {
                    let sp = b.frag_slice(Opnd::Val(s[i][j]), 2 * k, 2);
                    let vp = b.pk_mul_f32(sp, pk_sc);
                    let v0 = b.frag_slice(Opnd::Val(vp), 0, 1);
                    let v1 = b.frag_slice(Opnd::Val(vp), 1, 1);
                    scaled.push(f32_of(b, v0));
                    scaled.push(f32_of(b, v1));
                    vps.push(vp);
                }
            }
            let mx = tree_max_f32(b, &scaled);
            let mo = b.permlane_xor(mx, 16, 32);
            let mof = b.let_(Op::BitcastF32(Opnd::Val(mo)));
            let mt = b.max_f32(mx, mof);
            let m_old = Opnd::Var(vars[PF_VARS * i]);
            let m_new = if !c.fp8 && self.bn128 {
                let thr = b.add_f32(m_old, Opnd::F32(8.0));
                let jump = b.cmp(CmpPred::Gt, CmpTy::F32, mt, Opnd::Val(thr));
                let m_cand = b.max_f32(m_old, mt);
                b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(jump), a: Opnd::Val(m_cand), b: m_old })
            } else {
                b.max_f32(m_old, mt)
            };
            let dm = b.sub_f32(m_old, m_new);
            let neg_m = b.sub_f32(zf, m_new);
            let pk_nm = b.let_(Op::Frag2Dup(Opnd::Val(neg_m)));
            let mut d32: Vec<ValueId> = Vec::with_capacity(32);
            for vp in vps {
                let dp = b.pk_add_f32(vp, pk_nm);
                let dp0 = b.frag_slice(Opnd::Val(dp), 0, 1);
                let dp1 = b.frag_slice(Opnd::Val(dp), 1, 1);
                d32.push(f32_of(b, dp0));
                d32.push(f32_of(b, dp1));
            }
            (m_new, dm, d32, None)
        } else if c.causal && !c.sparse {
            let qrow = b.add_i32(self.qw[i], Opnd::Val(m));
            let rem = b.bind_i32(ev(qrow) - ev(keyl));
            let neg_bits = b.let_(Op::BitcastI32(Opnd::Val(neg)));
            let mut x_f: Vec<ValueId> = Vec::with_capacity(32);
            let mut x_pairs: Vec<ValueId> = Vec::with_capacity(16);
            for j in 0..4i32 {
                for k in 0..4u8 {
                    let sp = b.frag_slice(Opnd::Val(s[i][j as usize]), 2 * k, 2);
                    let vp = b.pk_mul_f32(sp, pk_sc);
                    let mut u_pair = [neg_bits; 2];
                    for sub in 0..2u8 {
                        let off = 16 * j + (2 * k + sub) as i32;
                        let vi = b.frag_slice(Opnd::Val(vp), sub, 1);
                        let le = b.cmp(CmpPred::Ge, CmpTy::I32, rem, Opnd::I32(off));
                        let ui = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(le), a: Opnd::Val(vi), b: Opnd::Val(neg_bits) });
                        u_pair[sub as usize] = ui;
                        x_f.push(f32_of(b, ui));
                    }
                    x_pairs.push(b.frag2(u_pair[0], u_pair[1]));
                }
            }
            let mx = tree_max_f32(b, &x_f);
            let mo = b.permlane_xor(mx, 16, 32);
            let mof = b.let_(Op::BitcastF32(Opnd::Val(mo)));
            let mt = b.max_f32(mx, mof);
            let m_old = Opnd::Var(vars[PF_VARS * i]);
            let m_new = if !c.fp8 && self.bn128 {
                let thr = b.add_f32(m_old, Opnd::F32(8.0));
                let jump = b.cmp(CmpPred::Gt, CmpTy::F32, mt, Opnd::Val(thr));
                let m_cand = b.max_f32(m_old, mt);
                b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(jump), a: Opnd::Val(m_cand), b: m_old })
            } else {
                b.max_f32(m_old, mt)
            };
            let dm = b.sub_f32(m_old, m_new);
            let neg_m = b.sub_f32(zf, m_new);
            let pk_nm = b.let_(Op::Frag2Dup(Opnd::Val(neg_m)));
            let mut d32: Vec<ValueId> = Vec::with_capacity(32);
            for &xp in &x_pairs {
                let dp = b.pk_add_f32(xp, pk_nm);
                let dp0 = b.frag_slice(Opnd::Val(dp), 0, 1);
                let dp1 = b.frag_slice(Opnd::Val(dp), 1, 1);
                d32.push(f32_of(b, dp0));
                d32.push(f32_of(b, dp1));
            }
            (m_new, dm, d32, None)
        } else {
            let qrow = b.add_i32(self.qw[i], Opnd::Val(m));
            let mut x: Vec<ValueId> = Vec::with_capacity(32);
            for j in 0..4i32 {
                for k in 0..4u8 {
                    let sp = b.frag_slice(Opnd::Val(s[i][j as usize]), 2 * k, 2);
                    let vp = b.pk_mul_f32(sp, pk_sc);
                    for sub in 0..2u8 {
                        let r = 2 * k + sub;
                        let vi = b.frag_slice(Opnd::Val(vp), sub, 1);
                        let v = f32_of(b, vi);
                        let mut ok: Option<ValueId> = tile_ok;
                        if c.causal {
                            let key = b.add_i32(keyl, Opnd::I32(16 * j + r as i32));
                            let le = match ok {
                                None => b.cmp(CmpPred::Le, CmpTy::I32, key, qrow),
                                Some(o) => {
                                    let big = b.c_i32(i32::MAX);
                                    let k2 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(o), a: Opnd::Val(key), b: Opnd::Val(big) });
                                    b.cmp(CmpPred::Le, CmpTy::I32, k2, qrow)
                                }
                            };
                            ok = Some(le);
                        }
                        match ok {
                            Some(o) => x.push(b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(o), a: Opnd::Val(v), b: Opnd::Val(neg) })),
                            None => x.push(v),
                        }
                    }
                }
            }
            let mx = tree_max_f32(b, &x);
            let mo = b.permlane_xor(mx, 16, 32);
            let mof = b.let_(Op::BitcastF32(Opnd::Val(mo)));
            let mt = b.max_f32(mx, mof);
            let m_old = Opnd::Var(vars[PF_VARS * i]);
            let m_new = b.max_f32(m_old, mt);
            let dm = b.sub_f32(m_old, m_new);
            let neg_m = b.sub_f32(zf, m_new);
            let pk_nm = b.let_(Op::Frag2Dup(Opnd::Val(neg_m)));
            let mut d32: Vec<ValueId> = Vec::with_capacity(32);
            for k in 0..16usize {
                let u0 = b.let_(Op::BitcastI32(Opnd::Val(x[2 * k])));
                let u1 = b.let_(Op::BitcastI32(Opnd::Val(x[2 * k + 1])));
                let xp = b.frag2(u0, u1);
                let dp = b.pk_add_f32(xp, pk_nm);
                let dp0 = b.frag_slice(Opnd::Val(dp), 0, 1);
                let dp1 = b.frag_slice(Opnd::Val(dp), 1, 1);
                d32.push(f32_of(b, dp0));
                d32.push(f32_of(b, dp1));
            }
            (m_new, dm, d32, tile_ok.map(|_| x))
        }
    }

    /// Transcendental-only burst (`alpha = exp2(dm)` + `p[0..32] = exp2(d32[0..32])`).
    fn emit_sm_exp_only(&self, b: &mut FnBuilder, dm: ValueId, d32: &[ValueId]) -> (ValueId, Vec<ValueId>) {
        let alpha = b.exp2_f32(dm);
        let p: Vec<ValueId> = d32.iter().map(|&d| b.exp2_f32(d)).collect();
        (alpha, p)
    }

    fn emit_rescale_range_unlikely(&self, b: &mut FnBuilder, start_i: usize, alphas: &[ValueId]) {
        let mut min_u = b.bitcast_i32(Opnd::Val(alphas[0]));
        for &a in &alphas[1..] {
            let u = b.bitcast_i32(Opnd::Val(a));
            min_u = b.min_i32(Opnd::Val(min_u), Opnd::Val(u));
        }
        let ch = b.cmp(CmpPred::Lt, CmpTy::I32, min_u, Opnd::I32(0x3f80_0000));
        let any = b.let_(Op::AnyLane(Opnd::Val(ch)));
        b.begin_if_unlikely(any);
        for (k, &a) in alphas.iter().enumerate() {
            self.emit_rescale_o(b, start_i + k, a);
        }
        b.end_if();
    }

    fn emit_rescale_pair_unlikely(&self, b: &mut FnBuilder, a0: ValueId, a1: ValueId) {
        self.emit_rescale_range_unlikely(b, 0, &[a0, a1]);
    }

    /// Non-transcendental post-exp half of Softmax (`tree_sum` + `cvt_pk_bf16` + `set_var(m, l)`).
    fn emit_sm_post_exp(
        &self,
        b: &mut FnBuilder,
        m_new: ValueId,
        alpha: ValueId,
        mut p: Vec<ValueId>,
        sparse_x: Option<Vec<ValueId>>,
        i: usize,
    ) -> Vec<ValueId> {
        let c = self.cfg;
        let zf = b.c_f32(0.0);
        if let Some(x) = sparse_x {
            for r in 0..32 {
                let o = b.cmp(CmpPred::Gt, CmpTy::F32, x[r], Opnd::F32(-1.0e29));
                p[r] = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(o), a: Opnd::Val(p[r]), b: Opnd::Val(zf) });
            }
        }
        let vars = &self.vars;
        let p_sum = tree_sum_f32(b, &p);
        let ls_scaled = b.mul_f32(Opnd::Var(vars[PF_VARS * i + 1]), alpha);
        let lsum = b.add_f32(ls_scaled, p_sum);
        let pa: Vec<ValueId> = if c.fp8 {
            let mut dws: Vec<Opnd> = Vec::new();
            for j in 0..4usize {
                let p0 = b.cvt_pk_fp8x4_f32(p[8 * j], p[8 * j + 1], p[8 * j + 2], p[8 * j + 3]);
                let p1 = b.cvt_pk_fp8x4_f32(p[8 * j + 4], p[8 * j + 5], p[8 * j + 6], p[8 * j + 7]);
                dws.push(Opnd::Val(p0));
                dws.push(Opnd::Val(p1));
            }
            vec![b.frag_cat(&dws)]
        } else {
            (0..2usize)
                .map(|e| {
                    let dws: Vec<Opnd> = (0..8usize)
                        .map(|dw| {
                            let blk = 2 * e + dw / 4;
                            let r0 = 2 * (dw % 4);
                            Opnd::Val(b.cvt_pk_bf16_f32(p[8 * blk + r0], p[8 * blk + r0 + 1]))
                        })
                        .collect();
                    b.frag_cat(&dws)
                })
                .collect()
        };
        b.set_var(vars[PF_VARS * i], Opnd::Val(m_new));
        b.set_var(vars[PF_VARS * i + 1], Opnd::Val(lsum));
        pa
    }

    fn emit_sm_prep_tile(&self, b: &mut FnBuilder, s: &[Vec<ValueId>], kb: ValueId, tile_ok: Option<ValueId>, i: usize) -> (ValueId, Vec<ValueId>) {
        let (m_new, dm, d32, sx) = self.emit_sm_pre_exp(b, s, kb, tile_ok, i);
        let (alpha, p) = self.emit_sm_exp_only(b, dm, &d32);
        let pa = self.emit_sm_post_exp(b, m_new, alpha, p, sx, i);
        (alpha, pa)
    }

    fn emit_bn128_slot(&mut self, b: &mut FnBuilder, slot: &SlotIdx, key0: &amdgpu_dsl::I32, next_slot: Option<&SlotIdx>) {
        let nt_q = self.tiles();
        let (kb0, _) = self.key_base(b, key0.clone() >> 6);
        let (kb1, _) = self.key_base(b, (key0.clone() >> 6) + 1);
        // Compute ONE `kbase_slot` + ONE `vbase_slot` VGPR per entire `128`-key slot at the top of `emit_bn128_slot` so Phases 2/3/4
        // issue every `ds_load_b128` / `ds_load_tr16_b128` with constant `offset:imm16` (`<= 48,752`) and ZERO VALU / `0xf9f` drains!
        let kbase_slot = self.slot_kbase(b, slot);
        let vbase_slot = self.slot_vbase(b, slot);
        let kbase_nxt_opt = next_slot.filter(|_| !self.k_seed_vars.is_empty()).map(|nxt| self.slot_kbase(b, nxt));
        let vars = self.vars.clone();

        if self.cfg.nw == 4 && nt_q == 4 {
            let mut k_next: Option<Vec<Vec<ValueId>>> = None;
            for (sub, kb) in [(0i32, kb0), (1i32, kb1)] {
                let (k_all, s_lo) = b.weave_region("pf_co", |b| {
                    let k_all = k_next.take().unwrap_or_else(|| self.load_k_sub_all_at(b, slot, kbase_slot, sub));
                    let s0 = self.emit_qk_tile_from_k(b, &k_all, 0);
                    let s1 = self.emit_qk_tile_from_k(b, &k_all, 1);
                    (k_all, [s0, s1])
                });
                let (s_hi, sm_lo) = b.weave_region("pf_co", |b| {
                    let s2 = self.emit_qk_tile_from_k(b, &k_all, 2);
                    let s3 = self.emit_qk_tile_from_k(b, &k_all, 3);
                    let s_wrap = [s_lo[0].clone(), s_lo[1].clone(), Vec::new(), Vec::new()];
                    let sm0 = self.emit_sm_prep_tile(b, &s_wrap, kb, None, 0);
                    let sm1 = self.emit_sm_prep_tile(b, &s_wrap, kb, None, 1);
                    ([s2, s3], [sm0, sm1])
                });
                self.emit_rescale_range_unlikely(b, 0, &[sm_lo[0].0, sm_lo[1].0]);
                let (fvs, sm_hi) = b.weave_region("pf_co", |b| {
                    let fvs: [Vec<ValueId>; 4] = std::array::from_fn(|sg| self.load_v_sub_sg_at(b, slot, vbase_slot, sub, sg as i32));
                    for sg in 0..4usize {
                        let e = sg / 2;
                        let nt_base = (sg % 2) * 4;
                        for i in 0..2usize {
                            for sc in 0..4usize {
                                let nt = nt_base + sc;
                                let o = vars[PF_VARS * i + 2 + nt];
                                let d = b.wmma(WmmaKind::Bf16_16x16x32, fvs[sg][sc], sm_lo[i].1[e], Some(Opnd::Var(o)));
                                b.set_var(o, Opnd::Val(d));
                            }
                        }
                    }
                    let s_wrap = [Vec::new(), Vec::new(), s_hi[0].clone(), s_hi[1].clone()];
                    let sm2 = self.emit_sm_prep_tile(b, &s_wrap, kb, None, 2);
                    let sm3 = self.emit_sm_prep_tile(b, &s_wrap, kb, None, 3);
                    (fvs, [sm2, sm3])
                });
                self.emit_rescale_range_unlikely(b, 2, &[sm_hi[0].0, sm_hi[1].0]);
                k_next = b.weave_region("pf_co", |b| {
                    let kn = if sub == 0 { Some(self.load_k_sub_all_at(b, slot, kbase_slot, 1)) } else { None };
                    for sg in 0..4usize {
                        let e = sg / 2;
                        let nt_base = (sg % 2) * 4;
                        for (idx, i) in (2..4usize).enumerate() {
                            for sc in 0..4usize {
                                let nt = nt_base + sc;
                                let o = vars[PF_VARS * i + 2 + nt];
                                let d = b.wmma(WmmaKind::Bf16_16x16x32, fvs[sg][sc], sm_hi[idx].1[e], Some(Opnd::Var(o)));
                                b.set_var(o, Opnd::Val(d));
                            }
                        }
                    }
                    kn
                });
            }
            return;
        }

        if self.cfg.nw == 4 && nt_q == 2 {
            let nch = self.nchunk();
            let (k0_all, s0_0) = b.weave_region("pf_co", |b| {
                let mut k0_all = Vec::with_capacity(4);
                if !self.k_seed_vars.is_empty() {
                    let n_seed_j = self.k_seed_vars.len() / nch;
                    for sj in 0..n_seed_j {
                        let seeded: Vec<ValueId> = self.k_seed_vars[sj * nch..(sj + 1) * nch]
                            .iter()
                            .map(|&v| b.frag_slice(Opnd::Var(v), 0, 8))
                            .collect();
                        k0_all.push(seeded);
                    }
                    for j in n_seed_j as i32..4i32 {
                        k0_all.push(self.load_k_j_at(b, slot, kbase_slot, 0, j));
                    }
                } else {
                    k0_all = self.load_k_sub_all_at(b, slot, kbase_slot, 0);
                }
                let s0_0 = self.emit_qk_tile_from_k(b, &k0_all, 0);
                (k0_all, s0_0)
            });
            let (s0_1, m0_0, a0_0, p0_0, sx0_0, k1_all) = b.weave_region("pf_co", |b| {
                let s0_1 = self.emit_qk_tile_from_k(b, &k0_all, 1);
                let s_wrap0 = [s0_0, Vec::new()];
                let (m0_0, dm0_0, d32_0_0, sx0_0) = self.emit_sm_pre_exp(b, &s_wrap0, kb0, None, 0);
                let (a0_0, p0_0) = self.emit_sm_exp_only(b, dm0_0, &d32_0_0);
                let k1_all = self.load_k_sub_all_at(b, slot, kbase_slot, 1);
                (s0_1, m0_0, a0_0, p0_0, sx0_0, k1_all)
            });
            let (s1_0, pas0_0, fvs0) = b.weave_region("pf_co", |b| {
                let s1_0 = self.emit_qk_tile_from_k(b, &k1_all, 0);
                let pas0_0 = self.emit_sm_post_exp(b, m0_0, a0_0, p0_0, sx0_0, 0);
                let fvs0: [Vec<ValueId>; 4] = std::array::from_fn(|sg| self.load_v_sub_sg_at(b, slot, vbase_slot, 0, sg as i32));
                (s1_0, pas0_0, fvs0)
            });
            let (s1_1, m0_1, a0_1, p0_1, sx0_1) = b.weave_region("pf_co", |b| {
                let s1_1 = self.emit_qk_tile_from_k(b, &k1_all, 1);
                let s_wrap1 = [Vec::new(), s0_1];
                let (m0_1, dm0_1, d32_0_1, sx0_1) = self.emit_sm_pre_exp(b, &s_wrap1, kb0, None, 1);
                let (a0_1, p0_1) = self.emit_sm_exp_only(b, dm0_1, &d32_0_1);
                (s1_1, m0_1, a0_1, p0_1, sx0_1)
            });
            self.emit_rescale_pair_unlikely(b, a0_0, a0_1);
            let pas0_1 = b.weave_region("pf_co", |b| {
                let pas0_1 = self.emit_sm_post_exp(b, m0_1, a0_1, p0_1, sx0_1, 1);
                for sg in 0..4usize {
                    let e = sg / 2;
                    let nt_base = (sg % 2) * 4;
                    for sub in 0..4usize {
                        let nt = nt_base + sub;
                        let o = vars[2 + nt];
                        let d = b.wmma(WmmaKind::Bf16_16x16x32, fvs0[sg][sub], pas0_0[e], Some(Opnd::Var(o)));
                        b.set_var(o, Opnd::Val(d));
                    }
                }
                pas0_1
            });
            let (sm1_0, m1_1, a1_1, d32_1_1, sx1_1, fvs1) = b.weave_region("pf_co", |b| {
                let s1_wrap0 = [s1_0, Vec::new()];
                let sm1_0 = self.emit_sm_prep_tile(b, &s1_wrap0, kb1, None, 0);
                let s1_wrap1 = [Vec::new(), s1_1];
                let (m1_1, dm1_1, d32_1_1, sx1_1) = self.emit_sm_pre_exp(b, &s1_wrap1, kb1, None, 1);
                let a1_1 = b.exp2_f32(dm1_1);
                let fvs1: [Vec<ValueId>; 4] = std::array::from_fn(|sg| self.load_v_sub_sg_at(b, slot, vbase_slot, 1, sg as i32));
                for sg in 0..4usize {
                    let e = sg / 2;
                    let nt_base = (sg % 2) * 4;
                    for sub in 0..4usize {
                        let nt = nt_base + sub;
                        let o = vars[PF_VARS + 2 + nt];
                        let d = b.wmma(WmmaKind::Bf16_16x16x32, fvs0[sg][sub], pas0_1[e], Some(Opnd::Var(o)));
                        b.set_var(o, Opnd::Val(d));
                    }
                }
                (sm1_0, m1_1, a1_1, d32_1_1, sx1_1, fvs1)
            });
            self.emit_rescale_pair_unlikely(b, sm1_0.0, a1_1);
            let pas1_1 = b.weave_region("pf_co", |b| {
                let p1_1: Vec<ValueId> = d32_1_1.iter().map(|&d| b.exp2_f32(d)).collect();
                let pas1_1 = self.emit_sm_post_exp(b, m1_1, a1_1, p1_1, sx1_1, 1);
                for sg in 0..4usize {
                    let e = sg / 2;
                    let nt_base = (sg % 2) * 4;
                    for sub in 0..4usize {
                        let nt = nt_base + sub;
                        let o = vars[2 + nt];
                        let d = b.wmma(WmmaKind::Bf16_16x16x32, fvs1[sg][sub], sm1_0.1[e], Some(Opnd::Var(o)));
                        b.set_var(o, Opnd::Val(d));
                    }
                }
                pas1_1
            });
            if let (Some(nxt), Some(kbase_nxt)) = (next_slot.filter(|_| !self.k_seed_vars.is_empty()), kbase_nxt_opt) {
                let n_seed_j = (self.k_seed_vars.len() / nch) as i32;
                b.wait_lds(0);
                b.wait_tensor(2);
                b.barrier_signal(-1);
                b.weave_region("pf_co", |b| {
                    for sg in 0..1usize {
                        let e = sg / 2;
                        let nt_base = (sg % 2) * 4;
                        for sub in 0..4usize {
                            let nt = nt_base + sub;
                            let o = vars[PF_VARS + 2 + nt];
                            let d = b.wmma(WmmaKind::Bf16_16x16x32, fvs1[sg][sub], pas1_1[e], Some(Opnd::Var(o)));
                            b.set_var(o, Opnd::Val(d));
                        }
                    }
                });
                b.barrier_wait(-1);
                let k_nxt = b.weave_region("pf_co", |b| {
                    let mut kn = Vec::with_capacity(self.k_seed_vars.len());
                    for sj in 0..n_seed_j {
                        kn.extend(self.load_k_j_at(b, nxt, kbase_nxt, 0, sj));
                    }
                    for sg in 1..4usize {
                        let e = sg / 2;
                        let nt_base = (sg % 2) * 4;
                        for sub in 0..4usize {
                            let nt = nt_base + sub;
                            let o = vars[PF_VARS + 2 + nt];
                            let d = b.wmma(WmmaKind::Bf16_16x16x32, fvs1[sg][sub], pas1_1[e], Some(Opnd::Var(o)));
                            b.set_var(o, Opnd::Val(d));
                        }
                    }
                    b.sched_pattern(&[(amdgpu_dsl::SCHED_DS_READ, 2), (amdgpu_dsl::SCHED_MFMA, 1)], 12);
                    kn
                });
                for (kv_var, &kv_val) in self.k_seed_vars.iter().zip(&k_nxt) {
                    b.set_var(*kv_var, Opnd::Val(kv_val));
                }
            } else {
                b.weave_region("pf_co", |b| {
                    for sg in 0..4usize {
                        let e = sg / 2;
                        let nt_base = (sg % 2) * 4;
                        for sub in 0..4usize {
                            let nt = nt_base + sub;
                            let o = vars[PF_VARS + 2 + nt];
                            let d = b.wmma(WmmaKind::Bf16_16x16x32, fvs1[sg][sub], pas1_1[e], Some(Opnd::Var(o)));
                            b.set_var(o, Opnd::Val(d));
                        }
                    }
                });
            }
            return;
        }

        if nt_q == 2 {
            // Lazy-rescaled + Phase-4-decoupled co-execution pipeline (`m32x8`, `<= 512` VGPRs) with `hi_off = 64,128` (`128`-byte aligned) `KV_LO` / `KV_HI` parity swap:
            // even-parity waves (`SIMD {0,2}`) read `(LO, HI)` while odd-parity waves (`SIMD {1,3}`) read `(HI, LO)` concurrently (`97.0%` = `131,072 / 135,168` lockstep byte pairs straddle a `64 KiB` segment boundary across the 3-slot ring)!
            let (kbase_p0, kbase_p1, vbase_p0, vbase_p1) = self.slot_kv_pair(b, slot);
            let kbase_nxt_p0 = next_slot.filter(|_| !self.k_seed_vars.is_empty()).map(|nxt| self.slot_kv_pair(b, nxt).0);
            let (kb_p0, kb_p1) = if let Some(w_par) = self.w_par.filter(|_| self.hi_off > 0 && (!self.cfg.causal || self.force_unmasked)) {
                (
                    b.bind_i32(ev(kb0) + ev(w_par) * 64),
                    b.bind_i32(ev(kb0) + (amdgpu_dsl::I32::c(1) - ev(w_par)) * 64),
                )
            } else {
                (kb0, kb1)
            };
            let (s0, k1_seed) = b.weave_region("pf_co", |b| self.emit_qk_sub_range_seeded(b, slot, kbase_p0, 0, 0..4, None, Some(kbase_p1)));
            let (s1, mut v0_q, a0_0, pas0_0, m0_1, a0_1, d32_0_1, sx0_1) = b.weave_region("pf_co", |b| {
                let (s1, _) = self.emit_qk_sub_range_seeded(b, slot, kbase_p1, 0, 0..4, k1_seed, None);
                let v0_q: [Option<Vec<ValueId>>; 4] = [Some(self.load_v_sub_sg_at(b, slot, vbase_p0, 0, 0)), None, None, None];
                let (a0_0, pas0_0) = self.emit_sm_prep_tile(b, &s0, kb_p0, None, 0);
                let (m0_1, dm0_1, d32_0_1, sx0_1) = self.emit_sm_pre_exp(b, &s0, kb_p0, None, 1);
                let a0_1 = b.exp2_f32(dm0_1);
                (s1, v0_q, a0_0, pas0_0, m0_1, a0_1, d32_0_1, sx0_1)
            });
            self.emit_rescale_pair_unlikely(b, a0_0, a0_1);

            let (mut v1_q, a1_0, pas1_0, m1_1, a1_1, d32_1_1, sx1_1) = b.weave_region("pf_co", |b| {
                let p0_1: Vec<ValueId> = d32_0_1.iter().map(|&d| b.exp2_f32(d)).collect();
                let pas0_1 = self.emit_sm_post_exp(b, m0_1, a0_1, p0_1, sx0_1, 1);
                let (a1_0, pas1_0) = self.emit_sm_prep_tile(b, &s1, kb_p1, None, 0);
                let (m1_1, dm1_1, d32_1_1, sx1_1) = self.emit_sm_pre_exp(b, &s1, kb_p1, None, 1);
                let a1_1 = b.exp2_f32(dm1_1);
                let pas0 = [pas0_0, pas0_1];
                let mut v1_q: [Option<Vec<ValueId>>; 4] = [None, None, None, None];
                for sg in 0..4i32 {
                    let fvs = v0_q[sg as usize].take().unwrap();
                    if sg + 1 < 4 {
                        v0_q[(sg + 1) as usize] = Some(self.load_v_sub_sg_at(b, slot, vbase_p0, 0, sg + 1));
                    } else {
                        v1_q[0] = Some(self.load_v_sub_sg_at(b, slot, vbase_p1, 0, 0));
                    }
                    let e = (sg / 2) as usize;
                    let nt_base = ((sg % 2) * 4) as usize;
                    for i in 0..2usize {
                        for sub in 0..4usize {
                            let nt = nt_base + sub;
                            let o = vars[PF_VARS * i + 2 + nt];
                            let d = b.wmma(WmmaKind::Bf16_16x16x32, fvs[sub], pas0[i][e], Some(Opnd::Var(o)));
                            b.set_var(o, Opnd::Val(d));
                        }
                    }
                }
                (v1_q, a1_0, pas1_0, m1_1, a1_1, d32_1_1, sx1_1)
            });
            self.emit_rescale_pair_unlikely(b, a1_0, a1_1);

            if let (Some(nxt), Some(kbase_nxt)) = (next_slot.filter(|_| !self.k_seed_vars.is_empty()), kbase_nxt_p0) {
                let fvs3 = b.weave_region("pf_co", |b| {
                    let p1_1: Vec<ValueId> = d32_1_1.iter().map(|&d| b.exp2_f32(d)).collect();
                    let pas1_1 = self.emit_sm_post_exp(b, m1_1, a1_1, p1_1, sx1_1, 1);
                    let pas1 = [pas1_0, pas1_1];
                    let mut fvs2_saved = Vec::new();
                    let mut fvs3_saved = Vec::new();
                    for sg in 0..2i32 {
                        let fvs = v1_q[sg as usize].take().unwrap();
                        v1_q[(sg + 1) as usize] = Some(self.load_v_sub_sg_at(b, slot, vbase_p1, 0, sg + 1));
                        if sg == 1 {
                            fvs2_saved = v1_q[2].take().unwrap();
                            fvs3_saved = self.load_v_sub_sg_at(b, slot, vbase_p1, 0, 3);
                        }
                        let e = (sg / 2) as usize;
                        let nt_base = ((sg % 2) * 4) as usize;
                        for i in 0..2usize {
                            for sub in 0..4usize {
                                let nt = nt_base + sub;
                                let o = vars[PF_VARS * i + 2 + nt];
                                let d = b.wmma(WmmaKind::Bf16_16x16x32, fvs[sub], pas1[i][e], Some(Opnd::Var(o)));
                                b.set_var(o, Opnd::Val(d));
                            }
                        }
                    }
                    (fvs2_saved, fvs3_saved, [pas1[0][1], pas1[1][1]])
                });
                b.wait_lds(0);
                b.wait_tensor(2);
                b.barrier_signal(-1);
                b.weave_region("pf_co", |b| {
                    for i in 0..2usize {
                        for sub in 0..4usize {
                            let o = vars[PF_VARS * i + 2 + sub];
                            let d = b.wmma(WmmaKind::Bf16_16x16x32, fvs3.0[sub], fvs3.2[i], Some(Opnd::Var(o)));
                            b.set_var(o, Opnd::Val(d));
                        }
                    }
                });
                b.barrier_wait(-1);
                let k_nxt = b.weave_region("pf_co", |b| {
                    let kn = self.load_k_j_at(b, nxt, kbase_nxt, 0, 0);
                    for i in 0..2usize {
                        for sub in 0..4usize {
                            let o = vars[PF_VARS * i + 2 + 4 + sub];
                            let d = b.wmma(WmmaKind::Bf16_16x16x32, fvs3.1[sub], fvs3.2[i], Some(Opnd::Var(o)));
                            b.set_var(o, Opnd::Val(d));
                        }
                    }
                    b.sched_pattern(&[(amdgpu_dsl::SCHED_DS_READ, 2), (amdgpu_dsl::SCHED_MFMA, 1)], 8);
                    kn
                });
                for (kv_var, &kv_val) in self.k_seed_vars.iter().zip(&k_nxt) {
                    b.set_var(*kv_var, Opnd::Val(kv_val));
                }
            } else {
                b.weave_region("pf_co", |b| {
                    let p1_1: Vec<ValueId> = d32_1_1.iter().map(|&d| b.exp2_f32(d)).collect();
                    let pas1_1 = self.emit_sm_post_exp(b, m1_1, a1_1, p1_1, sx1_1, 1);
                    let pas1 = [pas1_0, pas1_1];
                    for sg in 0..4i32 {
                        let fvs = v1_q[sg as usize].take().unwrap();
                        if sg + 1 < 4 {
                            v1_q[(sg + 1) as usize] = Some(self.load_v_sub_sg_at(b, slot, vbase_p1, 0, sg + 1));
                        }
                        let e = (sg / 2) as usize;
                        let nt_base = ((sg % 2) * 4) as usize;
                        for i in 0..2usize {
                            for sub in 0..4usize {
                                let nt = nt_base + sub;
                                let o = vars[PF_VARS * i + 2 + nt];
                                let d = b.wmma(WmmaKind::Bf16_16x16x32, fvs[sub], pas1[i][e], Some(Opnd::Var(o)));
                                b.set_var(o, Opnd::Val(d));
                            }
                        }
                    }
                });
            }
            return;
        }

        // Phase 1 (`pf_co`): `s0 = QK(sub 0)` (`24 * nt_q` WMMAs + rolling `K0` `ds_load_b128`s).
        let s0 = b.weave_region("pf_co", |b| self.emit_qk_sub_range_at(b, slot, kbase_slot, 0, 0..4));

        // Phase 2 (`pf_co`): `s1 = QK(sub 1)` (`24 * nt_q` WMMAs!) co-executes `Softmax(sub 0) + Rescale(O *= alpha_0)` + `V(sub 0, sg=0)`!
        let (s1, mut v0_q, pas0) = b.weave_region("pf_co", |b| {
            let s1 = self.emit_qk_sub_range_at(b, slot, kbase_slot, 1, 0..4);
            let mut v0_q: [Option<Vec<ValueId>>; 4] = [Some(self.load_v_sub_sg_at(b, slot, vbase_slot, 0, 0)), None, None, None];
            if self.cfg.nw == 4 {
                for sg in 1..4i32 {
                    v0_q[sg as usize] = Some(self.load_v_sub_sg_at(b, slot, vbase_slot, 0, sg));
                }
            }
            let pas0: Vec<Vec<ValueId>> = (0..nt_q).map(|i| self.emit_sm_rescale_tile(b, &s0, kb0, None, i)).collect();
            (s1, v0_q, pas0)
        });

        // Phase 3 (`pf_co`): `PV(sub 0, pas0)` (`16 * nt_q` WMMAs!) co-executes `Softmax_prep(sub 1)` + `V(sub 1)` prefetch!
        let (mut v1_q, sm1) = b.weave_region("pf_co", |b| {
            let sm1: Vec<(ValueId, Vec<ValueId>)> = (0..nt_q).map(|i| self.emit_sm_prep_tile(b, &s1, kb1, None, i)).collect();
            let mut v1_q: [Option<Vec<ValueId>>; 4] = [None, None, None, None];
            for sg in 0..4i32 {
                let fvs = v0_q[sg as usize].take().unwrap();
                if self.cfg.nw != 4 && sg + 1 < 4 {
                    v0_q[(sg + 1) as usize] = Some(self.load_v_sub_sg_at(b, slot, vbase_slot, 0, sg + 1));
                } else if sg == 3 {
                    v1_q[0] = Some(self.load_v_sub_sg_at(b, slot, vbase_slot, 1, 0));
                    if self.cfg.nw == 4 {
                        for s2 in 1..4i32 {
                            v1_q[s2 as usize] = Some(self.load_v_sub_sg_at(b, slot, vbase_slot, 1, s2));
                        }
                    }
                }
                let e = (sg / 2) as usize;
                let nt_base = ((sg % 2) * 4) as usize;
                for i in 0..nt_q {
                    for sub in 0..4usize {
                        let nt = nt_base + sub;
                        let o = vars[PF_VARS * i + 2 + nt];
                        let d = b.wmma(WmmaKind::Bf16_16x16x32, fvs[sub], pas0[i][e], Some(Opnd::Var(o)));
                        b.set_var(o, Opnd::Val(d));
                    }
                }
            }
            (v1_q, sm1)
        });

        // Phase 4 (`pf_co`): `Rescale(O *= alpha_1)` + `PV(sub 1, pas1)`!
        b.weave_region("pf_co", |b| {
            for i in 0..nt_q {
                self.emit_rescale_o(b, i, sm1[i].0);
            }
            for sg in 0..4i32 {
                let fvs = v1_q[sg as usize].take().unwrap();
                if self.cfg.nw != 4 && sg + 1 < 4 {
                    v1_q[(sg + 1) as usize] = Some(self.load_v_sub_sg_at(b, slot, vbase_slot, 1, sg + 1));
                }
                let e = (sg / 2) as usize;
                let nt_base = ((sg % 2) * 4) as usize;
                for i in 0..nt_q {
                    for sub in 0..4usize {
                        let nt = nt_base + sub;
                        let o = vars[PF_VARS * i + 2 + nt];
                        let d = b.wmma(WmmaKind::Bf16_16x16x32, fvs[sub], sm1[i].1[e], Some(Opnd::Var(o)));
                        b.set_var(o, Opnd::Val(d));
                    }
                }
            }
        });
    }

    fn emit_rescale_o(&self, b: &mut FnBuilder, i: usize, alpha: ValueId) {
        let ap = b.let_(Op::Frag2Dup(Opnd::Val(alpha)));
        for nt in 0..8 {
            for r in 0..4u8 {
                b.var_pk_mul(self.vars[PF_VARS * i + 2 + nt], 2 * r, ap);
            }
        }
    }

    fn emit_sm_rescale_tile(&self, b: &mut FnBuilder, s: &[Vec<ValueId>], kb: ValueId, tile_ok: Option<ValueId>, i: usize) -> Vec<ValueId> {
        let (alpha, pa) = self.emit_sm_prep_tile(b, s, kb, tile_ok, i);
        self.emit_rescale_o(b, i, alpha);
        pa
    }
}

impl PipeBody for FastPrefillBody {
    fn stage(&mut self, b: &mut FnBuilder, _role: Role, key0: &amdgpu_dsl::I32, slot: &SlotIdx) {
        let r = self.kv.at(slot);
        let total_rows = if self.bn128 { 128 } else { 64 };
        let nw = self.cfg.nw as i32;
        let rows_w = total_rows / nw;
        let kb = if self.bn128 {
            let n128 = b.bind_i32(ev(self.nblk.unwrap()) >> 1);
            b.bind_i32((key0.clone() >> 7).max(0).min(ev(n128) - 1) * 128)
        } else {
            let t = b.bind_i32(key0.clone() >> 6);
            self.key_base(b, ev(t)).0
        };
        let kslot = b.bind_i32(r.base());
        let koff = b.bind_i32((ev(kb) + ev(self.w) * rows_w) * ev(self.kstride));
        let voff = b.bind_i32((ev(kb) + ev(self.w) * rows_w) * ev(self.vstride));
        let (g1k, g1v) = (self.g1k, self.g1v);
        let (klds, vlds) = if self.hi_off > 0 {
            let half_nw = nw / 2;
            let lg_half = half_nw.trailing_zeros() as i32;
            let sub_k_bytes = 64 * self.krow;
            let w_hi = b.bind_i32(ev(self.w) >> lg_half);
            let w_sub = b.bind_i32(ev(self.w) & (half_nw - 1));
            let k_l = b.bind_i32(ev(kslot) + ev(w_hi) * self.hi_off + ev(w_sub) * (rows_w * self.krow));
            let v_l = b.bind_i32(ev(kslot) + ev(w_hi) * self.hi_off + sub_k_bytes + ev(w_sub) * (rows_w * self.vrow));
            (k_l, v_l)
        } else {
            let slot_k_bytes = total_rows * self.krow;
            (
                b.bind_i32(ev(kslot) + ev(self.w) * (rows_w * self.krow)),
                b.bind_i32(ev(kslot) + slot_k_bytes + ev(self.w) * (rows_w * self.vrow)),
            )
        };
        let g0k = tdm_group0(b, self.pk, koff, Opnd::Val(klds));
        let g0v = tdm_group0(b, self.pv, voff, Opnd::Val(vlds));
        r.write(b, |b| {
            b.tensor_load_to_lds(Opnd::Val(g0k), Opnd::Val(g1k), None, TdmCpol::default());
            b.tensor_load_to_lds(Opnd::Val(g0v), Opnd::Val(g1v), None, TdmCpol::default());
        });
    }

    fn stage_complete(&mut self, b: &mut FnBuilder, _role: Role, _slot: &SlotIdx) {
        let ahead = self.depth as i32 - 2;
        b.wait_tensor((ahead * 2) as u8);
    }

    fn stage_complete_keep(&mut self, b: &mut FnBuilder, _role: Role, _slot: &SlotIdx, keep: u8) {
        b.wait_tensor(keep * 2);
    }

    fn set_ring_depth(&mut self, slots: u8) {
        self.depth = slots;
    }

    fn prologue_compute(&mut self, b: &mut FnBuilder, _role: Role, t0: &TileIt) {
        if self.bn128 && self.tiles() == 2 {
            let n_seed_j = if self.cfg.nw == 4 { 4 } else { 1 };
            let (kbase0, _, _, _) = self.slot_kv_pair(b, &t0.cur);
            self.k_seed_init.clear();
            for sj in 0..n_seed_j {
                self.k_seed_init.extend(self.load_k_j_at(b, &t0.cur, kbase0, 0, sj));
            }
        }
    }

    fn loop_state(&mut self, b: &mut FnBuilder) -> Vec<(DType, Opnd)> {
        let neg = b.c_f32(if !self.cfg.fp8 && (self.bn128 || self.cfg.nw == 8) { -1.0e29 } else { -1.0e30 });
        let zf = b.c_f32(0.0);
        let acc = if self.cfg.fp8 { WmmaKind::Fp8_16x16x64 } else { WmmaKind::Bf16_16x16x32 }.acc_ty();
        let mut v = Vec::new();
        for _ in 0..self.tiles() {
            v.push((DType::F32, Opnd::Val(neg)));
            v.push((DType::F32, Opnd::Val(zf)));
            for _ in 0..8 {
                let z = b.frag_cat(&[Opnd::I32(0); 8]);
                v.push((acc, Opnd::Val(z)));
            }
        }
        for &ks in &self.k_seed_init {
            v.push((DType::Frag8, Opnd::Val(ks)));
        }
        v
    }

    fn bind_state(&mut self, vars: &[VarId]) {
        let n_acc = PF_VARS * self.tiles();
        self.vars = vars[..n_acc].to_vec();
        self.k_seed_vars = vars[n_acc..].to_vec();
    }

    fn window(&mut self, b: &mut FnBuilder, _role: Role, t: &TileIt) {
        if self.bn128 {
            let nxt = t.staged.then_some(&t.next);
            self.emit_bn128_slot(b, &t.cur, &t.key0(), nxt);
            return;
        }

        let c = self.cfg;
        let lane = self.lane;
        let nt_q = self.tiles();
        let kv = self.kv.at(&t.cur);
        let sb = b.bind_i32(kv.base());
        let (kb, tile_ok) = self.key_base(b, t.key0() >> 6);
        let s = self.emit_qk_sub(b, &t.cur, 0);
        let sv = b.bind_i32(ev(sb) + 64 * self.krow);
        let fp8_fvs = if c.fp8 {
            let vl = b.bind_i32((((ev(lane) >> 4) << 3) + (ev(lane) & 3) + (((ev(lane) >> 3) & 1) << 2)) * self.vrow + (((ev(lane) >> 2) & 1) << 3));
            Some(kv.read(b, |b| {
                (0..8i32)
                    .map(|nt| {
                        let a: Vec<ValueId> = (0..4i32).map(|jj| b.bind_i32(ev(sv) + ev(vl) + (16 * jj * self.vrow + 16 * nt))).collect();
                        b.load_lds_tr_b8x4(a[0], a[1], a[2], a[3])
                    })
                    .collect::<Vec<ValueId>>()
            }))
        } else {
            None
        };
        let mut bf16_vq: [Option<Vec<ValueId>>; 4] = [None, None, None, None];
        if !c.fp8 {
            bf16_vq[0] = Some(self.load_v_sub_sg(b, &t.cur, 0, 0));
        }
        let vars = self.vars.clone();
        let pas: Vec<Vec<ValueId>> = (0..nt_q).map(|i| self.emit_sm_rescale_tile(b, &s, kb, tile_ok, i)).collect();
        if c.fp8 {
            let fvs = fp8_fvs.unwrap();
            for i in 0..nt_q {
                for nt in 0..8 {
                    let o = vars[PF_VARS * i + 2 + nt];
                    let d = b.wmma(WmmaKind::Fp8_16x16x64, fvs[nt], pas[i][0], Some(Opnd::Var(o)));
                    b.set_var(o, Opnd::Val(d));
                }
            }
        } else {
            for sg in 0..4i32 {
                let fvs = bf16_vq[sg as usize].take().unwrap();
                let e = (sg / 2) as usize;
                let nt_base = ((sg % 2) * 4) as usize;
                for i in 0..nt_q {
                    for sub in 0..4usize {
                        let nt = nt_base + sub;
                        let o = vars[PF_VARS * i + 2 + nt];
                        let d = b.wmma(WmmaKind::Bf16_16x16x32, fvs[sub], pas[i][e], Some(Opnd::Var(o)));
                        b.set_var(o, Opnd::Val(d));
                    }
                }
                if sg + 1 < 4 {
                    bf16_vq[(sg + 1) as usize] = Some(self.load_v_sub_sg(b, &t.cur, 0, sg + 1));
                }
            }
        }
    }
}

/// The fast prefill kernel of `cfg`: grid `(S / BM, H, B)`, `32 * nw` threads (`nw` wave32), `BM` queries x one head per CTA; the other contracts and the kernel arguments are those of `build_prefill`
/// (S a multiple of BM; sparse: `block_indices` has one row per BM-query block).
pub fn build_prefill_fast(name: &str, cfg: FastPrefillCfg) -> Function {
    assert!(matches!(cfg.qt, 1 | 2 | 4), "fast prefill: 1, 2, or 4 Q tiles per wave");
    assert!(cfg.nw == 4 || cfg.nw == 8, "fast prefill: 4 or 8 waves per CTA");
    let nw = cfg.nw as i32;
    let qt = cfg.qt as usize;
    let bm = cfg.bm();
    let abi = super::PrefillAbi::of(&cfg.as_base());
    let elem = if cfg.fp8 { 1 } else { 2 };
    let (krow, vrow) = (super::PF_HD * elem, super::PF_VD * elem);
    let mut b = FnBuilder::new(name, (32 * nw) as u32);
    b.compile_profile(amdgpu_dsl::CompileProfile::Gemm);
    for (n, o) in [("Q", abi.q), ("K", abi.k), ("V", abi.v), ("O", abi.o), ("LSE", abi.lse)] {
        b.arg(n, DType::Ptr, o, 8);
    }
    if cfg.sparse {
        b.arg("BIDX", DType::Ptr, abi.bidx, 8);
    }
    if cfg.fp8 {
        b.arg("QS", DType::Ptr, abi.qs, 8);
        b.arg("KS", DType::Ptr, abi.ks, 8);
        b.arg("VS", DType::Ptr, abi.vs, 8);
    }
    b.arg("s", DType::I32, abi.s, 4);
    b.arg("h", DType::I32, abi.h, 4);
    b.arg("scale", DType::F32, abi.scale, 4);
    if cfg.sparse {
        b.arg("topk", DType::I32, abi.topk, 4);
    }
    // ---- bounds: S = BM QB, H = HQ heads; grid (QB, HQ, B) ----
    b.sym_range("QB", 1, 2048 * 64 / bm as i64);
    b.sym_range("HQ", 1, 256);
    b.ka_is(abi.s, Ext::sym("QB") * Ext::c(bm as i64));
    b.ka_is(abi.h, Ext::sym("HQ"));
    b.grid_is(0, Ext::sym("QB"));
    b.grid_is(1, Ext::sym("HQ"));
    let tok = Ext::grid_z() * Ext::sym("QB") * Ext::c(bm as i64) * Ext::sym("HQ");
    b.arg_tensor("Q", tok.clone() * Ext::c(krow as i64));
    b.arg_tensor("K", tok.clone() * Ext::c(krow as i64));
    b.arg_tensor("V", tok.clone() * Ext::c(vrow as i64));
    b.arg_tensor("O", tok.clone() * Ext::c(super::PF_VD as i64 * 2));
    b.arg_tensor("LSE", tok * Ext::c(4));
    if cfg.sparse {
        b.sym_range("TOPK", 1, 1024);
        b.ka_is(abi.topk, Ext::sym("TOPK"));
        b.arg_tensor("BIDX", Ext::grid_z() * Ext::sym("QB") * Ext::sym("TOPK") * Ext::c(4));
    }
    if cfg.fp8 {
        for n in ["QS", "KS", "VS"] {
            b.arg_tensor(n, Ext::c(4));
        }
    }
    // ---- LDS: 3-slot K | V ring (`135 KiB <= 160 KiB` on `BN=64`, `264 KiB <= 320 KiB` on `BN=128`!) + overlaid `O_PF` ----
    let bn128 = !cfg.fp8 && !cfg.sparse && bm >= 128;
    let split_seg = bn128 && cfg.nw == 8;
    let krow_lds = if cfg.fp8 { 3 * 80 } else { 3 * 144 };
    let vrow_lds = vrow + 16;
    let sub_slot_bytes = (64 * krow_lds + 64 * vrow_lds) as i64;
    let hi_off: i32 = if split_seg { 64_128 } else { 0 };
    let slot_bytes = if split_seg { hi_off as i64 + sub_slot_bytes } else if bn128 { 2 * sub_slot_bytes } else { sub_slot_bytes };
    let mut lds = LdsPlan::new();
    let kv = lds.ring("KV", slot_bytes, 3, Layout::Linear);
    let o_pf = lds.private("O_PF", (qt * 16 * 272) as i64, nw as u32, &[&kv]);
    lds.commit(&mut b);
    // ---- lanes, scalars ----
    let kp = |b: &mut FnBuilder, off: u32| b.let_(Op::KernargPtr { offset: off });
    let (pq, pk, pv, po, plse) = (kp(&mut b, abi.q), kp(&mut b, abi.k), kp(&mut b, abi.v), kp(&mut b, abi.o), kp(&mut b, abi.lse));
    let tid = b.let_(Op::WorkitemId);
    let qb_raw = b.let_(Op::WorkgroupIdX);
    let hh_raw = b.let_(Op::WorkgroupIdY);
    let bi = b.let_(Op::WorkgroupIdZ);
    let lane = b.let_(Op::AndI32(Opnd::Val(tid), Opnd::I32(31)));
    let wv = b.let_(Op::LshrI32(Opnd::Val(tid), Opnd::I32(5)));
    let w = b.read_first_lane(wv);
    b.assume_trusted(w, Ext::c(0), Ext::c((nw - 1) as i64), "wave index < nw");
    let m = b.let_(Op::AndI32(Opnd::Val(lane), Opnd::I32(15)));
    let g = b.let_(Op::LshrI32(Opnd::Val(lane), Opnd::I32(4)));
    let s_v = b.let_(Op::KernargI32 { offset: abi.s });
    let h_v = b.let_(Op::KernargI32 { offset: abi.h });
    let lg_bm = bm.trailing_zeros() as i32;
    // XCD-pinned LPT bijection across `(qb_raw, hh_raw)` for `!cfg.sparse` (both causal and dense):
    // pins all `QB` query blocks of head `hh` onto physical XCD `hh & 7 == flat & 7` so at most `2` heads per XCD (`40 MiB` total KV << `128 MiB` L2!)
    // are active concurrently, while ordering `qb` descending (`(QB - 1) - qb_c`) on causal for dynamic per-XCD LPT load-balancing!
    let (qb, hh) = if cfg.causal && !cfg.sparse {
        let qbn = b.bind_i32(ev(s_v) >> lg_bm);
        let lin = b.bind_i32(ev(hh_raw) * ev(qbn) + ev(qb_raw));
        // 1. Global LPT (`S <= 2048`: KV fits in L2; launches all `H` longest `qb = QB - 1` blocks first -> `1.11x` on `M`!)
        let mut q_div = b.add_i32(qb_raw, Opnd::I32(0));
        let mut h_rem = b.add_i32(hh_raw, Opnd::I32(0));
        for sh in 1..=8i32 {
            let h_pow = 1i32 << sh;
            let eq = b.cmp(CmpPred::Eq, CmpTy::I32, h_v, Opnd::I32(h_pow));
            let qd = b.bind_i32(ev(lin) >> sh);
            let hr = b.let_(Op::AndI32(Opnd::Val(lin), Opnd::I32(h_pow - 1)));
            q_div = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(eq), a: Opnd::Val(qd), b: Opnd::Val(q_div) });
            h_rem = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(eq), a: Opnd::Val(hr), b: Opnd::Val(h_rem) });
        }
        let qb_glpt = b.bind_i32((ev(qbn) - 1 - ev(q_div)).max(0).min(ev(qbn) - 1));
        let hh_glpt = b.bind_i32(ev(h_rem).max(0).min(ev(h_v) - 1));
        // 2. XCD-pinned 4-head-grouped LPT (`S > 2048` & `H % 32 == 0`: pins heads to XCD `hh & 7 == lin & 7` and batches 4 heads/XCD
        //    so active KV stays inside local L2 with zero tail stragglers!)
        let xcd = b.let_(Op::AndI32(Opnd::Val(lin), Opnd::I32(7)));
        let slot = b.bind_i32(ev(lin) >> 3);
        let h_mod32 = b.let_(Op::AndI32(Opnd::Val(h_v), Opnd::I32(31)));
        let h32_ok = b.cmp(CmpPred::Eq, CmpTy::I32, h_mod32, Opnd::I32(0));
        let s_big = b.cmp(CmpPred::Gt, CmpTy::I32, s_v, Opnd::I32(2048));
        let mut qb_x4 = qb_glpt;
        let mut hh_x4 = hh_glpt;
        for sh in 1..=10i32 {
            let qb_pow = 1i32 << sh;
            let eq_qb = b.cmp(CmpPred::Eq, CmpTy::I32, qbn, Opnd::I32(qb_pow));
            let sub = b.let_(Op::AndI32(Opnd::Val(slot), Opnd::I32(4 * qb_pow - 1)));
            let g4 = b.let_(Op::AndI32(Opnd::Val(sub), Opnd::I32(3)));
            let qb_c = b.bind_i32(amdgpu_dsl::I32::c(qb_pow - 1) - (ev(sub) >> 2));
            let grp = b.bind_i32(ev(slot) >> (sh + 2));
            let hh_c = b.bind_i32(ev(xcd) + (((ev(grp) << 2) + ev(g4)) << 3));
            qb_x4 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(eq_qb), a: Opnd::Val(qb_c), b: Opnd::Val(qb_x4) });
            hh_x4 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(eq_qb), a: Opnd::Val(hh_c), b: Opnd::Val(hh_x4) });
        }
        let qb_x = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(h32_ok), a: Opnd::Val(qb_x4), b: Opnd::Val(qb_glpt) });
        let hh_x = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(h32_ok), a: Opnd::Val(hh_x4), b: Opnd::Val(hh_glpt) });
        let qb_sel = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(s_big), a: Opnd::Val(qb_x), b: Opnd::Val(qb_glpt) });
        let hh_sel = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(s_big), a: Opnd::Val(hh_x), b: Opnd::Val(hh_glpt) });
        let qb_cl = b.bind_i32(ev(qb_sel).max(0).min(ev(qbn) - 1));
        let hh_cl = b.bind_i32(ev(hh_sel).max(0).min(ev(h_v) - 1));
        (b.read_first_lane(qb_cl), b.read_first_lane(hh_cl))
    } else if !cfg.sparse {
        let qbn = b.bind_i32(ev(s_v) >> lg_bm);
        let flat = b.bind_i32(ev(hh_raw) * ev(qbn) + ev(qb_raw));
        let xcd = b.let_(Op::AndI32(Opnd::Val(flat), Opnd::I32(7)));
        let slot = b.bind_i32(ev(flat) >> 3);
        let h_mod8 = b.let_(Op::AndI32(Opnd::Val(h_v), Opnd::I32(7)));
        let h_ok = b.cmp(CmpPred::Eq, CmpTy::I32, h_mod8, Opnd::I32(0));
        let qb_i = b.add_i32(qb_raw, Opnd::I32(0));
        let hh_i = b.add_i32(hh_raw, Opnd::I32(0));
        let mut qb_out = qb_i;
        let mut hh_out = hh_i;
        for sh in 1..=10i32 {
            let qb_pow = 1i32 << sh;
            let eq_qb = b.cmp(CmpPred::Eq, CmpTy::I32, qbn, Opnd::I32(qb_pow));
            let qb_c = b.let_(Op::AndI32(Opnd::Val(slot), Opnd::I32(qb_pow - 1)));
            let hh_c = b.bind_i32(ev(xcd) + ((ev(slot) >> sh) << 3));
            qb_out = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(eq_qb), a: Opnd::Val(qb_c), b: Opnd::Val(qb_out) });
            hh_out = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(eq_qb), a: Opnd::Val(hh_c), b: Opnd::Val(hh_out) });
        }
        qb_out = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(h_ok), a: Opnd::Val(qb_out), b: Opnd::Val(qb_i) });
        hh_out = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(h_ok), a: Opnd::Val(hh_out), b: Opnd::Val(hh_i) });
        let qb_cl = b.bind_i32(ev(qb_out).max(0).min(ev(qbn) - 1));
        let hh_cl = b.bind_i32(ev(hh_out).max(0).min(ev(h_v) - 1));
        (b.read_first_lane(qb_cl), b.read_first_lane(hh_cl))
    } else if cfg.causal {
        (b.bind_i32((ev(s_v) >> lg_bm) - 1 - ev(qb_raw)), hh_raw)
    } else {
        (qb_raw, hh_raw)
    };
    let ld = |b: &mut FnBuilder, p: ValueId| {
        let z = b.c_i32(0);
        let q = b.let_(Op::PtrAdd { base: Opnd::Val(p), byte_off: Opnd::Val(z) });
        let v = b.let_(Op::LoadScalar { base: Opnd::Val(q), byte_off: 0 });
        b.let_(Op::BitcastF32(Opnd::Val(v)))
    };
    let sc = b.let_(Op::KernargI32 { offset: abi.scale });
    let scf = b.let_(Op::BitcastF32(Opnd::Val(sc)));
    let log2e = b.c_f32(std::f32::consts::LOG2_E);
    let c0 = b.mul_f32(scf, log2e);
    let (cscale, vscale) = if cfg.fp8 {
        let (pqs, pks, pvs) = (kp(&mut b, abi.qs), kp(&mut b, abi.ks), kp(&mut b, abi.vs));
        let (qs, ks, vs) = (ld(&mut b, pqs), ld(&mut b, pks), ld(&mut b, pvs));
        let c1 = b.mul_f32(c0, qs);
        (b.mul_f32(c1, ks), Some(vs))
    } else {
        (c0, None)
    };
    // per-batch bases (bytes; host contract: B S H row < 2 GiB)
    let tok_per_b = b.bind_i32(ev(s_v) * ev(h_v));
    let bk = b.bind_i32(ev(bi) * ev(tok_per_b) * krow);
    let bv = b.bind_i32(ev(bi) * ev(tok_per_b) * vrow);
    let q0 = b.bind_i32(ev(qb) * bm);
    // the first query of the wave's Q tile i: q0 + 16 (qt w + i)
    let qws: Vec<ValueId> = (0..qt as i32).map(|i| b.bind_i32(ev(q0) + (ev(w) * qt as i32 + i) * 16)).collect();
    let pk_bh = {
        let o = b.bind_i32(ev(bk) + ev(hh) * krow);
        b.let_(Op::PtrAdd { base: Opnd::Val(pk), byte_off: Opnd::Val(o) })
    };
    let pv_bh = {
        let o = b.bind_i32(ev(bv) + ev(hh) * vrow);
        b.let_(Op::PtrAdd { base: Opnd::Val(pv), byte_off: Opnd::Val(o) })
    };
    let kstride = b.bind_i32(ev(h_v) * krow);
    let vstride = b.bind_i32(ev(h_v) * vrow);
    // ---- the Q fragments: query row (b, qw + m, h), 64-byte chunks of 32 bytes per lane half ----
    let q_sv;
    let qf: Vec<Vec<ValueId>>;
    {
        let mut u = Units::new();
        let (_, q) = u.capture(&mut b, "q_load", |b| {
            (0..qt)
                .map(|i| {
                    let row = b.bind_i32(ev(bk) + (ev(qws[i]) + ev(m)) * ev(kstride) + ev(hh) * krow + ev(g) * 32);
                    let rq = b.let_(Op::PtrAdd { base: Opnd::Val(pq), byte_off: Opnd::Val(row) });
                    (0..(krow / 64) as u32)
                        .map(|c| {
                            let parts: Vec<Opnd> = (0..2u32).map(|j| Opnd::Val(b.load_global(rq, 64 * c + 16 * j, MemTy::B128))).collect();
                            b.frag_cat(&parts)
                        })
                        .collect::<Vec<ValueId>>()
                })
                .collect::<Vec<_>>()
        });
        q_sv = sval("q", q.iter().flatten().copied().collect(), if cfg.fp8 { 8 } else { 16 });
        qf = q;
        StageInst::new("move.mla_q_load", Prim::M, "mla.q_load", contract(), u).param("rows", 16).param("qtiles", qt).param("dtype", if cfg.fp8 { "fp8" } else { "bf16" }).handover({
            let sv = q_sv.clone();
            move |_b| (vec![sv.clone()], Vec::new())
        }).emit(&mut b);
    }
    // ---- the tensor descriptors of a wave's `(128 or 64) / nw` rows of K / V (rows `H row` apart; V padded by 4 dwords = 16 B per row) ----
    let rows_w = (if bn128 { 128 } else { 64 }) / nw;
    let desc = |b: &mut FnBuilder, base: ValueId, row: i32, stride: ValueId, pad: Option<(u16, u16)>| -> ValueId {
        let tile = TensorTile { data_size: 1, tensor_dim: [Opnd::I32(row), Opnd::Val(s_v)], stride0: Opnd::Val(stride), tile: [row as u16, rows_w as u16], pad, wg_mask: 0 };
        b.tensor_desc_2d(&tile, Opnd::Val(base), Opnd::I32(0), Opnd::I32(0)).1
    };
    let k_pad = if cfg.fp8 { Some((16u16, 4u16)) } else { Some((32u16, 4u16)) };
    let g1k = desc(&mut b, pk_bh, krow, kstride, k_pad);
    let g1v = desc(&mut b, pv_bh, vrow, vstride, Some(((vrow / 4) as u16, 4)));
    // ---- the key range: causal up to the end of the query block (sparse: the table's blocks) ----
    let nblk_v = b.bind_i32(ev(s_v) >> 6);
    let (bidx_row, topk_v, nkv) = if cfg.sparse {
        let pb = kp(&mut b, abi.bidx);
        let topk = b.let_(Op::KernargI32 { offset: abi.topk });
        let qbn = b.bind_i32(ev(s_v) >> lg_bm);
        let rowi = b.bind_i32((ev(bi) * ev(qbn) + ev(qb)) * ev(topk) * 4);
        (Some((pb, rowi)), Some(topk), topk)
    } else if bn128 {
        let n = if cfg.causal { b.bind_i32((ev(qb) + 1) << (lg_bm - 7)) } else { b.bind_i32(ev(s_v) >> 7) };
        (None, None, n)
    } else {
        let n = if cfg.causal { b.bind_i32((ev(qb) + 1) << (lg_bm - 6)) } else { nblk_v };
        (None, None, n)
    };
    // ---- the main loop ----
    let pf_bn = if bn128 { 128 } else { super::PF_BN };
    let k_lane_off = b.bind_i32(ev(m) * krow_lds + ev(g) * 32);
    let v_lane_off = b.bind_i32(((ev(lane) >> 4) * 8 + (ev(lane) & 7)) * vrow_lds + ((ev(lane) >> 3) & 1) * 16);
    let w_par = split_seg.then(|| b.bind_i32(ev(w) & 1));
    let mut body = FastPrefillBody {
        cfg,
        kv,
        pk: pk_bh,
        pv: pv_bh,
        g1k,
        g1v,
        krow: krow_lds,
        vrow: vrow_lds,
        kstride,
        vstride,
        w,
        m,
        g,
        lane,
        k_lane_off,
        v_lane_off,
        qw: qws.clone(),
        q: qf,
        cscale,
        bidx: bidx_row.map(|x| x.0),
        bidx_off: bidx_row.map(|x| x.1),
        topk: topk_v,
        nblk: Some(nblk_v),
        depth: 3,
        vars: Vec::new(),
        diag0: if cfg.causal && !cfg.sparse { Some(b.bind_i32(ev(qb) << (lg_bm - 6))) } else { None },
        bn128,
        force_unmasked: false,
        k_seed_init: Vec::new(),
        k_seed_vars: Vec::new(),
        hi_off,
        w_par,
    };
    let state_sv;
    {
        let mut u = Units::new();
        let klen = b.bind_i32(ev(nkv) * pf_bn);
        let (_, st) = u.capture(&mut b, "mainloop", |b| {
            if bn128 && cfg.causal && !cfg.sparse {
                // Split causal `bn128` into (1) an IN-PLACE 3-slot `OneWindow` mainloop directly on `outer_vars` (`zero` duplicate `body.vars`
                // `-128`..`-256` VGPRs!) over all `0 .. n_unm` super-tiles strictly below the diagonal + (2) the `1` or `2` diagonal super-tiles!
                let init_decls = body.loop_state(b);
                let outer_vars = b.declare_vars(&init_decls);
                let n_unm = b.bind_i32(ev(qb) << (lg_bm - 7));
                let has_unm = b.cmp(CmpPred::Gt, CmpTy::I32, n_unm, Opnd::I32(0));
                b.begin_if(has_unm);
                {
                    body.force_unmasked = true;
                    let unm_len = b.bind_i32(ev(n_unm) * pf_bn);
                    let mut pipe = Pipeline::new(Cadence::OneWindow, n_unm, unm_len, pf_bn, Ext::c(4096));
                    pipe.slots = 3;
                    pipe.lazy_prologue = true;
                    pipe.scalar_exit = true;
                    pipe.body_sync = qt == 2;
                    pipe.external_state = Some(outer_vars.clone());
                    pipe.run(b, Role::All, &mut body);
                    b.wait_tensor(0);
                    b.wait_lds(0);
                    b.barrier();
                }
                b.end_if();

                body.force_unmasked = false;
                body.k_seed_init.clear();
                body.bind_state(&outer_vars);
                let n_diag = (bm / 128) as i32;
                if n_diag == 1 {
                    let s0 = SlotIdx::new(Opnd::I32(0), Opnd::I32(0));
                    let key0 = ev(n_unm) * 128;
                    body.stage(b, Role::All, &key0, &s0);
                    b.wait_tensor(0);
                    b.barrier();
                    body.emit_bn128_slot(b, &s0, &key0, None);
                    b.wait_lds(0);
                    b.barrier();
                } else {
                    let s0 = SlotIdx::new(Opnd::I32(0), Opnd::I32(0));
                    let s1 = SlotIdx::new(Opnd::I32(1), Opnd::I32(1));
                    let key0 = ev(n_unm) * 128;
                    let key1 = (ev(n_unm) + 1) * 128;
                    body.stage(b, Role::All, &key0, &s0);
                    body.stage(b, Role::All, &key1, &s1);
                    b.wait_tensor(2);
                    b.barrier();
                    body.emit_bn128_slot(b, &s0, &key0, None);
                    b.wait_tensor(0);
                    b.wait_lds(0);
                    b.barrier();
                    body.emit_bn128_slot(b, &s1, &key1, None);
                    b.wait_lds(0);
                    b.barrier();
                }
                let mut vals: Vec<ValueId> = Vec::new();
                for i in 0..qt {
                    vals.push(b.add_f32(Opnd::Var(outer_vars[PF_VARS * i]), Opnd::F32(0.0)));
                    vals.push(b.add_f32(Opnd::Var(outer_vars[PF_VARS * i + 1]), Opnd::F32(0.0)));
                    for nt in 0..8 {
                        vals.push(b.frag_slice(Opnd::Var(outer_vars[PF_VARS * i + 2 + nt]), 0, 8));
                    }
                }
                vals
            } else {
                let mut pipe = Pipeline::new(Cadence::OneWindow, nkv, klen, pf_bn, Ext::c(4096));
                pipe.slots = 3;
                pipe.lazy_prologue = true;
                pipe.scalar_exit = bn128 && !cfg.sparse;
                pipe.body_sync = bn128 && qt == 2;
                pipe.run(b, Role::All, &mut body);
                b.wait_tensor(0);
                let vars = body.vars.clone();
                let mut vals: Vec<ValueId> = Vec::new();
                for i in 0..qt {
                    vals.push(b.add_f32(Opnd::Var(vars[PF_VARS * i]), Opnd::F32(0.0)));
                    vals.push(b.add_f32(Opnd::Var(vars[PF_VARS * i + 1]), Opnd::F32(0.0)));
                    for nt in 0..8 {
                        vals.push(b.frag_slice(Opnd::Var(vars[PF_VARS * i + 2 + nt]), 0, 8));
                    }
                }
                vals
            }
        });
        state_sv = sval("state", st, 32);
        StageInst::new("mma.mla_prefill", Prim::A, "mla.mainloop", contract_in(vec![q_sv.clone()]), u)
            .param("producer", "move.mla_kv_tdm")
            .param("qk", "mma.mla_qk")
            .param("softmax", "online.softmax")
            .param("pv", "mma.mla_pv")
            .param("atom", if cfg.fp8 { "fp8_16x16x64" } else { "bf16_16x16x32" })
            .param("causal", cfg.causal)
            .param("sparse", cfg.sparse)
            .param("qtiles", qt)
            .param("form", "ih")
            .handover({
                let sv = state_sv.clone();
                move |_b| (vec![sv.clone()], Vec::new())
            })
            .emit(&mut b);
    }
    // ---- the epilogue: O / l (* v_scale) as bf16 straight to global memory (lane (m, g): 8 consecutive value dims of every tile of its query), the LSE ----
    b.wait_lds(0);
    b.barrier();
    let lse_sv;
    {
        let mut u = Units::new();
        let tiny = b.c_f32(1.0e-30);
        let (_, lse) = u.capture(&mut b, "finalize", |b| {
            let one = b.c_f32(1.0);
            let vs = vscale.unwrap_or(one);
            let mut lses = Vec::new();
            for i in 0..qt {
                let base = (2 + 8) * i;
                let l_tot = half_sum(b, Opnd::Val(state_sv.values[base + 1]));
                let lc = b.max_f32(l_tot, tiny);
                let rl = b.rcp_f32(lc);
                let inv = b.mul_f32(rl, vs);
                let ip = b.let_(Op::Frag2Dup(Opnd::Val(inv)));
                // Stream `[16, 256 B]` BF16 via conflict-free `O_PF` + `tensor_store_from_lds` (`TH_STORE_NT`) instead of 16-way `H*256` scatter stores!
                let wbase = b.bind_i32(o_pf.mine(w).base());
                let tile_lds = b.add_i32(wbase, Opnd::I32((i * 16 * 272) as i32));
                let ow_base = b.bind_i32(ev(tile_lds) + ev(m) * 272 + ev(g) * 16);
                o_pf.mine(w).write(b, 0i32, |b| {
                    for nt in 0..8usize {
                        let ov = state_sv.values[base + 2 + nt];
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
                        let la = b.add_i32(ow_base, Opnd::I32((nt as i32) * 32));
                        b.store_lds(la, bf4, MemTy::B128, false);
                    }
                });
                b.wait_lds(0);
                // Remap `lane` (`0..31`) to `sub_row = g` (`0..1`) x `col16 = m * 16` (`0..240 B` = full `256 B` contiguous row!):
                // 8 conflict-free `ds_load_b128`s + 8 100%-coalesced `256 B` `store_global_c(NT)`s per Q-tile, zero page-boundary overhang!
                let l_rd = b.bind_i32(ev(tile_lds) + ev(g) * 272 + ev(m) * 16);
                let rows8: Vec<ValueId> = o_pf.mine(w).read_back(b, 0i32, |b| {
                    (0..8i32)
                        .map(|pair| {
                            let la = b.add_i32(l_rd, Opnd::I32(pair * 2 * 272));
                            b.load_lds_b128(la)
                        })
                        .collect()
                });
                for (pair, &vec4) in rows8.iter().enumerate() {
                    let q_row = b.bind_i32(ev(qws[i]) + (pair as i32) * 2 + ev(g));
                    let goff = b.bind_i32((ev(bi) * ev(tok_per_b) + ev(q_row) * ev(h_v) + ev(hh)) * 256 + ev(m) * 16);
                    let po_r = b.let_(Op::PtrAdd { base: Opnd::Val(po), byte_off: Opnd::Val(goff) });
                    b.store_global_c(po_r, 0, vec4, MemTy::B128, false, CachePolicy::NT);
                }
                // LSE of query m: (max + log2 l) ln 2, or -inf when every key block is masked (`l_tot == 0`)
                let zf = b.c_f32(0.0);
                let ninf = b.c_f32(f32::NEG_INFINITY);
                let empty_q = b.cmp(CmpPred::Le, CmpTy::F32, l_tot, zf);
                let lg = b.log2_f32(lc);
                let s2 = b.add_f32(Opnd::Val(state_sv.values[base]), lg);
                let ln2 = b.c_f32(std::f32::consts::LN_2);
                let raw_lse = b.mul_f32(s2, ln2);
                lses.push(b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(empty_q), a: Opnd::Val(ninf), b: Opnd::Val(raw_lse) }));
            }
            lses
        });
        lse_sv = sval("lse", lse, 32);
        StageInst::new("map.mla_finalize", Prim::E, "mla.finalize", contract_in(vec![state_sv.clone()]), u).param("dtype", "bf16").param("form", "ih").handover({
            let sv = lse_sv.clone();
            move |_b| (vec![sv.clone()], Vec::new())
        }).emit(&mut b);
    }
    {
        let mut u = Units::new();
        u.capture(&mut b, "lse_store", |b| {
            for i in 0..qt {
                let lse_off = b.bind_i32(((ev(bi) * ev(h_v) + ev(hh)) * ev(s_v) + ev(qws[i]) + ev(m)) * 4);
                let pl = b.let_(Op::PtrAdd { base: Opnd::Val(plse), byte_off: Opnd::Val(lse_off) });
                b.store_global(pl, 0, lse_sv.values[i], MemTy::B32, false);
            }
        });
        StageInst::new("move.mla_o_store", Prim::M, "mla.lse_store", contract_in(vec![lse_sv.clone()]), u).param("dtype", "f32").param("form", "ih").emit(&mut b);
    }
    let vlimit = if cfg.qt == 1 { 256 } else if cfg.nw == 4 { 1024 } else { 512 };
    let sopts = if bn128 && cfg.nw == 4 {
        format!("reorder,ldshoist,limit={vlimit},wmmawar=96,wmmahold=12,msbtie")
    } else {
        format!("reorder,ldshoist,limit={vlimit},wmmawar=96,msbtie")
    };
    if bn128 {
        b.declare_region("pf_co", false, &sopts);
        b.declare_region("pf_exp", true, "");
    }
    let mut f = b.finish();
    f.kd.push(("text_align".into(), 14));
    f.kd.push(("inst_pref_size".into(), -1));
    if cfg.fp8 {
        f.kd.push(("sched_xdl_nostall".into(), 1));
    }
    f.kd.push(("wmma_reuse".into(), 2));
    f.lower_opts.extend([
        "msblive".into(),
        "mode2".into(),
        "addrhoist".into(),
        "zeroc".into(),
        "msbgroup".into(),
        "racompact".into(),
        "coldlayout".into(),
        "mulshl".into(),
    ]);
    if cfg.qt > 1 {
        f.lower_opts.push("ralru".into());
    }
    f.sched_opts = Some(sopts);
    f
}

// keep the shared-token constants referenced (the fast form re-derives the page geometry from them)
const _: () = {
    assert!(DV == 512 && ROPE_OFF == PAGE_TOKENS * DV);
};
