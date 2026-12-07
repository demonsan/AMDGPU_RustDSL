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

use amdgpu_dsl::{ev, CmpPred, CmpTy, DType, Ext, FnBuilder, Function, MemTy, Op, Opnd, StageContract, StageVal, TdmCpol, TensorTile, ValueId, VarId, WaitCtr, WmmaKind};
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
    /// `_tdm`: sparse decode staged via 4-group TDM 2D Gather (`[512, 8]` pad `(128, 4)` + `[64, 8]` at `+512`, 4-slot ring, unlocks `qh = 16` and `mode2`)
    pub tdm_sparse: bool,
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
            assert!(pages == 1 || (pages == 2 && qh <= 64), "fast MLA decode: 1 page per window (2: qh <= 64)");
        }
        FastDecodeCfg { qh, src, split, slots: if sparse { 2 } else { 4 }, pages, hg: false, xb: false, tdm_sparse: false }
    }
    /// Sparse decode with 4-group TDM 2D Gather (`mla_decode_sparse_g1250_qh<H>_ih_tdm[_2src][_kvsplit]`, `H` in 16 / 32 / 64 / 128, 4-slot ring).
    pub fn new_sparse_tdm(qh: u32, two_src: bool, split: bool) -> FastDecodeCfg {
        assert!([16, 32, 64, 128].contains(&qh), "fast TDM sparse MLA decode: qh 16 / 32 / 64 / 128");
        FastDecodeCfg { qh, src: KvSrc::Sparse { two_src }, split, slots: 4, pages: 1, hg: false, xb: false, tdm_sparse: true }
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
        if self.hg { 4 } else { self.qh / 16 }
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
    pub q_nope: Vec<ValueId>,
    pub q_rope: ValueId,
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
    pub depth: u8,
    pub vars: Vec<VarId>,
}

impl FastBody {
    fn stage_dense(&mut self, b: &mut FnBuilder, key0: &amdgpu_dsl::I32, slot: &SlotIdx) {
        let t0 = b.bind_i32(key0.clone() >> 6);
        let r = self.kv.at(slot);
        let rows_w = PAGE_TOKENS / self.nw;
        for pg in 0..self.pages {
            let tp = b.bind_i32(ev(t0) + ev(self.page_lo) + pg);
            let tc0 = b.let_(Op::MinI32(Opnd::Val(tp), Opnd::Val(self.page_last)));
            let tc = b.bind_i32(ev(tc0).max(0).min(MAX_PAGES - 1));
            let ta = b.bind_i32((ev(tc) << 2) + self.tab.base as i32);
            let pidv = self.tab.at(&SlotIdx::new(Opnd::I32(0), Opnd::I32(0))).read(b, |b| b.load_lds(ta, MemTy::B32));
            let pid = b.read_first_lane(pidv);
            b.assume_trusted(pid, Ext::c(0), Ext::sym("P") - Ext::c(1), "host contract: every page-table entry < P, the KV pool's page count (KV holds P x 36864 bytes)");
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

    /// The sparse producer: a page is 64 nope rows (one `global_load_async_to_lds_b128` per lane covers a 512-byte row: wave `w` takes the tokens `w + waves i`, an index that is
    /// wave-uniform) and 8 groups of 8 rope rows (64 bytes each, 4 lanes per row: wave `w` takes the groups `w + waves j`, a per-lane index): `72 / waves` copies per lane.
    fn stage_sparse(&mut self, b: &mut FnBuilder, key0: &amdgpu_dsl::I32, slot: &SlotIdx) {
        let r = self.kv.at(slot);
        let abs0 = b.bind_i32(ev(self.page_lo) * 64 + key0.clone());
        let last_start = self.last_start.unwrap();
        let (w, lane) = (self.w, self.lane);
        let nw = self.nw;
        let cap = MAX_POS + 256;
        let pp = b.bind_i32(ev(abs0));
        let pc = b.let_(Op::MinI32(Opnd::Val(pp), Opnd::Val(last_start)));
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
                let pcu = b.read_first_lane(pc);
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
        let abs0 = b.bind_i32(ev(self.page_lo) * 64 + key0.clone());
        let last_start = self.last_start.unwrap();
        let w = self.w;
        let nw = self.nw;
        let rows_w = PAGE_TOKENS / nw;
        let groups = rows_w / 8;
        let cap = MAX_POS + 256;
        let pc = b.let_(Op::MinI32(Opnd::Val(abs0), Opnd::Val(last_start)));
        let tab0 = SlotIdx::new(Opnd::I32(0), Opnd::I32(0));
        let rows = self.rows.unwrap();
        let pkv_n = b.let_(Op::PtrAdd { base: Opnd::Val(self.pkv), byte_off: Opnd::I32(0) });
        let pkv_r = b.let_(Op::PtrAdd { base: Opnd::Val(self.pkv), byte_off: Opnd::I32(512) });
        let (p_nope, p_rope) = match self.swa {
            Some((sp, ktop)) => {
                let pcu = b.read_first_lane(pc);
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
            KvSrc::Dense => b.wait_tensor((ahead * 2 * self.pages) as u8),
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

    fn set_ring_depth(&mut self, slots: u8) {
        self.depth = slots;
    }

    fn prologue_compute(&mut self, _b: &mut FnBuilder, _role: Role, _t0: &TileIt) {}

    fn loop_state(&mut self, b: &mut FnBuilder) -> Vec<(DType, Opnd)> {
        let neg = b.c_f32(-1.0e30);
        let zf = b.c_f32(0.0);
        let mut v = vec![(DType::F32, Opnd::Val(neg)), (DType::F32, Opnd::Val(zf))];
        for _ in 0..O_TILES {
            let z = b.frag_cat(&[Opnd::I32(0); 8]);
            v.push((WmmaKind::Fp8_16x16x64.acc_ty(), Opnd::Val(z)));
        }
        v
    }

    fn bind_state(&mut self, vars: &[VarId]) {
        self.vars = vars.to_vec();
    }

    fn window(&mut self, b: &mut FnBuilder, _role: Role, t: &TileIt) {
        let (g, pages) = (self.g, self.pages);
        let nb = 4 * pages; // 16-token blocks of the window
        let kv = self.kv.at(&t.cur);
        let sb = b.bind_i32(kv.base());
        let neg = b.c_f32(-1.0e30);
        let sparse = matches!(self.src, KvSrc::Sparse { .. });
        // ---- S^T = K Q^T per 16-token block: 4 x k128 over the nope dims + one k64 over the rope dims ----
        let kbase = b.bind_i32(ev(sb) + ev(self.kb));
        let rbase = b.bind_i32(ev(sb) + ev(self.rb));
        let s: Vec<ValueId> = kv.read(b, |b| {
            (0..nb)
                .map(|jb| {
                    let (pg, nt) = (jb / 4, jb % 4);
                    let kf: Vec<ValueId> = (0..4)
                        .map(|f| {
                            let parts: Vec<Opnd> = (0..4)
                                .map(|c| {
                                    let a = b.bind_i32(ev(kbase) + (pg * PAGE_LDS + nt * 16 * ROW_LDS + f * 128 + c * 32));
                                    Opnd::Val(b.load_lds_b128(a))
                                })
                                .collect();
                            b.frag_cat(&parts)
                        })
                        .collect();
                    let rparts: Vec<Opnd> = (0..2)
                        .map(|c| {
                            let a = b.bind_i32(ev(rbase) + (pg * PAGE_LDS + nt * 16 * 64 + c * 32));
                            Opnd::Val(b.load_lds_b128(a))
                        })
                        .collect();
                    let krope = b.frag_cat(&rparts);
                    let mut acc: Option<Opnd> = None;
                    for f in 0..4usize {
                        let d = b.wmma(WmmaKind::Fp8_16x16x128, kf[f], self.q_nope[f], acc);
                        acc = Some(Opnd::Val(d));
                    }
                    let d = b.wmma(WmmaKind::Fp8_16x16x64, krope, self.q_rope, acc);
                    d
                })
                .collect()
        });
        // ---- sparse: the table entries of the lane's tokens 16 j + 8 g + r ----
        let mut valid: Vec<Vec<ValueId>> = Vec::new();
        if sparse {
            let tab0 = SlotIdx::new(Opnd::I32(0), Opnd::I32(0));
            for jb in 0..nb {
                let a0 = b.bind_i32(((ev(self.page_lo) * 64 + t.key0() + 16 * jb + ev(g) * 8).max(0).min(MAX_POS + 256 - 8) << 2) + self.tab.base as i32);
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
        // ---- the base-2 logits, masked (the peeled last tile: tokens past the range; sparse: absent entries) ----
        let mut x: Vec<ValueId> = Vec::with_capacity(8 * nb as usize);
        let mut ok_all: Vec<ValueId> = Vec::new();
        for jb in 0..nb {
            let tok0 = b.bind_i32(t.key0() + 16 * jb + ev(g) * 8);
            for r in 0..8u8 {
                let si = b.frag_slice(Opnd::Val(s[jb as usize]), r, 1);
                let sf = f32_of(b, si);
                let v = b.mul_f32(sf, self.cscale);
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
        // ---- the head's page maximum: the lane's logits, then lane l ^ 16's (ONE v_permlane_xor_b32) ----
        let (m_new, alpha) = online_max(b, &x, Opnd::Var(self.vars[0]));
        let mut ls = b.mul_f32(Opnd::Var(self.vars[1]), alpha);
        // exponents, exps, sums batched (distinct registers: no TRANS write-after-read v_nop)
        let d: Vec<ValueId> = (0..x.len()).map(|r| b.sub_f32(x[r], m_new)).collect();
        let mut p: Vec<ValueId> = (0..x.len()).map(|r| b.exp2_f32(d[r])).collect();
        if !ok_all.is_empty() && sparse {
            // a fully masked token run keeps m = -1e30: its exp2(0) = 1 must not count
            let z = b.c_f32(0.0);
            for r in 0..p.len() {
                p[r] = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(ok_all[r]), a: Opnd::Val(p[r]), b: Opnd::Val(z) });
            }
        }
        for r in 0..p.len() {
            ls = b.add_f32(ls, p[r]);
        }
        // ---- P as the fp8 B fragment (registers): dword k = the probabilities 4 k .. 4 k + 3 = tokens 16 j + 8 g + 4 e .. of block j = k / 2 ----
        let words: Vec<Opnd> = (0..2 * nb as usize).map(|k| Opnd::Val(b.cvt_pk_fp8x4_f32(p[4 * k], p[4 * k + 1], p[4 * k + 2], p[4 * k + 3]))).collect();
        let pfrag = b.frag_cat(&words);
        // ---- lazy rescale: O^T's rows are dims and its column the head: alpha is one scalar per lane (`v_pk_mul_f32` halves VALU count vs scalar mul) ----
        let vars = self.vars.clone();
        let grew = b.cmp(CmpPred::Lt, CmpTy::F32, alpha, Opnd::F32(1.0));
        let any = b.let_(Op::AnyLane(Opnd::Val(grew)));
        b.begin_if(any);
        let ap = b.let_(Op::Frag2Dup(Opnd::Val(alpha)));
        for dt in 0..O_TILES {
            for r in 0..4u8 {
                b.var_pk_mul(vars[2 + dt], 2 * r, ap);
            }
        }
        b.end_if();
        // ---- O^T += V^T P^T: A = V^T by ds_load_tr8_b64 (4 blocks per page), 8 dim tiles of fragments in flight ----
        let vbase = b.bind_i32(ev(sb) + ev(self.vb));
        kv.read(b, |b| {
            for grp in 0..4 {
                let fvs: Vec<ValueId> = (0..8)
                    .map(|k| {
                        let dt = grp * 8 + k;
                        let halves: Vec<ValueId> = (0..pages)
                            .map(|pg| {
                                let a: Vec<ValueId> = (0..4).map(|nt| b.bind_i32(ev(vbase) + (pg * PAGE_LDS + nt * 16 * ROW_LDS + dt * 16))).collect();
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
                    .collect();
                for k in 0..8usize {
                    let o = vars[2 + grp as usize * 8 + k];
                    let kind = if pages == 1 { WmmaKind::Fp8_16x16x64 } else { WmmaKind::Fp8_16x16x128 };
                    let dv = b.wmma(kind, fvs[k], pfrag, Some(Opnd::Var(o)));
                    b.set_var(o, Opnd::Val(dv));
                }
            }
        });
        b.set_var(self.vars[0], Opnd::Val(m_new));
        b.set_var(self.vars[1], Opnd::Val(ls));
    }
}

/// The running maximum after a tile: `m_new = max(m, page maximum)`, the page maximum of the head = max over the lane's `x` and over lane `l ^ 16`'s (one `v_permlane_xor_b32`),
/// and `alpha = exp2(m - m_new)`.
pub fn online_max<T: Into<Opnd> + Clone>(b: &mut FnBuilder, x: &[T], m_old: Opnd) -> (ValueId, ValueId) {
    let mut mx = b.max_f32(x[0].clone(), x[1].clone());
    for k in 2..x.len() {
        mx = b.max_f32(mx, x[k].clone());
    }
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
    b.ka_is(abi.splits, Ext::grid_z());
    if sparse {
        b.arg("ktop", DType::I32, abi.ktop, 4);
        b.arg("swa_len", DType::I32, abi.swa_len, 4);
        b.arg("swa_cap", DType::I32, abi.swa_cap, 4);
        b.arg("ntok", DType::I32, abi.ntok, 4);
    }
    // ---- bounds: grid (1, B, splits) ----
    let splits = if cfg.split { Ext::grid_z() } else { Ext::c(1) };
    let (orow, lrow) = if cfg.split { (512 * 4, 4) } else { (512 * 2, 4) };
    b.arg_tensor("R", Ext::grid_y() * splits.clone() * Ext::c(qh as i64 * orow));
    b.arg_tensor("LSE", Ext::grid_y() * splits.clone() * Ext::c(qh as i64 * lrow));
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
    // ---- LDS: the KV ring and the page / token table (no exchange tiles) ----
    let mut lds = LdsPlan::new();
    let kv = lds.ring("KV", (pages * PAGE_LDS) as i64, cfg.slots as u32, Layout::Linear);
    let tab = if sparse { lds.tile("ITAB", 4 * (MAX_POS as i64 + 256), Layout::Linear) } else { lds.tile("PTAB", 4 * MAX_PAGES as i64, Layout::Linear) };
    lds.commit(&mut b);
    // ---- lanes ----
    let kp = |b: &mut FnBuilder, off: u32| b.let_(Op::KernargPtr { offset: off });
    let (pr, plse, pq, pkv) = (kp(&mut b, abi.out), kp(&mut b, abi.lse), kp(&mut b, abi.q), kp(&mut b, abi.kv));
    let (pqs, pks) = (kp(&mut b, abi.qs), kp(&mut b, abi.ks));
    let tid = b.let_(Op::WorkitemId);
    let bidx = b.let_(Op::WorkgroupIdY);
    let zsp = b.let_(Op::WorkgroupIdZ);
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
    // the CTA's pages [lo, hi) of the sequence (a split past the end recomputes a clamped page: its LSE is published as -inf)
    let (lo, hi, empty) = if cfg.split {
        let lo_raw = b.bind_i32(ev(zsp) * ev(pps));
        let em = b.cmp(CmpPred::Ge, CmpTy::I32, lo_raw, npages);
        let hi_raw = b.bind_i32(ev(lo_raw) + ev(pps));
        let hi = b.let_(Op::MinI32(Opnd::Val(hi_raw), Opnd::Val(npages)));
        (lo_raw, hi, em)
    } else {
        let em = b.cmp(CmpPred::Lt, CmpTy::I32, npages, Opnd::I32(0));
        (zero, npages, em)
    };
    let n_raw = b.bind_i32(ev(hi) - ev(lo));
    let npl = b.bind_i32(ev(n_raw).max(1));
    let pend = b.bind_i32(ev(hi) * 64);
    let te = b.let_(Op::MinI32(Opnd::Val(ctx_tot), Opnd::Val(pend)));
    let ctx_part = b.bind_i32((ev(te) - ev(lo) * 64).max(0));
    let page_last = b.bind_i32(ev(lo) + ev(npl) - 1);
    let last_start = b.bind_i32(ev(page_last) * 64);
    // ---- the Q stage: the lane's fragments of its head (wave w: head 16 w + m): 4 Frag16 (nope dims 128 f + 32 c + 16 g) + one Frag8 (rope dims 512 + 32 c + 16 g) ----
    let q_sv: StageVal;
    let (q_nope, q_rope): (Vec<ValueId>, ValueId);
    {
        let mut u = Units::new();
        let (_, qf) = u.capture(&mut b, "q_load", |b| {
            let qrow = b.bind_i32((ev(bidx) * qh + ev(hbase) + ev(w) * 16 + ev(m)) * DK + ev(g) * 16);
            let pqr = b.let_(Op::PtrAdd { base: Opnd::Val(pq), byte_off: Opnd::Val(qrow) });
            let mut all: Vec<ValueId> = (0..4u32)
                .map(|f| {
                    let parts: Vec<Opnd> = (0..4u32).map(|c| Opnd::Val(b.load_global(pqr, 128 * f + 32 * c, MemTy::B128))).collect();
                    b.frag_cat(&parts)
                })
                .collect();
            let rparts: Vec<Opnd> = (0..2u32).map(|c| Opnd::Val(b.load_global(pqr, 512 + 32 * c, MemTy::B128))).collect();
            all.push(b.frag_cat(&rparts));
            all
        });
        q_sv = sval("q", qf.clone(), 8);
        q_nope = qf[..4].to_vec();
        q_rope = qf[4];
        StageInst::new("move.mla_q_load", Prim::M, "mla.q_load", contract(), u).param("qtiles", 1).param("rows", 16).param("form", "ih").handover({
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
    } else {
        let tile = TensorTile { data_size: 1, tensor_dim: [Opnd::I32(512), Opnd::I32(rows_w)], stride0: Opnd::I32(512), tile: [512, rows_w as u16], pad: Some((128, 4)), wg_mask: 0 };
        b.tensor_desc_2d(&tile, Opnd::Val(pkv), Opnd::I32(0), Opnd::I32(0)).1
    };
    let g1r = if sparse && !cfg.tdm_sparse {
        zero
    } else if cfg.tdm_sparse {
        let tile = TensorTile { data_size: 1, tensor_dim: [Opnd::I32(64), max_d1], stride0: Opnd::I32(576), tile: [64, 8], pad: None, wg_mask: 0 };
        b.tensor_desc_2d(&tile, Opnd::Val(pkv), Opnd::I32(0), Opnd::I32(0)).1
    } else {
        let tile = TensorTile { data_size: 1, tensor_dim: [Opnd::I32(64), Opnd::I32(rows_w)], stride0: Opnd::I32(64), tile: [64, rows_w as u16], pad: None, wg_mask: 0 };
        b.tensor_desc_2d(&tile, Opnd::Val(pkv), Opnd::I32(0), Opnd::I32(0)).1
    };
    let kb = b.bind_i32(ev(m) * ROW_LDS + ev(g) * 16);
    let rb = b.bind_i32(ev(m) * 64 + ev(g) * 16 + NOPE_LDS);
    // V^T fetch lane: token 4 (lane >> 3) + (lane & 3) of the 16-token block, dims 8 ((lane >> 2) & 1) (+ 16 tile)
    let vb = b.bind_i32(((ev(lane) >> 3) * 4 + (ev(lane) & 3)) * ROW_LDS + ((ev(lane) >> 2) & 1) * 8);
    // ---- the index stage: the page ids / the unified token table into LDS, `th` entries per pass ----
    {
        let mut u = Units::new();
        u.capture(&mut b, "index_stage", |b| {
            let tab0 = SlotIdx::new(Opnd::I32(0), Opnd::I32(0));
            if sparse {
                let ktop = ktop_v.unwrap();
                let swl = swa_len_v.unwrap();
                let nch = b.bind_i32((ev(ctx_tot) + (th - 1)) >> th.trailing_zeros() as i32);
                let k0 = b.c_i32(0);
                let lv = b.begin_loop(&[(DType::I32, Opnd::Val(k0))]);
                let kk = lv[0];
                b.assume_trusted(kk, Ext::c(0), Ext::c((MAX_POS / th - 1) as i64), "table pass counter: the loop exits at k >= ceil(ctx / threads) <= MAX_POS / threads");
                let pos = b.bind_i32(amdgpu_dsl::varx(kk) * th + ev(tid));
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
                let sa = b.bind_i32(ev(pos) * 4 + tab.base as i32);
                tab.at(&tab0).write(b, |b| b.store_lds(sa, ent, MemTy::B32, false));
                let k1 = b.bind_i32(amdgpu_dsl::varx(kk) + 1);
                b.set_var(kk, Opnd::Val(k1));
                let done = b.cmp(CmpPred::Ge, CmpTy::I32, k1, nch);
                b.break_if(done);
                b.end_loop();
            } else {
                let pltd = b.let_(Op::KernargPtr { offset: abi.ltd });
                let nch = b.bind_i32((ev(npages) + (th - 1)) >> th.trailing_zeros() as i32);
                let k0 = b.c_i32(0);
                let lv = b.begin_loop(&[(DType::I32, Opnd::Val(k0))]);
                let kk = lv[0];
                b.assume_trusted(kk, Ext::c(0), Ext::c((MAX_PAGES / th - 1) as i64), "table pass counter: the loop exits at k >= ceil(npages / threads) <= MAX_PAGES / threads");
                let idx = b.bind_i32(amdgpu_dsl::varx(kk) * th + ev(tid));
                let e_raw = b.bind_i32(ev(kv0) + ev(idx));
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
                q_rope,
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
                depth: slots,
                vars: Vec::new(),
            };
            let ntiles = b.bind_i32((ev(npl) + (pages - 1)) >> (pages as u32).trailing_zeros() as i32);
            let mut pipe = Pipeline::new(Cadence::OneWindow, ntiles, ctx_part, PAGE_TOKENS * pages, Ext::c(1 << 16));
            pipe.slots = slots;
            pipe.run(b, Role::All, &mut body);
            // drain the tensor data mover and the async copies before the wave ends
            b.wait_tensor(0);
            b.wait_counter(WaitCtr::Async, 0);
            let vars = body.vars.clone();
            let mut vals: Vec<ValueId> = Vec::new();
            vals.push(b.add_f32(Opnd::Var(vars[0]), Opnd::F32(0.0)));
            vals.push(b.add_f32(Opnd::Var(vars[1]), Opnd::F32(0.0)));
            for dt in 0..O_TILES {
                vals.push(b.frag_slice(Opnd::Var(vars[2 + dt]), 0, 8));
            }
            vals
        });
        debug_assert_eq!(st.len(), VARS);
        state_sv = sval("state", st, 32);
        StageInst::new("mma.mla_v4", Prim::A, "mla.mainloop", contract_in(vec![q_sv.clone()]), u)
            .param("producer", if sparse { "move.mla_kv_gather" } else { "move.mla_kv_tdm" })
            .param("qtiles", 1)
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
    // ---- the epilogue: the head's row sum (the two lane halves' partials, one permlane_xor), O / l * ks straight to global memory (lane (m, g): 8 consecutive dims of every tile), the LSE ----
    let lse_sv;
    {
        let mut u = Units::new();
        let tiny = b.c_f32(1.0e-30);
        let out_elem = if cfg.split { 4 } else { 2 };
        let (_, ls) = u.capture(&mut b, "finalize", |b| {
            let l_tot = half_sum(b, Opnd::Val(state_sv.values[1]));
            let lc = b.max_f32(l_tot, tiny);
            let rl = b.rcp_f32(lc);
            let inv = b.mul_f32(rl, ksf);
            let brow = if cfg.split {
                let sp = b.let_(Op::KernargI32 { offset: abi.splits });
                b.bind_i32(ev(bidx) * ev(sp) + ev(zsp))
            } else {
                bidx
            };
            let obase = b.bind_i32((ev(brow) * qh + ev(hbase) + ev(w) * 16 + ev(m)) * (512 * out_elem) + ev(g) * (8 * out_elem));
            let po = b.let_(Op::PtrAdd { base: Opnd::Val(pr), byte_off: Opnd::Val(obase) });
            for dt in 0..O_TILES {
                let ov = state_sv.values[2 + dt];
                let y: Vec<ValueId> = (0..8u8)
                    .map(|i| {
                        let e = b.frag_slice(Opnd::Val(ov), i, 1);
                        let ef = f32_of(b, e);
                        b.mul_f32(ef, inv)
                    })
                    .collect();
                let off = (dt as u32) * 16 * out_elem as u32;
                if cfg.split {
                    for h in 0..2usize {
                        let parts: Vec<Opnd> = (0..4).map(|k| Opnd::Val(y[4 * h + k])).collect();
                        let f = b.frag_cat(&parts);
                        b.store_global(po, off + 16 * h as u32, f, MemTy::B128, false);
                    }
                } else {
                    let parts: Vec<Opnd> = (0..4).map(|k| Opnd::Val(b.cvt_pk_bf16_f32(y[2 * k], y[2 * k + 1]))).collect();
                    let f = b.frag_cat(&parts);
                    b.store_global(po, off, f, MemTy::B128, false);
                }
            }
            // the natural-log LSE of the head ((max + log2 l) ln 2); both lane halves hold it
            let lg = b.log2_f32(lc);
            let s2 = b.add_f32(Opnd::Val(state_sv.values[0]), lg);
            let ln2 = b.c_f32(std::f32::consts::LN_2);
            vec![b.mul_f32(s2, ln2)]
        });
        lse_sv = sval("lse", ls, 32);
        StageInst::new("map.mla_finalize", Prim::E, "mla.finalize", contract_in(vec![state_sv.clone()]), u)
            .param("dtype", if cfg.split { "f32" } else { "bf16" })
            .param("form", "ih")
            .handover({
                let sv = lse_sv.clone();
                move |_b| (vec![sv.clone()], Vec::new())
            })
            .emit(&mut b);
    }
    {
        let mut u = Units::new();
        u.capture(&mut b, "o_store", |b| {
            let sp = b.let_(Op::KernargI32 { offset: abi.splits });
            let brow = if cfg.split { b.bind_i32(ev(bidx) * ev(sp) + ev(zsp)) } else { bidx };
            let ninf = b.c_f32(f32::NEG_INFINITY);
            let v = lse_sv.values[0];
            let vv = if cfg.split { b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(empty), a: Opnd::Val(ninf), b: Opnd::Val(v) }) } else { v };
            // (both lane halves store the same value to the same address)
            let off = b.bind_i32((ev(brow) * qh + ev(hbase) + ev(w) * 16 + ev(m)) * 4);
            let pl = b.let_(Op::PtrAdd { base: Opnd::Val(plse), byte_off: Opnd::Val(off) });
            b.store_global(pl, 0, vv, MemTy::B32, false);
        });
        StageInst::new("move.mla_o_store", Prim::M, "mla.o_store", contract_in(vec![lse_sv.clone()]), u).param("dtype", if cfg.split { "f32" } else { "bf16" }).param("form", "ih").emit(&mut b);
    }
    let mut f = b.finish();
    f.lower_opts.push("msblive".into());
    if sparse && !cfg.tdm_sparse {
        f.lower_opts.push("unpin_async".into());
    } else {
        if cfg.tdm_sparse {
            f.kd.push(("text_align".into(), 14));
        }
        // the relaxed scheduling mode 2 (the program owns the va_vdst / vm_vsrc waits: a TDM / DS load no longer drains the WMMA pipeline), least-recently-freed registers (no WAR waits
        // in mode 2) and VGPR-window grouping (fewer s_set_vgpr_msb). MI450, dense fast decode: qh16 B = 2 ctx = 256 5.51 -> 5.13 us (1.02 .. 1.08x the vendor), qh32 B = 8 ctx = 16384 split
        // 31.2 -> 30.3 us. TDM-gather sparse (`_tdm`) uses TDM 2D Gather instead of async copies, so it takes `mode2` + 4-slot rings safely as well.
        f.lower_opts.extend(["mode2".into(), "ralru".into(), "msbgroup".into()]);
        if cfg.xb {
            f.kd.push(("sched_xdl_nostall".into(), 1));
        }
    }
    f
}

// ------------------------------------------------------------------------------------------------------------------------------ the wide-tile prefill

/// One fast prefill kernel `mla_prefill_g1250_{a8w8,bf16}_{bm128,m32x8}[_causal][_sparse]`: 8 waves, `qt` 16-row Q tiles per wave (`_bm128`: 1, BM = 128; `_m32x8`: 2, BM = 256).
/// The block-sparse table of a fast kernel has one row per CTA query block of `BM` queries (`block_indices [B, S / BM, topk_blocks]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FastPrefillCfg {
    pub fp8: bool,
    pub causal: bool,
    pub sparse: bool,
    /// Q tiles of 16 queries per wave (1 or 2)
    pub qt: u8,
}

/// waves of a fast prefill CTA
pub const FPF_WAVES: i32 = 8;

impl FastPrefillCfg {
    /// queries per CTA
    pub fn bm(&self) -> i32 {
        16 * self.qt as i32 * FPF_WAVES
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
    /// dense causal: the first key tile that needs the mask (every tile below it lies strictly below the diagonal of every query of the CTA); the loop body has an UNMASKED form (tiles before it)
    /// and the masked one (the diagonal tiles). None: always masked (non-causal: never; sparse: the table's blocks are masked tile by tile)
    pub diag0: Option<ValueId>,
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
            _ => (b.bind_i32(tile * 64), None),
        }
    }
}

impl PipeBody for FastPrefillBody {
    fn stage(&mut self, b: &mut FnBuilder, _role: Role, key0: &amdgpu_dsl::I32, slot: &SlotIdx) {
        let t = b.bind_i32(key0.clone() >> 6);
        let (kb, _) = self.key_base(b, ev(t));
        let r = self.kv.at(slot);
        let kslot = b.bind_i32(r.base());
        let slot_k_bytes = 64 * self.krow;
        let rows_w = 64 / FPF_WAVES;
        // K rows (kb + 8 w ..): 8 rows per wave
        let koff = b.bind_i32((ev(kb) + ev(self.w) * rows_w) * ev(self.kstride));
        let klds = b.bind_i32(ev(kslot) + ev(self.w) * (rows_w * self.krow));
        let g0k = tdm_group0(b, self.pk, koff, Opnd::Val(klds));
        let voff = b.bind_i32((ev(kb) + ev(self.w) * rows_w) * ev(self.vstride));
        let vlds = b.bind_i32(ev(kslot) + slot_k_bytes + ev(self.w) * (rows_w * self.vrow));
        let g0v = tdm_group0(b, self.pv, voff, Opnd::Val(vlds));
        let (g1k, g1v) = (self.g1k, self.g1v);
        r.write(b, |b| {
            b.tensor_load_to_lds(Opnd::Val(g0k), Opnd::Val(g1k), None, TdmCpol::default());
            b.tensor_load_to_lds(Opnd::Val(g0v), Opnd::Val(g1v), None, TdmCpol::default());
        });
    }

    fn stage_complete(&mut self, b: &mut FnBuilder, _role: Role, _slot: &SlotIdx) {
        let ahead = self.depth as i32 - 2;
        b.wait_tensor((ahead * 2) as u8);
    }

    fn set_ring_depth(&mut self, slots: u8) {
        self.depth = slots;
    }

    fn prologue_compute(&mut self, _b: &mut FnBuilder, _role: Role, _t0: &TileIt) {}

    fn loop_state(&mut self, b: &mut FnBuilder) -> Vec<(DType, Opnd)> {
        let neg = b.c_f32(-1.0e30);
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
        v
    }

    fn bind_state(&mut self, vars: &[VarId]) {
        self.vars = vars.to_vec();
    }

    fn window(&mut self, b: &mut FnBuilder, _role: Role, t: &TileIt) {
        let c = self.cfg;
        let (m, g, lane) = (self.m, self.g, self.lane);
        let nt_q = self.tiles();
        let kv = self.kv.at(&t.cur);
        let sb = b.bind_i32(kv.base());
        let neg = b.c_f32(-1.0e30);
        let kind_qk = if c.fp8 { WmmaKind::Fp8_16x16x64 } else { WmmaKind::Bf16_16x16x32 };
        let nch = self.nchunk();
        let (kb, tile_ok) = self.key_base(b, t.key0() >> 6);
        // ---- S^T per 16-key block and Q tile: the K fragments of the block are read once and feed the chain of every Q tile ----
        let kofs = b.bind_i32(ev(m) * self.krow + ev(g) * 32);
        let s: Vec<Vec<ValueId>> = kv.read(b, |b| {
            let mut s: Vec<Vec<ValueId>> = vec![Vec::new(); nt_q];
            for j in 0..4i32 {
                let fa: Vec<ValueId> = (0..nch as i32)
                    .map(|ci| {
                        let ci_off = if c.fp8 { 80 * ci } else { (ci / 2) * 144 + (ci % 2) * 64 };
                        let lo = b.bind_i32(ev(sb) + ev(kofs) + (16 * j * self.krow + ci_off));
                        let hi = b.bind_i32(ev(lo) + 16);
                        b.load_lds_b128x2(lo, hi)
                    })
                    .collect();
                for i in 0..nt_q {
                    let mut acc: Option<Opnd> = None;
                    for ci in 0..nch {
                        let d = b.wmma(kind_qk, fa[ci], self.q[i][ci], acc);
                        acc = Some(Opnd::Val(d));
                    }
                    match acc {
                        Some(Opnd::Val(v)) => s[i].push(v),
                        _ => unreachable!(),
                    }
                }
            }
            s
        });
        let keyl = b.bind_i32(ev(kb) + ev(g) * 8);
        let diag_cond = self.diag0.map(|d| {
            let tt = b.bind_i32(t.key0() >> 6);
            b.bind_cond(!ev(tt).lt(ev(d)))
        });
        // per Q tile: the logits, the softmax, P
        let mut pas: Vec<Vec<ValueId>> = Vec::new();
        let mut alphas: Vec<ValueId> = Vec::new();
        for i in 0..nt_q {
            // ---- the base-2 logits (32 per lane: keys 16 j + 8 g + r), masked: causal (key > query), sparse (an absent block) ----
            let qrow = b.add_i32(self.qw[i], Opnd::Val(m));
            let mut vals: Vec<ValueId> = Vec::with_capacity(32);
            for j in 0..4i32 {
                for r in 0..8u8 {
                    let si = b.frag_slice(Opnd::Val(s[i][j as usize]), r, 1);
                    let sf = f32_of(b, si);
                    vals.push(b.mul_f32(sf, self.cscale));
                }
            }
            let mask_one = |b: &mut FnBuilder, v: ValueId, j: i32, r: u8, causal: bool| -> Opnd {
                let mut ok: Option<ValueId> = tile_ok;
                if causal {
                    let key = b.add_i32(keyl, Opnd::I32(16 * j + r as i32));
                    let le = match ok {
                        None => b.cmp(CmpPred::Le, CmpTy::I32, key, qrow),
                        Some(o) => {
                            // both: an absent block masks every key (select the key bound itself out of range)
                            let big = b.c_i32(i32::MAX);
                            let k2 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(o), a: Opnd::Val(key), b: Opnd::Val(big) });
                            b.cmp(CmpPred::Le, CmpTy::I32, k2, qrow)
                        }
                    };
                    ok = Some(le);
                }
                match ok {
                    Some(o) => Opnd::Val(b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(o), a: Opnd::Val(v), b: Opnd::Val(neg) })),
                    None => Opnd::Val(v),
                }
            };
            let mut x: Vec<Opnd> = vals.iter().map(|v| Opnd::Val(*v)).collect();
            match diag_cond {
                Some(on_diag) => {
                    // dense causal: a wave-uniform branch around the mask (VALU only): the tiles strictly below the diagonal of every query of the CTA keep the raw logits
                    let xv = b.declare_vars(&vals.iter().map(|v| (DType::F32, Opnd::Val(*v))).collect::<Vec<_>>());
                    b.begin_if(on_diag);
                    for j in 0..4i32 {
                        for r in 0..8u8 {
                            let k = (8 * j + r as i32) as usize;
                            let o = mask_one(b, vals[k], j, r, true);
                            b.set_var(xv[k], o);
                        }
                    }
                    b.end_if();
                    x = xv.iter().map(|v| Opnd::Var(*v)).collect();
                }
                None => {
                    for j in 0..4i32 {
                        for r in 0..8u8 {
                            let k = (8 * j + r as i32) as usize;
                            x[k] = mask_one(b, vals[k], j, r, c.causal);
                        }
                    }
                }
            }
            // ---- the row maximum: the lane's 32 values and lane l ^ 16's (one v_permlane_xor_b32): no LDS ----
            let (m_new, alpha) = online_max(b, &x, Opnd::Var(self.vars[PF_VARS * i]));
            let mut lsum = b.mul_f32(Opnd::Var(self.vars[PF_VARS * i + 1]), alpha);
            let d: Vec<ValueId> = (0..32).map(|r| b.sub_f32(x[r].clone(), m_new)).collect();
            let mut p: Vec<ValueId> = (0..32).map(|r| b.exp2_f32(d[r])).collect();
            // a fully masked run keeps m = -1e30: its exp2(0) = 1 must not count. Only an absent sparse block can leave a row without a valid key at its FIRST tile; the dense causal
            // loop starts at key block 0 (key 0 <= every query), so m is finite from tile 0 on and a masked logit (-1e30) gives exp2(-1e30 - m) = 0 exactly: no guard
            if tile_ok.is_some() {
                let z = b.c_f32(0.0);
                for r in 0..32 {
                    let o = b.cmp(CmpPred::Gt, CmpTy::F32, x[r].clone(), Opnd::F32(-1.0e29));
                    p[r] = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(o), a: Opnd::Val(p[r]), b: Opnd::Val(z) });
                }
            }
            for r in 0..32 {
                lsum = b.add_f32(lsum, p[r]);
            }
            // ---- P as the B fragments (registers): lane (m, g) = query m, keys 16 j + 8 g + r ----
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
            pas.push(pa);
            alphas.push(alpha);
            b.set_var(self.vars[PF_VARS * i], Opnd::Val(m_new));
            b.set_var(self.vars[PF_VARS * i + 1], Opnd::Val(lsum));
        }
        // ---- lazy rescale of O^T: the query is `lane % 16` of the accumulator, alpha one scalar per lane ----
        let vars = self.vars.clone();
        for i in 0..nt_q {
            let grew = b.cmp(CmpPred::Lt, CmpTy::F32, alphas[i], Opnd::F32(1.0));
            let any = b.let_(Op::AnyLane(Opnd::Val(grew)));
            b.begin_if(any);
            for nt in 0..8 {
                for r in 0..8u8 {
                    b.var_scale_lane(vars[PF_VARS * i + 2 + nt], r, alphas[i]);
                }
            }
            b.end_if();
        }
        // ---- O^T += V^T P^T: A = V^T from the transposing reads (shared by every Q tile), B = P ----
        let sv = b.bind_i32(ev(sb) + 64 * self.krow);
        kv.read(b, |b| {
            if c.fp8 {
                let vl = b.bind_i32((((ev(lane) >> 4) << 3) + (ev(lane) & 3) + (((ev(lane) >> 3) & 1) << 2)) * self.vrow + (((ev(lane) >> 2) & 1) << 3));
                let fvs: Vec<ValueId> = (0..8i32)
                    .map(|nt| {
                        let a: Vec<ValueId> = (0..4i32).map(|jj| b.bind_i32(ev(sv) + ev(vl) + (16 * jj * self.vrow + 16 * nt))).collect();
                        b.load_lds_tr_b8x4(a[0], a[1], a[2], a[3])
                    })
                    .collect();
                for i in 0..nt_q {
                    for nt in 0..8 {
                        let o = vars[PF_VARS * i + 2 + nt];
                        let d = b.wmma(WmmaKind::Fp8_16x16x64, fvs[nt], pas[i][0], Some(Opnd::Var(o)));
                        b.set_var(o, Opnd::Val(d));
                    }
                }
            } else {
                let vl = b.bind_i32(((ev(lane) >> 4) * 8 + (ev(lane) & 7)) * self.vrow + ((ev(lane) >> 3) & 1) * 16);
                for e in 0..2i32 {
                    let fvs: Vec<ValueId> = (0..8i32)
                        .map(|nt| {
                            let halves: Vec<Opnd> = (0..2i32)
                                .map(|h| {
                                    let a = b.bind_i32(ev(sv) + ev(vl) + (16 * (2 * e + h) * self.vrow + 32 * nt));
                                    Opnd::Val(b.load_lds_tr16_b128(a))
                                })
                                .collect();
                            b.frag_cat(&halves)
                        })
                        .collect();
                    for i in 0..nt_q {
                        for nt in 0..8 {
                            let o = vars[PF_VARS * i + 2 + nt];
                            let d = b.wmma(WmmaKind::Bf16_16x16x32, fvs[nt], pas[i][e as usize], Some(Opnd::Var(o)));
                            b.set_var(o, Opnd::Val(d));
                        }
                    }
                }
            }
        });
    }
}

/// The fast prefill kernel of `cfg`: grid `(S / BM, H, B)`, 256 threads (8 wave32), `BM` queries x one head per CTA; the other contracts and the kernel arguments are those of `build_prefill`
/// (S a multiple of BM; sparse: `block_indices` has one row per BM-query block).
pub fn build_prefill_fast(name: &str, cfg: FastPrefillCfg) -> Function {
    assert!(cfg.qt == 1 || cfg.qt == 2, "fast prefill: 1 or 2 Q tiles per wave");
    let qt = cfg.qt as usize;
    let bm = cfg.bm();
    let abi = super::PrefillAbi::of(&cfg.as_base());
    let elem = if cfg.fp8 { 1 } else { 2 };
    let (krow, vrow) = (super::PF_HD * elem, super::PF_VD * elem);
    let mut b = FnBuilder::new(name, (32 * FPF_WAVES) as u32);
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
    // ---- LDS: the 2-slot K | V ring only (K and V rows TDM-padded by +16 B per 64 B / 128 B interval): no exchange tiles, no output staging ----
    let krow_lds = if cfg.fp8 { 3 * 80 } else { 3 * 144 };
    let vrow_lds = vrow + 16;
    let slot_bytes = (64 * krow_lds + 64 * vrow_lds) as i64;
    let mut lds = LdsPlan::new();
    let kv = lds.ring("KV", slot_bytes, 2, Layout::Linear);
    lds.commit(&mut b);
    // ---- lanes, scalars ----
    let kp = |b: &mut FnBuilder, off: u32| b.let_(Op::KernargPtr { offset: off });
    let (pq, pk, pv, po, plse) = (kp(&mut b, abi.q), kp(&mut b, abi.k), kp(&mut b, abi.v), kp(&mut b, abi.o), kp(&mut b, abi.lse));
    let tid = b.let_(Op::WorkitemId);
    let qb_raw = b.let_(Op::WorkgroupIdX);
    let hh = b.let_(Op::WorkgroupIdY);
    let bi = b.let_(Op::WorkgroupIdZ);
    let lane = b.let_(Op::AndI32(Opnd::Val(tid), Opnd::I32(31)));
    let wv = b.let_(Op::LshrI32(Opnd::Val(tid), Opnd::I32(5)));
    let w = b.read_first_lane(wv);
    let m = b.let_(Op::AndI32(Opnd::Val(lane), Opnd::I32(15)));
    let g = b.let_(Op::LshrI32(Opnd::Val(lane), Opnd::I32(4)));
    let s_v = b.let_(Op::KernargI32 { offset: abi.s });
    let h_v = b.let_(Op::KernargI32 { offset: abi.h });
    // causal: the LONGEST query blocks first (LPT: block = QB - 1 - workgroup x), so the short blocks fill the machine's tail
    let qb = if cfg.causal { b.bind_i32((ev(s_v) >> bm.trailing_zeros() as i32) - 1 - ev(qb_raw)) } else { qb_raw };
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
    let mut qf: Vec<Vec<ValueId>> = Vec::new();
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
    // ---- the tensor descriptors of a wave's 8 rows of K / V (rows `H row` apart; V padded by 4 dwords = 16 B per row) ----
    let rows_w = 64 / FPF_WAVES;
    let desc = |b: &mut FnBuilder, base: ValueId, row: i32, stride: ValueId, pad: Option<(u16, u16)>| -> ValueId {
        let tile = TensorTile { data_size: 1, tensor_dim: [Opnd::I32(row), Opnd::Val(s_v)], stride0: Opnd::Val(stride), tile: [row as u16, rows_w as u16], pad, wg_mask: 0 };
        b.tensor_desc_2d(&tile, Opnd::Val(base), Opnd::I32(0), Opnd::I32(0)).1
    };
    let k_pad = if cfg.fp8 { Some((16u16, 4u16)) } else { Some((32u16, 4u16)) };
    let g1k = desc(&mut b, pk_bh, krow, kstride, k_pad);
    let g1v = desc(&mut b, pv_bh, vrow, vstride, Some(((vrow / 4) as u16, 4)));
    // ---- the key range: causal up to the end of the query block (sparse: the table's blocks) ----
    let nblk_v = b.bind_i32(ev(s_v) >> 6);
    let lg_bm = bm.trailing_zeros() as i32;
    let (bidx_row, topk_v, nkv) = if cfg.sparse {
        let pb = kp(&mut b, abi.bidx);
        let topk = b.let_(Op::KernargI32 { offset: abi.topk });
        let qbn = b.bind_i32(ev(s_v) >> lg_bm);
        let rowi = b.bind_i32((ev(bi) * ev(qbn) + ev(qb)) * ev(topk) * 4);
        (Some((pb, rowi)), Some(topk), topk)
    } else {
        let n = if cfg.causal { b.bind_i32((ev(qb) + 1) << (lg_bm - 6)) } else { nblk_v };
        (None, None, n)
    };
    // ---- the main loop ----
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
        qw: qws.clone(),
        q: qf,
        cscale,
        bidx: bidx_row.map(|x| x.0),
        bidx_off: bidx_row.map(|x| x.1),
        topk: topk_v,
        nblk: if cfg.sparse { Some(nblk_v) } else { None },
        depth: 2,
        vars: Vec::new(),
        diag0: if cfg.causal && !cfg.sparse { Some(b.bind_i32(ev(qb) << (lg_bm - 6))) } else { None },
    };
    let state_sv;
    {
        let mut u = Units::new();
        let klen = b.bind_i32(ev(nkv) * super::PF_BN);
        let (_, st) = u.capture(&mut b, "mainloop", |b| {
            let mut pipe = Pipeline::new(Cadence::OneWindow, nkv, klen, super::PF_BN, Ext::c(4096));
            pipe.slots = 2;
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
                let orow = b.bind_i32((ev(bi) * ev(tok_per_b) + (ev(qws[i]) + ev(m)) * ev(h_v) + ev(hh)) * 256 + ev(g) * 16);
                let po_q = b.let_(Op::PtrAdd { base: Opnd::Val(po), byte_off: Opnd::Val(orow) });
                for nt in 0..8usize {
                    let ov = state_sv.values[base + 2 + nt];
                    let y: Vec<ValueId> = (0..8u8)
                        .map(|r| {
                            let e = b.frag_slice(Opnd::Val(ov), r, 1);
                            let ef = f32_of(b, e);
                            b.mul_f32(ef, inv)
                        })
                        .collect();
                    let parts: Vec<Opnd> = (0..4).map(|k| Opnd::Val(b.cvt_pk_bf16_f32(y[2 * k], y[2 * k + 1]))).collect();
                    let f = b.frag_cat(&parts);
                    b.store_global(po_q, 32 * nt as u32, f, MemTy::B128, false);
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
    let mut f = b.finish();
    f.lower_opts.push("msblive".into());
    f
}

// keep the shared-token constants referenced (the fast form re-derives the page geometry from them)
const _: () = {
    assert!(DV == 512 && ROPE_OFF == PAGE_TOKENS * DV);
};
