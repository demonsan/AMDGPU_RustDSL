//! The gfx1250 absorbed MLA decode stage library, generation 2 (docs/g1250-mla-v4.md): composable stage instances of the dense and sparse decode kernels `mla_decode_g1250_qh<H>[_kvsplit]`
//! and `mla_decode_sparse_g1250_qh<H>[_2src][_kvsplit]`, all built on the shared window of `mla.rs` (`MlaBody`: K Q^T, online base-2 softmax, P V, 4 waves, 64-token pages).
//!
//! The kernel is a sequence of stage instances (`StageInst`, one `Node::Stage` region each; keys in `amdgpu-kernels::stage_registry`):
//! * `move.mla_q_load` (M): the Q fragments of every head group of the CTA into registers (`QTILES = ceil(qh / 16)` sets of 9 `Frag8`)
//! * `move.mla_index_stage` (M): the sequence's page ids (dense) or the unified token table of the top-k indices (+ the sliding window of the 2-source form) into LDS
//! * `mma.mla_v4` (A, the main loop): the pipeline over windows of two 64-token KV pages around [`MlaV4Body`]: the producer (`KvSrc::Dense`: tensor data mover page
//!   copies; `KvSrc::Sparse`: per-token `global_load_async_to_lds_b128` gathers), `K Q^T` (9 fp8 WMMA 16x16x64 per page per Q tile; the K fragments are read once per page
//!   and shared by every Q tile), the online softmax (`online.softmax`, base 2) and `P V` (the transposing LDS reads `ds_load_tr8_b64`, shared by every Q tile)
//! * `map.mla_finalize` (E): the row sums, `O / l * ks` as bf16 (or f32) into an LDS block over the dead KV ring, the natural-log LSE
//! * `move.mla_o_store` (M): the block to global memory: final `O [B, H, 512] bf16` + `LSE [B, H]` or, in the split form, the partials
//!   `O [B, splits, H, 512] f32` + `LSE [B, splits, H]` for `mla_reduce_g1250_d512`.
//!
//! Heads: a CTA runs `QTILES = min(qh, 64) / 16` Q tiles (a tile of 8 heads, `qh8`, runs 16 rows with the heads duplicated and the extra rows not stored) on the KV pages it
//! stages once; `qh128` is two CTAs of 4 Q tiles on `grid.x`. Splits: grid `z`; a split covers `pps` (kernarg) pages of the sequence from page `z * pps`; a split with no page
//! publishes `LSE = -inf` (it recomputes the last page and the reduce gives it weight 0).
//!
//! Sparse: `topk_idx [B, KTOP] i32` (`KTOP` a multiple of 64; an entry `< 0` is masked to `-inf` and its token row clamped to 0 for the gather) over a flat `KV [rows, 576]`
//! pool; the `_2src` form appends the sliding window `KV_swa [B, swa_cap, 576]` (`swa_len` tokens) after the top-k tokens.

pub mod fast;
pub mod v41;

use amdgpu_dsl::{ev, CachePolicy, CmpPred, CmpTy, DType, Ext, FnBuilder, Function, MemTy, Op, Opnd, StageContract, StageVal, TdmCpol, TensorTile, ValueId, VarId, WaitCtr, WmmaKind};
use amdgpu_tile::lane::{Role, TileIt};
use amdgpu_tile::shared::{Layout, LdsPlan, Shared, SlotIdx};

use super::mla::{PageLayout, DV, D as DK, PAGES, PAGE_BYTES, PAGE_TOKENS, ROPE_OFF};
use crate::gemm::tdm::tdm_group0;
use crate::stage::{Prim, StageInst};
use crate::weave::Units;
use crate::{Cadence, PipeBody, Pipeline};

/// pages per sequence the LDS page table holds (ctx <= 65536)
pub const MAX_PAGES: i32 = 1024;
/// token positions of the sparse index table (top-k + sliding window)
pub const MAX_POS: i32 = 4096;
/// the KV source of the window
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvSrc {
    /// paged pool: 64-token pages (nope plane then rope plane) copied by the tensor data mover
    Dense,
    /// per-token gathers from a flat `[rows, 576]` pool by a top-k index table (`two_src`: then the sliding-window buffer)
    Sparse { two_src: bool },
}

/// One decode kernel of the family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodeCfg {
    /// query heads (8, 16, 32, 64, 128)
    pub qh: u32,
    pub src: KvSrc,
    /// the KV-split form (grid z = splits; partial O / LSE)
    pub split: bool,
    /// ring depth of the window pipeline
    pub slots: u8,
}

impl DecodeCfg {
    pub fn new(qh: u32, src: KvSrc, split: bool) -> DecodeCfg {
        assert!([8, 16, 32, 64, 128].contains(&qh), "MLA decode: qh 8 / 16 / 32 / 64 / 128");
        // the sparse gathers: a 2-slot ring (the next tile's 36 copies per lane in flight while the window computes; a third slot would put 72 copies in flight, past the 6-bit ASYNCcnt the formal model bounds)
        DecodeCfg { qh, src, split, slots: if matches!(src, KvSrc::Sparse { .. }) { 2 } else { 3 } }
    }
    /// Q tiles per CTA
    pub fn qtiles(&self) -> usize {
        (self.qh.min(64) as usize).div_ceil(16)
    }
    /// valid rows of a Q tile (8 for `qh8`)
    pub fn rows(&self) -> u32 {
        self.qh.min(16)
    }
    /// CTAs along grid.x
    pub fn hgroups(&self) -> u32 {
        self.qh.div_ceil(64)
    }
    /// heads per CTA
    pub fn heads_cta(&self) -> u32 {
        self.rows() * self.qtiles() as u32
    }
}

fn f32_of(b: &mut FnBuilder, v: ValueId) -> ValueId {
    b.let_(Op::BitcastF32(Opnd::Val(v)))
}

/// The state of one Q tile: its Q fragments and its cross-wave exchange tiles.
#[derive(Clone)]
pub struct QTile {
    /// B operand of S^T: 9 x Frag8 (head m, dims 64 c + 32 g ..)
    pub q: Vec<ValueId>,
    /// page maxima (8 x 16 f32), P (4 waves x 32 lanes x 8 bytes per page), alpha (4 x 16 f32)
    pub red: Shared,
    pub pbuf: Shared,
    pub abuf: Shared,
}

/// The window body of the v4 decode: `MlaBody` generalized to several Q tiles and the sparse producer.
pub struct MlaV4Body {
    pub src: KvSrc,
    pub kv: Shared,
    pub qt: Vec<QTile>,
    pub pkv: ValueId,
    /// dense: the page table (`ptab[page]`); sparse: the token table (`itab[position]`, i32: row or -1)
    pub tab: Shared,
    /// valid tokens of this CTA's range (local: token 0 = the first token of the split)
    pub ctx: ValueId,
    pub g1: ValueId,
    pub w: ValueId,
    pub m: ValueId,
    pub g: ValueId,
    pub lane: ValueId,
    pub tid: ValueId,
    pub kofs: ValueId,
    pub rofs: ValueId,
    pub vofs: ValueId,
    pub kdelta: Vec<i32>,
    pub vdelta: Vec<i32>,
    pub layout: PageLayout,
    /// qs * ks * softmax scale * log2(e)
    pub cscale: ValueId,
    /// first page of the CTA's range (absolute) and the last page of the range (absolute)
    pub page_lo: ValueId,
    pub page_last: ValueId,
    /// the pointer the gathers read (sparse; the pool or the sliding-window rows of the sequence) and the rows it holds (kernarg values: an index is clamped into 0 .. rows - 1)
    pub rows: Option<ValueId>,
    /// 2-source decode: (the sliding-window pool pointer, ktop): a page at or past position ktop gathers from the window pool (rows b * swa_cap + j of it)
    pub swa: Option<(ValueId, ValueId)>,
    /// the absolute start position of the part's last page
    pub last_start: Option<ValueId>,
    pub depth: u8,
    /// the running state handed over from the part before (2-source decode): the loop starts from these variables instead of the empty state
    pub carry: Option<Vec<VarId>>,
    pub vars: Vec<VarId>,
}

/// Loop-state variables per Q tile: running max, partial row sum, 8 O tiles.
const VARS_PER_TILE: usize = 10;

impl MlaV4Body {
    fn t(&self) -> usize {
        self.qt.len()
    }

    /// K Q^T of the tile in `slot` for page `pg` and every Q tile: the K fragments once, the WMMA chain per tile (one Frag8 per tile).
    fn s_page(&self, b: &mut FnBuilder, slot: &SlotIdx, pg: i32) -> Vec<ValueId> {
        let kv = self.kv.at(slot);
        let sb = b.bind_i32(kv.base());
        let pb = b.bind_i32(ev(sb) + pg * self.layout.slot_bytes);
        let nope_row = b.bind_i32(ev(pb) + ev(self.kofs));
        let rope_row = b.bind_i32(ev(pb) + ev(self.rofs));
        kv.read(b, |b| {
            let fa: Vec<ValueId> = (0..9)
                .map(|c| {
                    let lo = if c < 8 { b.bind_i32(ev(nope_row) + self.kdelta[c as usize]) } else { b.bind_i32(ev(rope_row)) };
                    let hi = b.bind_i32(ev(lo) + 16);
                    b.load_lds_b128x2(lo, hi)
                })
                .collect();
            (0..self.t())
                .map(|i| {
                    let mut acc: Option<Opnd> = None;
                    for c in 0..9 {
                        let d = b.wmma(WmmaKind::Fp8_16x16x64, fa[c], self.qt[i].q[c], acc);
                        acc = Some(Opnd::Val(d));
                    }
                    match acc {
                        Some(Opnd::Val(v)) => v,
                        _ => unreachable!(),
                    }
                })
                .collect()
        })
    }

    fn stage_dense(&mut self, b: &mut FnBuilder, key0: &amdgpu_dsl::I32, slot: &SlotIdx) {
        // the tile's pages (clamped to the CTA's last page): their ids from the LDS page table, each wave a quarter of each
        let t0 = b.bind_i32(key0.clone() >> 6);
        let r = self.kv.at(slot);
        for pg in 0..PAGES {
            let tp = b.bind_i32(ev(t0) + ev(self.page_lo) + pg);
            let tc0 = b.let_(Op::MinI32(Opnd::Val(tp), Opnd::Val(self.page_last)));
            let tc = b.bind_i32(ev(tc0).max(0).min(MAX_PAGES - 1));
            let ta = b.bind_i32((ev(tc) << 2) + self.tab.base as i32);
            let pidv = self.tab.at(&SlotIdx::new(Opnd::I32(0), Opnd::I32(0))).read(b, |b| b.load_lds(ta, MemTy::B32));
            let pid = b.read_first_lane(pidv);
            b.assume_trusted(pid, Ext::c(0), Ext::sym("P") - Ext::c(1), "host contract: every page-table entry < P, the KV pool's page count (KV holds P x 36864 bytes)");
            let off = b.bind_i32(ev(pid) * PAGE_BYTES + ev(self.w) * (PAGE_BYTES / 4));
            let lds = b.bind_i32(r.base() + pg * self.layout.slot_bytes + ev(self.w) * self.layout.quarter_lds);
            let g0 = tdm_group0(b, self.pkv, off, Opnd::Val(lds));
            let g1 = self.g1;
            r.write(b, |b| b.tensor_load_to_lds(Opnd::Val(g0), Opnd::Val(g1), None, TdmCpol::default()));
        }
    }

    /// The sparse producer, in the chunk order of the dense async path (`mla.rs`): a page is 18 chunks of 2 KB (16 of the nope plane = 4 token rows each, then 2 of the
    /// rope plane = 32 token rows each), thread `t` copies the 16 bytes at `16 t` of every chunk - `global_load_async_to_lds_b128`, 18 per lane per page. Chunk `k < 16`:
    /// thread t = (wave w, lane l) takes token `4 k + w`, bytes `16 l` of its row (the row index is wave-uniform); rope chunk `j`: token `32 j + t / 4`, bytes
    /// `512 + 16 (t % 4)` of its row (a per-lane index). The destinations are `slot + at(16 t) + at(2048 k)`, the form the async-overlap proof reads exactly.
    fn stage_sparse(&mut self, b: &mut FnBuilder, key0: &amdgpu_dsl::I32, slot: &SlotIdx) {
        let r = self.kv.at(slot);
        let abs0 = b.bind_i32(ev(self.page_lo) * 64 + key0.clone());
        let last_start = self.last_start.unwrap();
        let layout = self.layout;
        let (w, lane, tid) = (self.w, self.lane, self.tid);
        let cap = MAX_POS + 256;
        let l16 = layout.at_expr(b, ev(tid) * 16);
        for pg in 0..PAGES {
            let pp = b.bind_i32(ev(abs0) + 64 * pg);
            let pc = b.let_(Op::MinI32(Opnd::Val(pp), Opnd::Val(last_start)));
            let tab0 = SlotIdx::new(Opnd::I32(0), Opnd::I32(0));
            // the entries of the wave's 16 nope tokens (4 k + w): uniform; the 2 rope tokens' entries per lane (32 j + t / 4)
            let tw = b.bind_i32(((ev(pc) + ev(w)).max(0).min(cap - 64) << 2) + self.tab.base as i32);
            let tr = b.bind_i32(((ev(pc) + (ev(tid) >> 2)).max(0).min(cap - 64) << 2) + self.tab.base as i32);
            let (ents, rents): (Vec<ValueId>, Vec<ValueId>) = self.tab.at(&tab0).read(b, |b| {
                let e: Vec<ValueId> = (0..16)
                    .map(|k| {
                        let a = b.bind_i32(ev(tw) + 16 * k);
                        let v = b.load_lds(a, MemTy::B32);
                        let u = b.read_first_lane(v);
                        b.bitcast_i32(u)
                    })
                    .collect();
                let rr: Vec<ValueId> = (0..2)
                    .map(|j| {
                        let a = b.bind_i32(ev(tr) + 128 * j);
                        let v = b.load_lds(a, MemTy::B32);
                        b.bitcast_i32(v)
                    })
                    .collect();
                (e, rr)
            });
            let lds0 = b.bind_i32(r.base() + pg * self.layout.slot_bytes + ev(l16));
            // the gathers of one source: `base` the pool pointer (rows of 576 bytes), `rows` the number of rows it holds (an index is clamped into 0 .. rows - 1)
            // (2-source: the wave-uniform select of the page's source pool, both of `rows` rows: accesses are proven against both)
            let swa = self.swa;
            let rows = self.rows.unwrap();
            let base: Opnd = match swa {
                Some((sp, ktop)) => {
                    // the page's source pool: a wave-uniform select (`s_cselect_b64`) of the two kernarg pointers, the condition a signed compare of
                    // uniform integers (the page start through a readfirstlane); accesses are proven against both pools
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
            r.write(b, |b| {
                for k in 0..16i32 {
                    let ga = addr(b, ents[k as usize], ev(lane) * 16);
                    let la = b.bind_i32(ev(lds0) + layout.at(2048 * k));
                    b.load_async_lds_b128(la, ga, 0);
                }
                for j in 0..2i32 {
                    let ga = addr(b, rents[j as usize], (ev(tid) & 3) * 16 + 512);
                    let la = b.bind_i32(ev(lds0) + layout.at(2048 * (16 + j)));
                    b.load_async_lds_b128(la, ga, 0);
                }
            });
        }
    }
}

impl PipeBody for MlaV4Body {
    fn stage(&mut self, b: &mut FnBuilder, _role: Role, key0: &amdgpu_dsl::I32, slot: &SlotIdx) {
        match self.src {
            KvSrc::Dense => self.stage_dense(b, key0, slot),
            KvSrc::Sparse { .. } => self.stage_sparse(b, key0, slot),
        }
    }

    fn stage_complete(&mut self, b: &mut FnBuilder, _role: Role, _slot: &SlotIdx) {
        // the counters are in order: the tiles staged after the next one (depth - 2 of them) stay in flight; t + 1 is complete
        let ahead = self.depth as i32 - 2;
        match self.src {
            KvSrc::Dense => b.wait_tensor((ahead * PAGES) as u8),
            KvSrc::Sparse { .. } => {
                let n = ahead * PAGES * 18;
                assert!(n <= 63, "MLA sparse: {n} gathers in flight exceed ASYNCcnt (6 bits): use a shallower ring");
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
        let mut v = Vec::new();
        for i in 0..self.t() {
            let at = |k: usize| self.carry.as_ref().map(|c| Opnd::Var(c[VARS_PER_TILE * i + k]));
            v.push((DType::F32, at(0).unwrap_or(Opnd::Val(neg))));
            v.push((DType::F32, at(1).unwrap_or(Opnd::Val(zf))));
            for k in 0..8 {
                let init = match at(2 + k) {
                    Some(o) => o,
                    None => Opnd::Val(b.frag_cat(&[Opnd::I32(0); 8])),
                };
                v.push((WmmaKind::Fp8_16x16x64.acc_ty(), init));
            }
        }
        v
    }

    fn bind_state(&mut self, vars: &[VarId]) {
        self.vars = vars.to_vec();
    }

    fn window(&mut self, b: &mut FnBuilder, _role: Role, t: &TileIt) {
        let nt = self.t();
        let (w, m, g, lane) = (self.w, self.m, self.g, self.lane);
        let kv = self.kv.at(&t.cur);
        let tix = SlotIdx::new(Opnd::I32(0), t.it);
        let sb = b.bind_i32(kv.base());
        let neg = b.c_f32(-1.0e30);
        let sparse = matches!(self.src, KvSrc::Sparse { .. });
        // ---- S^T per page for every Q tile, then the base-2 logits (masked in the peeled last tile, and per token for the sparse tables) ----
        let mut s: Vec<Vec<ValueId>> = vec![Vec::new(); nt];
        for pg in 0..PAGES {
            let sv = self.s_page(b, &t.cur, pg);
            for i in 0..nt {
                s[i].push(sv[i]);
            }
        }
        // sparse: the table entries of the lane's tokens (each page clamped to `last_start <= (npages - 1) * 64` so odd/empty 2-page windows never read past initialized `TAB`)
        let mut valid: Vec<Vec<ValueId>> = Vec::new();
        if sparse {
            let tab0 = SlotIdx::new(Opnd::I32(0), Opnd::I32(0));
            let last_start = self.last_start.unwrap();
            for pg in 0..PAGES {
                let abs_pg = b.bind_i32(ev(self.page_lo) * 64 + t.key0() + (64 * pg));
                let page_start = b.let_(Op::MinI32(Opnd::Val(abs_pg), Opnd::Val(last_start)));
                let a0 = b.bind_i32(((ev(page_start) + ev(w) * 16 + ev(g) * 8).max(0).min(MAX_POS + 256 - 8) << 2) + self.tab.base as i32);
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
        let mut x: Vec<Vec<ValueId>> = Vec::with_capacity(nt);
        let mut ok_all: Vec<ValueId> = Vec::new();
        for i in 0..nt {
            let mut xi: Vec<ValueId> = Vec::with_capacity(8 * PAGES as usize);
            for pg in 0..PAGES {
                let sx = s[i][pg as usize];
                let tok0 = b.bind_i32(t.key0() + (64 * pg) + ev(w) * 16 + ev(g) * 8);
                for r in 0..8u8 {
                    let si = b.frag_slice(Opnd::Val(sx), r, 1);
                    let sf = f32_of(b, si);
                    let v = b.mul_f32(sf, self.cscale);
                    // the validity of the token: inside the CTA's range (the peeled last tile) and, sparse, a non-negative table entry
                    let mut ok: Option<ValueId> = None;
                    if sparse {
                        let mut e = valid[pg as usize][r as usize];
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
                            if i == 0 {
                                ok_all.push(o);
                            }
                            xi.push(b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(o), a: Opnd::Val(v), b: Opnd::Val(neg) }));
                        }
                        None => xi.push(v),
                    }
                }
            }
            x.push(xi);
        }
        // ---- tile maxima per head: 8 partials through LDS (every Q tile's partials, then one barrier) ----
        let mut mx: Vec<ValueId> = Vec::with_capacity(nt);
        for i in 0..nt {
            let mut mi = x[i][0];
            for r in 1..x[i].len() {
                mi = b.max_f32(mi, x[i][r]);
            }
            mx.push(mi);
        }
        for i in 0..nt {
            let red_w = b.bind_i32(ev(w) * 128 + ev(g) * 64 + ev(m) * 4 + self.qt[i].red.base as i32);
            self.qt[i].red.at(&tix).write(b, |b| b.store_lds(red_w, mx[i], MemTy::B32, false));
        }
        b.wait_lds(0);
        b.barrier();
        let mut m_new: Vec<ValueId> = Vec::new();
        let mut alpha: Vec<ValueId> = Vec::new();
        for i in 0..nt {
            let pm = self.qt[i].red.at(&tix).read(b, |b| {
                let mut pm: Option<ValueId> = None;
                for k in 0..8 {
                    let a = b.bind_i32(ev(m) * 4 + (k * 64 + self.qt[i].red.base as i32));
                    let v = b.load_lds(a, MemTy::B32);
                    let vf = f32_of(b, v);
                    pm = Some(match pm {
                        None => vf,
                        Some(p) => b.max_f32(p, vf),
                    });
                }
                pm.unwrap()
            });
            let vm = Opnd::Var(self.vars[VARS_PER_TILE * i]);
            let mn = b.max_f32(vm, pm);
            let dm = b.sub_f32(vm, mn);
            alpha.push(b.exp2_f32(dm));
            m_new.push(mn);
        }
        let mut lsum: Vec<ValueId> = Vec::new();
        let mut p: Vec<Vec<ValueId>> = Vec::new();
        for i in 0..nt {
            let mut ls = b.mul_f32(Opnd::Var(self.vars[VARS_PER_TILE * i + 1]), alpha[i]);
            // exponents, exps, sums batched (distinct registers: no TRANS write-after-read v_nop)
            let d: Vec<ValueId> = (0..x[i].len()).map(|r| b.sub_f32(x[i][r], m_new[i])).collect();
            let mut pi: Vec<ValueId> = (0..x[i].len()).map(|r| b.exp2_f32(d[r])).collect();
            if sparse {
                // a fully masked token run keeps m = -1e30: its exp2(0) = 1 must not count
                let z = b.c_f32(0.0);
                for r in 0..pi.len() {
                    pi[r] = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(ok_all[r]), a: Opnd::Val(pi[r]), b: Opnd::Val(z) });
                }
            }
            for r in 0..pi.len() {
                ls = b.add_f32(ls, pi[r]);
            }
            lsum.push(ls);
            p.push(pi);
        }
        // ---- P (fp8, one 1 KB block per page) and alpha through LDS, every Q tile, one barrier ----
        for i in 0..nt {
            let pw = b.bind_i32(ev(self.lane) * 32 + ev(w) * 8 + self.qt[i].pbuf.base as i32);
            let aw = b.bind_i32(ev(w) * 64 + ev(m) * 4 + self.qt[i].abuf.base as i32);
            let pi = p[i].clone();
            self.qt[i].pbuf.at(&tix).write(b, |b| {
                for pg in 0..PAGES as usize {
                    let p0 = b.cvt_pk_fp8x4_f32(pi[8 * pg], pi[8 * pg + 1], pi[8 * pg + 2], pi[8 * pg + 3]);
                    let p1 = b.cvt_pk_fp8x4_f32(pi[8 * pg + 4], pi[8 * pg + 5], pi[8 * pg + 6], pi[8 * pg + 7]);
                    let a0 = b.add_i32(pw, Opnd::I32(1024 * pg as i32));
                    b.store_lds(a0, p0, MemTy::B32, false);
                    let a1 = b.add_i32(pw, Opnd::I32(1024 * pg as i32 + 4));
                    b.store_lds(a1, p1, MemTy::B32, false);
                }
            });
            self.qt[i].abuf.at(&tix).write(b, |b| b.store_lds(aw, alpha[i], MemTy::B32, false));
        }
        b.wait_lds(0);
        b.barrier();
        // the A fragments of P: wave j's 8 bytes of lane (m, g) = tokens 16 j + 8 g .. + 8 of the page
        let mut pa: Vec<Vec<ValueId>> = Vec::new();
        for i in 0..nt {
            let base = self.qt[i].pbuf.base as i32;
            let l = self.lane;
            pa.push(self.qt[i].pbuf.at(&tix).read(b, |b| {
                (0..PAGES)
                    .map(|pg| {
                        let lo = b.bind_i32(ev(l) * 32 + (1024 * pg + base));
                        let hi = b.bind_i32(ev(lo) + 16);
                        b.load_lds_b128x2(lo, hi)
                    })
                    .collect()
            }));
        }
        // ---- O = alpha O + P V; lazy rescale: only when some head's running maximum grew (a wave-uniform branch per Q tile) ----
        for i in 0..nt {
            let grew = b.cmp(CmpPred::Lt, CmpTy::F32, alpha[i], Opnd::F32(1.0));
            let any = b.let_(Op::AnyLane(Opnd::Val(grew)));
            let vars = self.vars.clone();
            b.begin_if(any);
            let ab = self.qt[i].abuf.base as i32;
            let al: Vec<ValueId> = self.qt[i].abuf.at(&tix).read(b, |b| {
                let lo = b.bind_i32(ev(w) * 64 + ev(g) * 32 + ab);
                let hi = b.bind_i32(ev(lo) + 16);
                let a8 = b.load_lds_b128x2(lo, hi);
                (0..8u8)
                    .map(|r| {
                        let v = b.frag_slice(Opnd::Val(a8), r, 1);
                        f32_of(b, v)
                    })
                    .collect()
            });
            for nt_ in 0..8 {
                for r in 0..8u8 {
                    b.var_scale_lane(vars[VARS_PER_TILE * i + 2 + nt_], r, al[r as usize]);
                }
            }
            b.end_if();
        }
        let vd = self.vdelta.clone();
        let vars = self.vars.clone();
        kv.read(b, |b| {
            for pg in 0..PAGES {
                let vrow = b.bind_i32(ev(sb) + pg * self.layout.slot_bytes + ev(self.vofs));
                // all eight V fragments of the page first (shared by every Q tile), then the WMMAs accumulating in place (D = C = O)
                let fvs: Vec<ValueId> = (0..8)
                    .map(|nt_| {
                        let a: Vec<ValueId> = (0..4).map(|jj| b.bind_i32(ev(vrow) + vd[8 * jj as usize + nt_ as usize])).collect();
                        b.load_lds_tr_b8x4(a[0], a[1], a[2], a[3])
                    })
                    .collect();
                for i in 0..nt {
                    for nt_ in 0..8 {
                        let o = vars[VARS_PER_TILE * i + 2 + nt_];
                        let d = b.wmma(WmmaKind::Fp8_16x16x64, pa[i][pg as usize], fvs[nt_], Some(Opnd::Var(o)));
                        b.set_var(o, Opnd::Val(d));
                    }
                }
            }
        });
        for i in 0..nt {
            b.set_var(self.vars[VARS_PER_TILE * i], Opnd::Val(m_new[i]));
            b.set_var(self.vars[VARS_PER_TILE * i + 1], Opnd::Val(lsum[i]));
        }
    }
}

// ------------------------------------------------------------------------------------------------------------------------------ the decode kernel

fn contract() -> StageContract {
    StageContract { barrier_phase: StageContract::ANY_PHASE, roles: vec!["all".to_string()], ..Default::default() }
}

/// Kernarg layout of a decode kernel (byte offsets).
#[derive(Clone, Copy, Debug)]
pub struct DecodeAbi {
    pub out: u32,
    pub lse: u32,
    pub q: u32,
    pub kv: u32,
    /// dense: LTP / LTD / LTL; sparse: TOPK (`ltp`), the sliding window pool (`ltd`)
    pub ltp: u32,
    pub ltd: u32,
    pub ltl: u32,
    pub qs: u32,
    pub ks: u32,
    pub scale: u32,
    /// pages per split / number of splits (= grid z); sparse: `ktop` / `swa_len` / `swa_cap`
    pub pps: u32,
    pub splits: u32,
    pub ktop: u32,
    pub swa_len: u32,
    pub swa_cap: u32,
    pub ntok: u32,
    pub size: u32,
}

impl DecodeAbi {
    pub fn of(cfg: &DecodeCfg) -> DecodeAbi {
        // dense: R @0, LSE @8, Q @16, KV @24, LTP @32, LTD @40, LTL @48, QS @56, KS @64, scale @72, pps @76, splits @80
        let mut a = DecodeAbi { out: 0, lse: 8, q: 16, kv: 24, ltp: 32, ltd: 40, ltl: 48, qs: 56, ks: 64, scale: 72, pps: 76, splits: 80, ktop: 0, swa_len: 0, swa_cap: 0, ntok: 0, size: 88 };
        if let KvSrc::Sparse { .. } = cfg.src {
            // sparse: TOPK @32, the sliding-window pool @40, QS @48, KS @56, scale @64, pps @68, splits @72, ktop @76, swa_len @80, swa_cap @84
            a.ltl = 0;
            a.qs = 48;
            a.ks = 56;
            a.scale = 64;
            a.pps = 68;
            a.splits = 72;
            a.ktop = 76;
            a.swa_len = 80;
            a.swa_cap = 84;
            a.ntok = 88;
            a.size = 96;
        }
        a
    }
}

/// The decode kernel of `cfg`: grid `(hgroups, B, splits)`, 128 threads (4 waves).
pub fn build_decode(name: &str, cfg: DecodeCfg) -> Function {
    let nt = cfg.qtiles();
    let rows = cfg.rows() as i32;
    let heads_cta = cfg.heads_cta() as i32;
    let qh = cfg.qh as i32;
    let abi = DecodeAbi::of(&cfg);
    let sparse = matches!(cfg.src, KvSrc::Sparse { .. });
    let two_src = matches!(cfg.src, KvSrc::Sparse { two_src: true });
    let layout = PageLayout::plan();
    let mut b = FnBuilder::new(name, 128);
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
    // ---- bounds: grid (hgroups, B, splits) ----
    let splits = if cfg.split { Ext::grid_z() } else { Ext::c(1) };
    let (orow, lrow) = if cfg.split { (512 * 4, 4) } else { (512 * 2, 4) };
    b.arg_tensor("R", Ext::grid_y() * splits.clone() * Ext::c(qh as i64 * orow));
    b.arg_tensor("LSE", Ext::grid_y() * splits.clone() * Ext::c(qh as i64 * lrow));
    b.arg_tensor("Q", Ext::grid_y() * Ext::c(qh as i64 * DK as i64));
    b.arg_tensor("QS", Ext::c(4));
    b.arg_tensor("KS", Ext::c(4));
    if sparse {
        b.sym_range("KTOP", 64, 2048);
        b.sym_range("NTOK", 1, 1 << 24);
        b.ka_is(abi.ktop, Ext::sym("KTOP"));
        b.ka_is(abi.ntok, Ext::sym("NTOK"));
        b.arg_tensor("KV", Ext::sym("NTOK") * Ext::c(DK as i64));
        b.arg_tensor("TOPK", Ext::grid_y() * Ext::sym("KTOP") * Ext::c(4));
        if two_src {
            b.ka_range(abi.swa_len, 0, (MAX_POS - 2048) as i64);
            b.ka_range(abi.swa_cap, 1, 1 << 24);
            // the window pool: rows b * swa_cap + j; both pools hold at least `ntok` rows (host contract: ntok = min of the two capacities)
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
    // ---- LDS ----
    let mut lds = LdsPlan::new();
    let kv = lds.ring("KV", (PAGES * layout.slot_bytes) as i64, cfg.slots as u32, Layout::Linear);
    let mut qts: Vec<(Shared, Shared, Shared)> = Vec::new();
    for i in 0..nt {
        qts.push((lds.tile(&format!("RED{i}"), 512, Layout::Linear), lds.tile(&format!("PBUF{i}"), 1024 * PAGES as i64, Layout::Linear), lds.tile(&format!("ABUF{i}"), 256, Layout::Linear)));
    }
    let tab = if sparse { lds.tile("ITAB", 4 * (MAX_POS as i64 + 256), Layout::Linear) } else { lds.tile("PTAB", 4 * MAX_PAGES as i64, Layout::Linear) };
    let out_bytes = (nt as i64) * 16 * 512 * if cfg.split { 4 } else { 2 };
    let out = lds.tile_over("OUT", out_bytes, &[&kv]);
    lds.commit(&mut b);
    // ---- lanes ----
    let kp = |b: &mut FnBuilder, off: u32| b.let_(Op::KernargPtr { offset: off });
    let (pr, plse, pq, pkv) = (kp(&mut b, abi.out), kp(&mut b, abi.lse), kp(&mut b, abi.q), kp(&mut b, abi.kv));
    let (pqs, pks) = (kp(&mut b, abi.qs), kp(&mut b, abi.ks));
    let tid = b.let_(Op::WorkitemId);
    let hg = b.let_(Op::WorkgroupIdX);
    let bidx = b.let_(Op::WorkgroupIdY);
    let zsp = b.let_(Op::WorkgroupIdZ);
    b.assume_trusted(hg, Ext::c(0), Ext::c(cfg.hgroups() as i64 - 1), "host contract: grid.x = qh / 64 head groups (1 below qh64)");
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
        b.assume_trusted(ktop, Ext::c(64), Ext::sym("KTOP"), "host contract: ktop is the declared KTOP");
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
    // the CTA's pages [lo, hi) of the sequence: all of them, or the split's `pps` pages (a split past the end recomputes a clamped page: its LSE is published as -inf)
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
    // the parts of the range, each over one source: (first page, pages, tokens, the part's last page, the start position of the last page, pointer, rows)
    struct PartVals {
        page_lo: ValueId,
        ctx: ValueId,
        npl: ValueId,
        page_last: ValueId,
        last_start: ValueId,
        ptr: ValueId,
        rows: Option<ValueId>,
    }
    let mut parts: Vec<PartVals> = Vec::new();
    {
        // a part [plo, phi) of the absolute pages inside [0, limit): its first page clamped into the range, at least one page (an empty part masks every token)
        let mut mk = |b: &mut FnBuilder, plo: ValueId, phi: ValueId, tok_end: ValueId, first_cap: Option<ValueId>, ptr: ValueId, rows: Option<ValueId>| {
            let lo_c = match first_cap {
                Some(c) => b.let_(Op::MinI32(Opnd::Val(plo), Opnd::Val(c))),
                None => plo,
            };
            let n_raw = b.bind_i32(ev(phi) - ev(plo));
            let npl = b.bind_i32(ev(n_raw).max(1));
            let pend = b.bind_i32(ev(phi) * 64);
            let te = b.let_(Op::MinI32(Opnd::Val(tok_end), Opnd::Val(pend)));
            let ctx = b.bind_i32((ev(te) - ev(plo) * 64).max(0));
            let page_last = b.bind_i32(ev(lo_c) + ev(npl) - 1);
            let last_start = b.bind_i32(ev(page_last) * 64);
            parts.push(PartVals { page_lo: lo_c, ctx, npl, page_last, last_start, ptr, rows });
        };
        {
            let np_m1 = b.bind_i32(ev(npages) - 1);
            mk(&mut b, lo, hi, ctx_tot, Some(np_m1), pkv, ntok_v);
        }
    }
    // ---- the Q stage: the fragments of every Q tile ----
    let mut qs_frags: Vec<Vec<ValueId>> = Vec::new();
    let q_sv: StageVal;
    {
        let mut u = Units::new();
        let (_, qf) = u.capture(&mut b, "q_load", |b| {
            let mut all = Vec::new();
            for i in 0..nt as i32 {
                // head of lane row m (qh8: the 8 heads duplicated on the upper rows)
                let head = b.bind_i32(ev(hg) * heads_cta + i * rows + (ev(m) & (rows - 1)));
                let qrow = b.bind_i32((ev(bidx) * qh + ev(head)) * DK + ev(g) * 32);
                let pqr = b.let_(Op::PtrAdd { base: Opnd::Val(pq), byte_off: Opnd::Val(qrow) });
                let q: Vec<ValueId> = (0..9u32)
                    .map(|c| {
                        let parts: Vec<Opnd> = (0..2u32).map(|j| Opnd::Val(b.load_global(pqr, 64 * c + 16 * j, MemTy::B128))).collect();
                        b.frag_cat(&parts)
                    })
                    .collect();
                all.push(q);
            }
            all
        });
        q_sv = sval("q", qf.iter().flatten().copied().collect(), 8);
        qs_frags = qf;
        let st = StageInst::new("move.mla_q_load", Prim::M, "mla.q_load", contract(), u).param("qtiles", nt).param("rows", rows).handover({
            let sv = q_sv.clone();
            move |_b| (vec![sv.clone()], Vec::new())
        });
        st.emit(&mut b);
    }
    // ---- the lane offsets inside a page slot ----
    let tile = TensorTile { data_size: 8, tensor_dim: [Opnd::I32(1152), Opnd::I32(1)], stride0: Opnd::I32(1152), tile: [1152, 1], pad: layout.pad, wg_mask: 0 };
    let g1 = if sparse { zero } else { b.tensor_desc_2d(&tile, Opnd::Val(pkv), Opnd::I32(0), Opnd::I32(0)).1 };
    let kofs = layout.at_expr(&mut b, (ev(w) * 16 + ev(m)) * DV + ev(g) * 32);
    let rofs = layout.at_expr(&mut b, (ev(w) * 16 + ev(m)) * 64 + ev(g) * 32 + ROPE_OFF);
    let vofs = layout.at_expr(&mut b, (((ev(lane) >> 4) << 3) + (ev(lane) & 3) + (((ev(lane) >> 3) & 1) << 2)) * DV + (((ev(lane) >> 2) & 1) << 3) + ev(w) * 128);
    let kbases: Vec<i32> = (0..128).map(|t| (t / 32 * 16 + (t & 15)) * DV + ((t & 31) >> 4) * 32).collect();
    let kdelta: Vec<i32> = (0..8).map(|c| layout.delta(&kbases, 64 * c)).collect();
    let vbases: Vec<i32> = (0..128).map(|t| { let f = t & 31; (8 * (f >> 4) + (f & 3) + 4 * ((f >> 3) & 1)) * DV + 8 * ((f >> 2) & 1) + (t / 32) * 128 }).collect();
    let vdelta: Vec<i32> = (0..32).map(|i| layout.delta(&vbases, 16 * (i / 8) * DV + 16 * (i % 8))).collect();
    // ---- the index stage: the page ids / the unified token table into LDS, 128 entries per pass ----
    {
        let mut u = Units::new();
        u.capture(&mut b, "index_stage", |b| {
            let tab0 = SlotIdx::new(Opnd::I32(0), Opnd::I32(0));
            if sparse {
                let ktop = ktop_v.unwrap();
                let swl = swa_len_v.unwrap();
                let nch = b.bind_i32((ev(ctx_tot) + 127) >> 7);
                let k0 = b.c_i32(0);
                let lv = b.begin_loop(&[(DType::I32, Opnd::Val(k0))]);
                let kk = lv[0];
                b.assume_trusted(kk, Ext::c(0), Ext::c((MAX_POS / 128 - 1) as i64), "table pass counter: the loop exits at k >= ceil(ctx / 128) <= MAX_POS / 128");
                let pos = b.bind_i32(amdgpu_dsl::varx(kk) * 128 + ev(tid));
                let ptop = b.bind_i32(ev(pos).min(ev(ktop) - 1));
                let toff = b.bind_i32((ev(bidx) * ev(ktop) + ev(ptop)) * 4);
                let ptopk = kp_topk(b, abi.ltp);
                let tv0 = ld_v_ptr(b, ptopk, toff);
                let tv = b.bitcast_i32(tv0);
                let in_top = b.cmp(CmpPred::Lt, CmpTy::I32, pos, ktop);
                let sj = b.bind_i32(ev(pos) - ev(ktop));
                let sjv = if two_src {
                    // the window row sj = pos - ktop when 0 <= sj < swa_len (an unsigned compare), else -1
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
                let nch = b.bind_i32((ev(npages) + 127) >> 7);
                let k0 = b.c_i32(0);
                let lv = b.begin_loop(&[(DType::I32, Opnd::Val(k0))]);
                let kk = lv[0];
                b.assume_trusted(kk, Ext::c(0), Ext::c((MAX_PAGES / 128 - 1) as i64), "table pass counter: the loop exits at k >= ceil(npages / 128) <= MAX_PAGES / 128");
                let idx = b.bind_i32(amdgpu_dsl::varx(kk) * 128 + ev(tid));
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
    // ---- the main loop: one pipeline per part, the running state carried between them ----
    let mut qtiles: Vec<QTile> = Vec::new();
    for (i, q) in qs_frags.into_iter().enumerate() {
        qtiles.push(QTile { q, red: qts[i].0.clone(), pbuf: qts[i].1.clone(), abuf: qts[i].2.clone() });
    }
    let state_sv;
    {
        let mut u = Units::new();
        let slots = cfg.slots;
        let multi = parts.len() > 1;
        let (_, st) = u.capture(&mut b, "mainloop", |b| {
            // outer state (2-source decode): the part loops start from it and write it back
            let outer: Option<Vec<VarId>> = if multi {
                let neg = b.c_f32(-1.0e30);
                let zf = b.c_f32(0.0);
                let mut init: Vec<(DType, Opnd)> = Vec::new();
                for _ in 0..nt {
                    init.push((DType::F32, Opnd::Val(neg)));
                    init.push((DType::F32, Opnd::Val(zf)));
                    for _ in 0..8 {
                        let z = b.frag_cat(&[Opnd::I32(0); 8]);
                        init.push((WmmaKind::Fp8_16x16x64.acc_ty(), Opnd::Val(z)));
                    }
                }
                Some(b.declare_vars(&init))
            } else {
                None
            };
            let mut last_vars: Vec<VarId> = Vec::new();
            for pv in parts.iter() {
                let mut body = MlaV4Body {
                    src: if sparse { KvSrc::Sparse { two_src: false } } else { KvSrc::Dense },
                    kv: kv.clone(),
                    qt: qtiles.clone(),
                    pkv: pv.ptr,
                    tab: tab.clone(),
                    ctx: pv.ctx,
                    g1,
                    w,
                    m,
                    g,
                    lane,
                    tid,
                    kofs,
                    rofs,
                    vofs,
                    kdelta: kdelta.clone(),
                    vdelta: vdelta.clone(),
                    layout,
                    cscale,
                    page_lo: pv.page_lo,
                    page_last: pv.page_last,
                    rows: pv.rows,
                    swa: if two_src { Some((pswa, ktop_v.unwrap())) } else { None },
                    last_start: Some(pv.last_start),
                    depth: slots,
                    carry: outer.clone(),
                    vars: Vec::new(),
                };
                let ntiles = b.bind_i32((ev(pv.npl) + (PAGES - 1)) >> PAGES.trailing_zeros() as i32);
                let mut pipe = Pipeline::new(Cadence::OneWindow, ntiles, pv.ctx, PAGE_TOKENS * PAGES, Ext::c(1 << 16));
                pipe.slots = slots;
                pipe.run(b, Role::All, &mut body);
                // drain the tensor data mover and the async copies before the ring is reused (and before the wave ends)
                b.wait_tensor(0);
                b.wait_counter(WaitCtr::Async, 0);
                if let Some(o) = &outer {
                    for (k, v) in o.iter().enumerate() {
                        b.set_var(*v, Opnd::Var(body.vars[k]));
                    }
                }
                last_vars = body.vars.clone();
            }
            // the loop state as values (a stage hands over values): per Q tile the running max, the partial row sum and the 8 O fragments
            let vars = outer.unwrap_or(last_vars);
            let mut vals: Vec<ValueId> = Vec::new();
            for i in 0..nt {
                let mv = b.add_f32(Opnd::Var(vars[VARS_PER_TILE * i]), Opnd::F32(0.0));
                let lv = b.add_f32(Opnd::Var(vars[VARS_PER_TILE * i + 1]), Opnd::F32(0.0));
                vals.push(mv);
                vals.push(lv);
                for nt_ in 0..8 {
                    vals.push(b.frag_slice(Opnd::Var(vars[VARS_PER_TILE * i + 2 + nt_]), 0, 8));
                }
            }
            vals
        });
        state_sv = sval("state", st, 32);
        let mut inst = StageInst::new("mma.mla_v4", Prim::A, "mla.mainloop", contract_in(vec![q_sv.clone()]), u)
            .param("producer", if sparse { "move.mla_kv_gather" } else { "move.mla_kv_tdm" })
            .param("qtiles", nt)
            .param("parts", parts.len())
            .param("qk", "mma.mla_qk")
            .param("softmax", "online.softmax")
            .param("pv", "mma.mla_pv");
        inst = inst.handover({
            let sv = state_sv.clone();
            move |_b| (vec![sv.clone()], Vec::new())
        });
        inst.emit(&mut b);
    }
    // ---- the epilogue: per Q tile the row sums (8 partials per head), O / l * ks (bf16, or f32 for the partials) as a [16][512] block of an LDS tile over the dead KV
    // ring, the natural-log LSE ((max + log2 l) ln 2) ----
    b.wait_lds(0);
    b.barrier();
    let tend = SlotIdx::new(Opnd::I32(0), Opnd::I32(1 << 20));
    let ob = out.base as i32;
    let out_elem = if cfg.split { 4 } else { 2 };
    let lse_sv;
    {
        let mut u = Units::new();
        let tiny = b.c_f32(1.0e-30);
        let (_, ls) = u.capture(&mut b, "finalize", |b| {
            // every Q tile's partial row sums through its exchange tile, one barrier
            for i in 0..nt {
                let red = &qts[i].0;
                let lv = state_sv.values[VARS_PER_TILE * i + 1];
                let rw = b.bind_i32(ev(w) * 128 + ev(g) * 64 + ev(m) * 4 + red.base as i32);
                red.at(&tend).write(b, |b| b.store_lds(rw, Opnd::Val(lv), MemTy::B32, false));
            }
            b.wait_lds(0);
            b.barrier();
            let mut lses = Vec::new();
            let mut invs: Vec<Vec<ValueId>> = Vec::new();
            for i in 0..nt {
                let red = &qts[i].0;
                let mv = state_sv.values[VARS_PER_TILE * i];
                let sum_head = |b: &mut FnBuilder, head: amdgpu_dsl::I32| -> ValueId {
                    red.at(&tend).read(b, |b| {
                        let mut acc: Option<ValueId> = None;
                        for k in 0..8 {
                            let a = b.bind_i32(head.clone() * 4 + (k * 64 + red.base as i32));
                            let v = b.load_lds(a, MemTy::B32);
                            let vf = b.let_(Op::BitcastF32(Opnd::Val(v)));
                            acc = Some(match acc {
                                None => vf,
                                Some(s) => b.add_f32(s, vf),
                            });
                        }
                        acc.unwrap()
                    })
                };
                invs.push(
                    (0..8)
                        .map(|r| {
                            let l = sum_head(b, ev(g) * 8 + r);
                            let lc = b.max_f32(l, tiny);
                            let rl = b.rcp_f32(lc);
                            b.mul_f32(rl, ksf)
                        })
                        .collect(),
                );
                // the LSE of head m (both lane halves hold it)
                let l = sum_head(b, ev(m));
                let lc = b.max_f32(l, tiny);
                let lg = b.log2_f32(lc);
                let s2 = b.add_f32(Opnd::Val(mv), lg);
                let ln2 = b.c_f32(std::f32::consts::LN_2);
                lses.push(b.mul_f32(s2, ln2));
            }
            // O / l * ks into the block of each Q tile ([16][512] per tile over the dead ring), one write region
            out.at(&SlotIdx::new(Opnd::I32(0), Opnd::I32(0))).write(b, |b| {
                for i in 0..nt {
                    let blk = ob + (i as i32) * 16 * 512 * out_elem;
                    for nt_ in 0..8usize {
                        let ov = state_sv.values[VARS_PER_TILE * i + 2 + nt_];
                        for r in 0..8u8 {
                            let e = b.frag_slice(Opnd::Val(ov), r, 1);
                            let ef = b.let_(Op::BitcastF32(Opnd::Val(e)));
                            let y = b.mul_f32(ef, invs[i][r as usize]);
                            // [8 g + r][128 w + 16 nt + m]
                            let a = b.bind_i32(((ev(g) * 8 + r as i32) * 512 + ev(w) * 128 + (16 * nt_ as i32) + ev(m)) * out_elem + blk);
                            if cfg.split {
                                { let yi = b.bitcast_i32(y); b.store_lds_b32(a, yi); }
                            } else {
                                let h = b.cvt_pk_bf16_f32(y, y);
                                b.store_lds(a, h, MemTy::U16, false);
                            }
                        }
                    }
                }
            });
            lses
        });
        lse_sv = sval("lse", ls, 32);
        let mut inst = StageInst::new("map.mla_finalize", Prim::E, "mla.finalize", contract_in(vec![state_sv.clone()]), u).param("dtype", if cfg.split { "f32" } else { "bf16" });
        inst = inst.handover({
            let sv = lse_sv.clone();
            move |_b| (vec![sv.clone()], Vec::new())
        });
        inst.emit(&mut b);
    }
    {
        let mut u = Units::new();
        u.capture(&mut b, "o_store", |b| {
            b.wait_lds(0);
            b.barrier();
            // the output row of (b, z): ((b * splits + z) * qh + head) rows
            let sp = b.let_(Op::KernargI32 { offset: abi.splits });
            let brow = if cfg.split { b.bind_i32(ev(bidx) * ev(sp) + ev(zsp)) } else { bidx };
            let nk = rows * out_elem / 4; // 16-byte chunks per thread: rows * 512 * elem / 16 / 128
            let w0 = b.cmp(CmpPred::Eq, CmpTy::I32, w, Opnd::I32(0));
            let ninf = b.c_f32(f32::NEG_INFINITY);
            let mut targets: Vec<(ValueId, ValueId)> = Vec::new();
            let tid16 = b.bind_i32(ev(tid) * 16);
            for i in 0..nt as i32 {
                let head0 = b.bind_i32(ev(hg) * heads_cta + i * rows);
                let row_i = b.bind_i32(ev(brow) * qh + ev(head0));
                let row_p = b.ptr_mad(pr, row_i, Opnd::I32(512 * out_elem));
                targets.push((head0, b.let_(Op::PtrAdd { base: Opnd::Val(row_p), byte_off: Opnd::Val(tid16) })));
            }
            out.at(&SlotIdx::new(Opnd::I32(0), Opnd::I32(0))).read(b, |b| {
                for i in 0..nt as i32 {
                    let blk = ob + i * 16 * 512 * out_elem;
                    let vals: Vec<ValueId> = (0..nk)
                        .map(|k| {
                            let a = b.bind_i32(ev(tid) * 16 + (2048 * k + blk));
                            b.load_lds_b128(a)
                        })
                        .collect();
                    for k in 0..nk {
                        let pk = b.let_(Op::PtrAdd { base: Opnd::Val(targets[i as usize].1), byte_off: Opnd::I32(2048 * k) });
                        b.store_global(pk, 0, vals[k as usize], MemTy::B128, false);
                    }
                }
            });
            // LSE of head m: wave 0, lanes m < rows (an empty split publishes -inf)
            for i in 0..nt as i32 {
                // (qh8: the upper lane half holds the duplicated heads and stores the same value to the same address)
                b.begin_if(w0);
                let v = lse_sv.values[i as usize];
                let vv = if cfg.split { b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(empty), a: Opnd::Val(ninf), b: Opnd::Val(v) }) } else { v };
                let off = b.bind_i32((ev(brow) * qh + ev(targets[i as usize].0) + (ev(m) & (rows - 1))) * 4);
                let pl = b.let_(Op::PtrAdd { base: Opnd::Val(plse), byte_off: Opnd::Val(off) });
                b.store_global(pl, 0, vv, MemTy::B32, false);
                b.end_if();
            }
        });
        StageInst::new("move.mla_o_store", Prim::M, "mla.o_store", contract_in(vec![lse_sv.clone()]), u).param("dtype", if cfg.split { "f32" } else { "bf16" }).emit(&mut b);
    }
    let mut f = b.finish();
    // the Wave-2 compiler opt-ins (docs/g1250-mla-v4.md): the sparse gathers are scheduled across the address arithmetic (`unpin_async`), kernels past 256 VGPRs
    // carry the VGPR windows across blocks (`msblive`)
    if sparse {
        f.lower_opts.push("unpin_async".into());
    }
    if nt > 1 {
        f.lower_opts.push("msblive".into());
    }
    f
}

fn sval(name: &str, values: Vec<ValueId>, bits: u32) -> StageVal {
    StageVal { name: name.into(), values, table: Vec::new(), elem_bits: bits, storage: "vgpr".into(), layout: String::new() }
}

fn contract_in(live_in: Vec<StageVal>) -> StageContract {
    StageContract { live_in, barrier_phase: StageContract::ANY_PHASE, roles: vec!["all".to_string()], ..Default::default() }
}

fn kp_topk(b: &mut FnBuilder, off: u32) -> ValueId {
    b.let_(Op::KernargPtr { offset: off })
}

fn ld_v_ptr(b: &mut FnBuilder, p: ValueId, off: ValueId) -> ValueId {
    let q = b.let_(Op::PtrAdd { base: Opnd::Val(p), byte_off: Opnd::Val(off) });
    b.load_global(q, 0, MemTy::B32)
}

// ------------------------------------------------------------------------------------------------------------------------------ the compress stage (E): mean pooling

/// `mean_pool_stage` (E, `map.mean_pool`): `r = bf16(mean of the R rows)` per step: the f32 sum of the `R` loaded bf16 row operands times `1 / R`, rounded to
/// bf16 (as the residual add of the norm kernels). The hierarchical compressed KV (`fused_compress_kv_g1250_r<R>_d512_*`) feeds `r` to the RMSNorm / quantization stages.
pub fn mean_pool_stage(b: &mut FnBuilder, cx: &crate::g1250_rows::RowCtx, xs: &[crate::g1250_rows::RowFrag]) -> (StageInst<'static>, crate::g1250_rows::RowFrag) {
    use crate::g1250_rows::{pack_bf16x8, RowFrag};
    assert!(xs.len() >= 2, "mean_pool: at least 2 rows");
    let steps = cx.geom.steps();
    let inv = 1.0 / xs.len() as f32;
    let mut u = Units::new();
    let mut frags = Vec::with_capacity(steps);
    for i in 0..steps {
        let (_, r) = u.capture(b, format!("pool.{i}"), |b| {
            let rows: Vec<[ValueId; 8]> = xs.iter().map(|x| amdgpu_tile::prims::bf16x8_to_f32(b, x.frags[i])).collect();
            let c = b.c_f32(inv);
            let m: Vec<ValueId> = (0..8)
                .map(|k| {
                    let mut s = rows[0][k];
                    for r in &rows[1..] {
                        s = b.add_f32(s, r[k]);
                    }
                    b.mul_f32(s, c)
                })
                .collect();
            pack_bf16x8(b, &m)
        });
        frags.push(r);
    }
    let sv = StageVal { name: "r".into(), values: frags.clone(), table: cx.geom.table(1), elem_bits: 128, storage: "vgpr".into(), layout: String::new() };
    let live_in: Vec<StageVal> = xs.iter().map(|x| x.sv.clone()).collect();
    let inst = StageInst::new("map.mean_pool", Prim::E, "mean_pool", contract_in(live_in), u).param("rows", xs.len()).handover({
        let sv = sv.clone();
        move |_b| (vec![sv.clone()], Vec::new())
    });
    (inst, RowFrag { frags, sv })
}

// ------------------------------------------------------------------------------------------------------------------------------ mla_reduce

/// Splits whose loads are in flight ahead of the combine of the `_s<S>` reduce.
const RED_AHEAD: usize = 8;

/// `mla_reduce_g1250_d512[_s<S>]`: combines the split partials of the decode kernels. Grid `(H, B)`, 128 threads (4 wave32): wave `w` owns the 128 contiguous
/// dims `128 w ..` of the 512 (a lane's 4 f32 = one 16-byte load), streams the splits, keeps the running `(max, sum, acc[4])` in registers in base 2
/// (`t_s = lse_s log2 e`; `a = 2^(m - m')`, `w_s = 2^(t_s - m')`) and writes `O [B, H, 512]` bf16 and the natural-log `LSE [B, H]`. The partials are
/// normalised per split (`O_s = sum_t p_t V_t / l_s`), so the combine is `O = sum_s w_s O_s / sum_s w_s`.
/// The partials are read once, so the loads are non-temporal (`th:TH_LOAD_NT`, docs/g1250-mla-v4.md 9.8: L 18.8 -> 11.6 us cold).
/// ABI: O_part @0 (`[B, S, H, 512]` f32), LSE_part @8 (`[B, S, H]`), O @16, LSE @24, splits @32 (i32; the `_s<S>` forms ignore it), heads @36 (i32 = grid.x).
pub fn build_reduce(name: &str, fixed: Option<u32>) -> Function {
    build_reduce_cfg(name, fixed, RED_AHEAD, true)
}

/// `build_reduce` with the look-ahead depth `ahead` (splits whose loads are in flight; compile-time `_s<S>` forms only) and, with `nt`, non-temporal loads of the
/// one-time partials (the default; `mla_reduce_g1250_d512_s<S>[_a<N>][_cached]` are the experiment forms).
pub fn build_reduce_cfg(name: &str, fixed: Option<u32>, ahead: usize, nt: bool) -> Function {
    let cache = if nt { CachePolicy::NT } else { CachePolicy::NONE };
    let mut b = FnBuilder::new(name, 128);
    b.arg("OP", DType::Ptr, 0, 8);
    b.arg("LP", DType::Ptr, 8, 8);
    b.arg("O", DType::Ptr, 16, 8);
    b.arg("L", DType::Ptr, 24, 8);
    b.arg("splits", DType::I32, 32, 4);
    b.arg("heads", DType::I32, 36, 4);
    b.ka_range(36, 1, 128);
    b.ka_is(36, Ext::grid_x());
    let s_ext = match fixed {
        Some(s) => Ext::c(s as i64),
        None => {
            b.sym_range("SPLITS", 1, 64);
            b.ka_is(32, Ext::sym("SPLITS"));
            Ext::sym("SPLITS")
        }
    };
    let rows = Ext::grid_y() * s_ext * Ext::grid_x();
    b.arg_tensor("OP", rows.clone() * Ext::c(512 * 4));
    b.arg_tensor("LP", rows * Ext::c(4));
    b.arg_tensor("O", Ext::grid_y() * Ext::grid_x() * Ext::c(512 * 2));
    b.arg_tensor("L", Ext::grid_y() * Ext::grid_x() * Ext::c(4));
    let kp = |b: &mut FnBuilder, off: u32| b.let_(Op::KernargPtr { offset: off });
    let (pop, plp, po, pl) = (kp(&mut b, 0), kp(&mut b, 8), kp(&mut b, 16), kp(&mut b, 24));
    let tid = b.let_(Op::WorkitemId);
    let h = b.let_(Op::WorkgroupIdX);
    let bi = b.let_(Op::WorkgroupIdY);
    let lane = b.let_(Op::AndI32(Opnd::Val(tid), Opnd::I32(31)));
    let wv = b.let_(Op::LshrI32(Opnd::Val(tid), Opnd::I32(5)));
    let w = b.read_first_lane(wv);
    let nh = b.let_(Op::KernargI32 { offset: 36 });
    // the lane's dims 128 w + 4 lane .. + 3: byte offset in an f32 row
    let doff = b.bind_i32((ev(w) * 128 + ev(lane) * 4) * 4);
    let splits_v = match fixed {
        Some(s) => b.c_i32(s as i32),
        None => b.let_(Op::KernargI32 { offset: 32 }),
    };
    let neg = b.c_f32(-1.0e30);
    let zf = b.c_f32(0.0);
    let log2e = b.c_f32(std::f32::consts::LOG2_E);
    let zero = b.c_i32(0);
    // the loads of one split: its LSE (a scalar load) and the lane's 4 f32 dims
    let load_split = |b: &mut FnBuilder, s: Opnd| -> (ValueId, ValueId) {
        let sv = match s {
            Opnd::Val(v) => ev(v),
            Opnd::Var(v) => amdgpu_dsl::varx(v),
            Opnd::I32(c) => amdgpu_dsl::I32::c(c),
            _ => unreachable!(),
        };
        let row = b.bind_i32((ev(bi) * ev(splits_v) + sv) * ev(nh) + ev(h));
        let lp = b.ptr_mad(plp, row, Opnd::I32(4));
        let lse_u = b.let_(Op::LoadScalar { base: Opnd::Val(lp), byte_off: 0 });
        let lse = b.let_(Op::BitcastF32(Opnd::Val(lse_u)));
        let row_p = b.ptr_mad(pop, row, Opnd::I32(2048));
        let op = b.let_(Op::PtrAdd { base: Opnd::Val(row_p), byte_off: Opnd::Val(doff) });
        let o4 = b.load_global_c(op, 0, MemTy::B128, cache);
        (lse, o4)
    };
    // one split's combine: (m, l, acc) -> (m', l', acc')
    let combine = |b: &mut FnBuilder, lse: ValueId, o4: ValueId, m: Opnd, l: Opnd, acc: [Opnd; 4]| -> (ValueId, ValueId, [ValueId; 4]) {
        let s_ok = b.cmp(CmpPred::Gt, CmpTy::F32, lse, Opnd::F32(-1.0e37));
        let mask_i = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(s_ok), a: Opnd::I32(-1), b: Opnd::I32(0) });
        let t = b.mul_f32(lse, log2e);
        let mn = b.max_f32(m, t);
        let dm = b.sub_f32(m, mn);
        let a = b.exp2_f32(dm);
        let dt = b.sub_f32(t, mn);
        let wg0 = b.exp2_f32(dt);
        let wg = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(s_ok), a: Opnd::Val(wg0), b: Opnd::Val(zf) });
        let lsum0 = b.mul_f32(l, a);
        let lsum = b.add_f32(lsum0, wg);
        let mut out = [mn; 4];
        for i in 0..4usize {
            let x_raw = b.frag_slice(Opnd::Val(o4), i as u8, 1);
            let x = b.let_(Op::AndI32(Opnd::Val(x_raw), Opnd::Val(mask_i)));
            let xf = f32_of(b, x);
            let sc = b.mul_f32(acc[i], a);
            let wx = b.mul_f32(xf, wg);
            out[i] = b.add_f32(sc, wx);
        }
        (mn, lsum, out)
    };
    let (m_f, l_f, acc_f): (Opnd, Opnd, [Opnd; 4]) = match fixed {
        Some(sn) if sn <= 32 => {
            // Issue ONE vector `load_global_c(B32)` for all `sn <= 32` LSEs + `ahead` `OP` `load_global_c(B128)`s on `LOADcnt`
            // (zero `Op::LoadScalar` SMEM <-> VMEM `XCNT == 0` transitions!), and combine via `v_pk_mul_f32` + `v_pk_add_f32`!
            let sn_i = sn as i32;
            let sl_lane = b.bind_i32(ev(lane).max(0).min(sn_i - 1));
            let row_l = b.bind_i32((ev(bi) * sn_i + ev(sl_lane)) * ev(nh) + ev(h));
            let lo_v = b.bind_i32(ev(row_l) * 4);
            let lp_v = b.let_(Op::PtrAdd { base: Opnd::Val(plp), byte_off: Opnd::Val(lo_v) });
            let lse_vec = b.load_global_c(lp_v, 0, MemTy::B32, cache);

            let load_op = |b: &mut FnBuilder, si: i32| -> ValueId {
                let row = b.bind_i32((ev(bi) * sn_i + si) * ev(nh) + ev(h));
                let row_p = b.ptr_mad(pop, row, Opnd::I32(2048));
                let op = b.let_(Op::PtrAdd { base: Opnd::Val(row_p), byte_off: Opnd::Val(doff) });
                b.load_global_c(op, 0, MemTy::B128, cache)
            };
            let ahead = (sn as usize).min(ahead);
            let mut op_q: Vec<ValueId> = (0..ahead as i32).map(|si| load_op(&mut b, si)).collect();

            let z2 = b.let_(Op::Frag2Dup(Opnd::Val(zf)));
            let mut m = neg;
            let mut l = zf;
            let mut acc01 = z2;
            let mut acc23 = z2;
            for si in 0..sn as usize {
                if si + ahead < sn as usize {
                    op_q.push(load_op(&mut b, (si + ahead) as i32));
                }
                let lse_u = b.read_lane(lse_vec, si as u8);
                let lse = f32_of(&mut b, lse_u);
                let o4 = op_q[si];
                let s_ok = b.cmp(CmpPred::Gt, CmpTy::F32, lse, Opnd::F32(-1.0e37));
                let mask_i = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(s_ok), a: Opnd::I32(-1), b: Opnd::I32(0) });
                let t = b.mul_f32(lse, log2e);
                let mn = b.max_f32(m, t);
                let dm = b.sub_f32(m, mn);
                let a = b.exp2_f32(dm);
                let dt = b.sub_f32(t, mn);
                let wg0 = b.exp2_f32(dt);
                let wg = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(s_ok), a: Opnd::Val(wg0), b: Opnd::Val(zf) });
                let a2 = b.let_(Op::Frag2Dup(Opnd::Val(a)));
                let wg2 = b.let_(Op::Frag2Dup(Opnd::Val(wg)));
                let ls0 = b.mul_f32(l, a);
                l = b.add_f32(ls0, wg);
                m = mn;

                let w0 = b.frag_slice(Opnd::Val(o4), 0, 1);
                let w1 = b.frag_slice(Opnd::Val(o4), 1, 1);
                let w2 = b.frag_slice(Opnd::Val(o4), 2, 1);
                let w3 = b.frag_slice(Opnd::Val(o4), 3, 1);
                let m0 = b.let_(Op::AndI32(Opnd::Val(w0), Opnd::Val(mask_i)));
                let m1 = b.let_(Op::AndI32(Opnd::Val(w1), Opnd::Val(mask_i)));
                let m2_i = b.let_(Op::AndI32(Opnd::Val(w2), Opnd::Val(mask_i)));
                let m3_i = b.let_(Op::AndI32(Opnd::Val(w3), Opnd::Val(mask_i)));
                let x01 = b.frag2(m0, m1);
                let x23 = b.frag2(m2_i, m3_i);
                let s01 = b.pk_mul_f32(acc01, a2);
                let g01 = b.pk_mul_f32(x01, wg2);
                acc01 = b.pk_add_f32(s01, g01);
                let s23 = b.pk_mul_f32(acc23, a2);
                let g23 = b.pk_mul_f32(x23, wg2);
                acc23 = b.pk_add_f32(s23, g23);
            }
            let u0 = b.frag_slice(Opnd::Val(acc01), 0, 1);
            let u1 = b.frag_slice(Opnd::Val(acc01), 1, 1);
            let u2 = b.frag_slice(Opnd::Val(acc23), 0, 1);
            let u3 = b.frag_slice(Opnd::Val(acc23), 1, 1);
            let f0 = f32_of(&mut b, u0);
            let f1 = f32_of(&mut b, u1);
            let f2 = f32_of(&mut b, u2);
            let f3 = f32_of(&mut b, u3);
            (Opnd::Val(m), Opnd::Val(l), [Opnd::Val(f0), Opnd::Val(f1), Opnd::Val(f2), Opnd::Val(f3)])
        }
        Some(sn) => {
            let (mut m, mut l, mut acc) = (Opnd::Val(neg), Opnd::Val(zf), [Opnd::Val(zf); 4]);
            let ahead = (sn as usize).min(ahead);
            let mut loaded: Vec<(ValueId, ValueId)> = (0..ahead as i32).map(|si| load_split(&mut b, Opnd::I32(si))).collect();
            for si in 0..sn as usize {
                if si + ahead < sn as usize {
                    loaded.push(load_split(&mut b, Opnd::I32((si + ahead) as i32)));
                }
                let (m2, l2, a2) = combine(&mut b, loaded[si].0, loaded[si].1, m, l, acc);
                m = Opnd::Val(m2);
                l = Opnd::Val(l2);
                acc = [Opnd::Val(a2[0]), Opnd::Val(a2[1]), Opnd::Val(a2[2]), Opnd::Val(a2[3])];
            }
            (m, l, acc)
        }
        None => {
            // Unroll 4 splits per loop iteration with ONE vector `load_global_c(B32)` for the 4 LSEs (`lane 0..3` -> `read_lane`)
            // + 4 concurrent `load_global_c(B128)` `OP` loads on `LOADcnt` (zero `Op::LoadScalar` SMEM<->VMEM `XCNT` stalls!) + `pk_mul_f32`/`pk_add_f32`!
            let z2 = b.let_(Op::Frag2Dup(Opnd::Val(zf)));
            let one = b.c_f32(1.0);
            let init: Vec<(DType, Opnd)> = vec![
                (DType::I32, Opnd::Val(zero)),
                (DType::F32, Opnd::Val(neg)),
                (DType::F32, Opnd::Val(zf)),
                (DType::Frag2, Opnd::Val(z2)),
                (DType::Frag2, Opnd::Val(z2)),
            ];
            let v = b.begin_loop(&init);
            b.assume_trusted(v[0], Ext::c(0), Ext::sym("SPLITS") - Ext::c(1), "the loop exits at s >= splits");
            let s_base = b.add_i32(Opnd::Var(v[0]), Opnd::I32(0));

            let sl_lane = b.bind_i32((ev(s_base) + ev(lane).min(3)).max(0).min(ev(splits_v) - 1));
            let row_l = b.bind_i32((ev(bi) * ev(splits_v) + ev(sl_lane)) * ev(nh) + ev(h));
            let lo_v = b.bind_i32(ev(row_l) * 4);
            let lp_v = b.let_(Op::PtrAdd { base: Opnd::Val(plp), byte_off: Opnd::Val(lo_v) });
            let lse_vec = b.load_global_c(lp_v, 0, MemTy::B32, cache);

            let op_vecs: [ValueId; 4] = std::array::from_fn(|k| {
                let sk = b.bind_i32((ev(s_base) + (k as i32)).max(0).min(ev(splits_v) - 1));
                let row = b.bind_i32((ev(bi) * ev(splits_v) + ev(sk)) * ev(nh) + ev(h));
                let row_p = b.ptr_mad(pop, row, Opnd::I32(2048));
                let op = b.let_(Op::PtrAdd { base: Opnd::Val(row_p), byte_off: Opnd::Val(doff) });
                b.load_global_c(op, 0, MemTy::B128, cache)
            });

            let mut m = b.add_f32(Opnd::Var(v[1]), Opnd::F32(0.0));
            let mut l = b.add_f32(Opnd::Var(v[2]), Opnd::F32(0.0));
            let mut acc01 = b.frag_slice(Opnd::Var(v[3]), 0, 2);
            let mut acc23 = b.frag_slice(Opnd::Var(v[4]), 0, 2);
            for k in 0..4usize {
                let sk_raw = b.add_i32(s_base, Opnd::I32(k as i32));
                let in_k = b.cmp(CmpPred::Lt, CmpTy::I32, sk_raw, splits_v);
                let lse_u = b.read_lane(lse_vec, k as u8);
                let lse = f32_of(&mut b, lse_u);
                let lse_eff = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(in_k), a: Opnd::Val(lse), b: Opnd::F32(-1.0e38) });
                let s_ok = b.cmp(CmpPred::Gt, CmpTy::F32, lse_eff, Opnd::F32(-1.0e37));
                let mask_i = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(s_ok), a: Opnd::I32(-1), b: Opnd::I32(0) });
                let t = b.mul_f32(lse_eff, log2e);
                let mn_raw = b.max_f32(m, t);
                let mn = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(s_ok), a: Opnd::Val(mn_raw), b: Opnd::Val(m) });
                let dm = b.sub_f32(m, mn);
                let a_raw = b.exp2_f32(dm);
                let a = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(s_ok), a: Opnd::Val(a_raw), b: Opnd::Val(one) });
                let dt = b.sub_f32(t, mn);
                let wg0 = b.exp2_f32(dt);
                let wg = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(s_ok), a: Opnd::Val(wg0), b: Opnd::Val(zf) });
                let a2 = b.let_(Op::Frag2Dup(Opnd::Val(a)));
                let wg2 = b.let_(Op::Frag2Dup(Opnd::Val(wg)));
                let ls0 = b.mul_f32(l, a);
                l = b.add_f32(ls0, wg);
                m = mn;

                let o4 = op_vecs[k];
                let w0 = b.frag_slice(Opnd::Val(o4), 0, 1);
                let w1 = b.frag_slice(Opnd::Val(o4), 1, 1);
                let w2 = b.frag_slice(Opnd::Val(o4), 2, 1);
                let w3 = b.frag_slice(Opnd::Val(o4), 3, 1);
                let m0 = b.let_(Op::AndI32(Opnd::Val(w0), Opnd::Val(mask_i)));
                let m1 = b.let_(Op::AndI32(Opnd::Val(w1), Opnd::Val(mask_i)));
                let m2_i = b.let_(Op::AndI32(Opnd::Val(w2), Opnd::Val(mask_i)));
                let m3_i = b.let_(Op::AndI32(Opnd::Val(w3), Opnd::Val(mask_i)));
                let x01 = b.frag2(m0, m1);
                let x23 = b.frag2(m2_i, m3_i);
                let s01 = b.pk_mul_f32(acc01, a2);
                let g01 = b.pk_mul_f32(x01, wg2);
                acc01 = b.pk_add_f32(s01, g01);
                let s23 = b.pk_mul_f32(acc23, a2);
                let g23 = b.pk_mul_f32(x23, wg2);
                acc23 = b.pk_add_f32(s23, g23);
            }
            let s_nx = b.add_i32(s_base, Opnd::I32(4));
            b.set_var(v[0], Opnd::Val(s_nx));
            b.set_var(v[1], Opnd::Val(m));
            b.set_var(v[2], Opnd::Val(l));
            b.set_var(v[3], Opnd::Val(acc01));
            b.set_var(v[4], Opnd::Val(acc23));
            let done = b.cmp(CmpPred::Ge, CmpTy::I32, s_nx, splits_v);
            b.break_if(done);
            b.end_loop();
            let u0 = b.frag_slice(Opnd::Var(v[3]), 0, 1);
            let u1 = b.frag_slice(Opnd::Var(v[3]), 1, 1);
            let u2 = b.frag_slice(Opnd::Var(v[4]), 0, 1);
            let u3 = b.frag_slice(Opnd::Var(v[4]), 1, 1);
            let f0 = f32_of(&mut b, u0);
            let f1 = f32_of(&mut b, u1);
            let f2 = f32_of(&mut b, u2);
            let f3 = f32_of(&mut b, u3);
            (Opnd::Var(v[1]), Opnd::Var(v[2]), [Opnd::Val(f0), Opnd::Val(f1), Opnd::Val(f2), Opnd::Val(f3)])
        }
    };
    // O = acc / l (bf16), LSE = (m + log2 l) ln 2
    let tiny = b.c_f32(1.0e-30);
    let lc = b.max_f32(l_f, tiny);
    let inv = b.rcp_f32(lc);
    let y: Vec<ValueId> = acc_f.iter().map(|a| b.mul_f32(*a, inv)).collect();
    let p0 = b.cvt_pk_bf16_f32(y[0], y[1]);
    let p1 = b.cvt_pk_bf16_f32(y[2], y[3]);
    let pk = b.frag_cat(&[Opnd::Val(p0), Opnd::Val(p1)]);
    let oh_row = b.bind_i32(ev(bi) * ev(nh) + ev(h));
    let po_row = b.ptr_mad(po, oh_row, Opnd::I32(1024));
    let col_b = b.bind_i32((ev(w) * 128 + ev(lane) * 4) * 2);
    let pq = b.let_(Op::PtrAdd { base: Opnd::Val(po_row), byte_off: Opnd::Val(col_b) });
    b.store_global_c(pq, 0, pk, MemTy::B64, false, CachePolicy::NT);
    let w0 = b.cmp(CmpPred::Eq, CmpTy::I32, w, Opnd::I32(0));
    b.begin_if(w0);
    let lg = b.log2_f32(lc);
    let s2 = b.add_f32(m_f, lg);
    let ln2 = b.c_f32(std::f32::consts::LN_2);
    let lse = b.mul_f32(s2, ln2);
    let pl2 = b.ptr_mad(pl, oh_row, Opnd::I32(4));
    b.store_global(pl2, 0, lse, MemTy::B32, false);
    b.end_if();
    let mut f = b.finish();
    f.kd.push(("inst_pref_size".into(), -1));
    f.lower_opts.extend(["mode2".into(), "zeroc".into(), "mulshl".into()]);
    f
}

// ------------------------------------------------------------------------------------------------------------------------------ MLA prefill (non-absorbed, hd192 / v128)

/// One prefill kernel of the family `mla_prefill_g1250_{a8w8,bf16}_hd192_v128[_causal][_sparse]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefillCfg {
    /// FP8 Q / K / V (`Fp8_16x16x64` for K = 192 = 3 x 64, the V product by `ds_load_tr8_b64`), else BF16 (`Bf16_16x16x32`: 6 x 32 and `ds_load_tr16_b128`)
    pub fp8: bool,
    /// `q_idx >= k_idx` mask, KV blocks past the query block skipped
    pub causal: bool,
    /// block-sparse KV traversal: the KV blocks of a query block from `block_indices [B, S / 64, topk_blocks]`
    pub sparse: bool,
}

/// Rows / queries per CTA and keys per tile.
pub const PF_BM: i32 = 64;
pub const PF_BN: i32 = 64;
pub(crate) const PF_HD: i32 = 192;
pub(crate) const PF_VD: i32 = 128;

/// Kernarg layout of a prefill kernel (byte offsets).
#[derive(Clone, Copy, Debug)]
pub struct PrefillAbi {
    pub q: u32,
    pub k: u32,
    pub v: u32,
    pub o: u32,
    pub lse: u32,
    /// sparse: block_indices
    pub bidx: u32,
    /// a8w8: the per-tensor scale scalars (f32)
    pub qs: u32,
    pub ks: u32,
    pub vs: u32,
    /// i32: sequence length, heads; f32 softmax scale; sparse: topk_blocks
    pub s: u32,
    pub h: u32,
    pub scale: u32,
    pub topk: u32,
    pub size: u32,
}

impl PrefillAbi {
    pub fn of(c: &PrefillCfg) -> PrefillAbi {
        let mut at = 40u32;
        let mut take = |on: bool, n: u32| -> u32 {
            if on {
                let v = at;
                at += n;
                v
            } else {
                0
            }
        };
        let bidx = take(c.sparse, 8);
        let qs = take(c.fp8, 8);
        let ks = take(c.fp8, 8);
        let vs = take(c.fp8, 8);
        let s = take(true, 4);
        let h = take(true, 4);
        let scale = take(true, 4);
        let topk = take(c.sparse, 4);
        PrefillAbi { q: 0, k: 8, v: 16, o: 24, lse: 32, bidx, qs, ks, vs, s, h, scale, topk, size: at }
    }
}

/// The window body of the prefill pipeline: a 64-key tile of K (64 x 192) and V (64 x 128) staged by the tensor data mover into one of 2 ring slots; wave w owns
/// the 16 queries 16 w .. of the CTA's 64. S^T = K Q^T per 16-key block (lane (m, g) = query m, keys 16 j + 8 g + r), the online base-2 softmax (the row maximum
/// exchanged between the two lane halves through the wave's private LDS), P as the A operand straight from registers (the K order of the WMMA is free as long as
/// A and the transposing V reads agree) and O += P V into 8 accumulators of the 128 value dims.
pub struct PrefillBody {
    pub cfg: PrefillCfg,
    pub kv: Shared,
    pub pmx: Shared,
    pub pal: Shared,
    pub pk: ValueId,
    pub pv: ValueId,
    pub g1k: ValueId,
    pub g1v: ValueId,
    /// elements per K / V row in bytes
    pub krow: i32,
    pub vrow: i32,
    /// the byte stride between consecutive tokens of K / V (heads interleaved): H * row
    pub kstride: ValueId,
    pub vstride: ValueId,
    pub w: ValueId,
    pub m: ValueId,
    pub g: ValueId,
    pub lane: ValueId,
    /// the wave's first query (absolute) and the CTA's first query
    pub qw: ValueId,
    /// Q fragments: B operand, one Frag8 per 64-byte chunk of the row (3 fp8 / 6 bf16)
    pub q: Vec<ValueId>,
    pub cscale: ValueId,
    /// sparse: block table row pointer (BIDX + (b * QB + qb) * topk * 4) and topk
    pub bidx: Option<ValueId>,
    /// the byte offset of this CTA's table row inside `bidx`
    pub bidx_off: Option<ValueId>,
    pub topk: Option<ValueId>,
    pub nblk: Option<ValueId>,
    pub depth: u8,
    pub vars: Vec<VarId>,
    /// dense causal: the first key tile that needs the mask (`qb`: every tile below it lies strictly below the diagonal of every query of the CTA); the loop body then has an UNMASKED
    /// form (tiles before it) and the masked one (the diagonal tiles). None: always masked (non-causal: never; sparse: the table's blocks are masked tile by tile)
    pub diag0: Option<ValueId>,
}

impl PrefillBody {
    fn nchunk(&self) -> usize {
        (self.krow / 64) as usize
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
                let _ = nb;
                let kb0 = b.bind_i32(ev(bi).max(0).min(ev(nb) - 1) * 64);
                let kb = b.read_first_lane(kb0);
                (kb, Some(ok))
            }
            _ => (b.bind_i32(tile * 64), None),
        }
    }
}

impl PipeBody for PrefillBody {
    fn stage(&mut self, b: &mut FnBuilder, _role: Role, key0: &amdgpu_dsl::I32, slot: &SlotIdx) {
        let t = b.bind_i32(key0.clone() >> 6);
        let (kb, _) = self.key_base(b, ev(t));
        let r = self.kv.at(slot);
        let kslot = b.bind_i32(r.base());
        let slot_k_bytes = 64 * self.krow;
        // K rows (kb + 16 w ..): 16 rows per wave
        let koff = b.bind_i32((ev(kb) + ev(self.w) * 16) * ev(self.kstride));
        let klds = b.bind_i32(ev(kslot) + ev(self.w) * (16 * self.krow));
        let g0k = tdm_group0(b, self.pk, koff, Opnd::Val(klds));
        let voff = b.bind_i32((ev(kb) + ev(self.w) * 16) * ev(self.vstride));
        let vlds = b.bind_i32(ev(kslot) + slot_k_bytes + ev(self.w) * (16 * self.vrow));
        let g0v = tdm_group0(b, self.pv, voff, Opnd::Val(vlds));
        let (g1k, g1v) = (self.g1k, self.g1v);
        r.write(b, |b| {
            b.tensor_load_to_lds(Opnd::Val(g0k), Opnd::Val(g1k), None, TdmCpol::default());
            b.tensor_load_to_lds(Opnd::Val(g0v), Opnd::Val(g1v), None, TdmCpol::default());
        });
    }

    fn stage_complete(&mut self, b: &mut FnBuilder, _role: Role, _slot: &SlotIdx) {
        // a 2-slot ring: the next tile is complete at the end of the window (K and V: both loads)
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
        let mut v = vec![(DType::F32, Opnd::Val(neg)), (DType::F32, Opnd::Val(zf))];
        let acc = if self.cfg.fp8 { WmmaKind::Fp8_16x16x64 } else { WmmaKind::Bf16_16x16x32 }.acc_ty();
        for _ in 0..8 {
            let z = b.frag_cat(&[Opnd::I32(0); 8]);
            v.push((acc, Opnd::Val(z)));
        }
        v
    }

    fn bind_state(&mut self, vars: &[VarId]) {
        self.vars = vars.to_vec();
    }

    fn window(&mut self, b: &mut FnBuilder, _role: Role, t: &TileIt) {
        let c = self.cfg;
        let (w, m, g, lane) = (self.w, self.m, self.g, self.lane);
        let kv = self.kv.at(&t.cur);
        let sb = b.bind_i32(kv.base());
        let neg = b.c_f32(-1.0e30);
        let kind_qk = if c.fp8 { WmmaKind::Fp8_16x16x64 } else { WmmaKind::Bf16_16x16x32 };
        let nch = self.nchunk();
        let (kb, tile_ok) = self.key_base(b, t.key0() >> 6);
        // ---- S^T per 16-key block: K fragments of the block first, then the WMMA chain ----
        let kofs = b.bind_i32(ev(m) * self.krow + ev(g) * 32);
        let s: Vec<ValueId> = kv.read(b, |b| {
            (0..4i32)
                .map(|j| {
                    let fa: Vec<ValueId> = (0..nch as i32)
                        .map(|ci| {
                            let ci_off = if c.fp8 { 80 * ci } else { (ci / 2) * 144 + (ci % 2) * 64 };
                            let lo = b.bind_i32(ev(sb) + ev(kofs) + (16 * j * self.krow + ci_off));
                            let hi = b.bind_i32(ev(lo) + 16);
                            b.load_lds_b128x2(lo, hi)
                        })
                        .collect();
                    let mut acc: Option<Opnd> = None;
                    for ci in 0..nch {
                        let d = b.wmma(kind_qk, fa[ci], self.q[ci], acc);
                        acc = Some(Opnd::Val(d));
                    }
                    match acc {
                        Some(Opnd::Val(v)) => v,
                        _ => unreachable!(),
                    }
                })
                .collect()
        });
        // ---- the base-2 logits (32 per lane: keys 16 j + 8 g + r), masked: causal (key > query), sparse (an absent block) ----
        let keyl = b.bind_i32(ev(kb) + ev(g) * 8);
        let mut vals: Vec<ValueId> = Vec::with_capacity(32);
        for j in 0..4i32 {
            for r in 0..8u8 {
                let si = b.frag_slice(Opnd::Val(s[j as usize]), r, 1);
                let sf = f32_of(b, si);
                vals.push(b.mul_f32(sf, self.cscale));
            }
        }
        let mut x: Vec<Opnd> = vals.iter().map(|v| Opnd::Val(*v)).collect();
        let mask_if = |b: &mut FnBuilder, v: ValueId, j: i32, r: u8, tile_ok: Option<ValueId>, neg: ValueId, causal: bool| -> Opnd {
            let mut ok: Option<ValueId> = tile_ok;
            if causal {
                let key = b.add_i32(keyl, Opnd::I32(16 * j + r as i32));
                let q = b.add_i32(self.qw, Opnd::Val(m));
                let le = b.cmp(CmpPred::Le, CmpTy::I32, key, q);
                ok = Some(match ok {
                    None => le,
                    Some(o) => {
                        // both: an absent block masks every key (select the key bound itself out of range)
                        let big = b.c_i32(i32::MAX);
                        let k2 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(o), a: Opnd::Val(key), b: Opnd::Val(big) });
                        b.cmp(CmpPred::Le, CmpTy::I32, k2, q)
                    }
                });
            }
            match ok {
                Some(o) => Opnd::Val(b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(o), a: Opnd::Val(v), b: Opnd::Val(neg) })),
                None => Opnd::Val(v),
            }
        };
        match self.diag0 {
            Some(d) => {
                // dense causal: a wave-uniform branch around the mask (VALU only): the tiles strictly below the diagonal of every query of the CTA keep the raw logits
                let xv = b.declare_vars(&vals.iter().map(|v| (DType::F32, Opnd::Val(*v))).collect::<Vec<_>>());
                let tt = b.bind_i32(t.key0() >> 6);
                let on_diag = b.bind_cond(!ev(tt).lt(ev(d)));
                b.begin_if(on_diag);
                for j in 0..4i32 {
                    for r in 0..8u8 {
                        let k = (8 * j + r as i32) as usize;
                        let o = mask_if(b, vals[k], j, r, tile_ok, neg, true);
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
                        x[k] = mask_if(b, vals[k], j, r, tile_ok, neg, c.causal);
                    }
                }
            }
        }
        // ---- the row maximum: the lane's 32 values, then the other lane half's through the wave's private LDS ----
        let mut mx = b.max_f32(x[0].clone(), x[1].clone());
        for k in 2..x.len() {
            mx = b.max_f32(mx, x[k].clone());
        }
        let wr = b.bind_i32(self.pmx.mine(w).base() + (ev(g) * 16 + ev(m)) * 4);
        let rd = b.bind_i32(self.pmx.mine(w).base() + ((ev(g) ^ 1) * 16 + ev(m)) * 4);
        self.pmx.mine(w).write(b, t.it, |b| b.store_lds(wr, mx, MemTy::B32, false));
        b.wait_lds(0);
        let other = self.pmx.mine(w).read_back(b, t.it, |b| {
            let v = b.load_lds(rd, MemTy::B32);
            f32_of(b, v)
        });
        let mt = b.max_f32(mx, other);
        let vm = Opnd::Var(self.vars[0]);
        let m_new = b.max_f32(vm, mt);
        let dm = b.sub_f32(vm, m_new);
        let alpha = b.exp2_f32(dm);
        let mut lsum = b.mul_f32(Opnd::Var(self.vars[1]), alpha);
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
        // ---- alpha to the wave's private LDS (queries 8 g + r are read back by the O rows) ----
        let aw = b.bind_i32(self.pal.mine(w).base() + ev(m) * 4);
        self.pal.mine(w).write(b, t.it, |b| b.store_lds(aw, alpha, MemTy::B32, false));
        // ---- P as the A fragments (registers): lane (m, g) = query m, keys 16 j + 8 g + r ----
        let pa: Vec<ValueId> = if c.fp8 {
            // one fragment of 8 dwords: block j = dwords 2 j, 2 j + 1
            let mut dws: Vec<Opnd> = Vec::new();
            for j in 0..4usize {
                let p0 = b.cvt_pk_fp8x4_f32(p[8 * j], p[8 * j + 1], p[8 * j + 2], p[8 * j + 3]);
                let p1 = b.cvt_pk_fp8x4_f32(p[8 * j + 4], p[8 * j + 5], p[8 * j + 6], p[8 * j + 7]);
                dws.push(Opnd::Val(p0));
                dws.push(Opnd::Val(p1));
            }
            vec![b.frag_cat(&dws)]
        } else {
            // two fragments (keys 32 e .. 32 e + 31): blocks 2 e, 2 e + 1 as 8 bf16 pairs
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
        b.wait_lds(0);
        // ---- lazy rescale of O: only when some query's running maximum grew ----
        let grew = b.cmp(CmpPred::Lt, CmpTy::F32, alpha, Opnd::F32(1.0));
        let any = b.let_(Op::AnyLane(Opnd::Val(grew)));
        let vars = self.vars.clone();
        b.begin_if(any);
        let ab = self.pal.mine(w).base();
        let al: Vec<ValueId> = self.pal.mine(w).read_back(b, t.it, |b| {
            let lo = b.bind_i32(ab.clone() + ev(g) * 32);
            let hi = b.bind_i32(ev(lo) + 16);
            let a8 = b.load_lds_b128x2(lo, hi);
            (0..8u8)
                .map(|r| {
                    let v = b.frag_slice(Opnd::Val(a8), r, 1);
                    f32_of(b, v)
                })
                .collect()
        });
        for nt in 0..8 {
            for r in 0..8u8 {
                b.var_scale_lane(vars[2 + nt], r, al[r as usize]);
            }
        }
        b.end_if();
        // ---- O += P V ----
        let sv = b.bind_i32(sb_plus(sb, 64 * self.krow));
        kv.read(b, |b| {
            if c.fp8 {
                // B fragments of the 16 dims of tile nt by ds_load_tr8_b64: fetch lane f reads 8 bytes of token 8 (f >> 4) + (f & 3) + 4 ((f >> 3) & 1) of a
                // 16-token chunk jj, dims 8 ((f >> 2) & 1) + 16 nt
                let vl = b.bind_i32((((ev(lane) >> 4) << 3) + (ev(lane) & 3) + (((ev(lane) >> 3) & 1) << 2)) * self.vrow + (((ev(lane) >> 2) & 1) << 3));
                let fvs: Vec<ValueId> = (0..8i32)
                    .map(|nt| {
                        let a: Vec<ValueId> = (0..4i32).map(|jj| b.bind_i32(ev(sv) + ev(vl) + (16 * jj * self.vrow + 16 * nt))).collect();
                        b.load_lds_tr_b8x4(a[0], a[1], a[2], a[3])
                    })
                    .collect();
                for nt in 0..8 {
                    let o = vars[2 + nt];
                    let d = b.wmma(WmmaKind::Fp8_16x16x64, pa[0], fvs[nt], Some(Opnd::Var(o)));
                    b.set_var(o, Opnd::Val(d));
                }
            } else {
                // bf16: per 32-key half e and tile nt two ds_load_tr16_b128 (fetch lane l: key 16 (2 e + h) + 8 (l >> 4) + (l & 7), dims 8 ((l >> 3) & 1) + 16 nt)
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
                    for nt in 0..8 {
                        let o = vars[2 + nt];
                        let d = b.wmma(WmmaKind::Bf16_16x16x32, pa[e as usize], fvs[nt], Some(Opnd::Var(o)));
                        b.set_var(o, Opnd::Val(d));
                    }
                }
            }
        });
        b.set_var(self.vars[0], Opnd::Val(m_new));
        b.set_var(self.vars[1], Opnd::Val(lsum));
    }
}

fn sb_plus(sb: ValueId, k: i32) -> amdgpu_dsl::I32 {
    ev(sb) + k
}

/// The prefill kernel of `cfg`: grid `(S / 64, H, B)`, 128 threads (4 wave32), 64 queries x one head per CTA. `S` a multiple of 64 and `B S H row_bytes < 2 GiB` per
/// tensor (host contract). ABI: Q @0 (`[B, S, H, 192]`), K @8, V @16 (`[B, S, H, 128]`), O @24 (`[B, S, H, 128]` bf16), LSE @32 (`[B, H, S]` f32), then [sparse:
/// block_indices (i32 `[B, S / 64, topk]`)] [a8w8: the f32 scalars q_scale, k_scale, v_scale (pointers)], S (i32), H (i32), softmax scale (f32), [sparse: topk (i32)].
pub fn build_prefill(name: &str, cfg: PrefillCfg) -> Function {
    let abi = PrefillAbi::of(&cfg);
    let elem = if cfg.fp8 { 1 } else { 2 };
    let (krow, vrow) = (PF_HD * elem, PF_VD * elem);
    let mut b = FnBuilder::new(name, 128);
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
    // ---- bounds: S = 64 QB, H = HQ heads; grid (QB, HQ, B) ----
    b.sym_range("QB", 1, 2048);
    b.sym_range("HQ", 1, 256);
    b.ka_is(abi.s, Ext::sym("QB") * Ext::c(64));
    b.ka_is(abi.h, Ext::sym("HQ"));
    b.grid_is(0, Ext::sym("QB"));
    b.grid_is(1, Ext::sym("HQ"));
    let tok = Ext::grid_z() * Ext::sym("QB") * Ext::c(64) * Ext::sym("HQ");
    b.arg_tensor("Q", tok.clone() * Ext::c(krow as i64));
    b.arg_tensor("K", tok.clone() * Ext::c(krow as i64));
    b.arg_tensor("V", tok.clone() * Ext::c(vrow as i64));
    b.arg_tensor("O", tok.clone() * Ext::c(PF_VD as i64 * 2));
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
    // ---- LDS: the 2-slot K | V ring (both K and V rows TDM-padded by +16 B per 64B/128B interval so gcd(pitch, 256) == 16: zero bank conflicts), private exchange tiles, output staging ----
    let krow_lds = if cfg.fp8 { 3 * 80 } else { 3 * 144 };
    let vrow_lds = vrow + 16;
    let slot_bytes = (64 * krow_lds + 64 * vrow_lds) as i64;
    let mut lds = LdsPlan::new();
    let kv = lds.ring("KV", slot_bytes, 2, Layout::Linear);
    let pmx = lds.private("PMX", 128, 4, &[]);
    let pal = lds.private("PAL", 64, 4, &[]);
    let plx = lds.private("PLX", 128, 4, &[]);
    let outp = lds.private_over_slots("OUT", 16 * 256, 4, &[(&kv, 0), (&kv, 1)]);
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
    let qb = if cfg.causal { b.bind_i32((ev(s_v) >> 6) - 1 - ev(qb_raw)) } else { qb_raw };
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
    let q0 = b.bind_i32(ev(qb) * PF_BM);
    let qw = b.bind_i32(ev(q0) + ev(w) * 16);
    // K / V pointers of (b, h): the head's rows, tokens `H row` apart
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
    let lse_off = b.bind_i32(((ev(bi) * ev(h_v) + ev(hh)) * ev(s_v) + ev(qw) + ev(m)) * 4);
    // ---- the Q fragments: query row (b, qw + m, h), 64-byte chunks of 32 bytes per lane half ----
    let q_sv;
    let mut qf: Vec<ValueId> = Vec::new();
    {
        let mut u = Units::new();
        let (_, q) = u.capture(&mut b, "q_load", |b| {
            let row = b.bind_i32(ev(bk) + (ev(qw) + ev(m)) * ev(kstride) + ev(hh) * krow + ev(g) * 32);
            let rq = b.let_(Op::PtrAdd { base: Opnd::Val(pq), byte_off: Opnd::Val(row) });
            (0..(krow / 64) as u32)
                .map(|c| {
                    let parts: Vec<Opnd> = (0..2u32).map(|j| Opnd::Val(b.load_global(rq, 64 * c + 16 * j, MemTy::B128))).collect();
                    b.frag_cat(&parts)
                })
                .collect::<Vec<ValueId>>()
        });
        q_sv = sval("q", q.clone(), if cfg.fp8 { 8 } else { 16 });
        qf = q;
        StageInst::new("move.mla_q_load", Prim::M, "mla.q_load", contract(), u).param("rows", 16).param("dtype", if cfg.fp8 { "fp8" } else { "bf16" }).handover({
            let sv = q_sv.clone();
            move |_b| (vec![sv.clone()], Vec::new())
        }).emit(&mut b);
    }
    // ---- the tensor descriptors of a wave's 16 rows of K / V (rows `H row` apart; V padded by 4 dwords = 16 B per row) ----
    let desc = |b: &mut FnBuilder, base: ValueId, row: i32, stride: ValueId, pad: Option<(u16, u16)>| -> ValueId {
        let tile = TensorTile { data_size: 1, tensor_dim: [Opnd::I32(row), Opnd::Val(s_v)], stride0: Opnd::Val(stride), tile: [row as u16, 16], pad, wg_mask: 0 };
        b.tensor_desc_2d(&tile, Opnd::Val(base), Opnd::I32(0), Opnd::I32(0)).1
    };
    let k_pad = if cfg.fp8 { Some((16u16, 4u16)) } else { Some((32u16, 4u16)) };
    let g1k = desc(&mut b, pk_bh, krow, kstride, k_pad);
    let g1v = desc(&mut b, pv_bh, vrow, vstride, Some(((vrow / 4) as u16, 4)));
    // ---- the key range: causal up to the query block (sparse: the table's blocks, the causal mask applies to their keys) ----
    let nblk_v = b.bind_i32(ev(s_v) >> 6);
    let (bidx_row, topk_v, nkv) = if cfg.sparse {
        let pb = kp(&mut b, abi.bidx);
        let topk = b.let_(Op::KernargI32 { offset: abi.topk });
        let rowi = b.bind_i32((ev(bi) * ev(nblk_v) + ev(qb)) * ev(topk) * 4);
        (Some((pb, rowi)), Some(topk), topk)
    } else {
        let n = if cfg.causal { b.bind_i32(ev(qb) + 1) } else { nblk_v };
        (None, None, n)
    };
    // ---- the main loop ----
    let mut body = PrefillBody {
        cfg,
        kv,
        pmx,
        pal,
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
        qw,
        q: qf,
        cscale,
        bidx: bidx_row.map(|x| x.0),
        bidx_off: bidx_row.map(|x| x.1),
        topk: topk_v,
        nblk: if cfg.sparse { Some(nblk_v) } else { None },
        depth: 2,
        vars: Vec::new(),
        diag0: if cfg.causal && !cfg.sparse { Some(b.bind_i32(ev(qb))) } else { None },
    };
    let state_sv;
    {
        let mut u = Units::new();
        let klen = b.bind_i32(ev(nkv) * PF_BN);
        let (_, st) = u.capture(&mut b, "mainloop", |b| {
            let mut pipe = Pipeline::new(Cadence::OneWindow, nkv, klen, PF_BN, Ext::c(2048));
            pipe.slots = 2;
            pipe.run(b, Role::All, &mut body);
            b.wait_tensor(0);
            let vars = body.vars.clone();
            let mut vals: Vec<ValueId> = Vec::new();
            vals.push(b.add_f32(Opnd::Var(vars[0]), Opnd::F32(0.0)));
            vals.push(b.add_f32(Opnd::Var(vars[1]), Opnd::F32(0.0)));
            for nt in 0..8 {
                vals.push(b.frag_slice(Opnd::Var(vars[2 + nt]), 0, 8));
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
            .handover({
                let sv = state_sv.clone();
                move |_b| (vec![sv.clone()], Vec::new())
            })
            .emit(&mut b);
    }
    // ---- the epilogue: the row sums (the two lane halves through the private LDS), O / l (* v_scale) as bf16 through the wave's staging block over the dead ring, LSE ----
    b.wait_lds(0);
    b.barrier();
    let tend = b.c_i32(1 << 20);
    let lse_sv;
    {
        let mut u = Units::new();
        let tiny = b.c_f32(1.0e-30);
        let (_, lse) = u.capture(&mut b, "finalize", |b| {
            let wr = b.bind_i32(plx.mine(w).base() + (ev(g) * 16 + ev(m)) * 4);
            plx.mine(w).write(b, tend, |b| b.store_lds(wr, Opnd::Val(state_sv.values[1]), MemTy::B32, false));
            b.wait_lds(0);
            let pb = plx.mine(w).base();
            // query m's total row sum, and the 8 queries 8 g + r of the O rows
            let (lm, rows): (ValueId, Vec<ValueId>) = plx.mine(w).read_back(b, tend, |b| {
                let a0 = b.bind_i32(pb.clone() + ev(m) * 4);
                let a1 = b.bind_i32(pb.clone() + 64 + ev(m) * 4);
                let (x0, x1) = (b.load_lds(a0, MemTy::B32), b.load_lds(a1, MemTy::B32));
                let (f0, f1) = (f32_of(b, x0), f32_of(b, x1));
                let lm = b.add_f32(f0, f1);
                let r0 = b.bind_i32(pb.clone() + ev(g) * 32);
                let r0h = b.bind_i32(ev(r0) + 16);
                let r1 = b.bind_i32(pb.clone() + 64 + ev(g) * 32);
                let r1h = b.bind_i32(ev(r1) + 16);
                let (a8, b8) = (b.load_lds_b128x2(r0, r0h), b.load_lds_b128x2(r1, r1h));
                let rows: Vec<ValueId> = (0..8u8)
                    .map(|r| {
                        let (xa, xb) = (b.frag_slice(Opnd::Val(a8), r, 1), b.frag_slice(Opnd::Val(b8), r, 1));
                        let (fa, fb) = (f32_of(b, xa), f32_of(b, xb));
                        b.add_f32(fa, fb)
                    })
                    .collect();
                (lm, rows)
            });
            let one = b.c_f32(1.0);
            let vs = vscale.unwrap_or(one);
            let inv: Vec<ValueId> = rows
                .iter()
                .map(|l| {
                    let lc = b.max_f32(*l, tiny);
                    let rl = b.rcp_f32(lc);
                    b.mul_f32(rl, vs)
                })
                .collect();
            let ob = outp.mine(w).base();
            outp.mine(w).write(b, tend, |b| {
                for nt in 0..8usize {
                    let ov = state_sv.values[2 + nt];
                    for r in 0..8u8 {
                        let e = b.frag_slice(Opnd::Val(ov), r, 1);
                        let ef = f32_of(b, e);
                        let y = b.mul_f32(ef, inv[r as usize]);
                        let h16 = b.cvt_pk_bf16_f32(y, y);
                        let a = b.bind_i32(ob.clone() + ((ev(g) * 8 + r as i32) * 128 + (16 * nt as i32) + ev(m)) * 2);
                        b.store_lds(a, h16, MemTy::U16, false);
                    }
                }
            });
            b.wait_lds(0);
            // 8 chunks of 16 bytes per lane: chunk c = lane + 32 k = (row c / 16, column chunk c % 16) of the wave's 16 x 256-byte block
            let rows_b = b.bind_i32((ev(bi) * ev(tok_per_b) + (ev(qw) + (ev(lane) >> 4)) * ev(h_v) + ev(hh)) * 256 + (ev(lane) & 15) * 16);
            let po_w = b.let_(Op::PtrAdd { base: Opnd::Val(po), byte_off: Opnd::Val(rows_b) });
            let rs = b.bind_i32(ev(h_v) * 512);
            let vals: Vec<ValueId> = outp.mine(w).read_back(b, tend, |b| {
                (0..8i32)
                    .map(|k| {
                        let a = b.bind_i32(ob.clone() + ev(lane) * 16 + 512 * k);
                        b.load_lds_b128(a)
                    })
                    .collect()
            });
            for k in 0..8i32 {
                let ko = b.bind_i32(ev(rs) * k);
                let pk2 = b.let_(Op::PtrAdd { base: Opnd::Val(po_w), byte_off: Opnd::Val(ko) });
                b.store_global(pk2, 0, vals[k as usize], MemTy::B128, false);
            }
            // LSE of query m: (max + log2 l) ln 2, or -inf when every key block is masked (`l == 0`)
            let zf = b.c_f32(0.0);
            let ninf = b.c_f32(f32::NEG_INFINITY);
            let empty_q = b.cmp(CmpPred::Le, CmpTy::F32, lm, zf);
            let lc = b.max_f32(lm, tiny);
            let lg = b.log2_f32(lc);
            let s2 = b.add_f32(Opnd::Val(state_sv.values[0]), lg);
            let ln2 = b.c_f32(std::f32::consts::LN_2);
            let raw_lse = b.mul_f32(s2, ln2);
            b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(empty_q), a: Opnd::Val(ninf), b: Opnd::Val(raw_lse) })
        });
        lse_sv = sval("lse", vec![lse], 32);
        StageInst::new("map.mla_finalize", Prim::E, "mla.finalize", contract_in(vec![state_sv.clone()]), u).param("dtype", "bf16").handover({
            let sv = lse_sv.clone();
            move |_b| (vec![sv.clone()], Vec::new())
        }).emit(&mut b);
    }
    {
        let mut u = Units::new();
        u.capture(&mut b, "lse_store", |b| {
            let pl = b.let_(Op::PtrAdd { base: Opnd::Val(plse), byte_off: Opnd::Val(lse_off) });
            b.store_global(pl, 0, lse_sv.values[0], MemTy::B32, false);
        });
        StageInst::new("move.mla_o_store", Prim::M, "mla.lse_store", contract_in(vec![lse_sv.clone()]), u).param("dtype", "f32").emit(&mut b);
    }
    let mut f = b.finish();
    f.lower_opts.push("msblive".into());
    f
}
