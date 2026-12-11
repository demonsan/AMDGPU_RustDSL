//! The gfx1250 grouped expert GEMMs (docs/g1250-moe-mhc.md), the #16 stage 1 and #17 stage 2 of the MoE pipeline: one CTA per (output column tile, M tile) of the routed, expert-sorted slot list
//! (`moe_sorting_g1250` + `moe_quant_scatter_g1250`), the operand tiles streamed by the tensor data mover into the 2-slot LDS ring of `amdgpu_stage::gemm::tdm_mx` and the scaled WMMA main
//! loop (`ScaleF8F4_16x16x128` for `a8w4`, the DSv4 reference: FP8 activations x FP4 weights; `ScaleF4F4_16x16x128` for `a4w4`).
//!
//! * `grouped_moe_stage1_g1250_{a8w4,a4w4}_bm<BM>_d<D>_i<I>[_qfp8|_qfp4]` (`BM` in {16, 32, 64, 128}, `D % 256 == 0`, `I % 128 == 0`): `[BM, D] x W_gate_up[e]^T`, the expert's gate rows `[0, I)` and up
//!   rows `[I, 2 I)` of `W_gate_up [E, 2 I, D]` in ONE B tile (128 gate + 128 up rows), then the clamped SwiGLU (`limit` kernarg) on the accumulators and the bf16 / fused MXFP8 / MXFP4
//!   (E8M0 `[rows, I / 32]`) store. Grid `(I / 128, max_tiles)`.
//! * `grouped_moe_stage2_g1250_{a8w4,a4w4}_bm<BM>_i<I>_d<D>[_atomic]` (`D % 256 == 0`, `I % 128 == 0`, `I % 256 == 0` for `a4w4`): `[BM, I] x W_down[e]^T` (`W_down [E, D, I]`), every row scaled by its
//!   routing weight, then stored at the row `token * K + slot` of `out [M, K, D]` (the combine kernel sums them) or, `_atomic` (Small M), added into `out [M, D]` with `global_atomic_pk_add_bf16`.
//!   Grid `(D / 128, max_tiles)`.
//!
//! Option suffixes (any order, after the shape / quantizer / `_atomic`; section 8.10 of the document; the dispatched defaults are `dispatch::g1250_moe_opts`):
//! * `_r<N>` an N-slot ring (N = 3 ..= 8) with relaxed tensor waits; `_la` the A-fragment look-ahead; `_co` cooperative tensor loads (4+ waves: one whole operand tile per wave, `MxGemmCfg::coop`; with `_bps` / `_ssh` only together with `_q4`);
//! * tiles: `_w4` the 2 x 2-wave tile (`BM >= 64`), `_w14` the 1 x 4-wave tile (`BM >= 32`; FlyDSL's `n_warp 4` layout: every wave the whole M tile and a quarter of the columns), `_n256` (stage 2) 256 output columns per CTA;
//! * `_bps`: the weights PRE-SHUFFLED, the vendor `shuffle_weight` 16 x 16-byte layout `[E][N / 16][K bytes x 16]`: one tensor row of a K slot = a contiguous 16-row block (1 KB at 128 K), no LDS pad, the B ring first in the LDS. For
//!   stage 1 the rows of `W_gate_up` are BLOCK-INTERLEAVED first (`gu_interleave`: block `2 j` = gate rows `16 j ..`, block `2 j + 1` = up rows `I + 16 j ..`): the B tile of a CTA is ONE contiguous tile and the clamped SwiGLU pairs adjacent
//!   accumulator blocks. Without it the gate half and the up half of the tile are separate 128-row regions (`b_up`);
//! * `_ssh`: the E8M0 scales in the K-shuffled layout `[rows / 32][K / 128][32][4]` (`MxGemmCfg::sshuf`: contiguous 128-byte scale tiles, one atom per slot, `BM % 32 == 0`); the A scales (`moe_quant_scatter_..._ssh`) and the stage-1
//!   output scales are in that layout too (`ScaleLayout::KShuffled`), so a stage-1 `_ssh` feeds a stage-2 `_ssh`;
//! * `_q4`: the 4-quadrant loop-carried main loop (`MxGemmCfg::q4`; even `tm` / `tn`, `BM >= 64`, or `BM >= 32` with `_w14`; an even number of K slots; a 3-slot ring);
//! * `_k2` (`a8w4`): 256 K per ring slot (`MxFp8Fp4K256`: 128-byte rows instead of 64-byte rows); `_ssh` / `_q4` put `a4w4` on the one-atom-per-slot `MxGemmKind::MxFp4K128`
//!   (128 K per slot), plain `a4w4` is the 256-K `MxFp4_16x16`;
//! * `_dce`: the `dce` pass of the dense GEMM kernels; `_opt`: the vendor-parity pipeline of the dense `_opt` GEMMs (`mode2`, `zeroc`, `msbgroup`, `phicoalesce`, the reordering scheduler, `sched_xdl_nostall`, `wmma_reuse`) + `dce`.
//!
//! A CTA of tile `t >= num_valid_ids[0] / BM` does nothing (a wave-uniform branch around the whole body); otherwise the expert is `sorted_expert_ids[t]` and every operand pointer is moved to the
//! tile / expert with a 64-bit `ptr_mad`, so no 32-bit offset exceeds one tile / one expert.
//!
//! ABI (kernarg byte offsets), stage 1: sorted_x @0 (A: fp8 `[rows, D]` / fp4 `[rows, D / 2]`), w @8 (fp4 `[E, 2 I, D / 2]`), sorted_x_scale @16 (E8M0 `[rows, D / 32]`), w_scale @24 (`[E, 2 I, D / 32]`),
//! expert_ids @32, num_valid_ids @40, out @48 (+ out_scale @56 for the fused quantizers), then tiles @ (i32: the grid y), experts @ (i32), limit (f32). Stage 2: a @0, w @8, a_scale @16,
//! w_scale @24, expert_ids @32, num_valid_ids @40, sorted_ids @48, sorted_weights @56, out @64, then tiles, experts, m (tokens), topk (i32). `rows` = tiles x BM.

use amdgpu_dsl::{CachePolicy, BinOp, CmpPred, CmpTy, DType, Ext, FnBuilder, Function, Op, Opnd, TensorTile, ValueId};
use amdgpu_stage::g1250_moe::*;
use amdgpu_stage::g1250_rows::MxCfg;
use amdgpu_stage::gemm::tdm_mx::*;
use amdgpu_stage::{Cadence, Pipeline};
use amdgpu_tile::mx::{MxDtype, ScaleLayout};
use amdgpu_tile::shared::{Layout, LdsPlan, Shared};
use amdgpu_tile::ev;

/// The output of a grouped kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GOut {
    /// bf16 (stage 1: the activated `[rows, I]`; stage 2: the `[M, K, D]` rows of the combine kernel)
    Bf16,
    /// stage 1: fused MX quantization (`_qfp8` / `_qfp4`)
    Mx(MxDtype),
    /// stage 2: `global_atomic_pk_add_bf16` into `out [M, D]`
    Atomic,
    /// stage 2 (`_contig`): contiguous unscaled `[rows, D]` bf16 (`epi_gather_store_bf16_stage_c`), paired with `moe_gather_reduce_..._idx`
    Contig,
}

/// One grouped kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GroupedSpec {
    pub stage1: bool,
    pub a4: bool,
    pub bm: i32,
    pub d: u32,
    pub i: u32,
    pub out: GOut,
    /// `_r<N>` (N in 3 ..= 8): an N-slot ring with relaxed tensor waits (`MxGemmCfg::slots` N + `relax`); 2 = the plain 2-slot ring
    pub ring: u8,
    /// `_la`: the A-fragment look-ahead (`MxGemmCfg::ldahead`)
    pub la: bool,
    /// `_co`: cooperative tensor loads (`MxGemmCfg::coop`)
    pub co: bool,
    /// `_w4`: the 2 x 2-wave tile (`BM >= 64`)
    pub w4: bool,
    /// `_bps`: pre-shuffled weights (stage 1: block-interleaved gate / up)
    pub bps: bool,
    /// `_ssh`: K-shuffled E8M0 scale layout
    pub ssh: bool,
    /// `_q4`: the 4-quadrant main loop
    pub q4: bool,
    /// `_k2` (`a8w4`): 256 K per ring slot (`MxGemmKind::MxFp8Fp4K256`: 128-byte B rows, two atoms per slot)
    pub k2: bool,
    /// `_dce`: the `dce` lowering pass of the dense GEMM kernels (`gemm::g1250::finish`)
    pub dce: bool,
    /// `_n256`: 256 output columns per CTA; `_n512` (stage 2): 512 output columns per CTA (`D % 512 == 0`)
    pub n256: bool,
    pub n512: bool,
    /// `_nt` (stage 2): the scattered bf16 rows are stored non-temporally (written once, read once by the combine: they do not displace the weights / activations in the L2)
    pub nt: bool,
    /// `_w14`: the 1 x 4-wave tile (every wave the whole M tile and a quarter of the columns)
    pub w14: bool,
    /// `_opt`: the vendor-parity pipeline of the dense `_opt` GEMMs (`mode2`, `zeroc`, `msbgroup`, `phicoalesce`, the reordering scheduler, `sched_xdl_nostall`, `wmma_reuse`) + `dce`
    pub opt: bool,
    /// `_ps`: persistent 2-D tile loop (`grid = (nx, gys)` with `gys = max(1, 256 / nx)`): reads `num_valid_ids[0]` once, skips all empty padding tiles `>= ntiles`, and strides `tile` by `gys`
    pub ps: bool,
    /// `_xr`: 8-XCD x `GROUP_M = 8` L2-local workgroup rasterization (pins each physical XCD `lid & 7` to one weight column across 8 consecutive M-tiles)
    pub xr: bool,
    /// `_a14`: `.p2align 14` (`16 KiB` `.text` / kernel-entry alignment)
    pub a14: bool,
    /// `_db`: lean 1-block loop-carried seed + split barrier (`MxGemmCfg::db`: `vgpr <= 256`, `4` WGs/WGP)
    pub db: bool,
    /// `_c2x1` / `_c4x1`: `cx x 1` workgroup cluster multicast of shared `A` + `A_scale` across consecutive `N`-tiles of the same `M`-tile (`1` = no cluster)
    pub cx: u8,
    /// `_f4`: issue `a4w4` `_ssh` pairs of 16-row A blocks as the `gfx1250` `v_wmma_scale_f32_32x16x128_f4` atom
    pub f4: bool,
    /// `_rs`: `Cadence::RegStaged` register-pipelined mainloop (`rs_depth` = 2 or 3)
    pub rs: bool,
}

impl GroupedSpec {
    /// `a4w4` on the one-atom-per-slot kind (the shuffled-scale and 4-quadrant forms need `nsub = 1`).
    /// Output columns per CTA (stage 1: the gate columns, the B tile holds twice as many rows).
    pub fn bno(&self) -> i32 {
        if self.n512 {
            512
        } else if self.n256 {
            256
        } else {
            BNO
        }
    }
    pub fn k128(&self) -> bool {
        self.a4 && (self.ssh || self.q4 || self.db || self.rs)
    }
    pub fn kind(&self) -> MxGemmKind {
        match (self.a4, self.k128()) {
            (false, _) if self.k2 => MxGemmKind::MxFp8Fp4K256,
            (false, _) => MxGemmKind::MxFp8Fp4,
            (true, false) => MxGemmKind::MxFp4_16x16,
            (true, true) => MxGemmKind::MxFp4K128,
        }
    }
    /// The main-loop configuration (stage 1: the gate + up tile of `2 BNO` rows) and the epilogue's output-tile configuration.
    pub fn cfgs(&self) -> (MxGemmCfg, MxGemmCfg) {
        let kind = self.kind();
        let mut cfg = MxGemmCfg::new(kind, tile_of(self.bm, if self.stage1 { 2 * self.bno() } else { self.bno() }, self.w4, self.w14));
        if self.ring >= 3 || self.q4 || self.db {
            cfg.slots = self.ring.max(3);
            cfg.relax = true;
        }
        cfg.ldahead = self.la;
        cfg.coop = self.co;
        cfg.bpre = self.bps;
        cfg.sshuf = self.ssh;
        cfg.q4 = self.q4;
        cfg.db = self.db;
        cfg.rs = self.rs;
        let gu_split = self.stage1 && !self.bps;
        if self.ssh && !gu_split && kind.nsub() == 1 {
            let ok_r1 = if self.q4 {
                (cfg.tile.tm() / 2) % 2 == 0 && (cfg.tile.tn() / 2) % 2 == 0
            } else {
                cfg.tile.tm() % 2 == 0 && cfg.tile.tn() % 2 == 0
            };
            if ok_r1 {
                cfg.scale_row1 = true;
            }
        }
        if self.f4 {
            cfg.f4_32x16 = true;
        }
        let epi = if self.stage1 { MxGemmCfg::new(kind, tile_of(self.bm, self.bno(), self.w4, self.w14)) } else { cfg };
        (cfg, epi)
    }
}

/// The non-panicking part of `MxGemmCfg::check` (+ the tile checks) for the name parser.
fn cfg_ok(c: &MxGemmCfg) -> bool {
    let t = c.tile;
    let tile_ok = t.tm() >= 1 && t.tn() >= 1 && t.bm % (16 * t.wm) == 0 && t.bn % (16 * t.wn) == 0 && (t.wn as u32).is_power_of_two() && (t.tn() as u32).is_power_of_two() && t.tn() <= 16 && t.bm % t.waves() == 0 && t.bn % t.waves() == 0;
    if !tile_ok {
        return false;
    }
    let chunks_ok = |r: i32| (r / t.waves()) % 32 == 0 || (r / 32 <= t.waves() && ((r / 32) as u32).is_power_of_two() && (t.waves() as u32).is_power_of_two());
    let ssh_ok = !c.sshuf || (c.kind.nsub() == 1 && (!c.coop || t.waves() >= 4) && t.bm % 32 == 0 && t.bn % 32 == 0 && chunks_ok(t.bm) && chunks_ok(t.bn));
    let q4_ok = !c.q4 || (c.kind.nsub() == 1 && t.tm() % 2 == 0 && t.tn() % 2 == 0 && c.slots >= 3 && c.relax && !c.db);
    let db_ok = !c.db || (c.kind.nsub() == 1 && t.tm() >= 4 && t.tn() >= 2 && c.slots >= 3 && c.relax && !c.q4);
    let bpre_ok = !c.bpre || (t.bn % (16 * t.waves()) == 0 && (!c.coop || t.waves() >= 4));
    let coop_ok = !c.coop || t.waves() >= 4;
    ssh_ok && q4_ok && db_ok && bpre_ok && coop_ok && c.lds_fits()
}

/// Output columns per CTA (stage 1: gate columns; the B tile holds twice as many rows).
const BNO: i32 = 128;

pub fn by_name(name: &str) -> Option<Function> {
    spec_of(name).map(|s| build(name, s))
}

pub fn spec_of(name: &str) -> Option<GroupedSpec> {
    let (stage1, rest) = if let Some(r) = name.strip_prefix("grouped_moe_stage1_g1250_") {
        (true, r)
    } else {
        (false, name.strip_prefix("grouped_moe_stage2_g1250_")?)
    };
    let (a4, rest) = if let Some(r) = rest.strip_prefix("a8w4_bm") {
        (false, r)
    } else {
        (true, rest.strip_prefix("a4w4_bm")?)
    };
    // option suffixes (any order): `_r<N>` N-slot ring + relaxed waits, `_la` A-fragment look-ahead, `_co` cooperative tensor loads
    let (mut rest, mut ring, mut la, mut co, mut w4, mut bps, mut ssh, mut q4, mut k2, mut dce, mut opt, mut n256, mut n512, mut w14, mut nt, mut ps, mut xr, mut a14, mut db, mut cx, mut f4, mut rs) = (rest, 2u8, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, 1u8, false, false);
    loop {
        if let Some((head, n)) = rest.rsplit_once("_r").filter(|(_, n)| !n.is_empty() && n.chars().all(|c| c.is_ascii_digit())) {
            let n: u8 = n.parse().ok().filter(|n| (3..=8).contains(n))?;
            (rest, ring) = (head, n);
        } else if let Some(r) = rest.strip_suffix("_la") {
            (rest, la) = (r, true);
        } else if let Some(r) = rest.strip_suffix("_co") {
            (rest, co) = (r, true);
        } else if let Some(r) = rest.strip_suffix("_w4") {
            (rest, w4) = (r, true);
        } else if let Some(r) = rest.strip_suffix("_bps") {
            (rest, bps) = (r, true);
        } else if let Some(r) = rest.strip_suffix("_ssh") {
            (rest, ssh) = (r, true);
        } else if let Some(r) = rest.strip_suffix("_q4") {
            (rest, q4) = (r, true);
        } else if let Some(r) = rest.strip_suffix("_db") {
            (rest, db) = (r, true);
        } else if let Some(r) = rest.strip_suffix("_rs") {
            (rest, rs) = (r, true);
        } else if let Some(r) = rest.strip_suffix("_f4") {
            (rest, f4) = (r, true);
        } else if let Some(r) = rest.strip_suffix("_c2x1") {
            if cx != 1 { return None; }
            (rest, cx) = (r, 2);
        } else if let Some(r) = rest.strip_suffix("_c4x1") {
            if cx != 1 { return None; }
            (rest, cx) = (r, 4);
        } else if let Some(r) = rest.strip_suffix("_k2") {
            (rest, k2) = (r, true);
        } else if let Some(r) = rest.strip_suffix("_nt") {
            (rest, nt) = (r, true);
        } else if let Some(r) = rest.strip_suffix("_w14") {
            (rest, w14) = (r, true);
        } else if let Some(r) = rest.strip_suffix("_n256") {
            (rest, n256) = (r, true);
        } else if let Some(r) = rest.strip_suffix("_n512") {
            (rest, n512) = (r, true);
        } else if let Some(r) = rest.strip_suffix("_dce") {
            (rest, dce) = (r, true);
        } else if let Some(r) = rest.strip_suffix("_opt") {
            (rest, opt) = (r, true);
        } else if let Some(r) = rest.strip_suffix("_ps") {
            (rest, ps) = (r, true);
        } else if let Some(r) = rest.strip_suffix("_xr") {
            (rest, xr) = (r, true);
        } else if let Some(r) = rest.strip_suffix("_a14") {
            (rest, a14) = (r, true);
        } else {
            break;
        }
    }
    let (bm, rest) = rest.split_once('_')?;
    let bm: i32 = bm.parse().ok()?;
    if ![16, 32, 64, 128].contains(&bm) {
        return None;
    }
    let num = |s: &str| s.parse::<u32>().ok().filter(|&v| v > 0 && v <= 32768);
    let (d, i, out) = if stage1 {
        let (rest, out) = if let Some(r) = rest.strip_suffix("_qfp8") {
            (r, GOut::Mx(MxDtype::Fp8E4m3))
        } else if let Some(r) = rest.strip_suffix("_qfp4") {
            (r, GOut::Mx(MxDtype::Fp4E2m1))
        } else {
            (rest, GOut::Bf16)
        };
        let (d, i) = rest.strip_prefix('d')?.split_once("_i")?;
        (num(d)?, num(i)?, out)
    } else {
        let (rest, out) = if let Some(r) = rest.strip_suffix("_atomic") {
            (r, GOut::Atomic)
        } else if let Some(r) = rest.strip_suffix("_contig") {
            (r, GOut::Contig)
        } else {
            (rest, GOut::Bf16)
        };
        let (i, d) = rest.strip_prefix('i')?.split_once("_d")?;
        (num(d)?, num(i)?, out)
    };
    let spec = GroupedSpec { stage1, a4, bm, d, i, out, ring, la, co, w4, bps, ssh, q4, k2, dce, opt, n256, n512, w14, nt, ps, xr, a14, db, cx, f4, rs };
    let kslot = if (a4 && !spec.k128()) || k2 { 256 } else { 128 };
    let k = if stage1 { d } else { i };
    let n_cols_out = if stage1 { i } else { d };
    if n256 && n512 {
        return None;
    }
    let nx = n_cols_out / spec.bno() as u32;
    // `_w4`: the 2 x 2-wave tile exists for BM >= 64; the pair loop of `_q4` needs an even number of K slots
    let (main, epi) = spec.cfgs();
    let rs_ok = !rs || (!q4 && !db && !la && main.kind.nsub() == 1 && main.slots <= 3 && main.tile.tm() * main.tile.tn() <= 32);
    let f4_ok = !f4 || (a4 && spec.k128() && main.scale_row1 && !db && (if q4 { (main.tile.tm() / 2) % 2 == 0 } else { main.tile.tm() % 2 == 0 }));
    (d % 256 == 0 && i % BNO as u32 == 0 && rs_ok && f4_ok && !(xr && ps) && (cx == 1 || (!ps && bm >= 32 && nx > 0 && nx % cx as u32 == 0)) && (!n256 || n_cols_out % 256 == 0) && (!n512 || (!stage1 && d % 512 == 0)) && k % kslot == 0 && (!co || bps || !stage1) && (!q4 || bps || !stage1) && (!nt || !stage1) && (!w4 || bm >= 64) && (!w14 || (!w4 && bm >= 32)) && (!k2 || !a4) && (!q4 || (k / kslot) % 2 == 0) && cfg_ok(&main) && cfg_ok(&epi)).then_some(spec)
}

fn tile_of(bm: i32, bn: i32, w4: bool, w14: bool) -> MxTile {
    let (wm, wn) = match bm {
        16 => (1, 4),
        _ if w14 => (1, 4),
        32 => (2, 2),
        _ if w4 => (2, 2),
        64 => (2, 4),
        _ => (4, 2),
    };
    MxTile { bm, bn, wm, wn, cx: 1, cy: 1 }
}

pub fn build(name: &str, s: GroupedSpec) -> Function {
    let kind = s.kind();
    let bm = s.bm;
    let (k_el, n_rows) = if s.stage1 { (s.d as i32, 2 * s.i as i32) } else { (s.i as i32, s.d as i32) };
    // the epilogue's output tile: stage 1 keeps the gate half (the accumulators hold gate + up blocks)
    let (cfg, cfg_epi) = s.cfgs();
    cfg.check();
    cfg_epi.check();
    // stage 1 of the pre-shuffled weights: gate / up are block-interleaved, the B tile is ONE contiguous tile (no gate / up halves)
    let gu_split = s.stage1 && !s.bps;
    let (tm, tn) = (cfg.tile.tm(), cfg.tile.tn());
    let tn_out = cfg_epi.tile.tn();
    let nw = cfg.tile.waves();
    let (a_by, b_by, s_by) = (kind.a_bytes(), kind.b_bytes(), kind.s_bytes());
    let kb_a = k_el * kind.a_bits() / 8;
    let kb_b = k_el * kind.b_bits() / 8;
    let kb_s = k_el / 32;
    let ksd = k_el / 128;
    let n_cols_out = if s.stage1 { s.i as i64 } else { s.d as i64 };
    let mut fb = FnBuilder::new(name, cfg.tile.threads());
    let b = &mut fb;
    // ---- ABI
    let mut at = 0u32;
    let mut ptr = |b: &mut FnBuilder, n: &str| {
        b.arg(n, DType::Ptr, at, 8);
        at += 8;
        at - 8
    };
    let (o_a, o_b, o_sa, o_sb, o_eid, o_nv) = (ptr(b, "a"), ptr(b, "w"), ptr(b, "a_scale"), ptr(b, "w_scale"), ptr(b, "expert_ids"), ptr(b, "num_valid_ids"));
    let (o_sids, o_sw) = if s.stage1 { (None, None) } else { (Some(ptr(b, "sorted_ids")), Some(ptr(b, "sorted_weights"))) };
    let o_out = ptr(b, "out");
    let o_qs = matches!(s.out, GOut::Mx(_)).then(|| ptr(b, "out_scale"));
    let mut q = at;
    let mut i32arg = |b: &mut FnBuilder, n: &str, ty: DType| {
        b.arg(n, ty, q, 4);
        q += 4;
        q - 4
    };
    let o_tm = i32arg(b, "tiles", DType::I32);
    let o_ex = i32arg(b, "experts", DType::I32);
    let (o_m, o_tk) = if s.stage1 { (None, None) } else { (Some(i32arg(b, "m", DType::I32)), Some(i32arg(b, "topk", DType::I32))) };
    let o_lim = s.stage1.then(|| i32arg(b, "limit", DType::F32));
    // ---- host contract
    let nx = n_cols_out / s.bno() as i64;
    let gys = (256 / nx).max(1);
    b.sym_range("E", 1, 512);
    b.ka_is(o_ex, Ext::sym("E"));
    b.ka_range(o_tm, 1, 1 << 16);
    if s.ps {
        b.grid_is(1, Ext::c(gys));
    } else {
        b.ka_is(o_tm, Ext::grid_y());
    }
    b.grid_is(0, Ext::c(nx));
    let tiles = Ext::ka(o_tm);
    let rows = tiles.clone() * Ext::c(bm as i64);
    b.arg_tensor("a", rows.clone() * Ext::c(kb_a as i64));
    b.arg_tensor("a_scale", rows.clone() * Ext::c(kb_s as i64));
    b.arg_tensor("w", Ext::sym("E") * Ext::c(n_rows as i64 * kb_b as i64));
    b.arg_tensor("w_scale", Ext::sym("E") * Ext::c(n_rows as i64 * kb_s as i64));
    b.arg_tensor("expert_ids", tiles.clone() * Ext::c(4));
    b.arg_tensor("num_valid_ids", Ext::c(8));
    if s.stage1 {
        let ob = match s.out {
            GOut::Bf16 => 2 * s.i as i64,
            GOut::Mx(MxDtype::Fp8E4m3) => s.i as i64,
            _ => s.i as i64 / 2,
        };
        b.arg_tensor("out", rows.clone() * Ext::c(ob));
        if matches!(s.out, GOut::Mx(_)) {
            b.arg_tensor("out_scale", rows.clone() * Ext::c(s.i as i64 / 32));
        }
    } else {
        let (m, tk) = (o_m.expect("m"), o_tk.expect("topk"));
        let mmax = (1i64 << 31) / (16 * 2 * s.d as i64);
        b.ka_range(m, 1, mmax);
        b.ka_range(tk, 1, 16);
        b.arg_tensor("sorted_ids", rows.clone() * Ext::c(4));
        b.arg_tensor("sorted_weights", rows.clone() * Ext::c(4));
        let out_bytes = match s.out {
            GOut::Atomic => Ext::ka(m) * Ext::c(2 * s.d as i64),
            GOut::Contig => rows.clone() * Ext::c(2 * s.d as i64),
            _ => Ext::ka(m) * Ext::ka(tk) * Ext::c(2 * s.d as i64),
        };
        b.arg_tensor("out", out_bytes);
    }
    // ---- LDS
    let mut lds = LdsPlan::new();
    let sbytes = cfg.slot_bytes();
    let (ra, rb, rsa, rsb) = if cfg.bpre {
        // planar, B FIRST (`bpre`): the B slots at the bottom of the LDS, then the A slots, then the scale tiles: a K slot's A and B tiles are in different 64 KB segments
        let rb = lds.ring("B", sbytes[1], cfg.slots as u32, Layout::Linear);
        let ra = lds.ring("A", sbytes[0], cfg.slots as u32, Layout::Linear);
        let [rsa, rsb] = lds.ring_group(cfg.slots as u32, [("SA", sbytes[2], Layout::Linear), ("SB", sbytes[3], Layout::Linear)]);
        (ra, rb, rsa, rsb)
    } else {
        let [ra, rb, rsa, rsb] = lds.ring_group(cfg.slots as u32, [("A", sbytes[0], Layout::Linear), ("B", sbytes[1], Layout::Linear), ("SA", sbytes[2], Layout::Linear), ("SB", sbytes[3], Layout::Linear)]);
        (ra, rb, rsa, rsb)
    };
    let scratch = {
        let ov: Vec<&Shared> = vec![&ra, &rb, &rsa, &rsb];
        lds.private("EPIW", cfg_epi.scratch_per_wave(), nw as u32, &ov)
    };
    lds.commit(b);
    // ---- scalars and the tile
    let kp = |b: &mut FnBuilder, off: u32| b.let_(Op::KernargPtr { offset: off });
    let (pa, pb, psa, psb) = (kp(b, o_a), kp(b, o_b), kp(b, o_sa), kp(b, o_sb));
    let (p_eid, p_nv, p_out) = (kp(b, o_eid), kp(b, o_nv), kp(b, o_out));
    let tid = b.let_(Op::WorkitemId);
    let lane = b.let_(Op::AndI32(Opnd::Val(tid), Opnd::I32(31)));
    let w = b.let_(Op::LshrI32(Opnd::Val(tid), Opnd::I32(5)));
    let wi = b.let_(Op::LshrI32(Opnd::Val(w), Opnd::I32(lg2(cfg.tile.wn))));
    let wj = b.let_(Op::AndI32(Opnd::Val(w), Opnd::I32(cfg.tile.wn - 1)));
    let mlane = b.let_(Op::AndI32(Opnd::Val(lane), Opnd::I32(15)));
    let g = b.let_(Op::LshrI32(Opnd::Val(lane), Opnd::I32(4)));
    let wid = b.let_(Op::ReadFirstLane(Opnd::Val(w)));
    let cx_i = s.cx as i32;
    let (cu_raw, wx_cl, gy_raw) = if s.cx > 1 {
        let t6 = b.let_(Op::ReadTtmp { idx: 6 });
        let t7 = b.let_(Op::ReadTtmp { idx: 7 });
        let t9 = b.let_(Op::ReadTtmp { idx: 9 });
        let wx = b.let_(Op::AndI32(Opnd::Val(t6), Opnd::I32(0xf)));
        let cyid = b.let_(Op::AndI32(Opnd::Val(t7), Opnd::I32(0xffff)));
        b.assume_trusted(wx, Ext::c(0), Ext::c(cx_i as i64 - 1), "cluster position x < cx (TTMP6[3:0])");
        b.assume_trusted(t9, Ext::c(0), Ext::c(nx / cx_i as i64 - 1), "cluster id x < nx / cx (TTMP9)");
        b.assume_trusted(cyid, Ext::c(0), Ext::grid_y() - Ext::c(1), "cluster id y < grid y (TTMP7[15:0])");
        (t9, Some(wx), cyid)
    } else {
        (b.let_(Op::WorkgroupIdX), None, b.let_(Op::WorkgroupIdY))
    };
    // this tile is routed work iff `tile < num_valid_ids[0] / BM`
    let r_nv = b.buffer_desc(p_nv, 8);
    let z0 = b.c_i32(0);
    let nvf = b.buffer_load_f32(r_nv, z0, 0i32, 0);
    let nv = b.bitcast_i32(nvf);
    let nv = b.read_first_lane(nv);
    let ntiles_raw = b.bind_i32(ev(nv).lshr(lg2(bm)));
    let tm_v = b.let_(Op::KernargI32 { offset: o_tm });
    let ntiles = b.bind_i32(ev(ntiles_raw).max(0).min(ev(tm_v)));
    let (gx, gy0) = if s.xr {
        let nx_u = (nx as i32) / cx_i;
        let p8 = nx_u & !7;
        let r = nx_u - p8;
        let tm8 = b.let_(Op::AndI32(Opnd::Val(ntiles), Opnd::I32(!7)));
        let in_swz = b.cmp(CmpPred::Lt, CmpTy::I32, gy_raw, tm8);
        let super_base = b.let_(Op::AndI32(Opnd::Val(gy_raw), Opnd::I32(!7)));
        let m_old = b.let_(Op::AndI32(Opnd::Val(gy_raw), Opnd::I32(7)));
        let local = b.bind_i32(ev(m_old) * nx_u + ev(cu_raw));
        let (cu_s, m_s) = if p8 > 0 && r == 0 {
            let lo = b.let_(Op::AndI32(Opnd::Val(local), Opnd::I32(7)));
            let blk = b.let_(Op::LshrI32(Opnd::Val(local), Opnd::I32(6)));
            let blk8 = b.let_(Op::ShlI32(Opnd::Val(blk), Opnd::I32(3)));
            let gxs = b.add_i32(lo, blk8);
            let ms0 = b.let_(Op::LshrI32(Opnd::Val(local), Opnd::I32(3)));
            let ms = b.let_(Op::AndI32(Opnd::Val(ms0), Opnd::I32(7)));
            (gxs, ms)
        } else if p8 > 0 {
            let in_p8 = b.cmp(CmpPred::Lt, CmpTy::I32, local, Opnd::I32(p8 * 8));
            let lo = b.let_(Op::AndI32(Opnd::Val(local), Opnd::I32(7)));
            let blk = b.let_(Op::LshrI32(Opnd::Val(local), Opnd::I32(6)));
            let blk8 = b.let_(Op::ShlI32(Opnd::Val(blk), Opnd::I32(3)));
            let gx_p8 = b.add_i32(lo, blk8);
            let ms0 = b.let_(Op::LshrI32(Opnd::Val(local), Opnd::I32(3)));
            let m_p8 = b.let_(Op::AndI32(Opnd::Val(ms0), Opnd::I32(7)));
            let rem = b.add_i32(local, Opnd::I32(-(p8 * 8)));
            let (gx_r, m_r) = if (r as u32).is_power_of_two() {
                let c_r = b.let_(Op::AndI32(Opnd::Val(rem), Opnd::I32(r - 1)));
                let gxr = b.add_i32(c_r, Opnd::I32(p8));
                let mr = b.let_(Op::LshrI32(Opnd::Val(rem), Opnd::I32(lg2(r))));
                (gxr, mr)
            } else {
                let c_r = b.let_(Op::LshrI32(Opnd::Val(rem), Opnd::I32(3)));
                let gxr = b.add_i32(c_r, Opnd::I32(p8));
                let mr = b.let_(Op::AndI32(Opnd::Val(rem), Opnd::I32(7)));
                (gxr, mr)
            };
            let gxs = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(in_p8), a: Opnd::Val(gx_p8), b: Opnd::Val(gx_r) });
            let ms = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(in_p8), a: Opnd::Val(m_p8), b: Opnd::Val(m_r) });
            (gxs, ms)
        } else if (r as u32).is_power_of_two() {
            let gxs = b.let_(Op::AndI32(Opnd::Val(local), Opnd::I32(r - 1)));
            let ms = b.let_(Op::LshrI32(Opnd::Val(local), Opnd::I32(lg2(r))));
            (gxs, ms)
        } else {
            let gxs = b.let_(Op::LshrI32(Opnd::Val(local), Opnd::I32(3)));
            let ms = b.let_(Op::AndI32(Opnd::Val(local), Opnd::I32(7)));
            (gxs, ms)
        };
        let cu_id = b.bind_i32(ev(cu_raw) + 0);
        let gy_id = b.bind_i32(ev(gy_raw) + 0);
        let gy_s = b.add_i32(super_base, m_s);
        let cu_sel = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(in_swz), a: Opnd::Val(cu_s), b: Opnd::Val(cu_id) });
        let gy_sel = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(in_swz), a: Opnd::Val(gy_s), b: Opnd::Val(gy_id) });
        let cu_c = b.bind_i32(ev(cu_sel).max(0).min(nx_u - 1));
        let gx_u = match wx_cl {
            Some(wx) => b.bind_i32(ev(cu_c) * cx_i + ev(wx)),
            None => cu_c,
        };
        let gx_c = b.bind_i32(ev(gx_u).max(0).min((nx as i32) - 1));
        let gy_c = b.bind_i32(ev(gy_sel).max(0).min(ev(tm_v) - 1));
        let gx_rfl = b.read_first_lane(gx_c);
        let gy_rfl = b.read_first_lane(gy_c);
        b.assume_trusted(gx_rfl, Ext::c(0), Ext::c(nx - 1), "gx_c is max(0, min(nx - 1, ...))");
        b.assume_trusted(gy_rfl, Ext::c(0), Ext::ka(o_tm) - Ext::c(1), "gy_c is max(0, min(tm_v - 1, ...))");
        (gx_rfl, gy_rfl)
    } else if let Some(wx) = wx_cl {
        let gx0 = b.mul_i32(cu_raw, Opnd::I32(cx_i));
        let gxu = b.add_i32(gx0, wx);
        let gx_c = b.bind_i32(ev(gxu).max(0).min((nx as i32) - 1));
        let gy_c = b.bind_i32(ev(gy_raw).max(0).min(ev(tm_v) - 1));
        let gx_rfl = b.read_first_lane(gx_c);
        let gy_rfl = b.read_first_lane(gy_c);
        b.assume_trusted(gx_rfl, Ext::c(0), Ext::c(nx - 1), "gx_c is max(0, min(nx - 1, ...))");
        b.assume_trusted(gy_rfl, Ext::c(0), Ext::ka(o_tm) - Ext::c(1), "gy_c is max(0, min(tm_v - 1, ...))");
        (gx_rfl, gy_rfl)
    } else {
        (cu_raw, gy_raw)
    };
    let valid = b.cmp(CmpPred::Lt, CmpTy::I32, gy0, ntiles);
    b.begin_if(valid);
    let ex_v = b.let_(Op::KernargI32 { offset: o_ex });
    let eb = b.bind_i32(ev(tm_v) << 2);
    let eb = b.read_first_lane(eb);
    let r_eid = b.buffer_desc_dyn(p_eid, eb);
    let mut ps_var = None;
    let tile = if s.ps {
        let lv = b.begin_loop(&[(DType::I32, Opnd::Val(gy0))]);
        ps_var = Some(lv[0]);
        let tm1 = b.bind_i32(ev(tm_v) - 1);
        let t0 = b.bind_i32(amdgpu_dsl::varx(lv[0]).min(ev(tm1)).max(0));
        b.read_first_lane(t0)
    } else {
        gy0
    };
    let eo = b.bind_i32(ev(tile) << 2);
    let ef = b.buffer_load_f32(r_eid, eo, 0i32, 0);
    let e0 = b.bitcast_i32(ef);
    let e0 = b.read_first_lane(e0);
    // (a corrupt id is clamped into 0 ..= E - 1)
    let e1 = b.bin(BinOp::MaxI32, e0, 0i32);
    let ex_hi = b.bind_i32(ev(ex_v) - 1);
    let e = b.let_(Op::MinI32(Opnd::Val(e1), Opnd::Val(ex_hi)));
    let e = b.read_first_lane(e);
    // operand pointers moved to the tile (A, scales) and the expert (B, scales)
    let pa_t = { let c = b.c_i32(bm * kb_a); b.ptr_mad(pa, tile, c) };
    let psa_t = { let c = b.c_i32(bm * kb_s); b.ptr_mad(psa, tile, c) };
    let pb_e = { let c = b.c_i32(n_rows * kb_b); b.ptr_mad(pb, e, c) };
    let psb_e = { let c = b.c_i32(n_rows * kb_s); b.ptr_mad(psb, e, c) };
    // each wave loads a row slice of every tile; cooperative loads (`_co`, >= 4 waves; `MxGemmCfg::coop`): ONE tensor load per wave per K slot - with 4 waves waves 0 .. 3 load A, B, SA, SB whole (with >= 6 waves waves 0 / 1 the
    // top / bottom half of A, waves 2 / 3 of B, waves 4 / 5 the scales): the tensor-op count per stage (and so the ring depth the in-flight limit allows) drops from 4 to 1
    let coop = cfg.coop && nw >= 4;
    let (ra_n, rb_n) = if nw >= 6 { (2, 2) } else { (1, 1) };
    let (rpa, rpb) = if coop { (bm / ra_n, cfg.tile.bn / rb_n) } else { (bm / nw, cfg.tile.bn / nw) };
    let widi = if coop { Some(b.bind_i32(ev(wid) + 0)) } else { None };
    // (the indices are clamped so that the never executed addresses of the other waves stay inside the tensors)
    let (a_idx, b_idx, bsel) = if coop {
        let widi = widi.expect("widi");
        let bsel = b.bind_i32(ev(widi).lt(ra_n).select_i32(rb_n, ev(widi) - ra_n));
        let a_idx = b.bind_i32(ev(widi).min(ra_n - 1));
        let b_idx = b.bind_i32((ev(widi) - ra_n).max(0).min(rb_n - 1));
        (a_idx, b_idx, Some(bsel))
    } else {
        (wid, wid, None)
    };
    let a_org = b.bind_i32(ev(a_idx) * (rpa * kb_a));
    let sa_org = b.bind_i32(ev(wid) * (rpa * kb_s));
    let n0 = b.bind_i32(ev(gx) * s.bno());
    // the first B row of the CTA's tile: stage 1 of the interleaved weights `2 bno` rows per output tile
    let col0b = if s.stage1 && s.bps { b.bind_i32(ev(gx) * (2 * s.bno())) } else { n0 };
    let grow = if gu_split {
        // LDS rows [0, bno) of the B tile are the gate rows n0 .., rows [bno, 2 bno) the up rows I + n0 ..
        let wrow = b.bind_i32(ev(wid) * rpb);
        let upf = b.bind_i32(ev(wrow).lshr(lg2(s.bno())));
        b.bind_i32(ev(n0) + ev(wid) * rpb + ev(upf) * (s.i as i32 - s.bno()))
    } else {
        b.bind_i32(ev(col0b) + ev(b_idx) * rpb)
    };
    let b_org = b.bind_i32(ev(grow) * kb_b);
    // shuffled scales (`_ssh`): a wave whose row slice is below one 32-row chunk loads ONE chunk (wave `w` chunk `w % chunks`; the repeats are identical bytes to the same LDS place)
    let ssh = cfg.sshuf;
    let (ssh_a_chunk, ssh_b_chunk) = (ssh && rpa % 32 != 0, ssh && rpb % 32 != 0);
    let (ssh_a_chunk, ssh_b_chunk) = (ssh_a_chunk && !coop, ssh_b_chunk && !coop);
    let (rows_sa, rows_sb) = if coop { (bm, cfg.tile.bn) } else { (if ssh_a_chunk { 32 } else { rpa }, if ssh_b_chunk { 32 } else { rpb }) };
    let (ssh_ca, ssh_cb) = if ssh { (b.bind_i32(ev(wid) & (bm / 32 - 1)), b.bind_i32(ev(wid) & (cfg.tile.bn / 32 - 1))) } else { (wid, wid) };
    let sb_org = if coop { b.bind_i32(ev(col0b) * kb_s) } else if ssh_b_chunk { b.bind_i32((ev(col0b) + ev(ssh_cb) * 32) * kb_s) } else { b.bind_i32(ev(grow) * kb_s) };
    let sa_org = if coop { b.bind_i32(ev(wid) * 0) } else if ssh_a_chunk { b.bind_i32(ev(ssh_ca) * (32 * kb_s)) } else { sa_org };
    let (apitch, bpitch) = (cfg.a_pitch(), cfg.b_pitch());
    let wl_a = b.bind_i32(ev(a_idx) * (rpa * apitch));
    let wl_b = b.bind_i32(ev(b_idx) * (rpb * bpitch));
    let (wl_sa, wl_sb) = if coop {
        (b.bind_i32(ev(wid) * 0), b.bind_i32(ev(wid) * 0))
    } else {
        (if ssh_a_chunk { b.bind_i32(ev(ssh_ca) * (32 * s_by)) } else { b.bind_i32(ev(wid) * (rpa * s_by)) }, if ssh_b_chunk { b.bind_i32(ev(ssh_cb) * (32 * s_by)) } else { b.bind_i32(ev(wid) * (rpb * s_by)) })
    };
    let act: [Option<ValueId>; 4] = if coop {
        let widi = widi.expect("widi");
        [
            Some(b.bind_cond(ev(widi).lt(ra_n))),
            Some(b.bind_cond(ev(bsel.expect("bsel")).lt(rb_n))),
            Some(b.bind_cond(ev(widi).eq(ra_n + rb_n))),
            Some(b.bind_cond(ev(widi).eq(ra_n + rb_n + 1))),
        ]
    } else {
        [None; 4]
    };
    let tnb = if gu_split { tn_out } else { tn };
    let abase = b.bind_i32((ev(wi) * (tm * 16) + ev(mlane)) * apitch + (ev(g) << 4));
    let bbase = if cfg.bpre {
        // pre-shuffled: the wave's first block, then the lane's 16 bytes of the 512-byte run (`bpre_offset`)
        b.bind_i32(ev(wj) * (tnb * 16 * b_by) + (ev(g) << 8) + (ev(mlane) << 4))
    } else {
        b.bind_i32((ev(wj) * (tnb * 16) + ev(mlane)) * bpitch + (ev(g) << 4))
    };
    let slane = if cfg.scale_row1 { lane } else { mlane };
    let sabase = b.bind_i32((ev(wi) * (tm * 16) + ev(slane)) * s_by);
    let sbbase = b.bind_i32((ev(wj) * (tnb * 16) + ev(slane)) * s_by);
    let mask_a = (s.cx > 1).then(|| Opnd::I32((1 << s.cx) - 1));
    // descriptor group 1 of the four tensors
    let g1 = |b: &mut FnBuilder, base: ValueId, org: ValueId, esz: u8, dim0: i32, rows: i32, stride: i32, mask: Option<Opnd>, pad: Option<(u16, u16)>| -> ValueId {
        let tile = TensorTile { data_size: esz, tensor_dim: [Opnd::I32(dim0), Opnd::I32(rows)], stride0: Opnd::I32(stride), tile: [dim0 as u16, rows as u16], pad, wg_mask: 0 };
        let zz = b.add_i32(org, Opnd::I32(0));
        b.tensor_desc_2d_m(&tile, Opnd::Val(base), Opnd::Val(zz), Opnd::I32(0), mask).1
    };
    let pad_a = cfg.pad.then(|| ((a_by / 4) as u16, 4u16));
    let pad_b = (cfg.pad && !cfg.bpre).then(|| ((b_by / 4) as u16, 4u16));
    let g1a = g1(b, pa_t, a_org, 1, a_by, rpa, kb_a, mask_a, pad_a);
    // pre-shuffled B: one tensor row = a 16-row block of the K slot (`16 b_by` contiguous bytes), `rpb / 16` blocks per wave
    let g1b = if cfg.bpre { g1(b, pb_e, b_org, 1, 16 * b_by, rpb / 16, 16 * kb_b, None, None) } else { g1(b, pb_e, b_org, 1, b_by, rpb, kb_b, None, pad_b) };
    let (g1sa, g1sb) = if ssh {
        // a tile row = one 32-row chunk of the slot = 128 contiguous bytes, `rows / 32` chunk rows K bytes apart
        (g1(b, psa_t, sa_org, 1, 128, rows_sa / 32, k_el, mask_a, None), g1(b, psb_e, sb_org, 1, 128, rows_sb / 32, k_el, None, None))
    } else {
        (g1(b, psa_t, sa_org, 4, kind.nsub(), rows_sa, ksd, mask_a, None), g1(b, psb_e, sb_org, 4, kind.nsub(), rows_sb, ksd, None, None))
    };
    let nkv_i = k_el / kind.k_slot();
    let kk = b.c_i32(k_el);
    let nkv = b.c_i32(nkv_i);
    let mut pipe = Pipeline::new(if cfg.rs { Cadence::RegStaged } else { Cadence::OneWindow }, nkv, kk, kind.k_slot(), Ext::c(nkv_i as i64));
    if cfg.rs {
        pipe.rs_depth = cfg.slots;
    } else {
        pipe.slots = cfg.slots;
    }
    if !s.ps {
        pipe.static_nkv = Some(nkv_i);
    }
    if cfg.q4 {
        // the 4-quadrant window: two windows per pass (two fragment sets), the body synchronises the workgroup itself
        pipe.pair = true;
        pipe.body_sync = true;
    } else if cfg.db {
        pipe.body_sync = true;
    }
    if s.cx > 1 {
        b.cluster_barrier();
    }
    let mut body = MxGemmBody {
        cfg,
        a: ra,
        b: rb,
        sa: Some(rsa),
        sb: Some(rsb),
        pa: pa_t,
        pb: pb_e,
        psa: Some(psa_t),
        psb: Some(psb_e),
        a_org,
        b_org,
        sa_org: Some(sa_org),
        sb_org: Some(sb_org),
        g1: [Some(g1a), Some(g1b), Some(g1sa), Some(g1sb)],
        wl: [Some(wl_a), Some(wl_b), Some(wl_sa), Some(wl_sb)],
        abase,
        bbase,
        sabase: Some(sabase),
        sbbase: Some(sbbase),
        acc: Vec::new(),
        lock: false, // multicast rendezvous of identical requests (same as dense `_c4x4_..._q4`): no per-K-step cluster barrier stall
        b_up: gu_split.then(|| (tn_out, s.bno() * bpitch, s.bno() * s_by)),
        depth: cfg.slots,
        steady: false,
        leader: None,
        act,
        coop_wid: None,
        q4: Default::default(),
        first_cond: None,
        slot_bases: Vec::new(),
        db: Default::default(),
    };
    let peel_min = if pipe.pair { 2 } else { 1 };
    let period = if pipe.pair && cfg.slots % 2 != 0 { 2 * cfg.slots as i32 } else { cfg.slots as i32 };
    if !s.ps && nkv_i >= peel_min + period {
        body.bind_slot_bases(b);
    }
    // ---- the epilogue's lane coordinates (local rows of the tile; the output pointers are moved to the tile)
    let lg2tn = lg2(2 * tn_out);
    let rr = b.bind_i32(ev(lane).lshr(lg2tn));
    let c8 = b.bind_i32(ev(lane) & (2 * tn_out - 1));
    let erow0 = b.bind_i32(ev(wi) * (16 * tm) + ev(rr));
    let ecol0 = b.bind_i32(ev(n0) + ev(wj) * (16 * tn_out) + ev(c8) * 8);
    let lanes = EpiLanes { lane, row0: erow0, col0: ecol0 };
    // ---- stages
    let (main, acc) = mainloop_stage(b, body, pipe);
    main.emit(b);
    // the dead rings become the epilogue scratch
    b.wait_lds(0);
    b.barrier();
    if s.cx > 1 {
        b.cluster_barrier();
    }
    let acc = if s.stage1 {
        let limit = b.let_(Op::KernargF32 { offset: o_lim.expect("limit") });
        let (sw, y) = moe_swiglu_acc_stage(b, &cfg, &cfg_epi, &acc, limit, s.bps);
        sw.emit(b);
        y
    } else {
        acc
    };
    let ncols = b.c_i32(n_cols_out as i32);
    if !s.stage1 && s.out == GOut::Contig {
        let ob = 2 * s.d as i32;
        let po = { let c = b.c_i32(bm * ob); b.ptr_mad(p_out, tile, c) };
        let od = b.buffer_desc(po, (bm * ob) as u32);
        let pol = if s.nt { CachePolicy::NT } else { CachePolicy::NONE };
        epi_gather_store_bf16_stage_c(b, &cfg_epi, &scratch, wid, mlane, g, &lanes, ncols, od, &acc, true, pol).emit(b);
    } else {
        let (gather, rows_v) = epi_gather_stage(b, &cfg_epi, &scratch, wid, mlane, g, lane, &acc);
        gather.emit(b);
        if s.stage1 {
            let (ob, qs_by) = match s.out {
                GOut::Bf16 => (2 * s.i as i32, 0),
                GOut::Mx(MxDtype::Fp8E4m3) => (s.i as i32, s.i as i32 / 32),
                GOut::Mx(_) => (s.i as i32 / 2, s.i as i32 / 32),
                GOut::Atomic | GOut::Contig => unreachable!(),
            };
            let po = { let c = b.c_i32(bm * ob); b.ptr_mad(p_out, tile, c) };
            let od = b.buffer_desc(po, (bm * ob) as u32);
            match s.out {
                GOut::Bf16 => store_bf16_stage(b, &cfg_epi, &rows_v, &lanes, ncols, od, true).emit(b),
                GOut::Mx(dt) => {
                    let mxc = MxCfg::new(dt, if s.ssh { ScaleLayout::KShuffled } else { ScaleLayout::Natural });
                    let pq = kp(b, o_qs.expect("out_scale"));
                    let pqt = { let c = b.c_i32(bm * qs_by); b.ptr_mad(pq, tile, c) };
                    let sd = b.buffer_desc(pqt, (bm * qs_by) as u32);
                    let (qi, mx) = mx_quant_stage(b, &cfg_epi, &rows_v, mxc, true);
                    qi.emit(b);
                    mx_store_stage(b, &cfg_epi, &mx, &lanes, ncols, od, sd, mxc, true).emit(b);
                }
                GOut::Atomic | GOut::Contig => unreachable!(),
            }
        } else {
            let (p_sids, p_sw) = (kp(b, o_sids.expect("sids")), kp(b, o_sw.expect("sw")));
            let (m, tk) = (b.let_(Op::KernargI32 { offset: o_m.expect("m") }), b.let_(Op::KernargI32 { offset: o_tk.expect("topk") }));
            let psw_t = { let c = b.c_i32(bm * 4); b.ptr_mad(p_sw, tile, c) };
            let r_w = b.buffer_desc(psw_t, (bm * 4) as u32);
            let psi_t = { let c = b.c_i32(bm * 4); b.ptr_mad(p_sids, tile, c) };
            let r_ids = b.buffer_desc(psi_t, (bm * 4) as u32);
            let (sc, y) = moe_row_scale_stage(b, &cfg_epi, &rows_v, &lanes, r_w);
            sc.emit(b);
            match s.out {
                GOut::Atomic => moe_atomic_store_stage(b, &cfg_epi, &y, &lanes, s.d, p_out, r_ids, m, o_m.expect("m")).emit(b),
                _ => {
                    let mb = b.bind_i32(ev(m) * ev(tk) * (2 * s.d as i32));
                    let mb = b.read_first_lane(mb);
                    let od = b.buffer_desc_dyn(p_out, mb);
                    moe_scatter_store_stage(b, &cfg_epi, &y, &lanes, s.d, od, r_ids, m, tk, if s.nt { CachePolicy::NT } else { CachePolicy::NONE }).emit(b)
                }
            }
        }
    }
    if let Some(vy) = ps_var {
        b.wait_lds(0);
        b.barrier();
        let ny = b.bind_i32(amdgpu_dsl::varx(vy) + gys as i32);
        b.set_var(vy, Opnd::Val(ny));
        let done = b.cmp(CmpPred::Ge, CmpTy::I32, ny, ntiles);
        b.break_if(done);
        b.end_loop();
    }
    b.end_if();
    let mut f = fb.finish();
    if s.ps {
        f.lower_opts.push("zeroinit".into());
        f.kd.push(("g5:persistent_tile_loop".into(), 1));
    }
    if s.cx > 1 {
        f.kd.push(("cluster_dims".into(), s.cx as i64));
    }
    if s.a14 {
        f.kd.push(("text_align".into(), 14));
    }
    if s.dce || s.opt {
        f.lower_opts.extend(["dce"].iter().map(|x| x.to_string()).chain(amdgpu_codegen::DEFAULT_SCALAR.iter().map(|x| x.to_string())));
    }
    if s.opt {
        // the pipeline of the vendor-parity `tdm_f4` loops (the dense GEMMs' `_opt`)
        for o in ["mode2", "zeroc", "msbgroup", "phicoalesce"] {
            if !f.lower_opts.iter().any(|x| x == o) {
                f.lower_opts.push(o.to_string());
            }
        }
        f.sched_opts = Some("reorder,ldshoist,limit=1000,wmmawar=32,msbtie".into());
        f.kd.push(("sched_xdl_nostall".into(), 1));
        f.kd.push(("wmma_reuse".into(), 2));
    }
    f
}
