//! The gfx1250 DELAYED hyper-connection seam (`mega`, `hc = 4`; the dataflow of aiter's HIP `mega_mhc`, docs/g1250-moe-mhc.md section 4.4): ONE pass over `h_in`, ONE cross-CTA exchange.
//!
//! The coefficients of the post-mix (`post`, `comb`) and the collapse (`pre`) are INPUTS (they come from the previous layer's seam), so nothing waits for the projection of the current row:
//! 1. per 16-token tile and column slice, wave `w` streams the column chunks `w, w + 8, ..` (`mega_main_stage`): `h_out = comb^T h_in + post sub` (f32 FMAs, bf16), the collapse `x = sum_j pre[j] h_out[j]`
//!    (bf16, staged in the LDS tile `XB`), the sums of squares of `h_out` and of `x` (VALU), and the 24 projections of `h_out` onto `hc_fn` (WMMA `bf16 16x16x32`, the prepacked hi / lo `fn`, B operand from
//!    a private LDS slot written in the same pass). `h_in` / `sub` are read ONCE with 64 / 128-byte row runs per instruction (lane = row x 8-column vector); `h_out` leaves the same way.
//! 2. `mega_reduce_stage`: the 8 waves' partial sums through `RED` into the `[16, 32]` f32 tile `TOT` / `TOTP` (slots 0 .. 23 the projections, 24 `sum h_out^2`, 25 `sum x^2`); the split form adds the
//!    CTAs' partials through the workspace (`g1250_mhc::mhc_wmma_sync_stage`, ONE exchange).
//! 3. `mega_gates_stage`: `inv = rsqrt(sumsq / 4D + rms_eps)`, `next_pre = sigmoid + pre_eps`, `post_out = post_mult sigmoid`, `comb_out` = row softmax + `sinkhorn_eps`, then `sinkhorn_repeat - 1` x (column,
//!    row) normalisations, all in DPP (no `ds_permute`); the tokens of a tile are shared between the splits (`token % split == split_id` stores).
//! 4. `mega_norm_stage`: `norm = bf16(x * rsqrt(sum x^2 / D + norm_eps) * gamma)` from the staged collapse, rows of 512-byte runs, optionally with the MXFP8 quantization (group32 E8M0, `RoundUp`).

use amdgpu_dsl::{CachePolicy, CmpPred, CmpTy, DType, Dpp, DppAluOp, DppCtrl, Ext, FnBuilder, MemTy, Op, Opnd, TdmCpol, TensorTile, ValueId, WmmaKind};
use amdgpu_tile::prims::bf16x8_to_f32;
use amdgpu_tile::shared::{Shared, SlotIdx};
use amdgpu_tile::{ev, mx};

use crate::g1250_mhc::{contract, f32_of, fsel, sel_i32, wm_sv, WmmaCfg, WmmaCtx, WM_TOTP_BYTES, WM_TOT_BYTES};
use crate::g1250_rows::{pack_bf16x8, OOB};
use crate::stage::{Prim, StageInst};
use crate::weave::Units;

/// Chunks of inputs a wave keeps in flight in the rolled column loop (loads issued `MG_DEPTH` chunks ahead).
pub const MG_DEPTH: usize = 1;
/// Sinkhorn repeats of the vendor kernel (the stream variants are specialised for 20).
pub const MG_SINKHORN_REPEAT: usize = 20;
/// Bytes of one `(wave, token)` row of the exchange tile `RED`: 40 f32 (0 .. 15 projections 0 .. 15, 16 .. 23 hi of 16 .. 23, 24 / 25 the sums of squares, 32 .. 39 lo of 16 .. 23).
pub const MG_RED_ROW: i32 = 160;
/// Bytes of `RED`: 8 waves x 16 tokens x 160.
pub const MG_RED_BYTES: i64 = 8 * 16 * MG_RED_ROW as i64;
/// The LDS budget of a kernel of this family (a little under the 320 KiB of the workgroup: the verifier's own margin).
pub const MG_LDS_LIMIT: i64 = 326_000;

/// Shape of one delayed-seam kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MegaCfg {
    /// stream width `D`
    pub d: u32,
    /// column splits (CTAs) of a 16-token tile: 1, 2, 4, 8, 16, 32
    pub split: u32,
    /// the fused MXFP8 quantization of the normalised collapse
    pub quant: bool,
    /// the aiter pre-shuffled E8M0 scale layout (with `quant`)
    pub preshuf: bool,
    /// `_v256` (opt-in): the low-register form of the column loop. The shipped form keeps all 96 VGPRs of `fn` fragments, the unpacked `h_in` / `sub` arrays and the `h_out` rows of a chunk live at once (400 VGPRs at D = 5120, 336 in
    /// the split forms: 2 waves per SIMD and hundreds of `s_set_vgpr_msb`); this one accumulates the mix per input stream, folds each output row into the collapse and the sum of squares the moment it is packed, and loads the `fn`
    /// fragments group by group as the output streams retire (stream `j` frees its 16 accumulator VGPRs, the group of `j` takes 24): at most 256 VGPRs, no VGPR bank switch. The sums of squares are accumulated in another (row-major) order: equal within f32 rounding, not bit-identical to the shipped kernel
    pub lo: bool,
}

impl MegaCfg {
    /// Columns per stream of one CTA.
    pub fn hp(&self) -> u32 {
        self.d / self.split
    }
    /// Columns of one chunk (a wave's unit of work): 32 (64-byte row runs per 4 lanes; 64 columns would need more VGPRs than the 8-wave CTA has: 592 at D = 5120).
    pub fn kc(&self) -> u32 {
        32
    }
    /// Lanes of one row of the elementwise pass (8 columns each).
    pub fn lr(&self) -> u32 {
        self.kc() / 8
    }
    /// Rows per pass of the 32 lanes.
    pub fn rpp(&self) -> u32 {
        32 / self.lr()
    }
    /// Passes over the 16 rows.
    pub fn passes(&self) -> usize {
        (16 / self.rpp()) as usize
    }
    /// Chunks of one CTA.
    pub fn nchunks(&self) -> u32 {
        self.hp() / self.kc()
    }
    /// Consecutive chunks a wave processes before it moves on (4: its `h_out` / `h_in` runs of 4 x 64 bytes of a row form full 256-byte lines in one burst; split forms keep 1).
    pub fn grp(&self) -> u32 {
        if self.split == 1 && self.nchunks() % 32 == 0 {
            4
        } else {
            1
        }
    }
    /// Chunks of the busiest wave.
    pub fn iters(&self) -> usize {
        (self.nchunks() as usize).div_ceil(8)
    }
    /// Bytes of one row of a wave's LDS slot (`kc` columns + a 16-byte pad).
    pub fn pitch(&self) -> i64 {
        2 * (self.kc() as i64 + 8)
    }
    /// Bytes of one wave's slot: 4 streams x 16 rows.
    pub fn slot_bytes(&self) -> i64 {
        4 * 16 * self.pitch()
    }
    /// Bytes of one row of the staged collapse `XB`.
    pub fn xb_stride(&self) -> i64 {
        2 * self.hp() as i64 + 16
    }
    pub fn xb_bytes(&self) -> i64 {
        16 * self.xb_stride()
    }
    /// Bytes of the prepacked `fn` (aiter `mega_mhc_shuffle_fn`: `[D / 32, 4, 3, 4, 16, 8]` bf16).
    pub fn fn_bytes(&self) -> i64 {
        384 * self.d as i64
    }
    /// Bytes of one wave's input ring slot: 4 streams + the sublayer, 16 rows each, 80-byte rows (64 data + 16 pad).
    pub fn in_bytes(&self) -> i64 {
        5 * 16 * 80
    }
    /// Bytes of the LDS segment with `slots` input slots per wave: the input slots and the WMMA operand slot per wave, the staged collapse, the totals (the exchange tile `RED` overlays the operand slots).
    fn lds_with(&self, slots: i64) -> i64 {
        8 * (slots * self.in_bytes() + self.slot_bytes()) + self.xb_bytes() + WM_TOT_BYTES + if self.split > 1 { WM_TOTP_BYTES } else { 0 }
    }
    /// Input slots per wave: 2 (the loads run two chunks ahead), or ONE when two do not fit the LDS (`D = 7168` at `split = 1`: the 229 KB staged collapse leaves room for one slot: each chunk's loads are issued once the
    /// previous chunk's slot has been read into registers, one chunk ahead of its use). Every configuration of the two-slot kernels keeps its two slots.
    pub fn ring_slots(&self) -> u32 {
        if self.lds_with(2) <= MG_LDS_LIMIT {
            2
        } else {
            1
        }
    }
    /// Bytes of the LDS segment (see [`MegaCfg::ring_slots`]).
    pub fn lds_bytes(&self) -> i64 {
        self.lds_with(self.ring_slots() as i64)
    }
    pub fn nslab(&self) -> u32 {
        if self.split > 1 {
            2
        } else {
            1
        }
    }
    pub fn valid(&self) -> bool {
        [1, 2, 4, 8, 16, 32].contains(&self.split) && self.d % 256 == 0 && (256..=16384).contains(&self.d) && self.d % (32 * self.split) == 0 && (!self.preshuf || self.quant) && (!self.quant || self.d % 128 == 0) && self.lds_bytes() <= MG_LDS_LIMIT && (self.iters() <= 2 || self.iters() % 2 == 0)
    }
    /// The configuration of the shared exchange stage (`mhc_wmma_sync_stage`).
    pub fn wm(&self) -> WmmaCfg {
        WmmaCfg { d: self.d, split: self.split, quant: false, preshuf: false }
    }
}

/// `hc_scale` / `hc_base` values of a lane needed by the gates, loaded ahead of the exchange: `scale[0..3]`, `base[8 + e]`, `base[e % 4]`, `base[4 + e % 4]`.
#[derive(Clone, Debug)]
pub struct MegaGateConst {
    pub vals: Vec<ValueId>,
}

/// `mega_gate_const_stage` (M): the scalar loads of the gates (their latency hides behind the main loop).
pub fn mega_gate_const_stage(b: &mut FnBuilder, cx: &WmmaCtx, r_sc: ValueId, r_bs: ValueId) -> (StageInst<'static>, MegaGateConst) {
    let cx = *cx;
    let mut u = Units::new();
    let (_, vals) = u.capture(b, "mgconst", |b| {
        let e = cx.tok;
        let e3 = b.bind_i32(ev(e) & 3);
        let sc: Vec<ValueId> = (0..3i32).map(|k| b.buffer_load_f32(r_sc, 4 * k, 0i32, 0)).collect();
        let bo_m = b.bind_i32((ev(e) + 8) * 4);
        let bo_p = b.bind_i32(ev(e3) * 4);
        let bo_q = b.bind_i32(ev(e3) * 4 + 16);
        let bm = b.buffer_load_f32(r_bs, bo_m, 0i32, 0);
        let bp = b.buffer_load_f32(r_bs, bo_p, 0i32, 0);
        let bq = b.buffer_load_f32(r_bs, bo_q, 0i32, 0);
        vec![sc[0], sc[1], sc[2], bm, bp, bq]
    });
    let sv = wm_sv("mega_gate_const", vals.clone(), 32);
    (StageInst::new("move.mega_gate_const_g1250", Prim::M, "mega.gate_const", contract(Vec::new(), Vec::new()), u).handover(move |_b| (vec![sv.clone()], Vec::new())), MegaGateConst { vals })
}

/// The per-row coefficients of the lane's rows, loaded once: per pass `p` the frags `[post, comb row 0 .. 3, pre]` (one `b128` each).
#[derive(Clone, Debug)]
pub struct MegaCoef {
    pub frags: Vec<ValueId>,
}

/// `mega_coef_stage` (M): `post_mix [T, 4]`, `comb_mix [T, 4, 4]` (`[h][j]`), `pre_mix [T, 4]` f32 of the lane's rows (row `16 tile + lane / lr + rpp p`); rows past `T` read zero.
pub fn mega_coef_stage(b: &mut FnBuilder, cx: &WmmaCtx, cfg: &MegaCfg, r_post: ValueId, r_comb: ValueId, r_pre: ValueId) -> (StageInst<'static>, MegaCoef) {
    mega_coef_stage_kc(b, cx, cfg, cfg.kc(), r_post, r_comb, r_pre)
}

/// [`mega_coef_stage`] with an explicit column chunk width `kc` (`32` or `64`).
pub fn mega_coef_stage_kc(b: &mut FnBuilder, cx: &WmmaCtx, cfg: &MegaCfg, kc: u32, r_post: ValueId, r_comb: ValueId, r_pre: ValueId) -> (StageInst<'static>, MegaCoef) {
    let (cx, _cfg) = (*cx, *cfg);
    let lr = kc / 8;
    let rpp = 32 / lr;
    let passes = (16 / rpp) as u32;
    let mut u = Units::new();
    let (_, frags) = u.capture(b, "mgcoef", |b| {
        let lrl = lr.trailing_zeros() as i32;
        let arow = b.bind_i32(ev(cx.lane.lane).lshr(lrl));
        let row0 = b.bind_i32(ev(cx.tile) * 16 + ev(arow));
        let op = b.bind_i32(ev(row0) * 16);
        let oc = b.bind_i32(ev(row0) * 64);
        let mut v = Vec::new();
        for p in 0..passes {
            let rp = p * rpp;
            let (v1, i1) = split_off(b, op, (rp * 16) as i64);
            v.push(b.buffer_load_c(r_post, Some(v1), 0i32, i1, MemTy::B128, CachePolicy::NONE));
            for h in 0..4u32 {
                let (v2, i2) = split_off(b, oc, (rp * 64 + 16 * h) as i64);
                v.push(b.buffer_load_c(r_comb, Some(v2), 0i32, i2, MemTy::B128, CachePolicy::NONE));
            }
            v.push(b.buffer_load_c(r_pre, Some(v1), 0i32, i1, MemTy::B128, CachePolicy::NONE));
        }
        v
    });
    let sv = wm_sv("mega_coef", frags.clone(), 128);
    (StageInst::new("move.mega_coef_g1250", Prim::M, "mega.coef", contract(Vec::new(), Vec::new()), u).handover(move |_b| (vec![sv.clone()], Vec::new())), MegaCoef { frags })
}

/// The partial sums of a wave after the column loop: the WMMA accumulators (`acc0`: projections `8 half + v`, `acc1`: hi (lanes < 16) / lo (lanes >= 16) of the projections `16 + v`) and, per pass,
/// `sum h_out^2` and `sum x^2` of the lane's row (already summed over the `lr` lanes of the row).
#[derive(Clone, Debug)]
pub struct MegaAcc {
    pub acc0: ValueId,
    pub acc1: ValueId,
    /// `sq_r[p]` then `sq_x[p]`
    pub sq: Vec<ValueId>,
}

/// A constant buffer offset as (soffset, 12-bit immediate): the immediate field holds 12 bits, the rest goes through the scalar offset.
fn split_off(b: &mut FnBuilder, base: ValueId, c: i64) -> (Opnd, u32) {
    let hi = (c & !4095) as i32;
    (Opnd::Val(if hi == 0 { base } else { b.bind_i32(ev(base) + hi) }), (c & 4095) as u32)
}
/// A masked base offset: far above every tensor (`< 2^31` bytes) and every constant added to it, so the buffer range check drops the access.
const OOB_BIG: i32 = i32::MIN;

fn dpp_add(b: &mut FnBuilder, ctrl: DppCtrl, x: ValueId) -> ValueId {
    b.dpp_alu(DppAluOp::AddF32, Dpp::new(ctrl), x, x, x)
}

/// `mega_main_stage` (A + E + M): the column loop of one wave (see the module comment). `nt`: non-temporal `h_out` stores (the streaming form).
#[allow(clippy::too_many_arguments)]
pub fn mega_main_stage(b: &mut FnBuilder, cx: &WmmaCtx, cfg: &MegaCfg, coef: &MegaCoef, p_h: ValueId, p_sub: ValueId, r_ho: ValueId, r_fn: ValueId, ins: [&Shared; 2], slot: &Shared, xb: &Shared, nt: bool) -> (StageInst<'static>, MegaAcc) {
    mega_main_stage_ex(b, cx, cfg, cfg.kc(), coef, p_h, p_sub, r_ho, r_fn, Some(ins), None, slot, xb, false, nt)
}

/// [`mega_main_stage`] with optional `TH_LOAD_NT` TDM input streaming (`nt_in`).
#[allow(clippy::too_many_arguments)]
pub fn mega_main_stage_nt(b: &mut FnBuilder, cx: &WmmaCtx, cfg: &MegaCfg, coef: &MegaCoef, p_h: ValueId, p_sub: ValueId, r_ho: ValueId, r_fn: ValueId, ins: [&Shared; 2], slot: &Shared, xb: &Shared, nt_in: bool, nt_out: bool) -> (StageInst<'static>, MegaAcc) {
    mega_main_stage_ex(b, cx, cfg, cfg.kc(), coef, p_h, p_sub, r_ho, r_fn, Some(ins), None, slot, xb, nt_in, nt_out)
}

/// Direct vector `buffer_load_b128` input-streaming form (`_bf`, `grp = 1`): eliminates `16` `64 B`-row TDM ops/step, `10` `ds_load_b128`s/step,
/// `102 KiB` of `INA`/`INB` LDS, and partial-line write overhead (waves `0..7` coalesce into two contiguous `256 B` writes every step).
#[allow(clippy::too_many_arguments)]
pub fn mega_main_buf_stage(b: &mut FnBuilder, cx: &WmmaCtx, cfg: &MegaCfg, coef: &MegaCoef, r_hi: ValueId, r_sub: ValueId, r_ho: ValueId, r_fn: ValueId, slot: &Shared, xb: &Shared, nt: bool) -> (StageInst<'static>, MegaAcc) {
    mega_main_stage_ex(b, cx, cfg, cfg.kc(), coef, r_hi, r_sub, r_ho, r_fn, None, Some((r_hi, r_sub)), slot, xb, nt, nt)
}

/// [`mega_main_buf_stage`] with an explicit column chunk width `kc` (`32` or `64`) and independent input/output non-temporal streaming policies.
#[allow(clippy::too_many_arguments)]
pub fn mega_main_buf_stage_kc(
    b: &mut FnBuilder,
    cx: &WmmaCtx,
    cfg: &MegaCfg,
    kc_u: u32,
    coef: &MegaCoef,
    r_hi: ValueId,
    r_sub: ValueId,
    r_ho: ValueId,
    r_fn: ValueId,
    slot: &Shared,
    xb: &Shared,
    nt_in: bool,
    nt_out: bool,
) -> (StageInst<'static>, MegaAcc) {
    mega_main_stage_ex(b, cx, cfg, kc_u, coef, r_hi, r_sub, r_ho, r_fn, None, Some((r_hi, r_sub)), slot, xb, nt_in, nt_out)
}

#[allow(clippy::too_many_arguments)]
fn mega_main_stage_ex(
    b: &mut FnBuilder,
    cx: &WmmaCtx,
    cfg: &MegaCfg,
    kc_u: u32,
    coef: &MegaCoef,
    p_h: ValueId,
    p_sub: ValueId,
    r_ho: ValueId,
    r_fn: ValueId,
    ins_opt: Option<[&Shared; 2]>,
    buf_in: Option<(ValueId, ValueId)>,
    slot: &Shared,
    xb: &Shared,
    nt_in: bool,
    nt: bool,
) -> (StageInst<'static>, MegaAcc) {
    let (cx, cfg) = (*cx, *cfg);
    let ins = ins_opt.map(|s| [s[0].clone(), s[1].clone()]);
    let coef_frags = coef.frags.clone();
    let slot = slot.clone();
    let xb = xb.clone();
    let xb_base = xb.base as i32;
    let cache = if nt { CachePolicy::NT } else { CachePolicy::NONE };
    let ld_pol = if nt_in { CachePolicy::NT } else { CachePolicy::NONE };
    let mut u = Units::new();
    let (_, acc) = u.capture(b, "mgmain", |b| {
        let kc = kc_u as i32;
        let lr = kc / 8;
        let rpp = 32 / lr;
        let np = (16 / rpp) as usize;
        let npairs = np / 2;
        let lrl = lr.trailing_zeros() as i32;
        let (d, hp) = (cfg.d as i32, cfg.hp() as i32);
        let nch = hp / kc;
        let iters = (nch as usize).div_ceil(8);
        let pitch = 2 * (kc + 8);
        let xs = cfg.xb_stride() as i32;
        let lane = cx.lane.lane;
        let arow = b.bind_i32(ev(lane).lshr(lrl));
        let acol = b.bind_i32((ev(lane) & (lr - 1)) * 8);
        let row0 = b.bind_i32(ev(cx.tile) * 16 + ev(arow));
        let hbase = b.bind_i32(ev(row0) * (8 * d) + (ev(cx.split_id) * hp + ev(acol)) * 2);
        let sbase = b.bind_i32(ev(row0) * (2 * d) + (ev(cx.split_id) * hp + ev(acol)) * 2);
        let fbase = b.bind_i32(ev(lane) * 16 + ev(cx.split_id) * (hp / 32 * 12288));
        let xlane = b.bind_i32(ev(arow) * xs + ev(acol) * 2 + xb_base);
        let xpad = b.bind_i32(ev(arow) * xs + 2 * hp + xb_base);
        let slot_base = slot.mine(cx.wave).base();
        let sw = b.bind_i32(slot_base.clone() + ev(arow) * pitch + ev(acol) * 2);
        let bw = b.bind_i32(slot_base + ev(cx.tok) * pitch + ev(cx.half) * 16);
        // the coefficients of the lane's rows as f32: [post 0..4 | comb 4..20 (h * 4 + j) | pre 20..24]
        let cf: Vec<Vec<ValueId>> = (0..np)
            .map(|p| {
                let mut v = Vec::with_capacity(24);
                for d4 in 0..4u8 {
                    v.push(f32_of(b, coef_frags[6 * p], d4));
                }
                for h in 0..4 {
                    for d4 in 0..4u8 {
                        v.push(f32_of(b, coef_frags[6 * p + 1 + h], d4));
                    }
                }
                for d4 in 0..4u8 {
                    v.push(f32_of(b, coef_frags[6 * p + 5], d4));
                }
                v
            })
            .collect();
        // the coefficient pairs `(row of pass 2*pp, row of pass 2*pp + 1)`: [post 0..4 | comb 4..20 (h * 4 + j) | pre 20..24]
        let cpairs: Vec<Vec<ValueId>> = (0..npairs).map(|pp| (0..24).map(|i| b.pack2(cf[2 * pp][i], cf[2 * pp + 1][i])).collect()).collect();
        let mask_hi = b.c_i32(0xffff_0000u32 as i32);
        let slot_idx = SlotIdx::new(0, 0);
        let kcb = kc / 32;
        // rows of the tile that exist (the tensor data mover zero-fills the rest)
        let rows_rem = {
            let v = b.bind_i32(ev(cx.m) - ev(cx.tile) * 16);
            b.read_first_lane(v)
        };
        let rows4_rem = {
            let v = b.bind_i32((ev(cx.m) - ev(cx.tile) * 16) * 4);
            b.read_first_lane(v)
        };
        let load_in_buf = |b: &mut FnBuilder, r_hi: ValueId, r_sb: ValueId, cg: ValueId| -> Vec<Opnd> {
            let valid = b.cmp(CmpPred::Lt, CmpTy::I32, cg, nch);
            let ho = b.bind_i32(ev(hbase) + ev(cg) * (kc * 2));
            let ho = sel_i32(b, valid, ho, OOB_BIG);
            let so = b.bind_i32(ev(sbase) + ev(cg) * (kc * 2));
            let so = sel_i32(b, valid, so, OOB_BIG);
            let mut v = Vec::with_capacity(5 * np);
            for p in 0..np as i32 {
                for st in 0..5i32 {
                    let w = if st < 4 {
                        let (vo, im) = split_off(b, ho, (p * rpp * 8 * d + st * 2 * d) as i64);
                        b.buffer_load_c(r_hi, Some(vo), 0i32, im, MemTy::B128, ld_pol)
                    } else {
                        let (vo, im) = split_off(b, so, (p * rpp * 2 * d) as i64);
                        b.buffer_load_c(r_sb, Some(vo), 0i32, im, MemTy::B128, ld_pol)
                    };
                    v.push(Opnd::Val(w));
                }
            }
            v
        };
        // the `fn` fragments of the groups `j0 .. j1` (3 fragments of 8 VGPRs each) of K slice `c` of chunk `cg`
        let fn_issue_r = |b: &mut FnBuilder, cg: ValueId, c: i32, j0: u32, j1: u32| -> Vec<ValueId> {
            let valid = b.cmp(CmpPred::Lt, CmpTy::I32, cg, nch);
            let fo = b.bind_i32(ev(fbase) + ev(cg) * (kcb * 12288));
            let fo = sel_i32(b, valid, fo, OOB_BIG);
            let mut v = Vec::with_capacity(24);
            for j in j0..j1 {
                for op in 0..3u32 {
                    let (vo, im) = split_off(b, fo, (c as u32 * 12288 + (j * 3 + op) * 1024) as i64);
                    let w0 = b.buffer_load_c(r_fn, Some(vo), 0i32, im, MemTy::B128, CachePolicy::NONE);
                    let w1 = b.buffer_load_c(r_fn, Some(vo), 0i32, im + 512, MemTy::B128, CachePolicy::NONE);
                    v.push(b.frag_cat(&[Opnd::Val(w0), Opnd::Val(w1)]));
                }
            }
            v
        };
        let fn_issue = |b: &mut FnBuilder, cg: ValueId, c: i32| -> Vec<ValueId> { fn_issue_r(b, cg, c, 0, 4) };
        // one chunk: the mix, the stores, the collapse, the sums of squares, then the WMMAs of the chunk's `kc` columns
        // (`next_in` issues the next chunk's `buffer_load_b128`s AFTER `fa` so `fa` never waits behind `ld_next` in the FIFO `LOADcnt` counter!)
        let step_ex = |b: &mut FnBuilder,
                       cg: ValueId,
                       ld: &[Opnd],
                       acc0: Opnd,
                       acc1: Opnd,
                       sq: &[Opnd],
                       next_in: Option<(ValueId, ValueId, ValueId)>|
         -> (Opnd, Opnd, Vec<Opnd>, Option<Vec<Opnd>>) {
            let valid = b.cmp(CmpPred::Lt, CmpTy::I32, cg, nch);
            let ho = b.bind_i32(ev(hbase) + ev(cg) * (kc * 2));
            let ho = sel_i32(b, valid, ho, OOB_BIG);
            // (`lo`: the fragments are issued group by group while the output streams retire, below)
            let mut fa = if cfg.lo { Vec::new() } else { fn_issue(b, cg, 0) };

            let mut sqn: Vec<Opnd> = sq.to_vec();
            let mut slot_w: Vec<(ValueId, i32)> = Vec::new();
            let mut xb_w: Vec<(ValueId, ValueId)> = Vec::new();
            assert_eq!(np, 2 * npairs, "the pair form takes an even number of passes");
            let unpack = |b: &mut FnBuilder, fa: Opnd, fb: Opnd| -> [ValueId; 8] {
                let mut out = [0; 8];
                for d4 in 0..4u8 {
                    let (la, lb) = (b.frag4_lane(fa, d4), b.frag4_lane(fb, d4));
                    let (wa, wb) = (b.bitcast_i32(la), b.bitcast_i32(lb));
                    let (loa, lob) = (b.bind_i32(ev(wa) << 16), b.bind_i32(ev(wb) << 16));
                    let (hia, hib) = (b.let_(Op::AndI32(Opnd::Val(wa), Opnd::Val(mask_hi))), b.let_(Op::AndI32(Opnd::Val(wb), Opnd::Val(mask_hi))));
                    let (fl_a, fl_b, fh_a, fh_b) = (b.bitcast_f32(loa), b.bitcast_f32(lob), b.bitcast_f32(hia), b.bitcast_f32(hib));
                    out[2 * d4 as usize] = b.pack2(fl_a, fl_b);
                    out[2 * d4 as usize + 1] = b.pack2(fh_a, fh_b);
                }
                out
            };
            // a pair `(row 0, row 1)` of element dwords -> the packed bf16 dwords of each row
            let pack_rows = |b: &mut FnBuilder, t: &[ValueId; 8]| -> [ValueId; 2] {
                let mut res = [0; 2];
                for (row, r) in res.iter_mut().enumerate() {
                    let w: Vec<ValueId> = (0..4)
                        .map(|d4| {
                            let (x0, x1) = (b.frag2_lane(Opnd::Val(t[2 * d4]), row as u8), b.frag2_lane(Opnd::Val(t[2 * d4 + 1]), row as u8));
                            let (f0, f1) = (b.bitcast_f32(x0), b.bitcast_f32(x1));
                            b.cvt_pk_bf16_f32(f0, f1)
                        })
                        .collect();
                    *r = b.frag4(w[0], w[1], w[2], w[3]);
                }
                res
            };
            let keep = |b: &mut FnBuilder, new: ValueId, old: ValueId| -> ValueId {
                let mut l = [0; 2];
                for h in 0..2u8 {
                    let (n, o) = (b.frag2_lane(Opnd::Val(new), h), b.frag2_lane(Opnd::Val(old), h));
                    let (nf, of) = (b.bitcast_f32(n), b.bitcast_f32(o));
                    l[h as usize] = fsel(b, valid, nf, of);
                }
                b.pack2(l[0], l[1])
            };
            for pp in 0..npairs {
                let p0 = 2 * pp;
                let ld_p = &ld[10 * pp..10 * pp + 10];
                let cpair = &cpairs[pp];
                let (sr0, sx0) = match (sqn[pp], sqn[npairs + pp]) {
                    (Opnd::Val(a), Opnd::Val(c)) => (a, c),
                    _ => unreachable!("values"),
                };
                let (sr, mut sx, coll): (ValueId, ValueId, [ValueId; 8]) = if cfg.lo {
                    let xf = unpack(b, ld_p[4], ld_p[9]);
                    let mut vals: Vec<[ValueId; 8]> = (0..4usize)
                        .map(|j| {
                            let mut v = [0; 8];
                            for e in 0..8usize {
                                v[e] = b.pk_mul_f32(xf[e], cpair[j]);
                            }
                            v
                        })
                        .collect();
                    for h in 0..4usize {
                        let hfh = unpack(b, ld_p[h], ld_p[5 + h]);
                        for j in 0..4usize {
                            for e in 0..8usize {
                                vals[j][e] = b.pk_fma_f32(hfh[e], cpair[4 + 4 * h + j], vals[j][e]);
                            }
                        }
                    }
                    let mut sr = sr0;
                    let mut coll: [Option<ValueId>; 8] = [None; 8];
                    for j in 0..4usize {
                        let packed = pack_rows(b, &vals[j]);
                        for p in 0..2usize {
                            let (vo, im) = split_off(b, ho, ((p0 + p) as i32 * rpp * 8 * d + j as i32 * 2 * d) as i64);
                            b.buffer_store_c(r_ho, Some(vo), 0i32, im, packed[p], MemTy::B128, false, cache);
                        }
                        slot.mine(cx.wave).write(b, 0, |b| {
                            for p in 0..2usize {
                                let a = b.bind_i32(ev(sw) + (j as i32 * 16 + (p0 + p) as i32 * rpp) * pitch);
                                b.store_lds_b128(a, packed[p]);
                            }
                        });
                        let rfj = unpack(b, Opnd::Val(packed[0]), Opnd::Val(packed[1]));
                        for e in 0..8usize {
                            coll[e] = Some(match coll[e] {
                                None => b.pk_mul_f32(rfj[e], cpair[20]),
                                Some(t) => b.pk_fma_f32(rfj[e], cpair[20 + j], t),
                            });
                            sr = b.pk_fma_f32(rfj[e], rfj[e], sr);
                        }
                        if pp == 0 {
                            fa.extend(fn_issue_r(b, cg, 0, j as u32, j as u32 + 1));
                        }
                    }
                    (sr, sx0, coll.map(|c| c.expect("four output streams")))
                } else {
                    let hf: Vec<[ValueId; 8]> = (0..4).map(|h| unpack(b, ld_p[h], ld_p[5 + h])).collect();
                    let xf = unpack(b, ld_p[4], ld_p[9]);
                    let mut rf: Vec<[ValueId; 8]> = Vec::with_capacity(4);
                    for j in 0..4usize {
                        let mut vals = [0; 8];
                        for e in 0..8usize {
                            let mut t = b.pk_mul_f32(xf[e], cpair[j]);
                            for h in 0..4usize {
                                t = b.pk_fma_f32(hf[h][e], cpair[4 + 4 * h + j], t);
                            }
                            vals[e] = t;
                        }
                        let packed = pack_rows(b, &vals);
                        for p in 0..2usize {
                            let (vo, im) = split_off(b, ho, ((p0 + p) as i32 * rpp * 8 * d + j as i32 * 2 * d) as i64);
                            let vo_out = if buf_in.is_some() && cfg.split > 1 && (p0 + p) > 0 {
                                let has_rows = b.cmp(CmpPred::Gt, CmpTy::I32, rows_rem, Opnd::I32(((p0 + p) as i32) * rpp));
                                let v_val = match vo { Opnd::Val(vv) => vv, _ => unreachable!() };
                                Opnd::Val(sel_i32(b, has_rows, v_val, OOB_BIG))
                            } else {
                                vo
                            };
                            b.buffer_store_c(r_ho, Some(vo_out), 0i32, im, packed[p], MemTy::B128, false, cache);
                            slot_w.push((packed[p], (j as i32 * 16 + (p0 + p) as i32 * rpp) * pitch));
                        }
                        rf.push(unpack(b, Opnd::Val(packed[0]), Opnd::Val(packed[1])));
                    }
                    let mut sr = sr0;
                    let mut coll = [0; 8];
                    for e in 0..8usize {
                        let mut t = b.pk_mul_f32(rf[0][e], cpair[20]);
                        for j in 1..4usize {
                            t = b.pk_fma_f32(rf[j][e], cpair[20 + j], t);
                        }
                        coll[e] = t;
                        for j in 0..4usize {
                            sr = b.pk_fma_f32(rf[j][e], rf[j][e], sr);
                        }
                    }
                    (sr, sx0, coll)
                };
                let cpack = pack_rows(b, &coll);
                let yf = unpack(b, Opnd::Val(cpack[0]), Opnd::Val(cpack[1]));
                for &y in &yf {
                    sx = b.pk_fma_f32(y, y, sx);
                }
                let (sr, sx) = (keep(b, sr, sr0), keep(b, sx, sx0));
                sqn[pp] = Opnd::Val(sr);
                sqn[npairs + pp] = Opnd::Val(sx);
                for p in 0..2usize {
                    let xa = b.bind_i32(ev(xlane) + (p0 + p) as i32 * rpp * xs + ev(cg) * (kc * 2));
                    let xp = b.bind_i32(ev(xpad) + (p0 + p) as i32 * rpp * xs);
                    let xa = sel_i32(b, valid, xa, xp);
                    let xa = b.bind_i32(ev(xa).max(xb_base).min(xb_base + cfg.xb_bytes() as i32 - 16));
                    xb_w.push((cpack[p], xa));
                }
            }
            slot.mine(cx.wave).write(b, 0, |b| {
                for (f, off) in &slot_w {
                    let a = b.bind_i32(ev(sw) + *off);
                    b.store_lds_b128(a, *f);
                }
            });
            xb.at(&slot_idx).write(b, |b| {
                for (f, a) in &xb_w {
                    b.store_lds_b128(*a, *f);
                }
            });
            b.wait_lds(0);
            let (mut a0, mut a1) = (acc0, acc1);
            let mut ld_nxt = None;
            if cfg.lo {
                for c in 0..kcb {
                    if c > 0 {
                        fa = fn_issue(b, cg, c);
                    }
                    if c == kcb - 1 {
                        ld_nxt = next_in.map(|(r_hi, r_sb, cg_next)| load_in_buf(b, r_hi, r_sb, cg_next));
                    }
                    let rd = |b: &mut FnBuilder, j: i32| -> ValueId {
                        slot.mine(cx.wave).read_back(b, 0, |b| {
                            let a = b.bind_i32(ev(bw) + j * 16 * pitch + c * 64);
                            let a2 = b.bind_i32(ev(a) + 32);
                            let lo = b.load_lds(a, MemTy::B128);
                            let hi = b.load_lds(a2, MemTy::B128);
                            b.frag_cat(&[Opnd::Val(lo), Opnd::Val(hi)])
                        })
                    };
                    let mut cur = rd(b, 0);
                    for j in 0..4usize {
                        let nxt = (j < 3).then(|| rd(b, j as i32 + 1));
                        let t0 = b.wmma(WmmaKind::Bf16_16x16x32, fa[3 * j], cur, Some(a0));
                        a0 = Opnd::Val(b.wmma(WmmaKind::Bf16_16x16x32, fa[3 * j + 1], cur, Some(Opnd::Val(t0))));
                        a1 = Opnd::Val(b.wmma(WmmaKind::Bf16_16x16x32, fa[3 * j + 2], cur, Some(a1)));
                        if let Some(n) = nxt {
                            cur = n;
                        }
                    }
                }
                b.wait_lds(0);
                return (a0, a1, sqn, ld_nxt);
            }
            for c in 0..kcb {
                if c > 0 {
                    fa = fn_issue(b, cg, c);
                }
                if c == kcb - 1 {
                    ld_nxt = next_in.map(|(r_hi, r_sb, cg_next)| load_in_buf(b, r_hi, r_sb, cg_next));
                }
                let bs: Vec<ValueId> = slot.mine(cx.wave).read_back(b, 0, |b| {
                    let mut v = Vec::with_capacity(4);
                    for j in 0..4i32 {
                        let a = b.bind_i32(ev(bw) + j * 16 * pitch + c * 64);
                        let a2 = b.bind_i32(ev(a) + 32);
                        let lo = b.load_lds(a, MemTy::B128);
                        let hi = b.load_lds(a2, MemTy::B128);
                        v.push(b.frag_cat(&[Opnd::Val(lo), Opnd::Val(hi)]));
                    }
                    b.wait_lds(0);
                    v
                });
                for j in 0..4usize {
                    let t0 = b.wmma(WmmaKind::Bf16_16x16x32, fa[3 * j], bs[j], Some(a0));
                    a0 = Opnd::Val(b.wmma(WmmaKind::Bf16_16x16x32, fa[3 * j + 1], bs[j], Some(Opnd::Val(t0))));
                    a1 = Opnd::Val(b.wmma(WmmaKind::Bf16_16x16x32, fa[3 * j + 2], bs[j], Some(a1)));
                }
            }
            (a0, a1, sqn, ld_nxt)
        };
        let step = |b: &mut FnBuilder, cg: ValueId, ld: &[Opnd], acc0: Opnd, acc1: Opnd, sq: &[Opnd]| -> (Opnd, Opnd, Vec<Opnd>) {
            let (a0, a1, sqn, _) = step_ex(b, cg, ld, acc0, acc1, sq, None);
            (a0, a1, sqn)
        };
        let zero = b.c_f32(0.0);
        let zacc = b.frag_cat(&[Opnd::I32(0); 8]);
        let grp = if buf_in.is_some() {
            if cfg.split == 1 && (nch % 16 == 0) { 2 } else { 1 }
        } else {
            cfg.grp() as i32
        };
        let gsh = grp.trailing_zeros() as i32;
        // chunk of iteration `it` of this wave: `grp` consecutive chunks per wave, the waves interleaved by groups
        let cg_of = |b: &mut FnBuilder, it: ValueId| -> ValueId {
            if grp == 1 {
                b.bind_i32(ev(cx.wave) + ev(it) * 8)
            } else {
                b.bind_i32(ev(cx.wave) * grp + (ev(it).lshr(gsh)) * (8 * grp) + (ev(it) & (grp - 1)))
            }
        };
        let cg_const = |b: &mut FnBuilder, i: i32| -> ValueId {
            let c = b.c_i32(i);
            cg_of(b, c)
        };
        let zp = b.frag2_dup(zero);
        let (acc0, acc1, sq): (ValueId, ValueId, Vec<ValueId>) = if let Some((r_hi, r_sb)) = buf_in {
            let v = |o: Opnd| match o {
                Opnd::Val(v) => v,
                _ => unreachable!("a value"),
            };
            let c0 = cg_const(b, 0);
            if iters <= 1 {
                let has_hi4 = b.cmp(CmpPred::Gt, CmpTy::I32, rows_rem, Opnd::I32(4));
                let has_hi8 = b.cmp(CmpPred::Gt, CmpTy::I32, rows_rem, Opnd::I32(8));
                let sq0 = vec![Opnd::Val(zp); 2 * npairs];
                if cfg.split > 1 && np == 4 && !cfg.lo {
                    // `S` (`T <= 8`, `split = 32`, `iters == 1`): guard `p = 1` (`rows 4..7`) and `p = 2, 3` (`rows 8..15`) HBM loads!
                    let z4 = b.frag_cat(&[Opnd::I32(0); 4]);
                    let v_vars = b.declare_vars(&vec![(DType::Frag4, Opnd::Val(z4)); 20]);
                    let valid = b.cmp(CmpPred::Lt, CmpTy::I32, c0, nch);
                    let ho_raw = b.bind_i32(ev(hbase) + ev(c0) * (kc * 2));
                    let so_raw = b.bind_i32(ev(sbase) + ev(c0) * (kc * 2));
                    let ho0 = sel_i32(b, valid, ho_raw, OOB_BIG);
                    let so0 = sel_i32(b, valid, so_raw, OOB_BIG);
                    for st in 0..5i32 {
                        let w = if st < 4 {
                            let (vo, im) = split_off(b, ho0, (st * 2 * d) as i64);
                            b.buffer_load_c(r_hi, Some(vo), 0i32, im, MemTy::B128, ld_pol)
                        } else {
                            let (vo, im) = split_off(b, so0, 0);
                            b.buffer_load_c(r_sb, Some(vo), 0i32, im, MemTy::B128, ld_pol)
                        };
                        b.set_var(v_vars[st as usize], Opnd::Val(w));
                    }
                    b.begin_if(has_hi4);
                    for st in 0..5i32 {
                        let w = if st < 4 {
                            let (vo, im) = split_off(b, ho0, (rpp * 8 * d + st * 2 * d) as i64);
                            b.buffer_load_c(r_hi, Some(vo), 0i32, im, MemTy::B128, ld_pol)
                        } else {
                            let (vo, im) = split_off(b, so0, (rpp * 2 * d) as i64);
                            b.buffer_load_c(r_sb, Some(vo), 0i32, im, MemTy::B128, ld_pol)
                        };
                        b.set_var(v_vars[(5 + st) as usize], Opnd::Val(w));
                    }
                    b.end_if();
                    b.begin_if(has_hi8);
                    for p in 2..4i32 {
                        for st in 0..5i32 {
                            let w = if st < 4 {
                                let (vo, im) = split_off(b, ho0, (p * rpp * 8 * d + st * 2 * d) as i64);
                                b.buffer_load_c(r_hi, Some(vo), 0i32, im, MemTy::B128, ld_pol)
                            } else {
                                let (vo, im) = split_off(b, so0, (p * rpp * 2 * d) as i64);
                                b.buffer_load_c(r_sb, Some(vo), 0i32, im, MemTy::B128, ld_pol)
                            };
                            b.set_var(v_vars[(p * 5 + st) as usize], Opnd::Val(w));
                        }
                    }
                    b.end_if();
                    let ld_fast: Vec<Opnd> = (0..20).map(|k| Opnd::Val(b.let_(Op::FragCat { parts: vec![Opnd::Var(v_vars[k])], dwords: 4 }))).collect();
                    let (a0, a1, sq) = step(b, c0, &ld_fast, Opnd::Val(zacc), Opnd::Val(zacc), &sq0);
                    (v(a0), v(a1), sq.into_iter().map(v).collect())
                } else {
                    let ld0 = load_in_buf(b, r_hi, r_sb, c0);
                    let (a0, a1, sq) = step(b, c0, &ld0, Opnd::Val(zacc), Opnd::Val(zacc), &sq0);
                    (v(a0), v(a1), sq.into_iter().map(v).collect())
                }
            } else {
                let ld0 = load_in_buf(b, r_hi, r_sb, c0);
                let ns_vars = 2 * npairs;
                let ld_base = 3 + ns_vars;
                let mut inits: Vec<(DType, Opnd)> = vec![(DType::I32, Opnd::I32(0))];
                inits.push((WmmaKind::Bf16_16x16x32.acc_ty(), Opnd::Val(zacc)));
                inits.push((WmmaKind::Bf16_16x16x32.acc_ty(), Opnd::Val(zacc)));
                inits.extend((0..ns_vars).map(|_| (DType::Frag2, Opnd::Val(zp))));
                for &x in &ld0 {
                    inits.push((DType::Frag4, x));
                }
                let vars = b.loop_(&inits, |b, vv| {
                    let done = b.let_(Op::CmpGeI32(Opnd::Var(vv[0]), Opnd::I32((iters - 1) as i32)));
                    b.break_if(done);
                    b.assume_trusted(Opnd::Var(vv[0]), Ext::c(0), Ext::c((iters - 1) as i64), "the chunk counter runs 0 .. iters - 2 inside the prefetched loop");
                    let it = b.let_(Op::AddI32(Opnd::Var(vv[0]), Opnd::I32(0)));
                    let it_next = b.let_(Op::AddI32(Opnd::Val(it), Opnd::I32(1)));
                    let cg = cg_of(b, it);
                    let cg_next = cg_of(b, it_next);
                    let ld_cur: Vec<Opnd> = (0..5 * np).map(|k| Opnd::Val(b.let_(Op::FragCat { parts: vec![Opnd::Var(vv[ld_base + k])], dwords: 4 }))).collect();
                    let a0 = Opnd::Var(vv[1]);
                    let a1 = Opnd::Var(vv[2]);
                    let sq_in: Vec<Opnd> = (0..ns_vars).map(|k| Opnd::Val(b.let_(Op::FragCat { parts: vec![Opnd::Var(vv[3 + k])], dwords: 2 }))).collect();
                    let (n0, n1, ns, ld_next) = step_ex(b, cg, &ld_cur, a0, a1, &sq_in, Some((r_hi, r_sb, cg_next)));
                    let ld_next = ld_next.expect("prefetched next chunk");
                    b.set_var(vv[1], n0);
                    b.set_var(vv[2], n1);
                    for (k, o) in ns.into_iter().enumerate() {
                        b.set_var(vv[3 + k], o);
                    }
                    for (k, o) in ld_next.into_iter().enumerate() {
                        b.set_var(vv[ld_base + k], o);
                    }
                    b.set_var(vv[0], Opnd::Val(it_next));
                    vv.to_vec()
                });
                let c_last = cg_const(b, (iters - 1) as i32);
                let ld_last: Vec<Opnd> = (0..5 * np).map(|k| Opnd::Val(b.let_(Op::FragCat { parts: vec![Opnd::Var(vars[ld_base + k])], dwords: 4 }))).collect();
                let a0 = b.let_(Op::FragCat { parts: vec![Opnd::Var(vars[1])], dwords: 8 });
                let a1 = b.let_(Op::FragCat { parts: vec![Opnd::Var(vars[2])], dwords: 8 });
                let sq_in: Vec<Opnd> = (0..ns_vars).map(|k| Opnd::Val(b.let_(Op::FragCat { parts: vec![Opnd::Var(vars[3 + k])], dwords: 2 }))).collect();
                let (a0, a1, sq) = step(b, c_last, &ld_last, Opnd::Val(a0), Opnd::Val(a1), &sq_in);
                (v(a0), v(a1), sq.into_iter().map(v).collect())
            }
        } else {
            let ins = ins.as_ref().expect("TDM ring slots");
            let in_lane: Vec<ValueId> = (0..2).map(|k| b.bind_i32(ins[k].mine(cx.wave).base() + ev(arow) * 320 + ev(acol) * 2)).collect();
            let in_sub: Vec<ValueId> = (0..2).map(|k| b.bind_i32(ins[k].mine(cx.wave).base() + ev(arow) * 80 + ev(acol) * 2)).collect();
            let in_wave: Vec<ValueId> = (0..2).map(|k| b.bind_i32(ins[k].mine(cx.wave).base())).collect();
            let async_issue = |b: &mut FnBuilder, cg: ValueId, k: usize| {
                let cgc = b.bind_i32(ev(cg).min(nch - 1));
                let cols = {
                    let v = b.bind_i32(ev(cx.split_id) * hp + ev(cgc) * kc);
                    b.read_first_lane(v)
                };
                let cols_rem = {
                    let v = b.bind_i32(hp - ev(cgc) * kc);
                    b.read_first_lane(v)
                };
                ins[k].mine(cx.wave).write(b, 0, |b| {
                    for st in 0..2i32 {
                        let (base, offv, stride, rows, rem, lds_off) = if st == 0 {
                            (p_h, b.bind_i32((ev(cx.tile) * (16 * 4 * d) + ev(cols)) * 2), d, 64u16, rows4_rem, 0)
                        } else {
                            (p_sub, b.bind_i32((ev(cx.tile) * (16 * d) + ev(cols)) * 2), d, 16u16, rows_rem, 64 * 80)
                        };
                        let off = b.read_first_lane(offv);
                        let tt = TensorTile { data_size: 2, tensor_dim: [Opnd::Val(cols_rem), Opnd::Val(rem)], stride0: Opnd::I32(stride), tile: [kc as u16, rows], pad: Some((kc as u16 / 2, 4)), wg_mask: 0 };
                        let ldsv = b.bind_i32(ev(in_wave[k]) + lds_off);
                        let lds = b.read_first_lane(ldsv);
                        let (g0, g1) = b.tensor_desc_2d(&tt, Opnd::Val(base), Opnd::Val(off), Opnd::Val(lds));
                        let mut tcp = TdmCpol::default();
                        if nt_in {
                            tcp.th = 1;
                        }
                        b.tensor_load_to_lds(Opnd::Val(g0), Opnd::Val(g1), None, tcp);
                    }
                });
            };
            let read_in = |b: &mut FnBuilder, k: usize| -> Vec<Opnd> {
                let v: Vec<ValueId> = ins[k].mine(cx.wave).read_back(b, 0, |b| {
                    let mut v = Vec::with_capacity(5 * np);
                    for p in 0..np as i32 {
                        for st in 0..5i32 {
                            let a = if st < 4 { b.bind_i32(ev(in_lane[k]) + (p * rpp * 4 + st) * 80) } else { b.bind_i32(ev(in_sub[k]) + (64 + p * rpp) * 80) };
                            v.push(b.load_lds(a, MemTy::B128));
                        }
                    }
                    b.wait_lds(0);
                    v
                });
                v.into_iter().map(Opnd::Val).collect()
            };
            // the ring: slot 0 / 1 hold the chunks `i` / `i + 1`; a slot is read into registers, refilled with the chunk two ahead, then computed on
            let nslots = cfg.ring_slots() as usize;
            let c0 = cg_const(b, 0);
            async_issue(b, c0, 0);
            if iters > 1 && nslots == 2 {
                let c1 = cg_const(b, 1);
                async_issue(b, c1, 1);
            }
            let unrolled_tail = |b: &mut FnBuilder, first_it: i32, mut a0: Opnd, mut a1: Opnd, mut sq: Vec<Opnd>, it_val: Option<ValueId>| -> (Opnd, Opnd, Vec<Opnd>) {
                let n = iters as i32 - first_it;
                for u in 0..n {
                    let cg = match it_val {
                        Some(mi) => {
                            let it = b.bind_i32(ev(mi) * 2 + u);
                            cg_of(b, it)
                        }
                        None => cg_const(b, first_it + u),
                    };
                    b.wait_tensor(if nslots == 2 && u + 1 < n { 2 } else { 0 });
                    let ld = read_in(b, (u as usize) % nslots);
                    if nslots == 1 && u + 1 < n {
                        let cn = match it_val {
                            Some(mi) => {
                                let itn = b.bind_i32(ev(mi) * 2 + u + 1);
                                cg_of(b, itn)
                            }
                            None => cg_const(b, first_it + u + 1),
                        };
                        async_issue(b, cn, 0);
                    }
                    let (n0, n1, ns) = step(b, cg, &ld, a0, a1, &sq);
                    a0 = n0;
                    a1 = n1;
                    sq = ns;
                }
                (a0, a1, sq)
            };
            let v = |o: Opnd| match o {
                Opnd::Val(v) => v,
                _ => unreachable!("a value"),
            };
            if iters <= 2 {
                let (a0, a1, sq) = unrolled_tail(b, 0, Opnd::Val(zacc), Opnd::Val(zacc), vec![Opnd::Val(zp); 2], None);
                (v(a0), v(a1), sq.into_iter().map(v).collect())
            } else {
                assert!(iters % 2 == 0, "the rolled loop takes an even chunk count per wave");
                let mut inits: Vec<(DType, Opnd)> = vec![(DType::I32, Opnd::I32(0))];
                inits.push((WmmaKind::Bf16_16x16x32.acc_ty(), Opnd::Val(zacc)));
                inits.push((WmmaKind::Bf16_16x16x32.acc_ty(), Opnd::Val(zacc)));
                inits.extend((0..2).map(|_| (DType::Frag2, Opnd::Val(zp))));
                let vars = b.loop_(&inits, |b, vv| {
                    let done = b.let_(Op::CmpGeI32(Opnd::Var(vv[0]), Opnd::I32((iters / 2 - 1) as i32)));
                    b.break_if(done);
                    b.assume_trusted(Opnd::Var(vv[0]), Ext::c(0), Ext::c((iters / 2) as i64), "the macro-iteration counter starts at 0 and the loop exits when it reaches iters / 2 - 1 (the exit test just above)");
                    let mi = b.let_(Op::AddI32(Opnd::Var(vv[0]), Opnd::I32(0)));
                    let mut a0 = Opnd::Var(vv[1]);
                    let mut a1 = Opnd::Var(vv[2]);
                    let mut sq: Vec<Opnd> = (0..2).map(|k| Opnd::Val(b.let_(Op::FragCat { parts: vec![Opnd::Var(vv[3 + k])], dwords: 2 }))).collect();
                    for u in 0..2usize {
                        let it = b.bind_i32(ev(mi) * 2 + u as i32);
                        let cg = cg_of(b, it);
                        let itn = b.bind_i32(ev(it) + nslots as i32);
                        let cn = cg_of(b, itn);
                        b.wait_tensor(if nslots == 2 { 2 } else { 0 });
                        let ld = read_in(b, u % nslots);
                        async_issue(b, cn, u % nslots);
                        let (n0, n1, ns) = step(b, cg, &ld, a0, a1, &sq);
                        a0 = n0;
                        a1 = n1;
                        sq = ns;
                    }
                    b.set_var(vv[1], a0);
                    b.set_var(vv[2], a1);
                    for (k, o) in sq.into_iter().enumerate() {
                        b.set_var(vv[3 + k], o);
                    }
                    let n1c = b.let_(Op::AddI32(Opnd::Val(mi), Opnd::I32(1)));
                    b.set_var(vv[0], n1c);
                    vv.to_vec()
                });
                let a0 = b.let_(Op::FragCat { parts: vec![Opnd::Var(vars[1])], dwords: 8 });
                let a1 = b.let_(Op::FragCat { parts: vec![Opnd::Var(vars[2])], dwords: 8 });
                let sq: Vec<Opnd> = (0..2).map(|k| Opnd::Val(b.let_(Op::FragCat { parts: vec![Opnd::Var(vars[3 + k])], dwords: 2 }))).collect();
                let (a0, a1, sq) = unrolled_tail(b, iters as i32 - 2, Opnd::Val(a0), Opnd::Val(a1), sq, None);
                (v(a0), v(a1), sq.into_iter().map(v).collect())
            }
        };
        // the pairs `(row 0, row 1)` of `sum h_out^2` and `sum x^2` -> [sr0, sr1, sx0, sx1]
        let sq: Vec<ValueId> = sq
            .iter()
            .flat_map(|&pr| (0..2u8).map(move |h| (pr, h)))
            .map(|(pr, h)| {
                let l = b.frag2_lane(Opnd::Val(pr), h);
                b.bitcast_f32(l)
            })
            .collect();
        // the row sums over the `lr` lanes of each row
        let sq: Vec<ValueId> = sq
            .into_iter()
            .map(|x| {
                let s1 = dpp_add(b, DppCtrl::QuadPerm([1, 0, 3, 2]), x);
                let s2 = dpp_add(b, DppCtrl::QuadPerm([2, 3, 0, 1]), s1);
                if lr == 8 {
                    dpp_add(b, DppCtrl::RowXmask(4), s2)
                } else {
                    s2
                }
            })
            .collect();
        MegaAcc { acc0, acc1, sq }
    });
    let mut vals = vec![acc.acc0, acc.acc1];
    vals.extend(acc.sq.iter().copied());
    let sv = wm_sv("mega_acc", vals, 256);
    let live_in = vec![wm_sv("mega_coef", coef.frags.clone(), 128)];
    let inst = StageInst::new("reduce.mega_main_g1250", Prim::A, "mega.main", contract(live_in, Vec::new()), u).param("d", cfg.d).param("split", cfg.split).param("kc", kc_u).handover(move |_b| (vec![sv.clone()], Vec::new()));
    (inst, acc)
}

/// `mega_reduce_stage` (R): the accumulators and sums of squares of the 8 waves through `red`, summed per `(token, slot)` into `dst` (`[16][32]` f32: the 24 projections, `sum h_out^2` at 24, `sum x^2` at 25, zeros).
pub fn mega_reduce_stage(b: &mut FnBuilder, cx: &WmmaCtx, cfg: &MegaCfg, acc: &MegaAcc, red: &Shared, dst: &Shared) -> StageInst<'static> {
    mega_reduce_stage_kc(b, cx, cfg, cfg.kc(), acc, red, dst)
}

/// [`mega_reduce_stage`] with an explicit column chunk width `kc` (`32` or `64`).
pub fn mega_reduce_stage_kc(b: &mut FnBuilder, cx: &WmmaCtx, cfg: &MegaCfg, kc: u32, acc: &MegaAcc, red: &Shared, dst: &Shared) -> StageInst<'static> {
    let (cx, _cfg) = (*cx, *cfg);
    let acc = acc.clone();
    let (red_base, dst_base) = (red.base as i32, dst.base as i32);
    let mut vals = vec![acc.acc0, acc.acc1];
    vals.extend(acc.sq.iter().copied());
    let live_in = vec![wm_sv("mega_acc", vals, 256)];
    let mut u = Units::new();
    u.capture(b, "mgred", |b| {
        // (`RED` overlays the waves' operand slots: every wave is done with its slot before any wave writes)
        b.barrier();
        let slot = SlotIdx::new(0, 0);
        let lr = (kc / 8) as i32;
        let rpp = 32 / lr;
        let np = (16 / rpp) as usize;
        let lrl = lr.trailing_zeros() as i32;
        let arow = b.bind_i32(ev(cx.lane.lane).lshr(lrl));
        let wa = b.bind_i32(ev(cx.wave) * (16 * MG_RED_ROW) + ev(cx.tok) * MG_RED_ROW + red_base);
        let wrow = b.bind_i32(ev(cx.wave) * (16 * MG_RED_ROW) + ev(arow) * MG_RED_ROW + red_base + 96);
        red.at(&slot).write(b, |b| {
            let a0 = b.bind_i32(ev(wa) + ev(cx.half) * 32);
            let a0b = b.bind_i32(ev(a0) + 16);
            let f0 = b.frag_slice(Opnd::Val(acc.acc0), 0, 4);
            let f1 = b.frag_slice(Opnd::Val(acc.acc0), 4, 4);
            b.store_lds_b128(a0, f0);
            b.store_lds_b128(a0b, f1);
            let a1 = b.bind_i32(ev(wa) + 64 + ev(cx.half) * 64);
            let a1b = b.bind_i32(ev(a1) + 16);
            let g0 = b.frag_slice(Opnd::Val(acc.acc1), 0, 4);
            let g1 = b.frag_slice(Opnd::Val(acc.acc1), 4, 4);
            b.store_lds_b128(a1, g0);
            b.store_lds_b128(a1b, g1);
            for p in 0..np {
                let ar = b.bind_i32(ev(wrow) + p as i32 * rpp * MG_RED_ROW);
                let ax = b.bind_i32(ev(ar) + 4);
                let rb = b.bitcast_i32(acc.sq[p]);
                let xb = b.bitcast_i32(acc.sq[np + p]);
                b.store_lds(ar, rb, MemTy::B32, false);
                b.store_lds(ax, xb, MemTy::B32, false);
            }
        });
        b.wait_lds(0);
        b.barrier();
        let zero = b.c_f32(0.0);
        for k in 0..2i32 {
            let idx = b.bind_i32(ev(cx.lane.tid) + 256 * k);
            let t = b.bind_i32(ev(idx).lshr(5));
            let c = b.bind_i32(ev(idx) & 31);
            let ge16 = b.cmp(CmpPred::Ge, CmpTy::I32, c, 16);
            let lt24 = b.cmp(CmpPred::Lt, CmpTy::I32, c, 24);
            let lt26 = b.cmp(CmpPred::Lt, CmpTy::I32, c, 26);
            let c16 = b.bind_i32(ev(c) + 16);
            let ib = sel_i32(b, lt24, c16, c);
            let ib = sel_i32(b, ge16, ib, c);
            let ib = b.bind_i32(ev(ib).min(39));
            let rowa = b.bind_i32(ev(t) * MG_RED_ROW + ev(c) * 4 + red_base);
            let rowb = b.bind_i32(ev(t) * MG_RED_ROW + ev(ib) * 4 + red_base);
            let (la, lb) = red.at(&slot).read(b, |b| {
                let mut la = Vec::new();
                let mut lb = Vec::new();
                for w in 0..8i32 {
                    let aa = b.bind_i32(ev(rowa) + w * 16 * MG_RED_ROW);
                    la.push(b.load_lds(aa, MemTy::B32));
                    let ab = b.bind_i32(ev(rowb) + w * 16 * MG_RED_ROW);
                    lb.push(b.load_lds(ab, MemTy::B32));
                }
                b.wait_lds(0);
                (la, lb)
            });
            let (mut sa, mut sb): (Option<ValueId>, Option<ValueId>) = (None, None);
            for (xa, xb) in la.into_iter().zip(lb) {
                let fa = b.bitcast_f32(xa);
                let fb = b.bitcast_f32(xb);
                sa = Some(match sa {
                    None => fa,
                    Some(p) => b.add_f32(p, fa),
                });
                sb = Some(match sb {
                    None => fb,
                    Some(p) => b.add_f32(p, fb),
                });
            }
            let (sa, sb) = (sa.expect("8 waves"), sb.expect("8 waves"));
            let mid = fsel(b, ge16, sb, zero);
            let mid = fsel(b, lt24, mid, zero);
            let tot = b.add_f32(sa, mid);
            let val = fsel(b, lt26, tot, zero);
            let bits = b.bitcast_i32(val);
            let addr = b.bind_i32(ev(t) * 128 + ev(c) * 4 + dst_base);
            dst.at(&slot).write(b, |b| b.store_lds(addr, bits, MemTy::B32, false));
        }
        b.wait_lds(0);
        b.barrier();
    });
    StageInst::new("reduce.mega_exchange_g1250", Prim::R, "mega.reduce", contract(live_in, Vec::new()), u).param("tile", red.name.clone())
}

fn dpp_op(b: &mut FnBuilder, op: DppAluOp, ctrl: DppCtrl, x: ValueId) -> ValueId {
    b.dpp_alu(op, Dpp::new(ctrl), x, x, x)
}

/// `mega_gates_stage` (E): the gates of the next layer for the 16 tokens of the tile (wave `w`: tokens `2 w`, `2 w + 1`, a 16-lane row each, lane `e = 4 h + j`): `next_pre`, `post_out`, `comb_out`
/// (stored by the CTA whose split id is `token % split`). All cross-lane work is DPP.
#[allow(clippy::too_many_arguments)]
pub fn mega_gates_stage(b: &mut FnBuilder, cx: &WmmaCtx, cfg: &MegaCfg, tot: &Shared, gc: &MegaGateConst, r_np: ValueId, r_po: ValueId, r_co: ValueId, rms_eps: ValueId, pre_eps: ValueId, sink_eps: ValueId, post_mult: ValueId) -> StageInst<'static> {
    mega_gates_stage_ex(b, cx, cfg, tot, gc, r_np, r_po, r_co, rms_eps, pre_eps, sink_eps, post_mult, false)
}

#[allow(clippy::too_many_arguments)]
pub fn mega_gates_stage_ex(b: &mut FnBuilder, cx: &WmmaCtx, cfg: &MegaCfg, tot: &Shared, gc: &MegaGateConst, r_np: ValueId, r_po: ValueId, r_co: ValueId, rms_eps: ValueId, pre_eps: ValueId, sink_eps: ValueId, post_mult: ValueId, skip_dead_gates: bool) -> StageInst<'static> {
    let (cx, cfg) = (*cx, *cfg);
    let tot_base = tot.base as i32;
    let gcv = gc.vals.clone();
    let mut u = Units::new();
    u.capture(b, "mggate", |b| {
        let slot = SlotIdx::new(0, 0);
        let t = b.bind_i32(ev(cx.wave) * 2 + ev(cx.half));
        let e = cx.tok;
        let e3 = b.bind_i32(ev(e) & 3);
        let trow = b.bind_i32(ev(t) * 128 + tot_base);
        let (am, ap, aq, a_s) = (b.bind_i32(ev(trow) + ev(e) * 4 + 32), b.bind_i32(ev(trow) + ev(e3) * 4), b.bind_i32(ev(trow) + ev(e3) * 4 + 16), b.bind_i32(ev(trow) + 96));
        let mut sums: [Option<ValueId>; 4] = [None; 4];
        let ld = tot.at(&slot).read(b, |b| {
            let mut v = Vec::new();
            for k in 0..cfg.nslab() as i32 {
                for a in [am, ap, aq, a_s] {
                    let o = b.bind_i32(ev(a) + k * 2048);
                    v.push(b.load_lds(o, MemTy::B32));
                }
            }
            b.wait_lds(0);
            v
        });
        let tg = b.bind_i32(ev(cx.tile) * 16 + ev(t));
        let tmod = b.bind_i32(ev(t) & (cfg.split as i32 - 1));
        let owned = b.cmp(CmpPred::Eq, CmpTy::I32, tmod, cx.split_id);
        let guard_gates = skip_dead_gates && cfg.split > 1;
        if guard_gates {
            let m_i = b.bind_i32(ev(cx.m));
            let tg_eff = sel_i32(b, owned, tg, m_i);
            let lane_ok = b.cmp(CmpPred::Lt, CmpTy::I32, tg_eff, m_i);
            let wave_ok = b.any_lane(lane_ok);
            b.begin_if(wave_ok);
        }
        for (i, x) in ld.into_iter().enumerate() {
            let f = b.bitcast_f32(x);
            sums[i % 4] = Some(match sums[i % 4] {
                None => f,
                Some(p) => b.add_f32(p, f),
            });
        }
        let [mz, pz, qz, ss] = sums.map(|s| s.expect("a slab"));
        let (sc0, sc1, sc2, bm, bp, bq) = (gcv[0], gcv[1], gcv[2], gcv[3], gcv[4], gcv[5]);
        let inv_n = b.c_f32(1.0 / (4 * cfg.d) as f32);
        let mean = b.mul_f32(ss, inv_n);
        let me = b.add_f32(mean, rms_eps);
        let inv = b.un(amdgpu_dsl::UnOp::RsqF32, me);
        let zf = |b: &mut FnBuilder, tt: ValueId, sc: ValueId, bias: ValueId| {
            let x = b.mul_f32(tt, inv);
            let x = b.mul_f32(x, sc);
            b.add_f32(x, bias)
        };
        let (zm, zp, zq) = (zf(b, mz, sc2, bm), zf(b, pz, sc0, bp), zf(b, qz, sc1, bq));
        let one = b.c_f32(1.0);
        let log2e = b.c_f32(std::f32::consts::LOG2_E);
        let neg_log2e = b.c_f32(-std::f32::consts::LOG2_E);
        let sigmoid = |b: &mut FnBuilder, x: ValueId| {
            let tt = b.mul_f32(x, neg_log2e);
            let ex = b.exp2_f32(tt);
            let dn = b.add_f32(ex, one);
            b.rcp_f32(dn)
        };
        let pre = {
            let s = sigmoid(b, zp);
            b.add_f32(s, pre_eps)
        };
        let post = {
            let s = sigmoid(b, zq);
            b.mul_f32(s, post_mult)
        };
        let quad_a = DppCtrl::QuadPerm([1, 0, 3, 2]);
        let quad_b = DppCtrl::QuadPerm([2, 3, 0, 1]);
        // the row softmax over the quad of the lane, then `+ sinkhorn_eps`
        let m1 = dpp_op(b, DppAluOp::MaxF32, quad_a, zm);
        let mx = dpp_op(b, DppAluOp::MaxF32, quad_b, m1);
        let df = b.sub_f32(zm, mx);
        let df = b.mul_f32(df, log2e);
        let ex = b.exp2_f32(df);
        let s1 = dpp_op(b, DppAluOp::AddF32, quad_a, ex);
        let s2 = dpp_op(b, DppAluOp::AddF32, quad_b, s1);
        let r = b.rcp_f32(s2);
        let mut c = b.let_(Op::FmaF32(Opnd::Val(ex), Opnd::Val(r), Opnd::Val(sink_eps)));
        let col_norm = |b: &mut FnBuilder, c: ValueId| {
            let s1 = dpp_op(b, DppAluOp::AddF32, DppCtrl::RowXmask(4), c);
            let s2 = dpp_op(b, DppAluOp::AddF32, DppCtrl::RowXmask(8), s1);
            let s = b.add_f32(s2, sink_eps);
            let r = b.rcp_f32(s);
            b.mul_f32(c, r)
        };
        c = col_norm(b, c);
        for _ in 1..MG_SINKHORN_REPEAT {
            let s1 = dpp_op(b, DppAluOp::AddF32, quad_a, c);
            let s2 = dpp_op(b, DppAluOp::AddF32, quad_b, s1);
            let s = b.add_f32(s2, sink_eps);
            let r = b.rcp_f32(s);
            c = b.mul_f32(c, r);
            c = col_norm(b, c);
        }
        let lt4 = b.cmp(CmpPred::Lt, CmpTy::I32, e, 4);
        let oc = b.bind_i32((ev(tg) * 16 + ev(e)) * 4);
        let oc = sel_i32(b, owned, oc, OOB);
        b.buffer_store_f32(r_co, oc, 0i32, 0, c);
        let op = b.bind_i32((ev(tg) * 4 + ev(e)) * 4);
        let op = sel_i32(b, owned, op, OOB);
        let op = sel_i32(b, lt4, op, OOB);
        b.buffer_store_f32(r_np, op, 0i32, 0, pre);
        b.buffer_store_f32(r_po, op, 0i32, 0, post);
        if guard_gates {
            b.end_if();
        }
    });
    StageInst::new("map.mega_gates_g1250", Prim::E, "mega.gates", contract(vec![wm_sv("mega_gate_const", gc.vals.clone(), 32)], Vec::new()), u).param("sinkhorn_repeat", MG_SINKHORN_REPEAT).param("cross_lane", "dpp")
}

/// `mega_norm_stage` (Q + M): `norm = bf16(x rstd gamma)` of the staged collapse `xb` (`rstd` from slot 25 of `tot`), rows of 8-column vectors (consecutive lanes = consecutive vectors: 512-byte runs), and with
/// `quant` the group32 E8M0 / FP8 codes of the rounded values.
#[allow(clippy::too_many_arguments)]
pub fn mega_norm_stage(b: &mut FnBuilder, cx: &WmmaCtx, cfg: &MegaCfg, xb: &Shared, tot: &Shared, r_g: ValueId, r_norm: ValueId, quant: Option<(ValueId, ValueId)>, norm_eps: ValueId) -> StageInst<'static> {
    mega_norm_stage_ex(b, cx, cfg, xb, tot, r_g, r_norm, quant, norm_eps, false)
}

/// [`mega_norm_stage`] with optional coalesced `16 B` `quant_out` + `4 B` natural `quant_scale` + streaming `r_norm` writes (`fast_out`).
#[allow(clippy::too_many_arguments)]
pub fn mega_norm_stage_ex(
    b: &mut FnBuilder,
    cx: &WmmaCtx,
    cfg: &MegaCfg,
    xb: &Shared,
    tot: &Shared,
    r_g: ValueId,
    r_norm: ValueId,
    quant: Option<(ValueId, ValueId)>,
    norm_eps: ValueId,
    fast_out: bool,
) -> StageInst<'static> {
    let (cx, cfg) = (*cx, *cfg);
    let (xb_base, tot_base) = (xb.base as i32, tot.base as i32);
    let (xb, tot) = (xb.clone(), tot.clone());
    let norm_pol = if fast_out && cfg.split == 1 { CachePolicy::NT } else { CachePolicy::NONE };
    let mut u = Units::new();
    u.capture(b, "mgnorm", |b| {
        let slot = SlotIdx::new(0, 0);
        let (d, hp) = (cfg.d as i32, cfg.hp() as i32);
        let xs = cfg.xb_stride() as i32;
        let vecs = hp / 8;
        let nvi = (vecs as usize).div_ceil(32);
        // wave `w` takes the rows `w` and `w + 8`; its 32 lanes take consecutive 8-column vectors (512-byte runs of a row per instruction)
        let inv_d = b.c_f32(1.0 / cfg.d as f32);
        let ss = tot.at(&slot).read(b, |b| {
            let mut v = Vec::new();
            for rk in 0..2i32 {
                for k in 0..cfg.nslab() as i32 {
                    let a = b.bind_i32((ev(cx.wave) + 8 * rk) * 128 + 100 + k * 2048 + tot_base);
                    v.push(b.load_lds(a, MemTy::B32));
                }
            }
            b.wait_lds(0);
            v
        });
        let ns = cfg.nslab() as usize;
        let rstd: Vec<ValueId> = (0..2)
            .map(|rk| {
                let mut s = b.bitcast_f32(ss[rk * ns]);
                for k in 1..ns {
                    let f = b.bitcast_f32(ss[rk * ns + k]);
                    s = b.add_f32(s, f);
                }
                let m = b.mul_f32(s, inv_d);
                let m = b.add_f32(m, norm_eps);
                b.un(amdgpu_dsl::UnOp::RsqF32, m)
            })
            .collect();
        let rstd_pk: Vec<ValueId> = rstd.iter().map(|&r| b.pack2(r, r)).collect();
        let lane = cx.lane.lane;
        let lane2 = b.bind_i32(ev(lane) & 1);
        let even_lane = b.cmp(CmpPred::Eq, CmpTy::I32, lane2, 0);
        let lane_even = b.bind_i32((ev(lane).lshr(1)) << 1);
        let lane4 = b.bind_i32(ev(lane) & 3);
        let l4z = b.cmp(CmpPred::Eq, CmpTy::I32, lane4, 0);
        let lane16 = b.bind_i32(ev(lane) & 15);
        let l16z = b.cmp(CmpPred::Eq, CmpTy::I32, lane16, 0);
        let lane_h16 = b.bind_i32((ev(lane).lshr(4)) << 4);
        let qmx = mx::MxDtype::Fp8E4m3;
        let gmin = b.c_f32(1e-10);
        // batches of `batch_sz` vector steps: all the gamma loads and LDS reads of a batch are issued before the first use (one wait), the stores follow
        let emit_batch = |b: &mut FnBuilder, steps: &[ValueId]| {
            let mut st = Vec::new();
            for &iv in steps {
                let v = b.bind_i32(ev(lane) + ev(iv) * 32);
                let vvalid = b.cmp(CmpPred::Lt, CmpTy::I32, v, vecs);
                let goff = b.bind_i32(ev(cx.split_id) * hp + ev(v) * 8);
                let go = b.bind_i32(ev(goff) * 2);
                let go = sel_i32(b, vvalid, go, OOB_BIG);
                let w = b.buffer_load_c(r_g, Some(Opnd::Val(go)), 0i32, 0, MemTy::B128, CachePolicy::NONE);
                let mut xs_v = Vec::new();
                for rk in 0..2i32 {
                    let r = b.bind_i32(ev(cx.wave) + 8 * rk);
                    let at = b.bind_i32(ev(r) * xs + ev(v) * 16 + xb_base);
                    let at = b.bind_i32(ev(at).max(xb_base).min(xb_base + cfg.xb_bytes() as i32 - 16));
                    xs_v.push(xb.at(&slot).read(b, |b| b.load_lds(at, MemTy::B128)));
                }
                st.push((iv, v, vvalid, goff, w, xs_v));
            }
            b.wait_lds(0);
            for (iv, v, vvalid, goff, w, xs_v) in st {
                let wf = bf16x8_to_f32(b, w);
                let wf_pk: [ValueId; 4] = std::array::from_fn(|p| b.pack2(wf[2 * p], wf[2 * p + 1]));
                for rk in 0..2usize {
                    let r = b.bind_i32(ev(cx.wave) + 8 * rk as i32);
                    let tg = b.bind_i32(ev(cx.tile) * 16 + ev(r));
                    let skip_dead_rk = fast_out && cfg.split > 1;
                    if skip_dead_rk {
                        let row_ok = b.cmp(CmpPred::Lt, CmpTy::I32, tg, cx.m);
                        b.begin_if(row_ok);
                    }
                    let xf = bf16x8_to_f32(b, xs_v[rk]);
                    let mut y = [0; 8];
                    for p in 0..4usize {
                        let xp = b.pack2(xf[2 * p], xf[2 * p + 1]);
                        let tp = b.pk_mul_f32(xp, rstd_pk[rk]);
                        let yp = b.pk_mul_f32(tp, wf_pk[p]);
                        let u0 = b.frag2_lane(Opnd::Val(yp), 0);
                        let u1 = b.frag2_lane(Opnd::Val(yp), 1);
                        y[2 * p] = b.bitcast_f32(u0);
                        y[2 * p + 1] = b.bitcast_f32(u1);
                    }
                    let packed = pack_bf16x8(b, &y);
                    let nb = b.bind_i32((ev(tg) * d + ev(goff)) * 2);
                    let nb = sel_i32(b, vvalid, nb, OOB_BIG);
                    b.buffer_store_c(r_norm, Some(Opnd::Val(nb)), 0i32, 0, packed, MemTy::B128, false, norm_pol);
                    if let Some((r_q, r_qs)) = quant {
                        let amax_raw = mx::amax_tree_f32(b, &y);
                        let amax_pk = b.cvt_pk_bf16_f32(amax_raw, amax_raw);
                        let amax_hi = b.let_(Op::ShlI32(Opnd::Val(amax_pk), Opnd::I32(16)));
                        let amax = b.bitcast_f32(amax_hi);
                        let a1 = dpp_op(b, DppAluOp::MaxF32, DppCtrl::QuadPerm([1, 0, 3, 2]), amax);
                        let a2 = dpp_op(b, DppAluOp::MaxF32, DppCtrl::QuadPerm([2, 3, 0, 1]), a1);
                        let a3 = b.max_f32(a2, gmin);
                        let (fwd, e8) = mx::e8m0_from_amax(b, a3, qmx, mx::MxRoundMode::RoundUp);
                        let dw: Vec<ValueId> = (0..4u8).map(|k| b.frag4_lane(Opnd::Val(packed), k)).collect();
                        let codes = b.cvt_scale_pk8_fp8_bf16(&dw, fwd);
                        if fast_out {
                            let f0 = b.frag2_lane(Opnd::Val(codes), 0);
                            let f1 = b.frag2_lane(Opnd::Val(codes), 1);
                            let c0 = b.bitcast_i32(f0);
                            let c1 = b.bitcast_i32(f1);
                            let n0 = b.let_(Op::Dpp {
                                x: Opnd::Val(c0),
                                old: Opnd::I32(0),
                                dpp: Dpp { ctrl: DppCtrl::QuadPerm([1, 0, 3, 2]), row_mask: 0xf, bank_mask: 0xf, bound_zero: true },
                            });
                            let n1 = b.let_(Op::Dpp {
                                x: Opnd::Val(c1),
                                old: Opnd::I32(0),
                                dpp: Dpp { ctrl: DppCtrl::QuadPerm([1, 0, 3, 2]), row_mask: 0xf, bank_mask: 0xf, bound_zero: true },
                            });
                            let qpair = b.frag4(c0, c1, n0, n1);
                            let ve = b.bind_i32(ev(lane_even) + ev(iv) * 32);
                            let ve_clamped = b.bind_i32(ev(ve).min(vecs - 2));
                            let goff_e = b.bind_i32(ev(cx.split_id) * hp + ev(ve_clamped) * 8);
                            let qb = b.bind_i32(ev(tg) * d + ev(goff_e));
                            let qb = sel_i32(b, vvalid, qb, OOB_BIG);
                            let qb = sel_i32(b, even_lane, qb, OOB_BIG);
                            b.buffer_store_c(r_q, Some(Opnd::Val(qb)), 0i32, 0, qpair, MemTy::B128, false, norm_pol);
                        } else {
                            let qb = b.bind_i32(ev(tg) * d + ev(goff));
                            let qb = sel_i32(b, vvalid, qb, OOB_BIG);
                            b.buffer_store_c(r_q, Some(Opnd::Val(qb)), 0i32, 0, codes, MemTy::B64, false, CachePolicy::NONE);
                        }
                        if fast_out && !cfg.preshuf && hp % 128 == 0 {
                            let b1 = b.let_(Op::Dpp {
                                x: Opnd::Val(e8),
                                old: Opnd::I32(0),
                                dpp: Dpp { ctrl: DppCtrl::RowShl(4), row_mask: 0xf, bank_mask: 0xf, bound_zero: true },
                            });
                            let b2 = b.let_(Op::Dpp {
                                x: Opnd::Val(e8),
                                old: Opnd::I32(0),
                                dpp: Dpp { ctrl: DppCtrl::RowShl(8), row_mask: 0xf, bank_mask: 0xf, bound_zero: true },
                            });
                            let b3 = b.let_(Op::Dpp {
                                x: Opnd::Val(e8),
                                old: Opnd::I32(0),
                                dpp: Dpp { ctrl: DppCtrl::RowShl(12), row_mask: 0xf, bank_mask: 0xf, bound_zero: true },
                            });
                            let p01 = b.let_(Op::PermB32(Opnd::Val(b1), Opnd::Val(e8), Opnd::I32(0x0504_0400)));
                            let p23 = b.let_(Op::PermB32(Opnd::Val(b3), Opnd::Val(b2), Opnd::I32(0x0504_0400)));
                            let e8_4 = b.let_(Op::PermB32(Opnd::Val(p23), Opnd::Val(p01), Opnd::I32(0x0504_0100)));
                            let e8_f = b.bitcast_f32(e8_4);
                            let vh = b.bind_i32((ev(lane_h16) + ev(iv) * 32).min(vecs - 16));
                            let ks4 = b.bind_i32(ev(cx.split_id) * (hp / 32) + ev(vh).lshr(2));
                            let so = mx::scale_offset(b, mx::ScaleLayout::Natural, tg, ks4, (cfg.d / 32) as u32);
                            let so = sel_i32(b, vvalid, so, OOB);
                            let so = sel_i32(b, l16z, so, OOB);
                            b.buffer_store_f32(r_qs, so, 0i32, 0, e8_f);
                        } else {
                            let ks = b.bind_i32(ev(cx.split_id) * (hp / 32) + ev(v).lshr(2));
                            let so = mx::scale_offset(b, if cfg.preshuf { mx::ScaleLayout::AiterPreshuffle } else { mx::ScaleLayout::Natural }, tg, ks, (cfg.d / 32) as u32);
                            let so = sel_i32(b, vvalid, so, OOB);
                            let so = sel_i32(b, l4z, so, OOB);
                            b.buffer_store_c(r_qs, Some(Opnd::Val(so)), 0i32, 0, e8, MemTy::U8, false, CachePolicy::NONE);
                        }
                    }
                    if skip_dead_rk {
                        b.end_if();
                    }
                }
            }
        };
        if fast_out && nvi > 4 && nvi % 4 == 0 {
            let nbatches = (nvi / 4) as i32;
            let _ = b.loop_(&[(DType::I32, Opnd::I32(0))], |b, vv| {
                let done = b.let_(Op::CmpGeI32(Opnd::Var(vv[0]), Opnd::I32(nbatches)));
                b.break_if(done);
                b.assume_trusted(Opnd::Var(vv[0]), Ext::c(0), Ext::c((nbatches - 1) as i64), "the norm batch index runs 0 .. nbatches - 1");
                let bi = b.let_(Op::AddI32(Opnd::Var(vv[0]), Opnd::I32(0)));
                let steps: Vec<ValueId> = (0..4i32).map(|k| b.bind_i32(ev(bi) * 4 + k)).collect();
                emit_batch(b, &steps);
                let bi_next = b.let_(Op::AddI32(Opnd::Val(bi), Opnd::I32(1)));
                b.set_var(vv[0], Opnd::Val(bi_next));
                vv.to_vec()
            });
        } else {
            let batch_sz: usize = if cfg.lo && !fast_out { 1 } else { 4 };
            for batch in (0..nvi).step_by(batch_sz) {
                let steps: Vec<ValueId> = (batch..(batch + batch_sz).min(nvi)).map(|i| b.c_i32(i as i32)).collect();
                emit_batch(b, &steps);
            }
        }
    });
    StageInst::new("quant.mega_norm_g1250", Prim::Q, "mega.norm", contract(Vec::new(), Vec::new()), u).param("format", if quant.is_some() { "bf16 + mxfp8" } else { "bf16" })
}
