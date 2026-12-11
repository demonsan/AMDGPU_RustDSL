//! The composable gfx1250 hyper-connection (mHC, `hc = 4`) stage library (docs/g1250-moe-mhc.md): the residual seam of a DeepSeek-V4 sublayer for ONE token per CTA (8 wave32 = 256 threads).
//!
//! `h_in [T, 4, D]` bf16 (the 4 residual streams), `sublayer_out [T, D]` bf16:
//! 1. `mhc.proj` (R, `mhc_proj_stage`): the 24 = `hc (hc + 2)` dot products of the flattened row `h_in[t, 0 .. 4 D]` with `hc_fn [24, 4 D]` (f32) and the row's sum of squares, all in the lane
//!    chunk layout of `g1250_rows` (`RowGeom::row(4 D, 8)`: a lane holds 8 consecutive elements per step, the 8 waves interleave); the f32 `hc_fn` chunks are streamed from L2 (`b128` x 2 per row
//!    and step, 4 rows per unit so a unit keeps a handful of loads in flight).
//! 2. `mhc.reduce` (R, `mhc_reduce_stage`): the wave all-reduce (DPP) of the 25 partial sums, their exchange between the 8 waves through the declared 1 KB LDS tile `DOT` (lane `k` of a wave
//!    holds quantity `k`; `gpu_protocol` checks the produce / barrier / consume) and the sum over the waves.
//! 3. `mhc.coef` (E, `mhc_coef_stage`): `z = dot * rsqrt(mean(h^2) + rms_eps) * hc_scale + hc_base`; `pre = sigmoid(z)`, `post = 2 sigmoid(z)`, `M = exp(z)` (the 4 x 4 logits) followed by
//!    `SINKHORN_ITERS` iterations of the row normalisation `M[i, j] /= sum_k M[i, k] + hc_eps` and the column normalisation `M[i, j] /= sum_k M[k, j] + hc_eps`, entirely in registers: every wave
//!    computes the same 24 coefficients (`v_readlane` of the per-lane `z`), so no second publication through LDS is needed.
//! 4. `mhc.stream_mix` (E + M, `mhc_stream_mix_stage`): `h_out[c] = sum_j M[c, j] h_in[j] + post[c] sublayer_out` (written as bf16) and `x_next = sum_c pre[c] h_out[c]` (f32, registers), streamed
//!    over the columns in `b128` chunks (`RowGeom::row(D, 8)`).
//! 5. optional `rms_sumsq_stage` / `rms_scale_stage` / `mx_quant_stage` / `mx_store_stage` of `g1250_rows` on `bf16(x_next)`: the fused pre-RMSNorm + MXFP8 quantization of the next sublayer's
//!    input, with no memory round trip of `x_next`.

use amdgpu_dsl::{CachePolicy, CmpPred, CmpTy, DType, Dpp, DppAluOp, DppCtrl, FnBuilder, MemTy, Op, Opnd, StageContract, StageScalar, StageVal, ValueId, WmmaKind};
use amdgpu_tile::prims::bf16x8_to_f32;
use amdgpu_tile::shared::{Shared, SlotIdx};
use amdgpu_tile::tileop::wave_allreduce_w;
use amdgpu_tile::{ev, Lane};

use crate::g1250_rows::{pack_bf16x8, RowCtx, RowF32, RowFrag, OOB, ROW_THREADS};
use crate::stage::{Prim, StageInst};
use crate::weave::Units;

/// Residual streams.
pub const HC: u32 = 4;
/// Mixing coefficients per token: `pre` (4), `post` (4), the 4 x 4 matrix.
pub const MIX: usize = 24;
/// Rows of `hc_fn` whose loads one projection unit keeps in flight (a divisor of 24).
pub const MHC_PROJ_GROUP: usize = 12;
/// Sinkhorn iterations (a row and a column normalisation each).
pub const SINKHORN_ITERS: usize = 20;
/// Bytes of the `DOT` exchange tile: 8 waves x 32 lanes x f32.
pub const DOT_BYTES: i64 = 8 * 32 * 4;

fn roles() -> Vec<String> {
    vec!["all".to_string()]
}

pub(crate) fn contract(live_in: Vec<StageVal>, scalars_in: Vec<StageScalar>) -> StageContract {
    StageContract { live_in, scalars_in, barrier_phase: StageContract::ANY_PHASE, roles: roles(), ..Default::default() }
}

fn sval(name: &str, values: Vec<ValueId>, bits: u32, table: Vec<i64>) -> StageVal {
    StageVal { name: name.into(), values, table, elem_bits: bits, storage: "vgpr".into(), layout: String::new() }
}

pub(crate) fn fsel(b: &mut FnBuilder, c: ValueId, x: ValueId, y: ValueId) -> ValueId {
    b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(c), a: Opnd::Val(x), b: Opnd::Val(y) })
}

pub(crate) fn f32_of(b: &mut FnBuilder, f: ValueId, d: u8) -> ValueId {
    let x = b.frag_slice(Opnd::Val(f), d, 1);
    b.bitcast_f32(x)
}

/// The 24 dot products and the sum of squares of a lane (partial over its chunks).
#[derive(Clone, Debug)]
pub struct MhcDots {
    pub dots: Vec<ValueId>,
    pub sumsq: ValueId,
    pub sv: StageVal,
}

/// `mhc_proj_stage` (R): per step of the lane's chunks the 8 `h_in` values times the 8 `hc_fn` values of each of the 24 rows (two `b128` loads per row, `r_fn` over `24 x 4 D` f32), FMA
/// chains into 24 accumulators, and the sum of squares. `h`: the loaded flattened row (`row_load_bf16_stage` on `RowGeom::row(4 D, 8)`); `d`: the stream width.
pub fn mhc_proj_stage(b: &mut FnBuilder, cx: &RowCtx, h: &RowFrag, r_fn: ValueId, d: u32) -> (StageInst<'static>, MhcDots) {
    let steps = cx.geom.steps();
    let row_bytes = 16 * d as i32; // one hc_fn row: 4 D f32
    let mut u = Units::new();
    let (_, (zero, fbase)) = u.capture(b, "proj.setup", |b| (b.c_f32(0.0), b.bind_i32(ev(cx.chunk0) * 32)));
    let mut acc = vec![zero; MIX];
    let mut sumsq = zero;
    let group = MHC_PROJ_GROUP;
    for i in 0..steps {
        // the chunk's `hc_fn` offset (a masked chunk reads whatever lies there: its `h` values are zero)
        let (_, off_i) = u.capture(b, format!("proj.off.{i}"), |b| b.bind_i32(ev(fbase) + (i as u32 * cx.geom.lane_stride() * 32) as i32));
        for g in 0..MIX / group {
            let a0: Vec<ValueId> = acc[g * group..(g + 1) * group].to_vec();
            let ss = sumsq;
            let (_, (na, nss)) = u.capture(b, format!("proj.{i}.{g}"), |b| {
                let xf = bf16x8_to_f32(b, h.frags[i]);
                let mut s = ss;
                if g == 0 {
                    for &v in &xf {
                        s = b.let_(Op::FmaF32(Opnd::Val(v), Opnd::Val(v), Opnd::Val(s)));
                    }
                }
                // all the group's `hc_fn` loads first (two `b128` per row), then the FMA chains: a load -> wait -> FMA chain per row costs one memory round trip per row (24 per step)
                let mut ws = Vec::with_capacity(group);
                for kk in 0..group {
                    let k = (g * group + kk) as i32;
                    let o = b.bind_i32(ev(off_i) + k * row_bytes);
                    let w0 = b.buffer_load_c(r_fn, Some(Opnd::Val(o)), 0i32, 0, MemTy::B128, CachePolicy::NONE);
                    let w1 = b.buffer_load_c(r_fn, Some(Opnd::Val(o)), 0i32, 16, MemTy::B128, CachePolicy::NONE);
                    ws.push((w0, w1));
                }
                let mut out = Vec::with_capacity(group);
                for (&a, &(w0, w1)) in a0.iter().zip(ws.iter()) {
                    let mut t = a;
                    for q in 0..4u8 {
                        let w = f32_of(b, w0, q);
                        t = b.let_(Op::FmaF32(Opnd::Val(xf[q as usize]), Opnd::Val(w), Opnd::Val(t)));
                    }
                    for q in 0..4u8 {
                        let w = f32_of(b, w1, q);
                        t = b.let_(Op::FmaF32(Opnd::Val(xf[4 + q as usize]), Opnd::Val(w), Opnd::Val(t)));
                    }
                    out.push(t);
                }
                (out, s)
            });
            acc[g * group..(g + 1) * group].copy_from_slice(&na);
            if g == 0 {
                sumsq = nss;
            }
        }
    }
    let mut vals = acc.clone();
    vals.push(sumsq);
    // (the partial sums of a lane: 25 values, no per-element layout: the table names the lane's wave / lane)
    let table: Vec<i64> = (0..vals.len() as i64).flat_map(|v| (0..ROW_THREADS as i64).map(move |t| t + 1000 * v)).collect();
    let sv = sval("partials", vals, 32, table);
    let inst = StageInst::new("reduce.mhc_proj_g1250", Prim::R, "mhc.proj", contract(vec![h.sv.clone()], Vec::new()), u).param("rows", MIX).param("d", d).handover({
        let sv = sv.clone();
        move |_b| (vec![sv.clone()], Vec::new())
    });
    (inst, MhcDots { dots: acc, sumsq, sv })
}

/// The reduced sums: lane `k < 25` of every wave holds quantity `k` (the 24 dots, lane 24 the sum of squares), identical in all 8 waves.
#[derive(Clone, Debug)]
pub struct MhcSums {
    pub total: ValueId,
    pub sv: StageVal,
}

/// `mhc_reduce_stage` (R): wave all-reduce of the 25 partial sums (`wave_allreduce_w`), the exchange of the 8 waves' sums through the declared LDS tile `dot` (`DOT_BYTES`; the wave stores
/// quantity `k` from lane `k`, every lane reads its column of the 8 waves back) and their sum.
pub fn mhc_reduce_stage(b: &mut FnBuilder, cx: &RowCtx, p: &MhcDots, dot: &Shared) -> (StageInst<'static>, MhcSums) {
    let mut u = Units::new();
    let (_, total) = u.capture(b, "reduce.sum", |b| {
        let mut mine = b.c_f32(0.0);
        let all: Vec<ValueId> = p.dots.iter().copied().chain(std::iter::once(p.sumsq)).collect();
        for (k, &v) in all.iter().enumerate() {
            let s = wave_allreduce_w(b, 32, DppAluOp::AddF32, v);
            let hit = b.cmp(CmpPred::Eq, CmpTy::I32, cx.lane.lane, k as i32);
            mine = fsel(b, hit, s, mine);
        }
        let slot = SlotIdx::new(0, 0);
        let me = b.bind_i32((cx.lane.wave() << 7) + (cx.lane.lane() << 2) + dot.base as i32);
        let bits = b.bitcast_i32(mine);
        dot.at(&slot).write(b, |b| b.store_lds(me, bits, MemTy::B32, false));
        b.wait_lds(0);
        b.barrier();
        let mut tot: Option<ValueId> = None;
        for w in 0..8i32 {
            let a = b.bind_i32((cx.lane.lane() << 2) + (w << 7) + dot.base as i32);
            let v = dot.at(&slot).read(b, |b| b.load_lds(a, MemTy::B32));
            b.wait_lds(0);
            let vf = b.bitcast_f32(v);
            tot = Some(match tot {
                None => vf,
                Some(t) => b.add_f32(t, vf),
            });
        }
        tot.expect("8 waves")
    });
    let table: Vec<i64> = (0..ROW_THREADS as i64).map(|t| t % 32).collect();
    let sv = sval("sums", vec![total], 32, table);
    let inst = StageInst::new("reduce.mhc_wave_exchange", Prim::R, "mhc.reduce", contract(vec![p.sv.clone()], Vec::new()), u).param("quantities", MIX + 1).param("tile", dot.name.clone()).handover({
        let sv = sv.clone();
        move |_b| (vec![sv.clone()], Vec::new())
    });
    (inst, MhcSums { total, sv })
}

// ------------------------------------------------------------------------------------------------------------------------------ the split form: partial sums through a workspace

/// Column slices (CTAs) of the split projection of a stream width `d`: one CTA = 8 waves x 256 elements of the flattened `4 D` row = 2048 elements (`D / 512` slices).
pub fn mhc_splits(d: u32) -> u32 {
    d.div_ceil(512)
}

/// `mhc_ws_store_stage` (M): the first wave of CTA `(slice, token)` stores the 25 reduced sums of its slice (24 dots + the sum of squares, [`MhcSums`]) to `ws [T, S, 25]` f32 (`r_ws`: a descriptor
/// over `T * S * 100` bytes). No atomics, no zero-init: every `(token, slice)` word is written exactly once and the `apply` kernel adds the `S` slices in a fixed order (a deterministic result).
pub fn mhc_ws_store_stage(b: &mut FnBuilder, cx: &RowCtx, s: &MhcSums, r_ws: ValueId, splits: u32, slice: ValueId) -> StageInst<'static> {
    let mut u = Units::new();
    u.capture(b, "ws.store", |b| {
        let lane_ok = b.cmp(CmpPred::Lt, CmpTy::I32, cx.lane.lane, MIX as i32 + 1);
        let w0 = b.cmp(CmpPred::Eq, CmpTy::I32, cx.lane.wave, 0);
        let w0_i = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(w0), a: Opnd::I32(1), b: Opnd::I32(0) });
        let both = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(lane_ok), a: Opnd::Val(w0_i), b: Opnd::I32(0) });
        let live = b.cmp(CmpPred::Ne, CmpTy::I32, both, 0);
        let off = b.bind_i32((ev(cx.row) * splits as i32 + ev(slice)) * (4 * (MIX as i32 + 1)) + (ev(cx.lane.lane) << 2));
        let off = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(live), a: Opnd::Val(off), b: Opnd::I32(OOB) });
        b.buffer_store_f32(r_ws, off, 0i32, 0, s.total);
    });
    StageInst::new("move.mhc_ws_store_g1250", Prim::M, "mhc.ws_store", contract(vec![s.sv.clone()], Vec::new()), u).param("splits", splits)
}

/// `mhc_ws_sums_stage` (R): the `apply` side of the split form: lane `k < 25` of every wave loads quantity `k` of the `S` slice partials of its token (`ws [T, S, 25]`) and adds them in slice order: the
/// [`MhcSums`] that `mhc_reduce_stage` would have produced from the whole row, with no read of `hc_fn`.
pub fn mhc_ws_sums_stage(b: &mut FnBuilder, cx: &RowCtx, r_ws: ValueId, splits: u32) -> (StageInst<'static>, MhcSums) {
    let mut u = Units::new();
    let (_, total) = u.capture(b, "ws.sum", |b| {
        let live = b.cmp(CmpPred::Lt, CmpTy::I32, cx.lane.lane, MIX as i32 + 1);
        let base = b.bind_i32(ev(cx.row) * (splits as i32 * 4 * (MIX as i32 + 1)) + (ev(cx.lane.lane) << 2));
        let mut vals = Vec::new();
        for sl in 0..splits as i32 {
            let o = b.bind_i32(ev(base) + sl * 4 * (MIX as i32 + 1));
            let o = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(live), a: Opnd::Val(o), b: Opnd::I32(OOB) });
            vals.push(b.buffer_load_f32(r_ws, o, 0i32, 0));
        }
        let mut tot = vals[0];
        for &v in &vals[1..] {
            tot = b.add_f32(tot, v);
        }
        tot
    });
    let table: Vec<i64> = (0..ROW_THREADS as i64).map(|t| t % 32).collect();
    let sv = sval("sums", vec![total], 32, table);
    let inst = StageInst::new("reduce.mhc_ws_sums_g1250", Prim::R, "mhc.reduce", contract(Vec::new(), Vec::new()), u).param("quantities", MIX + 1).param("splits", splits).handover({
        let sv = sv.clone();
        move |_b| (vec![sv.clone()], Vec::new())
    });
    (inst, MhcSums { total, sv })
}

/// The 24 mixing coefficients (uniform values): `M[i][j]` at `4 i + j`, `pre[c]` at `16 + c`, `post[c]` at `20 + c`.
#[derive(Clone, Debug)]
pub struct MhcCoef {
    pub vals: Vec<ValueId>,
    pub sc: StageScalar,
}

impl MhcCoef {
    pub fn m(&self, i: usize, j: usize) -> ValueId {
        self.vals[4 * i + j]
    }
    pub fn pre(&self, c: usize) -> ValueId {
        self.vals[16 + c]
    }
    pub fn post(&self, c: usize) -> ValueId {
        self.vals[20 + c]
    }
}

/// `mhc_coef_stage` (E): the normalised, scaled and biased mixes `z_l = tot_l rsqrt(tot_24 / (4 D) + rms_eps) hc_scale[group(l)] + hc_base[l]` per lane (`r_sc`: descriptor over the 3 f32 scales,
/// `r_bs` over the 24 f32 biases), the 24 values broadcast with `v_readlane`, `pre = sigmoid`, `post = 2 sigmoid`, `M = exp(z)` and `SINKHORN_ITERS` alternating row / column normalisations
/// with `hc_eps` in the denominators.
#[allow(clippy::too_many_arguments)]
pub fn mhc_coef_stage(b: &mut FnBuilder, cx: &RowCtx, s: &MhcSums, r_sc: ValueId, r_bs: ValueId, d: u32, rms_eps: ValueId, hc_eps: ValueId) -> (StageInst<'static>, MhcCoef) {
    let mut u = Units::new();
    let (_, z) = u.capture(b, "coef.z", |b| {
        let inv_n = b.c_f32(1.0 / (4 * d) as f32);
        let tb = b.bitcast_i32(s.total);
        let ss = b.read_lane(tb, MIX as u8);
        let ss = b.bitcast_f32(ss);
        let mean = b.mul_f32(ss, inv_n);
        let me = b.add_f32(mean, rms_eps);
        let inv = b.un(amdgpu_dsl::UnOp::RsqF32, me);
        // the scale index of lane l: 0 for l < 4 (pre), 1 for l < 8 (post), 2 otherwise
        let ge4 = b.cmp(CmpPred::Ge, CmpTy::I32, cx.lane.lane, 4);
        let ge8 = b.cmp(CmpPred::Ge, CmpTy::I32, cx.lane.lane, 8);
        let i1 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(ge4), a: Opnd::I32(4), b: Opnd::I32(0) });
        let so = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(ge8), a: Opnd::I32(8), b: Opnd::Val(i1) });
        let sc = b.buffer_load_f32(r_sc, so, 0i32, 0);
        let bo = b.bind_i32(ev(cx.lane.lane) << 2);
        let bias = b.buffer_load_f32(r_bs, bo, 0i32, 0);
        let t = b.mul_f32(s.total, inv);
        let t = b.mul_f32(t, sc);
        b.add_f32(t, bias)
    });
    let (_, vals) = u.capture(b, "coef.sinkhorn", |b| {
        let one = b.c_f32(1.0);
        let two = b.c_f32(2.0);
        let log2e = b.c_f32(std::f32::consts::LOG2_E);
        let neg_log2e = b.c_f32(-std::f32::consts::LOG2_E);
        let zb = b.bitcast_i32(z);
        let zk: Vec<ValueId> = (0..MIX)
            .map(|k| {
                let l = b.read_lane(zb, k as u8);
                b.bitcast_f32(l)
            })
            .collect();
        let sigmoid = |b: &mut FnBuilder, x: ValueId| {
            let t = b.mul_f32(x, neg_log2e);
            let e = b.exp2_f32(t);
            let dn = b.add_f32(e, one);
            b.rcp_f32(dn)
        };
        let pre: Vec<ValueId> = (0..4).map(|c| sigmoid(b, zk[c])).collect();
        let post: Vec<ValueId> = (0..4)
            .map(|c| {
                let s = sigmoid(b, zk[4 + c]);
                b.mul_f32(s, two)
            })
            .collect();
        let mut m: Vec<ValueId> = (0..16)
            .map(|k| {
                let t = b.mul_f32(zk[8 + k], log2e);
                b.exp2_f32(t)
            })
            .collect();
        for _ in 0..SINKHORN_ITERS {
            // rows, breadth first: the four rows' sums (a 2-level tree) and reciprocals are independent chains, issued interleaved (one row after the other stalls on every dependent instruction)
            let a: Vec<ValueId> = (0..4).map(|i| b.add_f32(m[4 * i], m[4 * i + 1])).collect();
            let c: Vec<ValueId> = (0..4).map(|i| b.add_f32(m[4 * i + 2], m[4 * i + 3])).collect();
            let c: Vec<ValueId> = (0..4).map(|i| b.add_f32(c[i], hc_eps)).collect();
            let r: Vec<ValueId> = (0..4)
                .map(|i| {
                    let sum = b.add_f32(a[i], c[i]);
                    b.rcp_f32(sum)
                })
                .collect();
            for i in 0..4 {
                for j in 0..4 {
                    m[4 * i + j] = b.mul_f32(m[4 * i + j], r[i]);
                }
            }
            // columns
            let a: Vec<ValueId> = (0..4).map(|j| b.add_f32(m[j], m[4 + j])).collect();
            let c: Vec<ValueId> = (0..4).map(|j| b.add_f32(m[8 + j], m[12 + j])).collect();
            let c: Vec<ValueId> = (0..4).map(|j| b.add_f32(c[j], hc_eps)).collect();
            let r: Vec<ValueId> = (0..4)
                .map(|j| {
                    let sum = b.add_f32(a[j], c[j]);
                    b.rcp_f32(sum)
                })
                .collect();
            for i in 0..4 {
                for j in 0..4 {
                    m[4 * i + j] = b.mul_f32(m[4 * i + j], r[j]);
                }
            }
        }
        let mut out = m;
        out.extend(pre);
        out.extend(post);
        out
    });
    let sc = StageScalar { name: "mhc_coef".into(), values: vals.clone(), owner: "row".into() };
    let inst = StageInst::new("map.mhc_coef_g1250", Prim::E, "mhc.coef", contract(vec![s.sv.clone()], Vec::new()), u).param("sinkhorn_iters", SINKHORN_ITERS).param("pre", "sigmoid").param("post", "2 sigmoid").handover({
        let sc = sc.clone();
        move |_b| (Vec::new(), vec![sc.clone()])
    });
    (inst, MhcCoef { vals, sc })
}

/// The streamed outputs of the mix: `x_next` as f32 (`RowF32`) and as packed bf16 (`RowFrag`, the input of the fused RMSNorm).
#[derive(Clone, Debug)]
pub struct MhcMix {
    pub x: RowF32,
    pub xb: RowFrag,
}

/// `mhc_stream_mix_stage` (E + M): per step of the column chunks `h_out[c] = sum_j M[c, j] h_in[j] + post[c] sublayer_out` (f32 FMAs, stored as bf16 through `r_hout`, a descriptor over `T x 4 D`
/// bf16), `x_next = sum_c pre[c] h_out[c]` (f32) and its bf16 packing. `h`: the four loaded streams `[T, 4, D]` (`col_base = c 2 D`), `sub` the sublayer output, all on `RowGeom::row(D, 8)`.
pub fn mhc_stream_mix_stage(b: &mut FnBuilder, cx: &RowCtx, h: &[RowFrag], sub: &RowFrag, coef: &MhcCoef, r_hout: ValueId, d: u32, cache: CachePolicy) -> (StageInst<'static>, MhcMix) {
    assert_eq!(h.len(), 4);
    let steps = cx.geom.steps();
    let mut u = Units::new();
    let (_, obase) = u.capture(b, "mix.setup", |b| (0..4).map(|c| cx.base(b, 8 * d as i64, 2 * d as i64 * c, 16)).collect::<Vec<ValueId>>());
    let (mut xv, mut xb) = (Vec::with_capacity(8 * steps), Vec::with_capacity(steps));
    for i in 0..steps {
        let (_, (x8, xp)) = u.capture(b, format!("mix.{i}"), |b| {
            let hf: Vec<[ValueId; 8]> = h.iter().map(|f| bf16x8_to_f32(b, f.frags[i])).collect();
            let sf = bf16x8_to_f32(b, sub.frags[i]);
            let mut x8: Vec<Option<ValueId>> = vec![None; 8];
            for c in 0..4 {
                let mut out = [0; 8];
                for q in 0..8 {
                    let mut t = b.mul_f32(sf[q], coef.post(c));
                    for j in 0..4 {
                        t = b.let_(Op::FmaF32(Opnd::Val(hf[j][q]), Opnd::Val(coef.m(c, j)), Opnd::Val(t)));
                    }
                    out[q] = t;
                    x8[q] = Some(match x8[q] {
                        None => b.mul_f32(t, coef.pre(c)),
                        Some(a) => b.let_(Op::FmaF32(Opnd::Val(t), Opnd::Val(coef.pre(c)), Opnd::Val(a))),
                    });
                }
                let f = pack_bf16x8(b, &out);
                let off = cx.step_off(b, obase[c], i, 16);
                b.buffer_store_c(r_hout, Some(Opnd::Val(off)), 0i32, 0, f, MemTy::B128, false, cache);
            }
            let x8: Vec<ValueId> = x8.into_iter().map(|v| v.expect("4 streams")).collect();
            let xp = pack_bf16x8(b, &x8);
            (x8, xp)
        });
        xv.extend(x8);
        xb.push(xp);
    }
    let sv_x = sval("x_next", xv.clone(), 32, cx.geom.table(8));
    let sv_b = sval("x_next_bf16", xb.clone(), 128, cx.geom.table(1));
    let mut live_in: Vec<StageVal> = h.iter().map(|f| f.sv.clone()).collect();
    live_in.push(sub.sv.clone());
    let inst = StageInst::new("map.mhc_stream_mix_g1250", Prim::E, "mhc.stream_mix", contract(live_in, vec![coef.sc.clone()]), u).param("hc", HC).param("d", d).handover({
        let (a, c) = (sv_x.clone(), sv_b.clone());
        move |_b| (vec![a.clone(), c.clone()], Vec::new())
    });
    (inst, MhcMix { x: RowF32 { vals: xv, sv: sv_x, cat: Vec::new() }, xb: RowFrag { frags: xb, sv: sv_b } })
}

// ------------------------------------------------------------------------------------------------------------------------------ the WMMA form: BM = 16 tokens per CTA
//
// `hc_fn [24, 4 D]` f32 is read through its prepacked bf16 hi / lo form (`fn_packed`, packed ONCE at weight-load time like a pre-shuffled GEMM weight): per (stream `j`, 32-column block `kb`) three
// `16 x 32` A operands of 1 KiB (a lane's operand is 32 contiguous bytes, see `docs/g1250-moe-mhc.md` section 4.3):
//   op 0 = hi of the projections 0 .. 15, op 1 = lo of the projections 0 .. 15, op 2 = rows 0 .. 7: hi of the projections 16 .. 23, rows 8 .. 15: lo of the projections 16 .. 23.
// `h_in` is the B operand (lane `l` = token `l % 16`, half `l / 16` holds the 16 columns `kb 32 + 16 half ..` of stream `j`: two `b128` loads straight from global memory), so the accumulators
// `D[projection, token]` are `acc0 = op0 x h + op1 x h` (projections 0 .. 15: lane `l`, element `v` = projection `8 (l / 16) + v`) and `acc1 = op2 x h` (projection 16 + v, hi in the lanes < 16, lo in
// the lanes >= 16), and `sq = h x h` (`D[m, n] = sum_k h[m, k] h[n, k]`: its diagonal is the sum of squares of the token). A and B use the same K permutation, which is free (the dot product sums over K).

/// Tokens per CTA (the WMMA N dimension).
pub const WM_BM: i32 = 16;
/// Threads of a WMMA CTA: 8 wave32.
pub const WM_THREADS: u32 = 256;
/// Tasks of one wave in flight in the projection (each = 2 `b128` of `h_in` + 6 of `fn_packed`).
pub const WM_DEPTH: usize = 3;
/// Bytes of the cross-wave exchange tile `RED`: 8 waves x 16 tokens x 48 f32 (projections 0 .. 23, the lo halves 24 .. 31 at 16 + 8 h + v, the Gram rows 32 .. 47).
pub const WM_RED_BYTES: i64 = 8 * 16 * 48 * 4;
/// Bytes of the per-CTA partial tile `TOTP` (split form): 16 tokens x 32 f32.
pub const WM_TOTP_BYTES: i64 = 16 * 32 * 4;
/// Bytes of the totals tile `TOT`: two slabs of 16 tokens x 32 f32 (the split form's two reduction groups; the single-CTA form fills slab 0).
pub const WM_TOT_BYTES: i64 = 2 * 16 * 32 * 4;
/// Bytes of the coefficient tile `COEF`: 16 tokens x 28 f32 (`M` 0 .. 15, `pre` 16 .. 19, `post` 20 .. 23, 24 .. 27 scratch).
pub const WM_COEF_BYTES: i64 = 16 * 28 * 4;
/// Bytes of the row sum-of-squares exchange tile `SQ`: 8 waves x 16 tokens.
pub const WM_SQ_BYTES: i64 = 8 * 16 * 4;
/// Bytes of the row statistic tile `RS`: 16 tokens.
pub const WM_RS_BYTES: i64 = 16 * 4;
/// Bytes of the partial-sum slot of one (tile, split) in the workspace: 16 tokens x 32 f32.
pub const WM_PART_BYTES: i64 = 16 * 32 * 4;
/// Bytes of the second partial slot (the sum of squares of `x_next`): 16 f32.
pub const WM_PART2_BYTES: i64 = 16 * 4;
/// Bytes of the arrival counters of one token tile (word 0: the projection partials, word 1: the norm statistic).
pub const WM_CTR_BYTES: i64 = 128;
/// The bound of the arrival spin (polls); a launch whose splits are not all resident gives up instead of hanging the device.
pub const WM_SPIN_MAX: i32 = 20000;

/// Shape of one WMMA mHC kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WmmaCfg {
    /// stream width `D` (a multiple of 256)
    pub d: u32,
    /// column splits of the `4 D` row over CTAs (1, 2, 4, 8, 16, 32; the CTAs of one token tile must all be resident: `tiles x split <= WGPs`)
    pub split: u32,
    /// the fused RMSNorm + MXFP8 quantization of `x_next`
    pub quant: bool,
    /// the aiter pre-shuffled E8M0 scale layout (with `quant`)
    pub preshuf: bool,
}

impl WmmaCfg {
    /// 32-column blocks per stream.
    pub fn kb_total(&self) -> u32 {
        self.d / 32
    }
    /// 32-column blocks of one CTA per stream.
    pub fn nkb(&self) -> u32 {
        self.d / 32 / self.split
    }
    /// Columns of one CTA per stream.
    pub fn dh(&self) -> u32 {
        self.d / self.split
    }
    /// Tasks (stream, block) a wave runs in the projection.
    pub fn iters1(&self) -> usize {
        (4 * self.nkb() as usize).div_ceil(8)
    }
    /// Tasks (block, all streams) a wave runs in the mix.
    pub fn iters2(&self) -> usize {
        (self.nkb() as usize).div_ceil(8)
    }
    /// Bytes of `fn_packed`: 4 streams x `D / 32` blocks x 3 operands x 1 KiB.
    pub fn fn_bytes(&self) -> i64 {
        384 * self.d as i64
    }
    /// Bytes of one row of the staged `x_next` tile `XB` (the quantized forms): `dh` bf16 + 32 bytes of padding (the padding also takes the stores of masked tasks).
    pub fn xb_stride(&self) -> i64 {
        2 * self.dh() as i64 + 32
    }
    /// Bytes of the staged `x_next` tile.
    pub fn xb_bytes(&self) -> i64 {
        16 * self.xb_stride()
    }
    /// The supported shapes.
    pub fn valid(&self) -> bool {
        [1, 2, 4, 8, 16, 32].contains(&self.split) && self.d % 256 == 0 && (256..=16384).contains(&self.d) && self.d % (32 * self.split) == 0 && (!self.preshuf || self.quant)
    }
}

/// The per-lane coordinates of a WMMA kernel (kernel glue).
#[derive(Clone, Copy, Debug)]
pub struct WmmaCtx {
    pub lane: Lane,
    /// the wave id as a scalar
    pub wave: ValueId,
    /// `lane % 16`: the token of the lane in the WMMA operands
    pub tok: ValueId,
    /// `lane / 16`
    pub half: ValueId,
    /// the token tile and the column split of the CTA
    pub tile: ValueId,
    pub split_id: ValueId,
    /// `16 tile + tok`
    pub row: ValueId,
    /// M (the kernarg row count)
    pub m: ValueId,
}

impl WmmaCtx {
    pub fn new(b: &mut FnBuilder, cfg: &WmmaCfg, m: ValueId) -> WmmaCtx {
        let lane = Lane::new_w(b, 32);
        let wave = b.read_first_lane(lane.wave);
        let bx = b.let_(Op::WorkgroupIdX);
        let (tile, split_id) = if cfg.split == 1 {
            (bx, b.c_i32(0))
        } else {
            let sh = cfg.split.trailing_zeros() as i32;
            (b.bind_i32(ev(bx).lshr(sh)), b.bind_i32(ev(bx) & (cfg.split as i32 - 1)))
        };
        let tok = b.bind_i32(ev(lane.lane) & 15);
        let half = b.bind_i32(ev(lane.lane).lshr(4));
        let row = b.bind_i32(ev(tile) * 16 + ev(tok));
        WmmaCtx { lane, wave, tok, half, tile, split_id, row, m }
    }

    /// The XCD-local form of the 2-D grid (`g1250_mega`, `_xr`): the hardware hands the linear workgroup ids `l = y SPLIT + x` out round-robin to the 8 XCDs (`l % 8`), which scatters the splits of ONE token tile
    /// (they exchange partials through `ws`) over every XCD. The remap `q = (l % 8) (N / 8) + l / 8` (`N = SPLIT tiles`, `SPLIT` a multiple of 8) walks the XCD's `N / 8` consecutive workgroups
    /// through consecutive `q` (`groups` = 8: the XCDs; the `_xr<G>` experiment forms use another modulus): tile `q / SPLIT`, split `q % SPLIT`. A bijection of the grid; the co-resident set of workgroups is unchanged.
    pub fn new_2d_xcd(b: &mut FnBuilder, m: ValueId, split: u32, tiles: ValueId, groups: u32) -> WmmaCtx {
        assert!(split.is_power_of_two() && groups.is_power_of_two() && split >= groups, "xcd remap: SPLIT and the group count powers of two, SPLIT >= groups");
        let lane = Lane::new_w(b, 32);
        let wave = b.read_first_lane(lane.wave);
        let bx = b.let_(Op::WorkgroupIdX);
        let by = b.let_(Op::WorkgroupIdY);
        let sh = split.trailing_zeros() as i32;
        let l = b.bind_i32(ev(by) * (split as i32) + ev(bx));
        let per = b.bind_i32(ev(tiles) * (split as i32 / groups as i32));
        let q = b.bind_i32((ev(l) & (groups as i32 - 1)) * ev(per) + ev(l).lshr(groups.trailing_zeros() as i32));
        let tile0 = b.bind_i32(ev(q).lshr(sh));
        // (the clamp never fires: q < N, so q / SPLIT < tiles; it is what lets the verifier prove the tile origins inside their tensors)
        let tile = b.bind_i32(ev(tile0).min(ev(tiles) - 1).max(0));
        let split_id = b.bind_i32(ev(q) & (split as i32 - 1));
        b.wg_bijection(&[tile, split_id], &[0, 1], "XCD-local raster (g1250_mega `_xr`): q = (l % 8) (N / 8) + l / 8 with l = y SPLIT + x is a bijection of the N = SPLIT tiles workgroups (tile q / SPLIT, split q % SPLIT)");
        let tok = b.bind_i32(ev(lane.lane) & 15);
        let half = b.bind_i32(ev(lane.lane).lshr(4));
        let row = b.bind_i32(ev(tile) * 16 + ev(tok));
        WmmaCtx { lane, wave, tok, half, tile, split_id, row, m }
    }

    /// The 2-D grid form (the delayed seam, `g1250_mega`): x = the column split, y = the token tile.
    pub fn new_2d(b: &mut FnBuilder, m: ValueId) -> WmmaCtx {
        let lane = Lane::new_w(b, 32);
        let wave = b.read_first_lane(lane.wave);
        let split_id = b.let_(Op::WorkgroupIdX);
        let tile = b.let_(Op::WorkgroupIdY);
        let tok = b.bind_i32(ev(lane.lane) & 15);
        let half = b.bind_i32(ev(lane.lane).lshr(4));
        let row = b.bind_i32(ev(tile) * 16 + ev(tok));
        WmmaCtx { lane, wave, tok, half, tile, split_id, row, m }
    }
}

pub(crate) fn sel_i32(b: &mut FnBuilder, c: ValueId, x: ValueId, y: impl Into<Opnd>) -> ValueId {
    b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(c), a: Opnd::Val(x), b: y.into() })
}

/// A hand-over of whole registers between WMMA stages (no per-element layout: the table only fingerprints the value order).
pub(crate) fn wm_sv(name: &str, values: Vec<ValueId>, bits: u32) -> StageVal {
    let table: Vec<i64> = (0..values.len() as i64).collect();
    sval(name, values, bits, table)
}

pub(crate) const SC1: CachePolicy = CachePolicy { sc0: false, sc1: true, nt: false };

/// The accumulators of the projection of one wave: `D[projection, token]` of `fn x h` (see the module comment).
#[derive(Clone, Copy, Debug)]
pub struct WmmaAcc {
    pub acc0: ValueId,
    pub acc1: ValueId,
    pub sq: ValueId,
}

/// `mhc_wmma_proj_stage` (A): the projection of the CTA's column slice of the 16-token tile: wave `w` runs the tasks `n = w, w + 8, ..` (`n = 4 kb + stream`) of the slice's `4 nkb`; per task two `b128` of `h_in`
/// (the B operand), six of `fn_packed` (three A operands), three WMMAs (`op0 x h`, `op1 x h` into `acc0`, `op2 x h` into `acc1`) and `h x h` into the Gram accumulator `sq`. `WM_DEPTH` tasks
/// are in flight (the loads of task `i + WM_DEPTH` are issued before the WMMAs of task `i`); a task past the slice has its offsets masked (the buffer loads return zero, its WMMAs add zero).
pub fn mhc_wmma_proj_stage(b: &mut FnBuilder, cx: &WmmaCtx, cfg: &WmmaCfg, r_h: ValueId, r_fn: ValueId) -> (StageInst<'static>, WmmaAcc) {
    let (cx, cfg) = (*cx, *cfg);
    let mut u = Units::new();
    let (_, acc) = u.capture(b, "wproj", |b| {
        let d = cfg.d as i32;
        let (nkb, kbt) = (cfg.nkb() as i32, cfg.kb_total() as i32);
        let (ntasks, iters) = (4 * nkb, cfg.iters1());
        let hoff0 = b.bind_i32(ev(cx.row) * (8 * d) + ev(cx.half) * 32 + ev(cx.split_id) * (nkb * 64));
        let foff0 = b.bind_i32(ev(cx.lane.lane) * 32);
        let issue = |b: &mut FnBuilder, i: usize| -> Vec<ValueId> {
            let n = b.bind_i32(ev(cx.wave) + 8 * i as i32);
            let valid = b.cmp(CmpPred::Lt, CmpTy::I32, n, ntasks);
            let j = b.bind_i32(ev(n) & 3);
            let kbl = b.bind_i32(ev(n).lshr(2));
            let ho = b.bind_i32(ev(hoff0) + ev(j) * (2 * d) + ev(kbl) * 64);
            let ho = sel_i32(b, valid, ho, OOB);
            let fo = b.bind_i32((ev(j) * kbt + ev(kbl) + ev(cx.split_id) * nkb) * 3072 + ev(foff0));
            let fo = sel_i32(b, valid, fo, OOB);
            let mut v = vec![b.buffer_load_c(r_h, Some(Opnd::Val(ho)), 0i32, 0, MemTy::B128, CachePolicy::NONE), b.buffer_load_c(r_h, Some(Opnd::Val(ho)), 0i32, 16, MemTy::B128, CachePolicy::NONE)];
            for op in 0..3u32 {
                v.push(b.buffer_load_c(r_fn, Some(Opnd::Val(fo)), 0i32, 1024 * op, MemTy::B128, CachePolicy::NONE));
                v.push(b.buffer_load_c(r_fn, Some(Opnd::Val(fo)), 0i32, 1024 * op + 16, MemTy::B128, CachePolicy::NONE));
            }
            v
        };
        let mut inflight: std::collections::VecDeque<Vec<ValueId>> = (0..WM_DEPTH.min(iters)).map(|i| issue(b, i)).collect();
        let (mut a0, mut a1, mut sq): (Option<ValueId>, Option<ValueId>, Option<ValueId>) = (None, None, None);
        let c = |x: Option<ValueId>| x.map(Opnd::Val);
        for i in 0..iters {
            let ld = inflight.pop_front().expect("a task in flight");
            if i + WM_DEPTH < iters {
                inflight.push_back(issue(b, i + WM_DEPTH));
            }
            let bf = b.frag_cat(&[Opnd::Val(ld[0]), Opnd::Val(ld[1])]);
            let fa: Vec<ValueId> = (0..3).map(|k| b.frag_cat(&[Opnd::Val(ld[2 + 2 * k]), Opnd::Val(ld[3 + 2 * k])])).collect();
            let t0 = b.wmma(WmmaKind::Bf16_16x16x32, fa[0], bf, c(a0));
            a0 = Some(b.wmma(WmmaKind::Bf16_16x16x32, fa[1], bf, Some(Opnd::Val(t0))));
            a1 = Some(b.wmma(WmmaKind::Bf16_16x16x32, fa[2], bf, c(a1)));
            // (the Gram operand A is a second copy of the loads: the matrix unit does not take overlapping A / B registers)
            let bf2 = b.frag_cat(&[Opnd::Val(ld[0]), Opnd::Val(ld[1])]);
            sq = Some(b.wmma(WmmaKind::Bf16_16x16x32, bf2, bf, c(sq)));
        }
        WmmaAcc { acc0: a0.expect("a task"), acc1: a1.expect("a task"), sq: sq.expect("a task") }
    });
    let sv = wm_sv("wmma_acc", vec![acc.acc0, acc.acc1, acc.sq], 256);
    let inst = StageInst::new("reduce.mhc_wmma_proj_g1250", Prim::A, "mhc.wmma_proj", contract(Vec::new(), Vec::new()), u).param("d", cfg.d).param("split", cfg.split).param("wmma", "bf16_16x16x32 hi/lo").handover(move |_b| (vec![sv.clone()], Vec::new()));
    (inst, acc)
}

/// `mhc_wmma_reduce_stage` (R): the accumulators of the 8 waves through the declared LDS tile `red` (`WM_RED_BYTES`: wave `w`, token `t`: 48 f32 = projections 0 .. 23 at 0 .. 15 and 16 + 8 h + v (hi / lo of
/// 16 .. 23), the Gram rows at 32 + m), then the sum over the waves: thread `(token = wave + 8 k, slot = lane)` writes slot `s` of the token's row of `dst` (32 f32: the 24 projections, the sum of squares at 24,
/// zeros past it).
pub fn mhc_wmma_reduce_stage(b: &mut FnBuilder, cx: &WmmaCtx, acc: &WmmaAcc, red: &Shared, dst: &Shared) -> StageInst<'static> {
    let (cx, acc) = (*cx, *acc);
    let (red_base, dst_base) = (red.base as i32, dst.base as i32);
    let mut u = Units::new();
    u.capture(b, "wred", |b| {
        let slot = SlotIdx::new(0, 0);
        let wa = b.bind_i32(ev(cx.wave) * 3072 + ev(cx.tok) * 192 + ev(cx.half) * 32 + red_base);
        red.at(&slot).write(b, |b| {
            for (a, off) in [(acc.acc0, 0i32), (acc.acc1, 64), (acc.sq, 128)] {
                for k in 0..2u8 {
                    let f = b.frag_slice(Opnd::Val(a), 4 * k, 4);
                    let addr = b.bind_i32(ev(wa) + off + 16 * k as i32);
                    b.store_lds_b128(addr, f);
                }
            }
        });
        b.wait_lds(0);
        b.barrier();
        let s = cx.lane.lane;
        let ge16 = b.cmp(CmpPred::Ge, CmpTy::I32, s, 16);
        let lt24 = b.cmp(CmpPred::Lt, CmpTy::I32, s, 24);
        let lt25 = b.cmp(CmpPred::Lt, CmpTy::I32, s, 25);
        let zero = b.c_f32(0.0);
        for k in 0..2i32 {
            let t = b.bind_i32(ev(cx.wave) + 8 * k);
            let ia = b.bind_i32(ev(t) + 32);
            let a_idx = sel_i32(b, lt24, s, ia);
            let (mut sa, mut sb): (Option<ValueId>, Option<ValueId>) = (None, None);
            let (xa, xb) = red.at(&slot).read(b, |b| {
                let mut la = Vec::new();
                let mut lb = Vec::new();
                let rowa = b.bind_i32(ev(t) * 192 + ev(a_idx) * 4 + red_base);
                let rowb = b.bind_i32(ev(t) * 192 + ev(s) * 4 + 32 + red_base);
                for w in 0..8i32 {
                    let aa = b.bind_i32(ev(rowa) + w * 3072);
                    la.push(b.load_lds(aa, MemTy::B32));
                    let ab = b.bind_i32(ev(rowb) + w * 3072);
                    lb.push(b.load_lds(ab, MemTy::B32));
                }
                b.wait_lds(0);
                (la, lb)
            });
            for (xa, xb) in xa.into_iter().zip(xb) {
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
            let val = fsel(b, lt25, tot, zero);
            let bits = b.bitcast_i32(val);
            let addr = b.bind_i32(ev(t) * 128 + ev(s) * 4 + dst_base);
            dst.at(&slot).write(b, |b| b.store_lds(addr, bits, MemTy::B32, false));
        }
        b.wait_lds(0);
        b.barrier();
    });
    StageInst::new("reduce.mhc_wmma_exchange_g1250", Prim::R, "mhc.wmma_reduce", contract(vec![wm_sv("wmma_acc", vec![acc.acc0, acc.acc1, acc.sq], 256)], Vec::new()), u).param("tile", red.name.clone())
}

/// One arrival barrier of the split form: wave 0 takes a ticket on the token tile's counter `word` (device-scope atomic, lane 0 only), the target is the end of the ticket's generation
/// (`(ticket & ~(split - 1)) + split`: the counters are never reset, a launch adds `split` to each), then polls it with atomic adds of zero (a plain load could be hoisted out of the loop) until every split of the
/// tile has arrived or `WM_SPIN_MAX` polls passed (all the splits of a tile must be resident: the launch contract; a bounded spin turns a violation into a wrong result instead of a hung device).
pub(crate) fn arrive_wait(b: &mut FnBuilder, cx: &WmmaCtx, cfg: &WmmaCfg, r_ctr: ValueId, word: i32) {
    let w0 = b.cmp(CmpPred::Eq, CmpTy::I32, cx.wave, 0);
    let split = cfg.split as i32;
    b.if_(w0, |b| {
        let lane0 = b.cmp(CmpPred::Eq, CmpTy::I32, cx.lane.lane, 0);
        let off = b.bind_i32(ev(cx.tile) * WM_CTR_BYTES as i32 + 4 * word);
        let voff = sel_i32(b, lane0, off, OOB);
        let one = b.c_i32(1);
        let ticket = b.buffer_atomic_add_ret_dev(r_ctr, voff, 0i32, 0, one);
        let ticket = b.read_first_lane(ticket);
        let target = b.bind_i32((ev(ticket) & !(split - 1)) + split);
        let zero = b.c_i32(0);
        b.loop_(&[(DType::I32, Opnd::Val(zero))], |b, vv| {
            let cur = b.buffer_atomic_add_ret_dev(r_ctr, voff, 0i32, 0, zero);
            let cur = b.read_first_lane(cur);
            let diff = b.bind_i32(ev(cur) - ev(target));
            let done = b.cmp(CmpPred::Ge, CmpTy::I32, diff, 0);
            b.break_if(done);
            let n = b.let_(Op::AddI32(Opnd::Var(vv[0]), Opnd::I32(1)));
            let over = b.cmp(CmpPred::Ge, CmpTy::I32, n, WM_SPIN_MAX);
            b.break_if(over);
            b.set_var(vv[0], n);
        });
    });
}

/// `mhc_wmma_sync_stage` (X): the split form's exchange of the per-CTA partial sums of the projection (`totp`, 16 tokens x 32 f32): the CTA's 128 `b128` vectors go to the workspace slot
/// `ws[tile][split]` (device-scope stores), release, arrival barrier (word 0), acquire, then thread `(g = tid / 128, v = tid % 128)` adds the vectors `v` of the splits `g, g + 2, ..` (device-scope loads)
/// into slab `g` of `tot` (the consumer adds the two slabs).
pub fn mhc_wmma_sync_stage(b: &mut FnBuilder, cx: &WmmaCtx, cfg: &WmmaCfg, r_ws: ValueId, r_ctr: ValueId, totp: &Shared, tot: &Shared) -> StageInst<'static> {
    mhc_wmma_sync_stage_ex(b, cx, cfg, r_ws, r_ctr, totp, tot, false)
}

pub fn mhc_wmma_sync_stage_ex(b: &mut FnBuilder, cx: &WmmaCtx, cfg: &WmmaCfg, r_ws: ValueId, r_ctr: ValueId, totp: &Shared, tot: &Shared, skip_dead_rows: bool) -> StageInst<'static> {
    let (cx, cfg) = (*cx, *cfg);
    let (totp_base, tot_base) = (totp.base as i32, tot.base as i32);
    let mut u = Units::new();
    u.capture(b, "wsync", |b| {
        let slot = SlotIdx::new(0, 0);
        let tid = cx.lane.tid;
        let t128 = b.bind_i32(ev(tid) & 127);
        let la = b.bind_i32(ev(t128) * 16 + totp_base);
        let f = totp.at(&slot).read(b, |b| {
            let f = b.load_lds(la, MemTy::B128);
            b.wait_lds(0);
            f
        });
        let lt128 = b.cmp(CmpPred::Lt, CmpTy::I32, tid, 128);
        let off = b.bind_i32((ev(cx.tile) * cfg.split as i32 + ev(cx.split_id)) * WM_PART_BYTES as i32 + ev(t128) * 16);
        let off = sel_i32(b, lt128, off, OOB);
        b.buf_produce("ws", cx.split_id);
        b.buffer_store_c(r_ws, Some(Opnd::Val(off)), 0i32, 0, f, MemTy::B128, false, SC1);
        b.tile_end();
        b.fence_release_lite();
        b.barrier();
        arrive_wait(b, &cx, &cfg, r_ctr, 0);
        b.barrier();
        b.fence_acquire_lite();
        let g = b.bind_i32(ev(tid).lshr(7));
        let v = b.bind_i32(ev(tid) & 127);
        let base = b.bind_i32(ev(cx.tile) * (cfg.split as i32 * WM_PART_BYTES as i32) + ev(v) * 16);
        let row_live = skip_dead_rows.then(|| {
            let r_tok = b.bind_i32(ev(v).lshr(3));
            let r_global = b.bind_i32(ev(cx.tile) * 16 + ev(r_tok));
            let vec_idx = b.bind_i32(ev(v) & 7);
            let is_sx = b.cmp(CmpPred::Eq, CmpTy::I32, vec_idx, amdgpu_dsl::Opnd::I32(6));
            let r_mod = b.bind_i32(ev(r_tok) & (cfg.split as i32 - 1));
            let is_gate = b.cmp(CmpPred::Eq, CmpTy::I32, r_mod, cx.split_id);
            let one_i = b.c_i32(1);
            let g_i = sel_i32(b, is_gate, one_i, 0i32);
            let need_i = sel_i32(b, is_sx, one_i, amdgpu_dsl::Opnd::Val(g_i));
            let need_col = b.cmp(CmpPred::Eq, CmpTy::I32, need_i, 1i32);
            let r_eff = sel_i32(b, need_col, r_global, cx.m);
            b.cmp(CmpPred::Lt, CmpTy::I32, r_eff, cx.m)
        });
        let s: [ValueId; 4] = if let Some(rl) = row_live {
            let z = b.c_f32(0.0);
            let sv = b.declare_vars(&[(DType::F32, amdgpu_dsl::Opnd::Val(z)); 4]);
            let w_any = b.any_lane(rl);
            b.begin_if(w_any);
            let mut sum: Option<[ValueId; 4]> = None;
            let mut xs = Vec::new();
            for k in 0..cfg.split as i32 / 2 {
                let o0 = b.bind_i32(ev(base) + ev(g) * WM_PART_BYTES as i32 + k * 2 * WM_PART_BYTES as i32);
                let o = sel_i32(b, rl, o0, 0x7fff_fff0);
                b.buf_consume("ws", k);
                xs.push(b.buffer_load_c(r_ws, Some(amdgpu_dsl::Opnd::Val(o)), 0i32, 0, MemTy::B128, SC1));
                b.tile_end();
            }
            for x in xs {
                let l: [ValueId; 4] = std::array::from_fn(|d| f32_of(b, x, d as u8));
                sum = Some(match sum {
                    None => l,
                    Some(p) => std::array::from_fn(|d| b.add_f32(p[d], l[d])),
                });
            }
            let s_in = sum.expect("a split");
            for d in 0..4 {
                b.set_var(sv[d], amdgpu_dsl::Opnd::Val(s_in[d]));
            }
            b.end_if();
            std::array::from_fn(|d| b.let_(Op::AddF32(amdgpu_dsl::Opnd::Var(sv[d]), amdgpu_dsl::Opnd::Val(z))))
        } else {
            let mut sum: Option<[ValueId; 4]> = None;
            // all the slices' loads first (independent device-scope round trips in flight together), then the adds
            let mut xs = Vec::new();
            for k in 0..cfg.split as i32 / 2 {
                let o = b.bind_i32(ev(base) + ev(g) * WM_PART_BYTES as i32 + k * 2 * WM_PART_BYTES as i32);
                b.buf_consume("ws", k);
                xs.push(b.buffer_load_c(r_ws, Some(amdgpu_dsl::Opnd::Val(o)), 0i32, 0, MemTy::B128, SC1));
                b.tile_end();
            }
            for x in xs {
                let l: [ValueId; 4] = std::array::from_fn(|d| f32_of(b, x, d as u8));
                sum = Some(match sum {
                    None => l,
                    Some(p) => std::array::from_fn(|d| b.add_f32(p[d], l[d])),
                });
            }
            sum.expect("a split")
        };
        let sb: [ValueId; 4] = std::array::from_fn(|d| b.bitcast_i32(s[d]));
        let pk = b.frag4(sb[0], sb[1], sb[2], sb[3]);
        let wa = b.bind_i32(ev(tid) * 16 + tot_base);
        tot.at(&slot).write(b, |b| b.store_lds_b128(wa, pk));
        b.wait_lds(0);
        b.barrier();
    });
    StageInst::new("move.mhc_wmma_split_sync_g1250", Prim::M, "mhc.split_sync", contract(Vec::new(), Vec::new()), u).param("split", cfg.split).param("protocol", "distributed")
}

/// `mhc_wmma_coef_stage` (E): the coefficients of the 16 tokens of the tile: wave `w` takes the tokens `2 w`, `2 w + 1` (a 16-lane row each: lane `e` holds the element `e = 4 i + j` of the 4 x 4 matrix and, through
/// its `e % 4`, `pre[e % 4]` / `post[e % 4]`): `z = tot rsqrt(sumsq / (4 D) + rms_eps) hc_scale + hc_base`, `pre = sigmoid`, `post = 2 sigmoid`, `M = exp z`, then `SINKHORN_ITERS` x (row sums: the quad
/// (`quad_perm` DPP twice), column sums: `row_xmask` 4 and 8, `M /= sum + hc_eps`). Everything is DPP (no `ds_permute` / `ds_bpermute`). The 24 values of a token go to the tile `coef`.
#[allow(clippy::too_many_arguments)]
pub fn mhc_wmma_coef_stage(b: &mut FnBuilder, cx: &WmmaCtx, d: u32, nslab: u32, tot: &Shared, coef: &Shared, r_sc: ValueId, r_bs: ValueId, rms_eps: ValueId, hc_eps: ValueId) -> StageInst<'static> {
    let cx = *cx;
    let (tot_base, coef_base) = (tot.base as i32, coef.base as i32);
    let mut u = Units::new();
    u.capture(b, "wcoef", |b| {
        let slot = SlotIdx::new(0, 0);
        let t = b.bind_i32(ev(cx.wave) * 2 + ev(cx.half));
        let e = cx.tok;
        let e3 = b.bind_i32(ev(e) & 3);
        let trow = b.bind_i32(ev(t) * 128 + tot_base);
        let (am, ap, aq, as_) = (b.bind_i32(ev(trow) + ev(e) * 4 + 32), b.bind_i32(ev(trow) + ev(e3) * 4), b.bind_i32(ev(trow) + ev(e3) * 4 + 16), b.bind_i32(ev(trow) + 96));
        let mut sums: [Option<ValueId>; 4] = [None; 4];
        let ld = tot.at(&slot).read(b, |b| {
            let mut v = Vec::new();
            for k in 0..nslab as i32 {
                for a in [am, ap, aq, as_] {
                    let o = b.bind_i32(ev(a) + k * 2048);
                    v.push(b.load_lds(o, MemTy::B32));
                }
            }
            b.wait_lds(0);
            v
        });
        for (i, x) in ld.into_iter().enumerate() {
            let f = b.bitcast_f32(x);
            sums[i % 4] = Some(match sums[i % 4] {
                None => f,
                Some(p) => b.add_f32(p, f),
            });
        }
        let [mz, pz, qz, ss] = sums.map(|s| s.expect("a slab"));
        let sc0 = b.buffer_load_f32(r_sc, 0i32, 0i32, 0);
        let sc1 = b.buffer_load_f32(r_sc, 4i32, 0i32, 0);
        let sc2 = b.buffer_load_f32(r_sc, 8i32, 0i32, 0);
        let bo_m = b.bind_i32((ev(e) + 8) * 4);
        let bo_p = b.bind_i32(ev(e3) * 4);
        let bo_q = b.bind_i32(ev(e3) * 4 + 16);
        let bm = b.buffer_load_f32(r_bs, bo_m, 0i32, 0);
        let bp = b.buffer_load_f32(r_bs, bo_p, 0i32, 0);
        let bq = b.buffer_load_f32(r_bs, bo_q, 0i32, 0);
        let inv_n = b.c_f32(1.0 / (4 * d) as f32);
        let mean = b.mul_f32(ss, inv_n);
        let me = b.add_f32(mean, rms_eps);
        let inv = b.un(amdgpu_dsl::UnOp::RsqF32, me);
        let zf = |b: &mut FnBuilder, tot: ValueId, sc: ValueId, bias: ValueId| {
            let t = b.mul_f32(tot, inv);
            let t = b.mul_f32(t, sc);
            b.add_f32(t, bias)
        };
        let (zm, zp, zq) = (zf(b, mz, sc2, bm), zf(b, pz, sc0, bp), zf(b, qz, sc1, bq));
        let one = b.c_f32(1.0);
        let two = b.c_f32(2.0);
        let log2e = b.c_f32(std::f32::consts::LOG2_E);
        let neg_log2e = b.c_f32(-std::f32::consts::LOG2_E);
        let sigmoid = |b: &mut FnBuilder, x: ValueId| {
            let t = b.mul_f32(x, neg_log2e);
            let e = b.exp2_f32(t);
            let dn = b.add_f32(e, one);
            b.rcp_f32(dn)
        };
        let pre = sigmoid(b, zp);
        let post = {
            let s = sigmoid(b, zq);
            b.mul_f32(s, two)
        };
        let t0 = b.mul_f32(zm, log2e);
        let mut m = b.exp2_f32(t0);
        let dpp = |b: &mut FnBuilder, ctrl: DppCtrl, x: ValueId| b.dpp_alu(DppAluOp::AddF32, Dpp::new(ctrl), x, x, x);
        for _ in 0..SINKHORN_ITERS {
            // rows: the quad of the lane (4 i .. 4 i + 3)
            let s1 = dpp(b, DppCtrl::QuadPerm([1, 0, 3, 2]), m);
            let s2 = dpp(b, DppCtrl::QuadPerm([2, 3, 0, 1]), s1);
            let s = b.add_f32(s2, hc_eps);
            let r = b.rcp_f32(s);
            m = b.mul_f32(m, r);
            // columns: the lanes `e ^ 4`, `e ^ 8` of the 16-lane row
            let s1 = dpp(b, DppCtrl::RowXmask(4), m);
            let s2 = dpp(b, DppCtrl::RowXmask(8), s1);
            let s = b.add_f32(s2, hc_eps);
            let r = b.rcp_f32(s);
            m = b.mul_f32(m, r);
        }
        // the lanes e >= 4 write their (unused) pre / post into the scratch slots 24 .. 27
        let lt4 = b.cmp(CmpPred::Lt, CmpTy::I32, e, 4);
        let crow = b.bind_i32(ev(t) * 112 + coef_base);
        let am = b.bind_i32(ev(crow) + ev(e) * 4);
        let ap = b.bind_i32(ev(crow) + 64 + ev(e3) * 4);
        let aq = b.bind_i32(ev(crow) + 80 + ev(e3) * 4);
        let scr = b.bind_i32(ev(crow) + 96 + ev(e3) * 4);
        let ap = sel_i32(b, lt4, ap, scr);
        let aq = sel_i32(b, lt4, aq, scr);
        let (mb, pb, qb) = (b.bitcast_i32(m), b.bitcast_i32(pre), b.bitcast_i32(post));
        coef.at(&slot).write(b, |b| {
            b.store_lds(am, mb, MemTy::B32, false);
            b.store_lds(ap, pb, MemTy::B32, false);
            b.store_lds(aq, qb, MemTy::B32, false);
        });
        b.wait_lds(0);
        b.barrier();
    });
    StageInst::new("map.mhc_wmma_coef_g1250", Prim::E, "mhc.wmma_coef", contract(Vec::new(), Vec::new()), u).param("sinkhorn_iters", SINKHORN_ITERS).param("cross_lane", "dpp")
}

/// The loaded operands of one mix task (block `kb`, all 4 streams): `h` = 2 `b128` per stream (stream `j`: `2 j`, `2 j + 1`), `sub` = 2 `b128`.
#[derive(Clone, Debug)]
pub struct MixLoad {
    pub h: Vec<ValueId>,
    pub sub: Vec<ValueId>,
}

/// The loads of the mix task of block `kbl` (a CTA-local block index; masked past `nkb`): `h_in` of the 4 streams and `sub` for the lane's token and 16 columns.
fn mix_issue(b: &mut FnBuilder, cx: &WmmaCtx, cfg: &WmmaCfg, r_h: ValueId, r_sub: ValueId, kbl: ValueId) -> MixLoad {
    let d = cfg.d as i32;
    let valid = b.cmp(CmpPred::Lt, CmpTy::I32, kbl, cfg.nkb() as i32);
    let col = b.bind_i32((ev(cx.split_id) * cfg.nkb() as i32 + ev(kbl)) * 64 + ev(cx.half) * 32);
    let (mut h, mut sub) = (Vec::new(), Vec::new());
    for j in 0..4i32 {
        let o = b.bind_i32(ev(cx.row) * (8 * d) + j * (2 * d) + ev(col));
        let o = sel_i32(b, valid, o, OOB);
        h.push(b.buffer_load_c(r_h, Some(Opnd::Val(o)), 0i32, 0, MemTy::B128, CachePolicy::NONE));
        h.push(b.buffer_load_c(r_h, Some(Opnd::Val(o)), 0i32, 16, MemTy::B128, CachePolicy::NONE));
    }
    let o = b.bind_i32(ev(cx.row) * (2 * d) + ev(col));
    let o = sel_i32(b, valid, o, OOB);
    sub.push(b.buffer_load_c(r_sub, Some(Opnd::Val(o)), 0i32, 0, MemTy::B128, CachePolicy::NONE));
    sub.push(b.buffer_load_c(r_sub, Some(Opnd::Val(o)), 0i32, 16, MemTy::B128, CachePolicy::NONE));
    MixLoad { h, sub }
}

/// `mhc_wmma_mix_prefetch_stage` (M): issues the loads of the wave's first mix task before the cross-CTA exchange and the Sinkhorn (they do not depend on the coefficients: their latency hides behind them).
pub fn mhc_wmma_mix_prefetch_stage(b: &mut FnBuilder, cx: &WmmaCtx, cfg: &WmmaCfg, r_h: ValueId, r_sub: ValueId) -> (StageInst<'static>, MixLoad) {
    let (cx, cfg) = (*cx, *cfg);
    let mut u = Units::new();
    let (_, l) = u.capture(b, "wmixpre", |b| {
        let kbl = b.bind_i32(ev(cx.wave) + 0);
        mix_issue(b, &cx, &cfg, r_h, r_sub, kbl)
    });
    let sv = wm_sv("wmma_mix_first", l.h.iter().chain(l.sub.iter()).copied().collect(), 128);
    (StageInst::new("move.mhc_wmma_mix_prefetch_g1250", Prim::M, "mhc.wmma_mix_prefetch", contract(Vec::new(), Vec::new()), u).handover(move |_b| (vec![sv.clone()], Vec::new())), l)
}

/// The staged `x_next` of the quantized forms and the row sum of squares: the `XB` tile, the per-lane partial sum of squares of the bf16-rounded `x_next`.
#[derive(Clone, Copy, Debug)]
pub struct MixOut {
    pub sq: Option<ValueId>,
}

/// `mhc_wmma_mix_stage` (E + M): the mix of the wave's blocks `kbl = w, w + 8, ..` (all 4 streams of a 32-column block, lane = token + 16 columns): `h_out[c] = sum_j M[c, j] h[j] + post[c] sub` (f32 FMAs, bf16 stores
/// of 32 bytes per stream through `r_ho`, non-temporal when `nt`), `x_next = sum_c pre[c] h_out[c]` (f32): stored as bf16 through `r_x` (the plain form) or (`quant`) rounded to bf16, staged in the LDS tile `xb`
/// (`[token][column]`, rows of `cfg.xb_stride()` bytes) and added to the per-lane sum of squares `MixOut::sq`. `first` = the loads of block `w` ([`mhc_wmma_mix_prefetch_stage`]); the blocks past the first are
/// loaded one iteration ahead: unrolled for up to two tasks, else a loop whose carried registers are the next task's loads.
#[allow(clippy::too_many_arguments)]
pub fn mhc_wmma_mix_stage(b: &mut FnBuilder, cx: &WmmaCtx, cfg: &WmmaCfg, first: &MixLoad, coef: &Shared, r_h: ValueId, r_sub: ValueId, r_ho: ValueId, r_x: Option<ValueId>, xb: Option<&Shared>, nt: bool) -> (StageInst<'static>, MixOut) {
    let (cx, cfg) = (*cx, *cfg);
    let first = first.clone();
    let first_vals: Vec<ValueId> = first.h.iter().chain(first.sub.iter()).copied().collect();
    let (coef_base, xb_base) = (coef.base as i32, xb.map_or(0, |x| x.base as i32));
    let xb = xb.cloned();
    let cache = if nt { CachePolicy::NT } else { CachePolicy::NONE };
    let mut u = Units::new();
    let (_, out) = u.capture(b, "wmix", |b| {
        let slot = SlotIdx::new(0, 0);
        let d = cfg.d as i32;
        let iters = cfg.iters2();
        // the 24 coefficients of the lane's token
        let ca = b.bind_i32(ev(cx.tok) * 112 + coef_base);
        let cl = coef.at(&slot).read(b, |b| {
            let v: Vec<ValueId> = (0..6i32)
                .map(|k| {
                    let a = b.bind_i32(ev(ca) + 16 * k);
                    b.load_lds(a, MemTy::B128)
                })
                .collect();
            b.wait_lds(0);
            v
        });
        let cf: Vec<ValueId> = (0..24).map(|k| f32_of(b, cl[k / 4], (k % 4) as u8)).collect();
        let (mm, pre, post) = (&cf[0..16], &cf[16..20], &cf[20..24]);
        let xstride = cfg.xb_stride() as i32;
        let xrow = b.bind_i32(ev(cx.tok) * xstride + xb_base);
        // one task: the compute and the stores
        let consume = |b: &mut FnBuilder, kbl: ValueId, ld: &[ValueId], sq: Option<ValueId>| -> Option<ValueId> {
            let valid = b.cmp(CmpPred::Lt, CmpTy::I32, kbl, cfg.nkb() as i32);
            let col = b.bind_i32((ev(cx.split_id) * cfg.nkb() as i32 + ev(kbl)) * 64 + ev(cx.half) * 32);
            let mut x = Vec::with_capacity(16);
            let mut outs: Vec<Vec<ValueId>> = vec![Vec::with_capacity(16); 4];
            for p in 0..2usize {
                let hf: Vec<[ValueId; 8]> = (0..4).map(|j| bf16x8_to_f32(b, ld[2 * j + p])).collect();
                let sf = bf16x8_to_f32(b, ld[8 + p]);
                for q in 0..8usize {
                    let mut xs: Option<ValueId> = None;
                    for c in 0..4usize {
                        let mut t = b.mul_f32(sf[q], post[c]);
                        for j in 0..4usize {
                            t = b.let_(Op::FmaF32(Opnd::Val(hf[j][q]), Opnd::Val(mm[4 * c + j]), Opnd::Val(t)));
                        }
                        outs[c].push(t);
                        xs = Some(match xs {
                            None => b.mul_f32(t, pre[c]),
                            Some(a) => b.let_(Op::FmaF32(Opnd::Val(t), Opnd::Val(pre[c]), Opnd::Val(a))),
                        });
                    }
                    x.push(xs.expect("4 streams"));
                }
            }
            for c in 0..4usize {
                for p in 0..2usize {
                    let f = pack_bf16x8(b, &outs[c][8 * p..8 * p + 8]);
                    let o = b.bind_i32(ev(cx.row) * (8 * d) + c as i32 * (2 * d) + ev(col) + 16 * p as i32);
                    let o = sel_i32(b, valid, o, OOB);
                    b.buffer_store_c(r_ho, Some(Opnd::Val(o)), 0i32, 0, f, MemTy::B128, false, cache);
                }
            }
            let xp: Vec<ValueId> = (0..2).map(|p| pack_bf16x8(b, &x[8 * p..8 * p + 8])).collect();
            if let Some(r_x) = r_x {
                for (p, &f) in xp.iter().enumerate() {
                    let o = b.bind_i32(ev(cx.row) * (2 * d) + ev(col) + 16 * p as i32);
                    let o = sel_i32(b, valid, o, OOB);
                    b.buffer_store_c(r_x, Some(Opnd::Val(o)), 0i32, 0, f, MemTy::B128, false, cache);
                }
                return None;
            }
            // quantized form: stage the bf16 x_next (masked tasks write the row's padding) and sum its squares
            let xs = xb.as_ref().expect("the XB tile");
            let pad = b.bind_i32(ev(xrow) + 2 * cfg.dh() as i32);
            let at = b.bind_i32(ev(xrow) + (ev(kbl) * 64 + ev(cx.half) * 32));
            let at = sel_i32(b, valid, at, pad);
            // (a clamp the verifier proves: the address of a valid block / the row's padding is inside the tile whatever the wave and the trip count)
            let at = b.bind_i32(ev(at).max(xb_base).min(xb_base + cfg.xb_bytes() as i32 - 32));
            let mut sqn = sq.expect("the running sum");
            xs.at(&slot).write(b, |b| {
                for (p, &f) in xp.iter().enumerate() {
                    let a = b.bind_i32(ev(at) + 16 * p as i32);
                    b.store_lds_b128(a, f);
                }
            });
            for &f in &xp {
                let xr = bf16x8_to_f32(b, f);
                for &v in &xr {
                    sqn = b.let_(Op::FmaF32(Opnd::Val(v), Opnd::Val(v), Opnd::Val(sqn)));
                }
            }
            Some(sqn)
        };
        let zero = b.c_f32(0.0);
        let sq0 = cfg.quant.then_some(zero);
        let sq = if iters <= 2 {
            let mut cur = first.h.iter().chain(first.sub.iter()).copied().collect::<Vec<_>>();
            let mut sq = sq0;
            for i in 0..iters {
                let kbl = b.bind_i32(ev(cx.wave) + 8 * i as i32);
                let next = (i + 1 < iters).then(|| {
                    let kn = b.bind_i32(ev(cx.wave) + 8 * (i as i32 + 1));
                    let l = mix_issue(b, &cx, &cfg, r_h, r_sub, kn);
                    l.h.iter().chain(l.sub.iter()).copied().collect::<Vec<_>>()
                });
                sq = consume(b, kbl, &cur, sq);
                if let Some(n) = next {
                    cur = n;
                }
            }
            sq
        } else {
            // a rolled loop: the carried registers are the 10 `b128` of the current task, the task counter and the running sum of squares
            let mut inits: Vec<(DType, Opnd)> = vec![(DType::I32, Opnd::I32(0))];
            inits.extend(first.h.iter().chain(first.sub.iter()).map(|&v| (DType::Frag4, Opnd::Val(v))));
            if cfg.quant {
                inits.push((DType::F32, Opnd::Val(zero)));
            }
            let sqv = b.loop_(&inits, |b, vv| {
                let done = b.let_(Op::CmpGeI32(Opnd::Var(vv[0]), Opnd::I32(iters as i32)));
                b.break_if(done);
                let it = b.let_(Op::AddI32(Opnd::Var(vv[0]), Opnd::I32(0)));
                let kbl = b.bind_i32(ev(cx.wave) + ev(it) * 8);
                let kn = b.bind_i32(ev(kbl) + 8);
                let nl = mix_issue(b, &cx, &cfg, r_h, r_sub, kn);
                let cur: Vec<ValueId> = (0..10).map(|k| b.let_(Op::FragCat { parts: vec![Opnd::Var(vv[1 + k])], dwords: 4 })).collect();
                let sq = if cfg.quant { Some(b.let_(Op::AddF32(Opnd::Var(vv[11]), Opnd::F32(0.0)))) } else { None };
                let sq = consume(b, kbl, &cur, sq);
                for (k, &v) in nl.h.iter().chain(nl.sub.iter()).enumerate() {
                    b.set_var(vv[1 + k], v);
                }
                if let Some(s) = sq {
                    b.set_var(vv[11], s);
                }
                let n1 = b.let_(Op::AddI32(Opnd::Val(it), Opnd::I32(1)));
                b.set_var(vv[0], n1);
                cfg.quant.then(|| vv[11])
            });
            // (the running sum leaves the loop through its variable)
            sqv.map(|v| b.let_(Op::AddF32(Opnd::Var(v), Opnd::F32(0.0))))
        };
        MixOut { sq }
    });
    let live_in = vec![wm_sv("wmma_mix_first", first_vals, 128)];
    let sq_sv = out.sq.map(|v| wm_sv("wmma_sq", vec![v], 32));
    let mut inst = StageInst::new("map.mhc_wmma_mix_g1250", Prim::E, "mhc.wmma_mix", contract(live_in, Vec::new()), u).param("hc", HC).param("d", cfg.d);
    if let Some(sv) = sq_sv {
        inst = inst.handover(move |_b| (vec![sv.clone()], Vec::new()));
    }
    (inst, out)
}

/// `mhc_wmma_gamma_stage` (M): the norm weight of the lane's 16 columns of the wave's first (up to two) tasks, loaded ahead of the statistic exchange (the forms of at most two tasks per wave; the rolled loop loads its own).
pub fn mhc_wmma_gamma_stage(b: &mut FnBuilder, cx: &WmmaCtx, cfg: &WmmaCfg, r_g: ValueId) -> (StageInst<'static>, Vec<[ValueId; 2]>) {
    let (cx, cfg) = (*cx, *cfg);
    let mut u = Units::new();
    let (_, g) = u.capture(b, "wgamma", |b| (0..cfg.iters2().min(2)).map(|i| gamma_issue(b, &cx, &cfg, r_g, i)).collect::<Vec<_>>());
    let sv = wm_sv("wmma_gamma", g.iter().flatten().copied().collect(), 128);
    (StageInst::new("move.mhc_wmma_gamma_g1250", Prim::M, "mhc.wmma_gamma", contract(Vec::new(), Vec::new()), u).handover(move |_b| (vec![sv.clone()], Vec::new())), g)
}

fn gamma_issue(b: &mut FnBuilder, cx: &WmmaCtx, cfg: &WmmaCfg, r_g: ValueId, i: usize) -> [ValueId; 2] {
    let kbl = b.bind_i32(ev(cx.wave) + 8 * i as i32);
    gamma_issue_at(b, cx, cfg, r_g, kbl)
}

fn gamma_issue_at(b: &mut FnBuilder, cx: &WmmaCtx, cfg: &WmmaCfg, r_g: ValueId, kbl: ValueId) -> [ValueId; 2] {
    let valid = b.cmp(CmpPred::Lt, CmpTy::I32, kbl, cfg.nkb() as i32);
    let o = b.bind_i32((ev(cx.split_id) * cfg.nkb() as i32 + ev(kbl)) * 64 + ev(cx.half) * 32);
    let o = sel_i32(b, valid, o, OOB);
    [b.buffer_load_c(r_g, Some(Opnd::Val(o)), 0i32, 0, MemTy::B128, CachePolicy::NONE), b.buffer_load_c(r_g, Some(Opnd::Val(o)), 0i32, 16, MemTy::B128, CachePolicy::NONE)]
}

/// `mhc_wmma_rms_stage` (R): the row statistic of the fused RMSNorm: the per-lane sums of squares of the bf16-rounded `x_next` (`MixOut::sq`) are added with the lane `l ^ 16` (the other half of the
/// token), exchanged between the 8 waves through the declared LDS tile `sqt`, and (split form) between the splits of the token tile through the workspace (partial slots after the projection partials,
/// arrival barrier word 1); `rstd = rsqrt(sum / D + norm_eps)` goes to the tile `rs` (16 f32).
#[allow(clippy::too_many_arguments)]
pub fn mhc_wmma_rms_stage(b: &mut FnBuilder, cx: &WmmaCtx, cfg: &WmmaCfg, sq: ValueId, sqt: &Shared, rs: &Shared, r_ws: ValueId, r_ctr: ValueId, norm_eps: ValueId) -> StageInst<'static> {
    let (cx, cfg) = (*cx, *cfg);
    let (sq_base, rs_base) = (sqt.base as i32, rs.base as i32);
    let mut u = Units::new();
    u.capture(b, "wrms", |b| {
        let slot = SlotIdx::new(0, 0);
        let p = b.permlane_xor(sq, 16, 32);
        let p = b.let_(Op::BitcastF32(Opnd::Val(p)));
        let s2 = b.add_f32(sq, p);
        let wa = b.bind_i32(ev(cx.wave) * 64 + ev(cx.tok) * 4 + sq_base);
        let bits = b.bitcast_i32(s2);
        sqt.at(&slot).write(b, |b| b.store_lds(wa, bits, MemTy::B32, false));
        b.wait_lds(0);
        b.barrier();
        let ra = b.bind_i32(ev(cx.tok) * 4 + sq_base);
        let parts = sqt.at(&slot).read(b, |b| {
            let v: Vec<ValueId> = (0..8i32)
                .map(|w| {
                    let a = b.bind_i32(ev(ra) + 64 * w);
                    b.load_lds(a, MemTy::B32)
                })
                .collect();
            b.wait_lds(0);
            v
        });
        let mut tot: Option<ValueId> = None;
        for x in parts {
            let f = b.bitcast_f32(x);
            tot = Some(match tot {
                None => f,
                Some(a) => b.add_f32(a, f),
            });
        }
        let mut tot = tot.expect("8 waves");
        if cfg.split > 1 {
            let wsb = b.bind_i32(((ev(cx.m) + 15).lshr(4)) * (cfg.split as i32 * WM_PART_BYTES as i32));
            let lt16 = b.cmp(CmpPred::Lt, CmpTy::I32, cx.lane.tid, 16);
            let off = b.bind_i32(ev(wsb) + (ev(cx.tile) * cfg.split as i32 + ev(cx.split_id)) * WM_PART2_BYTES as i32 + ev(cx.tok) * 4);
            let off = sel_i32(b, lt16, off, OOB);
            b.buf_produce("ws", cx.split_id);
            b.buffer_store_c(r_ws, Some(Opnd::Val(off)), 0i32, 0, tot, MemTy::B32, false, SC1);
            b.tile_end();
            b.fence_release_lite();
            b.barrier();
            arrive_wait(b, &cx, &cfg, r_ctr, 1);
            b.barrier();
            b.fence_acquire_lite();
            let base = b.bind_i32(ev(wsb) + ev(cx.tile) * (cfg.split as i32 * WM_PART2_BYTES as i32) + ev(cx.tok) * 4);
            let mut t: Option<ValueId> = None;
            let mut xs = Vec::new();
            for s in 0..cfg.split as i32 {
                let o = b.bind_i32(ev(base) + s * WM_PART2_BYTES as i32);
                b.buf_consume("ws", s);
                xs.push(b.buffer_load_c(r_ws, Some(Opnd::Val(o)), 0i32, 0, MemTy::B32, SC1));
                b.tile_end();
            }
            for x in xs {
                let f = b.bitcast_f32(x);
                t = Some(match t {
                    None => f,
                    Some(a) => b.add_f32(a, f),
                });
            }
            tot = t.expect("a split");
        }
        let inv_n = b.c_f32(1.0 / cfg.d as f32);
        let mean = b.mul_f32(tot, inv_n);
        let me = b.add_f32(mean, norm_eps);
        let rstd = b.un(amdgpu_dsl::UnOp::RsqF32, me);
        let bits = b.bitcast_i32(rstd);
        let ra = b.bind_i32(ev(cx.tok) * 4 + rs_base);
        rs.at(&slot).write(b, |b| b.store_lds(ra, bits, MemTy::B32, false));
        b.wait_lds(0);
        b.barrier();
    });
    StageInst::new("reduce.mhc_wmma_rms_g1250", Prim::R, "mhc.wmma_rms", contract(vec![wm_sv("wmma_sq", vec![sq], 32)], Vec::new()), u).param("split", cfg.split)
}

/// `mhc_wmma_quant_stage` (Q + M): the fused RMSNorm + MXFP8 quantization of the staged `x_next`: per task (block `kbl`, lane = token + 16 columns) `y = bf16(x_next) rstd gamma`, the amax of the 32-column block
/// (the lane's 16 values and the other half's through `v_permlane_xor_b32`), the E8M0 scale of `block32_e8m0` (`RoundUp`), two `v_cvt_scalef32_pk8_fp8_f32`, one `b128` store of the 16 codes and the scale byte
/// (natural `[M, D / 32]` or the aiter pre-shuffled layout; the lane half 0 stores it; rows past `M` write nothing).
#[allow(clippy::too_many_arguments)]
pub fn mhc_wmma_quant_stage(b: &mut FnBuilder, cx: &WmmaCtx, cfg: &WmmaCfg, xb: &Shared, rs: &Shared, r_g: ValueId, gam: &[[ValueId; 2]], r_q: ValueId, r_qs: ValueId) -> StageInst<'static> {
    let (cx, cfg) = (*cx, *cfg);
    let gam = gam.to_vec();
    let gam_vals: Vec<ValueId> = gam.iter().flatten().copied().collect();
    let (xb_base, rs_base) = (xb.base as i32, rs.base as i32);
    let xb = xb.clone();
    let rs = rs.clone();
    let mut u = Units::new();
    u.capture(b, "wquant", |b| {
        let slot = SlotIdx::new(0, 0);
        let d = cfg.d as i32;
        let iters = cfg.iters2();
        let ra = b.bind_i32(ev(cx.tok) * 4 + rs_base);
        let rstd = rs.at(&slot).read(b, |b| {
            let x = b.load_lds(ra, MemTy::B32);
            b.wait_lds(0);
            b.bitcast_f32(x)
        });
        let xrow = b.bind_i32(ev(cx.tok) * cfg.xb_stride() as i32 + xb_base);
        let row_ok = b.cmp(CmpPred::Lt, CmpTy::I32, cx.row, cx.m);
        let half0 = b.cmp(CmpPred::Eq, CmpTy::I32, cx.half, 0);
        let quant = amdgpu_tile::mx::MxDtype::Fp8E4m3;
        let task = |b: &mut FnBuilder, kbl: ValueId, g: [ValueId; 2]| {
            let valid = b.cmp(CmpPred::Lt, CmpTy::I32, kbl, cfg.nkb() as i32);
            let col_kb = b.bind_i32(ev(cx.split_id) * cfg.nkb() as i32 + ev(kbl));
            let at = b.bind_i32(ev(xrow) + ev(kbl) * 64 + ev(cx.half) * 32);
            let pad = b.bind_i32(ev(xrow) + 2 * cfg.dh() as i32);
            let at = sel_i32(b, valid, at, pad);
            // (a clamp the verifier proves: the address of a valid block / the row's padding is inside the tile whatever the wave and the trip count)
            let at = b.bind_i32(ev(at).max(xb_base).min(xb_base + cfg.xb_bytes() as i32 - 32));
            let xs = xb.at(&slot).read(b, |b| {
                let a1 = b.bind_i32(ev(at) + 16);
                let v = [b.load_lds(at, MemTy::B128), b.load_lds(a1, MemTy::B128)];
                b.wait_lds(0);
                v
            });
            let mut y = Vec::with_capacity(16);
            for p in 0..2usize {
                let xr = bf16x8_to_f32(b, xs[p]);
                let gf = bf16x8_to_f32(b, g[p]);
                for e in 0..8usize {
                    let t = b.mul_f32(xr[e], rstd);
                    y.push(b.mul_f32(t, gf[e]));
                }
            }
            let amax = amdgpu_tile::mx::amax_tree_f32(b, &y);
            let ab = b.bitcast_i32(amax);
            let pb = b.permlane_xor(ab, 16, 32);
            let pf = b.let_(Op::BitcastF32(Opnd::Val(pb)));
            let amax = b.max_f32(amax, pf);
            let (fwd, e8) = amdgpu_tile::mx::e8m0_from_amax(b, amax, quant, amdgpu_tile::mx::MxRoundMode::RoundUp);
            let q0 = b.cvt_scale_pk8_fp8_f32(&y[0..8], fwd);
            let q1 = b.cvt_scale_pk8_fp8_f32(&y[8..16], fwd);
            let qf = b.frag_cat(&[Opnd::Val(q0), Opnd::Val(q1)]);
            let qo = b.bind_i32(ev(cx.row) * d + ev(col_kb) * 32 + ev(cx.half) * 16);
            let qo = sel_i32(b, valid, qo, OOB);
            b.buffer_store_c(r_q, Some(Opnd::Val(qo)), 0i32, 0, qf, MemTy::B128, false, CachePolicy::NONE);
            let so = if cfg.preshuf {
                amdgpu_tile::mx::aiter_scale_preshuffle_offset(b, cx.row, col_kb, (d / 32) as u32)
            } else {
                b.bind_i32(ev(cx.row) * (d / 32) + ev(col_kb))
            };
            let so = sel_i32(b, valid, so, OOB);
            let so = sel_i32(b, half0, so, OOB);
            let so = sel_i32(b, row_ok, so, OOB);
            b.buffer_store_c(r_qs, Some(Opnd::Val(so)), 0i32, 0, e8, MemTy::U8, false, CachePolicy::NONE);
        };
        if iters <= 2 {
            for i in 0..iters {
                let kbl = b.bind_i32(ev(cx.wave) + 8 * i as i32);
                task(b, kbl, gam[i]);
            }
        } else {
            let zero = b.c_i32(0);
            b.loop_(&[(DType::I32, Opnd::Val(zero))], |b, vv| {
                let done = b.let_(Op::CmpGeI32(Opnd::Var(vv[0]), Opnd::I32(iters as i32)));
                b.break_if(done);
                let it = b.let_(Op::AddI32(Opnd::Var(vv[0]), Opnd::I32(0)));
                let kbl = b.bind_i32(ev(cx.wave) + ev(it) * 8);
                let g = gamma_issue_at(b, &cx, &cfg, r_g, kbl);
                task(b, kbl, g);
                let n1 = b.let_(Op::AddI32(Opnd::Val(it), Opnd::I32(1)));
                b.set_var(vv[0], n1);
            });
        }
    });
    let live_in = if gam_vals.is_empty() { Vec::new() } else { vec![wm_sv("wmma_gamma", gam_vals, 128)] };
    StageInst::new("quant.mhc_wmma_rmsnorm_mx_g1250", Prim::Q, "mhc.wmma_norm_quant", contract(live_in, Vec::new()), u).param("format", "mxfp8").param("layout", if cfg.preshuf { "AiterPreshuffle" } else { "Natural" })
}
