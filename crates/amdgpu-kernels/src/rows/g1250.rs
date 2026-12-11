//! The gfx1250 row kernels (wave32), instantiated from the composable stage library `amdgpu_stage::g1250_rows` (docs/g1250-rows.md): norm + MX
//! quantization (#18) and clamped SwiGLU + MX quantization (#19). Every kernel is a sequence of stage instances: loads, residual add, the row
//! reduction (R) are emitted stage by stage (a `Node::Stage` region each, contracts checked by GV-STAGE), the elementwise / quantize / store tail is
//! `compose`d into one phase woven per step.
//!
//! Names (`<K>`, `<N>`, `<D>` a multiple of 256; `preshuf_`: the aiter pre-shuffled E8M0 scale layout, else natural `[M, K / 32]`):
//! * `quant_mxfp{8,4}_g1250_[preshuf_]k<K>[_nt]`             x bf16 [M, K] -> q (FP8 [M, K] / FP4 [M, K / 2]) + E8M0 scales (the `cvt_scale_pk8_*_bf16` fast path)
//! * `rmsnorm_bf16_g1250_n<N>[_w<W>|_nt]`                    out = x * rsqrt(mean(x^2) + eps) * gamma
//! * `add_rmsnorm_bf16_g1250_n<N>[_w<W>|_nt]`                res_out = bf16(x + res), out = rmsnorm(res_out)
//! * `rmsnorm_quant_mxfp{8,4}_g1250_[preshuf_]n<N>[_w<W>|_nt]`, `add_rmsnorm_quant_mxfp{8,4}_g1250_[preshuf_]n<N>[_w<W>|_nt]`
//! * `dual_rmsnorm_quant_mxfp8_g1250_[preshuf_]q<Q>_kv<KV>[_w<W>|_nt]`  two slices normalised and quantized in one launch
//! * `swiglu_limit_bf16_g1250_d<D>[_s|_nt]`, `swiglu_limit_quant_mxfp{8,4}_g1250_[preshuf_]d<D>[_s|_nt]`
//!
//! Regimes: `_w<W>` (W in 2, 4, 8): W waves per row exchanging partial sums through LDS (Small M: a wide row is spread over the CTA); the base form: one
//! wave32 per row, 8 rows per 256-thread CTA (Medium M); `_nt`: streaming loads / stores with the non-temporal hint (`th:TH_LOAD_NT` / `TH_STORE_NT`)
//! and `s_clause` groups of the global loads (Large M). SwiGLU: `_s` one wave per (row, 256 columns) over a 2-D grid (Small M: `M = 2, D = 2304` runs 18
//! waves), base 8 steps (2048 columns) per wave, `_nt` the base with the streaming hints.
//!
//! Flags after the regime (norm / dual kernels): `_r<R>` row slots per CTA, `_pk` packed-f32 math (`rms_sumsq_pk_stage` / `rms_scale_pk_stage`: `v_pk_mul_f32` / `v_pk_fma_f32` on bf16 pairs unpacked once, the convert source
//! assembled in place, step addresses as instruction offsets; the dispatched form of the wide norm and the narrow dual), `_one` one row per `32 w`-thread CTA (`RowGeom::row_solo`): `rmsnorm_quant_mxfp8_g1250_n7168_w4_r2_pk_one`.
//!
//! ABI (kernarg byte offsets): quant: x @0, q @8, scale @16, M @24 (i32). rmsnorm: x @0, gamma @8, out @16, M @24, eps @28 (f32).
//! add_rmsnorm: x @0, res @8, gamma @16, out @24, res_out @32, M @40, eps @44. rmsnorm_quant: x @0, gamma @8, q @16, scale @24, M @32, eps @36.
//! add_rmsnorm_quant: x @0, res @8, gamma @16, q @24, scale @32, res_out @40, M @48, eps @52. dual: x0 @0, x1 @8, g0 @16, g1 @24, q0 @32, s0 @40, q1 @48,
//! s1 @56, M @64, eps @68. swiglu bf16: x @0 (`[M, 2 D]`, gate | up), out @8, M @16, limit @20 (f32; `+inf` = unclamped). swiglu quant: x @0, q @8, scale @16,
//! M @24, limit @28. The `preshuf_` forms take one more i32 kernarg `ms` right after `M` (before `eps` / `limit`): the rows of the scale tensor, a multiple of 32
//! with `ms >= M` (the descriptor covers `ms * K / 32` bytes; rows `>= M` are never written). The `_nt` row forms take `M` as a multiple of the 8 rows of a CTA (host
//! contract: the 64-bit load addresses are then provably inside the tensor).

use amdgpu_dsl::{CachePolicy, DType, Ext, FnBuilder, Function, Op, Opnd, ValueId};
use amdgpu_stage::g1250_rows::*;
use amdgpu_stage::stage::{compose, StageInst};
use amdgpu_stage::weave::Weaver;
use amdgpu_tile::mx::{MxDtype, ScaleLayout};
use amdgpu_tile::shared::{Layout, Shared};
use amdgpu_tile::{ev, LdsPlan};

/// What the kernel computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Body {
    /// MX quantization of bf16 rows (no norm)
    Quant,
    /// RMSNorm, optionally of `x + res`
    Norm { add: bool },
    /// two RMSNorm slices (`n0`, `n1`) in one launch; `kbf16`: the second slice stays bf16 (the contract of aiter's `fused_dual_rmsnorm_mxfp8_quant`: q -> MXFP8 + scales, kv -> bf16)
    Dual { n1: u32, kbf16: bool },
    /// clamped SwiGLU of a `[M, 2 D]` gate | up row
    Swiglu,
}

/// The output of the kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Out {
    Bf16,
    Mx(MxDtype),
}

/// One kernel of the family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Spec {
    pub body: Body,
    pub out: Out,
    /// row width (`K` / `N` / `D`; the first slice of a dual kernel)
    pub n: u32,
    /// waves per row (row mode)
    pub w: u32,
    /// streaming: non-temporal loads / stores and `s_clause`
    pub nt: bool,
    pub preshuf: bool,
    /// SwiGLU: steps per wave of the 2-D tile (`_s` = 1)
    pub tile: u32,
    /// `_sn`: the stores are non-temporal, the loads are not (SwiGLU)
    pub snt: bool,
    /// `_r<R>`: row slots per CTA (norm kernels, `R` rows per wave set run back to back: the gamma row is loaded once and the CTA count is `R` times smaller)
    pub r: u32,
    /// `_lb`: the lane-block row geometry (`RowGeom::lane_block`: a lane owns one 32-element MX block, `n / 1024` waves per row, one row per CTA; `n` a multiple of 1024; norm kernels)
    pub lb: bool,
    /// `_pk`: packed-f32 math in the norm stages (`rms_sumsq_pk_stage` / `rms_scale_pk_stage`: `v_pk_mul_f32` / `v_pk_fma_f32` on register pairs)
    pub pk: bool,
    /// `_one`: one row per CTA of `32 w` threads (`RowGeom::row_solo`)
    pub one: bool,
}

fn parse_u32(s: &str) -> Option<u32> {
    s.parse::<u32>().ok()
}

/// Splits the regime suffix: `(rest, w, nt, s)`.
fn regime(rest: &str) -> Option<(&str, u32, bool, bool)> {
    if let Some(r) = rest.strip_suffix("_nt") {
        return Some((r, 1, true, false));
    }
    if let Some(r) = rest.strip_suffix("_s") {
        return Some((r, 1, false, true));
    }
    if let Some((r, w)) = rest.rsplit_once("_w") {
        let w = parse_u32(w)?;
        return [2, 4, 8, 16, 32].contains(&w).then_some((r, w, false, false));
    }
    Some((rest, 1, false, false))
}

/// The kernel `name` (None: not a name of this family or outside its supported set).
pub fn by_name(name: &str) -> Option<Function> {
    spec_of(name).map(|s| build(name, s))
}

/// The spec a name denotes.
pub fn spec_of(name: &str) -> Option<Spec> {
    let mx_of = |t: &str| match t {
        "mxfp8" => Some(Out::Mx(MxDtype::Fp8E4m3)),
        "mxfp4" => Some(Out::Mx(MxDtype::Fp4E2m1)),
        _ => None,
    };
    let ok_n = |n: u32| (256..=32768).contains(&n) && n % 256 == 0;
    let (family, tail) = name.split_once("_g1250_")?;
    let (tail, preshuf) = match tail.strip_prefix("preshuf_") {
        Some(t) => (t, true),
        None => (tail, false),
    };
    // an optional trailing `_one` (one row per CTA) and `_pk` (packed-f32 norm math)
    let (tail, one) = match tail.strip_suffix("_one") {
        Some(t) => (t, true),
        None => (tail, false),
    };
    let (tail, pk) = match tail.strip_suffix("_pk") {
        Some(t) => (t, true),
        None => (tail, false),
    };
    // an optional `_r<R>` (the norm kernels' row slots per CTA)
    let (tail, rslots) = match tail.rsplit_once("_r") {
        Some((h, r)) if !r.is_empty() && r.bytes().all(|c| c.is_ascii_digit()) => (h, parse_u32(r)?),
        _ => (tail, 1),
    };
    if !(1..=8).contains(&rslots) {
        return None;
    }
    let base = Spec { body: Body::Quant, out: Out::Bf16, n: 0, w: 1, nt: false, preshuf, tile: 0, snt: false, r: 1, lb: false, pk: false, one: false };
    // quant_mxfp{8,4}
    if let Some(t) = family.strip_prefix("quant_") {
        let out = mx_of(t)?;
        let (r, w, nt, s) = regime(tail.strip_prefix('k')?)?;
        let k = parse_u32(r)?;
        return (rslots == 1 && ok_n(k) && w == 1 && !s && !pk && !one).then_some(Spec { body: Body::Quant, out, n: k, nt, ..base });
    }
    if family == "swiglu_limit_bf16" || family.starts_with("swiglu_limit_quant_") {
        let out = if family == "swiglu_limit_bf16" { Out::Bf16 } else { mx_of(family.strip_prefix("swiglu_limit_quant_")?)? };
        if out == Out::Bf16 && preshuf {
            return None;
        }
        let (tail, lb) = match tail.strip_suffix("_lb") {
            Some(t) => (t, true),
            None => (tail, false),
        };
        // an optional `_t<steps>` (1 | 2 | 4): the steps per wave of the 2-D tile (the base form: 8)
        let (tail, tsel) = match tail.rsplit_once("_t") {
            Some((h, t)) if matches!(t, "1" | "2" | "4") => (h, Some(parse_u32(t)?)),
            _ => (tail, None),
        };
        let (tail, snt) = match tail.strip_suffix("_sn") {
            Some(t) => (format!("{t}_s"), true),
            None => (tail.to_string(), false),
        };
        let (r, w, nt, s) = regime(tail.strip_prefix('d')?)?;
        let d = parse_u32(r)?;
        let steps = d / 256;
        let tile = if lb { 4 } else if s { 1 } else { tsel.unwrap_or(steps.min(8)) };
        return (rslots == 1 && ok_n(d) && w == 1 && !pk && !one && (!lb || (s && matches!(out, Out::Mx(_)) && tsel.is_none()))).then_some(Spec { body: Body::Swiglu, out, n: d, nt, tile, snt, lb, ..base });
    }
    // dual_rmsnorm_quant_mxfp8[_kbf16]_g1250_[preshuf_]q<Q>_kv<KV>
    if let Some(t) = family.strip_prefix("dual_rmsnorm_quant_") {
        let (t, kbf16) = match t.strip_suffix("_kbf16") {
            Some(t) => (t, true),
            None => (t, false),
        };
        let out = mx_of(t)?;
        let (r, w, nt, s) = regime(tail.strip_prefix('q')?)?;
        let (q, kv) = r.split_once("_kv")?;
        let (q, kv) = (parse_u32(q)?, parse_u32(kv)?);
        return (rslots == 1 && ok_n(q) && ok_n(kv) && !s && w <= 8 && (!pk || !nt) && (!one || (!nt && w >= 2))).then_some(Spec { body: Body::Dual { n1: kv, kbf16 }, out, n: q, w, nt, pk, one, ..base });
    }
    // [add_]rmsnorm_{bf16,mxfp8,mxfp4}
    let (add, f) = match family.strip_prefix("add_") {
        Some(f) => (true, f),
        None => (false, family),
    };
    let f = f.strip_prefix("rmsnorm_")?;
    let out = if f == "bf16" {
        if preshuf {
            return None;
        }
        Out::Bf16
    } else {
        mx_of(f.strip_prefix("quant_")?)?
    };
    let (tail, lb) = match tail.strip_suffix("_lb") {
        Some(t) => (t, true),
        None => (tail, false),
    };
    let (r, w, nt, s) = regime(tail.strip_prefix('n')?)?;
    let n = parse_u32(r)?;
    if lb {
        // the lane-block form: `n / 1024` waves, the base regime only (no `_w` / `_nt`, one row per CTA)
        return (n % 1024 == 0 && n <= 8192 && w == 1 && !nt && !s && rslots == 1).then_some(Spec { body: Body::Norm { add }, out, n, w: n / 1024, nt: false, lb: true, ..base });
    }
    (ok_n(n) && !s && (rslots == 1 || (!add && !nt && (4..=8).contains(&w))) && (!pk || !nt) && (!one || (!nt && (2..=8).contains(&w) && w != 1))).then_some(Spec { body: Body::Norm { add }, out, n, w, nt, r: rslots, pk, one, ..base })
}

pub(crate) fn mmax_for(row_bytes: i64) -> i64 {
    (i32::MAX as i64 / row_bytes.max(1)).min(1 << 24)
}

/// `Ext` of `M * bytes_per_row` over the kernarg `M` at `m_off`.
pub(crate) fn rows_ext(m_off: u32, bytes: i64) -> Ext {
    Ext::ka(m_off) * Ext::c(bytes)
}

/// A scalar kernel pointer / the dynamic descriptor over `M * row_bytes`.
pub(crate) fn desc_rows(b: &mut FnBuilder, ptr: ValueId, m: ValueId, row_bytes: i64) -> ValueId {
    let v = b.bind_i32(ev(m) * row_bytes as i32);
    let v = b.read_first_lane(v);
    b.buffer_desc_dyn(ptr, v)
}

/// Descriptor over a fixed `bytes` (a vector shared by all rows).
pub(crate) fn desc_vec(b: &mut FnBuilder, ptr: ValueId, bytes: i64) -> ValueId {
    b.buffer_desc(ptr, bytes as u32)
}

/// Kernel arguments declared once: `(name, dtype, offset, size)` in order, M and eps at the end.
pub(crate) struct Abi {
    pub(crate) ptrs: Vec<(&'static str, u32)>,
    pub(crate) m_off: u32,
    /// the rows of the pre-shuffled scale tensor (`ms`, a host-supplied multiple of 32 >= M), right after M
    pub(crate) ms_off: Option<u32>,
    pub(crate) eps_off: Option<u32>,
    pub(crate) lim_off: Option<u32>,
}

pub(crate) fn abi(b: &mut FnBuilder, ptrs: &[&'static str], ms: bool, eps: bool, limit: bool) -> Abi {
    let mut v = Vec::new();
    for (i, p) in ptrs.iter().enumerate() {
        b.arg(p, DType::Ptr, 8 * i as u32, 8);
        v.push((*p, 8 * i as u32));
    }
    let m_off = 8 * ptrs.len() as u32;
    b.arg("m", DType::I32, m_off, 4);
    let mut next = m_off + 4;
    let ms_off = ms.then(|| {
        b.arg("ms", DType::I32, next, 4);
        next += 4;
        next - 4
    });
    let eps_off = eps.then(|| {
        b.arg("eps", DType::F32, next, 4);
        next += 4;
        next - 4
    });
    let lim_off = limit.then(|| {
        b.arg("limit", DType::F32, next, 4);
        next
    });
    Abi { ptrs: v, m_off, ms_off, eps_off, lim_off }
}

impl Abi {
    pub(crate) fn off(&self, name: &str) -> u32 {
        self.ptrs.iter().find(|(n, _)| *n == name).unwrap_or_else(|| panic!("no pointer arg {name}")).1
    }
}

/// The scalar glue: kernarg pointers by name, M, eps, limit.
pub(crate) struct Glue {
    pub(crate) ptr: Vec<(&'static str, ValueId)>,
    pub(crate) m: ValueId,
    pub(crate) ms: Option<ValueId>,
    pub(crate) eps: Option<ValueId>,
    pub(crate) lim: Option<ValueId>,
}

pub(crate) fn glue(b: &mut FnBuilder, a: &Abi) -> Glue {
    let ptr = a.ptrs.iter().map(|(n, o)| (*n, b.let_(Op::KernargPtr { offset: *o }))).collect();
    let m = b.let_(Op::KernargI32 { offset: a.m_off });
    let ms = a.ms_off.map(|o| b.let_(Op::KernargI32 { offset: o }));
    let eps = a.eps_off.map(|o| b.let_(Op::KernargF32 { offset: o }));
    let lim = a.lim_off.map(|o| b.let_(Op::KernargF32 { offset: o }));
    Glue { ptr, m, ms, eps, lim }
}

impl Glue {
    pub(crate) fn p(&self, name: &str) -> ValueId {
        self.ptr.iter().find(|(n, _)| *n == name).unwrap_or_else(|| panic!("no pointer {name}")).1
    }
}

pub(crate) fn scale_ext(a: &Abi, layout: ScaleLayout, n: u32) -> Ext {
    let ks = (n / 32) as i64;
    match layout {
        ScaleLayout::Natural => rows_ext(a.m_off, ks),
        // the pre-shuffled tensor holds `ms` rows (host contract: `ms` a multiple of 32, `ms >= M`)
        ScaleLayout::AiterPreshuffle => rows_ext(a.ms_off.expect("ms kernarg"), ks),
        ScaleLayout::KShuffled => unreachable!("the K-shuffled layout is the grouped MoE's (moe_quant_scatter)"),
    }
}

/// The scale descriptor: `M * k_scales` bytes natural, `ms * k_scales` pre-shuffled (the 32-row groups of the layout, padded by the host).
pub(crate) fn desc_scale(b: &mut FnBuilder, ptr: ValueId, g: &Glue, layout: ScaleLayout, n: u32) -> ValueId {
    let ks = (n / 32) as i32;
    let rows = match layout {
        ScaleLayout::Natural => g.m,
        ScaleLayout::AiterPreshuffle => g.ms.expect("ms kernarg"),
        ScaleLayout::KShuffled => unreachable!("the K-shuffled layout is the grouped MoE's (moe_quant_scatter)"),
    };
    let v = b.bind_i32(ev(rows) * ks);
    let v = b.read_first_lane(v);
    b.buffer_desc_dyn(ptr, v)
}

/// The row-mode grid contract: `grid x = ceil(M / rows_per_cta)`; the streaming (`_nt`, global loads) forms take M as a multiple of the rows per CTA
/// (a host contract: `M = MT * rows_per_cta`, grid `MT`) so the 64-bit load addresses are provably inside the tensor.
pub(crate) fn row_grid(b: &mut FnBuilder, a: &Abi, mmax: i64, rpc: u32, nt: bool) {
    let m_off = a.m_off;
    if let Some(ms) = a.ms_off {
        b.ka_range(ms, 1, mmax + 31);
    }
    if nt {
        b.sym_range("MT", 1, mmax / rpc as i64);
        b.ka_is(m_off, Ext::sym("MT") * Ext::c(rpc as i64));
        b.grid_is(0, Ext::sym("MT"));
    } else {
        b.ka_range(m_off, 1, mmax);
        b.grid_is(0, Ext::ka(m_off).ceil_div(rpc as i64));
    }
}

pub(crate) fn cache_of(s: &Spec) -> CachePolicy {
    if s.nt {
        CachePolicy::NT
    } else {
        CachePolicy::NONE
    }
}

pub(crate) fn q_row_bytes(dtype: MxDtype, n: u32) -> i64 {
    if dtype == MxDtype::Fp4E2m1 {
        n as i64 / 2
    } else {
        n as i64
    }
}

pub(crate) fn finish(b: FnBuilder, s: &Spec) -> Function {
    let mut f = b.finish();
    if s.nt || s.snt {
        f.kd.push(("clause".into(), 1));
    }
    // a kernarg segment past the 16 preloaded dwords (the dual kernel: 8 pointers + M + eps = 18) would make `M` / `eps` a dependent `s_load` that gates every
    // input load (~0.5 us on a 1.5 us kernel): preload the whole segment
    f.kd.push(("preload_max".into(), 30));
    f
}

pub fn build(name: &str, s: Spec) -> Function {
    match s.body {
        Body::Quant => build_quant(name, s),
        Body::Norm { add } => build_norm(name, s, add),
        Body::Dual { n1, kbf16 } => build_dual(name, s, n1, kbf16),
        Body::Swiglu => build_swiglu(name, s),
    }
}

/// The weave of the tail stages: one phase, `scale_i -> quant_i -> store_i` per step.
pub(crate) fn emit_tail(b: &mut FnBuilder, phase: &str, insts: Vec<StageInst<'static>>, steps: &[usize]) {
    let spec: Vec<(usize, usize, usize)> = insts.iter().zip(steps.iter().cycle()).map(|(i, &st)| step_spec(i, st)).collect();
    let (w, _info) = compose(phase, insts);
    w.hoist_consts().order(step_order(&spec)).emit(b);
}

/// The weave of the lane-block tail: the stages one after the other (`scale` all 4 steps, then the block amax + converts, then the stores): the block scale needs the whole 32-element block.
pub(crate) fn emit_tail_seq(b: &mut FnBuilder, phase: &str, insts: Vec<StageInst<'static>>) {
    let (w, _info) = compose(phase, insts);
    w.hoist_consts().emit(b);
}

pub(crate) fn load_src(s: &Spec, rsrc: ValueId, ptr: ValueId) -> RowSrc {
    if s.nt {
        RowSrc::Global { ptr }
    } else {
        RowSrc::Buffer { rsrc }
    }
}

pub(crate) fn lds_for(b: &mut FnBuilder, names: &[&str], w: u32) -> Vec<Shared> {
    if w == 1 {
        return Vec::new();
    }
    let mut lds = LdsPlan::new();
    let v: Vec<Shared> = names.iter().map(|n| lds.tile(n, RS_BYTES, Layout::Linear)).collect();
    lds.commit(b);
    v
}

fn build_quant(name: &str, s: Spec) -> Function {
    let Out::Mx(dtype) = s.out else { panic!("quant: an MX output") };
    let layout = if s.preshuf { ScaleLayout::AiterPreshuffle } else { ScaleLayout::Natural };
    let cfg = MxCfg::new(dtype, layout);
    let n = s.n;
    let geom = RowGeom::row(n, 1);
    let mut fb = FnBuilder::new(name, ROW_THREADS);
    let b = &mut fb;
    let a = abi(b, &["x", "q", "scale"], s.preshuf, false, false);
    row_grid(b, &a, mmax_for(2 * n as i64), geom.rows_per_cta(), s.nt);
    b.arg_tensor("x", rows_ext(a.m_off, 2 * n as i64));
    b.arg_tensor("q", rows_ext(a.m_off, q_row_bytes(dtype, n)));
    b.arg_tensor("scale", scale_ext(&a, layout, n));
    let g = glue(b, &a);
    let cx = RowCtx::row_mode(b, geom, g.m);
    let cache = cache_of(&s);
    let r_x = desc_rows(b, g.p("x"), g.m, 2 * n as i64);
    let dst = MxDst { q: desc_rows(b, g.p("q"), g.m, q_row_bytes(dtype, n)), s: desc_scale(b, g.p("scale"), &g, layout, n) };
    let (ld, x) = row_load_bf16_stage(b, &cx, "x", load_src(&s, r_x, g.p("x")), 2 * n as i64, 0, cache);
    ld.emit(b);
    let (q, mx) = mx_quant_stage(b, &cx, &MxIn::Bf16(x), cfg, false);
    let st = mx_store_stage(b, &cx, &mx, dst, cfg, cache, false);
    emit_tail(b, "quant", vec![q, st], &[geom.steps()]);
    finish(fb, &s)
}

/// The kernel's final stages after the row reduction: normalised row `y` -> bf16 / MX stores.
pub(crate) fn tail_stages(b: &mut FnBuilder, cx: &RowCtx, y: RowF32, out: Out, preshuf: bool, dsts: &Dst, cache: CachePolicy, extra: &mut Vec<StageInst<'static>>) {
    tail_stages_imm(b, cx, y, out, preshuf, dsts, cache, extra, false)
}

/// `tail_stages`; `imm`: the MX store stage of the instruction-offset form (`mx_store_stage_imm`; whole row-mode steps only)
pub(crate) fn tail_stages_imm(b: &mut FnBuilder, cx: &RowCtx, y: RowF32, out: Out, preshuf: bool, dsts: &Dst, cache: CachePolicy, extra: &mut Vec<StageInst<'static>>, imm: bool) {
    match out {
        Out::Bf16 => {
            let Dst::Bf16(r_o) = dsts else { unreachable!() };
            extra.push(row_store_bf16_stage(b, cx, &y, (*r_o, 2 * cx.geom.n as i64), cache, false));
        }
        Out::Mx(dtype) => {
            let layout = if preshuf { ScaleLayout::AiterPreshuffle } else { ScaleLayout::Natural };
            let cfg = MxCfg::new(dtype, layout);
            let Dst::Mx(dst) = dsts else { unreachable!() };
            let (q, mx) = mx_quant_stage(b, cx, &MxIn::F32(y), cfg, false);
            extra.push(q);
            extra.push(if imm { mx_store_stage_imm(b, cx, &mx, *dst, cfg, cache) } else { mx_store_stage(b, cx, &mx, *dst, cfg, cache, false) });
        }
    }
}

pub(crate) enum Dst {
    Bf16(ValueId),
    Mx(MxDst),
}

pub(crate) fn out_dst(b: &mut FnBuilder, g: &Glue, out: Out, preshuf: bool, n: u32, p_out: &str, p_scale: &str) -> Dst {
    match out {
        Out::Bf16 => Dst::Bf16(desc_rows(b, g.p(p_out), g.m, 2 * n as i64)),
        Out::Mx(dtype) => {
            let layout = if preshuf { ScaleLayout::AiterPreshuffle } else { ScaleLayout::Natural };
            Dst::Mx(MxDst { q: desc_rows(b, g.p(p_out), g.m, q_row_bytes(dtype, n)), s: desc_scale(b, g.p(p_scale), g, layout, n) })
        }
    }
}

pub(crate) fn declare_out(b: &mut FnBuilder, a: &Abi, out: Out, preshuf: bool, n: u32, p_out: &str, p_scale: &str) {
    match out {
        Out::Bf16 => b.arg_tensor(p_out, rows_ext(a.m_off, 2 * n as i64)),
        Out::Mx(dtype) => {
            let layout = if preshuf { ScaleLayout::AiterPreshuffle } else { ScaleLayout::Natural };
            b.arg_tensor(p_out, rows_ext(a.m_off, q_row_bytes(dtype, n)));
            b.arg_tensor(p_scale, scale_ext(a, layout, n));
        }
    }
}

fn build_norm(name: &str, s: Spec, add: bool) -> Function {
    let n = s.n;
    let geom = if s.lb { RowGeom::lane_block(n) } else if s.one { RowGeom::row_solo(n, s.w) } else { RowGeom::row(n, s.w) };
    let slots = s.r;
    let mut fb = FnBuilder::new(name, geom.threads());
    let b = &mut fb;
    let quant = matches!(s.out, Out::Mx(_));
    let ptrs: &[&'static str] = match (add, quant) {
        (false, false) => &["x", "gamma", "out"],
        (true, false) => &["x", "res", "gamma", "out", "res_out"],
        (false, true) => &["x", "gamma", "q", "scale"],
        (true, true) => &["x", "res", "gamma", "q", "scale", "res_out"],
    };
    let a = abi(b, ptrs, quant && s.preshuf, true, false);
    row_grid(b, &a, mmax_for(2 * n as i64), geom.rows_per_cta() * slots, s.nt);
    for p in ["x", "res", "res_out"] {
        if ptrs.contains(&p) {
            b.arg_tensor(p, rows_ext(a.m_off, 2 * n as i64));
        }
    }
    b.arg_tensor("gamma", Ext::c(2 * n as i64));
    let (po, ps) = if quant { ("q", "scale") } else { ("out", "") };
    declare_out(b, &a, s.out, s.preshuf, n, po, ps);
    // one exchange tile per row slot (the slots' reductions never reuse a tile: no barrier between a slot's reads and the next slot's writes)
    let rs_names: Vec<String> = (0..slots).map(|i| format!("RS{i}")).collect();
    let rs = lds_for(b, &rs_names.iter().map(|x| x.as_str()).collect::<Vec<_>>(), geom.w);
    let g = glue(b, &a);
    let cx0 = RowCtx::row_mode(b, geom, g.m);
    let cxs: Vec<RowCtx> = (0..slots).map(|i| if slots == 1 { cx0 } else { cx0.row_group(b, slots, i) }).collect();
    let cache = cache_of(&s);
    let r_x = desc_rows(b, g.p("x"), g.m, 2 * n as i64);
    let dst_early = if s.pk { None } else { Some(out_dst(b, &g, s.out, s.preshuf, n, po, ps)) };
    let r_g = desc_vec(b, g.p("gamma"), 2 * n as i64);
    // gamma ONCE for every slot; loads: every slot's x (and res) first, so the later slots' loads are in flight while the earlier slots reduce
    // `_pk`: the loads and the MX stores take their step addresses as instruction offsets (`row_load_bf16_imm_stage`, `mx_store_stage_imm`)
    let imm = s.pk && !s.nt && !s.lb;
    let imm_store = imm && (0..geom.steps()).all(|i| geom.step_full(i));
    let (ld, gamma) = if imm { row_load_bf16_imm_stage(b, &cx0, "gamma", r_g, 0, 0, CachePolicy::NONE) } else { row_load_bf16_stage(b, &cx0, "gamma", RowSrc::Buffer { rsrc: r_g }, 0, 0, CachePolicy::NONE) };
    ld.emit(b);
    let mut xs = Vec::new();
    for (i, cx) in cxs.iter().enumerate() {
        let tag = if slots == 1 { String::new() } else { format!("{i}") };
        let (ld, mut x) = if imm { row_load_bf16_imm_stage(b, cx, &format!("x{tag}"), r_x, 2 * n as i64, 0, cache) } else { row_load_bf16_stage(b, cx, &format!("x{tag}"), load_src(&s, r_x, g.p("x")), 2 * n as i64, 0, cache) };
        ld.emit(b);
        if add {
            let r_r = desc_rows(b, g.p("res"), g.m, 2 * n as i64);
            let (ld, res) = row_load_bf16_stage(b, cx, "res", load_src(&s, r_r, g.p("res")), 2 * n as i64, 0, cache);
            ld.emit(b);
            let r_ro = desc_rows(b, g.p("res_out"), g.m, 2 * n as i64);
            let (add_i, r) = residual_add_stage(b, cx, &x, &res, Some((r_ro, 2 * n as i64)), cache);
            add_i.emit(b);
            x = r;
        }
        xs.push(x);
    }
    let mut invs = Vec::new();
    let mut xps = Vec::new();
    for (i, cx) in cxs.iter().enumerate() {
        let tag = if slots == 1 { String::new() } else { format!("{i}") };
        let (red, inv) = if s.pk {
            let (red, inv, xp) = rms_sumsq_pk_stage(b, cx, &xs[i], g.eps.unwrap(), 1.0 / n as f32, rs.get(i), &tag);
            xps.push(xp);
            (red, inv)
        } else {
            rms_sumsq_stage(b, cx, &xs[i], g.eps.unwrap(), 1.0 / n as f32, rs.get(i), &tag)
        };
        red.emit(b);
        invs.push(inv);
    }
    // (the output descriptors after the loads and the reduction are issued: their scalar set-up no longer delays the first load)
    let dst = match dst_early {
        Some(d) => d,
        None => out_dst(b, &g, s.out, s.preshuf, n, po, ps),
    };
    for (i, cx) in cxs.iter().enumerate() {
        let tag = if slots == 1 { String::new() } else { format!("{i}") };
        let (sc, y) = if s.pk { rms_scale_pk_stage(b, cx, &xps[i], &gamma, &invs[i], false, &tag) } else { rms_scale_stage(b, cx, &xs[i], &gamma, &invs[i], false, &tag) };
        let mut insts = vec![sc];
        tail_stages_imm(b, cx, y, s.out, s.preshuf, &dst, cache, &mut insts, imm_store);
        if s.lb {
            emit_tail_seq(b, &format!("norm{tag}"), insts);
        } else {
            emit_tail(b, &format!("norm{tag}"), insts, &[geom.steps()]);
        }
    }
    finish(fb, &s)
}

fn build_dual(name: &str, s: Spec, n1: u32, kbf16: bool) -> Function {
    let n0 = s.n;
    let mk = |n: u32| if s.one { RowGeom::row_solo(n, s.w) } else { RowGeom::row(n, s.w) };
    let (g0, g1) = (mk(n0), mk(n1));
    let mut fb = FnBuilder::new(name, g0.threads());
    let b = &mut fb;
    // ABI: the pointers, then M and eps. The `kbf16` form (7 pointers) keeps the whole segment inside the 16 preloaded dwords
    let ptrs: &[&'static str] = if kbf16 { &["x0", "x1", "g0", "g1", "q0", "s0", "k1"] } else { &["x0", "x1", "g0", "g1", "q0", "s0", "q1", "s1"] };
    let a = abi(b, ptrs, s.preshuf, true, false);
    row_grid(b, &a, mmax_for(2 * n0.max(n1) as i64), g0.rows_per_cta(), s.nt);
    b.arg_tensor("x0", rows_ext(a.m_off, 2 * n0 as i64));
    b.arg_tensor("x1", rows_ext(a.m_off, 2 * n1 as i64));
    b.arg_tensor("g0", Ext::c(2 * n0 as i64));
    b.arg_tensor("g1", Ext::c(2 * n1 as i64));
    declare_out(b, &a, s.out, s.preshuf, n0, "q0", "s0");
    if kbf16 {
        b.arg_tensor("k1", rows_ext(a.m_off, 2 * n1 as i64));
    } else {
        declare_out(b, &a, s.out, s.preshuf, n1, "q1", "s1");
    }
    let rs = lds_for(b, &["RS0", "RS1"], s.w);
    let g = glue(b, &a);
    let cache = cache_of(&s);
    let cx0 = RowCtx::row_mode(b, g0, g.m);
    let cx1 = RowCtx::row_mode(b, g1, g.m);
    let out1 = if kbf16 { Out::Bf16 } else { s.out };
    let early = if s.pk {
        None
    } else {
        let d0 = out_dst(b, &g, s.out, s.preshuf, n0, "q0", "s0");
        let d1 = if kbf16 { out_dst(b, &g, Out::Bf16, false, n1, "k1", "") } else { out_dst(b, &g, s.out, s.preshuf, n1, "q1", "s1") };
        Some((d0, d1))
    };
    let mut insts = Vec::new();
    let mut steps = Vec::new();
    // every slice's loads first, then ONE reduction stage for both statistics (one LDS exchange), then one woven tail
    let mut slices = Vec::new();
    for (k, (cx, n, px, pg)) in [(&cx0, n0, "x0", "g0"), (&cx1, n1, "x1", "g1")].into_iter().enumerate() {
        let r_x = desc_rows(b, g.p(px), g.m, 2 * n as i64);
        let r_g = desc_vec(b, g.p(pg), 2 * n as i64);
        let (ld, x) = if s.pk { row_load_bf16_imm_stage(b, cx, &format!("x{k}"), r_x, 2 * n as i64, 0, cache) } else { row_load_bf16_stage(b, cx, &format!("x{k}"), load_src(&s, r_x, g.p(px)), 2 * n as i64, 0, cache) };
        ld.emit(b);
        let (ld, gamma) = if s.pk { row_load_bf16_imm_stage(b, cx, &format!("g{k}"), r_g, 0, 0, CachePolicy::NONE) } else { row_load_bf16_stage(b, cx, &format!("g{k}"), RowSrc::Buffer { rsrc: r_g }, 0, 0, CachePolicy::NONE) };
        ld.emit(b);
        slices.push((cx, n, x, gamma));
    }
    let mut xps: Vec<RowPairs> = Vec::new();
    let (red, inv0, inv1) = if s.pk {
        let (red, inv0, inv1, p0, p1) = rms_sumsq_pair_pk_stage(b, &cx0, &slices[0].2, 1.0 / n0 as f32, &cx1, &slices[1].2, 1.0 / n1 as f32, g.eps.unwrap(), [rs.get(0), rs.get(1)]);
        xps = vec![p0, p1];
        (red, inv0, inv1)
    } else {
        rms_sumsq_pair_stage(b, &cx0, &slices[0].2, 1.0 / n0 as f32, &cx1, &slices[1].2, 1.0 / n1 as f32, g.eps.unwrap(), [rs.get(0), rs.get(1)])
    };
    red.emit(b);
    let invs = [inv0, inv1];
    // (the output descriptors after the loads and the reduction are issued: their scalar set-up no longer delays the first load)
    let (d0, d1) = match early {
        Some(d) => d,
        None => {
            let d0 = out_dst(b, &g, s.out, s.preshuf, n0, "q0", "s0");
            let d1 = if kbf16 { out_dst(b, &g, Out::Bf16, false, n1, "k1", "") } else { out_dst(b, &g, s.out, s.preshuf, n1, "q1", "s1") };
            (d0, d1)
        }
    };
    let dsts = [&d0, &d1];
    for (k, (cx, _, x, gamma)) in slices.iter().enumerate() {
        let d = dsts[k];
        let (sc, y) = if s.pk { rms_scale_pk_stage(b, cx, &xps[k], gamma, &invs[k], false, &format!("{k}")) } else { rms_scale_stage(b, cx, x, gamma, &invs[k], false, &format!("{k}")) };
        insts.push(sc);
        steps.push(cx.geom.steps());
        let before = insts.len();
        let imm_store = s.pk && !s.nt && (0..cx.geom.steps()).all(|i| cx.geom.step_full(i));
        tail_stages_imm(b, cx, y, if k == 1 { out1 } else { s.out }, s.preshuf, d, cache, &mut insts, imm_store);
        for _ in before..insts.len() {
            steps.push(cx.geom.steps());
        }
    }
    let spec: Vec<(usize, usize, usize)> = insts.iter().zip(steps.iter()).map(|(i, &st)| step_spec(i, st)).collect();
    let (wv, _) = compose("dual_norm", insts);
    wv.hoist_consts().order(step_order(&spec)).emit(b);
    finish(fb, &s)
}

fn build_swiglu(name: &str, s: Spec) -> Function {
    let d = s.n;
    let geom = if s.lb { RowGeom::tile_lb(d) } else { RowGeom::tile(d, s.tile) };
    let mut fb = FnBuilder::new(name, geom.threads());
    let b = &mut fb;
    let quant = matches!(s.out, Out::Mx(_));
    let a = abi(b, if quant { &["x", "q", "scale"] } else { &["x", "out"] }, quant && s.preshuf, false, true);
    b.ka_range(a.m_off, 1, mmax_for(4 * d as i64).min(65535));
    if let Some(ms) = a.ms_off {
        b.ka_range(ms, 1, 65535 + 31);
    }
    let waves_cta = geom.threads() / 32;
    b.grid_is(0, Ext::c(geom.tiles_per_row().div_ceil(waves_cta) as i64));
    b.grid_is(1, Ext::ka(a.m_off));
    if s.nt {
        b.sym_range("MT", 1, mmax_for(4 * d as i64).min(65535));
        b.ka_is(a.m_off, Ext::sym("MT"));
    }
    b.arg_tensor("x", rows_ext(a.m_off, 4 * d as i64));
    let (po, ps) = if quant { ("q", "scale") } else { ("out", "") };
    declare_out(b, &a, s.out, s.preshuf, d, po, ps);
    let g = glue(b, &a);
    let cx = RowCtx::tile_mode(b, geom, g.m);
    let cache = cache_of(&s);
    let load_cache = if s.snt { CachePolicy::NT } else { cache };
    let r_x = desc_rows(b, g.p("x"), g.m, 4 * d as i64);
    let src = load_src(&s, r_x, g.p("x"));
    let (ld, gate) = row_load_bf16_stage(b, &cx, "gate", src, 4 * d as i64, 0, load_cache);
    ld.emit(b);
    let (ld, up) = row_load_bf16_stage(b, &cx, "up", src, 4 * d as i64, 2 * d as i64, load_cache);
    ld.emit(b);
    let dst = out_dst(b, &g, s.out, s.preshuf, d, po, ps);
    let (sw, y) = swiglu_limit_stage(b, &cx, &gate, &up, g.lim, false);
    let mut insts = vec![sw];
    let store_cache = if s.snt { CachePolicy::NT } else { cache };
    tail_stages(b, &cx, y, s.out, s.preshuf, &dst, store_cache, &mut insts);
    if s.lb {
        emit_tail_seq(b, "swiglu", insts);
    } else {
        emit_tail(b, "swiglu", insts, &[geom.steps()]);
    }
    finish(fb, &s)
}

#[allow(dead_code)]
fn _unused(_: Opnd, _: Weaver) {}
