//! The gfx1250 hyper-connection kernels (#21, docs/g1250-moe-mhc.md), instantiated from the composable stage library `amdgpu_stage::g1250_mhc` (+ the row stages of `g1250_rows`):
//!
//! `hc_sinkhorn_mix_g1250_hc4_d<D>[_rmsnorm_mxfp8[_preshuf]]` (`D % 256 == 0`, 256 ..= 16384): the `hc = 4` residual seam of one token per 256-thread CTA (grid x = T):
//! projection of the flattened `h_in` row onto the 24 mixes, the 20-step Sinkhorn normalisation of the 4 x 4 matrix, the stream mix `h_out[c] = sum_j M[c, j] h_in[j] + post[c] sublayer_out`
//! and `x_next = sum_c pre[c] h_out[c]`; the `_rmsnorm_mxfp8` forms fuse the pre-RMSNorm of the next sublayer (`x_next * rsqrt(mean(x_next^2) + rms_eps) * gamma`) and the MXFP8 quantization
//! (E8M0 scales, natural `[T, D / 32]` or, `_preshuf`, the aiter pre-shuffled layout) instead of storing `x_next`.
//!
//! Small / medium token counts use the split form (docs/g1250-moe-mhc.md section 4.2): `hc_sinkhorn_dot_part_g1250_hc4_d<D>` (grid `(ceil(D / 512), T)`: CTA `(s, t)` reduces the 2048-element slice `s` of the
//! flattened `h_in[t]` against `hc_fn [24, 4 D]` and stores its 25 partial sums to `ws [T, S, 25]` f32) and `hc_sinkhorn_apply_g1250_hc4_d<D>[_rmsnorm_mxfp8[_preshuf]]` (grid `T`: adds the `S` partials
//! in slice order, then the same Sinkhorn / stream mix / fused norm as the full kernel, with no read of `hc_fn`): the 2 MB `hc_fn` is read by many CTAs instead of one per token. ABI of `dot_part`:
//! h_in @0, hc_fn @8, ws @16, `T` (i32) @24; of `apply`: the ABI below with `ws` (f32 `[T, S, 25]`) in place of `hc_fn` @16.
//!
//! ABI (kernarg byte offsets): h_in @0 (bf16 `[T, 4, D]`), sublayer_out @8 (bf16 `[T, D]`), hc_fn @16 (f32 `[24, 4 D]`), hc_scale @24 (f32 `[3]`), hc_base @32 (f32 `[24]`), h_out @40 (bf16 `[T, 4, D]`),
//! then `x_next` @48 (bf16 `[T, D]`) or, fused, gamma @48 (bf16 `[D]`), q @56 (fp8 `[T, D]`), q_scale @64; then `T` (i32), [`ts` (i32, the pre-shuffled scale rows: a multiple of 32 >= T)],
//! `rms_eps` (f32), `hc_eps` (f32). The `hc_fn` rows are the 4 `pre`, 4 `post` and 16 matrix mixes (`4 i + j`) in that order.

use amdgpu_dsl::{CachePolicy, DType, Ext, FnBuilder, Function, Op};
use amdgpu_stage::g1250_mega::*;
use amdgpu_stage::g1250_mhc::*;
use amdgpu_stage::g1250_rows::*;
use amdgpu_tile::mx::MxDtype;
use amdgpu_tile::shared::{Layout, LdsPlan};

use super::g1250::{abi, declare_out, desc_rows, desc_vec, emit_tail, glue, mmax_for, out_dst, row_grid, rows_ext, tail_stages, Dst, Out};

/// Which kernel of the family a name is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Form {
    /// the whole seam in one CTA per token
    Full,
    /// the split projection (`dot_part`)
    DotPart,
    /// the Sinkhorn + stream mix over the workspace partials (`apply`)
    Apply,
}

pub fn by_name(name: &str) -> Option<Function> {
    if let Some(r) = name.strip_prefix("hc_mega_wmma_g1250_hc4_d") {
        return mega_cfg(r).map(|(c, o)| build_mega(name, c, o));
    }
    if let Some(r) = name.strip_prefix("hc_sinkhorn_wmma_g1250_hc4_d") {
        return wmma_cfg(r).map(|c| build_wmma(name, c));
    }
    let (rest, form) = if let Some(r) = name.strip_prefix("hc_sinkhorn_mix_g1250_hc4_d") {
        (r, Form::Full)
    } else if let Some(r) = name.strip_prefix("hc_sinkhorn_dot_part_g1250_hc4_d") {
        (r, Form::DotPart)
    } else if let Some(r) = name.strip_prefix("hc_sinkhorn_apply_g1250_hc4_d") {
        (r, Form::Apply)
    } else {
        return None;
    };
    let (rest, preshuf) = match rest.strip_suffix("_preshuf") {
        Some(r) => (r, true),
        None => (rest, false),
    };
    let (rest, quant) = match rest.strip_suffix("_rmsnorm_mxfp8") {
        Some(r) => (r, true),
        None => (rest, false),
    };
    if preshuf && !quant || (form == Form::DotPart && quant) {
        return None;
    }
    let d: u32 = rest.parse().ok()?;
    (d % 256 == 0 && (256..=16384).contains(&d)).then(|| match form {
        Form::DotPart => build_dot_part(name, d),
        _ => build(name, d, quant, preshuf, form == Form::Apply),
    })
}

/// `hc_sinkhorn_dot_part_g1250_hc4_d<D>`: the split projection (see the module comment).
fn build_dot_part(name: &str, d: u32) -> Function {
    let splits = mhc_splits(d);
    let geom = RowGeom::tile(4 * d, 1);
    let mut fb = FnBuilder::new(name, ROW_THREADS);
    let b = &mut fb;
    let a = abi(b, &["h_in", "fn", "ws"], false, false, false);
    let dd = d as i64;
    b.ka_range(a.m_off, 1, 65535);
    b.grid_is(0, Ext::c(splits as i64));
    b.grid_is(1, Ext::ka(a.m_off));
    b.arg_tensor("h_in", rows_ext(a.m_off, 8 * dd));
    b.arg_tensor("fn", Ext::c(24 * 16 * dd));
    b.arg_tensor("ws", rows_ext(a.m_off, 100 * splits as i64));
    let mut lds = LdsPlan::new();
    let dot = lds.tile("DOT", DOT_BYTES, Layout::Linear);
    lds.commit(b);
    let g = glue(b, &a);
    let cx = RowCtx::tile_mode(b, geom, g.m);
    let slice = b.let_(Op::WorkgroupIdX);
    let r_h = desc_rows(b, g.p("h_in"), g.m, 8 * dd);
    let r_fn = desc_vec(b, g.p("fn"), 24 * 16 * dd);
    let r_ws = desc_rows(b, g.p("ws"), g.m, 100 * splits as i64);
    let (ld, h) = row_load_bf16_stage(b, &cx, "h", RowSrc::Buffer { rsrc: r_h }, 8 * dd, 0, CachePolicy::NONE);
    ld.emit(b);
    let (proj, dots) = mhc_proj_stage(b, &cx, &h, r_fn, d);
    proj.emit(b);
    let (red, sums) = mhc_reduce_stage(b, &cx, &dots, &dot);
    red.emit(b);
    mhc_ws_store_stage(b, &cx, &sums, r_ws, splits, slice).emit(b);
    fb.finish()
}

fn build(name: &str, d: u32, quant: bool, preshuf: bool, apply: bool) -> Function {
    let (geom1, geom2) = (RowGeom::row(4 * d, 8), RowGeom::row(d, 8));
    let mut fb = FnBuilder::new(name, ROW_THREADS);
    let b = &mut fb;
    // (`apply`: the 25 partial sums of the split projection `ws [T, S, 25]` take the place of `hc_fn`, same offset)
    let src = if apply { "ws" } else { "fn" };
    let ptrs: &[&'static str] = if quant { &["h_in", "sub", src, "scale", "base", "h_out", "gamma", "q", "qscale"] } else { &["h_in", "sub", src, "scale", "base", "h_out", "x_next"] };
    let a = abi(b, ptrs, quant && preshuf, true, false);
    let hc_off = a.eps_off.expect("eps") + 4;
    b.arg("hc_eps", DType::F32, hc_off, 4);
    row_grid(b, &a, mmax_for(8 * d as i64), geom2.rows_per_cta(), false);
    let dd = d as i64;
    b.arg_tensor("h_in", rows_ext(a.m_off, 8 * dd));
    b.arg_tensor("sub", rows_ext(a.m_off, 2 * dd));
    if apply {
        b.arg_tensor("ws", rows_ext(a.m_off, 100 * mhc_splits(d) as i64));
    } else {
        b.arg_tensor("fn", Ext::c(24 * 16 * dd));
    }
    b.arg_tensor("scale", Ext::c(12));
    b.arg_tensor("base", Ext::c(96));
    b.arg_tensor("h_out", rows_ext(a.m_off, 8 * dd));
    if quant {
        b.arg_tensor("gamma", Ext::c(2 * dd));
        declare_out(b, &a, Out::Mx(MxDtype::Fp8E4m3), preshuf, d, "q", "qscale");
    } else {
        b.arg_tensor("x_next", rows_ext(a.m_off, 2 * dd));
    }
    // LDS: the cross-wave exchange tile of the projection and (fused RMSNorm) the row statistic
    let mut lds = LdsPlan::new();
    let dot = (!apply).then(|| lds.tile("DOT", DOT_BYTES, Layout::Linear));
    let rs = quant.then(|| lds.tile("RS", RS_BYTES, Layout::Linear));
    lds.commit(b);
    let g = glue(b, &a);
    let hc_eps = b.let_(Op::KernargF32 { offset: hc_off });
    let cx1 = RowCtx::row_mode(b, geom1, g.m);
    let cx2 = RowCtx::row_mode(b, geom2, g.m);
    let r_h = desc_rows(b, g.p("h_in"), g.m, 8 * dd);
    let (r_sc, r_bs) = (desc_vec(b, g.p("scale"), 12), desc_vec(b, g.p("base"), 96));
    let r_sub = desc_rows(b, g.p("sub"), g.m, 2 * dd);
    let r_ho = desc_rows(b, g.p("h_out"), g.m, 8 * dd);
    // the four streams and the sublayer output of the mix (the `apply` form issues these loads before the workspace read: they do not depend on the coefficients, so their latency hides behind it)
    let load_streams = |b: &mut FnBuilder| {
        let mut hs = Vec::new();
        for c in 0..4i64 {
            let (ld, f) = row_load_bf16_stage(b, &cx2, &format!("h{c}"), RowSrc::Buffer { rsrc: r_h }, 8 * dd, 2 * dd * c, CachePolicy::NONE);
            ld.emit(b);
            hs.push(f);
        }
        let (ld, sub) = row_load_bf16_stage(b, &cx2, "sub", RowSrc::Buffer { rsrc: r_sub }, 2 * dd, 0, CachePolicy::NONE);
        ld.emit(b);
        (hs, sub)
    };
    let loaded = apply.then(|| load_streams(b));
    // 1. the sums of the flattened row's projections: the whole row's dot products reduced over the 8 waves, or (`apply`) the slice partials of the workspace
    let sums = if apply {
        let r_ws = desc_rows(b, g.p("ws"), g.m, 100 * mhc_splits(d) as i64);
        let (si, sums) = mhc_ws_sums_stage(b, &cx2, r_ws, mhc_splits(d));
        si.emit(b);
        sums
    } else {
        let r_fn = desc_vec(b, g.p("fn"), 24 * 16 * dd);
        let (ld, h) = row_load_bf16_stage(b, &cx1, "h", RowSrc::Buffer { rsrc: r_h }, 8 * dd, 0, CachePolicy::NONE);
        ld.emit(b);
        let (proj, dots) = mhc_proj_stage(b, &cx1, &h, r_fn, d);
        proj.emit(b);
        let (red, sums) = mhc_reduce_stage(b, &cx1, &dots, dot.as_ref().expect("DOT tile"));
        red.emit(b);
        sums
    };
    // 2. the coefficients (Sinkhorn)
    let (coef_i, coef) = mhc_coef_stage(b, if apply { &cx2 } else { &cx1 }, &sums, r_sc, r_bs, d, g.eps.expect("rms_eps"), hc_eps);
    coef_i.emit(b);
    // 3. the stream mix
    let (hs, sub) = match loaded {
        Some(l) => l,
        None => load_streams(b),
    };
    let (mix_i, mix) = mhc_stream_mix_stage(b, &cx2, &hs, &sub, &coef, r_ho, d, CachePolicy::NONE);
    mix_i.emit(b);
    // 4. x_next, or the fused RMSNorm + MXFP8 quantization of it
    if quant {
        let dst = out_dst(b, &g, Out::Mx(MxDtype::Fp8E4m3), preshuf, d, "q", "qscale");
        let r_g = desc_vec(b, g.p("gamma"), 2 * dd);
        let (ld, gamma) = row_load_bf16_stage(b, &cx2, "gamma", RowSrc::Buffer { rsrc: r_g }, 0, 0, CachePolicy::NONE);
        ld.emit(b);
        let (rmsi, inv) = rms_sumsq_stage(b, &cx2, &mix.xb, g.eps.expect("rms_eps"), 1.0 / d as f32, rs.as_ref(), "");
        rmsi.emit(b);
        let (sc, y) = rms_scale_stage(b, &cx2, &mix.xb, &gamma, &inv, false, "");
        let mut insts = vec![sc];
        tail_stages(b, &cx2, y, Out::Mx(MxDtype::Fp8E4m3), preshuf, &dst, CachePolicy::NONE, &mut insts);
        emit_tail(b, "mhc_norm", insts, &[geom2.steps()]);
    } else {
        let r_xn = desc_rows(b, g.p("x_next"), g.m, 2 * dd);
        row_store_bf16_stage(b, &cx2, &mix.x, (r_xn, 2 * dd), CachePolicy::NONE, true).emit(b);
    }
    fb.finish()
}

// ------------------------------------------------------------------------------------------------------------------------------ the WMMA form (BM = 16 tokens per CTA)

/// `hc_sinkhorn_wmma_g1250_hc4_d<D>[_s<SPLIT>][_rmsnorm_mxfp8[_preshuf]]`: the name after the `hc_sinkhorn_wmma_g1250_hc4_d` prefix. `D` a multiple of 256 (256 ..= 16384), `SPLIT` in {1, 2, 4, 8, 16, 32}
/// (default 1) dividing `D / 32`.
fn wmma_cfg(rest: &str) -> Option<WmmaCfg> {
    let (rest, preshuf) = match rest.strip_suffix("_preshuf") {
        Some(r) => (r, true),
        None => (rest, false),
    };
    let (rest, quant) = match rest.strip_suffix("_rmsnorm_mxfp8") {
        Some(r) => (r, true),
        None => (rest, false),
    };
    let (d, split) = match rest.split_once("_s") {
        Some((d, s)) => (d.parse::<u32>().ok()?, s.parse::<u32>().ok().filter(|s| *s >= 1)?),
        None => (rest.parse::<u32>().ok()?, 1),
    };
    let cfg = WmmaCfg { d, split, quant, preshuf };
    // (a canonical spelling only: no leading zeros, no explicit `_s1`)
    let canon = format!("{d}{}", if split > 1 { format!("_s{split}") } else { String::new() });
    cfg.valid().then_some(cfg).filter(|_| rest == canon)
}

/// The kernel of a [`WmmaCfg`]: one 256-thread CTA per (16-token tile, column split); ABI (kernarg byte offsets): h_in @0 (bf16 `[T, 4, D]`), sub @8 (bf16 `[T, D]`), fnp @16 (bf16 hi / lo packed `hc_fn`, `WmmaCfg::fn_bytes`,
/// see `docs/g1250-moe-mhc.md` section 4.3), scale @24 (f32 `[3]`), base @32 (f32 `[24]`), h_out @40, then x_next @48 or gamma @48, q @56, qscale @64; the split forms: ws and ctr (the two pointers after them: the f32 partial workspace
/// `[tiles, split, 16 x 32 + 16]` and the u32 arrival counters `[tiles, 32]`, zeroed ONCE at allocation: the kernel never resets them); then `T` (i32), [`ms`], `rms_eps`, `hc_eps`.
fn build_wmma(name: &str, cfg: WmmaCfg) -> Function {
    let d = cfg.d;
    let dd = d as i64;
    let mut fb = FnBuilder::new(name, WM_THREADS);
    let b = &mut fb;
    let mut ptrs: Vec<&'static str> = vec!["h_in", "sub", "fnp", "scale", "base", "h_out"];
    if cfg.quant {
        ptrs.extend(["gamma", "q", "qscale"]);
    } else {
        ptrs.push("x_next");
    }
    if cfg.split > 1 {
        ptrs.extend(["ws", "ctr"]);
    }
    let a = abi(b, &ptrs, cfg.quant && cfg.preshuf, true, false);
    let hc_off = a.eps_off.expect("eps") + 4;
    b.arg("hc_eps", DType::F32, hc_off, 4);
    // the split forms also take the token tile count (`ceil(T / 16)`, a host contract): the workspace / counter descriptors and extents are `tiles x bytes`
    let tiles_off = hc_off + 4;
    if cfg.split > 1 {
        b.arg("tiles", DType::I32, tiles_off, 4);
        b.ka_is(tiles_off, Ext::ka(a.m_off).ceil_div(16));
    }
    let mmax = mmax_for(8 * dd);
    b.ka_range(a.m_off, 1, mmax);
    if let Some(ms) = a.ms_off {
        b.ka_range(ms, 1, mmax + 31);
    }
    b.grid_is(0, Ext::ka(a.m_off).ceil_div(16) * Ext::c(cfg.split as i64));
    b.arg_tensor("h_in", rows_ext(a.m_off, 8 * dd));
    b.arg_tensor("sub", rows_ext(a.m_off, 2 * dd));
    b.arg_tensor("fnp", Ext::c(cfg.fn_bytes()));
    b.arg_tensor("scale", Ext::c(12));
    b.arg_tensor("base", Ext::c(96));
    b.arg_tensor("h_out", rows_ext(a.m_off, 8 * dd));
    if cfg.quant {
        b.arg_tensor("gamma", Ext::c(2 * dd));
        declare_out(b, &a, Out::Mx(MxDtype::Fp8E4m3), cfg.preshuf, d, "q", "qscale");
    } else {
        b.arg_tensor("x_next", rows_ext(a.m_off, 2 * dd));
    }
    if cfg.split > 1 {
        let ws_bytes = Ext::ka(tiles_off) * Ext::c(cfg.split as i64 * (WM_PART_BYTES + WM_PART2_BYTES));
        b.arg_tensor("ws", ws_bytes.clone());
        b.arg_tensor("ctr", Ext::ka(tiles_off) * Ext::c(WM_CTR_BYTES));
        b.buf_region("ws", "ws", Ext::c(0), ws_bytes);
        b.buf_trust("ws", "all splits of a token tile are co-resident (launch contract: tiles x split <= WGPs); every split publishes its partials with device-scope stores, a release, a ticket on a monotonically increasing counter and waits (bounded) for the whole generation before an acquire and device-scope loads");
    }
    // LDS: the cross-wave exchange (RED), the partial / total / coefficient tiles and (fused RMSNorm) the staged x_next, the sum-of-squares exchange and the row statistics
    let mut lds = LdsPlan::new();
    let red = lds.tile("RED", WM_RED_BYTES, Layout::Linear);
    let totp = (cfg.split > 1).then(|| lds.tile("TOTP", WM_TOTP_BYTES, Layout::Linear));
    let tot = lds.tile("TOT", WM_TOT_BYTES, Layout::Linear);
    let coef = lds.tile("COEF", WM_COEF_BYTES, Layout::Linear);
    let xb = cfg.quant.then(|| lds.tile("XB", cfg.xb_bytes(), Layout::Linear));
    let sqt = cfg.quant.then(|| lds.tile("SQ", WM_SQ_BYTES, Layout::Linear));
    let rs = cfg.quant.then(|| lds.tile("RS", WM_RS_BYTES, Layout::Linear));
    lds.commit(b);
    let g = glue(b, &a);
    let hc_eps = b.let_(Op::KernargF32 { offset: hc_off });
    let rms_eps = g.eps.expect("rms_eps");
    let cx = WmmaCtx::new(b, &cfg, g.m);
    let r_h = desc_rows(b, g.p("h_in"), g.m, 8 * dd);
    let r_sub = desc_rows(b, g.p("sub"), g.m, 2 * dd);
    let r_fn = desc_vec(b, g.p("fnp"), cfg.fn_bytes() as i64);
    let (r_sc, r_bs) = (desc_vec(b, g.p("scale"), 12), desc_vec(b, g.p("base"), 96));
    let r_ho = desc_rows(b, g.p("h_out"), g.m, 8 * dd);
    let (r_ws, r_ctr) = if cfg.split > 1 {
        let tiles = b.let_(Op::KernargI32 { offset: tiles_off });
        (Some(desc_rows(b, g.p("ws"), tiles, cfg.split as i64 * (WM_PART_BYTES + WM_PART2_BYTES))), Some(desc_rows(b, g.p("ctr"), tiles, WM_CTR_BYTES)))
    } else {
        (None, None)
    };
    // 1. the projection of the CTA's column slice (WMMA), the loads of the first mix task (they do not depend on the coefficients) and the exchange of the 8 waves
    let (proj, acc) = mhc_wmma_proj_stage(b, &cx, &cfg, r_h, r_fn);
    proj.emit(b);
    let (pre, first) = mhc_wmma_mix_prefetch_stage(b, &cx, &cfg, r_h, r_sub);
    pre.emit(b);
    let r_g = cfg.quant.then(|| desc_vec(b, g.p("gamma"), 2 * dd));
    let gam = match (cfg.quant && cfg.iters2() <= 2, r_g) {
        (true, Some(r_g)) => {
            let (gi, gam) = mhc_wmma_gamma_stage(b, &cx, &cfg, r_g);
            gi.emit(b);
            gam
        }
        _ => Vec::new(),
    };
    mhc_wmma_reduce_stage(b, &cx, &acc, &red, totp.as_ref().unwrap_or(&tot)).emit(b);
    // 2. the split form: the partial sums of the CTAs of the token tile (one launch: arrival counters)
    if let (Some(totp), Some(r_ws), Some(r_ctr)) = (totp.as_ref(), r_ws, r_ctr) {
        mhc_wmma_sync_stage(b, &cx, &cfg, r_ws, r_ctr, totp, &tot).emit(b);
    }
    // 3. the coefficients (Sinkhorn, DPP) and the mix
    mhc_wmma_coef_stage(b, &cx, d, if cfg.split > 1 { 2 } else { 1 }, &tot, &coef, r_sc, r_bs, rms_eps, hc_eps).emit(b);
    let nt = cfg.split == 1;
    if cfg.quant {
        let (mix, out) = mhc_wmma_mix_stage(b, &cx, &cfg, &first, &coef, r_h, r_sub, r_ho, None, xb.as_ref(), nt);
        mix.emit(b);
        let (xb, sqt, rs) = (xb.as_ref().expect("XB"), sqt.as_ref().expect("SQ"), rs.as_ref().expect("RS"));
        mhc_wmma_rms_stage(b, &cx, &cfg, out.sq.expect("sum of squares"), sqt, rs, r_ws.unwrap_or(r_h), r_ctr.unwrap_or(r_h), rms_eps).emit(b);
        let Dst::Mx(dst) = out_dst(b, &g, Out::Mx(MxDtype::Fp8E4m3), cfg.preshuf, d, "q", "qscale") else { unreachable!() };
        mhc_wmma_quant_stage(b, &cx, &cfg, xb, rs, r_g.expect("gamma"), &gam, dst.q, dst.s).emit(b);
    } else {
        let r_xn = desc_rows(b, g.p("x_next"), g.m, 2 * dd);
        let (mix, _) = mhc_wmma_mix_stage(b, &cx, &cfg, &first, &coef, r_h, r_sub, r_ho, Some(r_xn), None, nt);
        mix.emit(b);
    }
    let mut f = fb.finish();
    f.kd.push(("preload_max".into(), 30));
    f
}

// ------------------------------------------------------------------------------------------------------------------------------ the delayed seam (`mega`, one pass over h_in)

/// `hc_mega_wmma_g1250_hc4_d<D>[_s<SPLIT>][_rmsnorm_mxfp8[_preshuf]][_v256]`: the name after the `hc_mega_wmma_g1250_hc4_d` prefix (`_v256`: the low-register form, `MegaCfg::lo`).
/// Experiment forms of the delayed seam (name suffixes after the canonical name, any order): `_xr<G>` the XCD-local workgroup raster (`WmmaCtx::new_2d_xcd`, `G` = 8 the XCDs; `_xr` = `_xr8`),
/// `_m2` the relaxed scheduling mode 2 (`mode2`, `ralru`, `msbgroup`), `_xb` `kd sched_xdl_nostall`, `_sr` the scheduler options `reorder,ldshoist,limit=256`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct MegaOpts {
    xr: u32,
    m2: bool,
    xb: bool,
    sr: bool,
    a14: bool,
    bf: bool,
    k64: bool,
    nt: bool,
}

fn mega_cfg(rest: &str) -> Option<(MegaCfg, MegaOpts)> {
    let mut o = MegaOpts::default();
    let mut lo = false;
    let mut rest = rest;
    loop {
        if let Some(r) = rest.strip_suffix("_v256") {
            lo = true;
            rest = r;
        } else if let Some(r) = rest.strip_suffix("_k64") {
            o.k64 = true;
            o.bf = true;
            lo = true;
            rest = r;
        } else if let Some(r) = rest.strip_suffix("_nt") {
            o.nt = true;
            rest = r;
        } else if let Some(r) = rest.strip_suffix("_bf") {
            o.bf = true;
            rest = r;
        } else if let Some(r) = rest.strip_suffix("_m2") {
            o.m2 = true;
            rest = r;
        } else if let Some(r) = rest.strip_suffix("_xb") {
            o.xb = true;
            rest = r;
        } else if let Some(r) = rest.strip_suffix("_sr") {
            o.sr = true;
            rest = r;
        } else if let Some(r) = rest.strip_suffix("_a14") {
            o.a14 = true;
            rest = r;
        } else if let Some((r, g)) = rest.rsplit_once("_xr").filter(|(_, g)| g.chars().all(|c| c.is_ascii_digit())) {
            o.xr = if g.is_empty() { 8 } else { g.parse::<u32>().ok()? };
            rest = r;
        } else {
            break;
        }
    }
    let (rest, preshuf) = match rest.strip_suffix("_preshuf") {
        Some(r) => (r, true),
        None => (rest, false),
    };
    let (rest, quant) = match rest.strip_suffix("_rmsnorm_mxfp8") {
        Some(r) => (r, true),
        None => (rest, false),
    };
    let (d, split) = match rest.split_once("_s") {
        Some((d, s)) => (d.parse::<u32>().ok()?, s.parse::<u32>().ok().filter(|s| *s >= 1)?),
        None => (rest.parse::<u32>().ok()?, 1),
    };
    let cfg = MegaCfg { d, split, quant, preshuf, lo };
    let canon = format!("{d}{}", if split > 1 { format!("_s{split}") } else { String::new() });
    let kc = if o.k64 { 64u32 } else { 32u32 };
    let slot_b = 4 * 16 * 2 * (kc as i64 + 8);
    let ok = if o.bf {
        [1, 2, 4, 8, 16, 32].contains(&cfg.split)
            && cfg.d % 256 == 0
            && (256..=16384).contains(&cfg.d)
            && cfg.d % (kc * cfg.split) == 0
            && (!cfg.preshuf || cfg.quant)
            && (!cfg.quant || cfg.d % 128 == 0)
            && 8 * slot_b + cfg.xb_bytes() + WM_TOT_BYTES + if cfg.split > 1 { WM_TOTP_BYTES } else { 0 } <= MG_LDS_LIMIT
    } else {
        cfg.valid()
    };
    ok.then_some(cfg).filter(|_| rest == canon && (o.xr == 0 || (o.xr.is_power_of_two() && split >= o.xr && split.is_power_of_two()))).map(|c| (c, o))
}

/// The delayed-seam kernel of a [`MegaCfg`] (docs/g1250-moe-mhc.md section 4.4): one 256-thread CTA per (16-token tile, column split). ABI (kernarg byte offsets): h_in @0 (bf16 `[T, 4, D]`), sub @8 (bf16 `[T, D]`),
/// post_mix @16 (f32 `[T, 4]`), comb_mix @24 (f32 `[T, 4, 4]`, `[h][j]`), pre_mix @32 (f32 `[T, 4]`), fnp @40 (aiter `mega_mhc_shuffle_fn` bf16), scale @48 (f32 `[3]`), base @56 (f32 `[24]`), gamma @64 (bf16 `[D]`),
/// h_out @72 (bf16 `[T, 4, D]`), norm @80 (bf16 `[T, D]`), [q @88, qscale @96], next_pre (f32 `[T, 4]`), post_out (f32 `[T, 4]`), comb_out (f32 `[T, 4, 4]`), [ws, ctr]; then `T`, [`ms`], `rms_eps`, `pre_eps`,
/// `sinkhorn_eps`, `post_mult`, `norm_eps`, [`tiles`].
fn build_mega(name: &str, cfg: MegaCfg, o: MegaOpts) -> Function {
    let d = cfg.d;
    let dd = d as i64;
    let mut fb = FnBuilder::new(name, WM_THREADS);
    let b = &mut fb;
    let mut ptrs: Vec<&'static str> = vec!["h_in", "sub", "post_mix", "comb_mix", "pre_mix", "fnp", "scale", "base", "gamma", "h_out", "norm"];
    if cfg.quant {
        ptrs.extend(["q", "qscale"]);
    }
    ptrs.extend(["next_pre", "post_out", "comb_out"]);
    if cfg.split > 1 {
        ptrs.extend(["ws", "ctr"]);
    }
    let a = abi(b, &ptrs, cfg.quant && cfg.preshuf, true, false);
    let eps0 = a.eps_off.expect("eps");
    for (k, n) in ["pre_eps", "sinkhorn_eps", "post_mult", "norm_eps"].into_iter().enumerate() {
        b.arg(n, DType::F32, eps0 + 4 * (k as u32 + 1), 4);
    }
    let tiles_off = eps0 + 20;
    let mmax = mmax_for(8 * dd);
    // host contract of the tensor-data-mover forms: `M` (the rows of every tensor) is a multiple of the 16-token tile (`M = 16 MT`: pad the token count, the rows past `T` are computed and ignored),
    // which is what makes every tile origin provably inside its tensor
    if o.bf {
        b.ka_range(a.m_off, 1, mmax);
        let mt = Ext::ka(a.m_off).ceil_div(16);
        if cfg.split > 1 {
            b.arg("tiles", DType::I32, tiles_off, 4);
            b.ka_is(tiles_off, mt.clone());
        }
        if let Some(ms) = a.ms_off {
            b.ka_range(ms, 1, mmax + 31);
        }
        b.grid_is(0, Ext::c(cfg.split as i64));
        b.grid_is(1, mt);
    } else {
        b.sym_range("MT", 1, mmax / 16);
        b.ka_is(a.m_off, Ext::sym("MT") * Ext::c(16));
        if cfg.split > 1 {
            b.arg("tiles", DType::I32, tiles_off, 4);
            b.ka_is(tiles_off, Ext::sym("MT"));
        }
        if let Some(ms) = a.ms_off {
            b.ka_range(ms, 1, mmax + 31);
        }
        b.grid_is(0, Ext::c(cfg.split as i64));
        b.grid_is(1, Ext::sym("MT"));
    }
    b.arg_tensor("h_in", rows_ext(a.m_off, 8 * dd));
    b.arg_tensor("sub", rows_ext(a.m_off, 2 * dd));
    b.arg_tensor("post_mix", rows_ext(a.m_off, 16));
    b.arg_tensor("comb_mix", rows_ext(a.m_off, 64));
    b.arg_tensor("pre_mix", rows_ext(a.m_off, 16));
    b.arg_tensor("fnp", Ext::c(cfg.fn_bytes()));
    b.arg_tensor("scale", Ext::c(12));
    b.arg_tensor("base", Ext::c(96));
    b.arg_tensor("gamma", Ext::c(2 * dd));
    b.arg_tensor("h_out", rows_ext(a.m_off, 8 * dd));
    b.arg_tensor("norm", rows_ext(a.m_off, 2 * dd));
    if cfg.quant {
        declare_out(b, &a, Out::Mx(MxDtype::Fp8E4m3), cfg.preshuf, d, "q", "qscale");
    }
    b.arg_tensor("next_pre", rows_ext(a.m_off, 16));
    b.arg_tensor("post_out", rows_ext(a.m_off, 16));
    b.arg_tensor("comb_out", rows_ext(a.m_off, 64));
    if cfg.split > 1 {
        let ws_bytes = Ext::ka(tiles_off) * Ext::c(cfg.split as i64 * (WM_PART_BYTES + WM_PART2_BYTES));
        b.arg_tensor("ws", ws_bytes.clone());
        b.arg_tensor("ctr", Ext::ka(tiles_off) * Ext::c(WM_CTR_BYTES));
        b.buf_region("ws", "ws", Ext::c(0), ws_bytes);
        b.buf_trust("ws", "all splits of a token tile are co-resident (launch contract: tiles x split <= WGPs); every split publishes its partials with device-scope stores, a release, a ticket on a monotonically increasing counter and waits (bounded) for the whole generation before an acquire and device-scope loads");
    }
    let kc = if o.k64 { 64u32 } else { cfg.kc() };
    let slot_bytes = if o.k64 { 4 * 16 * 144i64 } else { cfg.slot_bytes() };
    let mut lds = LdsPlan::new();
    let (ina, inb) = if o.bf {
        (None, None)
    } else {
        let ina = lds.private("INA", cfg.in_bytes(), 8, &[]);
        let inb = if cfg.ring_slots() == 2 { lds.private("INB", cfg.in_bytes(), 8, &[]) } else { ina.clone() };
        (Some(ina), Some(inb))
    };
    let slot = lds.private("SLOT", slot_bytes, 8, &[]);
    let red = lds.tile_over("RED", MG_RED_BYTES, &[&slot]);
    let totp = (cfg.split > 1).then(|| lds.tile("TOTP", WM_TOTP_BYTES, Layout::Linear));
    let tot = lds.tile("TOT", WM_TOT_BYTES, Layout::Linear);
    let xb = lds.tile("XB", cfg.xb_bytes(), Layout::Linear);
    lds.commit(b);
    let g = glue(b, &a);
    let mut rd = |k: u32| b.let_(Op::KernargF32 { offset: eps0 + 4 * k });
    let (rms_eps, pre_eps, sink_eps, post_mult, norm_eps) = (g.eps.expect("rms_eps"), rd(1), rd(2), rd(3), rd(4));
    let wm = cfg.wm();
    let cx = if o.xr != 0 {
        let tiles = b.let_(Op::KernargI32 { offset: tiles_off });
        WmmaCtx::new_2d_xcd(b, g.m, cfg.split, tiles, o.xr)
    } else {
        WmmaCtx::new_2d(b, g.m)
    };
    let r_post = desc_rows(b, g.p("post_mix"), g.m, 16);
    let r_comb = desc_rows(b, g.p("comb_mix"), g.m, 64);
    let r_pre = desc_rows(b, g.p("pre_mix"), g.m, 16);
    let r_fn = desc_vec(b, g.p("fnp"), cfg.fn_bytes());
    let (r_sc, r_bs) = (desc_vec(b, g.p("scale"), 12), desc_vec(b, g.p("base"), 96));
    let r_g = desc_vec(b, g.p("gamma"), 2 * dd);
    let r_ho = desc_rows(b, g.p("h_out"), g.m, 8 * dd);
    let r_norm = desc_rows(b, g.p("norm"), g.m, 2 * dd);
    let r_np = desc_rows(b, g.p("next_pre"), g.m, 16);
    let r_po = desc_rows(b, g.p("post_out"), g.m, 16);
    let r_co = desc_rows(b, g.p("comb_out"), g.m, 64);
    let (r_ws, r_ctr) = if cfg.split > 1 {
        let tiles = b.let_(Op::KernargI32 { offset: tiles_off });
        (Some(desc_rows(b, g.p("ws"), tiles, cfg.split as i64 * (WM_PART_BYTES + WM_PART2_BYTES))), Some(desc_rows(b, g.p("ctr"), tiles, WM_CTR_BYTES)))
    } else {
        (None, None)
    };
    let (gcs, gc) = mega_gate_const_stage(b, &cx, r_sc, r_bs);
    gcs.emit(b);
    let (cs, coef) = mega_coef_stage_kc(b, &cx, &cfg, kc, r_post, r_comb, r_pre);
    cs.emit(b);
    let (ms, acc) = if o.bf {
        let r_hi = desc_rows(b, g.p("h_in"), g.m, 8 * dd);
        let r_sb = desc_rows(b, g.p("sub"), g.m, 2 * dd);
        mega_main_buf_stage_kc(b, &cx, &cfg, kc, &coef, r_hi, r_sb, r_ho, r_fn, &slot, &xb, cfg.split == 1, o.nt)
    } else if o.nt {
        amdgpu_stage::g1250_mega::mega_main_stage_nt(b, &cx, &cfg, &coef, g.p("h_in"), g.p("sub"), r_ho, r_fn, [ina.as_ref().unwrap(), inb.as_ref().unwrap()], &slot, &xb, cfg.split == 1, cfg.split == 1)
    } else {
        mega_main_stage(b, &cx, &cfg, &coef, g.p("h_in"), g.p("sub"), r_ho, r_fn, [ina.as_ref().unwrap(), inb.as_ref().unwrap()], &slot, &xb, cfg.split == 1)
    };
    ms.emit(b);
    mega_reduce_stage_kc(b, &cx, &cfg, kc, &acc, &red, totp.as_ref().unwrap_or(&tot)).emit(b);
    if let (Some(totp), Some(r_ws), Some(r_ctr)) = (totp.as_ref(), r_ws, r_ctr) {
        mhc_wmma_sync_stage_ex(b, &cx, &wm, r_ws, r_ctr, totp, &tot, o.bf).emit(b);
    }
    mega_gates_stage_ex(b, &cx, &cfg, &tot, &gc, r_np, r_po, r_co, rms_eps, pre_eps, sink_eps, post_mult, o.bf).emit(b);
    let quant = cfg.quant.then(|| {
        let Dst::Mx(dst) = out_dst(b, &g, Out::Mx(MxDtype::Fp8E4m3), cfg.preshuf, d, "q", "qscale") else { unreachable!() };
        (dst.q, dst.s)
    });
    mega_norm_stage_ex(b, &cx, &cfg, &xb, &tot, r_g, r_norm, quant, norm_eps, o.bf || o.nt).emit(b);
    let mut f = fb.finish();
    let strict_v256 = cfg.lo && !o.k64;
    f.kd.push(("preload_max".into(), 30));
    // the tensor descriptors are built from wave-uniform words: `scalarize` keeps their address arithmetic in SGPRs
    f.lower_opts.push("scalarize".into());
    f.lower_opts.push("scalarize2".into());
    if strict_v256 {
        // the low-register form: a compacting register allocation (the tuples of the WMMA operands and the accumulators are packed into the low 256 registers: no VGPR bank switch)
        f.lower_opts.push("racompact".into());
    }
    if o.m2 {
        if strict_v256 {
            f.lower_opts.push("mode2".into());
        } else {
            f.lower_opts.extend(["mode2".into(), "ralru".into(), "msbgroup".into()]);
        }
    }
    if o.xb {
        f.kd.push(("sched_xdl_nostall".into(), 1));
    }
    if o.sr {
        if strict_v256 {
            f.sched_opts = Some("reorder,limit=256".into());
        } else {
            let lim = if o.bf { 512 } else { 256 };
            f.sched_opts = Some(format!("reorder,ldshoist,limit={lim}"));
        }
    }
    if o.bf || o.nt {
        f.lower_opts.push("vopd".into());
        f.kd.push(("text_align".into(), 14));
        f.kd.push(("inst_pref_size".into(), -1));
    } else if o.a14 {
        f.kd.push(("text_align".into(), 14));
    }
    f
}
