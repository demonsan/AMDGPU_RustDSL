//! The gfx1250 fusion rules (`plan_for_target(.., "gfx1250")`, docs/g1250-rows.md): the op subgraphs of the row / token families that the stage-library
//! kernels of `amdgpu-kernels` (`rows::g1250`, `rope::g1250`) fuse, with the regime kernel of `crate::dispatch::g1250_*` for the launch shape.
//!
//! * `Add + RmsNorm + QuantMx(fp8 | fp4)` -> `add_rmsnorm_quant_mxfp{8,4}_g1250_*`; `RmsNorm + QuantMx` -> `rmsnorm_quant_mxfp{8,4}_g1250_*`;
//!   `Add + RmsNorm` -> `add_rmsnorm_bf16_g1250_*`
//! * `ActMul(silu, limit) + QuantMx` -> `swiglu_limit_quant_mxfp{8,4}_g1250_*`
//! * `DualRmsNorm + QuantMx + QuantMx` (the two slices) -> `dual_rmsnorm_quant_mxfp{8,4}_g1250_*`
//! * `QkNorm + Rope + KvCacheWrite(latent)` -> `qknorm_rope_kvcache_g1250_*`; `QkNorm + Rope` -> `qknorm_rope_g1250_*`
//! * `Gemm + Bias + Add` -> `gemm_*_g1250_<tile>_bias_add`; `Gemm + Bias` -> `*_bias`; `Gemm(mxfp8) + QuantMx` -> `*_qfp8` / `*_qfp4` (the GEMM epilogue stages of
//!   `amdgpu_stage::gemm::tdm_mx`, docs/g1250-gemm-compose.md); a single `Gemm` (`mxfp8` | `a8w4` | `mxfp4` | `bf16` | `bf16_router`) -> the S / M / L kernel of
//!   `dispatch::g1250_gemm_config_epi` (+ `gemm_splitk_reduce_g1250_s<S>`); a single `BatchedGemm` -> `dispatch::g1250_bmm_kernel`
//!
//! * `MlaAttention` -> `mla_decode_g1250_*` / `mla_decode_sparse_g1250_*` (+ `mla_reduce_g1250_d512_s<S>` when split); `Attention` (192 / 128-wide) -> `mla_prefill_g1250_*`; `CompressKv` -> `fused_compress_kv_g1250_*`
//!   (docs/g1250-mla-v4.md)
//!
//! * the DSA indexer (docs/g1250-indexer.md): `PagedMqaLogits` -> `paged_mqa_logits_g1250_*` (`dispatch::g1250_mqa_logits_kernel`: `_s` / base / `_rowgrp`); `TopkPerRow` -> `topk_per_row_g1250_*`
//!   (`g1250_topk_per_row_kernel`); `Argmax` -> `argmax_bf16_g1250_v<V>`; `RotateQuant` -> `rotate_quant_g1250_*` (`g1250_rotate_quant_kernel`), and `Rope(inverse) + RotateQuant` -> the
//!   `_invrope` kernel
//!
//! * the MoE and hyper-connection ops (docs/g1250-moe-mhc.md): `MoeGate` -> `moe_fused_gate_g1250_*` (`dispatch::g1250_moe_gate_kernel`); `FusedMoE` -> the sort + quantizing scatter + grouped stage 1 / 2 [+ combine]
//!   launch of `dispatch::g1250_moe_plan_ex` with its workspaces; `HcSinkhornMix` -> `hc_sinkhorn_mix_g1250_hc4_*`, and `HcSinkhornMix + RmsNorm + QuantMx(mxfp8)` -> the fused `_rmsnorm_mxfp8[_preshuf]` kernel
//!
//! Op attributes: `QuantMx`: `to` = `mxfp8` | `mxfp4` (default `mxfp4`), `layout` = `natural` | `preshuffle` (the aiter pre-shuffled scales);
//! `ActMul`: `act` = `silu`, `limit` (a JSON string, e.g. `"10.0"`; absent = no clamp, passed to the kernel as `+inf`); `KvCacheWrite`: `latent` = true
//! (the fused kernel writes the single K / latent cache: `value_cache` is unused), the cache dtype `bf16` | `fp8` | `mxfp4` selects the format.

use super::rules::{dt, eps, last, launch, need, p_int, p_str, quant_to, rows, style, R};
use super::{KStep, Launch, ModelGraph, OpKind, Rule, Step};
use crate::dispatch;
use crate::opgraph::json::Json;

/// The rows the launch shape has (an unbound symbolic row count plans as a Medium launch).
fn m_of(g: &ModelGraph, t: &str) -> u64 {
    rows(g, t).map(|r| r.max(1) as u64).unwrap_or(dispatch::G1250_SMALL_M + 1)
}

fn mx_dtype(g: &ModelGraph, q: usize) -> R<&'static str> {
    match g.ops[q].attr_str("to").unwrap_or("mxfp4") {
        "mxfp8" | "fp8" => Ok("mxfp8"),
        "mxfp4" | "fp4" => Ok("mxfp4"),
        t => Err(format!("quant_mx to {t} (mxfp8 | mxfp4)")),
    }
}

fn preshuf(g: &ModelGraph, q: usize) -> R<bool> {
    match g.ops[q].attr_str("layout").unwrap_or("natural") {
        "natural" => Ok(false),
        "preshuffle" | "preshuf" => Ok(true),
        l => Err(format!("quant_mx layout {l} (natural | preshuffle)")),
    }
}

fn mx_params(g: &ModelGraph, q: usize, base: Vec<(String, Json)>) -> R<Vec<(String, Json)>> {
    let mut p = base;
    p.push(p_str("to", mx_dtype(g, q)?));
    p.push(p_str("layout", if preshuf(g, q)? { "preshuffle" } else { "natural" }));
    Ok(p)
}

pub static FUSED_1250: &[Rule] = &[
    Rule {
        name: "gemm+bias+add.g1250",
        steps: &[Step { kind: OpKind::Gemm, links: &[] }, Step { kind: OpKind::Bias, links: &[(0, 0)] }, Step { kind: OpKind::Add, links: &[(0, 0)] }],
        exposes: &[],
        plan: |g, m| {
            let (b, a) = (&g.ops[m[1]], &g.ops[m[2]]);
            let mut l = gemm_launch(g, m, "bias_add", "gemm+bias+add.g1250")?;
            dt(g, &b.ins[1], "bf16")?;
            dt(g, &a.ins[1], "bf16")?;
            dt(g, &a.outs[0], "bf16")?;
            need(g.shape(&a.ins[1])? == g.shape(&a.outs[0])?, || "the residual must be [M, N] like the GEMM output".into())?;
            l.bind.retain(|(k, _)| *k != "out");
            l.bind.extend([("out", a.outs[0].clone()), ("bias", b.ins[1].clone()), ("res", a.ins[1].clone())]);
            Ok(l)
        },
    },
    Rule {
        name: "gemm+bias.g1250",
        steps: &[Step { kind: OpKind::Gemm, links: &[] }, Step { kind: OpKind::Bias, links: &[(0, 0)] }],
        exposes: &[],
        plan: |g, m| {
            let b = &g.ops[m[1]];
            let mut l = gemm_launch(g, m, "bias", "gemm+bias.g1250")?;
            dt(g, &b.ins[1], "bf16")?;
            dt(g, &b.outs[0], "bf16")?;
            l.bind.retain(|(k, _)| *k != "out");
            l.bind.extend([("out", b.outs[0].clone()), ("bias", b.ins[1].clone())]);
            Ok(l)
        },
    },
    Rule {
        name: "gemm+quant_mx.g1250",
        steps: &[Step { kind: OpKind::Gemm, links: &[] }, Step { kind: OpKind::QuantMx, links: &[(0, 0)] }],
        exposes: &[],
        plan: |g, m| {
            let q = &g.ops[m[1]];
            need(!preshuf(g, m[1])?, || "the GEMM epilogue writes the natural scale layout".into())?;
            let epi = if mx_dtype(g, m[1])? == "mxfp8" { "qfp8" } else { "qfp4" };
            let mut l = gemm_launch(g, m, epi, "gemm+quant_mx.g1250")?;
            l.bind.retain(|(k, _)| *k != "out");
            l.bind.extend([("q", q.outs[0].clone()), ("scale", q.outs[1].clone())]);
            l.params.push(p_str("to", mx_dtype(g, m[1])?));
            Ok(l)
        },
    },
    Rule {
        name: "add+rmsnorm+quant_mx.g1250",
        steps: &[Step { kind: OpKind::Add, links: &[] }, Step { kind: OpKind::RmsNorm, links: &[(0, 0)] }, Step { kind: OpKind::QuantMx, links: &[(0, 0)] }],
        exposes: &[(0, 0)],
        plan: |g, m| {
            let (a, n, q) = (&g.ops[m[0]], &g.ops[m[1]], &g.ops[m[2]]);
            dt(g, &a.ins[0], "bf16")?;
            let nn = last(g, &a.ins[0])?;
            let k = dispatch::g1250_add_rmsnorm_quant_kernel(m_of(g, &a.ins[0]), nn as u64, mx_dtype(g, m[2])?, preshuf(g, m[2])?).ok_or(format!("row width {nn} outside the gfx1250 row kernels (a multiple of 256)"))?;
            let bind = vec![("x", a.ins[0].clone()), ("res", a.ins[1].clone()), ("gamma", n.ins[1].clone()), ("q", q.outs[0].clone()), ("scale", q.outs[1].clone()), ("res_out", a.outs[0].clone())];
            Ok(launch("add+rmsnorm+quant_mx.g1250", g, m, vec![k], "add_rmsnorm_quant_mx_g1250", bind, mx_params(g, m[2], eps(g, m[1]))?))
        },
    },
    Rule {
        name: "qknorm+rope+kvcache.g1250",
        steps: &[Step { kind: OpKind::QkNorm, links: &[] }, Step { kind: OpKind::Rope, links: &[(0, 0)] }, Step { kind: OpKind::KvCacheWrite, links: &[(0, 0)] }],
        exposes: &[],
        plan: |g, m| {
            let (n, r, c) = (&g.ops[m[0]], &g.ops[m[1]], &g.ops[m[2]]);
            need(c.attr_bool("latent").unwrap_or(false), || "the gfx1250 fused kernel writes the single K / latent cache (kvcache_write attr `latent`)".into())?;
            dt(g, &n.ins[0], "bf16")?;
            let (h, dn, dr) = head_dims(g, &n.ins[0])?;
            let cache = match g.dtype(&c.ins[3]) {
                "bf16" => "bf16",
                "fp8" => "fp8",
                "mxfp4" => "mxfp4",
                d => return Err(format!("key cache dtype {d} (bf16 | fp8 | mxfp4)")),
            };
            let st = style(g, m[1])?;
            let tokens = g.shape(&n.ins[0])?[0].max(1) as u64;
            let k = dispatch::g1250_qknorm_rope_cache_kernel_t(st, cache, h as u64, dn as u64, dr as u64, tokens).ok_or(format!("head shape H {h}, D_nope {dn}, D_rope {dr} outside the gfx1250 fused kernel"))?;
            let mut params = eps(g, m[0]);
            params.push(p_str("style", st));
            params.push(p_str("cache", cache));
            if cache == "fp8" {
                params.push(("k_scale".into(), c.attr("k_scale").cloned().ok_or("an fp8 cache needs the static `k_scale` attribute")?));
            }
            let mut bind = vec![("k", n.ins[0].clone()), ("positions", r.ins[1].clone()), ("cos_sin", r.ins[2].clone()), ("gamma", n.ins[1].clone()), ("key_cache", c.ins[3].clone()), ("slot_mapping", c.ins[2].clone())];
            if cache == "mxfp4" {
                bind.push(("key_scale", c.outs.first().cloned().ok_or("an mxfp4 cache writes its E8M0 scales (one output)")?));
            }
            Ok(launch("qknorm+rope+kvcache.g1250", g, m, vec![k], "qknorm_rope_kvcache_g1250", bind, params))
        },
    },
    Rule {
        name: "add+rmsnorm.g1250",
        steps: &[Step { kind: OpKind::Add, links: &[] }, Step { kind: OpKind::RmsNorm, links: &[(0, 0)] }],
        exposes: &[(0, 0)],
        plan: |g, m| {
            let (a, n) = (&g.ops[m[0]], &g.ops[m[1]]);
            dt(g, &a.ins[0], "bf16")?;
            let nn = last(g, &a.ins[0])?;
            let k = dispatch::g1250_rmsnorm_kernel(m_of(g, &a.ins[0]), nn as u64, true).ok_or(format!("row width {nn} outside the gfx1250 row kernels (a multiple of 256)"))?;
            let bind = vec![("x", a.ins[0].clone()), ("res", a.ins[1].clone()), ("gamma", n.ins[1].clone()), ("out", n.outs[0].clone()), ("res_out", a.outs[0].clone())];
            Ok(launch("add+rmsnorm.g1250", g, m, vec![k], "add_rmsnorm_g1250", bind, eps(g, m[1])))
        },
    },
    Rule {
        name: "rmsnorm+quant_mx.g1250",
        steps: &[Step { kind: OpKind::RmsNorm, links: &[] }, Step { kind: OpKind::QuantMx, links: &[(0, 0)] }],
        exposes: &[],
        plan: |g, m| {
            let (n, q) = (&g.ops[m[0]], &g.ops[m[1]]);
            dt(g, &n.ins[0], "bf16")?;
            let nn = last(g, &n.ins[0])?;
            let k = dispatch::g1250_rmsnorm_quant_kernel(m_of(g, &n.ins[0]), nn as u64, mx_dtype(g, m[1])?, preshuf(g, m[1])?).ok_or(format!("row width {nn} outside the gfx1250 row kernels (a multiple of 256)"))?;
            let bind = vec![("x", n.ins[0].clone()), ("gamma", n.ins[1].clone()), ("q", q.outs[0].clone()), ("scale", q.outs[1].clone())];
            Ok(launch("rmsnorm+quant_mx.g1250", g, m, vec![k], "rmsnorm_quant_mx_g1250", bind, mx_params(g, m[1], eps(g, m[0]))?))
        },
    },
    Rule {
        name: "act_mul.swiglu_limit+quant_mx.g1250",
        steps: &[Step { kind: OpKind::ActMul, links: &[] }, Step { kind: OpKind::QuantMx, links: &[(0, 0)] }],
        exposes: &[],
        plan: |g, m| {
            let (a, q) = (&g.ops[m[0]], &g.ops[m[1]]);
            need(a.attr_str("act").unwrap_or("silu") == "silu", || format!("act {} (the gfx1250 fused kernel is silu)", a.attr_str("act").unwrap_or("")))?;
            dt(g, &a.ins[0], "bf16")?;
            let d = last(g, &a.ins[0])? / 2;
            let k = dispatch::g1250_swiglu_quant_kernel(m_of(g, &a.ins[0]), d as u64, mx_dtype(g, m[1])?, preshuf(g, m[1])?).ok_or(format!("width {d} outside the gfx1250 swiglu kernels (a multiple of 256, M <= 65535)"))?;
            let bind = vec![("x", a.ins[0].clone()), ("q", q.outs[0].clone()), ("scale", q.outs[1].clone())];
            Ok(launch("act_mul.swiglu_limit+quant_mx.g1250", g, m, vec![k], "swiglu_limit_quant_mx_g1250", bind, mx_params(g, m[1], limit_param(g, m[0]))?))
        },
    },
    Rule {
        name: "rope_inverse+rotate_quant.g1250",
        steps: &[Step { kind: OpKind::Rope, links: &[] }, Step { kind: OpKind::RotateQuant, links: &[(0, 0)] }],
        exposes: &[],
        plan: |g, m| {
            let (r, q) = (&g.ops[m[0]], &g.ops[m[1]]);
            need(r.attr_bool("inverse").unwrap_or(false), || "the fused rotate kernel applies the INVERSE RoPE (rope attr `inverse`)".into())?;
            need(style(g, m[0])? == "neox", || "the fused rotate kernel is NeoX".into())?;
            let (t, h) = rotate_dims(g, &r.ins[0])?;
            let k = dispatch::g1250_rotate_quant_kernel(t, h, mx_dtype(g, m[1])?, true).ok_or(format!("rotate_quant: {h} heads (1 / 16 / 32 / 64) of 128 outside the gfx1250 kernels"))?;
            let bind = vec![("x", r.ins[0].clone()), ("q", q.outs[0].clone()), ("scale", q.outs[1].clone()), ("positions", r.ins[1].clone()), ("cos_sin", r.ins[2].clone())];
            Ok(launch("rope_inverse+rotate_quant.g1250", g, m, vec![k], "rotate_quant_g1250", bind, vec![p_str("to", mx_dtype(g, m[1])?), ("invrope".into(), Json::Bool(true))]))
        },
    },
    Rule {
        name: "qknorm+rope.g1250",
        steps: &[Step { kind: OpKind::QkNorm, links: &[] }, Step { kind: OpKind::Rope, links: &[(0, 0)] }],
        exposes: &[],
        plan: |g, m| {
            let (n, r) = (&g.ops[m[0]], &g.ops[m[1]]);
            dt(g, &n.ins[0], "bf16")?;
            let (h, dn, dr) = head_dims(g, &n.ins[0])?;
            let st = style(g, m[1])?;
            let k = dispatch::g1250_qknorm_rope_cache_kernel(st, "none", h as u64, dn as u64, dr as u64).ok_or(format!("head shape H {h}, D_nope {dn}, D_rope {dr} outside the gfx1250 fused kernel"))?;
            let mut params = eps(g, m[0]);
            params.push(p_str("style", st));
            let bind = vec![("x", n.ins[0].clone()), ("out", r.outs[0].clone()), ("positions", r.ins[1].clone()), ("cos_sin", r.ins[2].clone()), ("gamma", n.ins[1].clone())];
            Ok(launch("qknorm+rope.g1250", g, m, vec![k], "qknorm_rope_g1250", bind, params))
        },
    },
];

/// The `[M, N]` (rows, columns) of a GEMM output tensor.
fn mn_of(g: &ModelGraph, t: &str) -> R<(u64, u64)> {
    let c = g.shape(t)?;
    need(c.len() == 2, || format!("`{t}` must be [M, N]"))?;
    Ok((c[0] as u64, c[1] as u64))
}

/// Checks an E8M0 scale input `sc_in` of `consumer`: requires `dtype == u8`, returns `Ok(true)` when produced at the exact E8M0 scale output slot of an
/// in-graph op that writes `Natural` scales (`QuantMx(natural)` out 1, `RotateQuant` out 1, `CompressKv(to="fp8")` out 1, `KvCacheWrite(mxfp4)` out 0),
/// `Ok(false)` when it is an external `u8` graph input, and `Err` when produced at a data output slot, by `QuantMx(preshuffle)`, or by a non-E8M0 op.
fn e8m0_producer_is_natural(g: &ModelGraph, sc_in: &str, consumer: &str) -> R<bool> {
    dt(g, sc_in, "u8")?;
    let Some((qi, pr, out_idx)) = g.ops.iter().enumerate().find_map(|(qi, pr)| pr.outs.iter().position(|o| o == sc_in).map(|oi| (qi, pr, oi))) else {
        return Ok(false);
    };
    match (pr.kind, out_idx) {
        (OpKind::QuantMx, 1) => {
            if preshuf(g, qi)? {
                return Err(format!("quant_mx `layout = preshuffle` writes AiterPreshuffle scales, which {consumer} cannot read directly; use `layout = natural`"));
            }
            Ok(true)
        }
        (OpKind::RotateQuant, 1) => Ok(true),
        (OpKind::CompressKv, 1) if pr.attr_str("to") == Some("fp8") => Ok(true),
        (OpKind::KvCacheWrite, 0) if pr.ins.get(3).and_then(|c| Some(g.dtype(c) == "mxfp4")).unwrap_or(false) => Ok(true),
        (other, oi) => Err(format!("{consumer} scale input `{sc_in}` comes from `{other:?}` output #{oi}, which is not an E8M0 MX scale tensor")),
    }
}

/// The GEMM launch of the `Gemm` op `m[0]` with the epilogue `epi` (`""` | `bias` | `bias_add` | `qfp8` | `qfp4`): the kernel of `dispatch::g1250_gemm_config_epi` (+ the split-K reduce kernel with its
/// workspace), the operand bindings. The fused rules replace the `out` binding with their own outputs.
fn gemm_launch(g: &ModelGraph, m: &[usize], epi: &str, rule: &'static str) -> R<Launch> {
    let o = &g.ops[m[0]];
    let kind = o.attr_str("kind").unwrap_or("bf16");
    // the GEMM output [M, N] (the fused rules' final output has the same shape)
    let (mm, nn) = mn_of(g, &o.outs[0])?;
    // K in elements: the packed FP4 activations of `mxfp4` hold two per byte
    let kk = last(g, &o.ins[0])? as u64 * if kind == "mxfp4" { 2 } else { 1 };
    let scaled = matches!(kind, "mxfp8" | "a8w4" | "mxfp4");
    need(if scaled { o.ins.len() == 4 } else { o.ins.len() == 2 }, || format!("gemm {kind}: {}", if scaled { "a, b, a_scale, b_scale" } else { "a, b" }))?;
    let mut prod_nat = false;
    if scaled {
        for sc_in in [&o.ins[2], &o.ins[3]] {
            prod_nat |= e8m0_producer_is_natural(g, sc_in, "gfx1250 gemm")?;
        }
    }
    let req_ssh = match o.attr_str("scale_layout") {
        Some("natural") => Some(false),
        Some("kshuffled" | "ssh") => {
            need(!prod_nat, || "gemm scale_layout `kshuffled` cannot consume `natural` scales from upstream quant_mx / rotate_quant".into())?;
            Some(true)
        }
        Some("preshuffle" | "preshuf") => {
            return Err("gemm scale_layout `preshuffle` (aiter e8m0_shuffle) is incompatible with gfx1250 GEMM kernels; use `natural` or `kshuffled`".into());
        }
        Some(l) => return Err(format!("gemm scale_layout {l} (natural | kshuffled)")),
        None => prod_nat.then_some(false),
    };
    let allow_ssh = req_ssh.unwrap_or(true);
    let allow_atomic = o.attr_bool("allow_atomic").unwrap_or(false) || o.attr_int("allow_atomic") == Some(1);
    let p = dispatch::g1250_gemm_config_epi_opts(kind, epi, mm, nn, kk, g.cus, allow_atomic, allow_ssh).ok_or(format!("gemm kind `{kind}` (mxfp8 | a8w4 | mxfp4 | bf16 | bf16_router) with epilogue `{epi}` and shape M {mm}, N {nn}, K {kk} is outside the gfx1250 kernels (N % 128 == 0, K a multiple of the slot's K)"))?;
    if scaled {
        if let Some(want_ssh) = req_ssh {
            need(p.scales_shuffled == want_ssh, || {
                format!("gemm {kind} M {mm}, N {nn}, K {kk} selected `{}` (scales_shuffled={}), incompatible with requested scale_layout (scales_shuffled={want_ssh})", p.kernel, p.scales_shuffled)
            })?;
        }
    }
    // the router GEMV writes f32 logits (or bf16 with the `_bf16` form); every GEMM kernel writes bf16
    let router = p.regime == dispatch::GemmRegime::Router;
    let odt = g.dtype(&o.outs[0]);
    need(if router { odt == "f32" || odt == "bf16" } else { odt == "bf16" }, || format!("`{}` is {odt} (the gfx1250 GEMM writes bf16, the router GEMV f32 or bf16)", o.outs[0]))?;
    let mut bind = vec![("a", o.ins[0].clone()), ("b", o.ins[1].clone()), ("out", o.outs[0].clone())];
    if scaled {
        bind.push(("a_scale", o.ins[2].clone()));
        bind.push(("b_scale", o.ins[3].clone()));
    }
    let kernel = if router && odt == "bf16" { format!("{}_bf16", p.kernel) } else { p.kernel.clone() };
    let mut kernels = Vec::new();
    if let Some(z) = &p.zero {
        kernels.push(z.clone());
    }
    kernels.push(kernel.clone());
    let mut params = vec![p_str("kind", kind), p_str("kernel", &kernel), p_int("splits", p.splits as i64), p_int("K", kk as i64), p_str("regime", &format!("{:?}", p.regime))];
    if p.tile != (0, 0) {
        params.push(p_str("tile", &format!("{}x{}", p.tile.0, p.tile.1)));
    }
    if p.b_preshuffled {
        params.push(("b_preshuffled".into(), Json::Bool(true)));
    }
    if p.scales_shuffled {
        params.push(("scales_shuffled".into(), Json::Bool(true)));
    }
    if p.persistent {
        params.push(("persistent".into(), Json::Bool(true)));
    }
    let mut ws = Vec::new();
    let mut steps = Vec::new();
    if let Some(z) = &p.zero {
        params.push(p_str("zero", z));
        let ins: Vec<String> = o.ins.clone();
        steps = vec![
            KStep { kernel: z.clone(), reads: Vec::new(), writes: vec![o.outs[0].clone()] },
            KStep { kernel: p.kernel.clone(), reads: ins, writes: vec![o.outs[0].clone()] },
        ];
    } else if let Some(r) = &p.reduce {
        kernels.push(r.clone());
        params.push(p_str("reduce", r));
        ws.push(("gemm_splitk".to_string(), p.splits as i64 * mm as i64 * nn as i64 * 4));
        let ins: Vec<String> = o.ins.clone();
        steps = vec![KStep { kernel: p.kernel.clone(), reads: ins, writes: vec!["gemm_splitk".into()] }, KStep { kernel: r.clone(), reads: vec!["gemm_splitk".into()], writes: vec![o.outs[0].clone()] }];
    }
    if p.shipped_f4 {
        params.push(("shipped_f4".into(), Json::Bool(true)));
    }
    let py = if router { "router_gemv_g1250" } else { "gemm_g1250" };
    let mut l = launch(rule, g, m, kernels, py, bind, params);
    if router {
        l.bind = vec![("x", o.ins[0].clone()), ("w", o.ins[1].clone()), ("out", o.outs[0].clone())];
    }
    l.workspaces = ws;
    l.steps = steps;
    Ok(l)
}

/// The batched GEMM launch of the `BatchedGemm` op `i`.
fn bmm_launch(g: &ModelGraph, i: usize) -> R<Launch> {
    let o = &g.ops[i];
    let kind = o.attr_str("kind").unwrap_or("bf16");
    let c = g.shape(&o.outs[0])?;
    need(c.len() == 3, || "bmm: c [B, M, N]".into())?;
    let (b, mm, nn) = (c[0] as u64, c[1] as u64, c[2] as u64);
    dt(g, &o.outs[0], "bf16")?;
    let kk = last(g, &o.ins[0])? as u64;
    let scaled = kind == "mxfp8";
    need(if scaled { o.ins.len() == 4 } else { o.ins.len() == 2 }, || format!("bmm {kind}: {}", if scaled { "a, b, a_scale, b_scale" } else { "a, b" }))?;
    if scaled {
        for sc_in in [&o.ins[2], &o.ins[3]] {
            e8m0_producer_is_natural(g, sc_in, "gfx1250 bmm")?;
        }
        if let Some(l) = o.attr_str("scale_layout") {
            need(l == "natural", || format!("bmm scale_layout `{l}` unsupported (gfx1250 bmm reads `natural` scales only)"))?;
        }
    }
    let name = dispatch::g1250_bmm_kernel(kind, b, mm, nn, kk).ok_or(format!("bmm kind `{kind}` (mxfp8 | bf16) with B {b}, M {mm}, N {nn}, K {kk} is outside the gfx1250 kernels (B <= 128, M <= 2048, N % 128 == 0)"))?;
    let mut bind = vec![("a", o.ins[0].clone()), ("b", o.ins[1].clone()), ("out", o.outs[0].clone())];
    if scaled {
        bind.push(("a_scale", o.ins[2].clone()));
        bind.push(("b_scale", o.ins[3].clone()));
    }
    let params = vec![p_str("kind", kind), p_int("batch", b as i64), p_int("K", kk as i64)];
    Ok(launch("bmm.g1250", g, &[i], vec![name], "bmm_g1250", bind, params))
}

/// `[T, H, D]` -> (H, D_nope, D_rope = 64).
fn head_dims(g: &ModelGraph, t: &str) -> R<(i64, i64, i64)> {
    let s = g.shape(t)?;
    need(s.len() == 3, || format!("`{t}` must be [T, H, D]"))?;
    need(s[2] >= 64, || format!("head width {} is narrower than the 64 rotary elements", s[2]))?;
    Ok((s[1], s[2] - 64, 64))
}

/// The `limit` attribute of an `ActMul` as a plan parameter (`inf` when absent).
fn limit_param(g: &ModelGraph, a: usize) -> Vec<(String, Json)> {
    vec![("limit".to_string(), g.ops[a].attr("limit").cloned().unwrap_or(Json::Str("inf".into())))]
}

/// The dual RMSNorm fusion: `DualRmsNorm(x0, g0, x1, g1) -> (y0, y1)` whose two outputs are each quantized by a `QuantMx` of the same format and layout.
/// Returns (the covered ops, their launch) for every match, or the reasons a candidate was rejected.
pub fn match_dual(g: &ModelGraph, covered: &[bool]) -> (Vec<(Vec<usize>, Launch)>, Vec<(String, String)>) {
    let mut out = Vec::new();
    let mut rej = Vec::new();
    for (i, o) in g.ops.iter().enumerate() {
        if o.kind != OpKind::DualRmsNorm || covered[i] {
            continue;
        }
        let quant_of = |t: &str| -> Option<usize> {
            let c = g.consumers(t);
            (c.len() == 1 && !g.is_output(t) && g.ops[c[0].0].kind == OpKind::QuantMx && !covered[c[0].0]).then(|| c[0].0)
        };
        let (Some(q0), Some(q1)) = (quant_of(&o.outs[0]), quant_of(&o.outs[1])) else {
            rej.push((o.id.clone(), "dual_rmsnorm: each output must be read by one quant_mx and nothing else".to_string()));
            continue;
        };
        let res: R<Launch> = (|| {
            dt(g, &o.ins[0], "bf16")?;
            dt(g, &o.ins[2], "bf16")?;
            let (t0, t1) = (mx_dtype(g, q0)?, mx_dtype(g, q1)?);
            let (p0, p1) = (preshuf(g, q0)?, preshuf(g, q1)?);
            need(t0 == t1 && p0 == p1, || "the two quant_mx ops differ in format / layout".into())?;
            let (n0, n1) = (last(g, &o.ins[0])?, last(g, &o.ins[2])?);
            need(rows(g, &o.ins[0])? == rows(g, &o.ins[2])?, || "the two slices have different row counts".into())?;
            let k = dispatch::g1250_dual_rmsnorm_quant_kernel(m_of(g, &o.ins[0]), n0 as u64, n1 as u64, t0, p0).ok_or(format!("slice widths {n0} / {n1} outside the gfx1250 row kernels (multiples of 256)"))?;
            let bind = vec![
                ("x0", o.ins[0].clone()),
                ("g0", o.ins[1].clone()),
                ("x1", o.ins[2].clone()),
                ("g1", o.ins[3].clone()),
                ("q0", g.ops[q0].outs[0].clone()),
                ("s0", g.ops[q0].outs[1].clone()),
                ("q1", g.ops[q1].outs[0].clone()),
                ("s1", g.ops[q1].outs[1].clone()),
            ];
            let m = [i, q0, q1];
            Ok(launch("dual_rmsnorm+quant_mx.g1250", g, &m, vec![k], "dual_rmsnorm_quant_mx_g1250", bind, mx_params(g, q0, eps(g, i))?))
        })();
        match res {
            Ok(l) => out.push((vec![i, q0, q1], l)),
            Err(why) => rej.push((o.id.clone(), why)),
        }
    }
    (out, rej)
}

/// The absorbed-MLA decode launch (`MlaAttention`): `q [B, H, 576]` fp8; dense: `kv_cache [NP, 64, 576]`, `block_table [B, pages]`, `context_lens`; with the attribute
/// `sparse`: `kv [T, 576]`, `topk_idx [B, K_top]` (K_top a multiple of 64) and, with `swa`, the sliding-window pool as the fourth input. The kernel, split count and reduce from
/// `dispatch::g1250_mla_decode_plan_ex`; the split partials go through the `mla_po` / `mla_plse` workspaces (`O [B, S, H, 512]` f32, `LSE [B, S, H]` f32).
fn mla_1250(g: &ModelGraph, i: usize) -> R<Launch> {
    let o = &g.ops[i];
    let sparse = o.attr_bool("sparse").unwrap_or(false);
    let two_src = o.attr_bool("swa").unwrap_or(false);
    need(!two_src || sparse, || "`swa` needs the sparse form".into())?;
    dt(g, &o.ins[0], "fp8")?;
    dt(g, &o.ins[1], "fp8")?;
    dt(g, &o.outs[0], "bf16")?;
    let q = g.shape(&o.ins[0])?;
    need(q.len() == 3 && q[2] == 576, || "mla_attention: q [B, H, 576]".into())?;
    let (b, h) = (q[0], q[1]);
    need(g.shape(&o.outs[0])? == vec![b, h, 512], || "mla_attention: out [B, H, 512]".into())?;
    let ctx = if sparse {
        let t = g.shape(&o.ins[2])?;
        need(t.len() == 2 && t[0] == b && (64..=2048).contains(&t[1]) && t[1] % 64 == 0, || "sparse mla_attention: topk_idx [B, K_top] with K_top a multiple of 64 in 64 ..= 2048".into())?;
        if two_src {
            let swa = g.shape(&o.ins[3])?;
            need(swa.len() == 3 && swa[0] == b && swa[2] == 576 && (1..=65536 - t[1]).contains(&swa[1]), || "two-source sparse mla_attention: aux [B, swa_cap, 576] with 1 <= swa_cap <= 65536 - K_top".into())?;
            ((t[1] + swa[1]) as u64).div_ceil(64).saturating_mul(64).min(65536)
        } else {
            t[1] as u64
        }
    } else {
        let kv = g.shape(&o.ins[1])?;
        need(kv.len() == 3 && kv[1] == 64 && kv[2] == 576, || "mla_attention: kv_cache [NP, 64, 576] (page size 64)".into())?;
        g.shape(&o.ins[2]).ok().and_then(|bt| bt.get(1).copied()).map_or(65536, |pages| (pages * 64) as u64)
    };
    let p = dispatch::g1250_mla_decode_plan_ex(b as u64, h as u64, ctx, sparse, two_src, g.cus).ok_or(format!("mla_attention: {h} heads (dense 8 / 16 / 32 / 64 / 128, sparse 16 / 32 / 64), context {ctx} outside the gfx1250 MLA kernels"))?;
    let bind = vec![("q", o.ins[0].clone()), ("kv", o.ins[1].clone()), ("idx", o.ins[2].clone()), ("aux", o.ins[3].clone()), ("out", o.outs[0].clone())];
    let params = vec![p_str("kernel", &p.kernel), p_int("splits", p.splits as i64), p_int("pages_per_split", p.pages_per_split as i64), p_str("regime", &format!("{:?}", p.regime)), p_int("qtiles", p.qtiles as i64), p_int("hgroups", p.hgroups as i64), ("sparse".into(), Json::Bool(sparse)), ("swa".into(), Json::Bool(two_src))];
    let mut kernels = vec![p.kernel.clone()];
    let mut l = launch("mla_decode.g1250", g, &[i], kernels.clone(), "mla_decode_g1250", bind, params);
    if let Some(r) = &p.reduce {
        kernels.push(r.clone());
        l.kernels = kernels;
        let (po, pl) = (b * p.splits as i64 * h * 512 * 4, b * p.splits as i64 * h * 4);
        l.workspaces = vec![("mla_po".to_string(), po), ("mla_plse".to_string(), pl)];
        l.steps = vec![
            KStep { kernel: p.kernel.clone(), reads: o.ins.clone(), writes: vec!["mla_po".into(), "mla_plse".into()] },
            KStep { kernel: r.clone(), reads: vec!["mla_po".into(), "mla_plse".into()], writes: vec![o.outs[0].clone()] },
        ];
    }
    Ok(l)
}

/// The non-absorbed MLA prefill launch (`Attention` with 192-wide q / k and 128-wide v): `q [B, S, H, 192]`, `k`, `v [B, S, H, 128]` bf16 (or fp8 + the three per-tensor scales),
/// the block table (attribute `sparse`: `block_indices [B, S / 64, topk]`, after v and the scales), `out [B, S, H, 128]` bf16 and `lse [B, H, S]` f32. `S` a multiple of 64.
fn attention_1250(g: &ModelGraph, i: usize) -> R<Launch> {
    let o = &g.ops[i];
    let fp8 = g.dtype(&o.ins[0]) == "fp8";
    let sparse = o.attr_bool("sparse").unwrap_or(false);
    let causal = o.attr_bool("causal").unwrap_or(false);
    let nd = if fp8 { 6 } else { 3 };
    need(o.ins.len() == nd + sparse as usize, || format!("gfx1250 prefill attention: {} inputs ({})", nd + sparse as usize, if fp8 { "q, k, v, q_scale, k_scale, v_scale[, block_indices]" } else { "q, k, v[, block_indices]" }))?;
    for t in &o.ins[..3] {
        dt(g, t, if fp8 { "fp8" } else { "bf16" })?;
    }
    let (q, k, v) = (g.shape(&o.ins[0])?, g.shape(&o.ins[1])?, g.shape(&o.ins[2])?);
    need(q.len() == 4 && k.len() == 4 && v.len() == 4 && q == k, || "gfx1250 prefill attention: q, k [B, S, H, 192], v [B, S, H, 128]".into())?;
    need(o.outs.len() == 2, || "gfx1250 prefill attention writes o and lse".into())?;
    dt(g, &o.outs[0], "bf16")?;
    let mut kern = dispatch::g1250_mla_prefill_kernel(if fp8 { "fp8" } else { "bf16" }, causal, sparse, q[1] as u64, q[3] as u64, v[3] as u64).ok_or(format!("prefill attention q {q:?}, v {v:?} outside the gfx1250 MLA prefill kernel (hd 192 / 128, S a multiple of 64)"))?;
    let mut bind = vec![("q", o.ins[0].clone()), ("k", o.ins[1].clone()), ("v", o.ins[2].clone()), ("out", o.outs[0].clone()), ("lse", o.outs[1].clone())];
    if fp8 {
        for s in &o.ins[3..6] {
            dt(g, s, "f32")?;
        }
        bind.extend([("q_scale", o.ins[3].clone()), ("k_scale", o.ins[4].clone()), ("v_scale", o.ins[5].clone())]);
    }
    if sparse {
        dt(g, &o.ins[nd], "i32")?;
        let bi = g.shape(&o.ins[nd])?;
        need(bi.len() == 3 && bi[0] == q[0] && bi[2] > 0, || format!("mla_prefill block_indices {bi:?} must be [B, S / q_block, topk]"))?;
        let bm = dispatch::g1250_mla_prefill_query_block(&kern) as i64;
        if bi[1] != q[1] / bm {
            if bi[1] == q[1] / 64 {
                kern = format!("mla_prefill_g1250_{}_hd192_v128{}_sparse", if fp8 { "a8w8" } else { "bf16" }, if causal { "_causal" } else { "" });
            } else {
                return Err(format!("mla_prefill block_indices {bi:?} query-block rows {} match neither S/{bm} nor S/64 for S={}", bi[1], q[1]));
            }
        }
        bind.push(("block_indices", o.ins[nd].clone()));
    }
    let params = vec![("causal".into(), Json::Bool(causal)), ("sparse".into(), Json::Bool(sparse)), p_str("dtype", if fp8 { "a8w8" } else { "bf16" })];
    Ok(launch("mla_prefill.g1250", g, &[i], vec![kern], "mla_prefill_g1250", bind, params))
}

/// The hierarchical compressed KV launch (`CompressKv`): `x [R M, 512]` bf16, `gamma [512]` -> `y [M, 512]` bf16, or fp8 + the E8M0 scales `[M, 16]` (`to` = `fp8`).
fn compress_1250(g: &ModelGraph, i: usize) -> R<Launch> {
    let o = &g.ops[i];
    let r = o.attr_int("r").unwrap_or(4) as u64;
    let to = o.attr_str("to").unwrap_or("bf16");
    dt(g, &o.ins[0], "bf16")?;
    let x = g.shape(&o.ins[0])?;
    need(x.len() == 2 && x[0] as u64 % r == 0, || "compress_kv: x [R M, 512]".into())?;
    let y = g.shape(&o.outs[0])?;
    need(y == vec![x[0] / r as i64, x[1]], || "compress_kv: y [M, 512] with M = T / R".into())?;
    need(o.outs.len() == if to == "bf16" { 1 } else { 2 }, || "compress_kv: bf16 writes y, fp8 writes y and the scales".into())?;
    let k = dispatch::g1250_compress_kv_kernel(r, to, x[1] as u64).ok_or(format!("compress_kv R {r}, to {to}, D {} outside the gfx1250 kernels (R 2 / 4, D 512, bf16 | fp8)", x[1]))?;
    let mut bind = vec![("x", o.ins[0].clone()), ("gamma", o.ins[1].clone()), ("out", o.outs[0].clone())];
    if let Some(s) = o.outs.get(1) {
        bind.push(("scale", s.clone()));
    }
    Ok(launch("compress_kv.g1250", g, &[i], vec![k], "compress_kv_g1250", bind, vec![p_int("r", r as i64), p_str("to", to)]))
}

/// `[T, H, 128]` -> (T, H) of a rotate + quantize input.
fn rotate_dims(g: &ModelGraph, t: &str) -> R<(u64, u64)> {
    dt(g, t, "bf16")?;
    let s = g.shape(t)?;
    need(s.len() == 3 && s[2] == 128, || format!("`{t}` must be [T, H, 128]"))?;
    Ok((s[0].max(1) as u64, s[1] as u64))
}

/// The paged MQA logits launch (`PagedMqaLogits`): FP8 `q [T, H, 128]`, `k_cache [P, 64, 128]`, `k_scale [P, 64]` f32; MXFP4 `q [T, H, 64]` (u8), `k_cache [P, 64, 64]`, `k_scale [P, 64, 4]` + the
/// trailing `q_scale [T, H, 4]`; then `head_w [T, H]` f32, `page_table [T, MP]`, `ctx_lens [T]` (i32) and the f32 `out [T, S]`. `S` is the largest context.
fn mqa_1250(g: &ModelGraph, i: usize) -> R<Launch> {
    let o = &g.ops[i];
    let fp4 = o.attr_str("dtype").map(|d| d != "fp8").unwrap_or_else(|| g.dtype(&o.ins[0]) != "fp8");
    need(o.ins.len() == if fp4 { 7 } else { 6 }, || format!("paged_mqa_logits {}: {}", if fp4 { "mxfp4" } else { "fp8" }, if fp4 { "q, k_cache, k_scale, head_w, page_table, ctx_lens, q_scale" } else { "q, k_cache, k_scale, head_w, page_table, ctx_lens" }))?;
    dt(g, &o.outs[0], "f32")?;
    let q = g.shape(&o.ins[0])?;
    need(q.len() == 3 && q[2] == if fp4 { 64 } else { 128 }, || "paged_mqa_logits: q [T, H, 128] (fp8) / [T, H, 64] (mxfp4 bytes)".into())?;
    let kc = g.shape(&o.ins[1])?;
    need(kc.len() == 3 && kc[1] == 64 && kc[2] == q[2], || "paged_mqa_logits: k_cache [P, 64, D] (page size 64)".into())?;
    let out = g.shape(&o.outs[0])?;
    need(out.len() == 2 && out[0] == q[0], || "paged_mqa_logits: out [T, S]".into())?;
    let (t, h, ctx) = (q[0].max(1) as u64, q[1] as u64, out[1] as u64);
    let dtype = if fp4 { "mxfp4" } else { "fp8" };
    let k = dispatch::g1250_mqa_logits_kernel(t, h, ctx, dtype).ok_or(format!("paged_mqa_logits: {h} heads (16 / 32 / 64), context {ctx} outside the gfx1250 kernels"))?;
    let (chunk_pages, chunks) = if k.ends_with("_s") { dispatch::g1250_mqa_split(t, ctx, g.cus) } else { (1, 1) };
    let mut bind = vec![("q", o.ins[0].clone()), ("k_cache", o.ins[1].clone()), ("k_scale", o.ins[2].clone()), ("head_w", o.ins[3].clone()), ("page_table", o.ins[4].clone()), ("ctx_lens", o.ins[5].clone()), ("out", o.outs[0].clone())];
    if fp4 {
        e8m0_producer_is_natural(g, &o.ins[2], "paged_mqa_logits mxfp4")?;
        e8m0_producer_is_natural(g, &o.ins[6], "paged_mqa_logits mxfp4")?;
        bind.push(("q_scale", o.ins[6].clone()));
    }
    let params = vec![p_str("kernel", &k), p_str("dtype", dtype), p_int("heads", h as i64), p_int("chunk_pages", chunk_pages as i64), p_int("chunks", chunks as i64)];
    Ok(launch("paged_mqa_logits.g1250", g, &[i], vec![k], "paged_mqa_logits_g1250", bind, params))
}

/// The per-row top-K launch (`TopkPerRow`; `mode` decode | prefill | plain): `logits [R, S]` f32 -> `indices [R, K]`.
fn topk_1250(g: &ModelGraph, i: usize) -> R<Launch> {
    let o = &g.ops[i];
    dt(g, &o.ins[0], "f32")?;
    let k = last(g, &o.outs[0])?;
    let (rr, ctx) = (rows(g, &o.ins[0])?.max(1) as u64, last(g, &o.ins[0])? as u64);
    let mode = o.attr_str("mode").unwrap_or("decode");
    let mut bind = vec![("logits", o.ins[0].clone())];
    let mut params = Vec::new();
    match mode {
        "decode" => {
            bind.push(("seq_lens", o.ins[1].clone()));
            params.push(p_int("next_n", o.attr_int("next_n").unwrap_or(1)));
        }
        "prefill" => {
            need(o.ins.len() == 3, || "topk_per_row prefill: logits, row_starts, row_ends".into())?;
            bind.push(("row_starts", o.ins[1].clone()));
            bind.push(("row_ends", o.ins[2].clone()));
        }
        "plain" => {}
        m => return Err(format!("topk_per_row mode `{m}` (decode | prefill | plain)")),
    }
    bind.push(("indices", o.outs[0].clone()));
    let plan = dispatch::g1250_topk_plan(rr, ctx, k as u64, mode).ok_or(format!("topk_per_row: K {k} (1 ..= 2048), {ctx} columns outside the gfx1250 kernels"))?;
    let name = plan.kernel.clone();
    params.push(p_str("kernel", &name));
    // the multi-CTA sampled-pivot form (`_msamp<G>`): the candidate lists of the CTAs (`topk_ws`, any contents) and the per-row arrival counters (`topk_ctr`, zero at allocation, zero again after every launch)
    if plan.ws_bytes > 0 {
        bind.push(("ws", "topk_ws".to_string()));
        bind.push(("ctr", "topk_ctr".to_string()));
    }
    let mut l = launch("topk_per_row.g1250", g, &[i], vec![name], "topk_per_row_g1250", bind, params);
    if plan.ws_bytes > 0 {
        l.workspaces = vec![("topk_ws".to_string(), plan.ws_bytes as i64), ("topk_ctr".to_string(), plan.ctr_bytes as i64)];
    }
    Ok(l)
}

/// The single-op rules of the gfx1250 families (row / token ops, the GEMM and the batched GEMM; every other op has no stage-library kernel yet).
pub fn single_1250(g: &ModelGraph, i: usize) -> R<Launch> {
    if let Some(l) = single_moe_mhc_1250(g, i) {
        return l;
    }
    let o = &g.ops[i];
    let m = [i];
    match o.kind {
        OpKind::RmsNorm => {
            dt(g, &o.ins[0], "bf16")?;
            let n = last(g, &o.ins[0])?;
            let k = dispatch::g1250_rmsnorm_kernel(m_of(g, &o.ins[0]), n as u64, false).ok_or(format!("row width {n} outside the gfx1250 row kernels (a multiple of 256)"))?;
            Ok(launch("rmsnorm.g1250", g, &m, vec![k], "rmsnorm_g1250", vec![("x", o.ins[0].clone()), ("gamma", o.ins[1].clone()), ("out", o.outs[0].clone())], eps(g, i)))
        }
        OpKind::QuantMx => {
            dt(g, &o.ins[0], "bf16")?;
            let n = last(g, &o.ins[0])?;
            let k = dispatch::g1250_quant_kernel(m_of(g, &o.ins[0]), n as u64, mx_dtype(g, i)?, preshuf(g, i)?).ok_or(format!("row width {n} outside the gfx1250 row kernels (a multiple of 256)"))?;
            Ok(launch("quant_mx.g1250", g, &m, vec![k], "quant_mx_g1250", vec![("x", o.ins[0].clone()), ("q", o.outs[0].clone()), ("scale", o.outs[1].clone())], mx_params(g, i, Vec::new())?))
        }
        OpKind::ActMul => {
            need(o.attr_str("act").unwrap_or("silu") == "silu", || format!("act {} (the gfx1250 kernel is silu)", o.attr_str("act").unwrap_or("")))?;
            dt(g, &o.ins[0], "bf16")?;
            let d = last(g, &o.ins[0])? / 2;
            let k = dispatch::g1250_swiglu_kernel(m_of(g, &o.ins[0]), d as u64, "bf16", false).ok_or(format!("width {d} outside the gfx1250 swiglu kernels (a multiple of 256, M <= 65535)"))?;
            Ok(launch("swiglu_limit.g1250", g, &m, vec![k], "swiglu_limit_g1250", vec![("x", o.ins[0].clone()), ("out", o.outs[0].clone())], limit_param(g, i)))
        }
        OpKind::Gemm => gemm_launch(g, &m, "", "gemm.g1250"),
        OpKind::BatchedGemm => bmm_launch(g, i),
        OpKind::MlaAttention => mla_1250(g, i),
        OpKind::Attention => attention_1250(g, i),
        OpKind::CompressKv => compress_1250(g, i),
        OpKind::PagedMqaLogits => mqa_1250(g, i),
        OpKind::TopkPerRow => topk_1250(g, i),
        OpKind::Argmax => {
            dt(g, &o.ins[0], "bf16")?;
            let v = last(g, &o.ins[0])?;
            let k = dispatch::g1250_argmax_kernel(v as u64).ok_or(format!("vocabulary {v} outside the gfx1250 argmax (a multiple of 8, 8 ..= 131072)"))?;
            Ok(launch("argmax.g1250", g, &m, vec![k], "argmax_g1250", vec![("logits", o.ins[0].clone()), ("out", o.outs[0].clone())], Vec::new()))
        }
        OpKind::RotateQuant => {
            let (t, h) = rotate_dims(g, &o.ins[0])?;
            let k = dispatch::g1250_rotate_quant_kernel(t, h, mx_dtype(g, i)?, false).ok_or(format!("rotate_quant: {h} heads (1 / 16 / 32 / 64) of 128 outside the gfx1250 kernels"))?;
            Ok(launch("rotate_quant.g1250", g, &m, vec![k], "rotate_quant_g1250", vec![("x", o.ins[0].clone()), ("q", o.outs[0].clone()), ("scale", o.outs[1].clone())], vec![p_str("to", mx_dtype(g, i)?)]))
        }
        OpKind::Bias => Err("no standalone bias kernel (fuses into the GEMM epilogue: gemm+bias+add / gemm+bias)".into()),
        OpKind::Add => Err("no standalone add kernel (fuses as add+rmsnorm)".into()),
        OpKind::QkNorm => Err("no standalone qknorm kernel (fuses as qknorm+rope)".into()),
        OpKind::DualRmsNorm => Err("no standalone dual rmsnorm kernel (fuses with its two quant_mx ops)".into()),
        k => Err(format!("{k:?} is outside the gfx1250 row families")),
    }
}

// ------------------------------------------------------------------------------------------------------------------------------ MoE and hyper-connections (docs/g1250-moe-mhc.md)

fn st(kernel: &str, reads: &[&str], writes: &[&str]) -> KStep {
    KStep { kernel: kernel.to_string(), reads: reads.iter().map(|s| s.to_string()).collect(), writes: writes.iter().map(|s| s.to_string()).collect() }
}

/// The expert gate launch (`MoeGate`): `scores [M, E]` bf16, `bias [E]` bf16 (+ `bias_alt [E]`, `alt_mask [M]` i32 for the dual-bias form) -> `weights [M, K]` f32, `ids [M, K]` i32.
fn moe_gate_1250(g: &ModelGraph, i: usize) -> R<Launch> {
    let o = &g.ops[i];
    dt(g, &o.ins[0], "bf16")?;
    dt(g, &o.ins[1], "bf16")?;
    dt(g, &o.outs[0], "f32")?;
    dt(g, &o.outs[1], "i32")?;
    let (e, k) = (last(g, &o.ins[0])? as u64, last(g, &o.outs[0])? as u64);
    let score = o.attr_str("score").unwrap_or("sqrtsoftplus");
    let dual = match o.ins.len() {
        2 => false,
        4 => true,
        n => return Err(format!("moe_gate takes 2 inputs (scores, bias) or 4 (+ bias_alt, alt_mask), not {n}")),
    };
    need(!dual || score == "sqrtsoftplus", || "the dual-bias form is the sqrt-softplus gate".into())?;
    let groups = o.attr_int("groups").unwrap_or(0) as u64;
    let tg = o.attr_int("topk_groups").unwrap_or(0) as u64;
    let m = g.shape(&o.ins[0])?[0].max(1) as u64;
    let kernel = dispatch::g1250_moe_gate_kernel_m(m, score, e, k, groups, tg, dual).ok_or(format!("gate `{score}` with E {e}, K {k}, groups {groups}, topk_groups {tg} outside the gfx1250 gate kernels"))?;
    let mut bind = vec![("scores", o.ins[0].clone()), ("bias", o.ins[1].clone())];
    if dual {
        dt(g, &o.ins[3], "i32")?;
        bind.push(("bias_alt", o.ins[2].clone()));
        bind.push(("alt_mask", o.ins[3].clone()));
    }
    bind.push(("weights", o.outs[0].clone()));
    bind.push(("ids", o.outs[1].clone()));
    let params = vec![p_str("kernel", &kernel), p_str("score", score), ("routed_scale".to_string(), o.attr("routed_scale").cloned().unwrap_or(Json::Str("1.0".into())))];
    Ok(launch("moe_gate.g1250", g, &[i], vec![kernel], "moe_fused_gate_g1250", bind, params))
}

/// The grouped MoE launch (`FusedMoE`): x [M, D] bf16, topk_weights [M, K] f32, topk_ids [M, K] i32, the packed fp4 expert weights and their E8M0 scales `w13 [E, 2 I, D / 2]`, `w13_scale
/// [E, 2 I, D / 32]`, `w2 [E, D, I / 2]`, `w2_scale [E, D, I / 32]` (+ the shared expert output `[M, D]`) -> y [M, D] bf16. The default kernels read the weights PRE-SHUFFLED (`_bps`: the vendor `shuffle_weight` 16 x 16-byte
/// layout of every expert's `[N, K / 2]` rows, `w13`'s gate / up rows block-interleaved first: block `2 j` = gate rows `16 j ..`, block `2 j + 1` = up rows `I + 16 j ..`) and, from `M` 17, their scales in the K-shuffled layout
/// (`_ssh`: `[N / 32][K / 128][32][4]`); the shapes of the tensors are unchanged. The kernels and workspaces of `dispatch::g1250_moe_plan_ex`; the Small form
/// (`M <= 16`) adds stage 2 into `y` atomically: `y` must be zeroed (plan parameter `zero_out`) and the shared expert's output is added by the caller beforehand (no 8th input).
fn fused_moe_1250(g: &ModelGraph, i: usize) -> R<Launch> {
    let o = &g.ops[i];
    let xs = g.shape(&o.ins[0])?;
    need(xs.len() == 2, || "fused_moe: x [M, D]".into())?;
    let (m, d) = (xs[0].max(1) as u64, xs[1] as u64);
    dt(g, &o.ins[0], "bf16")?;
    dt(g, &o.ins[1], "f32")?;
    dt(g, &o.ins[2], "i32")?;
    dt(g, &o.outs[0], "bf16")?;
    let k = last(g, &o.ins[2])? as u64;
    let e = o.attr_int("experts").ok_or("fused_moe: the `experts` attribute")? as u64;
    let inter = o.attr_int("inter").ok_or("fused_moe: the `inter` attribute")? as u64;
    let act = o.attr_str("act").unwrap_or("a8w4");
    let shared = o.ins.len() == 8;
    let p = dispatch::g1250_moe_plan_ex(m, e, k, d, inter, act, shared).ok_or(format!("fused_moe shape M {m}, E {e}, K {k}, D {d}, I {inter}, act {act} outside the gfx1250 kernels (E 8 ..= 512, K <= 16, D % 256, I % 128)"))?;
    need(!(shared && p.atomic), || "the Small (atomic) MoE form has no shared-expert input: add the shared output into `y` before the launch".into())?;
    let (bm, ei, ki, di, ii) = (p.bm as i64, e as i64, k as i64, d as i64, inter as i64);
    let maxp = m as i64 * ki + ei * bm - ki;
    let ntile = (maxp + bm - 1) / bm;
    // the grouped kernels' tensors are allocated for whole tiles (`rows = ntile BM`: the stage contracts, and the K-shuffled scale layout of the `_ssh` kernels is whole 32-row chunks)
    let rows = ntile * bm;
    let fp8 = p.act == "a8w4";
    let (xq, yq) = (if fp8 { di } else { di / 2 }, if fp8 { ii } else { ii / 2 });
    let mut ws = vec![
        ("moe_sid".to_string(), rows * 4),
        ("moe_sw".into(), rows * 4),
        ("moe_seid".into(), ntile * 4),
        ("moe_nv".into(), 8),
        ("moe_ts".into(), (ei + 1) * 4),
        ("moe_xq".into(), rows * xq),
        ("moe_xs".into(), (if p.stage1.contains("_ssh") { (rows + 31) & !31 } else { rows }) * di / 32),
        ("moe_y1q".into(), rows * yq),
        ("moe_y1s".into(), (if p.stage2.contains("_ssh") { (rows + 31) & !31 } else { rows }) * ii / 32),
    ];
    if !p.atomic {
        ws.push(("moe_t".into(), m as i64 * ki * di * 2));
    }
    let (x, w, ids, w1, w1s, w2, w2s, y) = (o.ins[0].as_str(), o.ins[1].as_str(), o.ins[2].as_str(), o.ins[3].as_str(), o.ins[4].as_str(), o.ins[5].as_str(), o.ins[6].as_str(), o.outs[0].as_str());
    let route = ["moe_seid", "moe_nv"];
    let kernels = p.kernels();
    // the route sort and the quantizing scatter: ONE kernel (`fused_sort_qs`, the default where it exists: it also reads `x`) or the two of them
    let mut steps = Vec::new();
    match &p.fused_sort_qs {
        Some(f) => steps.push(st(f, &[ids, w, x], &["moe_sid", "moe_sw", "moe_seid", "moe_nv", "moe_ts", "moe_xq", "moe_xs"])),
        None => {
            steps.push(st(&p.sorting, &[ids, w], &["moe_sid", "moe_sw", "moe_seid", "moe_nv", "moe_ts"]));
            steps.push(st(&p.quant_scatter, &[x, "moe_sid", "moe_nv"], &["moe_xq", "moe_xs"]));
        }
    }
    steps.push(st(&p.stage1, &["moe_xq", "moe_xs", w1, w1s, route[0], route[1]], &["moe_y1q", "moe_y1s"]));
    if p.atomic {
        steps.push(st(&p.stage2, &["moe_y1q", "moe_y1s", w2, w2s, route[0], route[1], "moe_sid", "moe_sw"], &[y]));
    } else {
        steps.push(st(&p.stage2, &["moe_y1q", "moe_y1s", w2, w2s, route[0], route[1], "moe_sid", "moe_sw"], &["moe_t"]));
        let mut reads = vec!["moe_t"];
        if shared {
            reads.push(o.ins[7].as_str());
        }
        steps.push(st(p.gather_reduce.as_deref().expect("combine kernel"), &reads, &[y]));
    }
    let mut bind = vec![("x", x.to_string()), ("topk_weights", w.to_string()), ("topk_ids", ids.to_string()), ("w1", w1.to_string()), ("w1_scale", w1s.to_string()), ("w2", w2.to_string()), ("w2_scale", w2s.to_string())];
    if shared {
        bind.push(("shared_out", o.ins[7].clone()));
    }
    bind.push(("out", y.to_string()));
    let mut params = vec![p_str("act", p.act), p_int("num_experts", ei), p_int("inter", ii), p_int("block_m", bm), p_str("regime", &format!("{:?}", p.regime)), ("zero_out".to_string(), Json::Bool(p.atomic))];
    params.push(("limit".to_string(), o.attr("limit").cloned().unwrap_or(Json::Str("inf".into()))));
    let mut l = launch("fused_moe.g1250", g, &[i], kernels, "fused_moe_g1250", bind, params);
    l.workspaces = ws;
    l.steps = steps;
    Ok(l)
}

/// The hyper-connection seam of the `HcSinkhornMix` op `m[0]`; with `fuse` = (the RmsNorm op, the QuantMx op) the fused RMSNorm + MXFP8 quantization of `x_next`.
fn hc_launch(g: &ModelGraph, m: &[usize], fuse: Option<(usize, usize)>, rule: &'static str) -> R<Launch> {
    let o = &g.ops[m[0]];
    let hs = g.shape(&o.ins[0])?;
    need(hs.len() == 3 && hs[1] == 4, || "hc_sinkhorn_mix: h_in [T, 4, D]".into())?;
    let (t, d) = (hs[0].max(1) as u64, hs[2]);
    dt(g, &o.ins[0], "bf16")?;
    dt(g, &o.ins[1], "bf16")?;
    dt(g, &o.ins[2], "f32")?;
    dt(g, &o.ins[3], "f32")?;
    dt(g, &o.ins[4], "f32")?;
    dt(g, &o.outs[0], "bf16")?;
    need(g.shape(&o.ins[1])? == vec![hs[0], d] && g.shape(&o.ins[2])? == vec![24, 4 * d] && g.shape(&o.ins[3])? == vec![3] && g.shape(&o.ins[4])? == vec![24], || "hc_sinkhorn_mix: sublayer_out [T, D], hc_fn [24, 4 D], hc_scale [3], hc_base [24]".into())?;
    need(o.attr_int("hc").unwrap_or(4) == 4 && o.attr_int("sinkhorn_iters").unwrap_or(20) == 20, || "the gfx1250 kernel is hc = 4 with 20 Sinkhorn iterations".into())?;
    let (quant, preshuf_l) = match fuse {
        Some((_, q)) => {
            need(mx_dtype(g, q)? == "mxfp8", || "the fused hyper-connection kernel quantizes to mxfp8".into())?;
            (true, preshuf(g, q)?)
        }
        None => (false, false),
    };
    let plan = dispatch::g1250_mhc_plan(t, 4, d as u64, quant, preshuf_l).ok_or(format!("hc_sinkhorn_mix: stream width {d} outside the gfx1250 kernels (a multiple of 256)"))?;
    let mut bind = vec![("h_in", o.ins[0].clone()), ("sub", o.ins[1].clone()), ("fn", o.ins[2].clone()), ("scale", o.ins[3].clone()), ("base", o.ins[4].clone()), ("h_out", o.outs[0].clone())];
    let hc_eps = o.attr("hc_eps").cloned().unwrap_or(Json::Str("1e-6".into()));
    let mut params = vec![("hc_eps".to_string(), hc_eps)];
    match fuse {
        Some((n, q)) => {
            dt(g, &g.ops[n].ins[1], "bf16")?;
            bind.push(("gamma", g.ops[n].ins[1].clone()));
            bind.push(("q", g.ops[q].outs[0].clone()));
            bind.push(("qscale", g.ops[q].outs[1].clone()));
            params.extend(eps(g, n));
            params.push(p_str("to", "mxfp8"));
            params.push(p_str("layout", if preshuf_l { "preshuffle" } else { "natural" }));
        }
        None => {
            dt(g, &o.outs[1], "bf16")?;
            bind.push(("x_next", o.outs[1].clone()));
            params.push(("rms_eps".to_string(), o.attr("rms_eps").cloned().unwrap_or(Json::Str("1e-6".into()))));
        }
    }
    let split = plan.kernels.len() == 2;
    let (reads_apply, writes_apply): (Vec<String>, Vec<String>) = if split {
        let mut r = vec![o.ins[0].clone(), o.ins[1].clone(), "hc_ws".to_string(), o.ins[3].clone(), o.ins[4].clone()];
        let mut w = vec![o.outs[0].clone()];
        match fuse {
            Some((n, q)) => {
                r.push(g.ops[n].ins[1].clone());
                w.push(g.ops[q].outs[0].clone());
                w.push(g.ops[q].outs[1].clone());
            }
            None => w.push(o.outs[1].clone()),
        }
        (r, w)
    } else {
        (Vec::new(), Vec::new())
    };
    let mut l = launch(rule, g, m, plan.kernels.clone(), "hc_sinkhorn_mix_g1250", bind, params);
    if split {
        // the split form: the slice partials of the projection pass through the plan-owned workspace `hc_ws [T, S, 25]` f32 (every word is written by `dot_part`: no zero-init)
        l.workspaces = vec![("hc_ws".to_string(), plan.ws_bytes as i64)];
        l.steps = vec![
            KStep { kernel: plan.kernels[0].clone(), reads: vec![o.ins[0].clone(), o.ins[2].clone()], writes: vec!["hc_ws".to_string()] },
            KStep { kernel: plan.kernels[1].clone(), reads: reads_apply, writes: writes_apply },
        ];
    }
    Ok(l)
}

pub static FUSED_MHC_1250: &[Rule] = &[Rule {
    name: "hc_sinkhorn_mix+rmsnorm+quant_mx.g1250",
    steps: &[Step { kind: OpKind::HcSinkhornMix, links: &[] }, Step { kind: OpKind::RmsNorm, links: &[(1, 0)] }, Step { kind: OpKind::QuantMx, links: &[(0, 0)] }],
    exposes: &[],
    plan: |g, m| hc_launch(g, m, Some((m[1], m[2])), "hc_sinkhorn_mix+rmsnorm+quant_mx.g1250"),
}];

/// The single-op rules of the MoE / hyper-connection ops (called by `single_1250`).
pub fn single_moe_mhc_1250(g: &ModelGraph, i: usize) -> Option<R<Launch>> {
    match g.ops[i].kind {
        OpKind::MoeGate => Some(moe_gate_1250(g, i)),
        OpKind::FusedMoE => Some(fused_moe_1250(g, i)),
        OpKind::HcSinkhornMix => Some(hc_launch(g, &[i], None, "hc_sinkhorn_mix.g1250")),
        _ => None,
    }
}
