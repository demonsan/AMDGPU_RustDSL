//! Composition planning (docs/two-weavers-plan.md, front end; docs/compose.md): for a launch shape, WHICH composition of stage variants runs - the kernel, its key / K splits and
//! the reduce / combine kernel, the CTA tile, the CTA shape (threads, waves) and the ring depth the kernel was built with.
//!
//! The decisions are the per-shape-bucket rules of [`crate::dispatch`] (each documents the measured evidence it was fitted on: same-run times against the vendor kernel per bucket); this module
//! turns their answers into one [`Composition`] record and attaches the FACTS of the chosen kernel: the CTA shape and the LDS rings its plan declares (`compose_facts.rs`, generated from the
//! kernels' own plans by `crates/amdgpu-kernels/tests/compose_facts.rs`, so the table cannot drift from the kernels). No runtime search: a rule is a pure function of the shape.

use crate::compose_facts::FACTS;
use crate::dispatch;

/// A ring of a kernel's plan (`plan::RingDecl`): LDS slots between a producer and a consumer phase.
#[derive(Clone, Debug, PartialEq)]
pub struct RingFact {
    pub name: &'static str,
    pub slots: u32,
    pub bytes_per_slot: u32,
    /// each wave owns its slot (wave-private tiles)
    pub wave_private: bool,
}

/// What a kernel's own plan declares: the CTA shape and rings, and the size of the plan (generated into `compose_facts.rs` from the kernels).
#[derive(Clone, Debug, PartialEq)]
pub struct KernelFacts {
    pub kernel: &'static str,
    pub threads: u32,
    pub waves: u32,
    pub phases: u32,
    pub units: u32,
    /// the LDS bytes the kernel declares (`Function::lds_bytes`; the rings may overlay each other)
    pub lds_bytes: u32,
    pub rings: &'static [RingFact],
}

/// One composition decision for a launch shape.
#[derive(Clone, Debug, PartialEq)]
pub struct Composition {
    /// the family (`decode16`, `prefill_bf16`, `fp8pt`, `hd192`, `mxfp8`, `gemm`, `mla`, `moe`, `bwd_causal`)
    pub family: &'static str,
    /// the kernels of the launch in launch order (the main kernel first, then its reduce / combine kernel)
    pub kernels: Vec<String>,
    /// key / K splits of the main kernel (1 = none)
    pub splits: u32,
    /// the CTA tile (rows, columns) where the family has one
    pub tile: Option<(u32, u32)>,
    /// the rule function that decided (its doc comment carries the measured evidence)
    pub rule: &'static str,
    /// the plan facts of the main kernel (None: it declares no plan, i.e. it never wove)
    pub facts: Option<&'static KernelFacts>,
}

/// The plan facts of a kernel (CTA shape, rings), if it has a plan.
pub fn facts(kernel: &str) -> Option<&'static KernelFacts> {
    FACTS.iter().find(|f| f.kernel == kernel)
}

fn make(family: &'static str, rule: &'static str, kernels: Vec<String>, splits: u32, tile: Option<(u32, u32)>) -> Composition {
    let facts = facts(&kernels[0]);
    Composition { family, kernels, splits, tile, rule, facts }
}

/// The CTA tile (rows, columns) of a GEMM kernel by its name: `_32*` 32 x 128, `_64*` 64 x 128, `_128*` and the block-scale base 128 x 128, else 256 x 256.
pub fn gemm_tile(kernel: &str) -> (u32, u32) {
    if kernel.ends_with("_32") || kernel.ends_with("_32_splitk") || kernel.ends_with("_32_splitk_lc") {
        (32, 128)
    } else if kernel.ends_with("_64") || kernel.ends_with("_64_splitk") || kernel.ends_with("_64_splitk_lc") {
        (64, 128)
    } else if kernel.ends_with("_128") || kernel.ends_with("_128_splitk") || kernel.starts_with("gemm_a8w8_blockscale") {
        (128, 128)
    } else {
        (256, 256)
    }
}

/// Paged decode (bf16, hd128, G <= 16): fused or last-arriver form and the split count.
pub fn decode16(b: u64, hk: u64, ctx: u64, page: u32) -> Composition {
    let (k, s) = dispatch::decode16_kernel(page, dispatch::decode16_plan(b, hk, ctx));
    make("decode16", "dispatch::decode16_plan / decode16_kernel", vec![k], s, None)
}

/// bf16 hd128 prefill: the plain / paired / q128 form and the key splits (+ the combine kernel when split).
pub fn prefill_bf16(b: u64, h: u64, sq: u64, sk: u64, causal: bool, cus: u64) -> Composition {
    let (k, s) = dispatch::bf16_prefill_kernel(b, h, sq, sk, causal, cus);
    let mut ks = vec![k.to_string()];
    if s > 1 {
        ks.push("attn_combine_bf16_hd128_q16".into());
    }
    make("prefill_bf16", "dispatch::bf16_prefill_kernel", ks, s, None)
}

/// Per-tensor FP8 prefill.
pub fn fp8pt(b: u64, h: u64, sq: u64, sk: u64, causal: bool, cus: u64) -> Composition {
    let (k, s) = dispatch::fp8pt_prefill_kernel(b, h, sq, sk, causal, cus);
    let mut ks = vec![k.to_string()];
    if s > 1 {
        ks.push("fmha_fwd_hd128_mxfp8_v3_kvsplit_combine8h".into());
    }
    make("fp8pt", "dispatch::fp8pt_prefill_kernel", ks, s, None)
}

/// hd192 / hd128 (MLA prefill) bf16.
pub fn hd192(b: u64, h: u64, sq: u64, sk: u64, causal: bool, cus: u64) -> Composition {
    let (k, s) = dispatch::hd192_prefill_kernel(b, h, sq, sk, causal, cus);
    let mut ks = vec![k.to_string()];
    if s > 1 {
        ks.push("attn_combine_bf16_hd128_q16".into());
    }
    make("hd192", "dispatch::hd192_prefill_kernel", ks, s, None)
}

/// MXFP8 prefill: the path (`vs128` / `t128` / `kvsplit`) and its kernels.
pub fn mxfp8(b: u64, h: u64, s: u64, sk: u64) -> Composition {
    let (path, sp) = dispatch::mxfp8_prefill_path(b, h, s, sk);
    let ks: Vec<String> = dispatch::mxfp8_prefill_kernels(path).iter().map(|k| k.to_string()).collect();
    make("mxfp8", "dispatch::mxfp8_prefill_path", ks, sp.max(1), None)
}

/// Dense GEMM of an operand kind: kernel, split-K and the reduce kernel, the CTA tile. None: unknown kind.
pub fn gemm(kind: &str, m: u64, n: u64, k: u64, cus: u64) -> Option<Composition> {
    let (kernel, s, reduce) = dispatch::gemm_kernels(kind, m, n, k, cus)?;
    let tile = gemm_tile(&kernel);
    let mut ks = vec![kernel];
    ks.extend(reduce);
    Some(make("gemm", "dispatch::gemm_kernels (bf16_gemm_config / i8_gemm_config / blockscale_config)", ks, s, Some(tile)))
}

/// MLA decode: per-wave or head-parallel form + the combine kernel, with the split count.
pub fn mla(b: u64, h: u64, ctx: u64, page: u32) -> Composition {
    let (hp, s) = dispatch::mla_config(b, h, ctx);
    let k = format!("mla_decode_bf16_{}p{page}", if hp { "hp_" } else { "" });
    make("mla", "dispatch::mla_config", vec![k, "attn_combine_bf16_hd512".into()], s, None)
}

/// MoE: the routing-sort block size picks the `_bm64` stage kernels or the default ones. `dt`: `bf16` / `fp8` / `fp4`.
pub fn moe(dt: &str, m: u64, topk: u64, e: u64, inter: u64) -> Composition {
    let bm = dispatch::moe_block_m(m, topk, e, inter, 256);
    let sfx = if bm == 64 { "_bm64" } else { "" };
    let ks = vec![format!("gemm_moe1_{dt}_silu{sfx}"), format!("gemm_moe2_{dt}{sfx}"), format!("moe_sum_bf16_k{topk}")];
    make("moe", "dispatch::moe_block_m", ks, 1, Some((bm, 0)))
}

/// Causal attention backward: the dq and dkdv kernels (longest-first grids).
pub fn bwd_causal() -> Composition {
    let (dq, dkdv) = dispatch::bwd_causal_kernels();
    make("bwd_causal", "dispatch::bwd_causal_kernels", vec![dq.to_string(), dkdv.to_string()], 1, None)
}

/// A gfx1250 row-kernel composition: the CTA tile (rows per CTA, the row width) and the waves per row (`splits`, from the `_w<W>` form) of the kernel
/// `dispatch` chose, parsed from its name (no plan facts: the stage-library kernels are not in the generated facts table).
fn rows_g1250(rule: &'static str, kernel: String, width: u64) -> Composition {
    // the suffix flags: `_w<W>` waves per row, `_r<R>` row slots per CTA, `_one` one row per CTA, `_pk` (packed math: no effect on the tile)
    let flags: Vec<&str> = kernel.rsplit_once("_g1250_").map_or("", |(_, t)| t).split('_').collect();
    let num = |p: char| flags.iter().find_map(|f| f.strip_prefix(p).and_then(|d| d.parse::<u32>().ok()));
    let (w, r, one) = (num('w').unwrap_or(1), num('r').filter(|&r| r <= 8).unwrap_or(1), flags.contains(&"one"));
    let tile = if kernel.starts_with("swiglu") {
        (1, width as u32)
    } else if kernel.starts_with("qknorm_rope") {
        (8, width as u32)
    } else if one {
        (r, width as u32)
    } else {
        (8 / w * r, width as u32)
    };
    make("rows_g1250", rule, vec![kernel], w, Some(tile))
}

/// gfx1250 norm (+ residual add) + MX quantization: `dtype` `mxfp8` | `mxfp4`, or `bf16` for the norm alone. None: shape / dtype outside the kernels.
pub fn g1250_rmsnorm_quant(m: u64, n: u64, dtype: &str, preshuf: bool, add: bool) -> Option<Composition> {
    let k = match (dtype, add) {
        ("bf16", _) => dispatch::g1250_rmsnorm_kernel(m, n, add)?,
        (_, false) => dispatch::g1250_rmsnorm_quant_kernel(m, n, dtype, preshuf)?,
        (_, true) => dispatch::g1250_add_rmsnorm_quant_kernel(m, n, dtype, preshuf)?,
    };
    Some(rows_g1250("dispatch::g1250_rmsnorm_quant_kernel / g1250_row_regime", k, n))
}

/// gfx1250 dual RMSNorm + MX quantization of two slices in one launch.
pub fn g1250_dual_rmsnorm_quant(m: u64, q: u64, kv: u64, dtype: &str, preshuf: bool) -> Option<Composition> {
    Some(rows_g1250("dispatch::g1250_dual_rmsnorm_quant_kernel", dispatch::g1250_dual_rmsnorm_quant_kernel(m, q, kv, dtype, preshuf)?, q.max(kv)))
}

/// gfx1250 clamped SwiGLU (+ MX quantization): `dtype` `bf16` | `mxfp8` | `mxfp4`.
pub fn g1250_swiglu_quant(m: u64, d: u64, dtype: &str, preshuf: bool) -> Option<Composition> {
    Some(rows_g1250("dispatch::g1250_swiglu_kernel / g1250_row_regime", dispatch::g1250_swiglu_kernel(m, d, dtype, preshuf)?, d))
}

/// gfx1250 fused QK-norm + RoPE (+ paged KV / SWA cache quantization).
pub fn g1250_qknorm_rope_cache(style: &str, cache: &str, h: u64, dn: u64, dr: u64) -> Option<Composition> {
    Some(rows_g1250("dispatch::g1250_qknorm_rope_cache_kernel", dispatch::g1250_qknorm_rope_cache_kernel(style, cache, h, dn, dr)?, dn + dr))
}

/// gfx1250 GEMM (`kind` `mxfp8` | `a8w4` | `mxfp4` | `bf16` | `bf16_router`, epilogue `epi` `""` | `bias` | `bias_add` | `qfp8` | `qfp4`): the S / M / L kernel of
/// `dispatch::g1250_gemm_config_epi` with its split count, its tile and, when `splits > 1`, the `gemm_splitk_reduce_g1250_s<S>` kernel after it (the atomic split-K form: `gemm_zero_g1250_bf16` before it instead). None: a shape / kind outside the kernels.
pub fn g1250_gemm_epi(kind: &str, epi: &str, m: u64, n: u64, k: u64, wgps: u64) -> Option<Composition> {
    g1250_gemm_epi_ex(kind, epi, m, n, k, wgps, false)
}

/// [`g1250_gemm_epi`] with explicit `allow_atomic` (`true`: opt into packed-bf16 atomic split-K `_splitka` + `gemm_zero_g1250_bf16` on wide Medium FP8 shapes).
pub fn g1250_gemm_epi_ex(kind: &str, epi: &str, m: u64, n: u64, k: u64, wgps: u64, allow_atomic: bool) -> Option<Composition> {
    let p = dispatch::g1250_gemm_config_epi_ex(kind, epi, m, n, k, wgps, allow_atomic)?;
    // an atomic split-K kernel (`_splitka`) is preceded by the kernel that zeroes C; the f32-partials form is followed by its reduce kernel
    let mut ks: Vec<String> = p.zero.clone().into_iter().collect();
    ks.push(p.kernel.clone());
    ks.extend(p.reduce.clone());
    let tile = (p.tile != (0, 0)).then_some(p.tile);
    Some(make("gemm_g1250", "dispatch::g1250_gemm_config_epi (S / M / L regimes, split-K, router GEMV; Large mxfp8 / mxfp4 = the pre-shuffled-B persistent kernel, `b_preshuffled`)", ks, p.splits, tile))
}

/// `g1250_gemm_epi` without an epilogue (deterministic FP32 split-K reduction).
pub fn g1250_gemm(kind: &str, m: u64, n: u64, k: u64, wgps: u64) -> Option<Composition> {
    g1250_gemm_epi(kind, "", m, n, k, wgps)
}

/// [`g1250_gemm`] for callers that allow packed-bf16 atomic split-K accumulation (`_splitka`).
pub fn g1250_gemm_atomic(kind: &str, m: u64, n: u64, k: u64, wgps: u64) -> Option<Composition> {
    g1250_gemm_epi_ex(kind, "", m, n, k, wgps, true)
}

/// gfx1250 batched GEMM (`kind` `mxfp8` | `bf16`; `b` batches of `m x n x k`): the `32x128` / `64x128` / `128x128` kernel of `dispatch::g1250_bmm_kernel`.
pub fn g1250_bmm(kind: &str, b: u64, m: u64, n: u64, k: u64) -> Option<Composition> {
    let kernel = dispatch::g1250_bmm_kernel(kind, b, m, n, k)?;
    let tile = if kernel.ends_with("_32x128") || kernel.ends_with("_32x128_k4") { (32, 128) } else if kernel.ends_with("_64x128") || kernel.ends_with("_64x128_k4") { (64, 128) } else { (128, 128) };
    Some(make("bmm_g1250", "dispatch::g1250_bmm_kernel", vec![kernel], 1, Some(tile)))
}

/// gfx1250 absorbed-MLA decode (dense paged KV): the single / split / multi-tile kernel of `dispatch::g1250_mla_decode_plan_ex` with its split count, its tile (heads per CTA, the page's
/// 64 tokens) and, when split, the `mla_reduce_g1250_d512_s<S>` kernel after it. None: `qh` outside 8 / 16 / 32 / 64 / 128, a context outside 1 ..= 65536.
pub fn g1250_mla_decode(b: u64, qh: u64, ctx: u64, wgps: u64) -> Option<Composition> {
    mla_g1250("mla_decode_g1250", b, qh, ctx, false, false, wgps)
}

/// gfx1250 sparse absorbed-MLA decode (top-k gather; `two_src`: + the sliding-window pool): `ktop` the (multiple of 64) token count of the launch, `qh` in 16 / 32 / 64.
pub fn g1250_mla_sparse(b: u64, qh: u64, ktop: u64, two_src: bool, wgps: u64) -> Option<Composition> {
    mla_g1250("mla_sparse_g1250", b, qh, ktop, true, two_src, wgps)
}

fn mla_g1250(family: &'static str, b: u64, qh: u64, ctx: u64, sparse: bool, two_src: bool, wgps: u64) -> Option<Composition> {
    let p = dispatch::g1250_mla_decode_plan_ex(b, qh, ctx, sparse, two_src, wgps)?;
    let mut ks = vec![p.kernel.clone()];
    ks.extend(p.reduce.clone());
    Some(make(family, "dispatch::g1250_mla_decode_plan_ex (single / kv-split + reduce / multi Q-tile; the fast `_ih` generation where silicon proved it)", ks, p.splits, Some((16 * p.qtiles * 1, 64))))
}

/// gfx1250 MLA v4.1 sparse prefill/decode (`H = 64`, `D = 512`, `a8w4` NVFP4+E4M3 or `a8w8` FP8+E8M0 prefix CSA + FP8+E8M0 extend SWA + `attn_sink`, single CTA or fused `cluster = (S, 1, 1)`).
pub fn g1250_mla_v41(n: u64, a8w4: bool, prefix_nnz: u64, splits_override: Option<u32>, wgps: u64) -> Option<Composition> {
    let p = dispatch::g1250_mla_v41_plan(n, 64, 512, a8w4, prefix_nnz, splits_override, wgps)?;
    Some(make("mla_v41_g1250", "dispatch::g1250_mla_v41_plan (single or fused cluster=(S,1,1) split-K)", vec![p.kernel], p.splits, Some((64, 64))))
}

/// gfx1250 non-absorbed MLA prefill (hd 192 / 128): `dtype` `fp8` | `bf16`; the CTA tile is 64 queries (256 / 128 for the fast `_m32x8` / `_bm128` kernels the dispatch chooses from `S = 1024`) x one head, the KV tile 64 keys.
pub fn g1250_mla_prefill(dtype: &str, causal: bool, sparse: bool, s: u64) -> Option<Composition> {
    let k = dispatch::g1250_mla_prefill_kernel(dtype, causal, sparse, s, 192, 128)?;
    let bm = dispatch::g1250_mla_prefill_query_block(&k) as u32;
    Some(make("mla_prefill_g1250", "dispatch::g1250_mla_prefill_kernel", vec![k], 1, Some((bm, 64))))
}

/// gfx1250 hierarchical compressed KV (R latent rows -> one RMSNorm row, bf16 / MXFP8).
pub fn g1250_compress_kv(r: u64, dtype: &str, d: u64) -> Option<Composition> {
    let k = dispatch::g1250_compress_kv_kernel(r, dtype, d)?;
    Some(make("compress_kv_g1250", "dispatch::g1250_compress_kv_kernel", vec![k], 1, Some((8, d as u32))))
}

/// gfx1250 paged MQA logits (`dtype` `fp8` | `fp8_preshuf` | `mxfp4`): the S / M / L kernel of `dispatch::g1250_mqa_logits_kernel`; `splits` = the context chunks of the Small form (grid y, from
/// `dispatch::g1250_mqa_split`), the tile (query rows per CTA, keys per page).
pub fn g1250_mqa_logits(t: u64, h: u64, ctx: u64, dtype: &str, wgps: u64) -> Option<Composition> {
    let k = dispatch::g1250_mqa_logits_kernel(t, h, ctx, dtype)?;
    let splits = if k.contains("_preshuf_") { dispatch::g1250_mqa_pre_split(t, ctx).1 as u32 } else if k.ends_with("_s") { dispatch::g1250_mqa_split(t, ctx, wgps).1 as u32 } else { 1 };
    let rows = if k.ends_with("_rowgrp") { 16 } else { 1 };
    Some(make("mqa_logits_g1250", "dispatch::g1250_mqa_logits_kernel / g1250_mqa_split", vec![k], splits, Some((rows, 64))))
}

/// gfx1250 per-row top-K (`mode` `decode` | `prefill` | `plain`): the kernel of `dispatch::g1250_topk_plan` (the exact select, the one-CTA sampled-pivot `_regs32x512` at `M`, the multi-CTA `_msamp<G>` at `L`; `splits` = the CTAs of a row); the tile is (one row per CTA group, K outputs).
pub fn g1250_topk_per_row(rows: u64, ctx: u64, k: u64, mode: &str) -> Option<Composition> {
    let p = dispatch::g1250_topk_plan(rows, ctx, k, mode)?;
    Some(make("topk_per_row_g1250", "dispatch::g1250_topk_plan", vec![p.kernel], p.ctas_per_row, Some((1, k as u32))))
}

/// gfx1250 rotate + MX quantization of `[T, H, 128]` rows (`dtype` `mxfp8` | `mxfp4`, `invrope`: the inverse RoPE ahead of the rotation): the regime kernel of `dispatch::g1250_rotate_quant_kernel`;
/// the tile is (heads per CTA, 128).
pub fn g1250_rotate_quant(t: u64, h: u64, dtype: &str, invrope: bool) -> Option<Composition> {
    let k = dispatch::g1250_rotate_quant_kernel(t, h, dtype, invrope)?;
    let heads = if k.ends_with("_s") { 16 } else { 8 };
    Some(make("rotate_quant_g1250", "dispatch::g1250_rotate_quant_kernel", vec![k], 1, Some((heads, 128))))
}

/// The gfx1250 DSA indexer of `t` query tokens: [rotate + quantize the queries ->] paged MQA logits over `ctx` keys -> per-row top-`k` (decode form) as ONE composition, the kernels in launch order
/// `[rotate_quant, paged_mqa_logits, topk_per_row]`; `splits` = the context chunks of the logits kernel, the tile that of the logits kernel. `rotate`: the quantizing kernel is part of the launch (`None`:
/// the queries arrive quantized); `dtype` `fp8` | `mxfp4` is the query / key format (`mxfp8` / `mxfp4` for the rotate kernel).
pub fn g1250_dsa_indexer(t: u64, h: u64, ctx: u64, k: u64, dtype: &str, rotate: Option<bool>, wgps: u64) -> Option<Composition> {
    let mqa = g1250_mqa_logits(t, h, ctx, dtype, wgps)?;
    let top = g1250_topk_per_row(t, ctx, k, "decode")?;
    let mut ks = Vec::new();
    if let Some(inv) = rotate {
        ks.extend(g1250_rotate_quant(t, h, if dtype == "fp8" { "mxfp8" } else { "mxfp4" }, inv)?.kernels);
    }
    ks.extend(mqa.kernels.clone());
    ks.extend(top.kernels);
    Some(Composition { family: "dsa_indexer_g1250", kernels: ks, splits: mqa.splits, tile: mqa.tile, rule: "dispatch::g1250_{rotate_quant,mqa_logits,topk_per_row}_kernel", facts: None })
}

/// The gfx1250 fused MoE layer (docs/g1250-moe-mhc.md): route sort -> quantizing scatter -> grouped stage 1 (clamped SwiGLU + MX quantization) -> grouped stage 2 (+ `moe_gather_reduce` unless the Small form
/// combines atomically) as ONE composition, the kernels in launch order; `splits` = the experts / routed groups are not split (1), the tile = (the M tile `BM`, the 128 output columns of a CTA).
/// `dtype`: `a8w4` | `a4w4` (`mxfp8` / `mxfp4`). None: a shape outside the kernels.
pub fn g1250_fused_moe(m: u64, e: u64, k: u64, d: u64, inter: u64, dtype: &str) -> Option<Composition> {
    g1250_fused_moe_ex(m, e, k, d, inter, dtype, false)
}

/// `g1250_fused_moe` with the shared expert added in the combine (`shared`).
pub fn g1250_fused_moe_ex(m: u64, e: u64, k: u64, d: u64, inter: u64, dtype: &str, shared: bool) -> Option<Composition> {
    let p = dispatch::g1250_moe_plan_ex(m, e, k, d, inter, dtype, shared)?;
    let (bm, kernels) = (p.bm as u32, p.kernels());
    Some(Composition { family: "moe_g1250", kernels, splits: 1, tile: Some((bm, 128)), rule: "dispatch::g1250_moe_plan_ex (Small BM 16, Medium BM 32, Large BM 64, pre-shuffled weights, all with moe_gather_reduce)", facts: None })
}

/// The gfx1250 hyper-connection seam (`hc` = 4): the kernels of `dispatch::g1250_mhc_plan` (optionally fused with the RMSNorm + MXFP8 quantization): the one kernel for `t > 64`, else the split
/// form (`dot_part` -> `apply`); the tile is (tokens per CTA = 1, the stream width `d`), `splits` = the 8 waves per token (one kernel) / the column slices of the split projection.
pub fn g1250_mhc(t: u64, hc: u64, d: u64, fuse_rmsnorm_mxfp8: bool, preshuf: bool) -> Option<Composition> {
    let p = dispatch::g1250_mhc_plan(t, hc, d, fuse_rmsnorm_mxfp8, preshuf)?;
    let splits = if p.kernels.len() == 1 { 8 } else { p.splits };
    Some(make("mhc_g1250", "dispatch::g1250_mhc_plan", p.kernels, splits, Some((1, d as u32))))
}

/// The single-launch WMMA hyper-connection seam (`dispatch::g1250_mhc_wmma_plan`, opt-in until its hardware numbers: `g1250_mhc` stays the dispatched form): `hc_sinkhorn_wmma_g1250_hc4_d<D>[_s<SPLIT>]`,
/// tile (16 tokens, the stream width `d`), `splits` = the column CTAs per token tile.
pub fn g1250_mhc_wmma(t: u64, hc: u64, d: u64, fuse_rmsnorm_mxfp8: bool, preshuf: bool) -> Option<Composition> {
    let p = dispatch::g1250_mhc_wmma_plan(t, hc, d, fuse_rmsnorm_mxfp8, preshuf)?;
    let mut c = make("mhc_wmma_g1250", "dispatch::g1250_mhc_wmma_plan", vec![p.kernel], p.splits, Some((16, d as u32)));
    c.facts = None;
    Some(c)
}

/// The delayed hyper-connection seam (`dispatch::g1250_mhc_mega_plan`, opt-in: the `mega_mhc` dataflow): `hc_mega_wmma_g1250_hc4_d<D>[_s<SPLIT>]`, tile (16 tokens, `d`).
pub fn g1250_mhc_mega(t: u64, hc: u64, d: u64, fuse_rmsnorm_mxfp8: bool, preshuf: bool) -> Option<Composition> {
    let p = dispatch::g1250_mhc_mega_plan(t, hc, d, fuse_rmsnorm_mxfp8, preshuf)?;
    let mut c = make("mhc_mega_g1250", "dispatch::g1250_mhc_mega_plan", vec![p.kernel], p.splits, Some((16, d as u32)));
    c.facts = None;
    Some(c)
}

impl Composition {
    /// The composition as JSON (`amdc compose`).
    pub fn to_json(&self) -> String {
        let ks: Vec<String> = self.kernels.iter().map(|k| format!("\"{k}\"")).collect();
        let tile = self.tile.map(|(r, c)| format!("[{r},{c}]")).unwrap_or_else(|| "null".into());
        let facts = match self.facts {
            None => "null".to_string(),
            Some(f) => {
                let rings: Vec<String> = f
                    .rings
                    .iter()
                    .map(|r| format!("{{\"name\":\"{}\",\"slots\":{},\"bytes_per_slot\":{},\"owner\":\"{}\"}}", r.name, r.slots, r.bytes_per_slot, if r.wave_private { "wave" } else { "cta" }))
                    .collect();
                format!("{{\"threads\":{},\"waves\":{},\"phases\":{},\"units\":{},\"lds_bytes\":{},\"rings\":[{}]}}", f.threads, f.waves, f.phases, f.units, f.lds_bytes, rings.join(","))
            }
        };
        format!("{{\"family\":\"{}\",\"kernels\":[{}],\"splits\":{},\"tile\":{},\"rule\":\"{}\",\"plan\":{}}}", self.family, ks.join(","), self.splits, tile, self.rule, facts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_gemm_composition_names_the_kernels_the_tile_and_the_splits() {
        let c = gemm("fp8_blockscale", 64, 8192, 8192, 256).unwrap();
        assert_eq!(c.family, "gemm");
        assert_eq!(c.tile, Some((32, 128)));
        assert!(c.kernels[0].ends_with("_32_splitk_lc") && c.kernels.len() == 1 && c.splits > 1, "{c:?}");
        let c2 = gemm("fp8_blockscale", 128, 4096, 8192, 256).unwrap();
        assert_eq!(c2.tile, Some((64, 128)));
        assert!(c2.kernels[0].ends_with("_64_splitk") && c2.kernels.len() == 2 && c2.splits > 1, "{c2:?}");
        assert!(gemm("nope", 1, 1, 1, 256).is_none());
    }

    #[test]
    fn the_g1250_row_compositions_name_the_regime_kernel() {
        let c = g1250_rmsnorm_quant(4, 7168, "mxfp8", false, true).unwrap();
        assert_eq!((c.family, c.splits, c.tile), ("rows_g1250", 4, Some((1, 7168))));
        assert_eq!(c.kernels, vec!["add_rmsnorm_quant_mxfp8_g1250_n7168_w4_pk_one".to_string()]);
        let c = g1250_rmsnorm_quant(256, 7168, "mxfp4", true, false).unwrap();
        assert_eq!((c.splits, c.tile), (4, Some((1, 7168))));
        let c = g1250_rmsnorm_quant(4096, 7168, "mxfp8", false, false).unwrap();
        assert_eq!((c.splits, c.tile), (4, Some((2, 7168))));
        let c = g1250_rmsnorm_quant(2, 3072, "mxfp8", false, false).unwrap();
        assert_eq!((c.splits, c.tile), (8, Some((1, 3072))));
        assert_eq!(g1250_swiglu_quant(2, 2304, "mxfp8", false).unwrap().kernels, vec!["swiglu_limit_quant_mxfp8_g1250_d2304_s".to_string()]);
        assert_eq!(g1250_dual_rmsnorm_quant(1, 1536, 512, "mxfp8", false).unwrap().kernels, vec!["dual_rmsnorm_quant_mxfp8_g1250_q1536_kv512_w4_pk_one".to_string()]);
        assert!(g1250_qknorm_rope_cache("neox", "fp8", 8, 128, 64).is_some() && g1250_rmsnorm_quant(1, 100, "mxfp8", false, false).is_none());
    }

    #[test]
    fn the_prefill_rules_add_the_combine_kernel_when_they_split() {
        let c = prefill_bf16(1, 8, 4096, 4096, false, 256);
        assert_eq!(c.kernels.len() == 2, c.splits > 1);
        let json = c.to_json();
        assert!(json.starts_with("{\"family\":\"prefill_bf16\"") && json.contains("\"plan\":"), "{json}");
    }
    #[test]
    fn the_g1250_mla_compositions_name_the_kernels_and_the_reduce() {
        let c = g1250_mla_decode(2, 16, 16384, 256).unwrap();
        assert_eq!((c.family, c.splits, c.tile), ("mla_decode_g1250", 16, Some((16, 64))));
        assert_eq!(c.kernels, vec!["mla_decode_g1250_qh16_kvsplit".to_string(), "mla_reduce_g1250_d512_s16".to_string()]);
        let c = g1250_mla_decode(256, 64, 4096, 256).unwrap();
        assert_eq!((c.splits, c.tile, c.kernels.len()), (1, Some((64, 64)), 1));
        let c = g1250_mla_sparse(4, 32, 1024, true, 256).unwrap();
        assert_eq!(c.kernels[0], "mla_decode_sparse_g1250_qh32_ih_tdm_2src_kvsplit");
        assert_eq!(g1250_mla_prefill("bf16", true, false, 2048).unwrap().kernels, vec!["mla_prefill_g1250_bf16_m32x8_causal".to_string()]);
        assert_eq!(g1250_compress_kv(2, "bf16", 512).unwrap().kernels, vec!["fused_compress_kv_g1250_r2_d512_bf16".to_string()]);
        assert!(g1250_mla_decode(1, 24, 64, 256).is_none() && g1250_mla_prefill("bf16", false, false, 100).is_none());
    }
    #[test]
    fn the_g1250_gemm_compositions_name_the_regime_kernels_and_the_reduce() {
        let c = g1250_gemm("mxfp8", 1, 2048, 7168, 256).unwrap();
        assert_eq!((c.family, c.splits, c.tile), ("gemm_g1250", 7, Some((32, 128))));
        assert_eq!(c.kernels, vec!["gemm_a8w8_mxfp8_g1250_32x128_splitk_r3_la_k2".to_string(), "gemm_splitk_reduce_g1250_s7_w8".to_string()]);
        let c = g1250_gemm("mxfp8", 4096, 4096, 4096, 256).unwrap();
        assert_eq!((c.splits, c.tile, c.kernels.len()), (1, Some((256, 256)), 1));
        assert_eq!(g1250_gemm("bf16_router", 8, 384, 7168, 256).unwrap().tile, None);
        let c = g1250_bmm("bf16", 128, 1, 512, 128).unwrap();
        assert_eq!((c.family, c.tile), ("bmm_g1250", Some((32, 128))));
        assert!(g1250_gemm("mxfp8", 8, 100, 4096, 256).is_none() && g1250_bmm("mxfp8", 8, 1, 100, 128).is_none());
    }
    #[test]
    fn the_g1250_indexer_compositions_chain_the_three_kernels() {
        let c = g1250_dsa_indexer(1, 64, 4096, 512, "fp8", Some(true), 256).unwrap();
        assert_eq!((c.family, c.splits, c.tile), ("dsa_indexer_g1250", 32, Some((1, 64))));
        assert_eq!(c.kernels, vec!["rotate_quant_g1250_mxfp8_h64_d128_invrope_s".to_string(), "paged_mqa_logits_g1250_fp8_h64_d128_s".to_string(), "topk_per_row_g1250_decode_f32_k512_reg4".to_string()]);
        let c = g1250_dsa_indexer(2048, 32, 8192, 2048, "mxfp4", None, 256).unwrap();
        assert_eq!(c.kernels, vec!["paged_mqa_logits_g1250_mxfp4_h32_d128_s".to_string(), "topk_per_row_g1250_decode_f32_k2048_reg8".to_string()]);
        assert_eq!(g1250_mqa_logits(8, 16, 4096, "fp8", 256).unwrap().splits, 32); // 4096 keys = 64 pages: 32 chunks of 2 pages
        assert_eq!(g1250_mqa_logits(8, 16, 256, "fp8", 256).unwrap().splits, 1);
        assert_eq!(g1250_rotate_quant(1024, 16, "mxfp4", false).unwrap().kernels, vec!["rotate_quant_g1250_mxfp4_h16_d128_s".to_string()]);
        assert!(g1250_dsa_indexer(1, 24, 4096, 512, "fp8", None, 256).is_none());
    }
    #[test]
    fn the_g1250_moe_and_mhc_compositions() {
        let c = g1250_fused_moe(8, 256, 8, 7168, 2048, "a8w4").unwrap();
        assert_eq!((c.family, c.tile, c.kernels.len()), ("moe_g1250", Some((16, 128)), 4));
        let c = g1250_fused_moe_ex(1024, 384, 6, 7168, 3072, "a4w4", true).unwrap();
        assert_eq!((c.tile, c.kernels.len(), c.kernels.last().unwrap().as_str()), (Some((64, 128)), 4, "moe_gather_reduce_g1250_k6_d7168_shared"));
        assert!(g1250_fused_moe(8, 256, 8, 7100, 2048, "a8w4").is_none());
        let c = g1250_mhc(4096, 4, 7168, true, false).unwrap();
        assert_eq!((c.family, c.splits, c.kernels), ("mhc_g1250", 8, vec!["hc_sinkhorn_mix_g1250_hc4_d7168_rmsnorm_mxfp8".to_string()]));
        let c = g1250_mhc(16, 4, 7168, true, false).unwrap();
        assert_eq!((c.family, c.splits), ("mhc_g1250", 14));
        assert_eq!(c.kernels, vec!["hc_sinkhorn_dot_part_g1250_hc4_d7168".to_string(), "hc_sinkhorn_apply_g1250_hc4_d7168_rmsnorm_mxfp8".to_string()]);
        assert!(g1250_mhc(16, 2, 7168, false, false).is_none());
        let c = g1250_mhc_wmma(128, 4, 7168, true, false).unwrap();
        assert_eq!((c.family, c.splits, c.tile, c.kernels), ("mhc_wmma_g1250", 32, Some((16, 7168)), vec!["hc_sinkhorn_wmma_g1250_hc4_d7168_s32_rmsnorm_mxfp8".to_string()]));
        assert_eq!(g1250_mhc_wmma(4096, 4, 5120, false, false).unwrap().splits, 1);
        let c = g1250_mhc_mega(128, 4, 5120, true, false).unwrap();
        assert_eq!((c.family, c.splits, c.tile, c.kernels), ("mhc_mega_g1250", 32, Some((16, 5120)), vec!["hc_mega_wmma_g1250_hc4_d5120_s32_rmsnorm_mxfp8".to_string()]));
        assert!(g1250_mhc_mega(4096, 4, 7168, false, false).is_none());
        assert!(g1250_mhc_wmma(16, 2, 7168, false, false).is_none());
    }
}
