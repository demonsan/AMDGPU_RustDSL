//! Host-side dispatch rules for the shipped kernel families (measured same-run against the vendor kernels; docs/op-coverage-design.md
//! §7.4 / §7.5). Pure functions of the problem shape and the CU count: a launcher picks the kernel name and the grid with them.

/// fp8 blockscale GEMM: (CTA rows, split-K S). 128 x 128 (`gemm_a8w8_blockscale`) when that grid is at least two CTAs per CU; else 64 x 128
/// (`gemm_a8w8_blockscale_64`, `_64_splitk` + `gemm_splitk_reduce_s<S>`) with the smallest S <= 4 (power of two, K whole 128-groups per
/// part) giving S CTAs >= CUs. Same run (us, ours / best aiter BpreShuffle tile): 1024x4096x8192 68.0 / 62.5 (was 71.4 with 128 S2),
/// 512x7168x7168 60.3 / 51.3 (64.1), 256x7168x4096 S2 25.3 / 16.9 (29.4), 128x4096x8192 S4 20.9 / 22.3 (27.1), 64x8192^2 S4 22.5 / 23.0
/// (27.2); 4096^3 and 2048x7168^2 stay 128 x 128 (122.7 / 129.3, 185.2 / 187.2).
/// The 64-row forms run the 3-slot ring with the scales through the DMA stage (`GemmConfig::depth3`): 1024x4096x8192 64.1, 512x7168^2 51.0,
/// 256x7168x4096 18.5 (S 1 now best; the rule's S 2 23.6), 128x4096x8192 S4 15.4, 64x8192^2 S4 19.2 us.
pub fn blockscale_config(m: u64, n: u64, k: u64, cus: u64) -> (u32, u32) {
    if m.div_ceil(128) * n.div_ceil(128) >= 2 * cus {
        return (128, 1);
    }
    let c = m.div_ceil(64) * n.div_ceil(128);
    // (3-slot 64-row forms: a grid of >= 3/4 of the CUs runs unsplit - 256x7168: S1 18.5 vs S2 23.6 us blockscale)
    let mut s = 1u64;
    while s < 4 && c * s < cus && 4 * c < 3 * cus && k % (256 * s) == 0 {
        s *= 2;
    }
    (64, s as u32)
}
/// bf16 prefill (`fmha_fwd_hd128_bf16_v3[_causal]`): the number of key parts S of the `_ks` form (1 = the plain kernel). Small grids (fewer
/// CTAs than CUs; causal grids are halved by the q-tile pairing) split each q tile's key range: measured B1 H8 4096^2 533 -> 601 TF/s (S = 2),
/// causal 259 -> 346 (S = 4), causal B2 H8 1000x1300 78 -> 94; S <= 4.
pub fn bf16_prefill_key_splits(b: u64, h: u64, sq: u64, sk: u64, causal: bool, cus: u64) -> u32 {
    let tiles = sq.div_ceil(256);
    let ctas = b * h * if causal { tiles.div_ceil(2) } else { tiles };
    let mut s = 1u64;
    // at least two 128-key tiles per part
    while s < 4 && ctas * s < cus && sk.div_ceil(128) >= 4 * s {
        s *= 2;
    }
    s as u32
}

/// The decode16 kernel for a launch (bf16, hd128, G <= 16).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decode16Plan {
    /// `pa_decode16_bf16_hd128_p<P>_f`: S = 1, the CTA's 4 wave partials merged in LDS, bf16 out, no combine kernel
    Fused,
    /// `pa_decode16_bf16_hd128_p<P>_c` with S splits: the last-arriving CTA of a (b, hk) merges the S partials (single-lane ticket), no
    /// combine kernel
    LastC(u32),
}

/// decode16 dispatch (B, HK, context length): grids of n = B HK >= 256 work groups run the fused form; smaller grids the last-arriver form
/// `_c` with the smallest power-of-two S giving n S >= 256 CTAs, capped at ctx / 512 keys per split (at least 1; S = 1 runs the fused form).
/// Measured (H 64, HK 8, page 16, us; same run; aiter `pa_bf16_noquant_gqa8_1tg_4w` in brackets) - the previous rule (split + combine
/// kernel with S = smallest n S >= 512, 64-key tiles `_k64` for n < 64; removed) in parentheses:
///   B4   ctx 1024 / 2048 / 8192: `_c` S2 11.9 / S4 15.7 / S8 28.8   (18.6 / 22.4 / 33.0)   [8.0 / 14.3 / 35.7]
///   B8                          : `_c` S2 12.0 / S4 19.6 / S4 40.5   (25.7 / 31.5 / 53.0)   [8.1 / 14.8 / 42.8]
///   B16                         : `_c` S2 15.8 / S2 24.1 / S2 89.8   (24.0 / 31.9 / 98.6)   [11.0 / 18.5 / 88.3]
///   B32                         : fused  20.4 / 35.8 / 166.6        (26.7 / 42.1 / 175.6)  [17.0 / 31.2 / 149.6]
///   B64, B128                   : fused (unchanged) 33.9 / 83.8 / 303.0, 81.9 / 157.8 / 588.3   [30.6 / 77.4 / 271.6, 74.6 / 146.5 / 540.8]
/// (`_c` with S = 1 and the split forms were slower than these everywhere in the grid.)
pub fn decode16_plan(b: u64, hk: u64, ctx: u64) -> Decode16Plan {
    let n = b * hk;
    if n >= 256 || (n >= 128 && ctx <= 4096) {
        return Decode16Plan::Fused;
    }
    let cap = (ctx / 512).max(1);
    let mut s = 1u64;
    while n * s < 256 && s * 2 <= cap {
        s *= 2;
    }
    if s == 1 {
        Decode16Plan::Fused
    } else {
        Decode16Plan::LastC(s as u32)
    }
}

/// The kernel name and split count of a decode16 plan for page size `page` (the last-arriver form exists for pages >= 16; smaller pages run
/// the fused form).
pub fn decode16_kernel(page: u32, plan: Decode16Plan) -> (String, u32) {
    let plan = if page < 16 { Decode16Plan::Fused } else { plan };
    match plan {
        Decode16Plan::Fused => (format!("pa_decode16_bf16_hd128_p{page}_f"), 1),
        Decode16Plan::LastC(s) => (format!("pa_decode16_bf16_hd128_p{page}_c"), s),
    }
}

/// Causal attention backward: the causal kernels (longest-first launch order built in: `fmha_bwd_dq_hd128_bf16_causal` / `fmha_bwd_dkdv_hd128_bf16_causal` grid
/// (H, B, tiles), heaviest tile first: the hardware dispatcher takes workgroups in linear order, so long tiles start first). Same run vs the
/// key-tile-fastest grid / the paired dkdv (archive/bwd-dkdv-pair): B1 H16 4096² 598 / 450 -> 407 us, B4 H8 2048² 323 / 249 -> 228,
/// B1 H8 HK2 2048² 174 / 186 -> 167, B2 H8 HK2 1000x1500 118 / 151 -> 113.
pub fn bwd_causal_kernels() -> (&'static str, &'static str) {
    ("fmha_bwd_dq_hd128_bf16_causal", "fmha_bwd_dkdv_hd128_bf16_causal")
}

/// Fill of the CUs (percent of `cus`, counted in 256 x 256 CTAs) from which the 256-row GEMM form beats the 128-row one. Measured same-run on MI355X (7 interleaved repetitions,
/// K = 4096, N = 4096 and 7168, M = 1024 .. 4096 in steps of 256; bf16, int8 and fp8 per-token x per-channel agree): the 128 x 128 form wins up to 128 CTAs of 256 (fill 50 %: bf16 2048x4096 74.3 vs 80.1 us,
/// int8 41.8 vs 47.0, fp8 40.3 vs 46.1; 112 CTAs 1024x7168: 37.7 vs 44.7 int8), the 256 x 256 form wins from 140 CTAs (fill 55 %: 1280x7168 int8 48.6 vs 56.7, bf16 83.6 vs 96.7, fp8 47.4 vs 55.6;
/// 144 CTAs 2304x4096: 48.9 vs 57.5) with the gap growing to 17 - 28 % at fill 88 - 98 % (2048x7168 int8 59.5 vs 74.4, fp8 58.3 vs 73.2, bf16 101.4 vs 126.5). The threshold is the midpoint of the
/// last loss (128 CTAs) and the first win (140), 53 %. (The previous rule, 100 %, picked the 128 form for the whole 50 - 100 % band, 15 - 28 % slower.)
const F256_PERCENT: u64 = 53;

/// The 64 x 128 GEMM form's time model (us), fitted to the measured same-run times of `tools/compose_search.py check-gemm` (7 interleaved repetitions, M = 64 .. 512, N = 4096 / 7168, K = 4096 /
/// 8192; docs/compose-gemm-evidence.md): `a + b K / (4096 S) + [S > 1] (r0 + r1 S M N / 8e6)` for a one-round grid (`c S <= CUs`, c = ceil(M/64) ceil(N/128)): a fixed launch + epilogue part, the K loop split S
/// ways, and the split-K reduce (fixed + the S fp32 partials of the M x N output). Constants per operand width: (a, b, r0, r1). Mean error 5.6 % (8-bit, 72 points), 7.6 % (bf16, 27 points); the rule built on
/// it has 0.0 - 0.1 % mean regret against the measured best split (the previous rule: 9.5 % mean, 45 % worst, on the 8-bit kinds).
const SPLIT64_8BIT: (f64, f64, f64, f64) = (2.55, 10.13, 0.86, 22.25);
const SPLIT64_BF16: (f64, f64, f64, f64) = (0.63, 22.18, 0.96, 27.90);

fn split64_us(p: (f64, f64, f64, f64), m: u64, n: u64, k: u64, s: u64) -> f64 {
    let split = if s > 1 { p.2 + p.3 * (s * m * n) as f64 / 8.0e6 } else { 0.0 };
    p.0 + p.1 * k as f64 / (4096.0 * s as f64) + split
}

/// The split-K factor of the 64-row form: the S in {1, 2, 4} the model predicts fastest among those the kernels allow (the reduce covers N in 1024-column blocks, the 3-slot ring needs whole 256-element K
/// pairs per part) and that keep the grid within one round (`c S <= CUs`).
fn split64(p: (f64, f64, f64, f64), m: u64, n: u64, k: u64, cus: u64) -> u32 {
    let c = m.div_ceil(64) * n.div_ceil(128);
    let mut best = (split64_us(p, m, n, k, 1), 1u64);
    for s in [2u64, 4] {
        if c * s <= cus && n % 1024 == 0 && k % (256 * s) == 0 {
            let t = split64_us(p, m, n, k, s);
            if t < best.0 {
                best = (t, s);
            }
        }
    }
    // S = 8 where S = 4 leaves half of the CUs idle (N = 4096: c = 32, 8 x 32 = 256 CTAs): measured on MI355X (gfx950), 7 interleaved repetitions, `compose_search check-gemm` M = 1 .. 64 x N 4096 x K 4096 / 8192 / 14336
    // (docs/compose-gemm-sweeps.md): M <= 16 S8 beats S4 by 5 - 20 % at K <= 8192 (bf16 M1 K4096 7.4 vs 9.2 us, int8 M1 K8192 7.4 vs 9.1, fp8 M16 K8192 7.9 vs 9.1) and ties at K = 14336 (+-1.5 %); M = 32 only ties (K 4096
    // int8 / fp8 S8 +1.3 % worse) and M = 64 loses (S8 5 - 9 % worse), so S4 stays there; the fitted model alone cannot see the fill effect.
    if best.1 == 4 && m <= 16 && c * 8 <= cus && n % 1024 == 0 && k % 2048 == 0 {
        return 8;
    }
    best.1 as u32
}

/// int8 A8W8 GEMM (`gemm_a8w8_i8[_128|_64[_splitk]]`, per-token x per-channel scales; the same rule picks `gemm_a8w8_rowcol_fp8[_128|_64[_splitk]]`): (CTA rows, split-K S). 256 x 256 from 53 % fill of the CUs
/// (`F256_PERCENT`), else 128 x 128 when that grid fills the CUs, else the 64 x 128 3-slot form with the split `split64` predicts. Same MI355X run vs the measured best of the whole candidate set: the
/// evidence shapes of docs/compose-gemm-evidence.md and the sweeps behind `F256_PERCENT` / `SPLIT64_*`. (Earlier evidence vs the best aiter i8gemm tile: 4096^3 68.9 vs 112 us, 2048x4096^2 42.3 vs 55.2,
/// 1024x4096x8192 51.9 vs 50.8, 512x7168x4096 23.6 vs 25.5, 256x7168x4096 20.0 vs 14.0, 128x4096x8192 (S 4) 16.2 vs 17.7, 64x8192^2 (S 4) 19.1 vs 18.9.)
pub fn i8_gemm_config(m: u64, n: u64, k: u64, cus: u64) -> (u32, u32) {
    // the 256 x 256 form from a little over half the CUs filled (`F256_PERCENT`): measured crossover (docs/compose-gemm-evidence.md, fill sweep)
    if (m / 256) * (n / 256) * 100 >= F256_PERCENT * cus {
        return (256, 1);
    }
    if m.div_ceil(128) * n.div_ceil(128) >= cus {
        return (128, 1);
    }
    (64, split64(SPLIT64_8BIT, m, n, k, cus))
}

/// bf16 A16W16 GEMM (`gemm_a16w16_bf16[_128|_128_splitk|_64[_splitk]]`): the int8 rule with the bf16 split constants, plus the 128 x 128 split form: for K >= 6144 and a 128-row grid of 0.625 .. 1 x CUs (bf16
/// is compute-bound enough that two half-K CTAs per CU beat one: K = 8192, M 640 .. 1024 x N 4096, M 384 .. 512 x N 7168: `_128_splitk` S2 5 - 12 % faster than `_64` S1 / `_128` S1, 512x7168x7168 8.9 %;
/// at K = 4096 and above the grid it loses).
pub fn bf16_gemm_config(m: u64, n: u64, k: u64, cus: u64) -> (u32, u32) {
    if (m / 256) * (n / 256) * 100 >= F256_PERCENT * cus {
        return (256, 1);
    }
    let g128 = m.div_ceil(128) * n.div_ceil(128);
    if k >= 6144 && n % 1024 == 0 && k % 256 == 0 && 8 * g128 >= 5 * cus && g128 <= cus {
        return (128, 2);
    }
    if g128 >= cus {
        return (128, 1);
    }
    (64, split64(SPLIT64_BF16, m, n, k, cus))
}

/// MLA decode: (head-parallel form `mla_decode_bf16_hp_p<P>`?, S) of a launch with batch `b`, `h` heads and at most `ctx` context tokens (`u64::MAX` = unknown). The head-parallel form (64 heads per CTA share the KV
/// tiles) for H >= 64 (H128 B64 ctx 4096 P16 232 us vs 348 us for the per-wave form) and, measured on MI355X (docs/compose-mla-moe-evidence.md), also for small batches at short context: B <= 16 and ctx <= 4096
/// (H16: ctx 1024 18.0 vs 35.8 us, ctx 2048 23.9 vs 36.1, ctx 4096 29.4 vs 40.4 at B1; B4 / B16 +22 - 107 %; H32 ctx 2048 B1 +50 %, B16 +25 %; H48 B1 +44 %); the per-wave form (`mla_decode_bf16_p<P>`, 16 heads per CTA,
/// 4 key parts per CTA) otherwise (H16 ctx >= 6144 at B1, every ctx at B64). S = the smallest power of two giving >= 256 CTAs (<= 16): H16 B64 -> 4 (76 us), H128 B64 -> 2.
pub fn mla_config(b: u64, h: u64, ctx: u64) -> (bool, u32) {
    let hp = h >= 64 || (b <= 16 && ctx <= 4096);
    let ctas = b * if hp { h.div_ceil(64) } else { h.div_ceil(16) };
    let mut s = 1u64;
    while s < 16 && ctas * s < 256 {
        s *= 2;
    }
    (hp, s as u32)
}

/// Extended MLA decode dispatch plan: `(form, splits)` where `form` is `"dv4"` (full DK/4+DV/4 collaborative
/// `PairRing` for `H <= 16`, `NS = S`, 2 CTAs/CU = 8 waves/CU — 1.01–1.50x aiter across all H=16 shapes),
/// `"hp"` (head-parallel 64 heads/CTA, `NS = S`), or `"pw"` (per-wave, `NS = 4 * S`).
pub fn mla_plan(b: u64, h: u64, ctx: u64) -> (&'static str, u32) {
    if h <= 16 {
        let ctas = b * h.div_ceil(16);
        let max_s = if ctx >= 16384 && ctx != u64::MAX { 32 } else { 16 };
        let mut s = 1u64;
        while s < max_s && ctas * s < 256 {
            s *= 2;
        }
        return ("dv4", s as u32);
    }
    let (hp, s) = mla_config(b, h, ctx);
    (if hp { "hp" } else { "pw" }, s)
}

/// hd128 bf16 prefill: the kernel and key splits. Non-causal: `fmha_fwd_hd128_bf16_v3` (S = 1) or its `_ks` form (small grids,
/// `bf16_prefill_key_splits`). Causal: the paired v3 (`_causal`, `_causal_ks` for small grids), except tiny grids (< 64 paired CTAs), where
/// the 128-row v1 `fmha_fwd_hd128_bf16_causal` measured faster (B2 H8 HK2 1000 x 1300: 123 vs 94 TF/s). (hd64 / hd256, sliding window and
/// varlen stay on the v1 family.)
/// Causal re-measured 2026-11-09 with the assembling `_causal_ks` (backend SGPR fix) and the q16 combine (us; aiter / paired / v1 / ks2 / ks4):
/// B1 H8 4096^2 91 / 119 / 98 / 86 / 74; 2048^2 52 / 69 / 49 / 51 / 42; B2 H8 HK2 1000 x 1300 47 / 63 / 36 / 50 / 43; B1 H16 4096^2
/// 108 / 133 / 150 / 122 / 157; B4 H16 1024^2 42 / 51 / 51 / 59 / 86; B1 H8 8192^2 192 / 239 / 280 / 203 / 226. So: v1 only for tiny grids
/// with short keys (< 16 key tiles), and no causal key split below 16 key tiles.
/// With the 128-row / 64-key `_causal_q128` form (same run, us; aiter / paired / v1 / q128): B4 H16 1024^2 41.6 / 51.5 / 51.5 / 40.6;
/// B1 H32 HK8 2048^2 62.7 / 77.2 / 81.7 / 65.1; B2 H16 1024^2 36.7 / 47.6 / 32.9 / 34.6; B4 H8 1024^2 36.9 / 47.2 / 32.9 / 34.4; B8 H16 1024^2
/// 54.5 / 65.5 / 94.2 / 69.3; B1 H8 2048^2 (P = 32) keeps `_causal_ks` S4 (42.3 vs 51.4). With P = the paired 256-row grid: short keys and
/// P < CUs / 2 -> v1; CUs / 2 <= P < CUs with <= 16 key tiles -> `_causal_q128`.
pub fn bf16_prefill_kernel(b: u64, h: u64, sq: u64, sk: u64, causal: bool, cus: u64) -> (&'static str, u32) {
    let short = sk.div_ceil(128) < 16;
    let paired = b * h * sq.div_ceil(256).div_ceil(2);
    if causal && paired < cus / 2 && short {
        return ("fmha_fwd_hd128_bf16_causal", 1);
    }
    if causal && paired >= cus / 2 && paired < cus && sk.div_ceil(128) <= 16 {
        return ("fmha_fwd_hd128_bf16_v3_causal_q128", 1);
    }
    let s = if causal && short { 1 } else { bf16_prefill_key_splits(b, h, sq, sk, causal, cus) };
    let name = match (causal, s > 1) {
        (false, false) => "fmha_fwd_hd128_bf16_v3",
        (false, true) => "fmha_fwd_hd128_bf16_v3_ks",
        (true, false) => "fmha_fwd_hd128_bf16_v3_causal",
        (true, true) => "fmha_fwd_hd128_bf16_v3_causal_ks",
    };
    (name, s)
}

/// Per-tensor FP8 prefill (`fmha_fwd_hd128_fp8pt_v3*`): the kernel and key splits. U = B H ceil(SQ / 256) (the unpaired q-tile grid). U < CUs:
/// the KV-split form (`_kvsplit` / `_causal_kvsplit` + `fmha_fwd_hd128_mxfp8_v3_kvsplit_combine8h`) with the smallest S giving U S >= CUs
/// (S <= 4, at least two key tiles per part); else the plain kernel (causal: the paired one). Measured (same run, us, plain / split / aiter):
/// B1 H8 2048^2 37.7 / 24.6 (S4) / 33.2, 4096^2 71.0 / 55.3 (S2) / 63.7; causal 2048^2 50.4 / 25.2 (S4) / 41.1, 4096^2 90.8 / 51.3 (S2) / 68.2;
/// at U = 256 the split loses (B4 H16 1024^2 32.3 vs 47.6 S2; causal 40.0 vs 45.6).
pub fn fp8pt_prefill_kernel(b: u64, h: u64, sq: u64, sk: u64, causal: bool, cus: u64) -> (&'static str, u32) {
    let u = b * h * sq.div_ceil(256);
    let mut s = 1u64;
    while s < 4 && u * s < cus && sk.div_ceil(128) >= 4 * s {
        s *= 2;
    }
    let name = match (causal, s > 1) {
        (false, false) => "fmha_fwd_hd128_fp8pt_v3",
        (false, true) => "fmha_fwd_hd128_fp8pt_v3_kvsplit",
        (true, false) => "fmha_fwd_hd128_fp8pt_v3_causal",
        (true, true) => "fmha_fwd_hd128_fp8pt_v3_causal_kvsplit",
    };
    (name, s as u32)
}

/// MLA prefill hd192/hd128 (`fmha_fwd_hd192_hd128_bf16_v3*`): the kernel and key splits. Non-causal: the plain kernel, `_ks` on small grids. Causal, by the
/// unpaired grid U = B H ceil(SQ / 256): U >= 2 CUs -> the paired `_causal` (B4 H16 2048^2 173 -> 130 us, B1 H128 1024^2 101 -> 80, vendor
/// 128 / 82); smaller grids the unpaired `_causal_np` (B1 H16 4096^2 143 vs 156 paired, B2 H16 2048^2 89 vs 93), and when U <= CUs / 2 with
/// >= 32 key tiles the unpaired key split `_causal_ks` S = 2 (B1 H8 4096^2 104 vs 121; B1 H16 2048^2, 16 key tiles, stays unsplit: 72 vs 75).
pub fn hd192_prefill_kernel(b: u64, h: u64, sq: u64, sk: u64, causal: bool, cus: u64) -> (&'static str, u32) {
    let u = b * h * sq.div_ceil(256);
    if !causal {
        // small grids: the key split `_ks` (fp32 partials + attn_combine_bf16_hd128_q16). U <= CUs / 4: S = 4 (B1 H8 2048^2 66.6 -> 41.3 us);
        // U < CUs with >= 32 key tiles: S = 2 (B1 H8 4096^2 134 -> 112); U = CUs / 2 with 16 key tiles loses (B1 H16 2048^2 76.1 vs 78.9 with
        // the one-row combine)
        if 4 * u <= cus && sk.div_ceil(128) >= 16 {
            return ("fmha_fwd_hd192_hd128_bf16_v3_ks", 4);
        }
        // re-measured after sched's region policy (2026-11-09, us; plain / ks2): B1 H16 2048^2 73.0 / 62.5, B1 H8 4096^2 132.6 / 111.7: S = 2 from
        // 16 key tiles
        if u < cus && sk.div_ceil(128) >= 16 {
            return ("fmha_fwd_hd192_hd128_bf16_v3_ks", 2);
        }
        return ("fmha_fwd_hd192_hd128_bf16_v3", 1);
    }
    if u >= 2 * cus {
        ("fmha_fwd_hd192_hd128_bf16_v3_causal", 1)
    } else if 2 * u <= cus && (sk.div_ceil(128) >= 32 || (4 * u <= cus && sk.div_ceil(128) >= 16)) {
        // (re-measured after the region policy, us; np / np_q128 / ks2: B1 H8 2048^2 64.2 / 52.6 / 48.0, B1 H8 4096^2 120.3 / 103.1 / 89.2;
        // B1 H16 2048^2 70.3 / 57.1 / 59.3)
        ("fmha_fwd_hd192_hd128_bf16_v3_causal_ks", 2)
    } else if 2 * u <= cus {
        // the 128-row / 64-key form (same run, us; np / np_q128 / aiter): B1 H16 2048^2 72.1 / 65.7 / 50.3, B2 H16 1024^2 42.3 / 39.8 / 31.4,
        // B1 H8 2048^2 65.9 / 60.9 / 45.4; at U = 256 it loses (B4 H16 1024^2 52.6 / 60.7)
        ("fmha_fwd_hd192_hd128_bf16_v3_causal_np_q128", 1)
    } else {
        ("fmha_fwd_hd192_hd128_bf16_v3_causal_np", 1)
    }
}

/// Implicit-GEMM conv (`conv{2,3}d_bf16_*`): the CTA (256, or `_c128`). M = NB OD OH OW rows, N = output channels. 256 x 256 CTAs when there
/// are at least CUs / 2 of them, else 128 x 128 (measured: 3x3 C64 K256 NB8 56^2 408 vs 255 TF/s, NB16 28^2 C256 K512 567 vs 345, small
/// shapes ~2x; NB32 28^2 C256 K512 639 (256) vs 595). (Split-K over the conv K was tried: slower and needs K tiles % S == 0 - not kept.)
pub fn conv_cta(m: u64, n: u64, cus: u64) -> u32 {
    if m.div_ceil(256) * n.div_ceil(256) >= cus / 2 {
        256
    } else {
        128
    }
}

/// Total token-expert pairs (M topk) up to which the 64-row MoE tile also wins for 128 - 192 rows per expert (the grid of the 128-row form is too small to fill the CUs).
const MOE_BM64_PAIRS: u64 = 5120;
/// Stage-1 output columns (2 I) per CTA tile in the grid model of the band below.
const MOE_N_TILE: u64 = 128;

/// Fused MoE: block_m (the routing sort's block and the `gemm_moe{1,2}_*` tile rows) of a launch with `m` tokens, `topk`, `experts`, intermediate size `inter` (`u64::MAX` = unknown) on `cus` CUs. 64 (`_bm64` kernels)
/// when the average rows per expert r = M topk / E is below 128; also in the measured band r <= 192 with at most `MOE_BM64_PAIRS` pairs in total when the 128-row stage-1 grid (E x blocks per expert x ceil(2 I / 128) CTAs)
/// fits the CUs (r = 128 exactly: half of them); else 128. Measured, stage 1 + stage 2 (docs/compose-mla-moe-evidence.md; MI355X, D 4096 I 256, 7 interleaved repetitions): the 64-row form wins E16 r 128 / 160 / 192
/// (fp8 +24 / +25 / +12 %, bf16 +27 / +25 / +20 %) and E32 r 128 / 160 (fp8 +7.6 / +12.9 %, bf16 +8.6 / +4.4 %); the 128-row form wins E32 r >= 224 and every E64 shape from r = 128 (E64 r 128: fp8 +12.7 %, bf16 +19 %),
/// E32 r 192 is mixed (pairs 6144 > the cap). With a larger intermediate size the grid of the 128-row form already fills the CUs and the 64-row form LOSES (perf_ab, E16 D2048 I768 M320 / M384 bf16: stage 1 -35 %, hence
/// the grid test). Earlier (stage 1, silu): M256 D7168 I2048 E64 topk8 fp8 420 -> 381 us (aiter 392), fp8bs 530 -> 417 us (aiter 418); M128 D4096 I1024 E8 topk2 fp8bs 53.8 -> 38.0 us; stage 2 + sum also faster
/// (251 -> 222, 262 -> 213 us).
pub fn moe_block_m(m: u64, topk: u64, experts: u64, inter: u64, cus: u64) -> u32 {
    let pairs = m * topk;
    if pairs < 128 * experts {
        return 64;
    }
    if pairs <= 192 * experts && pairs <= MOE_BM64_PAIRS && inter != u64::MAX {
        let blocks = pairs.div_ceil(128 * experts).max(1);
        let grid128 = experts * blocks * (2 * inter).div_ceil(MOE_N_TILE);
        let fits = if pairs > 128 * experts { grid128 <= cus } else { 2 * grid128 <= cus };
        if fits {
            return 64;
        }
    }
    128
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moe_rule() {
        assert_eq!(moe_block_m(256, 8, 64, 2048, 256), 64);
        assert_eq!(moe_block_m(128, 2, 8, 1024, 256), 64);
        assert_eq!(moe_block_m(1024, 2, 8, 1024, 256), 128);
        assert_eq!(moe_block_m(4096, 8, 32, 2048, 256), 128);
        // the measured band at I = 256 (stage-1 grid <= CUs): E16 r 128 / 192 and E32 r 128 / 160 take 64 rows; E32 r 192 / 224 and E64 r 128 / 192 keep 128
        assert_eq!(moe_block_m(256, 8, 16, 256, 256), 64);
        assert_eq!(moe_block_m(384, 8, 16, 256, 256), 64);
        assert_eq!(moe_block_m(512, 8, 32, 256, 256), 64);
        assert_eq!(moe_block_m(640, 8, 32, 256, 256), 64);
        assert_eq!(moe_block_m(768, 8, 32, 256, 256), 128);
        assert_eq!(moe_block_m(896, 8, 32, 256, 256), 128);
        assert_eq!(moe_block_m(1024, 8, 64, 256, 256), 128);
        assert_eq!(moe_block_m(1536, 8, 64, 256, 256), 128);
        // a larger intermediate size fills the CUs at 128 rows: the band does not apply (E16 I768 measured -35 % with 64 rows); an unknown size keeps the old rule
        assert_eq!(moe_block_m(320, 8, 16, 768, 256), 128);
        assert_eq!(moe_block_m(384, 8, 16, 768, 256), 128);
        assert_eq!(moe_block_m(384, 8, 16, u64::MAX, 256), 128);
    }

    #[test]
    fn conv_rule() {
        assert_eq!(conv_cta(25088, 512, 256), 256);
        assert_eq!(conv_cta(12544, 512, 256), 128);
        assert_eq!(conv_cta(25088, 256, 256), 128);
        assert_eq!(conv_cta(6272, 256, 256), 128);
    }

    #[test]
    fn prefill_kernel_rule() {
        assert_eq!(bf16_prefill_kernel(2, 8, 1000, 1300, true, 256).0, "fmha_fwd_hd128_bf16_causal");
        assert_eq!(bf16_prefill_kernel(2, 32, 8192, 8192, true, 256), ("fmha_fwd_hd128_bf16_v3_causal", 1));
        assert_eq!(bf16_prefill_kernel(2, 32, 8192, 8192, false, 256), ("fmha_fwd_hd128_bf16_v3", 1));
        assert_eq!(bf16_prefill_kernel(1, 8, 4096, 4096, false, 256), ("fmha_fwd_hd128_bf16_v3_ks", 2));
        assert_eq!(bf16_prefill_kernel(1, 8, 2048, 2048, true, 256), ("fmha_fwd_hd128_bf16_v3_causal_ks", 4));
        assert_eq!(bf16_prefill_kernel(1, 8, 4096, 4096, true, 256), ("fmha_fwd_hd128_bf16_v3_causal_ks", 4));
        assert_eq!(bf16_prefill_kernel(1, 16, 4096, 4096, true, 256), ("fmha_fwd_hd128_bf16_v3_causal_ks", 2));
        assert_eq!(bf16_prefill_kernel(4, 16, 1024, 1024, true, 256), ("fmha_fwd_hd128_bf16_v3_causal_q128", 1));
        assert_eq!(bf16_prefill_kernel(1, 32, 2048, 2048, true, 256), ("fmha_fwd_hd128_bf16_v3_causal_q128", 1));
        assert_eq!(bf16_prefill_kernel(2, 16, 1024, 1024, true, 256), ("fmha_fwd_hd128_bf16_causal", 1));
        assert_eq!(bf16_prefill_kernel(8, 16, 1024, 1024, true, 256), ("fmha_fwd_hd128_bf16_v3_causal", 1));
    }

    #[test]
    fn blockscale_rule() {
        assert_eq!(blockscale_config(1024, 4096, 8192, 256), (64, 1));
        assert_eq!(blockscale_config(256, 7168, 4096, 256), (64, 1));
        assert_eq!(blockscale_config(512, 7168, 7168, 256), (64, 1));
        assert_eq!(blockscale_config(128, 4096, 8192, 256), (64, 4));
        assert_eq!(blockscale_config(4096, 4096, 4096, 256), (128, 1));
    }

    #[test]
    fn fp8pt_rule() {
        assert_eq!(fp8pt_prefill_kernel(1, 8, 2048, 2048, false, 256), ("fmha_fwd_hd128_fp8pt_v3_kvsplit", 4));
        assert_eq!(fp8pt_prefill_kernel(1, 8, 4096, 4096, true, 256), ("fmha_fwd_hd128_fp8pt_v3_causal_kvsplit", 2));
        assert_eq!(fp8pt_prefill_kernel(4, 16, 1024, 1024, true, 256), ("fmha_fwd_hd128_fp8pt_v3_causal", 1));
        assert_eq!(fp8pt_prefill_kernel(2, 32, 8192, 8192, false, 256), ("fmha_fwd_hd128_fp8pt_v3", 1));
    }

    #[test]
    fn hd192_rule() {
        assert_eq!(hd192_prefill_kernel(4, 16, 2048, 2048, true, 256), ("fmha_fwd_hd192_hd128_bf16_v3_causal", 1));
        assert_eq!(hd192_prefill_kernel(1, 128, 1024, 1024, true, 256), ("fmha_fwd_hd192_hd128_bf16_v3_causal", 1));
        assert_eq!(hd192_prefill_kernel(1, 16, 4096, 4096, true, 256), ("fmha_fwd_hd192_hd128_bf16_v3_causal_np", 1));
        assert_eq!(hd192_prefill_kernel(1, 16, 2048, 2048, true, 256), ("fmha_fwd_hd192_hd128_bf16_v3_causal_np_q128", 1));
        assert_eq!(hd192_prefill_kernel(1, 8, 4096, 4096, true, 256), ("fmha_fwd_hd192_hd128_bf16_v3_causal_ks", 2));
        assert_eq!(hd192_prefill_kernel(1, 8, 4096, 4096, false, 256), ("fmha_fwd_hd192_hd128_bf16_v3_ks", 2));
        assert_eq!(hd192_prefill_kernel(1, 8, 2048, 2048, false, 256), ("fmha_fwd_hd192_hd128_bf16_v3_ks", 4));
        assert_eq!(hd192_prefill_kernel(1, 16, 2048, 2048, false, 256), ("fmha_fwd_hd192_hd128_bf16_v3_ks", 2));
        assert_eq!(hd192_prefill_kernel(1, 8, 2048, 2048, true, 256), ("fmha_fwd_hd192_hd128_bf16_v3_causal_ks", 2));
        assert_eq!(hd192_prefill_kernel(2, 16, 1024, 1024, true, 256), ("fmha_fwd_hd192_hd128_bf16_v3_causal_np_q128", 1));
        assert_eq!(hd192_prefill_kernel(1, 16, 4096, 4096, false, 256), ("fmha_fwd_hd192_hd128_bf16_v3", 1));
    }

    #[test]
    fn mla_rule() {
        assert_eq!(mla_config(64, 16, u64::MAX), (false, 4));
        assert_eq!(mla_config(64, 128, u64::MAX), (true, 2));
        // short context at a small batch: the head-parallel form (measured +22 - 107 % at H16 B1 / 4 / 16, ctx 1024 .. 4096); a long context or a large batch keeps the per-wave form
        assert_eq!(mla_config(4, 16, 2048), (true, 16));
        assert_eq!(mla_config(16, 16, 4096), (true, 16));
        assert_eq!(mla_config(1, 16, 8192), (false, 16));
        assert_eq!(mla_config(64, 16, 2048), (false, 4));
        assert_eq!(mla_config(4, 16, u64::MAX), (false, 16));
    }

    #[test]
    fn prefill_rule() {
        assert_eq!(bf16_prefill_key_splits(1, 8, 4096, 4096, false, 256), 2);
        assert_eq!(bf16_prefill_key_splits(1, 8, 4096, 4096, true, 256), 4);
        assert_eq!(bf16_prefill_key_splits(2, 32, 8192, 8192, false, 256), 1);
    }

    #[test]
    fn decode16_plan_rule() {
        use super::{decode16_kernel, decode16_plan, Decode16Plan as P};
        // the measured winners of the grid in the doc comment
        assert_eq!(decode16_plan(4, 8, 1024), P::LastC(2));
        assert_eq!(decode16_plan(4, 8, 2048), P::LastC(4));
        assert_eq!(decode16_plan(4, 8, 8192), P::LastC(8));
        assert_eq!(decode16_plan(8, 8, 1024), P::LastC(2));
        assert_eq!(decode16_plan(8, 8, 2048), P::LastC(4));
        assert_eq!(decode16_plan(8, 8, 8192), P::LastC(4));
        assert_eq!(decode16_plan(16, 8, 1024), P::Fused);
        assert_eq!(decode16_plan(16, 8, 2048), P::Fused);
        assert_eq!(decode16_plan(16, 8, 4096), P::Fused);
        assert_eq!(decode16_plan(16, 8, 8192), P::LastC(2));
        for ctx in [1024, 2048, 8192] {
            for b in [32, 64, 128] {
                assert_eq!(decode16_plan(b, 8, ctx), P::Fused);
            }
        }
        assert_eq!(decode16_plan(1, 8, 256), P::Fused);
        assert_eq!(decode16_kernel(16, P::LastC(4)), ("pa_decode16_bf16_hd128_p16_c".to_string(), 4));
    }

    #[test]
    fn mla_plan_rule() {
        assert_eq!(super::mla_plan(1, 16, 2048), ("dv4", 16));
        assert_eq!(super::mla_plan(4, 16, 16384), ("dv4", 32));
        assert_eq!(super::mla_plan(64, 16, 4096), ("dv4", 4));
        assert_eq!(super::mla_plan(128, 16, 4096), ("dv4", 2));
        assert_eq!(super::mla_plan(1, 128, 8192), ("hp", 16));
        assert_eq!(super::mla_plan(8, 32, 4096), ("hp", 16));
    }

    #[test]
    fn i8_gemm_rule() {
        assert_eq!(super::i8_gemm_config(4096, 4096, 4096, 256), (256, 1));
        assert_eq!(super::i8_gemm_config(2048, 4096, 4096, 256), (128, 1));
        // the 256 x 256 form from 53 % fill: 128 CTAs (50 %) stay 128, 140 CTAs (55 %) and the 224 / 252 CTA grids take 256
        assert_eq!(super::i8_gemm_config(1792, 4096, 4096, 256), (128, 1));
        assert_eq!(super::i8_gemm_config(1280, 7168, 4096, 256), (256, 1));
        assert_eq!(super::i8_gemm_config(2304, 4096, 4096, 256), (256, 1));
        assert_eq!(super::i8_gemm_config(2048, 7168, 4096, 256), (256, 1));
        assert_eq!(super::i8_gemm_config(512, 7168, 4096, 256), (64, 1));
        assert_eq!(super::i8_gemm_config(128, 4096, 8192, 256), (64, 4));
        assert_eq!(super::i8_gemm_config(64, 8192, 8192, 256), (64, 4));
        // the split follows K and the grid: a short K or a larger grid runs unsplit, a mid grid at a long K splits in two (measured: 192x4096x4096 S1 12.0 us vs the old S4 16.2; 256x4096x8192 S2 18.3 vs S1 21.8)
        assert_eq!(super::i8_gemm_config(192, 4096, 4096, 256), (64, 1));
        assert_eq!(super::i8_gemm_config(128, 7168, 4096, 256), (64, 1));
        assert_eq!(super::i8_gemm_config(256, 4096, 8192, 256), (64, 2));
        assert_eq!(super::i8_gemm_config(64, 4096, 4096, 256), (64, 4));
        // S8 for M <= 16 where S4 fills half of the CUs (N = 4096), S4 at M = 32 / 64, and where the grid or the K step does not allow it
        assert_eq!(super::i8_gemm_config(1, 4096, 8192, 256), (64, 8));
        assert_eq!(super::i8_gemm_config(16, 4096, 4096, 256), (64, 8));
        assert_eq!(super::i8_gemm_config(32, 4096, 8192, 256), (64, 4));
        assert_eq!(super::i8_gemm_config(1, 8192, 8192, 256), (64, 4));
        assert_eq!(super::bf16_gemm_config(4, 4096, 4096, 256), (64, 8));
        // bf16: the 128 x 128 split form at a long K and a 0.625 .. 1 x CUs 128-row grid
        assert_eq!(super::bf16_gemm_config(768, 4096, 8192, 256), (128, 2));
        assert_eq!(super::bf16_gemm_config(512, 7168, 8192, 256), (128, 2));
        assert_eq!(super::bf16_gemm_config(768, 4096, 4096, 256), (64, 1));
        assert_eq!(super::bf16_gemm_config(1280, 4096, 8192, 256), (128, 1));
    }
}

/// The dense GEMM launch of `out[M, N] = A B^T` for an operand kind: (main kernel, split-K S, the split-K reduce kernel when S > 1). The tile and
/// split come from the family rules (`bf16_gemm_config`, `i8_gemm_config`, `blockscale_config`):
/// - 256 rows: the base kernel; 128: `_128`; 64: `_64`; 64 with S > 1: `_64_splitk` + `gemm_splitk_reduce_s<S>`;
/// - the per-token x per-channel kinds (`fp8_rowcol`, `i8_rowcol`) reduce with the scales (`_rc`).
///
/// The reduce covers N in 1024-column blocks, so N % 1024 != 0 runs unsplit. `mxfp4` has one kernel (`gemm_a4w4_mxfp4`). None: unknown kind.
pub fn gemm_kernels(kind: &str, m: u64, n: u64, k: u64, cus: u64) -> Option<(String, u32, Option<String>)> {
    let (base, rc) = match kind {
        "bf16" => ("gemm_a16w16_bf16", false),
        "fp8_rowcol" => ("gemm_a8w8_rowcol_fp8", true),
        "i8_rowcol" => ("gemm_a8w8_i8", true),
        "fp8_blockscale" => ("gemm_a8w8_blockscale", false),
        "mxfp4" => return Some(("gemm_a4w4_mxfp4".into(), 1, None)),
        _ => return None,
    };
    let (rows, s) = match kind {
        "fp8_blockscale" => blockscale_config(m, n, k, cus),
        "bf16" => bf16_gemm_config(m, n, k, cus),
        _ => i8_gemm_config(m, n, k, cus),
    };
    let s = if s > 1 && n % 1024 != 0 { 1 } else { s };
    // Small-M band (16 < M <= 64, S = 4, 8-bit): single-kernel 32x128 last-arriver split-K (`_32_splitk_lc`) eliminates the
    // second reduce launch and doubles CTA parallelism (64x4096^2 i8/fp8 9.3 -> 7.3 us, fp8bs 10.5 -> 7.97 us).
    if rows == 64 && s == 4 && m > 16 && m <= 64 && kind != "bf16" && (n <= 4096 || kind == "fp8_blockscale") {
        return Some((format!("{base}_32_splitk_lc"), s, None));
    }
    let name = match (rows, s > 1) {
        (256, _) => base.to_string(),
        (128, _) if kind == "fp8_blockscale" => base.to_string(),
        (128, true) => format!("{base}_128_splitk"),
        (128, _) => format!("{base}_128"),
        (_, false) => format!("{base}_64"),
        (_, true) => format!("{base}_64_splitk"),
    };
    let reduce = (s > 1).then(|| format!("gemm_splitk_reduce_s{s}{}", if rc { "_rc" } else { "" }));
    Some((name, s, reduce))
}

/// MXFP8 prefill (`fmha_fwd_hd128_mxfp8_v3_*`, the vendor ABI): (path, splits), the shipped dispatch of `tests/gpu/ref_host.cpp` fitted on
/// realistic data. With N256 = ceil(S / 256) H B and T = ceil(SK / 128) key tiles:
/// - the KV split `_kvsplit` (+ `_kvsplit_combine8h`) with 4 parts when T >= 16 and N256 <= 64, or 2 parts when T >= 32 and N256 <= 128,
///   provided every part keeps a tile ((S - 1) ceil(T / S) < T);
/// - otherwise `_t128` when N256 <= 64, else `_vs128`.
///
/// Formerly a Python-side rule (`amdgpu_jit.select_path`).
pub fn mxfp8_prefill_path(b: u64, h: u64, s: u64, sk: u64) -> (&'static str, u32) {
    let blocks256 = s.div_ceil(256) * h * b;
    let ntiles = sk.div_ceil(128);
    let sp = if ntiles >= 16 && blocks256 <= 64 {
        4
    } else if ntiles >= 32 && blocks256 <= 128 {
        2
    } else {
        0
    };
    if sp > 0 {
        let tps = ntiles.div_ceil(sp);
        if (sp - 1) * tps < ntiles {
            return ("kvsplit", sp as u32);
        }
    }
    (if blocks256 <= 64 { "t128" } else { "vs128" }, 0)
}

/// The kernels of an MXFP8 prefill path (`mxfp8_prefill_path`).
pub fn mxfp8_prefill_kernels(path: &str) -> Vec<&'static str> {
    match path {
        "vs128" => vec!["fmha_fwd_hd128_mxfp8_v3_vs128"],
        "t128" => vec!["fmha_fwd_hd128_mxfp8_v3_t128"],
        _ => vec!["fmha_fwd_hd128_mxfp8_v3_kvsplit", "fmha_fwd_hd128_mxfp8_v3_kvsplit_combine8h"],
    }
}

// ------------------------------------------------------------------------------------------------------------------------------ gfx1250 row kernels

/// The launch regime of a gfx1250 row / token kernel (docs/g1250-rows.md): by the number of rows `M`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowRegime {
    /// `M <= G1250_SMALL_M`: latency bound: spread every row over the CTA (`_w8`: 8 waves per row; SwiGLU `_s`: a wave per 256 columns)
    Small,
    /// `G1250_SMALL_M < M <= G1250_LARGE_M`: one wave32 per row, 8 rows per 256-thread CTA (the base kernels)
    Medium,
    /// `M > G1250_LARGE_M`: bandwidth bound: streaming `_nt` kernels (non-temporal loads / stores, `s_clause` load groups)
    Large,
}

/// Rows of the Small regime (up to 16: a row per CU and the whole wave count of the CTA on one row).
pub const G1250_SMALL_M: u64 = 16;
/// Rows of the Medium regime (up to 512: 64 CTAs of 8 rows; past it the grid fills the CUs and streaming wins).
pub const G1250_LARGE_M: u64 = 512;

/// The regime of `m` rows.
pub fn g1250_row_regime(m: u64) -> RowRegime {
    if m <= G1250_SMALL_M {
        RowRegime::Small
    } else if m <= G1250_LARGE_M {
        RowRegime::Medium
    } else {
        RowRegime::Large
    }
}

/// `mxfp8` / `mxfp4` from a dtype spelling (`mxfp8`, `fp8`, `mxfp4`, `fp4`).
fn g1250_mx(dtype: &str) -> Option<&'static str> {
    match dtype {
        "mxfp8" | "fp8" => Some("mxfp8"),
        "mxfp4" | "fp4" => Some("mxfp4"),
        _ => None,
    }
}

/// Waves per row of a row-reduction kernel (`rmsnorm` / `rmsnorm_quant` / `dual`, MI450 sweeps over `M` at `N = 5120` / `7168` and `q1280 + kv512`, cold, docs/g1250-rows.md): a lone wave32 streaming a row
/// is latency bound (about 5 us for 5120 columns), so every row that fits is spread over more waves until the grid fills the machine. Wide rows (`n >= 4096`): 8 waves up to `m = 128`, 4 up to `m = 1024`,
/// 2 past it; narrow rows (`512 <= n < 4096`, the dual `q1280 + kv512`): 8 waves up to `m = 128` (`n >= 1024`), 2 up to `m = 512`, then one wave per row. Rows narrower than 512: one wave. Returns 1, 2, 4 or 8.
pub fn g1250_row_waves(m: u64, n: u64) -> u32 {
    if n < 512 {
        1
    } else if n >= 4096 {
        match m {
            0..=G1250_ROW_W8_M => 8,
            0..=G1250_ROW_W4_M => 4,
            _ => 2,
        }
    } else if m <= G1250_ROW_NARROW_W8_M && n >= 1024 {
        8
    } else if m <= G1250_ROW_NARROW_W2_M {
        2
    } else {
        1
    }
}

/// Rows up to which a wide row takes 8 waves / 4 waves (measured switch points, `N = 5120`), and up to which a narrow row takes 2.
pub const G1250_ROW_W8_M: u64 = 128;
pub const G1250_ROW_W4_M: u64 = 1024;
/// Rows up to which a narrow row (`512 <= n < 4096`, the dual `q1280 + kv512`) also takes 8 waves (single-load LDS exchange: `M = 4 / 128`: 1.54 / 1.73 us against 1.78 / 1.94 for `_w2`).
pub const G1250_ROW_NARROW_W8_M: u64 = 128;
pub const G1250_ROW_NARROW_W2_M: u64 = 512;

/// The suffix of a row-reduction kernel of width `n`: `_w<W>` from [`g1250_row_waves`]; one wave per row (a narrow row past the W2 switch point) takes the streaming `_nt` form when `m` is a
/// multiple of the 8 rows of a CTA and more than the Large threshold, else the base kernel.
fn g1250_row_suffix(m: u64, n: u64) -> String {
    match g1250_row_waves(m, n) {
        1 if g1250_row_regime(m) == RowRegime::Large && m % 8 == 0 => "_nt".to_string(),
        1 => String::new(),
        w => format!("_w{w}"),
    }
}

fn g1250_ps(preshuf: bool) -> &'static str {
    if preshuf {
        "preshuf_"
    } else {
        ""
    }
}

/// `[add_]rmsnorm_bf16_g1250_n<N>` with the regime of `m` (None: `n` not a multiple of 256 in 256 ..= 32768).
pub fn g1250_rmsnorm_kernel(m: u64, n: u64, add: bool) -> Option<String> {
    (n % 256 == 0 && (256..=32768).contains(&n)).then(|| format!("{}rmsnorm_bf16_g1250_n{n}{}", if add { "add_" } else { "" }, g1250_row_suffix(m, n)))
}

/// `quant_mxfp{8,4}_g1250_[preshuf_]k<K>`: the MX quantization of bf16 rows (no `_w` form: Small rows take the base kernel; Large `_nt`).
pub fn g1250_quant_kernel(m: u64, k: u64, dtype: &str, preshuf: bool) -> Option<String> {
    let t = g1250_mx(dtype)?;
    (k % 256 == 0 && (256..=32768).contains(&k)).then(|| {
        let sfx = if g1250_row_regime(m) == RowRegime::Large && m % 8 == 0 { "_nt" } else { "" };
        format!("quant_{t}_g1250_{}k{k}{sfx}", g1250_ps(preshuf))
    })
}

/// Rows up to which the plain `rmsnorm_quant_mxfp8` of a wide row (`5120 <= n <= 7168`) runs one 4-wave row per 128-thread CTA (`_w4_pk_one`, the launch shape of the vendor Triton row kernel); past it the same
/// CTA runs two rows back to back (`_w4_r2_pk_one`: the second row's loads in flight while the first reduces). MI450 sweeps (cold, us, ours / Triton `_fused_rms_mxfp8_kernel`): `N = 5120`, `M = 4 / 128`
/// 1.48 / 1.73 vs 1.59 / 1.88, `M = 4096` 9.3 vs 11.4; `N = 7168`, `M = 4096` 11.65 vs 12.43 (the scalar `_w2` / `_w4_r2` forms: 14.2 us; docs/g1250-rows.md).
pub const G1250_NORM_PK_ONE_M: u64 = 1024;

/// The packed-f32 forms (`_pk`: `v_pk_mul_f32` / `v_pk_fma_f32` on bf16 pairs unpacked once, the convert source assembled in place, step addresses as instruction offsets) of the norm + MX quantization
/// (`5120 <= n <= 7168`, MXFP8 / MXFP4, natural / pre-shuffled scales; `n = 4096` / `8192` measured 0.8x .. 0.97x of Triton at `M >= 1025`, not dispatched): the suffix for `m` rows. The residual-add form has
/// no row slots (`_r`): one row per 4-wave CTA up to `M = 1024` (`_w4_pk_one`), two waves per row past it (`_w2_pk`; `M = 4096, N = 7168` pre-shuffled MXFP8 22.5 us against 27.0 for `_w4_pk_one`, the scalar
/// `_w2` 25.4).
fn g1250_norm_pk_suffix(m: u64, add: bool) -> &'static str {
    match (m <= G1250_NORM_PK_ONE_M, add) {
        (true, _) => "_w4_pk_one",
        (false, false) => "_w4_r2_pk_one",
        (false, true) => "_w2_pk",
    }
}

/// Whether the norm + quantization of width `n` takes the packed forms (`g1250_norm_pk_suffix`).
fn g1250_norm_pk_width(n: u64) -> bool {
    (5120..=7168).contains(&n)
}

/// `rmsnorm_quant_mxfp{8,4}_g1250_[preshuf_]n<N>` with the regime of `m`. A wide row (`5120 <= n <= 7168`) takes the packed one-row-per-CTA forms (`g1250_norm_pk_suffix`); every other width the
/// width / regime suffix of `g1250_row_suffix`.
pub fn g1250_rmsnorm_quant_kernel(m: u64, n: u64, dtype: &str, preshuf: bool) -> Option<String> {
    let t = g1250_mx(dtype)?;
    (n % 256 == 0 && (256..=32768).contains(&n)).then(|| {
        let sfx = if g1250_norm_pk_width(n) { g1250_norm_pk_suffix(m, false).to_string() } else { g1250_row_suffix(m, n) };
        format!("rmsnorm_quant_{t}_g1250_{}n{n}{sfx}", g1250_ps(preshuf))
    })
}

/// `add_rmsnorm_quant_mxfp{8,4}_g1250_[preshuf_]n<N>` with the regime of `m`.
pub fn g1250_add_rmsnorm_quant_kernel(m: u64, n: u64, dtype: &str, preshuf: bool) -> Option<String> {
    let t = g1250_mx(dtype)?;
    (n % 256 == 0 && (256..=32768).contains(&n)).then(|| {
        let sfx = if g1250_norm_pk_width(n) { g1250_norm_pk_suffix(m, true).to_string() } else { g1250_row_suffix(m, n) };
        format!("add_rmsnorm_quant_{t}_g1250_{}n{n}{sfx}", g1250_ps(preshuf))
    })
}

/// `dual_rmsnorm_quant_mxfp{8,4}_g1250_[preshuf_]q<Q>_kv<KV>` with the regime of `m` (the regime follows the wider slice).
pub fn g1250_dual_rmsnorm_quant_kernel(m: u64, q: u64, kv: u64, dtype: &str, preshuf: bool) -> Option<String> {
    let t = g1250_mx(dtype)?;
    let ok = |n: u64| n % 256 == 0 && (256..=32768).contains(&n);
    (ok(q) && ok(kv)).then(|| {
        let w = q.max(kv);
        let sfx = if t == "mxfp8" && !preshuf && (512..4096).contains(&w) { g1250_dual_pk_suffix(m).to_string() } else { g1250_row_suffix(m, w) };
        format!("dual_rmsnorm_quant_{t}_g1250_{}q{q}_kv{kv}{sfx}", g1250_ps(preshuf))
    })
}

/// Rows from which the SwiGLU kernels store with the non-temporal hint (`_sn`: MI450 `M = 4096, D = 18432` mxfp8 67.5 us against 68.7 for `_s`, the vendor's two-kernel path 68.2 us; the L working set is
/// ~380 MB per call, 5.6 TB/s: the non-temporal stores keep the output from evicting the next rows' input).
pub const G1250_SWIGLU_SN_ROWS: u64 = 2048;

/// `swiglu_limit_bf16_g1250_d<D>` (`dtype` `bf16`) / `swiglu_limit_quant_mxfp{8,4}_g1250_[preshuf_]d<D>`: the `_s` form (a wave per 256 columns of a row, a 2-D grid: `m <= 65535`; `_sn` from `m >= 2048`) at every `m`. MI450
/// sweep (cold, `M = 4 / 128 / 4096`, `D = 2304 / 18432`): `_s` 1.4 / 1.7 / 70 us against the 8-steps-per-wave base 3.7 / 3.8 / 105 us and its streaming `_nt` form 110 us (2 / 4 steps per wave and `_nt_t1`: in
/// between), so the one-step tile wins in every regime.
pub fn g1250_swiglu_kernel(m: u64, d: u64, dtype: &str, preshuf: bool) -> Option<String> {
    if d % 256 != 0 || !(256..=32768).contains(&d) || !(1..=65535).contains(&m) {
        return None;
    }
    let sfx = if m >= G1250_SWIGLU_SN_ROWS { "_sn" } else { "_s" };
    if dtype == "bf16" {
        return (!preshuf).then(|| format!("swiglu_limit_bf16_g1250_d{d}{sfx}"));
    }
    let t = g1250_mx(dtype)?;
    Some(format!("swiglu_limit_quant_{t}_g1250_{}d{d}{sfx}", g1250_ps(preshuf)))
}

/// `swiglu_limit_quant_mxfp{8,4}_g1250_[preshuf_]d<D>` with the regime of `m`.
pub fn g1250_swiglu_quant_kernel(m: u64, d: u64, dtype: &str, preshuf: bool) -> Option<String> {
    g1250_mx(dtype)?;
    g1250_swiglu_kernel(m, d, dtype, preshuf)
}

/// The fused QK-norm + RoPE (+ paged cache) kernel of a head shape: `style` `neox` | `gptj`, `cache` `bf16` | `fp8` | `mxfp4` (the cache format) or `none`
/// (the contiguous bf16 output), `h` heads of `dn + dr` elements (`dr` = 64, `dn` in 0, 64, 128, 512). No regimes: one wave per head row at every `M`.
pub fn g1250_qknorm_rope_cache_kernel(style: &str, cache: &str, h: u64, dn: u64, dr: u64) -> Option<String> {
    if !["neox", "gptj"].contains(&style) || dr != 64 || ![0, 64, 128, 512].contains(&dn) || !(1..=256).contains(&h) {
        return None;
    }
    match cache {
        "none" => Some(format!("qknorm_rope_g1250_{style}_bf16_h{h}_dn{dn}_dr{dr}")),
        "bf16" | "fp8" | "mxfp4" => Some(format!("qknorm_rope_kvcache_g1250_{style}_{cache}_h{h}_dn{dn}_dr{dr}")),
        _ => None,
    }
}

/// `g1250_qknorm_rope_cache_kernel` for `t` tokens: the head rows (`t * h`) decide the head groups per wave `_r<R>` (the CTA covers `8 R` heads of its token, every wave `R` rows: one position / slot load
/// per wave and `R` times fewer CTAs for the same bytes; MI450, `T = 4096`, `D = 128` bf16: `H = 128` 133 us (R = 1) -> 98.6 us (R = 8) against aiter's fused op 126, `H = 64` 66.7 -> 51.3 against 66.6; `T <= 128`:
/// R = 1 / 2, R = 8 is slower): 131072 rows and more R = 8, 32768 R = 4, 16384 R = 2, else 1 (`h` a multiple of `8 R`).
pub fn g1250_qknorm_rope_cache_kernel_t(style: &str, cache: &str, h: u64, dn: u64, dr: u64, t: u64) -> Option<String> {
    let base = g1250_qknorm_rope_cache_kernel(style, cache, h, dn, dr)?;
    let rows = t.saturating_mul(h);
    let r: u64 = if rows >= 131072 {
        8
    } else if rows >= 32768 {
        4
    } else if rows >= 16384 {
        2
    } else {
        1
    };
    let r = [8u64, 4, 2, 1].into_iter().find(|&x| x <= r && h % (8 * x) == 0).unwrap_or(1);
    Some(if r == 1 { base } else { format!("{base}_r{r}") })
}

/// `dual_rmsnorm_quant_mxfp8_kbf16_g1250_q<Q>_kv<KV>` with the regime of `m`: aiter's `fused_dual_rmsnorm_mxfp8_quant` contract (the first slice normalised + MXFP8 quantized with E8M0 scales, the second
/// slice normalised and kept bf16). 7 pointers + `M` + `eps` = 16 dwords: the whole kernarg segment is preloaded. MI450 `q1280 + kv512`: `M = 4096` 4.56 us against 5.60 (1.23x); `M = 4` 1.65 against 1.53.
pub fn g1250_dual_rmsnorm_quant_kbf16_kernel(m: u64, q: u64, kv: u64) -> Option<String> {
    let ok = |n: u64| n % 256 == 0 && (256..=32768).contains(&n);
    (ok(q) && ok(kv)).then(|| {
        let w = q.max(kv);
        let sfx = if (512..4096).contains(&w) { g1250_dual_pk_suffix(m).to_string() } else { g1250_row_suffix(m, w) };
        format!("dual_rmsnorm_quant_mxfp8_kbf16_g1250_q{q}_kv{kv}{sfx}")
    })
}

/// Rows up to which the narrow `kbf16` dual (`512 <= max(q, kv) < 4096`) runs one 4-wave row per CTA, and up to which 2 waves per row (`_w2_pk`); past them one wave per row, 8 rows per CTA (`_pk`).
pub const G1250_DUAL_PK_ONE_M: u64 = 128;
pub const G1250_DUAL_PK_W2_M: u64 = 512;

/// The packed-f32 forms of the narrow `kbf16` dual (`q1280 + kv512`, MI450 cold, us, ours / Triton `fused_dual_rmsnorm_mxfp8_quant`): `M = 1 / 4 / 16 / 64 / 128` `_w4_pk_one` 1.30 / 1.43 / 1.48 / 1.52 / 1.59 vs
/// 1.40 / 1.49 / 1.55 / 1.57 / 1.66; `M = 512` `_w2_pk` 1.93 vs 1.98; `M = 4096` `_pk` 4.36 vs 5.46 (the scalar forms: `_w8` 1.70 vs 1.66 at `M = 128`, `_nt` 4.86 at `M = 4096`).
fn g1250_dual_pk_suffix(m: u64) -> &'static str {
    if m <= G1250_DUAL_PK_ONE_M {
        "_w4_pk_one"
    } else if m <= G1250_DUAL_PK_W2_M {
        "_w2_pk"
    } else {
        "_pk"
    }
}

// ------------------------------------------------------------------------------------------------------------------------------ gfx1250 GEMM kernels

/// The launch regime of a gfx1250 GEMM (docs/g1250-gemm-compose.md): by the number of rows `M` (the tokens of the launch).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GemmRegime {
    /// `M <= G1250_GEMM_SMALL_M`: decode / skinny, latency bound: `32x128` / `64x128` tiles, split-K to fill the machine
    Small,
    /// `G1250_GEMM_SMALL_M < M <= G1250_GEMM_LARGE_M`: mid-batch `128x128`
    Medium,
    /// `M > G1250_GEMM_LARGE_M`: prefill: `256x128` / `256x256_c4x4`
    Large,
    /// the deterministic router GEMV (`M <= 16`)
    Router,
}

/// Largest `M` of the Small GEMM regime (the `64x128` tile holds it in one row of tiles).
pub const G1250_SPLITK_MIN_K: u64 = 640;
/// Rows up to which the Medium regime splits K as well (measured at `m = 128`).
pub const G1250_SPLITK_MEDIUM_M: u64 = 128;
pub const G1250_GEMM_SMALL_M: u64 = 64;
/// Largest `M` of the Medium GEMM regime.
pub const G1250_GEMM_LARGE_M: u64 = 512;
/// Largest `M` of the router GEMV.
pub const G1250_ROUTER_M: u64 = 16;
/// Fewest rows of the Large `mxfp4` GEMM that runs the pre-shuffled-B persistent `256x256w4` kernel (MI450, `N = K = 7168`, cold, vs the shipped `128x128_r3_la`: `M = 1024` 1.39x SLOWER, `M = 2048` / `3000` / `4096` / `8192`
/// 21 % / 3 % / 22 % / 21 % faster, `4096 x 4096 x 4096` 36 % faster).
pub const G1250_GEMM_PS_MIN_M: u64 = 2048;

/// Fewest columns `n` of the Medium (`m <= 128`) FP8 split-K GEMM that takes the ATOMIC split-K form (`_splitka` + `gemm_zero_g1250_bf16`: every split adds its bf16 tile into the zeroed `C` with packed atomics, like the
/// vendor split-K ASM; no `[S, M, N]` f32 partials, no reduce kernel) instead of the f32 partials + `gemm_splitk_reduce_g1250_s<S>_w8`. MI450 cold, atomic / reduce form / aiter ASM (us): `a8w8` `128 x 7168 x 7168` S = 4
/// 10.9 / 13.7 / 11.8, `128 x 4608 x 5120` 12.2 / 11.0 / 9.3 (the reduce form wins: below this `n`); `a8w4` `128 x 7168 x 7168` 10.1 / 12.8 / 12.7, `128 x 5120 x 2304` S = 3 7.0 / 8.2 / 6.8. The atomic sum is in arrival
/// order (not bit-reproducible) and rounds every add to bf16: within `S 2^-8 sum_s |p_s|` of the exact sum, but outside the single-rounding tolerance of the other kernels (`g1250_fam_gemm.check_bf16_atomic`).
pub const G1250_SPLITKA_MIN_N_A8W8: u64 = 6144;
/// see [`G1250_SPLITKA_MIN_N_A8W8`] (`a8w4`)
pub const G1250_SPLITKA_MIN_N_A8W4: u64 = 5120;

/// One gfx1250 GEMM launch decision.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct G1250GemmPlan {
    /// the main kernel
    pub kernel: String,
    /// split-K S (1 = none): grid z of the `_splitk` main kernel
    pub splits: u32,
    /// the reduce kernel when `splits > 1`
    pub reduce: Option<String>,
    /// the kernel that zeroes `C` BEFORE the main kernel (`gemm_zero_g1250_bf16`, `nbytes = M N 2`) when the main kernel is an atomic split-K form (`_splitka`: every split adds its bf16 tile into `C` with
    /// `global_atomic_pk_add_bf16`; no partials, no reduce kernel); `None` otherwise
    pub zero: Option<String>,
    /// the CTA tile (rows, columns); (0, 0) for the router GEMV
    pub tile: (u32, u32),
    pub regime: GemmRegime,
    /// `mxfp4` without an epilogue at `K % 512 == 0`: the shipped persistent f4 kernels (`amdgpu_kernels::probes::g1250_gemm_dispatch`) cover the shape as well
    pub shipped_f4: bool,
    /// B is in the vendor `shuffle_weight(layout = (16, 16))` layout (`_bps`: the weight is shuffled once, offline, like the vendor's `BpreShuffle` kernels; `tdm_mx::bpre_offset`); `false`: B is the plain `[N, K]` operand
    pub b_preshuffled: bool,
    /// the E8M0 scales (A and B) are in the vendor's shuffled layout `[rows / 32][K / 128][32][4]` (`shuffle_scale_f4`; `_ssh`: contiguous 128-byte TDM scale tiles; the weight scale is shuffled once offline, the activation scale
    /// by the quantizer / a layout kernel); `false`: the natural `[rows, K / 32]` layout
    pub scales_shuffled: bool,
    /// the persistent tile loop (`_ps`): launch `g1250_mx_gemm_ps_plan`'s grid `(N / BN, GYS)` with the kernargs `ty` / `ystep`, not `(N / BN, ceil(M / BM))`
    pub persistent: bool,
}

/// (kernel family prefix, K elements per ring slot, scaled operands) of a GEMM operand kind: `mxfp8` (FP8 x FP8), `a8w4` (FP8 x FP4), `mxfp4` (FP4 x FP4), `bf16`.
fn g1250_gemm_family(kind: &str) -> Option<(&'static str, u64, bool)> {
    Some(match kind {
        "mxfp8" => ("gemm_a8w8_mxfp8", 128, true),
        "a8w4" => ("gemm_a8w4_mxfp", 128, true),
        "mxfp4" => ("gemm_a4w4_mxfp4", 256, true),
        "bf16" | "bf16_router" => ("gemm_a16w16_bf16", 64, false),
        _ => return None,
    })
}

/// The epilogue suffix of a GEMM kernel name: `""` (bf16), `bias`, `bias_add`, `qfp8`, `qfp4`.
fn g1250_gemm_epi_sfx(epi: &str) -> Option<&'static str> {
    Some(match epi {
        "" | "none" => "",
        "bias" => "_bias",
        "bias_add" => "_bias_add",
        "qfp8" => "_qfp8",
        "qfp4" => "_qfp4",
        _ => return None,
    })
}

/// The persistent 4-quadrant cluster kernel `gemm_{a8w8_mxfp8,a8w4_mxfp}_g1250_256x256w4_c4x4_r4_la_co_bps_ps_q4_ssh_opt[_etdm]` (4-slot ring, one tensor load per wave and K slot, 4 x 4 cluster multicast, the next window's
/// fragments loaded behind a split workgroup barrier: `docs/g1250-gemm-compose.md` 6.11) applies to the Large FP8 shapes of the cluster tile (`n % 1024 == 0`, `ceil(m / 256) % 4 == 0`) with `K % 256 == 0` (an even number of K slots)
/// when the cluster launch keeps the machine as busy as the plain persistent one: returns its grid's y extent GYS (the largest multiple of 4 that divides the tile rows `TY` with `TX x GYS <= wgps`: the cluster's workgroups run the
/// same number of tiles, `TY = GYS x NR`), and `None` when it would need more rounds than the plain persistent grid (`M = 3000`: 3 rounds of 112 workgroups against 2 of 224; `5120 x 4096 x 4096`: 5 rounds of 64).
/// MI450 cold, `N = K = 7168` (a8w8) / `N = 6144, K = 7168` (a8w4), against the plain persistent kernel: a8w8 `M = 1024 / 2048 / 4096 / 8192` 49.1 -> 33.8, 54.6 -> 40.8, 106.8 -> 77 .. 80, 213 -> 157 us; a8w4 `M = 4096` 84.4 -> 72.5 us.
pub fn g1250_q4_cluster_gys(base: &str, m: u64, n: u64, k: u64, wgps: u64) -> Option<u64> {
    if !matches!(base, "gemm_a8w8_mxfp8" | "gemm_a8w4_mxfp") || m == 0 || m > 16384 || n % 1024 != 0 || k % 256 != 0 || k / 128 < 4 || wgps == 0 {
        return None;
    }
    let (tx, ty) = (n / 256, m.div_ceil(256));
    if ty % 4 != 0 || tx > wgps {
        return None;
    }
    let gys = (4..=ty).step_by(4).filter(|g| ty % g == 0 && tx * g <= wgps).max()?;
    let plain_rounds = ty.div_ceil(ty.min((wgps / tx).max(1)));
    (ty / gys <= plain_rounds).then_some(gys)
}

/// The `_etdm` / `_etdm_carry` refinements of the q4 cluster kernel ([`g1250_q4_cluster_gys`] applies and `m % 256 == 0`: the tensor-store epilogue writes whole tiles). `_etdm_carry` (the cross-tile persistent overlap: the next
/// tile's first two K slots are issued before this tile's epilogue, which stages over the dead slots 2 and 3; the `a8w4` form issues the operand-swapped FP8 x FP4 atom as `ScaleF4F8_16x16x128`) is the DEFAULT of
/// [`g1250_gemm_config_epi`] for both FP8 families: silicon (MI450, cold, 0 NaN / 0 out of tolerance; `a8w8` `N = K = 7168`, `a8w4` `N = 6144`, `K = 7168`) `M = 4096`: `a8w8` 79.2 -> 76.2 us (vendor 65.4, 0.86x), `a8w4` 71.3 (plain) / 70.4 (`_etdm`)
/// -> 68.4 us (vendor 56.3, 0.82x); `M = 1024` / `2048` / `8192` `a8w8` 33.7 -> 31.7 / 40.3 -> 39.0 / 152.6 -> 150.7, `a8w4` 33.0 -> 29.7 / 36.4 -> 34.6 / 142.5 -> 135.5; `a8w8` `4096^3` 27.1 -> 25.7 us. The non-carry forms stay as the
/// `--bps` sweep's alternatives (`g1250_mx_gemm_ps_plan::alternatives`; same launch as the plan's persistent kernel); the non-persistent `_etdm` forms (grid `(28, 16)` / `(24, 16)`) are slower (86.7 / 80.1 us).
pub fn g1250_q4_cluster_opt_kernels(base: &str, m: u64, n: u64, k: u64, wgps: u64) -> Vec<String> {
    if g1250_q4_cluster_gys(base, m, n, k, wgps).is_none() || m % 256 != 0 {
        return Vec::new();
    }
    let stem = format!("{base}_g1250_256x256w4_c4x4_r4_la_co_bps_ps_q4_ssh_opt");
    vec![format!("{stem}_etdm")]
}

/// The GEMM kernel of a launch: `kind` `mxfp8` | `a8w4` | `mxfp4` | `bf16` | `bf16_router`, `epi` `""` | `bias` | `bias_add` | `qfp8` | `qfp4` (`qfp*`: `mxfp8` only), `out[m, n] = A[m, k] B[n, k]^T`,
/// `wgps` workgroup processors.
/// * `bf16_router` with `m <= 16`, `n` in 128 / 256 / 384 and `k` in 2560 / 5120 / 7168: the deterministic `router_gemv_bf16_g1250_n<N>_k<K>` (f32 logits); otherwise the bf16 GEMM;
/// * Small (`m <= 64`): the `32x128` (`m <= 32`) / `64x128` tile; Medium (`m <= 512`): `128x128`, narrowed to `64x128` / `32x128` while the tiles would fill fewer than `wgps / 8` workgroup processors
///   (`128 x 512 x 512`: `32x128`);
/// * split-K (Small, and Medium up to `m = 128`, no epilogue, `n <= 16384`): the K reduction splits `S` in 8 / 4 / 3 / 2 ways (the largest S with `tiles * S <= wgps`, `K / S` a whole number of K slots of at
///   least [`G1250_SPLITK_MIN_K`] elements) into `<kernel>_splitk` + `gemm_splitk_reduce_g1250_s<S>` (MI450: `128 x 4608 x 5120` mxfp8 30.8 -> 14.2 us at S = 4, `16 x 5120 x 2304` mxfp4 8.8 -> 6.1 us at S = 3);
/// * Large without an epilogue, `m <= 16384`, `n % 256 == 0`, `K >= 4` slots, `mxfp8` where the cluster tile below applies (`n % 1024 == 0`, `ceil(m / 256) % 4 == 0`), `mxfp4` from [`G1250_GEMM_PS_MIN_M`] rows: the
///   PRE-SHUFFLED-B persistent `_256x256w4_r3_la_bps_ps` kernel (`b_preshuffled` and `persistent` set: the weight is shuffled once offline, `tdm_mx::bpre_offset`; the launch is [`g1250_mx_gemm_ps_plan`]'s grid).
///   MI450, `N = K = 7168`, cold, vs the shipped kernel: `mxfp8` `M = 1024` / `2048` / `3000` / `4096` / `8192` 67.1 -> 58.1, 71.7 -> 64.5, 136.2 -> 114.8, 141.7 -> 124.3, 279.8 -> 243.6 us; `mxfp4` `M = 4096` 99.8 -> 77.5 us;
///   SHUFFLED scales (`_ssh`, `scales_shuffled`: the E8M0 scales in the vendor's `[rows / 32][K / 128][32][4]` layout, so a scale tile is contiguous 128-byte runs instead of strided 4-byte rows) for the FP8 families, cold us
///   without -> with: `mxfp8` `M = 1024` / `2048` / `3000` / `4096` / `8192` 57.6 -> 49.0, 64.7 -> 57.8, 113.5 -> 99.9, 124.8 -> 106.2, 241.9 -> 219.3; `a8w4` (`_ssh_opt`, with the `_opt` pipeline) `N = 6144` `M = 1024` / `2048` / `4096`
///   53.7 -> 39.9, 58.0 -> 44.0, 112.6 -> 87.6 (the `256x128_la_k2` kernel it replaces took 110.7 us on `4096 x 6144 x 7168`); `mxfp8` shapes without the cluster-tile shape (`n % 1024`, `ceil(m / 256) % 4`) are unmeasured and keep the kernels below;
/// * Large: `256x256_c4x4` (a 4 x 4 cluster: `n % 1024 == 0`, `ceil(m / 256) % 4 == 0`), else `256x128` (`mxfp4`: `128x128`, the 16 x 16 x 128 atom kernels stop there; `a8w4`: `256x128`, which beat
///   the cluster tile on `4096 x 6144 x 7168`);
/// * `_k2` (256 K per ring slot, `a8w8` / `a8w4`, no epilogue, no cluster tile, each split a whole number of >= 3 slots of 256 K; with the ring below except on `256x128`, whose LDS holds only the 2-slot ring):
///   `128 x 4608 x 5120` mxfp8 12.7 -> 11.3 us, `16 x 4608 x 5120` a8w4 8.8 -> 7.9 us, `4096 x 6144 x 7168` a8w4 `256x128` 138 -> 114 us;
/// * the ring (`_r3_la`: a 3-slot ring with relaxed tensor waits and the A-fragment look-ahead; `docs/g1250-gemm-compose.md`) on every unsplit kernel whose K has at least 3 slots and on the FP8 split-K
///   kernels (`a8w8`, `a8w4`) whose split has; not on the epilogue kernels (`_bias*`, `_qfp*`: unmeasured) and not on the `mxfp4` / `bf16` split-K kernels (unmeasured / 3 % slower).
/// None: a shape outside the kernels (`n % 128 != 0`, `k` not a multiple of the slot's K, `m > 16384`, ...).
pub fn g1250_gemm_config_epi(kind: &str, epi: &str, m: u64, n: u64, k: u64, wgps: u64) -> Option<G1250GemmPlan> {
    g1250_gemm_config_epi_ex(kind, epi, m, n, k, wgps, false)
}

/// [`g1250_gemm_config_epi`] with explicit opt-in `allow_atomic`: when `true`, wide Medium FP8 split-K shapes (`a8w8` `n >= 6144`, `a8w4` `n >= 5120`) use the packed-bf16 atomic split-K form (`_splitka` + `gemm_zero_g1250_bf16`).
/// Default [`g1250_gemm_config_epi`] / [`g1250_gemm_config`] pass `allow_atomic = false` to preserve deterministic FP32 accumulation (`gemm_splitk_reduce_g1250_s<S>_w8`).
pub fn g1250_gemm_config_epi_ex(kind: &str, epi: &str, m: u64, n: u64, k: u64, wgps: u64, allow_atomic: bool) -> Option<G1250GemmPlan> {
    g1250_gemm_config_epi_opts(kind, epi, m, n, k, wgps, allow_atomic, true)
}

/// [`g1250_gemm_config_epi_ex`] with explicit `allow_ssh`: when `false` (an upstream graph producer wrote natural `[rows, K / 32]` activation scales), FP8 Large persistent plans use the natural-scale `256x256w4_r3_la_bps_ps` kernel instead of `_ssh`.
#[allow(clippy::too_many_arguments)]
pub fn g1250_gemm_config_epi_opts(kind: &str, epi: &str, m: u64, n: u64, k: u64, wgps: u64, allow_atomic: bool, allow_ssh: bool) -> Option<G1250GemmPlan> {
    let sfx = g1250_gemm_epi_sfx(epi)?;
    if kind == "bf16_router" && m <= G1250_ROUTER_M && sfx.is_empty() && [128, 256, 384].contains(&n) && [2560, 5120, 7168].contains(&k) {
        return Some(G1250GemmPlan { kernel: format!("router_gemv_bf16_g1250_n{n}_k{k}"), splits: 1, reduce: None, zero: None, tile: (0, 0), regime: GemmRegime::Router, shipped_f4: false, b_preshuffled: false, scales_shuffled: false, persistent: false });
    }
    let (base, kslot, scaled) = g1250_gemm_family(kind)?;
    if (sfx == "_qfp8" || sfx == "_qfp4") && base != "gemm_a8w8_mxfp8" {
        return None;
    }
    let _ = scaled;
    if m == 0 || m > 16384 || n == 0 || n % 128 != 0 || k == 0 || k % kslot != 0 || k / kslot > 256 {
        return None;
    }
    let regime = if m <= G1250_GEMM_SMALL_M {
        GemmRegime::Small
    } else if m <= G1250_GEMM_LARGE_M {
        GemmRegime::Medium
    } else {
        GemmRegime::Large
    };
    let ps = match base {
        "gemm_a8w8_mxfp8" | "gemm_a8w4_mxfp" => n % 1024 == 0 && m.div_ceil(256) % 4 == 0,
        "gemm_a4w4_mxfp4" => m >= G1250_GEMM_PS_MIN_M,
        _ => false,
    };
    if regime == GemmRegime::Large && sfx.is_empty() && ps && n % 256 == 0 && k / kslot >= 4 {
        // the 4-quadrant cluster kernel (see `g1250_q4_cluster_gys`) where it applies, else the shipped persistent kernel
        let use_ssh = allow_ssh && base != "gemm_a4w4_mxfp4";
        let kernel = if use_ssh && g1250_q4_cluster_gys(base, m, n, k, wgps).is_some() {
            let carry_sfx = if m % 256 != 0 {
                ""
            } else if k % 512 == 0 {
                if base == "gemm_a8w4_mxfp" { "_etdm_carry_u4_a14" } else { "_etdm_carry_u4" }
            } else {
                "_etdm_carry"
            };
            format!("{base}_g1250_256x256w4_c4x4_r4_la_co_bps_ps_q4_ssh_opt{carry_sfx}")
        } else {
            let ssh_sfx = if !use_ssh { "" } else { match base { "gemm_a8w8_mxfp8" => "_ssh", "gemm_a8w4_mxfp" => "_ssh_opt", _ => "" } };
            format!("{base}_g1250_256x256w4_r3_la_bps_ps{ssh_sfx}")
        };
        return Some(G1250GemmPlan {
            kernel,
            splits: 1,
            reduce: None,
            zero: None,
            tile: (256, 256),
            regime,
            shipped_f4: base == "gemm_a4w4_mxfp4" && k % 512 == 0,
            scales_shuffled: use_ssh,
            b_preshuffled: true,
            persistent: true,
        });
    }
    let (mut bm, bn, cl) = match regime {
        GemmRegime::Small => (if m <= 32 { 32 } else { 64 }, 128u32, false),
        GemmRegime::Medium => (128, 128, false),
        _ if base == "gemm_a4w4_mxfp4" || base == "gemm_a8w4_mxfp" => (if base == "gemm_a4w4_mxfp4" { 128 } else { 256 }, 128, false),
        _ if n % 1024 == 0 && m.div_ceil(256) % 4 == 0 => (256, 256, true),
        _ => (256, 128, false),
    };
    // the atomic split-K form (`_splitka`, see `G1250_SPLITKA_MIN_N`): opt-in (`allow_atomic`) on Medium `m <= 128`, FP8 activations, no epilogue, wide `n`: the 128 x 128 tile for both families
    let atomic_ok = allow_atomic && regime == GemmRegime::Medium && m <= G1250_SPLITK_MEDIUM_M && sfx.is_empty() && m <= 8192 && n <= 16384 && ((base == "gemm_a8w8_mxfp8" && n >= G1250_SPLITKA_MIN_N_A8W8) || (base == "gemm_a8w4_mxfp" && n >= G1250_SPLITKA_MIN_N_A8W4));
    if regime == GemmRegime::Medium && base == "gemm_a8w4_mxfp" && m <= G1250_SPLITK_MEDIUM_M && !atomic_ok {
        bm = 64; // measured: `128 x 5120 x 2304` 64x128 8.5 us against 9.2 (128x128)
    }
    if regime == GemmRegime::Medium {
        // too few tiles for the machine: narrow the M tile (more tiles, shorter latency chain per tile)
        while bm > 32 && m.div_ceil(bm as u64) * (n / bn as u64) < wgps / 8 {
            bm /= 2;
        }
    }
    // split-K (Small / Medium, no epilogue): fill the machine with K splits
    let tiles = m.div_ceil(bm as u64) * (n / bn as u64);
    let mut s = 1u32;
    if (regime == GemmRegime::Small || m <= G1250_SPLITK_MEDIUM_M) && sfx.is_empty() && m <= 8192 && n <= 16384 && tiles < wgps {
        for cand in [8u32, 4, 3, 2] {
            let ks = k / cand as u64;
            if tiles * cand as u64 <= wgps && k % (cand as u64 * kslot) == 0 && ks >= G1250_SPLITK_MIN_K && ks / kslot >= 3 && ks / kslot <= 64 {
                s = cand;
                break;
            }
        }
    }
    // 7 splits of K = 7168 (1024 = 4 slots of 256 K per split) take the `_k2` ring where 8 splits (896) cannot: MI450 `4 x 4096 x 7168` a8w8 10.57 -> 9.26 us, a8w4 9.59 -> 8.71 us (cold)
    if s == 8 && (base == "gemm_a8w8_mxfp8" || base == "gemm_a8w4_mxfp") && sfx.is_empty() && k % (8 * 256) != 0 && k % (7 * 256) == 0 && tiles * 7 <= wgps && (k / 7) / 256 >= 3 {
        s = 7;
    }
    let atomic = atomic_ok && s > 1;
    let tile_name = format!("{bm}x{bn}{}", if cl { "_c4x4" } else { "" });
    // the ring: needs 3 K slots in the loop (per split); the epilogue kernels and the mxfp4 / bf16 split-K kernels keep the 2-slot ring
    let ring = {
        let slots = (k / s as u64) / kslot;
        let unmeasured_split = s > 1 && kslot != 128;   // split-K ring: measured on the FP8 kernels only
        // 256 K per ring slot (`_k2`, the FP8 families, no cluster tile: its LDS does not fit): half the K-slot barriers; the split must be a whole number of 256-K slots, at least 3
        let ks = k / s as u64;
        let k2 = (base == "gemm_a8w8_mxfp8" || base == "gemm_a8w4_mxfp") && sfx.is_empty() && !cl && ks % 256 == 0 && ks / 256 >= 3;
        if k2 {
            if bm >= 256 {
                "_la_k2"
            } else {
                "_r3_la_k2"
            }
        } else if slots >= 3 && sfx.is_empty() && !unmeasured_split {
            "_r3_la"
        } else {
            ""
        }
    };
    let kernel = format!("{base}_g1250_{tile_name}{}{ring}", if atomic { "_splitka" } else if s > 1 { "_splitk" } else { sfx });
    // the reduce kernel: 8 elements per lane with all the loads in flight (`_w8`; MI450: `a8w8` / `a8w4` `4 x 4096 x 7168` S = 7 9.1 / 8.7 -> 7.2 / 6.8 us cold, `128 x 7168 x 7168` -0.3 .. -0.4 us) where `N % 8 == 0`
    let reduce = (s > 1 && !atomic).then(|| if n % 8 == 0 { format!("gemm_splitk_reduce_g1250_s{s}_w8") } else { format!("gemm_splitk_reduce_g1250_s{s}") });
    let zero = atomic.then(|| "gemm_zero_g1250_bf16".to_string());
    Some(G1250GemmPlan { kernel, splits: s, reduce, zero, tile: (bm, bn), regime, shipped_f4: base == "gemm_a4w4_mxfp4" && sfx.is_empty() && k % 512 == 0, b_preshuffled: false, scales_shuffled: false, persistent: false })
}

/// `g1250_gemm_config_epi` without an epilogue (deterministic FP32 split-K reduction).
pub fn g1250_gemm_config(kind: &str, m: u64, n: u64, k: u64, wgps: u64) -> Option<G1250GemmPlan> {
    g1250_gemm_config_epi(kind, "", m, n, k, wgps)
}

/// [`g1250_gemm_config`] for callers that allow packed-bf16 atomic split-K accumulation (`_splitka` + `gemm_zero_g1250_bf16`).
pub fn g1250_gemm_config_atomic(kind: &str, m: u64, n: u64, k: u64, wgps: u64) -> Option<G1250GemmPlan> {
    g1250_gemm_config_epi_ex(kind, "", m, n, k, wgps, true)
}

/// The batched GEMM of a launch (`out[b, m, n] = A[b, m, k] B[b, n, k]^T`): `kind` `mxfp8` | `bf16`; the tile by `m` (`32x128` for `m <= 32`, `64x128` for `m <= 64`, else `128x128`).
/// None: `b` outside 1 ..= 128, `m` outside 1 ..= 2048, `n % 128 != 0`, `k` not a multiple of the slot's K (128 / 64) or more than 32 slots.
pub fn g1250_bmm_kernel(kind: &str, b: u64, m: u64, n: u64, k: u64) -> Option<String> {
    let (base, kslot) = match kind {
        "mxfp8" => ("bmm_a8w8_mxfp8", 128),
        "bf16" => ("bmm_a16w16_bf16", 64),
        _ => return None,
    };
    if !(1..=128).contains(&b) || !(1..=2048).contains(&m) || n == 0 || n % 128 != 0 || k == 0 || k % kslot != 0 || k / kslot > 32 {
        return None;
    }
    let tile = if m <= 32 {
        "32x128"
    } else if m <= 64 {
        "64x128"
    } else {
        "128x128"
    };
    // `K = 512` of the batched FP8 GEMM with up to 64 rows (MLA `W_UV` at decode: `B = 128, M = 64, N = 128`): the whole K range is ONE ring slot (`_k4`, 512 K per slot): one tensor load per operand, no K loop and
    // no ring barriers. MI450 cold: 5.3 -> 4.2 .. 4.4 us (`64x128` 5.3, FlyDSL 3.8 .. 4.4 in the same runs); the form is not a win at `m > 64` (`B = 64, M = 1024`: 14.5 us against 8.4 for `128x128`)
    if kind == "mxfp8" && k == 512 && m <= 64 && n == 128 {
        return Some(format!("{base}_g1250_{}_k4", if m <= 32 { "32x128" } else { "64x128" }));
    }
    Some(format!("{base}_g1250_{tile}"))
}

/// The launch of the opt-in pre-shuffled-B / persistent GEMM ([`g1250_mx_gemm_ps_plan`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct G1250MxPsPlan {
    /// the main kernel (`..._bps[_ps]`: the host pre-shuffles B with `shuffle_weight(layout = (16, 16))`, `tdm_mx::bpre_offset`)
    pub kernel: String,
    /// split-K S (1 = none) and the reduce kernel when `S > 1`
    pub splits: u32,
    pub reduce: Option<String>,
    /// the kernel zeroing `C` before an atomic split-K main kernel (`G1250GemmPlan::zero`)
    pub zero: Option<String>,
    /// the workgroup tile (rows, columns)
    pub tile: (u32, u32),
    /// the persistent tile loop (`_ps`): the grid is `(grid.0, grid.1)` = `(N / BN, GYS)` and the kernargs `ty = ceil(M / BM)`, `ystep = GYS`; otherwise `(N / BN, ceil(M / BM), S)`
    pub persistent: bool,
    pub grid: (u32, u32, u32),
    /// kernarg `ty` / `ystep` of a persistent launch (0 otherwise)
    pub ty: u32,
    pub ystep: u32,
    /// the other kernels worth timing for this shape (the 2 x 2-wave `w4` tiles, the shipped tile with the pre-shuffled B): the silicon sweep of the harness (`--bps`)
    pub alternatives: Vec<String>,
}

/// The pre-shuffled-B GEMM of a launch (`kind` `mxfp8` | `a8w4` | `mxfp4`, no epilogue; `wgps` workgroup processors; `out[m, n] = A[m, k] B[n, k]^T` with B in the vendor `shuffle_weight` layout).
/// Silicon-validated on MI450 (`tools/mi450/g1250_fam_gemm.py --bps`: 0 NaN, 0 out of tolerance in every case); [`g1250_gemm_config_epi`] chooses its Large kernel for `mxfp8` / `mxfp4` from [`G1250_GEMM_PS_MIN_M`] rows
/// (a multiple of 256); the other forms stay opt-in (no measured win: `a8w4` Large, the pre-shuffled Small / Medium tiles run at the speed of the shipped ones, `M = 128` 14.0 against 14.1 us).
/// * Large (`m > 512`, `n % 256 == 0`, the ring needs `k / slot >= 4` (measured at 32 .. 56 slots)): the 2 x 2-wave (128-thread) `256x256w4` tile, 8 x 8 blocks (512 accumulator VGPRs) per wave, a 3-slot ring with relaxed tensor waits
///   (`_r3_la`; the 4-slot `_r4_la` is an alternative, 1 .. 2 % slower; B ring first in the LDS: A and B in different 64 KB segments), the persistent tile loop on a `(N / 256, GYS)` grid over any number of tiles. `GYS` balances the rounds: with `TX = N / 256` columns and
///   `TY = ceil(M / 256)` rows the machine holds `R = ceil(TY / min(TY, wgps / TX))` rounds of tile rows, `GYS = ceil(TY / R)` (the DSv4 L shape `4096 x 7168 x 7168`: 28 x 16 tiles = 448, not a multiple of 256: GYS = 8, every
///   workgroup runs exactly 2 tiles);
/// * Small / Medium (`m <= 512`) and Large shapes the big tile does not cover: the shipped kernel of [`g1250_gemm_config_epi`] with `_bps` (split-K included) when its tile splits the B tile into 16-row blocks over its
///   waves (`bn % (16 waves) == 0`: `32x128`, `64x128`, `128x128`), with the `w4` tiles `64x128w4`, `128x128w4`, `64x256w4`, `128x256w4` as `alternatives`.
pub fn g1250_mx_gemm_ps_plan(kind: &str, m: u64, n: u64, k: u64, wgps: u64) -> Option<G1250MxPsPlan> {
    if !matches!(kind, "mxfp8" | "a8w4" | "mxfp4") || wgps == 0 {
        return None;
    }
    let shipped = g1250_gemm_config_epi(kind, "", m, n, k, wgps)?;
    let (base, kslot, _) = g1250_gemm_family(kind)?;
    let slots = k / kslot;
    if m > G1250_GEMM_LARGE_M && n % 256 == 0 && slots >= 4 && m <= 16384 {
        let tx = n / 256;
        let ty = m.div_ceil(256);
        let rounds = ty.div_ceil(ty.min((wgps / tx).max(1)));
        let gys = ty.div_ceil(rounds);
        let mut alt = vec![format!("{base}_g1250_256x256w4_r4_la_bps"), format!("{base}_g1250_256x256w4_r4_la_bps_ps"), format!("{base}_g1250_128x256w4_r4_la_bps_ps")];
        alt.extend(g1250_q4_cluster_opt_kernels(base, m, n, k, wgps));
        return Some(G1250MxPsPlan {
            kernel: format!("{base}_g1250_256x256w4_r3_la_bps_ps"),
            splits: 1,
            reduce: None,
            zero: None,
            tile: (256, 256),
            persistent: true,
            grid: (tx as u32, gys as u32, 1),
            ty: ty as u32,
            ystep: gys as u32,
            alternatives: alt,
        });
    }
    let (bm, bn) = shipped.tile;
    // the shipped tile's waves: 32x128 -> 4, 64x128 / 128x128 -> 8, 256x128 -> 16 (no pre-shuffled form: the 16-row blocks do not split over 16 waves)
    let waves = match bm {
        32 => 4,
        64 | 128 => 8,
        _ => 16,
    };
    if shipped.regime == GemmRegime::Router || bn % (16 * waves) != 0 || shipped.kernel.contains("_c4x4") {
        return None;
    }
    let kernel = format!("{}_bps", shipped.kernel);
    let mut alternatives = Vec::new();
    for t in ["64x128w4", "128x128w4", "64x256w4", "128x256w4"] {
        let (tbm, tbn) = (t.split('x').next()?.parse::<u64>().ok()?, t.split('x').nth(1)?.trim_end_matches("w4").parse::<u64>().ok()?);
        if n % tbn == 0 && m.div_ceil(tbm) * (n / tbn) * shipped.splits as u64 <= 4 * wgps {
            let sk = if shipped.splits > 1 { "_splitk" } else { "" };
            let ring = if slots / shipped.splits as u64 >= 3 { "_r3_la" } else { "" };
            alternatives.push(format!("{base}_g1250_{t}{sk}{ring}_bps"));
        }
    }
    let (gx, gy) = (n / bn as u64, m.div_ceil(bm as u64));
    Some(G1250MxPsPlan { kernel, splits: shipped.splits, reduce: shipped.reduce, zero: shipped.zero, tile: (bm, bn), persistent: false, grid: (gx as u32, gy as u32, shipped.splits), ty: 0, ystep: 0, alternatives })
}

/// The launch of the opt-in fast batched GEMM ([`g1250_bmm_fast_plan`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct G1250BmmFastPlan {
    pub kernel: String,
    pub tile: (u32, u32),
    /// `(N / BN, ceil(M / BM), B)`
    pub grid: (u32, u32, u32),
    /// workgroups of the launch and the rounds they need on `wgps` workgroup processors
    pub workgroups: u64,
    pub rounds: u64,
}

/// The OPT-IN batched MXFP8 GEMM with a 4-slot ring and the pre-shuffled weight (`out[b, m, n] = A[b, m, k] B[b, n, k]^T`; `bmm_a8w8_mxfp8_g1250_<tile>_r4_bps`, `_r3_bps` for 3 K slots): the tile is the
/// one that fills the machine with the fewest idle workgroup processors in its last round (FlyDSL's rule: minimal tail, then the M tile closest to `m`, then the widest N tile) among `32x128`, `64x64`,
/// `64x128`, `128x128` (`B = 128, M = 64, N = 128, K = 512`: `64x64`, 256 workgroups = one round on 256 WGPs; the shipped `128x128` rule needs 128 workgroups of 1 x 1 tiles); all `K / 128` slots of a short K
/// (`K = 512` = 4) are in flight from the prologue (`_r4`). CPU-verified only; the harness runs it with `--fast-bmm`. None: `kind != "mxfp8"` or a shape outside the shipped rule's.
pub fn g1250_bmm_fast_plan(kind: &str, b: u64, m: u64, n: u64, k: u64, wgps: u64) -> Option<G1250BmmFastPlan> {
    g1250_bmm_kernel(kind, b, m, n, k)?;
    if kind != "mxfp8" || wgps == 0 || k / 128 < 3 {
        return None;
    }
    let want = (1u64 << (64 - (m.max(2) - 1).leading_zeros())).clamp(16, 128);
    let mut best: Option<((u64, u64, u64), (u32, u32))> = None;
    for (bm, bn) in [(32u32, 128u32), (64, 64), (64, 128), (128, 128)] {
        if n % bn as u64 != 0 {
            continue;
        }
        let wgs = m.div_ceil(bm as u64) * (n / bn as u64) * b;
        let tail = wgs.div_ceil(wgps) * wgps - wgs;
        let rank = (tail, (bm as u64).abs_diff(want), u64::MAX - bn as u64);
        if best.map_or(true, |(r, _)| rank < r) {
            best = Some((rank, (bm, bn)));
        }
    }
    let (_, (bm, bn)) = best?;
    let ring = if k / 128 >= 4 { "_r4" } else { "_r3" };
    let workgroups = m.div_ceil(bm as u64) * (n / bn as u64) * b;
    Some(G1250BmmFastPlan {
        kernel: format!("bmm_a8w8_mxfp8_g1250_{bm}x{bn}{ring}_bps"),
        tile: (bm, bn),
        grid: ((n / bn as u64) as u32, m.div_ceil(bm as u64) as u32, b as u32),
        workgroups,
        rounds: workgroups.div_ceil(wgps),
    })
}

// ------------------------------------------------------------------------------------------------------------------------------ gfx1250 MLA kernels

/// The launch regime of a gfx1250 absorbed-MLA decode (docs/g1250-mla-v4.md).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MlaRegime {
    /// one CTA per (sequence, head group), the whole context: `mla_decode_g1250_qh<H>` (the machine is full or the context short)
    Single,
    /// few sequences, long context: the pages split over grid z (`_kvsplit`) and combined by `mla_reduce_g1250_d512_s<S>`
    Split,
    /// `qh >= 32`: `qh / 16` (at most 4) Q tiles per CTA share every staged KV page (the multi-tile kernels; they split like the others)
    MultiTile,
}

/// Tokens of an MLA page.
pub const G1250_MLA_PAGE: u64 = 64;
/// Fewest pages a split covers (two pages = 128 tokens: the 2-slot KV ring needs a second page to overlap its copy with the window).
pub const G1250_MLA_MIN_SPLIT_PAGES: u64 = 2;
/// Fewest pages a DENSE split covers and the most dense splits (measured on MI450: the dense window of a split costs more than a sparse one, so a split of 2 pages or a 32-way split loses to a coarser one:
/// `B = 8, qh = 32, ctx = 16384` S = 16 36.3 us against S = 32 40.8 us; `B = 4, qh = 16, ctx = 16384` 27.2 against 32.0; `B = 2, qh = 16, ctx = 2048` S = 8 14.7 against S = 16 18.2).
pub const G1250_MLA_MIN_SPLIT_PAGES_DENSE: u64 = 4;
/// The largest dense split count of the shipped (first generation) decode kernels (the `_s16` reduce).
pub const G1250_MLA_MAX_SPLIT_DENSE: u32 = 16;
/// The fast decode generation (`_ih`) also takes a 32-way dense split when each split still covers at least this many pages (MI450 cold, `B x S` CTAs, the scheduled `_s<S>` reduce: `qh = 32`, `ctx = 16384` (8 pages per split):
/// `B = 8` S = 16 28.4 us / S = 32 26.7 us (aiter 29.3), `B = 4` 26.9 / 24.0, `B = 2` 26.2 / 23.1; `qh = 16`, `B = 8`: 24.4 / 21.8; `qh = 64`, `B = 8`: 32.7 / 32.2; but 4 pages per split loses: `B = 8`, `ctx = 8192` 20.4 / 22.1, `B = 4` 19.2 / 19.3).
pub const G1250_MLA_MIN_SPLIT_PAGES_DENSE32: u64 = 8;
/// Fewest pages of a context that is split at all (a shorter one is a single CTA: its split pays a second launch).
pub const G1250_MLA_SPLIT_CTX_PAGES: u64 = 8;

/// One gfx1250 MLA decode launch decision.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct G1250MlaPlan {
    /// the decode kernel
    pub kernel: String,
    /// KV splits S (1 = none): grid z of the `_kvsplit` kernel
    pub splits: u32,
    /// the `pps` kernarg: pages per split (the splits cover `pages_per_split * splits >= pages`)
    pub pages_per_split: u32,
    /// `mla_reduce_g1250_d512_s<S>` after a split decode
    pub reduce: Option<String>,
    /// Q tiles of 16 heads per CTA
    pub qtiles: u32,
    /// CTAs along grid x (`qh128` = 2 head groups of 64)
    pub hgroups: u32,
    pub regime: MlaRegime,
    pub sparse: bool,
    pub two_src: bool,
}

/// `mla_decode_g1250_qh<H>[_kvsplit]` / `mla_decode_sparse_g1250_qh<H>[_2src][_kvsplit]` (None: `qh` outside the family: dense 8 / 16 / 32 / 64 / 128, sparse 16 / 32 / 64).
pub fn g1250_mla_decode_name(qh: u64, sparse: bool, two_src: bool, split: bool) -> Option<String> {
    let ok = if sparse { [16u64, 32, 64].contains(&qh) } else { [8u64, 16, 32, 64, 128].contains(&qh) };
    if !ok || (two_src && !sparse) {
        return None;
    }
    Some(format!("mla_decode{}_g1250_qh{qh}{}{}", if sparse { "_sparse" } else { "" }, if two_src { "_2src" } else { "" }, if split { "_kvsplit" } else { "" }))
}

/// The decode kernel (+ the reduce) of `b` sequences of `qh` heads with `ctx` tokens of context (`sparse`: `ctx` = `K_top` (+ the window tokens), a multiple of 64), `wgps`
/// workgroup processors: the context is split over grid z when the sequences x head groups leave the machine idle (`ctx` at least [`G1250_MLA_SPLIT_CTX_PAGES`] pages, each split at least
/// [`G1250_MLA_MIN_SPLIT_PAGES`] pages, S in 2 / 4 / 8 / 16 / 32: the compile-time reduces; dense: at least [`G1250_MLA_MIN_SPLIT_PAGES_DENSE`] pages, S up to
/// [`G1250_MLA_MAX_SPLIT_DENSE`]). The split count is the SMALLEST S whose `sequences x head groups x S` fills every WGP (a launch of
/// fewer CTAs than WGPs leaves workgroup processors idle: `B = 64, qh = 64, ctx = 8192` at S = 2 is 128 CTAs on 256 WGPs); when no allowed S fills the machine, the largest allowed S.
pub fn g1250_mla_decode_plan_ex(b: u64, qh: u64, ctx: u64, sparse: bool, two_src: bool, wgps: u64) -> Option<G1250MlaPlan> {
    if b < 1 || b > 65535 || ctx < 1 || ctx > 65536 || (sparse && ctx % 64 != 0) {
        return None;
    }
    g1250_mla_decode_name(qh, sparse, two_src, false)?;
    if g1250_mla_fast_decode_wins(b, qh, ctx, sparse) {
        let pages = ctx.div_ceil(G1250_MLA_PAGE);
        let sp = g1250_mla_pick_splits(b, pages, sparse, wgps, true);
        let use_p2 = !sparse && !two_src && qh == 64 && sp > 1 && pages.div_ceil(sp as u64) >= 16;
        return g1250_mla_fast_plan_ex(b, qh, ctx, sparse, two_src, wgps, use_p2);
    }
    let qtiles = (qh.min(64) / 16).max(1) as u32;
    let hgroups = qh.div_ceil(64) as u32;
    let pages = ctx.div_ceil(G1250_MLA_PAGE);
    let ctas = b * hgroups as u64;
    let splits = g1250_mla_pick_splits(ctas, pages, sparse, wgps, false);
    let split = splits > 1;
    let kernel = g1250_mla_decode_name(qh, sparse, two_src, split)?;
    let regime = if qtiles > 1 {
        MlaRegime::MultiTile
    } else if split {
        MlaRegime::Split
    } else {
        MlaRegime::Single
    };
    Some(G1250MlaPlan {
        kernel,
        splits,
        pages_per_split: pages.div_ceil(splits as u64) as u32,
        reduce: split.then(|| format!("mla_reduce_g1250_d512_s{splits}")),
        qtiles,
        hgroups,
        regime,
        sparse,
        two_src,
    })
}

/// Whether the fast decode generation (`..._ih`, [`g1250_mla_fast_plan_ex`]) beats the shipped one for a launch: the MI450 sweep of `tools/mi450/g1250_fam_mla.py --fast-mla` (each form with its own split rule, `B` 1 .. 64,
/// context 1024 .. 16384 dense / `K_top` 512 .. 2048 sparse, 0 NaN and 0 out of tolerance everywhere), cold microseconds, fast / shipped:
/// * dense `qh = 64`: 0.51 .. 0.80 at every point (`B = 64, ctx = 8192`: 83.6 vs 106.9 us split, 137.6 vs 180.8 us single); `qh = 128`: 0.72 .. 0.97 (11 of 12 points; `B = 16, ctx = 4096` 1.06);
/// * dense `qh = 32`: 0.78 .. 0.97 for `ctx <= 4096` and for `B <= 4`; at `B >= 8`, `ctx` 8192 .. 16384 the first generation was 1.01 .. 1.08 SLOWER, but with the relaxed scheduling mode 2 (`mode2` + `ralru` + `msbgroup` on the dense fast
///   decode) and the prefetching split reduce it wins everywhere measured (cold us, fast / shipped: `B = 16, ctx = 8192` 25.3 / 27.0, `B = 16, ctx = 16384` 33.4 / 34.5, `B = 8, ctx = 16384` 30.4 / 31.6, `B = 32, ctx = 4096` 23.2 / 25.1);
///   dense `qh = 16`: 0.71 .. 0.92 for `B <= 4`, `ctx <= 4096`, but 1.0 .. 1.4 for more sequences or a longer context (`B = 8, ctx = 8192` 18.8 / 17.7, `B = 4, ctx = 16384` 25.1 / 21.7)
///   (`B = 2, ctx = 256` 5.55 vs 7.78 us); `qh = 8` has no fast kernel;
/// * sparse `qh = 64`: 0.57 .. 0.82 (the one- and two-source forms, split or not; `B = 64, K_top = 1024` 31.3 vs 43.1 us split); sparse `qh = 32` is 1.0 .. 1.4 slower (the shipped kernel stays).
pub fn g1250_mla_fast_decode_wins(b: u64, qh: u64, ctx: u64, sparse: bool) -> bool {
    if sparse {
        return qh == 32 || qh == 64;
    }
    match qh {
        32 | 64 | 128 => true,
        16 => b <= 4 && ctx <= 4096,
        _ => false,
    }
}

/// The KV split count of a decode launch of `ctas` workgroups over `pages` pages (1 = no split): the rule of [`g1250_mla_decode_plan_ex`].
fn g1250_mla_pick_splits(ctas: u64, pages: u64, sparse: bool, wgps: u64, fast: bool) -> u32 {
    let mut splits = 1u32;
    if ctas < wgps && pages >= G1250_MLA_SPLIT_CTX_PAGES {
        let min_pages = if sparse { G1250_MLA_MIN_SPLIT_PAGES } else { G1250_MLA_MIN_SPLIT_PAGES_DENSE };
        let max_split = if sparse || fast { 32 } else { G1250_MLA_MAX_SPLIT_DENSE };
        // (the fast dense kernels' 32-way split needs 8 pages per split)
        let allowed = |c: &&u32| pages / **c as u64 >= if !sparse && **c == 32 { min_pages.max(G1250_MLA_MIN_SPLIT_PAGES_DENSE32) } else { min_pages } && **c <= max_split;
        let cands = [2u32, 4, 8, 16, 32];
        splits = cands.iter().filter(allowed).find(|&&c| ctas * c as u64 >= wgps).or_else(|| cands.iter().rev().find(allowed)).copied().unwrap_or(1);
    }
    splits
}

/// `g1250_mla_decode_plan_ex` on the 256-WGP machine, without the window source.
pub fn g1250_mla_decode_plan(b: u64, qh: u64, ctx: u64, sparse: bool) -> Option<G1250MlaPlan> {
    g1250_mla_decode_plan_ex(b, qh, ctx, sparse, false, 256)
}

/// `mla_decode_g1250_qh<H>_ih[_p2][_kvsplit]` (dense, `H` in 16 / 32 / 64 / 128; `p2`: two pages per window, `H` <= 64) / `mla_decode_sparse_g1250_qh<H>_ih[_tdm][_2src][_kvsplit]` (sparse, `H` in 32 / 64 / 128; `_tdm` 4-group TDM 2D Gather at `H` >= 64)
/// (None: outside the fast family; the caller falls back to [`g1250_mla_decode_name`]).
pub fn g1250_mla_fast_name(qh: u64, sparse: bool, two_src: bool, split: bool, p2: bool) -> Option<String> {
    let ok = if sparse { [32u64, 64, 128].contains(&qh) && !p2 } else { [16u64, 32, 64, 128].contains(&qh) && (!p2 || qh <= 64) };
    if !ok || (two_src && !sparse) {
        return None;
    }
    let tdm = if sparse && (qh == 32 || qh == 64) { "_tdm" } else { "" };
    Some(format!("mla_decode{}_g1250_qh{qh}_ih{tdm}{}{}{}", if sparse { "_sparse" } else { "" }, if p2 { "_p2" } else { "" }, if two_src { "_2src" } else { "" }, if split { "_kvsplit" } else { "" }))
}

/// Plan of the fast decode generation (independent 16-head waves, permlane softmax, `Fp8_16x16x128`; docs/g1250-mla-v4.md section 9; silicon-validated on MI450, chosen by [`g1250_mla_decode_plan_ex`] where [`g1250_mla_fast_decode_wins`]): the same shapes and
/// split rule as [`g1250_mla_decode_plan_ex`], but ONE CTA covers all `qh` heads (`qh / 16` waves, `hgroups = 1`: the splits are the only parallelism beyond the sequences), so a split decode
/// launches `b x S` CTAs. None outside the fast family (dense qh 16 .. 128, sparse qh 32 .. 128): fall back to the shipped plan. Explicit use (harness `--fast-mla`) forces the fast kernels at every shape.
pub fn g1250_mla_fast_plan_ex(b: u64, qh: u64, ctx: u64, sparse: bool, two_src: bool, wgps: u64, p2: bool) -> Option<G1250MlaPlan> {
    if b < 1 || b > 65535 || ctx < 1 || ctx > 65536 || (sparse && ctx % 64 != 0) {
        return None;
    }
    g1250_mla_fast_name(qh, sparse, two_src, false, p2)?;
    let pages = ctx.div_ceil(G1250_MLA_PAGE);
    let splits = g1250_mla_pick_splits(b, pages, sparse, wgps, true);
    let split = splits > 1;
    let kernel = g1250_mla_fast_name(qh, sparse, two_src, split, p2)?;
    let qtiles = (qh / 16) as u32;
    let regime = if qtiles > 1 {
        MlaRegime::MultiTile
    } else if split {
        MlaRegime::Split
    } else {
        MlaRegime::Single
    };
    Some(G1250MlaPlan { kernel, splits, pages_per_split: pages.div_ceil(splits as u64) as u32, reduce: split.then(|| format!("mla_reduce_g1250_d512_s{splits}")), qtiles, hgroups: 1, regime, sparse, two_src })
}

/// `g1250_mla_fast_plan_ex` on the 256-WGP machine, one page per window, without the window source.
pub fn g1250_mla_fast_plan(b: u64, qh: u64, ctx: u64, sparse: bool) -> Option<G1250MlaPlan> {
    g1250_mla_fast_plan_ex(b, qh, ctx, sparse, false, 256, false)
}

/// One `gfx1250` MLA v4.1 sparse prefill/decode launch decision (`mla_v41_g1250_qh64_{a8w4,a8w8}[_c]`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct G1250MlaV41Plan {
    pub kernel: String,
    /// `S` in `1..=16`: `grid = (S, N, 1)`, `block = (128, 1, 1)`, `cluster = (S, 1, 1)` when `S > 1` (`(0, 0, 0)` when `S == 1`).
    pub splits: u32,
    pub grid: (u32, u32, u32),
    pub cluster: (u32, u32, u32),
    pub a8w4: bool,
}

/// Auto split-K rule of `mla_v41_g1250_qh64_*` on `gfx1250` (`wgps` = 256, calibrated on MI450 with the 4-wave x 4-split batched `SCOPE_SE` cluster epilogue):
/// * `n > 64`: `1` split (`N = 96`: `18.3 / 21.8 us` at `topk = 512`, `28.8 / 32.5 us` at `topk = 1024`);
/// * `prefix_nnz == 512 * n`: `4` splits at `n <= 4` (`12.8 / 14.3 us` vs `15.7 us`), `8` splits at `n <= 16 && n * 8 <= wgps` (`N = 16`: `13.0 / 18.7 us` vs `16.0 / 19.1 us`), else `1` (`N = 64`: `16.7 / 20.3 us`);
/// * `prefix_nnz == 1024 * n`: `8` splits when `n <= 16 && n * 8 <= wgps` (`N = 16`: `14.05 / 19.87 us`), `4` splits when `n <= 64 && n * 4 <= wgps` (`N = 64`: `20.56 / 26.06 us`), else `2`;
/// * other prefix lengths: minimizes `walk_tiles * packed + (c0 + c1 * n * 64 * s)` over `s in 1..=16`.
pub fn g1250_mla_v41_splits(n: u64, prefix_nnz: u64, wgps: u64) -> u32 {
    if n == 0 || wgps == 0 || n > 64 {
        return 1;
    }
    if prefix_nnz == 512 * n {
        if n <= 16 && n * 16 <= wgps {
            return 16;
        }
        if n <= 64 && n * 4 <= wgps {
            return 4;
        }
        return 1;
    }
    if prefix_nnz == 1024 * n {
        if n <= 16 && n * 16 <= wgps {
            return 16;
        }
        if n <= 64 && n * 4 <= wgps {
            return 4;
        }
        return 1;
    }
    let avg_keys = prefix_nnz as f64 / n as f64;
    let base_tiles = (avg_keys / 64.0).ceil();
    let mut best_s = 1u32;
    let mut best_cost = base_tiles * 64.0;
    for s in 2u32..=16 {
        let tiles_s = (base_tiles / s as f64).ceil();
        if tiles_s < 1.0 {
            continue;
        }
        let wgs = n * s as u64;
        let waves = if wgs <= wgps { 1.0 } else { (wgs as f64 / wgps as f64).ceil() };
        let cost = tiles_s * 64.0 * waves + 220.0 + 0.03 * (n as f64) * 64.0 * (s as f64);
        if cost < best_cost {
            best_cost = cost;
            best_s = s;
        }
    }
    best_s
}

/// Launch plan for `mla_v41_g1250_qh64_{a8w4,a8w8}[_c]` (`qh == 64`, `d == 512`, `1 <= n <= 16384` for `splits == 1` and `1 <= n <= 1000` for `splits > 1` so 32-bit `out` / `partial_r` byte offsets never overflow; `splits_override`: `Some(1..=16)` or `None` for auto).
pub fn g1250_mla_v41_plan(n: u64, qh: u64, d: u64, a8w4: bool, prefix_nnz: u64, splits_override: Option<u32>, wgps: u64) -> Option<G1250MlaV41Plan> {
    if n < 1 || n > 16384 || qh != 64 || d != 512 {
        return None;
    }
    let splits = match splits_override {
        Some(s) if (1..=16).contains(&s) => s,
        Some(_) => return None,
        None => g1250_mla_v41_splits(n, prefix_nnz, wgps),
    };
    if splits > 1 && n > 1000 {
        return None;
    }
    let prec = if a8w4 { "a8w4" } else { "a8w8" };
    let kernel = if splits > 1 {
        format!("mla_v41_g1250_qh64_{prec}_c")
    } else {
        format!("mla_v41_g1250_qh64_{prec}")
    };
    let cluster = if splits > 1 { (splits, 1, 1) } else { (0, 0, 0) };
    Some(G1250MlaV41Plan { kernel, splits, grid: (splits, n as u32, 1), cluster, a8w4 })
}

/// Silicon-calibrated fast `mla_v41` two-stage launch plan (`mla_v41_g1250_qh64_{a8w4,a8w8}_fast[_kvsplit]` + `mla_reduce_g1250_d512_s<S>_cached` when `splits > 1`, avoiding SE dynamic-cluster serialization).
pub fn g1250_mla_v41_fast_plan(n: u64, qh: u64, d: u64, a8w4: bool, prefix_nnz: u64, splits_override: Option<u32>, wgps: u64) -> Option<(G1250MlaV41Plan, Option<String>)> {
    if n < 1 || n > 16384 || qh != 64 || d != 512 {
        return None;
    }
    let splits = match splits_override {
        Some(s) if (1..=16).contains(&s) => s,
        Some(_) => return None,
        None => {
            if n <= 4 {
                4
            } else if n <= 16 {
                8
            } else if n <= 64 {
                4
            } else if n <= 128 && prefix_nnz > 0 {
                2
            } else {
                1
            }
        }
    };
    let _ = wgps;
    // `_fast_kvsplit` caps `NQ` at 500 (since `PASSES <= 32` -> `500 * 32 * 131_072 < 2^31`); unsplit `_fast` caps `NQ` at 16384.
    let max_n = if splits > 1 { 500 } else { 16384 };
    if n > max_n {
        return None;
    }
    let prec = if a8w4 { "a8w4" } else { "a8w8" };
    let (kernel, reduce) = if splits > 1 {
        let r = if matches!(splits, 2 | 4 | 8 | 16 | 32) {
            format!("mla_reduce_g1250_d512_s{splits}_cached")
        } else {
            "mla_reduce_g1250_d512".to_string()
        };
        (format!("mla_v41_g1250_qh64_{prec}_fast_kvsplit"), Some(r))
    } else {
        (format!("mla_v41_g1250_qh64_{prec}_fast"), None)
    };
    Some((G1250MlaV41Plan { kernel, splits, grid: (splits, n as u32, 1), cluster: (0, 0, 0), a8w4 }, reduce))
}

/// Fast prefill `mla_prefill_g1250_{a8w8,bf16}_{m32x8,bm128}[_causal][_sparse]` (silicon-validated; chosen by [`g1250_mla_prefill_kernel`] where [`g1250_mla_fast_prefill_wins`]; 8 waves; `m32x8`: 256 queries per CTA, `S` a multiple of 256, else `bm128`: 128 queries, `S` a multiple of 128;
/// None: head dims other than 192 / 128, `S` not a multiple of 128, an unknown dtype: fall back to [`g1250_mla_prefill_kernel`]). A fast `_sparse` kernel's `block_indices` has one row per CTA query block of 256 / 128 queries.
pub fn g1250_mla_fast_prefill_kernel(dtype: &str, causal: bool, sparse: bool, s: u64, hd_qk: u64, hd_v: u64) -> Option<String> {
    let t = match dtype {
        "fp8" | "a8w8" => "a8w8",
        "bf16" => "bf16",
        _ => return None,
    };
    if hd_qk != 192 || hd_v != 128 || s < 128 || s % 128 != 0 {
        return None;
    }
    let v = if s % 256 == 0 { "m32x8" } else { "bm128" };
    Some(format!("mla_prefill_g1250_{t}_{v}{}{}", if causal { "_causal" } else { "" }, if sparse { "_sparse" } else { "" }))
}

/// Occupancy-aware fast prefill selector (`wgps = 256`):
/// * when `(s / 128) * b * h < wgps` (`s % 64 == 0`), chooses `_bm64` (`4` waves = `1` wave/SIMD, `64` queries/CTA);
/// * when `(s / 256) * b * h < wgps`, or for `bf16` sparse / `a8w8` dense+causal (`s % 128 == 0`), chooses `_m32x4` (`4` waves = `1` wave/SIMD, `128` queries/CTA; e.g. `B=1, S=2048, H=16` `bf16` dense `41.35 -> 30.38 us`, `1.13x`);
/// * otherwise falls back to [`g1250_mla_fast_prefill_kernel`] (`_m32x8` at `s % 256 == 0`, else `_bm128`).
pub fn g1250_mla_fast_prefill_kernel_bh(dtype: &str, causal: bool, sparse: bool, b: u64, h: u64, s: u64, hd_qk: u64, hd_v: u64, wgps: u64) -> Option<String> {
    let t = match dtype {
        "fp8" | "a8w8" => "a8w8",
        "bf16" => "bf16",
        _ => return None,
    };
    if hd_qk != 192 || hd_v != 128 || b < 1 || h < 1 || s < 64 || s % 64 != 0 {
        return None;
    }
    let tail = format!("{}{}", if causal { "_causal" } else { "" }, if sparse { "_sparse" } else { "" });
    if (s / 128).saturating_mul(b).saturating_mul(h) < wgps {
        return Some(format!("mla_prefill_g1250_{t}_bm64{tail}"));
    }
    if s % 128 != 0 {
        return None;
    }
    if (t == "bf16" && sparse) || (t == "a8w8" && !sparse) || (s / 256).saturating_mul(b).saturating_mul(h) < wgps {
        return Some(format!("mla_prefill_g1250_{t}_m32x4{tail}"));
    }
    g1250_mla_fast_prefill_kernel(dtype, causal, sparse, s, hd_qk, hd_v)
}

/// Whether the fast prefill (`_m32x8` / `_bm128`) beats the shipped 64-query kernel (MI450, `tools/mi450/g1250_fam_mla.py --fast-mla` and the `S` 1024 .. 8192, `H` 32 / 64 sweep, cold, fast / shipped):
/// * `bf16` non-causal dense 0.71 .. 0.84, non-causal block-sparse 0.71 .. 0.86 (`S = 8192` 378.6 vs 438.7 us), causal block-sparse 0.77 .. 0.87 (`S = 8192` 426 vs 488 us); `bf16` causal dense only wins at `S = 1024` (0.77 .. 0.83) and
///   loses from 2048 (1.0 .. 1.2): the shipped kernel stays;
/// * `a8w8` non-causal dense 0.86 .. 0.95; the causal and block-sparse forms are 0.85 .. 1.3 (no win from `S = 2048`): the shipped kernel stays;
/// * `S < 1024` (`S = 512`, `H = 32`): the fast kernels are 1.3 .. 1.7x SLOWER (the 256-query CTA leaves the machine half idle).
/// A fast `_sparse` kernel's `block_indices` has one row per CTA query block, see [`g1250_mla_prefill_query_block`].
pub fn g1250_mla_fast_prefill_wins(_bf16: bool, _causal: bool, _sparse: bool, s: u64) -> bool {
    s >= 1024 && s % 128 == 0
}

/// Queries per CTA of a prefill kernel (the row granularity of a `_sparse` kernel's `block_indices [B, S / BM, topk_blocks]`): 256 (`_m32x8`, `_m64x4`), 128 (`_bm128`, `_m32x4`), else 64 (`_bm64` and the shipped `_hd192_v128` kernels).
pub fn g1250_mla_prefill_query_block(kernel: &str) -> u64 {
    if kernel.contains("_m32x8") || kernel.contains("_m64x4") {
        256
    } else if kernel.contains("_bm128") || kernel.contains("_m32x4") {
        128
    } else {
        64
    }
}

/// `mla_prefill_g1250_{a8w8,bf16}_hd192_v128[_causal][_sparse]` (`dtype` `fp8` | `a8w8` | `bf16`; None: head dims other than 192 / 128, `s` not a multiple of 64, an unknown dtype).
pub fn g1250_mla_prefill_kernel(dtype: &str, causal: bool, sparse: bool, s: u64, hd_qk: u64, hd_v: u64) -> Option<String> {
    let t = match dtype {
        "fp8" | "a8w8" => "a8w8",
        "bf16" => "bf16",
        _ => return None,
    };
    if g1250_mla_fast_prefill_wins(t == "bf16", causal, sparse, s) {
        return g1250_mla_fast_prefill_kernel(dtype, causal, sparse, s, hd_qk, hd_v);
    }
    (hd_qk == 192 && hd_v == 128 && s >= 64 && s % 64 == 0).then(|| format!("mla_prefill_g1250_{t}_hd192_v128{}{}", if causal { "_causal" } else { "" }, if sparse { "_sparse" } else { "" }))
}

/// `fused_compress_kv_g1250_r<R>_d512_{bf16,fp8}` (R in 2, 4; the 512-wide latent row).
pub fn g1250_compress_kv_kernel(r: u64, dtype: &str, d: u64) -> Option<String> {
    let t = match dtype {
        "bf16" => "bf16",
        "fp8" | "mxfp8" => "fp8",
        _ => return None,
    };
    ([2u64, 4].contains(&r) && d == 512).then(|| format!("fused_compress_kv_g1250_r{r}_d512_{t}"))
}

// ------------------------------------------------------------------------------------------------------------------------------ gfx1250 DSA indexer kernels

/// Context chunks per workgroup processor of a split paged-MQA launch (`_s`): the chunks of all tokens number about this many per WGP (MI450: `T = 64, H = 64, ctx = 65536` 8192 CTAs 95 us against 32768
/// CTAs 126 us and 1024 CTAs 323 us; `T = 1024, ctx = 4096` 76 us against 93 us unsplit).
pub const G1250_MQA_CHUNKS_PER_WGP: u64 = 32;
/// Shortest context (keys) of a Small launch that is split (below it the base kernel streams the few pages itself).
pub const G1250_MQA_SPLIT_CTX: u64 = 512;
/// Contexts of the per-row top-K `_fast` form (a 2-pass select on the bf16-quantized key).
pub const G1250_TOPK_FAST_CTX: u64 = 4096;
/// Query tokens from which the single-head rotate + quantize kernel streams (`_nt`; `h = 1` only: the kernels with `h >= 16` pack two heads per wave (`_s`) at every token count).
pub const G1250_ROT_LARGE_T: u64 = 16;

/// `paged_mqa_logits_g1250_{fp8,mxfp4}_h<H>_d128[_s]` for `t` query tokens of `h` heads (16 / 32 / 64) over contexts of up to `ctx` keys (1 ..= 262144): `_s` for every `t` with `ctx >= 512` (the context
/// split over grid y: see [`g1250_mqa_split`]; one chunk per token once `t` fills the machine, where it equals the base kernel), else the base kernel (one CTA per token). The `_rowgrp` form (16 rows per CTA
/// share each K page load) is never selected: on MI450 it is slower than the split kernel at every token count (`T = 64, H = 64, ctx = 65536` 11287 us against 95 us; `T = 2048, ctx = 4096` 759 us against 140 us).
/// `dtype`: `fp8` | `mxfp4`.
pub fn g1250_mqa_logits_kernel(t: u64, h: u64, ctx: u64, dtype: &str) -> Option<String> {
    let d = match dtype {
        "fp8" => "fp8",
        "fp8_preshuf" => "fp8_preshuf",
        "mxfp4" | "fp4" => "mxfp4",
        _ => return None,
    };
    if t < 1 || !(1..=262144).contains(&ctx) || ![16u64, 32, 64].contains(&h) {
        return None;
    }
    // (the preshuffled-cache kernel is split at every context: its CTA is 4 waves each scoring whole pages)
    let sfx = if ctx >= G1250_MQA_SPLIT_CTX || d == "fp8_preshuf" { "_s" } else { "" };
    Some(format!("paged_mqa_logits_g1250_{d}_h{h}_d128{sfx}"))
}

/// Pages per CTA at most / at least of the preshuffled-cache paged-MQA kernel (`fp8_preshuf`): the chunk is `ceil(t * pages / G1250_MQA_PRE_CTAS)` pages clamped to this range. MI450 (4-wave CTAs, direct
/// `b128` loads): `T = 1, ctx = 1024` chunk 2 1.81 us (chunk 1 2.03, chunk 4 1.88), `T = 16, ctx = 16384` chunk 4 4.80 us (chunk 8 5.04, 16 6.7), `T = 64, H = 64, ctx = 65536` chunk 16 44.8 us (chunk 8 49.5, 4 81).
pub const G1250_MQA_PRE_CHUNK: (u64, u64) = (2, 16);
/// CTAs the preshuffled-cache kernel aims at before the chunk clamp.
pub const G1250_MQA_PRE_CTAS: u64 = 1024;

/// The context split of the preshuffled-cache paged-MQA launch (`paged_mqa_logits_g1250_fp8_preshuf_h<H>_d128_s`): `(chunk_pages, chunks)` = the `chunk_pages` kernarg and grid y.
pub fn g1250_mqa_pre_split(t: u64, ctx: u64) -> (u64, u64) {
    let pages = ctx.div_ceil(64).max(1);
    let chunk_pages = (t.max(1) * pages).div_ceil(G1250_MQA_PRE_CTAS).clamp(G1250_MQA_PRE_CHUNK.0, G1250_MQA_PRE_CHUNK.1);
    (chunk_pages, pages.div_ceil(chunk_pages))
}

/// The context split of a Small paged-MQA launch (`_s`): `(chunk_pages, chunks)` = the `chunk_pages` kernarg and grid y: the `ceil(ctx / 64)` pages are cut into the chunks that fill `wgps` workgroup
/// processors `G1250_MQA_CHUNKS_PER_WGP` times over with the `t` tokens (at least 2 pages per chunk: a chunk's 2-slot ring needs a second page to overlap).
pub fn g1250_mqa_split(t: u64, ctx: u64, wgps: u64) -> (u64, u64) {
    let pages = ctx.div_ceil(64).max(1);
    let want = (G1250_MQA_CHUNKS_PER_WGP * wgps / t.max(1)).clamp(1, (pages / 2).max(1));
    let chunk_pages = pages.div_ceil(want);
    (chunk_pages, pages.div_ceil(chunk_pages))
}

/// Longest row (columns) the register-resident exact select `_reg<E>` serves (E = 16 keys per thread of 1024 threads).
pub const G1250_TOPK_REG_CTX: u64 = 16384;

/// `topk_per_row_g1250_{decode,prefill,plain}_f32_k<K>[_reg<E>]` for `rows` rows of up to `ctx` columns (`mode` `decode` | `prefill` | `plain`; K in 1 ..= 2048): rows of up to 16384 columns run the exact
/// register-resident select `_reg<E>` (`E = ceil(ctx / 1024)` rounded up to a power of two: the row is read ONCE, four 8-bit passes over the registers, one wave scanning each histogram; MI450 `ctx = 2048`,
/// K = 512: 6.7 us against 11.6 for the exact 4-pass global form and 7.9 for the inexact `_fast` form, `ctx = 16384`, 16 rows: 29.7 against 32.8 us), longer rows the exact 4-pass select with the LDS candidate
/// compaction. A row of `L <= K` columns is copied whole by all of them. (`_fast`, the 2-pass select on the top 16 bits of the key, stays available by name.)
pub fn g1250_topk_per_row_kernel(rows: u64, ctx: u64, k: u64, mode: &str) -> Option<String> {
    g1250_topk_plan(rows, ctx, k, mode).map(|p| p.kernel)
}

/// The exact (4-pass / register-resident) kernel of the rules above, below the sampled-pivot forms of [`g1250_topk_plan`].
fn g1250_topk_exact_kernel(rows: u64, ctx: u64, k: u64, mode: &str) -> Option<String> {
    if rows < 1 || ctx < 1 || ctx > (1 << 26) || !(1..=2048).contains(&k) || !["decode", "prefill", "plain"].contains(&mode) {
        return None;
    }
    let sfx = if ctx <= G1250_TOPK_REG_CTX {
        if (G1250_TOPK_REG256_CTX.0..=G1250_TOPK_REG256_CTX.1).contains(&ctx) && k <= G1250_TOPK_REG256_MAX_K {
            // the 256-thread form: 8 keys per thread, 8 waves (a barrier and a block collective cost with the waves: 1024 threads 5.2 us, 256 threads 4.07 us at `S`)
            format!("_reg{}x256", ctx.div_ceil(256).next_power_of_two())
        } else {
            format!("_reg{}", ctx.div_ceil(1024).next_power_of_two())
        }
    } else {
        String::new()
    };
    Some(format!("topk_per_row_g1250_{mode}_f32_k{k}{sfx}"))
}

/// The row lengths (columns, inclusive) and the largest K of the 256-thread register-resident select `_reg<E>x256` (`E = ceil(ctx / 256)`, 8 keys per thread at `ctx = 2048`) that
/// [`g1250_topk_per_row_kernel`] chooses. MI450 `S` (`R = 1`, `ctx = 2048`, `K = 512`, cold): 4.07 us against 4.62 us of aiter / FlyDSL (1.13x .. 1.16x; the 1024-thread `_reg2` takes 5.2 us,
/// `_reg4x512` 4.4 us, `_reg16x128` 5.6 us); `T`: 63 cases (7 distributions x 3 modes, ragged rows, `next_n = 2`) with 0 wrong rows. Validated at `K = 512` only: larger K keep `_reg<E>`.
pub const G1250_TOPK_REG256_CTX: (u64, u64) = (1025, 2048);
pub const G1250_TOPK_REG256_MAX_K: u64 = 512;

/// The sampled-pivot single-CTA top-K `topk_per_row_g1250_{decode,prefill,plain}_f32_k<K>_regs32x512` (docs/g1250-indexer.md 2.2.6) for rows of 8192 ..= 16384 columns and K in 256 ..= 1024: a sample of every 8th column
/// picks a pivot, the ~1.45 K survivors are selected exactly through an offset digit; rows the check rejects (ties, dense / equal rows) take the exact register-resident select inside the same kernel. MI450 `M` (`R = 16`, `ctx = 16384`,
/// `K = 512`, cold, vs the vendor): gaussian 8.4 us vs 9.8, clustered 10.3 vs 14.0, dense 14.0 vs 15.3, dense_tied 18.5 vs 18.8, equal 31.9 vs 60.0 (the exact `_reg16` takes 19 / 20 / 30 / 35 / 185); the pivot bin of a dense / tied / equal row is refined to the exact key of the target-th sample (`pivot_u32`) and the survivor digits are scaled to the sample span (2.2.8); `T`: 44 cases with 0 wrong rows. The harness
/// runs it with `--fast-topk`; [`g1250_topk_plan`] chooses it for K in [`G1250_TOPK_SAMP_K`].
pub fn g1250_topk_fast_plan(rows: u64, ctx: u64, k: u64, mode: &str) -> Option<String> {
    let ok = rows >= 1 && (8192..=16384).contains(&ctx) && (256..=1024).contains(&k) && ["decode", "prefill", "plain"].contains(&mode);
    ok.then(|| format!("topk_per_row_g1250_{mode}_f32_k{k}_regs32x512"))
}

/// Silicon-validated `K` endpoints (`512` and `1024`) the DEFAULT top-K plan [`g1250_topk_plan`] serves with the sampled-pivot forms (`_regs32x512` at `M`, `_msamp<G>` with `G <= 4` at `L`).
pub const G1250_TOPK_SAMP_K: (u64, u64) = (512, 1024);

/// The launch of the default per-row top-K ([`g1250_topk_plan`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TopkPlan {
    pub kernel: String,
    /// CTAs per row (1: the one-CTA forms, no workspace; `G`: the multi-CTA `_msamp<G>`, grid `(G, rows)` / decode `(G, B, next_n)`)
    pub ctas_per_row: u32,
    /// bytes of the workspace `ws` (any contents; 0 for the one-CTA forms)
    pub ws_bytes: u64,
    /// bytes of the control counters `ctr` (0 for the one-CTA forms; ZEROED ONCE at allocation, restored to zero by the kernel itself, one launch at a time)
    pub ctr_bytes: u64,
}

/// The DEFAULT per-row top-K of a launch: the exact kernel of the rules of [`g1250_topk_per_row_kernel`], except where the sampled-pivot forms are silicon-proven faster than the vendor's FlyDSL / aiter top-K on EVERY
/// distribution (docs/g1250-indexer.md 2.2.6 - 2.2.8; MI450, cold): for `K` in `{512, 1024}` ([`G1250_TOPK_SAMP_K`]), rows of 8192 ..= 16384 columns run `_regs32x512` (`M`, `R = 16`, `K = 512`: gaussian 8.4 us vs 9.8, clustered 10.3 vs 14.0,
/// dense 14.0 vs 15.3, dense_tied 18.5 vs 18.8, equal 31.9 vs 60.0 (torch)), and rows of 65536 ..= 131072 columns (`G <= 4`) run the multi-CTA `_msamp<G>` ([`g1250_topk_msamp_plan`]; `L`, `R = 64`, `ctx = 131072`, `K = 1024`: 18.4 / 22.9 / 26.8 /
/// 39.8 / 67.7 us vs 41.3 / 63.0 / 72.7 / 107 / 506; larger `ctx` up to `2^21` stays opt-in via [`g1250_topk_msamp_plan`] and falls back to exact by default). A multi-CTA launch is refused (the exact form is returned) when its workspace or the logits would overflow the 2 GiB buffer descriptors.
pub fn g1250_topk_plan(rows: u64, ctx: u64, k: u64, mode: &str) -> Option<TopkPlan> {
    let exact = g1250_topk_exact_kernel(rows, ctx, k, mode)?;
    if k == G1250_TOPK_SAMP_K.0 || k == G1250_TOPK_SAMP_K.1 {
        if let Some(p) = g1250_topk_msamp_plan(rows, ctx, k, mode) {
            if p.ctas_per_row <= 4 {
                return Some(TopkPlan { kernel: p.kernel, ctas_per_row: p.ctas_per_row, ws_bytes: p.ws_bytes, ctr_bytes: p.ctr_bytes });
            }
        }
        if let Some(kernel) = g1250_topk_fast_plan(rows, ctx, k, mode) {
            return Some(TopkPlan { kernel, ctas_per_row: 1, ws_bytes: 0, ctr_bytes: 0 });
        }
    }
    Some(TopkPlan { kernel: exact, ctas_per_row: 1, ws_bytes: 0, ctr_bytes: 0 })
}

/// The launch of the opt-in single-launch multi-CTA top-K ([`g1250_topk_mcta_plan`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TopkMctaPlan {
    pub kernel: String,
    /// CTAs per row (a power of two, 2 ..= 64)
    pub ctas_per_row: u32,
    /// all CTAs of the launch (`rows x ctas_per_row`, at most `G1250_MHC_WMMA_WGPS`: they must all be resident at once)
    pub ctas: u64,
    /// bytes of the workspace `ws` (any contents): per row 16384 + 8 `ctx` (the two ping-pong histograms, the tie keys and columns)
    pub ws_bytes: u64,
    /// bytes of the control counters `ctr` (128 per row; zeroed ONCE at allocation, never reset by the kernel; one launch at a time)
    pub ctr_bytes: u64,
}

/// The OPT-IN single-launch co-resident multi-CTA top-K `topk_per_row_g1250_{decode,prefill,plain}_f32_k<K>_mcta<G>` (`G` CTAs of 256 threads per row, one arrival rendezvous on the 11-bit global histogram + a
/// last-arriver tie select): `G` = the largest power of two with `rows G <= 256` WGPs, at most 64, at least 2 (`M`: 16 rows -> 16, `L`: 64 rows -> 4). `None` for rows of fewer than 8192 columns (the Small regime
/// keeps the register-resident one-CTA select), for `ctx` past `2^24`, for K outside 1 ..= 2048 or more than 128 rows. Silicon-validated (66 `T` cases, 0 wrong rows) but NOT faster than the register-resident select (`M` 31.6 vs 20.7 us) or the exact 4-pass form (`L` 80.9 vs 75.2 us), so
/// [`g1250_topk_per_row_kernel`] never chooses it (the harness runs it with `--mcta-topk`).
pub fn g1250_topk_mcta_plan(rows: u64, ctx: u64, k: u64, mode: &str) -> Option<TopkMctaPlan> {
    // (the buffer descriptors of the workspace and the logits address at most 2 GiB: `rows (16384 + 8 ctx) < 2^31`, `rows ctx 4 < 2^31`)
    let ok = (1..=128).contains(&rows) && (8192..=(1 << 24)).contains(&ctx) && (1..=2048).contains(&k) && ["decode", "prefill", "plain"].contains(&mode) && rows * (16384 + 8 * ctx) < (1 << 31);
    if !ok {
        return None;
    }
    let g = (1u64 << (63 - (G1250_MHC_WMMA_WGPS / rows).leading_zeros())).min(64) as u32;
    Some(TopkMctaPlan { kernel: format!("topk_per_row_g1250_{mode}_f32_k{k}_mcta{g}"), ctas_per_row: g, ctas: rows * g as u64, ws_bytes: rows * (16384 + 8 * ctx), ctr_bytes: rows * 128 })
}

/// The launch of the opt-in multi-CTA sampled-pivot top-K ([`g1250_topk_msamp_plan`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TopkMsampPlan {
    pub kernel: String,
    /// CTAs per row (`ceil(ctx / 32768)`, 1 ..= 64; 1024 threads x 32 columns each)
    pub ctas_per_row: u32,
    /// all CTAs of the launch (`rows x ctas_per_row`; no co-residency requirement)
    pub ctas: u64,
    /// bytes of the workspace `ws` (any contents): per row 256 + 8192 `ctas_per_row` (the survivor counts and the candidate keys / columns of every CTA)
    pub ws_bytes: u64,
    /// bytes of the control counters `ctr` (128 per row; zeroed ONCE at allocation; the last CTA of a row resets its counter; one launch at a time)
    pub ctr_bytes: u64,
}

/// The multi-CTA sampled-pivot top-K `topk_per_row_g1250_{decode,prefill,plain}_f32_k<K>_msamp<G>` (docs/g1250-indexer.md 2.2.7: every CTA of a row finds the same pivot from one shared sample, publishes the
/// survivors of its 32768-column slice, takes ONE atomic ticket; the last CTA selects exactly among the ~1.45 K candidates, no spin, no co-residency). `G = ceil(ctx / 32768)`; `None` for rows of fewer than 65536 columns (the one-CTA forms
/// serve them), for `ctx` past 2^21, K outside 256 ..= 2048, or more than 4096 rows. Silicon-validated (MI450, `R = 64`, `ctx = 131072`, `K = 1024`, cold: gaussian 18.4 us against the vendor's 41.3 (the exact 4-pass form 73.7); `T`: 68 cases, 0 wrong rows;
/// every distribution 18 .. 68 us against the vendor's 41 .. 506; the multi-CTA launch needs `ws` / `ctr` buffers, so [`g1250_topk_plan`] hands them out): [`g1250_topk_plan`] chooses it for K in [`G1250_TOPK_SAMP_K`]; the harness runs it with `--fast-topk`.
pub fn g1250_topk_msamp_plan(rows: u64, ctx: u64, k: u64, mode: &str) -> Option<TopkMsampPlan> {
    let ok = (1..=4096).contains(&rows) && (65536..=(1 << 21)).contains(&ctx) && (256..=2048).contains(&k) && ["decode", "prefill", "plain"].contains(&mode);
    if !ok {
        return None;
    }
    let g = ctx.div_ceil(32768) as u32;
    // (the buffer descriptors of the logits and of the row workspaces address at most 2 GiB)
    if rows * ctx * 4 >= (1 << 31) || rows * (256 + 8192 * g as u64) >= (1 << 31) {
        return None;
    }
    Some(TopkMsampPlan { kernel: format!("topk_per_row_g1250_{mode}_f32_k{k}_msamp{g}"), ctas_per_row: g, ctas: rows * g as u64, ws_bytes: rows * (256 + 8192 * g as u64), ctr_bytes: rows * 128 })
}

/// `argmax_bf16_g1250_v<V>` (V a multiple of 8 in 8 ..= 131072).
pub fn g1250_argmax_kernel(v: u64) -> Option<String> {
    (v % 8 == 0 && (8..=131072).contains(&v)).then(|| format!("argmax_bf16_g1250_v{v}"))
}

/// `rotate_quant_g1250_{mxfp8,mxfp4}_h<H>_d128[_invrope][_s|_nt]` for `t` tokens of `h` heads (1, 16, 32, 64): `_s` (two heads per wave) for every `t` when `h >= 16` (MI450: `T = 4096, H = 64` 26.8 us
/// against 54.7 (`_nt`) and 54.9 (base); `T = 16384` invrope 153 against 292; `T = 128` 1.64 against 1.93; `T = 16` ties), `_nt` (streaming) for `h = 1` and `t >= 16`, else the base kernel (one head per wave); `invrope`: the inverse NeoX RoPE of the rotary half ahead of the rotation. `dtype`: `mxfp8` | `mxfp4` (`fp8` | `fp4`).
/// Packed rows (`t * h / 2`, two heads each) from which the rotate + quantize kernels run 8 row slots per CTA (`_s_r8`).
pub const G1250_ROT_SLOTS_ROWS: u64 = 32768;

pub fn g1250_rotate_quant_kernel(t: u64, h: u64, dtype: &str, invrope: bool) -> Option<String> {
    let d = g1250_mx(dtype)?;
    if t < 1 || ![1u64, 16, 32, 64].contains(&h) {
        return None;
    }
    let sfx = if h >= 16 {
        // `_s_r8` (8 packed-row slots per CTA: 8x fewer CTAs for the same bytes) once the launch rate bounds the kernel: MI450 `T = 4096, H = 64` mxfp8 20.7 us against 25.1 (`_s`, aiter 23.9),
        // mxfp4 20.3 against 24.8 (aiter 20.1); `T <= 128` keeps `_s` (the slots only lengthen a small grid)
        if t * h / 2 >= G1250_ROT_SLOTS_ROWS {
            "_s_r8"
        } else {
            "_s"
        }
    } else if t >= G1250_ROT_LARGE_T {
        "_nt"
    } else {
        ""
    };
    Some(format!("rotate_quant_g1250_{d}_h{h}_d128{}{sfx}", if invrope { "_invrope" } else { "" }))
}


// ------------------------------------------------------------------------------------------------------------------------------ gfx1250 MoE and hyper-connections

/// Tokens of the Small MoE regime (`M <= 16`): the 16-row tile.
pub const G1250_MOE_SMALL_M: u64 = 16;
/// The Small regime's stage 2 adds into `out` with packed-bf16 atomics (the `_atomic` kernels: no combine kernel, `out` zeroed) instead of writing the `[M, K, D]` rows for `moe_gather_reduce`. Measured on MI450
/// (the whole layer, `E = 48`, `K = 6`, `D = 5120`, `I = 2304`): the scatter + combine form is faster, `M = 4` a8w4 113 us against 120 us, a4w4 71 against 78 us; `M = 16` 198 against 214 us, 117 against 130 us
/// (stage 2 alone: 26.2 us scatter against 31.6 us atomic a8w4, 10.8 against 21.2 us a4w4; the combine kernel costs 1.3 us and the atomic form also needs `out` zeroed), so it is off.
pub const G1250_MOE_SMALL_ATOMIC: bool = false;
/// Tokens of the Medium MoE regime (`17 ..= 256`): the 32-row tile; past it the Large regime's 64-row tile.
pub const G1250_MOE_LARGE_M: u64 = 256;

/// The launch regime of a gfx1250 MoE layer by its token count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoeRegime {
    /// `M <= G1250_MOE_SMALL_M`: latency bound: `BM = 16` tiles (one routed slot group per expert), the `[M, K, D]` rows summed by `moe_gather_reduce` (the `global_atomic_pk_add_bf16` stage 2 stays available: `G1250_MOE_SMALL_ATOMIC`)
    Small,
    /// `G1250_MOE_SMALL_M < M <= G1250_MOE_LARGE_M`: `BM = 32`, stage 2 writes the `[M, K, D]` rows and `moe_gather_reduce` sums them
    Medium,
    /// `M > G1250_MOE_LARGE_M`: `BM = 64` (the 1 x 4-wave tiles, FlyDSL's `tile_m`), `moe_gather_reduce` combine
    Large,
}

pub fn g1250_moe_regime(m: u64) -> MoeRegime {
    if m <= G1250_MOE_SMALL_M {
        MoeRegime::Small
    } else if m <= G1250_MOE_LARGE_M {
        MoeRegime::Medium
    } else {
        MoeRegime::Large
    }
}

/// Expert-density-aware MoE regime selector for `EP` decode / speculative `MTP` batches (e.g. `c64, MTP7` under `DP8+EP8`: `m_local = 64`, `topk = 8` -> `512` pairs across `e_local = 32` experts = `16` rows/expert,
/// or global `m = 512` across `e_local = 256` experts = `16` rows/expert, where `BM = 64` wastes `75%` of each tile on padding rows).
pub fn g1250_moe_regime_for_shape(m: u64, e_local: u64, topk: u64) -> MoeRegime {
    if e_local == 0 || topk == 0 {
        return g1250_moe_regime(m);
    }
    let avg_rows = (m as u128 * topk as u128).div_ceil(e_local as u128);
    if m <= G1250_MOE_SMALL_M || avg_rows <= 16 {
        MoeRegime::Small
    } else if m <= G1250_MOE_LARGE_M || avg_rows <= 32 {
        MoeRegime::Medium
    } else {
        MoeRegime::Large
    }
}

/// The kernels of a gfx1250 MoE layer (docs/g1250-moe-mhc.md): route sort, the quantizing scatter, the grouped GEMMs and the combine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct G1250MoePlan {
    pub regime: MoeRegime,
    /// the M tile of the sort and of both grouped GEMMs
    pub bm: u64,
    /// `a8w4` (MXFP8 activations x MXFP4 weights) | `a4w4`
    pub act: &'static str,
    /// the route sort `_x<N>` / `_b<BM>` and the quantizing scatter as two kernels (`sorting`, `quant_scatter`); `fused_sort_qs`: ONE kernel doing both (the default where it exists: [`g1250_moe_sort_qs_kernel`])
    pub sorting: String,
    pub quant_scatter: String,
    pub fused_sort_qs: Option<String>,
    pub stage1: String,
    pub stage2: String,
    /// stage 2 adds into `out` atomically (Small with `G1250_MOE_SMALL_ATOMIC`): no combine kernel
    pub atomic: bool,
    /// the `moe_gather_reduce` kernel (Medium / Large)
    pub gather_reduce: Option<String>,
}

impl G1250MoePlan {
    /// The kernels in launch order.
    pub fn kernels(&self) -> Vec<String> {
        let mut v = match &self.fused_sort_qs {
            Some(f) => vec![f.clone(), self.stage1.clone(), self.stage2.clone()],
            None => vec![self.sorting.clone(), self.quant_scatter.clone(), self.stage1.clone(), self.stage2.clone()],
        };
        v.extend(self.gather_reduce.clone());
        v
    }
}

/// `a8w4` | `a4w4` from an activation dtype spelling (`a8w4`, `mxfp8`, `fp8`, `a4w4`, `mxfp4`, `fp4`).
fn g1250_moe_act(dtype: &str) -> Option<&'static str> {
    match dtype {
        "a8w4" | "mxfp8" | "fp8" => Some("a8w4"),
        "a4w4" | "mxfp4" | "fp4" => Some("a4w4"),
        _ => None,
    }
}

/// The option suffixes of the default grouped kernels per regime and activation dtype (`(stage 1, stage 2, quantizing scatter)`; docs/g1250-moe-mhc.md section 8.10: every default reads the PRE-SHUFFLED weights `_bps` -
/// stage 1's gate / up rows block-interleaved (`gu_interleave`) - and the dense `_opt` pipeline; MI450 silicon, `E_local` 48, `D` 5120, `I` 2304, cold us):
/// * Small (`BM` 16): `_bps_opt_r3` (a4w4: 24.1 + 8.1 us stage 1 + 2, was 27.0 + 10.9; a8w4 `_k2_bps_opt_r3`: 24.2 + 8.1, was 59.7 + 26.0); the A scale rows are below the 32-row chunk of the shuffled layout: natural scales; the quantizing scatter shares a row over 4 waves (`_np_w4`: 2.5 -> 1.6 us at `M` 4).
/// * Medium (`BM` 32): `_bps_ssh_opt_r3` / `_bps_ssh_opt_w14_r3` (a4w4 `M` 128: 40.5 + 24.8 us, was 87.9 + 41.4 (`BM` 64); a8w4 43.0 + 27.4, was 176.8 + 76.4): K-shuffled scales (`_ssh`: `MxFp4K128`, one atom per 128-K slot), stage 2 on the
///   1 x 4-wave tile (`_w14`).
/// * Large (`BM` 64): `_bps_ssh_opt_w14_r3` / `_bps_ssh_opt_w14_r3_n256_nt` (stage 2: 256 output columns per CTA, FlyDSL's `tile_m` 64 x `tile_n` 256 on 1 x 4 waves, 3 buffers, `tile_k` 128; `_nt`: the scattered rows are stored
///   non-temporally): a4w4 271.6 + 187.8 us (was 395 + 267 at `BM` 128), a8w4 318 + 212 us (was 847 + 412).
/// `_k2` (256-K slots = 128-byte rows instead of 64-byte `MxFp8Fp4` rows: a8w4 stage 1 at `BM` 128 847 -> 420 us) is the a8w4 Small form; it needs `I % 256 == 0` (stage 2 of other widths: the 128-K slot `_bps_opt_r3`).
pub fn g1250_moe_opts(regime: MoeRegime, act: &str, inter: u64) -> (String, String, &'static str) {
    g1250_moe_opts_ex(regime, act, 5120, inter, 64)
}

/// [`g1250_moe_opts`] parameterized by hidden size `d` and M-tile `bm` (`128` for dense `a4w4` Large routing `m * k >= 256 * e`, `64` otherwise):
/// * Small (`BM = 16`): `[_k2]_bps_opt_r3` (`44.1 / 44.5 us`, `1.03x-1.06x` vs `aiter`/`FlyDSL`);
/// * Medium (`BM = 32`): `_bps_ssh_[f4_]opt_w14_r3_xr_a14` / `_bps_ssh_[f4_]opt_w14_r3_n256_nt_xr_a14` (`73.3 / 77.9 us`, `1.06x-1.08x` vs `aiter`/`FlyDSL`);
/// * Large (`BM = 128` for `a4w4` with `>= 256` routes/expert): `_bps_ssh_rs_f4_opt_w4_r3_xr_a14` / `_bps_ssh_rs_f4_opt_w4_r3_n256_nt_xr_a14` (`393-408 us` cold, `4.80-4.98 PFLOPS`, `1.01x-1.04x` vs `aiter`/`FlyDSL`);
/// * Large (`BM = 64`): `RegStaged` `_rs` + `_n256` stage 1 (`inter % 256 == 0`) + `_n512` stage 2 (`d % 512 == 0`) (`a8w4`: `513-520 us` cold, `loop = 494.8 us`).
pub fn g1250_moe_opts_ex(regime: MoeRegime, act: &str, d: u64, inter: u64, bm: u64) -> (String, String, &'static str) {
    let k2 = |a: &str| if a == "a8w4" && inter % 256 == 0 { "_k2" } else { "" };
    let f4 = if act == "a4w4" { "_f4" } else { "" };
    match regime {
        MoeRegime::Small => (format!("{}_bps_opt_r3", if act == "a8w4" { "_k2" } else { "" }), format!("{}_bps_opt_r3", k2(act)), "_np_w4"),
        MoeRegime::Medium => (format!("_bps_ssh{f4}_opt_w14_r3_xr_a14"), format!("_bps_ssh{f4}_opt_w14_r3_n256_nt_xr_a14"), "_ssh_np"),
        MoeRegime::Large if bm == 128 => (
            format!("_bps_ssh_rs{f4}_opt_w4_r3_xr_a14"),
            format!("_bps_ssh_rs{f4}_opt_w4_r3_n256_nt_xr_a14"),
            "_ssh_np",
        ),
        MoeRegime::Large => {
            let s1 = if inter % 256 == 0 {
                format!("_bps_ssh_rs{f4}_opt_w14_r3_n256_xr_a14")
            } else {
                format!("_bps_ssh_rs{f4}_opt_w14_r3_xr_a14")
            };
            let s2_n = if d % 512 == 0 { "_n512" } else { "_n256" };
            let s2 = format!("_bps_ssh_rs{f4}_opt_w14_r3{s2_n}_nt_xr_a14");
            (s1, s2, "_ssh_np")
        }
    }
}

/// The MoE plan of `m` tokens routed to `k` of `e` experts, hidden size `d`, expert width `inter`, activation dtype `act_dtype`; `shared` adds the shared expert's output to the combine
/// (`moe_gather_reduce_..._shared`; the atomic Small form, off by default, adds it into `out` beforehand: no `_shared` form there). None: a shape outside the kernels (`e` 8 ..= 512,
/// `k` 1 ..= min(16, e), `d % 256 == 0`, `inter % 128 == 0`, `inter % 256 == 0` for `a4w4`).
pub fn g1250_moe_plan_ex(m: u64, e: u64, k: u64, d: u64, inter: u64, act_dtype: &str, shared: bool) -> Option<G1250MoePlan> {
    let act = g1250_moe_act(act_dtype)?;
    let ok = m >= 1 && (8..=512).contains(&e) && (1..=16).contains(&k) && k <= e && d % 256 == 0 && (256..=32768).contains(&d) && inter % 128 == 0 && (128..=32768).contains(&inter) && (act == "a8w4" || inter % 256 == 0);
    if !ok {
        return None;
    }
    let regime = g1250_moe_regime(m);
    let bm = match (regime, act) {
        (MoeRegime::Small, _) => 16,
        (MoeRegime::Medium, _) => 32,
        (MoeRegime::Large, "a4w4") if m * k >= 256 * e => 128,
        (MoeRegime::Large, _) => 64,
    };
    let (sx1, sx2, ssx) = g1250_moe_opts_ex(regime, act, d, inter, bm);
    let atomic = regime == MoeRegime::Small && G1250_MOE_SMALL_ATOMIC;
    let (mx, q) = if act == "a8w4" { ("mxfp8", "fp8") } else { ("mxfp4", "fp4") };
    let gather_reduce = (!atomic).then(|| format!("moe_gather_reduce_g1250_k{k}_d{d}{}", if shared { "_shared" } else { "" }));
    Some(G1250MoePlan {
        regime,
        bm,
        act,
        sorting: match g1250_moe_sort_x_ctas(m, e, k, bm) {
            Some(n) => format!("moe_sorting_g1250_e{e}_k{k}_m{bm}_x{n}"),
            None => format!("moe_sorting_g1250_e{e}_k{k}_b{bm}"),
        },
        quant_scatter: format!("moe_quant_scatter_g1250_{mx}_k{k}_d{d}{ssx}"),
        fused_sort_qs: g1250_moe_sort_qs_kernel(m, e, k, bm, mx, d, ssx.contains("_ssh")),
        stage1: format!("grouped_moe_stage1_g1250_{act}_bm{bm}_d{d}_i{inter}_q{q}{sx1}"),
        stage2: format!("grouped_moe_stage2_g1250_{act}_bm{bm}_i{inter}_d{d}{}{sx2}", if atomic { "_atomic" } else { "" }),
        atomic,
        gather_reduce,
    })
}

/// `g1250_moe_plan_ex` without the shared expert.
pub fn g1250_moe_plan(m: u64, e: u64, k: u64, d: u64, inter: u64, act_dtype: &str) -> Option<G1250MoePlan> {
    g1250_moe_plan_ex(m, e, k, d, inter, act_dtype, false)
}

/// The expert gate kernel: `score` `sqrtsoftplus` (`moe_fused_gate_g1250_sqrtsoftplus_e<E>_k<K>[_dualbias]`: `e` in {128, 256, 384, 512}, `k` 1 ..= 8) or `sigmoid`
/// (`moe_fused_gate_g1250_sigmoid_e<E>_g<G>_tg<TG>_k<K>`: `groups` 8 | 16, `topk_groups` 1 ..= groups; `dual_bias` unused).
pub fn g1250_moe_gate_kernel(score: &str, e: u64, k: u64, groups: u64, topk_groups: u64, dual_bias: bool) -> Option<String> {
    match score {
        "sqrtsoftplus" => (e % 128 == 0 && (128..=512).contains(&e) && (1..=8).contains(&k)).then(|| format!("moe_fused_gate_g1250_sqrtsoftplus_e{e}_k{k}{}", if dual_bias { "_dualbias" } else { "" })),
        "sigmoid" => {
            let vpt = if groups > 0 { e / groups } else { 0 };
            ([8u64, 16].contains(&groups) && e % groups == 0 && [8, 16, 24, 32].contains(&vpt) && (1..=groups).contains(&topk_groups) && (1..=8).contains(&k) && k <= topk_groups * vpt)
                .then(|| format!("moe_fused_gate_g1250_sigmoid_e{e}_g{groups}_tg{topk_groups}_k{k}"))
        }
        _ => None,
    }
}

/// Largest token count for which the grouped DSv3 gate (`E` 256, 8 groups, `TG` 4, `K` 8, sigmoid) is the 1-wave-per-row kernel (`moe_fused_gate_g1250_e256_g8_k8_1w_sigmoid_r4`: 4 rows per CTA, a
/// row per wave). Measured on MI450 against aiter's `moe_fused_gate` (cold, us; ours / aiter): `M` = 4: 2.0 / 2.2, 128: 2.4 / 2.5, 256: 2.1 / 2.6, 512: 2.2 / 2.8; from `M` = 1024 its per-row work (about 1100
/// VALU instructions per row) crosses the launch floor (3.2 / 2.8 at 1024, 4.2 / 3.0 at 2048) and the 4-rows-per-wave kernel takes over.
pub const G1250_GATE_1W_MAX_M: u64 = 512;

/// [`g1250_moe_gate_kernel`] for a launch of `m` token rows: the grouped sigmoid gate of DSv3 (`E` 256, 8 groups, `TG` 4, `K` 8) picks the silicon-proven fast forms of docs/g1250-moe-mhc.md section 8.7 -
/// the 1-wave-per-row `moe_fused_gate_g1250_e256_g8_k8_1w_sigmoid_r4` up to [`G1250_GATE_1W_MAX_M`] rows, above it the 4-rows-per-wave `moe_fused_gate_g1250_e256_g8_k8_4r_sigmoid_w4` (8 lanes per row, one group of
/// 32 experts per lane, 4 waves per CTA; its selection keys keep a relative score resolution of 2^-15); every other gate is the shape-independent kernel.
pub fn g1250_moe_gate_kernel_m(m: u64, score: &str, e: u64, k: u64, groups: u64, topk_groups: u64, dual_bias: bool) -> Option<String> {
    if score == "sigmoid" && (e, k, groups, topk_groups) == (256, 8, 8, 4) && !dual_bias {
        return Some(if m <= G1250_GATE_1W_MAX_M { "moe_fused_gate_g1250_e256_g8_k8_1w_sigmoid_r4" } else { "moe_fused_gate_g1250_e256_g8_k8_4r_sigmoid_w4" }.to_string());
    }
    g1250_moe_gate_kernel(score, e, k, groups, topk_groups, dual_bias)
}

/// The launch of the opt-in 1-wave-per-row grouped gate ([`g1250_moe_gate_fast_plan`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MoeGateFastPlan {
    pub kernel: String,
    /// token rows per CTA (1 wave32 per row): 1 | 2 | 4 | 8
    pub rows_per_cta: u32,
    /// threads of a CTA (`32 rows_per_cta`)
    pub threads: u32,
    /// CTAs: `ceil(m / rows_per_cta)`
    pub ctas: u64,
}

/// The OPT-IN 1-wave-per-row grouped expert gate `moe_fused_gate_g1250_e256_g8_k8_1w[_sigmoid][_r8]` (4 lanes = one DPP quad per expert group, 8 experts per lane, no LDS, no barrier;
/// `score` `sigmoid` | `sqrtsoftplus`, `e` 256, `groups` 8, `topk_groups` 4, `k` 8, `rows_per_cta` 1 | 2 | 4 | 8). Silicon-measured (docs/g1250-moe-mhc.md section 8.7): the sigmoid form with `rows_per_cta` 4 is what
/// [`g1250_moe_gate_kernel_m`] dispatches up to [`G1250_GATE_1W_MAX_M`] rows; this plan names the other forms (the harness runs them with `--fast-gate`).
pub fn g1250_moe_gate_fast_plan(m: u64, score: &str, e: u64, k: u64, groups: u64, topk_groups: u64, rows_per_cta: u32) -> Option<MoeGateFastPlan> {
    let sfx = match score {
        "sigmoid" => "_sigmoid",
        "sqrtsoftplus" => "",
        _ => return None,
    };
    let ok = m >= 1 && e == 256 && k == 8 && groups == 8 && topk_groups == 4 && [1u32, 2, 4, 8].contains(&rows_per_cta);
    ok.then(|| MoeGateFastPlan {
        kernel: format!("moe_fused_gate_g1250_e256_g8_k8_1w{sfx}{}", if rows_per_cta == 1 { String::new() } else { format!("_r{rows_per_cta}") }),
        rows_per_cta,
        threads: 32 * rows_per_cta,
        ctas: m.div_ceil(rows_per_cta as u64),
    })
}

/// The CTA count `N` of the DEFAULT route sort `moe_sorting_g1250_e<E>_k<K>_m<BM>_x<N>` (the single-launch, no-exchange multi-CTA sort: every CTA counts every pair, the CTAs split the scatter and the padding
/// writes; no spin, no fence): the largest power of two <= `work / 256` with `work = m K + e BM`, in 2 ..= 256. `None` for `work < 512` (tiny shapes keep the one-CTA `_b<BM>` sort; `E` 48, `K` 6: `M` 4 (`BM` 16) 4.6 us against the one-CTA sort's 5.8, `M` 128 (`BM` 32) 4.8 against 6.0). MI450, E = 384, K = 6:
/// `M = 4` (`BM` 16, `N` 16) 4.80 us against the one-CTA sort's 7.19 and aiter's 8.61; `M = 128` (`BM` 64, `N` 64) 5.15 against 10.79 / 6.03; `M = 4096` (`BM` 128, `N` 256) 11.73 against 46.5 / 16.09.
pub fn g1250_moe_sort_x_ctas(m: u64, e: u64, k: u64, bm: u64) -> Option<u32> {
    if m == 0 || !(8..=512).contains(&e) || !(1..=16).contains(&k) || ![16u64, 32, 64, 128].contains(&bm) {
        return None;
    }
    let work = m.saturating_mul(k).saturating_add(e.saturating_mul(bm));
    (work >= 512).then(|| (1u64 << (63 - (work / 256).leading_zeros())).clamp(2, 256) as u32)
}

/// CTAs of the fused route sort + quantizing scatter `moe_sort_quant_scatter_g1250_*` ([`g1250_moe_sort_qs_kernel`]): every CTA counts every pair (the sort's time does not depend on the CTA count: 4.4 .. 4.6 us at `N` 8 .. 256) and quantizes its own slice of the pairs
/// (`M K / 256` rows of `D` elements).
pub const G1250_MOE_SQS_CTAS: u32 = 256;

/// The fused route sort + quantizing scatter `moe_sort_quant_scatter_g1250_e<E>_k<K>_m<BM>_x256_{mxfp8,mxfp4}_d<D>[_ssh]_w<W>` (docs/g1250-moe-mhc.md 8.11): the `_x<N>` sort whose CTAs, after the scatter of their slice of the pairs, quantize the activation row of each of their pairs into its
/// slot of `sorted_x` / `sorted_scale` (the rows of the first round are loaded ahead of the counting), i.e. the `moe_sorting_g1250_*_x<N>` + `moe_quant_scatter_g1250_*_np[_ssh]` pair of one launch, bit-identical quantized rows (padding slots are not written). `W` = waves per row (4 up to
/// `D` 8192, 8 up to 16384: the CTA of 32 waves keeps its 128 VGPRs). MI450 (E 48, K 6, D 5120, cold, whole layer, a4w4): `S` (M 4) 44.0 -> 42.0 us (1.03x -> 1.09x of aiter's fused MoE), `M` (M 128) 82.7 -> 81.0 us (same run: aiter 78.5; a8w4 85.9 -> 84.3), `L` (M 4096, a8w4) 611 -> 606 us.
/// `None` where the route sort is the one-CTA `_b<BM>` form (tiny work), for `M K > 1024 256` (the CTA keeps the slots of its pairs in LDS) and `D > 16384`.
pub fn g1250_moe_sort_qs_kernel(m: u64, e: u64, k: u64, bm: u64, mx: &str, d: u64, ssh: bool) -> Option<String> {
    if !matches!(mx, "mxfp8" | "mxfp4") || d < 256 || d % 256 != 0 {
        return None;
    }
    g1250_moe_sort_x_ctas(m, e, k, bm)?;
    let w = if d <= 8192 {
        if m > G1250_MOE_LARGE_M { 2 } else { 4 }
    } else if d <= 16384 {
        8
    } else {
        return None;
    };
    let qrow = (if mx == "mxfp4" { d / 2 } else { d }).max(d / 32).max(4);
    let mmax_for = |rb: u64| ((i32::MAX as u64) / rb.max(1)).min(1 << 24);
    let x_cap = mmax_for(2 * d);
    let row_cap = mmax_for(qrow);
    let pad = e.saturating_mul(bm).saturating_sub(k).saturating_add(if ssh { 31 } else { 0 });
    let m_hi = (1024 * G1250_MOE_SQS_CTAS as u64 / k).min(x_cap).min(row_cap.saturating_sub(pad) / k).min(1 << 22);
    (m >= 1 && row_cap >= pad.saturating_add(k) && m <= m_hi)
        .then(|| format!("moe_sort_quant_scatter_g1250_e{e}_k{k}_m{bm}_x{G1250_MOE_SQS_CTAS}_{mx}_d{d}{}_w{w}", if ssh { "_ssh" } else { "" }))
}

/// The launch of the opt-in multi-CTA route sort ([`g1250_moe_sort_mcta_plan`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MoeSortMctaPlan {
    pub kernel: String,
    /// CTAs (a power of two; all must be resident at once: `<= G1250_MHC_WMMA_WGPS`)
    pub ctas: u32,
    /// bytes of the u32 count workspace `ws [ctas, e]` (any contents)
    pub ws_bytes: u64,
    /// bytes of the u32 arrival counter `ctr` (zeroed ONCE at allocation, never reset by the kernel; one launch at a time)
    pub ctr_bytes: u64,
}

/// The OPT-IN single-launch multi-CTA route sort `moe_sorting_g1250_e<E>_k<K>_m<BM>_mcta<N>` (same outputs and ABI as `moe_sorting_g1250_e<E>_k<K>_b<BM>` + the `ws` / `ctr` pointers): `N` = the largest power
/// of two <= `work / 1024` with `work = m K + e BM`, at most 64. `None` for `work < 8192` (the Small regime keeps the one-CTA sort, 6.96 us on silicon) and for shapes outside the kernel (`e` 8 ..= 512, `k` 1 ..= 16,
/// `BM` in 16 / 32 / 64 / 128). Silicon-measured and NOT chosen by [`g1250_moe_plan_ex`] (M 12.3 us, L 22.3 us: its rendezvous costs a device-scope release / acquire and needs co-residency):
/// the exchange-free `_x<N>` sort of [`g1250_moe_sort_x_ctas`] is the default (the harness runs this one with `--mcta-sort`).
pub fn g1250_moe_sort_mcta_plan(m: u64, e: u64, k: u64, bm: u64) -> Option<MoeSortMctaPlan> {
    let ok = m >= 1 && (8..=512).contains(&e) && (1..=16).contains(&k) && [16u64, 32, 64, 128].contains(&bm);
    let work = m * k + e * bm;
    if !ok || work < 8192 {
        return None;
    }
    let n = (1u64 << (63 - (work / 1024).leading_zeros())).min(64) as u32;
    (n as u64 <= G1250_MHC_WMMA_WGPS).then(|| MoeSortMctaPlan { kernel: format!("moe_sorting_g1250_e{e}_k{k}_m{bm}_mcta{n}"), ctas: n, ws_bytes: 4 * n as u64 * e, ctr_bytes: 128 })
}

/// The hyper-connection residual seam kernel of `t` tokens (`hc` = 4 streams of `d`, `d % 256 == 0`): `hc_sinkhorn_mix_g1250_hc4_d<D>` with the optional fused RMSNorm + MXFP8 quantization
/// (`_rmsnorm_mxfp8`, `_preshuf`: the pre-shuffled scale layout). One CTA of 8 wave32 per token whatever `t` (the grid is `t`): every regime shares the kernel; the regimes differ in how many CTAs
/// the launch fills (Small `t < CUs`: the latency of one token, Large: a CTA stream).
pub fn g1250_mhc_kernel(t: u64, hc: u64, d: u64, fuse_rmsnorm_mxfp8: bool, preshuf: bool) -> Option<String> {
    let ok = t >= 1 && hc == 4 && d % 256 == 0 && (256..=16384).contains(&d) && (fuse_rmsnorm_mxfp8 || !preshuf);
    ok.then(|| format!("hc_sinkhorn_mix_g1250_hc4_d{d}{}{}", if fuse_rmsnorm_mxfp8 { "_rmsnorm_mxfp8" } else { "" }, if preshuf { "_preshuf" } else { "" }))
}

/// Largest token count of the split hyper-connection form: from about 100 tokens the `T * 2 MB` of `hc_fn` L2 traffic of the projection (one pass per token whatever the form) is the bound and the
/// second launch only adds its latency (measured on MI450: `T` = 64 split 16.0 us vs one kernel 19.8; `T` = 128 split 21.7 vs 19.9).
pub const G1250_MHC_SPLIT_MAX_T: u64 = 64;

/// The kernels of one hyper-connection seam launch ([`g1250_mhc_plan`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MhcPlan {
    /// in launch order: `[hc_sinkhorn_mix_..]`, or the split form `[hc_sinkhorn_dot_part_.., hc_sinkhorn_apply_..]`
    pub kernels: Vec<String>,
    /// column slices (CTAs per token) of the split projection; 1 for the single kernel
    pub splits: u32,
    /// bytes of the partial-sum workspace `ws [T, S, 25]` f32 (0 for the single kernel)
    pub ws_bytes: u64,
}

/// The hyper-connection seam of `t` tokens: the one kernel of [`g1250_mhc_kernel`] for `t > G1250_MHC_SPLIT_MAX_T`; for fewer tokens the split form (`hc_sinkhorn_dot_part_g1250_hc4_d<D>` on
/// `(ceil(D / 512), t)` CTAs reduces the slices of the projection into a `t * S * 100` byte workspace, `hc_sinkhorn_apply_g1250_hc4_d<D>[_rmsnorm_mxfp8[_preshuf]]` adds them and applies the
/// Sinkhorn mix): a CTA per token reads the 2 MB `hc_fn` alone, which leaves 254 of 256 WGPs idle at `t = 2`.
pub fn g1250_mhc_plan(t: u64, hc: u64, d: u64, fuse_rmsnorm_mxfp8: bool, preshuf: bool) -> Option<MhcPlan> {
    let full = g1250_mhc_kernel(t, hc, d, fuse_rmsnorm_mxfp8, preshuf)?;
    if t > G1250_MHC_SPLIT_MAX_T {
        return Some(MhcPlan { kernels: vec![full], splits: 1, ws_bytes: 0 });
    }
    let splits = d.div_ceil(512);
    let apply = format!("hc_sinkhorn_apply_g1250_hc4_d{d}{}{}", if fuse_rmsnorm_mxfp8 { "_rmsnorm_mxfp8" } else { "" }, if preshuf { "_preshuf" } else { "" });
    Some(MhcPlan { kernels: vec![format!("hc_sinkhorn_dot_part_g1250_hc4_d{d}"), apply], splits: splits as u32, ws_bytes: t * splits * 100 })
}

/// WGPs of one MI450: every CTA of a token tile of the single-launch WMMA hyper-connection form must be resident at once (`tiles x split <= WGPs`, one CTA per WGP).
pub const G1250_MHC_WMMA_WGPS: u64 = 256;

/// The column split of the WMMA hyper-connection form (`hc_sinkhorn_wmma_g1250_hc4_d<D>_s<SPLIT>`): the largest of 1, 2, 4, 8, 16, 32 that divides `d / 32` with `ceil(t / 16) x split <= WGPs`
/// (`t` = 2 and 128: 32; 4096: 1, one CTA per 16-token tile and ZERO cross-CTA traffic). The `hc_fn` operand is the prepacked bf16 hi / lo `fnp` (`docs/g1250-moe-mhc.md` section 4.3).
pub fn g1250_mhc_wmma_split(t: u64, d: u64) -> u32 {
    let tiles = t.div_ceil(16).max(1);
    let mut s = 1u32;
    while s < 32 && tiles * (s as u64) * 2 <= G1250_MHC_WMMA_WGPS && d % (32 * s as u64 * 2) == 0 {
        s *= 2;
    }
    s
}

/// The single-launch WMMA hyper-connection kernel of `t` tokens: `hc_sinkhorn_wmma_g1250_hc4_d<D>[_s<SPLIT>][_rmsnorm_mxfp8[_preshuf]]` (`hc` = 4, `d % 256 == 0`), BM = 16 tokens per CTA. NOT yet the
/// dispatched form ([`g1250_mhc_plan`] stays on the hardware-proven kernels until the WMMA numbers are measured; the benchmark harness runs it with `--wmma`).
pub fn g1250_mhc_wmma_kernel(t: u64, hc: u64, d: u64, fuse_rmsnorm_mxfp8: bool, preshuf: bool) -> Option<String> {
    let ok = t >= 1 && hc == 4 && d % 256 == 0 && (256..=16384).contains(&d) && (fuse_rmsnorm_mxfp8 || !preshuf);
    if !ok {
        return None;
    }
    let split = g1250_mhc_wmma_split(t, d);
    Some(format!("hc_sinkhorn_wmma_g1250_hc4_d{d}{}{}{}", if split > 1 { format!("_s{split}") } else { String::new() }, if fuse_rmsnorm_mxfp8 { "_rmsnorm_mxfp8" } else { "" }, if preshuf { "_preshuf" } else { "" }))
}

/// The launch of one WMMA hyper-connection seam ([`g1250_mhc_wmma_plan`]): one kernel, plus the split form's plan-owned workspaces.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MhcWmmaPlan {
    pub kernel: String,
    /// column splits (CTAs per 16-token tile); the grid is `ceil(t / 16) x splits`
    pub splits: u32,
    /// 16-token tiles
    pub tiles: u64,
    /// bytes of the f32 partial workspace `[tiles, splits, 16 x 32 + 16]` (0 for `splits` = 1)
    pub ws_bytes: u64,
    /// bytes of the u32 arrival counters `[tiles, 32]`: zeroed ONCE at allocation, never reset by the kernel (0 for `splits` = 1)
    pub ctr_bytes: u64,
}

pub fn g1250_mhc_wmma_plan(t: u64, hc: u64, d: u64, fuse_rmsnorm_mxfp8: bool, preshuf: bool) -> Option<MhcWmmaPlan> {
    let kernel = g1250_mhc_wmma_kernel(t, hc, d, fuse_rmsnorm_mxfp8, preshuf)?;
    let (splits, tiles) = (g1250_mhc_wmma_split(t, d), t.div_ceil(16));
    let split_form = splits > 1;
    Some(MhcWmmaPlan { kernel, splits, tiles, ws_bytes: if split_form { tiles * splits as u64 * (16 * 32 + 16) * 4 } else { 0 }, ctr_bytes: if split_form { tiles * 128 } else { 0 } })
}

/// The delayed hyper-connection seam of `t` tokens (`hc_mega_wmma_g1250_hc4_d<D>[_s<SPLIT>][_rmsnorm_mxfp8[_preshuf]]`, docs/g1250-moe-mhc.md section 4.4): the dataflow of aiter's HIP `mega_mhc` (`post_mix`, `comb_mix`,
/// `pre_mix` are inputs; ONE pass over `h_in`, ONE cross-CTA exchange). The split rule is the WMMA form's; the LDS budget (the staged collapse `16 (2 D / split + 16)` bytes next to the 8 waves' input slots) rules out
/// `split = 1` above `D = 5568`: `None` there. Opt-in (the benchmark harness runs it with `--mega`): the hardware numbers of section 8.8 are below the vendor kernel.
pub fn g1250_mhc_mega_kernel(t: u64, hc: u64, d: u64, fuse_rmsnorm_mxfp8: bool, preshuf: bool) -> Option<String> {
    let ok = t >= 1 && hc == 4 && d % 256 == 0 && (256..=16384).contains(&d) && (fuse_rmsnorm_mxfp8 || !preshuf) && (!fuse_rmsnorm_mxfp8 || d % 128 == 0);
    if !ok {
        return None;
    }
    let split = g1250_mhc_wmma_split(t, d) as u64;
    // LDS bytes of the kernel: 8 x (2 x 6400 input slot + 5120 operand slot) + 16 (2 D / split + 16) staged collapse + the 4 KB totals (+ 2 KB partials in the split form)
    let lds = 8 * (2 * 6400 + 5120) + 16 * (2 * d / split + 16) + 4096 + if split > 1 { 2048 } else { 0 };
    let iters = (d / split / 32).div_ceil(8);
    if lds > 326_000 || (iters > 2 && iters % 2 != 0) {
        return None;
    }
    Some(format!("hc_mega_wmma_g1250_hc4_d{d}{}{}{}", if split > 1 { format!("_s{split}") } else { String::new() }, if fuse_rmsnorm_mxfp8 { "_rmsnorm_mxfp8" } else { "" }, if preshuf { "_preshuf" } else { "" }))
}

/// The delayed seam with the OPT-IN refinements (verifier + Lean 4 + the lane / ring model `tools/mi450/g1250_mhc_wmma.py`; silicon-validated, docs/g1250-moe-mhc.md 8.8.1 / 8.12: `_v256` slower at `L`, the refined 32-way split forms 1.15x .. 1.2x faster than the shipped ones, `M` at the vendor's time, `S` / `L` below it, so [`g1250_mhc_mega_kernel`] is unchanged): `v256` selects the
/// low-register form (`_v256`, `MegaCfg::lo`: at most 256 VGPRs and no VGPR bank switch where the shipped form takes 336 .. 400), and `D = 7168` at `split = 1` (L) is a kernel: with the two input slots per wave the 229 KB staged collapse
/// overflows the LDS, so the wave keeps ONE input slot (`MegaCfg::ring_slots`, 325,888 B of LDS). Same launch as [`g1250_mhc_mega_plan`] (split rule, grid, workspaces).
pub fn g1250_mhc_mega_kernel_opt(t: u64, hc: u64, d: u64, fuse_rmsnorm_mxfp8: bool, preshuf: bool, v256: bool) -> Option<String> {
    let ok = t >= 1 && hc == 4 && d % 256 == 0 && (256..=16384).contains(&d) && (fuse_rmsnorm_mxfp8 || !preshuf) && (!fuse_rmsnorm_mxfp8 || d % 128 == 0);
    if !ok {
        return None;
    }
    let split = g1250_mhc_wmma_split(t, d) as u64;
    let lds_with = |slots: u64| 8 * (slots * 6400 + 5120) + 16 * (2 * d / split + 16) + 4096 + if split > 1 { 2048 } else { 0 };
    let lds = if lds_with(2) <= 326_000 { lds_with(2) } else { lds_with(1) };
    let iters = (d / split / 32).div_ceil(8);
    if lds > 326_000 || (iters > 2 && iters % 2 != 0) {
        return None;
    }
    // the 32-way split forms (S / M, the launches that exchange partials through `ws`) take the refined suffixes on top of `_v256`: `_xr8` (the XCD-local raster: all 32 splits of a token tile on ONE
    // XCD) and `_m2_xb_sr` (relaxed scheduling mode 2, `sched_xdl_nostall`, `reorder,ldshoist,limit=256`); `S` `T = 2` cold 8.2 -> 6.9 us, `M` `T = 128` 9.6 -> 8.3 .. 8.5 us (vendor 5.7 / 8.2), the
    // single-CTA `L` form gains nothing from them
    let refined = if v256 && split == 32 { "_xr8_v256_m2_xb_sr" } else if v256 { "_v256" } else { "" };
    Some(format!("hc_mega_wmma_g1250_hc4_d{d}{}{}{}{}", if split > 1 { format!("_s{split}") } else { String::new() }, if fuse_rmsnorm_mxfp8 { "_rmsnorm_mxfp8" } else { "" }, if preshuf { "_preshuf" } else { "" }, refined))
}

/// The launch of the opt-in delayed seam ([`g1250_mhc_mega_kernel_opt`]).
pub fn g1250_mhc_mega_plan_opt(t: u64, hc: u64, d: u64, fuse_rmsnorm_mxfp8: bool, preshuf: bool, v256: bool) -> Option<MhcMegaPlan> {
    let kernel = g1250_mhc_mega_kernel_opt(t, hc, d, fuse_rmsnorm_mxfp8, preshuf, v256)?;
    let (splits, tiles) = (g1250_mhc_wmma_split(t, d), t.div_ceil(16));
    let split_form = splits > 1;
    Some(MhcMegaPlan { kernel, splits, tiles, rows: tiles * 16, ws_bytes: if split_form { tiles * splits as u64 * (16 * 32 + 16) * 4 } else { 0 }, ctr_bytes: if split_form { tiles * 128 } else { 0 } })
}

/// The launch of one delayed seam ([`g1250_mhc_mega_plan`]): one kernel; every tensor has `rows = 16 x tiles` rows (the tensor data mover reads whole token tiles: the caller pads the token count, the rows past `t`
/// are computed and ignored); grid `(splits, tiles)`; the split form's workspaces are the WMMA form's.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MhcMegaPlan {
    pub kernel: String,
    /// column splits (CTAs per 16-token tile); the grid is `(splits, tiles)`
    pub splits: u32,
    /// 16-token tiles
    pub tiles: u64,
    /// the row count `M` of the kernarg and of every tensor: `16 x tiles`
    pub rows: u64,
    pub ws_bytes: u64,
    pub ctr_bytes: u64,
}

pub fn g1250_mhc_mega_plan(t: u64, hc: u64, d: u64, fuse_rmsnorm_mxfp8: bool, preshuf: bool) -> Option<MhcMegaPlan> {
    let kernel = g1250_mhc_mega_kernel(t, hc, d, fuse_rmsnorm_mxfp8, preshuf)?;
    let (splits, tiles) = (g1250_mhc_wmma_split(t, d), t.div_ceil(16));
    let split_form = splits > 1;
    Some(MhcMegaPlan { kernel, splits, tiles, rows: tiles * 16, ws_bytes: if split_form { tiles * splits as u64 * (16 * 32 + 16) * 4 } else { 0 }, ctr_bytes: if split_form { tiles * 128 } else { 0 } })
}

/// Silicon-verified fast delayed-seam `mega_mhc` launch plan (`1.04x..1.17x` on `S`/`M`, `1.07x..1.11x` on `L` `mxfp8[_preshuf]`, `8.23..8.47 TB/s` cold on MI450):
/// * `S` (`splits > 1, tiles < 8`): `_m2_xb_sr_bf` (guarded partial-tile loads/stores + dead-gate/dead-ws skip);
/// * `M` (`splits == 32, tiles >= 8`): `_xr8_m2_xb_sr_bf` (XCD-local 32-split exchange in L2);
/// * `L` (`splits == 1`): `_m2_xb_sr_nt_k64` (64-col 256-byte streaming + compact pipelined `mega_norm` loop with compact instruction footprint up to `D = 7168`).
pub fn g1250_mhc_mega_fast_plan(t: u64, hc: u64, d: u64, fuse_rmsnorm_mxfp8: bool, preshuf: bool) -> Option<MhcMegaPlan> {
    let ok = t >= 1 && hc == 4 && d % 256 == 0 && (256..=16384).contains(&d) && (fuse_rmsnorm_mxfp8 || !preshuf) && (!fuse_rmsnorm_mxfp8 || d % 128 == 0);
    if !ok {
        return None;
    }
    let mmax = ((i32::MAX as u64) / (8 * d).max(1)).min(1 << 24);
    if t > mmax {
        return None;
    }
    let splits = g1250_mhc_wmma_split(t, d);
    let split = splits as u64;
    let kc: u64 = if split == 1 { 64 } else { 32 };
    if d % (kc * split) != 0 {
        return None;
    }
    let slot_b = 4 * 16 * 2 * (kc + 8);
    let lds = 8 * slot_b + 16 * (2 * d / split + 16) + 4096 + if split > 1 { 2048 } else { 0 };
    if lds > 326_000 {
        return None;
    }
    let tiles = t.div_ceil(16);
    let suf = if split == 1 {
        "_m2_xb_sr_nt_k64"
    } else if splits == 32 && tiles >= 8 {
        "_xr8_m2_xb_sr_bf"
    } else {
        "_m2_xb_sr_bf"
    };
    let kernel = format!(
        "hc_mega_wmma_g1250_hc4_d{d}{}{}{}{suf}",
        if split > 1 { format!("_s{split}") } else { String::new() },
        if fuse_rmsnorm_mxfp8 { "_rmsnorm_mxfp8" } else { "" },
        if preshuf { "_preshuf" } else { "" },
    );
    let split_form = splits > 1;
    // `_bf` / `_k64` forms accept unpadded `rows = t` directly
    Some(MhcMegaPlan {
        kernel,
        splits,
        tiles,
        rows: t,
        ws_bytes: if split_form { tiles * split * (16 * 32 + 16) * 4 } else { 0 },
        ctr_bytes: if split_form { tiles * 128 } else { 0 },
    })
}

#[cfg(test)]
mod g1250_tests {
    use super::*;

    #[test]
    fn the_wmma_mhc_names_and_splits() {
        assert_eq!([2u64, 128, 1024, 4096].map(|t| g1250_mhc_wmma_split(t, 5120)), [32, 32, 4, 1]);
        assert_eq!(g1250_mhc_wmma_split(2, 7168), 32);
        assert_eq!(g1250_mhc_wmma_kernel(128, 4, 7168, true, true).unwrap(), "hc_sinkhorn_wmma_g1250_hc4_d7168_s32_rmsnorm_mxfp8_preshuf");
        assert_eq!(g1250_mhc_wmma_kernel(4096, 4, 5120, false, false).unwrap(), "hc_sinkhorn_wmma_g1250_hc4_d5120");
        let p = g1250_mhc_wmma_plan(128, 4, 5120, false, false).unwrap();
        assert_eq!((p.splits, p.tiles, p.ws_bytes, p.ctr_bytes), (32, 8, 8 * 32 * 2112, 8 * 128));
        let p = g1250_mhc_wmma_plan(4096, 4, 5120, true, false).unwrap();
        assert_eq!((p.splits, p.tiles, p.ws_bytes, p.ctr_bytes), (1, 256, 0, 0));
        assert!(g1250_mhc_wmma_plan(8, 2, 7168, false, false).is_none() && g1250_mhc_wmma_kernel(8, 4, 7168, false, true).is_none());
    }

    #[test]
    fn the_mega_mhc_names_and_plan() {
        assert_eq!(g1250_mhc_mega_kernel(2, 4, 5120, false, false).unwrap(), "hc_mega_wmma_g1250_hc4_d5120_s32");
        assert_eq!(g1250_mhc_mega_kernel(4096, 4, 5120, true, true).unwrap(), "hc_mega_wmma_g1250_hc4_d5120_rmsnorm_mxfp8_preshuf");
        // (D = 7168 at L would need a split-1 collapse of 229 KB next to the input slots: no kernel)
        assert!(g1250_mhc_mega_kernel(4096, 4, 7168, false, false).is_none());
        assert_eq!(g1250_mhc_mega_kernel(128, 4, 7168, true, false).unwrap(), "hc_mega_wmma_g1250_hc4_d7168_s32_rmsnorm_mxfp8");
        let p = g1250_mhc_mega_plan(2, 4, 5120, false, false).unwrap();
        assert_eq!((p.splits, p.tiles, p.rows, p.ws_bytes, p.ctr_bytes), (32, 1, 16, 32 * 2112, 128));
        // the opt-in forms (the dispatched kernel above is unchanged): `_v256` (the 32-way split launches with the XCD-local raster and the mode-2 scheduler options), and D = 7168 at L with one input slot per wave
        assert_eq!(g1250_mhc_mega_kernel_opt(2, 4, 5120, false, false, true).unwrap(), "hc_mega_wmma_g1250_hc4_d5120_s32_xr8_v256_m2_xb_sr");
        assert_eq!(g1250_mhc_mega_kernel_opt(128, 4, 7168, true, true, true).unwrap(), "hc_mega_wmma_g1250_hc4_d7168_s32_rmsnorm_mxfp8_preshuf_xr8_v256_m2_xb_sr");
        assert_eq!(g1250_mhc_mega_kernel_opt(2, 4, 5120, false, false, false).unwrap(), "hc_mega_wmma_g1250_hc4_d5120_s32");
        assert_eq!(g1250_mhc_mega_kernel_opt(4096, 4, 7168, true, true, false).unwrap(), "hc_mega_wmma_g1250_hc4_d7168_rmsnorm_mxfp8_preshuf");
        assert_eq!(g1250_mhc_mega_kernel_opt(4096, 4, 7168, false, false, true).unwrap(), "hc_mega_wmma_g1250_hc4_d7168_v256");
        assert_eq!(g1250_mhc_mega_kernel_opt(128, 4, 7168, true, false, false), g1250_mhc_mega_kernel(128, 4, 7168, true, false));
        assert!(g1250_mhc_mega_kernel(4096, 4, 7168, true, true).is_none() && g1250_mhc_mega_plan_opt(4096, 4, 7168, true, true, true).unwrap().splits == 1);
        assert!(g1250_mhc_mega_plan_opt(8, 2, 7168, false, false, true).is_none() && g1250_mhc_mega_kernel_opt(4096, 4, 16384, false, false, true).is_none());
        assert!(g1250_mhc_mega_plan(8, 2, 7168, false, false).is_none() && g1250_mhc_mega_kernel(8, 4, 7168, false, true).is_none() && g1250_mhc_mega_kernel(8, 4, 5152, true, false).is_none());
        // fast delayed-seam plan: S (`_m2_xb_sr_bf`), M (`_xr8_m2_xb_sr_bf`), L (`_m2_xb_sr_nt_k64`, including D = 7168!)
        let fs = g1250_mhc_mega_fast_plan(2, 4, 5120, true, false).unwrap();
        assert_eq!((fs.kernel.as_str(), fs.splits, fs.rows), ("hc_mega_wmma_g1250_hc4_d5120_s32_rmsnorm_mxfp8_m2_xb_sr_bf", 32, 2));
        let fm = g1250_mhc_mega_fast_plan(128, 4, 7168, true, true).unwrap();
        assert_eq!((fm.kernel.as_str(), fm.splits, fm.rows), ("hc_mega_wmma_g1250_hc4_d7168_s32_rmsnorm_mxfp8_preshuf_xr8_m2_xb_sr_bf", 32, 128));
        let fl = g1250_mhc_mega_fast_plan(4096, 4, 7168, true, true).unwrap();
        assert_eq!((fl.kernel.as_str(), fl.splits, fl.rows, fl.ws_bytes), ("hc_mega_wmma_g1250_hc4_d7168_rmsnorm_mxfp8_preshuf_m2_xb_sr_nt_k64", 1, 4096, 0));
        assert!(g1250_mhc_mega_fast_plan(37_449, 4, 7168, false, false).is_some());
        assert!(g1250_mhc_mega_fast_plan(37_450, 4, 7168, false, false).is_none());
        assert!(g1250_mhc_mega_fast_plan(16, 4, 1_u64 << 61, false, false).is_none());
        let (vp, vr) = g1250_mla_v41_fast_plan(16, 64, 512, true, 16 * 1024, None, 256).unwrap();
        assert_eq!((vp.kernel.as_str(), vp.splits, vr.as_deref()), ("mla_v41_g1250_qh64_a8w4_fast_kvsplit", 8, Some("mla_reduce_g1250_d512_s8_cached")));
        assert!(g1250_mla_v41_fast_plan(500, 64, 512, true, 0, Some(16), 256).is_some());
        assert!(g1250_mla_v41_fast_plan(501, 64, 512, true, 0, Some(16), 256).is_none());
        assert!(g1250_mla_v41_fast_plan(16384, 64, 512, true, 0, Some(1), 256).is_some());
        assert_eq!(g1250_mla_prefill_query_block("mla_prefill_g1250_bf16_m64x4"), 256);
    }

    #[test]
    fn the_mcta_topk_plan_fills_the_wgps() {
        let p = g1250_topk_mcta_plan(16, 16384, 512, "decode").unwrap();
        assert_eq!((p.kernel.as_str(), p.ctas_per_row, p.ctas, p.ws_bytes, p.ctr_bytes), ("topk_per_row_g1250_decode_f32_k512_mcta16", 16, 256, 16 * (16384 + 8 * 16384), 2048));
        let p = g1250_topk_mcta_plan(64, 131072, 1024, "prefill").unwrap();
        assert_eq!((p.kernel.as_str(), p.ctas_per_row, p.ctas), ("topk_per_row_g1250_prefill_f32_k1024_mcta4", 4, 256));
        assert_eq!(g1250_topk_mcta_plan(1, 65536, 2048, "plain").unwrap().ctas_per_row, 64);
        assert_eq!(g1250_topk_mcta_plan(128, 16384, 512, "plain").unwrap().ctas_per_row, 2);
        // S (2048 columns, one row) keeps the register-resident select; too many rows / bad K / bad mode
        assert!(g1250_topk_mcta_plan(1, 2048, 512, "decode").is_none() && g1250_topk_mcta_plan(129, 16384, 512, "decode").is_none());
        assert!(g1250_topk_mcta_plan(16, 16384, 0, "decode").is_none() && g1250_topk_mcta_plan(16, 16384, 512, "batch").is_none());
        assert!(g1250_topk_mcta_plan(128, 1 << 24, 512, "plain").is_none() && g1250_topk_mcta_plan(8, 1 << 24, 512, "plain").is_some());
        // the default plan takes the sampled-pivot select (K 512 / 1024); other K keep the register-resident select
        assert_eq!(g1250_topk_per_row_kernel(16, 16384, 512, "decode").unwrap(), "topk_per_row_g1250_decode_f32_k512_regs32x512");
        assert_eq!(g1250_topk_per_row_kernel(16, 16384, 2048, "decode").unwrap(), "topk_per_row_g1250_decode_f32_k2048_reg16");
    }

    #[test]
    fn the_x_sort_plan_picks_the_cta_count() {
        // E = 384, K = 6 (DSv4): S 16 CTAs, M 64, L 256; tiny shapes keep the one-CTA sort; every dispatched plan names a kernel the registry resolves
        assert_eq!(g1250_moe_sort_x_ctas(4, 384, 6, 16), Some(16));
        assert_eq!(g1250_moe_sort_x_ctas(128, 384, 6, 64), Some(64));
        assert_eq!(g1250_moe_sort_x_ctas(4096, 384, 6, 128), Some(256));
        assert_eq!(g1250_moe_sort_x_ctas(4, 16, 2, 16), None);
        assert_eq!(g1250_moe_plan_ex(128, 384, 6, 7168, 3072, "mxfp4", true).unwrap().sorting, "moe_sorting_g1250_e384_k6_m32_x32");
        assert_eq!(g1250_moe_plan_ex(4, 16, 2, 7168, 3072, "mxfp4", true).unwrap().sorting, "moe_sorting_g1250_e16_k2_b16");
        assert_eq!(g1250_moe_sort_x_ctas(4, 48, 6, 16), Some(2)); // (work 792: the x sort from work 512)
    }

    #[test]
    fn the_mcta_sort_plan_picks_the_cta_count() {
        // S: the one-CTA sort stays; M / L: 16 / 64 CTAs; the DSv4 / DSv3 expert counts
        assert!(g1250_moe_sort_mcta_plan(4, 384, 6, 16).is_none());
        let p = g1250_moe_sort_mcta_plan(128, 384, 6, 64).unwrap();
        assert_eq!((p.kernel.as_str(), p.ctas, p.ws_bytes, p.ctr_bytes), ("moe_sorting_g1250_e384_k6_m64_mcta16", 16, 4 * 16 * 384, 128));
        let p = g1250_moe_sort_mcta_plan(4096, 256, 8, 128).unwrap();
        assert_eq!((p.kernel.as_str(), p.ctas), ("moe_sorting_g1250_e256_k8_m128_mcta64", 64));
        assert!(g1250_moe_sort_mcta_plan(4096, 600, 8, 128).is_none() && g1250_moe_sort_mcta_plan(4096, 256, 8, 48).is_none());
        // the dispatched plan stays the hardware-proven one-CTA sort
        assert_eq!(g1250_moe_plan_ex(4096, 256, 8, 7168, 2048, "a8w4", false).unwrap().sorting, "moe_sorting_g1250_e256_k8_m64_x128");
    }

    #[test]
    fn the_fast_gate_plan_names_and_grids() {
        let p = g1250_moe_gate_fast_plan(4, "sigmoid", 256, 8, 8, 4, 8).unwrap();
        assert_eq!((p.kernel.as_str(), p.threads, p.ctas), ("moe_fused_gate_g1250_e256_g8_k8_1w_sigmoid_r8", 256, 1));
        assert_eq!(g1250_moe_gate_fast_plan(128, "sigmoid", 256, 8, 8, 4, 8).unwrap().ctas, 16);
        assert_eq!(g1250_moe_gate_fast_plan(512, "sqrtsoftplus", 256, 8, 8, 4, 8).unwrap().ctas, 64);
        let p = g1250_moe_gate_fast_plan(4096, "sqrtsoftplus", 256, 8, 8, 4, 1).unwrap();
        assert_eq!((p.kernel.as_str(), p.threads, p.ctas), ("moe_fused_gate_g1250_e256_g8_k8_1w", 32, 4096));
        assert!(g1250_moe_gate_fast_plan(4, "sigmoid", 384, 6, 16, 8, 8).is_none() && g1250_moe_gate_fast_plan(4, "tanh", 256, 8, 8, 4, 8).is_none() && g1250_moe_gate_fast_plan(4, "sigmoid", 256, 8, 8, 4, 16).is_none());
        // the shape-independent gate kernel stays the hardware-proven one; the dispatch picks the silicon-proven fast forms by the row count
        assert_eq!(g1250_moe_gate_kernel_m(4, "sigmoid", 256, 8, 8, 4, false).unwrap(), "moe_fused_gate_g1250_e256_g8_k8_1w_sigmoid_r4");
        assert_eq!(g1250_moe_gate_kernel_m(G1250_GATE_1W_MAX_M, "sigmoid", 256, 8, 8, 4, false).unwrap(), "moe_fused_gate_g1250_e256_g8_k8_1w_sigmoid_r4");
        assert_eq!(g1250_moe_gate_kernel_m(G1250_GATE_1W_MAX_M + 1, "sigmoid", 256, 8, 8, 4, false).unwrap(), "moe_fused_gate_g1250_e256_g8_k8_4r_sigmoid_w4");
        assert_eq!(g1250_moe_gate_kernel_m(4096, "sigmoid", 384, 6, 16, 8, false).unwrap(), "moe_fused_gate_g1250_sigmoid_e384_g16_tg8_k6");
        assert_eq!(g1250_moe_gate_kernel_m(4096, "sqrtsoftplus", 384, 6, 0, 0, true).unwrap(), "moe_fused_gate_g1250_sqrtsoftplus_e384_k6_dualbias");
        assert_eq!(g1250_moe_gate_kernel("sigmoid", 256, 8, 8, 4, false).unwrap(), "moe_fused_gate_g1250_sigmoid_e256_g8_tg4_k8");
    }

    #[test]
    fn the_row_regimes_pick_the_forms() {
        assert_eq!(g1250_row_regime(1), RowRegime::Small);
        assert_eq!(g1250_row_regime(16), RowRegime::Small);
        assert_eq!(g1250_row_regime(17), RowRegime::Medium);
        assert_eq!(g1250_row_regime(512), RowRegime::Medium);
        assert_eq!(g1250_row_regime(513), RowRegime::Large);
        assert_eq!(g1250_rmsnorm_quant_kernel(4, 7168, "mxfp8", false).unwrap(), "rmsnorm_quant_mxfp8_g1250_n7168_w4_pk_one");
        assert_eq!(g1250_rmsnorm_quant_kernel(4, 3072, "mxfp8", false).unwrap(), "rmsnorm_quant_mxfp8_g1250_n3072_w8");
        assert_eq!(g1250_rmsnorm_quant_kernel(1024, 5120, "mxfp8", false).unwrap(), "rmsnorm_quant_mxfp8_g1250_n5120_w4_pk_one");
        assert_eq!(g1250_rmsnorm_quant_kernel(4096, 7168, "mxfp8", false).unwrap(), "rmsnorm_quant_mxfp8_g1250_n7168_w4_r2_pk_one");
        // waves per row by M (measured switch points): 8 up to 256 rows, 4 up to 1024, 2 past it; narrow rows 2 up to 512 then one wave (`_nt` streaming for M % 8 == 0 past the Large threshold)
        assert_eq!(g1250_rmsnorm_quant_kernel(128, 7168, "fp4", true).unwrap(), "rmsnorm_quant_mxfp4_g1250_preshuf_n7168_w4_pk_one");
        assert_eq!(g1250_add_rmsnorm_quant_kernel(4096, 5120, "mxfp8", true).unwrap(), "add_rmsnorm_quant_mxfp8_g1250_preshuf_n5120_w2_pk");
        assert_eq!(g1250_add_rmsnorm_quant_kernel(4, 5120, "mxfp4", false).unwrap(), "add_rmsnorm_quant_mxfp4_g1250_n5120_w4_pk_one");
        assert_eq!(g1250_rmsnorm_quant_kernel(512, 5120, "mxfp4", false).unwrap(), "rmsnorm_quant_mxfp4_g1250_n5120_w4_pk_one");
        assert_eq!(g1250_rmsnorm_quant_kernel(512, 3072, "mxfp4", false).unwrap(), "rmsnorm_quant_mxfp4_g1250_n3072_w2");
        assert_eq!(g1250_rmsnorm_quant_kernel(512, 8192, "mxfp8", false).unwrap(), "rmsnorm_quant_mxfp8_g1250_n8192_w4");
        assert_eq!(g1250_rmsnorm_quant_kernel(4096, 5120, "mxfp8", true).unwrap(), "rmsnorm_quant_mxfp8_g1250_preshuf_n5120_w4_r2_pk_one");
        assert_eq!((g1250_row_waves(128, 5120), g1250_row_waves(129, 5120), g1250_row_waves(1024, 5120), g1250_row_waves(1025, 5120), g1250_row_waves(4, 256)), (8, 4, 4, 2, 1));
        assert_eq!(g1250_dual_rmsnorm_quant_kernel(4, 1280, 512, "mxfp8", false).unwrap(), "dual_rmsnorm_quant_mxfp8_g1250_q1280_kv512_w4_pk_one");
        assert_eq!(g1250_dual_rmsnorm_quant_kernel(4096, 1280, 512, "mxfp8", false).unwrap(), "dual_rmsnorm_quant_mxfp8_g1250_q1280_kv512_pk");
        assert_eq!(g1250_dual_rmsnorm_quant_kernel(4097, 1280, 512, "mxfp8", false).unwrap(), "dual_rmsnorm_quant_mxfp8_g1250_q1280_kv512_pk");
        assert_eq!(g1250_dual_rmsnorm_quant_kernel(4096, 1280, 512, "mxfp8", true).unwrap(), "dual_rmsnorm_quant_mxfp8_g1250_preshuf_q1280_kv512_nt");
        // SwiGLU: the one-step-per-wave tile at every M
        assert_eq!(g1250_swiglu_quant_kernel(2, 2304, "mxfp8", false).unwrap(), "swiglu_limit_quant_mxfp8_g1250_d2304_s");
        assert_eq!(g1250_swiglu_quant_kernel(4096, 18432, "mxfp4", true).unwrap(), "swiglu_limit_quant_mxfp4_g1250_preshuf_d18432_sn");
        assert_eq!(g1250_swiglu_quant_kernel(128, 2304, "mxfp8", false).unwrap(), "swiglu_limit_quant_mxfp8_g1250_d2304_s");
        assert_eq!(g1250_swiglu_kernel(100, 3072, "bf16", false).unwrap(), "swiglu_limit_bf16_g1250_d3072_s");
        assert!(g1250_rmsnorm_quant_kernel(1, 5121, "mxfp8", false).is_none() && g1250_rmsnorm_quant_kernel(1, 5120, "int8", false).is_none());
        assert_eq!(g1250_qknorm_rope_cache_kernel("neox", "mxfp4", 1, 512, 64).unwrap(), "qknorm_rope_kvcache_g1250_neox_mxfp4_h1_dn512_dr64");
        assert!(g1250_qknorm_rope_cache_kernel("neox", "fp16", 1, 512, 64).is_none());
    }
    #[test]
    fn the_gemm_regimes_pick_the_tiles_and_the_splits() {
        // Small: decode M = 1 .. 64 (the router GEMV for the gate)
        let p = g1250_gemm_config("mxfp8", 1, 2048, 7168, 256).unwrap();
        assert_eq!((p.kernel.as_str(), p.splits, p.tile), ("gemm_a8w8_mxfp8_g1250_32x128_splitk_r3_la_k2", 7, (32, 128)));
        assert_eq!(p.reduce.as_deref(), Some("gemm_splitk_reduce_g1250_s7_w8"));
        // the DSv4 decode shapes measured on MI450: K = 2304 (9 slots of 256) splits 3 ways, the mxfp4 split-K kernels keep the 2-slot ring
        let p = g1250_gemm_config("mxfp4", 16, 5120, 2304, 256).unwrap();
        assert_eq!((p.kernel.as_str(), p.splits, p.regime), ("gemm_a4w4_mxfp4_g1250_32x128_splitk", 3, GemmRegime::Small));
        let p = g1250_gemm_config("mxfp8", 16, 2560, 5120, 256).unwrap();
        assert_eq!((p.kernel.as_str(), p.splits), ("gemm_a8w8_mxfp8_g1250_32x128_splitk_r3_la", 8));
        let p = g1250_gemm_config("a8w4", 16, 4608, 5120, 256).unwrap();
        assert_eq!((p.kernel.as_str(), p.splits), ("gemm_a8w4_mxfp_g1250_32x128_splitk_r3_la_k2", 4));
        // Medium splits K as well (36 tiles of 128 x 128) and narrows the M tile when there are very few tiles
        let p = g1250_gemm_config("mxfp8", 128, 4608, 5120, 256).unwrap();
        assert_eq!((p.kernel.as_str(), p.splits, p.regime), ("gemm_a8w8_mxfp8_g1250_128x128_splitk_r3_la_k2", 4, GemmRegime::Medium));
        // default `g1250_gemm_config` keeps deterministic f32 partials + reduce; opt-in `g1250_gemm_config_atomic` takes `_splitka` + `gemm_zero_g1250_bf16`
        assert!(g1250_gemm_config("a8w4", 128, 5120, 2304, 256).unwrap().zero.is_none());
        assert!(g1250_gemm_config("mxfp8", 128, 7168, 7168, 256).unwrap().zero.is_none());
        let p = g1250_gemm_config_atomic("a8w4", 128, 5120, 2304, 256).unwrap();
        assert_eq!((p.kernel.as_str(), p.splits, p.reduce.as_deref(), p.zero.as_deref()), ("gemm_a8w4_mxfp_g1250_128x128_splitka_r3_la_k2", 3, None, Some("gemm_zero_g1250_bf16")));
        let p = g1250_gemm_config_atomic("mxfp8", 128, 7168, 7168, 256).unwrap();
        assert_eq!((p.kernel.as_str(), p.splits, p.reduce.as_deref(), p.zero.as_deref()), ("gemm_a8w8_mxfp8_g1250_128x128_splitka_r3_la_k2", 4, None, Some("gemm_zero_g1250_bf16")));
        let p = g1250_gemm_config_atomic("a8w4", 128, 7168, 7168, 256).unwrap();
        assert_eq!((p.kernel.as_str(), p.splits, p.zero.is_some()), ("gemm_a8w4_mxfp_g1250_128x128_splitka_r3_la_k2", 4, true));
        // the Small regime and the narrow Medium shapes keep the f32 partials + reduce kernel
        assert!(g1250_gemm_config("mxfp8", 64, 7168, 7168, 256).unwrap().zero.is_none() && g1250_gemm_config("mxfp8", 128, 4608, 5120, 256).unwrap().zero.is_none());
        let p = g1250_gemm_config("bf16", 128, 512, 512, 256).unwrap();
        assert_eq!((p.kernel.as_str(), p.splits, p.tile), ("gemm_a16w16_bf16_g1250_32x128_r3_la", 1, (32, 128)));
        assert_eq!(g1250_gemm_config("bf16_router", 4, 256, 5120, 256).unwrap().kernel, "router_gemv_bf16_g1250_n256_k5120");
        assert_eq!(g1250_gemm_config("bf16_router", 17, 256, 5120, 256).unwrap().kernel.contains("router"), false);
        assert_eq!(g1250_gemm_config("mxfp8", 64, 4096, 4096, 256).unwrap().tile, (64, 128));
        // an epilogue forces the unsplit kernel
        let p = g1250_gemm_config_epi("mxfp8", "bias_add", 8, 1280, 7168, 256).unwrap();
        assert_eq!((p.kernel.as_str(), p.splits, p.reduce), ("gemm_a8w8_mxfp8_g1250_32x128_bias_add", 1, None));
        // Medium / Large
        assert_eq!(g1250_gemm_config("a8w4", 256, 4096, 4096, 256).unwrap().kernel, "gemm_a8w4_mxfp_g1250_128x128_r3_la_k2");
        // Large: the pre-shuffled-B persistent kernel for mxfp8 where the cluster tile applies and for mxfp4 from 2048 rows (silicon: 10 .. 36 % faster); mxfp4 M = 1024, a8w4 and the epilogue forms keep the shipped kernels
        let p = g1250_gemm_config("mxfp8", 4096, 4096, 4096, 256).unwrap();
        assert_eq!((p.kernel.as_str(), p.b_preshuffled, p.persistent, p.tile, p.splits), ("gemm_a8w8_mxfp8_g1250_256x256w4_c4x4_r4_la_co_bps_ps_q4_ssh_opt_etdm_carry_u4", true, true, (256, 256), 1));
        let p = g1250_gemm_config("mxfp4", 4096, 7168, 7168, 256).unwrap();
        assert_eq!((p.kernel.as_str(), p.b_preshuffled, p.persistent, p.shipped_f4), ("gemm_a4w4_mxfp4_g1250_256x256w4_r3_la_bps_ps", true, true, true));
        // M = 3000: the cluster grid would need 3 rounds of 112 workgroups (the plain persistent grid 2 of 224): the plain kernel
        assert_eq!(g1250_gemm_config("mxfp8", 3000, 7168, 7168, 256).unwrap().kernel, "gemm_a8w8_mxfp8_g1250_256x256w4_r3_la_bps_ps_ssh");
        assert_eq!(g1250_q4_cluster_gys("gemm_a8w8_mxfp8", 4096, 7168, 7168, 256), Some(8));
        assert_eq!(g1250_q4_cluster_gys("gemm_a8w8_mxfp8", 1024, 7168, 7168, 256), Some(4));
        assert_eq!(g1250_q4_cluster_gys("gemm_a8w8_mxfp8", 8192, 7168, 7168, 256), Some(8));
        assert_eq!(g1250_q4_cluster_gys("gemm_a8w8_mxfp8", 4096, 4096, 4096, 256), Some(16));
        assert_eq!(g1250_q4_cluster_gys("gemm_a8w8_mxfp8", 5120, 4096, 4096, 256), None);
        assert_eq!(g1250_q4_cluster_gys("gemm_a8w8_mxfp8", 3000, 7168, 7168, 256), None);
        assert_eq!(g1250_q4_cluster_gys("gemm_a8w4_mxfp", 4096, 6144, 7168, 256), Some(8));
        assert_eq!(g1250_q4_cluster_gys("gemm_a8w8_mxfp8", 4096, 7168, 7040, 256), None);
        let p = g1250_gemm_config("a8w4", 4096, 6144, 7168, 256).unwrap();
        assert_eq!((p.kernel.as_str(), p.b_preshuffled, p.scales_shuffled, p.persistent), ("gemm_a8w4_mxfp_g1250_256x256w4_c4x4_r4_la_co_bps_ps_q4_ssh_opt_etdm_carry_u4_a14", true, true, true));
        assert_eq!(g1250_gemm_config("mxfp8", 4096, 4096, 768, 256).unwrap().kernel, "gemm_a8w8_mxfp8_g1250_256x256w4_c4x4_r4_la_co_bps_ps_q4_ssh_opt_etdm_carry");
        assert!(!g1250_gemm_config("mxfp4", 4096, 7168, 7168, 256).unwrap().scales_shuffled);
        // no cluster tile (n % 1024 != 0): the shipped 256x128 kernel (the pre-shuffled form is unmeasured there)
        assert_eq!(g1250_gemm_config("mxfp8", 4096, 6400, 7168, 256).unwrap().kernel, "gemm_a8w8_mxfp8_g1250_256x128_la_k2");
        assert_eq!(g1250_gemm_config("mxfp4", 1024, 7168, 7168, 256).unwrap().kernel, "gemm_a4w4_mxfp4_g1250_128x128_r3_la");
        assert!(g1250_gemm_config("a8w4", 4096, 6144, 7168, 256).unwrap().b_preshuffled && !g1250_gemm_config_epi("mxfp8", "bias", 4096, 4096, 4096, 256).unwrap().b_preshuffled);
        assert!(g1250_gemm_config("mxfp8", 128, 7168, 7168, 256).is_some_and(|p| !p.b_preshuffled && !p.persistent));
        // 7 splits of K = 7168 take the `_k2` ring (8 splits of 896 cannot)
        let p = g1250_gemm_config("mxfp8", 4, 4096, 7168, 256).unwrap();
        assert_eq!((p.kernel.as_str(), p.splits, p.reduce.as_deref()), ("gemm_a8w8_mxfp8_g1250_32x128_splitk_r3_la_k2", 7, Some("gemm_splitk_reduce_g1250_s7_w8")));
        assert_eq!(g1250_gemm_config("a8w4", 4, 4096, 7168, 256).unwrap().splits, 7);
        assert_eq!(g1250_gemm_config("mxfp4", 4, 4096, 7168, 256).unwrap().splits, 4);
        assert_eq!(g1250_gemm_config("a8w4", 4096, 6400, 7168, 256).unwrap().kernel, "gemm_a8w4_mxfp_g1250_256x128_la_k2");
        assert_eq!(g1250_gemm_config("bf16", 4096 + 128, 4096, 4096, 256).unwrap().kernel, "gemm_a16w16_bf16_g1250_256x128_r3_la");
        assert_eq!(g1250_gemm_config_epi("mxfp8", "qfp4", 4096, 4096, 4096, 256).unwrap().kernel, "gemm_a8w8_mxfp8_g1250_256x256_c4x4_qfp4");
        assert!(g1250_gemm_config("mxfp4", 4096, 4096, 4096, 256).unwrap().shipped_f4);
        // 5120 x 4096 x 4096: 20 tile rows, the cluster grid would be 4 x 16 = 64 workgroups (5 rounds): the plain persistent kernel
        assert_eq!(g1250_gemm_config("mxfp8", 4096 + 1024, 4096, 4096, 256).unwrap().kernel, "gemm_a8w8_mxfp8_g1250_256x256w4_r3_la_bps_ps_ssh");
        assert_eq!(g1250_gemm_config("mxfp8", 4096 + 128, 4096, 4096, 256).unwrap().kernel, "gemm_a8w8_mxfp8_g1250_256x128_la_k2");
        // outside the kernels
        assert!(g1250_gemm_config("mxfp8", 8, 100, 4096, 256).is_none() && g1250_gemm_config("mxfp4", 8, 128, 2176 - 128 + 64, 256).is_none() && g1250_gemm_config_epi("a8w4", "qfp8", 8, 128, 128, 256).is_none());
        // batched GEMM (MLA W_UK / W_UV)
        assert_eq!(g1250_bmm_kernel("bf16", 128, 8, 512, 128).unwrap(), "bmm_a16w16_bf16_g1250_32x128");
        assert_eq!(g1250_bmm_kernel("mxfp8", 64, 48, 128, 512).unwrap(), "bmm_a8w8_mxfp8_g1250_64x128_k4");
        assert_eq!(g1250_bmm_kernel("mxfp8", 64, 1024, 128, 512).unwrap(), "bmm_a8w8_mxfp8_g1250_128x128");
        assert_eq!(g1250_bmm_kernel("bf16", 64, 512, 512, 128).unwrap(), "bmm_a16w16_bf16_g1250_128x128");
        assert!(g1250_bmm_kernel("bf16", 129, 8, 512, 128).is_none());
    }
}

#[cfg(test)]
mod g1250_mla_tests {
    use super::*;

    #[test]
    fn the_mla_decode_plan_picks_the_form_the_tiles_and_the_splits() {
        // 2 sequences of 16 heads, 16 K of context: the machine is idle: the 16-way split (the dense maximum) + the s16 reduce
        let p = g1250_mla_decode_plan(2, 16, 16384, false).unwrap();
        assert_eq!((p.kernel.as_str(), p.splits, p.regime), ("mla_decode_g1250_qh16_kvsplit", 16, MlaRegime::Split));
        assert_eq!(p.reduce.as_deref(), Some("mla_reduce_g1250_d512_s16"));
        assert!(p.pages_per_split as u64 * p.splits as u64 >= 256);
        // a full machine, or a short context: one CTA per sequence
        assert_eq!(g1250_mla_decode_plan(256, 16, 16384, false).unwrap().kernel, "mla_decode_g1250_qh16");
        assert_eq!(g1250_mla_decode_plan(1, 16, 256, false).unwrap().splits, 1);
        // multi-tile heads: qh64 = 4 Q tiles, qh128 = 2 head groups
        let p = g1250_mla_decode_plan(1, 64, 4096, false).unwrap();
        assert_eq!((p.qtiles, p.hgroups, p.regime, p.splits), (4, 1, MlaRegime::MultiTile, 16)); // one sequence: no S fills the machine: the largest dense S (16)
        // (qh128 runs the fast form: all 8 waves of one CTA, no head groups)
        let p = g1250_mla_decode_plan(8, 128, 1024, false).unwrap();
        assert_eq!((p.kernel.as_str(), p.qtiles, p.hgroups), ("mla_decode_g1250_qh128_ih_kvsplit", 8, 1));
        assert_eq!(g1250_mla_decode_plan(4, 8, 64, false).unwrap().kernel, "mla_decode_g1250_qh8");
        // sparse: K_top a multiple of 64, heads 16 / 32 / 64
        let p = g1250_mla_decode_plan(4, 32, 1024, true).unwrap();
        assert_eq!((p.kernel.as_str(), p.sparse, p.qtiles), ("mla_decode_sparse_g1250_qh32_ih_tdm_kvsplit", true, 2));
        assert_eq!(g1250_mla_decode_plan_ex(256, 16, 512, true, true, 256).unwrap().kernel, "mla_decode_sparse_g1250_qh16_2src");
        assert!(g1250_mla_decode_plan(4, 128, 1024, true).is_none() && g1250_mla_decode_plan(4, 16, 100, true).is_none() && g1250_mla_decode_plan(4, 24, 1024, false).is_none());
    }

    /// The fast plan: same split rule, one CTA per sequence and split (all heads); the default plan chooses it exactly where the silicon sweep proved it faster.
    #[test]
    fn the_fast_mla_plan_is_chosen_where_silicon_proved_it() {
        // the default plan: shipped kernels where the fast ones lose, fast ones where they win
        assert_eq!(g1250_mla_decode_plan(256, 16, 16384, false).unwrap().kernel, "mla_decode_g1250_qh16");
        assert_eq!(g1250_mla_decode_plan(2, 16, 16384, false).unwrap().kernel, "mla_decode_g1250_qh16_kvsplit");
        assert_eq!(g1250_mla_decode_plan(2, 16, 256, false).unwrap().kernel, "mla_decode_g1250_qh16_ih");
        assert_eq!(g1250_mla_decode_plan(8, 128, 1024, false).unwrap().kernel, "mla_decode_g1250_qh128_ih_kvsplit");
        assert_eq!(g1250_mla_decode_plan(64, 64, 8192, false).unwrap().kernel, "mla_decode_g1250_qh64_ih_p2_kvsplit");
        assert_eq!(g1250_mla_decode_plan(64, 64, 2048, false).unwrap().kernel, "mla_decode_g1250_qh64_ih_kvsplit");
        // `M` (`B = 8, qh = 32, ctx = 16384`): the 32-way split (8 x 32 = 256 CTAs, 8 pages each) + `mla_reduce_g1250_d512_s32`: 26.6 us cold vs the vendor's 29.2 (1.10x; S = 16: 28.2 us, 1.04x)
        let m = g1250_mla_decode_plan(8, 32, 16384, false).unwrap();
        assert_eq!((m.kernel.as_str(), m.splits, m.pages_per_split, m.reduce.as_deref()), ("mla_decode_g1250_qh32_ih_kvsplit", 32, 8, Some("mla_reduce_g1250_d512_s32")));
        assert_eq!(g1250_mla_decode_plan(16, 32, 8192, false).unwrap().kernel, "mla_decode_g1250_qh32_ih_kvsplit");
        assert_eq!(g1250_mla_decode_plan(8, 32, 4096, false).unwrap().kernel, "mla_decode_g1250_qh32_ih_kvsplit");
        assert_eq!(g1250_mla_decode_plan(4, 32, 16384, false).unwrap().kernel, "mla_decode_g1250_qh32_ih_kvsplit");
        assert_eq!(g1250_mla_decode_plan(64, 64, 1024, true).unwrap().kernel, "mla_decode_sparse_g1250_qh64_ih_tdm_kvsplit");
        assert_eq!(g1250_mla_decode_plan_ex(64, 64, 1024, true, true, 256).unwrap().kernel, "mla_decode_sparse_g1250_qh64_ih_tdm_2src_kvsplit");
        let uneven = g1250_mla_decode_plan(32, 64, 1088, true).unwrap();
        assert_eq!((uneven.kernel.as_str(), uneven.splits, uneven.pages_per_split), ("mla_decode_sparse_g1250_qh64_ih_tdm_kvsplit", 8, 3));
        let uneven_base = g1250_mla_decode_plan(32, 32, 1152, true).unwrap();
        assert_eq!((uneven_base.kernel.as_str(), uneven_base.splits, uneven_base.pages_per_split), ("mla_decode_sparse_g1250_qh32_ih_tdm_kvsplit", 8, 3));
        assert_eq!(g1250_mla_decode_plan(16, 32, 1024, true).unwrap().kernel, "mla_decode_sparse_g1250_qh32_ih_tdm_kvsplit");
        assert!(!g1250_mla_fast_decode_wins(1, 8, 1024, false) && !g1250_mla_fast_decode_wins(1, 16, 1024, true));
        // the fast plan: dense qh16 .. 128, one CTA covers every head (qh128 = 8 waves, no head groups)
        let p = g1250_mla_fast_plan(256, 64, 16384, false).unwrap();
        assert_eq!((p.kernel.as_str(), p.splits, p.qtiles, p.hgroups), ("mla_decode_g1250_qh64_ih", 1, 4, 1));
        let p = g1250_mla_fast_plan(8, 128, 16384, false).unwrap();
        assert_eq!((p.kernel.as_str(), p.qtiles, p.hgroups, p.reduce.is_some()), ("mla_decode_g1250_qh128_ih_kvsplit", 8, 1, true));
        assert_eq!(g1250_mla_fast_plan(2, 16, 16384, false).unwrap().kernel, "mla_decode_g1250_qh16_ih_kvsplit");
        // sparse: qh32 / 64 / 128 only; the two-page window is dense qh <= 64
        assert_eq!(g1250_mla_fast_plan_ex(256, 32, 512, true, true, 256, false).unwrap().kernel, "mla_decode_sparse_g1250_qh32_ih_tdm_2src");
        assert!(g1250_mla_fast_plan(4, 16, 1024, true).is_none() && g1250_mla_fast_plan(4, 8, 1024, false).is_none());
        assert_eq!(g1250_mla_fast_plan_ex(256, 32, 1024, false, false, 256, true).unwrap().kernel, "mla_decode_g1250_qh32_ih_p2");
        assert!(g1250_mla_fast_plan_ex(256, 128, 1024, false, false, 256, true).is_none());
        // the fast prefill: m32x8 at S % 256 == 0, bm128 at S % 128 == 0, else the shipped kernel
        assert_eq!(g1250_mla_fast_prefill_kernel("bf16", true, false, 4096, 192, 128).unwrap(), "mla_prefill_g1250_bf16_m32x8_causal");
        assert_eq!(g1250_mla_fast_prefill_kernel("fp8", false, true, 384, 192, 128).unwrap(), "mla_prefill_g1250_a8w8_bm128_sparse");
        assert!(g1250_mla_fast_prefill_kernel("bf16", false, false, 192, 192, 128).is_none() && g1250_mla_fast_prefill_kernel("bf16", false, false, 256, 128, 128).is_none());
        assert_eq!(g1250_mla_fast_prefill_kernel_bh("bf16", false, false, 1, 16, 2048, 192, 128, 256).unwrap(), "mla_prefill_g1250_bf16_m32x4");
        assert_eq!(g1250_mla_fast_prefill_kernel_bh("bf16", true, false, 1, 32, 512, 192, 128, 256).unwrap(), "mla_prefill_g1250_bf16_bm64_causal");
        assert_eq!(g1250_mla_fast_prefill_kernel_bh("bf16", false, false, 2, 64, 2048, 192, 128, 256).unwrap(), "mla_prefill_g1250_bf16_m32x8");
        assert_eq!(g1250_moe_regime_for_shape(64, 32, 8), MoeRegime::Small);
        assert_eq!(g1250_moe_regime_for_shape(128, 32, 8), MoeRegime::Medium);
        assert_eq!(g1250_moe_regime_for_shape(512, 32, 8), MoeRegime::Large);
        assert_eq!(g1250_moe_regime_for_shape(512, 256, 8), MoeRegime::Small);
        assert_eq!(g1250_moe_regime_for_shape(512, u64::MAX, u64::MAX), MoeRegime::Large);
    }

    #[test]
    fn the_mla_prefill_and_compress_names() {
        // shipped: every S < 1024 or not a multiple of 128; fast: S >= 1024 and S % 128 == 0 (m32x8 at S % 256 == 0, else bm128)
        assert_eq!(g1250_mla_prefill_kernel("fp8", true, false, 4096, 192, 128).unwrap(), "mla_prefill_g1250_a8w8_m32x8_causal");
        assert_eq!(g1250_mla_prefill_kernel("fp8", false, true, 4096, 192, 128).unwrap(), "mla_prefill_g1250_a8w8_m32x8_sparse");
        assert_eq!(g1250_mla_prefill_kernel("bf16", true, false, 4096, 192, 128).unwrap(), "mla_prefill_g1250_bf16_m32x8_causal");
        assert_eq!(g1250_mla_prefill_kernel("bf16", false, true, 128, 192, 128).unwrap(), "mla_prefill_g1250_bf16_hd192_v128_sparse");
        assert_eq!(g1250_mla_prefill_kernel("bf16", false, false, 640, 192, 128).unwrap(), "mla_prefill_g1250_bf16_hd192_v128");
        assert_eq!(g1250_mla_prefill_query_block("mla_prefill_g1250_bf16_m32x4_sparse"), 128);
        assert_eq!(g1250_mla_prefill_query_block("mla_prefill_g1250_bf16_bm64_sparse"), 64);
        assert_eq!(g1250_mla_prefill_query_block("mla_prefill_g1250_bf16_m32x8_sparse"), 256);
        // fast: bf16 dense / block-sparse (also causal) and a8w8 dense from S = 1024 (m32x8 at S % 256 == 0, else bm128)
        assert_eq!(g1250_mla_prefill_kernel("bf16", false, false, 2048, 192, 128).unwrap(), "mla_prefill_g1250_bf16_m32x8");
        assert_eq!(g1250_mla_prefill_kernel("bf16", true, true, 8192, 192, 128).unwrap(), "mla_prefill_g1250_bf16_m32x8_causal_sparse");
        assert_eq!(g1250_mla_prefill_kernel("bf16", false, true, 1152, 192, 128).unwrap(), "mla_prefill_g1250_bf16_bm128_sparse");
        assert_eq!(g1250_mla_prefill_kernel("fp8", false, false, 4096, 192, 128).unwrap(), "mla_prefill_g1250_a8w8_m32x8");
        assert_eq!([256, 128, 64].map(|q| q), ["mla_prefill_g1250_bf16_m32x8_sparse", "mla_prefill_g1250_a8w8_bm128", "mla_prefill_g1250_a8w8_hd192_v128"].map(g1250_mla_prefill_query_block));
        assert!(g1250_mla_prefill_kernel("bf16", false, false, 100, 192, 128).is_none() && g1250_mla_prefill_kernel("bf16", false, false, 128, 128, 128).is_none());
        assert_eq!(g1250_compress_kv_kernel(4, "fp8", 512).unwrap(), "fused_compress_kv_g1250_r4_d512_fp8");
        assert!(g1250_compress_kv_kernel(3, "bf16", 512).is_none());
    }
}

#[cfg(test)]
mod g1250_indexer_tests {
    use super::*;

    #[test]
    fn the_indexer_regimes_pick_the_forms() {
        assert_eq!(g1250_mqa_logits_kernel(1, 64, 4096, "fp8").unwrap(), "paged_mqa_logits_g1250_fp8_h64_d128_s");
        assert_eq!(g1250_mqa_logits_kernel(1, 32, 1024, "fp8_preshuf").unwrap(), "paged_mqa_logits_g1250_fp8_preshuf_h32_d128_s");
        // the measured chunks: S 2 pages, M 4, L 16
        assert_eq!(g1250_mqa_pre_split(1, 1024), (2, 8));
        assert_eq!(g1250_mqa_pre_split(16, 16384), (4, 64));
        assert_eq!(g1250_mqa_pre_split(64, 65536), (16, 64));
        assert_eq!(g1250_mqa_logits_kernel(1, 64, 256, "fp8").unwrap(), "paged_mqa_logits_g1250_fp8_h64_d128");
        assert_eq!(g1250_mqa_logits_kernel(8, 32, 4096, "mxfp4").unwrap(), "paged_mqa_logits_g1250_mxfp4_h32_d128_s");
        assert_eq!(g1250_mqa_logits_kernel(2048, 64, 8192, "fp4").unwrap(), "paged_mqa_logits_g1250_mxfp4_h64_d128_s"); // never the slower `_rowgrp`
        assert_eq!(g1250_mqa_logits_kernel(2048, 64, 256, "fp4").unwrap(), "paged_mqa_logits_g1250_mxfp4_h64_d128");
        assert!(g1250_mqa_logits_kernel(1, 24, 4096, "fp8").is_none() && g1250_mqa_logits_kernel(1, 64, 0, "fp8").is_none() && g1250_mqa_logits_kernel(1, 64, 64, "bf16").is_none());
        // a single token over 4096 keys (64 pages) fills the machine with 32 chunks of 2 pages
        assert_eq!(g1250_mqa_split(1, 4096, 256), (2, 32));
        assert_eq!(g1250_mqa_split(4, 1024, 256), (2, 8));
        assert_eq!(g1250_mqa_split(1, 64, 256), (1, 1));
        assert_eq!(g1250_mqa_split(64, 65536, 256), (8, 128)); // 8192 CTAs: measured 95 us
        assert_eq!(g1250_mqa_split(1024, 4096, 256), (8, 8));
        assert_eq!(g1250_mqa_split(16384, 4096, 256), (64, 1));
        assert_eq!(g1250_topk_per_row_kernel(1, 2048, 512, "decode").unwrap(), "topk_per_row_g1250_decode_f32_k512_reg8x256");
        assert_eq!(g1250_topk_per_row_kernel(1, 2048, 1024, "decode").unwrap(), "topk_per_row_g1250_decode_f32_k1024_reg2");
        assert_eq!(g1250_topk_per_row_kernel(1, 1024, 512, "plain").unwrap(), "topk_per_row_g1250_plain_f32_k512_reg1");
        assert_eq!(g1250_topk_fast_plan(16, 16384, 512, "decode").unwrap(), "topk_per_row_g1250_decode_f32_k512_regs32x512");
        let p = g1250_topk_msamp_plan(64, 131072, 1024, "decode").unwrap();
        assert_eq!((p.kernel.as_str(), p.ctas_per_row, p.ctas, p.ctr_bytes), ("topk_per_row_g1250_decode_f32_k1024_msamp4", 4, 256, 8192));
        assert!(g1250_topk_msamp_plan(64, 16384, 1024, "decode").is_none() && g1250_topk_msamp_plan(64, 131072, 128, "decode").is_none());
        assert!(g1250_topk_fast_plan(1, 2048, 512, "decode").is_none() && g1250_topk_fast_plan(16, 16384, 2048, "decode").is_none() && g1250_topk_fast_plan(16, 20000, 512, "decode").is_none());
        assert_eq!(g1250_topk_per_row_kernel(16, 16384, 512, "plain").unwrap(), "topk_per_row_g1250_plain_f32_k512_regs32x512");
        assert_eq!(g1250_topk_per_row_kernel(16, 8191, 512, "plain").unwrap(), "topk_per_row_g1250_plain_f32_k512_reg8");
        let d = g1250_topk_plan(64, 131072, 1024, "plain").unwrap();
        assert_eq!((d.kernel.as_str(), d.ctas_per_row, d.ws_bytes, d.ctr_bytes), ("topk_per_row_g1250_plain_f32_k1024_msamp4", 4, 64 * (256 + 8192 * 4), 64 * 128));
        assert_eq!(g1250_topk_plan(16, 16384, 512, "decode").unwrap(), TopkPlan { kernel: "topk_per_row_g1250_decode_f32_k512_regs32x512".into(), ctas_per_row: 1, ws_bytes: 0, ctr_bytes: 0 });
        assert_eq!(g1250_topk_per_row_kernel(64, 131072, 2048, "plain").unwrap(), "topk_per_row_g1250_plain_f32_k2048");
        // a multi-CTA launch whose workspace would overflow the 2 GiB descriptors keeps the exact form
        assert_eq!(g1250_topk_per_row_kernel(4096, 1 << 21, 1024, "plain").unwrap(), "topk_per_row_g1250_plain_f32_k1024");
        assert_eq!(g1250_topk_per_row_kernel(1, 700, 512, "plain").unwrap(), "topk_per_row_g1250_plain_f32_k512_reg1");
        assert_eq!(g1250_topk_per_row_kernel(64, 65536, 2048, "prefill").unwrap(), "topk_per_row_g1250_prefill_f32_k2048");
        assert_eq!(g1250_topk_per_row_kernel(64, 65536, 1024, "prefill").unwrap(), "topk_per_row_g1250_prefill_f32_k1024_msamp2");
        assert!(g1250_topk_per_row_kernel(1, 100, 4096, "plain").is_none() && g1250_topk_per_row_kernel(1, 100, 8, "bogus").is_none());
        assert_eq!(g1250_argmax_kernel(129280).unwrap(), "argmax_bf16_g1250_v129280");
        assert!(g1250_argmax_kernel(129281).is_none());
        assert_eq!(g1250_rotate_quant_kernel(1, 64, "mxfp8", false).unwrap(), "rotate_quant_g1250_mxfp8_h64_d128_s");
        assert_eq!(g1250_rotate_quant_kernel(1, 1, "fp4", true).unwrap(), "rotate_quant_g1250_mxfp4_h1_d128_invrope");
        assert_eq!(g1250_rotate_quant_kernel(12, 16, "mxfp4", false).unwrap(), "rotate_quant_g1250_mxfp4_h16_d128_s");
        assert_eq!(g1250_rotate_quant_kernel(4096, 64, "mxfp4", true).unwrap(), "rotate_quant_g1250_mxfp4_h64_d128_invrope_s_r8");
        assert_eq!(g1250_rotate_quant_kernel(512, 64, "mxfp8", false).unwrap(), "rotate_quant_g1250_mxfp8_h64_d128_s");
        assert_eq!(g1250_qknorm_rope_cache_kernel_t("neox", "bf16", 128, 64, 64, 4096).unwrap(), "qknorm_rope_kvcache_g1250_neox_bf16_h128_dn64_dr64_r8");
        assert_eq!(g1250_qknorm_rope_cache_kernel_t("neox", "fp8", 64, 128, 64, 2).unwrap(), "qknorm_rope_kvcache_g1250_neox_fp8_h64_dn128_dr64");
        assert_eq!(g1250_qknorm_rope_cache_kernel_t("neox", "bf16", 1, 512, 64, 100000).unwrap(), "qknorm_rope_kvcache_g1250_neox_bf16_h1_dn512_dr64");
        assert_eq!(g1250_dual_rmsnorm_quant_kbf16_kernel(4096, 1280, 512).unwrap(), "dual_rmsnorm_quant_mxfp8_kbf16_g1250_q1280_kv512_pk");
        assert_eq!(g1250_dual_rmsnorm_quant_kbf16_kernel(4, 1280, 512).unwrap(), "dual_rmsnorm_quant_mxfp8_kbf16_g1250_q1280_kv512_w4_pk_one");
        assert_eq!(g1250_dual_rmsnorm_quant_kbf16_kernel(128, 1280, 512).unwrap(), "dual_rmsnorm_quant_mxfp8_kbf16_g1250_q1280_kv512_w4_pk_one");
        assert_eq!(g1250_dual_rmsnorm_quant_kbf16_kernel(512, 1280, 512).unwrap(), "dual_rmsnorm_quant_mxfp8_kbf16_g1250_q1280_kv512_w2_pk");
        assert_eq!(g1250_rotate_quant_kernel(4096, 1, "mxfp4", false).unwrap(), "rotate_quant_g1250_mxfp4_h1_d128_nt");
        assert_eq!(g1250_rotate_quant_kernel(4, 1, "mxfp4", false).unwrap(), "rotate_quant_g1250_mxfp4_h1_d128");
        assert!(g1250_rotate_quant_kernel(1, 8, "mxfp8", false).is_none() && g1250_rotate_quant_kernel(1, 16, "int8", false).is_none());
    }
}

#[cfg(test)]
mod g1250_moe_tests {
    use super::*;

    #[test]
    fn the_moe_regimes_pick_the_tiles() {
        assert_eq!(g1250_moe_regime(1), MoeRegime::Small);
        assert_eq!(g1250_moe_regime(16), MoeRegime::Small);
        assert_eq!(g1250_moe_regime(17), MoeRegime::Medium);
        assert_eq!(g1250_moe_regime(256), MoeRegime::Medium);
        assert_eq!(g1250_moe_regime(257), MoeRegime::Large);
        let s = g1250_moe_plan(8, 256, 8, 7168, 2048, "a8w4").unwrap();
        assert_eq!((s.bm, s.atomic, s.gather_reduce.clone().as_deref()), (16, false, Some("moe_gather_reduce_g1250_k8_d7168"))); // measured: scatter + combine beats the atomic stage 2
        assert_eq!(s.kernels(), ["moe_sort_quant_scatter_g1250_e256_k8_m16_x256_mxfp8_d7168_w4", "grouped_moe_stage1_g1250_a8w4_bm16_d7168_i2048_qfp8_k2_bps_opt_r3", "grouped_moe_stage2_g1250_a8w4_bm16_i2048_d7168_k2_bps_opt_r3", "moe_gather_reduce_g1250_k8_d7168"]);
        // the fused route sort + quantizing scatter: the default wherever the `_x<N>` sort is, with its own limits
        assert_eq!(g1250_moe_sort_qs_kernel(128, 48, 6, 32, "mxfp4", 5120, true).as_deref(), Some("moe_sort_quant_scatter_g1250_e48_k6_m32_x256_mxfp4_d5120_ssh_w4"));
        assert_eq!(g1250_moe_plan(128, 48, 6, 5120, 2304, "a4w4").unwrap().fused_sort_qs.as_deref(), Some("moe_sort_quant_scatter_g1250_e48_k6_m32_x256_mxfp4_d5120_ssh_w4"));
        assert_eq!(g1250_moe_sort_qs_kernel(4, 48, 6, 16, "mxfp8", 12288, false).as_deref(), Some("moe_sort_quant_scatter_g1250_e48_k6_m16_x256_mxfp8_d12288_w8"));
        assert!(g1250_moe_sort_qs_kernel(4, 16, 2, 16, "mxfp4", 7168, false).is_none(), "tiny work keeps the one-CTA sort");
        assert!(g1250_moe_sort_qs_kernel(128, 48, 6, 32, "mxfp4", 20480, true).is_none() && g1250_moe_sort_qs_kernel(1 << 16, 48, 6, 64, "mxfp4", 5120, true).is_none());
        assert_eq!(g1250_moe_plan(4, 16, 2, 7168, 3072, "a4w4").unwrap().kernels()[0], "moe_sorting_g1250_e16_k2_b16");
        assert_eq!(g1250_moe_plan_ex(8, 256, 8, 7168, 2048, "a8w4", true).unwrap().gather_reduce.as_deref(), Some("moe_gather_reduce_g1250_k8_d7168_shared"));
        let m = g1250_moe_plan_ex(128, 384, 6, 7168, 3072, "mxfp4", true).unwrap();
        assert_eq!((m.bm, m.atomic, m.act), (32, false, "a4w4"));
        assert_eq!(m.stage1, "grouped_moe_stage1_g1250_a4w4_bm32_d7168_i3072_qfp4_bps_ssh_f4_opt_w14_r3_xr_a14");
        assert_eq!((m.stage2.as_str(), m.quant_scatter.as_str()), ("grouped_moe_stage2_g1250_a4w4_bm32_i3072_d7168_bps_ssh_f4_opt_w14_r3_n256_nt_xr_a14", "moe_quant_scatter_g1250_mxfp4_k6_d7168_ssh_np"));
        assert_eq!(m.gather_reduce.as_deref(), Some("moe_gather_reduce_g1250_k6_d7168_shared"));
        let l = g1250_moe_plan(4096, 256, 8, 5120, 2304, "a8w4").unwrap();
        assert_eq!((l.bm, l.stage1.as_str(), l.stage2.as_str()), (64, "grouped_moe_stage1_g1250_a8w4_bm64_d5120_i2304_qfp8_bps_ssh_rs_opt_w14_r3_n256_xr_a14", "grouped_moe_stage2_g1250_a8w4_bm64_i2304_d5120_bps_ssh_rs_opt_w14_r3_n512_nt_xr_a14"));
        let l4 = g1250_moe_plan(4096, 384, 6, 5120, 2304, "a4w4").unwrap();
        assert_eq!((l4.bm, l4.stage1.as_str(), l4.stage2.as_str(), l4.quant_scatter.as_str()), (64, "grouped_moe_stage1_g1250_a4w4_bm64_d5120_i2304_qfp4_bps_ssh_rs_f4_opt_w14_r3_n256_xr_a14", "grouped_moe_stage2_g1250_a4w4_bm64_i2304_d5120_bps_ssh_rs_f4_opt_w14_r3_n512_nt_xr_a14", "moe_quant_scatter_g1250_mxfp4_k6_d5120_ssh_np"));
        let l4_dense = g1250_moe_plan(4096, 48, 6, 5120, 2304, "a4w4").unwrap();
        assert_eq!((l4_dense.bm, l4_dense.fused_sort_qs.as_deref(), l4_dense.stage1.as_str(), l4_dense.stage2.as_str()), (128, Some("moe_sort_quant_scatter_g1250_e48_k6_m128_x256_mxfp4_d5120_ssh_w2"), "grouped_moe_stage1_g1250_a4w4_bm128_d5120_i2304_qfp4_bps_ssh_rs_f4_opt_w4_r3_xr_a14", "grouped_moe_stage2_g1250_a4w4_bm128_i2304_d5120_bps_ssh_rs_f4_opt_w4_r3_n256_nt_xr_a14"));
        // outside the kernels
        assert!(g1250_moe_plan(8, 256, 8, 7100, 2048, "a8w4").is_none() && g1250_moe_plan(8, 256, 17, 7168, 2048, "a8w4").is_none() && g1250_moe_plan(8, 256, 8, 7168, 2000, "a8w4").is_none());
        assert!(g1250_moe_plan(8, 256, 8, 7168, 384, "a4w4").is_none() && g1250_moe_plan(8, 256, 8, 7168, 384, "a8w4").is_some() && g1250_moe_plan(8, 256, 8, 7168, 2048, "int8").is_none());
        assert_eq!(g1250_moe_gate_kernel("sqrtsoftplus", 384, 6, 0, 0, true).unwrap(), "moe_fused_gate_g1250_sqrtsoftplus_e384_k6_dualbias");
        assert_eq!(g1250_moe_gate_kernel("sigmoid", 256, 8, 8, 4, false).unwrap(), "moe_fused_gate_g1250_sigmoid_e256_g8_tg4_k8");
        assert!(g1250_moe_gate_kernel("sqrtsoftplus", 100, 6, 0, 0, false).is_none() && g1250_moe_gate_kernel("sigmoid", 256, 8, 4, 2, false).is_none() && g1250_moe_gate_kernel("tanh", 256, 8, 8, 4, false).is_none());
    }

    /// The decode split count fills the machine: the smallest S with `B x head groups x S >= wgps` (each split at least 2 pages, dense: 4 pages and S <= 16, the fast dense kernels S = 32 from 8 pages per split), else the largest allowed S.
    #[test]
    fn the_mla_decode_split_fills_the_wgps() {
        let s = |b, qh, ctx, sparse| g1250_mla_decode_plan(b, qh, ctx, sparse).unwrap().splits;
        // dense S / M / L shapes of docs/g1250-mla-v4.md
        assert_eq!(s(2, 16, 256, false), 1); // 4 pages: a single CTA
        assert_eq!(s(8, 32, 16384, false), 32); // the fast qh32 kernel: 8 x 32 = 256 CTAs, 8 pages per split: 26.7 us against 28.4 us at S = 16 (cold, scheduled reduce; aiter 29.3)
        assert_eq!(s(8, 32, 8192, false), 16); // 128 pages: S = 32 would be 4 pages per split (20.4 us at S = 16, 22.1 us at S = 32)
        assert_eq!(s(4, 32, 16384, false), 32); // 24.0 us against 26.9 us at S = 16
        assert_eq!(s(16, 32, 16384, false), 16); // 16 x 16 = 256 CTAs already
        assert_eq!(s(2, 16, 2048, false), 8); // 32 pages: at least 4 pages per split (S = 8 14.7 us, S = 16 18.2 us)
        assert_eq!(s(64, 64, 8192, false), 4); // 64 x 4 = 256 CTAs (S = 2 would be 128 CTAs on 256 WGPs)
        assert_eq!(s(64, 128, 8192, false), 4); // the fast qh128 kernel covers all 128 heads in ONE CTA (no head groups): 64 x 4 = 256 CTAs (the shipped form: 2 groups x 2 splits)
        assert_eq!(s(256, 64, 4096, false), 1); // the machine is full
        assert_eq!(s(1, 16, 448, false), 1); // shorter than 8 pages
        // sparse: K_top 512 = 8 pages: no S fills the machine, the largest allowed S (2 pages per split)
        assert_eq!(s(1, 16, 512, true), 4);
        assert_eq!(s(16, 32, 512, true), 4);
        assert_eq!(s(64, 64, 1024, true), 4);
        for b in [1u64, 2, 8, 16, 64, 255] {
            for ctx in [512u64, 1024, 8192, 65536] {
                let p = g1250_mla_decode_plan(b, 32, ctx, false).unwrap();
                assert!(p.splits == 1 || (ctx.div_ceil(64) / p.splits as u64) >= G1250_MLA_MIN_SPLIT_PAGES_DENSE, "{b} {ctx}: {p:?}");
            }
        }
    }

    #[test]
    fn the_mhc_kernel_names() {
        assert_eq!(g1250_mhc_kernel(8, 4, 7168, false, false).unwrap(), "hc_sinkhorn_mix_g1250_hc4_d7168");
        let p = g1250_mhc_plan(2, 4, 7168, true, true).unwrap();
        assert_eq!((p.splits, p.ws_bytes), (14, 2 * 14 * 100));
        assert_eq!(p.kernels, vec!["hc_sinkhorn_dot_part_g1250_hc4_d7168".to_string(), "hc_sinkhorn_apply_g1250_hc4_d7168_rmsnorm_mxfp8_preshuf".to_string()]);
        assert_eq!(g1250_mhc_plan(64, 4, 5120, false, false).unwrap().kernels.len(), 2);
        let p = g1250_mhc_plan(65, 4, 5120, false, false).unwrap();
        assert_eq!((p.kernels, p.splits, p.ws_bytes), (vec!["hc_sinkhorn_mix_g1250_hc4_d5120".to_string()], 1, 0));
        assert!(g1250_mhc_plan(8, 2, 7168, false, false).is_none());
        assert_eq!(g1250_mhc_kernel(4096, 4, 5120, true, true).unwrap(), "hc_sinkhorn_mix_g1250_hc4_d5120_rmsnorm_mxfp8_preshuf");
        assert!(g1250_mhc_kernel(1, 2, 7168, false, false).is_none() && g1250_mhc_kernel(1, 4, 7100, false, false).is_none() && g1250_mhc_kernel(1, 4, 7168, false, true).is_none());
    }

    #[test]
    fn the_opt_in_bps_gemm_plans() {
        // the DSv4 L shape: 28 x 16 tiles of 256 x 256 = 448 (not a multiple of 256): a (28, 8) persistent grid, every workgroup runs exactly 2 tile rows
        let p = g1250_mx_gemm_ps_plan("mxfp8", 4096, 7168, 7168, 256).unwrap();
        assert_eq!(p.kernel, "gemm_a8w8_mxfp8_g1250_256x256w4_r3_la_bps_ps");
        assert!(p.persistent && p.splits == 1 && p.reduce.is_none());
        assert_eq!((p.grid, p.ty, p.ystep), ((28, 8, 1), 16, 8));
        assert_eq!(p.grid.1 as u64 * (p.ty as u64).div_ceil(p.grid.1 as u64), 16);
        let p3 = g1250_mx_gemm_ps_plan("a8w4", 4096, 6144, 7168, 256).unwrap();
        // 24 columns: 256 / 24 = 10 workgroup rows would leave 6 of the 16 tile rows to a second, partial round: 2 balanced rounds of GYS = 8
        assert_eq!((p3.kernel.as_str(), p3.grid, p3.ty, p3.ystep), ("gemm_a8w4_mxfp_g1250_256x256w4_r3_la_bps_ps", (24, 8, 1), 16, 8));
        // any number of tile rows: M = 3000 (12 rows), K = 2048 (4 slots of 512 for the FP4 kind: 256 K slots)
        let p1 = g1250_mx_gemm_ps_plan("mxfp4", 3000, 7168, 7168, 256).unwrap();
        assert_eq!(p1.kernel, "gemm_a4w4_mxfp4_g1250_256x256w4_r3_la_bps_ps");
        assert_eq!(p1.ty, 12);
        // every row of tiles is covered: the loop `y, y + ystep, ..` over `ystep` workgroup rows reaches all `ty` rows
        for (m, n, k) in [(4096u64, 7168u64, 7168u64), (1024, 2560, 5120), (3000, 7168, 7168), (16384, 1024, 512)] {
            let p = g1250_mx_gemm_ps_plan("mxfp8", m, n, k, 256).unwrap();
            let mut rows = std::collections::BTreeSet::new();
            for y0 in 0..p.grid.1 {
                let mut y = y0;
                while y < p.ty {
                    assert!(rows.insert(y), "tile row {y} twice: {p:?}");
                    y += p.ystep;
                }
            }
            assert_eq!(rows.len() as u32, p.ty, "{p:?}");
            assert!(p.grid.1 <= p.ty && p.grid.0 as u64 * p.grid.1 as u64 <= 256, "{p:?}");
        }
        // a Large shape with fewer than 4 K slots, or N not a multiple of 256, keeps the shipped tile with the pre-shuffled B (or none: the cluster / 16-wave tiles have no `_bps` form)
        assert!(g1250_mx_gemm_ps_plan("mxfp8", 4096, 7168, 384, 256).is_none_or(|p| !p.persistent));
        // Small / Medium: the shipped kernel with `_bps` (split-K included) and the 2 x 2-wave alternatives
        let s = g1250_mx_gemm_ps_plan("mxfp8", 4, 4096, 7168, 256).unwrap();
        let sh = g1250_gemm_config("mxfp8", 4, 4096, 7168, 256).unwrap();
        assert_eq!(s.kernel, format!("{}_bps", sh.kernel));
        assert!(!s.persistent && s.splits == sh.splits && s.reduce == sh.reduce, "{s:?}");
        let mm = g1250_mx_gemm_ps_plan("a8w4", 128, 7168, 7168, 256).unwrap();
        assert!(mm.kernel.ends_with("_bps") && !mm.alternatives.is_empty(), "{mm:?}");
        assert!(mm.alternatives.iter().all(|a| a.contains("w4") && a.ends_with("_bps")));
        assert!(g1250_mx_gemm_ps_plan("bf16", 128, 512, 512, 256).is_none() && g1250_mx_gemm_ps_plan("mxfp8", 4096, 100, 7168, 256).is_none());
    }

    #[test]
    fn the_opt_in_fast_bmm_plan() {
        // FlyDSL's tile rule: minimal last-round tail, then the M tile nearest m, then the widest N tile
        let p = g1250_bmm_fast_plan("mxfp8", 128, 64, 128, 512, 256).unwrap();
        assert_eq!(p.kernel, "bmm_a8w8_mxfp8_g1250_64x64_r4_bps");
        assert_eq!((p.tile, p.grid, p.workgroups, p.rounds), ((64, 64), (2, 1, 128), 256, 1));
        // 3 K slots: the 3-slot ring; fewer: no fast form
        assert!(g1250_bmm_fast_plan("mxfp8", 64, 32, 512, 384, 256).unwrap().kernel.ends_with("_r3_bps"));
        assert!(g1250_bmm_fast_plan("mxfp8", 64, 32, 512, 128, 256).is_none() && g1250_bmm_fast_plan("bf16", 128, 64, 128, 512, 256).is_none());
        // the shipped rule is untouched
        assert_eq!(g1250_bmm_kernel("mxfp8", 128, 64, 128, 512).unwrap(), "bmm_a8w8_mxfp8_g1250_64x128_k4");
    }
}
