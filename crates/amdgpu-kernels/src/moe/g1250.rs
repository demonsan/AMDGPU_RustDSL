//! The gfx1250 MoE kernel families (docs/g1250-moe-mhc.md), instantiated from the composable stage library `amdgpu_stage::g1250_moe` (+ the row stages of
//! `g1250_rows` and the TDM + WMMA GEMM stages of `gemm::tdm_mx`):
//!
//! * #14 `moe_fused_gate_g1250_sqrtsoftplus_e<E>_k<K>[_dualbias]` (DSv4 `sqrt(softplus)` gate, `E` in {128, 256, 384, 512}, `K` in 1..=8; 2 rows per wave32, 16 lanes per row) and
//!   `moe_fused_gate_g1250_sigmoid_e<E>_g<G>_tg<TG>_k<K>` (the wave32 port of the grouped `noaux_tc` gate, `G` in {8, 16}).
//!   ABI (kernarg byte offsets): scores @0 (bf16 `[M, E]`), bias @8 (bf16 `[E]`), [bias_alt @16 (bf16 `[E]`), alt_mask @24 (i32 `[M]`) in `_dualbias`], then weights (f32 `[M, K]`), ids (i32 `[M, K]`),
//!   `M` (i32), `routed_scale` (f32). Output weight `routed_scale * s / sum(s of the chosen K)`; ties go to the lowest expert index.
//! * #15 `moe_sorting_g1250_e<E>_k<K>_m<BM>_x<N>`: the same sort over `N` independent CTAs without any cross-CTA exchange, see [`super::sort2`]; `moe_sorting_g1250_e<E>_k<K>_m<BM>_mcta[<N>]` (opt-in): over `N` co-resident CTAs, see [`super::mcta`]; and
//!   `moe_sorting_g1250_e<E>_k<K>_b<BM>` (the 1024-thread counting sort of `moe_sorting_e<E>_k<K>_b<BM>` over declared `LdsPlan` tiles `A`, `S0`, `C`, `WT`: a two-level wave32 DPP scan, per-lane dummy slots for the masked atomics; same ABI and outputs) and
//!   `moe_quant_scatter_g1250_{mxfp8,mxfp4}_k<K>_d<D>`: for every routed slot `p` of the padded list the token row `sorted_token_ids[p] & 0x00ff_ffff` is gathered, MX 1x32 quantized
//!   (E8M0, natural scale layout; `_ssh`: the K-shuffled layout `[rows / 32][D / 128][32][4]` of the `_ssh` grouped GEMMs) and written CONTIGUOUSLY (`sorted_x [rows, D]`, `sorted_scale [rows, D / 32]`) so the grouped stage 1 reads plain 2-D TDM tiles. Padding slots
//!   (token >= M) quantize zeros. ABI: x @0 (bf16 `[M, D]`), sorted_ids @8, num_valid @16, sorted_x @24, sorted_scale @32, M @40 (i32), rows @44 (i32, the allocated sorted rows); `D % 256 == 0`.
//! * #16 / #17 `grouped_moe_stage1_g1250_*` / `grouped_moe_stage2_g1250_*` (`grouped` below) and `moe_gather_reduce_g1250_k<K>_d<D>[_shared]` (the K expert outputs of a token summed in FP32
//!   + the optional shared expert output).

use amdgpu_dsl::{CachePolicy, CmpPred, CmpTy, DType, Ext, FnBuilder, Function, MemTy, Op, Opnd, ValueId};
use amdgpu_stage::g1250_moe::*;
use amdgpu_stage::g1250_rows::*;
use amdgpu_stage::stage::{compose, StageInst};
use amdgpu_tile::mx::{MxDtype, ScaleLayout};
use amdgpu_tile::shared::{Layout, Shared};
use amdgpu_tile::{ev, LdsPlan};

use crate::rows::g1250::{desc_rows, desc_vec, rows_ext};

pub mod grouped;

/// The kernel `name` (None: not a name of this family). The route sort, the quantizing scatter and the combine run under the reordering list scheduler (their per-key / per-route chains of dependent instructions interleave: MI450 `M`, `E = 48`, `K = 6`, `D = 5120`).
pub fn by_name(name: &str) -> Option<Function> {
    let mut f = by_name_unscheduled(name)?;
    if ["moe_sorting_g1250_", "moe_sort_quant_scatter_g1250_", "moe_quant_scatter_g1250_", "moe_gather_reduce_g1250_"].iter().any(|p| name.starts_with(p)) {
        f.sched_opts = Some("reorder".into());
    }
    Some(f)
}

fn by_name_unscheduled(name: &str) -> Option<Function> {
    if let Some(rest) = name.strip_prefix("moe_fused_gate_g1250_") {
        return gate_by_name(name, rest);
    }
    // `moe_sort_quant_scatter_g1250_e<E>_k<K>_m<BM>_x<N>_{mxfp8,mxfp4}_d<D>[_ssh][_w<W>]`: the `_x<N>` sort with the `_np` quantizing scatter fused in (`moe::sort2`)
    if name.starts_with("moe_sort_quant_scatter_g1250_") {
        return super::sort2::fused_by_name(name);
    }
    // `moe_sorting_g1250_e<E>_k<K>_m<BM>_mcta[<N>]`: the opt-in single-launch multi-CTA sort (`moe::mcta`)
    if name.starts_with("moe_sorting_g1250_e") && name.contains("_mcta") {
        return super::mcta::by_name(name);
    }
    // `moe_sorting_g1250_e<E>_k<K>_m<BM>_x<N>`: the single-launch no-exchange multi-CTA sort (`moe::sort2`)
    if name.starts_with("moe_sorting_g1250_e") && name.contains("_x") && name.contains("_m") {
        return super::sort2::by_name(name);
    }
    if let Some(rest) = name.strip_prefix("moe_sorting_g1250_e") {
        let (e, rest) = rest.split_once("_k")?;
        let (k, bm) = rest.split_once("_b")?;
        let (e, k, bm): (i64, i64, i64) = (e.parse().ok()?, k.parse().ok()?, bm.parse().ok()?);
        return ((8..=512).contains(&e) && (1..=16).contains(&k) && [16, 32, 64, 128].contains(&bm)).then(|| super::moe_sorting_plan(name, e, k, bm));
    }
    if let Some(rest) = name.strip_prefix("moe_quant_scatter_g1250_") {
        let (t, rest) = rest.split_once("_k")?;
        let dtype = match t {
            "mxfp8" => MxDtype::Fp8E4m3,
            "mxfp4" => MxDtype::Fp4E2m1,
            _ => return None,
        };
        // `_ssh`: the E8M0 scales in the K-shuffled layout `[rows / 32][D / 128][32][4]` of the `_ssh` grouped GEMMs (`MxGemmCfg::sshuf`; the allocated rows a multiple of 32)
        // `_w<N>` (N in 2 | 4 | 8): N waves per row (`8 / N` rows per CTA): the row's 20 chunk steps shared, a shorter latency chain per row (small M)
        let (rest, waves) = match rest.rsplit_once("_w") {
            Some((r, n)) if matches!(n, "2" | "4" | "8") => (r, n.parse::<u32>().ok()?),
            _ => (rest, 1),
        };
        // `_np`: the padding slots (token >= M) are NOT written (their rows of `sorted_x` / `sorted_scale` keep whatever they held: they only feed output rows the stage 2 store drops)
        let (rest, np) = match rest.strip_suffix("_np") {
            Some(r) => (r, true),
            None => (rest, false),
        };
        let (rest, ssh) = match rest.strip_suffix("_ssh") {
            Some(r) => (r, true),
            None => (rest, false),
        };
        let (k, d) = rest.split_once("_d")?;
        let (k, d): (u32, u32) = (k.parse().ok()?, d.parse().ok()?);
        return ((1..=16).contains(&k) && d % 256 == 0 && (256..=32768).contains(&d)).then(|| build_quant_scatter(name, dtype, k, d, ssh, np, waves));
    }
    if let Some(rest) = name.strip_prefix("moe_gather_reduce_g1250_k") {
        let (rest, idx) = match rest.strip_suffix("_idx") {
            Some(r) => (r, true),
            None => (rest, false),
        };
        let (rest, shared) = match rest.strip_suffix("_shared") {
            Some(r) => (r, true),
            None => (rest, false),
        };
        let (k, d) = rest.split_once("_d")?;
        let (k, d): (u32, u32) = (k.parse().ok()?, d.parse().ok()?);
        return ((1..=16).contains(&k) && d % 8 == 0 && (8..=65536).contains(&d))
            .then(|| if idx { build_gather_reduce_idx(name, k, d, shared) } else { build_gather_reduce(name, k, d, shared) });
    }
    grouped::by_name(name)
}

// ------------------------------------------------------------------------------------------------------------------------------ #14 the gate

fn gate_by_name(name: &str, rest: &str) -> Option<Function> {
    let num = |s: &str| s.parse::<u32>().ok();
    // `e256_g8_k8_4r[_sigmoid][_w<N>]`: the 4-rows-per-wave grouped gate (8 lanes per row, 32 experts per lane), N waves per CTA (1 | 2 | 4 | 8, default 1)
    if let Some(r) = rest.strip_prefix("e256_g8_k8_4r") {
        let (r, waves) = match r.rsplit_once("_w") {
            Some((r, n)) => (r, n.parse::<u32>().ok().filter(|n| [1, 2, 4, 8].contains(n))?),
            None => (r, 1),
        };
        let sigmoid = match r {
            "" => false,
            "_sigmoid" => true,
            _ => return None,
        };
        return Some(build_gate_4r(name, GateCfg::fast_4r(sigmoid), waves));
    }
    // `e256_g8_k8_1w[_sigmoid][_r8]`: the 1-wave-per-row grouped gate (opt-in; `dispatch::g1250_moe_gate_fast_plan`)
    if let Some(r) = rest.strip_prefix("e256_g8_k8_1w") {
        // `_r<N>`: N token rows per CTA (N wave32, 2 | 4 | 8 | 16 | 32), no suffix = 1
        let (r, rows) = match r.rsplit_once("_r") {
            Some((r, n)) => (r, n.parse::<u32>().ok().filter(|n| [2, 4, 8, 16, 32].contains(n))?),
            None => (r, 1),
        };
        let sigmoid = match r {
            "" => false,
            "_sigmoid" => true,
            _ => return None,
        };
        return Some(build_gate_1w(name, GateCfg::fast_1w(sigmoid), rows));
    }
    let cfg = if let Some(r) = rest.strip_prefix("sqrtsoftplus_e") {
        let (r, dual) = match r.strip_suffix("_dualbias") {
            Some(r) => (r, true),
            None => (r, false),
        };
        let (e, k) = r.split_once("_k")?;
        GateCfg::sqrtsoftplus(num(e)?, num(k)?, dual)?
    } else if let Some(r) = rest.strip_prefix("sigmoid_e") {
        let (e, r) = r.split_once("_g")?;
        let (g, r) = r.split_once("_tg")?;
        let (tg, k) = r.split_once("_k")?;
        GateCfg::sigmoid(num(e)?, num(g)?, num(tg)?, num(k)?)?
    } else {
        return None;
    };
    Some(build_gate(name, cfg))
}

fn mmax_rows(row_bytes: i64) -> i64 {
    crate::rows::g1250::mmax_for(row_bytes).min(1 << 24)
}

fn build_gate(name: &str, cfg: GateCfg) -> Function {
    let (e, k) = (cfg.e as i64, cfg.k as i64);
    let mut fb = FnBuilder::new(name, GATE_THREADS);
    let b = &mut fb;
    // ABI
    let mut at = 0u32;
    let mut ptr = |b: &mut FnBuilder, n: &str| {
        b.arg(n, DType::Ptr, at, 8);
        at += 8;
        at - 8
    };
    let o_s = ptr(b, "scores");
    let o_b = ptr(b, "bias");
    let (o_ba, o_alt) = if cfg.dual_bias() { (Some(ptr(b, "bias_alt")), Some(ptr(b, "alt_mask"))) } else { (None, None) };
    let o_w = ptr(b, "weights");
    let o_i = ptr(b, "ids");
    let o_m = at;
    b.arg("m", DType::I32, o_m, 4);
    b.arg("routed_scale", DType::F32, o_m + 4, 4);
    let rpc = cfg.rows_per_cta() as i64;
    b.ka_range(o_m, 1, mmax_rows(2 * e).min(mmax_rows(4 * k)));
    b.grid_is(0, Ext::ka(o_m).ceil_div(rpc));
    b.arg_tensor("scores", rows_ext(o_m, 2 * e));
    b.arg_tensor("bias", Ext::c(2 * e));
    if let (Some(_), Some(_)) = (o_ba, o_alt) {
        b.arg_tensor("bias_alt", Ext::c(2 * e));
        b.arg_tensor("alt_mask", rows_ext(o_m, 4));
    }
    b.arg_tensor("weights", rows_ext(o_m, 4 * k));
    b.arg_tensor("ids", rows_ext(o_m, 4 * k));
    let kp = |b: &mut FnBuilder, o: u32| b.let_(Op::KernargPtr { offset: o });
    let (p_s, p_b, p_w, p_i) = (kp(b, o_s), kp(b, o_b), kp(b, o_w), kp(b, o_i));
    let (p_ba, p_alt) = (o_ba.map(|o| kp(b, o)), o_alt.map(|o| kp(b, o)));
    let m = b.let_(Op::KernargI32 { offset: o_m });
    let rscale = b.let_(Op::KernargF32 { offset: o_m + 4 });
    let cx = GateCtx::new(b, cfg, m);
    let r_s = desc_rows(b, p_s, m, 2 * e);
    let r_w = desc_rows(b, p_w, m, 4 * k);
    let r_i = desc_rows(b, p_i, m, 4 * k);
    let r_b = desc_vec(b, p_b, 2 * e);
    let r_ba = p_ba.map(|p| desc_vec(b, p, 2 * e));
    let r_alt = p_alt.map(|p| desc_rows(b, p, m, 4));
    let (ld, load) = moe_gate_load_stage(b, &cx, r_s, r_b, r_ba, r_alt);
    ld.emit(b);
    let (sc_i, scores) = moe_gate_score_stage(b, &cx, &load);
    sc_i.emit(b);
    let excluded = match cfg.mode {
        GateMode::Sigmoid { .. } => {
            let (gm, ex) = moe_gate_group_mask_stage(b, &cx, &scores);
            gm.emit(b);
            Some(ex)
        }
        _ => None,
    };
    let (tk, sel) = moe_gate_topk_stage(b, &cx, &scores, excluded.as_ref());
    tk.emit(b);
    moe_gate_store_stage(b, &cx, &sel, rscale, r_w, r_i).emit(b);
    fb.finish()
}

/// `moe_fused_gate_g1250_e256_g8_k8_4r[_sigmoid][_w<N>]`: 4 token rows per wave32 (8 lanes per row, one group of 32 experts per lane), `waves` waves = `4 waves` rows per CTA, the `s` values staged in a per-wave
/// LDS region. ABI as the non-dual gate: scores @0, bias @8, weights @16, ids @24, `M` @32, `routed_scale` @36.
fn build_gate_4r(name: &str, cfg: GateCfg, waves: u32) -> Function {
    let (e, k) = (cfg.e as i64, cfg.k as i64);
    let mut fb = FnBuilder::new(name, 32 * waves);
    let b = &mut fb;
    for (i, n) in ["scores", "bias", "weights", "ids"].iter().enumerate() {
        b.arg(n, DType::Ptr, 8 * i as u32, 8);
    }
    let o_m = 32u32;
    b.arg("m", DType::I32, o_m, 4);
    b.arg("routed_scale", DType::F32, o_m + 4, 4);
    b.ka_range(o_m, 1, mmax_rows(2 * e).min(mmax_rows(4 * k)));
    b.grid_is(0, Ext::ka(o_m).ceil_div(4 * waves as i64));
    b.arg_tensor("scores", rows_ext(o_m, 2 * e));
    b.arg_tensor("bias", Ext::c(2 * e));
    b.arg_tensor("weights", rows_ext(o_m, 4 * k));
    b.arg_tensor("ids", rows_ext(o_m, 4 * k));
    let mut lds = LdsPlan::new();
    let sdata = lds.private("GATE_S", GATE4R_LDS_PER_WAVE, waves, &[]);
    lds.commit(b);
    let kp = |b: &mut FnBuilder, o: u32| b.let_(Op::KernargPtr { offset: o });
    let (p_s, p_b, p_w, p_i) = (kp(b, 0), kp(b, 8), kp(b, 16), kp(b, 24));
    let m = b.let_(Op::KernargI32 { offset: o_m });
    let rscale = b.let_(Op::KernargF32 { offset: o_m + 4 });
    let (cx, wave, rw) = GateCtx::new_4r(b, cfg, m, waves);
    let r_s = desc_rows(b, p_s, m, 2 * e);
    let r_w = desc_rows(b, p_w, m, 4 * k);
    let r_i = desc_rows(b, p_i, m, 4 * k);
    let r_b = desc_vec(b, p_b, 2 * e);
    let (ld, load) = moe_gate_load_stage(b, &cx, r_s, r_b, None, None);
    ld.emit(b);
    let (sc_i, scores) = moe_gate_score_stage(b, &cx, &load);
    sc_i.emit(b);
    let (gm, ex) = moe_gate4r_group_mask_stage(b, &cx, &scores);
    gm.emit(b);
    let (tk, sel) = moe_gate4r_topk_stage(b, &cx, &scores, &ex, &sdata, wave, rw);
    tk.emit(b);
    moe_gate4r_store_stage(b, &cx, &sel, rscale, r_w, r_i).emit(b);
    fb.finish()
}

/// `moe_fused_gate_g1250_e256_g8_k8_1w[_sigmoid][_r8]`: ONE wave32 per token row (`rows_per_cta` = 8 waves = 8 rows per CTA with `_r8`, else 1), 4 lanes (one DPP quad) per expert group, 8 experts per lane;
/// no LDS, no barrier. ABI as the non-dual gate: scores @0, bias @8, weights @16, ids @24, `M` @32, `routed_scale` @36.
fn build_gate_1w(name: &str, cfg: GateCfg, rows_per_cta: u32) -> Function {
    let (e, k) = (cfg.e as i64, cfg.k as i64);
    let mut fb = FnBuilder::new(name, 32 * rows_per_cta);
    let b = &mut fb;
    for (i, n) in ["scores", "bias", "weights", "ids"].iter().enumerate() {
        b.arg(n, DType::Ptr, 8 * i as u32, 8);
    }
    let o_m = 32u32;
    b.arg("m", DType::I32, o_m, 4);
    b.arg("routed_scale", DType::F32, o_m + 4, 4);
    b.ka_range(o_m, 1, mmax_rows(2 * e).min(mmax_rows(4 * k)));
    b.grid_is(0, Ext::ka(o_m).ceil_div(rows_per_cta as i64));
    b.arg_tensor("scores", rows_ext(o_m, 2 * e));
    b.arg_tensor("bias", Ext::c(2 * e));
    b.arg_tensor("weights", rows_ext(o_m, 4 * k));
    b.arg_tensor("ids", rows_ext(o_m, 4 * k));
    let kp = |b: &mut FnBuilder, o: u32| b.let_(Op::KernargPtr { offset: o });
    let (p_s, p_b, p_w, p_i) = (kp(b, 0), kp(b, 8), kp(b, 16), kp(b, 24));
    let m = b.let_(Op::KernargI32 { offset: o_m });
    let rscale = b.let_(Op::KernargF32 { offset: o_m + 4 });
    let cx = GateCtx::new_1w(b, cfg, m, rows_per_cta);
    let r_s = desc_rows(b, p_s, m, 2 * e);
    let r_w = desc_rows(b, p_w, m, 4 * k);
    let r_i = desc_rows(b, p_i, m, 4 * k);
    let r_b = desc_vec(b, p_b, 2 * e);
    let (ld, load) = moe_gate_load_stage(b, &cx, r_s, r_b, None, None);
    ld.emit(b);
    let (sc_i, scores) = moe_gate_score_stage(b, &cx, &load);
    sc_i.emit(b);
    let (gm, ex) = moe_gate1w_group_mask_stage(b, &cx, &scores);
    gm.emit(b);
    let (tk, sel) = moe_gate1w_topk_stage(b, &cx, &scores, &ex);
    tk.emit(b);
    moe_gate1w_store_stage(b, &cx, &sel, rscale, r_w, r_i).emit(b);
    fb.finish()
}

// ------------------------------------------------------------------------------------------------------------------------------ #15 the quantizing scatter

fn build_quant_scatter(name: &str, dtype: MxDtype, _k: u32, d: u32, ssh: bool, np: bool, waves: u32) -> Function {
    let n = d;
    let cfg = MxCfg::new(dtype, if ssh { ScaleLayout::KShuffled } else { ScaleLayout::Natural });
    let geom = RowGeom::row(n, waves);
    let qrow = crate::rows::g1250::q_row_bytes(dtype, n);
    let mut fb = FnBuilder::new(name, ROW_THREADS);
    let b = &mut fb;
    for (i, nm) in ["x", "sorted_ids", "num_valid", "sorted_x", "sorted_scale"].iter().enumerate() {
        b.arg(nm, DType::Ptr, 8 * i as u32, 8);
    }
    b.arg("m", DType::I32, 40, 4);
    b.arg("rows", DType::I32, 44, 4);
    let mmax = mmax_rows(2 * n as i64);
    b.ka_range(40, 1, mmax);
    b.ka_range(44, 1, mmax_rows(qrow.max(2 * n as i64)));
    b.grid_is(0, Ext::ka(44).ceil_div(geom.rows_per_cta() as i64));
    b.arg_tensor("x", rows_ext(40, 2 * n as i64));
    b.arg_tensor("sorted_ids", rows_ext(44, 4));
    b.arg_tensor("num_valid", Ext::c(8));
    b.arg_tensor("sorted_x", rows_ext(44, qrow));
    let scale_ext = if ssh { Ext::ka(44).ceil_div(32) * Ext::c(32 * (n as i64 / 32)) } else { rows_ext(44, n as i64 / 32) };
    b.arg_tensor("sorted_scale", scale_ext);
    let kp = |b: &mut FnBuilder, o: u32| b.let_(Op::KernargPtr { offset: o });
    let (p_x, p_ids, p_nv, p_q, p_s) = (kp(b, 0), kp(b, 8), kp(b, 16), kp(b, 24), kp(b, 32));
    let m = b.let_(Op::KernargI32 { offset: 40 });
    let rows = b.let_(Op::KernargI32 { offset: 44 });
    let mut cx = RowCtx::row_mode(b, geom, rows);
    // the routed slot -> its token (every lane of the wave reads the same dword)
    let r_ids = desc_rows(b, p_ids, rows, 4);
    let r_nv = desc_vec(b, p_nv, 8);
    let (tok, ok, live, ok_u) = {
        let off = b.bind_i32(ev(cx.row) << 2);
        let f = b.buffer_load_f32(r_ids, off, 0i32, 0);
        let sid = b.bitcast_i32(f);
        let tok = b.bind_i32(ev(sid) & 0x00ff_ffff);
        let z = b.c_i32(0);
        let nvf = b.buffer_load_f32(r_nv, z, 0i32, 0);
        let nv = b.bitcast_i32(nvf);
        let ok = b.cmp(CmpPred::Lt, CmpTy::I32, cx.row, nv);
        // (the wave-uniform forms for the `_np` branches: every lane of the wave reads the same dword)
        let (tok_u, row_u, nv_u) = (b.read_first_lane(tok), b.read_first_lane(cx.row), b.read_first_lane(nv));
        let live = b.cmp(CmpPred::Lt, CmpTy::I32, tok_u, m);
        let ok_u = b.cmp(CmpPred::Lt, CmpTy::I32, row_u, nv_u);
        (tok, ok, live, ok_u)
    };
    // the loads read the token's row (rows of padding slots, token >= M, read zeros past the descriptor); the stores go to the slot's row (slots past the padded total are masked)
    let mut cxl = cx;
    cxl.row = tok;
    cx.row_ok = Some(ok);
    let r_x = desc_rows(b, p_x, m, 2 * n as i64);
    let s_rows = if ssh { b.bind_i32((ev(rows) + 31).lshr(5) << 5) } else { rows };
    let dst = MxDst { q: desc_rows(b, p_q, rows, qrow), s: desc_rows(b, p_s, s_rows, n as i64 / 32) };
    if np {
        // a wave (one row) whose slot is padding (token >= M) or past the total does nothing
        b.begin_if(live);
        b.begin_if(ok_u);
    }
    let (ld, x) = row_load_bf16_stage(b, &cxl, "x", RowSrc::Buffer { rsrc: r_x }, 2 * n as i64, 0, CachePolicy::NONE);
    ld.emit(b);
    let (q, mx) = mx_quant_stage(b, &cx, &MxIn::Bf16(x), cfg, false);
    let st = mx_store_stage(b, &cx, &mx, dst, cfg, CachePolicy::NONE, false);
    let spec: Vec<(usize, usize, usize)> = [&q, &st].iter().map(|i| step_spec(i, geom.steps())).collect();
    let (w, _) = compose("quant_scatter", vec![q, st]);
    w.hoist_consts().order(step_order(&spec)).emit(b);
    if np {
        b.end_if();
        b.end_if();
    }
    fb.finish()
}

// ------------------------------------------------------------------------------------------------------------------------------ the weighted combine

fn build_gather_reduce(name: &str, k: u32, d: u32, shared: bool) -> Function {
    let mut fb = FnBuilder::new(name, GATHER_THREADS);
    let b = &mut fb;
    b.arg("x", DType::Ptr, 0, 8);
    let (o_sh, o_out) = if shared {
        b.arg("shared_out", DType::Ptr, 8, 8);
        (Some(8u32), 16u32)
    } else {
        (None, 8u32)
    };
    b.arg("out", DType::Ptr, o_out, 8);
    let o_m = o_out + 8;
    b.arg("m", DType::I32, o_m, 4);
    let tiles = gather_tiles(d);
    b.ka_range(o_m, 1, 65535);
    b.grid_is(0, Ext::c(tiles as i64));
    b.grid_is(1, Ext::ka(o_m));
    b.arg_tensor("x", Ext::ka(o_m) * Ext::c(2 * (k * d) as i64));
    if shared {
        b.arg_tensor("shared_out", Ext::ka(o_m) * Ext::c(2 * d as i64));
    }
    b.arg_tensor("out", Ext::ka(o_m) * Ext::c(2 * d as i64));
    let p_x = b.let_(Op::KernargPtr { offset: 0 });
    let p_sh = o_sh.map(|o| b.let_(Op::KernargPtr { offset: o }));
    let p_out = b.let_(Op::KernargPtr { offset: o_out });
    let tile = b.let_(Op::WorkgroupIdX);
    let tok = b.let_(Op::WorkgroupIdY);
    let tid = b.let_(Op::WorkitemId);
    let col8 = b.bind_i32(ev(tile) * GATHER_THREADS as i32 + ev(tid));
    let valid = b.cmp(CmpPred::Lt, CmpTy::I32, col8, (d / 8) as i32);
    // descriptors moved to the token's row (64-bit `ptr_mad`: the tensors may exceed 4 GiB)
    let (cx, cs, co) = (b.c_i32((2 * k * d) as i32), b.c_i32(2 * d as i32), b.c_i32(2 * d as i32));
    let px = b.ptr_mad(p_x, tok, cx);
    let r_x = b.buffer_desc(px, 2 * k * d);
    let r_sh = p_sh.map(|p| {
        let ps = b.ptr_mad(p, tok, cs);
        b.buffer_desc(ps, 2 * d)
    });
    let po = b.ptr_mad(p_out, tok, co);
    let r_o = b.buffer_desc(po, 2 * d);
    let (inst, _) = moe_gather_reduce_stage(b, k, d, valid, col8, r_x, r_sh, r_o);
    inst.emit(b);
    fb.finish()
}

fn build_gather_reduce_idx(name: &str, k: u32, d: u32, shared: bool) -> Function {
    let mut fb = FnBuilder::new(name, GATHER_THREADS);
    let b = &mut fb;
    b.arg("x", DType::Ptr, 0, 8);
    b.arg("tok_to_pos", DType::Ptr, 8, 8);
    b.arg("topk_weights", DType::Ptr, 16, 8);
    let (o_sh, o_out) = if shared {
        b.arg("shared_out", DType::Ptr, 24, 8);
        (Some(24u32), 32u32)
    } else {
        (None, 24u32)
    };
    b.arg("out", DType::Ptr, o_out, 8);
    let o_m = o_out + 8;
    let o_rows = o_m + 4;
    b.arg("m", DType::I32, o_m, 4);
    b.arg("rows", DType::I32, o_rows, 4);
    let tiles = gather_tiles(d);
    b.ka_range(o_m, 1, 65535);
    b.ka_range(o_rows, 1, 1 << 22);
    b.grid_is(0, Ext::c(tiles as i64));
    b.grid_is(1, Ext::ka(o_m));
    b.arg_tensor("x", Ext::ka(o_rows) * Ext::c(2 * d as i64));
    b.arg_tensor("tok_to_pos", Ext::ka(o_m) * Ext::c(4 * k as i64));
    b.arg_tensor("topk_weights", Ext::ka(o_m) * Ext::c(4 * k as i64));
    if shared {
        b.arg_tensor("shared_out", Ext::ka(o_m) * Ext::c(2 * d as i64));
    }
    b.arg_tensor("out", Ext::ka(o_m) * Ext::c(2 * d as i64));
    let p_x = b.let_(Op::KernargPtr { offset: 0 });
    let p_t2p = b.let_(Op::KernargPtr { offset: 8 });
    let p_w = b.let_(Op::KernargPtr { offset: 16 });
    let p_sh = o_sh.map(|o| b.let_(Op::KernargPtr { offset: o }));
    let p_out = b.let_(Op::KernargPtr { offset: o_out });
    let m_v = b.let_(Op::KernargI32 { offset: o_m });
    let rows_v = b.let_(Op::KernargI32 { offset: o_rows });
    let tile = b.let_(Op::WorkgroupIdX);
    let tok = b.let_(Op::WorkgroupIdY);
    let tid = b.let_(Op::WorkitemId);
    let col8 = b.bind_i32(ev(tile) * GATHER_THREADS as i32 + ev(tid));
    let valid = b.cmp(CmpPred::Lt, CmpTy::I32, col8, (d / 8) as i32);
    let mk_bytes = b.bind_i32(ev(m_v) * (4 * k as i32));
    let mk_u = b.read_first_lane(mk_bytes);
    let r_t2p = b.buffer_desc_dyn(p_t2p, mk_u);
    let r_w = b.buffer_desc_dyn(p_w, mk_u);
    let co = b.c_i32((2 * d) as i32);
    let r_sh = p_sh.map(|p| {
        let ps = b.ptr_mad(p, tok, co);
        b.buffer_desc(ps, 2 * d)
    });
    let po = b.ptr_mad(p_out, tok, co);
    let r_o = b.buffer_desc(po, 2 * d);
    let (inst, _) = moe_gather_reduce_idx_stage(b, k, d, valid, col8, tok, p_x, rows_v, o_rows, r_t2p, r_w, r_sh, r_o);
    inst.emit(b);
    fb.finish()
}

#[allow(dead_code)]
fn _unused(_: StageInst<'static>, _: Shared, _: Layout, _: LdsPlan, _: Opnd, _: MemTy, _: ValueId) {}
