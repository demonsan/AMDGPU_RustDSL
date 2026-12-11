//! The L1 launch plans of the golden op graphs (`tests/golden/graph_plans/<name>.json` -> `<name>.plan.json`, docs/l1-graph.md §7.2), plus
//! the rule decisions the negative graphs must show. Regenerate a plan after an intended rule change with
//! `amdc graph plan tests/golden/graph_plans/<name>.json > tests/golden/graph_plans/<name>.plan.json`.

use amdgpu_graph::fusion::{plan, ModelGraph, Plan};
use std::path::PathBuf;

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/golden/graph_plans")
}

fn graphs() -> Vec<(String, String)> {
    let mut v: Vec<(String, String)> = std::fs::read_dir(dir())
        .expect("tests/golden/graph_plans")
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().to_string())
        .filter(|n| n.ends_with(".json") && !n.ends_with(".plan.json"))
        .map(|n| (n.trim_end_matches(".json").to_string(), std::fs::read_to_string(dir().join(&n)).unwrap()))
        .collect();
    v.sort();
    v
}

fn plan_of(name: &str) -> Plan {
    let text = std::fs::read_to_string(dir().join(format!("{name}.json"))).unwrap();
    plan(&ModelGraph::from_json_str(&text).unwrap_or_else(|e| panic!("{name}: {e}")))
}

#[test]
fn golden_plans_match() {
    let mut bad = Vec::new();
    for (name, text) in graphs() {
        let got = plan(&ModelGraph::from_json_str(&text).unwrap_or_else(|e| panic!("{name}: {e}"))).to_json().to_string_pretty();
        let want = std::fs::read_to_string(dir().join(format!("{name}.plan.json"))).unwrap_or_default();
        if got != want.replace("\r\n", "\n") {
            bad.push(format!("{name}: plan differs (regenerate with `amdc graph plan tests/golden/graph_plans/{name}.json`):\n{got}"));
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

fn rules(p: &Plan) -> Vec<&str> {
    p.launches.iter().map(|l| l.rule).collect()
}

#[test]
fn fused_rules_fire() {
    for (g, r, k) in [
        ("rmsnorm_quant_fp8", "rmsnorm+quant_token.fp8", "rmsnorm_quant_fp8_n4096"),
        ("rmsnorm_quant_mxfp4", "rmsnorm+quant_mx.fp4", "rmsnorm_quant_mxfp4_bf16_k4096"),
        ("add_rmsnorm", "add+rmsnorm", "add_rmsnorm_bf16_n7168"),
        ("add_rmsnorm_quant_fp8", "add+rmsnorm+quant_token.fp8", "add_rmsnorm_fp8_n4096"),
        ("silu_mul_quant_fp8", "act_mul.silu+quant_token.fp8", "silu_mul_quant_fp8_d4096"),
        ("qknorm_rope", "qknorm+rope", "qknorm_rope_neox_bf16_h32_d128"),
        ("qknorm_rope_kvcache_fp8", "qknorm+rope+kvcache", "qknorm_rope_kvcache_neox_fp8_h8_d128_i64"),
    ] {
        let p = plan_of(g);
        assert_eq!(rules(&p), vec![r], "{g}");
        assert_eq!(p.launches[0].kernels, vec![k.to_string()], "{g}");
        assert!(p.errors.is_empty(), "{g}: {:?}", p.errors);
    }
    let p = plan_of("decoder_layer");
    assert_eq!(rules(&p), vec!["add+rmsnorm+quant_token.fp8", "act_mul.silu+quant_token.fp8"]);
}

#[test]
fn negatives_fall_back_with_a_reason() {
    let p = plan_of("neg_interior_consumer");
    assert_eq!(rules(&p), vec!["rmsnorm", "quant_token", "quant_token"]);
    assert!(p.rejected.iter().any(|r| r.rule == "rmsnorm+quant_token.fp8" && r.why.contains("also read by op quant8")), "{:?}", p.rejected);
    let p = plan_of("neg_interior_output");
    assert_eq!(rules(&p), vec!["rmsnorm", "quant_token"]);
    assert!(p.rejected.iter().any(|r| r.why.contains("graph output")), "{:?}", p.rejected);
    let p = plan_of("neg_unsupported_width");
    assert_eq!(p.launches.iter().map(|l| l.kernels[0].as_str()).collect::<Vec<_>>(), vec!["rmsnorm_bf16_n4104", "quant_token_bf16_fp8_n4104"]);
    assert!(p.rejected.iter().any(|r| r.why.contains("4104")), "{:?}", p.rejected);
    let p = plan_of("neg_fp8_cache_no_scale");
    assert!(p.rejected.iter().any(|r| r.rule == "qknorm+rope+kvcache" && r.why.contains("k_scale")), "{:?}", p.rejected);
    assert_eq!(rules(&p), vec!["qknorm+rope"]);
    assert_eq!(p.errors.len(), 1, "the fp8 cache write alone needs its scales too: {:?}", p.errors);
    let p = plan_of("neg_add_alone");
    assert!(p.launches.is_empty() && p.errors.len() == 1, "{:?}", p);
}

#[test]
fn per_shape_choices_come_from_dispatch() {
    let p = plan_of("moe_topk");
    let bm = amdgpu_graph::dispatch::moe_block_m(256, 8, 128, 2048, 256);
    let moe = p.launches.iter().find(|l| l.rule == "moe_experts").expect("moe launch");
    assert_eq!(moe.kernels[0], format!("moe_sorting_e128_k8_b{bm}"));
    let p = plan_of("attention_prefill");
    let (k, s) = amdgpu_graph::dispatch::bf16_prefill_kernel(1, 8, 2048, 2048, true, 256);
    assert_eq!(p.launches[0].kernels[0], k);
    assert_eq!(p.launches[0].kernels.len(), if s > 1 { 2 } else { 1 });
}
// ---- gfx1250: `plan_for_target` fuses the row / token families with the regime kernels ----

use amdgpu_graph::fusion::canonical::{g1250_op_names, graphs_1250};
use amdgpu_graph::fusion::plan_for_target;

fn plan1250(text: &str) -> Plan {
    plan_for_target(&ModelGraph::from_json_str(text).unwrap_or_else(|e| panic!("{e}\n{text}")), "gfx1250").unwrap()
}

#[test]
fn gfx950_planning_is_unchanged_by_the_target_entry() {
    for (name, text) in graphs() {
        let g = ModelGraph::from_json_str(&text).unwrap();
        assert_eq!(plan_for_target(&g, "gfx950").unwrap(), plan(&g), "{name}");
    }
    assert!(plan_for_target(&ModelGraph::from_json_str("{\"tensors\": {}, \"ops\": []}").unwrap(), "gfx90a").is_err());
}

#[test]
fn the_gfx1250_row_rules_fuse_and_pick_the_regime_kernel() {
    let mut rules_seen = std::collections::BTreeSet::new();
    for text in graphs_1250() {
        let p = plan1250(&text);
        assert!(p.errors.is_empty(), "{:?}\n{text}", p.errors);
        for l in &p.launches {
            rules_seen.insert(l.rule);
            assert!(l.kernels.iter().all(|k| k.contains("_g1250_")), "{:?}", l.kernels);
        }
    }
    for r in ["add+rmsnorm+quant_mx.g1250", "rmsnorm+quant_mx.g1250", "add+rmsnorm.g1250", "act_mul.swiglu_limit+quant_mx.g1250", "dual_rmsnorm+quant_mx.g1250", "qknorm+rope+kvcache.g1250", "qknorm+rope.g1250", "rmsnorm.g1250", "swiglu_limit.g1250"] {
        assert!(rules_seen.contains(r), "{r} never fired: {rules_seen:?}");
    }
    let names = g1250_op_names();
    for k in [
        "add_rmsnorm_quant_mxfp8_g1250_preshuf_n5120_w4_pk_one",
        "add_rmsnorm_quant_mxfp4_g1250_n7168_w2_pk",
        "rmsnorm_quant_mxfp8_g1250_preshuf_n7168_w4_r2_pk_one",
        "add_rmsnorm_bf16_g1250_n5120_w8",
        "dual_rmsnorm_quant_mxfp8_g1250_q1280_kv512_w4_pk_one",
        "dual_rmsnorm_quant_mxfp8_g1250_q1536_kv512_pk",
        "swiglu_limit_quant_mxfp8_g1250_d2304_s",
        "swiglu_limit_quant_mxfp4_g1250_preshuf_d18432_s",
        "qknorm_rope_kvcache_g1250_neox_mxfp4_h1_dn512_dr64",
        "qknorm_rope_kvcache_g1250_gptj_fp8_h16_dn128_dr64",
    ] {
        assert!(names.contains(k), "{k} not planned: {names:?}");
    }
}

#[test]
fn a_kv_cache_write_that_also_writes_values_is_not_fused_on_gfx1250() {
    let text = graphs_1250().into_iter().find(|t| t.contains("kvcache_write") && t.contains("mxfp4")).unwrap().replace("\"latent\": true", "\"latent\": false");
    let p = plan1250(&text);
    assert!(p.rejected.iter().any(|r| r.rule == "qknorm+rope+kvcache.g1250" && r.why.contains("latent")), "{:?}", p.rejected);
}

#[test]
fn the_gfx1250_gemm_rules_fuse_the_epilogues_and_pick_the_regime_kernel() {
    let mut seen = std::collections::BTreeSet::new();
    for text in graphs_1250() {
        let p = plan1250(&text);
        assert!(p.errors.is_empty(), "{:?}\n{text}", p.errors);
        seen.extend(p.launches.iter().map(|l| l.rule));
    }
    for r in ["gemm.g1250", "gemm+bias+add.g1250", "gemm+bias.g1250", "gemm+quant_mx.g1250", "bmm.g1250"] {
        assert!(seen.contains(r), "{r} never fired: {seen:?}");
    }
    let names = g1250_op_names();
    for k in [
        "gemm_a8w8_mxfp8_g1250_32x128_splitk_r3_la",
        "gemm_splitk_reduce_g1250_s8_w8",
        "gemm_a8w8_mxfp8_g1250_128x128_bias_add",
        "gemm_a8w8_mxfp8_g1250_256x256_c4x4_qfp4",
        "gemm_a8w4_mxfp_g1250_32x128_splitk_r3_la",
        "gemm_a4w4_mxfp4_g1250_32x128_r3_la",
        "gemm_a16w16_bf16_g1250_256x128_r3_la",
        "router_gemv_bf16_g1250_n384_k7168",
        "router_gemv_bf16_g1250_n128_k2560_bf16",
        "bmm_a16w16_bf16_g1250_32x128",
        "bmm_a8w8_mxfp8_g1250_128x128",
    ] {
        assert!(names.contains(k), "{k} not planned: {names:?}");
    }
}

/// `Add + RmsNorm + QuantMx(fp8) -> Gemm(mxfp8)` and `Gemm + Bias + Add + RmsNorm + QuantMx(fp4)`: the multi-stage DSv4 sub-graphs plan as the row kernels around the fused GEMM.
#[test]
fn the_dsv4_gemm_subgraphs_plan_end_to_end() {
    let find = |needle: &[&str]| graphs_1250().into_iter().find(|t| needle.iter().all(|n| t.contains(n))).unwrap();
    let p = plan1250(&find(&["\"proj\"", "\"res\"", "\"quant_mx\"", "\"mxfp8\"", "[2, 5120]"]));
    assert_eq!(rules(&p), vec!["add+rmsnorm+quant_mx.g1250", "gemm.g1250"], "{p:?}");
    assert_eq!(p.launches[1].kernels, vec!["gemm_a8w8_mxfp8_g1250_32x128_splitk_r3_la".to_string(), "gemm_splitk_reduce_g1250_s8_w8".to_string()]);
    assert_eq!(p.launches[1].workspaces.len(), 1);
    let p = plan1250(&find(&["\"bias\"", "\"mxfp4\"", "[128, 5120]", "\"norm\""]));
    assert_eq!(rules(&p), vec!["gemm+bias+add.g1250", "rmsnorm+quant_mx.g1250"], "{p:?}");
    assert_eq!(p.launches[0].kernels, vec!["gemm_a8w8_mxfp8_g1250_128x128_bias_add".to_string()]);
    assert!(p.launches[1].kernels[0].starts_with("rmsnorm_quant_mxfp4_g1250_"), "{:?}", p.launches[1].kernels);
    // an unsupported shape is reported with its reason, not planned
    let bad = find(&["\"proj\"", "\"kind\": \"bf16\"", "[2, 7168]"]).replace("1536", "1500");
    let p = plan1250(&bad);
    assert!(p.errors.iter().any(|(_, why)| why.contains("outside the gfx1250 kernels")), "{:?}", p.errors);
}

/// The MLA families (docs/g1250-mla-v4.md): decode (dense / sparse / 2-source, single / split + reduce / multi-tile), prefill, compressed KV.
#[test]
fn the_gfx1250_mla_rules_plan_decode_prefill_and_compress() {
    let mut seen = std::collections::BTreeSet::new();
    for text in graphs_1250() {
        let p = plan1250(&text);
        assert!(p.errors.is_empty(), "{:?}\n{text}", p.errors);
        seen.extend(p.launches.iter().map(|l| l.rule));
    }
    for r in ["mla_decode.g1250", "mla_prefill.g1250", "compress_kv.g1250"] {
        assert!(seen.contains(r), "{r} never fired: {seen:?}");
    }
    let names = g1250_op_names();
    for k in [
        "mla_decode_g1250_qh16_kvsplit",
        "mla_reduce_g1250_d512_s16",
        "mla_decode_g1250_qh16",
        "mla_decode_g1250_qh8_kvsplit",
        "mla_decode_g1250_qh32_ih_kvsplit",
        "mla_decode_g1250_qh128_ih_kvsplit",
        "mla_decode_sparse_g1250_qh16_kvsplit",
        "mla_decode_sparse_g1250_qh64_ih_tdm_2src_kvsplit",
        "mla_prefill_g1250_a8w8_m32x8",
        "mla_prefill_g1250_bf16_m32x8_causal_sparse",
        "fused_compress_kv_g1250_r4_d512_bf16",
        "fused_compress_kv_g1250_r2_d512_fp8",
    ] {
        assert!(names.contains(k), "{k} not planned: {names:?}");
    }
    // a split decode is two launch steps through the partial workspaces
    let text = graphs_1250().into_iter().find(|t| t.contains("\"mla_attention\"") && t.contains("[1, 16, 576]") && t.contains("[1, 256]")).unwrap();
    let p = plan1250(&text);
    let l = &p.launches[0];
    assert_eq!((l.kernels.len(), l.workspaces.len(), l.steps.len()), (2, 2, 2), "{l:?}");
    assert_eq!(l.workspaces[0], ("mla_po".to_string(), 1 * 16 * 16 * 512 * 4));
}

/// The DSA indexer families (docs/g1250-indexer.md): paged MQA logits (S / M / L), per-row top-K (exact / `_fast`), argmax, rotate + MX quantization with the inverse RoPE fused, and the end-to-end
/// indexer -> sparse MLA decode sub-graph.
#[test]
fn the_gfx1250_indexer_rules_plan_the_dsa_families() {
    let mut seen = std::collections::BTreeSet::new();
    for text in graphs_1250() {
        let p = plan1250(&text);
        assert!(p.errors.is_empty(), "{:?}\n{text}", p.errors);
        seen.extend(p.launches.iter().map(|l| l.rule));
    }
    for r in ["paged_mqa_logits.g1250", "topk_per_row.g1250", "argmax.g1250", "rotate_quant.g1250", "rope_inverse+rotate_quant.g1250"] {
        assert!(seen.contains(r), "{r} never fired: {seen:?}");
    }
    let names = g1250_op_names();
    for k in [
        "paged_mqa_logits_g1250_fp8_h64_d128_s",
        "paged_mqa_logits_g1250_mxfp4_h32_d128_s",
        "paged_mqa_logits_g1250_mxfp4_h16_d128_s",
        "topk_per_row_g1250_decode_f32_k512_reg8x256",
        "topk_per_row_g1250_decode_f32_k2048",
        "topk_per_row_g1250_prefill_f32_k1024_reg4",
        "topk_per_row_g1250_plain_f32_k128_reg1",
        "argmax_bf16_g1250_v129280",
        "rotate_quant_g1250_mxfp8_h64_d128_s",
        "rotate_quant_g1250_mxfp4_h32_d128_invrope_s",
        "rotate_quant_g1250_mxfp4_h1_d128",
        "rotate_quant_g1250_mxfp8_h16_d128_invrope_s",
    ] {
        assert!(names.contains(k), "{k} not planned: {names:?}");
    }
    // the Small launch splits the context over grid y: 64 pages -> 32 chunks of 2 pages on the 256-WGP machine
    let text = graphs_1250().into_iter().find(|t| t.contains("\"paged_mqa_logits\"") && t.contains("[1, 64, 128]") && t.contains("[1, 4096]")).unwrap();
    let l = &plan1250(&text).launches[0];
    assert_eq!(l.kernels, vec!["paged_mqa_logits_g1250_fp8_h64_d128_s".to_string()]);
    assert!(l.params.iter().any(|(k, v)| k == "chunks" && v.int() == Some(32)), "{:?}", l.params);
    // the end-to-end sub-graph: inverse RoPE + rotate + MXFP4 quantization -> paged MQA logits -> top-1024 -> the sparse MLA decode
    let text = graphs_1250().into_iter().find(|t| t.contains("\"paged_mqa_logits\"") && t.contains("\"mla_attention\"") && t.contains("[1, 1024]")).unwrap();
    let p = plan1250(&text);
    assert!(p.errors.is_empty(), "{:?}", p.errors);
    assert_eq!(rules(&p), vec!["rope_inverse+rotate_quant.g1250", "paged_mqa_logits.g1250", "topk_per_row.g1250", "mla_decode.g1250"], "{p:?}");
    assert_eq!(p.launches[0].kernels, vec!["rotate_quant_g1250_mxfp4_h64_d128_invrope_s".to_string()]);
    assert_eq!(p.launches[1].kernels, vec!["paged_mqa_logits_g1250_mxfp4_h64_d128_s".to_string()]);
    assert_eq!(p.launches[2].kernels, vec!["topk_per_row_g1250_decode_f32_k1024_reg4".to_string()]);
    assert!(p.launches[3].kernels[0].starts_with("mla_decode_sparse_g1250_qh16"), "{:?}", p.launches[3].kernels);
    // a rope that is not the inverse does not fuse into the rotate kernel
    let fwd = text.replace(", \"inverse\": true", "");
    let p = plan1250(&fwd);
    assert!(p.rejected.iter().any(|r| r.rule == "rope_inverse+rotate_quant.g1250" && r.why.contains("INVERSE")), "{:?}", p.rejected);
}

#[test]
fn the_gfx1250_moe_and_mhc_rules_plan_and_pick_the_regime_kernels() {
    use amdgpu_graph::fusion::canonical::graphs_1250_moe_mhc;
    let mut seen = std::collections::BTreeSet::new();
    let mut rejected = Vec::new();
    for text in graphs_1250_moe_mhc() {
        let p = plan1250(&text);
        assert!(p.errors.is_empty(), "{:?}\n{text}", p.errors);
        rejected.extend(p.rejected.iter().map(|r| format!("{}: {}", r.rule, r.why)));
        for l in &p.launches {
            seen.insert(l.rule);
        }
    }
    for r in ["hc_sinkhorn_mix+rmsnorm+quant_mx.g1250", "hc_sinkhorn_mix.g1250", "moe_gate.g1250", "fused_moe.g1250"] {
        assert!(seen.contains(r), "{r} never fired: {seen:?}\nrejected: {rejected:?}");
    }
    let names = g1250_op_names();
    for k in [
        "moe_fused_gate_g1250_sqrtsoftplus_e256_k8",
        "moe_fused_gate_g1250_sqrtsoftplus_e384_k6_dualbias",
        "moe_fused_gate_g1250_sigmoid_e384_g16_tg8_k6",
        "moe_sort_quant_scatter_g1250_e256_k8_m16_x256_mxfp8_d7168_w4",
        "moe_sort_quant_scatter_g1250_e256_k8_m32_x256_mxfp4_d5120_ssh_w4",
        "grouped_moe_stage1_g1250_a8w4_bm16_d7168_i2048_qfp8_k2_bps_opt_r3",
        "grouped_moe_stage2_g1250_a8w4_bm16_i2048_d7168_k2_bps_opt_r3",
        "grouped_moe_stage2_g1250_a8w4_bm32_i2048_d7168_bps_ssh_opt_w14_r3_n256_nt_xr_a14",
        "grouped_moe_stage1_g1250_a4w4_bm64_d5120_i2304_qfp4_bps_ssh_rs_f4_opt_w14_r3_n256_xr_a14",
        "grouped_moe_stage1_g1250_a4w4_bm128_d5120_i2304_qfp4_bps_ssh_rs_f4_opt_w4_r3_xr_a14",
        "moe_gather_reduce_g1250_k8_d7168",
        "moe_gather_reduce_g1250_k8_d7168_shared",
        "hc_sinkhorn_mix_g1250_hc4_d7168",
        "hc_sinkhorn_mix_g1250_hc4_d5120_rmsnorm_mxfp8",
        "hc_sinkhorn_mix_g1250_hc4_d7168_rmsnorm_mxfp8_preshuf",
    ] {
        assert!(names.contains(k), "{k} not planned: {names:?}");
    }
    // the Small and the Medium forms write the K rows and combine them (the atomic Small form, `y` zeroed, is off: `dispatch::G1250_MOE_SMALL_ATOMIC`)
    let small = graphs_1250_moe_mhc().into_iter().find(|t| t.contains("fused_moe") && t.contains("\"shape\": [2, 7168]") && t.contains("\"inter\": 2048") && t.contains("a8w4")).unwrap();
    let l = &plan1250(&small).launches[0];
    assert_eq!(l.kernels.len(), 4, "{:?}", l.kernels);   // (the route sort and the quantizing scatter are ONE fused kernel)
    assert!(l.params.iter().any(|(k, v)| k == "zero_out" && v.bool() == Some(false)), "{:?}", l.params);
    let med = graphs_1250_moe_mhc().into_iter().find(|t| t.contains("fused_moe") && t.contains("\"shape\": [128, 7168]") && t.contains("\"sh\"") && t.contains("\"inter\": 2048") && t.contains("a8w4")).unwrap();
    let l = &plan1250(&med).launches[0];
    assert_eq!(l.kernels.len(), 4, "{:?}", l.kernels);
    assert_eq!(l.kernels[3], "moe_gather_reduce_g1250_k8_d7168_shared");
    assert_eq!(l.steps.len(), 4);
}

#[test]
fn the_small_mhc_seam_plans_the_split_form_and_the_large_one_the_single_kernel() {
    use amdgpu_graph::fusion::canonical::graphs_1250_moe_mhc;
    let find = |m: &str, d: &str, fused: bool| {
        graphs_1250_moe_mhc().into_iter().find(|t| t.contains("hc_sinkhorn_mix") && t.contains(&format!("\"shape\": [{m}, 4, {d}]")) && t.contains("rmsnorm") == fused).unwrap_or_else(|| panic!("no hc graph {m} {d} {fused}"))
    };
    // T = 2 (Small): dot_part -> apply through the plan-owned workspace `hc_ws [T, S, 25]`
    let l = &plan1250(&find("2", "7168", false)).launches[0];
    assert_eq!(l.kernels, vec!["hc_sinkhorn_dot_part_g1250_hc4_d7168".to_string(), "hc_sinkhorn_apply_g1250_hc4_d7168".to_string()]);
    assert_eq!(l.workspaces, vec![("hc_ws".to_string(), 2 * 14 * 100)]);
    assert_eq!(l.steps.len(), 2);
    assert_eq!(l.steps[0].writes, vec!["hc_ws".to_string()]);
    assert!(l.steps[1].reads.contains(&"hc_ws".to_string()) && !l.steps[1].reads.contains(&"fn".to_string()), "{:?}", l.steps[1]);
    // the fused norm + quantization form: apply carries it
    let l = &plan1250(&find("2", "5120", true)).launches[0];
    assert_eq!(l.kernels[1], "hc_sinkhorn_apply_g1250_hc4_d5120_rmsnorm_mxfp8");
    assert_eq!(l.workspaces, vec![("hc_ws".to_string(), 2 * 10 * 100)]);
    assert!(l.steps[1].writes.contains(&"q".to_string()) && l.steps[1].reads.contains(&"g".to_string()), "{:?}", l.steps[1]);
    // T = 128 and 4096: the one kernel, no workspace
    for m in ["128", "4096"] {
        let l = &plan1250(&find(m, "7168", false)).launches[0];
        assert_eq!(l.kernels, vec!["hc_sinkhorn_mix_g1250_hc4_d7168".to_string()]);
        assert!(l.workspaces.is_empty() && l.steps.is_empty());
    }
}

#[test]
fn gemm_and_mla_prefill_rules_enforce_scale_layouts_zero_steps_and_sparse_blocks() {
    // 1) Natural `quant_mx` -> `gemm` selects a natural-scale kernel (no `_ssh`); `preshuffle` (`AiterPreshuffle`) is rejected as incompatible with `_ssh` (`KShuffled`); standalone `kshuffled` selects `_etdm_carry_u4`
    let mk_q_gemm = |layout: &str| {
        format!(
            "{{\"tensors\": {{\
            \"x\": {{\"dtype\": \"bf16\", \"shape\": [2048, 7168]}},\
            \"q\": {{\"dtype\": \"fp8\", \"shape\": [2048, 7168]}},\
            \"qs\": {{\"dtype\": \"u8\", \"shape\": [2048, 224]}},\
            \"w\": {{\"dtype\": \"fp8\", \"shape\": [4096, 7168]}},\
            \"ws\": {{\"dtype\": \"u8\", \"shape\": [4096, 224]}},\
            \"y\": {{\"dtype\": \"bf16\", \"shape\": [2048, 4096]}}\
            }}, \"ops\": [\
            {{\"id\": \"qx\", \"op\": \"quant_mx\", \"in\": [\"x\"], \"out\": [\"q\", \"qs\"], \"attrs\": {{\"to\": \"mxfp8\", \"layout\": \"{layout}\"}}}},\
            {{\"id\": \"g\", \"op\": \"gemm\", \"in\": [\"q\", \"w\", \"qs\", \"ws\"], \"out\": [\"y\"], \"attrs\": {{\"kind\": \"mxfp8\"}}}}\
            ]}}"
        )
    };
    let p_nat = plan1250(&mk_q_gemm("natural"));
    let gl_nat = p_nat.launches.iter().find(|l| l.py == "gemm_g1250").unwrap();
    assert!(!gl_nat.kernels[0].contains("_ssh"), "natural scale producer must not pick _ssh: {:?}", gl_nat.kernels);
    assert!(!gl_nat.params.iter().any(|(k, v)| k == "scales_shuffled" && v.bool() == Some(true)));

    let p_aiter_sh = plan1250(&mk_q_gemm("preshuffle"));
    assert!(!p_aiter_sh.errors.is_empty(), "AiterPreshuffle -> GEMM must be rejected");
    let g_aiter_nat_override = mk_q_gemm("preshuffle").replace("\"kind\": \"mxfp8\"", "\"kind\": \"mxfp8\", \"scale_layout\": \"natural\"");
    assert!(!plan1250(&g_aiter_nat_override).errors.is_empty(), "AiterPreshuffle -> GEMM(scale_layout=natural) must be rejected");

    let g_med_ksh = "{\"tensors\": {\
        \"q\": {\"dtype\": \"fp8\", \"shape\": [128, 7168]},\
        \"qs\": {\"dtype\": \"u8\", \"shape\": [128, 224]},\
        \"w\": {\"dtype\": \"fp8\", \"shape\": [7168, 7168]},\
        \"ws\": {\"dtype\": \"u8\", \"shape\": [7168, 224]},\
        \"y\": {\"dtype\": \"bf16\", \"shape\": [128, 7168]}\
        }, \"ops\": [\
        {\"id\": \"g\", \"op\": \"gemm\", \"in\": [\"q\", \"w\", \"qs\", \"ws\"], \"out\": [\"y\"], \"attrs\": {\"kind\": \"mxfp8\", \"scale_layout\": \"kshuffled\"}}\
        ]}";
    assert!(!plan1250(g_med_ksh).errors.is_empty(), "Medium GEMM without _ssh must reject scale_layout=kshuffled");

    let g_ksh = "{\"tensors\": {\
        \"q\": {\"dtype\": \"fp8\", \"shape\": [2048, 7168]},\
        \"qs\": {\"dtype\": \"u8\", \"shape\": [2048, 224]},\
        \"w\": {\"dtype\": \"fp8\", \"shape\": [4096, 7168]},\
        \"ws\": {\"dtype\": \"u8\", \"shape\": [4096, 224]},\
        \"y\": {\"dtype\": \"bf16\", \"shape\": [2048, 4096]}\
        }, \"ops\": [\
        {\"id\": \"g\", \"op\": \"gemm\", \"in\": [\"q\", \"w\", \"qs\", \"ws\"], \"out\": [\"y\"], \"attrs\": {\"kind\": \"mxfp8\", \"scale_layout\": \"kshuffled\"}}\
        ]}";
    let gl_sh = &plan1250(g_ksh).launches[0];
    assert!(gl_sh.kernels[0].ends_with("_etdm_carry_u4"), "{:?}", gl_sh.kernels);
    assert!(gl_sh.params.iter().any(|(k, v)| k == "scales_shuffled" && v.bool() == Some(true)));
    assert!(gl_sh.params.iter().any(|(k, v)| k == "b_preshuffled" && v.bool() == Some(true)));
    assert!(gl_sh.params.iter().any(|(k, v)| k == "persistent" && v.bool() == Some(true)));

    // 1b) Two-source MLA decode (`B=4, H=64, topk=1024, swa_cap=128`): 18 total pages -> splits * pages_per_split >= 18
    let g_2src = "{\"tensors\": {\
        \"q\": {\"dtype\": \"fp8\", \"shape\": [4, 64, 576]},\
        \"kv\": {\"dtype\": \"fp8\", \"shape\": [65536, 576]},\
        \"idx\": {\"dtype\": \"i32\", \"shape\": [4, 1024]},\
        \"aux\": {\"dtype\": \"fp8\", \"shape\": [4, 128, 576]},\
        \"o\": {\"dtype\": \"bf16\", \"shape\": [4, 64, 512]}\
        }, \"ops\": [\
        {\"id\": \"m\", \"op\": \"mla_attention\", \"in\": [\"q\", \"kv\", \"idx\", \"aux\"], \"out\": [\"o\"], \"attrs\": {\"sparse\": true, \"swa\": true}}\
        ]}";
    let l_2src = &plan1250(g_2src).launches[0];
    let sp = l_2src.params.iter().find(|(k, _)| k == "splits").and_then(|(_, v)| v.int()).unwrap();
    let pps = l_2src.params.iter().find(|(k, _)| k == "pages_per_split").and_then(|(_, v)| v.int()).unwrap();
    assert!(sp * pps >= 18, "splits={sp} * pages_per_split={pps} must cover 18 pages");
    assert!(!plan1250(&g_2src.replace("[4, 1024]", "[4, 0]")).errors.is_empty(), "topk=0 must be rejected");
    assert!(!plan1250(&g_2src.replace("[4, 128, 576]", "[4, 0, 576]")).errors.is_empty(), "swa_cap=0 must be rejected");
    assert_eq!(amdgpu_graph::dispatch::g1250_moe_sort_qs_kernel(26753, 512, 4, 64, "mxfp8", 15360, true).is_some(), true);
    assert_eq!(amdgpu_graph::dispatch::g1250_moe_sort_qs_kernel(26761, 512, 4, 64, "mxfp8", 15360, true), None);
    assert_eq!(amdgpu_graph::dispatch::g1250_moe_sort_qs_kernel(1, 48, 0, 16, "mxfp8", 5120, false), None);

    let g_ckv_ksh = "{\"tensors\": {\
        \"x\": {\"dtype\": \"bf16\", \"shape\": [8192, 512]},\
        \"g\": {\"dtype\": \"bf16\", \"shape\": [512]},\
        \"ck\": {\"dtype\": \"fp8\", \"shape\": [2048, 512]},\
        \"cs\": {\"dtype\": \"u8\", \"shape\": [2048, 16]},\
        \"w\": {\"dtype\": \"fp8\", \"shape\": [4096, 512]},\
        \"ws\": {\"dtype\": \"u8\", \"shape\": [4096, 16]},\
        \"y\": {\"dtype\": \"bf16\", \"shape\": [2048, 4096]}\
        }, \"ops\": [\
        {\"id\": \"c\", \"op\": \"compress_kv\", \"in\": [\"x\", \"g\"], \"out\": [\"ck\", \"cs\"], \"attrs\": {\"r\": 4, \"to\": \"fp8\", \"eps\": \"1e-6\"}},\
        {\"id\": \"m\", \"op\": \"gemm\", \"in\": [\"ck\", \"w\", \"cs\", \"ws\"], \"out\": [\"y\"], \"attrs\": {\"kind\": \"mxfp8\", \"scale_layout\": \"kshuffled\"}}\
        ]}";
    assert!(!plan1250(g_ckv_ksh).errors.is_empty(), "CompressKv(natural) -> GEMM(kshuffled) must be rejected");
    let p_ckv_auto = plan1250(&g_ckv_ksh.replace(", \"scale_layout\": \"kshuffled\"", ""));
    assert!(p_ckv_auto.errors.is_empty(), "{:?}", p_ckv_auto.errors);
    assert!(!p_ckv_auto.launches[1].kernels[0].contains("_ssh"), "{:?}", p_ckv_auto.launches[1].kernels);
    let g_ckv_data_as_scale = g_ckv_ksh.replace(", \"scale_layout\": \"kshuffled\"", "").replace("[\"ck\", \"w\", \"cs\", \"ws\"]", "[\"ck\", \"w\", \"ck\", \"ws\"]");
    assert!(!plan1250(&g_ckv_data_as_scale).errors.is_empty(), "CompressKv data output `ck` must not be accepted as E8M0 scale");
    let g_q4_data_as_scale = "{\"tensors\": {\
        \"x\": {\"dtype\": \"bf16\", \"shape\": [256, 2304]},\
        \"q\": {\"dtype\": \"u8\", \"shape\": [256, 1152]},\
        \"qs\": {\"dtype\": \"u8\", \"shape\": [256, 72]},\
        \"w\": {\"dtype\": \"u8\", \"shape\": [1280, 1152]},\
        \"ws\": {\"dtype\": \"u8\", \"shape\": [1280, 72]},\
        \"y\": {\"dtype\": \"bf16\", \"shape\": [256, 1280]}\
        }, \"ops\": [\
        {\"id\": \"qx\", \"op\": \"quant_mx\", \"in\": [\"x\"], \"out\": [\"q\", \"qs\"], \"attrs\": {\"to\": \"mxfp4\"}},\
        {\"id\": \"g\", \"op\": \"gemm\", \"in\": [\"q\", \"w\", \"q\", \"ws\"], \"out\": [\"y\"], \"attrs\": {\"kind\": \"mxfp4\"}}\
        ]}";
    assert!(!plan1250(g_q4_data_as_scale).errors.is_empty(), "QuantMx u8 data output `q` must not be accepted as E8M0 scale");

    // 1c) QK-norm + RoPE + KV-cache does NOT swallow an exposed RoPE output read by another op
    let g_exp_rope = "{\"tensors\": {\
        \"k\": {\"dtype\": \"bf16\", \"shape\": [4, 16, 192]},\
        \"g\": {\"dtype\": \"bf16\", \"shape\": [128]},\
        \"kn\": {\"dtype\": \"bf16\", \"shape\": [4, 16, 192]},\
        \"pos\": {\"dtype\": \"i32\", \"shape\": [4]},\
        \"cs\": {\"dtype\": \"f32\", \"shape\": [4096, 64]},\
        \"kr\": {\"dtype\": \"bf16\", \"shape\": [4, 16, 192]},\
        \"sm\": {\"dtype\": \"i32\", \"shape\": [4]},\
        \"kc\": {\"dtype\": \"bf16\", \"shape\": [64, 16, 16, 192]},\
        \"vc\": {\"dtype\": \"bf16\", \"shape\": [1]},\
        \"kr2\": {\"dtype\": \"bf16\", \"shape\": [4, 16, 192]}\
        }, \"ops\": [\
        {\"id\": \"n\", \"op\": \"qknorm\", \"in\": [\"k\", \"g\"], \"out\": [\"kn\"], \"attrs\": {\"nope_dim\": 128, \"eps\": \"1e-6\"}},\
        {\"id\": \"r\", \"op\": \"rope\", \"in\": [\"kn\", \"pos\", \"cs\"], \"out\": [\"kr\"], \"attrs\": {\"style\": \"gptj\", \"rotary_dim\": 64}},\
        {\"id\": \"c\", \"op\": \"kvcache_write\", \"in\": [\"kr\", \"kr\", \"sm\", \"kc\", \"vc\"], \"out\": [], \"attrs\": {\"latent\": true}},\
        {\"id\": \"u\", \"op\": \"add\", \"in\": [\"kr\", \"kr\"], \"out\": [\"kr2\"]}\
        ]}";
    let p_exp = plan1250(g_exp_rope);
    assert!(!p_exp.launches.iter().any(|l| l.rule == "qknorm+rope+kvcache.g1250"), "exposed RoPE output must not be dropped by cache-only fusion: {:?}", p_exp.launches);
    assert!(p_exp.launches.iter().any(|l| l.rule == "qknorm+rope.g1250"), "{:?}", p_exp.launches);

    // 2) `allow_atomic = true` at Medium M=128, N=7168 schedules `gemm_zero_g1250_bf16` BEFORE `_splitka`
    let g_at = "{\"tensors\": {\
        \"a\": {\"dtype\": \"fp8\", \"shape\": [128, 7168]},\
        \"b\": {\"dtype\": \"fp8\", \"shape\": [7168, 7168]},\
        \"as\": {\"dtype\": \"u8\", \"shape\": [128, 224]},\
        \"bs\": {\"dtype\": \"u8\", \"shape\": [7168, 224]},\
        \"c\": {\"dtype\": \"bf16\", \"shape\": [128, 7168]}\
        }, \"ops\": [\
        {\"id\": \"g\", \"op\": \"gemm\", \"in\": [\"a\", \"b\", \"as\", \"bs\"], \"out\": [\"c\"], \"attrs\": {\"kind\": \"mxfp8\", \"allow_atomic\": true}}\
        ]}";
    let l_at = &plan1250(g_at).launches[0];
    assert_eq!(l_at.kernels.len(), 2, "{:?}", l_at.kernels);
    assert_eq!(l_at.kernels[0], "gemm_zero_g1250_bf16");
    assert!(l_at.kernels[1].contains("_splitka"), "{:?}", l_at.kernels);
    assert_eq!(l_at.steps.len(), 2);
    assert_eq!(l_at.steps[0].kernel, "gemm_zero_g1250_bf16");

    // 3) `mla_prefill`: FP8 binds all three scales, and 64-row `block_indices` at S=2048 selects the 64-row `_hd192_v128_sparse` kernel while 256-row `block_indices` selects `_m32x8_sparse`
    let mk_pref = |fp8: bool, bi_rows: i64| {
        let dt = if fp8 { "fp8" } else { "bf16" };
        let sc_t = if fp8 { ",\"qs\":{\"dtype\":\"f32\",\"shape\":[1]},\"ks\":{\"dtype\":\"f32\",\"shape\":[1]},\"vs\":{\"dtype\":\"f32\",\"shape\":[1]}" } else { "" };
        let sc_i = if fp8 { ",\"qs\",\"ks\",\"vs\"" } else { "" };
        format!(
            "{{\"tensors\": {{\
            \"q\":{{\"dtype\":\"{dt}\",\"shape\":[1,2048,16,192]}},\
            \"k\":{{\"dtype\":\"{dt}\",\"shape\":[1,2048,16,192]}},\
            \"v\":{{\"dtype\":\"{dt}\",\"shape\":[1,2048,16,128]}}{sc_t},\
            \"bi\":{{\"dtype\":\"i32\",\"shape\":[1,{bi_rows},8]}},\
            \"o\":{{\"dtype\":\"bf16\",\"shape\":[1,2048,16,128]}},\
            \"lse\":{{\"dtype\":\"f32\",\"shape\":[1,16,2048]}}\
            }}, \"ops\": [\
            {{\"id\":\"attn\",\"op\":\"attention\",\"in\":[\"q\",\"k\",\"v\"{sc_i},\"bi\"],\"out\":[\"o\",\"lse\"],\"attrs\":{{\"causal\":false,\"sparse\":true}}}}\
            ]}}"
        )
    };
    let l_bf64 = &plan1250(&mk_pref(false, 32)).launches[0];
    assert_eq!(l_bf64.kernels, vec!["mla_prefill_g1250_bf16_hd192_v128_sparse".to_string()]);
    let l_bf256 = &plan1250(&mk_pref(false, 8)).launches[0];
    assert_eq!(l_bf256.kernels, vec!["mla_prefill_g1250_bf16_m32x8_sparse".to_string()]);
    let l_fp8 = &plan1250(&mk_pref(true, 32)).launches[0];
    for s in ["q_scale", "k_scale", "v_scale", "block_indices"] {
        assert!(l_fp8.bind.iter().any(|(k, _)| *k == s), "missing {s} in {:?}", l_fp8.bind);
    }
}
