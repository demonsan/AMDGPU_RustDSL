//! The stage registry: keys are unique and every kernel-side instance key is registered.

#[test]
fn registry_keys_unique_and_cover_instances() {
    let r = amdgpu_kernels::stage_registry::registry();
    let mut keys: Vec<&str> = r.iter().map(|d| d.key).collect();
    keys.sort();
    let n = keys.len();
    keys.dedup();
    assert_eq!(keys.len(), n, "duplicate stage keys");
    for k in ["move.kv_stage", "online.softmax", "mma.pv", "mma.qk", "mma.rows_x_lds", "move.ab_stage", "mma.blockscale_tile", "move.row_load", "reduce.row_sumsq", "quant.fp8_row", "move.row_store", "merged", "move.row_load_g1250", "move.moe_gate_load_g1250", "select.moe_gate_topk_g1250", "map.moe_swiglu_acc_g1250", "move.moe_atomic_store_g1250", "reduce.mhc_proj_g1250", "map.mhc_coef_g1250", "map.mhc_stream_mix_g1250", "map.residual_add", "reduce.row_sumsq_w", "map.rms_scale", "map.swiglu_limit", "move.row_store_bf16", "quant.mx_block32", "move.mx_store", "map.rope", "move.paged_kv_store", "mma.tdm_mx_tile", "move.tdm_mx_ring", "map.tdm_mx_gather", "move.tdm_mx_gather_store", "map.tdm_mx_bias_add", "move.tdm_mx_store", "move.mla_q_load", "move.mla_index_stage", "move.mla_kv_tdm", "move.mla_kv_gather", "mma.mla_qk", "mma.mla_pv", "mma.mla_v4", "mma.mla_prefill", "map.mla_finalize", "move.mla_o_store", "map.mean_pool", "move.mqa_q_load", "mma.mqa_logits", "select.topk_copy_all", "select.radix_topk_w32", "map.wht32", "map.widen_bf16", "reduce.mhc_wmma_proj_g1250", "reduce.mhc_wmma_exchange_g1250", "move.mhc_wmma_split_sync_g1250", "map.mhc_wmma_coef_g1250", "move.mhc_wmma_mix_prefetch_g1250", "map.mhc_wmma_mix_g1250", "reduce.mhc_wmma_rms_g1250", "move.mhc_wmma_gamma_g1250", "quant.mhc_wmma_rmsnorm_mx_g1250", "move.mega_gate_const_g1250", "move.mega_coef_g1250", "reduce.mega_main_g1250", "reduce.mega_exchange_g1250", "map.mega_gates_g1250", "quant.mega_norm_g1250"] {
        assert!(keys.contains(&k), "{k} not registered");
    }
}