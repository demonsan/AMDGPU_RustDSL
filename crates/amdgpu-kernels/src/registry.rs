//! The kernel registry: every kernel of the repository by name (`amdc emit <name>`, the gates, the tests), and the list `amdc list` prints.

/// All kernel definitions currently shipped with the DSL.
pub fn kernel_names() -> &'static [&'static str] {
    &["probe_agpr_ref", "probe_agpr_acc", "probe_agpr_full", "probe_agpr_pinned", "probe_store", "probe_math", "probe_mfma", "probe_lds", "gv_audit_region_trust", "probe_mfma_scale", "probe_lds_self2", "probe_roles_loop", "probe_lds_tr_b8", "probe_log_store4", "probe_llvm_kernarg", "probe_llvm_ids", "probe_llvm_roles", "probe_llvm_lds", "probe_llvm_branch", "probe_llvm_loop", "probe_llvm_atomic", "probe_llvm_maskge", "probe_llvm_k1", "probe_llvm_k2", "probe_buffer_rw", "probe_mfma_cform", "probe_store_x2", "probe_last_arriver", "probe_last_arriver_lite", "probe_last_arriver_nofence", "probe_last_arriver_plain", "probe_last_arriver_plain_fenced", "probe_la8", "probe_la8_lite", "probe_la8_plain_fenced", "probe_la8_plain", "probe_la8_nodrain", "probe_la_verify", "probe_mfma_unscaled", "probe_expr_ids", "probe_expr_kernarg", "probe_valu_p1", "probe_mem_p1", "probe_mfma_p1", "probe_f8f6f4_p1", "probe_cpol_p1", "probe_cvt_p1", "probe_tr_b16_p1", "probe_tr_b16_mfma", "probe_atomic_p1", "probe_lane_p1", "probe_f8f6f4_plain", "probe_atomic2_p1", "probe_tr_b16_mfma2", "probe_ptr64_p1", "probe_big_addr", "probe_anylane", "probe_reload_p1", "probe_ifelse", "probe_fp4_chain", "probe_pkfma", "probe_pkpair", "probe_fp6", "probe_i8_epi", "probe_valu_sgpr", "probe_select_f32"]
}

/// The gfx1250 probes (docs/gfx1250-plan.md): compiled with `--target gfx1250` only, so they are not in `kernel_names` (whose sweeps and
/// golden manifests are gfx950's).
pub fn gfx1250_kernel_names() -> &'static [&'static str] {
    &["mla_v41_g1250_qh64_a8w4", "mla_v41_g1250_qh64_a8w4_c", "mla_v41_g1250_qh64_a8w8", "mla_v41_g1250_qh64_a8w8_c", "mla_decode_g1250_qh8", "mla_decode_g1250_qh8_kvsplit", "mla_decode_g1250_qh16", "mla_decode_g1250_qh16_kvsplit", "mla_decode_g1250_qh32", "mla_decode_g1250_qh32_kvsplit", "mla_decode_g1250_qh64", "mla_decode_g1250_qh64_kvsplit", "mla_decode_g1250_qh128", "mla_decode_g1250_qh128_kvsplit", "mla_decode_sparse_g1250_qh16", "mla_decode_sparse_g1250_qh16_kvsplit", "mla_decode_sparse_g1250_qh16_2src", "mla_decode_sparse_g1250_qh16_2src_kvsplit", "mla_decode_sparse_g1250_qh32", "mla_decode_sparse_g1250_qh32_kvsplit", "mla_decode_sparse_g1250_qh32_2src", "mla_decode_sparse_g1250_qh32_2src_kvsplit", "mla_decode_sparse_g1250_qh64", "mla_decode_sparse_g1250_qh64_kvsplit", "mla_decode_sparse_g1250_qh64_2src", "mla_decode_sparse_g1250_qh64_2src_kvsplit", "mla_prefill_g1250_a8w8_hd192_v128", "mla_prefill_g1250_a8w8_hd192_v128_sparse", "mla_prefill_g1250_a8w8_hd192_v128_causal", "mla_prefill_g1250_a8w8_hd192_v128_causal_sparse", "mla_prefill_g1250_bf16_hd192_v128", "mla_prefill_g1250_bf16_hd192_v128_sparse", "mla_prefill_g1250_bf16_hd192_v128_causal", "mla_prefill_g1250_bf16_hd192_v128_causal_sparse", "fused_compress_kv_g1250_r2_d512_bf16", "fused_compress_kv_g1250_r2_d512_fp8", "fused_compress_kv_g1250_r4_d512_bf16", "fused_compress_kv_g1250_r4_d512_fp8", "mla_reduce_g1250_d512", "mla_reduce_g1250_d512_s2", "mla_reduce_g1250_d512_s4", "mla_reduce_g1250_d512_s8", "mla_reduce_g1250_d512_s16", "mla_reduce_g1250_d512_s32", "probe_g1250_cvt_pk8", "probe_g1250_wmma_bf16", "probe_g1250_wmma_scale_f8f8", "probe_g1250_wmma_scale_f8f4", "probe_g1250_wmma_scale_f4f4", "probe_g1250_bpermute", "probe_g1250_gtr16", "probe_g1250_gtr4", "probe_g1250_store_async", "probe_g1250_nt", "probe_g1250_atomics_f32", "probe_g1250_clause", "probe_g1250_wave32_reduce", "probe_g1250_bweave_nonmatrix", "probe_g1250_wmma_scale_mode2", "probe_g1250_mx_fp4", "probe_g1250_mx_fp8", "probe_g1250_tdm_store_then_load", "probe_g1250_ldstop_c0", "probe_g1250_ldstop_c1", "probe_g1250_ldstop_c2", "probe_g1250_ldstop_c3", "probe_g1250_wmma_f4_z", "mla_g1250_qh16_ws4T", "mla_g1250_qh16_wsT", "mla_g1250_qh16_ws2T", "mla_g1250_qh16_wsE3", "mla_g1250_qh16_wsE2", "probe_g1250_wmma_f4_row1", "probe_g1250_bw_load", "probe_g1250_bw_tdm", "mla_g1250_qh16_ws2W", "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry", "gemm_g1250_tdm_stage_f4_128x128_ks4_s2_epit_roles", "mla_g1250_qh16_wsnt", "mla_g1250_qh16_wsnl", "probe_g1250_permpk16", "probe_g1250_permlane", "probe_g1250_lds_fadd", "mla_g1250_qh16_wse", "mla_g1250_qh16_wsb", "mla_g1250_qh16_wss", "mla_g1250_qh16_wsst", "mla_g1250_qh16_wssp", "mla_g1250_qh16_wsk", "mla_g1250_qh16_cmb", "mla_g1250_qh16_wsi", "mla_g1250_qh16_wsbr1", "mla_g1250_qh16_wsbrg", "probe_g1250_varscale4", "probe_g1250_varscale4_br", "probe_g1250_varscale32", "probe_g1250_varscale32_br", "mla_g1250_qh16_wsp", "mla_g1250_qh16_wsbm", "mla_g1250_qh16_wsbr", "probe_g1250_add", "probe_g1250_math", "probe_g1250_tdm", "probe_g1250_select", "probe_g1250_buffer", "probe_g1250_tdm2d", "probe_g1250_barriers", "probe_g1250_tdm_ring", "probe_g1250_named", "probe_g1250_wide", "probe_g1250_wmma_fp8", "probe_g1250_wmma_fp8_k128", "probe_g1250_wmma_f4", "gemm_g1250_tdm_fp8_k128", "gemm_g1250_tdm_fp8_k192", "gemm_g1250_tdm_stage_fp8", "gemm_g1250_tdm_stage_f4", "gemm_g1250_tdm_stage_f4_128x128", "gemm_g1250_tdm_stage_f4_256x64", "gemm_g1250_tdm_stage_f4_8w_256x64", "gemm_g1250_tdm_stage_f4_ks2", "gemm_g1250_tdm_stage_f4_ks2_grouped", "probe_g1250_lds_86784", "probe_g1250_lds_163840", "probe_g1250_lds_61440", "probe_g1250_tdm_hi_4096", "probe_g1250_tdm_hi_70000", "probe_g1250_tdm_hi_130000", "probe_g1250_trans", "probe_g1250_trans_all", "gemm_g1250_tdm_stage_f4_256x256_ks2", "probe_g1250_mcast_m0", "probe_g1250_mcast_same", "probe_g1250_mcast_scan_m0", "gemm_g1250_tdm_stage_f4_256x256_ks2_hb", "gemm_g1250_tdm_stage_f4_256x256_ks2_c2x2", "gemm_g1250_tdm_stage_f4_256x256_ks2_c4x4", "gemm_g1250_tdm_stage_f4_256x256_ks2_pad", "gemm_g1250_tdm_stage_f4_256x256_ks2_pad_relax_s4", "gemm_g1250_tdm_stage_f4_128x128_ks2_pad", "gemm_g1250_tdm_stage_f4_256x256_ks2_pad_relax", "gemm_g1250_tdm_stage_f4_256x256_ks2_c2x2_lock", "gemm_g1250_tdm_stage_f4_256x256_ks2_c4x4_lock", "gemm_g1250_tdm_stage_f4_256x256_ks2_c2x2_pad", "gemm_g1250_tdm_stage_f4_256x256_ks2_c4x4_pad", "gemm_g1250_tdm_stage_f4_256x256_ks2_nopad", "gemm_g1250_tdm_stage_f4_128x128_ks2_persist", "gemm_g1250_tdm_stage_f4_256x128_ks2_persist", "mla_g1250_qh16", "mla_g1250_qh16_async", "mla_g1250_qh16_s4", "probe_g1250_tr8", "gemm_g1250_tdm_stage_f4_256x256_ks2_persist", "gemm_g1250_tdm_stage_f4_256x256_ks2_ss", "mla_g1250_qh16_pf", "mla_g1250_qh16_ws", "gemm_g1250_tdm_stage_f4_256x256_ks2_epib", "gemm_g1250_tdm_stage_f4_256x256_ks2_epit", "mla_g1250_qh16_wsd", "gemm_g1250_tdm_stage_f4_256x256_ks2_epit_roles_relax_persist", "gemm_g1250_tdm_stage_f4_256x256_ks2_epit_roles_relax_stamps", "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_stamps", "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit", "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_bf16p_roles", "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles", "gemm_g1250_tdm_stage_f4_256x256_ks2_epit_roles", "gemm_g1250_tdm_stage_f4_256x256_ks2_epit_roles_relax", "gemm_g1250_tdm_stage_f4_256x256_ks2_epit_c4x4_lock", "gemm_g1250_tdm_stage_f4_256x256_ks2_epit_c2x2_lock", "gemm_g1250_tdm_stage_f4_256x256_ks2_epit_roles_swz8", "gemm_g1250_tdm_stage_f4_256x256_ks2_epit_roles_relax_swz8", "gemm_g1250_tdm_stage_f4_256x256_ks2_epit_roles_relax_swz4", "gemm_g1250_tdm_stage_f4_256x256_ks2_epit_roles_relax_swz16", "mla_g1250_qh16_ws4", "mla_g1250_qh16_g", "mla_g1250_qh16_wsy", "mla_g1250_qh16_wsq", "mla_g1250_qh16_wsr", "mla_g1250_qh16_wsa", "mla_g1250_qh16_ws2", "mla_g1250_qh16_wsg", "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c2x2_lock", "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock", "mla_g1250_qh16_wsl", "probe_g1250_trans_rd2", "mla_g1250_qh16_wsm", "gemm_g1250_tdm_stage_f4_192x256_ks2_epit_roles", "gemm_g1250_tdm_stage_f4_192x256_ks2_epit_roles_relax", "gemm_g1250_tdm_stage_f4_192x256_ks4_s2_epit_roles", "mla_g1250_qh16_wskf", "probe_g1250_dpp", "mla_g1250_qh16_w1", "mla_g1250_qh16_wsC", "mla_g1250_qh16_ws2L", "mla_g1250_qh16_ws4L", "mla_g1250_qh16_ws2R", "mla_g1250_qh16_wsR2", "mla_g1250_qh16_ws4X", "mla_g1250_qh16_ws2X", "mla_g1250_qh16_wsL", "mla_g1250_qh16_wsR", "mla_g1250_qh16_ws4E", "mla_g1250_qh16_ws2E", "mla_g1250_qh16_ws4K", "mla_g1250_qh16_ws4K8", "mla_g1250_qh16_ws2K8", "mla_g1250_qh16_ws2K", "mla_g1250_qh16_ws2C", "mla_g1250_qh16_ws4F", "mla_g1250_qh16_ws2F", "mla_g1250_qh16_wsF", "mla_g1250_qh16_ws4D", "mla_g1250_qh16_wsP", "mla_g1250_qh16_ws2P", "mla_g1250_qh16_ws4P", "mla_g1250_qh16_ws2d", "mla_g1250_qh16_ws42d", "mla_g1250_qh16_w1p", "mla_g1250_qh16_w1r", "mla_g1250_qh16_wsp_0", "mla_g1250_qh16_wsp_1", "mla_g1250_qh16_roles", "probe_g1250_waves_21", "mla_g1250_qh16_ph_0", "mla_g1250_qh16_ph_f", "mla_g1250_qh16_w1i", "mla_g1250_qh16_w1d", "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_stamps", "probe_g1250_pkmul", "mla_g1250_qh16_w1v", "mla_g1250_qh16_wsM", "mla_g1250_qh16_ws2M", "mla_g1250_qh16_wskfN", "probe_g1250_bw_page", "probe_g1250_bw_page_nopad", "probe_g1250_bw_page_1wg", "gemm_g1250_tdm_stage_f4_256x128_ks4_s2_epit_roles_c4x4_lock", "mla_g1250_qh16_ws2P2", "probe_g1250_wmma_loop", "probe_g1250_gtr8", "mla_g1250_qh16_wsV", "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry_sshuf_row1", "gemm_g1250_tdm_stage_f4_256x128_ks4_s2_epit_roles_c4x4_lock_sshuf_row1", "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_bf16_cw64", "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_sshuf_row1", "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry_bf16_cw128_diag", "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry_bf16_cw128_diag_sshuf_row1", "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry_bf16_cw128_diag_hv_sshuf_row1", "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg", "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_sp3_wo2_sega", "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry_sshuf_row1_static_spread_split_mode2_msbg", "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry_bf16_cw128_diag_sshuf_row1_static_spread_split_mode2_msbg", "gemm_g1250_tdm_stage_f4_64x32_ks4_s4_epit_roles_lazy_bf16_e7", "gemm_g1250_tdm_stage_f4_64x32_ks4_s2_epit_roles_bf16_e7", "gemm_g1250_tdm_stage_f4_64x64_ks4_s2_epit_roles_bf16_e7", "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_bf16_cw64_sshuf_row1", "mla_g1250_qh16_wsQ", "mla_g1250_qh16_wsK", "mla_g1250_qh16_wsG", "mla_g1250_qh16_p1", "mla_g1250_qh16_p2", "mla_g1250_qh16_p4", "probe_g1250_tr16", "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_sp3_wo2_sega_zc_xb2", "gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_persist_static_vloop_pre3_vchunk_vfour_mode2_msbg_sshuf_row1_vrow1_nat_vsch_vrg", "gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_pad272_persist_static_vloop_pre3_vcarry_vlite_wo2_mode2_msbg_sshuf_row1_vrow1_nat_vsch_vrg_xb2_cfe_mulshl_tdmh_whold8_msbtie", "gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_pad272_persist_static_vloop_pre3_vcarry_vlite_wo2_mode2_msbg_sshuf_row1_vrow1_nat_vsch_vrg_zc_xb2_cfe_mulshl_tdmh_whold8_msbtie", "gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_pad272_persist_static_vloop_pre3_vcarry_vlite_wo2_mode2_msbg_sshuf_row1_vrow1_nat_vsch_vrg_zc_xb2_rastc_cfe_mulshl_tdmh_whold8_msbtie", "gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_pad272_persist_static_vloop_pre3_vcarry_vlite_wo2_mode2_msbg_sshuf_row1_vrow1_nat_vsch_vrg_zc_xb2_rastc_cfe_mulshl_tdmh_whold12_msbtie_sbg_ord4_rwide", "gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_pad272_persist_static_vloop_pre3_vcarry_vlite_brm_wo2_mode2_msbg_sshuf_row1_vrow1_nat_vsch_vrg_xb2_cfe_mulshl_tdmh_whold8_msbtie", "gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_pad272_persist_static_vloop_pre3_vcarry_vlite_brm_wo2_mode2_msbg_sshuf_row1_vrow1_nat_vsch_vrg_zc_xb2_cfe_mulshl_tdmh_whold8_msbtie", "gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_pad272_persist_static_vloop_pre3_vcarry_vlite_brm_wo2_mode2_msbg_sshuf_row1_vrow1_nat_vsch_vrg_zc_xb2_rastc_cfe_mulshl_tdmh_whold8_msbtie", "gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_pad272_persist_static_vloop_pre3_vcarry_vlite_brm_wo2_mode2_msbg_sshuf_row1_vrow1_nat_vsch_vrg_zc_xb2_rastc_cfe_mulshl_tdmh_whold12_msbtie_sbg_ord4_rwide", "gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_pad272_static_vloop_pre3_vnocarry_vnocarry2_wo2_mode2_msbg_sshuf_row1_vrow1_nat_vsch_vrg_zc_xb2_cfe_mulshl_tdmh_whold8_msbtie", "gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_pad272_static_vloop_pre3_vnocarry_vnocarry2_brm_wo2_mode2_msbg_sshuf_row1_vrow1_nat_vsch_vrg_zc_xb2_cfe_mulshl_tdmh_whold8_msbtie", "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_bf16_cw64_pre3_sshuf_row1_nat_mode2_msbg_xb2_cfe_mulshl", "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_bf16_cw64_pre3_brm_sshuf_row1_nat_mode2_msbg_xb2_cfe_mulshl", "gemm_g1250_tdm_stage_f4_256x128_ks4_s2_epit_roles_c4x4_lock_bf16_cw64_pre3_sshuf_row1_nat_mode2_msbg_xb2_cfe_mulshl", "gemm_g1250_tdm_stage_f4_256x128_ks4_s2_epit_roles_c4x4_lock_bf16_cw64_pre3_brm_sshuf_row1_nat_mode2_msbg_xb2_cfe_mulshl", "gemm_g1250_tdm_stage_f4_128x128_ks4_s2_epit_roles_bf16_cw64_pre3_sshuf_row1_nat_mode2_msbg_xb2_cfe_mulshl", "gemm_g1250_tdm_stage_f4_128x128_ks4_s2_epit_roles_bf16_cw64_pre3_brm_sshuf_row1_nat_mode2_msbg_xb2_cfe_mulshl", "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_bf16_cw64_pre3_sshuf_row1_nat_mode2_msbg_xb2_cfe_mulshl", "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_bf16_cw64_pre3_brm_sshuf_row1_nat_mode2_msbg_xb2_cfe_mulshl", "rmsnorm_bf16_g1250_n5120_w8", "rmsnorm_bf16_g1250_n5120", "add_rmsnorm_bf16_g1250_n7168_nt", "rmsnorm_quant_mxfp8_g1250_n5120_w8", "rmsnorm_quant_mxfp8_g1250_preshuf_n7168", "rmsnorm_quant_mxfp4_g1250_n5120_nt", "rmsnorm_quant_mxfp4_g1250_preshuf_n7168_w8", "add_rmsnorm_quant_mxfp8_g1250_n5120", "add_rmsnorm_quant_mxfp4_g1250_preshuf_n5120_nt", "quant_mxfp8_g1250_k5120", "quant_mxfp4_g1250_preshuf_k7168_nt", "dual_rmsnorm_quant_mxfp8_g1250_q1280_kv512", "dual_rmsnorm_quant_mxfp8_g1250_q1536_kv512_w8", "dual_rmsnorm_quant_mxfp8_g1250_q1536_kv512_nt", "swiglu_limit_bf16_g1250_d2304_s", "swiglu_limit_bf16_g1250_d3072", "swiglu_limit_quant_mxfp8_g1250_d2304_s", "swiglu_limit_quant_mxfp4_g1250_preshuf_d3072", "swiglu_limit_quant_mxfp8_g1250_d18432_nt", "qknorm_rope_kvcache_g1250_neox_bf16_h16_dn128_dr64", "qknorm_rope_kvcache_g1250_gptj_fp8_h1_dn512_dr64", "qknorm_rope_kvcache_g1250_neox_mxfp4_h16_dn128_dr64", "qknorm_rope_g1250_neox_bf16_h8_dn64_dr64", "moe_fused_gate_g1250_sqrtsoftplus_e256_k8", "moe_fused_gate_g1250_sqrtsoftplus_e384_k6_dualbias", "moe_fused_gate_g1250_sigmoid_e256_g8_tg4_k8", "moe_sorting_g1250_e256_k8_b64", "moe_quant_scatter_g1250_mxfp8_k8_d7168", "moe_quant_scatter_g1250_mxfp4_k6_d5120", "grouped_moe_stage1_g1250_a8w4_bm16_d7168_i2048_qfp8", "grouped_moe_stage1_g1250_a4w4_bm64_d5120_i2304", "grouped_moe_stage2_g1250_a8w4_bm16_i2048_d7168_atomic", "grouped_moe_stage2_g1250_a4w4_bm128_i3072_d7168", "moe_gather_reduce_g1250_k8_d7168_shared", "hc_sinkhorn_mix_g1250_hc4_d7168", "hc_sinkhorn_mix_g1250_hc4_d5120_rmsnorm_mxfp8_preshuf", "hc_sinkhorn_wmma_g1250_hc4_d7168", "hc_sinkhorn_wmma_g1250_hc4_d5120_s32_rmsnorm_mxfp8_preshuf", "dsv41_attn_mono_g1250_cluster_check", "dsv41_attn_mono_g1250_bm16", "dsv41_attn_mono_g1250_bm48", "dsv41_attn_mono_g1250_bm80", "dsv41_attn_mono_g1250_bm96", "dsv41_attn_mono_g1250_bm128"]
}

/// The kernel `name` with its compile-time ladder hint (`crate::ladder_hints`); `kernel_by_name_raw` is the kernel as built.
pub fn kernel_by_name(name: &str) -> Option<amdgpu_dsl::Function> {
    let mut f = kernel_by_name_raw(name)?;
    f.ladder_hint = crate::ladder_hints::lookup(name);
    f.preload_hint = crate::ladder_hints::lookup_g1250_preload(name);
    Some(f)
}

pub fn kernel_by_name_raw(name: &str) -> Option<amdgpu_dsl::Function> {
    if name.contains("_g1250") {
        if let Some(f) = crate::mono::by_name(name) {
            return Some(f);
        }
    }
    // the gfx1250 row / token kernels (docs/g1250-rows.md): `*_g1250_*` names of the stage-library families
    if name.contains("_g1250_") {
        if let Some(f) = crate::comm::g1250_comm::by_name(name) {
            return Some(f);
        }
        if let Some(f) = crate::rows::g1250::by_name(name) {
            return Some(f);
        }
        if let Some(f) = crate::rows::g1250_mhc::by_name(name) {
            return Some(f);
        }
        if let Some(f) = crate::rope::g1250::by_name(name) {
            return Some(f);
        }
        if let Some(f) = crate::fmha::g1250_mla::by_name(name) {
            return Some(f);
        }
        if let Some(f) = crate::gemm::g1250::by_name(name) {
            return Some(f);
        }
        // the MoE kernels (docs/g1250-moe-mhc.md): gate, route sort + quantizing scatter, grouped expert GEMMs, combine
        if let Some(f) = crate::moe::g1250::by_name(name) {
            return Some(f);
        }
        // the DSA indexer kernels (docs/g1250-indexer.md): paged MQA logits, per-row top-K, argmax, rotate + MX quantization
        if let Some(f) = crate::topk::g1250::by_name(name) {
            return Some(f);
        }
    }
    // (temporary, placement study: kernel-opt's stamped diag / diagsel kernels)
    if (name.starts_with("exp_gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_bf16_cw128_diag") && name.ends_with("_stamps"))
        || (name.starts_with("exp_gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry_bf16_cw128_diag") && name.contains("_diagsel"))
    {
        return Some(crate::probes::g1250_gemm_skinny::gemm_diag_tokens(name));
    }
    // the MLA per-phase microbenchmarks (any mask: `mla_g1250_qh16_ph_<hex>`)
    // experimental persistent-loop variants of the 512-K kernel (carry mode, rotating epilogue, stamps): not enumerated by the manifests (they compile only with AMDC_TILE_PROTO_WARN, or are measuring aids)
    if let Some(rest) = name.strip_prefix("exp_gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_") {
        if ["persist", "persist_stamps", "persist_rot", "persist_tst", "persist_carry", "persist_carry_tst"].contains(&rest) {
            return Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x256_ks4_s2(name, false, true));
        }
        if ["c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_sp3_wo2_sega_zc", "c4x4_lock_persist", "c4x4_lock_persist_carry", "c4x4_lock_persist_tst", "c4x4_lock_persist_carry_tst", "c4x4_lock_persist_carry_split", "c4x4_lock_split", "c4x4_lock_split_stamps", "c4x4_lock_nowin_stamps", "c4x4_lock_hoist_stamps", "c4x4_lock_ahead2_stamps", "c4x4_lock_persist_carry_ahead2", "c4x4_lock_persist_carry_bf16", "c4x4_lock_bf16_stamps", "c4x4_lock_bf16_cw64_stamps", "c4x4_lock_bf16_cw128_stamps", "c4x4_lock_persist_carry_dst", "c4x4_lock_dst_stamps", "c4x4_lock_persist_carry_static", "c4x4_lock_persist_carry_krot", "c4x4_lock_persist_carry_row1", "c4x4_lock_noscale_stamps", "c4x4_lock_noscale", "c4x4_lock_persist_carry_sshuf", "c4x4_lock_persist_carry_sshuf_row1", "c4x4_lock_sshuf_stamps", "c4x4_lock_sshuf_row1_stamps", "c4x4_lock_sshuf", "c4x4_lock_sshuf_row1", "c4x4_lock_bf16_cw64_sshuf", "c4x4_lock_bf16_cw64_sshuf_row1", "c4x4_lock_persist_carry_bf16_cw64", "c4x4_lock_persist_carry_bf16_cw64_sshuf_row1", "c4x4_lock_persist_carry_bf16_cw64_sshuf_row1_tst", "c4x4_lock_persist_carry_bf16b", "c4x4_lock_persist_carry_bf16_cw128_pre3_sshuf_row1_static_spread_split_mode2_msbg", "c4x4_lock_persist_carry_bf16_cw128_pre3_sshuf_row1_static_spread_split_mode2_msbg_sp3_wo2_sega", "c4x4_lock_persist_carry_bf16_cw128_pre3_sshuf_row1_static_spread_split_mode2_msbg_sp3_wo2", "c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_sp3_wo2_sega_op1", "c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_sp3_wo2_sega_op1b", "c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_sp3_wo2_sega_tdmq8", "c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_sp3_wo2_sega_tdmq16", "c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_sp3_wo2_sega_tdmq22", "c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_sp3_wo2_sega_tdmq28", "c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_sp3_wo2_sega_ord3_jit6_tdmq22", "c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_sp3_wo2_sega_jit6_tdmq22", "c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_sp3_wo2_sega_jit4", "c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_sp3_wo2_sega_jit6", "c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_sp3_wo2_sega_jit8", "c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_sp3_wo2_sega_ord3_jit6", "c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_sp3_wo2_sega_ord3", "c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_sp3_wo2_sega_rastc", "c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_sp3_wo2_sega_hreqb_rastc", "c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_sp3_wo2_sega_hreqb", "c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_sp3_wo2_sega_hreq2", "c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_sp3_wo2_sega_dbs", "c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_sp3_wo2_sega_rast_dbs", "c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_sp3_wo2_sega_rast", "c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_sp3_wo2_sega_scw", "c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_sp3_wo2_sega_scf", "c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_sp3_wo2_sega_abll", "c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_sp3_wo2_sega_ord1", "c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_sp3_wo2_sega_ord2", "c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_sp3_wo2_sega_skew", "c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_sp3_wo2_sega_ord1_skew", "c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_sp3_sega", "c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_sp3_wo2_sega", "c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_sp3_segb", "c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_sp3_wo2_segb", "c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_sp3", "c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_sp3_ralru", "c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_sp3_tst", "c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_ralru", "c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_sega", "c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_wo2", "c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_wo1", "c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_wo2_sega", "c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_wo2_segb", "c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_wo1_sega", "c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_wo1_segb", "c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_segb", "c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_segs", "c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_segb_tst", "c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_segs_tst", "c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg", "c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_tst", "c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_mode2_msbg", "c4x4_lock_persist_carry_sshuf_row1_static_spread_split_mode2_msbg_ord1", "c4x4_lock_persist_carry_sshuf_row1_static_spread_split_mode2_msbg_ord2", "c4x4_lock_persist_carry_bf16_cw128_diag_sshuf_row1_static_spread_split_mode2_msbg_ord1", "c4x4_lock_persist_carry_bf16_cw128_diag_sshuf_row1_static_spread_split_mode2_msbg_ord2", "c4x4_lock_persist_carry_sshuf_row1_pre3_static_spread_split_mode2_msbg", "c4x4_lock_persist_carry_sshuf_row1_pre3_static_spread_split_mode2_msbg_tst", "c4x4_lock_persist_carry_sshuf_row1_pre3_static_mode2_msbg", "c4x4_lock_persist_carry_sshuf_row1_static_spreadord_split_mode2_msbg", "c4x4_lock_persist_carry_sshuf_row1_static_spreadord_split_mode2_msbg_tst", "c4x4_lock_persist_carry_bf16_cw128_diag_sshuf_row1_static_spreadord_split_mode2_msbg", "c4x4_lock_persist_carry_bf16_cw128_diag_sshuf_row1_static_spreadord_split_mode2_msbg_tst", "c4x4_lock_persist_carry_sshuf_row1_static_spread_split_mode2_msbg_ralru", "c4x4_lock_persist_carry_sshuf_row1_static_spread_split_mode2_msbg_ralru_tst", "c4x4_lock_persist_carry_bf16_cw128_diag_sshuf_row1_static_spread_split_mode2_msbg_ralru", "c4x4_lock_persist_carry_bf16_cw128_diag_sshuf_row1_static_spread_split_mode2_msbg_ralru_tst", "c4x4_lock_persist_carry_bf16_cw128_diag_hv_sshuf_row1_static_spread_split_mode2_msbg_ralru", "c4x4_lock_persist_carry_bf16_cw128_diag_hv_sshuf_row1_static_spread_split_mode2_msbg_ralru_tst", "c4x4_lock_persist_carry_sshuf_row1_static_spread_split_mode2_msbg", "c4x4_lock_persist_carry_sshuf_row1_static_spread_split_mode2_msbg_tst", "c4x4_lock_persist_carry_sshuf_row1_static_mode2_msbg", "c4x4_lock_persist_carry_bf16_cw128_diag_sshuf_row1_static_spread_split_mode2_msbg", "c4x4_lock_persist_carry_bf16_cw128_diag_sshuf_row1_static_spread_split_mode2_msbg_tst", "c4x4_lock_persist_carry_bf16_cw128_diag_sshuf_row1_static_mode2_msbg", "c4x4_lock_persist_carry_bf16_cw128_diag_hv_sshuf_row1_static_spread_split_mode2_msbg", "c4x4_lock_persist_carry_bf16_cw128_diag_hv_sshuf_row1_static_spread_split_mode2_msbg_tst", "c4x4_lock_persist_carry_bf16_cw128_diag_hv_sshuf_row1_static_mode2_msbg", "c4x4_lock_persist_carry_sshuf_row1_static_mode2", "c4x4_lock_persist_carry_sshuf_row1_static_spread_split_mode2", "c4x4_lock_persist_carry_sshuf_row1_static_spread_split_mode2_tst", "c4x4_lock_persist_carry_sshuf_row1_static_spread_split", "c4x4_lock_persist_carry_sshuf_row1_static", "c4x4_lock_persist_carry_bf16_cw128_diag_sshuf_row1_static_mode2", "c4x4_lock_persist_carry_bf16_cw128_diag_sshuf_row1_static_spread_split_mode2", "c4x4_lock_persist_carry_bf16_cw128_diag_sshuf_row1_static_spread_split_mode2_tst", "c4x4_lock_persist_carry_bf16_cw128_diag_sshuf_row1_static_spread_split", "c4x4_lock_persist_carry_bf16_cw128_diag_sshuf_row1_static", "c4x4_lock_persist_carry_bf16_cw128_diag_hv_sshuf_row1_static_mode2", "c4x4_lock_persist_carry_bf16_cw128_diag_hv_sshuf_row1_static_spread_split_mode2", "c4x4_lock_persist_carry_bf16_cw128_diag_hv_sshuf_row1_static_spread_split_mode2_tst", "c4x4_lock_persist_carry_bf16_cw128_diag_hv_sshuf_row1_static_spread_split", "c4x4_lock_persist_carry_bf16_cw128_diag_hv_sshuf_row1_static", "c4x4_lock_persist_carry_bf16_cw128_diag_sshuf_row1_mode2", "c4x4_lock_persist_carry_bf16_cw128_diag_sshuf_row1_spread_split_mode2", "c4x4_lock_persist_carry_bf16_cw128_diag_sshuf_row1_spread_split_mode2_tst", "c4x4_lock_persist_carry_bf16_cw128_diag_sshuf_row1_mode2_tst", "c4x4_lock_persist_carry_bf16_cw128_diag_hv_sshuf_row1_mode2", "c4x4_lock_persist_carry_bf16_cw128_diag_hv_sshuf_row1_spread_split_mode2", "c4x4_lock_persist_carry_bf16_cw128_diag_hv_sshuf_row1_spread_split_mode2_tst", "c4x4_lock_persist_carry_bf16_cw128_diag_hv_sshuf_row1_mode2_tst", "c4x4_lock_persist_carry_sshuf_row1_mode2", "c4x4_lock_persist_carry_sshuf_row1_spread", "c4x4_lock_persist_carry_sshuf_row1_spread_mode2", "c4x4_lock_persist_carry_sshuf_row1_spread_split", "c4x4_lock_persist_carry_sshuf_row1_spread_split_mode2", "c4x4_lock_persist_carry_sshuf_row1_mode2_tst", "c4x4_lock_persist_carry_sshuf_row1_spread_tst", "c4x4_lock_persist_carry_sshuf_row1_spread_mode2_tst", "c4x4_lock_persist_carry_sshuf_row1_spread_split_tst", "c4x4_lock_persist_carry_sshuf_row1_spread_split_mode2_tst", "c4x4_lock_persist_carry_bf16_cw128_diag_hv_sshuf_row1", "c4x4_lock_persist_carry_bf16_cw128_diag_hv_sshuf_row1_tst", "c4x4_lock_persist_carry_bf16_cw128_diag_hv", "c4x4_lock_persist_carry_bf16_cw128_pad272b_sshuf_row1", "c4x4_lock_persist_carry_bf16_cw128_pad272b_sshuf_row1_tst", "c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1", "c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_tst", "c4x4_lock_persist_carry_bf16_cw128_pad272", "c4x4_lock_persist_carry_bf16_cw128_pad272_tst", "c4x4_lock_persist_carry_bf16_cw128_diag_sshuf_row1_cpol10_tst", "c4x4_lock_persist_carry_bf16_cw128_diag_sshuf_row1_cpol20_tst", "c4x4_lock_persist_carry_bf16_cw128_diag_sshuf_row1_cpol60_tst", "c4x4_lock_persist_carry_bf16_cw128_diag_sshuf_row1_cpol12_tst", "c4x4_lock_persist_carry_bf16_cw128_diag_sshuf_row1_cpol62_tst", "c4x4_lock_persist_carry_bf16_cw128_diag_sshuf_row1_vs32_tst", "c4x4_lock_persist_carry_bf16_cw128_diag_sshuf_row1_vs64_tst", "c4x4_lock_persist_carry_bf16_cw128_diag_sshuf_row1_vs96_tst", "c4x4_lock_persist_carry_bf16_cw128_diag_sshuf_row1_vs64", "c4x4_lock_persist_carry_bf16_cw128_diag_sshuf_row1_vs64_cpol60_tst", "c4x4_lock_persist_carry_bf16_cw128_diag_sshuf_row1_dov_tst", "c4x4_lock_persist_carry_bf16_cw128_diag_sshuf_row1_halfst_tst", "c4x4_lock_persist_carry_bf16_cw128_diag_sshuf_row1_nostore_tst", "c4x4_lock_persist_carry_bf16_cw128_diag_sshuf_row1_dov", "c4x4_lock_persist_carry_bf16_cw128_diag", "c4x4_lock_persist_carry_bf16_cw128_diag_sshuf_row1", "c4x4_lock_persist_carry_bf16_cw128_diag_tst", "c4x4_lock_persist_carry_bf16_cw128_diag_sshuf_row1_tst", "c4x4_lock_bf16_cw128_diag", "c4x4_lock_bf16_cw128_diag_sshuf_row1", "c4x4_lock_persist_carry_sshuf_row1_xbub", "c4x4_lock_persist_carry_sshuf_row1_xbub_tst", "c4x4_lock_persist_carry_sshuf_row1_ahead2", "c4x4_lock_persist_carry_sshuf_row1_ahead2_xbub", "c4x4_lock_persist_carry_sshuf_row1_ahead2_xbub_tst", "c4x4_lock_persist_carry_sshuf_row1_ahead2_tst", "c4x4_lock_persist_carry_sshuf_row1_pre3", "c4x4_lock_persist_carry_sshuf_row1_pre3_tst", "c4x4_lock_persist_carry_bf16b_sshuf_row1", "c4x4_lock_persist_carry_bf16b_sshuf_row1_tst", "c4x4_lock_bf16b_sshuf_row1_stamps", "c4x4_lock_persist_carry_sshuf_row1_tst", "c4x4_lock_persist_carry_bf16_cw64_sshuf", "c4x4_lock_wsc_stamps", "c4x4_lock_row1_wsc_stamps", "c4x4_lock_persist_carry_wsc", "c4x4_lock_persist_carry_row1_wsc", "c4x4_lock_row1_stamps", "c4x4_lock_bf16", "c4x4_lock_bf16_cw64", "c4x4_lock_bf16_cw128", "c4x4_lock_dst", "c4x4_lock_nostore", "c4x4_lock_nostore_stamps", "c4x4_lock_nowin", "c4x4_lock_nowin_nostore", "c4x4_lock_nowin_nostore_stamps", "c4x4_lock_krot", "c4x4_lock_persist_carry_dov", "c4x4_lock_ord1_stamps", "c4x4_lock_ord2_stamps", "c4x4_lock_persist_carry_ord1", "c4x4_lock_persist_carry_ord2", "c4x4_lock_persist_carry_pre3", "c4x4_lock_pre3_stamps", "c4x4_lock_persist_carry_th2_5", "c4x4_lock_persist_carry_th5_2", "c4x4_lock_persist_carry_th2_2", "c4x4_lock_persist_carry_th5_5", "c4x4_lock_persist_carry_th2_0", "c4x4_lock_persist_carry_th0_5", "c4x4_lock_persist_carry_nostore"].contains(&rest) {
            return Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x256_ks4_s2_cluster(name, 4, 4));
        }
        if ["hoist", "hoist_stamps", "nowin_stamps"].contains(&rest) {
            return Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x256_ks4_s2(name, false, true));
        }
    }
    if let Some(rest) = name.strip_prefix("exp_gemm_g1250_tdm_stage_f4_256x256_ks4_s2_") {
        if rest == "bf16_roles" || rest == "bf16_roles_stamps" {
            return Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x256_ks4_s2_bf16(name, true));
        }
    }
    // skinny-M experiment (64 x 32 tile, deep ring)
    // the shipped skinny-M (decode) kernels: bf16 output, M padded to 64 (the A / scale / C buffers hold a multiple of 64 rows; rows >= M of C are undefined)
    if ["gemm_g1250_tdm_stage_f4_64x32_ks4_s4_epit_roles_lazy_bf16_e7", "gemm_g1250_tdm_stage_f4_64x64_ks4_s2_epit_roles_bf16_e7", "gemm_g1250_tdm_stage_f4_64x32_ks4_s2_epit_roles_bf16_e7"].contains(&name) {
        return Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_skinny(name));
    }
    for bmp in ["64x32", "64x64", "64x128", "128x32", "128x64", "256x32", "256x64"] {
        if let Some(rest) = name.strip_prefix(&format!("exp_gemm_g1250_tdm_stage_f4_{bmp}_ks4_s")) {
            let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            let tail = &rest[digits.len()..];
            if let Some(tokens) = tail.strip_prefix("_epit_roles") {
                if !digits.is_empty()
                    && digits.parse::<u32>().map_or(false, |d| (2..=12).contains(&d))
                    && tokens.split('_').filter(|s| !s.is_empty()).all(|t| ["lazy", "sshuf", "pre3", "stamps", "bf16", "e6", "e7"].contains(&t))
                {
                    return Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_skinny(name));
                }
            }
        }
    }
    // the 256-K-stage variant (ks 2) of the same experiment
    if let Some(rest) = name.strip_prefix("exp_gemm_g1250_tdm_stage_f4_256x256_ks2_s") {
        if rest.len() > 1 && rest[1..].starts_with("_epit_roles_c4x4_lock") && matches!(rest.as_bytes()[0], b'2'..=b'5') {
            let tail = &rest[1 + "_epit_roles_c4x4_lock".len()..];
            if tail.split('_').filter(|s| !s.is_empty()).all(|tok| ["relax", "xmutwait", "xmutkey", "split", "xpipe", "xpipe2", "nowin", "sshuf", "pre3", "stamps", "xnowmma", "xnoload", "persist", "bf16", "rcarry", "cw64", "cw128", "tst", "static", "spread", "mode2", "msbg", "diag", "sshuf", "row1", "xbub", "ahead2", "vloop", "vcarry", "vnocarry", "vnocarry2", "vfour", "vlite", "vburst", "wo2", "wo1", "segv", "vipf", "vchunk", "vchunk2", "vchunkd", "brm", "pad272", "op1", "op1b", "vrow1", "vsch", "vrg", "vrgy", "vrgx", "op1m", "dsc1", "dsc2", "ord1", "ord2", "ord3", "ord4", "rwide", "lp2048", "sbg", "thv", "nat", "padp", "pad8", "zc", "xb2", "cfopt", "cfe", "ralru", "whold8", "whold12", "whold16", "scf", "wbatch", "mulshl", "tdmh", "msbtie", "rast", "rastc", "bf16"].contains(&tok)) {
                return Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x256_ks1_cluster(name));
            }
        }
    }
    // the 128-K-stage deep-ring experiment (see gemm_tdm_stage_f4_256x256_ks1_cluster)
    if let Some(rest) = name.strip_prefix("exp_gemm_g1250_tdm_stage_f4_256x256_ks1_s") {
        if rest.len() > 1 && rest[1..].starts_with("_epit_roles_c4x4_lock") && matches!(rest.as_bytes()[0], b'2'..=b'5') {
            let tail = &rest[1 + "_epit_roles_c4x4_lock".len()..];
            if tail.split('_').filter(|s| !s.is_empty()).all(|tok| ["relax", "xmutwait", "xmutkey", "split", "xpipe", "xpipe2", "nowin", "sshuf", "pre3", "stamps", "xnowmma", "xnoload", "persist", "bf16", "rcarry", "cw64", "cw128", "tst", "static", "spread", "mode2", "msbg", "diag", "sshuf", "row1", "xbub", "ahead2", "vloop", "vcarry", "vnocarry", "vnocarry2", "vfour", "vlite", "vburst", "wo2", "wo1", "segv", "vipf", "vchunk", "vchunk2", "vchunkd", "brm", "pad272", "op1", "op1b", "vrow1", "vsch", "vrg", "vrgy", "vrgx", "op1m", "dsc1", "dsc2", "ord1", "ord2", "ord3", "thv", "nat", "padp", "pad8", "zc", "xb2", "cfopt", "cfe", "ralru", "whold8", "whold12", "whold16", "scf", "wbatch", "mulshl", "tdmh", "msbtie", "rast", "rastc", "bf16"].contains(&tok)) {
                return Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x256_ks1_cluster(name));
            }
        }
    }
    // cluster-shape experiments: exp_..._ks4_s2_epit_roles_c<X>x<Y>_lock (X x Y work-groups per cluster, X * Y <= 16)
    // the shuffled-scale cluster kernels (host SCALE_SHUF=1, aiter's `shuffle_scale_f4` scale layout; metadata `.amdc_scale_preshuffle: 1`), B scales packed two fragments per register (ROW1)
    // (+ `exp_..._sshuf_row1_stamps`: PCC-S with the per-phase stamps, a measuring aid)
    // the bf16-output persistent kernels (multi-tile shapes): swap + B pre-shuffled (host OUT_BF16=1 BPRESHUF=1), 128-column staging chunks with the diagonal lane rotation (conflict-free ds_stores); `_sshuf_row1`: aiter's `shuffle_scale_f4` scale layout
    if ["gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry_bf16_cw128_diag", "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry_bf16_cw128_diag_sshuf_row1", "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry_bf16_cw128_diag_hv_sshuf_row1", "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg", "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_sp3_wo2_sega", "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_sp3_wo2_sega_zc_xb2", "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry_sshuf_row1_static_spread_split_mode2_msbg", "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry_bf16_cw128_diag_sshuf_row1_static_spread_split_mode2_msbg"].contains(&name) {
        return Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x256_ks4_s2_cluster(name, 4, 4));
    }
    // exp: window / scheduler option variants of the BpreShuffle persistent zero-C loop on non-raster grids (`TX` not a multiple of 16, e.g. 28 x 8 = 224 workgroups): `..._zc_xb2_cfe_mulshl_tdmh[_whold<8|12|16>][_msbtie][_sbg][_ord4][_rwide]`
    if let Some(rest) = name.strip_prefix("gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_pad272_persist_static_vloop_pre3_vcarry_vlite_brm_wo2_mode2_msbg_sshuf_row1_vrow1_nat_vsch_vrg_zc_xb2_cfe_mulshl_tdmh_") {
        if !rest.is_empty() && rest.split('_').all(|t| ["whold8", "whold12", "whold16", "msbtie", "sbg", "ord4", "rwide"].contains(&t)) {
            return Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x256_ks1_cluster(name));
        }
    }
    // the 4-slot tiled-operand loops of the aiter ABpreShuffle (`choose_bf16_ab_shuffled`) and BpreShuffle (`choose_bf16_aiter_b_shuffled`) dispatches
    if [
        "gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_persist_static_vloop_pre3_vchunk_vfour_mode2_msbg_sshuf_row1_vrow1_nat_vsch_vrg",
        "gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_pad272_persist_static_vloop_pre3_vcarry_vlite_wo2_mode2_msbg_sshuf_row1_vrow1_nat_vsch_vrg_xb2",
        "gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_pad272_persist_static_vloop_pre3_vcarry_vlite_wo2_mode2_msbg_sshuf_row1_vrow1_nat_vsch_vrg_zc_xb2",
        "gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_pad272_persist_static_vloop_pre3_vcarry_vlite_wo2_mode2_msbg_sshuf_row1_vrow1_nat_vsch_vrg_zc_xb2_rastc",
        "gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_pad272_persist_static_vloop_pre3_vcarry_vlite_brm_wo2_mode2_msbg_sshuf_row1_vrow1_nat_vsch_vrg_xb2",
        "gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_pad272_persist_static_vloop_pre3_vcarry_vlite_brm_wo2_mode2_msbg_sshuf_row1_vrow1_nat_vsch_vrg_zc_xb2",
        "gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_pad272_persist_static_vloop_pre3_vcarry_vlite_brm_wo2_mode2_msbg_sshuf_row1_vrow1_nat_vsch_vrg_zc_xb2_rastc",
        "gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_pad272_persist_static_vloop_pre3_vcarry_vlite_wo2_mode2_msbg_sshuf_row1_vrow1_nat_vsch_vrg_xb2_cfe_mulshl_tdmh_whold8_msbtie",
        "gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_pad272_persist_static_vloop_pre3_vcarry_vlite_wo2_mode2_msbg_sshuf_row1_vrow1_nat_vsch_vrg_zc_xb2_cfe_mulshl_tdmh_whold8_msbtie",
        "gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_pad272_persist_static_vloop_pre3_vcarry_vlite_wo2_mode2_msbg_sshuf_row1_vrow1_nat_vsch_vrg_zc_xb2_rastc_cfe_mulshl_tdmh_whold8_msbtie",
        "gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_pad272_persist_static_vloop_pre3_vcarry_vlite_brm_wo2_mode2_msbg_sshuf_row1_vrow1_nat_vsch_vrg_xb2_cfe_mulshl_tdmh_whold8_msbtie",
        "gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_pad272_persist_static_vloop_pre3_vcarry_vlite_brm_wo2_mode2_msbg_sshuf_row1_vrow1_nat_vsch_vrg_zc_xb2_cfe_mulshl_tdmh_whold8_msbtie",
        "gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_pad272_persist_static_vloop_pre3_vcarry_vlite_brm_wo2_mode2_msbg_sshuf_row1_vrow1_nat_vsch_vrg_zc_xb2_rastc_cfe_mulshl_tdmh_whold8_msbtie",
        "gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_pad272_persist_static_vloop_pre3_vcarry_vlite_wo2_mode2_msbg_sshuf_row1_vrow1_nat_vsch_vrg_zc_xb2_rastc_cfe_mulshl_tdmh_whold12_msbtie_sbg_ord4_rwide",
        "gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_pad272_persist_static_vloop_pre3_vcarry_vlite_brm_wo2_mode2_msbg_sshuf_row1_vrow1_nat_vsch_vrg_zc_xb2_rastc_cfe_mulshl_tdmh_whold12_msbtie_sbg_ord4_rwide",
        "gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_pad272_static_vloop_pre3_vnocarry_vnocarry2_wo2_mode2_msbg_sshuf_row1_vrow1_nat_vsch_vrg_zc_xb2_cfe_mulshl_tdmh_whold8_msbtie",
        "gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_pad272_static_vloop_pre3_vnocarry_vnocarry2_brm_wo2_mode2_msbg_sshuf_row1_vrow1_nat_vsch_vrg_zc_xb2_cfe_mulshl_tdmh_whold8_msbtie",
    ].contains(&name) {
        return Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x256_ks1_cluster(name));
    }
    if ["gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry_sshuf_row1", "gemm_g1250_tdm_stage_f4_256x128_ks4_s2_epit_roles_c4x4_lock_sshuf_row1", "exp_gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry_sshuf_row1_stamps"].contains(&name) {
        return Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x256_ks4_s2_cluster(name, 4, 4));
    }
    // the one-tile-per-CU multicast kernel and its bf16-output form on pre-shuffled scales (host SCALE_SHUF=1; B scales ROW1-packed)
    if [
        "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_sshuf_row1",
        "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_bf16_cw64_sshuf_row1",
        "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_bf16_cw64_pre3_sshuf_row1_nat_mode2_msbg_xb2_cfe_mulshl",
        "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_bf16_cw64_pre3_brm_sshuf_row1_nat_mode2_msbg_xb2_cfe_mulshl",
        "gemm_g1250_tdm_stage_f4_256x128_ks4_s2_epit_roles_c4x4_lock_bf16_cw64_pre3_sshuf_row1_nat_mode2_msbg_xb2_cfe_mulshl",
        "gemm_g1250_tdm_stage_f4_256x128_ks4_s2_epit_roles_c4x4_lock_bf16_cw64_pre3_brm_sshuf_row1_nat_mode2_msbg_xb2_cfe_mulshl",
    ].contains(&name) {
        return Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x256_ks4_s2_cluster(name, 4, 4));
    }
    // the non-cluster 256 x 256 kernel on pre-shuffled scales (host SCALE_SHUF=1)
    if [
        "exp_gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_sshuf",
        "exp_gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_sshuf_row1",
        "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_bf16_cw64_pre3_sshuf_row1_nat_mode2_msbg_xb2_cfe_mulshl",
        "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_bf16_cw64_pre3_brm_sshuf_row1_nat_mode2_msbg_xb2_cfe_mulshl",
    ].contains(&name) {
        return Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x256_ks4_s2(name, false, true));
    }
    // bf16 output (host OUT_BF16=1 BPRESHUF=1; metadata `.amdc_b_preshuffle: 1`): the swapped-operand multicast kernel with the pre-shuffled B, tensor stores of 64-column chunks
    if name == "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_bf16_cw64" {
        return Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x256_ks4_s2_cluster(name, 4, 4));
    }
    if name == "gemm_g1250_tdm_stage_f4_256x128_ks4_s2_epit_roles_c4x4_lock" {
        return Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x256_ks4_s2_cluster(name, 4, 4));
    }
    if let Some(rest) = name.strip_prefix("exp_gemm_g1250_tdm_stage_f4_256x128_ks4_s2_epit_roles_") {
        // the 256 x 128 tile (waves 2 x 2, each 128 x 64) in a lockstep multicast cluster, persistent / carry
        if ["c4x4_lock", "c4x4_lock_persist", "c4x4_lock_persist_carry", "c2x2_lock_persist_carry", "c4x2_lock_persist_carry", "c2x4_lock_persist_carry", "c4x2_lock", "c2x4_lock", "c4x4_lock_sshuf", "c4x4_lock_sshuf_row1"].contains(&rest) {
            let dims: Vec<i32> = rest[1..4].split('x').filter_map(|v| v.parse().ok()).collect();
            return Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x256_ks4_s2_cluster(name, dims[0], dims[1]));
        }
    }
    if let Some(rest) = name.strip_prefix("exp_gemm_g1250_tdm_stage_f4_128x128_ks4_s2_epit_roles_") {
        // the 128 x 128 tile in a lockstep multicast cluster, optionally persistent and carrying the next tile's first stage
        if ["c4x4_lock", "c4x4_lock_persist", "c4x4_lock_persist_carry", "c2x2_lock", "c2x2_lock_persist", "c2x2_lock_persist_carry", "c4x2_lock_persist_carry", "c2x4_lock_persist_carry", "c4x4_lock_persist_carry_stamps", "c4x4_lock_stamps", "c4x4_lock_bf16_cw64", "c4x4_lock_bf16_cw32"].contains(&rest) {
            let dims: Vec<i32> = rest[1..4].split('x').filter_map(|v| v.parse().ok()).collect();
            return Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x256_ks4_s2_cluster(name, dims[0], dims[1]));
        }
    }
    if [
        "gemm_g1250_tdm_stage_f4_128x128_ks4_s2_epit_roles",
        "gemm_g1250_tdm_stage_f4_128x128_ks4_s2_epit_roles_bf16_cw64_pre3_sshuf_row1_nat_mode2_msbg_xb2_cfe_mulshl",
        "gemm_g1250_tdm_stage_f4_128x128_ks4_s2_epit_roles_bf16_cw64_pre3_brm_sshuf_row1_nat_mode2_msbg_xb2_cfe_mulshl",
        "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_sshuf_row1",
        "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_bf16_cw64_sshuf_row1",
        "exp_gemm_g1250_tdm_stage_f4_128x128_ks4_s2_epit_roles_stamps",
        "exp_gemm_g1250_tdm_stage_f4_128x128_ks4_s2_epit_roles_sshuf",
        "exp_gemm_g1250_tdm_stage_f4_128x128_ks4_s2_epit_roles_sshuf_row1",
    ].contains(&name) {
        return Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_128x128_ks4_s2(name));
    }
    if let Some(shape) = name.strip_prefix("exp_gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c").and_then(|r| r.strip_suffix("_lock")) {
        let mut it = shape.split('x');
        if let (Some(x), Some(y)) = (it.next().and_then(|v| v.parse::<i32>().ok()), it.next().and_then(|v| v.parse::<i32>().ok())) {
            if x >= 1 && y >= 1 && x * y <= 16 && x * y > 1 {
                return Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x256_ks4_s2_cluster(name, x, y));
            }
        }
    }
    if let Some(rest) = name.strip_prefix("exp_gemm_g1250_tdm_stage_f4_256x256_ks2_c4x4_lock_") {
        if rest == "stamps" || rest == "relax_stamps" || rest == "defer_stamps" {
            return Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x256_ks2_cluster_stamps(name, rest.starts_with("relax")));
        }
    }
    if let Some(rest) = name.strip_prefix("exp_gemm_g1250_tdm_stage_f4_256x256_ks2_epit_roles_relax_") {
        if ["nobar", "nobar_stamps"].contains(&rest) {
            return Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x256_ks2_epit_stamps(name, true, true));
        }
    }
    if let Some(m) = name.strip_prefix("mla_g1250_qh16_roles_") {
        return crate::probes::g1250_mla_roles::by_mask(m);
    }
    if let Some(m) = name.strip_prefix("mla_g1250_qh16_wsp_") {
        return crate::probes::g1250_ws_pair::by_mask(m);
    }
    if let Some(m) = name.strip_prefix("probe_g1250_bw_pagew_") {
        return crate::probes::g1250_bw::probe_g1250_bw_pagew(m);
    }
    if let Some(m) = name.strip_prefix("probe_g1250_waves_") {
        return crate::probes::g1250_waves::by_mask(m);
    }
    if let Some(m) = name.strip_prefix("mla_g1250_qh16_ph_") {
        return crate::probes::g1250_mla_phase::by_mask(m);
    }
    match name {
        "probe_dma_voff_spill" => Some(crate::probes::probe_dma_voff_spill()),
        "probe_stamp" => Some(crate::probes::probe_stamp()),
        "probe_valu_p1" => Some(crate::probes::tileops::probe_valu_p1()),
        "probe_mem_p1" => Some(crate::probes::tileops::probe_mem_p1()),
        "probe_mfma_p1" => Some(crate::probes::tileops::probe_mfma_p1()),
        "probe_i8_epi" => Some(crate::probes::tileops::probe_i8_epi()),
        "probe_valu_sgpr" => Some(crate::probes::tileops::probe_valu_sgpr()),
        "probe_f8f6f4_p1" => Some(crate::probes::tileops::probe_f8f6f4_p1()),
        "probe_cpol_p1" => Some(crate::probes::tileops::probe_cpol_p1()),
        "probe_cvt_p1" => Some(crate::probes::tileops::probe_cvt_p1()),
        "probe_tr_b16_p1" => Some(crate::probes::tileops::probe_tr_b16_p1()),
        "probe_tr_b16_mfma" => Some(crate::probes::tileops::probe_tr_b16_mfma()),
        "probe_atomic_p1" => Some(crate::probes::tileops::probe_atomic_p1()),
        "probe_lane_p1" => Some(crate::probes::tileops::probe_lane_p1()),
        "probe_fp6" => Some(crate::probes::tileops::probe_fp6()),
        "probe_pkpair" => Some(crate::probes::tileops::probe_pkpair()),
        "probe_pkfma" => Some(crate::probes::tileops::probe_pkfma()),
        "probe_select_f32" => Some(crate::probes::tileops::probe_select_f32()),
        "probe_g1250_add" => Some(crate::probes::g1250::probe_g1250_add()),
        "probe_g1250_math" => Some(crate::probes::g1250::probe_g1250_math()),
        "probe_g1250_tdm" => Some(crate::probes::g1250::probe_g1250_tdm()),
        "probe_g1250_tdm_store_then_load" => Some(crate::probes::g1250::probe_g1250_tdm_store_then_load()),
        "probe_g1250_ldstop_c0" => Some(crate::probes::g1250::probe_g1250_ldstop(0)),
        "probe_g1250_ldstop_c1" => Some(crate::probes::g1250::probe_g1250_ldstop(1)),
        "probe_g1250_ldstop_c2" => Some(crate::probes::g1250::probe_g1250_ldstop(2)),
        "probe_g1250_ldstop_c3" => Some(crate::probes::g1250::probe_g1250_ldstop(3)),
        "probe_g1250_select" => Some(crate::probes::g1250::probe_g1250_select()),
        "probe_g1250_buffer" => Some(crate::probes::g1250::probe_g1250_buffer()),
        "probe_g1250_tdm2d" => Some(crate::probes::g1250::probe_g1250_tdm2d()),
        "probe_g1250_barriers" => Some(crate::probes::g1250::probe_g1250_barriers()),
        "mla_g1250_qh16_ws4T" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_ws4T()),
        "mla_g1250_qh16_wsT" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_wsT()),
        "mla_g1250_qh16_ws2T" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_ws2T()),
        "mla_g1250_qh16_wsQ" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_wsQ()),
        "mla_g1250_qh16_wsK" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_wsK()),
        "mla_g1250_qh16_wsG" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_wsG()),
        "mla_g1250_qh16_wsE3" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_wsE3()),
        "mla_g1250_qh16_wsE2" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_wsE2()),
        "mla_g1250_qh16_wskfN" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_wskfN()),
        "mla_g1250_qh16_ws2W" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_ws2W()),
        "mla_g1250_qh16_wsnt" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_wsnt()),
        "mla_g1250_qh16_wsnl" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_wsnl()),
        "mla_g1250_qh16_w1v" => Some(crate::probes::g1250_mla_w1::mla_g1250_qh16_w1v()),
        "mla_g1250_qh16_w1" => Some(crate::probes::g1250_mla_w1::mla_g1250_qh16_w1()),
        "mla_g1250_qh16_wsC" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_wsC()),
        "mla_g1250_qh16_ws2L" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_ws2L()),
        "mla_g1250_qh16_ws4L" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_ws4L()),
        "mla_g1250_qh16_ws2R" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_ws2R()),
        "mla_g1250_qh16_wsR2" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_wsR2()),
        "mla_g1250_qh16_wsV" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_wsV()),
        "mla_g1250_qh16_ws2P2" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_ws2P2()),
        "mla_g1250_qh16_ws4X" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_ws4X()),
        "mla_g1250_qh16_ws2X" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_ws2X()),
        "mla_g1250_qh16_wsL" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_wsL()),
        "mla_g1250_qh16_wsR" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_wsR()),
        "mla_g1250_qh16_ws4E" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_ws4E()),
        "mla_g1250_qh16_ws2E" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_ws2E()),
        "mla_g1250_qh16_ws4K" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_ws4K()),
        "mla_g1250_qh16_ws4K8" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_ws4K8()),
        "mla_g1250_qh16_ws2K8" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_ws2K8()),
        "mla_g1250_qh16_ws2K" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_ws2K()),
        "mla_g1250_qh16_wsM" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_wsM()),
        "mla_g1250_qh16_ws2M" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_ws2M()),
        "mla_g1250_qh16_ws2C" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_ws2C()),
        "mla_g1250_qh16_ws4F" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_ws4F()),
        "mla_g1250_qh16_ws2F" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_ws2F()),
        "mla_g1250_qh16_wsF" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_wsF()),
        "mla_g1250_qh16_ws4D" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_ws4D()),
        "mla_g1250_qh16_wsP" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_wsP()),
        "mla_g1250_qh16_ws2P" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_ws2P()),
        "mla_g1250_qh16_ws4P" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_ws4P()),
        "mla_g1250_qh16_ws2d" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_ws2d()),
        "mla_g1250_qh16_ws42d" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_ws42d()),
        "mla_g1250_qh16_w1r" => Some(crate::probes::g1250_mla_w1r::mla_g1250_qh16_w1r()),
        "mla_g1250_qh16_w1p" => Some(crate::probes::g1250_mla_w1p::mla_g1250_qh16_w1p()),
        "mla_g1250_qh16_w1i" => Some(crate::probes::g1250_mla_w1::mla_g1250_qh16_w1i()),
        "mla_g1250_qh16_roles" => Some(crate::probes::g1250_mla_roles::mla_g1250_qh16_roles()),
        "mla_g1250_qh16_w1d" => Some(crate::probes::g1250_mla_w1::mla_g1250_qh16_w1d()),
        "mla_g1250_qh16_wse" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_wse()),
        "mla_g1250_qh16_wsm" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_wsm()),
        "mla_g1250_qh16_wsl" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_wsl()),
        "mla_g1250_qh16_ws4" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_ws4()),
        "mla_g1250_qh16_g" => Some(crate::probes::g1250_mla::mla_g1250_qh16_g()),
        "mla_g1250_qh16_wsy" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_wsy()),
        "mla_g1250_qh16_wsq" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_wsq()),
        "mla_g1250_qh16_wsr" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_wsr()),
        "mla_g1250_qh16_wsa" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_wsa()),
        "mla_g1250_qh16_wskf" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_wskf()),
        "mla_g1250_qh16_wsg" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_wsg()),
        "mla_g1250_qh16_ws2" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_ws2()),
        "mla_g1250_qh16_wsb" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_wsb()),
        "mla_g1250_qh16_wss" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_wss()),
        "mla_g1250_qh16_wsst" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_wsst()),
        "mla_g1250_qh16_wssp" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_wssp()),
        "mla_g1250_qh16_wsk" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_wsk()),
        "mla_g1250_qh16_cmb" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_cmb()),
        "mla_g1250_qh16_wsi" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_wsi()),
        "mla_g1250_qh16_wsbr1" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_wsbr1()),
        "mla_g1250_qh16_wsbrg" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_wsbrg()),
        "probe_g1250_varscale4" => Some(crate::probes::g1250_mla_ws::probe_g1250_varscale(name, 4, false)),
        "probe_g1250_varscale4_br" => Some(crate::probes::g1250_mla_ws::probe_g1250_varscale(name, 4, true)),
        "probe_g1250_varscale32" => Some(crate::probes::g1250_mla_ws::probe_g1250_varscale(name, 32, false)),
        "probe_g1250_varscale32_br" => Some(crate::probes::g1250_mla_ws::probe_g1250_varscale(name, 32, true)),
        "mla_g1250_qh16_wsp" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_wsp()),
        "mla_g1250_qh16_wsbm" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_wsbm()),
        "mla_g1250_qh16_wsbr" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_wsbr()),
        "mla_g1250_qh16_wsd" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_wsd()),
        "probe_g1250_tr8" => Some(crate::probes::g1250_mla::probe_g1250_tr8()),
        "probe_g1250_tr16" => Some(crate::probes::g1250_mla::probe_g1250_tr16()),
        "mla_g1250_qh16" => Some(crate::probes::g1250_mla::mla_g1250_qh16()),
        "mla_g1250_qh16_async" => Some(crate::probes::g1250_mla::mla_g1250_qh16_async()),
        "mla_g1250_qh16_s4" => Some(crate::probes::g1250_mla::mla_g1250_qh16_s4()),
        "mla_g1250_qh16_pf" => Some(crate::probes::g1250_mla::mla_g1250_qh16_pf()),
        "mla_g1250_qh16_p1" => Some(crate::probes::g1250_mla_dispatch::mla_g1250_qh16_p1()),
        "mla_g1250_qh16_p2" => Some(crate::probes::g1250_mla_dispatch::mla_g1250_qh16_p2()),
        "mla_g1250_qh16_p4" => Some(crate::probes::g1250_mla_dispatch::mla_g1250_qh16_p4()),
        "mla_g1250_qh16_ws" => Some(crate::probes::g1250_mla_ws::mla_g1250_qh16_ws()),
        "probe_g1250_tdm_ring" => Some(crate::probes::g1250::probe_g1250_tdm_ring()),
        "probe_g1250_bw_load" => Some(crate::probes::g1250_bw::probe_g1250_bw_load()),
        "probe_g1250_bw_tdm" => Some(crate::probes::g1250_bw::probe_g1250_bw_tdm()),
        "probe_g1250_bw_page" => Some(crate::probes::g1250_bw::probe_g1250_bw_page(true)),
        "probe_g1250_bw_page_nopad" => Some(crate::probes::g1250_bw::probe_g1250_bw_page(false)),
        "probe_g1250_bw_page_1wg" => Some(crate::probes::g1250_bw::probe_g1250_bw_page_1wg()),
        "probe_g1250_named" => Some(crate::probes::g1250::probe_g1250_named()),
        "probe_g1250_wide" => Some(crate::probes::g1250::probe_g1250_wide()),
        "probe_g1250_trans" => Some(crate::probes::g1250::probe_g1250_trans()),
        "probe_g1250_trans_rd2" => Some(crate::probes::g1250::probe_g1250_trans_rd2()),
        "probe_g1250_lds_fadd" => Some(crate::probes::g1250::probe_g1250_lds_fadd()),
        "probe_g1250_dpp" => Some(crate::probes::g1250::probe_g1250_dpp()),
        "probe_g1250_permpk16" => Some(crate::probes::g1250::probe_g1250_permpk16()),
        "probe_g1250_permlane" => Some(crate::probes::g1250::probe_g1250_permlane()),
        "probe_g1250_pkmul" => Some(crate::probes::g1250::probe_g1250_pkmul()),
        "probe_g1250_trans_all" => Some(crate::probes::g1250::probe_g1250_trans_all()),
        "probe_g1250_mcast_m0" => Some(crate::probes::g1250::probe_g1250_mcast_with(name, 0, 0, 0)),
        "probe_g1250_mcast_same" => Some(crate::probes::g1250::probe_g1250_mcast_same(name, 0, 0, 0b11, 4096, false, 0, true)),
        "probe_g1250_mcast_scan_m0" => Some(crate::probes::g1250::probe_g1250_mcast_scan(name, 0)),
        "probe_g1250_lds_86784" => Some(crate::probes::g1250::probe_g1250_lds_big(86784)),
        "probe_g1250_lds_163840" => Some(crate::probes::g1250::probe_g1250_lds_big(163840)),
        "probe_g1250_lds_61440" => Some(crate::probes::g1250::probe_g1250_lds_big(61440)),
        "probe_g1250_tdm_hi_4096" => Some(crate::probes::g1250::probe_g1250_tdm_hi(4096)),
        "probe_g1250_tdm_hi_70000" => Some(crate::probes::g1250::probe_g1250_tdm_hi(70000)),
        "probe_g1250_tdm_hi_130000" => Some(crate::probes::g1250::probe_g1250_tdm_hi(130000)),
        "probe_g1250_wmma_fp8" => Some(crate::probes::g1250::probe_g1250_wmma_fp8()),
        "probe_g1250_wmma_fp8_k128" => Some(crate::probes::g1250::probe_g1250_wmma_fp8_k128()),
        "probe_g1250_wmma_f4" => Some(crate::probes::g1250::probe_g1250_wmma_f4()),
        "probe_g1250_wmma_f4_z" => Some(crate::probes::g1250::probe_g1250_wmma_f4_z()),
        "probe_g1250_wmma_f4_row1" => Some(crate::probes::g1250::probe_g1250_wmma_f4_row1()),
        "probe_g1250_cvt_pk8" => Some(crate::probes::g1250::probe_g1250_cvt_pk8()),
        "probe_g1250_wmma_bf16" => Some(crate::probes::g1250::probe_g1250_wmma_bf16()),
        "probe_g1250_wmma_scale_f8f8" => Some(crate::probes::g1250::probe_g1250_wmma_scale_f8f8()),
        "probe_g1250_wmma_scale_f8f4" => Some(crate::probes::g1250::probe_g1250_wmma_scale_f8f4()),
        "probe_g1250_wmma_scale_f4f4" => Some(crate::probes::g1250::probe_g1250_wmma_scale_f4f4()),
        "probe_g1250_bpermute" => Some(crate::probes::g1250::probe_g1250_bpermute()),
        "probe_g1250_gtr16" => Some(crate::probes::g1250::probe_g1250_gtr16()),
        "probe_g1250_gtr4" => Some(crate::probes::g1250::probe_g1250_gtr4()),
        "probe_g1250_store_async" => Some(crate::probes::g1250::probe_g1250_store_async()),
        "probe_g1250_nt" => Some(crate::probes::g1250::probe_g1250_nt()),
        "probe_g1250_atomics_f32" => Some(crate::probes::g1250::probe_g1250_atomics_f32()),
        "probe_g1250_clause" => Some(crate::probes::g1250::probe_g1250_clause()),
        "probe_g1250_wave32_reduce" => Some(crate::probes::g1250::probe_g1250_wave32_reduce()),
        "probe_g1250_bweave_nonmatrix" => Some(crate::probes::g1250::probe_g1250_bweave_nonmatrix()),
        "probe_g1250_wmma_scale_mode2" => Some(crate::probes::g1250::probe_g1250_wmma_scale_mode2()),
        "probe_g1250_mx_fp4" => Some(crate::probes::g1250::probe_g1250_mx_quant(name, amdgpu_tile::mx::MxDtype::Fp4E2m1, amdgpu_tile::mx::MxRoundMode::Even)),
        "probe_g1250_mx_fp8" => Some(crate::probes::g1250::probe_g1250_mx_quant(name, amdgpu_tile::mx::MxDtype::Fp8E4m3, amdgpu_tile::mx::MxRoundMode::Ceil)),
        "probe_g1250_wmma_loop" => Some(crate::probes::g1250_bw::probe_g1250_wmma_loop()),
        "probe_g1250_gtr8" => Some(crate::probes::g1250_mla::probe_g1250_gtr8()),
        "gemm_g1250_tdm_fp8_k128" => Some(crate::probes::g1250_gemm::gemm_tdm_fp8(2)),
        "gemm_g1250_tdm_fp8_k192" => Some(crate::probes::g1250_gemm::gemm_tdm_fp8(3)),
        "gemm_g1250_tdm_stage_fp8" => Some(crate::probes::g1250_gemm::gemm_tdm_stage_fp8()),
        "gemm_g1250_tdm_stage_f4" => Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4()),
        "gemm_g1250_tdm_stage_f4_128x128" => Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_128x128()),
        "gemm_g1250_tdm_stage_f4_256x64" => Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x64()),
        "gemm_g1250_tdm_stage_f4_256x256_ks2" => Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x256_ks2()),
        "gemm_g1250_tdm_stage_f4_256x256_ks2_c2x2" => Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x256_ks2_cluster(name, 2, 2)),
        "gemm_g1250_tdm_stage_f4_256x256_ks2_c2x2_lock" => Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x256_ks2_cluster_lock(name, 2, 2)),
        "gemm_g1250_tdm_stage_f4_256x256_ks2_c4x4_lock" => Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x256_ks2_cluster_lock(name, 4, 4)),
        "gemm_g1250_tdm_stage_f4_256x256_ks2_c4x4" => Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x256_ks2_cluster(name, 4, 4)),
        "gemm_g1250_tdm_stage_f4_256x256_ks2_hb" => Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x256_ks2_hb()),
        "gemm_g1250_tdm_stage_f4_256x256_ks2_pad" => Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x256_ks2_pad()),
        "gemm_g1250_tdm_stage_f4_256x256_ks2_nopad" => Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x256_ks2_nopad()),
        "gemm_g1250_tdm_stage_f4_256x256_ks2_epib" => Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x256_ks2_epi(name, 1)),
        "gemm_g1250_tdm_stage_f4_256x256_ks2_epit" => Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x256_ks2_epi(name, 2)),
        "gemm_g1250_tdm_stage_f4_256x256_ks2_epit_roles" => Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x256_ks2_epi_opts(name, 2, false, true)),
        "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles" => Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x256_ks4_s2(name, false, true)),
        "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_bf16p_roles" => Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x256_ks4_s2_bf16p(name, true)),
        "gemm_g1250_tdm_stage_f4_192x256_ks4_s2_epit_roles" => Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_192x256_ks4_s2(name, true)),
        "gemm_g1250_tdm_stage_f4_192x256_ks2_epit_roles" => Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_192x256_ks2(name, false, true)),
        "gemm_g1250_tdm_stage_f4_192x256_ks2_epit_roles_relax" => Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_192x256_ks2(name, true, true)),
        "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c2x2_lock" => Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x256_ks4_s2_cluster(name, 2, 2)),
        "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock" => Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x256_ks4_s2_cluster(name, 4, 4)),
        "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry" => Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x256_ks4_s2_cluster(name, 4, 4)),
        "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_stamps" => Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x256_ks4_s2_cluster(name, 4, 4)),
        "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit" => Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x256_ks4_s2(name, false, false)),
        "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_stamps" => Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x256_ks4_s2(name, false, true)),
        "gemm_g1250_tdm_stage_f4_256x256_ks2_epit_roles_relax_stamps" => Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x256_ks2_epit_stamps(name, true, true)),
        "gemm_g1250_tdm_stage_f4_256x256_ks2_epit_roles_relax_persist" => Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x256_ks2_epit_persist(name, true, true)),
        "gemm_g1250_tdm_stage_f4_256x256_ks2_epit_roles_swz8" => Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x256_ks2_epit_swz(name, false, true, 8)),
        "gemm_g1250_tdm_stage_f4_256x256_ks2_epit_roles_relax_swz8" => Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x256_ks2_epit_swz(name, true, true, 8)),
        "gemm_g1250_tdm_stage_f4_256x256_ks2_epit_roles_relax_swz4" => Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x256_ks2_epit_swz(name, true, true, 4)),
        "gemm_g1250_tdm_stage_f4_256x256_ks2_epit_roles_relax_swz16" => Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x256_ks2_epit_swz(name, true, true, 16)),
        "gemm_g1250_tdm_stage_f4_256x256_ks2_epit_c4x4_lock" => Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x256_ks2_epit_cluster(name, 4, 4)),
        "gemm_g1250_tdm_stage_f4_256x256_ks2_epit_c2x2_lock" => Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x256_ks2_epit_cluster(name, 2, 2)),
        "gemm_g1250_tdm_stage_f4_256x256_ks2_epit_roles_relax" => Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x256_ks2_epi_opts(name, 2, true, true)),
        "gemm_g1250_tdm_stage_f4_256x256_ks2_ss" => Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x256_ks2_ss()),
        "gemm_g1250_tdm_stage_f4_128x128_ks2_persist" => Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_128x128_ks2_persist()),
        "gemm_g1250_tdm_stage_f4_256x128_ks2_persist" => Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x128_ks2_persist()),
        "gemm_g1250_tdm_stage_f4_256x256_ks2_persist" => Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x256_ks2_persist()),
        "gemm_g1250_tdm_stage_f4_256x256_ks2_pad_relax_s4" => Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x256_ks2_pad_ring(name, crate::probes::g1250_gemm::RingOpts { slots: 4, ..Default::default() })),
        "gemm_g1250_tdm_stage_f4_256x256_ks2_c2x2_pad" => Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x256_ks2_cluster_pad(name, 2, 2)),
        "gemm_g1250_tdm_stage_f4_256x256_ks2_c4x4_pad" => Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x256_ks2_cluster_pad(name, 4, 4)),
        "gemm_g1250_tdm_stage_f4_256x256_ks2_pad_relax" => Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_256x256_ks2_pad_relax()),
        "gemm_g1250_tdm_stage_f4_128x128_ks2_pad" => Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_128x128_ks2_pad()),
        "gemm_g1250_tdm_stage_f4_8w_256x64" => Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_8w_256x64()),
        "gemm_g1250_tdm_stage_f4_ks2_grouped" => Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_ks2_grouped()),
        "gemm_g1250_tdm_stage_f4_ks2" => Some(crate::probes::g1250_gemm::gemm_tdm_stage_f4_ks2()),
        "probe_fp4_chain" => Some(crate::probes::tileops::probe_fp4_chain()),
        "probe_ifelse" => Some(crate::probes::tileops::probe_ifelse()),
        "probe_lds_high" => Some(crate::probes::tileops::probe_lds_high()),
        "probe_reload_p1" => Some(crate::probes::tileops::probe_reload_p1()),
        "probe_anylane" => Some(crate::probes::tileops::probe_anylane()),
        "probe_big_addr" => Some(crate::probes::tileops::probe_big_addr()),
        "probe_ptr64_p1" => Some(crate::probes::tileops::probe_ptr64_p1()),
        "probe_tr_b16_mfma2" => Some(crate::probes::tileops::probe_tr_b16_mfma2()),
        "probe_atomic2_p1" => Some(crate::probes::tileops::probe_atomic2_p1()),
        "probe_f8f6f4_plain" => Some(crate::probes::tileops::probe_f8f6f4_plain()),
        "probe_tileop_p1" => Some(crate::probes::tileops::probe_tileop_p1()),
        "probe_dpp_p1" => Some(crate::probes::tileops::probe_dpp_p1()),
        "probe_agpr_ref" => Some(crate::probes::probe_agpr_ref()),
        "probe_agpr_acc" => Some(crate::probes::probe_agpr_acc()),
        "probe_agpr_full" => Some(crate::probes::probe_agpr_full()),
        "probe_agpr_pinned" => Some(crate::probes::probe_agpr_pinned()),
        "probe_store" => Some(crate::probes::probe_store()),
        "probe_math" => Some(crate::probes::probe_math()),
        "probe_mfma" => Some(crate::probes::probe_mfma()),
        "probe_lds" => Some(crate::probes::probe_lds()),
        "gv_audit_region_trust" => Some(crate::verifier_cases::gv_audit_region_trust()),
        "probe_lds_oob" => Some(crate::verifier_cases::probe_lds_oob()),
        "gv_attack_false_contract" => Some(crate::verifier_cases::gv_attack_false_contract()),
        "gv_attack_assume_loop" => Some(crate::verifier_cases::gv_attack_assume_loop()),
        "gv_attack_assume_trusted" => Some(crate::verifier_cases::gv_attack_assume_trusted()),
        "gv_attack_lds_const" => Some(crate::verifier_cases::gv_attack_lds_const()),
        "gv_attack_desc_over" => Some(crate::verifier_cases::gv_attack_desc_over()),
        "gv_attack_buf_wrap" => Some(crate::verifier_cases::gv_attack_buf_wrap()),
        "gv_ok_buf_sentinel" => Some(crate::verifier_cases::gv_ok_buf_sentinel()),
        "gv_attack_clamp_path" => Some(crate::verifier_cases::gv_attack_clamp_path()),
        "probe_expr_ids" => Some(crate::probes::probe_expr_ids()),
        "probe_expr_kernarg" => Some(crate::probes::probe_expr_kernarg()),
        "probe_mfma_scale" => Some(crate::probes::probe_mfma_scale()),
        "probe_lds_self2" => Some(crate::probes::probe_lds_self2()),
        "probe_roles_loop" => Some(crate::probes::probe_roles_loop()),
        "probe_lds_tr_b8" => Some(crate::probes::probe_lds_tr_b8()),
        n if (n.starts_with("gemm_mxfp8_bs_v") || n.starts_with("gemm_a8w8_") || n.starts_with("gemm_a16w16_") || n.starts_with("gemm_a4w4_") || n.starts_with("gemm_a8w4_") || n.starts_with("gemm_a16w4_") || n.starts_with("gemm_splitk_") || n.starts_with("gemm_moe") || n.starts_with("moe_sum_") || n.starts_with("conv2d_bf16_") || n.starts_with("conv3d_bf16_")) && crate::gemm::by_name(n).is_some() => crate::gemm::by_name(n),
        n if (n.starts_with("mori_") || n.starts_with("gemm_a2a_") || n.starts_with("a2a_gemm_")) && crate::comm::by_name(n).is_some() => crate::comm::by_name(n),
        n if n.starts_with("handoff_probe_") => crate::probes::handoff::by_name(n),
        n if n.starts_with("mlp_fp8_") => crate::mlp::by_name(n),
        // P2 (stage library): RMSNorm + per-token fp8 quantization from the generic E / R / Q stages; N in the name (multiple of 512)
        n if n.starts_with("rmsnorm_quant_fp8_n") => crate::norm::by_name(n),
        n if n.starts_with("topk_plain_f32_k") || n.starts_with("topk_per_row_decode_f32_k") || n.starts_with("topk_per_row_prefill_f32_k") => crate::topk::perrow::by_name(n),
        n if n.starts_with("moe_fused_gate_bf16_e") => crate::topk::gate::by_name(n),
        // batch 2: causal conv1d update,
        n if n.starts_with("causal_conv1d_update_bf16_w") || n.starts_with("causal_conv1d_fwd_") => crate::conv::by_name(n),
        // (batch 2 cont.) sampling,
        n if n.starts_with("argmax_bf16_v") || n.starts_with("sample_bf16_v") || n.starts_with("sample_topkp_bf16_v") => crate::sampling::by_name(n),
        // (batch 2 cont.) MoE sorting, dequantization, expert routing, RoPE, KV-cache write
        n if n.starts_with("moe_reduce_bf16_k") || n.starts_with("moe_combine_bf16_k") => crate::moe::reduce::by_name(n),
        n if n.starts_with("moe_sorting_e") => crate::moe::by_name(n),
        n if n.starts_with("moe_count_e") || n.starts_with("moe_scan_e") || n.starts_with("moe_scatter_e") || n.starts_with("moe_scatter_ord_e") => crate::moe::multi::by_name(n),
        n if n.starts_with("dequant_fp8_bf16_") => crate::dequant::by_name(n),
        // (batch 2 cont.)
        n if n.starts_with("topk_softmax_bf16_e") || n.starts_with("topk_softmax_renorm_bf16_e") => crate::topk::by_name(n),
        n if n.starts_with("qknorm_rope_") || n.starts_with("qknorm_rope_kvcache_") || n.starts_with("rope_neox_bf16_h") || n.starts_with("rope_gptj_bf16_h") => crate::rope::by_name(n),
        n if n.starts_with("reshape_cache_flash_bf16_h") || n.starts_with("reshape_cache_flash_fp8_h") || n.starts_with("concat_cache_mla_") || n.starts_with("reshape_cache_blocked_fp8_h") || n.starts_with("reshape_cache_blocked_bf16_h") => crate::cache::by_name(n),
        // batch 2 (docs/op-coverage-memtemplates.md): row kernels, streaming elementwise
        n if n.starts_with("quant_token_bf16_fp8_n") || n.starts_with("quant_token_bf16_int8_n") || n.starts_with("quant_group128_bf16_fp8_n") || n.starts_with("silu_mul_quant_fp8_d") || n.starts_with("situv2_mul_quant_fp8_d") => crate::rows::quant::by_name(n),
        n if n.starts_with("rmsnorm_bf16_n") || n.starts_with("add_rmsnorm_fp8_n") || n.starts_with("gated_rmsnorm_bf16_n") || n.starts_with("gated_rmsnorm_fp8_n") || n.starts_with("add_rmsnorm_bf16_n") || n.starts_with("layernorm_bf16_n") || n.starts_with("softmax_bf16_n") => crate::rows::by_name(n),
        n if n.starts_with("silu_mul_bf16_d") || n.starts_with("silu_mul_limit_bf16_d") || n.starts_with("swiglu_oai_mul_bf16_d") || n.contains("_mul_bias_bf16_d") && (n.starts_with("silu_") || n.starts_with("gelu_") || n.starts_with("swiglu_oai_")) || n == "gelu_bf16" || n.starts_with("gelu_mul_bf16_d") || matches!(n, "silu_bf16" | "gelu_tanh_bf16" | "gelu_fast_bf16" | "relu2_bf16" | "sigmoid_bf16") || n.starts_with("gelu_tanh_mul_bf16_d") || n == "add_bf16" || n == "cvt_f32_bf16" || n == "cvt_bf16_f32" || n == "quant_bf16_fp8_static" || n == "quant_bf16_fp8_static_rt" => crate::eltwise::by_name(n),
        // P3: the same four kernels on the layout layer (amdgpu-layout + amdgpu-isa + amdgpu-tile)
        "fmha_fwd_hd128_mxfp8_v3_vs128" => Some(crate::fmha::fmha_fwd_hd128_mxfp8_v3_vs128()),
        "fmha_fwd_hd128_mxfp8_v3_replica" => Some(crate::fmha::fmha_fwd_hd128_mxfp8_v3_replica()),
        "fmha_fwd_hd128_mxfp8_v3_ring2" => Some(crate::fmha::fmha_fwd_hd128_mxfp8_v3_ring2()),
        "fmha_fwd_hd128_fp8pt_v3" => Some(crate::fmha::fp8pt::fmha_fwd_hd128_fp8pt_v3()),
        "fmha_fwd_hd128_fp8pt_v3_causal" => Some(crate::fmha::fp8pt::fmha_fwd_hd128_fp8pt_v3_causal()),
        "fmha_fwd_hd128_fp8pt_v3_kvsplit" => Some(crate::fmha::fp8pt::fmha_fwd_hd128_fp8pt_v3_kvsplit()),
        "fmha_fwd_hd128_fp8pt_v3_causal_kvsplit" => Some(crate::fmha::fp8pt::fmha_fwd_hd128_fp8pt_v3_causal_kvsplit()),
        "fmha_fwd_hd128_mxfp8_v3_t128" => Some(crate::fmha::fmha_fwd_hd128_mxfp8_v3_t128()),
        "fmha_fwd_hd128_bf16" => Some(crate::fmha::bf16::fmha_fwd_hd128_bf16("fmha_fwd_hd128_bf16", false)),
        "fmha_fwd_hd128_bf16_causal" => Some(crate::fmha::bf16::fmha_fwd_hd128_bf16("fmha_fwd_hd128_bf16_causal", true)),
        "fmha_bwd_dot_hd128_bf16" => Some(crate::fmha::bwd::fmha_bwd_dot("fmha_bwd_dot_hd128_bf16")),
        "fmha_bwd_dq_hd128_bf16" => Some(crate::fmha::bwd::fmha_bwd_dq("fmha_bwd_dq_hd128_bf16", false)),
        "fmha_bwd_dq_hd128_bf16_causal" => Some(crate::fmha::bwd::fmha_bwd_dq("fmha_bwd_dq_hd128_bf16_causal", true)),
        "fmha_bwd_dkdv_hd128_bf16" => Some(crate::fmha::bwd::fmha_bwd_dkdv("fmha_bwd_dkdv_hd128_bf16", false)),
        "fmha_bwd_dkdv_hd128_bf16_causal" => Some(crate::fmha::bwd::fmha_bwd_dkdv("fmha_bwd_dkdv_hd128_bf16_causal", true)),
        "fmha_fwd_hd128_bf16_v3" => Some(crate::fmha::bf16v3::fmha_fwd_hd128_bf16_v3("fmha_fwd_hd128_bf16_v3", false)),
        "fmha_fwd_hd128_bf16_v3_causal" => Some(crate::fmha::bf16v3::fmha_fwd_hd128_bf16_v3("fmha_fwd_hd128_bf16_v3_causal", true)),
        "fmha_fwd_hd128_bf16_v3_causal_q128" => Some(crate::fmha::bf16v3::fmha_fwd_bf16_v3_d("fmha_fwd_hd128_bf16_v3_causal_q128", true, false, 128)),
        "fmha_fwd_hd192_hd128_bf16_v3" => Some(crate::fmha::bf16v3::fmha_fwd_bf16_v3_d("fmha_fwd_hd192_hd128_bf16_v3", false, false, 192)),
        "fmha_fwd_hd192_hd128_bf16_v3_causal" => Some(crate::fmha::bf16v3::fmha_fwd_bf16_v3_d("fmha_fwd_hd192_hd128_bf16_v3_causal", true, false, 192)),
        "fmha_fwd_hd192_hd128_bf16_v3_causal_np" => Some(crate::fmha::bf16v3::fmha_fwd_bf16_v3_d("fmha_fwd_hd192_hd128_bf16_v3_causal_np", true, false, 192)),
        "fmha_fwd_hd192_hd128_bf16_v3_causal_np_q128" => Some(crate::fmha::bf16v3::fmha_fwd_bf16_v3_d("fmha_fwd_hd192_hd128_bf16_v3_causal_np_q128", true, false, 192)),
        "fmha_fwd_hd192_hd128_bf16_v3_ks" => Some(crate::fmha::bf16v3::fmha_fwd_bf16_v3_d("fmha_fwd_hd192_hd128_bf16_v3_ks", false, true, 192)),
        "fmha_fwd_hd192_hd128_bf16_v3_causal_ks" => Some(crate::fmha::bf16v3::fmha_fwd_bf16_v3_d("fmha_fwd_hd192_hd128_bf16_v3_causal_ks", true, true, 192)),
        "fmha_fwd_hd128_bf16_v3_ks" => Some(crate::fmha::bf16v3::fmha_fwd_hd128_bf16_v3_x("fmha_fwd_hd128_bf16_v3_ks", false, true)),
        "fmha_fwd_hd128_bf16_v3_causal_ks" => Some(crate::fmha::bf16v3::fmha_fwd_hd128_bf16_v3_x("fmha_fwd_hd128_bf16_v3_causal_ks", true, true)),
        n if n.starts_with("quant_mxfp6_e2m3_bf16_k") || n.starts_with("quant_mxfp6_e3m2_bf16_k") => crate::rows::mxfp6::by_name(n),
        n if n.starts_with("rmsnorm_quant_mxfp4_bf16_k") => crate::rows::mxnorm::by_name(n),
        n if n.starts_with("quant_mxfp4_bf16_k") || n.starts_with("quant_mxfp8_bf16_k") => crate::rows::mxquant::by_name(n),
        "attn_combine_bf16_hd128_q16" => Some(crate::fmha::bf16v3::attn_combine_bf16_hd128_q16("attn_combine_bf16_hd128_q16")),
        "attn_combine_bf16_hd128" => Some(crate::fmha::decode::attn_combine_bf16_hd128("attn_combine_bf16_hd128")),
        "attn_combine_bf16_sink_hd128" => Some(crate::fmha::decode::attn_combine_bf16_xs("attn_combine_bf16_sink_hd128", 128, false, true)),
        "attn_combine_bf16_sink_hd64" => Some(crate::fmha::decode::attn_combine_bf16_xs("attn_combine_bf16_sink_hd64", 64, false, true)),
        "attn_combine_bf16_hd512" => Some({
            // W6 (docs/w6-laggards.md §6): the MLA combine with the list scheduler (reordering)
            let mut f = crate::fmha::decode::attn_combine_bf16("attn_combine_bf16_hd512", 512);
            f.sched_opts = Some("reorder".to_string());
            f
        }),
        "attn_combine_bf16_hd512_sm" => Some(crate::fmha::decode::attn_combine_bf16_x("attn_combine_bf16_hd512_sm", 512, true)),
        n if n.starts_with("mla_decode_bf16_dv4_p") => n["mla_decode_bf16_dv4_p".len()..].parse::<i32>().ok().filter(|p| p.count_ones() == 1 && (1..=1024).contains(p)).map(|p| crate::fmha::mla::mla_decode_bf16_dv4(n, p)),
        n if n.starts_with("mla_decode_bf16_hp_p") => n["mla_decode_bf16_hp_p".len()..].parse::<i32>().ok().filter(|p| p.count_ones() == 1 && (1..=1024).contains(p)).map(|p| crate::fmha::mla::mla_decode_bf16_hp(n, p)),
        n if n.starts_with("mla_decode_bf16_p") => n["mla_decode_bf16_p".len()..].parse::<i32>().ok().filter(|p| p.count_ones() == 1 && (1..=1024).contains(p)).map(|p| crate::fmha::mla::mla_decode_bf16(n, p)),
        n if n.starts_with("pa_decode16_bf16_hd128_p") && n.ends_with("_c") => n["pa_decode16_bf16_hd128_p".len()..n.len() - 2].parse::<i32>().ok().filter(|p| p.count_ones() == 1 && (16..=1024).contains(p)).map(|p| crate::fmha::decode16::pa_decode16_lastc(n, p)),
        n if n.starts_with("pa_decode16_bf16_hd128_p") && n.ends_with("_f") => n["pa_decode16_bf16_hd128_p".len()..n.len() - 2].parse::<i32>().ok().filter(|p| p.count_ones() == 1 && (1..=1024).contains(p)).map(|p| crate::fmha::decode16::pa_decode16_fused(n, p, 32)),
        n if n.starts_with("pa_decode16_bf16_hd128_p") && n.ends_with("_mtp") => n["pa_decode16_bf16_hd128_p".len()..n.len() - 4].parse::<i32>().ok().filter(|p| p.count_ones() == 1 && (1..=1024).contains(p)).map(|p| crate::fmha::decode16::pa_decode16_mtp(n, p, 32)),
        n if n.starts_with("pa_decode16_fp8tok_hd128_b") => n["pa_decode16_fp8tok_hd128_b".len()..].parse::<i32>().ok().filter(|p| p.count_ones() == 1 && (16..=1024).contains(p)).map(|p| crate::fmha::decode16::pa_decode16_fp8tok(n, p)),
        n if n.starts_with("pa_decode16_fp8_hd128_p") => n["pa_decode16_fp8_hd128_p".len()..].parse::<i32>().ok().filter(|p| p.count_ones() == 1 && (1..=1024).contains(p)).map(|p| crate::fmha::decode16::pa_decode16_x(n, p, 32, true)),
        n if n.starts_with("pa_decode16_bf16_hd128_p") => {
            // pa_decode16_bf16_hd128_p<P>[_k64]
            let rest = &n["pa_decode16_bf16_hd128_p".len()..];
            let (p, kt) = match rest.strip_suffix("_k64") { Some(p) => (p, 64), None => (rest, 32) };
            p.parse::<i32>().ok().filter(|p| p.count_ones() == 1 && (1..=1024).contains(p)).map(|p| crate::fmha::decode16::pa_decode16_bf16_hd128(n, p, kt))
        }
        n if n.starts_with("pa_decode_bf16_hd128_p") => n["pa_decode_bf16_hd128_p".len()..].parse::<i32>().ok().filter(|p| p.count_ones() == 1 && (1..=1024).contains(p)).map(|p| crate::fmha::decode::pa_decode_bf16_hd128(n, p)),
        n if n.starts_with("fmha_fwd_hd") && n.contains("_bf16") => {
            // fmha_fwd_hd<64|128|256>_bf16[_causal][_swa][_group]
            let d = n["fmha_fwd_hd".len()..].split('_').next().and_then(|s| s.parse::<i32>().ok())?;
            matches!(d, 64 | 128 | 256).then(|| crate::fmha::bf16::fmha_fwd_bf16(n, crate::fmha::bf16::AttnCfg { d, causal: n.contains("_causal"), swa: n.contains("_swa"), group: n.contains("_group") }))
        }
        "fmha_fwd_hd128_mxfp8_v3_kvsplit" => Some(crate::fmha::fmha_fwd_hd128_mxfp8_v3_kvsplit()),
        "fmha_fwd_hd128_mxfp8_v3_kvsplit_combine8h" => Some(crate::fmha::fmha_fwd_hd128_mxfp8_v3_kvsplit_combine8h()),
        // scheduler-token A/B variants of the shipped kernels (same code + `Function::sched_opts` tokens on top of the kernel's own preset; no env knobs):
        "probe_dma" => Some(crate::probes::probe_dma()),
        "probe_safeasm_e2e" => Some(crate::probes::probe_safeasm_e2e()),
        "probe_log_store4" => Some(crate::probes::probe_log_store4()),
        "probe_llvm_kernarg" => Some(crate::probes::probe_llvm_kernarg()),
        "probe_llvm_ids" => Some(crate::probes::probe_llvm_ids()),
        "probe_llvm_roles" => Some(crate::probes::probe_llvm_roles()),
        "probe_llvm_lds" => Some(crate::probes::probe_llvm_lds()),
        "probe_llvm_branch" => Some(crate::probes::probe_llvm_branch()),
        "probe_llvm_loop" => Some(crate::probes::probe_llvm_loop()),
        "probe_llvm_atomic" => Some(crate::probes::probe_llvm_atomic()),
        "probe_llvm_maskge" => Some(crate::probes::probe_llvm_maskge()),
        "probe_llvm_k1" => Some(crate::probes::probe_llvm_k1()),
        "probe_llvm_k2" => Some(crate::probes::probe_llvm_k2()),
        "probe_mfma_unscaled" => Some(crate::probes::probe_mfma_unscaled()),
        "probe_mfma_scale_opsel" => Some(crate::probes::probe_mfma_scale_opsel()),
        "probe_buffer_rw" => Some(crate::probes::probe_buffer_rw()),
        "probe_buffer_dyn" => Some(crate::probes::probe_buffer_dyn()),
        "probe_buffer_lds" => Some(crate::probes::probe_buffer_lds()),
        "probe_mfma_cform" => Some(crate::probes::probe_mfma_cform()),
        "probe_store_x2" => Some(crate::probes::probe_store_x2()),
        "probe_cvtchain_dsl" => Some(crate::probes::probe_cvtchain_dsl()),
        "probe_cvtchain_asm" => Some(crate::probes::probe_cvtchain_asm()),
        "probe_la8" => Some(crate::probes::probe_la8()),
        "probe_la8_lite" => Some(crate::probes::probe_la8_lite()),
        "probe_la8_plain_fenced" => Some(crate::probes::probe_la8_plain_fenced()),
        "probe_la8_plain" => Some(crate::probes::probe_la8_plain()),
        "probe_la8_nodrain" => Some(crate::probes::probe_la8_nodrain()),
        "probe_la_verify" => Some(crate::probes::probe_la_verify()),
        "probe_last_arriver" => Some(crate::probes::probe_last_arriver()),
        "probe_last_arriver_lite" => Some(crate::probes::probe_last_arriver_lite()),
        "probe_last_arriver_plain" => Some(crate::probes::probe_last_arriver_plain()),
        "probe_last_arriver_plain_fenced" => Some(crate::probes::probe_last_arriver_plain_fenced()),
        "probe_last_arriver_nofence" => Some(crate::probes::probe_last_arriver_nofence()),
        "probe_dma_tile" => Some(crate::probes::probe_dma_tile()),
        "probe_dma_seq" => Some(crate::probes::probe_dma_seq()),
        "probe_dma_kread" => Some(crate::probes::probe_dma_kread()),
        "probe_dma_map" => Some(crate::probes::probe_dma_map()),
        "probe_smfmac_ones" => Some(crate::probes::probe_smfmac_ones()),
        "probe_smfmac_gen" => Some(crate::probes::probe_smfmac_gen()),
        "probe_lds_tr_b8_gen" => Some(crate::probes::probe_lds_tr_b8_gen()),
        _ => None,
    }
}
