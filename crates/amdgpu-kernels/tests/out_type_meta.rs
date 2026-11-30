//! `.amdc_out_type` (code-object metadata): every f4 TDM GEMM declares the element type of its C matrix, so the hosts refuse a launch whose
//! output setting (OUT_BF16) differs (an f32 kernel against a bf16-sized C wrote past the buffer: a page fault on the node).

fn meta(name: &str) -> String {
    let f = amdgpu_kernels::kernel_by_name(name).unwrap_or_else(|| panic!("{name}"));
    let c = amdgpu_codegen::compile_target(&f, "gfx1250").unwrap_or_else(|e| panic!("{e}"));
    c.asm.lines().filter(|l| l.trim().starts_with(".amdc_out_type")).map(|l| l.trim().to_string()).collect::<Vec<_>>().join("|")
}

#[test]
fn gemms_declare_their_output_type() {
    assert_eq!(meta("gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_sp3_wo2_sega"), ".amdc_out_type: bf16");
    assert_eq!(meta("gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry_sshuf_row1_static_spread_split_mode2_msbg"), ".amdc_out_type: f32");
}

/// The pre-tiled-A dispatch kernel (`choose_bf16_ab_shuffled`): bf16 C, B pre-shuffle mode 3 (A and B tiled in natural row order: the aiter ABpreShuffle layout), shuffled scales: the metadata the hosts check.
#[test]
fn the_ab_shuffled_kernel_declares_its_layouts() {
    for (name, mode_line, has_xb2) in [
        ("gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_persist_static_vloop_pre3_vchunk_vfour_mode2_msbg_sshuf_row1_vrow1_nat_vsch_vrg", ".amdc_b_preshuffle: 3", false),
        ("gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_pad272_persist_static_vloop_pre3_vcarry_vlite_wo2_mode2_msbg_sshuf_row1_vrow1_nat_vsch_vrg_zc_xb2_rastc_cfe_mulshl_tdmh_whold12_msbtie_sbg_ord4_rwide", ".amdc_b_preshuffle: 3", true),
        ("gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_pad272_persist_static_vloop_pre3_vcarry_vlite_brm_wo2_mode2_msbg_sshuf_row1_vrow1_nat_vsch_vrg_zc_xb2_rastc_cfe_mulshl_tdmh_whold12_msbtie_sbg_ord4_rwide", ".amdc_b_preshuffle: 6", true),
        ("gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_pad272_static_vloop_pre3_vnocarry_vnocarry2_wo2_mode2_msbg_sshuf_row1_vrow1_nat_vsch_vrg_zc_xb2_cfe_mulshl_tdmh_whold8_msbtie", ".amdc_b_preshuffle: 3", true),
        ("gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_pad272_static_vloop_pre3_vnocarry_vnocarry2_brm_wo2_mode2_msbg_sshuf_row1_vrow1_nat_vsch_vrg_zc_xb2_cfe_mulshl_tdmh_whold8_msbtie", ".amdc_b_preshuffle: 6", true),
        ("gemm_g1250_tdm_stage_f4_256x128_ks4_s2_epit_roles_c4x4_lock_bf16_cw64_pre3_sshuf_row1_nat_mode2_msbg_xb2_cfe_mulshl", ".amdc_b_preshuffle: 3", true),
        ("gemm_g1250_tdm_stage_f4_256x128_ks4_s2_epit_roles_c4x4_lock_bf16_cw64_pre3_brm_sshuf_row1_nat_mode2_msbg_xb2_cfe_mulshl", ".amdc_b_preshuffle: 6", true),
        ("gemm_g1250_tdm_stage_f4_128x128_ks4_s2_epit_roles_bf16_cw64_pre3_sshuf_row1_nat_mode2_msbg_xb2_cfe_mulshl", ".amdc_b_preshuffle: 3", true),
        ("gemm_g1250_tdm_stage_f4_128x128_ks4_s2_epit_roles_bf16_cw64_pre3_brm_sshuf_row1_nat_mode2_msbg_xb2_cfe_mulshl", ".amdc_b_preshuffle: 6", true),
    ] {
        assert_eq!(meta(name), ".amdc_out_type: bf16");
        let f = amdgpu_kernels::kernel_by_name(name).unwrap();
        let c = amdgpu_codegen::compile_target(&f, "gfx1250").unwrap();
        let has = |k: &str| c.asm.lines().any(|l| l.trim() == k);
        assert!(has(mode_line), "{name}: missing {mode_line}");
        assert!(has(".amdc_scale_preshuffle: 1"), "{name}: scales in the vendor layout");
        assert_eq!(has("s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 2, 1), 1"), has_xb2, "{name}: xb2 setreg");
    }
}

