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
