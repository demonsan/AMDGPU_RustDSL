//! Mode 2 (relaxed scheduling): the text-level wait rule GV-1250-MODE2-WAIT follows the public-LLVM model (SIInsertWaitcnts, expert mode):
//! no operation counts as complete because enough younger ones were issued (counter saturation: the hardware counter may saturate
//! without stalling issue - op1b_vsch read an LDS store's data after 9 younger LDS operations had issued and produced wrong output on
//! hardware, 3 runs of 3), and while VALU operations of several event classes are outstanding only `va_vdst 0` completes one.

fn mode2_violations(body: &str) -> Vec<String> {
    let asm = format!("k:\n    s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2\n{body}    s_endpgm\n");
    amdgpu_codegen::gpu_verify_1250::verify_asm(&asm).into_iter().filter(|v| v.rule == "GV-1250-MODE2-WAIT").map(|v| v.msg).collect()
}

fn stores(n: usize) -> String {
    (0..n).map(|k| format!("    ds_store_b128 v0, v[{}:{}] offset:{}\n", 40 + 4 * k, 43 + 4 * k, 16 * (k + 1))).collect()
}

#[test]
fn overwriting_lds_store_data_after_many_younger_lds_ops_needs_a_wait() {
    // the store of v[4:7], then 9 younger LDS operations, then a VALU overwrites v4
    let bad = mode2_violations(&format!("    ds_store_b128 v0, v[4:7]\n{}    v_mov_b32_e32 v4, 0\n", stores(9)));
    assert!(!bad.is_empty(), "a saturation-only vm_vsrc dependency must be reported");
    // vm_vsrc 6 (the largest count the counter expresses) after 9 younger: completes it
    let ok = mode2_violations(&format!("    ds_store_b128 v0, v[4:7]\n{}    s_wait_alu 0xff9b\n    v_mov_b32_e32 v4, 0\n", stores(9)));
    assert!(ok.is_empty(), "{ok:?}");
}

fn wmmas(n: usize) -> String {
    (0..n).map(|k| format!("    v_wmma_scale_f32_32x16x128_f4 v[{}:{}], v[100:115], v[116:123], v[{}:{}], v124, v125\n", 128 + 16 * k, 143 + 16 * k, 128 + 16 * k, 143 + 16 * k)).collect()
}

#[test]
fn overwriting_a_wmma_source_after_many_younger_wmmas_needs_a_wait() {
    let first = "    v_wmma_scale_f32_32x16x128_f4 v[32:47], v[0:15], v[16:23], v[32:47], v24, v25\n";
    // 8 younger scaled WMMAs = 16 units > 15: formerly "complete by saturation"
    let bad = mode2_violations(&format!("{first}{}    ds_load_b128 v[0:3], v26\n", wmmas(8)));
    assert!(!bad.is_empty(), "a saturation-only va_vdst dependency must be reported");
    let ok = mode2_violations(&format!("{first}{}    s_wait_alu 0xef9f\n    ds_load_b128 v[0:3], v26\n", wmmas(8)));
    assert!(ok.is_empty(), "{ok:?}");
}

#[test]
fn mixed_valu_classes_complete_only_at_zero() {
    let first = "    v_wmma_scale_f32_32x16x128_f4 v[32:47], v[0:15], v[16:23], v[32:47], v24, v25\n";
    // a WMMA, then 2 younger WMMAs and a non-XDL VALU still outstanding: va_vdst 2 would complete it with one class pending, not with two
    let mid = format!("{}    v_add_nc_u32_e32 v210, v211, v212\n", wmmas(2));
    let bad = mode2_violations(&format!("{first}{mid}    s_wait_alu 0x2f9f\n    ds_load_b128 v[0:3], v26\n"));
    assert!(!bad.is_empty(), "mixed classes: only va_vdst 0 completes");
    let ok = mode2_violations(&format!("{first}{mid}    s_wait_alu 0xf9f\n    ds_load_b128 v[0:3], v26\n"));
    assert!(ok.is_empty(), "{ok:?}");
}

