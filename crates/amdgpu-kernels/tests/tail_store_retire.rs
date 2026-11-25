//! `g5:persistent_tile_overlap_stores`: an epilogue tensor store left in flight into the next tile is retired by the first counted
//! `s_wait_tensorcnt n` at which n of the wave's tensor operations are YOUNGER than it (in-order completion), and every other wave's write of
//! its bytes must come after the barrier that publishes that retirement.
//!
//! The protocol checker used to retire every tail store at the next tile's first counted wait with n operations "issued before it in the
//! body" - counting the stages the prologue `if` issues on the loop's FIRST tile only. Two real races passed:
//!  * `_op1` / `_op1m` (one tensor operation per wave per stage) on the vlite boundary: the queue [h1, stage 2] under the prologue's constant
//!    `wait_tensor(2)` keeps the half-1 store in flight while one wave reloads the WHOLE slot 3 (16 wrong elements at 16384^2 x 8192);
//!  * the pad272 carry epilogue staged wave-major (slice 2 wave + half) although the carry form declares slots 2 / 3 as half 0 / half 1
//!    (slice 2 half + wave): a wave's half-1 staging sat in slot-2 bytes another wave reloads right after the half-0 stores retire.
//! Both are now rejected (the `_xmut*` tokens rebuild the former code), the fixed kernels accepted.

const BASE: &str = "exp_gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_pad272_persist_static_vloop_vcarry_vlite_wo2_mode2_msbg_sshuf_row1";

fn compile(name: &str) -> Result<(), String> {
    let f = amdgpu_kernels::kernel_by_name(name).unwrap_or_else(|| panic!("no kernel {name}"));
    amdgpu_codegen::compile_target(&f, "gfx1250").map(|_| ())
}

fn assert_tail_race(name: &str) {
    let e = compile(name).err().unwrap_or_else(|| panic!("{name}: compiled (the race is not detected)"));
    assert!(e.contains("GV-TILE-RACE") && e.contains("stays in flight into the next tile"), "{name}: {e}");
}

#[test]
fn op1m_with_the_constant_prologue_wait_is_rejected() {
    assert_tail_race(&format!("{BASE}_vrow1_op1_op1m_vsch_xmutwait"));
    assert_tail_race(&format!("{BASE}_vrow1_op1_xmutwait"));
}

#[test]
fn wave_major_carry_staging_is_rejected() {
    assert_tail_race(&format!("{BASE}_xmutkey"));
}

#[test]
fn the_fixed_kernels_are_accepted() {
    for s in ["", "_vrow1", "_vrow1_op1", "_op1b", "_vrow1_op1_op1m_vsch"] {
        compile(&format!("{BASE}{s}")).unwrap_or_else(|e| panic!("{s}: {e}"));
    }
}
