//! The `ifskip` lowering token (gfx1250): `if (leader) s_barrier_signal -3` stays inside its block as a branch over the one signal to a
//! local label (`MOp::SBarrierSignalSkip`), so a window with a leader-only cluster signal is one block for the scheduler. The strict
//! verifiers run as usual; the emitted text encodes with our encoder and keeps every barrier operation of the default form.

const K: &str = "exp_gemm_g1250_tdm_stage_f4_256x256_ks1_s5_epit_roles_c4x4_lock_relax_xpipe2_sshuf_pre3";

fn count(asm: &str, p: &str) -> usize {
    asm.lines().filter(|l| l.trim().starts_with(p)).count()
}

#[test]
fn ifskip_keeps_the_signal_in_the_block_and_encodes() {
    let Some(f) = amdgpu_kernels::kernel_by_name(K) else { return };
    let base = amdgpu_codegen::compile_target(&f, "gfx1250").expect("default form");
    let mut opts = amdgpu_codegen::lower::current_opts();
    opts.push("ifskip".into());
    let refs: Vec<&str> = opts.iter().map(|s| s.as_str()).collect();
    let skip = amdgpu_codegen::lower::with_opts(&refs, || amdgpu_codegen::compile_target(&f, "gfx1250")).expect("ifskip form");
    // the local labels exist, and every barrier operation of the default form is still there
    assert!(skip.asm.lines().any(|l| l.trim().starts_with(".Lsk")), "no skip label in the ifskip form");
    for p in ["s_barrier_signal -3", "s_barrier_wait -3", "s_barrier_signal -1", "s_barrier_wait -1", "s_wait_tensorcnt"] {
        assert_eq!(count(&base.asm, p), count(&skip.asm, p), "`{p}` count differs between the default and the ifskip form");
    }
    // fewer blocks: every leader if lost its two blocks
    let labels = |a: &str| a.lines().filter(|l| l.starts_with("BB")).count();
    assert!(labels(&skip.asm) < labels(&base.asm), "ifskip did not remove blocks");
    let body: String = skip.asm.lines().take_while(|l| !l.starts_with(".size")).collect::<Vec<_>>().join("\n");
    amdgpu_codegen::amdgpu_target::gfx1250_co::encode_text(&body).expect("the ifskip form encodes");
}
