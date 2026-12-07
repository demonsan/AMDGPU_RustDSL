//! G1 of docs/gfx1250-plan.md: the gfx1250 probes compile through the gfx1250 pipeline and the result assembles with the pinned gfx1250
//! assembler (backend.gfx1250.lock: the MI450 nodes' /opt/rocm/llvm/bin/clang; `GFX1250_CLANG` overrides). Skips (loudly) without it.

use std::process::Command;


fn clang() -> Option<String> {
    let c = std::env::var("GFX1250_CLANG").unwrap_or_else(|_| "/opt/rocm/llvm/bin/clang".into());
    let ok = Command::new(&c).arg("--version").output().map(|o| o.status.success()).unwrap_or(false);
    if !ok {
        eprintln!("SKIPPED: no gfx1250 assembler at {c} (set GFX1250_CLANG)");
    }
    ok.then_some(c)
}

#[test]
fn the_probes_compile_for_gfx1250() {
    for k in amdgpu_kernels::gfx1250_kernel_names() {
        let f = amdgpu_kernels::kernel_by_name(k).unwrap_or_else(|| panic!("{k}: not in the registry"));
        let c = amdgpu_codegen::compile_target(&f, "gfx1250").unwrap_or_else(|e| panic!("{k}: {e}"));
        assert!(c.asm.contains(".amdhsa_wavefront_size32 1"), "{k}");
        assert!(!c.asm.contains("s_waitcnt"), "{k}: a gfx950 wait");
    }
}

#[test]
fn the_probes_assemble_for_gfx1250() {
    let Some(cl) = clang() else { return };
    let dir = std::env::temp_dir().join(format!("g1250_emit_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for k in amdgpu_kernels::gfx1250_kernel_names() {
        let f = amdgpu_kernels::kernel_by_name(k).unwrap_or_else(|| panic!("{k}: not in the registry"));
        let c = amdgpu_codegen::compile_target(&f, "gfx1250").unwrap();
        let s = dir.join(format!("{k}.s"));
        let o = dir.join(format!("{k}.co"));
        std::fs::write(&s, &c.asm).unwrap();
        let out = Command::new(&cl)
            .args(["-x", "assembler", "-target", "amdgcn-amd-amdhsa", "-mcpu=gfx1250", "-mcode-object-version=6"])
            .arg(&s)
            .arg("-o")
            .arg(&o)
            .output()
            .unwrap();
        assert!(out.status.success(), "{k}:\n{}\n{}", String::from_utf8_lossy(&out.stderr), c.asm);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn tensor_ops_are_gfx1250_only() {
    let f = amdgpu_kernels::kernel_by_name("probe_g1250_tdm").unwrap();
    let e = amdgpu_codegen::compile(&f).err().expect("gfx950 has no TDM");
    assert!(e.contains("gfx1250"), "{e}");
}

/// The exact-replay form: the vendor assembler's words (DMASK / DIM / VADDR4 zero, TH 2) are emitted verbatim; the named form is the node
/// assembler's spelling of the same operands.
#[test]
fn a_raw_tensor_op_is_emitted_verbatim() {
    let f = amdgpu_kernels::probes::g1250::probe_g1250_tdm_with(Some([0xd0310000, 0x0020_0000, 0x7c7c_2420]));
    let c = amdgpu_codegen::compile_target(&f, "gfx1250").unwrap();
    assert!(c.asm.contains(".long 0xd0310000, 0x00200000, 0x7c7c2420"), "{}", c.asm);
    let n = amdgpu_codegen::compile_target(&amdgpu_kernels::kernel_by_name("probe_g1250_tdm").unwrap(), "gfx1250").unwrap();
    assert!(n.asm.lines().any(|l| l.trim_start().starts_with("tensor_load_to_lds s[")), "{}", n.asm);
    assert!(n.asm.contains("s_wait_tensorcnt 0x0") && n.asm.contains("s_barrier_signal -1"), "{}", n.asm);
}

/// The gfx1250 LLVM tail: the probes without own-only ops compile through the pinned gfx1250 llc (backend.gfx1250.lock) and assemble.
#[test]
fn the_probes_compile_through_the_gfx1250_llvm_tail() {
    let llc = amdgpu_codegen::target::gfx1250::llvm_bin().join("llc");
    if !llc.exists() {
        eprintln!("SKIPPED: no gfx1250 llc at {}", llc.display());
        return;
    }
    let Some(cl) = clang() else { return };
    let dir = std::env::temp_dir().join(format!("g1250_tail_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for k in ["probe_g1250_add", "probe_g1250_math"] {
        let f = amdgpu_kernels::kernel_by_name(k).unwrap_or_else(|| panic!("{k}: not in the registry"));
        let c = amdgpu_codegen::compile_target_with(&f, "gfx1250", "llvm-tail").unwrap_or_else(|e| panic!("{k}: {e}"));
        assert!(c.asm.contains("global_prefetch_b8"), "{k}: LLVM's prologue\n{}", c.asm);
        let s = dir.join(format!("{k}.s"));
        std::fs::write(&s, &c.asm).unwrap();
        let out = Command::new(&cl).args(["-x", "assembler", "-target", "amdgcn-amd-amdhsa", "-mcpu=gfx1250", "-c"]).arg(&s).arg("-o").arg(dir.join(format!("{k}.o"))).output().unwrap();
        assert!(out.status.success(), "{k}:\n{}", String::from_utf8_lossy(&out.stderr));
    }
    let _ = std::fs::remove_dir_all(&dir);
}
/// Exact-replay descriptor support: author directives replace the emitter's, and the preloaded kernarg dwords are SGPR values.
#[test]
fn kernel_descriptor_directives_and_kernarg_preload() {
    use amdgpu_dsl::{DType, Ext, FnBuilder, MemTy, Op, Opnd};
    let mut b = FnBuilder::new("probe_g1250_preload", 64);
    b.arg("out", DType::Ptr, 0, 8);
    b.arg("x", DType::I32, 8, 4);
    b.arg_tensor("out", Ext::c(64 * 4));
    let po = b.let_(Op::KernargPtr { offset: 0 });
    let x = b.let_(Op::KernargPreload { dword: 2 });
    let tid = b.let_(Op::WorkitemId);
    let v = b.let_(Op::AddI32(Opnd::Val(x), Opnd::Val(tid)));
    let off = b.let_(Op::ShlI32(Opnd::Val(tid), Opnd::I32(2)));
    let q = b.let_(Op::PtrAdd { base: Opnd::Val(po), byte_off: Opnd::Val(off) });
    b.store_global(q, 0, v, MemTy::B32, false);
    let mut f = b.finish();
    f.kd = vec![("user_sgpr_kernarg_preload_length".into(), 4), ("inst_pref_size".into(), 16)];
    let c = amdgpu_codegen::compile_target(&f, "gfx1250").unwrap();
    assert!(c.asm.contains(".amdhsa_user_sgpr_count 6") && c.asm.contains(".amdhsa_user_sgpr_kernarg_preload_length 4"), "{}", c.asm);
    assert!(c.asm.contains(".amdhsa_inst_pref_size 16") && c.asm.contains(", s4"), "{}", c.asm);
    let mut g = f.clone();
    g.kd.push(("bogus".into(), 1));
    assert!(amdgpu_codegen::compile_target(&g, "gfx1250").is_err());
    // the IR text keeps the directives
    let t = amdgpu_dsl::ir_text::print(&f);
    assert_eq!(amdgpu_dsl::ir_text::parse(&t).unwrap().kd, f.kd);
    let Some(cl) = clang() else { return };
    let dir = std::env::temp_dir().join(format!("g1250_kd_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let s = dir.join("k.s");
    std::fs::write(&s, &c.asm).unwrap();
    let out = Command::new(&cl).args(["-x", "assembler", "-target", "amdgcn-amd-amdhsa", "-mcpu=gfx1250", "-c"]).arg(&s).arg("-o").arg(dir.join("k.o")).output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let _ = std::fs::remove_dir_all(&dir);
}

/// The kernarg preload's ABI inputs survive the kernel start sequence: the emitter's choice passes, the bug that hung a GPU (the start
/// sequence's scratch pair s[6:7] over preloaded dwords 4-5) is rejected.
#[test]
fn the_preloaded_kernarg_dwords_are_never_clobbered_before_their_copies() {
    let f = amdgpu_kernels::registry::kernel_by_name("probe_g1250_tdm").expect("probe");
    // compiles with the preload on (the emitter's own scratch pair passes the check)
    let asm = amdgpu_codegen::compile_target(&f, "gfx1250").unwrap_or_else(|e| panic!("{e}"));
    assert!(asm.asm.contains(".amdhsa_user_sgpr_kernarg_preload_length"), "preload on");
    amdgpu_codegen::target::gfx1250::start_sequence_check(&f, None).expect("the emitter's pair");
    // mutation: the old fixed pair s[6:7], over preloaded dwords 4-5
    let e = amdgpu_codegen::target::gfx1250::start_sequence_check(&f, Some(6)).err().expect("s[6:7] holds preloaded dwords");
    assert!(e.contains("ABI input"), "{e}");

    // 30-dword opt-in preload (`preload_max = 30`): `s[2..31]` are ABI inputs, so the emitter picks `s[32:33]` and rejects `s[24:25]`
    let f30 = amdgpu_kernels::registry::kernel_by_name("mla_g1250_qh16_p1").expect("mla_g1250_qh16_p1");
    amdgpu_codegen::target::gfx1250::start_sequence_check(&f30, None).expect("30-dword preload emitter pair");
    let e30 = amdgpu_codegen::target::gfx1250::start_sequence_check(&f30, Some(24)).err().expect("s[24:25] holds preloaded dwords 22-23");
    assert!(e30.contains("ABI input"), "{e30}");
}

#[test]
fn all_shipped_gfx1250_kernels_are_in_systematic_sweep() {
    let sweep = amdgpu_kernels::gfx1250_kernel_names();
    for k in amdgpu_kernels::probes::g1250_gemm_dispatch::shipped_kernel_names() {
        assert!(sweep.contains(&k), "shipped GEMM kernel `{k}` is missing from gfx1250_kernel_names()");
    }
    for &k in amdgpu_kernels::probes::g1250_mla_dispatch::shipped_mla_kernel_names() {
        assert!(sweep.contains(&k), "shipped MLA kernel `{k}` is missing from gfx1250_kernel_names()");
    }
}

fn asm_of(name: &str) -> String {
    let f = amdgpu_kernels::kernel_by_name(name).unwrap_or_else(|| panic!("{name}: not in the registry"));
    amdgpu_codegen::compile_target(&f, "gfx1250").unwrap_or_else(|e| panic!("{name}: {e}")).asm
}

fn has_line(asm: &str, prefix: &str) -> bool {
    asm.lines().any(|l| l.trim_start().starts_with(prefix))
}

/// The block-scale converts, the new WMMA atoms and the new memory forms are spelled as the assembler expects.
#[test]
fn the_new_gfx1250_instructions_are_spelled_for_the_assembler() {
    let a = asm_of("probe_g1250_cvt_pk8");
    for mn in ["v_cvt_scalef32_pk8_fp4_f32 v", "v_cvt_scalef32_pk8_fp4_bf16 v", "v_cvt_scalef32_pk8_fp8_f32 v[", "v_cvt_scalef32_pk8_fp8_bf16 v["] {
        assert!(has_line(&a, mn), "{mn}\n{a}");
    }
    assert!(has_line(&asm_of("probe_g1250_wmma_bf16"), "v_wmma_f32_16x16x32_bf16 v["));
    let f8f8 = asm_of("probe_g1250_wmma_scale_f8f8");
    assert!(has_line(&f8f8, "v_wmma_scale_f32_16x16x128_f8f6f4 v[") && !f8f8.contains("matrix_a_fmt") && !f8f8.contains("matrix_b_fmt"), "{f8f8}");
    // FP8 x FP4, zero accumulator: `0` is the C operand; only B is FP4
    let f8f4 = asm_of("probe_g1250_wmma_scale_f8f4");
    assert!(f8f4.lines().any(|l| l.contains("v_wmma_scale_f32_16x16x128_f8f6f4") && l.contains(", 0, v") && l.contains("matrix_b_fmt:MATRIX_FMT_FP4") && !l.contains("matrix_a_fmt")), "{f8f4}");
    let f4f4 = asm_of("probe_g1250_wmma_scale_f4f4");
    assert!(f4f4.lines().any(|l| l.contains("v_wmma_scale_f32_16x16x128_f8f6f4") && l.contains("matrix_a_fmt:MATRIX_FMT_FP4") && l.contains("matrix_b_fmt:MATRIX_FMT_FP4")), "{f4f4}");
    // the scale operands of every scaled form sit below v256 (no MSB window reaches them)
    for k in ["probe_g1250_wmma_scale_f8f8", "probe_g1250_wmma_scale_f8f4", "probe_g1250_wmma_scale_f4f4"] {
        for l in asm_of(k).lines().filter(|l| l.trim_start().starts_with("v_wmma_scale")) {
            let ops: Vec<&str> = l.split(" matrix_").next().unwrap().split(", ").collect();
            for s in &ops[ops.len() - 2..] {
                let n: u32 = s.trim().trim_start_matches('v').parse().unwrap_or_else(|_| panic!("{k}: scale operand `{s}`"));
                assert!(n < 256, "{k}: {l}");
            }
        }
    }
    let t = asm_of("probe_g1250_gtr16");
    assert!(has_line(&t, "global_load_tr16_b128 v[") && has_line(&t, "ds_load_tr16_b128 v["), "{t}");
    let t = asm_of("probe_g1250_gtr4");
    assert!(has_line(&t, "global_load_tr4_b64 v[") && has_line(&t, "ds_load_tr4_b64 v["), "{t}");
    let s = asm_of("probe_g1250_store_async");
    assert!(has_line(&s, "global_store_async_from_lds_b128 v[") && s.contains("s_wait_asynccnt 0x0"), "{s}");
    let p = asm_of("probe_g1250_bpermute");
    assert!(has_line(&p, "ds_bpermute_b32 v") && has_line(&p, "ds_permute_b32 v"), "{p}");
    let at = asm_of("probe_g1250_atomics_f32");
    assert!(has_line(&at, "global_atomic_add_f32 v[") && has_line(&at, "global_atomic_pk_add_bf16 v["), "{at}");
}

/// `CachePolicy::NT` (and the scope bits) compile on gfx1250: a non-temporal hint is `th:TH_LOAD_NT` / `th:TH_STORE_NT`, `sc1` the device scope.
#[test]
fn cache_hints_have_gfx1250_spellings() {
    let a = asm_of("probe_g1250_nt");
    assert!(has_line(&a, "global_load_b32 v1, v[6:7], off th:TH_LOAD_NT"), "{a}");
    assert!(a.lines().any(|l| l.contains("global_load_b32") && l.ends_with("th:TH_LOAD_NT scope:SCOPE_DEV")), "{a}");
    assert!(a.lines().any(|l| l.contains("global_store_b32") && l.ends_with("th:TH_STORE_NT")), "{a}");
    assert!(!a.contains(" nt") && !a.contains(" sc1"), "{a}");
    // the other gfx950 policy spellings: sc0 -> SCOPE_SE, sc0 + sc1 -> SCOPE_SYS, buffer forms
    use amdgpu_codegen::target::gfx1250::emit::respell;
    assert_eq!(respell("global_load_dword v1, v[2:3], off sc0").unwrap(), ["global_load_b32 v1, v[2:3], off scope:SCOPE_SE"]);
    assert_eq!(respell("global_load_dword v1, v[2:3], off sc0 sc1").unwrap(), ["global_load_b32 v1, v[2:3], off scope:SCOPE_SYS"]);
    assert_eq!(respell("global_store_dword v[2:3], v1, off nt sc1").unwrap(), ["global_store_b32 v[2:3], v1, off th:TH_STORE_NT scope:SCOPE_DEV"]);
    assert_eq!(respell("buffer_load_dword v1, v2, s[4:7], 0 offen nt").unwrap(), ["buffer_load_b32 v1, v2, s[4:7], null offen th:TH_LOAD_NT"]);
    assert!(respell("global_load_dword v1, v[2:3], off lds").is_err());
}

/// The opt-in clause token groups back-to-back loads of one kind (2..=16) and nothing else; kernels without it are unchanged.
#[test]
fn clauses_are_opt_in_and_group_runs_of_one_kind() {
    let a = asm_of("probe_g1250_clause");
    assert!(a.contains("s_clause 0x7\n    global_load_b32") && a.contains("s_clause 0x3\n    ds_load_b32"), "{a}");
    assert_eq!(a.matches("s_clause").count(), 2, "{a}");
    for k in ["probe_g1250_add", "probe_g1250_wmma_fp8", "probe_g1250_tdm"] {
        assert!(!asm_of(k).contains("s_clause"), "{k}");
    }
    // the `clause` lowering token does the same as the kernel-descriptor entry
    let mut f = amdgpu_kernels::kernel_by_name("probe_g1250_clause").unwrap();
    f.kd.retain(|(k, _)| k != "clause");
    f.lower_opts.push("clause".into());
    assert_eq!(amdgpu_codegen::compile_target(&f, "gfx1250").unwrap().asm, a);
    // the same kernel without the token has no clause
    let mut f = amdgpu_kernels::kernel_by_name("probe_g1250_clause").unwrap();
    f.kd.retain(|(k, _)| k != "clause");
    assert!(!amdgpu_codegen::compile_target(&f, "gfx1250").unwrap().asm.contains("s_clause"));
    // the pass itself: runs of 2..=16, longer runs cut (never a lone load behind), other kinds / waits / stores end a run, loads of different kinds do not mix
    use amdgpu_codegen::target::gfx1250::emit::clause_form;
    let ld = |n: usize, mn: &str| (0..n).map(|k| format!("    {mn} v{k}, v[40:41], off offset:{}\n", 4 * k)).collect::<String>();
    assert_eq!(clause_form(&ld(1, "global_load_b32")), ld(1, "global_load_b32"));
    assert_eq!(clause_form(&ld(2, "global_load_b32")), format!("    s_clause 0x1\n{}", ld(2, "global_load_b32")));
    assert_eq!(clause_form(&ld(16, "global_load_b32")), format!("    s_clause 0xf\n{}", ld(16, "global_load_b32")));
    let seventeen = clause_form(&ld(17, "global_load_b32"));
    assert!(seventeen.starts_with("    s_clause 0xe\n") && seventeen.contains("    s_clause 0x1\n") && seventeen.matches("s_clause").count() == 2, "{seventeen}");
    let thirty_three = clause_form(&ld(33, "global_load_b32"));
    // (16 + 15 + 2: no clause of a single load, no run left over)
    let heads: Vec<&str> = thirty_three.lines().filter(|l| l.contains("s_clause")).map(|l| l.trim()).collect();
    assert_eq!(heads, ["s_clause 0xf", "s_clause 0xe", "s_clause 0x1"], "{thirty_three}");
    assert_eq!(thirty_three.lines().filter(|l| l.contains("global_load_b32")).count(), 33);
    let mixed = format!("{}{}    s_wait_loadcnt 0x0\n{}    global_store_b32 v[2:3], v1, off\n{}", ld(2, "global_load_b32"), ld(2, "ds_load_b32"), ld(3, "global_load_b32"), ld(2, "global_load_async_to_lds_b128"));
    let c = clause_form(&mixed);
    assert_eq!(c.matches("s_clause").count(), 3, "{c}");
    assert!(!c.contains("s_clause 0x1\n    global_load_async") && !c.contains("s_clause 0x1\n    global_store"), "{c}");
}

/// Wave32 reductions: no `v_permlane32_swap` (a wave32 has two rows), one `v_permlane_xor_b32` (mask 16, group 32) per 32-lane group reduction and no `ds_bpermute` / lane-id select.
#[test]
fn wave32_reductions_use_row_steps_and_one_permlane_xor() {
    let a = asm_of("probe_g1250_wave32_reduce");
    assert!(!a.contains("permlane32") && !a.contains("ds_bpermute"), "{a}");
    assert_eq!(a.lines().filter(|l| l.trim_start().starts_with("v_permlane_xor_b32") && l.contains(", 16, 32")).count(), 2, "{a}");
    assert!(a.contains("quad_perm:[1,0,3,2]") && a.contains("row_ror:8") && a.contains("row_half_mirror"), "{a}");
}

/// The back-end Weaver weaves stages without a matrix op: the fillers go in behind the skeleton's loads (and not before: the unwoven build keeps
/// the loads back to back).
#[test]
fn bweave_composes_stages_without_matrix_ops() {
    let load_gaps = |weave: bool| -> usize {
        let f = amdgpu_kernels::probes::g1250::probe_g1250_bweave_nonmatrix_with("probe_g1250_bweave_nonmatrix", weave);
        let asm = amdgpu_codegen::compile_target(&f, "gfx1250").unwrap().asm;
        let body: Vec<&str> = asm.lines().map(|l| l.trim()).filter(|l| l.starts_with("v_") || l.starts_with("global_load")).collect();
        let loads: Vec<usize> = body.iter().enumerate().filter(|(_, l)| l.starts_with("global_load_b128")).map(|(k, _)| k).collect();
        assert_eq!(loads.len(), 4, "{asm}");
        // VALU math instructions (v_mul_f32 / v_add_f32) between the first and the last load
        body[loads[0]..loads[3]].iter().filter(|l| l.starts_with("v_mul_f32") || l.starts_with("v_add_f32")).count()
    };
    assert_eq!(load_gaps(false), 0, "unwoven: the loads are adjacent");
    assert!(load_gaps(true) >= 6, "woven: the filler math sits between the loads");
}
