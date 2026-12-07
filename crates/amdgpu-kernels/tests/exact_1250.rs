//! gfx1250 exact mode (docs/gfx1250-plan.md): the author's split-counter waits, XCNT and - under the relaxed scheduling mode - the
//! `s_wait_alu` dependency waits are verified (target/gfx1250/check.rs), never added to; nothing is inserted into an exact kernel.

use amdgpu_dsl::{ev, DType, Ext, FnBuilder, Function, Op, Opnd, RegRef, WaitCtr};

/// out[tid] = tid through a buffer: kernarg pointer s[8:9], descriptor s[12:15], tid v0, offset v1. `km`: the author waits for the kernarg load; `mode`:
/// the scheduling mode set first (None: not set); `alu`: an `s_wait_alu` before the store (the store reads v1, which a VALU just wrote).
fn tiny(km: bool, mode: Option<u8>, alu: Option<u16>) -> Function {
    let mut b = FnBuilder::new("probe_exact_1250", 64);
    b.arg("o", DType::Ptr, 0x00, 8);
    b.arg_tensor("o", Ext::c(64 * 4));
    b.exact();
    b.lower_opts(&["imm", "sgpr"]);
    if let Some(md) = mode {
        b.set_sched_mode(md);
    }
    let po = b.let_(Op::KernargPtr { offset: 0x00 });
    let tid = b.let_(Op::WorkitemId);
    if km {
        b.wait_counter(WaitCtr::Km, 0);
    }
    let off = b.bind_i32(ev(tid) << 2);
    if let Some(i) = alu {
        b.wait_alu(i);
    }
    let rs = b.buffer_rsrc_sized(po, 64 * 4);
    b.buffer_store_f32(rs, off, Opnd::I32(0), 0, tid);
    b.pin_sgpr_at(RegRef::Val(po), 8);
    b.pin_sgpr_at(RegRef::Val(rs), 12);
    b.pin_vgpr_at(RegRef::Val(tid), 0);
    b.pin_vgpr_at(RegRef::Val(off), 1);
    b.finish()
}

fn compile(f: &Function) -> Result<String, String> {
    amdgpu_codegen::compile_target(f, "gfx1250").map(|c| c.asm)
}

#[test]
fn an_authored_gfx1250_kernel_compiles_without_additions() {
    let asm = compile(&tiny(true, None, None)).unwrap_or_else(|e| panic!("{e}"));
    let body: Vec<&str> = asm.lines().map(|l| l.trim()).filter(|l| l.starts_with("s_") || l.starts_with("v_") || l.starts_with("buffer_")).collect();
    assert!(body.iter().any(|l| l.starts_with("s_wait_kmcnt 0x0")), "{body:?}");
    assert!(!body.iter().any(|l| l.starts_with("s_wait_xcnt") || l.starts_with("v_nop") || l.starts_with("s_mov_b64 s[6:7]")), "nothing added: {body:?}");
}

#[test]
fn a_missing_split_counter_wait_is_named() {
    let r = compile(&tiny(false, None, None));
    let e = r.clone().err().unwrap_or_else(|| panic!("the kernarg pointer is read before its load returned:\n{}", r.unwrap()));
    assert!(e.contains("s_wait_kmcnt"), "{e}");
}

#[test]
fn the_relaxed_scheduling_mode_requires_the_alu_waits() {
    // mode 2: the store (a non-VALU) reads v1, written by the VALU shift just before: va_vdst must be waited
    let e = compile(&tiny(true, Some(2), None)).err().expect("relaxed mode without s_wait_alu");
    assert!(e.contains("va_vdst") && e.contains("relaxed scheduling mode"), "{e}");
    // with the wait (va_vdst = 0, everything else default) it verifies
    compile(&tiny(true, Some(2), Some(0x0f9f))).unwrap_or_else(|e| panic!("{e}"));
    // mode 0 (the default): the hardware checks it, nothing needed
    compile(&tiny(true, Some(0), None)).unwrap_or_else(|e| panic!("{e}"));
}

#[test]
fn the_scheduling_mode_is_exact_only() {
    let mut b = FnBuilder::new("probe_sched_mode", 64);
    b.arg("o", DType::Ptr, 0x00, 8);
    b.set_sched_mode(2);
    let f = b.finish();
    let e = compile(&f).err().expect("not exact");
    assert!(e.contains("exact-mode statement"), "{e}");
}

/// tid -> f32 (v1), rsq (v2, a TRANS), cvt_i32(r) (v3, a VALU reading the TRANS result right after it: the co-execution hazard wants one v_nop),
/// stored through a buffer. `trust`: a TrustHazard before the add; `trust_elsewhere`: one before the store instead (waives nothing).
fn trans(trust: bool, trust_elsewhere: bool) -> Function {
    let mut b = FnBuilder::new("probe_exact_1250_trans", 32);
    b.arg("o", DType::Ptr, 0x00, 8);
    b.arg_tensor("o", Ext::c(32 * 4));
    b.exact();
    b.lower_opts(&["imm", "sgpr"]);
    let po = b.let_(Op::KernargPtr { offset: 0x00 });
    let tid = b.let_(Op::WorkitemId);
    b.wait_counter(WaitCtr::Km, 0);
    let x = b.un(amdgpu_dsl::UnOp::CvtF32I32, tid);
    let r = b.un(amdgpu_dsl::UnOp::RsqF32, x);
    if trust {
        b.trust_hazard("vendor omits the TRANS co-execution v_nop");
    }
    // a conversion: a reader class not proven exempt on hardware (docs/gfx1250-hazards.md), so the v_nop rule applies
    let s = b.un(amdgpu_dsl::UnOp::CvtI32F32, r);
    let s = b.bitcast_f32(s);
    let off = b.bind_i32(ev(tid) << 2);
    let rs = b.buffer_rsrc_sized(po, 32 * 4);
    if trust_elsewhere {
        b.trust_hazard("misplaced");
    }
    b.buffer_store_f32(rs, off, Opnd::I32(0), 0, s);
    b.pin_sgpr_at(RegRef::Val(po), 8);
    b.pin_sgpr_at(RegRef::Val(rs), 12);
    b.pin_vgpr_at(RegRef::Val(tid), 0);
    b.pin_vgpr_at(RegRef::Val(x), 1);
    b.pin_vgpr_at(RegRef::Val(r), 2);
    b.pin_vgpr_at(RegRef::Val(s), 3);
    b.pin_vgpr_at(RegRef::Val(off), 4);
    b.finish()
}

#[test]
fn a_trans_hazard_is_named_and_trust_hazard_waives_exactly_it() {
    let e = compile(&trans(false, false)).err().expect("the add reads the TRANS result right after it");
    assert!(e.contains("hazard") && e.contains("v_nop"), "{e}");
    compile(&trans(true, false)).unwrap_or_else(|e| panic!("{e}"));
    let e = compile(&trans(true, true)).err().expect("a TrustHazard before the store waives nothing");
    assert!(e.contains("TrustHazard") && e.contains("waives nothing"), "{e}");
    let rep = amdgpu_codegen::gpu_verify::verify_ir(&trans(true, false));
    assert_eq!(rep.ledger().hazard_trust, 1, "counted in the certificate");
}

/// A wait immediate beyond the counter's width (6-bit asynccnt: 72) is a compile error, not a silently non-blocking wait.
#[test]
fn a_wait_beyond_the_counter_width_is_a_compile_error() {
    for (c, n) in [(WaitCtr::Async, 72u8), (WaitCtr::Km, 32), (WaitCtr::Ds, 64)] {
        let mut b = FnBuilder::new("probe_wait_range", 32);
        b.wait_counter(c, n);
        let f = b.finish();
        let e = amdgpu_codegen::compile_target(&f, "gfx1250").err().unwrap_or_else(|| panic!("{c:?} {n} must be refused"));
        assert!(e.contains("exceeds"), "{c:?} {n}: {e}");
    }
    let mut b = FnBuilder::new("probe_wait_range_ok", 32);
    b.wait_counter(WaitCtr::Async, 63);
    let f = b.finish();
    amdgpu_codegen::compile_target(&f, "gfx1250").unwrap_or_else(|e| panic!("{e}"));
}

/// A cluster launch's TTMP9 / TTMP7 are cluster ids: the plain workgroup-id ops are a compile error in a kernel that declares a cluster,
/// and keep their lowering without one.
#[test]
fn workgroup_ids_in_a_cluster_launch_are_refused() {
    for op in [Op::WorkgroupIdX, Op::WorkgroupIdY] {
        let mut b = FnBuilder::new("probe_cluster_wgid", 32);
        b.arg("out", DType::Ptr, 0, 8);
        b.arg_tensor("out", Ext::c(64));
        let p = b.let_(Op::KernargPtr { offset: 0 });
        let g = b.let_(op.clone());
        b.store_global(p, 0, g, amdgpu_dsl::MemTy::B32, false);
        let mut f = b.finish();
        amdgpu_codegen::compile_target(&f, "gfx1250").unwrap_or_else(|e| panic!("no cluster: {e}"));
        f.kd.push(("cluster_dims".into(), 4));
        let e = amdgpu_codegen::compile_target(&f, "gfx1250").err().expect("refused in a cluster launch");
        assert!(e.contains("cluster launch"), "{e}");
    }
}

/// A copy of a loop-carried accumulator lane taken before the lane is scaled in place keeps the old value: the gfx1250 value numbering
/// must not redirect the copy's reads to the lane register itself (they would read the scaled value).
#[test]
fn a_copy_of_a_lane_written_in_place_keeps_its_value() {
    let mut b = FnBuilder::new("probe_copy_inplace", 32);
    b.arg("out", DType::Ptr, 0, 8);
    b.arg_tensor("out", Ext::c(1 << 12));
    let p = b.let_(Op::KernargPtr { offset: 0 });
    let z = b.frag_cat(&[Opnd::I32(0); 8]);
    let vars = b.begin_loop(&[(DType::Frag8, Opnd::Val(z))]);
    let o = vars[0];
    let lane = b.frag_slice(Opnd::Var(o), 0, 1);
    // the copy (a VGPR move)
    let copy = b.let_(Op::MovV { ty: DType::I32, a: Opnd::Val(lane) });
    b.var_scale_lane(o, 0, Opnd::F32(2.0));
    b.store_global(p, 0, copy, amdgpu_dsl::MemTy::B32, false);
    let one = b.let_(Op::ConstI32(1));
    let one = b.cmp(amdgpu_dsl::CmpPred::Gt, amdgpu_dsl::CmpTy::I32, one, Opnd::I32(0));
    b.break_if(Opnd::Val(one));
    b.end_loop();
    let f = b.finish();
    let asm = amdgpu_codegen::compile_target(&f, "gfx1250").unwrap_or_else(|e| panic!("{e}")).asm;
    if std::env::var("SHOW_ASM").is_ok() { eprintln!("{asm}"); }
    // the store's data register is not the register the in-place multiply writes
    let mul_dst: Vec<String> = asm.lines().filter(|l| l.trim_start().starts_with("v_mul_f32")).filter_map(|l| l.split_whitespace().nth(1).map(|s| s.trim_end_matches(',').to_string())).collect();
    let store_data: Vec<String> = asm.lines().filter(|l| l.trim_start().starts_with("global_store_b32")).filter_map(|l| l.split_whitespace().nth(2).map(|s| s.trim_end_matches(',').to_string())).collect();
    assert!(!mul_dst.is_empty() && !store_data.is_empty(), "{asm}");
    for s in &store_data {
        assert!(!mul_dst.contains(s), "the stored copy reads the in-place scaled register {s}:\n{asm}");
    }
}

/// Two booleans materialised in one block (`v_cndmask d, 0, 1, vcc` after VCC was taken by another compare) stay two values: a select
/// on the first must not test the second's register (the 2026-11-18 MLA `_wsbr` miscompile: value numbering merged the two
/// materialisations, whose only difference is the implicit VCC input).
#[test]
fn two_materialised_booleans_stay_distinct() {
    let mut b = FnBuilder::new("probe_two_bools", 32);
    b.arg("out", DType::Ptr, 0, 8);
    b.arg_tensor("out", Ext::c(1 << 12));
    let p = b.let_(Op::KernargPtr { offset: 0 });
    let t = b.let_(Op::WorkitemId);
    let lane = b.let_(Op::AndI32(Opnd::Val(t), Opnd::I32(31)));
    let half = b.let_(Op::LshrI32(Opnd::Val(lane), Opnd::I32(4)));
    let odd = b.let_(Op::AndI32(Opnd::Val(lane), Opnd::I32(1)));
    let c1 = b.cmp(amdgpu_dsl::CmpPred::Eq, amdgpu_dsl::CmpTy::I32, half, Opnd::I32(0));
    let c2 = b.cmp(amdgpu_dsl::CmpPred::Eq, amdgpu_dsl::CmpTy::I32, odd, Opnd::I32(0));
    // c1 used after c2 (VCC holds c2): both are materialised; then each is used again
    let s2 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(c2), a: Opnd::I32(3), b: Opnd::I32(4) });
    let s1 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(c1), a: Opnd::I32(1), b: Opnd::I32(2) });
    let s2b = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(c2), a: Opnd::I32(5), b: Opnd::I32(6) });
    let s1b = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(c1), a: Opnd::I32(7), b: Opnd::I32(8) });
    for (k, v) in [s1, s2, s1b, s2b].into_iter().enumerate() {
        b.store_global(p, 4 * k as u32, v, amdgpu_dsl::MemTy::B32, false);
    }
    let f = b.finish();
    let asm = amdgpu_codegen::compile_target(&f, "gfx1250").unwrap_or_else(|e| panic!("{e}")).asm;
    if std::env::var("SHOW_ASM").is_ok() {
        eprintln!("{asm}");
    }
    // both compares are materialised as 0 / 1 (`v_cndmask d, 0, 1, vcc`), each in its own register
    let mats: Vec<String> = asm.lines().filter(|l| l.contains("v_cndmask_b32") && l.contains(", 0, ")).filter_map(|l| l.split_whitespace().nth(1).map(|s| s.trim_end_matches(',').to_string())).collect();
    let distinct: std::collections::HashSet<&String> = mats.iter().collect();
    assert!(distinct.len() >= 2, "two booleans, one materialisation: {mats:?}\n{asm}");
}

/// Loads whose results are never read: the allocator may give a later load the same destination while the first is in flight. Two
/// loads on the in-order LOADcnt need no wait between them (the younger lands last); the wait self-check accepts it, and a VALU
/// write over an in-flight load's destination still gets its wait (`hazards::pad_inflight_waw`).
#[test]
fn dead_loads_with_reused_destinations_compile() {
    let mut b = FnBuilder::new("probe_dead_loads", 32);
    b.arg("p", DType::Ptr, 0, 8);
    b.arg_tensor("p", Ext::c(1 << 12));
    let p = b.let_(Op::KernargPtr { offset: 0 });
    for k in 0..4u32 {
        let _dead = b.let_(Op::LoadGlobalB128 { base: Opnd::Val(p), byte_off: 64 * k });
    }
    let x = b.let_(Op::LoadGlobalB128 { base: Opnd::Val(p), byte_off: 512 });
    b.store_f32x4(p, 1024, x);
    let f = b.finish();
    let asm = amdgpu_codegen::compile_target(&f, "gfx1250").unwrap_or_else(|e| panic!("{e}")).asm;
    if std::env::var("SHOW_ASM").is_ok() {
        eprintln!("{asm}");
    }
}

/// The wait self-check accepts the compiler's own waits for kernel-opt's MLA debug variants (not registered): a prologue whose Q-fragment
/// loads are stored after more than 63 younger STORES (the shared vmcnt saturation must not retire a load on gfx1250's split counters),
/// an early exit after the first tensor load, and Q loads before the page loop with global stores inside it (operations beyond the known
/// queue at a loop head are not counted as loads).
#[test]
fn mla_debug_variants_get_their_waits() {
    use amdgpu_kernels::probes::g1250_mla_ws as w;
    for f in [w::mla_g1250_qh16_wsx0(), w::mla_g1250_qh16_wsx1(), w::mla_g1250_qh16_wsstd_nowait()] {
        amdgpu_codegen::compile_target(&f, "gfx1250").unwrap_or_else(|e| panic!("{}: {e}", f.name));
    }
}

/// The f32 -> bf16 pair conversion (the bf16 epilogue): `Op::CvtPkBf16F32` lowers to `v_cvt_pk_bf16_f32` on gfx1250 and the in-process
/// encoder accepts it (its encoding is checked against llvm-mc in gfx1250_encoder).
#[test]
fn bf16_pack_lowers_on_gfx1250() {
    let mut b = FnBuilder::new("probe_bf16_pack", 32);
    b.arg("out", DType::Ptr, 0, 8);
    b.arg_tensor("out", Ext::c(1 << 12));
    let p = b.let_(Op::KernargPtr { offset: 0 });
    let t = b.let_(Op::WorkitemId);
    let x = b.un(amdgpu_dsl::UnOp::CvtF32I32, t);
    let y = b.mul_f32(x, Opnd::F32(0.5));
    let pk = b.let_(Op::CvtPkBf16F32(Opnd::Val(x), Opnd::Val(y)));
    let o = b.let_(Op::ShlI32(Opnd::Val(t), Opnd::I32(2)));
    let q = b.let_(Op::PtrAdd { base: Opnd::Val(p), byte_off: Opnd::Val(o) });
    b.store_global(q, 0, pk, amdgpu_dsl::MemTy::B32, false);
    let c = amdgpu_codegen::compile_target(&b.finish(), "gfx1250").unwrap_or_else(|e| panic!("{e}"));
    assert!(c.asm.contains("v_cvt_pk_bf16_f32"), "{}", c.asm);
}

/// The in-flight-WAW guard with gfx1250's DScnt range: fragment-rebuild copies over ~100 in-flight LDS loads get their waits (backend fix g37).
#[test]
fn copies_over_in_flight_lds_loads_beyond_15_get_their_waits() {
    amdgpu_codegen::compile_target(&amdgpu_kernels::probes::g1250_mla_w1::mla_g1250_qh16_w1x(3), "gfx1250").unwrap_or_else(|e| panic!("{e}"));
}

/// VOPD dual issue (the `vopd` lowering token): eight independent f32 multiplies pair up, and the in-process encoder takes the dual lines.
#[test]
fn independent_multiplies_pair_into_vopd() {
    let mut b = FnBuilder::new("probe_vopd_pairs", 32);
    b.arg("out", DType::Ptr, 0, 8);
    b.arg_tensor("out", Ext::c(32 * 4 * 8));
    b.lower_opts(&["vopd"]);
    let p = b.let_(Op::KernargPtr { offset: 0 });
    let t = b.let_(Op::WorkitemId);
    let x = b.un(amdgpu_dsl::UnOp::CvtF32I32, t);
    let ys: Vec<_> = (0..8)
        .map(|k| {
            let tk = b.let_(Op::AddI32(Opnd::Val(t), Opnd::I32(k + 1)));
            let z = b.un(amdgpu_dsl::UnOp::CvtF32I32, tk);
            b.mul_f32(x, z)
        })
        .collect();
    let o = b.let_(Op::ShlI32(Opnd::Val(t), Opnd::I32(2)));
    let q = b.let_(Op::PtrAdd { base: Opnd::Val(p), byte_off: Opnd::Val(o) });
    for (k, y) in ys.iter().enumerate() {
        b.store_global(q, 128 * k as u32, *y, amdgpu_dsl::MemTy::B32, false);
    }
    let c = amdgpu_codegen::compile_target(&b.finish(), "gfx1250").unwrap_or_else(|e| panic!("{e}"));
    assert!(c.asm.contains("v_dual_"), "{}", c.asm);
    for l in c.asm.lines().map(|l| l.trim()).filter(|l| l.starts_with("v_dual_")) {
        amdgpu_codegen::amdgpu_target::gfx1250_co::encode_line(l, 0, &|_| Some(0)).unwrap_or_else(|e| panic!("{e}"));
    }
}

/// The packed lookup-table converts compile with their mitigation: every `v_perm_pk16_*` is followed by a safe instruction (a `v_nop` when
/// the next one is not), the kernel starts with the entry prologue, and G5 (GV-1250-PERMPK16, part of every compile) accepts the text.
#[test]
fn permpk16_compiles_with_its_mitigation() {
    let c = amdgpu_codegen::compile_target(&amdgpu_kernels::probes::g1250::probe_g1250_permpk16(), "gfx1250").unwrap_or_else(|e| panic!("{e}"));
    let lines: Vec<&str> = c.asm.lines().map(|l| l.trim()).filter(|l| !l.is_empty() && !l.ends_with(':') && !l.starts_with('.') && !l.starts_with("//")).collect();
    let n = lines.iter().filter(|l| l.starts_with("v_perm_pk16_")).count();
    assert_eq!(n, 2, "{}", c.asm);
    for (k, l) in lines.iter().enumerate() {
        if l.starts_with("v_perm_pk16_") {
            let next = lines[k + 1];
            let (mn, ops) = next.split_once(' ').unwrap_or((next, ""));
            assert!(amdgpu_codegen::gpu_verify_1250::permpk16_safe_follower(mn, ops), "`{l}` followed by `{next}`\n{}", c.asm);
        }
    }
}

/// Mode 2 (the relaxed scheduling mode, token `mode2`): the compiler's `s_wait_alu` waits are checked independently - dropping any one of
/// them (here each planned wait in turn, e.g. a VALU write of a VMEM address register read without its va_vdst wait: stale addresses on
/// the hardware) must make the compile fail.
#[test]
fn mode2_waits_are_checked_and_each_one_is_needed() {
    let mut f = amdgpu_kernels::kernel_by_name("probe_g1250_add").expect("probe");
    f.lower_opts.push("mode2".to_string());
    let c = amdgpu_codegen::compile_target(&f, "gfx1250").unwrap_or_else(|e| panic!("{e}"));
    assert!(c.asm.contains("hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2"), "{}", c.asm);
    let n = c.asm.lines().filter(|l| l.trim().starts_with("s_wait_alu")).count();
    assert!(n > 0, "{}", c.asm);
    for k in 0..n {
        let r = amdgpu_codegen::target::gfx1250::check::with_mode2_drop(k, || amdgpu_codegen::compile_target(&f, "gfx1250"));
        let e = r.err().unwrap_or_default();
        assert!(e.contains("mode-2 wait self-check"), "dropping wait {k} was not caught: {e}");
    }
}

/// The mode-2 miscompile of `mla_g1250_qh16_ws4` (wrong results from the second page on, 2026-11-21): the plan counted a VOPD pair as two
/// VALU issues and waited `va_vdst(3)` for an LDS address written three lines earlier, where only two younger VALU issues exist. Both layers
/// must now agree on the correct wait, and the text-level check must reject the old (too weak) wait on the real kernel.
/// The kernel is the `_ws4` recipe of that day (`mla_g1250_qh16_ws4_prev`): since 2026-11-30 the shipped `_ws4` computes its slot-row addresses in the prologue
/// (no address VALU op in front of the fragment loads), so the site below no longer exists there; the shipped kernel is checked to compile (every wait is
/// verified) and to carry no weak address wait, by the same text-level rule.
#[test]
fn mode2_ws4_stale_address_wait_is_rejected() {
    let mut f = amdgpu_kernels::probes::g1250_mla_ws::mla_g1250_qh16_ws4_prev();
    f.lower_opts.push("mode2".to_string());
    // the MIR plan alone (no text completion) is already correct now
    let c = amdgpu_codegen::gpu_verify_1250::without_mode2_completion(|| amdgpu_codegen::compile_target(&f, "gfx1250")).unwrap_or_else(|e| panic!("{e}"));
    let lines: Vec<&str> = c.asm.lines().collect();
    // the site: v_add (address) ; v_add ; v_dual ; s_wait_alu ; ds_load_b128 .., <address>
    let k = (4..lines.len())
        .find(|&k| lines[k].trim().starts_with("ds_load_b128") && lines[k - 1].trim().starts_with("s_wait_alu") && lines[k - 2].trim().starts_with("v_dual_"))
        .expect("the site");
    // va_vdst <= 2 (the two younger VALU issues; with VALU classes mixed the public-LLVM model waits for 0)
    let w = u32::from_str_radix(lines[k - 1].trim().trim_start_matches("s_wait_alu 0x"), 16).expect("hex");
    assert!((w >> 12) & 0xf <= 2, "{}", lines[k - 4..=k].join("\n"));
    assert!(amdgpu_codegen::gpu_verify_1250::verify_asm(&c.asm).iter().all(|v| v.rule != "GV-1250-MODE2-WAIT"));
    // the old plan's wait: rejected by the text-level check
    let mut bad: Vec<String> = lines.iter().map(|l| l.to_string()).collect();
    bad[k - 1] = "    s_wait_alu 0x3f9f".to_string();
    let v = amdgpu_codegen::gpu_verify_1250::verify_asm(&bad.join("\n"));
    assert!(v.iter().any(|x| x.rule == "GV-1250-MODE2-WAIT"), "the too-weak wait was accepted");
    // the shipped `_ws4` (address math hoisted): its mode-2 plan alone, without the text completion, is accepted by the text-level rule
    let mut g = amdgpu_kernels::kernel_by_name("mla_g1250_qh16_ws4").expect("kernel");
    g.lower_opts.push("mode2".to_string());
    let c = amdgpu_codegen::gpu_verify_1250::without_mode2_completion(|| amdgpu_codegen::compile_target(&g, "gfx1250")).unwrap_or_else(|e| panic!("{e}"));
    assert!(amdgpu_codegen::gpu_verify_1250::verify_asm(&c.asm).iter().all(|v| v.rule != "GV-1250-MODE2-WAIT"));
}

#[test]
fn async_load_to_lds_tracks_mode2_vm_vsrc_and_xnack_xcnt() {
    use amdgpu_dsl::{ev, DType, Ext, FnBuilder, MemTy, Op, Opnd, WaitCtr};
    let mut b = FnBuilder::new("probe_async_lds_mode2_xnack", 32);
    b.arg("src", DType::Ptr, 0, 8);
    b.arg("out", DType::Ptr, 8, 8);
    b.arg_tensor("src", Ext::c(1024));
    b.arg_tensor("out", Ext::c(512));
    b.lds(1024);
    let ps = b.let_(Op::KernargPtr { offset: 0 });
    let po = b.let_(Op::KernargPtr { offset: 8 });
    let tid = b.let_(Op::WorkitemId);
    let off0 = b.bind_i32(ev(tid) * 16);
    let p0 = b.let_(Op::PtrAdd { base: Opnd::Val(ps), byte_off: Opnd::Val(off0) });
    b.load_async_lds_b128(off0, p0, 0);
    // Issue a second async copy whose address reuses/overwrites registers before `s_wait_asynccnt 0`
    let off1 = b.bind_i32(ev(tid) * 16 + 512);
    let p1 = b.let_(Op::PtrAdd { base: Opnd::Val(ps), byte_off: Opnd::Val(off1) });
    b.load_async_lds_b128(off1, p1, 0);
    b.wait_counter(WaitCtr::Async, 0);
    b.barrier();
    let v = b.load_lds_b128(off0);
    let pout = b.let_(Op::PtrAdd { base: Opnd::Val(po), byte_off: Opnd::Val(off0) });
    b.store_global(pout, 0, v, MemTy::B128, false);
    let mut f = b.finish();
    f.lower_opts.extend(["mode2".to_string(), "unpin_async".to_string()]);
    f.kd.push(("xnack".to_string(), 1));
    let c = amdgpu_codegen::gpu_verify_1250::without_mode2_completion(|| amdgpu_codegen::compile_target(&f, "gfx1250"))
        .unwrap_or_else(|e| panic!("async mode2+xnack compile failed: {e}"));
    assert!(c.asm.contains("global_load_async_to_lds_b128"));
    assert!(amdgpu_codegen::gpu_verify_1250::verify_asm(&c.asm).is_empty(), "asm violations: {:?}", amdgpu_codegen::gpu_verify_1250::verify_asm(&c.asm));
}
