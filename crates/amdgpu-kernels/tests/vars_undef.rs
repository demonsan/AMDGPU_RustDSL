//! `declare_vars_undef`: variables whose registers are allocated but never initialised (the accumulators a peeled first K step defines
//! with a zero-C WMMA). The IR verifier (amdgpu_dsl::verify, check_undef_vars) requires a definition on every path before any read; the
//! lowering's must-defined check of the variables' registers is the MIR backstop.

use amdgpu_dsl::{CmpPred, CmpTy, DType, Ext, FnBuilder, Function, MemTy, Op, Opnd, WmmaKind, WmmaScale};

#[derive(Clone, Copy, PartialEq)]
enum Mut {
    None,
    /// the accumulator read (as C) before any definition
    ReadFirst,
    /// defined in only one arm of an `if`, read after it
    OneArm,
    /// defined in both arms: legal
    BothArms,
}

fn kernel(m: Mut) -> Function {
    let mut b = FnBuilder::new("vu_probe", 32);
    for (k, n) in ["a", "b", "d", "sa", "sb", "n"].iter().enumerate() {
        b.arg(n, if *n == "n" { DType::I32 } else { DType::Ptr }, 8 * k as u32, if *n == "n" { 4 } else { 8 });
    }
    for (n, dw) in [("a", 16i64), ("b", 8), ("d", 16), ("sa", 1), ("sb", 1)] {
        b.arg_tensor(n, Ext::c(32 * 4 * dw));
    }
    let lane = b.let_(Op::WorkitemId);
    let ptr = |b: &mut FnBuilder, k: u32, dw: u32| {
        let p = b.let_(Op::KernargPtr { offset: 8 * k });
        let off = b.let_(Op::MulI32(Opnd::Val(lane), Opnd::I32(4 * dw as i32)));
        b.let_(Op::PtrAdd { base: Opnd::Val(p), byte_off: Opnd::Val(off) })
    };
    let frag = |b: &mut FnBuilder, k: u32, dw: u32| {
        let q = ptr(b, k, dw);
        let parts: Vec<Opnd> = (0..dw / 4).map(|i| Opnd::Val(b.load_global(q, 16 * i, MemTy::B128))).collect();
        b.let_(Op::FragCat { parts, dwords: dw as u8 })
    };
    let fa = frag(&mut b, 0, 16);
    let fb = frag(&mut b, 1, 8);
    let qa = ptr(&mut b, 3, 1);
    let qb = ptr(&mut b, 4, 1);
    let sa = b.load_global(qa, 0, MemTy::B32);
    let sb = b.load_global(qb, 0, MemTy::B32);
    let sc = WmmaScale { sa: Opnd::Val(sa), sb: Opnd::Val(sb), b_row1: false };
    let acc = b.declare_vars_undef(&[DType::Frag16])[0];
    let n = b.let_(Op::KernargI32 { offset: 40 });
    match m {
        Mut::None => {
            // the first step: zero C (no accumulator registers read), the result defines the variable
            let d = b.wmma_scaled(WmmaKind::ScaleF4_32x16x128, fa, fb, None, sc.clone());
            b.set_var(acc, Opnd::Val(d));
        }
        Mut::ReadFirst => {
            let d = b.wmma_scaled(WmmaKind::ScaleF4_32x16x128, fa, fb, Some(Opnd::Var(acc)), sc.clone());
            b.set_var(acc, Opnd::Val(d));
        }
        Mut::OneArm | Mut::BothArms => {
            let c = b.cmp(CmpPred::Gt, CmpTy::I32, Opnd::Val(n), Opnd::I32(0));
            b.begin_if(Opnd::Val(c));
            let d = b.wmma_scaled(WmmaKind::ScaleF4_32x16x128, fa, fb, None, sc.clone());
            b.set_var(acc, Opnd::Val(d));
            if m == Mut::BothArms {
                b.else_();
                let d2 = b.wmma_scaled(WmmaKind::ScaleF4_32x16x128, fa, fb, None, sc.clone());
                b.set_var(acc, Opnd::Val(d2));
            }
            b.end_if();
        }
    }
    // the second step accumulates into the variable
    let d = b.wmma_scaled(WmmaKind::ScaleF4_32x16x128, fa, fb, Some(Opnd::Var(acc)), sc);
    let qd = ptr(&mut b, 2, 16);
    for i in 0..4u32 {
        let s = b.let_(Op::FragSlice { frag: Opnd::Val(d), start: (4 * i) as u8, n: 4 });
        b.store_global(qd, 16 * i, s, MemTy::B128, false);
    }
    b.finish()
}

fn compile(f: &Function) -> Result<String, String> {
    amdgpu_codegen::compile_target(f, "gfx1250").map(|c| c.asm)
}

#[test]
fn undefined_accumulators_defined_by_a_zero_c_wmma_compile_without_zeroing() {
    let asm = compile(&kernel(Mut::None)).unwrap_or_else(|e| panic!("{e}"));
    let w: Vec<&str> = asm.lines().filter(|l| l.trim().starts_with("v_wmma_scale")).collect();
    assert_eq!(w.len(), 2, "{asm}");
    assert!(w[0].contains("], 0, "), "{}", w[0]);
    assert!(!w[1].contains("], 0, "), "{}", w[1]);
    // no register is zeroed
    assert!(!asm.lines().any(|l| l.contains("v_mov_b32") && l.trim_end().ends_with(", 0")), "{asm}");
}

#[test]
fn a_read_before_the_first_definition_is_rejected() {
    let errs = amdgpu_dsl::verify(&kernel(Mut::ReadFirst));
    assert!(errs.iter().any(|e| e.contains("before it is defined")), "{errs:?}");
    let e = compile(&kernel(Mut::ReadFirst)).err().unwrap_or_default();
    assert!(e.contains("before it is defined"), "{e}");
}

#[test]
fn a_definition_in_one_if_arm_only_is_rejected() {
    let errs = amdgpu_dsl::verify(&kernel(Mut::OneArm));
    assert!(errs.iter().any(|e| e.contains("before it is defined")), "{errs:?}");
}

#[test]
fn definitions_in_both_arms_are_accepted() {
    assert!(amdgpu_dsl::verify(&kernel(Mut::BothArms)).is_empty());
    compile(&kernel(Mut::BothArms)).unwrap_or_else(|e| panic!("{e}"));
}
