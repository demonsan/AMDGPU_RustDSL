//! `zeroc` (lowering token / AMDC_ZERO_C=1): a scaled f4 WMMA whose accumulator is a variable just set to the zero fragment uses the
//! zero-C form (`src2` = inline 0, no accumulator registers read) and the zeroing copies disappear; without the token the variable's
//! registers are zeroed and read. A zero fragment VALUE as C always gives the zero-C form.

use amdgpu_dsl::{DType, Ext, FnBuilder, Function, MemTy, Op, Opnd, WmmaKind, WmmaScale};

/// d = A x B (x scales) + acc, where acc = 0 is a VARIABLE (as the GEMM's accumulators are); `second`: a second WMMA accumulates into
/// the first's result through the same variable (must keep its C operand).
fn kernel(token: bool, second: bool) -> Function {
    let mut b = FnBuilder::new("zc_probe", 32);
    for (k, n) in ["a", "b", "d", "sa", "sb"].iter().enumerate() {
        b.arg(n, DType::Ptr, 8 * k as u32, 8);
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
    let zero = b.frag_zero(DType::Frag16);
    let acc = b.declare_vars(&[(DType::Frag16, Opnd::Val(zero))])[0];
    b.set_var(acc, Opnd::Val(zero));
    let sc = WmmaScale { sa: Opnd::Val(sa), sb: Opnd::Val(sb), b_row1: false };
    let d = b.wmma_scaled(WmmaKind::ScaleF4_32x16x128, fa, fb, Some(Opnd::Var(acc)), sc.clone());
    b.set_var(acc, Opnd::Val(d));
    let out = if second { b.wmma_scaled(WmmaKind::ScaleF4_32x16x128, fa, fb, Some(Opnd::Var(acc)), sc) } else { d };
    let qd = ptr(&mut b, 2, 16);
    for i in 0..4u32 {
        let s = b.let_(Op::FragSlice { frag: Opnd::Val(out), start: (4 * i) as u8, n: 4 });
        b.store_global(qd, 16 * i, s, MemTy::B128, false);
    }
    let mut f = b.finish();
    if token {
        f.lower_opts.push("zeroc".to_string());
    }
    f
}

fn asm(f: &Function) -> String {
    amdgpu_codegen::compile_target(f, "gfx1250").unwrap_or_else(|e| panic!("{e}")).asm
}

fn wmmas(s: &str) -> Vec<String> {
    s.lines().filter(|l| l.trim().starts_with("v_wmma_scale")).map(|l| l.trim().to_string()).collect()
}

#[test]
fn a_zero_variable_accumulator_becomes_inline_zero() {
    let on = asm(&kernel(true, false));
    let w = wmmas(&on);
    assert_eq!(w.len(), 1);
    assert!(w[0].contains("], 0, "), "{}", w[0]);
    let off = asm(&kernel(false, false));
    let w0 = wmmas(&off);
    assert!(!w0[0].contains("], 0, "), "{}", w0[0]);
    // the zeroing copies are gone
    let zeros = |s: &str| s.lines().filter(|l| l.contains("v_mov_b32") || l.contains("v_dual_mov")).count();
    assert!(zeros(&on) + 8 <= zeros(&off), "on {} off {}", zeros(&on), zeros(&off));
}

#[test]
fn an_accumulating_wmma_keeps_its_c_operand() {
    let w = wmmas(&asm(&kernel(true, true)));
    assert_eq!(w.len(), 2);
    assert!(w[0].contains("], 0, "), "{}", w[0]);
    assert!(!w[1].contains("], 0, "), "{}", w[1]);
}

#[test]
fn zeroinit_plus_zeroc_eliminates_subreg_zeroing_moves() {
    let mut f_on = kernel(true, false);
    f_on.lower_opts.push("zeroinit".to_string());
    let mut f_off = kernel(false, false);
    f_off.lower_opts.push("zeroinit".to_string());
    let (on, off) = (asm(&f_on), asm(&f_off));
    assert!(wmmas(&on)[0].contains("], 0, "));
    let zeros = |s: &str| s.lines().filter(|l| l.contains("v_mov_b32") || l.contains("v_dual_mov")).count();
    assert!(zeros(&on) + 8 <= zeros(&off), "zeroinit + zeroc left zeroing moves: on {} off {}", zeros(&on), zeros(&off));
}
