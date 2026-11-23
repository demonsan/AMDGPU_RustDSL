//! Region-scoped lowering tokens (`selvcc@NAME`, `vopdcnd@NAME`): the shared select compare and the VOPD cndmask pairing apply inside
//! the weave region NAME only; the same selects outside it keep one compare each and stay unpaired.

use amdgpu_dsl::{CmpPred, CmpTy, DType, Ext, FnBuilder, MemTy, Op, Opnd};

fn kernel() -> amdgpu_dsl::Function {
    let mut b = FnBuilder::new("scoped_tokens_probe", 64);
    b.arg("out", DType::Ptr, 0, 8);
    b.arg_tensor("out", Ext::c(64 * 4 * 16));
    let po = b.let_(Op::KernargPtr { offset: 0 });
    let tid = b.let_(Op::WorkitemId);
    let c = b.cmp(CmpPred::Lt, CmpTy::I32, tid, Opnd::I32(17));
    let t1 = b.bind_i32(amdgpu_dsl::ev(tid) + 1);
    // eight selects on one condition outside the region, eight inside "epi"
    let mut vals = Vec::new();
    for k in 0..8 {
        let a = b.bind_i32(amdgpu_dsl::ev(tid) * (k + 3));
        let s = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(c), a: Opnd::Val(a), b: Opnd::Val(t1) });
        vals.push(s);
    }
    b.weave_region("epi", |b| {
        for k in 0..8 {
            let a = b.bind_i32(amdgpu_dsl::ev(tid) * (k + 11));
            let s = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(c), a: Opnd::Val(a), b: Opnd::Val(t1) });
            vals.push(s);
        }
    });
    let base = b.bind_i32(amdgpu_dsl::ev(tid) * 64);
    for (k, v) in vals.iter().enumerate() {
        let o = b.bind_i32(amdgpu_dsl::ev(base) + 4 * k as i32);
        let q = b.let_(Op::PtrAdd { base: Opnd::Val(po), byte_off: Opnd::Val(o) });
        b.store_global(q, 0, *v, MemTy::B32, false);
    }
    b.finish()
}

fn count(asm: &str, p: &str) -> usize {
    asm.lines().filter(|l| l.trim().starts_with(p) || l.contains(&format!(":: {p}"))).count()
}

#[test]
fn scoped_selvcc_and_vopdcnd_apply_inside_the_region_only() {
    let f = kernel();
    let mut base = amdgpu_codegen::lower::current_opts();
    let plain = amdgpu_codegen::lower::with_opts(&base.iter().map(|s| s.as_str()).collect::<Vec<_>>(), || amdgpu_codegen::compile_target(&f, "gfx1250")).unwrap();
    base.push("selvcc@epi".into());
    base.push("vopdcnd@epi".into());
    let scoped = amdgpu_codegen::lower::with_opts(&base.iter().map(|s| s.as_str()).collect::<Vec<_>>(), || amdgpu_codegen::compile_target(&f, "gfx1250")).unwrap();
    if std::env::var("SHOW").is_ok() { println!("{}", scoped.asm.lines().filter(|l| l.contains("v_cmp") || l.contains("cndmask")).take(20).collect::<Vec<_>>().join("\n")); }
    let (cmp0, cmp1) = (count(&plain.asm, "v_cmp_"), count(&scoped.asm, "v_cmp_"));
    // the 8 selects inside the region share one compare: 7 fewer compares; the 8 outside keep theirs
    assert!(cmp1 + 7 <= cmp0 && cmp1 >= 8, "compares: plain {cmp0}, scoped {cmp1}");
    assert_eq!(count(&plain.asm, "v_dual_cndmask"), 0, "no cndmask pairing without the token");
    assert!(count(&scoped.asm, "v_dual_cndmask") <= 8, "pairing only inside the region");
}
