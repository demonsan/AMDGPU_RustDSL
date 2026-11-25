//! `FnBuilder::reg_group` (RegMark::Window): a loop-carried fragment placed in a fixed 256-register VGPR group, honoured by the allocator
//! (two-phase packing, the reaching-writer check) and checked after allocation; a group that cannot hold its members is a compile error.

use amdgpu_dsl::{DType, FnBuilder, Function, Op, Opnd, RegRef};

/// `frags` loop-carried Frag4 variables (each loaded from LDS, stored back every iteration); the first `grouped` of them in group `g`.
fn kernel(frags: usize, grouped: usize, g: u8) -> Function {
    let mut b = FnBuilder::new("reg_group_t", 32);
    b.lds(65536);
    let tid = b.let_(Op::WorkitemId);
    let a = b.let_(Op::ShlI32(Opnd::Val(tid), Opnd::I32(4)));
    let init: Vec<(DType, Opnd)> = (0..frags).map(|_| (DType::Frag4, Opnd::Val(b.frag_zero(DType::Frag4)))).collect::<Vec<_>>();
    let mut vars = b.begin_loop(&[(DType::I32, Opnd::I32(0))].iter().cloned().chain(init).collect::<Vec<_>>());
    let it = vars.remove(0);
    for (k, v) in vars.iter().enumerate() {
        if k < grouped {
            b.reg_group(RegRef::Var(*v), g);
        }
        let ak = b.add_i32(Opnd::Val(a), Opnd::I32((k * 512) as i32));
        let x = b.load_lds_b128(Opnd::Val(ak));
        b.wait_lds(0);
        b.store_lds_b128(Opnd::Val(ak), Opnd::Var(*v));
        b.set_var(*v, x);
    }
    let n = b.add_i32(Opnd::Var(it), Opnd::I32(1));
    b.set_var(it, n);
    let c = b.cmp(amdgpu_dsl::CmpPred::Ge, amdgpu_dsl::CmpTy::I32, n, Opnd::I32(4));
    b.break_if(c);
    b.end_loop();
    b.finish()
}

/// The VGPR numbers (with the window applied) every `ds_store_b128` data operand uses.
fn store_data_regs(asm: &str) -> Vec<u32> {
    let mut msb = 0u32;
    let mut out = Vec::new();
    for l in asm.lines().map(|l| l.trim()) {
        if l.ends_with(':') {
            msb = 0;
        }
        if let Some(v) = l.strip_prefix("s_set_vgpr_msb ") {
            let v = v.split_whitespace().next().unwrap_or("0");
            msb = u32::from_str_radix(v.trim_start_matches("0x"), if v.starts_with("0x") { 16 } else { 10 }).unwrap_or(0) & 0xff;
        }
        if let Some(rest) = l.strip_prefix("ds_store_b128 ") {
            let ops: Vec<&str> = rest.split(',').map(|s| s.trim()).collect();
            if let Some(d) = ops.get(1).and_then(|s| s.strip_prefix("v[")).and_then(|s| s.split(':').next()).and_then(|s| s.parse::<u32>().ok()) {
                out.push(d + 256 * ((msb >> 2) & 3));
            }
        }
    }
    out
}

#[test]
fn grouped_fragments_sit_in_their_window() {
    for g in [1u8, 2, 3] {
        let c = amdgpu_codegen::compile_target(&kernel(4, 4, g), "gfx1250").unwrap_or_else(|e| panic!("group {g}: {e}"));
        let regs = store_data_regs(&c.asm);
        assert_eq!(regs.len(), 4, "{}", c.asm);
        assert!(regs.iter().all(|r| *r / 256 == g as u32), "group {g}: {regs:?}");
    }
    // ungrouped: the allocator's own (low) registers
    let c = amdgpu_codegen::compile_target(&kernel(4, 0, 0), "gfx1250").unwrap();
    assert!(store_data_regs(&c.asm).iter().all(|r| *r < 256));
}

#[test]
fn a_group_that_cannot_hold_its_members_is_an_error() {
    // 80 x Frag4 = 320 dwords cannot fit one 256-register window
    let e = amdgpu_codegen::compile_target(&kernel(80, 80, 2), "gfx1250").err().expect("compiled");
    assert!(e.contains("register group"), "{e}");
}
