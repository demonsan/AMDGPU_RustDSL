//! The cross-workgroup store forms of gpu_verify (docs/gpu-semantics-verifier.md): a `ka_pow2` split of a workgroup id into (id >> s,
//! id mod 2^s), the ceil-defined grid size, and a reversed (mirrored) digit - each proven on a disjoint layout and NOT proven on an
//! overlapping one (or without the contract fact).

use amdgpu_codegen::gpu_verify::verify_ir;
use amdgpu_dsl::{DType, Ext, FnBuilder, Function, Op, Opnd};

fn proven(f: &Function) -> bool {
    let r = verify_ir(f);
    r.proven.get("global-write-disjoint").is_some() && r.unchecked.get("global-write-untracked").is_none()
}

/// grid z = BB * SPL, lg = ka 0x10 (1 << lg == SPL when `pow2`); z = batch * SPL + split decoded by shifts; out[(split + batch * gap) * 256 + lane * 4].
fn split_kernel(pow2: bool, gap: i32) -> Function {
    let mut b = FnBuilder::new("gw_pow2", 64);
    b.arg("out", DType::Ptr, 0, 8);
    b.arg("lg", DType::I32, 0x10, 4);
    b.sym_range("LS", 0, 4);
    b.sym_range("SPL", 1, 16);
    b.sym_range("BB", 1, 4096);
    b.ka_is(0x10, Ext::sym("LS"));
    if pow2 {
        b.ka_pow2(0x10, Ext::sym("SPL"));
    }
    b.grid_is(2, Ext::sym("BB") * Ext::sym("SPL"));
    b.arg_tensor("out", Ext::sym("BB") * Ext::sym("SPL") * Ext::c(256 * 4));
    let p = b.let_(Op::KernargPtr { offset: 0 });
    let lg = b.let_(Op::KernargI32 { offset: 0x10 });
    let lane = b.let_(Op::WorkitemId);
    let z = b.let_(Op::WorkgroupIdZ);
    let batch = b.let_(Op::LshrI32(Opnd::Val(z), Opnd::Val(lg)));
    let bs = b.let_(Op::ShlI32(Opnd::Val(batch), Opnd::Val(lg)));
    let negbs = b.let_(Op::MulI32(Opnd::Val(bs), Opnd::I32(-1)));
    let split = b.let_(Op::AddI32(Opnd::Val(z), Opnd::Val(negbs)));
    // gap * SPL rows per batch: batch << lg is batch * SPL
    let brow = b.let_(Op::MulI32(Opnd::Val(bs), Opnd::I32(gap)));
    let row = b.let_(Op::AddI32(Opnd::Val(split), Opnd::Val(brow)));
    let r256 = b.let_(Op::MulI32(Opnd::Val(row), Opnd::I32(256)));
    let l4 = b.let_(Op::ShlI32(Opnd::Val(lane), Opnd::I32(2)));
    let off = b.let_(Op::AddI32(Opnd::Val(r256), Opnd::Val(l4)));
    let q = b.let_(Op::PtrAdd { base: Opnd::Val(p), byte_off: Opnd::Val(off) });
    let v = b.c_i32(1);
    b.store_global(q, 0, v, amdgpu_dsl::MemTy::B32, false);
    b.finish()
}

#[test]
fn a_pow2_split_of_the_workgroup_id_is_a_mixed_radix() {
    assert!(proven(&split_kernel(true, 1)), "{}", verify_ir(&split_kernel(true, 1)).render());
    assert!(proven(&split_kernel(true, 2)));
}

#[test]
fn without_the_pow2_fact_or_with_overlapping_batches_it_is_not_proven() {
    // (gap 1 is z itself: provable without the fact) gap 2: z + (batch << lg) needs 1 << lg == SPL, the host contract`r`n    assert!(!proven(&split_kernel(false, 2)), "without the pow2 fact the shifted batch is unbounded");
    // gap 0: every batch writes rows [0, SPL)
    assert!(!proven(&split_kernel(true, 0)));
}

/// grid x = ceil(S / 128) (S = ka 0x10); tiles in reverse: out[(ceil(S / 128) - 1 - x) * stride + lane * 4].
fn reversed_kernel(stride: i32) -> Function {
    let mut b = FnBuilder::new("gw_reversed", 64);
    b.arg("out", DType::Ptr, 0, 8);
    b.arg("s", DType::I32, 0x10, 4);
    b.ka_range(0x10, 1, 1 << 20);
    b.grid_is(0, Ext::ka(0x10).ceil_div(128));
    b.arg_tensor("out", Ext::ka(0x10).ceil_div(128) * Ext::c(256));
    let p = b.let_(Op::KernargPtr { offset: 0 });
    let s = b.let_(Op::KernargI32 { offset: 0x10 });
    let lane = b.let_(Op::WorkitemId);
    let x = b.let_(Op::WorkgroupIdX);
    let s127 = b.let_(Op::AddI32(Opnd::Val(s), Opnd::I32(127)));
    let nt = b.let_(Op::LshrI32(Opnd::Val(s127), Opnd::I32(7)));
    let negx = b.let_(Op::MulI32(Opnd::Val(x), Opnd::I32(-1)));
    let t0 = b.let_(Op::AddI32(Opnd::Val(nt), Opnd::Val(negx)));
    let t = b.let_(Op::AddI32(Opnd::Val(t0), Opnd::I32(-1)));
    let ts = b.let_(Op::MulI32(Opnd::Val(t), Opnd::I32(stride)));
    let l4 = b.let_(Op::ShlI32(Opnd::Val(lane), Opnd::I32(2)));
    let off = b.let_(Op::AddI32(Opnd::Val(ts), Opnd::Val(l4)));
    let q = b.let_(Op::PtrAdd { base: Opnd::Val(p), byte_off: Opnd::Val(off) });
    let v = b.c_i32(1);
    b.store_global(q, 0, v, amdgpu_dsl::MemTy::B32, false);
    b.finish()
}

#[test]
fn a_reversed_tile_order_is_a_mirrored_digit() {
    assert!(proven(&reversed_kernel(256)), "{}", verify_ir(&reversed_kernel(256)).render());
}

#[test]
fn an_overlapping_reversed_order_is_not_proven() {
    // stride 128 < 64 lanes x 4 bytes
    assert!(!proven(&reversed_kernel(128)));
}

#[test]
fn descriptor_ceil_div_remainder_cannot_collide_with_contract_symbol() {
    for sym in ["__desc_ceil_rem_0", "\0desc_ceil_rem_0", "_internal_0"] {
        for ranged in [true, false] {
            let mut b = FnBuilder::new("gv_desc_ceil_collision", 32);
            b.arg("out", DType::Ptr, 0, 8);
            b.arg("x", DType::I32, 8, 4);
            if ranged {
                b.ka_range(8, 1, 1024);
                b.sym_range(sym, 64, 65);
            } else {
                b.ka_is(8, Ext::sym(sym));
            }
            b.grid_is(0, Ext::c(1));
            b.arg_tensor("out", Ext::ka(8).ceil_div(32) * Ext::c(32) + Ext::c(31) - Ext::sym(sym));
            let p = b.let_(Op::KernargPtr { offset: 0 });
            let x = b.let_(Op::KernargI32 { offset: 8 });
            let x31 = b.let_(Op::AddI32(Opnd::Val(x), Opnd::I32(31)));
            let q = b.let_(Op::LshrI32(Opnd::Val(x31), Opnd::I32(5)));
            let nr = b.let_(Op::ShlI32(Opnd::Val(q), Opnd::I32(5)));
            let nr_u = b.read_first_lane(nr);
            let _rsrc = b.buffer_desc_dyn(p, nr_u);
            let rep = verify_ir(&b.finish());
            assert!(rep.errors().iter().any(|f| f.code == "GV-BUF-OVER"), "must reject overstated descriptor for {sym:?} ranged={ranged}: {}", rep.render());
        }
    }
    // Also check slack-variable collision (`~_internal_0`) in `nonneg_flipped`: `num_records = 64 * ceil(x / 32)` vs `alloc = 32 * ceil(x / 32) + x + 31 - S`
    for sym in ["~_internal_0", "~~_internal_0"] {
        let mut b = FnBuilder::new("gv_desc_slack_collision", 32);
        b.arg("out", DType::Ptr, 0, 8);
        b.arg("x", DType::I32, 8, 4);
        b.ka_range(8, 1, 1024);
        b.sym_range(sym, 1, 2);
        b.grid_is(0, Ext::c(1));
        b.arg_tensor("out", Ext::ka(8).ceil_div(32) * Ext::c(32) + Ext::ka(8) + Ext::c(31) - Ext::sym(sym));
        let p = b.let_(Op::KernargPtr { offset: 0 });
        let x = b.let_(Op::KernargI32 { offset: 8 });
        let x31 = b.let_(Op::AddI32(Opnd::Val(x), Opnd::I32(31)));
        let q = b.let_(Op::LshrI32(Opnd::Val(x31), Opnd::I32(5)));
        let nr = b.let_(Op::ShlI32(Opnd::Val(q), Opnd::I32(6)));
        let nr_u = b.read_first_lane(nr);
        let _rsrc = b.buffer_desc_dyn(p, nr_u);
        let rep = verify_ir(&b.finish());
        assert!(rep.errors().iter().any(|f| f.code == "GV-BUF-OVER"), "must reject overstated descriptor for slack {sym:?}: {}", rep.render());
    }
}
