//! Step 1 L4 tests: system fences, 64-bit returning global atomic add, 32-bit atomic swap,
//! VGPR PtrLo/PtrHi/PtrCat, coherent load DCE protection, coherent store ordering, and RemoteView ledger.

use amdgpu_codegen::backend::OwnTail;
use amdgpu_codegen::{compile_with_options, gpu_verify, CompileOptions};
use amdgpu_dsl::{AtomicOp, CachePolicy, DType, Ext, FnBuilder, MemTy, Op};

fn build_cco_l4_probe() -> amdgpu_dsl::Function {
    let mut b = FnBuilder::new("probe_cco_l4_prims", 64);
    b.arg("dev_comm", DType::Ptr, 0, 8);
    b.arg("out", DType::Ptr, 8, 8);
    b.arg_tensor("out", Ext::c(64));

    let dc = b.let_(Op::KernargPtr { offset: 0 });
    let dc = b.remote_ptr(dc, "mori cco dev_comm handle");
    let out = b.let_(Op::KernargPtr { offset: 8 });
    let tid = b.let_(Op::WorkitemId);

    // Load a VGPR pointer from memory (64-bit) and reassemble with PtrCat / PtrLo / PtrHi
    let p_off = b.shl_i32(tid, 3);
    let p_addr = b.ptr_add(dc, p_off);
    let raw_f2 = b.load_global_c(p_addr, 0, MemTy::B64, CachePolicy::NONE);
    let vptr = b.ptr_from_frag2(raw_f2);
    let vptr = b.remote_ptr(vptr, "mori cco queue handle ptr");
    let lo = b.ptr_lo(vptr);
    let hi = b.ptr_hi(vptr);
    let vptr2 = b.ptr_cat(lo, hi);
    let vptr2 = b.remote_ptr(vptr2, "rebuilt queue ptr");

    // Atomic swap u32 (peer lock)
    let old_lock = b.atomic_global(AtomicOp::SwapU32, vptr2, 0, 1i32, true).unwrap();

    // Atomic add u64 (SDMA ReserveSlot)
    let inc = b.frag2(32i32, 0i32);
    let base64 = b.atomic_add_u64(vptr2, 8, inc);

    // Spin-poll coherent load (must NOT be DCE'd!)
    let _poll_dead = b.load_global_c(vptr2, 16, MemTy::B64, CachePolicy::SYSTEM);
    let polled = b.load_global_c(vptr2, 16, MemTy::B64, CachePolicy::SYSTEM);

    // System release fence, then ordered wptr (AGENT) -> doorbell (SYSTEM) -> committedWptr (AGENT)
    b.fence_system_release();
    b.store_global_c(vptr2, 24, base64, MemTy::B64, false, CachePolicy::AGENT);
    b.store_global_c(vptr2, 32, base64, MemTy::B64, false, CachePolicy::SYSTEM);
    b.store_global_c(vptr2, 40, base64, MemTy::B64, false, CachePolicy::AGENT);

    // System acquire fence
    b.fence_system_acquire();
    // Full system fence
    b.fence_system();

    // Store observable result to verified tensor `out`
    let p0 = b.frag2_lane(polled, 0);
    let sum = b.add_i32(old_lock, p0);
    let out_addr = b.ptr_add(out, 0i32);
    b.store_global(out_addr, 0, sum, MemTy::B32, false);

    b.finish()
}

#[test]
fn l4_cco_prims_emit_verify_and_roundtrip() {
    let f = build_cco_l4_probe();

    // 1. IR text roundtrip
    let txt = amdgpu_dsl::ir_text::print(&f);
    let f2 = amdgpu_dsl::ir_text::parse(&txt).expect("ir_text roundtrip parse");
    assert_eq!(f.stmts().len(), f2.stmts().len());

    // 2. GPU semantic verifier: 0 errors, RemoteView honestly counted in Ledger
    let rep = gpu_verify::verify_ir(&f);
    assert!(rep.errors().is_empty(), "gpu_verify failed:\n{}", rep.render());
    let ledger = rep.ledger();
    assert!(ledger.remote_view >= 3, "expected RemoteView ledger entries, got {ledger:?}");

    // 3. Compile with own backend & verify exact gfx950 ISA + ordering
    let opt = CompileOptions::default();
    let compiled = compile_with_options(&f, &OwnTail, &opt).expect("compile own backend");
    let asm = &compiled.asm;

    assert!(asm.contains("global_atomic_swap "), "missing global_atomic_swap:\n{asm}");
    assert!(asm.contains("global_atomic_add_x2 "), "missing global_atomic_add_x2:\n{asm}");
    assert!(asm.contains("buffer_wbl2 sc0 sc1"), "missing buffer_wbl2 sc0 sc1:\n{asm}");
    assert!(asm.contains("buffer_inv sc0 sc1"), "missing buffer_inv sc0 sc1:\n{asm}");

    // Coherent dead load must NOT be DCE'd: both B64 SYSTEM loads must survive
    let sys_loads = asm.lines().filter(|l| l.contains("global_load_dwordx2") && l.contains("sc0 sc1")).count();
    assert!(sys_loads >= 2, "coherent load was DCE'd! sys_loads={sys_loads}\n{asm}");

    // Ordered stores: offset:24 (wptr sc1) < offset:32 (doorbell sc0 sc1) < offset:40 (committedWptr sc1)
    let pos_wptr = asm.find("offset:24 sc1").expect("missing wptr store (offset:24 sc1)");
    let pos_db = asm.find("offset:32 sc0 sc1").expect("missing doorbell store (offset:32 sc0 sc1)");
    let pos_comm = asm.find("offset:40 sc1").expect("missing committedWptr store (offset:40 sc1)");
    assert!(pos_wptr < pos_db && pos_db < pos_comm, "SDMA submit stores were reordered!\n{asm}");

    // 4. Assemble with ROCm clang if present (on GPU host)
    let clang = std::path::Path::new("/opt/rocm/llvm/bin/clang");
    if clang.exists() {
        let dir = std::env::temp_dir();
        let s_path = dir.join("probe_cco_l4_prims.s");
        let co_path = dir.join("probe_cco_l4_prims.co");
        std::fs::write(&s_path, asm).unwrap();
        let out = std::process::Command::new(clang)
            .args(["-x", "assembler", "-target", "amdgcn-amd-amdhsa", "-mcpu=gfx950", "-mcode-object-version=6", "-o"])
            .arg(&co_path)
            .arg(&s_path)
            .output()
            .expect("invoke clang");
        assert!(out.status.success(), "clang failed:\n{}", String::from_utf8_lossy(&out.stderr));
        let _ = std::fs::remove_file(&s_path);
        let _ = std::fs::remove_file(&co_path);
    }
}

#[test]
fn gfx950_exec_mask_invalidates_cached_const_vgpr() {
    let mut b = FnBuilder::new("probe_exec_const_inval", 64);
    b.arg("out", DType::Ptr, 0, 8);
    b.arg_tensor("out", Ext::c(256));
    let out = b.let_(Op::KernargPtr { offset: 0 });
    let tid = b.let_(Op::WorkitemId);

    // Narrow EXEC to lane 0 and trigger a ballot (materializes const 0 VGPR under EXEC=1).
    b.exec_set(1);
    let c0 = b.cmp(amdgpu_dsl::CmpPred::Eq, amdgpu_dsl::CmpTy::I32, tid, 0i32);
    let m0 = b.ballot(c0).0;
    b.exec_all();

    // After restoring EXEC=-1, a second ballot must NOT reuse the narrow-EXEC const 0 VGPR.
    let c1 = b.cmp(amdgpu_dsl::CmpPred::Lt, amdgpu_dsl::CmpTy::U32, tid, 8i32);
    let m1 = b.ballot(c1).0;
    let sum = b.add_i32(m0, m1);
    let off = b.shl_i32(tid, 2);
    let dst = b.ptr_add(out, off);
    b.store_global(dst, 0, sum, MemTy::B32, false);
    let f = b.finish();

    let compiled = compile_with_options(&f, &OwnTail, &CompileOptions::default()).expect("compile");
    let asm = &compiled.asm;
    let pos_all = asm.find("s_mov_b64 exec, -1").expect("missing exec_all");
    let after_all = &asm[pos_all..];
    // After exec_all, the second ballot's zero/const VGPR must be freshly materialized (not reused from under EXEC=1).
    assert!(
        after_all.contains("v_mov_b32") || after_all.contains("v_cndmask") || after_all.contains("v_cmp_"),
        "expected fresh VGPR materialization after exec_all:\n{asm}"
    );
    // Ensure the zero VGPR used in the second v_cmp_ne_u32_e64 was written AFTER s_mov_b64 exec, -1.
    let before_all = &asm[..pos_all];
    let pos_set = before_all.find("s_mov_b64 exec, 1").expect("missing exec_set(1)");
    let under_narrow = &before_all[pos_set..];
    let narrow_zeros: Vec<&str> = under_narrow
        .lines()
        .filter(|l| l.contains("v_mov_b32") && l.trim().ends_with(", 0"))
        .filter_map(|l| l.split_whitespace().nth(1).map(|r| r.trim_end_matches(',')))
        .collect();
    if let Some(cmp_line) = after_all.lines().find(|l| l.contains("v_cmp_ne_u32_e64")) {
        for z in &narrow_zeros {
            if cmp_line.contains(z) {
                assert!(
                    after_all[..after_all.find(cmp_line).unwrap()].contains(&format!("v_mov_b32_e32 {z}, 0")),
                    "narrow-EXEC zero VGPR {z} reused after exec_all without rematerialization!\n{asm}"
                );
            }
        }
    }
}
