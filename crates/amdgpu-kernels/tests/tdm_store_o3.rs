//! O3 (read before overwrite) for tensor STORES, whose LDS reads run asynchronously until a counted `s_wait_tensorcnt` retires them:
//! * a wave's own (private) region: the wave may not rewrite bytes an in-flight store still reads (byte-precise: a disjoint part of the
//!   slot is fine) - program order does not order the TDM read against the later write (MI450 node: `tools/mi450/tdm_sl_probe.sh` shows a later
//!   tensor load overtaking an earlier store's read under load);
//! * `g5:persistent_tile_overlap_stores`: epilogue stores left in flight across the persistent tile boundary are retired by the next tile's
//!   first counted wait (in-order completion) and published by the barrier after it; every write of their bytes in the next tile must come
//!   after that.

use amdgpu_dsl::{DType, Ext, FnBuilder, Function, Op, Opnd, TdmCpol, TensorTile};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Priv {
    /// store, then a ds_write into the stored bytes without a wait
    SameBytesNoWait,
    /// store, then a ds_write into the other half of the slice
    OtherBytes,
    /// store, wait_tensor(0), then the ds_write into the stored bytes
    SameBytesAfterWait,
}

fn private_kernel(c: Priv) -> Function {
    let mut b = FnBuilder::new("tdm_o3_priv", 64);
    b.arg("src", DType::Ptr, 0, 8);
    b.arg("dst", DType::Ptr, 8, 8);
    b.arg_tensor("src", Ext::c(1 << 16));
    b.arg_tensor("dst", Ext::c(1 << 16));
    b.lds(4096);
    b.lds_private("scr", 0, 1024, 2);
    let ps = b.let_(Op::KernargPtr { offset: 0 });
    let pd = b.let_(Op::KernargPtr { offset: 8 });
    let tid = b.let_(Op::WorkitemId);
    let w5 = b.let_(Op::LshrI32(Opnd::Val(tid), Opnd::I32(5)));
    let wid = b.let_(Op::ReadFirstLane(Opnd::Val(w5)));
    let lds = b.let_(Op::ShlI32(Opnd::Val(wid), Opnd::I32(10)));
    // a 512-byte tile: the first half of the wave's 1 KiB slice
    let tile = TensorTile { data_size: 4, tensor_dim: [Opnd::I32(16), Opnd::I32(8)], stride0: Opnd::I32(16), tile: [16, 8], pad: None, wg_mask: 0 };
    let (g0, g1) = b.tensor_desc_2d(&tile, Opnd::Val(ps), Opnd::I32(0), Opnd::Val(lds));
    b.tile_produce("scr", Opnd::Val(wid), Opnd::I32(0));
    b.tensor_load_to_lds(Opnd::Val(g0), Opnd::Val(g1), None, TdmCpol::default());
    b.tile_end();
    b.wait_tensor(0);
    let (h0, h1) = b.tensor_desc_2d(&tile, Opnd::Val(pd), Opnd::I32(0), Opnd::Val(lds));
    b.tile_consume("scr", Opnd::Val(wid), Opnd::I32(0));
    b.tensor_store_from_lds(Opnd::Val(h0), Opnd::Val(h1), None, TdmCpol::default());
    b.tile_end();
    if c == Priv::SameBytesAfterWait {
        b.wait_tensor(0);
    }
    // each lane writes one dword: lane * 4 (inside the stored half) or 512 + lane * 4 (the other half)
    let lane = b.let_(Op::AndI32(Opnd::Val(tid), Opnd::I32(31)));
    let l4 = b.let_(Op::ShlI32(Opnd::Val(lane), Opnd::I32(2)));
    let off = if c == Priv::OtherBytes { b.let_(Op::AddI32(Opnd::Val(l4), Opnd::I32(512))) } else { l4 };
    let a = b.let_(Op::AddI32(Opnd::Val(lds), Opnd::Val(off)));
    b.tile_produce("scr", Opnd::Val(wid), Opnd::I32(1));
    b.store_lds_b32(Opnd::Val(a), Opnd::I32(0));
    b.tile_end();
    b.wait_lds(0);
    b.wait_tensor(0);
    b.finish()
}

fn errs(f: &Function) -> String {
    match amdgpu_codegen::compile_target(f, "gfx1250") {
        Ok(_) => String::new(),
        Err(e) => e,
    }
}

#[test]
fn rewriting_bytes_an_in_flight_store_reads_is_rejected() {
    let e = errs(&private_kernel(Priv::SameBytesNoWait));
    assert!(e.contains("still in flight"), "{e}");
}

#[test]
fn writing_other_bytes_of_the_slot_is_accepted() {
    let e = errs(&private_kernel(Priv::OtherBytes));
    assert!(e.is_empty(), "{e}");
}

#[test]
fn rewriting_after_the_retiring_wait_is_accepted() {
    let e = errs(&private_kernel(Priv::SameBytesAfterWait));
    assert!(e.is_empty(), "{e}");
}

/// A persistent tile loop whose epilogue store stays in flight (`persistent_tile_overlap_stores`): per tile, stage the ring slot, wait,
/// barrier, store the dedicated staging region `stg` (shared, written by ds_writes of every wave in the epilogue). `early_write`: the next tile
/// writes `stg` in its prefix BEFORE the retiring wait + barrier; `retire`: the prefix has the counted wait (else nothing retires the store).
fn overlap_kernel(early_write: bool, retire: bool) -> Function {
    let mut b = FnBuilder::new("tdm_o3_overlap", 64);
    b.arg("src", DType::Ptr, 0, 8);
    b.arg("dst", DType::Ptr, 8, 8);
    b.arg_tensor("src", Ext::c(1 << 16));
    b.arg_tensor("dst", Ext::c(1 << 16));
    b.lds(4096);
    b.lds_ring("ring", 0, 512, 1);
    b.lds_tile("stg", 2048, 512);
    b.persistent_tile_loop();
    b.persistent_tile_overlap_stores();
    let ps = b.let_(Op::KernargPtr { offset: 0 });
    let pd = b.let_(Op::KernargPtr { offset: 8 });
    let tid = b.let_(Op::WorkitemId);
    let w5 = b.let_(Op::LshrI32(Opnd::Val(tid), Opnd::I32(5)));
    let wid = b.let_(Op::ReadFirstLane(Opnd::Val(w5)));
    let lead = b.bind_cond(amdgpu_dsl::ev(wid).eq(0));
    let tile = TensorTile { data_size: 4, tensor_dim: [Opnd::I32(16), Opnd::I32(8)], stride0: Opnd::I32(16), tile: [16, 8], pad: None, wg_mask: 0 };
    let a4 = b.let_(Op::ShlI32(Opnd::Val(tid), Opnd::I32(2)));
    let sa = b.let_(Op::AddI32(Opnd::Val(a4), Opnd::I32(2048)));
    let vars = b.begin_loop(&[(DType::I32, Opnd::I32(0))]);
    if early_write {
        b.tile_produce("stg", Opnd::I32(0), Opnd::I32(7));
        b.store_lds_b32(Opnd::Val(sa), Opnd::I32(0));
        b.tile_end();
        b.wait_lds(0);
    }
    // the stage (wave 0 issues it)
    b.begin_if(Opnd::Val(lead));
    let (g0, g1) = b.tensor_desc_2d(&tile, Opnd::Val(ps), Opnd::I32(0), Opnd::I32(0));
    b.tile_produce("ring", Opnd::I32(0), Opnd::Var(vars[0]));
    b.tensor_load_to_lds(Opnd::Val(g0), Opnd::Val(g1), None, TdmCpol::default());
    b.tile_end();
    if retire {
        b.wait_tensor(0);
    }
    b.end_if();
    if !retire {
        // (the stage's own completion for the read below without a counted wait that also retires the previous tile's store: none)
    }
    b.barrier();
    b.tile_consume("ring", Opnd::I32(0), Opnd::Var(vars[0]));
    let x = b.load_lds_b32(Opnd::Val(a4));
    b.tile_end();
    b.wait_lds(0);
    b.barrier();
    // the epilogue: every wave writes the staging, wave 0 stores it (left in flight)
    b.tile_produce("stg", Opnd::I32(0), Opnd::Var(vars[0]));
    b.store_lds_b32(Opnd::Val(sa), Opnd::Val(x));
    b.tile_end();
    b.wait_lds(0);
    b.barrier();
    b.begin_if(Opnd::Val(lead));
    let (h0, h1) = b.tensor_desc_2d(&tile, Opnd::Val(pd), Opnd::I32(0), Opnd::I32(2048));
    b.tile_consume("stg", Opnd::I32(0), Opnd::Var(vars[0]));
    b.tensor_store_from_lds(Opnd::Val(h0), Opnd::Val(h1), None, TdmCpol::default());
    b.tile_end();
    b.end_if();
    b.barrier();
    let inner = b.begin_loop(&[(DType::I32, Opnd::I32(0))]);
    let ni = b.add_i32(Opnd::Var(inner[0]), Opnd::I32(1));
    b.set_var(inner[0], ni);
    let ci = b.cmp(amdgpu_dsl::CmpPred::Ge, amdgpu_dsl::CmpTy::I32, ni, Opnd::I32(2));
    b.break_if(ci);
    b.end_loop();
    let nx = b.add_i32(Opnd::Var(vars[0]), Opnd::I32(1));
    b.set_var(vars[0], nx);
    let c2 = b.cmp(amdgpu_dsl::CmpPred::Ge, amdgpu_dsl::CmpTy::I32, nx, Opnd::I32(4));
    b.break_if(c2);
    b.end_loop();
    b.wait_tensor(0);
    b.finish()
}

#[test]
fn stores_retired_by_the_next_tiles_counted_wait_are_accepted() {
    let e = errs(&overlap_kernel(false, true));
    assert!(!e.contains("persistent_tile_overlap_stores"), "{e}");
}

#[test]
fn a_next_tile_write_before_the_retirement_is_rejected() {
    let e = errs(&overlap_kernel(true, true));
    assert!(e.contains("before the phase") && e.contains("persistent_tile_overlap_stores"), "{e}");
}
