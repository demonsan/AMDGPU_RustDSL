//! The tensor-bounds rule (docs/gfx1250-hang-rules.md, "tensor bounds"): the global base of every tensor descriptor must come from a kernarg pointer with a declared extent (the descriptor's
//! address words the two halves of ONE pointer), and the tile (base + offset .. + (rows - 1) x row stride + row bytes) must be proven inside that extent. A null, unrelated or out-of-range base
//! is a compile error (a descriptor built from zeroed registers hangs the device).

use amdgpu_dsl::{DType, Ext, FnBuilder, Function, Op, Opnd, TdmCpol, TensorTile};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Case {
    Legal,
    /// the address words are constants (a null base)
    ConstBase,
    /// the address words are two unrelated 32-bit registers
    UnrelatedWords,
    /// low word from one kernarg pointer, high word from another
    MixedHalves,
    /// no declared extent for the pointer
    NoExtent,
    /// the tile (8 rows x 64 bytes = 512) is larger than the declared extent (256)
    PastExtent,
    /// the byte offset is an unconstrained kernarg
    UnboundedOffset,
    /// the offset is a kernarg with a declared range that keeps the tile inside the extent
    BoundedOffset,
    /// an 80-byte-wide tile over a 64-byte tensor row (extent 8 x 64 = 512): the tensor extent clips every row to 64 bytes (OOB writes are
    /// dropped), so the footprint is inside (the vendor's 272-byte staging rows over a 256-byte tensor row)
    WideTileClipped,
    /// the same tile with the tensor row itself 80 bytes wide: the clipped footprint (7 x 64 + 80) passes the 512-byte extent
    WideTensorPastExtent,
    /// the tensor row width from a kernarg the contract bounds to 0..64: clipped as the constant
    WideTileDynamicBounded,
    /// the tensor row width from an unbounded kernarg: no clipping can be proven
    WideTileDynamicUnbounded,
    /// the offset is the kernel's own arithmetic (a kernarg shifted by a kernarg-derived amount, as the faulting `_rast` tile walk) with a
    /// TRUSTED range claim: refused (GV-ASSUME-COMPUTED), the claim must be enforced
    TrustedComputed,
    /// a trusted range on a launch input through affine steps (kernarg x 4): still accepted
    TrustedAffine,
    /// the computed offset CLAMPED (min with the last legal offset): proved, no claim needed
    ClampedComputed,
}

fn kernel(c: Case) -> Function {
    let mut b = FnBuilder::new("tb", 64);
    b.arg("src", DType::Ptr, 0, 8);
    b.arg("other", DType::Ptr, 8, 8);
    b.arg("off", DType::I32, 16, 4);
    b.arg("w", DType::I32, 20, 4);
    b.lds(4096);
    match c {
        Case::NoExtent => {}
        Case::PastExtent => b.arg_tensor("src", Ext::c(256)),
        Case::WideTileClipped | Case::WideTensorPastExtent | Case::WideTileDynamicBounded | Case::WideTileDynamicUnbounded => b.arg_tensor("src", Ext::c(512)),
        _ => b.arg_tensor("src", Ext::c(1024)),
    }
    if c == Case::WideTileDynamicBounded {
        b.ka_range(20, 0, 64);
    }
    b.arg_tensor("other", Ext::c(1024));
    if c == Case::BoundedOffset {
        b.ka_range(16, 0, 256);
    }
    let ps = b.let_(Op::KernargPtr { offset: 0 });
    let pq = b.let_(Op::KernargPtr { offset: 8 });
    let off = match c {
        Case::UnboundedOffset | Case::BoundedOffset => Opnd::Val(b.let_(Op::KernargI32 { offset: 16 })),
        Case::TrustedComputed | Case::ClampedComputed => {
            let x = b.let_(Op::KernargI32 { offset: 16 });
            let s = b.let_(Op::KernargI32 { offset: 20 });
            let s4 = b.let_(Op::AndI32(Opnd::Val(s), Opnd::I32(7)));
            let o = b.let_(Op::ShlI32(Opnd::Val(x), Opnd::Val(s4)));
            if c == Case::TrustedComputed {
                b.assume_trusted(o, Ext::c(0), Ext::c(512), "the tile walk stays inside (a claim about the kernel's own arithmetic)");
                Opnd::Val(o)
            } else {
                Opnd::Val(b.bind_i32(amdgpu_dsl::ev(o).max(0).min(512)))
            }
        }
        Case::TrustedAffine => {
            let x = b.let_(Op::KernargI32 { offset: 16 });
            let o = b.let_(Op::MulI32(Opnd::Val(x), Opnd::I32(4)));
            b.assume_trusted(o, Ext::c(0), Ext::c(512), "host contract: off x 4 <= 512");
            Opnd::Val(o)
        }
        _ => Opnd::I32(0),
    };
    let tile = match c {
        Case::WideTileClipped => TensorTile { data_size: 1, tensor_dim: [Opnd::I32(64), Opnd::I32(8)], stride0: Opnd::I32(64), tile: [80, 8], pad: None, wg_mask: 0 },
        Case::WideTensorPastExtent => TensorTile { data_size: 1, tensor_dim: [Opnd::I32(80), Opnd::I32(8)], stride0: Opnd::I32(64), tile: [80, 8], pad: None, wg_mask: 0 },
        Case::WideTileDynamicBounded | Case::WideTileDynamicUnbounded => {
            let w = b.let_(Op::KernargI32 { offset: 20 });
            TensorTile { data_size: 1, tensor_dim: [Opnd::Val(w), Opnd::I32(8)], stride0: Opnd::I32(64), tile: [80, 8], pad: None, wg_mask: 0 }
        }
        _ => TensorTile { data_size: 1, tensor_dim: [Opnd::I32(64), Opnd::I32(8)], stride0: Opnd::I32(64), tile: [64, 8], pad: None, wg_mask: 0 },
    };
    let (g0, g1) = b.tensor_desc_2d(&tile, Opnd::Val(ps), off, Opnd::I32(0));
    let g0 = match c {
        Case::ConstBase => b.let_(Op::RsrcCat { words: [Opnd::I32(1), Opnd::I32(0), Opnd::I32(0), Opnd::I32(0x8000_0000u32 as i32)] }),
        Case::UnrelatedWords => {
            let (lo, hi) = (b.let_(Op::KernargI32 { offset: 20 }), b.let_(Op::KernargI32 { offset: 16 }));
            b.let_(Op::RsrcCat { words: [Opnd::I32(1), Opnd::I32(0), Opnd::Val(lo), Opnd::Val(hi)] })
        }
        Case::MixedHalves => {
            let (lo, hi) = (b.let_(Op::PtrLo(Opnd::Val(ps))), b.let_(Op::PtrHi(Opnd::Val(pq))));
            let hm = b.let_(Op::AndI32(Opnd::Val(hi), Opnd::I32(0x01ff_ffff)));
            let w3 = b.let_(Op::AddI32(Opnd::Val(hm), Opnd::I32(0x8000_0000u32 as i32)));
            b.let_(Op::RsrcCat { words: [Opnd::I32(1), Opnd::I32(0), Opnd::Val(lo), Opnd::Val(w3)] })
        }
        _ => g0,
    };
    b.tensor_load_to_lds(Opnd::Val(g0), Opnd::Val(g1), None, TdmCpol::default());
    b.wait_tensor(0);
    b.finish()
}

fn rejected(c: Case, code: &str) {
    let e = amdgpu_codegen::compile_target(&kernel(c), "gfx1250").err().unwrap_or_else(|| panic!("the kernel compiled but must be rejected with {code}"));
    assert!(e.contains(code), "expected {code}: {e}");
}

#[test]
fn a_tile_inside_a_declared_extent_compiles() {
    amdgpu_codegen::compile_target(&kernel(Case::Legal), "gfx1250").unwrap_or_else(|e| panic!("{e}"));
    // an offset the contract bounds so that the tile stays inside
    amdgpu_codegen::compile_target(&kernel(Case::BoundedOffset), "gfx1250").unwrap_or_else(|e| panic!("{e}"));
}

#[test]
fn a_tile_wider_than_its_tensor_is_clipped_to_the_tensor_extent() {
    amdgpu_codegen::compile_target(&kernel(Case::WideTileClipped), "gfx1250").unwrap_or_else(|e| panic!("{e}"));
    amdgpu_codegen::compile_target(&kernel(Case::WideTileDynamicBounded), "gfx1250").unwrap_or_else(|e| panic!("{e}"));
}

#[test]
fn a_tensor_extent_past_the_allocation_is_still_rejected() {
    rejected(Case::WideTensorPastExtent, "GV-GLB-OOB");
    rejected(Case::WideTileDynamicUnbounded, "GV-GLB-OOB");
}

#[test]
fn a_trusted_range_on_the_kernels_own_arithmetic_is_refused() {
    rejected(Case::TrustedComputed, "GV-ASSUME-COMPUTED");
}

#[test]
fn a_trusted_launch_fact_or_a_clamp_is_accepted() {
    amdgpu_codegen::compile_target(&kernel(Case::TrustedAffine), "gfx1250").unwrap_or_else(|e| panic!("{e}"));
    amdgpu_codegen::compile_target(&kernel(Case::ClampedComputed), "gfx1250").unwrap_or_else(|e| panic!("{e}"));
}

#[test]
fn a_base_from_a_constant_is_rejected() {
    rejected(Case::ConstBase, "GV-TDM-PROV");
}

#[test]
fn a_base_from_unrelated_registers_is_rejected() {
    rejected(Case::UnrelatedWords, "GV-TDM-PROV");
}

#[test]
fn halves_of_different_pointers_are_rejected() {
    rejected(Case::MixedHalves, "GV-TDM-PROV");
}

#[test]
fn a_pointer_without_a_declared_extent_is_rejected() {
    rejected(Case::NoExtent, "GV-GLB-NOEXT");
}

#[test]
fn a_tile_past_the_extent_is_rejected() {
    rejected(Case::PastExtent, "GV-GLB-OOB");
}

#[test]
fn an_unbounded_offset_is_rejected() {
    rejected(Case::UnboundedOffset, "GV-GLB-OOB");
}

// ---- a paged buffer (data-dependent base): the index is loaded from a page table in memory ----

/// A tensor load of one 8 x 64-byte tile at `page x 4096` of a paged pool `kv` (`P` pages), the page index loaded from the table `tab` (u32 entries).
fn paged_kernel(declare_pool: bool, contract: bool, big_tile: bool) -> Function {
    let mut b = FnBuilder::new("tb_paged", 64);
    b.arg("kv", DType::Ptr, 0, 8);
    b.arg("tab", DType::Ptr, 8, 8);
    b.lds(8192);
    if declare_pool {
        b.arg_tensor_paged("kv", "P", 4096, 1 << 20);
    }
    b.arg_tensor("tab", Ext::c(64));
    let pk = b.let_(Op::KernargPtr { offset: 0 });
    let pt = b.let_(Op::KernargPtr { offset: 8 });
    let idx_v = b.load_global(pt, 0, amdgpu_dsl::MemTy::B32);
    // every lane loaded the same entry: the page index is wave-uniform (descriptor words are scalar)
    let idx = b.let_(Op::ReadFirstLane(Opnd::Val(idx_v)));
    if contract {
        b.page_index_below(idx, "P");
    }
    let off = b.let_(Op::MulI32(Opnd::Val(idx), Opnd::I32(4096)));
    let rows = if big_tile { 80 } else { 8 };   // 80 rows x 64 bytes = 5120 bytes: past the page
    let tile = TensorTile { data_size: 1, tensor_dim: [Opnd::I32(64), Opnd::I32(rows)], stride0: Opnd::I32(64), tile: [64, rows as u16], pad: None, wg_mask: 0 };
    let (g0, g1) = b.tensor_desc_2d(&tile, Opnd::Val(pk), Opnd::Val(off), Opnd::I32(0));
    b.tensor_load_to_lds(Opnd::Val(g0), Opnd::Val(g1), None, TdmCpol::default());
    b.wait_tensor(0);
    b.finish()
}

#[test]
fn a_paged_tile_with_the_host_contract_compiles() {
    amdgpu_codegen::compile_target(&paged_kernel(true, true, false), "gfx1250").unwrap_or_else(|e| panic!("{e}"));
}

#[test]
fn a_paged_tile_without_the_index_contract_is_rejected() {
    let e = amdgpu_codegen::compile_target(&paged_kernel(true, false, false), "gfx1250").err().expect("must be rejected");
    assert!(e.contains("GV-GLB-OOB"), "{e}");
}

#[test]
fn a_paged_tile_larger_than_a_page_is_rejected_even_with_the_contract() {
    let e = amdgpu_codegen::compile_target(&paged_kernel(true, true, true), "gfx1250").err().expect("must be rejected");
    assert!(e.contains("GV-GLB-OOB"), "{e}");
}

#[test]
fn a_paged_pool_without_a_declared_extent_is_rejected() {
    let e = amdgpu_codegen::compile_target(&paged_kernel(false, true, false), "gfx1250").err().expect("must be rejected");
    assert!(e.contains("GV-GLB-NOEXT") || e.contains("GV-GLB-OOB"), "{e}");
}

// ---- the async global -> LDS copy (`global_load_async_to_lds_b128`): 16 bytes per lane, proven like a global load, and its LDS side inside the declared segment ----

#[derive(Clone, Copy, PartialEq, Eq)]
enum Async {
    Legal,
    /// the source extent (512) is smaller than what 64 lanes x 16 bytes read (1024)
    PastExtent,
    /// the address is not derived from a kernarg pointer
    NoProvenance,
    /// the LDS segment (512) is smaller than the lanes' LDS addresses (up to 1024)
    LdsPast,
}

fn async_kernel(c: Async) -> Function {
    let mut b = FnBuilder::new("tb_async", 64);
    b.arg("src", DType::Ptr, 0, 8);
    b.arg_tensor("src", Ext::c(if c == Async::PastExtent { 512 } else { 1024 }));
    b.lds(if c == Async::LdsPast { 512 } else { 1024 });
    let tid = b.let_(Op::WorkitemId);
    let off = b.let_(Op::ShlI32(Opnd::Val(tid), Opnd::I32(4)));
    let base = if c == Async::NoProvenance { b.let_(Op::KernargSegment) } else { b.let_(Op::KernargPtr { offset: 0 }) };
    let va = b.let_(Op::PtrAdd { base: Opnd::Val(base), byte_off: Opnd::Val(off) });
    b.load_async_lds_b128(Opnd::Val(off), Opnd::Val(va), 0);
    b.wait_counter(amdgpu_dsl::WaitCtr::Async, 0);
    b.barrier();
    b.finish()
}

#[test]
fn an_async_load_inside_its_extent_and_segment_compiles() {
    amdgpu_codegen::compile_target(&async_kernel(Async::Legal), "gfx1250").unwrap_or_else(|e| panic!("{e}"));
}

#[test]
fn an_async_load_past_its_extent_is_rejected() {
    let e = amdgpu_codegen::compile_target(&async_kernel(Async::PastExtent), "gfx1250").err().expect("must be rejected");
    assert!(e.contains("GV-GLB-OOB"), "{e}");
}

#[test]
fn an_async_load_without_pointer_provenance_is_rejected() {
    let e = amdgpu_codegen::compile_target(&async_kernel(Async::NoProvenance), "gfx1250").err().expect("must be rejected");
    assert!(e.contains("GV-GLB-PROV"), "{e}");
}

#[test]
fn an_async_load_into_lds_past_the_segment_is_rejected() {
    let e = amdgpu_codegen::compile_target(&async_kernel(Async::LdsPast), "gfx1250").err().expect("must be rejected");
    assert!(e.contains("GV-LDS-OOB"), "{e}");
}

// ---- plain ds_read / ds_write inside the declared LDS segment (enforced on every gfx1250 compile) ----

#[derive(Clone, Copy, PartialEq, Eq)]
enum Lds {
    /// address = tid x 4 for 128 work-items in a 512-byte segment: inside
    Legal,
    /// the same for 256 work-items: up to 1020, past the segment
    Past,
    /// a masked address `(4 t + 128) & 511` (a multiple of 4: at most 508): inside
    MaskedAligned,
    /// a masked address `(3 t + 400) & 511` (not provably aligned: the interval reaches 511, where a 4-byte read crosses the end)
    MaskedCanExceed,
    /// a store past the segment
    StorePast,
}

fn lds_kernel(c: Lds) -> Function {
    let mut b = FnBuilder::new("tb_lds", if matches!(c, Lds::Past) { 256 } else { 128 });
    b.arg("out", DType::Ptr, 0, 8);
    b.arg_tensor("out", Ext::c(256 * 4));
    b.lds(512);
    let po = b.let_(Op::KernargPtr { offset: 0 });
    let tid = b.let_(Op::WorkitemId);
    let t4 = b.let_(Op::ShlI32(Opnd::Val(tid), Opnd::I32(2)));
    let addr = match c {
        Lds::Legal | Lds::Past | Lds::StorePast => t4,
        Lds::MaskedAligned => {
            let x = b.let_(Op::AddI32(Opnd::Val(t4), Opnd::I32(128)));
            b.let_(Op::AndI32(Opnd::Val(x), Opnd::I32(511)))
        }
        Lds::MaskedCanExceed => {
            let t3 = b.let_(Op::MulI32(Opnd::Val(tid), Opnd::I32(3)));
            let x = b.let_(Op::AddI32(Opnd::Val(t3), Opnd::I32(400)));
            b.let_(Op::AndI32(Opnd::Val(x), Opnd::I32(511)))
        }
    };
    if c == Lds::StorePast {
        let big = b.let_(Op::AddI32(Opnd::Val(t4), Opnd::I32(512)));
        b.store_lds_b32(big, tid);
        b.wait_lds(0);
    }
    let x = b.load_lds(Opnd::Val(addr), amdgpu_dsl::MemTy::B32);
    let q = b.let_(Op::PtrAdd { base: Opnd::Val(po), byte_off: Opnd::Val(t4) });
    b.store_global(q, 0, x, amdgpu_dsl::MemTy::B32, false);
    b.finish()
}

#[test]
fn lds_accesses_inside_the_segment_compile() {
    amdgpu_codegen::compile_target(&lds_kernel(Lds::Legal), "gfx1250").unwrap_or_else(|e| panic!("{e}"));
    amdgpu_codegen::compile_target(&lds_kernel(Lds::MaskedAligned), "gfx1250").unwrap_or_else(|e| panic!("{e}"));
}

#[test]
fn a_ds_load_past_the_declared_lds_is_rejected() {
    let e = amdgpu_codegen::compile_target(&lds_kernel(Lds::Past), "gfx1250").err().expect("must be rejected");
    assert!(e.contains("GV-LDS-OOB"), "{e}");
}

#[test]
fn a_masked_lds_address_that_can_exceed_is_rejected() {
    let e = amdgpu_codegen::compile_target(&lds_kernel(Lds::MaskedCanExceed), "gfx1250").err().expect("must be rejected");
    assert!(e.contains("GV-LDS-OOB"), "{e}");
}

#[test]
fn a_ds_store_past_the_declared_lds_is_rejected() {
    let e = amdgpu_codegen::compile_target(&lds_kernel(Lds::StorePast), "gfx1250").err().expect("must be rejected");
    assert!(e.contains("GV-LDS-OOB"), "{e}");
}

// ---- two async copies in flight must write disjoint LDS bytes; a prefetch address is proven like a global load ----

#[derive(Clone, Copy, PartialEq, Eq)]
enum Ov {
    /// the second copy 1024 bytes above the first: disjoint
    Apart,
    /// the second copy 512 bytes above the first: the LDS bytes overlap
    Overlap,
    /// the same LDS bytes again, but the first copy is completed (ASYNCcnt 0) before the second is issued
    SameAfterWait,
}

fn async_pair_kernel(c: Ov) -> Function {
    let mut b = FnBuilder::new("tb_async2", 64);
    b.arg("src", DType::Ptr, 0, 8);
    b.arg_tensor("src", Ext::c(1024));
    b.lds(2048);
    let tid = b.let_(Op::WorkitemId);
    let off = b.let_(Op::ShlI32(Opnd::Val(tid), Opnd::I32(4)));
    let base = b.let_(Op::KernargPtr { offset: 0 });
    let va = b.let_(Op::PtrAdd { base: Opnd::Val(base), byte_off: Opnd::Val(off) });
    b.load_async_lds_b128(Opnd::Val(off), Opnd::Val(va), 0);
    if c == Ov::SameAfterWait {
        b.wait_counter(amdgpu_dsl::WaitCtr::Async, 0);
    }
    let shift = if c == Ov::Apart { 1024 } else if c == Ov::Overlap { 512 } else { 0 };
    let off2 = b.let_(Op::AddI32(Opnd::Val(off), Opnd::I32(shift)));
    b.load_async_lds_b128(Opnd::Val(off2), Opnd::Val(va), 0);
    b.wait_counter(amdgpu_dsl::WaitCtr::Async, 0);
    b.barrier();
    b.finish()
}

#[test]
fn async_copies_with_disjoint_lds_bytes_compile() {
    amdgpu_codegen::compile_target(&async_pair_kernel(Ov::Apart), "gfx1250").unwrap_or_else(|e| panic!("{e}"));
    amdgpu_codegen::compile_target(&async_pair_kernel(Ov::SameAfterWait), "gfx1250").unwrap_or_else(|e| panic!("{e}"));
}

#[test]
fn two_async_copies_in_flight_over_the_same_lds_bytes_are_rejected() {
    let e = amdgpu_codegen::compile_target(&async_pair_kernel(Ov::Overlap), "gfx1250").err().expect("must be rejected");
    assert!(e.contains("GV-LDS-ASYNC-OVERLAP"), "{e}");
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Pf {
    Legal,
    PastExtent,
    NoProvenance,
}

fn prefetch_kernel(c: Pf) -> Function {
    let mut b = FnBuilder::new("tb_prefetch", 64);
    b.arg("src", DType::Ptr, 0, 8);
    b.arg_tensor("src", Ext::c(if c == Pf::PastExtent { 128 } else { 256 }));
    let tid = b.let_(Op::WorkitemId);
    let off = b.let_(Op::ShlI32(Opnd::Val(tid), Opnd::I32(2)));
    let base = if c == Pf::NoProvenance { b.let_(Op::KernargSegment) } else { b.let_(Op::KernargPtr { offset: 0 }) };
    b.prefetch_global(Opnd::Val(off), Opnd::Val(base), 0);
    b.finish()
}

#[test]
fn a_prefetch_inside_its_extent_compiles() {
    amdgpu_codegen::compile_target(&prefetch_kernel(Pf::Legal), "gfx1250").unwrap_or_else(|e| panic!("{e}"));
}

#[test]
fn a_prefetch_past_its_extent_is_rejected() {
    let e = amdgpu_codegen::compile_target(&prefetch_kernel(Pf::PastExtent), "gfx1250").err().expect("must be rejected");
    assert!(e.contains("GV-GLB-OOB"), "{e}");
}

#[test]
fn a_prefetch_without_pointer_provenance_is_rejected() {
    let e = amdgpu_codegen::compile_target(&prefetch_kernel(Pf::NoProvenance), "gfx1250").err().expect("must be rejected");
    assert!(e.contains("GV-GLB-PROV"), "{e}");
}
