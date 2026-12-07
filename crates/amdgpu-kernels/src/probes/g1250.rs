//! gfx1250 G1 probes (docs/gfx1250-plan.md): small wave32 kernels for the gfx1250 emitter / encoder / LLVM tail. They compile for gfx950 too.

use amdgpu_dsl::{DType, Ext, FnBuilder, Function, MemTy, Op, Opnd, ValueId};

/// `out[i] = a[i] + b[i]` (f32), one element per work-item, 256 work-items per workgroup: global loads / stores, the workgroup id, the
/// workitem id, 64-bit address arithmetic.
pub fn probe_g1250_add() -> Function {
    let mut b = FnBuilder::new("probe_g1250_add", 256);
    b.arg("a", DType::Ptr, 0, 8);
    b.arg("b", DType::Ptr, 8, 8);
    b.arg("out", DType::Ptr, 16, 8);
    b.grid_is(0, Ext::sym("N"));
    for n in ["a", "b", "out"] {
        b.arg_tensor(n, Ext::sym("N") * Ext::c(256 * 4));
    }
    let pa = b.let_(Op::KernargPtr { offset: 0 });
    let pb = b.let_(Op::KernargPtr { offset: 8 });
    let po = b.let_(Op::KernargPtr { offset: 16 });
    let tid = b.let_(Op::WorkitemId);
    let wg = b.let_(Op::WorkgroupIdX);
    let w8 = b.let_(Op::ShlI32(Opnd::Val(wg), Opnd::I32(8)));
    let i = b.let_(Op::AddI32(Opnd::Val(w8), Opnd::Val(tid)));
    let off = b.let_(Op::ShlI32(Opnd::Val(i), Opnd::I32(2)));
    let qa = b.let_(Op::PtrAdd { base: Opnd::Val(pa), byte_off: Opnd::Val(off) });
    let qb = b.let_(Op::PtrAdd { base: Opnd::Val(pb), byte_off: Opnd::Val(off) });
    let qo = b.let_(Op::PtrAdd { base: Opnd::Val(po), byte_off: Opnd::Val(off) });
    let x = b.load_global(qa, 0, MemTy::B32);
    let y = b.load_global(qb, 0, MemTy::B32);
    let xf = b.let_(Op::BitcastF32(Opnd::Val(x)));
    let yf = b.let_(Op::BitcastF32(Opnd::Val(y)));
    let s = b.let_(Op::AddF32(Opnd::Val(xf), Opnd::Val(yf)));
    b.store_global(qo, 0, s, MemTy::B32, false);
    b.finish()
}

/// Transcendentals and scalar arithmetic: `out[tid] = exp2(x) * rsq(y) + sqrt(z)` from three kernarg floats, 64 work-items.
pub fn probe_g1250_math() -> Function {
    let mut b = FnBuilder::new("probe_g1250_math", 64);
    b.arg("out", DType::Ptr, 0, 8);
    b.arg("x", DType::F32, 8, 4);
    b.arg("y", DType::F32, 12, 4);
    b.arg("z", DType::F32, 16, 4);
    b.arg_tensor("out", Ext::c(64 * 4));
    let po = b.let_(Op::KernargPtr { offset: 0 });
    let x = b.let_(Op::KernargF32 { offset: 8 });
    let y = b.let_(Op::KernargF32 { offset: 12 });
    let z = b.let_(Op::KernargF32 { offset: 16 });
    let tid = b.let_(Op::WorkitemId);
    let e = b.exp2_f32(x);
    let r = b.un(amdgpu_dsl::UnOp::RsqF32, y);
    let q = b.un(amdgpu_dsl::UnOp::SqrtF32, z);
    let t = b.mul_f32(e, r);
    let v = b.add_f32(t, q);
    let tf = b.un(amdgpu_dsl::UnOp::CvtF32I32, tid);
    let w = b.add_f32(v, tf);
    let off = b.let_(Op::ShlI32(Opnd::Val(tid), Opnd::I32(2)));
    let qo = b.let_(Op::PtrAdd { base: Opnd::Val(po), byte_off: Opnd::Val(off) });
    b.store_global(qo, 0, w, MemTy::B32, false);
    b.finish()
}

/// TDM: the 12 descriptor words (groups 0 and 1) come from the kernarg segment (offset 16..64, built by the host), one
/// `tensor_load_to_lds`, its completion wait, the workgroup barrier, then every work-item copies one LDS dword to `out`. `raw`: the same
/// load as three verbatim instruction words (exact-replay form).
pub fn probe_g1250_tdm_with(raw: Option<[u32; 3]>) -> Function {
    let mut b = FnBuilder::new(if raw.is_some() { "probe_g1250_tdm_raw" } else { "probe_g1250_tdm" }, 64);
    b.arg("out", DType::Ptr, 0, 8);
    for k in 0..12u32 {
        b.arg(&format!("d{k}"), DType::I32, 16 + 4 * k, 4);
    }
    b.arg_tensor("out", Ext::c(64 * 4));
    // host contract: group 1 word 0 (kernarg offset 32) carries no multicast mask (low 16 bits zero): the data-size field only (docs/gfx1250-hang-rules.md GV-1250-MCAST)
    b.ka_one_of(32, &[0, 0x10000, 0x20000, 0x30000]);
    b.lds(4096);
    b.tdm_host_descriptor();   // the evidence kernel of raw / host-built descriptors: the host owns the global address
    let po = b.let_(Op::KernargPtr { offset: 0 });
    let w: Vec<Opnd> = (0..12u32).map(|k| Opnd::Val(b.let_(Op::KernargI32 { offset: 16 + 4 * k }))).collect();
    let g0 = b.let_(Op::RsrcCat { words: [w[0], w[1], w[2], w[3]] });
    let g1 = b.sgpr_cat8([w[4], w[5], w[6], w[7], w[8], w[9], w[10], w[11]]);
    match raw {
        Some(r) => b.tensor_op_raw(true, Opnd::Val(g0), Opnd::Val(g1), None, amdgpu_dsl::TdmCpol::default(), r),
        None => b.tensor_load_to_lds(Opnd::Val(g0), Opnd::Val(g1), None, amdgpu_dsl::TdmCpol::default()),
    }
    b.wait_tensor(0);
    b.barrier();
    let tid = b.let_(Op::WorkitemId);
    let a = b.let_(Op::ShlI32(Opnd::Val(tid), Opnd::I32(2)));
    let x = b.load_lds(a, MemTy::B32);
    let qo = b.let_(Op::PtrAdd { base: Opnd::Val(po), byte_off: Opnd::Val(a) });
    b.store_global(qo, 0, x, MemTy::B32, false);
    b.finish()
}

pub fn probe_g1250_tdm() -> Function {
    probe_g1250_tdm_with(None)
}

/// One wave32 WMMA (amdgpu-isa `gfx1250` atoms): every lane loads its A / B (/ C) fragment dwords from per-lane-contiguous buffers
/// (`a[lane * na + j]`, the host arranges the operand tiles by the atom layouts), runs the WMMA and stores D the same way. The scaled kind also
/// loads one scale dword per lane for A and for B. `with_c: false`: the zero-accumulator form.
pub fn probe_g1250_wmma_with(name: &str, kind: amdgpu_dsl::WmmaKind, with_c: bool) -> Function {
    probe_g1250_wmma_row(name, kind, with_c, false)
}

/// `probe_g1250_wmma_f4_row1`: the scaled f4 WMMA with B's scales taken from lanes 16..31 of the scale VGPR (`matrix_b_scale:MATRIX_SCALE_ROW1`;
/// the host puts B's scales there and a decoy in lanes 0..15), the evidence for packing two B fragments' scales in one VGPR.
pub fn probe_g1250_wmma_f4_row1() -> Function {
    probe_g1250_wmma_row("probe_g1250_wmma_f4_row1", amdgpu_dsl::WmmaKind::ScaleF4_32x16x128, true, true)
}

fn probe_g1250_wmma_row(name: &str, kind: amdgpu_dsl::WmmaKind, with_c: bool, b_row1: bool) -> Function {
    let mut b = FnBuilder::new(name, 32);
    let (na, nb, nc) = (kind.a_dwords(), kind.b_dwords(), kind.c_dwords());
    let names = ["a", "b", "c", "d", "sa", "sb"];
    for (k, n) in names.iter().enumerate() {
        b.arg(n, DType::Ptr, 8 * k as u32, 8);
    }
    for (n, dw) in [("a", na), ("b", nb), ("c", nc), ("d", nc), ("sa", 1), ("sb", 1)] {
        b.arg_tensor(n, Ext::c(32 * 4 * dw as i64));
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
    let fa = frag(&mut b, 0, na);
    let fb = frag(&mut b, 1, nb);
    let fc = if with_c { Some(Opnd::Val(frag(&mut b, 2, nc))) } else { None };
    let d = if kind.scaled() {
        let qa = ptr(&mut b, 4, 1);
        let qb = ptr(&mut b, 5, 1);
        let sa = b.load_global(qa, 0, MemTy::B32);
        let sb = b.load_global(qb, 0, MemTy::B32);
        b.wmma_scaled(kind, fa, fb, fc, amdgpu_dsl::WmmaScale { sa: Opnd::Val(sa), sb: Opnd::Val(sb), b_row1 })
    } else {
        b.wmma(kind, fa, fb, fc)
    };
    let qd = ptr(&mut b, 3, nc);
    for i in 0..nc / 4 {
        let s = b.let_(Op::FragSlice { frag: Opnd::Val(d), start: (4 * i) as u8, n: 4 });
        b.store_global(qd, 16 * i, s, MemTy::B128, false);
    }
    b.finish()
}

/// `v_wmma_f32_16x16x64_fp8_fp8` with an accumulator.
pub fn probe_g1250_wmma_fp8() -> Function {
    probe_g1250_wmma_with("probe_g1250_wmma_fp8", amdgpu_dsl::WmmaKind::Fp8_16x16x64, true)
}

/// `v_wmma_f32_16x16x128_fp8_fp8`, zero accumulator.
pub fn probe_g1250_wmma_fp8_k128() -> Function {
    probe_g1250_wmma_with("probe_g1250_wmma_fp8_k128", amdgpu_dsl::WmmaKind::Fp8_16x16x128, false)
}

/// `v_wmma_scale_f32_32x16x128_f4` with C = the inline constant 0 (no accumulator registers: the zero-C form the GEMM's first K step of a
/// tile can use instead of zeroing 512 accumulator VGPRs; host `g1250_wmma_probe_host .. f4 0`)
pub fn probe_g1250_wmma_f4_z() -> Function {
    probe_g1250_wmma_with("probe_g1250_wmma_f4_z", amdgpu_dsl::WmmaKind::ScaleF4_32x16x128, false)
}

/// `v_wmma_scale_f32_32x16x128_f4` (E8M0 block 32) with an accumulator.
pub fn probe_g1250_wmma_f4() -> Function {
    probe_g1250_wmma_with("probe_g1250_wmma_f4", amdgpu_dsl::WmmaKind::ScaleF4_32x16x128, true)
}

/// Lane masks on wave32: `out[i] = a[i] > b[i] ? a[i] : 2 b[i]` and `out[i + 256] = (i & 1) ? 7 : -i` (compares into VCC and into an SGPR,
/// `v_cndmask`), 256 work-items.
pub fn probe_g1250_select() -> Function {
    use amdgpu_dsl::{CmpPred, CmpTy};
    let mut b = FnBuilder::new("probe_g1250_select", 256);
    b.arg("a", DType::Ptr, 0, 8);
    b.arg("b", DType::Ptr, 8, 8);
    b.arg("out", DType::Ptr, 16, 8);
    b.arg_tensor("a", Ext::c(256 * 4));
    b.arg_tensor("b", Ext::c(256 * 4));
    b.arg_tensor("out", Ext::c(512 * 4));
    let pa = b.let_(Op::KernargPtr { offset: 0 });
    let pb = b.let_(Op::KernargPtr { offset: 8 });
    let po = b.let_(Op::KernargPtr { offset: 16 });
    let tid = b.let_(Op::WorkitemId);
    let off = b.let_(Op::ShlI32(Opnd::Val(tid), Opnd::I32(2)));
    let qa = b.let_(Op::PtrAdd { base: Opnd::Val(pa), byte_off: Opnd::Val(off) });
    let qb = b.let_(Op::PtrAdd { base: Opnd::Val(pb), byte_off: Opnd::Val(off) });
    let qo = b.let_(Op::PtrAdd { base: Opnd::Val(po), byte_off: Opnd::Val(off) });
    let x = b.load_global(qa, 0, MemTy::B32);
    let y = b.load_global(qb, 0, MemTy::B32);
    let xf = b.let_(Op::BitcastF32(Opnd::Val(x)));
    let yf = b.let_(Op::BitcastF32(Opnd::Val(y)));
    let y2 = b.add_f32(yf, yf);
    let c = b.cmp(CmpPred::Gt, CmpTy::F32, xf, yf);
    let s = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(c), a: Opnd::Val(xf), b: Opnd::Val(y2) });
    b.store_global(qo, 0, s, MemTy::B32, false);
    let odd = b.let_(Op::AndI32(Opnd::Val(tid), Opnd::I32(1)));
    let c2 = b.cmp(CmpPred::Ne, CmpTy::I32, odd, Opnd::I32(0));
    let neg = b.bin(amdgpu_dsl::BinOp::SubU32, Opnd::I32(0), tid);
    let s2 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(c2), a: Opnd::I32(7), b: Opnd::Val(neg) });
    b.store_global(qo, 1024, s2, MemTy::B32, false);
    b.finish()
}

/// Buffers on gfx1250 (the 57-bit-base / 45-bit-num_records V#): `out[i] = 3 * a[i] + b[i]` through buffer loads / stores with a
/// constant and a kernarg-sized `num_records`, plus a returning buffer atomic add into `out[256]`; 256 work-items.
pub fn probe_g1250_buffer() -> Function {
    let mut b = FnBuilder::new("probe_g1250_buffer", 256);
    b.arg("a", DType::Ptr, 0, 8);
    b.arg("b", DType::Ptr, 8, 8);
    b.arg("out", DType::Ptr, 16, 8);
    b.arg("nb", DType::I32, 24, 4);
    b.arg_tensor("a", Ext::c(256 * 4));
    b.arg_tensor("b", Ext::c(256 * 4));
    b.arg_tensor("out", Ext::c(257 * 4));
    let pa = b.let_(Op::KernargPtr { offset: 0 });
    let pb = b.let_(Op::KernargPtr { offset: 8 });
    let po = b.let_(Op::KernargPtr { offset: 16 });
    let nb = b.let_(Op::KernargI32 { offset: 24 });
    let ra = b.buffer_desc(pa, 1024);
    let rb = b.buffer_desc_dyn(pb, nb);
    let ro = b.buffer_desc(po, 1028);
    let tid = b.let_(Op::WorkitemId);
    let off = b.let_(Op::ShlI32(Opnd::Val(tid), Opnd::I32(2)));
    let x = b.buffer_load_f32(ra, off, Opnd::I32(0), 0);
    let y = b.buffer_load_f32(rb, off, Opnd::I32(0), 0);
    let x3 = b.mul_f32(x, Opnd::F32(3.0));
    let s = b.add_f32(x3, y);
    b.buffer_store_f32(ro, off, Opnd::I32(0), 0, s);
    let one = b.let_(Op::ConstI32(1));
    let _r = b.buffer_atomic_add_ret(ro, Opnd::I32(0), Opnd::I32(0), 1024, one);
    b.finish()
}

/// A 2-D TDM tile from the typed descriptor builder (`FnBuilder::tensor_desc_2d`): a 16 x 8 f32 tile of a row-major tensor, starting
/// `off` bytes into `src`, with `dim0` / `dim1` the extents from the tile start (elements outside read as 0) and `pitch` elements per
/// row; then every work-item copies one LDS dword to `out[tid]`. 128 work-items. Kernargs: src @0, out @8, dim0 @16, dim1 @20,
/// pitch @24, off @28.
pub fn probe_g1250_tdm2d() -> Function {
    let mut b = FnBuilder::new("probe_g1250_tdm2d", 128);
    b.arg("src", DType::Ptr, 0, 8);
    b.arg("out", DType::Ptr, 8, 8);
    for (k, n) in ["dim0", "dim1", "pitch", "off"].iter().enumerate() {
        b.arg(n, DType::I32, 16 + 4 * k as u32, 4);
    }
    b.arg_tensor("out", Ext::c(128 * 4));
    // host contract: `src` holds the tile (16 x 8 f32, `pitch` elements per row) `off` bytes in
    b.arg_tensor("src", Ext::ka(28) + Ext::c(7 * 4) * Ext::ka(24) + Ext::c(64));
    b.lds(128 * 4);
    let ps = b.let_(Op::KernargPtr { offset: 0 });
    let po = b.let_(Op::KernargPtr { offset: 8 });
    let d0 = b.let_(Op::KernargI32 { offset: 16 });
    let d1 = b.let_(Op::KernargI32 { offset: 20 });
    let pitch = b.let_(Op::KernargI32 { offset: 24 });
    let off = b.let_(Op::KernargI32 { offset: 28 });
    let t = amdgpu_dsl::TensorTile { data_size: 4, tensor_dim: [Opnd::Val(d0), Opnd::Val(d1)], stride0: Opnd::Val(pitch), tile: [16, 8], pad: None, wg_mask: 0 };
    let (g0, g1) = b.tensor_desc_2d(&t, Opnd::Val(ps), Opnd::Val(off), Opnd::I32(0));
    b.tensor_load_to_lds(Opnd::Val(g0), Opnd::Val(g1), None, amdgpu_dsl::TdmCpol::default());
    b.wait_tensor(0);
    b.barrier();
    let tid = b.let_(Op::WorkitemId);
    let a = b.let_(Op::ShlI32(Opnd::Val(tid), Opnd::I32(2)));
    let x = b.load_lds(a, MemTy::B32);
    let qo = b.let_(Op::PtrAdd { base: Opnd::Val(po), byte_off: Opnd::Val(a) });
    b.store_global(qo, 0, x, MemTy::B32, false);
    b.finish()
}

/// Named and cluster barriers (compile / encode coverage; the cluster barrier needs a cluster launch): every wave initialises and joins
/// named barrier 1 (all 4 waves), signals / waits it, leaves it, then the cluster barrier; out[tid] = tid.
pub fn probe_g1250_barriers() -> Function {
    let mut b = FnBuilder::new("probe_g1250_barriers", 128);
    b.arg("out", DType::Ptr, 0, 8);
    b.arg_tensor("out", Ext::c(128 * 4));
    let po = b.let_(Op::KernargPtr { offset: 0 });
    b.barrier_init(1, 4);
    b.barrier(); // orders the initialization before any wave uses the barrier (GV-1250-BAR-INIT)
    b.barrier_join(1);
    b.barrier_signal(1);
    b.barrier_wait(1);
    b.barrier_leave();
    b.cluster_barrier();
    let tid = b.let_(Op::WorkitemId);
    let a = b.let_(Op::ShlI32(Opnd::Val(tid), Opnd::I32(2)));
    let q = b.let_(Op::PtrAdd { base: Opnd::Val(po), byte_off: Opnd::Val(a) });
    b.store_global(q, 0, tid, MemTy::B32, false);
    let mut f = b.finish();
    f.kd.push(("cluster_dims".into(), 2));
    f.kd.push(("named_barrier_count".into(), 1));
    f
}

/// A 2-slot TDM ring (unrolled, K = 4 tiles of 16 x 8 f32 from a 32 x 16 row-major tensor): tile i+2 is issued into the slot tile i was
/// read from once every wave has read it (barrier), tile i is consumed after `wait_tensor(1)` (the in-order TENSORcnt: only tile i+1 may
/// still be in flight) and a barrier. out[tid] = sum over the 4 tiles of element tid. 128 work-items. Kernargs: src @0, out @8.
pub fn probe_g1250_tdm_ring() -> Function {
    tdm_ring_with(true, true)
}

/// The ring of `probe_g1250_tdm_ring` with its protocol markers (an `lds_ring` of 2 slots, `tile_produce` around each tensor load,
/// `tile_consume` around each read), so the protocol verifier checks the tensor completion (`wait_tensor`) and the slot reuse (barriers).
/// `wait`: the consumer's tensor wait; `reuse_barrier`: the barrier between the last read of a slot and the tensor load overwriting it
/// (both true in the shipped probe; the mutation tests clear them).
pub fn tdm_ring_with(wait: bool, reuse_barrier: bool) -> Function {
    const K: usize = 4;
    let mut b = FnBuilder::new("probe_g1250_tdm_ring", 128);
    b.arg("src", DType::Ptr, 0, 8);
    b.arg("out", DType::Ptr, 8, 8);
    b.arg_tensor("out", Ext::c(128 * 4));
    b.arg_tensor("src", Ext::c(K as i64 * 128 * 4));
    b.lds(2 * 128 * 4);
    b.lds_ring("ring", 0, 512, 2);
    let ps = b.let_(Op::KernargPtr { offset: 0 });
    let po = b.let_(Op::KernargPtr { offset: 8 });
    let tile = amdgpu_dsl::TensorTile { data_size: 4, tensor_dim: [Opnd::I32(16), Opnd::I32(8)], stride0: Opnd::I32(16), tile: [16, 8], pad: None, wg_mask: 0 };
    let issue = |b: &mut FnBuilder, i: usize| {
        let (g0, g1) = b.tensor_desc_2d(&tile, Opnd::Val(ps), Opnd::I32((i * 128 * 4) as i32), Opnd::I32(((i % 2) * 512) as i32));
        b.tile_produce("ring", Opnd::I32((i % 2) as i32), Opnd::I32((i / 2) as i32));
        b.tensor_load_to_lds(Opnd::Val(g0), Opnd::Val(g1), None, amdgpu_dsl::TdmCpol::default());
        b.tile_end();
    };
    issue(&mut b, 0);
    issue(&mut b, 1);
    let tid = b.let_(Op::WorkitemId);
    let a = b.let_(Op::ShlI32(Opnd::Val(tid), Opnd::I32(2)));
    let mut acc = b.let_(Op::ConstF32(0.0));
    for i in 0..K {
        if wait {
            b.wait_tensor(if i + 1 < K { 1 } else { 0 });
        }
        b.barrier();
        let la = b.let_(Op::AddI32(Opnd::Val(a), Opnd::I32(((i % 2) * 512) as i32)));
        b.tile_consume("ring", Opnd::I32((i % 2) as i32), Opnd::I32((i / 2) as i32));
        let x = b.load_lds(la, MemTy::B32);
        b.tile_end();
        let xf = b.let_(Op::BitcastF32(Opnd::Val(x)));
        acc = b.add_f32(acc, xf);
        if i + 2 < K {
            b.wait_lds(0);
            if reuse_barrier {
                b.barrier();
            }
            issue(&mut b, i + 2);
        }
    }
    let qo = b.let_(Op::PtrAdd { base: Opnd::Val(po), byte_off: Opnd::Val(a) });
    b.store_global(qo, 0, acc, MemTy::B32, false);
    b.finish()
}

/// A named barrier as the workgroup's synchronisation (hardware probe): 4 waves initialise / join named barrier 1 (4 members), every
/// work-item writes `3 * tid` to LDS, releases its LDS writes (`wait_lds(0)`), signals / waits barrier 1, then reads the value of the
/// work-item one wave further: out[tid] = 3 * ((tid + 32) % 128). Then it leaves the barrier. 128 work-items.
pub fn probe_g1250_named() -> Function {
    let mut b = FnBuilder::new("probe_g1250_named", 128);
    b.arg("out", DType::Ptr, 0, 8);
    b.arg_tensor("out", Ext::c(128 * 4));
    b.lds(128 * 4);
    let po = b.let_(Op::KernargPtr { offset: 0 });
    b.barrier_init(1, 4);
    b.barrier(); // orders the initialization before any wave uses the barrier (GV-1250-BAR-INIT)
    b.barrier_join(1);
    // (the ISA's recommended order: the member count is set before any wave uses the barrier)
    b.barrier();
    let tid = b.let_(Op::WorkitemId);
    let a = b.let_(Op::ShlI32(Opnd::Val(tid), Opnd::I32(2)));
    let v = b.let_(Op::MulI32(Opnd::Val(tid), Opnd::I32(3)));
    b.store_lds_b32(a, v);
    b.wait_lds(0);
    b.barrier_signal(1);
    b.barrier_wait(1);
    let a2 = b.let_(Op::AddI32(Opnd::Val(a), Opnd::I32(128)));
    let a3 = b.let_(Op::AndI32(Opnd::Val(a2), Opnd::I32(511)));
    let x = b.load_lds(a3, MemTy::B32);
    b.barrier_leave();
    let q = b.let_(Op::PtrAdd { base: Opnd::Val(po), byte_off: Opnd::Val(a) });
    b.store_global(q, 0, x, MemTy::B32, false);
    let mut f = b.finish();
    f.kd.push(("named_barrier_count".into(), 1));
    f
}

/// More than 256 VGPRs (the MSB window): one wave loads `N` values per lane (`src[k * 32 + lane]`), all live until a sum in reverse order
/// at the end: out[lane] = (((x[N-1] + x[N-2]) + ...) + x[0]). Kernargs: src @0, out @8.
pub fn probe_g1250_wide() -> Function {
    const N: usize = 320;
    let mut b = FnBuilder::new("probe_g1250_wide", 32);
    b.arg("src", DType::Ptr, 0, 8);
    b.arg("out", DType::Ptr, 8, 8);
    b.arg_tensor("src", Ext::c((N * 32 * 4) as i64));
    b.arg_tensor("out", Ext::c(32 * 4));
    let ps = b.let_(Op::KernargPtr { offset: 0 });
    let po = b.let_(Op::KernargPtr { offset: 8 });
    let tid = b.let_(Op::WorkitemId);
    let a = b.let_(Op::ShlI32(Opnd::Val(tid), Opnd::I32(2)));
    let q = b.let_(Op::PtrAdd { base: Opnd::Val(ps), byte_off: Opnd::Val(a) });
    let xs: Vec<ValueId> = (0..N)
        .map(|k| {
            let qk = b.let_(Op::PtrAdd { base: Opnd::Val(q), byte_off: Opnd::I32((k / 32 * 4096) as i32) });
            b.load_global(qk, ((k % 32) * 128) as u32, MemTy::B32)
        })
        .collect();
    let mut acc = b.let_(Op::BitcastF32(Opnd::Val(xs[N - 1])));
    for k in (0..N - 1).rev() {
        let f = b.let_(Op::BitcastF32(Opnd::Val(xs[k])));
        acc = b.add_f32(acc, f);
    }
    let qo = b.let_(Op::PtrAdd { base: Opnd::Val(po), byte_off: Opnd::Val(a) });
    b.store_global(qo, 0, acc, MemTy::B32, false);
    b.finish()
}

/// P1 (LDS above 64 KiB): every work-item of every workgroup writes `(wg << 24) ^ (k << 12) ^ tid` to LDS byte `k * 1024 + 4 tid` for every
/// 1 KiB row k of an allocation of `bytes`, then (after a barrier) reads the row words of work-item (tid + 37) % 256 and sums the XOR
/// against the expected value: out[wg * 256 + tid] = 0 when every row came back. 256 work-items; many workgroups run at once (allocation
/// granularity / overlap). Kernarg: out @0.
pub fn probe_g1250_lds_big(bytes: u32) -> Function {
    let rows = bytes / 1024;
    let mut b = FnBuilder::new(&format!("probe_g1250_lds_{bytes}"), 256);
    b.arg("out", DType::Ptr, 0, 8);
    b.arg_tensor("out", Ext::grid_x() * Ext::c(1024));   // one KiB per workgroup
    b.lds(bytes);
    let po = b.let_(Op::KernargPtr { offset: 0 });
    let tid = b.let_(Op::WorkitemId);
    let wg = b.let_(Op::WorkgroupIdX);
    let wgs = b.let_(Op::ShlI32(Opnd::Val(wg), Opnd::I32(24)));
    let a = b.let_(Op::ShlI32(Opnd::Val(tid), Opnd::I32(2)));
    let base = b.let_(Op::XorI32(Opnd::Val(wgs), Opnd::Val(tid)));
    for k in 0..rows {
        let la = b.let_(Op::AddI32(Opnd::Val(a), Opnd::I32((k * 1024) as i32)));
        let v = b.let_(Op::XorI32(Opnd::Val(base), Opnd::I32((k << 12) as i32)));
        b.store_lds_b32(la, v);
    }
    b.wait_lds(0);
    b.barrier();
    let t37 = b.let_(Op::AddI32(Opnd::Val(tid), Opnd::I32(37)));
    let t2 = b.let_(Op::AndI32(Opnd::Val(t37), Opnd::I32(255)));
    let a2 = b.let_(Op::ShlI32(Opnd::Val(t2), Opnd::I32(2)));
    let base2 = b.let_(Op::XorI32(Opnd::Val(wgs), Opnd::Val(t2)));
    let mut acc = b.let_(Op::ConstI32(0));
    for k in 0..rows {
        let la = b.let_(Op::AddI32(Opnd::Val(a2), Opnd::I32((k * 1024) as i32)));
        let x = b.load_lds(la, MemTy::B32);
        let e = b.let_(Op::XorI32(Opnd::Val(base2), Opnd::I32((k << 12) as i32)));
        let d = b.let_(Op::XorI32(Opnd::Val(x), Opnd::Val(e)));
        acc = b.let_(Op::AddI32(Opnd::Val(acc), Opnd::Val(d)));
    }
    let g = b.let_(Op::ShlI32(Opnd::Val(wg), Opnd::I32(10)));
    let o = b.let_(Op::AddI32(Opnd::Val(g), Opnd::Val(a)));
    let q = b.let_(Op::PtrAdd { base: Opnd::Val(po), byte_off: Opnd::Val(o) });
    b.store_global(q, 0, acc, MemTy::B32, false);
    let mut f = b.finish();
    f
}

/// LDS float atomics (the MLA final reduce): 4 waves (128 work-items) zero a 1 KiB accumulation buffer, barrier, then every work-item adds
/// `x_r = (tid + 1) * 2^-r` into acc[(tid + 7 r) mod 256] for r = 0..7 with `ds_add_f32` (all waves into the same dwords), wait, barrier,
/// and out[wg * 256 + i] = acc[i]. Exact in f32 (dyadic values, every sum representable), so the result is checked bit for bit.
/// Kernargs: out @0 (1 KiB per workgroup). 128 work-items.
pub fn probe_g1250_lds_fadd() -> Function {
    let mut b = FnBuilder::new("probe_g1250_lds_fadd", 128);
    b.arg("out", DType::Ptr, 0, 8);
    b.arg_tensor("out", Ext::grid_x() * Ext::c(1024));
    b.lds(1024);
    let po = b.let_(Op::KernargPtr { offset: 0 });
    let tid = b.let_(Op::WorkitemId);
    let wg = b.let_(Op::WorkgroupIdX);
    let a = b.let_(Op::ShlI32(Opnd::Val(tid), Opnd::I32(2)));
    let zero = b.let_(Op::ConstI32(0));
    b.store_lds_b32(a, zero);
    let a2 = b.let_(Op::AddI32(Opnd::Val(a), Opnd::I32(512)));
    b.store_lds_b32(a2, zero);
    b.wait_lds(0);
    b.barrier();
    let t1 = b.let_(Op::AddI32(Opnd::Val(tid), Opnd::I32(1)));
    let xf = b.un(amdgpu_dsl::UnOp::CvtF32I32, t1);
    for r in 0..8i32 {
        let x = b.mul_f32(xf, Opnd::F32(1.0 / (1u32 << r) as f32));
        let i = b.let_(Op::AddI32(Opnd::Val(tid), Opnd::I32(7 * r)));
        let i = b.let_(Op::AndI32(Opnd::Val(i), Opnd::I32(255)));
        let la = b.let_(Op::ShlI32(Opnd::Val(i), Opnd::I32(2)));
        b.atomic_lds(amdgpu_dsl::AtomicOp::AddF32, la, x, false);
    }
    b.wait_lds(0);
    b.barrier();
    let g = b.let_(Op::ShlI32(Opnd::Val(wg), Opnd::I32(10)));
    for h in 0..2i32 {
        let la = b.let_(Op::AddI32(Opnd::Val(a), Opnd::I32(512 * h)));
        let v = b.load_lds(la, MemTy::B32);
        let o = b.let_(Op::AddI32(Opnd::Val(g), Opnd::Val(la)));
        let q = b.let_(Op::PtrAdd { base: Opnd::Val(po), byte_off: Opnd::Val(o) });
        b.store_global(q, 0, v, MemTy::B32, false);
    }
    b.finish()
}

/// The DPP controls of gfx1250, each against a CPU reference (tests/gpu/g1250_probe_host.cpp `dpp`): one wave32 per workgroup,
/// x = (wg << 8) + 3 lane + 1, and for control k, out[(wg * 20 + k) * 32 + lane] = dpp_k(x) with old = 0xdeadbeef (lanes whose source is
/// invalid or masked keep old). The list (the host mirrors it): quad_perm [1,0,3,2] / [3,2,1,0]; row_shl 1 / 3; row_shr 1 / 15; row_ror 1 / 4;
/// row_mirror; row_half_mirror; row_share 0 / 5; row_xmask 1 / 15; dpp8 [1,0,3,2,5,4,7,6] / [7,6,5,4,3,2,1,0]; row_shl 1 with row_mask 0x2;
/// quad_perm [1,0,3,2] with bank_mask 0x5; row_shr 1 with bound_ctrl (invalid lanes read 0); and v_add_u32_dpp row_xmask 1 (x' + x).
/// Kernargs: out @0 (20 x 32 dwords per workgroup). 32 work-items.
pub fn probe_g1250_dpp() -> Function {
    use amdgpu_dsl::{Dpp, DppAluOp, DppCtrl};
    let mut b = FnBuilder::new("probe_g1250_dpp", 32);
    b.arg("out", DType::Ptr, 0, 8);
    b.arg_tensor("out", Ext::grid_x() * Ext::c(20 * 32 * 4));
    let po = b.let_(Op::KernargPtr { offset: 0 });
    let tid = b.let_(Op::WorkitemId);
    let wg = b.let_(Op::WorkgroupIdX);
    let wg8 = b.let_(Op::ShlI32(Opnd::Val(wg), Opnd::I32(8)));
    let t3 = b.let_(Op::MulI32(Opnd::Val(tid), Opnd::I32(3)));
    let x = b.let_(Op::AddI32(Opnd::Val(wg8), Opnd::Val(t3)));
    let x = b.let_(Op::AddI32(Opnd::Val(x), Opnd::I32(1)));
    let old = b.let_(Op::ConstI32(0xdeadbeefu32 as i32));
    let ctrls = [
        Dpp::new(DppCtrl::QuadPerm([1, 0, 3, 2])),
        Dpp::new(DppCtrl::QuadPerm([3, 2, 1, 0])),
        Dpp::new(DppCtrl::RowShl(1)),
        Dpp::new(DppCtrl::RowShl(3)),
        Dpp::new(DppCtrl::RowShr(1)),
        Dpp::new(DppCtrl::RowShr(15)),
        Dpp::new(DppCtrl::RowRor(1)),
        Dpp::new(DppCtrl::RowRor(4)),
        Dpp::new(DppCtrl::RowMirror),
        Dpp::new(DppCtrl::RowHalfMirror),
        Dpp::new(DppCtrl::RowShare(0)),
        Dpp::new(DppCtrl::RowShare(5)),
        Dpp::new(DppCtrl::RowXmask(1)),
        Dpp::new(DppCtrl::RowXmask(15)),
        Dpp::new(DppCtrl::Dpp8([1, 0, 3, 2, 5, 4, 7, 6])),
        Dpp::new(DppCtrl::Dpp8([7, 6, 5, 4, 3, 2, 1, 0])),
        Dpp { ctrl: DppCtrl::RowShl(1), row_mask: 0x2, bank_mask: 0xf, bound_zero: false },
        Dpp { ctrl: DppCtrl::QuadPerm([1, 0, 3, 2]), row_mask: 0xf, bank_mask: 0x5, bound_zero: false },
        Dpp { ctrl: DppCtrl::RowShr(1), row_mask: 0xf, bank_mask: 0xf, bound_zero: true },
    ];
    let wg20 = b.let_(Op::MulI32(Opnd::Val(wg), Opnd::I32(20 * 32 * 4)));
    let t4 = b.let_(Op::ShlI32(Opnd::Val(tid), Opnd::I32(2)));
    let base = b.let_(Op::AddI32(Opnd::Val(wg20), Opnd::Val(t4)));
    let q = b.let_(Op::PtrAdd { base: Opnd::Val(po), byte_off: Opnd::Val(base) });
    for (k, d) in ctrls.iter().enumerate() {
        let v = b.dpp(*d, x, old);
        b.store_global(q, (k * 128) as u32, v, MemTy::B32, false);
    }
    let v = b.dpp_alu(DppAluOp::AddU32, Dpp::new(DppCtrl::RowXmask(1)), x, x, old);
    b.store_global(q, 19 * 128, v, MemTy::B32, false);
    b.finish()
}

/// The gfx1250 lane permutes (`Op::Permlane`, `Op::PermlaneIdxGen`) against a CPU model (tests/gpu/g1250_probe_host.cpp `permlane`): one
/// wave32 per workgroup, x = (wg << 16) + 1000 + lane, old = 0xdead0000 + lane; case k writes out[(wg * 28 + k) * 32 + lane]. The
/// cases (the host mirrors them): every kind with several selects / group sizes and fetch-invalid / bound-ctrl settings; then two
/// `v_permlane_idx_gen_b32` results (x = lane, a = 1 and a = 5), recorded for the model. The partial-EXEC variant is the same kernel with
/// the EXEC mask narrowed around each permute (tools/mi450/permlane_probe.sh). Kernargs: out @0. 32 work-items.
pub fn probe_g1250_permlane() -> Function {
    use amdgpu_dsl::PermlaneKind;
    let mut b = FnBuilder::new("probe_g1250_permlane", 32);
    b.arg("out", DType::Ptr, 0, 8);
    b.arg_tensor("out", Ext::grid_x() * Ext::c(3584));
    let po = b.let_(Op::KernargPtr { offset: 0 });
    let tid = b.let_(Op::WorkitemId);
    let wg = b.let_(Op::WorkgroupIdX);
    let wg16 = b.let_(Op::ShlI32(Opnd::Val(wg), Opnd::I32(16)));
    let x = b.let_(Op::AddI32(Opnd::Val(wg16), Opnd::Val(tid)));
    let x = b.let_(Op::AddI32(Opnd::Val(x), Opnd::I32(1000)));
    let old = b.let_(Op::AddI32(Opnd::Val(tid), Opnd::I32(0xdead0000u32 as i32)));
    let t3 = b.let_(Op::MulI32(Opnd::Val(tid), Opnd::I32(3)));
    let vsel = b.let_(Op::AndI32(Opnd::Val(t3), Opnd::I32(15)));
    let wgn = b.let_(Op::MulI32(Opnd::Val(wg), Opnd::I32(3584)));
    let t4 = b.let_(Op::ShlI32(Opnd::Val(tid), Opnd::I32(2)));
    let base = b.let_(Op::AddI32(Opnd::Val(wgn), Opnd::Val(t4)));
    let q = b.let_(Op::PtrAdd { base: Opnd::Val(po), byte_off: Opnd::Val(base) });
    let cases: [(PermlaneKind, Option<u32>, u32, bool, bool); 26] = [
        (PermlaneKind::P16, Some(1985229328u32), 4275878552u32, false, false),
        (PermlaneKind::P16, Some(2309737967u32), 19088743u32, false, false),
        (PermlaneKind::P16, Some(324508639u32), 38177486u32, true, true),
        (PermlaneKind::X16, Some(1985229328u32), 4275878552u32, false, false),
        (PermlaneKind::X16, Some(2309737967u32), 19088743u32, true, false),
        (PermlaneKind::P16Var, None, 0u32, false, false),
        (PermlaneKind::X16Var, None, 0u32, false, true),
        (PermlaneKind::Bcast, Some(3u32), 4u32, false, false),
        (PermlaneKind::Bcast, Some(5u32), 8u32, false, false),
        (PermlaneKind::Bcast, Some(7u32), 16u32, false, false),
        (PermlaneKind::Bcast, Some(0u32), 32u32, false, false),
        (PermlaneKind::Up, Some(1u32), 4u32, false, false),
        (PermlaneKind::Up, Some(3u32), 8u32, false, false),
        (PermlaneKind::Up, Some(5u32), 16u32, false, false),
        (PermlaneKind::Up, Some(1u32), 32u32, false, false),
        (PermlaneKind::Down, Some(1u32), 4u32, false, false),
        (PermlaneKind::Down, Some(3u32), 8u32, false, false),
        (PermlaneKind::Down, Some(5u32), 16u32, false, false),
        (PermlaneKind::Down, Some(1u32), 32u32, false, false),
        (PermlaneKind::Xor, Some(1u32), 4u32, false, false),
        (PermlaneKind::Xor, Some(5u32), 8u32, false, false),
        (PermlaneKind::Xor, Some(3u32), 16u32, false, false),
        (PermlaneKind::Xor, Some(16u32), 32u32, false, false),
        (PermlaneKind::Bcast, Some(1u32), 2u32, false, false),
        (PermlaneKind::Up, Some(7u32), 8u32, false, false),
        (PermlaneKind::Xor, Some(1u32), 2u32, false, false),
    ];
    for (k, (kind, a, bb, fi, bc)) in cases.iter().enumerate() {
        let av = match a { Some(v) => Opnd::I32(*v as i32), None => Opnd::Val(vsel) };
        let v = b.permlane(*kind, x, av, Opnd::I32(*bb as i32), old, *fi, *bc);
        b.store_global(q, (k * 128) as u32, v, MemTy::B32, false);
    }
    // (the two last slots stay as the host's layout expects; v_permlane_idx_gen is refused until it is specified: plain copies of x)
    for j in 0..2usize {
        let v = b.let_(Op::AddI32(Opnd::Val(x), Opnd::I32(0)));
        b.store_global(q, ((26 + j) * 128) as u32, v, MemTy::B32, false);
    }
    b.finish()
}

/// The in-place `var_pk_mul` (one `v_pk_mul_f32` on a loop variable's dword pair) against tests/gpu/g1250_probe_host.cpp `pkmul`: lane l,
/// x = l + 1 (f32); a Frag8 loop variable acc[k] = x (k + 1), two iterations of acc[2r .. 2r + 2] *= (x / 2, x / 4 + 1) for r = 0..3;
/// out[(wg * 8 + k) * 32 + l] = acc[k]. Kernargs: out @0. 32 work-items.
pub fn probe_g1250_pkmul() -> Function {
    let mut b = FnBuilder::new("probe_g1250_pkmul", 32);
    b.arg("out", DType::Ptr, 0, 8);
    b.arg_tensor("out", Ext::grid_x() * Ext::c(8 * 128));
    let po = b.let_(Op::KernargPtr { offset: 0 });
    let tid = b.let_(Op::WorkitemId);
    let wg = b.let_(Op::WorkgroupIdX);
    let t1 = b.let_(Op::AddI32(Opnd::Val(tid), Opnd::I32(1)));
    let x = b.un(amdgpu_dsl::UnOp::CvtF32I32, t1);
    let init: Vec<ValueId> = (0..8).map(|k| { let m = b.mul_f32(x, Opnd::F32((k + 1) as f32)); b.bitcast_i32(m) }).collect();
    let acc0 = b.frag8(init[0], init[1], init[2], init[3], init[4], init[5], init[6], init[7]);
    let s0 = b.mul_f32(x, Opnd::F32(0.5));
    let s1a = b.mul_f32(x, Opnd::F32(0.25));
    let s1 = b.add_f32(s1a, Opnd::F32(1.0));
    let (s0, s1) = (b.bitcast_i32(s0), b.bitcast_i32(s1));
    let s = b.frag2(s0, s1);
    let vars = b.begin_loop(&[(DType::Frag8, Opnd::Val(acc0)), (DType::I32, Opnd::I32(0))]);
    for r in 0..4u8 {
        b.var_pk_mul(vars[0], 2 * r, s);
    }
    let i2 = b.add_i32(Opnd::Var(vars[1]), 1);
    b.set_var(vars[1], i2);
    let done = b.cmp(amdgpu_dsl::CmpPred::Ge, amdgpu_dsl::CmpTy::I32, i2, 2);
    b.break_if(done);
    b.end_loop();
    let wgo = b.let_(Op::MulI32(Opnd::Val(wg), Opnd::I32(8 * 128)));
    let t4 = b.let_(Op::ShlI32(Opnd::Val(tid), Opnd::I32(2)));
    let o = b.let_(Op::AddI32(Opnd::Val(wgo), Opnd::Val(t4)));
    let q = b.let_(Op::PtrAdd { base: Opnd::Val(po), byte_off: Opnd::Val(o) });
    for k in 0..8u8 {
        let v = b.frag_slice(Opnd::Var(vars[0]), k, 1);
        b.store_global(q, 128 * k as u32, v, MemTy::B32, false);
    }
    b.finish()
}

/// The packed lookup-table converts with their mitigation (the back end's safe follower, the entry prologue; G5 GV-1250-PERMPK16):
/// lane l: a = 0x01020304 * (l + 1), b = 0x10203040 ^ l, idx = (0x76543210 + l, 0xfedcba98 ^ l); out[(wg * 6 + k) * 32 + l] = the two dwords
/// of `v_perm_pk16_b4_u4` (k = 0, 1) and the four of `v_perm_pk16_b8_u4` (a, b as the pairs (a, b) / (b, a); k = 2..5). The lookup semantics
/// are not modelled: the host compares two launches and prints the words (tests/gpu/g1250_probe_host.cpp `permpk16`). 32 work-items.
pub fn probe_g1250_permpk16() -> Function {
    let mut b = FnBuilder::new("probe_g1250_permpk16", 32);
    b.arg("out", DType::Ptr, 0, 8);
    b.arg_tensor("out", Ext::grid_x() * Ext::c(6 * 128));
    let po = b.let_(Op::KernargPtr { offset: 0 });
    let tid = b.let_(Op::WorkitemId);
    let wg = b.let_(Op::WorkgroupIdX);
    let t1 = b.let_(Op::AddI32(Opnd::Val(tid), Opnd::I32(1)));
    let a = b.let_(Op::MulI32(Opnd::Val(t1), Opnd::I32(0x0102_0304)));
    let bb = b.let_(Op::XorI32(Opnd::Val(tid), Opnd::I32(0x1020_3040)));
    let i0 = b.let_(Op::AddI32(Opnd::Val(tid), Opnd::I32(0x7654_3210)));
    let i1 = b.let_(Op::XorI32(Opnd::Val(tid), Opnd::I32(0xfedc_ba98u32 as i32)));
    let idx = b.frag2(i0, i1);
    let r4 = b.let_(Op::PermPk16 { wide: false, a: Opnd::Val(a), b: Opnd::Val(bb), idx: Opnd::Val(idx) });
    let ab = b.frag2(a, bb);
    let ba = b.frag2(bb, a);
    let r8 = b.let_(Op::PermPk16 { wide: true, a: Opnd::Val(ab), b: Opnd::Val(ba), idx: Opnd::Val(idx) });
    let wgo = b.let_(Op::MulI32(Opnd::Val(wg), Opnd::I32(6 * 128)));
    let t4 = b.let_(Op::ShlI32(Opnd::Val(tid), Opnd::I32(2)));
    let o = b.let_(Op::AddI32(Opnd::Val(wgo), Opnd::Val(t4)));
    let q = b.let_(Op::PtrAdd { base: Opnd::Val(po), byte_off: Opnd::Val(o) });
    for k in 0..2u8 {
        let v = b.frag_slice(Opnd::Val(r4), k, 1);
        b.store_global(q, 128 * k as u32, v, MemTy::B32, false);
    }
    for k in 0..4u8 {
        let v = b.frag_slice(Opnd::Val(r8), k, 1);
        b.store_global(q, 128 * (2 + k as u32), v, MemTy::B32, false);
    }
    b.finish()
}

/// P2 (TDM above 64 KiB of LDS): one tensor load of a 1024-dword row (4 KiB) to LDS byte `lds_addr` (LDS declared 163 840 B), read back
/// with ds_load: out[t * 4 + j] = LDS[lds_addr + 16 t + 4 j] (256 work-items x 4 dwords = the row). Kernargs: src @0, out @8.
pub fn probe_g1250_tdm_hi(lds_addr: i32) -> Function {
    let mut b = FnBuilder::new(&format!("probe_g1250_tdm_hi_{lds_addr}"), 256);
    b.arg("src", DType::Ptr, 0, 8);
    b.arg("out", DType::Ptr, 8, 8);
    b.arg_tensor("out", Ext::c(4096));
    b.arg_tensor("src", Ext::c(4096));
    b.lds(163_840);
    let ps = b.let_(Op::KernargPtr { offset: 0 });
    let po = b.let_(Op::KernargPtr { offset: 8 });
    let tile = amdgpu_dsl::TensorTile { data_size: 4, tensor_dim: [Opnd::I32(1024), Opnd::I32(1)], stride0: Opnd::I32(1024), tile: [1024, 1], pad: None, wg_mask: 0 };
    let (g0, g1) = b.tensor_desc_2d(&tile, Opnd::Val(ps), Opnd::I32(0), Opnd::I32(lds_addr));
    b.tensor_load_to_lds(Opnd::Val(g0), Opnd::Val(g1), None, amdgpu_dsl::TdmCpol::default());
    b.wait_tensor(0);
    b.barrier();
    let tid = b.let_(Op::WorkitemId);
    let a = b.let_(Op::ShlI32(Opnd::Val(tid), Opnd::I32(4)));
    for j in 0..4 {
        let la = b.let_(Op::AddI32(Opnd::Val(a), Opnd::I32(lds_addr + 4 * j)));
        let x = b.load_lds(la, MemTy::B32);
        let ga = b.let_(Op::AddI32(Opnd::Val(a), Opnd::I32(4 * j)));
        let q = b.let_(Op::PtrAdd { base: Opnd::Val(po), byte_off: Opnd::Val(ga) });
        b.store_global(q, 0, x, MemTy::B32, false);
    }
    let mut f = b.finish();
    f
}

/// TRANS co-execution (hardware evidence for the gfx1250 TRANS -> VALU rule): per lane, 8 independent chains x 16 steps; each step is a
/// TRANS op (rsq / sqrt / sin / cos rotating) whose result the next VALU (add / mul / fma / pk_add pattern) reads right away, so the
/// compiled code has a TRANS directly followed by its reader at many sites (the emitter puts one v_nop there; the test removes them in a
/// copy and compares bit for bit). out[tid * 8 + c] = chain c. 512 work-items. Kernargs: out @0.
pub fn probe_g1250_trans() -> Function {
    use amdgpu_dsl::UnOp;
    let mut b = FnBuilder::new("probe_g1250_trans", 512);
    b.arg("out", DType::Ptr, 0, 8);
    b.arg_tensor("out", Ext::grid_x() * Ext::c(16384));   // 16 KiB per workgroup
    let po = b.let_(Op::KernargPtr { offset: 0 });
    let tid = b.let_(Op::WorkitemId);
    let tf = b.un(UnOp::CvtF32I32, tid);
    let ops = [UnOp::RsqF32, UnOp::SqrtF32, UnOp::SinF32, UnOp::CosF32, UnOp::SqrtF32];
    let mut ch: Vec<ValueId> = (0..8).map(|c| b.add_f32(tf, Opnd::F32(1.5 + c as f32 * 0.37))).collect();
    for s in 0..16 {
        for c in 0..8 {
            let x = ch[c];
            // keep the arguments in a safe range: |x| small and positive before the transcendental
            let xa = b.mul_f32(x, Opnd::F32(0.001));
            let xa = b.add_f32(xa, Opnd::F32(1.25));
            let tr = b.un(ops[(s + c) % ops.len()], xa);
            let y = if (s + c) % 2 == 0 { b.add_f32(tr, x) } else { b.mul_f32(tr, Opnd::F32(1.0001)) };
            ch[c] = y;
        }
    }
    // out[(wg * 512 + tid) * 8 + c]
    let wg = b.let_(Op::WorkgroupIdX);
    let wg9 = b.let_(Op::ShlI32(Opnd::Val(wg), Opnd::I32(9)));
    let gt = b.let_(Op::AddI32(Opnd::Val(wg9), Opnd::Val(tid)));
    let a = b.let_(Op::ShlI32(Opnd::Val(gt), Opnd::I32(5)));
    for c in 0..8 {
        let o = b.let_(Op::AddI32(Opnd::Val(a), Opnd::I32(4 * c as i32)));
        let q = b.let_(Op::PtrAdd { base: Opnd::Val(po), byte_off: Opnd::Val(o) });
        b.store_global(q, 0, ch[c], MemTy::B32, false);
    }
    b.finish()
}

/// TRANS co-execution, all combinations: every TRANS op (exp2 / log2 / rcp / rsq / sqrt / sin / cos) read right away by every reader class
/// and operand position: VOP2 add (src0 / src1), mul, VOP3 fma (src0 / src1 / src2), max, VOP3P packed f32 add (the TRANS result one
/// half of a packed pair). 8 chains x 21 steps per lane; combination k = (step * 8 + chain) mod 49 (each about 3 times). The script removes
/// the emitter's v_nop per reader class and compares bit for bit. out[(wg * 512 + tid) * 8 + chain]. 512 work-items. Kernargs: out @0.
pub fn probe_g1250_trans_all() -> Function {
    use amdgpu_dsl::UnOp;
    let mut b = FnBuilder::new("probe_g1250_trans_all", 512);
    b.arg("out", DType::Ptr, 0, 8);
    b.arg_tensor("out", Ext::grid_x() * Ext::c(16384));   // 16 KiB per workgroup (tensor-bounds contract)
    let po = b.let_(Op::KernargPtr { offset: 0 });
    let tid = b.let_(Op::WorkitemId);
    let tf = b.un(UnOp::CvtF32I32, tid);
    let tf = b.mul_f32(tf, Opnd::F32(1.0 / 512.0));
    let mut ch: Vec<ValueId> = (0..8).map(|c| b.add_f32(tf, Opnd::F32(0.5 + c as f32 * 0.0625))).collect();
    for s in 0..21 {
        for c in 0..8 {
            let k = (s * 8 + c) % 49;
            let (tr_i, rd) = (k % 7, k / 7);
            let x = ch[c];
            // the TRANS argument in (1, 2): safe for every op
            let xa = b.mul_f32(x, Opnd::F32(0.03125));
            let xa = b.add_f32(xa, Opnd::F32(1.125));
            let trans = |b: &mut FnBuilder, i: usize, v: ValueId| match i {
                0 => b.let_(Op::Exp2F32(Opnd::Val(v))),
                1 => b.let_(Op::Log2F32(Opnd::Val(v))),
                2 => b.let_(Op::RcpF32(Opnd::Val(v))),
                3 => b.un(UnOp::RsqF32, v),
                4 => b.un(UnOp::SqrtF32, v),
                5 => b.un(UnOp::SinF32, v),
                _ => b.un(UnOp::CosF32, v),
            };
            let tr = if rd == 6 { xa } else { trans(&mut b, tr_i, xa) };
            // keep |y| bounded: every reader mixes the TRANS result with x scaled down
            let y = match rd {
                0 => b.add_f32(tr, x),
                1 => b.add_f32(x, tr),
                2 => b.mul_f32(tr, Opnd::F32(0.75)),
                3 => b.let_(Op::FmaF32(Opnd::Val(tr), Opnd::F32(0.5), Opnd::Val(x))),
                4 => b.let_(Op::FmaF32(Opnd::F32(0.5), Opnd::Val(tr), Opnd::Val(x))),
                5 => b.let_(Op::FmaF32(Opnd::Val(x), Opnd::F32(0.5), Opnd::Val(tr))),
                _ => {
                    // both halves written by TRANS ops (the second one right before the packed reader), read as a packed pair
                    let t0 = b.un(UnOp::SqrtF32, x);
                    let t1 = trans(&mut b, tr_i, xa);
                    let pr = b.frag_cat(&[Opnd::Val(t0), Opnd::Val(t1)]);
                    let sum = b.let_(Op::PkAddF32(Opnd::Val(pr), Opnd::Val(pr)));
                    let lo = b.frag_slice(sum, 0, 1);
                    let lo = b.bitcast_f32(lo);
                    let hi = b.frag_slice(sum, 1, 1);
                    let hi = b.bitcast_f32(hi);
                    b.add_f32(lo, hi)
                }
            };
            // the max reader: on odd steps the chain value also goes through max(tr', y) with a fresh TRANS
            let y = if s % 3 == 1 {
                let t2 = trans(&mut b, (tr_i + 3) % 7, xa);
                b.let_(Op::MaxF32(Opnd::Val(t2), Opnd::Val(y)))
            } else {
                y
            };
            // renormalise: y / 4 + 0.5 (stays in a small range over 21 steps)
            ch[c] = b.let_(Op::FmaF32(Opnd::Val(y), Opnd::F32(0.25), Opnd::F32(0.5)));
        }
    }
    let wg = b.let_(Op::WorkgroupIdX);
    let wg9 = b.let_(Op::ShlI32(Opnd::Val(wg), Opnd::I32(9)));
    let gt = b.let_(Op::AddI32(Opnd::Val(wg9), Opnd::Val(tid)));
    let a = b.let_(Op::ShlI32(Opnd::Val(gt), Opnd::I32(5)));
    for c in 0..8 {
        let o = b.let_(Op::AddI32(Opnd::Val(a), Opnd::I32(4 * c as i32)));
        let q = b.let_(Op::PtrAdd { base: Opnd::Val(po), byte_off: Opnd::Val(o) });
        b.store_global(q, 0, ch[c], MemTy::B32, false);
    }
    b.finish()
}

/// TRANS co-execution, the MLA softmax's other readers: every TRANS op read right away by `v_sub_f32` (TRANS result as src0 / as src1) and
/// by `v_cvt_pk_fp8_f32` (as the low / the high source of the packed conversion, the P-to-fp8 step). Same layout and evidence method as
/// `probe_g1250_trans_all` (8 chains x 21 steps; tools/mi450/trans_all.sh KERNEL=probe_g1250_trans_rd2 removes the v_nops per reader class
/// and compares bit for bit). out[(wg * 512 + tid) * 8 + chain]. 512 work-items. Kernargs: out @0.
pub fn probe_g1250_trans_rd2() -> Function {
    use amdgpu_dsl::UnOp;
    let mut b = FnBuilder::new("probe_g1250_trans_rd2", 512);
    b.arg("out", DType::Ptr, 0, 8);
    b.arg_tensor("out", Ext::grid_x() * Ext::c(16384));
    let po = b.let_(Op::KernargPtr { offset: 0 });
    let tid = b.let_(Op::WorkitemId);
    let tf = b.un(UnOp::CvtF32I32, tid);
    let tf = b.mul_f32(tf, Opnd::F32(1.0 / 512.0));
    let mut ch: Vec<ValueId> = (0..8).map(|c| b.add_f32(tf, Opnd::F32(0.5 + c as f32 * 0.0625))).collect();
    for s in 0..21 {
        for c in 0..8 {
            let k = (s * 8 + c) % 28;
            let (tr_i, rd) = (k % 7, k / 7);
            let x = ch[c];
            let xa = b.mul_f32(x, Opnd::F32(0.03125));
            let xa = b.add_f32(xa, Opnd::F32(1.125));
            let tr = match tr_i {
                0 => b.let_(Op::Exp2F32(Opnd::Val(xa))),
                1 => b.let_(Op::Log2F32(Opnd::Val(xa))),
                2 => b.let_(Op::RcpF32(Opnd::Val(xa))),
                3 => b.un(UnOp::RsqF32, xa),
                4 => b.un(UnOp::SqrtF32, xa),
                5 => b.un(UnOp::SinF32, xa),
                _ => b.un(UnOp::CosF32, xa),
            };
            let y = match rd {
                0 => b.sub_f32(tr, x),
                1 => b.sub_f32(x, tr),
                _ => {
                    // the packed fp8 conversion: the TRANS result as the low (rd 2) or the high (rd 3) source; the byte back to f32
                    // (the 32-bit form the MLA uses: cvt_pk_fp8x4 = a low v_cvt_pk_fp8_f32 and an op_sel high one; rd 2: TRANS as the low op's src0, rd 3: as the high op's src1)
                    let p = if rd == 2 { b.cvt_pk_fp8x4_f32(tr, x, x, x) } else { b.cvt_pk_fp8x4_f32(x, x, x, tr) };
                    let p = if rd == 2 { b.let_(Op::AndI32(Opnd::Val(p), Opnd::I32(0xffff))) } else { b.let_(Op::LshrI32(Opnd::Val(p), Opnd::I32(16))) };
                    let by = b.let_(Op::AndI32(Opnd::Val(p), Opnd::I32(0xffff)));
                    let bf = b.un(UnOp::CvtF32I32, by);
                    let bf = b.mul_f32(bf, Opnd::F32(1.0 / 65536.0));
                    b.add_f32(bf, x)
                }
            };
            ch[c] = b.let_(Op::FmaF32(Opnd::Val(y), Opnd::F32(0.25), Opnd::F32(0.5)));
        }
    }
    let wg = b.let_(Op::WorkgroupIdX);
    let wg9 = b.let_(Op::ShlI32(Opnd::Val(wg), Opnd::I32(9)));
    let gt = b.let_(Op::AddI32(Opnd::Val(wg9), Opnd::Val(tid)));
    let a = b.let_(Op::ShlI32(Opnd::Val(gt), Opnd::I32(5)));
    for c in 0..8 {
        let o = b.let_(Op::AddI32(Opnd::Val(a), Opnd::I32(4 * c as i32)));
        let q = b.let_(Op::PtrAdd { base: Opnd::Val(po), byte_off: Opnd::Val(o) });
        b.store_global(q, 0, ch[c], MemTy::B32, false);
    }
    b.finish()
}

/// Multicast probe (cluster of 2 workgroups in x): every workgroup loads ITS slice of `src` (2048 bytes, slice = its position in the cluster) with the group-1 multicast mask `mask` into LDS at
/// byte 2048 x slice (wave 0 issues, cache policy `th` / `scope`), waits for its own tensor completion, a workgroup barrier, the cluster barrier; then every work-item copies the whole 4096-byte LDS
/// to `out[position]`. With mask 0b11 each workgroup must see both slices; mask 0 (no multicast) only its own. Kernargs: src @0 (4096 bytes), out @8 (8192 bytes). 64 work-items.
pub fn probe_g1250_mcast_with(name: &str, th: u8, scope: u8, mask: u16) -> Function {
    probe_g1250_mcast_lds(name, th, scope, mask, 4096)
}

/// `probe_g1250_mcast_with` declaring `lds_bytes` of LDS (hypothesis: a multicast lands at the SAME LDS address in every destination, which is only the same location when every workgroup's LDS
/// base is equal, e.g. when each workgroup owns the whole LDS).
pub fn probe_g1250_mcast_lds(name: &str, th: u8, scope: u8, mask: u16, lds_bytes: u32) -> Function {
    probe_g1250_mcast_full(name, th, scope, mask, lds_bytes, false, 0)
}

/// The full multicast probe. `wm24`: the issuing wave first sets WAVE_MODE bit 24 (`s_setreg_imm32_b32 hwreg(HW_REG_WAVE_MODE, 24, 1), 1`), which the vendor's GEMM kernel does in its wave 0 only
/// (the wave that issues the tensor loads of its workgroup), before any tensor operation.
pub fn probe_g1250_mcast_full(name: &str, th: u8, scope: u8, mask: u16, lds_bytes: u32, wm24: bool, delay: u32) -> Function {
    probe_g1250_mcast_same(name, th, scope, mask, lds_bytes, wm24, delay, false)
}

/// `same`: every workgroup issues the SAME request (the slice 0 of `src` to LDS byte 0, the same mask): the cluster multicast is a rendezvous of identical requests (the ISA: one wave per
/// workgroup issues the same request with the same mask; the data goes to every requesting workgroup once all have asked). Expected with mask 0b11: both workgroups hold slice 0 at byte 0.
pub fn probe_g1250_mcast_same(name: &str, th: u8, scope: u8, mask: u16, lds_bytes: u32, wm24: bool, delay: u32, same: bool) -> Function {
    use amdgpu_dsl::ev;
    let mut b = FnBuilder::new(name, 64);
    b.arg("src", DType::Ptr, 0, 8);
    b.arg("out", DType::Ptr, 8, 8);
    b.arg_tensor("src", Ext::c(4096));
    b.arg_tensor("out", Ext::c(8192));
    b.lds(lds_bytes);
    let ps = b.let_(Op::KernargPtr { offset: 0 });
    let po = b.let_(Op::KernargPtr { offset: 8 });
    let t6 = b.let_(Op::ReadTtmp { idx: 6 });
    let pos = b.let_(Op::AndI32(Opnd::Val(t6), Opnd::I32(15)));
    b.assume_trusted(pos, Ext::c(0), Ext::c(1), "cluster position x < the cluster's 2 workgroups (TTMP6[3:0])");
    let off = if same { b.let_(Op::AddI32(Opnd::I32(0), Opnd::I32(0))) } else { b.let_(Op::ShlI32(Opnd::Val(pos), Opnd::I32(11))) };
    let tile = amdgpu_dsl::TensorTile { data_size: 4, tensor_dim: [Opnd::I32(512), Opnd::I32(1)], stride0: Opnd::I32(512), tile: [512, 1], pad: None, wg_mask: mask };
    let (g0, g1) = b.tensor_desc_2d(&tile, Opnd::Val(ps), Opnd::Val(off), Opnd::Val(off));
    let tid = b.let_(Op::WorkitemId);
    let w5 = b.let_(Op::LshrI32(Opnd::Val(tid), Opnd::I32(5)));
    let w = b.let_(Op::ReadFirstLane(Opnd::Val(w5)));
    let lead = b.bind_cond(ev(w).eq(0));
    b.begin_if(Opnd::Val(lead));
    if wm24 {
        b.set_reg_imm(1, 24, 1, 1);   // HW_REG_WAVE_MODE (id 1), bit 24
    }
    b.tensor_load_to_lds(Opnd::Val(g0), Opnd::Val(g1), None, amdgpu_dsl::TdmCpol { th, scope, nv: false });
    b.end_if();
    b.wait_tensor(0);
    b.barrier();
    b.cluster_barrier();
    if delay > 0 {
        // a delay of about `delay` workgroup barriers before the copy: separates "the peer's slice arrives late" from "never"
        let v = b.begin_loop(&[(DType::I32, Opnd::I32(0))]);
        b.barrier();
        let nx = b.add_i32(v[0], Opnd::I32(1));
        b.set_var(v[0], nx);
        let c = b.cmp(amdgpu_dsl::CmpPred::Ge, amdgpu_dsl::CmpTy::I32, nx, Opnd::I32(delay as i32));
        b.break_if(c);
        b.end_loop();
    }
    let pbase = b.let_(Op::ShlI32(Opnd::Val(pos), Opnd::I32(12)));
    for k in 0..16i32 {
        let a = b.let_(Op::AddI32(Opnd::Val(tid), Opnd::I32(64 * k)));
        let la = b.let_(Op::ShlI32(Opnd::Val(a), Opnd::I32(2)));
        let x = b.load_lds(la, MemTy::B32);
        let go = b.let_(Op::AddI32(Opnd::Val(pbase), Opnd::Val(la)));
        let q = b.let_(Op::PtrAdd { base: Opnd::Val(po), byte_off: Opnd::Val(go) });
        b.store_global(q, 0, x, MemTy::B32, false);
    }
    let mut f = b.finish();
    f.kd.push(("cluster_dims".into(), 2));
    f
}

/// Multicast landing-place scan (cluster of 2): both workgroups fill 64 KiB of LDS with a marker, join the cluster barrier, wave 0 of each loads its 2048-byte slice of `src` with mask 0b11 at LDS byte
/// 2048 x position, then own wait, workgroup barrier, cluster barrier, and every work-item dumps the whole 64 KiB to `out[position]`. The host looks for the slices' dwords everywhere in both dumps, to
/// find where a multicast lands (if anywhere). Kernargs: src @0 (4096 bytes), out @8 (131072 bytes). 64 work-items.
pub fn probe_g1250_mcast_scan(name: &str, mask: u16) -> Function {
    use amdgpu_dsl::ev;
    let mut b = FnBuilder::new(name, 64);
    b.arg("src", DType::Ptr, 0, 8);
    b.arg("out", DType::Ptr, 8, 8);
    b.arg_tensor("src", Ext::c(4096));
    b.arg_tensor("out", Ext::c(131072));
    b.lds(65536);
    let ps = b.let_(Op::KernargPtr { offset: 0 });
    let po = b.let_(Op::KernargPtr { offset: 8 });
    let t6 = b.let_(Op::ReadTtmp { idx: 6 });
    let pos = b.let_(Op::AndI32(Opnd::Val(t6), Opnd::I32(15)));
    b.assume_trusted(pos, Ext::c(0), Ext::c(1), "cluster position x < the cluster's 2 workgroups (TTMP6[3:0])");
    let tid = b.let_(Op::WorkitemId);
    for k in 0..256i32 {
        let a = b.let_(Op::AddI32(Opnd::Val(tid), Opnd::I32(64 * k)));
        let la = b.let_(Op::ShlI32(Opnd::Val(a), Opnd::I32(2)));
        let v = b.let_(Op::XorI32(Opnd::I32(0x7EED_0000u32 as i32), Opnd::Val(la)));
        b.store_lds_b32(la, v);
    }
    b.wait_lds(0);
    b.barrier();
    b.cluster_barrier();
    let off = b.let_(Op::ShlI32(Opnd::Val(pos), Opnd::I32(11)));
    let tile = amdgpu_dsl::TensorTile { data_size: 4, tensor_dim: [Opnd::I32(512), Opnd::I32(1)], stride0: Opnd::I32(512), tile: [512, 1], pad: None, wg_mask: mask };
    let (g0, g1) = b.tensor_desc_2d(&tile, Opnd::Val(ps), Opnd::Val(off), Opnd::Val(off));
    let w5 = b.let_(Op::LshrI32(Opnd::Val(tid), Opnd::I32(5)));
    let w = b.let_(Op::ReadFirstLane(Opnd::Val(w5)));
    let lead = b.bind_cond(ev(w).eq(0));
    b.begin_if(Opnd::Val(lead));
    b.tensor_load_to_lds(Opnd::Val(g0), Opnd::Val(g1), None, amdgpu_dsl::TdmCpol::default());
    b.end_if();
    b.wait_tensor(0);
    b.barrier();
    b.cluster_barrier();
    let pbase = b.let_(Op::ShlI32(Opnd::Val(pos), Opnd::I32(16)));
    for k in 0..256i32 {
        let a = b.let_(Op::AddI32(Opnd::Val(tid), Opnd::I32(64 * k)));
        let la = b.let_(Op::ShlI32(Opnd::Val(a), Opnd::I32(2)));
        let x = b.load_lds(la, MemTy::B32);
        let go = b.let_(Op::AddI32(Opnd::Val(pbase), Opnd::Val(la)));
        let q = b.let_(Op::PtrAdd { base: Opnd::Val(po), byte_off: Opnd::Val(go) });
        b.store_global(q, 0, x, MemTy::B32, false);
    }
    let mut f = b.finish();
    f.kd.push(("cluster_dims".into(), 2));
    f
}

/// Evidence about per-wave TDM ordering (a store then a load into the same LDS bytes, no wait; MI450 node 2026-11-23: NOT ordered under load, see tools/mi450/tdm_sl_probe.sh): each of the 4 waves of a workgroup loads its 4 KiB tile of `a` into its own
/// LDS slice, waits, stores the slice to `dst` with a tensor store and IMMEDIATELY loads its tile of `b` into the same slice (no wait between the
/// store and the load: only an ordering between a wave's tensor store and its later load would keep the store reading `a`'s data), then waits; `REPS` times. The host checks
/// that every stored block holds `a`'s tile (a block holding `b`'s data = the load overwrote the slice before the store read it).
/// Kernargs: a @0 (16 KiB), b @8 (16 KiB), dst @16 (grid x 4 waves x REPS x 4 KiB). 128 work-items.
pub const TDM_SL_REPS: u32 = 8;
pub fn probe_g1250_tdm_store_then_load() -> Function {
    let reps = TDM_SL_REPS as i64;
    let mut b = FnBuilder::new("probe_g1250_tdm_store_then_load", 128);
    b.arg("a", DType::Ptr, 0, 8);
    b.arg("b", DType::Ptr, 8, 8);
    b.arg("dst", DType::Ptr, 16, 8);
    b.arg_tensor("a", Ext::c(4 * 4096));
    b.arg_tensor("b", Ext::c(4 * 4096));
    b.arg_tensor("dst", Ext::grid_x() * Ext::c(4 * reps * 4096));
    b.lds(4 * 4096);
    let pa = b.let_(Op::KernargPtr { offset: 0 });
    let pb = b.let_(Op::KernargPtr { offset: 8 });
    let pd = b.let_(Op::KernargPtr { offset: 16 });
    let tid = b.let_(Op::WorkitemId);
    let w5 = b.let_(Op::LshrI32(Opnd::Val(tid), Opnd::I32(5)));
    let w = b.let_(Op::ReadFirstLane(Opnd::Val(w5)));
    let wg = b.let_(Op::WorkgroupIdX);
    let lds = b.let_(Op::ShlI32(Opnd::Val(w), Opnd::I32(12)));
    // the wave's block index (wg x 4 + w) x REPS
    let wg4 = b.let_(Op::ShlI32(Opnd::Val(wg), Opnd::I32(2)));
    let blk = b.let_(Op::AddI32(Opnd::Val(wg4), Opnd::Val(w)));
    let blk_r = b.let_(Op::MulI32(Opnd::Val(blk), Opnd::I32(reps as i32)));
    let tile = amdgpu_dsl::TensorTile { data_size: 4, tensor_dim: [Opnd::I32(64), Opnd::I32(16)], stride0: Opnd::I32(64), tile: [64, 16], pad: None, wg_mask: 0 };
    for r in 0..reps as i32 {
        let (ga0, ga1) = b.tensor_desc_2d(&tile, Opnd::Val(pa), Opnd::Val(lds), Opnd::Val(lds));
        b.tensor_load_to_lds(Opnd::Val(ga0), Opnd::Val(ga1), None, amdgpu_dsl::TdmCpol::default());
        b.wait_tensor(0);
        let bi = b.let_(Op::AddI32(Opnd::Val(blk_r), Opnd::I32(r)));
        let doff = b.let_(Op::ShlI32(Opnd::Val(bi), Opnd::I32(12)));
        let (gd0, gd1) = b.tensor_desc_2d(&tile, Opnd::Val(pd), Opnd::Val(doff), Opnd::Val(lds));
        b.tensor_store_from_lds(Opnd::Val(gd0), Opnd::Val(gd1), None, amdgpu_dsl::TdmCpol::default());
        // no wait: the load into the same slice right behind the store
        let (gb0, gb1) = b.tensor_desc_2d(&tile, Opnd::Val(pb), Opnd::Val(lds), Opnd::Val(lds));
        b.tensor_load_to_lds(Opnd::Val(gb0), Opnd::Val(gb1), None, amdgpu_dsl::TdmCpol::default());
        b.wait_tensor(0);
    }
    b.finish()
}
/// The LDS-top probe (does a tensor operation touching the top of the 320 KiB LDS work?; the `_vchunkd` hang): ONE workgroup of 4 waves, LDS
/// allocation = 327,680 bytes (the maximum), a 4 KiB region `[end - 4096, end)` = 16 rows x 256 bytes (data size 1, tile = tensor = 256 x 16, the
/// `_vchunkd` epilogue store's shape). Variants:
///  * c0 / c1 / c2: a tensor LOAD of `src` into the region ending 4 KiB / 1 KiB / 0 bytes below 327,680, then every lane reads its 8 words back
///    (`ds_load_b32`) and writes them to `dst`;
///  * c3: every lane writes its 8 words of `src` into the region ending at 327,680 (`ds_store_b32`), then wave 0 tensor-STORES the region to `dst`.
/// The host checks dst == src bit-exactly. Kernargs: src @0 (4 KiB), dst @8 (4 KiB). Verified on gfx1250 hardware (c0..c3 all pass 21/21 launches).
pub fn probe_g1250_ldstop(variant: u32) -> Function {
    const TOP: i32 = 327_680;
    let end = match variant { 0 => TOP - 4096, 1 => TOP - 1024, _ => TOP };
    let start = end - 4096;
    let mut b = FnBuilder::new(&format!("probe_g1250_ldstop_c{variant}"), 128);
    b.arg("src", DType::Ptr, 0, 8);
    b.arg("dst", DType::Ptr, 8, 8);
    b.arg_tensor("src", Ext::c(4096));
    b.arg_tensor("dst", Ext::c(4096));
    b.lds(TOP as u32);
    let ps = b.let_(Op::KernargPtr { offset: 0 });
    let pd = b.let_(Op::KernargPtr { offset: 8 });
    let tid = b.let_(Op::WorkitemId);
    let w5 = b.let_(Op::LshrI32(Opnd::Val(tid), Opnd::I32(5)));
    let w = b.let_(Op::ReadFirstLane(Opnd::Val(w5)));
    let tile = amdgpu_dsl::TensorTile { data_size: 1, tensor_dim: [Opnd::I32(256), Opnd::I32(16)], stride0: Opnd::I32(256), tile: [256, 16], pad: None, wg_mask: 0 };
    // lane word k (0..8): byte 4 (tid + 128 k) of the region
    let lb = b.let_(Op::ShlI32(Opnd::Val(tid), Opnd::I32(2)));
    let is_w0 = b.cmp(amdgpu_dsl::CmpPred::Eq, amdgpu_dsl::CmpTy::I32, Opnd::Val(w), Opnd::I32(0));
    if variant <= 2 {
        b.begin_if(Opnd::Val(is_w0));
        let (g0, g1) = b.tensor_desc_2d(&tile, Opnd::Val(ps), Opnd::I32(0), Opnd::I32(start));
        b.tensor_load_to_lds(Opnd::Val(g0), Opnd::Val(g1), None, amdgpu_dsl::TdmCpol::default());
        b.wait_tensor(0);
        b.end_if();
        b.barrier();
        for k in 0..8i32 {
            let a = b.let_(Op::AddI32(Opnd::Val(lb), Opnd::I32(start + 512 * k)));
            let x = b.load_lds(Opnd::Val(a), MemTy::B32);
            let go = b.let_(Op::AddI32(Opnd::Val(lb), Opnd::I32(512 * k)));
            let q = b.let_(Op::PtrAdd { base: Opnd::Val(pd), byte_off: Opnd::Val(go) });
            b.store_global(q, 0, x, MemTy::B32, false);
        }
        b.wait_lds(0);
    } else {
        for k in 0..8i32 {
            let go = b.let_(Op::AddI32(Opnd::Val(lb), Opnd::I32(512 * k)));
            let q = b.let_(Op::PtrAdd { base: Opnd::Val(ps), byte_off: Opnd::Val(go) });
            let x = b.load_global(q, 0, MemTy::B32);
            let a = b.let_(Op::AddI32(Opnd::Val(lb), Opnd::I32(start + 512 * k)));
            b.store_lds(Opnd::Val(a), x, MemTy::B32, false);
        }
        b.wait_lds(0);
        b.barrier();
        b.begin_if(Opnd::Val(is_w0));
        let (g0, g1) = b.tensor_desc_2d(&tile, Opnd::Val(pd), Opnd::I32(0), Opnd::I32(start));
        b.tensor_store_from_lds(Opnd::Val(g0), Opnd::Val(g1), None, amdgpu_dsl::TdmCpol::default());
        b.wait_tensor(0);
        b.end_if();
        b.barrier();
    }
    b.finish()
}

// ---- gfx1250 block-scale converts, new WMMA atoms, transposing loads, permutes, cache hints, f32 atomics, clauses, wave32 reductions ----

/// `base + tid * bytes` (a per-lane pointer into a kernarg buffer).
fn lane_ptr(b: &mut FnBuilder, kernarg: u32, tid: ValueId, bytes: i32) -> ValueId {
    let p = b.let_(Op::KernargPtr { offset: kernarg });
    let off = b.let_(Op::MulI32(Opnd::Val(tid), Opnd::I32(bytes)));
    b.let_(Op::PtrAdd { base: Opnd::Val(p), byte_off: Opnd::Val(off) })
}

/// The block-scale converts of eight values (`v_cvt_scalef32_pk8_{fp4_f32, fp4_bf16, fp8_f32, fp8_bf16}`): lane l converts its eight f32
/// `src[8 l ..]` (and the same values packed to bf16) with the f32 factor `scale` (a kernarg); `out0[l]` = the FP4 dword of the f32 form,
/// `out1[l]` that of the bf16 form, `out2[2 l ..]` / `out3[2 l ..]` the FP8 pair of dwords. Kernargs: src @0, out0..out3 @8..@32, scale @40.
pub fn probe_g1250_cvt_pk8() -> Function {
    let mut b = FnBuilder::new("probe_g1250_cvt_pk8", 32);
    b.arg("src", DType::Ptr, 0, 8);
    for (k, n) in ["out0", "out1", "out2", "out3"].iter().enumerate() {
        b.arg(n, DType::Ptr, 8 + 8 * k as u32, 8);
    }
    b.arg("scale", DType::F32, 40, 4);
    b.arg_tensor("src", Ext::c(32 * 32));
    b.arg_tensor("out0", Ext::c(32 * 4));
    b.arg_tensor("out1", Ext::c(32 * 4));
    b.arg_tensor("out2", Ext::c(32 * 8));
    b.arg_tensor("out3", Ext::c(32 * 8));
    let tid = b.let_(Op::WorkitemId);
    let ps = lane_ptr(&mut b, 0, tid, 32);
    let scale = b.let_(Op::KernargF32 { offset: 40 });
    let lo = b.load_global(ps, 0, MemTy::B128);
    let hi = b.load_global(ps, 16, MemTy::B128);
    let mut xs = Vec::new();
    for f in [lo, hi] {
        for i in 0..4u8 {
            let d = b.frag_slice(Opnd::Val(f), i, 1);
            xs.push(b.bitcast_f32(d));
        }
    }
    let packs: Vec<ValueId> = xs.chunks(2).map(|p| b.cvt_pk_bf16_f32(p[0], p[1])).collect();
    let r0 = b.cvt_scale_pk8_fp4_f32(&xs, scale);
    let r1 = b.cvt_scale_pk8_fp4_bf16(&packs, scale);
    let r2 = b.cvt_scale_pk8_fp8_f32(&xs, scale);
    let r3 = b.cvt_scale_pk8_fp8_bf16(&packs, scale);
    let q0 = lane_ptr(&mut b, 8, tid, 4);
    let q1 = lane_ptr(&mut b, 16, tid, 4);
    let q2 = lane_ptr(&mut b, 24, tid, 8);
    let q3 = lane_ptr(&mut b, 32, tid, 8);
    b.store_global(q0, 0, r0, MemTy::B32, false);
    b.store_global(q1, 0, r1, MemTy::B32, false);
    b.store_global(q2, 0, r2, MemTy::B64, false);
    b.store_global(q3, 0, r3, MemTy::B64, false);
    b.finish()
}

/// `v_wmma_f32_16x16x32_bf16` with an accumulator (operands per lane as `probe_g1250_wmma_fp8`).
pub fn probe_g1250_wmma_bf16() -> Function {
    probe_g1250_wmma_with("probe_g1250_wmma_bf16", amdgpu_dsl::WmmaKind::Bf16_16x16x32, true)
}

/// `v_wmma_scale_f32_16x16x128_f8f6f4`, FP8 x FP8, with an accumulator.
pub fn probe_g1250_wmma_scale_f8f8() -> Function {
    probe_g1250_wmma_with("probe_g1250_wmma_scale_f8f8", amdgpu_dsl::WmmaKind::ScaleF8F8_16x16x128, true)
}

/// `v_wmma_scale_f32_16x16x128_f8f6f4`, FP8 A x FP4 B (`matrix_b_fmt:MATRIX_FMT_FP4`), zero accumulator.
pub fn probe_g1250_wmma_scale_f8f4() -> Function {
    probe_g1250_wmma_with("probe_g1250_wmma_scale_f8f4", amdgpu_dsl::WmmaKind::ScaleF8F4_16x16x128, false)
}

/// `v_wmma_scale_f32_16x16x128_f8f6f4`, FP4 x FP4 (`matrix_a_fmt` / `matrix_b_fmt` FP4), with an accumulator.
pub fn probe_g1250_wmma_scale_f4f4() -> Function {
    probe_g1250_wmma_with("probe_g1250_wmma_scale_f4f4", amdgpu_dsl::WmmaKind::ScaleF4F4_16x16x128, true)
}

/// The lane permutes through the LDS crossbar on a wave32: `out0[l] = in[(l + 1) % 32]` (`ds_bpermute_b32`: lane l reads lane l + 1) and
/// `out1[(l + 1) % 32] = in[l]` (`ds_permute_b32`: lane l writes lane l + 1). Kernargs: in @0, out0 @8, out1 @16.
pub fn probe_g1250_bpermute() -> Function {
    let mut b = FnBuilder::new("probe_g1250_bpermute", 32);
    b.arg("src", DType::Ptr, 0, 8);
    b.arg("out0", DType::Ptr, 8, 8);
    b.arg("out1", DType::Ptr, 16, 8);
    b.arg_tensor("src", Ext::c(32 * 4));
    b.arg_tensor("out0", Ext::c(32 * 4));
    b.arg_tensor("out1", Ext::c(32 * 4));
    let tid = b.let_(Op::WorkitemId);
    let ps = lane_ptr(&mut b, 0, tid, 4);
    let x = b.load_global(ps, 0, MemTy::B32);
    let next = b.add_i32(tid, Opnd::I32(1));
    let next = b.let_(Op::AndI32(Opnd::Val(next), Opnd::I32(31)));
    let addr = b.let_(Op::ShlI32(Opnd::Val(next), Opnd::I32(2)));
    let r0 = b.bpermute(addr, x);
    let r1 = b.permute(addr, x);
    let q0 = lane_ptr(&mut b, 8, tid, 4);
    let q1 = lane_ptr(&mut b, 16, tid, 4);
    b.store_global(q0, 0, r0, MemTy::B32, false);
    b.store_global(q1, 0, r1, MemTy::B32, false);
    b.finish()
}

/// `global_load_tr16_b128` against `ds_load_tr16_b128` on the same 16 x 32-byte tile: lane l addresses row l % 16, half l / 16 (16 bytes at
/// 32 (l % 16) + 16 (l / 16)) of `src` through the transposing global load and through LDS (the tile copied there first); out[4 l ..] = the
/// global result, out[128 + 4 l ..] = the LDS one. Kernargs: src @0, out @8.
pub fn probe_g1250_gtr16() -> Function {
    let mut b = FnBuilder::new("probe_g1250_gtr16", 32);
    b.arg("src", DType::Ptr, 0, 8);
    b.arg("out", DType::Ptr, 8, 8);
    b.arg_tensor("src", Ext::c(512));
    b.arg_tensor("out", Ext::c(256 * 4));
    b.lds(512);
    let ps = b.let_(Op::KernargPtr { offset: 0 });
    let po = b.let_(Op::KernargPtr { offset: 8 });
    let tid = b.let_(Op::WorkitemId);
    // the tile into LDS: lane l copies bytes 16 l .. 16 l + 15
    let o16 = b.let_(Op::ShlI32(Opnd::Val(tid), Opnd::I32(4)));
    let q16 = b.let_(Op::PtrAdd { base: Opnd::Val(ps), byte_off: Opnd::Val(o16) });
    let v = b.load_global(q16, 0, MemTy::B128);
    b.store_lds(o16, v, MemTy::B128, false);
    b.wait_lds(0);
    b.barrier();
    let row = b.let_(Op::AndI32(Opnd::Val(tid), Opnd::I32(15)));
    let half = b.let_(Op::LshrI32(Opnd::Val(tid), Opnd::I32(4)));
    let ra = b.let_(Op::ShlI32(Opnd::Val(row), Opnd::I32(5)));
    let ha = b.let_(Op::ShlI32(Opnd::Val(half), Opnd::I32(4)));
    let addr = b.add_i32(ra, ha);
    let qg = b.let_(Op::PtrAdd { base: Opnd::Val(ps), byte_off: Opnd::Val(addr) });
    let g = b.load_global(qg, 0, MemTy::Tr16B128);
    let l = b.load_lds_tr16_b128(addr);
    for (k, x) in [(0u32, g), (512u32, l)] {
        let q = b.let_(Op::PtrAdd { base: Opnd::Val(po), byte_off: Opnd::Val(o16) });
        b.store_global(q, k, x, MemTy::B128, false);
    }
    b.finish()
}

/// `global_load_tr4_b64` against `ds_load_tr4_b64` on the same 16 x 16-byte tile (as `probe_g1250_gtr8`): every lane l addresses row l % 16,
/// half l / 16 (8 bytes at 16 (l % 16) + 8 (l / 16)) of `src`; out[2 l ..] = the global result, out[64 + 2 l ..] = the LDS one. Kernargs: src @0, out @8.
pub fn probe_g1250_gtr4() -> Function {
    let mut b = FnBuilder::new("probe_g1250_gtr4", 32);
    b.arg("src", DType::Ptr, 0, 8);
    b.arg("out", DType::Ptr, 8, 8);
    b.arg_tensor("src", Ext::c(256));
    b.arg_tensor("out", Ext::c(128 * 4));
    b.lds(256);
    let ps = b.let_(Op::KernargPtr { offset: 0 });
    let po = b.let_(Op::KernargPtr { offset: 8 });
    let tid = b.let_(Op::WorkitemId);
    let o8 = b.let_(Op::ShlI32(Opnd::Val(tid), Opnd::I32(3)));
    let q8 = b.let_(Op::PtrAdd { base: Opnd::Val(ps), byte_off: Opnd::Val(o8) });
    let v = b.load_global(q8, 0, MemTy::B64);
    b.store_lds(o8, v, MemTy::B64, false);
    b.wait_lds(0);
    b.barrier();
    let row = b.let_(Op::AndI32(Opnd::Val(tid), Opnd::I32(15)));
    let half = b.let_(Op::LshrI32(Opnd::Val(tid), Opnd::I32(4)));
    let ra = b.let_(Op::ShlI32(Opnd::Val(row), Opnd::I32(4)));
    let ha = b.let_(Op::ShlI32(Opnd::Val(half), Opnd::I32(3)));
    let addr = b.add_i32(ra, ha);
    let qg = b.let_(Op::PtrAdd { base: Opnd::Val(ps), byte_off: Opnd::Val(addr) });
    let g = b.load_global(qg, 0, MemTy::Tr4B64);
    let l = b.load_lds_tr4_b64(addr);
    for (k, x) in [(0u32, g), (256u32, l)] {
        let q = b.let_(Op::PtrAdd { base: Opnd::Val(po), byte_off: Opnd::Val(o8) });
        b.store_global(q, k, x, MemTy::B64, false);
    }
    b.finish()
}

/// The asynchronous LDS -> global copy (`global_store_async_from_lds_b128`): each lane writes a 16-byte value to LDS, copies it from LDS to
/// `out[4 l ..]` asynchronously and waits for the async counter. 32 work-items. Kernargs: src @0, out @8.
pub fn probe_g1250_store_async() -> Function {
    let mut b = FnBuilder::new("probe_g1250_store_async", 32);
    b.arg("src", DType::Ptr, 0, 8);
    b.arg("out", DType::Ptr, 8, 8);
    b.arg_tensor("src", Ext::c(32 * 16));
    b.arg_tensor("out", Ext::c(32 * 16));
    b.lds(512);
    let tid = b.let_(Op::WorkitemId);
    let o16 = b.let_(Op::ShlI32(Opnd::Val(tid), Opnd::I32(4)));
    let ps = lane_ptr(&mut b, 0, tid, 16);
    let v = b.load_global(ps, 0, MemTy::B128);
    b.store_lds(o16, v, MemTy::B128, false);
    b.wait_lds(0);
    b.barrier();
    let po = lane_ptr(&mut b, 8, tid, 16);
    b.store_async_lds_b128(o16, po, 0);
    b.wait_counter(amdgpu_dsl::WaitCtr::Async, 0);
    b.finish()
}

/// Cache hints: `out[i] = a[i] + b[i]` with a non-temporal load of `a`, a non-temporal device-scope load of `b` and a non-temporal store.
/// 256 work-items. Kernargs: a @0, b @8, out @16.
pub fn probe_g1250_nt() -> Function {
    use amdgpu_dsl::CachePolicy;
    let mut b = FnBuilder::new("probe_g1250_nt", 256);
    b.arg("a", DType::Ptr, 0, 8);
    b.arg("b", DType::Ptr, 8, 8);
    b.arg("out", DType::Ptr, 16, 8);
    for n in ["a", "b", "out"] {
        b.arg_tensor(n, Ext::c(256 * 4));
    }
    let tid = b.let_(Op::WorkitemId);
    let qa = lane_ptr(&mut b, 0, tid, 4);
    let qb = lane_ptr(&mut b, 8, tid, 4);
    let qo = lane_ptr(&mut b, 16, tid, 4);
    let x = b.load_global_c(qa, 0, MemTy::B32, CachePolicy::NT);
    let y = b.load_global_c(qb, 0, MemTy::B32, CachePolicy { sc0: false, sc1: true, nt: true });
    let xf = b.bitcast_f32(x);
    let yf = b.bitcast_f32(y);
    let s = b.add_f32(xf, yf);
    b.store_global_c(qo, 0, s, MemTy::B32, false, CachePolicy::NT);
    b.finish()
}

/// The f32 global atomics without return: every lane adds 1.0 to `out[0]` (`global_atomic_add_f32`) and the bf16 pair (1.0, 1.0) to
/// `out[1]` (`global_atomic_pk_add_bf16`); 32 work-items, `out` zeroed by the host: 32.0 and the pair (32.0, 32.0). Kernargs: out @0.
pub fn probe_g1250_atomics_f32() -> Function {
    use amdgpu_dsl::AtomicOp;
    let mut b = FnBuilder::new("probe_g1250_atomics_f32", 32);
    b.arg("out", DType::Ptr, 0, 8);
    b.arg_tensor("out", Ext::c(8));
    let po = b.let_(Op::KernargPtr { offset: 0 });
    let one = b.c_f32(1.0);
    let pair = b.c_i32(0x3f80_3f80);
    let _ = b.atomic_global(AtomicOp::AddF32, po, 0, one, false);
    let _ = b.atomic_global(AtomicOp::PkAddBf16, po, 4, pair, false);
    b.finish()
}

/// Opt-in `s_clause` formation (kd `clause`): eight independent global loads and four LDS loads of a lane, back to back, summed into
/// `out[l]`. 32 work-items. Kernargs: src @0, out @8.
pub fn probe_g1250_clause() -> Function {
    let mut b = FnBuilder::new("probe_g1250_clause", 32);
    b.arg("src", DType::Ptr, 0, 8);
    b.arg("out", DType::Ptr, 8, 8);
    b.arg_tensor("src", Ext::c(32 * 32));
    b.arg_tensor("out", Ext::c(32 * 4));
    b.lds(32 * 16);
    let tid = b.let_(Op::WorkitemId);
    let ps = lane_ptr(&mut b, 0, tid, 32);
    let a16 = b.let_(Op::ShlI32(Opnd::Val(tid), Opnd::I32(4)));
    for k in 0..4i32 {
        let v = b.add_i32(tid, Opnd::I32(k));
        let a = b.add_i32(a16, Opnd::I32(4 * k));
        b.store_lds(a, v, MemTy::B32, false);
    }
    b.wait_lds(0);
    b.barrier();
    let loads: Vec<ValueId> = (0..8u32).map(|k| b.load_global(ps, 4 * k, MemTy::B32)).collect();
    let lds: Vec<ValueId> = (0..4i32)
        .map(|k| {
            let a = b.add_i32(a16, Opnd::I32(4 * k));
            b.load_lds(a, MemTy::B32)
        })
        .collect();
    let mut acc = b.c_i32(0);
    for v in loads.into_iter().chain(lds) {
        acc = b.add_i32(acc, v);
    }
    let po = lane_ptr(&mut b, 8, tid, 4);
    b.store_global(po, 0, acc, MemTy::B32, false);
    let mut f = b.finish();
    f.kd.push(("clause".into(), 1));
    f
}

/// Wave32 cross-lane reductions (`Lane::new_w(32)`, `group_allreduce_w`): `out[k * 32 + l]` = the sum of `in` over the aligned group of `2^(k+1)`
/// lanes containing lane l (k = 0..4: groups of 2, 4, 8, 16 and 32 lanes), `out[160 + l]` = the maximum over the whole wave
/// (`wave_allreduce_w`). 32 work-items. Kernargs: in @0, out @8.
pub fn probe_g1250_wave32_reduce() -> Function {
    use amdgpu_dsl::DppAluOp;
    use amdgpu_tile::lane::Lane;
    use amdgpu_tile::tileop::{group_allreduce_w, wave_allreduce_w};
    let mut b = FnBuilder::new("probe_g1250_wave32_reduce", 32);
    b.arg("src", DType::Ptr, 0, 8);
    b.arg("out", DType::Ptr, 8, 8);
    b.arg_tensor("src", Ext::c(32 * 4));
    b.arg_tensor("out", Ext::c(6 * 32 * 4));
    let lane = Lane::new_w(&mut b, 32);
    let ps = lane_ptr(&mut b, 0, lane.tid, 4);
    let x = b.load_global(ps, 0, MemTy::B32);
    let xf = b.bitcast_f32(x);
    let po = lane_ptr(&mut b, 8, lane.tid, 4);
    for (k, l) in [2u32, 4, 8, 16, 32].iter().enumerate() {
        let r = group_allreduce_w(&mut b, 32, *l, DppAluOp::AddF32, xf);
        b.store_global(po, 128 * k as u32, r, MemTy::B32, false);
    }
    let m = wave_allreduce_w(&mut b, 32, DppAluOp::MaxF32, xf);
    b.store_global(po, 640, m, MemTy::B32, false);
    b.finish()
}

/// One composed MX 1x32 quantization (`amdgpu_tile::mx`): lane l holds eight consecutive f32 of its row (four lanes per 32-element block),
/// the block amax is all-reduced over the four lanes, its E8M0 scale derived in `mode` for `dtype`, and the eight values converted with
/// the block-scale convert. `q[l]` = the FP4 dword (FP4) or `q[2 l ..]` the FP8 pair, `e[l]` = the block's E8M0 byte (as a dword).
/// 32 work-items. Kernargs: src @0, q @8, e @16.
pub fn probe_g1250_mx_quant(name: &str, dtype: amdgpu_tile::mx::MxDtype, mode: amdgpu_tile::mx::MxRoundMode) -> Function {
    use amdgpu_tile::mx::{block32_e8m0, MxDtype};
    let mut b = FnBuilder::new(name, 32);
    let qbytes = if dtype == MxDtype::Fp4E2m1 { 4 } else { 8 };
    b.arg("src", DType::Ptr, 0, 8);
    b.arg("q", DType::Ptr, 8, 8);
    b.arg("e", DType::Ptr, 16, 8);
    b.arg_tensor("src", Ext::c(32 * 32));
    b.arg_tensor("q", Ext::c(32 * qbytes as i64));
    b.arg_tensor("e", Ext::c(32 * 4));
    let tid = b.let_(Op::WorkitemId);
    let ps = lane_ptr(&mut b, 0, tid, 32);
    let lo = b.load_global(ps, 0, MemTy::B128);
    let hi = b.load_global(ps, 16, MemTy::B128);
    let mut xs = Vec::new();
    for f in [lo, hi] {
        for i in 0..4u8 {
            let d = b.frag_slice(Opnd::Val(f), i, 1);
            xs.push(b.bitcast_f32(d));
        }
    }
    let (fwd, e8m0) = block32_e8m0(&mut b, &xs, dtype, mode);
    // `v_cvt_scalef32_*` divides its source by the forward scale `2^(max(e, 1) - 127)` internally (matching `rows/mxquant.rs:64`).
    let q = if dtype == MxDtype::Fp4E2m1 { b.cvt_scale_pk8_fp4_f32(&xs, fwd) } else { b.cvt_scale_pk8_fp8_f32(&xs, fwd) };
    let pq = lane_ptr(&mut b, 8, tid, qbytes);
    b.store_global(pq, 0, q, if dtype == MxDtype::Fp4E2m1 { MemTy::B32 } else { MemTy::B64 }, false);
    let pe = lane_ptr(&mut b, 16, tid, 4);
    b.store_global(pe, 0, e8m0, MemTy::B32, false);
    b.finish()
}

/// Two non-matrix stages woven by the back-end Weaver (`bweave`): a load stage (four independent 16-byte global loads per lane, summed) as the
/// skeleton and an independent VALU stage (a chain of multiply-adds on the lane id) as its filler, in one Free phase with an interleave hint.
/// There is no matrix op to anchor on: the fillers go behind the loads. `weave`: false leaves the stages in program order (the A / B reference).
/// `out[l]` = the load stage's sum (low dwords), `out[32 + l]` = the VALU stage's result. 32 work-items. Kernargs: src @0, out @8, k @16.
pub fn probe_g1250_bweave_nonmatrix_with(name: &str, weave: bool) -> Function {
    use amdgpu_dsl::units::Units;
    use amdgpu_stage::weave::Weaver;
    let mut b = FnBuilder::new(name, 32);
    b.arg("src", DType::Ptr, 0, 8);
    b.arg("out", DType::Ptr, 8, 8);
    b.arg("k", DType::F32, 16, 4);
    b.arg_tensor("src", Ext::c(32 * 64));
    b.arg_tensor("out", Ext::c(64 * 4));
    let tid = b.let_(Op::WorkitemId);
    let ps = lane_ptr(&mut b, 0, tid, 64);
    let kk = b.let_(Op::KernargF32 { offset: 16 });
    let tf = b.un(amdgpu_dsl::UnOp::CvtF32I32, tid);
    let mut u = Units::new();
    let (ld, sum) = u.capture(&mut b, "s.load", |b| {
        let mut acc = b.c_i32(0);
        for k in 0..4u32 {
            let v = b.load_global(ps, 16 * k, MemTy::B128);
            let d = b.frag_slice(Opnd::Val(v), 0, 1);
            acc = b.add_i32(acc, d);
        }
        acc
    });
    let (math, res) = u.capture(&mut b, "v.math", |b| {
        let mut x = tf;
        for _ in 0..8 {
            let m = b.mul_f32(x, kk);
            x = b.add_f32(m, tf);
        }
        x
    });
    let w = Weaver::new(u).plan_label("g1250.nonmatrix");
    let w = if weave { w.seq().free().interleave(ld, vec![math]) } else { w.seq() };
    w.emit(&mut b);
    let po = lane_ptr(&mut b, 8, tid, 4);
    b.store_global(po, 0, sum, MemTy::B32, false);
    b.store_global(po, 128, res, MemTy::B32, false);
    b.finish()
}

/// `probe_g1250_bweave_nonmatrix_with` with the weave on.
pub fn probe_g1250_bweave_nonmatrix() -> Function {
    probe_g1250_bweave_nonmatrix_with("probe_g1250_bweave_nonmatrix", true)
}

/// `probe_g1250_wmma_scale_f8f8` and `probe_g1250_wmma_scale_f4f4` chained (the second reads the first's D as its C) in the relaxed scheduling
/// mode 2: the program owns the `s_wait_alu` dependences, the compiler plans them (a scaled WMMA is a VOP3PX2 pair and counts twice in
/// `va_vdst`; GV-1250-MODE2-WAIT checks the result). Same operand buffers as `probe_g1250_wmma_with`, a = 16 dwords per lane, b = 16, c / d = 8.
pub fn probe_g1250_wmma_scale_mode2() -> Function {
    let mut b = FnBuilder::new("probe_g1250_wmma_scale_mode2", 32);
    let names = ["a", "b", "c", "d", "sa", "sb"];
    for (k, n) in names.iter().enumerate() {
        b.arg(n, DType::Ptr, 8 * k as u32, 8);
    }
    for (n, dw) in [("a", 16), ("b", 16), ("c", 8), ("d", 8), ("sa", 1), ("sb", 1)] {
        b.arg_tensor(n, Ext::c(32 * 4 * dw));
    }
    let lane = b.let_(Op::WorkitemId);
    let ptr = |b: &mut FnBuilder, k: u32, dw: u32| lane_ptr(b, 8 * k, lane, 4 * dw as i32);
    let frag = |b: &mut FnBuilder, k: u32, dw: u32| {
        let q = ptr(b, k, dw);
        let parts: Vec<Opnd> = (0..dw / 4).map(|i| Opnd::Val(b.load_global(q, 16 * i, MemTy::B128))).collect();
        b.let_(Op::FragCat { parts, dwords: dw as u8 })
    };
    let fa = frag(&mut b, 0, 16);
    let fb = frag(&mut b, 1, 16);
    let fc = frag(&mut b, 2, 8);
    let qa = ptr(&mut b, 4, 1);
    let qb = ptr(&mut b, 5, 1);
    let sa = b.load_global(qa, 0, MemTy::B32);
    let sb = b.load_global(qb, 0, MemTy::B32);
    let sc = amdgpu_dsl::WmmaScale { sa: Opnd::Val(sa), sb: Opnd::Val(sb), b_row1: false };
    let d1 = b.wmma_scaled(amdgpu_dsl::WmmaKind::ScaleF8F8_16x16x128, fa, fb, Some(Opnd::Val(fc)), sc);
    // (the second WMMA reads the first's result as its accumulator and the same scales)
    let a4 = b.frag_slice(Opnd::Val(fa), 0, 8);
    let b4 = b.frag_slice(Opnd::Val(fb), 0, 8);
    let d2 = b.wmma_scaled(amdgpu_dsl::WmmaKind::ScaleF4F4_16x16x128, a4, b4, Some(Opnd::Val(d1)), sc);
    let qd = ptr(&mut b, 3, 8);
    for i in 0..2u32 {
        let s = b.let_(Op::FragSlice { frag: Opnd::Val(d2), start: (4 * i) as u8, n: 4 });
        b.store_global(qd, 16 * i, s, MemTy::B128, false);
    }
    let mut f = b.finish();
    f.lower_opts.push("mode2".into());
    f
}
