//! gfx1250 GEMM through the tensor data mover (G3 step 5 of docs/gfx1250-plan.md): C[M][N] (f32) = A[M][K] x B[N][K]^T with fp8 e4m3 operands, `v_wmma_f32_16x16x64_fp8_fp8`.
//!
//! The first form is hand-built and fully unrolled over the K tiles (the structure the stage template will generate): per workgroup a 32 x 32 tile of C
//! (4 waves, 2 x 2, each wave one 16 x 16 block), K tiles of 64 bytes, a 3-slot K ring in LDS. Per K tile, in program order:
//! ```text
//! prologue: issue(0) issue(1)
//! tile t:   wait_tensor(<= the next tile's loads)   (the tile t loads of THIS wave are done; TENSORcnt is in order)
//!           barrier                                  (publishes tile t to every wave; every wave has finished reading the slot of tile t - 1)
//!           issue(t + 2) into the slot of tile t - 1 (ring marker produce / end)
//!           consume(t): the fragments of tile t from its slot (marker consume / end) + the WMMA
//! ```
//! Every wave issues both tile loads (the same addresses): no cross-wave tensor completion is needed, only the barrier. A / B are row-major with K contiguous
//! (B is [N][K]); the lane layout of the fp8 16x16x64 operands is the `A8` rule of docs/target-gfx1250.md section 3.

use amdgpu_codegen::DEFAULT_SCALAR;
use amdgpu_dsl::{DType, Ext, FnBuilder, Function, MemTy, Op, Opnd, TdmCpol, TensorTile, ValueId, WmmaKind};
use amdgpu_stage::gemm::tdm_f4::F4Shape;


/// C tile rows / columns per workgroup, K bytes per tile, ring slots.
pub const BM: i32 = 32;
pub const BN: i32 = 32;
pub const KB: i32 = 64;
pub const SLOTS: usize = 3;
const SLOT_BYTES: i32 = (BM + BN) * KB;
const B_OFF: i32 = BM * KB;

/// The kernel name of the `kt`-tile form.
pub fn gemm_tdm_fp8_name(kt: usize) -> String {
    format!("gemm_g1250_tdm_fp8_k{}", kt as i32 * KB)
}

/// Kernargs: a @0, b @8, c @16 (pointers), k @24 (K elements = bytes per row of A and B), n @28 (columns of C). Grid (N / 32, M / 32), 128 work-items.
pub fn gemm_tdm_fp8(kt: usize) -> Function {
    assert!(kt >= 2, "the 3-slot ring needs two tiles in flight");
    let mut b = FnBuilder::new(&gemm_tdm_fp8_name(kt), 128);
    b.arg("a", DType::Ptr, 0, 8);
    b.arg("b", DType::Ptr, 8, 8);
    b.arg("c", DType::Ptr, 16, 8);
    b.arg("k", DType::I32, 24, 4);
    b.arg("n", DType::I32, 28, 4);
    // the host contract (tensor bounds, docs/gfx1250-hang-rules.md): the grid covers C exactly (M = grid y x BM, N = grid x x BN); A / B hold M x K / N x K fp8 bytes
    b.ka_is(28, Ext::grid_x() * Ext::c(BN as i64));
    let (m_rows, n_cols) = (Ext::grid_y() * Ext::c(BM as i64), Ext::grid_x() * Ext::c(BN as i64));
    b.ka_is(24, Ext::c(kt as i64 * KB as i64));
    b.arg_tensor("a", m_rows.clone() * Ext::c(kt as i64 * KB as i64));
    b.arg_tensor("b", n_cols.clone() * Ext::c(kt as i64 * KB as i64));
    b.arg_tensor("c", m_rows * n_cols * Ext::c(4));
    b.lds((SLOTS as i32 * SLOT_BYTES) as u32);
    b.lds_ring("ring", 0, SLOT_BYTES as i64, SLOTS as u32);
    let pa = b.let_(Op::KernargPtr { offset: 0 });
    let pb = b.let_(Op::KernargPtr { offset: 8 });
    let pc = b.let_(Op::KernargPtr { offset: 16 });
    let kk = b.let_(Op::KernargI32 { offset: 24 });
    let nn = b.let_(Op::KernargI32 { offset: 28 });
    let tid = b.let_(Op::WorkitemId);
    let wgx = b.let_(Op::WorkgroupIdX);
    let wgy = b.let_(Op::WorkgroupIdY);

    // lane roles: wave w = tid / 32 (2 x 2 waves: wm = w / 2 rows of 16, wn = w % 2 columns of 16), lane l: m = l % 16, g = l / 16
    let lane = b.let_(Op::AndI32(Opnd::Val(tid), Opnd::I32(31)));
    let w = b.let_(Op::LshrI32(Opnd::Val(tid), Opnd::I32(5)));
    let wm = b.let_(Op::LshrI32(Opnd::Val(w), Opnd::I32(1)));
    let wn = b.let_(Op::AndI32(Opnd::Val(w), Opnd::I32(1)));
    let m = b.let_(Op::AndI32(Opnd::Val(lane), Opnd::I32(15)));
    let g = b.let_(Op::LshrI32(Opnd::Val(lane), Opnd::I32(4)));

    // global tile origins (bytes): the first row of this workgroup's A rows / B rows
    let row0 = b.mul_i32(wgy, Opnd::I32(BM));
    let col0 = b.mul_i32(wgx, Opnd::I32(BN));
    let a_org = b.mul_i32(row0, kk);
    let b_org = b.mul_i32(col0, kk);

    // LDS fragment bases of this lane: row (16 w? + m) of the tile, K bytes 8 g + 16 j (j = 0..4) of the 64-byte row
    let rowa = b.let_(Op::ShlI32(Opnd::Val(wm), Opnd::I32(4)));
    let rowa = b.add_i32(rowa, m);
    let abase = b.let_(Op::ShlI32(Opnd::Val(rowa), Opnd::I32(6)));
    let g8 = b.let_(Op::ShlI32(Opnd::Val(g), Opnd::I32(3)));
    let abase = b.add_i32(abase, g8);
    let rowb = b.let_(Op::ShlI32(Opnd::Val(wn), Opnd::I32(4)));
    let rowb = b.add_i32(rowb, m);
    let bbase = b.let_(Op::ShlI32(Opnd::Val(rowb), Opnd::I32(6)));
    let bbase = b.add_i32(bbase, g8);
    let bbase = b.add_i32(bbase, Opnd::I32(B_OFF));

    let tile = TensorTile { data_size: 1, tensor_dim: [Opnd::I32(KB), Opnd::I32(BM)], stride0: Opnd::Val(kk), tile: [KB as u16, BM as u16], pad: None, wg_mask: 0 };
    let issue = |b: &mut FnBuilder, t: usize| {
        let slot = (t % SLOTS) as i32;
        let koff = t as i32 * KB;
        let oa = b.add_i32(a_org, Opnd::I32(koff));
        let ob = b.add_i32(b_org, Opnd::I32(koff));
        let (a0, a1) = b.tensor_desc_2d(&tile, Opnd::Val(pa), Opnd::Val(oa), Opnd::I32(slot * SLOT_BYTES));
        let (b0, b1) = b.tensor_desc_2d(&tile, Opnd::Val(pb), Opnd::Val(ob), Opnd::I32(slot * SLOT_BYTES + B_OFF));
        b.tile_produce("ring", Opnd::I32(slot), Opnd::I32((t / SLOTS) as i32));
        b.tensor_load_to_lds(Opnd::Val(a0), Opnd::Val(a1), None, TdmCpol::default());
        b.tensor_load_to_lds(Opnd::Val(b0), Opnd::Val(b1), None, TdmCpol::default());
        b.tile_end();
    };

    issue(&mut b, 0);
    issue(&mut b, 1);
    let mut acc: Option<Opnd> = None;
    for t in 0..kt {
        // this wave's loads of tile t are done once at most the next tile's two loads are outstanding
        b.wait_tensor(if t + 1 < kt { 2 } else { 0 });
        b.barrier();
        if t + 2 < kt {
            issue(&mut b, t + 2);
        }
        let slot = (t % SLOTS) as i32;
        b.tile_consume("ring", Opnd::I32(slot), Opnd::I32((t / SLOTS) as i32));
        let mut pa_parts: Vec<Opnd> = Vec::new();
        let mut pb_parts: Vec<Opnd> = Vec::new();
        for j in 0..4 {
            let aa = b.add_i32(abase, Opnd::I32(slot * SLOT_BYTES + 16 * j));
            pa_parts.push(Opnd::Val(b.load_lds_b64(aa)));
            let ba = b.add_i32(bbase, Opnd::I32(slot * SLOT_BYTES + 16 * j));
            pb_parts.push(Opnd::Val(b.load_lds_b64(ba)));
        }
        b.tile_end();
        let fa = b.frag_cat(&pa_parts);
        let fb = b.frag_cat(&pb_parts);
        let d = b.wmma(WmmaKind::Fp8_16x16x64, fa, fb, acc);
        acc = Some(Opnd::Val(d));
        // every wave has read the slot before the next barrier lets a load overwrite it
        b.wait_lds(0);
    }

    // C: lane -> column n0 + 16 wn + m, rows 16 wm + 8 g + r (r = 0..8)
    let acc = acc.expect("kt >= 2");
    let crow = b.let_(Op::ShlI32(Opnd::Val(wm), Opnd::I32(4)));
    let crow = b.add_i32(crow, row0);
    let crow = b.add_i32(crow, g8);
    let ccol = b.let_(Op::ShlI32(Opnd::Val(wn), Opnd::I32(4)));
    let ccol = b.add_i32(ccol, col0);
    let ccol = b.add_i32(ccol, m);
    let lin = b.mul_i32(crow, nn);
    let lin = b.add_i32(lin, ccol);
    let off0 = b.let_(Op::ShlI32(Opnd::Val(lin), Opnd::I32(2)));
    let row_bytes = b.let_(Op::ShlI32(Opnd::Val(nn), Opnd::I32(2)));
    for r in 0..8 {
        let off = if r == 0 { off0 } else { let rb = b.mul_i32(row_bytes, Opnd::I32(r)); b.add_i32(off0, rb) };
        let q = b.let_(Op::PtrAdd { base: Opnd::Val(pc), byte_off: Opnd::Val(off) });
        let x = b.frag_slice(acc, r as u8, 1);
        b.store_global(q, 0, x, MemTy::B32, false);
    }
    let mut f = b.finish();
    // the tile origins and descriptor addresses are wave-uniform integers: SALU, and the descriptor operands are SGPR tuples
    // `dce`: the unused group 1 of the descriptors built per load is dead code (its constants must not occupy SGPRs)
    f.lower_opts.extend(["dce"].iter().map(|s| s.to_string()).chain(DEFAULT_SCALAR.iter().map(|s| s.to_string())));
    f
}

/// Group 0 of a tensor descriptor (valid, LDS address, the 57-bit global address of `base + byte_off`, type 2): the same words `FnBuilder::tensor_desc_2d` builds, without its group 1.
fn group0(b: &mut FnBuilder, base: ValueId, byte_off: ValueId, lds: i32) -> ValueId {
    let p = b.let_(Op::PtrAdd { base: Opnd::Val(base), byte_off: Opnd::Val(byte_off) });
    let lo = b.let_(Op::PtrLo(Opnd::Val(p)));
    let hi = b.let_(Op::PtrHi(Opnd::Val(p)));
    let hm = b.let_(Op::AndI32(Opnd::Val(hi), Opnd::I32(0x01ff_ffff)));
    let w3 = b.let_(Op::AddI32(Opnd::Val(hm), Opnd::I32(0x8000_0000u32 as i32)));
    b.let_(Op::RsrcCat { words: [Opnd::I32(1), Opnd::I32(lds), Opnd::Val(lo), Opnd::Val(w3)] })
}

/// The kernel name of the stage-template form.
pub const STAGE_NAME: &str = "gemm_g1250_tdm_stage_fp8";

/// The same GEMM written on the stage template (`amdgpu_stage::gemm::tdm::TdmGemmBody` driven by `Pipeline` with `Cadence::OneWindow`): the loop, the 3-slot ring arithmetic, the ring markers
/// and the barrier come from the pipeline driver; the producer part runs at iteration offset 2. Kernargs: a @0, b @8, c @16, k @24 (K bytes), n @28. Any K that is a multiple of 64.
pub fn gemm_tdm_stage_fp8() -> Function {
    use amdgpu_dsl::{ev, I32};
    use amdgpu_stage::gemm::tdm::TdmGemmBody;
    use amdgpu_stage::{Cadence, Pipeline};
    use amdgpu_tile::lane::{Role, Roles};
    use amdgpu_tile::shared::{Layout, LdsPlan};
    let mut b = FnBuilder::new(STAGE_NAME, 128);
    b.arg("a", DType::Ptr, 0, 8);
    b.arg("b", DType::Ptr, 8, 8);
    b.arg("c", DType::Ptr, 16, 8);
    b.arg("k", DType::I32, 24, 4);
    b.arg("n", DType::I32, 28, 4);
    // the host contract (tensor bounds, docs/gfx1250-hang-rules.md): the grid covers C exactly (M = grid y x BM, N = grid x x BN); A / B hold M x K / N x K fp8 bytes
    b.ka_is(28, Ext::grid_x() * Ext::c(BN as i64));
    let (m_rows, n_cols) = (Ext::grid_y() * Ext::c(BM as i64), Ext::grid_x() * Ext::c(BN as i64));
    // K = 64 x K64 (at least two K tiles)
    b.sym_range("K64", 2, 1 << 14);
    b.ka_is(24, Ext::sym("K64") * Ext::c(KB as i64));
    b.arg_tensor("a", m_rows.clone() * Ext::sym("K64") * Ext::c(KB as i64));
    b.arg_tensor("b", n_cols.clone() * Ext::sym("K64") * Ext::c(KB as i64));
    b.arg_tensor("c", m_rows * n_cols * Ext::c(4));
    let mut lds = LdsPlan::new();
    let [ra, rb] = lds.ring_group(SLOTS as u32, [("A", (BM * KB) as i64, Layout::Linear), ("B", (BN * KB) as i64, Layout::Linear)]);
    lds.commit(&mut b);
    let pa = b.let_(Op::KernargPtr { offset: 0 });
    let pb = b.let_(Op::KernargPtr { offset: 8 });
    let pc = b.let_(Op::KernargPtr { offset: 16 });
    let kk = b.let_(Op::KernargI32 { offset: 24 });
    let nn = b.let_(Op::KernargI32 { offset: 28 });
    let tid = b.let_(Op::WorkitemId);
    let wgx = b.let_(Op::WorkgroupIdX);
    let wgy = b.let_(Op::WorkgroupIdY);
    let lane = b.let_(Op::AndI32(Opnd::Val(tid), Opnd::I32(31)));
    let w = b.let_(Op::LshrI32(Opnd::Val(tid), Opnd::I32(5)));
    let wm = b.let_(Op::LshrI32(Opnd::Val(w), Opnd::I32(1)));
    let wn = b.let_(Op::AndI32(Opnd::Val(w), Opnd::I32(1)));
    let m = b.let_(Op::AndI32(Opnd::Val(lane), Opnd::I32(15)));
    let g = b.let_(Op::LshrI32(Opnd::Val(lane), Opnd::I32(4)));
    let row0 = b.mul_i32(wgy, Opnd::I32(BM));
    let col0 = b.mul_i32(wgx, Opnd::I32(BN));
    let a_org = b.mul_i32(row0, kk);
    let b_org = b.mul_i32(col0, kk);
    let g8 = b.let_(Op::ShlI32(Opnd::Val(g), Opnd::I32(3)));
    let rowa = b.let_(Op::ShlI32(Opnd::Val(wm), Opnd::I32(4)));
    let rowa = b.add_i32(rowa, m);
    let abase = b.let_(Op::ShlI32(Opnd::Val(rowa), Opnd::I32(6)));
    let abase = b.add_i32(abase, g8);
    let rowb = b.let_(Op::ShlI32(Opnd::Val(wn), Opnd::I32(4)));
    let rowb = b.add_i32(rowb, m);
    let bbase = b.let_(Op::ShlI32(Opnd::Val(rowb), Opnd::I32(6)));
    let bbase = b.add_i32(bbase, g8);
    let tile = TensorTile { data_size: 1, tensor_dim: [Opnd::I32(KB), Opnd::I32(BM)], stride0: Opnd::Val(kk), tile: [KB as u16, BM as u16], pad: None, wg_mask: 0 };
    let (_, g1) = {
        let z = b.add_i32(a_org, Opnd::I32(0));
        b.tensor_desc_2d(&tile, Opnd::Val(pa), Opnd::Val(z), Opnd::I32(0))
    };
    let nkv = b.bind_i32(ev(kk).lshr(6));
    b.assume_trusted(nkv, Ext::c(1), Ext::ka(24).ceil_div(64), "nkv = K / 64 >= 1 (a K that is a multiple of 64)");
    let pipe = Pipeline::new(Cadence::OneWindow, nkv, kk, KB, Ext::ka(24).ceil_div(64));
    let mut body = TdmGemmBody { a: ra, b: rb, pa, pb, a_org, b_org, g1, abase, bbase, acc: None };
    pipe.run(&mut b, Role::All, &mut body);
    let _ = I32::c(0);

    let accv = body.acc.expect("the pipeline bound the accumulator");
    let crow = b.let_(Op::ShlI32(Opnd::Val(wm), Opnd::I32(4)));
    let crow = b.add_i32(crow, row0);
    let crow = b.add_i32(crow, g8);
    let ccol = b.let_(Op::ShlI32(Opnd::Val(wn), Opnd::I32(4)));
    let ccol = b.add_i32(ccol, col0);
    let ccol = b.add_i32(ccol, m);
    let lin = b.mul_i32(crow, nn);
    let lin = b.add_i32(lin, ccol);
    let off0 = b.let_(Op::ShlI32(Opnd::Val(lin), Opnd::I32(2)));
    let row_bytes = b.let_(Op::ShlI32(Opnd::Val(nn), Opnd::I32(2)));
    for r in 0..8 {
        let off = if r == 0 { off0 } else { let rbv = b.mul_i32(row_bytes, Opnd::I32(r)); b.add_i32(off0, rbv) };
        let q = b.let_(Op::PtrAdd { base: Opnd::Val(pc), byte_off: Opnd::Val(off) });
        let x = b.frag_slice(Opnd::Var(accv), r as u8, 1);
        b.store_global(q, 0, x, MemTy::B32, false);
    }
    let mut f = b.finish();
    f.lower_opts.extend(["dce"].iter().map(|s| s.to_string()).chain(DEFAULT_SCALAR.iter().map(|s| s.to_string())));
    f
}

/// The MXFP4 kernel name.
pub const F4_NAME: &str = "gemm_g1250_tdm_stage_f4";

/// MXFP4 GEMM on the TDM stage template (`amdgpu_stage::gemm::tdm_f4::TdmF4Body`): C[M][N] f32 = A[M][K] x B[N][K]^T, fp4 e2m1 operands (two per byte, low nibble first) with E8M0 scales
/// per 32 K (`sa` [M][K / 32] bytes, `sb` [N][K / 32] bytes), `v_wmma_scale_f32_32x16x128_f4`. A 128 x 64 C tile per workgroup (4 waves 2 x 2, each wave 2 x 2 WMMAs of 32 x 16), K tiles of
/// 128, the 3-slot ring of the OneWindow cadence. Kernargs: a @0, b @8, sa @16, sb @24, c @32 (pointers), k @40 (K elements, a multiple of 128), n @44. Grid (N / 64, M / 128).
pub fn gemm_tdm_stage_f4() -> Function {
    gemm_tdm_stage_f4_with(F4_NAME, F4Shape { wm: 2, wn: 2, tm: 2, tn: 2, ks: 1, relax: false, cx: 1, cy: 1, bf16: false, lock: false, split: false }, true, false)
}

/// 128 x 128 tile (4 waves, each 2 x 4 WMMAs).
pub const F4_128X128: &str = "gemm_g1250_tdm_stage_f4_128x128";
/// 256 x 64 tile (4 waves, each 4 x 2 WMMAs).
pub const F4_256X64: &str = "gemm_g1250_tdm_stage_f4_256x64";
/// 256 x 128 tile (4 waves, each 4 x 4 WMMAs): the back end currently rejects it (a scaled WMMA's scale operand must live in v0..v255 while the accumulators go above). NOT registered (a failing
/// kernel cannot be in the compiled / reachable sets); `tests/g1250_repros.rs` (`--ignored`) compiles it and shows the error.
pub const F4_256X128: &str = "gemm_g1250_tdm_stage_f4_256x128";

pub fn gemm_tdm_stage_f4_128x128() -> Function {
    gemm_tdm_stage_f4_with(F4_128X128, F4Shape { wm: 2, wn: 2, tm: 2, tn: 4, ks: 1, relax: false, cx: 1, cy: 1, bf16: false, lock: false, split: false }, true, false)
}

pub fn gemm_tdm_stage_f4_256x64() -> Function {
    gemm_tdm_stage_f4_with(F4_256X64, F4Shape { wm: 2, wn: 2, tm: 4, tn: 2, ks: 1, relax: false, cx: 1, cy: 1, bf16: false, lock: false, split: false }, true, false)
}

pub fn gemm_tdm_stage_f4_256x128() -> Function {
    gemm_tdm_stage_f4_with(F4_256X128, F4Shape { wm: 2, wn: 2, tm: 4, tn: 4, ks: 1, relax: false, cx: 1, cy: 1, bf16: false, lock: false, split: false }, true, false)
}

/// K sub-steps per ring slot (a slot holds `ks x 128` K elements: more WMMAs per barrier / tensor wait; the fragment loads of the next sub-step are issued before the WMMAs of the current one).
pub const F4_128X128_KS2: &str = "gemm_g1250_tdm_stage_f4_128x128_ks2";
pub const F4_128X128_KS4: &str = "gemm_g1250_tdm_stage_f4_128x128_ks4";
pub const F4_256X128_KS2: &str = "gemm_g1250_tdm_stage_f4_256x128_ks2";

pub fn gemm_tdm_stage_f4_128x128_ks2() -> Function {
    gemm_tdm_stage_f4_with(F4_128X128_KS2, F4Shape { wm: 2, wn: 2, tm: 2, tn: 4, ks: 2, relax: false, cx: 1, cy: 1, bf16: false, lock: false, split: false }, true, false)
}

/// The vendor-shaped tile: 256 x 256 per workgroup, 4 waves (2 x 2) of 128 x 128 (4 x 8 WMMAs of 32 x 16 each per K step), ks = 2.
pub const F4_256X256_KS2: &str = "gemm_g1250_tdm_stage_f4_256x256_ks2";
pub const F4_256X256_KS2_HB: &str = "gemm_g1250_tdm_stage_f4_256x256_ks2_hb";
/// `gemm_tdm_stage_f4_256x256_ks2` with the tile origins hoisted out of the pipeline (`gemm_tdm_stage_f4_opts`).
pub fn gemm_tdm_stage_f4_256x256_ks2_hb() -> Function {
    gemm_tdm_stage_f4_opts(F4_256X256_KS2_HB, F4Shape { wm: 2, wn: 2, tm: 4, tn: 8, ks: 2, relax: false, cx: 1, cy: 1, bf16: false, lock: false, split: false }, true, false, true, false)
}

pub const F4_256X256_KS2_PAD: &str = "gemm_g1250_tdm_stage_f4_256x256_ks2_pad";
/// `gemm_tdm_stage_f4_256x256_ks2` with the planner's TDM row padding (conflict-free A / B fragment reads; `f4_row_pad`).
pub fn gemm_tdm_stage_f4_256x256_ks2_pad() -> Function {
    gemm_tdm_stage_f4_opts(F4_256X256_KS2_PAD, F4Shape { wm: 2, wn: 2, tm: 4, tn: 8, ks: 2, relax: false, cx: 1, cy: 1, bf16: false, lock: false, split: false }, true, false, false, true)
}

pub const F4_256X256_KS2_PAD_RELAX: &str = "gemm_g1250_tdm_stage_f4_256x256_ks2_pad_relax";
/// `_256x256_ks2_pad` with the relaxed tensor waits (each window completes the previous stage's tile; `F4Shape::relax`).
pub fn gemm_tdm_stage_f4_256x256_ks2_pad_relax() -> Function {
    gemm_tdm_stage_f4_opts(F4_256X256_KS2_PAD_RELAX, F4Shape { wm: 2, wn: 2, tm: 4, tn: 8, ks: 2, relax: true, cx: 1, cy: 1, bf16: false, lock: false, split: false }, true, false, false, true)
}

/// The padded 256 x 256 kernel with the relaxed tensor wait over a deeper ring: `slots - 2` stages stay in flight at the end of a window (4 slots: two tiles of lookahead past the next one).
pub const F4_256X256_KS2_PAD_RELAX_S4: &str = "gemm_g1250_tdm_stage_f4_256x256_ks2_pad_relax_s4";
pub fn gemm_tdm_stage_f4_256x256_ks2_pad_ring(name: &str, ring: RingOpts) -> Function {
    gemm_tdm_stage_f4_ring(name, F4Shape { wm: 2, wn: 2, tm: 4, tn: 8, ks: 2, relax: true, cx: 1, cy: 1, bf16: false, lock: false, split: false }, true, false, false, true, ring)
}

/// The padded 256 x 256 kernel with wave roles: waves 0, 1 issue the A and SA loads, waves 2, 3 the B and SB loads (2 tensor loads per wave per stage), each role its own copy of the loop;
/// `relax` = the relaxed tensor wait.
pub const F4_256X256_KS2_PAD_ROLES: &str = "gemm_g1250_tdm_stage_f4_256x256_ks2_pad_roles";
pub const F4_256X256_KS2_PAD_ROLES_RELAX: &str = "gemm_g1250_tdm_stage_f4_256x256_ks2_pad_roles_relax";
pub fn gemm_tdm_stage_f4_256x256_ks2_pad_roles(name: &str, relax: bool) -> Function {
    gemm_tdm_stage_f4_ring(name, F4Shape { wm: 2, wn: 2, tm: 4, tn: 8, ks: 2, relax, cx: 1, cy: 1, bf16: false, lock: false, split: false }, true, false, false, true, RingOpts { slots: SLOTS as u8, roles: true, ..Default::default() })
}

pub const F4_128X128_KS2_PAD: &str = "gemm_g1250_tdm_stage_f4_128x128_ks2_pad";
pub fn gemm_tdm_stage_f4_128x128_ks2_pad() -> Function {
    gemm_tdm_stage_f4_opts(F4_128X128_KS2_PAD, F4Shape { wm: 2, wn: 2, tm: 2, tn: 4, ks: 2, relax: false, cx: 1, cy: 1, bf16: false, lock: false, split: false }, true, false, false, true)
}

/// The cluster variants with the planner's TDM row padding.
pub fn gemm_tdm_stage_f4_256x256_ks2_cluster_pad(name: &str, cx: i32, cy: i32) -> Function {
    gemm_tdm_stage_f4_opts(name, F4Shape { wm: 2, wn: 2, tm: 4, tn: 8, ks: 2, relax: false, cx, cy, bf16: false, lock: false, split: false }, true, false, false, true)
}

pub fn gemm_tdm_stage_f4_256x256_ks2() -> Function {
    gemm_tdm_stage_f4_with(F4_256X256_KS2, F4Shape { wm: 2, wn: 2, tm: 4, tn: 8, ks: 2, relax: false, cx: 1, cy: 1, bf16: false, lock: false, split: false }, true, false)
}

/// The 256 x 256 tile in a cluster of `cx` x `cy` workgroups (the vendor launches 4 x 4): A (and its scales) multicast along the cluster row, B along the column.
pub fn gemm_tdm_stage_f4_256x256_ks2_cluster(name: &str, cx: i32, cy: i32) -> Function {
    gemm_tdm_stage_f4_with(name, F4Shape { wm: 2, wn: 2, tm: 4, tn: 8, ks: 2, relax: false, cx, cy, bf16: false, lock: false, split: false }, true, false)
}

/// The same with the cluster kept in lockstep (one cluster barrier per K tile).
pub fn gemm_tdm_stage_f4_256x256_ks2_cluster_lock(name: &str, cx: i32, cy: i32) -> Function {
    gemm_tdm_stage_f4_with(name, F4Shape { wm: 2, wn: 2, tm: 4, tn: 8, ks: 2, relax: false, cx, cy, bf16: false, lock: true, split: false }, true, false)
}

/// The 3-slot 256-K tile in the lockstep 4 x 4 multicast cluster with the TDM-store epilogue and stamps (measurement: the deep ring's per-iteration cost under multicast).
pub fn gemm_tdm_stage_f4_256x256_ks2_cluster_stamps(name: &str, relax: bool) -> Function {
    gemm_tdm_stage_f4_ring(name, F4Shape { wm: 2, wn: 2, tm: 4, tn: 8, ks: 2, relax, cx: 4, cy: 4, bf16: false, lock: true, split: false }, true, false, false, true, RingOpts { epilogue_lds: 2, roles: true, stamps: true, ..RingOpts::default() })
}

/// The 256 x 256 tile with a bf16 output (like the vendor kernel): half the C bytes.
pub const F4_256X256_KS2_BF16: &str = "gemm_g1250_tdm_stage_f4_256x256_ks2_bf16";
pub fn gemm_tdm_stage_f4_256x256_ks2_bf16() -> Function {
    gemm_tdm_stage_f4_with(F4_256X256_KS2_BF16, F4Shape { wm: 2, wn: 2, tm: 4, tn: 8, ks: 2, relax: false, cx: 1, cy: 1, bf16: true, lock: false, split: false }, true, false)
}

pub fn gemm_tdm_stage_f4_128x128_ks4() -> Function {
    gemm_tdm_stage_f4_with(F4_128X128_KS4, F4Shape { wm: 2, wn: 2, tm: 2, tn: 4, ks: 4, relax: false, cx: 1, cy: 1, bf16: false, lock: false, split: false }, true, false)
}

pub fn gemm_tdm_stage_f4_256x128_ks2() -> Function {
    gemm_tdm_stage_f4_with(F4_256X128_KS2, F4Shape { wm: 2, wn: 2, tm: 4, tn: 4, ks: 2, relax: false, cx: 1, cy: 1, bf16: false, lock: false, split: false }, true, false)
}

/// Relaxed tensor waits (`F4Shape::relax`): the 128 x 128 tile with 2 sub-steps per slot.
pub const F4_128X128_KS2_RELAX: &str = "gemm_g1250_tdm_stage_f4_128x128_ks2_relax";

pub fn gemm_tdm_stage_f4_128x128_ks2_relax() -> Function {
    gemm_tdm_stage_f4_with(F4_128X128_KS2_RELAX, F4Shape { wm: 2, wn: 2, tm: 2, tn: 4, ks: 2, relax: true, cx: 1, cy: 1, bf16: false, lock: false, split: false }, true, false)
}

/// Cluster multicast (docs/mxfp4-gemm-gfx1250-plan.md step 8): the 128 x 128 tile, 2 K sub-steps per slot, in a cluster of 2 x 2 / 2 x 1 / 1 x 2 workgroups (launch with the cluster attribute and
/// a grid divisible by it).
pub const F4_128X128_KS2_C2X2: &str = "gemm_g1250_tdm_stage_f4_128x128_ks2_c2x2";
pub const F4_128X128_KS2_C2X1: &str = "gemm_g1250_tdm_stage_f4_128x128_ks2_c2x1";
pub const F4_128X128_KS2_C1X2: &str = "gemm_g1250_tdm_stage_f4_128x128_ks2_c1x2";

pub fn gemm_tdm_stage_f4_128x128_ks2_cluster(name: &str, cx: i32, cy: i32) -> Function {
    gemm_tdm_stage_f4_with(name, F4Shape { wm: 2, wn: 2, tm: 2, tn: 4, ks: 2, relax: false, cx, cy, bf16: false, lock: false, split: false }, true, false)
}

/// The 8-wave 256 x 64 tile (4 x 2 waves, each 2 x 2 WMMAs, cooperative loads, the original interleaved ring layout): the configuration that hung a device on 2026-11-17 (declared LDS 86,784 B).
/// Regression kernel of that incident: its cause was NOT established when it was registered; run it on one work-group first, watchdogged (docs/mxfp4-gemm-gfx1250-plan.md).
pub const F4_8W: &str = "gemm_g1250_tdm_stage_f4_8w_256x64";

pub fn gemm_tdm_stage_f4_8w_256x64() -> Function {
    gemm_tdm_stage_f4_with(F4_8W, F4Shape { wm: 4, wn: 2, tm: 2, tn: 2, ks: 1, relax: false, cx: 1, cy: 1, bf16: false, lock: false, split: false }, true, true)
}

/// The ks = 2 kernels (the K tile of a slot = 2 x 128 elements): `_ks2_grouped` is the layout of the original wrong-result build (the four parts interleaved per slot by `ring_group`, declared 103,936
/// bytes), `_ks2` the same kernel with four separate rings (78,336 bytes). They returned wrong data until the wait pass used the gfx1250 DScnt range; now regression kernels of that bug.
pub const F4_KS2_GROUPED: &str = "gemm_g1250_tdm_stage_f4_ks2_grouped";
pub const F4_KS2: &str = "gemm_g1250_tdm_stage_f4_ks2";

pub fn gemm_tdm_stage_f4_ks2_grouped() -> Function {
    gemm_tdm_stage_f4_with(F4_KS2_GROUPED, F4Shape { wm: 2, wn: 2, tm: 2, tn: 2, ks: 2, relax: false, cx: 1, cy: 1, bf16: false, lock: false, split: false }, true, true)
}

pub fn gemm_tdm_stage_f4_ks2() -> Function {
    gemm_tdm_stage_f4_with(F4_KS2, F4Shape { wm: 2, wn: 2, tm: 2, tn: 2, ks: 2, relax: false, cx: 1, cy: 1, bf16: false, lock: false, split: false }, true, false)
}

/// The MXFP4 stage-template GEMM for a workgroup shape (`sh`) and the loading scheme (`coop`: every wave loads a slice of the tile; otherwise every wave loads all of it). The four rings (A, B and the
/// two scale tiles) are separate rings (`grouped`: interleaved per slot by `ring_group`, the original layout, which declares `base of the last part + slots x stride` bytes), so the declared LDS is
/// exactly `slots x (A + B + scales)` bytes.
pub fn gemm_tdm_stage_f4_with(name: &str, sh: F4Shape, coop: bool, grouped: bool) -> Function {
    // the planner's TDM row padding by default for ks >= 2 (conflict-free fragment reads; MI450 node at 4096^3: 256x256 ks2 2.79 -> 5.17 PF/s,
    // 128x128 ks2 1.57 -> 3.75, 128x64 ks2 1.52 -> 2.26; the ks = 1 kernels measured flat (0.97 / 1.62 vs 0.99 / 1.64) and stay unpadded);
    // `gemm_tdm_stage_f4_opts(.., pad = false)` keeps the unpadded layout (`_nopad` kernel) for A/B
    // and the C epilogue through LDS + one tensor store per wave for the f32, non-cluster kernels (256x256 ks2: +22 % at 4096^3, +27 % at
    // 8192^3, MI450 node); `_256x256_ks2_epi(.., 0)` / RingOpts::epilogue_lds = 0 keep the direct stores
    let epi = if !sh.bf16 && sh.cx * sh.cy == 1 { 2 } else { 0 };
    gemm_tdm_stage_f4_ring(name, sh, coop, grouped, false, sh.ks >= 2, RingOpts { epilogue_lds: epi, ..RingOpts::default() })
}

pub const F4_256X256_KS2_PERSIST: &str = "gemm_g1250_tdm_stage_f4_256x256_ks2_persist";
/// The padded 256 x 256 ks2 kernel on a persistent grid (`RingOpts::persistent`; host PERSIST=G).
pub fn gemm_tdm_stage_f4_256x256_ks2_persist() -> Function {
    gemm_tdm_stage_f4_ring(F4_256X256_KS2_PERSIST, F4Shape { wm: 2, wn: 2, tm: 4, tn: 8, ks: 2, relax: false, cx: 1, cy: 1, bf16: false, lock: false, split: false }, true, false, false, true, RingOpts { persistent: true, ..RingOpts::default() })
}

pub const F4_128X128_KS2_PERSIST: &str = "gemm_g1250_tdm_stage_f4_128x128_ks2_persist";
pub fn gemm_tdm_stage_f4_128x128_ks2_persist() -> Function {
    gemm_tdm_stage_f4_ring(F4_128X128_KS2_PERSIST, F4Shape { wm: 2, wn: 2, tm: 2, tn: 4, ks: 2, relax: false, cx: 1, cy: 1, bf16: false, lock: false, split: false }, true, false, false, true, RingOpts { persistent: true, ..RingOpts::default() })
}

pub const F4_256X128_KS2_PERSIST: &str = "gemm_g1250_tdm_stage_f4_256x128_ks2_persist";
pub fn gemm_tdm_stage_f4_256x128_ks2_persist() -> Function {
    gemm_tdm_stage_f4_ring(F4_256X128_KS2_PERSIST, F4Shape { wm: 2, wn: 2, tm: 4, tn: 4, ks: 2, relax: false, cx: 1, cy: 1, bf16: false, lock: false, split: false }, true, false, false, true, RingOpts { persistent: true, ..RingOpts::default() })
}

pub const F4_256X256_KS2_SS: &str = "gemm_g1250_tdm_stage_f4_256x256_ks2_ss";
/// The padded 256 x 256 ks2 kernel with the preshuffled scale layout (host SCALE_SHUF=1).
pub fn gemm_tdm_stage_f4_256x256_ks2_ss() -> Function {
    gemm_tdm_stage_f4_ring(F4_256X256_KS2_SS, F4Shape { wm: 2, wn: 2, tm: 4, tn: 8, ks: 2, relax: false, cx: 1, cy: 1, bf16: false, lock: false, split: false }, true, false, false, true, RingOpts { scale_shuf: true, ..RingOpts::default() })
}

/// The padded 256 x 256 kernel with the preshuffled scales composed with the relaxed tensor wait and / or the wave roles (host SCALE_SHUF=1).
pub const F4_256X256_KS2_PAD_SS_RELAX: &str = "gemm_g1250_tdm_stage_f4_256x256_ks2_pad_ss_relax";
pub const F4_256X256_KS2_PAD_SS_ROLES: &str = "gemm_g1250_tdm_stage_f4_256x256_ks2_pad_ss_roles";
pub const F4_256X256_KS2_PAD_SS_ROLES_RELAX: &str = "gemm_g1250_tdm_stage_f4_256x256_ks2_pad_ss_roles_relax";
pub fn gemm_tdm_stage_f4_256x256_ks2_pad_ss_opts(name: &str, relax: bool, roles: bool) -> Function {
    gemm_tdm_stage_f4_ring(name, F4Shape { wm: 2, wn: 2, tm: 4, tn: 8, ks: 2, relax, cx: 1, cy: 1, bf16: false, lock: false, split: false }, true, false, false, true, RingOpts { scale_shuf: true, roles, ..RingOpts::default() })
}

pub const F4_256X256_KS2_EPIB: &str = "gemm_g1250_tdm_stage_f4_256x256_ks2_epib";
pub const F4_256X256_KS2_EPIT: &str = "gemm_g1250_tdm_stage_f4_256x256_ks2_epit";
/// The padded 256 x 256 ks2 kernel with the C epilogue staged through LDS: b128 global stores (`_epib`) or one tensor store per wave (`_epit`).
pub fn gemm_tdm_stage_f4_256x256_ks2_epi(name: &str, epi: u8) -> Function {
    gemm_tdm_stage_f4_ring(name, F4Shape { wm: 2, wn: 2, tm: 4, tn: 8, ks: 2, relax: false, cx: 1, cy: 1, bf16: false, lock: false, split: false }, true, false, false, true, RingOpts { epilogue_lds: epi, ..RingOpts::default() })
}

/// The padded 256 x 256 kernel with the LDS-staged epilogue (`epi`: 1 = b128 global stores, 2 = a tensor store per wave) composed with the relaxed tensor wait and / or the wave roles.
pub const F4_256X256_KS2_EPIT_RELAX: &str = "gemm_g1250_tdm_stage_f4_256x256_ks2_epit_relax";
pub const F4_256X256_KS2_EPIT_ROLES: &str = "gemm_g1250_tdm_stage_f4_256x256_ks2_epit_roles";
pub const F4_256X256_KS2_EPIT_ROLES_RELAX: &str = "gemm_g1250_tdm_stage_f4_256x256_ks2_epit_roles_relax";
pub fn gemm_tdm_stage_f4_256x256_ks2_epi_opts(name: &str, epi: u8, relax: bool, roles: bool) -> Function {
    gemm_tdm_stage_f4_ring(name, F4Shape { wm: 2, wn: 2, tm: 4, tn: 8, ks: 2, relax, cx: 1, cy: 1, bf16: false, lock: false, split: false }, true, false, false, true, RingOpts { epilogue_lds: epi, roles, ..RingOpts::default() })
}

/// The 256 x 128 tile (4 waves of 128 x 64) with the TDM-store epilogue: twice the workgroups of the 256 x 256 tile (512 at 4096^3), for the shapes that fill the machine only once.
pub fn gemm_tdm_stage_f4_256x128_ks2_epit_opts(name: &str, relax: bool, roles: bool) -> Function {
    gemm_tdm_stage_f4_ring(name, F4Shape { wm: 2, wn: 2, tm: 4, tn: 4, ks: 2, relax, cx: 1, cy: 1, bf16: false, lock: false, split: false }, true, false, false, true, RingOpts { epilogue_lds: 2, roles, ..RingOpts::default() })
}

/// The best 256 x 256 kernel with the tile-order swizzle (host SWIZZLE=G, G = `swizzle` tile rows per group).
pub fn gemm_tdm_stage_f4_256x256_ks2_epit_swz(name: &str, relax: bool, roles: bool, swizzle: u8) -> Function {
    gemm_tdm_stage_f4_ring(name, F4Shape { wm: 2, wn: 2, tm: 4, tn: 8, ks: 2, relax, cx: 1, cy: 1, bf16: false, lock: false, split: false }, true, false, false, true, RingOpts { epilogue_lds: 2, roles, swizzle, ..RingOpts::default() })
}

/// The best 256 x 256 kernel with the lazy prologue: the loop starts after tile 0 only (the next tile is still in flight).
pub fn gemm_tdm_stage_f4_256x256_ks2_epit_lazy(name: &str, relax: bool, roles: bool) -> Function {
    gemm_tdm_stage_f4_ring(name, F4Shape { wm: 2, wn: 2, tm: 4, tn: 8, ks: 2, relax, cx: 1, cy: 1, bf16: false, lock: false, split: false }, true, false, false, true, RingOpts { epilogue_lds: 2, roles, lazy: true, ..RingOpts::default() })
}

/// The best 256 x 256 kernel with an instruction prefetch of `n` x 4 KiB at the start.
pub fn gemm_tdm_stage_f4_256x256_ks2_epit_ipf(name: &str, relax: bool, roles: bool, n: u8) -> Function {
    gemm_tdm_stage_f4_ring(name, F4Shape { wm: 2, wn: 2, tm: 4, tn: 8, ks: 2, relax, cx: 1, cy: 1, bf16: false, lock: false, split: false }, true, false, false, true, RingOpts { epilogue_lds: 2, roles, iprefetch: n, ..RingOpts::default() })
}

/// The 128 x 128 tile (waves 2 x 2, each 64 x 64: 2 x 4 blocks of 32 x 16) with 512-K slots in a 2-slot ring, wave roles and the staged f32 epilogue (the small-shape experiment: 256 tiles for a 2048^3 output).
pub fn gemm_tdm_stage_f4_128x128_ks4_s2(name: &str) -> Function {
    let bf16 = name.contains("_bf16");
    gemm_tdm_stage_f4_ring(name, F4Shape { wm: 2, wn: 2, tm: 2, tn: 4, ks: 4, relax: false, cx: 1, cy: 1, bf16, lock: false, split: false }, true, false, false, true, RingOpts { slots: 2, epilogue_lds: if bf16 { 3 } else { 2 }, swap: bf16, preshuf: bf16, pre3: name.contains("_pre3"), natural: name.contains("_nat"), b_rowmajor: name.contains("_brm"), roles: true, scale_shuf: name.contains("_sshuf"), row1: name.contains("_row1"), stamps: name.ends_with("_stamps"), ..RingOpts::default() })
}

/// The 256 x 256 tile with K slots of 512 (ks 4) in a 2-slot ring: one barrier and one stage (2 tensor loads per wave) per 512 K instead of 256, the next slot loading during the whole window.
pub fn gemm_tdm_stage_f4_256x256_ks4_s2(name: &str, relax: bool, roles: bool) -> Function {
    let bf16 = name.contains("_bf16");
    gemm_tdm_stage_f4_ring(name, F4Shape { wm: 2, wn: 2, tm: 4, tn: 8, ks: 4, relax, cx: 1, cy: 1, bf16, lock: false, split: false }, true, false, false, true, RingOpts { slots: 2, epilogue_lds: if bf16 { 3 } else { 2 }, swap: bf16, preshuf: bf16, pre3: name.contains("_pre3"), natural: name.contains("_nat"), b_rowmajor: name.contains("_brm"), roles, scale_shuf: name.contains("_sshuf"), row1: name.contains("_row1"), stamps: name.ends_with("_stamps"), hoist: name.contains("_hoist"), nowin: name.contains("_nowin"), ahead2: name.contains("_ahead2"), persistent: name.contains("_persist") || name.contains("_carry"), carry: name.contains("_carry"), epi_rot: name.contains("_rot"), tstamps: name.ends_with("_tst"), pitch: name.contains("_lda"), epi_bands: if name.contains("_bands2") { 2 } else if name.contains("_bands") { 4 } else { 0 }, stagger: if name.contains("_stag") { name.rsplit("_stag").next().and_then(|s| s.parse().ok()).unwrap_or(0) } else { 0 }, wave_order: if name.contains("_gray") { 1 } else if name.contains("_wt") { 2 } else { 0 }, ..RingOpts::default() })
}

/// Skinny-M (decode) experiment: a 64 (activation rows, the A operand: M padded to 64) x 32 (weight rows, the B operand) tile with a DEEP ring of 512-K slots (`_s<D>`): the weights are streamed once per
/// workgroup, the activations come from L2; grid (N / 32, M / 64), no cluster. Name: `exp_gemm_g1250_tdm_stage_f4_64x32_ks4_s<D>_epit_roles[_stamps]` (host `64 32`).
pub fn gemm_tdm_stage_f4_skinny(name: &str) -> Function {
    let d: u8 = name.split("_ks4_s").nth(1).and_then(|r| r.split('_').next()).and_then(|r| r.parse().ok()).unwrap_or(8);
    // the activation rows: `64x32` (tm 1), `128x32` (tm 2), `256x32` (tm 4)
    let bm: i32 = name.strip_prefix("exp_").unwrap_or(name).strip_prefix("gemm_g1250_tdm_stage_f4_").and_then(|r| r.split('x').next()).and_then(|r| r.parse().ok()).unwrap_or(64);
    // the weight rows per workgroup: `<BM>x32` (tn 1), `x64` (tn 2), `x128` (tn 4)
    let bn: i32 = name.strip_prefix("exp_").unwrap_or(name).strip_prefix("gemm_g1250_tdm_stage_f4_").and_then(|r| r.split('x').nth(1)).and_then(|r| r.split('_').next()).and_then(|r| r.parse().ok()).unwrap_or(32);
    gemm_tdm_stage_f4_ring(name, F4Shape { wm: 2, wn: 2, tm: bm / 64, tn: bn / 32, ks: 4, relax: true, cx: 1, cy: 1, bf16: name.contains("_bf16"), lock: false, split: false }, true, false, false, true, RingOpts { slots: d, epilogue_lds: if name.contains("_bf16") { if name.contains("_e7") { 7 } else if name.contains("_e6") { 6 } else { 5 } } else { 2 }, roles: true, lazy: name.contains("_lazy"), scale_shuf: name.contains("_sshuf"), pre3: name.contains("_pre3"), stamps: name.ends_with("_stamps"), ..RingOpts::default() })
}

/// Experiment (the vendor's structure): 128-K stages (ks 1) in a ring of `s<N>` slots, lockstep 4 x 4 multicast cluster, one barrier per 128 K; `_relax`: the stages after the next one stay in flight at the
/// barrier (`wait_tensor` of depth - 2 stages), `_split`: the cluster signal goes out inside the window. Name: `exp_..._256x256_ks1_s5_epit_roles_c4x4_lock[_relax][_split][_stamps]`.
pub fn gemm_tdm_stage_f4_256x256_ks1_cluster(name: &str) -> Function {
    let ks: i32 = if name.contains("_ks2_s") { 2 } else { 1 };
    let slots: u8 = name.split(if ks == 2 { "_ks2_s" } else { "_ks1_s" }).nth(1).and_then(|r| r.chars().next()).and_then(|c| c.to_digit(10)).unwrap_or(5) as u8;
    gemm_tdm_stage_f4_ring(name, F4Shape { wm: 2, wn: 2, tm: 4, tn: 8, ks, relax: name.contains("_relax"), cx: 4, cy: 4, bf16: name.contains("_bf16"), lock: true, split: name.contains("_split") }, true, false, false, true, RingOpts { slots, epilogue_lds: if name.contains("_bf16") { 3 } else { 2 }, swap: name.contains("_bf16"), preshuf: name.contains("_bf16"), roles: true, persistent: name.contains("_persist") || name.contains("_rcarry") || name.contains("_vcarry") || name.contains("_vfour"), carry: name.contains("_rcarry") || name.contains("_vcarry") || name.contains("_vfour"), rcarry: name.contains("_rcarry") || name.contains("_vcarry") || name.contains("_vfour"), epi_rot: name.contains("_vcarry") || name.contains("_vnocarry"), lazy: name.contains("_rcarry"), b_rowmajor: name.contains("_brm"), wave_order: if name.contains("_wo2") { 2 } else if name.contains("_wo1") { 1 } else { 0 }, tstamps: name.ends_with("_tst"), scale_shuf: name.contains("_sshuf"), row1: name.contains("_row1") && name.contains("_vrow1"), pre3: name.contains("_pre3"), natural: name.contains("_nat"), stamps: name.ends_with("_stamps"), ..RingOpts::default() })
}

/// The ks 4 two-slot tile in a lockstep multicast cluster of `cx` x `cy` workgroups (one cluster barrier per 512 K).
pub fn gemm_tdm_stage_f4_256x256_ks4_s2_cluster(name: &str, cx: i32, cy: i32) -> Function {
    let small = name.contains("_128x128_");   // the 128 x 128 tile (2 x 4 blocks per wave) in the same pipeline
    let swap = (name.contains("_bf16") && !name.contains("_bf16b")) || name.contains("_dst");
    let t256x128 = name.contains("_256x128_");
    let (tm, tn) = if small { (2, 4) } else if t256x128 { if swap { (2, 8) } else { (4, 4) } } else { (4, 8) };
    gemm_tdm_stage_f4_ring(name, F4Shape { wm: 2, wn: 2, tm, tn, ks: 4, relax: false, cx, cy, bf16: name.contains("_bf16") || name.contains("_dst"), lock: true, split: name.contains("_split") }, true, false, false, true, RingOpts { slots: 2, epilogue_lds: if name.contains("_dst") { 0 } else if name.contains("_bf16b") { 7 } else if name.contains("_bf16") { 3 } else { 2 }, swap, preshuf: swap, dstore: name.contains("_dst"), pre3: name.contains("_pre3"), natural: name.contains("_nat"), b_rowmajor: name.contains("_brm"), row1: name.contains("_row1"), roles: name.contains("_roles"), stamps: name.ends_with("_stamps"), hoist: name.contains("_hoist"), nowin: name.contains("_nowin"), ahead2: name.contains("_ahead2"), persistent: name.contains("_persist") || name.contains("_carry"), scale_shuf: name.contains("_sshuf"), carry: name.contains("_carry"), tstamps: name.ends_with("_tst"), wave_order: if name.contains("_wo2") { 2 } else if name.contains("_wo1") { 1 } else { 0 }, ..RingOpts::default() })
}

/// The 256 x 128 tile (waves of 128 x 64: 256 accumulator VGPRs) with K slots of 256 in a 2-slot ring: 116 KiB of ring, 131 KiB with the staged f32 epilogue aliasing it, so TWO workgroups fit
/// one CU's LDS (and, below 512 VGPRs per wave, its registers): their prologues, barriers and epilogues fill each other's bubbles (a single-tile-per-CU shape like 4096^3 runs 512 workgroups).
pub fn gemm_tdm_stage_f4_256x128_ks2_s2(name: &str, roles: bool) -> Function {
    gemm_tdm_stage_f4_ring(name, F4Shape { wm: 2, wn: 2, tm: 4, tn: 4, ks: 2, relax: false, cx: 1, cy: 1, bf16: false, lock: false, split: false }, true, false, false, true, RingOpts { slots: 2, epilogue_lds: 2, roles, stamps: name.ends_with("_stamps"), nopf: name.contains("_nopf"), racompact: name.contains("_rc"), lds_pad: if name.contains("_big") { 45056 } else { 0 }, ..RingOpts::default() })
}

/// The 512-K 2-slot kernel with bf16 output and no operand swap: the f32 accumulators are rounded in registers (`v_cvt_pk_bf16_f32`), staged as 16-bit pieces into unpadded LDS rows and
/// stored by one tensor store per wave (half the bytes of the f32 epilogue); host OUT_BF16=1.
/// As `_bf16s` but the pair exchange (epilogue_lds 6): 32-bit stores of packed bf16 pairs.
/// As `_bf16p` with the packed-pair exchange (epilogue_lds 7): cvt first, then the neighbour swap and one byte permute per stored dword.
pub fn gemm_tdm_stage_f4_256x256_ks4_s2_bf16q(name: &str, roles: bool) -> Function {
    gemm_tdm_stage_f4_ring(name, F4Shape { wm: 2, wn: 2, tm: 4, tn: 8, ks: 4, relax: false, cx: 1, cy: 1, bf16: true, lock: false, split: false }, true, false, false, true, RingOpts { slots: 2, epilogue_lds: 7, roles, stamps: name.ends_with("_stamps"), ..RingOpts::default() })
}

pub fn gemm_tdm_stage_f4_256x256_ks4_s2_bf16p(name: &str, roles: bool) -> Function {
    gemm_tdm_stage_f4_ring(name, F4Shape { wm: 2, wn: 2, tm: 4, tn: 8, ks: 4, relax: false, cx: 1, cy: 1, bf16: true, lock: false, split: false }, true, false, false, true, RingOpts { slots: 2, epilogue_lds: 6, roles, stamps: name.ends_with("_stamps"), ..RingOpts::default() })
}

pub fn gemm_tdm_stage_f4_256x256_ks4_s2_bf16s(name: &str, roles: bool) -> Function {
    gemm_tdm_stage_f4_ring(name, F4Shape { wm: 2, wn: 2, tm: 4, tn: 8, ks: 4, relax: false, cx: 1, cy: 1, bf16: true, lock: false, split: false }, true, false, false, true, RingOpts { slots: 2, epilogue_lds: 5, roles, stamps: name.ends_with("_stamps"), ..RingOpts::default() })
}

/// The vendor's 192 x 256 tile with the operand swap (A operand = the B matrix: 4 x 6 blocks of 32 x 16 per wave), K slots of 256 in a 3-slot ring, wave roles, a persistent grid and a
/// SEPARATE bf16 staging region whose four tensor stores per wave drain behind the next tile's prologue (host PERSIST=G, OUT_BF16=1; M a multiple of 192).
pub fn gemm_tdm_stage_f4_192x256_swap_ovl(name: &str, relax: bool) -> Function {
    gemm_tdm_stage_f4_ring(name, F4Shape { wm: 2, wn: 2, tm: 4, tn: 6, ks: 2, relax, cx: 1, cy: 1, bf16: true, lock: false, split: false }, true, false, false, true, RingOpts { roles: true, swap: true, persistent: true, epilogue_lds: 4, stamps: name.ends_with("_stamps"), ..RingOpts::default() })
}

/// The vendor's 192 x 256 tile (2 x 2 waves of 96 x 128: 3 x 8 blocks, 24 accumulator blocks) with K slots of 256, the f32 LDS-staged epilogue and wave roles; M a multiple of 192.
/// The 192 x 256 tile with K slots of 512 in a 2-slot ring (f32 staged epilogue aliasing the ring).
pub fn gemm_tdm_stage_f4_192x256_ks4_s2(name: &str, roles: bool) -> Function {
    gemm_tdm_stage_f4_ring(name, F4Shape { wm: 2, wn: 2, tm: 3, tn: 8, ks: 4, relax: false, cx: 1, cy: 1, bf16: false, lock: false, split: false }, true, false, false, true, RingOpts { slots: 2, epilogue_lds: 2, roles, stamps: name.ends_with("_stamps"), ..RingOpts::default() })
}

pub fn gemm_tdm_stage_f4_192x256_ks2(name: &str, relax: bool, roles: bool) -> Function {
    gemm_tdm_stage_f4_ring(name, F4Shape { wm: 2, wn: 2, tm: 3, tn: 8, ks: 2, relax, cx: 1, cy: 1, bf16: false, lock: false, split: false }, true, false, false, true, RingOpts { epilogue_lds: 2, roles, ..RingOpts::default() })
}

/// The 512-K 2-slot tile on a persistent grid with the operand swap and the overlapped bf16 epilogue (host PERSIST=G, OUT_BF16=1).
pub fn gemm_tdm_stage_f4_256x256_ks4_s2_ovl(name: &str, roles: bool) -> Function {
    gemm_tdm_stage_f4_ring(name, F4Shape { wm: 2, wn: 2, tm: 4, tn: 8, ks: 4, relax: false, cx: 1, cy: 1, bf16: true, lock: false, split: false }, true, false, false, true, RingOpts { slots: 2, roles, swap: true, persistent: true, ovl_burst: name.contains("a_roles"), ovl: if name.contains("_ovl0") { 0 } else if name.contains("_ovl8") { 8 } else if name.contains("_ovl16") { 16 } else { 32 }, stamps: name.ends_with("_stamps"), ..RingOpts::default() })
}

/// The 256 x 256 kernel with the operand swap and the bf16 direct epilogue (host OUT_BF16=1): no LDS staging, no tensor store.
pub fn gemm_tdm_stage_f4_256x256_ks2_swapbf16(name: &str, relax: bool, roles: bool) -> Function {
    gemm_tdm_stage_f4_ring(name, F4Shape { wm: 2, wn: 2, tm: 4, tn: 8, ks: 2, relax, cx: 1, cy: 1, bf16: true, lock: false, split: false }, true, false, false, true, RingOpts { roles, swap: true, stamps: name.ends_with("_stamps"), persistent: name.ends_with("_persist"), ..RingOpts::default() })
}

/// The 2-slot ks 4 tile with the swap + bf16 LDS-staged epilogue (host OUT_BF16=1): 16-byte conflict-free LDS stores of packed bf16 and four tensor stores of 64-byte-wide chunks per wave.
pub fn gemm_tdm_stage_f4_256x256_ks4_s2_bf16(name: &str, roles: bool) -> Function {
    gemm_tdm_stage_f4_ring(name, F4Shape { wm: 2, wn: 2, tm: 4, tn: 8, ks: 4, relax: false, cx: 1, cy: 1, bf16: true, lock: false, split: false }, true, false, false, true, RingOpts { slots: 2, epilogue_lds: 3, swap: true, roles, stamps: name.ends_with("_stamps"), ..RingOpts::default() })
}

/// The best 256 x 256 kernel with the K-loop phase stamps (host STAMPS=1).
pub fn gemm_tdm_stage_f4_256x256_ks2_epit_stamps(name: &str, relax: bool, roles: bool) -> Function {
    gemm_tdm_stage_f4_ring(name, F4Shape { wm: 2, wn: 2, tm: 4, tn: 8, ks: 2, relax, cx: 1, cy: 1, bf16: false, lock: false, split: false }, true, false, false, true, RingOpts { epilogue_lds: 2, roles, stamps: true, ..RingOpts::default() })
}

/// The best 256 x 256 kernel on a persistent grid (host PERSIST=G): no cross-tile overlap (the LDS-staged epilogue uses the whole LDS), only the tile loop.
pub fn gemm_tdm_stage_f4_256x256_ks2_epit_persist(name: &str, relax: bool, roles: bool) -> Function {
    gemm_tdm_stage_f4_ring(name, F4Shape { wm: 2, wn: 2, tm: 4, tn: 8, ks: 2, relax, cx: 1, cy: 1, bf16: false, lock: false, split: false }, true, false, false, true, RingOpts { epilogue_lds: 2, roles, persistent: true, ..RingOpts::default() })
}

/// The padded 256 x 256 kernel with the TDM-store epilogue in a cluster of `cx` x `cy` workgroups, lockstep (one cluster barrier per K tile).
pub fn gemm_tdm_stage_f4_256x256_ks2_epit_cluster(name: &str, cx: i32, cy: i32) -> Function {
    gemm_tdm_stage_f4_ring(name, F4Shape { wm: 2, wn: 2, tm: 4, tn: 8, ks: 2, relax: false, cx, cy, bf16: false, lock: true, split: false }, true, false, false, true, RingOpts { epilogue_lds: 2, ..RingOpts::default() })
}

pub const F4_256X256_KS2_NOPAD: &str = "gemm_g1250_tdm_stage_f4_256x256_ks2_nopad";
/// The unpadded LDS layout (8-way bank conflicts on the fragment reads), for A/B against the default.
pub fn gemm_tdm_stage_f4_256x256_ks2_nopad() -> Function {
    gemm_tdm_stage_f4_opts(F4_256X256_KS2_NOPAD, F4Shape { wm: 2, wn: 2, tm: 4, tn: 8, ks: 2, relax: false, cx: 1, cy: 1, bf16: false, lock: false, split: false }, true, false, false, false)
}

/// The A / B row padding (bytes) that makes the fragment reads conflict-free: the TDM pads every `64 ks`-byte row (interval = the row's
/// dwords) by the fewest dwords whose bank-conflict cost (`amdgpu_dsl::tdm_pad`) is the least, for the window's read pattern (16 lanes of a
/// b128 phase on rows m = lane & 15, 16 bytes at h = lane >> 4 of the 32-byte piece).
/// The same for the swap mode's permuted A operand: it reads rows (m & 7) + 16 (m >> 3) (the other operand keeps rows m): the pad minimising the cost of both patterns together.
pub fn f4_row_pad_perm(ks: i32) -> i32 {
    use amdgpu_dsl::tdm_pad::{cost, LaneRead};
    let row = (64 * ks) as u32;
    let mk = |rowmap: &dyn Fn(u32) -> u32| -> Vec<LaneRead> {
        (0..2u32).map(|piece| LaneRead { bytes: 16, lanes: (0..32u32).map(|l| Some(rowmap(l & 15) * row + 16 * (l >> 4) + 32 * piece)).collect() }).collect()
    };
    let pa = mk(&|m| (m & 7) + 16 * (m >> 3));
    let pb = mk(&|m| m);
    let iv = (row / 4) as u16;
    let total = |pad: Option<(u16, u16)>| cost(&pa, pad) + cost(&pb, pad);
    let mut best = (total(None), 0u16);
    for am in 1..=16u16 {
        let c = total(Some((iv, am)));
        if c < best.0 {
            best = (c, am);
        }
    }
    4 * best.1 as i32
}

pub fn f4_row_pad(ks: i32) -> i32 {
    use amdgpu_dsl::tdm_pad::{cost, LaneRead};
    let row = (64 * ks) as u32;
    let reads: Vec<LaneRead> = (0..2u32)
        .map(|piece| LaneRead { bytes: 16, lanes: (0..32u32).map(|l| Some((l & 15) * row + 16 * (l >> 4) + 32 * piece)).collect() })
        .collect();
    let iv = (row / 4) as u16;
    let mut best = (cost(&reads, None), 0u16);
    for am in 1..=16u16 {
        let c = cost(&reads, Some((iv, am)));
        if c < best.0 {
            best = (c, am);
        }
    }
    4 * best.1 as i32
}

/// `gemm_tdm_stage_f4_with`; `hoist_base`: the per-wave global tile origins (`pointer + row origin`, 64-bit) are formed once before the
/// pipeline, so a stage adds only its K byte offset (the descriptor address advances by the K offset alone; no per-stage origin add).
/// The ring options of the MXFP4 stage kernels (`Pipeline::slots`).
#[derive(Clone, Copy, Debug)]
pub struct RingOpts {
    /// ring slots (>= 3): the producer runs `slots - 1` tiles ahead
    pub slots: u8,
    /// wave roles: waves 0, 1 issue the A and SA loads (and run their own copy of the loop), waves 2, 3 the B and SB loads (`TdmF4Body::roles`)
    pub roles: bool,
    /// persistent grid (no cluster): a tile loop inside the kernel; workgroup w takes the tile column w % TX and the rows w / TX, + ystep,
    /// .. (TX = N / BN a power of two; kernargs: tile rows @48, log2 TX @52, the row step @56); each tile is one complete pipeline run
    pub persistent: bool,
    /// the scales in aiter's `shuffle_scale_f4` layout (host SCALE_SHUF=1; `TdmF4Body::scale_shuf`)
    pub scale_shuf: bool,
    /// the C epilogue through LDS (f32, non-cluster): 0 = the direct per-element stores; 1 = each wave writes its 128-column block row-major
    /// into the dead ring (`ds_store_b32`, rows padded by 16 bytes), then reads rows back as b128 and stores them with `global_store_b128`
    /// (512 coalesced bytes per instruction); 2 = the same staging, then one `tensor_store_from_lds` per wave
    pub epilogue_lds: u8,
    /// tile order: the workgroup's linear tile id (row-major, the hardware dispatch order) is remapped so that the workgroups running together cover a block of `swizzle` tile rows x all tile
    /// columns in column-major order inside the block (0 = off): the A rows and B columns of concurrently running workgroups overlap, so the L2 serves them instead of DRAM. Host contract: tile
    /// columns N / BN a power of two (kernarg `lgx` @52 = its log2), tile rows a multiple of `swizzle` (a power of two)
    pub swizzle: u8,
    /// `Pipeline::lazy_prologue`: wait only for tile 0 before the loop
    pub lazy: bool,
    /// instruction prefetch at the kernel start: this many `s_prefetch_inst` of 32 lines each from the kernel's first instruction (0 = none): the first iteration of the loop then finds its
    /// code in the instruction cache instead of fetching it line by line from L2
    pub iprefetch: u8,
    /// the K-loop phase stamps (`TdmF4Body::stamps`): a debug buffer argument `dbg` @64, per wave 8 dwords: the summed cycles of the stage issue, the window, the wait, the barrier,
    /// the steady iteration count
    pub stamps: bool,
    /// operand swap: the WMMA's A operand is the B matrix (tile rows = N) and its B operand the A matrix, so a lane's accumulator holds 8 CONSECUTIVE columns of C for a fixed row (instead of 8
    /// consecutive rows of one column): with `bf16` output the epilogue packs them and stores 16 bytes per lane straight from the registers (no LDS staging, no tensor store). Needs bm == bn.
    pub swap: bool,
    /// the B matrix (the WMMA-A operand in swap mode) and its scales are PRE-SHUFFLED on the host in OUR OWN layout - bits 3 and 4 of the row index exchanged within every 32-row block, the scale rows permuted the same way and then
    /// laid out by aiter's `shuffle_scale_f4` (NOT aiter's `shuffle_weight_f4`, which tiles B in 16 x 16-byte tiles; A and its scales stay aiter-compatible: row-major A, `shuffle_scale_f4` SA) -
    /// so the swap mode reads plain rows (no row permutation) and a lane's 16 accumulator registers are 16 consecutive output columns. Declared in the code-object metadata: a launch with an unshuffled B is refused.
    pub preshuf: bool,
    /// ROW1 B-scale packing (see `TdmF4Body::row1`)
    pub row1: bool,
    /// A and B pre-shuffled in 16 x 16-byte tiles (host `BPRESHUF=3`; metadata `.amdc_b_preshuffle: 3`): see `TdmF4Body::pre3`
    pub pre3: bool,
    /// `natural` (with pre3 + swap): the weights (ring A) and their scales arrive in the aiter layout (16 x 16-byte tiles in NATURAL row order, plain shuffled scales: host `BPRESHUF=3`); the exchange of bits 3 / 4 of the row index that the swapped epilogue needs is done by the lane addressing, not by the data
    pub natural: bool,
    /// `b_rowmajor` (with `pre3`): the B RING (in the swapped bf16 kernels the activations) keeps the row-major padded layout, only the A ring (the weights) is in 16 x 16-byte tiles (host `BPRESHUF=5`)
    pub b_rowmajor: bool,
    /// the multi-stage carry of the R-slot cross-stage kernels (`slots - 1` stages of the next tile in flight at the back edge, dedicated bf16 staging region, stores drained behind the next tile): see `Pipeline::carry`
    pub rcarry: bool,
    /// direct bf16 stores from the registers (no LDS staging, no tensor store) with the column-contiguous pre-shuffle (`BPRESHUF=2`): within every 128-row group of B the (block, lane-group) order is exchanged so that
    /// a lane's four 16-column pieces are 64 contiguous columns (128 bytes per row): 64 `global_store_b128` per wave
    pub dstore: bool,
    /// stagger: the workgroups of odd tile parity (tile column + tile row) sleep `stagger` x 64 clocks at the start, so the epilogue write bursts of the tiles in flight do not all align (0 = off)
    pub stagger: u16,
    /// wave grid order: 0 = (wi, wj) = (w >> 1, w & 1); 1 = Gray order (w0 (0,0), w1 (0,1), w2 (1,1), w3 (1,0)); 2 = transposed (wi, wj) = (w & 1, w >> 1)
    pub wave_order: u8,
    /// the overlapped epilogue (persistent, swap, bf16 output): the tile's packed accumulators are stored from registers by the next tile's K loop (`tdm_f4::Ovl`)
    pub ovl: u8,
    /// the kept groups all stored at iteration 0 (one `if`)
    pub ovl_burst: bool,
    /// the staged tensor-store epilogue in bands: each 32-row band of the wave's block is stored by its own tensor store as soon as it is staged (the LDS staging of band i + 1 overlaps the
    /// store of band i), instead of one store after the whole block
    pub epi_bands: u8,
    /// no in-window software pipeline (`TdmF4Body::nopf`)
    pub nopf: bool,
    /// timing experiment: fragments read once per window (wrong results)
    pub hoist: bool,
    pub nowin: bool,
    pub ahead2: bool,
    /// the A / B row pitch is a kernarg (`lda`, bytes, @72) = K / 2 + PAD instead of K / 2 (host LDA_PAD): row pitches that are powers of two (K = 4096: 2 KiB) land the 256 rows of a
    /// tile in a few memory channels; the pad moves them apart
    pub pitch: bool,
    /// the `racompact` lowering token: the register allocation is the smaller of the scan and the two-phase packing
    pub racompact: bool,
    /// extra LDS bytes declared (unused): keeps a kernel to one workgroup per CU whatever its registers
    pub lds_pad: u32,
    /// carry mode (persistent, f32 staged epilogue, 2-slot ring, nkv even i.e. K a multiple of 2 x the slot's K): the peeled last window issues the NEXT tile's first stage into the free slot (the tile
    /// body starts with its stage 0 already in flight), and the epilogue is staged through the CONSUMED slot only (32-row bands, two bands deep per wave, each wave's tensor store of band i drained
    /// by `wait_tensor(1)` before band i + 2 is staged), so the stores finish before the next tile's stage 1 reuses that slot
    pub carry: bool,
    /// the carry mode's epilogue (two 32-row bands deep through the consumed slot's A / B regions) without the carried stage (a measurement: the epilogue's share of the carry's cost)
    pub epi_rot: bool,
    /// persistent only: per tile and wave three shader-clock stamps (tile top, after the K loop, after the epilogue) into the debug buffer (`dbg` @64: dwords 4 t .. 4 t + 2 of the wave's 64-byte record; host STAMPS=1, at most 4 tiles per workgroup)
    pub tstamps: bool,
    /// split-K (kernel-opt, skinny-M): 0 = off; S (a power of two) = the K range split over S work-groups (grid z = S, split s takes K elements
    /// s K / S .. (s + 1) K / S); every wave publishes its f32 partial block to the workspace (kernarg `ws` @80), takes a ticket on its
    /// per-(tile, wave) counter (`ctr` @88), and the wave holding the last ticket sums the S partials and stores bf16 (swap + bf16 only)
    pub splitk: u8,
}

impl RingOpts {
    /// the swap mode's row permutation and LDS-staged bf16 epilogue (`epilogue_lds == 3`)
    fn perm(&self) -> bool {
        self.swap && self.epilogue_lds == 3 && !self.preshuf
    }
}

impl Default for RingOpts {
    fn default() -> Self {
        RingOpts { natural: false, slots: SLOTS as u8, roles: false, persistent: false, scale_shuf: false, rcarry: false, epilogue_lds: 0, swizzle: 0, lazy: false, iprefetch: 0, stamps: false, swap: false, preshuf: false, row1: false, pre3: false, b_rowmajor: false, dstore: false, stagger: 0, wave_order: 0, ovl: 0, ovl_burst: false, epi_bands: 0, nopf: false, hoist: false, nowin: false, ahead2: false, pitch: false, racompact: false, lds_pad: 0, carry: false, epi_rot: false, tstamps: false, splitk: 0 }
    }
}

fn cyc_now(b: &mut FnBuilder) -> ValueId {
    let c = b.shader_cycles();
    b.let_(Op::PtrLo(Opnd::Val(c)))
}

/// `_th<d>_<s>` in a kernel name: the cache-policy `th` of the operand loads and of the scale loads (measurement)
fn name_th(name: &str) -> (u8, u8) {
    if let Some(p) = name.find("_th") {
        let r = &name[p + 3..];
        let mut it = r.split(|c: char| !c.is_ascii_digit());
        let d = it.next().and_then(|x| x.parse().ok()).unwrap_or(0);
        let s = it.next().and_then(|x| x.parse().ok()).unwrap_or(0);
        return (d, s);
    }
    (0, 0)
}

fn epi_carry_ok(epi: u8) -> bool {
    epi == 2 || epi == 3 || epi == 0 || epi == 7
}

pub fn gemm_tdm_stage_f4_opts(name: &str, sh: F4Shape, coop: bool, grouped: bool, hoist_base: bool, pad: bool) -> Function {
    gemm_tdm_stage_f4_ring(name, sh, coop, grouped, hoist_base, pad, RingOpts::default())
}

/// The MXFP4 stage kernel with an explicit ring depth (see `RingOpts`).
/// `rast`: the persistent tile walk of a 256-workgroup launch as compact 16 x 16 tile BLOCKS (TX >= 16: BW = 16 tile columns, 256 / BW tile rows per block; TX < 16: BW = TX), the block raster along N: the 256 workgroups that
/// run at the same time cover a square patch of tiles (16 A panels + 16 B panels for TX >= 16) instead of the whole tile row-group (TX B panels + 256 / TX A panels). `gx` = the workgroup's tile column of the plain walk
/// (cluster id x * cx + position), `v` = its plain row index (gy + k GYS, GYS = 256 / TX), `k` = the tile counter (0, 1, ..: a separate loop variable: the multicast request of the column must not depend on the cluster position y): returns the (tile column, tile row) of the swizzled walk. The workgroup -> tile map stays a bijection per step and a 4 x 4 cluster stays a
/// 4 x 4 block of tiles (the multicast partners).
fn rast_map(b: &mut FnBuilder, gx: ValueId, gx0: ValueId, v: ValueId, k: ValueId, txm1: ValueId, tym1: ValueId, lgty: Option<ValueId>) -> (ValueId, ValueId) {
    use amdgpu_dsl::{ev, I32 as X};
    let lgx = b.let_(Op::KernargI32 { offset: 52 });
    let lgbw = b.bind_i32(ev(lgx).min(4));
    let lgg = b.bind_i32(X::c(8) - ev(lgx));   // GYS = 256 / TX
    let gmask = b.bind_i32((X::c(1) << ev(lgg)) - 1);
    let gy0 = b.bind_i32(ev(v) & ev(gmask));
    let bmask = b.bind_i32((X::c(1) << ev(lgbw)) - 1);
    let colin = b.bind_i32(ev(gx) & ev(bmask));
    let hi = b.bind_i32(ev(gx0) >> ev(lgbw));   // the cluster base column (cluster id x * cx): the row request must not depend on the cluster position x
    let rowin = b.bind_i32((ev(hi) << ev(lgg)) + ev(gy0));
    let lgn = b.bind_i32(ev(lgx) - ev(lgbw));
    let nmask = b.bind_i32((X::c(1) << ev(lgn)) - 1);
    let lgbh0 = b.bind_i32(X::c(8) - ev(lgbw));
    let (bc, br) = match lgty {
        // `rastc` (the vendor's order): the block step runs DOWN the tile rows first (the row-block index fastest), then to the next column band: the weights band stays resident
        Some(lt) => {
            let lgnbr = b.bind_i32(ev(lt) - ev(lgbh0));
            let rmask = b.bind_i32((X::c(1) << ev(lgnbr)) - 1);
            (b.bind_i32(ev(k) >> ev(lgnbr)), b.bind_i32(ev(k) & ev(rmask)))
        }
        None => (b.bind_i32(ev(k) & ev(nmask)), b.bind_i32(ev(k) >> ev(lgn))),
    };
    let col = b.bind_i32((ev(bc) << ev(lgbw)) + ev(colin));
    let lgbh = b.bind_i32(X::c(8) - ev(lgbw));
    let row = b.bind_i32((ev(br) << ev(lgbh)) + ev(rowin));
    // no trusted claims: the coordinates are CLAMPED into the tile grid (a launch whose block shape does not tile the grid is refused by the host; the clamp only keeps the proof local)
    let col = b.bind_i32(ev(col).min(ev(txm1)).max(0));
    let row = b.bind_i32(ev(row).min(ev(tym1)).max(0));
    (col, row)
}

fn b_lgx(b: &mut FnBuilder) -> ValueId {
    b.let_(Op::KernargI32 { offset: 52 })
}

pub fn gemm_tdm_stage_f4_ring(name: &str, sh: F4Shape, coop: bool, grouped: bool, hoist_base: bool, pad: bool, ring: RingOpts) -> Function {
    use amdgpu_dsl::ev;
    use amdgpu_stage::gemm::tdm_f4::{F4Shape, TdmF4Body};
    use amdgpu_stage::{Cadence, Pipeline};
    use amdgpu_tile::lane::{Role, Roles};
    use amdgpu_tile::shared::{Layout, LdsPlan, SlotIdx};
    let (bm, bn) = (sh.bm(), sh.bn());
    // the output tile: the swap mode reads the B matrix as the A operand, so its tile is bn rows (M) by bm columns (N)
    let (tile_m, tile_n) = if ring.swap { (bn, bm) } else { (bm, bn) };
    // A / B rows in LDS: 64 ks bytes + the TDM padding (`pad`: planner-chosen, conflict-free fragment reads)
    let row_pad_plain = if pad { if ring.perm() { f4_row_pad_perm(sh.ks) } else { f4_row_pad(sh.ks) } } else { 0 };
    // `_padp` (row-major activations ring next to a tiled weights ring): 16 bytes of padding per TWO rows (TDM pad interval 64 dwords, 4 dwords) instead of per row: row r at (r >> 1) x 272 + (r & 1) x 128, conflict-free for the 16-row fragment reads, and 2 KB per slot smaller: `row_pad` is then the AVERAGE 8 (row pitch 136) in the sizes and block offsets
    let padp = name.contains("_padp") && ring.pre3 && ring.b_rowmajor;
    // `_pad8`: 8 bytes of padding per row instead of 16 (row pitch 136: 2 KB less LDS per slot, the same saving as `_padp` with the plain per-row pad encoding)
    let pad8 = name.contains("_pad8") && ring.pre3 && ring.b_rowmajor;
    let row_pad = if ring.pre3 && !ring.b_rowmajor { 0 } else if padp || pad8 { 8 } else { row_pad_plain };   // the B ring's row padding (`b_rowmajor`: the A ring is in tiles, the B ring keeps its pad)
    let row_l = 64 * sh.ks + if ring.pre3 { 0 } else { row_pad };   // the A ring's row length
    let row_l_b = 64 * sh.ks + row_pad;
    let mut b = FnBuilder::new(name, (sh.waves() * 32) as u32);
    for (i, n) in ["a", "b", "sa", "sb", "c"].iter().enumerate() {
        b.arg(n, DType::Ptr, 8 * i as u32, 8);
    }
    b.arg("k", DType::I32, 40, 4);
    b.arg("n", DType::I32, 44, 4);
    let splitk = ring.splitk as i32;
    if splitk > 0 {
        assert!((splitk as u32).is_power_of_two() && splitk <= 32, "split-K: S a power of two <= 32");
        assert!(!ring.swap && !sh.bf16 && !ring.persistent && sh.cx * sh.cy == 1 && !ring.scale_shuf && !ring.preshuf && !ring.pitch && !ring.carry && ring.ovl == 0 && !ring.stamps,
            "split-K: f32 output without the operand swap, plain scales, no cluster / persistent grid");
        b.arg("ws", DType::Ptr, 80, 8);
        b.arg("ctr", DType::Ptr, 88, 8);
        b.grid_is(2, Ext::c(splitk as i64));
        // the workspace: per (tile, split, wave) tm tn accumulator blocks of 16 dwords per lane (lane-native, 2 KiB per block); the counters: one
        // dword per (tile, wave), zero between launches (the last arriver resets it)
        let wbytes = (sh.tm * sh.tn * 2048) as i64;
        let wsz = Ext::grid_y() * Ext::grid_x() * Ext::c(splitk as i64 * 4 * wbytes);
        b.arg_tensor("ws", wsz.clone());
        b.arg_tensor("ctr", Ext::grid_y() * Ext::grid_x() * Ext::c(16));
        b.buf_region("ws", "ws", Ext::c(0), wsz);
        b.buf_last_arriver("ws", "ctr", Ext::c(splitk as i64));
    }
    if ring.stamps || ring.tstamps {
        b.arg("dbg", DType::Ptr, 64, 8);
        b.arg_tensor("dbg", (if ring.persistent && sh.cx * sh.cy > 1 { Ext::sym("GYS") * Ext::sym("NR") } else if ring.persistent { Ext::sym("TY") } else { Ext::grid_y() }) * Ext::c(64 * 4 * 64));
    }
    let persistent = ring.persistent;
    if ring.roles && sh.cx * sh.cy > 1 {
        // the two role copies of the loop signal / wait the cluster barrier in different loops; both run nkv - 1 iterations by construction (a trusted, listed fact)
        b.barrier_wait_trips_match(-3);
    }
    // persistent + cluster: the grid is (TX, GYS) work-groups in clusters of cx x cy; every work-group loops over the tile rows gy + k GYS (GYS a multiple of cy, TY = GYS NR rows in all): the 16 work-groups of a
    // cluster run the same number of tiles, the cluster barrier at every tile start (after the previous tile's epilogue) keeps a peer's multicast out of an LDS still used for staging
    assert!(!persistent || ring.slots == 2 || sh.cx * sh.cy == 1 || name.contains("_xpipe2") || name.contains("_vcarry") || name.contains("_vnocarry") || name.contains("_vchunk"), "persistent cluster: the 2-slot ring (or the R-slot cross-stage pipeline, experiment)");
    if persistent {
        // the outermost loop is the persistent tile loop (G5 verifies one tile body ending quiescent)
        b.persistent_tile_loop();
        if ring.rcarry {
            if name.contains("_vfour") {
                b.persistent_tile_carry_stages(4);   // all four stages of the ring are carried (the staging is outside the ring)
            } else if name.contains("_vcarry") {
                b.persistent_tile_carry_stages(2);   // the vendor-shaped loop: the next tile's stages 0 and 1 are carried (steps 0 and 1 of the last edge), 2 and 3 are issued by its steps 0 and 1
            } else {
                b.persistent_tile_carry_stages(ring.slots as u32 - 1);
                // the pass loop (2 windows per pass over the windows 0 .. nkv - R - 1, nkv a multiple of R = slots): an EVEN number of passes (nkv = R KQ: (R KQ - R) / 2 = R (KQ - 1) / 2 passes, even for R = 4)
                // (the simulator counts loop HEADER executions: n = passes + 1, so an even number of passes = odd n)
                b.loop_trip(2, 1);   // slots - 1 carried stages, one top-level marker `if` each (GV-TILE-CARRY, prototype)
            }
        } else if ring.carry {
            b.persistent_tile_carry();   // the body issues the next tile's first stage late; the verifier checks it equals the prologue's (GV-TILE-CARRY)
        }
        if ring.epilogue_lds == 4 || ring.rcarry || name.contains("_vnocarry2") || name.contains("_vchunk") {
            b.persistent_tile_overlap_stores();
        }
        b.arg("tiles_y", DType::I32, 48, 4);
        b.arg("lg_tiles_x", DType::I32, 52, 4);
        b.arg("ystep", DType::I32, 56, 4);
    if name.contains("_rastc") {
        b.arg("lg_tiles_y", DType::I32, 60, 4);
    }
    }
    // the host contract (docs/gfx1250-hang-rules.md, tensor bounds): the grid covers the output exactly (N = grid x * BN, M = grid y * BM), K a multiple of the slot's K; the buffers hold A / B
    // (fp4: K / 2 bytes per row), their scales (K / 32 bytes per row) and C (f32, M x N). Every tensor tile and every store is proven inside these extents.
    // K = 128 * K128 (K128 a multiple of ks, at least two K slots so the prologue's second stage is a real tile): the extents below are polynomials, no divisions
    // carry: K = 2 ks KQ x 128 (an even number of K slots: the carried stage lands in the static slot 0, the epilogue stages in the consumed slot 1)
    let k128e: Ext = if ring.carry {
        let min_kq = if name.contains("_vloop") && (name.contains("_zc") || (name.contains("_vcarry") && !name.contains("_vlite"))) { 3 } else { 2 };
        b.sym_range("KQ", min_kq, 1 << 12);   // K >= 4 slots (6 slots = 3072 for vloop with peeled first + last edges)
        Ext::sym("KQ") * Ext::c((if ring.rcarry { ring.slots as i64 } else { 2 }) * sh.ks as i64)
    } else if splitk > 0 {
        // split-K: K = S x KS128 x 128, every split at least `slots - 1` K slots
        b.sym_range("KS128", (ring.slots as i64 - 1) * sh.ks as i64, 1 << 13);
        Ext::sym("KS128") * Ext::c(splitk as i64)
    } else {
        Ext::sym("K128")
    };
    b.sym_range("K128", (ring.slots as i64 - if name.contains("_vloop") { 0 } else { 1 }) * sh.ks as i64, 1 << 13);   // (vloop: all `slots` stages of the ring are real tiles of the prologue)   // at least `slots - 1` K slots: the prologue stages tiles 0 .. slots - 2 as real tiles
    b.ka_is(40, k128e.clone() * Ext::c(128));
    // (persistent: the tile counts are symbols TX / TY, N = TX * BN, kernarg tiles_y = TY; the grid is any number of workgroups)
    let (m_rows, n_cols) = if persistent && sh.cx * sh.cy > 1 {
        b.sym_range("TX", 1, 1 << 12);
        b.sym_range("GYS", 1, 1 << 12);
        b.sym_range("NR", 1, 1 << 12);
        b.grid_is(0, Ext::sym("TX"));
        b.grid_is(1, Ext::sym("GYS"));
        b.ka_is(44, Ext::sym("TX") * Ext::c(tile_n as i64));
        b.ka_is(48, Ext::sym("GYS") * Ext::sym("NR"));
        b.ka_is(56, Ext::sym("GYS"));
        (Ext::sym("GYS") * Ext::sym("NR") * Ext::c(tile_m as i64), Ext::sym("TX") * Ext::c(tile_n as i64))
    } else if persistent {
        b.sym_range("TX", 1, 1 << 12);
        b.sym_range("TY", 1, 1 << 12);
        b.ka_is(44, Ext::sym("TX") * Ext::c(tile_n as i64));
        b.ka_is(48, Ext::sym("TY"));
        (Ext::sym("TY") * Ext::c(tile_m as i64), Ext::sym("TX") * Ext::c(tile_n as i64))
    } else {
        b.ka_is(44, Ext::grid_x() * Ext::c(tile_n as i64));
        (Ext::grid_y() * Ext::c(tile_m as i64), Ext::grid_x() * Ext::c(tile_n as i64))
    };
    if ring.pitch {
        // row pitch of A / B = K / 2 + PAD bytes (the host contract: PAD a multiple of 16, at most 16 KiB)
        b.arg("lda", DType::I32, 72, 4);
        b.sym_range("PAD", 0, 1 << 14);
        b.ka_is(72, k128e.clone() * Ext::c(64) + Ext::sym("PAD"));
        b.arg_tensor("a", m_rows.clone() * (k128e.clone() * Ext::c(64) + Ext::sym("PAD")));
        b.arg_tensor("b", n_cols.clone() * (k128e.clone() * Ext::c(64) + Ext::sym("PAD")));
    } else {
        b.arg_tensor("a", m_rows.clone() * k128e.clone() * Ext::c(64));
        b.arg_tensor("b", n_cols.clone() * k128e.clone() * Ext::c(64));
    }
    b.arg_tensor("sa", m_rows.clone() * k128e.clone() * Ext::c(4));
    b.arg_tensor("sb", n_cols.clone() * k128e.clone() * Ext::c(4));
    b.arg_tensor("c", m_rows * n_cols * Ext::c(if sh.bf16 { 2 } else { 4 }));
    let mut lds = LdsPlan::new();
    // LDS placement experiments (measured; the stall counter and the time decide, no geometry is assumed): `_segb` = the A ring in [0, 160 KiB), the B ring from 160 KiB;
    // `_segs` = slot 0 in the lower half, slot 1 from 160 KiB
    let segb = name.contains("_segb");
    let sega = name.contains("_sega");   // the A ring starts at 30,720: measured to lower the LDS stall (the two row halves of slot 0 at these offsets)
    let segs = name.contains("_segs");
    let segv = name.contains("_segv");   // the 4-slot ks 2 ring: the A ring starts at 10,240 (the same experiment for slot 1; 16 KiB of slack in the 320 KiB)
    let vcarry_pad = (name.contains("_vcarry") || name.contains("_vnocarry")) && (name.contains("_pad272") || name.contains("_pad272b"));
    let a_slot = ((bm * row_l) as i64).max(if vcarry_pad { 2 * 64 * 272 } else { 0 });
    let b_slot = ((bn * row_l_b) as i64).max(if vcarry_pad { 2 * 64 * 272 } else { 0 });
    let (ra, rb, rsa, rsb) = if segs {
        let slot_bytes = a_slot + b_slot + ((bm + bn) * 4 * sh.ks) as i64;
        assert!(slot_bytes <= 163840, "_segs: a slot must fit in 160 KiB");
        let [ra, rb, rsa, rsb, _pad] = lds.ring_group(ring.slots as u32, [("A", a_slot, Layout::Linear), ("B", b_slot, Layout::Linear), ("SA", (bm * 4 * sh.ks) as i64, Layout::Linear), ("SB", (bn * 4 * sh.ks) as i64, Layout::Linear), ("SEGPAD", 163840 - slot_bytes, Layout::Linear)]);
        (ra, rb, rsa, rsb)
    } else if segb || sega || segv {
        let lead: i64 = if sega { 30720 } else if segv { 10240 } else { 0 };
        if lead > 0 {
            let _ = lds.ring("SEGPAD0", lead, 1, Layout::Linear);
        }
        let ra = lds.ring("A", a_slot, ring.slots as u32, Layout::Linear);
        let a_bytes = a_slot * ring.slots as i64 + lead;
        if segb {
            assert!(a_bytes <= 163840, "_segb: the A ring must fit in 160 KiB");
            let _ = lds.ring("SEGPAD", 163840 - a_bytes, 1, Layout::Linear);
        }
        let rb = lds.ring("B", b_slot, ring.slots as u32, Layout::Linear);
        let rsa = lds.ring("SA", (bm * 4 * sh.ks) as i64, ring.slots as u32, Layout::Linear);
        let rsb = lds.ring("SB", (bn * 4 * sh.ks) as i64, ring.slots as u32, Layout::Linear);
        (ra, rb, rsa, rsb)
    } else if grouped {
        let [ra, rb, rsa, rsb] = lds.ring_group(ring.slots as u32, [("A", a_slot, Layout::Linear), ("B", b_slot, Layout::Linear), ("SA", (bm * 4 * sh.ks) as i64, Layout::Linear), ("SB", (bn * 4 * sh.ks) as i64, Layout::Linear)]);
        (ra, rb, rsa, rsb)
    } else {
        (
            lds.ring("A", a_slot, ring.slots as u32, Layout::Linear),
            lds.ring("B", b_slot, ring.slots as u32, Layout::Linear),
            lds.ring("SA", (bm * 4 * sh.ks) as i64, ring.slots as u32, Layout::Linear),
            lds.ring("SB", (bn * 4 * sh.ks) as i64, ring.slots as u32, Layout::Linear),
        )
    };
    // the LDS-staged epilogue aliases the (dead) ring from offset 0: the plan must cover waves x (wave rows) x (wave columns x 4 + 16) bytes
    let epi = ring.epilogue_lds;
    let epi_rot_c = (ring.carry && !ring.rcarry) || ring.epi_rot;
    let mut epi_extra: Option<amdgpu_tile::shared::Shared> = None;
    let (mut epi_a, mut epi_b, mut epi_w): (Option<amdgpu_tile::shared::Shared>, Option<amdgpu_tile::shared::Shared>, Option<amdgpu_tile::shared::Shared>) = (None, None, None);
    let mut epi_c: Option<amdgpu_tile::shared::Shared> = None;   // `_vchunk`: the dedicated bf16 staging (two 16-row chunk buffers per wave, outside the ring)
    assert!(epi == 0 || epi == 3 || epi == 4 || epi == 5 || epi == 6 || epi == 7 || !sh.bf16, "the LDS epilogue: f32 output (bf16: epilogue_lds 3 / 4 with the swap, 5 without)");
    assert!(epi != 5 && epi != 6 && epi != 7 || (!ring.swap && sh.bf16), "epilogue_lds 5: bf16 output, no operand swap (the f32 accumulators are rounded in registers and staged as 16-bit pieces)");
    assert!(epi != 4 || (ring.swap && sh.bf16), "epilogue_lds 4: bf16 output with the operand swap");
    assert!(epi != 3 || (ring.swap && sh.bf16), "epilogue_lds 3: bf16 output with the operand swap");
    let (wrows, wcols) = (sh.tm * 32, sh.tn * 16);
    // (the tensor store reads its LDS rows contiguously - the TDM's padding did not apply to the store on MI450: rows 1.. came out shifted -
    // so its staging rows are unpadded)
    let epi_rs = if epi == 3 || epi == 4 || epi == 5 || epi == 6 || epi == 7 { wcols * 2 } else if epi == 2 { wcols * 4 } else { wcols * 4 + 16 };
    if epi > 0 {
        let ring_bytes = ring.slots as i64 * (a_slot + b_slot + (bm * 4 * sh.ks + bn * 4 * sh.ks) as i64);
        let need = (sh.waves() * wrows * epi_rs) as i64;
        if ring.lds_pad > 0 {
            let _ = lds.ring("PADLDS", ring.lds_pad as i64, 1, Layout::Linear);
        }
        if epi == 4 {
            // a separate staging region behind the ring: the next tile's stages load into the ring while the tensor stores still read the staging
            let _ = lds.ring("EPI", need, 1, Layout::Linear);
        } else if need > ring_bytes && !ring.rcarry {
            epi_extra = Some(lds.ring("EPI", need - ring_bytes, 1, Layout::Linear));
        }
        // the staging as DECLARED regions of the tile protocol (GV-TILE-UNTAGGED-OVERLAP: an unmarked access must avoid every declared buffer). One private slice per (wave, band):
        // the dead rings (non-carry; the protocol checks they are dead), or - carry / rotating epilogue - the A and B regions of ring slot 1 only (slot 0 holds the carried stage in flight),
        // four slices of 32 rows x wcols f32 per role (two per wave: band i uses slice 2 (wave in role) + (i & 1), generation i / 2).
        if epi != 4 {
            if epi_rot_c {
                assert!(ring.roles, "the rotating epilogue needs the wave roles (its regions are per role)");
                // f32 epilogue: four 32-row band slices per role; bf16 (epilogue 3): one whole-tile slice per wave (two per role)
                let (pw, nsl) = if name.contains("_vcarry") || name.contains("_vnocarry") { (18432i64, 4u32) } else if epi == 3 && name.contains("_hv") { (64 * 256, 4u32) } else if epi == 3 && (name.contains("_pad272") || name.contains("_pad272b")) { (64 * 272, 4u32) } else if epi == 3 || epi == 7 { ((wrows * epi_rs) as i64, 2u32) } else { (32 * epi_rs as i64, 4u32) };
                if name.contains("_vcarry") || name.contains("_vnocarry") {
                    // the vendor-shaped loop: slots 0 and 1 hold the carried stages; the two halves of the staging live in the A / B regions of slots 2 (half 0) and 3 (half 1): slice 2 h + wave
                    epi_a = Some(lds.private_over_slots("EPIA", a_slot / 2, nsl, &[(&ra, 2), (&ra, 3)]));
                    epi_b = Some(lds.private_over_slots("EPIB", b_slot / 2, nsl, &[(&rb, 2), (&rb, 3)]));
                } else {
                    epi_a = Some(lds.private_over_slots("EPIA", pw, nsl, &[(&ra, 1)]));
                    epi_b = Some(lds.private_over_slots("EPIB", pw, nsl, &[(&rb, 1)]));
                }
            } else if name.contains("_vchunk") {
                epi_c = Some(if name.contains("_vchunk2") { lds.private("EPIC", 16 * 144, 12, &[]) } else { lds.private("EPIC", if name.contains("_vchunkd") { 16 * 256 } else { 16 * 272 }, 8, &[]) });
            } else {
                // rcarry: a DEDICATED staging region (no overlay: the ring holds the carried stages)
                let mut ov: Vec<&amdgpu_tile::shared::Shared> = if ring.rcarry { Vec::new() } else { vec![&ra, &rb, &rsa, &rsb] };
                if let Some(e) = &epi_extra {
                    ov.push(e);
                }
                let nbands = if ring.epi_bands > 0 { ring.epi_bands as i64 } else { 1 };
                epi_w = Some(lds.private("EPIW", (wrows * epi_rs) as i64 / nbands, sh.waves() as u32 * nbands as u32, &ov));
            }
        }
    }
    lds.commit(&mut b);
    let ptr = |b: &mut FnBuilder, off: u32| b.let_(Op::KernargPtr { offset: off });
    let (pa, pb, psa, psb, pc) = (ptr(&mut b, 0), ptr(&mut b, 8), ptr(&mut b, 16), ptr(&mut b, 24), ptr(&mut b, 32));
    // swap: the A operand reads the B matrix and its scales (and vice versa)
    assert!(!ring.swap || sh.cx * sh.cy == 1 || ring.preshuf, "operand swap in a cluster: the pre-shuffled form (the multicast masks follow the swapped operands)");
    let (pa, pb, psa, psb) = if ring.swap { (pb, pa, psb, psa) } else { (pa, pb, psa, psb) };
    let pdbg = if ring.stamps || ring.tstamps { ptr(&mut b, 64) } else { pc };
    let t_start = if ring.stamps {
        let c = b.shader_cycles();
        b.let_(Op::PtrLo(Opnd::Val(c)))
    } else {
        pc
    };
    let kk = b.let_(Op::KernargI32 { offset: 40 });
    let nn = b.let_(Op::KernargI32 { offset: 44 });
    let tid = b.let_(Op::WorkitemId);
    let lane = b.let_(Op::AndI32(Opnd::Val(tid), Opnd::I32(31)));
    let w = b.let_(Op::LshrI32(Opnd::Val(tid), Opnd::I32(5)));
    let (cx, cy) = (sh.cx, sh.cy);
    let clustered = cx * cy > 1;
    let mut persist_var: Option<amdgpu_dsl::VarId> = None;
    let mut first_var: Option<amdgpu_dsl::VarId> = None;
    let mut tc_var: Option<amdgpu_dsl::VarId> = None;
    let mut ovl_vars: Option<(amdgpu_dsl::VarId, Vec<amdgpu_dsl::VarId>, Vec<amdgpu_dsl::VarId>)> = None;
    // the workgroup's tile coordinates and, in a cluster, its position inside the cluster (TTMP6[3:0] / [7:4]); in a cluster launch TTMP9 / TTMP7[15:0] are the CLUSTER ids
    let mut cl_ids: Option<(ValueId, ValueId)> = None;   // the CLUSTER ids (TTMP9, TTMP7[15:0]): identical in every workgroup of a cluster
    let rast = name.contains("_rast");
    let rastc = name.contains("_rastc");
    let mut rast_gx: Option<ValueId> = None;
    let mut rast_gx0: Option<ValueId> = None;
    let mut rast_kv: Option<amdgpu_dsl::VarId> = None;   // the plain tile column of the workgroup (rast: the column varies per tile)
    let (wgx, wgy, wg_x, wg_y) = if clustered {
        let bfe = |b: &mut FnBuilder, v: ValueId, off: i32, wd: i32| {
            let sh = if off == 0 { v } else { b.let_(Op::LshrI32(Opnd::Val(v), Opnd::I32(off))) };
            b.let_(Op::AndI32(Opnd::Val(sh), Opnd::I32((1 << wd) - 1)))
        };
        let t6 = b.let_(Op::ReadTtmp { idx: 6 });
        let t7 = b.let_(Op::ReadTtmp { idx: 7 });
        let t9 = b.let_(Op::ReadTtmp { idx: 9 });
        let (wx, wy) = (bfe(&mut b, t6, 0, 4), bfe(&mut b, t6, 4, 4));
        let cyid = b.let_(Op::AndI32(Opnd::Val(t7), Opnd::I32(0xffff)));
        cl_ids = Some((t9, cyid));
        let gx0 = b.mul_i32(t9, Opnd::I32(cx));
        let gx = b.add_i32(gx0, wx);
        let gy0 = b.mul_i32(cyid, Opnd::I32(cy));
        let gy = b.add_i32(gy0, wy);
        // the launch contract, counted as trusted facts: a workgroup's position lies inside the declared cluster, and cluster id x cluster dims + position lies inside the grid (the host
        // launches a grid divisible by the cluster; `amdc` hosts check it)
        b.assume_trusted(wx, Ext::c(0), Ext::c(cx as i64 - 1), "cluster position x < cluster dim x (TTMP6[3:0])");
        b.assume_trusted(wy, Ext::c(0), Ext::c(cy as i64 - 1), "cluster position y < cluster dim y (TTMP6[7:4])");
        b.assume_trusted(gx, Ext::c(0), Ext::grid_x() - Ext::c(1), "tile x = cluster id x * cx + position < grid x (grid divisible by the cluster)");
        b.assume_trusted(gy, Ext::c(0), Ext::grid_y() - Ext::c(1), "tile y = cluster id y * cy + position < grid y (grid divisible by the cluster)");
        if name.contains("_dbs") && persistent {
            // de-burst: the clusters with an odd (cluster id x + cluster id y) start HALF A TILE (K / 32 x 64 clocks) later, so the epilogue stores of the 256 workgroups no longer all land in the same ~3 k cycles
            // (finite `s_sleep 1` x K / 32; a cluster only waits on itself: its barriers are cluster-local)
            let odd = b.bind_cond(((ev(t9) + ev(cyid)) & 1).eq(1));
            b.begin_if(odd);
            let z = b.c_i32(0);
            let lvs = b.begin_loop(&[(DType::I32, Opnd::Val(z))]);
            b.sleep(1);
            let nn1 = b.bind_i32(amdgpu_dsl::varx(lvs[0]) + 1);
            b.set_var(lvs[0], Opnd::Val(nn1));
            let half = b.bind_i32(ev(kk) >> 5);
            let fin = b.bind_cond(ev(nn1).ge(ev(half)));
            b.break_if(fin);
            b.end_loop();
            b.end_if();
        }
        if persistent {
            // the tile loop: this work-group's tile rows gy, gy + GYS, .. (< TY = GYS NR)
            let mut cinits: Vec<(DType, Opnd)> = vec![(DType::I32, Opnd::Val(gy))];
            let tc_i = cinits.len();
            if ring.tstamps {
                let z0 = b.c_i32(0);
                cinits.push((DType::I32, Opnd::Val(z0)));
            }
            let fi = cinits.len();
            if ring.carry {
                let one_c = b.c_i32(1);
                cinits.push((DType::I32, Opnd::Val(one_c)));
            }
            let ki = cinits.len();
            if rast {
                let z0 = b.c_i32(0);
                cinits.push((DType::I32, Opnd::Val(z0)));
            }
            let lv = b.begin_loop(&cinits);
            let vy = lv[0];
            if rast {
                rast_kv = Some(lv[ki]);
            }
            if ring.tstamps {
                tc_var = Some(lv[tc_i]);
            }
            if ring.carry {
                first_var = Some(lv[fi]);
            }
            persist_var = Some(vy);
            // the tile row, CLAMPED to the last row (tiles_y - 1, kernarg @48): the loop's exit test keeps it there anyway, the clamp makes the
            // bound PROVED instead of claimed (GV-ASSUME-COMPUTED: a range claim about a computed value hid a faulting tile walk)
            let tyk0 = b.let_(Op::KernargI32 { offset: 48 });
            let tym1 = b.add_i32(tyk0, Opnd::I32(-1));
            let gyc = b.bind_i32(amdgpu_dsl::varx(vy).min(ev(tym1)).max(0));
            if rast {
                assert!(ring.persistent && clustered, "rast: a persistent cluster launch");
                rast_gx = Some(gx);
                rast_gx0 = Some(gx0);
                let kc = b.let_(Op::AddI32(Opnd::Var(rast_kv.expect("rast counter")), Opnd::I32(0)));
                let txm1 = b.bind_i32((ev(nn) >> 8) - 1);
                let lgty_c = if rastc { Some(b.let_(Op::KernargI32 { offset: 60 })) } else { None };
                let (c, r) = rast_map(&mut b, gx, gx0, gyc, kc, txm1, tym1, lgty_c);
                (c, r, wx, wy)
            } else {
                (gx, gyc, wx, wy)
            }
        } else {
            (gx, gy, wx, wy)
        }
    } else if persistent {
        // tile column w & (TX - 1), first row w >> log2 TX; the row loop opens here and closes after the epilogue
        let wid = b.let_(Op::WorkgroupIdX);
        let lgx = b.let_(Op::KernargI32 { offset: 52 });
        let one = b.c_i32(1);
        let txn = b.let_(Op::ShlI32(Opnd::Val(one), Opnd::Val(lgx)));
        let txm = b.add_i32(txn, Opnd::I32(-1));
        let gxw = b.let_(Op::AndI32(Opnd::Val(wid), Opnd::Val(txm)));
        let gy0 = b.let_(Op::LshrI32(Opnd::Val(wid), Opnd::Val(lgx)));
        // the tile column CLAMPED to TX - 1 (TX = N / BN from kernarg @44): proved, not claimed (GV-ASSUME-COMPUTED)
        let nk = b.let_(Op::KernargI32 { offset: 44 });
        let txk = b.let_(Op::LshrI32(Opnd::Val(nk), Opnd::I32(tile_n.trailing_zeros() as i32)));
        let txk1 = b.add_i32(txk, Opnd::I32(-1));
        let gx = b.bind_i32(ev(gxw).min(ev(txk1)).max(0));
        let mut inits: Vec<(DType, Opnd)> = vec![(DType::I32, Opnd::Val(gy0))];
        if ring.ovl > 0 {
            let z = b.c_i32(0);
            inits.push((DType::I32, Opnd::Val(z)));
            for _ in 0..sh.tn {
                inits.push((DType::I32, Opnd::Val(z)));
            }
            assert!(ring.ovl % 2 == 0 && (ring.ovl as i32) <= sh.tm * sh.tn, "ovl: an even number of kept blocks");
            for _ in 0..(ring.ovl as i32 * 2) {
                let fz = b.let_(Op::FragZero { ty: DType::Frag4 });
                inits.push((DType::Frag4, Opnd::Val(fz)));
            }
        }
        let tc_idx = inits.len();
        if ring.tstamps {
            let z0 = b.c_i32(0);
            inits.push((DType::I32, Opnd::Val(z0)));
        }
        let first_idx = inits.len();
        if ring.carry {
            let one_c = b.c_i32(1);
            inits.push((DType::I32, Opnd::Val(one_c)));
        }
        let lv = b.begin_loop(&inits);
        let vy = lv[0];
        if ring.carry {
            first_var = Some(lv[first_idx]);
        }
        if ring.tstamps {
            tc_var = Some(lv[tc_idx]);
        }
        if ring.ovl > 0 {
            ovl_vars = Some((lv[1], lv[2..2 + sh.tn as usize].to_vec(), lv[2 + sh.tn as usize..].to_vec()));
        }
        persist_var = Some(vy);
        // the tile row CLAMPED to TY - 1 (kernarg @48): the loop's exit test keeps it there, the clamp makes it proved
        let tyk0 = b.let_(Op::KernargI32 { offset: 48 });
        let tym1 = b.add_i32(tyk0, Opnd::I32(-1));
        let gy = b.bind_i32(amdgpu_dsl::varx(vy).min(ev(tym1)).max(0));
        (gx, gy, gx, gy)
    } else if ring.swizzle > 0 {
        assert!(ring.swizzle.is_power_of_two(), "the swizzle group (tile rows) a power of two");
        let lgg = ring.swizzle.trailing_zeros() as i32;
        b.arg("lgx", DType::I32, 52, 4);
        let gx0 = b.let_(Op::WorkgroupIdX);
        let gy0 = b.let_(Op::WorkgroupIdY);
        let lgx = b.let_(Op::KernargI32 { offset: 52 });
        let one = b.c_i32(1);
        let tx = b.let_(Op::ShlI32(Opnd::Val(one), Opnd::Val(lgx)));
        let lin0 = b.mul_i32(gy0, tx);
        let lin = b.add_i32(lin0, gx0);
        let span_lg = b.add_i32(lgx, Opnd::I32(lgg));
        let span = b.let_(Op::ShlI32(Opnd::Val(one), Opnd::Val(span_lg)));
        let spm = b.add_i32(span, Opnd::I32(-1));
        let grp = b.let_(Op::LshrI32(Opnd::Val(lin), Opnd::Val(span_lg)));
        let r = b.let_(Op::AndI32(Opnd::Val(lin), Opnd::Val(spm)));
        let rg = b.let_(Op::AndI32(Opnd::Val(r), Opnd::I32(ring.swizzle as i32 - 1)));
        let rowbase = b.let_(Op::ShlI32(Opnd::Val(grp), Opnd::I32(lgg)));
        let gyw = b.add_i32(rowbase, rg);
        let gxw = b.let_(Op::LshrI32(Opnd::Val(r), Opnd::I32(lgg)));
        // a permutation of the grid's tiles: the remapped tile is CLAMPED into the grid (tile columns N / BN from kernarg @44, tile rows from
        // kernarg @48 = grid y), so the bound is proved, not claimed (GV-ASSUME-COMPUTED)
        b.arg("tiles_y", DType::I32, 48, 4);
        b.ka_is(48, Ext::grid_y());
        let nk = b.let_(Op::KernargI32 { offset: 44 });
        let txk = b.let_(Op::LshrI32(Opnd::Val(nk), Opnd::I32(tile_n.trailing_zeros() as i32)));
        let txk1 = b.add_i32(txk, Opnd::I32(-1));
        let tyk = b.let_(Op::KernargI32 { offset: 48 });
        let tyk1 = b.add_i32(tyk, Opnd::I32(-1));
        let gx = b.bind_i32(ev(gxw).min(ev(txk1)).max(0));
        let gy = b.bind_i32(ev(gyw).min(ev(tyk1)).max(0));
        (gx, gy, gx, gy)
    } else {
        let gx = b.let_(Op::WorkgroupIdX);
        let gy = b.let_(Op::WorkgroupIdY);
        (gx, gy, gx, gy)
    };
    assert!((sh.wn as u32).is_power_of_two(), "wn a power of two");
    let (wi, wj) = match ring.wave_order {
        1 => {
            assert!(sh.wm == 2 && sh.wn == 2, "wave order: a 2 x 2 wave grid");
            let hi = b.let_(Op::LshrI32(Opnd::Val(w), Opnd::I32(1)));
            let x = b.let_(Op::XorI32(Opnd::Val(w), Opnd::Val(hi)));
            (hi, b.let_(Op::AndI32(Opnd::Val(x), Opnd::I32(1))))
        }
        2 => {
            assert!(sh.wm == 2 && sh.wn == 2, "wave order: a 2 x 2 wave grid");
            (b.let_(Op::AndI32(Opnd::Val(w), Opnd::I32(1))), b.let_(Op::LshrI32(Opnd::Val(w), Opnd::I32(1))))
        }
        _ => (b.let_(Op::LshrI32(Opnd::Val(w), Opnd::I32(sh.wn.trailing_zeros() as i32))), b.let_(Op::AndI32(Opnd::Val(w), Opnd::I32(sh.wn - 1)))),
    };
    let m = b.let_(Op::AndI32(Opnd::Val(lane), Opnd::I32(15)));
    let g = b.let_(Op::LshrI32(Opnd::Val(lane), Opnd::I32(4)));
    let row0 = b.mul_i32(wgy, Opnd::I32(tile_m));
    let col0 = b.mul_i32(wgx, Opnd::I32(tile_n));
    // bytes per row: fp4 K / 2, scales K / 32
    let kb = b.let_(Op::LshrI32(Opnd::Val(kk), Opnd::I32(1)));
    let pitch = if ring.pitch { b.let_(Op::KernargI32 { offset: 72 }) } else { kb };
    let ks = b.let_(Op::LshrI32(Opnd::Val(kk), Opnd::I32(5)));
    // cooperative loads: wave w loads rows [w * R / waves, ..) of each tile (R / waves rows)
    let nw = sh.waves();
    assert!(coop || !clustered, "a cluster needs cooperative loads");
    // a cluster multicast is a rendezvous of IDENTICAL requests (the ISA: one wave per workgroup issues the same request with the same mask; the data goes to every requesting workgroup once all have
    // asked): so the workgroups of a cluster row issue the very same slices of the A tile, those of a cluster column the same slices of the B tile, and the slices are per wave only, as without a cluster
    assert!(!ring.roles || (coop && nw == 4), "wave roles: 4 cooperative waves");
    let div = if ring.roles { 2 } else if coop { nw } else { 1 };   // roles: the two waves of a role split each of its tiles
    assert!(bm % div == 0 && bn % div == 0, "the tile splits evenly over the waves");
    let (rpa, rpb) = (bm / div, bn / div);
    // the wave id is wave-uniform: read it into an SGPR so the slice offsets and descriptors stay scalar
    let wid = b.let_(Op::ReadFirstLane(Opnd::Val(w)));
    let wsl = if ring.roles { b.let_(Op::AndI32(Opnd::Val(wid), Opnd::I32(1))) } else if coop { wid } else { b.c_i32(0) };   // the wave's index inside its role
    let leader = b.bind_cond(ev(wid).eq(0));
    let rowa_w = b.mul_i32(wsl, Opnd::I32(rpa));
    let rowb_w = b.mul_i32(wsl, Opnd::I32(rpb));
    // `_op1`: one tensor operation per wave: the origins are the role's WHOLE tile origins (no per-wave slice row offset)
    let op1 = name.contains("_op1");
    let (rowa_o, rowb_o) = if op1 { (b.c_i32(0), b.c_i32(0)) } else { (rowa_w, rowb_w) };
    let (org_a, org_b) = if ring.swap { (col0, row0) } else { (row0, col0) };   // the global row origin of the A / B operand tile
    let row0w = b.add_i32(org_a, rowa_o);
    let col0w = b.add_i32(org_b, rowb_o);
    let a_org = b.mul_i32(row0w, pitch);
    let b_org = b.mul_i32(col0w, pitch);
    let sa_org = b.mul_i32(row0w, ks);
    let sb_org = b.mul_i32(col0w, ks);
    // split-K: split s (grid z) starts at K element s K / S: + s K / 2S bytes of every fp4 row, + s K / 32 S bytes of every scale row
    let lgs = (splitk.max(1) as u32).trailing_zeros() as i32;
    let ksplit = if splitk > 0 { b.let_(Op::LshrI32(Opnd::Val(kk), Opnd::I32(lgs))) } else { kk };
    let (a_org, b_org, sa_org, sb_org) = if splitk > 0 {
        let sz = b.let_(Op::WorkgroupIdZ);
        let kb0 = b.bind_i32(ev(sz) * (ev(ksplit) >> 1));
        let ks0 = b.bind_i32(ev(sz) * (ev(ksplit) >> 5));
        (b.add_i32(a_org, kb0), b.add_i32(b_org, kb0), b.add_i32(sa_org, ks0), b.add_i32(sb_org, ks0))
    } else {
        (a_org, b_org, sa_org, sb_org)
    };
    let wl = [
        b.mul_i32(rowa_w, Opnd::I32(row_l)),
        b.mul_i32(rowb_w, Opnd::I32(row_l_b)),
        b.mul_i32(rowa_w, Opnd::I32(4 * sh.ks)),
        b.mul_i32(rowb_w, Opnd::I32(4 * sh.ks)),
    ];
    // per-lane LDS offsets inside a slot: the wave's first row of A / B + the lane's row m, 16 h bytes into the 64-byte row; scale rows
    let h16 = b.let_(Op::ShlI32(Opnd::Val(g), Opnd::I32(4)));
    let a_row = b.let_(Op::MulI32(Opnd::Val(wi), Opnd::I32(sh.tm * 32)));
    let a_row_m = b.add_i32(a_row, m);
    let a_row_m = if ring.perm() {
        // the permuted operand row of (lane m, half 0): m & 7 + 16 (m >> 3)
        let lo = b.let_(Op::AndI32(Opnd::Val(m), Opnd::I32(7)));
        let hi = b.let_(Op::LshrI32(Opnd::Val(m), Opnd::I32(3)));
        let hi16 = b.let_(Op::ShlI32(Opnd::Val(hi), Opnd::I32(4)));
        let pm = b.add_i32(lo, hi16);
        b.add_i32(a_row, pm)
    } else {
        a_row_m
    };
    let abase = b.mul_i32(a_row_m, Opnd::I32(row_l));
    let abase = b.add_i32(abase, h16);
    let abase = if ring.pre3 {
        // group base (a_row / 16 x 4096) + the lane's 16-byte row slot m x 16 + its chunk parity g x 256
        let gb = b.mul_i32(wi, Opnd::I32(sh.tm * 2 * 1024 * sh.ks));
        let g256 = b.let_(Op::ShlI32(Opnd::Val(g), Opnd::I32(8)));
        let m16 = b.let_(Op::ShlI32(Opnd::Val(m), Opnd::I32(4)));
        let x = b.add_i32(gb, m16);
        b.add_i32(x, g256)
    } else {
        abase
    };
    let b_row = b.let_(Op::MulI32(Opnd::Val(wj), Opnd::I32(sh.tn * 16)));
    let b_row_m = b.add_i32(b_row, m);
    let bbase = b.mul_i32(b_row_m, Opnd::I32(row_l_b));
    let bbase = b.add_i32(bbase, h16);
    // _padp: the odd rows of a pair sit at 128 + 272 k, not 136 + 272 k: the lane's row (the wave's rows are even) corrects by 8 (m & 1)
    let bbase = if padp {
        // (non-negative terms, so that the tile bounds are provable): the pair (r >> 1) x 272 + the odd row 128 + the lane's 16-byte slot
        let rp = b.let_(Op::LshrI32(Opnd::Val(b_row_m), Opnd::I32(1)));
        let rp272 = b.mul_i32(rp, Opnd::I32(272));
        let m1 = b.let_(Op::AndI32(Opnd::Val(m), Opnd::I32(1)));
        let m128 = b.let_(Op::ShlI32(Opnd::Val(m1), Opnd::I32(7)));
        let x = b.add_i32(rp272, m128);
        b.add_i32(x, h16)
    } else {
        bbase
    };
    let bbase = if ring.pre3 && !ring.b_rowmajor {
        let gb = b.mul_i32(wj, Opnd::I32(sh.tn * 1024 * sh.ks));
        let m16 = b.let_(Op::ShlI32(Opnd::Val(m), Opnd::I32(4)));
        let g256 = b.let_(Op::ShlI32(Opnd::Val(g), Opnd::I32(8)));
        let x = b.add_i32(gb, m16);
        b.add_i32(x, g256)
    } else {
        bbase
    };
    let a_row_l = if ring.perm() {
        // the scale row of operand row r = lane: the B-matrix row with bits 3 and 4 of r exchanged
        let lo = b.let_(Op::AndI32(Opnd::Val(lane), Opnd::I32(7)));
        let b3 = b.let_(Op::AndI32(Opnd::Val(lane), Opnd::I32(8)));
        let b4 = b.let_(Op::AndI32(Opnd::Val(lane), Opnd::I32(16)));
        let b3s = b.let_(Op::ShlI32(Opnd::Val(b3), Opnd::I32(1)));
        let b4s = b.let_(Op::LshrI32(Opnd::Val(b4), Opnd::I32(1)));
        let p1 = b.add_i32(lo, b3s);
        let p2 = b.add_i32(p1, b4s);
        b.add_i32(a_row, p2)
    } else {
        b.add_i32(a_row, lane)
    };
    // scale row offsets: row * 4 ks bytes, or (preshuffled; the wave's first row a multiple of 32) the row block's 128 ks bytes + 4 per row
    let (sabase, sbbase) = if ring.scale_shuf {
        let ab = b.mul_i32(a_row, Opnd::I32(4 * sh.ks));
        let l4 = b.let_(Op::ShlI32(Opnd::Val(lane), Opnd::I32(2)));
        let sa_ = b.add_i32(ab, l4);
        let bb = b.mul_i32(b_row, Opnd::I32(4 * sh.ks));
        // ROW1 on the shuffled layout: lanes 0 .. 15 / 16 .. 31 are the two 16-row halves of the 32-row block (one contiguous 128-byte line per sub-step)
        let m4 = if ring.row1 { l4 } else { b.let_(Op::ShlI32(Opnd::Val(m), Opnd::I32(2))) };
        let sb_ = b.add_i32(bb, m4);
        (sa_, sb_)
    } else {
        (b.mul_i32(a_row_l, Opnd::I32(4 * sh.ks)), {
            // ROW1: the lane group g reads the scale row of the odd fragment of the pair (rows + 16 g)
            let rm = if ring.row1 {
                let g16 = b.let_(Op::ShlI32(Opnd::Val(g), Opnd::I32(4)));
                b.add_i32(b_row_m, g16)
            } else {
                b_row_m
            };
            b.mul_i32(rm, Opnd::I32(4 * sh.ks))
        })
    };
    // descriptor group 1 of the four tensors: [rows][K / 2] bytes (tile 64 bytes x rows), scales [rows][K / 128] dwords (tile 1 dword x rows)
    let g1 = |b: &mut FnBuilder, base: ValueId, org: ValueId, esz: u8, dim0: Opnd, rows: i32, stride: Opnd, t0: u16, mask: Option<Opnd>, pad: Option<(u16, u16)>| -> ValueId {
        let tile = TensorTile { data_size: esz, tensor_dim: [dim0, Opnd::I32(rows)], stride0: stride, tile: [t0, rows as u16], pad, wg_mask: 0 };
        let z = b.add_i32(org, Opnd::I32(0));
        b.tensor_desc_2d_m(&tile, Opnd::Val(base), Opnd::Val(z), Opnd::I32(0), mask).1
    };
    // multicast masks (bit = the flat cluster-local workgroup index, x fastest): the A tile goes to the workgroups of this cluster row, the B tile to those of this cluster column
    let (mask_row, mask_col) = if clustered {
        let ysh = b.mul_i32(wg_y, Opnd::I32(cx));
        let rowbits = b.let_(Op::ShlI32(Opnd::I32((1 << cx) - 1), Opnd::Val(ysh)));
        let colpat: i32 = (0..cy).map(|j| 1 << (j * cx)).sum();
        let colbits = b.let_(Op::ShlI32(Opnd::I32(colpat), Opnd::Val(wg_x)));
        let ra_ = b.let_(Op::AndI32(Opnd::Val(rowbits), Opnd::I32(0xffff)));
        let rb_ = b.let_(Op::AndI32(Opnd::Val(colbits), Opnd::I32(0xffff)));
        (Some(Opnd::Val(ra_)), Some(Opnd::Val(rb_)))
    } else {
        (None, None)
    };
    // swap: the A ring holds the B matrix (shared along the cluster column) and the B ring the A matrix (shared along the cluster row)
    let (mask_row, mask_col) = if ring.swap { (mask_col, mask_row) } else { (mask_row, mask_col) };
    let k128 = b.let_(Op::LshrI32(Opnd::Val(kk), Opnd::I32(7)));
    let rpad = (row_pad > 0).then(|| if padp { ((32 * sh.ks) as u16, 4u16) } else { ((16 * sh.ks) as u16, (row_pad / 4) as u16) });
    let defer_g1_role = ring.roles && !op1 && ring.pre3 && ring.scale_shuf;
    let (g1a, g1b) = if defer_g1_role {
        (pa, pb)
    } else if ring.pre3 && ring.b_rowmajor {
        let p16 = b.mul_i32(pitch, Opnd::I32(16));
        let slice = 64 * sh.ks * 16;
        (
            g1(&mut b, pa, a_org, 1, Opnd::I32(slice), rpa / 16, Opnd::Val(p16), slice as u16, mask_row, None),
            g1(&mut b, pb, b_org, 1, Opnd::I32(64 * sh.ks), rpb, Opnd::Val(pitch), (64 * sh.ks) as u16, mask_col, rpad),
        )
    } else if ring.pre3 {
        // 16-row groups: one tensor row = the 4096 bytes of a stage slice of a group (16 rows x 16 chunks x 16 bytes), the stride between groups 16 pitches
        let p16 = b.mul_i32(pitch, Opnd::I32(16));
        let slice = 64 * sh.ks * 16;
        (
            g1(&mut b, pa, a_org, 1, Opnd::I32(slice), rpa / 16, Opnd::Val(p16), slice as u16, mask_row, None),
            g1(&mut b, pb, b_org, 1, Opnd::I32(slice), rpb / 16, Opnd::Val(p16), slice as u16, mask_col, None),
        )
    } else {
        (
            g1(&mut b, pa, a_org, 1, Opnd::I32(64 * sh.ks), rpa, Opnd::Val(pitch), (64 * sh.ks) as u16, mask_row, rpad),
            g1(&mut b, pb, b_org, 1, Opnd::I32(64 * sh.ks), rpb, Opnd::Val(pitch), (64 * sh.ks) as u16, mask_col, rpad),
        )
    };
    // `_hreqb` / `_hreq2`: the ring B (the activations in the swapped bf16 kernels) / both rings are loaded by two half-row TDMs (128-byte requests)
    let half_pad = Some(((8 * sh.ks) as u16, ((row_pad + 32 * sh.ks) / 4) as u16));
    let hreq_b = name.contains("_hreqb") || name.contains("_hreq2");
    let hreq_a = name.contains("_hreq2");
    assert!(!(hreq_a || hreq_b) || (!ring.pre3 && row_pad > 0), "hreq: row-major padded rings");
    let g1a_h = if hreq_a { Some(g1(&mut b, pa, a_org, 1, Opnd::I32(64 * sh.ks), rpa, Opnd::Val(pitch), (32 * sh.ks) as u16, mask_row, half_pad)) } else { None };
    let g1b_h = if hreq_b { Some(g1(&mut b, pb, b_org, 1, Opnd::I32(64 * sh.ks), rpb, Opnd::Val(pitch), (32 * sh.ks) as u16, mask_col, half_pad)) } else { None };
    let (g1sa, g1sb) = if defer_g1_role {
        (psa, psb)
    } else if ring.scale_shuf {
        // preshuffled scales: rows of a 32-row block are K / 4 dwords (K / 128 tiles of 32 dwords); the slice is rows / 32 of them, 32 ks
        // dwords each
        assert!(rpa % 32 == 0 && rpb % 32 == 0, "the scale slices are whole 32-row blocks");
        let k4 = b.let_(Op::LshrI32(Opnd::Val(kk), Opnd::I32(2)));
        (
            g1(&mut b, psa, sa_org, 4, Opnd::I32(32 * sh.ks), rpa / 32, Opnd::Val(k4), (32 * sh.ks) as u16, mask_row, None),
            g1(&mut b, psb, sb_org, 4, Opnd::I32(32 * sh.ks), rpb / 32, Opnd::Val(k4), (32 * sh.ks) as u16, mask_col, None),
        )
    } else {
        (
            g1(&mut b, psa, sa_org, 4, Opnd::I32(sh.ks), rpa, Opnd::Val(k128), sh.ks as u16, mask_row, None),
            g1(&mut b, psb, sb_org, 4, Opnd::I32(sh.ks), rpb, Opnd::Val(k128), sh.ks as u16, mask_col, None),
        )
    };
    let lgk = 7 + sh.ks.trailing_zeros() as i32;   // K elements per slot: 128 ks
    assert!(sh.ks.count_ones() == 1, "ks a power of two");
    let nkv = b.bind_i32(ev(ksplit).lshr(lgk));
    let kdiv = 128 * sh.ks as i64 * splitk.max(1) as i64;
    if splitk > 0 {
        b.assume_trusted(nkv, Ext::c(1), Ext::ka(40).ceil_div(kdiv), "nkv = K / (128 ks S) >= 1 (a K that is a multiple of the slot's K times the split count)");
    } else {
        b.assume_trusted(nkv, Ext::c(1), Ext::ka(40).ceil_div(kdiv), "nkv = K / (128 ks) >= 1 (a K that is a multiple of the slot's K)");
    }
    let mut pipe = Pipeline::new(Cadence::OneWindow, nkv, ksplit, 128 * sh.ks, Ext::ka(40).ceil_div(kdiv));
    pipe.slots = ring.slots;
    pipe.lazy_prologue = ring.lazy;
    pipe.carry = ring.carry;
    pipe.nobar = name.contains("_nobar") || name.contains("_xpipe");
    pipe.pair = name.contains("_xpipe2");
    pipe.bound_slot = ring.slots > 5;
    pipe.dov = name.contains("_dov");
    assert!(!ring.carry || ring.rcarry || (persistent && ring.slots == 2 && epi_carry_ok(ring.epilogue_lds) && (ring.epilogue_lds != 0 || (ring.dstore && sh.bf16))), "carry: persistent, 2 slots, the staged f32 (epilogue 2) or swap + bf16 (epilogue 3) epilogue");
    let (pa, pb, psa, psb, a_org, b_org, sa_org, sb_org) = if hoist_base {
        let base = |b: &mut FnBuilder, p: ValueId, o: ValueId| b.let_(Op::PtrAdd { base: Opnd::Val(p), byte_off: Opnd::Val(o) });
        let z = b.let_(Op::ConstI32(0));
        (base(&mut b, pa, a_org), base(&mut b, pb, b_org), base(&mut b, psa, sa_org), base(&mut b, psb, sb_org), z, z, z, z)
    } else {
        (pa, pb, psa, psb, a_org, b_org, sa_org, sb_org)
    };
    // carry mode: the next tile's operand origins (its row clamped to the last tile row: the tile after the last one is staged but never used; the loop exit drains it) and the first-tile condition
    let mut next_live_c: Option<ValueId> = None;
    let carry_next: Option<[ValueId; 4]> = if ring.carry {
        let vy = persist_var.expect("carry: persistent");
        let ystep_c = b.let_(Op::KernargI32 { offset: 56 });
        let tyk_c = b.let_(Op::KernargI32 { offset: 48 });
        let nyr = b.bind_i32(amdgpu_dsl::varx(vy) + ev(ystep_c));
        let lastr = b.bind_i32(ev(tyk_c) - 1);
        next_live_c = Some(b.bind_cond(ev(nyr).lt(ev(tyk_c))));
        let mn = b.let_(Op::MinI32(Opnd::Val(nyr), Opnd::Val(lastr)));
        let gyn = b.bind_i32(ev(mn).max(0));
        // rast: the next tile's column differs too (the plain walk keeps the column)
        let (rown, coln) = if rast {
            let kvv = rast_kv.expect("rast counter");
            let lgx_n = b_lgx(&mut b);
            let lgg_n = b.bind_i32(amdgpu_dsl::I32::c(8) - ev(lgx_n));
            let nrm1 = b.bind_i32((ev(tyk_c) >> ev(lgg_n)) - 1);
            let kn = b.bind_i32((amdgpu_dsl::varx(kvv) + 1).min(ev(nrm1)));
            let (cn, rn) = {
                let tym1_n = b.bind_i32(ev(tyk_c) - 1);
                let txm1_n = b.bind_i32((ev(nn) >> 8) - 1);
                let lgty_n = if rastc { Some(b.let_(Op::KernargI32 { offset: 60 })) } else { None };
                rast_map(&mut b, rast_gx.expect("rast"), rast_gx0.expect("rast"), gyn, kn, txm1_n, tym1_n, lgty_n)
            };
            (rn, Some(cn))
        } else {
            (gyn, None)
        };
        let row0n = b.mul_i32(rown, Opnd::I32(tile_m));
        let col0n = coln.map(|c| b.mul_i32(c, Opnd::I32(tile_n)));
        if ring.swap {
            // swap: the B ring holds the A matrix (the tile row varies), the A ring keeps the tile column's B-matrix rows
            let row0wn = b.add_i32(row0n, rowb_o);
            let b_n = b.mul_i32(row0wn, pitch);
            let sb_n = b.mul_i32(row0wn, ks);
            let (a_n, sa_n) = match col0n {
                Some(c0) => {
                    let c0w = b.add_i32(c0, rowa_o);
                    (b.mul_i32(c0w, pitch), b.mul_i32(c0w, ks))
                }
                None => (a_org, sa_org),
            };
            Some([a_n, b_n, sa_n, sb_n])
        } else {
            let row0wn = b.add_i32(row0n, rowa_o);
            let a_n = b.mul_i32(row0wn, pitch);
            let sa_n = b.mul_i32(row0wn, ks);
            let (b_n, sb_n) = match col0n {
                Some(c0) => {
                    let c0w = b.add_i32(c0, rowb_o);
                    (b.mul_i32(c0w, pitch), b.mul_i32(c0w, ks))
                }
                None => (b_org, sb_org),
            };
            Some([a_n, b_n, sa_n, sb_n])
        }
    } else {
        None
    };
    let first_cond: Option<ValueId> = first_var.map(|fv| b.bind_cond(amdgpu_dsl::varx(fv).eq(1)));
    if ring.stagger > 0 {
        let par = b.let_(Op::XorI32(Opnd::Val(wgx), Opnd::Val(wgy)));
        let odd = b.let_(Op::AndI32(Opnd::Val(par), Opnd::I32(1)));
        let c = b.bind_cond(ev(odd).eq(1));
        b.begin_if(c);
        b.sleep(ring.stagger as u32);
        b.end_if();
    }
    if ring.iprefetch > 0 {
        let pc = b.get_pc();
        let zero = b.c_i32(0);
        for k in 0..ring.iprefetch as u32 {
            b.prefetch_inst_len(pc, k * 4096, zero, 31);
        }
    }
    if clustered {
        if name.contains("_dov") && first_cond.is_some() {
            // drain overlap: the later tiles are protected by the barrier of window 0 (after the drain of the previous tile's stores)
            b.begin_if(Opnd::Val(first_cond.unwrap()));
            b.cluster_barrier();
            b.end_if();
        } else {
            b.cluster_barrier();   // every workgroup of the cluster is resident before anyone multicasts into its LDS
        }
    }

    let ovl_ctx = ovl_vars.as_ref().map(|(hp, ptrs, prev)| amdgpu_stage::gemm::tdm_f4::Ovl { ptrs: ptrs.clone(), hp: *hp, prev: prev.clone(), groups: ring.ovl as i32 / 2, burst: ring.ovl_burst });
    // `_op1`: one tensor operation per wave per stage: the whole operand tile on the role's wave 0, the whole scale tile on its wave 1 (full-tile group-1 descriptors; origins = the wave's origin minus its slice offset)
    let g1f: [Option<ValueId>; 4] = if op1 {
        assert!(ring.roles && !ring.b_rowmajor && splitk == 0 && !hreq_a && !hreq_b, "op1: the role-split, non-split-K kernels (row-major rings or both rings in 16 x 16-byte tiles)");
        let (ga, gb_) = if ring.pre3 {
            // both rings in tiles: one tensor row = the stage slice of a 16-row group, the whole operand tile = 2 x the rows of a wave's half
            let p16 = b.mul_i32(pitch, Opnd::I32(16));
            let slice = 64 * sh.ks * 16;
            (
                g1(&mut b, pa, a_org, 1, Opnd::I32(slice), rpa * 2 / 16, Opnd::Val(p16), slice as u16, mask_row, None),
                g1(&mut b, pb, b_org, 1, Opnd::I32(slice), rpb * 2 / 16, Opnd::Val(p16), slice as u16, mask_col, None),
            )
        } else {
            (
                g1(&mut b, pa, a_org, 1, Opnd::I32(64 * sh.ks), rpa * 2, Opnd::Val(pitch), (64 * sh.ks) as u16, mask_row, rpad),
                g1(&mut b, pb, b_org, 1, Opnd::I32(64 * sh.ks), rpb * 2, Opnd::Val(pitch), (64 * sh.ks) as u16, mask_col, rpad),
            )
        };
        let (gsa, gsb) = if ring.scale_shuf {
            let k4 = b.let_(Op::LshrI32(Opnd::Val(kk), Opnd::I32(2)));
            (
                g1(&mut b, psa, sa_org, 4, Opnd::I32(32 * sh.ks), rpa * 2 / 32, Opnd::Val(k4), (32 * sh.ks) as u16, mask_row, None),
                g1(&mut b, psb, sb_org, 4, Opnd::I32(32 * sh.ks), rpb * 2 / 32, Opnd::Val(k4), (32 * sh.ks) as u16, mask_col, None),
            )
        } else {
            (
                g1(&mut b, psa, sa_org, 4, Opnd::I32(sh.ks), rpa * 2, Opnd::Val(k128), sh.ks as u16, mask_row, None),
                g1(&mut b, psb, sb_org, 4, Opnd::I32(sh.ks), rpb * 2, Opnd::Val(k128), sh.ks as u16, mask_col, None),
            )
        };
        [Some(ga), Some(gb_), Some(gsa), Some(gsb)]
    } else {
        [None; 4]
    };
    let org_off: [ValueId; 4] = [rowa_w; 4];   // (unused: the origins are already whole-tile)
    let mut emit = |b: &mut FnBuilder, role: Role| {
        let (g1a, g1b, g1sa, g1sb) = if defer_g1_role {
            let p16 = b.mul_i32(pitch, Opnd::I32(16));
            let slice = 64 * sh.ks * 16;
            let k4 = b.let_(Op::LshrI32(Opnd::Val(kk), Opnd::I32(2)));
            match role {
                Role::A => {
                    let ga = g1(b, pa, a_org, 1, Opnd::I32(slice), rpa / 16, Opnd::Val(p16), slice as u16, mask_row, None);
                    let gsa = g1(b, psa, sa_org, 4, Opnd::I32(32 * sh.ks), rpa / 32, Opnd::Val(k4), (32 * sh.ks) as u16, mask_row, None);
                    (ga, ga, gsa, gsa)
                }
                _ => {
                    let gb = if ring.b_rowmajor {
                        g1(b, pb, b_org, 1, Opnd::I32(64 * sh.ks), rpb, Opnd::Val(pitch), (64 * sh.ks) as u16, mask_col, rpad)
                    } else {
                        g1(b, pb, b_org, 1, Opnd::I32(slice), rpb / 16, Opnd::Val(p16), slice as u16, mask_col, None)
                    };
                    let gsb = g1(b, psb, sb_org, 4, Opnd::I32(32 * sh.ks), rpb / 32, Opnd::Val(k4), (32 * sh.ks) as u16, mask_col, None);
                    (gb, gb, gsb, gsb)
                }
            }
        } else {
            (g1a, g1b, g1sa, g1sb)
        };
        let mut body = TdmF4Body { sh, a: ra.clone(), b: rb.clone(), sa: rsa.clone(), sb: rsb.clone(), pa, pb, psa, psb, a_org, b_org, sa_org, sb_org, g1a, g1a_h, g1b_h, g1b, g1sa, g1sb, abase, bbase, sabase, sbbase, wl, acc: Vec::new(), steady: false, leader, depth: 3, roles: ring.roles, stamps: ring.stamps, nopf: ring.nopf, hoist: ring.hoist, nowin: ring.nowin, ahead2: ring.ahead2, defer: name.contains("_defer"), natural: ring.natural, zc: name.contains("_zc"), zc_first: false, tdm_hoist: name.contains("_tdmh"), thv: name.contains("_thv"), disc: if name.contains("_dsc2") { 2 } else if name.contains("_dsc1") { 1 } else { 0 }, op1, op1m: name.contains("_op1m"), xmut_wait: name.contains("_xmutwait"), wsel: Opnd::Val(wsl), org_off, g1f, pending: None, dov: name.contains("_dov"), pre3: ring.pre3, pre3b: ring.pre3 && !ring.b_rowmajor, row1: ring.row1, xpipe: name.contains("_xpipe"), xbub: name.contains("_xbub"), spread: name.contains("_spread"), spread_ord: name.contains("_spreadord"), vloop: name.contains("_vloop"), vipf: name.contains("_vipf"), vnocarry2: name.contains("_vnocarry2"), sp3: name.contains("_sp3"), vfour: name.contains("_vfour"), vburst: name.contains("_vburst"), skew: name.contains("_skew"), vrg: name.contains("_vrg"), vrg_mode: if name.contains("_vrgy") { 1 } else if name.contains("_vrgx") { 2 } else { 0 }, tdmq: name.find("_tdmq").map(|p| name[p + 5..].chars().take_while(|c| c.is_ascii_digit()).collect::<String>().parse::<i32>().unwrap_or(16)).unwrap_or(-1), pending_q: None, jit0: name.find("_jit").map(|p| name[p + 4..].chars().take_while(|c| c.is_ascii_digit()).collect::<String>().parse::<i32>().unwrap_or(6)).unwrap_or(-1), scw: name.contains("_scw"), scf: name.contains("_scf"), abl_l: name.contains("_abll"), role_b: false, vlite: name.contains("_vlite"), rcarry: ring.rcarry, xnocopy: name.contains("_xnocopy"), xnowmma: name.contains("_xnowmma"), xnoload: name.contains("_xnoload"), xpair: name.contains("_xpipe2"), xpar: 2, xnext: Vec::new(), xvars: Vec::new(), noscale: name.contains("_noscale"), wsc: name.contains("_wsc"), krot: None, th_data: name_th(name).0, th_scale: name_th(name).1, wmma_order: if name.contains("_ord1") { 1 } else if name.contains("_ord2") { 2 } else if name.contains("_ord3") { 3 } else if name.contains("_ord4") { 4 } else { 0 }, dov_stores: if name.contains("_bf16") { 128 / (if name.contains("_cw128") { 128 } else if name.contains("_cw64") { 64 } else { 32 }) } else { sh.tm }, first_win: None, slot_bases: Vec::new(), slot_bases_y: Vec::new(), ovl: ovl_ctx.clone(), pc_c: pc, perm: ring.perm(), stamp_vars: Vec::new(), st_t1: None, st_t2: None, carry: ring.carry, first_tile: first_cond, next_orgs: carry_next, next_live: next_live_c, row_pad, scale_shuf: ring.scale_shuf };
        if name.contains("_krot") && clustered {
            // per-cluster K start: cid = (3 x cluster column + cluster row) & 3, rot = cid x (K / 2048) x 512 K elements (a whole number of 512-K slots below K)
            let (cxid, cyid) = cl_ids.expect("cluster ids");
            let c3 = b.mul_i32(cxid, Opnd::I32(3));
            let cs = b.add_i32(c3, cyid);
            let cid = b.let_(Op::AndI32(Opnd::Val(cs), Opnd::I32(3)));
            let kq = b.let_(Op::LshrI32(Opnd::Val(kk), Opnd::I32(11)));
            let kq9 = b.let_(Op::ShlI32(Opnd::Val(kq), Opnd::I32(9)));
            let rot = b.mul_i32(cid, Opnd::Val(kq9));
            body.krot = Some((rot, kk));
        }
        if name.contains("_static") {   // opt-in: measured neutral to -4 % in mode 0, no gain in mode 2
            let sbg = name.contains("_sbg");
            for k in 0..ring.slots as i32 {
                let sl = SlotIdx::new(k, 0);
                let va = b.bind_i32(ra.at(&sl).base() + ev(abase));
                let vb = b.bind_i32(rb.at(&sl).base() + ev(bbase));
                let vsa = b.bind_i32(rsa.at(&sl).base() + ev(sabase));
                let vsb = b.bind_i32(rsb.at(&sl).base() + ev(sbbase));
                if sbg {
                    for v in [va, vb, vsa, vsb] {
                        b.reg_group(amdgpu_dsl::RegRef::Val(v), 2);
                    }
                    let vay = b.let_(Op::MinI32(Opnd::Val(va), Opnd::Val(va)));
                    let vby = b.let_(Op::MinI32(Opnd::Val(vb), Opnd::Val(vb)));
                    let vsay = b.let_(Op::MinI32(Opnd::Val(vsa), Opnd::Val(vsa)));
                    let vsby = b.let_(Op::MinI32(Opnd::Val(vsb), Opnd::Val(vsb)));
                    for v in [vay, vby, vsay, vsby] {
                        b.reg_group(amdgpu_dsl::RegRef::Val(v), 1);
                    }
                    body.slot_bases_y.push([vay, vby, vsay, vsby]);
                }
                body.slot_bases.push([va, vb, vsa, vsb]);
            }
        }
        let ts_a = if ring.tstamps { Some(cyc_now(b)) } else { None };
        if name.contains("_vloop") {
            body.vloop(b, role, nkv, Ext::ka(40).ceil_div(kdiv));
        } else {
            pipe.run(b, role, &mut body);
        }
        let ts_b = if ring.tstamps { Some(cyc_now(b)) } else { None };
        let t_post = if ring.stamps {
            let c = b.shader_cycles();
            Some(b.let_(Op::PtrLo(Opnd::Val(c))))
        } else {
            None
        };
        if ring.stamps {
            // the per-wave record: [tile row][tile column & 63][wave] x 32 bytes of the debug buffer (the host keeps N / BN <= 64)
            let gxm = b.let_(Op::AndI32(Opnd::Val(wgx), Opnd::I32(63)));
            let wgl = b.bind_i32(ev(wgy) * 64 + ev(gxm));
            let rec = b.bind_i32(((ev(wgl) << 2) + ev(w)) * 64);
            for (k, var) in body.stamp_vars.clone().iter().take(4).enumerate() {
                let v = b.let_(Op::AddI32(Opnd::Var(*var), Opnd::I32(0)));
                b.stamp_store(Opnd::Val(pdbg), Opnd::Val(rec), k as u32, v);
            }
            let it = b.let_(Op::AddI32(Opnd::Val(nkv), Opnd::I32(-1)));
            b.stamp_store(Opnd::Val(pdbg), Opnd::Val(rec), 4, it);
        }
        if persistent {
            // the next tile's first stage overwrites slot 0: every wave has finished reading the last window first
            b.wait_lds(0);
            b.barrier();
        }
        if splitk > 0 {
            // split-K: publish this wave's partial block, take a ticket; the wave holding the last of the S tickets sums the partials and
            // stores C (f32, lane (m, g): column m of the 16-column block, rows 8 g + v / 16 + 8 g + v - 8 of the 32-row block)
            let wbytes = sh.tm * sh.tn * 2048;
            let lgtn = (tile_n as u32).trailing_zeros() as i32;
            let txs = b.let_(Op::LshrI32(Opnd::Val(nn), Opnd::I32(lgtn)));
            let tile_lin = b.bind_i32(ev(wgy) * ev(txs) + ev(wgx));
            let sz = b.let_(Op::WorkgroupIdZ);
            let pws = b.let_(Op::KernargPtr { offset: 80 });
            let wso = b.bind_i32(((ev(tile_lin) * splitk + ev(sz)) * 4 + ev(wid)) * wbytes + ev(lane) * 16);
            let pw = b.let_(Op::PtrAdd { base: Opnd::Val(pws), byte_off: Opnd::Val(wso) });
            let nblk = (sh.tm * sh.tn) as usize;
            b.buf_produce("ws", sz);
            // write-through dword stores (device scope): the release then needs no L2 write-back (`fence_release_lite`)
            for blk in 0..nblk {
                for q in 0..4u8 {
                    for e in 0..4u8 {
                        let v = b.frag_slice(Opnd::Var(body.acc[blk]), 4 * q + e, 1);
                        let v = b.bitcast_f32(v);
                        b.store_f32_wt(pw, ((blk as u32 * 4 + q as u32) * 512 + 4 * e as u32) as u32, v);
                    }
                }
            }
            b.tile_end();
            b.fence_release_lite();
            let pctr0 = b.let_(Op::KernargPtr { offset: 88 });
            let co = b.bind_i32((ev(tile_lin) * 4 + ev(wid)) * 4);
            let pctr = b.let_(Op::PtrAdd { base: Opnd::Val(pctr0), byte_off: Opnd::Val(co) });
            let one = b.c_i32(1);
            let old = b.atomic_add_u32(pctr, 0, Opnd::Val(one));
            let is_last = b.cmp(amdgpu_dsl::CmpPred::Ge, amdgpu_dsl::CmpTy::I32, old, Opnd::I32(splitk * 32 - 1));
            let any = b.any_lane(is_last);
            b.begin_if(Opnd::Val(any));
            b.fence_acquire_lite();
            let zr = b.c_i32(0);
            b.store_global(pctr, 0, zr, MemTy::B32, false);
            // the sums: every split's loads issued first (one memory latency, not S), then summed in split order (deterministic)
            let mut allp: Vec<Vec<Vec<ValueId>>> = Vec::new();
            for s in 0..splitk {
                let wso2 = b.bind_i32(((ev(tile_lin) * splitk + s) * 4 + ev(wid)) * wbytes + ev(lane) * 16);
                let pw2 = b.let_(Op::PtrAdd { base: Opnd::Val(pws), byte_off: Opnd::Val(wso2) });
                let sc = b.c_i32(s);
                b.buf_consume("ws", sc);
                // coherent (sc1) dword loads: the write-through partials of the other work-groups (the lite acquire has no invalidate)
                let parts: Vec<Vec<ValueId>> = (0..nblk)
                    .map(|blk| (0..16u32).map(|v| b.let_(Op::LoadF32Coherent { base: Opnd::Val(pw2), byte_off: (blk as u32 * 4 + v / 4) * 512 + 4 * (v % 4) })).collect())
                    .collect();
                b.tile_end();
                allp.push(parts);
            }
            let mut sums: Vec<Vec<ValueId>> = allp[0].clone();
            for s in 1..splitk as usize {
                for blk in 0..nblk {
                    for v in 0..16usize {
                        sums[blk][v] = b.add_f32(sums[blk][v], allp[s][blk][v]);
                    }
                }
            }
            let row_bytes = b.let_(Op::ShlI32(Opnd::Val(nn), Opnd::I32(2)));
            for i in 0..sh.tm {
                for j in 0..sh.tn {
                    let blk = (i * sh.tn + j) as usize;
                    let r0 = b.bind_i32(ev(row0) + ev(wi) * (sh.tm * 32) + i * 32 + ev(g) * 8);
                    let c0 = b.bind_i32(ev(col0) + ev(wj) * (sh.tn * 16) + j * 16 + ev(m));
                    let off = b.bind_i32(ev(r0) * ev(row_bytes) + ev(c0) * 4);
                    let p = b.let_(Op::PtrAdd { base: Opnd::Val(pc), byte_off: Opnd::Val(off) });
                    for v in 0..16i32 {
                        let rr = if v < 8 { v } else { v + 8 };
                        let o = b.bind_i32(ev(row_bytes) * rr);
                        let pv = b.let_(Op::PtrAdd { base: Opnd::Val(p), byte_off: Opnd::Val(o) });
                        b.store_global(pv, 0, sums[blk][v as usize], MemTy::B32, false);
                    }
                }
            }
            b.end_if();
        } else         if let Some(ovl) = ovl_ctx.clone() {
            // the groups of the previous tile this tile's K loop did not store (its iteration count is nkv - 1), then this tile's accumulators, packed, become the new previous tile
            let nit = b.bind_i32(ev(nkv) - 1);
            let lim = b.bind_i32(amdgpu_dsl::varx(ovl.hp).eq(1).select_i32(ev(nit), 1000));
            for g in 0..ovl.groups {
                let c = b.bind_cond(ev(lim).le(g));
                b.begin_if(c);
                ovl.store_group(b, pc, sh.tm, g);
                b.end_if();
            }
            let g8s = b.let_(Op::ShlI32(Opnd::Val(g), Opnd::I32(3)));
            let mr = b.mul_i32(wj, Opnd::I32(sh.tn * 16));
            let mr = b.add_i32(mr, row0);
            let mr = b.add_i32(mr, m);
            let n0 = b.mul_i32(wi, Opnd::I32(sh.tm * 32));
            let n0 = b.add_i32(n0, col0);
            let n0 = b.add_i32(n0, g8s);
            let rowbytes = b.let_(Op::ShlI32(Opnd::Val(nn), Opnd::I32(1)));
            for j in 0..sh.tn {
                for i in 0..sh.tm {
                    let acc = body.acc[(i * sh.tn + j) as usize];
                    let blk = j * sh.tm + i;
                    for h in 0..2i32 {
                        let mut parts: Vec<Opnd> = Vec::new();
                        for q in 0..4i32 {
                            let x0 = b.frag_slice(Opnd::Var(acc), (h * 8 + 2 * q) as u8, 1);
                            let x1 = b.frag_slice(Opnd::Var(acc), (h * 8 + 2 * q + 1) as u8, 1);
                            let f0 = b.bitcast_f32(x0);
                            let f1 = b.bitcast_f32(x1);
                            parts.push(Opnd::Val(b.let_(Op::CvtPkBf16F32(Opnd::Val(f0), Opnd::Val(f1)))));
                        }
                        let v4 = b.frag_cat(&parts);
                        if blk < ring.ovl as i32 {
                            b.set_var(ovl.prev[(blk * 2 + h) as usize], Opnd::Val(v4));
                        } else {
                            // not carried: stored straight (this tile's lane row and column base)
                            let mrj = b.add_i32(mr, Opnd::I32(j * 16));
                            let rb = b.mul_i32(mrj, rowbytes);
                            let nb = b.bind_i32(ev(n0) * 2 + (i * 64 + h * 32));
                            let off = b.add_i32(rb, nb);
                            let p = b.let_(Op::PtrAdd { base: Opnd::Val(pc), byte_off: Opnd::Val(off) });
                            b.store_f32x4(p, 0, v4);
                        }
                    }
                }
            }
            for j in 0..sh.tn {
                let mrj = b.add_i32(mr, Opnd::I32(j * 16));
                let rb = b.mul_i32(mrj, rowbytes);
                let nb = b.let_(Op::ShlI32(Opnd::Val(n0), Opnd::I32(1)));
                let off = b.add_i32(rb, nb);
                b.set_var(ovl.ptrs[j as usize], Opnd::Val(off));
            }
            let one = b.c_i32(1);
            b.set_var(ovl.hp, Opnd::Val(one));
        } else if epi == 4 {
            // bf16 staging in a region of its own (behind the ring): wait for the previous tile's tensor stores (they read it), pack and write 16-byte pieces into 64-byte-wide column chunks
            // of 96 rows (one chunk per 32 columns), issue the four tensor stores and go on: the next tile's prologue overlaps their drain
            b.wait_tensor(0);
            let ring_bytes_c = ring.slots as i32 * (bm * row_l + bn * row_l_b + bm * 4 * sh.ks + bn * 4 * sh.ks);
            let (nrows, chunk) = (sh.tn * 16, sh.tn * 16 * 64);
            let wsz = chunk * sh.tm;
            let wbase = b.mul_i32(wid, Opnd::I32(wsz));
            let wbase = b.add_i32(wbase, Opnd::I32(ring_bytes_c));
            let g16 = b.let_(Op::ShlI32(Opnd::Val(g), Opnd::I32(4)));
            let m64 = b.let_(Op::ShlI32(Opnd::Val(m), Opnd::I32(6)));
            let l0 = b.add_i32(wbase, m64);
            let l0 = b.add_i32(l0, g16);
            for i in 0..sh.tm {
                for j in 0..sh.tn {
                    let acc = body.acc[(i * sh.tn + j) as usize];
                    for h in 0..2i32 {
                        let mut parts: Vec<Opnd> = Vec::new();
                        for q in 0..4i32 {
                            let x0 = b.frag_slice(Opnd::Var(acc), (h * 8 + 2 * q) as u8, 1);
                            let x1 = b.frag_slice(Opnd::Var(acc), (h * 8 + 2 * q + 1) as u8, 1);
                            let f0 = b.bitcast_f32(x0);
                            let f1 = b.bitcast_f32(x1);
                            parts.push(Opnd::Val(b.let_(Op::CvtPkBf16F32(Opnd::Val(f0), Opnd::Val(f1)))));
                        }
                        let v4 = b.frag_cat(&parts);
                        let addr = b.bind_i32(ev(l0) + (i * chunk + j * 1024 + h * 32));
                        b.store_lds_b128(addr, v4);
                    }
                }
            }
            b.wait_lds(0);
            let r0 = b.mul_i32(wj, Opnd::I32(nrows));
            let r0 = b.add_i32(r0, row0);
            let tile = TensorTile { data_size: 2, tensor_dim: [Opnd::I32(32), Opnd::I32(nrows)], stride0: Opnd::Val(nn), tile: [32, nrows as u16], pad: None, wg_mask: 0 };
            for i in 0..sh.tm {
                let c0 = b.mul_i32(wi, Opnd::I32(sh.tm * 32));
                let c0 = b.add_i32(c0, col0);
                let c0 = b.add_i32(c0, Opnd::I32(i * 32));
                let lin = b.mul_i32(r0, nn);
                let lin = b.add_i32(lin, c0);
                let org = b.let_(Op::ShlI32(Opnd::Val(lin), Opnd::I32(1)));
                let org_s = b.let_(Op::ReadFirstLane(Opnd::Val(org)));
                let lw = b.bind_i32(ev(wbase) + i * chunk);
                let lw_s = b.let_(Op::ReadFirstLane(Opnd::Val(lw)));
                let (g0, g1) = b.tensor_desc_2d(&tile, Opnd::Val(pc), Opnd::Val(org_s), Opnd::Val(lw_s));
                b.tensor_store_from_lds(Opnd::Val(g0), Opnd::Val(g1), None, amdgpu_dsl::TdmCpol::default());
            }
            // (no wait here: the stores drain behind the next tile's prologue; the next epilogue waits before it rewrites the staging, the kernel drains after the tile loop)
            if persistent {
                b.wait_lds(0);
                b.barrier();
            }
        } else if epi == 3 && name.contains("_vchunk2") {
            // dedicated staging, half-j-block chunks: one j-block x half of the wave tile's columns = 16 rows x 128 bytes at the pitch 144 (128 + 16: conflict-free, an odd multiple of 16 B), THREE buffers per wave;
            // chunk c (j = c / 2, half = c % 2) in buffer c % 3; the store of chunk c - 3 (the oldest of the wave's three outstanding stores) is retired by `tensorcnt 2` before its buffer is restaged
            assert!(sh.tm == 4 && sh.tn == 8 && sh.bf16 && !name.contains("_diag"), "_vchunk2: 128 x 128 wave tiles, bf16");
            let rowp: i32 = 144;
            let epc = epi_c.as_ref().expect("EPIC");
            let roff: i32 = if role == Role::A { 0 } else { 2 };
            let g32 = b.let_(Op::ShlI32(Opnd::Val(g), Opnd::I32(if ring.natural { 4 } else { 5 })));
            let m_r = b.mul_i32(m, Opnd::I32(rowp));
            let nn2 = b.mul_i32(nn, Opnd::I32(2));
            for c in 0..16i32 {
                if c >= 3 {
                    b.wait_tensor(2);
                }
                let (jb, hf) = (c >> 1, c & 1);
                let key = b.bind_i32((ev(wsl) + roff) * 3 + (c % 3));
                let wbh = b.bind_i32(epc.mine(key).base());
                b.tile_produce("EPIC", Opnd::Val(key), Opnd::I32(c / 3));
                let l0 = b.add_i32(wbh, m_r);
                let l0 = b.add_i32(l0, g32);
                for i2 in 0..2i32 {
                    let i = hf * 2 + i2;
                    let acc = body.acc[(i * sh.tn + jb) as usize];
                    for h in 0..2i32 {
                        let mut parts: Vec<Opnd> = Vec::new();
                        for q in 0..4i32 {
                            let x0 = b.frag_slice(Opnd::Var(acc), (h * 8 + 2 * q) as u8, 1);
                            let x1 = b.frag_slice(Opnd::Var(acc), (h * 8 + 2 * q + 1) as u8, 1);
                            let f0 = b.bitcast_f32(x0);
                            let f1 = b.bitcast_f32(x1);
                            parts.push(Opnd::Val(b.let_(Op::CvtPkBf16F32(Opnd::Val(f0), Opnd::Val(f1)))));
                        }
                        let v4 = b.frag_cat(&parts);
                        let addr = b.bind_i32(ev(l0) + (i2 * 64 + h * (if ring.natural { 32 } else { 16 })));
                        b.store_lds_b128(addr, v4);
                    }
                }
                b.tile_end();
                b.wait_lds(0);
                b.tile_consume("EPIC", Opnd::Val(key), Opnd::I32(c / 3));
                let r0 = b.mul_i32(wj, Opnd::I32(sh.tn * 16));
                let r0 = b.add_i32(r0, row0);
                let r0 = b.add_i32(r0, Opnd::I32(jb * 16));
                let c0 = b.mul_i32(wi, Opnd::I32(sh.tm * 32));
                let c0 = b.add_i32(c0, col0);
                let c0 = b.add_i32(c0, Opnd::I32(hf * 64));
                let lin = b.mul_i32(r0, nn);
                let lin = b.add_i32(lin, c0);
                let org = b.let_(Op::ShlI32(Opnd::Val(lin), Opnd::I32(1)));
                let org_s = b.let_(Op::ReadFirstLane(Opnd::Val(org)));
                let lw_s = b.let_(Op::ReadFirstLane(Opnd::Val(wbh)));
                let tile = TensorTile { data_size: 1, tensor_dim: [Opnd::I32(128), Opnd::I32(16)], stride0: Opnd::Val(nn2), tile: [144, 16], pad: None, wg_mask: 0 };
                let (g0, g1) = b.tensor_desc_2d(&tile, Opnd::Val(pc), Opnd::Val(org_s), Opnd::Val(lw_s));
                if !name.contains("_nostore") {
                    b.tensor_store_from_lds(Opnd::Val(g0), Opnd::Val(g1), None, amdgpu_dsl::TdmCpol::default());
                }
                b.tile_end();
            }
            if persistent {
                b.wait_lds(0);
                b.barrier();
            }
        } else if epi == 3 && name.contains("_vchunk") {
            // dedicated staging (no ring aliasing): per wave TWO buffers of one 16-row j-block chunk (272-byte rows, the vendor's pitch), chunk c in buffer c % 2; the store of chunk c - 2 (the oldest of the wave's two
            // outstanding stores) is retired by a counted wait before its buffer is restaged; the last two stores drain behind the next tile's prologue (the kernel drains after the tile loop)
            assert!(sh.tm == 4 && sh.tn == 8 && sh.bf16 && !name.contains("_diag"), "_vchunk: 128 x 128 wave tiles, bf16");
            let rowp: i32 = 272;
            let epc = epi_c.as_ref().expect("EPIC");
            let roff: i32 = if role == Role::A { 0 } else { 2 };
            let g32 = b.let_(Op::ShlI32(Opnd::Val(g), Opnd::I32(if ring.natural { 4 } else { 5 })));
            let m_r = b.mul_i32(m, Opnd::I32(rowp));
            let nn2 = b.mul_i32(nn, Opnd::I32(2));
            let vchunkd = name.contains("_vchunkd");
            let m256 = b.mul_i32(m, Opnd::I32(256));
            let rot_d = b.let_(Op::AndI32(Opnd::Val(m), Opnd::I32(7)));
            let bits_d: Vec<ValueId> = (0..3).map(|bb| b.bind_i32(amdgpu_dsl::I32::c(0) - ((ev(rot_d) >> bb) & 1))).collect();
            for c in 0..8i32 {
                if c >= 2 {
                    b.wait_tensor(1);
                }
                let key = b.bind_i32((ev(wsl) + roff) * 2 + (c & 1));
                let wbh = b.bind_i32(epc.mine(key).base());
                b.tile_produce("EPIC", Opnd::Val(key), Opnd::I32(c >> 1));
                let l0 = b.add_i32(wbh, m_r);
                let l0 = b.add_i32(l0, g32);
                if vchunkd {
                    // `_vchunkd`: the chunk staged at the pitch 256 (no row padding: 2 KB less LDS for the 8 buffers) with the lane-rotated chunk order of `_diag`: store k writes the lane's chunk (k + m) mod 8, so the
                    // 16 lanes of a half-wave hit 8 distinct 16-byte positions twice and the two lane groups the other 8 (every ds_store_b128 covers all 64 banks twice): the lane's 8 chunks are rotated in registers by m & 7
                    let lrow = b.add_i32(wbh, m256);
                    let (gs, hs) = if ring.natural { (4, 5) } else { (5, 4) };
                    let addrs: Vec<ValueId> = (0..8i32)
                        .map(|k| {
                            let tt = b.bind_i32((ev(rot_d) + k) & 7);
                            b.bind_i32(ev(lrow) + (((ev(tt) >> 1) << 6) + (ev(g) << gs) + ((ev(tt) & 1) << hs)))
                        })
                        .collect();
                    let mut ch: Vec<Vec<ValueId>> = (0..8i32)
                        .map(|tt| {
                            let (i, h) = (tt >> 1, tt & 1);
                            let acc = body.acc[(i * sh.tn + c) as usize];
                            (0..4i32)
                                .map(|q| {
                                    let x0 = b.frag_slice(Opnd::Var(acc), (h * 8 + 2 * q) as u8, 1);
                                    let x1 = b.frag_slice(Opnd::Var(acc), (h * 8 + 2 * q + 1) as u8, 1);
                                    let f0 = b.bitcast_f32(x0);
                                    let f1 = b.bitcast_f32(x1);
                                    b.let_(Op::CvtPkBf16F32(Opnd::Val(f0), Opnd::Val(f1)))
                                })
                                .collect()
                        })
                        .collect();
                    for bb in 0..3usize {
                        let sh_ = 1usize << bb;
                        let prev = ch.clone();
                        for tt in 0..8usize {
                            for q in 0..4usize {
                                ch[tt][q] = b.tri(amdgpu_dsl::TriOp::BfiB32, bits_d[bb], prev[(tt + sh_) % 8][q], prev[tt][q]);
                            }
                        }
                    }
                    for k in 0..8usize {
                        let v4 = b.frag_cat(&ch[k].iter().map(|&x| Opnd::Val(x)).collect::<Vec<_>>());
                        b.store_lds_b128(addrs[k], v4);
                    }
                } else {
                for i in 0..sh.tm {
                    let acc = body.acc[(i * sh.tn + c) as usize];
                    for h in 0..2i32 {
                        let mut parts: Vec<Opnd> = Vec::new();
                        for q in 0..4i32 {
                            let x0 = b.frag_slice(Opnd::Var(acc), (h * 8 + 2 * q) as u8, 1);
                            let x1 = b.frag_slice(Opnd::Var(acc), (h * 8 + 2 * q + 1) as u8, 1);
                            let f0 = b.bitcast_f32(x0);
                            let f1 = b.bitcast_f32(x1);
                            parts.push(Opnd::Val(b.let_(Op::CvtPkBf16F32(Opnd::Val(f0), Opnd::Val(f1)))));
                        }
                        let v4 = b.frag_cat(&parts);
                        let addr = b.bind_i32(ev(l0) + (i * 64 + h * (if ring.natural { 32 } else { 16 })));
                        b.store_lds_b128(addr, v4);
                    }
                }
                }
                b.tile_end();
                b.wait_lds(0);
                b.tile_consume("EPIC", Opnd::Val(key), Opnd::I32(c >> 1));
                let r0 = b.mul_i32(wj, Opnd::I32(sh.tn * 16));
                let r0 = b.add_i32(r0, row0);
                let r0 = b.add_i32(r0, Opnd::I32(c * 16));
                let c0 = b.mul_i32(wi, Opnd::I32(sh.tm * 32));
                let c0 = b.add_i32(c0, col0);
                let lin = b.mul_i32(r0, nn);
                let lin = b.add_i32(lin, c0);
                let org = b.let_(Op::ShlI32(Opnd::Val(lin), Opnd::I32(1)));
                let org_s = b.let_(Op::ReadFirstLane(Opnd::Val(org)));
                let lw_s = b.let_(Op::ReadFirstLane(Opnd::Val(wbh)));
                let tile = TensorTile { data_size: 1, tensor_dim: [Opnd::I32(256), Opnd::I32(16)], stride0: Opnd::Val(nn2), tile: [if vchunkd { 256 } else { 272 }, 16], pad: None, wg_mask: 0 };
                let (g0, g1) = b.tensor_desc_2d(&tile, Opnd::Val(pc), Opnd::Val(org_s), Opnd::Val(lw_s));
                if !name.contains("_nostore") {
                    b.tensor_store_from_lds(Opnd::Val(g0), Opnd::Val(g1), None, amdgpu_dsl::TdmCpol::default());
                }
                b.tile_end();
            }
            if persistent {
                b.wait_lds(0);
                b.barrier();
            }
        } else if epi == 3 && name.contains("_hv") {
            // `_hv`: the diagonal-rotation staging in TWO halves of 64 rows (two private slices of 16 KiB per wave): stage half 0, tensor-store it, stage half 1 while the first store drains, tensor-store it
            // (the vendor's epilogue shape: 2 x [128 cvt, 32 ds_store_b128, wait, tensor store])
            assert!(epi_rot_c && sh.tm == 4 && sh.tn == 8 && sh.bf16 && name.contains("_diag") && name.contains("_cw128"), "_hv: the carry epilogue, cw128 diag layout, 128 x 128 wave tiles, bf16");
            let cb: i32 = 256;
            let nm = if role == Role::A { "EPIA" } else { "EPIB" };
            let epr = if role == Role::A { epi_a.as_ref().expect("EPIA") } else { epi_b.as_ref().expect("EPIB") };
            let m64 = b.mul_i32(m, Opnd::I32(cb));
            let rot = b.let_(Op::AndI32(Opnd::Val(m), Opnd::I32(7)));
            let bits: Vec<ValueId> = (0..3).map(|bb| b.bind_i32(amdgpu_dsl::I32::c(0) - ((ev(rot) >> bb) & 1))).collect();
            for half in 0..2i32 {
                let key = if name.contains("_vcarry") || name.contains("_vnocarry") { b.bind_i32(ev(wsl) + half * 2) } else { b.bind_i32(ev(wsl) * 2 + half) };
                let wbh = b.bind_i32(epr.mine(key).base());
                b.tile_produce(nm, Opnd::Val(key), Opnd::I32(0));
                let lrow = b.add_i32(wbh, m64);
                let addrs: Vec<ValueId> = (0..8i32)
                    .map(|k| {
                        let tt = b.bind_i32((ev(rot) + k) & 7);
                        b.bind_i32(ev(lrow) + (((ev(tt) >> 1) << 6) + (ev(g) << 5) + ((ev(tt) & 1) << 4)))
                    })
                    .collect();
                for jj in 0..4i32 {
                    let j = half * 4 + jj;
                    let mut ch: Vec<Vec<ValueId>> = (0..8i32)
                        .map(|tt| {
                            let (i, h) = (tt >> 1, tt & 1);
                            let acc = body.acc[(i * sh.tn + j) as usize];
                            (0..4i32)
                                .map(|q| {
                                    let x0 = b.frag_slice(Opnd::Var(acc), (h * 8 + 2 * q) as u8, 1);
                                    let x1 = b.frag_slice(Opnd::Var(acc), (h * 8 + 2 * q + 1) as u8, 1);
                                    let f0 = b.bitcast_f32(x0);
                                    let f1 = b.bitcast_f32(x1);
                                    b.let_(Op::CvtPkBf16F32(Opnd::Val(f0), Opnd::Val(f1)))
                                })
                                .collect()
                        })
                        .collect();
                    for bb in 0..3usize {
                        let sh_ = 1usize << bb;
                        let prev = ch.clone();
                        for tt in 0..8usize {
                            for q in 0..4usize {
                                ch[tt][q] = b.tri(amdgpu_dsl::TriOp::BfiB32, bits[bb], prev[(tt + sh_) % 8][q], prev[tt][q]);
                            }
                        }
                    }
                    for k in 0..8usize {
                        let v4 = b.frag_cat(&ch[k].iter().map(|&x| Opnd::Val(x)).collect::<Vec<_>>());
                        let a = b.bind_i32(ev(addrs[k]) + jj * 16 * cb);
                        b.store_lds_b128(a, v4);
                    }
                }
                b.tile_end();
                b.wait_lds(0);
                b.tile_consume(nm, Opnd::Val(key), Opnd::I32(0));
                let r0 = b.mul_i32(wj, Opnd::I32(sh.tn * 16));
                let r0 = b.add_i32(r0, row0);
                let r0 = b.add_i32(r0, Opnd::I32(half * 64));
                let c0 = b.mul_i32(wi, Opnd::I32(sh.tm * 32));
                let c0 = b.add_i32(c0, col0);
                let lin = b.mul_i32(r0, nn);
                let lin = b.add_i32(lin, c0);
                let org = b.let_(Op::ShlI32(Opnd::Val(lin), Opnd::I32(1)));
                let org_s = b.let_(Op::ReadFirstLane(Opnd::Val(org)));
                let lw_s = b.let_(Op::ReadFirstLane(Opnd::Val(wbh)));
                let tile = TensorTile { data_size: 2, tensor_dim: [Opnd::I32(128), Opnd::I32(64)], stride0: Opnd::Val(nn), tile: [128, 64], pad: None, wg_mask: 0 };
                let (g0, g1) = b.tensor_desc_2d(&tile, Opnd::Val(pc), Opnd::Val(org_s), Opnd::Val(lw_s));
                if !name.contains("_nostore") {
                    b.tensor_store_from_lds(Opnd::Val(g0), Opnd::Val(g1), None, amdgpu_dsl::TdmCpol::default());
                }
                b.tile_end();
            }
            if !ring.rcarry {
                b.wait_tensor(0);
                if persistent {
                    b.wait_lds(0);
                    b.barrier();
                }
            }
        } else if epi == 3 && (name.contains("_pad272") || name.contains("_pad272b")) {
            let padb = name.contains("_pad272b");
            // the vendor's staging (static analysis of its epilogue: one address register, immediate offsets, 64 `ds_store_b128` per wave, no lane exchange): rows of 272 bytes (256 + 16 of padding, so the 16 rows of a
            // block land on different 16-byte bank groups), the wave tile staged and stored in TWO halves of 64 rows (the first half drains while the second is staged), the tensor store with the same LDS
            // padding the loads use (interval 64 dwords, 4 dwords of padding)
            assert!(epi_rot_c && sh.tm == 4 && sh.tn == 8 && sh.bf16 && !name.contains("_diag"), "_pad272: the carry epilogue, 128 x 128 wave tiles, bf16");
            let rowp: i32 = 272;
            let emit_pad272 = |b: &mut FnBuilder, r_epi: Role| {
                let nm = if r_epi == Role::A { "EPIA" } else { "EPIB" };
                let epr = if r_epi == Role::A { epi_a.as_ref().expect("EPIA") } else { epi_b.as_ref().expect("EPIB") };
                let g32 = b.let_(Op::ShlI32(Opnd::Val(g), Opnd::I32(if ring.natural { 4 } else { 5 })));
                let m_r = b.mul_i32(m, Opnd::I32(rowp));
                for half in 0..2i32 {
                    let key = if (name.contains("_vcarry") || name.contains("_vnocarry")) && !name.contains("_xmutkey") { b.bind_i32(ev(wsl) + half * 2) } else { b.bind_i32(ev(wsl) * 2 + half) };
                    let wbh = b.bind_i32(epr.mine(key).base());
                    b.tile_produce(nm, Opnd::Val(key), Opnd::I32(0));
                    let l0 = b.add_i32(wbh, m_r);
                    let l0 = b.add_i32(l0, g32);
                    for jj in 0..4i32 {
                        let j = half * 4 + jj;
                        for i in 0..sh.tm {
                            let acc = body.acc[(i * sh.tn + j) as usize];
                            for h in 0..2i32 {
                                let mut parts: Vec<Opnd> = Vec::new();
                                for q in 0..4i32 {
                                    let x0 = b.frag_slice(Opnd::Var(acc), (h * 8 + 2 * q) as u8, 1);
                                    let x1 = b.frag_slice(Opnd::Var(acc), (h * 8 + 2 * q + 1) as u8, 1);
                                    let f0 = b.bitcast_f32(x0);
                                    let f1 = b.bitcast_f32(x1);
                                    parts.push(Opnd::Val(b.let_(Op::CvtPkBf16F32(Opnd::Val(f0), Opnd::Val(f1)))));
                                }
                                let v4 = b.frag_cat(&parts);
                                let addr = b.bind_i32(ev(l0) + (jj * 16 * rowp + i * 64 + (if padb { (i >> 1) * 8 } else { 0 }) + h * (if ring.natural { 32 } else { 16 })));
                                b.store_lds_b128(addr, v4);
                            }
                        }
                    }
                    b.tile_end();
                    b.wait_lds(0);
                    b.tile_consume(nm, Opnd::Val(key), Opnd::I32(0));
                    let r0 = b.mul_i32(wj, Opnd::I32(sh.tn * 16));
                    let r0 = b.add_i32(r0, row0);
                    let r0 = b.add_i32(r0, Opnd::I32(half * 64));
                    let c0 = b.mul_i32(wi, Opnd::I32(sh.tm * 32));
                    let c0 = b.add_i32(c0, col0);
                    let lin = b.mul_i32(r0, nn);
                    let lin = b.add_i32(lin, c0);
                    let org = b.let_(Op::ShlI32(Opnd::Val(lin), Opnd::I32(1)));
                    let org_s = b.let_(Op::ReadFirstLane(Opnd::Val(org)));
                    let lw_s = b.let_(Op::ReadFirstLane(Opnd::Val(wbh)));
                    let nn2 = b.mul_i32(nn, Opnd::I32(2));
                    let tile = TensorTile { data_size: 1, tensor_dim: [Opnd::I32(256), Opnd::I32(64)], stride0: Opnd::Val(nn2), tile: [272, 64], pad: None, wg_mask: 0 };
                    let _ = padb;
                    let (g0, g1) = b.tensor_desc_2d(&tile, Opnd::Val(pc), Opnd::Val(org_s), Opnd::Val(lw_s));
                    if !name.contains("_nostore") {
                        b.tensor_store_from_lds(Opnd::Val(g0), Opnd::Val(g1), None, amdgpu_dsl::TdmCpol::default());
                    }
                    b.tile_end();
                }
            };
            emit_pad272(b, role);
            if !ring.rcarry {
                if !persistent || !name.contains("_vnocarry2") {
                    b.wait_tensor(0);
                }
                if persistent {
                    b.wait_lds(0);
                    b.barrier();
                }
            }
        } else if epi == 3 {
            // the staged bf16 epilogue: the lane's 16 contiguous columns of a row go to LDS as two 16-byte stores into 64-byte-wide column chunks (one per 32 columns), which the tensor store
            // then writes as 128-row tiles of 64 bytes; every wave owns 32 KiB of the (dead) ring
            if !persistent {
                b.wait_lds(0);
                b.barrier();
            }
            // the protocol region of the wave's 32 KiB: the dead rings (slice = wave) or, in the carry mode, its role's A / B region of ring slot 1 (slice = wave in role)
            let (e3_name, e3_key): (&str, ValueId) = if epi_rot_c {
                (
                    match role {
                        Role::A => "EPIA",
                        Role::B => "EPIB",
                        _ => panic!("the rotating epilogue needs the role copies"),
                    },
                    wsl,
                )
            } else {
                ("EPIW", wid)
            };
            let wbase = if epi_rot_c {
                let epr = match role {
                    Role::A => epi_a.as_ref().expect("EPIA"),
                    _ => epi_b.as_ref().expect("EPIB"),
                };
                b.bind_i32(epr.mine(e3_key).base())
            } else if ring.rcarry {
                b.bind_i32(epi_w.as_ref().expect("EPIW").mine(e3_key).base())
            } else {
                b.mul_i32(wid, Opnd::I32(sh.tm * 32 * sh.tn * 16 * 2))
            };
            if ring.rcarry {
                // the previous tile's tensor stores (older than every stage of this tile) have read the staging: at most the carried stages (2 ops per wave each) stay outstanding
                b.wait_tensor(2 * (ring.slots as u8 - 1));
            }
            b.tile_produce(e3_name, Opnd::Val(e3_key), Opnd::I32(0));
            // the staging layout: chunks of `cw` columns (a store tile of cw x 128 rows each), rows of 2 cw bytes: wider chunks = fewer, longer global write segments but more LDS bank conflicts in the 16-byte stores
            let cw: i32 = if name.contains("_cw128") { 128 } else if name.contains("_cw64") { 64 } else { 32 };
            let cb = 2 * cw;
            let g32 = b.let_(Op::ShlI32(Opnd::Val(g), Opnd::I32(if ring.natural { 4 } else { 5 })));
            let m64 = b.mul_i32(m, Opnd::I32(cb));
            let l0 = b.add_i32(wbase, m64);
            let l0 = b.add_i32(l0, g32);
            // `_diag` (cw 128: full 256-byte rows, kernel-opt): a lane's 8 chunks of a row (16 bytes each: block i, half h, at 16-byte position
            // 4 i + 2 g + h of the row) are stored in a lane-rotated order: store k writes chunk (k + m) mod 8, so the 16 lanes of a half-wave hit 8
            // distinct positions twice and the two halves (g) the other 8: every ds_store_b128 covers all 64 banks exactly twice (no conflict). The
            // lane's chunks are rotated in registers by m & 7 (3 select stages on the bits of m), no cross-lane traffic.
            let diag = name.contains("_diag");
            assert!(!diag || (cw == 128 && sh.tm == 4), "diag: cw 128 (256-byte rows) and 4 blocks of 32 columns per wave");
            let rows_iter: Vec<(i32, i32)> = if diag { Vec::new() } else { (0..sh.tm).flat_map(|i| (0..sh.tn).map(move |j| (i, j))).collect() };
            if diag {
                // `_svepi`: the staging as the register-planning region "epi" (backend's region-scoped lowering tokens `selvcc@epi` / `vopdcnd@epi`)
                let epi_region = name.contains("_svepi");
                if epi_region {
                    b.weave_region_begin("epi");
                }
                // `_diag2`: a 2-stage rotation by m & 3 (lanes m, m + 4 share positions: 2-way within an 8-lane group)
                let nst: usize = if name.contains("_diag2") { 2 } else { 3 };
                let rot = b.let_(Op::AndI32(Opnd::Val(m), Opnd::I32(if nst == 2 { 3 } else { 7 })));
                // per-lane all-ones / zero masks of the rotation bits: one v_bfi_b32 per moved dword (no compare / vcc per select)
                let bits: Vec<ValueId> = (0..3).map(|bb| b.bind_i32(amdgpu_dsl::I32::c(0) - ((ev(rot) >> bb) & 1))).collect();
                let cbits: Option<Vec<ValueId>> = if name.contains("_diagsel") {
                    Some((0..3).map(|bb| { let x = b.let_(Op::AndI32(Opnd::Val(rot), Opnd::I32(1 << bb))); b.bind_cond(amdgpu_dsl::ox(Opnd::Val(x)).ne(0)) }).collect())
                } else {
                    None
                };
                // store k's address: chunk t = (k + rot) & 7 -> block t >> 1, half t & 1 -> 16-byte position 4 (t >> 1) + 2 g + (t & 1)
                let lrow = b.add_i32(wbase, m64);
                let addrs: Vec<ValueId> = (0..8i32)
                    .map(|k| {
                        let tt = b.bind_i32((ev(rot) + k) & 7);
                        b.bind_i32(ev(lrow) + (((ev(tt) >> 1) << 6) + (ev(g) << 5) + ((ev(tt) & 1) << 4)))
                    })
                    .collect();
                for j in 0..sh.tn {
                    // the 8 chunks of row j * 16 + m: t = 2 i + h, 4 packed dwords each
                    let mut ch: Vec<Vec<ValueId>> = (0..8i32)
                        .map(|tt| {
                            let (i, h) = (tt >> 1, tt & 1);
                            let acc = body.acc[(i * sh.tn + j) as usize];
                            (0..4i32)
                                .map(|q| {
                                    let x0 = b.frag_slice(Opnd::Var(acc), (h * 8 + 2 * q) as u8, 1);
                                    let x1 = b.frag_slice(Opnd::Var(acc), (h * 8 + 2 * q + 1) as u8, 1);
                                    let f0 = b.bitcast_f32(x0);
                                    let f1 = b.bitcast_f32(x1);
                                    b.let_(Op::CvtPkBf16F32(Opnd::Val(f0), Opnd::Val(f1)))
                                })
                                .collect()
                        })
                        .collect();
                    // rotate left by rot: stage bb moves chunk (t + 2^bb) to t where bit bb of rot is set
                    for bb in 0..nst {
                        let sh_ = 1usize << bb;
                        let prev = ch.clone();
                        for tt in 0..8usize {
                            for q in 0..4usize {
                                ch[tt][q] = if let Some(cb_) = &cbits {
                                    // `_diagsel`: the stage's 32 selects on ONE condition (backend's `selvcc` / `vopdcnd` lowering tokens: one VCC
                                    // compare per stage, the cndmasks paired as VOPD)
                                    b.let_(Op::Select { ty: DType::U32, cond: Opnd::Val(cb_[bb]), a: Opnd::Val(prev[(tt + sh_) % 8][q]), b: Opnd::Val(prev[tt][q]) })
                                } else {
                                    b.tri(amdgpu_dsl::TriOp::BfiB32, bits[bb], prev[(tt + sh_) % 8][q], prev[tt][q])
                                };
                            }
                        }
                    }
                    for k in 0..8usize {
                        let v4 = b.frag_cat(&ch[k].iter().map(|&x| Opnd::Val(x)).collect::<Vec<_>>());
                        let a = b.bind_i32(ev(addrs[k]) + j * 16 * cb);
                        b.store_lds_b128(a, v4);
                    }
                }
                if epi_region {
                    b.weave_region_end();
                }
            }
            for (i, j) in rows_iter {
                {
                    let acc = body.acc[(i * sh.tn + j) as usize];
                    for h in 0..2i32 {
                        let mut parts: Vec<Opnd> = Vec::new();
                        for q in 0..4i32 {
                            let x0 = b.frag_slice(Opnd::Var(acc), (h * 8 + 2 * q) as u8, 1);
                            let x1 = b.frag_slice(Opnd::Var(acc), (h * 8 + 2 * q + 1) as u8, 1);
                            let f0 = b.bitcast_f32(x0);
                            let f1 = b.bitcast_f32(x1);
                            parts.push(Opnd::Val(b.let_(Op::CvtPkBf16F32(Opnd::Val(f0), Opnd::Val(f1)))));
                        }
                        let v4 = b.frag_cat(&parts);
                        let addr = b.bind_i32(ev(l0) + (((i * 32) / cw) * (sh.tn * 16 * cb) + j * 16 * cb + ((i * 32) % cw) * 2 + h * (if ring.natural { 32 } else { 16 })));
                        b.store_lds_b128(addr, v4);
                    }
                }
            }
            b.tile_end();
            b.wait_lds(0);
            let t3_e1 = if ring.stamps { let c = b.shader_cycles(); Some(b.let_(Op::PtrLo(Opnd::Val(c)))) } else { None };
            b.tile_consume(e3_name, Opnd::Val(e3_key), Opnd::I32(0));
            let r0 = b.mul_i32(wj, Opnd::I32(sh.tn * 16));
            let r0 = b.add_i32(r0, row0);
            // (`_halfst`: timing-only diagnostic, wrong results: only the first half of the rows of each chunk is stored)
            // `_vsN`: the last N rows of the wave tile are written by the vector-memory path (ds_load_b128 + global_store_b128, full 256-byte row segments) in parallel with the tensor store of the first rows
            let vs_rows: i32 = name.split("_vs").nth(1).and_then(|r| r.split('_').next()).and_then(|r| r.parse().ok()).unwrap_or(0);
            let rows3 = if name.contains("_halfst") { sh.tn * 8 } else { sh.tn * 16 - vs_rows };
            // `_cpol<th><scope>`: the cache policy of the tensor store (th 0 .. 7, scope 0 .. 3; legal gfx1250 hints: public LLVM MC test gfx1250_asm_vimage.s)
            let cpol = match name.split("_cpol").nth(1).map(|r| r.chars().take(2).collect::<Vec<char>>()) {
                Some(c) if c.len() == 2 && c[0].is_ascii_digit() && c[1].is_ascii_digit() => amdgpu_dsl::TdmCpol { th: c[0].to_digit(10).unwrap() as u8, scope: c[1].to_digit(10).unwrap() as u8, nv: false },
                _ => amdgpu_dsl::TdmCpol::default(),
            };
            let tile = TensorTile { data_size: 2, tensor_dim: [Opnd::I32(cw), Opnd::I32(rows3)], stride0: Opnd::Val(nn), tile: [cw as u16, rows3 as u16], pad: None, wg_mask: 0 };
            for i in 0..(sh.tm * 32 / cw) {
                let c0 = b.mul_i32(wi, Opnd::I32(sh.tm * 32));
                let c0 = b.add_i32(c0, col0);
                let c0 = b.add_i32(c0, Opnd::I32(i * cw));
                let lin = b.mul_i32(r0, nn);
                let lin = b.add_i32(lin, c0);
                let org = b.let_(Op::ShlI32(Opnd::Val(lin), Opnd::I32(1)));
                let org_s = b.let_(Op::ReadFirstLane(Opnd::Val(org)));
                let lw = b.bind_i32(ev(wbase) + i * (sh.tn * 16 * cb));
                let lw_s = b.let_(Op::ReadFirstLane(Opnd::Val(lw)));
                let (g0, g1) = b.tensor_desc_2d(&tile, Opnd::Val(pc), Opnd::Val(org_s), Opnd::Val(lw_s));
                if !name.contains("_nostore") && rows3 > 0 {   // (timing-only diagnostic: the staged tile is never written to C)
                    b.tensor_store_from_lds(Opnd::Val(g0), Opnd::Val(g1), None, cpol);
                }
            }
            if vs_rows > 0 {
                assert!(cw == 128 && vs_rows % 2 == 0 && vs_rows <= 128, "the vector split: 128-column chunks (full 256-byte rows), an even number of rows");
                // the lane's 16-byte piece: lanes 0 .. 15 row r, lanes 16 .. 31 row r + 1 (512 contiguous LDS bytes per instruction: conflict-free; 2 x 256 contiguous global bytes)
                let hi = b.let_(Op::LshrI32(Opnd::Val(lane), Opnd::I32(4)));
                let lo_m = b.let_(Op::AndI32(Opnd::Val(lane), Opnd::I32(15)));
                let lo16 = b.let_(Op::ShlI32(Opnd::Val(lo_m), Opnd::I32(4)));
                let hi_cb = b.mul_i32(hi, Opnd::I32(cb));
                let lds_t = b.add_i32(wbase, hi_cb);
                let lds_lane = b.add_i32(lds_t, lo16);
                let c0v = b.mul_i32(wi, Opnd::I32(sh.tm * 32));
                let c0v = b.add_i32(c0v, col0);
                let linv = b.mul_i32(r0, nn);
                let linv = b.add_i32(linv, c0v);
                let orgv = b.let_(Op::ShlI32(Opnd::Val(linv), Opnd::I32(1)));
                let rowb = b.mul_i32(nn, Opnd::I32(2));
                let hi_row = b.mul_i32(hi, rowb);
                let goff_t = b.add_i32(orgv, hi_row);
                let goff0 = b.add_i32(goff_t, lo16);
                let first = sh.tn * 16 - vs_rows;
                let mut vals: Vec<(i32, ValueId)> = Vec::new();
                for p in 0..(vs_rows / 2) {
                    let r = first + 2 * p;
                    let la = b.bind_i32(ev(lds_lane) + r * cb);
                    vals.push((r, b.load_lds_b128(la)));
                }
                for (r, v4) in vals {
                    let rr = b.mul_i32(rowb, Opnd::I32(r));
                    let off = b.add_i32(goff0, rr);
                    let ptr = b.let_(Op::PtrAdd { base: Opnd::Val(pc), byte_off: Opnd::Val(off) });
                    b.store_f32x4(ptr, 0, v4);
                }
            }
            b.tile_end();
            if let Some(e1) = t3_e1 {
                let c = b.shader_cycles();
                let e2 = b.let_(Op::PtrLo(Opnd::Val(c)));
                let gxm = b.let_(Op::AndI32(Opnd::Val(wgx), Opnd::I32(63)));
                let wgl = b.bind_i32(ev(wgy) * 64 + ev(gxm));
                let rec = b.bind_i32(((ev(wgl) << 2) + ev(w)) * 64);
                b.stamp_store(Opnd::Val(pdbg), Opnd::Val(rec), 9, e1);
                b.stamp_store(Opnd::Val(pdbg), Opnd::Val(rec), 10, e2);
            }
            if !ring.rcarry {
                if !name.contains("_dov") {   // (`_dov`: timing-only diagnostic: the stores stay in flight into the next tile, whose first stage is issued behind them)
                    b.wait_tensor(0);
                }
                if persistent {
                    b.wait_lds(0);
                    b.barrier();
                }
            }
        } else if ring.swap && sh.bf16 {
            // D[n][m]: the lane holds, for its column m (a row of C), 8 consecutive n at v = 0..7 (+ 16 more at v = 8..15): bf16 pairs packed into 4 dwords, one 16-byte store each
            // dstore (pre-shuffle 2): the lane group g owns the wave tile's columns 64 g .. 64 g + 63: piece i (16 columns, regs 0 .. 15) at 64 g + 16 i, two 16-byte stores per piece
            let g8s = b.let_(Op::ShlI32(Opnd::Val(g), Opnd::I32(if ring.dstore { 6 } else { 3 })));
            let row_bytes = b.let_(Op::ShlI32(Opnd::Val(nn), Opnd::I32(1)));
            for i in 0..sh.tm {
                for j in 0..sh.tn {
                    let acc = body.acc[(i * sh.tn + j) as usize];
                    let mr = b.mul_i32(wj, Opnd::I32(sh.tn * 16));
                    let mr = b.add_i32(mr, row0);
                    let mr = b.add_i32(mr, Opnd::I32(j * 16));
                    let mr = b.add_i32(mr, m);
                    let n0 = b.mul_i32(wi, Opnd::I32(sh.tm * 32));
                    let n0 = b.add_i32(n0, col0);
                    let n0 = b.add_i32(n0, Opnd::I32(if ring.dstore { i * 16 } else { i * 32 }));
                    let n0 = b.add_i32(n0, g8s);
                    let rb = b.mul_i32(mr, row_bytes);
                    let nb = b.let_(Op::ShlI32(Opnd::Val(n0), Opnd::I32(1)));
                    let off = b.add_i32(rb, nb);
                    for h in 0..2i32 {
                        let mut parts: Vec<Opnd> = Vec::new();
                        for q in 0..4i32 {
                            let x0 = b.frag_slice(Opnd::Var(acc), (h * 8 + 2 * q) as u8, 1);
                            let x1 = b.frag_slice(Opnd::Var(acc), (h * 8 + 2 * q + 1) as u8, 1);
                            let f0 = b.bitcast_f32(x0);
                            let f1 = b.bitcast_f32(x1);
                            parts.push(Opnd::Val(b.let_(Op::CvtPkBf16F32(Opnd::Val(f0), Opnd::Val(f1)))));
                        }
                        let v4 = b.frag_cat(&parts);
                        let p = b.let_(Op::PtrAdd { base: Opnd::Val(pc), byte_off: Opnd::Val(off) });
                        b.store_f32x4(p, (h * if ring.dstore { 16 } else { 32 }) as u32, v4);
                    }
                }
            }
        } else if epi > 0 {
            // every wave has finished reading the ring (its last window) before any wave writes C into it
            if !persistent {
                b.wait_lds(0);
                b.barrier();
            }
            // wave block (wrows x wcols f32) row-major at wave * wrows * epi_rs, row stride epi_rs (+16 bytes: the two lane groups' rows 8
            // apart fall in different banks)
            let wl0 = if ring.carry || ring.epi_rot {
                // the consumed slot (nkv even: slot 1): waves 0, 1 stage into its A region, waves 2, 3 into its B region, two bands (32 rows x wcols f32) each
                let a1 = ra.at(&SlotIdx::new(1, 1)).base();
                let b1 = rb.at(&SlotIdx::new(1, 1)).base();
                let per_wave = if epi == 7 { wrows * epi_rs } else { 2 * 32 * epi_rs };   // epilogue 7: one whole bf16 wave tile per wave; else two f32 bands
                assert!(2 * per_wave <= bm * row_l && 2 * per_wave <= bn * row_l_b, "carry: four waves x their staging fit the slot's A and B regions");
                b.bind_i32(ev(wid).lt(2).select_i32(a1, b1) + ((ev(wid) & 1) * per_wave))
            } else {
                b.mul_i32(wid, Opnd::I32(wrows * epi_rs))
            };
            let g8 = b.let_(Op::ShlI32(Opnd::Val(g), Opnd::I32(3)));
            let lrow = b.mul_i32(g8, Opnd::I32(epi_rs));
            let m4 = b.let_(Op::ShlI32(Opnd::Val(m), Opnd::I32(if epi == 5 { 1 } else { 2 })));
            // epilogue 6: the lane pair shares a dword column (m & ~1 -> (m >> 1) 4 bytes) and the odd lane takes the odd row of each pair
            let odd = b.let_(Op::AndI32(Opnd::Val(m), Opnd::I32(1)));
            // epilogue 7: the byte selector of the pair permute (even lane {lo(self), lo(neighbour)}, odd lane {hi(neighbour), hi(self)})
            let permsel = {
                let c = b.bind_cond(amdgpu_dsl::ox(Opnd::Val(odd)).ne(0));
                b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(c), a: Opnd::I32(0x0302_0706), b: Opnd::I32(0x0504_0100) })
            };
            // the protocol markers of the staging: (region, slice key, generation) of band `band` of this wave; kind 0 = produce, 1 = consume
            let nb_c: i32 = if ring.epi_bands > 0 { ring.epi_bands as i32 } else { 1 };
            let epi_mark = |b: &mut FnBuilder, kind: u8, band: i32, key: Option<ValueId>| -> ValueId {
                if epi == 4 || epi == 3 {
                    return wid;
                }
                let (name, slice, gen): (&str, ValueId, i32) = if epi_rot_c {
                    let nm = match role {
                        Role::A => "EPIA",
                        Role::B => "EPIB",
                        _ => panic!("the rotating epilogue needs the role copies"),
                    };
                    (nm, key.unwrap_or_else(|| b.bind_i32(ev(wsl) * 2 + (band & 1))), band / 2)
                } else {
                    ("EPIW", key.unwrap_or_else(|| b.bind_i32(ev(wid) * nb_c + band)), 0)
                };
                if kind == 0 {
                    b.tile_produce(name, Opnd::Val(slice), Opnd::I32(gen));
                } else {
                    b.tile_consume(name, Opnd::Val(slice), Opnd::I32(gen));
                }
                slice
            };
            let _ = (&epi_a, &epi_b, &epi_w);
            let lb = b.add_i32(wl0, lrow);
            let lb = b.add_i32(lb, m4);
            let lb2 = {
                let mh = b.let_(Op::LshrI32(Opnd::Val(m), Opnd::I32(1)));
                let mh4 = b.let_(Op::ShlI32(Opnd::Val(mh), Opnd::I32(2)));
                let orow = b.mul_i32(odd, Opnd::I32(epi_rs));
                let x = b.add_i32(wl0, lrow);
                let x = b.add_i32(x, orow);
                b.add_i32(x, mh4)
            };
            if (ring.epi_bands > 0 || ring.carry || ring.epi_rot) && epi == 2 {
                // band i (rows 32 i .. 32 i + 31 of the wave block, 32 x wcols f32 contiguous in LDS): stage it, store it, stage the next while it drains
                let r0 = b.mul_i32(wi, Opnd::I32(wrows));
                let r0 = b.add_i32(r0, row0);
                let c0 = b.mul_i32(wj, Opnd::I32(wcols));
                let c0 = b.add_i32(c0, col0);
                let lin = b.mul_i32(r0, nn);
                let lin = b.add_i32(lin, c0);
                let org = b.let_(Op::ShlI32(Opnd::Val(lin), Opnd::I32(2)));
                let org_s = b.let_(Op::ReadFirstLane(Opnd::Val(org)));
                let wl0_s = b.let_(Op::ReadFirstLane(Opnd::Val(wl0)));
                let per = if ring.carry || ring.epi_rot { 1 } else { sh.tm / ring.epi_bands as i32 };   // 32-row blocks per band
                let tile = TensorTile { data_size: 4, tensor_dim: [Opnd::I32(wcols), Opnd::I32(32 * per)], stride0: Opnd::Val(nn), tile: [wcols as u16, (32 * per) as u16], pad: None, wg_mask: 0 };
                for i in 0..sh.tm {
                    if (ring.carry || ring.epi_rot) && i >= 2 {
                        b.wait_tensor(1);   // the store of band i - 2 (and, in order, the loads before it) is done: its LDS band is free
                    }
                    let boff = if ring.carry || ring.epi_rot { (i & 1) * 32 * epi_rs } else { i * 32 * epi_rs };
                    // rotating epilogue: the band's address derives from its slice key (the verifier requires it): region base + key * slice bytes
                    let mut band_base: Option<ValueId> = None;
                    let mut band_key: Option<ValueId> = None;
                    let bi = if epi_rot_c {
                        let key = epi_mark(b, 0, i, None);
                        band_key = Some(key);
                        let epr = match role {
                            Role::A => epi_a.as_ref().expect("EPIA"),
                            _ => epi_b.as_ref().expect("EPIB"),
                        };
                        let bb = b.bind_i32(epr.mine(key).base());
                        band_base = Some(bb);
                        let t1 = b.add_i32(bb, lrow);
                        b.add_i32(t1, m4)
                    } else {
                        if i % per == 0 {
                            epi_mark(b, 0, i / per, None);
                        }
                        b.add_i32(lb, Opnd::I32(boff))
                    };
                    for j in 0..sh.tn {
                        let acc = body.acc[(i * sh.tn + j) as usize];
                        let bi2 = b.add_i32(lb2, Opnd::I32(boff));
if epi == 7 {
// bf16 pairs: round the lane's row pairs first (all in one MSB window: the accumulators are read by `v_cvt_pk_bf16_f32` only), swap the packed pairs with the neighbour lane, and
// pick the halves with one byte permute per pair (the even lane builds {E[r], O[r]} of the even row, the odd lane {E[r + 1], O[r + 1]}): 3 VALU per stored dword, no selects
let mut pks: Vec<ValueId> = Vec::new();
for q in 0..8i32 {
    let xa = b.frag_slice(Opnd::Var(acc), (2 * q) as u8, 1);
    let xc = b.frag_slice(Opnd::Var(acc), (2 * q + 1) as u8, 1);
    let fa = b.bitcast_f32(xa);
    let fc = b.bitcast_f32(xc);
    pks.push(b.let_(Op::CvtPkBf16F32(Opnd::Val(fa), Opnd::Val(fc))));
}
let mut zs: Vec<ValueId> = Vec::new();
for q in 0..8usize {
    zs.push(b.let_(Op::DppQuadPerm { x: Opnd::Val(pks[q]), perm: [1, 0, 3, 2] }));
}
for q in 0..8i32 {
    let w = b.let_(Op::PermB32(Opnd::Val(zs[q as usize]), Opnd::Val(pks[q as usize]), Opnd::Val(permsel)));
    let rowbase = if q < 4 { 2 * q } else { 2 * q + 8 };
    let addr = b.bind_i32(ev(bi2) + (rowbase * epi_rs + j * 32));
    b.store_lds_b32(addr, w);
}
} else if epi == 6 {
                        // bf16 pairs through a lane exchange: lanes (2k, 2k + 1) hold columns n, n + 1 of the same rows; the even lane keeps the even accumulator rows of the pair, the odd lane the odd ones: each
                        // sends the row the other keeps (`quad_perm` swap), rounds the pair with one `v_cvt_pk_bf16_f32` and stores the dword (half the stores of the f32 staging, 16-bit data)
                        for q in 0..8i32 {
                            let xa = b.frag_slice(Opnd::Var(acc), (2 * q) as u8, 1);
                            let xc = b.frag_slice(Opnd::Var(acc), (2 * q + 1) as u8, 1);
                            let oddc = b.bind_cond(amdgpu_dsl::ox(Opnd::Val(odd)).ne(0));
                        let s = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(oddc), a: Opnd::Val(xa), b: Opnd::Val(xc) });
                            let z = b.let_(Op::DppQuadPerm { x: Opnd::Val(s), perm: [1, 0, 3, 2] });
                            let fa = b.bitcast_f32(xa);
                            let fc = b.bitcast_f32(xc);
                            let fz = b.bitcast_f32(z);
                            let pk_even = b.let_(Op::CvtPkBf16F32(Opnd::Val(fa), Opnd::Val(fz)));
                            let pk_odd = b.let_(Op::CvtPkBf16F32(Opnd::Val(fz), Opnd::Val(fc)));
                            let pk = b.let_(Op::Select { ty: DType::U32, cond: Opnd::Val(oddc), a: Opnd::Val(pk_odd), b: Opnd::Val(pk_even) });
                            let rowbase = if q < 4 { 2 * q } else { 2 * q + 8 };
                            let addr = b.bind_i32(ev(bi2) + (rowbase * epi_rs + j * 32));
                            b.store_lds_b32(addr, pk);
                        }
                        } else {
                        for v in 0..16i32 {
                            let rowv = (v % 8) + 16 * (v / 8);
                            let addr = b.bind_i32(ev(bi) + (rowv * epi_rs + j * if epi == 5 { 32 } else { 64 }));
                            let x = b.frag_slice(Opnd::Var(acc), v as u8, 1);
                            if epi == 5 {
                                let f = b.bitcast_f32(x);
                                let p = b.let_(Op::CvtPkBf16F32(Opnd::Val(f), Opnd::Val(f)));
                                b.store_lds(addr, p, MemTy::U16, false);
                            } else {
                                b.store_lds_b32(addr, x);
                            }
                        }
                        }
                    }
                    if (i + 1) % per == 0 {
                        b.tile_end();
                        b.wait_lds(0);
                        let i0 = i + 1 - per;   // the band's first 32-row block
                        let band_bytes = b.mul_i32(nn, Opnd::I32(32 * 4 * i0));
                        let org_i = b.add_i32(org_s, band_bytes);
                        let org_i = b.let_(Op::ReadFirstLane(Opnd::Val(org_i)));
                        let lds_i = match band_base {
                            Some(bb) => b.let_(Op::ReadFirstLane(Opnd::Val(bb))),
                            None => b.add_i32(wl0_s, Opnd::I32(i0 * 32 * epi_rs)),
                        };
                        let (g0, g1) = b.tensor_desc_2d(&tile, Opnd::Val(pc), Opnd::Val(org_i), Opnd::Val(lds_i));
                        epi_mark(b, 1, if epi_rot_c { i0 } else { i0 / per }, band_key);
                        if !name.contains("_nostore") {   // (timing-only experiment: the staged tile is never written to C)
                            b.tensor_store_from_lds(Opnd::Val(g0), Opnd::Val(g1), None, amdgpu_dsl::TdmCpol::default());
                        }
                        b.tile_end();
                    }
                }
                if !name.contains("_dov") {
                    b.wait_tensor(0);   // (drain overlap: the stores stay in flight into the next tile)
                }
            } else {
            // carry + bf16 epilogue 7: the wave's whole tile (32 KiB) in its private slice of the consumed slot's A / B region (key = the wave in its role); the addresses derive from the slice base
            let rot7 = epi_rot_c && epi == 7;
            let nm7 = if rot7 { if role == Role::A { "EPIA" } else { "EPIB" } } else { "" };
            let wb7: Option<ValueId> = if rot7 {
                let epr = if role == Role::A { epi_a.as_ref().expect("EPIA") } else { epi_b.as_ref().expect("EPIB") };
                Some(b.bind_i32(epr.mine(wsl).base()))
            } else {
                None
            };
            if rot7 {
                b.tile_produce(nm7, Opnd::Val(wsl), Opnd::I32(0));
            } else {
                epi_mark(b, 0, 0, None);
            }
            let (lb, lb2, wl0) = if let Some(wb) = wb7 {
                let t1 = b.add_i32(wb, lrow);
                let lbx = b.add_i32(t1, m4);
                let mhx = b.let_(Op::LshrI32(Opnd::Val(m), Opnd::I32(1)));
                let mh4x = b.let_(Op::ShlI32(Opnd::Val(mhx), Opnd::I32(2)));
                let orx = b.mul_i32(odd, Opnd::I32(epi_rs));
                let t2 = b.add_i32(t1, orx);
                let lb2x = b.add_i32(t2, mh4x);
                (lbx, lb2x, wb)
            } else {
                (lb, lb2, wl0)
            };
            for i in 0..sh.tm {
                let bi = b.add_i32(lb, Opnd::I32(i * 32 * epi_rs));
                for j in 0..sh.tn {
                    let acc = body.acc[(i * sh.tn + j) as usize];
                    let bi2 = b.add_i32(lb2, Opnd::I32(i * 32 * epi_rs));
if epi == 7 {
// bf16 pairs: round the lane's row pairs first (all in one MSB window: the accumulators are read by `v_cvt_pk_bf16_f32` only), swap the packed pairs with the neighbour lane, and
// pick the halves with one byte permute per pair (the even lane builds {E[r], O[r]} of the even row, the odd lane {E[r + 1], O[r + 1]}): 3 VALU per stored dword, no selects
let mut pks: Vec<ValueId> = Vec::new();
for q in 0..8i32 {
    let xa = b.frag_slice(Opnd::Var(acc), (2 * q) as u8, 1);
    let xc = b.frag_slice(Opnd::Var(acc), (2 * q + 1) as u8, 1);
    let fa = b.bitcast_f32(xa);
    let fc = b.bitcast_f32(xc);
    pks.push(b.let_(Op::CvtPkBf16F32(Opnd::Val(fa), Opnd::Val(fc))));
}
let mut zs: Vec<ValueId> = Vec::new();
for q in 0..8usize {
    zs.push(b.let_(Op::DppQuadPerm { x: Opnd::Val(pks[q]), perm: [1, 0, 3, 2] }));
}
for q in 0..8i32 {
    let w = b.let_(Op::PermB32(Opnd::Val(zs[q as usize]), Opnd::Val(pks[q as usize]), Opnd::Val(permsel)));
    let rowbase = if q < 4 { 2 * q } else { 2 * q + 8 };
    let addr = b.bind_i32(ev(bi2) + (rowbase * epi_rs + j * 32));
    b.store_lds_b32(addr, w);
}
} else if epi == 6 {
                    // bf16 pairs through a lane exchange: lanes (2k, 2k + 1) hold columns n, n + 1 of the same rows; the even lane keeps the even accumulator rows of the pair, the odd lane the odd ones: each
                    // sends the row the other keeps (`quad_perm` swap), rounds the pair with one `v_cvt_pk_bf16_f32` and stores the dword (half the stores of the f32 staging, 16-bit data)
                    for q in 0..8i32 {
                        let xa = b.frag_slice(Opnd::Var(acc), (2 * q) as u8, 1);
                        let xc = b.frag_slice(Opnd::Var(acc), (2 * q + 1) as u8, 1);
                        let oddc = b.bind_cond(amdgpu_dsl::ox(Opnd::Val(odd)).ne(0));
                        let s = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(oddc), a: Opnd::Val(xa), b: Opnd::Val(xc) });
                        let z = b.let_(Op::DppQuadPerm { x: Opnd::Val(s), perm: [1, 0, 3, 2] });
                        let fa = b.bitcast_f32(xa);
                        let fc = b.bitcast_f32(xc);
                        let fz = b.bitcast_f32(z);
                        let pk_even = b.let_(Op::CvtPkBf16F32(Opnd::Val(fa), Opnd::Val(fz)));
                        let pk_odd = b.let_(Op::CvtPkBf16F32(Opnd::Val(fz), Opnd::Val(fc)));
                        let pk = b.let_(Op::Select { ty: DType::U32, cond: Opnd::Val(oddc), a: Opnd::Val(pk_odd), b: Opnd::Val(pk_even) });
                        let rowbase = if q < 4 { 2 * q } else { 2 * q + 8 };
                        let addr = b.bind_i32(ev(bi2) + (rowbase * epi_rs + j * 32));
                        b.store_lds_b32(addr, pk);
                    }
                    } else {
                    for v in 0..16i32 {
                        let rowv = (v % 8) + 16 * (v / 8);
                        let addr = b.bind_i32(ev(bi) + (rowv * epi_rs + j * if epi == 5 { 32 } else { 64 }));
                        let x = b.frag_slice(Opnd::Var(acc), v as u8, 1);
                        if epi == 5 {
                            let f = b.bitcast_f32(x);
                            let p = b.let_(Op::CvtPkBf16F32(Opnd::Val(f), Opnd::Val(f)));
                            b.store_lds(addr, p, MemTy::U16, false);
                        } else {
                            b.store_lds_b32(addr, x);
                        }
                    }
                    }
                }
            }
            b.tile_end();
            b.wait_lds(0);
            let t_e1 = if ring.stamps { let c = b.shader_cycles(); Some(b.let_(Op::PtrLo(Opnd::Val(c)))) } else { None };
            // the wave's C block origin (f32 elements): rows row0 + wi * wrows, columns col0 + wj * wcols
            let r0 = b.mul_i32(wi, Opnd::I32(wrows));
            let r0 = b.add_i32(r0, row0);
            let c0 = b.mul_i32(wj, Opnd::I32(wcols));
            let c0 = b.add_i32(c0, col0);
            let lin = b.mul_i32(r0, nn);
            let lin = b.add_i32(lin, c0);
            let org = b.let_(Op::ShlI32(Opnd::Val(lin), Opnd::I32(if epi == 5 || epi == 6 || epi == 7 { 1 } else { 2 })));
            if epi == 1 {
                // rows back as b128: lane l holds columns 4 l .. 4 l + 3 of a row (wcols / 4 lanes per row)
                assert!(wcols % 4 == 0 && 32 % (wcols / 4) == 0 || (wcols / 4) % 32 == 0, "rows split over the lanes");
                let lanes_per_row = wcols / 4;
                assert!(lanes_per_row % 32 == 0 || 32 % lanes_per_row == 0);
                let (rows_per_inst, chunks) = if lanes_per_row >= 32 { (1, lanes_per_row / 32) } else { (32 / lanes_per_row, 1) };
                assert!(rows_per_inst == 1, "a wave block of at least 128 columns");
                let l16 = b.let_(Op::ShlI32(Opnd::Val(lane), Opnd::I32(4)));
                let lr = b.add_i32(wl0, l16);
                let cols_b = b.let_(Op::ShlI32(Opnd::Val(nn), Opnd::I32(2)));
                let gofs = b.add_i32(org, l16);
                epi_mark(b, 1, 0, None);
                for q in 0..wrows {
                    for ch in 0..chunks {
                        let la = b.bind_i32(ev(lr) + (q * epi_rs + ch * 512));
                        let v4 = b.load_lds_b128(la);
                        let rq = b.mul_i32(cols_b, Opnd::I32(q));
                        let off = b.add_i32(gofs, rq);
                        let off = if ch == 0 { off } else { b.add_i32(off, Opnd::I32(ch * 512)) };
                        let p = b.let_(Op::PtrAdd { base: Opnd::Val(pc), byte_off: Opnd::Val(off) });
                        b.store_f32x4(p, 0, v4);
                    }
                }
                b.tile_end();
            } else {
                // one tensor store per wave: the block (wcols x wrows f32) from LDS (rows padded by 4 dwords) to C (row stride N)
                let tile = TensorTile { data_size: if epi == 5 || epi == 6 || epi == 7 { 2 } else { 4 }, tensor_dim: [Opnd::I32(wcols), Opnd::I32(wrows)], stride0: Opnd::Val(nn), tile: [wcols as u16, wrows as u16], pad: None, wg_mask: 0 };
                // (the origin and the LDS base are wave-uniform: scalar descriptor words)
                let org_s = b.let_(Op::ReadFirstLane(Opnd::Val(org)));
                let wl0_s = b.let_(Op::ReadFirstLane(Opnd::Val(wl0)));
                let (g0, g1) = b.tensor_desc_2d(&tile, Opnd::Val(pc), Opnd::Val(org_s), Opnd::Val(wl0_s));
                if rot7 {
                    b.tile_consume(nm7, Opnd::Val(wsl), Opnd::I32(0));
                } else {
                    epi_mark(b, 1, 0, None);
                }
                if !name.contains("_nostore") {   // (timing-only experiment)
                    b.tensor_store_from_lds(Opnd::Val(g0), Opnd::Val(g1), None, amdgpu_dsl::TdmCpol::default());
                }
                b.tile_end();
                let t_e2 = if ring.stamps { let c = b.shader_cycles(); Some(b.let_(Op::PtrLo(Opnd::Val(c)))) } else { None };
                if let (Some(e1), Some(e2)) = (t_e1, t_e2) {
                    let gxm = b.let_(Op::AndI32(Opnd::Val(wgx), Opnd::I32(63)));
                    let wgl = b.bind_i32(ev(wgy) * 64 + ev(gxm));
                    let rec = b.bind_i32(((ev(wgl) << 2) + ev(w)) * 64);
                    b.stamp_store(Opnd::Val(pdbg), Opnd::Val(rec), 9, e1);
                    b.stamp_store(Opnd::Val(pdbg), Opnd::Val(rec), 10, e2);
                }
                b.wait_tensor(0);
            }
            }
            if persistent {
                // the next tile's first stage writes the ring: every wave's staging reads are done
                b.wait_lds(0);
                b.barrier();
            }
        } else {
        // C: wave (wi, wj), block (i, j): rows R + v % 8 + 8 h + 16 (v / 8), column m
        let esh = if sh.bf16 { 1 } else { 2 };   // log2 of the output element size
        let cols_l = b.let_(Op::ShlI32(Opnd::Val(nn), Opnd::I32(esh)));
        let g8 = b.let_(Op::ShlI32(Opnd::Val(g), Opnd::I32(3)));
        for i in 0..sh.tm {
            for j in 0..sh.tn {
                let acc = body.acc[(i * sh.tn + j) as usize];
                // first row of the block (the lane's row group) and the lane's column
                let r0 = b.let_(Op::MulI32(Opnd::Val(wi), Opnd::I32(sh.tm * 32)));
                let r0 = b.add_i32(r0, row0);
                let r0 = b.add_i32(r0, Opnd::I32(i * 32));
                let r0 = b.add_i32(r0, g8);
                let c0 = b.let_(Op::MulI32(Opnd::Val(wj), Opnd::I32(sh.tn * 16)));
                let c0 = b.add_i32(c0, col0);
                let c0 = b.add_i32(c0, Opnd::I32(j * 16));
                let c0 = b.add_i32(c0, m);
                let lin = b.mul_i32(r0, nn);
                let lin = b.add_i32(lin, c0);
                let off0 = b.let_(Op::ShlI32(Opnd::Val(lin), Opnd::I32(esh)));
                for v in 0..16i32 {
                    let rowv = (v % 8) + 16 * (v / 8);
                    let off = if rowv == 0 { off0 } else { let rb_ = b.mul_i32(cols_l, Opnd::I32(rowv)); b.add_i32(off0, rb_) };
                    let q = b.let_(Op::PtrAdd { base: Opnd::Val(pc), byte_off: Opnd::Val(off) });
                    let x = b.frag_slice(Opnd::Var(acc), v as u8, 1);
                    if sh.bf16 {
                        // the accumulator rounded to bf16 (RNE) in the low half of a dword, stored as 16 bits
                        let xf = b.bitcast_f32(x);
                        let p = b.let_(Op::CvtPkBf16F32(Opnd::Val(xf), Opnd::Val(xf)));
                        b.store_u16(q, 0, p);
                    } else {
                        b.store_global(q, 0, x, MemTy::B32, false);
                    }
                }
            }
        }
        }
        if let (Some(ta), Some(tb), Some(tcv)) = (ts_a, ts_b, tc_var) {
            let tc_end = cyc_now(b);
            let _ = tcv;
            let gxm = b.let_(Op::AndI32(Opnd::Val(wgx), Opnd::I32(63)));
            let wgl = b.bind_i32(ev(wgy) * 64 + ev(gxm));
            let rec = b.bind_i32(((ev(wgl) << 2) + ev(w)) * 64);
            b.stamp_store(Opnd::Val(pdbg), Opnd::Val(rec), 11, ta);
            if !ring.carry {
                b.stamp_store(Opnd::Val(pdbg), Opnd::Val(rec), 12, tb);
            } else {
                let _ = tb;   // (carry: two stamps only, the scalar budget is full)
                b.stamp_store(Opnd::Val(pdbg), Opnd::Val(rec), 12, ta);
            }
            b.stamp_store(Opnd::Val(pdbg), Opnd::Val(rec), 13, tc_end);
        }
        if let Some(tp) = t_post {
            let c = b.shader_cycles();
            let t_end = b.let_(Op::PtrLo(Opnd::Val(c)));
            let gxm = b.let_(Op::AndI32(Opnd::Val(wgx), Opnd::I32(63)));
            let wgl = b.bind_i32(ev(wgy) * 64 + ev(gxm));
            let rec = b.bind_i32(((ev(wgl) << 2) + ev(w)) * 64);
            let l0 = b.let_(Op::AddI32(Opnd::Var(body.stamp_vars[5]), Opnd::I32(0)));
            b.stamp_store(Opnd::Val(pdbg), Opnd::Val(rec), 5, l0);
            b.stamp_store(Opnd::Val(pdbg), Opnd::Val(rec), 6, tp);
            b.stamp_store(Opnd::Val(pdbg), Opnd::Val(rec), 7, t_end);
            b.stamp_store(Opnd::Val(pdbg), Opnd::Val(rec), 8, t_start);
        }
    };
    if ring.roles {
        // two code copies by wave: waves 0, 1 (role A) and waves 2, 3 (role B), the same barrier structure in both
        let is_a = b.bind_cond(ev(wid).lt(2));
        let roles = Roles { is_a, wave_in_group: wsl, group: 2 };
        roles.each(&mut b, |b, role| emit(b, role));
    } else {
        emit(&mut b, Role::All);
    }
    if let Some(vy) = persist_var {
        let ystep = b.let_(Op::KernargI32 { offset: 56 });
        let tyk = b.let_(Op::KernargI32 { offset: 48 });
        let ny = b.bind_i32(amdgpu_dsl::varx(vy) + ev(ystep));
        b.set_var(vy, Opnd::Val(ny));
        if let Some(kv) = rast_kv {
            let k1 = b.bind_i32(amdgpu_dsl::varx(kv) + 1);
            b.set_var(kv, Opnd::Val(k1));
        }
        if let Some(fv) = first_var {
            let zero_c = b.c_i32(0);
            b.set_var(fv, Opnd::Val(zero_c));
        }
        if let Some(tcv) = tc_var {
            let n1 = b.bind_i32(amdgpu_dsl::varx(tcv) + 1);
            b.set_var(tcv, Opnd::Val(n1));
        }
        let done = b.bind_cond(ev(ny).ge(ev(tyk)));
        b.break_if(done);
        b.end_loop();
        if ring.epilogue_lds == 4 || ring.carry || name.contains("_vnocarry2") || name.contains("_vchunk") {
            b.wait_tensor(0);   // (carry: the stage of the tile after the last, clamped and unused)
        }
        if let Some(ovl) = ovl_ctx.clone() {
            // the last tile's packed accumulators (a persistent launch runs at least one tile)
            for g in 0..ovl.groups {
                ovl.store_group(&mut b, pc, sh.tm, g);
            }
        }
    }
    let mut f = b.finish();
    f.lower_opts.extend(["dce"].iter().map(|s| s.to_string()).chain(DEFAULT_SCALAR.iter().map(|s| s.to_string())));
    if persistent {
        f.lower_opts.push("zeroinit".to_string());
    }
    if ring.racompact {
        f.lower_opts.push("racompact".to_string());
    }
    if name.contains("_ralru") {
        f.lower_opts.push("ralru".to_string());   // least-recently-freed register allocation: the register of a new fragment is the one whose last reader is oldest (no WAR waits in mode 2)
    }
    if name.contains("_msbg") {
        f.lower_opts.push("msbgroup".to_string());   // group instructions by VGPR window: fewer s_set_vgpr_msb switches (gfx1250 msbgroup pass)
    }
    if name.contains("_vsch") {
        // the scheduler recipe measured on the 4-slot loop (backend's order rung): VGPR pressure limit near the file, LDS-read hoisting, reordering, a matrix op's late source reads protected by a 32-cycle load distance; plus in-place fragment loads (phi coalescing)
        f.lower_opts.push("phicoalesce".to_string());
        let mut so = "reorder,ldshoist,limit=1000,wmmawar=32".to_string();
        if name.contains("_msbtie") {
            so.push_str(",msbtie");
        }
        f.sched_opts = Some(so);
    }
    if name.contains("_mulshl") {
        f.lower_opts.push("mulshl".to_string());
    }
    if name.contains("_whold8") {
        f.lower_opts.push("wmmahold=8".to_string());
    }
    if name.contains("_whold12") {
        f.lower_opts.push("wmmahold=12".to_string());
    }
    if name.contains("_whold16") {
        f.lower_opts.push("wmmahold=16".to_string());
    }
    if name.contains("_op1") && !name.contains("_op1b") {
        f.lower_opts.push("tdmsel".to_string());   // one tensor load per wave: the arm select is an if-conversion (s_cselect of the differing words), no branch
    }
    if name.contains("_mode2") {
        f.lower_opts.push("mode2".to_string());   // the relaxed scheduling mode 2 with the compiler's verified s_wait_alu waits (GV-1250-MODE2-WAIT)
    }
    if name.contains("_xb2") {
        f.kd.push(("sched_xdl_nostall".into(), 1));   // SCHED_MODE bit 2 (DISABLE_XDL_ARB_STALL = 1): back-to-back XDL WMMA issue
    }
    if name.contains("_cfopt") {
        f.lower_opts.push("ifskip".to_string());       // inline conditional s_barrier_signal (atomic compare + branch, no block split)
        f.lower_opts.push("cfclean".to_string());      // merge single-predecessor linear blocks + forward empty jumps
        f.lower_opts.push("wcse".to_string());         // dominator cross-block SSA CSE on the bweave unit graph
        f.kd.push(("cfclean".into(), 1));              // elide empty blocks and invert fallthrough conditional branches in emitter
    }
    if name.contains("_cfe") {
        f.lower_opts.push("cfclean".to_string());      // merge single-predecessor linear blocks + forward empty jumps (without inlining `ifskip` inside loops)
        f.lower_opts.push("wcse".to_string());         // dominator cross-block SSA CSE on the bweave unit graph
        f.kd.push(("cfclean".into(), 1));              // elide empty blocks and invert fallthrough conditional branches in emitter
    }
    if name.contains("_wbatch") {
        f.kd.push(("wmma_wait_batch".into(), 1));
    }
    if name.contains("_rwide") {
        f.kd.push(("wmma_reuse".into(), 2));   // wide operand reuse across intervening ds_load / s_set_vgpr_msb / SALU (checked by GV-1250-WMMA-REUSE)
    }
    if name.contains("_lp2048") {
        f.kd.push(("loop_pad:1".into(), 2048));
        f.kd.push(("loop_pad:2".into(), 2048));
    }
    if name.contains("_vloop") {
        f.kd.push(("preload_max".into(), 20));   // preload all 80B of kernarg (up to 20 dwords) when SGPRs fit
    }
    if name.contains("_zc") {
        f.lower_opts.push("zeroc".to_string());   // the peeled first step's zero-C WMMAs take src2 = inline 0 and drop accumulator zeroing moves
    }
    if persistent {
        // the launch-grid contract (tests/gpu/g1250_launch_grid.h): 1 = persistent cluster (grid (TX, GYS)), 2 = persistent without cluster
        f.kd.push(("persistent_grid".into(), if sh.cx * sh.cy > 1 { 1 } else { 2 }));
    }
    if ring.scale_shuf {
        f.kd.push(("scale_preshuffle".into(), 1));   // the E8M0 scales of A and B in the aiter layout [rows / 32][K / 128][32 rows][4 bytes] (host SCALE_SHUF=1): a launch with row-major scales is refused
    }
    if ring.pre3 && ring.natural && ring.b_rowmajor {
        f.kd.push(("b_preshuffle".into(), 6));   // 6 = aiter's BpreShuffle contract: the weights in 16 x 16-byte tiles in natural row order (shuffle_weight_f4), the plain shuffled SB, ROW-MAJOR activations (the swapped epilogue's row exchange is done by the staging addresses)
    } else if ring.pre3 && ring.natural {
        f.kd.push(("b_preshuffle".into(), 3));   // 3 = the vendor's ABpreShuffle layout (aiter): A and B in 16 x 16-byte tiles, natural row order, plain shuffled scales; the swapped epilogue's row exchange is done by the lane addressing
    } else if ring.pre3 && ring.preshuf && ring.b_rowmajor {
        f.kd.push(("b_preshuffle".into(), 5));   // 5 = 4 with a row-major B RING (the swapped bf16 kernels: the activations stay row-major, the weights are 1 + 3: rows 3 / 4 exchanged, then 16 x 16-byte tiles)
    } else if ring.pre3 && ring.preshuf {
        f.kd.push(("b_preshuffle".into(), 4));   // 4 = 1 + 3: B rows 3 / 4 exchanged (the swapped-operand bf16 epilogue), then A and B in 16 x 16-byte tiles
    } else if ring.pre3 {
        f.kd.push(("b_preshuffle".into(), 3));   // A and B in 16 x 16-byte tiles `[row / 16][byte / 16][row % 16][byte % 16]`
    } else if ring.preshuf {
        f.kd.push(("b_preshuffle".into(), if ring.dstore { 2 } else { 1 }));   // the B matrix (and its scales) must be pre-shuffled on the host: declared in the code-object metadata, the hosts refuse an unshuffled B
    }
    if clustered {
        f.kd.push(("cluster_dims".into(), (cx * cy) as i64));   // the launch must declare the cluster (and divide the grid by it)
    }
    // the output element type (code-object metadata `.amdc_out_type`): the hosts refuse a launch whose C layout (OUT_BF16) differs
    f.kd.push(("out_type".into(), if sh.bf16 { 2 } else { 1 }));
    f
}
