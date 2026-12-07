//! gfx1250 MLA decode, wave-split (`mla_g1250_qh16_ws`): the 4 waves of a work-group split the sequence's KV pages (wave w: pages w, w + 4, ..),
//! each with its own private 2-slot page ring, its own online softmax and its own O accumulator over all 512 V dims - no barrier and no
//! cross-wave LDS traffic inside the loop. One LDS merge of the four (max, sum, O) partials at the end (flash-decoding inside the work-group).
//! Same ABI, layouts and host contract as `mla_g1250_qh16` (crates/amdgpu-kernels/src/probes/g1250_mla.rs).
//!
//! Per page and wave: S^T for the page's 64 tokens as 4 WMMA tiles of 16 tokens (9 fp8 WMMA 16x16x64 each: lane (m, g) holds head m, tokens
//! 16 j + 8 g + r); those 4 x 8 values per lane are exactly the A fragment of P (16 heads x 64 tokens), so P never leaves the registers; PV
//! over the 32 tiles of 16 V dims (32 WMMA, V by `ds_load_tr8_b64`). The row maximum combines the two lane halves with `v_permlane16_swap`;
//! the rescale factor of the O rows (heads 8 g + r) is transposed through a wave-private LDS hop.

use amdgpu_dsl::{ev, CmpPred, CmpTy, DType, Ext, FnBuilder, Function, MemTy, Op, Opnd, TdmCpol, TensorTile, ValueId, VarId, WmmaKind};
use amdgpu_stage::attention::mla::{PageLayout, DV, PAGE_BYTES, PAGE_TOKENS, ROPE_OFF};
use amdgpu_stage::gemm::tdm::tdm_group0;
use amdgpu_stage::weave::{Units, Weaver};
use amdgpu_tile::shared::{Layout, LdsPlan, SlotIdx};

pub const MLA_WS_NAME: &str = "mla_g1250_qh16_ws";
const MAX_PAGES: i32 = 1024;
/// V dim tiles of 16 (the whole 512)
const NT: usize = 32;
/// workspace bytes per (sequence, split) of the KV-split form: O 16 x 512 f32, then the 16 maxima and the 16 sums
pub const WS_BYTES: i64 = (16 * 512 + 32) * 4;

fn branch_bits_lean(bits: u32) -> bool {
    let lean = bits & 65536 != 0;
    // without the tail form a padded page is fully masked: its logits are all -1e30 and every wave has a real page before it (finite
    // running max), so exp2 still underflows to 0 and the page adds nothing

    lean
}

/// The direct bf16 stores of an O tile's 8 rows (lane (m, g): rows 8 g + r, dim col0 + m) packed to 4 bytes: lanes m, m ^ 1 swap one
/// row of each row pair (DPP quad_perm xor 1); the even lane stores (row r, dims m, m + 1), the odd lane (row r + 1, dims m - 1, m).
/// `prs[q]`: the lane's pointer for row pair q (row 8 g + 2 q + p, dim col0 + m - p; p = m & 1); `off`: the tile's byte offset.
fn store_rows_packed(b: &mut FnBuilder, y: &[ValueId], odd: ValueId, prs: &[ValueId], off: u32) {
    for q in 0..4usize {
        let (r0, r1) = (y[2 * q], y[2 * q + 1]);
        let send = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(odd), a: Opnd::Val(r0), b: Opnd::Val(r1) });
        let sb = b.let_(Op::BitcastI32(Opnd::Val(send)));
        let rv = b.let_(Op::DppQuadPerm { x: Opnd::Val(sb), perm: [1, 0, 3, 2] });
        let rvf = f32_of(b, rv);
        let lo = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(odd), a: Opnd::Val(rvf), b: Opnd::Val(r0) });
        let hi = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(odd), a: Opnd::Val(r1), b: Opnd::Val(rvf) });
        let h = b.cvt_pk_bf16_f32(lo, hi);
        b.store_global(prs[q], off, h, MemTy::B32, false);
    }
}

/// The per-lane row-pair pointers for `store_rows_packed`: R[b][8 g + 2 q + p][col0 + m - p] (bf16).
fn packed_row_ptrs(b: &mut FnBuilder, pr: ValueId, bidx: ValueId, g: ValueId, m: ValueId, col0: amdgpu_dsl::I32) -> (ValueId, Vec<ValueId>) {
    let par = b.bind_i32(ev(m) & 1);
    let odd = b.cmp(CmpPred::Eq, CmpTy::I32, par, Opnd::I32(1));
    let base = b.bind_i32((ev(bidx) * 16 + ev(g) * 8 + ev(par)) * 1024 + (col0 + (ev(m) & 14)) * 2);
    let prs = (0..4i32)
        .map(|q| {
            let o = b.bind_i32(ev(base) + q * 2048);
            b.let_(Op::PtrAdd { base: Opnd::Val(pr), byte_off: Opnd::Val(o) })
        })
        .collect();
    (odd, prs)
}

/// 8-byte form: a 4 x 4 transpose inside each lane quad (DPP xor 1 on f32, then xor 2 on the packed bf16 pairs); lane m stores row
/// 8 g + 4 q + (m & 1) + 2 ((m >> 1) & 1), dims col0 + (m & 12) .. + 3. `prs[q]` (q = 0, 1) from `packed8_row_ptrs`.
fn store_rows_packed8(b: &mut FnBuilder, y: &[ValueId], odd: ValueId, hi2: ValueId, prs: &[ValueId], off: u32) {
    for q in 0..2usize {
        let mut u = Vec::new();
        for s in 0..2usize {
            let (r0, r1) = (y[4 * q + 2 * s], y[4 * q + 2 * s + 1]);
            let send = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(odd), a: Opnd::Val(r0), b: Opnd::Val(r1) });
            let sb = b.let_(Op::BitcastI32(Opnd::Val(send)));
            let rv = b.let_(Op::DppQuadPerm { x: Opnd::Val(sb), perm: [1, 0, 3, 2] });
            let rvf = f32_of(b, rv);
            let lo = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(odd), a: Opnd::Val(rvf), b: Opnd::Val(r0) });
            let hi = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(odd), a: Opnd::Val(r1), b: Opnd::Val(rvf) });
            u.push(b.cvt_pk_bf16_f32(lo, hi));
        }
        // u[0]: row 4 q + par, u[1]: row 4 q + 2 + par (dims (m & 14) ..); swap with lane m ^ 2
        let send = b.let_(Op::Select { ty: DType::U32, cond: Opnd::Val(hi2), a: Opnd::Val(u[0]), b: Opnd::Val(u[1]) });
        let rv = b.let_(Op::DppQuadPerm { x: Opnd::Val(send), perm: [2, 3, 0, 1] });
        let w0 = b.let_(Op::Select { ty: DType::U32, cond: Opnd::Val(hi2), a: Opnd::Val(rv), b: Opnd::Val(u[0]) });
        let w1 = b.let_(Op::Select { ty: DType::U32, cond: Opnd::Val(hi2), a: Opnd::Val(u[1]), b: Opnd::Val(rv) });
        let v = b.frag_cat(&[Opnd::Val(w0), Opnd::Val(w1)]);
        b.store_global(prs[q], off, v, MemTy::B64, false);
    }
}

/// 16-byte form: an 8 x 8 transpose inside each group of 8 lanes (DPP xor 1, xor 2 as in `store_rows_packed8`, then xor 4 on the 8-byte
/// halves by DPP row_xmask); lane m stores row 8 g + (m & 1) + 2 ((m >> 1) & 1) + 4 ((m >> 2) & 1), dims col0 + (m & 8) .. + 7.
fn store_rows_packed16(b: &mut FnBuilder, y: &[ValueId], odd: ValueId, hi2: ValueId, hi4: ValueId, pr16: ValueId, off: u32) {
    let mut wq: Vec<(ValueId, ValueId)> = Vec::new();
    for q in 0..2usize {
        let mut u = Vec::new();
        for s in 0..2usize {
            let (r0, r1) = (y[4 * q + 2 * s], y[4 * q + 2 * s + 1]);
            let send = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(odd), a: Opnd::Val(r0), b: Opnd::Val(r1) });
            let sb = b.let_(Op::BitcastI32(Opnd::Val(send)));
            let rv = b.let_(Op::DppQuadPerm { x: Opnd::Val(sb), perm: [1, 0, 3, 2] });
            let rvf = f32_of(b, rv);
            let lo = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(odd), a: Opnd::Val(rvf), b: Opnd::Val(r0) });
            let hi = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(odd), a: Opnd::Val(r1), b: Opnd::Val(rvf) });
            u.push(b.cvt_pk_bf16_f32(lo, hi));
        }
        let send = b.let_(Op::Select { ty: DType::U32, cond: Opnd::Val(hi2), a: Opnd::Val(u[0]), b: Opnd::Val(u[1]) });
        let rv = b.let_(Op::DppQuadPerm { x: Opnd::Val(send), perm: [2, 3, 0, 1] });
        let w0 = b.let_(Op::Select { ty: DType::U32, cond: Opnd::Val(hi2), a: Opnd::Val(rv), b: Opnd::Val(u[0]) });
        let w1 = b.let_(Op::Select { ty: DType::U32, cond: Opnd::Val(hi2), a: Opnd::Val(u[1]), b: Opnd::Val(rv) });
        wq.push((w0, w1));
    }
    // wq[0]: row r0 = par + 2 b2 (dims (m & 12) ..), wq[1]: row r0 + 4; swap one with lane m ^ 4
    let x4 = amdgpu_dsl::Dpp { ctrl: amdgpu_dsl::DppCtrl::RowXmask(4), row_mask: 0xf, bank_mask: 0xf, bound_zero: false };
    let s0 = b.let_(Op::Select { ty: DType::U32, cond: Opnd::Val(hi4), a: Opnd::Val(wq[0].0), b: Opnd::Val(wq[1].0) });
    let s1 = b.let_(Op::Select { ty: DType::U32, cond: Opnd::Val(hi4), a: Opnd::Val(wq[0].1), b: Opnd::Val(wq[1].1) });
    let r0 = b.dpp(x4, s0, s0);
    let r1 = b.dpp(x4, s1, s1);
    let a0 = b.let_(Op::Select { ty: DType::U32, cond: Opnd::Val(hi4), a: Opnd::Val(r0), b: Opnd::Val(wq[0].0) });
    let a1 = b.let_(Op::Select { ty: DType::U32, cond: Opnd::Val(hi4), a: Opnd::Val(r1), b: Opnd::Val(wq[0].1) });
    let a2 = b.let_(Op::Select { ty: DType::U32, cond: Opnd::Val(hi4), a: Opnd::Val(wq[1].0), b: Opnd::Val(r0) });
    let a3 = b.let_(Op::Select { ty: DType::U32, cond: Opnd::Val(hi4), a: Opnd::Val(wq[1].1), b: Opnd::Val(r1) });
    let v = b.frag_cat(&[Opnd::Val(a0), Opnd::Val(a1), Opnd::Val(a2), Opnd::Val(a3)]);
    b.store_global(pr16, off, v, MemTy::B128, false);
}

fn packed16_row_ptr(b: &mut FnBuilder, pr: ValueId, bidx: ValueId, g: ValueId, m: ValueId, col0: amdgpu_dsl::I32) -> (ValueId, ValueId, ValueId, ValueId) {
    let par = b.bind_i32(ev(m) & 1);
    let odd = b.cmp(CmpPred::Eq, CmpTy::I32, par, Opnd::I32(1));
    let b2 = b.bind_i32((ev(m) >> 1) & 1);
    let hi2 = b.cmp(CmpPred::Eq, CmpTy::I32, b2, Opnd::I32(1));
    let b4 = b.bind_i32((ev(m) >> 2) & 1);
    let hi4 = b.cmp(CmpPred::Eq, CmpTy::I32, b4, Opnd::I32(1));
    let base = b.bind_i32((ev(bidx) * 16 + ev(g) * 8 + ev(par) + ev(b2) * 2 + ev(b4) * 4) * 1024 + (col0 + (ev(m) & 8)) * 2);
    let p = b.let_(Op::PtrAdd { base: Opnd::Val(pr), byte_off: Opnd::Val(base) });
    (odd, hi2, hi4, p)
}

/// (bit 52) the per-head value of row 8 g + r for every lane (x: lane m and 16 + m hold head m): two DPP row_share movs per row (row 0 =
/// lanes 0 .. 15 (g = 0) reads lane r, row 1 (g = 1) reads lane 8 + r of its row), instead of 16 readlanes and a blend
pub(crate) fn rows_share(b: &mut FnBuilder, x: ValueId) -> Vec<ValueId> {
    let xb = b.let_(Op::BitcastI32(Opnd::Val(x)));
    (0..8u8)
        .map(|r| {
            let hi = amdgpu_dsl::Dpp { ctrl: amdgpu_dsl::DppCtrl::RowShare(8 + r), row_mask: 0b10, bank_mask: 0xf, bound_zero: false };
            let lo = amdgpu_dsl::Dpp { ctrl: amdgpu_dsl::DppCtrl::RowShare(r), row_mask: 0b01, bank_mask: 0xf, bound_zero: false };
            let t1 = b.dpp(hi, xb, xb);
            let t0 = b.dpp(lo, xb, t1);
            f32_of(b, t0)
        })
        .collect()
}

fn packed8_row_ptrs(b: &mut FnBuilder, pr: ValueId, bidx: ValueId, g: ValueId, m: ValueId, col0: amdgpu_dsl::I32) -> (ValueId, ValueId, Vec<ValueId>) {
    let par = b.bind_i32(ev(m) & 1);
    let odd = b.cmp(CmpPred::Eq, CmpTy::I32, par, Opnd::I32(1));
    let b2 = b.bind_i32((ev(m) >> 1) & 1);
    let hi2 = b.cmp(CmpPred::Eq, CmpTy::I32, b2, Opnd::I32(1));
    let base = b.bind_i32((ev(bidx) * 16 + ev(g) * 8 + ev(par) + ev(b2) * 2) * 1024 + (col0 + (ev(m) & 12)) * 2);
    let prs = (0..2i32)
        .map(|q| {
            let o = b.bind_i32(ev(base) + q * 4096);
            b.let_(Op::PtrAdd { base: Opnd::Val(pr), byte_off: Opnd::Val(o) })
        })
        .collect();
    (odd, hi2, prs)
}

pub(crate) fn f32_of(b: &mut FnBuilder, v: ValueId) -> ValueId {
    b.let_(Op::BitcastF32(Opnd::Val(v)))
}

/// VOPD dual issue for the shipped kernels (lowering token `vopd`; measured on MI450 node 2026-11-20: `_ws` -1.3 .. -4.9 % per shape, every shape
/// MLA_OK)
/// expert scheduling mode 2 (the `mode2` lowering token): the scheduler owns the VALU dependency waits (s_wait_alu), checked on the final
/// text by G5 (GV-1250-MODE2-WAIT); MI450 node: `_ws` -1 .. -3 %, `_ws2` -1 %, `_ws4` -0.5 %, bit-identical outputs
fn with_mode2(mut f: Function) -> Function {
    f.lower_opts.push("mode2".into());
    // fragment loads into the least recently freed registers (fewer mode-2 WAR waits on WMMA operands; 1 wave / SIMD: the whole file is free): -1 .. -4 %
    f.lower_opts.push("ralru".into());
    f
}

fn with_vopd(mut f: Function) -> Function {
    f.lower_opts.push("vopd".to_string());
    f
}

fn with_mla_shipped_opts(mut f: Function) -> Function {
    f.lower_opts.extend(["mode2".into(), "ralru".into(), "vopd".into(), "mulshl".into(), "wcse".into(), "cfopt".into()]);
    f.kd.push(("cfclean".into(), 1));
    f.kd.push(("preload_max".into(), 30));
    f
}

pub fn mla_g1250_qh16_ws() -> Function {
    // the default: scalar loads for the sequence bounds / scales / page ids, full page pairs + an odd tail page
    with_mla_shipped_opts(mla_ws_with(MLA_WS_NAME, false, 64 | 256 | 16384 | 65536 | 131072 | 1048576 | 1073741824 | 2147483648 | (1u64 << 32) | (1u64 << 36) | (1u64 << 41) | (1u64 << 48) | (1u64 << 51) | (1u64 << 52) | (1u64 << 53) | (1u64 << 55) | (1u64 << 56), false))
}

/// `_ws` with the per-page mask and the O rescale branch-free (a select on every page; the rescale on every page).
pub fn mla_g1250_qh16_wsb() -> Function {
    mla_ws_with("mla_g1250_qh16_wsb", false, 3, false)
}

/// bisect aids: only the mask (`_wsbm`) / only the rescale (`_wsbr`) branch-free
/// The cross-page form: page i's softmax and page i - 1's PV in one Free plan phase (interleave hint for the back-end Weaver).
pub fn mla_g1250_qh16_wsp() -> Function {
    mla_ws_with("mla_g1250_qh16_wsp", false, 1, true)
}

/// The intra-page form: per page, the rescale of each group of 4 accumulators interleaved with the previous group's PV WMMAs (branch-free
/// rescale with a select-free row factor; one Free plan phase per page with interleave hints).
pub fn mla_g1250_qh16_wsi() -> Function {
    mla_ws_with("mla_g1250_qh16_wsi", false, 1 | 16, false)
}

/// The KV split across work-groups (grid (S, B)): partials to the workspace; `mla_g1250_qh16_cmb` combines them.
pub fn mla_g1250_qh16_wsk() -> Function {
    with_split_abi(mla_ws_with("mla_g1250_qh16_wsk", false, 1 | 32, false), 1, 0)
}

/// The launch-ABI facts of the KV-split kernels (code-object metadata `.amdc_launch_abi` / `.amdc_split_ws_bytes` /
/// `.amdc_split_ctr_bytes`): the MLA host refuses a launch that does not match (e.g. a split kernel launched like `_ws`).
fn with_split_abi(mut f: Function, abi: i64, ctr_bytes: i64) -> Function {
    f.kd.push(("launch_abi".into(), abi));
    f.kd.push(("split_ws_bytes".into(), WS_BYTES));
    if ctr_bytes > 0 {
        f.kd.push(("split_ctr_bytes".into(), ctr_bytes));
    }
    f
}

/// The combine of the KV-split partials: grid (1, B), thread t = head t / 8, dims 64 (t % 8) ..: max, rescaled sums, bf16 R and the LSE.
pub fn mla_g1250_qh16_cmb() -> Function {
    let mut b = FnBuilder::new("mla_g1250_qh16_cmb", 128);
    let names = ["R", "LSE", "Q", "KV", "LTP", "LTD", "LTL", "QTP", "QS", "KS", "VSC"];
    for (i, n) in names.iter().enumerate() {
        b.arg(n, DType::Ptr, 8 * i as u32, 8);
    }
    for (i, n) in ["out16", "scalar", "qlens", "passes", "stride_page", "log2_page", "stride_q", "flags"].iter().enumerate() {
        b.arg(n, DType::I32, 88 + 4 * i as u32, 4);
    }
    b.arg_tensor("R", Ext::grid_y() * Ext::c(16 * 512 * 2));
    b.arg_tensor("LSE", Ext::grid_y() * Ext::c(16 * 4));
    b.arg_tensor("KS", Ext::c(4));
    b.ka_one_of(100, &[1, 2, 4, 8]);
    b.arg_tensor("VSC", Ext::grid_y() * Ext::ka(100) * Ext::c(WS_BYTES));
    let pr = b.let_(Op::KernargPtr { offset: 0 });
    let plse = b.let_(Op::KernargPtr { offset: 8 });
    let pks = b.let_(Op::KernargPtr { offset: 72 });
    let pws = b.let_(Op::KernargPtr { offset: 80 });
    let s_count = b.let_(Op::KernargI32 { offset: 100 });
    let tid = b.let_(Op::WorkitemId);
    let bidx = b.let_(Op::WorkgroupIdY);
    let z = b.c_i32(0);
    let kq = b.let_(Op::PtrAdd { base: Opnd::Val(pks), byte_off: Opnd::Val(z) });
    let ksv = b.load_global(kq, 0, MemTy::B32);
    let ks = b.read_first_lane(ksv);
    let ksf = f32_of(&mut b, ks);
    let h = b.bind_i32(ev(tid) >> 3);
    let d0 = b.bind_i32((ev(tid) & 7) << 6);
    // pass 1: the maximum over the splits
    let neg = b.c_f32(-1.0e30);
    let zf = b.c_f32(0.0);
    let mut inits = vec![(DType::F32, Opnd::Val(neg)), (DType::F32, Opnd::Val(zf))];
    for _ in 0..64 {
        inits.push((DType::F32, Opnd::Val(zf)));
    }
    let st = b.declare_vars(&inits);
    let (vmx, vl) = (st[0], st[1]);
    let ov: Vec<VarId> = st[2..].to_vec();
    let z0 = b.c_i32(0);
    let lv = b.begin_loop(&[(DType::I32, Opnd::Val(z0))]);
    let si = lv[0];
    b.assume(si, Ext::c(0), Ext::c(7));
    let smax = b.bind_i32(ev(s_count) - 1);
    let sic = b.let_(Op::MinI32(Opnd::Var(si), Opnd::Val(smax)));
    let wsb = b.bind_i32((ev(bidx) * ev(s_count) + ev(sic)) * WS_BYTES as i32);
    let wm = b.bind_i32(ev(wsb) + (8192 + ev(h)) * 4);
    let pwm = b.let_(Op::PtrAdd { base: Opnd::Val(pws), byte_off: Opnd::Val(wm) });
    let msv = b.load_global(pwm, 0, MemTy::B32);
    let msf = f32_of(&mut b, msv);
    let m2 = b.max_f32(Opnd::Var(vmx), msf);
    b.set_var(vmx, Opnd::Val(m2));
    let s1 = b.bind_i32(amdgpu_dsl::varx(si) + 1);
    b.set_var(si, Opnd::Val(s1));
    let f1 = b.cmp(CmpPred::Ge, CmpTy::I32, s1, s_count);
    b.break_if(f1);
    b.end_loop();
    // pass 2: the rescaled sums and O
    let z1 = b.c_i32(0);
    let lv2 = b.begin_loop(&[(DType::I32, Opnd::Val(z1))]);
    let sj = lv2[0];
    b.assume(sj, Ext::c(0), Ext::c(7));
    let sjc = b.let_(Op::MinI32(Opnd::Var(sj), Opnd::Val(smax)));
    let wsb2 = b.bind_i32((ev(bidx) * ev(s_count) + ev(sjc)) * WS_BYTES as i32);
    let wm2 = b.bind_i32(ev(wsb2) + (8192 + ev(h)) * 4);
    let pwm2 = b.let_(Op::PtrAdd { base: Opnd::Val(pws), byte_off: Opnd::Val(wm2) });
    let msv2 = b.load_global(pwm2, 0, MemTy::B32);
    let lsv2 = b.load_global(pwm2, 64, MemTy::B32);
    let msf2 = f32_of(&mut b, msv2);
    let lsf2 = f32_of(&mut b, lsv2);
    let dd = b.sub_f32(msf2, Opnd::Var(vmx));
    let sc = b.exp2_f32(dd);
    let lt = b.mul_f32(lsf2, sc);
    let l2 = b.add_f32(Opnd::Var(vl), lt);
    b.set_var(vl, Opnd::Val(l2));
    let wo = b.bind_i32(ev(wsb2) + (ev(h) * 512 + ev(d0)) * 4);
    let pwo = b.let_(Op::PtrAdd { base: Opnd::Val(pws), byte_off: Opnd::Val(wo) });
    for k in 0..16u32 {
        let v4 = b.load_global(pwo, 16 * k, MemTy::B128);
        for e in 0..4u8 {
            let x = b.frag_slice(Opnd::Val(v4), e, 1);
            let xf = f32_of(&mut b, x);
            let t = b.mul_f32(xf, sc);
            let i = 4 * k as usize + e as usize;
            let y = b.add_f32(Opnd::Var(ov[i]), t);
            b.set_var(ov[i], Opnd::Val(y));
        }
    }
    let s2 = b.bind_i32(amdgpu_dsl::varx(sj) + 1);
    b.set_var(sj, Opnd::Val(s2));
    let f2 = b.cmp(CmpPred::Ge, CmpTy::I32, s2, s_count);
    b.break_if(f2);
    b.end_loop();
    let rl = b.rcp_f32(Opnd::Var(vl));
    let inv = b.mul_f32(rl, ksf);
    let rb_off = b.bind_i32((ev(bidx) * 16 + ev(h)) * 1024 + ev(d0) * 2);
    let prb = b.let_(Op::PtrAdd { base: Opnd::Val(pr), byte_off: Opnd::Val(rb_off) });
    for k in 0..8u32 {
        let parts: Vec<Opnd> = (0..4)
            .map(|i| {
                let a = b.mul_f32(Opnd::Var(ov[8 * k as usize + 2 * i]), inv);
                let c = b.mul_f32(Opnd::Var(ov[8 * k as usize + 2 * i + 1]), inv);
                Opnd::Val(b.cvt_pk_bf16_f32(a, c))
            })
            .collect();
        let v = b.frag_cat(&parts);
        b.store_global(prb, 16 * k, v, MemTy::B128, false);
    }
    let lg = b.log2_f32(Opnd::Var(vl));
    let s3 = b.add_f32(Opnd::Var(vmx), lg);
    let ln2 = b.c_f32(std::f32::consts::LN_2);
    let lse = b.mul_f32(s3, ln2);
    let lo = b.bind_i32((ev(bidx) * 16 + ev(h)) * 4);
    let pl = b.let_(Op::PtrAdd { base: Opnd::Val(plse), byte_off: Opnd::Val(lo) });
    b.store_global(pl, 0, lse, MemTy::B32, false);
    let mut f = b.finish();
    f.kd.push(("launch_abi".into(), 3));
    f.kd.push(("split_ws_bytes".into(), WS_BYTES));
    f
}

/// `_ws` with scalar loads for the sequence bounds, scales and page ids (no LDS page table, no prologue barrier).
pub fn mla_g1250_qh16_wss() -> Function {
    mla_ws_with("mla_g1250_qh16_wss", false, 64, false)
}

/// `_wss` with the instruction prefetch at entry.
pub fn mla_g1250_qh16_wssp() -> Function {
    mla_ws_with("mla_g1250_qh16_wssp", false, 64 | 128, false)
}

/// `_wssp` with full pairs in the loop and the odd last page after it.
pub fn mla_g1250_qh16_wsst() -> Function {
    mla_ws_with("mla_g1250_qh16_wsst", false, 64 | 128 | 256, false)
}

/// `_wsst` with debug timestamps over the LSE (host PRINT_LSE=1).
pub fn mla_g1250_qh16_wsstd() -> Function {
    mla_ws_with("mla_g1250_qh16_wsstd", false, 64 | 256 | 512 | 16384 | 65536 | 131072, false)
}

/// timing experiments (not for use): `_ws` exiting after the prologue / after the first page's tensor load
pub fn mla_g1250_qh16_wsx0() -> Function {
    mla_ws_with("mla_g1250_qh16_wsx0", false, 64 | 256 | 1024, false)
}

pub fn mla_g1250_qh16_wsx1() -> Function {
    mla_ws_with("mla_g1250_qh16_wsx1", false, 64 | 256 | 2048, false)
}

/// `_ws` with every wave taking every page and owning 128 of the V dims (S computed by all four): a 4x shorter PV chain per page, for
/// sequences with few pages.
pub fn mla_g1250_qh16_ws4() -> Function {
    // (2026-11-21: the direct bf16-store ending of `_ws4D`: no cross-wave step; -5 .. -8 % at 1 .. 4 pages on MI450 node)
    // (2026-11-21: direct stores packed to 8 bytes by an in-quad transpose: bits 34, 35)
    with_mla_shipped_opts(mla_ws_with("mla_g1250_qh16_ws4", false, 64 | 256 | 4096 | 16384 | 65536 | 536870912 | 1073741824 | (1u64 << 34) | (1u64 << 35) | (1u64 << 36) | 1048576 | (1u64 << 48) | (1u64 << 52) | (1u64 << 53) | (1u64 << 55) | (1u64 << 56), false))
}

/// The `_ws4` recipe before 2026-11-30 (not in the registry): no `with_mla_shipped_opts`, no precomputed slot-row addresses (bit 56) - every LDS fragment address is computed right in front of its `ds_load`.
/// The shipped `_ws4` hoists those address VALU ops into the prologue, so only this form still has the site (a VALU-written LDS address with two younger VALU issues) that
/// `exact_1250::mode2_ws4_stale_address_wait_is_rejected` mutates (the 2026-11-21 mode-2 miscompile).
pub fn mla_g1250_qh16_ws4_prev() -> Function {
    with_mode2(with_vopd(mla_ws_with("mla_g1250_qh16_ws4_prev", false, 64 | 256 | 4096 | 65536 | 536870912 | 1073741824 | (1u64 << 34) | (1u64 << 35) | 1048576 | (1u64 << 53), false)))
}

/// `_ws` with wave pairs sharing a page (256 dims each), scalar loads and the odd tail page.
pub fn mla_g1250_qh16_ws2() -> Function {
    // (2026-11-21: the pairwise merge with 8-byte packed direct stores: bits 33 .. 35; -1 % vs the merge + final pass)
    with_mla_shipped_opts(mla_ws_with("mla_g1250_qh16_ws2", true, 64 | 256 | 16384 | 65536 | 1073741824 | 2147483648 | (1u64 << 32) | (1u64 << 33) | (1u64 << 34) | (1u64 << 35) | (1u64 << 36) | 1048576 | (1u64 << 47) | (1u64 << 48) | (1u64 << 52) | (1u64 << 53) | (1u64 << 55) | (1u64 << 56), false))
}

/// Repro for the back end (not in the registry): `_wsstd` without the `wait_vm(0)` before the loop: the wait self-check rejects the output.
pub fn mla_g1250_qh16_wsstd_nowait() -> Function {
    mla_ws_with("mla_g1250_qh16_wsstd_nowait", false, 64 | 128 | 256 | 512 | 8192, false)
}

/// `_ws` compiled with the GEMM compile policy.
pub fn mla_g1250_qh16_wsg() -> Function {
    mla_ws_with("mla_g1250_qh16_wsg", false, 64 | 256 | 16384, false)
}

/// ablation aids (not registered): `_ws4` without the GEMM policy; and also with the cross-wave merge instead of the direct epilogue
pub fn mla_g1250_qh16_ws4b() -> Function {
    mla_ws_with("mla_g1250_qh16_ws4b", false, 64 | 256 | 4096, false)
}

pub fn mla_g1250_qh16_ws4c() -> Function {
    mla_ws_with("mla_g1250_qh16_ws4c", false, 64 | 256 | 4096 | 32768, false)
}

/// `_ws` with the lean softmax.
pub fn mla_g1250_qh16_wsl() -> Function {
    mla_ws_with("mla_g1250_qh16_wsl", false, 64 | 256 | 16384 | 65536, false)
}

/// `_ws` with the sequence's last page computed apart (the only masked page).
pub fn mla_g1250_qh16_wsm() -> Function {
    mla_ws_with("mla_g1250_qh16_wsm", false, 64 | 256 | 16384 | 65536 | 131072, false)
}

/// candidates: `_ws2` / `_ws4` with the last page apart
pub fn mla_g1250_qh16_ws2m() -> Function {
    mla_ws_with("mla_g1250_qh16_ws2m", true, 64 | 256 | 16384 | 65536 | 131072, false)
}

pub fn mla_g1250_qh16_ws4m() -> Function {
    mla_ws_with("mla_g1250_qh16_ws4m", false, 64 | 256 | 4096 | 32768 | 65536 | 131072, false)
}

/// `_ws` with the instruction prefetch (32 KB at entry, then the tail / merge / final windows)
pub fn mla_g1250_qh16_wsp8() -> Function {
    mla_ws_with("mla_g1250_qh16_wsp8", false, 64 | 128 | 256 | 16384 | 65536 | 131072 | 262144, false)
}

/// KV split with the combine fused into the same launch (last-arriver per (sequence, wave); counters in the QTP slot).
pub fn mla_g1250_qh16_wskf() -> Function {
    with_split_abi(mla_ws_with("mla_g1250_qh16_wskf", false, 64 | 32 | 524288 | 16384 | 65536 | 256, false), 2, 16)
}

/// `_ws` with the first page's tensor load issued right after the sequence bounds.
pub fn mla_g1250_qh16_wse() -> Function {
    mla_ws_with("mla_g1250_qh16_wse", false, 64 | 256 | 16384 | 65536 | 131072 | 1048576, false)
}

/// `_ws` with the cross-wave merge by LDS float atomics (nondeterministic summation order across the 4 waves).
pub fn mla_g1250_qh16_wsa() -> Function {
    mla_ws_with("mla_g1250_qh16_wsa", false, 64 | 256 | 16384 | 65536 | 131072 | 2097152, false)
}

/// `_ws` with the rope reads in the page plan.
pub fn mla_g1250_qh16_wsr() -> Function {
    mla_ws_with("mla_g1250_qh16_wsr", false, 64 | 256 | 16384 | 65536 | 131072 | 4194304, false)
}

/// `_ws` with each page loaded as 4 quarter tensor ops.
pub fn mla_g1250_qh16_wsq() -> Function {
    mla_ws_with("mla_g1250_qh16_wsq", false, 64 | 256 | 16384 | 65536 | 131072 | 8388608, false)
}

/// `_ws` with each wave's first page by per-lane async loads.
pub fn mla_g1250_qh16_wsy() -> Function {
    mla_ws_with("mla_g1250_qh16_wsy", false, 64 | 256 | 16384 | 65536 | 131072 | 16777216, false)
}

/// `_ws` with every page in the loop (an odd count padded with a masked page; no tail / last-page code copies).
pub fn mla_g1250_qh16_wsnt() -> Function {
    mla_ws_with("mla_g1250_qh16_wsnt", false, 64 | 16384, false)
}

/// every page in the loop (odd count padded with a masked page, the mask in the loop on every page) with the lean softmax
pub fn mla_g1250_qh16_wsnl() -> Function {
    mla_ws_with("mla_g1250_qh16_wsnl", false, 64 | 16384 | 65536, false)
}

/// `_ws` / `_ws4` with the page loaded as a 2D tensor tile (72 x 512 bytes)
pub fn mla_g1250_qh16_ws2d() -> Function {
    with_vopd(mla_ws_with("mla_g1250_qh16_ws2d", false, 64 | 256 | 16384 | 65536 | 131072 | 33554432, false))
}

pub fn mla_g1250_qh16_ws42d() -> Function {
    with_vopd(mla_ws_with("mla_g1250_qh16_ws42d", false, 64 | 256 | 4096 | 32768 | 65536 | 33554432, false))
}

/// timing aid: `_ws4` with stamps (not registered)
pub fn mla_g1250_qh16_ws4std() -> Function {
    mla_ws_with("mla_g1250_qh16_ws4std", false, 64 | 256 | 4096 | 32768 | 65536 | 512, false)
}

/// timing aid: `_wsstd` with the instruction prefetch (32 KB at entry + windows at the tail / merge / final)
pub fn mla_g1250_qh16_wsstdp() -> Function {
    mla_ws_with("mla_g1250_qh16_wsstdp", false, 64 | 128 | 256 | 512 | 16384 | 65536 | 131072 | 262144, false)
}

/// the shipped MLA kernels with the instruction prefetch (MODE.SCALAR_PREFETCH_EN, read back, then windows inside the code)
pub fn mla_g1250_qh16_wsP() -> Function {
    with_vopd(mla_ws_with("mla_g1250_qh16_wsP", false, 64 | 128 | 256 | 16384 | 65536 | 131072 | 262144, false))
}

pub fn mla_g1250_qh16_ws2P() -> Function {
    with_vopd(mla_ws_with("mla_g1250_qh16_ws2P", true, 64 | 128 | 256 | 16384 | 65536, false))
}

pub fn mla_g1250_qh16_ws4P() -> Function {
    with_vopd(mla_ws_with("mla_g1250_qh16_ws4P", false, 64 | 128 | 256 | 4096 | 32768 | 65536 | 67108864, false))
}

/// timing deletions of `_ws4` (not registered; wrong output): `d4a` returns after the first page arrived, `d4b` before the merge
pub fn mla_g1250_qh16_d4a() -> Function {
    mla_ws_with("mla_g1250_qh16_d4a", false, 64 | 256 | 4096 | 32768 | 65536 | 2048 | 268435456, false)
}

pub fn mla_g1250_qh16_d4b() -> Function {
    mla_ws_with("mla_g1250_qh16_d4b", false, 64 | 256 | 4096 | 32768 | 65536 | 134217728, false)
}

/// `_ws4` ending without any cross-wave step: each wave stores its own 128 dims of the 16 heads straight from registers (bf16, 2-byte stores)
pub fn mla_g1250_qh16_ws4D() -> Function {
    with_vopd(mla_ws_with("mla_g1250_qh16_ws4D", false, 64 | 256 | 4096 | 65536 | 536870912, false))
}

/// `_ws4` / `_ws2` / `_ws` with the prologue's loads issued together (bit 30)
pub fn mla_g1250_qh16_ws4F() -> Function {
    with_vopd(mla_ws_with("mla_g1250_qh16_ws4F", false, 64 | 256 | 4096 | 65536 | 536870912 | 1073741824, false))
}

pub fn mla_g1250_qh16_ws2F() -> Function {
    with_vopd(mla_ws_with("mla_g1250_qh16_ws2F", true, 64 | 256 | 16384 | 65536 | 1073741824, false))
}

pub fn mla_g1250_qh16_wsF() -> Function {
    with_vopd(mla_ws_with("mla_g1250_qh16_wsF", false, 64 | 256 | 16384 | 65536 | 131072 | 1073741824, false))
}

/// timing deletions (not registered): `_ws` / `_ws2` stopping before the merge
pub fn mla_g1250_qh16_dwsb() -> Function {
    mla_ws_with("mla_g1250_qh16_dwsb", false, 64 | 256 | 16384 | 65536 | 131072 | 1073741824 | 134217728, false)
}

pub fn mla_g1250_qh16_dws2b() -> Function {
    mla_ws_with("mla_g1250_qh16_dws2b", true, 64 | 256 | 16384 | 65536 | 1073741824 | 2147483648 | (1u64 << 32) | 134217728, false)
}

/// `_ws` with the bank-conflict-free final read (bit 31)
pub fn mla_g1250_qh16_wsC() -> Function {
    with_vopd(mla_ws_with("mla_g1250_qh16_wsC", false, 64 | 256 | 16384 | 65536 | 131072 | 1073741824 | 2147483648, false))
}

pub fn mla_g1250_qh16_ws2C() -> Function {
    with_vopd(mla_ws_with("mla_g1250_qh16_ws2C", true, 64 | 256 | 16384 | 65536 | 1073741824 | 2147483648, false))
}

/// `_ws` / `_ws2` with the padded merge layout (bit 32)
pub fn mla_g1250_qh16_wsM() -> Function {
    with_vopd(mla_ws_with("mla_g1250_qh16_wsM", false, 64 | 256 | 16384 | 65536 | 131072 | 1073741824 | 2147483648 | (1u64 << 32), false))
}

pub fn mla_g1250_qh16_ws2M() -> Function {
    with_vopd(mla_ws_with("mla_g1250_qh16_ws2M", true, 64 | 256 | 16384 | 65536 | 1073741824 | 2147483648 | (1u64 << 32), false))
}

/// `_ws2` with the pairwise merge (bit 33)
pub fn mla_g1250_qh16_ws2W() -> Function {
    with_vopd(mla_ws_with("mla_g1250_qh16_ws2W", true, 64 | 256 | 16384 | 65536 | 1073741824 | 2147483648 | (1u64 << 32) | (1u64 << 33), false))
}

/// packed 4-byte direct stores (bit 34): `_ws4` and the pairwise `_ws2`
pub fn mla_g1250_qh16_ws4K() -> Function {
    with_vopd(mla_ws_with("mla_g1250_qh16_ws4K", false, 64 | 256 | 4096 | 65536 | 536870912 | 1073741824 | (1u64 << 34), false))
}

pub fn mla_g1250_qh16_ws2K() -> Function {
    with_vopd(mla_ws_with("mla_g1250_qh16_ws2K", true, 64 | 256 | 16384 | 65536 | 1073741824 | 2147483648 | (1u64 << 32) | (1u64 << 33) | (1u64 << 34), false))
}

pub fn mla_g1250_qh16_ws4K8() -> Function {
    with_vopd(mla_ws_with("mla_g1250_qh16_ws4K8", false, 64 | 256 | 4096 | 65536 | 536870912 | 1073741824 | (1u64 << 34) | (1u64 << 35), false))
}

pub fn mla_g1250_qh16_ws2K8() -> Function {
    with_vopd(mla_ws_with("mla_g1250_qh16_ws2K8", true, 64 | 256 | 16384 | 65536 | 1073741824 | 2147483648 | (1u64 << 32) | (1u64 << 33) | (1u64 << 34) | (1u64 << 35), false))
}

/// the shipped `_ws4` / `_ws2` with the first page's tensor load issued right after the sequence bounds (bit 20)
pub fn mla_g1250_qh16_ws4E() -> Function {
    with_vopd(mla_ws_with("mla_g1250_qh16_ws4E", false, 64 | 256 | 4096 | 65536 | 536870912 | 1073741824 | (1u64 << 34) | (1u64 << 35) | 1048576, false))
}

pub fn mla_g1250_qh16_ws2E() -> Function {
    with_vopd(mla_ws_with("mla_g1250_qh16_ws2E", true, 64 | 256 | 16384 | 65536 | 1073741824 | 2147483648 | (1u64 << 32) | (1u64 << 33) | (1u64 << 34) | (1u64 << 35) | 1048576, false))
}

/// the shipped forms with the rotated-alpha packed rescale (bit 36)
pub fn mla_g1250_qh16_wsR() -> Function {
    with_vopd(mla_ws_with("mla_g1250_qh16_wsR", false, 64 | 256 | 16384 | 65536 | 131072 | 1073741824 | 2147483648 | (1u64 << 32) | (1u64 << 36), false))
}

/// timing deletions of the shipped `_ws2` (not registered): `d2a` returns once its first page arrived, `d2b` before the merge
const WS2_BITS: u64 = 64 | 256 | 16384 | 65536 | 1073741824 | 2147483648 | (1u64 << 32) | (1u64 << 33) | (1u64 << 34) | (1u64 << 35) | 1048576 | (1u64 << 47) | (1u64 << 52) | (1u64 << 53);
const WS4_BITS: u64 = 64 | 256 | 4096 | 65536 | 536870912 | 1073741824 | (1u64 << 34) | (1u64 << 35) | 1048576 | (1u64 << 53);

pub fn mla_g1250_qh16_e4a() -> Function {
    with_mode2(with_vopd(mla_ws_with("mla_g1250_qh16_e4a", false, WS4_BITS | 2048 | 268435456, false)))
}

pub fn mla_g1250_qh16_e4b() -> Function {
    with_mode2(with_vopd(mla_ws_with("mla_g1250_qh16_e4b", false, WS4_BITS | 134217728, false)))
}

pub fn mla_g1250_qh16_d2a() -> Function {
    with_mode2(with_vopd(mla_ws_with("mla_g1250_qh16_d2a", true, WS2_BITS | 2048 | 268435456, false)))
}

pub fn mla_g1250_qh16_d2c() -> Function {
    with_mode2(with_vopd(mla_ws_with("mla_g1250_qh16_d2c", true, WS2_BITS | 134217728 | (1u64 << 37), false)))
}

pub fn mla_g1250_qh16_d2e() -> Function {
    with_mode2(with_vopd(mla_ws_with("mla_g1250_qh16_d2e", true, WS2_BITS | (1u64 << 38), false)))
}

pub fn mla_g1250_qh16_d2f() -> Function {
    with_mode2(with_vopd(mla_ws_with("mla_g1250_qh16_d2f", true, WS2_BITS | 134217728 | (1u64 << 39), false)))
}

pub fn mla_g1250_qh16_d2b() -> Function {
    with_mode2(with_vopd(mla_ws_with("mla_g1250_qh16_d2b", true, WS2_BITS | 134217728, false)))
}

/// (not registered: bit 40 puts the merge buffer over the slot-1 rings, which the tr16 ending of WS2_BITS (bit 53) also uses: a real race)
pub fn mla_g1250_qh16_ws2N() -> Function {
    with_mode2(with_vopd(mla_ws_with("mla_g1250_qh16_ws2N", true, WS2_BITS | (1u64 << 40), false)))
}

pub fn mla_g1250_qh16_wsL() -> Function {
    with_mode2(with_vopd(mla_ws_with("mla_g1250_qh16_wsL", false, 64 | 256 | 16384 | 65536 | 131072 | 1073741824 | 2147483648 | (1u64 << 32) | (1u64 << 41), false)))
}

pub fn mla_g1250_qh16_ws4X() -> Function {
    with_mode2(with_vopd(mla_ws_with("mla_g1250_qh16_ws4X", false, 64 | 256 | 4096 | 65536 | 536870912 | 1073741824 | (1u64 << 34) | (1u64 << 35) | 1048576 | (1u64 << 42), false)))
}

pub fn mla_g1250_qh16_ws2X() -> Function {
    with_mode2(with_vopd(mla_ws_with("mla_g1250_qh16_ws2X", true, WS2_BITS | (1u64 << 42), false)))
}

/// the fused KV split on top of the current `_ws` (mode 2, ralru, the lean / last-page-apart form, the padded merge); for B below the CU count
pub fn mla_g1250_qh16_wskfN() -> Function {
    with_split_abi(with_mode2(with_vopd(mla_ws_with("mla_g1250_qh16_wskfN", false, 64 | 32 | 524288 | 16384 | 65536 | 256 | 1073741824 | 2147483648 | (1u64 << 32), false))), 2, 16)
}

pub fn mla_g1250_qh16_wsE2() -> Function {
    with_mode2(with_vopd(mla_ws_with("mla_g1250_qh16_wsE2", false, 64 | 256 | 16384 | 65536 | 131072 | 1073741824 | 2147483648 | (1u64 << 32) | (1u64 << 41) | (1u64 << 43), false)))
}

pub fn mla_g1250_qh16_dlo() -> Function {
    mla_ws_with("mla_g1250_qh16_dlo", false, 64 | 256 | 16384 | 65536 | 131072 | 1073741824 | 2147483648 | (1u64 << 32) | (1u64 << 41) | (1u64 << 44), false)
}

pub fn mla_g1250_qh16_wsE3() -> Function {
    with_mode2(with_vopd(mla_ws_with("mla_g1250_qh16_wsE3", false, 64 | 256 | 16384 | 65536 | 131072 | 1073741824 | 2147483648 | (1u64 << 32) | (1u64 << 41) | (1u64 << 45), false)))
}

pub fn mla_g1250_qh16_dco() -> Function {
    mla_ws_with("mla_g1250_qh16_dco", false, 64 | 256 | 16384 | 65536 | 131072 | 1073741824 | 2147483648 | (1u64 << 32) | (1u64 << 41) | (1u64 << 46), false)
}

pub fn mla_g1250_qh16_ws2P2() -> Function {
    with_mode2(with_vopd(mla_ws_with("mla_g1250_qh16_ws2P2", true, WS2_BITS | (1u64 << 47), false)))
}

pub fn mla_g1250_qh16_wsV() -> Function {
    with_mode2(with_vopd(mla_ws_with("mla_g1250_qh16_wsV", false, 64 | 256 | 16384 | 65536 | 131072 | 1073741824 | 2147483648 | (1u64 << 32) | (1u64 << 41) | (1u64 << 48), false)))
}

pub fn mla_g1250_qh16_wsG() -> Function {
    with_mode2(with_vopd(mla_ws_with("mla_g1250_qh16_wsG", false, 64 | 256 | 16384 | 65536 | 131072 | 1073741824 | 2147483648 | (1u64 << 32) | (1u64 << 41) | (1u64 << 48) | (1u64 << 49), false)))
}

pub fn mla_g1250_qh16_wsK() -> Function {
    with_mode2(with_vopd(mla_ws_with("mla_g1250_qh16_wsK", false, 64 | 256 | 16384 | 65536 | 131072 | 1073741824 | 2147483648 | (1u64 << 32) | (1u64 << 41) | (1u64 << 48) | (1u64 << 50), false)))
}

pub fn mla_g1250_qh16_wsQ() -> Function {
    with_mode2(with_vopd(mla_ws_with("mla_g1250_qh16_wsQ", false, 64 | 256 | 16384 | 65536 | 131072 | 1073741824 | 2147483648 | (1u64 << 32) | (1u64 << 41) | (1u64 << 48) | (1u64 << 51), false)))
}

pub fn mla_g1250_qh16_ws2R() -> Function {
    with_mode2(with_vopd(mla_ws_with("mla_g1250_qh16_ws2R", true, WS2_BITS | (1u64 << 47) | (1u64 << 52), false)))
}

pub fn mla_g1250_qh16_wsR2() -> Function {
    with_mode2(with_vopd(mla_ws_with("mla_g1250_qh16_wsR2", false, 64 | 256 | 16384 | 65536 | 131072 | 1073741824 | 2147483648 | (1u64 << 32) | (1u64 << 41) | (1u64 << 48) | (1u64 << 51) | (1u64 << 52), false)))
}

pub fn mla_g1250_qh16_ws2T() -> Function {
    with_mode2(with_vopd(mla_ws_with("mla_g1250_qh16_ws2T", true, WS2_BITS | (1u64 << 47) | (1u64 << 52) | (1u64 << 53), false)))
}

pub fn mla_g1250_qh16_wsT() -> Function {
    with_mode2(with_vopd(mla_ws_with("mla_g1250_qh16_wsT", false, 64 | 256 | 16384 | 65536 | 131072 | 1073741824 | 2147483648 | (1u64 << 32) | (1u64 << 41) | (1u64 << 48) | (1u64 << 51) | (1u64 << 52) | (1u64 << 53), false)))
}

pub fn mla_g1250_qh16_ws4T() -> Function {
    with_mode2(with_vopd(mla_ws_with("mla_g1250_qh16_ws4T", false, 64 | 256 | 4096 | 65536 | 536870912 | 1073741824 | (1u64 << 34) | (1u64 << 35) | 1048576 | (1u64 << 53), false)))
}

pub fn mla_g1250_qh16_s2() -> Function {
    with_mode2(with_vopd(mla_ws_with("mla_g1250_qh16_s2", true, WS2_BITS | (1u64 << 54), false)))
}

pub fn mla_g1250_qh16_s4() -> Function {
    with_mode2(with_vopd(mla_ws_with("mla_g1250_qh16_s4", false, WS4_BITS | (1u64 << 54), false)))
}

pub fn mla_g1250_qh16_ws2L() -> Function {
    with_mode2(with_vopd(mla_ws_with("mla_g1250_qh16_ws2L", true, WS2_BITS | (1u64 << 55), false)))
}

pub fn mla_g1250_qh16_ws4L() -> Function {
    with_mode2(with_vopd(mla_ws_with("mla_g1250_qh16_ws4L", false, WS4_BITS | (1u64 << 55), false)))
}

pub fn mla_g1250_qh16_s2L() -> Function {
    with_mode2(with_vopd(mla_ws_with("mla_g1250_qh16_s2L", true, WS2_BITS | (1u64 << 54) | (1u64 << 55), false)))
}

pub fn mla_g1250_qh16_wsbm() -> Function {
    mla_ws_with("mla_g1250_qh16_wsbm", false, 1, false)
}

pub fn mla_g1250_qh16_wsbr1() -> Function {
    mla_ws_with("mla_g1250_qh16_wsbr1", false, 2 | 4, false)
}

pub fn mla_g1250_qh16_wsbrg() -> Function {
    mla_ws_with("mla_g1250_qh16_wsbrg", false, 2 | 8, false)
}

pub fn mla_g1250_qh16_wsbr() -> Function {
    mla_ws_with("mla_g1250_qh16_wsbr", false, 2, false)
}

/// The wave-split MLA with the V dims split as well: wave pair q = w / 2 takes pages q, q + 2, ..; the pair's two waves compute the same
/// S / softmax and own 256 V dims each (16 accumulators: O fits in 128 VGPRs).
pub fn mla_g1250_qh16_wsd() -> Function {
    mla_ws_with("mla_g1250_qh16_wsd", true, 0, false)
}

fn mla_ws_with(name: &str, dsplit: bool, branchless: u64, pipe: bool) -> Function {
    // bit 4 of `branchless`: the intra-page form (`_wsi`); bit 5: the KV split across work-groups (`_wsk`: partials to a workspace, `_cmb` combines)
    let intra = branchless & 16 != 0;
    let split = branchless & 32 != 0;
    // bit 19 (with `split`): the combine fused into the same launch (a per (sequence, wave) ticket counter in the QTP slot; the last wave combines)
    let fused = branchless & 524288 != 0;
    // bit 20: the first page's tensor load issued right after the sequence bounds (before the Q loads and the scale loads); the scale
    // scalars loaded together with the bounds
    let early = branchless & 1048576 != 0;
    // bit 21: the cross-wave merge by LDS float atomics: the wave maxima exchanged first, then every wave adds its O (scaled to the common
    // max) and its row sums into one 16 x 512 accumulator (zeroed in its own phase); the final reads 16 instead of 64 b128 per thread.
    // The sum order across waves is not fixed (float atomics): the output can differ in the last bits from run to run
    let fadd = branchless & 2097152 != 0;
    // bit 23: a page as 4 quarter tensor ops (like the vendor's per-wave quarter loads) instead of one 36 KB op
    let quarters = branchless & 8388608 != 0;
    // bit 24: the wave's first page by per-lane async loads (`global_load_async_to_lds_b128`, 72 per lane; the vendor's KV path) instead
    // of the tensor data mover; later pages by the TDM
    let async0 = branchless & 16777216 != 0;
    let qn: u8 = if quarters { 4 } else { 1 };
    const QUARTER: i32 = PAGE_BYTES / 4;
    assert!(!quarters || branchless & 1048576 == 0, "quarters: not with the early first stage");
    assert!(!early || (branchless & 64 != 0 && !split && !pipe), "early staging needs the scalar page-id loads");
    // bit 6: scalar loads (s_load) for the sequence bounds, the scales and the page ids; no LDS page table and no prologue barrier
    let sload = branchless & 64 != 0;
    // bit 7: prefetch the kernel's code into the instruction cache at entry (s_prefetch_inst, 12 x 4 KB)
    let ipf = branchless & 128 != 0;
    // bit 8: full page pairs in the loop, an odd last page after it (no masked re-read of a pad page)
    let tail = branchless & 256 != 0;
    // bit 16: lean softmax (only with `tail`: no fully masked page exists, so a masked logit's exp2 underflows to 0 and needs no select):
    // the mask as a branch-free select on the logits, no I1 loop variables
    let lean = branch_bits_lean(branchless as u32);
    // bit 17 (with `lean`): the sequence's last page (the only one that can be partial) is computed apart, with the mask; every other page
    // without any mask code
    let lastsep = branchless & 131072 != 0;
    assert!(!lastsep || (lean && tail), "lastsep needs the lean tail form");
    let masked_now = std::cell::Cell::new(true);
    // bit 9: debug timestamps (SHADER_CYCLES, 20 bits) of wave 0 at checkpoints, written over LSE[b][0..6] (the LSE is then garbage)
    let tstamp = branchless & 512 != 0;
    // bits 10 / 11 (timing experiments): exit right after the prologue / right after the first page's tensor load completes
    let (exit_pro, exit_tdm) = (branchless & 1024 != 0, branchless & 2048 != 0);
    // bit 0: the mask branch-free; bit 1: the rescale branch-free
    let (bl_mask, bl_rescale) = (branchless & 1 != 0, branchless & 2 != 0);
    // bisect aids for the branch-free rescale: bit 2 = scale by the constant 1.0; bit 3 = scale by alpha only where some lane grew (select)
    let (dbg_one, dbg_gate) = (branchless & 4 != 0, branchless & 8 != 0);
    // dim groups: the waves that share a page and split its V dims (1: none; 2: `_wsd`; 4 (bit 12): every wave takes every page, 128 dims each)
    let dg: i32 = if branchless & 4096 != 0 { 4 } else if dsplit { 2 } else { 1 };
    let lg_dg: i32 = dg.trailing_zeros() as i32;
    let ntw: usize = NT / dg as usize;
    let ngrp: i32 = 4 / dg;
    // bit 22: the page plan with the rope reads in its read model
    let layout = if branchless & 4194304 != 0 { PageLayout::plan_rope() } else { PageLayout::plan() };
    let slot = layout.slot_bytes as i64;
    let mut b = FnBuilder::new(name, 128);
    if branchless & 16384 != 0 {
        // bit 14: the GEMM compile policy (its lowering passes and the scheduler preset)
        b.compile_profile(amdgpu_dsl::CompileProfile::Gemm);
    }
    let names = ["R", "LSE", "Q", "KV", "LTP", "LTD", "LTL", "QTP", "QS", "KS", "VSC"];
    for (i, n) in names.iter().enumerate() {
        b.arg(n, DType::Ptr, 8 * i as u32, 8);
    }
    for (i, n) in ["out16", "scalar", "qlens", "passes", "stride_page", "log2_page", "stride_q", "flags"].iter().enumerate() {
        b.arg(n, DType::I32, 88 + 4 * i as u32, 4);
    }
    b.arg_tensor("R", Ext::grid_y() * Ext::c(16 * 512 * 2));
    b.arg_tensor("LSE", Ext::grid_y() * Ext::c(16 * 4));
    b.arg_tensor("Q", Ext::grid_y() * Ext::c(16 * 768));
    b.arg_tensor("LTP", (Ext::grid_y() + Ext::c(1)) * Ext::c(4));
    b.arg_tensor("LTL", Ext::grid_y() * Ext::c(4));
    b.arg_tensor("QS", Ext::c(4));
    b.arg_tensor("KS", Ext::c(4));
    if split {
        // KV split: grid (S, B), S = passes (kernarg 100) in {1, 2, 4, 8}, flags (116) = log2 S; the workspace (VSC slot) holds per (b, s) the
        // un-normalised O (16 x 512 f32), then the max and the sum of the 16 heads
        b.ka_one_of(100, &[1, 2, 4, 8]);
        b.ka_pow2(116, Ext::ka(100));
        b.grid_is(0, Ext::ka(100));
        b.arg_tensor("VSC", Ext::grid_y() * Ext::ka(100) * Ext::c(WS_BYTES));
        if branchless & 524288 != 0 {
            b.arg_tensor("QTP", Ext::grid_y() * Ext::c(16));
            // the last-arriver pattern over the workspace: generation = split id (the workgroup's x), read back in full by the last arriver
            b.buf_region("ws", "VSC", Ext::c(0), Ext::grid_y() * Ext::ka(100) * Ext::c(WS_BYTES));
            b.buf_last_arriver("ws", "QTP", Ext::ka(100));
        }
    }
    b.sym_range("P", 1, 1 << 24);
    b.sym_range("NPG", 1, 1 << 26);
    b.arg_tensor("KV", Ext::sym("P") * Ext::c(PAGE_BYTES as i64));
    b.arg_tensor("LTD", Ext::sym("NPG") * Ext::c(4));
    // LDS: two private page slots per wave, the alpha transposition hop per wave, the page table; the merge buffers over the dead rings
    let opt_pro = branchless & (1u64 << 56) != 0;
    let mut lds = LdsPlan::new();
    let kw = [lds.private("KVW0", slot, 4, &[]), lds.private("KVW1", slot, 4, &[])];
    let _atr = if opt_pro { kw[0].clone() } else { lds.private("ATR", 64, 4, &[]) };
    let ptab = (!opt_pro || !sload).then(|| lds.tile("PTAB", 4 * MAX_PAGES as i64, Layout::Linear));
    // bit 32: the merge partials padded by 64 bytes per 8-head half (the two lane halves of a wave's stores land 16 banks apart instead
    // of on the same banks); a wave's region 2 x 64 bytes longer
    let mpad = branchless & (1u64 << 32) != 0;
    assert!(!mpad || branchless & 2147483648 != 0, "the padded merge layout is read by the interleaved final read (bit 31) only");
    let wstride: i32 = if mpad { 32768 + 128 } else { 32768 };
    // bit 40 (with the pairwise merge): the merge buffer over the slot-1 rings, so the merge need not wait for a slot-0 tensor load still
    // in flight (the loop's prefetch of a page past the wave's last); the drain moves to the kernel end
    let late_drain = branchless & (1u64 << 40) != 0;
    assert!(!late_drain || branchless & (1u64 << 33) != 0, "bit 40 needs the pairwise merge (bit 33)");
    let mo = if late_drain { lds.tile_over("MO", 4 * wstride as i64, &[&kw[1]]) } else { lds.tile_over("MO", 4 * wstride as i64, &[&kw[0]]) };
    let ml = if late_drain { lds.tile_over("ML", 4 * 16 * 4 * 3, &[&kw[0]]) } else { lds.tile_over("ML", 4 * 16 * 4 * 3, &[&kw[1]]) };
    lds.commit(&mut b);
    let kp = |b: &mut FnBuilder, i: u32| b.let_(Op::KernargPtr { offset: 8 * i });
    let (pr, plse, pq, pkv, pltp, pltd, pltl) = (kp(&mut b, 0), kp(&mut b, 1), kp(&mut b, 2), kp(&mut b, 3), kp(&mut b, 4), kp(&mut b, 5), kp(&mut b, 6));
    let (pqs, pks) = (kp(&mut b, 8), kp(&mut b, 9));
    let stamps: std::cell::RefCell<Vec<ValueId>> = std::cell::RefCell::new(Vec::new());
    let cyc = |b: &mut FnBuilder| {
        let c = b.shader_cycles();
        b.let_(Op::PtrLo(Opnd::Val(c)))
    };
    // instruction prefetch of the code that follows (n x 4 KB from here)
    // (mid-kernel prefetch windows dropped: no measured gain, and the last one could reach past the end of .text: GV-1250-PREFETCH-BOUNDS)
    #[allow(unused)]
    let pf_here = |b: &mut FnBuilder, n: u32| {
        if ipf {
            let pc = b.get_pc();
            let nl = b.let_(Op::MovS { ty: DType::I32, a: Opnd::I32(31) });
            for k in 0..n {
                b.prefetch_inst(pc, 0x1000 * k, nl);
            }
        }
    };
    // a checkpoint of the debug variant: the stamp is stored at once over R[b] (word 64 w + checkpoint index; all lanes write the same word;
    // the output is garbage in this variant, and the R stores of the epilogue are skipped)
    let stamp_n = std::cell::Cell::new(0u32);
    let stamp = |b: &mut FnBuilder| {
        if tstamp {
            let c = cyc(b);
            let i = stamp_n.get();
            stamp_n.set(i + 1);
            let wb = b.let_(Op::WorkgroupIdY);
            let tidx = b.let_(Op::WorkitemId);
            let o = b.bind_i32(ev(wb) * (16 * 512 * 2) + ((ev(tidx) >> 5) * 64 + i as i32) * 4);
            let pr0 = b.let_(Op::KernargPtr { offset: 0 });
            let pa = b.let_(Op::PtrAdd { base: Opnd::Val(pr0), byte_off: Opnd::Val(o) });
            b.store_global(pa, 0, c, MemTy::B32, false);
            stamps.borrow_mut().push(c);
        }
    };
    // (bit 54, timing aid) light stamps: shader cycles at fixed points (0 entry, 1 page loop start, 2 page loop end, 3 merge barrier
    // passed, 4 combine done, 5 end), kept in registers and written over R[b] (word 16 w + i) only at the very end (the output is garbage)
    let lstamp = branchless & (1u64 << 54) != 0;
    let lst: std::cell::RefCell<Vec<(i32, ValueId)>> = std::cell::RefCell::new(Vec::new());
    let pstamp = |b: &mut FnBuilder, i: i32| {
        if lstamp {
            let c = cyc(b);
            lst.borrow_mut().push((i, c));
        }
    };
    let flush_stamps = |b: &mut FnBuilder| {
        if lstamp {
            let c5 = cyc(b);
            lst.borrow_mut().push((5, c5));
            let wb = b.let_(Op::WorkgroupIdY);
            let tidx = b.let_(Op::WorkitemId);
            let pr0 = b.let_(Op::KernargPtr { offset: 0 });
            b.wait_vm(0);
            for &(i, c) in lst.borrow().iter() {
                let o = b.bind_i32(ev(wb) * (16 * 512 * 2) + ((ev(tidx) >> 5) * 16 + i) * 4);
                let pa = b.let_(Op::PtrAdd { base: Opnd::Val(pr0), byte_off: Opnd::Val(o) });
                b.store_global(pa, 0, c, MemTy::B32, false);
            }
        }
    };
    pstamp(&mut b, 0);
    if ipf {
        // MODE.SCALAR_PREFETCH_EN first: the prefetches are NOPs without it (the vendor kernels set it the same way)
        b.enable_scalar_prefetch();
        // the first 16 KB (prologue, the page loop); later windows are fetched where their code starts. A prefetch past the end of the code
        // can fault (an unmapped page): only windows that are known to lie inside the code are requested
        let pc = b.get_pc();
        let nl = b.let_(Op::MovS { ty: DType::I32, a: Opnd::I32(31) });
        // 4 windows, or (bit 18) 8: 32 KB, for kernels whose code is known to be longer than that
        // (bit 26: 3 windows, for the small kernels whose code is shorter than 16 KB)
        let nwin = if branchless & 262144 != 0 { 8 } else if branchless & 67108864 != 0 { 3 } else { 4 };
        for k in 0..nwin {
            b.prefetch_inst(pc, 0x1000 * k, nl);
        }
    }
    stamp(&mut b);
    let tid = b.let_(Op::WorkitemId);
    let bidx = b.let_(Op::WorkgroupIdY);
    let lane = b.let_(Op::AndI32(Opnd::Val(tid), Opnd::I32(31)));
    let wv = b.let_(Op::LshrI32(Opnd::Val(tid), Opnd::I32(5)));
    let w = b.read_first_lane(wv);
    let m = b.let_(Op::AndI32(Opnd::Val(lane), Opnd::I32(15)));
    let g = b.let_(Op::LshrI32(Opnd::Val(lane), Opnd::I32(4)));
    // the page group of the wave (its pages: grp, grp + ngrp, ..) and, with the dim split, its half of the V dims
    let grp = if dg > 1 { b.bind_i32(ev(w) >> lg_dg) } else { w };
    // the page sequence of the wave: pages gbase + gstride k (split: the 4 S waves of the S work-groups interleave)
    let (sid, lgs) = if split { (b.let_(Op::WorkgroupIdX), b.let_(Op::KernargI32 { offset: 116 })) } else { (b.c_i32(0), b.c_i32(0)) };
    let gbase = if split { b.bind_i32(ev(sid) * 4 + ev(w)) } else { grp };
    let gshift = if split { b.bind_i32(ev(lgs) + 2) } else { b.c_i32(2 - lg_dg) };
    let gstride = if split {
        let sc_ = b.let_(Op::KernargI32 { offset: 100 });
        b.bind_i32(ev(sc_) * 4)
    } else {
        b.c_i32(ngrp)
    };
    let hd = b.bind_i32(ev(w) & (dg - 1));
    let db = if dg > 1 { b.bind_i32(ev(hd) * (512 / dg)) } else { b.c_i32(0) };
    let ld = |b: &mut FnBuilder, p: ValueId, off: ValueId| {
        let q = b.let_(Op::PtrAdd { base: Opnd::Val(p), byte_off: Opnd::Val(off) });
        if sload {
            b.let_(Op::LoadScalar { base: Opnd::Val(q), byte_off: 0 })
        } else {
            let v = b.load_global(q, 0, MemTy::B32);
            b.read_first_lane(v)
        }
    };
    let zero = b.c_i32(0);
    // (bit 56) issue sequence-bound scalar loads BEFORE Q address math & 18 global_load_b128s, and precompute slot base+lane VGPRs before Q loads so s_part/pv emit zero va_vdst==0 drains
    let early_bounds = if opt_pro {
        let bo0 = b.let_(Op::ShlI32(Opnd::Val(bidx), Opnd::I32(2)));
        let kv0_ = ld(&mut b, pltp, bo0);
        let bo4_ = b.add_i32(bo0, Opnd::I32(4));
        let kv1_ = ld(&mut b, pltp, bo4_);
        let last_ = ld(&mut b, pltl, bo0);
        Some((kv0_, kv1_, last_))
    } else {
        None
    };
    let pre_slot_rows: Option<[(ValueId, ValueId, ValueId); 2]> = if opt_pro {
        let kofs0 = layout.at_expr(&mut b, ev(m) * DV + ev(g) * 32);
        let rofs0 = layout.at_expr(&mut b, ev(m) * 64 + ev(g) * 32 + ROPE_OFF);
        let vofs0 = layout.at_expr(&mut b, (((ev(lane) >> 4) << 3) + (ev(lane) & 3) + (((ev(lane) >> 3) & 1) << 2)) * DV + (((ev(lane) >> 2) & 1) << 3) + ev(db));
        let mk = |b: &mut FnBuilder, s: usize| {
            let sb = b.bind_i32(kw[s].mine(w).base());
            (b.bind_i32(ev(sb) + ev(kofs0)), b.bind_i32(ev(sb) + ev(rofs0)), b.bind_i32(ev(sb) + ev(vofs0)))
        };
        let r0 = mk(&mut b, 0);
        let r1 = mk(&mut b, 1);
        Some([r0, r1])
    } else {
        None
    };
    // bit 30: the prologue's loads issued together - the Q fragments first (they depend on the work-group id only), then every scalar
    // load (scales, the sequence bounds, the score scale) before any of them is used: one scalar round trip instead of three
    let fastpro = branchless & 1073741824 != 0;
    let sc_early = if fastpro { Some(b.let_(Op::KernargI32 { offset: 92 })) } else { None };
    let q_early: Option<Vec<ValueId>> = if fastpro {
        let qrow = b.bind_i32((ev(bidx) * 16 + ev(m)) * 768 + ev(g) * 32);
        let pqr = b.let_(Op::PtrAdd { base: Opnd::Val(pq), byte_off: Opnd::Val(qrow) });
        Some((0..9u32)
            .map(|c| {
                let parts: Vec<Opnd> = (0..2u32).map(|j| Opnd::Val(b.load_global(pqr, 64 * c + 16 * j, MemTy::B128))).collect();
                b.frag_cat(&parts)
            })
            .collect())
    } else {
        None
    };
    // (bit 55) the scales after the first page's tensor load: its scalar chain (bounds -> page id -> TDM) then waits for nothing else
    let scales_late = branchless & (1u64 << 55) != 0;
    let early_qk = if (early || fastpro) && !scales_late { Some((ld(&mut b, pqs, zero), ld(&mut b, pks, zero))) } else { None };
    let (kv0, kv1, last) = match early_bounds {
        Some(v) => v,
        None => {
            let bo = b.let_(Op::ShlI32(Opnd::Val(bidx), Opnd::I32(2)));
            let kv0 = ld(&mut b, pltp, bo);
            let bo4 = b.add_i32(bo, Opnd::I32(4));
            let kv1 = ld(&mut b, pltp, bo4);
            let last = ld(&mut b, pltl, bo);
            (kv0, kv1, last)
        }
    };
    let npages = b.bind_i32(ev(kv1) - ev(kv0));
    b.assume_trusted(npages, Ext::c(1), Ext::c(MAX_PAGES as i64), "host contract: every sequence has 1 .. 1024 pages (ctx <= 65536)");
    b.assume_trusted(kv0, Ext::c(0), Ext::sym("NPG") - Ext::c(1), "host contract: LTP is monotone and LTP[B] <= NPG, the page table's entry count");
    let kv_end = b.bind_i32(ev(kv0) + ev(npages));
    b.assume_trusted(kv_end, Ext::c(1), Ext::sym("NPG"), "host contract: LTP[b + 1] <= NPG (a sequence's entries lie inside the page table)");
    b.assume_trusted(last, Ext::c(1), Ext::c(PAGE_TOKENS as i64), "host contract: the last page holds 1 .. 64 tokens");
    let ctx = b.bind_i32(((ev(npages) - 1) << 6) + ev(last));
    if early {
        // page 0 of the wave (clamped into the sequence: a wave without pages loads the last page and never reads it)
        let er = b.bind_i32(ev(kv0) + ev(gbase));
        let el = b.bind_i32(ev(kv_end) - 1);
        let ec = b.let_(Op::MinI32(Opnd::Val(er), Opnd::Val(el)));
        let eo = b.bind_i32(ev(ec) * 4);
        let pe = b.let_(Op::PtrAdd { base: Opnd::Val(pltd), byte_off: Opnd::Val(eo) });
        let pid = b.let_(Op::LoadScalar { base: Opnd::Val(pe), byte_off: 0 });
        b.assume_trusted(pid, Ext::c(0), Ext::sym("P") - Ext::c(1), "host contract: every page-table entry < P, the KV pool's page count (KV holds P x 36864 bytes)");
        let tile0 = TensorTile { data_size: 8, tensor_dim: [Opnd::I32(PAGE_BYTES / 8), Opnd::I32(1)], stride0: Opnd::I32(PAGE_BYTES / 8), tile: [(PAGE_BYTES / 8) as u16, 1], pad: layout.pad, wg_mask: 0 };
        let (_, g1e) = b.tensor_desc_2d(&tile0, Opnd::Val(pkv), Opnd::I32(0), Opnd::I32(0));
        let off = b.bind_i32(ev(pid) * PAGE_BYTES);
        let mine = kw[0].mine(w);
        let lds_a = b.bind_i32(mine.base());
        let g0 = tdm_group0(&mut b, pkv, off, Opnd::Val(lds_a));
        let gen0 = b.c_i32(0);
        mine.write(&mut b, gen0, |b| b.tensor_load_to_lds(Opnd::Val(g0), Opnd::Val(g1e), None, TdmCpol::default()));
    }
    let (qs, ks) = match early_qk {
        Some(v) => v,
        None => (ld(&mut b, pqs, zero), ld(&mut b, pks, zero)),
    };
    let qsf = b.let_(Op::BitcastF32(Opnd::Val(qs)));
    let ksf = b.let_(Op::BitcastF32(Opnd::Val(ks)));
    let sc = match sc_early {
        Some(v) => v,
        None => b.let_(Op::KernargI32 { offset: 92 }),
    };
    let scf = b.let_(Op::BitcastF32(Opnd::Val(sc)));
    let c1 = b.mul_f32(qsf, ksf);
    let c2 = b.mul_f32(c1, scf);
    let log2e = b.c_f32(std::f32::consts::LOG2_E);
    let cscale = b.mul_f32(c2, log2e);
    // Q fragments (B of S^T): head m, dims 64 c + 32 g .. + 32 (the K order inside a WMMA is free: the K reads use the same one)
    let q: Vec<ValueId> = match q_early {
        Some(q) => q,
        None => {
            let qrow = b.bind_i32((ev(bidx) * 16 + ev(m)) * 768 + ev(g) * 32);
            let pqr = b.let_(Op::PtrAdd { base: Opnd::Val(pq), byte_off: Opnd::Val(qrow) });
            (0..9u32)
                .map(|c| {
                    let parts: Vec<Opnd> = (0..2u32).map(|j| Opnd::Val(b.load_global(pqr, 64 * c + 16 * j, MemTy::B128))).collect();
                    b.frag_cat(&parts)
                })
                .collect()
        }
    };
    // the timing experiments keep the Q loads alive (one word to R[b]: the output is garbage in these variants)
    let keep_q = |b: &mut FnBuilder| {
        let o = b.bind_i32(ev(bidx) * (16 * 512 * 2));
        let pa = b.let_(Op::PtrAdd { base: Opnd::Val(pr), byte_off: Opnd::Val(o) });
        for c in 0..9usize {
            for e8 in 0..8u8 {
                let e = b.frag_slice(Opnd::Val(q[c]), e8, 1);
                b.store_global(pa, 4 * (8 * c as u32 + e8 as u32), e, MemTy::B32, false);
            }
        }
    };
    if exit_pro {
        keep_q(&mut b);
        return b.finish();
    }
    if tstamp && branchless & 8192 == 0 {
        // the debug stamps store to global memory inside the loop: settle the Q loads first (bit 13 drops this: the wait-pass repro)
        b.wait_vm(0);
    }
    // one page = one tensor op (4608 x 8 bytes), padded by the plan
    // bit 25: the page as a 2D tile (72 rows of 512 bytes) instead of one 36 KB row (the same LDS stream, so the same padded layout)
    let tile = if branchless & (1u64 << 46) != 0 {
        // (bit 46, timing deletion) compute only: every page "load" is one 64-byte row (the compute reads stale LDS)
        TensorTile { data_size: 8, tensor_dim: [Opnd::I32(8), Opnd::I32(1)], stride0: Opnd::I32(8), tile: [8, 1], pad: layout.pad, wg_mask: 0 }
    } else if branchless & 33554432 != 0 {
        TensorTile { data_size: 8, tensor_dim: [Opnd::I32(64), Opnd::I32(PAGE_BYTES / 512)], stride0: Opnd::I32(64), tile: [64, (PAGE_BYTES / 512) as u16], pad: layout.pad, wg_mask: 0 }
    } else {
        TensorTile { data_size: 8, tensor_dim: [Opnd::I32(PAGE_BYTES / 8), Opnd::I32(1)], stride0: Opnd::I32(PAGE_BYTES / 8), tile: [(PAGE_BYTES / 8) as u16, 1], pad: layout.pad, wg_mask: 0 }
    };
    let (_, g1) = b.tensor_desc_2d(&tile, Opnd::Val(pkv), Opnd::I32(0), Opnd::I32(0));
    let tile_q = TensorTile { data_size: 8, tensor_dim: [Opnd::I32(QUARTER / 8), Opnd::I32(1)], stride0: Opnd::I32(QUARTER / 8), tile: [(QUARTER / 8) as u16, 1], pad: layout.pad, wg_mask: 0 };
    let g1q = if quarters { b.tensor_desc_2d(&tile_q, Opnd::Val(pkv), Opnd::I32(0), Opnd::I32(0)).1 } else { g1 };
    // lane offsets in a page slot (tile j = tokens 16 j ..): K nope / rope rows, the V tr8 fetch address; the constant parts as checked deltas
    let kofs = layout.at_expr(&mut b, ev(m) * DV + ev(g) * 32);
    let rofs = layout.at_expr(&mut b, ev(m) * 64 + ev(g) * 32 + ROPE_OFF);
    let vofs = layout.at_expr(&mut b, (((ev(lane) >> 4) << 3) + (ev(lane) & 3) + (((ev(lane) >> 3) & 1) << 2)) * DV + (((ev(lane) >> 2) & 1) << 3) + ev(db));
    let kb: Vec<i32> = (0..32).map(|l| (l & 15) * DV + (l >> 4) * 32).collect();
    let rb: Vec<i32> = (0..32).map(|l| (l & 15) * 64 + (l >> 4) * 32 + ROPE_OFF).collect();
    let vb: Vec<i32> = (0..32).map(|f| (8 * (f >> 4) + (f & 3) + 4 * ((f >> 3) & 1)) * DV + 8 * ((f >> 2) & 1)).collect();
    // kd[j][c]: chunk c (< 8 nope, 8 rope) of S tile j; vd[jj][nt]: token chunk jj, dim tile nt
    let kd: Vec<Vec<i32>> = (0..4).map(|j| (0..9).map(|c| if c < 8 { layout.delta(&kb, 16 * j * DV + 64 * c) } else { layout.delta(&rb, 16 * j * 64) }).collect()).collect();
    let vd: Vec<Vec<i32>> = (0..4).map(|jj| (0..NT as i32).map(|nt| layout.delta(&vb, 16 * jj * DV + 16 * nt)).collect()).collect();
    // the page table into LDS (shared, read-only after the barrier); with scalar loads the page ids are read straight from the table
    if !sload {
    let nch = b.bind_i32((ev(npages) + 127) >> 7);
    let k0 = b.c_i32(0);
    let lv = b.begin_loop(&[(DType::I32, Opnd::Val(k0))]);
    let kk = lv[0];
    b.assume(kk, Ext::c(0), Ext::c((MAX_PAGES / 128 - 1) as i64));
    let idx = b.bind_i32(amdgpu_dsl::varx(kk) * 128 + ev(tid));
    let e_raw = b.bind_i32(ev(kv0) + ev(idx));
    let e_last = b.bind_i32(ev(kv_end) - 1);
    let ci = b.let_(Op::MinI32(Opnd::Val(e_raw), Opnd::Val(e_last)));
    let eo = b.bind_i32(ev(ci) * 4);
    let pe = b.let_(Op::PtrAdd { base: Opnd::Val(pltd), byte_off: Opnd::Val(eo) });
    let pv = b.load_global(pe, 0, MemTy::B32);
    let ptab_ref = ptab.as_ref().unwrap();
    let sa = b.bind_i32(ev(idx) * 4 + ptab_ref.base as i32);
    ptab_ref.at(&SlotIdx::new(Opnd::I32(0), Opnd::I32(0))).write(&mut b, |b| b.store_lds(sa, pv, MemTy::B32, false));
    let k1 = b.bind_i32(amdgpu_dsl::varx(kk) + 1);
    b.set_var(kk, Opnd::Val(k1));
    let done = b.cmp(CmpPred::Ge, CmpTy::I32, k1, nch);
    b.break_if(done);
    b.end_loop();
    b.wait_lds(0);
    b.barrier();
    }

    stamp(&mut b);
    // ---- the wave's pages: w, w + 4, ..: nw of them (0 for a short sequence) ----
    let neg = b.c_f32(-1.0e30);
    let zf = b.c_f32(0.0);
    let mut inits = vec![(DType::F32, Opnd::Val(neg)), (DType::F32, Opnd::Val(zf))];
    for _ in 0..ntw {
        let z = b.frag_cat(&[Opnd::I32(0); 8]);
        inits.push((WmmaKind::Fp8_16x16x64.acc_ty(), Opnd::Val(z)));
    }
    // bit 50: the next page's K fragments in registers (36 x Frag8: chunk c, tile j at 4 c + j), loaded from global during this page
    let kpre = branchless & (1u64 << 50) != 0;
    let nk = if kpre { 36 } else { 0 };
    for _ in 0..nk {
        let z = b.frag_cat(&[Opnd::I32(0); 8]);
        inits.push((WmmaKind::Fp8_16x16x64.acc_ty(), Opnd::Val(z)));
    }
    let st = b.declare_vars(&inits);
    let (vm, vl) = (st[0], st[1]);
    let ov: Vec<VarId> = st[2..2 + ntw].to_vec();
    let kv_: Vec<VarId> = st[2 + ntw..].to_vec();
    let ptab_rd = |b: &mut FnBuilder, local: amdgpu_dsl::I32| -> ValueId {
        // past the sequence (the waves run the same trip count): the last page again, all its tokens masked
        let pg = b.bind_i32(local * ev(gstride) + ev(gbase));
        let lastp = b.bind_i32(ev(npages) - 1);
        let pc = b.let_(Op::MinI32(Opnd::Val(pg), Opnd::Val(lastp)));
        let pid = if sload {
            // the entry kv0 + page, clamped to the sequence's last entry (kv_end - 1 < NPG)
            let er = b.bind_i32(ev(kv0) + ev(pg));
            let el = b.bind_i32(ev(kv_end) - 1);
            let ec = b.let_(Op::MinI32(Opnd::Val(er), Opnd::Val(el)));
            let eo = b.bind_i32(ev(ec) * 4);
            let pe = b.let_(Op::PtrAdd { base: Opnd::Val(pltd), byte_off: Opnd::Val(eo) });
            b.let_(Op::LoadScalar { base: Opnd::Val(pe), byte_off: 0 })
        } else {
            let ptab_ref = ptab.as_ref().unwrap();
            let a = b.bind_i32((ev(pc) << 2) + ptab_ref.base as i32);
            let v = ptab_ref.at(&SlotIdx::new(Opnd::I32(0), Opnd::I32(0))).read(b, |b| b.load_lds(a, MemTy::B32));
            b.read_first_lane(v)
        };
        b.assume_trusted(pid, Ext::c(0), Ext::sym("P") - Ext::c(1), "host contract: every page-table entry < P, the KV pool's page count (KV holds P x 36864 bytes)");
        pid
    };
    // stage local page `local` (generation) into private slot s
    let early_stage: std::cell::RefCell<Option<amdgpu_dsl::I32>> = std::cell::RefCell::new(None);
    let pre_v: std::cell::RefCell<Option<Vec<ValueId>>> = std::cell::RefCell::new(None);
    let early45 = branchless & (1u64 << 45) != 0;
    let early43 = branchless & (1u64 << 43) != 0;
    let stage = |b: &mut FnBuilder, s: usize, local: amdgpu_dsl::I32| {
        let pid = ptab_rd(b, local.clone());
        let off = b.bind_i32(ev(pid) * PAGE_BYTES);
        let mine = kw[s].mine(w);
        let lds_a = b.bind_i32(mine.base());
        let g0 = tdm_group0(b, pkv, off, Opnd::Val(lds_a));
        let gen = b.bind_i32(local);
        if quarters {
            mine.write(b, gen, |b| {
                for qq in 0..4i32 {
                    let offq = b.bind_i32(ev(off) + qq * QUARTER);
                    let lq = b.bind_i32(ev(lds_a) + qq * layout.quarter_lds);
                    let g0q = tdm_group0(b, pkv, offq, Opnd::Val(lq));
                    b.tensor_load_to_lds(Opnd::Val(g0q), Opnd::Val(g1q), None, TdmCpol::default());
                }
            });
        } else {
            mine.write(b, gen, |b| b.tensor_load_to_lds(Opnd::Val(g0), Opnd::Val(g1), None, TdmCpol::default()));
        }
    };
    // the pieces of one page (private slot s, generation `local`): S; the softmax (logits, mask, max, P); the O rescale; PV
    let page_of = |b: &mut FnBuilder, local: amdgpu_dsl::I32| b.bind_i32(local * ev(gstride) + ev(gbase));
    let kglob_pid: std::cell::RefCell<Option<ValueId>> = std::cell::RefCell::new(None);
    // (bit 50) the K fragments of page `local` from global into the carried K registers
    let k_issue = |b: &mut FnBuilder, local: amdgpu_dsl::I32| {
        let pid = ptab_rd(b, local);
        let base = b.bind_i32(ev(pid) * PAGE_BYTES + ev(m) * DV + ev(g) * 32);
        let pj: Vec<ValueId> = (0..4i32).map(|j| { let o = b.bind_i32(ev(base) + j * 16 * DV); b.let_(Op::PtrAdd { base: Opnd::Val(pkv), byte_off: Opnd::Val(o) }) }).collect();
        let rbase = b.bind_i32(ev(pid) * PAGE_BYTES + ROPE_OFF + ev(m) * 64 + ev(g) * 32);
        let pr_: Vec<ValueId> = (0..4i32).map(|j| { let o = b.bind_i32(ev(rbase) + j * 16 * 64); b.let_(Op::PtrAdd { base: Opnd::Val(pkv), byte_off: Opnd::Val(o) }) }).collect();
        for c in 0..9usize {
            for j in 0..4usize {
                let (p, o) = if c < 8 { (pj[j], 64 * c as u32) } else { (pr_[j], 0) };
                let lo = b.load_global(p, o, MemTy::B128);
                let hi = b.load_global(p, o + 16, MemTy::B128);
                let f = b.frag_cat(&[Opnd::Val(lo), Opnd::Val(hi)]);
                b.set_var(kv_[4 * c + j], Opnd::Val(f));
            }
        }
    };
    let s_part = |b: &mut FnBuilder, s: usize, gen: ValueId| -> Vec<ValueId> {
        if kpre {
            let _ = (s, gen);
            let mut acc: Vec<Option<Opnd>> = vec![None; 4];
            for c in 0..9usize {
                for j in 0..4 {
                    let d = b.wmma(WmmaKind::Fp8_16x16x64, Opnd::Var(kv_[4 * c + j]), q[c], acc[j]);
                    acc[j] = Some(Opnd::Val(d));
                }
            }
            return acc.into_iter().map(|a| match a { Some(Opnd::Val(v)) => v, _ => unreachable!() }).collect();
        }
        if let Some(pid) = kglob_pid.borrow_mut().take() {
            // (bit 49) the K fragments straight from global memory (the page the tensor load just brought through L2), not from LDS:
            // lane (m, g) of tile j, chunk c = token 16 j + m, bytes 64 c + 32 g .. + 32 (rope: 64 B rows after the 64 x 512 nope block)
            let base = b.bind_i32(ev(pid) * PAGE_BYTES + ev(m) * DV + ev(g) * 32);
            let pj: Vec<ValueId> = (0..4i32).map(|j| { let o = b.bind_i32(ev(base) + j * 16 * DV); b.let_(Op::PtrAdd { base: Opnd::Val(pkv), byte_off: Opnd::Val(o) }) }).collect();
            let rbase = b.bind_i32(ev(pid) * PAGE_BYTES + ROPE_OFF + ev(m) * 64 + ev(g) * 32);
            let pr_: Vec<ValueId> = (0..4i32).map(|j| { let o = b.bind_i32(ev(rbase) + j * 16 * 64); b.let_(Op::PtrAdd { base: Opnd::Val(pkv), byte_off: Opnd::Val(o) }) }).collect();
            let frag = |b: &mut FnBuilder, j: usize, c: usize| {
                let (p, o) = if c < 8 { (pj[j], 64 * c as u32) } else { (pr_[j], 0) };
                let lo = b.load_global(p, o, MemTy::B128);
                let hi = b.load_global(p, o + 16, MemTy::B128);
                b.frag_cat(&[Opnd::Val(lo), Opnd::Val(hi)])
            };
            let fr: Vec<Vec<ValueId>> = (0..9).map(|c| (0..4).map(|j| frag(b, j, c)).collect()).collect();
            let _ = (s, gen);
            let mut acc: Vec<Option<Opnd>> = vec![None; 4];
            for c in 0..9usize {
                for j in 0..4 {
                    let d = b.wmma(WmmaKind::Fp8_16x16x64, fr[c][j], q[c], acc[j]);
                    acc[j] = Some(Opnd::Val(d));
                }
            }
            return acc.into_iter().map(|a| match a { Some(Opnd::Val(v)) => v, _ => unreachable!() }).collect();
        }
        let mine = kw[s].mine(w);
        let (nrow, rrow) = match pre_slot_rows {
            Some(rs) => (rs[s].0, rs[s].1),
            None => {
                let sb = b.bind_i32(mine.base());
                (b.bind_i32(ev(sb) + ev(kofs)), b.bind_i32(ev(sb) + ev(rofs)))
            }
        };
        // the 4 S tiles interleaved chunk by chunk: the 4 K fragments of chunk c are read before the 4 WMMAs of chunk c - 1 complete their
        // chains (4 independent accumulators: WMMA latency and LDS latency overlap)
        let svals: Vec<ValueId> = mine.read_back(b, gen, |b| {
            let frag = |b: &mut FnBuilder, j: usize, c: usize| {
                let lo = if c < 8 { b.bind_i32(ev(nrow) + kd[j][c]) } else { b.bind_i32(ev(rrow) + kd[j][c]) };
                let hi = b.bind_i32(ev(lo) + 16);
                b.load_lds_b128x2(lo, hi)
            };
            let mut acc: Vec<Option<Opnd>> = vec![None; 4];
            let mut cur: Vec<ValueId> = (0..4).map(|j| frag(b, j, 0)).collect();
            for c in 0..9usize {
                let next: Vec<ValueId> = if c + 1 < 9 { (0..4).map(|j| frag(b, j, c + 1)).collect() } else { Vec::new() };
                for j in 0..4 {
                    let d = b.wmma(WmmaKind::Fp8_16x16x64, cur[j], q[c], acc[j]);
                    acc[j] = Some(Opnd::Val(d));
                }
                cur = next;
            }
            acc.into_iter()
                .map(|a| match a {
                    Some(Opnd::Val(v)) => v,
                    _ => unreachable!(),
                })
                .collect()
        });
        svals
    };
    let soft = |b: &mut FnBuilder, svals: &[ValueId], page: ValueId| -> (ValueId, ValueId, ValueId, ValueId) {
        // valid tokens of this page (>= 64 except on the sequence's last page)
        let tok_lim = b.bind_i32(ev(ctx) - (ev(page) << 6));
        if lean && branchless & (1u64 << 48) != 0 {
            // (bit 48) packed lean softmax: the max on the raw (masked) scores (scale > 0), the exponents as x * scale - m by one
            // v_pk_fma_f32 per pair, the sums by a v_pk_add_f32 tree
            let mut x: Vec<ValueId> = Vec::with_capacity(32);
            for j in 0..4 {
                for r in 0..8u8 {
                    let si = b.frag_slice(Opnd::Val(svals[j]), r, 1);
                    let sf = f32_of(b, si);
                    if masked_now.get() {
                        let tk = b.bind_i32(ev(g) * 8 + (16 * j as i32 + r as i32));
                        let ok = b.cmp(CmpPred::Lt, CmpTy::I32, tk, tok_lim);
                        x.push(b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(ok), a: Opnd::Val(sf), b: Opnd::Val(neg) }));
                    } else {
                        x.push(sf);
                    }
                }
            }
            let mut mx = b.max3_f32(x[0], x[1], x[2]);
            let mut r = 3;
            while r + 1 < 32 {
                mx = b.max3_f32(mx, x[r], x[r + 1]);
                r += 2;
            }
            if r < 32 {
                mx = b.max_f32(mx, x[r]);
            }
            let sw = b.let_(Op::Permlane16Swap { a: Opnd::Val(mx), b: Opnd::Val(mx) });
            let s0 = b.frag_slice(Opnd::Val(sw), 0, 1);
            let s1 = b.frag_slice(Opnd::Val(sw), 1, 1);
            let s0f = f32_of(b, s0);
            let s1f = f32_of(b, s1);
            let pm_raw = b.max_f32(s0f, s1f);
            let pm = b.mul_f32(pm_raw, cscale);
            let m_new = b.max_f32(Opnd::Var(vm), pm);
            let dm = b.sub_f32(Opnd::Var(vm), m_new);
            let alpha = b.exp2_f32(dm);
            let sc2 = b.frag2_dup(cscale);
            let nm = b.neg_f32(m_new);
            let nm2 = b.frag2_dup(nm);
            let dp: Vec<ValueId> = (0..16)
                .map(|k| {
                    let pair = b.frag_cat(&[Opnd::Val(x[2 * k]), Opnd::Val(x[2 * k + 1])]);
                    b.pk_fma_f32(pair, sc2, nm2)
                })
                .collect();
            let mut p: Vec<ValueId> = Vec::with_capacity(32);
            for k in 0..16 {
                for h in 0..2u8 {
                    let e = b.frag_slice(Opnd::Val(dp[k]), h, 1);
                    let ef = f32_of(b, e);
                    p.push(b.exp2_f32(ef));
                }
            }
            let mut pairs: Vec<ValueId> = (0..16).map(|k| b.frag_cat(&[Opnd::Val(p[2 * k]), Opnd::Val(p[2 * k + 1])])).collect();
            while pairs.len() > 1 {
                pairs = (0..pairs.len() / 2).map(|k| b.pk_add_f32(pairs[2 * k], pairs[2 * k + 1])).collect();
            }
            let q0 = b.frag_slice(Opnd::Val(pairs[0]), 0, 1);
            let q1 = b.frag_slice(Opnd::Val(pairs[0]), 1, 1);
            let q0f = f32_of(b, q0);
            let q1f = f32_of(b, q1);
            let ps = b.add_f32(q0f, q1f);
            let la = b.mul_f32(Opnd::Var(vl), alpha);
            let lsum = b.add_f32(la, ps);
            let parts: Vec<Opnd> = (0..8).map(|k| Opnd::Val(b.cvt_pk_fp8x4_f32(p[4 * k], p[4 * k + 1], p[4 * k + 2], p[4 * k + 3]))).collect();
            let pa = b.frag_cat(&parts);
            return (pa, alpha, m_new, lsum);
        }
        if lean {
            let mut x: Vec<ValueId> = Vec::with_capacity(32);
            for j in 0..4 {
                for r in 0..8u8 {
                    let si = b.frag_slice(Opnd::Val(svals[j]), r, 1);
                    let sf = f32_of(b, si);
                    let v = b.mul_f32(sf, cscale);
                    if masked_now.get() {
                        let tk = b.bind_i32(ev(g) * 8 + (16 * j as i32 + r as i32));
                        let ok = b.cmp(CmpPred::Lt, CmpTy::I32, tk, tok_lim);
                        x.push(b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(ok), a: Opnd::Val(v), b: Opnd::Val(neg) }));
                    } else {
                        x.push(v);
                    }
                }
            }
            let mut mx = b.max_f32(x[0], x[1]);
            for r in 2..32 {
                mx = b.max_f32(mx, x[r]);
            }
            let sw = b.let_(Op::Permlane16Swap { a: Opnd::Val(mx), b: Opnd::Val(mx) });
            let s0 = b.frag_slice(Opnd::Val(sw), 0, 1);
            let s1 = b.frag_slice(Opnd::Val(sw), 1, 1);
            let s0f = f32_of(b, s0);
            let s1f = f32_of(b, s1);
            let pm = b.max_f32(s0f, s1f);
            let m_new = b.max_f32(Opnd::Var(vm), pm);
            let dm = b.sub_f32(Opnd::Var(vm), m_new);
            let alpha = b.exp2_f32(dm);
            let mut lsum = b.mul_f32(Opnd::Var(vl), alpha);
            // all the exponents first (distinct registers: no exp source is overwritten right behind its TRANS op), then the exps, then the sums
            let d: Vec<ValueId> = (0..32).map(|r| b.sub_f32(x[r], m_new)).collect();
            let p: Vec<ValueId> = (0..32).map(|r| b.exp2_f32(d[r])).collect();
            for r in 0..32 {
                lsum = b.add_f32(lsum, p[r]);
            }
            let parts: Vec<Opnd> = (0..8).map(|k| Opnd::Val(b.cvt_pk_fp8x4_f32(p[4 * k], p[4 * k + 1], p[4 * k + 2], p[4 * k + 3]))).collect();
            let pa = b.frag_cat(&parts);
            return (pa, alpha, m_new, lsum);
        }
        // logits; the mask (tokens at or beyond ctx) only on a page that reaches past ctx: a uniform branch around VALU only
        let mut x: Vec<ValueId> = Vec::with_capacity(32);
        for j in 0..4 {
            for r in 0..8u8 {
                let si = b.frag_slice(Opnd::Val(svals[j]), r, 1);
                let sf = f32_of(b, si);
                x.push(b.mul_f32(sf, cscale));
            }
        }
        let xv = b.declare_vars(&x.iter().map(|&v| (DType::F32, Opnd::Val(v))).collect::<Vec<_>>());
        let one = b.c_i32(1);
        let okv0: Vec<ValueId> = (0..32).map(|_| b.cmp(CmpPred::Eq, CmpTy::I32, one, Opnd::I32(1))).collect();
        let okvars = b.declare_vars(&okv0.iter().map(|&v| (DType::I1, Opnd::Val(v))).collect::<Vec<_>>());
        // the mask: a uniform branch around it (only a page reaching past ctx), or branch-free (select on every page)
        let partial = b.cmp(CmpPred::Lt, CmpTy::I32, tok_lim, Opnd::I32(64));
        if !bl_mask {
            b.begin_if(partial);
        }
        for j in 0..4 {
            for r in 0..8u8 {
                let k = 8 * j + r as usize;
                let tk = b.bind_i32(ev(g) * 8 + (16 * j as i32 + r as i32));
                let ok = b.cmp(CmpPred::Lt, CmpTy::I32, tk, tok_lim);
                let xm = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(ok), a: Opnd::Var(xv[k]), b: Opnd::Val(neg) });
                b.set_var(xv[k], Opnd::Val(xm));
                b.set_var(okvars[k], Opnd::Val(ok));
            }
        }
        if !bl_mask {
            b.end_if();
        }
        let x: Vec<Opnd> = xv.iter().map(|&v| Opnd::Var(v)).collect();
        let mut mx = b.max_f32(x[0], x[1]);
        for r in 2..32 {
            mx = b.max_f32(mx, x[r]);
        }
        // the other lane half (same head m): v_permlane16_swap of (mx, mx)
        let sw = b.let_(Op::Permlane16Swap { a: Opnd::Val(mx), b: Opnd::Val(mx) });
        let s0 = b.frag_slice(Opnd::Val(sw), 0, 1);
        let s1 = b.frag_slice(Opnd::Val(sw), 1, 1);
        let s0f = f32_of(b, s0);
        let s1f = f32_of(b, s1);
        let pm = b.max_f32(s0f, s1f);
        let m_new = b.max_f32(Opnd::Var(vm), pm);
        let dm = b.sub_f32(Opnd::Var(vm), m_new);
        let alpha = b.exp2_f32(dm);
        let mut lsum = b.mul_f32(Opnd::Var(vl), alpha);
        let mut p = Vec::with_capacity(32);
        for r in 0..32 {
            let d = b.sub_f32(x[r], m_new);
            let e0 = b.exp2_f32(d);
            // a masked token contributes 0 (also when the whole page is masked: then x = m_new = -1e30)
            let e = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Var(okvars[r]), a: Opnd::Val(e0), b: Opnd::Val(zf) });
            lsum = b.add_f32(lsum, e);
            p.push(e);
        }
        // the A fragment of P: tile j's 8 values at bytes 8 j .. (tokens 16 j + 8 g + r)
        let parts: Vec<Opnd> = (0..8).map(|k| Opnd::Val(b.cvt_pk_fp8x4_f32(p[4 * k], p[4 * k + 1], p[4 * k + 2], p[4 * k + 3]))).collect();
        let pa = b.frag_cat(&parts);
        (pa, alpha, m_new, lsum)
    };
    let rescale = |b: &mut FnBuilder, alpha: ValueId| {
        let grew = b.cmp(CmpPred::Lt, CmpTy::F32, alpha, Opnd::F32(1.0));
        let any = b.let_(Op::AnyLane(Opnd::Val(grew)));
        // lazy (only when some head's max grew: a uniform branch) or branch-free (every page)
        if !bl_rescale {
            b.begin_if(any);
        }
        // the alpha of row 8 g + r: lane 8 g + r holds head 8 g + r (v_readlane, then the lane half's choice)
        let alpha = if dbg_one {
            b.c_f32(1.0)
        } else if dbg_gate {
            let anyf = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(any), a: Opnd::I32(1), b: Opnd::I32(0) });
            let ab = b.cmp(CmpPred::Ne, CmpTy::I32, anyf, Opnd::I32(0));
            let one = b.c_f32(1.0);
            b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(ab), a: Opnd::Val(alpha), b: Opnd::Val(one) })
        } else {
            alpha
        };
        let al: Vec<ValueId> = if branchless & (1u64 << 52) != 0 {
            rows_share(b, alpha)
        } else {
            let sa: Vec<ValueId> = (0..16u8).map(|h| b.read_lane(alpha, h)).collect();
            let g0c = b.cmp(CmpPred::Eq, CmpTy::I32, g, Opnd::I32(0));
            (0..8usize)
                .map(|r| {
                    let a0 = b.let_(Op::BitcastF32(Opnd::Val(sa[r])));
                    let a1 = b.let_(Op::BitcastF32(Opnd::Val(sa[8 + r])));
                    b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(g0c), a: Opnd::Val(a0), b: Opnd::Val(a1) })
                })
                .collect()
        };
        if branchless & (1u64 << 36) != 0 {
            // (bit 36) the 8 row alphas as one fragment rotated by 2 (row r at element r + 2: another VGPR RAM than O's row r, which
            // sits at RAM r of an 8-aligned accumulator), O rows (2 k, 2 k + 1) scaled in place by one v_pk_mul_f32
            let alf = b.frag_cat(&(0..8usize).map(|i| Opnd::Val(al[(i + 6) % 8])).collect::<Vec<_>>());
            for nt in 0..ntw {
                for k in 0..4u8 {
                    let pair = b.frag_slice(Opnd::Val(alf), (2 * k + 2) % 8, 2);
                    b.var_pk_mul(ov[nt], 2 * k, pair);
                }
            }
        } else {
        for nt in 0..ntw {
            for r in 0..8u8 {
                b.var_scale_lane(ov[nt], r, al[r as usize]);
            }
        }
        }
        if !bl_rescale {
            b.end_if();
        }
    };
    let pv = |b: &mut FnBuilder, s: usize, gen: ValueId, pa: ValueId| {
        let mine = kw[s].mine(w);
        let vrow = match pre_slot_rows {
            Some(rs) => rs[s].2,
            None => {
                let sb = b.bind_i32(mine.base());
                b.bind_i32(ev(sb) + ev(vofs))
            }
        };
        if let Some(vfr) = pre_v.borrow_mut().take() {
            // (bit 45) the V fragments were read at the start of the page's compute
            let _ = (gen, vrow);
            for nt in 0..ntw {
                let o = ov[nt];
                let d = b.wmma(WmmaKind::Fp8_16x16x64, pa, vfr[nt], Some(Opnd::Var(o)));
                b.set_var(o, Opnd::Val(d));
            }
            return;
        }
        if let Some(next) = early_stage.borrow_mut().take() {
            // (bit 43) every V fragment first, then the slot's next page staged at once (the slot is free as soon as its last LDS read
            // completed: the tensor load overlaps the PV WMMAs), then the WMMAs from registers
            let vfr: Vec<ValueId> = mine.read_back(b, gen, |b| {
                (0..ntw)
                    .map(|nt| {
                        let a: Vec<ValueId> = (0..4).map(|jj| b.bind_i32(ev(vrow) + vd[jj][nt])).collect();
                        b.load_lds_tr_b8x4(a[0], a[1], a[2], a[3])
                    })
                    .collect()
            });
            b.wait_lds(0);
            stage(b, s, next);
            for nt in 0..ntw {
                let o = ov[nt];
                let d = b.wmma(WmmaKind::Fp8_16x16x64, pa, vfr[nt], Some(Opnd::Var(o)));
                b.set_var(o, Opnd::Val(d));
            }
            return;
        }
        // PV: 32 dim tiles, V fragments in groups of 4
        mine.read_back(b, gen, |b| {
            // V fragments one group of 4 tiles ahead of the WMMAs that use them
            let vgrp = |b: &mut FnBuilder, grp: usize| -> Vec<ValueId> {
                (0..4)
                    .map(|k| {
                        let nt = 4 * grp + k;
                        let a: Vec<ValueId> = (0..4).map(|jj| b.bind_i32(ev(vrow) + vd[jj][nt])).collect();
                        b.load_lds_tr_b8x4(a[0], a[1], a[2], a[3])
                    })
                    .collect()
            };
            let mut cur = vgrp(b, 0);
            for grp in 0..ntw / 4 {
                let next = if grp + 1 < ntw / 4 { vgrp(b, grp + 1) } else { Vec::new() };
                for k in 0..4 {
                    let o = ov[4 * grp + k];
                    let d = b.wmma(WmmaKind::Fp8_16x16x64, pa, cur[k], Some(Opnd::Var(o)));
                    b.set_var(o, Opnd::Val(d));
                }
                cur = next;
            }
        });
    };
    // intra-page form: the alpha of row 8 g + r without an I1 select (al = a0 (1 - g) + a1 g: exact for g in {0, 1}); the rescale of a
    // group of 4 accumulators and that group's PV WMMAs as units of one Free plan phase (PV the skeleton, the next group's rescale its filler)
    let rows_of = |b: &mut FnBuilder, alpha: ValueId| -> Vec<ValueId> {
        let sa: Vec<ValueId> = (0..16u8).map(|h| b.read_lane(alpha, h)).collect();
        // g in {0, 1} as f32: the bits of 1.0 times g
        let gbits = b.bind_i32(ev(g) * 0x3F80_0000);
        let gi = b.let_(Op::BitcastF32(Opnd::Val(gbits)));
        let one = b.c_f32(1.0);
        let hf = b.sub_f32(one, gi);
        (0..8usize)
            .map(|r| {
                let a0 = b.let_(Op::BitcastF32(Opnd::Val(sa[r])));
                let a1 = b.let_(Op::BitcastF32(Opnd::Val(sa[8 + r])));
                let t0 = b.mul_f32(a0, hf);
                let t1 = b.mul_f32(a1, gi);
                b.add_f32(t0, t1)
            })
            .collect()
    };
    let pv_intra = |b: &mut FnBuilder, s: usize, gen: ValueId, pa: ValueId, al: &[ValueId], h: usize| {
        let mine = kw[s].mine(w);
        let sb = b.bind_i32(mine.base());
        let vrow = b.bind_i32(ev(sb) + ev(vofs));
        let mut u = Units::new();
        let mut pvs = Vec::new();
        let mut rss = Vec::new();
        let vgrp = |b: &mut FnBuilder, grp: usize| -> Vec<ValueId> {
            (0..4)
                .map(|k| {
                    let nt = 4 * grp + k;
                    let a: Vec<ValueId> = (0..4).map(|jj| b.bind_i32(ev(vrow) + vd[jj][nt])).collect();
                    b.load_lds_tr_b8x4(a[0], a[1], a[2], a[3])
                })
                .collect()
        };
        // the V fragments of group 0 first; each PV unit loads the next group's before its WMMAs (one group ahead, as in `_ws`)
        let (_, mut cur) = u.capture(b, format!("v{h}.0"), |b| mine.read_back(b, gen, |b| vgrp(b, 0)));
        for grp in 0..ntw / 4 {
            let (rid, _) = u.capture(b, format!("rs{h}.{grp}"), |b| {
                for k in 0..4 {
                    for r in 0..8u8 {
                        b.var_scale_lane(ov[4 * grp + k], r, al[r as usize]);
                    }
                }
            });
            let fv = cur.clone();
            let (pid, next) = u.capture(b, format!("pv{h}.{grp}"), |b| {
                mine.read_back(b, gen, |b| {
                    let next = if grp + 1 < ntw / 4 { vgrp(b, grp + 1) } else { Vec::new() };
                    for k in 0..4 {
                        let o = ov[4 * grp + k];
                        let d = b.wmma(WmmaKind::Fp8_16x16x64, pa, fv[k], Some(Opnd::Var(o)));
                        b.set_var(o, Opnd::Val(d));
                    }
                    next
                })
            });
            cur = next;
            rss.push(rid);
            pvs.push(pid);
        }
        let mut wv = Weaver::new(u).phase(format!("mla.pv{h}")).free();
        for gi in 0..pvs.len() {
            if gi + 1 < rss.len() {
                wv = wv.interleave(pvs[gi], vec![rss[gi + 1]]);
            }
        }
        wv.emit(b);
    };
    // one page, in order: S, softmax, rescale, PV, the running max / sum; the slot's reads complete before the next stage overwrites it
    let compute = |b: &mut FnBuilder, s: usize, local: amdgpu_dsl::I32| {
        if branchless & (1u64 << 44) != 0 {
            // (bit 44, timing deletion) loads only: one LDS word of the page read (the slot consumed), no compute
            let gen = b.bind_i32(local.clone());
            let mine = kw[s].mine(w);
            let a = b.bind_i32(mine.base() + ev(lane) * 4);
            let v = mine.read_back(b, gen, |b| b.load_lds(a, MemTy::B32));
            let vf = f32_of(b, v);
            let ns = b.add_f32(Opnd::Var(vl), vf);
            b.set_var(vl, Opnd::Val(ns));
            b.wait_lds(0);
            return;
        }
        let gen = b.bind_i32(local.clone());
        let half = (s & 1) as usize;
        let page = page_of(b, local.clone());
        stamp(b);
        if branchless & (1u64 << 49) != 0 {
            let pid = ptab_rd(b, local.clone());
            *kglob_pid.borrow_mut() = Some(pid);
        }
        let pending = if early45 { early_stage.borrow_mut().take() } else { None };
        if pending.is_some() {
            // (bit 45) every V fragment read first (the page's last use of its slot besides K), then K (in s_part), then the slot is
            // free: page k + 2 staged before the S WMMAs (its load overlaps this page's whole compute)
            let mine = kw[s].mine(w);
            let sb = b.bind_i32(mine.base());
            let vrow = b.bind_i32(ev(sb) + ev(vofs));
            let vfr: Vec<ValueId> = mine.read_back(b, gen, |b| {
                (0..ntw)
                    .map(|nt| {
                        let a: Vec<ValueId> = (0..4).map(|jj| b.bind_i32(ev(vrow) + vd[jj][nt])).collect();
                        b.load_lds_tr_b8x4(a[0], a[1], a[2], a[3])
                    })
                    .collect()
            });
            *pre_v.borrow_mut() = Some(vfr);
        }
        let sv = s_part(b, s, gen);
        if kpre {
            // the next local page's K (the S WMMAs above have read the current ones)
            k_issue(b, local.clone() + 1);
        }
        if let Some(next) = pending {
            b.wait_lds(0);
            stage(b, s, next);
        }
        stamp(b);
        let (pa, alpha, m_new, lsum) = soft(b, &sv, page);
        stamp(b);
        if intra {
            let al = rows_of(b, alpha);
            pv_intra(b, s, gen, pa, &al, half);
        } else {
            rescale(b, alpha);
            stamp(b);
            pv(b, s, gen, pa);
        }
        stamp(b);
        b.set_var(vm, Opnd::Val(m_new));
        b.set_var(vl, Opnd::Val(lsum));
        b.wait_lds(0);
    };
    // the wave's own pages: nw = ceil((npages - w) / 4) (the page group's), in pairs (an odd last pair re-reads the last page, fully masked);
    // a wave without a page skips the loop. The trip count is the wave's own (wave-uniform): no barrier inside the loop needs the waves in step
    pstamp(&mut b, 1);
    let nw = b.bind_i32((ev(npages) - ev(gbase) + ev(gstride) - 1) >> ev(gshift));
    let has = b.cmp(CmpPred::Gt, CmpTy::I32, nw, Opnd::I32(0));
    b.begin_if(has);
    if async0 {
        let pid = ptab_rd(&mut b, amdgpu_dsl::I32::c(0));
        let goff = b.bind_i32(ev(pid) * PAGE_BYTES + ev(lane) * 16);
        let gp = b.let_(Op::PtrAdd { base: Opnd::Val(pkv), byte_off: Opnd::Val(goff) });
        let mine = kw[0].mine(w);
        let lb = layout.at_expr(&mut b, ev(lane) * 16);
        let mb = b.bind_i32(mine.base());
        let lds0 = b.bind_i32(ev(mb) + ev(lb));
        let bases: Vec<i32> = (0..32).map(|l| 16 * l).collect();
        let gen0 = b.c_i32(0);
        mine.write(&mut b, gen0, |b| {
            for k in 0..(PAGE_BYTES / 512) {
                let ga = b.let_(Op::PtrAdd { base: Opnd::Val(gp), byte_off: Opnd::I32(512 * k) });
                let la = b.bind_i32(ev(lds0) + layout.delta(&bases, 512 * k));
                b.load_async_lds_b128(la, ga, 0);
            }
        });
        b.wait_counter(amdgpu_dsl::WaitCtr::Async, 0);
    } else if !early {
        stage(&mut b, 0, amdgpu_dsl::I32::c(0));
    }
    if kpre {
        k_issue(&mut b, amdgpu_dsl::I32::c(0));
    }
    if exit_tdm {
        b.wait_tensor(0);
        keep_q(&mut b);
        if branchless & 268435456 != 0 {
            // (bit 28, timing deletion) return right after the first page has arrived
            b.end_if();
            b.wait_tensor(0);
            return b.finish();
        }
    }
    if !pipe && tail && !exit_tdm && lastsep {
        // the wave's full pages: all but the sequence's last page when this wave owns it
        let lastp = b.bind_i32(ev(npages) - 1);
        let own = b.bind_i32((ev(lastp) - ev(gbase)) & (ev(gstride) - 1));
        let ownb = b.cmp(CmpPred::Eq, CmpTy::I32, own, Opnd::I32(0));
        let ownl = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(ownb), a: Opnd::I32(1), b: Opnd::I32(0) });
        let nf = b.bind_i32(ev(nw) - ev(ownl));
        let npairs = b.bind_i32(ev(nf) >> 1);
        let z0 = b.c_i32(0);
        let gl = b.declare_vars(&[(DType::I32, Opnd::Val(z0))])[0];
        b.assume_trusted(gl, Ext::c(0), Ext::c(MAX_PAGES as i64), "loop latch break_if(kn >= npairs) bounds gl = 2 * kp2 <= MAX_PAGES");
        masked_now.set(false);
        let any_pair = b.cmp(CmpPred::Gt, CmpTy::I32, npairs, Opnd::I32(0));
        b.begin_if(any_pair);
        let z = b.c_i32(0);
        let pv2 = b.begin_loop(&[(DType::I32, Opnd::Val(z))]);
        let kp2 = pv2[0];
        b.assume_trusted(kp2, Ext::c(0), Ext::c((MAX_PAGES / 8) as i64), "loop latch break_if(kn >= npairs) bounds kp2 < npairs <= MAX_PAGES / 8");
        let l0 = b.bind_i32(amdgpu_dsl::varx(kp2) * 2);
        let l1 = b.bind_i32(ev(l0) + 1);
        let l2 = b.bind_i32(ev(l0) + 2);
        stage(&mut b, 1, ev(l1));
        b.wait_tensor(qn);
        if early43 || early45 {
            *early_stage.borrow_mut() = Some(ev(l2));
            compute(&mut b, 0, ev(l0));
            assert!(early_stage.borrow().is_none(), "bit 43 / 45: the compute did not take the early stage");
        } else {
            compute(&mut b, 0, ev(l0));
            stage(&mut b, 0, ev(l2));
        }
        b.wait_tensor(qn);
        compute(&mut b, 1, ev(l1));
        let g2 = b.bind_i32(amdgpu_dsl::varx(gl) + 2);
        b.set_var(gl, Opnd::Val(g2));
        let kn = b.bind_i32(amdgpu_dsl::varx(kp2) + 1);
        b.set_var(kp2, Opnd::Val(kn));
        let fin = b.cmp(CmpPred::Ge, CmpTy::I32, kn, npairs);
        b.break_if(fin);
        b.end_loop();
        b.end_if();
        // page 2 npairs (slot 0, already staged) is an odd full page, or this wave's masked last page
        let odd = b.bind_i32(ev(nf) & 1);
        let is_odd = b.cmp(CmpPred::Ne, CmpTy::I32, odd, Opnd::I32(0));
        b.begin_if(is_odd);
        b.wait_tensor(0);
        compute(&mut b, 0, amdgpu_dsl::varx(gl) + 0);
        // and then the last page (if this wave owns it) from slot 1
        masked_now.set(true);
        b.begin_if(ownb);
        let gl1 = b.bind_i32(amdgpu_dsl::varx(gl) + 1);
        stage(&mut b, 1, ev(gl1));
        b.wait_tensor(0);
        compute(&mut b, 1, ev(gl1));
        b.end_if();
        b.else_();
        b.begin_if(ownb);
        b.wait_tensor(0);
        compute(&mut b, 0, amdgpu_dsl::varx(gl) + 0);
        b.end_if();
        b.end_if();
        masked_now.set(true);
    } else if !pipe && tail && !exit_tdm {
        let npairs = b.bind_i32(ev(nw) >> 1);
        let z0 = b.c_i32(0);
        // the generation (local index) of the odd last page: a counter stepped by + 2 per pass
        let gl = b.declare_vars(&[(DType::I32, Opnd::Val(z0))])[0];
        let any_pair = b.cmp(CmpPred::Gt, CmpTy::I32, npairs, Opnd::I32(0));
        b.begin_if(any_pair);
        let z = b.c_i32(0);
        let pv2 = b.begin_loop(&[(DType::I32, Opnd::Val(z))]);
        let kp2 = pv2[0];
        b.assume_trusted(kp2, Ext::c(0), Ext::c((MAX_PAGES / 8) as i64), "loop latch break_if(kn >= npairs) bounds kp2 < npairs <= MAX_PAGES / 8");
        let l0 = b.bind_i32(amdgpu_dsl::varx(kp2) * 2);
        let l1 = b.bind_i32(ev(l0) + 1);
        let l2 = b.bind_i32(ev(l0) + 2);
        stage(&mut b, 1, ev(l1));
        b.wait_tensor(qn);
        if early43 || early45 {
            *early_stage.borrow_mut() = Some(ev(l2));
            compute(&mut b, 0, ev(l0));
            assert!(early_stage.borrow().is_none(), "bit 43 / 45: the compute did not take the early stage");
        } else {
            compute(&mut b, 0, ev(l0));
            stage(&mut b, 0, ev(l2));
        }
        b.wait_tensor(qn);
        compute(&mut b, 1, ev(l1));
        let g2 = b.bind_i32(amdgpu_dsl::varx(gl) + 2);
        b.set_var(gl, Opnd::Val(g2));
        let kn = b.bind_i32(amdgpu_dsl::varx(kp2) + 1);
        b.set_var(kp2, Opnd::Val(kn));
        let fin = b.cmp(CmpPred::Ge, CmpTy::I32, kn, npairs);
        b.break_if(fin);
        b.end_loop();
        b.end_if();
        // an odd count: the last page (staged into slot 0 by the prologue or the last pass)
        let odd = b.bind_i32(ev(nw) & 1);
        let is_odd = b.cmp(CmpPred::Ne, CmpTy::I32, odd, Opnd::I32(0));
        b.begin_if(is_odd);
        b.wait_tensor(0);
        compute(&mut b, 0, amdgpu_dsl::varx(gl) + 0);
        b.end_if();
    } else if !pipe && !exit_tdm {
        let npairs = b.bind_i32((ev(nw) + 1) >> 1);
        let z = b.c_i32(0);
        let pv2 = b.begin_loop(&[(DType::I32, Opnd::Val(z))]);
        let kp2 = pv2[0];
        b.assume_trusted(kp2, Ext::c(0), Ext::c((MAX_PAGES / 8) as i64), "loop latch break_if(kn >= npairs) bounds kp2 < npairs <= MAX_PAGES / 8");
        let l0 = b.bind_i32(amdgpu_dsl::varx(kp2) * 2);
        let l1 = b.bind_i32(ev(l0) + 1);
        let l2 = b.bind_i32(ev(l0) + 2);
        stage(&mut b, 1, ev(l1));
        b.wait_tensor(qn);
        compute(&mut b, 0, ev(l0));
        stage(&mut b, 0, ev(l2));
        b.wait_tensor(qn);
        compute(&mut b, 1, ev(l1));
        let kn = b.bind_i32(amdgpu_dsl::varx(kp2) + 1);
        b.set_var(kp2, Opnd::Val(kn));
        let fin = b.cmp(CmpPred::Ge, CmpTy::I32, kn, npairs);
        b.break_if(fin);
        b.end_loop();
    } else if !exit_tdm {
        // cross-page form: step i = S(i); [softmax(i) || PV(i - 1)] (one Free plan phase, PV WMMAs the skeleton, the softmax the fillers);
        // then the stage of page i + 1 into page i - 1's slot, the rescale by alpha(i). P(i) is carried to the next step.
        b.wait_tensor(0);
        let g0v = b.c_i32(0);
        let sv0 = s_part(&mut b, 0, g0v);
        let pg0 = page_of(&mut b, amdgpu_dsl::I32::c(0));
        let (pa0, al0, m0, ls0) = soft(&mut b, &sv0, pg0);
        rescale(&mut b, al0);
        b.set_var(vm, Opnd::Val(m0));
        b.set_var(vl, Opnd::Val(ls0));
        stage(&mut b, 1, amdgpu_dsl::I32::c(1));
        let z0 = b.c_i32(0);
        let pv_ = b.declare_vars(&[(WmmaKind::Fp8_16x16x64.acc_ty(), Opnd::Val(pa0)), (DType::I32, Opnd::Val(z0))]);
        // the carried P, and the generation (local page index) of the last page: a counter stepped by + 2 per loop pass
        let (pvar, glast) = (pv_[0], pv_[1]);
        // steps i = 1 .. 2 npairs (page i in slot i % 2); npairs = floor(nw / 2): pages past nw - 1 are masked re-reads
        let npairs = b.bind_i32(ev(nw) >> 1);
        let more = b.cmp(CmpPred::Gt, CmpTy::I32, npairs, Opnd::I32(0));
        b.begin_if(more);
        let z = b.c_i32(0);
        let lv2 = b.begin_loop(&[(DType::I32, Opnd::Val(z))]);
        let kp2 = lv2[0];
        b.assume_trusted(kp2, Ext::c(0), Ext::c((MAX_PAGES / 8) as i64), "loop latch break_if(kn >= npairs) bounds kp2 < npairs <= MAX_PAGES / 8");
        for h in 0..2usize {
            // page i = 2 k + 1 + h in slot s = 1 - h; page i - 1 in slot 1 - s
            let s = 1 - h;
            let li = b.bind_i32(amdgpu_dsl::varx(kp2) * 2 + (1 + h as i32));
            let gi = li;
            let gp = b.bind_i32(ev(li) - 1);
            b.wait_tensor(0);
            let sv = s_part(&mut b, s, gi);
            let page = page_of(&mut b, ev(li));
            let pprev = b.let_(Op::FragCat { parts: vec![Opnd::Var(pvar)], dwords: 8 });
            let mut u = Units::new();
            let mut skel = Vec::new();
            let (fid, (pa, alpha, m_new, lsum)) = u.capture(&mut b, format!("softmax{h}"), |b| soft(b, &sv, page));
            let (pid, _) = u.capture(&mut b, format!("pv{h}"), |b| pv(b, 1 - s, gp, pprev));
            skel.push(pid);
            Weaver::new(u).phase(format!("mla.step{h}")).free().interleave(pid, vec![fid]).emit(&mut b);
            let _ = skel;
            b.wait_lds(0);
            let ln = b.bind_i32(ev(li) + 1);
            stage(&mut b, 1 - s, ev(ln));
            rescale(&mut b, alpha);
            b.set_var(vm, Opnd::Val(m_new));
            b.set_var(vl, Opnd::Val(lsum));
            b.set_var(pvar, Opnd::Val(pa));
        }
        let g2 = b.bind_i32(amdgpu_dsl::varx(glast) + 2);
        b.set_var(glast, Opnd::Val(g2));
        let kn = b.bind_i32(amdgpu_dsl::varx(kp2) + 1);
        b.set_var(kp2, Opnd::Val(kn));
        let fin = b.cmp(CmpPred::Ge, CmpTy::I32, kn, npairs);
        b.break_if(fin);
        b.end_loop();
        b.end_if();
        // the last page's PV: page 2 npairs, in slot (2 npairs) % 2 = 0
        let gl = b.bind_i32(amdgpu_dsl::varx(glast) + 0);
        let plast = b.let_(Op::FragCat { parts: vec![Opnd::Var(pvar)], dwords: 8 });
        pv(&mut b, 0, gl, plast);
        b.wait_lds(0);
    }
    b.end_if();
    if !late_drain {
        b.wait_tensor(0);
    }
    pstamp(&mut b, 2);

    stamp(&mut b);
    if branchless & 134217728 != 0 {
        // (bit 27, timing deletion) stop before the merge: one word of every O accumulator to R keeps the page compute alive
        let mut acc: Option<ValueId> = None;
        for &o in &ov {
            let e = b.frag_slice(Opnd::Var(o), 0, 1);
            acc = Some(match acc {
                None => e,
                Some(a) => b.add_i32(a, Opnd::Val(e)),
            });
        }
        if branchless & (1u64 << 39) != 0 {
            // (bit 39, timing) every wave waits for the slowest at a barrier first
            b.wait_lds(0);
            b.barrier();
        }
        if branchless & (1u64 << 37) != 0 {
            // (bit 37) the output's full size (16 KB per sequence: 8 x 16 B per thread), the merge left out
            let ro = b.bind_i32(ev(bidx) * (16 * 512 * 2) + ev(tid) * 16);
            let pa = b.let_(Op::PtrAdd { base: Opnd::Val(pr), byte_off: Opnd::Val(ro) });
            let v = b.frag_cat(&[Opnd::Val(acc.unwrap()); 4]);
            for k in 0..8u32 {
                let pk = b.let_(Op::PtrAdd { base: Opnd::Val(pa), byte_off: Opnd::I32(2048 * k as i32) });
                b.store_global(pk, 0, v, MemTy::B128, false);
            }
            flush_stamps(&mut b);
            return b.finish();
        }
        let ro = b.bind_i32(ev(bidx) * (16 * 512 * 2) + ev(tid) * 4);
        let pa = b.let_(Op::PtrAdd { base: Opnd::Val(pr), byte_off: Opnd::Val(ro) });
        b.store_global(pa, 0, acc.unwrap(), MemTy::B32, false);
        flush_stamps(&mut b);
        return b.finish();
    }
    let t0 = SlotIdx::new(Opnd::I32(0), Opnd::I32(0));
    // (measured slower than the merge path below on MI450 node - 5.1 vs 4.3 us at 1 x 64 - and kept off: bit 15 set in `_ws4`)
    if dg == 4 && !split && !tstamp && branchless & 32768 == 0 {
        // every wave saw every page: its O (128 dims) is complete and its max / sums are the work-group's. No cross-wave merge: the
        // row sum of head m = the two lane halves' partials (v_permlane16_swap), 1 / L of row 8 g + r by v_readlane, then the scaled O through
        // the wave's quarter of the (dead) merge buffer for 16-byte stores
        let sw = b.let_(Op::Permlane16Swap { a: Opnd::Var(vl), b: Opnd::Var(vl) });
        let s0 = b.frag_slice(Opnd::Val(sw), 0, 1);
        let s1 = b.frag_slice(Opnd::Val(sw), 1, 1);
        let s0f = f32_of(&mut b, s0);
        let s1f = f32_of(&mut b, s1);
        let lh = b.add_f32(s0f, s1f);
        let rl = b.rcp_f32(lh);
        let invh = b.mul_f32(rl, ksf);
        let inv_r: Vec<ValueId> = if branchless & (1u64 << 52) != 0 {
            rows_share(&mut b, invh)
        } else {
            let si: Vec<ValueId> = (0..16u8).map(|hh| b.read_lane(invh, hh)).collect();
            let gbits = b.bind_i32(ev(g) * 0x3F80_0000);
            let gf = b.let_(Op::BitcastF32(Opnd::Val(gbits)));
            let one = b.c_f32(1.0);
            let hf = b.sub_f32(one, gf);
            (0..8usize)
                .map(|r| {
                    let a0 = b.let_(Op::BitcastF32(Opnd::Val(si[r])));
                    let a1 = b.let_(Op::BitcastF32(Opnd::Val(si[8 + r])));
                    let t0_ = b.mul_f32(a0, hf);
                    let t1_ = b.mul_f32(a1, gf);
                    b.add_f32(t0_, t1_)
                })
                .collect()
        };
        if branchless & 536870912 != 0 {
            // (bit 29) no LDS staging, no barrier: every lane stores its 64 bf16 values straight to R (row 8 g + r, dim db + 16 nt + m)
            if branchless & (1u64 << 34) != 0 {
                // (bit 34) 4-byte stores: lane pairs m, m ^ 1 swap one row of each row pair
                let p8 = branchless & (1u64 << 35) != 0;
                let p16 = branchless & (1u64 << 42) != 0;
                let (odd, prs) = packed_row_ptrs(&mut b, pr, bidx, g, m, ev(db));
                let (odd8, hi2, prs8) = packed8_row_ptrs(&mut b, pr, bidx, g, m, ev(db));
                let (o16, h2_16, h4_16, p16p) = packed16_row_ptr(&mut b, pr, bidx, g, m, ev(db));
                if branchless & (1u64 << 53) != 0 {
                    // (bit 53) the LDS-transposed ending: rows scaled in packed math, each 16 x 16 tile written [dim][head] as bf16 into the
                    // wave's slot-1 ring (one b128 per lane), read back by ds_load_tr16_b128 (head (l & 7) + 8 (l >> 4), dims 8 ((l >> 3) & 1) ..)
                    // and stored as one 16-byte write per lane
                    let inv_p: Vec<ValueId> = (0..4).map(|q| b.frag_cat(&[Opnd::Val(inv_r[2 * q]), Opnd::Val(inv_r[2 * q + 1])])).collect();
                    let trw = kw[1].mine(w);
                    let trbase = b.bind_i32(trw.base());
                    let trwa = b.bind_i32(ev(trbase) + ev(m) * 32 + ev(g) * 16);
                    let trra = b.bind_i32(ev(trbase) + (ev(lane) & 15) * 32 + (ev(lane) >> 4) * 16);
                    let trgen = b.c_i32(1 << 20);
                    let trc = b.bind_i32((ev(lane) & 7) + ((ev(lane) >> 4) << 3));
                    let tro = b.bind_i32((ev(bidx) * 16 + ev(trc)) * 1024 + (ev(db) + (((ev(lane) >> 3) & 1) << 3)) * 2);
                    let trp = b.let_(Op::PtrAdd { base: Opnd::Val(pr), byte_off: Opnd::Val(tro) });
                    let trv: Vec<ValueId> = (0..ntw)
                        .map(|nt| {
                            let parts: Vec<Opnd> = (0..4u8)
                                .map(|q| {
                                    let o2 = b.frag_slice(Opnd::Var(ov[nt]), 2 * q, 2);
                                    let y2 = b.pk_mul_f32(o2, inv_p[q as usize]);
                                    let e0 = b.frag_slice(Opnd::Val(y2), 0, 1);
                                    let e1 = b.frag_slice(Opnd::Val(y2), 1, 1);
                                    let f0 = f32_of(&mut b, e0);
                                    let f1 = f32_of(&mut b, e1);
                                    Opnd::Val(b.cvt_pk_bf16_f32(f0, f1))
                                })
                                .collect();
                            b.frag_cat(&parts)
                        })
                        .collect();
                    trw.write(&mut b, trgen, |b| {
                        for (k, &f) in trv.iter().enumerate() {
                            let a = b.bind_i32(ev(trwa) + 512 * k as i32);
                            b.store_lds(a, f, MemTy::B128, false);
                        }
                    });
                    b.wait_lds(0);
                    let outs: Vec<ValueId> = trw.read_back(&mut b, trgen, |b| {
                        (0..ntw).map(|k| { let a = b.bind_i32(ev(trra) + 512 * k as i32); b.load_lds_tr16_b128(a) }).collect()
                    });
                    for (k, o) in outs.iter().enumerate() {
                        b.store_global(trp, 32 * k as u32, *o, MemTy::B128, false);
                    }
                }
                for nt in 0..(if branchless & (1u64 << 53) != 0 { 0 } else { ntw }) {
                    let y: Vec<ValueId> = (0..8u8)
                        .map(|r| {
                            let e = b.frag_slice(Opnd::Var(ov[nt]), r, 1);
                            let ef = f32_of(&mut b, e);
                            b.mul_f32(ef, inv_r[r as usize])
                        })
                        .collect();
                    if p16 {
                        store_rows_packed16(&mut b, &y, o16, h2_16, h4_16, p16p, 32 * nt as u32);
                    } else if p8 {
                        store_rows_packed8(&mut b, &y, odd8, hi2, &prs8, 32 * nt as u32);
                    } else {
                        store_rows_packed(&mut b, &y, odd, &prs, 32 * nt as u32);
                    }
                }
            } else {
            let rbx = b.bind_i32((ev(bidx) * 16 + ev(g) * 8) * 1024 + (ev(db) + ev(m)) * 2);
            let prs: Vec<ValueId> = (0..8i32)
                .map(|r| {
                    let o = b.bind_i32(ev(rbx) + r * 1024);
                    b.let_(Op::PtrAdd { base: Opnd::Val(pr), byte_off: Opnd::Val(o) })
                })
                .collect();
            for nt in 0..ntw {
                for r in 0..8u8 {
                    let e = b.frag_slice(Opnd::Var(ov[nt]), r, 1);
                    let ef = f32_of(&mut b, e);
                    let y = b.mul_f32(ef, inv_r[r as usize]);
                    let h = b.cvt_pk_bf16_f32(y, y);
                    b.store_global(prs[r as usize], 32 * nt as u32, h, MemTy::U16, false);
                }
            }
            }
            let lg = b.log2_f32(lh);
            let s2 = b.add_f32(Opnd::Var(vm), lg);
            let ln2 = b.c_f32(std::f32::consts::LN_2);
            let lse = b.mul_f32(s2, ln2);
            let lo = b.bind_i32((ev(bidx) * 16 + ev(m)) * 4);
            let pl = b.let_(Op::PtrAdd { base: Opnd::Val(plse), byte_off: Opnd::Val(lo) });
            b.store_global(pl, 0, lse, MemTy::B32, false);
            flush_stamps(&mut b);
            return b.finish();
        }
        // the wave's staging area: [16 heads][128 dims] f32 at w * 8 KB of the merge buffer
        let sbase = b.bind_i32(ev(w) * 8192 + (ev(g) * 8 * 128 + ev(m)) * 4 + mo.base as i32);
        b.wait_lds(0);
        b.barrier();
        mo.at(&t0).write(&mut b, |b| {
            for nt in 0..ntw {
                for r in 0..8u8 {
                    let e = b.frag_slice(Opnd::Var(ov[nt]), r, 1);
                    let ef = f32_of(b, e);
                    let y = b.mul_f32(ef, inv_r[r as usize]);
                    let a = b.bind_i32(ev(sbase) + ((r as i32) * 512 + (64 * nt as i32)));
                    b.store_lds(a, y, MemTy::B32, false);
                }
            }
        });
        b.wait_lds(0);
        b.barrier();
        // lane l: head l / 2, dims 64 (l % 2) .. + 64 of the wave's 128
        let hh = b.bind_i32(ev(lane) >> 1);
        let dd = b.bind_i32((ev(lane) & 1) * 64);
        let rbase = b.bind_i32(ev(w) * 8192 + (ev(hh) * 128 + ev(dd)) * 4 + mo.base as i32);
        let vals: Vec<ValueId> = mo.at(&t0).read(&mut b, |b| {
            (0..16).map(|k| { let a = b.bind_i32(ev(rbase) + 16 * k); b.load_lds_b128(a) }).collect()
        });
        let ro = b.bind_i32((ev(bidx) * 16 + ev(hh)) * 1024 + (ev(db) + ev(dd)) * 2);
        let prr = b.let_(Op::PtrAdd { base: Opnd::Val(pr), byte_off: Opnd::Val(ro) });
        for k in 0..8u32 {
            let parts: Vec<Opnd> = (0..4u32)
                .map(|i| {
                    let j = 8 * k + 2 * i;
                    let x0 = b.frag_slice(Opnd::Val(vals[(j / 4) as usize]), (j % 4) as u8, 1);
                    let x1 = b.frag_slice(Opnd::Val(vals[((j + 1) / 4) as usize]), ((j + 1) % 4) as u8, 1);
                    let f0 = f32_of(&mut b, x0);
                    let f1 = f32_of(&mut b, x1);
                    Opnd::Val(b.cvt_pk_bf16_f32(f0, f1))
                })
                .collect();
            let v = b.frag_cat(&parts);
            b.store_global(prr, 16 * k, v, MemTy::B128, false);
        }
        // the LSE of head m (both lane halves and every wave write the same value)
        let lg = b.log2_f32(lh);
        let s2 = b.add_f32(Opnd::Var(vm), lg);
        let ln2 = b.c_f32(std::f32::consts::LN_2);
        let lse = b.mul_f32(s2, ln2);
        let lo = b.bind_i32((ev(bidx) * 16 + ev(m)) * 4);
        let pl = b.let_(Op::PtrAdd { base: Opnd::Val(plse), byte_off: Opnd::Val(lo) });
        b.store_global(pl, 0, lse, MemTy::B32, false);
        flush_stamps(&mut b);
        return b.finish();
    }
    if fadd && dg == 1 && !split && !tstamp {
        // phase 0: the wave maxima (head m, both lane halves write the same value) and the zeroed accumulator (O 16 x 512 f32, then 16 sums)
        b.wait_lds(0);
        b.barrier();
        ml.at(&t0).write(&mut b, |b| {
            let am = b.bind_i32(ev(w) * 64 + ev(m) * 4 + ml.base as i32);
            b.store_lds(am, Opnd::Var(vm), MemTy::B32, false);
        });
        let z4 = b.frag_cat(&[Opnd::I32(0); 4]);
        let zb = b.bind_i32(ev(tid) * 256 + mo.base as i32);
        mo.at(&t0).write(&mut b, |b| {
            for k in 0..16 {
                let a = b.bind_i32(ev(zb) + 16 * k);
                b.store_lds(a, Opnd::Val(z4), MemTy::B128, false);
            }
            // the 16 sums (threads 0 .. 15)
            let lz = b.bind_i32(32768 + (ev(tid) & 15) * 4 + mo.base as i32);
            let zf0 = b.c_f32(0.0);
            b.store_lds(lz, Opnd::Val(zf0), MemTy::B32, false);
        });
        b.wait_lds(0);
        b.barrier();
        // the common max M[h] of the 16 heads, and this wave's scale exp2(m_w[h] - M[h])
        let t1 = SlotIdx::new(Opnd::I32(0), Opnd::I32(1));
        let (mall, mown): (Vec<ValueId>, Vec<ValueId>) = ml.at(&t0).read(&mut b, |b| {
            let mut mall: Vec<Option<ValueId>> = vec![None; 16];
            for ww in 0..4i32 {
                for q4 in 0..4i32 {
                    let a = b.bind_i32(ww * 64 + q4 * 16 + ml.base as i32);
                    let v4 = b.load_lds_b128(a);
                    for e in 0..4u8 {
                        let x = b.frag_slice(Opnd::Val(v4), e, 1);
                        let xf = f32_of(b, x);
                        let h = (4 * q4 + e as i32) as usize;
                        mall[h] = Some(match mall[h] {
                            None => xf,
                            Some(y) => b.max_f32(y, xf),
                        });
                    }
                }
            }
            let ab = b.bind_i32(ev(w) * 64 + ml.base as i32);
            let mut mown = Vec::new();
            for q4 in 0..4u32 {
                let aq = b.bind_i32(ev(ab) + 16 * q4 as i32);
                let v4 = b.load_lds_b128(aq);
                for e in 0..4u8 {
                    let x = b.frag_slice(Opnd::Val(v4), e, 1);
                    mown.push(f32_of(b, x));
                }
            }
            (mall.into_iter().map(|x| x.unwrap()).collect(), mown)
        });
        let sch: Vec<ValueId> = (0..16).map(|h| { let d = b.sub_f32(mown[h], mall[h]); b.exp2_f32(d) }).collect();
        // the scale of row 8 g + r (g = the lane half: select-free, exact for g in {0, 1}) and of head m (this lane's sum)
        let gbits = b.bind_i32(ev(g) * 0x3F80_0000);
        let gf = b.let_(Op::BitcastF32(Opnd::Val(gbits)));
        let one = b.c_f32(1.0);
        let hf = b.sub_f32(one, gf);
        let srow: Vec<ValueId> = (0..8usize)
            .map(|r| {
                let a0 = b.mul_f32(sch[r], hf);
                let a1 = b.mul_f32(sch[8 + r], gf);
                b.add_f32(a0, a1)
            })
            .collect();
        // this lane's head m: the max / scale picked by v_readlane-free arithmetic is awkward for 16 values; read it back from LDS instead
        let mrow = ml.at(&t0).read(&mut b, |b| {
            let a = b.bind_i32(ev(w) * 64 + ev(m) * 4 + ml.base as i32);
            let v = b.load_lds(a, MemTy::B32);
            f32_of(b, v)
        });
        let mmax = ml.at(&t0).read(&mut b, |b| {
            let mut mx: Option<ValueId> = None;
            for ww in 0..4i32 {
                let a = b.bind_i32(ev(m) * 4 + (ww * 64 + ml.base as i32));
                let v = b.load_lds(a, MemTy::B32);
                let vf = f32_of(b, v);
                mx = Some(match mx {
                    None => vf,
                    Some(y) => b.max_f32(y, vf),
                });
            }
            mx.unwrap()
        });
        let dm = b.sub_f32(mrow, mmax);
        let sm = b.exp2_f32(dm);
        let lsc = b.mul_f32(Opnd::Var(vl), sm);
        let ob = b.bind_i32((ev(g) * 8 * 512 + ev(m)) * 4 + mo.base as i32);
        mo.at(&t1).write(&mut b, |b| {
            for nt in 0..ntw {
                for r in 0..8u8 {
                    let e = b.frag_slice(Opnd::Var(ov[nt]), r, 1);
                    let ef = f32_of(b, e);
                    let y = b.mul_f32(ef, srow[r as usize]);
                    let a = b.bind_i32(ev(ob) + ((r as i32) * 2048 + (64 * nt as i32)));
                    b.atomic_lds(amdgpu_dsl::AtomicOp::AddF32, a, y, false);
                }
            }
            let la = b.bind_i32(32768 + ev(m) * 4 + mo.base as i32);
            b.atomic_lds(amdgpu_dsl::AtomicOp::AddF32, la, lsc, false);
        });
        b.wait_lds(0);
        b.barrier();
        // thread t: head h = t / 8, dims 64 (t % 8) .. + 64: 16 b128 reads of the accumulated O, the sum, the max
        let h = b.bind_i32(ev(tid) >> 3);
        let d0 = b.bind_i32((ev(tid) & 7) << 6);
        let rb = b.bind_i32(ev(h) * 2048 + ev(d0) * 4 + mo.base as i32);
        let (vals, lt): (Vec<ValueId>, ValueId) = mo.at(&t1).read(&mut b, |b| {
            let v: Vec<ValueId> = (0..16).map(|k| { let a = b.bind_i32(ev(rb) + 16 * k); b.load_lds_b128(a) }).collect();
            let la = b.bind_i32(32768 + ev(h) * 4 + mo.base as i32);
            let l = b.load_lds(la, MemTy::B32);
            (v, f32_of(b, l))
        });
        let mx = ml.at(&t0).read(&mut b, |b| {
            let mut mx: Option<ValueId> = None;
            for ww in 0..4i32 {
                let a = b.bind_i32(ev(h) * 4 + (ww * 64 + ml.base as i32));
                let v = b.load_lds(a, MemTy::B32);
                let vf = f32_of(b, v);
                mx = Some(match mx {
                    None => vf,
                    Some(y) => b.max_f32(y, vf),
                });
            }
            mx.unwrap()
        });
        let rl = b.rcp_f32(lt);
        let inv = b.mul_f32(rl, ksf);
        let rb_off = b.bind_i32((ev(bidx) * 16 + ev(h)) * 1024 + ev(d0) * 2);
        let prb = b.let_(Op::PtrAdd { base: Opnd::Val(pr), byte_off: Opnd::Val(rb_off) });
        for k in 0..8u32 {
            let parts: Vec<Opnd> = (0..4u32)
                .map(|i| {
                    let j = 8 * k + 2 * i;
                    let x0 = b.frag_slice(Opnd::Val(vals[(j / 4) as usize]), (j % 4) as u8, 1);
                    let x1 = b.frag_slice(Opnd::Val(vals[((j + 1) / 4) as usize]), ((j + 1) % 4) as u8, 1);
                    let f0 = f32_of(&mut b, x0);
                    let f1 = f32_of(&mut b, x1);
                    let y0 = b.mul_f32(f0, inv);
                    let y1 = b.mul_f32(f1, inv);
                    Opnd::Val(b.cvt_pk_bf16_f32(y0, y1))
                })
                .collect();
            let v = b.frag_cat(&parts);
            b.store_global(prb, 16 * k, v, MemTy::B128, false);
        }
        let lg = b.log2_f32(lt);
        let s2 = b.add_f32(mx, lg);
        let ln2 = b.c_f32(std::f32::consts::LN_2);
        let lse = b.mul_f32(s2, ln2);
        let lo = b.bind_i32((ev(bidx) * 16 + ev(h)) * 4);
        let pl = b.let_(Op::PtrAdd { base: Opnd::Val(plse), byte_off: Opnd::Val(lo) });
        b.store_global(pl, 0, lse, MemTy::B32, false);
        flush_stamps(&mut b);
        return b.finish();
    }
    if branchless & (1u64 << 51) != 0 && dg == 1 && !split && !tstamp {
        // (bit 51) the 4-way direct merge: wave w finalizes dim tiles 8 w .. 8 w + 7. It writes the other 24 tiles lane-native (tile nt,
        // lane l: 8 floats at w * wstride + 1024 nt + 32 l: b128 pairs instead of 256 ds_store_b32) and its max / half-sums into its own
        // quarter's (unused) first tile; after the barrier it reads its 8 tiles of the 3 partners, combines in packed math and stores bf16
        // straight to R (8-byte packed stores; no final pass)
        b.wait_lds(0);
        b.barrier();
        let wbase = b.bind_i32(ev(w) * wstride + ev(lane) * 32 + mo.base as i32);
        let wml = b.bind_i32(ev(w) * wstride + ev(w) * 8192 + ev(lane) * 4 + mo.base as i32);
        for q in 0..4i32 {
            let skip = b.cmp(CmpPred::Ne, CmpTy::I32, w, Opnd::I32(q));
            b.begin_if(Opnd::Val(skip));
            mo.at(&t0).write(&mut b, |b| {
                for k in 0..8usize {
                    let nt = 8 * q as usize + k;
                    let lo = b.frag_slice(Opnd::Var(ov[nt]), 0, 4);
                    let hi = b.frag_slice(Opnd::Var(ov[nt]), 4, 4);
                    let a0 = b.bind_i32(ev(wbase) + 1024 * nt as i32);
                    b.store_lds(a0, lo, MemTy::B128, false);
                    let a1 = b.bind_i32(ev(wbase) + (1024 * nt as i32 + 16));
                    b.store_lds(a1, hi, MemTy::B128, false);
                }
            });
            b.end_if();
        }
        mo.at(&t0).write(&mut b, |b| {
            b.store_lds(wml, Opnd::Var(vm), MemTy::B32, false);
            let a = b.bind_i32(ev(wml) + 128);
            b.store_lds(a, Opnd::Var(vl), MemTy::B32, false);
        });
        b.wait_lds(0);
        b.barrier();
        // partners p = w ^ 1, w ^ 2, w ^ 3: their max / sums and their copies of this wave's tiles
        let mut mps = Vec::new();
        let mut lps = Vec::new();
        let mut ops: Vec<Vec<ValueId>> = Vec::new();
        for x in 1..4i32 {
            let pw = b.bind_i32(ev(w) ^ x);
            let rml = b.bind_i32(ev(pw) * wstride + ev(pw) * 8192 + ev(lane) * 4 + mo.base as i32);
            let rd = b.bind_i32(ev(pw) * wstride + ev(w) * 8192 + ev(lane) * 32 + mo.base as i32);
            let (mp, lp, op) = mo.at(&t0).read(&mut b, |b| {
                let mv = b.load_lds(rml, MemTy::B32);
                let a = b.bind_i32(ev(rml) + 128);
                let lv = b.load_lds(a, MemTy::B32);
                let o: Vec<ValueId> = (0..8i32)
                    .map(|k| {
                        let a0 = b.bind_i32(ev(rd) + 1024 * k);
                        let a1 = b.bind_i32(ev(a0) + 16);
                        b.load_lds_b128x2(a0, a1)
                    })
                    .collect();
                (f32_of(b, mv), f32_of(b, lv), o)
            });
            mps.push(mp);
            lps.push(lp);
            ops.push(op);
        }
        let m01 = b.max3_f32(Opnd::Var(vm), mps[0], mps[1]);
        let mm = b.max_f32(m01, mps[2]);
        let so = { let d = b.sub_f32(Opnd::Var(vm), mm); b.exp2_f32(d) };
        let sp: Vec<ValueId> = (0..3).map(|i| { let d = b.sub_f32(mps[i], mm); b.exp2_f32(d) }).collect();
        let mut lsum = b.mul_f32(Opnd::Var(vl), so);
        for i in 0..3 {
            let t_ = b.mul_f32(lps[i], sp[i]);
            lsum = b.add_f32(lsum, t_);
        }
        let sw = b.let_(Op::Permlane16Swap { a: Opnd::Val(lsum), b: Opnd::Val(lsum) });
        let s0 = b.frag_slice(Opnd::Val(sw), 0, 1);
        let s1 = b.frag_slice(Opnd::Val(sw), 1, 1);
        let s0f = f32_of(&mut b, s0);
        let s1f = f32_of(&mut b, s1);
        let lh = b.add_f32(s0f, s1f);
        let rl = b.rcp_f32(lh);
        let invh = b.mul_f32(rl, ksf);
        let gbits = b.bind_i32(ev(g) * 0x3F80_0000);
        let gf = b.let_(Op::BitcastF32(Opnd::Val(gbits)));
        let one = b.c_f32(1.0);
        let hf = b.sub_f32(one, gf);
        let rows = |b: &mut FnBuilder, x: ValueId| -> Vec<ValueId> {
            if branchless & (1u64 << 52) != 0 {
                return rows_share(b, x);
            }
            let s16: Vec<ValueId> = (0..16u8).map(|hh| { let v = b.read_lane(x, hh); f32_of(b, v) }).collect();
            (0..8usize).map(|r| { let t0_ = b.mul_f32(s16[r], hf); let t1_ = b.mul_f32(s16[8 + r], gf); b.add_f32(t0_, t1_) }).collect()
        };
        let fo = b.mul_f32(so, invh);
        let fo_r = rows(&mut b, fo);
        let fp_r: Vec<Vec<ValueId>> = (0..3).map(|i| { let f = b.mul_f32(sp[i], invh); rows(&mut b, f) }).collect();
        let pairs = |b: &mut FnBuilder, r: &[ValueId]| -> Vec<ValueId> { (0..4).map(|q| b.frag_cat(&[Opnd::Val(r[2 * q]), Opnd::Val(r[2 * q + 1])])).collect() };
        let fo_p = pairs(&mut b, &fo_r);
        let fp_p: Vec<Vec<ValueId>> = (0..3).map(|i| pairs(&mut b, &fp_r[i])).collect();
        let col0 = b.bind_i32(ev(w) * 128);
        let (odd8, hi2, prs8) = packed8_row_ptrs(&mut b, pr, bidx, g, m, ev(col0));
        // (bit 53) the LDS-transposed ending (as in `_ws2`): the wave's free slot-1 ring as a [dim][head] bf16 tile per dim tile
        let tr16 = branchless & (1u64 << 53) != 0;
        let trw = kw[1].mine(w);
        let trbase = b.bind_i32(trw.base());
        let trwa = b.bind_i32(ev(trbase) + ev(m) * 32 + ev(g) * 16);
        let trra = b.bind_i32(ev(trbase) + (ev(lane) & 15) * 32 + (ev(lane) >> 4) * 16);
        let trgen = b.c_i32(1 << 20);
        let trc = b.bind_i32((ev(lane) & 7) + ((ev(lane) >> 4) << 3));
        let tro = b.bind_i32((ev(bidx) * 16 + ev(trc)) * 1024 + (ev(col0) + (((ev(lane) >> 3) & 1) << 3)) * 2);
        let trp = b.let_(Op::PtrAdd { base: Opnd::Val(pr), byte_off: Opnd::Val(tro) });
        for q in 0..4i32 {
            let mine_q = b.cmp(CmpPred::Eq, CmpTy::I32, w, Opnd::I32(q));
            b.begin_if(Opnd::Val(mine_q));
            let mut trv: Vec<Vec<ValueId>> = Vec::new();
            for k in 0..8usize {
                let nt = 8 * q as usize + k;
                let mut y = Vec::with_capacity(8);
                for qq in 0..4u8 {
                    let o2 = b.frag_slice(Opnd::Var(ov[nt]), 2 * qq, 2);
                    let mut acc = b.pk_mul_f32(o2, fo_p[qq as usize]);
                    for i in 0..3 {
                        let p2 = b.frag_slice(Opnd::Val(ops[i][k]), 2 * qq, 2);
                        acc = b.pk_fma_f32(p2, fp_p[i][qq as usize], acc);
                    }
                    for h in 0..2u8 {
                        let e = b.frag_slice(Opnd::Val(acc), h, 1);
                        y.push(f32_of(&mut b, e));
                    }
                }
                if tr16 {
                    trv.push((0..4).map(|i| b.cvt_pk_bf16_f32(y[2 * i], y[2 * i + 1])).collect());
                } else {
                    store_rows_packed8(&mut b, &y, odd8, hi2, &prs8, 32 * k as u32);
                }
            }
            if tr16 {
                trw.write(&mut b, trgen, |b| {
                    for (k, v) in trv.iter().enumerate() {
                        let f = b.frag_cat(&v.iter().map(|&x| Opnd::Val(x)).collect::<Vec<_>>());
                        let a = b.bind_i32(ev(trwa) + 512 * k as i32);
                        b.store_lds(a, f, MemTy::B128, false);
                    }
                });
                b.wait_lds(0);
                let outs: Vec<ValueId> = trw.read_back(&mut b, trgen, |b| {
                    (0..trv.len()).map(|k| { let a = b.bind_i32(ev(trra) + 512 * k as i32); b.load_lds_tr16_b128(a) }).collect()
                });
                for (k, o) in outs.iter().enumerate() {
                    b.store_global(trp, 32 * k as u32, *o, MemTy::B128, false);
                }
            }
            b.end_if();
        }
        let lg = b.log2_f32(lh);
        let s2 = b.add_f32(mm, lg);
        let ln2 = b.c_f32(std::f32::consts::LN_2);
        let lse = b.mul_f32(s2, ln2);
        let lo = b.bind_i32((ev(bidx) * 16 + ev(m)) * 4);
        let pl = b.let_(Op::PtrAdd { base: Opnd::Val(plse), byte_off: Opnd::Val(lo) });
        b.store_global(pl, 0, lse, MemTy::B32, false);
        flush_stamps(&mut b);
        return b.finish();
    }
    if branchless & (1u64 << 33) != 0 && dg == 2 && !split && !tstamp {
        // (bit 33) pairwise merge of the dim split, symmetric: waves w and w ^ 2 hold the same 256 dims (other pages). Each finalizes
        // half the tiles (page group 0: tiles 0 .. 7, group 1: tiles 8 .. 15) and writes the other half for its partner (lane-native:
        // tile, lane l: 8 floats at 32 l) plus its max / half-sums; then combines in registers and stores bf16 straight to R
        b.wait_lds(0);
        b.barrier();
        pstamp(&mut b, 3);
        let hn = ntw / 2;
        let wsz: i32 = (hn as i32) * 1024 + 256;
        let grp = b.bind_i32(ev(w) >> 1);
        let wr = b.bind_i32(ev(w) * wsz + ev(lane) * 32 + mo.base as i32);
        let wml = b.bind_i32(ev(w) * wsz + (hn as i32) * 1024 + ev(lane) * 4 + mo.base as i32);
        let pw = b.bind_i32(ev(w) ^ 2);
        let rd = b.bind_i32(ev(pw) * wsz + ev(lane) * 32 + mo.base as i32);
        let rml = b.bind_i32(ev(pw) * wsz + (hn as i32) * 1024 + ev(lane) * 4 + mo.base as i32);
        let is0 = b.cmp(CmpPred::Eq, CmpTy::I32, grp, Opnd::I32(0));
        for side in 0..2usize {
            // side 0: group 0 writes tiles hn .. ntw; side 1: group 1 writes tiles 0 .. hn
            let c = if side == 0 { Opnd::Val(is0) } else { Opnd::Val(b.let_(Op::NotI1(Opnd::Val(is0)))) };
            b.begin_if(c);
            mo.at(&t0).write(&mut b, |b| {
                for k in 0..hn {
                    let nt = if side == 0 { hn + k } else { k };
                    let lo = b.frag_slice(Opnd::Var(ov[nt]), 0, 4);
                    let hi = b.frag_slice(Opnd::Var(ov[nt]), 4, 4);
                    let a0 = b.bind_i32(ev(wr) + 1024 * k as i32);
                    b.store_lds(a0, lo, MemTy::B128, false);
                    let a1 = b.bind_i32(ev(wr) + (1024 * k as i32 + 16));
                    b.store_lds(a1, hi, MemTy::B128, false);
                }
                b.store_lds(wml, Opnd::Var(vm), MemTy::B32, false);
                let a = b.bind_i32(ev(wml) + 128);
                b.store_lds(a, Opnd::Var(vl), MemTy::B32, false);
            });
            b.end_if();
        }
        b.wait_lds(0);
        b.barrier();
        let (mp, lp, op): (ValueId, ValueId, Vec<ValueId>) = mo.at(&t0).read(&mut b, |b| {
            let mpv = b.load_lds(rml, MemTy::B32);
            let a = b.bind_i32(ev(rml) + 128);
            let lpv = b.load_lds(a, MemTy::B32);
            let ops: Vec<ValueId> = (0..hn)
                .map(|k| {
                    let a0 = b.bind_i32(ev(rd) + 1024 * k as i32);
                    let a1 = b.bind_i32(ev(a0) + 16);
                    b.load_lds_b128x2(a0, a1)
                })
                .collect();
            (f32_of(b, mpv), f32_of(b, lpv), ops)
        });
        let mm = b.max_f32(Opnd::Var(vm), mp);
        let d_o = b.sub_f32(Opnd::Var(vm), mm);
        let s_o = b.exp2_f32(d_o);
        let d_p = b.sub_f32(mp, mm);
        let s_p = b.exp2_f32(d_p);
        let lo_ = b.mul_f32(Opnd::Var(vl), s_o);
        let lp_ = b.mul_f32(lp, s_p);
        let lsum = b.add_f32(lo_, lp_);
        let sw = b.let_(Op::Permlane16Swap { a: Opnd::Val(lsum), b: Opnd::Val(lsum) });
        let s0 = b.frag_slice(Opnd::Val(sw), 0, 1);
        let s1 = b.frag_slice(Opnd::Val(sw), 1, 1);
        let s0f = f32_of(&mut b, s0);
        let s1f = f32_of(&mut b, s1);
        let lh = b.add_f32(s0f, s1f);
        let rl = b.rcp_f32(lh);
        let invh = b.mul_f32(rl, ksf);
        let fo = b.mul_f32(s_o, invh);
        let fp = b.mul_f32(s_p, invh);
        let gbits = b.bind_i32(ev(g) * 0x3F80_0000);
        let gf = b.let_(Op::BitcastF32(Opnd::Val(gbits)));
        let one = b.c_f32(1.0);
        let hf = b.sub_f32(one, gf);
        let rows = |b: &mut FnBuilder, x: ValueId| -> Vec<ValueId> {
            if branchless & (1u64 << 52) != 0 {
                return rows_share(b, x);
            }
            let s16: Vec<ValueId> = (0..16u8).map(|hh| { let v = b.read_lane(x, hh); f32_of(b, v) }).collect();
            (0..8usize)
                .map(|r| {
                    let t0_ = b.mul_f32(s16[r], hf);
                    let t1_ = b.mul_f32(s16[8 + r], gf);
                    b.add_f32(t0_, t1_)
                })
                .collect()
        };
        let fo_r = rows(&mut b, fo);
        let fp_r = rows(&mut b, fp);
        let fo_p: Vec<ValueId> = (0..4).map(|q| b.frag_cat(&[Opnd::Val(fo_r[2 * q]), Opnd::Val(fo_r[2 * q + 1])])).collect();
        let fp_p: Vec<ValueId> = (0..4).map(|q| b.frag_cat(&[Opnd::Val(fp_r[2 * q]), Opnd::Val(fp_r[2 * q + 1])])).collect();
        // this wave's tiles: grp * hn .. + hn (dims db + 16 (grp hn + k) + m)
        let rbx = b.bind_i32((ev(bidx) * 16 + ev(g) * 8) * 1024 + (ev(db) + ev(grp) * (16 * hn as i32) + ev(m)) * 2);
        let prs: Vec<ValueId> = (0..8i32)
            .map(|r| {
                let o = b.bind_i32(ev(rbx) + r * 1024);
                b.let_(Op::PtrAdd { base: Opnd::Val(pr), byte_off: Opnd::Val(o) })
            })
            .collect();
        let packed = branchless & (1u64 << 34) != 0;
        let z0s = b.c_i32(0);
        let sinkv = b.declare_vars(&[(DType::I32, Opnd::Val(z0s))])[0];
        let (odd2, prs2) = packed_row_ptrs(&mut b, pr, bidx, g, m, ev(db) + ev(grp) * (16 * hn as i32));
        let p8w = branchless & (1u64 << 35) != 0;
        let p16w = branchless & (1u64 << 42) != 0;
        let (odd8w, hi2w, prs8w) = packed8_row_ptrs(&mut b, pr, bidx, g, m, ev(db) + ev(grp) * (16 * hn as i32));
        let (o16w, h2w, h4w, p16w_p) = packed16_row_ptr(&mut b, pr, bidx, g, m, ev(db) + ev(grp) * (16 * hn as i32));
        // (bit 53) the bf16 tiles transposed by LDS: lane (m, g) writes its 8 rows (heads 8 g ..) of dim m as one b128 into a 16 x 16 bf16
        // tile [dim][head] (32-byte rows) of the wave's free slot-1 ring; ds_load_tr16_b128 returns to lane l head (l & 7) + 8 (l >> 4),
        // dims 8 ((l >> 3) & 1) .. + 7: one 16-byte store per lane and tile, no in-register transposes
        pstamp(&mut b, 4);
        let tr16 = branchless & (1u64 << 53) != 0;
        let trw = kw[1].mine(w);
        let trbase = b.bind_i32(trw.base());
        let trwa = b.bind_i32(ev(trbase) + ev(m) * 32 + ev(g) * 16);
        let trra = b.bind_i32(ev(trbase) + (ev(lane) & 15) * 32 + (ev(lane) >> 4) * 16);
        let trgen = b.c_i32(1 << 20);
        let colbase = b.bind_i32(ev(db) + ev(grp) * (16 * hn as i32));
        let trc = b.bind_i32((ev(lane) & 7) + ((ev(lane) >> 4) << 3));
        let tro = b.bind_i32((ev(bidx) * 16 + ev(trc)) * 1024 + (ev(colbase) + (((ev(lane) >> 3) & 1) << 3)) * 2);
        let trp = b.let_(Op::PtrAdd { base: Opnd::Val(pr), byte_off: Opnd::Val(tro) });
        for side in 0..2usize {
            let c = if side == 0 { Opnd::Val(is0) } else { Opnd::Val(b.let_(Op::NotI1(Opnd::Val(is0)))) };
            b.begin_if(c);
            let mut trv: Vec<Vec<ValueId>> = Vec::new();
            for k in 0..hn {
                let nt = if side == 0 { k } else { hn + k };
                if branchless & (1u64 << 38) != 0 {
                    // (bit 38, timing) the combine without its stores: fold the values into one word per lane
                    for r in 0..8u8 {
                        let e = b.frag_slice(Opnd::Var(ov[nt]), r, 1);
                        let ef = f32_of(&mut b, e);
                        let x = b.frag_slice(Opnd::Val(op[k]), r, 1);
                        let xf = f32_of(&mut b, x);
                        let y0 = b.mul_f32(ef, fo_r[r as usize]);
                        let y1 = b.mul_f32(xf, fp_r[r as usize]);
                        let y = b.add_f32(y0, y1);
                        let yb = b.let_(Op::BitcastI32(Opnd::Val(y)));
                        let sn = b.add_i32(Opnd::Var(sinkv), Opnd::Val(yb)); b.set_var(sinkv, Opnd::Val(sn));
                    }
                    continue;
                }
                if packed {
                    let y: Vec<ValueId> = if branchless & (1u64 << 47) != 0 {
                        // (bit 47) the combine in packed math: rows (2 q, 2 q + 1) as pairs, O * fo by v_pk_mul_f32, + P * fp by v_pk_fma_f32
                        let mut out = Vec::with_capacity(8);
                        for q in 0..4u8 {
                            let o2 = b.frag_slice(Opnd::Var(ov[nt]), 2 * q, 2);
                            let p2 = b.frag_slice(Opnd::Val(op[k]), 2 * q, 2);
                            let y2 = b.pk_mul_f32(o2, fo_p[q as usize]);
                            let y2 = b.pk_fma_f32(p2, fp_p[q as usize], y2);
                            for h in 0..2u8 {
                                let e = b.frag_slice(Opnd::Val(y2), h, 1);
                                out.push(f32_of(&mut b, e));
                            }
                        }
                        out
                    } else {
                        (0..8u8)
                        .map(|r| {
                            let e = b.frag_slice(Opnd::Var(ov[nt]), r, 1);
                            let ef = f32_of(&mut b, e);
                            let x = b.frag_slice(Opnd::Val(op[k]), r, 1);
                            let xf = f32_of(&mut b, x);
                            let y0 = b.mul_f32(ef, fo_r[r as usize]);
                            let y1 = b.mul_f32(xf, fp_r[r as usize]);
                            b.add_f32(y0, y1)
                        })
                        .collect()
                    };
                    if tr16 {
                        trv.push((0..4).map(|i| b.cvt_pk_bf16_f32(y[2 * i], y[2 * i + 1])).collect());
                    } else if p16w {
                        store_rows_packed16(&mut b, &y, o16w, h2w, h4w, p16w_p, 32 * k as u32);
                    } else if p8w {
                        store_rows_packed8(&mut b, &y, odd8w, hi2w, &prs8w, 32 * k as u32);
                    } else {
                        store_rows_packed(&mut b, &y, odd2, &prs2, 32 * k as u32);
                    }
                    continue;
                }
                for r in 0..8u8 {
                    let e = b.frag_slice(Opnd::Var(ov[nt]), r, 1);
                    let ef = f32_of(&mut b, e);
                    let x = b.frag_slice(Opnd::Val(op[k]), r, 1);
                    let xf = f32_of(&mut b, x);
                    let y0 = b.mul_f32(ef, fo_r[r as usize]);
                    let y1 = b.mul_f32(xf, fp_r[r as usize]);
                    let y = b.add_f32(y0, y1);
                    let h = b.cvt_pk_bf16_f32(y, y);
                    b.store_global(prs[r as usize], 32 * k as u32, h, MemTy::U16, false);
                }
            }
            if tr16 {
                trw.write(&mut b, trgen, |b| {
                    for (k, v) in trv.iter().enumerate() {
                        let f = b.frag_cat(&v.iter().map(|&x| Opnd::Val(x)).collect::<Vec<_>>());
                        let a = b.bind_i32(ev(trwa) + 512 * k as i32);
                        b.store_lds(a, f, MemTy::B128, false);
                    }
                });
                b.wait_lds(0);
                let outs: Vec<ValueId> = trw.read_back(&mut b, trgen, |b| {
                    (0..trv.len()).map(|k| { let a = b.bind_i32(ev(trra) + 512 * k as i32); b.load_lds_tr16_b128(a) }).collect()
                });
                for (k, o) in outs.iter().enumerate() {
                    b.store_global(trp, 32 * k as u32, *o, MemTy::B128, false);
                }
            }
            b.end_if();
        }
        if branchless & (1u64 << 38) != 0 {
            let ro = b.bind_i32(ev(bidx) * (16 * 512 * 2) + ev(tid) * 4);
            let pa = b.let_(Op::PtrAdd { base: Opnd::Val(pr), byte_off: Opnd::Val(ro) });
            b.store_global(pa, 0, Opnd::Var(sinkv), MemTy::B32, false);
            b.wait_tensor(0);
            flush_stamps(&mut b);
            return b.finish();
        }
        let lg = b.log2_f32(lh);
        let s2 = b.add_f32(mm, lg);
        let ln2 = b.c_f32(std::f32::consts::LN_2);
        let lse = b.mul_f32(s2, ln2);
        let lo = b.bind_i32((ev(bidx) * 16 + ev(m)) * 4);
        let pl = b.let_(Op::PtrAdd { base: Opnd::Val(plse), byte_off: Opnd::Val(lo) });
        b.store_global(pl, 0, lse, MemTy::B32, false);
        b.wait_tensor(0);
        flush_stamps(&mut b);
        return b.finish();
    }
    // ---- merge the four partials (the rings are dead: every wave is past its loop at the barrier) ----
    b.wait_lds(0);
    b.barrier();
    let mlw = |b: &mut FnBuilder, a: ValueId, v: Opnd| b.store_lds(a, v, MemTy::B32, false);
    ml.at(&t0).write(&mut b, |b| {
        // max of head m (both lane halves write the same value), the half-sum of lane (m, g)
        let am = b.bind_i32(ev(w) * 64 + ev(m) * 4 + ml.base as i32);
        mlw(b, am, Opnd::Var(vm));
        let al = b.bind_i32(256 + (ev(w) * 2 + ev(g)) * 64 + ev(m) * 4 + ml.base as i32);
        mlw(b, al, Opnd::Var(vl));
    });
    let mob = if mpad {
        b.bind_i32(ev(w) * wstride + ev(g) * (16384 + 64) + (ev(db) + ev(m)) * 4 + mo.base as i32)
    } else {
        b.bind_i32(ev(w) * 32768 + (ev(g) * 4096 + ev(db) + ev(m)) * 4 + mo.base as i32)
    };
    mo.at(&t0).write(&mut b, |b| {
        for nt in 0..ntw {
            for r in 0..8u8 {
                let e = b.frag_slice(Opnd::Var(ov[nt]), r, 1);
                // O_w [head 8 g + r][dim db + 16 nt + m]
                // the lane base once, the (row, tile) part as the DS offset
                let a = b.bind_i32(ev(mob) + ((r as i32) * 2048 + (64 * nt as i32)));
                b.store_lds(a, e, MemTy::B32, false);
            }
        }
    });
    b.wait_lds(0);
    b.barrier();
    stamp(&mut b);
    // thread t: head h = t / 8, dims 64 (t % 8) .. + 64
    let h = b.bind_i32(ev(tid) >> 3);
    let d0 = b.bind_i32((ev(tid) & 7) << 6);
    // the waves holding this thread's dims: all four, or (dim split) the two of the dim half d0 / 256 (one per page group)
    let wl: Vec<ValueId> = if dg > 1 {
        // the dim group of d0, one wave per page group
        let hh = b.bind_i32(ev(d0) >> (9 - lg_dg));
        (0..ngrp).map(|k| b.bind_i32(ev(hh) + k * dg)).collect()
    } else {
        (0..4).map(|k| b.c_i32(k)).collect()
    };
    let nwl = wl.len();
    let (mx, lt) = ml.at(&t0).read(&mut b, |b| {
        let mw: Vec<ValueId> = (0..nwl)
            .map(|wi| {
                let a = b.bind_i32(ev(h) * 4 + ev(wl[wi]) * 64 + ml.base as i32);
                let v = b.load_lds(a, MemTy::B32);
                f32_of(b, v)
            })
            .collect();
        let mut mx = mw[0];
        for wi in 1..nwl {
            mx = b.max_f32(mx, mw[wi]);
        }
        let mut sc = Vec::new();
        let mut lt: Option<ValueId> = None;
        for wi in 0..nwl {
            let d = b.sub_f32(mw[wi], mx);
            let s = b.exp2_f32(d);
            sc.push(s);
            for gg in 0..2 {
                let a = b.bind_i32(ev(h) * 4 + (ev(wl[wi]) * 2 + gg) * 64 + (256 + ml.base as i32));
                let v = b.load_lds(a, MemTy::B32);
                let vf = f32_of(b, v);
                let t = b.mul_f32(vf, s);
                lt = Some(match lt {
                    None => t,
                    Some(x) => b.add_f32(x, t),
                });
            }
        }
        ((mx, sc), lt.unwrap())
    });
    let (mx, sc) = mx;
    stamp(&mut b);
    if split {
        // the partial of this work-group: O un-normalised (scaled to the merged max), the max and the sum of head h
        // (bit 31) the lane-interleaved read here too: chunk k of thread j = dims 4 (8 k + j) .. (8 threads of a head on consecutive chunks)
        let ileave = branchless & 2147483648 != 0 && dg == 1;
        let jj = b.bind_i32(ev(tid) & 7);
        let fb: Vec<ValueId> = (0..nwl)
            .map(|wi| {
                if ileave {
                    if mpad {
                        b.bind_i32(ev(h) * 2048 + (ev(h) >> 3) * 64 + ev(jj) * 16 + ev(wl[wi]) * wstride + mo.base as i32)
                    } else {
                        b.bind_i32(ev(h) * 2048 + ev(jj) * 16 + ev(wl[wi]) * wstride + mo.base as i32)
                    }
                } else {
                    b.bind_i32(ev(h) * 2048 + ev(d0) * 4 + ev(wl[wi]) * 32768 + mo.base as i32)
                }
            })
            .collect();
    let outs: Vec<ValueId> = mo.at(&t0).read(&mut b, |b| {
            let mut acc: Vec<Option<ValueId>> = vec![None; 64];
            for wi in 0..nwl {
                let v4s: Vec<ValueId> = (0..16).map(|k| { let a = b.bind_i32(ev(fb[wi]) + if ileave { 128 * k } else { 16 * k }); b.load_lds_b128(a) }).collect();
                for k in 0..16 {
                    let v4 = v4s[k as usize];
                    for e in 0..4u8 {
                        let x = b.frag_slice(Opnd::Val(v4), e, 1);
                        let xf = f32_of(b, x);
                        let t = b.mul_f32(xf, sc[wi as usize]);
                        let i = 4 * k as usize + e as usize;
                        acc[i] = Some(match acc[i] {
                            None => t,
                            Some(y) => b.add_f32(y, t),
                        });
                    }
                }
            }
            acc.into_iter().map(|x| x.unwrap()).collect()
        });
        let pws = b.let_(Op::KernargPtr { offset: 80 });
        let s_count = b.let_(Op::KernargI32 { offset: 100 });
        let wsb = b.bind_i32((ev(bidx) * ev(s_count) + ev(sid)) * WS_BYTES as i32);
        let wo = if ileave { b.bind_i32(ev(wsb) + (ev(h) * 512 + ev(jj) * 4) * 4) } else { b.bind_i32(ev(wsb) + (ev(h) * 512 + ev(d0)) * 4) };
        let pwo = b.let_(Op::PtrAdd { base: Opnd::Val(pws), byte_off: Opnd::Val(wo) });
        if fused {
            b.buf_produce("ws", sid);
        }
        for k in 0..16u32 {
            let parts: Vec<Opnd> = (0..4).map(|i| Opnd::Val(b.let_(Op::BitcastI32(Opnd::Val(outs[4 * k as usize + i]))))).collect();
            let v = b.frag_cat(&parts);
            b.store_global(pwo, if ileave { 128 * k } else { 16 * k }, v, MemTy::B128, false);
        }
        let wm = b.bind_i32(ev(wsb) + (8192 + ev(h)) * 4);
        let pwm = b.let_(Op::PtrAdd { base: Opnd::Val(pws), byte_off: Opnd::Val(wm) });
        b.store_global(pwm, 0, mx, MemTy::B32, false);
        b.store_global(pwm, 64, lt, MemTy::B32, false);
        if fused {
            b.tile_end();
            // single-launch combine: wave w's partial (heads 4 w .. 4 w + 3) is published, then a ticket on counter[b][w] (one per lane);
            // the wave holding the last ticket of the S splits combines those 4 heads (lane = head 4 w + lane / 8, dims 64 (lane % 8) ..)
            b.fence_release();
            let pcnt = b.let_(Op::KernargPtr { offset: 56 });
            let co = b.bind_i32((ev(bidx) * 4 + ev(w)) * 4);
            let pc = b.let_(Op::PtrAdd { base: Opnd::Val(pcnt), byte_off: Opnd::Val(co) });
            let one = b.c_i32(1);
            let old = b.atomic_add_u32(pc, 0, Opnd::Val(one));
            let lastt = b.bind_i32(ev(s_count) * 32 - 1);
            let is_last = b.cmp(CmpPred::Ge, CmpTy::I32, old, lastt);
            let any = b.any_lane(is_last);
            b.begin_if(Opnd::Val(any));
            b.fence_acquire();
            // reset for the next launch (every split has arrived)
            let zr = b.c_i32(0);
            b.store_global(pc, 0, zr, MemTy::B32, false);
            let neg = b.c_f32(-1.0e30);
            let zf = b.c_f32(0.0);
            let mut inits = vec![(DType::F32, Opnd::Val(neg)), (DType::F32, Opnd::Val(zf))];
            for _ in 0..64 {
                inits.push((DType::F32, Opnd::Val(zf)));
            }
            let st = b.declare_vars(&inits);
            let (vmx, vls) = (st[0], st[1]);
            let ovs: Vec<VarId> = st[2..].to_vec();
            let smax = b.bind_i32(ev(s_count) - 1);
            // pass 1: the max over the splits
            let z0 = b.c_i32(0);
            let lv = b.begin_loop(&[(DType::I32, Opnd::Val(z0))]);
            let si = lv[0];
            b.assume(si, Ext::c(0), Ext::c(7));
            let sic = b.let_(Op::MinI32(Opnd::Var(si), Opnd::Val(smax)));
            let wsb1 = b.bind_i32((ev(bidx) * ev(s_count) + ev(sic)) * WS_BYTES as i32);
            let wm1 = b.bind_i32(ev(wsb1) + (8192 + ev(h)) * 4);
            let pm1 = b.let_(Op::PtrAdd { base: Opnd::Val(pws), byte_off: Opnd::Val(wm1) });
            b.buf_consume("ws", sic);
            let msv = b.load_global(pm1, 0, MemTy::B32);
            b.tile_end();
            let msf = f32_of(&mut b, msv);
            let m2 = b.max_f32(Opnd::Var(vmx), msf);
            b.set_var(vmx, Opnd::Val(m2));
            let s1 = b.bind_i32(amdgpu_dsl::varx(si) + 1);
            b.set_var(si, Opnd::Val(s1));
            let f1 = b.cmp(CmpPred::Ge, CmpTy::I32, s1, s_count);
            b.break_if(f1);
            b.end_loop();
            // pass 2: the rescaled sums and O
            let z1 = b.c_i32(0);
            let lv2 = b.begin_loop(&[(DType::I32, Opnd::Val(z1))]);
            let sj = lv2[0];
            b.assume(sj, Ext::c(0), Ext::c(7));
            let sjc = b.let_(Op::MinI32(Opnd::Var(sj), Opnd::Val(smax)));
            let wsb2 = b.bind_i32((ev(bidx) * ev(s_count) + ev(sjc)) * WS_BYTES as i32);
            let wm2 = b.bind_i32(ev(wsb2) + (8192 + ev(h)) * 4);
            let pm2 = b.let_(Op::PtrAdd { base: Opnd::Val(pws), byte_off: Opnd::Val(wm2) });
            b.buf_consume("ws", sjc);
            let msv2 = b.load_global(pm2, 0, MemTy::B32);
            let lsv2 = b.load_global(pm2, 64, MemTy::B32);
            let msf2 = f32_of(&mut b, msv2);
            let lsf2 = f32_of(&mut b, lsv2);
            let dd = b.sub_f32(msf2, Opnd::Var(vmx));
            let scl = b.exp2_f32(dd);
            let ltt = b.mul_f32(lsf2, scl);
            let l2 = b.add_f32(Opnd::Var(vls), ltt);
            b.set_var(vls, Opnd::Val(l2));
            let wo2 = b.bind_i32(ev(wsb2) + (ev(h) * 512 + ev(d0)) * 4);
            let po2 = b.let_(Op::PtrAdd { base: Opnd::Val(pws), byte_off: Opnd::Val(wo2) });
            let v4s: Vec<ValueId> = (0..16u32).map(|k| b.load_global(po2, 16 * k, MemTy::B128)).collect();
            b.tile_end();
            for k in 0..16usize {
                for e in 0..4u8 {
                    let x = b.frag_slice(Opnd::Val(v4s[k]), e, 1);
                    let xf = f32_of(&mut b, x);
                    let tt = b.mul_f32(xf, scl);
                    let i = 4 * k + e as usize;
                    let y = b.add_f32(Opnd::Var(ovs[i]), tt);
                    b.set_var(ovs[i], Opnd::Val(y));
                }
            }
            let s2 = b.bind_i32(amdgpu_dsl::varx(sj) + 1);
            b.set_var(sj, Opnd::Val(s2));
            let f2 = b.cmp(CmpPred::Ge, CmpTy::I32, s2, s_count);
            b.break_if(f2);
            b.end_loop();
            let rl = b.rcp_f32(Opnd::Var(vls));
            let inv = b.mul_f32(rl, ksf);
            let rb_off = b.bind_i32((ev(bidx) * 16 + ev(h)) * 1024 + ev(d0) * 2);
            let prb = b.let_(Op::PtrAdd { base: Opnd::Val(pr), byte_off: Opnd::Val(rb_off) });
            for k in 0..8u32 {
                let parts: Vec<Opnd> = (0..4)
                    .map(|i| {
                        let a = b.mul_f32(Opnd::Var(ovs[8 * k as usize + 2 * i]), inv);
                        let c = b.mul_f32(Opnd::Var(ovs[8 * k as usize + 2 * i + 1]), inv);
                        Opnd::Val(b.cvt_pk_bf16_f32(a, c))
                    })
                    .collect();
                let v = b.frag_cat(&parts);
                b.store_global(prb, 16 * k, v, MemTy::B128, false);
            }
            let lg = b.log2_f32(Opnd::Var(vls));
            let s3 = b.add_f32(Opnd::Var(vmx), lg);
            let ln2 = b.c_f32(std::f32::consts::LN_2);
            let lse = b.mul_f32(s3, ln2);
            let lo = b.bind_i32((ev(bidx) * 16 + ev(h)) * 4);
            let pl = b.let_(Op::PtrAdd { base: Opnd::Val(plse), byte_off: Opnd::Val(lo) });
            b.store_global(pl, 0, lse, MemTy::B32, false);
            b.end_if();
        }
        flush_stamps(&mut b);
        return b.finish();
    }
    let rl = b.rcp_f32(lt);
    let inv = b.mul_f32(rl, ksf);
    let scaled: Vec<ValueId> = sc.iter().map(|&s| b.mul_f32(s, inv)).collect();
    if branchless & 2147483648 != 0 {
        // (bit 31) bank-conflict-free final read: step k, the 8 threads of head h read 8 consecutive 16-byte chunks (dims 4 (8 k + j) ..),
        // instead of each thread reading its own 256 contiguous bytes (lanes 256 B apart: one bank for the whole wave)
        let j = b.bind_i32(ev(tid) & 7);
        if branchless & (1u64 << 41) != 0 && dg == 1 {
            // (bit 41) 16-byte output stores: step k, thread j of head h takes dims 8 (8 k + j) .. + 8 (two LDS chunks 32 B apart per
            // lane), so the 8 threads of a head write one full 128-byte line per step (the 8-byte form wrote half lines)
            let hb = if mpad {
                b.bind_i32(ev(h) * 2048 + (ev(h) >> 3) * 64 + ev(j) * 32 + mo.base as i32)
            } else {
                b.bind_i32(ev(h) * 2048 + ev(j) * 32 + mo.base as i32)
            };
            let outs: Vec<ValueId> = mo.at(&t0).read(&mut b, |b| {
                let mut acc: Vec<Option<ValueId>> = vec![None; 64];
                for wi in 0..nwl {
                    let v4s: Vec<ValueId> = (0..16)
                        .map(|q| {
                            let k = q / 2;
                            let a = b.bind_i32(ev(hb) + (256 * k + 16 * (q % 2) + wi as i32 * wstride));
                            b.load_lds_b128(a)
                        })
                        .collect();
                    for q in 0..16usize {
                        for e in 0..4u8 {
                            let x = b.frag_slice(Opnd::Val(v4s[q]), e, 1);
                            let xf = f32_of(b, x);
                            let tt = b.mul_f32(xf, scaled[wi as usize]);
                            let i = 4 * q + e as usize;
                            acc[i] = Some(match acc[i] {
                                None => tt,
                                Some(y) => b.add_f32(y, tt),
                            });
                        }
                    }
                }
                acc.into_iter().map(|x| x.unwrap()).collect()
            });
            let rb_off = b.bind_i32((ev(bidx) * 16 + ev(h)) * 1024 + ev(j) * 16);
            let prb = b.let_(Op::PtrAdd { base: Opnd::Val(pr), byte_off: Opnd::Val(rb_off) });
            for k in 0..8u32 {
                let parts: Vec<Opnd> = (0..4usize).map(|i| Opnd::Val(b.cvt_pk_bf16_f32(outs[8 * k as usize + 2 * i], outs[8 * k as usize + 2 * i + 1]))).collect();
                let v = b.frag_cat(&parts);
                b.store_global(prb, 128 * k, v, MemTy::B128, false);
            }
            let lg = b.log2_f32(lt);
            let s2 = b.add_f32(mx, lg);
            let ln2 = b.c_f32(std::f32::consts::LN_2);
            let lse = b.mul_f32(s2, ln2);
            let lo = b.bind_i32((ev(bidx) * 16 + ev(h)) * 4);
            let pl = b.let_(Op::PtrAdd { base: Opnd::Val(plse), byte_off: Opnd::Val(lo) });
            b.store_global(pl, 0, lse, MemTy::B32, false);
            flush_stamps(&mut b);
            return b.finish();
        }
        // chunk k (dims 4 (8 k + j) ..) lies in dim group k / (16 / dg); its waves: group + kk dg (kk = the page group, scale sc[kk])
        let kpg = 16 / dg as i32;
        let hb = if mpad {
            b.bind_i32(ev(h) * 2048 + (ev(h) >> 3) * 64 + ev(j) * 16 + mo.base as i32)
        } else {
            b.bind_i32(ev(h) * 2048 + ev(j) * 16 + mo.base as i32)
        };
        let outs: Vec<ValueId> = mo.at(&t0).read(&mut b, |b| {
            let mut acc: Vec<Option<ValueId>> = vec![None; 64];
            for wi in 0..nwl {
                let v4s: Vec<ValueId> = (0..16)
                    .map(|k| {
                        let wave = if dg > 1 { k / kpg + wi as i32 * dg as i32 } else { wi as i32 };
                        let a = b.bind_i32(ev(hb) + (128 * k + wave * wstride));
                        b.load_lds_b128(a)
                    })
                    .collect();
                for k in 0..16 {
                    for e in 0..4u8 {
                        let x = b.frag_slice(Opnd::Val(v4s[k as usize]), e, 1);
                        let xf = f32_of(b, x);
                        let t = b.mul_f32(xf, scaled[wi as usize]);
                        let i = 4 * k as usize + e as usize;
                        acc[i] = Some(match acc[i] {
                            None => t,
                            Some(y) => b.add_f32(y, t),
                        });
                    }
                }
            }
            acc.into_iter().map(|x| x.unwrap()).collect()
        });
        // 4 bf16 (8 bytes) per step: R[b][h][4 (8 k + j) ..]
        let rb_off = b.bind_i32((ev(bidx) * 16 + ev(h)) * 1024 + ev(j) * 8);
        let prb = b.let_(Op::PtrAdd { base: Opnd::Val(pr), byte_off: Opnd::Val(rb_off) });
        for k in 0..16u32 {
            let p0 = b.cvt_pk_bf16_f32(outs[4 * k as usize], outs[4 * k as usize + 1]);
            let p1 = b.cvt_pk_bf16_f32(outs[4 * k as usize + 2], outs[4 * k as usize + 3]);
            let v = b.frag_cat(&[Opnd::Val(p0), Opnd::Val(p1)]);
            b.store_global(prb, 64 * k, v, MemTy::B64, false);
        }
        let lg = b.log2_f32(lt);
        let s2 = b.add_f32(mx, lg);
        let ln2 = b.c_f32(std::f32::consts::LN_2);
        let lse = b.mul_f32(s2, ln2);
        let lo = b.bind_i32((ev(bidx) * 16 + ev(h)) * 4);
        let pl = b.let_(Op::PtrAdd { base: Opnd::Val(plse), byte_off: Opnd::Val(lo) });
        b.store_global(pl, 0, lse, MemTy::B32, false);
        flush_stamps(&mut b);
        return b.finish();
    }
    let fb: Vec<ValueId> = (0..nwl).map(|wi| b.bind_i32(ev(h) * 2048 + ev(d0) * 4 + ev(wl[wi]) * 32768 + mo.base as i32)).collect();
    let outs: Vec<ValueId> = mo.at(&t0).read(&mut b, |b| {
        let mut acc: Vec<Option<ValueId>> = vec![None; 64];
        for wi in 0..nwl {
            let v4s: Vec<ValueId> = (0..16).map(|k| { let a = b.bind_i32(ev(fb[wi]) + 16 * k); b.load_lds_b128(a) }).collect();
            for k in 0..16 {
                let v4 = v4s[k as usize];
                for e in 0..4u8 {
                    let x = b.frag_slice(Opnd::Val(v4), e, 1);
                    let xf = f32_of(b, x);
                    let t = b.mul_f32(xf, scaled[wi as usize]);
                    let i = 4 * k as usize + e as usize;
                    acc[i] = Some(match acc[i] {
                        None => t,
                        Some(y) => b.add_f32(y, t),
                    });
                }
            }
        }
        acc.into_iter().map(|x| x.unwrap()).collect()
    });
    stamp(&mut b);
    // bf16 pairs -> 8 x 16-byte stores of R[b][h][d0 ..]
    let rb_off = b.bind_i32((ev(bidx) * 16 + ev(h)) * 1024 + ev(d0) * 2);
    let prb = b.let_(Op::PtrAdd { base: Opnd::Val(pr), byte_off: Opnd::Val(rb_off) });
    for k in 0..8u32 {
        let parts: Vec<Opnd> = (0..4).map(|i| Opnd::Val(b.cvt_pk_bf16_f32(outs[8 * k as usize + 2 * i], outs[8 * k as usize + 2 * i + 1]))).collect();
        let v = b.frag_cat(&parts);
        if !tstamp {
            b.store_global(prb, 16 * k, v, MemTy::B128, false);
        }
    }
    // LSE of head h (the 8 threads of the head write the same value)
    let lg = b.log2_f32(lt);
    let s2 = b.add_f32(mx, lg);
    let ln2 = b.c_f32(std::f32::consts::LN_2);
    let lse = b.mul_f32(s2, ln2);
    let lo = b.bind_i32((ev(bidx) * 16 + ev(h)) * 4);
    let pl = b.let_(Op::PtrAdd { base: Opnd::Val(plse), byte_off: Opnd::Val(lo) });
    if tstamp {
        stamp(&mut b);
        flush_stamps(&mut b);
        return b.finish();
    }
    b.store_global(pl, 0, lse, MemTy::B32, false);
    b.finish()
}

/// Minimal repro for the branch-free rescale: `nv` loop-carried Frag8 accumulators; per iteration each is scaled in place per row
/// (`var_scale_lane`, alpha[r] = in[(i * 8 + r) * 32 + lane]), unconditionally or under `any_lane(alpha < 1)` (`branch`), then accumulated
/// in place by a WMMA of fp8 ones x twos (+128 per element). Output out[(v * 8 + r) * 32 + lane]. Host: `g1250_probe_host varscale`.
pub fn probe_g1250_varscale(name: &str, nv: usize, branch: bool) -> Function {
    let mut b = FnBuilder::new(name, 32);
    b.arg("out", DType::Ptr, 0, 8);
    b.arg("inp", DType::Ptr, 8, 8);
    b.arg("n", DType::I32, 16, 4);
    b.arg_tensor("out", Ext::c((nv * 8 * 32 * 4) as i64));
    // the host allocates the input for the 64 iterations the loop counter is bounded by
    b.arg_tensor("inp", Ext::c(64 * 8 * 32 * 4));
    b.ka_range(16, 1, 64);
    let po = b.let_(Op::KernargPtr { offset: 0 });
    let pi = b.let_(Op::KernargPtr { offset: 8 });
    let n = b.let_(Op::KernargI32 { offset: 16 });
    let tid = b.let_(Op::WorkitemId);
    let ones = b.c_i32(0x3838_3838);
    let fa = b.frag_cat(&[Opnd::Val(ones); 8]);
    // B = fp8 2.0 (distinct registers from A): +128 per element per WMMA
    let twos = b.c_i32(0x4040_4040);
    let fb = b.frag_cat(&[Opnd::Val(twos); 8]);
    let mut inits = Vec::new();
    for _ in 0..nv {
        let z = b.frag_cat(&[Opnd::I32(0); 8]);
        inits.push((WmmaKind::Fp8_16x16x64.acc_ty(), Opnd::Val(z)));
    }
    let ov = b.declare_vars(&inits);
    let z = b.c_i32(0);
    let lv = b.begin_loop(&[(DType::I32, Opnd::Val(z))]);
    let i = lv[0];
    b.assume(i, Ext::c(0), Ext::c(63));
    let al: Vec<ValueId> = (0..8)
        .map(|r| {
            let off = b.bind_i32(((amdgpu_dsl::varx(i) * 8 + r) * 32 + ev(tid)) * 4);
            let pa = b.let_(Op::PtrAdd { base: Opnd::Val(pi), byte_off: Opnd::Val(off) });
            let v = b.load_global(pa, 0, MemTy::B32);
            f32_of(&mut b, v)
        })
        .collect();
    if branch {
        let lt = b.cmp(CmpPred::Lt, CmpTy::F32, al[0], Opnd::F32(1.0));
        let any = b.let_(Op::AnyLane(Opnd::Val(lt)));
        let one = b.c_i32(1);
        let anyb = b.cmp(CmpPred::Eq, CmpTy::I32, one, Opnd::I32(1));
        let _ = (any, anyb);
        b.begin_if(any);
    }
    for v in 0..nv {
        for r in 0..8u8 {
            b.var_scale_lane(ov[v], r, al[r as usize]);
        }
    }
    if branch {
        b.end_if();
    }
    for v in 0..nv {
        let d = b.wmma(WmmaKind::Fp8_16x16x64, fa, fb, Some(Opnd::Var(ov[v])));
        b.set_var(ov[v], Opnd::Val(d));
    }
    let i1 = b.bind_i32(amdgpu_dsl::varx(i) + 1);
    b.set_var(i, Opnd::Val(i1));
    let fin = b.cmp(CmpPred::Ge, CmpTy::I32, i1, n);
    b.break_if(fin);
    b.end_loop();
    for v in 0..nv {
        for r in 0..8u8 {
            let e = b.frag_slice(Opnd::Var(ov[v]), r, 1);
            let off = b.bind_i32(((v as i32 * 8 + r as i32) * 32 + ev(tid)) * 4);
            let pa = b.let_(Op::PtrAdd { base: Opnd::Val(po), byte_off: Opnd::Val(off) });
            b.store_global(pa, 0, e, MemTy::B32, false);
        }
    }
    b.finish()
}
