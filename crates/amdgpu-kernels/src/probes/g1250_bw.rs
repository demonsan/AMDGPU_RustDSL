//! gfx1250 read-bandwidth probes (HBM roofline for the MLA / GEMM): every workgroup streams its own contiguous chunk of `src` once and
//! keeps a digest, so nothing is dead and the host can check every byte was read. Host `tests/gpu/g1250_bw_host.cpp`.
//!
//! * `probe_g1250_bw_load`: 256 work-items, per loop iteration four coalesced `global_load_b128` per work-item (16 KiB per workgroup and
//!   iteration), the four dwords of every load XOR-folded into a per-lane digest. Kernargs: src @0, out @8 (u32 per work-item), iters @16.
//! * `probe_g1250_bw_tdm`: one wave, a ring of `SLOTS` LDS slots of one 16 KiB tensor row each; per iteration one `tensor_load_to_lds`
//!   of the next row into the next slot with up to `SLOTS - 1` loads in flight; the digest XOR-folds dword lane of every row after it
//!   lands. Kernargs: src @0, out @8 (u32 per lane), iters @16 (>= SLOTS).
//!
//! Workgroup w reads bytes [w * iters * 16 KiB, (w + 1) * iters * 16 KiB) of `src` (the host sizes `src` = grid x iters x 16 KiB).

use amdgpu_dsl::{ev, varx, CmpPred, CmpTy, DType, Ext, FnBuilder, Function, MemTy, Op, Opnd, ValueId};

const ROW: i32 = 16384;

pub fn probe_g1250_bw_load() -> Function {
    let mut b = FnBuilder::new("probe_g1250_bw_load", 256);
    b.arg("src", DType::Ptr, 0, 8);
    b.arg("out", DType::Ptr, 8, 8);
    b.arg("iters", DType::I32, 16, 4);
    b.sym_range("ITERS", 1, 1 << 12);
    b.ka_is(16, Ext::sym("ITERS"));
    b.arg_tensor("src", Ext::grid_x() * Ext::sym("ITERS") * Ext::c(ROW as i64));
    b.arg_tensor("out", Ext::grid_x() * Ext::c(1024));
    let ps = b.let_(Op::KernargPtr { offset: 0 });
    let po = b.let_(Op::KernargPtr { offset: 8 });
    let iters = b.let_(Op::KernargI32 { offset: 16 });
    let tid = b.let_(Op::WorkitemId);
    let wg = b.let_(Op::WorkgroupIdX);
    let wbase = b.let_(Op::MulI32(Opnd::Val(wg), Opnd::Val(iters)));
    let lane16 = b.bind_i32(ev(tid) * 16);
    let z = b.c_i32(0);
    let v = b.begin_loop(&[(DType::I32, Opnd::Val(z)), (DType::I32, Opnd::Val(z))]);
    let (it, dig) = (v[0], v[1]);
    b.assume(it, Ext::c(0), Ext::sym("ITERS") - Ext::c(1));
    let row = b.bind_i32(ev(wbase) + varx(it));
    let rb = b.bind_i32(ev(row) * ROW);
    let off = b.bind_i32(ev(rb) + ev(lane16));
    let mut acc = Opnd::Var(dig);
    let loads: Vec<_> = (0..4i32)
        .map(|k| {
            let ok = b.bind_i32(ev(off) + 4096 * k);
            let q = b.let_(Op::PtrAdd { base: Opnd::Val(ps), byte_off: Opnd::Val(ok) });
            b.load_global(q, 0, MemTy::B128)
        })
        .collect();
    for l in loads {
        for d in 0..4u8 {
            let x = b.frag_slice(Opnd::Val(l), d, 1);
            let y = b.let_(Op::XorI32(acc, Opnd::Val(x)));
            acc = Opnd::Val(y);
        }
    }
    b.set_var(dig, acc);
    let tn = b.bind_i32(varx(it) + 1);
    b.set_var(it, Opnd::Val(tn));
    let fin = b.cmp(CmpPred::Ge, CmpTy::I32, tn, iters);
    b.break_if(fin);
    b.end_loop();
    let o = b.bind_i32(ev(wg) * 1024 + ev(tid) * 4);
    let qo = b.let_(Op::PtrAdd { base: Opnd::Val(po), byte_off: Opnd::Val(o) });
    b.store_global(qo, 0, Opnd::Var(dig), MemTy::B32, false);
    b.finish()
}

pub fn probe_g1250_bw_tdm() -> Function {
    const SLOTS: i32 = 4;
    let mut b = FnBuilder::new("probe_g1250_bw_tdm", 32);
    b.arg("src", DType::Ptr, 0, 8);
    b.arg("out", DType::Ptr, 8, 8);
    b.arg("iters", DType::I32, 16, 4);
    b.sym_range("ITERS", SLOTS as i64, 1 << 12);
    b.ka_is(16, Ext::sym("ITERS"));
    b.arg_tensor("src", Ext::grid_x() * Ext::sym("ITERS") * Ext::c(ROW as i64));
    b.arg_tensor("out", Ext::grid_x() * Ext::c(128));
    b.lds((SLOTS * ROW) as u32);
    let ps = b.let_(Op::KernargPtr { offset: 0 });
    let po = b.let_(Op::KernargPtr { offset: 8 });
    let iters = b.let_(Op::KernargI32 { offset: 16 });
    let tid = b.let_(Op::WorkitemId);
    let wg = b.let_(Op::WorkgroupIdX);
    let wbase = b.let_(Op::MulI32(Opnd::Val(wg), Opnd::Val(iters)));
    // one row of 4096 dwords per load (a 1 x 4096 tile of a rows x 4096 tensor)
    let tile = amdgpu_dsl::TensorTile { data_size: 4, tensor_dim: [Opnd::I32(4096), Opnd::I32(1)], stride0: Opnd::I32(4096), tile: [4096, 1], pad: None, wg_mask: 0 };
    let z = b.c_i32(0);
    let v = b.begin_loop(&[(DType::I32, Opnd::Val(z)), (DType::I32, Opnd::Val(z))]);
    let (it, dig) = (v[0], v[1]);
    b.assume(it, Ext::c(0), Ext::sym("ITERS") - Ext::c(1));
    let row = b.bind_i32(ev(wbase) + varx(it));
    let goff = b.bind_i32(ev(row) * ROW);
    let slot = b.bind_i32(varx(it) & (SLOTS - 1));
    let la = b.bind_i32(ev(slot) * ROW);
    let (g0, g1) = b.tensor_desc_2d(&tile, Opnd::Val(ps), Opnd::Val(goff), Opnd::Val(la));
    b.tensor_load_to_lds(Opnd::Val(g0), Opnd::Val(g1), None, amdgpu_dsl::TdmCpol::default());
    // the oldest load in flight has landed once at most SLOTS - 1 are outstanding: fold one dword per lane of its slot
    b.wait_tensor((SLOTS - 1) as u8);
    let old = b.bind_i32((varx(it) + 1) & (SLOTS - 1));
    let ra = b.bind_i32(ev(old) * ROW + ev(tid) * 4);
    let x = b.load_lds(ra, MemTy::B32);
    // (the first SLOTS - 1 iterations have no landed row yet)
    let ready = b.cmp(CmpPred::Ge, CmpTy::I32, Opnd::Var(it), Opnd::I32(SLOTS - 1));
    let xs = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(ready), a: Opnd::Val(x), b: Opnd::I32(0) });
    let y = b.let_(Op::XorI32(Opnd::Var(dig), Opnd::Val(xs)));
    b.set_var(dig, Opnd::Val(y));
    let tn = b.bind_i32(varx(it) + 1);
    b.set_var(it, Opnd::Val(tn));
    let fin = b.cmp(CmpPred::Ge, CmpTy::I32, tn, iters);
    b.break_if(fin);
    b.end_loop();
    b.wait_tensor(0);
    // the last SLOTS - 1 rows (iters - 3 .. iters - 1)
    let mut d = Opnd::Var(dig);
    for j in 1..SLOTS {
        let r = b.bind_i32(ev(iters) - j);
        let s = b.bind_i32(ev(r) & (SLOTS - 1));
        let a = b.bind_i32(ev(s) * ROW + ev(tid) * 4);
        let x = b.load_lds(a, MemTy::B32);
        let y = b.let_(Op::XorI32(d, Opnd::Val(x)));
        d = Opnd::Val(y);
    }
    let o = b.bind_i32(ev(wg) * 128 + ev(tid) * 4);
    let qo = b.let_(Op::PtrAdd { base: Opnd::Val(po), byte_off: Opnd::Val(o) });
    b.store_global(qo, 0, d, MemTy::B32, false);
    b.finish()
}

/// The MLA's own page op (kernel-opt's question: does the op shape or the pad limit the MLA below the TDM roof?): 4 waves per workgroup,
/// every wave streams its own pages with one `tensor_load_to_lds` of a whole 36 864-byte page (data size 8, a 4608 x 1 tile) into its
/// own LDS slot, with the MLA's `PageLayout` pad (`pad`) or none, ONE load in flight per wave (issue, wait, fold, next). Wave v of
/// workgroup w reads pages [(4 w + v) iters, (4 w + v + 1) iters). The digest XOR-folds dword `lane` of every page. Kernargs: src @0,
/// out @8 (u32 per work-item), iters @16.
pub fn probe_g1250_bw_page(pad: bool) -> Function {
    page_with(pad, false)
}

/// `probe_g1250_bw_page` at the MLA's occupancy: the LDS of the shipped `_ws` (308 736 bytes), so one workgroup (4 waves, 4 pages in
/// flight) per CU.
pub fn probe_g1250_bw_page_1wg() -> Function {
    page_with(true, true)
}

fn page_with(pad: bool, one_wg: bool) -> Function {
    const PAGE: i32 = 36864;
    let layout = amdgpu_stage::attention::mla::PageLayout::plan();
    let pad_v = if pad { layout.pad } else { None };
    let slot = if pad { layout.slot_bytes } else { PAGE };
    let mut b = FnBuilder::new(if one_wg { "probe_g1250_bw_page_1wg" } else if pad { "probe_g1250_bw_page" } else { "probe_g1250_bw_page_nopad" }, 128);
    b.arg("src", DType::Ptr, 0, 8);
    b.arg("out", DType::Ptr, 8, 8);
    b.arg("iters", DType::I32, 16, 4);
    b.sym_range("ITERS", 1, 1 << 12);
    b.ka_is(16, Ext::sym("ITERS"));
    b.arg_tensor("src", Ext::grid_x() * Ext::sym("ITERS") * Ext::c(4 * PAGE as i64));
    b.arg_tensor("out", Ext::grid_x() * Ext::c(512));
    b.lds(if one_wg { 308_736 } else { (4 * slot) as u32 });
    let ps = b.let_(Op::KernargPtr { offset: 0 });
    let po = b.let_(Op::KernargPtr { offset: 8 });
    let iters = b.let_(Op::KernargI32 { offset: 16 });
    let tid = b.let_(Op::WorkitemId);
    let wg = b.let_(Op::WorkgroupIdX);
    let wv0 = b.bind_i32(ev(tid) >> 5);
    let wv = b.read_first_lane(wv0);
    let lane = b.bind_i32(ev(tid) & 31);
    let wid = b.bind_i32(ev(wg) * 4 + ev(wv));
    let wbase = b.let_(Op::MulI32(Opnd::Val(wid), Opnd::Val(iters)));
    let la = b.bind_i32(ev(wv) * slot);
    let tile = amdgpu_dsl::TensorTile { data_size: 8, tensor_dim: [Opnd::I32(PAGE / 8), Opnd::I32(1)], stride0: Opnd::I32(PAGE / 8), tile: [(PAGE / 8) as u16, 1], pad: pad_v, wg_mask: 0 };
    let ra = b.bind_i32(ev(la) + ev(lane) * 4);
    let z = b.c_i32(0);
    let v = b.begin_loop(&[(DType::I32, Opnd::Val(z)), (DType::I32, Opnd::Val(z))]);
    let (it, dig) = (v[0], v[1]);
    b.assume(it, Ext::c(0), Ext::sym("ITERS") - Ext::c(1));
    let page = b.bind_i32(ev(wbase) + varx(it));
    let goff = b.bind_i32(ev(page) * PAGE);
    let (g0, g1) = b.tensor_desc_2d(&tile, Opnd::Val(ps), Opnd::Val(goff), Opnd::Val(la));
    b.tensor_load_to_lds(Opnd::Val(g0), Opnd::Val(g1), None, amdgpu_dsl::TdmCpol::default());
    b.wait_tensor(0);
    let x = b.load_lds(ra, MemTy::B32);
    let y = b.let_(Op::XorI32(Opnd::Var(dig), Opnd::Val(x)));
    b.set_var(dig, Opnd::Val(y));
    let tn = b.bind_i32(varx(it) + 1);
    b.set_var(it, Opnd::Val(tn));
    let fin = b.cmp(CmpPred::Ge, CmpTy::I32, tn, iters);
    b.break_if(fin);
    b.end_loop();
    let o = b.bind_i32(ev(wg) * 512 + ev(tid) * 4);
    let qo = b.let_(Op::PtrAdd { base: Opnd::Val(po), byte_off: Opnd::Val(o) });
    b.store_global(qo, 0, Opnd::Var(dig), MemTy::B32, false);
    b.finish()
}

/// `probe_g1250_bw_pagew_<hex mask>` (kernel-opt's interaction question): the page stream at the MLA occupancy (one workgroup of 4 waves
/// per CU, one page load in flight per wave) with synthetic per-page work on the previous page's slot while the next page streams in, at
/// the MLA's per-page rate. Each wave has two slots: page p is loaded into slot p & 1 while the work reads slot (p + 1) & 1, then the
/// wave waits for page p. Mask bits: 1 = `ds_load_b128` of the slot (36 KiB per page: 72 loads per lane), 2 = the same twice (2x),
/// 4 = 34 register-only fp8 WMMAs per page (8 accumulators), 8 = `ds_load_tr8_b64` of the slot (36 KiB: 144 per lane), 0x10 = 400 VALU\n/// permutes per page independent of the reads (4 chains: 200 `v_perm_b32`, 100 DPP quad-perm moves, 100 `v_permlane16_b32`). The work's
/// results go to `junk` (never checked: the first read is of unwritten LDS); the digest of the streamed bytes (dword `lane` of every
/// page) is checked as in `probe_g1250_bw_page`. Kernargs: src @0, out @8 (u32 per work-item), iters @16, junk @24 (u32 per work-item).
pub fn probe_g1250_bw_pagew(hex: &str) -> Option<Function> {
    use amdgpu_dsl::WmmaKind;
    let mask = u32::from_str_radix(hex, 16).ok().filter(|m| *m > 0 && *m < 128)?;
    const PAGE: i32 = 36864;
    let layout = amdgpu_stage::attention::mla::PageLayout::plan();
    let slot = layout.slot_bytes;
    let mut b = FnBuilder::new(&format!("probe_g1250_bw_pagew_{hex}"), 128);
    b.arg("src", DType::Ptr, 0, 8);
    b.arg("out", DType::Ptr, 8, 8);
    b.arg("iters", DType::I32, 16, 4);
    b.arg("junk", DType::Ptr, 24, 8);
    b.sym_range("ITERS", 1, 1 << 12);
    b.ka_is(16, Ext::sym("ITERS"));
    b.arg_tensor("src", Ext::grid_x() * Ext::sym("ITERS") * Ext::c(4 * PAGE as i64));
    b.arg_tensor("out", Ext::grid_x() * Ext::c(512));
    b.arg_tensor("junk", Ext::grid_x() * Ext::c(512));
    assert!(8 * slot <= 320 * 1024, "two slots per wave must fit");
    b.lds((8 * slot) as u32);
    let ps = b.let_(Op::KernargPtr { offset: 0 });
    let po = b.let_(Op::KernargPtr { offset: 8 });
    let pj = b.let_(Op::KernargPtr { offset: 24 });
    let iters = b.let_(Op::KernargI32 { offset: 16 });
    let tid = b.let_(Op::WorkitemId);
    let wg = b.let_(Op::WorkgroupIdX);
    let wv0 = b.bind_i32(ev(tid) >> 5);
    let wv = b.read_first_lane(wv0);
    let lane = b.bind_i32(ev(tid) & 31);
    let wid = b.bind_i32(ev(wg) * 4 + ev(wv));
    let wbase = b.let_(Op::MulI32(Opnd::Val(wid), Opnd::Val(iters)));
    let sbase = b.bind_i32(ev(wv) * (2 * slot));
    // (0x40: only the first half of the page goes through the tensor load)
    let tdm_bytes = if mask & 0x40 != 0 { PAGE / 2 } else { PAGE };
    let tile = amdgpu_dsl::TensorTile { data_size: 8, tensor_dim: [Opnd::I32(tdm_bytes / 8), Opnd::I32(1)], stride0: Opnd::I32(PAGE / 8), tile: [(tdm_bytes / 8) as u16, 1], pad: layout.pad, wg_mask: 0 };
    let fa = b.frag_cat(&[Opnd::I32(0x3838_3838); 8]);
    let fb = b.frag_cat(&[Opnd::I32(0x3030_3030); 8]);
    let z = b.c_i32(0);
    let mut inits: Vec<(DType, Opnd)> = vec![(DType::I32, Opnd::Val(z)), (DType::I32, Opnd::Val(z)), (DType::I32, Opnd::Val(z))];
    let nacc = if mask & 4 != 0 { 8 } else { 0 };
    for _ in 0..nacc {
        let za = b.frag_cat(&[Opnd::I32(0); 8]);
        inits.push((WmmaKind::Fp8_16x16x64.acc_ty(), Opnd::Val(za)));
    }
    let v = b.begin_loop(&inits);
    let (it, dig, junk) = (v[0], v[1], v[2]);
    let acc: Vec<_> = v[3..].to_vec();
    b.assume(it, Ext::c(0), Ext::sym("ITERS") - Ext::c(1));
    let page = b.bind_i32(ev(wbase) + varx(it));
    let goff = b.bind_i32(ev(page) * PAGE);
    let cur = b.bind_i32(varx(it) & 1);
    let la = b.bind_i32(ev(sbase) + ev(cur) * slot);
    let prev = b.bind_i32(ev(sbase) + (1 - ev(cur)) * slot);
    let (g0, g1) = b.tensor_desc_2d(&tile, Opnd::Val(ps), Opnd::Val(goff), Opnd::Val(la));
    b.tensor_load_to_lds(Opnd::Val(g0), Opnd::Val(g1), None, amdgpu_dsl::TdmCpol::default());
    // the work, on the previous page's slot while this page streams in. 0x20: the reads come from global memory (the page's own bytes,
    // `global_load_b128` / `global_load_tr8_b64` into VGPRs) instead of the LDS slot; 0x40 (split): the tensor load brings only the
    // first half of the page, the LDS reads cover that half (of the previous page), and the second half of THIS page is read straight
    // from global memory (b128 / tr8 into VGPRs: half the page stream bypasses LDS)
    let gwork = mask & 0x20 != 0;
    let split = mask & 0x40 != 0;
    let mut j = Opnd::Var(junk);
    let reps = if mask & 2 != 0 { 2 } else if mask & 1 != 0 { 1 } else { 0 };
    let nb = if split { 36 } else { 72 };
    let nt = if split { 72 } else { 144 };
    // (batches of 8 / 16 loads issued before any is consumed, as the MLA's fragment loads are: the reads are not one latency chain)
    let mut reads = |b: &mut FnBuilder, j: &mut Opnd, global: bool, gbase: Option<ValueId>, tr: bool, n: i32| {
        // (global reads: the whole set in flight at once - HBM latency needs depth, the VGPRs have room at one wave per SIMD)
        let (stride, lanew, batch) = if tr { (256, 8, if global { n as usize } else { 16 }) } else { (512, 16, if global { n as usize } else { 8 }) };
        let base = match gbase {
            Some(g) => b.bind_i32(ev(g) + ev(lane) * lanew),
            None => b.bind_i32(ev(prev) + ev(lane) * lanew),
        };
        for k0 in (0..n).step_by(batch) {
            let xs: Vec<_> = (k0..(k0 + batch as i32).min(n))
                .map(|k| {
                    let a = b.bind_i32(ev(base) + stride * k);
                    if global {
                        let q = b.let_(Op::PtrAdd { base: Opnd::Val(ps), byte_off: Opnd::Val(a) });
                        b.load_global(q, 0, if tr { MemTy::TrB8 } else { MemTy::B128 })
                    } else if tr {
                        b.load_lds_tr_b8(a)
                    } else {
                        b.load_lds_b128(a)
                    }
                })
                .collect();
            for (i, x) in xs.into_iter().enumerate() {
                let s = b.frag_slice(Opnd::Val(x), (i % if tr { 2 } else { 4 }) as u8, 1);
                let y = b.let_(Op::XorI32(*j, Opnd::Val(s)));
                *j = Opnd::Val(y);
            }
        }
    };
    let gb = if split { Some(b.bind_i32(ev(goff) + PAGE / 2)) } else { Some(goff) };
    for _ in 0..reps {
        reads(&mut b, &mut j, gwork, if gwork { gb } else { None }, false, nb);
        if split {
            reads(&mut b, &mut j, true, gb, false, nb);
        }
    }
    if mask & 8 != 0 {
        reads(&mut b, &mut j, gwork, if gwork { gb } else { None }, true, nt);
        if split {
            reads(&mut b, &mut j, true, gb, true, nt);
        }
    }    b.set_var(junk, j);
    for k in 0..(if nacc > 0 { 34 } else { 0 }) {
        let d = b.wmma(WmmaKind::Fp8_16x16x64, fa, fb, Some(Opnd::Var(acc[k % 8])));
        b.set_var(acc[k % 8], Opnd::Val(d));
    }
    b.wait_tensor(0);
    let ra = b.bind_i32(ev(la) + ev(lane) * 4);
    let x = b.load_lds(ra, MemTy::B32);
    let y = b.let_(Op::XorI32(Opnd::Var(dig), Opnd::Val(x)));
    b.set_var(dig, Opnd::Val(y));
    let tn = b.bind_i32(varx(it) + 1);
    b.set_var(it, Opnd::Val(tn));
    let fin = b.cmp(CmpPred::Ge, CmpTy::I32, tn, iters);
    b.break_if(fin);
    b.end_loop();
    let o = b.bind_i32(ev(wg) * 512 + ev(tid) * 4);
    let qo = b.let_(Op::PtrAdd { base: Opnd::Val(po), byte_off: Opnd::Val(o) });
    b.store_global(qo, 0, Opnd::Var(dig), MemTy::B32, false);
    let mut jj = Opnd::Var(junk);
    for a in &acc {
        let s = b.frag_slice(Opnd::Var(*a), 0, 1);
        let y = b.let_(Op::XorI32(jj, Opnd::Val(s)));
        jj = Opnd::Val(y);
    }
    let qj = b.let_(Op::PtrAdd { base: Opnd::Val(pj), byte_off: Opnd::Val(o) });
    b.store_global(qj, 0, jj, MemTy::B32, false);
    Some(b.finish())
}

/// `probe_g1250_wmma_loop`: a register-only stream of block-scaled f4 WMMAs (8 independent accumulators, 64 WMMAs per iteration; A / B /
/// scales constant in registers), for measuring the WMMA issue counters of encoding variants (tools/mi450/wmma_issue.sh patches the
/// assembled forms). Kernargs: out @0 (u32 per work-item), iters @8. 128 work-items.
pub fn probe_g1250_wmma_loop() -> Function {
    use amdgpu_dsl::{WmmaKind, WmmaScale};
    let mut b = FnBuilder::new("probe_g1250_wmma_loop", 128);
    b.arg("out", DType::Ptr, 0, 8);
    b.arg("iters", DType::I32, 8, 4);
    b.sym_range("ITERS", 1, 1 << 20);
    b.ka_is(8, Ext::sym("ITERS"));
    b.arg_tensor("out", Ext::grid_x() * Ext::c(512));
    let po = b.let_(Op::KernargPtr { offset: 0 });
    let iters = b.let_(Op::KernargI32 { offset: 8 });
    let tid = b.let_(Op::WorkitemId);
    let wg = b.let_(Op::WorkgroupIdX);
    let k = WmmaKind::ScaleF4_32x16x128;
    let fa: Vec<_> = (0..2).map(|i| b.frag_cat(&vec![Opnd::I32(0x2222_2222 + i); k.a_dwords() as usize])).collect();
    let fb: Vec<_> = (0..4).map(|i| b.frag_cat(&vec![Opnd::I32(0x1111_1111 + i); k.b_dwords() as usize])).collect();
    let sa = b.c_i32(0x7f7f_7f7f);
    let sb = b.c_i32(0x7f7f_7f7f);
    let z = b.c_i32(0);
    let mut inits: Vec<(DType, Opnd)> = vec![(DType::I32, Opnd::Val(z))];
    for _ in 0..8 {
        let za = b.frag_cat(&vec![Opnd::I32(0); k.c_dwords() as usize]);
        inits.push((k.acc_ty(), Opnd::Val(za)));
    }
    let v = b.begin_loop(&inits);
    let it = v[0];
    let acc: Vec<_> = v[1..].to_vec();
    b.assume(it, Ext::c(0), Ext::sym("ITERS") - Ext::c(1));
    for r in 0..8usize {
        // row i (A fragment i % 2) across the 8 accumulators (B fragment j % 4): the GEMM's row order
        for j in 0..8usize {
            let d = b.wmma_scaled(k, fa[r % 2], fb[j % 4], Some(Opnd::Var(acc[j])), WmmaScale { sa: Opnd::Val(sa), sb: Opnd::Val(sb), b_row1: false });
            b.set_var(acc[j], Opnd::Val(d));
        }
    }
    let tn = b.bind_i32(varx(it) + 1);
    b.set_var(it, Opnd::Val(tn));
    let fin = b.cmp(CmpPred::Ge, CmpTy::I32, tn, iters);
    b.break_if(fin);
    b.end_loop();
    let mut x = Opnd::I32(0);
    for a in &acc {
        let s = b.frag_slice(Opnd::Var(*a), 0, 1);
        let y = b.let_(Op::XorI32(x, Opnd::Val(s)));
        x = Opnd::Val(y);
    }
    let o = b.bind_i32(ev(wg) * 512 + ev(tid) * 4);
    let q = b.let_(Op::PtrAdd { base: Opnd::Val(po), byte_off: Opnd::Val(o) });
    b.store_global(q, 0, x, MemTy::B32, false);
    b.finish()
}