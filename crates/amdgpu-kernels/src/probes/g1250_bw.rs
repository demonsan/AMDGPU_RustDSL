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

use amdgpu_dsl::{ev, varx, CmpPred, CmpTy, DType, Ext, FnBuilder, Function, MemTy, Op, Opnd};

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