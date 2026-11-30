//! Short-sequence single-step MLA decode kernels (`mla_g1250_qh16_p1`, `_p2`, `_p4`) and unified `gfx1250` MLA dispatch (`choose_mla_qh16`).
//!
//! Why dedicated 1-step short-sequence kernels win on `1..4` pages (`ctx <= 256`):
//! 1. **Zero redundant TDM traffic & compact LDS (up to 4 WGs/WGP)**:
//!    - `_p1` (`1` page, `ctx <= 64`, `dg = 4`): all 4 waves cooperatively load 4 x `9.2 KiB` quarters of the single shared page (`37 KiB` TDM total instead of `4 x 37 = 148 KiB`; `54,400 B` raw LDS / `55,296 B` at 2 KiB allocation granule -> 5 WGs/WGP by LDS, 4 WGs/WGP with `208` VGPRs).
//!    - `_p2` (`1..2` pages, `ctx <= 128`, `dg = 2`): all 4 waves cooperatively load 4 x `18.4 KiB` halves of the 2 shared pages (`74 KiB` TDM total instead of `148 KiB`; `92,416 B` raw LDS / `94,208 B` rounded -> 3 WGs/WGP by LDS and `336` VGPRs).
//!    - `_p4` (`1..4` pages, `ctx <= 256`, `dg = 1`): wave `w < npages` loads its single private page into a 1-slot ring (`152,064 B` raw LDS / `153,600 B` rounded -> 2 WGs/WGP by LDS, 1 WG/WGP with `784` VGPRs).
//! 2. **Single-step math (zero loop, zero accumulator zeroing, zero O-rescale)**:
//!    Because each wave processes at most 1 page, every PV `16x16x64` FP8 WMMA uses `C = None` (`VWmmaF32_16x16x64Fp8Z`, inline `0`), saving `64..256` `v_mov_b32` zeroing instructions and removing the entire O-rescale phase (`alpha`, `rows_share`, `64..128` `v_pk_mul_f32`).
//! 3. **Zero intra-page `va_vdst == 0` Mode-2 drains & 30-dword kernarg preload**:
//!    All 30 kernarg dwords (`120 B`) are preloaded into `s[2..31]`, `LTP[b..b+1]` + `LTL[b]` scalar loads fire before Q address setup, and LDS base+lane VGPRs (`nrow`, `rrow`, `vrow`) are computed before the 18 Q `global_load_b128`s so Q's single `s_wait_alu` retires them once.

use amdgpu_dsl::{ev, CompileProfile, CmpPred, CmpTy, DType, Ext, FnBuilder, Function, MemTy, Op, Opnd, TdmCpol, TensorTile, ValueId, WmmaKind};
use amdgpu_stage::attention::mla::{PageLayout, DV, PAGE_BYTES, PAGE_TOKENS, ROPE_OFF};
use amdgpu_stage::gemm::tdm::tdm_group0;
use amdgpu_tile::shared::{Layout, LdsPlan, SlotIdx};

use super::g1250_mla_ws::{f32_of, rows_share};

const MAX_PAGES: i32 = 1024;
const NT: usize = 32;

pub const MLA_P1: &str = "mla_g1250_qh16_p1";
pub const MLA_P2: &str = "mla_g1250_qh16_p2";
pub const MLA_P4: &str = "mla_g1250_qh16_p4";
pub const MLA_WS2: &str = "mla_g1250_qh16_ws2";
pub const MLA_WS: &str = "mla_g1250_qh16_ws";

/// Selects the optimal `gfx1250` `qh16` fp8 MLA decode kernel for `(batch, max_ctx_tokens)` (`page_size = 64`).
/// Every returned kernel is sound on variable-length batches whose per-sequence length is in `1..=max_ctx_tokens`.
pub fn choose_mla_qh16(b: i64, max_ctx: i64) -> Option<&'static str> {
    if b < 1 || b > 65535 || max_ctx < 1 || max_ctx > 65536 {
        return None;
    }
    let pages = (max_ctx + 63) / 64;
    Some(match pages {
        1 => MLA_P1,
        2 => MLA_P2,
        3..=4 => MLA_P4,
        5..=6 => MLA_WS2,
        _ => MLA_WS,
    })
}

/// All shipped `gfx1250` MLA decode kernels tracked by `loop-heads --shipped` and `compile-batch --target gfx1250`.
pub fn shipped_mla_kernel_names() -> &'static [&'static str] {
    &[MLA_P1, MLA_P2, MLA_P4, "mla_g1250_qh16_ws4", MLA_WS2, MLA_WS]
}

fn apply_short_opts(mut f: Function, ralru: bool) -> Function {
    f.lower_opts.push("mode2".into());
    if ralru {
        f.lower_opts.push("ralru".into());
    }
    f.lower_opts.extend(["vopd".into(), "mulshl".into(), "wcse".into(), "cfopt".into()]);
    f.kd.push(("cfclean".into(), 1));
    f.kd.push(("preload_max".into(), 30));
    f
}

pub fn mla_g1250_qh16_p1() -> Function {
    apply_short_opts(build_short(MLA_P1, 1), true)
}

pub fn mla_g1250_qh16_p2() -> Function {
    apply_short_opts(build_short(MLA_P2, 2), true)
}

pub fn mla_g1250_qh16_p4() -> Function {
    apply_short_opts(build_short(MLA_P4, 4), true)
}

fn slice_f32(b: &mut FnBuilder, v: ValueId, idx: u8) -> ValueId {
    let s = b.frag_slice(Opnd::Val(v), idx, 1);
    f32_of(b, s)
}

/// `max_pages` in `{1, 2, 4}` -> `dg = 4 / max_pages` (`4`, `2`, `1`), `ntw = 32 / dg` (`8`, `16`, `32`).
fn build_short(name: &str, max_pages: i32) -> Function {
    let dg = 4 / max_pages;
    let lg_dg = dg.trailing_zeros() as i32;
    let ntw = NT / dg as usize;
    let layout = PageLayout::plan();
    let slot = layout.slot_bytes as i64;

    let mut b = FnBuilder::new(name, 128);
    b.compile_profile(CompileProfile::Gemm);
    for (i, n) in ["R", "LSE", "Q", "KV", "LTP", "LTD", "LTL", "QTP", "QS", "KS", "VSC"].iter().enumerate() {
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
    b.sym_range("P", 1, 1 << 24);
    b.sym_range("NPG", 1, 1 << 26);
    b.arg_tensor("KV", Ext::sym("P") * Ext::c(PAGE_BYTES as i64));
    b.arg_tensor("LTD", Ext::sym("NPG") * Ext::c(4));

    let mut lds = LdsPlan::new();
    let wstride: i32 = 32768 + 128;
    let (kv_sh, kw0, mo, tr16) = match max_pages {
        1 => {
            let kv = lds.tile("KV0", slot, Layout::Linear);
            let tr = lds.private("TR16", 4096, 4, &[]);
            (Some(kv), None, None, tr)
        }
        2 => {
            let kv = lds.tile("KV01", 2 * slot, Layout::Linear);
            let mo_sz = 4 * ((ntw / 2) as i64 * 1024 + 256);
            let mo_buf = lds.tile_over("MO", mo_sz, &[&kv]);
            let tr = lds.private("TR16", 4096, 4, &[]);
            (Some(kv), None, Some(mo_buf), tr)
        }
        _ => {
            let kw = lds.private("KVW0", slot, 4, &[]);
            let mo_buf = lds.tile_over("MO", 4 * wstride as i64, &[&kw]);
            let tr = lds.private("TR16", 4096, 4, &[&kw, &mo_buf]);
            (None, Some(kw), Some(mo_buf), tr)
        }
    };
    lds.commit(&mut b);

    let kp = |b: &mut FnBuilder, i: u32| b.let_(Op::KernargPtr { offset: 8 * i });
    let (pr, plse, pq, pkv, pltp, pltd, pltl) = (kp(&mut b, 0), kp(&mut b, 1), kp(&mut b, 2), kp(&mut b, 3), kp(&mut b, 4), kp(&mut b, 5), kp(&mut b, 6));
    let (pqs, pks) = (kp(&mut b, 8), kp(&mut b, 9));
    let sc = b.let_(Op::KernargI32 { offset: 92 });

    let bidx = b.let_(Op::WorkgroupIdY);
    let s_ld = |b: &mut FnBuilder, p: ValueId, off: ValueId| {
        let q = b.let_(Op::PtrAdd { base: Opnd::Val(p), byte_off: Opnd::Val(off) });
        b.let_(Op::LoadScalar { base: Opnd::Val(q), byte_off: 0 })
    };
    // 1) Fire sequence bounds immediately at kernel entry so SMEM latency hides under Q setup & 18 global_load_b128s
    let bo = b.let_(Op::ShlI32(Opnd::Val(bidx), Opnd::I32(2)));
    let kv0 = s_ld(&mut b, pltp, bo);
    let bo4 = b.add_i32(bo, Opnd::I32(4));
    let kv1 = s_ld(&mut b, pltp, bo4);
    let last = s_ld(&mut b, pltl, bo);

    let tid = b.let_(Op::WorkitemId);
    let lane = b.let_(Op::AndI32(Opnd::Val(tid), Opnd::I32(31)));
    let wv = b.let_(Op::LshrI32(Opnd::Val(tid), Opnd::I32(5)));
    let w = b.read_first_lane(wv);
    let m = b.let_(Op::AndI32(Opnd::Val(lane), Opnd::I32(15)));
    let g = b.let_(Op::LshrI32(Opnd::Val(lane), Opnd::I32(4)));
    let grp = if dg > 1 { b.bind_i32(ev(w) >> lg_dg) } else { w };
    let hd = b.bind_i32(ev(w) & (dg - 1));
    let db = if dg > 1 { b.bind_i32(ev(hd) * (512 / dg)) } else { b.c_i32(0) };

    // 2) Precompute LDS base + lane offsets BEFORE Q global loads so Q's s_wait_alu retires them once (zero intra-page va_vdst==0 drains!)
    let kofs = layout.at_expr(&mut b, ev(m) * DV + ev(g) * 32);
    let rofs = layout.at_expr(&mut b, ev(m) * 64 + ev(g) * 32 + ROPE_OFF);
    let vofs = layout.at_expr(&mut b, (((ev(lane) >> 4) << 3) + (ev(lane) & 3) + (((ev(lane) >> 3) & 1) << 2)) * DV + (((ev(lane) >> 2) & 1) << 3) + ev(db));
    let page_base = match (&kv_sh, &kw0) {
        (Some(sh), _) if max_pages == 1 => b.c_i32(sh.base as i32),
        (Some(sh), _) => b.bind_i32(ev(grp) * layout.slot_bytes + sh.base as i32),
        (_, Some(kw)) => b.bind_i32(kw.mine(w).base()),
        _ => unreachable!(),
    };
    let nrow = b.bind_i32(ev(page_base) + ev(kofs));
    let rrow = b.bind_i32(ev(page_base) + ev(rofs));
    let vrow = b.bind_i32(ev(page_base) + ev(vofs));

    // 3) Issue all 18 Q global_load_b128s
    let qrow = b.bind_i32((ev(bidx) * 16 + ev(m)) * 768 + ev(g) * 32);
    let pqr = b.let_(Op::PtrAdd { base: Opnd::Val(pq), byte_off: Opnd::Val(qrow) });
    let q: Vec<ValueId> = (0..9u32)
        .map(|c| {
            let parts: Vec<Opnd> = (0..2u32).map(|j| Opnd::Val(b.load_global(pqr, 64 * c + 16 * j, MemTy::B128))).collect();
            b.frag_cat(&parts)
        })
        .collect();

    // 4) Bounds contract & cooperative / per-wave single-step TDM page load
    let npages = b.bind_i32(ev(kv1) - ev(kv0));
    b.assume_trusted(npages, Ext::c(1), Ext::c(MAX_PAGES as i64), "host contract: every sequence has 1 .. 1024 pages (ctx <= 65536)");
    b.assume_trusted(kv0, Ext::c(0), Ext::sym("NPG") - Ext::c(1), "host contract: LTP is monotone and LTP[B] <= NPG");
    let kv_end = b.bind_i32(ev(kv0) + ev(npages));
    b.assume_trusted(kv_end, Ext::c(1), Ext::sym("NPG"), "host contract: LTP[b + 1] <= NPG");
    b.assume_trusted(last, Ext::c(1), Ext::c(PAGE_TOKENS as i64), "host contract: the last page holds 1 .. 64 tokens");
    let ctx = b.bind_i32(((ev(npages) - 1) << 6) + ev(last));

    let t0 = SlotIdx::new(Opnd::I32(0), Opnd::I32(0));
    let gen0 = b.c_i32(0);
    match max_pages {
        1 => {
            // 4 waves each load one 9,216 B quarter of the shared page simultaneously
            const QBYTES: i32 = PAGE_BYTES / 4;
            let eo = b.bind_i32(ev(kv0) * 4);
            let pe = b.let_(Op::PtrAdd { base: Opnd::Val(pltd), byte_off: Opnd::Val(eo) });
            let pid = b.let_(Op::LoadScalar { base: Opnd::Val(pe), byte_off: 0 });
            b.assume_trusted(pid, Ext::c(0), Ext::sym("P") - Ext::c(1), "host contract: page id < P");
            let tile_q = TensorTile { data_size: 8, tensor_dim: [Opnd::I32(QBYTES / 8), Opnd::I32(1)], stride0: Opnd::I32(QBYTES / 8), tile: [(QBYTES / 8) as u16, 1], pad: layout.pad, wg_mask: 0 };
            let (_, g1q) = b.tensor_desc_2d(&tile_q, Opnd::Val(pkv), Opnd::I32(0), Opnd::I32(0));
            let off = b.bind_i32(ev(pid) * PAGE_BYTES + ev(w) * QBYTES);
            let kv = kv_sh.as_ref().unwrap();
            let lds_a = b.bind_i32(ev(w) * layout.quarter_lds + kv.base as i32);
            let g0 = tdm_group0(&mut b, pkv, off, Opnd::Val(lds_a));
            kv.at(&t0).write(&mut b, |b| b.tensor_load_to_lds(Opnd::Val(g0), Opnd::Val(g1q), None, TdmCpol::default()));
        }
        2 => {
            // 4 waves each load one 18,432 B half (page `grp = w >> 1`, half `sub = w & 1`) simultaneously
            const HBYTES: i32 = PAGE_BYTES / 2;
            let er = b.bind_i32(ev(kv0) + ev(grp));
            let el = b.bind_i32(ev(kv_end) - 1);
            let ec = b.let_(Op::MinI32(Opnd::Val(er), Opnd::Val(el)));
            let eo = b.bind_i32(ev(ec) * 4);
            let pe = b.let_(Op::PtrAdd { base: Opnd::Val(pltd), byte_off: Opnd::Val(eo) });
            let pid = b.let_(Op::LoadScalar { base: Opnd::Val(pe), byte_off: 0 });
            b.assume_trusted(pid, Ext::c(0), Ext::sym("P") - Ext::c(1), "host contract: page id < P");
            let tile_h = TensorTile { data_size: 8, tensor_dim: [Opnd::I32(HBYTES / 8), Opnd::I32(1)], stride0: Opnd::I32(HBYTES / 8), tile: [(HBYTES / 8) as u16, 1], pad: layout.pad, wg_mask: 0 };
            let (_, g1h) = b.tensor_desc_2d(&tile_h, Opnd::Val(pkv), Opnd::I32(0), Opnd::I32(0));
            let sub = b.bind_i32(ev(w) & 1);
            let off = b.bind_i32(ev(pid) * PAGE_BYTES + ev(sub) * HBYTES);
            let kv = kv_sh.as_ref().unwrap();
            let lds_a = b.bind_i32(ev(w) * (2 * layout.quarter_lds) + kv.base as i32);
            let g0 = tdm_group0(&mut b, pkv, off, Opnd::Val(lds_a));
            kv.at(&t0).write(&mut b, |b| b.tensor_load_to_lds(Opnd::Val(g0), Opnd::Val(g1h), None, TdmCpol::default()));
        }
        _ => {
            // Wave `w < npages` loads its own full 36,864 B page into `KVW0.mine(w)`
            let has_w = b.cmp(CmpPred::Lt, CmpTy::I32, w, npages);
            b.begin_if(has_w);
            let er = b.bind_i32(ev(kv0) + ev(w));
            let el = b.bind_i32(ev(kv_end) - 1);
            let ec = b.let_(Op::MinI32(Opnd::Val(er), Opnd::Val(el)));
            let eo = b.bind_i32(ev(ec) * 4);
            let pe = b.let_(Op::PtrAdd { base: Opnd::Val(pltd), byte_off: Opnd::Val(eo) });
            let pid = b.let_(Op::LoadScalar { base: Opnd::Val(pe), byte_off: 0 });
            b.assume_trusted(pid, Ext::c(0), Ext::sym("P") - Ext::c(1), "host contract: page id < P");
            let tile_p = TensorTile { data_size: 8, tensor_dim: [Opnd::I32(PAGE_BYTES / 8), Opnd::I32(1)], stride0: Opnd::I32(PAGE_BYTES / 8), tile: [(PAGE_BYTES / 8) as u16, 1], pad: layout.pad, wg_mask: 0 };
            let (_, g1p) = b.tensor_desc_2d(&tile_p, Opnd::Val(pkv), Opnd::I32(0), Opnd::I32(0));
            let off = b.bind_i32(ev(pid) * PAGE_BYTES);
            let mine = kw0.as_ref().unwrap().mine(w);
            let lds_a = b.bind_i32(mine.base());
            let g0 = tdm_group0(&mut b, pkv, off, Opnd::Val(lds_a));
            mine.write(&mut b, gen0, |b| b.tensor_load_to_lds(Opnd::Val(g0), Opnd::Val(g1p), None, TdmCpol::default()));
            b.end_if();
        }
    }

    // 5) Load QS / KS scales while TDM is in flight
    let zero = b.c_i32(0);
    let qs = s_ld(&mut b, pqs, zero);
    let ks = s_ld(&mut b, pks, zero);
    let qsf = b.let_(Op::BitcastF32(Opnd::Val(qs)));
    let ksf = b.let_(Op::BitcastF32(Opnd::Val(ks)));
    let scf = b.let_(Op::BitcastF32(Opnd::Val(sc)));
    let c1 = b.mul_f32(qsf, ksf);
    let c2 = b.mul_f32(c1, scf);
    let log2e = b.c_f32(std::f32::consts::LOG2_E);
    let cscale = b.mul_f32(c2, log2e);
    let neg = b.c_f32(-1.0e30);
    let zf = b.c_f32(0.0);

    let kb: Vec<i32> = (0..32).map(|l| (l & 15) * DV + (l >> 4) * 32).collect();
    let rb: Vec<i32> = (0..32).map(|l| (l & 15) * 64 + (l >> 4) * 32 + ROPE_OFF).collect();
    let vb: Vec<i32> = (0..32).map(|f| (8 * (f >> 4) + (f & 3) + 4 * ((f >> 3) & 1)) * DV + 8 * ((f >> 2) & 1)).collect();
    let kd: Vec<Vec<i32>> = (0..4).map(|j| (0..9).map(|c| if c < 8 { layout.delta(&kb, 16 * j * DV + 64 * c) } else { layout.delta(&rb, 16 * j * 64) }).collect()).collect();
    let vd: Vec<Vec<i32>> = (0..4).map(|jj| (0..NT as i32).map(|nt| layout.delta(&vb, 16 * jj * DV + 16 * nt)).collect()).collect();

    let s_compute = |b: &mut FnBuilder| -> Vec<ValueId> {
        let frag = |b: &mut FnBuilder, j: usize, c: usize| {
            let lo = if c < 8 { b.bind_i32(ev(nrow) + kd[j][c]) } else { b.bind_i32(ev(rrow) + kd[j][c]) };
            let hi = b.bind_i32(ev(lo) + 16);
            b.load_lds_b128x2(lo, hi)
        };
        let mut acc: Vec<Option<Opnd>> = vec![None; 4];
        let mut cur: Vec<ValueId> = (0..4).map(|j| frag(b, j, 0)).collect();
        for c in 0..9usize {
            let next: Vec<ValueId> = if c + 1 < 9 { (0..4).map(|j| frag(b, j + 0, c + 1)).collect() } else { Vec::new() };
            for j in 0..4 {
                let d = b.wmma(WmmaKind::Fp8_16x16x64, cur[j], q[c], acc[j]);
                acc[j] = Some(Opnd::Val(d));
            }
            cur = next;
        }
        acc.into_iter().map(|a| match a { Some(Opnd::Val(v)) => v, _ => unreachable!() }).collect()
    };

    let soft_single = |b: &mut FnBuilder, svals: &[ValueId], page: ValueId| -> (ValueId, ValueId, ValueId) {
        let tok_lim = b.bind_i32(ev(ctx) - (ev(page) << 6));
        let mut x: Vec<ValueId> = Vec::with_capacity(32);
        for j in 0..4 {
            for r in 0..8u8 {
                let si = b.frag_slice(Opnd::Val(svals[j]), r, 1);
                let sf = f32_of(b, si);
                let tk = b.bind_i32(ev(g) * 8 + (16 * j as i32 + r as i32));
                let ok = b.cmp(CmpPred::Lt, CmpTy::I32, tk, tok_lim);
                x.push(b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(ok), a: Opnd::Val(sf), b: Opnd::Val(neg) }));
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
        let s0 = slice_f32(b, sw, 0);
        let s1 = slice_f32(b, sw, 1);
        let pm_raw = b.max_f32(s0, s1);
        let m_page = b.mul_f32(pm_raw, cscale);
        let sc2 = b.frag2_dup(cscale);
        let nm = b.neg_f32(m_page);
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
                let ef = slice_f32(b, dp[k], h);
                p.push(b.exp2_f32(ef));
            }
        }
        let mut pairs: Vec<ValueId> = (0..16).map(|k| b.frag_cat(&[Opnd::Val(p[2 * k]), Opnd::Val(p[2 * k + 1])])).collect();
        while pairs.len() > 1 {
            pairs = (0..pairs.len() / 2).map(|k| b.pk_add_f32(pairs[2 * k], pairs[2 * k + 1])).collect();
        }
        let q0 = slice_f32(b, pairs[0], 0);
        let q1 = slice_f32(b, pairs[0], 1);
        let lsum = b.add_f32(q0, q1);
        let parts: Vec<Opnd> = (0..8).map(|k| Opnd::Val(b.cvt_pk_fp8x4_f32(p[4 * k], p[4 * k + 1], p[4 * k + 2], p[4 * k + 3]))).collect();
        let pa = b.frag_cat(&parts);
        (pa, m_page, lsum)
    };

    let pv_zero_c = |b: &mut FnBuilder, pa: ValueId| -> Vec<ValueId> {
        let vgrp = |b: &mut FnBuilder, grp_i: usize| -> Vec<ValueId> {
            (0..4)
                .map(|k| {
                    let nt = 4 * grp_i + k;
                    let a: Vec<ValueId> = (0..4).map(|jj| b.bind_i32(ev(vrow) + vd[jj][nt])).collect();
                    b.load_lds_tr_b8x4(a[0], a[1], a[2], a[3])
                })
                .collect()
        };
        let mut out = Vec::with_capacity(ntw);
        let mut cur = vgrp(b, 0);
        for grp_i in 0..ntw / 4 {
            let next = if grp_i + 1 < ntw / 4 { vgrp(b, grp_i + 1) } else { Vec::new() };
            for k in 0..4 {
                // Zero-C (`None`): no prior page exists in single-step kernels!
                out.push(b.wmma(WmmaKind::Fp8_16x16x64, pa, cur[k], None));
            }
            cur = next;
        }
        out
    };

    let trw = tr16.mine(w);
    let trbase = b.bind_i32(trw.base());
    let trwa = b.bind_i32(ev(trbase) + ev(m) * 32 + ev(g) * 16);
    let trra = b.bind_i32(ev(trbase) + (ev(lane) & 15) * 32 + (ev(lane) >> 4) * 16);
    let trgen = b.c_i32(1 << 20);
    let trc = b.bind_i32((ev(lane) & 7) + ((ev(lane) >> 4) << 3));

    match max_pages {
        1 => {
            b.wait_tensor(0);
            b.barrier();
            let kv = kv_sh.as_ref().unwrap();
            let svals = kv.at(&t0).read(&mut b, |b| s_compute(b));
            let pg0 = b.c_i32(0);
            let (pa, m_page, lsum) = soft_single(&mut b, &svals, pg0);
            let o_vals = kv.at(&t0).read(&mut b, |b| pv_zero_c(b, pa));
            b.wait_lds(0);

            let sw = b.let_(Op::Permlane16Swap { a: Opnd::Val(lsum), b: Opnd::Val(lsum) });
            let s0 = slice_f32(&mut b, sw, 0);
            let s1 = slice_f32(&mut b, sw, 1);
            let lh = b.add_f32(s0, s1);
            let rl = b.rcp_f32(lh);
            let invh = b.mul_f32(rl, ksf);
            let inv_r = rows_share(&mut b, invh);
            let inv_p: Vec<ValueId> = (0..4).map(|q| b.frag_cat(&[Opnd::Val(inv_r[2 * q]), Opnd::Val(inv_r[2 * q + 1])])).collect();
            let tro = b.bind_i32((ev(bidx) * 16 + ev(trc)) * 1024 + (ev(db) + (((ev(lane) >> 3) & 1) << 3)) * 2);
            let trp = b.let_(Op::PtrAdd { base: Opnd::Val(pr), byte_off: Opnd::Val(tro) });
            let trv: Vec<ValueId> = (0..ntw)
                .map(|nt| {
                    let parts: Vec<Opnd> = (0..4u8)
                        .map(|q| {
                            let o2 = b.frag_slice(Opnd::Val(o_vals[nt]), 2 * q, 2);
                            let y2 = b.pk_mul_f32(o2, inv_p[q as usize]);
                            let f0 = slice_f32(&mut b, y2, 0);
                            let f1 = slice_f32(&mut b, y2, 1);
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
            let lg = b.log2_f32(lh);
            let s2 = b.add_f32(m_page, lg);
            let ln2 = b.c_f32(std::f32::consts::LN_2);
            let lse = b.mul_f32(s2, ln2);
            let lo = b.bind_i32((ev(bidx) * 16 + ev(m)) * 4);
            let pl = b.let_(Op::PtrAdd { base: Opnd::Val(plse), byte_off: Opnd::Val(lo) });
            b.store_global(pl, 0, lse, MemTy::B32, false);
        }
        2 => {
            b.wait_tensor(0);
            b.barrier();
            let kv = kv_sh.as_ref().unwrap();
            let mo_buf = mo.as_ref().unwrap();
            let hn = ntw / 2;
            let wsz: i32 = (hn as i32) * 1024 + 256;
            let wr = b.bind_i32(ev(w) * wsz + ev(lane) * 32 + mo_buf.base as i32);
            let wml = b.bind_i32(ev(w) * wsz + (hn as i32) * 1024 + ev(lane) * 4 + mo_buf.base as i32);
            let pw = b.bind_i32(ev(w) ^ 2);
            let rd = b.bind_i32(ev(pw) * wsz + ev(lane) * 32 + mo_buf.base as i32);
            let rml = b.bind_i32(ev(pw) * wsz + (hn as i32) * 1024 + ev(lane) * 4 + mo_buf.base as i32);

            let st = b.declare_vars(&[(DType::F32, Opnd::Val(neg)), (DType::F32, Opnd::Val(zf))]);
            let (vm, vl) = (st[0], st[1]);
            let z8 = b.frag_cat(&[Opnd::I32(0); 8]);
            // Declared undef on entry (zero entry `v_mov`s): initialized on both arms (`if has_g` from `o_vals`, `else` from `z8`)
            let own_ov = b.declare_vars_undef(&vec![WmmaKind::Fp8_16x16x64.acc_ty(); hn]);
            let z4 = b.frag_cat(&[Opnd::I32(0); 4]);

            let has_g = b.cmp(CmpPred::Lt, CmpTy::I32, grp, npages);
            let is0 = b.cmp(CmpPred::Eq, CmpTy::I32, grp, Opnd::I32(0));
            b.begin_if(has_g);
            let svals = kv.at(&t0).read(&mut b, |b| s_compute(b));
            let (pa, m_page, lsum) = soft_single(&mut b, &svals, grp);
            let o_vals = kv.at(&t0).read(&mut b, |b| pv_zero_c(b, pa));
            b.set_var(vm, Opnd::Val(m_page));
            b.set_var(vl, Opnd::Val(lsum));
            b.wait_lds(0);
            b.barrier();

            b.begin_if(Opnd::Val(is0));
            for k in 0..hn {
                b.set_var(own_ov[k], Opnd::Val(o_vals[k]));
            }
            mo_buf.at(&t0).write(&mut b, |b| {
                for k in 0..hn {
                    let part_nt = hn + k;
                    let lo = b.frag_slice(Opnd::Val(o_vals[part_nt]), 0, 4);
                    let hi = b.frag_slice(Opnd::Val(o_vals[part_nt]), 4, 4);
                    let a0 = b.bind_i32(ev(wr) + 1024 * k as i32);
                    b.store_lds(a0, lo, MemTy::B128, false);
                    let a1 = b.bind_i32(ev(wr) + (1024 * k as i32 + 16));
                    b.store_lds(a1, hi, MemTy::B128, false);
                }
                b.store_lds(wml, Opnd::Val(m_page), MemTy::B32, false);
                let a = b.bind_i32(ev(wml) + 128);
                b.store_lds(a, Opnd::Val(lsum), MemTy::B32, false);
            });
            b.else_();
            for k in 0..hn {
                b.set_var(own_ov[k], Opnd::Val(o_vals[hn + k]));
            }
            mo_buf.at(&t0).write(&mut b, |b| {
                for k in 0..hn {
                    let part_nt = k;
                    let lo = b.frag_slice(Opnd::Val(o_vals[part_nt]), 0, 4);
                    let hi = b.frag_slice(Opnd::Val(o_vals[part_nt]), 4, 4);
                    let a0 = b.bind_i32(ev(wr) + 1024 * k as i32);
                    b.store_lds(a0, lo, MemTy::B128, false);
                    let a1 = b.bind_i32(ev(wr) + (1024 * k as i32 + 16));
                    b.store_lds(a1, hi, MemTy::B128, false);
                }
                b.store_lds(wml, Opnd::Val(m_page), MemTy::B32, false);
                let a = b.bind_i32(ev(wml) + 128);
                b.store_lds(a, Opnd::Val(lsum), MemTy::B32, false);
            });
            b.end_if();
            b.else_();
            for k in 0..hn {
                b.set_var(own_ov[k], Opnd::Val(z8));
            }
            b.wait_lds(0);
            b.barrier();
            mo_buf.at(&t0).write(&mut b, |b| {
                for k in 0..hn {
                    let a0 = b.bind_i32(ev(wr) + 1024 * k as i32);
                    b.store_lds(a0, Opnd::Val(z4), MemTy::B128, false);
                    let a1 = b.bind_i32(ev(wr) + (1024 * k as i32 + 16));
                    b.store_lds(a1, Opnd::Val(z4), MemTy::B128, false);
                }
                b.store_lds(wml, Opnd::Val(neg), MemTy::B32, false);
                let a = b.bind_i32(ev(wml) + 128);
                b.store_lds(a, Opnd::Val(zf), MemTy::B32, false);
            });
            b.end_if();
            b.wait_lds(0);
            b.barrier();

            let (mp, lp, op): (ValueId, ValueId, Vec<ValueId>) = mo_buf.at(&t0).read(&mut b, |b| {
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
            let s_o = { let d = b.sub_f32(Opnd::Var(vm), mm); b.exp2_f32(d) };
            let s_p = { let d = b.sub_f32(mp, mm); b.exp2_f32(d) };
            let lsum = { let lo_ = b.mul_f32(Opnd::Var(vl), s_o); let lp_ = b.mul_f32(lp, s_p); b.add_f32(lo_, lp_) };
            let sw = b.let_(Op::Permlane16Swap { a: Opnd::Val(lsum), b: Opnd::Val(lsum) });
            let s0 = slice_f32(&mut b, sw, 0);
            let s1 = slice_f32(&mut b, sw, 1);
            let lh = b.add_f32(s0, s1);
            let rl = b.rcp_f32(lh);
            let invh = b.mul_f32(rl, ksf);
            let fo = b.mul_f32(s_o, invh);
            let fp = b.mul_f32(s_p, invh);
            let fo_r = rows_share(&mut b, fo);
            let fp_r = rows_share(&mut b, fp);
            let fo_p: Vec<ValueId> = (0..4).map(|q| b.frag_cat(&[Opnd::Val(fo_r[2 * q]), Opnd::Val(fo_r[2 * q + 1])])).collect();
            let fp_p: Vec<ValueId> = (0..4).map(|q| b.frag_cat(&[Opnd::Val(fp_r[2 * q]), Opnd::Val(fp_r[2 * q + 1])])).collect();

            let colbase = b.bind_i32(ev(db) + ev(grp) * (16 * hn as i32));
            let tro = b.bind_i32((ev(bidx) * 16 + ev(trc)) * 1024 + (ev(colbase) + (((ev(lane) >> 3) & 1) << 3)) * 2);
            let trp = b.let_(Op::PtrAdd { base: Opnd::Val(pr), byte_off: Opnd::Val(tro) });
            let trv: Vec<ValueId> = (0..hn)
                .map(|k| {
                    let parts: Vec<Opnd> = (0..4u8)
                        .map(|q| {
                            let o2 = b.frag_slice(Opnd::Var(own_ov[k]), 2 * q, 2);
                            let p2 = b.frag_slice(Opnd::Val(op[k]), 2 * q, 2);
                            let t_ = b.pk_mul_f32(o2, fo_p[q as usize]);
                            let acc = b.pk_fma_f32(p2, fp_p[q as usize], t_);
                            let f0 = slice_f32(&mut b, acc, 0);
                            let f1 = slice_f32(&mut b, acc, 1);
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
                (0..hn).map(|k| { let a = b.bind_i32(ev(trra) + 512 * k as i32); b.load_lds_tr16_b128(a) }).collect()
            });
            for (k, o) in outs.iter().enumerate() {
                b.store_global(trp, 32 * k as u32, *o, MemTy::B128, false);
            }
            let lg = b.log2_f32(lh);
            let s2 = b.add_f32(mm, lg);
            let ln2 = b.c_f32(std::f32::consts::LN_2);
            let lse = b.mul_f32(s2, ln2);
            let lo = b.bind_i32((ev(bidx) * 16 + ev(m)) * 4);
            let pl = b.let_(Op::PtrAdd { base: Opnd::Val(plse), byte_off: Opnd::Val(lo) });
            b.store_global(pl, 0, lse, MemTy::B32, false);
        }
        _ => {
            let mine = kw0.as_ref().unwrap().mine(w);
            let mo_buf = mo.as_ref().unwrap();
            let wbase = b.bind_i32(ev(w) * wstride + ev(lane) * 32 + mo_buf.base as i32);
            let wml = b.bind_i32(ev(w) * wstride + ev(w) * 8192 + ev(lane) * 4 + mo_buf.base as i32);

            let st = b.declare_vars(&[(DType::F32, Opnd::Val(neg)), (DType::F32, Opnd::Val(zf))]);
            let (vm, vl) = (st[0], st[1]);
            let z8 = b.frag_cat(&[Opnd::I32(0); 8]);
            // Only keep this wave's 8 finalized tiles in undef vars (zero entry `v_mov`s; initialized on both arms)
            let own_ov = b.declare_vars_undef(&vec![WmmaKind::Fp8_16x16x64.acc_ty(); 8]);
            let z4 = b.frag_cat(&[Opnd::I32(0); 4]);

            b.wait_tensor(0);
            let has_w = b.cmp(CmpPred::Lt, CmpTy::I32, w, npages);
            b.begin_if(has_w);
            let svals = mine.read_back(&mut b, gen0, |b| s_compute(b));
            let (pa, m_page, lsum) = soft_single(&mut b, &svals, w);
            let o_vals = mine.read_back(&mut b, gen0, |b| pv_zero_c(b, pa));
            b.set_var(vm, Opnd::Val(m_page));
            b.set_var(vl, Opnd::Val(lsum));
            b.wait_lds(0);
            b.barrier();

            let w0 = b.cmp(CmpPred::Eq, CmpTy::I32, w, Opnd::I32(0));
            let w1 = b.cmp(CmpPred::Eq, CmpTy::I32, w, Opnd::I32(1));
            let w2 = b.cmp(CmpPred::Eq, CmpTy::I32, w, Opnd::I32(2));
            b.begin_if(Opnd::Val(w0));
            for k in 0..8usize { b.set_var(own_ov[k], Opnd::Val(o_vals[k])); }
            b.else_();
            b.begin_if(Opnd::Val(w1));
            for k in 0..8usize { b.set_var(own_ov[k], Opnd::Val(o_vals[8 + k])); }
            b.else_();
            b.begin_if(Opnd::Val(w2));
            for k in 0..8usize { b.set_var(own_ov[k], Opnd::Val(o_vals[16 + k])); }
            b.else_();
            for k in 0..8usize { b.set_var(own_ov[k], Opnd::Val(o_vals[24 + k])); }
            b.end_if();
            b.end_if();
            b.end_if();
            for q_idx in 0..4i32 {
                let not_q = b.cmp(CmpPred::Ne, CmpTy::I32, w, Opnd::I32(q_idx));
                b.begin_if(Opnd::Val(not_q));
                mo_buf.at(&t0).write(&mut b, |b| {
                    for k in 0..8usize {
                        let nt = 8 * q_idx as usize + k;
                        let lo = b.frag_slice(Opnd::Val(o_vals[nt]), 0, 4);
                        let hi = b.frag_slice(Opnd::Val(o_vals[nt]), 4, 4);
                        let a0 = b.bind_i32(ev(wbase) + 1024 * nt as i32);
                        b.store_lds(a0, lo, MemTy::B128, false);
                        let a1 = b.bind_i32(ev(wbase) + (1024 * nt as i32 + 16));
                        b.store_lds(a1, hi, MemTy::B128, false);
                    }
                });
                b.end_if();
            }
            mo_buf.at(&t0).write(&mut b, |b| {
                b.store_lds(wml, Opnd::Val(m_page), MemTy::B32, false);
                let a = b.bind_i32(ev(wml) + 128);
                b.store_lds(a, Opnd::Val(lsum), MemTy::B32, false);
            });
            b.else_();
            for k in 0..8usize {
                b.set_var(own_ov[k], Opnd::Val(z8));
            }
            b.wait_lds(0);
            b.barrier();
            for q_idx in 0..4i32 {
                let skip = b.cmp(CmpPred::Ne, CmpTy::I32, w, Opnd::I32(q_idx));
                b.begin_if(Opnd::Val(skip));
                mo_buf.at(&t0).write(&mut b, |b| {
                    for k in 0..8usize {
                        let nt = 8 * q_idx as usize + k;
                        let a0 = b.bind_i32(ev(wbase) + 1024 * nt as i32);
                        b.store_lds(a0, Opnd::Val(z4), MemTy::B128, false);
                        let a1 = b.bind_i32(ev(wbase) + (1024 * nt as i32 + 16));
                        b.store_lds(a1, Opnd::Val(z4), MemTy::B128, false);
                    }
                });
                b.end_if();
            }
            mo_buf.at(&t0).write(&mut b, |b| {
                b.store_lds(wml, Opnd::Val(neg), MemTy::B32, false);
                let a = b.bind_i32(ev(wml) + 128);
                b.store_lds(a, Opnd::Val(zf), MemTy::B32, false);
            });
            b.end_if();
            b.wait_lds(0);
            b.barrier();

            let mut mps = Vec::new();
            let mut lps = Vec::new();
            let mut ops: Vec<Vec<ValueId>> = Vec::new();
            for x in 1..4i32 {
                let pw = b.bind_i32(ev(w) ^ x);
                let rml = b.bind_i32(ev(pw) * wstride + ev(pw) * 8192 + ev(lane) * 4 + mo_buf.base as i32);
                let rd = b.bind_i32(ev(pw) * wstride + ev(w) * 8192 + ev(lane) * 32 + mo_buf.base as i32);
                let (mp, lp, op) = mo_buf.at(&t0).read(&mut b, |b| {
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
            let s0 = slice_f32(&mut b, sw, 0);
            let s1 = slice_f32(&mut b, sw, 1);
            let lh = b.add_f32(s0, s1);
            let rl = b.rcp_f32(lh);
            let invh = b.mul_f32(rl, ksf);
            let pairs = |b: &mut FnBuilder, r: &[ValueId]| -> Vec<ValueId> { (0..4).map(|q| b.frag_cat(&[Opnd::Val(r[2 * q]), Opnd::Val(r[2 * q + 1])])).collect() };
            let fo = b.mul_f32(so, invh);
            let fo_r = rows_share(&mut b, fo);
            let fo_p = pairs(&mut b, &fo_r);
            let fp_p: Vec<Vec<ValueId>> = (0..3).map(|i| { let f = b.mul_f32(sp[i], invh); let r = rows_share(&mut b, f); pairs(&mut b, &r) }).collect();

            let col0 = b.bind_i32(ev(w) * 128);
            let tro = b.bind_i32((ev(bidx) * 16 + ev(trc)) * 1024 + (ev(col0) + (((ev(lane) >> 3) & 1) << 3)) * 2);
            let trp = b.let_(Op::PtrAdd { base: Opnd::Val(pr), byte_off: Opnd::Val(tro) });
            let trv: Vec<ValueId> = (0..8usize)
                .map(|k| {
                    let parts: Vec<Opnd> = (0..4u8)
                        .map(|qq| {
                            let o2 = b.frag_slice(Opnd::Var(own_ov[k]), 2 * qq, 2);
                            let mut acc = b.pk_mul_f32(o2, fo_p[qq as usize]);
                            for i in 0..3 {
                                let p2 = b.frag_slice(Opnd::Val(ops[i][k]), 2 * qq, 2);
                                acc = b.pk_fma_f32(p2, fp_p[i][qq as usize], acc);
                            }
                            let f0 = slice_f32(&mut b, acc, 0);
                            let f1 = slice_f32(&mut b, acc, 1);
                            Opnd::Val(b.cvt_pk_bf16_f32(f0, f1))
                        })
                        .collect();
                    b.frag_cat(&parts)
                })
                .collect();
            // `TR16` overlays `MO`: wait for all waves to finish reading `MO` before reusing `[0, 16384)` for `TR16`
            b.wait_lds(0);
            b.barrier();
            trw.write(&mut b, trgen, |b| {
                for (k, &f) in trv.iter().enumerate() {
                    let a = b.bind_i32(ev(trwa) + 512 * k as i32);
                    b.store_lds(a, f, MemTy::B128, false);
                }
            });
            b.wait_lds(0);
            let outs: Vec<ValueId> = trw.read_back(&mut b, trgen, |b| {
                (0..8usize).map(|k| { let a = b.bind_i32(ev(trra) + 512 * k as i32); b.load_lds_tr16_b128(a) }).collect()
            });
            for (k, o) in outs.iter().enumerate() {
                b.store_global(trp, 32 * k as u32, *o, MemTy::B128, false);
            }
            let lg = b.log2_f32(lh);
            let s2 = b.add_f32(mm, lg);
            let ln2 = b.c_f32(std::f32::consts::LN_2);
            let lse = b.mul_f32(s2, ln2);
            let lo = b.bind_i32((ev(bidx) * 16 + ev(m)) * 4);
            let pl = b.let_(Op::PtrAdd { base: Opnd::Val(plse), byte_off: Opnd::Val(lo) });
            b.store_global(pl, 0, lse, MemTy::B32, false);
        }
    }
    b.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mla_dispatch_table() {
        assert_eq!(choose_mla_qh16(0, 64), None);
        assert_eq!(choose_mla_qh16(4, 0), None);
        assert_eq!(choose_mla_qh16(1, 1), Some(MLA_P1));
        assert_eq!(choose_mla_qh16(32, 64), Some(MLA_P1));
        assert_eq!(choose_mla_qh16(4, 65), Some(MLA_P2));
        assert_eq!(choose_mla_qh16(32, 128), Some(MLA_P2));
        assert_eq!(choose_mla_qh16(4, 129), Some(MLA_P4));
        assert_eq!(choose_mla_qh16(4, 192), Some(MLA_P4));
        assert_eq!(choose_mla_qh16(32, 256), Some(MLA_P4));
        assert_eq!(choose_mla_qh16(4, 320), Some(MLA_WS2));
        assert_eq!(choose_mla_qh16(4, 384), Some(MLA_WS2));
        assert_eq!(choose_mla_qh16(4, 385), Some(MLA_WS));
        assert_eq!(choose_mla_qh16(128, 8192), Some(MLA_WS));
    }
}
