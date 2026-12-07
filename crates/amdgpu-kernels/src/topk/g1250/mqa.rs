//! `#11` the gfx1250 paged MQA logits kernels `paged_mqa_logits_g1250_{fp8,mxfp4}_h<H>_d128[_s|_rowgrp]` (H in 16, 32, 64), instantiated from `amdgpu_stage::g1250_indexer`
//! (docs/g1250-indexer.md): the weighted multi-head scores of a DSA indexer over a paged index-key cache,
//!
//! `out[t, k] = sum_{h < H} head_w[t, h] * relu(dot(q[t, h, 0..128], K[page_table[t, k / 64], k % 64, 0..128]) * scale)`  for `k < ctx_lens[t]`,
//!
//! page size 64 keys, D = 128. FP8: `q` FP8 `[T, H, 128]`, `k_cache` FP8 `[P, 64, 128]`, per-key f32 scales `k_scale [P, 64]` (the dot product is multiplied by `k_scale[key] * scale`); MXFP4: `q` FP4
//! `[T, H, 64]` + E8M0 `q_scale [T, H, 4]`, `k_cache` FP4 `[P, 64, 64]` + E8M0 `k_scale [P, 64, 4]` (block-scaled `ScaleF4F4_16x16x128`, the dot product is exact in the blocks; `* scale` after it).
//!
//! Regimes: base (Medium) one CTA per query token streaming its K pages through a 2-slot TDM ring; `_s` (Small `T = 1 .. 4`) `grid.y` context chunks of `chunk_pages` pages per token writing disjoint
//! column tiles `[k0, k0 + 64 chunk_pages)` (a single token fills many WGPs); `_rowgrp` (Large / prefill) 16 consecutive query rows per CTA sharing every K page load (host contract: the 16 rows share the
//! page table row of the first one, each row has its own `ctx_lens` entry; the per-row tensors q / q_scale / head_w / ctx_lens / out are allocated for a whole number of 16-row groups and the
//! padding rows (>= T) have `ctx_lens = 0`: they write nothing).
//!
//! ABI (kernarg byte offsets), FP8: q @0, k_cache @8, k_scale @16 (f32 `[P * 64]`), head_w @24 (f32 `[T, H]`), page_table @32 (i32 `[T, max_pages]`), ctx_lens @40 (i32 `[T]`), out @48 (f32 `[T, stride]`),
//! then the i32 `t`, `max_pages`, `stride` (output elements per row, >= the largest context), the f32 `scale`, the i32 `chunk_pages` (`_s`; other forms ignore it). MXFP4: q @0, q_scale @8, k_cache @16, k_scale
//! @24 (u8 `[P * 64 * 4]`), head_w @32, page_table @40, ctx_lens @48, out @56, then the same scalars.

use amdgpu_dsl::{CmpPred, CmpTy, CompileProfile, DType, Ext, FnBuilder, Function, Op, Opnd, TensorTile, ValueId};
use amdgpu_stage::g1250_indexer::*;
use amdgpu_tile::shared::Layout;
use amdgpu_tile::{ev, LdsPlan};

/// `paged_mqa_logits_g1250_{fp8,mxfp4}_h<H>_d128[_s|_rowgrp]`.
pub fn by_name(name: &str) -> Option<Function> {
    if let Some(c) = pre_spec_of(name) {
        return Some(build_pre(name, c));
    }
    spec_of(name).map(|c| build(name, c))
}

/// `paged_mqa_logits_g1250_fp8_preshuf_h<H>_d128[_s]` (H in 16, 32, 64): the preshuffled-cache kernel (see [`build_pre`]).
pub fn pre_spec_of(name: &str) -> Option<MqaPreCfg> {
    let rest = name.strip_prefix("paged_mqa_logits_g1250_fp8_preshuf_h")?;
    let (h, tail) = rest.split_once("_d128")?;
    let h: u32 = h.parse().ok()?;
    let split = match tail {
        "" => false,
        "_s" => true,
        _ => return None,
    };
    [16, 32, 64].contains(&h).then_some(MqaPreCfg { h, split })
}

pub fn spec_of(name: &str) -> Option<MqaCfg> {
    let rest = name.strip_prefix("paged_mqa_logits_g1250_")?;
    let (fp4, rest) = if let Some(r) = rest.strip_prefix("fp8_h") {
        (false, r)
    } else if let Some(r) = rest.strip_prefix("mxfp4_h") {
        (true, r)
    } else {
        return None;
    };
    let (h, tail) = rest.split_once("_d128")?;
    let h: u32 = h.parse().ok()?;
    let regime = match tail {
        "" => MqaRegime::Medium,
        "_s" => MqaRegime::Small,
        "_rowgrp" => MqaRegime::RowGrp,
        _ => return None,
    };
    [16, 32, 64].contains(&h).then_some(MqaCfg { fp4, h, regime })
}

/// The kernarg offsets of a configuration.
struct Abi {
    ptrs: Vec<(&'static str, u32)>,
    t: u32,
    mp: u32,
    stride: u32,
    scale: u32,
    chunk: u32,
}

impl Abi {
    fn of(cfg: &MqaCfg) -> Abi {
        let names: &[&'static str] = if cfg.fp4 {
            &["q", "q_scale", "k_cache", "k_scale", "head_w", "page_table", "ctx_lens", "out"]
        } else {
            &["q", "k_cache", "k_scale", "head_w", "page_table", "ctx_lens", "out"]
        };
        let ptrs: Vec<(&'static str, u32)> = names.iter().enumerate().map(|(i, n)| (*n, 8 * i as u32)).collect();
        let base = 8 * names.len() as u32;
        Abi { ptrs, t: base, mp: base + 4, stride: base + 8, scale: base + 12, chunk: base + 16 }
    }
    fn p(&self, n: &str) -> u32 {
        self.ptrs.iter().find(|x| x.0 == n).unwrap_or_else(|| panic!("no pointer {n}")).1
    }
}

pub fn build(name: &str, cfg: MqaCfg) -> Function {
    let abi = Abi::of(&cfg);
    let h = cfg.h as i64;
    let rb = cfg.row_bytes() as i64;
    let mut fb = FnBuilder::new(name, MQA_THREADS);
    fb.compile_profile(CompileProfile::Gemm);
    let b = &mut fb;
    for (n, o) in &abi.ptrs {
        b.arg(n, DType::Ptr, *o, 8);
    }
    b.arg("t", DType::I32, abi.t, 4);
    b.arg("max_pages", DType::I32, abi.mp, 4);
    b.arg("stride", DType::I32, abi.stride, 4);
    b.arg("scale", DType::F32, abi.scale, 4);
    b.arg("chunk_pages", DType::I32, abi.chunk, 4);
    // ---- bounds: T rows, MP table pitch, S output pitch, P cache pages ----
    let (tt, mp, ss, pp) = (Ext::sym("T"), Ext::sym("MP"), Ext::sym("S"), Ext::sym("P"));
    b.sym_range("T", 1, 1 << 20);
    b.sym_range("MP", 1, MQA_MAX_PAGES);
    b.sym_range("S", 64, 1 << 20);
    // (a page is `64 rb` bytes: the page byte offsets stay inside i32)
    b.sym_range("P", 1, (i32::MAX as i64) / (64 * rb));
    b.ka_is(abi.t, tt.clone());
    b.ka_is(abi.mp, mp.clone());
    b.ka_is(abi.stride, ss.clone());
    match cfg.regime {
        MqaRegime::RowGrp => b.grid_is(0, tt.clone().ceil_div(MQA_ROWGRP as i64)),
        _ => b.grid_is(0, tt.clone()),
    }
    if cfg.regime == MqaRegime::Small {
        b.sym_range("NC", 1, 1024);
        b.grid_is(1, Ext::sym("NC"));
        b.sym_range("CP", 1, MQA_MAX_PAGES);
        b.ka_is(abi.chunk, Ext::sym("CP"));
    }
    // the per-row tensors: T rows (RowGrp: padded to a whole number of 16-row groups, `16 grid.x` rows; the padding rows have `ctx = 0`)
    let rows = if cfg.regime == MqaRegime::RowGrp { Ext::grid_x() * Ext::c(MQA_ROWGRP as i64) } else { tt.clone() };
    b.arg_tensor("q", rows.clone() * Ext::c(h * rb));
    if cfg.fp4 {
        b.arg_tensor("q_scale", rows.clone() * Ext::c(h * 4));
    }
    b.arg_tensor("k_cache", pp.clone() * Ext::c(64 * rb));
    b.arg_tensor("k_scale", pp.clone() * Ext::c(64 * 4));
    b.arg_tensor("head_w", rows.clone() * Ext::c(h * 4));
    b.arg_tensor("page_table", tt.clone() * mp.clone() * Ext::c(4));
    b.arg_tensor("ctx_lens", rows.clone() * Ext::c(4));
    b.arg_tensor("out", rows * ss * Ext::c(4));
    // ---- LDS: the 2-slot K page ring ----
    let mut lds = LdsPlan::new();
    let kv = lds.ring("KV", cfg.slot_bytes(), 2, Layout::Linear);
    lds.commit(b);
    // ---- glue ----
    let kp = |b: &mut FnBuilder, n: &str| b.let_(Op::KernargPtr { offset: abi.p(n) });
    let (pq, pk, pks, phw, ptab, pctx, pout) = (kp(b, "q"), kp(b, "k_cache"), kp(b, "k_scale"), kp(b, "head_w"), kp(b, "page_table"), kp(b, "ctx_lens"), kp(b, "out"));
    let pqs = cfg.fp4.then(|| kp(b, "q_scale"));
    let t_v = b.let_(Op::KernargI32 { offset: abi.t });
    let mp_v = b.let_(Op::KernargI32 { offset: abi.mp });
    let stride_v = b.let_(Op::KernargI32 { offset: abi.stride });
    let scale = b.let_(Op::KernargF32 { offset: abi.scale });
    let stride4 = b.bind_i32(ev(stride_v) << 2);
    let stride4 = b.read_first_lane(stride4);
    let tid = b.let_(Op::WorkitemId);
    let bx = b.let_(Op::WorkgroupIdX);
    let lane = b.let_(Op::AndI32(Opnd::Val(tid), Opnd::I32(31)));
    let wv = b.let_(Op::LshrI32(Opnd::Val(tid), Opnd::I32(5)));
    let w = b.read_first_lane(wv);
    let m = b.let_(Op::AndI32(Opnd::Val(lane), Opnd::I32(15)));
    let g = b.let_(Op::LshrI32(Opnd::Val(lane), Opnd::I32(4)));
    // (the CTA's first row; `min(.., T - 1)` is a no-op of a launch of ceil(T / 16) CTAs and proves the page table row)
    let t0 = if cfg.regime == MqaRegime::RowGrp {
        let r0 = b.bind_i32(ev(bx) * MQA_ROWGRP as i32);
        let tm1 = b.bind_i32(ev(t_v) - 1);
        b.let_(Op::MinI32(Opnd::Val(r0), Opnd::Val(tm1)))
    } else {
        bx
    };
    // the contexts of the CTA's rows (uniform; a row past T has 0)
    let ctx_of = |b: &mut FnBuilder, row: ValueId| -> ValueId {
        let tm1 = b.bind_i32(ev(t_v) - 1);
        let rc = b.let_(Op::MinI32(Opnd::Val(row), Opnd::Val(tm1)));
        let off = b.bind_i32(ev(rc) << 2);
        let p = b.ptr_add(pctx, off);
        let v = b.load_global(p, 0, amdgpu_dsl::MemTy::B32);
        let u = b.read_first_lane(v);
        let c = b.bitcast_i32(u);
        let c = b.bin(amdgpu_dsl::BinOp::MaxI32, c, 0i32);
        let inr = b.cmp(CmpPred::Lt, CmpTy::I32, row, t_v);
        let z = b.c_i32(0);
        b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(inr), a: Opnd::Val(c), b: Opnd::Val(z) })
    };
    let mut ctx: Vec<ValueId> = Vec::new();
    for r in 0..cfg.rows() as i32 {
        let row = if r == 0 { t0 } else { b.bind_i32(ev(t0) + r) };
        ctx.push(ctx_of(b, row));
    }
    let mut ctx_max = ctx[0];
    for &c in &ctx[1..] {
        ctx_max = b.bin(amdgpu_dsl::BinOp::MaxI32, ctx_max, c);
    }
    // the pages of the sequence group, the CTA's chunk of them
    let np0 = b.bind_i32((ev(ctx_max) + 63) >> 6);
    let np1 = b.bind_i32(ev(np0).max(1));
    // (host contract: the context of a row fits its page table row: ceil(ctx / 64) <= max_pages <= 4096; enforced by the clamp)
    let np = b.let_(Op::MinI32(Opnd::Val(np1), Opnd::Val(mp_v)));
    let page_last = b.bind_i32(ev(np) - 1);
    let (pg0, nkv, chunk_ok) = if cfg.regime == MqaRegime::Small {
        let by = b.let_(Op::WorkgroupIdY);
        let cp = b.let_(Op::KernargI32 { offset: abi.chunk });
        let pg0 = b.bind_i32(ev(by) * ev(cp));
        let ok = b.cmp(CmpPred::Lt, CmpTy::I32, pg0, np);
        let rest = b.bind_i32(ev(np) - ev(pg0));
        let n0 = b.let_(Op::MinI32(Opnd::Val(cp), Opnd::Val(rest)));
        let n1 = b.bind_i32(ev(n0).max(1));
        (pg0, n1, Some(ok))
    } else {
        (b.c_i32(0), np, None)
    };
    let g1 = {
        let tile = TensorTile { data_size: 1, tensor_dim: [Opnd::I32(rb as i32), Opnd::I32(16)], stride0: Opnd::I32(rb as i32), tile: [rb as u16, 16], pad: Some(cfg.pad()), wg_mask: 0 };
        b.tensor_desc_2d(&tile, Opnd::Val(pk), Opnd::I32(0), Opnd::I32(0)).1
    };
    let gl = MqaGlue { cfg, pq, pqs, pk, pks, phw, ptab, pout, t_v, t0, mp: mp_v, stride4, scale, w, g, m, lane, pg0, nkv, page_last, chunk_ok, ctx, g1 };
    // ---- stages ----
    if cfg.regime == MqaRegime::RowGrp {
        mqa_main_stage(b, &gl, &kv, None).emit(b);
    } else {
        // the row's Q data in registers, its output row descriptor (the row's 64-bit base: `out + t * stride * 4`)
        let (qi, q) = mqa_q_stage(b, &gl);
        qi.emit(b);
        let base = b.ptr_mad(pout, t0, stride4);
        let rout = b.buffer_desc_dyn(base, stride4);
        mqa_main_stage(b, &gl, &kv, Some((&q, rout))).emit(b);
    }
    fb.finish()
}

/// `paged_mqa_logits_g1250_fp8_preshuf_h<H>_d128[_s]`: the paged FP8 MQA logits over the vendor's PACKED PRESHUFFLED index-key cache (docs/g1250-indexer.md 2.1.1):
///
/// `out[t, k] = sum_{h < H} head_w[t, h] * relu(dot(q[t, h, 0..128], K[page_table[t, k / 64], k % 64, 0..128]) * k_scale[page, k % 64] * scale)`  for `k < ctx_lens[t]`.
///
/// ABI (kernarg byte offsets): q @0 (FP8 `[T, H, 128]`), kv @8 (the packed preshuffled pages, bytes `[P, 8448]`: 64 x 128 data bytes shuffled in 16-key groups, then 64 f32 scales), head_w @16 (f32 `[T, H]`),
/// page_table @24 (i32 `[T, max_pages]`), ctx_lens @32 (i32 `[T]`), out @40 (f32 `[T, stride]`), then the i32 `t` @48, `max_pages` @52, `stride` @56, the f32 `scale` @60 and the i32 `chunk_pages` @64
/// (`_s`; ignored by the base form, whose CTA walks every page).
pub fn build_pre(name: &str, cfg: MqaPreCfg) -> Function {
    let h = cfg.h as i64;
    let mut fb = FnBuilder::new(name, MQA_PRE_THREADS);
    fb.compile_profile(CompileProfile::Gemm);
    let b = &mut fb;
    for (n, o) in [("q", 0u32), ("kv", 8), ("head_w", 16), ("page_table", 24), ("ctx_lens", 32), ("out", 40)] {
        b.arg(n, DType::Ptr, o, 8);
    }
    b.arg("t", DType::I32, 48, 4);
    b.arg("max_pages", DType::I32, 52, 4);
    b.arg("stride", DType::I32, 56, 4);
    b.arg("scale", DType::F32, 60, 4);
    b.arg("chunk_pages", DType::I32, 64, 4);
    let (tt, mp, ss, pp) = (Ext::sym("T"), Ext::sym("MP"), Ext::sym("S"), Ext::sym("P"));
    b.sym_range("T", 1, 1 << 20);
    b.sym_range("MP", 1, MQA_MAX_PAGES);
    b.sym_range("S", 64, 1 << 20);
    b.sym_range("P", 1, (i32::MAX as i64) / MQA_PRE_PAGE_BYTES as i64);
    b.ka_is(48, tt.clone());
    b.ka_is(52, mp.clone());
    b.ka_is(56, ss.clone());
    b.grid_is(0, tt.clone());
    if cfg.split {
        b.sym_range("NC", 1, 1024);
        b.grid_is(1, Ext::sym("NC"));
        b.sym_range("CP", 1, MQA_MAX_PAGES);
        b.ka_is(64, Ext::sym("CP"));
    }
    b.arg_tensor("q", tt.clone() * Ext::c(h * 128));
    b.arg_tensor("kv", pp.clone() * Ext::c(MQA_PRE_PAGE_BYTES as i64));
    b.arg_tensor("head_w", tt.clone() * Ext::c(h * 4));
    b.arg_tensor("page_table", tt.clone() * mp.clone() * Ext::c(4));
    b.arg_tensor("ctx_lens", tt.clone() * Ext::c(4));
    b.arg_tensor("out", tt.clone() * ss * Ext::c(4));
    let kp = |b: &mut FnBuilder, n: &str, o: u32| {
        let _ = n;
        b.let_(Op::KernargPtr { offset: o })
    };
    let (pq, pkv, phw, ptab, pctx, pout) = (kp(b, "q", 0), kp(b, "kv", 8), kp(b, "head_w", 16), kp(b, "page_table", 24), kp(b, "ctx_lens", 32), kp(b, "out", 40));
    let t_v = b.let_(Op::KernargI32 { offset: 48 });
    let mp_v = b.let_(Op::KernargI32 { offset: 52 });
    let stride_v = b.let_(Op::KernargI32 { offset: 56 });
    let scale = b.let_(Op::KernargF32 { offset: 60 });
    let stride4 = b.bind_i32(ev(stride_v) << 2);
    let stride4 = b.read_first_lane(stride4);
    let tid = b.let_(Op::WorkitemId);
    let t0 = b.let_(Op::WorkgroupIdX);
    let lane = b.let_(Op::AndI32(Opnd::Val(tid), Opnd::I32(31)));
    let wv = b.let_(Op::LshrI32(Opnd::Val(tid), Opnd::I32(5)));
    let w = b.read_first_lane(wv);
    let m = b.let_(Op::AndI32(Opnd::Val(lane), Opnd::I32(15)));
    let g = b.let_(Op::LshrI32(Opnd::Val(lane), Opnd::I32(4)));
    // the row's context (uniform: a scalar load of `ctx_lens[t]`)
    let ctx = {
        let off = b.bind_i32(ev(t0) << 2);
        let p = b.ptr_add(pctx, off);
        let v = b.load_global(p, 0, amdgpu_dsl::MemTy::B32);
        let u = b.read_first_lane(v);
        let c = b.bitcast_i32(u);
        b.bin(amdgpu_dsl::BinOp::MaxI32, c, 0i32)
    };
    let np0 = b.bind_i32((ev(ctx) + 63) >> 6);
    let np1 = b.bind_i32(ev(np0).max(1));
    // (host contract: the context fits its page table row: ceil(ctx / 64) <= max_pages; enforced by the clamp)
    let np = b.let_(Op::MinI32(Opnd::Val(np1), Opnd::Val(mp_v)));
    let page_last = b.bind_i32(ev(np) - 1);
    let (pg0, nkv, chunk_ok) = if cfg.split {
        let by = b.let_(Op::WorkgroupIdY);
        let cp = b.let_(Op::KernargI32 { offset: 64 });
        let pg0 = b.bind_i32(ev(by) * ev(cp));
        let ok = b.cmp(CmpPred::Lt, CmpTy::I32, pg0, np);
        let rest = b.bind_i32(ev(np) - ev(pg0));
        let n0 = b.let_(Op::MinI32(Opnd::Val(cp), Opnd::Val(rest)));
        let n1 = b.bind_i32(ev(n0).max(1));
        (pg0, n1, Some(ok))
    } else {
        (b.c_i32(0), np, None)
    };
    let gl = MqaPreGlue { cfg, pq, pkv, phw, ptab, pout, t0, mp: mp_v, stride4, scale, w, g, m, pg0, nkv, page_last, chunk_ok, ctx };
    let (qi, q) = mqa_pre_q_stage(b, &gl);
    qi.emit(b);
    let base = b.ptr_mad(pout, t0, stride4);
    let rout = b.buffer_desc_dyn(base, stride4);
    mqa_pre_main_stage(b, &gl, &q, rout).emit(b);
    let mut f = fb.finish();
    f.kd.push(("preload_max".into(), 30));
    f
}
