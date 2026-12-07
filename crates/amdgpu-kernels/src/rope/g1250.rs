//! The gfx1250 fused QK-norm + RoPE + paged KV cache quantization kernels (#20), instantiated from the stage library `amdgpu_stage::g1250_rows`
//! (docs/g1250-rows.md): per `(token, head)` row of `D = D_nope + D_rope` elements (`D_rope = 64`, the rotary part last): the RMSNorm of the whole head
//! row (`gamma [D]`), the NeoX / GPT-J rotation of the rotary part by the `cos_sin [P][64]` row of `positions[t]`, and either the contiguous bf16 output
//! or the 64-bit-addressed paged cache store (bf16, static FP8 `k_scale`, or MXFP4 + E8M0 scales).
//!
//! Names: `qknorm_rope_kvcache_g1250_{neox,gptj}_{bf16,fp8,mxfp4}_h<H>_dn<DN>_dr<DR>` (the cache forms) and `qknorm_rope_g1250_{neox,gptj}_bf16_h<H>_dn<DN>_dr<DR>`
//! (the contiguous output). `DR = 64`, `DN` in {0, 64, 128, 512} (`D` = 64, 128, 192, 576: the indexer / GQA head, the MLA nope + rope head, the
//! 512 + 64 latent), `H` in 1 ..= 256.
//!
//! One wave32 per head row (8 heads of a token per CTA, grid `(ceil(H / 8), T)`): lane `l` holds the chunk `l + 32 i` of step `i` (a head row of 192
//! elements runs 24 lanes), the norm is a wave all-reduce, the NeoX partner of a rotary lane is the lane `l ^ 4`.
//!
//! ABI (kernarg byte offsets): contiguous: x @0 (`[T, H, D]` bf16), out @8, positions @16 (i32 `[T]`), cos_sin @24 (bf16 `[P, 64]`), gamma @32 (bf16 `[D]`),
//! T @40 (i32), P @44 (i32), eps @48 (f32). Cache: x @0, key_cache @8 (`[S][H][row]`), positions @16, cos_sin @24, gamma @32, slot_mapping @40 (i32
//! `[T]`, a negative entry = no write), [key_scale @48 (E8M0 `[S][H][D / 32]`, MXFP4 only)], then T, P, eps, S (i32 slots), [k_scale (f32, FP8 only)] at
//! the next free 4-byte offsets (8-aligned pointers first). The slot indices are bounded by the host (validate: every entry `< S`).

use amdgpu_dsl::{CachePolicy, DType, Ext, FnBuilder, Function, Op, Opnd};
use amdgpu_stage::g1250_rows::*;
use amdgpu_stage::stage::compose;
use amdgpu_tile::mx::{MxDtype, ScaleLayout};
use amdgpu_tile::ev;

/// The cache format of the kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cache {
    /// no cache: the contiguous bf16 output `out [T, H, D]`
    None,
    Bf16,
    Fp8,
    Mxfp4,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Spec {
    pub style: RopeStyle,
    pub cache: Cache,
    pub h: u32,
    pub dn: u32,
    pub dr: u32,
    /// head groups (of 8 heads) per wave, `_r<R>` (1, 2, 4, 8): the CTA covers `8 R` heads of its token, every wave `R` head rows (one `pos` / `slot` / RoPE-table load per wave
    /// instead of per row, `R` times fewer CTAs for the same bytes: the wave / CTA launch rate bounds the small head rows)
    pub r: u32,
}

pub fn by_name(name: &str) -> Option<Function> {
    spec_of(name).map(|s| build(name, s))
}

pub fn spec_of(name: &str) -> Option<Spec> {
    let (rest, kv) = if let Some(r) = name.strip_prefix("qknorm_rope_kvcache_g1250_") {
        (r, true)
    } else if let Some(r) = name.strip_prefix("qknorm_rope_g1250_") {
        (r, false)
    } else {
        return None;
    };
    let (style, rest) = if let Some(r) = rest.strip_prefix("neox_") {
        (RopeStyle::Neox, r)
    } else if let Some(r) = rest.strip_prefix("gptj_") {
        (RopeStyle::Gptj, r)
    } else {
        return None;
    };
    let (cache, rest) = if let Some(r) = rest.strip_prefix("bf16_h") {
        (if kv { Cache::Bf16 } else { Cache::None }, r)
    } else if let Some(r) = rest.strip_prefix("fp8_h") {
        (Cache::Fp8, r)
    } else if let Some(r) = rest.strip_prefix("mxfp4_h") {
        (Cache::Mxfp4, r)
    } else {
        return None;
    };
    if !kv && cache != Cache::None {
        return None;
    }
    let (h, rest) = rest.split_once("_dn")?;
    let (dn, dr) = rest.split_once("_dr")?;
    let (dr, r) = match dr.split_once("_r") {
        Some((d, r)) => (d, r.parse::<u32>().ok()?),
        None => (dr, 1),
    };
    let (h, dn, dr): (u32, u32, u32) = (h.parse().ok()?, dn.parse().ok()?, dr.parse().ok()?);
    ((1..=256).contains(&h) && dr == 64 && [0, 64, 128, 512].contains(&dn) && [1, 2, 4, 8].contains(&r)).then_some(Spec { style, cache, h, dn, dr, r })
}

/// A kernarg scalar / pointer table.
struct Args {
    ptrs: Vec<(&'static str, u32)>,
    scal: Vec<(&'static str, u32)>,
}

impl Args {
    fn p(&self, n: &str) -> u32 {
        self.ptrs.iter().find(|x| x.0 == n).unwrap_or_else(|| panic!("no pointer {n}")).1
    }
    fn s(&self, n: &str) -> u32 {
        self.scal.iter().find(|x| x.0 == n).unwrap_or_else(|| panic!("no scalar {n}")).1
    }
}

fn declare(b: &mut FnBuilder, s: &Spec) -> Args {
    let mut ptrs: Vec<&'static str> = vec!["x", if s.cache == Cache::None { "out" } else { "key_cache" }, "pos", "cos_sin", "gamma"];
    if s.cache != Cache::None {
        ptrs.push("slot_mapping");
    }
    if s.cache == Cache::Mxfp4 {
        ptrs.push("key_scale");
    }
    let mut a = Args { ptrs: Vec::new(), scal: Vec::new() };
    for (i, p) in ptrs.iter().enumerate() {
        b.arg(p, DType::Ptr, 8 * i as u32, 8);
        a.ptrs.push((p, 8 * i as u32));
    }
    let mut off = 8 * ptrs.len() as u32;
    let mut scal: Vec<(&'static str, DType)> = vec![("t", DType::I32), ("p", DType::I32), ("eps", DType::F32)];
    if s.cache != Cache::None {
        scal.push(("s", DType::I32));
    }
    if s.cache == Cache::Fp8 {
        scal.push(("k_scale", DType::F32));
    }
    for (n, t) in scal {
        b.arg(n, t, off, 4);
        a.scal.push((n, off));
        off += 4;
    }
    a
}

pub fn build(name: &str, s: Spec) -> Function {
    let d = s.dn + s.dr;
    let cfg = RopeCfg::new(s.style, s.dn, s.dr);
    let geom = RowGeom::head(d);
    let mut fb = FnBuilder::new(name, ROW_THREADS);
    let b = &mut fb;
    let a = declare(b, &s);
    let (h, di) = (s.h as i64, d as i64);
    // T tokens: grid y (<= 65535), T * H * 2 D bytes of x inside i32
    let tmax = ((i32::MAX as i64) / (2 * h * di)).min(65535);
    b.ka_range(a.s("t"), 1, tmax);
    b.sym_range("P", 1, (i32::MAX as i64) / 128);
    b.ka_is(a.s("p"), Ext::sym("P"));
    b.grid_is(0, Ext::c((h + (8 * s.r as i64) - 1) / (8 * s.r as i64)));
    b.grid_is(1, Ext::ka(a.s("t")));
    b.arg_tensor("x", Ext::ka(a.s("t")) * Ext::c(2 * h * di));
    b.arg_tensor("pos", Ext::ka(a.s("t")) * Ext::c(4));
    b.arg_tensor("cos_sin", Ext::sym("P") * Ext::c(128));
    b.arg_tensor("gamma", Ext::c(2 * di));
    let row_bytes = match s.cache {
        Cache::None | Cache::Bf16 => 2 * h * di,
        Cache::Fp8 => h * di,
        Cache::Mxfp4 => h * di / 2,
    };
    match s.cache {
        Cache::None => b.arg_tensor("out", Ext::ka(a.s("t")) * Ext::c(2 * h * di)),
        _ => {
            b.arg_tensor("slot_mapping", Ext::ka(a.s("t")) * Ext::c(4));
            // the pool holds S = S1 + 1 slots (S1 >= 0 keeps the symbolic lower bound of the extent provable against a one-slot descriptor)
            let max_slots = ((i32::MAX as i64) / row_bytes).min(1 << 24);
            b.sym_range("S1", 0, max_slots - 1);
            b.ka_is(a.s("s"), Ext::sym("S1") + Ext::c(1));
            b.arg_tensor("key_cache", (Ext::sym("S1") + Ext::c(1)) * Ext::c(row_bytes));
            if s.cache == Cache::Mxfp4 {
                b.arg_tensor("key_scale", (Ext::sym("S1") + Ext::c(1)) * Ext::c(h * di / 32));
            }
        }
    }
    // the scalar glue
    let ptr = |b: &mut FnBuilder, n: &str| b.let_(Op::KernargPtr { offset: a.p(n) });
    let (p_x, p_pos, p_cs, p_g) = (ptr(b, "x"), ptr(b, "pos"), ptr(b, "cos_sin"), ptr(b, "gamma"));
    let t_v = b.let_(Op::KernargI32 { offset: a.s("t") });
    let p_v = b.let_(Op::KernargI32 { offset: a.s("p") });
    let eps = b.let_(Op::KernargF32 { offset: a.s("eps") });
    let m_rows = b.bind_i32(ev(t_v) * s.h as i32);
    let m_rows = b.read_first_lane(m_rows);
    let cx0 = RowCtx::head_mode(b, geom, s.h, m_rows);
    let cxs: Vec<RowCtx> = (0..s.r).map(|r| if s.r == 1 { cx0 } else { cx0.head_group(b, s.h, s.r, r) }).collect();
    // descriptors
    let r_x = {
        let v = b.bind_i32(ev(m_rows) * (2 * di) as i32);
        let v = b.read_first_lane(v);
        b.buffer_desc_dyn(p_x, v)
    };
    let r_cs = {
        let v = b.bind_i32(ev(p_v) * 128);
        let v = b.read_first_lane(v);
        b.buffer_desc_dyn(p_cs, v)
    };
    let r_g = b.buffer_desc(p_g, (2 * di) as u32);
    let cache = if s.cache != Cache::None { Some(ptr(b, "key_cache")) } else { None };
    // (all kernel glue is built before the stages: the builder pools constants, a value first created inside a stage unit that the weave places
    // later must not be reused by code emitted ahead of it)
    let r_o = (s.cache == Cache::None).then(|| {
        let v = b.bind_i32(ev(m_rows) * (2 * di) as i32);
        let v = b.read_first_lane(v);
        let p_o = ptr(b, "out");
        b.buffer_desc_dyn(p_o, v)
    });
    let inv_k = (s.cache == Cache::Fp8).then(|| {
        let ks = b.let_(Op::KernargF32 { offset: a.s("k_scale") });
        b.rcp_f32(ks)
    });
    let scale_cache = (s.cache == Cache::Mxfp4).then(|| ptr(b, "key_scale"));
    // stages: the gamma row once, every head group's loads first (independent: the loads of the later groups overlap the earlier groups' math), then the reductions, then one woven
    // phase per group
    let (ld, gamma) = row_load_bf16_stage(b, &cx0, "gamma", RowSrc::Buffer { rsrc: r_g }, 0, 0, CachePolicy::NONE);
    ld.emit(b);
    let mut xs = Vec::new();
    for (r, cx) in cxs.iter().enumerate() {
        let (ld, x) = row_load_bf16_stage(b, cx, &format!("x{r}"), RowSrc::Buffer { rsrc: r_x }, 2 * h * di / s.h as i64, 0, CachePolicy::NT);
        ld.emit(b);
        xs.push(x);
    }
    // (the position / slot loads AFTER the row loads are issued: the `readfirstlane` of a loaded value waits for it and must not hold the row loads back)
    // this token's position (wave-uniform: the token is the grid y)
    // (wave-uniform loads: SCALAR loads, `s_load_b32` through the scalar cache, no VGPR round trip + readfirstlane)
    let voff = b.bind_i32(ev(cx0.token) << 2);
    let pos = {
        let pp = b.let_(Op::PtrAdd { base: Opnd::Val(p_pos), byte_off: Opnd::Val(voff) });
        let pu = b.let_(Op::LoadScalar { base: Opnd::Val(pp), byte_off: 0 });
        b.bitcast_i32(pu)
    };
    // the slot (cache forms): the host-bounded index; a negative / out-of-range slot and a head past H write nothing
    let kvs: Vec<KvSlot> = if s.cache != Cache::None {
        let p_sl = ptr(b, "slot_mapping");
        let s_v = b.let_(Op::KernargI32 { offset: a.s("s") });
        let slot = {
            let sp = b.let_(Op::PtrAdd { base: Opnd::Val(p_sl), byte_off: Opnd::Val(voff) });
            let su = b.let_(Op::LoadScalar { base: Opnd::Val(sp), byte_off: 0 });
            b.bitcast_i32(su)
        };
        let in_range = b.bind_i32(ev(slot).ge(0).select_i32(1, 0) & ev(slot).lt(ev(s_v)).select_i32(1, 0));
        // the pool index, clamped into [0, S - 1] (a padding / invalid token uses slot 0: its descriptor is empty, nothing is written)
        let s_m1 = b.bind_i32(ev(s_v) - 1);
        let lo = b.let_(Op::Bin(amdgpu_dsl::BinOp::MaxI32, Opnd::Val(slot), Opnd::I32(0)));
        let slot_c = b.let_(Op::MinI32(Opnd::Val(lo), Opnd::Val(s_m1)));
        cxs.iter()
            .map(|cx| {
                let head_ok = b.bind_i32(match cx.row_ok {
                    Some(_) => ev(cx.head).lt(s.h as i32).select_i32(1, 0),
                    None => ev(in_range),
                });
                let ok = b.bind_cond((ev(in_range) & ev(head_ok)).eq(1));
                KvSlot { slot: slot_c, ok, heads: s.h }
            })
            .collect()
    } else {
        Vec::new()
    };
    let mut invs = Vec::new();
    for (r, cx) in cxs.iter().enumerate() {
        let (red, inv) = rms_sumsq_stage(b, cx, &xs[r], eps, 1.0 / d as f32, None, &format!("{r}"));
        red.emit(b);
        invs.push(inv);
    }
    for (r, cx) in cxs.iter().enumerate() {
        let (mut insts, z, rope_step) = qknorm_rope_stage_tag(b, cx, &xs[r], &gamma, &invs[r], cfg, r_cs, pos, &format!("{r}"));
        let steps = geom.steps();
        // (prefix, first step, count) of every composed instance: the scale has one unit per step, the rotation one (its rotary step)
        let mut spec: Vec<(usize, usize, usize)> = vec![(0, 0, steps), (0, rope_step, 1)];
        match s.cache {
            Cache::None => {
                let st = row_store_bf16_stage(b, cx, &z, (r_o.unwrap(), 2 * di), CachePolicy::NT, false);
                spec.push(step_spec(&st, steps));
                insts.push(st);
            }
            Cache::Bf16 => {
                let st = paged_kv_store_stage(b, cx, &z, KvFmt::Bf16, cache.unwrap(), kvs[r], false);
                spec.push((1, 0, steps));
                insts.push(st);
            }
            Cache::Fp8 => {
                let st = paged_kv_store_stage(b, cx, &z, KvFmt::Fp8 { inv_scale: inv_k.unwrap() }, cache.unwrap(), kvs[r], false);
                spec.push((1, 0, steps));
                insts.push(st);
            }
            Cache::Mxfp4 => {
                let mcfg = MxCfg::new(MxDtype::Fp4E2m1, ScaleLayout::Natural);
                let (q, mx) = mx_quant_stage(b, cx, &MxIn::F32(z.clone()), mcfg, false);
                spec.push(step_spec(&q, steps));
                insts.push(q);
                let st = paged_kv_store_stage(b, cx, &z, KvFmt::Mxfp4 { mx: &mx, scale_cache: scale_cache.unwrap() }, cache.unwrap(), kvs[r], false);
                spec.push((1, 0, steps));
                insts.push(st);
            }
        }
        let (w, _) = compose(&format!("qknorm_rope{r}"), insts);
        w.hoist_consts().order(step_order(&spec)).emit(b);
    }
    let mut f = fb.finish();
    // (the cache forms' kernarg segment is 17 dwords with `k_scale`: preload all of it)
    f.kd.push(("preload_max".into(), 30));
    f
}
