//! The gfx1250 MLA decode / prefill / compress / reduce kernel families (docs/g1250-mla-v4.md), instantiated from the stage library `amdgpu_stage::attention::mla_v4`.
//!
//! Names:
//! * `mla_decode_g1250_qh<H>[_kvsplit]`                          dense absorbed decode, `H` in 8, 16, 32, 64, 128 (`_kvsplit`: grid z = splits, f32 partials)
//! * `mla_decode_sparse_g1250_qh<H>[_2src][_kvsplit]`            sparse (top-k gather) decode, `H` in 16, 32, 64 (`_2src`: + the sliding-window pool)
//! * `mla_prefill_g1250_{a8w8,bf16}_hd192_v128[_causal][_sparse]`  non-absorbed prefill (Q, K 192 = 128 nope + 64 rope, V 128): O bf16 + LSE f32
//! * `fused_compress_kv_g1250_r<R>_d512_{bf16,fp8}`              the hierarchical compressed KV: mean of R latent rows -> RMSNorm -> bf16 / MXFP8 (`R` in 2, 4)
//! * `mla_reduce_g1250_d512[_s<S>]`                              the split combine (`S` in 2, 4, 8, 16, 32 compile-time, else the runtime split count)

use crate::rows::g1250::{abi, declare_out, desc_rows, desc_vec, emit_tail, finish, glue, lds_for, load_src, mmax_for, out_dst, row_grid, rows_ext, tail_stages, Out, Spec, Body};
use amdgpu_dsl::{CachePolicy, Ext, FnBuilder, Function};
use amdgpu_stage::g1250_rows::*;
use amdgpu_stage::stage::StageInst;
use amdgpu_tile::mx::MxDtype;
use amdgpu_stage::attention::mla_v4::fast::{build_decode_fast, build_prefill_fast, FastDecodeCfg, FastPrefillCfg};
use amdgpu_stage::attention::mla_v4::v41::{build_v41, V41Cfg};
use amdgpu_stage::attention::mla_v4::{build_decode, build_prefill, build_reduce_cfg, DecodeCfg, KvSrc, PrefillCfg};

/// The kernel `name` (None: not a name of this family).
pub fn by_name(name: &str) -> Option<Function> {
    if let Some(c) = v41_cfg(name) {
        return Some(build_v41(name, c));
    }
    if let Some(c) = decode_cfg(name) {
        return Some(build_decode(name, c));
    }
    if let Some(c) = fast_decode_cfg(name) {
        return Some(build_decode_fast(name, c));
    }
    if let Some(c) = fast_prefill_cfg(name) {
        return Some(build_prefill_fast(name, c));
    }
    if let Some(c) = prefill_cfg(name) {
        return Some(build_prefill(name, c));
    }
    if let Some((r, fp8)) = compress_cfg(name) {
        return Some(build_compress(name, r, fp8));
    }
    reduce_cfg(name).map(|(s, ahead, nt)| {
        let mut f = build_reduce_cfg(name, s, ahead, nt);
        f.sched_opts = Some("reorder".into());
        f
    })
}

/// `mla_prefill_g1250_{a8w8,bf16}_hd192_v128[_causal][_sparse]`.
pub fn prefill_cfg(name: &str) -> Option<PrefillCfg> {
    let t = name.strip_prefix("mla_prefill_g1250_")?;
    let (t, fp8) = if let Some(r) = t.strip_prefix("a8w8_") { (r, true) } else { (t.strip_prefix("bf16_")?, false) };
    let t = t.strip_prefix("hd192_v128")?;
    let (t, sparse) = match t.strip_suffix("_sparse") {
        Some(r) => (r, true),
        None => (t, false),
    };
    let (t, causal) = match t.strip_suffix("_causal") {
        Some(r) => (r, true),
        None => (t, false),
    };
    t.is_empty().then_some(PrefillCfg { fp8, causal, sparse })
}

/// `fused_compress_kv_g1250_r<R>_d512_{bf16,fp8}`: (R, fp8).
pub fn compress_cfg(name: &str) -> Option<(u32, bool)> {
    let t = name.strip_prefix("fused_compress_kv_g1250_r")?;
    let (r, t) = t.split_once("_d512_")?;
    let r: u32 = r.parse().ok()?;
    let fp8 = match t {
        "bf16" => false,
        "fp8" => true,
        _ => return None,
    };
    [2, 4].contains(&r).then_some((r, fp8))
}

/// The hierarchical compressed KV kernel (#9): output row `t'` = RMSNorm(mean of the input rows `R t' .. R t' + R - 1`) * gamma over the 512-wide latent, as bf16 or
/// MXFP8 (E8M0 scales per 32). One wave32 per output row, 8 rows per CTA, the stages of the row library (`amdgpu_stage::g1250_rows`): `R` row loads (the input is
/// read as `[M, R * 512]`, the `j`-th load at column `512 j`), `map.mean_pool`, `reduce.row_sumsq_w`, `map.rms_scale`, then the bf16 store or `quant.mx_block32` +
/// `move.mx_store`. ABI: x @0 (`[R M, 512]` bf16), gamma @8, out @16 (bf16 `[M, 512]`) or q @16 + scale @24 (FP8 `[M, 512]`, E8M0 `[M, 16]`), M @24 / @32 (i32 output
/// rows), eps @28 / @36 (f32).
pub fn build_compress(name: &str, r: u32, fp8: bool) -> Function {
    let n = 512u32;
    let out = if fp8 { Out::Mx(MxDtype::Fp8E4m3) } else { Out::Bf16 };
    let geom = RowGeom::row(n, 1);
    let mut fb = FnBuilder::new(name, ROW_THREADS);
    let b = &mut fb;
    let ptrs: &[&'static str] = if fp8 { &["x", "gamma", "q", "scale"] } else { &["x", "gamma", "out"] };
    let a = abi(b, ptrs, false, true, false);
    let xrow = (r * 2 * n) as i64;
    row_grid(b, &a, mmax_for(xrow), geom.rows_per_cta(), false);
    b.arg_tensor("x", rows_ext(a.m_off, xrow));
    b.arg_tensor("gamma", Ext::c(2 * n as i64));
    let (po, ps) = if fp8 { ("q", "scale") } else { ("out", "") };
    declare_out(b, &a, out, false, n, po, ps);
    let g = glue(b, &a);
    let cx = RowCtx::row_mode(b, geom, g.m);
    let r_x = desc_rows(b, g.p("x"), g.m, xrow);
    let dst = out_dst(b, &g, out, false, n, po, ps);
    let r_g = desc_vec(b, g.p("gamma"), 2 * n as i64);
    let mut xs = Vec::new();
    for j in 0..r {
        let (ld, x) = row_load_bf16_stage(b, &cx, &format!("x{j}"), RowSrc::Buffer { rsrc: r_x }, xrow, (j * 2 * n) as i64, CachePolicy::NONE);
        ld.emit(b);
        xs.push(x);
    }
    let (pool, mean) = amdgpu_stage::attention::mla_v4::mean_pool_stage(b, &cx, &xs);
    pool.emit(b);
    let (ld, gamma) = row_load_bf16_stage(b, &cx, "gamma", RowSrc::Buffer { rsrc: r_g }, 0, 0, CachePolicy::NONE);
    ld.emit(b);
    let (red, inv) = rms_sumsq_stage(b, &cx, &mean, g.eps.unwrap(), 1.0 / n as f32, None, "");
    red.emit(b);
    let (sc, y) = rms_scale_stage(b, &cx, &mean, &gamma, &inv, false, "");
    let mut insts: Vec<StageInst<'static>> = vec![sc];
    tail_stages(b, &cx, y, out, false, &dst, CachePolicy::NONE, &mut insts);
    emit_tail(b, "compress", insts, &[geom.steps()]);
    let spec = Spec { body: Body::Norm { add: false }, out, n, w: 1, nt: false, preshuf: false, tile: 0, snt: false, r: 1, lb: false, pk: false, one: false };
    let _ = (load_src, lds_for);
    finish(fb, &spec)
}

/// `mla_reduce_g1250_d512` (None: runtime splits) / `_s<S>`: the outer Option is the name match.
pub fn reduce_splits(name: &str) -> Option<Option<u32>> {
    let r = name.strip_prefix("mla_reduce_g1250_d512")?;
    if r.is_empty() {
        return Some(None);
    }
    let s: u32 = r.strip_prefix("_s")?.parse().ok()?;
    [2, 4, 8, 16, 32].contains(&s).then_some(Some(s))
}

/// `mla_reduce_g1250_d512_s<S>[_a<N>][_cached]` (experiment forms of the compile-time-split reduce: `_a<N>` the look-ahead depth in splits, `_cached` ordinary
/// (L2-allocating) partial loads instead of the default non-temporal ones): (splits, look-ahead, nt) of any reduce name.
pub fn reduce_cfg(name: &str) -> Option<(Option<u32>, usize, bool)> {
    if let Some(s) = reduce_splits(name) {
        return Some((s, 8, true));
    }
    let (t, nt) = match name.strip_suffix("_cached") {
        Some(t) => (t, false),
        None => (name, true),
    };
    let (t, ahead) = match t.rsplit_once("_a") {
        Some((h, n)) if !n.is_empty() && n.chars().all(|c| c.is_ascii_digit()) => (h, n.parse::<usize>().ok().filter(|n| (1..=32).contains(n))?),
        _ => (t, 8),
    };
    if t == name {
        return None;
    }
    let s = reduce_splits(t)??;
    Some((Some(s), ahead, nt))
}

/// The decode configuration a name denotes.
pub fn decode_cfg(name: &str) -> Option<DecodeCfg> {
    let (rest, split) = match name.strip_suffix("_kvsplit") {
        Some(r) => (r, true),
        None => (name, false),
    };
    if let Some(h) = rest.strip_prefix("mla_decode_g1250_qh") {
        let qh: u32 = h.parse().ok()?;
        return [8, 16, 32, 64, 128].contains(&qh).then(|| DecodeCfg::new(qh, KvSrc::Dense, split));
    }
    if let Some(h) = rest.strip_prefix("mla_decode_sparse_g1250_qh") {
        let (h, two_src) = match h.strip_suffix("_2src") {
            Some(h) => (h, true),
            None => (h, false),
        };
        let qh: u32 = h.parse().ok()?;
        return [16, 32, 64].contains(&qh).then(|| DecodeCfg::new(qh, KvSrc::Sparse { two_src }, split));
    }
    None
}

/// The fast decode configuration a name denotes: `mla_decode_g1250_qh<H>_ih[_p2][_r<N>][_xb][_kvsplit]` (experiment suffixes: `_r<N>` an `N`-slot KV ring, `_xb` `sched_xdl_nostall`);
/// `mla_decode_g1250_qh<H>_ih[_p2][_kvsplit]` (`H` in 16, 32, 64, 128; `_p2` two pages per window, `H` <= 64; `mla_decode_g1250_qh128_ih_hg[_kvsplit]`: two 64-head CTAs, grid x = 2) and
/// `mla_decode_sparse_g1250_qh<H>_ih[_2src][_kvsplit]` (`H` in 32, 64, 128): independent 16-head waves, permlane softmax, `Fp8_16x16x128` (docs/g1250-mla-v4.md section 9).
pub fn fast_decode_cfg(name: &str) -> Option<FastDecodeCfg> {
    let (rest, cluster) = match name.strip_suffix("_c") {
        Some(r) => (r, true),
        None => (name, false),
    };
    let (rest, fused) = match rest.strip_suffix("_kvsplitf") {
        Some(r) if !cluster => (r, true),
        Some(_) => return None,
        None => (rest, false),
    };
    let (rest, split) = match rest.strip_suffix("_kvsplit") {
        Some(r) if !cluster && !fused => (r, true),
        Some(_) => return None,
        None => (rest, false),
    };
    if let Some(h) = rest.strip_prefix("mla_decode_g1250_qh") {
        let (h, xb) = match h.strip_suffix("_xb") {
            Some(h) => (h, true),
            None => (h, false),
        };
        let (h, shuf) = match h.strip_suffix("_shuf") {
            Some(h) => (h, true),
            None => (h, false),
        };
        let (h, slots) = match h.rsplit_once("_r") {
            Some((h, n)) if !n.is_empty() && n.chars().all(|c| c.is_ascii_digit()) => (h, n.parse::<u8>().ok().filter(|n| (2..=8).contains(n))?),
            _ => (h, 0u8),
        };
        let (h, p2_a) = match h.strip_suffix("_p2") {
            Some(h) => (h, true),
            None => (h, false),
        };
        let (h, shuf2) = match h.strip_suffix("_shuf") {
            Some(h) => (h, true),
            None => (h, false),
        };
        let (h, p2_b) = match h.strip_suffix("_p2") {
            Some(h) => (h, true),
            None => (h, false),
        };
        let pages = if p2_a || p2_b { 2u8 } else { 1u8 };
        let shuf = shuf || shuf2;
        let (h, hg) = match h.strip_suffix("_hg") {
            Some(h) => (h, true),
            None => (h, false),
        };
        if (cluster || fused) && hg {
            return None;
        }
        let (qh, m32x4): (u32, bool) = if let Some(h) = h.strip_suffix("_m32x4") {
            (h.parse().ok()?, true)
        } else {
            (h.strip_suffix("_ih")?.parse().ok()?, false)
        };
        let ok = [16, 32, 64, 128].contains(&qh)
            && (pages == 1 || qh <= 64 || (m32x4 && shuf))
            && (!hg || (qh == 128 && pages == 1))
            && (!m32x4 || (qh == 128 && !hg));
        return ok.then(|| {
            let mut c = FastDecodeCfg::new(qh, KvSrc::Dense, split, pages);
            if hg {
                c = c.with_hg();
            }
            if m32x4 {
                c = c.with_m32x4();
            }
            if shuf {
                c = c.with_shuf();
            }
            if slots != 0 {
                c = c.with_slots(slots);
            }
            if xb {
                c = c.with_xb();
            }
            if cluster {
                c = c.with_cluster();
            }
            if fused {
                c = c.with_fused();
            }
            c
        });
    }
    if let Some(h) = rest.strip_prefix("mla_decode_sparse_g1250_qh") {
        let (h, two_src) = match h.strip_suffix("_2src") {
            Some(h) => (h, true),
            None => (h, false),
        };
        if let Some(h) = h.strip_suffix("_ih_tdm") {
            let qh: u32 = h.parse().ok()?;
            return [16, 32, 64, 128].contains(&qh).then(|| {
                let mut c = FastDecodeCfg::new_sparse_tdm(qh, two_src, split);
                if cluster {
                    c = c.with_cluster();
                }
                if fused {
                    c = c.with_fused();
                }
                c
            });
        }
        let qh: u32 = h.strip_suffix("_ih")?.parse().ok()?;
        return [32, 64, 128].contains(&qh).then(|| {
            let mut c = FastDecodeCfg::new(qh, KvSrc::Sparse { two_src }, split, 1);
            if cluster {
                c = c.with_cluster();
            }
            if fused {
                c = c.with_fused();
            }
            c
        });
    }
    None
}

/// The MLA v4.1 sparse prefill/decode configuration a name denotes:
/// `mla_v41_g1250_qh64_{a8w4,a8w8}[_r<2|3|4>][_nolazy][_p8][_xb][_fast][_c|_kvsplit|_kvsplitf]`.
pub fn v41_cfg(name: &str) -> Option<V41Cfg> {
    let t = name.strip_prefix("mla_v41_g1250_qh64_")?;
    let (t, cluster) = match t.strip_suffix("_c") {
        Some(r) => (r, true),
        None => (t, false),
    };
    let (t, fused) = match t.strip_suffix("_kvsplitf") {
        Some(r) if !cluster => (r, true),
        Some(_) => return None,
        None => (t, false),
    };
    let (t, kvsplit) = match t.strip_suffix("_kvsplit") {
        Some(r) if !cluster && !fused => (r, true),
        Some(_) => return None,
        None => (t, false),
    };
    let (t, fast) = match t.strip_suffix("_fast") {
        Some(r) => (r, true),
        None => (t, false),
    };
    let (t, xb) = match t.strip_suffix("_xb") {
        Some(r) => (r, true),
        None => (t, false),
    };
    let (t, p14) = match t.strip_suffix("_p8") {
        Some(r) => (r, false),
        None => (t, true),
    };
    let (t, lazy) = match t.strip_suffix("_nolazy") {
        Some(r) => (r, false),
        None => (t, true),
    };
    let (t, slots_opt) = match t.rsplit_once("_r") {
        Some((h, n)) if n.len() == 1 && matches!(n.as_bytes()[0], b'2'..=b'4') => (h, Some(n.as_bytes()[0] - b'0')),
        _ => (t, None),
    };
    let a8w4 = match t {
        "a8w4" => true,
        "a8w8" => false,
        _ => return None,
    };
    let slots = slots_opt.unwrap_or(4);
    Some(V41Cfg { a8w4, cluster, kvsplit, fused, slots, p14, lazy, xb, fast })
}

/// The fast prefill configuration a name denotes: `mla_prefill_g1250_{a8w8,bf16}_{bm64,bm128,m32x4,m32x8}[_causal][_sparse]`.
pub fn fast_prefill_cfg(name: &str) -> Option<FastPrefillCfg> {
    let t = name.strip_prefix("mla_prefill_g1250_")?;
    let (t, fp8) = if let Some(r) = t.strip_prefix("a8w8_") { (r, true) } else { (t.strip_prefix("bf16_")?, false) };
    let (t, qt, nw) = if let Some(r) = t.strip_prefix("bm64") {
        (r, 1u8, 4u8)
    } else if let Some(r) = t.strip_prefix("bm128") {
        (r, 1u8, 8u8)
    } else if let Some(r) = t.strip_prefix("m32x4") {
        (r, 2u8, 4u8)
    } else if let Some(r) = t.strip_prefix("m64x4") {
        (r, 4u8, 4u8)
    } else {
        (t.strip_prefix("m32x8")?, 2u8, 8u8)
    };
    let (t, causal) = match t.strip_prefix("_causal") {
        Some(r) => (r, true),
        None => (t, false),
    };
    let (t, sparse) = match t.strip_prefix("_sparse") {
        Some(r) => (r, true),
        None => (t, false),
    };
    t.is_empty().then_some(FastPrefillCfg { fp8, causal, sparse, qt, nw })
}
