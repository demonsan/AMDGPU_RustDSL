//! The gfx1250 DSA indexer kernels (docs/g1250-indexer.md), instantiated from the composable stage library `amdgpu_stage::g1250_indexer` (and the row stages of `amdgpu_stage::g1250_rows`):
//!
//! * `#12` `topk_per_row_g1250_{decode,prefill,plain}_f32_k<K>[_fast]` (K in 1 ..= 2048): the per-row top-K of `topk::perrow` (same kernarg ABI, same output) on wave32: 1024 threads = 32 waves per
//!   row, the 256-bin radix select with `DescScan::scan_find_w32`. The base form is the exact 4-pass 8-bit select (Medium / Large `ctx` up to 2^26; rows of more than 8192 columns run it as an exact LDS candidate compaction behind a lane-private histogram, docs/g1250-indexer.md 2.2.1); `_fast` is the 2-pass select on the top 16 bits
//!   of the key (a bf16-quantized key, Small `ctx <= 4096`: values equal in their top 16 bits tie and the tie is broken lowest-slot-first). A row of `L <= K` columns is copied whole.
//! * `argmax_bf16_g1250_v<V>` (V % 8 == 0, 8 ..= 131072): greedy `argmax` of a bf16 vocabulary row: the lowest index of the maximum (a NaN never wins; an all-NaN row gives 0). ABI logits @0
//!   (bf16 [B][V]), out @8 (i32 [B]), B @16 (i32). A block reduction = the wave32 DPP all-reduce + one LDS slot per wave (32 dwords) + a barrier.
//! * `#13` `rotate_quant_g1250_{mxfp8,mxfp4}_h<H>_d128[_rms][_invrope][_s|_nt]` (H in 1, 16, 32, 64): the indexer's rotate + MX quantization of `[T, H, 128]` bf16 rows: [per-head RMSNorm
//!   `_rms`] -> [inverse NeoX RoPE of the rotary half (the last 64 dims) `_invrope`] -> the orthonormal 32-point Walsh-Hadamard rotation of every MX block -> MX 1x32 quantization (E8M0 scales
//!   `[T * H, 4]`, natural layout) -> stores. Regimes: base = one head per wave32 (grid `(ceil(H / 8), T)`, 16 lanes active); `_s` = two heads per wave (rows of 256 elements, 8 rows per CTA: Small
//!   `T`, H in 16 / 32 / 64); `_nt` = the base with the non-temporal streaming hints (Large `T`).
//!   ABI: x @0 (bf16 `[T, H, 128]`), q @8 (FP8 `[T * H, 128]` / FP4 `[T * H, 64]`), scale @16 (E8M0 `[T * H, 4]`), then [gamma @24 (bf16 `[128]`, `_rms`)] [pos @.. (i32 `[T]`) and cos_sin @.. (bf16
//!   `[P, 64]`, `_invrope`)], then the i32 `t`, [`p` (`_invrope`)], [f32 `eps` (`_rms`)] at the next free offsets.
//! * `#11` `paged_mqa_logits_g1250_...`: see [`mqa`].

use amdgpu_dsl::{CachePolicy, CompileProfile, DType, DppAluOp, Ext, FnBuilder, Function, MemTy, Op, Opnd, ValueId};
use amdgpu_stage::g1250_indexer::*;
use amdgpu_stage::g1250_rows::*;
use amdgpu_stage::stage::compose;
use amdgpu_tile::mx::{MxDtype, ScaleLayout};
use amdgpu_tile::tileop::wave_allreduce_w;
use amdgpu_tile::{ev, SlotIdx};

use crate::lds_decl::{ring_at, tile_at};

pub mod mqa;

/// The kernel `name` of the indexer families (None: not a name of them or outside their sets).
pub fn by_name(name: &str) -> Option<Function> {
    topk_by_name(name).or_else(|| argmax_by_name(name)).or_else(|| rotate_quant_by_name(name)).or_else(|| mqa::by_name(name))
}

// ------------------------------------------------------------------------------------------------------------------------------ #12 top-K

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Decode,
    Prefill,
    Plain,
}

/// `topk_per_row_g1250_{decode,prefill,plain}_f32_k<K>[_fast]`.
pub fn topk_by_name(name: &str) -> Option<Function> {
    let (rest, mode) = if let Some(r) = name.strip_prefix("topk_per_row_g1250_decode_f32_k") {
        (r, Mode::Decode)
    } else if let Some(r) = name.strip_prefix("topk_per_row_g1250_prefill_f32_k") {
        (r, Mode::Prefill)
    } else if let Some(r) = name.strip_prefix("topk_per_row_g1250_plain_f32_k") {
        (r, Mode::Plain)
    } else {
        return None;
    };
    // `_msamp<G>[e<E>]`: the opt-in multi-CTA sampled-pivot select (`G` CTAs of `MS_THREADS` threads per row, `E` keys per thread (default `MS_E`), no rendezvous)
    if let Some((num, gs)) = rest.rsplit_once("_msamp") {
        let (gs, e) = match gs.split_once('e') {
            Some((g, e)) => (g, e.parse::<u32>().ok()?),
            None => (gs, MS_E),
        };
        let (k, g): (i64, u32) = (num.parse().ok()?, gs.parse().ok()?);
        return ((1..=2048).contains(&k) && (1..=64).contains(&g) && [4u32, 8, 16, 32, 64].contains(&e)).then(|| topk_per_row_msamp(name, k, mode, g, e));
    }
    // `_mcta<G>`: the opt-in single-launch multi-CTA select (`G` CTAs of 256 threads per row)
    if let Some((num, gs)) = rest.rsplit_once("_mcta") {
        let (k, g): (i64, u32) = (num.parse().ok()?, gs.parse().ok()?);
        return ((1..=2048).contains(&k) && g.is_power_of_two() && (2..=64).contains(&g)).then(|| topk_per_row_mcta(name, k, mode, g));
    }
    // `_reg<E>[x<T>]`: the register-resident exact select (E keys per thread, T threads (default 1024): rows of at most T E columns)
    if let Some((num, e)) = rest.rsplit_once("_reg") {
        // `_tm` suffix: the stage-timing probe build (shader-clock stamps stored behind the row outputs)
        let (e, tm) = match e.strip_suffix("_tm") {
            Some(e) => (e, true),
            None => (e, false),
        };
        // `_regs<E>x<T>`: the sampled-pivot form (docs/g1250-indexer.md 2.2.6): a `topk_samp_stage` in front of the register-resident select, which finishes the rows it does not
        let (e, samp) = match e.strip_prefix('s') {
            Some(e) => (e, Some(8)),
            None => (e, None),
        };
        let (e, th) = match e.split_once('x') {
            Some((e, t)) => (e.parse::<u32>().ok()?, t.parse::<u32>().ok()?),
            None => (e.parse::<u32>().ok()?, 1024),
        };
        let k: i64 = num.parse().ok()?;
        return ((1..=64).contains(&e) && [128u32, 256, 512, 1024].contains(&th) && (1..=2048).contains(&k)).then(|| topk_per_row_reg(name, k, mode, e, th, tm, samp));
    }
    let (num, fast) = match rest.strip_suffix("_fast") {
        Some(n) => (n, true),
        None => (rest, false),
    };
    let k: i64 = num.parse().ok()?;
    (1..=2048).contains(&k).then(|| topk_per_row(name, k, mode, fast))
}

/// `topk_per_row_g1250_{decode,prefill,plain}_f32_k<K>_reg<E>`: the per-row top-K of rows of at most `1024 E` columns with the row held in registers (`amdgpu_stage::g1250_indexer::topk_reg_stage`; same ABI, same
/// output as the 4-pass forms). Host contract: every row has at most `1024 E` columns (`stride <= 1024 E`).
pub fn topk_per_row_reg(name: &str, k: i64, mode: Mode, e: u32, threads: u32, tm: bool, samp: Option<i32>) -> Function {
    let (prefill, plain) = (mode == Mode::Prefill, mode == Mode::Plain);
    let mut fb = FnBuilder::new(name, threads);
    fb.compile_profile(CompileProfile::Default);
    let b = &mut fb;
    b.arg("logits", DType::Ptr, 0, 8);
    let (idx_off, st_off) = if plain {
        b.arg("indices", DType::Ptr, 8, 8);
        b.arg("len", DType::I32, 16, 4);
        b.arg("stride", DType::I32, 20, 4);
        b.arg("rows", DType::I32, 24, 4);
        (8u32, 20u32)
    } else if prefill {
        b.arg("row_starts", DType::Ptr, 8, 8);
        b.arg("row_ends", DType::Ptr, 16, 8);
        b.arg("indices", DType::Ptr, 24, 8);
        b.arg("stride", DType::I32, 32, 4);
        b.arg("rows", DType::I32, 36, 4);
        (24u32, 32u32)
    } else {
        b.arg("seq_lens", DType::Ptr, 8, 8);
        b.arg("indices", DType::Ptr, 16, 8);
        b.arg("stride", DType::I32, 24, 4);
        b.arg("next_n", DType::I32, 28, 4);
        b.arg("rows", DType::I32, 32, 4);
        (16u32, 24u32)
    };
    let rows_off = if plain { 24u32 } else if prefill { 36u32 } else { 32u32 };
    let rr = Ext::sym("R");
    let ss = Ext::sym("S");
    b.sym_range("R", 1, 1 << 24);
    b.sym_range("S", 1, (threads * e) as i64);
    b.ka_is(rows_off, rr.clone());
    b.ka_is(st_off, ss.clone());
    if prefill || plain {
        b.grid_is(0, rr.clone());
    } else {
        let nn = Ext::sym("NN");
        b.sym_range("NN", 1, 16);
        b.ka_is(28, nn.clone());
        b.grid_is(1, nn);
    }
    b.arg_tensor("logits", rr.clone() * ss * Ext::c(4));
    b.arg_tensor("indices", rr.clone() * Ext::c(4 * k) + Ext::c(if tm { 4096 } else { 0 }));
    if plain {
    } else if prefill {
        b.arg_tensor("row_starts", rr.clone() * Ext::c(4));
        b.arg_tensor("row_ends", rr * Ext::c(4));
    } else {
        b.arg_tensor("seq_lens", rr * Ext::c(4));
    }
    b.lds(if samp.is_some() { SAMP_LDS } else { REG_LDS });
    let hs: Vec<_> = (0..3).map(|p| tile_at(b, &format!("H{p}"), (REG_H + p * REG_HSZ) as i64, REG_HSZ as i64)).collect();
    let t_res = tile_at(b, "RES", REG_RES as i64, 128);
    let t_cs = tile_at(b, "CS", REG_CNT as i64, 16 + 4096 + 8 * REG_TIE_CAP as i64);
    let t_wt = tile_at(b, "WT", REG_WT as i64, 8 * 128);
    let t_rk = tile_at(b, "RK", (REG_TIE + 8 * REG_TIE_CAP) as i64, 4 * REG_TIE_CAP as i64);
    let p_l = b.let_(Op::KernargPtr { offset: 0 });
    let p_i = b.let_(Op::KernargPtr { offset: idx_off });
    let stride_v = b.let_(Op::KernargI32 { offset: st_off });
    let rows_v = b.let_(Op::KernargI32 { offset: rows_off });
    let tid = b.let_(Op::WorkitemId);
    let bx = b.let_(Op::WorkgroupIdX);
    let wave = b.bind_i32(ev(tid).lshr(5));
    let zero_i = b.c_i32(0);
    let r_l = {
        let n = b.bind_i32(ev(rows_v) * ev(stride_v) * 4);
        let n = b.read_first_lane(n);
        b.buffer_desc_dyn(p_l, n)
    };
    let r_o = {
        let n = b.bind_i32(ev(rows_v) * (4 * k) as i32 + if tm { 4096 } else { 0 });
        let n = b.read_first_lane(n);
        b.buffer_desc_dyn(p_i, n)
    };
    let (row, start, len) = if plain {
        let l0 = b.let_(Op::KernargI32 { offset: 16 });
        (bx, zero_i, l0)
    } else if prefill {
        let (p_s, p_e) = (b.let_(Op::KernargPtr { offset: 8 }), b.let_(Op::KernargPtr { offset: 16 }));
        let n = b.bind_i32(ev(rows_v) << 2);
        let n = b.read_first_lane(n);
        let (r_s, r_e) = (b.buffer_desc_dyn(p_s, n), b.buffer_desc_dyn(p_e, n));
        let o = b.bind_i32(ev(bx) << 2);
        let sf = b.buffer_load_f32(r_s, o, 0i32, 0);
        let ef = b.buffer_load_f32(r_e, o, 0i32, 0);
        let s0 = b.bitcast_i32(sf);
        let e0 = b.bitcast_i32(ef);
        let s0 = b.read_first_lane(s0);
        let e0 = b.read_first_lane(e0);
        let s1 = b.let_(Op::AddI32(Opnd::Val(s0), Opnd::I32(0)));
        let e1 = b.let_(Op::AddI32(Opnd::Val(e0), Opnd::I32(0)));
        let l = b.bind_i32(ev(e1) - ev(s1));
        (bx, s1, l)
    } else {
        let by = b.let_(Op::WorkgroupIdY);
        let nn = b.let_(Op::KernargI32 { offset: 28 });
        let p_sl = b.let_(Op::KernargPtr { offset: 8 });
        let n = b.bind_i32(ev(rows_v) << 2);
        let n = b.read_first_lane(n);
        let r_sl = b.buffer_desc_dyn(p_sl, n);
        let o = b.bind_i32(ev(bx) << 2);
        let lf = b.buffer_load_f32(r_sl, o, 0i32, 0);
        let l0 = b.bitcast_i32(lf);
        let l0 = b.read_first_lane(l0);
        let l1 = b.let_(Op::AddI32(Opnd::Val(l0), Opnd::I32(0)));
        let l = b.bind_i32(ev(l1) - ev(nn) + ev(by) + 1);
        let rw = b.bind_i32(ev(bx) * ev(nn) + ev(by));
        (rw, zero_i, l)
    };
    let len = b.bin(amdgpu_dsl::BinOp::MaxI32, len, 0i32);
    let len = b.let_(Op::MinI32(Opnd::Val(len), Opnd::Val(stride_v)));
    let len = b.read_first_lane(len);
    let len = b.let_(Op::AddI32(Opnd::Val(len), Opnd::I32(0)));
    let rowb = b.bind_i32((ev(row) * ev(stride_v) + ev(start)) << 2);
    let orow = b.bind_i32(ev(row) * (4 * k) as i32);
    let tcl = b.let_(Op::MinI32(Opnd::Val(tid), Opnd::I32(256)));
    let tcl4 = b.bind_i32(ev(tcl) << 2);
    let sink_bin = b.bind_i32(256 + (ev(tid) & 31));
    let sink_e = b.bind_i32((ev(tid) << 2) + TK_SINK);
    let iters = b.bind_i32((ev(len) + 4095) >> 12);
    let cx = TopkRow { k, tid, tcl, tcl4, wave, zero: zero_i, r_l, r_o, rowb, orow, start, len, iters, sink_bin, sink_e };
    let tm_base = tm.then(|| b.bind_i32(ev(rows_v) * (4 * k) as i32));
    let samp_tiles = samp.map(|_| {
        (
            tile_at(b, "HS", SAMP_HS as i64, REG_HSZ as i64),
            tile_at(b, "LH", SAMP_LH as i64, REG_HSZ as i64),
            tile_at(b, "LK", SAMP_LK as i64, 4 * (SAMP_CAP + 1024) as i64),
            tile_at(b, "LC", SAMP_LC as i64, 4 * (SAMP_CAP + 1024) as i64),
            tile_at(b, "FL", SAMP_FL as i64, 16 + 4096),
        )
    });
    let tiles = RegTiles { h: [&hs[0], &hs[1], &hs[2]], res: &t_res, cs: &t_cs, rk: &t_rk, wt: &t_wt, tm: tm_base };
    topk_short_stage(b, &cx, threads).emit(b);
    if let (Some(stride), Some(s)) = (samp, samp_tiles.as_ref()) {
        let st = SampTiles { hs: &s.0, lh: &s.1, lk: &s.2, lc: &s.3, fl: &s.4, res: &t_res, wt: &t_wt, cs: &t_cs, tm: tm_base, reg: &tiles };
        topk_samp_stage(b, &cx, &st, e, threads, stride).emit(b);
    } else {
        topk_reg_stage(b, &cx, &tiles, e, threads).emit(b);
    }
    let mut f = fb.finish();
    f.sched_opts = Some("reorder".into());
    f
}

/// The per-row top-K kernel (ABI of `topk::perrow`: decode logits @0 / seq_lens @8 / indices @16 / stride @24 / next_n @28 / rows @32; prefill logits @0 / row_starts @8 / row_ends @16 / indices @24 /
/// stride @32 / rows @36; plain logits @0 / indices @8 / len @16 / stride @20 / rows @24).
pub fn topk_per_row(name: &str, k: i64, mode: Mode, fast: bool) -> Function {
    let (prefill, plain) = (mode == Mode::Prefill, mode == Mode::Plain);
    let mut fb = FnBuilder::new(name, TK_THREADS);
    fb.compile_profile(CompileProfile::Default);
    let b = &mut fb;
    b.arg("logits", DType::Ptr, 0, 8);
    let (idx_off, st_off) = if plain {
        b.arg("indices", DType::Ptr, 8, 8);
        b.arg("len", DType::I32, 16, 4);
        b.arg("stride", DType::I32, 20, 4);
        b.arg("rows", DType::I32, 24, 4);
        (8u32, 20u32)
    } else if prefill {
        b.arg("row_starts", DType::Ptr, 8, 8);
        b.arg("row_ends", DType::Ptr, 16, 8);
        b.arg("indices", DType::Ptr, 24, 8);
        b.arg("stride", DType::I32, 32, 4);
        b.arg("rows", DType::I32, 36, 4);
        (24u32, 32u32)
    } else {
        b.arg("seq_lens", DType::Ptr, 8, 8);
        b.arg("indices", DType::Ptr, 16, 8);
        b.arg("stride", DType::I32, 24, 4);
        b.arg("next_n", DType::I32, 28, 4);
        b.arg("rows", DType::I32, 32, 4);
        (16u32, 24u32)
    };
    let rows_off = if plain { 24u32 } else if prefill { 36u32 } else { 32u32 };
    let rr = Ext::sym("R");
    let ss = Ext::sym("S");
    b.sym_range("R", 1, 1 << 24);
    // `_fast`: the Small-context form (the row holds at most 4096 columns)
    b.sym_range("S", 1, if fast { 4096 } else { 1 << 26 });
    b.ka_is(rows_off, rr.clone());
    b.ka_is(st_off, ss.clone());
    if prefill || plain {
        b.grid_is(0, rr.clone());
    } else {
        // rows = B * next_n, grid (B, next_n)
        let nn = Ext::sym("NN");
        b.sym_range("NN", 1, 16);
        b.ka_is(28, nn.clone());
        b.grid_is(1, nn);
    }
    b.arg_tensor("logits", rr.clone() * ss * Ext::c(4));
    b.arg_tensor("indices", rr.clone() * Ext::c(4 * k));
    if plain {
    } else if prefill {
        b.arg_tensor("row_starts", rr.clone() * Ext::c(4));
        b.arg_tensor("row_ends", rr * Ext::c(4));
    } else {
        b.arg_tensor("seq_lens", rr * Ext::c(4));
    }
    b.lds(tk_lds(fast));
    // declared tiles (every LDS access is inside a protocol marker); the histogram tile starts one word early (the "bin -1" read of the threads >= 256, masked)
    let t_hist = tile_at(b, "HIST", (TK_HIST - 4) as i64, 1284);
    let t_wt = tile_at(b, "WT", TK_WT as i64, 64);
    let t_rb = tile_at(b, "RB", TK_RES as i64, 12);
    let t_cs = tile_at(b, "CS", TK_CNT as i64, 16 + 4096);
    // the exact form: the lane-private histogram of the passes over a long row and the candidate keys / columns of the LDS compaction (docs/g1250-indexer.md): the candidates are the elements whose top
    // byte is >= the pass-0 bin, one sink slot per thread past them
    let cand_bytes = 4 * tk_cand_words(fast) as i64;
    let exact = (!fast).then(|| {
        (tile_at(b, "LH", TK_LH as i64, 4 * TK_LH_WORDS as i64), tile_at(b, "CK", TK_CAND_BASE as i64, cand_bytes), tile_at(b, "CC", tk_cc_base(fast) as i64, cand_bytes))
    });
    let p_l = b.let_(Op::KernargPtr { offset: 0 });
    let p_i = b.let_(Op::KernargPtr { offset: idx_off });
    let stride_v = b.let_(Op::KernargI32 { offset: st_off });
    let rows_v = b.let_(Op::KernargI32 { offset: rows_off });
    let tid = b.let_(Op::WorkitemId);
    let bx = b.let_(Op::WorkgroupIdX);
    let wave = b.bind_i32(ev(tid).lshr(5));
    let zero_i = b.c_i32(0);
    let r_l = {
        let n = b.bind_i32(ev(rows_v) * ev(stride_v) * 4);
        let n = b.read_first_lane(n);
        b.buffer_desc_dyn(p_l, n)
    };
    let r_o = {
        let n = b.bind_i32(ev(rows_v) * (4 * k) as i32);
        let n = b.read_first_lane(n);
        b.buffer_desc_dyn(p_i, n)
    };
    // the row, its first column and its length (uniform)
    let (row, start, len) = if plain {
        let l0 = b.let_(Op::KernargI32 { offset: 16 });
        (bx, zero_i, l0)
    } else if prefill {
        let (p_s, p_e) = (b.let_(Op::KernargPtr { offset: 8 }), b.let_(Op::KernargPtr { offset: 16 }));
        let n = b.bind_i32(ev(rows_v) << 2);
        let n = b.read_first_lane(n);
        let (r_s, r_e) = (b.buffer_desc_dyn(p_s, n), b.buffer_desc_dyn(p_e, n));
        let o = b.bind_i32(ev(bx) << 2);
        let sf = b.buffer_load_f32(r_s, o, 0i32, 0);
        let ef = b.buffer_load_f32(r_e, o, 0i32, 0);
        let s0 = b.bitcast_i32(sf);
        let e0 = b.bitcast_i32(ef);
        let s0 = b.read_first_lane(s0);
        let e0 = b.read_first_lane(e0);
        let s1 = b.let_(Op::AddI32(Opnd::Val(s0), Opnd::I32(0)));
        let e1 = b.let_(Op::AddI32(Opnd::Val(e0), Opnd::I32(0)));
        let l = b.bind_i32(ev(e1) - ev(s1));
        (bx, s1, l)
    } else {
        let by = b.let_(Op::WorkgroupIdY);
        let nn = b.let_(Op::KernargI32 { offset: 28 });
        let p_sl = b.let_(Op::KernargPtr { offset: 8 });
        let n = b.bind_i32(ev(rows_v) << 2);
        let n = b.read_first_lane(n);
        let r_sl = b.buffer_desc_dyn(p_sl, n);
        let o = b.bind_i32(ev(bx) << 2);
        let lf = b.buffer_load_f32(r_sl, o, 0i32, 0);
        let l0 = b.bitcast_i32(lf);
        let l0 = b.read_first_lane(l0);
        let l1 = b.let_(Op::AddI32(Opnd::Val(l0), Opnd::I32(0)));
        let l = b.bind_i32(ev(l1) - ev(nn) + ev(by) + 1);
        let rw = b.bind_i32(ev(bx) * ev(nn) + ev(by));
        (rw, zero_i, l)
    };
    // the length is clamped to [0, stride]
    let len = b.bin(amdgpu_dsl::BinOp::MaxI32, len, 0i32);
    let len = b.let_(Op::MinI32(Opnd::Val(len), Opnd::Val(stride_v)));
    let len = b.read_first_lane(len);
    let len = b.let_(Op::AddI32(Opnd::Val(len), Opnd::I32(0)));
    let rowb = b.bind_i32((ev(row) * ev(stride_v) + ev(start)) << 2);
    let orow = b.bind_i32(ev(row) * (4 * k) as i32);
    let tcl = b.let_(Op::MinI32(Opnd::Val(tid), Opnd::I32(256)));
    let tcl4 = b.bind_i32(ev(tcl) << 2);
    let sink_bin = b.bind_i32(256 + (ev(tid) & 31));
    let sink_e = b.bind_i32((ev(tid) << 2) + TK_SINK);
    let iters = b.bind_i32((ev(len) + 4095) >> 12);
    let cx = TopkRow { k, tid, tcl, tcl4, wave, zero: zero_i, r_l, r_o, rowb, orow, start, len, iters, sink_bin, sink_e };
    let tiles = TopkTiles { hist: &t_hist, wt: &t_wt, rb: &t_rb, cs: &t_cs, ck: exact.as_ref().map(|e| &e.1), cc: exact.as_ref().map(|e| &e.2), lh: exact.as_ref().map(|e| &e.0) };
    // stages: the short rows (whole row, column order), then the radix select + emit of the long rows
    topk_short_stage(b, &cx, TK_THREADS).emit(b);
    topk_radix_stage(b, &cx, &tiles, fast).emit(b);
    fb.finish()
}

// ------------------------------------------------------------------------------------------------------------------------------ #12 single-launch multi-CTA top-K

/// `topk_per_row_g1250_{decode,prefill,plain}_f32_k<K>_mcta<G>`: the exact per-row top-K over `G` co-resident CTAs of 256 threads per row (`G` a power of two, 2 ..= 64; the stage `topk_mc_stage`).
/// ABI: the one-CTA forms' (decode logits @0 / seq_lens @8 / indices @16 / stride @24 / next_n @28 / rows @32; prefill logits @0 / row_starts @8 / row_ends @16 / indices @24 / stride @32 / rows @36; plain logits @0 /
/// indices @8 / len @16 / stride @20 / rows @24) + `ws` @40 (any contents, `rows (16384 + 8 stride)` bytes: the two ping-pong row histograms, the tie keys and columns) and `ctr` @48 (`rows 128` bytes, zeroed
/// ONCE at allocation, never reset). Grid: plain / prefill `(G, rows)`, decode `(G, B, next_n)`. Launch contract: all `rows G` CTAs resident at once (`<= WGPs`: a violation ends in the bounded spin = a wrong
/// result, not a hang); one launch at a time per `ws` / `ctr`.
pub fn topk_per_row_mcta(name: &str, k: i64, mode: Mode, g: u32) -> Function {
    let (prefill, plain) = (mode == Mode::Prefill, mode == Mode::Plain);
    let mut fb = FnBuilder::new(name, MC_THREADS);
    fb.compile_profile(CompileProfile::Default);
    let b = &mut fb;
    b.arg("logits", DType::Ptr, 0, 8);
    let (idx_off, st_off) = if plain {
        b.arg("indices", DType::Ptr, 8, 8);
        b.arg("len", DType::I32, 16, 4);
        b.arg("stride", DType::I32, 20, 4);
        b.arg("rows", DType::I32, 24, 4);
        (8u32, 20u32)
    } else if prefill {
        b.arg("row_starts", DType::Ptr, 8, 8);
        b.arg("row_ends", DType::Ptr, 16, 8);
        b.arg("indices", DType::Ptr, 24, 8);
        b.arg("stride", DType::I32, 32, 4);
        b.arg("rows", DType::I32, 36, 4);
        (24u32, 32u32)
    } else {
        b.arg("seq_lens", DType::Ptr, 8, 8);
        b.arg("indices", DType::Ptr, 16, 8);
        b.arg("stride", DType::I32, 24, 4);
        b.arg("next_n", DType::I32, 28, 4);
        b.arg("rows", DType::I32, 32, 4);
        (16u32, 24u32)
    };
    b.arg("ws", DType::Ptr, 40, 8);
    b.arg("ctr", DType::Ptr, 48, 8);
    let rows_off = if plain { 24u32 } else if prefill { 36u32 } else { 32u32 };
    let ss = Ext::sym("S");
    b.sym_range("S", 1, 1 << 24);
    b.ka_is(st_off, ss.clone());
    b.grid_is(0, Ext::c(g as i64));
    let rr = if prefill || plain {
        let rr = Ext::sym("R");
        b.sym_range("R", 1, 1 << 16);
        b.ka_is(rows_off, rr.clone());
        b.grid_is(1, rr.clone());
        rr
    } else {
        // rows = B * next_n, grid (G, B, next_n)
        let (bb, nn) = (Ext::sym("B"), Ext::sym("NN"));
        b.sym_range("B", 1, 1 << 16);
        b.sym_range("NN", 1, 16);
        b.ka_is(rows_off, bb.clone() * nn.clone());
        b.ka_is(28, nn.clone());
        b.grid_is(1, bb.clone());
        b.grid_is(2, nn.clone());
        bb * nn
    };
    let row_ws = Ext::c(MC_WS_HIST as i64) + Ext::c(8) * ss.clone();
    b.arg_tensor("logits", rr.clone() * ss.clone() * Ext::c(4));
    b.arg_tensor("indices", rr.clone() * Ext::c(4 * k));
    if plain {
    } else if prefill {
        b.arg_tensor("row_starts", rr.clone() * Ext::c(4));
        b.arg_tensor("row_ends", rr.clone() * Ext::c(4));
    } else {
        b.arg_tensor("seq_lens", rr.clone() * Ext::c(4));
    }
    let ws_bytes = rr.clone() * row_ws;
    b.arg_tensor("ws", ws_bytes.clone());
    b.arg_tensor("ctr", rr.clone() * Ext::c(MC_CTL_BYTES as i64));
    b.buf_region("ws", "ws", Ext::c(0), ws_bytes);
    b.buf_trust("ws", "all G CTAs of a row are co-resident (launch contract: rows G <= WGPs); every CTA adds its histogram with device-scope atomics, releases, takes a ticket on the row's monotonically increasing arrival counter and waits (bounded) for the whole generation before an acquire and device-scope loads; the tie list is published with device-scope stores + a release and read only by the last arriver (a ticket on the row's second counter)");
    b.lds(MC_LDS);
    let hs: Vec<_> = (0..3).map(|p| tile_at(b, &format!("H{p}"), (MC_H0 + p * MC_HSZ) as i64, MC_HSZ as i64)).collect();
    let t_res = tile_at(b, "RES", MC_RES as i64, 64);
    let t_wt = tile_at(b, "WT", MC_WT as i64, 128);
    let t_cs: Vec<_> = (0..4).map(|i| tile_at(b, &format!("CS{i}"), mc_tile(i) as i64, MC_TILE as i64)).collect();
    let p_l = b.let_(Op::KernargPtr { offset: 0 });
    let p_i = b.let_(Op::KernargPtr { offset: idx_off });
    let p_ws = b.let_(Op::KernargPtr { offset: 40 });
    let p_ctr = b.let_(Op::KernargPtr { offset: 48 });
    let stride_v = b.let_(Op::KernargI32 { offset: st_off });
    let rows_v = b.let_(Op::KernargI32 { offset: rows_off });
    let tid = b.let_(Op::WorkitemId);
    let gx = b.let_(Op::WorkgroupIdX);
    let by = b.let_(Op::WorkgroupIdY);
    let lane = b.bind_i32(ev(tid) & 31);
    let wave_v = b.bind_i32(ev(tid).lshr(5));
    let wave = b.read_first_lane(wave_v);
    let zero_i = b.c_i32(0);
    let r_l = {
        let n = b.bind_i32(ev(rows_v) * ev(stride_v) * 4);
        let n = b.read_first_lane(n);
        b.buffer_desc_dyn(p_l, n)
    };
    let r_o = {
        let n = b.bind_i32(ev(rows_v) * (4 * k) as i32);
        let n = b.read_first_lane(n);
        b.buffer_desc_dyn(p_i, n)
    };
    let row_ws_b = b.bind_i32(MC_WS_HIST + (ev(stride_v) << 3));
    let r_ws = {
        let n = b.let_(Op::MulI32(Opnd::Val(rows_v), Opnd::Val(row_ws_b)));
        let n = b.read_first_lane(n);
        b.buffer_desc_dyn(p_ws, n)
    };
    let r_ctr = {
        let n = b.bind_i32(ev(rows_v) * MC_CTL_BYTES);
        let n = b.read_first_lane(n);
        b.buffer_desc_dyn(p_ctr, n)
    };
    let (row, start, len) = if plain {
        let l0 = b.let_(Op::KernargI32 { offset: 16 });
        (by, zero_i, l0)
    } else if prefill {
        let (p_s, p_e) = (b.let_(Op::KernargPtr { offset: 8 }), b.let_(Op::KernargPtr { offset: 16 }));
        let n = b.bind_i32(ev(rows_v) << 2);
        let n = b.read_first_lane(n);
        let (r_s, r_e) = (b.buffer_desc_dyn(p_s, n), b.buffer_desc_dyn(p_e, n));
        let o = b.bind_i32(ev(by) << 2);
        let sf = b.buffer_load_f32(r_s, o, 0i32, 0);
        let ef = b.buffer_load_f32(r_e, o, 0i32, 0);
        let s0 = b.bitcast_i32(sf);
        let e0 = b.bitcast_i32(ef);
        let s0 = b.read_first_lane(s0);
        let e0 = b.read_first_lane(e0);
        let s1 = b.let_(Op::AddI32(Opnd::Val(s0), Opnd::I32(0)));
        let e1 = b.let_(Op::AddI32(Opnd::Val(e0), Opnd::I32(0)));
        let l = b.bind_i32(ev(e1) - ev(s1));
        (by, s1, l)
    } else {
        let bz = b.let_(Op::WorkgroupIdZ);
        let nn = b.let_(Op::KernargI32 { offset: 28 });
        let p_sl = b.let_(Op::KernargPtr { offset: 8 });
        let n = b.bind_i32(ev(rows_v) << 2);
        let n = b.read_first_lane(n);
        let r_sl = b.buffer_desc_dyn(p_sl, n);
        let o = b.bind_i32(ev(by) << 2);
        let lf = b.buffer_load_f32(r_sl, o, 0i32, 0);
        let l0 = b.bitcast_i32(lf);
        let l0 = b.read_first_lane(l0);
        let l1 = b.let_(Op::AddI32(Opnd::Val(l0), Opnd::I32(0)));
        let l = b.bind_i32(ev(l1) - ev(nn) + ev(bz) + 1);
        let rw = b.bind_i32(ev(by) * ev(nn) + ev(bz));
        (rw, zero_i, l)
    };
    let len = b.bin(amdgpu_dsl::BinOp::MaxI32, len, 0i32);
    let len = b.let_(Op::MinI32(Opnd::Val(len), Opnd::Val(stride_v)));
    let len = b.read_first_lane(len);
    let len = b.let_(Op::AddI32(Opnd::Val(len), Opnd::I32(0)));
    let rowb = b.bind_i32((ev(row) * ev(stride_v) + ev(start)) << 2);
    let orow = b.bind_i32(ev(row) * (4 * k) as i32);
    let wsrow = b.let_(Op::MulI32(Opnd::Val(row), Opnd::Val(row_ws_b)));
    let ctl = b.bind_i32(ev(row) * MC_CTL_BYTES);
    let cx = McRow { k, g, tid, lane, wave, gx, zero: zero_i, r_l, r_o, r_ws, r_ctr, rowb, orow, wsrow, ctl, start, len, stride: stride_v };
    let tiles = McTiles { h: [&hs[0], &hs[1], &hs[2]], res: &t_res, wt: &t_wt, cs: [&t_cs[0], &t_cs[1], &t_cs[2], &t_cs[3]] };
    topk_mc_short_stage(b, &cx).emit(b);
    topk_mc_stage(b, &cx, &tiles).emit(b);
    fb.finish()
}

/// Keys per thread of the multi-CTA sampled-pivot kernels (`topk_per_row_g1250_*_msamp<G>`: a CTA of `MS_THREADS` threads takes `MS_THREADS MS_E` = 32768 columns of the row; `_msamp<G>e<E>`: another `E`).
pub const MS_E: u32 = 64;

/// `topk_per_row_g1250_{decode,prefill,plain}_f32_k<K>_msamp<G>`: the multi-CTA sampled-pivot select (`amdgpu_stage::g1250_indexer::topk_msamp_stage`, docs/g1250-indexer.md 2.2.7); the ABI of `_mcta<G>`: the kernarg ABI of the one-CTA forms + `ws` @40 (any contents,
/// `rows ms_row_ws_bytes(G)` bytes) + `ctr` @48 (`rows 128` bytes, ZEROED ONCE at allocation; the last CTA of a row resets its counter). Grid: plain / prefill `(G, rows)`, decode `(G, B, next_n)`. No co-residency requirement (no spin).
pub fn topk_per_row_msamp(name: &str, k: i64, mode: Mode, g: u32, e: u32) -> Function {
    let (prefill, plain) = (mode == Mode::Prefill, mode == Mode::Plain);
    let mut fb = FnBuilder::new(name, MS_THREADS);
    fb.compile_profile(CompileProfile::Default);
    let b = &mut fb;
    b.arg("logits", DType::Ptr, 0, 8);
    let (idx_off, st_off) = if plain {
        b.arg("indices", DType::Ptr, 8, 8);
        b.arg("len", DType::I32, 16, 4);
        b.arg("stride", DType::I32, 20, 4);
        b.arg("rows", DType::I32, 24, 4);
        (8u32, 20u32)
    } else if prefill {
        b.arg("row_starts", DType::Ptr, 8, 8);
        b.arg("row_ends", DType::Ptr, 16, 8);
        b.arg("indices", DType::Ptr, 24, 8);
        b.arg("stride", DType::I32, 32, 4);
        b.arg("rows", DType::I32, 36, 4);
        (24u32, 32u32)
    } else {
        b.arg("seq_lens", DType::Ptr, 8, 8);
        b.arg("indices", DType::Ptr, 16, 8);
        b.arg("stride", DType::I32, 24, 4);
        b.arg("next_n", DType::I32, 28, 4);
        b.arg("rows", DType::I32, 32, 4);
        (16u32, 24u32)
    };
    b.arg("ws", DType::Ptr, 40, 8);
    b.arg("ctr", DType::Ptr, 48, 8);
    let rows_off = if plain { 24u32 } else if prefill { 36u32 } else { 32u32 };
    let ss = Ext::sym("S");
    b.sym_range("S", 1, (MS_THREADS * e * g) as i64);
    b.ka_is(st_off, ss.clone());
    b.grid_is(0, Ext::c(g as i64));
    let rr = if prefill || plain {
        let rr = Ext::sym("R");
        b.sym_range("R", 1, 1 << 16);
        b.ka_is(rows_off, rr.clone());
        b.grid_is(1, rr.clone());
        rr
    } else {
        // rows = B * next_n, grid (G, B, next_n)
        let (bb, nn) = (Ext::sym("B"), Ext::sym("NN"));
        b.sym_range("B", 1, 1 << 16);
        b.sym_range("NN", 1, 16);
        b.ka_is(rows_off, bb.clone() * nn.clone());
        b.ka_is(28, nn.clone());
        b.grid_is(1, bb.clone());
        b.grid_is(2, nn.clone());
        bb * nn
    };
    let row_ws = Ext::c(ms_row_ws_bytes(g) as i64);
    b.arg_tensor("logits", rr.clone() * ss.clone() * Ext::c(4));
    b.arg_tensor("indices", rr.clone() * Ext::c(4 * k));
    if plain {
    } else if prefill {
        b.arg_tensor("row_starts", rr.clone() * Ext::c(4));
        b.arg_tensor("row_ends", rr.clone() * Ext::c(4));
    } else {
        b.arg_tensor("seq_lens", rr.clone() * Ext::c(4));
    }
    let ws_bytes = rr.clone() * row_ws;
    b.arg_tensor("ws", ws_bytes.clone());
    b.arg_tensor("ctr", rr.clone() * Ext::c(MC_CTL_BYTES as i64));
    b.buf_region("ws", "ws", Ext::c(0), ws_bytes);
    b.buf_trust("ws", "every CTA publishes its survivors and its count in its own region of the row's workspace with device-scope stores, releases, and takes a ticket on the row's counter (a device-scope atomic); only the last arriver (ticket == G - 1, zero spin) acquires and reads the regions of all CTAs; it resets the counter");
    b.lds(MS_LDS);
    let hs: Vec<_> = (0..3).map(|p| tile_at(b, &format!("H{p}"), (REG_H + p * REG_HSZ) as i64, REG_HSZ as i64)).collect();
    let _ = &hs;
    let t_res = tile_at(b, "RES", REG_RES as i64, 128);
    let t_cs = tile_at(b, "CS", REG_CNT as i64, 16 + 4096 + 8 * REG_TIE_CAP as i64);
    let t_wt = tile_at(b, "WT", REG_WT as i64, 8 * 128);
    let t_rk = tile_at(b, "RK", (REG_TIE + 8 * REG_TIE_CAP) as i64, 4 * REG_TIE_CAP as i64);
    let t_hs = tile_at(b, "HS", SAMP_HS as i64, REG_HSZ as i64);
    let t_lh = tile_at(b, "LH", SAMP_LH as i64, REG_HSZ as i64);
    let t_lk = tile_at(b, "LK", SAMP_LK as i64, 4 * (SAMP_CAP + 1024) as i64);
    let t_fl = tile_at(b, "FL", SAMP_FL as i64, 16 + 4096);
    let t_fx: Vec<_> = (0..3).map(|i| tile_at(b, &format!("FX{i}"), ms_flag(i) as i64, 16 + 4096)).collect();
    let p_l = b.let_(Op::KernargPtr { offset: 0 });
    let p_i = b.let_(Op::KernargPtr { offset: idx_off });
    let p_ws = b.let_(Op::KernargPtr { offset: 40 });
    let p_ctr = b.let_(Op::KernargPtr { offset: 48 });
    let stride_v = b.let_(Op::KernargI32 { offset: st_off });
    let rows_v = b.let_(Op::KernargI32 { offset: rows_off });
    let tid = b.let_(Op::WorkitemId);
    let gx = b.let_(Op::WorkgroupIdX);
    let by = b.let_(Op::WorkgroupIdY);
    let lane = b.bind_i32(ev(tid) & 31);
    let wave_v = b.bind_i32(ev(tid).lshr(5));
    let wave = b.read_first_lane(wave_v);
    let zero_i = b.c_i32(0);
    let r_l = {
        let n = b.bind_i32(ev(rows_v) * ev(stride_v) * 4);
        let n = b.read_first_lane(n);
        b.buffer_desc_dyn(p_l, n)
    };
    let r_o = {
        let n = b.bind_i32(ev(rows_v) * (4 * k) as i32);
        let n = b.read_first_lane(n);
        b.buffer_desc_dyn(p_i, n)
    };
    let row_ws_b = b.c_i32(ms_row_ws_bytes(g));
    let r_ws = {
        let n = b.let_(Op::MulI32(Opnd::Val(rows_v), Opnd::Val(row_ws_b)));
        let n = b.read_first_lane(n);
        b.buffer_desc_dyn(p_ws, n)
    };
    let r_ctr = {
        let n = b.bind_i32(ev(rows_v) * MC_CTL_BYTES);
        let n = b.read_first_lane(n);
        b.buffer_desc_dyn(p_ctr, n)
    };
    let (row, start, len) = if plain {
        let l0 = b.let_(Op::KernargI32 { offset: 16 });
        (by, zero_i, l0)
    } else if prefill {
        let (p_s, p_e) = (b.let_(Op::KernargPtr { offset: 8 }), b.let_(Op::KernargPtr { offset: 16 }));
        let n = b.bind_i32(ev(rows_v) << 2);
        let n = b.read_first_lane(n);
        let (r_s, r_e) = (b.buffer_desc_dyn(p_s, n), b.buffer_desc_dyn(p_e, n));
        let o = b.bind_i32(ev(by) << 2);
        let sf = b.buffer_load_f32(r_s, o, 0i32, 0);
        let ef = b.buffer_load_f32(r_e, o, 0i32, 0);
        let s0 = b.bitcast_i32(sf);
        let e0 = b.bitcast_i32(ef);
        let s0 = b.read_first_lane(s0);
        let e0 = b.read_first_lane(e0);
        let s1 = b.let_(Op::AddI32(Opnd::Val(s0), Opnd::I32(0)));
        let e1 = b.let_(Op::AddI32(Opnd::Val(e0), Opnd::I32(0)));
        let l = b.bind_i32(ev(e1) - ev(s1));
        (by, s1, l)
    } else {
        let bz = b.let_(Op::WorkgroupIdZ);
        let nn = b.let_(Op::KernargI32 { offset: 28 });
        let p_sl = b.let_(Op::KernargPtr { offset: 8 });
        let n = b.bind_i32(ev(rows_v) << 2);
        let n = b.read_first_lane(n);
        let r_sl = b.buffer_desc_dyn(p_sl, n);
        let o = b.bind_i32(ev(by) << 2);
        let lf = b.buffer_load_f32(r_sl, o, 0i32, 0);
        let l0 = b.bitcast_i32(lf);
        let l0 = b.read_first_lane(l0);
        let l1 = b.let_(Op::AddI32(Opnd::Val(l0), Opnd::I32(0)));
        let l = b.bind_i32(ev(l1) - ev(nn) + ev(bz) + 1);
        let rw = b.bind_i32(ev(by) * ev(nn) + ev(bz));
        (rw, zero_i, l)
    };
    let len = b.bin(amdgpu_dsl::BinOp::MaxI32, len, 0i32);
    let len = b.let_(Op::MinI32(Opnd::Val(len), Opnd::Val(stride_v)));
    let len = b.read_first_lane(len);
    let len = b.let_(Op::AddI32(Opnd::Val(len), Opnd::I32(0)));
    let rowb = b.bind_i32((ev(row) * ev(stride_v) + ev(start)) << 2);
    let orow = b.bind_i32(ev(row) * (4 * k) as i32);
    let wsrow = b.let_(Op::MulI32(Opnd::Val(row), Opnd::Val(row_ws_b)));
    let ctl = b.bind_i32(ev(row) * MC_CTL_BYTES);
    let sink_e = b.bind_i32((ev(tid) << 2) + REG_SINK);
    let top = TopkRow { k, tid, tcl: tid, tcl4: tid, wave: wave_v, zero: zero_i, r_l, r_o, rowb, orow, start, len, iters: zero_i, sink_bin: tid, sink_e };
    let m = MsRow { top, g, gx, r_ws, r_ctr, wsrow, ctl };
    let tiles = MsTiles { hs: &t_hs, lh: &t_lh, lk: &t_lk, fl: &t_fl, fx: [&t_fx[0], &t_fx[1], &t_fx[2]], res: &t_res, wt: &t_wt, cs: &t_cs, rk: &t_rk };
    topk_short_stage(b, &top, MS_THREADS).emit(b);
    topk_msamp_stage(b, &m, &tiles, e).emit(b);
    let mut f = fb.finish();
    f.sched_opts = Some("reorder,limit=1000".into());
    f
}

// ------------------------------------------------------------------------------------------------------------------------------ argmax

/// `argmax_bf16_g1250_v<V>`.
pub fn argmax_by_name(name: &str) -> Option<Function> {
    let v: i64 = name.strip_prefix("argmax_bf16_g1250_v")?.parse().ok()?;
    (v % 8 == 0 && (8..=131072).contains(&v)).then(|| argmax(name, v))
}

const AM_T: i32 = 1024;

/// A block-wide maximum of one f32 per thread: the wave32 DPP all-reduce, one dword per wave into the round's slot (32 waves = 128 B, a fresh slot per round: no barrier to reuse it), a barrier, and
/// every thread reduces the 32 slots.
fn block_max_w32(b: &mut FnBuilder, blk: &amdgpu_tile::Shared, x: ValueId, wave: ValueId, round: i32) -> ValueId {
    let wv = wave_allreduce_w(b, 32, DppAluOp::MaxF32, x);
    let slot = SlotIdx::new(round, 0);
    let sa = b.bind_i32(ev(wave) * 4 + 128 * round);
    let wvi = b.bitcast_i32(wv);
    blk.at(&slot).write(b, |b| b.store_lds(sa, wvi, MemTy::B32, false));
    b.wait_lds(0);
    b.barrier();
    let mut m: Option<ValueId> = None;
    for q in 0..8i32 {
        let a = b.c_i32(128 * round + 16 * q);
        let f = blk.at(&slot).read(b, |b| b.load_lds(a, MemTy::B128));
        for d in 0..4u8 {
            let w = b.frag4_lane(Opnd::Val(f), d);
            let wf = b.bitcast_f32(w);
            m = Some(match m {
                None => wf,
                Some(p) => b.max_f32(p, wf),
            });
        }
    }
    b.wait_lds(0);
    m.expect("32 slots")
}

pub fn argmax(name: &str, v: i64) -> Function {
    let nchunk = v / 8;
    let c = ((((nchunk + AM_T as i64 - 1) / AM_T as i64) as i32 + 3) / 4) * 4; // chunks per thread (a multiple of 4)
    let mut fb = FnBuilder::new(name, AM_T as u32);
    fb.compile_profile(CompileProfile::Default);
    let b = &mut fb;
    b.arg("logits", DType::Ptr, 0, 8);
    b.arg("out", DType::Ptr, 8, 8);
    b.arg("b", DType::I32, 16, 4);
    let bb = Ext::sym("B");
    b.sym_range("B", 1, 1 << 20);
    b.ka_is(16, bb.clone());
    b.grid_is(0, bb.clone());
    b.arg_tensor("logits", bb.clone() * Ext::c(2 * v));
    b.arg_tensor("out", bb * Ext::c(4));
    b.lds(512);
    let blk = ring_at(b, "BLK", 0, 128, 2);
    let p_l = b.let_(Op::KernargPtr { offset: 0 });
    let p_out = b.let_(Op::KernargPtr { offset: 8 });
    let b_v = b.let_(Op::KernargI32 { offset: 16 });
    let tid = b.let_(Op::WorkitemId);
    let row = b.let_(Op::WorkgroupIdX);
    let wave = b.bind_i32(ev(tid).lshr(5));
    let r_l = {
        let n = b.bind_i32(ev(b_v) * (2 * v) as i32);
        let n = b.read_first_lane(n);
        b.buffer_desc_dyn(p_l, n)
    };
    let r_o = {
        let n = b.bind_i32(ev(b_v) << 2);
        let n = b.read_first_lane(n);
        b.buffer_desc_dyn(p_out, n)
    };
    let rowb = b.bind_i32(ev(row) * (2 * v) as i32);
    // -FLT_MAX: below every bf16 number and above -inf (an element past the row never wins; a row of -inf keeps its first index)
    let neg = b.c_f32(f32::MIN);
    let zero = b.c_f32(0.0);
    let big = b.c_f32(-1.0e9);
    let c4 = c / 4;
    // the lowest-index maximum of each thread (coalesced chunks: a thread's chunks ascend in index order)
    let res = b.loop_(&[(DType::F32, Opnd::F32(f32::MIN)), (DType::I32, Opnd::I32(0)), (DType::I32, Opnd::I32(0))], |b, vars| {
        let (vb, vi, vit) = (vars[0], vars[1], vars[2]);
        let done = b.let_(Op::CmpGeI32(Opnd::Var(vit), Opnd::I32(c4)));
        b.break_if(done);
        let mut best = b.let_(Op::AddF32(Opnd::Var(vb), Opnd::F32(0.0)));
        let mut bidx = b.let_(Op::AddI32(Opnd::Var(vi), Opnd::I32(0)));
        let mut loaded = Vec::new();
        for u in 0..4i32 {
            let ci = b.let_(Op::AddI32(Opnd::Var(vit), Opnd::I32(0)));
            let ci = b.bind_i32(ev(ci) * 4 + u);
            let ch = b.bind_i32((ev(ci) << 10) + ev(tid));
            let ok = b.let_(Op::CmpLtI32(Opnd::Val(ch), Opnd::I32(nchunk as i32)));
            let off = b.bind_i32(ev(rowb) + (ev(ch) << 4));
            let frag = b.buffer_load_c(r_l, Some(Opnd::Val(off)), 0i32, 0, MemTy::B128, CachePolicy::NT);
            loaded.push((ch, ok, frag));
        }
        for (ch, ok, frag) in loaded {
            let x = amdgpu_tile::prims::bf16x8_to_f32(b, frag);
            for k in 0..8usize {
                let xk = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(ok), a: Opnd::Val(x[k]), b: Opnd::Val(neg) });
                let gt = b.cmp(amdgpu_dsl::CmpPred::Gt, amdgpu_dsl::CmpTy::F32, xk, best);
                let idx = b.bind_i32((ev(ch) << 3) + k as i32);
                best = b.let_(Op::MaxF32(Opnd::Val(xk), Opnd::Val(best)));
                bidx = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(gt), a: Opnd::Val(idx), b: Opnd::Val(bidx) });
            }
        }
        b.set_var(vb, best);
        b.set_var(vi, bidx);
        let nx = b.let_(Op::AddI32(Opnd::Var(vit), Opnd::I32(1)));
        b.set_var(vit, nx);
        (vb, vi)
    });
    let best = b.let_(Op::AddF32(Opnd::Var(res.0), Opnd::F32(0.0)));
    let bidx = b.let_(Op::AddI32(Opnd::Var(res.1), Opnd::I32(0)));
    let m = block_max_w32(b, &blk, best, wave, 0);
    // the lowest index among the threads holding the maximum: the maximum of the negated indices
    let at_max = b.cmp(amdgpu_dsl::CmpPred::Eq, amdgpu_dsl::CmpTy::F32, best, m);
    let nidx_i = b.bind_i32(ev(bidx) * (-1));
    let nidx = b.un(amdgpu_dsl::UnOp::CvtF32I32, nidx_i);
    let cand = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(at_max), a: Opnd::Val(nidx), b: Opnd::Val(big) });
    let min_neg = block_max_w32(b, &blk, cand, wave, 1);
    let argmax_f = b.sub_f32(zero, min_neg);
    let argmax_v = b.un(amdgpu_dsl::UnOp::CvtI32F32, argmax_f);
    let is0 = b.let_(Op::CmpLtI32(Opnd::Val(tid), Opnd::I32(1)));
    let oo = b.bind_i32(ev(row) << 2);
    let oob = b.c_i32(0x7fff_ff00);
    let o = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(is0), a: Opnd::Val(oo), b: Opnd::Val(oob) });
    let rf = b.bitcast_f32(argmax_v);
    b.buffer_store_f32(r_o, o, 0i32, 0, rf);
    fb.finish()
}

// ------------------------------------------------------------------------------------------------------------------------------ #13 rotate + MX quantization

/// One kernel of the rotate + quantize family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RotSpec {
    pub dtype: MxDtype,
    pub h: u32,
    /// per-head RMSNorm of the row ahead of the rotation (`gamma [128]`)
    pub rms: bool,
    /// inverse NeoX RoPE of the rotary half ahead of the rotation
    pub invrope: bool,
    /// two heads per wave (Small `T`)
    pub packed: bool,
    /// non-temporal streaming loads / stores (Large `T`)
    pub nt: bool,
    /// `_r<R>` (packed form only): row slots per CTA (`R` packed rows per wave, back to back; `R` times fewer CTAs for the same bytes)
    pub r: u32,
}

pub fn rotate_quant_spec(name: &str) -> Option<RotSpec> {
    let rest = name.strip_prefix("rotate_quant_g1250_")?;
    let (dtype, rest) = if let Some(r) = rest.strip_prefix("mxfp8_h") {
        (MxDtype::Fp8E4m3, r)
    } else if let Some(r) = rest.strip_prefix("mxfp4_h") {
        (MxDtype::Fp4E2m1, r)
    } else {
        return None;
    };
    let (h, mut rest) = rest.split_once("_d128")?;
    let h: u32 = h.parse().ok()?;
    let (mut rms, mut invrope, mut packed, mut nt) = (false, false, false, false);
    let mut r = 1u32;
    if let Some((head, num)) = rest.rsplit_once("_r") {
        if !num.is_empty() && num.bytes().all(|c| c.is_ascii_digit()) && head.ends_with("_s") {
            r = num.parse().ok()?;
            rest = &rest[..head.len()];
        }
    }
    if !(1..=8).contains(&r) {
        return None;
    }
    if let Some(r) = rest.strip_prefix("_rms") {
        rms = true;
        rest = r;
    }
    if let Some(r) = rest.strip_prefix("_invrope") {
        invrope = true;
        rest = r;
    }
    match rest {
        "" => {}
        "_s" => packed = true,
        "_nt" => nt = true,
        _ => return None,
    }
    // (the per-head norm reduces over a wave: one head per wave; a packed row has two)
    let h_ok = [1, 16, 32, 64].contains(&h) && !(packed && h == 1) && !(packed && rms);
    h_ok.then_some(RotSpec { dtype, h, rms, invrope, packed, nt, r })
}

pub fn rotate_quant_by_name(name: &str) -> Option<Function> {
    rotate_quant_spec(name).map(|s| rotate_quant(name, s))
}

const D: i64 = 128;

pub fn rotate_quant(name: &str, s: RotSpec) -> Function {
    let h = s.h as i64;
    let pack = if s.packed { 2u32 } else { 1 };
    let geom = if s.packed { RowGeom::row(256, 1) } else { RowGeom::head(D as u32) };
    let layout = ScaleLayout::Natural;
    let cfg = MxCfg::new(s.dtype, layout);
    let cache = if s.nt { CachePolicy::NT } else { CachePolicy::NONE };
    let mut fb = FnBuilder::new(name, ROW_THREADS);
    let b = &mut fb;
    // ---- ABI ----
    let mut ptrs: Vec<&'static str> = vec!["x", "q", "scale"];
    if s.rms {
        ptrs.push("gamma");
    }
    if s.invrope {
        ptrs.push("pos");
        ptrs.push("cos_sin");
    }
    let mut off_of: Vec<(&'static str, u32)> = Vec::new();
    for (i, p) in ptrs.iter().enumerate() {
        b.arg(p, DType::Ptr, 8 * i as u32, 8);
        off_of.push((p, 8 * i as u32));
    }
    let mut next = 8 * ptrs.len() as u32;
    let mut scal: Vec<(&'static str, DType)> = vec![("t", DType::I32)];
    if s.invrope {
        scal.push(("p", DType::I32));
    }
    if s.rms {
        scal.push(("eps", DType::F32));
    }
    let mut soff: Vec<(&'static str, u32)> = Vec::new();
    for (n, t) in scal {
        b.arg(n, t, next, 4);
        soff.push((n, next));
        next += 4;
    }
    let po = |n: &str| off_of.iter().find(|x| x.0 == n).unwrap_or_else(|| panic!("no pointer {n}")).1;
    let so = |n: &str| soff.iter().find(|x| x.0 == n).unwrap_or_else(|| panic!("no scalar {n}")).1;
    // ---- bounds ----
    let q_row = if s.dtype == MxDtype::Fp4E2m1 { D / 2 } else { D };
    let tmax = if s.packed { (i32::MAX as i64) / (2 * D * h) } else { ((i32::MAX as i64) / (2 * D * h)).min(65535) };
    b.ka_range(so("t"), 1, tmax);
    if s.invrope {
        b.sym_range("P", 1, (i32::MAX as i64) / 128);
        b.ka_is(so("p"), Ext::sym("P"));
    }
    if s.packed {
        b.grid_is(0, (Ext::ka(so("t")) * Ext::c(h / 2)).ceil_div(8 * s.r as i64));
    } else {
        b.grid_is(0, Ext::c((h + 7) / 8));
        b.grid_is(1, Ext::ka(so("t")));
    }
    b.arg_tensor("x", Ext::ka(so("t")) * Ext::c(2 * D * h));
    b.arg_tensor("q", Ext::ka(so("t")) * Ext::c(q_row * h));
    b.arg_tensor("scale", Ext::ka(so("t")) * Ext::c(h * (D / 32)));
    if s.rms {
        b.arg_tensor("gamma", Ext::c(2 * D));
    }
    if s.invrope {
        b.arg_tensor("pos", Ext::ka(so("t")) * Ext::c(4));
        b.arg_tensor("cos_sin", Ext::sym("P") * Ext::c(128));
    }
    // ---- glue ----
    let ptr = |b: &mut FnBuilder, n: &str| b.let_(Op::KernargPtr { offset: po(n) });
    let (p_x, p_q, p_s) = (ptr(b, "x"), ptr(b, "q"), ptr(b, "scale"));
    let t_v = b.let_(Op::KernargI32 { offset: so("t") });
    let m_rows = if s.packed { b.bind_i32(ev(t_v) * (s.h / 2) as i32) } else { b.bind_i32(ev(t_v) * s.h as i32) };
    let m_rows = b.read_first_lane(m_rows);
    let cx0 = if s.packed { RowCtx::row_mode(b, geom, m_rows) } else { RowCtx::head_mode(b, geom, s.h, m_rows) };
    let cxs: Vec<RowCtx> = (0..s.r).map(|i| if s.r == 1 { cx0 } else { cx0.row_group(b, s.r, i) }).collect();
    let row_bytes = if s.packed { 2 * D * 2 } else { 2 * D };
    let r_x = {
        let v = b.bind_i32(ev(m_rows) * row_bytes as i32);
        let v = b.read_first_lane(v);
        b.buffer_desc_dyn(p_x, v)
    };
    let qb = if s.packed { 2 * q_row } else { q_row };
    let r_q = {
        let v = b.bind_i32(ev(m_rows) * qb as i32);
        let v = b.read_first_lane(v);
        b.buffer_desc_dyn(p_q, v)
    };
    let sb = if s.packed { 2 * (D / 32) } else { D / 32 };
    let r_s = {
        let v = b.bind_i32(ev(m_rows) * sb as i32);
        let v = b.read_first_lane(v);
        b.buffer_desc_dyn(p_s, v)
    };
    let eps = s.rms.then(|| b.let_(Op::KernargF32 { offset: so("eps") }));
    let r_g = s.rms.then(|| {
        let p_g = ptr(b, "gamma");
        b.buffer_desc(p_g, (2 * D) as u32)
    });
    let dst = MxDst { q: r_q, s: r_s };
    // ---- stages: every slot's loads first (independent), then one woven phase per slot ----
    let gamma = r_g.map(|r_g| {
        let (ld, gamma) = row_load_bf16_stage(b, &cx0, "gamma", RowSrc::Buffer { rsrc: r_g }, 0, 0, CachePolicy::NONE);
        ld.emit(b);
        gamma
    });
    // the token positions: SCALAR loads (`s_load_b32`: the scalar-cache path) of every group of slots that shares a token, ALL issued ahead of the row loads (their latency overlaps the row loads' and
    // nothing waits for them but the cos / sin loads below)
    let rope_pre = s.invrope.then(|| {
        let p_pos = ptr(b, "pos");
        // the slots that share a token share ONE position load and ONE cos / sin row load: a packed CTA covers the rows `bx 8 R + 8 i + wave` (`H / 2` rows per token), so when its `8 R` rows
        // are a multiple of `H / 2` the token of slot `i` depends on `(8 i) / (H / 2)` alone (the `R` slots of a wave hit `ceil(8 R / (H / 2))` tokens: 2 at `H = 64, R = 8`); the head form has
        // one token per CTA. Otherwise every slot loads its own.
        let rows_per_tok = (s.h / 2) as usize;
        let share = !s.packed || (8 * s.r as usize) % rows_per_tok == 0;
        let group_of = move |i: usize| if !s.packed { 0 } else if share { (8 * i) / rows_per_tok } else { i };
        let n_groups = (0..cxs.len()).map(group_of).max().unwrap_or(0) + 1;
        let leader: Vec<usize> = (0..n_groups).map(|g| (0..cxs.len()).find(|&i| group_of(i) == g).expect("group")).collect();
        let t_m1 = b.bind_i32(ev(t_v) - 1);
        let pus: Vec<ValueId> = leader
            .iter()
            .map(|&i| {
                let cx = &cxs[i];
                // the token of this wave: grid y (head form) / row / (H / 2) (the packed rows of a token are consecutive)
                let tok = if s.packed { b.bind_i32(ev(cx.row).lshr((s.h / 2).trailing_zeros() as i32)) } else { cx.token };
                let tok = b.read_first_lane(tok);
                // (the rows of the grid's last CTA past the tensor: their token is clamped into the position array; their stores are dropped by the descriptors)
                let tok = b.let_(Op::MinI32(Opnd::Val(tok), Opnd::Val(t_m1)));
                let toff = b.bind_i32(ev(tok) << 2);
                let pp = b.let_(Op::PtrAdd { base: Opnd::Val(p_pos), byte_off: Opnd::Val(toff) });
                b.let_(Op::LoadScalar { base: Opnd::Val(pp), byte_off: 0 })
            })
            .collect();
        (leader, pus, group_of)
    });
    let steps = geom.steps();
    // the cos / sin rows of every group (vector loads) are issued BEHIND the first `LEAD` slots' row loads and AHEAD of the later slots': the load counter retires in order, so a table behind ALL the row
    // loads would make the first slot wait for every row of the wave (no overlap of the slots' math with the later loads), while a table ahead of every row load would make the row loads wait for the
    // position `s_load`. A later group's table sits one slot before its first slot.
    const LEAD: usize = 2;
    let rope_tabs = rope_pre.map(|(leader, pus, group_of)| {
        let p_cs = ptr(b, "cos_sin");
        let p_v = b.let_(Op::KernargI32 { offset: so("p") });
        let r_cs = {
            let v = b.bind_i32(ev(p_v) * 128);
            let v = b.read_first_lane(v);
            b.buffer_desc_dyn(p_cs, v)
        };
        (leader, pus, group_of, r_cs)
    });
    let rcfg = RopeCfg::new(RopeStyle::Neox, 64, 64);
    let mut tabs: Vec<Option<(ValueId, RopeTabRaw)>> = vec![None; rope_tabs.as_ref().map_or(0, |t| t.0.len())];
    let mut xs = Vec::new();
    for (i, cx) in cxs.iter().enumerate() {
        if let Some((leader, pus, group_of, r_cs)) = &rope_tabs {
            // the groups whose table is due before the row load of slot `i`
            for g in 0..leader.len() {
                let due = if g == 0 { LEAD } else { leader[g].saturating_sub(1).max(LEAD) };
                if tabs[g].is_none() && i == due {
                    let pos = b.bitcast_i32(pus[g]);
                    tabs[g] = Some((pos, rope_tab_issue(b, &cxs[leader[g]], rcfg, *r_cs, pos, pack)));
                }
            }
            let _ = group_of;
        }
        let (ld, x) = row_load_bf16_stage(b, cx, &format!("x{i}"), RowSrc::Buffer { rsrc: r_x }, row_bytes, 0, cache);
        ld.emit(b);
        xs.push(x);
    }
    // (a group not yet loaded: fewer slots than the lead)
    if let Some((leader, pus, _, r_cs)) = &rope_tabs {
        for g in 0..leader.len() {
            if tabs[g].is_none() {
                let pos = b.bitcast_i32(pus[g]);
                tabs[g] = Some((pos, rope_tab_issue(b, &cxs[leader[g]], rcfg, *r_cs, pos, pack)));
            }
        }
    }
    // the factors are built only now, behind every row load of the wave
    let rope: Option<Vec<(ValueId, ValueId, RopeTab)>> = rope_tabs.map(|(leader, _, group_of, r_cs)| {
        let built: Vec<(ValueId, RopeTab)> = (0..leader.len())
            .map(|g| {
                let (pos, raw) = tabs[g].expect("table");
                (pos, rope_tab_finish(b, &cxs[leader[g]], rcfg, raw, true))
            })
            .collect();
        (0..cxs.len()).map(|i| (built[group_of(i)].0, r_cs, built[group_of(i)].1.clone())).collect()
    });
    let wsigns = wht32_signs(b, cx0.lane.lane);
    for (i, cx) in cxs.iter().enumerate() {
        let x = &xs[i];
        let mut insts = Vec::new();
        let mut spec: Vec<(usize, usize, usize)> = Vec::new();
        // the f32 row ahead of the rotation: the widened input or the normalised row
        let mut y: RowF32 = if let Some(gamma) = &gamma {
            // (per-head norm: the stage reduces over the wave: one head per wave in the head form)
            assert!(!s.packed, "rotate_quant: the per-head RMSNorm is a one-head-per-wave stage");
            let (red, inv) = rms_sumsq_stage(b, cx, x, eps.unwrap(), 1.0 / D as f32, None, "");
            red.emit(b);
            let (sc, y) = rms_scale_stage(b, cx, x, gamma, &inv, false, "");
            spec.push((0, 0, steps));
            insts.push(sc);
            y
        } else {
            let (wd, y) = widen_bf16_stage(b, cx, x, false);
            spec.push((0, 0, steps));
            insts.push(wd);
            y
        };
        if let Some(rp) = &rope {
            let (pos, r_cs, tab) = rp[i].clone();
            let rcfg = RopeCfg::new(RopeStyle::Neox, 64, 64);
            let (rpi, z, step) = rope_stage_tab(b, cx, &y, rcfg, r_cs, pos, Some(&tab), false, true, pack);
            spec.push((0, step, 1));
            insts.push(rpi);
            y = z;
        }
        let (wh, w) = wht32_stage_signs(b, cx, &y, false, &wsigns, true);
        spec.push((0, 0, steps));
        insts.push(wh);
        let (q, mx) = mx_quant_stage(b, cx, &MxIn::F32(w), cfg, false);
        spec.push(step_spec(&q, steps));
        insts.push(q);
        let st = mx_store_stage(b, cx, &mx, dst, cfg, cache, false);
        spec.push(step_spec(&st, steps));
        insts.push(st);
        let (wv, _) = compose(&format!("rotate_quant{i}"), insts);
        wv.hoist_consts().order(step_order(&spec)).emit(b);
    }
    fb.finish()
}

#[allow(dead_code)]
fn _unused(_: Opnd) {}
