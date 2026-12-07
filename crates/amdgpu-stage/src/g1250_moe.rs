//! The composable gfx1250 MoE stage library (docs/g1250-moe-mhc.md): wave32 stage builders for the DSv4 expert gate (#14), the route alignment
//! scatter (#15), the grouped expert GEMMs (#16 stage 1 with the clamped SwiGLU fused into the accumulators, #17 stage 2 with the routing-weight
//! scale and the scatter / atomic combine) and the weighted combine (`moe_gather_reduce`).
//!
//! Every builder returns a [`StageInst`] (its emission units and boundary contract) plus the values it produces, so the kernel
//! (`amdgpu_kernels::moe::g1250`) emits the stages one after the other (a `Node::Stage` region each, checked by GV-STAGE where a contract is
//! declared) exactly like the row stages of [`crate::g1250_rows`], whose Q / M stages (`mx_quant_stage`, `mx_store_stage`, `row_load_bf16_stage`)
//! and the GEMM stages of [`crate::gemm::tdm_mx`] (`mainloop_stage`, `epi_gather_stage`, `mx_quant_stage`, `mx_store_stage`) are reused unchanged.
//!
//! The gate (wave32): a row is spread over `G` consecutive lanes (`G` = 16: the lane holds `E / G` experts, `2` rows per wave); every selection
//! round is a DPP group all-reduce ([`group_allreduce_w`]). Ties go to the lowest expert index. Offsets of out-of-range rows are masked past the
//! descriptor (`OOB`): loads return zero, stores are dropped.

use amdgpu_dsl::{I32, AtomicOp, BinOp, CachePolicy, CmpPred, CmpTy, DType, DppAluOp, Ext, FnBuilder, MemTy, Op, Opnd, StageContract, StageVal, TriOp, UnOp, ValueId};
use amdgpu_tile::prims::{act, bf16x8_to_f32, Act};
use amdgpu_tile::tileop::{group_allreduce_w, quad_allreduce_w32};
use amdgpu_tile::{ev, Lane, Shared};

use crate::g1250_rows::{pack_bf16x8, OOB};
use crate::gemm::tdm_mx::{contract as tdm_contract, row_delta, sval as tdm_sval, table_acc, table_rows, EpiLanes, GemmRows, MxGemmCfg};
use crate::stage::{Prim, StageInst};
use crate::weave::Units;

/// Threads of a gate CTA: 8 wave32.
pub const GATE_THREADS: u32 = 256;

fn fsel(b: &mut FnBuilder, c: ValueId, x: ValueId, y: ValueId) -> ValueId {
    b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(c), a: Opnd::Val(x), b: Opnd::Val(y) })
}
fn isel(b: &mut FnBuilder, c: ValueId, x: ValueId, y: ValueId) -> ValueId {
    b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(c), a: Opnd::Val(x), b: Opnd::Val(y) })
}

fn contract_in(live_in: Vec<StageVal>) -> StageContract {
    StageContract { live_in, barrier_phase: StageContract::ANY_PHASE, roles: vec!["all".to_string()], ..Default::default() }
}

fn contract() -> StageContract {
    contract_in(Vec::new())
}

// ------------------------------------------------------------------------------------------------------------------------------ #14 the gate

/// How the gate turns a logit into the routing score.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateMode {
    /// DSv4: `s = sqrt(softplus(x))`; the selection score is `s + bias[e]` (`dual_bias`: the second bias table `bias_alt` of the rows whose `alt_mask` is set)
    SqrtSoftplus { dual_bias: bool },
    /// DSv3 `noaux_tc`: `s = sigmoid(x)`, group-limited selection (`tg` of the `G` groups survive)
    Sigmoid { tg: u32 },
    /// the 1-wave-per-row grouped gate (`moe_fused_gate_g1250_e256_g8_k8_1w`): `s = sqrt(softplus(x))`, group-limited selection (`tg` of 8 groups of 4 lanes survive)
    SqrtSoftplusGrouped { tg: u32 },
}

/// One gate configuration: `e` experts, `g` lanes per row (the groups of the sigmoid form), `k` selected experts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GateCfg {
    pub e: u32,
    pub g: u32,
    pub k: u32,
    pub mode: GateMode,
}

impl GateCfg {
    /// The sqrt-softplus gate: `E` a multiple of 128 (128 ..= 512), `K` in 1 ..= 8, 16 lanes per row.
    pub fn sqrtsoftplus(e: u32, k: u32, dual_bias: bool) -> Option<GateCfg> {
        let c = GateCfg { e, g: 16, k, mode: GateMode::SqrtSoftplus { dual_bias } };
        (e % 128 == 0 && (128..=512).contains(&e) && (1..=8).contains(&k)).then_some(c)
    }
    /// The grouped sigmoid gate: `G` in {8, 16}, `E / G` a multiple of 8 in 8 ..= 32, `TG` in 1 ..= G, `K` in 1 ..= min(8, TG E / G).
    pub fn sigmoid(e: u32, g: u32, tg: u32, k: u32) -> Option<GateCfg> {
        let ok = [8, 16].contains(&g) && e % g == 0 && (8..=32).contains(&(e / g)) && (e / g) % 8 == 0 && (1..=g).contains(&tg) && (1..=8).contains(&k) && k <= tg * (e / g);
        ok.then_some(GateCfg { e, g, k, mode: GateMode::Sigmoid { tg } })
    }
    /// Experts per lane.
    pub fn vpt(&self) -> u32 {
        self.e / self.g
    }
    /// Rows per wave32.
    pub fn rows_per_wave(&self) -> u32 {
        32 / self.g
    }
    /// Rows per CTA.
    pub fn rows_per_cta(&self) -> u32 {
        8 * self.rows_per_wave()
    }
    pub fn dual_bias(&self) -> bool {
        matches!(self.mode, GateMode::SqrtSoftplus { dual_bias: true })
    }
    /// The element table (`[t + 256 v]`) of `vals` values per lane: `f(row of the CTA, lane inside the row group, v)` (the layout fingerprint GV-STAGE compares).
    fn table(&self, vals: usize, f: impl Fn(i64, i64, i64) -> i64) -> Vec<i64> {
        let g = self.g as i64;
        let mut t = Vec::with_capacity(GATE_THREADS as usize * vals);
        for v in 0..vals as i64 {
            for th in 0..GATE_THREADS as i64 {
                let (wave, lane) = (th / 32, th % 32);
                t.push(f(wave * self.rows_per_wave() as i64 + lane / g, lane % g, v));
            }
        }
        t
    }
    /// `vals` values per lane of this lane's experts (`v` = the expert position inside the lane's `E / G`; 8 consecutive experts per value for `per`= 8).
    fn expert_table(&self, vals: usize, per: i64) -> Vec<i64> {
        let (e, vpt) = (self.e as i64, self.vpt() as i64);
        self.table(vals, move |r, lg, v| r * e + lg * vpt + v * per)
    }
    /// `vals` values per lane that are the same in the whole row group (`v` = the round / the flag).
    fn row_table(&self, vals: usize) -> Vec<i64> {
        let k = self.k as i64;
        self.table(vals, move |r, _lg, v| r * k + v)
    }
}

fn sval(name: &str, values: Vec<ValueId>, bits: u32, table: Vec<i64>) -> StageVal {
    StageVal { name: name.into(), values, table, elem_bits: bits, storage: "vgpr".into(), layout: String::new() }
}

/// The per-lane coordinates of a gate kernel.
#[derive(Clone, Copy, Debug)]
pub struct GateCtx {
    pub cfg: GateCfg,
    /// the lane inside its row group (`lane & (G - 1)`)
    pub lg: ValueId,
    pub row: ValueId,
    pub row_ok: ValueId,
}

impl GateCtx {
    pub fn new(b: &mut FnBuilder, cfg: GateCfg, m: ValueId) -> GateCtx {
        let lane = Lane::new_w(b, 32);
        let bx = b.let_(Op::WorkgroupIdX);
        let g = cfg.g as i32;
        let lg = b.bind_i32(lane.lane() & (g - 1));
        let rw = b.bind_i32(lane.lane().lshr(g.trailing_zeros() as i32));
        let row = b.bind_i32(ev(bx) * cfg.rows_per_cta() as i32 + lane.wave() * cfg.rows_per_wave() as i32 + ev(rw));
        let row_ok = b.cmp(CmpPred::Lt, CmpTy::I32, row, m);
        GateCtx { cfg, lg, row, row_ok }
    }
}

/// The loaded gate operands of a lane: the logits and the bias chunks (8 bf16 = one `Frag4` each).
#[derive(Clone, Debug)]
pub struct GateLoad {
    pub x: Vec<ValueId>,
    pub bias: Vec<ValueId>,
    pub bias_alt: Vec<ValueId>,
    /// the row's `alt_mask` dword (dual bias only)
    pub alt: Option<ValueId>,
    /// the hand-over descriptions (x, bias, [bias_alt, alt])
    pub svs: Vec<StageVal>,
}

/// `moe_gate_load_stage` (M): the lane's `E / G` logits (b128 per 8, streaming) and bias values; the dual-bias form also loads the second table and the
/// row's `alt_mask` dword. Descriptors: `r_s` over `M x E` bf16, `r_b` / `r_ba` over `E` bf16, `r_alt` over `M` i32.
pub fn moe_gate_load_stage(b: &mut FnBuilder, cx: &GateCtx, r_s: ValueId, r_b: ValueId, r_ba: Option<ValueId>, r_alt: Option<ValueId>) -> (StageInst<'static>, GateLoad) {
    let cfg = cx.cfg;
    let vpt = cfg.vpt() as i32;
    let mut u = Units::new();
    let chunks = (vpt / 8) as usize;
    let (_, (base, bbase)) = u.capture(b, "gate.load.setup", |b| {
        let base = b.bind_i32(ev(cx.row) * (2 * cfg.e) as i32 + ev(cx.lg) * (2 * vpt));
        let bbase = b.bind_i32(ev(cx.lg) * (2 * vpt));
        (base, bbase)
    });
    let (mut x, mut bias, mut bias_alt) = (Vec::new(), Vec::new(), Vec::new());
    for c in 0..chunks {
        let (_, (xc, bc, ac)) = u.capture(b, format!("gate.load.{c}"), |b| {
            let o = b.bind_i32(ev(base) + 16 * c as i32);
            let xc = b.buffer_load_c(r_s, Some(Opnd::Val(o)), 0i32, 0, MemTy::B128, CachePolicy::NT);
            let ob = b.bind_i32(ev(bbase) + 16 * c as i32);
            let bc = b.buffer_load_c(r_b, Some(Opnd::Val(ob)), 0i32, 0, MemTy::B128, CachePolicy::NONE);
            let ac = r_ba.map(|ra| b.buffer_load_c(ra, Some(Opnd::Val(ob)), 0i32, 0, MemTy::B128, CachePolicy::NONE));
            (xc, bc, ac)
        });
        x.push(xc);
        bias.push(bc);
        if let Some(a) = ac {
            bias_alt.push(a);
        }
    }
    let alt = r_alt.map(|ra| {
        let (_, a) = u.capture(b, "gate.load.alt", |b| {
            let o = b.bind_i32(ev(cx.row) << 2);
            let f = b.buffer_load_f32(ra, o, 0i32, 0);
            b.bitcast_i32(f)
        });
        a
    });
    let mut svs = vec![sval("x", x.clone(), 128, cfg.expert_table(chunks, 8)), sval("bias", bias.clone(), 128, {
        // the bias table is shared by all rows: the element is the expert alone
        let (vpt, g) = (cfg.vpt() as i64, cfg.g as i64);
        cfg.table(chunks, move |_r, lg, v| (lg % g) * vpt + v * 8)
    })];
    if cfg.dual_bias() {
        let (vpt, g) = (cfg.vpt() as i64, cfg.g as i64);
        svs.push(sval("bias_alt", bias_alt.clone(), 128, cfg.table(chunks, move |_r, lg, v| (lg % g) * vpt + v * 8)));
        svs.push(sval("alt", vec![alt.expect("alt")], 32, cfg.row_table(1)));
    }
    let inst = StageInst::new("move.moe_gate_load_g1250", Prim::M, "gate.load", contract_in(Vec::new()), u).param("e", cfg.e).param("lanes_per_row", cfg.g).param("dual_bias", cfg.dual_bias()).handover({
        let svs = svs.clone();
        move |_b| (svs.clone(), Vec::new())
    });
    (inst, GateLoad { x, bias, bias_alt, alt, svs })
}

/// The routing scores of a lane: `s[i]` (the weight basis) and `bi[i] = s[i] + bias` (the selection score) of its `E / G` experts.
#[derive(Clone, Debug)]
pub struct GateScores {
    pub s: Vec<ValueId>,
    pub bi: Vec<ValueId>,
    pub sv_s: StageVal,
    pub sv_bi: StageVal,
}

/// `moe_gate_score_stage` (E): `sqrtsoftplus`: `sp = x > 20 ? x : ln 2 log2(1 + 2^(x log2 e))` (overflow-safe), `s = sqrt(max(sp, 0))`; `sigmoid`: `s = 1 / (1 + 2^(-x log2 e))`; a NaN
/// logit scores 0. `bi = s + bias` (the dual-bias form picks `bias_alt` for the rows whose mask is set).
pub fn moe_gate_score_stage(b: &mut FnBuilder, cx: &GateCtx, ld: &GateLoad) -> (StageInst<'static>, GateScores) {
    let cfg = cx.cfg;
    let mut u = Units::new();
    let chunks = ld.x.len();
    let (mut s, mut bi) = (Vec::new(), Vec::new());
    for c in 0..chunks {
        let (_, (sc, bc)) = u.capture(b, format!("gate.score.{c}"), |b| {
            let xf = bf16x8_to_f32(b, ld.x[c]);
            let bf = bf16x8_to_f32(b, ld.bias[c]);
            let baf = if cfg.dual_bias() { Some(bf16x8_to_f32(b, ld.bias_alt[c])) } else { None };
            let alt = ld.alt.map(|a| b.cmp(CmpPred::Ne, CmpTy::I32, a, 0));
            let zero = b.c_f32(0.0);
            let one = b.c_f32(1.0);
            let (mut sv, mut bv) = (Vec::new(), Vec::new());
            for q in 0..8 {
                let x = xf[q];
                let sg = match cfg.mode {
                    GateMode::SqrtSoftplus { .. } | GateMode::SqrtSoftplusGrouped { .. } => {
                        let log2e = b.c_f32(std::f32::consts::LOG2_E);
                        let ln2 = b.c_f32(std::f32::consts::LN_2);
                        let big = b.c_f32(20.0);
                        let t = b.mul_f32(x, log2e);
                        let ex = b.exp2_f32(t);
                        let d = b.add_f32(ex, one);
                        let l2 = b.log2_f32(d);
                        let sp = b.mul_f32(l2, ln2);
                        let is_big = b.cmp(CmpPred::Gt, CmpTy::F32, x, big);
                        let sp = fsel(b, is_big, x, sp);
                        let sp = b.max_f32(sp, zero);
                        b.un(UnOp::SqrtF32, sp)
                    }
                    GateMode::Sigmoid { .. } => {
                        let neg_log2e = b.c_f32(-std::f32::consts::LOG2_E);
                        let t = b.mul_f32(x, neg_log2e);
                        let ex = b.exp2_f32(t);
                        let d = b.add_f32(ex, one);
                        b.rcp_f32(d)
                    }
                };
                // a NaN logit scores 0: sigmoid is >= 0, so `max(s, 0)` (the non-NaN operand wins) is one instruction; the sqrt form keeps the compare + select
                let sg = if matches!(cfg.mode, GateMode::Sigmoid { .. }) {
                    b.max_f32(sg, zero)
                } else {
                    let isnum = b.cmp(CmpPred::Eq, CmpTy::F32, x, x);
                    fsel(b, isnum, sg, zero)
                };
                let bias = match (&baf, alt) {
                    (Some(ba), Some(alt)) => fsel(b, alt, ba[q], bf[q]),
                    _ => bf[q],
                };
                sv.push(sg);
                bv.push(b.add_f32(sg, bias));
            }
            (sv, bv)
        });
        s.extend(sc);
        bi.extend(bc);
    }
    let name = match cfg.mode {
        GateMode::SqrtSoftplus { .. } | GateMode::SqrtSoftplusGrouped { .. } => "sqrtsoftplus",
        GateMode::Sigmoid { .. } => "sigmoid",
    };
    let vpt = cfg.vpt() as usize;
    let (sv_s, sv_bi) = (sval("s", s.clone(), 32, cfg.expert_table(vpt, 1)), sval("bi", bi.clone(), 32, cfg.expert_table(vpt, 1)));
    let mut live_in: Vec<StageVal> = ld.svs.clone();
    live_in.shrink_to_fit();
    let inst = StageInst::new("map.moe_gate_score_g1250", Prim::E, "gate.score", contract_in(live_in), u).param("score", name).handover({
        let (a, c) = (sv_s.clone(), sv_bi.clone());
        move |_b| (vec![a.clone(), c.clone()], Vec::new())
    });
    (inst, GateScores { s, bi, sv_s, sv_bi })
}

/// The groups the sigmoid gate drops: a flag per lane (1 = this lane's group is excluded).
#[derive(Clone, Debug)]
pub struct GateExcl {
    pub flag: ValueId,
    pub sv: StageVal,
}

/// `moe_gate_group_mask_stage` (S, sigmoid only): the group score is the sum of the group's two largest selection scores; the `G - TG` lowest groups (lowest group index first on ties)
/// are excluded.
pub fn moe_gate_group_mask_stage(b: &mut FnBuilder, cx: &GateCtx, sc: &GateScores) -> (StageInst<'static>, GateExcl) {
    let cfg = cx.cfg;
    let GateMode::Sigmoid { tg } = cfg.mode else { panic!("group_mask_stage: the sigmoid gate only") };
    let g = cfg.g;
    let mut u = Units::new();
    let (_, excl) = u.capture(b, "gate.group_mask", |b| {
        let flt_max = b.c_f32(3.402_823_5e38);
        let neg_flt_max = b.c_f32(-3.402_823_5e38);
        let (mut m1, mut m2) = (neg_flt_max, neg_flt_max);
        for &v in &sc.bi {
            let gt1 = b.cmp(CmpPred::Gt, CmpTy::F32, v, m1);
            let gt2 = b.cmp(CmpPred::Gt, CmpTy::F32, v, m2);
            let alt = fsel(b, gt2, v, m2);
            m2 = fsel(b, gt1, m1, alt);
            m1 = fsel(b, gt1, v, m1);
        }
        let gscore = b.add_f32(m1, m2);
        let big = b.c_i32(i32::MAX);
        let mut excl = b.c_i32(0);
        for _ in 0..(g - tg) {
            let one_i = b.c_i32(1);
            let is_ex = b.cmp(CmpPred::Ne, CmpTy::I32, excl, 0);
            let cur = fsel(b, is_ex, flt_max, gscore);
            let mn = group_allreduce_w(b, 32, g, DppAluOp::MinF32, cur);
            let at_min = b.cmp(CmpPred::Eq, CmpTy::F32, cur, mn);
            let key = isel(b, at_min, cx.lg, big);
            let chosen = group_allreduce_w(b, 32, g, DppAluOp::MinI32, key);
            let hit = b.cmp(CmpPred::Eq, CmpTy::I32, cx.lg, chosen);
            excl = isel(b, hit, one_i, excl);
        }
        excl
    });
    // (one flag per lane: its group's)
    let gg = cfg.g as i64;
    let sv = sval("excl", vec![excl], 32, cfg.table(1, move |r, lg, _| r * gg + lg));
    let inst = StageInst::new("select.moe_gate_group_mask_g1250", Prim::S, "gate.group_mask", contract_in(vec![sc.sv_bi.clone()]), u).param("g", g).param("tg", tg).handover({
        let sv = sv.clone();
        move |_b| (vec![sv.clone()], Vec::new())
    });
    (inst, GateExcl { flag: excl, sv })
}

/// The selected experts: per round `k` the expert id (an i32, the same in the whole group) and the selected expert's `s`.
#[derive(Clone, Debug)]
pub struct GateSel {
    pub ids: Vec<ValueId>,
    pub s: Vec<ValueId>,
    pub sv_ids: StageVal,
    pub sv_s: StageVal,
}

/// `moe_gate_topk_stage` (S): `K` rounds; a round takes the largest selection score of the lane's experts, the group all-reduce (`max`) finds the winner value and a `min` all-reduce of the
/// expert index among the lanes holding it picks the LOWEST index on ties; the owner clears the element and the group sum (`add`) hands its `s` to every lane. `excl`: the groups the
/// sigmoid gate dropped contribute nothing.
pub fn moe_gate_topk_stage(b: &mut FnBuilder, cx: &GateCtx, sc: &GateScores, excl: Option<&GateExcl>) -> (StageInst<'static>, GateSel) {
    let cfg = cx.cfg;
    let (vpt, g) = (cfg.vpt() as usize, cfg.g);
    let mut u = Units::new();
    let mut ids = Vec::new();
    let mut ss = Vec::new();
    let mut bi: Vec<ValueId> = sc.bi.clone();
    let (_, (lgv, big, neg_flt_max, zero, excluded)) = u.capture(b, "gate.topk.setup", |b| {
        let lgv = b.bind_i32(ev(cx.lg) * vpt as i32); // the first expert of this lane
        let excluded = excl.map(|e| b.cmp(CmpPred::Ne, CmpTy::I32, e.flag, 0));
        (lgv, b.c_i32(i32::MAX), b.c_f32(-3.402_823_5e38), b.c_f32(0.0), excluded)
    });
    for r in 0..cfg.k {
        let (_, (sel, sv, nbi)) = u.capture(b, format!("gate.topk.{r}"), |b| {
            let mut m = neg_flt_max;
            let mut j = b.c_i32(0);
            for i in 0..vpt {
                let gt = b.cmp(CmpPred::Gt, CmpTy::F32, bi[i], m);
                m = fsel(b, gt, bi[i], m);
                let ic = b.c_i32(i as i32);
                j = isel(b, gt, ic, j);
            }
            if let Some(ex) = excluded {
                m = fsel(b, ex, neg_flt_max, m);
                let zi = b.c_i32(0);
                j = isel(b, ex, zi, j);
            }
            let mx = group_allreduce_w(b, 32, g, DppAluOp::MaxF32, m);
            let exi = b.bind_i32(ev(lgv) + ev(j));
            let at_max = b.cmp(CmpPred::Eq, CmpTy::F32, m, mx);
            let key = isel(b, at_max, exi, big);
            let sel = group_allreduce_w(b, 32, g, DppAluOp::MinI32, key);
            // the owner lane clears the element and contributes its score
            let tgt = b.bind_i32(ev(sel) - ev(lgv));
            let mut acc = zero;
            let mut nbi = Vec::with_capacity(vpt);
            for i in 0..vpt {
                let hit = b.cmp(CmpPred::Eq, CmpTy::I32, tgt, i as i32);
                acc = fsel(b, hit, sc.s[i], acc);
                nbi.push(fsel(b, hit, neg_flt_max, bi[i]));
            }
            let sv = group_allreduce_w(b, 32, g, DppAluOp::AddF32, acc);
            (sel, sv, nbi)
        });
        bi = nbi;
        ids.push(sel);
        ss.push(sv);
    }
    let k = cfg.k as usize;
    let (sv_ids, sv_s) = (sval("ids", ids.clone(), 32, cfg.row_table(k)), sval("sel_s", ss.clone(), 32, cfg.row_table(k)));
    let mut live_in = vec![sc.sv_s.clone(), sc.sv_bi.clone()];
    if let Some(e) = excl {
        live_in.push(e.sv.clone());
    }
    let inst = StageInst::new("select.moe_gate_topk_g1250", Prim::S, "gate.topk", contract_in(live_in), u).param("k", cfg.k).param("group", g).param("tie", "lowest_index").handover({
        let (a, c) = (sv_ids.clone(), sv_s.clone());
        move |_b| (vec![a.clone(), c.clone()], Vec::new())
    });
    (inst, GateSel { ids, s: ss, sv_ids, sv_s })
}

/// `moe_gate_store_stage` (M): the renormalised weights `w = routed_scale * s / sum(s over the chosen)` (the sum clamped away from zero) and the ids, written as `topk_weights f32 [M, K]` /
/// `topk_ids i32 [M, K]`: lane `lg` of a row's group stores the entries `k = lg (+ G t)`; entries past `K` and rows past `M` are masked.
pub fn moe_gate_store_stage(b: &mut FnBuilder, cx: &GateCtx, sel: &GateSel, routed_scale: ValueId, r_w: ValueId, r_i: ValueId) -> StageInst<'static> {
    let cfg = cx.cfg;
    let (k, g) = (cfg.k as i32, cfg.g as i32);
    let mut u = Units::new();
    u.capture(b, "gate.store", |b| {
        let zero = b.c_f32(0.0);
        let mut sum = zero;
        for &v in &sel.s {
            sum = b.add_f32(sum, v);
        }
        let tiny = b.c_f32(1.0e-20);
        let sum = b.max_f32(sum, tiny);
        let rs = b.rcp_f32(sum);
        let scale = b.mul_f32(rs, routed_scale);
        let ws: Vec<ValueId> = sel.s.iter().map(|&v| b.mul_f32(v, scale)).collect();
        let oob = b.c_i32(OOB);
        for t in 0..((k + g - 1) / g) {
            let kk = b.bind_i32(ev(cx.lg) + t * g);
            let mut wv = zero;
            let mut iv = b.c_i32(0);
            for q in 0..k as usize {
                let hit = b.cmp(CmpPred::Eq, CmpTy::I32, kk, q as i32);
                wv = fsel(b, hit, ws[q], wv);
                iv = isel(b, hit, sel.ids[q], iv);
            }
            let off = b.bind_i32(ev(cx.row) * (4 * k) + (ev(kk) << 2));
            let kk_ok = b.cmp(CmpPred::Lt, CmpTy::I32, kk, k);
            let o1 = isel(b, kk_ok, off, oob);
            let o2 = isel(b, cx.row_ok, o1, oob);
            b.buffer_store_f32(r_w, o2, 0i32, 0, wv);
            let ivf = b.bitcast_f32(iv);
            b.buffer_store_f32(r_i, o2, 0i32, 0, ivf);
        }
    });
    StageInst::new("move.moe_gate_store_g1250", Prim::M, "gate.store", contract_in(vec![sel.sv_ids.clone(), sel.sv_s.clone()]), u).param("k", cfg.k).param("norm", "routed_scale * s / sum(s)")
}

// ------------------------------------------------------------------------------------------------------------------------------ #14 the 1-wave-per-row grouped gate

/// Rows per CTA of the 1-wave gate: `_r8` = 8 waves (8 rows), the base form 1 wave (1 row).
pub const GATE1W_THREADS_R8: u32 = 256;
pub const GATE1W_THREADS_R1: u32 = 32;

impl GateCfg {
    /// The 1-wave-per-row grouped gate: `E = 256`, 8 groups of 32 experts = 4 consecutive lanes (one DPP quad) each, 8 experts (one `b128` of the logits and one of the bias) per lane, `TG = 4` kept
    /// groups, `K = 8`. `sigmoid`: the DSv3 `noaux_tc` score (`1 / (1 + e^-x)`), else the DSv4 `sqrt(softplus)` score.
    pub fn fast_1w(sigmoid: bool) -> GateCfg {
        GateCfg { e: 256, g: 32, k: 8, mode: if sigmoid { GateMode::Sigmoid { tg: 4 } } else { GateMode::SqrtSoftplusGrouped { tg: 4 } } }
    }
    /// The kept groups of a 1-wave gate.
    pub fn tg_1w(&self) -> u32 {
        match self.mode {
            GateMode::Sigmoid { tg } | GateMode::SqrtSoftplusGrouped { tg } => tg,
            GateMode::SqrtSoftplus { .. } => panic!("tg_1w: a grouped gate"),
        }
    }
}

impl GateCtx {
    /// The 1-wave form: lane = the lane of the wave (`lg`), wave `w` of the CTA = row `blockIdx.x * rows_per_cta + w` (`rows_per_cta` 1 or 8).
    pub fn new_1w(b: &mut FnBuilder, cfg: GateCfg, m: ValueId, rows_per_cta: u32) -> GateCtx {
        assert_eq!(cfg.g, 32, "the 1-wave gate: 32 lanes per row");
        let lane = Lane::new_w(b, 32);
        let bx = b.let_(Op::WorkgroupIdX);
        let lg = b.bind_i32(lane.lane());
        let row = b.bind_i32(ev(bx) * rows_per_cta as i32 + lane.wave());
        let row_ok = b.cmp(CmpPred::Lt, CmpTy::I32, row, m);
        GateCtx { cfg, lg, row, row_ok }
    }
}

fn fmax(b: &mut FnBuilder, x: ValueId, y: ValueId) -> ValueId {
    b.max_f32(x, y)
}
fn fmin(b: &mut FnBuilder, x: ValueId, y: ValueId) -> ValueId {
    b.bin(amdgpu_dsl::BinOp::MinF32, x, y)
}

/// The two largest of the union of two (largest, second) pairs (a multiset: an equal value counts twice).
fn top2_merge(b: &mut FnBuilder, a: (ValueId, ValueId), c: (ValueId, ValueId)) -> (ValueId, ValueId) {
    let m0 = fmax(b, a.0, c.0);
    let lo = fmin(b, a.0, c.0);
    let hi = fmax(b, a.1, c.1);
    (m0, fmax(b, lo, hi))
}

/// `moe_gate1w_group_mask_stage` (S): the group score = the sum of the two largest selection scores of the group's 32 experts = of its 4 lanes. Every lane sorts its 8 values into (largest, second)
/// with a tournament (4 pair sorts + 3 merges), the 4 lanes of a quad merge their pairs with TWO `quad_perm` DPP exchanges (`[1,0,3,2]`, `[2,3,0,1]`: no LDS, no cross-quad traffic), so that the quad holds
/// its group score. The `8 - TG` lowest groups (the lowest group index first on ties, as the reference) are then excluded one per round with a min all-reduce over the 8 quads (`row_xmask` 4 / 8 and
/// `v_permlane_xor_b32` 16). The flag (1 = excluded) is the same in the 4 lanes of a group.
pub fn moe_gate1w_group_mask_stage(b: &mut FnBuilder, cx: &GateCtx, sc: &GateScores) -> (StageInst<'static>, GateExcl) {
    let cfg = cx.cfg;
    let tg = cfg.tg_1w();
    assert_eq!((cfg.e, cfg.g, sc.bi.len()), (256, 32, 8));
    let mut u = Units::new();
    let (_, excl) = u.capture(b, "gate1w.group_mask", |b| {
        // the lane's (largest, second): 4 sorted pairs, merged twice
        let mut pairs: Vec<(ValueId, ValueId)> = (0..4).map(|p| (fmax(b, sc.bi[2 * p], sc.bi[2 * p + 1]), fmin(b, sc.bi[2 * p], sc.bi[2 * p + 1]))).collect();
        while pairs.len() > 1 {
            pairs = pairs.chunks(2).map(|c| top2_merge(b, c[0], c[1])).collect();
        }
        let (mut v0, mut v1) = pairs[0];
        // the quad exchanges: after both, every lane of the quad holds the group's two largest
        for perm in [[1u8, 0, 3, 2], [2, 3, 0, 1]] {
            let p0 = b.dpp_quad_perm(v0, perm);
            let p0 = b.bitcast_f32(p0);
            let p1 = b.dpp_quad_perm(v1, perm);
            let p1 = b.bitcast_f32(p1);
            (v0, v1) = top2_merge(b, (v0, v1), (p0, p1));
        }
        let gscore = b.add_f32(v0, v1);
        let grp = b.bind_i32(ev(cx.lg).lshr(2));
        let flt_max = b.c_f32(3.402_823_5e38);
        let big = b.c_i32(i32::MAX);
        let one_i = b.c_i32(1);
        let mut excl = b.c_i32(0);
        for _ in 0..(8 - tg) {
            let is_ex = b.cmp(CmpPred::Ne, CmpTy::I32, excl, 0);
            let cur = fsel(b, is_ex, flt_max, gscore);
            let mn = quad_allreduce_w32(b, DppAluOp::MinF32, cur);
            let at_min = b.cmp(CmpPred::Eq, CmpTy::F32, cur, mn);
            let key = isel(b, at_min, grp, big);
            let chosen = quad_allreduce_w32(b, DppAluOp::MinI32, key);
            let hit = b.cmp(CmpPred::Eq, CmpTy::I32, grp, chosen);
            excl = isel(b, hit, one_i, excl);
        }
        excl
    });
    let sv = sval("excl", vec![excl], 32, cfg.table(1, |r, lg, _| r * 8 + lg / 4));
    let inst = StageInst::new("select.moe_gate1w_group_mask_g1250", Prim::S, "gate1w.group_mask", contract_in(vec![sc.sv_bi.clone()]), u).param("groups", 8).param("tg", tg).param("exchange", "quad_perm x2 + row_xmask / permlane_xor").handover({
        let sv = sv.clone();
        move |_b| (vec![sv.clone()], Vec::new())
    });
    (inst, GateExcl { flag: excl, sv })
}

/// The selection of the 1-wave gate: per round `r` the expert id (uniform in the wave), whether this lane owns it, and the owner's score `s` (0 in every other lane).
#[derive(Clone, Debug)]
pub struct GateSel1w {
    pub ids: Vec<ValueId>,
    pub own: Vec<ValueId>,
    pub s: Vec<ValueId>,
    pub sv_ids: StageVal,
    pub sv_s: StageVal,
    pub sv_own: StageVal,
}

/// `moe_gate1w_topk_stage` (S): `K` rounds over the lane's 8 selection scores (the excluded groups at `-FLT_MAX`): a tournament finds the lane's largest and its first index, ONE max all-reduce over the
/// wave (`quad_perm` x2, `row_ror` 4 / 8, `v_permlane_xor_b32` 16) gives the winner value, a min all-reduce of the expert index among the lanes that hold it picks the LOWEST index on ties (no
/// third reduction: the owner lane keeps its own score `s` and the weights are normalised by ONE add all-reduce of the owners' scores at the end). Zero LDS, zero barriers.
pub fn moe_gate1w_topk_stage(b: &mut FnBuilder, cx: &GateCtx, sc: &GateScores, excl: &GateExcl) -> (StageInst<'static>, GateSel1w) {
    let cfg = cx.cfg;
    assert_eq!((cfg.e, cfg.g, cfg.k, sc.bi.len()), (256, 32, 8, 8));
    let mut u = Units::new();
    let (_, (lane8, big, neg, zero, excluded)) = u.capture(b, "gate1w.topk.setup", |b| {
        let lane8 = b.bind_i32(ev(cx.lg) << 3);
        let excluded = b.cmp(CmpPred::Ne, CmpTy::I32, excl.flag, 0);
        (lane8, b.c_i32(i32::MAX), b.c_f32(-3.402_823_5e38), b.c_f32(0.0), excluded)
    });
    let (_, mut bi) = u.capture(b, "gate1w.topk.mask", |b| sc.bi.iter().map(|&v| fsel(b, excluded, neg, v)).collect::<Vec<ValueId>>());
    let (mut ids, mut own, mut ss) = (Vec::new(), Vec::new(), Vec::new());
    for r in 0..cfg.k {
        let (_, (sel, ow, acc, nbi)) = u.capture(b, format!("gate1w.topk.{r}"), |b| {
            // the lane's largest and its lowest index: 4 pair, 2 pair, 1 final comparison (the left wins ties: the lower index)
            let mut lv: Vec<(ValueId, ValueId)> = Vec::new();
            for i in 0..8 {
                let ic = b.c_i32(i);
                lv.push((bi[i as usize], ic));
            }
            while lv.len() > 1 {
                lv = lv
                    .chunks(2)
                    .map(|c| {
                        let gt = b.cmp(CmpPred::Gt, CmpTy::F32, c[1].0, c[0].0);
                        (fsel(b, gt, c[1].0, c[0].0), isel(b, gt, c[1].1, c[0].1))
                    })
                    .collect();
            }
            let (m, j) = lv[0];
            let mx = group_allreduce_w(b, 32, 32, DppAluOp::MaxF32, m);
            let exi = b.bind_i32(ev(lane8) + ev(j));
            let at_max = b.cmp(CmpPred::Eq, CmpTy::F32, m, mx);
            let key = isel(b, at_max, exi, big);
            let sel = group_allreduce_w(b, 32, 32, DppAluOp::MinI32, key);
            // the owner lane (expert in [8 lane, 8 lane + 8)) clears the element and keeps its score
            let tgt = b.bind_i32(ev(sel) - ev(lane8));
            let ow = b.cmp(CmpPred::Lt, CmpTy::U32, tgt, 8);
            let mut acc = zero;
            let mut nbi = Vec::with_capacity(8);
            for i in 0..8usize {
                let hit = b.cmp(CmpPred::Eq, CmpTy::I32, tgt, i as i32);
                acc = fsel(b, hit, sc.s[i], acc);
                nbi.push(fsel(b, hit, neg, bi[i]));
            }
            (sel, ow, acc, nbi)
        });
        bi = nbi;
        ids.push(sel);
        own.push(ow);
        ss.push(acc);
    }
    let k = cfg.k as usize;
    let (sv_ids, sv_s) = (sval("ids", ids.clone(), 32, cfg.row_table(k)), sval("own_s", ss.clone(), 32, cfg.table(k, |r, lg, v| (r * 32 + lg) * 8 + v)));
    let sv_own = sval("own", own.clone(), 32, cfg.table(k, |r, lg, v| (r * 32 + lg) * 8 + v));
    let live_in = vec![sc.sv_s.clone(), sc.sv_bi.clone(), excl.sv.clone()];
    let inst = StageInst::new("select.moe_gate1w_topk_g1250", Prim::S, "gate1w.topk", contract_in(live_in), u).param("k", cfg.k).param("lanes", 32).param("tie", "lowest_index").handover({
        let (a, c, o) = (sv_ids.clone(), sv_s.clone(), sv_own.clone());
        move |_b| (vec![a.clone(), c.clone(), o.clone()], Vec::new())
    });
    (inst, GateSel1w { ids, own, s: ss, sv_ids, sv_s, sv_own })
}

/// `moe_gate1w_store_stage` (M): `w = routed_scale * s / sum(s)` (the sum: the owners' scores added by one add all-reduce, clamped away from zero). The OWNER lane of entry `r` stores its weight and
/// the id at `[row, r]`; every other lane (and every row past `M`) is masked past the descriptor.
pub fn moe_gate1w_store_stage(b: &mut FnBuilder, cx: &GateCtx, sel: &GateSel1w, routed_scale: ValueId, r_w: ValueId, r_i: ValueId) -> StageInst<'static> {
    let k = cx.cfg.k as i32;
    let mut u = Units::new();
    u.capture(b, "gate1w.store", |b| {
        let mut part = sel.s[0];
        for &v in &sel.s[1..] {
            part = b.add_f32(part, v);
        }
        let sum = group_allreduce_w(b, 32, 32, DppAluOp::AddF32, part);
        let tiny = b.c_f32(1.0e-20);
        let sum = b.max_f32(sum, tiny);
        let rs = b.rcp_f32(sum);
        let scale = b.mul_f32(rs, routed_scale);
        let oob = b.c_i32(OOB);
        let base = b.bind_i32(ev(cx.row) * (4 * k));
        for r in 0..k as usize {
            let w = b.mul_f32(sel.s[r], scale);
            let off = b.bind_i32(ev(base) + 4 * r as i32);
            let o1 = isel(b, sel.own[r], off, oob);
            let o2 = isel(b, cx.row_ok, o1, oob);
            b.buffer_store_f32(r_w, o2, 0i32, 0, w);
            let idf = b.bitcast_f32(sel.ids[r]);
            b.buffer_store_f32(r_i, o2, 0i32, 0, idf);
        }
    });
    StageInst::new("move.moe_gate1w_store_g1250", Prim::M, "gate1w.store", contract_in(vec![sel.sv_ids.clone(), sel.sv_s.clone(), sel.sv_own.clone()]), u).param("k", cx.cfg.k).param("norm", "routed_scale * s / sum(s)").param("stores", "owner lane")
}

// ------------------------------------------------------------------------------------------------------------------------------ #14 the 4-rows-per-wave grouped gate

/// Bytes of the per-wave LDS region of the 4-row gate: the `s` values of the wave's 4 rows (`4 x 256` f32).
pub const GATE4R_LDS_PER_WAVE: i64 = 4096;

impl GateCtx {
    /// The 4-row form (the vendor `moe_fused_gate` layout): lane `lane & 7` of a row group = one expert group of 32 experts (`lg`), 4 rows per wave32 (`lane >> 3`), `waves` waves per CTA
    /// (`4 waves` rows). Returns the context, the wave id of the CTA and the row of the wave.
    pub fn new_4r(b: &mut FnBuilder, cfg: GateCfg, m: ValueId, waves: u32) -> (GateCtx, ValueId, ValueId) {
        assert_eq!(cfg.g, 8, "the 4-row gate: 8 lanes per row");
        let lane = Lane::new_w(b, 32);
        let bx = b.let_(Op::WorkgroupIdX);
        let lg = b.bind_i32(lane.lane() & 7);
        let rw = b.bind_i32(lane.lane().lshr(3));
        let row = b.bind_i32(ev(bx) * (4 * waves) as i32 + lane.wave() * 4 + ev(rw));
        let row_ok = b.cmp(CmpPred::Lt, CmpTy::I32, row, m);
        (GateCtx { cfg, lg, row, row_ok }, lane.wave, rw)
    }
}

impl GateCfg {
    /// The 4-row grouped gate: `E = 256`, 8 groups of 32 experts = one lane each, `TG = 4` kept groups, `K = 8`.
    pub fn fast_4r(sigmoid: bool) -> GateCfg {
        GateCfg { e: 256, g: 8, k: 8, mode: if sigmoid { GateMode::Sigmoid { tg: 4 } } else { GateMode::SqrtSoftplusGrouped { tg: 4 } } }
    }
}

/// `moe_gate4r_group_mask_stage` (S): the group score = the two largest selection scores of the lane's 32 experts (a TREE of (largest, second) merges: 16 pair sorts + 15 merges, no dependent chain),
/// summed; the `8 - TG` lowest groups (the lowest group index first on ties) are excluded one per round with a min all-reduce over the 8 lanes of the row (3 DPP steps).
pub fn moe_gate4r_group_mask_stage(b: &mut FnBuilder, cx: &GateCtx, sc: &GateScores) -> (StageInst<'static>, GateExcl) {
    let cfg = cx.cfg;
    let tg = cfg.tg_1w();
    assert_eq!((cfg.e, cfg.g, sc.bi.len()), (256, 8, 32));
    let mut u = Units::new();
    let (_, excl) = u.capture(b, "gate4r.group_mask", |b| {
        let mut pairs: Vec<(ValueId, ValueId)> = sc.bi.chunks(2).map(|c| (fmax(b, c[0], c[1]), fmin(b, c[0], c[1]))).collect();
        while pairs.len() > 1 {
            pairs = pairs.chunks(2).map(|c| top2_merge(b, c[0], c[1])).collect();
        }
        let gscore = b.add_f32(pairs[0].0, pairs[0].1);
        let flt_max = b.c_f32(3.402_823_5e38);
        let big = b.c_i32(i32::MAX);
        let one_i = b.c_i32(1);
        let mut excl = b.c_i32(0);
        for _ in 0..(8 - tg) {
            let is_ex = b.cmp(CmpPred::Ne, CmpTy::I32, excl, 0);
            let cur = fsel(b, is_ex, flt_max, gscore);
            let mn = group_allreduce_w(b, 32, 8, DppAluOp::MinF32, cur);
            let at_min = b.cmp(CmpPred::Eq, CmpTy::F32, cur, mn);
            let key = isel(b, at_min, cx.lg, big);
            let chosen = group_allreduce_w(b, 32, 8, DppAluOp::MinI32, key);
            let hit = b.cmp(CmpPred::Eq, CmpTy::I32, cx.lg, chosen);
            excl = isel(b, hit, one_i, excl);
        }
        excl
    });
    let sv = sval("excl", vec![excl], 32, cfg.table(1, |r, lg, _| r * 8 + lg));
    let inst = StageInst::new("select.moe_gate4r_group_mask_g1250", Prim::S, "gate4r.group_mask", contract_in(vec![sc.sv_bi.clone()]), u).param("groups", 8).param("tg", tg).handover({
        let sv = sv.clone();
        move |_b| (vec![sv.clone()], Vec::new())
    });
    (inst, GateExcl { flag: excl, sv })
}

/// The maximum / minimum of signed keys as a tree of 3-input operations (no dependent chain).
fn tree_i32(b: &mut FnBuilder, mut v: Vec<ValueId>, max: bool) -> ValueId {
    while v.len() > 1 {
        let mut next = Vec::with_capacity(v.len() / 3 + 2);
        for c in v.chunks(3) {
            next.push(match c.len() {
                3 => b.tri(if max { TriOp::Max3I32 } else { TriOp::Min3I32 }, c[0], c[1], c[2]),
                2 => b.tri(if max { TriOp::Max3I32 } else { TriOp::Min3I32 }, c[0], c[1], c[1]),
                _ => c[0],
            });
        }
        v = next;
    }
    v[0]
}
fn max_tree_i32(b: &mut FnBuilder, v: Vec<ValueId>) -> ValueId {
    tree_i32(b, v, true)
}
fn min_tree_i32(b: &mut FnBuilder, v: Vec<ValueId>) -> ValueId {
    tree_i32(b, v, false)
}

/// `moe_gate4r_topk_stage` (S): the selection scores become unsigned KEYS (`b` mapped to an order-preserving unsigned integer, its low 8 bits replaced by `255 - expert`, so that keys are unique and
/// the larger key is the higher score, the lower expert on (key-resolution) ties: a relative resolution of 2^-15 of the score), `K` rounds of {tree max of the lane's 32 keys, ONE max all-reduce over the
/// 8 lanes of the row (3 DPP steps), the winner's expert id from its low bits, every lane clears the key it holds (a compare + select per element)}. The `s` values of the wave's rows are
/// staged in the wave's private LDS region once (8 b128 stores per lane) and the selected experts' `s` read back by expert id (one `ds_load_b32` per round): no per-element select of the weight.
pub fn moe_gate4r_topk_stage(b: &mut FnBuilder, cx: &GateCtx, sc: &GateScores, excl: &GateExcl, sdata: &Shared, wave: ValueId, rw: ValueId) -> (StageInst<'static>, GateSel) {
    let cfg = cx.cfg;
    assert_eq!((cfg.e, cfg.g, cfg.k, sc.bi.len()), (256, 8, 8, 32));
    let mut u = Units::new();
    let (_, (kb, excluded, sbase, wbase)) = u.capture(b, "gate4r.topk.setup", |b| {
        let kb = b.bind_i32(ev(cx.lg) * -32 + 255);
        let excluded = b.cmp(CmpPred::Ne, CmpTy::I32, excl.flag, 0);
        let sbase = b.bind_i32(sdata.mine(wave).base() + ev(rw) * 1024);
        let wbase = b.bind_i32(ev(sbase) + ev(cx.lg) * 128);
        (kb, excluded, sbase, wbase)
    });
    // the s values to the wave's region: lane lg of row rw owns the experts 32 lg .. 32 lg + 31 = bytes [128 lg, 128 lg + 128) of the row's 1 KB
    u.capture(b, "gate4r.topk.stage_s", |b| {
        sdata.mine(wave).write(b, 0, |b| {
            for q in 0..8usize {
                let v = b.pack4(sc.s[4 * q], sc.s[4 * q + 1], sc.s[4 * q + 2], sc.s[4 * q + 3]);
                let a = b.bind_i32(ev(wbase) + 16 * q as i32);
                b.store_lds_b128(a, v);
            }
        });
        b.wait_lds(0);
    });
    let (_, keys) = u.capture(b, "gate4r.topk.keys", |b| {
        let mut keys = Vec::with_capacity(32);
        for i in 0..32usize {
            // order-preserving SIGNED key of the f32 bits: negative -> bits ^ 0x7fff_ffff
            let bits = b.bitcast_i32(sc.bi[i]);
            let sgn = b.bin(BinOp::AshrI32, bits, 31i32);
            let m = b.bind_i32(ev(sgn) & 0x7fff_ffff);
            let o = b.xor_i32(bits, m);
            let idxc = b.bind_i32(ev(kb) - i as i32);
            keys.push(b.tri(TriOp::BfiB32, 0xFFFF_FF00u32 as i32, o, idxc));
        }
        keys
    });
    // round 0: the tree maximum of the lane's keys. Round r > 0: the keys are NOT cleared; the largest key BELOW the previous winner `cap` comes from ONE subtract per key + a 3-input signed min tree:
    // `d = (cap - 1 + 2^31) - key` has, as a signed number, the order of the UNSIGNED difference `cap - 1 - key` (a key >= cap wraps past every valid difference), so the minimum is the nearest key
    // below `cap`, and it exists iff `dmin <= cap - 1` (signed). That replaces a compare + select per key and round.
    let mut ids = Vec::new();
    let mut cap: Option<ValueId> = None;
    for r in 0..cfg.k {
        let (_, (eid, mx)) = u.capture(b, format!("gate4r.topk.{r}"), |b| {
            let none = b.c_i32(i32::MIN);
            let m = match cap {
                None => max_tree_i32(b, keys.clone()),
                Some(c) => {
                    let cm1 = b.bind_i32(ev(c) - 1);
                    let cm1p = b.bind_i32(ev(c) + 0x7fff_ffff);
                    let d: Vec<ValueId> = keys.iter().map(|&k| b.bin(BinOp::SubU32, cm1p, k)).collect();
                    let dmin = min_tree_i32(b, d);
                    let any = b.cmp(CmpPred::Le, CmpTy::I32, dmin, cm1);
                    let best = b.bin(BinOp::SubU32, cm1p, dmin);
                    isel(b, any, best, none)
                }
            };
            let m = isel(b, excluded, none, m);
            let mx = group_allreduce_w(b, 32, 8, DppAluOp::MaxI32, m);
            let eid = b.bind_i32(I32::c(255) - (ev(mx) & 255));
            (eid, mx)
        });
        cap = Some(mx);
        ids.push(eid);
    }
    let (_, ss) = u.capture(b, "gate4r.topk.read_s", |b| {
        let rows = sdata.mine(wave).read_back(b, 0, |b| {
            ids.iter()
                .map(|&e| {
                    let a = b.bind_i32(ev(sbase) + (ev(e) << 2));
                    let v = b.load_lds_b32(a);
                    b.bitcast_f32(v)
                })
                .collect::<Vec<ValueId>>()
        });
        b.wait_lds(0);
        rows
    });
    let k = cfg.k as usize;
    let (sv_ids, sv_s) = (sval("ids", ids.clone(), 32, cfg.row_table(k)), sval("sel_s", ss.clone(), 32, cfg.row_table(k)));
    let live_in = vec![sc.sv_s.clone(), sc.sv_bi.clone(), excl.sv.clone()];
    let inst = StageInst::new("select.moe_gate4r_topk_g1250", Prim::S, "gate4r.topk", contract_in(live_in), u).param("k", cfg.k).param("keys", "u32 order key, 8 low bits = 255 - expert").param("lds", sdata.name.clone()).handover({
        let (a, c) = (sv_ids.clone(), sv_s.clone());
        move |_b| (vec![a.clone(), c.clone()], Vec::new())
    });
    (inst, GateSel { ids, s: ss, sv_ids, sv_s })
}

/// `moe_gate4r_store_stage` (M): `w = routed_scale * s / sum(s)`; lane `l` of a row group stores the weight and the id of entry `l` (a select chain over the 8 uniform entries, then ONE store each).
pub fn moe_gate4r_store_stage(b: &mut FnBuilder, cx: &GateCtx, sel: &GateSel, routed_scale: ValueId, r_w: ValueId, r_i: ValueId) -> StageInst<'static> {
    let k = cx.cfg.k as i32;
    assert_eq!(k, 8);
    let mut u = Units::new();
    u.capture(b, "gate4r.store", |b| {
        let mut part = sel.s[0];
        for &v in &sel.s[1..] {
            part = b.add_f32(part, v);
        }
        let tiny = b.c_f32(1.0e-20);
        let sum = b.max_f32(part, tiny);
        let rs = b.rcp_f32(sum);
        let scale = b.mul_f32(rs, routed_scale);
        let (mut wv, mut iv) = (b.mul_f32(sel.s[0], scale), sel.ids[0]);
        for r in 1..k as usize {
            let hit = b.cmp(CmpPred::Eq, CmpTy::I32, cx.lg, r as i32);
            let w = b.mul_f32(sel.s[r], scale);
            wv = fsel(b, hit, w, wv);
            iv = isel(b, hit, sel.ids[r], iv);
        }
        let oob = b.c_i32(OOB);
        let off = b.bind_i32(ev(cx.row) * (4 * k) + (ev(cx.lg) << 2));
        let o2 = isel(b, cx.row_ok, off, oob);
        b.buffer_store_f32(r_w, o2, 0i32, 0, wv);
        let ivf = b.bitcast_f32(iv);
        b.buffer_store_f32(r_i, o2, 0i32, 0, ivf);
    });
    StageInst::new("move.moe_gate4r_store_g1250", Prim::M, "gate4r.store", contract_in(vec![sel.sv_ids.clone(), sel.sv_s.clone()]), u).param("k", cx.cfg.k).param("norm", "routed_scale * s / sum(s)")
}

// ------------------------------------------------------------------------------------------------------------------------------ the single-launch cross-CTA arrival barrier

/// The bound of the arrival spin (polls): a launch whose CTAs are not all resident gives up (a wrong result) instead of hanging the device (the same bound as `g1250_mhc::WM_SPIN_MAX`).
pub const XCTA_SPIN_MAX: i32 = 20000;

/// `xcta_arrive_wait`: one device-scope arrival barrier of `n` co-resident CTAs (`n` a power of two) on the counter word at byte `word_off` of `r_ctr`. Wave 0 (lane 0 only) takes a ticket with a
/// returning atomic add, the target is the end of the ticket's generation (`(ticket & ~(n - 1)) + n`: the counter is never reset, every launch adds exactly `n` to it, so the host zeroes it ONCE at
/// allocation), then it polls with atomic adds of zero (a plain load could be hoisted out of the loop) until the generation is complete or `XCTA_SPIN_MAX` polls passed. The caller brackets it
/// with the stores it publishes (`SC1`) + `fence_release` + a workgroup barrier before and a workgroup barrier + `fence_acquire` + `SC1` loads after, exactly like `mhc_wmma_sync_stage`.
/// `wave` / `lane`: the wave id of the CTA and the lane of the wave.
pub fn xcta_arrive_wait(b: &mut FnBuilder, wave: ValueId, lane: ValueId, r_ctr: ValueId, word_off: i32, n: u32) {
    let off = b.c_i32(word_off);
    xcta_arrive_wait_at(b, wave, lane, r_ctr, off, n);
}

/// [`xcta_arrive_wait`] on the counter word at the (wave-uniform) byte offset `off` of `r_ctr` (one counter per row / tile).
pub fn xcta_arrive_wait_at(b: &mut FnBuilder, wave: ValueId, lane: ValueId, r_ctr: ValueId, off: ValueId, n: u32) {
    assert!(n.is_power_of_two() && n >= 2, "xcta_arrive_wait: the CTA count is a power of two");
    let w0 = b.cmp(CmpPred::Eq, CmpTy::I32, wave, 0);
    b.if_(w0, |b| {
        let lane0 = b.cmp(CmpPred::Eq, CmpTy::I32, lane, 0);
        let oob = b.c_i32(OOB);
        let voff = isel(b, lane0, off, oob);
        let one = b.c_i32(1);
        let ticket = b.buffer_atomic_add_ret_dev(r_ctr, voff, 0i32, 0, one);
        let ticket = b.read_first_lane(ticket);
        let target = b.bind_i32((ev(ticket) & !(n as i32 - 1)) + n as i32);
        let zero = b.c_i32(0);
        b.loop_(&[(DType::I32, Opnd::Val(zero))], |b, vv| {
            let cur = b.buffer_atomic_add_ret_dev(r_ctr, voff, 0i32, 0, zero);
            let cur = b.read_first_lane(cur);
            let diff = b.bind_i32(ev(cur) - ev(target));
            let done = b.cmp(CmpPred::Ge, CmpTy::I32, diff, 0);
            b.break_if(done);
            let nx = b.let_(Op::AddI32(Opnd::Var(vv[0]), Opnd::I32(1)));
            let over = b.cmp(CmpPred::Ge, CmpTy::I32, nx, XCTA_SPIN_MAX);
            b.break_if(over);
            b.set_var(vv[0], nx);
        });
    });
}

// ------------------------------------------------------------------------------------------------------------------------------ the weighted combine

/// Threads of a combine CTA: 8 wave32, one b128 (8 bf16) per lane and route.
pub const GATHER_THREADS: u32 = 256;

/// Column tiles (grid x) of a `D`-wide combine row.
pub fn gather_tiles(d: u32) -> u32 {
    (d / 8).div_ceil(GATHER_THREADS)
}

fn pack8(b: &mut FnBuilder, r: &[ValueId]) -> ValueId {
    let w: Vec<ValueId> = (0..4).map(|j| b.cvt_pk_bf16_f32(r[2 * j], r[2 * j + 1])).collect();
    b.frag4(w[0], w[1], w[2], w[3])
}

/// `moe_gather_reduce_stage` (M, E, M): the `K` expert outputs of the token (`r_x`: a descriptor over the token's `K D` bf16, route `r` at byte `2 D r`) are loaded (all routes in flight),
/// summed in FP32 (+ the shared expert row `r_sh`) and rounded once to bf16 into `r_o` (the token's `D` bf16). `col8` = this lane's 16-byte column chunk, `valid` = `col8 < D / 8`
/// (the stores of the lanes past the row are masked past the descriptor).
#[allow(clippy::too_many_arguments)]
pub fn moe_gather_reduce_stage(b: &mut FnBuilder, k: u32, d: u32, valid: ValueId, col8: ValueId, r_x: ValueId, r_sh: Option<ValueId>, r_o: ValueId) -> (StageInst<'static>, ()) {
    let mut u = Units::new();
    let (_, base) = u.capture(b, "reduce.setup", |b| b.bind_i32(ev(col8) << 4));
    u.capture(b, "reduce.body", |b| {
        let any_valid = b.any_lane(valid);
        b.begin_if(Opnd::Val(any_valid));
        let off = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(valid), a: Opnd::Val(base), b: Opnd::I32(OOB) });
        let mut xs = Vec::with_capacity(k as usize);
        for r in 0..k as i32 {
            let roff = if r == 0 {
                off
            } else {
                let raw = b.bind_i32(ev(base) + 2 * d as i32 * r);
                b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(valid), a: Opnd::Val(raw), b: Opnd::I32(OOB) })
            };
            xs.push(b.buffer_load_c(r_x, Some(Opnd::Val(roff)), 0i32, 0, MemTy::B128, CachePolicy::NT));
        }
        let sh = r_sh.map(|rs| b.buffer_load_c(rs, Some(Opnd::Val(off)), 0i32, 0, MemTy::B128, CachePolicy::NT));
        let mut acc: Option<Vec<ValueId>> = None;
        for &x in xs.iter().chain(sh.iter()) {
            let f = bf16x8_to_f32(b, x);
            acc = Some(match acc {
                None => f.to_vec(),
                Some(a) => (0..8).map(|i| b.add_f32(a[i], f[i])).collect(),
            });
        }
        let o = pack8(b, &acc.expect("k >= 1"));
        b.buffer_store_c(r_o, Some(Opnd::Val(off)), 0i32, 0, o, MemTy::B128, false, CachePolicy::NT);
        b.end_if();
    });
    (StageInst::new("reduce.moe_gather_reduce_g1250", Prim::R, "gather_reduce", contract(), u).param("k", k).param("d", d).param("shared", r_sh.is_some()), ())
}

/// `moe_gather_reduce_idx_stage` (M, E, M): gathers the `K` expert outputs of token `tok` from contiguous `[rows, D]` bf16 `p_x` via `r_t2p` (`tok_to_pos [M, K]` i32, `< 0` = dropped route) and weights `r_w` (`topk_weights [M, K]` f32),
/// accumulates `sum_r w_r * x[pos_r]` (+ `r_sh`) in FP32, and stores bf16 into `r_o`.
#[allow(clippy::too_many_arguments)]
pub fn moe_gather_reduce_idx_stage(
    b: &mut FnBuilder,
    k: u32,
    d: u32,
    valid: ValueId,
    col8: ValueId,
    tok: ValueId,
    p_x: ValueId,
    rows_v: ValueId,
    o_rows: u32,
    r_t2p: ValueId,
    r_w: ValueId,
    r_sh: Option<ValueId>,
    r_o: ValueId,
) -> (StageInst<'static>, ()) {
    let mut u = Units::new();
    let (_, base) = u.capture(b, "reduce.setup", |b| b.bind_i32(ev(col8) << 4));
    u.capture(b, "reduce.body", |b| {
        let any_valid = b.any_lane(valid);
        b.begin_if(Opnd::Val(any_valid));
        let off = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(valid), a: Opnd::Val(base), b: Opnd::I32(OOB) });
        let tk_base = b.bind_i32(ev(tok) * (4 * k as i32));
        let rlast = b.bind_i32(ev(rows_v) - 1);
        let row_bytes = b.c_i32((2 * d) as i32);
        let zero_f = b.c_f32(0.0);
        let mut route_meta = Vec::with_capacity(k as usize);
        for r in 0..k {
            let pf = b.buffer_load_f32(r_t2p, tk_base, 0i32, 4 * r);
            let wf = b.buffer_load_f32(r_w, tk_base, 0i32, 4 * r);
            route_meta.push((pf, wf));
        }
        let mut xs = Vec::with_capacity(k as usize);
        for (pf, wf) in route_meta {
            let p0 = b.bitcast_i32(pf);
            let p_u = b.read_first_lane(p0);
            let ok_r = b.cmp(CmpPred::Ge, CmpTy::I32, p_u, 0);
            let p1 = b.bin(amdgpu_dsl::BinOp::MaxI32, p_u, 0i32);
            let pc = b.let_(Op::MinI32(Opnd::Val(p1), Opnd::Val(rlast)));
            let pc_u = b.read_first_lane(pc);
            b.assume_trusted(pc_u, Ext::c(0), Ext::ka(o_rows) - Ext::c(1), "clamped sorted row index in 0 .. rows - 1");
            let px_r = b.ptr_mad(p_x, pc_u, row_bytes);
            let r_xr = b.buffer_desc(px_r, 2 * d);
            let roff = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(ok_r), a: Opnd::Val(off), b: Opnd::I32(OOB) });
            let xv = b.buffer_load_c(r_xr, Some(Opnd::Val(roff)), 0i32, 0, MemTy::B128, CachePolicy::NT);
            let w_eff = fsel(b, ok_r, wf, zero_f);
            xs.push((xv, w_eff));
        }
        let sh = r_sh.map(|rs| b.buffer_load_c(rs, Some(Opnd::Val(off)), 0i32, 0, MemTy::B128, CachePolicy::NT));
        let mut acc: Option<Vec<ValueId>> = None;
        for (xv, wv) in xs {
            let f = bf16x8_to_f32(b, xv);
            acc = Some(match acc {
                None => (0..8).map(|i| b.mul_f32(f[i], wv)).collect(),
                Some(a) => (0..8)
                    .map(|i| {
                        let prod = b.mul_f32(f[i], wv);
                        b.add_f32(a[i], prod)
                    })
                    .collect(),
            });
        }
        if let Some(shv) = sh {
            let f = bf16x8_to_f32(b, shv);
            let a = acc.expect("k >= 1");
            acc = Some((0..8).map(|i| b.add_f32(a[i], f[i])).collect());
        }
        let o = pack8(b, &acc.expect("k >= 1"));
        b.buffer_store_c(r_o, Some(Opnd::Val(off)), 0i32, 0, o, MemTy::B128, false, CachePolicy::NT);
        b.end_if();
    });
    (StageInst::new("reduce.moe_gather_reduce_g1250", Prim::R, "gather_reduce", contract(), u).param("k", k).param("d", d).param("shared", r_sh.is_some()), ())
}

// ------------------------------------------------------------------------------------------------------------------------------ #16 / #17 the grouped GEMM epilogues

/// `moe_swiglu_acc_stage` (E): the clamped SwiGLU of the grouped stage 1 applied to the ACCUMULATORS: a wave's MMA blocks are `tn_out` gate blocks followed by `tn_out` up blocks of the same
/// output columns (the B tile holds the expert's gate rows then its up rows; `interleaved`: the gate and up blocks alternate, `gu_interleave`), so the gate and the up value of an output element sit in the same lane and register slot of two accumulator
/// fragments: `y = silu(min(gate, L)) clamp(up, -L, L)` with the runtime `limit` kernarg `L` (`+inf` = unclamped), f32, no cross-lane exchange. Output: the `tm tn_out` activated blocks
/// as accumulator fragments in the layout of the epilogue configuration `cfg_epi` (`bn` = the output tile), ready for `epi_gather_stage`.
pub fn moe_swiglu_acc_stage(b: &mut FnBuilder, cfg: &MxGemmCfg, cfg_epi: &MxGemmCfg, acc: &StageVal, limit: ValueId, interleaved: bool) -> (StageInst<'static>, StageVal) {
    let (tm, tn) = (cfg.tile.tm(), cfg.tile.tn());
    let tno = cfg_epi.tile.tn();
    assert!(tn == 2 * tno && cfg_epi.tile.tm() == tm && cfg_epi.tile.wm == cfg.tile.wm && cfg_epi.tile.wn == cfg.tile.wn, "gated_acc_stage: the MMA tile is the gate + up of the output tile");
    let mut u = Units::new();
    let (_, nl) = u.capture(b, "swiglu.setup", |b| {
        let z = b.c_f32(0.0);
        b.sub_f32(z, limit)
    });
    let mut out = Vec::with_capacity((tm * tno) as usize);
    for i in 0..tm {
        for j in 0..tno {
            let (_, y) = u.capture(b, format!("swiglu.{i}.{j}"), |b| {
                // `interleaved` (`gu_interleave`, the block-interleaved weights of the `_bps` kernels): the blocks `2 j` / `2 j + 1` are the gate / up blocks of the output block `j`
                let (ga, ua) = if interleaved { (acc.values[(i * tn + 2 * j) as usize], acc.values[(i * tn + 2 * j + 1) as usize]) } else { (acc.values[(i * tn + j) as usize], acc.values[(i * tn + tno + j) as usize]) };
                let mut ys = Vec::with_capacity(8);
                for r in 0..8u8 {
                    let g = b.frag_slice(Opnd::Val(ga), r, 1);
                    let g = b.bitcast_f32(g);
                    let up = b.frag_slice(Opnd::Val(ua), r, 1);
                    let up = b.bitcast_f32(up);
                    let g = b.bin(amdgpu_dsl::BinOp::MinF32, g, limit);
                    let up = b.tri(amdgpu_dsl::TriOp::Med3F32, up, nl, limit);
                    let s = act(b, g, Act::Silu);
                    ys.push(b.mul_f32(s, up));
                }
                let parts: Vec<Opnd> = ys.iter().map(|&y| Opnd::Val(b.bitcast_i32(y))).collect();
                b.frag_cat(&parts)
            });
            out.push(y);
        }
    }
    let sv = tdm_sval("acc", out, 256, table_acc(cfg_epi));
    let inst = StageInst::new("map.moe_swiglu_acc_g1250", Prim::E, "moe.swiglu", tdm_contract(true, vec![acc.clone()]), u).param("act", "silu(min(gate, L)) * clamp(up, -L, L)").handover({
        let sv = sv.clone();
        move |_b| (vec![sv.clone()], Vec::new())
    });
    (inst, sv)
}

/// `moe_row_scale_stage` (E): `y[r] = x[r] * w[r]`: the gathered rows of the stage-2 tile scaled by the routing weight of their routed slot. `r_w`: a descriptor over the tile's `BM` f32
/// weights (`sorted_weights[tile BM ..]`); the padding slots carry weight 0.
pub fn moe_row_scale_stage(b: &mut FnBuilder, cfg: &MxGemmCfg, x: &GemmRows, lanes: &EpiLanes, r_w: ValueId) -> (StageInst<'static>, GemmRows) {
    let steps = (cfg.tile.tm() * cfg.tile.tn()) as usize;
    let mut u = Units::new();
    let (_, ws) = u.capture(b, "scale.load", |b| {
        let base_o = b.bind_i32(ev(lanes.row0) << 2);
        (0..steps).map(|st| b.buffer_load_f32(r_w, base_o, 0i32, (4 * row_delta(cfg, st)) as u32)).collect::<Vec<ValueId>>()
    });
    let mut vals = Vec::with_capacity(8 * steps);
    for (st, &w) in ws.iter().enumerate() {
        let (_, y) = u.capture(b, format!("scale.{st}"), |b| {
            (0..8).map(|k| b.mul_f32(x.vals[8 * st + k], w)).collect::<Vec<ValueId>>()
        });
        vals.extend(y);
    }
    let sv = tdm_sval("y", vals.clone(), 32, table_rows(cfg, 8));
    let inst = StageInst::new("map.moe_row_scale_g1250", Prim::E, "moe.row_scale", tdm_contract(true, vec![x.sv.clone()]), u).handover({
        let sv = sv.clone();
        move |_b| (vec![sv.clone()], Vec::new())
    });
    (inst, GemmRows { vals, sv })
}

/// `moe_scatter_store_stage` (M): the scaled rows packed to bf16 and stored to `out [M, K, D]` at the row `token * K + slot` of the routed slot (`sorted_token_ids[p] = (slot << 24) | token`,
/// `K` = the `topk` kernarg value): the combine kernel then sums the K rows of a token. `r_ids`: a descriptor over the tile's `BM` ids; slots with `token >= M` (padding) are masked past the
/// descriptor. Host contract: `M K D 2 < 2^31`.
#[allow(clippy::too_many_arguments)]
pub fn moe_scatter_store_stage(b: &mut FnBuilder, cfg: &MxGemmCfg, y: &GemmRows, lanes: &EpiLanes, d: u32, out: ValueId, r_ids: ValueId, m: ValueId, topk: ValueId, cache: CachePolicy) -> StageInst<'static> {
    let steps = (cfg.tile.tm() * cfg.tile.tn()) as usize;
    let mut u = Units::new();
    let (_, (coff, id_fs)) = u.capture(b, "scatter.load", |b| {
        let coff = b.bind_i32(ev(lanes.col0) << 1);
        let base_o = b.bind_i32(ev(lanes.row0) << 2);
        let id_fs = (0..steps).map(|st| b.buffer_load_f32(r_ids, base_o, 0i32, (4 * row_delta(cfg, st)) as u32)).collect::<Vec<ValueId>>();
        (coff, id_fs)
    });
    for (st, &id_f) in id_fs.iter().enumerate() {
        u.capture(b, format!("scatter.{st}"), |b| {
            let sid = b.bitcast_i32(id_f);
            let tok = b.bind_i32(ev(sid) & 0x00ff_ffff);
            let slot = b.bind_i32(ev(sid).lshr(24));
            let dest = b.bind_i32(ev(tok) * ev(topk) + ev(slot));
            let off = b.bind_i32(ev(dest) * (2 * d as i32) + ev(coff));
            let ok = b.cmp(CmpPred::Lt, CmpTy::I32, tok, m);
            let oob = b.c_i32(OOB);
            let off = isel(b, ok, off, oob);
            let f = pack_bf16x8(b, &y.vals[8 * st..8 * st + 8]);
            b.buffer_store_c(out, Some(Opnd::Val(off)), 0i32, 0, f, MemTy::B128, false, cache);
        });
    }
    StageInst::new("move.moe_scatter_store_g1250", Prim::M, "moe.scatter_store", tdm_contract(true, vec![y.sv.clone()]), u).param("dtype", "bf16").param("combine", "none (rows indexed by token x K + slot)")
}

/// `moe_atomic_store_stage` (M): the Small-M fast path: the scaled rows added into `out [M, D]` bf16 at the row of their token with `global_atomic_pk_add_bf16` (four packed pairs per lane
/// and step). Padding slots (`token >= M`) add zeros to a clamped row. `out_ptr`: the kernarg pointer; host contract: `out` zero-initialised, `M D 2 < 2^31`.
#[allow(clippy::too_many_arguments)]
pub fn moe_atomic_store_stage(b: &mut FnBuilder, cfg: &MxGemmCfg, y: &GemmRows, lanes: &EpiLanes, d: u32, out_ptr: ValueId, r_ids: ValueId, m: ValueId, m_off: u32) -> StageInst<'static> {
    let steps = (cfg.tile.tm() * cfg.tile.tn()) as usize;
    let mut u = Units::new();
    let (_, (coff, mlast, id_fs)) = u.capture(b, "atomic.load", |b| {
        let coff = b.bind_i32(ev(lanes.col0) << 1);
        let mlast = b.bind_i32(ev(m) - 1);
        let base_o = b.bind_i32(ev(lanes.row0) << 2);
        let id_fs = (0..steps).map(|st| b.buffer_load_f32(r_ids, base_o, 0i32, (4 * row_delta(cfg, st)) as u32)).collect::<Vec<ValueId>>();
        (coff, mlast, id_fs)
    });
    for (st, &id_f) in id_fs.iter().enumerate() {
        u.capture(b, format!("atomic.{st}"), |b| {
            let sid = b.bitcast_i32(id_f);
            let tok = b.bind_i32(ev(sid) & 0x00ff_ffff);
            let ok = b.cmp(CmpPred::Lt, CmpTy::I32, tok, m);
            let any_ok = b.any_lane(ok);
            b.begin_if(Opnd::Val(any_ok));
            let rowc = b.let_(Op::MinI32(Opnd::Val(tok), Opnd::Val(mlast)));
            b.assume_trusted(rowc, Ext::c(0), Ext::ka(m_off) - Ext::c(1), "the row is min(token, M - 1): inside the token rows of out (the verifier does not relate a symbolic min)");
            let off = b.bind_i32(ev(rowc) * (2 * d as i32) + ev(coff));
            let p = b.ptr_add(out_ptr, off);
            let zero = b.c_f32(0.0);
            let v: Vec<ValueId> = (0..8).map(|k| fsel(b, ok, y.vals[8 * st + k], zero)).collect();
            for q in 0..4usize {
                let pair = b.cvt_pk_bf16_f32(v[2 * q], v[2 * q + 1]);
                b.atomic_global(AtomicOp::PkAddBf16, p, 4 * q as u32, pair, false);
            }
            b.end_if();
        });
    }
    StageInst::new("move.moe_atomic_store_g1250", Prim::M, "moe.atomic_store", tdm_contract(true, vec![y.sv.clone()]), u).param("op", "global_atomic_pk_add_bf16")
}
