//! Register-pressure-aware list scheduler for one region.
//!
//! Forward, cycle-driven: a wave issues one instruction per cycle in order; an instruction starts
//! when its producers' latencies have elapsed and its pipe is free. Among the instructions that
//! can start earliest, the one with the longest latency-weighted path to the end of the region
//! (critical-path height) wins, ties broken by original order. A pressure model (live VGPR
//! dwords, tuples counted at full width) vetoes candidates that would exceed the limit while a
//! pressure-neutral alternative exists.

use std::collections::{HashMap, HashSet};

use super::depgraph::Graph;
use super::effects::*;
use super::model::{self, OpCost, NPIPES};
use crate::mir::*;

/// Dense per-vreg state buffers, kept all-default between uses and recycled per thread: a pressure tracker touches only the vregs of one block, so building one costs the block, not the function's vreg count
/// (it used to zero-allocate four vectors of that size per tracker, i.e. per block and per window).
#[derive(Default)]
struct Bufs {
    st: Vec<(u32, bool)>,
    seen: Vec<bool>,
    width: Vec<i64>,
    lo: Vec<bool>,
}

thread_local! {
    static POOL: std::cell::RefCell<Vec<Bufs>> = const { std::cell::RefCell::new(Vec::new()) };
    static MSB_TIE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub fn with_msb_tie<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let was = MSB_TIE.with(|c| c.replace(on));
    let r = f();
    MSB_TIE.with(|c| c.set(was));
    r
}

struct Pressure {
    /// vreg -> (remaining reading instructions, currently live); dense by vreg number (only the vregs some instruction names are ever queried)
    b: Bufs,
    touched: Vec<VReg>,
    lo_touched: Vec<VReg>,
    cur: i64,
}

impl Drop for Pressure {
    fn drop(&mut self) {
        let mut b = std::mem::take(&mut self.b);
        for &v in &self.touched {
            let u = v as usize;
            b.st[u] = (0, false);
            b.seen[u] = false;
            b.width[u] = 0;
        }
        for &v in &self.lo_touched {
            b.lo[v as usize] = false;
        }
        POOL.with(|p| p.borrow_mut().push(b));
    }
}

fn vregs_of(m: &MFunction, slots: &[Slot]) -> Vec<VReg> {
    let mut v: Vec<VReg> = Vec::new();
    for &s in slots {
        if s >= SCC {
            continue;
        }
        let r = s / 16;
        if (r as usize) < m.vregs.len() && m.vreg_class(r).is_vector() && !v.contains(&r) {
            v.push(r);
        }
    }
    v
}

impl Pressure {
    fn new(m: &MFunction, rd: &[Vec<VReg>], wr: &[Vec<VReg>], live_in: &HashSet<VReg>, live_out: &HashSet<VReg>) -> Pressure {
        let nv = m.vregs.len();
        let mut b = POOL.with(|p| p.borrow_mut().pop()).unwrap_or_default();
        if b.st.len() < nv {
            b.st.resize(nv, (0, false));
            b.seen.resize(nv, false);
            b.width.resize(nv, 0);
            b.lo.resize(nv, false);
        }
        let mut touched: Vec<VReg> = Vec::new();
        for i in 0..rd.len() {
            for &v in rd[i].iter().chain(wr[i].iter()) {
                let u = v as usize;
                if !b.seen[u] {
                    b.seen[u] = true;
                    b.st[u] = (0, live_in.contains(&v));
                    touched.push(v);
                }
                b.width[u] = m.vreg_class(v).dwords() as i64;
            }
            for &v in &rd[i] {
                b.st[v as usize].0 += 1;
            }
        }
        let mut cur = 0i64;
        let mut lo_touched: Vec<VReg> = Vec::new();
        for &v in live_out {
            if (v as usize) < nv {
                b.lo[v as usize] = true;
                lo_touched.push(v);
            }
            if m.vreg_class(v).is_vector() && !b.seen[v as usize] {
                cur += m.vreg_class(v).dwords() as i64;
            }
        }
        for &v in &touched {
            let u = v as usize;
            if b.st[u].1 {
                cur += b.width[u];
            }
        }
        Pressure { b, touched, lo_touched, cur }
    }

    #[inline]
    fn after(&self, v: VReg, reads: bool) -> (u32, bool, bool) {
        let (rr, live) = self.b.st[v as usize];
        let rr_after = rr - if reads { 1 } else { 0 };
        let live_after = self.b.lo[v as usize] || rr_after > 0;
        (rr_after, live, live_after)
    }

    fn delta(&self, rd: &[VReg], wr: &[VReg]) -> i64 {
        let mut d = 0i64;
        for &v in rd.iter().chain(wr.iter().filter(|w| !rd.contains(w))) {
            let (_, live, live_after) = self.after(v, rd.contains(&v));
            d += self.b.width[v as usize] * (live_after as i64 - live as i64);
        }
        d
    }

    fn commit(&mut self, rd: &[VReg], wr: &[VReg]) {
        for &v in rd.iter().chain(wr.iter().filter(|w| !rd.contains(w))) {
            let (rr_after, live, live_after) = self.after(v, rd.contains(&v));
            self.cur += self.b.width[v as usize] * (live_after as i64 - live as i64);
            self.b.st[v as usize] = (rr_after, live_after);
        }
    }
}

pub struct ListResult {
    pub perm: Vec<usize>,
    pub est_before: u32,
    pub est_after: u32,
    pub peak_before: i64,
    pub peak_after: i64,
    pub limit_eff: i64,
    pub window: usize,
}

/// Cycle estimate of issuing `order` in order on the machine model.
pub fn estimate(g: &Graph, costs: &[OpCost], order: &[usize]) -> u32 {
    let is_1250 = crate::target::cur().name == "gfx1250";
    let n = g.n;
    let mut start = vec![0u32; n];
    let mut pipe_free = [0u32; NPIPES];
    let mut cycle = 0u32;
    let mut end = 0u32;
    for &i in order {
        let mut t = cycle;
        for &(p, lat) in &g.preds[i] {
            t = t.max(start[p] + lat);
        }
        t = t.max(pipe_free[costs[i].pipe.index()]);
        start[i] = t;
        pipe_free[costs[i].pipe.index()] = t + costs[i].issue;
        let step = if is_1250 && costs[i].pipe == model::Pipe::Trans && t < pipe_free[model::Pipe::Mfma.index()] { 2 } else { 1 };
        cycle = t + step;
        end = end.max(t + costs[i].issue);
    }
    end
}

/// What every window of one block shares: the cost table, the vreg reads / writes per instruction, the heights and the original order's estimate and pressure peak.
pub struct Pre {
    costs: Vec<OpCost>,
    rd: Vec<Vec<VReg>>,
    wr: Vec<Vec<VReg>>,
    dst_win: Vec<Option<u8>>,
    height: Vec<u32>,
    est_before: u32,
    peak_before: i64,
}

pub fn prepare(m: &MFunction, insts: &[MInst], g: &Graph, live_in: &HashSet<VReg>, live_out: &HashSet<VReg>) -> Pre {
    let n = g.n;
    let costs: Vec<OpCost> = insts.iter().map(|i| model::cost(i.op)).collect();
    let rd: Vec<Vec<VReg>> = g.eff.iter().map(|e| vregs_of(m, &e.reads)).collect();
    let wr: Vec<Vec<VReg>> = g.eff.iter().map(|e| vregs_of(m, &e.writes)).collect();
    let win_map: HashMap<VReg, u8> = m.reg_hints.windows.iter().copied().collect();
    let dst_win: Vec<Option<u8>> = insts.iter().map(|i| i.dst.and_then(|d| win_map.get(&m.canon(d)).copied())).collect();
    // original order: estimate and pressure peak
    let ident: Vec<usize> = (0..n).collect();
    let est_before = estimate(g, &costs, &ident);
    let mut pr0 = Pressure::new(m, &rd, &wr, live_in, live_out);
    let mut peak_before = pr0.cur;
    for i in 0..n {
        pr0.commit(&rd[i], &wr[i]);
        peak_before = peak_before.max(pr0.cur);
    }
    // heights (on gfx1250, each Pipe::Mfma instruction also carries a resource-serialization floor equal to the remaining Pipe::Mfma issue
    // cycles from it to the end of the region, so loads feeding a late MFMA stream are issued ahead of the MFMA pipeline rather than starved
    // behind high-DAG-height VALU chains)
    let is_1250 = crate::target::cur().name == "gfx1250" && !m.exact;
    let mut rem_mfma = 0u32;
    let mut height = vec![0u32; n];
    for i in (0..n).rev() {
        let mut h = costs[i].latency;
        if is_1250 && costs[i].pipe == model::Pipe::Mfma {
            rem_mfma = rem_mfma.saturating_add(costs[i].issue);
            h = h.max(rem_mfma);
        }
        if g.term_vcc_writer == Some(i) {
            h = h.max(model::VCC_TO_BRANCH() + 8);
        }
        for &(s, lat) in &g.succs[i] {
            h = h.max(lat + height[s]);
        }
        height[i] = h;
    }
    Pre { costs, rd, wr, dst_win, height, est_before, peak_before }
}

pub fn schedule(
    m: &MFunction,
    insts: &[MInst],
    g: &Graph,
    live_in: &HashSet<VReg>,
    live_out: &HashSet<VReg>,
    limit: i64,
    window: usize,
) -> ListResult {
    let pre = prepare(m, insts, g, live_in, live_out);
    schedule_with(m, insts, g, live_in, live_out, &pre, limit, window)
}

fn schedule_with(m: &MFunction, insts: &[MInst], g: &Graph, live_in: &HashSet<VReg>, live_out: &HashSet<VReg>, pre: &Pre, limit: i64, window: usize) -> ListResult {
    let n = g.n;
    let (costs, rd, wr, dst_win, height, est_before, peak_before) = (&pre.costs, &pre.rd, &pre.wr, &pre.dst_win, &pre.height, pre.est_before, pre.peak_before);
    let limit_eff = limit.max(peak_before);
    let msb_tie = MSB_TIE.with(|c| c.get()) && !m.reg_hints.windows.is_empty();
    let is_1250 = crate::target::cur().name == "gfx1250" && !m.exact;
    let is_valu_1250 = |op: MOp| -> bool {
        let mn = crate::op_attrs::attrs(op).mnemonic;
        mn.starts_with("v_") && !matches!(op, MOp::VReadPhys)
    };
    // Active gfx1250 XDL WMMA producers `(inst_idx, next_wmma_win, next_valu_win, valu_dist)` so list scheduling prefers filling
    // co-execution windows with real independent VALU / WMMA work rather than emitting dead `v_nop` hazard padding.
    let mut wmma_pend: Vec<(usize, u32, u32, u32)> = Vec::new();

    let mut pr = Pressure::new(m, rd, wr, live_in, live_out);
    let mut peak_after = pr.cur;
    let mut indeg: Vec<usize> = g.preds.iter().map(|p| p.len()).collect();
    let mut ready_time = vec![0u32; n];
    let mut ready: Vec<usize> = (0..n).filter(|&i| indeg[i] == 0).collect();
    let mut pipe_free = [0u32; NPIPES];
    let mut cycle = 0u32;
    let mut order: Vec<usize> = Vec::with_capacity(n);
    let mut done = vec![false; n];
    let mut lowest = 0usize;
    let mut start = vec![0u32; n];
    let mut cur_dst_win: Option<u8> = None;
    // candidate pool: (index in ready, start time, delta, fits); the buffer is reused across the steps
    let mut pool: Vec<(usize, u32, i64, bool)> = Vec::new();
    while order.len() < n {
        // earliest start among the ready instructions inside the window
        let mut tmin = u32::MAX;
        pool.clear();
        for (k, &c) in ready.iter().enumerate() {
            let d = pr.delta(&rd[c], &wr[c]);
            if c >= lowest.saturating_add(window) && !(is_1250 && costs[c].pipe == model::Pipe::Mfma && d <= 0) {
                continue;
            }
            let t = ready_time[c].max(pipe_free[costs[c].pipe.index()]).max(cycle);
            tmin = tmin.min(t);
            let fits = pr.cur + d <= limit_eff || d <= 0;
            pool.push((k, t, d, fits));
        }
        let pick_best = |sel: &dyn Fn(&(usize, u32, i64, bool)) -> bool| -> Option<usize> {
            let mut best: Option<(u8, u32, std::cmp::Reverse<u32>, u8, std::cmp::Reverse<usize>, usize)> = None;
            for p in pool.iter().filter(|p| sel(p)) {
                let c = ready[p.0];
                let no_coexec_nop = if is_1250 && !wmma_pend.is_empty() && is_valu_1250(insts[c].op) {
                    let c_is_w = insts[c].op.is_wmma();
                    let hits_win = wmma_pend.iter().any(|&(wi, ww, vw, dist)| {
                        let req = if c_is_w { ww } else { vw };
                        if dist >= req {
                            return false;
                        }
                        if c_is_w {
                            // WMMA -> WMMA only needs `ww` when reading prior D as A or B (`srcs[0..2]`).
                            insts[wi].dst.map_or(false, |wd| {
                                let wc = m.canon(wd);
                                insts[c].srcs.iter().take(2).any(|s| matches!(s, Src::Reg(sr) if m.canon(*sr) == wc))
                            })
                        } else {
                            // WMMA -> VALU needs `vw` on RAW/WAW of D or WAR of A/B.
                            wr[wi].iter().any(|d| rd[c].contains(d) || wr[c].contains(d)) || rd[wi].iter().any(|s| wr[c].contains(s))
                        }
                    });
                    u8::from(!hits_win)
                } else {
                    1
                };
                let same_w = u8::from(msb_tie && cur_dst_win.is_some() && dst_win[c] == cur_dst_win);
                let st_tie = if msb_tie { p.1 } else { 0 };
                let key = (no_coexec_nop, height[c], std::cmp::Reverse(st_tie), same_w, std::cmp::Reverse(c), p.0);
                if best.map_or(true, |b| (key.0, key.1, key.2, key.3, key.4) > (b.0, b.1, b.2, b.3, b.4)) {
                    best = Some(key);
                }
            }
            best.map(|b| b.5)
        };
        let k = if let Some(k) = pick_best(&|p| p.1 == tmin && p.3) {
            k
        } else if let Some(k) = {
            // nothing fits at the earliest start: take the earliest fitting one
            let tf = pool.iter().filter(|p| p.3).map(|p| p.1).min();
            tf.and_then(|tf| pick_best(&|p| p.3 && p.1 == tf))
        } {
            k
        } else {
            // nothing fits: least pressure growth
            let dmin = pool.iter().map(|p| p.2).min().unwrap();
            pick_best(&|p| p.2 == dmin).unwrap()
        };        let c = ready.swap_remove(k);
        if msb_tie && dst_win[c].is_some() {
            cur_dst_win = dst_win[c];
        }
        let t = ready_time[c].max(pipe_free[costs[c].pipe.index()]).max(cycle);
        start[c] = t;
        pipe_free[costs[c].pipe.index()] = t + costs[c].issue;
        let step = if is_1250 && costs[c].pipe == model::Pipe::Trans && t < pipe_free[model::Pipe::Mfma.index()] { 2 } else { 1 };
        cycle = t + step;
        pr.commit(&rd[c], &wr[c]);
        peak_after = peak_after.max(pr.cur);
        order.push(c);
        if is_1250 {
            if is_valu_1250(insts[c].op) {
                for w in &mut wmma_pend {
                    w.3 += 1;
                }
            }
            if let Some((ww, vw)) = crate::target::gfx1250::hazards::wmma_windows(insts[c].op) {
                wmma_pend.push((c, ww, vw, 0));
            }
            wmma_pend.retain(|&(_, ww, vw, dist)| dist < ww.max(vw));
        }
        done[c] = true;
        while lowest < n && done[lowest] {
            lowest += 1;
        }
        for &(s, lat) in &g.succs[c] {
            ready_time[s] = ready_time[s].max(t + lat);
            indeg[s] -= 1;
            if indeg[s] == 0 {
                ready.push(s);
            }
        }
    }
    let est_after = estimate(g, costs, &order);
    ListResult { perm: order, est_before, est_after, peak_before, peak_after, limit_eff, window }
}

/// Try several scheduling windows (how far past the oldest unscheduled instruction candidates may
/// come from); keep the best estimate that stays within the pressure limit, else the original order.
pub fn schedule_best(
    m: &MFunction,
    insts: &[MInst],
    g: &Graph,
    live_in: &HashSet<VReg>,
    live_out: &HashSet<VReg>,
    limit: i64,
    fast: bool,
) -> ListResult {
    let mut best: Option<ListResult> = None;
    let mut first: Option<ListResult> = None;
    let windows: &[usize] = if fast { &[usize::MAX, 100] } else { &[usize::MAX, 400, 200, 100, 50, 25] };
    let pre = prepare(m, insts, g, live_in, live_out);
    for &w in windows {
        let r = schedule_with(m, insts, g, live_in, live_out, &pre, limit, w);
        if r.peak_after <= r.limit_eff && best.as_ref().map_or(true, |b| r.est_after < b.est_after) {
            best = Some(ListResult { perm: r.perm.clone(), ..r });
        } else if first.is_none() {
            first = Some(r);
        }
    }
    match best {
        Some(b) => b,
        None => {
            let f = first.unwrap();
            ListResult { perm: (0..g.n).collect(), est_after: f.est_before, peak_after: f.peak_before, ..f }
        }
    }
}