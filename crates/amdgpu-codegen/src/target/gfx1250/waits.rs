//! gfx1250 waits (docs/gfx1250-plan.md G2): the shared wait pass decides WHERE the program must wait and for how many of the youngest
//! memory operations (gfx950's combined `vmcnt` / `lgkmcnt` semantics); this pass turns each such wait into the gfx1250 split counters by
//! simulating the outstanding operations, and adds the XCNT waits.
//!
//! Counters (target-gfx1250.md section 4): LOADcnt (vector-memory loads, atomics with return), STOREcnt (stores, atomics without return),
//! DScnt (LDS), KMcnt (scalar memory, out of order: only a wait for 0 identifies an operation), XCNT (the address translation of every
//! vector / scalar memory operation: its address and data registers may be overwritten only after it; vector operations in order, scalar
//! ones out of order). TENSORcnt / ASYNCcnt are never waited automatically (explicit `WaitTensor` / `WaitCounter`).
//!
//! A gfx950 `vmcnt(n)` means: every vector-memory operation except the `n` youngest has completed. With the youngest operations known
//! (the `known` suffix of the queue; older ones possibly unknown at a block entry), the loads among the youngest `n` bound LOADcnt and
//! the stores bound STOREcnt; youngest positions beyond the known suffix may be either. `lgkmcnt(n)` likewise for DScnt, and KMcnt 0
//! whenever a scalar load may be among the older operations. Every block that ends with translations pending waits XCNT 0 there, so
//! every block starts XCNT-clean.

use crate::mir::*;
use crate::regalloc::Alloc;
use crate::sched::effects::{effects, Fence, Space, SCC, VCC};
use std::collections::HashSet;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Load,
    Store,
    Ds,
    Km,
}

#[derive(Clone, Debug)]
struct Pending {
    kind: Kind,
    /// physical registers it reads after issue (address, data): XCNT
    srcs: Vec<u32>,
    xlate: bool,
}

#[derive(Clone, Debug, Default, PartialEq)]
struct State {
    /// vector-memory queue (Load / Store), oldest first, and the classes older unknown operations may have (bit per `Kind`)
    vm: Vec<Pending>,
    vm_unk: u8,
    /// LDS + scalar queue (Ds / Km)
    lg: Vec<Pending>,
    lg_unk: u8,
}

fn bit(k: Kind) -> u8 {
    match k {
        Kind::Load => 1,
        Kind::Store => 2,
        Kind::Ds => 4,
        Kind::Km => 8,
    }
}

/// The join of two queue states: the longest common suffix (by class) stays known (a translation still pending on either path stays
/// pending, its registers the union); everything older becomes unknown, with the classes it may have.
fn join_queue(a: &[Pending], au: u8, b: &[Pending], bu: u8) -> (Vec<Pending>, u8) {
    let mut n = 0;
    while n < a.len() && n < b.len() && a[a.len() - 1 - n].kind == b[b.len() - 1 - n].kind {
        n += 1;
    }
    let mut unk = au | bu;
    for p in a[..a.len() - n].iter().chain(b[..b.len() - n].iter()) {
        unk |= bit(p.kind);
    }
    let q: Vec<Pending> = (0..n)
        .rev()
        .map(|i| {
            let (x, y) = (&a[a.len() - 1 - i], &b[b.len() - 1 - i]);
            let mut srcs = x.srcs.clone();
            for r in &y.srcs {
                if !srcs.contains(r) {
                    srcs.push(*r);
                }
            }
            Pending { kind: x.kind, srcs, xlate: x.xlate || y.xlate }
        })
        .collect();
    (q, unk)
}

fn join_state(a: &State, b: &State) -> State {
    let (vm, vm_unk) = join_queue(&a.vm, a.vm_unk, &b.vm, b.vm_unk);
    let (lg, lg_unk) = join_queue(&a.lg, a.lg_unk, &b.lg, b.lg_unk);
    State { vm, vm_unk, lg, lg_unk }
}

impl PartialEq for Pending {
    fn eq(&self, o: &Pending) -> bool {
        self.kind == o.kind && self.srcs == o.srcs && self.xlate == o.xlate
    }
}

const LOAD_MAX: u32 = 63;
const STORE_MAX: u32 = 63;
const DS_MAX: u32 = 63;
const KM_MAX: u32 = 31;
const X_MAX: u32 = 63;

/// Physical register keys: VGPR n -> n, AGPR -> 0x1_0000 + n, SGPR n -> 0x2_0000 + n, VCC / SCC.
fn phys_keys(m: &MFunction, a: &Alloc, slots: &[u32]) -> Vec<u32> {
    let mut out = Vec::new();
    for &s in slots {
        if s == VCC {
            out.push(0x3_0000);
            continue;
        }
        if s == SCC {
            continue;
        }
        let (t, off) = (s / 16, s % 16);
        let Some(&p) = a.phys.get(t as usize) else { continue };
        let c = m.vreg_class(t);
        out.push(if c.is_agpr() { 0x1_0000 + (p - AGPR_TAG) + off } else if c.is_scalar() { 0x2_0000 + p + off } else { p + off });
    }
    out
}

/// The per-instruction plan: lines before instruction `i` of block `b`, replacement lines for the gfx950 waits, lines at a block's end.
#[derive(Default)]
pub struct Plan {
    pub before: std::collections::HashMap<(usize, usize), Vec<String>>,
    pub replace: std::collections::HashMap<(usize, usize), Vec<String>>,
    pub end: std::collections::HashMap<usize, Vec<String>>,
}

/// Bound for class `k` among the youngest `n` operations of `q`. Positions beyond the known suffix count as class `k` only when the
/// unknown older operations can be of no other class (`unk` = exactly `k`): then they are exactly such operations.
fn bound(q: &[Pending], unk: u8, n: usize, k: Kind) -> u32 {
    if unk == bit(k) && n > q.len() {
        return (q.iter().filter(|p| p.kind == k).count() + (n - q.len())) as u32;
    }
    let unknown = unk != 0;
    // Beyond the known suffix (`unknown`: the operations before this block's entry) the kinds are not known: counting them as class `k`
    // would allow MORE outstanding operations of that class than there are younger ones, i.e. too weak a wait (an older load waited
    // with a count that included younger stores: the MLA `_wsstd_nowait` loop). The safe bound counts only the known ones: every
    // operation of class `k` beyond them is older than the target or the target itself.
    let known = q.len().min(n);
    let mut c = q[q.len() - known..].iter().filter(|p| p.kind == k).count();
    // (`AMDC_WAIT_BOUND_OLD`: the old, too weak bound - only for A/B timing, never for code that runs in production)
    if unknown && n > q.len() && std::env::var("AMDC_WAIT_BOUND_OLD").is_ok() {
        c += n - q.len();
    }
    c as u32
}

/// Completes the operations of kind `k` except the youngest `keep` of that kind (in-order counters).
fn complete(q: &mut Vec<Pending>, k: Kind, keep: u32) {
    let total = q.iter().filter(|p| p.kind == k).count() as u32;
    let mut drop = total.saturating_sub(keep);
    q.retain(|p| {
        if p.kind == k && drop > 0 {
            drop -= 1;
            false
        } else {
            true
        }
    });
}

pub fn plan(m: &MFunction, a: &Alloc) -> Plan {
    // (`AMDC_WAIT_JOIN_OLD`: the former per-block entry - a block with several predecessors starts with everything unknown; A/B only)
    let old = std::env::var("AMDC_WAIT_JOIN_OLD").is_ok();
    let nb = m.blocks.len();
    let idx: std::collections::HashMap<u32, usize> = m.blocks.iter().enumerate().map(|(i, b)| (b.label, i)).collect();
    let succs: Vec<Vec<usize>> = m
        .blocks
        .iter()
        .map(|b| match &b.term {
            Term::Goto(t) => vec![idx[t]],
            Term::CondGoto { target, fall, .. } => vec![idx[target], idx[fall]],
            Term::Endpgm => vec![],
        })
        .collect();
    let all = State { vm_unk: bit(Kind::Load) | bit(Kind::Store), lg_unk: bit(Kind::Ds) | bit(Kind::Km), ..Default::default() };
    // the entry state of every block: the join of its predecessors' exit states over the whole control-flow graph (back edges and several
    // entries included), to a fixpoint; the join only shrinks known suffixes and grows the unknown classes, so it terminates
    let mut entry: Vec<Option<State>> = vec![None; nb];
    if nb > 0 {
        entry[0] = Some(State::default());
    }
    if old {
        let mut preds = vec![0usize; nb];
        let mut sole: Vec<Option<usize>> = vec![None; nb];
        for (bi, ss) in succs.iter().enumerate() {
            for &s in ss {
                preds[s] += 1;
                sole[s] = Some(bi);
            }
        }
        let mut outs: Vec<Option<State>> = vec![None; nb];
        for bi in 0..nb {
            let st = match (bi, preds[bi], sole[bi]) {
                (0, 0, _) => State::default(),
                (_, 1, Some(p)) if p < bi => outs[p].clone().unwrap_or(all.clone()),
                _ => all.clone(),
            };
            entry[bi] = Some(st.clone());
            let mut scratch = Plan::default();
            outs[bi] = Some(run_block(m, a, bi, st, &mut scratch));
        }
    } else {
        for _round in 0..64 {
            let mut changed = false;
            for bi in 0..nb {
                let Some(st) = entry[bi].clone() else { continue };
                let mut scratch = Plan::default();
                let out = run_block(m, a, bi, st, &mut scratch);
                for &s in &succs[bi] {
                    let new = match &entry[s] {
                        None => out.clone(),
                        Some(e) => join_state(e, &out),
                    };
                    if entry[s].as_ref() != Some(&new) {
                        entry[s] = Some(new);
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
            if _round == 63 {
                // (no fixpoint: every block that has predecessors starts unknown - the conservative entry)
                for (bi, e) in entry.iter_mut().enumerate() {
                    if bi > 0 {
                        *e = Some(all.clone());
                    }
                }
            }
        }
    }
    let mut plan = Plan::default();
    for bi in 0..nb {
        let st = entry[bi].clone().unwrap_or(all.clone());
        run_block(m, a, bi, st, &mut plan);
    }
    plan
}

/// One block's waits from its entry state (the plan's lines for it), and its exit state.
fn run_block(m: &MFunction, a: &Alloc, bi: usize, st: State, plan: &mut Plan) -> State {
    let b = &m.blocks[bi];
    {
        let mut st = st;
        for (ii, inst) in b.insts.iter().enumerate() {
            let e = effects(m, inst);
            // the gfx950 waits -> split counters
            let (vm, lg) = match e.fence {
                Fence::WaitVm(n) => (Some(n as usize), None),
                Fence::WaitLgkm(n) => (None, Some(n as usize)),
                Fence::WaitBoth(v, l) => (Some(v as usize), Some(l as usize)),
                _ => (None, None),
            };
            if matches!(inst.op, MOp::SWaitVm | MOp::SWaitLgkm | MOp::SWaitCnt) {
                let mut lines = Vec::new();
                if let Some(n) = vm {
                    if st.vm.len() > n || st.vm_unk != 0 {
                        let k = st.vm.len();
                        let l = bound(&st.vm, st.vm_unk, n, Kind::Load).min(LOAD_MAX);
                        let s = bound(&st.vm, st.vm_unk, n, Kind::Store).min(STORE_MAX);
                        let (ql, qs) = (st.vm.iter().filter(|p| p.kind == Kind::Load).count() as u32, st.vm.iter().filter(|p| p.kind == Kind::Store).count() as u32);
                        // (a class the unknown older operations cannot have needs a wait only for its known operations)
                        let (ul, us) = (st.vm_unk & bit(Kind::Load) != 0, st.vm_unk & bit(Kind::Store) != 0);
                        if ul || ql > l {
                            lines.push(format!("s_wait_loadcnt {l:#x}"));
                        }
                        if us || qs > s {
                            lines.push(format!("s_wait_storecnt {s:#x}"));
                        }
                        complete(&mut st.vm, Kind::Load, l);
                        complete(&mut st.vm, Kind::Store, s);
                        // the unknown older operations are older than the youngest n: complete when n <= the known suffix (otherwise some of
                        // them are among the youngest n and still pending)
                        if n <= k {
                            st.vm_unk = 0;
                        }
                    }
                }
                if let Some(n) = lg {
                    if st.lg.len() > n || st.lg_unk != 0 {
                        let k = st.lg.len();
                        let d = bound(&st.lg, st.lg_unk, n, Kind::Ds).min(DS_MAX);
                        let qd = st.lg.iter().filter(|p| p.kind == Kind::Ds).count() as u32;
                        let ud = st.lg_unk & bit(Kind::Ds) != 0;
                        if ud || qd > d {
                            lines.push(format!("s_wait_dscnt {d:#x}"));
                        }
                        // scalar loads complete out of order: any among the older operations (known, or possibly among the unknown ones)
                        // -> wait for all of them
                        let older = st.lg.len().saturating_sub(n);
                        let km_older = st.lg_unk & bit(Kind::Km) != 0 || st.lg[..older].iter().any(|p| p.kind == Kind::Km);
                        if km_older {
                            lines.push("s_wait_kmcnt 0x0".to_string());
                            st.lg.retain(|p| p.kind != Kind::Km);
                            st.lg_unk &= !bit(Kind::Km);
                        }
                        complete(&mut st.lg, Kind::Ds, d);
                        if n <= k {
                            st.lg_unk = 0;
                        }
                    }
                }
                if std::env::var("AMDC_WAIT_DEBUG").is_ok() {
                    eprintln!("wait b{bi} i{ii}: gfx950 vm {vm:?} lgkm {lg:?} -> {lines:?}");
                }
                plan.replace.insert((bi, ii), lines);
                continue;
            }
            // explicit split waits
            if inst.op == MOp::SWaitCtr {
                let (c, n) = ((inst.imm >> 8) as usize, (inst.imm & 0xff) as u32);
                // (an explicit wait leaving at most n of a class: the unknown older ones of that class are done when the known ones of
                // the class already number n or more)
                let known = |q: &Vec<Pending>, k: Kind| q.iter().filter(|p| p.kind == k).count() as u32;
                match c {
                    0 => {
                        if known(&st.vm, Kind::Load) >= n {
                            st.vm_unk &= !bit(Kind::Load);
                        }
                        complete(&mut st.vm, Kind::Load, n)
                    }
                    1 => {
                        if known(&st.vm, Kind::Store) >= n {
                            st.vm_unk &= !bit(Kind::Store);
                        }
                        complete(&mut st.vm, Kind::Store, n)
                    }
                    2 => {
                        if known(&st.lg, Kind::Ds) >= n {
                            st.lg_unk &= !bit(Kind::Ds);
                        }
                        complete(&mut st.lg, Kind::Ds, n)
                    }
                    3 if n == 0 => {
                        st.lg.retain(|p| p.kind != Kind::Km);
                        st.lg_unk &= !bit(Kind::Km);
                    }
                    _ => {}
                }
                continue;
            }
            // XCNT: an operation overwriting a register a pending memory operation still reads waits for its translation
            let writes: HashSet<u32> = phys_keys(m, a, &e.writes).into_iter().collect();
            if !writes.is_empty() {
                let all: Vec<&Pending> = st.vm.iter().chain(st.lg.iter()).filter(|p| p.xlate).collect();
                // the vector ones are in order (the queue order); a scalar one anywhere forces 0
                let hit_vm = st.vm.iter().rposition(|p| p.xlate && p.srcs.iter().any(|r| writes.contains(r)));
                let hit_km = st.lg.iter().any(|p| p.xlate && p.srcs.iter().any(|r| writes.contains(r)));
                if hit_vm.is_some() || hit_km {
                    let km_pending = st.lg.iter().any(|p| p.xlate);
                    let x = match hit_vm {
                        Some(i) if !hit_km && !km_pending => st.vm[i + 1..].iter().filter(|p| p.xlate).count() as u32,
                        _ => 0,
                    }
                    .min(X_MAX);
                    let _ = all;
                    plan.before.entry((bi, ii)).or_default().push(format!("s_wait_xcnt {x:#x}"));
                    let mut keep = x;
                    for p in st.vm.iter_mut().rev() {
                        if p.xlate {
                            if keep > 0 {
                                keep -= 1;
                            } else {
                                p.xlate = false;
                            }
                        }
                    }
                    if x == 0 {
                        for p in st.lg.iter_mut() {
                            p.xlate = false;
                        }
                    }
                }
            }
            // the device-scope cache maintenance of the fences: `global_wb` completes on STOREcnt, `global_inv` on LOADcnt (LLVM
            // SIGfx12CacheControl waits for them on those counters); they are fences, not memory accesses, in the effects model, so without
            // this the explicit wait that follows them would see nothing outstanding and be dropped
            if inst.op == MOp::BufferWbl2 {
                st.vm.push(Pending { kind: Kind::Store, srcs: Vec::new(), xlate: false });
            } else if inst.op == MOp::BufferInv {
                st.vm.push(Pending { kind: Kind::Load, srcs: Vec::new(), xlate: false });
            }
            // the new memory operation
            if e.smem {
                st.lg.push(Pending { kind: Kind::Km, srcs: phys_keys(m, a, &e.reads), xlate: super::xnack() });
            } else if let Some(ma) = &e.mem {
                let srcs = phys_keys(m, a, &e.reads);
                match ma.space {
                    Space::Global => {
                        let kind = if !e.writes.is_empty() { Kind::Load } else { Kind::Store };
                        st.vm.push(Pending { kind, srcs, xlate: super::xnack() });
                    }
                    Space::Lds => st.lg.push(Pending { kind: Kind::Ds, srcs, xlate: false }),
                }
            }
        }
        let pending_x = st.vm.iter().chain(st.lg.iter()).any(|p| p.xlate);
        if pending_x && !matches!(b.term, Term::Endpgm) {
            plan.end.insert(bi, vec!["s_wait_xcnt 0x0".to_string()]);
            for p in st.vm.iter_mut().chain(st.lg.iter_mut()) {
                p.xlate = false;
            }
        }
        st
    }
}
