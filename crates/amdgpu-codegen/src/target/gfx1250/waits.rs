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

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct RegBits([u64; 22]);

impl Default for RegBits {
    fn default() -> Self {
        Self([0; 22])
    }
}

impl RegBits {
    #[inline]
    fn set(&mut self, bit: usize) {
        if bit < 22 * 64 {
            self.0[bit >> 6] |= 1u64 << (bit & 63);
        }
    }
    #[inline]
    fn is_empty(&self) -> bool {
        self.0.iter().all(|&w| w == 0)
    }
    #[inline]
    fn hits(&self, o: &Self) -> bool {
        let mut acc = 0u64;
        for i in 0..22 {
            acc |= self.0[i] & o.0[i];
        }
        acc != 0
    }
    #[inline]
    fn or(&self, o: &Self) -> Self {
        let mut out = [0u64; 22];
        for i in 0..22 {
            out[i] = self.0[i] | o.0[i];
        }
        Self(out)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Load,
    Store,
    Async,
    Ds,
    Km,
}

#[derive(Clone, Copy, Debug)]
struct Pending {
    kind: Kind,
    /// physical registers it reads after issue (address, data): XCNT
    srcs: RegBits,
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
        Kind::Async => 16,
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
            Pending { kind: x.kind, srcs: x.srcs.or(&y.srcs), xlate: x.xlate || y.xlate }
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
const X_MAX: u32 = 63;

/// Physical register keys: VGPR n -> n (0..1088), AGPR -> 1088..1216, SGPR n -> 1216..1407, VCC -> 1407.
fn phys_keys(m: &MFunction, a: &Alloc, slots: &[u32]) -> RegBits {
    let mut out = RegBits::default();
    for &s in slots {
        if s == VCC {
            out.set(1407);
            continue;
        }
        if s == SCC {
            continue;
        }
        let (t, off) = (s / 16, s % 16);
        let Some(&p) = a.phys.get(t as usize) else { continue };
        if p == u32::MAX {
            continue;
        }
        let c = m.vreg_class(t);
        let bit = if c.is_agpr() {
            1088 + ((p - AGPR_TAG) + off) as usize
        } else if c.is_scalar() {
            1216 + (p + off) as usize
        } else {
            (p + off) as usize
        };
        out.set(bit);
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

/// Bound for class `k` among the youngest `n` Load/Store operations of `q` (`Kind::Async` is excluded: `SWaitVm` counts only Load/Store).
/// Positions beyond the known suffix count as class `k` only when the unknown older Load/Store operations can be of no other class (`unk_ls` = exactly `k`).
fn bound(q: &[Pending], unk: u8, n: usize, k: Kind) -> u32 {
    let unk_ls = unk & (bit(Kind::Load) | bit(Kind::Store) | bit(Kind::Ds) | bit(Kind::Km));
    let q_ls: Vec<&Pending> = q.iter().filter(|p| p.kind != Kind::Async).collect();
    if unk_ls == bit(k) && n > q_ls.len() {
        return (q_ls.iter().filter(|p| p.kind == k).count() + (n - q_ls.len())) as u32;
    }
    let unknown = unk_ls != 0;
    let known = q_ls.len().min(n);
    let mut c = q_ls[q_ls.len() - known..].iter().filter(|p| p.kind == k).count();
    if unknown && n > q_ls.len() && crate::env_flags::get(|f| f.wait_bound_old, || std::env::var_os("AMDC_WAIT_BOUND_OLD").is_some()) {
        c += n - q_ls.len();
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

#[derive(Clone, Copy)]
struct PreWait {
    op: MOp,
    imm: i64,
    auto: bool,
    vm_lg: (Option<usize>, Option<usize>),
    writes: RegBits,
    srcs: RegBits,
    mem_push: Option<(bool /* lg */, Kind, bool /* xlate */)>,
}

pub fn plan(m: &MFunction, a: &Alloc) -> Plan {
    // (`AMDC_WAIT_JOIN_OLD`: the former per-block entry - a block with several predecessors starts with everything unknown; A/B only)
    let old = crate::env_flags::get(|f| f.wait_join_old, || std::env::var_os("AMDC_WAIT_JOIN_OLD").is_some());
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
    let xn = super::xnack();
    let pre: Vec<Vec<PreWait>> = m
        .blocks
        .iter()
        .map(|b| {
            b.insts
                .iter()
                .map(|inst| {
                    let e = effects(m, inst);
                    let vm_lg = match e.fence {
                        Fence::WaitVm(n) => (Some(n as usize), None),
                        Fence::WaitLgkm(n) => (None, Some(n as usize)),
                        Fence::WaitBoth(v, l) => (Some(v as usize), Some(l as usize)),
                        _ => (None, None),
                    };
                    let writes = if xn { phys_keys(m, a, &e.writes) } else { RegBits::default() };
                    let mut srcs = RegBits::default();
                    let mem_push = if e.smem {
                        if xn { srcs = phys_keys(m, a, &e.reads); }
                        Some((true, Kind::Km, xn))
                    } else if let Some(ma) = &e.mem {
                        match ma.space {
                            Space::Global => {
                                if xn { srcs = phys_keys(m, a, &e.reads); }
                                Some((false, if !e.writes.is_empty() { Kind::Load } else { Kind::Store }, xn))
                            }
                            Space::Lds => Some((true, Kind::Ds, false)),
                        }
                    } else if matches!(inst.op, MOp::GlobalLoadAsyncLds | MOp::GlobalStoreAsyncLds) {
                        if xn { srcs = phys_keys(m, a, &e.reads); }
                        Some((false, Kind::Async, xn))
                    } else {
                        None
                    };
                    PreWait { op: inst.op, imm: inst.imm, auto: inst.auto, vm_lg, writes, srcs, mem_push }
                })
                .collect()
        })
        .collect();
    let all = State { vm_unk: bit(Kind::Load) | bit(Kind::Store) | bit(Kind::Async), lg_unk: bit(Kind::Ds) | bit(Kind::Km), ..Default::default() };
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
            outs[bi] = Some(run_block(m, &pre, bi, st, None));
        }
    } else {
        for _round in 0..64 {
            let mut changed = false;
            for bi in 0..nb {
                let Some(st) = entry[bi].clone() else { continue };
                let out = run_block(m, &pre, bi, st, None);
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
        run_block(m, &pre, bi, st, Some(&mut plan));
    }
    plan
}

/// One block's waits from its entry state (the plan's lines for it when `plan` is `Some`), and its exit state.
fn run_block(m: &MFunction, pre: &[Vec<PreWait>], bi: usize, mut st: State, mut plan: Option<&mut Plan>) -> State {
    let b = &m.blocks[bi];
    let wdbg = plan.is_some() && crate::env_flags::get(|f| f.wait_debug, || std::env::var_os("AMDC_WAIT_DEBUG").is_some());
    for (ii, pw) in pre[bi].iter().enumerate() {
        let (vm, lg) = pw.vm_lg;
        if matches!(pw.op, MOp::SWaitVm | MOp::SWaitLgkm | MOp::SWaitCnt) {
            let mut lines = Vec::new();
            if let Some(n) = vm {
                // Automatic `SWaitVm` waits inserted by `sched/waits.rs` guard register reads of
                // `Kind::Load` (loads and returning atomics); plain `Kind::Store` writes no
                // register and must not be drained by `s_wait_storecnt` (which otherwise stalls
                // pipelined HBM / remote xGMI stores across loop iterations). Explicit `wait_vm`
                // (`!pw.auto`) still drains both `loadcnt` and `storecnt`.
                let drain_stores = !(pw.op == MOp::SWaitVm && pw.auto);
                let k = st.vm.iter().filter(|p| p.kind != Kind::Async).count();
                let mask = if drain_stores { bit(Kind::Load) | bit(Kind::Store) } else { bit(Kind::Load) };
                let vm_unk_ls = st.vm_unk & mask;
                if k > n || vm_unk_ls != 0 {
                    let l = bound(&st.vm, st.vm_unk, n, Kind::Load).min(LOAD_MAX);
                    let s = if drain_stores { bound(&st.vm, st.vm_unk, n, Kind::Store).min(STORE_MAX) } else { STORE_MAX };
                    if plan.is_some() {
                        let (ql, qs) = (st.vm.iter().filter(|p| p.kind == Kind::Load).count() as u32, st.vm.iter().filter(|p| p.kind == Kind::Store).count() as u32);
                        let (ul, us) = (st.vm_unk & bit(Kind::Load) != 0, st.vm_unk & bit(Kind::Store) != 0);
                        if ul || ql > l {
                            lines.push(format!("s_wait_loadcnt {l:#x}"));
                        }
                        if drain_stores && (us || qs > s) {
                            lines.push(format!("s_wait_storecnt {s:#x}"));
                        }
                    }
                    complete(&mut st.vm, Kind::Load, l);
                    if drain_stores {
                        complete(&mut st.vm, Kind::Store, s);
                    }
                    if n <= k {
                        st.vm_unk &= !mask;
                    }
                }
            }
            if let Some(n) = lg {
                if st.lg.len() > n || st.lg_unk != 0 {
                    let k = st.lg.len();
                    let d = bound(&st.lg, st.lg_unk, n, Kind::Ds).min(DS_MAX);
                    if plan.is_some() {
                        let qd = st.lg.iter().filter(|p| p.kind == Kind::Ds).count() as u32;
                        let ud = st.lg_unk & bit(Kind::Ds) != 0;
                        if ud || qd > d {
                            lines.push(format!("s_wait_dscnt {d:#x}"));
                        }
                    }
                    let older = st.lg.len().saturating_sub(n);
                    let km_older = st.lg_unk & bit(Kind::Km) != 0 || st.lg[..older].iter().any(|p| p.kind == Kind::Km);
                    if km_older {
                        if plan.is_some() {
                            lines.push("s_wait_kmcnt 0x0".to_string());
                        }
                        st.lg.retain(|p| p.kind != Kind::Km);
                        st.lg_unk &= !bit(Kind::Km);
                    }
                    complete(&mut st.lg, Kind::Ds, d);
                    if n <= k {
                        st.lg_unk = 0;
                    }
                }
            }
            if wdbg {
                eprintln!("wait b{bi} i{ii}: gfx950 vm {vm:?} lgkm {lg:?} -> {lines:?}");
            }
            if let Some(pl) = plan.as_mut() {
                pl.replace.insert((bi, ii), lines);
            }
            continue;
        }
        if pw.op == MOp::SWaitCtr {
            let (c, n) = ((pw.imm >> 8) as usize, (pw.imm & 0xff) as u32);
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
                4 => {
                    if n == 0 {
                        for p in st.vm.iter_mut().chain(st.lg.iter_mut()) {
                            p.xlate = false;
                        }
                    } else if !st.lg.iter().any(|p| p.xlate) {
                        let mut keep = n;
                        for p in st.vm.iter_mut().rev() {
                            if p.xlate {
                                if keep > 0 {
                                    keep -= 1;
                                } else {
                                    p.xlate = false;
                                }
                            }
                        }
                    }
                }
                5 => {
                    if known(&st.vm, Kind::Async) >= n {
                        st.vm_unk &= !bit(Kind::Async);
                    }
                    complete(&mut st.vm, Kind::Async, n)
                }
                _ => {}
            }
            continue;
        }
        if !pw.writes.is_empty() {
            let hit_vm = st.vm.iter().rposition(|p| p.xlate && p.srcs.hits(&pw.writes));
            let hit_km = st.lg.iter().any(|p| p.xlate && p.srcs.hits(&pw.writes));
            if hit_vm.is_some() || hit_km {
                let km_pending = st.lg.iter().any(|p| p.xlate);
                let x = match hit_vm {
                    Some(i) if !hit_km && !km_pending => st.vm[i + 1..].iter().filter(|p| p.xlate).count() as u32,
                    _ => 0,
                }
                .min(X_MAX);
                if let Some(pl) = plan.as_mut() {
                    pl.before.entry((bi, ii)).or_default().push(format!("s_wait_xcnt {x:#x}"));
                }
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
        if matches!(pw.op, MOp::BufferWbl2 | MOp::BufferWbl2Sys) {
            st.vm.push(Pending { kind: Kind::Store, srcs: RegBits::default(), xlate: false });
        } else if matches!(pw.op, MOp::BufferInv | MOp::BufferInvSys) {
            st.vm.push(Pending { kind: Kind::Load, srcs: RegBits::default(), xlate: false });
        }
        if let Some((is_lg, kind, xlate)) = pw.mem_push {
            let item = Pending { kind, srcs: pw.srcs, xlate };
            if is_lg {
                st.lg.push(item);
            } else {
                st.vm.push(item);
            }
        }
    }
    let pending_x = st.vm.iter().chain(st.lg.iter()).any(|p| p.xlate);
    if pending_x && !matches!(b.term, Term::Endpgm) {
        if let Some(pl) = plan.as_mut() {
            pl.end.insert(bi, vec!["s_wait_xcnt 0x0".to_string()]);
        }
        for p in st.vm.iter_mut().chain(st.lg.iter_mut()) {
            p.xlate = false;
        }
    }
    st
}
