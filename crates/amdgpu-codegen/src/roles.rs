//! Per-wave-role control flow of a kernel whose waves branch on their wave index (the vendor's persistent GEMM: a switch on
//! TTMP8[29:25], the wave's index in its workgroup, selects each wave's code). The index never changes during a wave's life, so a path that
//! takes the switch to one role's code and later another role's code is infeasible; analyses over the plain CFG (register liveness, the
//! wait planner's reaching events) join such paths and see values / events of one role inside another role's code.
//!
//! `role_cfg` runs a forward constant propagation over the SALU values derived from the wave index, once per index value, and decides every
//! conditional branch whose SCC it can evaluate: per role, the successor lists without the infeasible edges and the reachable blocks. A
//! branch it cannot decide keeps both edges (sound: a superset of the feasible paths).

use crate::mir::*;
use std::collections::{HashMap, HashSet};

pub struct RoleCfg {
    /// the number of wave indices (workgroup size / wave size)
    pub roles: usize,
    /// per role: per block, the feasible successors (empty for unreachable blocks)
    pub succs: Vec<Vec<Vec<usize>>>,
    /// per role: per block, reachable
    pub reach: Vec<Vec<bool>>,
    /// the conditional branches decided for at least one role
    pub decided: usize,
}

fn root(m: &MFunction, r: VReg) -> VReg {
    let mut t = r;
    for _ in 0..16 {
        match m.alias.get(&t) {
            Some(&(u, _)) => t = u,
            None => break,
        }
    }
    t
}

fn writes_scc(op: MOp) -> bool {
    // (a verbatim instruction may write SCC: its effects are not modelled)
    crate::op_attrs::attrs(op).scc_write || op == MOp::RawInst
}

/// (pred, unsigned) of a scalar compare; pred as `cmp_code`'s low nibble
fn scmp(i: &MInst) -> Option<(i64, bool)> {
    match i.op {
        MOp::SCmpG => {
            let p = i.imm & 15;
            let t = (i.imm >> 4) & 15;
            if t == 0 {
                return None;
            }
            Some((p, t == 2))
        }
        MOp::SCmpEqU32 => Some((4, true)),
        MOp::SCmpLtI32 => Some((0, false)),
        MOp::SCmpGeU32 => Some((3, true)),
        MOp::SCmpLeU32 => Some((1, true)),
        _ => None,
    }
}

fn cmp_eval(p: i64, unsigned: bool, a: i64, b: i64) -> Option<bool> {
    let (x, y) = if unsigned { ((a as u32) as i64, (b as u32) as i64) } else { ((a as i32) as i64, (b as i32) as i64) };
    Some(match p {
        0 => x < y,
        1 => x <= y,
        2 => x > y,
        3 => x >= y,
        4 => x == y,
        5 | 6 => x != y,
        _ => return None,
    })
}

/// The per-role CFG, or None when the kernel does not branch on the wave index (no `s_bfe_u32 x, ttmp8, [29:25]`) or no branch is decided.
pub fn role_cfg(m: &MFunction, succs: &[Vec<usize>]) -> Option<RoleCfg> {
    let nb = m.blocks.len();
    let label_to_block: HashMap<u32, usize> = m.blocks.iter().enumerate().map(|(i, b)| (b.label, i)).collect();
    // the TTMP8 reads and the wave-index extractions
    let mut ttmp8: HashSet<VReg> = HashSet::new();
    for b in &m.blocks {
        for i in &b.insts {
            if i.op == MOp::SReadTtmp && i.imm == 8 {
                if let Some(d) = i.dst {
                    ttmp8.insert(root(m, d));
                }
            }
        }
    }
    let is_wave_index = |i: &MInst| -> bool {
        i.op == MOp::SBfeU32
            && matches!(i.srcs.first(), Some(Src::Reg(r)) if ttmp8.contains(&root(m, *r)))
            && matches!(i.srcs.get(1), Some(Src::Imm(k)) if (*k & 31) == 25 && ((*k >> 16) & 0x7f) == 5)
    };
    // (an extraction of bits 29:25 from TTMP8 or from a copy of it)
    let is_wi_imm = |i: &MInst| i.op == MOp::SBfeU32 && matches!(i.srcs.get(1), Some(Src::Imm(k)) if (*k & 31) == 25 && ((*k >> 16) & 0x7f) == 5);
    if ttmp8.is_empty() || !m.blocks.iter().any(|b| b.insts.iter().any(|i| is_wi_imm(i))) {
        return None;
    }
    let _ = &is_wave_index;
    // the tracked registers: the SGPR values derived (transitively, by SALU) from the wave index
    let mut cand: HashSet<VReg> = HashSet::new();
    loop {
        let before = cand.len();
        for b in &m.blocks {
            for i in &b.insts {
                let Some(d) = i.dst else { continue };
                let d = root(m, d);
                if m.vreg_class(d) != RClass::S1 {
                    continue;
                }
                let from = (i.op == MOp::SReadTtmp && i.imm == 8) || i.uses().iter().any(|u| cand.contains(&root(m, *u)));
                if from {
                    cand.insert(d);
                }
            }
        }
        if cand.len() == before {
            break;
        }
    }
    let waves = ((m.workgroup_size + 31) / 32).max(1) as usize;
    let mut out = RoleCfg { roles: waves, succs: Vec::new(), reach: Vec::new(), decided: 0 };
    let mut decided_any: HashSet<usize> = HashSet::new();
    type State = HashMap<VReg, i64>;
    for role in 0..waves {
        let mut inn: Vec<Option<State>> = vec![None; nb];
        let mut decided_succ: Vec<Option<Vec<usize>>> = vec![None; nb];
        inn[0] = Some(State::new());
        let mut work: Vec<usize> = vec![0];
        let mut guard = 0usize;
        while let Some(bi) = work.pop() {
            guard += 1;
            if guard > 200 * nb + 10_000 {
                return None;
            }
            let mut st = inn[bi].clone().unwrap_or_default();
            let mut scc: Option<bool> = None;
            for i in &m.blocks[bi].insts {
                let val = |st: &State, s: &Src| -> Option<i64> {
                    match s {
                        Src::Imm(k) => Some(*k),
                        Src::Reg(r) => st.get(&root(m, *r)).copied(),
                        _ => None,
                    }
                };
                if let Some((p, u)) = scmp(i) {
                    let (a, b) = (i.srcs.first().and_then(|s| val(&st, s)), i.srcs.get(1).and_then(|s| val(&st, s)));
                    scc = match (a, b) {
                        (Some(a), Some(b)) => cmp_eval(p, u, a, b),
                        _ => None,
                    };
                } else if writes_scc(i.op) {
                    scc = None;
                }
                if let Some(d) = i.dst {
                    let d = root(m, d);
                    if !cand.contains(&d) {
                        continue;
                    }
                    let a = i.srcs.first().and_then(|s| val(&st, s));
                    let b = i.srcs.get(1).and_then(|s| val(&st, s));
                    const T8: i64 = i64::MIN;
                    let v: Option<i64> = if i.op == MOp::SReadTtmp && i.imm == 8 {
                        Some(T8)
                    } else if is_wi_imm(i) && a == Some(T8) {
                        Some(role as i64)
                    } else if a == Some(T8) || b == Some(T8) {
                        // (a copy of TTMP8 stays the symbol; any other use of it is unknown)
                        if i.op == MOp::SMovB32 { Some(T8) } else { None }
                    } else {
                        match (i.op, a, b) {
                            (MOp::SMovB32, Some(a), _) => Some(a),
                            (MOp::SAndB32, Some(a), Some(b)) => Some(a & b),
                            (MOp::SOrB32, Some(a), Some(b)) => Some(a | b),
                            (MOp::SLshrB32, Some(a), Some(b)) => Some(((a as u32) >> (b & 31)) as i64),
                            (MOp::SAddU32, Some(a), Some(b)) => Some(((a as u32).wrapping_add(b as u32)) as i64),
                            (MOp::SBfeU32, Some(a), Some(b)) => {
                                let (o, w) = (b & 31, (b >> 16) & 0x7f);
                                Some(if w == 0 { 0 } else { (((a as u32) >> o) & (((1u64 << w.min(32)) - 1) as u32)) as i64 })
                            }
                            _ => None,
                        }
                    };
                    match v {
                        Some(x) => {
                            st.insert(d, x);
                        }
                        None => {
                            st.remove(&d);
                        }
                    }
                }
            }
            // the successors on this role's path
            let next: Vec<usize> = match &m.blocks[bi].term {
                Term::CondGoto { on, target, fall } if matches!(on, Pred::Scc0 | Pred::Scc1) && scc.is_some() => {
                    let taken = scc.unwrap() == matches!(on, Pred::Scc1);
                    let t = if taken { target } else { fall };
                    decided_any.insert(bi);
                    label_to_block.get(t).copied().into_iter().collect()
                }
                _ => succs[bi].clone(),
            };
            decided_succ[bi] = Some(next.clone());
            for s in next {
                let changed = match &mut inn[s] {
                    None => {
                        inn[s] = Some(st.clone());
                        true
                    }
                    Some(old) => {
                        let before = old.len();
                        old.retain(|k, v| st.get(k) == Some(v));
                        old.len() != before
                    }
                };
                if changed || decided_succ[s].is_none() {
                    if !work.contains(&s) {
                        work.push(s);
                    }
                }
            }
        }
        out.reach.push(inn.iter().map(|x| x.is_some()).collect());
        out.succs.push((0..nb).map(|b| if inn[b].is_some() { decided_succ[b].clone().unwrap_or_default() } else { Vec::new() }).collect());
    }
    out.decided = decided_any.len();
    if out.decided == 0 {
        return None;
    }
    Some(out)
}
