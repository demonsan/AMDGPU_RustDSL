//! Lane tuples: one-dword variables that the program always assembles into the same fragment (`frag_cat([v0, v1, .., vN-1])`, the lifted
//! form of a vendor kernel's register tuples once its register assignment is released) become the LANES of one tuple register, so
//!  * a `frag_cat` of a run of those lanes in order is a VIEW of the tuple (no copies) where that is safe: nothing writes those lanes between
//!    the `frag_cat` and its last reader, all in one straight-line run;
//!  * a fragment value whose lanes are only scattered into a run of those lanes (`set_var(v_k, fragN_lane(x, k))`, e.g. a matrix op's
//!    result, a `ds_load_b128`) is produced straight into the tuple (its producer writes the tuple's registers; the lane copies vanish)
//!    where that is safe: nothing reads those lanes between the producer and the last scatter, all in one straight-line run.
//! Anything that does not match stays as it was (copies), so the result is the same program.

use amdgpu_dsl::{stmt_operands, DType, Function, Op, Opnd, Stmt, ValueId, VarId};
use std::collections::{HashMap, HashSet};

#[derive(Default)]
pub struct LanePlan {
    /// groups of variables (lane order) that become one tuple
    pub groups: Vec<Vec<VarId>>,
    /// variable -> (group, lane)
    pub lane: HashMap<VarId, (usize, u8)>,
    /// `frag_cat` values lowered as views: value -> (group, first lane, width)
    pub views: HashMap<ValueId, (usize, u8, u8)>,
    /// fragment values produced straight into a tuple: value -> (group, first lane)
    pub scatter: HashMap<ValueId, (usize, u8)>,
    /// loads produced straight into the tuple of the `frag_cat` that is their only reader: load -> (frag_cat, dword offset)
    pub load_cat: HashMap<ValueId, (ValueId, u8)>,
    /// the `frag_cat`s all of whose parts are such loads: frag_cat -> (the representative frag_cat naming the shared tuple, number of parts)
    pub cat_parts: HashMap<ValueId, (ValueId, usize)>,
    /// single-dword LDS loads whose only reader is `set_var(v, load)`: produced in the variable's register (no copy), when nothing reads or
    /// writes v between the load and the set_var (one straight-line run)
    pub var_scatter: HashMap<ValueId, VarId>,
    /// groups fused into one wider tuple (a fragment assembly covering several groups in order): group -> (super tuple, dword offset)
    pub fused: HashMap<usize, (usize, u8)>,
    /// the super tuples' widths (dwords)
    pub supers: Vec<u8>,
}

fn boundary(st: &Stmt) -> bool {
    matches!(
        st,
        Stmt::GotoIf { .. } | Stmt::Goto { .. } | Stmt::LayoutKey { .. } | Stmt::BeginIf { .. } | Stmt::Else | Stmt::EndIf | Stmt::BeginLoop { .. } | Stmt::EndLoop | Stmt::BreakIf { .. } | Stmt::DeclareVars { .. }
    )
}

/// The variables a statement writes (`set_var` and the in-place variable statements: read and written).
fn written_vars(st: &Stmt) -> Vec<VarId> {
    match st {
        Stmt::SetVar { var, .. } => vec![*var],
        Stmt::BeginLoop { vars, .. } | Stmt::DeclareVars { vars, .. } => vars.clone(),
        _ => {
            let s = format!("{st:?}");
            if !s.starts_with("Var") {
                return Vec::new();
            }
            // (the in-place variable statements name their variable as `var: VarId(n)`)
            let mut out = Vec::new();
            let mut rest = s.as_str();
            while let Some(p) = rest.find("var: VarId(") {
                let t = &rest[p + 11..];
                if let Some(e) = t.find(')') {
                    if let Ok(n) = t[..e].parse::<u32>() {
                        out.push(VarId(n));
                    }
                    rest = &t[e..];
                } else {
                    break;
                }
            }
            out
        }
    }
}

/// The variables a statement reads (operands; the in-place variable statements also read theirs).
fn read_vars(st: &Stmt) -> Vec<VarId> {
    let mut v: Vec<VarId> = stmt_operands(st).into_iter().filter_map(|o| if let Opnd::Var(x) = o { Some(x) } else { None }).collect();
    if !matches!(st, Stmt::SetVar { .. } | Stmt::BeginLoop { .. } | Stmt::DeclareVars { .. }) {
        v.extend(written_vars(st));
    }
    v
}

pub fn plan(f: &Function, uvars: &HashSet<VarId>) -> LanePlan {
    let st = f.stmts();
    let mut p = LanePlan::default();
    // 1. the all-variable fragment concatenations
    let mut seqs: Vec<Vec<VarId>> = Vec::new();
    for s in st {
        if let Stmt::Let { op: Op::FragCat { parts, .. }, .. } = s {
            let vs: Vec<VarId> = parts.iter().filter_map(|o| if let Opnd::Var(x) = o { Some(*x) } else { None }).collect();
            if vs.len() == parts.len() && vs.len() >= 2 {
                let mut d = vs.clone();
                d.sort_unstable_by_key(|x| x.0);
                d.dedup();
                if d.len() == vs.len() {
                    seqs.push(vs);
                }
            }
        }
    }
    seqs.sort_by_key(|s| s.iter().map(|v| v.0).collect::<Vec<u32>>());
    seqs.dedup();
    // 2. maximal sequences (not a contiguous run inside a longer one); every variable in exactly one, of a tuple size
    let contains = |big: &Vec<VarId>, small: &Vec<VarId>| big.len() > small.len() && big.windows(small.len()).any(|w| w == small.as_slice());
    let maximal: Vec<Vec<VarId>> = seqs.iter().filter(|s| !seqs.iter().any(|b| contains(b, s))).cloned().collect();
    let mut owner: HashMap<VarId, usize> = HashMap::new();
    let mut bad: HashSet<usize> = HashSet::new();
    for (g, s) in maximal.iter().enumerate() {
        if !matches!(s.len(), 2 | 4 | 8 | 16) {
            bad.insert(g);
        }
        for v in s {
            let one_dword = matches!(f.var_ty(*v), Some(DType::F32 | DType::I32 | DType::U32)) && !uvars.contains(v);
            if !one_dword {
                bad.insert(g);
            }
            if let Some(&o) = owner.get(v) {
                bad.insert(o);
                bad.insert(g);
            }
            owner.insert(*v, g);
        }
    }
    for (g, s) in maximal.iter().enumerate() {
        if bad.contains(&g) {
            continue;
        }
        let id = p.groups.len();
        for (k, v) in s.iter().enumerate() {
            p.lane.insert(*v, (id, k as u8));
        }
        p.groups.push(s.clone());
    }
    // the readers of every value (statement indices)
    let mut def_at: HashMap<ValueId, usize> = HashMap::new();
    let mut readers: HashMap<ValueId, Vec<usize>> = HashMap::new();
    for (i, s) in st.iter().enumerate() {
        if let Stmt::Let { dst, .. } = s {
            def_at.insert(*dst, i);
        }
        for o in stmt_operands(s) {
            if let Opnd::Val(v) = o {
                readers.entry(v).or_default().push(i);
            }
        }
    }
    // the lanes of a statement's variable writes / reads inside the group
    let lanes_of = |vs: &[VarId], g: usize, lo: u8, hi: u8| vs.iter().any(|v| p.lane.get(v).map_or(false, |&(gg, k)| gg == g && k >= lo && k < hi));
    let straight = |a: usize, b: usize| (a + 1..=b).all(|i| !boundary(&st[i]));
    // 2b. frag_cats of loads: each part a load (one fragment, fully written) whose readers are only frag_cats of exactly the same parts (the same
    // fragment assembled for several matrix ops); all of them share one tuple the loads write directly
    let mut by_parts: HashMap<Vec<ValueId>, Vec<ValueId>> = HashMap::new();
    for s in st.iter() {
        let Stmt::Let { dst, op: Op::FragCat { parts, .. } } = s else { continue };
        let vs: Vec<ValueId> = parts.iter().filter_map(|o| if let Opnd::Val(v) = o { Some(*v) } else { None }).collect();
        if vs.len() == parts.len() && !vs.is_empty() {
            by_parts.entry(vs).or_default().push(*dst);
        }
    }
    for (vs, cats) in &by_parts {
        let mut off = 0u8;
        let mut ok = true;
        let mut items: Vec<(ValueId, u8)> = Vec::new();
        for v in vs {
            let w = match def_at.get(v).map(|&d| &st[d]) {
                Some(Stmt::Let { op: Op::LoadLdsB128 { .. }, .. }) => 4u8,
                Some(Stmt::Let { op: Op::LoadLdsB64 { .. }, .. }) => 2u8,
                _ => {
                    ok = false;
                    break;
                }
            };
            // every reader of the load is one of these frag_cats (each reads it once: the parts are distinct)
            // (other readers: lane reads of the load - views of the same registers)
            let rs = readers.get(v).cloned().unwrap_or_default();
            let is_cat = |r: usize| matches!(&st[r], Stmt::Let { dst, .. } if cats.contains(dst));
            let is_lane = |r: usize| matches!(&st[r], Stmt::Let { op: Op::Frag4Lane { frag: Opnd::Val(f0), .. } | Op::Frag2Lane { frag: Opnd::Val(f0), .. }, .. } if f0 == v);
            if items.iter().any(|(x, _)| x == v) || rs.iter().any(|&r| !is_cat(r) && !is_lane(r)) || rs.iter().filter(|&&r| is_cat(r)).count() != cats.len() {
                ok = false;
                break;
            }
            items.push((*v, off));
            off += w;
        }
        if ok && matches!(off, 4 | 8 | 16) {
            let rep = *cats.iter().min().unwrap();
            for (v, o) in &items {
                p.load_cat.insert(*v, (rep, *o));
            }
            for c in cats {
                p.cat_parts.insert(*c, (rep, items.len()));
            }
        }
    }
    // 2c. single-dword loads into variables
    for (&x, &xi) in &def_at {
        if !matches!(&st[xi], Stmt::Let { op: Op::LoadLdsB32 { .. }, .. }) {
            continue;
        }
        let rs = readers.get(&x).cloned().unwrap_or_default();
        if rs.len() != 1 {
            continue;
        }
        let si = rs[0];
        let Stmt::SetVar { var, value: Opnd::Val(v0) } = &st[si] else { continue };
        if *v0 != x || si <= xi || p.lane.contains_key(var) || uvars.contains(var) || !matches!(f.var_ty(*var), Some(DType::F32 | DType::I32 | DType::U32)) {
            continue;
        }
        if !straight(xi, si) || (xi + 1..si).any(|j| read_vars(&st[j]).contains(var) || written_vars(&st[j]).contains(var)) {
            continue;
        }
        p.var_scatter.insert(x, *var);
    }
    if p.groups.is_empty() {
        return p;
    }
    // 3. views
    for (i, s) in st.iter().enumerate() {
        let Stmt::Let { dst, op: Op::FragCat { parts, .. } } = s else { continue };
        let vs: Vec<VarId> = parts.iter().filter_map(|o| if let Opnd::Var(x) = o { Some(*x) } else { None }).collect();
        if vs.len() != parts.len() {
            continue;
        }
        let Some(&(g, k0)) = p.lane.get(&vs[0]) else { continue };
        let w = vs.len() as u8;
        if !matches!(w, 2 | 4 | 8 | 16) || !vs.iter().enumerate().all(|(j, v)| p.lane.get(v) == Some(&(g, k0 + j as u8))) {
            continue;
        }
        let rs = readers.get(dst).cloned().unwrap_or_default();
        let Some(&last) = rs.iter().max() else { continue };
        if rs.iter().any(|&r| r <= i) || !straight(i, last) {
            continue;
        }
        // nothing writes the viewed lanes before the last reader (a write AT the last reader - the consumer's own result scattered later - is
        // after its read)
        if (i + 1..last).any(|j| lanes_of(&written_vars(&st[j]), g, k0, k0 + w)) {
            continue;
        }
        p.views.insert(*dst, (g, k0, w));
    }
    // 4. scatters: x's every reader is `fragN_lane(x, k)` whose only reader is `set_var(lane o + k of one group, ..)`, every lane once
    for (&x, &xi) in &def_at {
        let Stmt::Let { op, .. } = &st[xi] else { continue };
        let w: u8 = match op {
            Op::Wmma { .. } => 16,
            Op::LoadLdsB128 { .. } => 4,
            _ => continue,
        };
        let Some(rs) = readers.get(&x) else { continue };
        let mut map: Vec<Option<(usize, usize)>> = vec![None; w as usize]; // lane k -> (group, var lane) ... stored as (g, o+k)
        let mut last = xi;
        let mut ok = true;
        for &r in rs {
            if w == 4 && matches!(&st[r], Stmt::Let { op: Op::FragCat { .. }, .. }) {
                // read whole by a fragment assembly: handled below (the assembly becomes a view of the group when it can)
                continue;
            }
            let lv = match &st[r] {
                Stmt::Let { dst, op: Op::Frag16Lane { frag: Opnd::Val(f0), index } } if *f0 == x && w == 16 => (*dst, *index),
                Stmt::Let { dst, op: Op::Frag4Lane { frag: Opnd::Val(f0), index } } if *f0 == x && w == 4 => (*dst, *index),
                // the producer's own value read by something else (e.g. a matrix op's C operand of the NEXT op) - no scatter
                _ => {
                    ok = false;
                    break;
                }
            };
            let lr = readers.get(&lv.0).cloned().unwrap_or_default();
            if lr.len() != 1 {
                ok = false;
                break;
            }
            let Stmt::SetVar { var, .. } = &st[lr[0]] else {
                ok = false;
                break;
            };
            let Some(&(g, k)) = p.lane.get(var) else {
                ok = false;
                break;
            };
            if map[lv.1 as usize].is_some() {
                ok = false;
                break;
            }
            map[lv.1 as usize] = Some((g, k as usize));
            last = last.max(lr[0]).max(r);
        }
        if !ok || map.iter().any(|m| m.is_none()) {
            continue;
        }
        let g = map[0].unwrap().0;
        let o = map[0].unwrap().1;
        if !map.iter().enumerate().all(|(k, m)| *m == Some((g, o + k))) || (o as u8) % w != 0 {
            continue;
        }
        if !straight(xi, last) {
            continue;
        }
        // nothing reads the target lanes (their old values) between the producer and the last scatter; nothing else writes them there
        let (lo, hi) = (o as u8, o as u8 + w);
        let mut clash = false;
        for j in xi + 1..=last {
            let s = &st[j];
            let is_scatter = matches!(s, Stmt::SetVar { value: Opnd::Val(v), .. } if matches!(def_at.get(v).map(|&d| &st[d]), Some(Stmt::Let { op: Op::Frag16Lane { frag: Opnd::Val(f0), .. } | Op::Frag4Lane { frag: Opnd::Val(f0), .. }, .. }) if *f0 == x));
            if is_scatter {
                continue;
            }
            if lanes_of(&read_vars(s), g, lo, hi) || lanes_of(&written_vars(s), g, lo, hi) {
                clash = true;
                break;
            }
            // a view of those lanes read here reads the old values
            if stmt_operands(s).iter().any(|o| matches!(o, Opnd::Val(v) if p.views.get(v).map_or(false, |&(gg, k0, ww)| gg == g && k0 < hi && lo < k0 + ww))) {
                clash = true;
                break;
            }
        }
        if !clash {
            p.scatter.insert(x, (g, o as u8));
            // the accumulator chain behind x (matrix ops only): `x = wmma(.., c = y)`, y a matrix op read only by x (in the same
            // straight-line run): y is produced in the same lanes
            if w != 16 {
                continue;
            }
            // (in the same lanes (the chain accumulates in place) when nothing else touches those lanes between y and x
            let mut cur = x;
            let mut cur_at = xi;
            loop {
                let Stmt::Let { op: Op::Wmma { c: Some(Opnd::Val(y)), .. }, .. } = &st[cur_at] else { break };
                let y = *y;
                let Some(&yi) = def_at.get(&y) else { break };
                if !matches!(&st[yi], Stmt::Let { op: Op::Wmma { .. }, .. }) || readers.get(&y).map_or(true, |r| r.as_slice() != [cur_at]) || !straight(yi, cur_at) {
                    break;
                }
                if (yi + 1..cur_at).any(|j| lanes_of(&read_vars(&st[j]), g, lo, hi) || lanes_of(&written_vars(&st[j]), g, lo, hi) || stmt_operands(&st[j]).iter().any(|o| matches!(o, Opnd::Val(v) if p.views.get(v).map_or(false, |&(gg, k0, ww)| gg == g && k0 < hi && lo < k0 + ww)))) {
                    break;
                }
                p.scatter.insert(y, (g, o as u8));
                cur = y;
                cur_at = yi;
            }
            let _ = cur;
        }
    }
    // 5. fragment assemblies of loads scattered into consecutive lanes of one group: a view of the group, when nothing but those loads'
    // own scatters writes the lanes between the assembly and its last reader (else: the loads still land in the group, the assembly copies)
    let cats: Vec<ValueId> = p.cat_parts.keys().copied().collect();
    for c in cats {
        let Some(&ci) = def_at.get(&c) else { continue };
        let Stmt::Let { op: Op::FragCat { parts, .. }, .. } = &st[ci] else { continue };
        let ps: Vec<ValueId> = parts.iter().filter_map(|o| if let Opnd::Val(v) = o { Some(*v) } else { None }).collect();
        let lanes: Vec<Option<(usize, u8)>> = ps.iter().map(|v| p.scatter.get(v).copied()).collect();
        let ok_shape = lanes.iter().all(|l| l.is_some()) && {
            let (g, o0) = lanes[0].unwrap();
            lanes.iter().enumerate().all(|(j, l)| *l == Some((g, o0 + 4 * j as u8)))
        };
        // several whole groups in order (each covered from lane 0, consecutively): fuse them into one tuple, then a view of the first
        if !ok_shape && lanes.iter().all(|l| l.is_some()) {
            let mut seq: Vec<usize> = Vec::new();
            let mut ok = true;
            let mut expect = 0u8;
            for l in &lanes {
                let (g, o) = l.unwrap();
                if seq.last() != Some(&g) {
                    if expect != 0 && seq.last().map_or(false, |&pg| expect as usize != p.groups[pg].len()) {
                        ok = false;
                    }
                    if seq.contains(&g) {
                        ok = false;
                    }
                    seq.push(g);
                    expect = 0;
                }
                if o != expect {
                    ok = false;
                }
                expect += 4;
            }
            if let Some(&lg) = seq.last() {
                if expect as usize != p.groups[lg].len() {
                    ok = false;
                }
            }
            let total: usize = seq.iter().map(|&g| p.groups[g].len()).sum();
            if ok && seq.len() > 1 && matches!(total, 8 | 16) {
                // consistent with earlier fusions: either none of these groups is fused, or all are, in this order
                let existing: Vec<Option<(usize, u8)>> = seq.iter().map(|g| p.fused.get(g).copied()).collect();
                let mut offs = Vec::new();
                let mut o = 0u8;
                for &g in &seq {
                    offs.push(o);
                    o += p.groups[g].len() as u8;
                }
                let fresh = existing.iter().all(|e| e.is_none());
                let same = existing.iter().zip(&offs).all(|(e, &o2)| matches!(e, Some((s0, oo)) if *oo == o2 && Some(*s0) == existing[0].map(|x| x.0)));
                if fresh {
                    let sid = p.supers.len();
                    p.supers.push(total as u8);
                    for (g, o2) in seq.iter().zip(&offs) {
                        p.fused.insert(*g, (sid, *o2));
                    }
                }
                if fresh || same {
                    let (g0, _) = lanes[0].unwrap();
                    let w = 4 * ps.len() as u8;
                    let own_scatter = |j: usize| matches!(&st[j], Stmt::SetVar { value: Opnd::Val(v), .. } if matches!(def_at.get(v).map(|&d| &st[d]), Some(Stmt::Let { op: Op::Frag4Lane { frag: Opnd::Val(f0), .. }, .. }) if ps.contains(f0)));
                    let rs = readers.get(&c).cloned().unwrap_or_default();
                    if let Some(&last) = rs.iter().max() {
                        let clean = !(ci + 1..last).any(|j| !own_scatter(j) && seq.iter().any(|&g| lanes_of(&written_vars(&st[j]), g, 0, p.groups[g].len() as u8)));
                        if rs.iter().all(|&r| r > ci) && straight(ci, last) && clean {
                            p.views.insert(c, (g0, 0, w));
                        }
                    }
                }
            }
        }
        let rs = readers.get(&c).cloned().unwrap_or_default();
        let Some(&last) = rs.iter().max() else { continue };
        if std::env::var("AMDC_LANES_DEBUG").is_ok() && !(ok_shape && straight(ci, last)) {
            eprintln!("lanes: cat v{c} (stmt {ci}) not a group view: shape {ok_shape} lanes {:?} straight {}", lanes, straight(ci, last));
        }
        if ok_shape && rs.iter().all(|&r| r > ci) && straight(ci, last) {
            let (g, k0) = lanes[0].unwrap();
            let w = 4 * ps.len() as u8;
            let own_scatter = |j: usize| matches!(&st[j], Stmt::SetVar { value: Opnd::Val(v), .. } if matches!(def_at.get(v).map(|&d| &st[d]), Some(Stmt::Let { op: Op::Frag4Lane { frag: Opnd::Val(f0), .. }, .. }) if ps.contains(f0)));
            if !(ci + 1..last).any(|j| !own_scatter(j) && lanes_of(&written_vars(&st[j]), g, k0, k0 + w)) {
                p.views.insert(c, (g, k0, w));
            }
        }
    }
    // a load scattered into a group writes the group, not a shared assembly tuple
    let scattered: Vec<ValueId> = p.load_cat.keys().copied().filter(|v| p.scatter.contains_key(v)).collect();
    for v in scattered {
        if let Some((rep_cat, _)) = p.load_cat.remove(&v) {
            // its assemblies lose the shared tuple (they are views, or copy)
            let cs: Vec<ValueId> = p.cat_parts.iter().filter(|(_, (r, _))| *r == rep_cat).map(|(c, _)| *c).collect();
            for c in cs {
                p.cat_parts.remove(&c);
            }
        }
    }
    p
}
