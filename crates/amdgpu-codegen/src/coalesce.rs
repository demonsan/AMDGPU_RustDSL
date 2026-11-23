//! Interference-based copy coalescing (before register allocation): a copy `d <- s` between two vector values of one register class
//! whose live ranges do not interfere is removed by giving both values one virtual register. Tuples are coalesced whole: a run of
//! lane moves `d[k] <- s[k]` covering every dword of `d` is one tuple copy (the form `copy_reg` emits for a fragment variable).
//!
//! Interference (Chaitin): two values interfere when one is live right after a definition of the other, except at a copy between them.
//! Liveness is per canonical register (a view / lane is its tuple); a lane write does not end its tuple's live range, a complete tuple
//! copy does. Live ranges are segments of "gaps" (gap g = between instruction g - 1 and g of the linearised blocks).
//!
//! Used by the replica ladder's released register assignment (exact kernels whose pins are dropped: the lift's register variables
//! become copies); the result is verified like any allocation (the reaching-writer check, and for exact kernels the per-dword register
//! check).

use crate::mir::*;
use std::collections::HashMap;

fn view(m: &MFunction, r: VReg) -> (VReg, u32) {
    let (mut t, mut off) = (r, 0u32);
    for _ in 0..16 {
        match m.alias.get(&t) {
            Some(&(u, k)) => {
                off += k as u32;
                t = u;
            }
            None => break,
        }
    }
    (t, off)
}

/// A plain register move (`v_mov_b32 d, s`), (dst, src).
fn mov(i: &MInst) -> Option<(VReg, VReg)> {
    if i.op != MOp::VMovB32 || i.pin || i.words.is_some() || i.neg != 0 || i.srcs.len() != 1 {
        return None;
    }
    match (i.dst, i.srcs[0]) {
        (Some(d), Src::Reg(s)) => Some((d, s)),
        _ => None,
    }
}

struct Cand {
    d: VReg,
    s: VReg,
    block: usize,
    first: usize,
    last: usize,
}

/// Coalesces the vector copies of `m`; returns the number of move instructions removed.
pub fn run(m: &mut MFunction) -> usize {
    let nb = m.blocks.len();
    let n = m.vregs.len();
    // 1. candidates
    let mut cands: Vec<Cand> = Vec::new();
    for (bi, b) in m.blocks.iter().enumerate() {
        let mut i = 0;
        while i < b.insts.len() {
            if let Some((d, s)) = mov(&b.insts[i]) {
                let ((dt, doff), (st, soff)) = (view(m, d), view(m, s));
                let (cd, cs) = (m.vreg_class(dt), m.vreg_class(st));
                if d == dt && s == st && d != s && cd == cs && cd.is_vector() {
                    cands.push(Cand { d, s, block: bi, first: i, last: i });
                    i += 1;
                    continue;
                }
                let w = cd.dwords() as usize;
                if dt != st && doff == 0 && soff == 0 && cd == cs && cd.is_vector() && w > 1 && i + w <= b.insts.len() {
                    let ok = (0..w).all(|k| mov(&b.insts[i + k]).map_or(false, |(d2, s2)| view(m, d2) == (dt, k as u32) && view(m, s2) == (st, k as u32)));
                    if ok {
                        cands.push(Cand { d: dt, s: st, block: bi, first: i, last: i + w - 1 });
                        i += w;
                        continue;
                    }
                }
            }
            i += 1;
        }
    }
    let dbg = std::env::var("AMDC_COALESCE_DEBUG").is_ok();
    if dbg {
        let total_movs: usize = m.blocks.iter().map(|b| b.insts.iter().filter(|i| mov(i).is_some()).count()).sum();
        eprintln!("coalesce: {} candidates ({} tuple groups), {} moves in all", cands.len(), cands.iter().filter(|c| c.last > c.first).count(), total_movs);
    }
    if cands.is_empty() {
        return 0;
    }
    // registers the plan / pins / AGPR requests name keep their identity (never merged)
    let mut fixed = vec![false; n];
    {
        let h = &m.reg_hints;
        for &(r, _) in h.pins_v.iter().chain(h.pins_s.iter()) {
            fixed[view(m, r).0 as usize] = true;
        }
        for g in h.share.iter().chain(h.separate.iter()).chain(h.rings.iter().map(|x| &x.1)) {
            for &r in g {
                fixed[view(m, r).0 as usize] = true;
            }
        }
        for r in h.by_name.values() {
            if let Some(x) = fixed.get_mut(view(m, *r).0 as usize) {
                *x = true;
            }
        }
        for (&r, _) in m.agpr_pin.iter() {
            if let Some(x) = fixed.get_mut(view(m, r).0 as usize) {
                *x = true;
            }
        }
    }
    cands.retain(|c| !fixed[c.d as usize] && !fixed[c.s as usize]);
    if cands.is_empty() {
        return 0;
    }
    let mut in_c = vec![false; n];
    for c in &cands {
        in_c[c.d as usize] = true;
        in_c[c.s as usize] = true;
    }
    // positions: block start offsets in the linear order
    let mut p0 = vec![0usize; nb + 1];
    for bi in 0..nb {
        p0[bi + 1] = p0[bi] + m.blocks[bi].insts.len();
    }
    // the copy source of a position (a candidate move): its def does not interfere with that source
    let mut copy_src: HashMap<usize, VReg> = HashMap::new();
    // complete tuple copies end their tuple's live range at the group's first move
    let mut group_kill: HashMap<usize, VReg> = HashMap::new();
    for c in &cands {
        for k in c.first..=c.last {
            copy_src.insert(p0[c.block] + k, c.s);
        }
        if c.last > c.first {
            group_kill.insert(p0[c.block] + c.first, c.d);
        }
    }
    let canon = |r: VReg| view(m, r).0;
    // per instruction: (defs (canonical, full?), uses (canonical))
    let attrs_full = |i: &MInst| -> bool {
        matches!(crate::op_attrs::attrs(i.op).regfx, crate::op_attrs::RegFx::Plain)
    };
    let inst_du = |i: &MInst| -> (Vec<(VReg, bool)>, Vec<VReg>) {
        let mut defs = Vec::new();
        let mut uses: Vec<VReg> = i.uses().into_iter().map(canon).collect();
        if let Some(d) = i.dst {
            let (t, _) = view(m, d);
            let full = t == d && attrs_full(i);
            if !full {
                uses.push(t);
            }
            defs.push((t, full));
        }
        if matches!(crate::op_attrs::attrs(i.op).regfx, crate::op_attrs::RegFx::SwapSrc01) {
            for s in i.uses() {
                defs.push((canon(s), false));
            }
        }
        (defs, uses)
    };
    // 2. liveness (canonical registers), backward to a fixpoint
    let succ = crate::sched::liveness::successors(m);
    let words = (n + 63) / 64;
    let mut live_in: Vec<Vec<u64>> = vec![vec![0u64; words]; nb];
    let set = |v: &mut Vec<u64>, r: VReg| v[r as usize / 64] |= 1u64 << (r % 64);
    let clr = |v: &mut Vec<u64>, r: VReg| v[r as usize / 64] &= !(1u64 << (r % 64));
    // (a lane move of a complete tuple copy writes its lane without reading the rest: the group as a whole defines the tuple)
    let mut group_pos: std::collections::HashSet<usize> = std::collections::HashSet::new();
    for c in &cands {
        if c.last > c.first {
            for k in c.first..=c.last {
                group_pos.insert(p0[c.block] + k);
            }
        }
    }
    let du: Vec<Vec<(Vec<(VReg, bool)>, Vec<VReg>)>> = m
        .blocks
        .iter()
        .enumerate()
        .map(|(bi, b)| {
            b.insts
                .iter()
                .enumerate()
                .map(|(ii, i)| {
                    let (defs, mut uses) = inst_du(i);
                    if group_pos.contains(&(p0[bi] + ii)) {
                        let d = defs[0].0;
                        uses.retain(|u| *u != d);
                    }
                    (defs, uses)
                })
                .collect()
        })
        .collect();
    loop {
        let mut changed = false;
        for bi in (0..nb).rev() {
            let mut l = vec![0u64; words];
            for &s in &succ[bi] {
                for (a, b) in l.iter_mut().zip(live_in[s].iter()) {
                    *a |= *b;
                }
            }
            for (ii, (defs, uses)) in du[bi].iter().enumerate().rev() {
                for &(d, full) in defs {
                    if full {
                        clr(&mut l, d);
                    }
                }
                if let Some(&d) = group_kill.get(&(p0[bi] + ii)) {
                    clr(&mut l, d);
                }
                for &u in uses {
                    set(&mut l, u);
                }
            }
            if l != live_in[bi] {
                live_in[bi] = l;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    // 3. live segments [start, end) in gaps and def positions, for the candidate registers only
    let mut segs: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
    let mut defs_at: Vec<Vec<usize>> = vec![Vec::new(); n];
    for bi in 0..nb {
        let (start, end) = (p0[bi], p0[bi + 1]);
        let mut open: HashMap<VReg, usize> = HashMap::new();
        let mut l = vec![0u64; words];
        for &s in &succ[bi] {
            for (a, b) in l.iter_mut().zip(live_in[s].iter()) {
                *a |= *b;
            }
        }
        for (w, &x) in l.iter().enumerate() {
            let mut x = x;
            while x != 0 {
                let r = (w * 64 + x.trailing_zeros() as usize) as VReg;
                x &= x - 1;
                if in_c[r as usize] {
                    open.insert(r, end + 1);
                }
            }
        }
        for (ii, (defs, uses)) in du[bi].iter().enumerate().rev() {
            let q = start + ii;
            for &(d, full) in defs {
                if in_c[d as usize] {
                    defs_at[d as usize].push(q);
                }
                if full {
                    if let Some(e) = open.remove(&d) {
                        segs[d as usize].push((q + 1, e));
                    }
                    clr(&mut l, d);
                }
            }
            if let Some(&d) = group_kill.get(&q) {
                if let Some(e) = open.remove(&d) {
                    segs[d as usize].push((q + 1, e));
                }
                clr(&mut l, d);
            }
            for &u in uses {
                if in_c[u as usize] && !open.contains_key(&u) {
                    open.insert(u, q + 1);
                }
                set(&mut l, u);
            }
        }
        for (r, e) in open {
            segs[r as usize].push((start, e));
        }
    }
    for s in segs.iter_mut() {
        s.sort();
    }
    // 4. union-find over the candidates
    let mut rep: Vec<VReg> = (0..n as VReg).collect();
    fn find(rep: &mut Vec<VReg>, r: VReg) -> VReg {
        let mut x = r;
        while rep[x as usize] != x {
            rep[x as usize] = rep[rep[x as usize] as usize];
            x = rep[x as usize];
        }
        x
    }
    let live_at = |segs: &Vec<(usize, usize)>, g: usize| -> bool {
        // segments sorted by start; any with start <= g < end
        let i = segs.partition_point(|s| s.0 <= g);
        segs[..i].iter().any(|s| g < s.1)
    };
    let mut merged = 0usize;
    let mut nclash = 0usize;
    for c in &cands {
        let (a, b) = (find(&mut rep, c.d), find(&mut rep, c.s));
        if a == b {
            continue;
        }
        // a def of one class while the other is live (right after it), except a copy from the other class
        let mut clash = false;
        for (x, y) in [(a, b), (b, a)] {
            for &q in &defs_at[x as usize] {
                if let Some(&src) = copy_src.get(&q) {
                    if find(&mut rep, src) == y {
                        continue;
                    }
                }
                if live_at(&segs[y as usize], q + 1) {
                    clash = true;
                    if dbg && nclash < 6 {
                        nclash += 1;
                        let bi = p0.partition_point(|&s| s <= q) - 1;
                        let ins = &m.blocks[bi].insts[q - p0[bi]];
                        let seg = segs[y as usize].iter().find(|s| s.0 <= q + 1 && q + 1 < s.1).copied();
                        eprintln!("coalesce: clash copy r{} <- r{} ({:?}, block {} #{}): def of r{x} at block {} #{} ({:?}) while r{y} is live in gaps {seg:?} (block range {}..{})",
                            c.d, c.s, m.vreg_class(c.d), m.blocks[c.block].label, c.first, m.blocks[bi].label, q - p0[bi], ins.op, p0[bi], p0[bi + 1]);
                    }
                    break;
                }
            }
            if clash {
                break;
            }
        }
        if clash {
            if dbg && merged < 3 {
                eprintln!("coalesce: clash {:?} <- {:?} ({:?}) at block {} #{}", c.d, c.s, m.vreg_class(c.d), m.blocks[c.block].label, c.first);
            }
            continue;
        }
        // merge b into a
        rep[b as usize] = a;
        let sb = std::mem::take(&mut segs[b as usize]);
        segs[a as usize].extend(sb);
        segs[a as usize].sort();
        let db = std::mem::take(&mut defs_at[b as usize]);
        defs_at[a as usize].extend(db);
        merged += 1;
    }
    if merged == 0 {
        return 0;
    }
    // 5. rename the canonical registers; views keep their ids, their tuples are renamed
    let mut rn: Vec<VReg> = (0..n as VReg).collect();
    for r in 0..n as VReg {
        rn[r as usize] = find(&mut rep, r);
    }
    let al: Vec<(VReg, (VReg, u8))> = m.alias.iter().map(|(k, v)| (*k, *v)).collect();
    for (k, (t, off)) in al {
        m.alias.insert(k, (rn[t as usize], off));
    }
    let is_view = |m: &MFunction, r: VReg| m.alias.contains_key(&r);
    for bi in 0..nb {
        for i in m.blocks[bi].insts.iter_mut() {
            if let Some(d) = i.dst.as_mut() {
                if !m.alias.contains_key(d) {
                    *d = rn[*d as usize];
                }
            }
            for s in i.srcs.iter_mut() {
                if let Src::Reg(r) = s {
                    if !m.alias.contains_key(r) {
                        *r = rn[*r as usize];
                    }
                }
            }
        }
    }
    let _ = is_view;
    // 6. the copies that became moves of a register onto itself
    let mut removed = 0usize;
    for bi in 0..nb {
        let before = m.blocks[bi].insts.len();
        let mm: &MFunction = m;
        let keep: Vec<bool> = mm.blocks[bi].insts.iter().map(|i| match mov(i) {
            Some((d, s)) => view(mm, d) != view(mm, s),
            None => true,
        }).collect();
        let mut k = keep.into_iter();
        m.blocks[bi].insts.retain(|_| k.next().unwrap_or(true));
        removed += before - m.blocks[bi].insts.len();
    }
    removed
}
