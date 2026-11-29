//! gfx1250 (instructions per WMMA, the MXFP4 round): value numbering of the per-load address arithmetic. The templates build every LDS
//! read address from the slot base expression again (`slot * stride + offset`, then `+ lane base`), so a window recomputes the same
//! scalar product and vector sum per load. Within a block, a pure instruction (no SCC write, `Dce::Pure`) whose operands are single-
//! definition registers and which repeats an earlier instruction (same op, operands, immediate) is dropped, its result renamed to the
//! earlier one; `x + 0` becomes the copy of `x` and a copy of a single-definition register is renamed away. Every renamed register is
//! defined once (SSA), so the earlier definition dominates the later uses. Exact kernels are never touched.

use crate::fxhash::{FxMap as HashMap, FxSet as HashSet};
use crate::mir::*;

#[derive(Clone, PartialEq, Eq, Hash)]
struct CseKey {
    op: MOp,
    len: u8,
    inl: [(Src, u32); 4],
    ext: Option<Box<[(Src, u32)]>>,
    imm: i64,
}

impl CseKey {
    fn of(inst: &MInst, alias: & std::collections::HashMap<VReg, (VReg, u8)>, ver: &HashMap<VReg, u32>) -> Self {
        let mut inl = [(Src::Imm(0), 0u32); 4];
        let map_s = |s: &Src| (*s, match s { Src::Reg(r) => ver.get(&canon_of(alias, *r)).copied().unwrap_or(0), _ => 0 });
        for (i, s) in inst.srcs.iter().take(4).enumerate() {
            inl[i] = map_s(s);
        }
        let ext = (inst.srcs.len() > 4).then(|| inst.srcs[4..].iter().map(map_s).collect::<Vec<_>>().into_boxed_slice());
        Self { op: inst.op, len: inst.srcs.len() as u8, inl, ext, imm: inst.imm }
    }
}

fn canon_of(alias: &std::collections::HashMap<VReg, (VReg, u8)>, mut r: VReg) -> VReg {
    while let Some(&(u, _)) = alias.get(&r) {
        r = u;
    }
    r
}

fn defs(m: &MFunction) -> HashMap<VReg, u32> {
    let mut d: HashMap<VReg, u32> = HashMap::default();
    for b in &m.blocks {
        for i in &b.insts {
            if let Some(r) = i.dst {
                *d.entry(m.canon(r)).or_insert(0) += 1;
            }
        }
    }
    d
}

/// Returns the number of instructions removed.
pub fn cse(m: &mut MFunction) -> usize {
    if m.exact {
        return 0;
    }
    let cse_dbg = crate::env_flags::get(|f| f.cse_debug, || std::env::var_os("AMDC_CSE_DEBUG").is_some());
    let mut removed = 0;
    let mut writes: Vec<Vec<Vec<u32>>> = m.blocks.iter().map(|b| b.insts.iter().map(|i| crate::sched::effects::effects(m, i).writes).collect()).collect();
    let mut implicit: Vec<Vec<bool>> = m
        .blocks
        .iter()
        .map(|b| {
            b.insts
                .iter()
                .map(|i| {
                    crate::sched::effects::effects(m, i).reads.iter().any(|&s| {
                        if s >= u32::MAX - 1 { return true; }
                        let rc = canon_of(&m.alias, s / 16);
                        !i.srcs.iter().any(|x| matches!(x, Src::Reg(r) if canon_of(&m.alias, *r) == rc))
                    })
                })
                .collect()
        })
        .collect();
    loop {
        let ndefs = defs(m);
        let aliased: HashSet<VReg> = m.alias.keys().copied().chain(m.alias.values().map(|x| x.0)).collect();
        let plain = |r: VReg| ndefs.get(&r).copied() == Some(1) && !aliased.contains(&r);
        let mut rename: HashMap<VReg, VReg> = HashMap::default();
        for (bi, b) in m.blocks.iter_mut().enumerate() {
            let mut seen: HashMap<CseKey, VReg> = HashMap::default();
            // the version of every register in this block (bumped at each write of it or of its tuple): equal operands in equal versions
            // hold equal values, whether or not the register is defined once (loop variables are not)
            let mut ver: HashMap<VReg, u32> = HashMap::default();
            let mut keep = Vec::with_capacity(b.insts.len());
            let mut keep_w = Vec::with_capacity(b.insts.len());
            let mut keep_imp = Vec::with_capacity(b.insts.len());
            let insts: Vec<MInst> = b.insts.drain(..).collect();
            let bw: Vec<Vec<u32>> = writes[bi].drain(..).collect();
            let bimp: Vec<bool> = implicit[bi].drain(..).collect();
            // O(N) backward scan for SCC deadness after instruction k: no SCC reader (nor a conditional terminator) before the next SCC writer
            let mut scc_dead = vec![false; insts.len()];
            let mut scc_live = matches!(b.term, Term::CondGoto { .. });
            for k in (0..insts.len()).rev() {
                scc_dead[k] = !scc_live;
                let a = crate::op_attrs::attrs(insts[k].op);
                if a.scc_write {
                    scc_live = false;
                }
                if a.scc_read {
                    scc_live = true;
                }
            }
            for ((k, inst), (w_k, imp_k)) in insts.into_iter().enumerate().zip(bw.into_iter().zip(bimp)) {
                let at = crate::op_attrs::attrs(inst.op);
                let pure = matches!(at.dce, crate::op_attrs::Dce::Pure) && (!at.scc_write || scc_dead[k]) && !at.scc_read && at.mem.is_none() && !at.smem && !inst.pin && !imp_k;
                if let (true, Some(d)) = (pure, inst.dst) {
                    if plain(d) && !rename.contains_key(&d) {
                        if matches!(inst.op, MOp::SMovB32 | MOp::VMovB32) && inst.srcs.len() == 1 {
                            if let Src::Reg(x) = inst.srcs[0] {
                                if plain(x) && m.vregs.get(x as usize) == m.vregs.get(d as usize) {
                                    if cse_dbg {
                                        eprintln!("cse copy: r{d} -> r{x} (defs of x {:?}, aliased {})", ndefs.get(&x), aliased.contains(&x));
                                    }
                                    rename.insert(d, x);
                                    removed += 1;
                                    continue;
                                }
                            }
                        }
                        let key = CseKey::of(&inst, &m.alias, &ver);
                        if let Some(&e) = seen.get(&key) {
                            if m.vregs.get(e as usize) == m.vregs.get(d as usize) {
                                if cse_dbg {
                                    eprintln!("cse merge: r{d} -> r{e} ({:?})", inst.op);
                                }
                                rename.insert(d, e);
                                removed += 1;
                                continue;
                            }
                        }
                        seen.insert(key, d);
                    }
                }
                if let Some(d) = inst.dst {
                    *ver.entry(canon_of(&m.alias, d)).or_insert(0) += 1;
                }
                for &s in &w_k {
                    if s < u32::MAX - 1 {
                        *ver.entry(canon_of(&m.alias, s / 16)).or_insert(0) += 1;
                    }
                }
                keep.push(inst);
                keep_w.push(w_k);
                keep_imp.push(imp_k);
            }
            b.insts = keep;
            writes[bi] = keep_w;
            implicit[bi] = keep_imp;
        }
        if rename.is_empty() {
            break;
        }
        // the soundness invariant of every rename (checked on every compile): the register a use is redirected to is defined exactly once
        // (SSA), so the value it holds at the use is the one it held where the renamed register was defined
        for (&d, &x) in &rename {
            assert!(ndefs.get(&canon_of(&m.alias, x)).copied().unwrap_or(0) == 1 && !aliased.contains(&x), "cse: r{d} renamed to r{x}, which is not a single-definition register");
        }
        let res = |mut r: VReg| {
            while let Some(&x) = rename.get(&r) {
                r = x;
            }
            r
        };
        for b in m.blocks.iter_mut() {
            for i in b.insts.iter_mut() {
                for s in i.srcs.iter_mut() {
                    if let Src::Reg(r) = s {
                        *r = res(*r);
                    }
                }
            }
        }
    }
    removed
}

/// `s_add d, x, 0` (and `v_add_u32 d, x, 0`) as the copy `mov d, x` (no flag the add would have set is read: checked by the caller's
/// SCC rule in `cse`, which keeps every SCC writer).
pub fn fold_zero_adds(m: &mut MFunction) -> usize {
    if m.exact {
        return 0;
    }
    let mut n = 0;
    for b in m.blocks.iter_mut() {
        for k in 0..b.insts.len() {
            let i = &b.insts[k];
            let zero = |s: &Src| matches!(s, Src::Imm(0));
            let (op, mv) = (i.op, match i.op {
                MOp::SAddU32 => MOp::SMovB32,
                MOp::VAddU32 => MOp::VMovB32,
                _ => continue,
            });
            if i.srcs.len() != 2 {
                continue;
            }
            // SCC of an s_add of 0 is 0: keep the add when the next SCC reader before another SCC writer could read it
            if op == MOp::SAddU32 {
                let mut scc_read = false;
                for j in &b.insts[k + 1..] {
                    let a = crate::op_attrs::attrs(j.op);
                    if a.scc_read {
                        scc_read = true;
                        break;
                    }
                    if a.scc_write {
                        break;
                    }
                }
                if scc_read || !matches!(b.term, Term::Goto(_) | Term::Endpgm | Term::CondGoto { .. }) {
                    continue;
                }
            }
            let x = if zero(&i.srcs[1]) { i.srcs[0] } else if zero(&i.srcs[0]) { i.srcs[1] } else { continue };
            if let Src::Reg(_) = x {
                let d = i.dst;
                let mut ni = MInst::new(mv).src(x);
                ni.dst = d;
                ni.stmt = i.stmt;
                ni.unit = i.unit;
                b.insts[k] = ni;
                n += 1;
            }
        }
    }
    n
}

/// Fold consecutive constant left shifts on single-definition SSA registers: `(x << k1) << k2` -> `x << (k1 + k2)` when `k1 + k2 < 32`
/// (and `SCC` is dead after `s_lshl_b32`). Note: `(x << k1) >> k2` is intentionally NOT folded because `<< k1` truncates top bits.
pub fn fold_shifts(m: &mut MFunction) -> usize {
    if m.exact {
        return 0;
    }
    let mut ndefs: HashMap<VReg, u32> = HashMap::default();
    for b in &m.blocks {
        for inst in &b.insts {
            let mut wr: HashSet<VReg> = inst.dst.into_iter().map(|r| m.canon(r)).collect();
            for s in crate::sched::effects::effects(m, inst).writes {
                if s < u32::MAX - 1 {
                    wr.insert(m.canon(s / 16));
                }
            }
            for r in wr {
                *ndefs.entry(r).or_insert(0) += 1;
            }
        }
    }
    let aliased: HashSet<VReg> = m.alias.keys().copied().chain(m.alias.values().map(|x| x.0)).collect();
    let plain = |r: VReg| ndefs.get(&canon_of(&m.alias, r)).copied() == Some(1) && !aliased.contains(&r);
    let plain_src = |s: &Src| match s { Src::Reg(r) => plain(*r), Src::Imm(_) => true };
    // Map each single-def left-shift destination -> (op, immutable SSA base_src, shift_amt)
    let mut shl_defs: HashMap<VReg, (MOp, Src, i64)> = HashMap::default();
    for b in &m.blocks {
        for i in &b.insts {
            let Some(d) = i.dst else { continue };
            if !plain(d) || i.pin {
                continue;
            }
            match (i.op, i.srcs.as_slice()) {
                (MOp::SShlB32, [base, Src::Imm(k)]) if (0..32).contains(k) && plain_src(base) => {
                    shl_defs.insert(d, (MOp::SShlB32, *base, *k));
                }
                (MOp::VLshlB32, [Src::Imm(k), base]) if (0..32).contains(k) && plain_src(base) => {
                    shl_defs.insert(d, (MOp::VLshlB32, *base, *k));
                }
                _ => {}
            }
        }
    }
    let mut folded = 0usize;
    for b in m.blocks.iter_mut() {
        for k in 0..b.insts.len() {
            let i = &b.insts[k];
            if i.pin {
                continue;
            }
            match (i.op, i.srcs.as_slice()) {
                (MOp::SShlB32, [Src::Reg(r), Src::Imm(k2)]) if (0..32).contains(k2) && plain(*r) => {
                    let Some(&(MOp::SShlB32, base, k1)) = shl_defs.get(r) else { continue };
                    if k1 + *k2 >= 32 {
                        continue;
                    }
                    // Keep if SCC is not provably dead (must see a later SCC overwrite before any SCC read, or Endpgm with no read)
                    let mut scc_dead = matches!(b.term, Term::Endpgm);
                    for j in &b.insts[k + 1..] {
                        let a = crate::op_attrs::attrs(j.op);
                        if a.scc_read { scc_dead = false; break; }
                        if a.scc_write { scc_dead = true; break; }
                    }
                    if !scc_dead {
                        continue;
                    }
                    let tot = k1 + *k2;
                    let d = i.dst;
                    b.insts[k].srcs = vec![base, Src::Imm(tot)];
                    if let Some(d) = d {
                        if plain(d) && plain_src(&base) {
                            shl_defs.insert(d, (MOp::SShlB32, base, tot));
                        }
                    }
                    folded += 1;
                }
                (MOp::VLshlB32, [Src::Imm(k2), Src::Reg(r)]) if (0..32).contains(k2) && plain(*r) => {
                    let Some(&(MOp::VLshlB32, base, k1)) = shl_defs.get(r) else { continue };
                    if k1 + *k2 >= 32 {
                        continue;
                    }
                    let tot = k1 + *k2;
                    let d = i.dst;
                    b.insts[k].srcs = vec![Src::Imm(tot), base];
                    if let Some(d) = d {
                        if plain(d) && plain_src(&base) {
                            shl_defs.insert(d, (MOp::VLshlB32, base, tot));
                        }
                    }
                    folded += 1;
                }
                _ => {}
            }
        }
    }
    folded
}

#[cfg(test)]
mod shift_tests {
    use super::*;

    #[test]
    fn fold_shifts_combines_consecutive_constant_left_shifts_when_scc_dead() {
        let mut b = Block::new(0);
        b.insts.push(MInst::new(MOp::SMovB32).def(0).imm(1));
        b.insts.push(MInst::new(MOp::SShlB32).def(1).srcreg(0).src(Src::Imm(8)));
        b.insts.push(MInst::new(MOp::SShlB32).def(2).srcreg(1).src(Src::Imm(3)));
        b.insts.push(MInst::new(MOp::VMovB32).def(3).imm(1));
        b.insts.push(MInst::new(MOp::VLshlB32).def(4).src(Src::Imm(2)).srcreg(3));
        b.insts.push(MInst::new(MOp::VLshlB32).def(5).src(Src::Imm(4)).srcreg(4));
        b.term = Term::Endpgm;
        let mut m = MFunction {
            name: "sh".into(), args: vec![], kernarg_size: 0, workgroup_size: 32, lds_bytes: 0, fp_mode: None, exact: false,
            blocks: vec![b], vregs: vec![RClass::S1, RClass::S1, RClass::S1, RClass::V1, RClass::V1, RClass::V1],
            loops: vec![], alias: std::collections::HashMap::new(), elide_fallthrough: false, edge_pad: false, ra_dword: false, ra_compact: false,
            vopd: false, vopd_cnd: false, vopd_cnd_regions: vec![], msb_group: false, mode2: false, ra_lru: false,
            agpr_pin: Default::default(), reg_hints: Default::default(),
        };
        assert_eq!(fold_shifts(&mut m), 2);
        assert_eq!(m.blocks[0].insts[2].srcs, vec![Src::Reg(0), Src::Imm(11)]);
        assert_eq!(m.blocks[0].insts[5].srcs, vec![Src::Imm(6), Src::Reg(3)]);
    }

    #[test]
    fn fold_shifts_refuses_mutated_base_register() {
        let mut b = Block::new(0);
        b.insts.push(MInst::new(MOp::SMovB32).def(0).imm(1));
        b.insts.push(MInst::new(MOp::SShlB32).def(1).srcreg(0).src(Src::Imm(2)));
        b.insts.push(MInst::new(MOp::SMovB32).def(0).imm(9)); // mutates r0 (ndefs[0] == 2)
        b.insts.push(MInst::new(MOp::SShlB32).def(2).srcreg(1).src(Src::Imm(3)));
        b.term = Term::Endpgm;
        let mut m = MFunction {
            name: "shm".into(), args: vec![], kernarg_size: 0, workgroup_size: 32, lds_bytes: 0, fp_mode: None, exact: false,
            blocks: vec![b], vregs: vec![RClass::S1, RClass::S1, RClass::S1],
            loops: vec![], alias: std::collections::HashMap::new(), elide_fallthrough: false, edge_pad: false, ra_dword: false, ra_compact: false,
            vopd: false, vopd_cnd: false, vopd_cnd_regions: vec![], msb_group: false, mode2: false, ra_lru: false,
            agpr_pin: Default::default(), reg_hints: Default::default(),
        };
        assert_eq!(fold_shifts(&mut m), 0);
        assert_eq!(m.blocks[0].insts[3].srcs, vec![Src::Reg(1), Src::Imm(3)]);
    }

    #[test]
    fn fold_shifts_refuses_vswap_mutated_base_register() {
        let mut b = Block::new(0);
        b.insts.push(MInst::new(MOp::VMovB32).def(0).imm(1));
        b.insts.push(MInst::new(MOp::VMovB32).def(3).imm(9));
        b.insts.push(MInst::new(MOp::VLshlB32).def(1).src(Src::Imm(2)).srcreg(0));
        b.insts.push(MInst::new(MOp::VSwapB32).def(3).srcreg(0)); // mutates r0 via effects.writes!
        b.insts.push(MInst::new(MOp::VLshlB32).def(2).src(Src::Imm(3)).srcreg(1));
        b.term = Term::Endpgm;
        let mut m = MFunction {
            name: "shv".into(), args: vec![], kernarg_size: 0, workgroup_size: 32, lds_bytes: 0, fp_mode: None, exact: false,
            blocks: vec![b], vregs: vec![RClass::V1; 4],
            loops: vec![], alias: std::collections::HashMap::new(), elide_fallthrough: false, edge_pad: false, ra_dword: false, ra_compact: false,
            vopd: false, vopd_cnd: false, vopd_cnd_regions: vec![], msb_group: false, mode2: false, ra_lru: false,
            agpr_pin: Default::default(), reg_hints: Default::default(),
        };
        assert_eq!(fold_shifts(&mut m), 0);
        assert_eq!(m.blocks[0].insts[4].srcs, vec![Src::Imm(3), Src::Reg(1)]);
    }
}