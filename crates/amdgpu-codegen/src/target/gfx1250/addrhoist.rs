//! Mode-2 address-VALU hoist (gfx1250, opt-in: the lowering tokens `mode2` + `addrhoist`). In the relaxed scheduling mode the program owns the
//! `va_vdst` dependency: a memory instruction reading a VGPR an outstanding VALU wrote needs `s_wait_alu va_vdst(n)`, and while VALU operations of
//! more than one event class are outstanding (the WMMAs are one class, the plain VALU another) only `va_vdst(0)` completes any of them
//! (check.rs `va_mixed`): an address computed between two WMMAs and consumed by a load behind them drains the whole matrix pipe right before the
//! load. This pass moves the pure VALU instructions that feed a memory instruction's address (and their pure VALU producers) ahead of the WMMAs
//! that precede them in the block, as far as the dependences allow (the shared dependence graph plus the PHYSICAL register dependences of the
//! allocation: it runs after register allocation), and puts ONE `s_wait_alu va_vdst(0)` behind each hoisted group, before the WMMAs: only the
//! cheap plain VALU operations (and whatever the previous matrix run has left) are waited for there, and the consumers behind the WMMAs find
//! nothing outstanding that they read. The mode-2 planner and its independent check then run on the result like on any kernel.

use crate::mir::*;
use crate::regalloc::Alloc;
use crate::sched::effects::Fence;

pub fn enabled(m: &MFunction, lower_opts: &[String]) -> bool {
    !m.exact && super::mode2_enabled(m) && lower_opts.iter().any(|o| o == "addrhoist") && std::env::var("AMDC_NO_ADDRHOIST").is_err()
}

fn phys_regs(m: &MFunction, a: &Alloc, r: VReg) -> Vec<u32> {
    let Some(&p) = a.phys.get(r as usize) else { return Vec::new() };
    if p == u32::MAX {
        return Vec::new();
    }
    let s = a.scalar.get(r as usize).copied().unwrap_or(false);
    let w = m.vreg_class(r).dwords();
    (p..p + w).map(|x| if s { x | 0x8000_0000 } else { x }).collect()
}

/// A pure instruction that may move: a plain VALU `v_*` writing one VGPR tuple, or a plain SALU computation of an SGPR (the address chains read
/// scalar bases and offsets): no memory / fence / pin / words, not a matrix op, not transcendental.
fn movable(m: &MFunction, inst: &MInst, eff: &crate::sched::effects::Effects) -> bool {
    let at = crate::op_attrs::attrs(inst.op);
    if inst.pin || inst.words.is_some() || eff.mem.is_some() || eff.fence != Fence::None || eff.smem || at.transcendental || inst.op.is_wmma() {
        return false;
    }
    let Some(d) = inst.dst else { return false };
    if at.mnemonic.starts_with("v_") {
        return !m.vreg_class(d).is_scalar() && !matches!(inst.op, MOp::VReadPhys);
    }
    const SALU: [&str; 14] = ["s_add_", "s_sub_", "s_mul_", "s_mov_b32", "s_lshl_", "s_lshr_", "s_ashr_", "s_and_", "s_or_", "s_xor_", "s_min_", "s_max_", "s_bfe_", "s_cselect_b32"];
    m.vreg_class(d).is_scalar() && SALU.iter().any(|p| at.mnemonic.starts_with(p)) && !at.mnemonic.contains("m0")
}

/// Hoists the address VALUs of every block; returns the number of instructions moved.
pub fn hoist(m: &mut MFunction, a: &Alloc) -> usize {
    let mut moved_total = 0usize;
    for bi in 0..m.blocks.len() {
        let insts = m.blocks[bi].insts.clone();
        let n = insts.len();
        if n < 3 || !insts.iter().any(|i| i.op.is_wmma()) {
            continue;
        }
        let g = crate::sched::depgraph::build(m, &insts, &m.blocks[bi].term, false);
        let mut preds: Vec<Vec<usize>> = (0..n).map(|j| g.preds[j].iter().map(|&(i, _)| i).collect()).collect();
        // the virtual-register definitions each instruction reads (for the producer closure) and the physical register dependences
        let mut rdefs: Vec<Vec<usize>> = vec![Vec::new(); n];
        {
            let mut last_def: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
            let mut last_w: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
            let mut reads_since: std::collections::HashMap<u32, Vec<usize>> = std::collections::HashMap::new();
            for (j, inst) in insts.iter().enumerate() {
                let e = &g.eff[j];
                for s in &e.reads {
                    if let Some(&d) = last_def.get(s) {
                        if !rdefs[j].contains(&d) {
                            rdefs[j].push(d);
                        }
                    }
                }
                for s in &e.writes {
                    last_def.insert(*s, j);
                }
                let rd: Vec<u32> = inst.srcs.iter().filter_map(|s| if let Src::Reg(r) = s { Some(*r) } else { None }).flat_map(|r| phys_regs(m, a, r)).collect();
                let wr: Vec<u32> = inst.dst.iter().flat_map(|&r| phys_regs(m, a, r)).collect();
                for x in &rd {
                    if let Some(&w) = last_w.get(x) {
                        preds[j].push(w);
                    }
                }
                for x in &wr {
                    if let Some(&w) = last_w.get(x) {
                        preds[j].push(w);
                    }
                    if let Some(rs) = reads_since.get(x) {
                        preds[j].extend(rs.iter().copied().filter(|&r| r != j));
                    }
                }
                for x in &rd {
                    reads_since.entry(*x).or_default().push(j);
                }
                for x in &wr {
                    last_w.insert(*x, j);
                    reads_since.remove(x);
                }
            }
        }
        let first_wmma = insts.iter().position(|i| i.op.is_wmma()).unwrap();
        // seeds: the producers of the address register of every memory instruction behind a matrix op
        let mut want = vec![false; n];
        let mut stack: Vec<usize> = Vec::new();
        for j in first_wmma + 1..n {
            if g.eff[j].mem.is_some() {
                if let Some(d) = g.ver[j] {
                    stack.push(d);
                }
            }
        }
        while let Some(v) = stack.pop() {
            if want[v] || !movable(m, &insts[v], &g.eff[v]) {
                continue;
            }
            want[v] = true;
            stack.extend(rdefs[v].iter().copied());
        }
        // each wanted instruction, in program order: the first matrix op at or after its last dependence and before it; a producer that moves
        // counts at its own target (the consumer joins its group), one that stays at its position
        let mut tgt: Vec<Option<usize>> = vec![None; n];
        let mut moves: Vec<(usize, usize)> = Vec::new(); // (target matrix op, instruction)
        for v in 0..n {
            if !want[v] {
                continue;
            }
            let lo = preds[v].iter().map(|&p| tgt[p].unwrap_or(p + 1)).max().unwrap_or(0);
            if let Some(w) = (lo..v).find(|&w| insts[w].op.is_wmma()) {
                tgt[v] = Some(w);
                moves.push((w, v));
            }
        }
        if moves.is_empty() {
            continue;
        }
        moves.sort();
        let moved: std::collections::HashSet<usize> = moves.iter().map(|x| x.1).collect();
        let mut out: Vec<MInst> = Vec::with_capacity(n + 4);
        let mut mi = 0usize;
        for k in 0..n {
            if mi < moves.len() && moves[mi].0 == k {
                let w = moves[mi].0;
                let mut first = true;
                while mi < moves.len() && moves[mi].0 == w {
                    out.push(insts[moves[mi].1].clone());
                    first = false;
                    mi += 1;
                }
                if !first {
                    let mut wt = MInst::new(MOp::SWaitAlu).imm(super::check::depctr(0, 7) as i64);
                    wt.stmt = insts[k].stmt;
                    out.push(wt);
                }
            }
            if !moved.contains(&k) {
                out.push(insts[k].clone());
            }
        }
        moved_total += moved.len();
        m.blocks[bi].insts = out;
    }
    moved_total
}
