//! Independent checks of the lowered MIR (before scheduling / allocation), not of the IR the verifier proved: a lowering bug that reads a
//! virtual register nothing writes (e.g. a value whose producer was retargeted into another register) would read whatever the allocator
//! later puts there - a launch input, another value - and compute wrong results while every IR-level rule holds.

use crate::mir::*;
use std::collections::HashSet;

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

/// Reads of a register (its tuple) that no instruction of the function writes. Path-insensitive: one write anywhere suffices.
pub fn undefined_reads(m: &MFunction) -> Vec<String> {
    let mut defined: HashSet<VReg> = HashSet::new();
    for b in &m.blocks {
        for i in &b.insts {
            if let Some(d) = i.dst {
                defined.insert(root(m, d));
            }
            if matches!(crate::op_attrs::attrs(i.op).regfx, crate::op_attrs::RegFx::SwapSrc01) {
                for s in i.uses() {
                    defined.insert(root(m, s));
                }
            }
        }
    }
    let mut out = Vec::new();
    let mut seen: HashSet<VReg> = HashSet::new();
    for b in &m.blocks {
        for (k, i) in b.insts.iter().enumerate() {
            for s in i.uses() {
                let r = root(m, s);
                if !defined.contains(&r) && seen.insert(r) {
                    out.push(format!("block {} #{k} ({:?}) reads r{s} (tuple r{r}, {:?}), which no instruction writes", b.label, i.op, m.vreg_class(r)));
                }
            }
        }
    }
    out
}
