//! gfx1250 software hazards (docs/gfx1250-hazards.md): the TRANS co-execution rule, the WMMA co-execution windows and the TDM drain, on the
//! allocated MIR. gfx1250 interlocks every other VALU dependency (no `s_nop` wait states: the shared pass's `s_nop`s are dropped for it).
//! Distances count VALU instructions (`v_nop` included) along every path: a forward dataflow over the blocks with the pending producers
//! (each with the VALUs issued since) merged conservatively (the smaller distance wins).

use crate::mir::*;
use crate::regalloc::Alloc;
use crate::sched::effects::{effects, VCC};
use std::collections::HashMap;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct VgprBits([u64; 17]);

impl Default for VgprBits {
    fn default() -> Self {
        Self([0; 17])
    }
}

impl VgprBits {
    #[inline]
    fn set(&mut self, bit: usize) {
        if bit < 17 * 64 {
            self.0[bit >> 6] |= 1u64 << (bit & 63);
        }
    }
    #[inline]
    fn hits(&self, o: &Self) -> bool {
        let mut acc = 0u64;
        for i in 0..17 {
            acc |= self.0[i] & o.0[i];
        }
        acc != 0
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Producer {
    /// None: TRANS; Some((next-WMMA window, next-VALU window)): an XDL WMMA
    wmma: Option<(u32, u32)>,
    dst: VgprBits,
    srcs: VgprBits,
    /// for a WMMA consumer: its A / B registers are `srcs[..ab]`
    dist: u32,
}

/// The co-execution windows of a gfx1250 WMMA (next XDL WMMA reading D as A / B, next other VALU), by its latency category.
pub fn wmma_windows(op: MOp) -> Option<(u32, u32)> {
    Some(match op {
        // latency 4: 16x16x64 FP8 / BF8
        MOp::VWmmaF32_16x16x64Fp8 | MOp::VWmmaF32_16x16x64Fp8Z => (2, 1),
        // latency 8: 16x16x128 FP8, 32x16x128 F4 (scaled)
        MOp::VWmmaF32_16x16x128Fp8 | MOp::VWmmaF32_16x16x128Fp8Z | MOp::VWmmaScaleF32_32x16x128F4 | MOp::VWmmaScaleF32_32x16x128F4Z => (5, 4),
        // 16x16x32 BF16 (repeat 8)
        MOp::VWmmaF32_16x16x32Bf16 | MOp::VWmmaF32_16x16x32Bf16Z => (5, 4),
        // scaled f8f6f4 16x16x128 (`scale` and `scale16`): FP8 x FP8 / FP8 x FP4 (repeat 8), FP4 x FP4 (repeat 4)
        MOp::VWmmaScaleF32_16x16x128F8F8
        | MOp::VWmmaScaleF32_16x16x128F8F8Z
        | MOp::VWmmaScaleF32_16x16x128F8F4
        | MOp::VWmmaScaleF32_16x16x128F8F4Z
        | MOp::VWmmaScaleF32_16x16x128F4F8
        | MOp::VWmmaScaleF32_16x16x128F4F8Z
        | MOp::VWmmaScale16F32_16x16x128F8F8
        | MOp::VWmmaScale16F32_16x16x128F8F8Z
        | MOp::VWmmaScale16F32_16x16x128F8F4
        | MOp::VWmmaScale16F32_16x16x128F8F4Z
        | MOp::VWmmaScale16F32_16x16x128F4F8
        | MOp::VWmmaScale16F32_16x16x128F4F8Z => (4, 3),
        MOp::VWmmaScaleF32_16x16x128F4F4
        | MOp::VWmmaScaleF32_16x16x128F4F4Z
        | MOp::VWmmaScale16F32_16x16x128F4F4
        | MOp::VWmmaScale16F32_16x16x128F4F4Z => (2, 1),
        _ => return None,
    })
}

fn keys(m: &MFunction, a: &Alloc, slots: &[u32]) -> VgprBits {
    let mut out = VgprBits::default();
    for &s in slots {
        if s == VCC || s >= u32::MAX - 1 {
            continue;
        }
        let (t, off) = (s / 16, s % 16);
        let Some(&p) = a.phys.get(t as usize) else { continue };
        if p == u32::MAX {
            continue;
        }
        let c = m.vreg_class(t);
        if c.is_vector() {
            out.set((p + off) as usize);
        }
    }
    out
}

fn regs_of_into(m: &MFunction, a: &Alloc, r: VReg, out: &mut VgprBits) {
    for s in crate::sched::effects::reg_slots(m, r) {
        if s == VCC || s >= u32::MAX - 1 {
            continue;
        }
        let (t, off) = (s / 16, s % 16);
        let Some(&p) = a.phys.get(t as usize) else { continue };
        if p == u32::MAX {
            continue;
        }
        if m.vreg_class(t).is_vector() {
            out.set((p + off) as usize);
        }
    }
}

fn is_valu(op: MOp) -> bool {
    let mn = crate::op_attrs::attrs(op).mnemonic;
    mn.starts_with("v_") && !matches!(op, MOp::VReadPhys)
}

#[derive(Default)]
pub struct Plan {
    /// `v_nop` count / extra lines before instruction (block, index)
    pub before: HashMap<(usize, usize), Vec<String>>,
}

#[derive(Clone, Copy)]
struct PreHz {
    is_tdm: bool,
    wait_tdm: Option<u32>,
    valu: bool,
    reads: VgprBits,
    writes: VgprBits,
    ab: VgprBits,
    wmma: Option<(u32, u32)>,
    me_trans: bool,
    proven_raw: bool,
    proven_war: bool,
}

pub fn plan(m: &MFunction, a: &Alloc) -> Plan {
    let n = m.blocks.len();
    let idx: HashMap<u32, usize> = m.blocks.iter().enumerate().map(|(i, b)| (b.label, i)).collect();
    let succ: Vec<Vec<usize>> = m
        .blocks
        .iter()
        .map(|b| match &b.term {
            Term::Goto(t) => vec![idx[t]],
            Term::CondGoto { target, fall, .. } => vec![idx[target], idx[fall]],
            Term::Endpgm => vec![],
        })
        .collect();
    let pre: Vec<Vec<PreHz>> = m
        .blocks
        .iter()
        .map(|b| {
            b.insts
                .iter()
                .map(|inst| {
                    let is_tdm = matches!(inst.op, MOp::TensorLoadToLds | MOp::TensorStoreFromLds);
                    let wait_tdm = if inst.op == MOp::SWaitTensor || (inst.op == MOp::SWaitCtr && inst.imm >> 8 == 6) {
                        Some((inst.imm & 0xff) as u32)
                    } else {
                        None
                    };
                    let valu = is_valu(inst.op);
                    if !valu {
                        return PreHz { is_tdm, wait_tdm, valu: false, reads: VgprBits::default(), writes: VgprBits::default(), ab: VgprBits::default(), wmma: None, me_trans: false, proven_raw: false, proven_war: false };
                    }
                    let e = effects(m, inst);
                    let reads = keys(m, a, &e.reads);
                    let writes = keys(m, a, &e.writes);
                    let wmma = wmma_windows(inst.op);
                    let me_trans = crate::op_attrs::attrs(inst.op).transcendental;
                    let mut ab = VgprBits::default();
                    if wmma.is_some() {
                        for s in inst.srcs.iter().take(2) {
                            if let Src::Reg(r) = s {
                                regs_of_into(m, a, *r, &mut ab);
                            }
                        }
                    }
                    PreHz {
                        is_tdm,
                        wait_tdm,
                        valu: true,
                        reads,
                        writes,
                        ab,
                        wmma,
                        me_trans,
                        proven_raw: trans_coexec_proven(inst.op, false),
                        proven_war: trans_coexec_proven(inst.op, true),
                    }
                })
                .collect()
        })
        .collect();
    let mut entry: Vec<Option<(Vec<Producer>, u32)>> = vec![None; n];
    if n > 0 {
        entry[0] = Some((Vec::new(), 0));
    }
    let mut plan = Plan::default();
    let mut broken = false;
    let step_block = |bi: usize, mut pend: Vec<Producer>, mut tdm: u32, mut rec: Option<&mut Plan>, brk: &mut bool| -> (Vec<Producer>, u32) {
        for (ii, ph) in pre[bi].iter().enumerate() {
            let mut add_tdm = false;
            if ph.is_tdm {
                if tdm > 10 {
                    add_tdm = true;
                    tdm = 10;
                }
                tdm += 1;
            }
            if let Some(w) = ph.wait_tdm {
                tdm = tdm.min(w);
            }
            let second = super::vopd::is_second(bi, ii);
            if second && ph.valu {
                for p in pend.iter_mut() {
                    p.dist = p.dist.saturating_sub(1);
                }
            }
            let mut need = 0u32;
            if ph.valu {
                let me_wmma = ph.wmma.is_some();
                for p in &pend {
                    match p.wmma {
                        None if !ph.me_trans && p.dist == 0 && ((ph.reads.hits(&p.dst) && !ph.proven_raw) || (ph.writes.hits(&p.srcs) && !ph.proven_war)) => need = need.max(1),
                        Some((ww, _)) if me_wmma => {
                            if ph.ab.hits(&p.dst) && p.dist < ww {
                                need = need.max(ww - p.dist);
                            }
                        }
                        Some((_, vw)) => {
                            if p.dist < vw && (ph.reads.hits(&p.dst) || ph.writes.hits(&p.dst) || ph.writes.hits(&p.srcs)) {
                                need = need.max(vw - p.dist);
                            }
                        }
                        None => {}
                    }
                }
                if need > 0 && second {
                    super::vopd::break_pair(bi, ii - 1);
                    *brk = true;
                }
                if need > 0 {
                    for p in pend.iter_mut() {
                        p.dist += need;
                    }
                }
                for p in pend.iter_mut() {
                    p.dist += 1;
                }
                pend.retain(|p| p.dist < p.wmma.map_or(1, |(w, v)| w.max(v)));
                if ph.me_trans || me_wmma {
                    pend.push(Producer { wmma: ph.wmma, dst: ph.writes, srcs: ph.reads, dist: 0 });
                }
            }
            if (add_tdm || need > 0) && rec.is_some() {
                let mut out = Vec::with_capacity((need as usize) + usize::from(add_tdm));
                if add_tdm {
                    out.push("s_wait_tensorcnt 0xa".to_string());
                }
                for _ in 0..need {
                    out.push("v_nop".to_string());
                }
                if let Some(p) = rec.as_mut() {
                    p.before.insert((bi, ii), out);
                }
            }
        }
        (pend, tdm)
    };
    for _round in 0..64 {
        let mut changed = false;
        for bi in 0..n {
            let Some((pend0, tdm0)) = entry[bi].clone() else { continue };
            let (pend, tdm) = step_block(bi, pend0, tdm0, None, &mut broken);
            for &s in &succ[bi] {
                let merged = match &entry[s] {
                    None => (pend.clone(), tdm),
                    Some((q, t)) => {
                        let mut r = q.clone();
                        for p in &pend {
                            match r.iter_mut().find(|x| x.wmma == p.wmma && x.dst == p.dst && x.srcs == p.srcs) {
                                Some(x) => x.dist = x.dist.min(p.dist),
                                None => r.push(*p),
                            }
                        }
                        (r, (*t).max(tdm))
                    }
                };
                if entry[s].as_ref().map_or(true, |e| e.0 != merged.0 || e.1 != merged.1) {
                    entry[s] = Some(merged);
                    changed = true;
                }
            }
        }
        if !changed && !broken {
            break;
        }
        if broken {
            broken = false;
            entry = vec![None; n];
            if n > 0 {
                entry[0] = Some((Vec::new(), 0));
            }
        }
    }
    let mut dummy = false;
    for bi in 0..n {
        if let Some((pend0, tdm0)) = entry[bi].clone() {
            step_block(bi, pend0, tdm0, Some(&mut plan), &mut dummy);
        }
    }
    plan
}

/// The VALU readers for which the TRANS co-execution `v_nop` is not needed on gfx1250, by hardware evidence (MI450,
/// tools/mi450/trans_all.sh: every TRANS op - exp / log / rcp / rsq / sqrt / sin / cos - read at distance 0, RAW in every source position and
/// WAR, by these classes, bit-identical to the padded build over 5 runs x 1024 workgroups x 512 work-items; docs/gfx1250-hazards.md). LLVM
/// (fixVALUTransCoexecutionHazards) pads every VALU; every class not listed here (DOT, conversions, moves, ...) keeps the `v_nop`.
/// `war`: the reader overwrites the TRANS op's source (else it reads the TRANS result). The second evidence set (`probe_g1250_trans_rd2`:
/// `v_sub_f32` in both source positions, `v_cvt_pk_fp8_f32` as the low / the high source; 84 / 83 sites) covers RAW only.
#[inline]
pub fn trans_coexec_proven(op: MOp, war: bool) -> bool {
    // (`AMDC_TRANS_PROVEN_OLD`: the first evidence set only, for A/B timing)
    let old = crate::env_flags::get(|f| f.trans_proven_old, || std::env::var_os("AMDC_TRANS_PROVEN_OLD").is_some());
    let second = !war && !old && matches!(op, MOp::VSubF32 | MOp::VCvtPkFp8F32 | MOp::VCvtPkFp8F32Hi | MOp::VCvtPkFp8F32Half);
    second || matches!(op, MOp::VAddF32 | MOp::VMulF32 | MOp::VFmaF32 | MOp::VMaxF32 | MOp::VPkAddF32)
}
