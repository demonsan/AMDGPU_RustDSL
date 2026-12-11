//! VGPR-window grouping (gfx1250, opt-in: lowering token `msbgroup` or `AMDC_MSB_GROUP`): with more than 256 VGPRs every instruction's
//! operands select their 256-register window through `s_set_vgpr_msb` (msb.rs); an epilogue that converts accumulators spread over several
//! windows in their natural order switches the windows almost every instruction. Per block, a list schedule over the dependence graph (the
//! shared one, plus the PHYSICAL register dependences of the allocation: this runs after register allocation) that keeps issuing ready
//! instructions whose windows match the current state, and only when none does takes the earliest ready instruction in program order. The
//! new order is applied only when it emits fewer window switches than the old one. Measured on MI450 node (2026-11-21, tools/mi450/msbgroup_ab.sh):
//! GEMM ks4_s2_epit_roles 504 -> 420 switches but 8192^3 -1.7 %, MLA _ws 452 -> 423 switches and +0.3 .. +1 %: it costs latency hiding, so opt-in.
//! (It does not help an epilogue whose temporaries / store address sit in another window than the sources: those need allocation.)

use super::msb::Msb;
use crate::mir::*;
use crate::regalloc::Alloc;

pub fn enabled(m: &MFunction) -> bool {
    std::env::var("AMDC_NO_MSB_GROUP").is_err() && (m.msb_group || std::env::var("AMDC_MSB_GROUP").is_ok())
}

/// The window needs of one instruction (per slot), from its emitted lines; None: it has no VGPR operand above v255 and does not care.
fn needs(a: &Alloc, inst: &MInst) -> [Option<u8>; 4] {
    let mut need = [None; 4];
    let Ok(lines) = super::emit::inst_lines(a, inst) else { return need };
    for l in lines {
        // the switch window() would emit from an all-unknown state tells the needed slots: run it from two different states and keep the
        // slots it sets in both
        let mut s0 = Msb([0; 4]);
        let mut s1 = Msb([3; 4]);
        let (Ok(_), Ok(_)) = (super::msb::window(&l, &mut s0, false), super::msb::window(&l, &mut s1, false)) else { continue };
        for k in 0..4 {
            if s0.0[k] == s1.0[k] {
                need[k] = Some(s0.0[k]);
            }
        }
    }
    need
}

fn switches(needs: &[[Option<u8>; 4]], order: &[usize]) -> usize {
    let mut cur = [0u8; 4];
    let mut n = 0;
    for &i in order {
        let mut want = cur;
        for k in 0..4 {
            if let Some(m) = needs[i][k] {
                want[k] = m;
            }
        }
        if want != cur {
            n += 1;
            cur = want;
        }
    }
    n
}

fn phys_regs(m: &MFunction, a: &Alloc, r: VReg) -> Vec<u32> {
    let w = m.vreg_class(r).dwords();
    let mut t = r;
    let mut off = 0u32;
    while let Some(&(u, k)) = m.alias.get(&t) {
        off += k as u32;
        t = u;
    }
    let Some(&p) = a.phys.get(t as usize) else { return Vec::new() };
    if p == u32::MAX {
        return Vec::new();
    }
    let s = a.scalar.get(t as usize).copied().unwrap_or(false);
    (0..w).map(|k| if s { (p + off + k) | 0x8000_0000 } else { p + off + k }).collect()
}

fn apply_nd(mut st: [u8; 4], nd: [Option<u8>; 4]) -> [u8; 4] {
    for k in 0..4 {
        if let Some(mm) = nd[k] {
            st[k] = mm;
        }
    }
    st
}

fn fits_at(nd: [Option<u8>; 4], st: [u8; 4]) -> bool {
    (0..4).all(|k| nd[k].map_or(true, |m| m == st[k]))
}

/// `(coexec_slots, max_back_to_back_penalty_cycles)` for a gfx1250 XDL WMMA instruction.
fn wmma_info(op: MOp) -> Option<(u32, usize)> {
    let (_ww, vw) = super::hazards::wmma_windows(op)?;
    let pen = if vw >= 3 { 4 } else { 2 };
    Some((vw, pen))
}

fn wmma_penalty(w_info: &[Option<(u32, usize)>], slot_cost: &[u32], fence: &[bool], order: &[usize]) -> usize {
    let mut tot = 0usize;
    let mut last_w: Option<(u32, usize)> = None;
    let mut fill_cnt = 0u32;
    for &i in order {
        if fence[i] {
            last_w = None;
            fill_cnt = 0;
        } else if let Some(wi) = w_info[i] {
            if let Some((ps, pp)) = last_w {
                if fill_cnt < ps {
                    tot += pp * (ps - fill_cnt) as usize / ps as usize;
                }
            }
            last_w = Some(wi);
            fill_cnt = 0;
        } else if slot_cost[i] > 0 {
            fill_cnt = fill_cnt.saturating_add(slot_cost[i]);
        }
    }
    tot
}

/// Reorders the blocks of `m`; returns (blocks reordered, window switches saved).
pub fn group(m: &mut MFunction, a: &Alloc) -> (usize, usize) {
    if !enabled(m) || m.exact {
        return (0, 0);
    }
    let (mut blocks, mut saved) = (0usize, 0usize);
    for bi in 0..m.blocks.len() {
        let insts = m.blocks[bi].insts.clone();
        let n = insts.len();
        if n < 3 {
            continue;
        }
        let nd: Vec<[Option<u8>; 4]> = insts.iter().map(|i| needs(a, i)).collect();
        let w_info: Vec<Option<(u32, usize)>> = insts.iter().map(|i| wmma_info(i.op)).collect();
        let has_wmma = w_info.iter().any(|w| w.is_some());
        // `slot_cost[j]`: VALU co-exec slots consumed (`2` for 2-cycle repeat transcendentals like `v_exp_f32`, `1` for normal `v_*`);
        // `is_ds_filler[j]`: `ds_load*` / `ds_store*` (issues on LDS pipe in parallel with XDL+VALU, capped at 2 per WMMA shadow).
        let mut slot_cost = vec![0u32; n];
        let mut is_ds_filler = vec![false; n];
        for (j, i) in insts.iter().enumerate() {
            if w_info[j].is_some() {
                continue;
            }
            let at = crate::op_attrs::attrs(i.op);
            let mn = at.mnemonic;
            if mn.starts_with("v_") && i.op != MOp::VReadPhys {
                slot_cost[j] = if at.transcendental { 2 } else { 1 };
            } else if mn.starts_with("ds_load") || mn.starts_with("ds_store") || mn.starts_with("ds_read") || mn.starts_with("ds_write") {
                is_ds_filler[j] = true;
            }
        }
        let _is_filler: Vec<bool> = (0..n).map(|j| slot_cost[j] > 0 || is_ds_filler[j]).collect();
        let orig: Vec<usize> = (0..n).collect();
        let before = switches(&nd, &orig);
        if before < 2 && !has_wmma {
            continue;
        }
        let g = crate::sched::depgraph::build(m, &insts, &m.blocks[bi].term, false);
        let mut preds: Vec<Vec<usize>> = (0..n).map(|j| g.preds[j].iter().map(|&(i, _)| i).collect()).collect();
        let mut phys_rd: Vec<Vec<u32>> = Vec::with_capacity(n);
        let mut phys_wr: Vec<Vec<u32>> = Vec::with_capacity(n);
        // physical register dependences (RAW / WAR / WAW on the allocated registers)
        {
            let mut last_w: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
            let mut reads_since: std::collections::HashMap<u32, Vec<usize>> = std::collections::HashMap::new();
            for (j, inst) in insts.iter().enumerate() {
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
                phys_rd.push(rd.into_iter().filter(|&x| x < 0x8000_0000).collect());
                phys_wr.push(wr.into_iter().filter(|&x| x < 0x8000_0000).collect());
            }
        }
        // pinned instructions and anything that is not a plain ALU / memory op keep their order relative to everything (a barrier: every
        // earlier instruction precedes it, it precedes every later one)
        let fence: Vec<bool> = insts.iter().enumerate().map(|(j, i)| i.pin || i.words.is_some() || !matches!(g.eff[j].fence, crate::sched::effects::Fence::None)).collect();
        // memory operations keep their relative order (counted waits - lgkmcnt / dscnt / vmcnt - name the N most recent ones)
        let mut last_mem: Option<usize> = None;
        for j in 0..n {
            let e = &g.eff[j];
            if e.mem.is_some() || e.smem || crate::op_attrs::attrs(insts[j].op).mnemonic.starts_with("tensor_") {
                if let Some(p) = last_mem {
                    preds[j].push(p);
                }
                last_mem = Some(j);
            }
        }
        let mut last_fence: Option<usize> = None;
        for j in 0..n {
            if let Some(f) = last_fence {
                preds[j].push(f);
            }
            if fence[j] {
                let start = last_fence.map_or(0, |f| f + 1);
                preds[j].extend(start..j);
                last_fence = Some(j);
            }
        }
        for p in preds.iter_mut() {
            p.sort_unstable();
            p.dedup();
        }
        let mut npred: Vec<usize> = preds.iter().map(|p| p.len()).collect();
        let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (j, p) in preds.iter().enumerate() {
            for &i in p {
                succs[i].push(j);
            }
        }
        let mut wmma_dist = vec![usize::MAX; n];
        for j in (0..n).rev() {
            if w_info[j].is_some() {
                wmma_dist[j] = j;
            } else {
                for &s in &succs[j] {
                    if wmma_dist[s] < wmma_dist[j] {
                        wmma_dist[j] = wmma_dist[s];
                    }
                }
            }
        }
        let mut next_fence = vec![n; n];
        let mut nf = n;
        for j in (0..n).rev() {
            next_fence[j] = nf;
            if fence[j] {
                nf = j;
            }
        }
        let mut issued = vec![false; n];
        let mut ready: std::collections::BTreeSet<usize> = (0..n).filter(|&j| npred[j] == 0).collect();
        let mut order: Vec<usize> = Vec::with_capacity(n);
        let mut cur = [0u8; 4];
        let mut slots_rem = 0u32;
        let mut ds_rem = 0u32;
        let mut wmma_pend: Vec<(usize, u32, u32)> = Vec::new();
        let mut last_trans: Option<usize> = None;
        while !ready.is_empty() {
            let no_valu_haz = |j: usize| -> bool {
                if slot_cost[j] == 0 {
                    return true;
                }
                for &(wi, _vw, _) in &wmma_pend {
                    if phys_wr[wi].iter().any(|d| phys_rd[j].contains(d) || phys_wr[j].contains(d))
                        || phys_rd[wi].iter().any(|s| phys_wr[j].contains(s))
                    {
                        return false;
                    }
                }
                if slot_cost[j] == 1 {
                    if let Some(ti) = last_trans {
                        if phys_wr[ti].iter().any(|d| phys_rd[j].contains(d) || phys_wr[j].contains(d))
                            || phys_rd[ti].iter().any(|s| phys_wr[j].contains(s))
                        {
                            return false;
                        }
                    }
                }
                true
            };
            let pick = if !has_wmma {
                ready
                    .iter()
                    .copied()
                    .find(|&j| fits_at(nd[j], cur) && nd[j].iter().any(|x| x.is_some()))
                    .or_else(|| ready.iter().copied().find(|&j| nd[j].iter().all(|x| x.is_none())))
                    .unwrap_or_else(|| *ready.iter().next().unwrap())
            } else if slots_rem > 0 || ds_rem > 0 {
                // Inside an XDL WMMA co-execution shadow:
                // 1) `ds_rem > 0`: 0-switch `ds_load`/`ds_store` filler,
                // 2) `slots_rem > 0`: 0-switch hazard-free VALU filler (including `v_exp_f32` at `slot_cost = 2`),
                // 3) window-neutral SALU/control non-WMMA (`keeps cur intact`),
                // 4) cross-window hazard-free VALU/DS filler (`2` zero-delay `s_set_vgpr_msb` switches per 4-slot WMMA).
                let ds_0sw = if ds_rem > 0 {
                    ready.iter().copied().find(|&j| is_ds_filler[j] && fits_at(nd[j], cur))
                } else {
                    None
                };
                let valu_0sw = if slots_rem > 0 {
                    ready.iter().copied().find(|&j| slot_cost[j] > 0 && fits_at(nd[j], cur) && no_valu_haz(j))
                } else {
                    None
                };
                ds_0sw
                    .or(valu_0sw)
                    .or_else(|| ready.iter().copied().find(|&j| w_info[j].is_none() && no_valu_haz(j) && fits_at(nd[j], cur) && nd[j].iter().any(|x| x.is_some())))
                    .or_else(|| ready.iter().copied().find(|&j| w_info[j].is_none() && nd[j].iter().all(|x| x.is_none())))
                    .or_else(|| ready.iter().copied().find(|&j| no_valu_haz(j) && fits_at(nd[j], cur) && nd[j].iter().any(|x| x.is_some())))
                    .or_else(|| ready.iter().copied().find(|&j| no_valu_haz(j)))
                    .unwrap_or_else(|| *ready.iter().next().unwrap())
            } else {
                // Co-execution window is full (`slots_rem == 0`): launch a 0-switch WMMA first, else ANY ready WMMA, else hazard-free op!
                ready
                    .iter()
                    .copied()
                    .find(|&j| w_info[j].is_some() && fits_at(nd[j], cur))
                    .or_else(|| ready.iter().copied().find(|&j| w_info[j].is_some()))
                    .or_else(|| ready.iter().copied().find(|&j| no_valu_haz(j) && fits_at(nd[j], cur) && nd[j].iter().any(|x| x.is_some())))
                    .or_else(|| ready.iter().copied().find(|&j| nd[j].iter().all(|x| x.is_none())))
                    .or_else(|| ready.iter().copied().find(|&j| no_valu_haz(j)))
                    .unwrap_or_else(|| *ready.iter().next().unwrap())
            };
            ready.remove(&pick);
            issued[pick] = true;
            cur = apply_nd(cur, nd[pick]);
            order.push(pick);
            for &s in &succs[pick] {
                npred[s] -= 1;
                if npred[s] == 0 {
                    ready.insert(s);
                }
            }
            if fence[pick] {
                slots_rem = 0;
                ds_rem = 0;
                wmma_pend.clear();
                last_trans = None;
            } else {
                if slot_cost[pick] > 0 || w_info[pick].is_some() {
                    for w in &mut wmma_pend {
                        w.2 += 1;
                    }
                    wmma_pend.retain(|&(_, vw, dist)| dist < vw);
                    last_trans = if slot_cost[pick] == 2 { Some(pick) } else { None };
                }
                if let Some((s, _)) = w_info[pick] {
                    wmma_pend.push((pick, s, 0));
                    let end = next_fence[pick];
                    let gaps = (0..end).filter(|&k| !issued[k] && w_info[k].is_some()).count();
                    let rem_v: usize = (0..end).filter(|&k| !issued[k] && slot_cost[k] > 0).map(|k| slot_cost[k] as usize).sum();
                    let rem_ds = (0..end).filter(|&k| !issued[k] && is_ds_filler[k]).count();
                    slots_rem = if gaps == 0 || rem_v == 0 {
                        0
                    } else if rem_v < (s as usize) * gaps {
                        ((rem_v + gaps - 1) / gaps).max(1).min(s as usize) as u32
                    } else {
                        s
                    };
                    ds_rem = if gaps == 0 || rem_ds == 0 { 0 } else { 2 };
                } else if slot_cost[pick] > 0 {
                    slots_rem = slots_rem.saturating_sub(slot_cost[pick]);
                } else if is_ds_filler[pick] {
                    ds_rem = ds_rem.saturating_sub(1);
                }
            }
        }
        if order.len() != n {
            continue;
        }
        let after = switches(&nd, &order);
        let accept = if has_wmma {
            let pen_before = wmma_penalty(&w_info, &slot_cost, &fence, &orig);
            let pen_after = wmma_penalty(&w_info, &slot_cost, &fence, &order);
            after + pen_after < before + pen_before
        } else {
            after < before
        };
        if accept {
            m.blocks[bi].insts = order.iter().map(|&i| insts[i].clone()).collect();
            blocks += 1;
            saved += before.saturating_sub(after);
        }
    }
    (blocks, saved)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn msbgroup_interleaves_same_or_grouped_fillers_into_wmma_slots() {
        crate::target::with_target(crate::target::by_name("gfx1250").unwrap(), || {
            let mut vregs = Vec::new();
            let mut b0 = Block::new(0);
            // 2 independent BF16 WMMAs (`[1, 0, 2, 2]`) + 4 independent VALU fillers (`[1, 0, None, 2]`) that share the exact same
            // 256-VGPR MSB state (`0` switches!). Plain window grouping would clump `W0, W1, f0..f3` or `f0..f3, W0, W1`; WMMA-slot-aware
            // grouping interleaves `W0, f0..f3, W1` with zero switches and zero back-to-back WMMA penalty.
            let mut phys = Vec::new();
            for k in 0..2u32 {
                let d = vregs.len() as u32;
                vregs.push(RClass::V8);
                phys.push(512 + k * 8); // Win 2
                let a = vregs.len() as u32;
                vregs.push(RClass::V8);
                phys.push(256 + k * 8); // Win 1
                let b = vregs.len() as u32;
                vregs.push(RClass::V8);
                phys.push(16 + k * 8); // Win 0
                b0.insts.push(MInst::new(MOp::VWmmaF32_16x16x32Bf16).def(d).srcreg(a).srcreg(b).srcreg(d));
            }
            for k in 0..4u32 {
                let dst = vregs.len() as u32;
                vregs.push(RClass::V1);
                phys.push(536 + k); // Win 2
                let s0 = vregs.len() as u32;
                vregs.push(RClass::V1);
                phys.push(280 + k); // Win 1
                let s1 = vregs.len() as u32;
                vregs.push(RClass::V1);
                phys.push(40 + k); // Win 0
                b0.insts.push(MInst::new(MOp::VAddF32).def(dst).srcreg(s0).srcreg(s1));
            }
            b0.term = Term::Endpgm;
            let scalar = vec![false; vregs.len()];
            let mut m = MFunction {
                name: "t_msbgroup_wmma_slots".into(),
                args: Vec::new(),
                kernarg_size: 0,
                workgroup_size: 128,
                lds_bytes: 0,
                fp_mode: None,
                exact: false,
                blocks: vec![b0],
                vregs,
                loops: Vec::new(),
                alias: Default::default(),
                elide_fallthrough: false,
                edge_pad: false,
                ra_dword: false,
                ra_compact: false,
                vopd: false,
                vopd_cnd: false,
                vopd_cnd_regions: Vec::new(),
                msb_group: true,
                mode2: true,
                ra_lru: false,
                agpr_pin: Default::default(),
                reg_hints: Default::default(),
            };
            let alloc = Alloc { phys, max_v: 520, max_s: 16, scalar };
            let (reordered, _) = group(&mut m, &alloc);
            assert_eq!(reordered, 1, "msbgroup must reorder back-to-back WMMAs to fill co-exec slots");
            let ops: Vec<bool> = m.blocks[0].insts.iter().map(|i| i.op.is_wmma()).collect();
            assert_eq!(ops, vec![true, false, false, false, false, true], "4 fillers must separate the two BF16 WMMAs: {ops:?}");
        });
    }

    #[test]
    fn msbgroup_paces_fillers_across_accumulator_chained_wmmas() {
        crate::target::with_target(crate::target::by_name("gfx1250").unwrap(), || {
            let mut vregs = Vec::new();
            let mut b0 = Block::new(0);
            let mut phys = Vec::new();
            // 2 accumulators `d0, d1`, each updated twice (`e = 0` then `e = 1` -> 4 BF16 WMMAs total, 3 inter-WMMA gaps),
            // plus 6 independent same-window fillers (`2` per gap!). Counting only `ready` WMMAs at `e = 0` would see 1 gap
            // and burn 4 fillers on the first gap, leaving the last two WMMAs back-to-back.
            let mut accs = Vec::new();
            for k in 0..2u32 {
                let d = vregs.len() as u32;
                vregs.push(RClass::V8);
                phys.push(512 + k * 8);
                accs.push(d);
            }
            for e in 0..2u32 {
                for (k, &d) in accs.iter().enumerate() {
                    let a = vregs.len() as u32;
                    vregs.push(RClass::V8);
                    phys.push(256 + (2 * e + k as u32) * 8);
                    let bm = vregs.len() as u32;
                    vregs.push(RClass::V8);
                    phys.push(16 + (2 * e + k as u32) * 8);
                    b0.insts.push(MInst::new(MOp::VWmmaF32_16x16x32Bf16).def(d).srcreg(a).srcreg(bm).srcreg(d));
                }
            }
            for k in 0..6u32 {
                let dst = vregs.len() as u32;
                vregs.push(RClass::V1);
                phys.push(544 + k);
                let s0 = vregs.len() as u32;
                vregs.push(RClass::V1);
                phys.push(320 + k);
                let s1 = vregs.len() as u32;
                vregs.push(RClass::V1);
                phys.push(80 + k);
                b0.insts.push(MInst::new(MOp::VAddF32).def(dst).srcreg(s0).srcreg(s1));
            }
            b0.term = Term::Endpgm;
            let scalar = vec![false; vregs.len()];
            let mut m = MFunction {
                name: "t_msbgroup_chained_wmma_pacing".into(),
                args: Vec::new(),
                kernarg_size: 0,
                workgroup_size: 128,
                lds_bytes: 0,
                fp_mode: None,
                exact: false,
                blocks: vec![b0],
                vregs,
                loops: Vec::new(),
                alias: Default::default(),
                elide_fallthrough: false,
                edge_pad: false,
                ra_dword: false,
                ra_compact: false,
                vopd: false,
                vopd_cnd: false,
                vopd_cnd_regions: Vec::new(),
                msb_group: true,
                mode2: true,
                ra_lru: false,
                agpr_pin: Default::default(),
                reg_hints: Default::default(),
            };
            let alloc = Alloc { phys, max_v: 560, max_s: 16, scalar };
            group(&mut m, &alloc);
            let ops: Vec<bool> = m.blocks[0].insts.iter().map(|i| i.op.is_wmma()).collect();
            assert_eq!(
                ops,
                vec![true, false, false, true, false, false, true, false, false, true],
                "6 fillers across 4 chained WMMAs must pace at 2 fillers per gap (`W f f W f f W f f W`): {ops:?}",
            );
        });
    }
}
