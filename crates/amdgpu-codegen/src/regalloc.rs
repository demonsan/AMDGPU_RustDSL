//! Linear-scan register allocation over virtual registers.
//!
//! Only the classes and rules this backend needs are modelled: one VGPR file
//! (with 64-bit pairs requiring an even base) and one SGPR file. ABI registers
//! are reserved. Spilling is not implemented on purpose: a kernel that does not
//! fit is a compile error rather than a silent performance cliff.

use std::collections::{HashMap, HashSet};

use crate::mir::*;

pub struct Alloc {
    pub phys: Vec<u32>,
    pub max_v: u32,
    pub max_s: u32,
    /// Per vreg: lives in an SGPR (so a VALU source operand prints `sN`).
    pub scalar: Vec<bool>,
}

/// VGPRs of the compilation's target (gfx950 256; gfx1250 1024, above v255 through the VGPR MSBs the gfx1250 emitter sets)
fn vgpr_count() -> usize {
    let hw = crate::target::cur().regs.vgpr.count as usize;
    VGPR_CAP.with(|c| c.get()).map_or(hw, |cap| cap.min(hw))
}
/// AGPRs per wave (a0..a255); arch VGPR + AGPR together must fit the unified 512-register file.
#[allow(non_snake_case)]
fn AGPR_COUNT() -> usize {
    crate::target::agpr_count(crate::target::tgt()) as usize
}
#[allow(non_snake_case)]
pub fn UNIFIED_FILE() -> u32 {
    crate::target::unified_total(crate::target::tgt())
}
// 102 usable SGPRs (the descriptor's next_free_sgpr must stay <= 102; vcc is separate)
#[allow(non_snake_case)]
fn SGPR_COUNT() -> usize {
    crate::target::tgt().regs.sgpr.count as usize
}

/// Reserved: v0 holds workitem id; s0:s1 kernarg pointer; s2..s4 workgroup ids.
#[allow(non_snake_case)]
fn V_RESERVED() -> usize {
    crate::target::tgt().regs.vgpr.reserved as usize
}
/// SGPRs the allocator never hands out: the target's reserved ones (gfx950: the ABI inputs) and, on gfx1250, the kernarg dwords the
/// hardware preloads after the kernarg pointer (s[2 .. 2 + n], read by `SReadPhys` copies).
fn s_reserved() -> usize {
    let t = crate::target::cur();
    t.regs.sgpr.reserved as usize + if t.name == "gfx1250" { crate::target::gfx1250::preload_n() as usize } else { 0 }
}

pub fn allocate(m: &MFunction) -> Result<Alloc, String> {
    if std::env::var("AMDC_ROLE_DEBUG").is_ok() {
        let (peak, at, blk) = pressure_profile(m);
        eprintln!("precise VGPR pressure: peak {peak} dwords at position {at} (block {blk})");
    }
    let a = allocate_any(m)?;
    // register groups (`RegMark::Window`): every member in its 256-register window
    for &(r, g) in &m.reg_hints.windows {
        let p = a.phys.get(r as usize).copied().unwrap_or(u32::MAX);
        let w = m.vreg_class(r).dwords() as u32;
        if p == u32::MAX || p / 256 != g as u32 || (p + w - 1) / 256 != g as u32 {
            return Err(format!("register group: r{r} ({:?}) at v{p} is not in group {g} (v{}..v{})", m.vreg_class(r), 256 * g as u32, 256 * g as u32 + 255));
        }
    }
    // (diagnostics) AMDC_ALLOC_DUMP=<file>: every instruction with its IR statement / value and the allocated registers
    if let Ok(path) = std::env::var("AMDC_ALLOC_DUMP") {
        let name = |r: VReg| -> String {
            let c = m.vreg_class(r);
            let p = a.phys.get(r as usize).copied().unwrap_or(u32::MAX);
            format!("r{r}:{}{p}{}", if c.is_scalar() { "s" } else { "v" }, if c.dwords() > 1 { format!("+{}", c.dwords()) } else { String::new() })
        };
        let mut out = String::new();
        for (bi, b) in m.blocks.iter().enumerate() {
            out.push_str(&format!("block {bi} (label {})\n", b.label));
            for (ii, i) in b.insts.iter().enumerate() {
                let srcs: Vec<String> = i.srcs.iter().map(|s| match s { Src::Reg(r) => name(*r), other => format!("{other:?}") }).collect();
                out.push_str(&format!("  {bi}.{ii} stmt={} val={} {:?} dst={} srcs=[{}] imm={}\n", i.stmt as i64 - 1, i.origin as i64, i.op, i.dst.map(name).unwrap_or_default(), srcs.join(", "), i.imm));
            }
        }
        let _ = std::fs::write(path, out);
    }
    if m.reg_hints.active() {
        crate::regplan::check(m, &a)?;
    }
    Ok(a)
}

fn allocate_any(m: &MFunction) -> Result<Alloc, String> {
    // `racompact` (a kernel's lowering token; `AMDC_RA_COMPACT` for A/B): the smaller of the scan and the two-phase packing.
    // On gfx1250, when `ralru` is also requested, `two_phase` only wins when it crosses into a strictly higher WGP occupancy tier
    // (taking both 16-VGPR block granularity and the 320 KiB WGP LDS pool into account); inside the same occupancy tier `scan` keeps
    // `ralru`'s register rotation so Mode-2 loads do not stall on false WAR/WAW matrix drains.
    let is_1250 = crate::target::cur().name == "gfx1250";
    let hold = is_1250 && (m.reg_hints.wmma_hold > 0 || std::env::var("AMDC_WMMA_HOLD").is_ok()) && m.workgroup_size <= 128;
    if (m.ra_compact || std::env::var("AMDC_RA_COMPACT").is_ok()) && !(is_1250 && !m.reg_hints.windows.is_empty()) {
        let tp = allocate_two_phase(m).and_then(|a| checked(m, a, "two-phase"));
        let sc = allocate_with(m, false);
        let is_1250_lru = crate::target::cur().name == "gfx1250" && (m.ra_lru || m.mode2 || std::env::var("AMDC_RA_LRU").is_ok()) && std::env::var("AMDC_NO_RA_LRU").is_err();
        let wgs_1250 = |mv: u32| -> usize {
            wgs_per_wgp_1250(m.workgroup_size, m.lds_bytes, mv)
        };
        return match (sc, tp) {
            (Ok(s), Ok(t)) => Ok(if is_1250_lru {
                if wgs_1250(t.max_v) > wgs_1250(s.max_v)
                    || (hold && wgs_1250(t.max_v) == wgs_1250(s.max_v) && !(s.max_v <= 256 && t.max_v > 256))
                    || (wgs_1250(t.max_v) == wgs_1250(s.max_v) && t.max_v <= 256 && s.max_v > 256)
                {
                    t
                } else {
                    s
                }
            } else if hold || t.max_v < s.max_v {
                t
            } else {
                s
            }),
            (Ok(s), Err(_)) => Ok(s),
            (Err(_), Ok(t)) => Ok(t),
            (Err(_), Err(_)) => allocate_any_default(m),
        };
    }
    allocate_any_default(m)
}

fn allocate_any_default(m: &MFunction) -> Result<Alloc, String> {
    // (the author's windows as hints, the register groups and the matrix-source hold live in the two-phase packing)
    let hold = m.reg_hints.wmma_hold > 0 || std::env::var("AMDC_WMMA_HOLD").is_ok();
    if (!m.reg_hints.released_pins_v.is_empty() && std::env::var("AMDC_REL_WINDOWS").map_or(false, |v| v == "1" || v == "2")) || !m.reg_hints.windows.is_empty() || hold {
        return allocate_two_phase(m).and_then(|a| checked(m, a, "two-phase"));
    }
    if std::env::var("AMDC_RA_TRY_ALL").is_ok() {
        let show = |r: &Result<Alloc, String>| r.as_ref().map(|a| a.max_v.to_string()).unwrap_or_else(|e| e.chars().take(120).collect());
        eprintln!("RA-TRY {}: scan {} | scan-top {} | two-phase {}", m.name, show(&allocate_with(m, false)), show(&allocate_with(m, true)), show(&allocate_two_phase(m).and_then(|a| checked(m, a, "two-phase"))));
    }
    // First try the compact policy. If the kernel runs out of registers only because wide
    // tuples cannot find an aligned hole between scattered singles, retry with the singles
    // packed from the top of the file so the low registers stay available for tuples.
    match allocate_with(m, false) {
        Err(e) if e.contains("out of VGPRs") => match allocate_with(m, true) {
            // last resort: offline two-phase packing (wide tuples first, singles into the remaining holes in time)
            Err(e2) if e2.contains("out of VGPRs") => allocate_two_phase(m).and_then(|a| checked(m, a, "two-phase")).map_err(|e3| if e3.contains("out of VGPRs") { format!("{e2}  ||  {e3}") } else { e3 }),
            other => other,
        },
        other => other,
    }
}

/// Reject an allocation whose reaching-writer check fails (the hole-filling packing must never ship a clobbered value).
fn checked(m: &MFunction, a: Alloc, what: &str) -> Result<Alloc, String> {
    let v = check_reaching(m, &a);
    if v.is_empty() {
        Ok(a)
    } else {
        Err(format!("{what} allocation failed the reaching-writer check ({} violations), e.g. {}", v.len(), v[0]))
    }
}

fn allocate_with(m: &MFunction, singles_from_top: bool) -> Result<Alloc, String> {
    allocate_policy(m, Policy::Scan { singles_from_top })
}

fn allocate_two_phase(m: &MFunction) -> Result<Alloc, String> {
    allocate_policy(m, Policy::TwoPhase)
}

#[derive(Clone, Copy)]
enum Policy {
    Scan { singles_from_top: bool },
    TwoPhase,
}

thread_local! {
    /// the plain allocation computed inside the `ralru` one (its register count bounds the rotation)
    static LRU_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// gfx1250 retry: wide tuples (accumulators) first above v255, so the low window stays free for the operands that must be in v0..v255
    static WIDE_HIGH: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static ACC_HIGH: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// gfx1250 two-phase compact retry when cold-gap rotation fragments across an occupancy or 256-VGPR window cliff
    static COLD_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// gfx1250 fallback to baseline two-phase packing when Mode-2 load/VALU pool separation overflows tight 1024-VGPR kernels
    static MEM_SEP_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// gfx1250 occupancy-cliff VGPR ceiling attempt (`512` for 4-wave <=160 KiB LDS kernels so 2 CTAs/WGP co-reside when peak live <= 512)
    static VGPR_CAP: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    /// Progressive `wmmahold` relaxation (`0` = full, `1` = half, `2` = off) when a tight 256-VGPR window overflows under `wmmahold`.
    static HOLD_RELAX: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

/// gfx1250: the VGPR values an instruction reads WITHOUT the VGPR MSBs, so they must sit in v0..v255 (CDNA5 ISA section 3.3.2.3, section 7.12.6:
/// the scale sources of `v_wmma_scale*`; LLVM `VCSrc_b32_Lo256`): the last two register sources of the scaled WMMA MOps (their tuple roots).
fn low_window_values(m: &MFunction) -> std::collections::HashSet<VReg> {
    let mut s = std::collections::HashSet::new();
    if crate::target::cur().name != "gfx1250" {
        return s;
    }
    let root = |mut r: VReg| {
        while let Some(&(u, _)) = m.alias.get(&r) {
            r = u;
        }
        r
    };
    for b in &m.blocks {
        for i in &b.insts {
            if i.op.is_wmma_scaled() {
                let regs: Vec<VReg> = i.srcs.iter().filter_map(|x| if let Src::Reg(r) = x { Some(*r) } else { None }).collect();
                for r in regs.iter().rev().take(2) {
                    s.insert(root(*r));
                }
            }
            // (experiment, AMDC_DS_STORE_LOW=1: DS-store address and data in v0..v255. Not needed: the shipped gfx1250 GEMMs store with
            // address and data in different windows and are bit-exact, so the hardware applies separate MSBs as LLVM's table says)
            if crate::env_flags::get(|f| f.ds_store_low, || std::env::var_os("AMDC_DS_STORE_LOW").is_some()) && { let mn = crate::op_attrs::attrs(i.op).mnemonic; mn.starts_with("ds_store") || mn.starts_with("ds_write") } {
                for r in i.srcs.iter().filter_map(|x| if let Src::Reg(r) = x { Some(*r) } else { None }) {
                    if m.vreg_class(r).is_vector() {
                        s.insert(root(r));
                    }
                }
            }
            // DPP instructions (`v_mov_b32_dpp`, the cross-lane exchanges of a packing epilogue): the MSB table has no DPP forms, so their
            // registers stay in v0..v255 (no window switch needed)
            if crate::op_attrs::attrs(i.op).mnemonic.ends_with("_dpp") {
                for r in i.dst.iter().copied().chain(i.srcs.iter().filter_map(|x| if let Src::Reg(r) = x { Some(*r) } else { None })) {
                    if m.vreg_class(r).is_vector() {
                        s.insert(root(r));
                    }
                }
            }
        }
    }
    s
}

/// The accumulator tuples of the matrix ops (their destination and the C source), as tuple roots.
fn matrix_accumulators(m: &MFunction) -> std::collections::HashSet<VReg> {
    let root = |mut r: VReg| {
        while let Some(&(u, _)) = m.alias.get(&r) {
            r = u;
        }
        r
    };
    let mut s = std::collections::HashSet::new();
    for b in &m.blocks {
        for i in &b.insts {
            if crate::op_attrs::attrs(i.op).cost.pipe == crate::sched::model::Pipe::Mfma {
                if let Some(d) = i.dst {
                    s.insert(root(d));
                }
                if let Some(Src::Reg(c)) = i.srcs.iter().filter(|x| matches!(x, Src::Reg(_))).nth(2) {
                    s.insert(root(*c));
                }
            }
        }
    }
    s
}

fn allocate_policy(m: &MFunction, policy: Policy) -> Result<Alloc, String> {
    if crate::target::cur().name == "gfx1250" && VGPR_CAP.with(|c| c.get()).is_none() {
        let waves_wg = (m.workgroup_size as usize).div_ceil(32).max(1);
        let wgs_lds = if m.lds_bytes > 0 { (320 * 1024 / m.lds_bytes as usize).max(1) } else { 1 };
        let max_win_reg = m.reg_hints.windows.iter().map(|&(_, g)| (g as usize + 1) * 256).max().unwrap_or(0);
        if wgs_lds >= 2 {
            let occ_waves = ((wgs_lds.min(2)) * waves_wg).div_ceil(4).max(1);
            let cap = (1024 / occ_waves) / 16 * 16;
            if (256..1024).contains(&cap) && max_win_reg <= cap {
                VGPR_CAP.with(|c| c.set(Some(cap)));
                let r_cap = allocate_policy(m, policy);
                VGPR_CAP.with(|c| c.set(None));
                if r_cap.is_ok() {
                    return r_cap;
                }
            }
        }
        if waves_wg > 4 {
            let hard_cap = (1024 / waves_wg.div_ceil(4).max(1)) / 16 * 16;
            if (256..1024).contains(&hard_cap) && max_win_reg <= hard_cap {
                VGPR_CAP.with(|c| c.set(Some(hard_cap)));
                let r_hard = allocate_policy(m, policy);
                VGPR_CAP.with(|c| c.set(None));
                if r_hard.is_ok() {
                    return r_hard;
                }
            }
        }
    }
    let mut r = allocate_policy_once(m, policy);
    if r.is_err()
        && matches!(policy, Policy::TwoPhase)
        && crate::target::cur().name == "gfx1250"
        && m.mode2
        && !MEM_SEP_OFF.with(|c| c.get())
    {
        MEM_SEP_OFF.with(|c| c.set(true));
        r = allocate_policy(m, policy);
        MEM_SEP_OFF.with(|c| c.set(false));
        return r;
    }
    if matches!(policy, Policy::TwoPhase)
        && crate::target::cur().name == "gfx1250"
        && (m.ra_lru || m.mode2)
        && !COLD_OFF.with(|c| c.get())
        && r.as_ref().map_or(true, |a| a.max_v > 256)
    {
        COLD_OFF.with(|c| c.set(true));
        let rc = allocate_policy_once(m, policy);
        COLD_OFF.with(|c| c.set(false));
        if let Ok(ac) = rc {
            let take = match &r {
                Err(_) => true,
                Ok(a) => {
                    let w_c = wgs_per_wgp_1250(m.workgroup_size, m.lds_bytes, ac.max_v);
                    let w_a = wgs_per_wgp_1250(m.workgroup_size, m.lds_bytes, a.max_v);
                    w_c > w_a || (ac.max_v <= 256 && a.max_v > 256)
                }
            };
            if take {
                r = Ok(ac);
            }
        }
    }
    if let (Err(e), true) = (&r, std::env::var("AMDC_RA_PEAK").is_ok()) {
        eprintln!("RA-FIRST-ATTEMPT {}: {}", m.name, e.chars().take(160).collect::<String>());
    }
    // gfx1250: a value that must stay in v0..v255 found no low register: retry with the wide tuples placed above v255 first (only for a
    // VGPR failure: an SGPR shortage is not helped by moving vector tuples, it only spreads them)
    let vgpr_failure = matches!(&r, Err(e) if !e.contains("out of SGPRs"));
    if vgpr_failure && !WIDE_HIGH.with(|c| c.get()) && !low_window_values(m).is_empty() {
        WIDE_HIGH.with(|c| c.set(true));
        let mut r2 = allocate_policy_once(m, policy);
        if r2.is_err() && !COLD_OFF.with(|c| c.get()) {
            COLD_OFF.with(|c| c.set(true));
            r2 = allocate_policy_once(m, policy);
            COLD_OFF.with(|c| c.set(false));
        }
        WIDE_HIGH.with(|c| c.set(false));
        if r2.is_ok() {
            return r2;
        }
    }
    if r.is_err()
        && matches!(policy, Policy::TwoPhase)
        && HOLD_RELAX.with(|c| c.get()) == 0
        && (m.reg_hints.wmma_hold > 0 || std::env::var("AMDC_WMMA_HOLD").is_ok())
    {
        for step in [1u8, 2u8] {
            HOLD_RELAX.with(|c| c.set(step));
            let rh = allocate_policy(m, policy);
            HOLD_RELAX.with(|c| c.set(0));
            if rh.is_ok() {
                return rh;
            }
        }
    }
    // gfx1250 window plan (`AMDC_ACC_HIGH`): a kernel that needs more than 256 VGPRs is allocated again with the matrix accumulators
    // above v255 and every other value from v0 up, so its matrix ops read A / B in window 0 and C / D in window 1 with one MSB setting;
    // taken when it fits in no more registers than the first allocation
    if let Ok(a) = &r {
        if a.max_v > 256 && crate::target::cur().name == "gfx1250" && std::env::var("AMDC_ACC_HIGH").is_ok() && !matrix_accumulators(m).is_empty() {
            ACC_HIGH.with(|c| c.set(true));
            let r3 = allocate_policy_once(m, policy);
            ACC_HIGH.with(|c| c.set(false));
            if std::env::var("AMDC_RA_PEAK").is_ok() {
                eprintln!("ACC_HIGH {}: first {} VGPRs, window plan {:?}", m.name, a.max_v, r3.as_ref().map(|x| x.max_v).map_err(|e| e.chars().take(160).collect::<String>()));
            }
            if let Ok(a3) = &r3 {
                if a3.max_v.div_ceil(16) <= a.max_v.div_ceil(16) || std::env::var("AMDC_ACC_HIGH_ANY").is_ok() {
                    return r3;
                }
            }
        }
    }
    r
}

fn allocate_policy_once(m: &MFunction, policy: Policy) -> Result<Alloc, String> {
    let singles_from_top = matches!(policy, Policy::Scan { singles_from_top: true });
    let n = m.vregs.len();
    let mut start = vec![usize::MAX; n];
    let mut end = vec![0usize; n];

    let mut idx_of: Vec<Vec<usize>> = Vec::with_capacity(m.blocks.len());
    // Linear position of each block's first slot. An empty block still sits at a definite
    // position; using 0 for it would stretch every value live across it back to the start of
    // the function.
    let mut block_start: Vec<usize> = Vec::with_capacity(m.blocks.len());
    let mut next = 0usize;
    for b in &m.blocks {
        block_start.push(next);
        let mut v = Vec::with_capacity(b.insts.len());
        for _ in 0..b.insts.len() {
            v.push(next);
            next += 1;
        }
        idx_of.push(v);
    }

    // --- CFG ---------------------------------------------------------
    let label_to_block: std::collections::HashMap<u32, usize> =
        m.blocks.iter().enumerate().map(|(i, b)| (b.label, i)).collect();
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); m.blocks.len()];
    for (i, b) in m.blocks.iter().enumerate() {
        match &b.term {
            Term::Goto(t) => {
                if let Some(j) = label_to_block.get(t) {
                    succs[i].push(*j);
                }
            }
            Term::CondGoto { target, fall, .. } => {
                if let Some(j) = label_to_block.get(target) {
                    succs[i].push(*j);
                }
                if let Some(j) = label_to_block.get(fall) {
                    succs[i].push(*j);
                }
            }
            Term::Endpgm => {}
        }
    }

    // --- block-level liveness ---------------------------------------
    let mut use_set: Vec<HashSet<VReg>> = vec![HashSet::new(); m.blocks.len()];
    let mut def_set: Vec<HashSet<VReg>> = vec![HashSet::new(); m.blocks.len()];
    for (i, b) in m.blocks.iter().enumerate() {
        for inst in &b.insts {
            for r in inst.uses() {
                let r = m.canon(r);
                if !def_set[i].contains(&r) {
                    use_set[i].insert(r);
                }
            }
            if let Some(d) = inst.dst {
                def_set[i].insert(m.canon(d));
            }
        }
    }

    let mut live_in: Vec<HashSet<VReg>> = vec![HashSet::new(); m.blocks.len()];
    let mut live_out: Vec<HashSet<VReg>> = vec![HashSet::new(); m.blocks.len()];
    let mut changed = true;
    let mut guard = 0usize;
    while changed {
        changed = false;
        guard += 1;
        if guard > 10_000 {
            return Err("liveness did not converge".to_string());
        }
        for i in (0..m.blocks.len()).rev() {
            let mut out: HashSet<VReg> = HashSet::new();
            for s in &succs[i] {
                for r in &live_in[*s] {
                    out.insert(*r);
                }
            }
            let mut inn = use_set[i].clone();
            for r in &out {
                if !def_set[i].contains(r) {
                    inn.insert(*r);
                }
            }
            if inn != live_in[i] || out != live_out[i] {
                live_in[i] = inn;
                live_out[i] = out;
                changed = true;
            }
        }
    }

    // --- live intervals ---------------------------------------------
    let bump = |r: VReg, at: usize, start: &mut Vec<usize>, end: &mut Vec<usize>| {
        if at < start[r as usize] {
            start[r as usize] = at;
        }
        if at > end[r as usize] {
            end[r as usize] = at;
        }
    };

    for (bi, b) in m.blocks.iter().enumerate() {
        let mut live = live_out[bi].clone();
        for i in (0..b.insts.len()).rev() {
            let at = idx_of[bi][i];
            let snapshot: Vec<VReg> = live.iter().copied().collect();
            for r in snapshot {
                bump(r, at, &mut start, &mut end);
            }
            let inst = &b.insts[i];
            if let Some(d) = inst.dst {
                let d = m.canon(d);
                bump(d, at, &mut start, &mut end);
                live.remove(&d);
            }
            for r in inst.uses() {
                let r = m.canon(r);
                bump(r, at, &mut start, &mut end);
                live.insert(r);
            }
        }
        // Values live across the block boundary are live at block entry.
        let entry = idx_of[bi].first().copied().unwrap_or(block_start[bi]);
        let snapshot: Vec<VReg> = live.iter().copied().collect();
        for r in snapshot {
            bump(r, entry, &mut start, &mut end);
        }
    }

    // --- extend values that cross a loop backedge --------------------
    // A value live at a loop header is re-read on the next iteration, so its
    // interval must reach the latch instead of ending at its last use.
    for (header, latch) in &m.loops {
        let (hb, lb) = match (label_to_block.get(header), label_to_block.get(latch)) {
            (Some(h), Some(l)) => (*h, *l),
            _ => continue,
        };
        let latch_end = idx_of[lb].last().copied().unwrap_or(block_start[lb]);
        let vals: Vec<VReg> = live_in[hb].iter().copied().collect();
        for r in vals {
            if latch_end > end[r as usize] {
                end[r as usize] = latch_end;
            }
            if start[r as usize] == usize::MAX {
                start[r as usize] = 0;
            }
        }
    }

    // --- precise live segments (dword-level liveness, holes included) ------------------------------------------
    // Used by the two-phase policy: a register may be reused inside a hole of another value's live range. Liveness is
    // tracked per register DWORD (the scheduler's effects model: lane writes, partial writers, in-place operands), so a
    // fragment built lane by lane stays live between its lane writes.
    let mut segs: Vec<Vec<(usize, usize)>> = if matches!(policy, Policy::TwoPhase) { precise_segments(m, &idx_of, &succs) } else { vec![Vec::new(); n] };
    // (`wmmahold=N` / AMDC_WMMA_HOLD=N, mode 2) a matrix op's source registers stay occupied until N matrix ops of its block have issued after
    // it: a load written into them sooner would need an `s_wait_alu va_vdst` drain of the matrix pipe
    let raw_hold_n: usize = std::env::var("AMDC_WMMA_HOLD").ok().and_then(|v| v.parse().ok()).unwrap_or(m.reg_hints.wmma_hold as usize);
    let hold_n: usize = match HOLD_RELAX.with(|c| c.get()) {
        0 => raw_hold_n,
        1 => raw_hold_n / 2,
        _ => 0,
    };
    if hold_n > 0 && matches!(policy, Policy::TwoPhase) {
        let is_mm = |op: MOp| op.is_wmma();
        let mm_blocks: Vec<Vec<usize>> = m
            .blocks
            .iter()
            .map(|b| b.insts.iter().enumerate().filter(|(_, i)| is_mm(i.op)).map(|(k, _)| k).collect())
            .collect();
        for (bi, b) in m.blocks.iter().enumerate() {
            let mm = &mm_blocks[bi];
            for (j, &ii) in mm.iter().enumerate() {
                let at = idx_of[bi][ii];
                let end_ii = mm.get(j + hold_n).copied().unwrap_or(b.insts.len().saturating_sub(1));
                let end = idx_of[bi].get(end_ii).copied().unwrap_or(at);
                // When fewer than `hold_n` matrix ops remain in block `bi`, propagate the residual hold across CFG successor blocks (avoids cross-block LIFO reuse right after a barrier split)
                let mut extra: Vec<(usize, usize)> = Vec::new();
                if j + hold_n >= mm.len() {
                    let rem0 = (j + hold_n) - (mm.len() - 1);
                    let mut stack: Vec<(usize, usize)> = succs[bi].iter().map(|&sb| (sb, rem0)).collect();
                    let mut seen = vec![0usize; m.blocks.len()];
                    while let Some((sb, rem)) = stack.pop() {
                        if rem == 0 || sb >= m.blocks.len() || seen[sb] >= rem {
                            continue;
                        }
                        seen[sb] = rem;
                        let Some(&sb_start) = idx_of[sb].first() else {
                            for &nb in &succs[sb] {
                                if nb != bi {
                                    stack.push((nb, rem));
                                }
                            }
                            continue;
                        };
                        let smm = &mm_blocks[sb];
                        if smm.len() >= rem {
                            let e_ii = smm[rem - 1];
                            extra.push((sb_start, idx_of[sb][e_ii]));
                        } else {
                            let sb_end = idx_of[sb].last().copied().unwrap_or(sb_start);
                            extra.push((sb_start, sb_end));
                            let next_rem = rem - smm.len();
                            for &nb in &succs[sb] {
                                if nb != bi {
                                    stack.push((nb, next_rem));
                                }
                            }
                        }
                    }
                }
                for (si, s) in b.insts[ii].srcs.iter().enumerate() {
                    if si == 2 && b.insts[ii].op.is_wmma_acc() {
                        continue; // accumulator (src2 == dst) is already live across the loop
                    }
                    if let Src::Reg(r) = s {
                        let mut t0 = *r;
                        while let Some(&(u, _)) = m.alias.get(&t0) {
                            t0 = u;
                        }
                        if m.vreg_class(t0).is_vector() && !segs[t0 as usize].is_empty() {
                            segs[t0 as usize].push((at, end));
                            if m.vreg_class(t0) == RClass::V1 {
                                for &(ea, eb) in &extra {
                                    segs[t0 as usize].push((ea, eb));
                                }
                            }
                            merge_segs(&mut segs[t0 as usize]);
                        }
                    }
                }
            }
        }
    }
    // (AMDC_WMMA_SRC_HOLD=K, mode 2) a matrix op reads its sources after issue: its source registers stay occupied K positions after the
    // read, so the allocator does not hand them to a value written right after (a load into a register an in-flight WMMA still reads
    // needs an s_wait_alu va_vdst in the relaxed mode)
    if let Some(k) = std::env::var("AMDC_WMMA_SRC_HOLD").ok().and_then(|v| v.parse::<usize>().ok()).filter(|_| matches!(policy, Policy::TwoPhase)) {
        for (bi, b) in m.blocks.iter().enumerate() {
            for (ii, i) in b.insts.iter().enumerate() {
                if !i.op.is_wmma() {
                    continue;
                }
                let at = idx_of[bi][ii];
                let end = (at + k).min(idx_of[bi].last().copied().unwrap_or(at));
                for s in &i.srcs {
                    if let Src::Reg(r) = s {
                        let mut t0 = *r;
                        while let Some(&(u, _)) = m.alias.get(&t0) {
                            t0 = u;
                        }
                        if !segs[t0 as usize].is_empty() {
                            segs[t0 as usize].push((at, end));
                            merge_segs(&mut segs[t0 as usize]);
                        }
                    }
                }
            }
        }
    }
    // `radword`: per tuple DWORD (a tuple's dead dwords hold other values while its live ones stay put)
    let slot_segs: Vec<Vec<(usize, usize)>> = if matches!(policy, Policy::TwoPhase) && m.ra_dword { precise_slot_segments(m, &idx_of, &succs) } else { Vec::new() };
    // --- register plan (MFunction::reg_hints; regplan.rs) ----------------
    let plan = Plan::new(m);
    // --- linear scan -------------------------------------------------
    let mut phys = vec![u32::MAX; n];
    let mut used_v = vec![false; vgpr_count()];
    let mut used_s = vec![false; SGPR_COUNT()];
    for i in 0..V_RESERVED() {
        used_v[i] = true;
    }
    for i in 0..s_reserved() {
        used_s[i] = true;
    }

    // VGPRs: V1 and V2 share one file.
    let mut vregs: Vec<(usize, usize, VReg, RClass)> = Vec::new();
    for (r, c) in m.vregs.iter().enumerate() {
        // A vreg that is never defined or used (for example the original destination of a
        // producer that was retargeted into a fragment) needs no register.
        if c.is_vector() && !m.alias.contains_key(&(r as VReg)) && start[r] != usize::MAX {
            let s = start[r];
            vregs.push((s, end[r], r as VReg, *c));
        }
    }
    vregs.sort_by_key(|x| (x.0, x.1));
    // (debug, `AMDC_RA_PEAK`: the VGPR values live at the point of the highest interval pressure, with their defining op and range)
    if std::env::var("AMDC_RA_PEAK").is_ok() {
        let span = vregs.iter().map(|x| x.1).max().unwrap_or(0) + 1;
        let mut pr = vec![0usize; span + 1];
        for (s, e, _, c) in &vregs {
            for k in *s..=(*e).min(span) {
                pr[k] += c.dwords() as usize;
            }
        }
        let (at, peak) = pr.iter().enumerate().max_by_key(|x| *x.1).map(|(i, v)| (i, *v)).unwrap_or((0, 0));
        let mut defop: HashMap<VReg, String> = HashMap::new();
        for b in &m.blocks {
            for i in &b.insts {
                if let Some(d) = i.dst {
                    defop.entry(m.canon(d)).or_insert_with(|| format!("{:?}", i.op));
                }
            }
        }
        eprintln!("RA-PEAK {}: {peak} VGPR dwords at {at}", m.name);
        let mut live: Vec<_> = vregs.iter().filter(|(s, e, _, _)| *s <= at && at <= *e).collect();
        live.sort_by_key(|x| (std::cmp::Reverse(x.3.dwords()), x.0));
        for (s, e, r, c) in live {
            eprintln!("RA-PEAK   r{r} {c:?} {s}..{e} def {}", defop.get(r).map(|x| x.as_str()).unwrap_or("-"));
        }
    }
    let low_only = low_window_values(m);
    let acc_high = ACC_HIGH.with(|c| c.get());
    let wide_high = (WIDE_HIGH.with(|c| c.get()) || acc_high) && vgpr_count() > 256;
    // the window plan of the retry: wide tuples above v255; with `AMDC_ACCWIN` only the matrix accumulators (D / C of the matrix ops), so a
    // matrix op reads its A / B fragments in the low window and its accumulator in a high one with one MSB setting for all of them
    // opt-in (`AMDC_ACCWIN`): measured neutral on the 256x128 MXFP4 kernel (MI450 node: 4096^3 1614 vs 1619, 8192^3 2097 vs 2136 TFLOPS) despite
    // 14 -> 3 MSB switches per loop; the default stays every tuple of 8+ dwords high
    let acc = if !wide_high {
        std::collections::HashSet::new()
    } else if acc_high {
        // the accumulators that live across blocks (the loop-carried ones: an attention kernel's O tiles); a block-local one (the S tile
        // of a score WMMA) stays with its operands, so the score matrix ops and the softmax VALU keep one window setting
        let mut x = matrix_accumulators(m);
        if std::env::var("AMDC_ACC_HIGH_ALL").is_err() {
            let carried: HashSet<VReg> = live_in.iter().flat_map(|s| s.iter().copied()).collect();
            x.retain(|r| carried.contains(r));
        }
        x
    } else if std::env::var("AMDC_ACCWIN").is_err() {
        m.vregs.iter().enumerate().filter(|(_, c)| c.is_vector() && c.dwords() >= 8).map(|(r, _)| r as VReg).collect()
    } else {
        matrix_accumulators(m)
    };
    let mut active: Vec<(usize, VReg, RClass)> = Vec::new();
    // Highest slot ever handed out, not just the ones still live at the end:
    // the descriptor must cover every register the code touches.
    let mut max_v = 0usize;
    let mut max_pos = 0usize;
    for b in &idx_of {
        if let Some(&last) = b.last() {
            max_pos = max_pos.max(last + 2);
        }
    }
    let mut valu_prefix = vec![0usize; max_pos + 1];
    if crate::target::cur().name == "gfx1250" {
        let mut is_va_pos = vec![0usize; max_pos];
        for (bi, b) in m.blocks.iter().enumerate() {
            for (ii, inst) in b.insts.iter().enumerate() {
                let pos = idx_of[bi][ii];
                let mn = crate::op_attrs::attrs(inst.op).mnemonic;
                if pos < max_pos && mn.starts_with("v_") && !matches!(inst.op, MOp::VNop) {
                    is_va_pos[pos] = 1;
                }
            }
        }
        for p in 0..max_pos {
            valu_prefix[p + 1] = valu_prefix[p] + is_va_pos[p];
        }
    }
    let total_va = valu_prefix[max_pos];
    let va_gap_between = |pe: usize, s_at: usize| -> usize {
        let sc = s_at.min(max_pos);
        let ac = pe.min(max_pos);
        if sc > ac { valu_prefix[sc] - valu_prefix[ac] } else { 0 }
    };
    let va_wrap_gap = |oe: usize, m0: usize| -> usize {
        let oc = oe.min(max_pos);
        let mc = m0.min(max_pos);
        total_va.saturating_sub(valu_prefix[oc]).saturating_add(valu_prefix[mc])
    };
    if matches!(policy, Policy::TwoPhase) {
        // Per physical register: the (start, end) intervals already placed on it. Wide tuples first (widest, then longest),
        // every placement checked for overlap in time, so a single may sit in a register between two phases of a tuple.
        let mut occ: Vec<Vec<(usize, usize)>> = vec![Vec::new(); vgpr_count()];
        for i in 0..V_RESERVED() {
            occ[i].push((0, usize::MAX));
        }
        let seg_len = |r: VReg| -> usize { segs[r as usize].iter().map(|(a, b)| b - a + 1).sum() };
        let mut order: Vec<(usize, usize, VReg, RClass)> = vregs.clone();
        // pinned values first (their registers are fixed: placing them before the free values keeps the pin honourable), then wide tuples
        order.sort_by_key(|x| (plan.pin(x.2).is_none(), std::cmp::Reverse(x.3.dwords()), std::cmp::Reverse(seg_len(x.2)), x.0));
        // gfx1250 (`AMDC_RA_FIRSTFIT` for the old rule): the unpinned single dwords are packed after every tuple by start time, each into the
        // register whose earlier occupancy ends closest before it (best fit), the interval-graph order that leaves the fewest unusable holes
        // around the fixed tuples; first fit by length could leave no register free for a long single although the peak is far below the
        // file (256x256 ks2 persistent: 806 live dwords of 1024)
        let group_of: HashMap<VReg, u8> = m
            .reg_hints
            .windows
            .iter()
            .map(|&(r, g)| {
                let mut t = r;
                while let Some(&(u, _)) = m.alias.get(&t) {
                    t = u;
                }
                (t, g)
            })
            .collect();
        let best_fit = crate::target::cur().name == "gfx1250" && std::env::var("AMDC_RA_FIRSTFIT").is_err();
        let mut singles: Vec<(usize, usize, VReg, RClass)> = Vec::new();
        if best_fit {
            let (rest, s1): (Vec<_>, Vec<_>) = order.into_iter().partition(|x| x.3.dwords() > 1 || plan.pin(x.2).is_some() || low_only.contains(&x.2) || group_of.contains_key(&x.2));
            order = rest;
            singles = s1;
            singles.sort_by_key(|x| (x.0, x.1));
            // the values that must sit below v256 or in a fixed `RegMark::Window` before unconstrained tuples, which would otherwise fill their window
            order.sort_by_key(|x| (plan.pin(x.2).is_none(), !low_only.contains(&x.2), !group_of.contains_key(&x.2), std::cmp::Reverse(x.3.dwords()), std::cmp::Reverse(seg_len(x.2)), x.0));
        }
        // (released exact kernel, AMDC_REL_WINDOWS=1) the author's VGPR window of each value as a placement hint: a value first searches
        // the window its author used, so consecutive instructions keep the author's s_set_vgpr_msb fields
        let rel_mode = std::env::var("AMDC_REL_WINDOWS").ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(0);
        // (the values LDS / global / buffer loads write: their tuple roots; in gfx1250 Mode 2, keeping VALU temporaries off these registers avoids `va_mixed` `s_wait_alu 0xf9f` XDL drains)
        let is_1250_mode2 = crate::target::cur().name == "gfx1250" && m.mode2 && !COLD_OFF.with(|c| c.get()) && !MEM_SEP_OFF.with(|c| c.get());
        let lds_defs: std::collections::HashSet<VReg> = m
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter(|i| {
                let mn = crate::op_attrs::attrs(i.op).mnemonic;
                mn.starts_with("ds_read")
                    || mn.starts_with("ds_load")
                    || (is_1250_mode2 && (mn.starts_with("global_load") || mn.starts_with("buffer_load")))
            })
            .filter_map(|i| i.dst)
            .map(|d| {
                let mut t = d;
                while let Some(&(u, _)) = m.alias.get(&t) {
                    t = u;
                }
                t
            })
            .collect();
        if best_fit && is_1250_mode2 {
            order.sort_by_key(|x| {
                (
                    plan.pin(x.2).is_none(),
                    !low_only.contains(&x.2),
                    !group_of.contains_key(&x.2),
                    std::cmp::Reverse(x.3.dwords()),
                    std::cmp::Reverse(seg_len(x.2)),
                    !lds_defs.contains(&x.2),
                    x.0,
                )
            });
            singles.sort_by_key(|x| (x.1.saturating_sub(x.0) <= 256, x.0, x.1));
        }
        let mut mem_used = vec![false; vgpr_count()];
        // (mode 2: also the author's exact base, tried first)
        let mut base_hint: HashMap<VReg, usize> = HashMap::new();
        let win_hint: HashMap<VReg, usize> = if rel_mode >= 1 {
            let mut votes: HashMap<VReg, HashMap<usize, usize>> = HashMap::new();
            let mut bvotes: HashMap<VReg, HashMap<usize, usize>> = HashMap::new();
            for &(r, base) in &m.reg_hints.released_pins_v {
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
                if base >= off {
                    *votes.entry(t).or_default().entry(((base - off) / 256) as usize).or_default() += 1;
                    *bvotes.entry(t).or_default().entry((base - off) as usize).or_default() += 1;
                }
            }
            if rel_mode >= 2 {
                base_hint = bvotes.into_iter().map(|(t, v)| (t, v.into_iter().max_by_key(|x| x.1).map(|x| x.0).unwrap_or(0))).collect();
            }
            votes.into_iter().map(|(t, v)| (t, v.into_iter().max_by_key(|x| x.1).map(|x| x.0).unwrap_or(0))).collect()
        } else {
            HashMap::new()
        };
        for (s, e, r, c) in order {
            let my: Vec<(usize, usize)> = if segs[r as usize].is_empty() { vec![(s, e)] } else { segs[r as usize].clone() };
            let width = c.dwords() as usize;
            // the segments each dword of the tuple occupies (`radword`), else the tuple's union on every dword
            let my_dw: Vec<Vec<(usize, usize)>> = (0..width)
                .map(|k| match slot_segs.get(r as usize * 16 + k) {
                    Some(sg) if m.ra_dword && !segs[r as usize].is_empty() => sg.clone(),
                    _ => my.clone(),
                })
                .collect();
            let lo = if width == 1 { V_RESERVED() } else { width };
            let forbid = plan.forbidden(r, s, e, &start, &end, &phys, m);
            let mut found = None;
            // a register group (`RegMark::Window`, HARD): only inside its window (with Mode-2 / LRU cold rotation on gfx1250)
            if let Some(&g) = group_of.get(&r) {
                let (a0, a1) = ((256 * g as usize).max(lo), (256 * g as usize + 256).min(vgpr_count()));
                let is_1250_cold = crate::target::cur().name == "gfx1250" && !COLD_OFF.with(|c| c.get()) && (m.ra_lru || m.mode2) && plan.pin(r).is_none();
                let is_mem = is_1250_mode2 && lds_defs.contains(&r);
                let mut best_warm: Option<((u8, usize), usize)> = None;
                let mut i = a0.div_ceil(width) * width;
                while i + width <= a1 {
                    if (0..width).all(|k| !forbid[i + k] && occ[i + k].iter().all(|(os, oe)| my_dw[k].iter().all(|(ms, me)| *oe < *ms || *me < *os))) {
                        if !is_1250_cold {
                            found = Some(i);
                            break;
                        }
                        let mut min_gap = usize::MAX;
                        let mut min_va_gap = usize::MAX;
                        for k in 0..width {
                            let m0 = my_dw[k].first().map_or(s, |x| x.0);
                            if let Some(pe) = occ[i + k].iter().filter(|&&(_, oe)| oe < m0).map(|&(_, oe)| oe).max() {
                                min_gap = min_gap.min(m0 - pe);
                                min_va_gap = min_va_gap.min(va_gap_between(pe, m0));
                            }
                            for &(_, oe) in &occ[i + k] {
                                if oe > m0 {
                                    min_va_gap = min_va_gap.min(va_wrap_gap(oe, m0));
                                }
                            }
                        }
                        let in_rot_cap = i + width <= a1.saturating_sub(16);
                        let all_mem = (0..width).all(|k| mem_used[i + k]);
                        let any_mem = (0..width).any(|k| mem_used[i + k]);
                        if is_mem {
                            let va_cold = min_va_gap >= 36;
                            if in_rot_cap && va_cold && all_mem {
                                found = Some(i);
                                break;
                            }
                            let tier = if !in_rot_cap {
                                0u8
                            } else if va_cold && all_mem {
                                4u8
                            } else if va_cold && !any_mem {
                                3u8
                            } else if va_cold {
                                2u8
                            } else {
                                1u8
                            };
                            let score = (tier, if va_cold { usize::MAX - i } else { min_va_gap });
                            if best_warm.map_or(true, |(bs, _)| score > bs) {
                                best_warm = Some((score, i));
                            }
                        } else {
                            let no_mem_clash = !any_mem;
                            if no_mem_clash && in_rot_cap && min_gap >= 8 {
                                found = Some(i);
                                break;
                            }
                            let tier = if !in_rot_cap {
                                0u8
                            } else if no_mem_clash {
                                2u8
                            } else {
                                1u8
                            };
                            let score = (tier, min_gap.min(64));
                            if best_warm.map_or(true, |(bs, _)| score > bs) {
                                best_warm = Some((score, i));
                            }
                        }
                    }
                    i += width;
                }
                if found.is_none() {
                    found = best_warm.map(|(_, slot)| slot);
                }
                if found.is_none() {
                    return Err(format!("register group: r{r} ({c:?}, live {s}..{e}) does not fit in group {g} (v{}..v{})", 256 * g as usize, 256 * g as usize + 255));
                }
            }
            // the author's register, then the author's window first (hints), within the file limits
            if let Some(&b) = base_hint.get(&r) {
                let topb = if low_only.contains(&r) { 256 } else { vgpr_count() };
                if b >= lo && b + width <= topb && b % width.min(2).max(1) == 0 && plan.pin(r).is_none() && (0..width).all(|k| !forbid[b + k] && occ[b + k].iter().all(|(os, oe)| my_dw[k].iter().all(|(ms, me)| *oe < *ms || *me < *os))) {
                    found = Some(b);
                }
            }
            let tp_lru = crate::env_flags::get(|f| f.tp_lru, || std::env::var("AMDC_TP_LRU").map_or(false, |v| v == "1")) && lds_defs.contains(&r);
            let is_1250_cold_hint = crate::target::cur().name == "gfx1250" && (m.ra_lru || m.mode2) && !COLD_OFF.with(|c| c.get()) && plan.pin(r).is_none();
            let is_mem_hint = is_1250_mode2 && lds_defs.contains(&r);
            if let (None, Some(&w), false) = (found, win_hint.get(&r), tp_lru) {
                let (a0, a1) = ((256 * w).max(lo), (256 * w + 256).min(if low_only.contains(&r) { 256 } else { vgpr_count() }));
                let rot_top = {
                    let waves_wg = (m.workgroup_size as usize).div_ceil(32).max(1);
                    let wgs_lds = if m.lds_bytes > 0 { (320 * 1024 / m.lds_bytes as usize).max(1) } else { 64 };
                    let occ_lds = (wgs_lds * waves_wg).div_ceil(4).max(1);
                    ((1024 / occ_lds) / 16 * 16).min(a1)
                };
                let mut best_hint: Option<((u8, usize), usize)> = None;
                let mut i = a0.div_ceil(width) * width;
                while i + width <= a1 {
                    if plan.pin(r).is_none() && (0..width).all(|k| !forbid[i + k] && occ[i + k].iter().all(|(os, oe)| my_dw[k].iter().all(|(ms, me)| *oe < *ms || *me < *os))) {
                        if !is_1250_cold_hint {
                            found = Some(i);
                            break;
                        }
                        let min_gap = (0..width)
                            .filter_map(|k| {
                                let m0 = my_dw[k].first().map_or(s, |x| x.0);
                                occ[i + k].iter().filter(|&&(_, oe)| oe < m0).map(|&(_, oe)| m0 - oe).min()
                            })
                            .min()
                            .unwrap_or(usize::MAX);
                        let in_cap = i + width <= rot_top;
                        let no_mem_clash = is_mem_hint || (0..width).all(|k| !mem_used[i + k]);
                        let min_req = if is_mem_hint { 256 } else { 96 };
                        if in_cap && no_mem_clash && min_gap >= min_req {
                            found = Some(i);
                            break;
                        }
                        let tier = if !in_cap {
                            0u8
                        } else if no_mem_clash {
                            2u8
                        } else {
                            1u8
                        };
                        let score = (tier, min_gap.min(512));
                        if best_hint.map_or(true, |(bs, _)| score > bs) {
                            best_hint = Some((score, i));
                        }
                    }
                    i += width;
                }
                if found.is_none() {
                    if let Some(((tier, gap), slot)) = best_hint {
                        if tier >= 2 && gap >= 64 {
                            found = Some(slot);
                        }
                    }
                }
            }
            // (AMDC_TP_LRU=1, mode 2) no hint taken: among the fitting slots of the file (the author's window first when hinted), the one whose
            // previous occupant ended LONGEST before this value starts - a load destination then does not land on registers an in-flight
            // matrix op still reads (the mode-2 WAR waits)
            if found.is_none() && tp_lru && plan.pin(r).is_none() {
                let topl = if low_only.contains(&r) { 256.min(vgpr_count()) } else { vgpr_count() };
                let ranges: Vec<(usize, usize)> = match win_hint.get(&r) {
                    Some(&w) => vec![((256 * w).max(lo), (256 * w + 256).min(topl)), (lo, topl)],
                    None => vec![(lo, topl)],
                };
                for (a0, a1) in ranges {
                    let mut best: Option<(usize, usize)> = None;
                    let mut i = a0.div_ceil(width) * width;
                    while i + width <= a1 {
                        if (0..width).all(|k| !forbid[i + k] && occ[i + k].iter().all(|(os, oe)| my_dw[k].iter().all(|(ms, me)| *oe < *ms || *me < *os))) {
                            // the latest end of an earlier occupant on these dwords (0 = never used)
                            let last = (0..width).map(|k| occ[i + k].iter().filter(|(_, oe)| *oe < s).map(|(_, oe)| *oe + 1).max().unwrap_or(0)).max().unwrap_or(0);
                            let gap = s.saturating_sub(last);
                            if best.map_or(true, |(_, g)| gap > g) {
                                best = Some((i, gap));
                            }
                        }
                        i += width;
                    }
                    if let Some((i, _)) = best {
                        found = Some(i);
                        break;
                    }
                }
            }
            // gfx1250: v0..v255-only values search below 256; under the retry, wide tuples search above v255 first
            let top = if low_only.contains(&r) { 256.min(vgpr_count()) } else { vgpr_count() };
            let high = wide_high && acc.contains(&r) && !low_only.contains(&r);
            let is_1250_cold = crate::target::cur().name == "gfx1250" && (m.ra_lru || m.mode2) && !COLD_OFF.with(|c| c.get()) && plan.pin(r).is_none();
            let cap_1250 = if is_1250_cold {
                let waves_wg = (m.workgroup_size as usize).div_ceil(32).max(1);
                let wgs_lds = if m.lds_bytes > 0 { (320 * 1024 / m.lds_bytes as usize).max(1) } else { 64 };
                let occ_lds = (wgs_lds * waves_wg).div_ceil(4).max(1);
                ((1024 / occ_lds) / 16 * 16).min(top)
            } else {
                top
            };
            let is_mem = is_1250_mode2 && lds_defs.contains(&r);
            let mut fallback: Option<usize> = None;
            let mut warm_fb: Option<((u8, usize), usize)> = None;
            let mut i = if high { 256 } else { lo };
            let mut wrapped = !high;
            while found.is_none() {
                if i + width > top {
                    if wrapped {
                        break;
                    }
                    wrapped = true;
                    i = lo;
                    continue;
                }
                let pin_ok = plan.pin(r).map_or(true, |b| b as usize == i);
                // tuple alignment: the allocator's own rule is width alignment; an explicit pin needs only the ISA's even alignment (gfx90a+:
                // 64-bit aligned VGPR tuples; the vendor FMHA keeps its S tiles at v[52:67])
                let aligned = i % width == 0 || (plan.pin(r).is_some() && i % 2 == 0);
                if pin_ok && aligned && (0..width).all(|k| !forbid[i + k] && occ[i + k].iter().all(|(os, oe)| my_dw[k].iter().all(|(ms, me)| *oe < *ms || *me < *os))) {
                    if !is_1250_cold {
                        found = Some(i);
                        break;
                    }
                    if fallback.is_none() {
                        fallback = Some(i);
                    }
                    let rot_limit = if VGPR_CAP.with(|c| c.get()).is_some() { cap_1250 } else { cap_1250.saturating_sub(16) };
                    if i + width <= rot_limit {
                        let mut min_gap = usize::MAX;
                        let mut min_va_gap = usize::MAX;
                        for k in 0..width {
                            let m0 = my_dw[k].first().map_or(s, |x| x.0);
                            if let Some(pe) = occ[i + k].iter().filter(|&&(_, oe)| oe < m0).map(|&(_, oe)| oe).max() {
                                min_gap = min_gap.min(m0 - pe);
                                min_va_gap = min_va_gap.min(va_gap_between(pe, m0));
                            }
                            for &(_, oe) in &occ[i + k] {
                                if oe > m0 {
                                    min_va_gap = min_va_gap.min(va_wrap_gap(oe, m0));
                                }
                            }
                        }
                        let all_mem = (0..width).all(|k| mem_used[i + k]);
                        let any_mem = (0..width).any(|k| mem_used[i + k]);
                        if is_mem {
                            let va_cold = min_va_gap >= 36;
                            if va_cold && all_mem {
                                found = Some(i);
                                break;
                            }
                            let tier = if va_cold && all_mem {
                                4u8
                            } else if va_cold && !any_mem {
                                3u8
                            } else if va_cold {
                                2u8
                            } else {
                                1u8
                            };
                            let score = (tier, if va_cold { usize::MAX - i } else { min_va_gap });
                            if warm_fb.map_or(true, |(bs, _)| score > bs) {
                                warm_fb = Some((score, i));
                            }
                        } else {
                            let no_mem_clash = !any_mem;
                            if no_mem_clash && min_gap >= 8 {
                                found = Some(i);
                                break;
                            }
                            let tier = if no_mem_clash { 2u8 } else { 1u8 };
                            let score = (tier, min_gap.min(64));
                            if warm_fb.map_or(true, |(bs, _)| score > bs) {
                                warm_fb = Some((score, i));
                            }
                        }
                    }
                }
                i += 1;
            }
            if found.is_none() {
                found = warm_fb.map(|(_, s)| s).or(fallback);
            }
            if found.is_none() {
                if let Some(b) = plan.pin(r) {
                    let bi = b as usize;
                    let why = if (bi..bi + width).any(|k| forbid[k]) {
                        let others: Vec<String> = plan
                            .pins
                            .iter()
                            .filter(|(&p, &pb)| p != r && start[p as usize] != usize::MAX && start[p as usize] <= e && s <= end[p as usize] && (pb as usize) < bi + width && bi < pb as usize + m.vreg_class(p).dwords() as usize)
                            .map(|(&p, &pb)| format!("{} at v{pb} [{}..{}]", plan.name(p), start[p as usize], end[p as usize]))
                            .collect();
                        format!("forbidden by overlapping pins: {}", others.join(", "))
                    } else {
                        format!("occupied: {:?}", (bi..bi + width).map(|k| occ[k].iter().filter(|(os, oe)| my.iter().any(|(ms, me)| !(*oe < *ms || *me < *os))).count()).collect::<Vec<_>>())
                    };
                    return Err(format!("register plan: pin of {} [{s}..{e}] at v{b} cannot be honoured ({why})", plan.name(r)));
                }
            }
            let slot = found.ok_or_else(|| {
                // numeric lower bound: the largest number of dwords live at one position
                let mut ev: Vec<(usize, i64)> = Vec::new();
                for (_, _, r2, c2) in &vregs {
                    // dword-level live segments of the value (not the [first, last] hull)
                    let sg = &segs[*r2 as usize];
                    if sg.is_empty() {
                        continue;
                    }
                    for (a, b) in sg {
                        ev.push((*a, c2.dwords() as i64));
                        ev.push((b.saturating_add(1), -(c2.dwords() as i64)));
                    }
                }
                ev.sort();
                let (mut cur, mut peak, mut at) = (V_RESERVED() as i64, 0i64, 0usize);
                for (p, d) in ev {
                    cur += d;
                    if cur > peak {
                        peak = cur;
                        at = p;
                    }
                }
                format!("out of VGPRs allocating r{r} ({c:?}, live {s}..{e}) in the two-phase packing; peak live dwords {peak} at position {at} (limit {})", vgpr_count())
            })?;
            let is_mem_r = is_1250_mode2 && lds_defs.contains(&r);
            for k in 0..width {
                occ[slot + k].extend(my_dw[k].iter().copied());
                if is_mem_r {
                    mem_used[slot + k] = true;
                }
            }
            phys[r as usize] = slot as u32;
            max_v = max_v.max(slot + width);
        }
        let cap_singles = {
            let waves_wg = (m.workgroup_size as usize).div_ceil(32).max(1);
            let wgs_lds = if m.lds_bytes > 0 { (320 * 1024 / m.lds_bytes as usize).max(1) } else { 64 };
            let occ_lds = (wgs_lds * waves_wg).div_ceil(4).max(1);
            ((1024 / occ_lds) / 16 * 16).min(vgpr_count())
        };
        for (s, e, r, _c) in singles {
            let my: Vec<(usize, usize)> = match slot_segs.get(r as usize * 16) {
                Some(sg) if m.ra_dword && !segs[r as usize].is_empty() => sg.clone(),
                _ if segs[r as usize].is_empty() => vec![(s, e)],
                _ => segs[r as usize].clone(),
            };
            let forbid = plan.forbidden(r, s, e, &start, &end, &phys, m);
            let (s_lo, s_hi) = match group_of.get(&r) {
                Some(&g) => ((256 * g as usize).max(V_RESERVED()), (256 * g as usize + 256).min(vgpr_count())),
                None => (V_RESERVED(), if low_only.contains(&r) { 256.min(vgpr_count()) } else { vgpr_count() }),
            };
            let is_1250_m2 = crate::target::cur().name == "gfx1250" && (m.ra_lru || m.mode2) && !COLD_OFF.with(|c| c.get()) && plan.pin(r).is_none();
            let is_mem_s = is_1250_mode2 && lds_defs.contains(&r);
            let mut best: Option<(usize, usize)> = None; // (slack, register)
            for i in s_lo..s_hi {
                if forbid[i] || !occ[i].iter().all(|(os, oe)| my.iter().all(|(ms, me)| *oe < *ms || *me < *os)) {
                    continue;
                }
                let prev = occ[i].iter().filter(|(_, oe)| *oe < s).map(|(_, oe)| *oe).max();
                let slack = if is_mem_s {
                    let over_cap = if i >= cap_singles.saturating_sub(16) { usize::MAX / 2 } else { 0 };
                    match prev {
                        Some(pe) => {
                            let va_gap = va_gap_between(pe, s);
                            if va_gap >= 32 && mem_used[i] {
                                over_cap + i
                            } else if va_gap >= 32 {
                                over_cap + 50_000 + i
                            } else {
                                over_cap + 10_000_000 + (32 - va_gap) * 1024 + i
                            }
                        }
                        None => over_cap + 50_000 + i,
                    }
                } else {
                    let mem_pen = if is_1250_mode2 && mem_used[i] { usize::MAX / 4 } else { 0 };
                    let over_cap = if is_1250_mode2 && i >= cap_singles { usize::MAX / 4 } else { 0 };
                    let base = match prev {
                        Some(pe) => {
                            let gap = s - pe;
                            if is_1250_m2 && gap < 6 { 1_000_000 + (6 - gap) } else { gap }
                        }
                        None => {
                            if is_1250_mode2 && i < cap_singles {
                                2_000_000 + i
                            } else {
                                usize::MAX / 2 + i
                            }
                        }
                    };
                    base.saturating_add(mem_pen).saturating_add(over_cap)
                };
                if best.map_or(true, |(bs, _)| slack < bs) {
                    best = Some((slack, i));
                }
            }
            let Some((_, slot)) = best else {
                return Err(format!("out of VGPRs allocating r{r} (V1, live {s}..{e}) in the two-phase packing (best fit)"));
            };
            occ[slot].extend(my.iter().copied());
            if is_mem_s {
                mem_used[slot] = true;
            }
            phys[r as usize] = slot as u32;
            max_v = max_v.max(slot + 1);
        }
        for (i, o) in occ.iter().enumerate() {
            if !o.is_empty() {
                used_v[i] = true;
            }
        }
        vregs = Vec::new();
    }
    // `ralru` / AMDC_RA_LRU (mode 2): a load destination takes the free register range freed LONGEST ago instead of the lowest one, so a
    // load rarely overwrites a register a matrix op issued just before still reads (each such write-after-read is a `s_wait_alu` that drains
    // the matrix queue in mode 2). Per VGPR: the interval end at which it was last freed (0: never used).
    let lru = (m.ra_lru || (crate::target::cur().name == "gfx1250" && m.mode2) || std::env::var("AMDC_RA_LRU").is_ok())
        && std::env::var("AMDC_NO_RA_LRU").is_err()
        && !LRU_OFF.with(|c| c.get());
    // the registers the rotation may use: no more than keeps the kernel's occupancy - the waves per SIMD its LDS allows (320 KiB per CU on
    // gfx1250) and those of the plain allocation, whichever is fewer - so the hint never costs a resident wave
    let lru_cap = if lru {
        let base = LRU_OFF.with(|c| c.set(true));
        let _ = base;
        let plain = allocate_policy_once(m, policy);
        LRU_OFF.with(|c| c.set(false));
        match plain {
            Ok(pa) => {
                let waves_wg = (m.workgroup_size as usize).div_ceil(32).max(1);
                let occ = if crate::target::cur().name == "gfx1250" {
                    let wgs = wgs_per_wgp_1250(m.workgroup_size, m.lds_bytes, pa.max_v).max(1);
                    (wgs * waves_wg).div_ceil(4).max(1)
                } else {
                    let wgs_lds = if m.lds_bytes > 0 { (320 * 1024 / m.lds_bytes as usize).max(1) } else { 64 };
                    let occ_lds = (wgs_lds * waves_wg).div_ceil(4).max(1);
                    let occ_vgpr = (1024 / (pa.max_v as usize).max(1)).max(1);
                    occ_lds.min(occ_vgpr).max(1)
                };
                let gran = if crate::target::cur().name == "gfx1250" { 16 } else { 8 };
                let raw_cap = ((1024 / occ) / gran * gran).max(pa.max_v as usize).min(used_v.len());
                if pa.max_v <= 256 { raw_cap.min(256) } else { raw_cap }
            }
            Err(_) => used_v.len(),
        }
    } else {
        used_v.len()
    };
    let load_defs: HashSet<VReg> = if lru {
        m.blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter(|i| {
                let e = crate::sched::effects::effects(m, i);
                e.mem.is_some() && !e.writes.is_empty()
            })
            .filter_map(|i| i.dst.map(|d| m.canon(d)))
            .collect()
    } else {
        HashSet::new()
    };
    let mut freed_at: Vec<usize> = vec![0; used_v.len()];
    let mut mem_used_scan: Vec<bool> = vec![false; used_v.len()];
    for (s, e, r, c) in vregs {
        active.retain(|(ae, ar, ac)| {
            if *ae < s {
                if ac.is_vector() && phys[*ar as usize] != u32::MAX {
                    let p0 = phys[*ar as usize] as usize;
                    for k in p0..(p0 + ac.dwords() as usize).min(freed_at.len()) {
                        freed_at[k] = *ae;
                    }
                }
                free_phys(&mut used_v, &mut used_s, phys[*ar as usize], *ac);
                false
            } else {
                true
            }
        });
        let is_1250 = crate::target::cur().name == "gfx1250";
        let lru_pick = |used: &[bool], c: RClass, base: usize| -> Option<usize> {
            let width = c.dwords() as usize;
            let lo = if width == 1 { V_RESERVED() } else { width };
            let mut best: Option<(usize, (bool, bool, usize, usize))> = None;
            let mut i = lo.max(base) - base;
            while i + width <= used.len() {
                if (i + base) % width == 0 && (0..width).all(|k| !used[i + k]) {
                    let age = (0..width).map(|k| freed_at[base + i + k]).max().unwrap_or(0);
                    // On gfx1250, `VA_VDST` holds at most 31 VALU instructions: once >= 32 VALU ops have issued since `age`
                    // (or `age == 0`), all XDL/VALU hazards on this slot are guaranteed retired. Prefer reusing existing
                    // load-pool registers first so load destinations stay disjoint from VALU temporaries.
                    let key = if is_1250 {
                        let s_clamped = s.min(max_pos);
                        let a_clamped = age.min(max_pos);
                        let va_gap = if s_clamped > a_clamped { valu_prefix[s_clamped] - valu_prefix[a_clamped] } else { 0 };
                        let cold = age == 0 || va_gap >= 32;
                        let reuses_mem = (0..width).all(|k| mem_used_scan[base + i + k]);
                        let win = (base + i) >> 8;
                        (!cold, if cold { !reuses_mem } else { false }, if cold { win } else { 0 }, age)
                    } else {
                        (false, false, 0, age)
                    };
                    if best.map_or(true, |(_, bk)| key < bk) {
                        best = Some((i + base, key));
                    }
                }
                i += 1;
            }
            best.map(|b| b.0)
        };
        let valu_pick_1250 = |used: &[bool], c: RClass| -> Option<usize> {
            let width = c.dwords() as usize;
            let lo = if width == 1 { V_RESERVED() } else { width };
            let step = if width == 1 { 1 } else { width };
            let mut best: Option<(usize, (bool, bool, usize))> = None;
            let mut i = lo.div_ceil(step) * step;
            while i + width <= used.len() {
                if (0..width).all(|k| !used[i + k]) {
                    let touches_mem = (0..width).any(|k| mem_used_scan[i + k]);
                    let age = (0..width).map(|k| freed_at[i + k]).max().unwrap_or(0);
                    let hot_v1 = c == RClass::V1 && (age == 0 || s.saturating_sub(age) < 6);
                    let key = (touches_mem, hot_v1, i);
                    if best.map_or(true, |(_, bk)| key < bk) {
                        best = Some((i, key));
                        if !touches_mem && !hot_v1 {
                            break;
                        }
                    }
                }
                i += step;
            }
            best.map(|b| b.0)
        };
        let plan_unpinned = is_1250 && plan.active && !plan.pins.contains_key(&r) && !plan.share.contains_key(&r);
        let plan_mask: Option<Vec<bool>> = if lru && plan_unpinned && !low_only.contains(&r) {
            let forbid = plan.forbidden(r, s, e, &start, &end, &phys, m);
            Some(used_v.iter().zip(&forbid).map(|(a, b)| *a || *b).collect())
        } else {
            None
        };
        let is_load_r = lru && load_defs.contains(&r);
        let slot = if is_load_r && !low_only.contains(&r) && (!plan.active || plan_mask.is_some()) && !(wide_high && acc.contains(&r)) {
            let uv: &[bool] = plan_mask.as_deref().unwrap_or(&used_v);
            lru_pick(&uv[..lru_cap.min(uv.len())], c, 0).or_else(|| find_slot(uv, c, singles_from_top))
        } else if low_only.contains(&r) {
            find_slot(&used_v[..256.min(used_v.len())], c, false)
        } else if wide_high && acc.contains(&r) {
            find_slot(&used_v[256..], c, false).map(|x| x + 256).or_else(|| find_slot(&used_v, c, singles_from_top))
        } else if is_1250 && lru && !low_only.contains(&r) && (!plan.active || plan_mask.is_some()) {
            let uv: &[bool] = plan_mask.as_deref().unwrap_or(&used_v);
            valu_pick_1250(&uv[..lru_cap.min(uv.len())], c).or_else(|| find_slot(uv, c, singles_from_top))
        } else if plan.active {
            plan.slot(r, c, s, e, &used_v, &start, &end, &phys, m, singles_from_top)?
        } else {
            find_slot(&used_v, c, singles_from_top)
        };
        let slot = slot.ok_or_else(|| {
            let mut dwords = 0usize;
            let mut by_class = [0usize; 5];
            for (_, ar, ac) in &active {
                dwords += ac.dwords() as usize;
                match ac {
                    RClass::V1 => by_class[0] += 1,
                    RClass::V2 => by_class[1] += 1,
                    RClass::V4 => by_class[2] += 1,
                    RClass::V8 => by_class[3] += 1,
                    RClass::V16 => by_class[4] += 1,
                    _ => {}
                }
                let _ = ar;
            }
            let map: String = used_v.iter().map(|u| if *u { '#' } else { '.' }).collect();
            let wide: Vec<String> = active
                .iter()
                .filter(|(_, _, ac)| ac.dwords() >= 8)
                .map(|(ae, ar, ac)| {
                    let first_block = (0..m.blocks.len()).find(|bi| live_in[*bi].contains(ar));
                    format!("r{ar}:{ac:?}@{}..{ae} livein_first_block={first_block:?}", start[*ar as usize])
                })
                .collect();
            format!(
                "out of VGPRs allocating r{r} ({c:?}, live {}..{}); wide {wide:?}; map {map}; {} live vregs holding {} dwords \
                 (V1 {} V2 {} V4 {} V8 {} V16 {})",
                s,
                e,
                active.len(),
                dwords,
                by_class[0],
                by_class[1],
                by_class[2],
                by_class[3],
                by_class[4]
            )
        })?;
        phys[r as usize] = slot as u32;
        if is_1250 && is_load_r {
            for k in slot..(slot + c.dwords() as usize).min(mem_used_scan.len()) {
                mem_used_scan[k] = true;
            }
        }
        mark_used(&mut used_v, slot, c);
        max_v = max_v.max(slot + c.dwords() as usize);
        active.push((e, r, c));
    }

    // SGPRs.
    let mut sregs: Vec<(usize, usize, VReg, RClass)> = Vec::new();
    // gfx1250: a view (alias) takes its register from its tuple and a never-live vreg needs none, as in the VGPR scan; on gfx950 they
    // keep their historical slots (the golden allocation depends on them)
    let skip_views = crate::target::cur().name == "gfx1250";
    for (r, c) in m.vregs.iter().enumerate() {
        if c.is_scalar() {
            if skip_views && (m.alias.contains_key(&(r as VReg)) || start[r] == usize::MAX) {
                continue;
            }
            let s = if start[r] == usize::MAX { 0 } else { start[r] };
            sregs.push((s, end[r], r as VReg, *c));
        }
    }
    sregs.sort_by_key(|x| (x.0, x.1));
    let mut sactive: Vec<(usize, VReg, RClass)> = Vec::new();
    let mut max_s = 0usize;
    let mut s_err: Option<String> = None;
    // an exact kernel released to the allocator reads launch-time SGPRs (the workgroup ids after the preloaded kernarg words) where its
    // author did, possibly late: every physical SGPR an `SReadPhys` reads stays out of the allocator's hands
    let s_floor = if role_split_enabled(m) || m.exact {
        let hi = m.blocks.iter().flat_map(|b| b.insts.iter()).filter(|i| i.op == MOp::SReadPhys).map(|i| i.imm as usize + 1).max().unwrap_or(0);
        hi.max(s_reserved())
    } else {
        s_reserved()
    };
    if std::env::var("AMDC_ROLE_DEBUG").is_ok() { eprintln!("sgpr: reserved {} floor {}", s_reserved(), s_floor); }
    for k in s_reserved()..s_floor.min(used_s.len()) {
        used_s[k] = true;
    }
    for &(s, e, r, c) in &sregs {
        sactive.retain(|(ae, ar, ac)| {
            if *ae < s {
                free_phys(&mut used_v, &mut used_s, phys[*ar as usize], *ac);
                false
            } else {
                true
            }
        });
        let Some(slot) = find_slot(&used_s, c, false) else {
            s_err = Some(format!("out of SGPRs allocating r{r} ({c:?}, live {}..{})", s, e));
            break;
        };
        phys[r as usize] = slot as u32;
        mark_used(&mut used_s, slot, c);
        max_s = max_s.max(slot + c.dwords() as usize);
        sactive.push((e, r, c));
    }
    if let Some(err) = s_err {
        // role-split kernels (the replica released to the allocator): the hull of an SGPR value spans the code of every wave role; pack by
        // the precise (role-split) live segments instead, first fit, the wide tuples first
        if !(role_split_enabled(m) || m.exact) {
            return Err(err);
        }
        if std::env::var("AMDC_ROLE_DEBUG").is_ok() { eprintln!("sgpr: segment fallback after: {err}"); }
        let ssegs: Vec<Vec<(usize, usize)>> = if std::env::var("AMDC_SGPR_PLAIN").is_ok() { let per = precise_slot_segments_on(m, &idx_of, &succs, None); let mut out: Vec<Vec<(usize, usize)>> = vec![Vec::new(); m.vregs.len()]; for (s, sg) in per.into_iter().enumerate() { if s / 16 < out.len() { out[s / 16].extend(sg); } } for sg in out.iter_mut() { merge_segs(sg); } out } else if segs.iter().any(|x| !x.is_empty()) { segs.clone() } else { precise_segments(m, &idx_of, &succs) };
        let mut order: Vec<(usize, usize, VReg, RClass)> = sregs.clone();
        order.sort_by_key(|x| (std::cmp::Reverse(x.3.dwords()), x.0, x.1));
        let mut occ: Vec<Vec<(usize, usize)>> = vec![Vec::new(); SGPR_COUNT()];
        // the launch SGPRs above the reserved ones hold their launch values until the last `SReadPhys` that copies them
        for (bi, b) in m.blocks.iter().enumerate() {
            for (ii, i) in b.insts.iter().enumerate() {
                if i.op == MOp::SReadPhys && (i.imm as usize) >= s_reserved() && (i.imm as usize) < SGPR_COUNT() {
                    let at = idx_of[bi][ii];
                    let o = &mut occ[i.imm as usize];
                    match o.first_mut() {
                        Some(x) => x.1 = x.1.max(at),
                        None => o.push((0, at)),
                    }
                }
            }
        }
        let overl = |a: &[(usize, usize)], b: &[(usize, usize)]| a.iter().any(|(x0, x1)| b.iter().any(|(y0, y1)| x0 <= y1 && y0 <= x1));
        max_s = 0;
        for (s, e, r, c) in order {
            let w = c.dwords() as usize;
            let my: Vec<(usize, usize)> = if ssegs[r as usize].is_empty() { vec![(s, e)] } else { ssegs[r as usize].clone() };
            let mut i = s_reserved();
            let slot = loop {
                if i + w > SGPR_COUNT() {
                    return Err(format!("{err}; and the segment packing: out of SGPRs allocating r{r} ({c:?})"));
                }
                if i % w == 0 && (0..w).all(|k| !overl(&occ[i + k], &my)) {
                    break i;
                }
                i += 1;
            };
            for k in 0..w {
                occ[slot + k].extend(my.iter().copied());
            }
            phys[r as usize] = slot as u32;
            max_s = max_s.max(slot + w);
        }
    }

    // AGPRs: a separate register file (one unified 512-register budget with the arch VGPRs). Explicit pins first, then first fit
    // over per-register occupancy intervals (hulls, like the scan above).
    let mut max_a = 0usize;
    {
        let mut avs: Vec<(usize, usize, VReg, RClass)> = Vec::new();
        for (r, c) in m.vregs.iter().enumerate() {
            if c.is_agpr() && !m.alias.contains_key(&(r as VReg)) && start[r] != usize::MAX {
                avs.push((start[r], end[r], r as VReg, *c));
            }
        }
        avs.sort_by_key(|x| (x.0, x.1));
        let mut occ: Vec<Vec<(usize, usize)>> = vec![Vec::new(); AGPR_COUNT()];
        let fits = |occ: &Vec<Vec<(usize, usize)>>, i: usize, w: usize, s: usize, e: usize| -> bool {
            i + w <= AGPR_COUNT() && (0..w).all(|k| occ[i + k].iter().all(|(os, oe)| *oe < s || e < *os))
        };
        for &(s, e, r, c) in avs.iter().filter(|x| m.agpr_pin.contains_key(&x.2)) {
            let w = c.dwords() as usize;
            let base = m.agpr_pin[&r] as usize;
            if base % w != 0 {
                return Err(format!("AGPR pin of r{r} ({c:?}) at a{base} is not aligned to its width {w}"));
            }
            if !fits(&occ, base, w, s, e) {
                return Err(format!("AGPR pin of r{r} ({c:?}) at a{base}..a{} overlaps another value live at the same time (or leaves the file)", base + w - 1));
            }
            for k in 0..w {
                occ[base + k].push((s, e));
            }
            phys[r as usize] = AGPR_TAG + base as u32;
            max_a = max_a.max(base + w);
        }
        for &(s, e, r, c) in avs.iter().filter(|x| !m.agpr_pin.contains_key(&x.2)) {
            let w = c.dwords() as usize;
            let mut i = 0usize;
            let slot = loop {
                if i + w > AGPR_COUNT() {
                    return Err(format!("out of AGPRs allocating r{r} ({c:?}, live {s}..{e})"));
                }
                if i % w == 0 && fits(&occ, i, w, s, e) {
                    break i;
                }
                i += 1;
            };
            for k in 0..w {
                occ[slot + k].push((s, e));
            }
            phys[r as usize] = AGPR_TAG + slot as u32;
            max_a = max_a.max(slot + w);
        }
    }
    {
        // unified budget: accum_offset (arch VGPRs rounded to 4) + AGPRs <= 512; arch VGPRs alone <= 256
        let arch = (max_v + 3) / 4 * 4;
        if max_a > 0 && arch + max_a > UNIFIED_FILE() as usize {
            return Err(format!("out of AGPRs: {arch} arch VGPRs + {max_a} AGPRs exceed the unified {unified_file_v}-register file", unified_file_v = UNIFIED_FILE()));
        }
    }
    // Sub-register views live inside their tuple.
    for (a, (t, off)) in &m.alias {
        // (a tuple that was never allocated - e.g. a load coalesced into a loop variable - leaves its views unallocated too)
        if phys[*t as usize] != u32::MAX {
            phys[*a as usize] = phys[*t as usize] + *off as u32;
        }
    }

    for (i, u) in used_v.iter().enumerate() {
        if *u {
            max_v = max_v.max(i + 1);
        }
    }
    for (i, u) in used_s.iter().enumerate() {
        if *u {
            max_s = max_s.max(i + 1);
        }
    }
    // (a second loop here used to ASSIGN max_s = highest still-live slot + 1, discarding the running maximum: kernels whose last live
    // scalar registers were low under-declared .amdhsa_next_free_sgpr and the hardware aliased the registers above it)

    for (r, p) in phys.iter().enumerate() {
        if *p == u32::MAX {
            // Never-used virtual register: give it a harmless slot.
            let _ = r;
        }
    }
    check_mfma_operand_aliasing(m, &phys)?;

    let mut patched = Vec::with_capacity(n);
    for (r, p) in phys.into_iter().enumerate() {
        if p == u32::MAX {
            patched.push(0u32);
            let _ = r;
        } else {
            patched.push(p);
        }
    }

    Ok(Alloc { phys: patched, max_v: max_v as u32, max_s: max_s as u32, scalar: m.vregs.iter().map(|c| c.is_scalar()).collect() })
}

/// Number of AGPRs a function uses (highest allocated AGPR + 1), from an allocation.
pub fn agpr_count(m: &MFunction, a: &Alloc) -> u32 {
    let mut n = 0u32;
    for (r, c) in m.vregs.iter().enumerate() {
        if c.is_agpr() && is_agpr_phys(a.phys[r]) {
            n = n.max(a.phys[r] - AGPR_TAG + c.dwords());
        }
    }
    n
}

/// Unified-file accounting of an allocation: (accum_offset, next_free_vgpr, waves per SIMD). accum_offset is the arch VGPR count rounded to 4
/// (.amdhsa_accum_offset), next_free_vgpr = accum_offset + AGPRs rounded to 8; waves per SIMD = floor(512 / next_free_vgpr) (at most 8).
pub fn unified_budget(max_v: u32, agprs: u32) -> (u32, u32, u32) {
    let t = crate::target::tgt();
    let (ag, tg, maxw) = match &t.regs.unified {
        Some(u) => (u.accum_granule, u.total_granule, u.max_waves_per_simd),
        None => (t.emit.vgpr_granule, t.regs.vgpr.alloc_granule, 1),
    };
    let accum = ((max_v + ag - 1) / ag * ag).max(t.emit.vgpr_min);
    let total = if agprs == 0 { accum } else { ((accum + agprs + tg - 1) / tg) * tg };
    let waves = (UNIFIED_FILE() / total.max(1)).min(maxw).max(1);
    (accum, total, waves)
}

fn mark_used(used: &mut [bool], slot: usize, c: RClass) {
    used[slot] = true;
    for k in 1..c.dwords() as usize {
        used[slot + k] = true;
    }
}

fn free_phys(used_v: &mut [bool], used_s: &mut [bool], phys: u32, c: RClass) {
    let p = phys as usize;
    let table = if c.is_vector() { used_v } else { used_s };
    for k in 0..c.dwords() as usize {
        table[p + k] = false;
    }
}

fn find_slot(used: &[bool], c: RClass, singles_from_top: bool) -> Option<usize> {
    // A register tuple must start at a multiple of its own width: the ISA
    // requires 64-bit pairs at even indices and 128-bit tuples at multiples of
    // four.
    let width = c.dwords() as usize;
    let align = width;
    let lo = if c.is_vector() {
        if width == 1 {
            V_RESERVED()
        } else {
            width
        }
    } else {
        s_reserved()
    };
    let n = used.len();
    if singles_from_top && c.is_vector() && width < 16 {
        // Narrow operands pack from the top (aligned), leaving the low registers as dense
        // sixteen-dword blocks for the accumulators.
        let mut i = (n - width) / align * align;
        loop {
            if i >= lo && (0..width).all(|k| !used[i + k]) {
                return Some(i);
            }
            if i < align || i - align < lo {
                break;
            }
            i -= align;
        }
        return None;
    }
    let mut i = lo;
    while i + width <= n {
        if i % align == 0 && (0..width).all(|k| !used[i + k]) {
            return Some(i);
        }
        i += 1;
    }
    None
}
/// The MFMA instructions require the accumulator (D, C) and the multiplicands
/// (A, B) to live in disjoint register ranges; D and C may either be the same
/// range (in-place accumulation) or disjoint. Violating this silently produces
/// wrong results, so it is checked after allocation.
fn check_mfma_operand_aliasing(m: &MFunction, phys: &[u32]) -> Result<(), String> {
    fn range(phys: &[u32], m: &MFunction, r: VReg) -> (u32, u32) {
        let base = phys[r as usize];
        (base, base + m.vreg_class(r).dwords() as u32)
    }
    fn overlaps(a: (u32, u32), b: (u32, u32)) -> bool {
        a.0 < b.1 && b.0 < a.1
    }
    for (bi, b) in m.blocks.iter().enumerate() {
        for (ii, inst) in b.insts.iter().enumerate() {
            if inst.op == MOp::VSmfmac16x16x128Fp8 {
                // D (4) is the in-place accumulator; A (4) and B (8) must be aligned to their
                // width and disjoint from D; SRC2 is a single dword.
                let d = inst
                    .dst
                    .ok_or_else(|| format!("block {bi} inst {ii}: SMFMAC without destination"))?;
                let regs: Vec<VReg> = inst
                    .srcs
                    .iter()
                    .map(|s| match s {
                        Src::Reg(r) => Ok(*r),
                        _ => Err(format!("block {bi} inst {ii}: SMFMAC operands must be registers")),
                    })
                    .collect::<Result<_, String>>()?;
                if regs.len() < 3 {
                    return Err(format!("block {bi} inst {ii}: SMFMAC needs 3 source operands"));
                }
                let rd = range(phys, m, d);
                let ra = range(phys, m, regs[0]);
                let rb = range(phys, m, regs[1]);
                // gfx90a+ ISA: register tuples are 64-bit (even) aligned; no width alignment (the vendor FMHA's v_smfmac reads v[52:59])
                for (name, r) in [("A", ra), ("B", rb), ("D", rd)] {
                    let width = r.1 - r.0;
                    if r.0 % 2 != 0 {
                        return Err(format!(
                            "block {bi} inst {ii}: SMFMAC operand {name} at v{} is not aligned to its width {}",
                            r.0, width
                        ));
                    }
                }
                for (name, x, y) in [("A/B", ra, rb), ("A/D", ra, rd), ("B/D", rb, rd)] {
                    if overlaps(x, y) {
                        return Err(format!(
                            "block {bi} inst {ii}: SMFMAC operands {name} overlap (v{}..v{}, v{}..v{})",
                            x.0,
                            x.1 - 1,
                            y.0,
                            y.1 - 1
                        ));
                    }
                }
                continue;
            }
            // MFMA with a C operand (op_attrs: non-sparse, not zero-C)
            let is_mfma = crate::op_attrs::attrs(inst.op).mfma.map_or(false, |m| !m.sparse && !m.zero_c);
            if !is_mfma || inst.srcs.len() < 3 {
                continue;
            }
            let d = inst
                .dst
                .ok_or_else(|| format!("block {bi} inst {ii}: MFMA without destination"))?;
            let (a, b_src, c) = match (&inst.srcs[0], &inst.srcs[1], &inst.srcs[2]) {
                (Src::Reg(a), Src::Reg(b), Src::Reg(c)) => (*a, *b, *c),
                _ => return Err(format!("block {bi} inst {ii}: MFMA operands must be registers")),
            };
            let rd = range(phys, m, d);
            let ra = range(phys, m, a);
            let rb = range(phys, m, b_src);
            let rc = range(phys, m, c);
            // ISA (gfx90a+): operands are contiguous register tuples, 64-bit (even) aligned. The allocator places its own tuples at their width,
            // but the hardware needs only the even alignment: the vendor MXFP8 FMHA (aiter, public) runs v_mfma_scale ... v[52:67], v[20:27] /
            // v_mfma_f32_32x32x64_f8f6f4 v[116:131] (docs/fmha-replica.md R3 step 3).
            for (name, r) in [("A", ra), ("B", rb), ("C/D", rd)] {
                let width = r.1 - r.0;
                if r.0 % 2 != 0 {
                    return Err(format!(
                        "block {bi} inst {ii}: MFMA operand {name} at v{} is not aligned to its width {}",
                        r.0, width
                    ));
                }
            }
            // The accumulator is in-place (C == D on gfx9), so only A and B have
            // to stay clear of the destination.
            // C may be a different register than D (gfx950 `v_mfma* vdst, a, b, srcC`), but a partial overlap is illegal
            if rc != rd && overlaps(rc, rd) {
                return Err(format!(
                    "block {bi} inst {ii}: MFMA accumulator C must be identical to or disjoint from D (v{}..v{} vs v{}..v{})",
                    rc.0,
                    rc.1 - 1,
                    rd.0,
                    rd.1 - 1
                ));
            }
            let pairs = [("A/B", ra, rb), ("A/D", ra, rd), ("B/D", rb, rd)];
            for (name, x, y) in pairs {
                if overlaps(x, y) {
                    return Err(format!(
                        "block {bi} inst {ii}: MFMA operands {name} overlap (v{}..v{}, v{}..v{})",
                        x.0,
                        x.1 - 1,
                        y.0,
                        y.1 - 1
                    ));
                }
            }

        }
    }
    Ok(())
}
/// A fixed-capacity set of slots as a bit vector (liveness over thousands of slots: the hash-set version was 15 % of the compile time of the big FMHA kernels).
#[derive(Clone, PartialEq)]
struct Bits(Vec<u64>);

impl Bits {
    fn new(n: usize) -> Bits {
        Bits(vec![0; n.div_ceil(64)])
    }
    fn has(&self, s: u32) -> bool {
        self.0[(s >> 6) as usize] >> (s & 63) & 1 == 1
    }
    fn add(&mut self, s: u32) {
        self.0[(s >> 6) as usize] |= 1u64 << (s & 63);
    }
    fn union_with(&mut self, o: &Bits) {
        for (a, b) in self.0.iter_mut().zip(&o.0) {
            *a |= *b;
        }
    }
    fn and_with(&mut self, o: &Bits) {
        for (a, b) in self.0.iter_mut().zip(&o.0) {
            *a &= *b;
        }
    }
    /// self |= (o & !mask)
    fn union_minus(&mut self, o: &Bits, mask: &Bits) {
        for ((a, b), k) in self.0.iter_mut().zip(&o.0).zip(&mask.0) {
            *a |= *b & !*k;
        }
    }
    fn iter(&self) -> impl Iterator<Item = u32> + '_ {
        self.0.iter().enumerate().flat_map(|(w, &bits)| {
            let mut b = bits;
            std::iter::from_fn(move || {
                if b == 0 {
                    return None;
                }
                let t = b.trailing_zeros();
                b &= b - 1;
                Some((w as u32) * 64 + t)
            })
        })
    }
}

/// Per virtual register (canonical tuple): the instruction-position segments in which any of its dwords is live.
fn precise_segments(m: &MFunction, idx_of: &[Vec<usize>], succs: &[Vec<usize>]) -> Vec<Vec<(usize, usize)>> {
    let per = precise_slot_segments(m, idx_of, succs);
    let n = m.vregs.len();
    let mut out: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
    for (s, segs) in per.into_iter().enumerate() {
        if s / 16 < n {
            out[s / 16].extend(segs);
        }
    }
    for segs in out.iter_mut() {
        merge_segs(segs);
    }
    out
}

fn merge_segs(segs: &mut Vec<(usize, usize)>) {
    segs.sort();
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(segs.len());
    for &(a, b) in segs.iter() {
        match merged.last_mut() {
            Some(l) if a <= l.1 + 1 => l.1 = l.1.max(b),
            _ => merged.push((a, b)),
        }
    }
    *segs = merged;
}

/// Role-split liveness (`roles::role_cfg`) for an exact kernel (the vendor replica released to the allocator) or with
/// AMDC_ROLE_LIVENESS=1: the waves branch on their wave index, so a value of one role's code is not live inside another role's code.
fn role_split_enabled(m: &MFunction) -> bool {
    std::env::var("AMDC_ROLE_OFF").is_err() && (m.exact || std::env::var("AMDC_ROLE_LIVENESS").map_or(false, |v| v == "1"))
}

/// Per register slot (canonical tuple * 16 + dword): the instruction-position segments in which that dword is live (merged). With role-split
/// liveness: the union over the wave roles of the segments of each role's own CFG (its feasible edges, its reachable blocks) - two values
/// that are live at one position only in different roles' paths do not interfere there.
fn precise_slot_segments(m: &MFunction, idx_of: &[Vec<usize>], succs: &[Vec<usize>]) -> Vec<Vec<(usize, usize)>> {
    if role_split_enabled(m) {
        if let Some(rc) = crate::roles::role_cfg(m, succs) {
            if std::env::var("AMDC_ROLE_DEBUG").is_ok() {
                eprintln!("role liveness: {} roles, {} branches decided, reachable blocks per role {:?}", rc.roles, rc.decided, rc.reach.iter().map(|r| r.iter().filter(|x| **x).count()).collect::<Vec<_>>());
            }
            let mut acc: Vec<Vec<(usize, usize)>> = Vec::new();
            for r in 0..rc.roles {
                let segs = precise_slot_segments_on(m, idx_of, &rc.succs[r], Some(&rc.reach[r]));
                if acc.is_empty() {
                    acc = segs;
                } else {
                    for (a, s) in acc.iter_mut().zip(segs) {
                        a.extend(s);
                    }
                }
            }
            for segs in acc.iter_mut() {
                merge_segs(segs);
            }
            return acc;
        }
    }
    precise_slot_segments_on(m, idx_of, succs, None)
}

fn precise_slot_segments_on(m: &MFunction, idx_of: &[Vec<usize>], succs: &[Vec<usize>], reach: Option<&Vec<bool>>) -> Vec<Vec<(usize, usize)>> {
    use crate::sched::effects::{effects, Slot, SCC, VCC};
    let n = m.vregs.len();
    let nb = m.blocks.len();
    let nslots = n * 16 + 16;
    let keep = |s: &Slot| *s != VCC && *s != SCC;
    // reads / writes per instruction (slots), computed once
    let mut rw: Vec<Vec<(Vec<Slot>, Vec<Slot>)>> = Vec::with_capacity(nb);
    for b in &m.blocks {
        rw.push(
            b.insts
                .iter()
                .map(|i| {
                    let e = effects(m, i);
                    (e.reads.into_iter().filter(keep).collect(), e.writes.into_iter().filter(keep).collect())
                })
                .collect(),
        );
    }
    let mut gen: Vec<Bits> = vec![Bits::new(nslots); nb];
    let mut kill: Vec<Bits> = vec![Bits::new(nslots); nb];
    for bi in 0..nb {
        for (r, w) in &rw[bi] {
            for s in r {
                if !kill[bi].has(*s) {
                    gen[bi].add(*s);
                }
            }
            for s in w {
                kill[bi].add(*s);
            }
        }
    }
    let mut live_in: Vec<Bits> = gen.clone();
    let mut live_out: Vec<Bits> = vec![Bits::new(nslots); nb];
    loop {
        let mut changed = false;
        for bi in (0..nb).rev() {
            let mut out = Bits::new(nslots);
            for s in &succs[bi] {
                out.union_with(&live_in[*s]);
            }
            let mut inn = gen[bi].clone();
            inn.union_minus(&out, &kill[bi]);
            if inn != live_in[bi] || out != live_out[bi] {
                live_in[bi] = inn;
                live_out[bi] = out;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    // Pruned liveness: a slot is only live where some definition of it can reach (forward may-defined sets). A slot that is
    // live without any reaching definition is a read of an uninitialised value on an infeasible path (for example two
    // correlated `if`s); keeping it live would only inflate the pressure.
    let mut def_in: Vec<Bits> = vec![Bits::new(nslots); nb];
    let mut def_out: Vec<Bits> = kill.clone();
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); nb];
    for (b, ss) in succs.iter().enumerate() {
        for &s in ss {
            preds[s].push(b);
        }
    }
    loop {
        let mut changed = false;
        for bi in 0..nb {
            let mut inn = Bits::new(nslots);
            for &p in &preds[bi] {
                inn.union_with(&def_out[p]);
            }
            let mut out = inn.clone();
            out.union_with(&kill[bi]);
            if inn != def_in[bi] || out != def_out[bi] {
                def_in[bi] = inn;
                def_out[bi] = out;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    for bi in 0..nb {
        live_in[bi].and_with(&def_in[bi]);
        live_out[bi].and_with(&def_out[bi]);
    }
    let mut raw: Vec<Vec<(usize, usize)>> = vec![Vec::new(); nslots];
    let _ = n;
    // the open (still live going backwards) slots of the current block: position of the latest use below; usize::MAX = closed
    let mut open: Vec<usize> = vec![usize::MAX; nslots];
    let mut touched: Vec<Slot> = Vec::new();
    for (bi, b) in m.blocks.iter().enumerate() {
        if b.insts.is_empty() || reach.map_or(false, |r| !r[bi]) {
            continue;
        }
        let first = idx_of[bi][0];
        let last = *idx_of[bi].last().unwrap();
        for s in live_out[bi].iter() {
            if open[s as usize] == usize::MAX {
                touched.push(s);
            }
            open[s as usize] = last;
        }
        for i in (0..b.insts.len()).rev() {
            let at = idx_of[bi][i];
            let (r, w) = &rw[bi][i];
            for s in w {
                let v = *s as usize;
                let e = std::mem::replace(&mut open[*s as usize], usize::MAX);
                if e != usize::MAX {
                    raw[v].push((at, e));
                } else {
                    raw[v].push((at, at));
                }
            }
            for s in r {
                if open[*s as usize] == usize::MAX {
                    touched.push(*s);
                    open[*s as usize] = at;
                }
                // a use keeps the position itself occupied even when the slot is also written here
                raw[*s as usize].push((at, at));
            }
        }
        for s in touched.drain(..) {
            let e = std::mem::replace(&mut open[s as usize], usize::MAX);
            if e == usize::MAX {
                continue;
            }
            if def_in[bi].has(s) {
                raw[s as usize].push((first, e));
            } else {
                // a use with no reaching definition: keep just the use position
                raw[s as usize].push((e, e));
            }
        }
    }
    // merge overlapping / touching segments per slot
    for segs in raw.iter_mut() {
        merge_segs(segs);
    }
    raw
}
/// Peak vector-register pressure (dwords, v0 included) from dword-level liveness: (peak, linear position, block index).
pub fn pressure_profile(m: &MFunction) -> (u32, usize, usize) {
    let mut idx_of: Vec<Vec<usize>> = Vec::with_capacity(m.blocks.len());
    let mut next = 0usize;
    for b in &m.blocks {
        let mut v = Vec::with_capacity(b.insts.len());
        for _ in 0..b.insts.len() {
            v.push(next);
            next += 1;
        }
        idx_of.push(v);
    }
    let label_to_block: std::collections::HashMap<u32, usize> = m.blocks.iter().enumerate().map(|(i, b)| (b.label, i)).collect();
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); m.blocks.len()];
    for (i, b) in m.blocks.iter().enumerate() {
        match &b.term {
            Term::Goto(t) => {
                if let Some(j) = label_to_block.get(t) {
                    succs[i].push(*j);
                }
            }
            Term::CondGoto { target, fall, .. } => {
                for t in [target, fall] {
                    if let Some(j) = label_to_block.get(t) {
                        succs[i].push(*j);
                    }
                }
            }
            Term::Endpgm => {}
        }
    }
    let segs = precise_segments(m, &idx_of, &succs);
    let mut ev: Vec<(usize, i64)> = Vec::new();
    for (r, sg) in segs.iter().enumerate() {
        let c = m.vreg_class(r as VReg);
        if !c.is_vector() || m.alias.contains_key(&(r as VReg)) {
            continue;
        }
        for (a, b) in sg {
            ev.push((*a, c.dwords() as i64));
            ev.push((b.saturating_add(1), -(c.dwords() as i64)));
        }
    }
    ev.sort();
    let (mut cur, mut peak, mut at) = (V_RESERVED() as i64, 0i64, 0usize);
    for (p, d) in ev {
        cur += d;
        if cur > peak {
            peak = cur;
            at = p;
        }
    }
    let blk = idx_of.iter().position(|v| v.last().map_or(false, |l| *l >= at) && v.first().map_or(false, |f| *f <= at)).unwrap_or(0);
    (peak as u32, at, blk)
}
/// Physical reaching-writer check (the same analysis as tests/mir_invariants.rs, made PATH-AWARE): a register dword read must see the write of the
/// virtual register dword it names; a foreign value (another vreg placed on the same physical register) must not have overwritten it on any path
/// on which the reader's own value had been written.
///
/// The state per physical register maps the CURRENT writer to the set of writers that preceded it on the paths reaching here ("history"). A read of
/// slot `r` is a violation when
///  * no path delivers `r` at all but a foreign value reaches it (the own value never arrives), or
///  * some foreign current writer has `r` in its history: `r` was written, then overwritten by the foreign value, on one and the same path (a clobber).
/// A foreign writer whose paths never wrote `r` is NOT a clobber: on those paths the read is of an undefined value whatever the allocation is (typical
/// shape: a loop-carried value defined inside the loop body and read after it, with the zero-trip path through the loop test - the precise-liveness
/// packing deliberately lets another value use the register there). This is exactly the case the flat "set of reaching writers" test rejected, which
/// made the two-phase packing fail on any persistent loop-carried slot (`FMHA_OPT=constres1..6`).
/// Returns the violations; used to guard the hole-filling packing and for allocator experiments.
pub fn check_reaching(m: &MFunction, a: &Alloc) -> Vec<String> {
    use crate::sched::effects::{effects, Slot, SCC, VCC};
    use std::collections::HashMap;
    type FxMap<K, V> = HashMap<K, V, std::hash::BuildHasherDefault<crate::fxhash::Fx>>;
    // Flat representation of the state (the same analysis as the nested sets it replaced): the history sets are interned (sorted, deduplicated `Vec<Slot>`, equal sets have equal ids, so a change is an
    // id change), the state of a physical register is the list of its current writers (sorted by slot) with their history ids, and the unions are memoized.
    struct Sets {
        sets: Vec<Vec<Slot>>,
        ids: FxMap<Vec<Slot>, u32>,
        union_memo: FxMap<(u32, u32), u32>,
        add_memo: FxMap<(u32, Slot), u32>,
    }
    impl Sets {
        fn intern(&mut self, v: Vec<Slot>) -> u32 {
            if let Some(&i) = self.ids.get(&v) {
                return i;
            }
            let i = self.sets.len() as u32;
            self.sets.push(v.clone());
            self.ids.insert(v, i);
            i
        }
        fn union(&mut self, a: u32, b: u32) -> u32 {
            if a == b || b == 0 {
                return a;
            }
            if a == 0 {
                return b;
            }
            let key = (a.min(b), a.max(b));
            if let Some(&r) = self.union_memo.get(&key) {
                return r;
            }
            let (x, y) = (&self.sets[a as usize], &self.sets[b as usize]);
            let mut out = Vec::with_capacity(x.len() + y.len());
            let (mut i, mut j) = (0, 0);
            while i < x.len() && j < y.len() {
                match x[i].cmp(&y[j]) {
                    std::cmp::Ordering::Less => {
                        out.push(x[i]);
                        i += 1;
                    }
                    std::cmp::Ordering::Greater => {
                        out.push(y[j]);
                        j += 1;
                    }
                    std::cmp::Ordering::Equal => {
                        out.push(x[i]);
                        i += 1;
                        j += 1;
                    }
                }
            }
            out.extend_from_slice(&x[i..]);
            out.extend_from_slice(&y[j..]);
            let r = self.intern(out);
            self.union_memo.insert(key, r);
            r
        }
        fn add(&mut self, a: u32, x: Slot) -> u32 {
            if let Some(&r) = self.add_memo.get(&(a, x)) {
                return r;
            }
            let mut v = self.sets[a as usize].clone();
            if let Err(pos) = v.binary_search(&x) {
                v.insert(pos, x);
            }
            let r = self.intern(v);
            self.add_memo.insert((a, x), r);
            r
        }
        fn contains(&self, id: u32, x: Slot) -> bool {
            self.sets[id as usize].binary_search(&x).is_ok()
        }
    }
    // physical register index -> current writers (sorted by slot) and the history id of each
    type Entry = Vec<(Slot, u32)>;
    type St = Vec<Entry>;
    let mut sets = Sets { sets: vec![Vec::new()], ids: FxMap::default(), union_memo: FxMap::default(), add_memo: FxMap::default() };
    sets.ids.insert(Vec::new(), 0);
    let phys = |slot: Slot| -> (bool, u32) {
        let t = slot / 16;
        (m.vreg_class(t).is_vector(), a.phys[t as usize] + (slot - t * 16))
    };
    // every instruction's effects once (the fixpoint, the write sites and the report pass all use them; `effects` allocates)
    let fx: Vec<Vec<_>> = m.blocks.iter().map(|blk| blk.insts.iter().map(|inst| effects(m, inst)).collect()).collect();
    let mut pidx_of: FxMap<(bool, u32), usize> = FxMap::default();
    let block_writes: Vec<Vec<Slot>> = fx.iter().map(|b| b.iter().flat_map(|e| e.writes.iter().copied().filter(|w| *w != VCC && *w != SCC)).collect()).collect();
    for ws in &block_writes {
        for &w in ws {
            let n = pidx_of.len();
            pidx_of.entry(phys(w)).or_insert(n);
        }
    }
    let np = pidx_of.len();
    // flatten(entry) = every current writer and everything in its history
    let flatten = |sets: &mut Sets, e: &Entry| -> u32 {
        let mut acc = 0u32;
        for &(cur, h) in e {
            acc = sets.union(acc, h);
            acc = sets.add(acc, cur);
        }
        acc
    };
    // the state after one write: { w: everything that was in the register's entry }
    let write = |sets: &mut Sets, st: &mut St, w: Slot| {
        let pi = pidx_of[&phys(w)];
        let h = flatten(sets, &st[pi]);
        st[pi].clear();
        st[pi].push((w, h));
    };
    let succs = crate::sched::liveness::successors(m);
    let nb = m.blocks.len();
    // The block's writes as one step per physical register: after the writes w1 .. wk to one register the state is { wk: flatten(entry state) + {w1 .. w(k-1)} } (what applying `write` k times
    // gives), so a visit costs one update per register written, not one per write.
    let summaries: Vec<Vec<(usize, Slot, u32)>> = block_writes
        .iter()
        .map(|ws| {
            let mut by: FxMap<usize, Vec<Slot>> = FxMap::default();
            let mut order: Vec<usize> = Vec::new();
            for &w in ws {
                let pi = pidx_of[&phys(w)];
                by.entry(pi).or_insert_with(|| {
                    order.push(pi);
                    Vec::new()
                })
                .push(w);
            }
            order
                .into_iter()
                .map(|pi| {
                    let v = &by[&pi];
                    let mut earlier: Vec<Slot> = v[..v.len() - 1].to_vec();
                    earlier.sort_unstable();
                    earlier.dedup();
                    (pi, *v.last().unwrap(), sets.intern(earlier))
                })
                .collect()
        })
        .collect();
    let role_succs: Vec<Vec<Vec<usize>>> = match role_split_enabled(m).then(|| crate::roles::role_cfg(m, &succs)).flatten() {
        Some(rc) => rc.succs,
        None => vec![succs.clone()],
    };
    let mut report: Vec<String> = Vec::new();
    for rsuccs in &role_succs {
    let before = report.len();
    let mut in_st: Vec<Option<St>> = vec![None; nb];
    in_st[0] = Some(vec![Vec::new(); np]);
    // worklist over the blocks whose entry state changed (the least fixed point is the same as the round-robin sweep's; a block is re-run only when its entry grew)
    let mut queued = vec![false; nb];
    let mut work: std::collections::VecDeque<usize> = std::collections::VecDeque::new();
    work.push_back(0);
    queued[0] = true;
    let mut budget = 500 * nb.max(1);
    while let Some(b) = work.pop_front() {
        queued[b] = false;
        if budget == 0 {
            break;
        }
        budget -= 1;
        let Some(mut st) = in_st[b].clone() else { continue };
        for &(pi, last, earlier) in &summaries[b] {
            let h = flatten(&mut sets, &st[pi]);
            let h = sets.union(earlier, h);
            st[pi].clear();
            st[pi].push((last, h));
        }
        for &s in &rsuccs[b] {
            let mut changed = false;
            match &mut in_st[s] {
                None => {
                    in_st[s] = Some(st.clone());
                    changed = true;
                }
                Some(x) => {
                    for (xe, e) in x.iter_mut().zip(st.iter()) {
                        for &(cur, h) in e {
                            match xe.binary_search_by_key(&cur, |p| p.0) {
                                Ok(k) => {
                                    let u = sets.union(xe[k].1, h);
                                    if u != xe[k].1 {
                                        xe[k].1 = u;
                                        changed = true;
                                    }
                                }
                                Err(k) => {
                                    xe.insert(k, (cur, h));
                                    changed = true;
                                }
                            }
                        }
                    }
                }
            }
            if changed && !queued[s] {
                queued[s] = true;
                work.push_back(s);
            }
        }
    }
    // where each slot is written (diagnostics: names the instructions behind a reported writer)
    let mut wloc: HashMap<Slot, Vec<(usize, usize, MOp)>> = HashMap::new();
    for (b, blk) in m.blocks.iter().enumerate() {
        for (ii, inst) in blk.insts.iter().enumerate() {
            for w in &fx[b][ii].writes {
                wloc.entry(*w).or_default().push((b, ii, inst.op));
            }
        }
    }
    for b in 0..nb {
        let Some(mut st) = in_st[b].clone() else { continue };
        for (ii, inst) in m.blocks[b].insts.iter().enumerate() {
            let e = &fx[b][ii];
            for r in &e.reads {
                if *r == VCC || *r == SCC {
                    continue;
                }
                if e.writes.contains(r) && crate::op_attrs::attrs(inst.op).regfx == crate::op_attrs::RegFx::PartialWrite {
                    continue;
                }
                let p = phys(*r);
                if let Some(ws) = pidx_of.get(&p).map(|&pi| &st[pi]).filter(|ws| !ws.is_empty()) {
                    let own_arrives = ws.binary_search_by_key(r, |x| x.0).is_ok();
                    let clobbered: Vec<Slot> = ws.iter().filter(|(w, prev)| w != r && sets.contains(*prev, *r)).map(|(w, _)| *w).collect();
                    if !own_arrives || !clobbered.is_empty() {
                        let list: Vec<Slot> = if !clobbered.is_empty() { clobbered.clone() } else { ws.iter().map(|x| x.0).collect() };
                        let at: Vec<String> = list.iter().map(|w| format!("{w}={:?}", wloc.get(w).map(|v| v.iter().take(3).collect::<Vec<_>>()).unwrap_or_default())).collect();
                        report.push(format!(
                            "block {b} inst {ii} {:?}: reads slot {r} ({}{}) but {} [{}]",
                            inst.op,
                            if p.0 { "v" } else { "s" },
                            p.1,
                            if !clobbered.is_empty() { "it was overwritten by another value on a path where it had been written, writers" } else { "its own value never arrives; the reaching writers are" },
                            at.join("; ")
                        ));
                    }
                }
            }
            for w in &e.writes {
                if *w != VCC && *w != SCC {
                    write(&mut sets, &mut st, *w);
                }
            }
        }
    }
    // (the same finding from several roles once)
    let mut seen_r: std::collections::HashSet<String> = report[..before].iter().cloned().collect();
    let tail: Vec<String> = report.drain(before..).filter(|x| seen_r.insert(x.clone())).collect();
    report.extend(tail);
    }
    if let Ok(path) = std::env::var("AMDC_RA_DEBUG_FILE") {
        let _ = std::fs::write(path, report.join("\n"));
    }
    report
}

/// The register plan as the allocator consumes it (regplan.rs checks the result).
struct Plan {
    active: bool,
    pins: HashMap<VReg, u32>,
    /// vreg -> the vregs it must never share registers with (separate groups and rings)
    sep: HashMap<VReg, Vec<VReg>>,
    /// vreg -> the vregs it should share registers with (hint)
    share: HashMap<VReg, Vec<VReg>>,
    names: HashMap<VReg, String>,
}

impl Plan {
    fn new(m: &MFunction) -> Plan {
        let h = &m.reg_hints;
        let mut p = Plan { active: h.active(), pins: HashMap::new(), sep: HashMap::new(), share: HashMap::new(), names: h.names.clone() };
        if !p.active {
            return p;
        }
        for (r, b) in &h.pins_v {
            p.pins.insert(m.canon(*r), *b);
        }
        for g in h.separate.iter().chain(h.rings.iter().map(|x| &x.1)) {
            for a in g {
                for b in g {
                    if m.canon(*a) != m.canon(*b) {
                        p.sep.entry(m.canon(*a)).or_default().push(m.canon(*b));
                    }
                }
            }
        }
        for g in &h.share {
            for a in g {
                for b in g {
                    if m.canon(*a) != m.canon(*b) {
                        p.share.entry(m.canon(*a)).or_default().push(m.canon(*b));
                    }
                }
            }
        }
        p
    }
    fn pin(&self, r: VReg) -> Option<u32> {
        if self.active {
            self.pins.get(&r).copied()
        } else {
            None
        }
    }
    fn name(&self, r: VReg) -> String {
        self.names.get(&r).cloned().unwrap_or_else(|| format!("r{r}"))
    }
    /// VGPR slots `r` (live [s, e]) may not use: other pins live at the same time, assigned separate partners.
    #[allow(clippy::too_many_arguments)]
    fn forbidden(&self, r: VReg, s: usize, e: usize, start: &[usize], end: &[usize], phys: &[u32], m: &MFunction) -> Vec<bool> {
        let mut f = vec![false; vgpr_count()];
        if !self.active {
            return f;
        }
        let mut block = |base: u32, w: u32| {
            for k in base..(base + w).min(vgpr_count() as u32) {
                f[k as usize] = true;
            }
        };
        for (&p, &b) in &self.pins {
            if p != r && start[p as usize] != usize::MAX && start[p as usize] <= e && s <= end[p as usize] && m.vreg_class(p).is_vector() {
                block(b, m.vreg_class(p).dwords());
            }
        }
        if let Some(ps) = self.sep.get(&r) {
            for &q in ps {
                let pq = phys[q as usize];
                if pq != u32::MAX && m.vreg_class(q).is_vector() {
                    block(pq, m.vreg_class(q).dwords());
                }
            }
        }
        f
    }
    /// Linear-scan slot for `r` under the plan: the exact pin, else a free share partner's registers, else the first free slot avoiding the
    /// forbidden ranges. Err for a pin that cannot be honoured.
    #[allow(clippy::too_many_arguments)]
    fn slot(&self, r: VReg, c: RClass, s: usize, e: usize, used: &[bool], start: &[usize], end: &[usize], phys: &[u32], m: &MFunction, from_top: bool) -> Result<Option<usize>, String> {
        let forbid = self.forbidden(r, s, e, start, end, phys, m);
        let mask: Vec<bool> = used.iter().zip(&forbid).map(|(a, b)| *a || *b).collect();
        let w = c.dwords() as usize;
        let free = |i: usize| i % w == 0 && i + w <= vgpr_count() && (i..i + w).all(|k| !mask[k]);
        if let Some(b) = self.pins.get(&r) {
            let b = *b as usize;
            // an explicit pin needs only the ISA's even tuple alignment (see the TwoPhase path)
            if b % 2 == 0 && b + w <= vgpr_count() && (b..b + w).all(|k| !mask[k]) {
                return Ok(Some(b));
            }
            return Err(format!("register plan: pin of {} ({c:?}) at v{b} cannot be honoured: the registers are taken by a value live at the same time or by a separate partner", self.name(r)));
        }
        if let Some(ps) = self.share.get(&r) {
            for &q in ps {
                let pq = phys[q as usize];
                if pq != u32::MAX && m.vreg_class(q) == c && free(pq as usize) {
                    return Ok(Some(pq as usize));
                }
            }
        }
        Ok(find_slot(&mask, c, from_top))
    }
}

/// The launch-time register budget of a workgroup: its waves are spread over the 4 SIMDs of a CU, so ceil(waves / 4) of them share one
/// SIMD's 512-entry (unified VGPR + AGPR) file; each wave allocates its register count in granules of 8. A kernel over that budget assembles
/// and verifies but fails to launch (`HSA_STATUS_ERROR_INVALID_ISA`). Err with an explanation when `m` does not fit.
pub fn check_workgroup_budget(m: &crate::mir::MFunction, a: &Alloc) -> Result<(), String> {
    let n_agpr = agpr_count(m, a);
    let (_, total, _) = unified_budget(a.max_v, n_agpr);
    // (the CURRENT target: the compile-time default is gfx950 - wave64, a 512-entry unified file - which made a gfx1250 kernel over 512
    // VGPRs look unlaunchable and pushed the scheduled path into its unscheduled fallback)
    let t = crate::target::cur();
    let (g, simds) = match &t.regs.unified {
        Some(u) => (u.total_granule, u.simds),
        None => (t.regs.vgpr.alloc_granule, 4),
    };
    let file = if t.regs.unified.is_some() { crate::target::unified_total(t) } else { t.regs.vgpr.count };
    let lanes = t.wave.lanes;
    let per_wave = (total + g - 1) / g * g;
    let waves = (m.workgroup_size + lanes - 1) / lanes;
    let per_simd = ((waves + simds - 1) / simds).max(1);
    let limit = file / per_simd / g * g;
    if per_wave > limit {
        return Err(format!(
            "register budget: workgroup_size {} = {waves} waves -> {per_simd} per SIMD, so each wave may use at most {limit} registers (VGPR + AGPR, \
             granule 8), but `{}` needs {per_wave} ({} VGPRs{}); the kernel would fail to launch (HSA_STATUS_ERROR_INVALID_ISA). Use fewer threads \
             per workgroup or fewer live registers",
            m.workgroup_size,
            m.name,
            a.max_v,
            if n_agpr > 0 { format!(" + {n_agpr} AGPRs") } else { String::new() }
        ));
    }
    Ok(())
}

/// Resident workgroups per WGP on `gfx1250` (`0` when `mv` or `lds_bytes` exceeds the per-WGP launch budget).
fn wgs_per_wgp_1250(workgroup_size: u32, lds_bytes: u32, mv: u32) -> usize {
    let waves_wg = (workgroup_size as usize).div_ceil(32).max(1);
    let per_simd = waves_wg.div_ceil(4).max(1);
    let wgs_lds = if lds_bytes > 0 { (320 * 1024) / (lds_bytes as usize) } else { 64 };
    let blocks16 = (mv as usize).max(1).div_ceil(16);
    if blocks16 > 64 {
        return 0;
    }
    let waves_simd = (64 / blocks16).min(16);
    (waves_simd / per_simd).min(wgs_lds)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mir::{Block, MFunction, MInst, MOp, Pred, RClass, Src, Term};

    #[test]
    fn wmmahold_terminates_across_deep_wmma_free_cycles_and_empty_blocks() {
        crate::target::with_target(crate::target::by_name("gfx1250").unwrap(), || {
            let vregs = vec![RClass::V1, RClass::V1, RClass::V16, RClass::V8, RClass::V16, RClass::V1];
            let (sa, sb, fa, fb, acc, sa2) = (0u32, 1u32, 2u32, 3u32, 4u32, 5u32);
            let mut blocks = Vec::new();

            let mut b0 = Block::new(0);
            b0.insts.push(MInst::new(MOp::VMovB32).def(sa).src(Src::Imm(0)));
            b0.insts.push(MInst::new(MOp::VMovB32).def(sb).src(Src::Imm(0)));
            b0.insts.push(MInst::new(MOp::LdsReadB128).def(fa).srcreg(sa).imm(0));
            b0.insts.push(MInst::new(MOp::LdsReadB128).def(fb).srcreg(sa).imm(0));
            b0.insts.push(MInst::new(MOp::VWmmaScaleF32_32x16x128F4Z).def(acc).srcreg(fa).srcreg(fb).srcreg(sa).srcreg(sb));
            b0.term = Term::Goto(1);
            blocks.push(b0);

            // Block 1: empty forwarding block -> block 2
            let mut b1 = Block::new(1);
            b1.term = Term::Goto(2);
            blocks.push(b1);

            for idx in 2..68u32 {
                let mut bi = Block::new(idx);
                bi.insts.push(MInst::new(MOp::SNop).imm(0));
                bi.term = Term::Goto(idx + 1);
                blocks.push(bi);
            }
            // Block 68 <-> Block 69 WMMA-free cycle (both >= 64), exiting to block 70
            let mut b68 = Block::new(68);
            b68.insts.push(MInst::new(MOp::SCmpEqU32).src(Src::Imm(0)).src(Src::Imm(1)));
            b68.term = Term::CondGoto { on: Pred::Scc1, target: 69, fall: 70 };
            blocks.push(b68);

            let mut b69 = Block::new(69);
            b69.insts.push(MInst::new(MOp::SNop).imm(0));
            b69.term = Term::Goto(68);
            blocks.push(b69);

            let mut b70 = Block::new(70);
            b70.insts.push(MInst::new(MOp::VMovB32).def(sa2).src(Src::Imm(1)));
            b70.term = Term::Endpgm;
            blocks.push(b70);

            let mut m = MFunction {
                name: "t_whold_deep_cycle".into(),
                args: Vec::new(),
                kernarg_size: 0,
                workgroup_size: 32,
                lds_bytes: 0,
                fp_mode: None,
                exact: false,
                blocks,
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
                msb_group: false,
                mode2: false,
                ra_lru: false,
                agpr_pin: Default::default(),
                reg_hints: Default::default(),
            };
            m.reg_hints.wmma_hold = 8;

            let alloc = allocate(&m).expect("allocation must terminate and succeed");
            assert_ne!(alloc.phys[sa as usize], alloc.phys[sa2 as usize]);
        });
    }

    #[test]
    fn wgs_per_wgp_1250_rejects_unlaunchable_513_vgprs_for_256_threads() {
        // 256 threads = 8 wave32s = 2 waves/SIMD: 512 VGPRs fits 1 WG/WGP, whereas 513 VGPRs (33 x 16-VGPR blocks) fits 0 WGs/WGP.
        assert_eq!(wgs_per_wgp_1250(256, 0, 512), 1);
        assert_eq!(wgs_per_wgp_1250(256, 0, 513), 0);
        assert_eq!(wgs_per_wgp_1250(128, 264_704, 1024), 1);
        assert_eq!(wgs_per_wgp_1250(128, 155_648, 512), 2);
        assert_eq!(wgs_per_wgp_1250(128, 340_000, 256), 0);

        // End-to-end `allocate_any` (`racompact + ralru`) on a 256-thread gfx1250 kernel where `scan` interleaves `(V1, V16)` pairs and
        // crosses 512 VGPRs (`> 512`, unlaunchable) while `two_phase` packs wide tuples first into `<= 512` VGPRs (launchable): `allocate`
        // must pick `two_phase` (`max_v <= 512`) and pass `check_workgroup_budget`.
        crate::target::with_target(crate::target::by_name("gfx1250").unwrap(), || {
            let mut vregs = vec![RClass::V1]; // vreg 0: base addr
            let mut b0 = Block::new(0);
            b0.insts.push(MInst::new(MOp::VMovB32).def(0).src(Src::Imm(0)));
            // Allocate 33 V4s (`4..136` in `scan`), consume the 16 even V4s so they die (leaving 4-wide holes up to `132..136`), then
            // allocate 24 live V16s: `scan` places the 24 V16s at `144..528` (`528 > 512`, unlaunchable), whereas `two_phase` places the
            // 24 V16s at `16..400` and reuses those dead pre-step V16 dwords for the short-lived even V4s (`max_v <= 464 <= 512`).
            let mut v4s = Vec::new();
            for k in 0..33 {
                let r = vregs.len() as u32;
                vregs.push(RClass::V4);
                b0.insts.push(MInst::new(MOp::LdsReadB128).def(r).srcreg(0).imm((k * 16) as i64));
                v4s.push(r);
            }
            let mut cur = 0u32;
            for i in (0..32).step_by(2) {
                let nx = vregs.len() as u32;
                vregs.push(RClass::V1);
                b0.insts.push(MInst::new(MOp::VAddU32).def(nx).srcreg(cur).srcreg(v4s[i]));
                cur = nx;
            }
            let mut v16s = Vec::new();
            for _ in 0..24 {
                let r = vregs.len() as u32;
                vregs.push(RClass::V16);
                b0.insts.push(MInst::new(MOp::VMovB32).def(r).src(Src::Imm(2)));
                v16s.push(r);
            }
            for i in (1..33).step_by(2).chain(std::iter::once(32)) {
                let nx = vregs.len() as u32;
                vregs.push(RClass::V1);
                b0.insts.push(MInst::new(MOp::VAddU32).def(nx).srcreg(cur).srcreg(v4s[i]));
                cur = nx;
            }
            for &r in &v16s {
                let nx = vregs.len() as u32;
                vregs.push(RClass::V1);
                b0.insts.push(MInst::new(MOp::VAddU32).def(nx).srcreg(cur).srcreg(r));
                cur = nx;
            }
            b0.term = Term::Endpgm;
            let m = MFunction {
                name: "t_racompact_512_boundary".into(),
                args: Vec::new(),
                kernarg_size: 0,
                workgroup_size: 256,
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
                ra_compact: true,
                vopd: false,
                vopd_cnd: false,
                vopd_cnd_regions: Vec::new(),
                msb_group: false,
                mode2: false,
                ra_lru: true,
                agpr_pin: Default::default(),
                reg_hints: Default::default(),
            };
            let sc = allocate_with(&m, false).expect("scan succeeds");
            assert!(sc.max_v > 512, "precondition: scan exceeds 512 VGPRs (got {})", sc.max_v);
            let picked = allocate(&m).expect("racompact picks two-phase");
            assert!(picked.max_v <= 512, "picked max_v {} must fit 512-VGPR 256-thread budget", picked.max_v);
            check_workgroup_budget(&m, &picked).expect("picked allocation must pass launch budget check");
        });
    }

    #[test]
    fn reg_group_honoured_under_racompact_and_rotates_under_mode2() {
        crate::target::with_target(crate::target::by_name("gfx1250").unwrap(), || {
            let mut vregs = vec![RClass::V1]; // r0: address
            let mut b0 = Block::new(0);
            b0.insts.push(MInst::new(MOp::VMovB32).def(0).src(Src::Imm(0)));
            let mut windows = Vec::new();
            let mut loads = Vec::new();
            let acc = 1u32;
            vregs.push(RClass::V4); // r1: sink
            b0.insts.push(MInst::new(MOp::LdsReadB128).def(acc).srcreg(0));
            windows.push((acc, 2u8));
            let mut sum = 0u32;
            // Issue 4 short-lived V4 loads in group 2 (`v[512..767]`), each consumed immediately before the next load.
            for _ in 0..4 {
                let ld = vregs.len() as u32;
                vregs.push(RClass::V4);
                windows.push((ld, 2u8));
                loads.push(ld);
                b0.insts.push(MInst::new(MOp::LdsReadB128).def(ld).srcreg(0));
                let nx = vregs.len() as u32;
                vregs.push(RClass::V1);
                b0.insts.push(MInst::new(MOp::VAddU32).def(nx).srcreg(sum).srcreg(ld));
                sum = nx;
            }
            let fin = vregs.len() as u32;
            vregs.push(RClass::V1);
            b0.insts.push(MInst::new(MOp::VAddU32).def(fin).srcreg(sum).srcreg(acc));
            b0.term = Term::Endpgm;
            let m = MFunction {
                name: "t_reg_group_mode2_rotate".into(),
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
                ra_compact: true,
                vopd: false,
                vopd_cnd: false,
                vopd_cnd_regions: Vec::new(),
                msb_group: false,
                mode2: true,
                ra_lru: true,
                agpr_pin: Default::default(),
                reg_hints: RegHints { windows, ..Default::default() },
            };
            let a = allocate(&m).expect("reg_group + racompact + mode2 succeeds via two-phase");
            let mut phys_set = std::collections::BTreeSet::new();
            for &ld in &loads {
                let p = a.phys[ld as usize];
                assert!((512..=764).contains(&p), "load r{ld} at v{p} must sit in group 2 (v512..v767)");
                phys_set.insert(p);
            }
            assert_eq!(phys_set.len(), loads.len(), "mode2 cold rotation must avoid immediate slot reuse within group 2: {phys_set:?}");
        });
    }

    #[test]
    fn reg_group_compacts_when_cold_off_retry_crosses_occupancy_cliff() {
        crate::target::with_target(crate::target::by_name("gfx1250").unwrap(), || {
            let mut b0 = Block::new(0);
            let mut vregs = vec![RClass::V1];
            b0.insts.push(MInst::new(MOp::VMovB32).def(0).src(Src::Imm(0)));
            let mut windows = Vec::new();
            let mut prev = 0u32;
            // 48 sequential short-lived V8 tuples pinned to window 1 (`v256..v511`) on a 128-thread (`1` wave/SIMD) CTA:
            // cold rotation spreads across `v256..v511` (`max_v = 512` = 32 blocks -> 2 WGs/WGP), whereas `COLD_OFF` compacts window 1
            // to `v256..v263` (`max_v = 264` = 17 blocks -> 3 WGs/WGP > 2 WGs/WGP)!
            for _ in 0..48 {
                let r = vregs.len() as u32;
                vregs.push(RClass::V8);
                windows.push((r, 1u8));
                b0.insts.push(MInst::new(MOp::VWmmaF32_16x16x32Bf16Z).def(r).srcreg(0).srcreg(0));
                let next = vregs.len() as u32;
                vregs.push(RClass::V1);
                b0.insts.push(MInst::new(MOp::VAddU32).def(next).srcreg(prev).srcreg(r));
                prev = next;
            }
            b0.term = Term::Endpgm;
            let m = MFunction {
                name: "t_reg_group_cold_off_retry".into(),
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
                ra_compact: true,
                vopd: false,
                vopd_cnd: false,
                vopd_cnd_regions: Vec::new(),
                msb_group: false,
                mode2: true,
                ra_lru: true,
                agpr_pin: Default::default(),
                reg_hints: RegHints { windows, ..Default::default() },
            };
            let a = allocate(&m).expect("COLD_OFF retry must compact hard-window allocations across occupancy cliff");
            assert_eq!(
                wgs_per_wgp_1250(128, 0, a.max_v),
                3,
                "expected 3 WGs/WGP (`<= 336` VGPRs vs 512 = 2 WGs/WGP), got max_v={}",
                a.max_v
            );
            // Also verify `is_mem` (`LdsReadB128`, `va_gap >= 36` spreads across window 1 -> 2 WGs/WGP) compacts via `COLD_OFF` to `<= 272`:
            let mut m_mem = m;
            for inst in &mut m_mem.blocks[0].insts {
                if inst.op == MOp::VWmmaF32_16x16x32Bf16Z {
                    inst.op = MOp::LdsReadB128;
                    inst.srcs.truncate(1);
                }
            }
            let am = allocate(&m_mem).expect("COLD_OFF retry on memory defs");
            assert!(am.max_v <= 272, "expected COLD_OFF compact reuse in window 1 (`<= 272` VGPRs = 3 WGs/WGP), got {}", am.max_v);
        });
    }
}
