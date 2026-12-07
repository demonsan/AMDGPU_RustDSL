//! gfx1250 exact-mode verification (docs/gfx1250-plan.md): the author's waits and padding are checked, never changed. A forward dataflow
//! over the CFG tracks every outstanding operation per counter with the minimum number of same-counter operations issued after it on any
//! path (`younger`); a wait for `n` completes the operations with `younger >= n` on an in-order counter, every one only with `n = 0` on an
//! out-of-order one (or when more than one event class is pending on it). An instruction that depends on an operation still outstanding
//! is a violation.
//!
//! Counters (target-gfx1250.md section 4; LLVM SIInsertWaitcnts): LOADcnt (vector loads, atomics with return), STOREcnt, DScnt (LDS loads),
//! KMcnt (scalar loads, out of order), XCNT (translations of vector (in order) and scalar (out of order) memory operations: their address /
//! data registers may not be overwritten before), and, only while the wave's scheduling mode is the relaxed one (`SetSchedMode 2`; LLVM's
//! "expert scheduling mode 2"), the two dependencies the hardware then leaves to the program: `va_vdst` (a non-VALU instruction reading or
//! writing a VGPR an outstanding VALU writes, or writing one it reads; four VALU classes - XDL, TRANS, DP-MACC, other - complete out of order
//! with each other; a VOP3PX2 WMMA counts twice) and `vm_vsrc` (any instruction overwriting a VGPR an outstanding vector-memory / LDS
//! operation still reads; FLAT, LDS and other VMEM classes out of order with each other), waited with `s_wait_alu` (depctr va_vdst [15:12],
//! vm_vsrc [4:2]). A LOADcnt / STOREcnt / DScnt completion also completes that operation's translation and source reads.
//! The software hazards (hazards.rs: TRANS / WMMA co-execution, TDM drain) must already be satisfied by the author's instructions.

use crate::mir::*;
use crate::regalloc::Alloc;
use crate::sched::effects::{effects, Space, SCC, VCC};
use std::collections::BTreeMap;

#[derive(Clone, Copy, PartialEq, Eq, Debug, PartialOrd, Ord)]
enum Ctr {
    Load,
    Store,
    Async,
    Ds,
    Km,
    X,
    VaVdst,
    VmVsrc,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct RegBits([u64; 20]);

impl Default for RegBits {
    fn default() -> Self {
        Self([0; 20])
    }
}

impl RegBits {
    #[inline]
    fn set(&mut self, bit: usize) {
        if bit < 20 * 64 {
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
        for i in 0..20 {
            acc |= self.0[i] & o.0[i];
        }
        acc != 0
    }
    #[inline]
    fn or_assign(&mut self, o: &Self) {
        for i in 0..20 {
            self.0[i] |= o.0[i];
        }
    }
    #[inline]
    fn vgpr_only(&self) -> Self {
        let mut out = [0u64; 20];
        out[..17].copy_from_slice(&self.0[..17]);
        Self(out)
    }
}

/// One outstanding operation: (counter, the instruction that issued it). Value: (younger, event class, registers it writes, registers it
/// reads).
type Key = (Ctr, (usize, usize), u8);
#[derive(Clone, Copy, Debug, PartialEq)]
struct Item {
    younger: u32,
    /// younger operations of the same counter AND event class (in order with this one)
    same: u32,
    class: u8,
    dst: RegBits,
    src: RegBits,
}

#[derive(Clone, Debug, PartialEq, Default)]
struct State {
    items: BTreeMap<Key, Item>,
    /// the wave's scheduling mode (None: unknown, treated as relaxed)
    mode: Option<u8>,
    /// Union of `v.dst` over `Load | Ds | Km | VaVdst` items (conservative fast-reject for `reads.hits`).
    u_rd: RegBits,
    /// Union of `v.dst` (`Load | Ds | Km | VaVdst`) and `v.src` (`X | VaVdst | VmVsrc`) (conservative fast-reject for `writes.hits`).
    u_wr: RegBits,
}

impl State {
    #[inline]
    fn add_union(&mut self, c: Ctr, dst: &RegBits, src: &RegBits) {
        if matches!(c, Ctr::Load | Ctr::Ds | Ctr::Km | Ctr::VaVdst) {
            self.u_rd.or_assign(dst);
            self.u_wr.or_assign(dst);
        }
        if matches!(c, Ctr::X | Ctr::VaVdst | Ctr::VmVsrc) {
            self.u_wr.or_assign(src);
        }
    }
    fn rebuild_unions(&mut self) {
        self.u_rd = RegBits::default();
        self.u_wr = RegBits::default();
        for (k, v) in &self.items {
            if matches!(k.0, Ctr::Load | Ctr::Ds | Ctr::Km | Ctr::VaVdst) {
                self.u_rd.or_assign(&v.dst);
                self.u_wr.or_assign(&v.dst);
            }
            if matches!(k.0, Ctr::X | Ctr::VaVdst | Ctr::VmVsrc) {
                self.u_wr.or_assign(&v.src);
            }
        }
    }
}

fn keys(m: &MFunction, a: &Alloc, slots: &[u32]) -> RegBits {
    let mut out = RegBits::default();
    for &s in slots {
        if s == VCC {
            out.set(1279);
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
        let bit = if c.is_scalar() { 1088 + (p + off) as usize } else { (p + off) as usize };
        out.set(bit);
    }
    out
}

fn is_valu(op: MOp) -> bool {
    crate::op_attrs::attrs(op).mnemonic.starts_with("v_") && !matches!(op, MOp::VReadPhys)
}

/// The VALU event class (va_vdst ordering): 0 other, 1 TRANS, 2 XDL (WMMA).
fn valu_class(op: MOp) -> u8 {
    if super::hazards::wmma_windows(op).is_some() {
        2
    } else if crate::op_attrs::attrs(op).transcendental {
        1
    } else {
        0
    }
}

fn ctr_name(c: Ctr) -> &'static str {
    match c {
        Ctr::Load => "s_wait_loadcnt",
        Ctr::Store => "s_wait_storecnt",
        Ctr::Async => "s_wait_asynccnt",
        Ctr::Ds => "s_wait_dscnt",
        Ctr::Km => "s_wait_kmcnt",
        Ctr::X => "s_wait_xcnt",
        Ctr::VaVdst => "s_wait_alu va_vdst",
        Ctr::VmVsrc => "s_wait_alu vm_vsrc",
    }
}

/// No completion by counter saturation for va_vdst (`vm = false`) / vm_vsrc (`vm = true`): `AMDC_MODE2_NOSAT=1` (both) / `vm` (vm_vsrc only).
#[inline]
pub fn mode2_nosat(vm: bool) -> bool {
    if mode2_llvm() {
        return true;
    }
    if vm {
        crate::env_flags::get(|f| f.mode2_nosat_vm, || matches!(std::env::var("AMDC_MODE2_NOSAT").ok().as_deref(), Some("1" | "vm")))
    } else {
        crate::env_flags::get(|f| f.mode2_nosat_all, || std::env::var("AMDC_MODE2_NOSAT").ok().as_deref() == Some("1"))
    }
}

/// The public-LLVM mode-2 wait model (the default; `AMDC_MODE2_LLVM=0`: the former model, A/B only; SIInsertWaitcnts, expert mode): no completion by counter saturation (a dependency
/// is always waited for, the count capped at the counter's max - 1) and, while VALU operations of more than one event class (XDL / TRANS /
/// the rest) are outstanding, the va_vdst counter decrements out of order, so only a wait for 0 completes a VALU operation.
#[inline]
pub fn mode2_llvm() -> bool {
    crate::env_flags::get(|f| f.mode2_llvm, || std::env::var("AMDC_MODE2_LLVM").map_or(true, |v| v != "0"))
}

fn va_mixed(st: &State) -> bool {
    let mut cls = st.items.iter().filter(|(k, _)| k.0 == Ctr::VaVdst).map(|(_, v)| v.class);
    match cls.next() {
        Some(c0) => cls.any(|c| c != c0),
        None => false,
    }
}

/// A wait for `n` on counter `c`.
fn wait(st: &mut State, c: Ctr, n: u32) {
    let ooo = matches!(c, Ctr::Km) || (c == Ctr::X && st.items.iter().any(|(k, _)| k.0 == Ctr::X && k.2 == 1)) || (c == Ctr::VaVdst && mode2_llvm() && va_mixed(st));
    let done: Vec<Key> = st.items.iter().filter(|(k, v)| k.0 == c && (n == 0 || (!ooo && v.same >= n))).map(|(k, _)| *k).collect();
    if done.is_empty() {
        return;
    }
    let also_x_vm = matches!(c, Ctr::Load | Ctr::Store | Ctr::Async | Ctr::Ds);
    for k in done {
        st.items.remove(&k);
        if also_x_vm {
            for cls in 0..=2u8 {
                st.items.remove(&(Ctr::VmVsrc, k.1, cls));
            }
            for cls in 0..=1u8 {
                st.items.remove(&(Ctr::X, k.1, cls));
            }
        }
    }
    st.rebuild_unions();
}

fn issue(st: &mut State, c: Ctr, at: (usize, usize), class: u8, dst: RegBits, src: RegBits, weight: u32) {
    for (k, v) in st.items.iter_mut() {
        if k.0 == c {
            v.younger = (v.younger + weight).min(64);
            if v.class == class {
                v.same = (v.same + weight).min(64);
            }
        }
    }
    let max = match c {
        Ctr::VaVdst => 15,
        Ctr::VmVsrc => 7,
        Ctr::Load | Ctr::Store | Ctr::Async | Ctr::Ds => 63,
        Ctr::X if class == 0 => 63,
        _ => u32::MAX,
    };
    let nosat = mode2_nosat(c == Ctr::VmVsrc) && matches!(c, Ctr::VaVdst | Ctr::VmVsrc);
    let mut evicted = false;
    if !nosat {
        let before = st.items.len();
        st.items.retain(|kk, v| !(kk.0 == c && v.class == class && v.same >= max));
        evicted = st.items.len() != before;
    }
    let k = (c, at, class);
    let replaced = st.items.insert(k, Item { younger: 0, same: 0, class, dst, src }).is_some();
    if evicted || replaced {
        st.rebuild_unions();
    } else {
        st.add_union(c, &dst, &src);
    }
}

fn merge(a: &State, b: &State) -> State {
    let mut r = a.clone();
    for (k, v) in &b.items {
        match r.items.get_mut(k) {
            Some(x) => {
                x.younger = x.younger.min(v.younger);
                x.same = x.same.min(v.same);
            }
            None => {
                r.items.insert(*k, *v);
                r.add_union(k.0, &v.dst, &v.src);
            }
        }
    }
    r.mode = match (a.mode, b.mode) {
        (Some(x), Some(y)) if x == y => Some(x),
        _ => None,
    };
    r
}

/// The violations of the author's waits (one message per missing wait: block, instruction, counter, the operation it depends on).
/// (statement, is a software-hazard finding, message).
pub fn verify(m: &MFunction, a: &Alloc) -> Vec<(u32, bool, String)> {
    verify_mode(m, a, 0)
}

/// `verify` with the wave's scheduling mode at entry `mode0` (a kernel that sets it itself overrides it).
pub fn verify_mode(m: &MFunction, a: &Alloc, mode0: u8) -> Vec<(u32, bool, String)> {
    verify_mode_pairs(m, a, mode0, &std::collections::HashSet::new())
}

#[derive(Clone, Copy)]
enum PreKind {
    WaitCtr(Option<Ctr>, u32),
    WaitAlu(u32, u32),
    SetMode(u8),
    Op {
        reads: RegBits,
        writes: RegBits,
        vsrc: RegBits,
        vdst: RegBits,
        valu: bool,
        val_class: u8,
        val_w: u32,
        my_load: Option<Ctr>,
        smem: bool,
        is_async: bool,
        mem_space: Option<(Space, bool, u8)>,
    },
}

fn predecode_mir(m: &MFunction, a: &Alloc, pair_second: Option<&std::collections::HashSet<(usize, usize)>>, orig: Option<&[Vec<Option<usize>>]>) -> Vec<Vec<PreKind>> {
    m.blocks
        .iter()
        .enumerate()
        .map(|(bi, b)| {
            b.insts
                .iter()
                .enumerate()
                .map(|(ii, inst)| match inst.op {
                    MOp::SWaitCtr => {
                        let c = match inst.imm >> 8 {
                            0 => Some(Ctr::Load),
                            1 => Some(Ctr::Store),
                            2 => Some(Ctr::Ds),
                            3 => Some(Ctr::Km),
                            4 => Some(Ctr::X),
                            5 => Some(Ctr::Async),
                            _ => None,
                        };
                        PreKind::WaitCtr(c, (inst.imm & 0xff) as u32)
                    }
                    MOp::SWaitAlu => {
                        let d = inst.imm as u32;
                        PreKind::WaitAlu((d >> 12) & 0xf, (d >> 2) & 0x7)
                    }
                    MOp::SSetSchedMode => PreKind::SetMode(inst.imm as u8),
                    _ => {
                        let e = effects(m, inst);
                        let reads = keys(m, a, &e.reads);
                        let writes = keys(m, a, &e.writes);
                        let vsrc = reads.vgpr_only();
                        let vdst = writes.vgpr_only();
                        let valu = is_valu(inst.op);
                        let second = if let Some(ps) = pair_second {
                            ps.contains(&(bi, ii))
                        } else if let Some(or) = orig {
                            or[bi].get(ii).copied().flatten().map_or(false, |o| super::vopd::is_second(bi, o))
                        } else {
                            false
                        };
                        let val_w = if second { 0 } else if inst.op.is_wmma_scaled() { 2 } else { 1 };
                        let my_load = if e.smem || e.writes.is_empty() {
                            None
                        } else {
                            e.mem.as_ref().map(|ma| match ma.space {
                                Space::Global => Ctr::Load,
                                Space::Lds => Ctr::Ds,
                            })
                        };
                        let mem_space = e.mem.as_ref().map(|ma| {
                            let cls = match ma.space {
                                Space::Global => if crate::op_attrs::attrs(inst.op).mnemonic.starts_with("buffer") { 2 } else { 0 },
                                Space::Lds => 1,
                            };
                            (ma.space, !e.writes.is_empty(), cls)
                        });
                        PreKind::Op {
                            reads,
                            writes,
                            vsrc,
                            vdst,
                            valu,
                            val_class: if valu { valu_class(inst.op) } else { 0 },
                            val_w,
                            my_load,
                            smem: e.smem,
                            is_async: matches!(inst.op, MOp::GlobalLoadAsyncLds | MOp::GlobalStoreAsyncLds),
                            mem_space,
                        }
                    }
                })
                .collect()
        })
        .collect()
}

/// `verify_mode` where the instructions at `pair_second` (block, index) are the second component of a VOPD pair: the pair issues as ONE
/// VALU instruction, so it adds one (not two) to the younger-operation counts.
pub fn verify_mode_pairs(m: &MFunction, a: &Alloc, mode0: u8, pair_second: &std::collections::HashSet<(usize, usize)>) -> Vec<(u32, bool, String)> {
    let n = m.blocks.len();
    let idx: std::collections::HashMap<u32, usize> = m.blocks.iter().enumerate().map(|(i, b)| (b.label, i)).collect();
    let succ: Vec<Vec<usize>> = m
        .blocks
        .iter()
        .map(|b| match &b.term {
            Term::Goto(t) => vec![idx[t]],
            Term::CondGoto { target, fall, .. } => vec![idx[target], idx[fall]],
            Term::Endpgm => vec![],
        })
        .collect();
    let pre = predecode_mir(m, a, Some(pair_second), None);
    let xn = super::xnack();
    let mut role_succs: Vec<Vec<Vec<usize>>> = match crate::roles::role_cfg(m, &succ) {
        Some(rc) => rc.succs,
        None => vec![succ.clone()],
    };
    role_succs.sort();
    role_succs.dedup();
    let mut errs: BTreeMap<(usize, usize, Ctr), (u32, bool, String)> = BTreeMap::new();
    for succ in &role_succs {
        let mut entry: Vec<Option<State>> = vec![None; n];
        entry[0] = Some(State { mode: Some(mode0), ..Default::default() });
        let mut dirty = vec![false; n];
        let mut q = std::collections::VecDeque::new();
        dirty[0] = true;
        q.push_back(0usize);
        let mut visits = 0usize;
        let max_visits = n.saturating_mul(200).max(200);
        while let Some(bi) = q.pop_front() {
            dirty[bi] = false;
            visits += 1;
            if visits > max_visits {
                break;
            }
            let Some(mut st) = entry[bi].clone() else { continue };
            for (ii, pk) in pre[bi].iter().enumerate() {
                match *pk {
                    PreKind::WaitCtr(c, cnt) => {
                        if let Some(c) = c {
                            wait(&mut st, c, cnt);
                        }
                    }
                    PreKind::WaitAlu(vd, vm) => {
                        wait(&mut st, Ctr::VaVdst, vd);
                        wait(&mut st, Ctr::VmVsrc, vm);
                    }
                    PreKind::SetMode(md) => {
                        st.mode = Some(md);
                    }
                    PreKind::Op { ref reads, ref writes, ref vsrc, ref vdst, valu, val_class, val_w, my_load, smem, is_async, mem_space } => {
                        if reads.hits(&st.u_rd) || writes.hits(&st.u_wr) {
                            let relaxed = st.mode != Some(0);
                            for (k, v) in &st.items {
                                let dep = match k.0 {
                                    Ctr::Load | Ctr::Ds => reads.hits(&v.dst) || (writes.hits(&v.dst) && my_load != Some(k.0)),
                                    Ctr::Km => reads.hits(&v.dst) || writes.hits(&v.dst),
                                    Ctr::Store | Ctr::Async => false,
                                    Ctr::X => writes.hits(&v.src),
                                    Ctr::VaVdst => relaxed && !valu && (reads.hits(&v.dst) || writes.hits(&v.dst) || writes.hits(&v.src)),
                                    Ctr::VmVsrc => relaxed && writes.hits(&v.src),
                                };
                                if dep {
                                    let inst = &m.blocks[bi].insts[ii];
                                    let (pb, pi) = k.1;
                                    errs.entry((bi, ii, k.0)).or_insert((
                                        inst.stmt,
                                        false,
                                        format!(
                                            "block {} instruction {ii} (`{}`): needs {} for the operation at block {} instruction {pi} (`{}`){}",
                                            m.blocks[bi].label,
                                            crate::op_attrs::attrs(inst.op).mnemonic,
                                            ctr_name(k.0),
                                            m.blocks[pb].label,
                                            crate::op_attrs::attrs(m.blocks[pb].insts[pi].op).mnemonic,
                                            if matches!(k.0, Ctr::VaVdst | Ctr::VmVsrc) { " (relaxed scheduling mode)" } else { "" }
                                        ),
                                    ));
                                }
                            }
                        }
                        let at = (bi, ii);
                        if smem {
                            issue(&mut st, Ctr::Km, at, 0, *writes, *reads, 1);
                            if xn {
                                issue(&mut st, Ctr::X, at, 1, RegBits::default(), *reads, 1);
                            }
                        } else if let Some((space, has_wr, cls)) = mem_space {
                            match space {
                                Space::Global => {
                                    let c = if has_wr { Ctr::Load } else { Ctr::Store };
                                    issue(&mut st, c, at, 0, *writes, *reads, 1);
                                    if xn {
                                        issue(&mut st, Ctr::X, at, 0, RegBits::default(), *reads, 1);
                                    }
                                    issue(&mut st, Ctr::VmVsrc, at, cls, RegBits::default(), *vsrc, 1);
                                }
                                Space::Lds => {
                                    issue(&mut st, Ctr::Ds, at, 0, *writes, *reads, 1);
                                    issue(&mut st, Ctr::VmVsrc, at, cls, RegBits::default(), *vsrc, 1);
                                }
                            }
                        } else if is_async {
                            issue(&mut st, Ctr::Async, at, 0, RegBits::default(), *reads, 1);
                            if xn {
                                issue(&mut st, Ctr::X, at, 0, RegBits::default(), *reads, 1);
                            }
                            issue(&mut st, Ctr::VmVsrc, at, 0, RegBits::default(), *vsrc, 1);
                        } else if valu && (!vdst.is_empty() || !vsrc.is_empty()) {
                            issue(&mut st, Ctr::VaVdst, at, val_class, *vdst, *vsrc, val_w);
                        }
                    }
                }
            }
            for &s in &succ[bi] {
                let merged = match &entry[s] {
                    None => st.clone(),
                    Some(x) => merge(x, &st),
                };
                if entry[s].as_ref() != Some(&merged) {
                    entry[s] = Some(merged);
                    if !dirty[s] {
                        dirty[s] = true;
                        q.push_back(s);
                    }
                }
            }
        }
    }
    let mut out: Vec<(u32, bool, String)> = errs.into_values().collect();
    // the software hazards: the author's instructions must already satisfy them
    let hz = super::hazards::plan(m, a);
    let mut hk: Vec<_> = hz.before.iter().collect();
    hk.sort_by_key(|x| x.0);
    for ((bi, ii), lines) in hk {
        let inst = &m.blocks[*bi].insts[*ii];
        out.push((inst.stmt, true, format!("block {} instruction {ii} (`{}`): missing `{}` (gfx1250 software hazard, docs/gfx1250-hazards.md)", m.blocks[*bi].label, crate::op_attrs::attrs(inst.op).mnemonic, lines.join("; "))));
    }
    out
}

/// The default `s_wait_alu` operand: every depctr field "no wait" (llvm-mc: `s_wait_alu depctr_va_vdst(3)` = 0x3f9f).
pub const DEPCTR_DEFAULT: u32 = 0xff9f;

/// The depctr operand waiting for va_vdst <= `vd` and vm_vsrc <= `vm` (15 / 7: no wait on that field).
pub fn depctr(vd: u32, vm: u32) -> u32 {
    (DEPCTR_DEFAULT & !(0xf << 12) & !(0x7 << 2)) | (vd.min(15) << 12) | (vm.min(7) << 2)
}

thread_local! {
    /// test hook: drop the k-th planned `s_wait_alu` (mutation tests: the independent check must then reject the kernel)
    static MODE2_DROP: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// Runs `g` with the `k`-th planned mode-2 wait dropped (a mutation test hook).
#[doc(hidden)]
pub fn with_mode2_drop<R>(k: usize, g: impl FnOnce() -> R) -> R {
    MODE2_DROP.with(|c| c.set(Some(k)));
    let r = g();
    MODE2_DROP.with(|c| c.set(None));
    r
}

/// The MIR with the gfx1250 wait plan's lines in place (as SWaitCtr instructions) and, per instruction of the new list, the original
/// (block, index) it came from (None: an inserted wait).
fn with_plan(m: &MFunction, plan: &super::waits::Plan) -> (MFunction, Vec<Vec<Option<usize>>>) {
    let wait_of = |line: &str| -> Option<MInst> {
        let (mn, n) = line.trim().split_once(' ')?;
        let n = u32::from_str_radix(n.trim().trim_start_matches("0x"), 16).ok()? as i64;
        let c = match mn {
            "s_wait_loadcnt" => 0,
            "s_wait_storecnt" => 1,
            "s_wait_dscnt" => 2,
            "s_wait_kmcnt" => 3,
            "s_wait_xcnt" => 4,
            "s_wait_asynccnt" => 5,
            _ => return None,
        };
        Some(MInst::new(MOp::SWaitCtr).imm((c << 8) | n))
    };
    let mut m2 = m.clone();
    let mut orig: Vec<Vec<Option<usize>>> = Vec::new();
    for (bi, b) in m2.blocks.iter_mut().enumerate() {
        let mut out = Vec::with_capacity(b.insts.len());
        let mut o = Vec::with_capacity(b.insts.len());
        for (ii, inst) in b.insts.iter().enumerate() {
            for l in plan.before.get(&(bi, ii)).into_iter().flatten() {
                if let Some(w) = wait_of(l) {
                    out.push(w);
                    o.push(None);
                }
            }
            match plan.replace.get(&(bi, ii)) {
                Some(ls) => {
                    for l in ls {
                        if let Some(w) = wait_of(l) {
                            out.push(w);
                            o.push(None);
                        }
                    }
                }
                None => {
                    out.push(inst.clone());
                    o.push(Some(ii));
                }
            }
        }
        for l in plan.end.get(&bi).into_iter().flatten() {
            if let Some(w) = wait_of(l) {
                out.push(w);
                o.push(None);
            }
        }
        b.insts = out;
        orig.push(o);
    }
    (m2, orig)
}

/// MODE 2 (the relaxed scheduling mode, LLVM's expert scheduling mode 2) for the compiler's own code: the `s_wait_alu` waits the program
/// then owns (va_vdst: a non-VALU instruction touching a VGPR an outstanding VALU writes, or writing one it reads; vm_vsrc: overwriting a
/// VGPR an outstanding vector-memory / LDS operation reads), with the smallest counts that complete the needed operations (va_vdst <= the
/// number of younger VALU operations when one event class is pending, else 0; the counters' saturation as in `issue`), from the same
/// dataflow over the CFG as the verifier, iterated to a fixpoint over loops. Returns, per original (block, instruction), the depctr operand
/// of the `s_wait_alu` to emit before it; the result is then CHECKED by `verify_mode(.., 2)` on the code with every wait in place (an
/// unsound plan is an error, never emitted).
pub fn mode2_plan(m: &MFunction, a: &Alloc, plan: &super::waits::Plan) -> Result<std::collections::HashMap<(usize, usize), u32>, Vec<String>> {
    let (m2, orig) = with_plan(m, plan);
    let n = m2.blocks.len();
    let idx: std::collections::HashMap<u32, usize> = m2.blocks.iter().enumerate().map(|(i, b)| (b.label, i)).collect();
    let succ: Vec<Vec<usize>> = m2
        .blocks
        .iter()
        .map(|b| match &b.term {
            Term::Goto(t) => vec![idx[t]],
            Term::CondGoto { target, fall, .. } => vec![idx[target], idx[fall]],
            Term::Endpgm => vec![],
        })
        .collect();
    let pre = predecode_mir(&m2, a, None, Some(&orig));
    let xn = super::xnack();
    let m2_llvm = mode2_llvm();
    let ns_va = mode2_nosat(false);
    let ns_vm = mode2_nosat(true);
    let m2_why = crate::env_flags::get(|f| f.mode2_why, || std::env::var_os("AMDC_MODE2_WHY").is_some());
    // the waits (block, index in m2) -> (va_vdst, vm_vsrc); only ever lowered
    let mut need: std::collections::BTreeMap<(usize, usize), (u32, u32)> = std::collections::BTreeMap::new();
    let mut entry: Vec<Option<State>> = vec![None; n];
    entry[0] = Some(State { mode: Some(2), ..Default::default() });
    for _round in 0..400 {
        let mut changed = false;
        for bi in 0..n {
            let Some(mut st) = entry[bi].clone() else { continue };
            for (ii, pk) in pre[bi].iter().enumerate() {
                match *pk {
                    PreKind::WaitCtr(c, cnt) => {
                        if let Some(c) = c {
                            wait(&mut st, c, cnt);
                        }
                    }
                    PreKind::WaitAlu(vd, vm) => {
                        wait(&mut st, Ctr::VaVdst, vd);
                        wait(&mut st, Ctr::VmVsrc, vm);
                    }
                    PreKind::SetMode(md) => {
                        st.mode = Some(md);
                    }
                    PreKind::Op { ref reads, ref writes, ref vsrc, ref vdst, valu, val_class, val_w, smem, is_async, mem_space, .. } => {
                        let relaxed = st.mode != Some(0);
                        let mut vd = 15u32;
                        let mut vm = 7u32;
                        if relaxed && ((!valu && reads.hits(&st.u_rd)) || writes.hits(&st.u_wr)) {
                            let mixed = m2_llvm && va_mixed(&st);
                            for c in [Ctr::VaVdst, Ctr::VmVsrc] {
                                for (k, v) in st.items.iter().filter(|(k, _)| k.0 == c) {
                                    let dep = match c {
                                        Ctr::VaVdst => !valu && (reads.hits(&v.dst) || writes.hits(&v.dst) || writes.hits(&v.src)),
                                        _ => writes.hits(&v.src),
                                    };
                                    if dep {
                                        if m2_why && c == Ctr::VmVsrc {
                                            let inst = &m2.blocks[bi].insts[ii];
                                            let src = &m2.blocks[k.1 .0].insts[k.1 .1];
                                            eprintln!("MODE2-WHY vm_vsrc: b{bi}.{ii} {:?} -> b{}.{} {:?}", inst.op, k.1 .0, k.1 .1, src.op);
                                        }
                                        let cnt = if c == Ctr::VaVdst && mixed {
                                            0
                                        } else if if c == Ctr::VmVsrc { ns_vm } else { ns_va } {
                                            v.same.min(if c == Ctr::VaVdst { 14 } else { 6 })
                                        } else {
                                            v.same
                                        };
                                        if c == Ctr::VaVdst {
                                            vd = vd.min(cnt);
                                        } else {
                                            vm = vm.min(cnt);
                                        }
                                    }
                                }
                            }
                        }
                        if vd < 15 || vm < 7 {
                            let e2 = need.entry((bi, ii)).or_insert((15, 7));
                            if vd < e2.0 || vm < e2.1 {
                                e2.0 = e2.0.min(vd);
                                e2.1 = e2.1.min(vm);
                                changed = true;
                            }
                        }
                        if let Some(&(pv, pm)) = need.get(&(bi, ii)) {
                            wait(&mut st, Ctr::VaVdst, pv);
                            wait(&mut st, Ctr::VmVsrc, pm);
                        }
                        let at = (bi, ii);
                        if smem {
                            issue(&mut st, Ctr::Km, at, 0, *writes, *reads, 1);
                            if xn {
                                issue(&mut st, Ctr::X, at, 1, RegBits::default(), *reads, 1);
                            }
                        } else if let Some((space, has_wr, cls)) = mem_space {
                            match space {
                                Space::Global => {
                                    let c = if has_wr { Ctr::Load } else { Ctr::Store };
                                    issue(&mut st, c, at, 0, *writes, *reads, 1);
                                    if xn {
                                        issue(&mut st, Ctr::X, at, 0, RegBits::default(), *reads, 1);
                                    }
                                    issue(&mut st, Ctr::VmVsrc, at, cls, RegBits::default(), *vsrc, 1);
                                }
                                Space::Lds => {
                                    issue(&mut st, Ctr::Ds, at, 0, *writes, *reads, 1);
                                    issue(&mut st, Ctr::VmVsrc, at, cls, RegBits::default(), *vsrc, 1);
                                }
                            }
                        } else if is_async {
                            issue(&mut st, Ctr::Async, at, 0, RegBits::default(), *reads, 1);
                            if xn {
                                issue(&mut st, Ctr::X, at, 0, RegBits::default(), *reads, 1);
                            }
                            issue(&mut st, Ctr::VmVsrc, at, 0, RegBits::default(), *vsrc, 1);
                        } else if valu && (!vdst.is_empty() || !vsrc.is_empty()) {
                            issue(&mut st, Ctr::VaVdst, at, val_class, *vdst, *vsrc, val_w);
                        }
                    }
                }
            }
            for &s in &succ[bi] {
                let merged = match &entry[s] {
                    None => st.clone(),
                    Some(x) => merge(x, &st),
                };
                if entry[s].as_ref() != Some(&merged) {
                    entry[s] = Some(merged);
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    // the waits back on the original instructions (an inserted memory wait is never a consumer: no entry there)
    let drop = MODE2_DROP.with(|c| c.get());
    let mut out: std::collections::HashMap<(usize, usize), u32> = std::collections::HashMap::new();
    for (k, ((bi, ii), (vd, vm))) in need.iter().enumerate() {
        if drop == Some(k) {
            continue;
        }
        if let Some(Some(o)) = orig.get(*bi).and_then(|v| v.get(*ii)) {
            out.insert((*bi, *o), depctr(*vd, *vm));
        }
    }
    // the independent check: the code with every wait in place, in mode 2 from the entry
    let mut m3 = m2.clone();
    let mut seconds: std::collections::HashSet<(usize, usize)> = std::collections::HashSet::new();
    for (bi, b) in m3.blocks.iter_mut().enumerate() {
        let mut v = Vec::with_capacity(b.insts.len() + 8);
        for (ii, inst) in b.insts.iter().enumerate() {
            if let Some(Some(o)) = orig[bi].get(ii) {
                if let Some(&d) = out.get(&(bi, *o)) {
                    let mut w = MInst::new(MOp::SWaitAlu).imm(d as i64);
                    w.stmt = inst.stmt;
                    v.push(w);
                }
                if super::vopd::is_second(bi, *o) {
                    seconds.insert((bi, v.len()));
                }
            }
            v.push(inst.clone());
        }
        b.insts = v;
    }
    let errs: Vec<String> = verify_mode_pairs(&m3, a, 2, &seconds).into_iter().filter(|(_, hz, _)| !hz).map(|(_, _, msg)| msg).collect();
    if errs.is_empty() {
        Ok(out)
    } else {
        Err(errs)
    }
}

/// The compiler's own waits checked independently (non-exact gfx1250): the MIR with the gfx1250 wait plan's lines (waits.rs: the gfx950
/// pass's waits converted to split counters, the XCNT waits) put in place of / before the instructions, then the same dataflow as for an
/// exact kernel. The shared wait pass and its verifier share one counter model; this check uses the gfx1250 counters directly, so a wait the
/// shared model drops (e.g. an operation it believes complete by a counter range the target does not have) is an error, not wrong data.
pub fn verify_planned(m: &MFunction, a: &Alloc, plan: &super::waits::Plan) -> Vec<String> {
    let wait_of = |line: &str| -> Option<MInst> {
        let (mn, n) = line.trim().split_once(' ')?;
        let n = u32::from_str_radix(n.trim().trim_start_matches("0x"), 16).ok()? as i64;
        let c = match mn {
            "s_wait_loadcnt" => 0,
            "s_wait_storecnt" => 1,
            "s_wait_dscnt" => 2,
            "s_wait_kmcnt" => 3,
            "s_wait_xcnt" => 4,
            "s_wait_asynccnt" => 5,
            _ => return None,
        };
        Some(MInst::new(MOp::SWaitCtr).imm((c << 8) | n))
    };
    let mut m2 = m.clone();
    // (a kernel in the relaxed mode with the compiler's mode-2 plan - an exact kernel whose waits are released keeps the author's mode
    // write in its code: the VALU -> memory obligations of mode 2 are checked by `mode2_plan` itself, this check covers the counters)
    let mode2_planned = super::mode2_enabled(m);
    for (bi, b) in m2.blocks.iter_mut().enumerate() {
        if mode2_planned {
            b.insts.retain(|i| i.op != MOp::SSetSchedMode);
        }
        let mut out = Vec::with_capacity(b.insts.len());
        for (ii, inst) in b.insts.iter().enumerate() {
            for l in plan.before.get(&(bi, ii)).into_iter().flatten() {
                out.extend(wait_of(l).map(|mut w| {
                    w.stmt = inst.stmt;
                    w
                }));
            }
            match plan.replace.get(&(bi, ii)) {
                Some(ls) => {
                    for l in ls {
                        out.extend(wait_of(l).map(|mut w| {
                            w.stmt = inst.stmt;
                            w
                        }));
                    }
                }
                None => out.push(inst.clone()),
            }
        }
        for l in plan.end.get(&bi).into_iter().flatten() {
            out.extend(wait_of(l));
        }
        b.insts = out;
    }
    // the instructions moved; the allocation is per value, so it still applies
    // (debug, `AMDC_MODE2_SITES`: the dependencies the relaxed scheduling mode would leave to software in this code, for the mode-2 probe)
    if std::env::var("AMDC_MODE2_SITES").map_or(false, |v| !v.is_empty()) {
        let mut hist: BTreeMap<String, usize> = BTreeMap::new();
        for (_, hz, msg) in verify_mode(&m2, a, 2) {
            if hz || !msg.contains("relaxed") {
                continue;
            }
            // "... (`consumer`): needs <ctr> for the operation at ... (`producer`) ..."
            let q: Vec<&str> = msg.split('`').collect();
            let ctr = if msg.contains("va_vdst") { "va_vdst" } else { "vm_vsrc" };
            if q.len() >= 4 {
                *hist.entry(format!("{ctr}: {} -> {}", q[3], q[1])).or_insert(0) += 1;
            }
        }
        for (k, n) in hist {
            eprintln!("MODE2-SITE {n:5} {k}");
        }
    }
    verify(&m2, a).into_iter().filter(|(_, hazard, _)| !hazard).map(|(_, _, msg)| msg).collect()
}

#[cfg(test)]
mod release_tests {
    use amdgpu_dsl::{DType, Ext, FnBuilder, MemTy, Op, Opnd};

    fn lds_kernel() -> amdgpu_dsl::Function {
        let mut b = FnBuilder::new("wait_check_probe", 64);
        b.arg("out", DType::Ptr, 0, 8);
        b.arg_tensor("out", Ext::c(64 * 4));
        b.lds(256);
        let po = b.let_(Op::KernargPtr { offset: 0 });
        let tid = b.let_(Op::WorkitemId);
        let a = b.bind_i32(amdgpu_dsl::ev(tid) * 4);
        b.store_lds_b32(a, tid);
        b.barrier();
        let v = b.load_lds_b32(a);
        let w = b.bind_i32(amdgpu_dsl::ev(v) + 1);
        let q = b.let_(Op::PtrAdd { base: Opnd::Val(po), byte_off: Opnd::Val(a) });
        b.store_global(q, 0, w, MemTy::B32, false);
        b.finish()
    }

    /// The independent wait check (`verify_planned`) catches a DS load whose use is not waited: the plan of a small kernel with its
    /// `s_wait_dscnt` removed (the form the released-waits miscompile of the f4ps replica had: every DS load -> use unwaited).
    #[test]
    fn verify_planned_catches_a_missing_dscnt() {
        let t = amdgpu_target::by_name("gfx1250").unwrap();
        crate::target::with_target(t, || {
            let f = lds_kernel();
            let (m, a) = crate::lower_and_allocate(&f).expect("compiles");
            let plan = super::super::waits::plan(&m, &a);
            assert!(super::verify_planned(&m, &a, &plan).is_empty(), "the compiler's own plan is complete");
            let mut bad = plan;
            let mut removed = 0;
            for v in bad.before.values_mut().chain(bad.replace.values_mut()).chain(bad.end.values_mut()) {
                let n = v.len();
                v.retain(|l| !l.trim_start().starts_with("s_wait_dscnt"));
                removed += n - v.len();
            }
            assert!(removed > 0, "the plan waits for the LDS load");
            assert!(!super::verify_planned(&m, &a, &bad).is_empty(), "a DS load used without its wait must be reported");
        });
    }
}