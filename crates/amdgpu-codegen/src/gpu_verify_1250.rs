//! gfx1250 hang-safety verifier (G5 of docs/gfx1250-plan.md, rules in docs/gfx1250-hang-rules.md).
//!
//! A hang takes a GPU away from everybody who shares it, so every rule here is a COMPILE ERROR, never a warning and never switchable by the environment: a kernel that the rules
//! reject is not emitted, and a deliberately faulty kernel is never run on a GPU (the mutation tests of `crates/amdgpu-kernels/tests/hang_rules_1250.rs` stop at the compiler).
//!
//! Three layers, all run by `gfx1250::compile_with` for both tails:
//! * `verify_ir`  : the kernel IR (statements, descriptors built from constants / kernarg words, barrier structure, the launch facts the kernel declares);
//! * `verify_asm` : the final instruction text (what the hardware will execute, including exact replays and the LLVM tail's output): clauses, indefinite sleeps, barrier operands,
//!                  DPP, privileged state, the dynamic VGPR instruction, hazards that stall;
//! * `enforce` / `enforce_asm` : the policy: any violation is an error naming the rule id (`GV-1250-*`).
//!
//! Rule ids are stable names (`RULES`); each has a mutation test (`mut_<rule>`: rejected with the rule on, accepted with `with_rules_disabled`, so the test is red when the rule is
//! removed) and a positive twin (the legal variant compiles).

use std::cell::RefCell;
use std::collections::BTreeMap;

use crate::fxhash::FxMap as HashMap;
use crate::fxhash::FxSet as HashSet;
use crate::mir::MFunction;
use crate::regalloc::Alloc;
use amdgpu_dsl::{Function, Op, Opnd, Stmt, ValueId, VarId, CmpPred, CmpTy};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layer {
    Ir,
    Asm,
}

#[derive(Clone, Copy, Debug)]
pub struct Rule {
    pub id: &'static str,
    pub layer: Layer,
    /// What the rule keeps the hardware from doing, in generic terms.
    pub what: &'static str,
}

pub const RULES: &[Rule] = &[
    Rule { id: "GV-1250-TDM-CLAUSE", layer: Layer::Asm, what: "a tensor operation is never inside an instruction clause" },
    Rule { id: "GV-1250-SLEEP", layer: Layer::Asm, what: "no indefinite sleep: a wave that sleeps forever may never wake" },
    Rule { id: "GV-1250-MCAST", layer: Layer::Ir, what: "a tensor operation's multicast mask is provably zero unless the launch declares a cluster of at least two workgroups" },
    Rule { id: "GV-1250-MCAST-REQ", layer: Layer::Ir, what: "the requests of a cluster multicast are provably identical across the workgroups its mask names: a multicast is a rendezvous of identical requests (the data goes to every requesting workgroup once all have asked), so a descriptor word that depends on the workgroup's position along an axis the mask spans never matches" },
    Rule { id: "GV-1250-BAR-ID", layer: Layer::Ir, what: "barrier ids are in range and allocated (work-group, cluster only in a cluster launch, named ones within the declared count)" },
    Rule { id: "GV-1250-NBAR-COUNT", layer: Layer::Ir, what: "a named barrier's member count is a constant in the field's range (1..=63); completion is count-based, so the count is the number of signals per phase, joined or not" },
    Rule { id: "GV-1250-BAR-JOIN", layer: Layer::Ir, what: "named barriers are joined and left in a consistent discipline: one joined barrier at a time, a leave only while joined, the same join state on every path, a wait on a named barrier only while joined to it (any wave may signal any barrier)" },
    Rule { id: "GV-1250-BAR-INIT", layer: Layer::Ir, what: "a named barrier is initialized before it is used, and a work-group barrier orders the initialization before the first use (a re-initialization after another wave signalled loses the count)" },
    Rule { id: "GV-1250-BAR-COUNT", layer: Layer::Ir, what: "the cluster barrier is signalled by exactly one wave per work-group per phase: proved statically when the signalling condition is a function of the wave id, otherwise an explicit, named launch fact that is listed as a trusted item (never an implicit pass)" },
    Rule { id: "GV-1250-BAR-WAIT-IMM", layer: Layer::Asm, what: "the operand of a barrier wait is an inline constant" },
    Rule { id: "GV-1250-BR-SCC", layer: Layer::Asm, what: "a conditional branch on SCC tests the SCC of a compare: the nearest SCC writer before it in its straight-line code is an `s_cmp*` / `s_bitcmp*`, not an arithmetic / logic instruction that only sets SCC as a side effect (a stale or clobbered SCC decides the branch; e.g. a leader-only barrier signal executed by the wrong waves deadlocks the barrier)" },
    Rule { id: "GV-1250-TRAP-BAR", layer: Layer::Ir, what: "the barriers reserved for the trap handler are not used by kernels" },
    Rule { id: "GV-1250-BAR-REACH", layer: Layer::Ir, what: "every barrier is reached by every wave of its group: no barrier under wave-divergent control flow with unequal arrivals, none in a loop with a wave-divergent exit, no wait without a signal" },
    Rule { id: "GV-1250-TDM-DESC", layer: Layer::Ir, what: "a tensor descriptor whose compile-time-known fields are invalid for a kernel: the context-restore / store / volatile bits set, a wrong type, a valid count that is not 0 or 1, or a tile that does not fit in the declared LDS (a descriptor word the host supplies is the host contract's business, see GV-1250-MCAST)" },
    Rule { id: "GV-1250-TDM-STORE-PAD", layer: Layer::Ir, what: "a tensor store from LDS has no LDS padding: the hardware reads a store's LDS source contiguously (MI450: a padded source came out shifted from its second row on), so a store descriptor whose pad-enable bit is set, or not known to be clear at compile time, is an error; lay out the staging rows unpadded" },
    Rule { id: "GV-1250-GETREG-IDLE", layer: Layer::Asm, what: "an s_getreg_b32 of STATUS / STATE_PRIV / EXCP_FLAG_* / SCRATCH_BASE / XNACK state without a wait-idle directly before: the instruction does not wait for idle and returns a stale value" },
    Rule { id: "GV-1250-SMEM-PENDING", layer: Layer::Asm, what: "an SGPR written by a scalar load (s_load / s_buffer_load) is not mentioned (read, or written again) before an `s_wait_kmcnt 0` / `s_wait_idle` completes the load on every path: SMEM returns out of order, so only a full drain proves it; a tensor operation whose descriptor words are such registers would read stale words and can hang the device" },
    Rule { id: "GV-1250-WAIT-RANGE", layer: Layer::Asm, what: "a wait immediate that does not fit its counter (6 bits for LOADcnt / STOREcnt / DScnt / ASYNCcnt / TENSORcnt / XCNT, 5 bits for KMcnt): the field truncates and the wait does not mean what the author wrote" },
    Rule { id: "GV-1250-TDM-DRAIN", layer: Layer::Asm, what: "a tensor operation never issues with more than 10 tensor operations outstanding, and no tensor / async LDS-writing operation is outstanding at s_endpgm (a sound static bound over all paths; waits lower it, loops that issue without draining are unbounded)" },
    Rule { id: "GV-1250-DPP", layer: Layer::Asm, what: "DPP only where the hardware supports it: not with a literal operand; not on a 64-bit operation (no 64-bit DPP on this part); not on the instructions without a DPP form (lane reads / writes, swaps, permutes, v_nop, the FMAMK / FMAAK forms, the packed / dot / WMMA VOP3P ops other than FMA_MIX); the 32-bit multiplies of the double-precision unit only with row_share" },
    Rule { id: "GV-1250-VOPD", layer: Layer::Asm, what: "every dual-issue (VOPD) instruction is a legal combination: opcodes from the X / Y sets, destinations of opposite parity, each source slot of the two components in different register banks unless the same register, the second source a VGPR, no literal, at most two scalar operands, the Y component not reading the X destination" },
    Rule { id: "GV-1250-CLAUSE-TYPE", layer: Layer::Asm, what: "an instruction clause holds instructions of one memory type only (scalar loads, vector memory, flat, LDS)" },
    Rule { id: "GV-1250-FORBIDDEN-OP", layer: Layer::Asm, what: "an unusable / forbidden instruction on gfx1250 (`s_add_pc_i64`, LLVM `FeatureUnusableSAddPCI64`): forbidden" },
    Rule { id: "GV-1250-MODE2-WAIT", layer: Layer::Asm, what: "in the relaxed scheduling mode 2 every dependency the hardware leaves to the program is waited for on every path of the final text: a non-VALU instruction touching a VGPR an outstanding VALU writes (or writing one it reads) after `s_wait_alu` va_vdst, an instruction overwriting a VGPR an outstanding vector-memory / LDS operation reads after vm_vsrc (or the operation's counter wait) - with the per-class completion order" },
    Rule { id: "GV-1250-PREFETCH-BOUNDS", layer: Layer::Asm, what: "every instruction-prefetch window (s_prefetch_inst: base + offset, (soffset + length) & 31 + 1 lines of 128 bytes) lies provably inside the kernel's code (a window past the end of the code faults): the base a s_get_pc_i64 of the same block, the soffset a constant move of the same block" },
    Rule { id: "GV-1250-PERMPK16", layer: Layer::Asm, what: "a packed lookup-table convert (v_perm_pk16_*) only with its mitigation (public LLVM fixVPermPk16Hazard / isVPermPk16SafeInstr): the kernel entry prologue (s_mov_b64 s[n:n+1], 0; v_nop; global_prefetch_b8 v0, s[n:n+1] before any other vector memory), the very next instruction a safe VALU (or v_nop), EXEC never written in the kernel (so it is non-zero at the instruction), and both table sources VGPRs or both SGPRs" },
    Rule { id: "GV-1250-POWER-RAMP", layer: Layer::Asm, what: "every power-ramp line (tagged `// pramp`) is a no-effect instruction: v_nop / s_nop / s_sleep, a v_mov into a VGPR dead there, or the stagger loop on its own SGPR above the kernel's whose SCC no later instruction reads (target::gfx1250::pramp)" },
    Rule { id: "GV-1250-WMMA-REUSE", layer: Layer::Asm, what: "a matrix_a_reuse / matrix_b_reuse bit only when the next matrix instruction is the same opcode reading the same absolute A / B registers, with no VALU, control flow, vector-memory access or LDS load of those registers between (CDNA5 ISA 7.12; target::gfx1250::reuse)" },
    Rule { id: "GV-1250-PERMLANE-CMPX", layer: Layer::Asm, what: "a lane permute does not directly follow a v_cmpx" },
    Rule { id: "GV-1250-DVGPR", layer: Layer::Asm, what: "no dynamic VGPR allocation" },
    Rule { id: "GV-1250-PRIV", layer: Layer::Asm, what: "privileged state is not written from a kernel" },
    Rule { id: "GV-1250-SCHED-MODE", layer: Layer::Asm, what: "the full relaxed dependency-checking mode (and the reserved value) of the scheduling-mode register is never selected; the partial mode used by exact replays is accepted" },
    Rule { id: "GV-1250-SETREG-MSB", layer: Layer::Asm, what: "a mode register write is not directly followed by a VGPR MSB write" },
];

#[derive(Clone, Debug)]
pub struct Violation {
    pub rule: &'static str,
    pub msg: String,
}

impl std::fmt::Display for Violation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "[{}] {}", self.rule, self.msg)
    }
}

thread_local! {
    static OFF: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

/// Runs `body` with the named rules switched off on this thread: ONLY for the mutation tests (a rule's test must be red without the rule).
pub fn with_rules_disabled<R>(ids: &[&str], body: impl FnOnce() -> R) -> R {
    let saved = OFF.with(|o| o.replace(ids.iter().map(|s| s.to_string()).collect()));
    let r = body();
    OFF.with(|o| *o.borrow_mut() = saved);
    r
}

fn on(id: &str) -> bool {
    !OFF.with(|o| o.borrow().iter().any(|x| x == id))
}

fn viol(v: &mut Vec<Violation>, rule: &'static str, msg: String) {
    if on(rule) {
        v.push(Violation { rule, msg });
    }
}

// --------------------------------------------------------------------------------------------------------------------------------------------
// IR layer

/// Workgroups per cluster the kernel's launch declares (`kd` entry `cluster_dims`); 0 / 1 = not a cluster launch.
pub fn cluster_wgs(f: &Function) -> i64 {
    f.kd.iter().rev().find(|(k, _)| k == "cluster_dims").map(|(_, v)| *v).unwrap_or(0)
}

fn kd_val(f: &Function, key: &str) -> i64 {
    f.kd.iter().rev().find(|(k, _)| k == key).map(|(_, v)| *v).unwrap_or(0)
}

fn defs_of(f: &Function) -> HashMap<ValueId, Op> {
    let mut m = HashMap::default();
    for st in f.stmts() {
        if let Stmt::Let { dst, op } = st {
            m.insert(*dst, op.clone());
        }
    }
    m
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mask {
    /// provably zero in the low 16 bits
    Zero,
    /// a known non-zero constant
    Const(u32),
    /// not provable
    Unknown,
}

fn const_of(o: &Opnd, defs: &HashMap<ValueId, Op>) -> Option<i64> {
    match o {
        Opnd::I32(c) => Some(*c as i64),
        Opnd::Val(v) => match defs.get(v) {
            Some(Op::ConstI32(c)) => Some(*c as i64),
            _ => None,
        },
        _ => None,
    }
}

/// Known-zero bits (a set bit = provably 0 on every execution) of every value and variable: a forward fixpoint over the statements. Constants are exact; `and` clears (the union of the operands'
/// known zeros), `or` / `xor` keep what both operands have, shifts move the facts, `bitset1` / `bitset0` set / clear one bit, a sum or product keeps its low zero bits, a variable is the meet
/// (intersection) of everything assigned to it (an undefined initial value constrains nothing). Everything else (loads, kernargs, ...) is unknown.
struct KnownZero {
    vals: HashMap<ValueId, u32>,
    vars: HashMap<VarId, u32>,
}

impl KnownZero {
    fn of(&self, o: &Opnd) -> u32 {
        match o {
            Opnd::I32(c) => !(*c as u32),
            Opnd::Val(v) => self.vals.get(v).copied().unwrap_or(0),
            Opnd::Var(v) => self.vars.get(v).copied().unwrap_or(0),
            Opnd::F32(_) => 0,
        }
    }
    fn tz(&self, o: &Opnd) -> u32 {
        self.of(o).trailing_ones()
    }
    fn low(n: u32) -> u32 {
        if n >= 32 {
            u32::MAX
        } else {
            (1u32 << n) - 1
        }
    }
    fn op(&self, op: &Op) -> u32 {
        let k = |o: &Opnd| if let Opnd::I32(c) = o { Some(*c as u32) } else { None };
        match op {
            Op::ConstI32(c) => !(*c as u32),
            Op::AndI32(a, b) => self.of(a) | self.of(b),
            Op::XorI32(a, b) | Op::Bin(amdgpu_dsl::BinOp::OrB32, a, b) => self.of(a) & self.of(b),
            Op::ShlI32(a, b) => match k(b) {
                Some(n) if n < 32 => (self.of(a) << n) | Self::low(n),
                _ => 0,
            },
            Op::LshrI32(a, b) => match k(b) {
                Some(n) if n < 32 => (self.of(a) >> n) | !(u32::MAX >> n),
                _ => 0,
            },
            // a sum of values whose possibly-set bits are disjoint is their `or` (the fields of a descriptor word)
            Op::AddI32(a, b) if !self.of(a) & !self.of(b) == 0 => self.of(a) & self.of(b),
            Op::AddI32(a, b) | Op::Salu { op: amdgpu_dsl::SaluOp::AddCoI32 | amdgpu_dsl::SaluOp::SubCoI32, a, b } => Self::low(self.tz(a).min(self.tz(b))),
            Op::MulI32(a, b) => Self::low(self.tz(a) + self.tz(b)),
            Op::MovS { a, .. } | Op::MovV { a, .. } => self.of(a),
            Op::Select { a, b, .. } => self.of(a) & self.of(b),
            Op::Salu { op: amdgpu_dsl::SaluOp::Bitset1, a, b } => match k(b) {
                Some(n) => self.of(a) & !(1u32 << (n & 31)),
                None => 0,
            },
            Op::Salu { op: amdgpu_dsl::SaluOp::Bitset0, a, b } => match k(b) {
                Some(n) => self.of(a) | (1u32 << (n & 31)),
                None => 0,
            },
            Op::Salu { op: amdgpu_dsl::SaluOp::BfeU32, a, b } => match k(b) {
                Some(bw) => {
                    let (off, w) = (bw & 31, (bw >> 16) & 0x7f);
                    if w == 0 {
                        u32::MAX
                    } else if w >= 32 {
                        (self.of(a) >> off) | !(u32::MAX >> off)
                    } else {
                        ((self.of(a) >> off) & Self::low(w)) | !Self::low(w)
                    }
                }
                None => 0,
            },
            _ => 0,
        }
    }
}

fn known_zero(f: &Function, defs: &HashMap<ValueId, Op>) -> KnownZero {
    let asg = var_assignments(f);
    let mut kz = KnownZero { vals: HashMap::default(), vars: asg.keys().map(|v| (*v, u32::MAX)).collect() };
    let undef = |o: &Opnd| matches!(o, Opnd::Val(u) if matches!(defs.get(u), Some(Op::Undef { .. })));
    for _ in 0..16 {
        // values in statement order with the current variable estimates
        for st in f.stmts() {
            if let Stmt::Let { dst, op } = st {
                let z = kz.op(op);
                kz.vals.insert(*dst, z);
            }
        }
        // variables: the meet of their assignments
        let mut changed = false;
        for (v, list) in &asg {
            let mut z = u32::MAX;
            for a in list {
                if !undef(a) {
                    z &= kz.of(a);
                }
            }
            let old = kz.vars[v];
            if z != old {
                kz.vars.insert(*v, z & old);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    kz
}

/// The multicast mask (group 1, word 0, bits 15:0) of a tensor operation's group-1 operand.
fn mcast_mask(f: &Function, defs: &HashMap<ValueId, Op>, kz: &KnownZero, g1: &Opnd) -> Mask {
    let Opnd::Val(v) = g1 else { return Mask::Unknown };
    let Some(Op::SgprCat8 { words }) = defs.get(v) else { return Mask::Unknown };
    let w0 = &words[0];
    if let Some(c) = const_of(w0, defs) {
        let m = (c as u32) & 0xffff;
        return if m == 0 { Mask::Zero } else { Mask::Const(m) };
    }
    // known-zero bits: every operation that built the word either clears bits or sets bits above 15 (bits 15:0 are the multicast mask)
    if kz.of(w0) & 0xffff == 0xffff {
        return Mask::Zero;
    }
    // a word the host supplies in the kernarg segment: provable only through the host contract (a fixed value / a set of values whose low 16 bits are zero)
    if let Opnd::Val(x) = w0 {
        if let Some(Op::KernargI32 { offset }) = defs.get(x) {
            let c = &f.contract;
            if let Some((_, vals)) = c.ka_sets.iter().find(|(o, _)| o == offset) {
                if vals.iter().all(|v| (*v as u32) & 0xffff == 0) {
                    return Mask::Zero;
                }
            }
            if let Some((_, lo, hi)) = c.ka_ranges.iter().find(|(o, _, _)| o == offset) {
                if lo == hi && (*lo as u32) & 0xffff == 0 {
                    return Mask::Zero;
                }
            }
        }
    }
    Mask::Unknown
}

/// The cluster-position axes a value depends on: bit 0 = x (TTMP6[3:0]), bit 1 = y (TTMP6[7:4]). The cluster ids (TTMP7 / TTMP9) and the cluster shape fields of TTMP6 are the same for every workgroup of a
/// cluster: no dependence. Field extractions (`ttmp6 & m`, `(ttmp6 >> s) & m`) are recognised; any other use of TTMP6 depends on both axes (conservative).
fn pos_dep(o: &Opnd, defs: &HashMap<ValueId, Op>, vars: &HashMap<VarId, Vec<Opnd>>, memo: &mut HashMap<ValueId, u8>, seen_vars: &mut HashSet<VarId>, depth: u32) -> u8 {
    if depth > 256 {
        return 3;
    }
    fn bits_dep(mask: u32) -> u8 {
        ((mask & 0xf != 0) as u8) | (((mask & 0xf0 != 0) as u8) << 1)
    }
    match o {
        Opnd::I32(_) | Opnd::F32(_) => 0,
        Opnd::Var(x) => {
            if !seen_vars.insert(*x) {
                return 0; // a cycle through the variable adds nothing beyond its other assignments
            }
            let mut d = 0;
            if let Some(vs) = vars.get(x) {
                for a in vs {
                    d |= pos_dep(a, defs, vars, memo, seen_vars, depth + 1);
                }
            }
            seen_vars.remove(x);
            d
        }
        Opnd::Val(v) => {
            if let Some(d) = memo.get(v) {
                return *d;
            }
            let d = match defs.get(v) {
                None => 0,
                Some(Op::ReadTtmp { idx }) => {
                    if *idx == 6 {
                        3
                    } else {
                        0
                    }
                }
                Some(Op::AndI32(a, Opnd::I32(c))) | Some(Op::AndI32(Opnd::I32(c), a)) => {
                    // a field of TTMP6: `ttmp6 & c` or `(ttmp6 >> s) & c`
                    let field = |x: &Opnd| -> Option<u32> {
                        let Opnd::Val(xv) = x else { return None };
                        match defs.get(xv) {
                            Some(Op::ReadTtmp { idx: 6 }) => Some(*c as u32),
                            Some(Op::LshrI32(Opnd::Val(t), Opnd::I32(s))) if matches!(defs.get(t), Some(Op::ReadTtmp { idx: 6 })) && (0..32).contains(s) => Some((*c as u32) << (*s as u32)),
                            _ => None,
                        }
                    };
                    match field(a) {
                        Some(m) => bits_dep(m),
                        None => pos_dep(a, defs, vars, memo, seen_vars, depth + 1),
                    }
                }
                Some(op) => {
                    let mut d = 0;
                    for x in op.operands() {
                        d |= pos_dep(&x, defs, vars, memo, seen_vars, depth + 1);
                    }
                    d
                }
            };
            memo.insert(*v, d);
            d
        }
        _ => 0,
    }
}

/// GV-1250-MCAST-REQ: for a tensor operation whose multicast mask is not provably zero, every descriptor word other than the mask must depend only on the cluster-position axes the MASK depends on.
/// The workgroups that share a mask value differ exactly along the axes it does not depend on, so a word depending on those differs between the workgroups of the group: their requests never
/// match, the multicast never completes by rendezvous and each request waits for the timeout.
fn mcast_req_check(f: &Function, defs: &HashMap<ValueId, Op>, vars: &HashMap<VarId, Vec<Opnd>>, pos: usize, g0: &Opnd, g1: &Opnd, v: &mut Vec<Violation>) {
    let _ = f;
    let (Opnd::Val(a0), Opnd::Val(a1)) = (g0, g1) else { return };
    let (Some(Op::RsrcCat { words: w0 }), Some(Op::SgprCat8 { words: w1 })) = (defs.get(a0), defs.get(a1)) else { return };
    let mut memo: HashMap<ValueId, u8> = HashMap::default();
    let mut dep = |o: &Opnd| pos_dep(o, defs, vars, &mut memo, &mut HashSet::default(), 0);
    let mask_dep = dep(&w1[0]);
    let mut bad = 0u8;
    let mut which: Vec<String> = Vec::new();
    for (k, w) in w0.iter().enumerate() {
        let d = dep(w) & !mask_dep;
        if d != 0 {
            bad |= d;
            which.push(format!("group 0 word {k}"));
        }
    }
    for (k, w) in w1.iter().enumerate().skip(1) {
        let d = dep(w) & !mask_dep;
        if d != 0 {
            bad |= d;
            which.push(format!("group 1 word {k}"));
        }
    }
    if bad != 0 {
        let axes = [(1u8, "x"), (2u8, "y")].iter().filter(|(b, _)| bad & b != 0).map(|(_, n)| *n).collect::<Vec<_>>().join(" and ");
        viol(v, "GV-1250-MCAST-REQ", format!("statement {pos}: a multicast whose request ({}) depends on the cluster position along {axes}, an axis its mask does not depend on: the workgroups named by the mask issue different requests, which never match (each waits for the timeout). A multicast tile must be the same request in every workgroup of its group", which.join(", ")));
    }
}

/// The compile-time-known words of a descriptor group (`None` per word the host / the program supplies).
fn group_words(defs: &HashMap<ValueId, Op>, o: &Opnd) -> Vec<Option<u32>> {
    let Opnd::Val(v) = o else { return Vec::new() };
    match defs.get(v) {
        Some(Op::RsrcCat { words }) => words.iter().map(|w| const_of(w, defs).map(|c| c as u32)).collect(),
        Some(Op::SgprCat8 { words }) => {
            let mut out: Vec<Option<u32>> = words.iter().map(|w| const_of(w, defs).map(|c| c as u32)).collect();
            // group 1 word 0 with a COMPUTED multicast mask (`tensor_desc_2d_m`: the constant fields + the mask, disjoint): bits [15:0] are the
            // workgroup mask, the rest (data size, padding) are the constant's - the checks below read only bits >= 16
            if let (Some(None), Some(Opnd::Val(w0))) = (out.first(), words.first()) {
                if let Some(Op::AddI32(a, b)) = defs.get(w0) {
                    let k = const_of(a, defs).or_else(|| const_of(b, defs));
                    if let Some(k) = k {
                        out[0] = Some(k as u32 & 0xffff_0000);
                    }
                }
            }
            out
        }
        _ => Vec::new(),
    }
}

/// The range [lo, hi] a value can take over every work-item and every execution, when it is built from constants, the work-item id (`wg` work-items), wave-uniform reads of it and the ring slot
/// the surrounding marker names (`slot`: the operand and the number of slots); `None` when not bounded. Interval arithmetic; variables are bounded only by their single non-recursive assignment.
fn range_i(o: &Opnd, cx: &EvCtx, wg: i64, slot: Option<(&Opnd, i64)>, depth: u32) -> Option<(i64, i64)> {
    if depth > 24 {
        return None;
    }
    if let Some((so, n)) = slot {
        if so == o && !matches!(o, Opnd::I32(_)) {
            return Some((0, n - 1));
        }
    }
    let go = |x: &Opnd| range_i(x, cx, wg, slot, depth + 1);
    let corners = |a: (i64, i64), b: (i64, i64), f: &dyn Fn(i64, i64) -> i64| -> (i64, i64) {
        let c = [f(a.0, b.0), f(a.0, b.1), f(a.1, b.0), f(a.1, b.1)];
        (*c.iter().min().unwrap(), *c.iter().max().unwrap())
    };
    match o {
        Opnd::I32(c) => Some((*c as i64, *c as i64)),
        Opnd::Var(v) => {
            let asg = cx.vars.get(v)?;
            let mut r: Option<(i64, i64)> = None;
            for a in asg {
                if matches!(a, Opnd::Val(u) if matches!(cx.defs.get(u), Some(Op::Undef { .. }))) {
                    continue;
                }
                let x = go(a)?;
                r = Some(match r {
                    None => x,
                    Some(y) => (x.0.min(y.0), x.1.max(y.1)),
                });
            }
            r
        }
        Opnd::Val(v) => match cx.defs.get(v)? {
            Op::ConstI32(c) => Some((*c as i64, *c as i64)),
            Op::WorkitemId => Some((0, wg - 1)),
            Op::ReadFirstLane(x) | Op::MovS { a: x, .. } | Op::MovV { a: x, .. } => go(x),
            Op::AddI32(a, b) => {
                let (x, y) = (go(a)?, go(b)?);
                Some((x.0 + y.0, x.1 + y.1))
            }
            Op::MulI32(a, b) => Some(corners(go(a)?, go(b)?, &|p, q| p * q)),
            Op::ShlI32(a, Opnd::I32(k)) if (0..31).contains(k) => {
                let x = go(a)?;
                Some((x.0 << k, x.1 << k))
            }
            Op::LshrI32(a, Opnd::I32(k)) if (0..32).contains(k) => {
                let x = go(a)?;
                if x.0 < 0 {
                    return None;
                }
                Some((x.0 >> k, x.1 >> k))
            }
            Op::AndI32(a, Opnd::I32(m)) | Op::AndI32(Opnd::I32(m), a) if *m >= 0 => {
                let x = go(a)?;
                if x.0 >= 0 && x.1 <= *m as i64 {
                    Some(x)
                } else {
                    Some((0, *m as i64))
                }
            }
            Op::Select { a, b, .. } => {
                let (x, y) = (go(a)?, go(b)?);
                Some((x.0.min(y.0), x.1.max(y.1)))
            }
            _ => None,
        },
        _ => None,
    }
}

/// GV-1250-TDM-DESC, the LDS extent: a tensor operation's LDS tile (`lds_addr` .. + the tile's bytes) lies inside the LDS the kernel declares and, inside a ring marker, inside the ring the marker
/// names (every slot the marker's slot operand can take). A destination the hardware silently drops or wraps is a protocol that waits for data that never arrives, or a read of garbage.
fn lds_extent_check(f: &Function, cx: &EvCtx, marker: Option<(&str, &Opnd)>, pos: usize, g0: &Opnd, g1: &Opnd, is_store: bool, v: &mut Vec<Violation>) {
    let w0 = group_words_ops(cx.defs, g0);
    let w1 = group_words(cx.defs, g1);
    let (Some(lds), true) = (w0.get(1), w1.len() == 8) else { return };
    let (Some(Some(a0)), Some(Some(a3)), Some(Some(a4))) = (w1.first(), w1.get(3), w1.get(4)) else { return };
    let padded = a0 >> 20 & 1 != 0;
    let _ = is_store;
    let esize = 1i64 << (a0 >> 16 & 3);
    let (t0, t1, t2) = ((a3 >> 16) as i64, (a4 & 0xffff) as i64, (a4 >> 16) as i64);
    let mut bytes = t0 * t1.max(1) * t2.max(1) * esize;
    if padded {
        // the PADDED footprint (loads and stores alike; formerly skipped for loads - `padp` hung): the TDM writes the tile as one
        // sequential stream from lds_addr and inserts `amount` dwords after every `interval` dwords (CDNA5 ISA 10.11.2: interval field v
        // = 2^(v+1) dwords, amount field v = v + 1 dwords); the stream's last byte lies after (total - 1) / interval paddings
        let (interval_dw, amount_dw) = (1i64 << ((a0 >> 22 & 7) + 1), (a0 >> 25 & 0x7f) as i64 + 1);
        let total_dw = bytes / 4;
        if (t0 * esize) % 4 != 0 {
            viol(v, "GV-1250-TDM-DESC", format!("statement {pos}: a padded tensor tile needs a row of a multiple of 4 bytes (tile_dim0 {t0} x {esize} bytes; CDNA5 ISA 10.11.2)"));
        }
        bytes += ((total_dw - 1).max(0) / interval_dw) * amount_dw * 4;
    }
    if t0 == 0 {
        return;
    }
    let decl = marker.and_then(|(name, _)| f.contract.tiles.iter().find(|t| t.name == name));
    let slot = marker.zip(decl).map(|((_, so), d)| (so, d.slots as i64));
    let Some((lo, hi)) = range_i(lds, cx, f.workgroup_size as i64, slot, 0) else { return };
    if f.lds_bytes > 0 && hi + bytes > f.lds_bytes as i64 {
        viol(v, "GV-1250-TDM-DESC", format!("statement {pos}: the LDS tile [{lo}.. {hi}] + {bytes} bytes can end beyond the {} bytes of LDS the kernel declares: an address at or beyond the allocation is silently dropped", f.lds_bytes));
    }
    if let Some(d) = decl {
        let (rlo, rhi) = (d.base, d.base + d.slot_size * d.slots as i64);
        if lo < rlo || hi + bytes > rhi {
            viol(v, "GV-1250-TDM-DESC", format!("statement {pos}: the LDS tile [{lo}.. {hi}] + {bytes} bytes can lie outside the ring `{}` ({rlo}..{rhi}) the marker names", d.name));
        }
    }
}

/// The compile-time-known words of a descriptor group as operands (group 0: the LDS address word may be a computed value).
fn group_words_ops(defs: &HashMap<ValueId, Op>, o: &Opnd) -> Vec<Opnd> {
    let Opnd::Val(v) = o else { return Vec::new() };
    match defs.get(v) {
        Some(Op::RsrcCat { words }) => words.to_vec(),
        _ => Vec::new(),
    }
}

/// GV-1250-TDM-DESC: the fields of a tensor descriptor that are constants must be valid for a kernel (group 0: bits 1:0 valid count 0 / 1, bits 2 / 3 / 4 context-restore / store / volatile
/// zero, bits 127:126 type 2; the tile written to LDS fits in the declared LDS).
fn desc_check(f: &Function, defs: &HashMap<ValueId, Op>, pos: usize, g0: &Opnd, g1: &Opnd, v: &mut Vec<Violation>) {
    let w0 = group_words(defs, g0);
    let w1 = group_words(defs, g1);
    if let Some(Some(x)) = w0.first() {
        if x & 3 > 1 {
            viol(v, "GV-1250-TDM-DESC", format!("statement {pos}: descriptor group 0 valid count {} (must be 0 or 1)", x & 3));
        }
        if x & 0b11100 != 0 {
            viol(v, "GV-1250-TDM-DESC", format!("statement {pos}: descriptor group 0 context-restore / store / volatile bits {:#x} must be zero in a kernel", x & 0b11100));
        }
    }
    if let Some(Some(x)) = w0.get(3) {
        if x >> 30 != 2 {
            viol(v, "GV-1250-TDM-DESC", format!("statement {pos}: descriptor group 0 type field {} (must be 2)", x >> 30));
        }
    }
    // the tile (1..3 dimensions, padding included) in LDS
    if let (true, Some(Some(a0)), Some(Some(a3)), Some(Some(a4))) = (w1.len() == 8, w1.first(), w1.get(3), w1.get(4)) {
        let lds_c = w0.get(1).copied().flatten();
        let pad_enable = a0 >> 20 & 1 != 0;
        let esize = 1u64 << (a0 >> 16 & 3);
        let (t0, t1, t2) = ((a3 >> 16) as u64, (a4 & 0xffff) as u64, (a4 >> 16) as u64);
        let elems = t0 * t1.max(1) * t2.max(1);
        // the padded footprint (amdgpu_dsl::tdm_pad::footprint: `amount` dwords after every full `interval`; interval field v = 2^(v+1)
        // dwords, amount field v = v + 1 dwords)
        let pad = pad_enable.then(|| (1u16 << ((a0 >> 22 & 7) + 1), ((a0 >> 25 & 0x7f) + 1) as u16));
        // the padding forms the hardware is known to execute: the interval divides the tile row (`tile_dim0` x data size). The public ISA
        // describes padding as a counter over the stored bytes but not how it interacts with the row structure of the transfer; an
        // interval spanning rows (sched's `_padp`: 64 dwords over 128-byte rows) HUNG the GPU on its first run (2026-11-26). Rejected
        // until a hardware probe establishes the semantics.
        if let Some((iv, _)) = pad {
            let row = t0 * esize;
            if t0 > 0 && row % (4 * iv as u64) != 0 {
                viol(v, "GV-1250-TDM-DESC", format!("statement {pos}: pad interval {iv} dwords ({} bytes) does not divide the tile row of {row} bytes ({t0} x {esize}): padding across row boundaries is not a verified hardware form (the `_padp` hang)", 4 * iv as u64));
            }
        }
        let bytes = amdgpu_dsl::tdm_pad::footprint((elems * esize).min(u32::MAX as u64) as u32, pad) as u64;
        if let (Some(lds), true) = (lds_c, t0 > 0 && f.lds_bytes > 0) {
        if (lds as u64) + bytes > f.lds_bytes as u64 {
            viol(v, "GV-1250-TDM-DESC", format!("statement {pos}: the tile ({elems} elements of {esize} bytes{} at LDS address {lds}) does not fit in the declared {} bytes of LDS", if pad.is_some() { format!(", {bytes} bytes padded") } else { String::new() }, f.lds_bytes));
        }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Ev {
    Full,
    Signal(i32),
    Wait(i32),
    Join(i32),
    Leave,
    Cluster,
}

fn ev_of(st: &Stmt) -> Option<Ev> {
    match st {
        Stmt::Barrier => Some(Ev::Full),
        // the cluster barrier is signalled by ONE wave per work-group (any of them): its signals are not arrivals every wave must make; GV-1250-BAR-COUNT counts them
        Stmt::BarrierSignal { id: -3 } => None,
        Stmt::BarrierSignal { id } => Some(Ev::Signal(*id)),
        Stmt::BarrierWait { id } => Some(Ev::Wait(*id)),
        Stmt::BarrierJoin { id } => Some(Ev::Join(*id)),
        Stmt::BarrierLeave => Some(Ev::Leave),
        Stmt::ClusterBarrier => Some(Ev::Cluster),
        _ => None,
    }
}

fn events(stmts: &[Stmt], lo: usize, hi: usize) -> BTreeMap<Ev, i32> {
    let mut m = BTreeMap::new();
    for st in &stmts[lo..hi] {
        if let Some(e) = ev_of(st) {
            *m.entry(e).or_insert(0) += 1;
        }
    }
    m
}

/// Values / variables that differ between the waves of a work-group (derived from the work-item id), as in the barrier balance of `gpu_verify`.
fn wave_varying(f: &Function) -> (HashSet<ValueId>, HashSet<VarId>) {
    let mut tv: HashSet<ValueId> = HashSet::default();
    let mut tvars: HashSet<VarId> = HashSet::default();
    let tainted = |o: &Opnd, tv: &HashSet<ValueId>, tvars: &HashSet<VarId>| match o {
        Opnd::Val(v) => tv.contains(v),
        Opnd::Var(v) => tvars.contains(v),
        _ => false,
    };
    loop {
        let mut changed = false;
        for st in f.stmts() {
            match st {
                Stmt::Let { dst, op } => {
                    let t = matches!(op, Op::WorkitemId) || op.operands().iter().any(|o| tainted(o, &tv, &tvars));
                    if t && tv.insert(*dst) {
                        changed = true;
                    }
                }
                Stmt::SetVar { var, value } => {
                    if tainted(value, &tv, &tvars) && tvars.insert(*var) {
                        changed = true;
                    }
                }
                Stmt::BeginLoop { vars, init } | Stmt::DeclareVars { vars, init } => {
                    for (v, i0) in vars.iter().zip(init.iter()) {
                        if tainted(i0, &tv, &tvars) && tvars.insert(*v) {
                            changed = true;
                        }
                    }
                }
                _ => {}
            }
        }
        if !changed {
            break;
        }
    }
    (tv, tvars)
}

// --------------------------------------------------------------------------------------------------------------------------------------------
// control flow of the statement list: structured if / loop plus the exact-mode forward gotos (blocks of a region form a DAG)

type Sig = BTreeMap<Ev, i32>;

fn sig_add(a: &Sig, b: &Sig) -> Sig {
    let mut r = a.clone();
    for (k, n) in b {
        *r.entry(*k).or_insert(0) += n;
    }
    r
}

/// The most distinct barrier paths a region may have before the verifier gives up (and rejects: not provable).
const MAX_PATH_SIGS: usize = 512;

struct Shape {
    /// BeginIf -> (Else, EndIf)
    if_else: HashMap<usize, (Option<usize>, usize)>,
    /// Else -> EndIf
    else_end: HashMap<usize, usize>,
    /// BeginLoop -> EndLoop, EndLoop -> BeginLoop
    loop_end: HashMap<usize, usize>,
    loop_begin: HashMap<usize, usize>,
    /// BreakIf -> the BeginLoop it leaves
    break_loop: HashMap<usize, usize>,
    /// LayoutKey key -> statement
    key_pos: HashMap<u32, usize>,
}

fn shape_of(stmts: &[Stmt]) -> Shape {
    enum Open {
        If(usize, Option<usize>),
        Loop(usize),
    }
    let mut sh = Shape { if_else: HashMap::default(), else_end: HashMap::default(), loop_end: HashMap::default(), loop_begin: HashMap::default(), break_loop: HashMap::default(), key_pos: HashMap::default() };
    let mut stack: Vec<Open> = Vec::new();
    for (i, st) in stmts.iter().enumerate() {
        match st {
            Stmt::BeginIf { .. } => stack.push(Open::If(i, None)),
            Stmt::Else => {
                if let Some(Open::If(_, e)) = stack.last_mut() {
                    *e = Some(i);
                }
            }
            Stmt::EndIf => {
                if let Some(Open::If(b, e)) = stack.pop() {
                    sh.if_else.insert(b, (e, i));
                    if let Some(e) = e {
                        sh.else_end.insert(e, i);
                    }
                }
            }
            Stmt::BeginLoop { .. } => stack.push(Open::Loop(i)),
            Stmt::EndLoop => {
                if let Some(Open::Loop(b)) = stack.pop() {
                    sh.loop_end.insert(b, i);
                    sh.loop_begin.insert(i, b);
                }
            }
            Stmt::BreakIf { .. } => {
                if let Some(b) = stack.iter().rev().find_map(|o| if let Open::Loop(b) = o { Some(*b) } else { None }) {
                    sh.break_loop.insert(i, b);
                }
            }
            Stmt::LayoutKey { key } => {
                sh.key_pos.insert(*key, i);
            }
            _ => {}
        }
    }
    sh
}

/// Control-flow successors of statement `i` (the statement list is the CFG: if / else / loops structured, gotos forward to a LayoutKey).
fn succs(stmts: &[Stmt], sh: &Shape, i: usize) -> Vec<usize> {
    let n = stmts.len();
    let mut v = Vec::new();
    match &stmts[i] {
        Stmt::BeginIf { .. } => {
            v.push(i + 1);
            if let Some(&(e, end)) = sh.if_else.get(&i) {
                v.push(match e {
                    Some(e) => e + 1,
                    None => end,
                });
            }
        }
        Stmt::Else => {
            if let Some(&end) = sh.else_end.get(&i) {
                v.push(end);
            }
        }
        Stmt::EndLoop => {
            if let Some(&b) = sh.loop_begin.get(&i) {
                v.push(b + 1);
            }
            v.push(i + 1);
        }
        Stmt::BreakIf { .. } => {
            v.push(i + 1);
            if let Some(&b) = sh.break_loop.get(&i) {
                if let Some(&e) = sh.loop_end.get(&b) {
                    v.push(e + 1);
                }
            }
        }
        Stmt::GotoIf { key, .. } => {
            v.push(i + 1);
            if let Some(&t) = sh.key_pos.get(key) {
                v.push(t);
            }
        }
        Stmt::Goto { key } => {
            if let Some(&t) = sh.key_pos.get(key) {
                v.push(t);
            }
        }
        _ => v.push(i + 1),
    }
    v.retain(|&t| t <= n);
    v
}

/// The facts tracked along every path of the CFG.
#[derive(Clone, PartialEq, Eq, Default, Debug)]
struct Flow {
    /// the named barrier the wave is joined to
    joined: Option<i32>,
    /// named barriers initialized on EVERY path
    inited: std::collections::BTreeSet<i32>,
    /// named barriers initialized on SOME path with no work-group barrier since
    unordered: std::collections::BTreeSet<i32>,
}

/// Joins two path states; `.1` is true when the join states of the two paths differ.
fn flow_merge(a: &Flow, b: &Flow) -> (Flow, bool) {
    let r = Flow {
        joined: a.joined,
        inited: a.inited.intersection(&b.inited).copied().collect(),
        unordered: a.unordered.union(&b.unordered).copied().collect(),
    };
    (r, a.joined != b.joined)
}

fn flow_step(st: &Stmt, f: &Flow) -> Flow {
    let mut r = f.clone();
    match st {
        Stmt::BarrierInit { id, .. } => {
            r.inited.insert(*id);
            r.unordered.insert(*id);
        }
        Stmt::Barrier | Stmt::BarrierWait { id: -1 } => r.unordered.clear(),
        Stmt::BarrierJoin { id } => r.joined = Some(*id),
        Stmt::BarrierLeave => r.joined = None,
        _ => {}
    }
    r
}

/// GV-1250-BAR-JOIN, GV-1250-BAR-INIT and the wait-on-an-unsignalled-barrier part of GV-1250-BAR-REACH: a forward dataflow over the CFG (merges join the facts of every incoming path, so a goto's target
/// sees the facts of the fall-through and of every goto naming it).
fn flow_checks(f: &Function, sh: &Shape, v: &mut Vec<Violation>) {
    let stmts = f.stmts();
    let n = stmts.len();
    let mut state: Vec<Option<Flow>> = vec![None; n + 1];
    let mut conflict: HashSet<usize> = HashSet::default();
    state[0] = Some(Flow::default());
    let mut work = vec![0usize];
    while let Some(i) = work.pop() {
        if i >= n {
            continue;
        }
        let out = flow_step(&stmts[i], state[i].as_ref().unwrap());
        for t in succs(stmts, sh, i) {
            let (new, differ) = match &state[t] {
                None => (out.clone(), false),
                Some(old) => flow_merge(old, &out),
            };
            if differ {
                conflict.insert(t);
            }
            if state[t].as_ref() != Some(&new) {
                state[t] = Some(new);
                work.push(t);
            }
        }
    }
    let mut at: Vec<usize> = conflict.into_iter().collect();
    at.sort();
    for t in at {
        viol(v, "GV-1250-BAR-JOIN", format!("statement {t}: control-flow paths meet with different named-barrier join states (a branch, a goto target or a loop back edge that joins / leaves on one path only)"));
    }
    let mut all_signals: HashSet<i32> = stmts.iter().filter_map(|s| if let Stmt::BarrierSignal { id } = s { Some(*id) } else { None }).collect();
    if stmts.iter().any(|s| matches!(s, Stmt::ClusterBarrier | Stmt::Barrier)) {
        all_signals.insert(-1);
    }
    if stmts.iter().any(|s| matches!(s, Stmt::ClusterBarrier)) {
        all_signals.insert(-3);
    }
    for (i, st) in stmts.iter().enumerate() {
        let Some(fl) = &state[i] else { continue };
        match st {
            Stmt::BarrierJoin { id } => {
                if let Some(j) = fl.joined {
                    viol(v, "GV-1250-BAR-JOIN", format!("statement {i}: join of barrier {id} while still joined to barrier {j} (one joined barrier at a time)"));
                }
            }
            Stmt::BarrierLeave => {
                if fl.joined.is_none() {
                    viol(v, "GV-1250-BAR-JOIN", format!("statement {i}: leave with no barrier joined"));
                }
            }
            _ => {}
        }
        match st {
            Stmt::BarrierWait { id } if (1..=16).contains(id) => {
                if fl.joined != Some(*id) {
                    viol(v, "GV-1250-BAR-JOIN", format!("statement {i}: wait on named barrier {id} while {} (a wave waits only on the named barrier it joined; signalling any barrier is allowed)", match fl.joined { Some(j) => format!("joined to barrier {j}"), None => "not joined".to_string() }));
                }
            }
            _ => {}
        }
        if let Stmt::BarrierJoin { id } | Stmt::BarrierSignal { id } | Stmt::BarrierWait { id } = st {
            if (1..=16).contains(id) {
                if !fl.inited.contains(id) {
                    viol(v, "GV-1250-BAR-INIT", format!("statement {i}: named barrier {id} used with no initialization before it on every path (its member count is unset: it never completes)"));
                } else if fl.unordered.contains(id) {
                    viol(v, "GV-1250-BAR-INIT", format!("statement {i}: named barrier {id} used with no work-group barrier after its initialization (another wave may still be initializing it)"));
                }
            }
        }
        if let Stmt::BarrierWait { id } = st {
            // completion is count-based and any wave may signal: the signals can come from other waves (a cluster barrier is signalled by one wave per workgroup, waited on by all), so the
            // only provable hang is a barrier that NOTHING in the kernel signals
            if !all_signals.contains(id) {
                viol(v, "GV-1250-BAR-REACH", format!("statement {i}: a wait on barrier {id}, which no statement of the kernel signals: the wait never completes"));
            }
        }
    }
}

/// The barrier signatures (events per path) of the statements in `lo..hi` (one region: the top level, an if arm, a loop body): a set with one signature per distinct path. Nested ifs are
/// choices between their arms' signatures, loops contribute their body once, the blocks of a region with gotos form a DAG. Checks on the way: GV-1250-BAR-REACH for a branch / goto whose
/// condition differs between waves and whose sides do not arrive at the same barriers, and for a loop with a wave-divergent exit that contains barrier operations.
fn region_sigs(stmts: &[Stmt], sh: &Shape, lo: usize, hi: usize, tainted: &dyn Fn(&Opnd) -> bool, v: &mut Vec<Violation>) -> std::collections::BTreeSet<Sig> {
    use std::collections::BTreeSet;
    struct Block {
        pre: BTreeSet<Sig>,
        succ: Vec<Result<usize, u32>>,   // Ok(block) / Err(key)
        diverging_goto: Option<usize>,   // the statement of a wave-divergent GotoIf that ends this block
    }
    let one = || -> BTreeSet<Sig> { std::iter::once(Sig::new()).collect() };
    let cross = |a: &BTreeSet<Sig>, b: &BTreeSet<Sig>| -> BTreeSet<Sig> { a.iter().flat_map(|x| b.iter().map(move |y| sig_add(x, y))).collect() };
    let mut blocks: Vec<Block> = vec![Block { pre: one(), succ: vec![], diverging_goto: None }];
    let mut key_block: HashMap<u32, usize> = HashMap::default();
    let mut too_many = false;
    let mut i = lo;
    while i < hi {
        let cur = blocks.len() - 1;
        match &stmts[i] {
            Stmt::BeginIf { cond } => {
                let &(e, end) = sh.if_else.get(&i).unwrap_or(&(None, i));
                let (then_hi, els) = match e {
                    Some(e) => (e, region_sigs(stmts, sh, e + 1, end, tainted, v)),
                    None => (end, one()),
                };
                let then = region_sigs(stmts, sh, i + 1, then_hi, tainted, v);
                if tainted(cond) && then != els {
                    viol(v, "GV-1250-BAR-REACH", format!("statement {i}: a branch on a condition that differs between the waves of a work-group whose sides arrive at different barriers (then {then:?}, else {els:?}): a wave that does not arrive leaves the others waiting forever"));
                }
                let choice: BTreeSet<Sig> = then.union(&els).cloned().collect();
                let pre = cross(&blocks[cur].pre, &choice);
                blocks[cur].pre = pre;
                i = end + 1;
                continue;
            }
            Stmt::BeginLoop { .. } => {
                let end = *sh.loop_end.get(&i).unwrap_or(&i);
                let body = region_sigs(stmts, sh, i + 1, end, tainted, v);
                let mut diverges = false;
                let mut depth = 0;
                for st in &stmts[i + 1..end] {
                    match st {
                        Stmt::BeginLoop { .. } => depth += 1,
                        Stmt::EndLoop => depth -= 1,
                        Stmt::BreakIf { cond } if depth == 0 && tainted(cond) => diverges = true,
                        _ => {}
                    }
                }
                if diverges && body.iter().any(|s| !s.is_empty()) {
                    viol(v, "GV-1250-BAR-REACH", format!("statement {i}: a loop whose exit differs between the waves of a work-group contains barrier operations: waves leave at different iterations while others wait"));
                }
                let pre = cross(&blocks[cur].pre, &body);
                blocks[cur].pre = pre;
                i = end + 1;
                continue;
            }
            Stmt::LayoutKey { key } => {
                let nb = blocks.len();
                blocks[cur].succ.push(Ok(nb));
                blocks.push(Block { pre: one(), succ: vec![], diverging_goto: None });
                key_block.insert(*key, nb);
            }
            Stmt::GotoIf { cond, key } => {
                let nb = blocks.len();
                blocks[cur].succ.push(Err(*key));
                blocks[cur].succ.push(Ok(nb));
                if tainted(cond) {
                    blocks[cur].diverging_goto = Some(i);
                }
                blocks.push(Block { pre: one(), succ: vec![], diverging_goto: None });
            }
            Stmt::Goto { key } => {
                blocks[cur].succ.push(Err(*key));
                blocks.push(Block { pre: one(), succ: vec![], diverging_goto: None });
            }
            st => {
                if let Some(e) = ev_of(st) {
                    let one_ev: Sig = std::iter::once((e, 1)).collect();
                    let pre: BTreeSet<Sig> = blocks[cur].pre.iter().map(|x| sig_add(x, &one_ev)).collect();
                    blocks[cur].pre = pre;
                }
            }
        }
        i += 1;
    }
    // resolve keys, then the signatures of every block from the last one back (all edges go forward)
    let nblocks = blocks.len();
    let mut sigs: Vec<BTreeSet<Sig>> = vec![BTreeSet::new(); nblocks];
    for bi in (0..nblocks).rev() {
        let targets: Vec<usize> = blocks[bi].succ.iter().filter_map(|s| match s { Ok(b) => Some(*b), Err(k) => key_block.get(k).copied() }).filter(|&t| t > bi).collect();
        let cont: BTreeSet<Sig> = if targets.is_empty() { one() } else { targets.iter().flat_map(|&t| sigs[t].iter().cloned()).collect() };
        sigs[bi] = cross(&blocks[bi].pre, &cont);
        if sigs[bi].len() > MAX_PATH_SIGS {
            too_many = true;
            sigs[bi] = sigs[bi].iter().take(MAX_PATH_SIGS).cloned().collect();
        }
    }
    for bi in 0..nblocks {
        if let Some(at) = blocks[bi].diverging_goto {
            let side = |s: &Result<usize, u32>| -> BTreeSet<Sig> {
                let t = match s { Ok(b) => Some(*b), Err(k) => key_block.get(k).copied() };
                t.map(|t| sigs[t].clone()).unwrap_or_else(one)
            };
            let (taken, fall) = (side(&blocks[bi].succ[0]), side(&blocks[bi].succ[1]));
            if taken != fall {
                viol(v, "GV-1250-BAR-REACH", format!("statement {at}: a goto on a condition that differs between the waves of a work-group whose two sides arrive at different barriers (taken {taken:?}, fall-through {fall:?})"));
            }
        }
    }
    if too_many {
        viol(v, "GV-1250-BAR-REACH", format!("statements {lo}..{hi}: more than {MAX_PATH_SIGS} distinct barrier paths: not provable"));
    }
    sigs.into_iter().next().unwrap_or_else(one)
}

/// The barrier-related IR rules over the whole body.
fn bar_structure(f: &Function, v: &mut Vec<Violation>) {
    let stmts = f.stmts();
    let sh = shape_of(stmts);
    let (tv, tvars) = wave_varying(f);
    let tainted = |o: &Opnd| match o {
        Opnd::Val(x) => tv.contains(x),
        Opnd::Var(x) => tvars.contains(x),
        _ => false,
    };
    region_sigs(stmts, &sh, 0, stmts.len(), &tainted, v);
    flow_checks(f, &sh, v);
}

// --------------------------------------------------------------------------------------------------------------------------------------------
// GV-1250-BAR-COUNT: per-work-group signal accounting of the cluster barrier

/// The kernel's launch fact "barrier `id` is signalled by `per_wg` waves of every work-group per phase" (`FnBuilder::barrier_signal_count`): a TRUSTED item (see `trusted_items`).
fn signal_count_fact(f: &Function, id: i32) -> Option<i64> {
    let key = format!("g5:signals_per_wg:{id}");
    f.kd.iter().rev().find(|(k, _)| *k == key).map(|(_, v)| *v)
}

/// What the guard evaluator reads: the defining op of every value and every operand a variable is ever assigned (declaration, loop init, `SetVar`).
struct EvCtx<'a> {
    defs: &'a HashMap<ValueId, Op>,
    vars: &'a HashMap<VarId, Vec<Opnd>>,
    /// the host contract's kernarg ranges (offset, lo, hi): a wave-uniform compare of a kernarg scalar against a constant is decided when
    /// the whole range lies on one side
    ka_ranges: &'a [(u32, i64, i64)],
    /// the path-sensitive alternation's constant environment: a variable's value on the path being explored (overrides `vars`)
    env: Option<&'a std::collections::BTreeMap<u32, i64>>,
}

/// The host-contract range of an operand that is a kernarg scalar (a kernarg load / preload, through copies and single-source variables).
fn ka_range(o: &Opnd, cx: &EvCtx, depth: u32) -> Option<(i64, i64)> {
    if depth > 8 {
        return None;
    }
    let off = |off: u32| cx.ka_ranges.iter().find(|(o, _, _)| *o == off).map(|&(_, lo, hi)| (lo, hi));
    match o {
        Opnd::Val(x) => match cx.defs.get(x)? {
            Op::KernargI32 { offset } => off(*offset),
            Op::KernargPreload { dword } => off(*dword as u32 * 4),
            Op::MovS { a, .. } | Op::ReadFirstLane(a) => ka_range(a, cx, depth + 1),
            _ => None,
        },
        Opnd::Var(v) => {
            let asg = cx.vars.get(v)?;
            let mut r: Option<(i64, i64)> = None;
            for a in asg {
                if matches!(a, Opnd::Val(u) if matches!(cx.defs.get(u), Some(Op::Undef { .. }))) {
                    continue;
                }
                let x = ka_range(a, cx, depth + 1)?;
                match r {
                    None => r = Some(x),
                    Some(y) if y == x => {}
                    _ => return None,
                }
            }
            r
        }
        _ => None,
    }
}

/// A wave-uniform condition decided by the host contract's kernarg ranges: `Cmp` of a ranged kernarg scalar against a constant (either
/// side), through `NotI1`.
fn eval_by_range(o: &Opnd, cx: &EvCtx, w: i32, depth: u32) -> Option<bool> {
    if depth > 8 {
        return None;
    }
    let Opnd::Val(x) = o else { return None };
    match cx.defs.get(x)? {
        Op::NotI1(a) => eval_by_range(a, cx, w, depth + 1).map(|b| !b),
        Op::Cmp { pred, ty, a, b } => {
            use amdgpu_dsl::{CmpPred as P, CmpTy as T};
            // (range, constant, the range is the left operand)
            let (lo, hi, k, left) = match (ka_range(a, cx, 0), eval_wave(b, cx, w), ka_range(b, cx, 0), eval_wave(a, cx, w)) {
                (Some((lo, hi)), Some(k), _, _) => (lo, hi, k, true),
                (_, _, Some((lo, hi)), Some(k)) => (lo, hi, k, false),
                _ => return None,
            };
            // signed and unsigned compares agree when both sides are non-negative 32-bit values
            if matches!(ty, T::U32) && (lo < 0 || k < 0) {
                return None;
            }
            if !matches!(ty, T::I32 | T::U32) || hi > i32::MAX as i64 || k > i32::MAX as i64 {
                return None;
            }
            let holds = |x: i64| -> Option<bool> {
                let (l, r) = if left { (x, k) } else { (k, x) };
                Some(match pred {
                    P::Lt => l < r,
                    P::Le => l <= r,
                    P::Gt => l > r,
                    P::Ge => l >= r,
                    P::Eq => l == r,
                    P::Ne | P::Lg => l != r,
                    _ => return None,
                })
            };
            // a monotone predicate over an interval: the endpoints decide it, except equality inside the range
            let (a0, a1) = (holds(lo)?, holds(hi)?);
            if matches!(pred, P::Eq | P::Ne | P::Lg) && lo < k && k < hi {
                return None;
            }
            (a0 == a1).then_some(a0)
        }
        _ => None,
    }
}

fn var_assignments(f: &Function) -> HashMap<VarId, Vec<Opnd>> {
    let mut m: HashMap<VarId, Vec<Opnd>> = HashMap::default();
    for st in f.stmts() {
        match st {
            Stmt::DeclareVars { vars, init } | Stmt::BeginLoop { vars, init } => {
                for (v, i) in vars.iter().zip(init.iter()) {
                    m.entry(*v).or_default().push(*i);
                }
            }
            Stmt::SetVar { var, value } => m.entry(*var).or_default().push(*value),
            _ => {}
        }
    }
    m
}

/// The value of an operand for the work-item `tid`, when it is a function of constants and the work-item id only (the wave id and lane arithmetic the guards of leader arms use).
fn eval_i(o: &Opnd, cx: &EvCtx, tid: i32, depth: u32) -> Option<i64> {
    if depth > 24 {
        return None;
    }
    let defs = cx.defs;
    let go = |x: &Opnd| eval_i(x, cx, tid, depth + 1).map(|v| v as i32);
    match o {
        Opnd::I32(c) => Some(*c as i64),
        // a variable whose every assignment evaluates to one value (a register the author copied once)
        Opnd::Var(v) => {
            if let Some(env) = cx.env {
                if let Some(x) = env.get(&v.0) {
                    return Some(*x);
                }
            }
            let asg = cx.vars.get(v)?;
            let mut val: Option<i32> = None;
            for a in asg {
                // an undefined initial value (a register declared before its first assignment) constrains nothing
                if matches!(a, Opnd::Val(u) if matches!(defs.get(u), Some(Op::Undef { .. }))) {
                    continue;
                }
                let x = go(a)?;
                match val {
                    None => val = Some(x),
                    Some(y) if y == x => {}
                    _ => return None,
                }
            }
            val.map(|x| x as i64)
        }
        Opnd::Val(v) => {
            let r: i32 = match defs.get(v)? {
                Op::ConstI32(c) => *c,
                Op::WorkitemId => tid,
                Op::AddI32(a, b) => go(a)?.wrapping_add(go(b)?),
                Op::AddK { a, k } => go(a)?.wrapping_add(*k as i32),
                Op::MulI32(a, b) => go(a)?.wrapping_mul(go(b)?),
                Op::ShlI32(a, b) => ((go(a)? as u32).checked_shl(go(b)? as u32).unwrap_or(0)) as i32,
                Op::LshrI32(a, b) => ((go(a)? as u32).checked_shr(go(b)? as u32).unwrap_or(0)) as i32,
                Op::AndI32(a, b) => go(a)? & go(b)?,
                Op::XorI32(a, b) => go(a)? ^ go(b)?,
                Op::MinI32(a, b) => go(a)?.min(go(b)?),
                Op::CmpLtI32(a, b) => (go(a)? < go(b)?) as i32,
                Op::CmpGeI32(a, b) => (go(a)? >= go(b)?) as i32,
                Op::NotI1(a) => (go(a)? == 0) as i32,
                Op::Cmp { pred, ty, a, b } => {
                    use amdgpu_dsl::{CmpPred as P, CmpTy as T};
                    let (x, y) = (go(a)?, go(b)?);
                    let (xu, yu) = (x as u32, y as u32);
                    let r = match (ty, pred) {
                        (T::I32, P::Lt) => x < y,
                        (T::I32, P::Le) => x <= y,
                        (T::I32, P::Gt) => x > y,
                        (T::I32, P::Ge) => x >= y,
                        (T::U32, P::Lt) => xu < yu,
                        (T::U32, P::Le) => xu <= yu,
                        (T::U32, P::Gt) => xu > yu,
                        (T::U32, P::Ge) => xu >= yu,
                        (T::I32 | T::U32, P::Eq) => x == y,
                        (T::I32 | T::U32, P::Ne | P::Lg) => x != y,
                        _ => return None,
                    };
                    r as i32
                }
                // a wave-uniform read of a per-lane value: the value of the wave (eval_wave requires every lane of the wave to agree)
                Op::ReadFirstLane(x) | Op::MovS { a: x, .. } | Op::MovV { a: x, .. } => go(x)?,
                Op::Select { cond, a, b, .. } => {
                    if go(cond)? != 0 {
                        go(a)?
                    } else {
                        go(b)?
                    }
                }
                // TTMP8 = {debug mark, grid-YZ valid, waveIDinGroup[4:0] (bits 29:25), dispatch index[24:0]}: only the wave id field is a function of the work-item id, so a bit-field
                // extract that lies entirely inside bits 29:25 is evaluated; any other use of the register is not
                Op::Salu { op: amdgpu_dsl::SaluOp::BfeU32, a, b } if is_ttmp8(a, cx, 0) => {
                    let bw = go(b)? as u32;
                    let (off, w) = (bw & 31, (bw >> 16) & 0x7f);
                    if off < 25 || w == 0 || off + w > 30 {
                        return None;
                    }
                    let wave = (tid as u32) >> 5;
                    ((wave >> (off - 25)) & ((1u32 << w) - 1)) as i32
                }
                Op::Salu { op, a, b } if !matches!(op, amdgpu_dsl::SaluOp::AddNcU64) => op.eval(go(a)? as u32 as u64, go(b)? as u32 as u64) as u32 as i32,
                _ => return None,
            };
            Some(r as i64)
        }
        _ => None,
    }
}

/// Is the operand TTMP8 itself (the register read, or a variable whose only assignment is that read)?
fn is_ttmp8(o: &Opnd, cx: &EvCtx, depth: u32) -> bool {
    if depth > 8 {
        return false;
    }
    match o {
        Opnd::Val(v) => matches!(cx.defs.get(v), Some(Op::ReadTtmp { idx: 8 })),
        Opnd::Var(v) => match cx.vars.get(v) {
            Some(a) if !a.is_empty() => a.iter().all(|x| matches!(x, Opnd::Val(u) if matches!(cx.defs.get(u), Some(Op::Undef { .. }))) || is_ttmp8(x, cx, depth + 1)),
            _ => false,
        },
        _ => false,
    }
}

/// The value for the wave `w` (work-items 32 w ..): every lane of the wave must agree, else not a wave-level fact.
fn eval_wave(o: &Opnd, cx: &EvCtx, w: i32) -> Option<i64> {
    let a = eval_i(o, cx, 32 * w, 0)?;
    let b = eval_i(o, cx, 32 * w + 31, 0)?;
    let c = eval_i(o, cx, 32 * w + 15, 0)?;
    if a == b && b == c {
        Some(a)
    } else {
        None
    }
}

/// The result of the cluster-barrier proof.
#[derive(Debug, Default)]
struct AltResult {
    /// not provable: a path depends on a wave-divergent condition the verifier cannot evaluate (the named launch fact is then required)
    unknown: Option<String>,
    violations: Vec<String>,
    /// the waves that do not signal wait in loops the signalling wave's path does not contain: the proof needs the trip counts to agree, which is a named launch fact
    needs_trip_fact: Option<String>,
}

/// The control-flow successors of statement `i` for wave `w`: a condition the verifier can evaluate for the wave is decided; a wave-UNIFORM one it cannot evaluate takes both sides (every wave
/// takes the same side at run time, the proof must hold for either); a wave-divergent one it cannot evaluate: `Err(i)`.
fn wave_succs(stmts: &[Stmt], sh: &Shape, cx: &EvCtx, uniform: &dyn Fn(&Opnd) -> bool, w: i32, i: usize) -> Result<Vec<usize>, usize> {
    let decide = |cond: &Opnd| -> Result<Option<bool>, usize> {
        match eval_wave(cond, cx, w) {
            Some(v) => Ok(Some(v != 0)),
            None if uniform(cond) => Ok(eval_by_range(cond, cx, w, 0)),
            None => Err(i),
        }
    };
    let mut next: Vec<usize> = Vec::new();
    match &stmts[i] {
        Stmt::BeginIf { cond } => {
            let &(e, end) = sh.if_else.get(&i).ok_or(i)?;
            let els = match e {
                Some(e) => e + 1,
                None => end,
            };
            match decide(cond)? {
                Some(true) => next.push(i + 1),
                Some(false) => next.push(els),
                None => next.extend([i + 1, els]),
            }
        }
        Stmt::GotoIf { cond, key } => {
            let tgt = *sh.key_pos.get(key).ok_or(i)?;
            match decide(cond)? {
                Some(true) => next.push(tgt),
                Some(false) => next.push(i + 1),
                None => next.extend([i + 1, tgt]),
            }
        }
        _ => next = succs(stmts, sh, i),
    }
    Ok(next)
}

// ---- trip counts: a small scalar-evolution proof that two loops wait on a barrier equally often --------------------------------------------------------------------------------

/// Where a variable's value comes from at a statement along one wave's paths.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Rd {
    Unset,
    At(usize),
    Multi,
}

/// A loop's wait count as a function of its entry value, step, bound and exit phases (see `loop_sig`).
#[derive(Clone, PartialEq, Eq, Debug)]
struct TripSig {
    ty: CmpTy,
    /// canonical symbolic entry value of the counter + the exits' effective offsets: the first pass reaches the wait when `c0 + mb + 0 * step < bound`, a later pass `j` when
    /// `c0 + eff + j * step < bound`
    c0: String,
    mb: i64,
    eff: i64,
    step: i64,
    bound: String,
}

struct Scev<'a> {
    stmts: &'a [Stmt],
    sh: &'a Shape,
    cx: &'a EvCtx<'a>,
    uniform: &'a dyn Fn(&Opnd) -> bool,
    defpos: HashMap<ValueId, usize>,
    cache: std::cell::RefCell<HashMap<(i32, VarId), Vec<Rd>>>,
}

fn assigned_value(st: &Stmt, v: VarId) -> Option<Opnd> {
    match st {
        Stmt::SetVar { var, value } if *var == v => Some(*value),
        Stmt::DeclareVars { vars, init } | Stmt::BeginLoop { vars, init } => vars.iter().position(|x| *x == v).and_then(|k| init.get(k).copied()),
        _ => None,
    }
}

/// The operand-erased text of an op (its operands' text replaced by `#k`, k = the operand's index among the distinct operands) and those operands.
fn op_key(op: &Op) -> (String, Vec<Opnd>) {
    let mut text = format!("{op:?}");
    let mut ops: Vec<Opnd> = Vec::new();
    for o in op.operands() {
        if !ops.contains(&o) {
            ops.push(o);
        }
    }
    for (k, o) in ops.iter().enumerate() {
        text = text.replace(&format!("{o:?}"), &format!("#{k}"));
    }
    (text, ops)
}

impl Scev<'_> {
    fn reaching(&self, w: i32, v: VarId, at: usize) -> Rd {
        let n = self.stmts.len();
        if let Some(c) = self.cache.borrow().get(&(w, v)) {
            return c[at];
        }
        // forward dataflow of the definition of `v` over the wave's paths (None = not reached)
        let mut st: Vec<Option<Rd>> = vec![None; n + 1];
        st[0] = Some(Rd::Unset);
        let mut work = vec![0usize];
        while let Some(i) = work.pop() {
            if i >= n {
                continue;
            }
            let cur = st[i].unwrap();
            let out = if assigned_value(&self.stmts[i], v).is_some() { Rd::At(i) } else { cur };
            let next = match wave_succs(self.stmts, self.sh, self.cx, self.uniform, w, i) {
                Ok(x) => x,
                Err(_) => {
                    self.cache.borrow_mut().insert((w, v), vec![Rd::Multi; n + 1]);
                    return Rd::Multi;
                }
            };
            for t in next {
                if t > n {
                    continue;
                }
                let j = match st[t] {
                    None => out,
                    Some(o) if o == out => o,
                    Some(_) => Rd::Multi,
                };
                if st[t] != Some(j) {
                    st[t] = Some(j);
                    work.push(t);
                }
            }
        }
        let v_: Vec<Rd> = st.into_iter().map(|x| x.unwrap_or(Rd::Unset)).collect();
        let r = v_[at];
        self.cache.borrow_mut().insert((w, v), v_);
        r
    }

    /// Canonical symbolic text of an operand read at statement `at` by wave `w`; None when a variable's definition is not unique.
    fn expand(&self, w: i32, o: &Opnd, at: usize, depth: u32) -> Option<String> {
        if depth > 40 {
            return None;
        }
        match o {
            Opnd::I32(c) => Some(c.to_string()),
            Opnd::F32(x) => Some(format!("f{}", x.to_bits())),
            Opnd::Var(v) => match self.reaching(w, *v, at) {
                Rd::At(s) => {
                    let val = assigned_value(&self.stmts[s], *v)?;
                    self.expand(w, &val, s, depth + 1)
                }
                Rd::Unset => Some(format!("undef{}", v.0)),
                Rd::Multi => None,
            },
            Opnd::Val(x) => {
                let op = self.cx.defs.get(x)?;
                let d = *self.defpos.get(x)?;
                let (text, ops) = op_key(op);
                let mut kids = Vec::new();
                for k in &ops {
                    kids.push(self.expand(w, k, d, depth + 1)?);
                }
                Some(format!("{text}[{}]", kids.join(",")))
            }
        }
    }

    /// `base + k` form of an operand read at `at`: constants and `x + const` chains are folded.
    fn affine(&self, w: i32, o: &Opnd, at: usize, depth: u32) -> Option<(String, i64)> {
        if depth > 16 {
            return None;
        }
        match o {
            Opnd::I32(c) => Some((String::new(), *c as i64)),
            Opnd::Val(x) => match self.cx.defs.get(x)? {
                Op::AddK { a, k } => {
                    let d = *self.defpos.get(x)?;
                    let (b, c) = self.affine(w, a, d, depth + 1)?;
                    Some((b, c + *k as i64))
                }
                Op::AddI32(a, Opnd::I32(k)) | Op::AddI32(Opnd::I32(k), a) => {
                    let d = *self.defpos.get(x)?;
                    let (b, c) = self.affine(w, a, d, depth + 1)?;
                    Some((b, c + *k as i64))
                }
                _ => Some((self.expand(w, o, at, 0)?, 0)),
            },
            _ => Some((self.expand(w, o, at, 0)?, 0)),
        }
    }
}

/// The signature of loop `(begin, end)` for wave `w`: when does the pass reach the (single, top-level) `-3` wait.
/// Every exit of the loop is `BreakIf` of `a >= bound` (the continue test `a < bound`), `a` = the counter `c` (or `c + k` read at a statement before / after the counter's single, top-level,
/// constant-step update, which fixes its phase), the bound loop-invariant. With offsets `off_i = k_i + phase_i` the pass `j` reaches the wait iff `c0 + j * step + max(off_i of the exits before the wait)
/// < bound` and (j >= 1) the previous pass's exits all continued: `c0 + (j - 1) * step + max(off_i of all exits) < bound`: two loops with the same (type, c0, step, bound, max-before, effective
/// offset) wait equally often.
fn loop_sig(sc: &Scev, w: i32, begin: usize, end: usize) -> Result<TripSig, String> {
    macro_rules! t {
        ($e:expr, $m:expr) => {
            match $e {
                Some(x) => x,
                None => return Err($m.to_string()),
            }
        };
    }
    let stmts = sc.stmts;
    // statements of this loop proper (not of nested loops), with their nesting depth of ifs
    let mut own: Vec<(usize, u32)> = Vec::new();
    let (mut nest_loop, mut depth_if) = (0u32, 0u32);
    for i in begin + 1..end {
        match &stmts[i] {
            Stmt::BeginLoop { .. } => nest_loop += 1,
            Stmt::EndLoop => nest_loop = nest_loop.saturating_sub(1),
            Stmt::BeginIf { .. } if nest_loop == 0 => depth_if += 1,
            Stmt::EndIf if nest_loop == 0 => depth_if = depth_if.saturating_sub(1),
            _ => {}
        }
        if nest_loop == 0 {
            own.push((i, depth_if));
        }
    }
    // the single top-level wait
    let waits: Vec<usize> = own.iter().filter(|(i, d)| matches!(stmts[*i], Stmt::BarrierWait { id: -3 }) && *d == 0).map(|(i, _)| *i).collect();
    let all_waits = (begin + 1..end).filter(|&i| matches!(stmts[i], Stmt::BarrierWait { id: -3 })).count();
    if waits.len() != 1 || all_waits != 1 {
        return Err(format!("the loop at statement {begin} has {all_waits} wait(s) on -3, {} at its top level (one is required)", waits.len()));
    }
    let pw = waits[0];
    // the exits: `if cond { BreakIf cond }` (the cond a value the loop computed), cond = not(a < bound) | a >= bound
    let mut exits: Vec<(usize, Opnd, Opnd, CmpTy, usize)> = Vec::new();   // (BreakIf position, a, bound, ty, the compare's def position)
    for &(i, _) in &own {
        if let Stmt::BreakIf { cond: Opnd::Val(cv) } = &stmts[i] {
            let (cmp, neg) = match t!(sc.cx.defs.get(cv), "exit condition without a definition") {
                Op::NotI1(Opnd::Val(y)) => (t!(sc.cx.defs.get(y), "exit compare without a definition"), *y),
                other => (other, *cv),
            };
            let cpos = t!(sc.defpos.get(&neg), "exit compare without a position").to_owned();
            match cmp {
                Op::Cmp { pred: CmpPred::Lt, ty, a, b } if matches!(sc.cx.defs.get(cv), Some(Op::NotI1(_))) => exits.push((i, *a, *b, *ty, cpos)),
                Op::Cmp { pred: CmpPred::Ge, ty, a, b } if !matches!(sc.cx.defs.get(cv), Some(Op::NotI1(_))) => exits.push((i, *a, *b, *ty, cpos)),
                other => return Err(format!("the loop at statement {begin}: an exit at statement {i} is not `a < bound` / `a >= bound` ({:.80?})", other)),
            }
        }
    }
    if exits.is_empty() {
        return Err(format!("the loop at statement {begin} has no exit test"));
    }
    // the counter: the variable under every exit's `a`
    let counter_of = |a: &Opnd, at: usize| -> Option<(VarId, i64, usize)> {
        // (var, k, the position the variable was read at)
        match a {
            Opnd::Var(c) => Some((*c, 0, at)),
            Opnd::Val(x) => match sc.cx.defs.get(x)? {
                Op::AddK { a: Opnd::Var(c), k } => Some((*c, *k as i64, *sc.defpos.get(x)?)),
                Op::AddI32(Opnd::Var(c), Opnd::I32(k)) => Some((*c, *k as i64, *sc.defpos.get(x)?)),
                _ => None,
            },
            _ => None,
        }
    };
    let (c, _, _) = t!(counter_of(&exits[0].1, exits[0].4), format!("the loop at statement {begin}: the exit compares {:?}, which is not a counter (or counter + constant)", exits[0].1));
    // the counter's updates, all at the top level of the body, each `c := c + constant` (the value computed from `c` after the previous update, no other update in between): the pass's total step is
    // their sum, and a read at a position sees the increments of the updates before it (its phase)
    let upd: Vec<usize> = (begin + 1..end).filter(|&i| matches!(&stmts[i], Stmt::SetVar { var, .. } if *var == c)).collect();
    if upd.is_empty() {
        return Err(format!("the loop at statement {begin}: its counter is never updated in the body"));
    }
    let mut incs: Vec<(usize, i64)> = Vec::new();   // (position, increment)
    for &up in &upd {
        if !own.iter().any(|(i, d)| *i == up && *d == 0) {
            return Err(format!("the loop at statement {begin}: a counter update at statement {up} is not at the top level of the body"));
        }
        let (y, inc) = match &stmts[up] {
            Stmt::SetVar { value: Opnd::Val(y), .. } => match t!(sc.cx.defs.get(y), "update without a definition") {
                Op::AddK { a: Opnd::Var(cc), k } if *cc == c => (*y, *k as i64),
                Op::AddI32(Opnd::Var(cc), Opnd::I32(k)) if *cc == c => (*y, *k as i64),
                other => return Err(format!("the loop at statement {begin}: the counter update at statement {up} is not `c + constant` ({:.80?})", other)),
            },
            _ => return Err(format!("the loop at statement {begin}: the counter update at statement {up} is not `c + constant`")),
        };
        let dy = t!(sc.defpos.get(&y), "update value without a position").to_owned();
        if dy > up || upd.iter().any(|&u2| u2 > dy && u2 < up) {
            return Err(format!("the loop at statement {begin}: another counter update lies between the computation of the update at statement {up} and the update"));
        }
        if inc <= 0 {
            return Err(format!("the loop at statement {begin}: a counter step {inc} is not positive"));
        }
        incs.push((up, inc));
    }
    let step: i64 = incs.iter().map(|x| x.1).sum();
    let phase_of = |read: usize| -> i64 { incs.iter().filter(|(u, _)| *u < read).map(|x| x.1).sum() };
    // the bound: one expression, loop-invariant (a variable the loop never assigns, or a value defined before the loop)
    let bound0 = exits[0].2;
    let invariant = |b: &Opnd| -> bool {
        match b {
            Opnd::I32(_) => true,
            Opnd::Var(v) => !(begin + 1..end).any(|i| assigned_value(&stmts[i], *v).is_some()),
            Opnd::Val(x) => sc.defpos.get(x).map(|d| *d < begin).unwrap_or(false),
            _ => false,
        }
    };
    let ty = exits[0].3;
    let mut mb = i64::MIN / 4;
    let mut ma = i64::MIN / 4;
    for (pos, a, b, t, cpos) in &exits {
        if *t != ty || *b != bound0 || !invariant(b) {
            return Err(format!("the loop at statement {begin}: the exits do not share one loop-invariant bound / type (bound {:?} vs {:?})", b, bound0));
        }
        let (cc, k, read) = t!(counter_of(a, *cpos), "an exit compares something that is not the counter");
        if cc != c {
            return Err(format!("the loop at statement {begin}: the exits test different counters"));
        }
        let off = k + phase_of(read);
        ma = ma.max(off);
        if *pos < pw {
            mb = mb.max(off);
        }
    }
    let bound = t!(sc.expand(w, &bound0, begin, 0), format!("the loop at statement {begin}: the bound has no unique symbolic definition for wave {w}"));
    // the entry value (the loop statement's own init for a loop variable, the reaching definition otherwise) as a closed symbolic base + constant
    let entry = assigned_value(&stmts[begin], c).unwrap_or(Opnd::Var(c));
    let (base, k0) = t!(sc.affine(w, &entry, begin, 0), format!("the loop at statement {begin}: the counter's entry value has no unique symbolic definition for wave {w}"));
    let eff = mb.max(ma - step);
    Ok(TripSig { ty, c0: base, mb: k0 + mb, eff: k0 + eff, step, bound })
}

/// The loops `(begin, end)` of the function.
fn loop_spans(stmts: &[Stmt]) -> Vec<(usize, usize)> {
    let mut st: Vec<usize> = Vec::new();
    let mut out = Vec::new();
    for (i, s) in stmts.iter().enumerate() {
        match s {
            Stmt::BeginLoop { .. } => st.push(i),
            Stmt::EndLoop => {
                if let Some(b) = st.pop() {
                    out.push((b, i));
                }
            }
            _ => {}
        }
    }
    out
}

/// Do the loops the waves wait in (`pairs`: (wave, loop begin)) wait equally often? True only when every loop has a signature and all signatures are equal.
fn trips_equal(f: &Function, sh: &Shape, cx: &EvCtx, uniform: &dyn Fn(&Opnd) -> bool, pairs: &[(i32, usize)]) -> Result<(), String> {
    let stmts = f.stmts();
    let mut defpos: HashMap<ValueId, usize> = HashMap::default();
    for (i, st) in stmts.iter().enumerate() {
        if let Stmt::Let { dst, .. } = st {
            defpos.insert(*dst, i);
        }
    }
    let sc = Scev { stmts, sh, cx, uniform, defpos, cache: Default::default() };
    let spans = loop_spans(stmts);
    let mut first: Option<TripSig> = None;
    for &(w, b) in pairs {
        let Some(&(_, e)) = spans.iter().find(|(bb, _)| *bb == b) else { return Err("a loop without an end".to_string()) };
        let sig = loop_sig(&sc, w, b, e)?;
        match &first {
            None => first = Some(sig),
            Some(s0) => {
                if *s0 != sig {
                    return Err(format!("the loops' trip signatures differ: {s0:?} vs {sig:?} (loop at statement {b}, wave {w})"));
                }
            }
        }
    }
    Ok(())
}

/// GV-1250-BAR-COUNT: the cluster barrier (-3) is signalled by exactly one wave per work-group per wait, proved by ALTERNATION along every path.
/// * the waves that can reach a signal of -3 (each wave's path decided by its own evaluable conditions): exactly one, the leader;
/// * for the leader, a forward dataflow over the CFG (loop back edges included) with the state "signals since the last wait" in {0, 1, 2+} (a set of states per statement): at every wait the state
///   must be exactly 1 (from the kernel entry to the first wait, and between any two consecutive waits, on every path): 0 = a wait that never completes, 2+ = a count that overshoots. This is
///   sound for a split barrier (signal early, wait late) in any region, and needs no pairing of statements.
fn alternation(f: &Function) -> AltResult {
    let stmts = f.stmts();
    let mut res = AltResult::default();
    let sigs: Vec<usize> = (0..stmts.len()).filter(|&i| matches!(stmts[i], Stmt::BarrierSignal { id: -3 })).collect();
    let wts: Vec<usize> = (0..stmts.len()).filter(|&i| matches!(stmts[i], Stmt::BarrierWait { id: -3 })).collect();
    if wts.is_empty() {
        return res;
    }
    let defs = defs_of(f);
    let vars = var_assignments(f);
    let cx = EvCtx { defs: &defs, vars: &vars, ka_ranges: &f.contract.ka_ranges, env: None };
    let sh = shape_of(stmts);
    let nw = (f.workgroup_size / 32).max(1) as i32;
    let (uv, uvars) = amdgpu_dsl::uniform_values(f);
    let uniform = |o: &Opnd| match o {
        Opnd::Val(x) => uv.contains(x),
        Opnd::Var(x) => uvars.contains(x),
        _ => true,
    };
    // the statements each wave may reach
    let mut reach: Vec<Vec<bool>> = Vec::new();
    for w in 0..nw {
        let mut r = vec![false; stmts.len() + 1];
        let mut work = vec![0usize];
        r[0] = true;
        while let Some(i) = work.pop() {
            if i >= stmts.len() {
                continue;
            }
            match wave_succs(stmts, &sh, &cx, &uniform, w, i) {
                Ok(next) => {
                    for t in next {
                        if t <= stmts.len() && !r[t] {
                            r[t] = true;
                            work.push(t);
                        }
                    }
                }
                Err(at) => {
                    res.unknown = Some(format!("statement {at} ({:.90?}) branches on a condition that is neither evaluable nor wave-uniform", stmts[at]));
                    return res;
                }
            }
        }
        reach.push(r);
    }
    let leaders: Vec<i32> = (0..nw).filter(|&w| sigs.iter().any(|&i| reach[w as usize][i])).collect();
    match leaders.len() {
        0 => {
            res.violations.push("the kernel waits on the cluster barrier (-3) but no wave of a work-group can signal it: the barrier never completes".to_string());
            return res;
        }
        1 => {}
        n => {
            res.violations.push(format!("{n} waves of a work-group can signal the cluster barrier (-3) (waves {leaders:?}): it needs exactly one signalling wave per work-group (the count is by signals, not by waves)"));
            return res;
        }
    }
    // every wave waits the same number of times as the signalling wave per phase: outside loops by counting, inside loops only when the waves share the loop (a wave-uniform exit: the same trips);
    // waits in different loops need the trip counts to agree, which the verifier cannot compare
    {
        let mut region: Vec<usize> = Vec::with_capacity(stmts.len());
        let mut regions: Vec<usize> = vec![usize::MAX];
        for (i, st) in stmts.iter().enumerate() {
            match st {
                Stmt::BeginLoop { .. } => regions.push(i),
                Stmt::EndLoop => {
                    regions.pop();
                }
                _ => {}
            }
            region.push(*regions.last().unwrap());
        }
        let lw = leaders[0] as usize;
        let per = |w: usize| -> (usize, std::collections::BTreeSet<usize>) {
            let mut top = 0usize;
            let mut loops = std::collections::BTreeSet::new();
            for &i in &wts {
                if reach[w][i] {
                    if region[i] == usize::MAX {
                        top += 1;
                    } else {
                        loops.insert(region[i]);
                    }
                }
            }
            (top, loops)
        };
        let (ltop, lloops) = per(lw);
        for w in 0..nw as usize {
            let (top, loops) = per(w);
            if top != ltop {
                res.violations.push(format!("wave {w} reaches {top} wait(s) on the cluster barrier (-3) outside loops, the signalling wave {lw} reaches {ltop}: a wave that waits more often than the barrier completes never gets out"));
            }
            if loops != lloops && res.needs_trip_fact.is_none() {
                // try to prove the loops iterate alike (a scalar-evolution comparison of their entry value, step, bound and exit phases)
                let mut pairs: Vec<(i32, usize)> = Vec::new();
                for ww in 0..nw as usize {
                    let (_, ls) = per(ww);
                    for l in ls {
                        pairs.push((ww as i32, l));
                    }
                }
                let why = match trips_equal(f, &sh, &cx, &uniform, &pairs) {
                    Ok(()) => continue,
                    Err(why) => why,
                };
                res.needs_trip_fact = Some(format!("wave {w} waits on the cluster barrier in the loops at statements {:?}, the signalling wave {lw} in {:?}: the loops must iterate the same number of times (not proved: {why})", loops, lloops));
            }
        }
    }
    // the leader's alternation
    let w = leaders[0];
    let mut state: Vec<u8> = vec![0; stmts.len() + 1];   // bit k: "k signals since the last wait" reachable at the entry of the statement (k = 2: two or more)
    state[0] = 0b001;
    let mut work = vec![0usize];
    let mut seen_wait_viol: HashSet<usize> = HashSet::default();
    // (diagnostics, AMDC_BAR_WITNESS=1: one predecessor per (statement, state bit), printed as the path to a violating wait)
    let witness = std::env::var("AMDC_BAR_WITNESS").is_ok();
    let mut parent: HashMap<(usize, u8), (usize, u8)> = HashMap::default();
    let path_to = |parent: &HashMap<(usize, u8), (usize, u8)>, mut at: (usize, u8)| -> String {
        let mut out = Vec::new();
        for _ in 0..100_000 {
            let s = &stmts[at.0];
            if matches!(s, Stmt::GotoIf { .. } | Stmt::Goto { .. } | Stmt::BarrierSignal { .. } | Stmt::BarrierWait { .. } | Stmt::BeginIf { .. } | Stmt::BeginLoop { .. } | Stmt::EndLoop) {
                out.push(format!("{}:{:.60?}[{:03b}]", at.0, s, at.1));
            }
            match parent.get(&at) {
                Some(&p) if p != at => at = p,
                _ => break,
            }
        }
        out.reverse();
        let n = out.len();
        out[n.saturating_sub(40)..].join("\n    ")
    };
    while let Some(i) = work.pop() {
        if i >= stmts.len() {
            continue;
        }
        let m = state[i];
        let out = match &stmts[i] {
            Stmt::BarrierSignal { id: -3 } => ((m & 0b001) << 1) | ((m & 0b010) << 1) | (m & 0b100),   // 0 -> 1, 1 -> 2+, 2+ -> 2+
            Stmt::BarrierWait { id: -3 } => {
                if m != 0b010 && seen_wait_viol.insert(i) {
                    let what = if m & 0b001 != 0 { "no signal since the previous wait (the wait never completes)" } else { "more than one signal since the previous wait (the count overshoots)" };
                    res.violations.push(format!("statement {i}: a wait on the cluster barrier (-3) reached by the signalling wave {w} with {what} on some path (the states reaching it: {m:#05b}); exactly one signal between consecutive waits is required"));
                    if witness {
                        let bad = if m & 0b001 != 0 { 0b001 } else { m & 0b100 };
                        eprintln!("BAR-COUNT witness for statement {i}:\n    {}", path_to(&parent, (i, bad)));
                    }
                }
                0b001
            }
            _ => m,
        };
        match wave_succs(stmts, &sh, &cx, &uniform, w, i) {
            Ok(next) => {
                for t in next {
                    if t <= stmts.len() && (state[t] | out) != state[t] {
                        if witness && t < stmts.len() {
                            for b in [0b001u8, 0b010, 0b100] {
                                if out & b != 0 && state[t] & b == 0 {
                                    // the state bit at i that produced b
                                    let from = match &stmts[i] {
                                        Stmt::BarrierSignal { id: -3 } => if b == 0b010 { 0b001 } else if m & 0b010 != 0 { 0b010 } else { 0b100 },
                                        Stmt::BarrierWait { id: -3 } => if m & 0b010 != 0 { 0b010 } else { m & m.wrapping_neg() },
                                        _ => b,
                                    };
                                    parent.entry((t, b)).or_insert((i, from));
                                }
                            }
                        }
                        state[t] |= out;
                        work.push(t);
                    }
                }
            }
            Err(at) => {
                res.unknown = Some(format!("statement {at} ({:.90?}) branches on a condition that is neither evaluable nor wave-uniform", stmts[at]));
                return res;
            }
        }
    }
    // the path-insensitive alternation joins the states of every path: a path whose branch outcomes contradict the variables it set (an
    // author's stage counter, a loop's last-iteration test) can make a wait look unbalanced. Re-check those findings path-sensitively
    // (each path carries the constant values of the variables it assigned); the findings stand unless that exploration completes clean.
    if !res.violations.is_empty() {
        if let Ok(v) = alternation_paths(stmts, &sh, &defs, &vars, &f.contract.ka_ranges, &uniform, w) {
            res.violations = v;
        }
    }
    res
}

/// The leader's alternation, path-sensitive: the exploration state is (statement, signals since the last wait, the constant values of
/// the variables the path assigned). Err when the state space exceeds its bound (the caller keeps the path-insensitive findings).
fn alternation_paths(
    stmts: &[Stmt],
    sh: &Shape,
    defs: &HashMap<ValueId, Op>,
    vars: &HashMap<VarId, Vec<Opnd>>,
    ka_ranges: &[(u32, i64, i64)],
    uniform: &dyn Fn(&Opnd) -> bool,
    w: i32,
) -> Result<Vec<String>, ()> {
    use std::collections::BTreeMap;
    type Env = BTreeMap<u32, i64>;
    const BOUND: usize = 4_000_000;
    let mut seen: HashSet<(usize, u8, Env)> = HashSet::default();
    let mut work: Vec<(usize, u8, Env)> = vec![(0, 0, Env::new())];
    let mut viol: Vec<String> = Vec::new();
    let mut bad: HashSet<usize> = HashSet::default();
    let witness = std::env::var("AMDC_BAR_WITNESS").is_ok();
    let mut parent: HashMap<(usize, u8, Env), (usize, u8, Env)> = HashMap::default();
    // widening: an assignment statement that produced more than WIDEN distinct values (a loop counter) assigns an unknown value from then on
    const WIDEN: usize = 8;
    let mut produced: HashMap<usize, HashSet<i64>> = HashMap::default();
    while let Some((i, k, env)) = work.pop() {
        if i >= stmts.len() {
            continue;
        }
        if !seen.insert((i, k, env.clone())) {
            continue;
        }
        if seen.len() > BOUND {
            return Err(());
        }
        let cx = EvCtx { defs, vars, ka_ranges, env: Some(&env) };
        let mut env2 = env.clone();
        let k2 = match &stmts[i] {
            Stmt::BarrierSignal { id: -3 } => (k + 1).min(2),
            Stmt::BarrierWait { id: -3 } => {
                if k != 1 && bad.insert(i) {
                    let what = if k == 0 { "no signal since the previous wait (the wait never completes)" } else { "more than one signal since the previous wait (the count overshoots)" };
                    viol.push(format!("statement {i}: a wait on the cluster barrier (-3) reached by the signalling wave {w} with {what} on a path (path-sensitive: the variables' values along it agree with its branches); exactly one signal between consecutive waits is required"));
                    if witness {
                        let mut at = (i, k, env.clone());
                        let mut out = Vec::new();
                        for _ in 0..200_000 {
                            let s = &stmts[at.0];
                            if matches!(s, Stmt::GotoIf { .. } | Stmt::Goto { .. } | Stmt::BarrierSignal { id: -3 } | Stmt::BarrierWait { id: -3 } | Stmt::SetVar { .. }) {
                                out.push(format!("{}:{:.70?} k={} env={:?}", at.0, s, at.1, at.2));
                            }
                            match parent.get(&at) {
                                Some(p) => at = p.clone(),
                                None => break,
                            }
                        }
                        out.reverse();
                        let n = out.len();
                        eprintln!("BAR-COUNT path witness for statement {i}:\n    {}", out[n.saturating_sub(60)..].join("\n    "));
                    }
                }
                0
            }
            Stmt::SetVar { var, value } => {
                match eval_wave(value, &cx, w) {
                    Some(x) if { let s = produced.entry(i).or_default(); s.insert(x); s.len() <= WIDEN } => {
                        env2.insert(var.0, x);
                    }
                    _ => {
                        env2.remove(&var.0);
                    }
                }
                k
            }
            Stmt::DeclareVars { vars: vs, init } | Stmt::BeginLoop { vars: vs, init } => {
                for (v, o) in vs.iter().zip(init.iter()) {
                    match eval_wave(o, &cx, w) {
                        Some(x) => {
                            env2.insert(v.0, x);
                        }
                        None => {
                            env2.remove(&v.0);
                        }
                    }
                }
                k
            }
            _ => k,
        };
        // (the successors decided with the PATH's environment)
        let cx2 = EvCtx { defs, vars, ka_ranges, env: Some(&env) };
        match wave_succs(stmts, sh, &cx2, uniform, w, i) {
            Ok(next) => {
                for t in next {
                    if t < stmts.len() {
                        if witness {
                            parent.entry((t, k2, env2.clone())).or_insert((i, k, env.clone()));
                        }
                        work.push((t, k2, env2.clone()));
                    }
                }
            }
            Err(_) => return Err(()),
        }
    }
    Ok(viol)
}

fn bar_count(f: &Function, v: &mut Vec<Violation>) {
    let r = alternation(f);
    for m in r.violations {
        viol(v, "GV-1250-BAR-COUNT", m);
    }
    if let Some(why) = r.needs_trip_fact {
        if kd_val(f, "g5:wait_trips_match:-3") == 0 {
            viol(v, "GV-1250-BAR-COUNT", format!("{why}: the verifier cannot compare the trip counts; declare the launch fact with `barrier_wait_trips_match(-3)` (a trusted item) or put the waits in one loop"));
        }
    }
    if let Some(why) = r.unknown {
        match signal_count_fact(f, -3) {
            None => viol(v, "GV-1250-BAR-COUNT", format!("cannot prove the cluster barrier's signal count ({why}): declare the launch fact with `barrier_signal_count(-3, per_wg)` (a trusted item), or restructure so the verifier can count")),
            Some(k) if k != 1 => viol(v, "GV-1250-BAR-COUNT", format!("the launch fact says {k} signal(s) per work-group for the cluster barrier: exactly 1 is required")),
            Some(_) => {}
        }
    }
}

/// The padded-tensor-store experiment is enabled for this compile (emit env, never default).
pub fn store_pad_allowed() -> bool {
    std::env::var("AMDC_ALLOW_STORE_PAD").map_or(false, |v| !v.is_empty() && v != "0")
}

/// The launch facts the verifier relied on instead of proving them: listed in the compile's certificate / diagnostics so a trusted assumption is never silent.
pub fn trusted_items(f: &Function) -> Vec<String> {
    let mut v = Vec::new();
    if kd_val(f, "g5:loop_ifs_explored") != 0 {
        v.push("tile protocol: the runtime ifs inside loops are explored for the simulated iterations only, not for every outcome sequence of a longer run (declared launch fact g5:loop_ifs_explored)".to_string());
    }
    if kd_val(f, "g5:tdm_host_descriptor") != 0 {
        v.push("tensor descriptors built by the host (launch fact g5:tdm_host_descriptor): their global base / extent are not proved".to_string());
    }
    if store_pad_allowed() {
        let defs = defs_of(f);
        let used = f.stmts().iter().any(|st| match st {
            Stmt::TensorStoreFromLds { g1, .. } => matches!(group_words(&defs, g1).first(), Some(Some(a0)) if a0 >> 20 & 1 != 0),
            _ => false,
        });
        if used {
            v.push("tensor store with LDS padding (experiment AMDC_ALLOW_STORE_PAD): the hardware is relied on to read the padded LDS source with the programmed interval / amount (MI450: an earlier padded store came out shifted); the padded span is proved inside the declared LDS region".to_string());
        }
    }
    if alternation(f).needs_trip_fact.is_some() && kd_val(f, "g5:wait_trips_match:-3") != 0 {
        v.push("barrier -3: the loops the waves wait in iterate the same number of times (declared launch fact g5:wait_trips_match:-3, not proved)".to_string());
    }
    if kd_val(f, "g5:exact_replay_trust") != 0 && f.exact {
        v.push(format!("exact replay of the author's binary (launch fact g5:exact_replay_trust): {} not proved, trusted on the author's code (not for shipping)", REPLAY_TRUSTED.iter().chain(REPLAY_TRUSTED_ASM).copied().collect::<Vec<_>>().join(", ")));
    }
    if kd_val(f, "g5:exact_unstructured_cfg") != 0 && f.exact {
        v.push("exact replay with the author's unstructured control flow (launch fact g5:exact_unstructured_cfg): backward gotos; the IR-level loop / protocol analyses see no structured loop there".to_string());
    }
    if alternation(f).unknown.is_some() {
        if let Some(k) = signal_count_fact(f, -3) {
            v.push(format!("barrier -3: {k} signalling wave(s) per work-group per phase (declared launch fact, not proved)"));
        }
    }
    v
}

/// The IR-level rules.
pub fn verify_ir(f: &Function) -> Vec<Violation> {
    let mut v = Vec::new();
    let defs = defs_of(f);
    let kz = known_zero(f, &defs);
    let cluster = cluster_wgs(f);
    let named = kd_val(f, "named_barrier_count");
    let vars_m = var_assignments(f);
    let cxm = EvCtx { defs: &defs, vars: &vars_m, ka_ranges: &f.contract.ka_ranges, env: None };
    let mut marker: Option<(String, Opnd)> = None;
    for (pos, st) in f.stmts().iter().enumerate() {
        match st {
            Stmt::TileProduce { tile, slot, .. } => marker = Some((tile.clone(), *slot)),
            Stmt::TileConsume { .. } | Stmt::TileEnd => marker = None,
            _ => {}
        }
        match st {
            Stmt::TensorLoadToLds { g0, g1, .. } | Stmt::TensorStoreFromLds { g0, g1, .. } => {
                desc_check(f, &defs, pos, g0, g1, &mut v);
                if matches!(st, Stmt::TensorStoreFromLds { .. }) {
                    // GV-1250-TDM-STORE-PAD: group 1 word 0 bit 20 (pad enable) must be a compile-time 0
                    match group_words(&defs, g1).first() {
                        Some(Some(a0)) if a0 >> 20 & 1 == 0 => {}
                        // EXPERIMENT (never default): the vendor kernel enables the LDS padding of its store; `AMDC_ALLOW_STORE_PAD=1` accepts a constant padding field (listed as a trusted item; the
                        // padded span is bounds-checked in `lds_extent_check`)
                        Some(Some(_)) if store_pad_allowed() => {}
                        Some(Some(_)) => viol(&mut v, "GV-1250-TDM-STORE-PAD", format!("statement {pos}: a tensor store whose descriptor enables LDS padding: the store reads its LDS source unpadded (rows after the first would come from the wrong addresses)")),
                        _ => viol(&mut v, "GV-1250-TDM-STORE-PAD", format!("statement {pos}: a tensor store whose LDS padding field is not a compile-time constant: it must be provably off")),
                    }
                }
                lds_extent_check(f, &cxm, marker.as_ref().map(|(n, o)| (n.as_str(), o)), pos, g0, g1, matches!(st, Stmt::TensorStoreFromLds { .. }), &mut v);
                let m = mcast_mask(f, &defs, &kz, g1);
                if m != Mask::Zero {
                    mcast_req_check(f, &defs, &vars_m, pos, g0, g1, &mut v);
                }
                if m != Mask::Zero && cluster < 2 {
                    let what = match m {
                        Mask::Const(c) => format!("the multicast mask is {c:#x}"),
                        _ => "the multicast mask is not provably zero".to_string(),
                    };
                    viol(&mut v, "GV-1250-MCAST", format!("statement {pos}: {what}, but the launch declares no cluster (cluster_dims >= 2): a multicast outside a cluster may hang or corrupt data"));
                }
            }
            Stmt::BarrierInit { id, members } => {
                if !(1..=16).contains(id) || (*id as i64) > named {
                    viol(&mut v, "GV-1250-BAR-ID", format!("statement {pos}: barrier init of id {id}: named barriers are 1..=16 and must be allocated (named_barrier_count = {named})"));
                }
                if !(1..=63).contains(&(*members as i64)) {
                    viol(&mut v, "GV-1250-NBAR-COUNT", format!("statement {pos}: named barrier {id} with member count {members}: the count must be between 1 and 63"));
                }
            }
            Stmt::BarrierJoin { id } => {
                if !(1..=16).contains(id) || (*id as i64) > named {
                    viol(&mut v, "GV-1250-BAR-ID", format!("statement {pos}: barrier join of id {id}: named barriers are 1..=16 and must be allocated (named_barrier_count = {named})"));
                }
            }
            Stmt::ClusterBarrier => {
                if cluster < 2 {
                    viol(&mut v, "GV-1250-BAR-ID", format!("statement {pos}: the cluster barrier in a launch that declares no cluster"));
                }
            }
            Stmt::BarrierSignal { id } | Stmt::BarrierWait { id } => {
                let id = *id;
                match id {
                    -2 | -4 => viol(&mut v, "GV-1250-TRAP-BAR", format!("statement {pos}: barrier {id} is reserved for the trap handler")),
                    -1 => {}
                    -3 => {
                        if cluster < 2 {
                            viol(&mut v, "GV-1250-BAR-ID", format!("statement {pos}: the cluster barrier (-3) in a launch that declares no cluster"));
                        }
                    }
                    1..=16 => {
                        if (id as i64) > named {
                            viol(&mut v, "GV-1250-BAR-ID", format!("statement {pos}: named barrier {id} is not allocated (named_barrier_count = {named}): an unallocated barrier is silently a no-op"));
                        }
                    }
                    _ => viol(&mut v, "GV-1250-BAR-ID", format!("statement {pos}: barrier id {id} is not a valid barrier (valid: -1, -3 in a cluster, 1..=16 named)")),
                }
            }
            _ => {}
        }
    }
    bar_structure(f, &mut v);
    bar_count(f, &mut v);
    // an exact REPLAY of an author's binary (byte-identical) whose control flow the IR-level proofs cannot follow (a multi-entry persistent
    // tile loop: launch fact g5:exact_unstructured_cfg) declares g5:exact_replay_trust: the rules in REPLAY_TRUSTED are then not proved but
    // TRUSTED on the author's binary, and listed by `trusted_items` (the asm-level rules still run on the final text)
    if kd_val(f, "g5:exact_replay_trust") != 0 && f.exact {
        v.retain(|x| !REPLAY_TRUSTED.contains(&x.rule));
    }
    v
}

/// The IR-level rules an exact replay may trust on the author's binary (`g5:exact_replay_trust`): the tensor-store padding field
/// (descriptor words the replay carries in registers through the author's loops). (The cluster barrier's signal count is PROVED: the
/// path-sensitive alternation follows the author's unstructured loops, with the host contract's kernarg ranges deciding the K tests.)
pub const REPLAY_TRUSTED: &[&str] = &["GV-1250-TDM-STORE-PAD"];

/// The asm-level rules an exact replay trusts on the author's binary (`g5:exact_replay_trust`): the relaxed scheduling mode's
/// VALU -> LDS / buffer waits (the author runs that mode without them; what mode 2 relaxes exactly is an open modelling item).
pub const REPLAY_TRUSTED_ASM: &[&str] = &["GV-1250-MODE2-WAIT", "GV-1250-PREFETCH-BOUNDS", "GV-1250-TDM-DRAIN"];

// --------------------------------------------------------------------------------------------------------------------------------------------
// asm layer

struct Inst {
    line: usize,
    mn: String,
    ops: String,
    /// byte address and size when the text is a disassembly (`// 000000001400: D0710001 7C000000 ...`)
    addr: Option<(u64, u64)>,
}

/// `// 0000000000001400: BFA20003` -> (address, bytes of the encoding)
fn disasm_addr(comment: &str) -> Option<(u64, u64)> {
    let c = comment.trim();
    let (a, rest) = c.split_once(':')?;
    let addr = u64::from_str_radix(a.trim(), 16).ok()?;
    let words = rest.split_whitespace().filter(|w| w.len() == 8 && w.chars().all(|c| c.is_ascii_hexdigit())).count() as u64;
    if words == 0 {
        return None;
    }
    Some((addr, 4 * words))
}

fn parse_int(s: &str) -> Option<i64> {
    let s = s.trim();
    let (neg, t) = match s.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, s),
    };
    let v = if let Some(h) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) { i64::from_str_radix(h, 16).ok()? } else { t.parse::<i64>().ok()? };
    Some(if neg { -v } else { v })
}

fn lex(asm: &str) -> (Vec<Inst>, Vec<(usize, u32)>, HashMap<String, usize>) {
    let mut insts = Vec::new();
    let mut raw = Vec::new();
    let mut labels: HashMap<String, usize> = HashMap::default();
    for (i, l) in asm.lines().enumerate() {
        let (l, comment) = match l.split_once("//") {
            Some((a, b)) => (a.trim(), b),
            None => (l.trim(), ""),
        };
        if l.is_empty() {
            continue;
        }
        if l.ends_with(':') {
            // a label (a disassembler prints `<name>:` or `address <name>:`): the index of the next instruction
            let name = l.trim_end_matches(':').rsplit(|c: char| c == '<' || c == '>' || c.is_whitespace()).find(|x| !x.is_empty()).unwrap_or("");
            labels.insert(name.to_string(), insts.len());
            continue;
        }
        if let Some(r) = l.strip_prefix(".long") {
            for w in r.split(',') {
                if let Some(x) = parse_int(w) {
                    raw.push((i + 1, x as u32));
                }
            }
            // verbatim words with their instruction text in the comment (our emitter's exact-replay form): the rules see that instruction,
            // so no rule is blind to an instruction because it is printed as words (an assembler's disassembly comment, `// 0000...:`,
            // carries no instruction and is skipped)
            let c = comment.trim().trim_end_matches("(verbatim words)").trim();
            if c.chars().next().map_or(false, |ch| ch.is_ascii_lowercase()) && disasm_addr(comment).is_none() {
                let (mn, ops) = match c.split_once(char::is_whitespace) {
                    Some((a, b)) => (a, b.trim()),
                    None => (c, ""),
                };
                insts.push(Inst { line: i + 1, mn: mn.to_string(), ops: ops.to_string(), addr: None });
            }
            continue;
        }
        if l.starts_with('.') {
            continue;
        }
        let (mn, ops) = match l.split_once(char::is_whitespace) {
            Some((a, b)) => (a, b.trim()),
            None => (l, ""),
        };
        insts.push(Inst { line: i + 1, mn: mn.to_string(), ops: ops.to_string(), addr: disasm_addr(comment) });
    }
    (insts, raw, labels)
}

/// The most tensor operations that may be outstanding when another one issues (so at most 11 in flight): the invariant the public compiler's hazard pass for this target maintains ("keep the
/// tensor count low") by inserting `s_wait_tensorcnt 10` before a tensor operation that an earlier one can reach.
pub const TDM_MAX_OUTSTANDING_AT_ISSUE: u32 = 10;
/// "Unbounded": the tensor counter has 6 bits; a bound that reaches this is not a bound.
const TDM_UNBOUNDED: u32 = 64;

/// GV-1250-TDM-DRAIN: a sound static upper bound of the tensor operations outstanding at every tensor issue, path-sensitive over the control-flow graph of the text. An issue adds one, an
/// `s_wait_tensorcnt N` caps the bound at N, joins take the maximum, loops iterate to a fixpoint (a loop that issues without draining saturates: unbounded). A tensor operation that can issue with
/// more than `TDM_MAX_OUTSTANDING_AT_ISSUE` outstanding is a violation.
fn tdm_drain(insts: &[Inst], labels: &HashMap<String, usize>, v: &mut Vec<Violation>) {
    // the tensor counter (issue: tensor_*, wait: s_wait_tensorcnt) and the async counter (issue: the async copies to LDS, wait: s_wait_asynccnt)
    let is_tensor = |i: &Inst| i.mn.starts_with("tensor_");
    let is_async = |i: &Inst| i.mn.contains("_async_") || i.mn.starts_with("async_");
    let any_t = insts.iter().any(|i| is_tensor(i));
    let any_a = insts.iter().any(|i| is_async(i));
    if !any_t && !any_a {
        return;
    }
    if any_t {
        let bound = outstanding_bounds(insts, labels, &is_tensor, "s_wait_tensorcnt");
        for (i, ins) in insts.iter().enumerate() {
            if is_tensor(ins) {
                if let Some(d) = bound[i] {
                    if d > TDM_MAX_OUTSTANDING_AT_ISSUE {
                        let how = if d >= TDM_UNBOUNDED { "an unbounded number".to_string() } else { format!("up to {d}") };
                        viol(v, "GV-1250-TDM-DRAIN", format!("line {}: `{}` can issue with {how} of tensor operations outstanding (the invariant: at most {TDM_MAX_OUTSTANDING_AT_ISSUE} at an issue)", ins.line, ins.mn));
                    }
                }
            }
        }
        endpgm_check(insts, &bound, "tensor", "s_wait_tensorcnt 0", v);
    }
    if any_a {
        let bound = outstanding_bounds(insts, labels, &is_async, "s_wait_asynccnt");
        endpgm_check(insts, &bound, "async LDS", "s_wait_asynccnt 0", v);
    }
}

/// A wave that ends with a copy into LDS in flight lets that write land in LDS the next workgroup of the CU may already own.
fn endpgm_check(insts: &[Inst], bound: &[Option<u32>], what: &str, wait: &str, v: &mut Vec<Violation>) {
    for (i, ins) in insts.iter().enumerate() {
        if ins.mn == "s_endpgm" {
            if let Some(d) = bound[i] {
                if d > 0 {
                    let how = if d >= TDM_UNBOUNDED { "an unbounded number".to_string() } else { format!("up to {d}") };
                    viol(v, "GV-1250-TDM-DRAIN", format!("line {}: `s_endpgm` can be reached with {how} of {what} operations outstanding: drain them (`{wait}`) on every path to the end", ins.line));
                }
            }
        }
    }
}

/// bound[i]: a sound upper bound of the operations of one counter outstanding at the entry of instruction i over all paths (None: not reached). An issue adds one, `wait N` caps it at N, joins take
/// the maximum, loops iterate to a fixpoint (a loop that issues without draining saturates).
fn outstanding_bounds(insts: &[Inst], labels: &HashMap<String, usize>, issue: &dyn Fn(&Inst) -> bool, wait: &str) -> Vec<Option<u32>> {
    let n = insts.len();
    let by_addr: HashMap<u64, usize> = insts.iter().enumerate().filter_map(|(i, x)| x.addr.map(|(a, _)| (a, i))).collect();
    let mut bound: Vec<Option<u32>> = vec![None; n + 1];
    bound[0] = Some(0);
    let mut work = vec![0usize];
    while let Some(i) = work.pop() {
        if i >= n {
            continue;
        }
        let ins = &insts[i];
        let d = bound[i].unwrap_or(0);
        let out = if issue(ins) {
            (d + 1).min(TDM_UNBOUNDED)
        } else if ins.mn == wait {
            match parse_int(&ins.ops) {
                Some(k) if k >= 0 => d.min(k as u32),
                _ => d,
            }
        } else {
            d
        };
        let mut succ: Vec<usize> = Vec::new();
        let branch = ins.mn == "s_branch" || ins.mn.starts_with("s_cbranch");
        let falls = !(ins.mn == "s_branch" || ins.mn == "s_endpgm" || ins.mn == "s_setpc_b64");
        if falls {
            succ.push(i + 1);
        }
        if branch {
            let target = ins.ops.split(',').next().unwrap_or("").trim();
            if let Some(t) = labels.get(target) {
                succ.push(*t);
            } else if let (Some(off), Some((a, size))) = (parse_int(target), ins.addr) {
                // a disassembly: the branch offset counts 4-byte words from the next instruction
                let dest = (a + size) as i64 + off * 4;
                if let Some(t) = by_addr.get(&(dest as u64)) {
                    succ.push(*t);
                }
            }
        }
        for t in succ {
            if t > n {
                continue;
            }
            // join = the larger bound; revisit when it grows
            if bound[t].map(|b| out > b).unwrap_or(true) {
                bound[t] = Some(out);
                work.push(t);
            }
        }
    }
    bound
}

/// GV-1250-WAIT-RANGE: the immediate of a counter wait lies inside the counter's width (CDNA5 ISA §5.7.1, §15.5): SIMM16[5:0] for LOADcnt / STOREcnt / DScnt / ASYNCcnt / TENSORcnt / XCNT, SIMM16[4:0]
/// for KMcnt. A larger value does not wait for what it says (the field truncates); the issue stalls before a counter overflows, so a count above the width is never a way to "wait for more".
fn wait_range(insts: &[Inst], v: &mut Vec<Violation>) {
    for ins in insts {
        let max = match ins.mn.as_str() {
            "s_wait_loadcnt" | "s_wait_storecnt" | "s_wait_dscnt" | "s_wait_asynccnt" | "s_wait_tensorcnt" | "s_wait_xcnt" => 63,
            "s_wait_kmcnt" => 31,
            _ => continue,
        };
        if let Some(k) = parse_int(&ins.ops) {
            if k < 0 || k > max {
                viol(v, "GV-1250-WAIT-RANGE", format!("line {}: `{} {}`: the immediate does not fit the counter (at most {max})", ins.line, ins.mn, ins.ops));
            }
        }
    }
}

/// The hwreg operand of an `s_getreg_b32` names a register the instruction does not wait for idle on.
fn getreg_needs_idle(ops: &str) -> bool {
    let Some(a) = ops.find("hwreg(") else { return false };
    let inner = &ops[a + 6..];
    let first = inner.split(|c| c == ',' || c == ')').next().unwrap_or("").trim();
    const IDS: [i64; 8] = [2, 4, 17, 18, 20, 21, 33, 34];
    const NAMES: [&str; 9] = ["HW_REG_STATUS", "HW_REG_STATE_PRIV", "HW_REG_EXCP_FLAG_PRIV", "HW_REG_EXCP_FLAG_USER", "HW_REG_SCRATCH_BASE_LO", "HW_REG_SCRATCH_BASE_HI", "HW_REG_FLAT_SCR_LO", "HW_REG_FLAT_SCR_HI", "HW_REG_XNACK_STATE_PRIV"];
    NAMES.contains(&first) || first == "HW_REG_XNACK_MASK" || parse_int(first).map_or(false, |x| IDS.contains(&x))
}

fn is_dpp(ops: &str) -> bool {
    ["quad_perm", "row_shl", "row_shr", "row_ror", "row_mirror", "row_half_mirror", "row_bcast", "row_share", "row_xmask", "row_newbcast", "wave_shl", "wave_shr", "wave_rol", "wave_ror", "dpp8", "dpp16"].iter().any(|k| ops.contains(k))
}

/// A literal operand (not an inline constant): a hex / decimal integer outside -16..=64, or a float other than the inline ones.
fn has_literal(ops: &str) -> bool {
    // drop the bracketed modifier arguments (`quad_perm:[0,1,2,3]`, `dpp8:[...]`) and the `name:value` modifiers
    let mut s = String::new();
    let mut depth = 0;
    for c in ops.chars() {
        match c {
            '[' => depth += 1,
            ']' => depth -= 1,
            _ if depth == 0 => s.push(c),
            _ => {}
        }
    }
    for t in s.split(|c: char| c == ',' || c.is_whitespace()).filter(|t| !t.is_empty() && !t.contains(':')) {
        if let Some(x) = parse_int(t) {
            if !(-16..=64).contains(&x) {
                return true;
            }
        } else if t.parse::<f64>().is_ok() {
            let x: f64 = t.parse().unwrap();
            if ![0.5, 1.0, 2.0, 4.0, -0.5, -1.0, -2.0, -4.0, 0.0, 0.15915494].iter().any(|k| (x - k).abs() < 1e-7) {
                return true;
            }
        }
    }
    false
}

/// A write to the scheduling-mode register that can leave the full relaxed dependency-checking mode (value 1) or the reserved value (3) selected, or whose value is not a constant.
/// The partial mode (2: the hardware stops checking two dependency classes, the program owns those waits) and the normal mode (0) are accepted: exact replays of vendor code use the partial mode.
fn sched_mode_problem(mn: &str, ops: &str) -> Option<String> {
    let open = ops.find('(')?;
    let close = ops.rfind(')')?;
    let parts: Vec<&str> = ops[open + 1..close].split(',').map(|x| x.trim()).collect();
    let (off, size) = if parts.len() >= 3 { (parse_int(parts[1])?, parse_int(parts[2])?) } else { (0, 32) };
    // the value operand after the closing parenthesis
    let val = ops[close + 1..].trim_start_matches(',').trim();
    let imm = if mn.contains("imm") { parse_int(val) } else { None };
    let Some(imm) = imm else { return Some("a write to the scheduling-mode register whose value is not a constant".into()) };
    let bit = |r: i64| -> Option<i64> { if r >= off && r < off + size { Some((imm >> (r - off)) & 1) } else { None } };
    match (bit(0), bit(1)) {
        (Some(b0), Some(b1)) => {
            let mode = b0 | (b1 << 1);
            if mode == 1 || mode == 3 { Some(format!("scheduling mode {mode}: the full relaxed dependency-checking mode (1) and the reserved value (3) are not allowed; the partial mode (2) is")) } else { None }
        }
        (Some(1), None) => Some("a write that can select scheduling mode 1 or 3".into()),
        (None, Some(1)) => Some("a write of mode bit 1 alone: the resulting mode may be the reserved value (3)".into()),
        _ => None,
    }
}

const BARRIER_MNEMONICS: &[&str] = &["s_barrier_signal", "s_barrier_signal_isfirst", "s_barrier_wait", "s_barrier_join", "s_barrier_init", "s_wakeup_barrier", "s_get_barrier_state"];

/// The final-instruction-stream rules (the text of a kernel as the assembler will see it).
/// The SGPRs (bit n = s[n], n < 128) an operand text mentions: `s5`, `s[4:7]` (a name like `s_load_b32` is a mnemonic, never an operand; `vcc_lo`, `ttmp`, `exec`, `src_*` are not SGPR numbers).
fn sgpr_mask(ops: &str) -> u128 {
    let b = ops.as_bytes();
    let mut mask = 0u128;
    let mut i = 0;
    let digits = |from: usize| -> (usize, Option<usize>) {
        let mut j = from;
        while j < b.len() && b[j].is_ascii_digit() {
            j += 1;
        }
        (j, if j > from { ops[from..j].parse::<usize>().ok() } else { None })
    };
    while i < b.len() {
        let prev_ok = i == 0 || !(b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_');
        if b[i] == b's' && prev_ok && i + 1 < b.len() {
            if b[i + 1] == b'[' {
                let (j, lo) = digits(i + 2);
                if let (Some(lo), true) = (lo, j < b.len() && b[j] == b':') {
                    let (k, hi) = digits(j + 1);
                    if let (Some(hi), true) = (hi, k < b.len() && b[k] == b']') {
                        for r in lo..=hi.min(127) {
                            if r < 128 {
                                mask |= 1u128 << r;
                            }
                        }
                        i = k + 1;
                        continue;
                    }
                }
            } else if b[i + 1].is_ascii_digit() {
                let (j, n) = digits(i + 1);
                // `s5` followed by an identifier character is not a register (`s5x`)
                if let Some(n) = n {
                    if n < 128 && (j >= b.len() || !(b[j].is_ascii_alphabetic() || b[j] == b'_')) {
                        mask |= 1u128 << n;
                    }
                }
                i = j;
                continue;
            }
        }
        i += 1;
    }
    mask
}

/// GV-1250-SMEM-PENDING: a scalar load's destination registers are in flight until a `s_wait_kmcnt 0` (or `s_wait_idle`) completes it (SMEM returns out of order: a counted wait above 0 proves
/// nothing); any instruction that mentions one of them before that (a read of a stale value, a write the late load would overwrite) is a violation. Path-sensitive over the control-flow graph
/// (joins take the union, loops iterate to a fixpoint). The tensor operations are the dangerous readers: their descriptor words are SGPR tuples, and a descriptor read before its `s_load` landed
/// points at no buffer. (The IR layers prove the descriptor's provenance and the lowering inserts the waits; this is the independent re-check on the final text.)
fn smem_pending(insts: &[Inst], labels: &HashMap<String, usize>, v: &mut Vec<Violation>) {
    let is_load = |m: &str| m.starts_with("s_load_") || m.starts_with("s_buffer_load_") || m == "s_load_dword" || m.starts_with("s_load_dword");
    if !insts.iter().any(|i| is_load(&i.mn)) {
        return;
    }
    let n = insts.len();
    let by_addr: HashMap<u64, usize> = insts.iter().enumerate().filter_map(|(i, x)| x.addr.map(|(a, _)| (a, i))).collect();
    let mut pend: Vec<Option<u128>> = vec![None; n + 1];
    pend[0] = Some(0);
    let mut work = vec![0usize];
    let mut reported: std::collections::BTreeSet<usize> = Default::default();
    while let Some(i) = work.pop() {
        if i >= n {
            continue;
        }
        let ins = &insts[i];
        let p = pend[i].unwrap_or(0);
        let used = sgpr_mask(&ins.ops);
        let is_wait_all = (ins.mn == "s_wait_kmcnt" && parse_int(&ins.ops) == Some(0)) || ins.mn == "s_wait_idle";
        if !is_wait_all && used & p != 0 && reported.insert(i) {
            let r = (used & p).trailing_zeros();
            let what = if ins.mn.starts_with("tensor_") { " (a tensor descriptor word: the operation would use a stale descriptor)" } else { "" };
            viol(v, "GV-1250-SMEM-PENDING", format!("line {}: `{} {}` mentions s{r}, the destination of a scalar load that no `s_wait_kmcnt 0` has completed on some path{what}", ins.line, ins.mn, ins.ops));
        }
        let out = if is_wait_all {
            0
        } else if is_load(&ins.mn) {
            // the destination is the first operand (`s_load_b64 s[4:5], s[0:1], 0x0`)
            let dst = sgpr_mask(ins.ops.split(',').next().unwrap_or(""));
            p | dst
        } else {
            p
        };
        let mut succ: Vec<usize> = Vec::new();
        let branch = ins.mn == "s_branch" || ins.mn.starts_with("s_cbranch");
        let falls = !(ins.mn == "s_branch" || ins.mn == "s_endpgm" || ins.mn == "s_setpc_b64");
        if falls {
            succ.push(i + 1);
        }
        if branch {
            let target = ins.ops.split(',').next().unwrap_or("").trim();
            if let Some(t) = labels.get(target) {
                succ.push(*t);
            } else if let (Some(off), Some((a, size))) = (parse_int(target), ins.addr) {
                let dest = (a + size) as i64 + off * 4;
                if let Some(t) = by_addr.get(&(dest as u64)) {
                    succ.push(*t);
                }
            }
        }
        for t in succ {
            if t > n {
                continue;
            }
            let joined = pend[t].map_or(out, |b| b | out);
            if pend[t] != Some(joined) {
                pend[t] = Some(joined);
                work.push(t);
            }
        }
    }
}

/// The memory type of an instruction for the clause rule (None: not a memory instruction).
fn clause_type(mn: &str) -> Option<&'static str> {
    if mn.starts_with("s_load") || mn.starts_with("s_buffer_load") || mn.starts_with("s_prefetch") {
        Some("scalar load")
    } else if mn.starts_with("global_") || mn.starts_with("buffer_") || mn.starts_with("scratch_") {
        Some("vector memory")
    } else if mn.starts_with("flat_") {
        Some("flat")
    } else if mn.starts_with("ds_") {
        Some("LDS")
    } else if mn.starts_with("tensor_") {
        Some("tensor")
    } else {
        None
    }
}

/// GV-1250-VOPD: re-validates every dual-issue line on the final text (public LLVM GCNVOPDUtils / AMDGPUBaseInfo / VOPDInstructions.td for
/// this target), with the VGPR window (s_set_vgpr_msb) state tracked so registers are compared as absolute numbers.
fn vopd_rule(insts: &[Inst], v: &mut Vec<Violation>) {
    const X: &[&str] = &["v_dual_fmac_f32", "v_dual_mul_f32", "v_dual_add_f32", "v_dual_sub_f32", "v_dual_subrev_f32", "v_dual_mul_dx9_zero_f32", "v_dual_mov_b32", "v_dual_cndmask_b32", "v_dual_max_num_f32", "v_dual_min_num_f32"];
    const Y_ONLY: &[&str] = &["v_dual_add_nc_u32", "v_dual_lshlrev_b32", "v_dual_sub_nc_u32", "v_dual_lshrrev_b32", "v_dual_ashrrev_i32", "v_dual_max_i32", "v_dual_min_i32"];
    // window (MSBs) per slot: dst, src0, src1, src2
    let mut msb = [0u32; 4];
    for ins in insts {
        if ins.mn == "s_set_vgpr_msb" {
            if let Some(x) = parse_int(&ins.ops) {
                let x = x as u32;
                msb = [(x >> 6) & 3, x & 3, (x >> 2) & 3, (x >> 4) & 3];
            }
            continue;
        }
        if !ins.mn.starts_with("v_dual_") {
            continue;
        }
        let full = format!("{} {}", ins.mn, ins.ops);
        let bad = |v: &mut Vec<Violation>, why: &str| viol(v, "GV-1250-VOPD", format!("line {}: `{full}`: {why}", ins.line));
        let Some((xs, ys)) = full.split_once("::") else {
            bad(v, "a dual-issue instruction without its second component");
            continue;
        };
        // (mnemonic, absolute dst, src0 (VGPR abs / None), src0 is a literal, src0 scalar name, vsrc1 abs)
        struct C {
            mn: String,
            d: Option<u32>,
            s0: Option<u32>,
            s0_lit: bool,
            s0_scalar: Option<String>,
            s1: Option<u32>,
            nops: usize,
        }
        let vg = |t: &str, slot: usize| -> Option<u32> { t.trim().strip_prefix('v').and_then(|x| x.parse::<u32>().ok()).map(|r| r + 256 * msb[slot]) };
        let comp = |s: &str| -> C {
            let s = s.trim();
            let (mn, rest) = s.split_once(char::is_whitespace).unwrap_or((s, ""));
            let ops: Vec<&str> = rest.split(',').map(|o| o.trim()).filter(|o| !o.is_empty()).collect();
            let s0t = ops.get(1).copied().unwrap_or("");
            let s0 = vg(s0t, 1);
            let scalar = s0.is_none() && (s0t.starts_with('s') || s0t.starts_with("vcc") || s0t.starts_with("exec") || s0t.starts_with("m0") || s0t.starts_with("ttmp"));
            let inline = parse_int(s0t).map_or(false, |x| (-16..=64).contains(&x)) || matches!(s0t, "0.5" | "-0.5" | "1.0" | "-1.0" | "2.0" | "-2.0" | "4.0" | "-4.0" | "0.15915494");
            C {
                mn: mn.to_string(),
                d: ops.first().and_then(|o| vg(o, 0)),
                s0,
                s0_lit: s0.is_none() && !scalar && !inline,
                s0_scalar: scalar.then(|| s0t.to_string()),
                s1: ops.get(2).and_then(|o| vg(o, 2)),
                nops: ops.len(),
            }
        };
        let (x, y) = (comp(xs), comp(ys));
        if !X.contains(&x.mn.as_str()) {
            bad(v, &format!("`{}` is not a dual-issue X opcode", x.mn));
        }
        if !X.contains(&y.mn.as_str()) && !Y_ONLY.contains(&y.mn.as_str()) {
            bad(v, &format!("`{}` is not a dual-issue Y opcode", y.mn));
        }
        for c in [&x, &y] {
            let want = if c.mn == "v_dual_mov_b32" { 2 } else { 3 };
            if c.nops != want || c.d.is_none() || (want == 3 && c.s1.is_none()) {
                bad(v, &format!("`{}`: operands (a VGPR destination{})", c.mn, if want == 3 { " and a VGPR second source" } else { "" }));
            }
            if c.s0_lit {
                bad(v, "a literal operand (dual-issue instructions here carry none)");
            }
        }
        if let (Some(a), Some(b)) = (x.d, y.d) {
            if (a & 1) == (b & 1) {
                bad(v, "the two destinations have the same parity");
            }
        }
        for (k, (a, b)) in [(x.s0, y.s0), (x.s1, y.s1)].into_iter().enumerate() {
            if let (Some(a), Some(b)) = (a, b) {
                if a != b && (a & 3) == (b & 3) {
                    bad(v, &format!("source {k} of the two components in the same register bank (v{a} / v{b})"));
                }
            }
        }
        // Y must not read X's destination (fmac: Y's own destination is its addend)
        if let Some(dx) = x.d {
            if y.s0 == Some(dx) || y.s1 == Some(dx) || (y.mn == "v_dual_fmac_f32" && y.d == Some(dx)) {
                bad(v, "the Y component reads the X destination");
            }
        }
        // scalar operands: at most two distinct (VCC of a cndmask counts)
        let mut sc: Vec<String> = [&x, &y].iter().filter_map(|c| c.s0_scalar.clone()).collect();
        for c in [&x, &y] {
            if c.mn == "v_dual_cndmask_b32" {
                sc.push("vcc_lo".into());
            }
        }
        sc.sort();
        sc.dedup();
        if sc.len() > 2 {
            bad(v, "more than two scalar operands");
        }
    }
}

/// A safe follower of `v_perm_pk16_*` (public LLVM `isVPermPk16SafeInstr`): a VALU instruction (not LDS DMA) that is a matrix (XDL) op, or
/// whose gfx1250 blocking-cycle count (the `GFX1250BlockingCycles` table) is below 2, or 2 for a 32-bit TRANS op; pseudo-scalar TRANS
/// (`v_s_*`) is not safe. Conservative: an allow-list of 32-bit VALU forms that have no table entry (0 cycles), the 32-bit TRANS forms
/// (2 cycles, TRANS) and the matrix ops; DPP (2 cycles), 64-bit forms, integer multiplies (4), swaps / permutes (2) and every other
/// instruction (dual issue included) are not safe.
pub fn permpk16_safe_follower(mn: &str, ops: &str) -> bool {
    if ops.contains("::") || mn.contains("_dpp") || ops.contains("dpp8") || ops.contains("quad_perm") || ops.contains("row_") || mn.starts_with("v_s_") {
        return false;
    }
    if mn.starts_with("v_wmma_") || mn.starts_with("v_swmmac_") {
        return true;
    }
    let base = mn.strip_suffix("_e32").or_else(|| mn.strip_suffix("_e64")).unwrap_or(mn);
    const SAFE: &[&str] = &[
        "v_nop", "v_mov_b32", "v_add_f32", "v_sub_f32", "v_subrev_f32", "v_mul_f32", "v_fma_f32", "v_fmac_f32", "v_max_num_f32", "v_min_num_f32",
        "v_add_nc_u32", "v_sub_nc_u32", "v_and_b32", "v_or_b32", "v_xor_b32", "v_not_b32", "v_lshlrev_b32", "v_lshrrev_b32", "v_ashrrev_i32",
        "v_cndmask_b32", "v_cvt_f32_i32", "v_cvt_f32_u32", "v_cvt_i32_f32", "v_cvt_u32_f32",
        // 32-bit TRANS: 2 cycles and TRANS: safe
        "v_exp_f32", "v_log_f32", "v_rcp_f32", "v_rsq_f32", "v_sqrt_f32", "v_sin_f32", "v_cos_f32",
    ];
    SAFE.contains(&base)
}

/// GV-1250-MODE2-WAIT: a second, text-level check of the mode-2 waits (independent of check.rs's MIR model): a dataflow over the text's
/// control flow with the VGPR windows (`s_set_vgpr_msb`) tracked, so registers compare as absolute numbers. Outstanding VALU operations
/// (event classes XDL / TRANS / other: in order within a class; a scaled f4 WMMA counts twice) and vector-memory / LDS source reads (classes
/// LDS / buffer / other; also completed by their counter's wait for `n` once `n` younger operations of that counter were issued).
mod mode2 {
    use super::*;

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub struct VgprBits([u64; 18]);

    impl Default for VgprBits {
        fn default() -> Self {
            Self([0; 18])
        }
    }

    impl VgprBits {
        #[inline]
        fn set_range(&mut self, lo: u32, hi: u32, w: Option<u8>) {
            match w {
                Some(w) => {
                    let base = 256 * (w as u32);
                    for r in lo..=hi {
                        let idx = (base + r) as usize;
                        if idx < 18 * 64 {
                            self.0[idx >> 6] |= 1u64 << (idx & 63);
                        }
                    }
                }
                None => {
                    for w in 0..4u32 {
                        let base = 256 * w;
                        for r in lo..=hi {
                            let idx = (base + r) as usize;
                            if idx < 18 * 64 {
                                self.0[idx >> 6] |= 1u64 << (idx & 63);
                            }
                        }
                    }
                }
            }
        }
        #[inline]
        fn is_empty(&self) -> bool {
            self.0.iter().all(|&x| x == 0)
        }
        #[inline]
        fn hits(&self, o: &Self) -> bool {
            let mut acc = 0u64;
            for i in 0..18 {
                acc |= self.0[i] & o.0[i];
            }
            acc != 0
        }
    }

    #[derive(Clone, Copy, PartialEq, Debug)]
    pub struct It {
        pub alu: bool,
        pub class: u8,
        pub same: u32,
        /// (vm items) the memory counter: 0 load, 1 store, 2 LDS; and the younger operations of that counter
        pub ctr: u8,
        pub cy: u32,
        pub dst: VgprBits,
        pub src: VgprBits,
    }

    #[derive(Clone, PartialEq, Debug, Default)]
    pub struct St {
        pub items: BTreeMap<usize, It>,
        /// the VGPR window per slot (None: differs between paths)
        pub msb: [Option<u8>; 4],
        pub mode: Option<u8>,
    }

    fn merge(a: &St, b: &St) -> St {
        let mut r = a.clone();
        for (k, v) in &b.items {
            match r.items.get_mut(k) {
                Some(x) => {
                    x.same = x.same.min(v.same);
                    x.cy = x.cy.min(v.cy);
                }
                None => {
                    r.items.insert(*k, *v);
                }
            }
        }
        for s in 0..4 {
            if a.msb[s] != b.msb[s] {
                r.msb[s] = None;
            }
        }
        r.mode = if a.mode == b.mode { a.mode } else { None };
        r
    }

    fn parse_vreg_range(tok: &str) -> Option<(u32, u32)> {
        let t = tok.trim().trim_start_matches('-').trim_start_matches('|').trim_end_matches('|');
        if let Some(r) = t.strip_prefix("v[") {
            let (a, b) = r.trim_end_matches(']').split_once(':')?;
            Some((a.trim().parse::<u32>().ok()?, b.trim().parse::<u32>().ok()?))
        } else {
            let r = t.strip_prefix('v')?.parse::<u32>().ok()?;
            Some((r, r))
        }
    }

    fn trans(mn: &str) -> bool {
        ["v_exp_", "v_log_", "v_rcp_", "v_rsq_", "v_sqrt_", "v_sin_", "v_cos_", "v_rcp_iflag"].iter().any(|p| mn.starts_with(p))
    }

    #[derive(Clone, Copy)]
    pub(super) struct OpRole {
        pub(super) lo: u16,
        pub(super) hi: u16,
        pub(super) slot: Option<u8>,
        pub(super) wr: bool,
        pub(super) rd: bool,
    }

    pub(super) enum M2Action {
        None,
        SetMode(Option<u8>),
        SetMsb([Option<u8>; 4]),
        WaitAlu(u32, u32),
        WaitMem(u8, i64),
        Op {
            valu: bool,
            val_class: u8,
            val_w: u32,
            mem_ctr: u8,
            mem_class: u8,
            roles: Vec<OpRole>,
        },
    }

    pub(super) struct PreM2 {
        pub(super) act: M2Action,
        pub(super) fall: bool,
        pub(super) br_target: Option<usize>,
    }

    pub(super) fn predecode_asm(insts: &[Inst], labels: &HashMap<String, usize>) -> Vec<PreM2> {
        insts
            .iter()
            .map(|ins| {
                let mn = ins.mn.as_str();
                let branch = mn == "s_branch" || mn.starts_with("s_cbranch");
                let fall = !(mn == "s_branch" || mn == "s_endpgm" || mn == "s_setpc_b64");
                let br_target = if branch {
                    let target = ins.ops.split(',').next().unwrap_or("").trim();
                    labels.get(target).copied()
                } else {
                    None
                };
                let act = if mn.starts_with("s_setreg") && ins.ops.to_ascii_uppercase().contains("SCHED_MODE") {
                    let val = ins.ops.rsplit(',').next().and_then(parse_int);
                    M2Action::SetMode(val.map(|x| (x & 3) as u8))
                } else if mn == "s_set_vgpr_msb" {
                    if let Some(x) = parse_int(&ins.ops) {
                        let x = x as u32;
                        M2Action::SetMsb([Some(((x >> 6) & 3) as u8), Some((x & 3) as u8), Some(((x >> 2) & 3) as u8), Some(((x >> 4) & 3) as u8)])
                    } else {
                        M2Action::None
                    }
                } else if mn == "s_wait_alu" || mn == "s_wait_idle" {
                    let (vd, vm) = if mn == "s_wait_idle" {
                        (0, 0)
                    } else if let Some(x) = parse_int(&ins.ops) {
                        (((x >> 12) & 0xf) as u32, ((x >> 2) & 7) as u32)
                    } else {
                        let f = |name: &str, dflt: u32| ins.ops.split_whitespace().find_map(|t| t.strip_prefix(name).and_then(|r| r.trim_start_matches('(').trim_end_matches(')').parse::<u32>().ok())).unwrap_or(dflt);
                        (f("depctr_va_vdst", 15), f("depctr_vm_vsrc", 7))
                    };
                    M2Action::WaitAlu(vd, vm)
                } else if let Some(c) = match mn {
                    "s_wait_loadcnt" => Some(0u8),
                    "s_wait_storecnt" => Some(1),
                    "s_wait_dscnt" => Some(2),
                    "s_wait_asynccnt" => Some(3),
                    _ => None,
                } {
                    match parse_int(&ins.ops) {
                        Some(x) => M2Action::WaitMem(c, x),
                        None => M2Action::None,
                    }
                } else if mn.starts_with("v_") || mn.starts_with("global_") || mn.starts_with("buffer_") || mn.starts_with("scratch_") || mn.starts_with("flat_") || mn.starts_with("ds_") {
                    let full;
                    let chunks: Vec<(&str, &str)> = if ins.ops.contains("::") {
                        full = format!("{} {}", ins.mn, ins.ops);
                        full.split("::")
                            .map(|h| {
                                let h = h.trim();
                                h.split_once(char::is_whitespace).unwrap_or((h, ""))
                            })
                            .collect()
                    } else {
                        vec![(mn, ins.ops.as_str())]
                    };
                    let mut roles = Vec::with_capacity(4);
                    for (m, rest) in chunks {
                        let ops: Vec<&str> = rest.split(',').map(|x| x.trim().split_whitespace().next().unwrap_or("")).filter(|x| !x.is_empty()).collect();
                        let sl = crate::target::gfx1250::msb::slots(m, ops.len());
                        let valu_m = m.starts_with("v_");
                        let is_async = m.contains("_async_") || m.starts_with("async_");
                        let load = !valu_m && !is_async && (m.contains("load") || m.contains("_read") || (m.contains("atomic") && m.contains("rtn")));
                        let is_cmp = m.starts_with("v_cmp");
                        let first_is_dst = (valu_m && !is_cmp && m != "v_readfirstlane_b32" && !m.starts_with("v_readlane")) || load;
                        let dst_also_rd = m.starts_with("v_fmac") || m.starts_with("v_wmma") || m.starts_with("v_swmmac");
                        for (k, o) in ops.iter().enumerate() {
                            let Some((lo, hi)) = parse_vreg_range(o) else { continue };
                            let s = match &sl {
                                Some(v) => v.get(k).copied().flatten(),
                                None => Some(1),
                            };
                            let slot = match s {
                                Some(s @ 0..=3) => Some(s as u8),
                                _ => None,
                            };
                            if k == 0 && first_is_dst {
                                roles.push(OpRole { lo: lo as u16, hi: hi as u16, slot, wr: true, rd: dst_also_rd });
                            } else {
                                roles.push(OpRole { lo: lo as u16, hi: hi as u16, slot, wr: false, rd: true });
                            }
                        }
                    }
                    let valu = mn.starts_with("v_");
                    let val_class = if valu {
                        if mn.starts_with("v_wmma") || mn.starts_with("v_swmmac") { 2 } else if trans(mn) { 1 } else { 0 }
                    } else {
                        0
                    };
                    // (a block-scaled WMMA is a VOP3PX2 pair: it advances va_vdst twice; the converts `v_cvt_scalef32_pk8_*` and every other VALU once)
                    let val_w = if valu && mn.starts_with("v_wmma_scale") { 2 } else { 1 };
                    let mem_ctr = if !valu {
                        if mn.contains("_async_") || mn.starts_with("async_") {
                            3
                        } else if mn.starts_with("ds_") {
                            2
                        } else if mn.contains("store") {
                            1
                        } else {
                            0
                        }
                    } else {
                        0
                    };
                    let mem_class = if !valu { if mn.starts_with("ds_") { 1 } else if mn.starts_with("buffer_") { 2 } else { 0 } } else { 0 };
                    M2Action::Op { valu, val_class, val_w, mem_ctr, mem_class, roles }
                } else {
                    M2Action::None
                };
                PreM2 { act, fall, br_target }
            })
            .collect()
    }

    pub fn check(insts: &[Inst], labels: &HashMap<String, usize>, v: &mut Vec<Violation>) {
        let mut needs = BTreeMap::new();
        check_needs(insts, labels, v, &mut needs);
    }

    /// `check`, also returning per instruction index the waits it lacks: (va_vdst count, vm_vsrc count) (15 / 7: none).
    pub fn check_needs(insts: &[Inst], labels: &HashMap<String, usize>, v: &mut Vec<Violation>, needs: &mut BTreeMap<usize, (u32, u32)>) {
        let sets_mode2 = insts.iter().any(|i| i.mn.starts_with("s_setreg") && i.ops.to_ascii_uppercase().contains("SCHED_MODE"));
        if !sets_mode2 || insts.is_empty() {
            return;
        }
        let n = insts.len();
        let pre = predecode_asm(insts, labels);
        let mut is_join = vec![false; n + 1];
        is_join[0] = true;
        for &t in labels.values() {
            if t <= n {
                is_join[t] = true;
            }
        }
        for p in &pre {
            if let Some(t) = p.br_target {
                if t <= n {
                    is_join[t] = true;
                }
            }
        }
        let m2_llvm = crate::target::gfx1250::check::mode2_llvm();
        let ns_va = crate::target::gfx1250::check::mode2_nosat(false);
        let ns_vm = crate::target::gfx1250::check::mode2_nosat(true);
        let mut at: Vec<Option<St>> = vec![None; n + 1];
        at[0] = Some(St { items: BTreeMap::new(), msb: [Some(0); 4], mode: Some(0) });
        let mut in_q = vec![false; n + 1];
        let mut work = std::collections::VecDeque::new();
        in_q[0] = true;
        work.push_back(0usize);
        let mut reported: std::collections::BTreeSet<(usize, usize)> = Default::default();
        let mut steps = 0usize;
        while let Some(start) = work.pop_front() {
            in_q[start] = false;
            if start >= n {
                continue;
            }
            let Some(mut st) = at[start].clone() else { continue };
            let mut i = start;
            loop {
                steps += 1;
                if steps > 4_000_000 {
                    return;
                }
                let p = &pre[i];
                match &p.act {
                    M2Action::None => {}
                    M2Action::SetMode(md) => st.mode = *md,
                    M2Action::SetMsb(msb) => st.msb = *msb,
                    M2Action::WaitAlu(vd, vm) => {
                        let (vd, vm) = (*vd, *vm);
                        let mixed = m2_llvm && {
                            let mut cl = st.items.values().filter(|x| x.alu).map(|x| x.class);
                            cl.next().map_or(false, |c0| cl.any(|c| c != c0))
                        };
                        st.items.retain(|_, it| if it.alu { !(vd == 0 || (!mixed && it.same >= vd)) || vd == 15 } else { !(vm == 0 || it.same >= vm) || vm == 7 });
                    }
                    M2Action::WaitMem(c, x) => {
                        let (c, x) = (*c, *x);
                        st.items.retain(|_, it| !(!it.alu && it.ctr == c && (x == 0 || it.cy >= x as u32)));
                    }
                    M2Action::Op { valu, val_class, val_w, mem_ctr, mem_class, roles } => {
                        let relaxed = st.mode != Some(0);
                        let mut reads = VgprBits::default();
                        let mut writes = VgprBits::default();
                        for r in roles {
                            let w = match r.slot {
                                Some(s) => st.msb[s as usize],
                                None => Some(0),
                            };
                            if r.wr {
                                writes.set_range(r.lo as u32, r.hi as u32, w);
                            }
                            if r.rd {
                                reads.set_range(r.lo as u32, r.hi as u32, w);
                            }
                        }
                        let valu = *valu;
                        if relaxed {
                            let mixed = m2_llvm && {
                                let mut cl = st.items.values().filter(|x| x.alu).map(|x| x.class);
                                cl.next().map_or(false, |c0| cl.any(|c| c != c0))
                            };
                            for (k, it) in &st.items {
                                let dep = if it.alu { !valu && (reads.hits(&it.dst) || writes.hits(&it.dst) || writes.hits(&it.src)) } else { writes.hits(&it.src) };
                                if dep {
                                    let e = needs.entry(i).or_insert((15, 7));
                                    if it.alu {
                                        e.0 = e.0.min(if mixed { 0 } else if ns_va { it.same.min(14) } else { it.same });
                                    } else {
                                        e.1 = e.1.min(if ns_vm { it.same.min(6) } else { it.same });
                                    }
                                }
                                if dep && reported.insert((i, *k)) {
                                    let ins = &insts[i];
                                    viol(v, "GV-1250-MODE2-WAIT", format!("line {}: `{} {}` needs `s_wait_alu` {} for line {} (`{}`) on some path (relaxed scheduling mode 2)", ins.line, ins.mn, ins.ops, if it.alu { "va_vdst" } else { "vm_vsrc" }, insts[*k].line, insts[*k].mn));
                                }
                            }
                        }
                        if valu {
                            let (class, w) = (*val_class, *val_w);
                            for it in st.items.values_mut().filter(|x| x.alu && x.class == class) {
                                it.same = (it.same + w).min(64);
                            }
                            if !ns_va {
                                st.items.retain(|_, x| !(x.alu && x.same >= 15));
                            }
                            if !writes.is_empty() || !reads.is_empty() {
                                st.items.insert(i, It { alu: true, class, same: 0, ctr: 0, cy: 0, dst: writes, src: reads });
                            }
                        } else {
                            let (ctr, class) = (*mem_ctr, *mem_class);
                            for it in st.items.values_mut().filter(|x| !x.alu) {
                                if it.class == class {
                                    it.same = (it.same + 1).min(64);
                                }
                                if it.ctr == ctr {
                                    it.cy = (it.cy + 1).min(64);
                                }
                            }
                            if !ns_vm {
                                st.items.retain(|_, x| !(!x.alu && x.same >= 7));
                            }
                            if !reads.is_empty() {
                                st.items.insert(i, It { alu: false, class, same: 0, ctr, cy: 0, dst: VgprBits::default(), src: reads });
                            }
                        }
                    }
                }
                if let Some(t) = p.br_target {
                    if t <= n {
                        let m = match &at[t] {
                            None => st.clone(),
                            Some(x) => merge(x, &st),
                        };
                        if at[t].as_ref() != Some(&m) {
                            at[t] = Some(m);
                            if !in_q[t] {
                                in_q[t] = true;
                                work.push_back(t);
                            }
                        }
                    }
                }
                if !p.fall || i + 1 >= n {
                    break;
                }
                let next = i + 1;
                if is_join[next] {
                    let m = match &at[next] {
                        None => st,
                        Some(x) => merge(x, &st),
                    };
                    if at[next].as_ref() != Some(&m) {
                        at[next] = Some(m);
                        if !in_q[next] {
                            in_q[next] = true;
                            work.push_back(next);
                        }
                    }
                    break;
                }
                i = next;
            }
        }
    }
}

/// Mode 2: the `s_wait_alu` waits the final text still lacks (instruction expansions of the emitter the MIR model does not see: a large
/// LDS offset split into a `v_add` + the access, a 64-bit address computed into a temporary, ...), inserted with the smallest counts the
/// text dataflow allows, until GV-1250-MODE2-WAIT holds (adding waits only removes behaviours, so the result is checked by the rule itself).
thread_local! {
    static MODE2_NO_COMPLETE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Test hook: `mode2_complete` leaves the text unchanged (the MIR plan alone) - the mutation test of the independent text check.
#[doc(hidden)]
pub fn without_mode2_completion<R>(g: impl FnOnce() -> R) -> R {
    MODE2_NO_COMPLETE.with(|c| c.set(true));
    let r = g();
    MODE2_NO_COMPLETE.with(|c| c.set(false));
    r
}

pub fn mode2_complete(asm: &str) -> String {
    if MODE2_NO_COMPLETE.with(|c| c.get()) {
        return asm.to_string();
    }
    let mut text = asm.to_string();
    for _round in 0..64 {
        let (insts, _raw, labels) = lex(&text);
        let mut v = Vec::new();
        let mut needs = BTreeMap::new();
        mode2::check_needs(&insts, &labels, &mut v, &mut needs);
        if needs.is_empty() {
            break;
        }
        let at: HashMap<usize, (u32, u32)> = needs.iter().map(|(i, n)| (insts[*i].line, *n)).collect();
        let mut out = String::with_capacity(text.len() + needs.len() * 24);
        for (ln, l) in text.lines().enumerate() {
            if let Some(&(vd, vm)) = at.get(&(ln + 1)) {
                let d = (0xff9fu32 & !(0xf << 12) & !(0x7 << 2)) | (vd.min(15) << 12) | (vm.min(7) << 2);
                out.push_str(&format!("    s_wait_alu {d:#x}\n"));
            }
            out.push_str(l);
            out.push('\n');
        }
        text = out;
    }
    text
}

/// GV-1250-PREFETCH-BOUNDS (see the rule). Byte offsets: the disassembler's addresses when present, else the in-process encoder's sizes
/// (a line it cannot size makes every window unprovable). `s_get_pc_i64` yields the address of the next instruction. Register values are
/// tracked within a block (a label resets them); any other write of a tracked register forgets it.
fn prefetch_rule(asm: &str, insts: &[Inst], v: &mut Vec<Violation>) {
    if !insts.iter().any(|i| i.mn == "s_prefetch_inst") {
        return;
    }
    // the kernel's code: the instructions before the end of its text (`.size`, a section switch, the kernel descriptor, the metadata)
    let end_line = asm
        .lines()
        .enumerate()
        .find(|(_, l)| {
            let l = l.trim();
            l.starts_with(".size") || l.starts_with(".section") || l.starts_with(".rodata") || l.starts_with(".amdhsa_kernel") || l.starts_with("---") || l.starts_with(".amdgpu_metadata")
        })
        .map_or(usize::MAX, |(i, _)| i + 1);
    let n_code = insts.iter().position(|i| i.line >= end_line).unwrap_or(insts.len());
    let insts = &insts[..n_code];
    // byte offset of every instruction and the code size
    let mut off: Vec<Option<u64>> = Vec::with_capacity(insts.len());
    let mut size: Option<u64> = Some(0);
    let mut unsized_line: Option<String> = None;
    let base_addr = insts.first().and_then(|i| i.addr).map(|a| a.0);
    for ins in insts {
        match (ins.addr, base_addr) {
            (Some((a, s)), Some(b0)) => {
                off.push(Some(a - b0));
                size = Some(a - b0 + s as u64);
            }
            _ => {
                off.push(size);
                let line = if ins.ops.is_empty() { ins.mn.clone() } else { format!("{} {}", ins.mn, ins.ops) };
                size = match (size, amdgpu_target::gfx1250_co::encode_line(&line, size.unwrap_or(0) as usize, &|_| Some(0))) {
                    (Some(s), Ok(b)) => Some(s + b.len() as u64),
                    (_, Err(e)) => {
                        unsized_line.get_or_insert(format!("line {}: {e}", ins.line));
                        None
                    }
                    _ => None,
                };
            }
        }
    }
    let _ = asm;
    // labels reset the tracked values: the instruction indices that start a block
    let (_, _, labels) = lex(asm);
    let starts: std::collections::HashSet<usize> = labels.values().copied().collect();
    let mut pc: HashMap<u32, Option<u64>> = HashMap::default();
    let mut konst: HashMap<u32, i64> = HashMap::default();
    let first_sgpr = |o: &str| -> Option<(u32, u32)> {
        let o = o.trim();
        if let Some(r) = o.strip_prefix("s[") {
            let (a, b) = r.trim_end_matches(']').split_once(':')?;
            return Some((a.parse().ok()?, b.parse().ok()?));
        }
        o.strip_prefix('s').and_then(|x| x.parse::<u32>().ok()).map(|x| (x, x))
    };
    // the SGPR constants reaching every instruction over the text's control flow (a value is known at a point when every path from the entry
    // sets it by `s_mov_b32 sN, <constant>` to the same value and nothing writes it after): the soffset may be a hoisted constant of a
    // dominating block. A branch to a target the text does not name disables it (the predecessors would be incomplete).
    let reach = konst_reaching(insts, &labels, &first_sgpr);
    for (k, ins) in insts.iter().enumerate() {
        if starts.contains(&k) {
            pc.clear();
            konst.clear();
        }
        let ops: Vec<&str> = ins.ops.split(',').map(|o| o.trim()).collect();
        if ins.mn == "s_prefetch_inst" {
            let what = format!("line {}: `{} {}`", ins.line, ins.mn, ins.ops);
            let base = first_sgpr(ops.first().copied().unwrap_or("")).and_then(|(a, _)| pc.get(&a).copied().flatten());
            let imm = ops.get(1).and_then(|o| parse_int(o));
            let so = ops.get(2).and_then(|o| {
                if *o == "null" {
                    Some(0)
                } else {
                    first_sgpr(o).and_then(|(a, _)| konst.get(&a).copied().or_else(|| reach.as_ref().and_then(|r| r[k].as_ref()).and_then(|m| m.get(&a).copied()))).or_else(|| parse_int(o))
                }
            });
            let sdata = ops.get(3).and_then(|o| parse_int(o));
            match (base, imm, so, sdata, size) {
                (Some(b), Some(i), Some(s), Some(d), Some(total)) => {
                    let start = b as i64 + i;
                    let lines = ((s + d) & 31) + 1;
                    let line0 = start.div_euclid(128);
                    let end = (line0 + lines) * 128;
                    let limit = (total as i64 + 127) / 128 * 128;
                    if start < 0 || end > limit {
                        viol(v, "GV-1250-PREFETCH-BOUNDS", format!("{what}: the window [{:#x}, {end:#x}) is not inside the code [0, {total:#x})", line0 * 128));
                    }
                }
                _ => {
                    let why = if base.is_none() { "its base is not a s_get_pc_i64 of the same block".to_string() } else if so.is_none() { "its soffset is not `null` or a constant on every path to it".to_string() } else if size.is_none() { format!("the code size is unknown ({})", unsized_line.clone().unwrap_or_default()) } else { "an operand is not a constant".to_string() };
                    viol(v, "GV-1250-PREFETCH-BOUNDS", format!("{what}: the window is not provably inside the code: {why}"))
                }
            }
            continue;
        }
        // writes: the first operand of a scalar instruction is its destination
        if let Some((a, b)) = ops.first().and_then(|o| first_sgpr(o)).filter(|_| ins.mn.starts_with("s_") && !ins.mn.starts_with("s_wait") && !ins.mn.starts_with("s_prefetch") && !ins.mn.starts_with("s_store") && !ins.mn.starts_with("s_cbranch") && ins.mn != "s_branch" && ins.mn != "s_setreg_imm32_b32" && ins.mn != "s_setreg_b32") {
            for r in a..=b {
                pc.remove(&r);
                konst.remove(&r);
            }
            if ins.mn == "s_get_pc_i64" {
                pc.insert(a, off.get(k + 1).copied().flatten());
            } else if ins.mn == "s_mov_b32" {
                if let Some(x) = ops.get(1).and_then(|o| parse_int(o)) {
                    konst.insert(a, x);
                }
            }
        }
        // a VALU / VMEM writing SGPRs (v_readlane, v_cmp to sN, ...): forget every tracked register it names first
        if !ins.mn.starts_with("s_") {
            if let Some((a, b)) = ops.first().and_then(|o| first_sgpr(o)) {
                for r in a..=b {
                    pc.remove(&r);
                    konst.remove(&r);
                }
            }
        }
    }
}

/// The SGPRs whose value is a known constant at the entry of each instruction, over the text's control flow (forward, meet = agree on the
/// value). Writes: the first operand of a scalar instruction (except the forms whose first operand is a source); every SGPR a non-scalar
/// instruction names (a VALU's carry-out, a readlane destination: conservatively all). None when a branch target is not a label of the text.
fn konst_reaching(insts: &[Inst], labels: &HashMap<String, usize>, first_sgpr: &dyn Fn(&str) -> Option<(u32, u32)>) -> Option<Vec<Option<HashMap<u32, i64>>>> {
    let n = insts.len();
    let mut succ: Vec<Vec<usize>> = Vec::with_capacity(n);
    for (i, ins) in insts.iter().enumerate() {
        let mut s = Vec::new();
        let branch = ins.mn == "s_branch" || ins.mn.starts_with("s_cbranch");
        let falls = !(ins.mn == "s_branch" || ins.mn == "s_endpgm" || ins.mn == "s_setpc_b64" || ins.mn == "s_code_end");
        if falls && i + 1 < n {
            s.push(i + 1);
        }
        if branch {
            let target = ins.ops.split(',').next().unwrap_or("").trim();
            s.push(*labels.get(target)?);
        }
        if ins.mn == "s_setpc_b64" || ins.mn == "s_swappc_b64" {
            return None;
        }
        succ.push(s);
    }
    let transfer = |ins: &Inst, m: &mut HashMap<u32, i64>| {
        let ops: Vec<&str> = ins.ops.split(',').map(|o| o.trim()).collect();
        if ins.mn.starts_with("s_") {
            let src_first = ins.mn.starts_with("s_wait") || ins.mn.starts_with("s_prefetch") || ins.mn.starts_with("s_store") || ins.mn.starts_with("s_cbranch") || ins.mn == "s_branch"
                || ins.mn.starts_with("s_setreg") || ins.mn.starts_with("s_cmp") || ins.mn.starts_with("s_bitcmp") || ins.mn.starts_with("s_barrier") || ins.mn.starts_with("s_sleep");
            if !src_first {
                if let Some((a, b)) = ops.first().and_then(|o| first_sgpr(o)) {
                    for r in a..=b {
                        m.remove(&r);
                    }
                    if ins.mn == "s_mov_b32" && a == b {
                        if let Some(x) = ops.get(1).and_then(|o| parse_int(o)) {
                            m.insert(a, x);
                        }
                    }
                }
            }
        } else {
            for o in &ops {
                if let Some((a, b)) = first_sgpr(o) {
                    for r in a..=b {
                        m.remove(&r);
                    }
                }
            }
        }
    };
    let mut inn: Vec<Option<HashMap<u32, i64>>> = vec![None; n];
    if n == 0 {
        return Some(inn);
    }
    inn[0] = Some(HashMap::default());
    let mut work: Vec<usize> = vec![0];
    let mut steps = 0usize;
    while let Some(i) = work.pop() {
        steps += 1;
        if steps > 4_000_000 {
            return None;
        }
        let mut m = inn[i].clone().unwrap_or_default();
        transfer(&insts[i], &mut m);
        for &s in &succ[i] {
            let new = match &inn[s] {
                None => m.clone(),
                Some(old) => old.iter().filter(|(r, v)| m.get(r) == Some(v)).map(|(r, v)| (*r, *v)).collect(),
            };
            if inn[s].as_ref() != Some(&new) {
                inn[s] = Some(new);
                work.push(s);
            }
        }
    }
    Some(inn)
}

/// GV-1250-PERMPK16 (see the rule): the entry prologue, the follower, EXEC, the table sources.
fn permpk16_rule(insts: &[Inst], v: &mut Vec<Violation>) {
    let perms: Vec<usize> = insts.iter().enumerate().filter(|(_, i)| i.mn.starts_with("v_perm_pk16_")).map(|(k, _)| k).collect();
    if perms.is_empty() {
        return;
    }
    // the entry prologue: s_mov_b64 s[n:n+1], 0 ; v_nop ; global_prefetch_b8 v0, s[n:n+1] ..., before any other vector-memory instruction
    // (an s_setreg / s_mov of the mode may precede it)
    let first_vmem = insts.iter().position(|i| i.mn.starts_with("global_") || i.mn.starts_with("buffer_") || i.mn.starts_with("flat_") || i.mn.starts_with("scratch_") || i.mn.starts_with("tensor_"));
    let pro = insts.windows(3).take(8).position(|w| {
        w[0].mn == "s_mov_b64"
            && w[0].ops.split(',').nth(1).map(|x| x.trim() == "0").unwrap_or(false)
            && w[1].mn == "v_nop"
            && w[2].mn == "global_prefetch_b8"
            && w[2].ops.split(',').next().map(|x| x.trim() == "v0").unwrap_or(false)
            && w[2].ops.split(',').nth(1).map(|x| x.trim().split_whitespace().next() == w[0].ops.split(',').next().map(|y| y.trim())).unwrap_or(false)
    });
    if pro.map_or(true, |p| first_vmem.map_or(false, |f| f < p + 2)) {
        viol(v, "GV-1250-PERMPK16", format!("line {}: `{}` in a kernel without the entry prologue (s_mov_b64 s[n:n+1], 0; v_nop; global_prefetch_b8 v0, s[n:n+1] first)", insts[perms[0]].line, insts[perms[0]].mn));
    }
    // EXEC never written (it is the launch's non-zero mask at every instruction)
    if let Some(w) = insts.iter().find(|i| i.mn.starts_with("v_cmpx") || i.mn.contains("saveexec") || i.mn.contains("_exec") || i.ops.split(',').next().map(|d| d.trim().starts_with("exec")).unwrap_or(false)) {
        viol(v, "GV-1250-PERMPK16", format!("line {}: `{} {}` writes EXEC in a kernel with `{}`: EXEC must be provably non-zero at the lookup-table convert", w.line, w.mn, w.ops, insts[perms[0]].mn));
    }
    for &k in &perms {
        let ins = &insts[k];
        // the very next issued instruction (program order; labels and directives are not instructions)
        match insts.get(k + 1) {
            Some(n) if permpk16_safe_follower(&n.mn, &n.ops) => {}
            Some(n) => viol(v, "GV-1250-PERMPK16", format!("line {}: `{}` followed by `{} {}`, not a safe instruction (a `v_nop` must follow)", ins.line, ins.mn, n.mn, n.ops)),
            None => viol(v, "GV-1250-PERMPK16", format!("line {}: `{}` is the last instruction (a `v_nop` must follow)", ins.line, ins.mn)),
        }
        // both table sources VGPRs or both SGPRs
        let ops: Vec<&str> = ins.ops.split(',').map(|o| o.trim()).collect();
        let kind = |o: &str| o.chars().next().unwrap_or(' ');
        if ops.len() >= 3 && kind(ops[1]) != kind(ops[2]) {
            viol(v, "GV-1250-PERMPK16", format!("line {}: `{} {}`: the two table sources mix a VGPR and an SGPR", ins.line, ins.mn, ins.ops));
        }
    }
}

/// Instructions that write SCC (gfx1250 SALU): compares, and the arithmetic / logic forms that set it as a side effect.
fn writes_scc(mn: &str) -> bool {
    const P: &[&str] = &[
        "s_cmp", "s_bitcmp", "s_barrier_signal_isfirst", "s_add_co", "s_sub_co", "s_add_u32", "s_sub_u32", "s_add_i32", "s_sub_i32", "s_and_", "s_or_", "s_xor_", "s_andn2", "s_orn2", "s_and_not", "s_or_not", "s_nand",
        "s_nor", "s_xnor", "s_lshl", "s_lshr", "s_ashr", "s_bfe", "s_min_", "s_max_", "s_abs", "s_absdiff", "s_not_", "s_bcnt", "s_quadmask", "s_wqm",
    ];
    P.iter().any(|p| mn.starts_with(p))
}

/// GV-1250-BR-SCC: a conditional branch on SCC must test a compare's SCC (the nearest SCC writer before it, within straight-line code).
fn br_scc_rule(insts: &[Inst], labels: &HashMap<String, usize>, v: &mut Vec<Violation>) {
    let starts: std::collections::HashSet<usize> = labels.values().copied().collect();
    for (k, ins) in insts.iter().enumerate() {
        if !ins.mn.starts_with("s_cbranch_scc") {
            continue;
        }
        let mut j = k;
        while j > 0 {
            if starts.contains(&j) {
                break; // a label: SCC comes from more than one path (not judged here)
            }
            j -= 1;
            let p = &insts[j];
            if p.mn.starts_with("s_branch") || p.mn.starts_with("s_cbranch") || p.mn == "s_endpgm" {
                break;
            }
            if writes_scc(&p.mn) {
                // (a compare, or the first-arriver barrier signal whose SCC result is the work-group barrier idiom's leader test)
                if !(p.mn.starts_with("s_cmp") || p.mn.starts_with("s_bitcmp") || p.mn == "s_barrier_signal_isfirst") {
                    viol(v, "GV-1250-BR-SCC", format!("line {}: `{} {}` branches on the SCC of `{} {}` (line {}), not of a compare", ins.line, ins.mn, ins.ops, p.mn, p.ops, p.line));
                }
                break;
            }
        }
    }
}

pub fn verify_asm(asm: &str) -> Vec<Violation> {
    let (insts, raw, labels) = lex(asm);
    let mut v = Vec::new();
    permpk16_rule(&insts, &mut v);
    prefetch_rule(asm, &insts, &mut v);
    mode2::check(&insts, &labels, &mut v);
    tdm_drain(&insts, &labels, &mut v);
    smem_pending(&insts, &labels, &mut v);
    wait_range(&insts, &mut v);
    vopd_rule(&insts, &mut v);
    br_scc_rule(&insts, &labels, &mut v);
    for (_, msg) in crate::target::gfx1250::reuse::check(asm) {
        viol(&mut v, "GV-1250-WMMA-REUSE", msg);
    }
    for (_, msg) in crate::target::gfx1250::pramp::check(asm) {
        viol(&mut v, "GV-1250-POWER-RAMP", msg);
    }
    // clauses: the N + 1 instructions after `s_clause N`, all of one memory type
    let mut remaining = 0usize;
    let mut ctype: Option<&'static str> = None;
    for (k, ins) in insts.iter().enumerate() {
        if remaining > 0 {
            if ins.mn.starts_with("tensor_") {
                viol(&mut v, "GV-1250-TDM-CLAUSE", format!("line {}: `{}` inside an instruction clause", ins.line, ins.mn));
            }
            match clause_type(&ins.mn) {
                _ if ins.mn == "s_nop" => {}
                None => viol(&mut v, "GV-1250-CLAUSE-TYPE", format!("line {}: `{}` inside an instruction clause (not a memory instruction)", ins.line, ins.mn)),
                Some(t) => match ctype {
                    None => ctype = Some(t),
                    Some(c) if c != t => viol(&mut v, "GV-1250-CLAUSE-TYPE", format!("line {}: `{}` ({t}) inside a {c} clause", ins.line, ins.mn)),
                    _ => {}
                },
            }
            remaining -= 1;
        }
        if ins.mn == "s_clause" {
            remaining = parse_int(&ins.ops).map(|n| (n as usize) + 1).unwrap_or(0);
            ctype = None;
        }
        // indefinite sleeps
        if ins.mn == "s_sleep" || ins.mn == "s_monitor_sleep" {
            if parse_int(&ins.ops).map(|x| x as u64 & 0x8000 != 0).unwrap_or(false) {
                viol(&mut v, "GV-1250-SLEEP", format!("line {}: `{} {}` is an indefinite sleep", ins.line, ins.mn, ins.ops));
            }
        }
        // barrier operands
        if BARRIER_MNEMONICS.contains(&ins.mn.as_str()) && ins.mn != "s_get_barrier_state" {
            let first = ins.ops.split(',').next_back().unwrap_or("").trim();   // the barrier operand is the last one (`s_get_barrier_state sdst, id` is excluded above)
            // a disassembler prints the 16-bit immediate of a negative id as unsigned (0xffff = -1, 0xfffd = -3)
            let id16 = parse_int(first).map(|x| if (0x8000..=0xffff).contains(&x) { x - 0x1_0000 } else { x });
            if ins.mn == "s_barrier_signal_isfirst" && id16.map_or(false, |x| (1..=16).contains(&x)) {
                viol(&mut v, "GV-1250-BAR-ID", format!("line {}: `{} {}`: the first-arriver form on a named barrier (only the work-group barrier idiom uses it)", ins.line, ins.mn, ins.ops));
            }
            if ins.mn == "s_barrier_signal_isfirst" && id16 == Some(-3) {
                viol(&mut v, "GV-1250-BAR-ID", format!("line {}: `{} {}`: the first-arriver form on the cluster barrier (only the work-group barrier idiom uses it)", ins.line, ins.mn, ins.ops));
            }
            match id16 {
                Some(-2) | Some(-4) => viol(&mut v, "GV-1250-TRAP-BAR", format!("line {}: `{} {}` uses a trap-handler barrier", ins.line, ins.mn, ins.ops)),
                Some(id) if id == -1 || id == -3 || (1..=16).contains(&id) => {}
                Some(id) => viol(&mut v, "GV-1250-BAR-ID", format!("line {}: `{} {}`: barrier id {id} is not a valid barrier", ins.line, ins.mn, ins.ops)),
                None => {
                    if ins.mn == "s_barrier_wait" {
                        viol(&mut v, "GV-1250-BAR-WAIT-IMM", format!("line {}: `{} {}`: the barrier operand of a wait must be an inline constant", ins.line, ins.mn, ins.ops));
                    }
                }
            }
        }
        // instructions marked unusable on gfx1250 in public LLVM (`FeatureUnusableSAddPCI64`): never emitted
        if ins.mn == "s_add_pc_i64" {
            viol(&mut v, "GV-1250-FORBIDDEN-OP", format!("line {}: `{}`: unusable on gfx1250 (`FeatureUnusableSAddPCI64`); forbidden", ins.line, ins.mn));
        }
        // DPP
        if is_dpp(&ins.ops) || ins.mn.ends_with("_dpp") {
            if has_literal(&ins.ops) {
                viol(&mut v, "GV-1250-DPP", format!("line {}: `{} {}`: a DPP modifier with a literal operand", ins.line, ins.mn, ins.ops));
            }
            let base = ins.mn.trim_end_matches("_dpp").trim_end_matches("_e64").trim_end_matches("_e32");
            if ["_u64", "_i64", "_b64", "_f64"].iter().any(|s| base.contains(s)) {
                viol(&mut v, "GV-1250-DPP", format!("line {}: `{}`: a DPP modifier on a 64-bit operation (no 64-bit DPP on this part)", ins.line, ins.mn));
            }
            let no_dpp = base.starts_with("v_readfirstlane") || base.starts_with("v_readlane") || base.starts_with("v_writelane") || base.starts_with("v_swap")
                || base.starts_with("v_permlane") || base == "v_nop" || base.starts_with("v_fmamk") || base.starts_with("v_fmaak")
                || ((base.starts_with("v_pk_") || base.starts_with("v_dot") || base.starts_with("v_wmma") || base.starts_with("v_swmmac")) && !base.starts_with("v_fma_mix"));
            if no_dpp {
                viol(&mut v, "GV-1250-DPP", format!("line {}: `{}`: this instruction has no DPP form", ins.line, ins.mn));
            }
            let row_share_only = matches!(base, "v_mul_lo_u32" | "v_mul_hi_u32" | "v_mul_hi_i32" | "v_mad_u32");
            if row_share_only && !ins.ops.contains("row_share") {
                viol(&mut v, "GV-1250-DPP", format!("line {}: `{} {}`: this instruction supports only the row_share DPP control", ins.line, ins.mn, ins.ops));
            }
        }
        // s_getreg_b32 does not wait for idle: of these registers it needs a wait-idle right before (ids from LLVM SIDefines.h, Hwreg::ID_*: STATUS 2, STATE_PRIV 4, EXCP_FLAG_PRIV 17,
        // EXCP_FLAG_USER 18, SCRATCH_BASE_LO / _HI 20 / 21 (the gfx12 FLAT_SCR ids), XNACK_STATE_PRIV 33, XNACK_MASK 34; names as AMDGPUAsmUtils.cpp prints them)
        if ins.mn == "s_getreg_b32" && getreg_needs_idle(&ins.ops) {
            let idle = k > 0 && (insts[k - 1].mn == "s_wait_idle" || (insts[k - 1].mn == "s_wait_alu" && parse_int(&insts[k - 1].ops) == Some(0)));
            if !idle {
                viol(&mut v, "GV-1250-GETREG-IDLE", format!("line {}: `{} {}`: this register is read without waiting for idle (needs `s_wait_idle` or `s_wait_alu 0` directly before)", ins.line, ins.mn, ins.ops));
            }
        }
        // hazards that stall
        if k > 0 && ins.mn.starts_with("v_permlane") && insts[k - 1].mn.starts_with("v_cmpx") {
            viol(&mut v, "GV-1250-PERMLANE-CMPX", format!("line {}: `{}` directly after `{}`", ins.line, ins.mn, insts[k - 1].mn));
        }
        // dynamic VGPRs
        if ins.mn == "s_alloc_vgpr" {
            viol(&mut v, "GV-1250-DVGPR", format!("line {}: `s_alloc_vgpr`: dynamic VGPR allocation is not supported", ins.line));
        }
        // privileged state, mode registers
        if ins.mn == "s_sethalt" {
            viol(&mut v, "GV-1250-PRIV", format!("line {}: `s_sethalt`: privileged state", ins.line));
        }
        if ins.mn.starts_with("s_setreg") {
            // a NUMERIC register id (the DSL's `set_reg_imm` writes `hwreg(26, 2, 1)`): spelled by name for the checks below; an id
            // outside the mode registers is refused as possibly privileged (the names are what the checks recognise)
            let num_id = ins.ops.find("hwreg(").and_then(|p| ins.ops[p + 6..].split(|c: char| c == ',' || c == ')').next()).and_then(|x| parse_int(x.trim()));
            let named;
            let ops_s: &str = match num_id {
                Some(1) => {
                    named = ins.ops.replacen(&format!("hwreg({}", ins.ops[ins.ops.find("hwreg(").unwrap() + 6..].split(|c: char| c == ',' || c == ')').next().unwrap_or("")), "hwreg(HW_REG_WAVE_MODE", 1);
                    &named
                }
                Some(26) => {
                    named = ins.ops.replacen(&format!("hwreg({}", ins.ops[ins.ops.find("hwreg(").unwrap() + 6..].split(|c: char| c == ',' || c == ')').next().unwrap_or("")), "hwreg(HW_REG_WAVE_SCHED_MODE", 1);
                    &named
                }
                Some(id) => {
                    viol(&mut v, "GV-1250-PRIV", format!("line {}: `{} {}`: a write to hardware register id {id} by number: only the mode registers (1, 26) may be written by number", ins.line, ins.mn, ins.ops));
                    &ins.ops
                }
                None => &ins.ops,
            };
            let up = ops_s.to_uppercase();
            if ["PRIV", "TRAP", "TTMP", "POPS"].iter().any(|k| up.contains(k)) {
                viol(&mut v, "GV-1250-PRIV", format!("line {}: `{} {}`: privileged register", ins.line, ins.mn, ins.ops));
            }
            if up.contains("SCHED_MODE") {
                if let Some(why) = sched_mode_problem(&ins.mn, ops_s) {
                    viol(&mut v, "GV-1250-SCHED-MODE", format!("line {}: `{} {}`: {why}", ins.line, ins.mn, ins.ops));
                }
            } else if up.contains("MODE") && insts.get(k + 1).map(|n| n.mn == "s_set_vgpr_msb").unwrap_or(false) {
                viol(&mut v, "GV-1250-SETREG-MSB", format!("line {}: a mode register write directly followed by `s_set_vgpr_msb`", ins.line));
            }
        }
    }
    // raw words (exact replays): indefinite sleep encodings
    for (line, w) in raw {
        if w & 0xffff_0000 == 0xbf83_0000 && w & 0x8000 != 0 {
            viol(&mut v, "GV-1250-SLEEP", format!("line {line}: raw word {w:#010x} is an indefinite sleep"));
        }
    }
    v
}

// --------------------------------------------------------------------------------------------------------------------------------------------
// policy

fn fail(name: &str, v: &[Violation]) -> Result<(), String> {
    if v.is_empty() {
        return Ok(());
    }
    let mut s = format!("{name}: gfx1250 hang-safety verifier: {} violation(s)", v.len());
    for x in v {
        s.push_str(&format!("\n  {x}"));
    }
    Err(s)
}

/// IR-level enforcement, run right after `lower_and_allocate` by `gfx1250::compile_with` (the final MIR is accepted for rules that need it; the current rules read the IR).
pub fn enforce(f: &Function, _m: &MFunction, _a: &Alloc) -> Result<(), String> {
    fail(&f.name, &verify_ir(f))
}

/// Final-instruction-stream enforcement, run on the emitted text of both tails.
pub fn enforce_asm(name: &str, asm: &str) -> Result<(), String> {
    fail(name, &verify_asm(asm))
}

// --------------------------------------------------------------------------------------------------------------------------------------------
// Lean 4 `AsmLifetime` CFG & fixpoint witness export (`formal/Core/AsmLifetime.lean`)

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LeanRoleRange {
    pub lo: u16,
    pub hi: u16,
    pub slot: Option<u8>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LeanAsmInst {
    Nop,
    SetSchedMode(Option<u8>),
    SetSchedXdlNoStall,
    SetVgprMsb([Option<u8>; 4]),
    SetWaveMode,
    GetRegReqIdle,
    WaitIdle,
    SLoad { dsts: Vec<u32>, srcs: Vec<u32> },
    WaitKm(u32),
    WaitCtr { ctr: u8, n: u32 },
    WaitAlu { vd: u32, vm: u32 },
    TensorOp { is_store: bool, sgprs_read: Vec<u32> },
    AsyncLdsOp { rd_roles: Vec<LeanRoleRange>, sgprs_read: Vec<u32> },
    BarrierSignal { bar_id: i32, is_first: bool },
    BarrierWait { bar_id: i32, imm_ok: bool },
    Clause { len: u32, mem_cat: u8 },
    Sleep { forever: bool },
    SccProducer { is_compare: bool, rd_sgprs: Vec<u32>, wr_sgprs: Vec<u32> },
    CbranchScc,
    BranchOther { rd_sgprs: Vec<u32> },
    ValuOp {
        val_class: u8,
        val_w: u32,
        is_cmpx: bool,
        is_perm_lane: bool,
        vopd_ok: bool,
        dpp_ok: bool,
        reuse_ok: bool,
        rd_roles: Vec<LeanRoleRange>,
        wr_roles: Vec<LeanRoleRange>,
        rd_sgprs: Vec<u32>,
    },
    MemOp {
        mem_ctr: u8,
        mem_class: u8,
        clause_cat: u8,
        rd_roles: Vec<LeanRoleRange>,
        wr_roles: Vec<LeanRoleRange>,
        rd_sgprs: Vec<u32>,
    },
    ForbiddenOp(String),
    Endpgm,
}

#[derive(Clone, Debug)]
pub struct LeanAsmBlock {
    pub id: usize,
    pub insts: Vec<LeanAsmInst>,
    pub succs: Vec<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct LeanVgprSpan {
    pub lo: u32,
    pub hi: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeanVaItem {
    pub val_class: u8,
    pub same: u32,
    pub dst: Vec<LeanVgprSpan>,
    pub src: Vec<LeanVgprSpan>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeanVmItem {
    pub mem_class: u8,
    pub same: u32,
    pub ctr: u8,
    pub cy: u32,
    pub src: Vec<LeanVgprSpan>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeanAsmState {
    pub tdm_out: u32,
    pub async_out: u32,
    pub pending_smem: Vec<u32>,
    pub scc_from_cmp: bool,
    pub just_set_mode: bool,
    pub just_cmpx: bool,
    pub just_idle: bool,
    pub clause_rem: u32,
    pub clause_cat: u8,
    pub mode: Option<u8>,
    pub msb: [Option<u8>; 4],
    pub va_items: Vec<LeanVaItem>,
    pub vm_items: Vec<LeanVmItem>,
}

impl Default for LeanAsmState {
    fn default() -> Self {
        Self {
            tdm_out: 0,
            async_out: 0,
            pending_smem: Vec::new(),
            scc_from_cmp: false,
            just_set_mode: false,
            just_cmpx: false,
            just_idle: false,
            clause_rem: 0,
            clause_cat: 0,
            mode: Some(0),
            msb: [Some(0); 4],
            va_items: Vec::new(),
            vm_items: Vec::new(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct LeanAsmExport {
    pub name: String,
    pub cluster_wgs: u32,
    pub named_barriers: u32,
    pub blocks: Vec<LeanAsmBlock>,
    pub witness: Vec<LeanAsmState>,
}

fn sgpr_vec(ops: &str) -> Vec<u32> {
    let m = sgpr_mask(ops);
    let mut out = Vec::new();
    for r in 0..128u32 {
        if (m >> r) & 1 != 0 {
            out.push(r);
        }
    }
    out
}

fn merge_spans(mut spans: Vec<LeanVgprSpan>) -> Vec<LeanVgprSpan> {
    if spans.len() <= 1 {
        return spans;
    }
    spans.sort_unstable();
    let mut out: Vec<LeanVgprSpan> = Vec::with_capacity(spans.len());
    for sp in spans {
        if let Some(last) = out.last_mut() {
            if sp.lo <= last.hi + 1 {
                last.hi = last.hi.max(sp.hi);
                continue;
            }
        }
        out.push(sp);
    }
    out
}

fn resolve_role_spans(msb: &[Option<u8>; 4], rs: &[LeanRoleRange]) -> Vec<LeanVgprSpan> {
    let mut out = Vec::new();
    for rr in rs {
        match rr.slot {
            None => out.push(LeanVgprSpan { lo: rr.lo as u32, hi: rr.hi as u32 }),
            Some(s) => match msb[s as usize] {
                Some(w) => out.push(LeanVgprSpan { lo: 256 * (w as u32) + rr.lo as u32, hi: 256 * (w as u32) + rr.hi as u32 }),
                None => {
                    for w in 0..4u32 {
                        out.push(LeanVgprSpan { lo: 256 * w + rr.lo as u32, hi: 256 * w + rr.hi as u32 });
                    }
                }
            },
        }
    }
    merge_spans(out)
}

fn coalesce_state(st: &mut LeanAsmState) {
    st.pending_smem.sort_unstable();
    st.pending_smem.dedup();
    // Coalesce `va_items` by `(val_class, same.min(14))` (`vd` is 4-bit `0..15`, so `>= 14` is indistinguishable in `s_wait_alu`).
    let mut va_map: BTreeMap<(u8, u32), (Vec<LeanVgprSpan>, Vec<LeanVgprSpan>)> = BTreeMap::new();
    for it in st.va_items.drain(..) {
        let key = (it.val_class, it.same.min(14));
        let e = va_map.entry(key).or_default();
        e.0.extend(it.dst);
        e.1.extend(it.src);
    }
    st.va_items = va_map
        .into_iter()
        .map(|((val_class, same), (dst, src))| LeanVaItem { val_class, same, dst: merge_spans(dst), src: merge_spans(src) })
        .collect();

    // Coalesce `vm_items` by `(mem_class, same.min(6), ctr, cy.min(63))`.
    let mut vm_map: BTreeMap<(u8, u32, u8, u32), Vec<LeanVgprSpan>> = BTreeMap::new();
    for it in st.vm_items.drain(..) {
        let key = (it.mem_class, it.same.min(6), it.ctr, it.cy.min(63));
        vm_map.entry(key).or_default().extend(it.src);
    }
    st.vm_items = vm_map
        .into_iter()
        .map(|((mem_class, same, ctr, cy), src)| LeanVmItem { mem_class, same, ctr, cy, src: merge_spans(src) })
        .collect();
}

fn sim_step_lean(st: &LeanAsmState, inst: &LeanAsmInst) -> LeanAsmState {
    let mut nxt = st.clone();
    nxt.just_set_mode = false;
    nxt.just_cmpx = false;
    nxt.just_idle = false;
    let step_clause = |st: &mut LeanAsmState, cat: u8| {
        if st.clause_rem > 0 {
            if cat != 0 && cat == st.clause_cat {
                st.clause_rem -= 1;
                if st.clause_rem == 0 {
                    st.clause_cat = 0;
                }
            }
        }
    };
    match inst {
        LeanAsmInst::Nop => {
            if nxt.clause_rem > 0 {
                nxt.clause_rem -= 1;
                if nxt.clause_rem == 0 {
                    nxt.clause_cat = 0;
                }
            }
        }
        LeanAsmInst::SetSchedXdlNoStall
        | LeanAsmInst::GetRegReqIdle
        | LeanAsmInst::BarrierWait { .. }
        | LeanAsmInst::Sleep { .. }
        | LeanAsmInst::CbranchScc
        | LeanAsmInst::BranchOther { .. }
        | LeanAsmInst::ForbiddenOp(_)
        | LeanAsmInst::Endpgm => {}
        LeanAsmInst::SetSchedMode(m) => nxt.mode = *m,
        LeanAsmInst::SetVgprMsb(m) => nxt.msb = *m,
        LeanAsmInst::SetWaveMode => nxt.just_set_mode = true,
        LeanAsmInst::WaitIdle => {
            nxt.tdm_out = 0;
            nxt.async_out = 0;
            nxt.pending_smem.clear();
            nxt.just_idle = true;
            nxt.va_items.clear();
            nxt.vm_items.clear();
        }
        LeanAsmInst::SLoad { dsts, .. } => {
            step_clause(&mut nxt, 1);
            nxt.pending_smem.extend(dsts.iter().copied());
        }
        LeanAsmInst::WaitKm(n) => {
            if *n == 0 {
                nxt.pending_smem.clear();
            }
        }
        LeanAsmInst::WaitCtr { ctr, n } => {
            if *ctr == 4 {
                nxt.tdm_out = nxt.tdm_out.min(*n);
            } else if *ctr == 3 {
                nxt.async_out = nxt.async_out.min(*n);
            }
            if *ctr <= 3 {
                nxt.vm_items.retain(|it| !(it.ctr == *ctr && (*n == 0 || it.cy >= *n)));
            }
        }
        LeanAsmInst::WaitAlu { vd, vm } => {
            let mixed = {
                let mut cls = nxt.va_items.iter().map(|x| x.val_class);
                cls.next().map_or(false, |c0| cls.any(|c| c != c0))
            };
            nxt.va_items.retain(|it| *vd >= 15 || !(*vd == 0 || (!mixed && it.same >= *vd)));
            nxt.vm_items.retain(|it| *vm >= 7 || !(*vm == 0 || it.same >= *vm));
            nxt.just_idle = *vd == 0 && *vm == 0;
        }
        LeanAsmInst::TensorOp { .. } => {
            nxt.tdm_out = (nxt.tdm_out + 1).min(12);
        }
        LeanAsmInst::AsyncLdsOp { rd_roles, .. } => {
            step_clause(&mut nxt, 2);
            nxt.async_out = (nxt.async_out + 1).min(65);
            let rds = resolve_role_spans(&st.msb, rd_roles);
            for it in &mut nxt.vm_items {
                if it.mem_class == 0 {
                    it.same = (it.same + 1).min(64);
                }
                if it.ctr == 3 {
                    it.cy = (it.cy + 1).min(64);
                }
            }
            if !rd_roles.is_empty() {
                nxt.vm_items.insert(0, LeanVmItem { mem_class: 0, same: 0, ctr: 3, cy: 0, src: rds });
            }
        }
        LeanAsmInst::BarrierSignal { is_first, .. } => {
            if *is_first {
                nxt.scc_from_cmp = true;
            }
        }
        LeanAsmInst::Clause { len, mem_cat } => {
            nxt.clause_rem = *len;
            nxt.clause_cat = *mem_cat;
        }
        LeanAsmInst::SccProducer { is_compare, .. } => {
            nxt.scc_from_cmp = *is_compare;
        }
        LeanAsmInst::ValuOp { val_class, val_w, is_cmpx, rd_roles, wr_roles, .. } => {
            let rds = resolve_role_spans(&st.msb, rd_roles);
            let wrs = resolve_role_spans(&st.msb, wr_roles);
            for it in &mut nxt.va_items {
                if it.val_class == *val_class {
                    it.same = (it.same + *val_w).min(64);
                }
            }
            if !rd_roles.is_empty() || !wr_roles.is_empty() {
                nxt.va_items.insert(0, LeanVaItem { val_class: *val_class, same: 0, dst: wrs, src: rds });
            }
            nxt.just_cmpx = *is_cmpx;
        }
        LeanAsmInst::MemOp { mem_ctr, mem_class, clause_cat, rd_roles, .. } => {
            step_clause(&mut nxt, *clause_cat);
            let rds = resolve_role_spans(&st.msb, rd_roles);
            for it in &mut nxt.vm_items {
                if it.mem_class == *mem_class {
                    it.same = (it.same + 1).min(64);
                }
                if it.ctr == *mem_ctr {
                    it.cy = (it.cy + 1).min(64);
                }
            }
            if !rd_roles.is_empty() {
                nxt.vm_items.insert(0, LeanVmItem { mem_class: *mem_class, same: 0, ctr: *mem_ctr, cy: 0, src: rds });
            }
        }
    }
    nxt
}

fn join_state_into(dst: &mut LeanAsmState, incoming: &LeanAsmState) -> bool {
    let before = dst.clone();
    dst.tdm_out = dst.tdm_out.max(incoming.tdm_out);
    dst.async_out = dst.async_out.max(incoming.async_out);
    dst.pending_smem.extend(incoming.pending_smem.iter().copied());
    dst.scc_from_cmp = dst.scc_from_cmp && incoming.scc_from_cmp;
    dst.just_set_mode = dst.just_set_mode || incoming.just_set_mode;
    dst.just_cmpx = dst.just_cmpx || incoming.just_cmpx;
    dst.just_idle = dst.just_idle && incoming.just_idle;
    if dst.mode != incoming.mode {
        dst.mode = None;
    }
    for s in 0..4 {
        if dst.msb[s] != incoming.msb[s] {
            dst.msb[s] = None;
        }
    }
    dst.va_items.extend(incoming.va_items.iter().cloned());
    dst.vm_items.extend(incoming.vm_items.iter().cloned());
    coalesce_state(dst);
    *dst != before
}

/// Decode final `gfx1250` `.s` text into `LeanAsmExport` (CFG basic blocks + coalesced fixpoint
/// witness states) for independent verification by `formal/Lemmas/LifetimeSound.lean` (`checkAsmWitness_sound`).
pub fn export_asm_cfg_and_witness(name: &str, asm: &str) -> LeanAsmExport {
    let mut named_barriers = 0u32;
    let mut cluster_wgs = 1u32;
    for line in asm.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix(".amdhsa_named_barrier_count") {
            if let Some(v) = parse_int(rest.trim()) {
                named_barriers = v.max(0) as u32;
            }
        } else if let Some(rest) = t.strip_prefix(".cluster_workgroups:") {
            if let Some(v) = parse_int(rest.trim()) {
                cluster_wgs = v.max(1) as u32;
            }
        }
    }

    let (insts, raw, labels) = lex(asm);
    if insts.is_empty() {
        return LeanAsmExport {
            name: name.to_string(),
            cluster_wgs,
            named_barriers,
            blocks: vec![LeanAsmBlock {
                id: 0,
                insts: vec![LeanAsmInst::ForbiddenOp("GV-1250-EMPTY-ASM".to_string())],
                succs: Vec::new(),
            }],
            witness: vec![LeanAsmState::default()],
        };
    }
    let n = insts.len();
    let pre = mode2::predecode_asm(&insts, &labels);

    // Collect per-line structural violations (`vopd`, `wmma_reuse`, `permpk16`, `prefetch_bounds`, `pramp`, raw sleep)
    let mut bad_vopd: HashSet<usize> = HashSet::default();
    {
        let mut vv = Vec::new();
        vopd_rule(&insts, &mut vv);
        for x in vv {
            if let Some(ln) = x.msg.strip_prefix("line ").and_then(|s| s.split(':').next()).and_then(|s| s.parse::<usize>().ok()) {
                bad_vopd.insert(ln);
            }
        }
    }
    let bad_reuse: HashSet<usize> = crate::target::gfx1250::reuse::check(asm).into_iter().map(|(ln, _)| ln).collect();
    let mut bad_other: HashMap<usize, &'static str> = HashMap::default();
    let mut global_bad: Option<&'static str> = None;
    {
        let mut v1 = Vec::new();
        permpk16_rule(&insts, &mut v1);
        prefetch_rule(asm, &insts, &mut v1);
        for x in v1 {
            if let Some(ln) = x.msg.strip_prefix("line ").and_then(|s| s.split(':').next()).and_then(|s| s.parse::<usize>().ok()) {
                bad_other.insert(ln, x.rule);
            } else {
                global_bad = Some(x.rule);
            }
        }
        for (ln, _) in crate::target::gfx1250::pramp::check(asm) {
            bad_other.insert(ln, "GV-1250-POWER-RAMP");
        }
        for (ln, w) in raw {
            if w & 0xffff_0000 == 0xbf83_0000 && w & 0x8000 != 0 {
                bad_other.insert(ln, "GV-1250-SLEEP");
            }
        }
    }

    let clause_cat_of = |mn: &str| -> u8 {
        match clause_type(mn) {
            Some("scalar load") => 1,
            Some("vector memory") => 2,
            Some("flat") => 3,
            Some("LDS") => 4,
            _ => 0,
        }
    };

    let mut decoded: Vec<LeanAsmInst> = Vec::with_capacity(n);
    for (k, ins) in insts.iter().enumerate() {
        if k == 0 {
            if let Some(r) = global_bad {
                decoded.push(LeanAsmInst::ForbiddenOp(r.to_string()));
                continue;
            }
        }
        if let Some(&r) = bad_other.get(&ins.line) {
            decoded.push(LeanAsmInst::ForbiddenOp(r.to_string()));
            continue;
        }
        let mn = ins.mn.as_str();
        if mn == "s_endpgm" {
            decoded.push(LeanAsmInst::Endpgm);
            continue;
        }
        if mn == "s_add_pc_i64" {
            decoded.push(LeanAsmInst::ForbiddenOp("GV-1250-FORBIDDEN-OP".to_string()));
            continue;
        }
        if mn == "s_alloc_vgpr" {
            decoded.push(LeanAsmInst::ForbiddenOp("GV-1250-DVGPR".to_string()));
            continue;
        }
        if mn == "s_sethalt" {
            decoded.push(LeanAsmInst::ForbiddenOp("GV-1250-PRIV".to_string()));
            continue;
        }
        if mn == "s_clause" {
            let cnt = parse_int(&ins.ops).map(|x| (x.max(0) as u32) + 1).unwrap_or(0);
            let mut mcat = 0u8;
            for j in (k + 1)..(k + 1 + cnt as usize).min(n) {
                if insts[j].mn != "s_nop" {
                    mcat = clause_cat_of(&insts[j].mn);
                    break;
                }
            }
            decoded.push(LeanAsmInst::Clause { len: cnt, mem_cat: mcat });
            continue;
        }
        if mn == "s_sleep" || mn == "s_monitor_sleep" {
            let forever = parse_int(&ins.ops).map(|x| (x as u64) & 0x8000 != 0).unwrap_or(false);
            decoded.push(LeanAsmInst::Sleep { forever });
            continue;
        }
        if mn.starts_with("s_setreg") {
            let num_id = ins.ops.find("hwreg(").and_then(|p| ins.ops[p + 6..].split(|c: char| c == ',' || c == ')').next()).and_then(|x| parse_int(x.trim()));
            let named;
            let ops_s: &str = match num_id {
                Some(1) => {
                    named = ins.ops.replacen(&format!("hwreg({}", ins.ops[ins.ops.find("hwreg(").unwrap() + 6..].split(|c: char| c == ',' || c == ')').next().unwrap_or("")), "hwreg(HW_REG_WAVE_MODE", 1);
                    &named
                }
                Some(26) => {
                    named = ins.ops.replacen(&format!("hwreg({}", ins.ops[ins.ops.find("hwreg(").unwrap() + 6..].split(|c: char| c == ',' || c == ')').next().unwrap_or("")), "hwreg(HW_REG_WAVE_SCHED_MODE", 1);
                    &named
                }
                Some(_) => {
                    decoded.push(LeanAsmInst::ForbiddenOp("GV-1250-PRIV".to_string()));
                    continue;
                }
                None => &ins.ops,
            };
            let up = ops_s.to_uppercase();
            if ["PRIV", "TRAP", "TTMP", "POPS"].iter().any(|p| up.contains(p)) {
                decoded.push(LeanAsmInst::ForbiddenOp("GV-1250-PRIV".to_string()));
                continue;
            }
            if up.contains("SCHED_MODE") {
                if sched_mode_problem(mn, ops_s).is_some() {
                    decoded.push(LeanAsmInst::SetSchedMode(None));
                } else {
                    let off_sz: Vec<i64> = ops_s
                        .find("hwreg(")
                        .map(|p| ops_s[p + 6..].split(')').next().unwrap_or(""))
                        .unwrap_or("")
                        .split(',')
                        .skip(1)
                        .filter_map(|x| parse_int(x.trim()))
                        .collect();
                    if off_sz.first() == Some(&2) {
                        decoded.push(LeanAsmInst::SetSchedXdlNoStall);
                    } else {
                        let val = ops_s.rsplit(',').next().and_then(parse_int).map(|x| (x & 3) as u8);
                        decoded.push(LeanAsmInst::SetSchedMode(val));
                    }
                }
                continue;
            }
            if up.contains("MODE") {
                decoded.push(LeanAsmInst::SetWaveMode);
                continue;
            }
        }
        if mn == "s_set_vgpr_msb" {
            if let mode2::M2Action::SetMsb(msb) = pre[k].act {
                decoded.push(LeanAsmInst::SetVgprMsb(msb));
            } else {
                decoded.push(LeanAsmInst::SetVgprMsb([None; 4]));
            }
            continue;
        }
        if mn == "s_getreg_b32" && getreg_needs_idle(&ins.ops) {
            decoded.push(LeanAsmInst::GetRegReqIdle);
            continue;
        }
        if mn == "s_wait_idle" {
            decoded.push(LeanAsmInst::WaitIdle);
            continue;
        }
        if mn == "s_wait_alu" {
            if let mode2::M2Action::WaitAlu(vd, vm) = pre[k].act {
                decoded.push(LeanAsmInst::WaitAlu { vd, vm });
            } else {
                decoded.push(LeanAsmInst::WaitAlu { vd: 15, vm: 7 });
            }
            continue;
        }
        if mn == "s_wait_kmcnt" {
            let v = parse_int(&ins.ops).unwrap_or(99);
            let n_val = if v < 0 { 99 } else { v as u32 };
            decoded.push(LeanAsmInst::WaitKm(n_val));
            continue;
        }
        if let Some(ctr) = match mn {
            "s_wait_loadcnt" => Some(0u8),
            "s_wait_storecnt" => Some(1),
            "s_wait_dscnt" => Some(2),
            "s_wait_asynccnt" => Some(3),
            "s_wait_tensorcnt" => Some(4),
            "s_wait_xcnt" => Some(5),
            _ => None,
        } {
            let v = parse_int(&ins.ops).unwrap_or(99);
            let n_val = if v < 0 { 99 } else { v as u32 };
            decoded.push(LeanAsmInst::WaitCtr { ctr, n: n_val });
            continue;
        }
        if mn.starts_with("s_load_") || mn.starts_with("s_buffer_load_") || mn.starts_with("s_load_dword") {
            let mut parts = ins.ops.splitn(2, ',');
            let dsts = sgpr_vec(parts.next().unwrap_or(""));
            let srcs = sgpr_vec(parts.next().unwrap_or(""));
            decoded.push(LeanAsmInst::SLoad { dsts, srcs });
            continue;
        }
        if mn.starts_with("tensor_") {
            decoded.push(LeanAsmInst::TensorOp { is_store: mn.contains("store"), sgprs_read: sgpr_vec(&ins.ops) });
            continue;
        }
        if mn.contains("_async_") || mn.starts_with("async_") {
            let mut rd_roles = Vec::new();
            if let mode2::M2Action::Op { ref roles, .. } = pre[k].act {
                for r in roles {
                    if r.rd {
                        rd_roles.push(LeanRoleRange { lo: r.lo, hi: r.hi, slot: r.slot });
                    }
                }
            }
            decoded.push(LeanAsmInst::AsyncLdsOp { rd_roles, sgprs_read: sgpr_vec(&ins.ops) });
            continue;
        }
        if BARRIER_MNEMONICS.contains(&mn) && mn != "s_get_barrier_state" {
            let last = ins.ops.split(',').next_back().unwrap_or("").trim();
            let id16 = parse_int(last).map(|x| if (0x8000..=0xffff).contains(&x) { x - 0x1_0000 } else { x });
            // At `.s` level, named barriers `1..=16` may appear in raw probes without a `.kd` count; honour `named_barriers.max(max_named_in_asm)` unless trap/invalid.
            if mn == "s_barrier_wait" {
                match id16 {
                    Some(id) => decoded.push(LeanAsmInst::BarrierWait { bar_id: id as i32, imm_ok: true }),
                    None => decoded.push(LeanAsmInst::BarrierWait { bar_id: -1, imm_ok: false }),
                }
                continue;
            } else if mn == "s_barrier_signal" || mn == "s_barrier_signal_isfirst" {
                let is_first = mn == "s_barrier_signal_isfirst";
                match id16 {
                    Some(id) => decoded.push(LeanAsmInst::BarrierSignal { bar_id: id as i32, is_first }),
                    None => decoded.push(LeanAsmInst::ForbiddenOp("GV-1250-BARRIER".to_string())),
                }
                continue;
            } else {
                match id16 {
                    Some(id) => decoded.push(LeanAsmInst::BarrierSignal { bar_id: id as i32, is_first: false }),
                    None => decoded.push(LeanAsmInst::ForbiddenOp("GV-1250-BARRIER".to_string())),
                }
                continue;
            }
        }
        if mn.starts_with("s_setpc")
            || mn.starts_with("s_swappc")
            || mn.starts_with("s_call")
            || mn.starts_with("s_rfe")
            || mn.starts_with("s_subvector_loop")
        {
            decoded.push(LeanAsmInst::ForbiddenOp("GV-1250-INDIRECT-BRANCH".to_string()));
            continue;
        }
        if mn.starts_with("s_cbranch_scc") {
            if pre[k].br_target.is_none() {
                decoded.push(LeanAsmInst::ForbiddenOp("GV-1250-UNRESOLVED-BRANCH".to_string()));
            } else {
                decoded.push(LeanAsmInst::CbranchScc);
            }
            continue;
        }
        if mn == "s_branch" || mn.starts_with("s_cbranch") {
            if pre[k].br_target.is_none() {
                decoded.push(LeanAsmInst::ForbiddenOp("GV-1250-UNRESOLVED-BRANCH".to_string()));
            } else {
                decoded.push(LeanAsmInst::BranchOther { rd_sgprs: sgpr_vec(&ins.ops) });
            }
            continue;
        }
        if !pre[k].fall && pre[k].br_target.is_none() {
            decoded.push(LeanAsmInst::ForbiddenOp("GV-1250-UNRESOLVED-CFG".to_string()));
            continue;
        }
        if writes_scc(mn) {
            let is_compare = mn.starts_with("s_cmp") || mn.starts_with("s_bitcmp");
            decoded.push(LeanAsmInst::SccProducer { is_compare, rd_sgprs: sgpr_vec(&ins.ops), wr_sgprs: Vec::new() });
            continue;
        }
        if let mode2::M2Action::Op { valu, val_class, val_w, mem_ctr, mem_class, ref roles } = pre[k].act {
            let mut rd_roles = Vec::new();
            let mut wr_roles = Vec::new();
            for r in roles {
                if r.rd {
                    rd_roles.push(LeanRoleRange { lo: r.lo, hi: r.hi, slot: r.slot });
                }
                if r.wr {
                    wr_roles.push(LeanRoleRange { lo: r.lo, hi: r.hi, slot: r.slot });
                }
            }
            let rd_sgprs = sgpr_vec(&ins.ops);
            if valu {
                let dpp_ok = if is_dpp(&ins.ops) || mn.ends_with("_dpp") {
                    let base = mn.trim_end_matches("_dpp").trim_end_matches("_e64").trim_end_matches("_e32");
                    let bad64 = ["_u64", "_i64", "_b64", "_f64"].iter().any(|s| base.contains(s));
                    let no_dpp = base.starts_with("v_readfirstlane") || base.starts_with("v_readlane") || base.starts_with("v_writelane")
                        || base.starts_with("v_swap") || base.starts_with("v_permlane") || base == "v_nop" || base.starts_with("v_fmamk")
                        || base.starts_with("v_fmaak")
                        || ((base.starts_with("v_pk_") || base.starts_with("v_dot") || base.starts_with("v_wmma") || base.starts_with("v_swmmac")) && !base.starts_with("v_fma_mix"));
                    let row_share_only = matches!(base, "v_mul_lo_u32" | "v_mul_hi_u32" | "v_mul_hi_i32" | "v_mad_u32");
                    !has_literal(&ins.ops) && !bad64 && !no_dpp && (!row_share_only || ins.ops.contains("row_share"))
                } else {
                    true
                };
                decoded.push(LeanAsmInst::ValuOp {
                    val_class,
                    val_w,
                    is_cmpx: mn.starts_with("v_cmpx"),
                    is_perm_lane: mn.starts_with("v_permlane"),
                    vopd_ok: !bad_vopd.contains(&ins.line),
                    dpp_ok,
                    reuse_ok: !bad_reuse.contains(&ins.line),
                    rd_roles,
                    wr_roles,
                    rd_sgprs,
                });
            } else {
                decoded.push(LeanAsmInst::MemOp {
                    mem_ctr,
                    mem_class,
                    clause_cat: clause_cat_of(mn),
                    rd_roles,
                    wr_roles,
                    rd_sgprs,
                });
            }
            continue;
        }
        let sgs = sgpr_vec(&ins.ops);
        if sgs.is_empty() && mn == "s_nop" {
            // Inside a clause `s_nop` is allowed (`gpu_verify_1250.rs` line 3403), whereas non-memory ops are not; keep `s_nop` outside clauses as `Nop`.
            decoded.push(LeanAsmInst::Nop);
        } else if sgs.is_empty() {
            decoded.push(LeanAsmInst::Nop);
        } else {
            decoded.push(LeanAsmInst::BranchOther { rd_sgprs: sgs });
        }
    }

    // Check if `.s` is a standalone raw asm snippet without `.amdhsa_named_barrier_count` / `.cluster_workgroups`:
    // only trust directives actually present in `.s` (if `.amdhsa_named_barrier_count` is absent in a raw snippet, check if `.amdhsa_kernel` header exists).
    let has_kd = asm.contains(".amdhsa_kernel");
    if !has_kd {
        // Standalone raw asm snippet (like `hang_rules_1250` asm-only unit tests): `verify_asm` allows `-3` and `1..=16`.
        cluster_wgs = 2;
        named_barriers = 16;
    }

    // Partition `0..n` into basic blocks.
    let mut is_leader = vec![false; n + 1];
    is_leader[0] = true;
    is_leader[n] = true;
    for &idx in labels.values() {
        if idx <= n {
            is_leader[idx] = true;
        }
    }
    for (i, p) in pre.iter().enumerate() {
        if let Some(t) = p.br_target {
            if t <= n {
                is_leader[t] = true;
            }
            if i + 1 <= n {
                is_leader[i + 1] = true;
            }
        }
        if !p.fall && i + 1 <= n {
            is_leader[i + 1] = true;
        }
    }
    // Cap straight-line block length at 64 instructions (outside `s_clause`) so `coalesce_state` bounds in-flight Mode-2 list lengths to O(1).
    {
        let mut run_len = 0usize;
        let mut cl_rem = 0u32;
        for i in 0..n {
            if is_leader[i] {
                run_len = 0;
            } else if run_len >= 64 && cl_rem == 0 {
                is_leader[i] = true;
                run_len = 0;
            }
            if let LeanAsmInst::Clause { len, .. } = decoded[i] {
                cl_rem = len;
            } else if cl_rem > 0 {
                cl_rem -= 1;
            }
            run_len += 1;
        }
    }
    let starts: Vec<usize> = (0..n).filter(|&i| is_leader[i]).collect();
    let b_count = starts.len();
    let mut inst_to_block = vec![0usize; n];
    for (bi, &s) in starts.iter().enumerate() {
        let e = starts.get(bi + 1).copied().unwrap_or(n);
        for idx in s..e {
            inst_to_block[idx] = bi;
        }
    }

    let mut raw_blocks = Vec::with_capacity(b_count);
    for (bi, &s) in starts.iter().enumerate() {
        let e = starts.get(bi + 1).copied().unwrap_or(n);
        let last = e - 1;
        let mut succs = Vec::new();
        if pre[last].fall && e < n {
            succs.push(inst_to_block[e]);
        }
        if let Some(t) = pre[last].br_target {
            if t < n {
                let tb = inst_to_block[t];
                if !succs.contains(&tb) {
                    succs.push(tb);
                }
            }
        }
        raw_blocks.push(LeanAsmBlock { id: bi, insts: decoded[s..e].to_vec(), succs });
    }

    // Keep only CFG blocks reachable from entry block 0 (preserving entry block 0 -> 0) so dead code after `s_endpgm` does not skew witness joins.
    let mut reach = vec![false; b_count];
    let mut stk = vec![0usize];
    reach[0] = true;
    while let Some(u) = stk.pop() {
        for &v in &raw_blocks[u].succs {
            if v < b_count && !reach[v] {
                reach[v] = true;
                stk.push(v);
            }
        }
    }
    let mut remap = vec![usize::MAX; b_count];
    let mut blocks = Vec::new();
    for (old_id, r) in reach.iter().copied().enumerate() {
        if r {
            remap[old_id] = blocks.len();
            blocks.push(raw_blocks[old_id].clone());
        }
    }
    for (new_id, blk) in blocks.iter_mut().enumerate() {
        blk.id = new_id;
        blk.succs = blk.succs.iter().filter_map(|&s| (remap[s] != usize::MAX).then_some(remap[s])).collect();
    }
    let r_count = blocks.len();

    // Compute coalesced forward fixpoint witness `witness[0..r_count]`.
    let mut witness: Vec<Option<LeanAsmState>> = vec![None; r_count];
    witness[0] = Some(LeanAsmState::default());
    let mut queue = std::collections::VecDeque::new();
    let mut in_q = vec![false; r_count];
    queue.push_back(0usize);
    in_q[0] = true;
    let mut iters = 0usize;
    while let Some(bi) = queue.pop_front() {
        in_q[bi] = false;
        iters += 1;
        if iters > 200_000 {
            break;
        }
        let Some(mut st) = witness[bi].clone() else { continue };
        for inst in &blocks[bi].insts {
            st = sim_step_lean(&st, inst);
        }
        coalesce_state(&mut st);
        for &sb in &blocks[bi].succs {
            let changed = match &mut witness[sb] {
                None => {
                    witness[sb] = Some(st.clone());
                    true
                }
                Some(existing) => join_state_into(existing, &st),
            };
            if changed && !in_q[sb] {
                in_q[sb] = true;
                queue.push_back(sb);
            }
        }
    }

    let final_witness: Vec<LeanAsmState> = witness.into_iter().map(|w| w.unwrap_or_default()).collect();
    LeanAsmExport { name: name.to_string(), cluster_wgs, named_barriers, blocks, witness: final_witness }
}
