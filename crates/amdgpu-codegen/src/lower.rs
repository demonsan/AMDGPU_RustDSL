//! Lowering: typed DSL IR -> virtual-register MIR.
//!
//! The lowering is deliberately conservative:
//! * program order is preserved (no scheduling yet),
//! * every immediate is materialised into a register except where the ISA
//!   allows an in-line literal (shift amounts, 64-bit adds, SALU),
//! * `s_waitcnt` is inserted before the first consumer of a pending load, so
//!   the emitted code is safe without relying on hardware scoreboards for VMEM,
//! * loop-carried variables become plain virtual registers, so no phi
//!   elimination is needed downstream.

use std::collections::{HashMap, HashSet};

use amdgpu_dsl::{DType, Function, Node, Op, Opnd, RegionKind, Stmt, ValueId};
use crate::mir::*;

// Compiler optimisations that reduce dynamic VALU count (accuracy-preserving: same values, same
// arithmetic). Selected per kernel profile (`lib.rs`, `with_opts`); DEFAULT `dce,cmpfold`.
//  * `imm`     - constants become in-line / literal operands (VOP2 src0, shift amounts, cndmask false arm)
//                instead of `v_mov` into a register;
//  * `sgpr`    - scalar (SGPR) values are used directly as VALU source operands instead of a `v_mov` copy;
//  * `shl`     - multiplication by a power-of-two constant becomes a shift;
//  * `scalarize` - wave-uniform integer arithmetic (workgroup ids, kernarg values, constants and loop counters /
//                 toggles derived from them with add/mul/shl/lshr/and/xor) is computed with SALU instructions in SGPRs;
//                 a value needed by a VALU instruction is copied with one `v_mov` (cached per region);
//  * `addrfold` - an address `(base + k1) + (y + k2)` used once is formed as `base + y` with `k1+k2` in the DS
//                 offset field, so the `base + k` variants no longer stay live in VGPRs;
//  * `saddr`   - global loads whose address is `kernarg_ptr + vector offset` use the scalar-base form (no 64-bit add);
//  * `dce`     - dead address / clamp chains (`v_add_co`/`v_addc`, `v_cmp`+`v_cndmask`, pointer adds) are removed;
//  * `cmpfold` - `select(cmp(x,y), ..)` re-issues the compare instead of the 0/1 materialisation +
//                `v_cmp_ne`, and the dead materialisation is removed.
thread_local! {
    static OVERRIDE: std::cell::RefCell<Option<Vec<String>>> = const { std::cell::RefCell::new(None) };
    /// Fast bitset for `OVERRIDE` (`u32::MAX` = `OVERRIDE` is `None`, use default `dce | cmpfold`).
    static OVERRIDE_BITS: std::cell::Cell<u32> = const { std::cell::Cell::new(u32::MAX) };
}

#[inline]
fn opt_bit(name: &str) -> u32 {
    match name {
        "dce" => 1 << 0,
        "cmpfold" => 1 << 1,
        "imm" => 1 << 2,
        "sgpr" => 1 << 3,
        "sgpr2" => 1 << 4,
        "shl" => 1 << 5,
        "mulshl" => 1 << 6,
        "scalarize" => 1 << 7,
        "scalarize2" => 1 << 8,
        "waveuni" => 1 << 9,
        "addrfold" => 1 << 10,
        "saddr" => 1 << 11,
        "edgepad" => 1 << 12,
        "salu32" => 1 << 13,
        "cmpneg" => 1 << 14,
        "phicoalesce" => 1 << 15,
        "zeroc" => 1 << 16,
        "lanetuples" => 1 << 17,
        "ifskip" => 1 << 18,
        "tdmsel" => 1 << 19,
        "zeroinit" => 1 << 20,
        "racompact" => 1 << 21,
        "ralru" => 1 << 22,
        "msbgroup" => 1 << 23,
        "mode2" => 1 << 24,
        "cfclean" => 1 << 25,
        "wcse" => 1 << 26,
        "remat1" => 1 << 27,
        "remat2" => 1 << 28,
        "remat3" => 1 << 29,
        "remat4" => 1 << 30,
        _ => 0,
    }
}

struct OptsGuard {
    prev: Option<Vec<String>>,
    prev_b: u32,
}

impl Drop for OptsGuard {
    fn drop(&mut self) {
        let prev = self.prev.take();
        OVERRIDE.with(|o| *o.borrow_mut() = prev);
        OVERRIDE_BITS.with(|c| c.set(self.prev_b));
    }
}

/// Run `f` with the lowering options forced to `opts` on this thread (tests; the environment is not consulted).
pub fn with_opts<R>(opts: &[&str], f: impl FnOnce() -> R) -> R {
    let mut bits = 0u32;
    for s in opts {
        bits |= opt_bit(s);
    }
    let prev_b = OVERRIDE_BITS.with(|c| c.replace(bits));
    let prev = OVERRIDE.with(|o| o.borrow_mut().replace(opts.iter().map(|s| s.to_string()).collect()));
    let _g = OptsGuard { prev, prev_b };
    f()
}

/// The lowering options in effect on this thread (override, environment or default).
pub fn current_opts() -> Vec<String> {
    if let Some(v) = OVERRIDE.with(|o| o.borrow().clone()) {
        return v;
    }
    vec!["dce".to_string(), "cmpfold".to_string()]
}

/// `lower` with extra options on top of the current ones (used by the register-pressure retries).
pub fn lower_with_extra(f: &Function, extra: &[&str]) -> Result<MFunction, String> {
    let mut v = current_opts();
    v.extend(extra.iter().map(|s| s.to_string()));
    let refs: Vec<&str> = v.iter().map(|s| s.as_str()).collect();
    with_opts(&refs, || lower(f))
}

/// `phicoalesce` (opt-in: the lowering token, or AMDC_PHI_COALESCE=1 for A/B runs): `set_var(var, x)` of a V1 / V2 / V16 variable where
/// `x` is a single-use load (or a `frag_cat` of loads) of the current block writes the variable's registers in place (the copy at the
/// loop back edge disappears) when nothing reads or writes the variable after the first of those loads - the existing in-place reload
/// check, extended from V4 / V8 fragments.
#[inline]
pub fn phi_coalesce() -> bool {
    opt_on("phicoalesce") || crate::env_flags::get(|f| f.phi_coalesce, || std::env::var("AMDC_PHI_COALESCE").map_or(false, |v| v == "1"))
}

/// `zeroc` (opt-in: the lowering token, or AMDC_ZERO_C=1): a WMMA whose accumulator operand C is a VARIABLE last set - in the same
/// straight-line code, no control flow between - to the zero fragment uses the zero-C form (`src2` = inline 0) instead of reading the
/// variable's registers; the zeroing copies then die when nothing else reads the variable before it is set again (DCE removes them).
/// (A zero fragment VALUE as C always uses the zero-C form.)
#[inline]
pub fn zero_c() -> bool {
    opt_on("zeroc") || crate::env_flags::get(|f| f.zero_c, || std::env::var("AMDC_ZERO_C").map_or(false, |v| v == "1"))
}

/// Lane tuples (`lanes.rs`) for this lowering: an exact kernel whose register assignment is released, or the `lanetuples` token.
#[inline]
fn lane_tuples_on(exact: bool) -> bool {
    !crate::env_flags::get(|f| f.lanes_off, || std::env::var_os("AMDC_LANES_OFF").is_some())
        && (opt_on("lanetuples") || (exact && crate::exact::release::released(crate::exact::release::REGS)))
}

#[inline]
pub fn opt_on(name: &str) -> bool {
    let bits = OVERRIDE_BITS.with(|c| c.get());
    if bits == u32::MAX {
        return name == "dce" || name == "cmpfold";
    }
    let b = opt_bit(name);
    if b != 0 {
        return (bits & b) != 0;
    }
    OVERRIDE.with(|o| o.borrow().as_ref().map_or(false, |v| v.iter().any(|x| x == name)))
}

/// Is `bits` an in-line constant of the ISA (integers -16..64 and the f32 constants 0, +-0.5, +-1, +-2, +-4, 1/(2pi))?
/// Literals are not allowed where the instruction also reads the constant bus (e.g. `v_cndmask` reads vcc).
fn is_inline_const(bits: i64) -> bool {
    let u = bits as i32 as u32;
    (-16..=64).contains(&bits) || matches!(u, 0x3f00_0000 | 0xbf00_0000 | 0x3f80_0000 | 0xbf80_0000 | 0x4000_0000 | 0xc000_0000 | 0x4080_0000 | 0xc080_0000 | 0x3e22_f983)
}

/// May `bits` be the constant source operand of `op` (placed in src0)?
fn imm_ok(op: MOp, bits: i64) -> bool {
    match op {
        MOp::VMulLoU32 => (-16..=64).contains(&bits), // VOP3 on gfx9: in-line constants only
        MOp::VAddU32 | MOp::VAddF32 | MOp::VSubF32 | MOp::VMulF32 | MOp::VMaxF32 | MOp::VAndB32 | MOp::VXorB32 | MOp::VOrB32 | MOp::VMinI32 => true,
        _ => false,
    }
}

pub fn lower(f: &Function) -> Result<MFunction, String> {
    let errs = amdgpu_dsl::verify(f);
    if !errs.is_empty() {
        return Err(format!(
            "IR verification failed:\n  {}\nIR:\n{}",
            errs.join("\n  "),
            amdgpu_dsl::print::print_dsl(f)
        ));
    }
    // `any_lane` markers carry no code (the wave-level branch is the semantics): lower the function with them substituted away, so marking a
    // condition never changes the generated code
    let stripped;
    let f = if f.stmts().iter().any(|s| matches!(s, Stmt::Let { op: Op::AnyLane(_), .. })) {
        stripped = strip_any_lane(f);
        &stripped
    } else {
        f
    };
    // exact mode: a constant the author pinned is an instruction at its statement (`v_mov` / `s_mov` into the pinned register), not a
    // value folded or cached per use
    let pinned_consts;
    let f = if f.exact {
        pinned_consts = exact_pinned_consts(f);
        &pinned_consts
    } else {
        f
    };
    EXACT_LOWERING.with(|e| e.set(f.exact));
    let mut lw = Lowerer::new(f);
    if f.exact {
        // I1 values the author pinned to an SGPR pair: VOP3 lane masks (`v_cmp_*_e64 s[..]`, read by `v_cndmask_b32_e64 .., s[..]`)
        for mk in &f.reg_plan {
            if let amdgpu_dsl::RegMark::PinS { r: amdgpu_dsl::RegRef::Val(x), base } = mk {
                if f.value_tys.get(*x as usize) == Some(&DType::I1) {
                    if *base == crate::mir::SCC_PIN {
                        lw.scc_i1.insert(*x);
                        continue;
                    }
                    lw.mask_i1.insert(*x);
                    if *base == crate::mir::VCC_PIN {
                        lw.mask_vcc.insert(*x);
                    }
                }
            }
        }
        // readers of every value: (count, the reading statements)
        {
            let pinned: HashSet<ValueId> = f
                .reg_plan
                .iter()
                .filter_map(|mk| match mk {
                    amdgpu_dsl::RegMark::PinV { r: amdgpu_dsl::RegRef::Val(x), .. } | amdgpu_dsl::RegMark::PinS { r: amdgpu_dsl::RegRef::Val(x), .. } => Some(*x),
                    _ => None,
                })
                .collect();
            lw.exact_pinned = pinned.clone();
            let mut readers: HashMap<ValueId, Vec<usize>> = HashMap::new();
            let stmts = f.stmts();
            for (k, st) in stmts.iter().enumerate() {
                let mut ops = match st {
                    Stmt::Let { op, .. } => op.operands(),
                    _ => amdgpu_dsl::stmt_operands(st),
                };
                if let Stmt::SetM0 { value } = st {
                    if !ops.contains(value) {
                        ops.push(*value);
                    }
                }
                for o in ops {
                    if let Opnd::Val(v) = o {
                        readers.entry(v).or_default().push(k);
                    }
                }
            }
            // ghost values: unpinned pure values read only by contract markers (tile / region markers, assumes) or by other ghosts - the
            // verifier evaluates them from the IR; they are no instruction
            {
                let marker = |s: &Stmt| matches!(s, Stmt::TileProduce { .. } | Stmt::TileConsume { .. } | Stmt::Assume { .. });
                let mut ghost: HashSet<ValueId> = stmts
                    .iter()
                    .filter_map(|s| match s {
                        // (also a value no statement reads: region markers of the structure tree carry their operands outside the flat list)
                        Stmt::Let { dst, op } if !pinned.contains(dst) && !op_has_effect(op) => Some(*dst),
                        _ => None,
                    })
                    .collect();
                loop {
                    let drop: Vec<ValueId> = ghost
                        .iter()
                        .copied()
                        .filter(|v| {
                            readers.get(v).map_or(&[][..], |x| x.as_slice()).iter().any(|&r| match &stmts[r] {
                                s if marker(s) => false,
                                Stmt::Let { dst, .. } => !ghost.contains(dst),
                                _ => true,
                            })
                        })
                        .collect();
                    if drop.is_empty() {
                        break;
                    }
                    for v in drop {
                        ghost.remove(&v);
                    }
                }
                lw.ghosts = ghost;
            }
            // a definition evaluated later (at its reader) must see the same operands and the same EXEC: no set_var of a variable it reads,
            // no EXEC change, no control-flow boundary in between
            let movable = |k: usize, to: usize, op: &Op| def_movable(&stmts, k, to, op);
            for (k, st) in stmts.iter().enumerate() {
                let Stmt::Let { dst, op } = st else { continue };
                let rd = readers.get(dst).map(|v| v.as_slice()).unwrap_or(&[]);
                // an unpinned add every reader may evaluate in place (no set_var of its operands in between): foldable into an access's
                // offset even when its operand is a variable
                if matches!(op, Op::AddI32(..)) && !pinned.contains(dst) && !rd.is_empty() && rd.iter().all(|&r| movable(k, r, op)) {
                    lw.fold_ok.insert(*dst);
                }
                match op {
                    // read by set_m0 (and otherwise only by the DMAs' LDS-address operand, which is the verifier's view of M0)
                    Op::AddI32(..) if !pinned.contains(dst) && rd.iter().any(|&r| matches!(&stmts[r], Stmt::SetM0 { .. })) && rd.iter().all(|&r| matches!(&stmts[r], Stmt::SetM0 { .. } | Stmt::BufferLoadLds { .. } | Stmt::LoadGlobalLds { .. })) && rd.iter().filter(|&&r| matches!(&stmts[r], Stmt::SetM0 { .. })).all(|&r| movable(k, r, op)) => {
                        lw.m0_adds.insert(*dst);
                    }
                    Op::Cmp { .. } if rd.len() == 1 && movable(k, rd[0], op) => {
                        if let Stmt::Let { dst: n, op: Op::NotI1(Opnd::Val(c)) } = &stmts[rd[0]] {
                            if c == dst && lw.mask_i1.contains(n) {
                                lw.neg_folded.insert(*dst);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        // exact mode: a value is scalar exactly when the author pinned it to an SGPR (and it is provably wave-uniform)
        let (u, v) = uniform_analysis(f);
        let mut sv: HashSet<ValueId> = HashSet::new();
        let mut svars: HashSet<u32> = HashSet::new();
        for mk in &f.reg_plan {
            if let amdgpu_dsl::RegMark::PinS { r, .. } = mk {
                match r {
                    amdgpu_dsl::RegRef::Val(x) => {
                        sv.insert(*x);
                    }
                    amdgpu_dsl::RegRef::Var(x) => {
                        svars.insert(x.0);
                    }
                }
            }
        }
        lw.uniform = u.into_iter().filter(|x| sv.contains(x)).collect();
        lw.uvars = v.into_iter().filter(|x| svars.contains(&x.0)).collect();
    } else if opt_on("scalarize") {
        let (u, v) = uniform_analysis(f);
        lw.uniform = u;
        lw.uvars = v;
    } else if f.var_tys.iter().any(|t| matches!(t, DType::Ptr | DType::Rsrc)) {
        // (r1) pointer / descriptor variables are SGPR tuples in every mode: only they take the uniformity result here
        let (_, v) = uniform_analysis(f);
        lw.uvars = v.into_iter().filter(|x| matches!(f.var_tys.get(x.0 as usize), Some(DType::Ptr | DType::Rsrc))).collect();
    }
    MAT01.with(|s| s.borrow_mut().clear());
    let res = lw.run(f);
    // diagnostics: which value each virtual register was lowered from (read by `diag::from_compile_error` for allocation failures)
    LAST_ORIGINS.with(|o| *o.borrow_mut() = lw.val.iter().map(|(v, r)| (*r, *v)).collect());
    res?;
    let undef_vars = std::mem::take(&mut lw.undef_vars);
    let mut m = lw.finish()?;
    if !undef_vars.is_empty() {
        check_undef_var_reads(&m, &undef_vars)?;
    }
    for p in CLEANUP {
        crate::timing::time(p.info.name, || (p.run)(&mut m))?;
    }
    Ok(m)
}

thread_local! {
    /// The 0/1 compare materialisations of the current lowering (`cmp_i1`: `v_cmp ; v_cndmask t, 0, one`), by result register. cmpfold and
    /// dce_cmp_pairs act ONLY on these: a select whose false arm is the inline constant 0 (`imm`) has the same shape `v_cndmask d, 0, x`
    /// but is not a 0/1 value (re-folding it into its compare miscompiled topk_per_row with imm).
    static MAT01: std::cell::RefCell<HashSet<VReg>> = std::cell::RefCell::new(HashSet::new());
}

fn is_mat01(inst: &MInst) -> bool {
    inst.op == MOp::VCndmask && matches!(inst.srcs.first(), Some(Src::Imm(0))) && inst.dst.map_or(false, |d| MAT01.with(|s| s.borrow().contains(&d)))
}

/// One lowering clean-up pass on the fresh MIR (gated by the lowering tokens in effect, `opt_on`).
pub struct LowerPass {
    pub info: crate::pass::PassInfo,
    pub run: fn(&mut MFunction) -> Result<(), String>,
}

fn run_select_fold(m: &mut MFunction) -> Result<(), String> {
    // exact mode: the author's compare + select stay as written (no min / max / med3 rewrite)
    if opt_on("cmpfold") && !EXACT_LOWERING.with(|e| e.get()) {
        fold_select_cmp(m);
        // select(a < b, a, b) and friends become v_min / v_max (no vcc, no v_cmp -> v_cndmask hazard), clamp chains v_med3 / min3 / max3
        select_minmax(m);
        dce_cmp_pairs(m);
        fuse_minmax3(m);
    }
    // `selvcc` (gfx1250, opt-in; `selvcc@NAME`: inside the region NAME): the folded selects re-compare per select; a compare identical to
    // the latest VCC compare of the block (same opcode and sources, no VCC / EXEC write and no source redefinition between) is dropped
    if crate::target::cur().name == "gfx1250" && !EXACT_LOWERING.with(|e| e.get()) {
        let names: Vec<String> = current_opts().iter().filter_map(|t| t.strip_prefix("selvcc@").map(|s| s.to_string())).collect();
        if opt_on("selvcc") || !names.is_empty() {
            vcc_cse(m, opt_on("selvcc"), &names);
        }
    }
    Ok(())
}

/// See `selvcc` in `run_select_fold`.
fn vcc_cse(m: &mut MFunction, all: bool, names: &[String]) {
    let regs = m.reg_hints.regions.clone();
    let in_named = |mut r: u16| -> bool {
        while r > 0 {
            let Some((name, parent)) = regs.get(r as usize - 1) else { return false };
            if names.iter().any(|n| n == name) {
                return true;
            }
            r = *parent;
        }
        false
    };
    for bi in 0..m.blocks.len() {
        let mut last: Option<(MOp, Vec<Src>)> = None;
        let mut dead = vec![false; m.blocks[bi].insts.len()];
        for (k, inst) in m.blocks[bi].insts.iter().enumerate() {
            let at = crate::op_attrs::attrs(inst.op);
            let canon_srcs: Vec<Src> = inst.srcs.iter().map(|s| if let Src::Reg(r) = s { Src::Reg(m.canon(*r)) } else { s.clone() }).collect();
            let is_cmp = at.defines_vcc && inst.dst.is_none() && at.mnemonic.starts_with("v_cmp") && !inst.pin;
            if is_cmp {
                if (all || in_named(inst.region)) && last.as_ref().map_or(false, |(op, s)| *op == inst.op && *s == canon_srcs) {
                    dead[k] = true;
                    continue;
                }
                last = Some((inst.op, canon_srcs));
                continue;
            }
            if at.vcc_write || at.defines_vcc || inst.op == MOp::VPtrAdd || at.mnemonic.contains("exec") || format!("{:?}", inst.op).contains("Exec") {
                last = None;
            }
            if let (Some(d), Some((_, s))) = (inst.dst, last.as_ref()) {
                let d = m.canon(d);
                if s.iter().any(|x| matches!(x, Src::Reg(r) if *r == d)) {
                    last = None;
                }
            }
        }
        if dead.iter().any(|d| *d) {
            let mut k = 0;
            m.blocks[bi].insts.retain(|_| {
                k += 1;
                !dead[k - 1]
            });
        }
    }
}
/// Exact mode: the author's instructions all stay; only dead values the author did not pin are removed (values the IR keeps for the
/// verifier only, e.g. a DMA's LDS address next to the author's `set_m0`).
fn exact_dce(m: &mut MFunction) {
    let mut pinned: HashSet<VReg> = HashSet::new();
    for (r, _) in m.reg_hints.pins_v.iter().chain(m.reg_hints.pins_s.iter()) {
        pinned.insert(*r);
        pinned.insert(m.canon(*r));
    }
    loop {
        let mut used: HashSet<VReg> = HashSet::new();
        for b in &m.blocks {
            for i in &b.insts {
                for u in i.uses() {
                    used.insert(m.canon(u));
                }
            }
        }
        let mut changed = false;
        for b in m.blocks.iter_mut() {
            let before = b.insts.len();
            let alias = &m.alias;
            let canon = |r: VReg| alias.get(&r).map(|x| x.0).unwrap_or(r);
            b.insts.retain(|i| {
                let Some(d) = i.dst else { return true };
                // pure ALU only: a load is the author's (issued even when its value is dead, e.g. a prefetch in a drain block)
                let removable = crate::op_attrs::attrs(i.op).dce == crate::op_attrs::Dce::Pure;
                !(removable && !pinned.contains(&d) && !pinned.contains(&canon(d)) && !used.contains(&canon(d)))
            });
            changed |= b.insts.len() != before;
        }
        if !changed {
            break;
        }
    }
}

fn run_dce_loads(m: &mut MFunction) -> Result<(), String> {
    // exact mode: every instruction is the author's (an unused load stays; the clobber check covers its registers)
    if EXACT_LOWERING.with(|e| e.get()) {
        return Ok(());
    }
    // Always: an unused load must not stay (its destination would get a zero-length live range while the load is
    // still in flight and could be reused by a live value: found with sv+dma+kh0 under `dce`).
    dce_full(m, true);
    Ok(())
}
fn run_dce_full(m: &mut MFunction) -> Result<(), String> {
    if opt_on("dce") && !EXACT_LOWERING.with(|e| e.get()) {
        dce_full(m, false);
    }
    Ok(())
}
fn run_remat(m: &mut MFunction) -> Result<(), String> {
    // rematerialise loop-invariant constants next to their loop uses (register pressure; `remat1/2/3` = at most 1/2/any
    // number of loop blocks using the constant)
    if opt_on("remat4") {
        remat_exprs(m);
    } else {
        for (name, k) in [("remat1", 1usize), ("remat2", 2), ("remat3", usize::MAX)] {
            if opt_on(name) {
                remat_consts(m, k);
                break;
            }
        }
    }
    Ok(())
}
fn run_lds_spill(m: &mut MFunction) -> Result<(), String> {
    let spill_n: usize = ["ldsspill8", "ldsspill16", "ldsspill24", "ldsspill32", "ldsspill48", "ldsspill64"].iter().find(|n| opt_on(n)).map(|n| n.trim_start_matches("ldsspill").parse().unwrap()).unwrap_or(0);
    if spill_n > 0 {
        let (n, bytes) = lds_spill(m, spill_n);
        if n > 0 {
            eprintln!("lds-spill: {n} loop-invariant values moved to LDS, {} bytes per value per workgroup, {bytes} bytes total", bytes / (n.max(1) as u32));
            crate::sched::waits::insert_waits(m);
        }
    }
    Ok(())
}
fn run_coalesce(m: &mut MFunction) -> Result<(), String> {
    // exact mode: values keep their own registers (the author's pins); copies between equal pins vanish in exact::finalize
    if EXACT_LOWERING.with(|e| e.get()) {
        return Ok(());
    }
    let renames = coalesce(m);
    if m.reg_hints.active() {
        // a planned value whose producer was coalesced into another register (e.g. a loop variable) is planned as that register
        let rn = |r: VReg| -> VReg {
            let mut r = r;
            while let Some((_, d)) = renames.iter().find(|(s, _)| *s == r) {
                r = *d;
            }
            r
        };
        let h = &mut m.reg_hints;
        for (r, _) in h.pins_v.iter_mut() {
            *r = rn(*r);
        }
        for g in h.share.iter_mut().chain(h.separate.iter_mut()).chain(h.rings.iter_mut().map(|x| &mut x.1)) {
            for r in g.iter_mut() {
                *r = rn(*r);
            }
        }
    }
    Ok(())
}
fn run_jthread(m: &mut MFunction) -> Result<(), String> {
    if opt_on("jthread") {
        crate::cfg_thread::run(m);
    }
    Ok(())
}

fn run_coldlayout(m: &mut MFunction) -> Result<(), String> {
    if opt_on("coldlayout") {
        crate::cfg_thread::cold_layout(m);
    }
    Ok(())
}

fn run_place(m: &mut MFunction) -> Result<(), String> {
    crate::lower_cf::place_layout(m);
    Ok(())
}

fn run_movb64(m: &mut MFunction) -> Result<(), String> {
    if opt_on("movb64") {
        merge_zero_pairs(m);
    }
    Ok(())
}

/// `movb64`: two adjacent writes of zero into the dwords 2k, 2k+1 of one tuple become one `v_mov_b64 v[..], 0` (fragment / accumulator
/// zero-init, the vendor form).
fn merge_zero_pairs(m: &mut MFunction) {
    let zeros: std::collections::HashSet<VReg> = m
        .blocks
        .iter()
        .flat_map(|b| b.insts.iter())
        .filter(|i| i.op == MOp::VMovB32 && i.srcs.is_empty() && i.imm == 0)
        .filter_map(|i| i.dst)
        .collect();
    let is_zero_write = |i: &MInst| i.op == MOp::VWriteSub && matches!(i.srcs.first(), Some(Src::Reg(z)) if zeros.contains(z));
    for b in m.blocks.iter_mut() {
        let insts = std::mem::take(&mut b.insts);
        let mut out: Vec<MInst> = Vec::with_capacity(insts.len());
        let mut i = 0;
        while i < insts.len() {
            let x = &insts[i];
            if is_zero_write(x) && x.imm % 2 == 0 && i + 1 < insts.len() {
                let y = &insts[i + 1];
                if is_zero_write(y) && y.dst == x.dst && y.imm == x.imm + 1 {
                    let mut n = x.clone();
                    n.op = MOp::VZeroSub2;
                    n.srcs.clear();
                    out.push(n);
                    i += 2;
                    continue;
                }
            }
            out.push(insts[i].clone());
            i += 1;
        }
        b.insts = out;
    }
}
/// `zeroc`: a `v_mov_b32` whose register (dword of its root register) is fully rewritten later in the same block before any read is
/// dead - the zeroing copies of an accumulator whose first WMMA now uses the zero-C form (backward per block; live-out = everything).
fn dead_moves_local(m: &mut MFunction) -> usize {
    let alias = m.alias.clone();
    let classes = m.vregs.clone();
    let root = |r: VReg| -> (VReg, u32) {
        let (mut r, mut off) = (r, 0u32);
        let mut n = 0;
        while let Some(&(p, o)) = alias.get(&r) {
            r = p;
            off += o as u32;
            n += 1;
            if n > 16 {
                break;
            }
        }
        (r, off)
    };
    let span = |r: VReg| -> Vec<(VReg, u32)> {
        let (rt, off) = root(r);
        let n = classes.get(r as usize).map_or(1, |c| c.dwords());
        (0..n).map(|k| (rt, off + k)).collect()
    };
    let mut removed = 0;
    for b in m.blocks.iter_mut() {
        let mut dead: std::collections::HashSet<(VReg, u32)> = std::collections::HashSet::new();
        let mut keep = vec![true; b.insts.len()];
        for k in (0..b.insts.len()).rev() {
            let inst = &b.insts[k];
            if inst.op == MOp::VMovB32 {
                if let Some(d) = inst.dst {
                    let sp = span(d);
                    if !sp.is_empty() && sp.iter().all(|x| dead.contains(x)) {
                        keep[k] = false;
                        removed += 1;
                        continue;
                    }
                }
            } else if inst.op == MOp::VWriteSub {
                if let Some(d) = inst.dst {
                    let (rt, off) = root(d);
                    if dead.contains(&(rt, off + inst.imm as u32)) {
                        keep[k] = false;
                        removed += 1;
                        continue;
                    }
                }
            }
            // (a full rewrite: only defs known to write all their dwords - moves and the WMMAs; a partial writer, e.g. a 16-bit load into a
            // half, keeps the earlier value live)
            let full = inst.op == MOp::VMovB32 || inst.op.is_wmma();
            if let (Some(d), true) = (inst.dst, full) {
                for x in span(d) {
                    dead.insert(x);
                }
            }
            for u in inst.uses() {
                for x in span(u) {
                    dead.remove(&x);
                }
            }
        }
        if keep.iter().any(|k| !k) {
            let mut it = keep.into_iter();
            b.insts.retain(|_| it.next().unwrap());
        }
    }
    removed
}

/// The MIR backstop of `declare_vars_undef` (behind the IR check `check_undef_vars`): every read of a dword of such a variable's
/// registers must be preceded by a write of it on EVERY path from the entry (must-defined, forward, intersection over predecessors).
fn check_undef_var_reads(m: &MFunction, vars: &[VReg]) -> Result<(), String> {
    let root = |r: VReg| -> (VReg, u32) {
        let (mut r, mut off) = (r, 0u32);
        let mut n = 0;
        while let Some(&(p, o)) = m.alias.get(&r) {
            r = p;
            off += o as u32;
            n += 1;
            if n > 16 {
                break;
            }
        }
        (r, off)
    };
    let span = |r: VReg| -> Vec<(VReg, u32)> {
        let (rt, off) = root(r);
        let n = m.vregs.get(r as usize).map_or(1, |c| c.dwords());
        (0..n).map(|k| (rt, off + k)).collect()
    };
    let tracked: HashSet<(VReg, u32)> = vars.iter().flat_map(|&r| span(r)).collect();
    if tracked.is_empty() {
        return Ok(());
    }
    let succs = crate::sched::liveness::successors(m);
    let nb = m.blocks.len();
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); nb];
    for (b, ss) in succs.iter().enumerate() {
        for &s in ss {
            preds[s].push(b);
        }
    }
    let transfer = |b: usize, mut d: HashSet<(VReg, u32)>| -> HashSet<(VReg, u32)> {
        for inst in &m.blocks[b].insts {
            if let Some(x) = inst.dst {
                for s in span(x) {
                    if tracked.contains(&s) {
                        d.insert(s);
                    }
                }
            }
        }
        d
    };
    // defined-in per block (None: not reached yet = top)
    let mut din: Vec<Option<HashSet<(VReg, u32)>>> = vec![None; nb];
    din[0] = Some(HashSet::new());
    loop {
        let mut changed = false;
        for b in 1..nb {
            let ins: Vec<HashSet<(VReg, u32)>> = preds[b].iter().filter_map(|&p| din[p].clone().map(|d| transfer(p, d))).collect();
            let new = if ins.is_empty() {
                None
            } else {
                let mut it = ins.into_iter();
                let first = it.next().unwrap();
                Some(it.fold(first, |a, x| a.intersection(&x).copied().collect()))
            };
            if new != din[b] {
                din[b] = new;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    for b in 0..nb {
        let Some(mut d) = din[b].clone() else { continue };
        for (k, inst) in m.blocks[b].insts.iter().enumerate() {
            for u in inst.uses() {
                for s in span(u) {
                    if tracked.contains(&s) && !d.contains(&s) {
                        return Err(format!("{}: block {b} instruction {k} ({:?}) reads a register of a variable declared without an initial value before it is written on every path (declare_vars_undef)", m.name, inst.op));
                    }
                }
            }
            if let Some(x) = inst.dst {
                for s in span(x) {
                    if tracked.contains(&s) {
                        d.insert(s);
                    }
                }
            }
        }
    }
    Ok(())
}

fn run_dce_final(m: &mut MFunction) -> Result<(), String> {
    if !EXACT_LOWERING.with(|e| e.get()) && zero_c() {
        dead_moves_local(m);
    }
    if !EXACT_LOWERING.with(|e| e.get()) {
        dce(m);
    } else {
        exact_dce(m);
    }
    Ok(())
}
fn run_kabatch(m: &mut MFunction) -> Result<(), String> {
    if opt_on("kabatch") {
        batch_kernarg_loads(m);
    }
    Ok(())
}

/// The lowering clean-ups in their order (docs/pass-catalog.md section 2.2).
pub const CLEANUP: &[LowerPass] = {
    use crate::pass::{info, Evidence::*, Stage::Lower, TargetDep::*};
    &[
        LowerPass { info: info("lower-select-fold", Lower, Only, "token cmpfold (default)", &[Test("crates/amdgpu-kernels/tests/mir_invariants.rs")]), run: run_select_fold },
        LowerPass { info: info("lower-dce-loads", Lower, Generic, "always", &[Test("crates/amdgpu-kernels/tests/mir_invariants.rs")]), run: run_dce_loads },
        LowerPass { info: info("lower-dce", Lower, Generic, "token dce (default)", &[Test("crates/amdgpu-kernels/tests/mir_invariants.rs")]), run: run_dce_full },
        LowerPass { info: info("lower-remat", Lower, Generic, "ladder rungs remat1..4", &[Indirect("outer ladder; register_accounting.rs")]), run: run_remat },
        LowerPass { info: info("lower-lds-spill", Lower, Param, "ladder rungs ldsspill8..64 (re-inserts waits)", &[Test("crates/amdgpu-codegen/tests/wait_operands.rs")]), run: run_lds_spill },
        LowerPass { info: info("lower-coalesce", Lower, Generic, "always", &[Indirect("every kernel compiles; md5 manifest")]), run: run_coalesce },
        LowerPass { info: info("lower-movb64", Lower, Only, "token movb64 (zero pairs -> v_mov_b64)", &[Test("crates/amdgpu-kernels/tests/mops_w5.rs")]), run: run_movb64 },
        LowerPass { info: info("lower-dce-final", Lower, Generic, "always", &[Indirect("every kernel compiles; md5 manifest")]), run: run_dce_final },
        LowerPass { info: info("lower-kabatch", Lower, Only, "token kabatch", &[Indirect("GEMM profile; md5 manifest")]), run: run_kabatch },
        LowerPass { info: info("lower-jthread", Lower, Generic, "token jthread (branches on flags known per incoming edge)", &[Test("crates/amdgpu-kernels/tests/jthread.rs")]), run: run_jthread },
        LowerPass { info: info("lower-coldlayout", Lower, Generic, "token coldlayout (blocks of `begin_if_unlikely` branches after the hot code)", &[Test("crates/amdgpu-kernels/tests/jthread.rs")]), run: run_coldlayout },
        LowerPass { info: info("lower-place", Lower, Generic, "always (E5: out-of-line `if` branches at their layout anchors; no-op without anchors)", &[Test("crates/amdgpu-kernels/tests/e5_branches.rs")]), run: run_place },
    ]
};

/// `kabatch`: kernarg loads of the entry block that fall into the same 16-byte-aligned window (inside the kernarg segment) become ONE
/// `s_load_dwordx4` into an SGPR quad; the original destinations become views of it (`m.alias`). Issued at the first load's position (earlier
/// is always valid: the kernarg segment is read-only and every use already waits for `lgkmcnt(0)`).
fn batch_kernarg_loads(m: &mut MFunction) {
    let Some(b0) = m.blocks.first() else { return };
    let size = m.kernarg_size as i64;
    // (inst index, byte offset, dwords, dst)
    let loads: Vec<(usize, i64, i64, VReg)> = b0
        .insts
        .iter()
        .enumerate()
        .filter_map(|(i, x)| match (x.op, x.dst) {
            (MOp::SLoadDword, Some(d)) => Some((i, x.imm, 1, d)),
            (MOp::SLoadDwordx2, Some(d)) => Some((i, x.imm, 2, d)),
            _ => None,
        })
        .collect();
    let mut windows: Vec<i64> = loads.iter().map(|l| l.1 / 16).collect();
    windows.sort();
    windows.dedup();
    let mut remove: Vec<usize> = Vec::new();
    let mut insert: Vec<(usize, MInst)> = Vec::new();
    for w in windows {
        let lo = 16 * w;
        if lo + 16 > size {
            continue;
        }
        let group: Vec<&(usize, i64, i64, VReg)> = loads.iter().filter(|l| l.1 >= lo && l.1 + 4 * l.2 <= lo + 16 && l.1 % 4 == 0).collect();
        if group.len() < 2 || group.iter().any(|l| l.2 == 2 && (l.1 - lo) % 8 != 0) {
            continue;
        }
        let q = m.vregs.len() as VReg;
        m.vregs.push(RClass::S4);
        for l in &group {
            let off = ((l.1 - lo) / 4) as u8;
            // views of an original destination follow it into the quad
            let views: Vec<VReg> = m.alias.iter().filter(|(_, (t, _))| *t == l.3).map(|(a, _)| *a).collect();
            for v in views {
                let (_, o) = m.alias[&v];
                m.alias.insert(v, (q, off + o));
            }
            m.alias.insert(l.3, (q, off));
            remove.push(l.0);
        }
        let first = group.iter().map(|l| l.0).min().unwrap();
        insert.push((first, MInst::new(MOp::SLoadDwordx4).def(q).imm(lo)));
    }
    if insert.is_empty() {
        return;
    }
    let old = std::mem::take(&mut m.blocks[0].insts);
    let mut out = Vec::with_capacity(old.len());
    for (i, x) in old.into_iter().enumerate() {
        for (at, ins) in &insert {
            if *at == i {
                out.push(ins.clone());
            }
        }
        if !remove.contains(&i) {
            out.push(x);
        }
    }
    m.blocks[0].insts = out;
}

#[derive(Default, Clone)]
struct ValMap {
    map: crate::fxhash::FxMap<ValueId, VReg>,
    rc: Vec<u32>,
}

impl ValMap {
    fn new() -> Self {
        Self::default()
    }
    #[inline]
    fn get(&self, k: &ValueId) -> Option<&VReg> {
        self.map.get(k)
    }
    #[inline]
    fn insert(&mut self, k: ValueId, v: VReg) -> Option<VReg> {
        let prev = self.map.insert(k, v);
        if let Some(old) = prev {
            if let Some(c) = self.rc.get_mut(old as usize) {
                *c = c.saturating_sub(1);
            }
        }
        let idx = v as usize;
        if idx >= self.rc.len() {
            self.rc.resize((idx + 1).next_power_of_two().max(64), 0);
        }
        self.rc[idx] += 1;
        prev
    }
    #[inline]
    fn rc_of(&self, r: VReg) -> u32 {
        self.rc.get(r as usize).copied().unwrap_or(0)
    }
    #[inline]
    fn iter(&self) -> std::collections::hash_map::Iter<'_, ValueId, VReg> {
        self.map.iter()
    }
}

impl std::ops::Index<&ValueId> for ValMap {
    type Output = VReg;
    #[inline]
    fn index(&self, k: &ValueId) -> &VReg {
        &self.map[k]
    }
}

struct Lowerer {
    /// diagnostics: the value being lowered (MInst::origin)
    cur_origin: u32,
    /// diagnostics: the statement being lowered (MInst::stmt = index + 1), counted in program order like `Function::stmts()`
    cur_stmt: u32,
    /// exact authored mode (docs/exact-mode.md): forms the author wrote (an MFMA reads its accumulator where it is, no copy into the result)
    exact: bool,
    /// the kernel is launched in workgroup clusters (kd `cluster_dims`): TTMP9 / TTMP7 hold cluster ids there, not workgroup ids
    clustered: bool,
    /// `Permlane32SwapA` value -> the register of its second result (`Permlane32SwapB`)
    swap_second: HashMap<ValueId, VReg>,
    /// exact mode: I1 values held as a lane mask in an SGPR pair
    mask_i1: HashSet<ValueId>,
    /// ... of them, those pinned at VCC
    mask_vcc: HashSet<ValueId>,
    /// exact mode: I1 values held in SCC (scalar compares read by s_cselect / s_cbranch_scc*)
    scc_i1: HashSet<ValueId>,
    /// exact mode: unpinned adds whose readers may evaluate them in place (offset folding through a variable operand)
    fold_ok: HashSet<ValueId>,
    /// exact mode: the block label of each layout key (gotos and `LayoutKey`)
    key_labels: HashMap<u32, u32>,
    /// exact mode: the author's words for the next instruction (`Stmt::AuthorWords`)
    author_words: std::collections::VecDeque<Box<[u32]>>,
    /// exact mode: the next statement is encoded `_e64` (`Stmt::EncodeE64`)
    e64_next: bool,
    /// exact mode: lowering the statement `encode_e64` marks (gfx1250 VOP3 takes a literal in any source)
    in_e64: bool,
    /// exact mode: the values the author pinned
    exact_pinned: HashSet<ValueId>,
    /// exact mode: values only contract markers read (no instruction)
    ghosts: HashSet<ValueId>,
    /// exact mode: unpinned `AddI32` values read only by `set_m0` (lowered there as `s_add_u32 m0, a, b`)
    m0_adds: HashSet<ValueId>,
    /// exact mode: compares read only by a `NotI1` held in the same lane-mask register (the author's negated compare, e.g. v_cmp_nge)
    neg_folded: HashSet<ValueId>,
    mir: MFunction,
    val: ValMap,
    /// Values that were converted from a scalar register into a vector one.
    converted: HashMap<ValueId, VReg>,
    vars: Vec<VReg>,
    consts: HashMap<i64, VReg>,
    /// Constant / conversion caches saved at control-flow entry; anything materialised
    /// inside a branch or loop body must not be assumed by code after it or on the sibling path.
    scope_snaps: Vec<(HashMap<i64, VReg>, HashMap<ValueId, VReg>)>,
    pending_vmem: Vec<VReg>,
    pending_smem: Vec<VReg>,
    pending_lds: Vec<VReg>,
    break_stack: Vec<(u32, u32)>,
    if_stack: Vec<(u32, u32)>,
    /// Pending-load sets at if entry (vmem, smem, lds) and whether the then-branch changed them.
    if_snaps: Vec<((Vec<VReg>, Vec<VReg>, Vec<VReg>), bool)>,
    /// `v_readfirstlane` results of the current block (LDS-DMA bases), keyed by the vector source register.
    rfl_cache: HashMap<VReg, VReg>,
    /// the select condition whose `v_cmp_ne_i32 vcc, c, 0` is the latest VCC write of this block (a following select on the same
    /// condition reuses VCC instead of comparing again); cleared by any other VCC writer and at block starts
    vcc_cond: Option<ValueId>,
    cur: usize,
    next_label: u32,
    defs: HashMap<ValueId, Op>,
    /// How many times each value is used as an operand anywhere in the function.
    use_counts: HashMap<ValueId, usize>,
    /// every operand use of every value (`amdgpu_dsl::stmt_operands`: exhaustive), for rewrites that must see all uses (`var_set_lane`)
    exact_uses: HashMap<ValueId, usize>,
    /// Cache of sub-register views: (tuple, dword offset, class) -> alias vreg.
    alias_cache: HashMap<(VReg, u8, RClass), VReg>,
    /// root register views of loop variables that must be copied at their definition (a use would otherwise see a later write of the variable: `facts::stale_view_roots`)
    view_copy: std::collections::HashSet<ValueId>,
    /// every value some statement reads (precise: through the generated id visitor)
    read_values: std::collections::HashSet<ValueId>,
    /// how many operand slots of all statements read each value
    read_counts: HashMap<ValueId, usize>,
    /// wave-uniform values (amdgpu_dsl::uniform_values)
    dsl_uniform: std::collections::HashSet<ValueId>,
    dsl_uniform_vars: std::collections::HashSet<amdgpu_dsl::VarId>,
    /// Labels of else-blocks that were actually started (the others are synthesised at `endif`).
    else_started: HashSet<u32>,
    /// AGPR requests from the IR (resolved to vregs in inish).
    agpr_marks: Vec<amdgpu_dsl::AgprMark>,
    /// register plan of the kernel (resolved to vregs in `finish`) and the stack of open weave / stage regions (ids into `mir.reg_hints.regions`)
    reg_plan: Vec<amdgpu_dsl::RegMark>,
    region_stack: Vec<u16>,
    /// open plan units (`Stmt::UnitMark`): `MInst::unit` = innermost id + 1
    unit_stack: Vec<u32>,
    /// `Stmt::BranchHint` for the next `BeginIf`; per open if: is its then-branch cold; the depth of open cold then-branches
    next_if_cold: bool,
    cold_ifs: Vec<bool>,
    cold_depth: u32,
    /// E5 (`Stmt::BranchPlace`): the anchor of the next `BeginIf`; per open if: the anchor of its then-branch while it is open; the anchors of
    /// the open out-of-line then-branches (innermost last); anchor ids by name
    next_if_place: Option<u32>,
    place_ifs: Vec<Option<u32>>,
    place_active: Vec<u32>,
    anchor_ids: HashMap<String, u32>,
    /// E5: the conditions of the open out-of-line then-branches (a `break_if` on one of them inside its branch always leaves the loop)
    place_conds: Vec<Opnd>,
    /// `zeroc`: the variables whose current value is the zero fragment (set in the current straight-line code)
    zero_vars: HashSet<u32>,
    /// the registers of variables declared without an initial value (`declare_vars_undef`): checked must-defined before every read
    undef_vars: Vec<VReg>,
    /// `scalarize`: DSL values / loop variables that are wave-uniform integers (computed in SGPRs).
    uniform: HashSet<ValueId>,
    uvars: HashSet<amdgpu_dsl::VarId>,
    /// `addrfold`: integer values held as `reg + constant` without an instruction for the constant (value -> (reg, k)).
    lazy: HashMap<ValueId, (VReg, i64)>,
    /// `gfx1250` >= 64 KiB LDS base materialization cache: entry-block `(base_vreg, aligned_hi)` -> `VReg`, and per-block `(blk, base_vreg, aligned_hi)` -> `VReg`.
    lds_hi_entry: HashMap<(VReg, i64), VReg>,
    lds_hi_blk: HashMap<(usize, VReg, i64), VReg>,
    /// `tdmsel`: the `tensor_load_by_wave` chains decided up front (by the first condition value), and the per-arm descriptor tuples only
    /// those chains read (their words are selected directly: the tuples themselves are never built)
    tdmsel_ok: HashSet<ValueId>,
    tdmsel_skip: HashSet<ValueId>,
    /// the words of a skipped descriptor as they were AT ITS DEFINITION (a word read from a loop variable, or from a register a loop variable
    /// owns, is copied there: a `set_var` between the definition and the chain must not change the descriptor)
    tdmsel_words: HashMap<ValueId, Vec<Src>>,
    tdmsel_g1_cur: HashMap<(usize, ValueId, Vec<ValueId>), VReg>,
    /// lane tuples (`lanes.rs`): the plan and the tuple register of each group (u32::MAX until first needed)
    lanes: crate::lanes::LanePlan,
    lane_tuple: Vec<VReg>,
    /// the tuples of the `frag_cat`s of loads (created by their first load) and how many parts were produced in them
    cat_tuple: HashMap<ValueId, (VReg, usize)>,
    super_tuple: Vec<VReg>,
}

impl Lowerer {
    fn new(f: &Function) -> Self {
        let mut mir = MFunction {
            name: f.name.clone(),
            args: f
                .args
                .iter()
                .map(|a| MArg {
                    name: a.name.clone(),
                    dsl_ty: a.ty,
                    offset: a.kernarg_offset,
                    size: a.size,
                })
                .collect(),
            kernarg_size: f.kernarg_size,
            workgroup_size: f.workgroup_size,
            lds_bytes: f.lds_bytes,
            fp_mode: f.fp_mode,
            exact: f.exact,
            blocks: Vec::new(),
            vregs: Vec::new(),
            loops: Vec::new(),
            alias: HashMap::new(),
            elide_fallthrough: false,
            edge_pad: opt_on("edgepad"),
            ra_dword: opt_on("radword"),
            ra_compact: opt_on("racompact"),
            vopd: opt_on("vopd"),
            vopd_cnd: opt_on("vopdcnd"),
            vopd_cnd_regions: current_opts().iter().filter_map(|t| t.strip_prefix("vopdcnd@").map(|s| s.to_string())).collect(),
            msb_group: opt_on("msbgroup"),
            mode2: opt_on("mode2"),
            ra_lru: opt_on("ralru"),
            agpr_pin: Default::default(), reg_hints: Default::default(),
        };
        mir.blocks.push(Block::new(0));

        let mut defs = HashMap::new();
        let use_counts = value_use_counts(f);
        for st in f.stmts() {
            if let Stmt::Let { dst, op } = st {
                defs.insert(*dst, op.clone());
            }
        }

        let (dsl_uniform, dsl_uniform_vars) = amdgpu_dsl::uniform_values(f);

        Lowerer {
            cur_origin: u32::MAX,
            exact: f.exact,
            clustered: f.kd.iter().any(|(k, v)| k == "cluster_dims" && *v > 1),
            swap_second: HashMap::new(),
            mask_i1: HashSet::new(),
            mask_vcc: HashSet::new(),
            scc_i1: HashSet::new(),
            fold_ok: HashSet::new(),
            key_labels: HashMap::new(),
            author_words: Default::default(),
            m0_adds: HashSet::new(),
            e64_next: false,
            in_e64: false,
            exact_pinned: HashSet::new(),
            ghosts: HashSet::new(),
            neg_folded: HashSet::new(),
            cur_stmt: {
                LAST_STMTS.with(|s| s.borrow_mut().clear());
                LAST_TRUSTS.with(|s| s.borrow_mut().clear());
        LAST_TRUST_HAZARDS.with(|s| s.borrow_mut().clear());
                0
            },
            mir,
            val: ValMap::new(),
            converted: HashMap::new(),
            vars: Vec::new(),
            consts: HashMap::new(),
            scope_snaps: Vec::new(),
            pending_vmem: Vec::new(),
            pending_smem: Vec::new(),
            pending_lds: Vec::new(),
            break_stack: Vec::new(),
            if_stack: Vec::new(),
            if_snaps: Vec::new(),
            rfl_cache: HashMap::new(),
            vcc_cond: None,
            cur: 0,
            next_label: 1,
            defs,
            use_counts,
            exact_uses: {
                let mut m: HashMap<ValueId, usize> = HashMap::new();
                for st in f.stmts() {
                    for o in amdgpu_dsl::stmt_operands(st) {
                        if let Opnd::Val(v) = o {
                            *m.entry(v).or_insert(0) += 1;
                        }
                    }
                }
                m
            },
            alias_cache: HashMap::new(),
            view_copy: amdgpu_dsl::facts::stale_view_roots(f),
            read_values: f.stmts().iter().flat_map(amdgpu_dsl::facts::stmt_value_uses).collect(),
            dsl_uniform,
            dsl_uniform_vars,
            read_counts: {
                let mut c: HashMap<ValueId, usize> = HashMap::new();
                for s in f.stmts() {
                    for v in amdgpu_dsl::facts::stmt_value_uses(s) {
                        *c.entry(v).or_insert(0) += 1;
                    }
                }
                c
            },
            else_started: HashSet::new(),
            agpr_marks: f.agpr.clone(),
            reg_plan: f.reg_plan.clone(),
            region_stack: Vec::new(),
            unit_stack: Vec::new(),
            next_if_cold: false,
            cold_ifs: Vec::new(),
            cold_depth: 0,
            next_if_place: None,
            place_ifs: Vec::new(),
            place_active: Vec::new(),
            anchor_ids: HashMap::new(),
            place_conds: Vec::new(),
            zero_vars: HashSet::new(),
            undef_vars: Vec::new(),
            uniform: HashSet::new(),
            uvars: HashSet::new(),
            lazy: HashMap::new(),
            lds_hi_entry: HashMap::new(),
            lds_hi_blk: HashMap::new(),
            tdmsel_ok: HashSet::new(),
            tdmsel_skip: HashSet::new(),
            tdmsel_words: HashMap::new(),
            tdmsel_g1_cur: HashMap::new(),
            lanes: crate::lanes::LanePlan::default(),
            lane_tuple: Vec::new(),
            cat_tuple: HashMap::new(),
            super_tuple: Vec::new(),
        }
    }

    fn finish(mut self) -> Result<MFunction, String> {
        if !self.pending_vmem.is_empty() {
            self.push(MInst::new(MOp::SWaitVm).auto());
        }
        if !self.pending_smem.is_empty() || !self.pending_lds.is_empty() {
            self.push(MInst::new(MOp::SWaitLgkm).imm(0).auto());
        }
        self.set_term(Term::Endpgm);
        // AGPR requests: record the canonical vregs now (before the clean-up passes can rename anything)
        for mk in std::mem::take(&mut self.agpr_marks) {
            let r = match mk.target {
                amdgpu_dsl::AgprTarget::Var(v) => self.vars.get(v.0 as usize).copied(),
                amdgpu_dsl::AgprTarget::Val(v) => self.val.get(&v).copied(),
            };
            if let Some(r) = r {
                let c = self.mir.canon(r);
                // an exact pin is never weakened by a later ny request on the same register (e.g. `agpr(load)` coalesced into a `pin_agpr_at` variable)
                let want = mk.pin.unwrap_or(crate::agpr::AGPR_ANY);
                match self.mir.agpr_pin.get(&c) {
                    Some(old) if *old != crate::agpr::AGPR_ANY && want == crate::agpr::AGPR_ANY => {}
                    Some(old) if *old != crate::agpr::AGPR_ANY && want != *old => return Err(format!("conflicting exact AGPR pins a{old} and a{want} on one register")),
                    _ => {
                        self.mir.agpr_pin.insert(c, want);
                    }
                }
            }
        }
        self.resolve_reg_plan();
        Ok(self.mir)
    }

    /// The DSL register plan at vreg level (`MFunction::reg_hints`): every RegRef becomes the canonical vreg of the value / variable.
    fn resolve_reg_plan(&mut self) {
        use amdgpu_dsl::{RegMark, RegRef};
        let plan = std::mem::take(&mut self.reg_plan);
        if plan.is_empty() {
            return;
        }
        let mut vals: Vec<(ValueId, VReg)> = self.val.iter().map(|(v, r)| (*v, *r)).collect();
        vals.sort_unstable();
        for (v, r) in vals {
            let c = self.mir.canon(r);
            self.mir.reg_hints.names.entry(c).or_insert_with(|| format!("%v{v}"));
            self.mir.reg_hints.by_name.insert(format!("%v{v}"), c);
        }
        for (i, r) in self.vars.iter().enumerate() {
            let c = self.mir.canon(*r);
            self.mir.reg_hints.names.insert(c, format!("%r{i}"));
            self.mir.reg_hints.by_name.insert(format!("%r{i}"), c);
        }
        let res = |s: &Self, r: &RegRef| -> Option<VReg> {
            match r {
                RegRef::Val(v) => s.val.get(v).map(|x| s.mir.canon(*x)),
                RegRef::Var(v) => s.vars.get(v.0 as usize).map(|x| s.mir.canon(*x)),
            }
        };
        let raw = |s: &Self, r: &RegRef| -> Option<VReg> {
            match r {
                RegRef::Val(v) => s.val.get(v).copied(),
                RegRef::Var(v) => s.vars.get(v.0 as usize).copied(),
            }
        };
        let mut unresolved = Vec::new();
        let group = |s: &Self, rs: &[RegRef], unresolved: &mut Vec<String>| -> Vec<VReg> {
            rs.iter()
                .filter_map(|r| {
                    let x = res(s, r);
                    if x.is_none() {
                        unresolved.push(format!("{r:?}"));
                    }
                    x
                })
                .collect()
        };
        for mk in &plan {
            match mk {
                RegMark::PinV { r, base } => match if self.exact { raw(self, r) } else { res(self, r) } {
                    Some(x) => self.mir.reg_hints.pins_v.push((x, *base)),
                    None => unresolved.push(format!("{r:?}")),
                },
                // exact mode resolves views itself (a pin of a view at offset k pins its tuple at base - k): keep the view's own register
                RegMark::PinS { r, base } => match raw(self, r) {
                    Some(x) => self.mir.reg_hints.pins_s.push((x, *base)),
                    None => unresolved.push(format!("{r:?}")),
                },
                RegMark::Share(rs) => {
                    let g = group(self, rs, &mut unresolved);
                    self.mir.reg_hints.share.push(g);
                }
                RegMark::Separate(rs) => {
                    let g = group(self, rs, &mut unresolved);
                    self.mir.reg_hints.separate.push(g);
                }
                RegMark::Cap { region, vgprs, agprs } => self.mir.reg_hints.caps.push((region.clone(), *vgprs, *agprs)),
                RegMark::Window { r, group } => match res(self, r) {
                    Some(x) => self.mir.reg_hints.windows.push((x, *group)),
                    None => unresolved.push(format!("{r:?}")),
                },
                RegMark::Ring { name, bufs } => {
                    let g = group(self, bufs, &mut unresolved);
                    self.mir.reg_hints.rings.push((name.clone(), g));
                }
            }
        }
        self.mir.reg_hints.unresolved = unresolved;
    }

    /// Is the operand a provably all-zero fragment (`frag_zero`)? An MFMA value form with such a C uses the inline-0 src2 encoding.
    fn is_zero_frag(&self, o: &Opnd) -> bool {
        matches!(o, Opnd::Val(v) if matches!(self.defs.get(v), Some(Op::FragZero { .. })))
    }

    fn fresh_label(&mut self) -> u32 {
        let l = self.next_label;
        self.next_label += 1;
        l
    }

    fn new_vreg(&mut self, c: RClass) -> VReg {
        let r = self.mir.vregs.len() as VReg;
        self.mir.vregs.push(c);
        r
    }

    /// Rewrite the instruction of the current block that defines `r` to write `cls` at dword `off` of `tuple` instead, when that is safe: `r`
    /// is a plain (non-alias) vreg of class `cls`, defined exactly once in the block by an instruction that fully writes it (not a tied partial
    /// write) and read by no instruction so far. In-flight bookkeeping (pending loads) follows the new register.
    /// Does `r` belong to exactly one value, with no cache, view, lazy form or variable sharing it (so it may be overwritten in place)?
    fn vreg_exclusive(&self, r: VReg) -> bool {
        !(self.val.rc_of(r) != 1
            || self.converted.values().any(|x| *x == r)
            || self.consts.values().any(|x| *x == r)
            || self.rfl_cache.values().any(|x| *x == r)
            || self.rfl_cache.keys().any(|x| *x == r)
            || self.alias_cache.keys().any(|k| k.0 == r)
            || self.lazy.values().any(|x| x.0 == r)
            || self.vars.contains(&r)
            || self.scope_snaps.iter().any(|(c, v)| c.values().any(|x| *x == r) || v.values().any(|x| *x == r)))
    }

    fn retarget_def(&mut self, r: VReg, tuple: VReg, off: u8, cls: RClass) -> bool {
        // exact mode: a value keeps the instruction and the registers the author gave it (pinned copies vanish instead) - unless the
        // register assignment is released
        if self.exact && !crate::exact::release::released(crate::exact::release::REGS) {
            return false;
        }
        if self.mir.alias.contains_key(&r) || self.mir.vreg_class(r) != cls || cls.dwords() == 0 {
            return false;
        }
        // the vreg must belong to exactly one value (bitcasts / views share vregs; constants and conversions are cached)
        if !self.vreg_exclusive(r) {
            return false;
        }
        let insts = &self.mir.blocks[self.cur].insts;
        let mut def_at = None;
        for (k, inst) in insts.iter().enumerate() {
            let reads = inst.uses().into_iter().any(|u| self.mir.canon(u) == r);
            if reads {
                return false;
            }
            if inst.dst == Some(r) {
                if def_at.is_some() {
                    return false;
                }
                def_at = Some(k);
            }
        }
        let Some(k) = def_at else { return false };
        let op = self.mir.blocks[self.cur].insts[k].op;
        if matches!(crate::op_attrs::attrs(op).regfx, crate::op_attrs::RegFx::PartialWrite) {
            return false;
        }
        let slot = self.sub_alias(tuple, off, cls);
        self.mir.blocks[self.cur].insts[k].dst = Some(slot);
        let cr = self.mir.canon(r);
        let ct = self.mir.canon(slot);
        for p in self.pending_lds.iter_mut().chain(self.pending_vmem.iter_mut()) {
            if *p == cr {
                *p = ct;
            }
        }
        true
    }

    fn push(&mut self, mut inst: MInst) {
        if matches!(
            inst.op,
            MOp::SExecFromMask | MOp::SExecSelect | MOp::SSaveExec | MOp::SExecAll | MOp::SExecSet | MOp::SRestoreExec
        ) {
            self.lds_hi_blk.clear();
            // Explicit EXEC mutations invalidate live AND `scope_snaps`-saved VGPR materializations (`converted`, `consts`, `rfl_cache`)
            // on ALL targets (both gfx950 and gfx1250) so a VGPR materialized under a narrow mask (e.g. EXEC=1) is never reused after EXEC=-1.
            self.unit_boundary();
        }
        inst.region = self.region_stack.last().copied().unwrap_or(0);
        inst.unit = self.unit_stack.last().map_or(0, |u| u + 1);
        if inst.origin == u32::MAX {
            inst.origin = self.cur_origin;
        }
        if inst.stmt == 0 {
            inst.stmt = self.cur_stmt;
        }
        if let Some(w) = self.author_words.pop_front() {
            inst.words = Some(w);
        }
        let at = crate::op_attrs::attrs(inst.op);
        if at.vcc_write || at.defines_vcc || inst.op == MOp::VPtrAdd {
            self.vcc_cond = None;
        }
        self.mir.blocks[self.cur].insts.push(inst);
    }

    /// A lowering token in effect here: on for the whole kernel (`tok`), or scoped to a weave / stage region (`tok@NAME`: inside the region
    /// NAME or any region nested in it).
    fn opt_here(&self, tok: &str) -> bool {
        if opt_on(tok) {
            return true;
        }
        let regs = &self.mir.reg_hints.regions;
        self.region_stack.iter().any(|&id| regs.get(id as usize - 1).map_or(false, |(name, _)| opt_on(&format!("{tok}@{name}"))))
    }

    fn set_term(&mut self, t: Term) {
        self.mir.blocks[self.cur].term = t;
    }

    /// Forgets every lowering cache whose entries were materialised by earlier code (`unitlocal`).
    fn unit_boundary(&mut self) {
        self.consts.clear();
        self.converted.clear();
        self.rfl_cache.clear();
        for (c, v) in self.scope_snaps.iter_mut() {
            c.clear();
            v.clear();
        }
    }

    /// Registers of loop / scope variables (BeginLoop, E5 DeclareVars) and their initialisation.
    fn alloc_vars(&mut self, f: &Function, vars: &[amdgpu_dsl::VarId], init: &[Opnd]) -> Result<(), String> {
        for (i, var) in vars.iter().enumerate() {
            let ty = f.var_ty(*var).ok_or("loop var has no type")?;
            let class = match ty {
                // (r1) pointers / buffer descriptors carried by a loop or scope variable: SGPR pair / quad, wave-uniform
                DType::Ptr if self.uvars.contains(var) => RClass::S2,
                DType::Rsrc if self.uvars.contains(var) => RClass::S4,
                DType::Ptr | DType::Rsrc => return Err(format!("var{}: pointer / descriptor variables must be wave-uniform", var.0)),
                DType::Frag2 => RClass::V2,
                DType::Frag4 => RClass::V4,
                DType::Frag8 => RClass::V8,
                DType::Frag16 => RClass::V16,
                _ if self.uvars.contains(var) => RClass::S1,
                _ => RClass::V1,
            };
            let r = match self.lanes.lane.get(var).copied() {
                Some((g, k)) if class == RClass::V1 => {
                    let tup = self.lane_group_reg(g);
                    self.sub_alias(tup, k, RClass::V1)
                }
                _ => self.new_vreg(class),
            };
            if self.vars.len() <= var.0 as usize {
                self.vars.resize(var.0 as usize + 1, u32::MAX);
            }
            self.vars[var.0 as usize] = r;
            // an `Undef` initial value: the variable's registers are written before they are read (no instruction)
            if matches!(init[i], Opnd::Val(v) if matches!(self.defs.get(&v), Some(Op::Undef { .. }))) {
                if !self.exact {
                    self.undef_vars.push(r);
                }
                // ... except an exact kernel's variable the author placed on a LAUNCH register (the preloaded kernarg words, the workgroup
                // ids, v0 = the work-item ids): its initial value IS that register's launch content. With the register assignment released
                // the variable moves, so it starts as a copy of the launch register.
                if self.exact && crate::exact::release::released(crate::exact::release::REGS) {
                    let pin = self.reg_plan.iter().find_map(|mk| match mk {
                        amdgpu_dsl::RegMark::PinS { r: amdgpu_dsl::RegRef::Var(x), base } if x == var => Some((true, *base)),
                        amdgpu_dsl::RegMark::PinV { r: amdgpu_dsl::RegRef::Var(x), base } if x == var => Some((false, *base)),
                        _ => None,
                    });
                    match pin {
                        Some((true, base)) if base < 25 && class.is_scalar() => {
                            for k in 0..class.dwords() as u8 {
                                let d = if class.dwords() == 1 { r } else { self.sub_alias(r, k, RClass::S1) };
                                self.push(MInst::new(MOp::SReadPhys).def(d).imm(base as i64 + k as i64));
                            }
                        }
                        Some((false, 0)) if class == RClass::V1 => {
                            self.push(MInst::new(MOp::VReadPhys).def(r).imm(0));
                        }
                        _ => {}
                    }
                }
                continue;
            }
            if class == RClass::S1 {
                let s = self.s_operand(init[i])?;
                if let Src::Reg(x) = s {
                    self.touch(&[Src::Reg(x)]);
                }
                self.push(MInst::new(MOp::SMovB32).def(r).src(s));
                continue;
            }
            if matches!(class, RClass::S2 | RClass::S4) {
                let src = self.s_tuple(init[i], class)?;
                self.copy_sreg(r, src);
                continue;
            }
            if class == RClass::V16 && opt_on("zeroinit") && matches!(init[i], Opnd::Val(v) if matches!(self.defs.get(&v), Some(Op::FragZero { ty: DType::Frag16 }))) {
                let zero = self.const_vreg(0);
                for k in 0..16 {
                    self.push(MInst::new(MOp::VWriteSub).def(r).srcreg(zero).imm(k as i64));
                }
                continue;
            }
            // loop-entry in-place load: init = load_lds(..) (single use) writes the variable's own registers instead of a second fragment + copy
            if matches!(class, RClass::V4 | RClass::V8) {
                if let Opnd::Val(v) = init[i] {
                    if self.use_counts.get(&v).copied() == Some(1) && self.try_coalesce_lds_reload(v, r) {
                        continue;
                    }
                }
            }
            let src = match class {
                RClass::V1 => self.as_v1(init[i])?,
                RClass::V2 => self.as_v2(init[i])?,
                RClass::V4 => self.as_v4(init[i])?,
                RClass::V8 => self.as_v8(init[i])?,
                RClass::V16 => self.as_v16(init[i])?,
                _ => return Err("unsupported loop variable class".to_string()),
            };
            self.touch(&[Src::Reg(src)]);
            // zero-copy loop entry: an initial value used only here, in its own registers of the variable's class (not a cached constant,
            // a conversion or a view of another tuple), becomes the variable's registers (no copy). `loopreuse`, opt-in: -4386 copies over 39
            // kernels, same-run perf neutral (perf_ab --quick all families, 9 reps fmha / gemm: 0.999..1.006)
            if let Opnd::Val(v) = init[i] {
                let own = self.val.get(&v) == Some(&src)
                    && self.vreg_exclusive(src)
                    && !self.mir.alias.values().any(|(t, _)| *t == src)
                    && self.mir.canon(src) == src
                    && self.mir.vreg_class(src) == class
                    && !vars[..i].iter().any(|w| self.vars.get(w.0 as usize) == Some(&src))
                    && !matches!(self.defs.get(&v), Some(Op::ConstI32(_) | Op::ConstF32(_) | Op::FragZero { .. }));
                if own && self.use_counts.get(&v).copied() == Some(1) && opt_on("loopreuse") {
                    self.vars[var.0 as usize] = src;
                    continue;
                }
            }
            self.copy_reg(r, src)?;
        }
        Ok(())
    }

    fn start_block(&mut self, label: u32) {
        self.rfl_cache.clear();
        self.vcc_cond = None;
        let mut b = Block::new(label);
        b.cold = self.cold_depth > 0;
        b.place = self.place_active.last().copied();
        self.mir.blocks.push(b);
        self.cur = self.mir.blocks.len() - 1;
    }

    /// Drain every outstanding load before control flow diverges or joins: the pending
    /// set is a linear-lowering notion, so a wait emitted on one path must not be assumed
    /// by the code on another.
    fn flush_pending(&mut self) {
        if !self.pending_vmem.is_empty() {
            self.push(MInst::new(MOp::SWaitVm).auto());
            self.pending_vmem.clear();
        }
        if !self.pending_smem.is_empty() || !self.pending_lds.is_empty() {
            self.push(MInst::new(MOp::SWaitLgkm).imm(0).auto());
            self.pending_smem.clear();
            self.pending_lds.clear();
        }
    }
    /// Wait for any pending load feeding `srcs`, then clear the pending set.
    fn touch(&mut self, srcs: &[Src]) {
        // Global loads complete in issue order, so waiting for the newest load that feeds `srcs`
        // only needs `vmcnt(n)` where n is the number of loads issued after it: loads issued later
        // (a prefetch, for instance) stay in flight.
        let mut vm_newest: Option<usize> = None;
        let mut need_lgkm = false;
        let mut lds_newest: Option<usize> = None;
        for s in srcs {
            if let Src::Reg(r) = s {
                let r = &self.mir.canon(*r);
                if let Some(pos) = self.pending_vmem.iter().rposition(|x| x == r) {
                    vm_newest = Some(vm_newest.map_or(pos, |p| p.max(pos)));
                }
                if self.pending_smem.contains(r) || self.pending_lds.contains(r) {
                    need_lgkm = true;
                }
                if let Some(pos) = self.pending_lds.iter().rposition(|x| x == r) {
                    lds_newest = Some(lds_newest.map_or(pos, |p| p.max(pos)));
                }
            }
        }
        // `lgkmn` (opt-in, the GEMM kernels): LDS reads return in issue order: with no scalar load in flight, `lgkmcnt(n)` (n = LDS read INSTRUCTIONS issued after the newest one
        // feeding `srcs`; `pending_lds` holds one entry per instruction) keeps later reads (prefetches) in flight. Untracked LDS writes only make
        // the count conservative (issued earlier: they complete first; issued later: they are not counted in n). The 4-bit counter caps n at 15.
        if need_lgkm && self.pending_smem.is_empty() && opt_on("lgkmn") {
            if let Some(pos) = lds_newest {
                let after = self.pending_lds.len() - 1 - pos;
                if after <= 15 {
                    self.push(MInst::new(MOp::SWaitLgkm).imm(after as i64).auto());
                    self.pending_lds.drain(..=pos);
                    need_lgkm = false;
                }
            }
        }
        if let Some(pos) = vm_newest {
            let after = self.pending_vmem.len() - 1 - pos;
            self.push(MInst::new(MOp::SWaitVm).imm(after.min(63) as i64).auto());
            if after > 63 {
                // beyond the counter range: fall back to draining everything
                self.mir.blocks[self.cur].insts.last_mut().unwrap().imm = 0;
                self.pending_vmem.clear();
            } else {
                self.pending_vmem.drain(..=pos);
            }
        }
        if need_lgkm {
            self.push(MInst::new(MOp::SWaitLgkm).imm(0).auto());
            self.pending_smem.clear();
            self.pending_lds.clear();
        }
    }

    /// The tuple register of lane group `g` (created on first use; a fused group is a view of its super tuple).
    fn lane_group_reg(&mut self, g: usize) -> VReg {
        if self.lane_tuple[g] == u32::MAX {
            if let Some(&(sid, off)) = self.lanes.fused.get(&g) {
                if self.super_tuple.len() <= sid {
                    self.super_tuple.resize(sid + 1, u32::MAX);
                }
                if self.super_tuple[sid] == u32::MAX {
                    let cls = if self.lanes.supers[sid] == 16 { RClass::V16 } else { RClass::V8 };
                    self.super_tuple[sid] = self.new_vreg(cls);
                }
                let cls = Self::lane_class(self.lanes.groups[g].len() as u8);
                let v = self.alias_vreg(self.super_tuple[sid], off, cls);
                self.lane_tuple[g] = v;
                return v;
            }
            let cls = match self.lanes.groups[g].len() {
                2 => RClass::V2,
                4 => RClass::V4,
                8 => RClass::V8,
                _ => RClass::V16,
            };
            self.lane_tuple[g] = self.new_vreg(cls);
        }
        self.lane_tuple[g]
    }

    fn lane_class(w: u8) -> RClass {
        match w {
            1 => RClass::V1,
            2 => RClass::V2,
            4 => RClass::V4,
            8 => RClass::V8,
            _ => RClass::V16,
        }
    }

    /// A sub-register view of `tuple` at dword `off` (no instruction, no register of its own).
    fn alias_vreg(&mut self, tuple: VReg, off: u8, class: RClass) -> VReg {
        let tuple = self.mir.canon(tuple);
        if let Some(a) = self.alias_cache.get(&(tuple, off, class)) {
            return *a;
        }
        let a = self.new_vreg(class);
        self.mir.alias.insert(a, (tuple, off));
        self.alias_cache.insert((tuple, off, class), a);
        a
    }

    /// Alias of dwords `off..` of `r` (which may itself be an alias) with class `class`.
    fn sub_alias(&mut self, r: VReg, off: u8, class: RClass) -> VReg {
        let (base, o) = self.mir.alias.get(&r).copied().unwrap_or((r, 0));
        self.alias_vreg(base, o + off, class)
    }

    /// Rewrite the `ds_read_b128`s that produced `v` (`LoadLdsB128` / `LoadLdsB128x2`, current block) to write the register of loop variable
    /// `dst` directly. Legal only when no instruction after the first of those reads issues a read of `dst` (the old value) or writes it.
    fn try_coalesce_lds_reload(&mut self, v: ValueId, dst: VReg) -> bool {
        if self.exact {
            return false;
        }
        let want = match self.defs.get(&v) {
            Some(Op::LoadLdsB128 { .. }) => (RClass::V4, 1usize),
            Some(Op::LoadLdsB128x2 { .. }) => (RClass::V8, 2usize),
            // global / buffer loads, and in-place concatenations of loads (`frag_cat` / `cat_frag4`: the loads already write the halves)
            Some(Op::FragCat { .. }) | Some(Op::LoadGlobalB128 { .. }) | Some(Op::BufferLoadN { .. }) | Some(Op::LoadGlobalN { .. }) => {
                return self.try_coalesce_load_reload(v, dst);
            }
            // (`phicoalesce`: a single scalar-width LDS read, e.g. a scale dword)
            Some(Op::LoadLdsB32 { .. }) | Some(Op::LoadLdsB64 { .. }) | Some(Op::LoadLdsN { .. }) if phi_coalesce() => {
                return self.try_coalesce_load_reload(v, dst);
            }
            _ => return false,
        };
        let Some(&d) = self.val.get(&v) else { return false };
        if self.mir.vreg_class(d) != want.0 || self.mir.vreg_class(dst) != want.0 || self.mir.alias.contains_key(&d) || self.mir.alias.contains_key(&dst) {
            return false;
        }
        let insts = &self.mir.blocks[self.cur].insts;
        let prod: Vec<usize> = insts.iter().enumerate().filter(|(_, i)| i.op == MOp::LdsReadB128 && i.dst.map_or(false, |x| self.mir.canon(x) == d)).map(|(k, _)| k).collect();
        if prod.len() != want.1 {
            return false;
        }
        let first = prod[0];
        for (k, i) in insts.iter().enumerate().skip(first) {
            if prod.contains(&k) {
                continue;
            }
            if i.uses().iter().any(|u| self.mir.canon(*u) == dst) || i.dst.map_or(false, |x| self.mir.canon(x) == dst) {
                return false;
            }
        }
        // new destinations (the variable's tuple or its halves)
        let mut news: Vec<(usize, VReg)> = Vec::new();
        for &k in &prod {
            let old = self.mir.blocks[self.cur].insts[k].dst.unwrap();
            let off = self.mir.alias.get(&old).map(|a| a.1).unwrap_or(0);
            let nd = if want.0 == RClass::V4 { dst } else { self.alias_vreg(dst, off, RClass::V4) };
            news.push((k, nd));
        }
        for (k, nd) in news {
            self.mir.blocks[self.cur].insts[k].dst = Some(nd);
        }
        for e in self.pending_lds.iter_mut() {
            if *e == d {
                *e = dst;
            }
        }
        self.val.insert(v, dst);
        true
    }
    /// `set_var(var, v)` where every dword of `v`'s register is written in this block by LOAD instructions (a global / buffer load, or a
    /// `frag_cat` whose parts were loads retargeted into it): those loads write the variable's register (its aliases at the same offsets)
    /// directly - no copy, and no wait at the definition (the use-based wait accounting follows the new register, also across the loop
    /// back-edge). Legal only when nothing reads or writes the variable after the first of those loads.
    fn coalesce_why(&self, v: ValueId, why: &str) {
        if crate::env_flags::get(|f| f.coalesce_debug, || std::env::var("AMDC_COALESCE_DEBUG").map_or(false, |v| !v.is_empty())) {
            eprintln!("in-place reload of v{v} refused (check {why})");
        }
    }

    fn try_coalesce_load_reload(&mut self, v: ValueId, dst: VReg) -> bool {
        let Some(&d) = self.val.get(&v) else { return false };
        let cls = self.mir.vreg_class(d);
        if cls != self.mir.vreg_class(dst) || self.mir.alias.contains_key(&d) || self.mir.alias.contains_key(&dst) {
            { self.coalesce_why(v, "1"); return false; }
        }
        if self.val.rc_of(d) != 1 {
            { self.coalesce_why(v, "2"); return false; }
        }
        let insts = &self.mir.blocks[self.cur].insts;
        let prod: Vec<usize> = insts
            .iter()
            .enumerate()
            .filter(|(_, i)| i.dst.map_or(false, |x| self.mir.canon(x) == d))
            .map(|(k, _)| k)
            .collect();
        if prod.is_empty() {
            { self.coalesce_why(v, "3"); return false; }
        }
        let mut covered = 0u32;
        for &k in &prod {
            let i = &insts[k];
            let a = crate::op_attrs::attrs(i.op);
            // loads only (a memory read with a full register write)
            if !a.mem.map_or(false, |m| !m.write) || matches!(a.regfx, crate::op_attrs::RegFx::PartialWrite) {
                { self.coalesce_why(v, "4"); return false; }
            }
            covered += self.mir.vreg_class(i.dst.unwrap()).dwords() as u32;
        }
        if covered != cls.dwords() as u32 {
            { self.coalesce_why(v, "5"); return false; }
        }
        let first = prod[0];
        for (k, i) in insts.iter().enumerate().skip(first) {
            if prod.contains(&k) {
                continue;
            }
            if i.uses().iter().any(|u| self.mir.canon(*u) == dst || self.mir.canon(*u) == d) || i.dst.map_or(false, |x| self.mir.canon(x) == dst) {
                { self.coalesce_why(v, "6"); return false; }
            }
        }
        let mut news: Vec<(usize, VReg)> = Vec::new();
        for &k in &prod {
            let old = self.mir.blocks[self.cur].insts[k].dst.unwrap();
            let off = self.mir.alias.get(&old).map(|a| a.1).unwrap_or(0);
            let c = self.mir.vreg_class(old);
            let nd = if off == 0 && c == cls { dst } else { self.alias_vreg(dst, off, c) };
            news.push((k, nd));
        }
        for (k, nd) in news {
            self.mir.blocks[self.cur].insts[k].dst = Some(nd);
        }
        for e in self.pending_lds.iter_mut().chain(self.pending_vmem.iter_mut()) {
            if *e == d {
                *e = dst;
            }
        }
        self.val.insert(v, dst);
        true
    }

    /// Make the instruction that produced value `v` write `new_dst` directly (instead of a fresh
    /// register that would then be moved into a fragment). Only for single-use results of plain
    /// ALU ops defined earlier in the current block.
    /// gfx1250: retarget the matrix op producing `v` (in the current block, its only result use is this assignment) to write the variable
    /// `var` directly. Legal when the op's result register is a plain tuple of the variable's class and no instruction after the op in this
    /// block reads or writes the variable or its views (the op itself may read it: that is the accumulation D = C).
    fn wmma_in_place(&mut self, v: ValueId, var: VReg) -> bool {
        let Some(&r) = self.val.get(&v) else { return false };
        if self.mir.vreg_class(r) != self.mir.vreg_class(var) || self.mir.alias.contains_key(&r) || self.mir.alias.values().any(|(t, _)| *t == r) {
            return false;
        }
        let cur = self.cur;
        let insts = &self.mir.blocks[cur].insts;
        let Some(pi) = insts.iter().rposition(|i| i.dst == Some(r)) else { return false };
        if crate::op_attrs::attrs(insts[pi].op).cost.pipe != crate::sched::model::Pipe::Mfma {
            return false;
        }
        // r defined once (here), read nowhere else in the function
        let elsewhere = self.mir.blocks.iter().enumerate().any(|(bi, b)| b.insts.iter().enumerate().any(|(ii, i)| (bi, ii) != (cur, pi) && (i.dst == Some(r) || i.srcs.iter().any(|s| matches!(s, Src::Reg(q) if *q == r)))));
        if elsewhere {
            return false;
        }
        let touches_var = |i: &MInst, m: &MFunction| -> bool {
            let hit = |q: VReg| q == var || m.alias.get(&q).map_or(false, |(t, _)| *t == var);
            i.dst.map_or(false, hit) || i.srcs.iter().any(|s| matches!(s, Src::Reg(q) if hit(*q)))
        };
        if insts[pi + 1..].iter().any(|i| touches_var(i, &self.mir)) {
            return false;
        }
        self.mir.blocks[cur].insts[pi].dst = Some(var);
        self.val.insert(v, var);
        self.touch(&[Src::Reg(var)]);
        true
    }

    fn retarget_producer(&mut self, v: ValueId, new_dst: VReg) -> bool {
        self.retarget_producer_inner(v, new_dst)
    }

    fn retarget_producer_inner(&mut self, v: ValueId, new_dst: VReg) -> bool {
        let mut cur = v;
        loop {
            if self.use_counts.get(&cur).copied() != Some(1) {
                return false;
            }
            match self.defs.get(&cur) {
                Some(Op::BitcastF32(Opnd::Val(i))) | Some(Op::BitcastI32(Opnd::Val(i))) => cur = *i,
                Some(Op::MulF32(..))
                | Some(Op::AddF32(..))
                | Some(Op::SubF32(..))
                | Some(Op::AddI32(..))
                | Some(Op::ShlI32(..))
                | Some(Op::XorI32(..))
                | Some(Op::MulI32(..)) => break,
                // wider producer set (`retarget2`): single-use results of any plain ALU / conversion op
                Some(Op::MaxF32(..))
                | Some(Op::Max3F32(..))
                | Some(Op::FmaF32(..))
                | Some(Op::ExpF32(..))
                | Some(Op::Exp2F32(..))
                | Some(Op::Log2F32(..))
                | Some(Op::RcpF32(..))
                | Some(Op::CvtF16ToF32(..))
                | Some(Op::CvtF32ToF16(..))
                | Some(Op::CvtPkFp8x4F32(..))
                | Some(Op::CvtPkBf16F32(..))
                | Some(Op::CvtPknormU16(..))
                | Some(Op::CvtP8x4FromU16(..))
                | Some(Op::CvtPknormP8x4(..))
                | Some(Op::CvtPknormPair(..))
                | Some(Op::PermB32(..))
                | Some(Op::LshrI32(..))
                | Some(Op::AndI32(..))
                | Some(Op::MinI32(..))
                | Some(Op::PkSubU16(..))
                | Some(Op::Select { .. })
                    if opt_on("retarget2") =>
                {
                    break
                }
                _ => return false,
            }
        }
        let r = match self.val.get(&cur) {
            Some(r) => *r,
            None => return false,
        };
        if self.mir.vreg_class(r) != RClass::V1 || self.mir.alias.contains_key(&r) {
            return false;
        }
        let insts = &mut self.mir.blocks[self.cur].insts;
        // every instruction of the producing chain (a partial-write form such as the cvt_pk high half reads and writes the
        // same register): collect first, then rewrite, so a failed attempt changes nothing
        let mut chain: Vec<usize> = Vec::new();
        let mut complete = false;
        for (k, inst) in insts.iter().enumerate().rev() {
            let writes = inst.dst == Some(r);
            let reads = inst.uses().contains(&r);
            if writes {
                chain.push(k);
                if reads {
                    continue;
                }
                complete = true;
                break;
            }
            if reads {
                return false;
            }
        }
        if !complete {
            return false;
        }
        for k in chain {
            let inst = &mut insts[k];
            inst.dst = Some(new_dst);
            for s in inst.srcs.iter_mut() {
                if let Src::Reg(x) = s {
                    if *x == r {
                        *x = new_dst;
                    }
                }
            }
        }
        self.val.insert(cur, new_dst);
        true
    }

    /// Lower a safe-asm block (`amdgpu-safeasm`) into ordinary MIR: ports bind to DSL values, constants join the region's constant cache,
    /// everything else becomes fresh virtual registers; the instructions then go through the normal scheduling / allocation / hazard pipeline.
    fn lower_asm(&mut self, dst: Option<ValueId>, block: &amdgpu_safeasm::AsmBlock, inputs: &[Opnd], inouts: &[VReg]) -> Result<(), String> {
        use amdgpu_safeasm::{AClass, ASrc};
        let rc = |c: AClass| match c {
            AClass::V1 => RClass::V1,
            AClass::V2 => RClass::V2,
            AClass::V4 => RClass::V4,
            AClass::V8 => RClass::V8,
            AClass::V16 => RClass::V16,
            AClass::S1 => RClass::S1,
            AClass::S2 => RClass::S2,
        };
        // belt and braces: the block was verified when it was built, a lowered block is re-verified (it may come from another build)
        block.verify().map_err(|e| format!("asm block `{}` fails the hazard verifier: {}", block.name(), e.join("; ")))?;
        let n_bound = block.inputs().iter().filter(|p| !p.mutable).count();
        let n_mut = block.inputs().iter().filter(|p| p.mutable).count();
        if inputs.len() != n_bound || n_mut != inouts.len() {
            return Err(format!("asm block `{}`: {} inputs bound for {} read-only ports; {} in/out variables bound for {} in/out ports", block.name(), inputs.len(), n_bound, inouts.len(), n_mut));
        }
        let mut inout_iter = inouts.iter();
        let mut map: Vec<Option<VReg>> = vec![None; block.regs().len()];
        let n_before_inputs = self.mir.blocks[self.cur].insts.len();
        let mut bound = inputs.iter();
        for p in block.inputs().iter() {
            if p.mutable {
                map[p.reg as usize] = inout_iter.next().copied();
                continue;
            }
            let o = bound.next().expect("input count checked");
            let r = match p.class {
                AClass::V1 => self.as_v1(*o)?,
                AClass::V2 => self.as_v2(*o)?,
                AClass::V4 => self.as_v4(*o)?,
                AClass::V8 => self.as_v8(*o)?,
                AClass::V16 => self.as_v16(*o)?,
                other => return Err(format!("asm block: input port class {other:?} is not supported")),
            };
            self.touch(&[Src::Reg(r)]);
            map[p.reg as usize] = Some(r);
        }
        if block.is_pinned() {
            // the waits for loads the block's inputs depend on must stay at the START of the pinned run: make them explicit so the wait pass keeps them
            // there instead of re-deriving them in front of the first (possibly mid-run) use
            for i in &mut self.mir.blocks[self.cur].insts[n_before_inputs..] {
                if matches!(i.op, MOp::SWaitVm | MOp::SWaitLgkm) {
                    i.auto = false;
                }
            }
        }
        // constants: a one-dword register written once by `v_mov_b32 imm` is the region's cached constant register
        let mut ndefs = vec![0u32; block.regs().len()];
        for i in block.insts() {
            if let Some(d) = i.dst {
                ndefs[d as usize] += 1;
            }
        }
        let aliased: std::collections::HashSet<u32> = block.alias().iter().map(|a| a.0).collect();
        let mut skip = vec![false; block.insts().len()];
        let is_port = |r: u32| block.inputs().iter().chain(block.outputs().iter()).any(|p| p.reg == r);
        let mut const_of: Vec<Option<(usize, i64)>> = vec![None; block.regs().len()];
        for (k, i) in block.insts().iter().enumerate() {
            if let ("VMovB32", Some(d), true) = (i.op, i.dst, i.srcs.is_empty()) {
                let d = d as usize;
                if ndefs[d] == 1 && block.regs()[d] == AClass::V1 && map[d].is_none() && !aliased.contains(&(d as u32)) && !is_port(d as u32) {
                    const_of[d] = Some((k, i.imm));
                    skip[k] = true;
                }
            }
        }
        // the constant cache removes those moves: the wait-state distances inside the block must still hold without them. If the
        // verifier (which counts every instruction) would reject the stream with the moves removed, keep the moves instead.
        if skip.iter().any(|s| *s) {
            let kept: Vec<amdgpu_safeasm::AInst> = block.insts().iter().enumerate().filter(|(k, _)| !skip[*k]).map(|(_, i)| i.clone()).collect();
            if amdgpu_safeasm::verify_insts(block, kept).is_err() {
                skip.iter_mut().for_each(|s| *s = false);
                const_of.iter_mut().for_each(|c| *c = None);
            }
        }
        for (d, c) in const_of.iter().enumerate() {
            if let Some((_, k)) = c {
                map[d] = Some(self.const_vreg(*k));
            }
        }
        for (i, c) in block.regs().iter().enumerate() {
            if map[i].is_none() && !aliased.contains(&(i as u32)) {
                map[i] = Some(self.new_vreg(rc(*c)));
            }
        }
        for (a, base, off) in block.alias() {
            let b = map[*base as usize].ok_or("asm block: alias of an unmapped register")?;
            map[*a as usize] = Some(self.sub_alias(b, *off, rc(block.regs()[*a as usize])));
        }
        let m = |r: u32| map[r as usize].expect("unmapped asm register");
        let mut n_pushed = 0usize;
        for (k, i) in block.insts().iter().enumerate() {
            if skip[k] {
                continue;
            }
            let op = mop_by_name(i.op).ok_or_else(|| format!("asm block: unknown op `{}`", i.op))?;
            let mut mi = MInst::new(op);
            if let Some(d) = i.dst {
                mi = mi.def(m(d));
            }
            for s in &i.srcs {
                mi = match s {
                    ASrc::Reg(r) => mi.srcreg(m(*r)),
                    ASrc::Imm(v) => mi.src(Src::Imm(*v)),
                };
            }
            let mut mi = mi.imm(i.imm);
            mi.pin = block.is_pinned();
            self.push(mi);
            n_pushed += 1;
        }
        let out = block.outputs().first().ok_or("asm block has no output port")?;
        if let Some(dst) = dst {
            self.val.insert(dst, m(out.reg));
        }
        // F8: the lowered MIR must not write a register the kernel handed in (in/out ports excepted)
        let inputs_c: Vec<VReg> = block.inputs().iter().filter(|p| !p.mutable).map(|p| self.mir.canon(m(p.reg))).collect();
        let start = self.mir.blocks[self.cur].insts.len() - n_pushed;
        for i in &self.mir.blocks[self.cur].insts[start..] {
            if let Some(d) = i.dst {
                if inputs_c.contains(&self.mir.canon(d)) {
                    return Err(format!("asm block `{}` writes one of its input registers", block.name()));
                }
            }
        }
        Ok(())
    }

    /// Bit pattern of a constant operand (integer or f32), for in-line operands.    /// `base` = `PtrAdd{ scalar kernarg pointer, vector byte offset }`: (scalar pair, 32-bit vector offset) for the SADDR form.
    /// Is `base` a `PtrAdd { SGPR-pair pointer, offset }` (the SADDR form's address)?
    fn saddr_base(&self, base: Opnd) -> bool {
        let Opnd::Val(v) = base else { return false };
        let Some(Op::PtrAdd { base: Opnd::Val(pv), .. }) = self.defs.get(&v) else { return false };
        self.val.get(pv).map_or(false, |r| self.mir.vreg_class(*r) == RClass::S2)
    }
    fn saddr_parts_force(&mut self, base: Opnd) -> Result<Option<(VReg, VReg)>, String> {
        self.saddr_parts_impl(base)
    }
    fn saddr_parts_impl(&mut self, base: Opnd) -> Result<Option<(VReg, VReg)>, String> {
        let Opnd::Val(v) = base else { return Ok(None) };
        let Some(Op::PtrAdd { base: pb, byte_off }) = self.defs.get(&v).cloned() else { return Ok(None) };
        let Opnd::Val(pv) = pb else { return Ok(None) };
        let Some(&sreg) = self.val.get(&pv) else { return Ok(None) };
        if self.mir.vreg_class(sreg) != RClass::S2 {
            return Ok(None);
        }
        let off = self.as_v1(byte_off)?;
        self.touch(&[Src::Reg(sreg), Src::Reg(off)]);
        Ok(Some((sreg, off)))
    }

    /// MUBUF operands: (descriptor S4 register, voffset source, soffset source). `voffset` None = the `off` form (encoded as `Src::Imm(0)`); `soffset` is an
    /// SGPR value (wave-uniform integer, loop variable allowed) or a small constant (0..64, an inline constant of the encoding).
    /// The SGPR pair of a pointer value or pointer variable (None when it is not held in SGPRs).
    fn s2_of(&self, o: Opnd) -> Option<VReg> {
        let r = match o {
            Opnd::Val(v) => *self.val.get(&v)?,
            Opnd::Var(v) => *self.vars.get(v.0 as usize)?,
            _ => return None,
        };
        (self.mir.vreg_class(r) == RClass::S2).then_some(r)
    }

    fn buffer_operands(&mut self, rsrc: Opnd, voff: Option<Opnd>, soff: Opnd) -> Result<(VReg, Src, Src), String> {
        let rr = match rsrc {
            Opnd::Val(v) => *self.val.get(&v).ok_or_else(|| format!("descriptor v{v} not lowered"))?,
            // a descriptor carried in a loop / scope variable (an S4 variable)
            Opnd::Var(v) => *self.vars.get(v.0 as usize).ok_or("descriptor variable not lowered")?,
            _ => return Err("buffer descriptor operand must be a value or a variable".to_string()),
        };
        if self.mir.vreg_class(rr) != RClass::S4 {
            return Err("buffer access: the descriptor operand is not an S4 register".to_string());
        }
        let vs = match voff {
            Some(o) => Src::Reg(self.as_v1(o)?),
            None => Src::Imm(0),
        };
        let ss = match self.const_bits(soff) {
            Some(k) if (0..=64).contains(&k) => Src::Imm(k),
            Some(k) => return Err(format!("buffer soffset constant {k} must be 0..64 (an inline constant); put larger values in an SGPR")),
            None => self.s_operand(soff)?,
        };
        let mut t = vec![Src::Reg(rr), vs];
        t.push(ss);
        self.touch(&t);
        Ok((rr, vs, ss))
    }

    /// The `M0` source of an LDS-DMA load: a wave-uniform SGPR (or constant moved into one), else the first lane of a VGPR.
    fn m0_source(&mut self, lds_addr: Opnd) -> Result<VReg, String> {
        let r = match lds_addr {
            Opnd::Var(v) => self.vars.get(v.0 as usize).copied().filter(|r| self.mir.vreg_class(*r) == RClass::S1),
            o => self.scalar_reg(o),
        };
        match (r, self.const_bits(lds_addr)) {
            (Some(r), _) => {
                self.touch(&[Src::Reg(r)]);
                Ok(r)
            }
            (None, Some(k)) => {
                let t = self.new_vreg(RClass::S1);
                self.push(MInst::new(MOp::SMovB32).def(t).imm(k));
                Ok(t)
            }
            _ => {
                let lv = self.as_v1(lds_addr)?;
                self.touch(&[Src::Reg(lv)]);
                let s = self.new_vreg(RClass::S1);
                self.push(MInst::new(MOp::VReadFirstLane).def(s).srcreg(lv));
                Ok(s)
            }
        }
    }

    /// A scalar source operand: an immediate (SALU takes 32-bit literals) or an SGPR value / scalar loop variable.
    fn s_operand(&mut self, o: Opnd) -> Result<Src, String> {
        if let Some(k) = self.const_bits(o) {
            return Ok(Src::Imm(k));
        }
        let r = match o {
            Opnd::Val(v) => *self.val.get(&v).ok_or_else(|| format!("value v{v} not lowered"))?,
            Opnd::Var(v) => *self.vars.get(v.0 as usize).ok_or("var not lowered")?,
            _ => return Err("scalar operand must be a value, variable or immediate".to_string()),
        };
        if self.mir.vreg_class(r) != RClass::S1 {
            return Err(format!("operand {o:?} is not in an SGPR (uniform analysis disagrees with lowering)"));
        }
        Ok(Src::Reg(r))
    }

    /// `dst = cond ? a : b` in SALU: `cond` is a (possibly negated) signed compare of uniform integers, re-emitted as `s_cmp_lt_i32` right before
    /// `s_cselect_b32` (SCC is not kept live across other SALU work).
    fn scalar_select(&mut self, dst: ValueId, cond: Opnd, a: Opnd, b: Opnd) -> Result<(), String> {
        let mut neg = false;
        let mut c = cond;
        let mut cmp = MOp::SCmpLtI32;
        let (x, y) = loop {
            let Opnd::Val(v) = c else { return Err("scalar select: the condition is not a value".into()) };
            match self.defs.get(&v).cloned() {
                Some(Op::NotI1(n)) => {
                    neg = !neg;
                    c = n;
                }
                Some(Op::CmpLtI32(x, y)) => break (x, y),
                Some(Op::CmpGeI32(x, y)) => {
                    neg = !neg;
                    break (x, y);
                }
                // exact mode: the generic compare in the SALU form the author used
                Some(Op::Cmp { pred, ty, a: x, b: y }) if self.exact => {
                    use amdgpu_dsl::{CmpPred as P, CmpTy as T};
                    cmp = match (pred, ty) {
                        (P::Lt, T::I32) => MOp::SCmpLtI32,
                        (P::Ge, T::I32) => {
                            neg = !neg;
                            MOp::SCmpLtI32
                        }
                        (P::Eq, _) => MOp::SCmpEqU32,
                        (P::Ge, T::U32) => MOp::SCmpGeU32,
                        (P::Le, T::U32) => MOp::SCmpLeU32,
                        other => return Err(format!("scalar select: no SALU compare for {other:?}")),
                    };
                    break (x, y);
                }
                other => return Err(format!("scalar select: condition {other:?} is not a uniform integer compare")),
            }
        };
        let (t, f) = if neg { (b, a) } else { (a, b) };
        // operands first (literals into SGPRs), then the compare immediately followed by the select
        let mut ops = Vec::with_capacity(4);
        for o in [x, y, t, f] {
            ops.push(self.s_operand(o)?);
        }
        for i in [0usize, 2] {
            if let (Src::Imm(k), Src::Imm(k2)) = (ops[i], ops[i + 1]) {
                // exact mode: two inline constants are legal SALU operands (`s_cselect_b32 s, 1, 0`)
                if self.exact && is_inline_const(k) && is_inline_const(k2) {
                    continue;
                }
                let r = self.new_vreg(RClass::S1);
                self.push(MInst::new(MOp::SMovB32).def(r).imm(k));
                ops[i] = Src::Reg(r);
            }
        }
        let regs: Vec<Src> = ops.iter().copied().filter(|s| matches!(s, Src::Reg(_))).collect();
        self.touch(&regs);
        self.push(MInst::new(cmp).src(ops[0]).src(ops[1]));
        let d = self.new_vreg(RClass::S1);
        self.push(MInst::new(MOp::SCselectB32).def(d).src(ops[2]).src(ops[3]));
        self.val.insert(dst, d);
        Ok(())
    }

    /// `dst = cond ? a : b` for a 64-bit pointer (S2) or a 128-bit buffer descriptor (S4) held in SGPRs: `s_cmp_lt_i32` + `s_cselect_b64` (x2 for the
    /// descriptor) - no branch, no VGPR round trip. `cond` must be a (possibly negated) signed compare of wave-uniform integers.
    fn scalar_select_wide(&mut self, dst: ValueId, ty: DType, cond: Opnd, a: Opnd, b: Opnd) -> Result<(), String> {
        let mut neg = false;
        let mut c = cond;
        let (x, y) = loop {
            let Opnd::Val(v) = c else { return Err("uniform select: the condition is not a value".into()) };
            match self.defs.get(&v).cloned() {
                Some(Op::NotI1(n)) => {
                    neg = !neg;
                    c = n;
                }
                Some(Op::CmpLtI32(x, y)) => break (x, y),
                Some(Op::CmpGeI32(x, y)) => {
                    neg = !neg;
                    break (x, y);
                }
                other => return Err(format!("uniform select: condition {other:?} is not a signed compare of wave-uniform integers")),
            }
        };
        let (t, f) = if neg { (b, a) } else { (a, b) };
        let cls = if ty == DType::Rsrc { RClass::S4 } else { RClass::S2 };
        let arm = |o: Opnd| -> Result<VReg, String> {
            let r = match o {
                Opnd::Val(v) => *self.val.get(&v).ok_or_else(|| format!("value v{v} not lowered"))?,
                _ => return Err("uniform select: an arm is not a value".into()),
            };
            if self.mir.vreg_class(r) != cls {
                return Err(format!("uniform select of {}: arm {o:?} is in {:?}, not an SGPR {:?} (only wave-uniform pointers / descriptors)", ty.name(), self.mir.vreg_class(r), cls));
            }
            Ok(r)
        };
        let (rt, rf) = (arm(t)?, arm(f)?);
        let (mut sx, sy) = (self.s_operand(x)?, self.s_operand(y)?);
        if let (Src::Imm(k), Src::Imm(_)) = (sx, sy) {
            let r = self.new_vreg(RClass::S1);
            self.push(MInst::new(MOp::SMovB32).def(r).imm(k));
            sx = Src::Reg(r);
        }
        let regs: Vec<Src> = [sx, sy, Src::Reg(rt), Src::Reg(rf)].into_iter().filter(|s| matches!(s, Src::Reg(_))).collect();
        self.touch(&regs);
        self.push(MInst::new(MOp::SCmpLtI32).src(sx).src(sy));
        let d = self.new_vreg(cls);
        let op = if cls == RClass::S4 { MOp::SCselectB128 } else { MOp::SCselectB64 };
        self.push(MInst::new(op).def(d).srcreg(rt).srcreg(rf));
        self.val.insert(dst, d);
        Ok(())
    }

    /// A scalar source when the operand already is wave-uniform: a literal, an SGPR value or a scalar loop variable (None otherwise; never copies).
    fn scalar_src(&self, o: Opnd) -> Option<Src> {
        if let Some(k) = self.const_bits(o) {
            return Some(Src::Imm(k));
        }
        let r = match o {
            Opnd::Val(v) => *self.val.get(&v)?,
            Opnd::Var(v) => *self.vars.get(v.0 as usize)?,
            _ => return None,
        };
        (self.mir.vreg_class(r) == RClass::S1).then_some(Src::Reg(r))
    }

    /// `salu32`: `dst = x + k` with k a signed 16-bit constant as `s_addk_i32` (false when the form does not apply).
    fn addk(&mut self, dst: ValueId, a: Opnd, b: Opnd) -> Result<bool, String> {
        let (x, k) = match (self.const_bits(a), self.const_bits(b)) {
            (None, Some(k)) => (a, k),
            (Some(k), None) => (b, k),
            _ => return Ok(false),
        };
        if !(i16::MIN as i64..=i16::MAX as i64).contains(&k) {
            return Ok(false);
        }
        let Src::Reg(r) = self.s_operand(x)? else { return Ok(false) };
        self.touch(&[Src::Reg(r)]);
        let d = self.new_vreg(RClass::S1);
        self.push(MInst::new(MOp::SAddkI32).def(d).srcreg(r).imm(k));
        self.val.insert(dst, d);
        Ok(true)
    }

    /// `dst = a <op> b` in SALU (both operands uniform).
    fn scalar_bin(&mut self, dst: ValueId, op: MOp, a: Opnd, b: Opnd) -> Result<(), String> {
        let (mut sa, mut sb) = (self.s_operand(a)?, self.s_operand(b)?);
        let commutative = matches!(op, MOp::SAddU32 | MOp::SMulI32 | MOp::SAndB32 | MOp::SXorB32 | MOp::SOrB32);
        // exact mode: the author's operand order; SOP2 takes a constant in either source
        if self.exact {
            let regs: Vec<Src> = [sa, sb].into_iter().filter(|s| matches!(s, Src::Reg(_))).collect();
            self.touch(&regs);
            let d = self.new_vreg(RClass::S1);
            self.push(MInst::new(op).def(d).src(sa).src(sb));
            self.val.insert(dst, d);
            return Ok(());
        }
        if matches!(sa, Src::Imm(_)) && matches!(sb, Src::Reg(_)) && commutative {
            std::mem::swap(&mut sa, &mut sb);
        }
        if let Src::Imm(k) = sa {
            let t = self.new_vreg(RClass::S1);
            self.push(MInst::new(MOp::SMovB32).def(t).imm(k));
            sa = Src::Reg(t);
        }
        let regs: Vec<Src> = [sa, sb].into_iter().filter(|s| matches!(s, Src::Reg(_))).collect();
        self.touch(&regs);
        let d = self.new_vreg(RClass::S1);
        self.push(MInst::new(op).def(d).src(sa).src(sb));
        self.val.insert(dst, d);
        Ok(())
    }

    fn const_bits(&self, o: Opnd) -> Option<i64> {
        match o {
            Opnd::I32(i) => Some(i as i64),
            Opnd::F32(f) => Some((f.to_bits() as i32) as i64),
            Opnd::Val(v) => match self.defs.get(&v) {
                Some(Op::ConstI32(i)) => Some(*i as i64),
                Some(Op::ConstF32(f)) => Some((f.to_bits() as i32) as i64),
                _ => None,
            },
            _ => None,
        }
    }

    fn const_of(&self, o: Opnd) -> Option<i64> {
        match o {
            Opnd::I32(i) => Some(i as i64),
            Opnd::Val(v) => match self.defs.get(&v) {
                Some(Op::ConstI32(i)) => Some(*i as i64),
                _ => None,
            },
            _ => None,
        }
    }

    /// An LDS address operand split into a base register and the constant byte offset that the DS
    /// instruction can take in its immediate field (chains of `x + const` are flattened).
    fn lds_addr(&mut self, o: Opnd) -> Result<(VReg, i64), String> {
        let mut cur = o;
        let mut off: i64 = 0;
        let is_1250_fold = !self.exact && crate::target::cur().name == "gfx1250";
        loop {
            if let Opnd::Val(v) = cur {
                if self.exact && self.exact_pinned.contains(&v) {
                    let r = self.as_v1(cur)?;
                    self.touch(&[Src::Reg(r)]);
                    return Ok((r, off));
                }
                if let Some(&(t, k)) = self.lazy.get(&v) {
                    let total = off + k;
                    if (0..65536).contains(&total) {
                        self.touch(&[Src::Reg(t)]);
                        return Ok((t, total));
                    }
                    if let Some(res) = self.hoist_lds_hi_1250(t, total) {
                        return Ok(res);
                    }
                }
                if let Some(Op::AddI32(x, y)) = self.defs.get(&v).cloned() {
                    // (the folded add's other operand is read HERE, at the access: only an SSA value whose register no `set_var` can
                    // rewrite in between - not a variable, nor a value living in a variable's register)
                    let in_place = self.fold_ok.contains(&v);
                    if let Some(k) = self.const_of(y) {
                        if k >= 0 && off.checked_add(k).map_or(false, |s| s < 65536 || (is_1250_fold && s <= i32::MAX as i64)) && (self.stable_at_use(x) || in_place) {
                            off += k;
                            cur = x;
                            continue;
                        }
                    }
                    if let Some(k) = self.const_of(x) {
                        if k >= 0 && off.checked_add(k).map_or(false, |s| s < 65536 || (is_1250_fold && s <= i32::MAX as i64)) && (self.stable_at_use(y) || in_place) {
                            off += k;
                            cur = y;
                            continue;
                        }
                    }
                }
            }
            break;
        }
        let r = self.as_v1(cur)?;
        if off >= 65536 {
            if let Some(res) = self.hoist_lds_hi_1250(r, off) {
                return Ok(res);
            }
        }
        Ok((r, off))
    }

    /// On `gfx1250`, split an LDS offset `total >= 65536` into a 32 KiB-aligned base `base_hi` + `rem in 0..32768`,
    /// hoisting `t + base_hi` into `blocks[0]` when `t` is a pure single-definition entry-block value (or caching per block).
    fn hoist_lds_hi_1250(&mut self, t: VReg, total: i64) -> Option<(VReg, i64)> {
        if total < 65536 || total > i32::MAX as i64 || self.exact || crate::target::cur().name != "gfx1250" || self.mir.vreg_class(t) != RClass::V1 {
            return None;
        }
        let base_hi = total & !0x7fff;
        let rem = total - base_hi;
        if !(0..65536).contains(&rem) {
            return None;
        }
        if self.var_backed(t) {
            let d = self.new_vreg(RClass::V1);
            self.touch(&[Src::Reg(t)]);
            self.push(MInst::new(MOp::VAddU32).def(d).src(Src::Imm(base_hi)).srcreg(t));
            return Some((d, rem));
        }
        if let Some(&d) = self.lds_hi_entry.get(&(t, base_hi)) {
            self.touch(&[Src::Reg(d)]);
            return Some((d, rem));
        }
        let writes_exec = |op: MOp| {
            matches!(
                op,
                MOp::SExecFromMask | MOp::SExecSelect | MOp::SSaveExec | MOp::SExecAll | MOp::SExecSet | MOp::SRestoreExec
            )
        };
        let def_b0 = self.mir.blocks[0]
            .insts
            .iter()
            .rposition(|i| i.dst == Some(t))
            .filter(|&p| {
                let op = self.mir.blocks[0].insts[p].op;
                let pure_valu = matches!(
                    op,
                    MOp::VReadPhys
                        | MOp::VMovB32
                        | MOp::VMovFromS
                        | MOp::VAddU32
                        | MOp::VAddNcI32
                        | MOp::VSubrevU32
                        | MOp::VAdd3U32
                        | MOp::VLshlAddU32
                        | MOp::VAndB32
                        | MOp::VOrB32
                        | MOp::VXorB32
                        | MOp::VLshrB32
                        | MOp::VLshlB32
                        | MOp::VMulLoU32
                        | MOp::VMinI32
                        | MOp::VCndmask
                        | MOp::VCndmaskM
                );
                pure_valu
                    && self.mir.blocks[0].insts[..=p].iter().all(|i| !writes_exec(i.op))
                    && self.mir.blocks[1..].iter().all(|blk| blk.insts.iter().all(|i| i.dst != Some(t)))
            })
            .map(|p| p + 1);
        if let Some(ins_at) = def_b0 {
            let d = self.new_vreg(RClass::V1);
            // Always insert immediately after `t`'s definition in `blocks[0]` (verified above to precede any EXEC change),
            // even when `self.cur == 0` has later narrowed EXEC!
            self.mir.blocks[0].insts.insert(ins_at, MInst::new(MOp::VAddU32).def(d).src(Src::Imm(base_hi)).srcreg(t));
            self.touch(&[Src::Reg(t), Src::Reg(d)]);
            self.lds_hi_entry.insert((t, base_hi), d);
            return Some((d, rem));
        }
        if let Some(&d) = self.lds_hi_blk.get(&(self.cur, t, base_hi)) {
            self.touch(&[Src::Reg(d)]);
            return Some((d, rem));
        }
        let d = self.new_vreg(RClass::V1);
        self.touch(&[Src::Reg(t)]);
        self.push(MInst::new(MOp::VAddU32).def(d).src(Src::Imm(base_hi)).srcreg(t));
        self.lds_hi_blk.insert((self.cur, t, base_hi), d);
        Some((d, rem))
    }

    /// May the operand of an earlier definition be read at a later instruction instead (the value cannot have changed)? Constants and SSA
    /// values in their own registers can; a variable (or a value whose register is a variable's) may have been set in between.
    fn stable_at_use(&self, o: Opnd) -> bool {
        match o {
            Opnd::Var(_) => false,
            Opnd::Val(v) => match self.val.get(&v) {
                Some(&r) => !self.var_backed(r),
                // (not lowered yet: a lazy add or a constant, materialised on demand from SSA values)
                None => true,
            },
            _ => true,
        }
    }

    /// Is `r` a loop variable's register or a view (lane / sub-register) of one? Such registers are overwritten in place.
    fn var_backed(&self, r: VReg) -> bool {
        let c = self.mir.canon(r);
        self.vars.iter().any(|v| *v != u32::MAX && self.mir.canon(*v) == c)
    }

    /// (register, constant) view of an integer operand for `addrfold`.
    fn lazy_core(&mut self, o: Opnd) -> Result<(VReg, i64), String> {
        if let Opnd::Val(v) = o {
            if let Some(&(t, k)) = self.lazy.get(&v) {
                return Ok((t, k));
            }
        }
        let (c, k) = self.split_const(o);
        if let Opnd::Val(v) = c {
            if let Some(&(t, k2)) = self.lazy.get(&v) {
                return Ok((t, k + k2));
            }
        }
        Ok((self.as_v1(c)?, k))
    }

    /// `dst = a + b` kept as `reg + k` when a constant is involved; emits at most the register add. Returns false
    /// when nothing is gained (the caller emits the ordinary add).
    fn lazy_add(&mut self, dst: ValueId, a: Opnd, b: Opnd) -> Result<bool, String> {
        if self.uniform.contains(&dst) {
            return Ok(false);
        }
        // A loop variable is a mutable register: `var + k` must be evaluated now, never kept as a reference to the
        // register (set_var may overwrite it before the value is used).
        for o in [a, b] {
            if self.const_bits(o).is_none() && matches!(self.split_const(o).0, Opnd::Var(_)) {
                return Ok(false);
            }
        }
        let (kb, ka) = (self.const_bits(b), self.const_bits(a));
        match (ka, kb) {
            (None, Some(k)) | (Some(k), None) => {
                let other = if kb.is_some() { a } else { b };
                let (t, k0) = self.lazy_core(other)?;
                if self.var_backed(t) {
                    return Ok(false);
                }
                self.lazy.insert(dst, (t, k0 + k));
                Ok(true)
            }
            (None, None) => {
                // only worth it when a side already carries a constant
                let sa = self.split_const(a).1 != 0 || matches!(a, Opnd::Val(v) if self.lazy.contains_key(&v));
                let sb = self.split_const(b).1 != 0 || matches!(b, Opnd::Val(v) if self.lazy.contains_key(&v));
                if !(sa || sb) {
                    return Ok(false);
                }
                let (ta, k1) = self.lazy_core(a)?;
                let (tb, k2) = self.lazy_core(b)?;
                if self.var_backed(ta) || self.var_backed(tb) {
                    return Ok(false);
                }
                self.touch(&[Src::Reg(ta), Src::Reg(tb)]);
                let d = self.new_vreg(RClass::V1);
                self.push(MInst::new(MOp::VAddU32).def(d).srcreg(ta).srcreg(tb));
                self.lazy.insert(dst, (d, k1 + k2));
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    /// `o = core + k` through chains of `x + const`: (core, k).
    fn split_const(&self, o: Opnd) -> (Opnd, i64) {
        let mut cur = o;
        let mut k = 0i64;
        loop {
            if let Opnd::Val(v) = cur {
                // exact mode: a value the author pinned is in its register (not folded into the user's offset)
                if self.exact && self.exact_pinned.contains(&v) {
                    return (cur, k);
                }
                if let Some(Op::AddI32(x, y)) = self.defs.get(&v) {
                    if let Some(c) = self.const_of(*y) {
                        k += c;
                        cur = *x;
                        continue;
                    }
                    if let Some(c) = self.const_of(*x) {
                        k += c;
                        cur = *y;
                        continue;
                    }
                }
            }
            return (cur, k);
        }
    }

    /// The MFMA accumulator registers (D, C): in place when C may be overwritten (`reusable`); otherwise D is a new register and the
    /// MFMA reads C where it is (gfx950 `v_mfma vdst, a, b, srcC`: D and C identical or disjoint - same-width aligned tuples are), so the
    /// accumulator is not copied (`mfmadc`, opt-in: same-run A/B neutral on fmha_mxfp8 / fp8pt, 9 reps: 1.003 / 1.002); otherwise C is
    /// copied into D.
    fn mfma_acc(&mut self, rc: VReg, cls: RClass, reusable: bool) -> Result<(VReg, VReg), String> {
        if reusable {
            return Ok((rc, rc));
        }
        let d = self.new_vreg(cls);
        if !opt_on("mfmadc") {
            self.copy_reg(d, rc)?;
            return Ok((d, d));
        }
        Ok((d, rc))
    }

    /// A freshly zeroed sixteen-dword fragment.
    fn fresh_zero16(&mut self) -> VReg {
        let d = self.new_vreg(RClass::V16);
        let zero = self.const_vreg(0);
        for i in 0..16 {
            self.push(MInst::new(MOp::VWriteSub).def(d).srcreg(zero).imm(i as i64));
        }
        d
    }

    fn const_vreg(&mut self, bits: i64) -> VReg {
        if let Some(r) = self.consts.get(&bits) {
            return *r;
        }
        let r = self.new_vreg(RClass::V1);
        self.push(MInst::new(MOp::VMovB32).def(r).imm(bits));
        self.consts.insert(bits, r);
        r
    }

    /// (exact) The block label of the author's block `key` (allocated at its first goto or at its `LayoutKey`).
    fn key_label(&mut self, key: u32) -> u32 {
        if let Some(l) = self.key_labels.get(&key) {
            return *l;
        }
        let l = self.fresh_label();
        self.key_labels.insert(key, l);
        l
    }

    /// (exact) A verbatim instruction: its text in the function's table, its reads as sources (registers only; constants are part of the
    /// text), pinned in program order.
    fn raw_inst(&mut self, text: &str, reads: &[Opnd]) -> Result<MInst, String> {
        if !self.exact {
            return Err(format!("raw instruction `{text}` outside exact mode"));
        }
        let k = self.mir.reg_hints.raw_texts.len();
        self.mir.reg_hints.raw_texts.push(text.to_string());
        let mut inst = MInst::new(MOp::RawInst).imm(k as i64);
        inst.pin = true;
        for o in reads {
            let r = match o {
                Opnd::Val(v) => *self.val.get(v).ok_or_else(|| format!("raw instruction `{text}`: value v{v} not lowered"))?,
                Opnd::Var(w) => *self.vars.get(w.0 as usize).ok_or("raw instruction: variable not lowered")?,
                _ => continue,
            };
            self.touch(&[Src::Reg(r)]);
            inst = inst.srcreg(r);
        }
        Ok(inst)
    }

    fn as_v1(&mut self, o: Opnd) -> Result<VReg, String> {
        match o {
            Opnd::Val(v) => {
                // Constants are rematerialised per region: a constant defined before a loop
                // must not stay live across the whole loop just because the body uses it.
                match self.defs.get(&v).cloned() {
                    Some(Op::ConstI32(i)) => return Ok(self.const_vreg(i as i64)),
                    Some(Op::ConstF32(f)) => return Ok(self.const_vreg((f.to_bits() as i32) as i64)),
                    _ => {}
                }
                if let Some(r) = self.converted.get(&v) {
                    let r = *r;
                    self.touch(&[Src::Reg(r)]);
                    return Ok(r);
                }
                if let Some(&(t, k)) = self.lazy.get(&v) {
                    // materialise `t + k` (cached for the region)
                    if k == 0 {
                        self.touch(&[Src::Reg(t)]);
                        return Ok(t);
                    }
                    let d = self.new_vreg(RClass::V1);
                    self.touch(&[Src::Reg(t)]);
                    self.push(MInst::new(MOp::VAddU32).def(d).src(Src::Imm(k)).srcreg(t));
                    self.converted.insert(v, d);
                    return Ok(d);
                }
                let r = *self.val.get(&v).ok_or_else(|| format!("value v{v} not lowered"))?;
                match self.mir.vreg_class(r) {
                    RClass::V1 => {
                        self.touch(&[Src::Reg(r)]);
                        Ok(r)
                    }
                    RClass::S1 => {
                        let d = self.new_vreg(RClass::V1);
                        self.touch(&[Src::Reg(r)]);
                        self.push(MInst::new(MOp::VMovFromS).def(d).srcreg(r));
                        self.converted.insert(v, d);
                        Ok(d)
                    }
                    other => Err(format!("value v{v} has class {other:?}, expected scalar/vector")),
                }
            }
            Opnd::Var(v) => {
                let r = self.vars.get(v.0 as usize).copied().ok_or_else(|| format!("var{v} not lowered"))?;
                if self.mir.vreg_class(r) == RClass::S1 {
                    // uniform (SGPR) loop variable read by a VALU consumer
                    let d = self.new_vreg(RClass::V1);
                    self.touch(&[Src::Reg(r)]);
                    self.push(MInst::new(MOp::VMovFromS).def(d).srcreg(r));
                    return Ok(d);
                }
                Ok(r)
            }
            Opnd::I32(i) => Ok(self.const_vreg(i as i64)),
            Opnd::F32(f) => Ok(self.const_vreg((f.to_bits() as i32) as i64)),
        }
    }

    fn as_v2(&mut self, o: Opnd) -> Result<VReg, String> {
        match o {
            Opnd::Val(v) => {
                if let Some(r) = self.converted.get(&v) {
                    let r = *r;
                    self.touch(&[Src::Reg(r)]);
                    return Ok(r);
                }
                if let Some(&(t, k)) = self.lazy.get(&v) {
                    // materialise `t + k` (cached for the region)
                    if k == 0 {
                        self.touch(&[Src::Reg(t)]);
                        return Ok(t);
                    }
                    let d = self.new_vreg(RClass::V1);
                    self.touch(&[Src::Reg(t)]);
                    self.push(MInst::new(MOp::VAddU32).def(d).src(Src::Imm(k)).srcreg(t));
                    self.converted.insert(v, d);
                    return Ok(d);
                }
                let r = *self.val.get(&v).ok_or_else(|| format!("value v{v} not lowered"))?;
                match self.mir.vreg_class(r) {
                    RClass::V2 => {
                        self.touch(&[Src::Reg(r)]);
                        Ok(r)
                    }
                    RClass::S2 => {
                        let d = self.new_vreg(RClass::V2);
                        self.touch(&[Src::Reg(r)]);
                        self.push(MInst::new(MOp::VMovFromSPair).def(d).srcreg(r));
                        self.converted.insert(v, d);
                        Ok(d)
                    }
                    other => Err(format!("value v{v} has class {other:?}, expected pointer")),
                }
            }
            Opnd::Var(v) => {
                let r = self
                    .vars
                    .get(v.0 as usize)
                    .copied()
                    .ok_or_else(|| format!("var{v} not lowered"))?;
                if self.mir.vreg_class(r) == RClass::V2 {
                    self.touch(&[Src::Reg(r)]);
                    Ok(r)
                } else {
                    Err(format!("var{v} is not a pointer"))
                }
            }
            _ => Err("pointer operand must be a value or variable".to_string()),
        }
    }

    /// Eight-dword fragment operand.
    fn as_v8(&mut self, o: Opnd) -> Result<VReg, String> {
        match o {
            Opnd::Val(v) => {
                let r = *self.val.get(&v).ok_or_else(|| format!("value v{v} not lowered"))?;
                if self.mir.vreg_class(r) == RClass::V8 {
                    self.touch(&[Src::Reg(r)]);
                    Ok(r)
                } else {
                    Err(format!("value v{v} is not an eight-dword fragment"))
                }
            }
            Opnd::Var(v) => {
                let r = *self.vars.get(v.0 as usize).ok_or_else(|| format!("var{} not lowered", v.0))?;
                if self.mir.vreg_class(r) == RClass::V8 {
                    self.touch(&[Src::Reg(r)]);
                    Ok(r)
                } else {
                    Err(format!("var{} is not an eight-dword fragment", v.0))
                }
            }
            _ => Err("eight-dword fragment operand must be an SSA value or a loop variable".to_string()),
        }
    }

    /// (r1) The SGPR pair / quad of a pointer / descriptor operand (a value or a variable) of class `class`.
    fn s_tuple(&mut self, o: Opnd, class: RClass) -> Result<VReg, String> {
        let r = match o {
            Opnd::Val(v) => *self.val.get(&v).ok_or_else(|| format!("value v{v} not lowered"))?,
            Opnd::Var(v) => *self.vars.get(v.0 as usize).ok_or("var not lowered")?,
            _ => return Err("a pointer / descriptor variable needs a value or variable".to_string()),
        };
        if self.mir.vreg_class(r) != class {
            return Err(format!("pointer / descriptor variable: operand is {:?}, expected {class:?}", self.mir.vreg_class(r)));
        }
        self.touch(&[Src::Reg(r)]);
        Ok(r)
    }

    /// (s) The words of an SGPR tuple `d`, one `s_mov_b32` each (an authored word: no instruction when pinned at its slot).
    fn sgpr_words(&mut self, d: VReg, words: &[Opnd]) -> Result<(), String> {
        for (i, w) in words.iter().enumerate() {
            // gfx1250: a word computed in this block for this tuple only is written into the tuple by its producer (no s_mov)
            if crate::target::cur().name == "gfx1250" {
                if let Opnd::Val(v) = w {
                    if self.read_counts.get(v).copied() == Some(1) {
                        if let Some(&r) = self.val.get(v) {
                            if self.mir.vreg_class(r) == RClass::S1 && self.retarget_def(r, d, i as u8, RClass::S1) {
                                continue;
                            }
                        }
                    }
                }
            }
            let s = self.s_operand(*w)?;
            if let Src::Reg(x) = s {
                self.touch(&[Src::Reg(x)]);
            }
            let slot = self.sub_alias(d, i as u8, RClass::S1);
            self.push(MInst::new(MOp::SMovB32).def(slot).src(s));
        }
        Ok(())
    }

    /// (r1) Copy of an SGPR tuple, one `s_mov_b32` per dword (none when both are the same register).
    fn copy_sreg(&mut self, dst: VReg, src: VReg) {
        if dst == src {
            return;
        }
        for i in 0..self.mir.vreg_class(src).dwords() as u8 {
            let s = self.sub_alias(src, i, RClass::S1);
            let d = self.sub_alias(dst, i, RClass::S1);
            self.push(MInst::new(MOp::SMovB32).def(d).srcreg(s));
        }
    }

    /// Copy a whole register (all dwords of its class) into `dst`.
    fn copy_reg(&mut self, dst: VReg, src: VReg) -> Result<(), String> {
        if dst == src {
            return Ok(());
        }
        let class = self.mir.vreg_class(src);
        let width = class.dwords() as usize;
        if width == 1 {
            self.push(MInst::new(MOp::VMovB32).def(dst).srcreg(src));
            return Ok(());
        }
        if self.mir.vreg_class(dst) != class {
            return Err(format!("copy_reg: class mismatch {:?} -> {:?}", class, self.mir.vreg_class(dst)));
        }
        // `sub_alias`: correct also when `dst` / `src` are themselves sub-tuple aliases (their offset is kept)
        for i in 0..width {
            let s = self.sub_alias(src, i as u8, RClass::V1);
            let d = self.sub_alias(dst, i as u8, RClass::V1);
            self.push(MInst::new(MOp::VMovB32).def(d).srcreg(s));
        }
        Ok(())
    }

    /// Sixteen-dword fragment operand.
    fn as_v16(&mut self, o: Opnd) -> Result<VReg, String> {
        match o {
            Opnd::Val(v) if matches!(self.defs.get(&v), Some(Op::FragZero { ty: DType::Frag16 })) => {
                Ok(self.fresh_zero16())
            }
            Opnd::Val(v) => {
                let r = *self.val.get(&v).ok_or_else(|| format!("value v{v} not lowered"))?;
                if self.mir.vreg_class(r) == RClass::V16 {
                    self.touch(&[Src::Reg(r)]);
                    Ok(r)
                } else {
                    Err(format!("value v{v} is not a sixteen-dword fragment"))
                }
            }
            Opnd::Var(v) => {
                let r = self
                    .vars
                    .get(v.0 as usize)
                    .copied()
                    .ok_or_else(|| format!("var{v} not lowered"))?;
                if self.mir.vreg_class(r) == RClass::V16 {
                    self.touch(&[Src::Reg(r)]);
                    Ok(r)
                } else {
                    Err(format!("var{v} is not a sixteen-dword fragment"))
                }
            }
            _ => Err("fragment operand must be a value or variable".to_string()),
        }
    }

    /// Pointer or two-dword fragment operand, whichever the value holds.
    fn as_v4(&mut self, o: Opnd) -> Result<VReg, String> {
        match o {
            Opnd::Val(v) => {
                let r = *self.val.get(&v).ok_or_else(|| format!("value v{v} not lowered"))?;
                if self.mir.vreg_class(r) == RClass::V4 {
                    self.touch(&[Src::Reg(r)]);
                    Ok(r)
                } else {
                    Err(format!("value v{v} is not a four-dword fragment"))
                }
            }
            Opnd::Var(v) => {
                let r = self
                    .vars
                    .get(v.0 as usize)
                    .copied()
                    .ok_or_else(|| format!("var{v} not lowered"))?;
                if self.mir.vreg_class(r) == RClass::V4 {
                    self.touch(&[Src::Reg(r)]);
                    Ok(r)
                } else {
                    Err(format!("var{v} is not a four-dword fragment"))
                }
            }
            _ => Err("fragment operand must be a value or variable".to_string()),
        }
    }

    /// Lowers the region tree: every node is handed to `lower_stmt` in program order, the structure markers of loops / ifs / tile
    /// regions at their boundaries (the handlers keep the label / snapshot stacks), so the emitted code is that of the linear walk.
    fn run(&mut self, f: &Function) -> Result<(), String> {
        // `wmmahold=N` (allocator rule for mode 2, regalloc.rs; accept in either `lower_opts` or `sched_opts`)
        if let Some(n) = current_opts()
            .iter()
            .find_map(|t| t.strip_prefix("wmmahold=").and_then(|v| v.parse::<u32>().ok()))
            .or_else(|| {
                f.sched_opts
                    .as_deref()
                    .and_then(|s| s.split(',').find_map(|t| t.trim().strip_prefix("wmmahold=").and_then(|v| v.parse::<u32>().ok())))
            })
        {
            self.mir.reg_hints.wmma_hold = n;
        }
        // lane tuples: the replica with its register assignment released (`AMDC_EXACT_RELEASE=regs`), or the `lanetuples` token
        if lane_tuples_on(self.exact) {
            self.lanes = crate::lanes::plan(f, &self.uvars);
            self.lane_tuple = vec![u32::MAX; self.lanes.groups.len()];
            if std::env::var("AMDC_LANES_DEBUG").is_ok() {
                eprintln!("lane tuples: {} groups ({} variables), {} views ({} in view_copy), {} scatters, {} load-cat loads", self.lanes.groups.len(), self.lanes.lane.len(), self.lanes.views.len(), self.lanes.views.keys().filter(|v| self.view_copy.contains(v)).count(), self.lanes.scatter.len(), self.lanes.load_cat.len());
            }
        }
        if opt_on("tdmsel") && !self.exact && crate::target::cur().name == "gfx1250" {
            let (uv, _) = amdgpu_dsl::uniform_values(f);
            let uni = |o: &Opnd| match o {
                Opnd::Val(v) => uv.contains(v),
                Opnd::I32(_) => true,
                _ => false,
            };
            let mut found: Vec<(ValueId, Vec<(Opnd, Opnd)>)> = Vec::new();
            fn scan(this: &Lowerer, nodes: &[Node], uni: &dyn Fn(&Opnd) -> bool, out: &mut Vec<(ValueId, Vec<(Opnd, Opnd)>)>) {
                for n in nodes {
                    match n {
                        Node::If { cond, then, els } => {
                            if let (Opnd::Val(c), Some(e)) = (cond, els) {
                                if let Some((_, arms, _)) = this.tdm_select_chain(*cond, then, e, uni) {
                                    out.push((*c, arms));
                                    continue;
                                }
                            }
                            scan(this, then, uni, out);
                            if let Some(e) = els {
                                scan(this, e, uni, out);
                            }
                        }
                        Node::Loop { body, .. } | Node::Region { body, .. } | Node::Stage { body, .. } => scan(this, body, uni, out),
                        Node::S(_) => {}
                    }
                }
            }
            scan(self, f.body(), &uni, &mut found);
            for (c, arms) in found {
                self.tdmsel_ok.insert(c);
                for (g0, g1) in arms {
                    for g in [g0, g1] {
                        if let Opnd::Val(v) = g {
                            if self.use_counts.get(&v).copied() == Some(1) && matches!(self.defs.get(&v), Some(Op::RsrcCat { .. } | Op::SgprCat8 { .. })) {
                                self.tdmsel_skip.insert(v);
                            }
                        }
                    }
                }
            }
        }
        self.walk(f, f.body())
    }

    fn walk(&mut self, f: &Function, nodes: &[Node]) -> Result<(), String> {
        for n in nodes {
            // `tdmsel` (gfx1250): the `tensor_load_by_wave` chain, if-converted (one tensor load, its descriptor words selected)
            if let Node::If { cond: Opnd::Val(c), then, els: Some(e) } = n {
                if self.tdmsel_ok.contains(c) {
                    let ch = self.tdm_select_chain(Opnd::Val(*c), then, e, &|_| true).ok_or("tdmsel: the chain decided up front no longer matches")?;
                    self.lower_tdm_select(ch)?;
                    continue;
                }
            }
            match n {
                Node::S(st) => self.lower_stmt(f, st)?,
                Node::Loop { vars, init, body } => {
                    self.lower_stmt(f, &Stmt::BeginLoop { vars: vars.clone(), init: init.clone() })?;
                    self.walk(f, body)?;
                    self.lower_stmt(f, &Stmt::EndLoop)?;
                }
                // `ifskip` (gfx1250): `if (c) { s_barrier_signal id }` stays inside the block: a branch over the one signal to a local label.
                // When `lower_condition` emits a scalar compare (`s_cmp_*`), fold it atomically into `SBarrierSignalSkip` so the scheduler
                // can never place an SCC-writing SALU between the compare and the branch (`GV-1250-BR-SCC`).
                Node::If { cond, then, els: None }
                    if opt_on("ifskip") && crate::target::cur().name == "gfx1250" && then.len() == 1 && matches!(then[0], Node::S(Stmt::BarrierSignal { .. })) =>
                {
                    let id = if let Node::S(Stmt::BarrierSignal { id }) = &then[0] { *id } else { 0 };
                    let snap_len = self.mir.blocks[self.cur].insts.len();
                    let (on, srcs) = self.lower_condition(*cond, false)?;
                    self.touch(&srcs);
                    // taken = skip: the negation of the condition's predicate
                    let br: i64 = match on {
                        Pred::Scc1 => 0,
                        Pred::Scc0 => 1,
                        Pred::Vccnz => 2,
                        Pred::Vccz => 3,
                    };
                    let mut folded: Option<(i64, Vec<Src>)> = None;
                    if self.mir.blocks[self.cur].insts.len() == snap_len + 1 {
                        let cmp_k = match self.mir.blocks[self.cur].insts[snap_len].op {
                            MOp::SCmpLtI32 => Some(1i64),
                            MOp::SCmpEqU32 => Some(2),
                            MOp::SCmpGeU32 => Some(3),
                            MOp::SCmpLeU32 => Some(4),
                            _ => None,
                        };
                        if let Some(ck) = cmp_k {
                            let ci = self.mir.blocks[self.cur].insts.pop().unwrap();
                            folded = Some((ck, ci.srcs));
                        }
                    }
                    let lab = self.fresh_label() as i64;
                    let (ck, fsrcs) = folded.unwrap_or((0, Vec::new()));
                    let mut mi = MInst::new(MOp::SBarrierSignalSkip).imm((lab << 32) | (ck << 20) | (br << 16) | (id as i64 & 0xffff));
                    mi.srcs = fsrcs;
                    self.push(mi);
                }
                Node::If { cond, then, els } => {
                    self.lower_stmt(f, &Stmt::BeginIf { cond: *cond })?;
                    self.walk(f, then)?;
                    if let Some(e) = els {
                        self.lower_stmt(f, &Stmt::Else)?;
                        self.walk(f, e)?;
                    }
                    self.lower_stmt(f, &Stmt::EndIf)?;
                }
                Node::Region { kind, tile, slot, version, body } => {
                    let open = match kind {
                        RegionKind::Produce => Stmt::TileProduce { tile: tile.clone(), slot: *slot, version: *version },
                        RegionKind::Consume => Stmt::TileConsume { tile: tile.clone(), slot: *slot, version: *version },
                    };
                    self.lower_stmt(f, &open)?;
                    self.walk(f, body)?;
                    self.lower_stmt(f, &Stmt::TileEnd)?;
                }
                // a stage is transparent to lowering (its contract is checked by gpu_verify)
                Node::Stage { body, .. } => self.walk(f, body)?,
            }
        }
        Ok(())
    }

    /// The `tensor_load_by_wave` chain `if sel == 0 { A0 } else if sel == 1 { A1 } ... else { An-1 }`: every arm exactly one produce region
    /// holding exactly one `tensor_load_to_lds` (groups 0 and 1 only, values computed before the chain, one cache policy), every condition
    /// `sel == k` of the same wave-uniform `sel` with k the arm's index. None when the shape differs in any way (then: branches).
    fn tdm_select_chain(&self, cond: Opnd, then: &[Node], els: &[Node], uni: &dyn Fn(&Opnd) -> bool) -> Option<(Opnd, Vec<(Opnd, Opnd)>, amdgpu_dsl::TdmCpol)> {
        let arm = |body: &[Node]| -> Option<(Opnd, Opnd, amdgpu_dsl::TdmCpol)> {
            match body {
                [Node::Region { kind: RegionKind::Produce, body, .. }] => match body.as_slice() {
                    [Node::S(Stmt::TensorLoadToLds { g0, g1, g2: None, g3: None, cpol, raw: None })] => Some((*g0, *g1, *cpol)),
                    _ => None,
                },
                _ => None,
            }
        };
        let mut sel: Option<Opnd> = None;
        let mut arms: Vec<(Opnd, Opnd)> = Vec::new();
        let mut cp: Option<amdgpu_dsl::TdmCpol> = None;
        let (mut c, mut th, mut el) = (cond, then, els);
        loop {
            let k = arms.len() as i32;
            let Opnd::Val(cv) = c else { return None };
            let s = match self.defs.get(&cv) {
                Some(Op::Cmp { pred: amdgpu_dsl::CmpPred::Eq, ty: amdgpu_dsl::CmpTy::I32 | amdgpu_dsl::CmpTy::U32, a, b }) => match (a, b) {
                    (x, Opnd::I32(kk)) | (Opnd::I32(kk), x) if *kk == k => *x,
                    _ => return None,
                },
                _ => return None,
            };
            if sel.map_or(false, |s0| s0 != s) {
                return None;
            }
            sel = Some(s);
            let (g0, g1, cpol) = arm(th)?;
            if cp.map_or(false, |c0| c0 != cpol) {
                return None;
            }
            cp = Some(cpol);
            arms.push((g0, g1));
            match el {
                [Node::If { cond: c2, then: t2, els: Some(e2) }] if arm(t2).is_some() => {
                    c = *c2;
                    th = t2;
                    el = e2;
                }
                _ => {
                    let (g0, g1, cpol) = arm(el)?;
                    if cp != Some(cpol) {
                        return None;
                    }
                    arms.push((g0, g1));
                    break;
                }
            }
        }
        // the selector: a wave-uniform value or a constant
        let s = sel?;
        if !uni(&s) {
            return None;
        }
        Some((s, arms, cp?))
    }

    /// The words of a skipped descriptor at its definition point: constants and SSA values as they are; a word read from a loop variable, or
    /// from a register a loop variable owns, copied into a fresh SGPR now (the variable may be rewritten before the chain).
    fn tdmsel_snapshot(&mut self, dst: ValueId, words: &[Opnd]) -> Result<(), String> {
        let mut out = Vec::with_capacity(words.len());
        for w in words {
            let mut s = self.s_operand(*w)?;
            if let Src::Reg(r) = s {
                if matches!(w, Opnd::Var(_)) || self.var_backed(r) {
                    self.touch(&[Src::Reg(r)]);
                    let c = self.new_vreg(RClass::S1);
                    self.push(MInst::new(MOp::SMovB32).def(c).srcreg(r));
                    s = Src::Reg(c);
                }
            }
            out.push(s);
        }
        self.tdmsel_words.insert(dst, out);
        Ok(())
    }

    /// The if-converted chain: per descriptor group, the words that differ between the arms are selected (`s_cmp_eq_u32 sel, k` +
    /// `s_cselect_b32` per such word, k from the second-to-last arm down to 0, starting from the last arm's word); the words common to every
    /// arm are moved once; then one `tensor_load_to_lds`. Every wave issues exactly the arm `if sel == 0 .. else` would have run.
    fn lower_tdm_select(&mut self, ch: (Opnd, Vec<(Opnd, Opnd)>, amdgpu_dsl::TdmCpol)) -> Result<(), String> {
        tdm_target()?;
        let (sel, arms, cpol) = ch;
        let n = arms.len();
        // the words of a group: a skipped descriptor's words as snapshotted at its definition, else the dwords of the built tuple register (never
        // the definition's operands re-read here: a loop variable among them may have been rewritten since)
        let words_of = |this: &mut Self, g: Opnd, cls: RClass| -> Result<Vec<Src>, String> {
            if let Opnd::Val(v) = g {
                if let Some(ws) = this.tdmsel_words.get(&v) {
                    return Ok(ws.clone());
                }
            }
            let r = match g {
                Opnd::Val(v) => *this.val.get(&v).ok_or_else(|| format!("value v{v} not lowered"))?,
                Opnd::Var(w) => *this.vars.get(w.0 as usize).ok_or("variable not lowered")?,
                _ => return Err("tensor descriptor groups are SGPR tuples".into()),
            };
            if this.mir.vreg_class(r) != cls {
                return Err(format!("tensor descriptor group: {:?} expected, {:?} given", cls, this.mir.vreg_class(r)));
            }
            Ok((0..cls.dwords() as u8).map(|i| Src::Reg(this.sub_alias(r, i, RClass::S1))).collect())
        };
        let mut groups: Vec<VReg> = Vec::new();
        let ssel = self.s_operand(sel)?;
        for (gi, cls) in [(0usize, RClass::S4), (1usize, RClass::S8)] {
            let cache_key: Option<(usize, ValueId, Vec<ValueId>)> = if gi == 1 {
                if let Opnd::Val(sv) = sel {
                    let g1_vs: Option<Vec<ValueId>> = arms.iter().map(|a| if let Opnd::Val(v) = a.1 { Some(v) } else { None }).collect();
                    g1_vs.map(|vs| (self.cur, sv, vs))
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(ref ck) = cache_key {
                if let Some(&cached_d) = self.tdmsel_g1_cur.get(ck) {
                    groups.push(cached_d);
                    continue;
                }
            }
            let mut per: Vec<Vec<Src>> = Vec::with_capacity(n);
            for a in &arms {
                let g = if gi == 0 { a.0 } else { a.1 };
                per.push(words_of(self, g, cls)?);
            }
            let regs: Vec<Src> = per.iter().flatten().copied().filter(|s| matches!(s, Src::Reg(_))).chain(std::iter::once(ssel).filter(|s| matches!(s, Src::Reg(_)))).collect();
            self.touch(&regs);
            let d = self.new_vreg(cls);
            let nw = cls.dwords() as usize;
            let differs: Vec<bool> = (0..nw).map(|w| per.iter().any(|p| p[w] != per[0][w])).collect();
            // (a selected word that is a literal goes through an SGPR first: the compare / select sequence below stays SALU-only and
            // back to back)
            for w in (0..nw).filter(|w| differs[*w]) {
                for k in 0..n - 1 {
                    if let Src::Imm(x) = per[k][w] {
                        if !is_inline_const(x) {
                            let r = self.new_vreg(RClass::S1);
                            self.push(MInst::new(MOp::SMovB32).def(r).imm(x));
                            per[k][w] = Src::Reg(r);
                        }
                    }
                }
            }
            for w in 0..nw {
                let slot = self.sub_alias(d, w as u8, RClass::S1);
                self.push(MInst::new(MOp::SMovB32).def(slot).src(per[n - 1][w]));
            }
            if differs.iter().any(|x| *x) {
                if let Src::Imm(k) = ssel {
                    // a constant selector: the arm it names (or the last), word by word
                    let a = if (0..n as i64 - 1).contains(&k) { k as usize } else { n - 1 };
                    for w in (0..nw).filter(|w| differs[*w]) {
                        let slot = self.sub_alias(d, w as u8, RClass::S1);
                        self.push(MInst::new(MOp::SMovB32).def(slot).src(per[a][w]));
                    }
                } else {
                    for k in (0..n - 1).rev() {
                        self.push(MInst::new(MOp::SCmpEqU32).src(ssel).src(Src::Imm(k as i64)));
                        for w in (0..nw).filter(|w| differs[*w]) {
                            let slot = self.sub_alias(d, w as u8, RClass::S1);
                            self.push(MInst::new(MOp::SCselectB32).def(slot).src(per[k][w]).srcreg(slot));
                        }
                    }
                }
            }
            if let Some(ck) = cache_key {
                self.tdmsel_g1_cur.insert(ck, d);
            }
            groups.push(d);
        }
        let imm = (cpol.th as i64 & 7) | ((cpol.scope as i64 & 3) << 3) | ((cpol.nv as i64) << 5);
        self.push(MInst::new(MOp::TensorLoadToLds).srcreg(groups[0]).srcreg(groups[1]).imm(imm));
        Ok(())
    }

    /// One statement (structure markers included: they open / close the CFG regions).
    fn lower_stmt(&mut self, f: &Function, st: &Stmt) -> Result<(), String> {
        // `encode_e64` marks the VALU instructions of the statement after it
        if std::mem::take(&mut self.e64_next) && !matches!(st, Stmt::EncodeE64) {
            let (b, n) = (self.cur, self.mir.blocks[self.cur].insts.len());
            self.in_e64 = true;
            let r = self.lower_stmt_inner(f, st);
            self.in_e64 = false;
            r?;
            let blk = if self.cur == b { b } else { self.cur };
            let from = if blk == b { n } else { 0 };
            for i in self.mir.blocks[blk].insts[from..].iter_mut() {
                if matches!(crate::op_attrs::attrs(i.op).cost.pipe, crate::sched::model::Pipe::Valu | crate::sched::model::Pipe::Trans) {
                    i.e64 = true;
                }
            }
            return Ok(());
        }
        self.lower_stmt_inner(f, st)
    }

    fn lower_stmt_inner(&mut self, f: &Function, st: &Stmt) -> Result<(), String> {
        self.cur_stmt += 1;
        // author words apply to the statement right after them, which must emit an instruction
        if !self.author_words.is_empty() && !matches!(st, Stmt::AuthorWords { .. } | Stmt::EncodeE64) {
            self.lower_stmt_inner2(f, st)?;
            if !std::mem::take(&mut self.author_words).is_empty() {
                return Err(format!("stmt {}: author words not taken: the statement emits no instruction", self.cur_stmt));
            }
            return Ok(());
        }
        self.lower_stmt_inner2(f, st)
    }

    fn lower_stmt_inner2(&mut self, f: &Function, st: &Stmt) -> Result<(), String> {
        LAST_STMTS.with(|s| s.borrow_mut().push(st.clone()));
        // `zeroc`: the known-zero variables, valid only in straight-line code
        if !self.zero_vars.is_empty() {
            match st {
                Stmt::SetVar { var, .. } => {
                    self.zero_vars.remove(&var.0);
                }
                Stmt::Let { .. } | Stmt::RegionMark { .. } | Stmt::UnitMark { .. } | Stmt::TileProduce { .. } | Stmt::TileConsume { .. } | Stmt::TileEnd => {}
                _ if matches!(st, Stmt::StoreGlobalN { .. } | Stmt::StoreLdsN { .. } | Stmt::StoreLds2 { .. }) => {}
                _ => self.zero_vars.clear(),
            }
        }
        if let (Stmt::SetVar { var, value: Opnd::Val(v) }, true) = (st, zero_c()) {
            if self.is_zero_frag(&Opnd::Val(*v)) {
                self.zero_vars.insert(var.0);
            }
        }
        {
            match st {
                Stmt::Let { dst, .. } if self.exact && self.ghosts.contains(dst) => {}
                Stmt::Let { dst, op } => {
                    self.cur_origin = *dst;
                    self.lower_op(*dst, op)?;
                    if let Some(&var) = self.lanes.var_scatter.get(dst) {
                        // the load writes the variable's register directly (its set_var then finds the value there)
                        if let (Some(&r), Some(&rv)) = (self.val.get(dst), self.vars.get(var.0 as usize)) {
                            if rv != u32::MAX && self.mir.vreg_class(rv) == RClass::V1 && self.mir.vreg_class(r) == RClass::V1 && !self.mir.alias.contains_key(&r) && self.vreg_exclusive(r) {
                                let blk = &mut self.mir.blocks[self.cur];
                                if let Some(k) = blk.insts.iter().rposition(|i| i.dst == Some(r)) {
                                    if !blk.insts[k + 1..].iter().any(|i| i.uses().contains(&r)) {
                                        blk.insts[k].dst = Some(rv);
                                        let (cr, cv) = (self.mir.canon(r), self.mir.canon(rv));
                                        for p in self.pending_lds.iter_mut().chain(self.pending_vmem.iter_mut()) {
                                            if *p == cr {
                                                *p = cv;
                                            }
                                        }
                                        self.val.insert(*dst, rv);
                                    }
                                }
                            }
                        }
                    }
                    if let Some(&(cat, off)) = self.lanes.load_cat.get(dst) {
                        if let Some(&r) = self.val.get(dst) {
                            let cls = self.mir.vreg_class(r);
                            let total: u8 = match self.defs.get(&cat) {
                                Some(Op::FragCat { dwords, .. }) => *dwords,
                                _ => 0,
                            };
                            let tcls = match total {
                                4 => RClass::V4,
                                8 => RClass::V8,
                                _ => RClass::V16,
                            };
                            let tup = match self.cat_tuple.get(&cat) {
                                Some(&(t0, _)) => t0,
                                None => {
                                    let t0 = self.new_vreg(tcls);
                                    self.cat_tuple.insert(cat, (t0, 0));
                                    t0
                                }
                            };
                            if self.retarget_def(r, tup, off, cls) {
                                let a = self.alias_vreg(tup, off, cls);
                                self.val.insert(*dst, a);
                                if let Some(e) = self.cat_tuple.get_mut(&cat) {
                                    e.1 += 1;
                                }
                            }
                        }
                    }
                    if let Some(&(g, o)) = self.lanes.scatter.get(dst) {
                        if let Some(&r) = self.val.get(dst) {
                            let cls = self.mir.vreg_class(r);
                            let tup = self.lane_group_reg(g);
                            let ok = self.retarget_def(r, tup, o, cls);
                            if std::env::var("AMDC_LANES_DEBUG").is_ok() && !ok { eprintln!("scatter v{} -> group {g} lane {o}: retarget refused (r{r} {:?}, exclusive {}, alias {}, def {:?})", dst, cls, self.vreg_exclusive(r), self.mir.alias.contains_key(&r), self.mir.blocks[self.cur].insts.iter().rev().find(|i| i.dst == Some(r)).map(|i| i.op)); }
                            if ok {
                                let v = if o == 0 && cls == self.mir.vreg_class(tup) { tup } else { self.sub_alias(tup, o, cls) };
                                self.val.insert(*dst, v);
                            }
                        }
                    }
                    if self.view_copy.contains(dst) {
                        // SSA semantics for a view of a loop variable used after the variable is written: snapshot it now
                        let r = *self.val.get(dst).ok_or("view not lowered")?;
                        let c = self.new_vreg(self.mir.vreg_class(r));
                        self.touch(&[Src::Reg(r)]);
                        if self.mir.vreg_class(r) == RClass::S1 {
                            self.push(MInst::new(MOp::SMovB32).def(c).srcreg(r));
                        } else {
                            self.copy_reg(c, r)?;
                        }
                        self.val.insert(*dst, c);
                    }
                }
                Stmt::StoreU16 { base, byte_off, value } => {
                    let b = self.as_v2(*base)?;
                    let v = self.as_v1(*value)?;
                    self.touch(&[Src::Reg(v)]);
                    self.push(
                        MInst::new(MOp::GlobalStoreU16)
                            .srcreg(b)
                            .srcreg(v)
                            .imm(*byte_off as i64),
                    );
                }
                Stmt::StoreF32 { base, byte_off, value } => {
                    let b = self.as_v2(*base)?;
                    let v = self.as_v1(*value)?;
                    self.touch(&[Src::Reg(v)]);
                    self.push(
                        MInst::new(MOp::GlobalStoreF32)
                            .srcreg(b)
                            .srcreg(v)
                            .imm(*byte_off as i64),
                    );
                }
                Stmt::StoreF32Wt { base, byte_off, value } => {
                    let b = self.as_v2(*base)?;
                    let v = self.as_v1(*value)?;
                    self.touch(&[Src::Reg(v)]);
                    self.push(MInst::new(MOp::GlobalStoreF32Sc1).srcreg(b).srcreg(v).imm(*byte_off as i64));
                }
                Stmt::FenceRelease { wb } => {
                    // everything issued so far must be complete (stores acknowledged) before the L2 write-back and before the releasing atomic
                    self.push(MInst::new(MOp::SWaitVm).imm(0));
                    self.push(MInst::new(MOp::SWaitLgkm).imm(0));
                    if *wb {
                        self.push(MInst::new(MOp::BufferWbl2));
                        self.push(MInst::new(MOp::SWaitVm).imm(0));
                    }
                    self.pending_vmem.clear();
                    self.pending_lds.clear();
                    self.pending_smem.clear();
                }
                Stmt::FenceAcquire { inv } => {
                    // the ticket (atomic result) must have returned; then drop stale cache lines before the loads that follow
                    self.push(MInst::new(MOp::SWaitVm).imm(0));
                    self.pending_vmem.clear();
                    if *inv {
                        self.push(MInst::new(MOp::BufferInv));
                        // BUFFER_INV returns an ACK through VM_CNT: wait for it before the first coherent load (strict full sequence)
                        self.push(MInst::new(MOp::SWaitVm).imm(0));
                    }
                }
                Stmt::FenceSystem { wb, inv } => {
                    self.push(MInst::new(MOp::SWaitVm).imm(0));
                    if *wb {
                        self.push(MInst::new(MOp::SWaitLgkm).imm(0));
                        self.push(MInst::new(MOp::BufferWbl2Sys));
                        self.push(MInst::new(MOp::SWaitVm).imm(0));
                    }
                    if *inv {
                        self.push(MInst::new(MOp::BufferInvSys));
                        self.push(MInst::new(MOp::SWaitVm).imm(0));
                    }
                    self.pending_vmem.clear();
                    if *wb {
                        self.pending_lds.clear();
                        self.pending_smem.clear();
                    }
                }
                Stmt::BufferStore { rsrc, voff, soff, imm, dwords, value } => {
                    let (rr, vs, ss) = self.buffer_operands(*rsrc, *voff, *soff)?;
                    let (v, mop) = match dwords {
                        1 => (self.as_v1(*value)?, MOp::BufferStoreDwordX1),
                        2 => (self.as_v2(*value)?, MOp::BufferStoreDwordX2),
                        _ => (self.as_v4(*value)?, MOp::BufferStoreDwordX4),
                    };
                    self.touch(&[Src::Reg(v)]);
                    self.push(MInst::new(mop).srcreg(v).srcreg(rr).src(vs).src(ss).imm(*imm as i64));
                }
                Stmt::BufferLoadLds { rsrc, voff, soff, lds_addr, imm, dwords } => {
                    let (rr, vs, ss) = self.buffer_operands(*rsrc, *voff, *soff)?;
                    // exact mode: the DMA uses the M0 the author set (`set_m0`); `lds_addr` stays for the verifier only, so no readfirstlane /
                    // copy is formed for it (the operand slot keeps an SGPR the instruction already reads; it is never printed)
                    let m0 = if self.exact {
                        match self.sgpr_src(*lds_addr) {
                            Some(s) => s,
                            None => rr,
                        }
                    } else {
                        self.m0_source(*lds_addr)?
                    };
                    let mop = if *dwords == 4 { MOp::BufferLoadDwordX4Lds } else { MOp::BufferLoadDwordX1Lds };
                    self.push(MInst::new(mop).srcreg(rr).src(vs).src(ss).srcreg(m0).imm(*imm as i64));
                }
                Stmt::StoreF32x2 { base, byte_off, value } => {
                    let b = self.as_v2(*base)?;
                    let v = self.as_v2(*value)?;
                    self.touch(&[Src::Reg(v)]);
                    self.push(
                        MInst::new(MOp::GlobalStoreF32x2)
                            .srcreg(b)
                            .srcreg(v)
                            .imm(*byte_off as i64),
                    );
                }
                Stmt::StoreF32x4 { base, byte_off, value } => {
                    let b = self.as_v2(*base)?;
                    let v = self.as_v4(*value)?;
                    self.touch(&[Src::Reg(v)]);
                    self.push(
                        MInst::new(MOp::GlobalStoreF32x4)
                            .srcreg(b)
                            .srcreg(v)
                            .imm(*byte_off as i64),
                    );
                }
                Stmt::SetVar { var, value } => {
                    let dst = self.vars[var.0 as usize];
                    let class = self.mir.vreg_class(dst);
                    // (lane tuples: the value was produced in the variable's own register - nothing to copy, nothing to wait for)
                    if let Opnd::Val(v) = value {
                        if !self.lane_tuple.is_empty() && self.val.get(v) == Some(&dst) {
                            return Ok(());
                        }
                    }
                    // a pointer (S2) / descriptor (S4) variable: dword moves (none when the value is pinned at the variable's registers)
                    if matches!(class, RClass::S2 | RClass::S4) {
                        let src = match value {
                            Opnd::Val(v) => *self.val.get(v).ok_or_else(|| format!("value v{v} not lowered"))?,
                            Opnd::Var(w) => *self.vars.get(w.0 as usize).ok_or("variable not lowered")?,
                            _ => return Err("a pointer / descriptor variable is set from a value".to_string()),
                        };
                        if self.mir.vreg_class(src) != class {
                            return Err(format!("set_var: a {class:?} variable set from a {:?} value", self.mir.vreg_class(src)));
                        }
                        self.touch(&[Src::Reg(src)]);
                        for k in 0..class.dwords() as u8 {
                            let (d, s) = (self.sub_alias(dst, k, RClass::S1), self.sub_alias(src, k, RClass::S1));
                            self.push(MInst::new(MOp::SMovB32).def(d).srcreg(s));
                        }
                        return Ok(());
                    }
                    if class == RClass::S1 {
                        let s = self.s_operand(*value)?;
                        if let Src::Reg(x) = s {
                            self.touch(&[Src::Reg(x)]);
                        }
                        self.push(MInst::new(MOp::SMovB32).def(dst).src(s));
                        return Ok(());
                    }
                    if class == RClass::V16 && opt_on("zeroinit") && matches!(value, Opnd::Val(v) if matches!(self.defs.get(v), Some(Op::FragZero { ty: DType::Frag16 }))) {
                        // zero accumulator: zero the variable's own register instead of building a zero tuple and copying it
                        let zero = self.const_vreg(0);
                        for i in 0..16 {
                            self.push(MInst::new(MOp::VWriteSub).def(dst).srcreg(zero).imm(i as i64));
                        }
                        return Ok(());
                    }
                    // in-place reload: set_var(var, load_lds(..)) where the load is the value's only use and nothing reads the variable after the load
                    // was issued - the ds_read writes the variable's own registers (no copy, no second fragment; the AGPR pipelining pattern)
                    // (`phicoalesce`, opt-in token or AMDC_PHI_COALESCE=1: also a V1 / V2 / V16 variable, e.g. the loop-carried fragment sets of the
                    // vendor-shaped loop, loaded at the last step of a back edge by `frag_cat`s of LDS reads: the reads write the variable's registers,
                    // no copy at the back edge; the same check: nothing reads or writes the variable after the first of those reads)
                    if matches!(class, RClass::V4 | RClass::V8) || (phi_coalesce() && matches!(class, RClass::V1 | RClass::V2 | RClass::V16)) {
                        if let Opnd::Val(v) = value {
                            if self.use_counts.get(v).copied() == Some(1) && self.try_coalesce_lds_reload(*v, dst) {
                                return Ok(());
                            }
                            if std::env::var("AMDC_COALESCE_DEBUG").map_or(false, |v| !v.is_empty()) {
                                eprintln!("set_var(v{v}): not in place (uses {:?}, def {:?})", self.use_counts.get(v), self.defs.get(v).map(|o| format!("{o:?}").chars().take(40).collect::<String>()));
                            }
                        }
                    }
                    // gfx1250 accumulate in place: set_var(acc, wmma(.., acc)) where the matrix op's result is used only here, was produced in this
                    // block, and nothing after it reads the variable: the matrix op writes the variable's registers (D = C), no loop-carried copy
                    if crate::target::cur().name == "gfx1250" && matches!(class, RClass::V8 | RClass::V16) {
                        if let Opnd::Val(v) = value {
                            if self.use_counts.get(v).copied() == Some(1) && self.wmma_in_place(*v, dst) {
                                return Ok(());
                            }
                        }
                    }
                    let src = match class {
                        RClass::V1 => self.as_v1(*value)?,
                        RClass::V2 => self.as_v2(*value)?,
                        RClass::V4 => self.as_v4(*value)?,
                        RClass::V8 => self.as_v8(*value)?,
                        RClass::V16 => self.as_v16(*value)?,
                        other => return Err(format!("loop variable class {other:?} is not supported")),
                    };
                    self.touch(&[Src::Reg(src)]);
                    self.copy_reg(dst, src)?;
                }
                Stmt::VarScaleF32 { var, scalar } => {
                    let v = *self.vars.get(var.0 as usize).ok_or("var not lowered")?;
                    let s = self.as_v1(*scalar)?;
                    self.touch(&[Src::Reg(v), Src::Reg(s)]);
                    for i in 0..16u8 {
                        let a = self.alias_vreg(v, i, RClass::V1);
                        self.push(MInst::new(MOp::VMulF32).def(a).srcreg(a).srcreg(s));
                    }
                }
                Stmt::VarSetLane { var, index, value } => {
                    let v = *self.vars.get(var.0 as usize).ok_or("var not lowered")?;
                    let a = self.sub_alias(v, *index, RClass::V1);
                    // the producer writes the variable's dword directly when the value has no other use and was computed in this block
                    let mut done = false;
                    if let Opnd::Val(x) = value {
                        let is_const = matches!(self.defs.get(x), Some(Op::ConstI32(_) | Op::ConstF32(_)));
                        if let (false, Some(1), Some(&r)) = (is_const, self.exact_uses.get(x).copied(), self.val.get(x)) {
                            let cur = self.cur;
                            let plain = self.mir.vreg_class(r) == RClass::V1 && !self.mir.alias.contains_key(&r) && !self.mir.alias.values().any(|(t, _)| *t == r);
                            let def_here = self.mir.blocks[cur].insts.iter().any(|i| i.dst == Some(r))
                                && self.mir.blocks[cur].insts.iter().filter(|i| i.dst == Some(r)).all(|i| { let at = crate::op_attrs::attrs(i.op); at.mem.is_none() && !at.smem })
                                && !self.consts.values().any(|q| *q == r)
                                && !self.converted.values().any(|q| *q == r);
                            let elsewhere = self.mir.blocks.iter().enumerate().any(|(bi, b)| bi != cur && b.insts.iter().any(|i| i.dst == Some(r) || i.srcs.iter().any(|s| matches!(s, Src::Reg(q) if *q == r))));
                            if plain && def_here && !elsewhere {
                                for i in self.mir.blocks[cur].insts.iter_mut() {
                                    if i.dst == Some(r) {
                                        i.dst = Some(a);
                                    }
                                    for s in i.srcs.iter_mut() {
                                        if let Src::Reg(q) = s {
                                            if *q == r {
                                                *q = a;
                                            }
                                        }
                                    }
                                }
                                self.touch(&[Src::Reg(v)]);
                                done = true;
                            }
                        }
                    }
                    if !done {
                        let s = self.as_v1(*value)?;
                        self.touch(&[Src::Reg(v), Src::Reg(s)]);
                        self.push(MInst::new(MOp::VMovB32).def(a).srcreg(s));
                    }
                }
                Stmt::VarScaleLane { var, index, scalar } => {
                    let v = *self.vars.get(var.0 as usize).ok_or("var not lowered")?;
                    let s = self.as_v1(*scalar)?;
                    self.touch(&[Src::Reg(v), Src::Reg(s)]);
                    let a = self.sub_alias(v, *index, RClass::V1);
                    self.push(MInst::new(MOp::VMulF32).def(a).srcreg(a).srcreg(s));
                }
                Stmt::VarAddPk { var, pair } => {
                    let v = *self.vars.get(var.0 as usize).ok_or("var not lowered")?;
                    let p = self.as_v2(*pair)?;
                    self.touch(&[Src::Reg(v), Src::Reg(p)]);
                    for i in 0..8u8 {
                        let a = self.sub_alias(v, 2 * i, RClass::V2);
                        self.push(MInst::new(MOp::VPkAddF32).def(a).srcreg(a).srcreg(p));
                    }
                }
                Stmt::VarMfmaF16Z { var, a, b } => {
                    let v = *self.vars.get(var.0 as usize).ok_or("var not lowered")?;
                    let ra = self.as_v2(*a)?;
                    let rb = self.as_v2(*b)?;
                    self.push(MInst::new(MOp::VMfma32x32x8F16Z).def(v).srcreg(ra).srcreg(rb));
                }
                Stmt::VarPkFma { var, start, t, s } => {
                    let v = *self.vars.get(var.0 as usize).ok_or("var not lowered")?;
                    let rt = match t {
                        Opnd::Val(x) => *self.val.get(x).ok_or("value not lowered")?,
                        Opnd::Var(x) => *self.vars.get(x.0 as usize).ok_or("var not lowered")?,
                        _ => return Err("var_pk_fma: t must be a fragment".into()),
                    };
                    let rs = self.as_v2(*s)?;
                    self.touch(&[Src::Reg(v), Src::Reg(rt), Src::Reg(rs)]);
                    let w = self.mir.vreg_class(rt).dwords() as u8;
                    for i in 0..w / 2 {
                        let acc = self.sub_alias(v, start + 2 * i, RClass::V2);
                        let tp = if w == 2 { rt } else { self.sub_alias(rt, 2 * i, RClass::V2) };
                        self.push(MInst::new(MOp::VPkFmaF32).def(acc).srcreg(tp).srcreg(rs).srcreg(acc));
                    }
                }
                Stmt::WaitLdsWrites => {
                    self.push(MInst::new(MOp::SWaitLdsWrites));
                }
                Stmt::VarPkMul { var, start, s } => {
                    let v = *self.vars.get(var.0 as usize).ok_or("var not lowered")?;
                    let rs = self.as_v2(*s)?;
                    self.touch(&[Src::Reg(v), Src::Reg(rs)]);
                    let acc = if self.mir.vreg_class(v).dwords() == 2 { v } else { self.sub_alias(v, *start, RClass::V2) };
                    self.push(MInst::new(MOp::VPkMulF32).def(acc).srcreg(acc).srcreg(rs));
                }
                Stmt::VarScalePk { var, pair } => {
                    let v = *self.vars.get(var.0 as usize).ok_or("var not lowered")?;
                    let p = self.as_v2(*pair)?;
                    self.touch(&[Src::Reg(v), Src::Reg(p)]);
                    for i in 0..8u8 {
                        let a = self.sub_alias(v, 2 * i, RClass::V2);
                        self.push(MInst::new(MOp::VPkMulF32).def(a).srcreg(a).srcreg(p));
                    }
                }
                Stmt::VarMfmaFp8Z { var, a, b } => {
                    let v = *self.vars.get(var.0 as usize).ok_or("var not lowered")?;
                    let ra = self.as_v8(*a)?;
                    let rb = self.as_v8(*b)?;
                    self.push(MInst::new(MOp::VMfma32x32x64Fp8Z).def(v).srcreg(ra).srcreg(rb));
                }
                Stmt::VarMfmaFp8C { var, a, b, c } => {
                    let v = *self.vars.get(var.0 as usize).ok_or("var not lowered")?;
                    let ra = self.as_v8(*a)?;
                    let rb = self.as_v8(*b)?;
                    let rc = self.as_v16(*c)?;
                    self.push(MInst::new(MOp::VMfma32x32x64Fp8).def(v).srcreg(ra).srcreg(rb).srcreg(rc));
                }
                Stmt::VarMfmaFp8 { var, a, b } => {
                    let v = *self.vars.get(var.0 as usize).ok_or("var not lowered")?;
                    let ra = self.as_v8(*a)?;
                    let rb = self.as_v8(*b)?;
                    self.push(MInst::new(MOp::VMfma32x32x64Fp8).def(v).srcreg(ra).srcreg(rb).srcreg(v));
                }
                Stmt::VarMfmaScaleC { var, a, b, c, scale_a, scale_b } => {
                    let v = *self.vars.get(var.0 as usize).ok_or("var not lowered")?;
                    let ra = self.as_v8(*a)?;
                    let rb = self.as_v8(*b)?;
                    let rc = self.as_v16(*c)?;
                    let sa = self.as_v1(*scale_a)?;
                    let sb = self.as_v1(*scale_b)?;
                    self.push(MInst::new(MOp::VMfmaScale32x32x64Fp8).def(v).srcreg(ra).srcreg(rb).srcreg(rc).srcreg(sa).srcreg(sb));
                }
                Stmt::VarMfmaScale { var, a, b, scale_a, scale_b, opsel } => {
                    let v = *self.vars.get(var.0 as usize).ok_or("var not lowered")?;
                    let ra = self.as_v8(*a)?;
                    let rb = self.as_v8(*b)?;
                    let sa = self.as_v1(*scale_a)?;
                    let sb = self.as_v1(*scale_b)?;
                    self.push(
                        MInst::new(MOp::VMfmaScale32x32x64Fp8)
                            .def(v)
                            .srcreg(ra)
                            .srcreg(rb)
                            .srcreg(v)
                            .srcreg(sa)
                            .srcreg(sb)
                            .imm(*opsel as i64),
                    );
                }
                Stmt::VarMfmaScale16 { var, a, b, scale_a, scale_b, opsel } => {
                    let v = *self.vars.get(var.0 as usize).ok_or("var not lowered")?;
                    let ra = self.as_v8(*a)?;
                    let rb = self.as_v8(*b)?;
                    let sa = self.as_v1(*scale_a)?;
                    let sb = self.as_v1(*scale_b)?;
                    self.push(MInst::new(MOp::VMfmaScale16x16x128Fp8).def(v).srcreg(ra).srcreg(rb).srcreg(v).srcreg(sa).srcreg(sb).imm(*opsel as i64));
                }
                Stmt::VarSmfmac { var, a, b, idx } => {
                    let v = *self.vars.get(var.0 as usize).ok_or("var not lowered")?;
                    let ra = self.as_v4(*a)?;
                    let rb = self.as_v8(*b)?;
                    let ri = self.as_v1(*idx)?;
                    // C is the destination in place; it is also listed as the 4th (hazard-visible) source
                    self.push(MInst::new(MOp::VSmfmac16x16x128Fp8).def(v).srcreg(ra).srcreg(rb).srcreg(ri).srcreg(v));
                }
                Stmt::VarAsm { var, block, inputs } => {
                    let v = *self.vars.get(var.0 as usize).ok_or("var not lowered")?;
                    self.lower_asm(None, block, inputs, &[v])?;
                }
                Stmt::VarAsmN { vars, block, inputs } => {
                    let regs: Vec<VReg> = vars.iter().map(|v| self.vars.get(v.0 as usize).copied().ok_or("var not lowered")).collect::<Result<_, _>>()?;
                    self.lower_asm(None, block, inputs, &regs)?;
                }
                Stmt::BeginLoop { vars, init } => {
                    self.alloc_vars(f, vars, init)?;
                    self.flush_pending();
                    self.scope_snaps.push((self.consts.clone(), self.converted.clone()));
                    self.consts.clear();
                    self.converted.clear();
                    let header = self.fresh_label();
                    let exit = self.fresh_label();
                    self.set_term(Term::Goto(header));
                    self.start_block(header);
                    self.break_stack.push((exit, header));
                }
                Stmt::BreakIf { cond } if self.place_conds.contains(cond) => {
                    // E5: a loop exit with its own body: inside `if c` (placed out of line) `break_if(c)` always leaves the loop, so the
                    // body ends in one jump to the loop exit (no second conditional branch)
                    let (exit, _) = *self.break_stack.last().ok_or("break outside loop")?;
                    self.flush_pending();
                    self.set_term(Term::Goto(exit));
                    let dead = self.fresh_label();
                    self.start_block(dead);
                }
                Stmt::BreakIf { cond } => {
                    let (exit, _) = *self.break_stack.last().ok_or("break outside loop")?;
                    self.flush_pending();
                    let (on, srcs) = self.lower_condition(*cond, false)?;
                    self.touch(&srcs);
                    let fall = self.fresh_label();
                    self.set_term(Term::CondGoto { on, target: exit, fall });
                    self.start_block(fall);
                }
                Stmt::EndLoop => {
                    let (exit, header) = self.break_stack.pop().ok_or("endloop without loop")?;
                    self.flush_pending();
                    if let Some((c, v)) = self.scope_snaps.pop() {
                        self.consts = c;
                        self.converted = v;
                    }
                    let latch = self.mir.blocks[self.cur].label;
                    self.mir.loops.push((header, latch));
                    self.set_term(Term::Goto(header));
                    self.start_block(exit);
                }
                Stmt::BeginIf { cond } => {
                    // Outstanding loads stay pending across the if (a prefetch must not be drained at
                    // every branch): the sets are restored/compared at else/endif, which drain
                    // conservatively whenever a branch changed them.
                    self.scope_snaps.push((self.consts.clone(), self.converted.clone()));
                    let (on, srcs) = self.lower_condition(*cond, false)?;
                    self.touch(&srcs);
                    self.if_snaps.push(((self.pending_vmem.clone(), self.pending_smem.clone(), self.pending_lds.clone()), false));
                    let then_l = self.fresh_label();
                    let else_l = self.fresh_label();
                    let end_l = self.fresh_label();
                    self.set_term(Term::CondGoto { on, target: then_l, fall: else_l });
                    let cold = std::mem::take(&mut self.next_if_cold);
                    self.cold_ifs.push(cold);
                    if cold {
                        self.cold_depth += 1;
                    }
                    let place = self.next_if_place.take();
                    self.place_ifs.push(place);
                    if let Some(p) = place {
                        self.place_active.push(p);
                        self.place_conds.push(*cond);
                    }
                    self.start_block(then_l);
                    self.if_stack.push((else_l, end_l));
                }
                Stmt::Else => {
                    {
                        let cur = (self.pending_vmem.clone(), self.pending_smem.clone(), self.pending_lds.clone());
                        let (snap, dirty) = {
                            let e = self.if_snaps.last_mut().ok_or("else without if")?;
                            if cur != e.0 {
                                e.1 = true;
                            }
                            (e.0.clone(), e.1)
                        };
                        if dirty {
                            // the then-path drains everything; the else path starts from the entry state
                            self.flush_pending();
                        }
                        self.pending_vmem = snap.0;
                        self.pending_smem = snap.1;
                        self.pending_lds = snap.2;
                    }
                    if let Some((else_l, _)) = self.if_stack.last() {
                        self.else_started.insert(*else_l);
                    }
                    if let Some((c, v)) = self.scope_snaps.last() {
                        self.consts = c.clone();
                        self.converted = v.clone();
                    }
                    let (else_l, end_l) = *self.if_stack.last().ok_or("else without if")?;
                    self.set_term(Term::Goto(end_l));
                    // the cold part of a hinted if is its then-branch only
                    if let Some(c) = self.cold_ifs.last_mut() {
                        if std::mem::take(c) {
                            self.cold_depth -= 1;
                        }
                    }
                    // so is the out-of-line part of a placed if
                    if let Some(p) = self.place_ifs.last_mut() {
                        if p.take().is_some() {
                            self.place_active.pop();
                            self.place_conds.pop();
                        }
                    }
                    self.start_block(else_l);
                }
                Stmt::StoreLdsB128 { addr, value } => {
                    let (a, off) = self.lds_addr(*addr)?;
                    let v = self.as_v4(*value)?;
                    self.push(MInst::new(MOp::LdsWriteB128).srcreg(a).srcreg(v).imm(off));
                }
                Stmt::VarMfma { var, kind, a, b, scale: Some(s), zero } if kind.scaled => {
                    let v = *self.vars.get(var.0 as usize).ok_or("var not lowered")?;
                    let (mop, zmop, imm) = scaled_mfma_mop(*kind, s.opsel)?;
                    let ra = self.mma_operand(*kind, kind.a, *a)?;
                    let rb = self.mma_operand(*kind, kind.b, *b)?;
                    let sa = self.as_v1(s.sa)?;
                    let sb = self.as_v1(s.sb)?;
                    self.touch(&[Src::Reg(sa), Src::Reg(sb)]);
                    if *zero {
                        self.push(MInst::new(zmop).def(v).srcreg(ra).srcreg(rb).srcreg(sa).srcreg(sb).imm(imm));
                    } else {
                        self.push(MInst::new(mop).def(v).srcreg(ra).srcreg(rb).srcreg(v).srcreg(sa).srcreg(sb).imm(imm));
                    }
                }
                Stmt::VarMfma { var, kind, a, b, scale: _, zero } => {
                    let v = *self.vars.get(var.0 as usize).ok_or("var not lowered")?;
                    let (mop, zmop, imm) = match plain_f8f6f4_mop(*kind) {
                        Some(x) => x,
                        None => {
                            let (m, z) = mfma_mop(*kind)?;
                            (m, z, 0)
                        }
                    };
                    let ra = self.mma_operand(*kind, kind.a, *a)?;
                    let rb = self.mma_operand(*kind, kind.b, *b)?;
                    if *zero {
                        self.push(MInst::new(zmop).def(v).srcreg(ra).srcreg(rb).imm(imm));
                    } else {
                        self.push(MInst::new(mop).def(v).srcreg(ra).srcreg(rb).srcreg(v).imm(imm));
                    }
                }
                Stmt::AtomicLdsNoRet { op, addr, value } => {
                    let (a, off) = self.lds_addr(*addr)?;
                    let v = self.as_v1(*value)?;
                    self.touch(&[Src::Reg(v)]);
                    self.push(MInst::new(lds_atomic_mop(*op, false)).srcreg(a).srcreg(v).imm(off));
                }
                Stmt::BufferAtomicNoRet { op, rsrc, voff, soff, imm, value } => {
                    use amdgpu_dsl::AtomicOp as A;
                    let (rr, vs, ss) = self.buffer_operands(*rsrc, *voff, *soff)?;
                    let v = self.as_v1(*value)?;
                    self.touch(&[Src::Reg(v)]);
                    let mop = match op {
                        A::AddU32 => MOp::BufferAtomicAddU32,
                        A::AddF32 => MOp::BufferAtomicAddF32,
                        A::PkAddBf16 => MOp::BufferAtomicPkAddBf16,
                        A::PkAddF16 => MOp::BufferAtomicPkAddF16,
                        o => return Err(format!("buffer atomic {o:?} is not supported")),
                    };
                    self.push(MInst::new(mop).srcreg(v).srcreg(rr).src(vs).src(ss).imm(*imm as i64));
                }
                Stmt::AtomicGlobalNoRet { op, base, byte_off, value } => {
                    let rb = self.as_v2(*base)?;
                    let v = self.as_v1(*value)?;
                    self.touch(&[Src::Reg(v)]);
                    self.push(MInst::new(global_atomic_mop(*op, false)).srcreg(rb).srcreg(v).imm(*byte_off as i64));
                }
                Stmt::StoreGlobalN { base, byte_off, value, ty, hi, cache } => {
                    let b = self.as_v2(*base)?;
                    let (v, mop) = self.store_value(*value, *ty, *hi, global_store_mop)?;
                    self.touch(&[Src::Reg(v)]);
                    self.push(MInst::new(mop).srcreg(b).srcreg(v).imm(*byte_off as i64).cpol(cache.bits()));
                }
                Stmt::BufferStoreN { rsrc, voff, soff, imm, value, ty, hi, cache } => {
                    let (rr, vs, ss) = self.buffer_operands(*rsrc, *voff, *soff)?;
                    let (v, mop) = self.store_value(*value, *ty, *hi, buffer_store_mop)?;
                    self.touch(&[Src::Reg(v)]);
                    self.push(MInst::new(mop).srcreg(v).srcreg(rr).src(vs).src(ss).imm(*imm as i64).cpol(cache.bits()));
                }
                Stmt::StoreLdsN { addr, value, ty, hi } => {
                    let (a, off) = self.lds_addr(*addr)?;
                    let (v, mop) = self.store_value(*value, *ty, *hi, lds_store_mop)?;
                    self.touch(&[Src::Reg(v)]);
                    self.push(MInst::new(mop).srcreg(a).srcreg(v).imm(off));
                }
                Stmt::StoreLds2 { addr, v0, v1, off0, off1, b64, st64 } => {
                    let (a, imm) = self.lds2_addr(*addr, *off0, *off1, *b64, *st64)?;
                    let (r0, r1) = if *b64 { (self.as_v2(*v0)?, self.as_v2(*v1)?) } else { (self.as_v1(*v0)?, self.as_v1(*v1)?) };
                    self.touch(&[Src::Reg(r0), Src::Reg(r1)]);
                    let mop = match (b64, st64) {
                        (false, false) => MOp::LdsWrite2B32,
                        (true, false) => MOp::LdsWrite2B64,
                        (false, true) => MOp::LdsWrite2St64B32,
                        (true, true) => MOp::LdsWrite2St64B64,
                    };
                    self.push(MInst::new(mop).srcreg(a).srcreg(r0).srcreg(r1).imm(imm));
                }
                Stmt::StoreLdsB64 { addr, value } => {
                    let (a, off) = self.lds_addr(*addr)?;
                    let v = self.as_v2(*value)?;
                    self.push(MInst::new(MOp::LdsWriteB64).srcreg(a).srcreg(v).imm(off));
                }
                Stmt::StoreLdsB32 { addr, value } => {
                    let (a, off) = self.lds_addr(*addr)?;
                    let v = self.as_v1(*value)?;
                    self.touch(&[Src::Reg(v)]);
                    self.push(MInst::new(MOp::LdsWriteB32).srcreg(a).srcreg(v).imm(off));
                }
                Stmt::WaitLds { count } => {
                    self.push(MInst::new(MOp::SWaitLgkm).imm(*count as i64));
                }
                Stmt::Assume { .. } | Stmt::TileProduce { .. } | Stmt::TileConsume { .. } | Stmt::TileEnd => {} // contract markers for gpu_verify: no code
                // stages and weave regions: no code; the instructions lowered inside are tagged with the region (register planning)
                Stmt::StageBegin { name, .. } | Stmt::RegionMark { name, begin: true } => {
                    let parent = self.region_stack.last().copied().unwrap_or(0);
                    self.mir.reg_hints.regions.push((name.clone(), parent));
                    let id = self.mir.reg_hints.regions.len() as u16;
                    self.region_stack.push(id);
                }
                Stmt::StageEnd | Stmt::RegionMark { begin: false, .. } => {
                    self.region_stack.pop();
                }
                Stmt::BranchHint { unlikely } => self.next_if_cold = *unlikely,
            Stmt::BranchPlace { anchor } => {
                let n = self.anchor_ids.len() as u32;
                let id = *self.anchor_ids.entry(anchor.clone()).or_insert(n);
                self.next_if_place = Some(id);
            }
            Stmt::LayoutKey { key } => {
                if !self.exact {
                    return Err("a layout key outside exact mode".into());
                }
                // a block boundary: the author's block `key` (a goto's target has its label already)
                let l = self.key_label(*key);
                self.set_term(Term::Goto(l));
                self.start_block(l);
                self.mir.reg_hints.layout_keys.push((l, *key));
                // the block may have several entries (gotos): no lowering cache of one path holds on another
                self.converted.clear();
            }
            Stmt::AuthorWords { words } => {
                if !self.exact {
                    return Err("author words outside exact mode".into());
                }
                // (several in a row: the next statement's instructions take them in order; dropped when the encoding is released)
                if !crate::exact::release::released(crate::exact::release::ENCODING) {
                    self.author_words.push_back(words.clone().into_boxed_slice());
                }
            }
            Stmt::GotoIf { cond, key } => {
                if !self.exact {
                    return Err("a goto outside exact mode".into());
                }
                let (on, srcs) = self.lower_condition(*cond, false)?;
                self.touch(&srcs);
                let target = self.key_label(*key);
                let fall = self.fresh_label();
                self.set_term(Term::CondGoto { on, target, fall });
                self.start_block(fall);
            }
            Stmt::Goto { key } => {
                if !self.exact {
                    return Err("a goto outside exact mode".into());
                }
                let target = self.key_label(*key);
                self.set_term(Term::Goto(target));
                let lbl = self.mir.blocks[self.cur].label;
                self.mir.reg_hints.author_branches.push(lbl);
                // the code up to the next layout key is reached by a goto only (or not at all)
                let dead = self.fresh_label();
                self.start_block(dead);
            }
            Stmt::LayoutAnchor { name } => {
                // a block boundary (no instruction: the edge falls through) where the anchored out-of-line branches are laid out
                let n = self.anchor_ids.len() as u32;
                let id = *self.anchor_ids.entry(name.clone()).or_insert(n);
                let l = self.fresh_label();
                self.set_term(Term::Goto(l));
                self.start_block(l);
                self.mir.blocks[self.cur].anchor = Some(id);
            }
            Stmt::DeclareVars { vars, init } => self.alloc_vars(f, vars, init)?,
                Stmt::UnitMark { id, begin } => {
                    if *begin {
                        self.unit_stack.push(*id);
                    } else {
                        self.unit_stack.pop();
                    }
                    // `unitlocal` (W3 B2, docs/two-weavers.md section 3.2): a unit must not depend on lowering caches filled by another unit
                    // (the back end may reorder units): constants, scalar->vector conversions and readfirstlane results are re-materialised
                    // per unit, including in the snapshots an enclosing if / loop restores later
                    if opt_on("unitlocal") {
                        self.unit_boundary();
                    }
                }
                Stmt::Barrier => {
                    self.push(MInst::new(MOp::SBarrier));
                }
                Stmt::WaitVm { count } => {
                    self.push(MInst::new(MOp::SWaitVm).imm(*count as i64));
                }
                Stmt::WaitTensor { count } => {
                    tdm_target()?;
                    if *count as u32 > 63 {
                        return Err(format!("wait_tensor({count}): exceeds the counter's maximum 63 (a wait that never blocks)"));
                    }
                    self.push(MInst::new(MOp::SWaitTensor).imm(*count as i64));
                }
                // released waits (the replica ladder): the author's REGISTER-dependency waits go (the compiler's wait plan computes those);
                // the memory-protocol waits stay - every tensor-counter wait and the waits right before a barrier / tensor operation (they
                // complete LDS / global traffic another wave or the tensor engine depends on, which no register scoreboard sees)
                // (AMDC_KEEP_AUTHOR_CTR=1, the factor study: the author's COUNTER waits stay too - they count operations, not registers, and
                // the instruction order is the author's; the compiler's plan adds only what the new registers need)
                Stmt::WaitCounter { .. } | Stmt::WaitAlu { .. }
                    if self.exact
                        && crate::exact::release::released(crate::exact::release::WAITS)
                        && !protocol_wait(f, self.cur_stmt as usize - 1)
                        && !(matches!(st, Stmt::WaitCounter { .. }) && crate::env_flags::get(|f| f.keep_author_ctr, || std::env::var("AMDC_KEEP_AUTHOR_CTR").map_or(false, |v| v == "1"))) => {}
                // (the author's scheduling mode stays the kernel's: mode 2 through the compiler's own mode-2 plan and its prologue write)
                Stmt::SetSchedMode { mode } if self.exact && crate::exact::release::released(crate::exact::release::WAITS) => {
                    // the author's mode write stays where the author put it (an exact kernel has no compiler prologue); the compiler's
                    // mode-2 plan then owns the VALU -> memory waits
                    if *mode == 2 {
                        self.mir.mode2 = true;
                    } else if *mode != 0 {
                        return Err(format!("released waits: the author's scheduling mode {mode} (the compiler models 0 and 2)"));
                    }
                    self.push(MInst::new(MOp::SSetSchedMode).imm(*mode as i64));
                }
                Stmt::SetVgprMsb { .. } if self.exact && crate::exact::release::released(crate::exact::release::MSB) => {}
                Stmt::SNop { .. } if self.exact && crate::exact::release::released(crate::exact::release::HAZARDS) => {}
                Stmt::WaitCounter { counter, count } => {
                    tdm_target()?;
                    // the counter's width (load / store / ds / x / async / tensor 6 bits, km 5): a larger immediate never blocks
                    let max: u32 = if (*counter as u8) == 3 { 31 } else { 63 };
                    if *count as u32 > max {
                        return Err(format!("wait_counter({counter:?}, {count}): exceeds the counter's maximum {max} (a wait that never blocks)"));
                    }
                    self.push(MInst::new(MOp::SWaitCtr).imm(((*counter as i64) << 8) | *count as i64));
                }
                Stmt::BarrierSignal { id } => {
                    tdm_target()?;
                    self.push(MInst::new(MOp::SBarrierSignal).imm(*id as i64));
                }
                Stmt::BarrierWait { id } => {
                    tdm_target()?;
                    self.push(MInst::new(MOp::SBarrierWait).imm(*id as i64));
                }
                Stmt::BarrierInit { id, members } => {
                    tdm_target()?;
                    if !(1..=16).contains(id) || *members == 0 || *members > 63 {
                        return Err(format!("barrier_init: named barrier id {id} (1..=16), members {members} (1..=63)"));
                    }
                    self.push(MInst::new(MOp::SBarrierInit).imm(((*members as i64) << 16) | *id as i64));
                }
                Stmt::BarrierJoin { id } => {
                    tdm_target()?;
                    self.push(MInst::new(MOp::SBarrierJoin).imm(*id as i64));
                }
                Stmt::BarrierLeave => {
                    tdm_target()?;
                    self.push(MInst::new(MOp::SBarrierLeave));
                }
                Stmt::ClusterBarrier => {
                    tdm_target()?;
                    let one_wave = if f.workgroup_size <= 32 { 1 } else { 0 };
                    self.push(MInst::new(MOp::SClusterBarrier).imm(one_wave));
                }
                Stmt::SetSchedMode { mode } => {
                    tdm_target()?;
                    if !self.exact {
                        return Err(format!("set_sched_mode({mode}): the scheduling mode is an exact-mode statement (the compiler's own wait insertion models only mode 0; the exact verifier models the relaxed mode)"));
                    }
                    if *mode > 3 {
                        return Err(format!("set_sched_mode({mode}): a 2-bit mode"));
                    }
                    self.push(MInst::new(MOp::SSetSchedMode).imm(*mode as i64));
                }
                Stmt::WaitAlu { imm } => {
                    tdm_target()?;
                    self.push(MInst::new(MOp::SWaitAlu).imm(*imm as i64));
                }
                Stmt::SetVgprMsb { imm } => {
                    tdm_target()?;
                    self.push(MInst::new(MOp::SSetVgprMsb).imm(*imm as i64));
                }
                Stmt::LoadAsyncLds { lds, vaddr, imm } => {
                    tdm_target()?;
                    let (rl, ra) = (self.as_v1(*lds)?, self.as_v2(*vaddr)?);
                    self.touch(&[Src::Reg(rl), Src::Reg(ra)]);
                    let mut inst = MInst::new(MOp::GlobalLoadAsyncLds).srcreg(rl).srcreg(ra).imm(*imm as i64);
                    // `unpin_async` (opt-in): the scheduler may place independent address VALU / SALU work across the async copies; their ordering against
                    // every other memory / fence operation (FenceAttr::Barrier, in-order ASYNCcnt) is the dependence graph's, not the pin's
                    inst.pin = !opt_on("unpin_async");
                    self.push(inst);
                }
                Stmt::StoreAsyncLds { lds, vaddr, imm } => {
                    tdm_target()?;
                    let (rl, ra) = (self.as_v1(*lds)?, self.as_v2(*vaddr)?);
                    self.touch(&[Src::Reg(rl), Src::Reg(ra)]);
                    let mut inst = MInst::new(MOp::GlobalStoreAsyncLds).srcreg(rl).srcreg(ra).imm(*imm as i64);
                    inst.pin = !opt_on("unpin_async");
                    self.push(inst);
                }
                Stmt::ExecFromMask { mask } => {
                    let s = self.s_operand(*mask)?;
                    if let Src::Reg(r) = s {
                        self.touch(&[Src::Reg(r)]);
                    }
                    let mut inst = MInst::new(MOp::SExecFromMask).src(s);
                    inst.pin = true;
                    self.push(inst);
                }
                Stmt::ExecSelect { cond, a, b } => {
                    tdm_target()?;
                    let Opnd::Val(c) = cond else { return Err("exec_select: the condition is a value".into()) };
                    let rc = *self.val.get(c).ok_or("exec_select: condition not lowered")?;
                    let (sa, sb) = (self.s_operand(*a)?, self.s_operand(*b)?);
                    let regs: Vec<Src> = [Src::Reg(rc), sa, sb].into_iter().filter(|x| matches!(x, Src::Reg(_))).collect();
                    self.touch(&regs);
                    let mut inst = MInst::new(MOp::SExecSelect).srcreg(rc).src(sa).src(sb);
                    inst.pin = true;
                    self.push(inst);
                }
                Stmt::Sys { op: amdgpu_dsl::SysOp::VNop, .. } => {
                    tdm_target()?;
                    let mut inst = MInst::new(MOp::VNop);
                    inst.pin = true;
                    self.push(inst);
                }
                Stmt::Sys { op, imm, imm2, reads } => {
                    if !matches!(op, amdgpu_dsl::SysOp::Sleep) {
                        tdm_target()?;
                    }
                    let mut inst = MInst::new(MOp::SSys).imm((*op as i64) | ((*imm as i64 & 0xffff) << 8) | ((*imm2 as i64) << 24));
                    inst.pin = true;
                    for o in reads {
                        // (an instruction prefetch's soffset given as the constant 0: the `null` operand, no register)
                        if matches!(op, amdgpu_dsl::SysOp::PrefetchInst) && matches!(o, Opnd::I32(0)) {
                            continue;
                        }
                        let r = match o {
                            Opnd::Val(v) => *self.val.get(v).ok_or("sys: operand not lowered")?,
                            Opnd::Var(w) => *self.vars.get(w.0 as usize).ok_or("sys: variable not lowered")?,
                            _ => return Err("sys: register operands".into()),
                        };
                        self.touch(&[Src::Reg(r)]);
                        inst = inst.srcreg(r);
                    }
                    self.push(inst);
                    // an instruction prefetch is a scalar-memory request (KMcnt) reading its SGPR operands: with the author's waits released,
                    // wait for it before anything may reuse those registers (the author's own `s_wait_kmcnt 0` follows its prefetches)
                    if matches!(op, amdgpu_dsl::SysOp::PrefetchInst) && crate::exact::release::released(crate::exact::release::WAITS) {
                        let mut w = MInst::new(MOp::SWaitCtr).imm(3 << 8);
                        w.pin = true;
                        self.push(w);
                    }
                }
                Stmt::Raw { text, reads } => {
                    let inst = self.raw_inst(text, reads)?;
                    self.push(inst);
                }
                Stmt::TensorLoadToLds { g0, g1, g2, g3, cpol, raw } | Stmt::TensorStoreFromLds { g0, g1, g2, g3, cpol, raw } => {
                    tdm_target()?;
                    let load = matches!(st, Stmt::TensorLoadToLds { .. });
                    if g2.is_some() != g3.is_some() {
                        return Err("tensor operation: descriptor groups 2 and 3 are both given or both omitted".into());
                    }
                    let mut inst = MInst::new(if load { MOp::TensorLoadToLds } else { MOp::TensorStoreFromLds });
                    for (g, cls) in [(Some(*g0), RClass::S4), (Some(*g1), RClass::S8), (*g2, RClass::S4), (*g3, RClass::S4)] {
                        let Some(g) = g else { continue };
                        let r = match g {
                            Opnd::Val(v) => *self.val.get(&v).ok_or_else(|| format!("value v{v} not lowered"))?,
                            Opnd::Var(w) => *self.vars.get(w.0 as usize).ok_or("variable not lowered")?,
                            _ => return Err("tensor descriptor groups are SGPR tuples".into()),
                        };
                        if self.mir.vreg_class(r) != cls {
                            return Err(format!("tensor descriptor group: {:?} expected, {:?} given", cls, self.mir.vreg_class(r)));
                        }
                        self.touch(&[Src::Reg(r)]);
                        inst = inst.srcreg(r);
                    }
                    let mut imm = (cpol.th as i64 & 7) | ((cpol.scope as i64 & 3) << 3) | ((cpol.nv as i64) << 5);
                    // (a released register assignment: the author's words name the author's registers - encode the typed form instead)
                    let raw = if crate::exact::release::released(crate::exact::release::REGS) { &None } else { raw };
                    if let Some(w) = raw {
                        imm |= RAW_TDM;
                        for x in w {
                            inst = inst.src(Src::Imm(*x as i64));
                        }
                    }
                    self.push(inst.imm(imm));
                }
                Stmt::LoadGlobalLds { base, lds_addr, byte_off, dwords } => {
                    let sad = if opt_on("saddrlds") { self.saddr_parts_force(*base)? } else { None };
                    let rb = if sad.is_some() { u32::MAX } else { self.as_v2(*base)? };
                    // scalarize: a wave-uniform LDS base already lives in an SGPR (or is a constant): no v_mov + v_readfirstlane
                    let direct: Option<VReg> = if opt_on("scalarize") {
                        let r = match *lds_addr {
                            Opnd::Var(v) => self.vars.get(v.0 as usize).copied().filter(|r| self.mir.vreg_class(*r) == RClass::S1),
                            o => self.scalar_reg(o),
                        };
                        match (r, self.const_bits(*lds_addr)) {
                            (Some(r), _) => Some(r),
                            (None, Some(k)) => {
                                let t = self.new_vreg(RClass::S1);
                                self.push(MInst::new(MOp::SMovB32).def(t).imm(k));
                                Some(t)
                            }
                            _ => None,
                        }
                    } else {
                        None
                    };
                    let lv = if direct.is_some() { if let Some((_, off)) = sad { off } else { rb } } else { self.as_v1(*lds_addr)? };
                    if let Some((sr0, off0)) = sad { self.touch(&[Src::Reg(sr0), Src::Reg(off0), Src::Reg(lv)]); } else { self.touch(&[Src::Reg(rb), Src::Reg(lv)]); }
                    let sreg = if let Some(s) = direct {
                        self.touch(&[Src::Reg(s)]);
                        s
                    } else {
                        // (a variable's register is rewritten by `set_var`: its readfirstlane is not reusable)
                        let cacheable = !self.var_backed(lv);
                        match self.rfl_cache.get(&lv).filter(|_| cacheable) {
                            Some(s) => *s,
                            None => {
                                let s = self.new_vreg(RClass::S1);
                                self.push(MInst::new(MOp::VReadFirstLane).def(s).srcreg(lv));
                                if cacheable {
                                    self.rfl_cache.insert(lv, s);
                                }
                                s
                            }
                        }
                    };
                    // imm = instruction offset: added to the global address AND to the LDS destination (M0 + imm + 16 lane)
                    if let Some((sr0, off0)) = sad {
                        let mop = if *dwords == 4 { MOp::GlobalLoadLdsB128S } else { MOp::GlobalLoadLdsB32S };
                        self.push(MInst::new(mop).srcreg(sr0).srcreg(off0).srcreg(sreg).imm(*byte_off as i64));
                    } else {
                        let mop = if *dwords == 4 { MOp::GlobalLoadLdsB128 } else { MOp::GlobalLoadLdsB32 };
                        self.push(MInst::new(mop).srcreg(rb).srcreg(sreg).imm(*byte_off as i64));
                    }
                }
                Stmt::SchedGroup { mask, size, sync } => {
                    self.push(MInst::new(MOp::SchedGroup).imm((*mask as i64 & 0xffff) | ((*size as i64 & 0xffff) << 16) | ((*sync as i64) << 32)));
                }
                Stmt::SNop { count } => self.push(MInst::new(MOp::SNop).imm(*count as i64)),
                Stmt::ExecSave { sgpr } => self.push(MInst::new(MOp::SSaveExec).imm(*sgpr as i64)),
                Stmt::ExecAll => self.push(MInst::new(MOp::SExecAll)),
                Stmt::ExecSet { mask } => {
                    let k = *mask as i64;
                    if !((-16..=64).contains(&k) || *mask <= u32::MAX as u64) {
                        return Err(format!("exec_set({mask:#x}): not encodable (an inline constant -16..64, or a 32-bit literal zero-extended)"));
                    }
                    self.push(MInst::new(MOp::SExecSet).imm(k));
                }
                Stmt::TrustWait { .. } => LAST_TRUSTS.with(|t| t.borrow_mut().push(self.cur_stmt)),
                Stmt::TrustHazard { .. } => LAST_TRUST_HAZARDS.with(|t| t.borrow_mut().push(self.cur_stmt)),
                Stmt::EncodeE64 => self.e64_next = true,
                Stmt::WaitCnt { vm, lgkm } => self.push(MInst::new(MOp::SWaitCnt).imm(*vm as i64 | ((*lgkm as i64) << 8))),
                Stmt::ExecRestore { sgpr } => self.push(MInst::new(MOp::SRestoreExec).imm(*sgpr as i64)),
                Stmt::SetM0 { value } => {
                    if let Opnd::Val(v) = value {
                        if self.m0_adds.contains(v) {
                            let Some(Op::AddI32(a, b)) = self.defs.get(v).cloned() else { unreachable!() };
                            let (sa, sb) = (self.s_operand(a)?, self.s_operand(b)?);
                            let regs: Vec<Src> = [sa, sb].into_iter().filter(|s| matches!(s, Src::Reg(_))).collect();
                            self.touch(&regs);
                            self.push(MInst::new(MOp::SAddM0).src(sa).src(sb));
                            return Ok(());
                        }
                    }
                    let s = self.s_operand(*value)?;
                    if let Src::Reg(r) = s {
                        self.touch(&[Src::Reg(r)]);
                    }
                    self.push(MInst::new(MOp::SMovM0).src(s));
                }
                Stmt::SetPrio { prio } => {
                    self.push(MInst::new(MOp::SSetPrio).imm(*prio as i64));
                }
                Stmt::EndIf => {
                    let (snap, dirty_then) = self.if_snaps.pop().ok_or("endif without if")?;
                    let cur = (self.pending_vmem.clone(), self.pending_smem.clone(), self.pending_lds.clone());
                    let differs = cur != snap;
                    if let Some((c, v)) = self.scope_snaps.pop() {
                        self.consts = c;
                        self.converted = v;
                    }
                    let (else_l, end_l) = self.if_stack.pop().ok_or("endif without if")?;
                    if self.cold_ifs.pop() == Some(true) {
                        self.cold_depth -= 1;
                    }
                    if let Some(Some(_)) = self.place_ifs.pop() {
                        self.place_active.pop();
                        self.place_conds.pop();
                    }
                    if self.else_started.remove(&else_l) {
                        // current block ends the else branch
                        if dirty_then || differs {
                            self.flush_pending();
                        }
                        self.set_term(Term::Goto(end_l));
                    } else {
                        // `if` without `else`: current block ends the then branch; the not-taken edge
                        // still needs its target block (and the same drain if the then path drained)
                        if differs {
                            self.flush_pending();
                        }
                        self.set_term(Term::Goto(end_l));
                        self.start_block(else_l);
                        if differs {
                            self.pending_vmem = snap.0.clone();
                            self.pending_smem = snap.1.clone();
                            self.pending_lds = snap.2.clone();
                            self.flush_pending();
                        }
                        self.set_term(Term::Goto(end_l));
                    }
                    if dirty_then || differs {
                        self.pending_vmem.clear();
                        self.pending_smem.clear();
                        self.pending_lds.clear();
                    } else {
                        self.pending_vmem = snap.0;
                        self.pending_smem = snap.1;
                        self.pending_lds = snap.2;
                    }
                    self.start_block(end_l);
                }
            }
                }
        Ok(())
    }

    /// Lowers an `i1` value into a branch condition.
    ///
    /// Peephole: a comparison (possibly negated) branches directly on `vcc`,
    /// avoiding materialising a 0/1 register.
    fn lower_condition(&mut self, cond: Opnd, negate: bool) -> Result<(Pred, Vec<Src>), String> {
        if let Opnd::Val(v) = cond {
            if let Some(op) = self.defs.get(&v).cloned() {
                // exact mode: a lane mask the author keeps in VCC is branched on directly (`s_cbranch_vcc*`; no compare re-issued)
                if self.exact && self.scc_i1.contains(&v) {
                    let s = *self.val.get(&v).ok_or("scc value not lowered")?;
                    self.touch(&[Src::Reg(s)]);
                    let on = if negate { Pred::Scc0 } else { Pred::Scc1 };
                    return Ok((on, vec![Src::Reg(s)]));
                }
                if self.exact && self.mask_i1.contains(&v) && self.mask_vcc.contains(&v) {
                    let m = *self.val.get(&v).ok_or("mask not lowered")?;
                    self.touch(&[Src::Reg(m)]);
                    let on = if negate { Pred::Vccz } else { Pred::Vccnz };
                    return Ok((on, vec![Src::Reg(m)]));
                }
                // exact mode: an integer compare of two wave-uniform operands branches on SCC in the author's SALU form
                if self.exact {
                    if let Op::Cmp { pred, ty: ty @ (amdgpu_dsl::CmpTy::I32 | amdgpu_dsl::CmpTy::U32), a, b } = op {
                        if let (Some(sa), Some(sb)) = (self.scalar_src(a), self.scalar_src(b)) {
                            let regs: Vec<Src> = [sa, sb].into_iter().filter(|s| matches!(s, Src::Reg(_))).collect();
                            self.touch(&regs);
                            self.push(MInst::new(MOp::SCmpG).src(sa).src(sb).imm(cmp_code(pred, ty)));
                            let on = if negate { Pred::Scc0 } else { Pred::Scc1 };
                            return Ok((on, regs));
                        }
                    }
                    if let Op::NotI1(inner) = op {
                        if self.opnd_uniform(inner) {
                            return self.lower_condition(inner, !negate);
                        }
                    }
                }
                // `scalarize2`: a signed compare of two wave-uniform integers (SGPR values / scalar loop variables / literals) branches on SCC:
                // `s_cmp_lt_i32` + `s_cbranch_scc0/1` - no VGPR copies, no VALU compare, no vcc hazard padding
                if opt_on("scalarize2") || opt_on("salubr") {
                    if let Op::CmpLtI32(a, b) | Op::CmpGeI32(a, b) = op {
                        if let (Some(mut sa), Some(sb)) = (self.scalar_src(a), self.scalar_src(b)) {
                            if !(matches!(sa, Src::Imm(_)) && matches!(sb, Src::Imm(_))) {
                                if let Src::Imm(k) = sa {
                                    let r = self.new_vreg(RClass::S1);
                                    self.push(MInst::new(MOp::SMovB32).def(r).imm(k));
                                    sa = Src::Reg(r);
                                }
                                let regs: Vec<Src> = [sa, sb].into_iter().filter(|s| matches!(s, Src::Reg(_))).collect();
                                self.touch(&regs);
                                self.push(MInst::new(MOp::SCmpLtI32).src(sa).src(sb));
                                // SCC = a < b; Ge branches on its complement
                                let taken_on_lt = matches!(op, Op::CmpLtI32(..)) != negate;
                                let on = if taken_on_lt { Pred::Scc1 } else { Pred::Scc0 };
                                return Ok((on, regs));
                            }
                        }
                    }
                }
                match op {
                    Op::CmpLtI32(a, b) => {
                        // src0 of the e32 compare may be an SGPR (sgpr option); src1 must be a VGPR
                        let sa = if opt_on("sgpr") { self.sgpr_src(a) } else { None };
                        let ra = match sa {
                            Some(s) => s,
                            None => self.as_v1(a)?,
                        };
                        let rb = self.as_v1(b)?;
                        self.touch(&[Src::Reg(ra), Src::Reg(rb)]);
                        self.push(MInst::new(MOp::VCmpLtI32).srcreg(ra).srcreg(rb));
                        let on = if negate { Pred::Vccz } else { Pred::Vccnz };
                        return Ok((on, vec![Src::Reg(ra), Src::Reg(rb)]));
                    }
                    Op::CmpGeI32(a, b) => {
                        // src0 of the e32 compare may be an SGPR (sgpr option); src1 must be a VGPR
                        let sa = if opt_on("sgpr") { self.sgpr_src(a) } else { None };
                        let ra = match sa {
                            Some(s) => s,
                            None => self.as_v1(a)?,
                        };
                        let rb = self.as_v1(b)?;
                        self.touch(&[Src::Reg(ra), Src::Reg(rb)]);
                        self.push(MInst::new(MOp::VCmpGeI32).srcreg(ra).srcreg(rb));
                        let on = if negate { Pred::Vccz } else { Pred::Vccnz };
                        return Ok((on, vec![Src::Reg(ra), Src::Reg(rb)]));
                    }
                    Op::CmpLtF32(a, b) => {
                        // src0 of the e32 compare may be an SGPR (sgpr option); src1 must be a VGPR
                        let sa = if opt_on("sgpr") { self.sgpr_src(a) } else { None };
                        let ra = match sa {
                            Some(s) => s,
                            None => self.as_v1(a)?,
                        };
                        let rb = self.as_v1(b)?;
                        self.touch(&[Src::Reg(ra), Src::Reg(rb)]);
                        self.push(MInst::new(MOp::VCmpLtF32).srcreg(ra).srcreg(rb));
                        let on = if negate { Pred::Vccz } else { Pred::Vccnz };
                        return Ok((on, vec![Src::Reg(ra), Src::Reg(rb)]));
                    }
                    // `cmpneg`: a per-lane `!(a >= b)` on f32 is ONE compare, `v_cmp_nge_f32` (true on NaN, like the negation), instead of the
                    // compare, a 0/1 materialisation, an xor and a second compare
                    Op::NotI1(Opnd::Val(iv)) if opt_on("cmpneg") && matches!(self.defs.get(&iv), Some(Op::Cmp { pred: amdgpu_dsl::CmpPred::Ge, ty: amdgpu_dsl::CmpTy::F32, .. })) => {
                        let Some(Op::Cmp { a, b, .. }) = self.defs.get(&iv).cloned() else { unreachable!() };
                        let ra = self.as_v1(a)?;
                        let rb = self.as_v1(b)?;
                        self.touch(&[Src::Reg(ra), Src::Reg(rb)]);
                        self.push(MInst::new(MOp::VCmpNgeF32).srcreg(ra).srcreg(rb));
                        let on = if negate { Pred::Vccz } else { Pred::Vccnz };
                        return Ok((on, vec![Src::Reg(ra), Src::Reg(rb)]));
                    }
                    // `salu32`: an unsigned (or equality) compare of two wave-uniform integers branches on SCC: `s_cmp_{eq,ge,le}_u32`
                    Op::Cmp { pred: pred @ (amdgpu_dsl::CmpPred::Eq | amdgpu_dsl::CmpPred::Ge | amdgpu_dsl::CmpPred::Le), ty, a, b }
                        if opt_on("salu32") && (ty == amdgpu_dsl::CmpTy::U32 || pred == amdgpu_dsl::CmpPred::Eq) && self.scalar_src(a).is_some() && self.scalar_src(b).is_some() =>
                    {
                        let (mut sa, sb) = (self.scalar_src(a).unwrap(), self.scalar_src(b).unwrap());
                        if let Src::Imm(k) = sa {
                            let r = self.new_vreg(RClass::S1);
                            self.push(MInst::new(MOp::SMovB32).def(r).imm(k));
                            sa = Src::Reg(r);
                        }
                        let regs: Vec<Src> = [sa, sb].into_iter().filter(|s| matches!(s, Src::Reg(_))).collect();
                        self.touch(&regs);
                        let op = match pred {
                            amdgpu_dsl::CmpPred::Eq => MOp::SCmpEqU32,
                            amdgpu_dsl::CmpPred::Ge => MOp::SCmpGeU32,
                            _ => MOp::SCmpLeU32,
                        };
                        self.push(MInst::new(op).src(sa).src(sb));
                        let on = if negate { Pred::Scc0 } else { Pred::Scc1 };
                        return Ok((on, regs));
                    }
                    // `cmpneg`: a generic compare branches on vcc directly (no 0/1 materialisation)
                    Op::Cmp { pred, ty, a, b } if self.exact => {
                        let (sa, sb) = self.exact_srcs(a, b)?;
                        self.push(MInst::new(cmp_mop(pred, ty)).src(sa).src(sb));
                        let on = if negate { Pred::Vccz } else { Pred::Vccnz };
                        return Ok((on, [sa, sb].into_iter().filter(|s| matches!(s, Src::Reg(_))).collect()));
                    }
                    Op::Cmp { pred, ty, a, b } if opt_on("cmpneg") => {
                        let ra = self.as_v1(a)?;
                        let rb = self.as_v1(b)?;
                        self.touch(&[Src::Reg(ra), Src::Reg(rb)]);
                        self.push(MInst::new(cmp_mop(pred, ty)).srcreg(ra).srcreg(rb));
                        let on = if negate { Pred::Vccz } else { Pred::Vccnz };
                        return Ok((on, vec![Src::Reg(ra), Src::Reg(rb)]));
                    }
                    // folding the negation into the branch polarity is only valid for a WAVE-UNIFORM condition: for a per-lane one (an `any_lane`
                    // branch) "some lane has !c" is not "no lane has c" - materialise !c and branch on it instead
                    Op::NotI1(inner) if self.opnd_uniform(inner) => return self.lower_condition(inner, !negate),
                    // any_lane(c): the wave-level branch on c itself (negated: "no lane has c" = !any_lane(c), exact)
                    Op::AnyLane(inner) => return self.lower_condition(inner, negate),
                    _ => {}
                }
            }
        }
        let r = self.as_v1(cond)?;
        let zero = self.const_vreg(0);
        self.push(MInst::new(MOp::VCmpNeI32).srcreg(r).srcreg(zero));
        let on = if negate { Pred::Vccz } else { Pred::Vccnz };
        Ok((on, vec![Src::Reg(r), Src::Reg(zero)]))
    }

    fn opnd_uniform(&self, o: Opnd) -> bool {
        match o {
            Opnd::I32(_) | Opnd::F32(_) => true,
            Opnd::Val(v) => self.dsl_uniform.contains(&v),
            Opnd::Var(v) => self.dsl_uniform_vars.contains(&v),
        }
    }

    fn lower_op(&mut self, dst: ValueId, op: &Op) -> Result<(), String> {
        // A load whose result is never used is not emitted: its destination register would be handed to another value while the load is still
        // in flight, and the load's late write would clobber that value (a physical WAW the in-order wait accounting cannot see).
        let pure_load = matches!(
            op,
            Op::LoadU16 { .. } | Op::LoadF32 { .. } | Op::LoadGlobalB128 { .. } | Op::BufferLoad { .. } | Op::BufferLoadB128x2 { .. }
                | Op::LoadLdsB32 { .. } | Op::LoadLdsB64 { .. } | Op::LoadLdsB128 { .. } | Op::LoadLdsB128x2 { .. } | Op::LoadLdsTrB8 { .. } | Op::LoadLdsTr16B128 { .. } | Op::LoadLdsTr4B64 { .. }
                | Op::LoadLdsTr4B8 { .. } | Op::LoadGlobalD16 { .. } | Op::BufferLoadN { .. } | Op::LoadLdsN { .. }
                | Op::LoadLdsD16 { .. } | Op::LoadLds2 { .. } | Op::LoadLdsTrB16 { .. }
        ) || matches!(op, Op::LoadGlobalN { cache, .. } if !cache.is_coherent());
        // (exact mode: the author's load is issued even when its value is dead, e.g. the prefetch of a drain block; the author's pins keep
        // its registers apart and the clobber check proves it)
        if pure_load && !self.read_values.contains(&dst) && !self.exact {
            return Ok(());
        }
        match op {
            Op::ConstI32(v) => {
                let r = self.const_vreg(*v as i64);
                self.val.insert(dst, r);
            }
            Op::ConstF32(v) => {
                let r = self.const_vreg((v.to_bits() as i32) as i64);
                self.val.insert(dst, r);
            }
            Op::AddK { a, k } => {
                // s_addk_i32: in place (no copy when the author pins the result at a's register)
                let Src::Reg(r) = self.s_operand(*a)? else { return Err("AddK: the operand must be an SGPR value".into()) };
                self.touch(&[Src::Reg(r)]);
                let d = self.new_vreg(RClass::S1);
                self.push(MInst::new(MOp::SAddkI32).def(d).srcreg(r).imm(*k as i64));
                self.uniform.insert(dst);
                self.val.insert(dst, d);
            }
            Op::LoadScalar { base, byte_off } => {
                let b = self.s2_of(*base).ok_or("LoadScalar: the base must be a pointer held in an SGPR pair")?;
                self.touch(&[Src::Reg(b)]);
                let d = self.new_vreg(RClass::S1);
                self.push(MInst::new(MOp::SLoadDwordPtr).def(d).srcreg(b).imm(*byte_off as i64));
                self.pending_smem.push(self.mir.canon(d));
                self.uniform.insert(dst);
                self.val.insert(dst, d);
            }
            // gfx1250: a preloaded kernarg dword is a copy of its user SGPR (s[2 + offset / 4])
            Op::KernargI32 { offset } | Op::KernargF32 { offset } if crate::target::cur().name == "gfx1250" && offset % 4 == 0 && offset / 4 < crate::target::gfx1250::preload_n() => {
                let d = self.new_vreg(RClass::S1);
                self.push(MInst::new(MOp::SReadPhys).def(d).imm(2 + (*offset / 4) as i64));
                self.uniform.insert(dst);
                self.val.insert(dst, d);
            }
            Op::KernargPtr { offset } if crate::target::cur().name == "gfx1250" && offset % 4 == 0 && offset / 4 + 1 < crate::target::gfx1250::preload_n() => {
                let d = self.new_vreg(RClass::S2);
                for k in 0..2u8 {
                    let w = self.sub_alias(d, k, RClass::S1);
                    self.push(MInst::new(MOp::SReadPhys).def(w).imm(2 + (*offset / 4) as i64 + k as i64));
                }
                self.uniform.insert(dst);
                self.val.insert(dst, d);
            }
            Op::KernargI32 { offset } | Op::KernargF32 { offset } => {
                let d = self.new_vreg(RClass::S1);
                self.push(MInst::new(MOp::SLoadDword).def(d).imm(*offset as i64));
                self.pending_smem.push(self.mir.canon(d));
                self.val.insert(dst, d);
            }
            Op::MemTimeLo { .. } => {
                let t = self.new_vreg(RClass::S2);
                self.push(MInst::new(MOp::SMemTime).def(t));
                self.pending_smem.push(self.mir.canon(t));
                self.touch(&[Src::Reg(t)]); // the stamp is read right away: this emits the `s_waitcnt lgkmcnt(0)` (SMEM returns out of order, so it is a full drain)
                let lo = self.new_vreg(RClass::S1);
                self.push(MInst::new(MOp::SLoPart).def(lo).srcreg(t));
                self.val.insert(dst, lo);
            }
            Op::KernargSegment => {
                // the hardware's s[0:1] at entry (the copies vanish when the author pins the value at s[0:1])
                let d = self.new_vreg(RClass::S2);
                for k in 0..2u8 {
                    let w = self.sub_alias(d, k, RClass::S1);
                    self.push(MInst::new(MOp::SReadPhys).def(w).imm(k as i64));
                }
                self.val.insert(dst, d);
            }
            Op::KernargPtr { offset } => {
                let d = self.new_vreg(RClass::S2);
                self.push(MInst::new(MOp::SLoadDwordx2).def(d).imm(*offset as i64));
                self.pending_smem.push(self.mir.canon(d));
                self.val.insert(dst, d);
            }
            Op::WorkitemId | Op::WorkitemIdPacked => {
                let d = self.new_vreg(RClass::V1);
                self.push(MInst::new(MOp::VReadPhys).def(d).imm(0));
                self.val.insert(dst, d);
            }
            // gfx1250: the workgroup ids are architected (x = TTMP9, y = TTMP7[15:0], z = TTMP7[31:16]; no workgroup clusters)
            Op::WorkgroupIdX | Op::WorkgroupIdY | Op::WorkgroupIdZ if crate::target::cur().name == "gfx1250" && self.clustered => {
                return Err(format!(
                    "{op:?} in a cluster launch: TTMP9 / TTMP7 hold the CLUSTER ids there; form the workgroup position from the cluster id x the cluster dims + the position in the cluster (ReadTtmp 6)"
                ));
            }
            Op::WorkgroupIdX | Op::WorkgroupIdY | Op::WorkgroupIdZ if crate::target::cur().name == "gfx1250" => {
                let t = self.new_vreg(RClass::S1);
                self.push(MInst::new(MOp::SReadTtmp).def(t).imm(if matches!(op, Op::WorkgroupIdX) { 9 } else { 7 }));
                let d = match op {
                    Op::WorkgroupIdX => t,
                    Op::WorkgroupIdY => {
                        let k = self.new_vreg(RClass::S1);
                        self.push(MInst::new(MOp::SMovB32).def(k).src(Src::Imm(0xffff)));
                        let d = self.new_vreg(RClass::S1);
                        self.push(MInst::new(MOp::SAndB32).def(d).srcreg(t).srcreg(k));
                        d
                    }
                    _ => {
                        let d = self.new_vreg(RClass::S1);
                        self.push(MInst::new(MOp::SLshrB32).def(d).srcreg(t).src(Src::Imm(16)));
                        d
                    }
                };
                self.uniform.insert(dst);
                self.val.insert(dst, d);
            }
            Op::WorkgroupIdX | Op::WorkgroupIdY | Op::WorkgroupIdZ => {
                let phys = match op {
                    Op::WorkgroupIdX => 2,
                    Op::WorkgroupIdY => 3,
                    _ => 4,
                };
                let d = self.new_vreg(RClass::S1);
                self.push(MInst::new(MOp::SReadPhys).def(d).imm(phys));
                self.val.insert(dst, d);
            }
            // `salu32`: a uniform `x + simm16` is `s_addk_i32`
            // exact mode: an M0 address the author writes with `set_m0(a + k)` is `s_add_u32 m0, a, k` (formed at the set_m0)
            Op::AddI32(..) if self.exact && self.m0_adds.contains(&dst) => {}
            Op::AddI32(a, b) if self.uniform.contains(&dst) && opt_on("salu32") && !self.exact && self.addk(dst, *a, *b)? => {}
            Op::AddI32(a, b) if self.uniform.contains(&dst) => self.scalar_bin(dst, MOp::SAddU32, *a, *b)?,
            Op::Bin(amdgpu_dsl::BinOp::SubU32, a, b) if self.uniform.contains(&dst) => self.scalar_bin(dst, MOp::SSubU32, *a, *b)?,
            Op::Bin(amdgpu_dsl::BinOp::OrB32, a, b) if self.uniform.contains(&dst) => self.scalar_bin(dst, MOp::SOrB32, *a, *b)?,
            Op::MulI32(a, b) if !self.exact && opt_on("mulshl") && {
                let pow2 = |o: Opnd| match o {
                    Opnd::I32(k) if k > 0 && (k as u32).is_power_of_two() => Some((k as u32).trailing_zeros() as i32),
                    Opnd::Val(v) => match self.defs.get(&v) {
                        Some(&Op::ConstI32(k)) if k > 0 && (k as u32).is_power_of_two() => Some((k as u32).trailing_zeros() as i32),
                        _ => None,
                    },
                    _ => None,
                };
                pow2(*b).or_else(|| pow2(*a)).is_some()
            } => {
                let pow2 = |o: Opnd| match o {
                    Opnd::I32(k) if k > 0 && (k as u32).is_power_of_two() => Some((k as u32).trailing_zeros() as i32),
                    Opnd::Val(v) => match self.defs.get(&v) {
                        Some(&Op::ConstI32(k)) if k > 0 && (k as u32).is_power_of_two() => Some((k as u32).trailing_zeros() as i32),
                        _ => None,
                    },
                    _ => None,
                };
                let (val, sh) = if let Some(s) = pow2(*b) { (*a, s) } else { (*b, pow2(*a).unwrap()) };
                if sh == 0 {
                    self.lower_op(dst, &Op::AddI32(val, Opnd::I32(0)))?;
                } else {
                    self.lower_op(dst, &Op::ShlI32(val, Opnd::I32(sh)))?;
                }
            }
            Op::MulI32(a, b) if self.uniform.contains(&dst) => self.scalar_bin(dst, MOp::SMulI32, *a, *b)?,
            Op::ShlI32(a, b) if self.uniform.contains(&dst) => self.scalar_bin(dst, MOp::SShlB32, *a, *b)?,
            Op::LshrI32(Opnd::Val(a), b) if self.uniform.contains(&dst) && matches!(self.defs.get(a), Some(Op::WorkitemId)) => {
                // wave id: v_lshr then one v_readfirstlane into an SGPR (the value is the same in every lane of the wave)
                let k = self.const_bits(*b).ok_or("wave id shift must be constant")?;
                let tid = self.as_v1(Opnd::Val(*a))?;
                self.touch(&[Src::Reg(tid)]);
                let t = self.new_vreg(RClass::V1);
                self.push(MInst::new(MOp::VLshrB32).def(t).src(Src::Imm(k)).srcreg(tid));
                let s = self.new_vreg(RClass::S1);
                self.push(MInst::new(MOp::VReadFirstLane).def(s).srcreg(t));
                self.val.insert(dst, s);
            }
            Op::LshrI32(a, b) if self.uniform.contains(&dst) => self.scalar_bin(dst, MOp::SLshrB32, *a, *b)?,
            Op::AndI32(a, b) if self.uniform.contains(&dst) => self.scalar_bin(dst, MOp::SAndB32, *a, *b)?,
            Op::XorI32(a, b) if self.uniform.contains(&dst) => self.scalar_bin(dst, MOp::SXorB32, *a, *b)?,
            Op::MinI32(a, b) if self.uniform.contains(&dst) => self.scalar_bin(dst, MOp::SMinI32, *a, *b)?,
            // exact mode: a select on an SCC value = `s_cselect_b32` reading the compare the author placed (not re-issued)
            Op::Select { cond: Opnd::Val(c), a, b, .. } if self.exact && self.scc_i1.contains(c) => {
                let s = *self.val.get(c).ok_or("scc value not lowered")?;
                let (sa, sb) = (self.s_operand(*a)?, self.s_operand(*b)?);
                let mut regs: Vec<Src> = [sa, sb].into_iter().filter(|x| matches!(x, Src::Reg(_))).collect();
                regs.push(Src::Reg(s));
                self.touch(&regs);
                let d = self.new_vreg(RClass::S1);
                self.push(MInst::new(MOp::SCselectB32).def(d).src(sa).src(sb).srcreg(s));
                self.val.insert(dst, d);
            }
            Op::Select { ty: DType::I32, cond, a, b } if self.uniform.contains(&dst) => self.scalar_select(dst, *cond, *a, *b)?,
            Op::Select { ty: ty @ (DType::Ptr | DType::Rsrc), cond, a, b } => self.scalar_select_wide(dst, *ty, *cond, *a, *b)?,
            Op::ReadFirstLane(Opnd::Val(a)) if self.uniform.contains(a) && self.val.get(a).map_or(false, |r| self.mir.vreg_class(*r) == RClass::S1) => {
                // already wave-uniform in an SGPR: no v_mov + v_readfirstlane round trip
                let r = self.val[a];
                self.val.insert(dst, r);
            }
            // (exact mode: an add the author pinned is the author's instruction, even `x + 0`; unpinned address adds still fold into offsets)
            Op::AddI32(a, b) if opt_on("addrfold") && !(self.exact && self.exact_pinned.contains(&dst)) && self.lazy_add(dst, *a, *b)? => {}
            Op::AddI32(a, b) => self.bin_v1(dst, MOp::VAddU32, *a, *b)?,
            Op::AddF32(a, b) => self.bin_v1(dst, MOp::VAddF32, *a, *b)?,
            Op::SubF32(a, b) => self.bin_v1(dst, MOp::VSubF32, *a, *b)?,
            Op::MulF32(a, b) => self.bin_v1(dst, MOp::VMulF32, *a, *b)?,
            Op::MaxF32(a, b) => self.bin_v1(dst, MOp::VMaxF32, *a, *b)?,
            Op::AndI32(a, b) => self.bin_v1(dst, MOp::VAndB32, *a, *b)?,
            Op::MinI32(a, b) => self.bin_v1(dst, MOp::VMinI32, *a, *b)?,
            Op::Un(o, a) => self.un_v1(dst, un_mop(*o), *a)?,
            Op::Bin(amdgpu_dsl::BinOp::AshrI32, a, b) => self.v_plain(dst, MOp::VAshrI32, &[*b, *a])?,
            Op::Bin(o, a, b) => self.v_plain(dst, bin_mop(*o), &[*a, *b])?,
            Op::Tri(o, a, b, c) => self.v_plain(dst, tri_mop(*o), &[*a, *b, *c])?,
            // exact mode: a per-lane compare the author keeps as a lane mask in an SGPR pair (`v_cmp_*_e64 s[..], a, b`)
            // exact mode: a scalar compare into SCC (`s_cmp_<p>_<t> a, b`), its value pinned at SCC
            Op::Cmp { pred, ty, a, b } if self.exact && self.scc_i1.contains(&dst) => {
                let (sa, sb) = (self.s_operand(*a)?, self.s_operand(*b)?);
                let regs: Vec<Src> = [sa, sb].into_iter().filter(|x| matches!(x, Src::Reg(_))).collect();
                self.touch(&regs);
                let d = self.new_vreg(RClass::S1);
                self.push(MInst::new(MOp::SCmpG).def(d).src(sa).src(sb).imm(cmp_code(*pred, *ty)));
                self.val.insert(dst, d);
            }
            // the compare folded into its NotI1 reader (emitted there with the negated predicate)
            Op::Cmp { .. } if self.exact && self.neg_folded.contains(&dst) => {}
            Op::NotI1(Opnd::Val(c)) if self.exact && self.mask_i1.contains(&dst) && self.neg_folded.contains(c) => {
                let Some(Op::Cmp { pred, ty, a, b }) = self.defs.get(c).cloned() else { unreachable!() };
                let (sa, sb) = (self.cmp_src(a)?, self.cmp_src(b)?);
                let regs: Vec<Src> = [sa, sb].into_iter().filter(|x| matches!(x, Src::Reg(_))).collect();
                self.touch(&regs);
                let d = self.new_vreg(RClass::S2);
                self.push(MInst::new(MOp::VCmpMaskG).def(d).src(sa).src(sb).imm(cmp_code(pred, ty) | crate::mir::CMP_NEG));
                self.val.insert(dst, d);
            }
            Op::Cmp { pred, ty, a, b } if self.exact && self.mask_i1.contains(&dst) => {
                let mut opnd = |me: &mut Self, o: Opnd| -> Result<Src, String> {
                    if let Some(k) = me.const_bits(o) {
                        if is_inline_const(k) {
                            return Ok(Src::Imm(k));
                        }
                    }
                    if let Some(s) = me.sgpr_src(o) {
                        return Ok(Src::Reg(s));
                    }
                    Ok(Src::Reg(me.as_v1(o)?))
                };
                let (sa, sb) = (opnd(self, *a)?, opnd(self, *b)?);
                let regs: Vec<Src> = [sa, sb].into_iter().filter(|s| matches!(s, Src::Reg(_))).collect();
                self.touch(&regs);
                let d = self.new_vreg(RClass::S2);
                self.push(MInst::new(MOp::VCmpMaskG).def(d).src(sa).src(sb).imm(cmp_code(*pred, *ty)));
                self.val.insert(dst, d);
            }
            Op::Cmp { pred, ty, a, b } => self.cmp_i1(dst, cmp_mop(*pred, *ty), *a, *b)?,
            // a returning atomic whose result is unused: the no-return form (a dead destination would be reused by the allocator while the
            // atomic is still in flight, and its late write would clobber the new value)
            Op::AtomicLds { op, addr, value } if !self.read_values.contains(&dst) => {
                let (a, off) = self.lds_addr(*addr)?;
                let v = self.as_v1(*value)?;
                self.touch(&[Src::Reg(v)]);
                self.push(MInst::new(lds_atomic_mop(*op, false)).srcreg(a).srcreg(v).imm(off));
            }
            Op::AtomicGlobal { op, base, byte_off, value } if !self.read_values.contains(&dst) && *op != amdgpu_dsl::AtomicOp::SwapU32 => {
                let rb = self.as_v2(*base)?;
                let v = self.as_v1(*value)?;
                self.touch(&[Src::Reg(v)]);
                self.push(MInst::new(global_atomic_mop(*op, false)).srcreg(rb).srcreg(v).imm(*byte_off as i64));
            }
            Op::AtomicLds { op, addr, value } => {
                let (a, off) = self.lds_addr(*addr)?;
                let v = self.as_v1(*value)?;
                self.touch(&[Src::Reg(v)]);
                let d = self.new_vreg(RClass::V1);
                self.push(MInst::new(lds_atomic_mop(*op, true)).def(d).srcreg(a).srcreg(v).imm(off));
                self.pending_lds.push(self.mir.canon(d));
                self.val.insert(dst, d);
            }
            Op::BufferAtomicRet { rsrc, voff, soff, imm, value, cache, .. } => {
                let (rr, vs, ss) = self.buffer_operands(*rsrc, *voff, *soff)?;
                let v = self.as_v1(*value)?;
                self.touch(&[Src::Reg(v)]);
                // the returning form writes the old value into its data register: a fresh copy of the value, tied
                let d = self.new_vreg(RClass::V1);
                self.copy_reg(d, v)?;
                self.push(MInst::new(MOp::BufferAtomicAddU32Ret).def(d).srcreg(d).srcreg(rr).src(vs).src(ss).imm(*imm as i64).cpol(cache.bits()));
                self.pending_vmem.push(self.mir.canon(d));
                self.val.insert(dst, d);
            }
            Op::AtomicGlobal { op, base, byte_off, value } => {
                let rb = self.as_v2(*base)?;
                let v = self.as_v1(*value)?;
                self.touch(&[Src::Reg(v)]);
                let d = self.new_vreg(RClass::V1);
                self.push(MInst::new(global_atomic_mop(*op, true)).def(d).srcreg(rb).srcreg(v).imm(*byte_off as i64));
                self.pending_vmem.push(self.mir.canon(d));
                self.val.insert(dst, d);
            }
            Op::AtomicGlobalU64 { base, byte_off, value } => {
                let rb = self.as_v2(*base)?;
                let rv = self.as_v2(*value)?;
                self.touch(&[Src::Reg(rv)]);
                let d = self.new_vreg(RClass::V2);
                self.push(MInst::new(MOp::GlobalAtomicAddU64Rtn).def(d).srcreg(rb).srcreg(rv).imm(*byte_off as i64));
                self.pending_vmem.push(self.mir.canon(d));
                self.val.insert(dst, d);
            }
            Op::RemotePtr { ptr, .. } => {
                let r = if let Some(s) = self.s2_of(*ptr) { s } else { self.as_v2(*ptr)? };
                self.val.insert(dst, r);
            }
            Op::PtrMadU32 { base, a, b } => {
                // scalar path: a scalar base and scalar (or constant) factors -> s_mul_i32 / s_mul_hi_u32 / s_add_u32 / s_addc_u32
                let sb = match base {
                    Opnd::Val(v) => self.val.get(v).copied().filter(|r| self.mir.vreg_class(*r) == RClass::S2),
                    _ => None,
                };
                // a wave-uniform factor that lowering keeps in a VGPR (e.g. a min of uniform values) is read back with v_readfirstlane
                let mut sop = |me: &mut Self, o: Opnd| -> Option<Src> {
                    if let Ok(s) = me.s_operand(o) {
                        return Some(s);
                    }
                    match o {
                        Opnd::Val(v) if sb.is_some() && me.dsl_uniform.contains(&v) => {
                            let r = me.as_v1(o).ok()?;
                            me.touch(&[Src::Reg(r)]);
                            let s = me.new_vreg(RClass::S1);
                            me.push(MInst::new(MOp::VReadFirstLane).def(s).srcreg(r));
                            Some(Src::Reg(s))
                        }
                        _ => None,
                    }
                };
                let (sa, sbb) = (sop(self, *a), sop(self, *b));
                if let (Some(br), Some(sa), Some(sbb)) = (sb, sa, sbb) {
                    let s1 = |me: &mut Self, s: Src| -> VReg {
                        match s {
                            Src::Reg(r) => r,
                            Src::Imm(k) => {
                                let r = me.new_vreg(RClass::S1);
                                me.push(MInst::new(MOp::SMovB32).def(r).src(Src::Imm(k)));
                                r
                            }
                        }
                    };
                    let (ra, rb) = (s1(self, sa), s1(self, sbb));
                    self.touch(&[Src::Reg(br), Src::Reg(ra), Src::Reg(rb)]);
                    let lo = self.new_vreg(RClass::S1);
                    let hi = self.new_vreg(RClass::S1);
                    self.push(MInst::new(MOp::SMulI32).def(lo).srcreg(ra).srcreg(rb));
                    self.push(MInst::new(MOp::SMulHiU32).def(hi).srcreg(ra).srcreg(rb));
                    let blo = self.new_vreg(RClass::S1);
                    let bhi = self.new_vreg(RClass::S1);
                    self.push(MInst::new(MOp::SMaskLo).def(blo).srcreg(br));
                    self.push(MInst::new(MOp::SMaskHi).def(bhi).srcreg(br));
                    let d = self.new_vreg(RClass::S2);
                    let dlo = self.alias_vreg(d, 0, RClass::S1);
                    let dhi = self.alias_vreg(d, 1, RClass::S1);
                    self.push(MInst::new(MOp::SAddU32).def(dlo).srcreg(blo).srcreg(lo));
                    self.push(MInst::new(MOp::SAddcU32).def(dhi).srcreg(bhi).srcreg(hi));
                    self.val.insert(dst, d);
                } else {
                    // vector path: v_mad_u64_u32 d, vcc, a, b, base
                    let rbase = self.as_v2(*base)?;
                    let opa = match self.const_bits(*a) {
                        Some(k) if (-16..=64).contains(&k) => Src::Imm(k),
                        _ => Src::Reg(self.as_v1(*a)?),
                    };
                    let opb = match self.const_bits(*b) {
                        Some(k) if (-16..=64).contains(&k) && !matches!(opa, Src::Imm(_)) => Src::Imm(k),
                        _ => Src::Reg(self.as_v1(*b)?),
                    };
                    self.touch(&[opa, opb, Src::Reg(rbase)]);
                    let d = self.new_vreg(RClass::V2);
                    self.push(MInst::new(MOp::VMadU64U32).def(d).src(opa).src(opb).srcreg(rbase));
                    self.val.insert(dst, d);
                }
            }
            Op::PkFmaF32(a, b, c) => {
                // exact mode: one source may be a pair already in SGPRs (VOP3P reads it directly)
                let mut pk = |me: &mut Self, o: Opnd| -> Result<VReg, String> {
                    if me.exact {
                        if let Some(r) = me.s2_of(o) {
                            return Ok(r);
                        }
                    }
                    me.as_v2(o)
                };
                // exact mode: a negated source is the `neg_lo` / `neg_hi` modifier of that source
                let mut neg = 0u8;
                let mut un = |me: &Self, k: u8, o: Opnd| -> Opnd {
                    if me.exact {
                        if let Opnd::Val(v) = o {
                            if let Some(Op::PkNegF32(x)) = me.defs.get(&v) {
                                neg |= 1 << k;
                                return *x;
                            }
                        }
                    }
                    o
                };
                let (a, b, c) = (un(self, 0, *a), un(self, 1, *b), un(self, 2, *c));
                let (ra, rb, rc) = (pk(self, a)?, pk(self, b)?, pk(self, c)?);
                self.touch(&[Src::Reg(ra), Src::Reg(rb), Src::Reg(rc)]);
                let d = self.new_vreg(RClass::V2);
                let mut inst = MInst::new(MOp::VPkFmaF32).def(d).srcreg(ra).srcreg(rb).srcreg(rc);
                inst.neg = neg;
                self.push(inst);
                self.val.insert(dst, d);
            }
            // a lane mask (VCC / an SGPR pair) or an SCC value: `any lane` is the branch on it (no instruction)
            Op::AnyLane(Opnd::Val(c)) if self.exact && (self.mask_i1.contains(c) || self.scc_i1.contains(c)) => {
                let r = *self.val.get(c).ok_or("mask not lowered")?;
                self.val.insert(dst, r);
            }
            Op::AnyLane(c) => {
                let r = self.as_v1(*c)?;
                self.val.insert(dst, r);
            }
            Op::FragSlice { frag, start, n } => {
                let f = match frag {
                    Opnd::Val(v) => {
                        let r = *self.val.get(v).ok_or_else(|| format!("value v{v} not lowered"))?;
                        self.touch(&[Src::Reg(r)]);
                        r
                    }
                    Opnd::Var(v) => {
                        let r = *self.vars.get(v.0 as usize).ok_or("var not lowered")?;
                        self.touch(&[Src::Reg(r)]);
                        r
                    }
                    _ => return Err("frag_slice of a constant".into()),
                };
                // a scalar tuple (a uniform pointer) slices into SGPRs
                let scalar = !self.mir.vreg_class(f).is_vector();
                let cls = match (n, scalar) {
                    (1, true) => RClass::S1,
                    (2, true) => RClass::S2,
                    (1, false) => RClass::V1,
                    (2, false) => RClass::V2,
                    (4, _) => RClass::V4,
                    _ => RClass::V8,
                };
                let d = self.sub_alias(f, *start, cls);
                self.val.insert(dst, d);
            }
            Op::FragCat { .. } if self.lanes.cat_parts.get(&dst).map_or(false, |&(rep, n)| self.cat_tuple.get(&rep).map_or(false, |&(_, k)| k == n)) => {
                // every part was loaded straight into the shared tuple
                let rep = self.lanes.cat_parts[&dst].0;
                let (tup, _) = self.cat_tuple[&rep];
                self.val.insert(dst, tup);
            }
            Op::FragCat { .. } if self.lanes.views.contains_key(&dst) => {
                let (g, k0, w) = self.lanes.views[&dst];
                let tup = self.lane_group_reg(g);
                let d = if k0 == 0 && w as usize == self.lanes.groups[g].len() { tup } else { self.sub_alias(tup, k0, Self::lane_class(w)) };
                self.val.insert(dst, d);
            }
            Op::FragCat { parts, .. } => {
                // widths first
                let mut regs = Vec::new();
                let mut total = 0u8;
                for p in parts {
                    let r = match p {
                        Opnd::Val(v) if self.val.get(v).map_or(false, |r| self.mir.vreg_class(*r).dwords() > 1) => self.val[v],
                        Opnd::Var(v) if self.vars.get(v.0 as usize).map_or(false, |r| self.mir.vreg_class(*r).dwords() > 1) => self.vars[v.0 as usize],
                        o => self.as_v1(*o)?,
                    };
                    let w = self.mir.vreg_class(r).dwords() as u8;
                    regs.push((*p, r, total, w));
                    total += w;
                }
                let cls = match total {
                    2 => RClass::V2,
                    4 => RClass::V4,
                    8 => RClass::V8,
                    16 => RClass::V16,
                    n => return Err(format!("frag_cat of {n} dwords")),
                };
                let d = self.new_vreg(cls);
                // (a value given as several parts - `frag_cat([x, x])` - is read once per occurrence, while `read_counts` counts it once:
                // only a part that occurs once may take over its producer)
                let occurrences: Vec<Opnd> = regs.iter().map(|x| x.0).collect();
                for (p, r, off, w) in regs {
                    let c = match w {
                        1 => RClass::V1,
                        2 => RClass::V2,
                        4 => RClass::V4,
                        8 => RClass::V8,
                        _ => RClass::V16,
                    };
                    // IN PLACE: a part that is a fresh, single-use value defined in this block by an instruction that fully writes it gets that
                    // instruction retargeted to its slot of the result (no copy, and no wait for an in-flight load)
                    if let Opnd::Val(v) = p {
                        if self.read_counts.get(&v).copied() == Some(1) && occurrences.iter().filter(|q| **q == p).count() == 1 && self.retarget_def(r, d, off, c) {
                            continue;
                        }
                    }
                    self.touch(&[Src::Reg(r)]);
                    for j in 0..w {
                        let s = if w == 1 { r } else { self.sub_alias(r, j, RClass::V1) };
                        let dd = self.sub_alias(d, off + j, RClass::V1);
                        if self.mir.vreg_class(s) == RClass::S1 {
                            self.push(MInst::new(MOp::VMovFromS).def(dd).srcreg(s));
                        } else {
                            self.push(MInst::new(MOp::VMovB32).def(dd).srcreg(s));
                        }
                    }
                }
                self.val.insert(dst, d);
            }
            Op::ReadLane { x, lane } => {
                let r = self.as_v1(*x)?;
                self.touch(&[Src::Reg(r)]);
                let d = self.new_vreg(RClass::S1);
                self.push(MInst::new(MOp::VReadLane).def(d).srcreg(r).imm(*lane as i64));
                self.val.insert(dst, d);
            }
            Op::WriteLane { x, lane, old } => {
                let s = match x {
                    Opnd::Val(v) if self.val.get(v).map_or(false, |r| self.mir.vreg_class(*r) == RClass::S1) => self.val[v],
                    Opnd::I32(_) | Opnd::F32(_) => {
                        let s = self.new_vreg(RClass::S1);
                        let k = self.const_bits(*x).unwrap_or(0);
                        self.push(MInst::new(MOp::SMovB32).def(s).src(Src::Imm(k)));
                        s
                    }
                    _ => {
                        let r = self.as_v1(*x)?;
                        self.touch(&[Src::Reg(r)]);
                        let s = self.new_vreg(RClass::S1);
                        self.push(MInst::new(MOp::VReadFirstLane).def(s).srcreg(r));
                        s
                    }
                };
                let o = self.as_v1(*old)?;
                self.touch(&[Src::Reg(s), Src::Reg(o)]);
                let d = self.new_vreg(RClass::V1);
                self.copy_reg(d, o)?;
                self.push(MInst::new(MOp::VWriteLane).def(d).srcreg(s).srcreg(d).imm(*lane as i64));
                self.val.insert(dst, d);
            }
            Op::Ballot { cond, hi } => {
                let c = self.as_v1(*cond)?;
                let z = self.const_vreg(0);
                self.touch(&[Src::Reg(c)]);
                let m = self.new_vreg(RClass::S2);
                self.push(MInst::new(MOp::VCmpMaskNeU32).def(m).srcreg(c).srcreg(z));
                let d = self.new_vreg(RClass::S1);
                self.push(MInst::new(if *hi { MOp::SMaskHi } else { MOp::SMaskLo }).def(d).srcreg(m));
                self.val.insert(dst, d);
            }
            Op::Bpermute { addr, x, offset } | Op::Permute { addr, x, offset } => {
                let ra = self.as_v1(*addr)?;
                let rx = self.as_v1(*x)?;
                self.touch(&[Src::Reg(ra), Src::Reg(rx)]);
                let d = self.new_vreg(RClass::V1);
                let mop = if matches!(op, Op::Bpermute { .. }) { MOp::LdsBpermute } else { MOp::LdsPermute };
                self.push(MInst::new(mop).def(d).srcreg(ra).srcreg(rx).imm(*offset as i64));
                self.pending_lds.push(self.mir.canon(d));
                self.val.insert(dst, d);
            }
            Op::Swizzle { x, pattern } => {
                let rx = self.as_v1(*x)?;
                self.touch(&[Src::Reg(rx)]);
                let d = self.new_vreg(RClass::V1);
                self.push(MInst::new(MOp::LdsSwizzle).def(d).srcreg(rx).imm(*pattern as i64));
                self.pending_lds.push(self.mir.canon(d));
                self.val.insert(dst, d);
            }
            Op::Dpp { dpp, x, old } => {
                if dpp.ctrl.gfx10_only() && crate::target::cur().name != "gfx1250" {
                    return Err(format!("DPP {:?}: a gfx10+ control (row_share / row_xmask / dpp8), not on {}", dpp.ctrl, crate::target::cur().name));
                }
                // a control that reads a valid source lane for EVERY lane (a lane permutation inside the row / quad, all rows and banks enabled) overwrites the whole destination:
                // `old` is dead, so no initialising copy of it (one VALU instruction less per exchange)
                let full = dpp.row_mask == 0xf
                    && dpp.bank_mask == 0xf
                    && matches!(dpp.ctrl, amdgpu_dsl::DppCtrl::QuadPerm(_) | amdgpu_dsl::DppCtrl::RowXmask(_) | amdgpu_dsl::DppCtrl::RowMirror | amdgpu_dsl::DppCtrl::RowHalfMirror | amdgpu_dsl::DppCtrl::RowShare(_) | amdgpu_dsl::DppCtrl::Dpp8(_));
                if full && crate::target::cur().name == "gfx1250" {
                    let r = self.as_v1(*x)?;
                    self.touch(&[Src::Reg(r)]);
                    let d = self.new_vreg(RClass::V1);
                    self.push(MInst::new(MOp::VMovDpp).def(d).srcreg(r).imm(dpp.imm()));
                    self.val.insert(dst, d);
                } else {
                    let r = self.as_v1(*x)?;
                    let o = self.as_v1(*old)?;
                    self.touch(&[Src::Reg(r), Src::Reg(o)]);
                    let d = self.new_vreg(RClass::V1);
                    self.copy_reg(d, o)?;
                    self.push(MInst::new(MOp::VMovDppX).def(d).srcreg(r).srcreg(d).imm(dpp.imm()));
                    self.val.insert(dst, d);
                }
            }
            Op::DppAlu { op, dpp, a, b, old } => {
                if dpp.ctrl.gfx10_only() && crate::target::cur().name != "gfx1250" {
                    return Err(format!("DPP {:?}: a gfx10+ control (row_share / row_xmask / dpp8), not on {}", dpp.ctrl, crate::target::cur().name));
                }
                let ra = self.as_v1(*a)?;
                let rb = self.as_v1(*b)?;
                let o = self.as_v1(*old)?;
                self.touch(&[Src::Reg(ra), Src::Reg(rb), Src::Reg(o)]);
                let d = self.new_vreg(RClass::V1);
                self.copy_reg(d, o)?;
                self.push(MInst::new(dpp_alu_mop(*op)).def(d).srcreg(ra).srcreg(rb).srcreg(d).imm(dpp.imm()));
                self.val.insert(dst, d);
            }
            Op::Permlane { kind, x, a, b, old, fi, bc } => {
                if crate::target::cur().name != "gfx1250" {
                    return Err(format!("{}: a gfx1250 lane permute", kind.mnemonic()));
                }
                // the group forms read every source lane whatever EXEC says (no fetch-invalid / bound-ctrl bits: the assembler refuses them)
                if (*fi || *bc) && !matches!(kind, amdgpu_dsl::PermlaneKind::P16 | amdgpu_dsl::PermlaneKind::X16 | amdgpu_dsl::PermlaneKind::P16Var | amdgpu_dsl::PermlaneKind::X16Var) {
                    return Err(format!("{}: fetch-invalid / bound-ctrl exist only on the 16-lane permutes (the group forms always read the source lane)", kind.mnemonic()));
                }
                let rx = self.as_v1(*x)?;
                // `Xor` / `Bcast` give EVERY lane a valid source lane (a full permutation / broadcast of its group), so the destination is fully overwritten and `old` is dead: no initialising copy of it
                // (one VALU instruction less per exchange; `Up` / `Down` leave the lanes whose source would leave the group as they are)
                let full = matches!(kind, amdgpu_dsl::PermlaneKind::Xor | amdgpu_dsl::PermlaneKind::Bcast);
                let o = self.as_v1(*old)?;
                // the selects: VGPR for the _var forms, else SGPR / inline constant (`as_s_or_imm`)
                // (a VOP3 carries at most one literal: a select that is not an inline constant goes to an SGPR)
                let sreg = |me: &mut Self, o: Opnd| -> Result<Src, String> {
                    match me.s_operand(o)? {
                        Src::Imm(k) if !(-16..=64).contains(&k) => {
                            let r = me.new_vreg(RClass::S1);
                            me.push(MInst::new(MOp::SMovB32).def(r).src(Src::Imm(k)));
                            Ok(Src::Reg(r))
                        }
                        s => Ok(s),
                    }
                };
                let sa = if kind.var() { Src::Reg(self.as_v1(*a)?) } else { sreg(self, *a)? };
                let sb = if kind.var() { None } else { Some(sreg(self, *b)?) };
                let mut reads = vec![Src::Reg(rx), sa];
                if !full {
                    reads.push(Src::Reg(o));
                }
                if let Some(s) = sb {
                    reads.push(s);
                }
                self.touch(&reads);
                let d = self.new_vreg(RClass::V1);
                if !full {
                    self.copy_reg(d, o)?;
                }
                let mop = match kind {
                    amdgpu_dsl::PermlaneKind::P16 => MOp::VPermlane16B32,
                    amdgpu_dsl::PermlaneKind::X16 => MOp::VPermlaneX16B32,
                    amdgpu_dsl::PermlaneKind::P16Var => MOp::VPermlane16VarB32,
                    amdgpu_dsl::PermlaneKind::X16Var => MOp::VPermlaneX16VarB32,
                    amdgpu_dsl::PermlaneKind::Bcast => MOp::VPermlaneBcastB32,
                    amdgpu_dsl::PermlaneKind::Up => MOp::VPermlaneUpB32,
                    amdgpu_dsl::PermlaneKind::Down => MOp::VPermlaneDownB32,
                    amdgpu_dsl::PermlaneKind::Xor => MOp::VPermlaneXorB32,
                };
                let mut mi = MInst::new(mop).def(d).srcreg(rx).src(sa);
                if let Some(s) = sb {
                    mi = mi.src(s);
                }
                if !full {
                    mi = mi.srcreg(d);
                }
                self.push(mi.imm(*fi as i64 | (*bc as i64) << 1));
                self.val.insert(dst, d);
            }
            Op::PermPk16 { wide, a, b, idx } => {
                if crate::target::cur().name != "gfx1250" {
                    return Err("v_perm_pk16_*: a gfx1250 instruction".into());
                }
                let (ra, rb) = if *wide { (self.as_v2(*a)?, self.as_v2(*b)?) } else { (self.as_v1(*a)?, self.as_v1(*b)?) };
                let ri = self.as_v2(*idx)?;
                self.touch(&[Src::Reg(ra), Src::Reg(rb), Src::Reg(ri)]);
                let d = self.new_vreg(if *wide { RClass::V4 } else { RClass::V2 });
                let op = if *wide { MOp::VPermPk16B8U4 } else { MOp::VPermPk16B4U4 };
                self.push(MInst::new(op).def(d).srcreg(ra).srcreg(rb).srcreg(ri));
                self.val.insert(dst, d);
            }
            Op::PermlaneIdxGen { x, a } => {
                // refused until its function is specified (the encoder and the emitter know it; no kernel may depend on unspecified
                // behaviour)
                if crate::target::cur().name != "gfx1250" || !EXACT_LOWERING.with(|e| e.get()) {
                    return Err("v_permlane_idx_gen_b32: its function is not specified; refused (exact-mode kernels only)".into());
                }
                let rx = self.as_v1(*x)?;
                let sa = self.s_operand(*a)?;
                self.touch(&[Src::Reg(rx), sa]);
                let d = self.new_vreg(RClass::V1);
                self.push(MInst::new(MOp::VPermlaneIdxGenB32).def(d).srcreg(rx).src(sa));
                self.val.insert(dst, d);
            }
            Op::Permlane16Swap { a, b } => {
                let (ra, rb) = (self.as_v1(*a)?, self.as_v1(*b)?);
                self.touch(&[Src::Reg(ra), Src::Reg(rb)]);
                let d = self.new_vreg(RClass::V2);
                let lo = self.alias_vreg(d, 0, RClass::V1);
                let hi = self.alias_vreg(d, 1, RClass::V1);
                self.push(MInst::new(MOp::VMovB32).def(lo).srcreg(ra));
                self.push(MInst::new(MOp::VMovB32).def(hi).srcreg(rb));
                self.push(MInst::new(MOp::VPermlane16Swap).def(lo).srcreg(lo).srcreg(hi));
                self.val.insert(dst, d);
            }
            Op::Cvt { op, srcs, sel } => {
                let (n, ty, _) = op.sig();
                let (mop, partial) = cvt_mop(*op);
                let mut rs = Vec::with_capacity(n);
                for (k, s) in srcs[..n].iter().enumerate() {
                    use amdgpu_dsl::CvtOp as C6;
                    let wide = match op {
                        C6::Scale2xPk16Fp6F32 | C6::Scale2xPk16Bf6F32 if k < 2 => Some(RClass::V16),
                        C6::ScalePk32Fp6F16 | C6::ScalePk32Fp6Bf16 | C6::ScalePk32Bf6F16 | C6::ScalePk32Bf6Bf16 if k == 0 => Some(RClass::V16),
                        C6::ScalePk32F16Fp6 | C6::ScalePk32Bf16Fp6 | C6::ScalePk32F16Bf6 | C6::ScalePk32Bf16Bf6 if k == 0 => Some(RClass::V8),
                        _ => None,
                    };
                    rs.push(match wide {
                        Some(RClass::V16) => self.as_v16(*s)?,
                        Some(_) => self.as_v8(*s)?,
                        None => self.as_v1(*s)?,
                    });
                }
                let touched: Vec<Src> = rs.iter().map(|r| Src::Reg(*r)).collect();
                self.touch(&touched);
                let d = self.new_vreg(match ty {
                    DType::Frag2 => RClass::V2,
                    DType::Frag8 => RClass::V8,
                    DType::Frag16 => RClass::V16,
                    _ => RClass::V1,
                });
                let mut inst = MInst::new(mop).def(d).imm(*sel as i64);
                if partial {
                    // the instruction keeps the destination's other bits: start from the old value, tie it as the last source
                    let old = rs.pop().expect("partial-write conversion has an old operand");
                    self.copy_reg(d, old)?;
                    for r in rs {
                        inst = inst.srcreg(r);
                    }
                    inst = inst.srcreg(d);
                } else {
                    for r in rs {
                        inst = inst.srcreg(r);
                    }
                }
                self.push(inst);
                self.val.insert(dst, d);
            }
            Op::LoadGlobalN { base, byte_off, ty, cache } if self.exact && self.saddr_base(*base) => {
                // the SADDR form: `global_load_* vD, vOff, s[b:b+1] offset:k` (no 64-bit add)
                if ty.transposing() && crate::target::cur().name != "gfx1250" {
                    return Err(format!("global_load_tr* (MemTy::{ty:?}) needs --target gfx1250 (compiling for {})", crate::target::cur().name));
                }
                let (cls, mop) = global_load_mop(*ty);
                let (s, off) = self.saddr_parts_impl(*base)?.ok_or("saddr")?;
                let d = self.new_vreg(cls);
                self.push(MInst::new(mop).def(d).srcreg(off).srcreg(s).imm(*byte_off as i64).cpol(cache.bits()));
                self.pending_vmem.push(self.mir.canon(d));
                self.val.insert(dst, d);
            }
            Op::LoadGlobalN { base, byte_off, ty, cache } => {
                if ty.transposing() && crate::target::cur().name != "gfx1250" {
                    return Err(format!("global_load_tr* (MemTy::{ty:?}) needs --target gfx1250 (compiling for {})", crate::target::cur().name));
                }
                let (cls, mop) = global_load_mop(*ty);
                let d = self.new_vreg(cls);
                let rb = self.as_v2(*base)?;
                self.push(MInst::new(mop).def(d).srcreg(rb).imm(*byte_off as i64).cpol(cache.bits()));
                self.pending_vmem.push(self.mir.canon(d));
                self.val.insert(dst, d);
            }
            Op::LoadGlobalD16 { base, byte_off, ty, hi, cache } => {
                // the d16 forms are partial writes in the ISA; gfx950 zeroes the other half anyway: start from 0 so both readings agree
                let rb = self.as_v2(*base)?;
                let d = self.new_vreg(RClass::V1);
                self.push(MInst::new(MOp::VMovB32).def(d).src(Src::Imm(0)));
                self.push(MInst::new(global_d16_mop(*ty, *hi)).def(d).srcreg(rb).srcreg(d).imm(*byte_off as i64).cpol(cache.bits()));
                self.pending_vmem.push(self.mir.canon(d));
                self.val.insert(dst, d);
            }
            Op::BufferLoadN { rsrc, voff, soff, imm, ty, cache } => {
                let (rr, vs, ss) = self.buffer_operands(*rsrc, *voff, *soff)?;
                let (cls, mop) = buffer_load_mop(*ty);
                let d = self.new_vreg(cls);
                self.push(MInst::new(mop).def(d).srcreg(rr).src(vs).src(ss).imm(*imm as i64).cpol(cache.bits()));
                self.pending_vmem.push(self.mir.canon(d));
                self.val.insert(dst, d);
            }
            Op::LoadLdsN { addr, ty } => {
                let (a, off) = self.lds_addr(*addr)?;
                let (cls, mop) = lds_load_mop(*ty);
                let d = self.new_vreg(cls);
                self.push(MInst::new(mop).def(d).srcreg(a).imm(off));
                self.pending_lds.push(self.mir.canon(d));
                self.val.insert(dst, d);
            }
            Op::LoadLdsD16 { addr, ty, hi } => {
                let (a, off) = self.lds_addr(*addr)?;
                let d = self.new_vreg(RClass::V1);
                self.push(MInst::new(MOp::VMovB32).def(d).src(Src::Imm(0)));
                self.push(MInst::new(lds_d16_mop(*ty, *hi)).def(d).srcreg(a).srcreg(d).imm(off));
                self.pending_lds.push(self.mir.canon(d));
                self.val.insert(dst, d);
            }
            Op::LoadLds2 { addr, off0, off1, b64, st64 } => {
                let (a, imm) = self.lds2_addr(*addr, *off0, *off1, *b64, *st64)?;
                let (cls, mop) = match (b64, st64) {
                    (false, false) => (RClass::V2, MOp::LdsRead2B32),
                    (true, false) => (RClass::V4, MOp::LdsRead2B64),
                    (false, true) => (RClass::V2, MOp::LdsRead2St64B32),
                    (true, true) => (RClass::V4, MOp::LdsRead2St64B64),
                };
                let d = self.new_vreg(cls);
                self.push(MInst::new(mop).def(d).srcreg(a).imm(imm));
                self.pending_lds.push(self.mir.canon(d));
                self.val.insert(dst, d);
            }
            Op::Mfma { kind, a, b, c, scale: Some(s) } if kind.scaled => {
                let (mop, zmop, imm) = scaled_mfma_mop(*kind, s.opsel)?;
                let ra = self.mma_operand(*kind, kind.a, *a)?;
                let rb = self.mma_operand(*kind, kind.b, *b)?;
                let sa = self.as_v1(s.sa)?;
                let sb = self.as_v1(s.sb)?;
                self.touch(&[Src::Reg(sa), Src::Reg(sb)]);
                let n = kind.acc_dwords();
                let cls = if n == 4 { RClass::V4 } else { RClass::V16 };
                match c {
                    Some(c) if !self.is_zero_frag(c) => {
                        let rc = if n == 4 { self.as_v4(*c)? } else { self.as_v16(*c)? };
                        if self.exact {
                            // the author's registers: D and C may differ (no copy of C into D)
                            let d = self.new_vreg(cls);
                            self.push(MInst::new(mop).def(d).srcreg(ra).srcreg(rb).srcreg(rc).srcreg(sa).srcreg(sb).imm(imm));
                            self.val.insert(dst, d);
                            return Ok(());
                        }
                        let reusable = matches!(c, Opnd::Val(cv) if self.use_counts.get(cv).copied() == Some(1) && matches!(self.defs.get(cv), Some(Op::Mfma { .. })));
                        let (d, cr) = self.mfma_acc(rc, cls, reusable)?;
                        self.push(MInst::new(mop).def(d).srcreg(ra).srcreg(rb).srcreg(cr).srcreg(sa).srcreg(sb).imm(imm));
                        self.val.insert(dst, d);
                    }
                    _ => {
                        let d = self.new_vreg(cls);
                        self.push(MInst::new(zmop).def(d).srcreg(ra).srcreg(rb).srcreg(sa).srcreg(sb).imm(imm));
                        self.val.insert(dst, d);
                    }
                }
            }
            Op::Mfma { kind, a, b, c, scale: _ } => {
                let (mop, zmop, imm) = match plain_f8f6f4_mop(*kind) {
                    Some(x) => x,
                    None => {
                        let (m, z) = mfma_mop(*kind)?;
                        (m, z, 0)
                    }
                };
                let ra = self.mma_operand(*kind, kind.a, *a)?;
                let rb = self.mma_operand(*kind, kind.b, *b)?;
                let n = kind.acc_dwords();
                let cls = if n == 4 { RClass::V4 } else { RClass::V16 };
                match c {
                    Some(c) if !self.is_zero_frag(c) => {
                        let rc = if n == 4 { self.as_v4(*c)? } else { self.as_v16(*c)? };
                        if self.exact {
                            // the author's registers: D and C may differ (no copy of C into D)
                            let d = self.new_vreg(cls);
                            self.push(MInst::new(mop).def(d).srcreg(ra).srcreg(rb).srcreg(rc).imm(imm));
                            self.val.insert(dst, d);
                            return Ok(());
                        }
                        let reusable = matches!(c, Opnd::Val(cv) if self.use_counts.get(cv).copied() == Some(1) && matches!(self.defs.get(cv), Some(Op::Mfma { .. })));
                        let (d, cr) = self.mfma_acc(rc, cls, reusable)?;
                        self.push(MInst::new(mop).def(d).srcreg(ra).srcreg(rb).srcreg(cr).imm(imm));
                        self.val.insert(dst, d);
                    }
                    _ => {
                        let d = self.new_vreg(cls);
                        self.push(MInst::new(zmop).def(d).srcreg(ra).srcreg(rb).imm(imm));
                        self.val.insert(dst, d);
                    }
                }
            }
            Op::Raw { text, reads, scalar, dwords, .. } => {
                let cls = match (*scalar, *dwords) {
                    (true, 1) => RClass::S1,
                    (true, 2) => RClass::S2,
                    (true, 4) => RClass::S4,
                    (true, 8) => RClass::S8,
                    (false, 1) => RClass::V1,
                    (false, 2) => RClass::V2,
                    (false, 4) => RClass::V4,
                    (false, 8) => RClass::V8,
                    (false, 16) => RClass::V16,
                    (s, n) => return Err(format!("raw instruction `{text}`: no register class for {n} {} dwords", if s { "scalar" } else { "vector" })),
                };
                let d = self.new_vreg(cls);
                let inst = self.raw_inst(text, reads)?.def(d);
                self.push(inst);
                if *scalar {
                    self.uniform.insert(dst);
                }
                self.val.insert(dst, d);
            }
            Op::CvtScalePk8 { kind, srcs, scale } => {
                tdm_target()?;
                let (mop, cls) = match kind {
                    amdgpu_dsl::CvtPk8Kind::Fp4F32 => (MOp::VCvtScalePk8Fp4F32, RClass::V1),
                    amdgpu_dsl::CvtPk8Kind::Fp4Bf16 => (MOp::VCvtScalePk8Fp4Bf16, RClass::V1),
                    amdgpu_dsl::CvtPk8Kind::Fp8F32 => (MOp::VCvtScalePk8Fp8F32, RClass::V2),
                    amdgpu_dsl::CvtPk8Kind::Fp8Bf16 => (MOp::VCvtScalePk8Fp8Bf16, RClass::V2),
                };
                let rs = if kind.src_dwords() == 8 { self.as_v8(*srcs)? } else { self.as_v4(*srcs)? };
                let sc = self.as_v1(*scale)?;
                self.touch(&[Src::Reg(sc)]);
                let d = self.new_vreg(cls);
                self.push(MInst::new(mop).def(d).srcreg(rs).srcreg(sc));
                self.val.insert(dst, d);
            }
            Op::DequantPk8Bf16 { fp8, src, scale, sel } => {
                tdm_target()?;
                let (mop, rs) = if *fp8 {
                    (MOp::VCvtScalePk8Bf16Fp8, self.as_v2(*src)?)
                } else {
                    (MOp::VCvtScalePk8Bf16Fp4, self.as_v1(*src)?)
                };
                let sc = self.as_v1(*scale)?;
                self.touch(&[Src::Reg(rs), Src::Reg(sc)]);
                let d = self.new_vreg(RClass::V4);
                self.push(MInst::new(mop).def(d).srcreg(rs).srcreg(sc).imm(*sel as i64));
                self.val.insert(dst, d);
            }
            Op::PkMulBf16 { a, b, sel } => {
                tdm_target()?;
                let ra = self.as_v1(*a)?;
                let rb = self.as_v1(*b)?;
                self.touch(&[Src::Reg(ra), Src::Reg(rb)]);
                let d = self.new_vreg(RClass::V1);
                self.push(MInst::new(MOp::VPkMulBf16).def(d).srcreg(ra).srcreg(rb).imm(*sel as i64));
                self.val.insert(dst, d);
            }
            Op::Wmma { kind, a, b, c, scale, smod, raw } => {
                tdm_target()?;
                let (mop, zmop) = match kind {
                    amdgpu_dsl::WmmaKind::Fp8_16x16x64 => (MOp::VWmmaF32_16x16x64Fp8, MOp::VWmmaF32_16x16x64Fp8Z),
                    amdgpu_dsl::WmmaKind::Fp8_16x16x128 => (MOp::VWmmaF32_16x16x128Fp8, MOp::VWmmaF32_16x16x128Fp8Z),
                    amdgpu_dsl::WmmaKind::ScaleF4_32x16x128 => (MOp::VWmmaScaleF32_32x16x128F4, MOp::VWmmaScaleF32_32x16x128F4Z),
                    amdgpu_dsl::WmmaKind::Bf16_16x16x32 => (MOp::VWmmaF32_16x16x32Bf16, MOp::VWmmaF32_16x16x32Bf16Z),
                    amdgpu_dsl::WmmaKind::ScaleF8F8_16x16x128 => (MOp::VWmmaScaleF32_16x16x128F8F8, MOp::VWmmaScaleF32_16x16x128F8F8Z),
                    amdgpu_dsl::WmmaKind::ScaleF8F4_16x16x128 => (MOp::VWmmaScaleF32_16x16x128F8F4, MOp::VWmmaScaleF32_16x16x128F8F4Z),
                    amdgpu_dsl::WmmaKind::ScaleF4F8_16x16x128 => (MOp::VWmmaScaleF32_16x16x128F4F8, MOp::VWmmaScaleF32_16x16x128F4F8Z),
                    amdgpu_dsl::WmmaKind::ScaleF4F4_16x16x128 => (MOp::VWmmaScaleF32_16x16x128F4F4, MOp::VWmmaScaleF32_16x16x128F4F4Z),
                    amdgpu_dsl::WmmaKind::Scale16F8F8_16x16x128 => (MOp::VWmmaScale16F32_16x16x128F8F8, MOp::VWmmaScale16F32_16x16x128F8F8Z),
                    amdgpu_dsl::WmmaKind::Scale16F8F4_16x16x128 => (MOp::VWmmaScale16F32_16x16x128F8F4, MOp::VWmmaScale16F32_16x16x128F8F4Z),
                    amdgpu_dsl::WmmaKind::Scale16F4F8_16x16x128 => (MOp::VWmmaScale16F32_16x16x128F4F8, MOp::VWmmaScale16F32_16x16x128F4F8Z),
                    amdgpu_dsl::WmmaKind::Scale16F4F4_16x16x128 => (MOp::VWmmaScale16F32_16x16x128F4F4, MOp::VWmmaScale16F32_16x16x128F4F4Z),
                };
                let frag = |s: &mut Self, o: Opnd, n: u32| if n == 16 { s.as_v16(o) } else { s.as_v8(o) };
                let ra = frag(self, *a, kind.a_dwords())?;
                let rb = frag(self, *b, kind.b_dwords())?;
                let cls = if kind.c_dwords() == 16 { RClass::V16 } else { RClass::V8 };
                let d = self.new_vreg(cls);
                let known_zero_var = matches!(c, Some(Opnd::Var(v)) if self.zero_vars.contains(&v.0));
                let mut inst = match c {
                    Some(c) if !self.is_zero_frag(c) && !known_zero_var => {
                        // D in a fresh register (accumulator reuse is the gfx950 MFMA path's; WMMA keeps C and D separate until G2)
                        let rc = frag(self, *c, kind.c_dwords())?;
                        MInst::new(mop).def(d).srcreg(ra).srcreg(rb).srcreg(rc)
                    }
                    _ => MInst::new(zmop).def(d).srcreg(ra).srcreg(rb),
                };
                if let Some(s) = scale {
                    let (sa, sb) = if kind.scale_dwords() == 2 {
                        (self.as_v2(s.sa)?, self.as_v2(s.sb)?)
                    } else {
                        (self.as_v1(s.sa)?, self.as_v1(s.sb)?)
                    };
                    self.touch(&[Src::Reg(sa), Src::Reg(sb)]);
                    let imm = (s.b_row1 as i64) | ((*smod as i64) << 2);
                    inst = inst.srcreg(sa).srcreg(sb).imm(imm);
                }
                if let (Some(w), false) = (raw, crate::exact::release::released(crate::exact::release::ENCODING)) {
                    // exact replay: the author's words (imm bit 1), after the register operands
                    if !self.exact {
                        return Err("wmma: instruction words outside exact mode".into());
                    }
                    inst.imm |= 2;
                    for x in w {
                        inst = inst.src(Src::Imm(*x as i64));
                    }
                }
                self.push(inst);
                self.val.insert(dst, d);
            }
            Op::LoadLdsTrB16 { addr } => {
                let (a, off) = self.lds_addr(*addr)?;
                let d = self.new_vreg(RClass::V2);
                self.push(MInst::new(MOp::LdsReadB64TrB16).def(d).srcreg(a).imm(off));
                self.pending_lds.push(self.mir.canon(d));
                self.val.insert(dst, d);
            }
            Op::XorI32(a, b) => self.bin_v1(dst, MOp::VXorB32, *a, *b)?,
            Op::MulI32(a, b) => self.bin_v1(dst, MOp::VMulLoU32, *a, *b)?,
            Op::ShlI32(a, b) if self.exact => {
                let (shift, value) = self.exact_srcs(*b, *a)?;
                let d = self.new_vreg(RClass::V1);
                self.push(MInst::new(MOp::VLshlB32).def(d).src(shift).src(value));
                self.val.insert(dst, d);
            }
            Op::LshrI32(a, b) if self.exact => {
                let (shift, value) = self.exact_srcs(*b, *a)?;
                let d = self.new_vreg(RClass::V1);
                self.push(MInst::new(MOp::VLshrB32).def(d).src(shift).src(value));
                self.val.insert(dst, d);
            }
            Op::ShlI32(a, b) => {
                // lshlrev encodes the shift in src0, where a literal is legal.
                let shift = self.shift_operand(*b)?;
                let value = self.as_v1(*a)?;
                self.touch(&[Src::Reg(value)]);
                let d = self.new_vreg(RClass::V1);
                self.push(MInst::new(MOp::VLshlB32).def(d).src(shift).srcreg(value));
                self.val.insert(dst, d);
            }
            Op::LshrI32(a, b) => {
                let shift = self.shift_operand(*b)?;
                let value = self.as_v1(*a)?;
                self.touch(&[Src::Reg(value)]);
                let d = self.new_vreg(RClass::V1);
                self.push(MInst::new(MOp::VLshrB32).def(d).src(shift).srcreg(value));
                self.val.insert(dst, d);
            }
            Op::FmaF32(a, b, c) if self.exact => {
                // VOP3: inline constants anywhere, one SGPR; a `NegF32` operand folds into the source-negate modifier
                let mut neg = 0u8;
                let mut ops = [*a, *b, *c];
                for (k, o) in ops.iter_mut().enumerate() {
                    if let Opnd::Val(v) = *o {
                        if let Some(Op::NegF32(x)) = self.defs.get(&v) {
                            *o = *x;
                            neg |= 1 << k;
                        }
                    }
                }
                let mut bus = false;
                let mut srcs = Vec::new();
                for o in ops {
                    let s = match (self.const_bits(o), self.sgpr_src(o)) {
                        (Some(k), _) if is_inline_const(k) => Src::Imm(k),
                        (None, Some(s)) if !bus => {
                            bus = true;
                            Src::Reg(s)
                        }
                        _ => Src::Reg(self.as_v1(o)?),
                    };
                    srcs.push(s);
                }
                let regs: Vec<Src> = srcs.iter().copied().filter(|s| matches!(s, Src::Reg(_))).collect();
                self.touch(&regs);
                let d = self.new_vreg(RClass::V1);
                let mut inst = MInst::new(MOp::VFmaF32).def(d).src(srcs[0]).src(srcs[1]).src(srcs[2]);
                inst.neg = neg;
                self.push(inst);
                self.val.insert(dst, d);
            }
            Op::FmaF32(a, b, c) => {
                let ra = self.as_v1(*a)?;
                let rb = self.as_v1(*b)?;
                let rc = self.as_v1(*c)?;
                self.touch(&[Src::Reg(ra), Src::Reg(rb), Src::Reg(rc)]);
                let d = self.new_vreg(RClass::V1);
                self.push(MInst::new(MOp::VFmaF32).def(d).srcreg(ra).srcreg(rb).srcreg(rc));
                self.val.insert(dst, d);
            }
            Op::PkSubU16(a, b) => {
                let ra = self.as_v1(*a)?;
                let rb = self.as_v1(*b)?;
                self.touch(&[Src::Reg(ra), Src::Reg(rb)]);
                let d = self.new_vreg(RClass::V1);
                self.push(MInst::new(MOp::VPkSubU16).def(d).srcreg(ra).srcreg(rb));
                self.val.insert(dst, d);
            }
            Op::PermB32(a, b, c) => {
                let ra = self.as_v1(*a)?;
                let rb = self.as_v1(*b)?;
                let rc = self.as_v1(*c)?;
                self.touch(&[Src::Reg(ra), Src::Reg(rb), Src::Reg(rc)]);
                let d = self.new_vreg(RClass::V1);
                self.push(MInst::new(MOp::VPermB32).def(d).srcreg(ra).srcreg(rb).srcreg(rc));
                self.val.insert(dst, d);
            }
            Op::CvtPknormPair(a, b) => {
                let ra = self.as_v1(*a)?;
                let rb = self.as_v1(*b)?;
                self.touch(&[Src::Reg(ra), Src::Reg(rb)]);
                let d = self.new_vreg(RClass::V1);
                self.push(MInst::new(MOp::VCvtPknormU16).def(d).srcreg(ra).srcreg(rb));
                self.val.insert(dst, d);
            }
            Op::CvtP8x4FromU16(u0, u1, sc) => {
                let r0 = self.as_v1(*u0)?;
                let r1 = self.as_v1(*u1)?;
                // exact mode: a scale in an SGPR is read there (VOP3 takes one scalar source)
                let rs = match (self.exact, self.sgpr_src(*sc)) {
                    (true, Some(s)) => s,
                    _ => self.as_v1(*sc)?,
                };
                self.touch(&[Src::Reg(r0), Src::Reg(r1), Src::Reg(rs)]);
                let d = self.new_vreg(RClass::V1);
                self.push(MInst::new(MOp::VCvtPkFp8Lo).def(d).srcreg(r0).srcreg(rs));
                self.push(MInst::new(MOp::VCvtPkFp8Hi).def(d).srcreg(r1).srcreg(rs).srcreg(d));
                self.val.insert(dst, d);
            }
            Op::Max3F32(a, b, c) => {
                let ra = self.as_v1(*a)?;
                let rb = self.as_v1(*b)?;
                let rc = self.as_v1(*c)?;
                self.touch(&[Src::Reg(ra), Src::Reg(rb), Src::Reg(rc)]);
                let d = self.new_vreg(RClass::V1);
                self.push(
                    MInst::new(MOp::VMax3F32)
                        .def(d)
                        .srcreg(ra)
                        .srcreg(rb)
                        .srcreg(rc),
                );
                self.val.insert(dst, d);
            }
            Op::ExpF32(a) => {
                // The hardware instruction is exp2, so natural exp is
                // exp2(x * log2(e)).
                let ra = self.as_v1(*a)?;
                self.touch(&[Src::Reg(ra)]);
                let scaled = self.new_vreg(RClass::V1);
                if opt_on("imm") {
                    self.push(MInst::new(MOp::VMulF32).def(scaled).src(Src::Imm(0x3FB8AA3B_u32 as i32 as i64)).srcreg(ra));
                } else {
                    let log2e = self.const_vreg(0x3FB8AA3B_u32 as i32 as i64);
                    self.push(MInst::new(MOp::VMulF32).def(scaled).srcreg(ra).srcreg(log2e));
                }
                let d = self.new_vreg(RClass::V1);
                self.push(MInst::new(MOp::VExpF32).def(d).srcreg(scaled));
                self.val.insert(dst, d);
            }
            Op::RcpF32(a) => self.un_v1(dst, MOp::VRcpF32, *a)?,
            Op::MovV { a, .. } => {
                let d = self.new_vreg(RClass::V1);
                match self.sgpr_src(*a) {
                    Some(s) => {
                        self.touch(&[Src::Reg(s)]);
                        self.push(MInst::new(MOp::VMovFromS).def(d).srcreg(s));
                    }
                    None => match self.const_bits(*a) {
                        Some(k) => self.push(MInst::new(MOp::VMovB32).def(d).src(Src::Imm(k as i64))),
                        None => {
                            let r = self.as_v1(*a)?;
                            self.touch(&[Src::Reg(r)]);
                            self.push(MInst::new(MOp::VMovB32).def(d).srcreg(r));
                        }
                    },
                }
                self.val.insert(dst, d);
            }
            // no instruction: only an initial value of a variable (alloc_vars skips it); any other read is an IR error
            Op::Undef { .. } => {}
            // (s/v) words of a pointer: in-place views (no instruction); stays S1 for SGPR pairs and V1 for VGPR pairs
            Op::PtrLo(p) | Op::PtrHi(p) => {
                let k = if matches!(op, Op::PtrHi(_)) { 1 } else { 0 };
                let d = if let Some(r) = self.s2_of(*p) {
                    self.sub_alias(r, k, RClass::S1)
                } else {
                    let r = self.as_v2(*p)?;
                    self.sub_alias(r, k, RClass::V1)
                };
                self.val.insert(dst, d);
            }
            // (s/v) a pointer assembled from two 32-bit words: SGPR pair when wave-uniform and both words are scalar/const (or exact mode); VGPR pair otherwise
            Op::PtrCat { lo, hi } => {
                let use_s2 = self.exact
                    || (self.uniform.contains(&dst)
                        && (self.sgpr_src(*lo).is_some() || self.const_bits(*lo).is_some())
                        && (self.sgpr_src(*hi).is_some() || self.const_bits(*hi).is_some()));
                if use_s2 {
                    let d = self.new_vreg(RClass::S2);
                    self.sgpr_words(d, &[*lo, *hi])?;
                    self.val.insert(dst, d);
                } else {
                    let a = self.as_v1(*lo)?;
                    let b = self.as_v1(*hi)?;
                    self.touch(&[Src::Reg(a), Src::Reg(b)]);
                    let d = self.new_vreg(RClass::V2);
                    self.push(MInst::new(MOp::VWriteSub).def(d).srcreg(a).imm(0));
                    self.push(MInst::new(MOp::VWriteSub).def(d).srcreg(b).imm(1));
                    self.val.insert(dst, d);
                }
            }
            // (`tdmsel`: a per-arm descriptor read only by an if-converted chain is never built: its words are selected directly)
            Op::RsrcCat { words: [a, b, c, d] } if self.tdmsel_skip.contains(&dst) => {
                let ws = [*a, *b, *c, *d];
                self.tdmsel_snapshot(dst, &ws)?;
            }
            Op::SgprCat8 { words } if self.tdmsel_skip.contains(&dst) => {
                let ws = *words;
                self.tdmsel_snapshot(dst, &ws)?;
            }
            Op::RsrcCat { words } => {
                let d = self.new_vreg(RClass::S4);
                self.sgpr_words(d, words)?;
                self.val.insert(dst, d);
            }
            Op::SgprCat8 { words } => {
                let d = self.new_vreg(RClass::S8);
                self.sgpr_words(d, words)?;
                self.val.insert(dst, d);
            }
            Op::KernargPreload { dword } => {
                tdm_target()?;
                let d = self.new_vreg(RClass::S1);
                self.push(MInst::new(MOp::SReadPhys).def(d).imm(2 + *dword as i64));
                self.uniform.insert(dst);
                self.val.insert(dst, d);
            }
            Op::ReadTtmp { idx } => {
                tdm_target()?;
                let d = self.new_vreg(RClass::S1);
                self.push(MInst::new(MOp::SReadTtmp).def(d).imm(*idx as i64));
                self.uniform.insert(dst);
                self.val.insert(dst, d);
            }
            Op::MovS { a, .. } => {
                let s = self.s_operand(*a)?;
                if let Src::Reg(r) = s {
                    self.touch(&[Src::Reg(r)]);
                }
                let d = self.new_vreg(RClass::S1);
                self.push(MInst::new(MOp::SMovB32).def(d).src(s));
                self.uniform.insert(dst);
                self.val.insert(dst, d);
            }
            // exact mode: -x exists only as a source modifier of the instruction that reads it (no instruction of its own)
            Op::NegF32(_) if self.exact => {}
            Op::PkNegF32(_) if self.exact => {}
            Op::PkNegF32(_) => return Err("PkNegF32: only a source modifier of PkFmaF32 in exact mode".into()),
            Op::NegF32(a) => {
                // standalone: flip the sign bit (unused when every reader folds it into a modifier: removed by dce)
                let r = self.as_v1(*a)?;
                self.touch(&[Src::Reg(r)]);
                let d = self.new_vreg(RClass::V1);
                self.push(MInst::new(MOp::VXorB32).def(d).src(Src::Imm(0x8000_0000u32 as i32 as i64)).srcreg(r));
                self.val.insert(dst, d);
            }
            Op::Exp2F32(a) => self.un_v1(dst, MOp::VExpF32, *a)?,
            Op::Log2F32(a) => self.un_v1(dst, MOp::VLogF32, *a)?,
            Op::CvtPkBf16F32(a, b) if self.exact => {
                let (sa, sb) = self.exact_srcs(*a, *b)?;
                let d = self.new_vreg(RClass::V1);
                self.push(MInst::new(MOp::VCvtPkBf16F32).def(d).src(sa).src(sb));
                self.val.insert(dst, d);
            }
            Op::CvtPkBf16F32(a, b) => {
                let ra = self.as_v1(*a)?;
                let rb = self.as_v1(*b)?;
                let d = self.new_vreg(RClass::V1);
                self.push(MInst::new(MOp::VCvtPkBf16F32).def(d).srcreg(ra).srcreg(rb));
                self.val.insert(dst, d);
            }
            Op::CvtF16ToF32(a) => self.un_v1(dst, MOp::VCvtF32F16, *a)?,
            Op::CvtF32ToF16(a) => self.un_v1(dst, MOp::VCvtF16F32, *a)?,
            Op::CmpLtI32(a, b) => self.cmp_i1(dst, MOp::VCmpLtI32, *a, *b)?,
            Op::CmpLtF32(a, b) => self.cmp_i1(dst, MOp::VCmpLtF32, *a, *b)?,
            Op::CmpGeI32(a, b) => self.cmp_i1(dst, MOp::VCmpGeI32, *a, *b)?,
            Op::NotI1(a) => {
                let r = self.as_v1(*a)?;
                let one = self.const_vreg(1);
                self.touch(&[Src::Reg(r)]);
                let d = self.new_vreg(RClass::V1);
                self.push(MInst::new(MOp::VXorB32).def(d).srcreg(r).srcreg(one));
                self.val.insert(dst, d);
            }
            // exact mode: a select on an SGPR-pair lane mask is `v_cndmask_b32_e64 d, b, a, s[..]` (inline constants / one SGPR allowed)
            Op::Select { cond: Opnd::Val(c), a, b, .. } if self.exact && self.mask_i1.contains(c) => {
                let m = *self.val.get(c).ok_or("mask not lowered")?;
                let mut opnd = |me: &mut Self, o: Opnd| -> Result<Src, String> {
                    if let Some(k) = me.const_bits(o) {
                        if is_inline_const(k) {
                            return Ok(Src::Imm(k));
                        }
                    }
                    if let Some(s) = me.sgpr_src(o) {
                        return Ok(Src::Reg(s));
                    }
                    Ok(Src::Reg(me.as_v1(o)?))
                };
                let (sb, sa) = (opnd(self, *b)?, opnd(self, *a)?);
                let mut regs: Vec<Src> = [sb, sa].into_iter().filter(|s| matches!(s, Src::Reg(_))).collect();
                regs.push(Src::Reg(m));
                self.touch(&regs);
                let d = self.new_vreg(RClass::V1);
                self.push(MInst::new(MOp::VCndmaskM).def(d).src(sb).src(sa).srcreg(m));
                self.val.insert(dst, d);
            }
            Op::Select { ty, cond, a, b } => {
                let rc = self.as_v1(*cond)?;
                self.touch(&[Src::Reg(rc)]);
                // consecutive selects on one condition share its compare: VCC still holds it unless something wrote VCC since
                // (gfx1250, opt-in lowering token `selvcc` until validated on hardware and against llvm-mc; the scheduler / hazard passes see the
                // VCC dependence of every v_cndmask)
                let on = crate::target::cur().name == "gfx1250" && self.opt_here("selvcc");
                let reuse = on && matches!(cond, Opnd::Val(v) if self.vcc_cond == Some(*v));
                if !reuse {
                    let zero = self.const_vreg(0);
                    self.push(MInst::new(MOp::VCmpNeI32).srcreg(rc).srcreg(zero));
                    if let Opnd::Val(v) = cond {
                        self.vcc_cond = Some(*v);
                    }
                }
                let ra = match ty {
                    DType::Ptr => return Err("select of pointers is not supported".to_string()),
                    _ => self.as_v1(*a)?,
                };
                // (no SGPR operand here: v_cndmask_b32_e32 reads vcc through the constant bus, so an SGPR source would be a second read)
                let b_src = match (opt_on("imm"), self.const_bits(*b)) {
                    // (also 0: cmpfold / dce_cmp_pairs act only on the materialisations `cmp_i1` registers in MAT01, not on this select's shape)
                    (true, Some(k)) if is_inline_const(k) => Src::Imm(k),
                    _ => Src::Reg(self.as_v1(*b)?),
                };
                let d = self.new_vreg(RClass::V1);
                self.push(MInst::new(MOp::VCndmask).def(d).src(b_src).srcreg(ra));
                self.val.insert(dst, d);
            }
            // exact mode: a wave-uniform pointer add on an SGPR pair stays scalar (`s_add_u32` + `s_addc_u32`), e.g. a buffer descriptor base
            // built from a kernarg pointer plus a uniform offset (the vendor's form)
            // (gfx1250: also outside exact mode, e.g. a tensor descriptor's global address)
            Op::PtrAdd { base: base @ (Opnd::Val(_) | Opnd::Var(_)), byte_off }
                if (self.exact || (crate::target::cur().name == "gfx1250" && self.uniform.contains(&dst)))
                    && self.s2_of(*base).is_some()
                    && (self.sgpr_src(*byte_off).is_some() || self.const_bits(*byte_off).is_some()) =>
            {
                let rb = self.s2_of(*base).unwrap();
                let off = match self.sgpr_src(*byte_off) {
                    Some(s) => Src::Reg(s),
                    None => Src::Imm(self.const_bits(*byte_off).unwrap()),
                };
                let mut regs = vec![Src::Reg(rb)];
                if let Src::Reg(_) = off {
                    regs.push(off);
                }
                self.touch(&regs);
                let d = self.new_vreg(RClass::S2);
                let (dlo, dhi) = (self.sub_alias(d, 0, RClass::S1), self.sub_alias(d, 1, RClass::S1));
                let (blo, bhi) = (self.sub_alias(rb, 0, RClass::S1), self.sub_alias(rb, 1, RClass::S1));
                self.push(MInst::new(MOp::SAddU32).def(dlo).srcreg(blo).src(off));
                self.push(MInst::new(MOp::SAddcU32).def(dhi).srcreg(bhi).src(Src::Imm(0)));
                self.val.insert(dst, d);
            }
            // exact mode: a per-lane address over an SGPR-pair pointer is formed by its loads (the SADDR form), not here
            Op::PtrAdd { base: Opnd::Val(b), .. } if self.exact && self.val.get(b).map_or(false, |r| self.mir.vreg_class(*r) == RClass::S2) => {}
            Op::PtrAdd { base, byte_off } => {
                let rb = self.as_v2(*base)?;
                let ro = self.as_v1(*byte_off)?;
                self.touch(&[Src::Reg(ro)]);
                let d = self.new_vreg(RClass::V2);
                self.push(MInst::new(MOp::VPtrAdd).def(d).srcreg(rb).srcreg(ro));
                self.val.insert(dst, d);
            }
            Op::LoadU16 { base, byte_off } => {
                let rb = self.as_v2(*base)?;
                let d = self.new_vreg(RClass::V1);
                self.push(
                    MInst::new(MOp::GlobalLoadU16).def(d).srcreg(rb).imm(*byte_off as i64),
                );
                self.pending_vmem.push(self.mir.canon(d));
                self.val.insert(dst, d);
            }
            Op::LoadF32 { base, byte_off } => {
                let d = self.new_vreg(RClass::V1);
                let rb = self.as_v2(*base)?;
                self.push(MInst::new(MOp::GlobalLoadF32).def(d).srcreg(rb).imm(*byte_off as i64));
                self.pending_vmem.push(self.mir.canon(d));
                self.val.insert(dst, d);
            }
            Op::LoadF32Coherent { base, byte_off } => {
                let d = self.new_vreg(RClass::V1);
                let rb = self.as_v2(*base)?;
                self.push(MInst::new(MOp::GlobalLoadF32Sc1).def(d).srcreg(rb).imm(*byte_off as i64));
                self.pending_vmem.push(self.mir.canon(d));
                self.val.insert(dst, d);
            }
            Op::BufferRsrc { base, num_records } => {
                let br = match *base {
                    Opnd::Val(bv) => *self.val.get(&bv).ok_or_else(|| format!("value v{bv} not lowered"))?,
                    Opnd::Var(w) if self.exact => *self.vars.get(w.0 as usize).ok_or("variable not lowered")?,
                    _ => return Err("buffer descriptor base must be a kernarg pointer value".to_string()),
                };
                if self.mir.vreg_class(br) != RClass::S2 {
                    return Err("buffer descriptor base must be a scalar (kernarg) pointer: a per-lane pointer cannot form a descriptor".to_string());
                }
                self.touch(&[Src::Reg(br)]);
                let d = self.new_vreg(RClass::S4);
                self.push(MInst::new(MOp::SBufferRsrc).def(d).srcreg(br).imm(*num_records as i64));
                self.val.insert(dst, d);
            }
            Op::BufferRsrcDyn { base, num_records } => {
                let br = match *base {
                    Opnd::Val(bv) => *self.val.get(&bv).ok_or_else(|| format!("value v{bv} not lowered"))?,
                    Opnd::Var(w) if self.exact => *self.vars.get(w.0 as usize).ok_or("variable not lowered")?,
                    _ => return Err("buffer descriptor base must be a kernarg pointer value".to_string()),
                };
                if self.mir.vreg_class(br) != RClass::S2 {
                    return Err("buffer descriptor base must be a scalar (kernarg) pointer".to_string());
                }
                self.touch(&[Src::Reg(br)]);
                let d = self.new_vreg(RClass::S4);
                match self.s_operand(*num_records)? {
                    Src::Imm(k) => self.push(MInst::new(MOp::SBufferRsrc).def(d).srcreg(br).imm(k)),
                    Src::Reg(n) => {
                        self.touch(&[Src::Reg(n)]);
                        self.push(MInst::new(MOp::SBufferRsrcDyn).def(d).srcreg(br).srcreg(n));
                    }
                }
                self.val.insert(dst, d);
            }
            Op::BufferLoad { rsrc, voff, soff, imm, dwords } => {
                let (rr, vs, ss) = self.buffer_operands(*rsrc, *voff, *soff)?;
                let (cls, mop) = match dwords {
                    1 => (RClass::V1, MOp::BufferLoadDwordX1),
                    2 => (RClass::V2, MOp::BufferLoadDwordX2),
                    _ => (RClass::V4, MOp::BufferLoadDwordX4),
                };
                let d = self.new_vreg(cls);
                self.push(MInst::new(mop).def(d).srcreg(rr).src(vs).src(ss).imm(*imm as i64));
                self.pending_vmem.push(self.mir.canon(d));
                self.val.insert(dst, d);
            }
            Op::BufferLoadB128x2 { rsrc, voff, soff, imm_lo, imm_hi } => {
                let (rr, vs, ss) = self.buffer_operands(*rsrc, *voff, *soff)?;
                let d = self.new_vreg(RClass::V8);
                for (k, imm) in [(0u8, *imm_lo), (4u8, *imm_hi)] {
                    let part = self.alias_vreg(d, k, RClass::V4);
                    self.push(MInst::new(MOp::BufferLoadDwordX4).def(part).srcreg(rr).src(vs).src(ss).imm(imm as i64));
                }
                // one vmcnt entry per half
                self.pending_vmem.push(self.mir.canon(d));
                self.pending_vmem.push(self.mir.canon(d));
                self.val.insert(dst, d);
            }
            Op::AtomicAddU32 { base, byte_off, value } => {
                let d = self.new_vreg(RClass::V1);
                let rb = self.as_v2(*base)?;
                let rv = self.as_v1(*value)?;
                self.touch(&[Src::Reg(rv)]);
                self.push(MInst::new(MOp::GlobalAtomicAddRet).def(d).srcreg(rb).srcreg(rv).imm(*byte_off as i64));
                self.pending_vmem.push(self.mir.canon(d));
                self.val.insert(dst, d);
            }
            Op::LoadGlobalB128 { base, byte_off } => {
                let d = self.new_vreg(RClass::V4);
                let rb = self.as_v2(*base)?;
                self.push(MInst::new(MOp::GlobalLoadB128).def(d).srcreg(rb).imm(*byte_off as i64));
                self.pending_vmem.push(self.mir.canon(d));
                self.val.insert(dst, d);
            }
            Op::Frag2(a, b) => {
                let d = self.new_vreg(RClass::V2);
                for (i, o) in [*a, *b].into_iter().enumerate() {
                    let r = self.as_v1(o)?;
                    self.touch(&[Src::Reg(r)]);
                    self.push(MInst::new(MOp::VWriteSub).def(d).srcreg(r).imm(i as i64));
                }
                self.val.insert(dst, d);
            }
            Op::Permlane32SwapA { a, b } => {
                // in place on two registers: copies into the two result registers (no instruction when the author pinned them at the
                // operands' registers), then the swap writes both
                let (ra, rb) = (self.as_v1(*a)?, self.as_v1(*b)?);
                self.touch(&[Src::Reg(ra), Src::Reg(rb)]);
                let (la, lb) = (self.new_vreg(RClass::V1), self.new_vreg(RClass::V1));
                self.push(MInst::new(MOp::VMovB32).def(la).srcreg(ra));
                self.push(MInst::new(MOp::VMovB32).def(lb).srcreg(rb));
                self.push(MInst::new(MOp::VPermlane32Swap).def(la).srcreg(la).srcreg(lb));
                self.val.insert(dst, la);
                self.swap_second.insert(dst, lb);
            }
            Op::SysVal { op, imm } => {
                tdm_target()?;
                let d = self.new_vreg(if matches!(op, amdgpu_dsl::SysValOp::GetPc | amdgpu_dsl::SysValOp::ShaderCycles) { RClass::S2 } else { RClass::S1 });
                let mut inst = MInst::new(MOp::SSysVal).def(d).imm((*op as i64) | ((*imm as i64 & 0xffff) << 8));
                inst.pin = true;
                self.push(inst);
                self.uniform.insert(dst);
                self.val.insert(dst, d);
            }
            Op::Salu { op, a, b } => {
                tdm_target()?;
                let wide = matches!(op, amdgpu_dsl::SaluOp::AddNcU64 | amdgpu_dsl::SaluOp::MovB64);
                let opnd = |me: &mut Self, o: Opnd| -> Result<Src, String> {
                    if wide {
                        let r = me.s_tuple(o, RClass::S2)?;
                        Ok(Src::Reg(r))
                    } else {
                        me.s_operand(o)
                    }
                };
                // (MovB64 has no second operand)
                let sa = opnd(self, *a)?;
                let sb = if *op == amdgpu_dsl::SaluOp::MovB64 { Src::Imm(0) } else { opnd(self, *b)? };
                let regs: Vec<Src> = [sa, sb].into_iter().filter(|x| matches!(x, Src::Reg(_))).collect();
                self.touch(&regs);
                let d = self.new_vreg(if wide { RClass::S2 } else { RClass::S1 });
                let mop = match op {
                    amdgpu_dsl::SaluOp::AddCoI32 => MOp::SAddCoI32,
                    amdgpu_dsl::SaluOp::SubCoI32 => MOp::SSubCoI32,
                    amdgpu_dsl::SaluOp::BfeU32 => MOp::SBfeU32,
                    amdgpu_dsl::SaluOp::Bitset0 => MOp::SBitset0,
                    amdgpu_dsl::SaluOp::Bitset1 => MOp::SBitset1,
                    amdgpu_dsl::SaluOp::AddNcU64 => MOp::SAddNcU64,
                    amdgpu_dsl::SaluOp::MovB64 => MOp::SMovB64Pair,
                    amdgpu_dsl::SaluOp::AddCoU32 => MOp::SAddU32,
                    amdgpu_dsl::SaluOp::AddCoCiU32 => MOp::SAddcU32,
                };
                if matches!(op, amdgpu_dsl::SaluOp::Bitset0 | amdgpu_dsl::SaluOp::Bitset1) {
                    // in place: the result register starts as a (a copy that vanishes when the author pinned both at one register)
                    let w = self.author_words.pop_front();
                    self.push(MInst::new(MOp::SMovB32).def(d).src(sa));
                    if let Some(w) = w {
                        self.author_words.push_front(w);
                    }
                    self.push(MInst::new(mop).def(d).srcreg(d).src(sb));
                } else {
                    self.push(MInst::new(mop).def(d).src(sa).src(sb));
                }
                self.uniform.insert(dst);
                self.val.insert(dst, d);
            }
            Op::Permlane16SwapA { a, b } => {
                let (ra, rb) = (self.as_v1(*a)?, self.as_v1(*b)?);
                self.touch(&[Src::Reg(ra), Src::Reg(rb)]);
                let (la, lb) = (self.new_vreg(RClass::V1), self.new_vreg(RClass::V1));
                let w = self.author_words.pop_front();
                self.push(MInst::new(MOp::VMovB32).def(la).srcreg(ra));
                self.push(MInst::new(MOp::VMovB32).def(lb).srcreg(rb));
                if let Some(w) = w {
                    self.author_words.push_front(w);
                }
                self.push(MInst::new(MOp::VPermlane16Swap).def(la).srcreg(la).srcreg(lb));
                self.val.insert(dst, la);
                self.swap_second.insert(dst, lb);
            }
            Op::CvtPkFp8Half { old, a, b, hi } => {
                // a 16-bit write: the result register starts as `old` (a copy that vanishes when pinned at old's register)
                tdm_target()?;
                let (sa, sb) = self.exact_srcs(*a, *b)?;
                let d = self.new_vreg(RClass::V1);
                match old {
                    Some(o) => {
                        let ro = self.as_v1(*o)?;
                        self.touch(&[Src::Reg(ro)]);
                        // (the in-place copy is no instruction when pinned: the author's words belong to the conversion)
                        let w = self.author_words.pop_front();
                        self.push(MInst::new(MOp::VMovB32).def(d).srcreg(ro));
                        if let Some(w) = w {
                            self.author_words.push_front(w);
                        }
                        self.push(MInst::new(MOp::VCvtPkFp8F32Half).def(d).srcreg(d).src(sa).src(sb).imm(*hi as i64));
                    }
                    None => self.push(MInst::new(MOp::VCvtPkFp8F32Half).def(d).src(sa).src(sb).imm(*hi as i64)),
                }
                self.val.insert(dst, d);
            }
            Op::VAddU64 { a, b } => {
                tdm_target()?;
                // (a uniform pair stays an SGPR source of the VALU add)
                let pair = |me: &mut Self, o: Opnd| -> Result<VReg, String> {
                    let r = match o {
                        Opnd::Val(v) => me.val.get(&v).copied(),
                        Opnd::Var(v) => me.vars.get(v.0 as usize).copied(),
                        _ => None,
                    };
                    match r {
                        Some(r) if me.mir.vreg_class(r) == RClass::S2 => Ok(r),
                        _ => me.as_v2(o),
                    }
                };
                let (ra, rb) = (pair(self, *a)?, pair(self, *b)?);
                self.touch(&[Src::Reg(ra), Src::Reg(rb)]);
                let d = self.new_vreg(RClass::V2);
                self.push(MInst::new(MOp::VAddNcU64).def(d).srcreg(ra).srcreg(rb));
                self.val.insert(dst, d);
            }
            Op::SBufferLoad { rsrc, soff, imm } => {
                tdm_target()?;
                let rr = self.s_tuple(*rsrc, RClass::S4)?;
                let so = self.s_operand(*soff)?;
                if let Src::Reg(x) = so {
                    self.touch(&[Src::Reg(x)]);
                }
                let d = self.new_vreg(RClass::S1);
                self.push(MInst::new(MOp::SBufferLoadB32).def(d).srcreg(rr).src(so).imm(*imm as i64));
                self.pending_smem.push(self.mir.canon(d));
                self.uniform.insert(dst);
                self.val.insert(dst, d);
            }
            Op::SwapA { a, b } => {
                // in place on two registers (as Permlane32SwapA): copies into the result registers vanish when the author pinned them there
                tdm_target()?;
                let (ra, rb) = (self.as_v1(*a)?, self.as_v1(*b)?);
                self.touch(&[Src::Reg(ra), Src::Reg(rb)]);
                let (la, lb) = (self.new_vreg(RClass::V1), self.new_vreg(RClass::V1));
                let w = self.author_words.pop_front();
                self.push(MInst::new(MOp::VMovB32).def(la).srcreg(ra));
                self.push(MInst::new(MOp::VMovB32).def(lb).srcreg(rb));
                if let Some(w) = w {
                    self.author_words.push_front(w);
                }
                self.push(MInst::new(MOp::VSwapB32).def(la).srcreg(la).srcreg(lb));
                self.val.insert(dst, la);
                self.swap_second.insert(dst, lb);
            }
            Op::Permlane32SwapB { swap: Opnd::Val(s) } => {
                let r = *self.swap_second.get(s).ok_or("Permlane32SwapB: the operand is not a Permlane32SwapA")?;
                self.val.insert(dst, r);
            }
            Op::Permlane32SwapB { .. } => return Err("Permlane32SwapB: the operand must be a Permlane32SwapA value".into()),
            Op::Permlane32Swap { a, b } => {
                let (ra, rb) = (self.as_v1(*a)?, self.as_v1(*b)?);
                self.touch(&[Src::Reg(ra), Src::Reg(rb)]);
                let d = self.new_vreg(RClass::V2);
                let lo = self.alias_vreg(d, 0, RClass::V1);
                let hi = self.alias_vreg(d, 1, RClass::V1);
                self.push(MInst::new(MOp::VMovB32).def(lo).srcreg(ra));
                self.push(MInst::new(MOp::VMovB32).def(hi).srcreg(rb));
                // both operands are written: lo = [a 0..31, b 0..31], hi = [a 32..63, b 32..63]
                self.push(MInst::new(MOp::VPermlane32Swap).def(lo).srcreg(lo).srcreg(hi));
                self.val.insert(dst, d);
            }
            Op::VarSlice4 { var, idx } => {
                let v = *self.vars.get(var.0 as usize).ok_or("var not lowered")?;
                self.touch(&[Src::Reg(v)]);
                let d = self.sub_alias(v, 4 * *idx, RClass::V4);
                self.val.insert(dst, d);
            }
            Op::VarSlice8 { var, half } => {
                let v = *self.vars.get(var.0 as usize).ok_or("var not lowered")?;
                self.touch(&[Src::Reg(v)]);
                let d = self.sub_alias(v, 8 * *half, RClass::V8);
                self.val.insert(dst, d);
            }
            Op::Frag2Lane { frag, index } => {
                let f = self.as_v2(*frag)?;
                let d = self.sub_alias(f, *index, RClass::V1); // `f` may itself be a view (var_slice4 / frag_slice): keep its offset
                self.val.insert(dst, d);
            }
            Op::Frag4(a, b, c, e) => {
                let d = self.new_vreg(RClass::V4);
                for (i, o) in [*a, *b, *c, *e].into_iter().enumerate() {
                    let r = self.as_v1(o)?;
                    self.touch(&[Src::Reg(r)]);
                    self.push(MInst::new(MOp::VWriteSub).def(d).srcreg(r).imm(i as i64));
                }
                self.val.insert(dst, d);
            }
            Op::Frag4Lane { frag, index } => {
                let f = self.as_v4(*frag)?;
                let d = self.sub_alias(f, *index, RClass::V1); // `f` may itself be a view (var_slice4 / frag_slice): keep its offset
                self.val.insert(dst, d);
            }
            Op::MfmaF16 { a, b, c } => {
                let ra = self.as_v2(*a)?;
                let rb = self.as_v2(*b)?;
                let rc = self.as_v4(*c)?;
                let d = self.new_vreg(RClass::V4);
                // gfx9 MFMA accumulates in place: D and C are the same registers,
                // so materialise the incoming accumulator into D first.
                self.copy_reg(d, rc)?;
                self.push(
                    MInst::new(MOp::VMfma16x16x16F16)
                        .def(d)
                        .srcreg(ra)
                        .srcreg(rb)
                        .srcreg(d),
                );
                self.val.insert(dst, d);
            }
            Op::LoadLdsTrB8 { addr } => {
                let (a, off) = self.lds_addr(*addr)?;
                let d = self.new_vreg(RClass::V2);
                self.push(MInst::new(MOp::LdsReadB64TrB8).def(d).srcreg(a).imm(off));
                self.pending_lds.push(self.mir.canon(d));
                self.val.insert(dst, d);
            }
            Op::LoadLdsTr16B128 { addr } => {
                if crate::target::cur().name != "gfx1250" {
                    return Err(format!("ds_load_tr16_b128 needs --target gfx1250 (compiling for {})", crate::target::cur().name));
                }
                let (a, off) = self.lds_addr(*addr)?;
                let d = self.new_vreg(RClass::V4);
                self.push(MInst::new(MOp::LdsReadTr16B128).def(d).srcreg(a).imm(off));
                self.pending_lds.push(self.mir.canon(d));
                self.val.insert(dst, d);
            }
            Op::LoadLdsTr4B64 { addr } => {
                if crate::target::cur().name != "gfx1250" {
                    return Err(format!("ds_load_tr4_b64 needs --target gfx1250 (compiling for {})", crate::target::cur().name));
                }
                let (a, off) = self.lds_addr(*addr)?;
                let d = self.new_vreg(RClass::V2);
                self.push(MInst::new(MOp::LdsReadTr4B64).def(d).srcreg(a).imm(off));
                self.pending_lds.push(self.mir.canon(d));
                self.val.insert(dst, d);
            }
            Op::LoadLdsB128 { addr } => {
                let (a, off) = self.lds_addr(*addr)?;
                let d = self.new_vreg(RClass::V4);
                self.push(MInst::new(MOp::LdsReadB128).def(d).srcreg(a).imm(off));
                self.pending_lds.push(self.mir.canon(d));
                self.val.insert(dst, d);
            }
            Op::DppQuadPerm { x, perm } => {
                let r = self.as_v1(*x)?;
                self.touch(&[Src::Reg(r)]);
                let d = self.new_vreg(RClass::V1);
                let ctl = perm[0] as i64 | (perm[1] as i64) << 2 | (perm[2] as i64) << 4 | (perm[3] as i64) << 6;
                self.push(MInst::new(MOp::VMovDpp).def(d).srcreg(r).imm(ctl));
                self.val.insert(dst, d);
            }
            // readfirstlane(x + c) = readfirstlane(x) + c (wrapping): the scalar add folds into its consumer (e.g. the M0 write of an LDS DMA, which
            // then hoists) and the readfirstlane reads an older value (no VALU -> readfirstlane wait states)
            Op::ReadFirstLane(Opnd::Val(a))
                if matches!(self.defs.get(a), Some(Op::AddI32(Opnd::Val(_), Opnd::I32(_))) | Some(Op::AddI32(Opnd::I32(_), Opnd::Val(_))))
                    =>
            {
                let (x, c) = match self.defs.get(a) {
                    Some(Op::AddI32(Opnd::Val(x), Opnd::I32(c))) | Some(Op::AddI32(Opnd::I32(c), Opnd::Val(x))) => (*x, *c),
                    _ => unreachable!(),
                };
                let rx = match self.val.get(&x) {
                    Some(r) if self.mir.vreg_class(*r) == RClass::S1 => *r,
                    _ => {
                        let r = self.as_v1(Opnd::Val(x))?;
                        self.touch(&[Src::Reg(r)]);
                        let s = self.new_vreg(RClass::S1);
                        self.push(MInst::new(MOp::VReadFirstLane).def(s).srcreg(r));
                        s
                    }
                };
                let d = self.new_vreg(RClass::S1);
                self.push(MInst::new(MOp::SAddU32).def(d).srcreg(rx).src(Src::Imm(c as i64)));
                self.val.insert(dst, d);
            }
            Op::ReadFirstLane(a) => {
                let r = self.as_v1(*a)?;
                self.touch(&[Src::Reg(r)]);
                let d = self.new_vreg(RClass::S1);
                self.push(MInst::new(MOp::VReadFirstLane).def(d).srcreg(r));
                self.val.insert(dst, d);
            }
            Op::LoadLdsB64 { addr } => {
                let (a, off) = self.lds_addr(*addr)?;
                let d = self.new_vreg(RClass::V2);
                self.push(MInst::new(MOp::LdsReadB64).def(d).srcreg(a).imm(off));
                self.pending_lds.push(self.mir.canon(d));
                self.val.insert(dst, d);
            }
            Op::LoadLdsB32 { addr } => {
                let (a, off) = self.lds_addr(*addr)?;
                let d = self.new_vreg(RClass::V1);
                self.push(MInst::new(MOp::LdsReadB32).def(d).srcreg(a).imm(off));
                self.pending_lds.push(self.mir.canon(d));
                self.val.insert(dst, d);
            }
            Op::MfmaF16Wide { a, b, c } | Op::MfmaBf16Wide { a, b, c } => {
                let bf16 = matches!(op, Op::MfmaBf16Wide { .. });
                let ra = self.as_v2(*a)?;
                let rb = self.as_v2(*b)?;
                if self.is_zero_frag(c) {
                    // D = A x B: the accumulator is the inline constant 0 (no zero fragment, no copy)
                    let d = self.new_vreg(RClass::V16);
                    self.push(MInst::new(if bf16 { MOp::VMfma32x32x8Bf16Z } else { MOp::VMfma32x32x8F16Z }).def(d).srcreg(ra).srcreg(rb));
                    self.val.insert(dst, d);
                    return Ok(());
                }
                let rc = self.as_v16(*c)?;
                let (d, cr) = self.mfma_acc(rc, RClass::V16, false)?;
                self.push(
                    MInst::new(if bf16 { MOp::VMfma32x32x8Bf16 } else { MOp::VMfma32x32x8F16 })
                        .def(d)
                        .srcreg(ra)
                        .srcreg(rb)
                        .srcreg(cr),
                );
                self.val.insert(dst, d);
            }
            Op::CvtPknormU16(a, b) => {
                let ra = self.as_v1(*a)?;
                let rb = self.as_v1(*b)?;
                let d = self.new_vreg(RClass::V1);
                self.push(
                    MInst::new(MOp::VCvtPknormU16)
                        .def(d)
                        .srcreg(ra)
                        .srcreg(rb),
                );
                self.val.insert(dst, d);
            }
            Op::CatFrag8(lo, hi) => {
                let lo_r = self.as_v4(*lo)?;
                let hi_r = self.as_v4(*hi)?;
                let d = self.new_vreg(RClass::V8);
                for i in 0..4u8 {
                    let s = self.alias_vreg(lo_r, i, RClass::V1);
                    let a = self.alias_vreg(d, i, RClass::V1);
                    self.push(MInst::new(MOp::VMovB32).def(a).srcreg(s));
                }
                for i in 0..4u8 {
                    let s = self.alias_vreg(hi_r, i, RClass::V1);
                    let a = self.alias_vreg(d, i + 4, RClass::V1);
                    self.push(MInst::new(MOp::VMovB32).def(a).srcreg(s));
                }
                self.val.insert(dst, d);
            }
            Op::LoadLdsTr4B8 { addrs } => {
                let d = self.new_vreg(RClass::V8);
                for (r, ad) in addrs.iter().enumerate() {
                    let (a, off) = self.lds_addr(*ad)?;
                    let part = self.alias_vreg(d, (2 * r) as u8, RClass::V2);
                    self.push(MInst::new(MOp::LdsReadB64TrB8).def(part).srcreg(a).imm(off));
                }
                for _ in 0..addrs.len() {
                    self.pending_lds.push(d);
                }
                self.val.insert(dst, d);
            }
            Op::LoadLdsB128x2 { lo, hi } => {
                let d = self.new_vreg(RClass::V8);
                let (a_lo, off_lo) = self.lds_addr(*lo)?;
                let part_lo = self.alias_vreg(d, 0, RClass::V4);
                self.push(MInst::new(MOp::LdsReadB128).def(part_lo).srcreg(a_lo).imm(off_lo));
                let (a_hi, off_hi) = self.lds_addr(*hi)?;
                let part_hi = self.alias_vreg(d, 4, RClass::V4);
                self.push(MInst::new(MOp::LdsReadB128).def(part_hi).srcreg(a_hi).imm(off_hi));
                self.pending_lds.push(d);
                self.pending_lds.push(d);
                self.val.insert(dst, d);
            }            Op::Frag8(a, b, c, d, e, f, g, h) => {
                let v = self.new_vreg(RClass::V8);
                let ops8 = [*a, *b, *c, *d, *e, *f, *g, *h];
                for (i, o) in ops8.into_iter().enumerate() {
                    let al = self.alias_vreg(v, i as u8, RClass::V1);
                    let retargeted = match o {
                        Opnd::Val(ov) => self.retarget_producer(ov, al),
                        _ => false,
                    };
                    if !retargeted {
                        let r = self.as_v1(o)?;
                        self.touch(&[Src::Reg(r)]);
                        self.push(MInst::new(MOp::VMovB32).def(al).srcreg(r));
                    }
                }
                self.val.insert(dst, v);
            }
            Op::MfmaFp8_32x32x64 { a, b, c } => {
                let ra = self.as_v8(*a)?;
                let rb = self.as_v8(*b)?;
                if self.is_zero_frag(c) {
                    let d = self.new_vreg(RClass::V16);
                    self.push(MInst::new(MOp::VMfma32x32x64Fp8Z).def(d).srcreg(ra).srcreg(rb));
                    self.val.insert(dst, d);
                    return Ok(());
                }
                let rc = self.as_v16(*c)?;
                let reusable = matches!(
                    c,
                    Opnd::Val(cv) if self.use_counts.get(cv).copied() == Some(1)
                        && matches!(self.defs.get(cv), Some(Op::MfmaScaleFp8_32x32x64 { .. }) | Some(Op::MfmaFp8_32x32x64 { .. }))
                );
                let (d, cr) = self.mfma_acc(rc, RClass::V16, reusable)?;
                self.push(MInst::new(MOp::VMfma32x32x64Fp8).def(d).srcreg(ra).srcreg(rb).srcreg(cr));
                self.val.insert(dst, d);
            }
            Op::MfmaScaleFp8_32x32x64 { a, b, c, scale_a, scale_b } => {
                let ra = self.as_v8(*a)?;
                let rb = self.as_v8(*b)?;
                let c_is_zero = self.is_zero_frag(c);
                let sa = self.as_v1(*scale_a)?;
                let sb = self.as_v1(*scale_b)?;
                if c_is_zero {
                    // D = A x B: the accumulator is the inline constant 0, nothing to initialise
                    let d = self.new_vreg(RClass::V16);
                    self.push(
                        MInst::new(MOp::VMfmaScale32x32x64Fp8Z)
                            .def(d)
                            .srcreg(ra)
                            .srcreg(rb)
                            .srcreg(sa)
                            .srcreg(sb),
                    );
                    self.val.insert(dst, d);
                    return Ok(());
                }
                let (d, cr) = if c_is_zero {
                    let z = self.fresh_zero16();
                    (z, z)
                } else {
                    let rc = self.as_v16(*c)?;
                    // A single-use accumulator produced by an MFMA or a fragment build can be
                    // updated in place: no copy and no second sixteen-dword live range.
                    let reusable = matches!(
                        c,
                        Opnd::Val(cv)
                            if self.use_counts.get(cv).copied() == Some(1)
                                && matches!(
                                    self.defs.get(cv),
                                    Some(Op::MfmaScaleFp8_32x32x64 { .. })
                                )
                    );
                    self.mfma_acc(rc, RClass::V16, reusable)?
                };
                self.push(
                    MInst::new(MOp::VMfmaScale32x32x64Fp8)
                        .def(d)
                        .srcreg(ra)
                        .srcreg(rb)
                        .srcreg(cr)
                        .srcreg(sa)
                        .srcreg(sb),
                );
                self.val.insert(dst, d);
            }
            Op::Asm { block, inputs } => {
                self.lower_asm(Some(dst), block, inputs, &[])?;
            }
            Op::SmfmacFp8_16x16x128 { a, b, idx, c } => {
                // Sparse MFMA: the accumulator D is also the input C. A (4 dwords) is the
                // 2:4-compressed operand, B (8 dwords) the dense matrix, idx a single dword.
                let ra = self.as_v4(*a)?;
                let rb = self.as_v8(*b)?;
                let ri = self.as_v1(*idx)?;
                let c_is_zero = matches!(
                    c,
                    Opnd::Val(cv) if matches!(self.defs.get(cv), Some(Op::FragZero { ty: DType::Frag4 }))
                );
                let d = if c_is_zero {
                    let d = self.new_vreg(RClass::V4);
                    let zero = self.const_vreg(0);
                    for i in 0..4i64 {
                        self.push(MInst::new(MOp::VWriteSub).def(d).srcreg(zero).imm(i));
                    }
                    d
                } else {
                    let rc = self.as_v4(*c)?;
                    // In-place accumulation when the accumulator has no other use.
                    let reusable = matches!(
                        c,
                        Opnd::Val(cv)
                            if self.use_counts.get(cv).copied() == Some(1)
                                && matches!(
                                    self.defs.get(cv),
                                    Some(Op::SmfmacFp8_16x16x128 { .. }) | Some(Op::Frag4(..))
                                )
                    );
                    if reusable {
                        rc
                    } else {
                        let d = self.new_vreg(RClass::V4);
                        self.copy_reg(d, rc)?;
                        d
                    }
                };
                self.push(
                    // srcs: A, B, SRC2 (sparse index) and the implicit in-place accumulator C (== D), so that liveness,
                    // the scheduler and the hazard passes see that the instruction reads D.
                    MInst::new(MOp::VSmfmac16x16x128Fp8)
                        .def(d)
                        .srcreg(ra)
                        .srcreg(rb)
                        .srcreg(ri)
                        .srcreg(d),
                );
                self.val.insert(dst, d);
            }
            Op::Frag16Lane { frag, index } => {
                // Any multi-dword fragment: read the requested dword.
                let f = match frag {
                    Opnd::Val(v) => {
                        let r = *self.val.get(v).ok_or_else(|| format!("value v{v} not lowered"))?;
                        self.touch(&[Src::Reg(r)]);
                        r
                    }
                    other => self.as_v16(*other)?,
                };
                let d = self.sub_alias(f, *index, RClass::V1); // `f` may itself be a view (var_slice4 / frag_slice): keep its offset
                self.val.insert(dst, d);
            }
            Op::Frag2Dup(a) => {
                let ra = self.as_v1(*a)?;
                self.touch(&[Src::Reg(ra)]);
                let d = self.new_vreg(RClass::V2);
                let d0 = self.sub_alias(d, 0, RClass::V1);
                let d1 = self.sub_alias(d, 1, RClass::V1);
                // `dupfold`: a single-use source defined in this block writes the pair's low dword directly (one copy instead of two)
                let single = matches!(a, Opnd::Val(v) if self.read_counts.get(v).copied() == Some(1) && self.use_counts.get(v).copied() == Some(1));
                if single && opt_on("dupfold") && self.retarget_def(ra, d, 0, RClass::V1) {
                    self.push(MInst::new(MOp::VMovB32).def(d1).srcreg(d0));
                } else {
                    self.push(MInst::new(MOp::VMovB32).def(d0).srcreg(ra));
                    self.push(MInst::new(MOp::VMovB32).def(d1).srcreg(ra));
                }
                self.val.insert(dst, d);
            }
            Op::CvtPknormP8x4(a, b, c, e, sc) => {
                let ra = self.as_v1(*a)?;
                let rb = self.as_v1(*b)?;
                let rc = self.as_v1(*c)?;
                let re = self.as_v1(*e)?;
                let rs = self.as_v1(*sc)?;
                self.touch(&[Src::Reg(ra), Src::Reg(rb), Src::Reg(rc), Src::Reg(re), Src::Reg(rs)]);
                let u0 = self.new_vreg(RClass::V1);
                let u1 = self.new_vreg(RClass::V1);
                self.push(MInst::new(MOp::VCvtPknormU16).def(u0).srcreg(ra).srcreg(rb));
                self.push(MInst::new(MOp::VCvtPknormU16).def(u1).srcreg(rc).srcreg(re));
                let d = self.new_vreg(RClass::V1);
                // low-half form writes bits 0..15; the high-half form keeps them
                self.push(MInst::new(MOp::VCvtPkFp8Lo).def(d).srcreg(u0).srcreg(rs));
                self.push(MInst::new(MOp::VCvtPkFp8Hi).def(d).srcreg(u1).srcreg(rs).srcreg(d));
                self.val.insert(dst, d);
            }
            Op::PartnerMaxF32(a) => {
                let ra = self.as_v1(*a)?;
                self.touch(&[Src::Reg(ra)]);
                let d1 = self.new_vreg(RClass::V1);
                let d2 = self.new_vreg(RClass::V1);
                // `dupfold`: a single-use source defined in this block is produced into d1 directly
                let single = matches!(a, Opnd::Val(v) if self.read_counts.get(v).copied() == Some(1) && self.use_counts.get(v).copied() == Some(1));
                let folded = single && opt_on("dupfold") && self.retarget_def(ra, d1, 0, RClass::V1);
                if folded {
                    self.push(MInst::new(MOp::VMovB32).def(d2).srcreg(d1));
                } else {
                    self.push(MInst::new(MOp::VMovB32).def(d1).srcreg(ra));
                    self.push(MInst::new(MOp::VMovB32).def(d2).srcreg(ra));
                }
                // afterwards d1 = [lo, lo], d2 = [hi, hi]
                self.push(MInst::new(MOp::VPermlane32Swap).def(d1).srcreg(d1).srcreg(d2));
                let r = self.new_vreg(RClass::V1);
                self.push(MInst::new(MOp::VMaxF32).def(r).srcreg(d1).srcreg(d2));
                self.val.insert(dst, r);
            }
            Op::PkAddF32(a, b) | Op::PkMulF32(a, b) => {
                let ra = self.as_v2(*a)?;
                let rb = self.as_v2(*b)?;
                self.touch(&[Src::Reg(ra), Src::Reg(rb)]);
                let d = self.new_vreg(RClass::V2);
                let mop = if matches!(op, Op::PkAddF32(..)) { MOp::VPkAddF32 } else { MOp::VPkMulF32 };
                self.push(MInst::new(mop).def(d).srcreg(ra).srcreg(rb));
                self.val.insert(dst, d);
            }
            Op::CvtPkFp8x4F32(a, b, c, e) => {
                let ra = self.as_v1(*a)?;
                let rb = self.as_v1(*b)?;
                let rc = self.as_v1(*c)?;
                let re = self.as_v1(*e)?;
                self.touch(&[Src::Reg(ra), Src::Reg(rb), Src::Reg(rc), Src::Reg(re)]);
                let d = self.new_vreg(RClass::V1);
                // the low-half form writes only 16 bits; the high-half form keeps them
                self.push(MInst::new(MOp::VCvtPkFp8F32).def(d).srcreg(ra).srcreg(rb));
                self.push(MInst::new(MOp::VCvtPkFp8F32Hi).def(d).srcreg(rc).srcreg(re).srcreg(d));
                self.val.insert(dst, d);
            }
            Op::FragZero { ty } => {
                // A zero Frag16 is rematerialised at each use (see as_v16) so that it never
                // stays live across a loop just because every iteration starts from it.
                if matches!(ty, DType::Frag16) {
                    return Ok(());
                }
                if self.exact && matches!(ty, DType::Frag2) {
                    // the vendor's `v_mov_b64 v[..], 0`
                    let d = self.new_vreg(RClass::V2);
                    self.push(MInst::new(MOp::VZeroSub2).def(d).imm(0));
                    self.val.insert(dst, d);
                    return Ok(());
                }
                let class = match ty {
                    DType::Frag2 => RClass::V2,
                    DType::Frag4 => RClass::V4,
                    DType::Frag16 => RClass::V16,
                    other => return Err(format!("frag_zero: unsupported type {}", other.name())),
                };
                let d = self.new_vreg(class);
                let zero = self.const_vreg(0);
                for i in 0..class.dwords() {
                    self.push(MInst::new(MOp::VWriteSub).def(d).srcreg(zero).imm(i as i64));
                }
                self.val.insert(dst, d);
            }
            Op::BitcastF32(a) | Op::BitcastI32(a) => {
                // Pure register reinterpretation: no instruction (an SGPR word stays in its SGPR when the value is uniform: exact mode)
                let r = match (self.uniform.contains(&dst), *a) {
                    (true, Opnd::Val(x)) if self.val.get(&x).map_or(false, |r| self.mir.vreg_class(*r) == RClass::S1) => self.val[&x],
                    (true, Opnd::Var(x)) if self.vars.get(x.0 as usize).map_or(false, |r| self.mir.vreg_class(*r) == RClass::S1) => self.vars[x.0 as usize],
                    _ => self.as_v1(*a)?,
                };
                self.val.insert(dst, r);
            }
        }
        Ok(())
    }

    /// Shift amounts can be an in-line literal or a register.
    fn shift_operand(&mut self, o: Opnd) -> Result<Src, String> {
        match o {
            Opnd::I32(i) => Ok(Src::Imm(i as i64)),
            other => {
                if opt_on("imm") {
                    if let Some(k) = self.const_of(other) {
                        return Ok(Src::Imm(k));
                    }
                }
                Ok(Src::Reg(self.as_v1(other)?))
            }
        }
    }

    /// The SGPR an operand already lives in: an S1 value or a scalar (uniform) loop variable. gfx9 VALU instructions read at most
    /// ONE distinct SGPR (constant bus limit 1) and only in src0 of the e32 forms; every user of this helper keeps to that.
    fn sgpr_src(&self, o: Opnd) -> Option<VReg> {
        match o {
            Opnd::Var(v) => self.vars.get(v.0 as usize).copied().filter(|r| self.mir.vreg_class(*r) == RClass::S1),
            o => self.scalar_reg(o),
        }
    }

    /// The SGPR a value already lives in (S1 class), if any.
    fn scalar_reg(&self, o: Opnd) -> Option<VReg> {
        let Opnd::Val(v) = o else { return None };
        if self.converted.contains_key(&v) {
            return None;
        }
        let r = *self.val.get(&v)?;
        (self.mir.vreg_class(r) == RClass::S1).then_some(r)
    }

    fn bin_v1(&mut self, dst: ValueId, op: MOp, a: Opnd, b: Opnd) -> Result<(), String> {
        // an f32 operand defined by `NegF32(x)`: read x with the source-negate modifier (VOP3)
        if matches!(op, MOp::VAddF32 | MOp::VSubF32 | MOp::VMulF32 | MOp::VMaxF32) {
            let neg_of = |me: &Self, o: Opnd| -> Option<Opnd> {
                if let Opnd::Val(v) = o {
                    if let Some(Op::NegF32(x)) = me.defs.get(&v) {
                        return Some(*x);
                    }
                }
                None
            };
            let (na, nb) = (neg_of(self, a), neg_of(self, b));
            if self.exact {
                let (s0, s1) = self.exact_srcs(na.unwrap_or(a), nb.unwrap_or(b))?;
                let d = self.new_vreg(RClass::V1);
                let mut inst = MInst::new(op).def(d).src(s0).src(s1);
                inst.neg = (na.is_some() as u8) | ((nb.is_some() as u8) << 1);
                self.push(inst);
                self.val.insert(dst, d);
                return Ok(());
            }
            if na.is_some() || nb.is_some() {
                let (a2, b2) = (na.unwrap_or(a), nb.unwrap_or(b));
                // VOP3 takes one scalar source (constant bus); the other operand in a VGPR
                let sa = self.sgpr_src(a2);
                let ra = match sa {
                    Some(s) => s,
                    None => self.as_v1(a2)?,
                };
                let rb = if sa.is_some() { self.as_v1(b2)? } else { self.sgpr_src(b2).map_or_else(|| self.as_v1(b2), Ok)? };
                self.touch(&[Src::Reg(ra), Src::Reg(rb)]);
                let d = self.new_vreg(RClass::V1);
                let mut inst = MInst::new(op).def(d).srcreg(ra).srcreg(rb);
                inst.neg = (na.is_some() as u8) | ((nb.is_some() as u8) << 1);
                self.push(inst);
                self.val.insert(dst, d);
                return Ok(());
            }
        }
        // exact mode: the author's operand order (e32 when encodable, else e64 - the emitter decides)
        if self.exact {
            let (s0, s1) = self.exact_srcs(a, b)?;
            let d = self.new_vreg(RClass::V1);
            self.push(MInst::new(op).def(d).src(s0).src(s1));
            self.val.insert(dst, d);
            return Ok(());
        }
        if opt_on("sgpr") {
            let vop3 = op == MOp::VMulLoU32;
            let commutative = op != MOp::VSubF32;
            let (sa, sb) = (self.sgpr_src(a), self.sgpr_src(b));
            let plan = match (sa, sb) {
                // both scalar: one operand stays in its SGPR, the other is moved (one v_mov instead of two)
                (Some(s), _) if self.const_bits(b).is_none() => Some((s, b, true)),
                (None, Some(s)) if self.const_bits(a).is_none() && (commutative || vop3) => Some((s, a, false)),
                // exact mode: an SGPR in src1 of a non-commutative op (the VOP3 form, emitted `_e64`)
                (None, Some(s)) if self.exact && self.const_bits(a).is_none() => Some((s, a, false)),
                _ => None,
            };
            if let Some((s, other, scalar_first)) = plan {
                let r = self.as_v1(other)?;
                self.touch(&[Src::Reg(r), Src::Reg(s)]);
                let d = self.new_vreg(RClass::V1);
                // the scalar first where the op is commutative or it IS the first operand; else (exact mode) the scalar stays the second operand
                let inst = if scalar_first || commutative {
                    MInst::new(op).def(d).srcreg(s).srcreg(r)
                } else {
                    MInst::new(op).def(d).srcreg(r).srcreg(s)
                };
                self.push(inst);
                self.val.insert(dst, d);
                return Ok(());
            }
        }
        if opt_on("imm") {
            let (ca, cb) = (self.const_bits(a), self.const_bits(b));
            let commutative = op != MOp::VSubF32;
            let pick = match (ca, cb) {
                (None, Some(k)) if commutative && imm_ok(op, k) => Some((k, a)),
                (Some(k), None) if imm_ok(op, k) => Some((k, b)),
                _ => None,
            };
            if let Some((k, other)) = pick {
                let r = self.as_v1(other)?;
                self.touch(&[Src::Reg(r)]);
                let d = self.new_vreg(RClass::V1);
                self.push(MInst::new(op).def(d).src(Src::Imm(k)).srcreg(r));
                self.val.insert(dst, d);
                return Ok(());
            }
        }
        let ra = self.as_v1(a)?;
        let rb = self.as_v1(b)?;
        self.touch(&[Src::Reg(ra), Src::Reg(rb)]);
        let d = self.new_vreg(RClass::V1);
        self.push(MInst::new(op).def(d).srcreg(ra).srcreg(rb));
        self.val.insert(dst, d);
        Ok(())
    }

    /// The register of an MFMA A / B operand of element type `t` (fp4 / 16-bit / i8: 4 dwords; fp6 / bf6: 6 dwords held in a Frag8; fp8 / bf8: 8).
    fn mma_operand(&mut self, k: amdgpu_dsl::MmaKind, t: amdgpu_dsl::MmaTy, o: Opnd) -> Result<VReg, String> {
        if k.operand_dwords(t) == 4 { self.as_v4(o) } else { self.as_v8(o) }
    }

    /// The data register of a store of `ty` (`hi`: the `_d16_hi` forms of 8 / 16-bit stores) and its MOp.
    fn store_value(&mut self, value: Opnd, ty: amdgpu_dsl::MemTy, hi: bool, pick: fn(amdgpu_dsl::MemTy, bool) -> Result<MOp, String>) -> Result<(VReg, MOp), String> {
        use amdgpu_dsl::MemTy as M;
        let mop = pick(ty, hi)?;
        let v = match ty {
            M::B64 => self.as_v2(value)?,
            M::B96 | M::B128 => self.as_v4(value)?,
            _ => self.as_v1(value)?,
        };
        Ok((v, mop))
    }

    /// Address register and `offset0 | offset1 << 8` of a two-address DS access: a constant part of the address is folded into the offsets
    /// when it is a multiple of the stride and both offsets stay within 8 bits, else it is added to the address.
    fn lds2_addr(&mut self, addr: Opnd, off0: u8, off1: u8, b64: bool, st64: bool) -> Result<(VReg, i64), String> {
        let (a, off) = self.lds_addr(addr)?;
        let unit = (if b64 { 8 } else { 4 }) * (if st64 { 64 } else { 1 });
        let (o0, o1) = (off0 as i64, off1 as i64);
        if off == 0 {
            return Ok((a, o0 | (o1 << 8)));
        }
        if off % unit == 0 && o0 + off / unit <= 255 && o1 + off / unit <= 255 && off > 0 {
            let k = off / unit;
            return Ok((a, (o0 + k) | ((o1 + k) << 8)));
        }
        let d = self.new_vreg(RClass::V1);
        self.touch(&[Src::Reg(a)]);
        self.push(MInst::new(MOp::VAddU32).def(d).src(Src::Imm(off)).srcreg(a));
        Ok((d, o0 | (o1 << 8)))
    }

    /// A VALU op with plain V1 operands (constants materialised; e32 / VOP3 forms both accept them).
    /// Exact mode: the two sources of a VALU op in the form the author wrote: src0 a constant (inline or literal), an SGPR or a VGPR;
    /// src1 an inline constant or an SGPR (both make the VOP3 `_e64` encoding) or a VGPR; at most one SGPR / literal (constant bus).
    /// A compare source in the VOP3 form: an inline constant, an SGPR or a VGPR.
    fn cmp_src(&mut self, o: Opnd) -> Result<Src, String> {
        if let Some(k) = self.const_bits(o) {
            if is_inline_const(k) {
                return Ok(Src::Imm(k));
            }
        }
        if let Some(s) = self.sgpr_src(o) {
            return Ok(Src::Reg(s));
        }
        Ok(Src::Reg(self.as_v1(o)?))
    }

    fn exact_srcs(&mut self, a: Opnd, b: Opnd) -> Result<(Src, Src), String> {
        let s0 = match (self.const_bits(a), self.sgpr_src(a)) {
            (Some(k), _) => Src::Imm(k),
            (None, Some(s)) => Src::Reg(s),
            _ => Src::Reg(self.as_v1(a)?),
        };
        let bus0 = match s0 {
            Src::Imm(k) => !is_inline_const(k),
            Src::Reg(r) => !self.mir.vreg_class(r).is_vector(),
        };
        let s1 = match (self.const_bits(b), self.sgpr_src(b)) {
            (Some(k), _) if is_inline_const(k) => Src::Imm(k),
            // gfx1250 VOP3 (the author's e64): one literal in any source
            (Some(k), _) if self.in_e64 && !bus0 && crate::target::cur().name == "gfx1250" => Src::Imm(k),
            (None, Some(s)) if !bus0 => Src::Reg(s),
            _ => Src::Reg(self.as_v1(b)?),
        };
        let regs: Vec<Src> = [s0, s1].into_iter().filter(|s| matches!(s, Src::Reg(_))).collect();
        self.touch(&regs);
        Ok((s0, s1))
    }

    fn v_plain(&mut self, dst: ValueId, op: MOp, srcs: &[Opnd]) -> Result<(), String> {
        if self.exact && srcs.len() == 2 {
            let (s0, s1) = self.exact_srcs(srcs[0], srcs[1])?;
            let d = self.new_vreg(RClass::V1);
            self.push(MInst::new(op).def(d).src(s0).src(s1));
            self.val.insert(dst, d);
            return Ok(());
        }
        // `sgpr2` (W3 B2, the vendor's uniform operands): a wave-uniform value already in an SGPR is src0 of the e32 form of the
        // commutative VOP2 ops (and of v_sub when it is the minuend); constant bus limit 1, so the other operand stays a VGPR
        if opt_on("sgpr2") && srcs.len() == 2 {
            const COMM: &[MOp] = &[MOp::VMinF32, MOp::VMaxI32, MOp::VMaxU32, MOp::VMinU32, MOp::VMulU32U24, MOp::VMulI32I24, MOp::VOrB32];
            let comm = COMM.contains(&op);
            if comm || op == MOp::VSubU32 {
                let (a, b) = (srcs[0], srcs[1]);
                let pick = match (self.sgpr_src(a), self.sgpr_src(b)) {
                    (Some(s), _) if self.const_bits(b).is_none() && self.sgpr_src(b).is_none() => Some((s, b)),
                    (None, Some(s)) if comm && self.const_bits(a).is_none() => Some((s, a)),
                    _ => None,
                };
                if let Some((s, other)) = pick {
                    let r = self.as_v1(other)?;
                    self.touch(&[Src::Reg(s), Src::Reg(r)]);
                    let d = self.new_vreg(RClass::V1);
                    self.push(MInst::new(op).def(d).srcreg(s).srcreg(r));
                    self.val.insert(dst, d);
                    return Ok(());
                }
            }
        }
        let mut rs = Vec::with_capacity(srcs.len());
        for s in srcs {
            rs.push(self.as_v1(*s)?);
        }
        let touched: Vec<Src> = rs.iter().map(|r| Src::Reg(*r)).collect();
        self.touch(&touched);
        let d = self.new_vreg(RClass::V1);
        let mut inst = MInst::new(op).def(d);
        for r in rs {
            inst = inst.srcreg(r);
        }
        self.push(inst);
        self.val.insert(dst, d);
        Ok(())
    }

    fn un_v1(&mut self, dst: ValueId, op: MOp, a: Opnd) -> Result<(), String> {
        // exact mode: a VOP1 source may be an SGPR or a constant (the author's operand)
        if self.exact {
            let s = match (self.const_bits(a), self.sgpr_src(a)) {
                (Some(k), _) => Src::Imm(k),
                (None, Some(s)) => Src::Reg(s),
                _ => Src::Reg(self.as_v1(a)?),
            };
            if let Src::Reg(r) = s {
                self.touch(&[Src::Reg(r)]);
            }
            let d = self.new_vreg(RClass::V1);
            self.push(MInst::new(op).def(d).src(s));
            self.val.insert(dst, d);
            return Ok(());
        }
        let ra = self.as_v1(a)?;
        self.touch(&[Src::Reg(ra)]);
        let d = self.new_vreg(RClass::V1);
        self.push(MInst::new(op).def(d).srcreg(ra));
        self.val.insert(dst, d);
        Ok(())
    }

    fn cmp_i1(&mut self, dst: ValueId, op: MOp, a: Opnd, b: Opnd) -> Result<(), String> {
        if opt_on("imm") {
            if let (Some(k), None) = (self.const_bits(a), self.const_bits(b)) {
                let rb = self.as_v1(b)?;
                self.touch(&[Src::Reg(rb)]);
                self.push(MInst::new(op).src(Src::Imm(k)).srcreg(rb));
                let one = self.const_vreg(1);
                let d = self.new_vreg(RClass::V1);
                self.push(MInst::new(MOp::VCndmask).def(d).src(Src::Imm(0)).srcreg(one));
                MAT01.with(|s| s.borrow_mut().insert(d));
                self.val.insert(dst, d);
                return Ok(());
            }
        }
        let sa = if opt_on("sgpr") { self.sgpr_src(a) } else { None };
        let ra = match sa {
            Some(s) => s,
            None => self.as_v1(a)?,
        };
        let rb = self.as_v1(b)?;
        self.touch(&[Src::Reg(ra), Src::Reg(rb)]);
        self.push(MInst::new(op).srcreg(ra).srcreg(rb));
        let one = self.const_vreg(1);
        let d = self.new_vreg(RClass::V1);
        self.push(MInst::new(MOp::VCndmask).def(d).src(Src::Imm(0)).srcreg(one));
        MAT01.with(|s| s.borrow_mut().insert(d));
        self.val.insert(dst, d);
        Ok(())
    }
}

/// Copy coalescing: `mov a, b` where `b` is produced by the immediately
/// preceding instruction and has no other use is folded into the producer.
/// This keeps loop-carried state from doubling register pressure.
fn coalesce(m: &mut MFunction) -> Vec<(VReg, VReg)> {
    let mut renames: Vec<(VReg, VReg)> = Vec::new();
    let classes: Vec<RClass> = m.vregs.clone();
    let aliased = m.alias.clone();
    let apin = m.agpr_pin.clone();
    let mut uses: HashMap<VReg, u32> = HashMap::new();
    for b in &m.blocks {
        for inst in &b.insts {
            for r in inst.uses() {
                *uses.entry(r).or_insert(0) += 1;
            }
        }
    }
    for b in &mut m.blocks {
        let mut i = 1usize;
        while i < b.insts.len() {
            let (op, dst, srcs) = {
                let inst = &b.insts[i];
                (inst.op, inst.dst, inst.srcs.clone())
            };
            if op == MOp::VMovB32 && srcs.len() == 1 && !b.insts[i].pin && !b.insts[i - 1].pin {
                if let (Some(d), Src::Reg(s)) = (dst, srcs[0]) {
                    let prev = &b.insts[i - 1];
                    let prev_defs_s = prev.dst == Some(s);
                    let single_use = uses.get(&s).copied().unwrap_or(0) == 1;
                    let same_class = classes[d as usize] == classes[s as usize];
                    let prev_is_move_to_s = prev.op == MOp::VMovB32;
                    // A lane of a fragment is not a standalone value: the whole tuple may still be read.
                    let s_is_alias = aliased.contains_key(&s);
                    // an AGPR-requested vreg keeps its own mov (it becomes a v_accvgpr_* op)
                    let agpr_involved = apin.contains_key(&aliased.get(&d).map(|a| a.0).unwrap_or(d)) || apin.contains_key(&aliased.get(&s).map(|a| a.0).unwrap_or(s));
                    if prev_defs_s && single_use && same_class && !prev_is_move_to_s && !s_is_alias && !agpr_involved {
                        if let Some(pd) = b.insts[i - 1].dst.as_mut() {
                            *pd = d;
                        }
                        renames.push((s, d));
                        b.insts.remove(i);
                        continue;
                    }
                }
            }
            i += 1;
        }
    }
    renames
}

/// Dead-code elimination of pure single-result ALU instructions whose result is never read
/// (the folded `x + const` chains of LDS addresses, for instance).
fn dce(m: &mut MFunction) {
    fn pure_alu(op: MOp) -> bool {
        matches!(
            op,
            MOp::VMovB32
                | MOp::VAddU32
                | MOp::VMulLoU32
                | MOp::VAndB32
                | MOp::VMinI32
                | MOp::VOrB32
                | MOp::VXorB32
                | MOp::VLshrB32
                | MOp::VLshlB32
                | MOp::VAddF32
                | MOp::VSubF32
                | MOp::VMulF32
        )
    }
    loop {
        let mut used: HashMap<VReg, u32> = HashMap::new();
        for b in &m.blocks {
            for inst in &b.insts {
                for r in inst.uses() {
                    *used.entry(r).or_insert(0) += 1;
                }
            }
        }
        let mut removed = false;
        let alias = m.alias.clone();
        for b in &mut m.blocks {
            let before = b.insts.len();
            b.insts.retain(|inst| {
                if let (true, Some(d)) = (pure_alu(inst.op), inst.dst) {
                    if !alias.contains_key(&d) && used.get(&d).copied().unwrap_or(0) == 0 {
                        return false;
                    }
                }
                true
            });
            if b.insts.len() != before {
                removed = true;
            }
        }
        if !removed {
            break;
        }
    }
}
/// `select(cmp(x, y), ..)`: lowering materialises `cmp` as a 0/1 value (`v_cmp` + `v_cndmask t, 0, 1`) and
/// the select compares it against zero again. Re-issue the original compare in place of the second one
/// when its operands are unchanged in between; the materialisation then usually becomes dead.
fn fold_select_cmp(m: &mut MFunction) {
    let alias = m.alias.clone();
    let canon = |r: VReg| alias.get(&r).map(|a| a.0).unwrap_or(r);
    for b in &mut m.blocks {
        // t -> (compare op, srcs, instruction index of the compare)
        let mut mat: HashMap<VReg, (MOp, Vec<Src>, usize)> = HashMap::new();
        for i in 0..b.insts.len() {
            let inst = b.insts[i].clone();
            // any redefinition of a recorded 0/1 value invalidates its record (loop variables are not SSA)
            if let Some(d) = inst.dst {
                mat.remove(&d);
                mat.remove(&canon(d));
            }
            // materialisation: v_cndmask t, 0, one  right after a compare (a const mov may sit in between)
            if is_mat01(&inst) {
                let mut j = i;
                while j > 0 {
                    j -= 1;
                    if b.insts[j].op == MOp::VMovB32 {
                        continue;
                    }
                    break;
                }
                let c = &b.insts[j];
                if matches!(c.op, MOp::VCmpLtI32 | MOp::VCmpLtF32 | MOp::VCmpGeI32 | MOp::VCmpGtI32 | MOp::VCmpLtU32 | MOp::VCmpGtU32 | MOp::VCmpGeU32 | MOp::VCmpLeI32 | MOp::VCmpLeU32 | MOp::VCmpGtF32 | MOp::VCmpGeF32 | MOp::VCmpLeF32) && c.dst.is_none() {
                    mat.insert(inst.dst.unwrap(), (c.op, c.srcs.clone(), j));
                }
                continue;
            }
            // consumer: v_cmp_ne t, zero
            if inst.op == MOp::VCmpNeI32 && inst.srcs.len() == 2 {
                if let Src::Reg(t) = inst.srcs[0] {
                    if let Some((op, srcs, cidx)) = mat.get(&t).cloned() {
                        let regs: Vec<VReg> = srcs.iter().filter_map(|s| if let Src::Reg(r) = s { Some(canon(*r)) } else { None }).collect();
                        let redefined = b.insts[cidx + 1..i].iter().any(|x| x.dst.map_or(false, |d| regs.contains(&canon(d))));
                        if !redefined {
                            b.insts[i].op = op;
                            b.insts[i].srcs = srcs;
                        }
                    }
                }
            }
        }
    }
}

/// Remove `v_cmp ; v_cndmask t, 0, one` pairs whose result `t` is never read.
fn dce_cmp_pairs(m: &mut MFunction) {
    let mut used: HashMap<VReg, u32> = HashMap::new();
    for b in &m.blocks {
        for inst in &b.insts {
            for r in inst.uses() {
                *used.entry(r).or_insert(0) += 1;
            }
        }
    }
    let alias = m.alias.clone();
    for b in &mut m.blocks {
        let mut dead = vec![false; b.insts.len()];
        for i in 0..b.insts.len() {
            let inst = &b.insts[i];
            if is_mat01(inst) {
                if let Some(d) = inst.dst {
                    if used.get(&d).copied().unwrap_or(0) == 0 && !alias.contains_key(&d) {
                        let mut j = i;
                        while j > 0 {
                            j -= 1;
                            if b.insts[j].op == MOp::VMovB32 {
                                continue;
                            }
                            break;
                        }
                        if matches!(b.insts[j].op, MOp::VCmpLtI32 | MOp::VCmpLtF32 | MOp::VCmpGeI32 | MOp::VCmpGtI32) && b.insts[j].dst.is_none() {
                            dead[i] = true;
                            dead[j] = true;
                        }
                    }
                }
            }
        }
        let mut k = 0;
        b.insts.retain(|_| {
            k += 1;
            !dead[k - 1]
        });
    }
}

fn dce_full(m: &mut MFunction, loads_only: bool) {
    // op_attrs: `dce` (loads are removable in both modes, pure ALU only in the full mode)
    let removable = |op: MOp| -> bool {
        match crate::op_attrs::attrs(op).dce {
            crate::op_attrs::Dce::Load => true,
            crate::op_attrs::Dce::Pure => !loads_only,
            crate::op_attrs::Dce::Keep => false,
        }
    };
    let defines_vcc = |op: MOp| op.defines_vcc() || op == MOp::VPtrAdd;
    loop {
        let mut used: HashMap<VReg, u32> = HashMap::new();
        for b in &m.blocks {
            for inst in &b.insts {
                for r in inst.uses() {
                    *used.entry(m.canon(r)).or_insert(0) += 1;
                }
            }
        }
        let mut changed = false;
        // SCC read on entry of a block before any SCC write (instructions, then the branch)
        let scc_term = |t: &Term| matches!(t, Term::CondGoto { on: Pred::Scc0 | Pred::Scc1, .. });
        let scc_in: Vec<bool> = m
            .blocks
            .iter()
            .map(|b| {
                for i in &b.insts {
                    let a = crate::op_attrs::attrs(i.op);
                    if a.scc_read {
                        return true;
                    }
                    if a.scc_write {
                        return false;
                    }
                }
                scc_term(&b.term)
            })
            .collect();
        let label_idx: HashMap<u32, usize> = m.blocks.iter().enumerate().map(|(i, b)| (b.label, i)).collect();
        for bi in 0..m.blocks.len() {
            let mut vcc_live = matches!(m.blocks[bi].term, Term::CondGoto { on: Pred::Vccnz | Pred::Vccz, .. });
            // SCC: a dead SALU result is removable only if no later instruction (or the branch) of the block reads the SCC it writes
            let succ_scc = match &m.blocks[bi].term {
                Term::Goto(t) => label_idx.get(t).map_or(true, |&s| scc_in[s]),
                Term::CondGoto { target, fall, .. } => [target, fall].iter().any(|t| label_idx.get(t).map_or(true, |&s| scc_in[s])),
                Term::Endpgm => false,
            };
            let mut scc_live = scc_term(&m.blocks[bi].term) || succ_scc;
            let n = m.blocks[bi].insts.len();
            let mut dead = vec![false; n];
            for i in (0..n).rev() {
                let inst = &m.blocks[bi].insts[i];
                let dst_unused = match inst.dst {
                    Some(d) => !m.alias.contains_key(&d) && used.get(&m.canon(d)).copied().unwrap_or(0) == 0,
                    None => true,
                };
                let rm = removable(inst.op)
                    && (inst.cpol & 17) == 0
                    && dst_unused
                    && (!defines_vcc(inst.op) || !vcc_live)
                    && (!crate::op_attrs::attrs(inst.op).scc_write || !scc_live)
                    // a v_cndmask/v_addc consumes vcc: removing it is fine only if nothing else depends on its dst (checked above)
                    && !(inst.dst.is_none() && !defines_vcc(inst.op));
                if rm {
                    dead[i] = true;
                    // its own uses no longer count; handled by the outer fixed point
                    continue;
                }
                if defines_vcc(inst.op) {
                    vcc_live = false;
                }
                if inst.op.consumes_vcc() {
                    vcc_live = true;
                }
                let at = crate::op_attrs::attrs(inst.op);
                if at.scc_write {
                    scc_live = false;
                }
                if at.scc_read {
                    scc_live = true;
                }
            }
            if dead.iter().any(|d| *d) {
                changed = true;
                let mut k = 0;
                m.blocks[bi].insts.retain(|_| {
                    k += 1;
                    !dead[k - 1]
                });
            }
        }
        if !changed {
            break;
        }
    }
}
/// Wave-uniform integer values and loop variables (see the `scalarize` option). Control flow is wave-uniform by
/// construction (branches are taken on `vcc != 0`), so a loop variable is uniform when its initial value and every
/// value assigned to it are uniform.
fn uniform_analysis(f: &Function) -> (HashSet<ValueId>, HashSet<amdgpu_dsl::VarId>) {
    let mut uvars: HashSet<amdgpu_dsl::VarId> = HashSet::new();
    for (i, t) in f.var_tys.iter().enumerate() {
        // (r1) pointer / descriptor variables are candidates too (they must turn out uniform: SGPR pair / quad)
        if matches!(*t, DType::I32 | DType::Ptr | DType::Rsrc) {
            uvars.insert(amdgpu_dsl::VarId(i as u32));
        }
    }
    loop {
        let mut u: HashSet<ValueId> = HashSet::new();
        let mut wi: HashSet<ValueId> = HashSet::new(); // workitem id values (waveuni)
        let mut cst: HashMap<ValueId, i64> = HashMap::new();
        // `scalarize2`: uniform integer compares (only consumed by uniform selects: the select re-emits them as s_cmp + s_cselect)
        let ext = opt_on("scalarize2") || f.exact;
        let mut ucond: HashSet<ValueId> = HashSet::new();
        let is_u = |o: &Opnd, u: &HashSet<ValueId>, uvars: &HashSet<amdgpu_dsl::VarId>| match o {
            Opnd::I32(_) => true,
            Opnd::Val(v) => u.contains(v),
            Opnd::Var(v) => uvars.contains(v),
            _ => false,
        };
        let mut changed = false;
        for st in f.stmts() {
            match st {
                Stmt::Let { dst, op } => {
                    if matches!(op, Op::WorkitemId) {
                        wi.insert(*dst);
                    }
                    if let Op::ConstI32(k) = op {
                        cst.insert(*dst, *k as i64);
                    }
                    let uni = match op {
                        Op::ConstI32(_) | Op::KernargI32 { .. } | Op::MemTimeLo { .. } | Op::WorkgroupIdX | Op::WorkgroupIdY | Op::WorkgroupIdZ => true,
                        // gfx1250: a preloaded kernarg word, a trap-temporary read; exact: a verbatim SALU instruction
                        Op::KernargPreload { .. } | Op::ReadTtmp { .. } => true,
                        Op::Salu { a, b, .. } => is_u(a, &u, &uvars) && is_u(b, &u, &uvars),
                        Op::SysVal { .. } | Op::SBufferLoad { .. } => true,
                        Op::Raw { scalar, ty, .. } => {
                            if *scalar && *ty == DType::I1 {
                                // an SCC result: a uniform condition
                                ucond.insert(*dst);
                                false
                            } else {
                                *scalar
                            }
                        }
                        // exact mode: the author's SALU forms of the generic integer ops
                        Op::Bin(_, a, b) if f.exact => is_u(a, &u, &uvars) && is_u(b, &u, &uvars),
                        Op::Tri(_, a, b, c) if f.exact => is_u(a, &u, &uvars) && is_u(b, &u, &uvars) && is_u(c, &u, &uvars),
                        // (r1) the uniform pointer / descriptor values a pointer / descriptor variable may hold, and the undefined initial value
                        Op::Undef { .. } | Op::KernargPtr { .. } | Op::KernargSegment => true,
                        Op::PtrAdd { base, byte_off } => is_u(base, &u, &uvars) && is_u(byte_off, &u, &uvars),
                        // `base + a * b` of uniform operands is a scalar pointer (`s_mul` / `s_add_u32`; the grouped MoE kernels move the operand pointers to the tile / expert)
                        Op::PtrMadU32 { base, a, b } => is_u(base, &u, &uvars) && is_u(a, &u, &uvars) && is_u(b, &u, &uvars),
                        Op::BufferRsrc { base, .. } => is_u(base, &u, &uvars),
                        Op::BufferRsrcDyn { base, num_records } => is_u(base, &u, &uvars) && is_u(num_records, &u, &uvars),
                        // (s) SGPR words of uniform pointers / descriptors
                        Op::PtrLo(p) | Op::PtrHi(p) => is_u(p, &u, &uvars),
                        Op::AddK { a, .. } => is_u(a, &u, &uvars),
                        Op::LoadScalar { .. } => true,
                        Op::PtrCat { lo, hi } => is_u(lo, &u, &uvars) && is_u(hi, &u, &uvars),
                        Op::RemotePtr { ptr, .. } => is_u(ptr, &u, &uvars),
                        Op::RsrcCat { words } => words.iter().all(|w| is_u(w, &u, &uvars)),
                        // exact mode: a zero-instruction reinterpretation of a uniform (PinS'd) word stays uniform (and in its SGPR)
                        Op::BitcastF32(a) | Op::BitcastI32(a) if f.exact => is_u(a, &u, &uvars),
                        // waveuni: `workitem_id >> k` (k >= 6) is constant within a 64-lane wave (1-D workgroups)
                        Op::LshrI32(Opnd::Val(a), b) if wi.contains(a) && opt_on("waveuni") => match b {
                            Opnd::I32(k) => *k >= 6,
                            Opnd::Val(v) => cst.get(v).map_or(false, |k| *k >= 6),
                            _ => false,
                        },
                        Op::AddI32(a, b) | Op::MulI32(a, b) | Op::ShlI32(a, b) | Op::LshrI32(a, b) | Op::AndI32(a, b) | Op::XorI32(a, b) => {
                            is_u(a, &u, &uvars) && is_u(b, &u, &uvars)
                        }
                        Op::MinI32(a, b) if ext => is_u(a, &u, &uvars) && is_u(b, &u, &uvars),
                        // `salu32`: uniform u32 subtract / or in SALU
                        Op::Bin(amdgpu_dsl::BinOp::SubU32 | amdgpu_dsl::BinOp::OrB32, a, b) if opt_on("salu32") => is_u(a, &u, &uvars) && is_u(b, &u, &uvars),
                        // exact mode: an authored scalar move is scalar; a generic integer compare of uniform operands is a uniform condition
                        Op::MovS { .. } if f.exact => true,
                        Op::Cmp { ty: amdgpu_dsl::CmpTy::U32 | amdgpu_dsl::CmpTy::I32, a, b, .. } if f.exact => {
                            if is_u(a, &u, &uvars) && is_u(b, &u, &uvars) {
                                ucond.insert(*dst);
                            }
                            false
                        }
                        Op::CmpLtI32(a, b) | Op::CmpGeI32(a, b) if ext => {
                            if is_u(a, &u, &uvars) && is_u(b, &u, &uvars) {
                                ucond.insert(*dst);
                            }
                            false
                        }
                        Op::NotI1(Opnd::Val(c)) if ext => {
                            if ucond.contains(c) {
                                ucond.insert(*dst);
                            }
                            false
                        }
                        Op::Select { ty: DType::I32 | DType::Ptr | DType::Rsrc, cond: Opnd::Val(c), a, b } if ext => ucond.contains(c) && is_u(a, &u, &uvars) && is_u(b, &u, &uvars),
                        // the result of v_readfirstlane is wave-uniform by definition
                        Op::ReadFirstLane(_) if ext => true,
                        _ => false,
                    };
                    if uni {
                        u.insert(*dst);
                    }
                }
                Stmt::SetVar { var, value } => {
                    if uvars.contains(var) && !is_u(value, &u, &uvars) {
                        uvars.remove(var);
                        changed = true;
                    }
                }
                Stmt::BeginLoop { vars, init } | Stmt::DeclareVars { vars, init } => {
                    for (v, i) in vars.iter().zip(init.iter()) {
                        if uvars.contains(v) && !is_u(i, &u, &uvars) {
                            uvars.remove(v);
                            changed = true;
                        }
                    }
                }
                // any other statement that writes a variable in place makes it non-scalar
                Stmt::VarScaleF32 { var, .. } | Stmt::VarScalePk { var, .. } | Stmt::VarPkFma { var, .. } | Stmt::VarPkMul { var, .. } | Stmt::VarAddPk { var, .. } | Stmt::VarMfmaF16Z { var, .. }
                | Stmt::VarScaleLane { var, .. } | Stmt::VarMfmaScale { var, .. } | Stmt::VarMfmaScale16 { var, .. } | Stmt::VarMfmaScaleC { var, .. } | Stmt::VarMfmaFp8 { var, .. } | Stmt::VarMfmaFp8Z { var, .. } | Stmt::VarMfmaFp8C { var, .. } | Stmt::VarSmfmac { var, .. } | Stmt::VarMfma { var, .. } | Stmt::VarAsm { var, .. } => {
                    if uvars.remove(var) {
                        changed = true;
                    }
                }
                Stmt::VarAsmN { vars, .. } => {
                    for var in vars {
                        if uvars.remove(var) {
                            changed = true;
                        }
                    }
                }
                _ => {}
            }
        }
        if !changed {
            return (u, uvars);
        }
    }
}
/// Rematerialise constants (`v_mov_b32 d, imm`, single definition) that are defined outside a loop and used inside it:
/// every loop block that uses the constant gets its own `v_mov` right before the first use, so the constant no longer
/// occupies a VGPR across the whole loop. Costs one VALU per (block, constant) per iteration; `max_blocks` limits the
/// constants to those used by at most that many loop blocks.
fn remat_consts(m: &mut MFunction, max_blocks: usize) {
    let idx: HashMap<u32, usize> = m.blocks.iter().enumerate().map(|(i, b)| (b.label, i)).collect();
    let mut in_loop = vec![false; m.blocks.len()];
    for (h, l) in &m.loops {
        if let (Some(&hi), Some(&li)) = (idx.get(h), idx.get(l)) {
            for b in hi.min(li)..=hi.max(li) {
                in_loop[b] = true;
            }
        }
    }
    // single-definition constants
    let mut defs: HashMap<VReg, (usize, i64, u32)> = HashMap::new(); // vreg -> (def block, imm, #defs)
    let mut ndefs: HashMap<VReg, u32> = HashMap::new();
    for (bi, b) in m.blocks.iter().enumerate() {
        for inst in &b.insts {
            if let Some(d) = inst.dst {
                *ndefs.entry(d).or_insert(0) += 1;
                if inst.op == MOp::VMovB32 && inst.srcs.is_empty() {
                    defs.insert(d, (bi, inst.imm, 0));
                }
            }
        }
    }
    let consts: HashMap<VReg, (usize, i64)> = defs
        .into_iter()
        .filter(|(r, (b, _, _))| ndefs.get(r) == Some(&1) && !in_loop[*b] && !m.alias.contains_key(r) && m.vreg_class(*r) == RClass::V1)
        .map(|(r, (b, k, _))| (r, (b, k)))
        .collect();
    // loop blocks using each constant
    let mut users: HashMap<VReg, Vec<usize>> = HashMap::new();
    for (bi, b) in m.blocks.iter().enumerate() {
        // (a block that changes EXEC is not a remat target: the clone would run under one EXEC and be read under another)
        if !in_loop[bi] || b.insts.iter().any(|i| matches!(i.op, MOp::SExecSet | MOp::SExecAll | MOp::SRestoreExec)) {
            continue;
        }
        for inst in &b.insts {
            for s in &inst.srcs {
                if let Src::Reg(r) = s {
                    if consts.contains_key(r) {
                        let e = users.entry(*r).or_default();
                        if e.last() != Some(&bi) {
                            e.push(bi);
                        }
                    }
                }
            }
        }
    }
    for (c, blocks) in users {
        if blocks.len() > max_blocks {
            continue;
        }
        let k = consts[&c].1;
        for bi in blocks {
            let nr = m.vregs.len() as VReg;
            m.vregs.push(RClass::V1);
            let b = &mut m.blocks[bi];
            let first = b.insts.iter().position(|i| i.srcs.iter().any(|s| matches!(s, Src::Reg(r) if *r == c))).unwrap();
            for inst in b.insts.iter_mut().skip(first) {
                for s in inst.srcs.iter_mut() {
                    if let Src::Reg(r) = s {
                        if *r == c {
                            *r = nr;
                        }
                    }
                }
            }
            b.insts.insert(first, MInst::new(MOp::VMovB32).def(nr).imm(k));
        }
    }
}
/// Rematerialise whole expressions: a pure single-definition V1 value defined outside a loop whose expression tree
/// (add/mul/shift/and/or/xor/mov, depth <= 6) has only constants, single-definition SGPRs and the workitem id as leaves is
/// recomputed in every loop block that uses it, right before the first use, instead of staying in a VGPR across the loop.
/// Last-resort register relief (`remat4`): costs the expression's VALU instructions per block per iteration.
fn remat_exprs(m: &mut MFunction) {
    let idx: HashMap<u32, usize> = m.blocks.iter().enumerate().map(|(i, b)| (b.label, i)).collect();
    let mut in_loop = vec![false; m.blocks.len()];
    for (h, l) in &m.loops {
        if let (Some(&hi), Some(&li)) = (idx.get(h), idx.get(l)) {
            for b in hi.min(li)..=hi.max(li) {
                in_loop[b] = true;
            }
        }
    }
    let mut ndefs: HashMap<VReg, u32> = HashMap::new();
    let mut def: HashMap<VReg, (usize, usize)> = HashMap::new();
    for (bi, b) in m.blocks.iter().enumerate() {
        for (ii, inst) in b.insts.iter().enumerate() {
            if let Some(d) = inst.dst {
                *ndefs.entry(d).or_insert(0) += 1;
                def.insert(d, (bi, ii));
            }
        }
    }
    fn pure(op: MOp) -> bool {
        matches!(
            op,
            MOp::VMovB32 | MOp::VAddU32 | MOp::VMulLoU32 | MOp::VAndB32 | MOp::VOrB32 | MOp::VXorB32 | MOp::VLshrB32 | MOp::VLshlB32
        )
    }
    // expression tree of `r` as a list of (vreg, instruction), children first; None if a leaf is not allowed
    fn expr(
        m: &MFunction,
        ndefs: &HashMap<VReg, u32>,
        def: &HashMap<VReg, (usize, usize)>,
        in_loop: &[bool],
        r: VReg,
        depth: u32,
        out: &mut Vec<(VReg, MInst)>,
    ) -> Option<()> {
        if depth > 6 || m.alias.contains_key(&r) || m.vreg_class(r) != RClass::V1 || ndefs.get(&r) != Some(&1) {
            return None;
        }
        let (b, i) = *def.get(&r)?;
        if in_loop[b] {
            return None;
        }
        let inst = m.blocks[b].insts[i].clone();
        if inst.pin || !pure(inst.op) {
            return None;
        }
        for s in &inst.srcs {
            if let Src::Reg(x) = s {
                let xc = m.vreg_class(*x);
                if xc == RClass::S1 {
                    if ndefs.get(x) != Some(&1) {
                        return None; // a loop variable: its value changes
                    }
                    continue;
                }
                // the workitem id: a VReadPhys, kept live by everything else anyway
                if let Some(&(xb, xi)) = def.get(x) {
                    if ndefs.get(x) == Some(&1) && m.blocks[xb].insts[xi].op == MOp::VReadPhys {
                        continue;
                    }
                }
                expr(m, ndefs, def, in_loop, *x, depth + 1, out)?;
            }
        }
        if !out.iter().any(|(v, _)| *v == r) {
            out.push((r, inst));
        }
        Some(())
    }
    let mut cands: Vec<(VReg, Vec<(VReg, MInst)>)> = Vec::new();
    let mut used_in_loop: std::collections::HashSet<VReg> = std::collections::HashSet::new();
    for (bi, b) in m.blocks.iter().enumerate() {
        if in_loop[bi] {
            for inst in &b.insts {
                for r in inst.uses() {
                    used_in_loop.insert(r);
                }
            }
        }
    }
    let mut regs: Vec<VReg> = used_in_loop.into_iter().collect();
    regs.sort();
    for r in regs {
        let mut e = Vec::new();
        if expr(m, &ndefs, &def, &in_loop, r, 0, &mut e).is_some() {
            cands.push((r, e));
        }
    }
    for (c, e) in cands {
        let blocks: Vec<usize> = (0..m.blocks.len())
            // (not in a block that changes EXEC: the clone would run under one EXEC and be read under another; such a block keeps
            // reading the original value)
            .filter(|&bi| {
                in_loop[bi]
                    && m.blocks[bi].insts.iter().any(|i| i.srcs.iter().any(|s| matches!(s, Src::Reg(r) if *r == c)))
                    && !m.blocks[bi].insts.iter().any(|i| matches!(i.op, MOp::SExecSet | MOp::SExecAll | MOp::SRestoreExec))
            })
            .collect();
        for bi in blocks {
            // fresh copies of the expression, renamed
            let mut map: HashMap<VReg, VReg> = HashMap::new();
            let mut clones: Vec<MInst> = Vec::new();
            for (v, inst) in &e {
                let nr = m.vregs.len() as VReg;
                m.vregs.push(RClass::V1);
                map.insert(*v, nr);
                let mut ni = inst.clone();
                ni.dst = Some(nr);
                for s in ni.srcs.iter_mut() {
                    if let Src::Reg(x) = s {
                        if let Some(n) = map.get(x) {
                            *x = *n;
                        }
                    }
                }
                clones.push(ni);
            }
            let nc = map[&c];
            let b = &mut m.blocks[bi];
            let first = b.insts.iter().position(|i| i.srcs.iter().any(|s| matches!(s, Src::Reg(r) if *r == c))).unwrap();
            for inst in b.insts.iter_mut().skip(first) {
                for s in inst.srcs.iter_mut() {
                    if let Src::Reg(r) = s {
                        if *r == c {
                            *r = nc;
                        }
                    }
                }
            }
            for (k, ci) in clones.into_iter().enumerate() {
                b.insts.insert(first + k, ci);
            }
        }
    }
}
/// LDS spilling of loop-invariant V1 values (last-resort register relief, `ldsspillN` / `AMDC_RA_LDS_SPILL=N`).
/// The N invariants that are used in the fewest loop blocks are stored once, right after their definition, into a per-wave
/// LDS area (`ds_write_b32 [lane*4 + wave_base] offset:k*256`, one 256-byte row per value so consecutive lanes hit consecutive
/// banks) and reloaded with `ds_read_b32` into a short-lived temporary before the first use in every loop block. The value
/// then only lives from its definition to its last use outside loops. Costs one DS read per (value, loop block) per
/// iteration and `256 * values * waves` bytes of LDS (appended after the kernel's own LDS). Returns (#values, total bytes).
fn lds_spill(m: &mut MFunction, count: usize) -> (usize, u32) {
    // stop when the true peak is this low (alignment / reserved registers need slack); AMDC_RA_LDS_SPILL_TARGET lowers it for the regression probe
    let target: u32 = 236;
    let nwaves = (m.workgroup_size / 64).max(1);
    let base = (m.lds_bytes + 15) / 16 * 16;
    let newv = |m: &mut MFunction| -> VReg {
        let r = m.vregs.len() as VReg;
        m.vregs.push(RClass::V1);
        r
    };
    let (tid, wave, creg, wbase, lane, lane4, a1, addr) = (newv(m), newv(m), newv(m), newv(m), newv(m), newv(m), newv(m), newv(m));
    let pre = vec![
        MInst::new(MOp::VReadPhys).def(tid).imm(0),
        MInst::new(MOp::VLshrB32).def(wave).src(Src::Imm(6)).srcreg(tid),
        MInst::new(MOp::VMovB32).def(creg).imm(0), // patched below: bytes per wave
        MInst::new(MOp::VMulLoU32).def(wbase).srcreg(wave).srcreg(creg),
        MInst::new(MOp::VAndB32).def(lane).src(Src::Imm(63)).srcreg(tid),
        MInst::new(MOp::VLshlB32).def(lane4).src(Src::Imm(2)).srcreg(lane),
        MInst::new(MOp::VAddU32).def(a1).srcreg(wbase).srcreg(lane4),
        MInst::new(MOp::VAddU32).def(addr).src(Src::Imm(base as i64)).srcreg(a1),
    ];
    let npre = pre.len();
    for (k, p) in pre.into_iter().enumerate() {
        m.blocks[0].insts.insert(k, p);
    }
    let mut spilled = 0usize;
    for _ in 0..count {
        let (peak, ppos, pblk) = crate::regalloc::pressure_profile(m);
        if peak <= target {
            break;
        }
        let pidx = ppos - m.blocks[..pblk].iter().map(|b| b.insts.len()).sum::<usize>();
        let idx: HashMap<u32, usize> = m.blocks.iter().enumerate().map(|(i, b)| (b.label, i)).collect();
        let mut in_loop = vec![false; m.blocks.len()];
        for (h, l) in &m.loops {
            if let (Some(&hi), Some(&li)) = (idx.get(h), idx.get(l)) {
                for b in hi.min(li)..=hi.max(li) {
                    in_loop[b] = true;
                }
            }
        }
        let mut ndefs: HashMap<VReg, u32> = HashMap::new();
        let mut def: HashMap<VReg, (usize, usize)> = HashMap::new();
        for (bi, b) in m.blocks.iter().enumerate() {
            for (ii, inst) in b.insts.iter().enumerate() {
                if let Some(d) = inst.dst {
                    *ndefs.entry(d).or_insert(0) += 1;
                    def.insert(d, (bi, ii));
                }
            }
        }
        let mut loop_blocks: HashMap<VReg, std::collections::BTreeSet<usize>> = HashMap::new();
        let mut loop_uses: HashMap<VReg, usize> = HashMap::new();
        // values read in a block that changes EXEC: a reload there would run under one EXEC and be read under another
        let mut exec_read: HashSet<VReg> = HashSet::new();
        for (bi, b) in m.blocks.iter().enumerate() {
            if !in_loop[bi] {
                continue;
            }
            let exec_block = b.insts.iter().any(|i| matches!(i.op, MOp::SExecSet | MOp::SExecAll | MOp::SRestoreExec));
            for inst in &b.insts {
                for r in inst.uses() {
                    if exec_block {
                        exec_read.insert(r);
                    }
                    loop_blocks.entry(r).or_default().insert(bi);
                    *loop_uses.entry(r).or_insert(0) += 1;
                }
            }
        }
        let mut cands: Vec<(usize, usize, VReg)> = Vec::new();
        for (r, blocks) in &loop_blocks {
            let r = *r;
            if r == addr || m.vreg_class(r) != RClass::V1 || m.alias.contains_key(&r) || ndefs.get(&r) != Some(&1) || exec_read.contains(&r) {
                continue;
            }
            let Some(&(db, di)) = def.get(&r) else { continue };
            if in_loop[db] {
                continue;
            }
            if blocks.contains(&pblk) {
                // the reload temporary lives from the first to the last use in the peak block: it only helps if that range
                // does not contain the peak position
                // (straddling values are reloaded before each use instead: per_use below; costs one DS read per use)
            }
            if matches!(m.blocks[db].insts[di].op, MOp::VReadPhys) {
                continue;
            }
            cands.push((blocks.len(), loop_uses[&r], r));
        }
        cands.sort();
        let Some(&(_, _, v)) = cands.first() else { break };
        let off = (spilled as i64) * 256;
        let (db, di) = def[&v];
        m.blocks[db].insts.insert(di + 1, MInst::new(MOp::LdsWriteB32).srcreg(addr).srcreg(v).imm(off));
        let blocks: Vec<usize> = loop_blocks[&v].iter().copied().collect();
        for bi in blocks {
            if bi == pblk {
                let us: Vec<usize> = m.blocks[bi].insts.iter().enumerate().filter(|(_, i)| i.uses().contains(&v)).map(|(k, _)| k).collect();
                if us.first().map_or(false, |f| *f <= pidx) && us.last().map_or(false, |l| *l >= pidx) {
                    // per-use reloads: each temporary lives for one instruction
                    for k in us.into_iter().rev() {
                        let t = newv(m);
                        for s in m.blocks[bi].insts[k].srcs.iter_mut() {
                            if let Src::Reg(r) = s {
                                if *r == v {
                                    *r = t;
                                }
                            }
                        }
                        m.blocks[bi].insts.insert(k, MInst::new(MOp::LdsReadB32).def(t).srcreg(addr).imm(off));
                    }
                    continue;
                }
            }
            let t = newv(m);
            let b = &mut m.blocks[bi];
            let first = b.insts.iter().position(|i| i.srcs.iter().any(|s| matches!(s, Src::Reg(r) if *r == v))).unwrap();
            for inst in b.insts.iter_mut().skip(first) {
                for s in inst.srcs.iter_mut() {
                    if let Src::Reg(r) = s {
                        if *r == v {
                            *r = t;
                        }
                    }
                }
            }
            b.insts.insert(first, MInst::new(MOp::LdsReadB32).def(t).srcreg(addr).imm(off));
        }
        spilled += 1;
    }
    let _ = npre;
    if spilled == 0 {
        // nothing spilled: remove the address prologue again
        for _ in 0..npre {
            m.blocks[0].insts.remove(0);
        }
        return (0, 0);
    }
    let area = (spilled as u32) * 256;
    m.blocks[0].insts[2].imm = area as i64;
    let total = area * nwaves;
    m.lds_bytes = base + total;
    (spilled, total)
}
use crate::asm::mop_by_name;

fn un_mop(o: amdgpu_dsl::UnOp) -> MOp {
    use amdgpu_dsl::UnOp as U;
    match o {
        U::FloorF32 => MOp::VFloorF32,
        U::CeilF32 => MOp::VCeilF32,
        U::TruncF32 => MOp::VTruncF32,
        U::RndneF32 => MOp::VRndneF32,
        U::FractF32 => MOp::VFractF32,
        U::RsqF32 => MOp::VRsqF32,
        U::SqrtF32 => MOp::VSqrtF32,
        U::SinF32 => MOp::VSinF32,
        U::CosF32 => MOp::VCosF32,
        U::CvtI32F32 => MOp::VCvtI32F32,
        U::CvtU32F32 => MOp::VCvtU32F32,
        U::CvtF32I32 => MOp::VCvtF32I32,
        U::CvtF32U32 => MOp::VCvtF32U32,
        U::CvtF32Ubyte0 => MOp::VCvtF32Ubyte0,
        U::CvtF32Ubyte1 => MOp::VCvtF32Ubyte1,
        U::CvtF32Ubyte2 => MOp::VCvtF32Ubyte2,
        U::CvtF32Ubyte3 => MOp::VCvtF32Ubyte3,
        U::Ffbl => MOp::VFfblB32,
        U::Ffbh => MOp::VFfbhU32,
        U::RcpIflagF32 => MOp::VRcpIflagF32,
    }
}

fn bin_mop(o: amdgpu_dsl::BinOp) -> MOp {
    use amdgpu_dsl::BinOp as B;
    match o {
        B::MinF32 => MOp::VMinF32,
        B::MaxI32 => MOp::VMaxI32,
        B::MaxU32 => MOp::VMaxU32,
        B::MinU32 => MOp::VMinU32,
        B::SubU32 => MOp::VSubU32,
        B::MulU32U24 => MOp::VMulU32U24,
        B::MulI32I24 => MOp::VMulI32I24,
        B::AshrI32 => MOp::VAshrI32,
        B::MulHiU32 => MOp::VMulHiU32,
        B::MulHiI32 => MOp::VMulHiI32,
        B::OrB32 => MOp::VOrB32,
        B::PkAddF16 => MOp::VPkAddF16,
        B::PkMulF16 => MOp::VPkMulF16,
        B::PkMaxF16 => MOp::VPkMaxF16,
        B::PkMinF16 => MOp::VPkMinF16,
        B::MbcntLo => MOp::VMbcntLo,
        B::MbcntHi => MOp::VMbcntHi,
        B::BcntAdd => MOp::VBcntU32,
        B::AddNcI32 => MOp::VAddNcI32,
        B::SubrevU32 => MOp::VSubrevU32,
    }
}

fn tri_mop(o: amdgpu_dsl::TriOp) -> MOp {
    use amdgpu_dsl::TriOp as T;
    match o {
        T::Min3F32 => MOp::VMin3F32,
        T::Med3F32 => MOp::VMed3F32,
        T::Min3I32 => MOp::VMin3I32,
        T::Max3I32 => MOp::VMax3I32,
        T::Med3I32 => MOp::VMed3I32,
        T::Min3U32 => MOp::VMin3U32,
        T::Max3U32 => MOp::VMax3U32,
        T::Med3U32 => MOp::VMed3U32,
        T::MadU32U24 => MOp::VMadU32U24,
        T::LshlAddU32 => MOp::VLshlAddU32,
        T::Add3U32 => MOp::VAdd3U32,
        T::BfeU32 => MOp::VBfeU32,
        T::BfeI32 => MOp::VBfeI32,
        T::BfiB32 => MOp::VBfiB32,
        T::PkFmaF16 => MOp::VPkFmaF16,
    }
}

/// vcc-writing compare of `pred` on `ty` (`Ne` on integers is `v_cmp_ne_u32` for both signednesses).
fn cmp_mop(p: amdgpu_dsl::CmpPred, t: amdgpu_dsl::CmpTy) -> MOp {
    use amdgpu_dsl::{CmpPred as P, CmpTy as T};
    match (t, p) {
        (T::F32, P::Lt) => MOp::VCmpLtF32,
        (T::F32, P::Le) => MOp::VCmpLeF32,
        (T::F32, P::Gt) => MOp::VCmpGtF32,
        (T::F32, P::Ge) => MOp::VCmpGeF32,
        (T::F32, P::Eq) => MOp::VCmpEqF32,
        (T::F32, P::Ne) => MOp::VCmpNeF32,
        (T::F32, P::Lg) => MOp::VCmpLgF32,
        (T::F32, P::Uno) => MOp::VCmpUF32,
        (T::F32, P::Ord) => MOp::VCmpOF32,
        (T::I32, P::Lt) => MOp::VCmpLtI32,
        (T::I32, P::Le) => MOp::VCmpLeI32,
        (T::I32, P::Gt) => MOp::VCmpGtI32,
        (T::I32, P::Ge) => MOp::VCmpGeI32,
        (T::I32, P::Eq) => MOp::VCmpEqI32,
        (T::U32, P::Lt) => MOp::VCmpLtU32,
        (T::U32, P::Le) => MOp::VCmpLeU32,
        (T::U32, P::Gt) => MOp::VCmpGtU32,
        (T::U32, P::Ge) => MOp::VCmpGeU32,
        (T::U32, P::Eq) => MOp::VCmpEqU32,
        (_, P::Ne) => MOp::VCmpNeI32,
        // float-only predicates on integers are rejected by the IR verifier
        (_, P::Lg | P::Uno | P::Ord) => MOp::VCmpNeI32,
    }
}

fn global_load_mop(t: amdgpu_dsl::MemTy) -> (RClass, MOp) {
    use amdgpu_dsl::MemTy as M;
    match t {
        M::U8 => (RClass::V1, MOp::GlobalLoadU8),
        M::I8 => (RClass::V1, MOp::GlobalLoadI8),
        M::U16 => (RClass::V1, MOp::GlobalLoadU16),
        M::I16 => (RClass::V1, MOp::GlobalLoadI16),
        M::B32 => (RClass::V1, MOp::GlobalLoadF32),
        M::B64 => (RClass::V2, MOp::GlobalLoadB64),
        M::TrB8 => (RClass::V2, MOp::GlobalLoadTrB8),
        M::Tr4B64 => (RClass::V2, MOp::GlobalLoadTr4B64),
        M::Tr16B128 => (RClass::V4, MOp::GlobalLoadTr16B128),
        M::B96 => (RClass::V4, MOp::GlobalLoadB96),
        M::B128 => (RClass::V4, MOp::GlobalLoadB128),
    }
}

fn global_d16_mop(t: amdgpu_dsl::D16Ty, hi: bool) -> MOp {
    use amdgpu_dsl::D16Ty as D;
    match (t, hi) {
        (D::U8, false) => MOp::GlobalLoadD16U8,
        (D::U8, true) => MOp::GlobalLoadD16U8Hi,
        (D::I8, false) => MOp::GlobalLoadD16I8,
        (D::I8, true) => MOp::GlobalLoadD16I8Hi,
        (D::B16, false) => MOp::GlobalLoadD16B16,
        (D::B16, true) => MOp::GlobalLoadD16B16Hi,
    }
}

fn buffer_load_mop(t: amdgpu_dsl::MemTy) -> (RClass, MOp) {
    use amdgpu_dsl::MemTy as M;
    match t {
        M::U8 => (RClass::V1, MOp::BufferLoadU8),
        M::I8 => (RClass::V1, MOp::BufferLoadI8),
        M::U16 => (RClass::V1, MOp::BufferLoadU16),
        M::I16 => (RClass::V1, MOp::BufferLoadI16),
        M::B32 => (RClass::V1, MOp::BufferLoadDwordX1),
        // (TrB8: rejected by the IR verifier outside global loads)
        M::B64 | M::TrB8 | M::Tr4B64 => (RClass::V2, MOp::BufferLoadDwordX2),
        M::B96 => (RClass::V4, MOp::BufferLoadB96),
        M::B128 | M::Tr16B128 => (RClass::V4, MOp::BufferLoadDwordX4),
    }
}

fn lds_load_mop(t: amdgpu_dsl::MemTy) -> (RClass, MOp) {
    use amdgpu_dsl::MemTy as M;
    match t {
        M::U8 => (RClass::V1, MOp::LdsReadU8),
        M::I8 => (RClass::V1, MOp::LdsReadI8),
        M::U16 => (RClass::V1, MOp::LdsReadU16),
        M::I16 => (RClass::V1, MOp::LdsReadI16),
        M::B32 => (RClass::V1, MOp::LdsReadB32),
        // (TrB8: rejected by the IR verifier outside global loads)
        M::B64 | M::TrB8 | M::Tr4B64 => (RClass::V2, MOp::LdsReadB64),
        M::B96 => (RClass::V4, MOp::LdsReadB96),
        M::B128 | M::Tr16B128 => (RClass::V4, MOp::LdsReadB128),
    }
}

fn lds_d16_mop(t: amdgpu_dsl::D16Ty, hi: bool) -> MOp {
    use amdgpu_dsl::D16Ty as D;
    match (t, hi) {
        (D::U8, false) => MOp::LdsReadD16U8,
        (D::U8, true) => MOp::LdsReadD16U8Hi,
        (D::I8, false) => MOp::LdsReadD16I8,
        (D::I8, true) => MOp::LdsReadD16I8Hi,
        (D::B16, false) => MOp::LdsReadD16B16,
        (D::B16, true) => MOp::LdsReadD16B16Hi,
    }
}

fn global_store_mop(t: amdgpu_dsl::MemTy, hi: bool) -> Result<MOp, String> {
    use amdgpu_dsl::MemTy as M;
    Ok(match (t, hi) {
        (M::U8 | M::I8, false) => MOp::GlobalStoreB8,
        (M::U8 | M::I8, true) => MOp::GlobalStoreB8Hi,
        (M::U16 | M::I16, false) => MOp::GlobalStoreU16,
        (M::U16 | M::I16, true) => MOp::GlobalStoreB16Hi,
        (M::B32, false) => MOp::GlobalStoreF32,
        (M::B64, false) => MOp::GlobalStoreF32x2,
        (M::B96, false) => MOp::GlobalStoreB96,
        (M::B128, false) => MOp::GlobalStoreF32x4,
        (M::TrB8 | M::Tr4B64 | M::Tr16B128, _) => return Err("no transposing store (the transposing forms are loads)".into()),
        (t, true) => return Err(format!("a d16_hi store of {t:?}: only 8 / 16-bit stores have a hi form")),
    })
}

fn buffer_store_mop(t: amdgpu_dsl::MemTy, hi: bool) -> Result<MOp, String> {
    use amdgpu_dsl::MemTy as M;
    Ok(match (t, hi) {
        (M::U8 | M::I8, false) => MOp::BufferStoreB8,
        (M::U8 | M::I8, true) => MOp::BufferStoreB8Hi,
        (M::U16 | M::I16, false) => MOp::BufferStoreB16,
        (M::U16 | M::I16, true) => MOp::BufferStoreB16Hi,
        (M::B32, false) => MOp::BufferStoreDwordX1,
        (M::B64, false) => MOp::BufferStoreDwordX2,
        (M::B96, false) => MOp::BufferStoreB96,
        (M::B128, false) => MOp::BufferStoreDwordX4,
        (M::TrB8 | M::Tr4B64 | M::Tr16B128, _) => return Err("no transposing store (the transposing forms are loads)".into()),
        (t, true) => return Err(format!("a d16_hi store of {t:?}: only 8 / 16-bit stores have a hi form")),
    })
}

fn lds_store_mop(t: amdgpu_dsl::MemTy, hi: bool) -> Result<MOp, String> {
    use amdgpu_dsl::MemTy as M;
    Ok(match (t, hi) {
        (M::U8 | M::I8, false) => MOp::LdsWriteB8,
        (M::U8 | M::I8, true) => MOp::LdsWriteB8Hi,
        (M::U16 | M::I16, false) => MOp::LdsWriteB16,
        (M::U16 | M::I16, true) => MOp::LdsWriteB16Hi,
        (M::B32, false) => MOp::LdsWriteB32,
        (M::B64, false) => MOp::LdsWriteB64,
        (M::B96, false) => MOp::LdsWriteB96,
        (M::B128, false) => MOp::LdsWriteB128,
        (M::TrB8 | M::Tr4B64 | M::Tr16B128, _) => return Err("no transposing store (the transposing forms are loads)".into()),
        (t, true) => return Err(format!("a d16_hi store of {t:?}: only 8 / 16-bit stores have a hi form")),
    })
}

/// (C form, zero-C form) MOps of an MFMA kind.
fn mfma_mop(k: amdgpu_dsl::MmaKind) -> Result<(MOp, MOp), String> {
    use amdgpu_dsl::{MmaShape as S, MmaTy as T};
    if k.scaled || k.a != k.b {
        return Err(format!("mfma {k:?}: not supported yet"));
    }
    Ok(match (k.shape, k.a) {
        (S::M16N16K32, T::Bf16) => (MOp::VMfma16x16x32Bf16, MOp::VMfma16x16x32Bf16Z),
        (S::M32N32K16, T::Bf16) => (MOp::VMfma32x32x16Bf16, MOp::VMfma32x32x16Bf16Z),
        (S::M16N16K32, T::F16) => (MOp::VMfma16x16x32F16, MOp::VMfma16x16x32F16Z),
        (S::M32N32K16, T::F16) => (MOp::VMfma32x32x16F16, MOp::VMfma32x32x16F16Z),
        (S::M16N16K64, T::I8) => (MOp::VMfma16x16x64I8, MOp::VMfma16x16x64I8Z),
        (S::M32N32K32, T::I8) => (MOp::VMfma32x32x32I8, MOp::VMfma32x32x32I8Z),
        _ => return Err(format!("mfma {k:?}: not supported yet")),
    })
}

/// (C form, zero-C form, imm) of a block-scaled f8f6f4 MFMA with A / B format select (imm = opsel | cbsz << 8 | blgp << 12).
fn scaled_mfma_mop(k: amdgpu_dsl::MmaKind, opsel: u8) -> Result<(MOp, MOp, i64), String> {
    use amdgpu_dsl::{MmaKind, MmaShape as S};
    let (Some(ca), Some(cb)) = (MmaKind::f8f6f4_code(k.a), MmaKind::f8f6f4_code(k.b)) else {
        return Err(format!("mfma {k:?}: scaled MFMA needs f8f6f4 operand types"));
    };
    let size = |t| k.operand_dwords(t);
    let imm = (opsel as i64 & 0x33) | ((ca as i64) << 8) | ((cb as i64) << 12);
    let m = |c: MOp, z: MOp| Ok((c, z, imm));
    match (k.shape, size(k.a), size(k.b)) {
        (S::M16N16K128, 4, 4) => m(MOp::VMfmaScale16x16x128A4B4, MOp::VMfmaScale16x16x128A4B4Z),
        (S::M16N16K128, 4, 6) => m(MOp::VMfmaScale16x16x128A4B6, MOp::VMfmaScale16x16x128A4B6Z),
        (S::M16N16K128, 4, 8) => m(MOp::VMfmaScale16x16x128A4B8, MOp::VMfmaScale16x16x128A4B8Z),
        (S::M16N16K128, 6, 4) => m(MOp::VMfmaScale16x16x128A6B4, MOp::VMfmaScale16x16x128A6B4Z),
        (S::M16N16K128, 6, 6) => m(MOp::VMfmaScale16x16x128A6B6, MOp::VMfmaScale16x16x128A6B6Z),
        (S::M16N16K128, 6, 8) => m(MOp::VMfmaScale16x16x128A6B8, MOp::VMfmaScale16x16x128A6B8Z),
        (S::M16N16K128, 8, 4) => m(MOp::VMfmaScale16x16x128A8B4, MOp::VMfmaScale16x16x128A8B4Z),
        (S::M16N16K128, 8, 6) => m(MOp::VMfmaScale16x16x128A8B6, MOp::VMfmaScale16x16x128A8B6Z),
        (S::M16N16K128, 8, 8) => m(MOp::VMfmaScale16x16x128A8B8, MOp::VMfmaScale16x16x128A8B8Z),
        (S::M32N32K64, 4, 4) => m(MOp::VMfmaScale32x32x64A4B4, MOp::VMfmaScale32x32x64A4B4Z),
        (S::M32N32K64, 4, 6) => m(MOp::VMfmaScale32x32x64A4B6, MOp::VMfmaScale32x32x64A4B6Z),
        (S::M32N32K64, 4, 8) => m(MOp::VMfmaScale32x32x64A4B8, MOp::VMfmaScale32x32x64A4B8Z),
        (S::M32N32K64, 6, 4) => m(MOp::VMfmaScale32x32x64A6B4, MOp::VMfmaScale32x32x64A6B4Z),
        (S::M32N32K64, 6, 6) => m(MOp::VMfmaScale32x32x64A6B6, MOp::VMfmaScale32x32x64A6B6Z),
        (S::M32N32K64, 6, 8) => m(MOp::VMfmaScale32x32x64A6B8, MOp::VMfmaScale32x32x64A6B8Z),
        (S::M32N32K64, 8, 4) => m(MOp::VMfmaScale32x32x64A8B4, MOp::VMfmaScale32x32x64A8B4Z),
        (S::M32N32K64, 8, 6) => m(MOp::VMfmaScale32x32x64A8B6, MOp::VMfmaScale32x32x64A8B6Z),
        (S::M32N32K64, 8, 8) => m(MOp::VMfmaScale32x32x64A8B8, MOp::VMfmaScale32x32x64A8B8Z),
        _ => Err(format!("mfma {k:?}: not a scaled f8f6f4 shape")),
    }
}

/// (MOp, partial write with the old value as the last operand) of a conversion.
fn cvt_mop(o: amdgpu_dsl::CvtOp) -> (MOp, bool) {
    use amdgpu_dsl::CvtOp as C;
    match o {
        C::PkF32Fp8 => (MOp::VCvtPkF32Fp8, false),
        C::PkF32Bf8 => (MOp::VCvtPkF32Bf8, false),
        C::F32Fp8 => (MOp::VCvtF32Fp8, false),
        C::F32Bf8 => (MOp::VCvtF32Bf8, false),
        C::PkBf8F32 => (MOp::VCvtPkBf8F32, true),
        C::ScalePkBf16Fp8 => (MOp::VCvtScalePkBf16Fp8, false),
        C::ScalePkF16Fp8 => (MOp::VCvtScalePkF16Fp8, false),
        C::ScalePkBf16Bf8 => (MOp::VCvtScalePkBf16Bf8, false),
        C::ScalePkF16Bf8 => (MOp::VCvtScalePkF16Bf8, false),
        C::ScalePkF32Fp8 => (MOp::VCvtScalePkF32Fp8, false),
        C::ScalePkF32Bf8 => (MOp::VCvtScalePkF32Bf8, false),
        C::ScalePkF32Fp4 => (MOp::VCvtScalePkF32Fp4, false),
        C::Scale2xPk16Fp6F32 => (MOp::VCvtScale2xPk16Fp6F32, false),
        C::Scale2xPk16Bf6F32 => (MOp::VCvtScale2xPk16Bf6F32, false),
        C::ScalePk32Fp6F16 => (MOp::VCvtScalePk32Fp6F16, false),
        C::ScalePk32Fp6Bf16 => (MOp::VCvtScalePk32Fp6Bf16, false),
        C::ScalePk32Bf6F16 => (MOp::VCvtScalePk32Bf6F16, false),
        C::ScalePk32Bf6Bf16 => (MOp::VCvtScalePk32Bf6Bf16, false),
        C::ScalePk32F16Fp6 => (MOp::VCvtScalePk32F16Fp6, false),
        C::ScalePk32Bf16Fp6 => (MOp::VCvtScalePk32Bf16Fp6, false),
        C::ScalePk32F16Bf6 => (MOp::VCvtScalePk32F16Bf6, false),
        C::ScalePk32Bf16Bf6 => (MOp::VCvtScalePk32Bf16Bf6, false),
        C::ScalePkBf16Fp4 => (MOp::VCvtScalePkBf16Fp4, false),
        C::ScalePkF16Fp4 => (MOp::VCvtScalePkF16Fp4, false),
        C::ScalePkFp8F32 => (MOp::VCvtScalePkFp8F32, true),
        C::ScalePkBf8F32 => (MOp::VCvtScalePkBf8F32, true),
        C::ScalePkFp4F32 => (MOp::VCvtScalePkFp4F32, true),
        C::PkU8F32 => (MOp::VCvtPkU8F32, false),
        C::PkI16I32 => (MOp::VCvtPkI16I32, false),
        C::PkU16U32 => (MOp::VCvtPkU16U32, false),
    }
}

fn dpp_alu_mop(o: amdgpu_dsl::DppAluOp) -> MOp {
    use amdgpu_dsl::DppAluOp as D;
    match o {
        D::AddF32 => MOp::VAddF32Dpp,
        D::SubF32 => MOp::VSubF32Dpp,
        D::MulF32 => MOp::VMulF32Dpp,
        D::MaxF32 => MOp::VMaxF32Dpp,
        D::MinF32 => MOp::VMinF32Dpp,
        D::AddU32 => MOp::VAddU32Dpp,
        D::MaxI32 => MOp::VMaxI32Dpp,
        D::MinI32 => MOp::VMinI32Dpp,
        D::MaxU32 => MOp::VMaxU32Dpp,
        D::MinU32 => MOp::VMinU32Dpp,
        D::AndB32 => MOp::VAndB32Dpp,
        D::OrB32 => MOp::VOrB32Dpp,
        D::XorB32 => MOp::VXorB32Dpp,
    }
}

fn lds_atomic_mop(o: amdgpu_dsl::AtomicOp, rtn: bool) -> MOp {
    use amdgpu_dsl::AtomicOp as A;
    match (o, rtn) {
        (A::AddU32, false) => MOp::LdsAtomicAddU32,
        (A::AddU32, true) => MOp::LdsAtomicAddU32Rtn,
        (A::MaxU32, false) => MOp::LdsAtomicMaxU32,
        (A::MaxU32, true) => MOp::LdsAtomicMaxU32Rtn,
        (A::MinU32, false) => MOp::LdsAtomicMinU32,
        (A::MinU32, true) => MOp::LdsAtomicMinU32Rtn,
        (A::MaxI32, false) => MOp::LdsAtomicMaxI32,
        (A::MaxI32, true) => MOp::LdsAtomicMaxI32Rtn,
        (A::MinI32, false) => MOp::LdsAtomicMinI32,
        (A::MinI32, true) => MOp::LdsAtomicMinI32Rtn,
        (A::IncU32, false) => MOp::LdsAtomicIncU32,
        (A::IncU32, true) => MOp::LdsAtomicIncU32Rtn,
        (A::AddF32, false) => MOp::LdsAtomicAddF32,
        (A::AddF32, true) => MOp::LdsAtomicAddF32Rtn,
        (A::PkAddBf16 | A::PkAddF16 | A::SwapU32, _) => MOp::LdsAtomicAddF32Rtn, // rejected by the verifier (no LDS packed 16-bit / swap atomics here)
    }
}

fn global_atomic_mop(o: amdgpu_dsl::AtomicOp, rtn: bool) -> MOp {
    use amdgpu_dsl::AtomicOp as A;
    match (o, rtn) {
        (A::AddU32, false) => MOp::GlobalAtomicAddU32,
        (A::AddU32, true) => MOp::GlobalAtomicAddU32Rtn,
        (A::MaxU32, false) => MOp::GlobalAtomicMaxU32,
        (A::MaxU32, true) => MOp::GlobalAtomicMaxU32Rtn,
        (A::MinU32, false) => MOp::GlobalAtomicMinU32,
        (A::MinU32, true) => MOp::GlobalAtomicMinU32Rtn,
        (A::MaxI32, false) => MOp::GlobalAtomicMaxI32,
        (A::MaxI32, true) => MOp::GlobalAtomicMaxI32Rtn,
        (A::MinI32, false) => MOp::GlobalAtomicMinI32,
        (A::MinI32, true) => MOp::GlobalAtomicMinI32Rtn,
        (A::IncU32, false) => MOp::GlobalAtomicIncU32,
        (A::IncU32, true) => MOp::GlobalAtomicIncU32Rtn,
        (A::SwapU32, _) => MOp::GlobalAtomicSwapU32Rtn,
        (A::AddF32, false) => MOp::GlobalAtomicAddF32,
        (A::AddF32, true) => MOp::GlobalAtomicAddF32Rtn,
        (A::PkAddBf16, false) => MOp::GlobalAtomicPkAddBf16,
        (A::PkAddBf16, true) => MOp::GlobalAtomicPkAddBf16Rtn,
        (A::PkAddF16, false) => MOp::GlobalAtomicPkAddF16,
        (A::PkAddF16, true) => MOp::GlobalAtomicPkAddF16Rtn,
    }
}

/// (C form, zero-C form, imm = cbsz << 8 | blgp << 12) of an UNSCALED f8f6f4 MFMA kind (None for the other kinds).
fn plain_f8f6f4_mop(k: amdgpu_dsl::MmaKind) -> Option<(MOp, MOp, i64)> {
    use amdgpu_dsl::{MmaKind, MmaShape as S};
    if k.scaled || !matches!(k.shape, S::M16N16K128 | S::M32N32K64) {
        return None;
    }
    let (ca, cb) = (MmaKind::f8f6f4_code(k.a)?, MmaKind::f8f6f4_code(k.b)?);
    let imm = ((ca as i64) << 8) | ((cb as i64) << 12);
    let m = |c: MOp, z: MOp| Some((c, z, imm));
    match (k.shape, k.operand_dwords(k.a), k.operand_dwords(k.b)) {
        (S::M16N16K128, 4, 4) => m(MOp::VMfmaPlain16x16x128A4B4, MOp::VMfmaPlain16x16x128A4B4Z),
        (S::M16N16K128, 4, 6) => m(MOp::VMfmaPlain16x16x128A4B6, MOp::VMfmaPlain16x16x128A4B6Z),
        (S::M16N16K128, 4, 8) => m(MOp::VMfmaPlain16x16x128A4B8, MOp::VMfmaPlain16x16x128A4B8Z),
        (S::M16N16K128, 6, 4) => m(MOp::VMfmaPlain16x16x128A6B4, MOp::VMfmaPlain16x16x128A6B4Z),
        (S::M16N16K128, 6, 6) => m(MOp::VMfmaPlain16x16x128A6B6, MOp::VMfmaPlain16x16x128A6B6Z),
        (S::M16N16K128, 6, 8) => m(MOp::VMfmaPlain16x16x128A6B8, MOp::VMfmaPlain16x16x128A6B8Z),
        (S::M16N16K128, 8, 4) => m(MOp::VMfmaPlain16x16x128A8B4, MOp::VMfmaPlain16x16x128A8B4Z),
        (S::M16N16K128, 8, 6) => m(MOp::VMfmaPlain16x16x128A8B6, MOp::VMfmaPlain16x16x128A8B6Z),
        (S::M16N16K128, 8, 8) => m(MOp::VMfmaPlain16x16x128A8B8, MOp::VMfmaPlain16x16x128A8B8Z),
        (S::M32N32K64, 4, 4) => m(MOp::VMfmaPlain32x32x64A4B4, MOp::VMfmaPlain32x32x64A4B4Z),
        (S::M32N32K64, 4, 6) => m(MOp::VMfmaPlain32x32x64A4B6, MOp::VMfmaPlain32x32x64A4B6Z),
        (S::M32N32K64, 4, 8) => m(MOp::VMfmaPlain32x32x64A4B8, MOp::VMfmaPlain32x32x64A4B8Z),
        (S::M32N32K64, 6, 4) => m(MOp::VMfmaPlain32x32x64A6B4, MOp::VMfmaPlain32x32x64A6B4Z),
        (S::M32N32K64, 6, 6) => m(MOp::VMfmaPlain32x32x64A6B6, MOp::VMfmaPlain32x32x64A6B6Z),
        (S::M32N32K64, 6, 8) => m(MOp::VMfmaPlain32x32x64A6B8, MOp::VMfmaPlain32x32x64A6B8Z),
        (S::M32N32K64, 8, 4) => m(MOp::VMfmaPlain32x32x64A8B4, MOp::VMfmaPlain32x32x64A8B4Z),
        (S::M32N32K64, 8, 6) => m(MOp::VMfmaPlain32x32x64A8B6, MOp::VMfmaPlain32x32x64A8B6Z),
        (S::M32N32K64, 8, 8) => m(MOp::VMfmaPlain32x32x64A8B8, MOp::VMfmaPlain32x32x64A8B8Z),
        _ => None,
    }
}

/// `f` with every branch / select / not operand that is an `AnyLane(c)` value replaced by `c`.
fn exact_pinned_consts(f: &Function) -> Function {
    let mut file: HashMap<ValueId, bool> = HashMap::new();
    for mk in &f.reg_plan {
        match mk {
            amdgpu_dsl::RegMark::PinV { r: amdgpu_dsl::RegRef::Val(v), .. } => {
                file.insert(*v, false);
            }
            amdgpu_dsl::RegMark::PinS { r: amdgpu_dsl::RegRef::Val(v), .. } => {
                file.insert(*v, true);
            }
            _ => {}
        }
    }
    let mut g = f.clone();
    g.edit_stmts(|stmts| {
        for s in stmts.iter_mut() {
            if let Stmt::Let { dst, op } = s {
                let (ty, a) = match op {
                    Op::ConstI32(k) => (DType::I32, Opnd::I32(*k)),
                    Op::ConstF32(x) => (DType::F32, Opnd::F32(*x)),
                    _ => continue,
                };
                match file.get(dst) {
                    Some(false) => *op = Op::MovV { ty, a },
                    Some(true) => *op = Op::MovS { ty, a },
                    None => {}
                }
            }
        }
    });
    g
}

fn strip_any_lane(f: &Function) -> Function {
    use amdgpu_dsl::ir_text::IrIds;
    let mut map: HashMap<ValueId, Opnd> = HashMap::new();
    for s in f.stmts() {
        if let Stmt::Let { dst, op: Op::AnyLane(c) } = s {
            let c = match c {
                Opnd::Val(v) => map.get(v).copied().unwrap_or(*c),
                o => *o,
            };
            map.insert(*dst, c);
        }
    }
    let mut g = f.clone();
    g.edit_stmts(|stmts| {
        // the marker statements stay (lowered as an alias of their condition, no code) for any other use
        for s in stmts.iter_mut() {
            // substitute operands: only Val ids that are markers (their replacement may itself be a Val)
            let mut todo: Vec<(ValueId, Opnd)> = Vec::new();
            s.ids(&mut |v| {
                if let Some(r) = map.get(v) {
                    todo.push((*v, *r));
                }
            }, &mut |_| {});
            if todo.is_empty() {
                continue;
            }
            *s = subst_stmt(s, &map);
        }
    });
    g
}

/// Replace `Opnd::Val(v)` operands of a statement by `map[v]` (markers only).
fn subst_stmt(s: &Stmt, map: &HashMap<ValueId, Opnd>) -> Stmt {
    let sub = |o: &Opnd| -> Opnd {
        match o {
            Opnd::Val(v) => map.get(v).copied().unwrap_or(*o),
            _ => *o,
        }
    };
    match s {
        Stmt::BeginIf { cond } => Stmt::BeginIf { cond: sub(cond) },
        Stmt::BreakIf { cond } => Stmt::BreakIf { cond: sub(cond) },
        Stmt::Let { dst, op: Op::Select { ty, cond, a, b } } => Stmt::Let { dst: *dst, op: Op::Select { ty: *ty, cond: sub(cond), a: sub(a), b: sub(b) } },
        other => other.clone(),
    }
}

thread_local! {
    /// the statements in lowering order (`MInst::stmt` - 1 indexes it): the exact-mode report of the last lowering on this thread
    static LAST_STMTS: std::cell::RefCell<Vec<Stmt>> = std::cell::RefCell::new(Vec::new());
    /// `TrustWait` statements of the last lowering (their `MInst::stmt` numbering): the next statement's waits check is waived
    static LAST_TRUSTS: std::cell::RefCell<Vec<u32>> = std::cell::RefCell::new(Vec::new());
    /// `TrustHazard` statements of the last lowering: the next statement's gfx1250 software-hazard check is waived
    static LAST_TRUST_HAZARDS: std::cell::RefCell<Vec<u32>> = std::cell::RefCell::new(Vec::new());
    /// the function being lowered is exact (read by the cleanup passes that rewrite instructions)
    static EXACT_LOWERING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static LAST_ORIGINS: std::cell::RefCell<Vec<(VReg, ValueId)>> = std::cell::RefCell::new(Vec::new());
}

/// (virtual register, value) pairs of the most recent `lower` on this thread (diagnostics).
/// The statements of the last lowering on this thread, in the order `MInst::stmt` counts them.
pub fn last_stmts() -> Vec<Stmt> {
    LAST_STMTS.with(|s| s.borrow().clone())
}

/// The `TrustWait` statements of the last lowering on this thread (`MInst::stmt` numbering).
pub fn last_trusts() -> Vec<u32> {
    LAST_TRUSTS.with(|s| s.borrow().clone())
}

/// The `TrustHazard` statements of the last lowering on this thread (`MInst::stmt` numbering).
pub fn last_trust_hazards() -> Vec<u32> {
    LAST_TRUST_HAZARDS.with(|s| s.borrow().clone())
}

pub fn last_vreg_origins() -> Vec<(VReg, ValueId)> {
    LAST_ORIGINS.with(|o| o.borrow().clone())
}

/// `v_cmp x, y ; v_cndmask d, b, a` (d = vcc ? a : b) with {a, b} = {x, y}: a min / max of x and y. Rewritten to one v_min / v_max when nothing
/// else reads that vcc; the compare then has no reader and is removed. Saves the compare, the vcc hazard wait states before the cndmask and keeps
/// vcc free. f32: identical for ordered operands (a NaN operand: v_min / v_max return the other operand, the select returned b).
fn select_minmax(m: &mut MFunction) {
    use MOp::*;
    let fminmax = opt_on("fminmax");
    // (compare, select-a-is-x gives) -> (op when a == x, op when a == y)
    let pick = |c: MOp| -> Option<(MOp, MOp)> {
        Some(match c {
            VCmpLtI32 | VCmpLeI32 => (VMinI32, VMaxI32),
            VCmpGtI32 | VCmpGeI32 => (VMaxI32, VMinI32),
            VCmpLtU32 | VCmpLeU32 => (VMinU32, VMaxU32),
            VCmpGtU32 | VCmpGeU32 => (VMaxU32, VMinU32),
            // f32 only with `fminmax` (opt-in): the select and v_min / v_max differ when the second compare operand is a NaN (the select
            // returns it, v_min / v_max the other operand) and for +0 / -0 (the select keeps the compare's order, v_min / v_max their own)
            VCmpLtF32 | VCmpLeF32 if fminmax => (VMinF32, VMaxF32),
            VCmpGtF32 | VCmpGeF32 if fminmax => (VMaxF32, VMinF32),
            _ => return None,
        })
    };
    let mut next_vreg = m.vregs.len() as VReg;
    let mut new_classes: Vec<RClass> = Vec::new();
    for b in &mut m.blocks {
        let mut i = 0;
        while i < b.insts.len() {
            let c = b.insts[i].clone();
            let Some((op_ax, op_ay)) = pick(c.op) else {
                i += 1;
                continue;
            };
            if c.dst.is_some() || c.srcs.len() != 2 || c.pin {
                i += 1;
                continue;
            }
            // the select: the next instruction that touches vcc must be a v_cndmask with a register `a` operand; only const movs may sit between
            let mut k = i + 1;
            while k < b.insts.len() && b.insts[k].op == VMovB32 && matches!(b.insts[k].srcs.first(), Some(Src::Imm(_))) {
                k += 1;
            }
            if k >= b.insts.len() || b.insts[k].op != VCndmask || b.insts[k].pin {
                i += 1;
                continue;
            }
            let s = b.insts[k].clone();
            let (Some(d), Some(Src::Reg(a))) = (s.dst, s.srcs.get(1).cloned()) else {
                i += 1;
                continue;
            };
            let bs = s.srcs[0].clone();
            let same = |p: &Src, q: &Src| match (p, q) {
                (Src::Reg(x), Src::Reg(y)) => x == y,
                (Src::Imm(x), Src::Imm(y)) => x == y,
                _ => false,
            };
            let (x, y) = (&c.srcs[0], &c.srcs[1]);
            let op = if same(&Src::Reg(a), x) && same(&bs, y) {
                op_ax
            } else if same(&Src::Reg(a), y) && same(&bs, x) {
                op_ay
            } else {
                i += 1;
                continue;
            };
            // no other reader of this vcc: scan forward until the next vcc writer
            let mut other = false;
            for z in b.insts.iter().skip(k + 1) {
                let at = crate::op_attrs::attrs(z.op);
                if at.vcc_read || at.consumes_vcc {
                    other = true;
                    break;
                }
                if at.vcc_write || at.defines_vcc {
                    break;
                }
            }
            if other || matches!(b.term, Term::CondGoto { .. }) && !b.insts.iter().skip(k + 1).any(|z| { let at = crate::op_attrs::attrs(z.op); at.vcc_write || at.defines_vcc }) {
                i += 1;
                continue;
            }
            // operands: registers (an inline-constant `b` is materialised: still one instruction less and no vcc hazard)
            let mut pre: Option<MInst> = None;
            let bo = match bs {
                Src::Reg(r) => r,
                Src::Imm(v) => {
                    let r = next_vreg;
                    next_vreg += 1;
                    new_classes.push(RClass::V1);
                    pre = Some(MInst::new(VMovB32).def(r).src(Src::Imm(v)));
                    r
                }
            };
            let mut mm = MInst::new(op).def(d).srcreg(a).srcreg(bo);
            mm.region = s.region;
        mm.unit = s.unit;
            mm.origin = s.origin;
            b.insts[k] = mm;
            if let Some(p) = pre {
                b.insts.insert(k, p);
            }
            b.insts.remove(i); // the compare: its only reader is gone
            i += 1;
        }
    }
    m.vregs.extend(new_classes);
}

/// `min(max(x, lo), hi)` with constant lo <= hi -> `v_med3(x, lo, hi)`; `min(min(a, b), c)` -> `v_min3`, `max(max(a, b), c)` -> `v_max3` (the inner
/// result used once, in the same block).
fn fuse_minmax3(m: &mut MFunction) {
    use MOp::*;
    let mut uses: HashMap<VReg, u32> = HashMap::new();
    for b in &m.blocks {
        for inst in &b.insts {
            for r in inst.uses() {
                *uses.entry(m.canon(r)).or_insert(0) += 1;
            }
        }
    }
    let alias = m.alias.clone();
    // the register a value lives in, through views (a write to any part of a tuple writes its base)
    let base = |r: VReg| alias.get(&r).map(|a| a.0).unwrap_or(r);
    for b in &mut m.blocks {
        // constants defined in this block (v_mov r, imm)
        let mut konst: HashMap<VReg, i64> = HashMap::new();
        let mut def_at: HashMap<VReg, usize> = HashMap::new();
        let mut dead = vec![false; b.insts.len()];
        for i in 0..b.insts.len() {
            let inst = b.insts[i].clone();
            if let Some(d) = inst.dst {
                let bd = base(d);
                konst.retain(|r, _| base(*r) != bd);
                if inst.op == VMovB32 {
                    if let Some(Src::Imm(v)) = inst.srcs.first() {
                        konst.insert(d, *v);
                    }
                }
            }
            let outer = inst.op;
            let pair = match outer {
                VMinI32 => Some((VMaxI32, VMed3I32, VMinI32, VMin3I32)),
                VMinU32 => Some((VMaxU32, VMed3U32, VMinU32, VMin3U32)),
                VMinF32 => Some((VMaxF32, VMed3F32, VMinF32, VMin3F32)),
                VMaxI32 => Some((VMaxI32, VMax3I32, VMaxI32, VMax3I32)),
                VMaxU32 => Some((VMaxU32, VMax3U32, VMaxU32, VMax3U32)),
                VMaxF32 => Some((VMaxF32, VMax3F32, VMaxF32, VMax3F32)),
                _ => None,
            };
            if let (Some((inner_max, med3, same_inner, three)), Some(d), 2) = (pair, inst.dst, inst.srcs.len()) {
                let regs: Vec<VReg> = inst.srcs.iter().filter_map(|s| if let Src::Reg(r) = s { Some(*r) } else { None }).collect();
                if regs.len() == 2 {
                    for (ti, oi) in [(0usize, 1usize), (1, 0)] {
                        let (t, other) = (regs[ti], regs[oi]);
                        let Some(&j) = def_at.get(&t) else { continue };
                        if dead[j] || alias.contains_key(&t) || uses.get(&t).copied().unwrap_or(0) != 1 || b.insts[j].pin {
                            continue;
                        }
                        let inner = b.insts[j].clone();
                        let iregs: Vec<VReg> = inner.srcs.iter().filter_map(|s| if let Src::Reg(r) = s { Some(*r) } else { None }).collect();
                        if iregs.len() != 2 || inner.srcs.len() != 2 {
                            continue;
                        }
                        // the inner operands must not be redefined between j and i
                        // (through views: a write to any part of an operand's tuple, e.g. an MFMA into the tuple a lane view reads)
                        let redefined = b.insts[j + 1..i].iter().any(|z| z.dst.map_or(false, |x| iregs.iter().any(|r| base(*r) == base(x))));
                        if redefined {
                            continue;
                        }
                        let new = if matches!(outer, VMinI32 | VMinU32 | VMinF32) && inner.op == inner_max {
                            // min(max(x, lo), hi): lo, hi constants with lo <= hi (f32 only with `fminmax`: v_med3_f32's NaN handling is
                            // not the min / max chain's)
                            if outer == VMinF32 && !opt_on("fminmax") {
                                continue;
                            }
                            let (x, lo) = match (konst.get(&iregs[0]), konst.get(&iregs[1])) {
                                (None, Some(l)) => (iregs[0], (iregs[1], *l)),
                                (Some(l), None) => (iregs[1], (iregs[0], *l)),
                                _ => continue,
                            };
                            let Some(&hi) = konst.get(&other) else { continue };
                            let ok = match outer {
                                VMinI32 => (lo.1 as i32) <= (hi as i32),
                                VMinU32 => (lo.1 as u32) <= (hi as u32),
                                _ => f32::from_bits(lo.1 as u32) <= f32::from_bits(hi as u32),
                            };
                            if !ok {
                                continue;
                            }
                            MInst::new(med3).def(d).srcreg(x).srcreg(lo.0).srcreg(other)
                        } else if inner.op == same_inner {
                            MInst::new(three).def(d).srcreg(iregs[0]).srcreg(iregs[1]).srcreg(other)
                        } else {
                            continue;
                        };
                        let mut new = new;
                        new.region = inst.region;
        new.unit = inst.unit;
                        new.origin = inst.origin;
                        b.insts[i] = new;
                        dead[j] = true;
                        break;
                    }
                }
            }
            if let Some(d) = b.insts[i].dst {
                def_at.insert(d, i);
            }
        }
        let mut k = 0;
        b.insts.retain(|_| {
            let keep = !dead[k];
            k += 1;
            keep
        });
    }
}

/// Ops with an effect beyond their value (memory, counters, lane state): never ghosts.
fn op_has_effect(op: &Op) -> bool {
    let d = format!("{op:?}");
    ["Load", "Atomic", "Store", "MemTime", "Mfma", "Smfmac", "ReadFirstLane", "Permlane", "Dpp", "Swizzle", "Bpermute"].iter().any(|k| d.starts_with(k))
}

/// Uses of each value: every operand occurrence of every statement that reads at run time (contract markers read nothing). The "single
/// use" folds (in-place loop entry, load coalescing, MFMA accumulator reuse, producer retargeting) rely on this count being complete.
pub(crate) fn value_use_counts(f: &Function) -> HashMap<ValueId, usize> {
    let mut use_counts: HashMap<ValueId, usize> = HashMap::new();
    let mut count = |o: &Opnd| {
        if let Opnd::Val(v) = o {
            *use_counts.entry(*v).or_insert(0) += 1;
        }
    };
    for st in f.stmts() {
        match st {
            Stmt::Let { op, .. } => {
                for o in op.operands() {
                    count(&o);
                }
            }
            Stmt::TileProduce { .. } | Stmt::TileConsume { .. } | Stmt::Assume { .. } => {}
            _ => {
                for o in amdgpu_dsl::stmt_operands(st) {
                    count(&o);
                }
            }
        }
    }
    use_counts
}

/// May the definition at statement `k` (operation `op`) be evaluated at its reader, statement `to`, instead? Only if it would see the same
/// operands and the same EXEC: no `set_var` of a variable it reads, no EXEC change and no control-flow boundary in between.
pub(crate) fn def_movable(stmts: &[Stmt], k: usize, to: usize, op: &Op) -> bool {
    let vars: Vec<amdgpu_dsl::VarId> = op.operands().iter().filter_map(|o| if let Opnd::Var(v) = o { Some(*v) } else { None }).collect();
    to > k
        && !stmts[k + 1..to].iter().any(|s| match s {
            Stmt::SetVar { var, .. } => vars.contains(var),
            Stmt::ExecAll | Stmt::ExecSet { .. } | Stmt::ExecRestore { .. } => true,
            Stmt::BeginIf { .. } | Stmt::Else | Stmt::EndIf | Stmt::BeginLoop { .. } | Stmt::EndLoop | Stmt::BreakIf { .. } | Stmt::DeclareVars { .. } => true,
            _ => false,
        })
}

#[cfg(test)]
mod peephole_preconditions {
    //! Adversarial inputs for the peephole folds (the shape of the pattern without its semantics): each fold must check the precondition,
    //! not just the opcode pattern.
    use super::*;
    use amdgpu_dsl::{CmpPred, CmpTy, DType, FnBuilder};

    /// An MFunction template (all fields set) with the given registers and one block of instructions.
    fn mf(vregs: Vec<RClass>, alias: Vec<(VReg, (VReg, u8))>, insts: Vec<MInst>) -> MFunction {
        let mut b = FnBuilder::new("pp_template", 64);
        let _ = b.let_(Op::WorkitemId);
        let mut m = lower(&b.finish()).expect("template");
        m.vregs = vregs;
        m.alias = alias.into_iter().collect();
        m.loops.clear();
        let mut blk = Block::new(0);
        blk.insts = insts;
        m.blocks = vec![blk];
        m
    }

    #[test]
    fn use_counts_see_every_reading_statement() {
        // a value read by set_m0, a scope init and a loop init: three uses (the folds that need a single use must not fire)
        let mut b = FnBuilder::new("pp_counts", 64);
        let x = b.let_(Op::WorkitemId);
        b.set_m0(x);
        let _ = b.declare_vars(&[(DType::I32, Opnd::Val(x))]);
        let _ = b.begin_loop(&[(DType::I32, Opnd::Val(x))]);
        let c = b.let_(Op::Cmp { pred: CmpPred::Ge, ty: CmpTy::I32, a: Opnd::Val(x), b: Opnd::I32(1) });
        b.break_if(c);
        b.end_loop();
        let f = b.finish();
        assert_eq!(value_use_counts(&f).get(&x).copied(), Some(4));
    }

    #[test]
    fn a_compare_is_not_moved_across_exec_or_a_variable_write() {
        let mut b = FnBuilder::new("pp_move", 64);
        let v = b.begin_loop(&[(DType::I32, Opnd::I32(0))]);
        let c = b.let_(Op::Cmp { pred: CmpPred::Lt, ty: CmpTy::I32, a: Opnd::Var(v[0]), b: Opnd::I32(4) });
        b.exec_set(0xffff);
        let n = b.let_(Op::NotI1(Opnd::Val(c)));
        b.exec_set(u64::MAX);
        let one = b.let_(Op::AddI32(Opnd::Var(v[0]), Opnd::I32(1)));
        b.set_var(v[0], one);
        let n2 = b.let_(Op::NotI1(Opnd::Val(c)));
        b.break_if(n);
        b.break_if(n2);
        b.end_loop();
        let f = b.finish();
        let st = f.stmts();
        let pos = |id: ValueId| st.iter().position(|s| matches!(s, Stmt::Let { dst, .. } if *dst == id)).unwrap();
        let cop = Op::Cmp { pred: CmpPred::Lt, ty: CmpTy::I32, a: Opnd::Var(v[0]), b: Opnd::I32(4) };
        // across exec_set: no
        assert!(!def_movable(&st, pos(c), pos(n), &cop));
        // across a set_var of an operand (and the exec changes): no
        assert!(!def_movable(&st, pos(c), pos(n2), &cop));
        // adjacent: yes
        assert!(def_movable(&st, pos(c), pos(c) + 1, &cop));
    }

    #[test]
    fn med3_is_not_formed_across_a_write_through_a_view() {
        use MOp::*;
        // r0: V4 tuple, r1 = its dword 3 (view); t = max(r1, lo); <write dword 3 of r0>; r = min(t, hi)
        let lo = MInst::new(VMovB32).def(2).src(Src::Imm(0));
        let hi = MInst::new(VMovB32).def(4).src(Src::Imm(100));
        let mk = |write: bool| {
            let mut v = vec![lo.clone(), hi.clone(), MInst::new(VMaxI32).def(3).srcreg(1).srcreg(2)];
            if write {
                v.push(MInst::new(VWriteSub).def(0).srcreg(4).imm(3));
            }
            v.push(MInst::new(VMinI32).def(5).srcreg(3).srcreg(4));
            v.push(MInst::new(VMovB32).def(6).srcreg(5));
            mf(vec![RClass::V4, RClass::V1, RClass::V1, RClass::V1, RClass::V1, RClass::V1, RClass::V1], vec![(1, (0, 3))], v)
        };
        let mut ok = mk(false);
        fuse_minmax3(&mut ok);
        assert!(ok.blocks[0].insts.iter().any(|i| i.op == VMed3I32), "control: the fold applies without the write");
        let mut bad = mk(true);
        fuse_minmax3(&mut bad);
        assert!(!bad.blocks[0].insts.iter().any(|i| i.op == VMed3I32), "the view's tuple is written between the two halves");
    }

    #[test]
    fn an_f32_select_is_not_a_min_max_by_default() {
        use MOp::*;
        // d = (x > y) ? x : y   (v_cndmask d, b = y, a = x)
        let mk = |cmp: MOp| {
            mf(
                vec![RClass::V1; 4],
                vec![],
                vec![MInst::new(cmp).srcreg(0).srcreg(1), MInst::new(VCndmask).def(2).srcreg(1).srcreg(0), MInst::new(VMovB32).def(3).srcreg(2)],
            )
        };
        let mut i = mk(VCmpGtI32);
        select_minmax(&mut i);
        assert!(i.blocks[0].insts.iter().any(|x| x.op == VMaxI32), "control: integers fold");
        let mut f = mk(VCmpGtF32);
        select_minmax(&mut f);
        assert!(!f.blocks[0].insts.iter().any(|x| x.op == VMaxF32), "a NaN y: the select returns y, v_max_f32 returns x");
        let mut g = mk(VCmpGtF32);
        with_opts(&["fminmax"], || select_minmax(&mut g));
        assert!(g.blocks[0].insts.iter().any(|x| x.op == VMaxF32), "fminmax (fast-math) folds");
    }

    #[test]
    fn lds_hi_hoists_into_entry_under_gemm_profile_and_reuses_across_loop() {
        crate::target::with_target(crate::target::by_name("gfx1250").unwrap(), || {
            let mut b = amdgpu_dsl::FnBuilder::new("t_lds_hi_gemm", 128);
            b.lds(163_840);
            b.compile_profile(amdgpu_dsl::CompileProfile::Gemm);
            b.arg("out", amdgpu_dsl::DType::Ptr, 0, 8);
            let p_out = b.let_(amdgpu_dsl::Op::KernargPtr { offset: 0 });
            let tid = b.let_(amdgpu_dsl::Op::WorkitemId);
            let off = b.let_(amdgpu_dsl::Op::ShlI32(amdgpu_dsl::Opnd::Val(tid), amdgpu_dsl::Opnd::I32(4)));
            let ksb = b.add_i32(off, amdgpu_dsl::Opnd::I32(131_072));
            let lv = b.begin_loop(&[(amdgpu_dsl::DType::I32, amdgpu_dsl::Opnd::I32(0)), (amdgpu_dsl::DType::I32, amdgpu_dsl::Opnd::I32(0))]);
            let (it, acc) = (lv[0], lv[1]);
            let a0 = b.add_i32(ksb, amdgpu_dsl::Opnd::I32(256));
            let a1 = b.add_i32(ksb, amdgpu_dsl::Opnd::I32(512));
            let v0 = b.load_lds(a0, amdgpu_dsl::MemTy::B32);
            let v1 = b.load_lds(a1, amdgpu_dsl::MemTy::B32);
            let s0 = b.add_i32(amdgpu_dsl::Opnd::Var(acc), amdgpu_dsl::Opnd::Val(v0));
            let s1 = b.add_i32(s0, amdgpu_dsl::Opnd::Val(v1));
            b.set_var(acc, amdgpu_dsl::Opnd::Val(s1));
            let it1 = b.add_i32(amdgpu_dsl::Opnd::Var(it), amdgpu_dsl::Opnd::I32(1));
            b.set_var(it, amdgpu_dsl::Opnd::Val(it1));
            let done = b.cmp(amdgpu_dsl::CmpPred::Ge, amdgpu_dsl::CmpTy::I32, it1, amdgpu_dsl::Opnd::I32(4));
            b.break_if(done);
            b.end_loop();
            let res = b.add_i32(amdgpu_dsl::Opnd::Var(acc), amdgpu_dsl::Opnd::I32(0));
            b.store_global(p_out, 0, res, amdgpu_dsl::MemTy::B32, false);
            let f = b.finish();
            let opts = f.compile_profile.unwrap().policy().lower;
            assert!(!opts.contains(&"addrfold"), "Gemm profile does not enable addrfold");
            let m = with_opts(opts, || lower(&f)).expect("lower succeeds");
            let entry_hi = m.blocks[0]
                .insts
                .iter()
                .filter(|i| i.op == MOp::VAddU32 && i.srcs.contains(&Src::Imm(131_072)))
                .count();
            assert_eq!(entry_hi, 1, "expected exactly 1 hoisted +131072 base add in blocks[0]");
            let loop_hi: usize = m.blocks[1..]
                .iter()
                .map(|blk| blk.insts.iter().filter(|i| i.op == MOp::VAddU32 && i.srcs.contains(&Src::Imm(131_072))).count())
                .sum();
            assert_eq!(loop_hi, 0, "expected 0 >=64 KiB base adds remaining inside loop blocks");
        });
    }

    #[test]
    fn lds_hi_cache_respects_exec_changes_in_entry_and_loop_blocks() {
        crate::target::with_target(crate::target::by_name("gfx1250").unwrap(), || {
            let mut b = amdgpu_dsl::FnBuilder::new("t_lds_hi_exec", 128);
            b.lds(163_840);
            b.compile_profile(amdgpu_dsl::CompileProfile::Gemm);
            b.arg("out", amdgpu_dsl::DType::Ptr, 0, 8);
            b.arg("sbase", amdgpu_dsl::DType::I32, 8, 4);
            b.arg("sbase2", amdgpu_dsl::DType::I32, 12, 4);
            let p_out = b.let_(amdgpu_dsl::Op::KernargPtr { offset: 0 });
            let s_base = b.let_(amdgpu_dsl::Op::KernargI32 { offset: 8 });
            let s_base2 = b.let_(amdgpu_dsl::Op::KernargI32 { offset: 12 });
            let tid = b.let_(amdgpu_dsl::Op::WorkitemId);
            let off = b.let_(amdgpu_dsl::Op::ShlI32(amdgpu_dsl::Opnd::Val(tid), amdgpu_dsl::Opnd::I32(2)));
            // Case A (`blocks[0]`, vector base): first >=64 KiB access under `exec_set(1)`, second after `exec_restore` -> hoisted add MUST precede `SExecSet`!
            b.exec_save(40);
            b.exec_set(1);
            let a_in = b.add_i32(off, amdgpu_dsl::Opnd::I32(98_304));
            b.store_lds(a_in, tid, amdgpu_dsl::MemTy::B32, false);
            // Case A2 (`blocks[0]`, scalar kernarg base): `VMovFromS` emitted under `exec_set(1)` MUST NOT be reused after `exec_restore`!
            let sa_in = b.add_i32(s_base, amdgpu_dsl::Opnd::I32(98_304));
            b.store_lds(sa_in, tid, amdgpu_dsl::MemTy::B32, false);
            b.exec_restore(40);
            b.barrier();
            let a_out = b.add_i32(off, amdgpu_dsl::Opnd::I32(98_308));
            let v_entry = b.load_lds(a_out, amdgpu_dsl::MemTy::B32);
            let sa_out = b.add_i32(s_base, amdgpu_dsl::Opnd::I32(98_308));
            let sv_entry = b.load_lds(sa_out, amdgpu_dsl::MemTy::B32);
            let init_acc = b.add_i32(v_entry, amdgpu_dsl::Opnd::Val(sv_entry));

            // Case B (non-entry loop block): base defined inside loop block, used under `exec_set(1)` and again after `exec_restore` -> MUST NOT share a lane-0-only VReg!
            let lv = b.begin_loop(&[(amdgpu_dsl::DType::I32, amdgpu_dsl::Opnd::I32(0)), (amdgpu_dsl::DType::I32, amdgpu_dsl::Opnd::Val(init_acc))]);
            let (it, acc) = (lv[0], lv[1]);
            let dyn_base = b.add_i32(off, amdgpu_dsl::Opnd::Var(it));
            b.exec_save(42);
            b.exec_set(1);
            let b_in = b.add_i32(dyn_base, amdgpu_dsl::Opnd::I32(131_072));
            let x0 = b.load_lds(b_in, amdgpu_dsl::MemTy::B32);
            b.exec_restore(42);
            let b_after = b.add_i32(dyn_base, amdgpu_dsl::Opnd::I32(131_076));
            let x1 = b.load_lds(b_after, amdgpu_dsl::MemTy::B32);
            let sum = b.add_i32(amdgpu_dsl::Opnd::Var(acc), amdgpu_dsl::Opnd::Val(x0));
            let sum2 = b.add_i32(sum, amdgpu_dsl::Opnd::Val(x1));
            b.set_var(acc, amdgpu_dsl::Opnd::Val(sum2));
            let it1 = b.add_i32(amdgpu_dsl::Opnd::Var(it), amdgpu_dsl::Opnd::I32(4));
            b.set_var(it, amdgpu_dsl::Opnd::Val(it1));
            let done = b.cmp(amdgpu_dsl::CmpPred::Ge, amdgpu_dsl::CmpTy::I32, it1, amdgpu_dsl::Opnd::I32(8));
            b.break_if(done);
            b.end_loop();

            // Case C (branch join after `exec_all()` in both arms): `s_base2` materialized under `exec_set(1)` before `begin_if`,
            // then `exec_all()` runs in both arms -> `end_if` MUST NOT restore the pre-`if` lane-0 `VMovFromS` from `scope_snaps`!
            b.exec_save(44);
            b.exec_set(1);
            let jc_pre = b.add_i32(s_base2, amdgpu_dsl::Opnd::I32(98_304));
            let j0 = b.load_lds(jc_pre, amdgpu_dsl::MemTy::B32);
            let cond_if = b.cmp(amdgpu_dsl::CmpPred::Gt, amdgpu_dsl::CmpTy::I32, s_base2, amdgpu_dsl::Opnd::I32(0));
            b.begin_if(cond_if);
            b.exec_all();
            b.else_();
            b.exec_all();
            b.end_if();
            let jc_post = b.add_i32(s_base2, amdgpu_dsl::Opnd::I32(98_308));
            let j1 = b.load_lds(jc_post, amdgpu_dsl::MemTy::B32);
            let acc_fin = b.add_i32(amdgpu_dsl::Opnd::Var(acc), amdgpu_dsl::Opnd::Val(j0));
            let res = b.add_i32(acc_fin, amdgpu_dsl::Opnd::Val(j1));
            b.store_global(p_out, 0, res, amdgpu_dsl::MemTy::B32, false);

            let f = b.finish();
            let opts = f.compile_profile.unwrap().policy().lower;
            let m = with_opts(opts, || lower(&f)).expect("lower succeeds");
            let b0 = &m.blocks[0].insts;
            let pos_hi = b0.iter().position(|i| i.op == MOp::VAddU32 && i.srcs.contains(&Src::Imm(98_304))).expect("hoisted +98304 in blocks[0]");
            let pos_exec = b0.iter().position(|i| i.op == MOp::SExecSet).expect("SExecSet in blocks[0]");
            let pos_rest = b0.iter().position(|i| i.op == MOp::SRestoreExec).expect("SRestoreExec in blocks[0]");
            assert!(pos_hi < pos_exec, "hoisted +98304 at {pos_hi} must execute before SExecSet at {pos_exec}");
            let vmov_narrow: std::collections::HashSet<VReg> = b0[pos_exec..pos_rest]
                .iter()
                .filter(|i| i.op == MOp::VMovFromS)
                .filter_map(|i| i.dst)
                .collect();
            assert!(!vmov_narrow.is_empty(), "expected scalar base VMovFromS inside narrowed EXEC region");
            for i in &b0[pos_rest + 1..] {
                for s in &i.srcs {
                    if let Src::Reg(r) = s {
                        assert!(!vmov_narrow.contains(r), "post-SRestoreExec instruction {i:?} must not reuse lane-0 VMovFromS r{r}");
                    }
                }
            }

            let loop_blk = m.blocks[1..].iter().find(|blk| blk.insts.iter().any(|i| i.op == MOp::SRestoreExec)).expect("loop block with SRestoreExec");
            let hi_adds = loop_blk.insts.iter().filter(|i| i.op == MOp::VAddU32 && i.srcs.contains(&Src::Imm(131_072))).count();
            assert_eq!(hi_adds, 2, "per-block cache must recompute +131072 after SRestoreExec instead of reusing lane-0 VReg");

            let pre_if_blk = m.blocks[1..].iter().find(|blk| blk.insts.iter().any(|i| i.op == MOp::SSaveExec && i.imm == 44)).expect("pre-if narrowed block");
            let narrow_sbase2: std::collections::HashSet<VReg> = pre_if_blk.insts.iter().filter(|i| i.op == MOp::VMovFromS).filter_map(|i| i.dst).collect();
            assert!(!narrow_sbase2.is_empty(), "expected s_base2 VMovFromS in pre-if narrowed block");
            let join_blk = m.blocks.last().expect("post-join exit block");
            assert!(join_blk.insts.iter().any(|i| i.op == MOp::VMovFromS), "post-join block must rematerialize s_base2 via a fresh VMovFromS");
            for i in &join_blk.insts {
                if i.op == MOp::VAddU32 && i.srcs.contains(&Src::Imm(98_304)) {
                    for s in &i.srcs {
                        if let Src::Reg(r) = s {
                            assert!(!narrow_sbase2.contains(r), "post-join +98304 add must not reuse pre-if lane-0 VMovFromS r{r}");
                        }
                    }
                }
            }
        });
    }
}

/// `MInst::imm` flag of a tensor operation whose instruction words are given verbatim (the `Imm` sources after the groups).
pub const RAW_TDM: i64 = 1 << 8;

/// The tensor operations exist on gfx1250 only.
fn tdm_target() -> Result<(), String> {
    if crate::target::cur().name == "gfx1250" {
        Ok(())
    } else {
        Err(format!("tensor (TDM) operations need --target gfx1250 (compiling for {})", crate::target::cur().name))
    }
}

/// Released waits (crate::exact::release::WAITS): is the author's wait at statement `i` a memory-protocol wait? A tensor-counter wait, or a
/// wait followed (through other waits / MSB / nop / words / layout statements only) by a barrier or a tensor operation. Unknown positions
/// count as protocol waits (kept).
fn protocol_wait(f: &Function, i: usize) -> bool {
    let st = f.stmts();
    match st.get(i) {
        Some(Stmt::WaitCounter { counter, .. }) if format!("{counter:?}") == "Tensor" => return true,
        Some(Stmt::WaitCounter { .. } | Stmt::WaitAlu { .. }) => {}
        _ => return true,
    }
    for s in &st[i + 1..] {
        match s {
            Stmt::WaitCounter { .. } | Stmt::WaitAlu { .. } | Stmt::SetVgprMsb { .. } | Stmt::SNop { .. } | Stmt::AuthorWords { .. } | Stmt::LayoutKey { .. } => continue,
            Stmt::BarrierSignal { .. } | Stmt::BarrierWait { .. } | Stmt::Barrier | Stmt::ClusterBarrier | Stmt::TensorLoadToLds { .. } | Stmt::TensorStoreFromLds { .. } => return true,
            _ => return false,
        }
    }
    false
}
