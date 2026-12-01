-- SPDX-License-Identifier: Apache-2.0
import Core.Data

/-!
# Post-RA AMDGPU (`gfx1250`) assembly execution and in-flight lifetime semantics

Models the compiled assembly control-flow graph (`AsmProg`), hardware dependency/counter state
(`TENSORcnt`, `ASYNCcnt`, `KMcnt` pending SGPRs, `SCC` compare validity, `SCHED_MODE` Mode-2
`VA_VDST` and `VM_VSRC` physical VGPR lifetimes across `s_set_vgpr_msb` windows, clause/sleep/VOPD/
DPP/barrier/setreg hazards), and path safety (`AsmPathSafe`) across arbitrary loop trip counts.
-/

namespace AMDGPU

/-! ## PROG-ASM-IR — decoded assembly instructions and basic-block CFG
Statement: Compiled `gfx1250` assembly decodes into basic blocks of `AsmInst` operations with
  explicit fallthrough and branch edges.

Defs: VaItem, VmItem, AsmState, AsmInst, AsmBlock, AsmLaunchCfg, AsmProg

Source:
- docs/gfx1250-hang-rules.md (G5 rules)
- crates/amdgpu-codegen/src/gpu_verify_1250.rs

Direction: stricter
-/

/-- In-flight VALU / XDL operation tracked under `SCHED_MODE = 2` (`VA_VDST`). -/
structure VaItem where
  valClass : Nat
  same : Nat
  dst : List VgprSpan
  src : List VgprSpan
  deriving DecidableEq, Repr

/-- In-flight VMEM / LDS source-read operation tracked under `SCHED_MODE = 2` (`VM_VSRC`). -/
structure VmItem where
  memClass : Nat
  same : Nat
  ctr : Nat
  cy : Nat
  src : List VgprSpan
  deriving DecidableEq, Repr

/-- Abstract/concrete wave hazard & counter state along an assembly execution path. -/
structure AsmState where
  tdmOut : Nat := 0
  asyncOut : Nat := 0
  pendingSmem : List Nat := []
  sccFromCmp : Bool := false
  justSetMode : Bool := false
  justCmpx : Bool := false
  justIdle : Bool := false
  clauseRem : Nat := 0
  clauseCat : Nat := 0
  mode : Option Nat := some 0
  msb0 : Option Nat := some 0
  msb1 : Option Nat := some 0
  msb2 : Option Nat := some 0
  msb3 : Option Nat := some 0
  vaItems : List VaItem := []
  vmItems : List VmItem := []
  deriving DecidableEq, Repr

namespace AsmState

/-- Initial hardware wave state at kernel entry (`pc = 0`). -/
def init : AsmState := {}

/-- Lookup MSB window `0..3`. -/
def msb (st : AsmState) (s : Fin 4) : Option Nat :=
  match s.val with
  | 0 => st.msb0
  | 1 => st.msb1
  | 2 => st.msb2
  | _ => st.msb3

/-- True when `vaItems` contains items of more than one execution pipe class (XDL vs TRANS vs normal),
in which case `VA_VDST` decrements out of order and only `va_vdst == 0` retires VALU items. -/
def vaMixed (st : AsmState) : Bool :=
  match st.vaItems with
  | [] => false
  | x :: rest => rest.any (fun y => y.valClass != x.valClass)

end AsmState

/-- Launch-level facts declared in kernel descriptor metadata (`cluster_dims`, `named_barrier_count`). -/
structure AsmLaunchCfg where
  clusterWgs : Nat := 1
  namedBarriers : Nat := 0
  deriving DecidableEq, Repr

/-- Decoded `gfx1250` instruction forms relevant to G5 hang-safety and Mode-2 register lifetimes. -/
inductive AsmInst where
  | nop
  | setSchedMode (mode : Option Nat)
  | setSchedXdlNoStall
  | setVgprMsb (m0 m1 m2 m3 : Option Nat)
  | setWaveMode
  | getRegReqIdle
  | waitIdle
  | sLoad (dstSgprs : List Nat) (srcSgprs : List Nat)
  | waitKm (n : Nat)
  | waitCtr (ctr : Nat) (n : Nat)
  | waitAlu (vd : Nat) (vm : Nat)
  | tensorOp (isStore : Bool) (sgprsRead : List Nat)
  | asyncLdsOp (rdRoles : List RoleRange) (sgprsRead : List Nat)
  | barrierSignal (barId : Int) (isFirst : Bool)
  | barrierWait (barId : Int) (immOk : Bool)
  | clause (len : Nat) (memCat : Nat)
  | sleep (forever : Bool)
  | sccProducer (isCompare : Bool) (rdSgprs : List Nat) (wrSgprs : List Nat)
  | cbranchScc
  | branchOther (rdSgprs : List Nat)
  | valuOp (valClass : Nat) (valW : Nat) (isCmpx : Bool) (isPermLane : Bool)
      (vopdOk : Bool) (dppOk : Bool) (reuseOk : Bool)
      (rdRoles : List RoleRange) (wrRoles : List RoleRange) (rdSgprs : List Nat)
  | memOp (memCtr : Nat) (memClass : Nat) (clauseCat : Nat)
      (rdRoles : List RoleRange) (wrRoles : List RoleRange) (rdSgprs : List Nat)
  | forbiddenOp (ruleId : String)
  | endpgm
  deriving DecidableEq, Repr

/-- Basic block in the decoded assembly CFG. -/
structure AsmBlock where
  id : Nat
  insts : List AsmInst
  succs : List Nat
  deriving DecidableEq, Repr

/-- Complete decoded assembly CFG of a kernel. -/
structure AsmProg where
  name : String
  blocks : List AsmBlock
  deriving DecidableEq, Repr

/-! ## ERR-ASM-STEP — single-instruction transition and G5 / Mode-2 safety check
Statement: `stepInst cfg st inst` returns `some st'` iff executing `inst` in state `st` under `cfg`
  violates none of the G5 hang rules or Mode-2 in-flight VGPR/SGPR lifetime invariants.

Defs: sgprDisjoint, barrierIdLegal, stepClause, mode2Safe, stepInst, runInsts

Source:
- docs/gfx1250-hang-rules.md (GV-1250-*)
- crates/amdgpu-codegen/src/gpu_verify_1250.rs (mode2::check_needs, enforce_asm)

Direction: stricter
-/

/-- True when `xs` and `pending` share no SGPR index (`GV-1250-SMEM-PENDING`). -/
def sgprDisjoint (xs pending : List Nat) : Bool :=
  xs.all (fun r => !pending.contains r)

/-- Legal barrier id under `cfg` (`-1` workgroup, `-3` cluster iff `clusterWgs ≥ 2`, `1..namedBarriers` named;
never trap-reserved `-2` or `0` or out of range: `GV-1250-BAR-ID`, `GV-1250-TRAP-BAR`). -/
def barrierIdLegal (cfg : AsmLaunchCfg) (barId : Int) (isFirst : Bool) : Bool :=
  if barId == -1 then true
  else if barId == -3 then decide (cfg.clusterWgs ≥ 2) && !isFirst
  else if decide (1 ≤ barId ∧ barId ≤ cfg.namedBarriers) then !isFirst
  else false

/-- Advance active `s_clause` counter on an instruction (`cat = 0` means non-clausable instruction). -/
def stepClause (rem cat : Nat) (instCat : Nat) : Option (Nat × Nat) :=
  if rem == 0 then some (0, 0)
  else if instCat != 0 && instCat == cat then
    let rem' := rem - 1
    some (rem', if rem' == 0 then 0 else cat)
  else none

/-- Mode-2 in-flight VGPR hazard check (`GV-1250-MODE2-WAIT`). -/
def mode2Safe (st : AsmState) (isValu : Bool) (reads writes : List VgprSpan) : Bool :=
  if st.mode == some 0 then true
  else
    let vaOk :=
      if isValu then true
      else st.vaItems.all (fun it =>
        !spansOverlap reads it.dst && !spansOverlap writes it.dst && !spansOverlap writes it.src)
    let vmOk := st.vmItems.all (fun it => !spansOverlap writes it.src)
    vaOk && vmOk

/-- Execute one instruction on `st`, returning `none` on any G5 or Mode-2 violation. -/
def stepInst (cfg : AsmLaunchCfg) (st : AsmState) (inst : AsmInst) : Option AsmState :=
  let base := { st with justSetMode := false, justCmpx := false, justIdle := false }
  match inst with
  | .nop =>
    let rem' := if st.clauseRem == 0 then 0 else st.clauseRem - 1
    let cat' := if rem' == 0 then 0 else st.clauseCat
    some { base with clauseRem := rem', clauseCat := cat' }
  | .setSchedMode m =>
    if st.clauseRem != 0 then none
    else match m with
      | some 0 => some { base with mode := some 0 }
      | some 2 => some { base with mode := some 2 }
      | _ => none
  | .setSchedXdlNoStall =>
    if st.clauseRem == 0 then some base else none
  | .setVgprMsb m0 m1 m2 m3 =>
    if st.clauseRem != 0 || st.justSetMode then none
    else if msbValid m0 && msbValid m1 && msbValid m2 && msbValid m3 then
      some { base with msb0 := m0, msb1 := m1, msb2 := m2, msb3 := m3 }
    else none
  | .setWaveMode =>
    if st.clauseRem == 0 then some { base with justSetMode := true } else none
  | .getRegReqIdle =>
    if st.clauseRem == 0 && st.justIdle then some base else none
  | .waitIdle =>
    if st.clauseRem == 0 then
      some { base with
        tdmOut := 0, asyncOut := 0, pendingSmem := [], justIdle := true,
        vaItems := [], vmItems := [] }
    else none
  | .sLoad dsts srcs =>
    match stepClause st.clauseRem st.clauseCat 1 with
    | none => none
    | some (cr, cc) =>
      if sgprDisjoint srcs st.pendingSmem && sgprDisjoint dsts st.pendingSmem then
        some { base with clauseRem := cr, clauseCat := cc, pendingSmem := dsts ++ st.pendingSmem }
      else none
  | .waitKm n =>
    if st.clauseRem != 0 || decide (n > 31) then none
    else some { base with pendingSmem := if n == 0 then [] else st.pendingSmem }
  | .waitCtr ctr n =>
    if st.clauseRem != 0 || decide (n > 63) then none
    else
      let tdm' := if ctr == 4 then min st.tdmOut n else st.tdmOut
      let asy' := if ctr == 3 then min st.asyncOut n else st.asyncOut
      let vm' :=
        if decide (ctr ≤ 3) then
          st.vmItems.filter (fun it => !(it.ctr == ctr && (n == 0 || decide (it.cy ≥ n))))
        else st.vmItems
      some { base with tdmOut := tdm', asyncOut := asy', vmItems := vm' }
  | .waitAlu vd vm =>
    if st.clauseRem != 0 then none
    else
      let mixed := st.vaMixed
      let va' := st.vaItems.filter (fun it =>
        decide (vd ≥ 15) || !(vd == 0 || (!mixed && decide (it.same ≥ vd))))
      let vm' := st.vmItems.filter (fun it =>
        decide (vm ≥ 7) || !(vm == 0 || decide (it.same ≥ vm)))
      some { base with vaItems := va', vmItems := vm', justIdle := (vd == 0 && vm == 0) }
  | .tensorOp _ sgprs =>
    if st.clauseRem != 0 || decide (st.tdmOut > 10) || !sgprDisjoint sgprs st.pendingSmem then none
    else some { base with tdmOut := st.tdmOut + 1 }
  | .asyncLdsOp rdRoles sgprs =>
    match stepClause st.clauseRem st.clauseCat 2 with
    | none => none
    | some (cr, cc) =>
      let rds := resolveRoles st.msb rdRoles
      if !sgprDisjoint sgprs st.pendingSmem || !mode2Safe st false rds [] then none
      else
        let vm1 := st.vmItems.map (fun it =>
          { it with
            same := if it.memClass == 0 then min 64 (it.same + 1) else it.same,
            cy := if it.ctr == 3 then min 64 (it.cy + 1) else it.cy })
        let vm2 := if rdRoles.isEmpty then vm1 else { memClass := 0, same := 0, ctr := 3, cy := 0, src := rds } :: vm1
        some { base with clauseRem := cr, clauseCat := cc, asyncOut := st.asyncOut + 1, vmItems := vm2 }
  | .barrierSignal barId isFirst =>
    if st.clauseRem != 0 || !barrierIdLegal cfg barId isFirst then none
    else some { base with sccFromCmp := if isFirst then true else st.sccFromCmp }
  | .barrierWait barId immOk =>
    if st.clauseRem != 0 || !immOk || !barrierIdLegal cfg barId false then none
    else some base
  | .clause len memCat =>
    if st.clauseRem != 0 || decide (len == 0) || decide (memCat == 0) then none
    else some { base with clauseRem := len, clauseCat := memCat }
  | .sleep forever =>
    if st.clauseRem != 0 || forever then none
    else some base
  | .sccProducer isCmp rds wrs =>
    if st.clauseRem != 0 || !sgprDisjoint rds st.pendingSmem || !sgprDisjoint wrs st.pendingSmem then none
    else some { base with sccFromCmp := isCmp }
  | .cbranchScc =>
    if st.clauseRem != 0 || !st.sccFromCmp then none
    else some base
  | .branchOther rds =>
    if st.clauseRem != 0 || !sgprDisjoint rds st.pendingSmem then none
    else some base
  | .valuOp valClass valW isCmpx isPermLane vopdOk dppOk reuseOk rdRoles wrRoles rdSgprs =>
    if st.clauseRem != 0 || !vopdOk || !dppOk || !reuseOk then none
    else if isPermLane && st.justCmpx then none
    else if !sgprDisjoint rdSgprs st.pendingSmem then none
    else
      let rds := resolveRoles st.msb rdRoles
      let wrs := resolveRoles st.msb wrRoles
      if !mode2Safe st true rds wrs then none
      else
        let va1 := st.vaItems.map (fun it =>
          if it.valClass == valClass then { it with same := min 64 (it.same + valW) } else it)
        let va2 := if rdRoles.isEmpty && wrRoles.isEmpty then va1 else { valClass, same := 0, dst := wrs, src := rds } :: va1
        some { base with justCmpx := isCmpx, vaItems := va2 }
  | .memOp memCtr memClass clauseCat rdRoles wrRoles rdSgprs =>
    match stepClause st.clauseRem st.clauseCat clauseCat with
    | none => none
    | some (cr, cc) =>
      if !sgprDisjoint rdSgprs st.pendingSmem then none
      else
        let rds := resolveRoles st.msb rdRoles
        let wrs := resolveRoles st.msb wrRoles
        if !mode2Safe st false rds wrs then none
        else
          let vm1 := st.vmItems.map (fun it =>
            { it with
              same := if it.memClass == memClass then min 64 (it.same + 1) else it.same,
              cy := if it.ctr == memCtr then min 64 (it.cy + 1) else it.cy })
          let vm2 := if rdRoles.isEmpty then vm1 else { memClass, same := 0, ctr := memCtr, cy := 0, src := rds } :: vm1
          some { base with clauseRem := cr, clauseCat := cc, vmItems := vm2 }
  | .forbiddenOp _ => none
  | .endpgm =>
    if st.clauseRem == 0 && st.tdmOut == 0 && st.asyncOut == 0 then some base else none

/-- Step through a sequence of instructions in a basic block. -/
def runInsts (cfg : AsmLaunchCfg) (st : AsmState) : List AsmInst → Option AsmState
  | [] => some st
  | i :: rest =>
    match stepInst cfg st i with
    | none => none
    | some st' => runInsts cfg st' rest

/-- Valid CFG block path `[b0, b1, ..., bk]` starting from entry block `0`. -/
inductive ValidCfgPath (prog : AsmProg) : List Nat → Prop where
  | start (hne : prog.blocks ≠ []) : ValidCfgPath prog [0]
  | step {path : List Nat} {b next : Nat} {blk : AsmBlock}
      (hp : ValidCfgPath prog (path ++ [b]))
      (hblk : prog.blocks[b]? = some blk)
      (hsucc : next ∈ blk.succs) :
      ValidCfgPath prog (path ++ [b, next])

/-- Run an assembly state along a block path `bs`; returns `some exitSt` iff every block executes
without any G5 or Mode-2 violation. -/
def runCfgPath (prog : AsmProg) (cfg : AsmLaunchCfg) (st : AsmState) : List Nat → Option AsmState
  | [] => some st
  | b :: rest =>
    match prog.blocks[b]? with
    | none => none
    | some blk =>
      match runInsts cfg st blk.insts with
      | none => none
      | some st' => runCfgPath prog cfg st' rest

/-- `AsmPathSafe prog cfg` holds when `prog` is non-empty and EVERY reachable CFG path of ANY
length from entry block `0` in `AsmState.init` executes without triggering any G5 hang rule,
Mode-2 hazard, or undrained exit. -/
def AsmPathSafe (prog : AsmProg) (cfg : AsmLaunchCfg) : Prop :=
  prog.blocks ≠ [] ∧
  ∀ path, ValidCfgPath prog path → (runCfgPath prog cfg AsmState.init path).isSome = true

end AMDGPU
