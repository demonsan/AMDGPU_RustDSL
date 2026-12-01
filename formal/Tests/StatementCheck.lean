-- SPDX-License-Identifier: Apache-2.0
-- Adapted from mlc-ai/tx-verify (Tests/Kernel/Statements.lean).
import Lean

/-!
# Theorem statement and axiom gate (`#check_theorem`)

Fails Lean compilation unless:
1. The theorem's transitive proof uses ONLY Lean's three standard axioms
   (`propext`, `Classical.choice`, `Quot.sound`) — rejecting any `sorryAx` or user `axiom`.
2. Every constant mentioned in the theorem's statement (its type) is either:
   - imported from a reviewed module (`Core.*`, `Assumption.*`, `Kernels.<K>.Spec`, `Init`, `Std`, `Lean`), or
   - defined in the current file strictly inside the reviewed namespace `kernelModPrefix.*`
     (so proof-internal helpers in `Kernels.<K>.Proof` or outside `kernelModPrefix` are rejected
     even in single-file generated bundles!).
-/

namespace AMDGPU.StatementCheck

open Lean Elab Command

def standardAxioms : List Name := [``propext, ``Classical.choice, ``Quot.sound]

def reviewedModule (kernelModPrefix : String) (m : Name) : Bool :=
  let s := m.toString
  s.startsWith "Core." ||
  s.startsWith "Assumption." ||
  s == "Init" || s.startsWith "Init." ||
  s == "Std" || s.startsWith "Std." ||
  s == "Lean" || s.startsWith "Lean." ||
  s == kernelModPrefix ||
  s.startsWith (kernelModPrefix ++ ".")

def reviewedLocalConst (kernelModPrefix : String) (c : Name) : Bool :=
  let cs := c.toString
  !kernelModPrefix.isEmpty &&
    (cs == kernelModPrefix || cs.startsWith (kernelModPrefix ++ "."))

elab "#check_theorem " kernelMod:str thm:ident : command => do
  let env ← getEnv
  let kpref := kernelMod.getString
  let n ← liftCoreM <| realizeGlobalConstNoOverloadWithInfo thm
  let some ci := env.find? n | throwError "no theorem {n}"
  let mut errs : Array String := #[]
  for a in ← collectAxioms n do
    unless a ∈ standardAxioms do
      errs := errs.push s!"{n} uses disallowed axiom `{a}`"
  for c in ci.type.getUsedConstants do
    match env.getModuleIdxFor? c with
    | some idx =>
      if h : idx.toNat < env.header.moduleNames.size then
        let m := env.header.moduleNames[idx.toNat]
        unless reviewedModule kpref m do
          errs := errs.push s!"{n} statement mentions `{c}`, defined in unreviewed module `{m}`"
    | none =>
      unless reviewedLocalConst kpref c do
        errs := errs.push s!"{n} statement mentions local declaration `{c}` outside reviewed namespace `{kpref}`"
  unless errs.isEmpty do
    throwError String.intercalate "\n" errs.toList

/-- Assign `Eq.refl Bool.true` directly without running `Meta.whnf` or `Meta.isDefEq`, delegating
reduction once to Lean's C++ kernel typechecker (`addDecl`). -/
elab "kernel_eq_true" : tactic => Lean.Elab.Tactic.withMainContext do
  let g ← Lean.Elab.Tactic.getMainGoal
  g.assign (mkApp2 (mkConst ``Eq.refl [1]) (mkConst ``Bool) (mkConst ``Bool.true))
  Lean.Elab.Tactic.replaceMainGoal []

/-- Discharge conjunctions of Presburger arithmetic obligations AND nonlinear non-negativity
(`0 ≤ a * b`, `0 ≤ a / b`) on symbolic host-contract tensor extents. -/
macro "ext_arith" : tactic =>
  `(tactic| repeat first
    | apply And.intro
    | omega
    | apply Int.add_nonneg
    | apply Int.mul_nonneg
    | apply Int.ediv_nonneg)

end AMDGPU.StatementCheck
