-- SPDX-License-Identifier: Apache-2.0
import Core.Data
import Assumption.Ledger

/-!
# The four correctness obligations (`tx-verify` `Correct` model for AMDGPU kernels)

Models consistent executions, safety (`¬ Unsafe`), maximal-execution completion (`Progress`),
uniform event-count termination bounds (`Terminates`), functional postconditions (`Result`), and
non-vacuous realizability (`completed_execution` / `realizable_result`).
-/

namespace AMDGPU

/-! ## CORRECT — safety, progress, termination, and functional result
Statement: A kernel `K` under explicit assumptions `A` is `Correct` on launch `L` and initial memory
  `mem0` for postcondition `Post` when:
  1. `safe`: no consistent execution is `Unsafe` (in particular, no data race, out-of-bounds access,
     barrier divergence, Mode-2 hazard, or undrained async/TDM operation);
  2. `progress`: every maximal consistent execution is `Complete` (all launched threads exited and
     all async/TDM work drained);
  3. `terminates`: one finite bound `B` covers the counted event size of every consistent execution;
  4. `result`: after any complete consistent execution yielding final memory `mf`, `Post mf` holds;
  5. `realizable`: at least one complete consistent execution and final memory exist when `L` is valid.

Defs: EvKind, ThreadEvent, Execution, KernelModel, Correct, FairRun

Source:
- mlc-ai/tx-verify Core/Assembly/Correctness.lean (Apache-2.0 methodology)
- docs/gpu-semantics-verifier.md & docs/gfx1250-hang-rules.md

Direction: equal
-/

/-- Event kinds recorded in a thread's execution trace. -/
inductive EvKind where
  | memRead (loc : MemLoc) (val : BitVec 32)
  | memWrite (loc : MemLoc) (val : BitVec 32)
  | tdmLoad (srcGlobal : Nat) (dstLds : Nat) (bytes : Nat)
  | tdmStore (srcLds : Nat) (dstGlobal : Nat) (bytes : Nat)
  | tdmWait (bound : Nat)
  | barrier (barId : Int)
  | exit
  | ub (reason : String)
  deriving DecidableEq, Repr

/-- One thread event at program counter `pc`. -/
structure ThreadEvent where
  pc : Nat
  kind : EvKind
  deriving DecidableEq, Repr

/-- An execution assigns a finite trace of events to each global thread index `g`, plus async completion flags. -/
structure Execution where
  tr : Nat → List ThreadEvent
  /-- Count of total counted events across `L.threads`. -/
  size : Launch → Nat
  /-- Async / TDM operations still outstanding. -/
  undrainedAsync : Nat := 0

/-- Abstract behavioral model of a compiled kernel over `Launch`, `Assumption`s, and `Mem0`. -/
structure KernelModel where
  name : String
  /-- Launch validity (e.g. block size, cluster divisibility). -/
  validLaunch : Launch → Prop
  /-- Consistent executions permitted by the hardware & assumption rules. -/
  consistent : Launch → List Assumption → Mem0 → Execution → Prop
  /-- Unsafe execution predicate (data race, OOB, barrier mismatch, Mode-2/G5 violation). -/
  unsafe_ : Launch → Execution → Prop
  /-- Prefix order on executions (`X` extends to `Y`). -/
  le : Execution → Execution → Prop
  /-- Complete execution: all launched threads exited and `undrainedAsync = 0`. -/
  complete : Launch → Execution → Prop
  /-- Relation connecting initial memory `mem0` and complete execution `X` to final memory `mf`. -/
  isFinal : Launch → Mem0 → Execution → FinalMem → Prop

/-- `X` is maximal when it is consistent and no consistent extension strictly increases counted events. -/
def Maximal (K : KernelModel) (L : Launch) (A : List Assumption) (mem0 : Mem0) (X : Execution) : Prop :=
  K.consistent L A mem0 X ∧
    ∀ Y, K.consistent L A mem0 Y → K.le X Y → Y.size L ≤ X.size L

/-- The four `tx-verify` correctness obligations plus non-vacuous realizability witness. -/
structure Correct (K : KernelModel) (A : List Assumption) (L : Launch) (mem0 : Mem0)
    (Post : FinalMem → Prop) : Prop where
  safe : ∀ X, K.consistent L A mem0 X → ¬ K.unsafe_ L X
  progress : ∀ X, Maximal K L A mem0 X → K.complete L X
  terminates : ∃ B, ∀ X, K.consistent L A mem0 X → X.size L ≤ B
  result : ∀ X mf, K.consistent L A mem0 X → K.complete L X → K.isFinal L mem0 X mf → Post mf
  complete_exists : K.validLaunch L → ∃ X, K.consistent L A mem0 X ∧ K.complete L X
  final_exists : ∀ X, K.consistent L A mem0 X → K.complete L X → ∃ mf, K.isFinal L mem0 X mf

namespace Correct

/-- Non-vacuity corollary (`realizable_result` in `tx-verify`): a completed execution and a final
memory satisfying `Post` both exist. -/
theorem realizable_result {K : KernelModel} {A : List Assumption} {L : Launch} {mem0 : Mem0}
    {Post : FinalMem → Prop} (hc : Correct K A L mem0 Post) (hv : K.validLaunch L) :
    ∃ X mf, K.consistent L A mem0 X ∧ K.complete L X ∧ K.isFinal L mem0 X mf ∧ Post mf := by
  rcases hc.complete_exists hv with ⟨X, hcons, hcomp⟩
  rcases hc.final_exists X hcons hcomp with ⟨mf, hfin⟩
  exact ⟨X, mf, hcons, hcomp, hfin, hc.result X mf hcons hcomp hfin⟩

end Correct

/-- A fair run is an infinite sequence of consistent extensions that advances whenever a counted extension exists. -/
structure FairRun (K : KernelModel) (L : Launch) (A : List Assumption) (mem0 : Mem0)
    (run : Nat → Execution) : Prop where
  cons : ∀ n, K.consistent L A mem0 (run n)
  mono : ∀ n, K.le (run n) (run (n + 1))
  size_mono : ∀ m n, m ≤ n → (run m).size L ≤ (run n).size L
  fair : ∀ n, (∃ Y, K.consistent L A mem0 Y ∧ K.le (run n) Y ∧ (run n).size L < Y.size L) →
    ∃ m, n < m ∧ (run n).size L < (run m).size L

/-- Every fair run of a `Correct` kernel reaches a `Complete` execution (`Correct.exits`). -/
theorem Correct.exits {K : KernelModel} {A : List Assumption} {L : Launch} {mem0 : Mem0}
    {Post : FinalMem → Prop} (hc : Correct K A L mem0 Post)
    {run : Nat → Execution} (hfair : FairRun K L A mem0 run) :
    ∃ n, K.complete L (run n) := by
  rcases hc.terminates with ⟨B, hB⟩
  -- Pick the reachable step maximizing `(run n).size L ≤ B` via strong descent on `B - (run n).size L`.
  suffices ∀ rem n, B - (run n).size L ≤ rem → ∃ k, K.complete L (run k) by
    exact this B 0 (Nat.sub_le B _)
  intro rem
  induction rem with
  | zero =>
    intro n hrem
    refine ⟨n, hc.progress (run n) ⟨hfair.cons n, ?_⟩⟩
    intro Y hY hle
    have hYB := hB Y hY
    omega
  | succ r ih =>
    intro n hrem
    by_cases hex : ∃ Y, K.consistent L A mem0 Y ∧ K.le (run n) Y ∧ (run n).size L < Y.size L
    · rcases hfair.fair n hex with ⟨m, _, hlt⟩
      have hmB := hB (run m) (hfair.cons m)
      exact ih m (by omega)
    · refine ⟨n, hc.progress (run n) ⟨hfair.cons n, ?_⟩⟩
      intro Y hY hle
      by_cases hgt : (run n).size L < Y.size L
      · exact False.elim (hex ⟨Y, hY, hle, hgt⟩)
      · omega

end AMDGPU
