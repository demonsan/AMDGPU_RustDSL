-- SPDX-License-Identifier: Apache-2.0
-- Adapted from mlc-ai/tx-verify (Tests/Kernel/Statements.lean).
import Kernels.ProbeG1250Add.Theorem
import Kernels.ProbeG1250Tdm.Theorem
import Tests.StatementCheck

/-!
# End-to-end kernel theorem & axiom audit (`Statements.lean`)

Checks that every representative end-to-end kernel theorem:
1. Depends ONLY on Lean 4's three standard axioms (`propext`, `Classical.choice`, `Quot.sound`)
   — zero `sorryAx`, zero user `axiom`.
2. Mentions ONLY reviewed `Core.*`, `Assumption.*`, `Init`/`Std`/`Lean`, and `Kernels.<K>.Spec`
   definitions in its statement (never `Kernels.<K>.Theorem`, `Lemmas.*`, `Tactics.*`, or local
   unreviewed definitions).
-/

open AMDGPU.StatementCheck

-- 1. `probe_g1250_add` (wave32 vector addition: 33-inst `AddInst` execution, IEEE-754 `ieeeAddF32`, `projectToAsm = asmProg`, `Correct`)
#check_theorem "Kernels.ProbeG1250Add.Spec" AMDGPU.ProbeG1250Add.ledger_audited
#check_theorem "Kernels.ProbeG1250Add.Spec" AMDGPU.ProbeG1250Add.exec_projects_to_asmProg
#check_theorem "Kernels.ProbeG1250Add.Spec" AMDGPU.ProbeG1250Add.asm_lifetime_safe
#check_theorem "Kernels.ProbeG1250Add.Spec" AMDGPU.ProbeG1250Add.correct
#check_theorem "Kernels.ProbeG1250Add.Spec" AMDGPU.ProbeG1250Add.realizable_result
#check_theorem "Kernels.ProbeG1250Add.Spec" AMDGPU.ProbeG1250Add.exits

-- 2. `probe_g1250_tdm` & `probe_g1250_tdm_ring` (32-inst `TdmInst` execution + barrier + `projectToAsm = asmProg` + 2-slot TDM ring `ProtoSafe`)
#check_theorem "Kernels.ProbeG1250Tdm.Spec" AMDGPU.ProbeG1250Tdm.ledger_audited
#check_theorem "Kernels.ProbeG1250Tdm.Spec" AMDGPU.ProbeG1250Tdm.exec_projects_to_asmProg
#check_theorem "Kernels.ProbeG1250Tdm.Spec" AMDGPU.ProbeG1250Tdm.asm_lifetime_safe
#check_theorem "Kernels.ProbeG1250Tdm.Spec" AMDGPU.ProbeG1250Tdm.tdmRing_shared_lifetime_safe
#check_theorem "Kernels.ProbeG1250Tdm.Spec" AMDGPU.ProbeG1250Tdm.correct
#check_theorem "Kernels.ProbeG1250Tdm.Spec" AMDGPU.ProbeG1250Tdm.realizable_result
#check_theorem "Kernels.ProbeG1250Tdm.Spec" AMDGPU.ProbeG1250Tdm.exits
#check_theorem "Kernels.ProbeG1250Tdm.Spec" AMDGPU.ProbeG1250Tdm.host_probe_desc_valid
