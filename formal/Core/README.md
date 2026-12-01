<!-- SPDX-License-Identifier: Apache-2.0 -->

# Core: AMDGPU Formal Verification Model and Review Guide

This directory holds the trusted Lean 4 (`v4.35.0`, stdlib-only) formal specification for
`AMDGPU_RustDSL` kernels (`gfx950` / `gfx1250`), structured after `mlc-ai/tx-verify`:

1. `Core/Data.lean`: Launch geometry, byte/word memory spaces (`global`, `lds`), and `gfx1250`
   physical VGPR MSB windows (`v0..v1023`).
2. `Core/SharedLifetime.lean`: Four-axis synchronization and shared/global region lifetime model
   (`Arrival`, `Completion`, `Visibility`, `Generation`, `tile_over` alias overlays, and persistent
   `tail_stores`), matching [`../../docs/gpu-semantic-protocol.md`](../../docs/gpu-semantic-protocol.md).
3. `Core/AsmLifetime.lean`: Post-RA `gfx1250` assembly CFG operational semantics, G5 hang-safety
   rules, and `SCHED_MODE` Mode-2 `VA_VDST` / `VM_VSRC` in-flight physical register lifetimes,
   matching [`../../docs/gfx1250-hang-rules.md`](../../docs/gfx1250-hang-rules.md).
4. `Core/Correctness.lean`: The four end-to-end correctness obligations (`safe`, `progress`,
   `terminates`, `result`) plus non-vacuous realizability (`realizable_result`) and fair-run
   completion (`Correct.exits`).
5. [`../Assumption/Ledger.lean`](../Assumption/Ledger.lean): Explicit trust-ledger constructors
   matching [`../../docs/trust-inventory.md`](../../docs/trust-inventory.md).

## Rule Index

<!-- BEGIN CONTRACT INDEX -->

| Rule ID | Title | File | Definitions | Direction |
| --- | --- | --- | --- | --- |
| `PROG-LAUNCH` | kernel launch geometry and initial/final memory | `Core/Data.lean` | `Space, MemLoc, ByteVal, Mem0, FinalMem, Launch, pow22, pow32` | `equal` |
| `THREAD-REG` | physical VGPR windows (`v0..v1023`) and SGPR sets (`s0..s127`) | `Core/Data.lean` | `VgprSpan, VgprSpan.contains, VgprSpan.overlaps, spansOverlap, spansSubset, RoleRange, resolveRole, resolveRoles` | `stricter` |
| `PROG-IEEE32` | IEEE-754 binary32 round-to-nearest-even (`RNE`) addition | `Core/Data.lean` | `ieeeAddF32` | `equal` |
| `PROTO-REGION` | declared tiles, rings, private slices, and alias overlays | `Core/SharedLifetime.lean` | `TileDecl, ProtoEv, TailStoreItem, ProtoSpec` | `equal` |
| `PROTO-OBLIGATIONS` | O1, O2, O3, carried-stage survival, and storage-reuse lifetime safety | `Core/SharedLifetime.lean` | `O1_CompleteBeforePublish, O2_ConsumerValid, O3_ConsumerRaceFree, O3_WriteWriteSafe, CarrySafe, ReusePairSafe, TailStoreSafe, ProtoSafe` | `equal` |
| `PROG-ASM-IR` | decoded assembly instructions and basic-block CFG | `Core/AsmLifetime.lean` | `VaItem, VmItem, AsmState, AsmInst, AsmBlock, AsmLaunchCfg, AsmProg` | `stricter` |
| `ERR-ASM-STEP` | single-instruction transition and G5 / Mode-2 safety check | `Core/AsmLifetime.lean` | `sgprDisjoint, barrierIdLegal, stepClause, mode2Safe, stepInst, runInsts` | `stricter` |
| `CORRECT` | safety, progress, termination, and functional result | `Core/Correctness.lean` | `EvKind, ThreadEvent, Execution, KernelModel, Correct, FairRun` | `equal` |
| `ASM-LEDGER` | explicit trust-ledger constructors | `Assumption/Ledger.lean` | `Assumption, LedgerSummary, Assumption.summary` | `equal` |

<!-- END CONTRACT INDEX -->
