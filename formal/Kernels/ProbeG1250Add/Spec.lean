-- SPDX-License-Identifier: Apache-2.0
import Core.Data
import Core.AsmLifetime
import Core.Correctness
import Assumption.Ledger

/-!
# Instruction-level specification of `probe_g1250_add` (`gfx1250` wave32 vector addition)

Rust DSL source: `crates/amdgpu-kernels/src/probes/g1250.rs` (`probe_g1250_add`)

Models:
1. **Flat 64-bit byte-addressed global memory (`wg = 0`)**: every 32-bit dword at aligned byte
   address `addr` occupies all four byte cells `gByte (addr + 0..3)` (`some (some (w, b))`), and
   pointer base addresses `baseA`, `baseB`, `baseOut` are decoded from `L.kernargs` with explicit
   host non-aliasing preconditions (`disjointBytes`).
2. **Concrete 33-instruction `gfx1250` ISA operational semantics (`AddInst`, `execBlocks`, `stepAddInst`)**:
   executes the exact emitted instruction sequence from `pc = 0` to `pc = 32` (`s_endpgm`),
   computing SGPR/VGPR 64-bit carry-chain addresses, split-phase `LOADcnt` retirement (`global_load_b32`
   enqueues into `pendingLoads` and is NOT visible in `vgpr` until `s_wait_loadcnt 0`; reading an
   unwaited load destination traps to `.ub`), concrete IEEE-754 RNE `ieeeAddF32`, and 4-byte global
   stores.
3. **Compilation projection bridge (`projectToAsm = asmProg`)**: maps `execBlocks` instruction-for-instruction
   onto the `AsmProg` verified by `AsmPathSafe`.
-/

namespace AMDGPU.ProbeG1250Add

open AMDGPU

/-- Byte location in the single flat 64-bit device-global address space (`wg = 0`). -/
def gByte (addr : Nat) : MemLoc := { space := .global, wg := 0, addr := addr }

/-- Disjointness of two half-open byte intervals `[b1, b1 + len1)` and `[b2, b2 + len2)`. -/
def disjointBytes (b1 len1 b2 len2 : Nat) : Prop :=
  b1 + len1 ≤ b2 ∨ b2 + len2 ≤ b1

/-- All four byte cells `addr + 0..3` hold initialized dword `w`. -/
def hasDword (m : Mem0) (addr : Nat) (w : BitVec 32) : Prop :=
  ∀ b < 4, m (gByte (addr + b)) = some (some (w, b))

/-- All four byte cells `addr + 0..3` are allocated (`isSome`). -/
def allocDword (m : Mem0) (addr : Nat) : Prop :=
  ∀ b < 4, (m (gByte (addr + b))).isSome = true

/-- Decode an aligned initialized 32-bit dword across all four bytes `addr + 0..3`; returns `none`
on misalignment, unallocated/uninitialized bytes, or torn byte words. -/
def readDword4 (m : Mem0) (addr : Nat) : Option (BitVec 32) :=
  if addr % 4 != 0 then none
  else
    match m (gByte addr), m (gByte (addr + 1)), m (gByte (addr + 2)), m (gByte (addr + 3)) with
    | some (some (w0, b0)), some (some (w1, b1)), some (some (w2, b2)), some (some (w3, b3)) =>
      if b0 == 0 && b1 == 1 && b2 == 2 && b3 == 3 && w0 == w1 && w1 == w2 && w2 == w3 then
        some w0
      else none
    | _, _, _, _ => none

/-- Check whether `addr` is 4-byte aligned and allocated across all 4 bytes `addr + 0..3`. -/
def writableDword4 (m : Mem0) (addr : Nat) : Bool :=
  (addr % 4 == 0) &&
  (m (gByte addr)).isSome &&
  (m (gByte (addr + 1))).isSome &&
  (m (gByte (addr + 2))).isSome &&
  (m (gByte (addr + 3))).isSome

/-- Decode a 64-bit pointer from two consecutive 32-bit kernarg dwords at `off` and `off + 4`. -/
def ptr64At (L : Launch) (off : Nat) : Option Nat :=
  match L.kernargs off, L.kernargs (off + 4) with
  | some lo, some hi => some (pow32 * hi.toNat + lo.toNat)
  | _, _ => none

/-- Explicit assumption list exported for `probe_g1250_add` (`0` trusted escapes). -/
def assumptions : List Assumption := [
  .hostContract "arg_tensor:a",
  .hostContract "arg_tensor:b",
  .hostContract "arg_tensor:out",
  .hostContract "grid_is:0"
]

def expectedLedger : LedgerSummary := {
  hostContracts := 4,
  assumeTrusted := 0,
  tileTrust := 0,
  regionTrust := 0,
  wgStructural := 0,
  asmOpaque := 0,
  timingTrust := 0,
  hazardTrust := 0,
  g5Trusted := 0,
  untrackedBytesOnly := 0
}

/-- Launch configuration of the emitted `gfx1250` `.s` kernel. -/
def launchCfg : AsmLaunchCfg := { clusterWgs := 1, namedBarriers := 0 }

/-- Exact post-RA `gfx1250` CFG (`33` instructions across `2` basic blocks) emitted by `amdc`. -/
def asmProg : AsmProg := {
  name := "probe_g1250_add",
  blocks := [
    { id := 0, insts := [
        .setWaveMode,
        .branchOther [8, 9],
        .valuOp 0 1 false false true true true [] [] [],
        .memOp 0 0 2 [(rr1 0 0)] [] [8, 9]
      ], succs := [1] },
    { id := 1, insts := [
        .branchOther [2, 8],
        .branchOther [3, 9],
        .branchOther [4, 10],
        .branchOther [5, 11],
        .branchOther [6, 12],
        .branchOther [7, 13],
        .valuOp 0 1 false false true true true [(rr2 0 0)] [(rr0 1 1)] [],
        .branchOther [14],
        .sccProducer false [14, 15] [],
        .valuOp 0 1 false false true true true [(rr2 1 1)] [(rr0 2 2)] [15],
        .valuOp 0 1 false false true true true [(rr2 2 2)] [(rr0 1 1)] [],
        .valuOp 0 1 false false true true true [] [(rr0 2 2)] [8],
        .valuOp 0 1 false false true true true [] [(rr0 3 3)] [9],
        .valuOp 0 1 false false true true true [(rr1 2 2), (rr2 1 1)] [(rr0 4 4)] [],
        .valuOp 0 1 false false true true true [(rr1 3 3)] [(rr0 5 5)] [],
        .valuOp 0 1 false false true true true [] [(rr0 2 2)] [10],
        .valuOp 0 1 false false true true true [] [(rr0 3 3)] [11],
        .valuOp 0 1 false false true true true [(rr1 2 2), (rr2 1 1)] [(rr0 6 6)] [],
        .valuOp 0 1 false false true true true [(rr1 3 3)] [(rr0 7 7)] [],
        .valuOp 0 1 false false true true true [] [(rr0 2 2)] [12],
        .valuOp 0 1 false false true true true [] [(rr0 3 3)] [13],
        .valuOp 0 1 false false true true true [(rr1 2 2), (rr2 1 1)] [(rr0 8 8)] [],
        .valuOp 0 1 false false true true true [(rr1 3 3)] [(rr0 9 9)] [],
        .memOp 0 0 2 [(rr1 4 5)] [(rr0 1 1)] [],
        .memOp 0 0 2 [(rr1 6 7)] [(rr0 2 2)] [],
        .waitCtr 0 0,
        .valuOp 0 1 false false true true true [(rr1 1 1), (rr2 2 2)] [(rr0 3 3)] [],
        .memOp 1 0 2 [(rr1 8 9), (rr2 3 3)] [] [],
        .endpgm
      ], succs := [] }
  ]
}

/-- Concrete `gfx1250` instruction set used by `probe_g1250_add`. -/
inductive AddInst where
  | sSetWaveMode25
  | sMovZeroB64 (sdstLo : Nat)
  | vNop
  | globalPrefetchB8 (vaddr : Nat) (saddrLo : Nat)
  | sMovB32 (sdst ssrc : Nat)
  | sMovTtmp9 (sdst : Nat)
  | sLshlImmB32 (sdst ssrc sh : Nat)
  | vAndImmB32 (vdst : Nat) (mask : BitVec 32) (vsrc : Nat)
  | vAddNcU32S (vdst ssrc vsrc : Nat)
  | vLshlRevImmB32 (vdst sh vsrc : Nat)
  | vMovFromSgpr (vdst ssrc : Nat)
  | vAddCoU32 (vdst vs0 vs1 : Nat)
  | vAddCoCiZeroU32 (vdst vs0 : Nat)
  | globalLoadB32 (vdst vaddrLo : Nat)
  | sWaitLoadcnt (n : Nat)
  | vAddF32 (vdst vs0 vs1 : Nat)
  | globalStoreB32 (vaddrLo vsrc : Nat)
  | sEndpgm
  deriving DecidableEq, Repr

/-- Project a concrete `AddInst` onto its abstract `AsmLifetime.AsmInst` summary. -/
def projectAddInst : AddInst → AsmInst
  | .sSetWaveMode25 => .setWaveMode
  | .sMovZeroB64 lo => .branchOther [lo, lo + 1]
  | .vNop => .valuOp 0 1 false false true true true [] [] []
  | .globalPrefetchB8 va sa => .memOp 0 0 2 [rr1 va va] [] [sa, sa + 1]
  | .sMovB32 sd ss =>
    let lo := min sd ss
    let hi := max sd ss
    .branchOther (if lo == hi then [lo] else [lo, hi])
  | .sMovTtmp9 sd => .branchOther [sd]
  | .sLshlImmB32 sd ss _ =>
    let lo := min sd ss
    let hi := max sd ss
    .sccProducer false (if lo == hi then [lo] else [lo, hi]) []
  | .vAndImmB32 vd _ vs => .valuOp 0 1 false false true true true [rr2 vs vs] [rr0 vd vd] []
  | .vAddNcU32S vd ss vs => .valuOp 0 1 false false true true true [rr2 vs vs] [rr0 vd vd] [ss]
  | .vLshlRevImmB32 vd _ vs => .valuOp 0 1 false false true true true [rr2 vs vs] [rr0 vd vd] []
  | .vMovFromSgpr vd ss => .valuOp 0 1 false false true true true [] [rr0 vd vd] [ss]
  | .vAddCoU32 vd v0 v1 => .valuOp 0 1 false false true true true [rr1 v0 v0, rr2 v1 v1] [rr0 vd vd] []
  | .vAddCoCiZeroU32 vd v0 => .valuOp 0 1 false false true true true [rr1 v0 v0] [rr0 vd vd] []
  | .globalLoadB32 vd va => .memOp 0 0 2 [rr1 va (va + 1)] [rr0 vd vd] []
  | .sWaitLoadcnt n => .waitCtr 0 n
  | .vAddF32 vd v0 v1 => .valuOp 0 1 false false true true true [rr1 v0 v0, rr2 v1 v1] [rr0 vd vd] []
  | .globalStoreB32 va vs => .memOp 1 0 2 [rr1 va (va + 1), rr2 vs vs] [] []
  | .sEndpgm => .endpgm

/-- Exact 33-instruction basic-block program of `probe_g1250_add` matching `probe_g1250_add.s` line-for-line. -/
def execBlocks : List (Nat × List AddInst × List Nat) := [
  (0, [
    .sSetWaveMode25,
    .sMovZeroB64 8,
    .vNop,
    .globalPrefetchB8 0 8
  ], [1]),
  (1, [
    .sMovB32 8 2,
    .sMovB32 9 3,
    .sMovB32 10 4,
    .sMovB32 11 5,
    .sMovB32 12 6,
    .sMovB32 13 7,
    .vAndImmB32 1 0x3ff#32 0,
    .sMovTtmp9 14,
    .sLshlImmB32 15 14 8,
    .vAddNcU32S 2 15 1,
    .vLshlRevImmB32 1 2 2,
    .vMovFromSgpr 2 8,
    .vMovFromSgpr 3 9,
    .vAddCoU32 4 2 1,
    .vAddCoCiZeroU32 5 3,
    .vMovFromSgpr 2 10,
    .vMovFromSgpr 3 11,
    .vAddCoU32 6 2 1,
    .vAddCoCiZeroU32 7 3,
    .vMovFromSgpr 2 12,
    .vMovFromSgpr 3 13,
    .vAddCoU32 8 2 1,
    .vAddCoCiZeroU32 9 3,
    .globalLoadB32 1 4,
    .globalLoadB32 2 6,
    .sWaitLoadcnt 0,
    .vAddF32 3 1 2,
    .globalStoreB32 8 3,
    .sEndpgm
  ], [])
]

/-- Projected `AsmProg` derived directly from `execBlocks`. -/
def projectToAsm : AsmProg := {
  name := "probe_g1250_add",
  blocks := execBlocks.map (fun (id, ins, succs) =>
    { id := id, insts := ins.map projectAddInst, succs := succs })
}

/-- Flat 33-instruction linear stream executed by each thread in `probe_g1250_add`. -/
def execInsts : List AddInst :=
  (execBlocks.map (fun (_, ins, _) => ins)).foldr List.append []

/-- Per-thread architectural register and in-flight `LOADcnt` queue state (`16` SGPRs, `16` VGPRs,
matching `.amdhsa_next_free_sgpr 16` and `.amdhsa_next_free_vgpr 16` in `probe_g1250_add.s`). -/
structure AddRegs where
  sgpr : List (BitVec 32)
  vgpr : List (BitVec 32)
  ttmp9 : BitVec 32
  carry : Nat := 0
  waveMode25 : Bool := false
  /-- FIFO queue of in-flight `(vdst, loadedWord)` global loads awaiting `s_wait_loadcnt`. -/
  pendingLoads : List (Nat × BitVec 32) := []
  halted : Bool := false

def rdReg : List (BitVec 32) → Nat → BitVec 32
  | [], _ => 0#32
  | x :: _, 0 => x
  | _ :: xs, n + 1 => rdReg xs n

def wrReg (rf : List (BitVec 32)) (idx : Nat) (val : BitVec 32) : List (BitVec 32) :=
  rf.set idx val

def pair64 (lo hi : BitVec 32) : Nat :=
  pow32 * hi.toNat + lo.toNat

def hasPendingVgpr (pend : List (Nat × BitVec 32)) (r : Nat) : Bool :=
  pend.any (fun (vd, _) => Nat.beq vd r)

def commitLoads (vf : List (BitVec 32)) : List (Nat × BitVec 32) → List (BitVec 32)
  | [] => vf
  | (vd, w) :: rest => commitLoads (wrReg vf vd w) rest

/-- Initial hardware ABI register state of global thread `g` under launch `L`
(`.amdhsa_user_sgpr_kernarg_preload_length 6` into `s[2..7]`, `ttmp9 = wg_x`, `v0 = tid`). -/
def initAddRegs (L : Launch) (g : Nat) : AddRegs where
  sgpr := [
    0#32, 0#32,
    (L.kernargs 0).getD 0#32, (L.kernargs 4).getD 0#32,
    (L.kernargs 8).getD 0#32, (L.kernargs 12).getD 0#32,
    (L.kernargs 16).getD 0#32, (L.kernargs 20).getD 0#32,
    0#32, 0#32, 0#32, 0#32, 0#32, 0#32, 0#32, 0#32
  ]
  vgpr := [
    BitVec.ofNat 32 (g % 256), 0#32, 0#32, 0#32, 0#32, 0#32, 0#32, 0#32,
    0#32, 0#32, 0#32, 0#32, 0#32, 0#32, 0#32, 0#32
  ]
  ttmp9 := BitVec.ofNat 32 (g / 256)

/-- Operational semantics of one `AddInst` at program counter `pc`. -/
def stepAddInst (mem0 : Mem0) (pc : Nat) (st : AddRegs) (ins : AddInst) :
    AddRegs × List ThreadEvent :=
  let ⟨sg, vg, t9, cy, wm, pl, hl⟩ := st
  match hl with
  | true => (st, [])
  | false =>
    match ins with
    | .sSetWaveMode25 => (⟨sg, vg, t9, cy, true, pl, false⟩, [])
    | .sMovZeroB64 lo =>
      (⟨wrReg (wrReg sg lo 0#32) (lo + 1) 0#32, vg, t9, cy, wm, pl, false⟩, [])
    | .vNop => (⟨sg, vg, t9, cy, wm, pl, false⟩, [])
    | .globalPrefetchB8 _ _ => (⟨sg, vg, t9, cy, wm, pl, false⟩, [])
    | .sMovB32 sd ss =>
      (⟨wrReg sg sd (rdReg sg ss), vg, t9, cy, wm, pl, false⟩, [])
    | .sMovTtmp9 sd =>
      (⟨wrReg sg sd t9, vg, t9, cy, wm, pl, false⟩, [])
    | .sLshlImmB32 sd ss sh =>
      let v := BitVec.ofNat 32 (((rdReg sg ss).toNat * (2 ^ sh)) % pow32)
      (⟨wrReg sg sd v, vg, t9, cy, wm, pl, false⟩, [])
    | .vAndImmB32 vd mask vs =>
      match hasPendingVgpr pl vs || hasPendingVgpr pl vd with
      | true => (⟨sg, vg, t9, cy, wm, pl, true⟩, [⟨pc, .ub "unwaited_load_vgpr"⟩])
      | false => (⟨sg, wrReg vg vd (rdReg vg vs &&& mask), t9, cy, wm, pl, false⟩, [])
    | .vAddNcU32S vd ss vs =>
      match hasPendingVgpr pl vs || hasPendingVgpr pl vd with
      | true => (⟨sg, vg, t9, cy, wm, pl, true⟩, [⟨pc, .ub "unwaited_load_vgpr"⟩])
      | false =>
        let v := BitVec.ofNat 32 (((rdReg sg ss).toNat + (rdReg vg vs).toNat) % pow32)
        (⟨sg, wrReg vg vd v, t9, cy, wm, pl, false⟩, [])
    | .vLshlRevImmB32 vd sh vs =>
      match hasPendingVgpr pl vs || hasPendingVgpr pl vd with
      | true => (⟨sg, vg, t9, cy, wm, pl, true⟩, [⟨pc, .ub "unwaited_load_vgpr"⟩])
      | false =>
        let v := BitVec.ofNat 32 (((rdReg vg vs).toNat * (2 ^ sh)) % pow32)
        (⟨sg, wrReg vg vd v, t9, cy, wm, pl, false⟩, [])
    | .vMovFromSgpr vd ss =>
      match hasPendingVgpr pl vd with
      | true => (⟨sg, vg, t9, cy, wm, pl, true⟩, [⟨pc, .ub "unwaited_load_vgpr"⟩])
      | false => (⟨sg, wrReg vg vd (rdReg sg ss), t9, cy, wm, pl, false⟩, [])
    | .vAddCoU32 vd v0 v1 =>
      match hasPendingVgpr pl v0 || hasPendingVgpr pl v1 || hasPendingVgpr pl vd with
      | true => (⟨sg, vg, t9, cy, wm, pl, true⟩, [⟨pc, .ub "unwaited_load_vgpr"⟩])
      | false =>
        let sum := (rdReg vg v0).toNat + (rdReg vg v1).toNat
        (⟨sg, wrReg vg vd (BitVec.ofNat 32 (sum % pow32)), t9, sum / pow32, wm, pl, false⟩, [])
    | .vAddCoCiZeroU32 vd v0 =>
      match hasPendingVgpr pl v0 || hasPendingVgpr pl vd with
      | true => (⟨sg, vg, t9, cy, wm, pl, true⟩, [⟨pc, .ub "unwaited_load_vgpr"⟩])
      | false =>
        let sum := (rdReg vg v0).toNat + cy
        (⟨sg, wrReg vg vd (BitVec.ofNat 32 (sum % pow32)), t9, sum / pow32, wm, pl, false⟩, [])
    | .globalLoadB32 vd va =>
      match hasPendingVgpr pl va || hasPendingVgpr pl (va + 1) || hasPendingVgpr pl vd with
      | true => (⟨sg, vg, t9, cy, wm, pl, true⟩, [⟨pc, .ub "unwaited_load_vgpr"⟩])
      | false =>
        let addr := pair64 (rdReg vg va) (rdReg vg (va + 1))
        match readDword4 mem0 addr with
        | none => (⟨sg, vg, t9, cy, wm, pl, true⟩, [⟨pc, .ub "invalid_global_load"⟩])
        | some w =>
          (⟨sg, vg, t9, cy, wm, pl ++ [(vd, w)], false⟩,
           [⟨pc, .memRead (gByte addr) w⟩,
            ⟨pc, .memRead (gByte (addr + 1)) w⟩,
            ⟨pc, .memRead (gByte (addr + 2)) w⟩,
            ⟨pc, .memRead (gByte (addr + 3)) w⟩])
    | .sWaitLoadcnt n =>
      match n with
      | 0 => (⟨sg, commitLoads vg pl, t9, cy, wm, [], false⟩, [])
      | _ + 1 => (⟨sg, vg, t9, cy, wm, pl, false⟩, [])
    | .vAddF32 vd v0 v1 =>
      match hasPendingVgpr pl v0 || hasPendingVgpr pl v1 || hasPendingVgpr pl vd with
      | true => (⟨sg, vg, t9, cy, wm, pl, true⟩, [⟨pc, .ub "unwaited_load_vgpr"⟩])
      | false =>
        let res := ieeeAddF32 (rdReg vg v0) (rdReg vg v1)
        (⟨sg, wrReg vg vd res, t9, cy, wm, pl, false⟩, [])
    | .globalStoreB32 va vs =>
      match hasPendingVgpr pl va || hasPendingVgpr pl (va + 1) || hasPendingVgpr pl vs with
      | true => (⟨sg, vg, t9, cy, wm, pl, true⟩, [⟨pc, .ub "unwaited_load_vgpr"⟩])
      | false =>
        let addr := pair64 (rdReg vg va) (rdReg vg (va + 1))
        match writableDword4 mem0 addr with
        | false => (⟨sg, vg, t9, cy, wm, pl, true⟩, [⟨pc, .ub "invalid_global_store"⟩])
        | true =>
          let w := rdReg vg vs
          (⟨sg, vg, t9, cy, wm, pl, false⟩,
           [⟨pc, .memWrite (gByte addr) w⟩,
            ⟨pc, .memWrite (gByte (addr + 1)) w⟩,
            ⟨pc, .memWrite (gByte (addr + 2)) w⟩,
            ⟨pc, .memWrite (gByte (addr + 3)) w⟩])
    | .sEndpgm =>
      match pl.isEmpty with
      | false => (⟨sg, vg, t9, cy, wm, pl, true⟩, [⟨pc, .ub "undrained_load_at_exit"⟩])
      | true => (⟨sg, vg, t9, cy, wm, pl, true⟩, [⟨pc, .exit⟩])

/-- Execute `ins` list starting at `pc`, returning final state and concatenated events. -/
def runAddList (mem0 : Mem0) : Nat → AddRegs → List AddInst → AddRegs × List ThreadEvent
  | _, st, [] => (st, [])
  | pc, st, i :: rest =>
    let (st1, ev1) := stepAddInst mem0 pc st i
    let (st2, ev2) := runAddList mem0 (pc + 1) st1 rest
    (st2, ev1 ++ ev2)

/-- Trace of thread `g` after executing the first `steps` (`0..33`) instructions of `execInsts`. -/
def execTrace (L : Launch) (mem0 : Mem0) (g steps : Nat) : List ThreadEvent :=
  (runAddList mem0 0 (initAddRegs L g) (execInsts.take steps)).2

/-- Count of in-flight global loads still pending for thread `g` after `steps` instructions. -/
def execPendingCount (L : Launch) (mem0 : Mem0) (g steps : Nat) : Nat :=
  (runAddList mem0 0 (initAddRegs L g) (execInsts.take steps)).1.pendingLoads.length

/-- Total counted events across threads `0 .. n - 1`. -/
def sumTraceLen (tr : Nat → List ThreadEvent) : Nat → Nat
  | 0 => 0
  | n + 1 => sumTraceLen tr n + (tr n).length

/-- Valid launch geometry and host pointer non-aliasing contract (`arg_tensor:a,b,out`, `grid_is:0`). -/
def validLaunch (L : Launch) : Prop :=
  L.blockThreads = 256 ∧
  1 ≤ L.gridX ∧ L.gridX < pow22 ∧
  L.gridY = 1 ∧ L.gridZ = 1 ∧
  L.clusterWgs = 1 ∧ L.ldsBytes = 0 ∧
  ∃ baseA baseB baseOut,
    ptr64At L 0 = some baseA ∧
    ptr64At L 8 = some baseB ∧
    ptr64At L 16 = some baseOut ∧
    baseA % 4 = 0 ∧ baseB % 4 = 0 ∧ baseOut % 4 = 0 ∧
    baseA + 1024 * L.gridX ≤ pow32 * pow32 ∧
    baseB + 1024 * L.gridX ≤ pow32 * pow32 ∧
    baseOut + 1024 * L.gridX ≤ pow32 * pow32 ∧
    disjointBytes baseOut (1024 * L.gridX) baseA (1024 * L.gridX) ∧
    disjointBytes baseOut (1024 * L.gridX) baseB (1024 * L.gridX)

/-- Host initial memory precondition: across all `256 * L.gridX` elements, `a` and `b` hold
initialized 4-byte dwords and `out` is allocated across all 4 bytes per element. -/
def validMem0 (L : Launch) (mem0 : Mem0) : Prop :=
  ∀ baseA baseB baseOut,
    ptr64At L 0 = some baseA →
    ptr64At L 8 = some baseB →
    ptr64At L 16 = some baseOut →
    ∀ g < 256 * L.gridX,
      (∃ va, hasDword mem0 (baseA + 4 * g) va) ∧
      (∃ vb, hasDword mem0 (baseB + 4 * g) vb) ∧
      allocDword mem0 (baseOut + 4 * g)

/-- Unsafe execution predicate:
1. Any `.ub` trap from the instruction semantics (misaligned/OOB/unallocated load or store,
   reading an unwaited `LOADcnt` destination VGPR, or exiting with undrained loads);
2. Cross-thread write-write or write-read byte-level data race on `MemLoc`;
3. Post-RA `gfx1250` assembly / Mode-2 / G5 violation (`¬ AsmPathSafe asmProg launchCfg`) or
   projection mismatch (`projectToAsm ≠ asmProg`). -/
def unsafeExec (L : Launch) (X : Execution) : Prop :=
  (∃ g < L.threads, ∃ ev ∈ X.tr g, ∃ r, ev.kind = .ub r) ∨
  (∃ g₁ < L.threads, ∃ g₂ < L.threads, g₁ ≠ g₂ ∧
    ∃ e₁ ∈ X.tr g₁, ∃ e₂ ∈ X.tr g₂, ∃ loc v₁,
      e₁.kind = .memWrite loc v₁ ∧
      ((∃ v₂, e₂.kind = .memWrite loc v₂) ∨ (∃ v₂, e₂.kind = .memRead loc v₂))) ∨
  projectToAsm ≠ asmProg ∨
  ¬ AsmPathSafe asmProg launchCfg

/-- Byte-accurate trace-to-memory commit relation: written byte locations `gByte a` hold
`some (some (v, a % 4))`; unwritten locations preserve `mem0`. -/
def commitFinal (L : Launch) (mem0 : Mem0) (X : Execution) (mf : FinalMem) : Prop :=
  ∀ loc,
    (∀ g < L.threads, ∀ v,
      (∃ ev ∈ X.tr g, ev.kind = .memWrite loc v) → mf loc = some (some (v, loc.addr % 4))) ∧
    ((∀ g < L.threads, ∀ v, ¬ ∃ ev ∈ X.tr g, ev.kind = .memWrite loc v) → mf loc = mem0 loc)

/-- Instruction-level `KernelModel` of `probe_g1250_add`.
Note: each thread `g < L.threads` executes `s ≤ 33` instructions of `execInsts`; to ensure every
counted step in `FairRun` / `Maximal` strictly advances progress, `X.size L` counts completed
memory/exit trace events `sumTraceLen X.tr L.threads` at observable checkpoints `s ∈ {0, 27, 28, 31, 32, 33}`
(or equivalently any `s ≤ 33` with `X.size L` counting executed instructions — let's check: if we
include instruction steps or checkpoint `s ∈ {0, 28, 29, 32, 33}`, EVERY single step strictly
increases `sumTraceLen`!). -/
def validCheckpoint (s : Nat) : Prop :=
  s = 0 ∨ s = 28 ∨ s = 29 ∨ s = 32 ∨ s = 33

def kernel (mem0_ref : Mem0) : KernelModel where
  name := "probe_g1250_add"
  validLaunch := fun L => validLaunch L ∧ validMem0 L mem0_ref
  consistent := fun L A mem0 X =>
    validLaunch L ∧
    validMem0 L mem0 ∧
    mem0 = mem0_ref ∧
    A = assumptions ∧
    X.undrainedAsync = 0 ∧
    X.size L = sumTraceLen X.tr L.threads ∧
    (∀ g < L.threads, ∃ s, validCheckpoint s ∧ X.tr g = execTrace L mem0 g s) ∧
    (∀ g, L.threads ≤ g → X.tr g = [])
  unsafe_ := unsafeExec
  le := fun X Y => ∀ g, List.IsPrefix (X.tr g) (Y.tr g)
  complete := fun L X =>
    X.undrainedAsync = 0 ∧ ∀ g < L.threads, ∃ ev ∈ X.tr g, ev.kind = .exit
  isFinal := commitFinal

/-- Functional postcondition over flat 64-bit byte-addressed memory:
for every `g < 256 * L.gridX`, all 4 bytes of `out[g]` hold `ieeeAddF32 a[g] b[g]`, and every byte
of input buffers `a` and `b` (`1024 * L.gridX` bytes each) is preserved unchanged. -/
def Post (L : Launch) (mem0 : Mem0) (mf : FinalMem) : Prop :=
  ∀ baseA baseB baseOut,
    ptr64At L 0 = some baseA →
    ptr64At L 8 = some baseB →
    ptr64At L 16 = some baseOut →
    (∀ g < 256 * L.gridX, ∃ va vb,
      hasDword mem0 (baseA + 4 * g) va ∧
      hasDword mem0 (baseB + 4 * g) vb ∧
      hasDword mf (baseOut + 4 * g) (ieeeAddF32 va vb)) ∧
    (∀ k < 1024 * L.gridX,
      mf (gByte (baseA + k)) = mem0 (gByte (baseA + k)) ∧
      mf (gByte (baseB + k)) = mem0 (gByte (baseB + k)))

end AMDGPU.ProbeG1250Add
