-- SPDX-License-Identifier: Apache-2.0
import Core.Data
import Core.SharedLifetime
import Core.AsmLifetime
import Core.Correctness
import Assumption.Ledger

/-!
# Instruction-level specification of `probe_g1250_tdm` (`gfx1250` TDM + LDS barrier copy)

Rust DSL source: `crates/amdgpu-kernels/src/probes/g1250.rs` (`probe_g1250_tdm` & `probe_g1250_tdm_ring`)

Models:
1. **Flat 64-bit byte-addressed global memory (`wg = 0`) and workgroup LDS (`Space.lds`)** with
   4-byte dword cells (`hasDword`, `allocDword`, `readDword4`, `writableDword4`) and explicit
   host pointer non-aliasing (`disjointBytes baseOut 256 baseSrc 256`).
2. **Concrete 32-instruction `gfx1250` ISA operational semantics (`TdmInst`, `execBlocks`, `stepTdmInst`)**:
   executes all 14 SGPR preload moves (`s18..s31`), `tensor_load_to_lds` (checking `d4` non-cluster
   `workgroup_mask == 0`, `GV-1250-MCAST`, and bumping `tensorCnt`), `s_wait_tensorcnt 0x0`
   (committing the 256-byte TDM payload from `mem0` into `ldsMem`), `s_barrier_signal -1` /
   `s_barrier_wait -1` (collective workgroup synchronization), `ds_load_b32` + `s_wait_dscnt 0x0`
   (split-phase `DScnt` retirement), 64-bit carry-chain output address `baseOut + 4 * tid`,
   4-byte `global_store_b32`, and `s_endpgm`.
3. **Compilation projection bridge (`projectToAsm = asmProg`)** + 2-slot double-buffered TDM ring
   protocol `tdmRingProto` (`probe_g1250_tdm_ring`).
-/

namespace AMDGPU.ProbeG1250Tdm

open AMDGPU

/-- Byte location in the single flat 64-bit device-global address space (`wg = 0`). -/
def gByte (addr : Nat) : MemLoc := { space := .global, wg := 0, addr := addr }

/-- Byte location in workgroup-0 LDS (`4096` bytes). -/
def ldsByte (addr : Nat) : MemLoc := { space := .lds, wg := 0, addr := addr }

/-- Disjointness of two half-open byte intervals `[b1, b1 + len1)` and `[b2, b2 + len2)`. -/
def disjointBytes (b1 len1 b2 len2 : Nat) : Prop :=
  b1 + len1 ≤ b2 ∨ b2 + len2 ≤ b1

/-- All four global byte cells `addr + 0..3` hold initialized dword `w`. -/
def hasDword (m : Mem0) (addr : Nat) (w : BitVec 32) : Prop :=
  ∀ b < 4, m (gByte (addr + b)) = some (some (w, b))

/-- All four global byte cells `addr + 0..3` are allocated (`isSome`). -/
def allocDword (m : Mem0) (addr : Nat) : Prop :=
  ∀ b < 4, (m (gByte (addr + b))).isSome = true

/-- Decode an aligned initialized 32-bit dword across all four bytes `addr + 0..3` of `m` in `sp`. -/
def readSpaceDword4 (sp : Space) (m : Mem0) (addr : Nat) : Option (BitVec 32) :=
  if addr % 4 != 0 then none
  else
    match m ⟨sp, 0, addr⟩, m ⟨sp, 0, addr + 1⟩, m ⟨sp, 0, addr + 2⟩, m ⟨sp, 0, addr + 3⟩ with
    | some (some (w0, b0)), some (some (w1, b1)), some (some (w2, b2)), some (some (w3, b3)) =>
      if b0 == 0 && b1 == 1 && b2 == 2 && b3 == 3 && w0 == w1 && w1 == w2 && w2 == w3 then
        some w0
      else none
    | _, _, _, _ => none

/-- Check whether `addr` is 4-byte aligned and allocated across all 4 global bytes `addr + 0..3`. -/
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

/-- Decode the 57-bit TDM Group-0 global source byte pointer from descriptor words `d[2:3]` at
kernarg offsets `off` and `off + 4` (`[120:64]` = global byte address, `[125:121]` = `0` reserved,
`[127:126]` = descriptor type `2`, matching `tests/gpu/g1250_probe_host.cpp:167-168` and
`FnBuilder::tdm_desc_2d` in `crates/amdgpu-dsl/src/lib.rs:4137-4143`). -/
def tdmSrcPtrAt (L : Launch) (off : Nat) : Option Nat :=
  match L.kernargs off, L.kernargs (off + 4) with
  | some lo, some hi =>
    if ((hi >>> 30) == 2#32) && ((hi &&& 0x3e000000#32) == 0#32) then
      some (pow32 * (hi &&& 0x01ffffff#32).toNat + lo.toNat)
    else none
  | _, _ => none

/-- Explicit assumption list exported for `probe_g1250_tdm` (`2` host contracts, `1` G5 host-descriptor). -/
def assumptions : List Assumption := [
  .hostContract "arg_tensor:out",
  .hostContract "ka_one_of:32",
  .tdmHostDescriptor
]

def expectedLedger : LedgerSummary := {
  hostContracts := 2,
  assumeTrusted := 0,
  tileTrust := 0,
  regionTrust := 0,
  wgStructural := 0,
  asmOpaque := 0,
  timingTrust := 0,
  hazardTrust := 0,
  g5Trusted := 1,
  untrackedBytesOnly := 0
}

/-- Valid values of descriptor group-1 word-0 `d4` at kernarg offset `32` (`ka_one_of:32`). -/
def validD4 (d4 : BitVec 32) : Prop :=
  d4 = 0#32 ∨ d4 = 0x10000#32 ∨ d4 = 0x20000#32 ∨ d4 = 0x30000#32

/-- Launch configuration of the emitted `gfx1250` `.s` kernel. -/
def launchCfg : AsmLaunchCfg := { clusterWgs := 1, namedBarriers := 0 }

/-- Exact post-RA `gfx1250` CFG (`32` instructions across `2` basic blocks) emitted by `amdc`. -/
def asmProg : AsmProg := {
  name := "probe_g1250_tdm",
  blocks := [
    { id := 0, insts := [
        .setWaveMode,
        .branchOther [18, 19],
        .valuOp 0 1 false false true true true [] [] [],
        .memOp 0 0 2 [(rr1 0 0)] [] [18, 19]
      ], succs := [1] },
    { id := 1, insts := [
        .branchOther [2, 18],
        .branchOther [3, 19],
        .branchOther [6, 20],
        .branchOther [7, 21],
        .branchOther [8, 22],
        .branchOther [9, 23],
        .branchOther [10, 24],
        .branchOther [11, 25],
        .branchOther [12, 26],
        .branchOther [13, 27],
        .branchOther [14, 28],
        .branchOther [15, 29],
        .branchOther [16, 30],
        .branchOther [17, 31],
        .tensorOp false [20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31],
        .waitCtr 4 0,
        .barrierSignal (-1) false,
        .barrierWait (-1) true,
        .valuOp 0 1 false false true true true [(rr2 0 0)] [(rr0 1 1)] [],
        .valuOp 0 1 false false true true true [(rr2 1 1)] [(rr0 2 2)] [],
        .memOp 2 1 4 [(rr1 2 2)] [(rr0 1 1)] [],
        .valuOp 0 1 false false true true true [] [(rr0 4 4)] [18],
        .valuOp 0 1 false false true true true [] [(rr0 5 5)] [19],
        .valuOp 0 1 false false true true true [(rr1 4 4), (rr2 2 2)] [(rr0 6 6)] [],
        .valuOp 0 1 false false true true true [(rr1 5 5)] [(rr0 7 7)] [],
        .waitCtr 2 0,
        .memOp 1 0 2 [(rr1 6 7), (rr2 1 1)] [] [],
        .endpgm
      ], succs := [] }
  ]
}

/-- 2-slot double-buffered TDM `lds_ring` protocol specification exported from `probe_g1250_tdm_ring`. -/
def tdmRingProto : ProtoSpec := {
  tiles := [
    { name := "ring", private_ := false, owned := false, global_ := false, base := 0, slotSize := 512, slots := 2 }
  ],
  reuses := [],
  events := [
    (pev 0 0 true 0 0 false 0 0 9 0 (some 4) (some 1) 0 true true true false false false false 0 512 []),
    (pev 1 0 true 0 1 false 0 0 19 2 (some 12) (some 3) 2 true true true false false false false 512 1024 []),
    (pev 2 0 false 0 0 false 0 1 28 6 (some 8) none 1 true true false false false false false 0 512 []),
    (pev 3 0 true 0 0 false 1 2 42 10 (some 20) (some 5) 4 true true true false false false false 0 512 []),
    (pev 4 0 false 0 1 false 0 3 48 14 (some 16) none 3 true true false false false false false 512 1024 []),
    (pev 5 0 true 0 1 false 1 4 62 18 (some 24) (some 6) 5 true true true false false false false 512 1024 []),
    (pev 6 0 false 0 0 false 1 5 68 22 none none 6 true true false false false false false 0 512 []),
    (pev 7 0 false 0 1 false 1 6 76 26 none none 6 true true false false false false false 512 1024 []),
    (pev 8 1 true 0 0 false 0 0 9 0 (some 4) (some 1) 0 true true true false false false false 0 512 []),
    (pev 9 1 true 0 1 false 0 0 19 2 (some 12) (some 3) 2 true true true false false false false 512 1024 []),
    (pev 10 1 false 0 0 false 0 1 28 6 (some 8) none 1 true true false false false false false 0 512 []),
    (pev 11 1 true 0 0 false 1 2 42 10 (some 20) (some 5) 4 true true true false false false false 0 512 []),
    (pev 12 1 false 0 1 false 0 3 48 14 (some 16) none 3 true true false false false false false 512 1024 []),
    (pev 13 1 true 0 1 false 1 4 62 18 (some 24) (some 6) 5 true true true false false false false 512 1024 []),
    (pev 14 1 false 0 0 false 1 5 68 22 none none 6 true true false false false false false 0 512 []),
    (pev 15 1 false 0 1 false 1 6 76 26 none none 6 true true false false false false false 512 1024 [])
  ],
  tailStores := [],
  arrivalBalanced := true
}

/-- Concrete `gfx1250` instruction set used by `probe_g1250_tdm`. -/
inductive TdmInst where
  | sSetWaveMode25
  | sMovZeroB64 (sdstLo : Nat)
  | vNop
  | globalPrefetchB8 (vaddr : Nat) (saddrLo : Nat)
  | sMovB32 (sdst ssrc : Nat)
  | tensorLoadToLds (sg0 sg1 : Nat)
  | sWaitTensorcnt (n : Nat)
  | sBarrierSignal (barId : Int)
  | sBarrierWait (barId : Int)
  | vAndImmB32 (vdst : Nat) (mask : BitVec 32) (vsrc : Nat)
  | vLshlRevImmB32 (vdst sh vsrc : Nat)
  | dsLoadB32 (vdst vaddr : Nat)
  | vMovFromSgpr (vdst ssrc : Nat)
  | vAddCoU32 (vdst vs0 vs1 : Nat)
  | vAddCoCiZeroU32 (vdst vs0 : Nat)
  | sWaitDscnt (n : Nat)
  | globalStoreB32 (vaddrLo vsrc : Nat)
  | sEndpgm
  deriving DecidableEq, Repr

/-- Project a concrete `TdmInst` onto its abstract `AsmLifetime.AsmInst` summary. -/
def projectTdmInst : TdmInst → AsmInst
  | .sSetWaveMode25 => .setWaveMode
  | .sMovZeroB64 lo => .branchOther [lo, lo + 1]
  | .vNop => .valuOp 0 1 false false true true true [] [] []
  | .globalPrefetchB8 va sa => .memOp 0 0 2 [rr1 va va] [] [sa, sa + 1]
  | .sMovB32 sd ss =>
    let lo := min sd ss
    let hi := max sd ss
    .branchOther (if lo == hi then [lo] else [lo, hi])
  | .tensorLoadToLds g0 g1 =>
    .tensorOp false [g0, g0 + 1, g0 + 2, g0 + 3,
      g1, g1 + 1, g1 + 2, g1 + 3, g1 + 4, g1 + 5, g1 + 6, g1 + 7]
  | .sWaitTensorcnt n => .waitCtr 4 n
  | .sBarrierSignal bid => .barrierSignal bid false
  | .sBarrierWait bid => .barrierWait bid true
  | .vAndImmB32 vd _ vs => .valuOp 0 1 false false true true true [rr2 vs vs] [rr0 vd vd] []
  | .vLshlRevImmB32 vd _ vs => .valuOp 0 1 false false true true true [rr2 vs vs] [rr0 vd vd] []
  | .dsLoadB32 vd va => .memOp 2 1 4 [rr1 va va] [rr0 vd vd] []
  | .vMovFromSgpr vd ss => .valuOp 0 1 false false true true true [] [rr0 vd vd] [ss]
  | .vAddCoU32 vd v0 v1 => .valuOp 0 1 false false true true true [rr1 v0 v0, rr2 v1 v1] [rr0 vd vd] []
  | .vAddCoCiZeroU32 vd v0 => .valuOp 0 1 false false true true true [rr1 v0 v0] [rr0 vd vd] []
  | .sWaitDscnt n => .waitCtr 2 n
  | .globalStoreB32 va vs => .memOp 1 0 2 [rr1 va (va + 1), rr2 vs vs] [] []
  | .sEndpgm => .endpgm

/-- Exact 32-instruction basic-block program of `probe_g1250_tdm` matching `probe_g1250_tdm.s` line-for-line. -/
def execBlocks : List (Nat × List TdmInst × List Nat) := [
  (0, [
    .sSetWaveMode25,
    .sMovZeroB64 18,
    .vNop,
    .globalPrefetchB8 0 18
  ], [1]),
  (1, [
    .sMovB32 18 2,
    .sMovB32 19 3,
    .sMovB32 20 6,
    .sMovB32 21 7,
    .sMovB32 22 8,
    .sMovB32 23 9,
    .sMovB32 24 10,
    .sMovB32 25 11,
    .sMovB32 26 12,
    .sMovB32 27 13,
    .sMovB32 28 14,
    .sMovB32 29 15,
    .sMovB32 30 16,
    .sMovB32 31 17,
    .tensorLoadToLds 20 24,
    .sWaitTensorcnt 0,
    .sBarrierSignal (-1),
    .sBarrierWait (-1),
    .vAndImmB32 1 0x3ff#32 0,
    .vLshlRevImmB32 2 2 1,
    .dsLoadB32 1 2,
    .vMovFromSgpr 4 18,
    .vMovFromSgpr 5 19,
    .vAddCoU32 6 4 2,
    .vAddCoCiZeroU32 7 5,
    .sWaitDscnt 0,
    .globalStoreB32 6 1,
    .sEndpgm
  ], [])
]

/-- Projected `AsmProg` derived directly from `execBlocks`. -/
def projectToAsm : AsmProg := {
  name := "probe_g1250_tdm",
  blocks := execBlocks.map (fun (id, ins, succs) =>
    { id := id, insts := ins.map projectTdmInst, succs := succs })
}

/-- Flat 32-instruction linear stream executed by each thread in `probe_g1250_tdm`. -/
def execInsts : List TdmInst :=
  (execBlocks.map (fun (_, ins, _) => ins)).foldr List.append []

/-- Per-thread architectural register, LDS image, and `TENSORcnt`/`DScnt` scoreboard state
(`32` SGPRs, `16` VGPRs, matching `.amdhsa_next_free_sgpr 32` and `.amdhsa_next_free_vgpr 16`). -/
structure TdmRegs where
  sgpr : List (BitVec 32)
  vgpr : List (BitVec 32)
  carry : Nat := 0
  waveMode25 : Bool := false
  /-- In-flight TDM descriptor `(srcGlobalBase, dstLdsBase, bytes)` awaiting `s_wait_tensorcnt 0`. -/
  pendingTdm : List (Nat × Nat × Nat) := []
  /-- Committed workgroup LDS byte memory after `s_wait_tensorcnt 0` + barrier. -/
  ldsMem : Mem0 := fun _ => none
  /-- FIFO queue of in-flight `(vdst, loadedWord)` LDS loads awaiting `s_wait_dscnt 0`. -/
  pendingDs : List (Nat × BitVec 32) := []
  barrierSignaled : Bool := false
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

def commitDs (vf : List (BitVec 32)) : List (Nat × BitVec 32) → List (BitVec 32)
  | [] => vf
  | (vd, w) :: rest => commitDs (wrReg vf vd w) rest

def commitTdmCopy (mem0 lds0 : Mem0) : List (Nat × Nat × Nat) → Mem0
  | [] => lds0
  | (srcBase, dstLds, sz) :: rest =>
    let lds1 : Mem0 := fun loc =>
      if loc.space == .lds && loc.wg == 0 && decide (dstLds ≤ loc.addr ∧ loc.addr < dstLds + sz) then
        mem0 (gByte (srcBase + (loc.addr - dstLds)))
      else
        lds0 loc
    commitTdmCopy mem0 lds1 rest

/-- Initial hardware ABI register state of thread `t` under launch `L`
(`.amdhsa_user_sgpr_kernarg_preload_length 16` into `s[2..17]`, `v0 = tid`). -/
def initTdmRegs (L : Launch) (t : Nat) : TdmRegs where
  sgpr := [
    0#32, 0#32,
    (L.kernargs 0).getD 0#32, (L.kernargs 4).getD 0#32,
    (L.kernargs 8).getD 0#32, (L.kernargs 12).getD 0#32,
    (L.kernargs 16).getD 0#32, (L.kernargs 20).getD 0#32,
    (L.kernargs 24).getD 0#32, (L.kernargs 28).getD 0#32,
    (L.kernargs 32).getD 0#32, (L.kernargs 36).getD 0#32,
    (L.kernargs 40).getD 0#32, (L.kernargs 44).getD 0#32,
    (L.kernargs 48).getD 0#32, (L.kernargs 52).getD 0#32,
    (L.kernargs 56).getD 0#32, (L.kernargs 60).getD 0#32,
    0#32, 0#32, 0#32, 0#32, 0#32, 0#32, 0#32, 0#32,
    0#32, 0#32, 0#32, 0#32, 0#32, 0#32
  ]
  vgpr := [
    BitVec.ofNat 32 (t % 64), 0#32, 0#32, 0#32, 0#32, 0#32, 0#32, 0#32,
    0#32, 0#32, 0#32, 0#32, 0#32, 0#32, 0#32, 0#32
  ]

/-- Operational semantics of one `TdmInst` at program counter `pc`. -/
def stepTdmInst (L : Launch) (mem0 : Mem0) (pc : Nat) (st : TdmRegs) (ins : TdmInst) :
    TdmRegs × List ThreadEvent :=
  let ⟨sg, vg, cy, wm, ptdm, lds, pds, bsig, hl⟩ := st
  match hl with
  | true => (st, [])
  | false =>
    match ins with
    | .sSetWaveMode25 => (⟨sg, vg, cy, true, ptdm, lds, pds, bsig, false⟩, [])
    | .sMovZeroB64 lo =>
      (⟨wrReg (wrReg sg lo 0#32) (lo + 1) 0#32, vg, cy, wm, ptdm, lds, pds, bsig, false⟩, [])
    | .vNop => (⟨sg, vg, cy, wm, ptdm, lds, pds, bsig, false⟩, [])
    | .globalPrefetchB8 _ _ => (⟨sg, vg, cy, wm, ptdm, lds, pds, bsig, false⟩, [])
    | .sMovB32 sd ss =>
      (⟨wrReg sg sd (rdReg sg ss), vg, cy, wm, ptdm, lds, pds, bsig, false⟩, [])
    | .tensorLoadToLds g0 g1 =>
      let d0 := rdReg sg g0
      let ldsDst := (rdReg sg (g0 + 1)).toNat
      let srcLo := rdReg sg (g0 + 2)
      let srcHi := rdReg sg (g0 + 3)
      let g0Ok := (d0 == 1#32) && ((srcHi >>> 30) == 2#32) && ((srcHi &&& 0x3e000000#32) == 0#32)
      let srcAddr := pair64 srcLo (srcHi &&& 0x01ffffff#32)
      let d4 := rdReg sg g1
      let wgMask := d4 &&& 0xffff#32
      let elemLog2 := ((d4 >>> 16) &&& 3#32).toNat
      let padFlags := d4 >>> 18
      let d5 := rdReg sg (g1 + 1)
      let d6 := rdReg sg (g1 + 2)
      let d7 := rdReg sg (g1 + 3)
      let d8 := rdReg sg (g1 + 4)
      let d9 := rdReg sg (g1 + 5)
      let d10 := rdReg sg (g1 + 6)
      let d11 := rdReg sg (g1 + 7)
      let dim0 := 65536 * (d6 &&& 0xffff#32).toNat + (d5 >>> 16).toNat
      let dim1 := 65536 * (d7 &&& 0xffff#32).toNat + (d6 >>> 16).toNat
      let tile0 := (d7 >>> 16).toNat
      let tile1 := (d8 &&& 0xffff#32).toNat
      let stride0 := d9.toNat
      let bytes := tile0 * tile1 * (2 ^ elemLog2)
      match L.clusterWgs == 1 && wgMask != 0#32 with
      | true => (⟨sg, vg, cy, wm, ptdm, lds, pds, bsig, true⟩, [⟨pc, .ub "GV-1250-MCAST"⟩])
      | false =>
        match !g0Ok || (padFlags != 0#32) ||
              (dim0 != 64) || (dim1 != 1) || (tile0 != 64) || (tile1 != 1) || (stride0 != 64) ||
              (d10 != 0#32) || (d11 != 0#32) ||
              decide (ldsDst + bytes > L.ldsBytes) || (ldsDst % 4 != 0) ||
              (srcAddr % 4 != 0) || (bytes != 256) with
        | true => (⟨sg, vg, cy, wm, ptdm, lds, pds, bsig, true⟩, [⟨pc, .ub "invalid_tdm_descriptor"⟩])
        | false =>
          (⟨sg, vg, cy, wm, ptdm ++ [(srcAddr, ldsDst, bytes)], lds, pds, bsig, false⟩,
           [⟨pc, .tdmLoad srcAddr ldsDst bytes⟩])
    | .sWaitTensorcnt n =>
      match n with
      | 0 =>
        (⟨sg, vg, cy, wm, [], commitTdmCopy mem0 lds ptdm, pds, bsig, false⟩,
         [⟨pc, .tdmWait 0⟩])
      | _ + 1 => (⟨sg, vg, cy, wm, ptdm, lds, pds, bsig, false⟩, [⟨pc, .tdmWait n⟩])
    | .sBarrierSignal bid =>
      match bid == -1 with
      | false => (⟨sg, vg, cy, wm, ptdm, lds, pds, bsig, true⟩, [⟨pc, .ub "invalid_barrier_signal"⟩])
      | true => (⟨sg, vg, cy, wm, ptdm, lds, pds, true, false⟩, [])
    | .sBarrierWait bid =>
      match (bid == -1) && bsig with
      | false => (⟨sg, vg, cy, wm, ptdm, lds, pds, bsig, true⟩, [⟨pc, .ub "invalid_barrier_wait"⟩])
      | true => (⟨sg, vg, cy, wm, ptdm, lds, pds, false, false⟩, [⟨pc, .barrier (-1)⟩])
    | .vAndImmB32 vd mask vs =>
      match hasPendingVgpr pds vs || hasPendingVgpr pds vd with
      | true => (⟨sg, vg, cy, wm, ptdm, lds, pds, bsig, true⟩, [⟨pc, .ub "unwaited_ds_vgpr"⟩])
      | false => (⟨sg, wrReg vg vd (rdReg vg vs &&& mask), cy, wm, ptdm, lds, pds, bsig, false⟩, [])
    | .vLshlRevImmB32 vd sh vs =>
      match hasPendingVgpr pds vs || hasPendingVgpr pds vd with
      | true => (⟨sg, vg, cy, wm, ptdm, lds, pds, bsig, true⟩, [⟨pc, .ub "unwaited_ds_vgpr"⟩])
      | false =>
        let v := BitVec.ofNat 32 (((rdReg vg vs).toNat * (2 ^ sh)) % pow32)
        (⟨sg, wrReg vg vd v, cy, wm, ptdm, lds, pds, bsig, false⟩, [])
    | .dsLoadB32 vd va =>
      match hasPendingVgpr pds va || hasPendingVgpr pds vd with
      | true => (⟨sg, vg, cy, wm, ptdm, lds, pds, bsig, true⟩, [⟨pc, .ub "unwaited_ds_vgpr"⟩])
      | false =>
        let off := (rdReg vg va).toNat
        match decide (off + 4 > L.ldsBytes) with
        | true => (⟨sg, vg, cy, wm, ptdm, lds, pds, bsig, true⟩, [⟨pc, .ub "lds_load_oob"⟩])
        | false =>
          match readSpaceDword4 .lds lds off with
          | none => (⟨sg, vg, cy, wm, ptdm, lds, pds, bsig, true⟩, [⟨pc, .ub "lds_load_uninit"⟩])
          | some w =>
            (⟨sg, vg, cy, wm, ptdm, lds, pds ++ [(vd, w)], bsig, false⟩,
             [⟨pc, .memRead (ldsByte off) w⟩,
              ⟨pc, .memRead (ldsByte (off + 1)) w⟩,
              ⟨pc, .memRead (ldsByte (off + 2)) w⟩,
              ⟨pc, .memRead (ldsByte (off + 3)) w⟩])
    | .vMovFromSgpr vd ss =>
      match hasPendingVgpr pds vd with
      | true => (⟨sg, vg, cy, wm, ptdm, lds, pds, bsig, true⟩, [⟨pc, .ub "unwaited_ds_vgpr"⟩])
      | false => (⟨sg, wrReg vg vd (rdReg sg ss), cy, wm, ptdm, lds, pds, bsig, false⟩, [])
    | .vAddCoU32 vd v0 v1 =>
      match hasPendingVgpr pds v0 || hasPendingVgpr pds v1 || hasPendingVgpr pds vd with
      | true => (⟨sg, vg, cy, wm, ptdm, lds, pds, bsig, true⟩, [⟨pc, .ub "unwaited_ds_vgpr"⟩])
      | false =>
        let sum := (rdReg vg v0).toNat + (rdReg vg v1).toNat
        (⟨sg, wrReg vg vd (BitVec.ofNat 32 (sum % pow32)), sum / pow32, wm, ptdm, lds, pds, bsig, false⟩, [])
    | .vAddCoCiZeroU32 vd v0 =>
      match hasPendingVgpr pds v0 || hasPendingVgpr pds vd with
      | true => (⟨sg, vg, cy, wm, ptdm, lds, pds, bsig, true⟩, [⟨pc, .ub "unwaited_ds_vgpr"⟩])
      | false =>
        let sum := (rdReg vg v0).toNat + cy
        (⟨sg, wrReg vg vd (BitVec.ofNat 32 (sum % pow32)), sum / pow32, wm, ptdm, lds, pds, bsig, false⟩, [])
    | .sWaitDscnt n =>
      match n with
      | 0 => (⟨sg, commitDs vg pds, cy, wm, ptdm, lds, [], bsig, false⟩, [])
      | _ + 1 => (⟨sg, vg, cy, wm, ptdm, lds, pds, bsig, false⟩, [])
    | .globalStoreB32 va vs =>
      match hasPendingVgpr pds va || hasPendingVgpr pds (va + 1) || hasPendingVgpr pds vs with
      | true => (⟨sg, vg, cy, wm, ptdm, lds, pds, bsig, true⟩, [⟨pc, .ub "unwaited_ds_vgpr"⟩])
      | false =>
        let addr := pair64 (rdReg vg va) (rdReg vg (va + 1))
        match writableDword4 mem0 addr with
        | false => (⟨sg, vg, cy, wm, ptdm, lds, pds, bsig, true⟩, [⟨pc, .ub "invalid_global_store"⟩])
        | true =>
          let w := rdReg vg vs
          (⟨sg, vg, cy, wm, ptdm, lds, pds, bsig, false⟩,
           [⟨pc, .memWrite (gByte addr) w⟩,
            ⟨pc, .memWrite (gByte (addr + 1)) w⟩,
            ⟨pc, .memWrite (gByte (addr + 2)) w⟩,
            ⟨pc, .memWrite (gByte (addr + 3)) w⟩])
    | .sEndpgm =>
      match ptdm.isEmpty && pds.isEmpty with
      | false => (⟨sg, vg, cy, wm, ptdm, lds, pds, bsig, true⟩, [⟨pc, .ub "undrained_async_at_exit"⟩])
      | true => (⟨sg, vg, cy, wm, ptdm, lds, pds, bsig, true⟩, [⟨pc, .exit⟩])

/-- Execute `ins` list starting at `pc`. -/
def runTdmList (L : Launch) (mem0 : Mem0) : Nat → TdmRegs → List TdmInst → TdmRegs × List ThreadEvent
  | _, st, [] => (st, [])
  | pc, st, i :: rest =>
    let (st1, ev1) := stepTdmInst L mem0 pc st i
    let (st2, ev2) := runTdmList L mem0 (pc + 1) st1 rest
    (st2, ev1 ++ ev2)

/-- Trace of thread `t` after executing the first `steps` (`0..32`) instructions of `execInsts`. -/
def execTrace (L : Launch) (mem0 : Mem0) (t steps : Nat) : List ThreadEvent :=
  (runTdmList L mem0 0 (initTdmRegs L t) (execInsts.take steps)).2

/-- Observable instruction checkpoints (`0, 19, 20, 22, 25, 31, 32`) of `probe_g1250_tdm`. -/
def validCheckpoint (s : Nat) : Prop :=
  s = 0 ∨ s = 19 ∨ s = 20 ∨ s = 22 ∨ s = 25 ∨ s = 31 ∨ s = 32

/-- Total counted events across threads `0 .. n - 1`. -/
def sumTraceLen (tr : Nat → List ThreadEvent) : Nat → Nat
  | 0 => 0
  | n + 1 => sumTraceLen tr n + (tr n).length

/-- Count of threads in `0 .. n - 1` with an issued `tdmLoad` not yet drained by `tdmWait 0`
(at checkpoint `s = 19`, trace length is `1`). -/
def countUndrainedTdm (tr : Nat → List ThreadEvent) : Nat → Nat
  | 0 => 0
  | n + 1 => countUndrainedTdm tr n + (if (tr n).length == 1 then 1 else 0)

/-- Exact 12-word (`48`-byte) CDNA5 TDM 2-D descriptor (`d[0..11]` at kernarg offsets `16..60`) for a
64-dword (`256`-byte) 1-D tile at LDS offset `0`, matching `tests/gpu/g1250_probe_host.cpp:164-177`:
- Group 0 (`d[0..3]`, `s[20:23]`): `d[0] = 1` (valid count), `d[1] = 0` (`lds_addr`),
  `d[2:3]` = 57-bit `baseSrc` | `(2 << 30)` (descriptor type `2`);
- Group 1 (`d[4..11]`, `s[24:31]`): `d[4] = 2 << 16` (`workgroup_mask = 0`, `data_size = 2` = 4 B),
  `d[5] = 64 << 16` (`tensor_dim0 = 64`), `d[6] = 1 << 16` (`tensor_dim1 = 1`),
  `d[7] = 64 << 16` (`tile_dim0 = 64`), `d[8] = 1` (`tile_dim1 = 1`),
  `d[9] = 64` (`tensor_dim0_stride = 64`), `d[10] = 0`, `d[11] = 0`. -/
def validTdmDesc64 (L : Launch) (baseSrc : Nat) : Prop :=
  L.kernargs 16 = some 1#32 ∧
  L.kernargs 20 = some 0#32 ∧
  tdmSrcPtrAt L 24 = some baseSrc ∧
  L.kernargs 32 = some 0x00020000#32 ∧
  validD4 0x00020000#32 ∧
  L.kernargs 36 = some 0x00400000#32 ∧
  L.kernargs 40 = some 0x00010000#32 ∧
  L.kernargs 44 = some 0x00400000#32 ∧
  L.kernargs 48 = some 1#32 ∧
  L.kernargs 52 = some 64#32 ∧
  L.kernargs 56 = some 0#32 ∧
  L.kernargs 60 = some 0#32

/-- Concrete 64-byte kernarg map constructed by `run_tdm(k, "probe_g1250_tdm", 64)` in
`tests/gpu/g1250_probe_host.cpp:164-179`. -/
def hostProbeKernargs (doutLo doutHi gaLo gaHi25 : BitVec 32) (off : Nat) : Option (BitVec 32) :=
  match off with
  | 0 => some doutLo
  | 4 => some doutHi
  | 16 => some 1#32
  | 20 => some 0#32
  | 24 => some gaLo
  | 28 => some ((gaHi25 &&& 0x01ffffff#32) ||| 0x80000000#32)
  | 32 => some 0x00020000#32
  | 36 => some 0x00400000#32
  | 40 => some 0x00010000#32
  | 44 => some 0x00400000#32
  | 48 => some 1#32
  | 52 => some 64#32
  | 56 => some 0#32
  | 60 => some 0#32
  | _ => some 0#32

/-- Valid launch geometry and host descriptor / pointer non-aliasing contract for `probe_g1250_tdm`:
- `64` work-items (`2` wave32s), `1` workgroup, non-cluster (`clusterWgs = 1`), `ldsBytes = 4096`;
- `out` pointer at kernarg `0` (`baseOut`), exact 12-word CDNA5 TDM descriptor `validTdmDesc64 L baseSrc`
  at kernargs `16..60`, and `disjointBytes baseOut 256 baseSrc 256`. -/
def validLaunch (L : Launch) : Prop :=
  L.blockThreads = 64 ∧ L.gridX = 1 ∧ L.gridY = 1 ∧ L.gridZ = 1 ∧
  L.clusterWgs = 1 ∧ L.ldsBytes = 4096 ∧
  ∃ baseOut baseSrc,
    ptr64At L 0 = some baseOut ∧
    validTdmDesc64 L baseSrc ∧
    baseOut % 4 = 0 ∧ baseSrc % 4 = 0 ∧
    baseOut + 256 ≤ pow32 * pow32 ∧
    baseSrc + 256 ≤ pow32 * pow32 ∧
    disjointBytes baseOut 256 baseSrc 256

/-- Host initial memory precondition: `src` (`[baseSrc, baseSrc + 256)`) holds initialized 4-byte
dwords and `out` (`[baseOut, baseOut + 256)`) is allocated across all 4 bytes per element. -/
def validMem0 (L : Launch) (mem0 : Mem0) : Prop :=
  ∀ baseOut baseSrc,
    ptr64At L 0 = some baseOut →
    tdmSrcPtrAt L 24 = some baseSrc →
    ∀ t < 64,
      (∃ vs, hasDword mem0 (baseSrc + 4 * t) vs) ∧
      allocDword mem0 (baseOut + 4 * t)

/-- Unsafe execution predicate for `probe_g1250_tdm`:
1. Any `.ub` trap from the instruction semantics (`GV-1250-MCAST`, unaligned/OOB TDM or LDS/global
   access, reading an unwaited `DScnt` VGPR, or exiting with undrained `TENSORcnt`/`DScnt`);
2. TDM↔LDS cross-wave data race (`ds_load_b32` reading LDS while some wave/thread has not completed
   `s_wait_tensorcnt 0`);
3. Thread exiting while `undrainedAsync ≠ 0`;
4. Cross-thread global write-write or write-read byte-level data race (including against TDM's
   `[srcBase, srcBase + sz)` read span!);
5. Projection mismatch (`projectToAsm ≠ asmProg`) or post-RA `gfx1250` assembly failure
   (`¬ AsmPathSafe asmProg launchCfg`). -/
def unsafeExec (L : Launch) (X : Execution) : Prop :=
  (∃ t < L.threads, ∃ ev ∈ X.tr t, ∃ r, ev.kind = .ub r) ∨
  (∃ t₁ < L.threads, ∃ t₂ < L.threads,
    (∃ e₁ ∈ X.tr t₁, ∃ off v, e₁.kind = .memRead (ldsByte off) v) ∧
    ¬ (∃ e₂ ∈ X.tr t₂, e₂.kind = .tdmWait 0)) ∨
  (∃ t < L.threads, (∃ ev ∈ X.tr t, ev.kind = .exit) ∧ X.undrainedAsync ≠ 0) ∨
  (∃ t₁ < L.threads, ∃ t₂ < L.threads, t₁ ≠ t₂ ∧
    ∃ e₁ ∈ X.tr t₁, ∃ e₂ ∈ X.tr t₂, ∃ a v₁,
      e₁.kind = .memWrite (gByte a) v₁ ∧
      ((∃ v₂, e₂.kind = .memWrite (gByte a) v₂) ∨
       (∃ s d sz, e₂.kind = .tdmLoad s d sz ∧ s ≤ a ∧ a < s + sz))) ∨
  projectToAsm ≠ asmProg ∨
  ¬ AsmPathSafe asmProg launchCfg

/-- Byte-accurate global-memory commit relation: written global byte locations `gByte a` hold
`some (some (v, a % 4))`; unwritten global byte locations preserve `mem0`. -/
def commitFinal (L : Launch) (mem0 : Mem0) (X : Execution) (mf : FinalMem) : Prop :=
  ∀ a,
    (∀ t < L.threads, ∀ v,
      (∃ ev ∈ X.tr t, ev.kind = .memWrite (gByte a) v) →
      mf (gByte a) = some (some (v, a % 4))) ∧
    ((∀ t < L.threads, ∀ v,
      ¬ ∃ ev ∈ X.tr t, ev.kind = .memWrite (gByte a) v) →
      mf (gByte a) = mem0 (gByte a))

/-- Instruction-level `KernelModel` of `probe_g1250_tdm`, including the hardware workgroup barrier
synchronization invariant (`(∃ t < L.threads, 3 ≤ len(tr t)) → ∀ t' < L.threads, 3 ≤ len(tr t')`). -/
def kernel (mem0_ref : Mem0) : KernelModel where
  name := "probe_g1250_tdm"
  validLaunch := fun L => validLaunch L ∧ validMem0 L mem0_ref
  consistent := fun L A mem0 X =>
    validLaunch L ∧
    validMem0 L mem0 ∧
    mem0 = mem0_ref ∧
    A = assumptions ∧
    X.undrainedAsync = countUndrainedTdm X.tr L.threads ∧
    X.size L = sumTraceLen X.tr L.threads ∧
    (∀ t < L.threads, ∃ s, validCheckpoint s ∧ X.tr t = execTrace L mem0 t s) ∧
    (∀ t, L.threads ≤ t → X.tr t = []) ∧
    ((∃ t < L.threads, 3 ≤ (X.tr t).length) → (∀ t' < L.threads, 3 ≤ (X.tr t').length))
  unsafe_ := unsafeExec
  le := fun X Y => ∀ t, List.IsPrefix (X.tr t) (Y.tr t)
  complete := fun L X =>
    X.undrainedAsync = 0 ∧ ∀ t < L.threads, ∃ ev ∈ X.tr t, ev.kind = .exit
  isFinal := commitFinal

/-- Functional postcondition over flat 64-bit byte-addressed memory:
every byte `k < 256` of `out` (`baseOut + k`) equals the initial byte `mem0 (gByte (baseSrc + k))`,
and every byte `k < 256` of `src` (`baseSrc + k`) is preserved unchanged. -/
def Post (L : Launch) (mem0 : Mem0) (mf : FinalMem) : Prop :=
  ∀ baseOut baseSrc,
    ptr64At L 0 = some baseOut →
    tdmSrcPtrAt L 24 = some baseSrc →
    (∀ k < 256, mf (gByte (baseOut + k)) = mem0 (gByte (baseSrc + k))) ∧
    (∀ k < 256, mf (gByte (baseSrc + k)) = mem0 (gByte (baseSrc + k)))

end AMDGPU.ProbeG1250Tdm
