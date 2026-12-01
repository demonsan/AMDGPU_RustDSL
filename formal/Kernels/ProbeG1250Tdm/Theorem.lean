-- SPDX-License-Identifier: Apache-2.0
import Kernels.ProbeG1250Tdm.Spec
import Lemmas.LifetimeSound

set_option maxRecDepth 200000
set_option maxHeartbeats 2000000

/-!
# End-to-end 4-property `Correct` proof for `probe_g1250_tdm` (+ 2-slot TDM ring `ProtoSafe`)

Symbolically executes all `32` `gfx1250` instructions of `execBlocks`, proves `projectToAsm = asmProg`,
`AsmPathSafe asmProg launchCfg`, and `ProtoSafe tdmRingProto`, proves TDM→LDS→VGPR→Global transfer
and 64-bit carry-chain address arithmetic, and establishes `Correct` (`safe`, `progress` including
collective workgroup barrier release, `terminates`, `result`, `realizable_result`, `exits`) over
flat byte-addressed global memory with explicit non-aliasing.
-/

namespace AMDGPU.ProbeG1250Tdm

open AMDGPU

private def asmWitness : List AsmState := [
  { tdmOut := 0, asyncOut := 0, pendingSmem := [], sccFromCmp := false, justSetMode := false,
    justCmpx := false, justIdle := false, clauseRem := 0, clauseCat := 0, mode := (some 0),
    msb0 := (some 0), msb1 := (some 0), msb2 := (some 0), msb3 := (some 0),
    vaItems := [], vmItems := [] },
  { tdmOut := 0, asyncOut := 0, pendingSmem := [], sccFromCmp := false, justSetMode := false,
    justCmpx := false, justIdle := false, clauseRem := 0, clauseCat := 0, mode := (some 0),
    msb0 := (some 0), msb1 := (some 0), msb2 := (some 0), msb3 := (some 0),
    vaItems := [], vmItems := [{ memClass := 0, same := 0, ctr := 0, cy := 0, src := [(vsp 0 0)] }] }
]

theorem ledger_audited : Assumption.summary assumptions = expectedLedger := rfl

theorem exec_projects_to_asmProg : projectToAsm = asmProg := rfl

theorem asm_lifetime_safe : AsmPathSafe asmProg launchCfg :=
  checkAsmWitness_sound (witness := asmWitness) rfl

theorem tdmRing_shared_lifetime_safe : ProtoSafe tdmRingProto :=
  checkProtoBool_sound rfl

private def ldsReadEvs (pc off : Nat) (w : BitVec 32) : List ThreadEvent :=
  [⟨pc, .memRead (ldsByte off) w⟩,
   ⟨pc, .memRead (ldsByte (off + 1)) w⟩,
   ⟨pc, .memRead (ldsByte (off + 2)) w⟩,
   ⟨pc, .memRead (ldsByte (off + 3)) w⟩]

private def writeEvs (pc addr : Nat) (w : BitVec 32) : List ThreadEvent :=
  [⟨pc, .memWrite (gByte addr) w⟩,
   ⟨pc, .memWrite (gByte (addr + 1)) w⟩,
   ⟨pc, .memWrite (gByte (addr + 2)) w⟩,
   ⟨pc, .memWrite (gByte (addr + 3)) w⟩]

private theorem pow2_10 : (2 ^ 10 : Nat) = 1024 := by decide
private theorem pow2_2 : (2 ^ 2 : Nat) = 4 := by decide

private theorem lt_pow32_of_lt_1024 {x : Nat} (hx : x < 1024) : x < pow32 := by
  have h10 : x < 2 ^ 10 := by rw [pow2_10]; exact hx
  exact Nat.lt_of_lt_of_le h10 pow10_le_pow32

private theorem and_0x3ff_mod64 (t : Nat) :
    (BitVec.ofNat 32 (t % 64) &&& 0x3ff#32) = BitVec.ofNat 32 (t % 64) := by
  apply BitVec.eq_of_toNat_eq
  have hlt32 : t % 64 < pow32 := lt_pow32_of_lt_1024 (by omega)
  have hlt10 : t % 64 < 2 ^ 10 := by rw [pow2_10]; omega
  have h3ff : (0x3ff#32).toNat = 2 ^ 10 - 1 := by decide
  rw [BitVec.toNat_and, bitvec32_toNat_ofNat, Nat.mod_eq_of_lt hlt32, h3ff,
      Nat.and_two_pow_sub_one_eq_mod, Nat.mod_eq_of_lt hlt10]

private theorem validD4_mask_zero {d4 : BitVec 32} (hd4 : validD4 d4) :
    (d4 &&& 0xffff#32) = 0#32 := by
  rcases hd4 with rfl | rfl | rfl | rfl <;> decide

private theorem pair64_carry_add {lo hi : BitVec 32} {base byteOff : Nat}
    (hbase : pow32 * hi.toNat + lo.toNat = base)
    (hfit : base + byteOff < pow32 * pow32) :
    let sum0 := lo.toNat + byteOff
    let vLo := BitVec.ofNat 32 (sum0 % pow32)
    let carry := sum0 / pow32
    let sum1 := hi.toNat + carry
    let vHi := BitVec.ofNat 32 (sum1 % pow32)
    pair64 vLo vHi = base + byteOff := by
  dsimp only [pair64]
  have hdivmod : pow32 * ((lo.toNat + byteOff) / pow32) + (lo.toNat + byteOff) % pow32 =
      lo.toNat + byteOff :=
    Nat.div_add_mod (lo.toNat + byteOff) pow32
  have hmod_lt : (lo.toNat + byteOff) % pow32 < pow32 := Nat.mod_lt _ pow32_pos
  have hsum1_lt : hi.toNat + (lo.toNat + byteOff) / pow32 < pow32 := by
    match Nat.lt_or_ge (hi.toNat + (lo.toNat + byteOff) / pow32) pow32 with
    | Or.inl h => exact h
    | Or.inr hge =>
      have hmul : pow32 * pow32 ≤ pow32 * (hi.toNat + (lo.toNat + byteOff) / pow32) :=
        Nat.mul_le_mul_left pow32 hge
      have hexp : pow32 * (hi.toNat + (lo.toNat + byteOff) / pow32) +
          (lo.toNat + byteOff) % pow32 = base + byteOff := by
        rw [Nat.mul_add, Nat.add_assoc, hdivmod, ← Nat.add_assoc, hbase]
      exfalso
      have hle : pow32 * pow32 ≤ base + byteOff := by
        calc pow32 * pow32 ≤ pow32 * (hi.toNat + (lo.toNat + byteOff) / pow32) := hmul
        _ ≤ pow32 * (hi.toNat + (lo.toNat + byteOff) / pow32) +
            (lo.toNat + byteOff) % pow32 := Nat.le_add_right _ _
        _ = base + byteOff := hexp
      exact Nat.not_le_of_gt hfit hle
  simp only [bitvec32_toNat_ofNat]
  have hm1 : (lo.toNat + byteOff) % pow32 % pow32 = (lo.toNat + byteOff) % pow32 :=
    Nat.mod_eq_of_lt hmod_lt
  have hm2 : (hi.toNat + (lo.toNat + byteOff) / pow32) % pow32 % pow32 =
      hi.toNat + (lo.toNat + byteOff) / pow32 := by
    rw [Nat.mod_eq_of_lt hsum1_lt, Nat.mod_eq_of_lt hsum1_lt]
  rw [hm1, hm2, Nat.mul_add, Nat.add_assoc, hdivmod, ← Nat.add_assoc, hbase]

private theorem writableDword4_of_allocDword {m : Mem0} {addr : Nat}
    (hal : addr % 4 = 0) (ha : allocDword m addr) :
    writableDword4 m addr = true := by
  have h0 := ha 0 (by omega)
  have h1 := ha 1 (by omega)
  have h2 := ha 2 (by omega)
  have h3 := ha 3 (by omega)
  simp only [Nat.add_zero] at h0
  simp [writableDword4, hal, h0, h1, h2, h3]

private theorem readLds_after_tdm_commit {mem0 lds0 : Mem0} {baseSrc t : Nat} {vs : BitVec 32}
    (ht : t < 64) (hdw : hasDword mem0 (baseSrc + 4 * t) vs) :
    readSpaceDword4 .lds (commitTdmCopy mem0 lds0 [(baseSrc, 0, 256)]) (4 * t) = some vs := by
  have h0 := hdw 0 (by omega)
  have h1 := hdw 1 (by omega)
  have h2 := hdw 2 (by omega)
  have h3 := hdw 3 (by omega)
  simp only [Nat.add_zero] at h0
  have hmod : ((4 * t) % 4 != 0) = false := by
    have : (4 * t) % 4 = 0 := by omega
    simp [this]
  have hc0 : commitTdmCopy mem0 lds0 [(baseSrc, 0, 256)] ⟨.lds, 0, 4 * t⟩ = some (some (vs, 0)) := by
    dsimp only [commitTdmCopy]
    have hb : decide (0 ≤ 4 * t ∧ 4 * t < 0 + 256) = true := decide_eq_true_eq.mpr (by omega)
    rw [hb]; simp only [Nat.sub_zero]
    exact h0
  have hc1 : commitTdmCopy mem0 lds0 [(baseSrc, 0, 256)] ⟨.lds, 0, 4 * t + 1⟩ = some (some (vs, 1)) := by
    dsimp only [commitTdmCopy]
    have hb : decide (0 ≤ 4 * t + 1 ∧ 4 * t + 1 < 0 + 256) = true := decide_eq_true_eq.mpr (by omega)
    rw [hb]; simp only [Nat.sub_zero]
    have ha : baseSrc + (4 * t + 1) = baseSrc + 4 * t + 1 := by omega
    rw [ha]; exact h1
  have hc2 : commitTdmCopy mem0 lds0 [(baseSrc, 0, 256)] ⟨.lds, 0, 4 * t + 2⟩ = some (some (vs, 2)) := by
    dsimp only [commitTdmCopy]
    have hb : decide (0 ≤ 4 * t + 2 ∧ 4 * t + 2 < 0 + 256) = true := decide_eq_true_eq.mpr (by omega)
    rw [hb]; simp only [Nat.sub_zero]
    have ha : baseSrc + (4 * t + 2) = baseSrc + 4 * t + 2 := by omega
    rw [ha]; exact h2
  have hc3 : commitTdmCopy mem0 lds0 [(baseSrc, 0, 256)] ⟨.lds, 0, 4 * t + 3⟩ = some (some (vs, 3)) := by
    dsimp only [commitTdmCopy]
    have hb : decide (0 ≤ 4 * t + 3 ∧ 4 * t + 3 < 0 + 256) = true := decide_eq_true_eq.mpr (by omega)
    rw [hb]; simp only [Nat.sub_zero]
    have ha : baseSrc + (4 * t + 3) = baseSrc + 4 * t + 3 := by omega
    rw [ha]; exact h3
  unfold readSpaceDword4
  rw [hmod, hc0, hc1, hc2, hc3]
  simp

private theorem runTdmList_append (L : Launch) (mem0 : Mem0) (pc : Nat) (st : TdmRegs)
    (xs ys : List TdmInst) :
    runTdmList L mem0 pc st (xs ++ ys) =
      let (st1, ev1) := runTdmList L mem0 pc st xs
      let (st2, ev2) := runTdmList L mem0 (pc + xs.length) st1 ys
      (st2, ev1 ++ ev2) := by
  induction xs generalizing pc st with
  | nil => simp [runTdmList]
  | cons x rest ih =>
    simp only [List.cons_append, runTdmList, List.length_cons]
    have hpc : pc + 1 + rest.length = pc + (rest.length + 1) := by omega
    rw [ih (pc + 1) (stepTdmInst L mem0 pc st x).1, hpc, List.append_assoc]

private theorem validLaunch_threads {L : Launch} (hv : validLaunch L) :
    L.threads = 64 ∧ L.clusterWgs = 1 ∧ L.ldsBytes = 4096 := by
  rcases hv with ⟨hbt, hgX, hgY, hgZ, hc, hlds, _⟩
  refine ⟨?_, hc, hlds⟩
  simp [Launch.threads, Launch.workgroups, hbt, hgX, hgY, hgZ]

/-- Symbolic execution of the 18-instruction preload prefix (`pc = 0..17`) of `execInsts`,
decoding all 12 CDNA5 TDM descriptor words (`s[20..31]`) preloaded from kernargs `16..60`. -/
private theorem exec_setup_18 {L : Launch} {mem0 : Mem0} {t baseOut baseSrc : Nat}
    (hpO : ptr64At L 0 = some baseOut)
    (hdesc : validTdmDesc64 L baseSrc) :
    ∃ sg18 cy18 wm18 lds18,
      runTdmList L mem0 0 (initTdmRegs L t) (execInsts.take 18) =
        (⟨sg18,
          [BitVec.ofNat 32 (t % 64), 0#32, 0#32, 0#32, 0#32, 0#32, 0#32, 0#32,
           0#32, 0#32, 0#32, 0#32, 0#32, 0#32, 0#32, 0#32],
          cy18, wm18, [], lds18, [], false, false⟩, []) ∧
      rdReg sg18 20 = 1#32 ∧
      (rdReg sg18 21).toNat = 0 ∧
      ((rdReg sg18 23 >>> 30) == 2#32) = true ∧
      ((rdReg sg18 23 &&& 0x3e000000#32) == 0#32) = true ∧
      pair64 (rdReg sg18 22) (rdReg sg18 23 &&& 0x01ffffff#32) = baseSrc ∧
      rdReg sg18 24 = 0x00020000#32 ∧
      rdReg sg18 25 = 0x00400000#32 ∧
      rdReg sg18 26 = 0x00010000#32 ∧
      rdReg sg18 27 = 0x00400000#32 ∧
      rdReg sg18 28 = 1#32 ∧
      rdReg sg18 29 = 64#32 ∧
      rdReg sg18 30 = 0#32 ∧
      rdReg sg18 31 = 0#32 ∧
      pow32 * (rdReg sg18 19).toNat + (rdReg sg18 18).toNat = baseOut := by
  rcases hdesc with ⟨hk16, hk20, hpS, hk32, _hd4, hk36, hk40, hk44, hk48, hk52, hk56, hk60⟩
  unfold ptr64At at hpO
  unfold tdmSrcPtrAt at hpS
  cases hk0 : L.kernargs 0 <;> cases hk4 : L.kernargs 4 <;> rw [hk0, hk4] at hpO <;> try contradiction
  cases hk24 : L.kernargs 24 <;> cases hk28 : L.kernargs 28 <;> rw [hk24, hk28] at hpS <;> try contradiction
  rename_i sLo sHi
  dsimp only at hpS
  cases htype : (((sHi >>> 30) == 2#32) && ((sHi &&& 0x3e000000#32) == 0#32)) <;>
    rw [htype] at hpS <;> try contradiction
  have ⟨htype1, htype2⟩ := Bool.and_eq_true_iff.mp htype
  injection hpO with hOeq
  injection hpS with hSeq
  unfold initTdmRegs
  rw [hk0, hk4, hk16, hk20, hk24, hk28, hk32, hk36, hk40, hk44, hk48, hk52, hk56, hk60]
  dsimp only [Option.getD, execInsts, execBlocks, List.map, List.foldr, List.append, List.take,
    runTdmList, stepTdmInst, rdReg, wrReg, List.set]
  exact ⟨_, _, _, _, rfl, rfl, rfl, htype1, htype2, hSeq, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, hOeq⟩

/-- Symbolic execution of one `global_store_b32` instruction in `TdmInst` with opaque address/data variables. -/
private theorem run_globalStoreB32_tdm_one {L : Launch} {mem0 lds0 : Mem0} {pc va vs addr : Nat} {w : BitVec 32}
    {sg vg : List (BitVec 32)} {cy : Nat} {wm bsig : Bool}
    (haddr : pair64 (rdReg vg va) (rdReg vg (va + 1)) = addr)
    (hwr : writableDword4 mem0 addr = true)
    (hval : rdReg vg vs = w) :
    runTdmList L mem0 pc ⟨sg, vg, cy, wm, [], lds0, [], bsig, false⟩ [.globalStoreB32 va vs] =
      (⟨sg, vg, cy, wm, [], lds0, [], bsig, false⟩, writeEvs pc addr w) := by
  dsimp only [runTdmList, stepTdmInst, hasPendingVgpr, List.any, Bool.or, List.append_nil]
  rw [haddr, hwr, hval]
  rfl

/-- Closed-form characterization of `execTrace L mem0 t s` across all 7 checkpoints
`s ∈ {0, 19, 20, 22, 25, 31, 32}` derived from stepping the 32-instruction `TdmInst` machine. -/
private theorem execTrace_at_checkpoints {L : Launch} {mem0 : Mem0}
    {t baseOut baseSrc : Nat} {vs : BitVec 32}
    (ht : t < 64)
    (hcw : L.clusterWgs = 1) (hlds : L.ldsBytes = 4096)
    (hpO : ptr64At L 0 = some baseOut)
    (hdesc : validTdmDesc64 L baseSrc)
    (halO : baseOut % 4 = 0) (halS : baseSrc % 4 = 0)
    (hfitO : baseOut + 256 ≤ pow32 * pow32)
    (hdwS : hasDword mem0 (baseSrc + 4 * t) vs)
    (hallocO : allocDword mem0 (baseOut + 4 * t)) :
    execTrace L mem0 t 0 = [] ∧
    execTrace L mem0 t 19 = [⟨18, .tdmLoad baseSrc 0 256⟩] ∧
    execTrace L mem0 t 20 = [⟨18, .tdmLoad baseSrc 0 256⟩, ⟨19, .tdmWait 0⟩] ∧
    execTrace L mem0 t 22 =
      [⟨18, .tdmLoad baseSrc 0 256⟩, ⟨19, .tdmWait 0⟩, ⟨21, .barrier (-1)⟩] ∧
    execTrace L mem0 t 25 =
      [⟨18, .tdmLoad baseSrc 0 256⟩, ⟨19, .tdmWait 0⟩, ⟨21, .barrier (-1)⟩] ++
      ldsReadEvs 24 (4 * t) vs ∧
    execTrace L mem0 t 31 =
      [⟨18, .tdmLoad baseSrc 0 256⟩, ⟨19, .tdmWait 0⟩, ⟨21, .barrier (-1)⟩] ++
      ldsReadEvs 24 (4 * t) vs ++ writeEvs 30 (baseOut + 4 * t) vs ∧
    execTrace L mem0 t 32 =
      [⟨18, .tdmLoad baseSrc 0 256⟩, ⟨19, .tdmWait 0⟩, ⟨21, .barrier (-1)⟩] ++
      ldsReadEvs 24 (4 * t) vs ++ writeEvs 30 (baseOut + 4 * t) vs ++ [⟨31, .exit⟩] := by
  rcases exec_setup_18 (mem0 := mem0) (t := t) hpO hdesc with
    ⟨sg18, cy18, wm18, lds18, hr18,
     hs20, hs21, hs23_sh, hs23_res, hs22_23, hs24, hs25, hs26, hs27, hs28, hs29, hs30, hs31, hs18_19⟩
  have hsrc_mod : (baseSrc % 4 != 0) = false := by simp [halS]
  have hand := and_0x3ff_mod64 t
  have ht_mod : t % 64 = t := Nat.mod_eq_of_lt ht
  have ht32 : t < pow32 := lt_pow32_of_lt_1024 (by omega)
  have h4t32 : 4 * t < pow32 := lt_pow32_of_lt_1024 (by omega)
  have hv2_shl : ((BitVec.ofNat 32 t).toNat * 4) % pow32 = 4 * t := by
    rw [bitvec32_toNat_ofNat, Nat.mod_eq_of_lt ht32]
    have hm : t * 4 = 4 * t := by omega
    rw [hm, Nat.mod_eq_of_lt h4t32]
  have hv2_nat : (BitVec.ofNat 32 (4 * t)).toNat = 4 * t := by
    rw [bitvec32_toNat_ofNat, Nat.mod_eq_of_lt h4t32]
  have h4t_bound : 4 * t < 256 := by
    clear hfitO hs18_19 hs22_23 ht32 h4t32 hv2_shl hv2_nat
    omega
  have hlds_oob : decide (4 * t + 4 > L.ldsBytes) = false := by
    clear hfitO hs18_19 hs22_23 ht32 h4t32 hv2_shl hv2_nat
    exact decide_eq_false_iff_not.mpr (by omega)
  have hlds_rd := readLds_after_tdm_commit (lds0 := lds18) ht hdwS
  have hout_addr := pair64_carry_add hs18_19
    (Nat.lt_of_lt_of_le (Nat.add_lt_add_left h4t_bound baseOut) hfitO)
  have hwrO := writableDword4_of_allocDword (by clear hfitO hs18_19 hs22_23 ht32 h4t32 hv2_shl hv2_nat; omega) hallocO
  have htake19 : execInsts.take 19 = execInsts.take 18 ++ [.tensorLoadToLds 20 24] := rfl
  have htake20 : execInsts.take 20 = execInsts.take 19 ++ [.sWaitTensorcnt 0] := rfl
  have htake22 : execInsts.take 22 = execInsts.take 19 ++
      [.sWaitTensorcnt 0, .sBarrierSignal (-1), .sBarrierWait (-1)] := rfl
  have htake25 : execInsts.take 25 = execInsts.take 22 ++
      [.vAndImmB32 1 0x3ff#32 0, .vLshlRevImmB32 2 2 1, .dsLoadB32 1 2] := rfl
  have htake30 : execInsts.take 30 = execInsts.take 25 ++
      [.vMovFromSgpr 4 18, .vMovFromSgpr 5 19, .vAddCoU32 6 4 2, .vAddCoCiZeroU32 7 5,
       .sWaitDscnt 0] := rfl
  have htake31 : execInsts.take 31 = execInsts.take 30 ++ [.globalStoreB32 6 1] := rfl
  have htake32 : execInsts.take 32 = execInsts.take 31 ++ [.sEndpgm] := rfl
  have hlen18 : (execInsts.take 18).length = 18 := rfl
  have hlen19 : (execInsts.take 19).length = 19 := rfl
  have hlen22 : (execInsts.take 22).length = 22 := rfl
  have hlen25 : (execInsts.take 25).length = 25 := rfl
  have hlen30 : (execInsts.take 30).length = 30 := rfl
  have hlen31 : (execInsts.take 31).length = 31 := rfl
  have htdm_bounds : decide (0 + 256 > L.ldsBytes) = false := by
    clear hfitO hs18_19 hs22_23 ht32 h4t32 hv2_shl hv2_nat hout_addr
    exact decide_eq_false_iff_not.mpr (by omega)
  have hcw_beq : (L.clusterWgs == 1) = true := by simp [hcw]
  have hout_explicit :
      pair64 (BitVec.ofNat 32 (((rdReg sg18 18).toNat + 4 * t) % pow32))
             (BitVec.ofNat 32 (((rdReg sg18 19).toNat + ((rdReg sg18 18).toNat + 4 * t) / pow32) % pow32)) =
        baseOut + 4 * t := hout_addr
  have hbytes_eq : (0x00400000#32 >>> 16).toNat * (1#32 &&& 0xffff#32).toNat *
      (2 ^ (((0x00020000#32 >>> 16) &&& 3#32).toNat)) = 256 := by decide
  have hmcast_eq : ((0x00020000#32 &&& 0xffff#32) != 0#32) = false := by decide
  have hdesc_ok :
      (!(1#32 == 1#32 && true && true) ||
        (0x00020000#32 >>> 18 != 0#32) ||
        (65536 * (0x00010000#32 &&& 0xffff#32).toNat + (0x00400000#32 >>> 16).toNat != 64) ||
        (65536 * (0x00400000#32 &&& 0xffff#32).toNat + (0x00010000#32 >>> 16).toNat != 1) ||
        ((0x00400000#32 >>> 16).toNat != 64) ||
        ((1#32 &&& 0xffff#32).toNat != 1) ||
        ((64#32).toNat != 64) ||
        (0#32 != 0#32) ||
        (0#32 != 0#32)) = false := by decide
  have hr19_full : runTdmList L mem0 0 (initTdmRegs L t) (execInsts.take 19) =
      (⟨sg18,
        [BitVec.ofNat 32 (t % 64), 0#32, 0#32, 0#32, 0#32, 0#32, 0#32, 0#32,
         0#32, 0#32, 0#32, 0#32, 0#32, 0#32, 0#32, 0#32],
        cy18, wm18, [(baseSrc, 0, 256)], lds18, [], false, false⟩,
       [⟨18, .tdmLoad baseSrc 0 256⟩]) := by
    rw [htake19, runTdmList_append, hlen18, hr18]
    dsimp only [runTdmList, stepTdmInst, List.nil_append]
    simp only [Nat.reduceAdd]
    rw [hs20, hs21, hs23_sh, hs23_res, hs22_23, hs24, hs25, hs26, hs27, hs28, hs29, hs30, hs31,
        hcw_beq, hmcast_eq, hdesc_ok, hbytes_eq, htdm_bounds, hsrc_mod]
    rfl
  have hr19 : (runTdmList L mem0 0 (initTdmRegs L t) (execInsts.take 19)).2 =
      [⟨18, .tdmLoad baseSrc 0 256⟩] := congrArg Prod.snd hr19_full
  have hr20 : (runTdmList L mem0 0 (initTdmRegs L t) (execInsts.take 20)).2 =
      [⟨18, .tdmLoad baseSrc 0 256⟩, ⟨19, .tdmWait 0⟩] := by
    rw [htake20, runTdmList_append, hlen19, hr19_full]
    rfl
  have hr22 : runTdmList L mem0 0 (initTdmRegs L t) (execInsts.take 22) =
      (⟨sg18,
        [BitVec.ofNat 32 (t % 64), 0#32, 0#32, 0#32, 0#32, 0#32, 0#32, 0#32,
         0#32, 0#32, 0#32, 0#32, 0#32, 0#32, 0#32, 0#32],
        cy18, wm18, [], commitTdmCopy mem0 lds18 [(baseSrc, 0, 256)], [], false, false⟩,
       [⟨18, .tdmLoad baseSrc 0 256⟩, ⟨19, .tdmWait 0⟩, ⟨21, .barrier (-1)⟩]) := by
    rw [htake22, runTdmList_append, hlen19, hr19_full]
    rfl
  have hr25 : runTdmList L mem0 0 (initTdmRegs L t) (execInsts.take 25) =
      (⟨sg18,
        [BitVec.ofNat 32 (t % 64), BitVec.ofNat 32 t, BitVec.ofNat 32 (4 * t), 0#32,
         0#32, 0#32, 0#32, 0#32, 0#32, 0#32, 0#32, 0#32, 0#32, 0#32, 0#32, 0#32],
        cy18, wm18, [], commitTdmCopy mem0 lds18 [(baseSrc, 0, 256)], [(1, vs)], false, false⟩,
       [⟨18, .tdmLoad baseSrc 0 256⟩, ⟨19, .tdmWait 0⟩, ⟨21, .barrier (-1)⟩] ++
         ldsReadEvs 24 (4 * t) vs) := by
    rw [htake25, runTdmList_append, hlen22, hr22]
    dsimp only [runTdmList, stepTdmInst, Bool.and, Bool.or, Nat.beq, hasPendingVgpr, List.any,
      rdReg, wrReg, List.set, List.nil_append, List.append_nil]
    simp only [hand]
    simp only [ht_mod, pow2_2, hv2_shl, hv2_nat, hlds_oob, hlds_rd, ldsReadEvs, List.append_nil]
  have hr30 : runTdmList L mem0 0 (initTdmRegs L t) (execInsts.take 30) =
      (⟨sg18,
        [BitVec.ofNat 32 (t % 64), vs, BitVec.ofNat 32 (4 * t), 0#32,
         rdReg sg18 18, rdReg sg18 19,
         BitVec.ofNat 32 (((rdReg sg18 18).toNat + 4 * t) % pow32),
         BitVec.ofNat 32 (((rdReg sg18 19).toNat + ((rdReg sg18 18).toNat + 4 * t) / pow32) % pow32),
         0#32, 0#32, 0#32, 0#32, 0#32, 0#32, 0#32, 0#32],
        ((rdReg sg18 19).toNat + ((rdReg sg18 18).toNat + 4 * t) / pow32) / pow32,
        wm18, [], commitTdmCopy mem0 lds18 [(baseSrc, 0, 256)], [], false, false⟩,
       [⟨18, .tdmLoad baseSrc 0 256⟩, ⟨19, .tdmWait 0⟩, ⟨21, .barrier (-1)⟩] ++
         ldsReadEvs 24 (4 * t) vs) := by
    rw [htake30, runTdmList_append, hlen25, hr25]
    dsimp only [runTdmList, stepTdmInst, commitDs, Bool.and, Bool.or, Nat.beq, hasPendingVgpr, List.any,
      rdReg, wrReg, List.set]
    simp only [hv2_nat, List.append_nil]
  have hr31 : runTdmList L mem0 0 (initTdmRegs L t) (execInsts.take 31) =
      (⟨sg18,
        [BitVec.ofNat 32 (t % 64), vs, BitVec.ofNat 32 (4 * t), 0#32,
         rdReg sg18 18, rdReg sg18 19,
         BitVec.ofNat 32 (((rdReg sg18 18).toNat + 4 * t) % pow32),
         BitVec.ofNat 32 (((rdReg sg18 19).toNat + ((rdReg sg18 18).toNat + 4 * t) / pow32) % pow32),
         0#32, 0#32, 0#32, 0#32, 0#32, 0#32, 0#32, 0#32],
        ((rdReg sg18 19).toNat + ((rdReg sg18 18).toNat + 4 * t) / pow32) / pow32,
        wm18, [], commitTdmCopy mem0 lds18 [(baseSrc, 0, 256)], [], false, false⟩,
       [⟨18, .tdmLoad baseSrc 0 256⟩, ⟨19, .tdmWait 0⟩, ⟨21, .barrier (-1)⟩] ++
         ldsReadEvs 24 (4 * t) vs ++ writeEvs 30 (baseOut + 4 * t) vs) := by
    rw [htake31, runTdmList_append, hlen30, hr30]
    dsimp only []
    let vg30 : List (BitVec 32) :=
      [BitVec.ofNat 32 (t % 64), vs, BitVec.ofNat 32 (4 * t), 0#32,
       rdReg sg18 18, rdReg sg18 19,
       BitVec.ofNat 32 (((rdReg sg18 18).toNat + 4 * t) % pow32),
       BitVec.ofNat 32 (((rdReg sg18 19).toNat + ((rdReg sg18 18).toNat + 4 * t) / pow32) % pow32),
       0#32, 0#32, 0#32, 0#32, 0#32, 0#32, 0#32, 0#32]
    rw [run_globalStoreB32_tdm_one (vg := vg30) (va := 6) (vs := 1) hout_explicit hwrO rfl]
    rfl
  have hr32 : (runTdmList L mem0 0 (initTdmRegs L t) (execInsts.take 32)).2 =
      [⟨18, .tdmLoad baseSrc 0 256⟩, ⟨19, .tdmWait 0⟩, ⟨21, .barrier (-1)⟩] ++
        ldsReadEvs 24 (4 * t) vs ++ writeEvs 30 (baseOut + 4 * t) vs ++ [⟨31, .exit⟩] := by
    rw [htake32, runTdmList_append, hlen31, hr31]
    dsimp only [runTdmList, stepTdmInst, List.isEmpty, Bool.and, List.append_nil]
    rfl
  exact ⟨rfl, hr19, hr20, congrArg Prod.snd hr22, congrArg Prod.snd hr25, congrArg Prod.snd hr31, hr32⟩

private def nextCheckpoint : Nat → Nat
  | 0 => 19
  | 19 => 20
  | 20 => 22
  | 22 => 25
  | 25 => 31
  | _ => 32

private theorem mem_ldsReadEvs {pc off : Nat} {w : BitVec 32} {ev : ThreadEvent}
    (h : ev ∈ ldsReadEvs pc off w) :
    ∃ b < 4, ev = ⟨pc, .memRead (ldsByte (off + b)) w⟩ := by
  simp only [ldsReadEvs, List.mem_cons, List.not_mem_nil, or_false] at h
  rcases h with rfl | rfl | rfl | rfl
  · exact ⟨0, by omega, by simp⟩
  · exact ⟨1, by omega, rfl⟩
  · exact ⟨2, by omega, rfl⟩
  · exact ⟨3, by omega, rfl⟩

private theorem mem_writeEvs {pc addr : Nat} {w : BitVec 32} {ev : ThreadEvent}
    (h : ev ∈ writeEvs pc addr w) :
    ∃ b < 4, ev = ⟨pc, .memWrite (gByte (addr + b)) w⟩ := by
  simp only [writeEvs, List.mem_cons, List.not_mem_nil, or_false] at h
  rcases h with rfl | rfl | rfl | rfl
  · exact ⟨0, by omega, by simp⟩
  · exact ⟨1, by omega, rfl⟩
  · exact ⟨2, by omega, rfl⟩
  · exact ⟨3, by omega, rfl⟩

private theorem checkpoint_tdm_inv {L : Launch} {mem0 : Mem0}
    {t s baseOut baseSrc : Nat} {vs : BitVec 32}
    (hcp : validCheckpoint s)
    (hcf : execTrace L mem0 t 0 = [] ∧
      execTrace L mem0 t 19 = [⟨18, .tdmLoad baseSrc 0 256⟩] ∧
      execTrace L mem0 t 20 = [⟨18, .tdmLoad baseSrc 0 256⟩, ⟨19, .tdmWait 0⟩] ∧
      execTrace L mem0 t 22 =
        [⟨18, .tdmLoad baseSrc 0 256⟩, ⟨19, .tdmWait 0⟩, ⟨21, .barrier (-1)⟩] ∧
      execTrace L mem0 t 25 =
        [⟨18, .tdmLoad baseSrc 0 256⟩, ⟨19, .tdmWait 0⟩, ⟨21, .barrier (-1)⟩] ++
        ldsReadEvs 24 (4 * t) vs ∧
      execTrace L mem0 t 31 =
        [⟨18, .tdmLoad baseSrc 0 256⟩, ⟨19, .tdmWait 0⟩, ⟨21, .barrier (-1)⟩] ++
        ldsReadEvs 24 (4 * t) vs ++ writeEvs 30 (baseOut + 4 * t) vs ∧
      execTrace L mem0 t 32 =
        [⟨18, .tdmLoad baseSrc 0 256⟩, ⟨19, .tdmWait 0⟩, ⟨21, .barrier (-1)⟩] ++
        ldsReadEvs 24 (4 * t) vs ++ writeEvs 30 (baseOut + 4 * t) vs ++ [⟨31, .exit⟩]) :
    (execTrace L mem0 t s).length ≤ 12 ∧
    ((execTrace L mem0 t s).length = 2 ↔ s = 20) ∧
    (2 ≤ (execTrace L mem0 t s).length → ∃ ev ∈ execTrace L mem0 t s, ev.kind = .tdmWait 0) ∧
    (∀ ev ∈ execTrace L mem0 t s, ∀ r, ev.kind ≠ .ub r) ∧
    (∀ ev ∈ execTrace L mem0 t s, ∀ off v, ev.kind = .memRead (ldsByte off) v →
      3 ≤ (execTrace L mem0 t s).length) ∧
    (∀ ev ∈ execTrace L mem0 t s, ∀ a v, ev.kind = .memWrite (gByte a) v →
      ∃ b < 4, a = baseOut + 4 * t + b ∧ v = vs) ∧
    (∀ ev ∈ execTrace L mem0 t s, ∀ src dst sz, ev.kind = .tdmLoad src dst sz →
      src = baseSrc ∧ dst = 0 ∧ sz = 256) ∧
    ((∃ ev ∈ execTrace L mem0 t s, ev.kind = .exit) ↔ s = 32) ∧
    ((execTrace L mem0 t s).length = 12 ↔ s = 32) := by
  rcases hcf with ⟨he0, he19, he20, he22, he25, he31, he32⟩
  rcases hcp with rfl | rfl | rfl | rfl | rfl | rfl | rfl
  · rw [he0]; simp
  · rw [he19]
    refine ⟨by simp, by simp, by intro h; simp at h, ?_, ?_, ?_, ?_, ?_, by simp⟩
    · intro ev hev r; simp at hev; subst hev; simp
    · intro ev hev _ _ hr; simp at hev; subst hev; simp at hr
    · intro ev hev _ _ hw; simp at hev; subst hev; simp at hw
    · intro ev hev _ _ _ hl; simp at hev; subst hev; simp at hl; exact ⟨hl.1.symm, hl.2.1.symm, hl.2.2.symm⟩
    · constructor
      · rintro ⟨ev, hev, hx⟩; simp at hev; subst hev; simp at hx
      · intro h; omega
  · rw [he20]
    refine ⟨by simp, by simp, ?_, ?_, ?_, ?_, ?_, ?_, by simp⟩
    · intro _; exact ⟨⟨19, .tdmWait 0⟩, by simp, rfl⟩
    · intro ev hev r; simp at hev; rcases hev with rfl | rfl <;> simp
    · intro ev hev _ _ hr; simp at hev; rcases hev with rfl | rfl <;> simp at hr
    · intro ev hev _ _ hw; simp at hev; rcases hev with rfl | rfl <;> simp at hw
    · intro ev hev _ _ _ hl
      simp at hev; rcases hev with rfl | rfl <;> simp at hl
      exact ⟨hl.1.symm, hl.2.1.symm, hl.2.2.symm⟩
    · constructor
      · rintro ⟨ev, hev, hx⟩; simp at hev; rcases hev with rfl | rfl <;> simp at hx
      · intro h; omega
  · rw [he22]
    refine ⟨by simp, by simp, ?_, ?_, ?_, ?_, ?_, ?_, by simp⟩
    · intro _; exact ⟨⟨19, .tdmWait 0⟩, by simp, rfl⟩
    · intro ev hev r; simp at hev; rcases hev with rfl | rfl | rfl <;> simp
    · intro _ _ _ _ _; simp
    · intro ev hev _ _ hw; simp at hev; rcases hev with rfl | rfl | rfl <;> simp at hw
    · intro ev hev _ _ _ hl
      simp at hev; rcases hev with rfl | rfl | rfl <;> simp at hl
      exact ⟨hl.1.symm, hl.2.1.symm, hl.2.2.symm⟩
    · constructor
      · rintro ⟨ev, hev, hx⟩; simp at hev; rcases hev with rfl | rfl | rfl <;> simp at hx
      · intro h; omega
  · rw [he25]
    refine ⟨by simp [ldsReadEvs], by simp [ldsReadEvs], ?_, ?_, ?_, ?_, ?_, ?_, by simp [ldsReadEvs]⟩
    · intro _; exact ⟨⟨19, .tdmWait 0⟩, by simp, rfl⟩
    · intro ev hev r
      rcases List.mem_append.mp hev with hp | hl
      · simp at hp; rcases hp with rfl | rfl | rfl <;> simp
      · rcases mem_ldsReadEvs hl with ⟨_, _, rfl⟩; simp
    · intro _ _ _ _ _; simp [ldsReadEvs]
    · intro ev hev _ _ hw
      rcases List.mem_append.mp hev with hp | hl
      · simp at hp; rcases hp with rfl | rfl | rfl <;> simp at hw
      · rcases mem_ldsReadEvs hl with ⟨_, _, rfl⟩; simp at hw
    · intro ev hev _ _ _ hload
      rcases List.mem_append.mp hev with hp | hl
      · simp at hp; rcases hp with rfl | rfl | rfl <;> simp at hload
        exact ⟨hload.1.symm, hload.2.1.symm, hload.2.2.symm⟩
      · rcases mem_ldsReadEvs hl with ⟨_, _, rfl⟩; simp at hload
    · constructor
      · rintro ⟨ev, hev, hx⟩
        rcases List.mem_append.mp hev with hp | hl
        · simp at hp; rcases hp with rfl | rfl | rfl <;> simp at hx
        · rcases mem_ldsReadEvs hl with ⟨_, _, rfl⟩; simp at hx
      · intro h; omega
  · rw [he31]
    refine ⟨by simp [ldsReadEvs, writeEvs], by simp [ldsReadEvs, writeEvs], ?_, ?_, ?_, ?_, ?_, ?_, by simp [ldsReadEvs, writeEvs]⟩
    · intro _; exact ⟨⟨19, .tdmWait 0⟩, by simp, rfl⟩
    · intro ev hev r
      rcases List.mem_append.mp hev with h12 | hw
      · rcases List.mem_append.mp h12 with hp | hl
        · simp at hp; rcases hp with rfl | rfl | rfl <;> simp
        · rcases mem_ldsReadEvs hl with ⟨_, _, rfl⟩; simp
      · rcases mem_writeEvs hw with ⟨_, _, rfl⟩; simp
    · intro _ _ _ _ _; simp [ldsReadEvs, writeEvs]
    · intro ev hev a v hweq
      rcases List.mem_append.mp hev with h12 | hw
      · rcases List.mem_append.mp h12 with hp | hl
        · simp at hp; rcases hp with rfl | rfl | rfl <;> simp at hweq
        · rcases mem_ldsReadEvs hl with ⟨_, _, rfl⟩; simp [gByte, ldsByte] at hweq
      · rcases mem_writeEvs hw with ⟨b, hb, rfl⟩
        simp [gByte] at hweq
        exact ⟨b, hb, hweq.1.symm, hweq.2.symm⟩
    · intro ev hev _ _ _ hload
      rcases List.mem_append.mp hev with h12 | hw
      · rcases List.mem_append.mp h12 with hp | hl
        · simp at hp; rcases hp with rfl | rfl | rfl <;> simp at hload
          exact ⟨hload.1.symm, hload.2.1.symm, hload.2.2.symm⟩
        · rcases mem_ldsReadEvs hl with ⟨_, _, rfl⟩; simp at hload
      · rcases mem_writeEvs hw with ⟨_, _, rfl⟩; simp at hload
    · constructor
      · rintro ⟨ev, hev, hx⟩
        rcases List.mem_append.mp hev with h12 | hw
        · rcases List.mem_append.mp h12 with hp | hl
          · simp at hp; rcases hp with rfl | rfl | rfl <;> simp at hx
          · rcases mem_ldsReadEvs hl with ⟨_, _, rfl⟩; simp at hx
        · rcases mem_writeEvs hw with ⟨_, _, rfl⟩; simp at hx
      · intro h; omega
  · rw [he32]
    refine ⟨by simp [ldsReadEvs, writeEvs], by simp [ldsReadEvs, writeEvs], ?_, ?_, ?_, ?_, ?_, ?_, by simp [ldsReadEvs, writeEvs]⟩
    · intro _; exact ⟨⟨19, .tdmWait 0⟩, by simp, rfl⟩
    · intro ev hev r
      rcases List.mem_append.mp hev with h123 | hex
      · rcases List.mem_append.mp h123 with h12 | hw
        · rcases List.mem_append.mp h12 with hp | hl
          · simp at hp; rcases hp with rfl | rfl | rfl <;> simp
          · rcases mem_ldsReadEvs hl with ⟨_, _, rfl⟩; simp
        · rcases mem_writeEvs hw with ⟨_, _, rfl⟩; simp
      · simp at hex; subst hex; simp
    · intro _ _ _ _ _; simp [ldsReadEvs, writeEvs]
    · intro ev hev a v hweq
      rcases List.mem_append.mp hev with h123 | hex
      · rcases List.mem_append.mp h123 with h12 | hw
        · rcases List.mem_append.mp h12 with hp | hl
          · simp at hp; rcases hp with rfl | rfl | rfl <;> simp at hweq
          · rcases mem_ldsReadEvs hl with ⟨_, _, rfl⟩; simp [gByte, ldsByte] at hweq
        · rcases mem_writeEvs hw with ⟨b, hb, rfl⟩
          simp [gByte] at hweq
          exact ⟨b, hb, hweq.1.symm, hweq.2.symm⟩
      · simp at hex; subst hex; simp at hweq
    · intro ev hev _ _ _ hload
      rcases List.mem_append.mp hev with h123 | hex
      · rcases List.mem_append.mp h123 with h12 | hw
        · rcases List.mem_append.mp h12 with hp | hl
          · simp at hp; rcases hp with rfl | rfl | rfl <;> simp at hload
            exact ⟨hload.1.symm, hload.2.1.symm, hload.2.2.symm⟩
          · rcases mem_ldsReadEvs hl with ⟨_, _, rfl⟩; simp at hload
        · rcases mem_writeEvs hw with ⟨_, _, rfl⟩; simp at hload
      · simp at hex; subst hex; simp at hload
    · constructor
      · intro _; rfl
      · intro _; exact ⟨⟨31, .exit⟩, by simp, rfl⟩

private theorem checkpoint_step_props {L : Launch} {mem0 : Mem0}
    {t s baseOut baseSrc : Nat} {vs : BitVec 32}
    (hcp : validCheckpoint s) (hne32 : s ≠ 32)
    (hcf : execTrace L mem0 t 0 = [] ∧
      execTrace L mem0 t 19 = [⟨18, .tdmLoad baseSrc 0 256⟩] ∧
      execTrace L mem0 t 20 = [⟨18, .tdmLoad baseSrc 0 256⟩, ⟨19, .tdmWait 0⟩] ∧
      execTrace L mem0 t 22 =
        [⟨18, .tdmLoad baseSrc 0 256⟩, ⟨19, .tdmWait 0⟩, ⟨21, .barrier (-1)⟩] ∧
      execTrace L mem0 t 25 =
        [⟨18, .tdmLoad baseSrc 0 256⟩, ⟨19, .tdmWait 0⟩, ⟨21, .barrier (-1)⟩] ++
        ldsReadEvs 24 (4 * t) vs ∧
      execTrace L mem0 t 31 =
        [⟨18, .tdmLoad baseSrc 0 256⟩, ⟨19, .tdmWait 0⟩, ⟨21, .barrier (-1)⟩] ++
        ldsReadEvs 24 (4 * t) vs ++ writeEvs 30 (baseOut + 4 * t) vs ∧
      execTrace L mem0 t 32 =
        [⟨18, .tdmLoad baseSrc 0 256⟩, ⟨19, .tdmWait 0⟩, ⟨21, .barrier (-1)⟩] ++
        ldsReadEvs 24 (4 * t) vs ++ writeEvs 30 (baseOut + 4 * t) vs ++ [⟨31, .exit⟩]) :
    validCheckpoint (nextCheckpoint s) ∧
    List.IsPrefix (execTrace L mem0 t s) (execTrace L mem0 t (nextCheckpoint s)) ∧
    (execTrace L mem0 t s).length < (execTrace L mem0 t (nextCheckpoint s)).length ∧
    ((execTrace L mem0 t s).length < 2 → (execTrace L mem0 t (nextCheckpoint s)).length ≤ 2) ∧
    (3 ≤ (execTrace L mem0 t s).length → 3 ≤ (execTrace L mem0 t (nextCheckpoint s)).length) := by
  rcases hcf with ⟨he0, he19, he20, he22, he25, he31, he32⟩
  rcases hcp with rfl | rfl | rfl | rfl | rfl | rfl | rfl
  · have hn : nextCheckpoint 0 = 19 := rfl
    rw [hn]
    refine ⟨Or.inr (Or.inl rfl), ?_, ?_, ?_, ?_⟩
    · rw [he0, he19]; exact ⟨[⟨18, .tdmLoad baseSrc 0 256⟩], rfl⟩
    · rw [he0, he19]; simp
    · rw [he19]; simp
    · rw [he0]; simp
  · have hn : nextCheckpoint 19 = 20 := rfl
    rw [hn]
    refine ⟨Or.inr (Or.inr (Or.inl rfl)), ?_, ?_, ?_, ?_⟩
    · rw [he19, he20]; exact ⟨[⟨19, .tdmWait 0⟩], rfl⟩
    · rw [he19, he20]; simp
    · rw [he20]; simp
    · rw [he19]; simp
  · have hn : nextCheckpoint 20 = 22 := rfl
    rw [hn]
    refine ⟨Or.inr (Or.inr (Or.inr (Or.inl rfl))), ?_, ?_, ?_, ?_⟩
    · rw [he20, he22]; exact ⟨[⟨21, .barrier (-1)⟩], rfl⟩
    · rw [he20, he22]; simp
    · rw [he20]; simp
    · rw [he20]; simp
  · have hn : nextCheckpoint 22 = 25 := rfl
    rw [hn]
    refine ⟨Or.inr (Or.inr (Or.inr (Or.inr (Or.inl rfl)))), ?_, ?_, ?_, ?_⟩
    · rw [he22, he25]; exact ⟨ldsReadEvs 24 (4 * t) vs, rfl⟩
    · rw [he22, he25]; simp [ldsReadEvs]
    · rw [he22]; simp
    · rw [he25]; simp [ldsReadEvs]
  · have hn : nextCheckpoint 25 = 31 := rfl
    rw [hn]
    refine ⟨Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl rfl))))), ?_, ?_, ?_, ?_⟩
    · rw [he25, he31]; exact ⟨writeEvs 30 (baseOut + 4 * t) vs, rfl⟩
    · rw [he25, he31]; simp [ldsReadEvs, writeEvs]
    · rw [he25]; simp [ldsReadEvs]
    · rw [he31]; simp [ldsReadEvs, writeEvs]
  · have hn : nextCheckpoint 31 = 32 := rfl
    rw [hn]
    refine ⟨Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr rfl))))), ?_, ?_, ?_, ?_⟩
    · rw [he31, he32]; exact ⟨[⟨31, .exit⟩], rfl⟩
    · rw [he31, he32]; simp [ldsReadEvs, writeEvs]
    · rw [he31]; simp [ldsReadEvs, writeEvs]
    · rw [he32]; simp [ldsReadEvs, writeEvs]
  · exact absurd rfl hne32

private theorem countUndrainedTdm_eq_zero {tr : Nat → List ThreadEvent} :
    ∀ n, (∀ t < n, (tr t).length ≠ 1) → countUndrainedTdm tr n = 0
  | 0, _ => rfl
  | m + 1, h => by
    have hm : (tr m).length ≠ 1 := h m (by omega)
    have hbeq : ((tr m).length == 1) = false := beq_false_of_ne hm
    simp [countUndrainedTdm, hbeq, countUndrainedTdm_eq_zero m (fun t ht => h t (by omega))]

private theorem sumTraceLen_le {tr : Nat → List ThreadEvent} {n k : Nat}
    (hb : ∀ t < n, (tr t).length ≤ k) :
    sumTraceLen tr n ≤ k * n := by
  induction n with
  | zero => simp [sumTraceLen]
  | succ m ih =>
    have hm := ih (fun t ht => hb t (by omega))
    have hlast := hb m (by omega)
    simp [sumTraceLen, Nat.mul_succ]
    omega

private theorem sumTraceLen_eq {tr tr' : Nat → List ThreadEvent} :
    ∀ n, (∀ t < n, tr' t = tr t) → sumTraceLen tr n = sumTraceLen tr' n
  | 0, _ => rfl
  | m + 1, heq => by
    have hm := heq m (by omega)
    simp [sumTraceLen, hm, sumTraceLen_eq m (fun t ht => heq t (by omega))]

private theorem sumTraceLen_point_lt {tr tr' : Nat → List ThreadEvent} {n t₀ : Nat}
    (ht₀ : t₀ < n) (hlt : (tr t₀).length < (tr' t₀).length)
    (heq : ∀ t < n, t ≠ t₀ → tr' t = tr t) :
    sumTraceLen tr n < sumTraceLen tr' n := by
  induction n with
  | zero => omega
  | succ m ih =>
    simp [sumTraceLen]
    by_cases htm : t₀ = m
    · subst htm
      have hsame := sumTraceLen_eq t₀ (fun t ht => heq t (by omega) (by omega))
      omega
    · have hlt_m := ih (by omega) (fun t ht hne => heq t (by omega) hne)
      have hm_eq := heq m (by omega) (by omega)
      rw [hm_eq]
      omega

private theorem sumTraceLen_all_lt {tr tr' : Nat → List ThreadEvent} :
    ∀ n, 0 < n → (∀ t < n, (tr t).length < (tr' t).length) →
      sumTraceLen tr n < sumTraceLen tr' n
  | 0, hpos, _ => by omega
  | 1, _, hall => by
    have h0 := hall 0 (by omega)
    simp [sumTraceLen]
    omega
  | m + 2, _, hall => by
    have hsub := sumTraceLen_all_lt (m + 1) (by omega) (fun t ht => hall t (by omega))
    have hlast := hall (m + 1) (by omega)
    change sumTraceLen tr (m + 1) + (tr (m + 1)).length < sumTraceLen tr' (m + 1) + (tr' (m + 1)).length
    omega

private theorem exists_pred {P : Nat → Prop} [DecidablePred P] :
    ∀ n, ¬ (∀ t < n, P t) → ∃ t < n, ¬ P t
  | 0, h => False.elim (h (fun _ ht => by omega))
  | m + 1, h => by
    by_cases hm : P m
    · have hsub : ¬ (∀ t < m, P t) := by
        intro hall
        apply h
        intro t ht
        by_cases htm : t = m
        · subst htm; exact hm
        · exact hall t (by omega)
      rcases exists_pred m hsub with ⟨t, ht, hnp⟩
      exact ⟨t, by omega, hnp⟩
    · exact ⟨m, by omega, hm⟩

/-- Full 4-property `Correct` theorem (`safe`, `progress`, `terminates`, `result`, plus
realizability witnesses) for `probe_g1250_tdm`, proved over concrete 32-instruction `TdmInst`
execution, collective workgroup barrier synchronization, and flat 4-byte global memory. -/
theorem correct (L : Launch) (mem0 : Mem0) :
    Correct (kernel mem0) assumptions L mem0 (Post L mem0) where
  safe := by
    intro X hcons hunsafe
    rcases hcons with ⟨hvL, hm0X, _, _, hund, _, htr, _, hbar⟩
    have ⟨hthr, hcw, hlds⟩ := validLaunch_threads hvL
    rcases hvL with ⟨_, _, _, _, _, _, baseOut, baseSrc,
      hpO, hdesc, halO, halS, hfitO, _, hdisj⟩
    have hpS : tdmSrcPtrAt L 24 = some baseSrc := hdesc.2.2.1
    rcases hunsafe with hub | hldsRace | hexitUnd | hglobRace | hproj | hasm
    · rcases hub with ⟨t, ht, ev, hev, r, hk⟩
      have ht64 : t < 64 := by omega
      rcases hm0X baseOut baseSrc hpO hpS t ht64 with ⟨⟨vs, hvs⟩, hao⟩
      have hcf := execTrace_at_checkpoints ht64 hcw hlds hpO hdesc halO halS hfitO hvs hao
      rcases htr t ht with ⟨s, hcp, hseq⟩
      rw [hseq] at hev
      exact (checkpoint_tdm_inv hcp hcf).2.2.2.1 ev hev r hk
    · rcases hldsRace with ⟨t₁, ht₁, t₂, ht₂, ⟨e₁, he₁, off, v, hr₁⟩, hnowait⟩
      have ht₁64 : t₁ < 64 := by omega
      have ht₂64 : t₂ < 64 := by omega
      rcases hm0X baseOut baseSrc hpO hpS t₁ ht₁64 with ⟨⟨vs₁, hvs₁⟩, hao₁⟩
      rcases hm0X baseOut baseSrc hpO hpS t₂ ht₂64 with ⟨⟨vs₂, hvs₂⟩, hao₂⟩
      have hcf₁ := execTrace_at_checkpoints ht₁64 hcw hlds hpO hdesc halO halS hfitO hvs₁ hao₁
      have hcf₂ := execTrace_at_checkpoints ht₂64 hcw hlds hpO hdesc halO halS hfitO hvs₂ hao₂
      rcases htr t₁ ht₁ with ⟨s₁, hcp₁, hs₁⟩
      rcases htr t₂ ht₂ with ⟨s₂, hcp₂, hs₂⟩
      rw [hs₁] at he₁
      have hlen₁_3 : 3 ≤ (X.tr t₁).length := by
        rw [hs₁]; exact (checkpoint_tdm_inv hcp₁ hcf₁).2.2.2.2.1 e₁ he₁ off v hr₁
      have hlen₂_3 : 3 ≤ (X.tr t₂).length := hbar ⟨t₁, ht₁, hlen₁_3⟩ t₂ ht₂
      rw [hs₂] at hlen₂_3 hnowait
      exact hnowait ((checkpoint_tdm_inv hcp₂ hcf₂).2.2.1 (by omega))
    · rcases hexitUnd with ⟨t, ht, hex, hund_ne⟩
      have ht64 : t < 64 := by omega
      rcases hm0X baseOut baseSrc hpO hpS t ht64 with ⟨⟨vs, hvs⟩, hao⟩
      have hcf := execTrace_at_checkpoints ht64 hcw hlds hpO hdesc halO halS hfitO hvs hao
      rcases htr t ht with ⟨s, hcp, hseq⟩
      rw [hseq] at hex
      have hs32 : s = 32 := (checkpoint_tdm_inv hcp hcf).2.2.2.2.2.2.2.1.mp hex
      have hlen_t : 3 ≤ (X.tr t).length := by
        have hl12 : (execTrace L mem0 t s).length = 12 :=
          (checkpoint_tdm_inv hcp hcf).2.2.2.2.2.2.2.2.mpr hs32
        rw [hseq, hl12]; omega
      have hall_ne1 : ∀ t' < L.threads, (X.tr t').length ≠ 1 := by
        intro t' ht'
        have := hbar ⟨t, ht, hlen_t⟩ t' ht'
        omega
      rw [hund, countUndrainedTdm_eq_zero L.threads hall_ne1] at hund_ne
      exact hund_ne rfl
    · rcases hglobRace with ⟨t₁, ht₁, t₂, ht₂, hne, e₁, he₁, e₂, he₂, a, v₁, hw₁, hrw₂⟩
      have ht₁64 : t₁ < 64 := by omega
      have ht₂64 : t₂ < 64 := by omega
      rcases hm0X baseOut baseSrc hpO hpS t₁ ht₁64 with ⟨⟨vs₁, hvs₁⟩, hao₁⟩
      rcases hm0X baseOut baseSrc hpO hpS t₂ ht₂64 with ⟨⟨vs₂, hvs₂⟩, hao₂⟩
      have hcf₁ := execTrace_at_checkpoints ht₁64 hcw hlds hpO hdesc halO halS hfitO hvs₁ hao₁
      have hcf₂ := execTrace_at_checkpoints ht₂64 hcw hlds hpO hdesc halO halS hfitO hvs₂ hao₂
      rcases htr t₁ ht₁ with ⟨s₁, hcp₁, hs₁⟩
      rcases htr t₂ ht₂ with ⟨s₂, hcp₂, hs₂⟩
      rw [hs₁] at he₁; rw [hs₂] at he₂
      rcases (checkpoint_tdm_inv hcp₁ hcf₁).2.2.2.2.2.1 e₁ he₁ a v₁ hw₁ with ⟨b₁, hb₁, ha₁, _⟩
      rcases hrw₂ with ⟨v₂, hw₂⟩ | ⟨src, dst, sz, hl₂, hlo, hhi⟩
      · rcases (checkpoint_tdm_inv hcp₂ hcf₂).2.2.2.2.2.1 e₂ he₂ a v₂ hw₂ with ⟨b₂, hb₂, ha₂, _⟩
        omega
      · have ⟨hsrc, _, hsz⟩ := (checkpoint_tdm_inv hcp₂ hcf₂).2.2.2.2.2.2.1 e₂ he₂ src dst sz hl₂
        subst hsrc; subst hsz
        unfold disjointBytes at hdisj
        omega
    · exact hproj exec_projects_to_asmProg
    · exact hasm asm_lifetime_safe
  progress := by
    intro X ⟨hcons, hmax⟩
    rcases hcons with ⟨hvL, hm0X, _, _, hund, hsize, htr, hout, hbar⟩
    have ⟨hthr, hcw, hlds⟩ := validLaunch_threads hvL
    have hvL_copy := hvL
    rcases hvL_copy with ⟨_, _, _, _, _, _, baseOut, baseSrc,
      hpO, hdesc, halO, halS, hfitO, _, _⟩
    have hpS : tdmSrcPtrAt L 24 = some baseSrc := hdesc.2.2.1
    by_cases hall12 : ∀ t < L.threads, (X.tr t).length = 12
    · refine ⟨?_, ?_⟩
      · rw [hund]
        exact countUndrainedTdm_eq_zero L.threads (fun t ht => by rw [hall12 t ht]; decide)
      · intro t ht
        have ht64 : t < 64 := by omega
        rcases hm0X baseOut baseSrc hpO hpS t ht64 with ⟨⟨vs, hvs⟩, hao⟩
        have hcf := execTrace_at_checkpoints ht64 hcw hlds hpO hdesc halO halS hfitO hvs hao
        rcases htr t ht with ⟨s, hcp, hseq⟩
        have hl12 := hall12 t ht
        rw [hseq] at hl12 ⊢
        have hs32 := (checkpoint_tdm_inv hcp hcf).2.2.2.2.2.2.2.2.mp hl12
        exact (checkpoint_tdm_inv hcp hcf).2.2.2.2.2.2.2.1.mpr hs32
    · by_cases hallGe2 : ∀ t < L.threads, 2 ≤ (X.tr t).length
      · by_cases hallGe3 : ∀ t < L.threads, 3 ≤ (X.tr t).length
        · rcases exists_pred L.threads hall12 with ⟨t₀, ht₀, hne12⟩
          have ht₀64 : t₀ < 64 := by omega
          rcases hm0X baseOut baseSrc hpO hpS t₀ ht₀64 with ⟨⟨vs, hvs⟩, hao⟩
          have hcf := execTrace_at_checkpoints ht₀64 hcw hlds hpO hdesc halO halS hfitO hvs hao
          rcases htr t₀ ht₀ with ⟨s₀, hcp₀, hs₀_eq⟩
          have hs₀_ne32 : s₀ ≠ 32 := by
            intro h32
            apply hne12
            rw [hs₀_eq]
            exact (checkpoint_tdm_inv hcp₀ hcf).2.2.2.2.2.2.2.2.mpr h32
          have ⟨hcpNext, hpref, hlen_lt, _, hge3_pres⟩ := checkpoint_step_props hcp₀ hs₀_ne32 hcf
          let tr' : Nat → List ThreadEvent := fun t =>
            if t = t₀ then execTrace L mem0 t₀ (nextCheckpoint s₀) else X.tr t
          let Y : Execution := {
            tr := tr',
            size := fun L' => sumTraceLen tr' L'.threads,
            undrainedAsync := countUndrainedTdm tr' L.threads
          }
          have hconsY : (kernel mem0).consistent L assumptions mem0 Y := by
            refine ⟨hvL, hm0X, rfl, rfl, rfl, rfl, ?_, ?_, ?_⟩
            · intro t ht
              by_cases htt : t = t₀
              · subst htt; exact ⟨nextCheckpoint s₀, hcpNext, by simp [Y, tr']⟩
              · rcases htr t ht with ⟨s, hs, hseq⟩
                exact ⟨s, hs, by simp [Y, tr', htt, hseq]⟩
            · intro t ht
              have htne : t ≠ t₀ := by omega
              simp [Y, tr', htne, hout t ht]
            · intro _ t' ht'
              by_cases htt : t' = t₀
              · rw [htt]
                simp only [Y, tr', ↓reduceIte]
                have hg3 := hallGe3 t₀ ht₀
                rw [hs₀_eq] at hg3
                exact hge3_pres hg3
              · simp [Y, tr', htt, hallGe3 t' ht']
          have hleXY : (kernel mem0).le X Y := by
            intro t
            by_cases htt : t = t₀
            · subst htt; simp [Y, tr', hs₀_eq]; exact hpref
            · simp [Y, tr', htt]
          have hlt_t₀ : (X.tr t₀).length < (tr' t₀).length := by
            simp [tr', hs₀_eq, hlen_lt]
          have hlt_size : X.size L < Y.size L := by
            rw [hsize]
            exact sumTraceLen_point_lt ht₀ hlt_t₀ (fun t _ hne => by simp [tr', hne])
          have hle_size := hmax Y hconsY hleXY
          omega
        · -- Collective workgroup barrier release: all 64 threads are at `s = 20` (`len = 2`),
          -- and step together across `s_barrier_wait -1` to `s = 22` (`len = 3`)!
          rcases exists_pred L.threads hallGe3 with ⟨t₂, ht₂, hnot3⟩
          have hallEq20 : ∀ t < L.threads,
              (X.tr t).length = 2 ∧ X.tr t = execTrace L mem0 t 20 ∧
              (execTrace L mem0 t 22).length = 3 ∧
              List.IsPrefix (execTrace L mem0 t 20) (execTrace L mem0 t 22) := by
            intro t ht
            have ht64 : t < 64 := by omega
            rcases hm0X baseOut baseSrc hpO hpS t ht64 with ⟨⟨vs, hvs⟩, hao⟩
            have hcf := execTrace_at_checkpoints ht64 hcw hlds hpO hdesc halO halS hfitO hvs hao
            have hge2 := hallGe2 t ht
            have hlt3 : (X.tr t).length < 3 := by
              match Nat.lt_or_ge (X.tr t).length 3 with
              | Or.inl h => exact h
              | Or.inr hge3 =>
                have := hbar ⟨t, ht, hge3⟩ t₂ ht₂
                omega
            have hlen2 : (X.tr t).length = 2 := by omega
            rcases htr t ht with ⟨s, hcp, hseq⟩
            have hlen2_s : (execTrace L mem0 t s).length = 2 := by rw [← hseq]; exact hlen2
            have hs20 : s = 20 := (checkpoint_tdm_inv hcp hcf).2.1.mp hlen2_s
            refine ⟨hlen2, by rw [hseq, hs20], ?_, ?_⟩
            · rw [hcf.2.2.2.1]; rfl
            · rw [hcf.2.2.1, hcf.2.2.2.1]; exact ⟨[⟨21, .barrier (-1)⟩], rfl⟩
          let tr' : Nat → List ThreadEvent := fun t =>
            if t < L.threads then execTrace L mem0 t 22 else []
          let Y : Execution := {
            tr := tr',
            size := fun L' => sumTraceLen tr' L'.threads,
            undrainedAsync := countUndrainedTdm tr' L.threads
          }
          have hconsY : (kernel mem0).consistent L assumptions mem0 Y := by
            refine ⟨hvL, hm0X, rfl, rfl, rfl, rfl, ?_, ?_, ?_⟩
            · intro t ht
              exact ⟨22, Or.inr (Or.inr (Or.inr (Or.inl rfl))), by simp [Y, tr', ht]⟩
            · intro t ht
              have hnot : ¬ t < L.threads := by omega
              simp [Y, tr', hnot]
            · intro _ t' ht'
              simp only [Y, tr', ht', ↓reduceIte]
              rw [(hallEq20 t' ht').2.2.1]
              omega
          have hleXY : (kernel mem0).le X Y := by
            intro t
            by_cases ht : t < L.threads
            · simp only [Y, tr', ht, ↓reduceIte]
              rw [(hallEq20 t ht).2.1]
              exact (hallEq20 t ht).2.2.2
            · have hge : L.threads ≤ t := by omega
              simp [Y, tr', ht, hout t hge]
          have hlt_size : X.size L < Y.size L := by
            rw [hsize]
            refine sumTraceLen_all_lt L.threads (by omega) (fun t ht => ?_)
            simp only [tr', ht, ↓reduceIte]
            rw [(hallEq20 t ht).1, (hallEq20 t ht).2.2.1]
            omega
          have hle_size := hmax Y hconsY hleXY
          omega
      · -- Pre-barrier: some thread `t₁ < L.threads` has `len < 2`; advance `t₁` by one checkpoint.
        rcases exists_pred L.threads hallGe2 with ⟨t₁, ht₁, hlt2⟩
        have ht₁64 : t₁ < 64 := by omega
        rcases hm0X baseOut baseSrc hpO hpS t₁ ht₁64 with ⟨⟨vs, hvs⟩, hao⟩
        have hcf := execTrace_at_checkpoints ht₁64 hcw hlds hpO hdesc halO halS hfitO hvs hao
        rcases htr t₁ ht₁ with ⟨s₁, hcp₁, hs₁_eq⟩
        have hs₁_lt2 : (execTrace L mem0 t₁ s₁).length < 2 := by rw [← hs₁_eq]; omega
        have hs₁_ne32 : s₁ ≠ 32 := by
          intro h32
          have hl12 := (checkpoint_tdm_inv hcp₁ hcf).2.2.2.2.2.2.2.2.mpr h32
          omega
        have ⟨hcpNext, hpref, hlen_lt, hle2_next, _⟩ := checkpoint_step_props hcp₁ hs₁_ne32 hcf
        have hallLt3 : ∀ t < L.threads, (X.tr t).length < 3 := by
          intro t ht
          match Nat.lt_or_ge (X.tr t).length 3 with
          | Or.inl h => exact h
          | Or.inr hge3 =>
            have := hbar ⟨t, ht, hge3⟩ t₁ ht₁
            omega
        let tr' : Nat → List ThreadEvent := fun t =>
          if t = t₁ then execTrace L mem0 t₁ (nextCheckpoint s₁) else X.tr t
        let Y : Execution := {
          tr := tr',
          size := fun L' => sumTraceLen tr' L'.threads,
          undrainedAsync := countUndrainedTdm tr' L.threads
        }
        have hconsY : (kernel mem0).consistent L assumptions mem0 Y := by
          refine ⟨hvL, hm0X, rfl, rfl, rfl, rfl, ?_, ?_, ?_⟩
          · intro t ht
            by_cases htt : t = t₁
            · subst htt; exact ⟨nextCheckpoint s₁, hcpNext, by simp [Y, tr']⟩
            · rcases htr t ht with ⟨s, hs, hseq⟩
              exact ⟨s, hs, by simp [Y, tr', htt, hseq]⟩
          · intro t ht
            have htne : t ≠ t₁ := by omega
            simp [Y, tr', htne, hout t ht]
          · rintro ⟨t, ht, h3⟩
            exfalso
            by_cases htt : t = t₁
            · subst htt
              simp only [Y, tr', ↓reduceIte] at h3
              have := hle2_next hs₁_lt2
              omega
            · simp only [Y, tr', htt, ↓reduceIte] at h3
              have := hallLt3 t ht
              omega
        have hleXY : (kernel mem0).le X Y := by
          intro t
          by_cases htt : t = t₁
          · subst htt; simp [Y, tr', hs₁_eq]; exact hpref
          · simp [Y, tr', htt]
        have hlt_t₁ : (X.tr t₁).length < (tr' t₁).length := by
          simp [tr', hs₁_eq, hlen_lt]
        have hlt_size : X.size L < Y.size L := by
          rw [hsize]
          exact sumTraceLen_point_lt ht₁ hlt_t₁ (fun t _ hne => by simp [tr', hne])
        have hle_size := hmax Y hconsY hleXY
        omega
  terminates := by
    refine ⟨12 * L.threads, ?_⟩
    intro X hcons
    rcases hcons with ⟨hvL, hm0X, _, _, _, hsize, htr, _, _⟩
    have ⟨hthr, hcw, hlds⟩ := validLaunch_threads hvL
    rcases hvL with ⟨_, _, _, _, _, _, baseOut, baseSrc,
      hpO, hdesc, halO, halS, hfitO, _, _⟩
    have hpS : tdmSrcPtrAt L 24 = some baseSrc := hdesc.2.2.1
    rw [hsize]
    refine sumTraceLen_le (fun t ht => ?_)
    have ht64 : t < 64 := by omega
    rcases hm0X baseOut baseSrc hpO hpS t ht64 with ⟨⟨vs, hvs⟩, hao⟩
    have hcf := execTrace_at_checkpoints ht64 hcw hlds hpO hdesc halO halS hfitO hvs hao
    rcases htr t ht with ⟨s, hcp, hseq⟩
    rw [hseq]
    exact (checkpoint_tdm_inv hcp hcf).1
  result := by
    intro X mf hcons hcomp hfin baseOut baseSrc hpO hpS
    rcases hcons with ⟨hvL, hm0X, _, _, _, _, htr, _, _⟩
    have ⟨hthr, hcw, hlds⟩ := validLaunch_threads hvL
    rcases hvL with ⟨_, _, _, _, _, _, baseOut', baseSrc',
      hpO', hdesc, halO, halS, hfitO, _, hdisj⟩
    have hpS' : tdmSrcPtrAt L 24 = some baseSrc' := hdesc.2.2.1
    rw [hpO] at hpO'; injection hpO' with hO; subst hO
    rw [hpS] at hpS'; injection hpS' with hS; subst hS
    refine ⟨?_, ?_⟩
    · intro k hk
      let t := k / 4
      let b := k % 4
      have ht64 : t < 64 := by omega
      have ht : t < L.threads := by omega
      have hb : b < 4 := by omega
      have hk_eq : 4 * t + b = k := by omega
      rcases hm0X baseOut baseSrc hpO hpS t ht64 with ⟨⟨vs, hvs⟩, hao⟩
      have hcf := execTrace_at_checkpoints ht64 hcw hlds hpO hdesc halO halS hfitO hvs hao
      rcases htr t ht with ⟨s, hcp, hseq⟩
      have hex := hcomp.2 t ht
      rw [hseq] at hex
      have hs32 : s = 32 := (checkpoint_tdm_inv hcp hcf).2.2.2.2.2.2.2.1.mp hex
      have hw_mem : ⟨30, .memWrite (gByte (baseOut + 4 * t + b)) vs⟩ ∈ X.tr t := by
        rw [hseq, hs32, hcf.2.2.2.2.2.2]
        apply List.mem_append_left
        apply List.mem_append_right
        simp only [writeEvs, List.mem_cons]
        match b with
        | 0 => exact Or.inl (by simp)
        | 1 => exact Or.inr (Or.inl rfl)
        | 2 => exact Or.inr (Or.inr (Or.inl rfl))
        | 3 => exact Or.inr (Or.inr (Or.inr (Or.inl rfl)))
        | _ + 4 => omega
      have haddr_eq : baseOut + 4 * t + b = baseOut + k := by omega
      rw [haddr_eq] at hw_mem
      have hmf := (hfin (baseOut + k)).1 t ht vs ⟨_, hw_mem, rfl⟩
      have hmod : (baseOut + k) % 4 = b := by omega
      have hsrc_byte : mem0 (gByte (baseSrc + k)) = some (some (vs, b)) := by
        have hb_src := hvs b hb
        have : baseSrc + 4 * t + b = baseSrc + k := by omega
        rw [this] at hb_src
        exact hb_src
      rw [hmf, hmod, hsrc_byte]
    · intro k hk
      refine (hfin (baseSrc + k)).2 (fun t ht v ⟨ev, hev, hw⟩ => ?_)
      have ht64 : t < 64 := by omega
      rcases hm0X baseOut baseSrc hpO hpS t ht64 with ⟨⟨vs, hvs⟩, hao⟩
      have hcf := execTrace_at_checkpoints ht64 hcw hlds hpO hdesc halO halS hfitO hvs hao
      rcases htr t ht with ⟨s, hcp, hseq⟩
      rw [hseq] at hev
      rcases (checkpoint_tdm_inv hcp hcf).2.2.2.2.2.1 ev hev (baseSrc + k) v hw with ⟨b, hb, ha_eq, _⟩
      unfold disjointBytes at hdisj
      omega
  complete_exists := by
    rintro ⟨hvL, hm0L⟩
    have ⟨hthr, hcw, hlds⟩ := validLaunch_threads hvL
    let trFull : Nat → List ThreadEvent := fun t =>
      if t < L.threads then execTrace L mem0 t 32 else []
    have hlen12 : ∀ t < L.threads, (execTrace L mem0 t 32).length = 12 ∧
        ∃ ev ∈ execTrace L mem0 t 32, ev.kind = .exit := by
      intro t ht
      rcases hvL with ⟨_, _, _, _, _, _, baseOut, baseSrc,
        hpO, hdesc, halO, halS, hfitO, _, _⟩
      have hpS : tdmSrcPtrAt L 24 = some baseSrc := hdesc.2.2.1
      have ht64 : t < 64 := by omega
      rcases hm0L baseOut baseSrc hpO hpS t ht64 with ⟨⟨vs, hvs⟩, hao⟩
      have hcf := execTrace_at_checkpoints ht64 hcw hlds hpO hdesc halO halS hfitO hvs hao
      have hcp32 : validCheckpoint 32 := Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr rfl)))))
      exact ⟨(checkpoint_tdm_inv hcp32 hcf).2.2.2.2.2.2.2.2.mpr rfl,
             (checkpoint_tdm_inv hcp32 hcf).2.2.2.2.2.2.2.1.mpr rfl⟩
    refine ⟨{
      tr := trFull,
      size := fun L' => sumTraceLen trFull L'.threads,
      undrainedAsync := countUndrainedTdm trFull L.threads
    }, ?_, ?_⟩
    · refine ⟨hvL, hm0L, rfl, rfl, ?_, rfl, ?_, ?_, ?_⟩
      · rfl
      · intro t ht
        exact ⟨32, Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr rfl))))), by simp [trFull, ht]⟩
      · intro t ht
        have hnot : ¬ t < L.threads := by omega
        simp [trFull, hnot]
      · intro _ t' ht'
        simp only [trFull, ht', ↓reduceIte, (hlen12 t' ht').1]
        omega
    · refine ⟨?_, ?_⟩
      · exact countUndrainedTdm_eq_zero L.threads (fun t ht => by
          simp only [trFull, ht, ↓reduceIte, (hlen12 t ht).1]; decide)
      · intro t ht
        simp only [trFull, ht, ↓reduceIte]
        exact (hlen12 t ht).2
  final_exists := by
    intro X hcons hcomp
    rcases hcons with ⟨hvL, hm0X, _, _, _, _, htr, _, _⟩
    have ⟨hthr, hcw, hlds⟩ := validLaunch_threads hvL
    rcases hvL with ⟨_, _, _, _, _, _, baseOut, baseSrc,
      hpO, hdesc, halO, halS, hfitO, _, _⟩
    have hpS : tdmSrcPtrAt L 24 = some baseSrc := hdesc.2.2.1
    let mf : FinalMem := fun loc =>
      match loc.space, loc.wg, loc.addr with
      | .global, 0, a =>
        if decide (baseOut ≤ a ∧ a < baseOut + 256) then
          mem0 (gByte (baseSrc + (a - baseOut)))
        else
          mem0 loc
      | _, _, _ => mem0 loc
    refine ⟨mf, fun a => ⟨?_, ?_⟩⟩
    · intro t ht v ⟨ev, hev, hw⟩
      have ht64 : t < 64 := by omega
      rcases hm0X baseOut baseSrc hpO hpS t ht64 with ⟨⟨vs, hvs⟩, hao⟩
      have hcf := execTrace_at_checkpoints ht64 hcw hlds hpO hdesc halO halS hfitO hvs hao
      rcases htr t ht with ⟨s, hcp, hseq⟩
      rw [hseq] at hev
      rcases (checkpoint_tdm_inv hcp hcf).2.2.2.2.2.1 ev hev a v hw with ⟨b, hb, ha_eq, hv_eq⟩
      subst ha_eq; subst hv_eq
      have hrange : baseOut ≤ baseOut + 4 * t + b ∧ baseOut + 4 * t + b < baseOut + 256 := by omega
      have hsub : (baseOut + 4 * t + b) - baseOut = 4 * t + b := by omega
      have hmod : (baseOut + 4 * t + b) % 4 = b := by omega
      have hsrc := hvs b hb
      have hsrc_addr : baseSrc + (4 * t + b) = baseSrc + 4 * t + b := by omega
      have hdec : decide (baseOut ≤ baseOut + 4 * t + b ∧ baseOut + 4 * t + b < baseOut + 256) = true :=
        decide_eq_true_eq.mpr hrange
      change (if decide (baseOut ≤ baseOut + 4 * t + b ∧ baseOut + 4 * t + b < baseOut + 256) = true then
          mem0 (gByte (baseSrc + ((baseOut + 4 * t + b) - baseOut)))
        else mem0 (gByte (baseOut + 4 * t + b))) =
        some (some (v, (baseOut + 4 * t + b) % 4))
      rw [ite_pos_eq hdec, hsub, hsrc_addr, hmod]
      exact hsrc
    · intro hnowrite
      by_cases hrange : baseOut ≤ a ∧ a < baseOut + 256
      · let k := a - baseOut
        let t := k / 4
        let b := k % 4
        have ht64 : t < 64 := by omega
        have ht : t < L.threads := by omega
        have hb : b < 4 := by omega
        have ha_eq : baseOut + 4 * t + b = a := by omega
        rcases hm0X baseOut baseSrc hpO hpS t ht64 with ⟨⟨vs, hvs⟩, hao⟩
        have hcf := execTrace_at_checkpoints ht64 hcw hlds hpO hdesc halO halS hfitO hvs hao
        rcases htr t ht with ⟨s, hcp, hseq⟩
        have hex := hcomp.2 t ht
        rw [hseq] at hex
        have hs32 : s = 32 := (checkpoint_tdm_inv hcp hcf).2.2.2.2.2.2.2.1.mp hex
        exfalso
        apply hnowrite t ht vs
        refine ⟨⟨30, .memWrite (gByte (baseOut + 4 * t + b)) vs⟩, ?_, ?_⟩
        · rw [hseq, hs32, hcf.2.2.2.2.2.2]
          apply List.mem_append_left
          apply List.mem_append_right
          simp only [writeEvs, List.mem_cons]
          match b with
          | 0 => exact Or.inl (by simp)
          | 1 => exact Or.inr (Or.inl rfl)
          | 2 => exact Or.inr (Or.inr (Or.inl rfl))
          | 3 => exact Or.inr (Or.inr (Or.inr (Or.inl rfl)))
          | _ + 4 => omega
        · simp [gByte, ha_eq]
      · simp [mf, gByte, hrange]

/-- Non-vacuous realizability (`realizable_result`) for `probe_g1250_tdm`. -/
theorem realizable_result (L : Launch) (mem0 : Mem0)
    (hv : validLaunch L) (hm0 : validMem0 L mem0) :
    ∃ X mf, (kernel mem0).consistent L assumptions mem0 X ∧
      (kernel mem0).complete L X ∧
      (kernel mem0).isFinal L mem0 X mf ∧
      Post L mem0 mf :=
  Correct.realizable_result (correct L mem0) ⟨hv, hm0⟩

/-- Fair-run exit guarantee (`Correct.exits`) for `probe_g1250_tdm`. -/
theorem exits (L : Launch) (mem0 : Mem0) {run : Nat → Execution}
    (hfair : FairRun (kernel mem0) L assumptions mem0 run) :
    ∃ n, (kernel mem0).complete L (run n) :=
  Correct.exits (correct L mem0) hfair

/-- Machine-checked witness that the exact 12-word descriptor constructed by
`tests/gpu/g1250_probe_host.cpp:164-179` (`hostProbeKernargs`) satisfies `validTdmDesc64`. -/
theorem host_probe_desc_valid (doutLo doutHi gaLo gaHi25 : BitVec 32) :
    validTdmDesc64
      { blockThreads := 64, ldsBytes := 4096, kernargs := hostProbeKernargs doutLo doutHi gaLo gaHi25 }
      (pow32 * (gaHi25 &&& 0x01ffffff#32).toNat + gaLo.toNat) := by
  have hhi_sh_eq : (((gaHi25 &&& 0x01ffffff#32) ||| 0x80000000#32) >>> 30) = 2#32 := by
    apply BitVec.eq_of_getLsbD_eq
    intro i hi
    simp only [BitVec.getLsbD_ushiftRight, BitVec.getLsbD_or, BitVec.getLsbD_and]
    revert hi
    match i with
    | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15
    | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 | 24 | 25 | 26 | 27 | 28 | 29 | 30 | 31 =>
      intro _; simp
    | _ + 32 => intro hi; omega
  have hhi_res_eq : (((gaHi25 &&& 0x01ffffff#32) ||| 0x80000000#32) &&& 0x3e000000#32) = 0#32 := by
    apply BitVec.eq_of_getLsbD_eq
    intro i hi
    simp only [BitVec.getLsbD_or, BitVec.getLsbD_and]
    revert hi
    match i with
    | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15
    | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 | 24 | 25 | 26 | 27 | 28 | 29 | 30 | 31 =>
      intro _; simp
    | _ + 32 => intro hi; omega
  have hhi_mask : (((gaHi25 &&& 0x01ffffff#32) ||| 0x80000000#32) &&& 0x01ffffff#32) =
      (gaHi25 &&& 0x01ffffff#32) := by
    apply BitVec.eq_of_getLsbD_eq
    intro i hi
    simp only [BitVec.getLsbD_or, BitVec.getLsbD_and]
    revert hi
    match i with
    | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15
    | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 | 24 | 25 | 26 | 27 | 28 | 29 | 30 | 31 =>
      intro _; simp
    | _ + 32 => intro hi; omega
  refine ⟨rfl, rfl, ?_, rfl, Or.inr (Or.inr (Or.inl rfl)), rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
  have hk24 : hostProbeKernargs doutLo doutHi gaLo gaHi25 24 = some gaLo := rfl
  have hk28 : hostProbeKernargs doutLo doutHi gaLo gaHi25 28 =
      some ((gaHi25 &&& 0x01ffffff#32) ||| 0x80000000#32) := rfl
  unfold tdmSrcPtrAt
  simp only [Nat.reduceAdd, hk24, hk28, hhi_sh_eq, hhi_res_eq, hhi_mask]
  rfl

end AMDGPU.ProbeG1250Tdm
