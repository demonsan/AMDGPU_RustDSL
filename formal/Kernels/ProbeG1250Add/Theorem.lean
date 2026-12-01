-- SPDX-License-Identifier: Apache-2.0
import Kernels.ProbeG1250Add.Spec
import Lemmas.LifetimeSound

set_option maxRecDepth 200000
set_option maxHeartbeats 2000000

/-!
# End-to-end 4-property `Correct` proof for `probe_g1250_add`

Symbolically executes all `33` `gfx1250` instructions of `execBlocks`, proves `projectToAsm = asmProg`
and `AsmPathSafe asmProg launchCfg`, proves 64-bit carry-chain pointer arithmetic and split-phase
`LOADcnt` retirement, and establishes `Correct` (`safe`, `progress`, `terminates`, `result`,
`realizable_result`, `exits`) over flat byte-addressed global memory with explicit non-aliasing.
-/

namespace AMDGPU.ProbeG1250Add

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

private def readEvs (pc addr : Nat) (w : BitVec 32) : List ThreadEvent :=
  [⟨pc, .memRead (gByte addr) w⟩,
   ⟨pc, .memRead (gByte (addr + 1)) w⟩,
   ⟨pc, .memRead (gByte (addr + 2)) w⟩,
   ⟨pc, .memRead (gByte (addr + 3)) w⟩]

private def writeEvs (pc addr : Nat) (w : BitVec 32) : List ThreadEvent :=
  [⟨pc, .memWrite (gByte addr) w⟩,
   ⟨pc, .memWrite (gByte (addr + 1)) w⟩,
   ⟨pc, .memWrite (gByte (addr + 2)) w⟩,
   ⟨pc, .memWrite (gByte (addr + 3)) w⟩]

private theorem pow2_10 : (2 ^ 10 : Nat) = 1024 := by decide
private theorem pow2_8 : (2 ^ 8 : Nat) = 256 := by decide
private theorem pow2_2 : (2 ^ 2 : Nat) = 4 := by decide

private theorem lt_pow32_of_lt_1024 {x : Nat} (hx : x < 1024) : x < pow32 := by
  have h10 : x < 2 ^ 10 := by rw [pow2_10]; exact hx
  exact Nat.lt_of_lt_of_le h10 pow10_le_pow32

private theorem lt_pow32_of_grid {x gridX : Nat}
    (hx : x ≤ 1024 * gridX) (hgx : gridX < pow22) : x < pow32 := by
  have hmul : 1024 * gridX < (2 ^ 10) * pow22 := by
    rw [pow2_10]
    exact Nat.mul_lt_mul_of_pos_left hgx (by omega)
  rw [pow10_mul_pow22_eq_pow32] at hmul
  exact Nat.lt_of_le_of_lt hx hmul

private theorem and_0x3ff_mod256 (g : Nat) :
    (BitVec.ofNat 32 (g % 256) &&& 0x3ff#32) = BitVec.ofNat 32 (g % 256) := by
  apply BitVec.eq_of_toNat_eq
  have hlt32 : g % 256 < pow32 := lt_pow32_of_lt_1024 (by omega)
  have hlt10 : g % 256 < 2 ^ 10 := by rw [pow2_10]; omega
  have h3ff : (0x3ff#32).toNat = 2 ^ 10 - 1 := by decide
  rw [BitVec.toNat_and, bitvec32_toNat_ofNat, Nat.mod_eq_of_lt hlt32, h3ff,
      Nat.and_two_pow_sub_one_eq_mod, Nat.mod_eq_of_lt hlt10]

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

private theorem readDword4_of_hasDword {m : Mem0} {addr : Nat} {w : BitVec 32}
    (hal : addr % 4 = 0) (hdw : hasDword m addr w) :
    readDword4 m addr = some w := by
  have h0 := hdw 0 (by omega)
  have h1 := hdw 1 (by omega)
  have h2 := hdw 2 (by omega)
  have h3 := hdw 3 (by omega)
  have hmod : (addr % 4 != 0) = false := by simp [hal]
  unfold readDword4
  rw [hmod]
  simp only [Nat.add_zero] at h0
  rw [h0, h1, h2, h3]
  simp

private theorem hasDword_unique {m : Mem0} {addr : Nat} {w1 w2 : BitVec 32}
    (h1 : hasDword m addr w1) (h2 : hasDword m addr w2) : w1 = w2 := by
  have b0_1 := h1 0 (by omega)
  have b0_2 := h2 0 (by omega)
  rw [b0_1] at b0_2
  injection b0_2 with hsome
  injection hsome with hpair
  injection hpair

private theorem writableDword4_of_allocDword {m : Mem0} {addr : Nat}
    (hal : addr % 4 = 0) (ha : allocDword m addr) :
    writableDword4 m addr = true := by
  have h0 := ha 0 (by omega)
  have h1 := ha 1 (by omega)
  have h2 := ha 2 (by omega)
  have h3 := ha 3 (by omega)
  simp only [Nat.add_zero] at h0
  simp [writableDword4, hal, h0, h1, h2, h3]

private theorem runAddList_append (mem0 : Mem0) (pc : Nat) (st : AddRegs)
    (xs ys : List AddInst) :
    runAddList mem0 pc st (xs ++ ys) =
      let (st1, ev1) := runAddList mem0 pc st xs
      let (st2, ev2) := runAddList mem0 (pc + xs.length) st1 ys
      (st2, ev1 ++ ev2) := by
  induction xs generalizing pc st with
  | nil => simp [runAddList]
  | cons x rest ih =>
    simp only [List.cons_append, runAddList, List.length_cons]
    have hpc : pc + 1 + rest.length = pc + (rest.length + 1) := by omega
    rw [ih (pc + 1) (stepAddInst mem0 pc st x).1, hpc, List.append_assoc]

private theorem rdReg_wrReg_self :
    ∀ (rf : List (BitVec 32)) (i : Nat) (v : BitVec 32),
      i < rf.length → rdReg (wrReg rf i v) i = v
  | [], _, _, h => by simp at h
  | _ :: _, 0, _, _ => rfl
  | _ :: xs, n + 1, v, h => by
    simp only [List.length_cons] at h
    exact rdReg_wrReg_self xs n v (by omega)

private theorem rdReg_wrReg_ne :
    ∀ (rf : List (BitVec 32)) (i j : Nat) (v : BitVec 32),
      j ≠ i → rdReg (wrReg rf i v) j = rdReg rf j
  | [], _, _, _, _ => rfl
  | _ :: _, 0, 0, _, hne => absurd rfl hne
  | _ :: xs, 0, _ + 1, _, _ => rfl
  | x :: _, _ + 1, 0, _, _ => rfl
  | _ :: xs, i + 1, j + 1, v, hne => rdReg_wrReg_ne xs i j v (by omega)
private theorem validLaunch_threads {L : Launch} (hv : validLaunch L) :
    L.threads = 256 * L.gridX ∧ L.gridX < pow22 := by
  rcases hv with ⟨hbt, _, hgx_lt, hgY, hgZ, _, _, _⟩
  refine ⟨?_, hgx_lt⟩
  simp [Launch.threads, Launch.workgroups, hbt, hgY, hgZ]
  omega

/-- Symbolic execution of the 27-instruction address-setup prefix (`pc = 0..26`) of `execInsts`:
computes `v[4:5] = baseA + 4 * g`, `v[6:7] = baseB + 4 * g`, `v[8:9] = baseOut + 4 * g`, with
zero events and empty `pendingLoads`. -/
private theorem exec_setup_27 {L : Launch} {mem0 : Mem0} {g baseA baseB baseOut : Nat}
    (hg : g < 256 * L.gridX)
    (hgx : L.gridX < pow22)
    (hpA : ptr64At L 0 = some baseA)
    (hpB : ptr64At L 8 = some baseB)
    (hpO : ptr64At L 16 = some baseOut)
    (hfitA : baseA + 1024 * L.gridX ≤ pow32 * pow32)
    (hfitB : baseB + 1024 * L.gridX ≤ pow32 * pow32)
    (hfitO : baseOut + 1024 * L.gridX ≤ pow32 * pow32) :
    ∃ sg27 vg27 t9_27 cy27 wm27,
      runAddList mem0 0 (initAddRegs L g) (execInsts.take 27) =
        (⟨sg27, vg27, t9_27, cy27, wm27, [], false⟩, []) ∧
      vg27.length = 16 ∧
      pair64 (rdReg vg27 4) (rdReg vg27 5) = baseA + 4 * g ∧
      pair64 (rdReg vg27 6) (rdReg vg27 7) = baseB + 4 * g ∧
      pair64 (rdReg vg27 8) (rdReg vg27 9) = baseOut + 4 * g := by
  unfold ptr64At at hpA hpB hpO
  cases hk0 : L.kernargs 0 <;> cases hk4 : L.kernargs 4 <;> rw [hk0, hk4] at hpA <;> try contradiction
  cases hk8 : L.kernargs 8 <;> cases hk12 : L.kernargs 12 <;> rw [hk8, hk12] at hpB <;> try contradiction
  cases hk16 : L.kernargs 16 <;> cases hk20 : L.kernargs 20 <;> rw [hk16, hk20] at hpO <;> try contradiction
  rename_i aLo aHi bLo bHi oLo oHi
  injection hpA with hAeq
  injection hpB with hBeq
  injection hpO with hOeq
  have hand := and_0x3ff_mod256 g
  have hwg_lt : g / 256 < pow32 := lt_pow32_of_grid (by omega) hgx
  have hwg256_lt : (g / 256) * 256 < pow32 := lt_pow32_of_grid (by omega) hgx
  have hg_lt : g < pow32 := lt_pow32_of_grid (by omega) hgx
  have h4g_lt : 4 * g < pow32 := lt_pow32_of_grid (by omega) hgx
  have hmod_lt : g % 256 < pow32 := lt_pow32_of_lt_1024 (by omega)
  have hwg_shl : ((BitVec.ofNat 32 (g / 256)).toNat * 256) % pow32 = (g / 256) * 256 := by
    rw [bitvec32_toNat_ofNat, Nat.mod_eq_of_lt hwg_lt, Nat.mod_eq_of_lt hwg256_lt]
  have hi_sum : (((BitVec.ofNat 32 ((g / 256) * 256)).toNat +
      (BitVec.ofNat 32 (g % 256)).toNat) % pow32) = g := by
    rw [bitvec32_toNat_ofNat, Nat.mod_eq_of_lt hwg256_lt,
        bitvec32_toNat_ofNat, Nat.mod_eq_of_lt hmod_lt]
    have hsum_eq : (g / 256) * 256 + g % 256 = g := by omega
    rw [hsum_eq, Nat.mod_eq_of_lt hg_lt]
  have hoff_shl : ((BitVec.ofNat 32 g).toNat * 4) % pow32 = 4 * g := by
    rw [bitvec32_toNat_ofNat, Nat.mod_eq_of_lt hg_lt]
    have hmul4 : g * 4 = 4 * g := by omega
    rw [hmul4, Nat.mod_eq_of_lt h4g_lt]
  have hoff_val : (BitVec.ofNat 32 (4 * g)).toNat = 4 * g := by
    rw [bitvec32_toNat_ofNat, Nat.mod_eq_of_lt h4g_lt]
  have hsplit27 : execInsts.take 27 =
      (execInsts.take 15) ++ ((execInsts.drop 15).take 12) := rfl
  have hsplit15 : execInsts.take 15 =
      (execInsts.take 11) ++ ((execInsts.drop 11).take 4) := rfl
  have hst11 : runAddList mem0 0 (initAddRegs L g) (execInsts.take 11) =
      ({ sgpr := [0#32, 0#32, aLo, aHi, bLo, bHi, oLo, oHi, aLo, aHi, bLo, bHi, oLo, oHi, 0#32, 0#32],
         vgpr := [BitVec.ofNat 32 (g % 256), BitVec.ofNat 32 (g % 256), 0#32, 0#32, 0#32, 0#32, 0#32, 0#32,
                  0#32, 0#32, 0#32, 0#32, 0#32, 0#32, 0#32, 0#32],
         ttmp9 := BitVec.ofNat 32 (g / 256),
         carry := 0, waveMode25 := true, pendingLoads := [], halted := false }, []) := by
    unfold initAddRegs
    rw [hk0, hk4, hk8, hk12, hk16, hk20]
    dsimp only [Option.getD, execInsts, execBlocks, List.map, List.foldr, List.append, List.take,
      runAddList, stepAddInst, rdReg, wrReg, List.set, hasPendingVgpr, List.any, Bool.or]
    rw [hand]
    rfl
  have hst15 : runAddList mem0 0 (initAddRegs L g) (execInsts.take 15) =
      ({ sgpr := [0#32, 0#32, aLo, aHi, bLo, bHi, oLo, oHi, aLo, aHi, bLo, bHi, oLo, oHi,
                  BitVec.ofNat 32 (g / 256), BitVec.ofNat 32 ((g / 256) * 256)],
         vgpr := [BitVec.ofNat 32 (g % 256), BitVec.ofNat 32 (4 * g), BitVec.ofNat 32 g, 0#32, 0#32, 0#32, 0#32, 0#32,
                  0#32, 0#32, 0#32, 0#32, 0#32, 0#32, 0#32, 0#32],
         ttmp9 := BitVec.ofNat 32 (g / 256),
         carry := 0, waveMode25 := true, pendingLoads := [], halted := false }, []) := by
    rw [hsplit15, runAddList_append, hst11]
    have hlen11 : (execInsts.take 11).length = 11 := rfl
    rw [hlen11]
    dsimp only [execInsts, execBlocks, List.map, List.foldr, List.append, List.drop, List.take,
      runAddList, stepAddInst, rdReg, wrReg, List.set, hasPendingVgpr, List.any, Bool.or, List.nil_append]
    rw [pow2_8, pow2_2, hwg_shl, hi_sum, hoff_shl]
  have h4g_bound : 4 * g < 1024 * L.gridX := by omega
  let vg27_val : List (BitVec 32) := [
    BitVec.ofNat 32 (g % 256), BitVec.ofNat 32 (4 * g), oLo, oHi,
    BitVec.ofNat 32 ((aLo.toNat + 4 * g) % pow32),
    BitVec.ofNat 32 ((aHi.toNat + (aLo.toNat + 4 * g) / pow32) % pow32),
    BitVec.ofNat 32 ((bLo.toNat + 4 * g) % pow32),
    BitVec.ofNat 32 ((bHi.toNat + (bLo.toNat + 4 * g) / pow32) % pow32),
    BitVec.ofNat 32 ((oLo.toNat + 4 * g) % pow32),
    BitVec.ofNat 32 ((oHi.toNat + (oLo.toNat + 4 * g) / pow32) % pow32),
    0#32, 0#32, 0#32, 0#32, 0#32, 0#32
  ]
  have hst27 : runAddList mem0 0 (initAddRegs L g) (execInsts.take 27) =
      (⟨[0#32, 0#32, aLo, aHi, bLo, bHi, oLo, oHi, aLo, aHi, bLo, bHi, oLo, oHi,
         BitVec.ofNat 32 (g / 256), BitVec.ofNat 32 ((g / 256) * 256)],
        vg27_val, BitVec.ofNat 32 (g / 256),
        (oHi.toNat + (oLo.toNat + 4 * g) / pow32) / pow32, true, [], false⟩, []) := by
    rw [hsplit27, runAddList_append, hst15]
    have hlen15 : (execInsts.take 15).length = 15 := rfl
    rw [hlen15]
    dsimp only [vg27_val, execInsts, execBlocks, List.map, List.foldr, List.append, List.drop, List.take,
      runAddList, stepAddInst, rdReg, wrReg, List.set, hasPendingVgpr, List.any, Bool.or, List.nil_append]
    rw [hoff_val]
  refine ⟨_, vg27_val, _, _, _, hst27, rfl, ?_, ?_, ?_⟩
  · dsimp only [vg27_val, rdReg]
    exact pair64_carry_add hAeq (Nat.lt_of_lt_of_le (Nat.add_lt_add_left h4g_bound baseA) hfitA)
  · dsimp only [vg27_val, rdReg]
    exact pair64_carry_add hBeq (Nat.lt_of_lt_of_le (Nat.add_lt_add_left h4g_bound baseB) hfitB)
  · dsimp only [vg27_val, rdReg]
    exact pair64_carry_add hOeq (Nat.lt_of_lt_of_le (Nat.add_lt_add_left h4g_bound baseOut) hfitO)

/-- Symbolic execution of one `global_load_b32` instruction with opaque address/data variables. -/
private theorem run_globalLoadB32_one {mem0 : Mem0} {pc vd va addr : Nat} {w : BitVec 32}
    {sg vg : List (BitVec 32)} {t9 : BitVec 32} {cy : Nat} {wm : Bool}
    {pl : List (Nat × BitVec 32)}
    (hpend : (hasPendingVgpr pl va || hasPendingVgpr pl (va + 1) || hasPendingVgpr pl vd) = false)
    (haddr : pair64 (rdReg vg va) (rdReg vg (va + 1)) = addr)
    (hrd : readDword4 mem0 addr = some w) :
    runAddList mem0 pc ⟨sg, vg, t9, cy, wm, pl, false⟩ [.globalLoadB32 vd va] =
      (⟨sg, vg, t9, cy, wm, pl ++ [(vd, w)], false⟩, readEvs pc addr w) := by
  dsimp only [runAddList, stepAddInst, List.append_nil]
  rw [hpend, haddr, hrd]
  rfl

/-- Symbolic execution of one `global_store_b32` instruction with opaque address/data variables. -/
private theorem run_globalStoreB32_one {mem0 : Mem0} {pc va vs addr : Nat} {w : BitVec 32}
    {sg vg : List (BitVec 32)} {t9 : BitVec 32} {cy : Nat} {wm : Bool}
    (haddr : pair64 (rdReg vg va) (rdReg vg (va + 1)) = addr)
    (hwr : writableDword4 mem0 addr = true)
    (hval : rdReg vg vs = w) :
    runAddList mem0 pc ⟨sg, vg, t9, cy, wm, [], false⟩ [.globalStoreB32 va vs] =
      (⟨sg, vg, t9, cy, wm, [], false⟩, writeEvs pc addr w) := by
  dsimp only [runAddList, stepAddInst, hasPendingVgpr, List.any, Bool.or, List.append_nil]
  rw [haddr, hwr, hval]
  rfl

/-- Closed-form characterization of `execTrace L mem0 g s` at all 5 checkpoints `s ∈ {0, 28, 29, 32, 33}`
derived directly from stepping the 33-instruction `AddInst` semantics. -/
private theorem execTrace_at_checkpoints {L : Launch} {mem0 : Mem0} {g baseA baseB baseOut : Nat}
    {va vb : BitVec 32}
    (hg : g < 256 * L.gridX)
    (hgx : L.gridX < pow22)
    (hpA : ptr64At L 0 = some baseA)
    (hpB : ptr64At L 8 = some baseB)
    (hpO : ptr64At L 16 = some baseOut)
    (halA : baseA % 4 = 0) (halB : baseB % 4 = 0) (halO : baseOut % 4 = 0)
    (hfitA : baseA + 1024 * L.gridX ≤ pow32 * pow32)
    (hfitB : baseB + 1024 * L.gridX ≤ pow32 * pow32)
    (hfitO : baseOut + 1024 * L.gridX ≤ pow32 * pow32)
    (hdwA : hasDword mem0 (baseA + 4 * g) va)
    (hdwB : hasDword mem0 (baseB + 4 * g) vb)
    (hallocO : allocDword mem0 (baseOut + 4 * g)) :
    execTrace L mem0 g 0 = [] ∧
    execTrace L mem0 g 28 = readEvs 27 (baseA + 4 * g) va ∧
    execTrace L mem0 g 29 = readEvs 27 (baseA + 4 * g) va ++ readEvs 28 (baseB + 4 * g) vb ∧
    execTrace L mem0 g 32 =
      readEvs 27 (baseA + 4 * g) va ++ readEvs 28 (baseB + 4 * g) vb ++
      writeEvs 31 (baseOut + 4 * g) (ieeeAddF32 va vb) ∧
    execTrace L mem0 g 33 =
      readEvs 27 (baseA + 4 * g) va ++ readEvs 28 (baseB + 4 * g) vb ++
      writeEvs 31 (baseOut + 4 * g) (ieeeAddF32 va vb) ++ [⟨32, .exit⟩] := by
  rcases exec_setup_27 (mem0 := mem0) hg hgx hpA hpB hpO hfitA hfitB hfitO with
    ⟨sg27, vg27, t9_27, cy27, wm27, hr27, hvlen27, hp45, hp67, hp89⟩
  have hal4A : (baseA + 4 * g) % 4 = 0 := by
    clear hg hgx hfitA hfitB hfitO; omega
  have hal4B : (baseB + 4 * g) % 4 = 0 := by
    clear hg hgx hfitA hfitB hfitO; omega
  have hal4O : (baseOut + 4 * g) % 4 = 0 := by
    clear hg hgx hfitA hfitB hfitO; omega
  have hrdA : readDword4 mem0 (baseA + 4 * g) = some va :=
    readDword4_of_hasDword hal4A hdwA
  have hrdB : readDword4 mem0 (baseB + 4 * g) = some vb :=
    readDword4_of_hasDword hal4B hdwB
  have hwrO : writableDword4 mem0 (baseOut + 4 * g) = true :=
    writableDword4_of_allocDword hal4O hallocO
  have hv1_lt : 1 < vg27.length := by rw [hvlen27]; decide
  have hv2_lt : 2 < (wrReg vg27 1 va).length := by
    unfold wrReg; rw [List.length_set, hvlen27]; decide
  have hv3_lt : 3 < (wrReg (wrReg vg27 1 va) 2 vb).length := by
    unfold wrReg; rw [List.length_set, List.length_set, hvlen27]; decide
  have hcommit_v1 : rdReg (wrReg (wrReg vg27 1 va) 2 vb) 1 = va := by
    rw [rdReg_wrReg_ne _ 2 1 vb (by decide), rdReg_wrReg_self _ 1 va hv1_lt]
  have hcommit_v2 : rdReg (wrReg (wrReg vg27 1 va) 2 vb) 2 = vb :=
    rdReg_wrReg_self _ 2 vb hv2_lt
  have htake28 : execInsts.take 28 = execInsts.take 27 ++ [.globalLoadB32 1 4] := rfl
  have htake29 : execInsts.take 29 = execInsts.take 28 ++ [.globalLoadB32 2 6] := rfl
  have htake30 : execInsts.take 30 = execInsts.take 29 ++ [.sWaitLoadcnt 0] := rfl
  have htake31 : execInsts.take 31 = execInsts.take 30 ++ [.vAddF32 3 1 2] := rfl
  have htake32 : execInsts.take 32 = execInsts.take 31 ++ [.globalStoreB32 8 3] := rfl
  have htake33 : execInsts.take 33 = execInsts.take 32 ++ [.sEndpgm] := rfl
  have hlen27 : (execInsts.take 27).length = 27 := rfl
  have hlen28 : (execInsts.take 28).length = 28 := rfl
  have hlen29 : (execInsts.take 29).length = 29 := rfl
  have hlen30 : (execInsts.take 30).length = 30 := rfl
  have hlen31 : (execInsts.take 31).length = 31 := rfl
  have hlen32 : (execInsts.take 32).length = 32 := rfl
  have hr28 : runAddList mem0 0 (initAddRegs L g) (execInsts.take 28) =
      (⟨sg27, vg27, t9_27, cy27, wm27, [(1, va)], false⟩,
       readEvs 27 (baseA + 4 * g) va) := by
    rw [htake28, runAddList_append, hlen27, hr27]
    dsimp only [List.nil_append]
    exact run_globalLoadB32_one (vd := 1) (va := 4) (pl := []) rfl hp45 hrdA
  have hr29 : runAddList mem0 0 (initAddRegs L g) (execInsts.take 29) =
      (⟨sg27, vg27, t9_27, cy27, wm27, [(1, va), (2, vb)], false⟩,
       readEvs 27 (baseA + 4 * g) va ++ readEvs 28 (baseB + 4 * g) vb) := by
    rw [htake29, runAddList_append, hlen28, hr28]
    dsimp only []
    rw [run_globalLoadB32_one (vd := 2) (va := 6) (pl := [(1, va)]) rfl hp67 hrdB]
    rfl
  have hr30 : runAddList mem0 0 (initAddRegs L g) (execInsts.take 30) =
      (⟨sg27, wrReg (wrReg vg27 1 va) 2 vb, t9_27, cy27, wm27, [], false⟩,
       readEvs 27 (baseA + 4 * g) va ++ readEvs 28 (baseB + 4 * g) vb) := by
    rw [htake30, runAddList_append, hlen29, hr29]
    dsimp only [runAddList, stepAddInst, commitLoads]
    simp only [List.append_nil]
  have hr31_raw : runAddList mem0 0 (initAddRegs L g) (execInsts.take 31) =
      (⟨sg27, wrReg (wrReg (wrReg vg27 1 va) 2 vb) 3
          (ieeeAddF32 (rdReg (wrReg (wrReg vg27 1 va) 2 vb) 1)
                      (rdReg (wrReg (wrReg vg27 1 va) 2 vb) 2)),
        t9_27, cy27, wm27, [], false⟩,
       readEvs 27 (baseA + 4 * g) va ++ readEvs 28 (baseB + 4 * g) vb) := by
    rw [htake31, runAddList_append, hlen30, hr30]
    dsimp only [runAddList, stepAddInst, hasPendingVgpr, List.any, Bool.or]
    simp only [List.append_nil]
  have hadd_args :
      ieeeAddF32 (rdReg (wrReg (wrReg vg27 1 va) 2 vb) 1)
                 (rdReg (wrReg (wrReg vg27 1 va) 2 vb) 2) =
        ieeeAddF32 va vb := by
    rw [hcommit_v1, hcommit_v2]
  generalize hvc : ieeeAddF32 va vb = vc at hadd_args ⊢
  have hr31 : runAddList mem0 0 (initAddRegs L g) (execInsts.take 31) =
      (⟨sg27, wrReg (wrReg (wrReg vg27 1 va) 2 vb) 3 vc, t9_27, cy27, wm27, [], false⟩,
       readEvs 27 (baseA + 4 * g) va ++ readEvs 28 (baseB + 4 * g) vb) := by
    rw [hadd_args] at hr31_raw
    exact hr31_raw
  have hcommit_v3 : rdReg (wrReg (wrReg (wrReg vg27 1 va) 2 vb) 3 vc) 3 = vc :=
    rdReg_wrReg_self _ 3 vc hv3_lt
  have hcommit_p89 :
      pair64 (rdReg (wrReg (wrReg (wrReg vg27 1 va) 2 vb) 3 vc) 8)
             (rdReg (wrReg (wrReg (wrReg vg27 1 va) 2 vb) 3 vc) 9) =
        baseOut + 4 * g := by
    have h8 : rdReg (wrReg (wrReg (wrReg vg27 1 va) 2 vb) 3 vc) 8 = rdReg vg27 8 := by
      rw [rdReg_wrReg_ne _ 3 8 _ (by decide), rdReg_wrReg_ne _ 2 8 _ (by decide),
          rdReg_wrReg_ne _ 1 8 _ (by decide)]
    have h9 : rdReg (wrReg (wrReg (wrReg vg27 1 va) 2 vb) 3 vc) 9 = rdReg vg27 9 := by
      rw [rdReg_wrReg_ne _ 3 9 _ (by decide), rdReg_wrReg_ne _ 2 9 _ (by decide),
          rdReg_wrReg_ne _ 1 9 _ (by decide)]
    rw [h8, h9, hp89]
  have hr32 : runAddList mem0 0 (initAddRegs L g) (execInsts.take 32) =
      (⟨sg27, wrReg (wrReg (wrReg vg27 1 va) 2 vb) 3 vc, t9_27, cy27, wm27, [], false⟩,
       readEvs 27 (baseA + 4 * g) va ++ readEvs 28 (baseB + 4 * g) vb ++
       writeEvs 31 (baseOut + 4 * g) vc) := by
    rw [htake32, runAddList_append, hlen31, hr31]
    dsimp only []
    rw [run_globalStoreB32_one hcommit_p89 hwrO hcommit_v3]
  have hr33 : runAddList mem0 0 (initAddRegs L g) (execInsts.take 33) =
      (⟨sg27, wrReg (wrReg (wrReg vg27 1 va) 2 vb) 3 vc, t9_27, cy27, wm27, [], true⟩,
       readEvs 27 (baseA + 4 * g) va ++ readEvs 28 (baseB + 4 * g) vb ++
       writeEvs 31 (baseOut + 4 * g) vc ++ [⟨32, .exit⟩]) := by
    rw [htake33, runAddList_append, hlen32, hr32]
    dsimp only [runAddList, stepAddInst, List.isEmpty, List.append_nil]
    rfl
  exact ⟨rfl, congrArg Prod.snd hr28, congrArg Prod.snd hr29, congrArg Prod.snd hr32, congrArg Prod.snd hr33⟩

private def nextCheckpoint : Nat → Nat
  | 0 => 28
  | 28 => 29
  | 29 => 32
  | _ => 33

private theorem mem_readEvs {pc addr : Nat} {w : BitVec 32} {ev : ThreadEvent}
    (h : ev ∈ readEvs pc addr w) :
    ∃ b < 4, ev = ⟨pc, .memRead (gByte (addr + b)) w⟩ := by
  simp only [readEvs, List.mem_cons, List.not_mem_nil, or_false] at h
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

private theorem sumTraceLen_le {tr : Nat → List ThreadEvent} {n k : Nat}
    (hb : ∀ g < n, (tr g).length ≤ k) :
    sumTraceLen tr n ≤ k * n := by
  induction n with
  | zero => simp [sumTraceLen]
  | succ m ih =>
    have hm := ih (fun g hg => hb g (by omega))
    have hlast := hb m (by omega)
    simp [sumTraceLen, Nat.mul_succ]
    omega

private theorem sumTraceLen_eq {tr tr' : Nat → List ThreadEvent} :
    ∀ n, (∀ g < n, tr' g = tr g) → sumTraceLen tr n = sumTraceLen tr' n
  | 0, _ => rfl
  | m + 1, heq => by
    have hm := heq m (by omega)
    simp [sumTraceLen, hm, sumTraceLen_eq m (fun g hg => heq g (by omega))]

private theorem sumTraceLen_point_lt {tr tr' : Nat → List ThreadEvent} {n g₀ : Nat}
    (hg₀ : g₀ < n) (hlt : (tr g₀).length < (tr' g₀).length)
    (heq : ∀ g < n, g ≠ g₀ → tr' g = tr g) :
    sumTraceLen tr n < sumTraceLen tr' n := by
  induction n with
  | zero => omega
  | succ m ih =>
    simp [sumTraceLen]
    by_cases hgm : g₀ = m
    · subst hgm
      have hsame := sumTraceLen_eq g₀ (fun g hg => heq g (by omega) (by omega))
      omega
    · have hlt_m := ih (by omega) (fun g hg hne => heq g (by omega) hne)
      have hm_eq := heq m (by omega) (by omega)
      rw [hm_eq]
      omega

private theorem exists_unexited {tr : Nat → List ThreadEvent} :
    ∀ n, ¬ (∀ g < n, ∃ ev ∈ tr g, ev.kind = .exit) →
      ∃ g < n, ¬ (∃ ev ∈ tr g, ev.kind = .exit)
  | 0, h => False.elim (h (fun _ hg => by omega))
  | m + 1, h => by
    by_cases hm : ∃ ev ∈ tr m, ev.kind = .exit
    · have hsub : ¬ (∀ g < m, ∃ ev ∈ tr g, ev.kind = .exit) := by
        intro hall
        apply h
        intro g hg
        by_cases hgm : g = m
        · subst hgm; exact hm
        · exact hall g (by omega)
      rcases exists_unexited m hsub with ⟨g, hg, hne⟩
      exact ⟨g, by omega, hne⟩
    · exact ⟨m, by omega, hm⟩

private theorem checkpoint_event_inv {L : Launch} {mem0 : Mem0}
    {g s baseA baseB baseOut : Nat} {va vb : BitVec 32}
    (hcp : validCheckpoint s)
    (hcf : execTrace L mem0 g 0 = [] ∧
      execTrace L mem0 g 28 = readEvs 27 (baseA + 4 * g) va ∧
      execTrace L mem0 g 29 = readEvs 27 (baseA + 4 * g) va ++ readEvs 28 (baseB + 4 * g) vb ∧
      execTrace L mem0 g 32 =
        readEvs 27 (baseA + 4 * g) va ++ readEvs 28 (baseB + 4 * g) vb ++
        writeEvs 31 (baseOut + 4 * g) (ieeeAddF32 va vb) ∧
      execTrace L mem0 g 33 =
        readEvs 27 (baseA + 4 * g) va ++ readEvs 28 (baseB + 4 * g) vb ++
        writeEvs 31 (baseOut + 4 * g) (ieeeAddF32 va vb) ++ [⟨32, .exit⟩]) :
    (execTrace L mem0 g s).length ≤ 13 ∧
    (∀ ev ∈ execTrace L mem0 g s, ∀ r, ev.kind ≠ .ub r) ∧
    (∀ ev ∈ execTrace L mem0 g s, ∀ loc v, ev.kind = .memWrite loc v →
      ∃ b < 4, loc = gByte (baseOut + 4 * g + b) ∧ v = ieeeAddF32 va vb) ∧
    (∀ ev ∈ execTrace L mem0 g s, ∀ loc v, ev.kind = .memRead loc v →
      (∃ b < 4, loc = gByte (baseA + 4 * g + b)) ∨ (∃ b < 4, loc = gByte (baseB + 4 * g + b))) ∧
    ((∃ ev ∈ execTrace L mem0 g s, ev.kind = .exit) ↔ s = 33) := by
  rcases hcf with ⟨he0, he28, he29, he32, he33⟩
  rcases hcp with rfl | rfl | rfl | rfl | rfl
  · rw [he0]; simp
  · rw [he28]
    refine ⟨by simp [readEvs], ?_, ?_, ?_, ?_⟩
    · intro ev hev r; rcases mem_readEvs hev with ⟨_, _, rfl⟩; simp
    · intro ev hev _ _ hw; rcases mem_readEvs hev with ⟨_, _, rfl⟩; simp at hw
    · intro ev hev _ _ hr
      rcases mem_readEvs hev with ⟨b, hb, rfl⟩
      simp at hr
      exact Or.inl ⟨b, hb, hr.1.symm⟩
    · constructor
      · rintro ⟨ev, hev, hx⟩; rcases mem_readEvs hev with ⟨_, _, rfl⟩; simp at hx
      · intro h; omega
  · rw [he29]
    refine ⟨by simp [readEvs], ?_, ?_, ?_, ?_⟩
    · intro ev hev r
      rcases List.mem_append.mp hev with h1 | h2
      · rcases mem_readEvs h1 with ⟨_, _, rfl⟩; simp
      · rcases mem_readEvs h2 with ⟨_, _, rfl⟩; simp
    · intro ev hev _ _ hw
      rcases List.mem_append.mp hev with h1 | h2
      · rcases mem_readEvs h1 with ⟨_, _, rfl⟩; simp at hw
      · rcases mem_readEvs h2 with ⟨_, _, rfl⟩; simp at hw
    · intro ev hev _ _ hr
      rcases List.mem_append.mp hev with h1 | h2
      · rcases mem_readEvs h1 with ⟨b, hb, rfl⟩; simp at hr; exact Or.inl ⟨b, hb, hr.1.symm⟩
      · rcases mem_readEvs h2 with ⟨b, hb, rfl⟩; simp at hr; exact Or.inr ⟨b, hb, hr.1.symm⟩
    · constructor
      · rintro ⟨ev, hev, hx⟩
        rcases List.mem_append.mp hev with h1 | h2
        · rcases mem_readEvs h1 with ⟨_, _, rfl⟩; simp at hx
        · rcases mem_readEvs h2 with ⟨_, _, rfl⟩; simp at hx
      · intro h; omega
  · rw [he32]
    refine ⟨by simp [readEvs, writeEvs], ?_, ?_, ?_, ?_⟩
    · intro ev hev r
      rcases List.mem_append.mp hev with h12 | h3
      · rcases List.mem_append.mp h12 with h1 | h2
        · rcases mem_readEvs h1 with ⟨_, _, rfl⟩; simp
        · rcases mem_readEvs h2 with ⟨_, _, rfl⟩; simp
      · rcases mem_writeEvs h3 with ⟨_, _, rfl⟩; simp
    · intro ev hev _ _ hw
      rcases List.mem_append.mp hev with h12 | h3
      · rcases List.mem_append.mp h12 with h1 | h2
        · rcases mem_readEvs h1 with ⟨_, _, rfl⟩; simp at hw
        · rcases mem_readEvs h2 with ⟨_, _, rfl⟩; simp at hw
      · rcases mem_writeEvs h3 with ⟨b, hb, rfl⟩
        simp at hw
        exact ⟨b, hb, hw.1.symm, hw.2.symm⟩
    · intro ev hev _ _ hr
      rcases List.mem_append.mp hev with h12 | h3
      · rcases List.mem_append.mp h12 with h1 | h2
        · rcases mem_readEvs h1 with ⟨b, hb, rfl⟩; simp at hr; exact Or.inl ⟨b, hb, hr.1.symm⟩
        · rcases mem_readEvs h2 with ⟨b, hb, rfl⟩; simp at hr; exact Or.inr ⟨b, hb, hr.1.symm⟩
      · rcases mem_writeEvs h3 with ⟨_, _, rfl⟩; simp at hr
    · constructor
      · rintro ⟨ev, hev, hx⟩
        rcases List.mem_append.mp hev with h12 | h3
        · rcases List.mem_append.mp h12 with h1 | h2
          · rcases mem_readEvs h1 with ⟨_, _, rfl⟩; simp at hx
          · rcases mem_readEvs h2 with ⟨_, _, rfl⟩; simp at hx
        · rcases mem_writeEvs h3 with ⟨_, _, rfl⟩; simp at hx
      · intro h; omega
  · rw [he33]
    refine ⟨by simp [readEvs, writeEvs], ?_, ?_, ?_, ?_⟩
    · intro ev hev r
      rcases List.mem_append.mp hev with h123 | h4
      · rcases List.mem_append.mp h123 with h12 | h3
        · rcases List.mem_append.mp h12 with h1 | h2
          · rcases mem_readEvs h1 with ⟨_, _, rfl⟩; simp
          · rcases mem_readEvs h2 with ⟨_, _, rfl⟩; simp
        · rcases mem_writeEvs h3 with ⟨_, _, rfl⟩; simp
      · simp at h4; subst h4; simp
    · intro ev hev _ _ hw
      rcases List.mem_append.mp hev with h123 | h4
      · rcases List.mem_append.mp h123 with h12 | h3
        · rcases List.mem_append.mp h12 with h1 | h2
          · rcases mem_readEvs h1 with ⟨_, _, rfl⟩; simp at hw
          · rcases mem_readEvs h2 with ⟨_, _, rfl⟩; simp at hw
        · rcases mem_writeEvs h3 with ⟨b, hb, rfl⟩
          simp at hw
          exact ⟨b, hb, hw.1.symm, hw.2.symm⟩
      · simp at h4; subst h4; simp at hw
    · intro ev hev _ _ hr
      rcases List.mem_append.mp hev with h123 | h4
      · rcases List.mem_append.mp h123 with h12 | h3
        · rcases List.mem_append.mp h12 with h1 | h2
          · rcases mem_readEvs h1 with ⟨b, hb, rfl⟩; simp at hr; exact Or.inl ⟨b, hb, hr.1.symm⟩
          · rcases mem_readEvs h2 with ⟨b, hb, rfl⟩; simp at hr; exact Or.inr ⟨b, hb, hr.1.symm⟩
        · rcases mem_writeEvs h3 with ⟨_, _, rfl⟩; simp at hr
      · simp at h4; subst h4; simp at hr
    · constructor
      · intro _; rfl
      · intro _; exact ⟨⟨32, .exit⟩, by simp, rfl⟩

private theorem checkpoint_step_prefix {L : Launch} {mem0 : Mem0}
    {g s baseA baseB baseOut : Nat} {va vb : BitVec 32}
    (hcp : validCheckpoint s) (hne : s ≠ 33)
    (hcf : execTrace L mem0 g 0 = [] ∧
      execTrace L mem0 g 28 = readEvs 27 (baseA + 4 * g) va ∧
      execTrace L mem0 g 29 = readEvs 27 (baseA + 4 * g) va ++ readEvs 28 (baseB + 4 * g) vb ∧
      execTrace L mem0 g 32 =
        readEvs 27 (baseA + 4 * g) va ++ readEvs 28 (baseB + 4 * g) vb ++
        writeEvs 31 (baseOut + 4 * g) (ieeeAddF32 va vb) ∧
      execTrace L mem0 g 33 =
        readEvs 27 (baseA + 4 * g) va ++ readEvs 28 (baseB + 4 * g) vb ++
        writeEvs 31 (baseOut + 4 * g) (ieeeAddF32 va vb) ++ [⟨32, .exit⟩]) :
    validCheckpoint (nextCheckpoint s) ∧
    List.IsPrefix (execTrace L mem0 g s) (execTrace L mem0 g (nextCheckpoint s)) ∧
    (execTrace L mem0 g s).length < (execTrace L mem0 g (nextCheckpoint s)).length := by
  rcases hcf with ⟨he0, he28, he29, he32, he33⟩
  rcases hcp with rfl | rfl | rfl | rfl | rfl
  · have hn : nextCheckpoint 0 = 28 := rfl
    rw [hn]
    refine ⟨Or.inr (Or.inl rfl), ?_, ?_⟩
    · rw [he0, he28]; exact ⟨readEvs 27 (baseA + 4 * g) va, rfl⟩
    · rw [he0, he28]; simp [readEvs]
  · have hn : nextCheckpoint 28 = 29 := rfl
    rw [hn]
    refine ⟨Or.inr (Or.inr (Or.inl rfl)), ?_, ?_⟩
    · rw [he28, he29]; exact ⟨readEvs 28 (baseB + 4 * g) vb, rfl⟩
    · rw [he28, he29]; simp [readEvs]
  · have hn : nextCheckpoint 29 = 32 := rfl
    rw [hn]
    refine ⟨Or.inr (Or.inr (Or.inr (Or.inl rfl))), ?_, ?_⟩
    · rw [he29, he32]
      exact ⟨writeEvs 31 (baseOut + 4 * g) (ieeeAddF32 va vb), rfl⟩
    · rw [he29, he32]; simp [readEvs, writeEvs]
  · have hn : nextCheckpoint 32 = 33 := rfl
    rw [hn]
    refine ⟨Or.inr (Or.inr (Or.inr (Or.inr rfl))), ?_, ?_⟩
    · rw [he32, he33]; exact ⟨[⟨32, .exit⟩], rfl⟩
    · rw [he32, he33]; simp [readEvs, writeEvs]
  · exact absurd rfl hne

/-- Full 4-property `Correct` theorem (`safe`, `progress`, `terminates`, `result`, plus
realizability witnesses) for `probe_g1250_add`, proved over concrete `gfx1250` instruction
execution, IEEE-754 RNE `ieeeAddF32`, and flat 4-byte global memory with explicit non-aliasing. -/
theorem correct (L : Launch) (mem0 : Mem0) :
    Correct (kernel mem0) assumptions L mem0 (Post L mem0) where
  safe := by
    intro X hcons hunsafe
    rcases hcons with ⟨hvL, hm0X, _, _, _, _, htr, _⟩
    have ⟨hthr, hgx⟩ := validLaunch_threads hvL
    rcases hvL with ⟨_, _, _, _, _, _, _, baseA, baseB, baseOut, hpA, hpB, hpO,
      halA, halB, halO, hfitA, hfitB, hfitO, hdisjA, hdisjB⟩
    rcases hunsafe with hub | hrace | hproj | hasm
    · rcases hub with ⟨g, hg, ev, hev, r, hk⟩
      have hgN : g < 256 * L.gridX := by omega
      rcases hm0X baseA baseB baseOut hpA hpB hpO g hgN with ⟨⟨va, hva⟩, ⟨vb, hvb⟩, hao⟩
      have hcf := execTrace_at_checkpoints hgN hgx hpA hpB hpO halA halB halO
        hfitA hfitB hfitO hva hvb hao
      rcases htr g hg with ⟨s, hcp, hseq⟩
      rw [hseq] at hev
      exact (checkpoint_event_inv hcp hcf).2.1 ev hev r hk
    · rcases hrace with ⟨g₁, hg₁, g₂, hg₂, hne, e₁, he₁, e₂, he₂, loc, v₁, hw₁, hrw₂⟩
      have hg₁N : g₁ < 256 * L.gridX := by omega
      have hg₂N : g₂ < 256 * L.gridX := by omega
      rcases hm0X baseA baseB baseOut hpA hpB hpO g₁ hg₁N with ⟨⟨va₁, hva₁⟩, ⟨vb₁, hvb₁⟩, hao₁⟩
      rcases hm0X baseA baseB baseOut hpA hpB hpO g₂ hg₂N with ⟨⟨va₂, hva₂⟩, ⟨vb₂, hvb₂⟩, hao₂⟩
      have hcf₁ := execTrace_at_checkpoints hg₁N hgx hpA hpB hpO halA halB halO
        hfitA hfitB hfitO hva₁ hvb₁ hao₁
      have hcf₂ := execTrace_at_checkpoints hg₂N hgx hpA hpB hpO halA halB halO
        hfitA hfitB hfitO hva₂ hvb₂ hao₂
      rcases htr g₁ hg₁ with ⟨s₁, hcp₁, hs₁⟩
      rcases htr g₂ hg₂ with ⟨s₂, hcp₂, hs₂⟩
      rw [hs₁] at he₁; rw [hs₂] at he₂
      rcases (checkpoint_event_inv hcp₁ hcf₁).2.2.1 e₁ he₁ loc v₁ hw₁ with ⟨b₁, hb₁, hloc₁, _⟩
      rcases hrw₂ with ⟨v₂, hw₂⟩ | ⟨v₂, hr₂⟩
      · rcases (checkpoint_event_inv hcp₂ hcf₂).2.2.1 e₂ he₂ loc v₂ hw₂ with ⟨b₂, hb₂, hloc₂, _⟩
        rw [hloc₁] at hloc₂
        simp only [gByte, MemLoc.mk.injEq] at hloc₂
        omega
      · rcases (checkpoint_event_inv hcp₂ hcf₂).2.2.2.1 e₂ he₂ loc v₂ hr₂ with
          ⟨b₂, hb₂, hlocA⟩ | ⟨b₂, hb₂, hlocB⟩
        · rw [hloc₁] at hlocA
          simp only [gByte, MemLoc.mk.injEq] at hlocA
          unfold disjointBytes at hdisjA
          omega
        · rw [hloc₁] at hlocB
          simp only [gByte, MemLoc.mk.injEq] at hlocB
          unfold disjointBytes at hdisjB
          omega
    · exact hproj exec_projects_to_asmProg
    · exact hasm asm_lifetime_safe
  progress := by
    intro X ⟨hcons, hmax⟩
    rcases hcons with ⟨hvL, hm0X, _, _, hund, hsize, htr, hout⟩
    have ⟨hthr, hgx⟩ := validLaunch_threads hvL
    by_cases hall : ∀ g < L.threads, ∃ ev ∈ X.tr g, ev.kind = .exit
    · exact ⟨hund, hall⟩
    · rcases exists_unexited L.threads hall with ⟨g₀, hg₀, hnoexit⟩
      have hvL_copy := hvL
      rcases hvL_copy with ⟨_, _, _, _, _, _, _, baseA, baseB, baseOut, hpA, hpB, hpO,
        halA, halB, halO, hfitA, hfitB, hfitO, _, _⟩
      have hg₀N : g₀ < 256 * L.gridX := by omega
      rcases hm0X baseA baseB baseOut hpA hpB hpO g₀ hg₀N with ⟨⟨va, hva⟩, ⟨vb, hvb⟩, hao⟩
      have hcf := execTrace_at_checkpoints hg₀N hgx hpA hpB hpO halA halB halO
        hfitA hfitB hfitO hva hvb hao
      rcases htr g₀ hg₀ with ⟨s₀, hcp₀, hs₀_eq⟩
      have hs₀_ne33 : s₀ ≠ 33 := by
        intro h33
        apply hnoexit
        rw [hs₀_eq]
        exact (checkpoint_event_inv hcp₀ hcf).2.2.2.2.mpr h33
      have ⟨hcpNext, hpref, hlen_lt⟩ := checkpoint_step_prefix hcp₀ hs₀_ne33 hcf
      let tr' : Nat → List ThreadEvent := fun g =>
        if g = g₀ then execTrace L mem0 g₀ (nextCheckpoint s₀) else X.tr g
      let Y : Execution := {
        tr := tr',
        size := fun L' => sumTraceLen tr' L'.threads,
        undrainedAsync := 0
      }
      have hconsY : (kernel mem0).consistent L assumptions mem0 Y := by
        refine ⟨hvL, hm0X, rfl, rfl, rfl, rfl, ?_, ?_⟩
        · intro g hg
          by_cases hgg : g = g₀
          · subst hgg; exact ⟨nextCheckpoint s₀, hcpNext, by simp [Y, tr']⟩
          · rcases htr g hg with ⟨s, hs, hseq⟩
            exact ⟨s, hs, by simp [Y, tr', hgg, hseq]⟩
        · intro g hg
          have hgne : g ≠ g₀ := by omega
          simp [Y, tr', hgne, hout g hg]
      have hleXY : (kernel mem0).le X Y := by
        intro g
        by_cases hgg : g = g₀
        · subst hgg; simp [Y, tr', hs₀_eq]; exact hpref
        · simp [Y, tr', hgg]
      have hlt_g₀ : (X.tr g₀).length < (tr' g₀).length := by
        simp [tr', hs₀_eq, hlen_lt]
      have hlt_size : X.size L < Y.size L := by
        rw [hsize]
        exact sumTraceLen_point_lt hg₀ hlt_g₀ (fun g _ hne => by simp [tr', hne])
      have hle_size := hmax Y hconsY hleXY
      omega
  terminates := by
    refine ⟨13 * L.threads, ?_⟩
    intro X hcons
    rcases hcons with ⟨hvL, hm0X, _, _, _, hsize, htr, _⟩
    have ⟨hthr, hgx⟩ := validLaunch_threads hvL
    rcases hvL with ⟨_, _, _, _, _, _, _, baseA, baseB, baseOut, hpA, hpB, hpO,
      halA, halB, halO, hfitA, hfitB, hfitO, _, _⟩
    rw [hsize]
    refine sumTraceLen_le (fun g hg => ?_)
    have hgN : g < 256 * L.gridX := by omega
    rcases hm0X baseA baseB baseOut hpA hpB hpO g hgN with ⟨⟨va, hva⟩, ⟨vb, hvb⟩, hao⟩
    have hcf := execTrace_at_checkpoints hgN hgx hpA hpB hpO halA halB halO
      hfitA hfitB hfitO hva hvb hao
    rcases htr g hg with ⟨s, hcp, hseq⟩
    rw [hseq]
    exact (checkpoint_event_inv hcp hcf).1
  result := by
    intro X mf hcons hcomp hfin baseA baseB baseOut hpA hpB hpO
    rcases hcons with ⟨hvL, hm0X, _, _, _, _, htr, _⟩
    have ⟨hthr, hgx⟩ := validLaunch_threads hvL
    rcases hvL with ⟨_, _, _, _, _, _, _, baseA', baseB', baseOut', hpA', hpB', hpO',
      halA, halB, halO, hfitA, hfitB, hfitO, hdisjA, hdisjB⟩
    rw [hpA] at hpA'; injection hpA' with hA; subst hA
    rw [hpB] at hpB'; injection hpB' with hB; subst hB
    rw [hpO] at hpO'; injection hpO' with hO; subst hO
    refine ⟨?_, ?_⟩
    · intro g hgN
      have hg : g < L.threads := by omega
      rcases hm0X baseA baseB baseOut hpA hpB hpO g hgN with ⟨⟨va, hva⟩, ⟨vb, hvb⟩, hao⟩
      have hcf := execTrace_at_checkpoints hgN hgx hpA hpB hpO halA halB halO
        hfitA hfitB hfitO hva hvb hao
      rcases htr g hg with ⟨s, hcp, hseq⟩
      have hex := hcomp.2 g hg
      rw [hseq] at hex
      have hs33 : s = 33 := (checkpoint_event_inv hcp hcf).2.2.2.2.mp hex
      refine ⟨va, vb, hva, hvb, fun b hb => ?_⟩
      have hw_mem : ⟨31, .memWrite (gByte (baseOut + 4 * g + b)) (ieeeAddF32 va vb)⟩ ∈ X.tr g := by
        rw [hseq, hs33, hcf.2.2.2.2]
        apply List.mem_append_left
        apply List.mem_append_right
        simp only [writeEvs, List.mem_cons]
        match b with
        | 0 => exact Or.inl (by simp)
        | 1 => exact Or.inr (Or.inl rfl)
        | 2 => exact Or.inr (Or.inr (Or.inl rfl))
        | 3 => exact Or.inr (Or.inr (Or.inr (Or.inl rfl)))
        | _ + 4 => omega
      have hmf := (hfin (gByte (baseOut + 4 * g + b))).1 g hg (ieeeAddF32 va vb) ⟨_, hw_mem, rfl⟩
      have hmod : (baseOut + 4 * g + b) % 4 = b := by omega
      simp only [gByte] at hmf ⊢
      rw [hmf, hmod]
    · intro k hk
      constructor
      · refine (hfin (gByte (baseA + k))).2 (fun g hg v ⟨ev, hev, hw⟩ => ?_)
        have hgN : g < 256 * L.gridX := by omega
        rcases hm0X baseA baseB baseOut hpA hpB hpO g hgN with ⟨⟨va, hva⟩, ⟨vb, hvb⟩, hao⟩
        have hcf := execTrace_at_checkpoints hgN hgx hpA hpB hpO halA halB halO
          hfitA hfitB hfitO hva hvb hao
        rcases htr g hg with ⟨s, hcp, hseq⟩
        rw [hseq] at hev
        rcases (checkpoint_event_inv hcp hcf).2.2.1 ev hev _ v hw with ⟨b, hb, hloc, _⟩
        simp only [gByte, MemLoc.mk.injEq] at hloc
        unfold disjointBytes at hdisjA
        omega
      · refine (hfin (gByte (baseB + k))).2 (fun g hg v ⟨ev, hev, hw⟩ => ?_)
        have hgN : g < 256 * L.gridX := by omega
        rcases hm0X baseA baseB baseOut hpA hpB hpO g hgN with ⟨⟨va, hva⟩, ⟨vb, hvb⟩, hao⟩
        have hcf := execTrace_at_checkpoints hgN hgx hpA hpB hpO halA halB halO
          hfitA hfitB hfitO hva hvb hao
        rcases htr g hg with ⟨s, hcp, hseq⟩
        rw [hseq] at hev
        rcases (checkpoint_event_inv hcp hcf).2.2.1 ev hev _ v hw with ⟨b, hb, hloc, _⟩
        simp only [gByte, MemLoc.mk.injEq] at hloc
        unfold disjointBytes at hdisjB
        omega
  complete_exists := by
    rintro ⟨hvL, hm0L⟩
    have ⟨hthr, hgx⟩ := validLaunch_threads hvL
    let trFull : Nat → List ThreadEvent := fun g =>
      if g < L.threads then execTrace L mem0 g 33 else []
    refine ⟨{ tr := trFull, size := fun L' => sumTraceLen trFull L'.threads, undrainedAsync := 0 },
      ?_, ?_⟩
    · refine ⟨hvL, hm0L, rfl, rfl, rfl, rfl, ?_, ?_⟩
      · intro g hg
        exact ⟨33, Or.inr (Or.inr (Or.inr (Or.inr rfl))), by simp [trFull, hg]⟩
      · intro g hg
        have hnot : ¬ g < L.threads := by omega
        simp [trFull, hnot]
    · refine ⟨rfl, fun g hg => ?_⟩
      rcases hvL with ⟨_, _, _, _, _, _, _, baseA, baseB, baseOut, hpA, hpB, hpO,
        halA, halB, halO, hfitA, hfitB, hfitO, _, _⟩
      have hgN : g < 256 * L.gridX := by omega
      rcases hm0L baseA baseB baseOut hpA hpB hpO g hgN with ⟨⟨va, hva⟩, ⟨vb, hvb⟩, hao⟩
      have hcf := execTrace_at_checkpoints hgN hgx hpA hpB hpO halA halB halO
        hfitA hfitB hfitO hva hvb hao
      simp only [trFull, hg, ↓reduceIte]
      exact ⟨⟨32, .exit⟩, by rw [hcf.2.2.2.2]; simp, rfl⟩
  final_exists := by
    intro X hcons hcomp
    rcases hcons with ⟨hvL, hm0X, _, _, _, _, htr, _⟩
    have ⟨hthr, hgx⟩ := validLaunch_threads hvL
    rcases hvL with ⟨_, _, _, _, _, _, _, baseA, baseB, baseOut, hpA, hpB, hpO,
      halA, halB, halO, hfitA, hfitB, hfitO, _, _⟩
    let mf : FinalMem := fun loc =>
      match loc.space, loc.wg, loc.addr with
      | .global, 0, a =>
        if decide (baseOut ≤ a ∧ a < baseOut + 4 * L.threads) then
          let g := (a - baseOut) / 4
          match readDword4 mem0 (baseA + 4 * g), readDword4 mem0 (baseB + 4 * g) with
          | some va, some vb => some (some (ieeeAddF32 va vb, a % 4))
          | _, _ => mem0 loc
        else
          mem0 loc
      | _, _, _ => mem0 loc
    refine ⟨mf, fun loc => ⟨?_, ?_⟩⟩
    · intro g hg v ⟨ev, hev, hw⟩
      have hgN : g < 256 * L.gridX := by omega
      rcases hm0X baseA baseB baseOut hpA hpB hpO g hgN with ⟨⟨va, hva⟩, ⟨vb, hvb⟩, hao⟩
      have hcf := execTrace_at_checkpoints hgN hgx hpA hpB hpO halA halB halO
        hfitA hfitB hfitO hva hvb hao
      rcases htr g hg with ⟨s, hcp, hseq⟩
      rw [hseq] at hev
      rcases (checkpoint_event_inv hcp hcf).2.2.1 ev hev loc v hw with ⟨b, hb, hloc, hv_eq⟩
      subst hloc; subst hv_eq
      have hrange : baseOut ≤ baseOut + 4 * g + b ∧ baseOut + 4 * g + b < baseOut + 4 * L.threads := by
        omega
      have hdiv : ((baseOut + 4 * g + b) - baseOut) / 4 = g := by omega
      have hrdA := readDword4_of_hasDword (by omega) hva
      have hrdB := readDword4_of_hasDword (by omega) hvb
      simp [mf, gByte, hrange, hdiv, hrdA, hrdB]
    · intro hnowrite
      rcases loc with ⟨sp, wg, a⟩
      cases sp with
      | lds => rfl
      | global =>
        cases wg with
        | succ _ => rfl
        | zero =>
          by_cases hrange : baseOut ≤ a ∧ a < baseOut + 4 * L.threads
          · let g := (a - baseOut) / 4
            let b := (a - baseOut) % 4
            have hg : g < L.threads := by omega
            have hgN : g < 256 * L.gridX := by omega
            have hb : b < 4 := by omega
            have ha_eq : baseOut + 4 * g + b = a := by omega
            rcases hm0X baseA baseB baseOut hpA hpB hpO g hgN with ⟨⟨va, hva⟩, ⟨vb, hvb⟩, hao⟩
            have hcf := execTrace_at_checkpoints hgN hgx hpA hpB hpO halA halB halO
              hfitA hfitB hfitO hva hvb hao
            rcases htr g hg with ⟨s, hcp, hseq⟩
            have hex := hcomp.2 g hg
            rw [hseq] at hex
            have hs33 : s = 33 := (checkpoint_event_inv hcp hcf).2.2.2.2.mp hex
            exfalso
            apply hnowrite g hg (ieeeAddF32 va vb)
            refine ⟨⟨31, .memWrite (gByte (baseOut + 4 * g + b)) (ieeeAddF32 va vb)⟩, ?_, ?_⟩
            · rw [hseq, hs33, hcf.2.2.2.2]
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
          · simp [mf, hrange]

/-- Non-vacuous realizability (`realizable_result`) for `probe_g1250_add`. -/
theorem realizable_result (L : Launch) (mem0 : Mem0)
    (hv : validLaunch L) (hm0 : validMem0 L mem0) :
    ∃ X mf, (kernel mem0).consistent L assumptions mem0 X ∧
      (kernel mem0).complete L X ∧
      (kernel mem0).isFinal L mem0 X mf ∧
      Post L mem0 mf :=
  Correct.realizable_result (correct L mem0) ⟨hv, hm0⟩

/-- Fair-run exit guarantee (`Correct.exits`) for `probe_g1250_add`. -/
theorem exits (L : Launch) (mem0 : Mem0) {run : Nat → Execution}
    (hfair : FairRun (kernel mem0) L assumptions mem0 run) :
    ∃ n, (kernel mem0).complete L (run n) :=
  Correct.exits (correct L mem0) hfair

end AMDGPU.ProbeG1250Add
