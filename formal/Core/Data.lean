-- SPDX-License-Identifier: Apache-2.0
/-!
# Core architectural data types for AMDGPU (`gfx950` / `gfx1250`) verification

Defines launch coordinates, memory spaces and byte/dword memory maps, physical VGPR span sets
resolved across the four 256-VGPR MSB windows (`v0..v1023`), and SGPR sets (`s0..s127`).
-/

namespace AMDGPU

/-! ## PROG-LAUNCH — kernel launch geometry and initial/final memory
Statement: A kernel launch specifies grid workgroups, workgroup threads, cluster dimensions, scalar
  kernarg words, LDS allocation bytes, and initial byte-addressed global/LDS memory.

Defs: Space, MemLoc, ByteVal, Mem0, FinalMem, Launch, pow22, pow32

Source:
- docs/gpu-semantics-verifier.md §1 (A1–A6)
- docs/target-gfx1250.md §1–§2

Direction: equal
-/

/-- Memory address space: device-global HBM (`global`) or per-workgroup Local Data Share (`lds`). -/
inductive Space where
  | global
  | lds
  deriving DecidableEq, Repr

/-- Byte location in `global` (`wg = 0`) or per-workgroup `lds` (`wg = workgroup linear id`). -/
structure MemLoc where
  space : Space
  wg : Nat
  addr : Nat
  deriving DecidableEq, Repr

/-- A 32-bit word value together with the byte index `0..3` stored at a byte location. -/
abbrev ByteVal := BitVec 32 × Nat

/-- Initial memory before kernel launch (`none` = unallocated, `some none` = allocated uninitialized,
`some (some b)` = initialized byte). -/
abbrev Mem0 := MemLoc → Option (Option ByteVal)

/-- Final memory after a complete execution. -/
abbrev FinalMem := MemLoc → Option (Option ByteVal)

/-- Launch configuration of a kernel dispatch. -/
structure Launch where
  gridX : Nat := 1
  gridY : Nat := 1
  gridZ : Nat := 1
  blockThreads : Nat := 128
  clusterWgs : Nat := 1
  ldsBytes : Nat := 0
  kernargs : Nat → Option (BitVec 32) := fun _ => none

namespace Launch

/-- Total workgroups in the dispatch grid. -/
def workgroups (L : Launch) : Nat := L.gridX * L.gridY * L.gridZ

/-- Total work-items (threads) across all workgroups. -/
def threads (L : Launch) : Nat := L.workgroups * L.blockThreads

end Launch

/-- 22-bit grid bound `2 ^ 22` and 32-bit word modulus `2 ^ 32`, marked `@[irreducible]` after
their algebraic interface lemmas so unification and `omega` never unary-unfold large powers of 2. -/
def pow22 : Nat := 2 ^ 22
def pow32 : Nat := 2 ^ 32

theorem pow32_pos : 0 < pow32 := Nat.two_pow_pos 32

theorem pow10_le_pow32 : 2 ^ 10 ≤ pow32 := by
  unfold pow32
  exact Nat.pow_le_pow_right (by omega) (by omega)

theorem pow10_mul_pow22_eq_pow32 : (2 ^ 10) * pow22 = pow32 := by
  unfold pow22 pow32
  rw [← Nat.pow_add]

theorem bitvec32_toNat_ofNat (x : Nat) : (BitVec.ofNat 32 x).toNat = x % pow32 := by
  unfold pow32
  exact BitVec.toNat_ofNat x 32

attribute [irreducible] pow22 pow32

/-! ## THREAD-REG — physical VGPR windows (`v0..v1023`) and SGPR sets (`s0..s127`)
Statement: On `gfx1250`, an 8-bit logical VGPR operand `[lo..hi]` in operand slot `s` resolves to
  physical registers `[256 * w + lo .. 256 * w + hi]` under `MODE` MSB window `w ∈ {0,1,2,3}`; when
  the MSB window is unknown (`none`), it conservatively spans all four windows.

Defs: VgprSpan, VgprSpan.contains, VgprSpan.overlaps, spansOverlap, spansSubset, RoleRange,
  resolveRole, resolveRoles

Source:
- docs/target-gfx1250.md (VGPR MSB banking)
- crates/amdgpu-codegen/src/gpu_verify_1250.rs (VgprBits::set_range)

Direction: stricter
-/

/-- Inclusive physical VGPR interval `[lo, hi]`. -/
structure VgprSpan where
  lo : Nat
  hi : Nat
  deriving DecidableEq, Repr

namespace VgprSpan

/-- True when physical register `r` lies inside `[s.lo, s.hi]`. -/
def contains (s : VgprSpan) (r : Nat) : Bool :=
  Nat.ble s.lo r && Nat.ble r s.hi

/-- True when intervals `[a.lo, a.hi]` and `[b.lo, b.hi]` share at least one register
(assuming well-formed spans `lo ≤ hi`, checked via `a.lo ≤ a.hi ∧ b.lo ≤ b.hi`). -/
def overlaps (a b : VgprSpan) : Bool :=
  Nat.ble a.lo a.hi && Nat.ble b.lo b.hi && Nat.ble a.lo b.hi && Nat.ble b.lo a.hi

/-- Interval inclusion: every register in `a` also lies in `b`. -/
def subsetOf (a b : VgprSpan) : Bool :=
  Nat.ble (a.hi + 1) a.lo || (Nat.ble b.lo a.lo && Nat.ble a.hi b.hi)

theorem overlaps_true_of_common {a b : VgprSpan} {r : Nat}
    (ha : a.contains r = true) (hb : b.contains r = true) :
    a.overlaps b = true := by
  simp only [contains, overlaps, Bool.and_eq_true, Nat.ble_eq] at ha hb ⊢
  omega

theorem contains_of_subsetOf {a b : VgprSpan} {r : Nat}
    (hsub : a.subsetOf b = true) (ha : a.contains r = true) :
    b.contains r = true := by
  simp only [subsetOf, contains, Bool.or_eq_true, Bool.and_eq_true, Nat.ble_eq] at hsub ha ⊢
  omega

end VgprSpan

/-- Membership of physical register `r` in a list of VGPR spans. -/
def inSpans (r : Nat) (xs : List VgprSpan) : Bool :=
  xs.any (fun s => s.contains r)

/-- Boolean overlap test between two span lists. -/
def spansOverlap (xs ys : List VgprSpan) : Bool :=
  xs.any (fun a => ys.any (fun b => a.overlaps b))

/-- Witnessed span-list inclusion: every span in `xs` is covered by a single span in `ys`. -/
def spansSubset (xs ys : List VgprSpan) : Bool :=
  xs.all (fun a => ys.any (fun b => a.subsetOf b))

theorem inSpans_mono {xs ys : List VgprSpan} {r : Nat}
    (hsub : spansSubset xs ys = true) (hin : inSpans r xs = true) :
    inSpans r ys = true := by
  simp only [spansSubset, List.all_eq_true] at hsub
  simp only [inSpans, List.any_eq_true] at hin ⊢
  rcases hin with ⟨a, ha_mem, ha_r⟩
  have hcov := hsub a ha_mem
  simp only [List.any_eq_true] at hcov
  rcases hcov with ⟨b, hb_mem, hab⟩
  exact ⟨b, hb_mem, VgprSpan.contains_of_subsetOf hab ha_r⟩

theorem spansOverlap_mono {x1 x2 y1 y2 : List VgprSpan}
    (hx : spansSubset x1 x2 = true) (hy : spansSubset y1 y2 = true)
    (hov : spansOverlap x1 y1 = true) :
    spansOverlap x2 y2 = true := by
  simp only [spansOverlap, List.any_eq_true] at hov ⊢
  rcases hov with ⟨a1, ha1, b1, hb1, hab1⟩
  simp only [VgprSpan.overlaps, Bool.and_eq_true, Nat.ble_eq] at hab1
  have hr : a1.contains (max a1.lo b1.lo) = true ∧ b1.contains (max a1.lo b1.lo) = true := by
    simp only [VgprSpan.contains, Bool.and_eq_true, Nat.ble_eq]
    omega
  have hx2 := inSpans_mono hx (by simp only [inSpans, List.any_eq_true]; exact ⟨a1, ha1, hr.1⟩)
  have hy2 := inSpans_mono hy (by simp only [inSpans, List.any_eq_true]; exact ⟨b1, hb1, hr.2⟩)
  simp only [inSpans, List.any_eq_true] at hx2 hy2
  rcases hx2 with ⟨a2, ha2, ha2_r⟩
  rcases hy2 with ⟨b2, hb2, hb2_r⟩
  exact ⟨a2, ha2, b2, hb2, VgprSpan.overlaps_true_of_common ha2_r hb2_r⟩

/-- Unresolved VGPR operand role: logical `[lo, hi]` (`0..255` or `0..1023`) and optional MSB slot `0..3`
(`none` = unshifted low-256 operand such as WMMA scale or TDM VADDR3-4). -/
structure RoleRange where
  lo : Nat
  hi : Nat
  slot : Option (Fin 4)
  deriving DecidableEq, Repr

/-- Compact constructors for generated kernel modules (zero per-site `Fin 4` proof tactics). -/
def vsp (lo hi : Nat) : VgprSpan := { lo, hi }
def rr0 (lo hi : Nat) : RoleRange := { lo, hi, slot := some ⟨0, by decide⟩ }
def rr1 (lo hi : Nat) : RoleRange := { lo, hi, slot := some ⟨1, by decide⟩ }
def rr2 (lo hi : Nat) : RoleRange := { lo, hi, slot := some ⟨2, by decide⟩ }
def rr3 (lo hi : Nat) : RoleRange := { lo, hi, slot := some ⟨3, by decide⟩ }
def rrN (lo hi : Nat) : RoleRange := { lo, hi, slot := none }

/-- Resolve one `RoleRange` against the current 4-slot MSB state (`Option Nat`, `none` = unknown). -/
def resolveRole (msb : Fin 4 → Option Nat) (rr : RoleRange) : List VgprSpan :=
  match rr.slot with
  | none => [{ lo := rr.lo, hi := rr.hi }]
  | some s =>
    match msb s with
    | some w => [{ lo := 256 * w + rr.lo, hi := 256 * w + rr.hi }]
    | none =>
      [ { lo := rr.lo, hi := rr.hi },
        { lo := 256 + rr.lo, hi := 256 + rr.hi },
        { lo := 512 + rr.lo, hi := 512 + rr.hi },
        { lo := 768 + rr.lo, hi := 768 + rr.hi } ]

/-- Resolve a list of `RoleRange`s against `msb`. -/
def resolveRoles (msb : Fin 4 → Option Nat) (rs : List RoleRange) : List VgprSpan :=
  rs.foldr (fun rr acc => resolveRole msb rr ++ acc) []

/-- Option refinement: `ao = none` abstracts any `co`; `ao = some v` requires `co = some v`. -/
def optSub (co ao : Option Nat) : Bool :=
  match ao with
  | none => true
  | some v => decide (co = some v)

/-- Well-formed concrete MSB values lie in `0..3`. -/
def msbValid (v : Option Nat) : Bool :=
  match v with
  | none => true
  | some w => decide (w < 4)

theorem resolveRole_mono {msbC msbA : Fin 4 → Option Nat}
    (hvalid : ∀ s, msbValid (msbC s) = true)
    (hsub : ∀ s, optSub (msbC s) (msbA s) = true)
    (rr : RoleRange) :
    spansSubset (resolveRole msbC rr) (resolveRole msbA rr) = true := by
  have hrefl : ∀ x : VgprSpan, x.subsetOf x = true := by
    intro x
    simp only [VgprSpan.subsetOf, Bool.or_eq_true, Bool.and_eq_true, Nat.ble_eq]
    omega
  cases hs : rr.slot with
  | none =>
    simp [resolveRole, hs, spansSubset, hrefl]
  | some s =>
    have hss := hsub s
    have hvs := hvalid s
    simp only [resolveRole, hs]
    cases ha : msbA s with
    | some w =>
      rw [ha] at hss
      simp only [optSub, decide_eq_true_eq] at hss
      rw [hss]
      simp [spansSubset, hrefl]
    | none =>
      cases hc : msbC s with
      | none =>
        simp [spansSubset, hrefl]
      | some wc =>
        rw [hc] at hvs
        simp only [msbValid, decide_eq_true_eq] at hvs
        have hcases : wc = 0 ∨ wc = 1 ∨ wc = 2 ∨ wc = 3 := by omega
        rcases hcases with rfl | rfl | rfl | rfl <;>
          simp [spansSubset, hrefl]

theorem spansSubset_append {a1 a2 b1 b2 : List VgprSpan}
    (h1 : spansSubset a1 b1 = true) (h2 : spansSubset a2 b2 = true) :
    spansSubset (a1 ++ a2) (b1 ++ b2) = true := by
  simp only [spansSubset, List.all_append, Bool.and_eq_true, List.all_eq_true] at h1 h2 ⊢
  constructor
  · intro x hx
    have h := h1 x hx
    simp only [List.any_append, Bool.or_eq_true]
    exact Or.inl h
  · intro x hx
    have h := h2 x hx
    simp only [List.any_append, Bool.or_eq_true]
    exact Or.inr h

theorem resolveRoles_mono {msbC msbA : Fin 4 → Option Nat}
    (hvalid : ∀ s, msbValid (msbC s) = true)
    (hsub : ∀ s, optSub (msbC s) (msbA s) = true)
    (rs : List RoleRange) :
    spansSubset (resolveRoles msbC rs) (resolveRoles msbA rs) = true := by
  induction rs with
  | nil => simp [resolveRoles, spansSubset]
  | cons rr tail ih =>
    simp only [resolveRoles, List.foldr_cons]
    exact spansSubset_append (resolveRole_mono hvalid hsub rr) ih

/-! ## PROG-IEEE32 — IEEE-754 binary32 round-to-nearest-even (`RNE`) addition
Statement: Under `.amdhsa_float_denorm_mode_32 3` (full subnormal support, `RNE`), `v_add_f32`
  computes exact IEEE-754 binary32 addition: NaN propagation with quieting, `±Inf` rules,
  `-0.0 + -0.0 = -0.0`, exact cancellation to `+0.0`, exact `2^(-149)` fixed-point subnormal/normal
  addition, round-to-nearest-even tie breaking, and overflow to `±Inf`.

Defs: ieeeAddF32

Source:
- IEEE Std 754-2019 §5.4.1, §6.3 (binary32 addition, roundTiesToEven)
- AMDGPU `.amdhsa_float_denorm_mode_32 3` (preserve subnormals)

Direction: equal
-/

/-- Concrete IEEE-754 binary32 round-to-nearest-even (`RNE`) addition (`v_add_f32` with denorms preserved). -/
def ieeeAddF32 (x y : BitVec 32) : BitVec 32 :=
  let ux := x.toNat
  let uy := y.toNat
  let sx : Bool := (ux >>> 31) == 1
  let sy : Bool := (uy >>> 31) == 1
  let ex : Nat := (ux >>> 23) % 256
  let ey : Nat := (uy >>> 23) % 256
  let fx : Nat := ux % 8388608
  let fy : Nat := uy % 8388608
  let isNanX := (ex == 255) && (fx != 0)
  let isNanY := (ey == 255) && (fy != 0)
  if isNanX then
    BitVec.ofNat 32 (ux ||| 0x00400000)
  else if isNanY then
    BitVec.ofNat 32 (uy ||| 0x00400000)
  else
    let isInfX := (ex == 255) && (fx == 0)
    let isInfY := (ey == 255) && (fy == 0)
    if isInfX && isInfY then
      if sx == sy then x else 0xffc00000#32
    else if isInfX then
      x
    else if isInfY then
      y
    else
      -- Exact integer magnitude in units of `2^(-149)`.
      let mx : Nat := if ex == 0 then fx else (8388608 + fx) <<< (ex - 1)
      let my : Nat := if ey == 0 then fy else (8388608 + fy) <<< (ey - 1)
      if mx == 0 && my == 0 then
        if sx && sy then 0x80000000#32 else 0#32
      else
        let vx : Int := if sx then -(mx : Int) else (mx : Int)
        let vy : Int := if sy then -(my : Int) else (my : Int)
        let sum : Int := vx + vy
        if sum == 0 then
          0#32
        else
          let signBit : Nat := if sum < 0 then 0x80000000 else 0
          let mag : Nat := sum.natAbs
          if mag < 8388608 then
            BitVec.ofNat 32 (signBit ||| mag)
          else
            let bitLen : Nat := Nat.log2 mag
            let k : Nat := bitLen - 23
            let e0 : Nat := k + 1
            let (exp, sig) : Nat × Nat :=
              if k == 0 then
                (e0, mag)
              else
                let q := mag >>> k
                let rem := mag % (1 <<< k)
                let half := 1 <<< (k - 1)
                let roundUp := decide (half < rem) || ((rem == half) && (q % 2 == 1))
                let qr := if roundUp then q + 1 else q
                if qr == 16777216 then (e0 + 1, 8388608) else (e0, qr)
            if 255 ≤ exp then
              BitVec.ofNat 32 (signBit ||| 0x7f800000)
            else
              BitVec.ofNat 32 (signBit ||| (exp <<< 23) ||| (sig - 8388608))

attribute [irreducible] ieeeAddF32

end AMDGPU
