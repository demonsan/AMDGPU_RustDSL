-- SPDX-License-Identifier: Apache-2.0
import Core.SharedLifetime
import Core.AsmLifetime

/-!
# Soundness of executable O(N) lifetime & witness checkers

Proves two machine-checked soundness theorems with zero `sorry` and zero extra axioms:
1. `checkProtoBool_sound`: boolean verification of a `ProtoSpec` implies `ProtoSafe` (all 4-axis
   `gpu_protocol` obligations O1, O2, O3, `tile_over` alias reuse, and `tail_stores` hold).
2. `checkAsmWitness_sound`: O(N) per-block fixpoint witness verification of `AsmProg` implies
   `AsmPathSafe` across all reachable CFG paths of arbitrary loop trip counts.
-/

namespace AMDGPU

/-! ## Part 1: Executable 4-axis `SharedLifetime` checker and soundness proof -/

theorem ite_pos_eq {α : Type _} {b : Bool} (h : b = true) (x y : α) :
    (if b = true then x else y) = x := by
  rw [h]; simp

theorem ite_neg_eq {α : Type _} {b : Bool} (h : ¬(b = true)) (x y : α) :
    (if b = true then x else y) = y := by
  simp [h]

def checkO1 (spec : ProtoSpec) : Bool :=
  spec.events.all (fun p =>
    match p.publish with
    | none => true
    | some pub =>
      p.produce && p.done.isSome && Nat.ble p.ord p.doneOrd && Nat.ble (p.doneOrd + 1) pub &&
      (!(spec.tileOf p.tile).global_ || p.released))

def checkO2Consumer (spec : ProtoSpec) (prods : List ProtoEv) (c : ProtoEv) : Bool :=
  let td := spec.tileOf c.tile
  if td.private_ then
    let ownCompleted := prods.filter (fun p =>
      p.tile == c.tile && p.role == c.role &&
      match p.done with | some d => Nat.ble (d + 1) c.start | none => false)
    ownCompleted.any (fun pLast =>
      (pLast.ver == c.ver) &&
      ownCompleted.all (fun p => Nat.ble p.start pLast.start))
  else if c.owner && prods.any (fun p =>
      p.owner && p.role == c.role && p.tile == c.tile &&
      p.slot == c.slot && p.ver == c.ver && Nat.ble (p.start + 1) c.start) then
    true
  else
    let slotProds := prods.filter (fun p => p.tile == c.tile && p.slot == c.slot)
    let visProds := slotProds.filter (fun p => spec.isVisibleAt p c.ord)
    visProds.any (fun pVis =>
      (pVis.ver == c.ver) &&
      visProds.all (fun p => Nat.ble (p.ord + 1) pVis.ord || ((p.ord == pVis.ord) && Nat.ble p.start pVis.start))) &&
    slotProds.all (fun p =>
      !((p.ver == c.ver) && Nat.ble p.ord c.ord && !(c.owner && p.owner)) ||
      spec.isVisibleAt p c.ord) &&
    (!td.global_ || c.acquiredAfterPub)

def checkO3Consumer (spec : ProtoSpec) (prods : List ProtoEv) (c : ProtoEv) : Bool :=
  let td := spec.tileOf c.tile
  if td.private_ then
    !c.tensor || prods.all (fun p =>
      !((p.tile == c.tile) && (p.role == c.role) &&
        Nat.ble (c.start + 1) p.start && ProtoSpec.bytesOverlap c.lo c.hi p.lo p.hi) ||
      match c.done with
      | some d => Nat.ble (d + 1) p.start
      | none => false)
  else
    prods.all (fun q =>
      !((q.tile == c.tile) && (q.slot == c.slot) &&
        !(q.ver == c.ver) && !(c.owner && q.owner)) ||
      (Nat.ble (c.doneOrd + 1) q.ord ||
        match q.publish with
        | some pub => Nat.ble pub c.ord
        | none => false))

def checkReusePair (spec : ProtoSpec) (a b : ProtoEv) : Bool :=
  !Nat.ble (a.id + 1) b.id ||
  !(a.produce || b.produce) ||
  (a.tile == b.tile) ||
  (spec.tileOf a.tile).global_ ||
  (spec.tileOf b.tile).global_ ||
  spec.samePrivateSlicing a.tile b.tile ||
  !spec.isReusePair a.tile b.tile ||
  !ProtoSpec.bytesOverlap (spec.reuseRange a).1 (spec.reuseRange a).2
    (spec.reuseRange b).1 (spec.reuseRange b).2 ||
  (spec.isOwnSliceReuse a b.tile || spec.isOwnSliceReuse b a.tile) ||
  (let aEnd := if a.produce then a.publish else some (a.doneOrd + 1)
   let bEnd := if b.produce then b.publish else some (b.doneOrd + 1)
   (match aEnd with | some ae => Nat.ble ae b.ord | none => false) ||
   (match bEnd with | some be => Nat.ble be a.ord | none => false))

def checkTailStore (spec : ProtoSpec) (ts : TailStoreItem) : Bool :=
  spec.events.any (fun s =>
    decide (s.id = ts.storeEvId) &&
    match ts.publishPhase with
    | none => false
    | some pub =>
      spec.events.all (fun p =>
        !(p.produce && !(spec.tileOf p.tile).global_ && !p.firstOnly &&
          decide (p.role ≠ s.role) && ProtoSpec.bytesOverlap s.lo s.hi p.lo p.hi &&
          !spec.isOwnSliceReuse p s.tile) ||
        decide (pub ≤ p.ord)))

def checkO3WriteWritePair (spec : ProtoSpec) (a b : ProtoEv) : Bool :=
  !Nat.ble (a.id + 1) b.id ||
  !a.produce ||
  !b.produce ||
  (a.role == b.role) ||
  !(a.tile == b.tile) ||
  !(a.slot == b.slot) ||
  (a.ver == b.ver) ||
  (spec.tileOf a.tile).private_ ||
  (a.owner && b.owner) ||
  (match a.publish with | some pa => Nat.ble pa b.ord | none => false) ||
  (match b.publish with | some pb => Nat.ble pb a.ord | none => false)

def checkO3WriteWrite (spec : ProtoSpec) : Bool :=
  let prods := spec.events.filter (fun p => p.produce && !(spec.tileOf p.tile).private_)
  prods.all (fun a => prods.all (fun b => checkO3WriteWritePair spec a b))

def checkCarryPair (spec : ProtoSpec) (c x : ProtoEv) : Bool :=
  !c.carried ||
  (x.id == c.id) ||
  x.carried ||
  x.iter2 ||
  (spec.tileOf x.tile).global_ ||
  !(((x.tile == c.tile) && (x.slot == c.slot)) ||
    (!(x.tile == c.tile) && spec.isReusePair x.tile c.tile &&
     ProtoSpec.bytesOverlap (spec.reuseRange x).1 (spec.reuseRange x).2
       (spec.reuseRange c).1 (spec.reuseRange c).2)) ||
  (if x.role == c.role then Nat.ble x.start c.start else Nat.ble (x.ord + 1) c.ord)

def checkCarry (spec : ProtoSpec) : Bool :=
  let carriedEvs := spec.events.filter (fun e => e.carried)
  carriedEvs.all (fun c => spec.events.all (fun x => checkCarryPair spec c x))

def checkReuseByTile (spec : ProtoSpec) : Bool :=
  spec.reuses.all (fun (tx, ty) =>
    let ex := spec.events.filter (fun e => e.tile == tx)
    let ey := spec.events.filter (fun e => e.tile == ty)
    ex.all (fun a => ey.all (fun b => checkReusePair spec a b)) &&
    ey.all (fun a => ex.all (fun b => checkReusePair spec a b)))

/-- Executable 4-axis protocol checker evaluated by Lean's kernel. -/
def checkProtoBool (spec : ProtoSpec) : Bool :=
  let prods := spec.events.filter (fun p => p.produce)
  spec.arrivalBalanced &&
  checkO1 spec &&
  spec.events.all (fun c => c.produce || checkO2Consumer spec prods c) &&
  spec.events.all (fun c => c.produce || checkO3Consumer spec prods c) &&
  checkO3WriteWrite spec &&
  checkCarry spec &&
  checkReuseByTile spec &&
  spec.tailStores.all (fun ts => checkTailStore spec ts)

theorem checkO1_sound {spec : ProtoSpec} (h : checkO1 spec = true) :
    O1_CompleteBeforePublish spec := by
  simp only [checkO1, List.all_eq_true] at h
  intro p hp pub hpub
  have hp1 := h p hp
  rw [hpub] at hp1
  simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true', Nat.ble_eq] at hp1
  rcases hp1 with ⟨⟨⟨⟨hprod, hdone⟩, hle⟩, hlt⟩, hrel⟩
  refine ⟨hprod, hdone, hle, by omega, ?_⟩
  intro hgl
  rcases hrel with hngl | hr
  · rw [hgl] at hngl; contradiction
  · exact hr

theorem checkO2Consumer_sound {spec : ProtoSpec} {c : ProtoEv}
    (h : checkO2Consumer spec (spec.events.filter (fun p => p.produce)) c = true) :
    O2_ConsumerValid spec c := by
  dsimp only [checkO2Consumer] at h
  dsimp only [O2_ConsumerValid]
  by_cases hpriv : (spec.tileOf c.tile).private_ = true
  · rw [ite_pos_eq hpriv] at h ⊢
    simp only [List.any_eq_true, Bool.and_eq_true, beq_iff_eq, Nat.ble_eq, List.all_eq_true,
      List.mem_filter] at h ⊢
    rcases h with ⟨pLast, ⟨⟨hp_mem, hp_prod⟩, ⟨hp_tile, hp_role⟩, hp_done⟩, hp_ver, hp_all⟩
    refine ⟨pLast, ⟨hp_mem, ⟨⟨hp_prod, hp_tile⟩, hp_role⟩, ?_⟩, hp_ver, ?_⟩
    · cases hd : pLast.done with
      | none => rw [hd] at hp_done; contradiction
      | some d =>
        rw [hd] at hp_done
        simp only [Nat.ble_eq] at hp_done
        exact decide_eq_true_eq.mpr (by omega)
    · intro p ⟨hm, ⟨⟨hpr, ht⟩, hr⟩, hd⟩
      refine hp_all p ⟨⟨hm, hpr⟩, ⟨ht, hr⟩, ?_⟩
      cases hpd : p.done with
      | none => rw [hpd] at hd; contradiction
      | some d => rw [hpd] at hd; simp only [decide_eq_true_eq] at hd; simp only [Nat.ble_eq]; omega
  · rw [ite_neg_eq hpriv] at h ⊢
    by_cases hown : (c.owner && spec.events.any (fun p =>
        p.produce && p.owner && p.role == c.role && p.tile == c.tile &&
        p.slot == c.slot && p.ver == c.ver && decide (p.start < c.start))) = true
    · rw [ite_pos_eq hown]
      trivial
    · have hown_fast : (c.owner && (spec.events.filter (fun p => p.produce)).any (fun p =>
          p.owner && p.role == c.role && p.tile == c.tile &&
          p.slot == c.slot && p.ver == c.ver && Nat.ble (p.start + 1) c.start)) = false := by
        cases hb : (c.owner && (spec.events.filter (fun p => p.produce)).any (fun p =>
            p.owner && p.role == c.role && p.tile == c.tile &&
            p.slot == c.slot && p.ver == c.ver && Nat.ble (p.start + 1) c.start)) with
        | false => rfl
        | true =>
          exfalso
          simp only [Bool.and_eq_true, List.any_eq_true, List.mem_filter, beq_iff_eq, Nat.ble_eq] at hb
          rcases hb with ⟨hcown, p, ⟨hpm, hpp⟩, ⟨⟨⟨⟨hpo, hpr⟩, hpt⟩, hps⟩, hpv⟩, hplt⟩
          apply hown
          simp only [Bool.and_eq_true, List.any_eq_true, beq_iff_eq, decide_eq_true_eq]
          exact ⟨hcown, p, hpm, ⟨⟨⟨⟨⟨hpp, hpo⟩, hpr⟩, hpt⟩, hps⟩, hpv⟩, by omega⟩
      rw [ite_neg_eq hown]
      rw [ite_neg_eq (by rw [hown_fast]; decide)] at h
      simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true',
        List.any_eq_true, List.all_eq_true, List.mem_filter, beq_iff_eq, Nat.ble_eq] at h
      rcases h with ⟨⟨⟨pVis, ⟨⟨⟨hvm, hvp⟩, hvt, hvs⟩, hvvis⟩, hvv, hvall⟩, hall⟩, hgl⟩
      refine ⟨?_, ?_, ?_⟩
      · refine ⟨pVis, ?_, hvv, ?_⟩
        · simp only [List.mem_filter, Bool.and_eq_true, beq_iff_eq]
          exact ⟨⟨hvm, ⟨hvp, hvt⟩, hvs⟩, hvvis⟩
        · intro p hp
          simp only [List.mem_filter, Bool.and_eq_true, beq_iff_eq] at hp
          rcases hp with ⟨⟨hpm, ⟨hpp, hpt⟩, hps⟩, hpvis⟩
          rcases hvall p ⟨⟨⟨hpm, hpp⟩, hpt, hps⟩, hpvis⟩ with hlt | ⟨heq, hle⟩
          · exact Or.inl (by omega)
          · exact Or.inr ⟨heq, hle⟩
      · intro p hp hver hord hno
        simp only [List.mem_filter, Bool.and_eq_true, beq_iff_eq] at hp
        rcases hp with ⟨hpm, ⟨hpp, hpt⟩, hps⟩
        rcases hall p ⟨⟨hpm, hpp⟩, hpt, hps⟩ with hneg | hv
        · exfalso
          have htrue : (((p.ver == c.ver) && Nat.ble p.ord c.ord) && !(c.owner && p.owner)) = true := by
            simp only [Bool.and_eq_true, beq_iff_eq, Nat.ble_eq]
            exact ⟨⟨hver, hord⟩, hno⟩
          rw [htrue] at hneg
          contradiction
        · exact hv
      · intro hg
        rcases hgl with hng | hacq
        · rw [hg] at hng; contradiction
        · exact hacq

theorem checkO3Consumer_sound {spec : ProtoSpec} {c : ProtoEv}
    (h : checkO3Consumer spec (spec.events.filter (fun p => p.produce)) c = true) :
    O3_ConsumerRaceFree spec c := by
  dsimp only [checkO3Consumer] at h
  dsimp only [O3_ConsumerRaceFree]
  by_cases hpriv : (spec.tileOf c.tile).private_ = true
  · rw [ite_pos_eq hpriv] at h ⊢
    simp only [Bool.or_eq_true, Bool.not_eq_true', List.all_eq_true, List.mem_filter] at h
    intro hten p hp hprod htile hrole hlt hov
    rcases h with hnten | hall
    · rw [hten] at hnten; contradiction
    · have hp1 := hall p ⟨hp, hprod⟩
      rcases hp1 with hneg | hdone
      · exfalso
        have ht : ((((p.tile == c.tile) && (p.role == c.role)) &&
            Nat.ble (c.start + 1) p.start) && ProtoSpec.bytesOverlap c.lo c.hi p.lo p.hi) = true := by
          simp only [Bool.and_eq_true, beq_iff_eq, Nat.ble_eq]
          exact ⟨⟨⟨htile, hrole⟩, by omega⟩, hov⟩
        rw [ht] at hneg
        contradiction
      · cases hd : c.done with
        | none => rw [hd] at hdone; contradiction
        | some d =>
          rw [hd] at hdone
          simp only [Nat.ble_eq] at hdone
          exact ⟨d, rfl, by omega⟩
  · rw [ite_neg_eq hpriv] at h ⊢
    simp only [List.all_eq_true, List.mem_filter] at h
    intro q hq hprod htile hslot hver hno
    have hq1 := h q ⟨hq, hprod⟩
    simp only [Bool.or_eq_true, Bool.not_eq_true'] at hq1
    rcases hq1 with hneg | hdisj
    · exfalso
      have ht : ((((q.tile == c.tile) && (q.slot == c.slot)) &&
          !(q.ver == c.ver)) && !(c.owner && q.owner)) = true := by
        simp only [Bool.and_eq_true, beq_iff_eq]
        refine ⟨⟨⟨htile, hslot⟩, ?_⟩, hno⟩
        cases hveq : (q.ver == c.ver) with
        | false => rfl
        | true => exfalso; exact hver (beq_iff_eq.mp hveq)
      rw [ht] at hneg
      contradiction
    · rcases hdisj with hlt | hpub
      · simp only [Nat.ble_eq] at hlt
        exact Or.inl (by omega)
      · cases hp : q.publish with
        | none => rw [hp] at hpub; contradiction
        | some pub =>
          rw [hp] at hpub
          simp only [Nat.ble_eq] at hpub
          exact Or.inr ⟨pub, rfl, hpub⟩

theorem checkReusePair_sound {spec : ProtoSpec} {a b : ProtoEv}
    (h : checkReusePair spec a b = true) (hid : a.id < b.id) :
    ReusePairSafe spec a b := by
  dsimp only [checkReusePair] at h
  intro hne hnga hngb hreuse hnslice hprod hov hnown
  have hidb : (!Nat.ble (a.id + 1) b.id) = false := by
    have : Nat.ble (a.id + 1) b.id = true := Nat.ble_eq.mpr (by omega)
    simp [this]
  have hneb : (a.tile == b.tile) = false := beq_false_of_ne hne
  have hgab : (spec.tileOf a.tile).global_ = false := by
    cases hg0 : (spec.tileOf a.tile).global_ with
    | false => rfl
    | true => rw [hg0] at hnga; contradiction
  have hgbb : (spec.tileOf b.tile).global_ = false := by
    cases hg0 : (spec.tileOf b.tile).global_ with
    | false => rfl
    | true => rw [hg0] at hngb; contradiction
  have hrb : (!spec.isReusePair a.tile b.tile) = false := by simp [hreuse]
  have hsb : spec.samePrivateSlicing a.tile b.tile = false := by
    cases hs0 : spec.samePrivateSlicing a.tile b.tile with
    | false => rfl
    | true => rw [hs0] at hnslice; contradiction
  have hpb : (!(a.produce || b.produce)) = false := by
    rcases hprod with hpa | hpb'
    · simp [hpa]
    · simp [hpb']
  have hob : (!ProtoSpec.bytesOverlap (spec.reuseRange a).1 (spec.reuseRange a).2
      (spec.reuseRange b).1 (spec.reuseRange b).2) = false := by simp [hov]
  have hownb : (spec.isOwnSliceReuse a b.tile || spec.isOwnSliceReuse b a.tile) = false := by
    cases hown0 : (spec.isOwnSliceReuse a b.tile || spec.isOwnSliceReuse b a.tile) with
    | false => rfl
    | true => rw [hown0] at hnown; contradiction
  rw [hidb, hpb, hneb, hgab, hgbb, hsb, hrb, hob, hownb] at h
  simp only [Bool.false_or, Bool.or_eq_true] at h
  dsimp only
  rcases h with hae | hbe
  · cases ha : (if a.produce = true then a.publish else some (a.doneOrd + 1)) with
    | none => rw [ha] at hae; contradiction
    | some ae =>
      rw [ha] at hae
      simp only [Nat.ble_eq] at hae
      exact Or.inl ⟨ae, rfl, hae⟩
  · cases hb : (if b.produce = true then b.publish else some (b.doneOrd + 1)) with
    | none => rw [hb] at hbe; contradiction
    | some be =>
      rw [hb] at hbe
      simp only [Nat.ble_eq] at hbe
      exact Or.inr ⟨be, rfl, hbe⟩

theorem checkTailStore_sound {spec : ProtoSpec} {ts : TailStoreItem}
    (h : checkTailStore spec ts = true) :
    TailStoreSafe spec ts := by
  simp only [checkTailStore, List.any_eq_true, Bool.and_eq_true, decide_eq_true_eq] at h
  rcases h with ⟨s, hs_mem, hs_id, hpub⟩
  refine ⟨s, hs_mem, hs_id, ?_⟩
  cases hp : ts.publishPhase with
  | none => rw [hp] at hpub; contradiction
  | some pub =>
    rw [hp] at hpub
    simp only [List.all_eq_true] at hpub
    refine ⟨pub, rfl, ?_⟩
    intro p hp_mem hprod hngl hfo hrole hov hnown
    have hp1 := hpub p hp_mem
    simp only [Bool.or_eq_true, Bool.not_eq_true', decide_eq_true_eq] at hp1
    rcases hp1 with hneg | hle
    · exfalso
      have ht : (((((p.produce && !(spec.tileOf p.tile).global_) && !p.firstOnly) &&
          decide (p.role ≠ s.role)) && ProtoSpec.bytesOverlap s.lo s.hi p.lo p.hi) &&
          !spec.isOwnSliceReuse p s.tile) = true := by
        simp only [Bool.and_eq_true, decide_eq_true_eq]
        refine ⟨⟨⟨⟨⟨hprod, hngl⟩, ?_⟩, hrole⟩, hov⟩, ?_⟩
        · simp [hfo]
        · simp [hnown]
      rw [ht] at hneg
      contradiction
    · exact hle

theorem checkReuseByTile_sound {spec : ProtoSpec} (h : checkReuseByTile spec = true)
    {a b : ProtoEv} (ha : a ∈ spec.events) (hb : b ∈ spec.events) (hid : a.id < b.id) :
    ReusePairSafe spec a b := by
  intro hne hnga hngb hrp hnslice hprod hov hnown
  simp only [ProtoSpec.isReusePair, List.any_eq_true, Bool.or_eq_true, Bool.and_eq_true, beq_iff_eq] at hrp
  rcases hrp with ⟨⟨tx, ty⟩, hmem, hdir⟩
  simp only [checkReuseByTile, List.all_eq_true] at h
  have hpair := h (tx, ty) hmem
  dsimp only at hpair
  simp only [Bool.and_eq_true, List.all_eq_true] at hpair
  rcases hdir with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
  · have ha_in : a ∈ spec.events.filter (fun e => e.tile == a.tile) :=
      List.mem_filter.mpr ⟨ha, beq_self_eq_true _⟩
    have hb_in : b ∈ spec.events.filter (fun e => e.tile == b.tile) :=
      List.mem_filter.mpr ⟨hb, beq_self_eq_true _⟩
    have hrp' : spec.isReusePair a.tile b.tile = true := by
      simp only [ProtoSpec.isReusePair, List.any_eq_true, Bool.or_eq_true, Bool.and_eq_true, beq_iff_eq]
      exact ⟨(a.tile, b.tile), hmem, Or.inl ⟨rfl, rfl⟩⟩
    exact checkReusePair_sound (hpair.1 a ha_in b hb_in) hid hne hnga hngb hrp' hnslice hprod hov hnown
  · have ha_in : a ∈ spec.events.filter (fun e => e.tile == a.tile) :=
      List.mem_filter.mpr ⟨ha, beq_self_eq_true _⟩
    have hb_in : b ∈ spec.events.filter (fun e => e.tile == b.tile) :=
      List.mem_filter.mpr ⟨hb, beq_self_eq_true _⟩
    have hrp' : spec.isReusePair a.tile b.tile = true := by
      simp only [ProtoSpec.isReusePair, List.any_eq_true, Bool.or_eq_true, Bool.and_eq_true, beq_iff_eq]
      exact ⟨(b.tile, a.tile), hmem, Or.inr ⟨rfl, rfl⟩⟩
    exact checkReusePair_sound (hpair.2 a ha_in b hb_in) hid hne hnga hngb hrp' hnslice hprod hov hnown

theorem checkO3WriteWrite_sound {spec : ProtoSpec} (h : checkO3WriteWrite spec = true)
    {a b : ProtoEv} (ha : a ∈ spec.events) (hb : b ∈ spec.events) (hid : a.id < b.id) :
    O3_WriteWriteSafe spec a b := by
  intro hpa hpb hrole htile hslot hver hpriv hown
  have hpriv_b : !(spec.tileOf b.tile).private_ = true := by rw [← htile]; exact hpriv
  have ha_in : a ∈ spec.events.filter (fun p => p.produce && !(spec.tileOf p.tile).private_) := by
    refine List.mem_filter.mpr ⟨ha, ?_⟩
    simp only [Bool.and_eq_true]
    exact ⟨hpa, hpriv⟩
  have hb_in : b ∈ spec.events.filter (fun p => p.produce && !(spec.tileOf p.tile).private_) := by
    refine List.mem_filter.mpr ⟨hb, ?_⟩
    simp only [Bool.and_eq_true]
    exact ⟨hpb, hpriv_b⟩
  simp only [checkO3WriteWrite, List.all_eq_true] at h
  have hp := h a ha_in b hb_in
  dsimp only [checkO3WriteWritePair] at hp
  have hid_ble : (!Nat.ble (a.id + 1) b.id) = false := by
    have : Nat.ble (a.id + 1) b.id = true := Nat.ble_eq.mpr (by omega)
    simp [this]
  have hpa_f : (!a.produce) = false := by simp [hpa]
  have hpb_f : (!b.produce) = false := by simp [hpb]
  have hr_f : (a.role == b.role) = false := beq_false_of_ne hrole
  have ht_f : (!(a.tile == b.tile)) = false := by simp [htile]
  have hs_f : (!(a.slot == b.slot)) = false := by simp [hslot]
  have hv_f : (a.ver == b.ver) = false := beq_false_of_ne hver
  have hpr_f : (spec.tileOf a.tile).private_ = false := by
    cases hq : (spec.tileOf a.tile).private_ <;> simp_all
  have ho_f : (a.owner && b.owner) = false := by
    cases ho : (a.owner && b.owner) <;> simp_all
  rw [hid_ble, hpa_f, hpb_f, hr_f, ht_f, hs_f, hv_f, hpr_f, ho_f] at hp
  simp only [Bool.false_or, Bool.or_eq_true] at hp
  rcases hp with hpa_ok | hpb_ok
  · cases hap : a.publish with
    | none => rw [hap] at hpa_ok; contradiction
    | some pa =>
      rw [hap] at hpa_ok
      exact Or.inl ⟨pa, rfl, Nat.ble_eq.mp hpa_ok⟩
  · cases hbp : b.publish with
    | none => rw [hbp] at hpb_ok; contradiction
    | some pb =>
      rw [hbp] at hpb_ok
      exact Or.inr ⟨pb, rfl, Nat.ble_eq.mp hpb_ok⟩

theorem checkCarry_sound {spec : ProtoSpec} (h : checkCarry spec = true)
    {c x : ProtoEv} (hc : c ∈ spec.events) (hx : x ∈ spec.events) :
    CarrySafe spec c x := by
  intro hcar hxne hxgl hxcar hxiter2 htouch
  have hc_in : c ∈ spec.events.filter (fun e => e.carried) :=
    List.mem_filter.mpr ⟨hc, hcar⟩
  simp only [checkCarry, List.all_eq_true] at h
  have hp := h c hc_in x hx
  dsimp only [checkCarryPair] at hp
  have hc_f : (!c.carried) = false := by simp [hcar]
  have hne_f : (x.id == c.id) = false := beq_false_of_ne hxne
  have hgl_f : (spec.tileOf x.tile).global_ = false := by
    cases hq : (spec.tileOf x.tile).global_ <;> simp_all
  have ht_true : (((x.tile == c.tile) && (x.slot == c.slot)) ||
      (!(x.tile == c.tile) && spec.isReusePair x.tile c.tile &&
        ProtoSpec.bytesOverlap (spec.reuseRange x).1 (spec.reuseRange x).2
          (spec.reuseRange c).1 (spec.reuseRange c).2)) = true := by
    rcases htouch with ⟨ht, hs⟩ | ⟨hne_t, hrp, hov⟩
    · simp [ht, hs]
    · have hne_beq : (x.tile == c.tile) = false := beq_false_of_ne hne_t
      simp [hne_beq, hrp, hov]
  rw [hc_f, hne_f, hgl_f, hxcar, hxiter2, ht_true] at hp
  simp only [Bool.not_true, Bool.false_or] at hp
  by_cases hrole : x.role = c.role
  · simp [hrole] at hp ⊢
    exact hp
  · have hr_beq : (x.role == c.role) = false := beq_false_of_ne hrole
    simp [hrole, hr_beq] at hp ⊢
    omega

/-- **Soundness of `checkProtoBool`**: if the executable checker evaluates to `true`, all 4-axis
shared/global lifetime obligations (`ProtoSafe`) hold. -/
theorem checkProtoBool_sound {spec : ProtoSpec} (h : checkProtoBool spec = true) :
    ProtoSafe spec := by
  dsimp only [checkProtoBool] at h
  simp only [Bool.and_eq_true, List.all_eq_true] at h
  rcases h with ⟨⟨⟨⟨⟨⟨⟨harr, ho1⟩, ho2⟩, ho3⟩, ho3ww⟩, hcarry⟩, hreuse⟩, htail⟩
  refine ⟨harr, checkO1_sound ho1, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro c hc hcons
    have hc2 := ho2 c hc
    rw [hcons, Bool.false_or] at hc2
    exact checkO2Consumer_sound hc2
  · intro c hc hcons
    have hc3 := ho3 c hc
    rw [hcons, Bool.false_or] at hc3
    exact checkO3Consumer_sound hc3
  · intro a ha b hb hid
    exact checkO3WriteWrite_sound ho3ww ha hb hid
  · intro c hc x hx
    exact checkCarry_sound hcarry hc hx
  · intro a ha b hb hid
    exact checkReuseByTile_sound hreuse ha hb hid
  · intro ts hts
    exact checkTailStore_sound (htail ts hts)

def checkProtoChunks (chunks : List (List ProtoSpec)) : Bool :=
  chunks.any (fun c => !c.isEmpty) &&
  chunks.all (fun c => c.all checkProtoBool)

private theorem joinSpecs_nonempty :
    ∀ {chunks : List (List ProtoSpec)},
      chunks.any (fun c => !c.isEmpty) = true → joinSpecs chunks ≠ []
  | [], h => by contradiction
  | c :: cs, h => by
    simp only [List.any_cons, Bool.or_eq_true] at h
    rcases h with hc | hcs
    · cases c with
      | nil => contradiction
      | cons hd tl => simp [joinSpecs]
    · cases c with
      | nil =>
        simp only [joinSpecs, List.nil_append]
        exact joinSpecs_nonempty hcs
      | cons hd tl => simp [joinSpecs]

private theorem mem_joinSpecs :
    ∀ {chunks : List (List ProtoSpec)} {s : ProtoSpec},
      s ∈ joinSpecs chunks → ∃ c ∈ chunks, s ∈ c
  | [], _, hm => by simp [joinSpecs] at hm
  | c :: cs, s, hm => by
    simp only [joinSpecs, List.mem_append] at hm
    rcases hm with hmc | hmcs
    · exact ⟨c, List.Mem.head _, hmc⟩
    · rcases mem_joinSpecs hmcs with ⟨c', hc', hs'⟩
      exact ⟨c', List.Mem.tail _ hc', hs'⟩

theorem checkProtoChunks_sound {chunks : List (List ProtoSpec)}
    (h : checkProtoChunks chunks = true) :
    joinSpecs chunks ≠ [] ∧ ∀ s ∈ joinSpecs chunks, ProtoSafe s := by
  dsimp only [checkProtoChunks] at h
  simp only [Bool.and_eq_true, List.all_eq_true] at h
  refine ⟨joinSpecs_nonempty h.1, ?_⟩
  intro s hs
  rcases mem_joinSpecs hs with ⟨c, hc, hsc⟩
  exact checkProtoBool_sound (h.2 c hc s hsc)

theorem protoAll_cons {c : List ProtoSpec} {cs : List (List ProtoSpec)}
    (hc : (c.all checkProtoBool) = true)
    (hcs : (cs.all (fun x => x.all checkProtoBool)) = true) :
    ((c :: cs).all (fun x => x.all checkProtoBool)) = true := by
  simp only [List.all_cons, hc, hcs, Bool.and_self]

theorem checkProtoChunks_parts {chunks : List (List ProtoSpec)}
    (hne : chunks.any (fun c => !c.isEmpty) = true)
    (hall : (chunks.all (fun c => c.all checkProtoBool)) = true) :
    joinSpecs chunks ≠ [] ∧ ∀ s ∈ joinSpecs chunks, ProtoSafe s :=
  checkProtoChunks_sound (by simp [checkProtoChunks, hne, hall])

/-! ## Part 2: Executable O(N) `AsmLifetime` witness checker and monotonicity soundness proof -/

def sgprSubset (cs as_ : List Nat) : Bool :=
  cs.all (fun r => as_.contains r)

def vaItemSub (ci ai : VaItem) : Bool :=
  (ci.valClass == ai.valClass) &&
  decide (ai.same ≤ ci.same) &&
  spansSubset ci.dst ai.dst &&
  spansSubset ci.src ai.src

def vmItemSub (ci ai : VmItem) : Bool :=
  (ci.memClass == ai.memClass) &&
  decide (ai.same ≤ ci.same) &&
  (ci.ctr == ai.ctr) &&
  decide (ai.cy ≤ ci.cy) &&
  spansSubset ci.src ai.src

def vaListSub (cs as_ : List VaItem) : Bool :=
  cs.all (fun ci => as_.any (fun ai => vaItemSub ci ai))

def vmListSub (cs as_ : List VmItem) : Bool :=
  cs.all (fun ci => as_.any (fun ai => vmItemSub ci ai))

/-- Well-formed concrete MSB state (`0..3`). -/
def stateWf (st : AsmState) : Bool :=
  msbValid st.msb0 && msbValid st.msb1 && msbValid st.msb2 && msbValid st.msb3

/-- Abstract state subsumption: `subsumes c a = true` means `a` conservatively over-approximates `c`
for every G5 hang rule and Mode-2 in-flight register dependency. -/
def subsumes (c a : AsmState) : Bool :=
  decide (c.tdmOut ≤ a.tdmOut) &&
  decide (c.asyncOut ≤ a.asyncOut) &&
  sgprSubset c.pendingSmem a.pendingSmem &&
  (!a.sccFromCmp || c.sccFromCmp) &&
  (!c.justSetMode || a.justSetMode) &&
  (!c.justCmpx || a.justCmpx) &&
  (!a.justIdle || c.justIdle) &&
  decide (c.clauseRem = a.clauseRem) &&
  decide (c.clauseCat = a.clauseCat) &&
  optSub c.mode a.mode &&
  optSub c.msb0 a.msb0 &&
  optSub c.msb1 a.msb1 &&
  optSub c.msb2 a.msb2 &&
  optSub c.msb3 a.msb3 &&
  vaListSub c.vaItems a.vaItems &&
  vmListSub c.vmItems a.vmItems

/-- Linear O(N) CFG fixpoint witness check over non-empty `prog.blocks`. -/
def checkAsmWitness (prog : AsmProg) (cfg : AsmLaunchCfg) (witness : List AsmState) : Bool :=
  !prog.blocks.isEmpty &&
  match witness[0]? with
  | none => false
  | some w0 =>
    subsumes AsmState.init w0 &&
    (List.range prog.blocks.length).all (fun bi =>
      match prog.blocks[bi]?, witness[bi]? with
      | some blk, some wb =>
        match runInsts cfg wb blk.insts with
        | none => false
        | some exitSt =>
          blk.succs.all (fun s =>
            match prog.blocks[s]?, witness[s]? with
            | some _, some ws => subsumes exitSt ws
            | _, _ => false)
      | _, _ => false)

theorem sgprDisjoint_mono {xs cPend aPend : List Nat}
    (hsub : sgprSubset cPend aPend = true)
    (hdisj : sgprDisjoint xs aPend = true) :
    sgprDisjoint xs cPend = true := by
  simp only [sgprSubset, sgprDisjoint, List.all_eq_true] at hsub hdisj ⊢
  intro r hr
  have ha := hdisj r hr
  cases hc : cPend.contains r with
  | false => rfl
  | true =>
    have hmem : r ∈ cPend := List.mem_of_elem_eq_true hc
    have hamem := hsub r hmem
    rw [hamem] at ha
    contradiction

theorem sgprSubset_prepend {dsts cPend aPend : List Nat}
    (hsub : sgprSubset cPend aPend = true) :
    sgprSubset (dsts ++ cPend) (dsts ++ aPend) = true := by
  simp only [sgprSubset, List.all_append, Bool.and_eq_true, List.all_eq_true] at hsub ⊢
  constructor
  · intro r hr
    exact List.elem_eq_true_of_mem (List.mem_append_left aPend hr)
  · intro r hr
    have ha : r ∈ aPend := List.mem_of_elem_eq_true (hsub r hr)
    exact List.elem_eq_true_of_mem (List.mem_append_right dsts ha)

theorem msb_all_valid {st : AsmState} (hwf : stateWf st = true) :
    ∀ s : Fin 4, msbValid (st.msb s) = true := by
  simp only [stateWf, Bool.and_eq_true] at hwf
  rcases hwf with ⟨⟨⟨h0, h1⟩, h2⟩, h3⟩
  intro ⟨v, hv⟩
  have hcases : v = 0 ∨ v = 1 ∨ v = 2 ∨ v = 3 := by omega
  rcases hcases with rfl | rfl | rfl | rfl <;> simp [AsmState.msb, h0, h1, h2, h3]

theorem msb_all_sub {c a : AsmState}
    (h0 : optSub c.msb0 a.msb0 = true)
    (h1 : optSub c.msb1 a.msb1 = true)
    (h2 : optSub c.msb2 a.msb2 = true)
    (h3 : optSub c.msb3 a.msb3 = true) :
    ∀ s : Fin 4, optSub (c.msb s) (a.msb s) = true := by
  intro ⟨v, hv⟩
  have hcases : v = 0 ∨ v = 1 ∨ v = 2 ∨ v = 3 := by omega
  rcases hcases with rfl | rfl | rfl | rfl <;> simp [AsmState.msb, h0, h1, h2, h3]

theorem mode2Safe_mono {c a : AsmState} {isValu : Bool}
    {rdsC rdsA wrsC wrsA : List VgprSpan}
    (hmode : optSub c.mode a.mode = true)
    (hva : vaListSub c.vaItems a.vaItems = true)
    (hvm : vmListSub c.vmItems a.vmItems = true)
    (hrds : spansSubset rdsC rdsA = true)
    (hwrs : spansSubset wrsC wrsA = true)
    (hsafe : mode2Safe a isValu rdsA wrsA = true) :
    mode2Safe c isValu rdsC wrsC = true := by
  unfold mode2Safe at hsafe ⊢
  cases hcmode : (c.mode == some 0) with
  | true => simp
  | false =>
    have hamode : (a.mode == some 0) = false := by
      cases hm : a.mode with
      | none => rfl
      | some v =>
        rw [hm] at hmode
        simp only [optSub, decide_eq_true_eq] at hmode
        cases hv : (some v == some 0) with
        | false => rfl
        | true =>
          simp only [beq_iff_eq] at hv
          rw [hv] at hmode
          simp [hmode] at hcmode
    rw [hamode] at hsafe
    simp only [Bool.false_eq_true, ↓reduceIte, Bool.and_eq_true] at hsafe ⊢
    rcases hsafe with ⟨hvaOk, hvmOk⟩
    constructor
    · cases isValu
      · simp only [Bool.false_eq_true, ↓reduceIte, List.all_eq_true, Bool.and_eq_true,
          Bool.not_eq_true'] at hvaOk ⊢
        simp only [vaListSub, List.all_eq_true] at hva
        intro ci hci
        have hex := hva ci hci
        simp only [List.any_eq_true, vaItemSub, Bool.and_eq_true] at hex
        rcases hex with ⟨ai, hai, ⟨⟨_, _⟩, hdst⟩, hsrc⟩
        rcases hvaOk ai hai with ⟨⟨no1, no2⟩, no3⟩
        refine ⟨⟨?_, ?_⟩, ?_⟩
        · cases hov : spansOverlap rdsC ci.dst with
          | false => rfl
          | true =>
            have := spansOverlap_mono hrds hdst hov
            rw [this] at no1; contradiction
        · cases hov : spansOverlap wrsC ci.dst with
          | false => rfl
          | true =>
            have := spansOverlap_mono hwrs hdst hov
            rw [this] at no2; contradiction
        · cases hov : spansOverlap wrsC ci.src with
          | false => rfl
          | true =>
            have := spansOverlap_mono hwrs hsrc hov
            rw [this] at no3; contradiction
      · simp
    · simp only [List.all_eq_true, Bool.not_eq_true'] at hvmOk ⊢
      simp only [vmListSub, List.all_eq_true] at hvm
      intro ci hci
      have hex := hvm ci hci
      simp only [List.any_eq_true, vmItemSub, Bool.and_eq_true] at hex
      rcases hex with ⟨ai, hai, _, hsrc⟩
      have no1 := hvmOk ai hai
      cases hov : spansOverlap wrsC ci.src with
      | false => rfl
      | true =>
        have := spansOverlap_mono hwrs hsrc hov
        rw [this] at no1; contradiction

theorem vaMixed_mono {c a : AsmState}
    (hva : vaListSub c.vaItems a.vaItems = true)
    (hmix : c.vaMixed = true) :
    a.vaMixed = true := by
  unfold AsmState.vaMixed at hmix ⊢
  cases hcs : c.vaItems with
  | nil => rw [hcs] at hmix; contradiction
  | cons x rest =>
    rw [hcs] at hmix hva
    simp only [List.any_eq_true, bne_iff_ne] at hmix
    rcases hmix with ⟨y, hy, hne⟩
    simp only [vaListSub, List.all_cons, Bool.and_eq_true, List.all_eq_true] at hva
    rcases hva with ⟨hx, hrest⟩
    have hyA := hrest y hy
    simp only [List.any_eq_true, vaItemSub, Bool.and_eq_true, beq_iff_eq] at hx hyA
    rcases hx with ⟨ax, hax, ⟨⟨hcx, _⟩, _⟩, _⟩
    rcases hyA with ⟨ay, hay, ⟨⟨hcy, _⟩, _⟩, _⟩
    cases has : a.vaItems with
    | nil => rw [has] at hax; cases hax
    | cons a0 arest =>
      rw [has] at hax hay
      simp only [List.any_eq_true, bne_iff_ne]
      by_cases h0 : ax.valClass = a0.valClass
      · cases hay with
        | head => omega
        | tail _ hay' => exact ⟨ay, hay', by omega⟩
      · cases hax with
        | head => exact absurd rfl h0
        | tail _ hax' => exact ⟨ax, hax', h0⟩

theorem vaListSub_waitAlu {c a : AsmState} {vd : Nat}
    (hva : vaListSub c.vaItems a.vaItems = true) :
    vaListSub
      (c.vaItems.filter (fun it => decide (vd ≥ 15) || !(vd == 0 || (!c.vaMixed && decide (it.same ≥ vd)))))
      (a.vaItems.filter (fun it => decide (vd ≥ 15) || !(vd == 0 || (!a.vaMixed && decide (it.same ≥ vd))))) = true := by
  simp only [vaListSub, List.all_eq_true] at hva ⊢
  intro ci hci
  rw [List.mem_filter] at hci
  rcases hci with ⟨hci_mem, hci_keep⟩
  have hex := hva ci hci_mem
  simp only [List.any_eq_true] at hex ⊢
  rcases hex with ⟨ai, hai_mem, hsub⟩
  refine ⟨ai, ?_, hsub⟩
  rw [List.mem_filter]
  refine ⟨hai_mem, ?_⟩
  by_cases h15 : vd ≥ 15
  · simp [h15]
  · simp only [h15, decide_false, Bool.false_or] at hci_keep ⊢
    cases hv0 : (vd == 0) with
    | true => rw [hv0] at hci_keep; contradiction
    | false =>
      simp only [hv0, Bool.false_or, Bool.not_eq_true'] at hci_keep ⊢
      cases hma : a.vaMixed with
      | true => simp
      | false =>
        have hmc : c.vaMixed = false := by
          cases hmc0 : c.vaMixed with
          | false => rfl
          | true =>
            have := vaMixed_mono (by simp only [vaListSub, List.all_eq_true]; exact hva) hmc0
            rw [hma] at this; contradiction
        rw [hmc] at hci_keep
        simp only [Bool.not_false, Bool.true_and, decide_eq_false_iff_not] at hci_keep ⊢
        simp only [vaItemSub, Bool.and_eq_true, decide_eq_true_eq] at hsub
        rcases hsub with ⟨⟨⟨_, hle⟩, _⟩, _⟩
        omega

theorem vmListSub_waitAlu {cs as_ : List VmItem} {vm : Nat}
    (hvm : vmListSub cs as_ = true) :
    vmListSub
      (cs.filter (fun it => decide (vm ≥ 7) || !(vm == 0 || decide (it.same ≥ vm))))
      (as_.filter (fun it => decide (vm ≥ 7) || !(vm == 0 || decide (it.same ≥ vm)))) = true := by
  simp only [vmListSub, List.all_eq_true] at hvm ⊢
  intro ci hci
  rw [List.mem_filter] at hci
  rcases hci with ⟨hci_mem, hci_keep⟩
  have hex := hvm ci hci_mem
  simp only [List.any_eq_true] at hex ⊢
  rcases hex with ⟨ai, hai_mem, hsub⟩
  refine ⟨ai, ?_, hsub⟩
  rw [List.mem_filter]
  refine ⟨hai_mem, ?_⟩
  by_cases h7 : vm ≥ 7
  · simp [h7]
  · simp only [h7, decide_false, Bool.false_or] at hci_keep ⊢
    cases hv0 : (vm == 0) with
    | true => rw [hv0] at hci_keep; contradiction
    | false =>
      simp only [hv0, Bool.false_or, Bool.not_eq_true', decide_eq_false_iff_not] at hci_keep ⊢
      simp only [vmItemSub, Bool.and_eq_true, decide_eq_true_eq] at hsub
      rcases hsub with ⟨⟨⟨⟨_, hle⟩, _⟩, _⟩, _⟩
      omega

theorem vmListSub_waitCtr {cs as_ : List VmItem} {ctr n : Nat}
    (hvm : vmListSub cs as_ = true) :
    vmListSub
      (cs.filter (fun it => !(it.ctr == ctr && (n == 0 || decide (it.cy ≥ n)))))
      (as_.filter (fun it => !(it.ctr == ctr && (n == 0 || decide (it.cy ≥ n))))) = true := by
  simp only [vmListSub, List.all_eq_true] at hvm ⊢
  intro ci hci
  rw [List.mem_filter] at hci
  rcases hci with ⟨hci_mem, hci_keep⟩
  have hex := hvm ci hci_mem
  simp only [List.any_eq_true] at hex ⊢
  rcases hex with ⟨ai, hai_mem, hsub⟩
  refine ⟨ai, ?_, hsub⟩
  rw [List.mem_filter]
  refine ⟨hai_mem, ?_⟩
  simp only [vmItemSub, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hsub
  rcases hsub with ⟨⟨⟨⟨_, _⟩, hctr⟩, hcy⟩, _⟩
  rw [← hctr]
  cases hc : (ci.ctr == ctr) with
  | false => simp
  | true =>
    rw [hc] at hci_keep
    simp only [Bool.true_and] at hci_keep ⊢
    cases hn0 : (n == 0) with
    | true => rw [hn0] at hci_keep; contradiction
    | false =>
      rw [hn0] at hci_keep
      simp only [Bool.false_or, Bool.not_eq_true', decide_eq_false_iff_not] at hci_keep ⊢
      omega

theorem vaListSub_bump {cs as_ : List VaItem} {valClass valW : Nat}
    (hva : vaListSub cs as_ = true) :
    vaListSub
      (cs.map (fun it => if it.valClass == valClass then { it with same := min 64 (it.same + valW) } else it))
      (as_.map (fun it => if it.valClass == valClass then { it with same := min 64 (it.same + valW) } else it)) = true := by
  simp only [vaListSub, List.all_map, List.all_eq_true, Function.comp_apply] at hva ⊢
  intro ci hci
  have hex := hva ci hci
  simp only [List.any_map, List.any_eq_true, Function.comp_apply] at hex ⊢
  rcases hex with ⟨ai, hai, hsub⟩
  refine ⟨ai, hai, ?_⟩
  simp only [vaItemSub, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hsub
  rcases hsub with ⟨⟨⟨hcl, hsame⟩, hdst⟩, hsrc⟩
  rw [hcl]
  cases hc : (ai.valClass == valClass) with
  | true =>
    simp only [↓reduceIte, vaItemSub, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq, true_and]
    exact ⟨⟨by omega, hdst⟩, hsrc⟩
  | false =>
    simp only [Bool.false_eq_true, ↓reduceIte, vaItemSub, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq]
    exact ⟨⟨⟨hcl, hsame⟩, hdst⟩, hsrc⟩

theorem vmListSub_bump {cs as_ : List VmItem} {memClass memCtr : Nat}
    (hvm : vmListSub cs as_ = true) :
    vmListSub
      (cs.map (fun it =>
        { it with
          same := if it.memClass == memClass then min 64 (it.same + 1) else it.same,
          cy := if it.ctr == memCtr then min 64 (it.cy + 1) else it.cy }))
      (as_.map (fun it =>
        { it with
          same := if it.memClass == memClass then min 64 (it.same + 1) else it.same,
          cy := if it.ctr == memCtr then min 64 (it.cy + 1) else it.cy })) = true := by
  simp only [vmListSub, List.all_map, List.all_eq_true, Function.comp_apply] at hvm ⊢
  intro ci hci
  have hex2 := hvm ci hci
  simp only [List.any_map, List.any_eq_true, Function.comp_apply] at hex2 ⊢
  rcases hex2 with ⟨ai, hai, hsub⟩
  refine ⟨ai, hai, ?_⟩
  simp only [vmItemSub, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hsub
  rcases hsub with ⟨⟨⟨⟨hcl, hsame⟩, hctr⟩, hcy⟩, hsrc⟩
  rw [hcl, hctr]
  simp only [vmItemSub, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq, true_and, and_true]
  refine ⟨⟨?_, ?_⟩, hsrc⟩
  · split <;> omega
  · split <;> omega

theorem vaListSub_cons {ci ai : VaItem} {cs as_ : List VaItem}
    (hhead : vaItemSub ci ai = true) (htail : vaListSub cs as_ = true) :
    vaListSub (ci :: cs) (ai :: as_) = true := by
  simp only [vaListSub, List.all_cons, Bool.and_eq_true, List.any_cons, Bool.or_eq_true]
  refine ⟨Or.inl hhead, ?_⟩
  simp only [vaListSub, List.all_eq_true] at htail ⊢
  intro x hx
  simp only [Bool.or_eq_true]
  exact Or.inr (htail x hx)

theorem vmListSub_cons {ci ai : VmItem} {cs as_ : List VmItem}
    (hhead : vmItemSub ci ai = true) (htail : vmListSub cs as_ = true) :
    vmListSub (ci :: cs) (ai :: as_) = true := by
  simp only [vmListSub, List.all_cons, Bool.and_eq_true, List.any_cons, Bool.or_eq_true]
  refine ⟨Or.inl hhead, ?_⟩
  simp only [vmListSub, List.all_eq_true] at htail ⊢
  intro x hx
  simp only [Bool.or_eq_true]
  exact Or.inr (htail x hx)

theorem impBool_true {p q : Bool} (himp : (!p || q) = true) (hp : p = true) : q = true := by
  rw [hp] at himp
  simpa using himp

theorem impBool_false {p q : Bool} (himp : (!p || q) = true) (hq : q = false) : p = false := by
  rw [hq] at himp
  cases p with
  | false => rfl
  | true => contradiction

theorem impBool_trans_rev {a b c : Bool} (h1 : (!b || a) = true) (h2 : (!c || b) = true) :
    (!c || a) = true := by
  revert h1 h2
  cases a <;> cases b <;> cases c <;> decide

theorem impBool_trans_fwd {a b c : Bool} (h1 : (!a || b) = true) (h2 : (!b || c) = true) :
    (!a || c) = true := by
  revert h1 h2
  cases a <;> cases b <;> cases c <;> decide

theorem impBool_refl (b : Bool) : (!b || b) = true := by
  cases b <;> rfl

theorem optSub_refl (x : Option Nat) : optSub x x = true := by
  cases x <;> simp [optSub]

theorem subsumes_mk {c a : AsmState}
    (htdm : c.tdmOut ≤ a.tdmOut)
    (hasy : c.asyncOut ≤ a.asyncOut)
    (hpend : sgprSubset c.pendingSmem a.pendingSmem = true)
    (hscc : (!a.sccFromCmp || c.sccFromCmp) = true)
    (hsetm : (!c.justSetMode || a.justSetMode) = true)
    (hcmpx : (!c.justCmpx || a.justCmpx) = true)
    (hidle : (!a.justIdle || c.justIdle) = true)
    (hcrem : c.clauseRem = a.clauseRem)
    (hccat : c.clauseCat = a.clauseCat)
    (hmode : optSub c.mode a.mode = true)
    (hmsb0 : optSub c.msb0 a.msb0 = true)
    (hmsb1 : optSub c.msb1 a.msb1 = true)
    (hmsb2 : optSub c.msb2 a.msb2 = true)
    (hmsb3 : optSub c.msb3 a.msb3 = true)
    (hva : vaListSub c.vaItems a.vaItems = true)
    (hvm : vmListSub c.vmItems a.vmItems = true) :
    subsumes c a = true := by
  unfold subsumes
  simp only [Bool.and_eq_true, decide_eq_true_eq]
  exact ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨htdm, hasy⟩, hpend⟩, hscc⟩, hsetm⟩, hcmpx⟩, hidle⟩, hcrem⟩, hccat⟩,
    hmode⟩, hmsb0⟩, hmsb1⟩, hmsb2⟩, hmsb3⟩, hva⟩, hvm⟩

/-- Single-instruction monotonicity: if `c` is subsumed by `a` and `a` steps safely to `a'`,
then `c` also steps safely to some `c'` with `stateWf c'` and `subsumes c' a'`. -/
theorem stepInst_mono {cfg : AsmLaunchCfg} {c a a' : AsmState} {inst : AsmInst}
    (hwf : stateWf c = true)
    (hsub : subsumes c a = true)
    (hstep : stepInst cfg a inst = some a') :
    ∃ c', stepInst cfg c inst = some c' ∧ stateWf c' = true ∧ subsumes c' a' = true := by
  simp only [subsumes, Bool.and_eq_true, decide_eq_true_eq] at hsub
  rcases hsub with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨htdm, hasy⟩, hpend⟩, hscc⟩, hsetm⟩, hcmpx⟩, hidle⟩, hcrem⟩, hccat⟩, hmode⟩, hmsb0⟩, hmsb1⟩, hmsb2⟩, hmsb3⟩, hva⟩, hvm⟩
  cases inst with
  | nop =>
    dsimp only [stepInst] at hstep ⊢
    rw [hcrem, hccat]
    injection hstep with ha'; subst ha'
    refine ⟨_, rfl, hwf, ?_⟩
    exact subsumes_mk htdm hasy hpend hscc rfl rfl rfl rfl rfl hmode hmsb0 hmsb1 hmsb2 hmsb3 hva hvm
  | setSchedMode m =>
    dsimp only [stepInst] at hstep ⊢
    rw [hcrem]
    split at hstep
    · contradiction
    · rename_i hcr0
      rw [ite_neg_eq hcr0]
      cases m with
      | none => contradiction
      | some mv =>
        cases mv with
        | zero =>
          injection hstep with ha'; subst ha'
          refine ⟨_, rfl, hwf, ?_⟩
          exact subsumes_mk htdm hasy hpend hscc rfl rfl rfl rfl hccat (optSub_refl _) hmsb0 hmsb1 hmsb2 hmsb3 hva hvm
        | succ mv1 =>
          cases mv1 with
          | zero => contradiction
          | succ mv2 =>
            cases mv2 with
            | zero =>
              injection hstep with ha'; subst ha'
              refine ⟨_, rfl, hwf, ?_⟩
              exact subsumes_mk htdm hasy hpend hscc rfl rfl rfl rfl hccat (optSub_refl _) hmsb0 hmsb1 hmsb2 hmsb3 hva hvm
            | succ _ => contradiction
  | setSchedXdlNoStall =>
    dsimp only [stepInst] at hstep ⊢
    rw [hcrem]
    split at hstep <;> try contradiction
    rename_i hcr0
    rw [ite_pos_eq hcr0]
    injection hstep with ha'; subst ha'
    refine ⟨_, rfl, hwf, ?_⟩
    exact subsumes_mk htdm hasy hpend hscc rfl rfl rfl rfl hccat hmode hmsb0 hmsb1 hmsb2 hmsb3 hva hvm
  | setVgprMsb m0 m1 m2 m3 =>
    dsimp only [stepInst] at hstep ⊢
    rw [hcrem]
    split at hstep
    · contradiction
    · rename_i hcondA
      simp only [Bool.or_eq_true] at hcondA
      have hcrF : (a.clauseRem != 0) = false := by
        cases h1 : (a.clauseRem != 0) with
        | false => rfl
        | true => exact False.elim (hcondA (Or.inl h1))
      have hsmA : a.justSetMode = false := by
        cases h2 : a.justSetMode with
        | false => rfl
        | true => exact False.elim (hcondA (Or.inr h2))
      have hsmC : c.justSetMode = false := impBool_false hsetm hsmA
      rw [hcrF, hsmC]
      simp only [Bool.false_or, Bool.false_eq_true, ↓reduceIte]
      split at hstep <;> try contradiction
      rename_i hmvalid
      rw [ite_pos_eq hmvalid]
      injection hstep with ha'; subst ha'
      refine ⟨_, rfl, hmvalid, ?_⟩
      exact subsumes_mk htdm hasy hpend hscc rfl rfl rfl rfl hccat hmode (optSub_refl _) (optSub_refl _) (optSub_refl _) (optSub_refl _) hva hvm
  | setWaveMode =>
    dsimp only [stepInst] at hstep ⊢
    rw [hcrem]
    split at hstep <;> try contradiction
    rename_i hcr0
    rw [ite_pos_eq hcr0]
    injection hstep with ha'; subst ha'
    refine ⟨_, rfl, hwf, ?_⟩
    exact subsumes_mk htdm hasy hpend hscc rfl rfl rfl rfl hccat hmode hmsb0 hmsb1 hmsb2 hmsb3 hva hvm
  | getRegReqIdle =>
    dsimp only [stepInst] at hstep ⊢
    rw [hcrem]
    split at hstep <;> try contradiction
    rename_i hcondA
    simp only [Bool.and_eq_true] at hcondA
    have hcid := impBool_true hidle hcondA.2
    have hcondC : (a.clauseRem == 0 && c.justIdle) = true := by simp [hcondA.1, hcid]
    rw [ite_pos_eq hcondC]
    injection hstep with ha'; subst ha'
    refine ⟨_, rfl, hwf, ?_⟩
    exact subsumes_mk htdm hasy hpend hscc rfl rfl rfl rfl hccat hmode hmsb0 hmsb1 hmsb2 hmsb3 hva hvm
  | waitIdle =>
    dsimp only [stepInst] at hstep ⊢
    rw [hcrem]
    split at hstep <;> try contradiction
    rename_i hcr0
    rw [ite_pos_eq hcr0]
    injection hstep with ha'; subst ha'
    refine ⟨_, rfl, hwf, ?_⟩
    exact subsumes_mk (Nat.le_refl 0) (Nat.le_refl 0) rfl hscc rfl rfl rfl rfl hccat hmode hmsb0 hmsb1 hmsb2 hmsb3 rfl rfl
  | sLoad dsts srcs =>
    dsimp only [stepInst] at hstep ⊢
    rw [hcrem, hccat]
    cases hcl : stepClause a.clauseRem a.clauseCat 1 with
    | none => rw [hcl] at hstep; contradiction
    | some pair =>
      rcases pair with ⟨cr, cc⟩
      rw [hcl] at hstep
      dsimp only at hstep ⊢
      split at hstep <;> try contradiction
      rename_i hok
      simp only [Bool.and_eq_true] at hok
      have hokC : (sgprDisjoint srcs c.pendingSmem && sgprDisjoint dsts c.pendingSmem) = true := by
        simp [sgprDisjoint_mono hpend hok.1, sgprDisjoint_mono hpend hok.2]
      rw [ite_pos_eq hokC]
      injection hstep with ha'; subst ha'
      refine ⟨_, rfl, hwf, ?_⟩
      exact subsumes_mk htdm hasy (sgprSubset_prepend hpend) hscc rfl rfl rfl rfl rfl hmode hmsb0 hmsb1 hmsb2 hmsb3 hva hvm
  | waitKm n =>
    dsimp only [stepInst] at hstep ⊢
    rw [hcrem]
    split at hstep
    · contradiction
    · rename_i hcond
      rw [ite_neg_eq hcond]
      injection hstep with ha'; subst ha'
      have hp' : sgprSubset (if n == 0 then [] else c.pendingSmem) (if n == 0 then [] else a.pendingSmem) = true := by
        cases (n == 0)
        · exact hpend
        · rfl
      refine ⟨_, rfl, hwf, ?_⟩
      exact subsumes_mk htdm hasy hp' hscc rfl rfl rfl rfl hccat hmode hmsb0 hmsb1 hmsb2 hmsb3 hva hvm
  | waitCtr ctr n =>
    dsimp only [stepInst] at hstep ⊢
    rw [hcrem]
    split at hstep
    · contradiction
    · rename_i hcond
      rw [ite_neg_eq hcond]
      injection hstep with ha'; subst ha'
      have htdm' : (if ctr == 4 then min c.tdmOut n else c.tdmOut) ≤ (if ctr == 4 then min a.tdmOut n else a.tdmOut) := by
        cases (ctr == 4)
        · exact htdm
        · simp only [↓reduceIte]; omega
      have hasy' : (if ctr == 3 then min c.asyncOut n else c.asyncOut) ≤ (if ctr == 3 then min a.asyncOut n else a.asyncOut) := by
        cases (ctr == 3)
        · exact hasy
        · simp only [↓reduceIte]; omega
      have hvm' : vmListSub
          (if decide (ctr ≤ 3) then c.vmItems.filter (fun it => !(it.ctr == ctr && (n == 0 || decide (it.cy ≥ n)))) else c.vmItems)
          (if decide (ctr ≤ 3) then a.vmItems.filter (fun it => !(it.ctr == ctr && (n == 0 || decide (it.cy ≥ n)))) else a.vmItems) = true := by
        cases decide (ctr ≤ 3)
        · exact hvm
        · exact vmListSub_waitCtr hvm
      refine ⟨_, rfl, hwf, ?_⟩
      exact subsumes_mk htdm' hasy' hpend hscc rfl rfl rfl rfl hccat hmode hmsb0 hmsb1 hmsb2 hmsb3 hva hvm'
  | waitAlu vd vm =>
    dsimp only [stepInst] at hstep ⊢
    rw [hcrem]
    split at hstep
    · contradiction
    · rename_i hcond
      rw [ite_neg_eq hcond]
      injection hstep with ha'; subst ha'
      refine ⟨_, rfl, hwf, ?_⟩
      exact subsumes_mk htdm hasy hpend hscc rfl rfl (impBool_refl _) rfl hccat hmode hmsb0 hmsb1 hmsb2 hmsb3
        (vaListSub_waitAlu hva) (vmListSub_waitAlu hvm)
  | tensorOp isStore sgprs =>
    dsimp only [stepInst] at hstep ⊢
    rw [hcrem]
    split at hstep
    · contradiction
    · rename_i hcondA
      have hcondC : ¬((a.clauseRem != 0 || decide (c.tdmOut > 10) || !sgprDisjoint sgprs c.pendingSmem) = true) := by
        intro hbad
        apply hcondA
        simp only [Bool.or_eq_true, Bool.not_eq_true', decide_eq_true_eq] at hbad ⊢
        rcases hbad with (h1 | h2) | h3
        · exact Or.inl (Or.inl h1)
        · exact Or.inl (Or.inr (by omega))
        · cases hsgA : sgprDisjoint sgprs a.pendingSmem with
          | false => exact Or.inr rfl
          | true =>
            have := sgprDisjoint_mono hpend hsgA
            rw [this] at h3; contradiction
      rw [ite_neg_eq hcondC]
      injection hstep with ha'; subst ha'
      refine ⟨_, rfl, hwf, ?_⟩
      have htdm1 : c.tdmOut + 1 ≤ a.tdmOut + 1 := by omega
      exact subsumes_mk htdm1 hasy hpend hscc rfl rfl rfl rfl hccat hmode hmsb0 hmsb1 hmsb2 hmsb3 hva hvm
  | asyncLdsOp rdRoles sgprs =>
    dsimp only [stepInst] at hstep ⊢
    rw [hcrem, hccat]
    cases hcl : stepClause a.clauseRem a.clauseCat 2 with
    | none => rw [hcl] at hstep; contradiction
    | some pair =>
      rcases pair with ⟨cr, cc⟩
      rw [hcl] at hstep
      dsimp only at hstep ⊢
      have hrdsSub := resolveRoles_mono (msb_all_valid hwf) (msb_all_sub hmsb0 hmsb1 hmsb2 hmsb3) rdRoles
      split at hstep
      · contradiction
      · rename_i hcondA
        have hcondC : ¬((!sgprDisjoint sgprs c.pendingSmem || !mode2Safe c false (resolveRoles c.msb rdRoles) []) = true) := by
          intro hbad
          apply hcondA
          simp only [Bool.or_eq_true, Bool.not_eq_true'] at hbad ⊢
          rcases hbad with h1 | h2
          · cases hsgA : sgprDisjoint sgprs a.pendingSmem with
            | false => exact Or.inl rfl
            | true => rw [sgprDisjoint_mono hpend hsgA] at h1; contradiction
          · cases hmA : mode2Safe a false (resolveRoles a.msb rdRoles) [] with
            | false => exact Or.inr rfl
            | true =>
              rw [mode2Safe_mono hmode hva hvm hrdsSub (by simp [spansSubset]) hmA] at h2
              contradiction
        rw [ite_neg_eq hcondC]
        injection hstep with ha'; subst ha'
        have hvm1 := vmListSub_bump (memClass := 0) (memCtr := 3) hvm
        have hvm2 : vmListSub
            (if rdRoles.isEmpty then
              c.vmItems.map (fun it => { it with same := if it.memClass == 0 then min 64 (it.same + 1) else it.same, cy := if it.ctr == 3 then min 64 (it.cy + 1) else it.cy })
            else { memClass := 0, same := 0, ctr := 3, cy := 0, src := resolveRoles c.msb rdRoles } ::
              c.vmItems.map (fun it => { it with same := if it.memClass == 0 then min 64 (it.same + 1) else it.same, cy := if it.ctr == 3 then min 64 (it.cy + 1) else it.cy }))
            (if rdRoles.isEmpty then
              a.vmItems.map (fun it => { it with same := if it.memClass == 0 then min 64 (it.same + 1) else it.same, cy := if it.ctr == 3 then min 64 (it.cy + 1) else it.cy })
            else { memClass := 0, same := 0, ctr := 3, cy := 0, src := resolveRoles a.msb rdRoles } ::
              a.vmItems.map (fun it => { it with same := if it.memClass == 0 then min 64 (it.same + 1) else it.same, cy := if it.ctr == 3 then min 64 (it.cy + 1) else it.cy })) = true := by
          cases rdRoles.isEmpty
          · exact vmListSub_cons (by simp [vmItemSub, hrdsSub]) hvm1
          · exact hvm1
        refine ⟨_, rfl, hwf, ?_⟩
        have hasy1 : c.asyncOut + 1 ≤ a.asyncOut + 1 := by omega
        exact subsumes_mk htdm hasy1 hpend hscc rfl rfl rfl rfl rfl hmode hmsb0 hmsb1 hmsb2 hmsb3 hva hvm2
  | barrierSignal barId isFirst =>
    dsimp only [stepInst] at hstep ⊢
    rw [hcrem]
    split at hstep
    · contradiction
    · rename_i hcond
      rw [ite_neg_eq hcond]
      injection hstep with ha'; subst ha'
      have hscc' : (!(if isFirst then true else a.sccFromCmp) || (if isFirst then true else c.sccFromCmp)) = true := by
        cases isFirst
        · exact hscc
        · rfl
      refine ⟨_, rfl, hwf, ?_⟩
      exact subsumes_mk htdm hasy hpend hscc' rfl rfl rfl rfl hccat hmode hmsb0 hmsb1 hmsb2 hmsb3 hva hvm
  | barrierWait barId immOk =>
    dsimp only [stepInst] at hstep ⊢
    rw [hcrem]
    split at hstep
    · contradiction
    · rename_i hcond
      rw [ite_neg_eq hcond]
      injection hstep with ha'; subst ha'
      refine ⟨_, rfl, hwf, ?_⟩
      exact subsumes_mk htdm hasy hpend hscc rfl rfl rfl rfl hccat hmode hmsb0 hmsb1 hmsb2 hmsb3 hva hvm
  | clause len memCat =>
    dsimp only [stepInst] at hstep ⊢
    rw [hcrem]
    split at hstep
    · contradiction
    · rename_i hcond
      rw [ite_neg_eq hcond]
      injection hstep with ha'; subst ha'
      refine ⟨_, rfl, hwf, ?_⟩
      exact subsumes_mk htdm hasy hpend hscc rfl rfl rfl rfl rfl hmode hmsb0 hmsb1 hmsb2 hmsb3 hva hvm
  | sleep forever =>
    dsimp only [stepInst] at hstep ⊢
    rw [hcrem]
    split at hstep
    · contradiction
    · rename_i hcond
      rw [ite_neg_eq hcond]
      injection hstep with ha'; subst ha'
      refine ⟨_, rfl, hwf, ?_⟩
      exact subsumes_mk htdm hasy hpend hscc rfl rfl rfl rfl hccat hmode hmsb0 hmsb1 hmsb2 hmsb3 hva hvm
  | sccProducer isCmp rds wrs =>
    dsimp only [stepInst] at hstep ⊢
    rw [hcrem]
    split at hstep
    · contradiction
    · rename_i hcondA
      have hcondC : ¬((a.clauseRem != 0 || !sgprDisjoint rds c.pendingSmem || !sgprDisjoint wrs c.pendingSmem) = true) := by
        intro hbad
        apply hcondA
        simp only [Bool.or_eq_true, Bool.not_eq_true'] at hbad ⊢
        rcases hbad with (h1 | h2) | h3
        · exact Or.inl (Or.inl h1)
        · cases hs1 : sgprDisjoint rds a.pendingSmem with
          | false => exact Or.inl (Or.inr rfl)
          | true => rw [sgprDisjoint_mono hpend hs1] at h2; contradiction
        · cases hs2 : sgprDisjoint wrs a.pendingSmem with
          | false => exact Or.inr rfl
          | true => rw [sgprDisjoint_mono hpend hs2] at h3; contradiction
      rw [ite_neg_eq hcondC]
      injection hstep with ha'; subst ha'
      refine ⟨_, rfl, hwf, ?_⟩
      exact subsumes_mk htdm hasy hpend (impBool_refl isCmp) rfl rfl rfl rfl hccat hmode hmsb0 hmsb1 hmsb2 hmsb3 hva hvm
  | cbranchScc =>
    dsimp only [stepInst] at hstep ⊢
    rw [hcrem]
    split at hstep
    · contradiction
    · rename_i hcondA
      have hcondC : ¬((a.clauseRem != 0 || !c.sccFromCmp) = true) := by
        intro hbad
        apply hcondA
        simp only [Bool.or_eq_true, Bool.not_eq_true'] at hbad ⊢
        rcases hbad with h1 | h2
        · exact Or.inl h1
        · cases hsA : a.sccFromCmp with
          | false => exact Or.inr rfl
          | true => rw [impBool_true hscc hsA] at h2; contradiction
      rw [ite_neg_eq hcondC]
      injection hstep with ha'; subst ha'
      refine ⟨_, rfl, hwf, ?_⟩
      exact subsumes_mk htdm hasy hpend hscc rfl rfl rfl rfl hccat hmode hmsb0 hmsb1 hmsb2 hmsb3 hva hvm
  | branchOther rds =>
    dsimp only [stepInst] at hstep ⊢
    rw [hcrem]
    split at hstep
    · contradiction
    · rename_i hcondA
      have hcondC : ¬((a.clauseRem != 0 || !sgprDisjoint rds c.pendingSmem) = true) := by
        intro hbad
        apply hcondA
        simp only [Bool.or_eq_true, Bool.not_eq_true'] at hbad ⊢
        rcases hbad with h1 | h2
        · exact Or.inl h1
        · cases hsA : sgprDisjoint rds a.pendingSmem with
          | false => exact Or.inr rfl
          | true => rw [sgprDisjoint_mono hpend hsA] at h2; contradiction
      rw [ite_neg_eq hcondC]
      injection hstep with ha'; subst ha'
      refine ⟨_, rfl, hwf, ?_⟩
      exact subsumes_mk htdm hasy hpend hscc rfl rfl rfl rfl hccat hmode hmsb0 hmsb1 hmsb2 hmsb3 hva hvm
  | valuOp valClass valW isCmpx isPermLane vopdOk dppOk reuseOk rdRoles wrRoles rdSgprs =>
    dsimp only [stepInst] at hstep ⊢
    rw [hcrem]
    split at hstep
    · contradiction
    · rename_i hc0
      rw [ite_neg_eq hc0]
      split at hstep
      · contradiction
      · rename_i hc1A
        have hc1C : ¬((isPermLane && c.justCmpx) = true) := by
          intro hbad
          apply hc1A
          simp only [Bool.and_eq_true] at hbad ⊢
          exact ⟨hbad.1, impBool_true hcmpx hbad.2⟩
        rw [ite_neg_eq hc1C]
        split at hstep
        · contradiction
        · rename_i hc2A
          have hc2C : ¬((!sgprDisjoint rdSgprs c.pendingSmem) = true) := by
            intro hbad
            apply hc2A
            cases hsA : sgprDisjoint rdSgprs a.pendingSmem with
            | false => rfl
            | true => rw [sgprDisjoint_mono hpend hsA] at hbad; contradiction
          rw [ite_neg_eq hc2C]
          have hrdsSub := resolveRoles_mono (msb_all_valid hwf) (msb_all_sub hmsb0 hmsb1 hmsb2 hmsb3) rdRoles
          have hwrsSub := resolveRoles_mono (msb_all_valid hwf) (msb_all_sub hmsb0 hmsb1 hmsb2 hmsb3) wrRoles
          split at hstep
          · contradiction
          · rename_i hm2A
            have hm2C : ¬((!mode2Safe c true (resolveRoles c.msb rdRoles) (resolveRoles c.msb wrRoles)) = true) := by
              intro hbad
              apply hm2A
              cases hmA : mode2Safe a true (resolveRoles a.msb rdRoles) (resolveRoles a.msb wrRoles) with
              | false => rfl
              | true => rw [mode2Safe_mono hmode hva hvm hrdsSub hwrsSub hmA] at hbad; contradiction
            rw [ite_neg_eq hm2C]
            injection hstep with ha'; subst ha'
            have hva1 := vaListSub_bump (valClass := valClass) (valW := valW) hva
            have hva2 : vaListSub
                (if rdRoles.isEmpty && wrRoles.isEmpty then
                  c.vaItems.map (fun it => if it.valClass == valClass then { it with same := min 64 (it.same + valW) } else it)
                else { valClass := valClass, same := 0, dst := resolveRoles c.msb wrRoles, src := resolveRoles c.msb rdRoles } ::
                  c.vaItems.map (fun it => if it.valClass == valClass then { it with same := min 64 (it.same + valW) } else it))
                (if rdRoles.isEmpty && wrRoles.isEmpty then
                  a.vaItems.map (fun it => if it.valClass == valClass then { it with same := min 64 (it.same + valW) } else it)
                else { valClass := valClass, same := 0, dst := resolveRoles a.msb wrRoles, src := resolveRoles a.msb rdRoles } ::
                  a.vaItems.map (fun it => if it.valClass == valClass then { it with same := min 64 (it.same + valW) } else it)) = true := by
              cases (rdRoles.isEmpty && wrRoles.isEmpty)
              · exact vaListSub_cons (by simp [vaItemSub, hwrsSub, hrdsSub]) hva1
              · exact hva1
            refine ⟨_, rfl, hwf, ?_⟩
            exact subsumes_mk htdm hasy hpend hscc rfl (impBool_refl isCmpx) rfl rfl hccat hmode hmsb0 hmsb1 hmsb2 hmsb3 hva2 hvm
  | memOp memCtr memClass clauseCat rdRoles wrRoles rdSgprs =>
    dsimp only [stepInst] at hstep ⊢
    rw [hcrem, hccat]
    cases hcl : stepClause a.clauseRem a.clauseCat clauseCat with
    | none => rw [hcl] at hstep; contradiction
    | some pair =>
      rcases pair with ⟨cr, cc⟩
      rw [hcl] at hstep
      dsimp only at hstep ⊢
      split at hstep
      · contradiction
      · rename_i hc2A
        have hc2C : ¬((!sgprDisjoint rdSgprs c.pendingSmem) = true) := by
          intro hbad
          apply hc2A
          cases hsA : sgprDisjoint rdSgprs a.pendingSmem with
          | false => rfl
          | true => rw [sgprDisjoint_mono hpend hsA] at hbad; contradiction
        rw [ite_neg_eq hc2C]
        have hrdsSub := resolveRoles_mono (msb_all_valid hwf) (msb_all_sub hmsb0 hmsb1 hmsb2 hmsb3) rdRoles
        have hwrsSub := resolveRoles_mono (msb_all_valid hwf) (msb_all_sub hmsb0 hmsb1 hmsb2 hmsb3) wrRoles
        split at hstep
        · contradiction
        · rename_i hm2A
          have hm2C : ¬((!mode2Safe c false (resolveRoles c.msb rdRoles) (resolveRoles c.msb wrRoles)) = true) := by
            intro hbad
            apply hm2A
            cases hmA : mode2Safe a false (resolveRoles a.msb rdRoles) (resolveRoles a.msb wrRoles) with
            | false => rfl
            | true => rw [mode2Safe_mono hmode hva hvm hrdsSub hwrsSub hmA] at hbad; contradiction
          rw [ite_neg_eq hm2C]
          injection hstep with ha'; subst ha'
          have hvm1 := vmListSub_bump (memClass := memClass) (memCtr := memCtr) hvm
          have hvm2 : vmListSub
              (if rdRoles.isEmpty then
                c.vmItems.map (fun it => { it with same := if it.memClass == memClass then min 64 (it.same + 1) else it.same, cy := if it.ctr == memCtr then min 64 (it.cy + 1) else it.cy })
              else { memClass := memClass, same := 0, ctr := memCtr, cy := 0, src := resolveRoles c.msb rdRoles } ::
                c.vmItems.map (fun it => { it with same := if it.memClass == memClass then min 64 (it.same + 1) else it.same, cy := if it.ctr == memCtr then min 64 (it.cy + 1) else it.cy }))
              (if rdRoles.isEmpty then
                a.vmItems.map (fun it => { it with same := if it.memClass == memClass then min 64 (it.same + 1) else it.same, cy := if it.ctr == memCtr then min 64 (it.cy + 1) else it.cy })
              else { memClass := memClass, same := 0, ctr := memCtr, cy := 0, src := resolveRoles a.msb rdRoles } ::
                a.vmItems.map (fun it => { it with same := if it.memClass == memClass then min 64 (it.same + 1) else it.same, cy := if it.ctr == memCtr then min 64 (it.cy + 1) else it.cy })) = true := by
            cases rdRoles.isEmpty
            · exact vmListSub_cons (by simp [vmItemSub, hrdsSub]) hvm1
            · exact hvm1
          refine ⟨_, rfl, hwf, ?_⟩
          exact subsumes_mk htdm hasy hpend hscc rfl rfl rfl rfl rfl hmode hmsb0 hmsb1 hmsb2 hmsb3 hva hvm2
  | forbiddenOp _ =>
    dsimp only [stepInst] at hstep; contradiction
  | endpgm =>
    dsimp only [stepInst] at hstep ⊢
    rw [hcrem]
    split at hstep <;> try contradiction
    rename_i hcondA
    simp only [Bool.and_eq_true, beq_iff_eq] at hcondA
    have hcondC : ((a.clauseRem == 0 && c.tdmOut == 0 && c.asyncOut == 0) = true) := by
      simp only [Bool.and_eq_true, beq_iff_eq]
      exact ⟨⟨hcondA.1.1, by omega⟩, by omega⟩
    rw [ite_pos_eq hcondC]
    injection hstep with ha'; subst ha'
    refine ⟨_, rfl, hwf, ?_⟩
    exact subsumes_mk htdm hasy hpend hscc rfl rfl rfl rfl hccat hmode hmsb0 hmsb1 hmsb2 hmsb3 hva hvm

theorem runInsts_mono {cfg : AsmLaunchCfg} {insts : List AsmInst} {c a a' : AsmState}
    (hwf : stateWf c = true)
    (hsub : subsumes c a = true)
    (hrun : runInsts cfg a insts = some a') :
    ∃ c', runInsts cfg c insts = some c' ∧ stateWf c' = true ∧ subsumes c' a' = true := by
  induction insts generalizing c a with
  | nil =>
    simp only [runInsts] at hrun ⊢
    injection hrun with ha'; subst ha'
    exact ⟨c, rfl, hwf, hsub⟩
  | cons i rest ih =>
    simp only [runInsts] at hrun ⊢
    cases hs : stepInst cfg a i with
    | none => rw [hs] at hrun; contradiction
    | some am =>
      rw [hs] at hrun
      rcases stepInst_mono hwf hsub hs with ⟨cm, hcs, hwf_cm, hsub_cm⟩
      rw [hcs]
      exact ih hwf_cm hsub_cm hrun

theorem subsumes_trans {s1 s2 s3 : AsmState}
    (h12 : subsumes s1 s2 = true) (h23 : subsumes s2 s3 = true) :
    subsumes s1 s3 = true := by
  unfold subsumes at h12 h23 ⊢
  simp only [Bool.and_eq_true] at h12 h23 ⊢
  rcases h12 with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨tdm12, asy12⟩, pend12⟩, scc12⟩, sm12⟩, cx12⟩, id12⟩, cr12⟩, cc12⟩, m12⟩, b0_12⟩, b1_12⟩, b2_12⟩, b3_12⟩, va12⟩, vm12⟩
  rcases h23 with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨tdm23, asy23⟩, pend23⟩, scc23⟩, sm23⟩, cx23⟩, id23⟩, cr23⟩, cc23⟩, m23⟩, b0_23⟩, b1_23⟩, b2_23⟩, b3_23⟩, va23⟩, vm23⟩
  simp only [decide_eq_true_eq] at tdm12 asy12 cr12 cc12 tdm23 asy23 cr23 cc23 ⊢
  have opt_tr : ∀ {x y z : Option Nat}, optSub x y = true → optSub y z = true → optSub x z = true := by
    intro x y z hxy hyz
    cases z with
    | none => rfl
    | some vz =>
      simp only [optSub, decide_eq_true_eq] at hyz ⊢
      rw [hyz] at hxy
      simpa [optSub, decide_eq_true_eq] using hxy
  have span_tr : ∀ {x y z : List VgprSpan}, spansSubset x y = true → spansSubset y z = true → spansSubset x z = true := by
    intro x y z hxy hyz
    simp only [spansSubset, List.all_eq_true] at hxy hyz ⊢
    intro sx hsx
    rcases List.any_eq_true.mp (hxy sx hsx) with ⟨sy, hsy, hsub1⟩
    rcases List.any_eq_true.mp (hyz sy hsy) with ⟨sz, hsz, hsub2⟩
    rw [List.any_eq_true]
    refine ⟨sz, hsz, ?_⟩
    simp only [VgprSpan.subsetOf, Bool.or_eq_true, Bool.and_eq_true, Nat.ble_eq] at hsub1 hsub2 ⊢
    omega
  refine ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨by omega, by omega⟩, ?_⟩, impBool_trans_rev scc12 scc23⟩,
    impBool_trans_fwd sm12 sm23⟩, impBool_trans_fwd cx12 cx23⟩, impBool_trans_rev id12 id23⟩,
    by omega⟩, by omega⟩, opt_tr m12 m23⟩, opt_tr b0_12 b0_23⟩, opt_tr b1_12 b1_23⟩,
    opt_tr b2_12 b2_23⟩, opt_tr b3_12 b3_23⟩, ?_⟩, ?_⟩
  · simp only [sgprSubset, List.all_eq_true] at pend12 pend23 ⊢
    intro r hr
    exact pend23 r (List.mem_of_elem_eq_true (pend12 r hr))
  · simp only [vaListSub, List.all_eq_true] at va12 va23 ⊢
    intro i1 hi1
    rcases List.any_eq_true.mp (va12 i1 hi1) with ⟨i2, hi2, hs12⟩
    rcases List.any_eq_true.mp (va23 i2 hi2) with ⟨i3, hi3, hs23⟩
    rw [List.any_eq_true]
    refine ⟨i3, hi3, ?_⟩
    simp only [vaItemSub, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hs12 hs23 ⊢
    rcases hs12 with ⟨⟨⟨c1, s1_le⟩, d1⟩, sr1⟩
    rcases hs23 with ⟨⟨⟨c2, s2_le⟩, d2⟩, sr2⟩
    exact ⟨⟨⟨by omega, by omega⟩, span_tr d1 d2⟩, span_tr sr1 sr2⟩
  · simp only [vmListSub, List.all_eq_true] at vm12 vm23 ⊢
    intro i1 hi1
    rcases List.any_eq_true.mp (vm12 i1 hi1) with ⟨i2, hi2, hs12⟩
    rcases List.any_eq_true.mp (vm23 i2 hi2) with ⟨i3, hi3, hs23⟩
    rw [List.any_eq_true]
    refine ⟨i3, hi3, ?_⟩
    simp only [vmItemSub, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hs12 hs23 ⊢
    rcases hs12 with ⟨⟨⟨⟨c1, s1_le⟩, ct1⟩, cy1⟩, sr1⟩
    rcases hs23 with ⟨⟨⟨⟨c2, s2_le⟩, ct2⟩, cy2⟩, sr2⟩
    exact ⟨⟨⟨⟨by omega, by omega⟩, by omega⟩, by omega⟩, span_tr sr1 sr2⟩

theorem runCfgPath_append_singleton {prog : AsmProg} {cfg : AsmLaunchCfg}
    {path : List Nat} {b : Nat} {st mid endSt : AsmState} {blk : AsmBlock}
    (hp : runCfgPath prog cfg st path = some mid)
    (hblk : prog.blocks[b]? = some blk)
    (hb : runInsts cfg mid blk.insts = some endSt) :
    runCfgPath prog cfg st (path ++ [b]) = some endSt := by
  induction path generalizing st with
  | nil =>
    simp only [runCfgPath] at hp
    injection hp with hst; subst hst
    simp [runCfgPath, hblk, hb]
  | cons hd tl ih =>
    simp only [runCfgPath, List.cons_append] at hp ⊢
    cases hhd : prog.blocks[hd]? with
    | none => rw [hhd] at hp; contradiction
    | some bhd =>
      rw [hhd] at hp
      dsimp only at hp ⊢
      cases hrun : runInsts cfg st bhd.insts with
      | none => rw [hrun] at hp; contradiction
      | some st1 =>
        rw [hrun] at hp
        dsimp only at hp ⊢
        exact ih hp

theorem witness_block_step {prog : AsmProg} {cfg : AsmLaunchCfg} {witness : List AsmState}
    (hall : (List.range prog.blocks.length).all (fun bi =>
      match prog.blocks[bi]?, witness[bi]? with
      | some blk, some wb =>
        match runInsts cfg wb blk.insts with
        | none => false
        | some exitSt =>
          blk.succs.all (fun s =>
            match prog.blocks[s]?, witness[s]? with
            | some _, some ws => subsumes exitSt ws
            | _, _ => false)
      | _, _ => false) = true)
    {b : Nat} {blk : AsmBlock} (hblk : prog.blocks[b]? = some blk) :
    ∃ wb exitSt, witness[b]? = some wb ∧ runInsts cfg wb blk.insts = some exitSt ∧
      ∀ s ∈ blk.succs, ∃ blkS ws, prog.blocks[s]? = some blkS ∧ witness[s]? = some ws ∧ subsumes exitSt ws = true := by
  have hlt : b < prog.blocks.length := by
    rcases List.getElem?_eq_some_iff.mp hblk with ⟨h, _⟩
    exact h
  have hmem : b ∈ List.range prog.blocks.length := List.mem_range.mpr hlt
  simp only [List.all_eq_true] at hall
  have hb := hall b hmem
  rw [hblk] at hb
  cases hw : witness[b]? with
  | none => rw [hw] at hb; contradiction
  | some wb =>
    rw [hw] at hb
    dsimp only at hb
    cases hr : runInsts cfg wb blk.insts with
    | none => rw [hr] at hb; contradiction
    | some exitSt =>
      rw [hr] at hb
      dsimp only at hb
      simp only [List.all_eq_true] at hb
      refine ⟨wb, exitSt, rfl, hr, ?_⟩
      intro s hs
      have hss := hb s hs
      cases hbs : prog.blocks[s]? with
      | none => rw [hbs] at hss; contradiction
      | some blkS =>
        rw [hbs] at hss
        cases hws : witness[s]? with
        | none => rw [hws] at hss; contradiction
        | some ws =>
          rw [hws] at hss
          dsimp only at hss
          exact ⟨blkS, ws, rfl, rfl, hss⟩

/-- Inductive invariant along any `ValidCfgPath`: `runCfgPath` produces a well-formed concrete
exit state `stOut` whose block transitions stay subsumed by `witness`. -/
theorem checkAsmWitness_path_inv {prog : AsmProg} {cfg : AsmLaunchCfg} {witness : List AsmState}
    (hw : checkAsmWitness prog cfg witness = true)
    {path : List Nat} (hv : ValidCfgPath prog path) :
    ∃ pre b blk wb stEntry stExit aExit,
      path = pre ++ [b] ∧
      prog.blocks[b]? = some blk ∧
      witness[b]? = some wb ∧
      runCfgPath prog cfg AsmState.init pre = some stEntry ∧
      stateWf stEntry = true ∧
      subsumes stEntry wb = true ∧
      runInsts cfg wb blk.insts = some aExit ∧
      runInsts cfg stEntry blk.insts = some stExit ∧
      stateWf stExit = true ∧
      subsumes stExit aExit = true := by
  induction hv with
  | start hne =>
    have hb0 : ∃ blk0, prog.blocks[0]? = some blk0 := by
      cases hb : prog.blocks with
      | nil => exact absurd hb hne
      | cons hd _ => exact ⟨hd, rfl⟩
    rcases hb0 with ⟨blk0, hblk0⟩
    unfold checkAsmWitness at hw
    simp only [Bool.and_eq_true] at hw
    replace hw := hw.2
    cases hw0 : witness[0]? with
    | none => rw [hw0] at hw; contradiction
    | some w0 =>
      rw [hw0] at hw
      simp only [Bool.and_eq_true] at hw
      rcases witness_block_step hw.2 hblk0 with ⟨wb0, aExit, hwb0, hrun0, _⟩
      rw [hw0] at hwb0; injection hwb0 with heq; subst heq
      have hwf0 : stateWf AsmState.init = true := rfl
      rcases runInsts_mono hwf0 hw.1 hrun0 with ⟨stExit, hcrun0, hwfExit, hsubExit⟩
      exact ⟨[], 0, blk0, w0, AsmState.init, stExit, aExit, rfl, hblk0, hw0, rfl, hwf0, hw.1, hrun0, hcrun0, hwfExit, hsubExit⟩
  | step hp hblk hsucc ih =>
    rename_i pre0 b next blkB
    rcases ih with ⟨pre', b', blkB', wb, stEntry, stExit, aExit, heq_path, hblk', hwb, hpre_run, hwfEntry, hsubEntry, hrunA, hrunC, hwfExit, hsubExit⟩
    have hlast : b = b' ∧ pre0 = pre' := by
      have h1 := List.append_inj_right' heq_path rfl
      have h2 := List.append_inj_left' heq_path rfl
      simp only [List.cons.injEq, and_true] at h1
      exact ⟨h1, h2⟩
    rcases hlast with ⟨rfl, rfl⟩
    rw [hblk] at hblk'; injection hblk' with hblkeq; subst hblkeq
    have hw_copy := hw
    unfold checkAsmWitness at hw_copy
    simp only [Bool.and_eq_true] at hw_copy
    replace hw_copy := hw_copy.2
    cases hw0 : witness[0]? with
    | none => rw [hw0] at hw_copy; contradiction
    | some w0 =>
      rw [hw0] at hw_copy
      simp only [Bool.and_eq_true] at hw_copy
      rcases witness_block_step hw_copy.2 hblk with ⟨wb2, aExit2, hwb2, hrun2, hsuccs⟩
      rw [hwb] at hwb2; injection hwb2 with hwbeq; subst hwbeq
      rw [hrunA] at hrun2; injection hrun2 with haeq; subst haeq
      rcases hsuccs next hsucc with ⟨blkN, wNext, hblkN, hwNext, hsubNextW⟩
      rcases witness_block_step hw_copy.2 hblkN with ⟨wNext2, aExitN, hwNext2, hrunAN, _⟩
      rw [hwNext] at hwNext2; injection hwNext2 with hwn; subst hwn
      have hsubStExitW : subsumes stExit wNext = true := subsumes_trans hsubExit hsubNextW
      rcases runInsts_mono hwfExit hsubStExitW hrunAN with ⟨stExitN, hrunCN, hwfExitN, hsubExitN⟩
      have hpreNext : runCfgPath prog cfg AsmState.init (pre0 ++ [b]) = some stExit :=
        runCfgPath_append_singleton hpre_run hblk hrunC
      have hpathEq : pre0 ++ [b, next] = (pre0 ++ [b]) ++ [next] := by simp [List.append_assoc]
      exact ⟨pre0 ++ [b], next, blkN, wNext, stExit, stExitN, aExitN,
        hpathEq, hblkN, hwNext, hpreNext, hwfExit, hsubStExitW, hrunAN, hrunCN, hwfExitN, hsubExitN⟩

/-- **Soundness of `checkAsmWitness`**: if `checkAsmWitness prog cfg witness = true`, then `prog`
is non-empty and EVERY reachable CFG path of ANY loop trip count executes safely (`AsmPathSafe prog cfg`). -/
theorem checkAsmWitness_sound {prog : AsmProg} {cfg : AsmLaunchCfg} {witness : List AsmState}
    (hw : checkAsmWitness prog cfg witness = true) :
    AsmPathSafe prog cfg := by
  refine ⟨?_, ?_⟩
  · intro hemp
    have hw_copy := hw
    unfold checkAsmWitness at hw_copy
    rw [hemp] at hw_copy
    contradiction
  · intro path hv
    rcases checkAsmWitness_path_inv hw hv with ⟨pre, b, blk, _, stEntry, stExit, _, rfl, hblk, _, hpre, _, _, _, hrunC, _, _⟩
    have htot := runCfgPath_append_singleton hpre hblk hrunC
    rw [htot]
    rfl

end AMDGPU
