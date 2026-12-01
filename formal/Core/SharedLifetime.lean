-- SPDX-License-Identifier: Apache-2.0
import Core.Data

/-!
# Shared-memory and global-region 4-axis lifetime protocol (`gpu_protocol` v4)

Formalizes the four orthogonal synchronization axes of `docs/gpu-semantic-protocol.md`
(Arrival, Completion, Visibility, Generation) and obligations O1–O3 (including producer–producer
write-write races and carried-stage survival `GV-TILE-CARRY`), `tile_over` alias reuse, and
persistent cross-tile `tail_stores` lifetime safety.
-/

namespace AMDGPU

/-! ## PROTO-REGION — declared tiles, rings, private slices, and alias overlays
Statement: Each protocol-tracked region declares its storage geometry (`base`, `slotSize`, `slots`),
  ownership mode (`private_`, `owned`, `global_`), and any `tile_over` reuse overlays; signed
  generation versions (`ver : Int`) are represented directly without shifting or clamping.

Defs: TileDecl, ProtoEv, TailStoreItem, ProtoSpec

Source:
- docs/gpu-semantic-protocol.md §1–§6
- crates/amdgpu-codegen/src/gpu_protocol.rs

Direction: equal
-/

/-- Declared shared/global protocol region (`lds_tile`, `lds_ring`, `lds_private`, `buf_region`). -/
structure TileDecl where
  name : String
  private_ : Bool := false
  owned : Bool := false
  global_ : Bool := false
  base : Nat := 0
  slotSize : Nat := 0
  slots : Nat := 1
  deriving DecidableEq, Repr

/-- One simulated producer or consumer protocol event along a role path. -/
structure ProtoEv where
  id : Nat
  role : Nat
  produce : Bool
  tile : Nat
  slot : Nat
  /-- Exact signed generation version (`i64` in Rust, never clamped). -/
  ver : Int
  /-- Barrier phase at which the event starts. -/
  ord : Nat
  stmt : Nat
  /-- Program-order item index at which the event opens. -/
  start : Nat
  /-- Program-order item index at which the event completes (`wait_vm`/`wait_lds`/`wait_tensor`), if any. -/
  done : Option Nat
  /-- Barrier phase at which a producer becomes visible to all waves (`done` followed by barrier), if any. -/
  publish : Option Nat
  /-- Barrier phase at which the event's completion wait executed (`done` phase, or `∞` = `Nat` bound if uncompleted). -/
  doneOrd : Nat
  /-- Global region producer: `fence_release` executed between completion and publishing barrier. -/
  released : Bool := false
  /-- Global region consumer: `fence_acquire` (or `sc1` coherent load) executed after publish phase. -/
  acquiredAfterPub : Bool := true
  /-- Event uses `tensor_load_to_lds` / `tensor_store_from_lds`. -/
  tensor : Bool := false
  /-- Proven `lds_owned` thread-disjoint access. -/
  owner : Bool := false
  /-- True when the event only executes on the prologue of the very first persistent tile. -/
  firstOnly : Bool := false
  /-- True when the event is a carried stage issued for the next persistent tile (`GV-TILE-CARRY`). -/
  carried : Bool := false
  /-- True when the event belongs to the second simulated persistent tile (`iter2`). -/
  iter2 : Bool := false
  /-- Conservative byte interval `[lo, hi)` touched by the event. -/
  lo : Nat := 0
  hi : Nat := 0
  /-- Private tile indices for which this shared write is proven to stay inside the writer's own wave slice. -/
  ownReuses : List Nat := []
  deriving DecidableEq, Repr

/-- Compact positional constructor for `ProtoEv` using primitive `Nat`/`Bool` arguments (avoiding
`OfNat Int` typeclass synthesis on large tables while preserving exact signed `ver : Int`). -/
def pev (id role : Nat) (produce : Bool) (tile slot : Nat) (verNeg : Bool) (verMag : Nat)
    (ord stmt start : Nat) (done : Option Nat) (publish : Option Nat) (doneOrd : Nat)
    (released acquiredAfterPub tensor owner firstOnly carried iter2 : Bool)
    (lo hi : Nat) (ownReuses : List Nat) : ProtoEv :=
  { id, role, produce, tile, slot,
    ver := if verNeg then -Int.ofNat verMag else Int.ofNat verMag,
    ord, stmt, start, done, publish, doneOrd,
    released, acquiredAfterPub, tensor, owner, firstOnly, carried, iter2, lo, hi, ownReuses }

/-- Persistent `g5:persistent_tile_overlap_stores` obligation for an in-flight epilogue tensor store. -/
structure TailStoreItem where
  storeEvId : Nat
  publishPhase : Option Nat
  deriving DecidableEq, Repr

/-- Exported protocol specification of one compatible role-path tuple. -/
structure ProtoSpec where
  tiles : List TileDecl
  /-- Declared `tile_over` / overlay storage reuses `(tileA, tileB)`. -/
  reuses : List (Nat × Nat) := []
  events : List ProtoEv
  tailStores : List TailStoreItem := []
  /-- True when role paths have matching workgroup barrier counts (`GV-BAR` / `ARRIVAL-MISMATCH`). -/
  arrivalBalanced : Bool := true
  deriving DecidableEq, Repr

namespace ProtoSpec

/-- Structural tile lookup by index (avoids `GetElem?` / `Fin` proof construction in kernel WHNF). -/
def lookupTile : List TileDecl → Nat → TileDecl
  | [], _ => { name := "" }
  | t :: _, 0 => t
  | _ :: ts, n + 1 => lookupTile ts n

/-- Lookup tile declaration by index (defaults to an empty shared tile if out of bounds). -/
def tileOf (spec : ProtoSpec) (idx : Nat) : TileDecl :=
  lookupTile spec.tiles idx

/-- True when two byte intervals `[lo1, hi1)` and `[lo2, hi2)` overlap. -/
def bytesOverlap (lo1 hi1 lo2 hi2 : Nat) : Bool :=
  Nat.ble (lo1 + 1) hi2 && Nat.ble (lo2 + 1) hi1

/-- True when producer `p` is published and visible to consumer `c` at phase `c.ord`. -/
def isVisibleAt (spec : ProtoSpec) (p : ProtoEv) (ord : Nat) : Bool :=
  let gl := (spec.tileOf p.tile).global_
  p.produce &&
    match p.publish with
    | some pub => decide (pub ≤ ord) && (!gl || p.released)
    | none => false

/-- True when `(ta, tb)` is a declared `tile_over` storage reuse pair. -/
def isReusePair (spec : ProtoSpec) (ta tb : Nat) : Bool :=
  spec.reuses.any (fun (x, y) => (x == ta && y == tb) || (x == tb && y == ta))

/-- True when shared write `w` is proven to stay inside its own wave's slice of private tile `privTile`. -/
def isOwnSliceReuse (spec : ProtoSpec) (w : ProtoEv) (privTile : Nat) : Bool :=
  w.produce && !(spec.tileOf w.tile).private_ && (spec.tileOf privTile).private_ &&
    w.ownReuses.contains privTile

/-- Byte range of `ev` in the `tile_over` storage-reuse check (`gpu_protocol.rs` `range`): full
region extent for `private_` regions, slot extent for shared rings/tiles. -/
def reuseRange (spec : ProtoSpec) (ev : ProtoEv) : Nat × Nat :=
  let t := spec.tileOf ev.tile
  if t.private_ then
    (t.base, t.base + t.slotSize * t.slots)
  else
    (t.base + t.slotSize * ev.slot, t.base + t.slotSize * (ev.slot + 1))

/-- True when two private tiles have identical per-wave slicing (`base` and `slotSize`), so waves
only ever touch their own disjoint slices. -/
def samePrivateSlicing (spec : ProtoSpec) (ta tb : Nat) : Bool :=
  let a := spec.tileOf ta
  let b := spec.tileOf tb
  a.private_ && b.private_ && decide (a.base = b.base) && decide (a.slotSize = b.slotSize)

end ProtoSpec

/-! ## PROTO-OBLIGATIONS — O1, O2, O3, carried-stage survival, and storage-reuse lifetime safety
Statement: A protocol trace tuple is lifetime-safe (`ProtoSafe`) when arrival counts match, every
  published write completed in a barrier phase strictly preceding `pub` (`ord ≤ doneOrd < pub`, O1),
  every consumer observes its exact expected version after publication and visibility fences (O2), no
  conflicting write window overlaps any consumer read window or other role's write window (O3),
  carried persistent stages survive untampered to the next tile (`GV-TILE-CARRY`), and `tile_over`
  alias regions and persistent `tail_stores` are race-free.

Defs: O1_CompleteBeforePublish, O2_ConsumerValid, O3_ConsumerRaceFree, O3_WriteWriteSafe,
  CarrySafe, ReusePairSafe, TailStoreSafe, ProtoSafe

Source:
- docs/gpu-semantic-protocol.md §3–§6 (O1–O4, GV-PROTO-*)
- docs/trust-inventory.md §2 (GV-TILE-ALIAS-RACE)
- crates/amdgpu-codegen/src/gpu_protocol.rs (GV-TILE-RACE, GV-TILE-CARRY)

Direction: equal
-/

/-- O1: Every event with `publish = some pub` is a completed producer whose completion phase
`doneOrd` satisfies `p.ord ≤ p.doneOrd ∧ p.doneOrd < pub` (and `released = true` for global regions). -/
def O1_CompleteBeforePublish (spec : ProtoSpec) : Prop :=
  ∀ p ∈ spec.events, ∀ pub, p.publish = some pub →
    p.produce = true ∧ p.done.isSome = true ∧ p.ord ≤ p.doneOrd ∧ p.doneOrd < pub ∧
    ((spec.tileOf p.tile).global_ = true → p.released = true)

/-- O2 for one consumer `c`: private own-wave latest completed version matches `c.ver`, or
shared/global published producers exist, the latest visible producer has `ver = c.ver`, all same-version
producers up to `c.ord` are visible, and global acquire holds. -/
def O2_ConsumerValid (spec : ProtoSpec) (c : ProtoEv) : Prop :=
  let td := spec.tileOf c.tile
  if td.private_ then
    let ownCompleted := spec.events.filter (fun p =>
      p.produce && p.tile == c.tile && p.role == c.role &&
      match p.done with | some d => decide (d < c.start) | none => false)
    ∃ pLast ∈ ownCompleted, pLast.ver = c.ver ∧
      ∀ p ∈ ownCompleted, p.start ≤ pLast.start
  else if c.owner && spec.events.any (fun p =>
      p.produce && p.owner && p.role == c.role && p.tile == c.tile &&
      p.slot == c.slot && p.ver == c.ver && decide (p.start < c.start)) then
    True
  else
    let slotProds := spec.events.filter (fun p => p.produce && p.tile == c.tile && p.slot == c.slot)
    let visProds := slotProds.filter (fun p => spec.isVisibleAt p c.ord)
    (∃ pVis ∈ visProds, pVis.ver = c.ver ∧
      ∀ p ∈ visProds, p.ord < pVis.ord ∨ (p.ord = pVis.ord ∧ p.start ≤ pVis.start)) ∧
    (∀ p ∈ slotProds, p.ver = c.ver → p.ord ≤ c.ord → !(c.owner && p.owner) →
      spec.isVisibleAt p c.ord = true) ∧
    (td.global_ = true → c.acquiredAfterPub = true)

/-- O3 for one consumer `c`: no overlapping write of another version (shared/owner) and no premature
overwrite of an in-flight private tensor-store source buffer. -/
def O3_ConsumerRaceFree (spec : ProtoSpec) (c : ProtoEv) : Prop :=
  let td := spec.tileOf c.tile
  if td.private_ then
    c.tensor = true →
      ∀ p ∈ spec.events, p.produce = true → p.tile = c.tile → p.role = c.role →
        c.start < p.start → ProtoSpec.bytesOverlap c.lo c.hi p.lo p.hi = true →
        ∃ d, c.done = some d ∧ d < p.start
  else
    ∀ q ∈ spec.events, q.produce = true → q.tile = c.tile → q.slot = c.slot →
      q.ver ≠ c.ver → !(c.owner && q.owner) →
      (c.doneOrd < q.ord ∨ ∃ pub, q.publish = some pub ∧ pub ≤ c.ord)

/-- O3 producer–producer write-write race freedom (`GV-TILE-RACE`): distinct roles writing
different versions to the same shared `(tile, slot)` (unless both `owner`) must have non-overlapping
`[ord, publish)` windows. -/
def O3_WriteWriteSafe (spec : ProtoSpec) (a b : ProtoEv) : Prop :=
  a.produce = true →
  b.produce = true →
  a.role ≠ b.role →
  a.tile = b.tile →
  a.slot = b.slot →
  a.ver ≠ b.ver →
  !(spec.tileOf a.tile).private_ →
  !(a.owner && b.owner) →
  (∃ pa, a.publish = some pa ∧ pa ≤ b.ord) ∨ (∃ pb, b.publish = some pb ∧ pb ≤ a.ord)

/-- `GV-TILE-CARRY`: a carried stage `c` (`c.carried = true`) must survive to the next persistent
tile without any non-carried, non-`iter2` event `x` touching the same slot or an overlapping
`tile_over` reuse range after `c` issues. -/
def CarrySafe (spec : ProtoSpec) (c x : ProtoEv) : Prop :=
  c.carried = true →
  x.id ≠ c.id →
  !(spec.tileOf x.tile).global_ →
  x.carried = false →
  x.iter2 = false →
  ((x.tile = c.tile ∧ x.slot = c.slot) ∨
   (x.tile ≠ c.tile ∧ spec.isReusePair x.tile c.tile = true ∧
    ProtoSpec.bytesOverlap (spec.reuseRange x).1 (spec.reuseRange x).2
      (spec.reuseRange c).1 (spec.reuseRange c).2 = true)) →
  if x.role = c.role then x.start ≤ c.start else x.ord < c.ord

/-- `GV-TILE-ALIAS-RACE`: two events on `tile_over`-aliased regions with overlapping bytes do not
overlap in barrier phases unless they share identical private per-wave slicing or one is an
`own_reuse`-proven private-slice write. -/
def ReusePairSafe (spec : ProtoSpec) (a b : ProtoEv) : Prop :=
  a.tile ≠ b.tile →
  !(spec.tileOf a.tile).global_ →
  !(spec.tileOf b.tile).global_ →
  spec.isReusePair a.tile b.tile = true →
  !spec.samePrivateSlicing a.tile b.tile →
  (a.produce = true ∨ b.produce = true) →
  ProtoSpec.bytesOverlap (spec.reuseRange a).1 (spec.reuseRange a).2
    (spec.reuseRange b).1 (spec.reuseRange b).2 = true →
  !(spec.isOwnSliceReuse a b.tile || spec.isOwnSliceReuse b a.tile) →
  let aEnd := if a.produce then a.publish else some (a.doneOrd + 1)
  let bEnd := if b.produce then b.publish else some (b.doneOrd + 1)
  (∃ ae, aEnd = some ae ∧ ae ≤ b.ord) ∨ (∃ be, bEnd = some be ∧ be ≤ a.ord)

/-- Persistent cross-tile `tail_stores` safety: every tail store retires at some `pub` phase before
any other role's overlapping non-`firstOnly`, non-own-slice write in the next tile. -/
def TailStoreSafe (spec : ProtoSpec) (ts : TailStoreItem) : Prop :=
  ∃ s ∈ spec.events, s.id = ts.storeEvId ∧
    ∃ pub, ts.publishPhase = some pub ∧
      ∀ p ∈ spec.events, p.produce = true → !(spec.tileOf p.tile).global_ →
        p.firstOnly = false → p.role ≠ s.role →
        ProtoSpec.bytesOverlap s.lo s.hi p.lo p.hi = true →
        spec.isOwnSliceReuse p s.tile = false →
        pub ≤ p.ord

/-- Concatenate chunks of `ProtoEv`s so no list literal exceeds 32 elements in Lean's elaborator. -/
def joinEvs : List (List ProtoEv) → List ProtoEv
  | [] => []
  | c :: cs => c ++ joinEvs cs

/-- Concatenate chunks of `ProtoSpec`s without elaborator-quadratic deep list literals. -/
def joinSpecs : List (List ProtoSpec) → List ProtoSpec
  | [] => []
  | c :: cs => c ++ joinSpecs cs

/-- Complete 4-axis shared/global region lifetime safety of `spec`. -/
def ProtoSafe (spec : ProtoSpec) : Prop :=
  spec.arrivalBalanced = true ∧
  O1_CompleteBeforePublish spec ∧
  (∀ c ∈ spec.events, c.produce = false → O2_ConsumerValid spec c) ∧
  (∀ c ∈ spec.events, c.produce = false → O3_ConsumerRaceFree spec c) ∧
  (∀ a ∈ spec.events, ∀ b ∈ spec.events, a.id < b.id → O3_WriteWriteSafe spec a b) ∧
  (∀ c ∈ spec.events, ∀ x ∈ spec.events, CarrySafe spec c x) ∧
  (∀ a ∈ spec.events, ∀ b ∈ spec.events, a.id < b.id → ReusePairSafe spec a b) ∧
  (∀ ts ∈ spec.tailStores, TailStoreSafe spec ts)

end AMDGPU
