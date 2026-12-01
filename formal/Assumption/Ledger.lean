-- SPDX-License-Identifier: Apache-2.0
/-!
# Explicit kernel assumptions and trust-ledger constructors

Every escape hatch in `docs/trust-inventory.md` and `gpu_verify_1250::trusted_items` is represented
as an explicit `Assumption` value that must appear in a kernel theorem's assumption list whenever
the kernel relies on it.
-/

namespace AMDGPU

/-! ## ASM-LEDGER — explicit trust-ledger constructors
Statement: Every unproven, timing/hazard, G5, untracked, or host-supplied assumption of a Rust
  kernel (`docs/trust-inventory.md`, `gpu_verify::Ledger`, `gpu_verify_1250::trusted_items`) is
  disclosed as a typed `Assumption` entry in its Lean theorem signature and cross-checked against
  `LedgerSummary`.

Defs: Assumption, LedgerSummary, Assumption.summary

Source:
- docs/trust-inventory.md §1–§5
- crates/amdgpu-codegen/src/gpu_verify.rs (Report::ledger)
- crates/amdgpu-codegen/src/gpu_verify_1250.rs (trusted_items)

Direction: equal
-/

/-- Explicit assumption kinds matching `gpu_verify::Ledger`, `gpu_verify_1250::trusted_items`, and
`Report::unchecked`. -/
inductive Assumption where
  /-- Host allocation / scalar / grid / non-aliasing contract (`arg_tensor`, `ka_is`, `ka_range`, `ka_one_of`, `ka_pow2`, `grid_is`, `sym_range`, `disjoint_out`). -/
  | hostContract (desc : String)
  /-- `b.assume_trusted(var_or_val, lo, hi, reason)` not discharged by static / `omega` proofs. -/
  | assumeTrusted (reason : String)
  /-- `b.tile_trust_periodic(reason)` when slot/version periodicity is asserted outside the affine cone. -/
  | tileTrustPeriodic (reason : String)
  /-- `b.buf_trust(region, reason)` when global region protocol is trusted outside the intra-WG model. -/
  | regionTrust (region : String) (reason : String)
  /-- `b.wg_bijection` / `b.wg_union` / `b.wg_winner` structural cross-workgroup facts. -/
  | wgStructural (kind : String) (reason : String)
  /-- `GV-ASM`: opaque `safe-asm` block whose internal memory accesses are not modelled at IR level. -/
  | asmOpaque (site : Nat)
  /-- `GV-TRUST-TIMING`: explicit timing / cycle-distance trust item. -/
  | timingTrust (reason : String)
  /-- `GV-TRUST-HAZARD`: explicit software hazard relaxation trust item. -/
  | hazardTrust (reason : String)
  /-- `g5:signals_per_wg:<id>`: explicit barrier signal count per workgroup. -/
  | barrierSignalCount (barId : Int) (perWg : Nat)
  /-- `g5:tdm_host_descriptor`: host-constructed tensor descriptor words. -/
  | tdmHostDescriptor
  /-- Other `gpu_verify_1250::trusted_items` launch disclosures (`g5:loop_ifs_explored`, `g5:wait_trips_match:-3`, `g5:exact_replay_trust`, `g5:exact_unstructured_cfg`, store-pad). -/
  | g5LaunchFact (desc : String)
  /-- Untracked access count (`lds-untracked`, `global-write-untracked`, `global-rw-untracked`) that is bounds-checked only. -/
  | untrackedAccess (kind : String) (count : Nat)
  deriving DecidableEq, Repr

/-- Counted summary matching `gpu_verify::Ledger` + `gpu_verify_1250::trusted_items` + `unchecked`
for independent cross-verification between Rust and Lean. -/
structure LedgerSummary where
  hostContracts : Nat := 0
  assumeTrusted : Nat := 0
  tileTrust : Nat := 0
  regionTrust : Nat := 0
  wgStructural : Nat := 0
  asmOpaque : Nat := 0
  timingTrust : Nat := 0
  hazardTrust : Nat := 0
  g5Trusted : Nat := 0
  untrackedBytesOnly : Nat := 0
  deriving DecidableEq, Repr

/-- Summarize an assumption list into its counted ledger categories. -/
def Assumption.summary (as : List Assumption) : LedgerSummary :=
  as.foldl (fun acc a =>
    match a with
    | .hostContract _ => { acc with hostContracts := acc.hostContracts + 1 }
    | .assumeTrusted _ => { acc with assumeTrusted := acc.assumeTrusted + 1 }
    | .tileTrustPeriodic _ => { acc with tileTrust := acc.tileTrust + 1 }
    | .regionTrust _ _ => { acc with regionTrust := acc.regionTrust + 1 }
    | .wgStructural _ _ => { acc with wgStructural := acc.wgStructural + 1 }
    | .asmOpaque _ => { acc with asmOpaque := acc.asmOpaque + 1 }
    | .timingTrust _ => { acc with timingTrust := acc.timingTrust + 1 }
    | .hazardTrust _ => { acc with hazardTrust := acc.hazardTrust + 1 }
    | .barrierSignalCount _ _ => { acc with g5Trusted := acc.g5Trusted + 1 }
    | .tdmHostDescriptor => { acc with g5Trusted := acc.g5Trusted + 1 }
    | .g5LaunchFact _ => { acc with g5Trusted := acc.g5Trusted + 1 }
    | .untrackedAccess _ n => { acc with untrackedBytesOnly := acc.untrackedBytesOnly + n }
  ) {}

end AMDGPU
