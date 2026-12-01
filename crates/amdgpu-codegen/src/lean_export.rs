//! Lean 4 (`v4.35.0`) formal verification exporter and runner (`formal/`, `docs/lean-verification.md`).
//!
//! Bridges `AMDGPU_RustDSL`'s verification layers to machine-checked Lean 4 theorems:
//! 1. **Trust Ledger (`Assumption.Ledger`)**: exports the full `gpu_verify::analyse` +
//!    `gpu_verify_1250::trusted_items` + `unchecked` disclosures into `assumptions` and independently
//!    cross-checks `Assumption.summary assumptions = expectedLedger` against `Report::ledger()`.
//! 2. **Spatial & Host-Contract Arithmetic (`ext_arith` / `omega`)**: proves workgroup wave-alignment,
//!    LDS segment bounds, tile `[base, base + slots * slot_size)` bounds, non-aliased tile pairwise
//!    disjointness, finite contract range well-formedness, and non-negativity of ALL declared tensor
//!    extents (`alloc` and `logical`) without dropping nonlinear expressions.
//! 3. **4-Axis Shared/Global Region Lifetime (`Core.SharedLifetime`)**: exports all simulated role
//!    trace scenarios across the full `verify_tiles` horizon (`1..=nmax`) with exact signed versions
//!    (`ver : Int`) and discharges `O1` (`ord ≤ doneOrd < pub`), `O2`, `O3` (consumer & write-write),
//!    `CarrySafe` (`GV-TILE-CARRY`), `ReusePairSafe`, and `TailStoreSafe` via `checkProtoBool_sound`.
//! 4. **Post-RA `gfx1250` Assembly & Mode-2 Lifetime (`Core.AsmLifetime`)**: exports the emitted `.s`
//!    CFG (fail-closed on empty text and indirect/unresolved branches) and coalesced fixpoint witness,
//!    discharging G5 hang-safety and Mode-2 register lifetimes via `checkAsmWitness_sound`.
//! 5. **Axiom & Same-File Spec/Proof Boundary Gate (`Tests.StatementCheck`)**: places specification
//!    data in `Kernels.<M>.Spec` and witnesses/proofs in `Kernels.<M>.Proof`, running
//!    `#check_theorem "Kernels.<M>.Spec"` to enforce zero `sorry`, the 3-axiom ceiling, and zero
//!    leakage of proof-namespace symbols into theorem statements.

use std::path::{Path, PathBuf};
use std::process::Command;

use amdgpu_dsl::{Ext, Function};

use crate::gpu_protocol::{export_proto_specs, LeanProtoEv, LeanProtoSpec, LeanTailStore, LeanTileDecl};
use crate::gpu_verify::{Report, Severity};
use crate::gpu_verify_1250::{
    export_asm_cfg_and_witness, LeanAsmBlock, LeanAsmExport, LeanAsmInst, LeanAsmState, LeanRoleRange,
    LeanVaItem, LeanVgprSpan, LeanVmItem,
};

#[derive(Clone, Debug)]
pub struct LeanKernelBundle {
    pub kernel_name: String,
    pub mod_name: String,
    pub target: String,
    pub lean_source: String,
    /// When `proto_scenarios > 16`, holds independent sub-module `.lean` sources covering shard 0
    /// (`ledger` + `spatial_and_contract_arith` + `asm` + `proto[0..16]`) and shards `1..k`
    /// (`proto[16*i .. 16*(i+1)]`) so multi-core `amdc lean-verify` verifies large scenario sets in parallel.
    pub verify_shards: Vec<String>,
    pub proto_scenarios: usize,
    pub asm_blocks: usize,
    pub asm_insts: usize,
    pub host_contracts: usize,
    pub trusted_assumes: usize,
    pub untracked_accesses: usize,
}

fn sanitize_ident(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 4);
    for c in s.chars() {
        if c.is_ascii_alphanumeric() || c == '_' {
            out.push(c);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() || out.chars().next().map_or(false, |c| c.is_ascii_digit()) {
        out.insert_str(0, "K_");
    }
    out
}

/// Injective identifier encoding for contract symbol names (`_` -> `__`, non-alphanumeric byte -> `_xHH_`)
/// so distinct DSL symbol names such as `"x-y"` and `"x_y"` never alias in Lean binders or terms.
fn encode_sym_ident(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for &b in s.as_bytes() {
        if (b as char).is_ascii_alphanumeric() {
            out.push(b as char);
        } else if b == b'_' {
            out.push_str("__");
        } else {
            out.push_str(&format!("_x{b:02x}_"));
        }
    }
    if out.is_empty() {
        out.push_str("_empty_");
    }
    out
}

fn lean_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => {}
            '\t' => out.push_str("\\t"),
            x => out.push(x),
        }
    }
    out.push('"');
    out
}

fn lean_int(v: i64) -> String {
    if v < 0 {
        format!("({v})")
    } else {
        v.to_string()
    }
}

fn lean_nat_i64(v: i64, field: &str) -> Result<u64, String> {
    u64::try_from(v).map_err(|_| format!("negative value {v} in `{field}` cannot be exported as `Nat`"))
}

fn lean_opt_nat(v: Option<usize>) -> String {
    match v {
        Some(x) => format!("(some {x})"),
        None => "none".to_string(),
    }
}

fn lean_opt_u32(v: Option<u32>) -> String {
    match v {
        Some(x) => format!("(some {x})"),
        None => "none".to_string(),
    }
}

fn lean_opt_u8(v: Option<u8>) -> String {
    match v {
        Some(x) => format!("(some {x})"),
        None => "none".to_string(),
    }
}

fn render_tile_decl(t: &LeanTileDecl) -> Result<String, String> {
    let base = lean_nat_i64(t.base, &format!("tile `{}`.base", t.name))?;
    let slot_size = lean_nat_i64(t.slot_size, &format!("tile `{}`.slot_size", t.name))?;
    Ok(format!(
        "{{ name := {}, private_ := {}, owned := {}, global_ := {}, base := {}, slotSize := {}, slots := {} }}",
        lean_str(&t.name),
        t.private_,
        t.owned,
        t.global_,
        base,
        slot_size,
        t.slots
    ))
}

fn render_proto_ev_mode(e: &LeanProtoEv, direct_ctor: bool) -> Result<String, String> {
    let slot = lean_nat_i64(e.slot, &format!("event {}.slot", e.id))?;
    let lo = lean_nat_i64(e.lo, &format!("event {}.lo", e.id))?;
    let hi = lean_nat_i64(e.hi, &format!("event {}.hi", e.id))?;
    if hi < lo {
        return Err(format!("event {}: inverted byte span [{}, {})", e.id, e.lo, e.hi));
    }
    let reuses = e.own_reuses.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(", ");
    let ver_neg = e.ver < 0;
    let ver_mag = e.ver.unsigned_abs();
    if direct_ctor {
        let ver_expr = if ver_neg {
            format!("(Int.negSucc {})", ver_mag - 1)
        } else {
            format!("(Int.ofNat {ver_mag})")
        };
        Ok(format!(
            "(ProtoEv.mk {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} [{}])",
            e.id,
            e.role,
            e.produce,
            e.tile,
            slot,
            ver_expr,
            e.ord,
            e.stmt,
            e.start,
            lean_opt_nat(e.done),
            lean_opt_u32(e.publish),
            e.done_ord,
            e.released,
            e.acquired_after_pub,
            e.tensor,
            e.owner,
            e.first_only,
            e.carried,
            e.iter2,
            lo,
            hi,
            reuses
        ))
    } else {
        Ok(format!(
            "(pev {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} [{}])",
            e.id,
            e.role,
            e.produce,
            e.tile,
            slot,
            ver_neg,
            ver_mag,
            e.ord,
            e.stmt,
            e.start,
            lean_opt_nat(e.done),
            lean_opt_u32(e.publish),
            e.done_ord,
            e.released,
            e.acquired_after_pub,
            e.tensor,
            e.owner,
            e.first_only,
            e.carried,
            e.iter2,
            lo,
            hi,
            reuses
        ))
    }
}

pub fn render_proto_spec(s: &LeanProtoSpec) -> Result<String, String> {
    let tiles = s
        .tiles
        .iter()
        .map(render_tile_decl)
        .collect::<Result<Vec<_>, _>>()?
        .join(",\n      ");
    let reuses = s.reuses.iter().map(|(a, b)| format!("({a}, {b})")).collect::<Vec<_>>().join(", ");
    let direct_ctor = s.events.len() > 24;
    let ev_items = s
        .events
        .iter()
        .map(|e| render_proto_ev_mode(e, direct_ctor))
        .collect::<Result<Vec<_>, _>>()?;
    let ev_expr = if ev_items.len() <= 32 {
        format!("[\n      {}\n    ]", ev_items.join(",\n      "))
    } else {
        let sublists: Vec<String> = ev_items
            .chunks(32)
            .map(|ch| format!("[\n        {}\n      ]", ch.join(",\n        ")))
            .collect();
        format!("(joinEvs [\n      {}\n    ])", sublists.join(",\n      "))
    };
    let tails = s.tail_stores.iter().map(render_tail_store).collect::<Vec<_>>().join(", ");
    Ok(format!(
        "{{ tiles := [\n      {}\n    ],\n    reuses := [{}],\n    events := {},\n    tailStores := [{}],\n    arrivalBalanced := {} }}",
        tiles, reuses, ev_expr, tails, s.arrival_balanced
    ))
}

fn render_tail_store(ts: &LeanTailStore) -> String {
    format!("{{ storeEvId := {}, publishPhase := {} }}", ts.store_ev_id, lean_opt_u32(ts.publish_phase))
}

fn render_u32_list(xs: &[u32]) -> String {
    let body = xs.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(", ");
    format!("[{body}]")
}

fn render_role_ranges(rs: &[LeanRoleRange]) -> String {
    let body = rs
        .iter()
        .map(|r| match r.slot {
            Some(0) => format!("(rr0 {} {})", r.lo, r.hi),
            Some(1) => format!("(rr1 {} {})", r.lo, r.hi),
            Some(2) => format!("(rr2 {} {})", r.lo, r.hi),
            Some(3) => format!("(rr3 {} {})", r.lo, r.hi),
            _ => format!("(rrN {} {})", r.lo, r.hi),
        })
        .collect::<Vec<_>>()
        .join(", ");
    format!("[{body}]")
}

fn render_spans(ss: &[LeanVgprSpan]) -> String {
    let body = ss
        .iter()
        .map(|s| format!("(vsp {} {})", s.lo, s.hi))
        .collect::<Vec<_>>()
        .join(", ");
    format!("[{body}]")
}

fn render_asm_inst(ins: &LeanAsmInst) -> String {
    match ins {
        LeanAsmInst::Nop => ".nop".to_string(),
        LeanAsmInst::SetSchedMode(mode) => format!(".setSchedMode {}", lean_opt_u8(*mode)),
        LeanAsmInst::SetSchedXdlNoStall => ".setSchedXdlNoStall".to_string(),
        LeanAsmInst::SetVgprMsb(msb) => format!(
            ".setVgprMsb {} {} {} {}",
            lean_opt_u8(msb[0]),
            lean_opt_u8(msb[1]),
            lean_opt_u8(msb[2]),
            lean_opt_u8(msb[3])
        ),
        LeanAsmInst::SetWaveMode => ".setWaveMode".to_string(),
        LeanAsmInst::GetRegReqIdle => ".getRegReqIdle".to_string(),
        LeanAsmInst::WaitIdle => ".waitIdle".to_string(),
        LeanAsmInst::SLoad { dsts, srcs } => format!(".sLoad {} {}", render_u32_list(dsts), render_u32_list(srcs)),
        LeanAsmInst::WaitKm(n) => format!(".waitKm {n}"),
        LeanAsmInst::WaitCtr { ctr, n } => format!(".waitCtr {ctr} {n}"),
        LeanAsmInst::WaitAlu { vd, vm } => format!(".waitAlu {vd} {vm}"),
        LeanAsmInst::TensorOp { is_store, sgprs_read } => {
            format!(".tensorOp {is_store} {}", render_u32_list(sgprs_read))
        }
        LeanAsmInst::AsyncLdsOp { rd_roles, sgprs_read } => {
            format!(".asyncLdsOp {} {}", render_role_ranges(rd_roles), render_u32_list(sgprs_read))
        }
        LeanAsmInst::BarrierSignal { bar_id, is_first } => {
            format!(".barrierSignal {} {is_first}", lean_int(*bar_id as i64))
        }
        LeanAsmInst::BarrierWait { bar_id, imm_ok } => {
            format!(".barrierWait {} {imm_ok}", lean_int(*bar_id as i64))
        }
        LeanAsmInst::Clause { len, mem_cat } => format!(".clause {len} {mem_cat}"),
        LeanAsmInst::Sleep { forever } => format!(".sleep {forever}"),
        LeanAsmInst::SccProducer { is_compare, rd_sgprs, wr_sgprs } => format!(
            ".sccProducer {is_compare} {} {}",
            render_u32_list(rd_sgprs),
            render_u32_list(wr_sgprs)
        ),
        LeanAsmInst::CbranchScc => ".cbranchScc".to_string(),
        LeanAsmInst::BranchOther { rd_sgprs } => format!(".branchOther {}", render_u32_list(rd_sgprs)),
        LeanAsmInst::ValuOp {
            val_class,
            val_w,
            is_cmpx,
            is_perm_lane,
            vopd_ok,
            dpp_ok,
            reuse_ok,
            rd_roles,
            wr_roles,
            rd_sgprs,
        } => format!(
            ".valuOp {val_class} {val_w} {is_cmpx} {is_perm_lane} {vopd_ok} {dpp_ok} {reuse_ok} {} {} {}",
            render_role_ranges(rd_roles),
            render_role_ranges(wr_roles),
            render_u32_list(rd_sgprs)
        ),
        LeanAsmInst::MemOp { mem_ctr, mem_class, clause_cat, rd_roles, wr_roles, rd_sgprs } => format!(
            ".memOp {mem_ctr} {mem_class} {clause_cat} {} {} {}",
            render_role_ranges(rd_roles),
            render_role_ranges(wr_roles),
            render_u32_list(rd_sgprs)
        ),
        LeanAsmInst::ForbiddenOp(reason) => format!(".forbiddenOp {}", lean_str(reason)),
        LeanAsmInst::Endpgm => ".endpgm".to_string(),
    }
}

pub fn render_asm_block(b: &LeanAsmBlock) -> String {
    let insts = b.insts.iter().map(render_asm_inst).collect::<Vec<_>>().join(",\n        ");
    let succs = b.succs.iter().map(|s| s.to_string()).collect::<Vec<_>>().join(", ");
    format!("{{ id := {}, insts := [\n        {insts}\n      ], succs := [{succs}] }}", b.id)
}

fn render_va_item(it: &LeanVaItem) -> String {
    format!(
        "{{ valClass := {}, same := {}, dst := {}, src := {} }}",
        it.val_class,
        it.same,
        render_spans(&it.dst),
        render_spans(&it.src)
    )
}

fn render_vm_item(it: &LeanVmItem) -> String {
    format!(
        "{{ memClass := {}, same := {}, ctr := {}, cy := {}, src := {} }}",
        it.mem_class,
        it.same,
        it.ctr,
        it.cy,
        render_spans(&it.src)
    )
}

fn render_asm_state(st: &LeanAsmState) -> String {
    let vas = st.va_items.iter().map(render_va_item).collect::<Vec<_>>().join(",\n        ");
    let vms = st.vm_items.iter().map(render_vm_item).collect::<Vec<_>>().join(",\n        ");
    format!(
        "{{ tdmOut := {}, asyncOut := {}, pendingSmem := {}, sccFromCmp := {}, justSetMode := {}, justCmpx := {}, justIdle := {}, clauseRem := {}, clauseCat := {}, mode := {}, msb0 := {}, msb1 := {}, msb2 := {}, msb3 := {}, vaItems := [{}], vmItems := [{}] }}",
        st.tdm_out,
        st.async_out,
        render_u32_list(&st.pending_smem),
        st.scc_from_cmp,
        st.just_set_mode,
        st.just_cmpx,
        st.just_idle,
        st.clause_rem,
        st.clause_cat,
        lean_opt_u8(st.mode),
        lean_opt_u8(st.msb[0]),
        lean_opt_u8(st.msb[1]),
        lean_opt_u8(st.msb[2]),
        lean_opt_u8(st.msb[3]),
        vas,
        vms
    )
}

struct CollectedLedger {
    items: Vec<String>,
    host_contracts: usize,
    assume_trusted: usize,
    tile_trust: usize,
    region_trust: usize,
    wg_structural: usize,
    asm_opaque: usize,
    timing_trust: usize,
    hazard_trust: usize,
    g5_trusted: usize,
    untracked_bytes_only: usize,
}

/// Collect individual `Assumption` items from `f.contract`, the FULL `gpu_verify::analyse` report,
/// and `gpu_verify_1250::trusted_items`, while independently deriving `LedgerSummary` counts from
/// `Report::ledger()` + `Report::unchecked` so `ledger_audited` verifies genuine cross-agreement.
fn collect_assumptions(f: &Function, rep: &Report, g5_items: &[String]) -> Result<CollectedLedger, String> {
    let mut items = Vec::new();
    let c = &f.contract;
    for ext in &c.extents {
        items.push(format!(".hostContract {}", lean_str(&format!("arg_tensor:{}", ext.arg))));
    }
    for (off, lo, hi) in &c.ka_ranges {
        items.push(format!(".hostContract {}", lean_str(&format!("ka_range:{off}:{lo}..{hi}"))));
    }
    for (ax, _) in &c.grid_defs {
        items.push(format!(".hostContract {}", lean_str(&format!("grid_is:{ax}"))));
    }
    for (off, _) in &c.ka_defs {
        items.push(format!(".hostContract {}", lean_str(&format!("ka_is:{off}"))));
    }
    for (off, _) in &c.ka_sets {
        items.push(format!(".hostContract {}", lean_str(&format!("ka_one_of:{off}"))));
    }
    for (off, _) in &c.ka_pow2 {
        items.push(format!(".hostContract {}", lean_str(&format!("ka_pow2:{off}"))));
    }
    for (sym, lo, hi) in &c.sym_ranges {
        items.push(format!(".hostContract {}", lean_str(&format!("sym_range:{sym}:{lo}..{hi}"))));
    }

    let mut wg_cnt = 0usize;
    for (idx, fd) in rep.findings.iter().enumerate() {
        if fd.code == "GV-ASM" {
            items.push(format!(".asmOpaque {idx}"));
            continue;
        }
        if fd.code == "GV-TRUST-TIMING" {
            items.push(format!(".timingTrust {}", lean_str(&fd.msg)));
            continue;
        }
        if fd.code == "GV-TRUST-HAZARD" {
            items.push(format!(".hazardTrust {}", lean_str(&fd.msg)));
            continue;
        }
        if fd.code != "GV-ASSUME" || !fd.msg.contains("TRUSTED") {
            continue;
        }
        if fd.msg.contains("tile_trust_periodic") {
            items.push(format!(".tileTrustPeriodic {}", lean_str(&fd.msg)));
        } else if fd.msg.contains("buf_trust") {
            items.push(format!(".regionTrust \"region\" {}", lean_str(&fd.msg)));
        } else if fd.msg.contains("wg_bijection") || fd.msg.contains("wg_union") || fd.msg.contains("wg_winner") {
            let kind = if fd.msg.contains("wg_bijection") {
                "wg_bijection"
            } else if fd.msg.contains("wg_union") {
                "wg_union"
            } else {
                "wg_winner"
            };
            items.push(format!(".wgStructural {} {}", lean_str(kind), lean_str(&fd.msg)));
            wg_cnt += 1;
        } else {
            items.push(format!(".assumeTrusted {}", lean_str(&fd.msg)));
        }
    }

    for msg in g5_items {
        if msg.contains("g5:tdm_host_descriptor") {
            items.push(".tdmHostDescriptor".to_string());
        } else {
            items.push(format!(".g5LaunchFact {}", lean_str(msg)));
        }
    }

    for (kind, &cnt) in &rep.unchecked {
        if cnt > 0 {
            items.push(format!(".untrackedAccess {} {cnt}", lean_str(kind)));
        }
    }

    // Derive expected ledger counts directly from `gpu_verify::Report::ledger()` + `unchecked` + `Contract`.
    let rust_ledger = rep.ledger();
    if rust_ledger.assume_trusted < wg_cnt {
        return Err(format!(
            "{}: internal ledger mismatch: assume_trusted={} < wg_structural={wg_cnt}",
            f.name, rust_ledger.assume_trusted
        ));
    }
    let host_contracts = c.extents.len()
        + c.ka_ranges.len()
        + c.grid_defs.len()
        + c.ka_defs.len()
        + c.ka_sets.len()
        + c.ka_pow2.len()
        + c.sym_ranges.len();
    let untracked_bytes_only: usize = rep.unchecked.values().sum();

    Ok(CollectedLedger {
        items,
        host_contracts,
        assume_trusted: rust_ledger.assume_trusted - wg_cnt,
        tile_trust: rust_ledger.tile_trust,
        region_trust: rust_ledger.region_trust,
        wg_structural: wg_cnt,
        asm_opaque: rust_ledger.asm_opaque,
        timing_trust: rust_ledger.timing_trust,
        hazard_trust: rust_ledger.hazard_trust,
        g5_trusted: g5_items.len(),
        untracked_bytes_only,
    })
}

/// Render a standalone Lean 4 verification file for an `AsmLifetime` export (`gfx1250` `.s`),
/// separating `Kernels.<M>.Spec` and `Kernels.<M>.Proof` namespaces for `#check_theorem`.
pub fn render_asm_only_lean(mod_name: &str, exp: &LeanAsmExport) -> String {
    let mname = sanitize_ident(mod_name);
    let blocks = exp.blocks.iter().map(render_asm_block).collect::<Vec<_>>().join(",\n    ");
    let witness = exp.witness.iter().map(render_asm_state).collect::<Vec<_>>().join(",\n    ");
    format!(
        "-- SPDX-License-Identifier: Apache-2.0\n\
         -- Auto-generated by `amdc lean-verify`.\n\
         import Core.AsmLifetime\n\
         import Lemmas.LifetimeSound\n\
         import Tactics.KernelRfl\n\
         import Tests.StatementCheck\n\n\
         set_option maxRecDepth 200000\n\
         set_option maxHeartbeats 2000000\n\n\
         namespace Kernels.{mname}.Spec\n\
         open AMDGPU\n\n\
         def launchCfg : AsmLaunchCfg := {{ clusterWgs := {}, namedBarriers := {} }}\n\n\
         def asmProg : AsmProg := {{\n  name := {},\n  blocks := [\n    {}\n  ]\n}}\n\n\
         end Kernels.{mname}.Spec\n\n\
         namespace Kernels.{mname}.Proof\n\
         open AMDGPU AMDGPU.StatementCheck Kernels.{mname}.Spec\n\n\
         def asmWitness : List AsmState := [\n    {}\n]\n\n\
         theorem asm_lifetime_safe : AsmPathSafe asmProg launchCfg :=\n  \
           checkAsmWitness_sound (witness := asmWitness) (by kernel_rfl)\n\n\
         #check_theorem \"Kernels.{mname}.Spec\" asm_lifetime_safe\n\n\
         end Kernels.{mname}.Proof\n",
        exp.cluster_wgs,
        exp.named_barriers,
        lean_str(&exp.name),
        blocks,
        witness
    )
}

/// Render a standalone Lean 4 verification file for `SharedLifetime` `ProtoSpec`s,
/// separating `Kernels.<M>.Spec` and `Kernels.<M>.Proof` namespaces for `#check_theorem`.
pub fn render_proto_only_lean(mod_name: &str, specs: &[LeanProtoSpec]) -> Result<String, String> {
    let mname = sanitize_ident(mod_name);
    let rendered = specs
        .iter()
        .map(render_proto_spec)
        .collect::<Result<Vec<_>, _>>()?;
    const PROTO_CHUNK: usize = 8;
    let chunks: Vec<Vec<String>> = if rendered.is_empty() {
        Vec::new()
    } else {
        rendered.chunks(PROTO_CHUNK).map(|c| c.to_vec()).collect()
    };
    let mut spec_defs = String::new();
    let mut prf_body = String::new();
    if chunks.is_empty() {
        spec_defs.push_str("def protoSpecs : List ProtoSpec := []\n");
        prf_body.push_str(
            "theorem shared_lifetime_safe : protoSpecs ≠ [] ∧ ∀ s ∈ protoSpecs, ProtoSafe s := by\n  \
               refine ⟨by intro h; nomatch h, ?_⟩\n  \
               have h : (protoSpecs.all checkProtoBool) = true := by kernel_rfl\n  \
               intro s hs\n  \
               exact checkProtoBool_sound ((List.all_eq_true.mp h) s hs)\n",
        );
    } else {
        let mut names = Vec::with_capacity(chunks.len());
        let mut ok_names = Vec::with_capacity(chunks.len());
        for (ci, ch) in chunks.iter().enumerate() {
            let cname = format!("protoChunk_{ci}");
            let ok_nm = format!("protoChunk_{ci}_ok");
            spec_defs.push_str(&format!("def {cname} : List ProtoSpec := [\n  {}\n]\n\n", ch.join(",\n  ")));
            prf_body.push_str(&format!("theorem {ok_nm} : ({cname}.all checkProtoBool) = true := by kernel_rfl\n"));
            names.push(cname);
            ok_names.push(ok_nm);
        }
        spec_defs.push_str(&format!(
            "def protoChunks : List (List ProtoSpec) := [{}]\n\ndef protoSpecs : List ProtoSpec := joinSpecs protoChunks\n",
            names.join(", ")
        ));
        prf_body.push_str(&format!(
            "\ntheorem shared_lifetime_safe : protoSpecs ≠ [] ∧ ∀ s ∈ protoSpecs, ProtoSafe s := by\n  \
             refine checkProtoChunks_parts (chunks := protoChunks) (by kernel_rfl) ?_\n  \
             simp only [protoChunks, List.all_cons, List.all_nil, Bool.and_true, {}]\n",
            ok_names.join(", ")
        ));
    }
    Ok(format!(
        "-- SPDX-License-Identifier: Apache-2.0\n\
         -- Auto-generated by `amdc lean-verify`.\n\
         import Core.SharedLifetime\n\
         import Lemmas.LifetimeSound\n\
         import Tactics.KernelRfl\n\
         import Tests.StatementCheck\n\n\
         set_option maxRecDepth 200000\n\
         set_option maxHeartbeats 4000000\n\n\
         namespace Kernels.{mname}.Spec\n\
         open AMDGPU\n\n\
         {spec_defs}\n\
         end Kernels.{mname}.Spec\n\n\
         namespace Kernels.{mname}.Proof\n\
         open AMDGPU AMDGPU.StatementCheck Kernels.{mname}.Spec\n\n\
         {prf_body}\n\
         #check_theorem \"Kernels.{mname}.Spec\" shared_lifetime_safe\n\n\
         end Kernels.{mname}.Proof\n"
    ))
}

fn collect_ext_vars(
    e: &Ext,
    kas: &mut std::collections::BTreeSet<u32>,
    grids: &mut std::collections::BTreeSet<u8>,
    syms: &mut std::collections::BTreeSet<String>,
) {
    match e {
        Ext::Const(_) => {}
        Ext::Ka(off) => {
            kas.insert(*off);
        }
        Ext::Grid(ax) => {
            grids.insert(*ax);
        }
        Ext::Sym(nm) => {
            syms.insert(nm.clone());
        }
        Ext::Add(a, b) | Ext::Sub(a, b) | Ext::Mul(a, b) => {
            collect_ext_vars(a, kas, grids, syms);
            collect_ext_vars(b, kas, grids, syms);
        }
        Ext::CeilDiv(a, _) | Ext::FloorDiv(a, _) => {
            collect_ext_vars(a, kas, grids, syms);
        }
    }
}

/// Translate ANY `Ext` expression into a Lean `Int` term without dropping nonlinear products or subtractions.
fn ext_to_lean_int(e: &Ext) -> Result<String, String> {
    match e {
        Ext::Const(c) => Ok(format!("({} : Int)", lean_int(*c))),
        Ext::Ka(off) => Ok(format!("ka_{off}")),
        Ext::Grid(ax) => Ok(format!("grid_{ax}")),
        Ext::Sym(nm) => Ok(format!("sym_{}", encode_sym_ident(nm))),
        Ext::Add(a, b) => Ok(format!("({} + {})", ext_to_lean_int(a)?, ext_to_lean_int(b)?)),
        Ext::Sub(a, b) => Ok(format!("({} - {})", ext_to_lean_int(a)?, ext_to_lean_int(b)?)),
        Ext::Mul(a, b) => Ok(format!("({} * {})", ext_to_lean_int(a)?, ext_to_lean_int(b)?)),
        Ext::FloorDiv(a, k) => {
            if *k <= 0 {
                return Err(format!("non-positive FloorDiv divisor {k} in contract extent"));
            }
            Ok(format!("({} / ({} : Int))", ext_to_lean_int(a)?, lean_int(*k)))
        }
        Ext::CeilDiv(a, k) => {
            if *k <= 0 {
                return Err(format!("non-positive CeilDiv divisor {k} in contract extent"));
            }
            Ok(format!("(({} + ({} : Int)) / ({} : Int))", ext_to_lean_int(a)?, lean_int(*k - 1), lean_int(*k)))
        }
    }
}

/// Emit `theorem spatial_and_contract_arith` proved via `ext_arith` (`omega` + `Int.mul_nonneg` /
/// `Int.add_nonneg` / `Int.ediv_nonneg`), translating 100% of declared extents (`alloc` and `logical`)
/// without silently omitting nonlinear products or subtractions.
fn render_spatial_and_contract_omega(f: &Function, tgt: &crate::target::Target) -> Result<String, String> {
    let c = &f.contract;
    let mut goals: Vec<String> = Vec::new();
    let lanes = tgt.wave.lanes as i64;
    let wg = f.workgroup_size as i64;
    let lds_bytes = f.lds_bytes as i64;
    let lds_cap = tgt.lds.bytes_per_workgroup as i64;

    goals.push(format!("(({lanes} : Int) ≤ {wg} ∧ ({wg} : Int) ≤ 1024 ∧ ({wg} : Int) % {lanes} = 0)"));
    goals.push(format!("((0 : Int) ≤ {lds_bytes} ∧ ({lds_bytes} : Int) ≤ {lds_cap})"));

    let lds_tiles: Vec<&amdgpu_dsl::TileDecl> = c.tiles.iter().filter(|t| !t.global).collect();
    for t in &lds_tiles {
        let b = lean_int(t.base);
        let sz = lean_int(t.slot_size);
        let sl = t.slots as i64;
        goals.push(format!(
            "((0 : Int) ≤ ({b} : Int) ∧ ({b} : Int) + ({sl} : Int) * ({sz} : Int) ≤ {lds_bytes})"
        ));
    }
    for (i, a) in lds_tiles.iter().enumerate() {
        for b in lds_tiles.iter().skip(i + 1) {
            let aliased = c
                .tile_aliases
                .iter()
                .any(|(x, y)| (x == &a.name && y == &b.name) || (x == &b.name && y == &a.name));
            if !aliased {
                let ab = lean_int(a.base);
                let asz = lean_int(a.slot_size);
                let asl = a.slots as i64;
                let bb = lean_int(b.base);
                let bsz = lean_int(b.slot_size);
                let bsl = b.slots as i64;
                goals.push(format!(
                    "(({ab} : Int) + ({asl} : Int) * ({asz} : Int) ≤ ({bb} : Int) ∨ ({bb} : Int) + ({bsl} : Int) * ({bsz} : Int) ≤ ({ab} : Int))"
                ));
            }
        }
    }

    let mut ka_lo: std::collections::BTreeMap<u32, i64> = std::collections::BTreeMap::new();
    let mut ka_hi: std::collections::BTreeMap<u32, i64> = std::collections::BTreeMap::new();
    for &(off, lo, hi) in &c.ka_ranges {
        ka_lo.insert(off, lo);
        if hi < i64::MAX / 4 && lo > i64::MIN / 4 {
            ka_hi.insert(off, hi);
            goals.push(format!("(({} : Int) ≤ ({} : Int))", lean_int(lo), lean_int(hi)));
        }
    }
    for (off, vals) in &c.ka_sets {
        if let (Some(&lo), Some(&hi)) = (vals.iter().min(), vals.iter().max()) {
            ka_lo.insert(*off, lo);
            ka_hi.insert(*off, hi);
            goals.push(format!("(({} : Int) ≤ ({} : Int))", lean_int(lo), lean_int(hi)));
        }
    }

    let mut sym_lo: std::collections::BTreeMap<String, i64> = std::collections::BTreeMap::new();
    let mut sym_hi: std::collections::BTreeMap<String, i64> = std::collections::BTreeMap::new();
    for (nm, lo, hi) in &c.sym_ranges {
        sym_lo.insert(nm.clone(), *lo);
        if *hi < i64::MAX / 4 && *lo > i64::MIN / 4 {
            sym_hi.insert(nm.clone(), *hi);
            goals.push(format!("(({} : Int) ≤ ({} : Int))", lean_int(*lo), lean_int(*hi)));
        }
    }

    let mut used_kas = std::collections::BTreeSet::new();
    let mut used_grids = std::collections::BTreeSet::new();
    let mut used_syms = std::collections::BTreeSet::new();
    let mut ext_goals: Vec<String> = Vec::new();
    for ext in &c.extents {
        let la = ext_to_lean_int(&ext.alloc)?;
        collect_ext_vars(&ext.alloc, &mut used_kas, &mut used_grids, &mut used_syms);
        ext_goals.push(format!("((0 : Int) ≤ {la})"));
        if let Some(log) = &ext.logical {
            let ll = ext_to_lean_int(log)?;
            collect_ext_vars(log, &mut used_kas, &mut used_grids, &mut used_syms);
            ext_goals.push(format!("((0 : Int) ≤ {ll})"));
        }
    }

    let mut binders: Vec<String> = Vec::new();
    let mut var_names: Vec<String> = Vec::new();
    let mut hyps: Vec<String> = Vec::new();
    for off in used_kas {
        let v = format!("ka_{off}");
        binders.push(format!("({v} : Int)"));
        var_names.push(v.clone());
        let lo = ka_lo.get(&off).copied().unwrap_or(0);
        hyps.push(format!("(({} : Int) ≤ {v})", lean_int(lo)));
        if let Some(&hi) = ka_hi.get(&off) {
            hyps.push(format!("({v} ≤ ({} : Int))", lean_int(hi)));
        }
    }
    for ax in used_grids {
        let v = format!("grid_{ax}");
        binders.push(format!("({v} : Int)"));
        var_names.push(v.clone());
        hyps.push(format!("((1 : Int) ≤ {v})"));
    }
    for nm in used_syms {
        let v = format!("sym_{}", encode_sym_ident(&nm));
        binders.push(format!("({v} : Int)"));
        var_names.push(v.clone());
        let lo = sym_lo.get(&nm).copied().unwrap_or(1);
        hyps.push(format!("(({} : Int) ≤ {v})", lean_int(lo)));
        if let Some(&hi) = sym_hi.get(&nm) {
            hyps.push(format!("({v} ≤ ({} : Int))", lean_int(hi)));
        }
    }

    goals.extend(ext_goals);
    let conj = goals.join(" ∧\n    ");
    if binders.is_empty() {
        Ok(format!(
            "theorem spatial_and_contract_arith :\n    {conj} := by\n  ext_arith\n\n"
        ))
    } else {
        let b_str = binders.join(" ");
        let h_str = hyps.join(" ∧ ");
        Ok(format!(
            "theorem spatial_and_contract_arith :\n    ∀ {b_str}, ({h_str}) →\n    {conj} := by\n  intro {} _h\n  ext_arith\n\n",
            var_names.join(" ")
        ))
    }
}

/// Compile `f` for `target` (`"gfx950"` or `"gfx1250"`) and export its complete Lean 4
/// verification bundle (`Trust Ledger` + `spatial_and_contract_arith` + `SharedLifetime` + `AsmLifetime` for `gfx1250`).
pub fn export_kernel_lean(f: &Function, target: &str) -> Result<LeanKernelBundle, String> {
    let tgt_ref = crate::target::by_name(target).ok_or_else(|| format!("unknown target `{target}`"))?;
    let compiled = crate::compile_target(f, target)?;
    let rep = crate::target::with_target(tgt_ref, || {
        if target == "gfx950" {
            crate::gpu_verify::analyse(f)
        } else {
            Ok(crate::gpu_verify::verify_ir(f))
        }
    })?;
    let ir_errs: Vec<String> = rep
        .findings
        .iter()
        .filter(|x| x.severity == Severity::Error)
        .map(|x| format!("[{}] {}", x.code, x.msg))
        .collect();
    if !ir_errs.is_empty() {
        return Err(format!("{}: gpu_verify reported {} error(s):\n  {}", f.name, ir_errs.len(), ir_errs.join("\n  ")));
    }

    let proto_specs = crate::target::with_target(tgt_ref, || export_proto_specs(f, &rep));
    if !f.contract.tiles.is_empty() && proto_specs.is_empty() {
        return Err(format!("{}: declared {} protocol tile(s) but exported 0 simulated ProtoSpecs", f.name, f.contract.tiles.len()));
    }
    let g5_items = if target == "gfx1250" {
        crate::target::with_target(tgt_ref, || crate::gpu_verify_1250::trusted_items(f))
    } else {
        Vec::new()
    };
    let led = collect_assumptions(f, &rep, &g5_items)?;
    let mod_name = sanitize_ident(&f.name);

    let rendered_specs = proto_specs
        .iter()
        .map(render_proto_spec)
        .collect::<Result<Vec<_>, _>>()?;
    let asm_rendered = if target == "gfx1250" {
        let asm_exp = export_asm_cfg_and_witness(&f.name, &compiled.asm);
        let nb = asm_exp.blocks.len();
        let ni: usize = asm_exp.blocks.iter().map(|b| b.insts.len()).sum();
        let blocks = asm_exp.blocks.iter().map(render_asm_block).collect::<Vec<_>>().join(",\n    ");
        let witness = asm_exp.witness.iter().map(render_asm_state).collect::<Vec<_>>().join(",\n    ");
        Some((nb, ni, asm_exp.cluster_wgs, asm_exp.named_barriers, blocks, witness))
    } else {
        None
    };
    let arith_thm = render_spatial_and_contract_omega(f, tgt_ref)?;

    let build_module = |mname: &str, spec_slice: &[String], include_asm: bool| -> String {
        const PROTO_CHUNK: usize = 8;
        let proto_chunks: Vec<Vec<String>> = if spec_slice.is_empty() {
            Vec::new()
        } else {
            spec_slice.chunks(PROTO_CHUNK).map(|c| c.to_vec()).collect()
        };
        let mut s = String::with_capacity(16384);
        s.push_str("-- SPDX-License-Identifier: Apache-2.0\n");
        s.push_str("-- Auto-generated by `amdc lean-verify`. Checked by Lean 4 (`v4.35.0`).\n");
        s.push_str("import Core.Data\nimport Core.SharedLifetime\n");
        if include_asm && asm_rendered.is_some() {
            s.push_str("import Core.AsmLifetime\n");
        }
        s.push_str("import Assumption.Ledger\nimport Lemmas.LifetimeSound\nimport Tactics.KernelRfl\nimport Tests.StatementCheck\n\n");
        s.push_str("set_option maxRecDepth 200000\nset_option maxHeartbeats 4000000\n\n");
        s.push_str(&format!("namespace Kernels.{mname}.Spec\nopen AMDGPU\n\n"));
        let ass_body = led.items.join(",\n  ");
        s.push_str(&format!("def assumptions : List Assumption := [\n  {ass_body}\n]\n\n"));
        s.push_str(&format!(
            "def expectedLedger : LedgerSummary := {{\n  hostContracts := {},\n  assumeTrusted := {},\n  tileTrust := {},\n  regionTrust := {},\n  wgStructural := {},\n  asmOpaque := {},\n  timingTrust := {},\n  hazardTrust := {},\n  g5Trusted := {},\n  untrackedBytesOnly := {}\n}}\n\n",
            led.host_contracts,
            led.assume_trusted,
            led.tile_trust,
            led.region_trust,
            led.wg_structural,
            led.asm_opaque,
            led.timing_trust,
            led.hazard_trust,
            led.g5_trusted,
            led.untracked_bytes_only
        ));
        if proto_chunks.is_empty() {
            s.push_str("def protoSpecs : List ProtoSpec := []\n\n");
        } else {
            let mut names = Vec::with_capacity(proto_chunks.len());
            for (ci, ch) in proto_chunks.iter().enumerate() {
                let cname = format!("protoChunk_{ci}");
                s.push_str(&format!("def {cname} : List ProtoSpec := [\n  {}\n]\n\n", ch.join(",\n  ")));
                names.push(cname);
            }
            s.push_str(&format!(
                "def protoChunks : List (List ProtoSpec) := [{}]\n\ndef protoSpecs : List ProtoSpec := joinSpecs protoChunks\n\n",
                names.join(", ")
            ));
        }
        if include_asm {
            if let Some((_, _, cwgs, nbars, ref blocks, _)) = asm_rendered {
                s.push_str(&format!(
                    "def launchCfg : AsmLaunchCfg := {{ clusterWgs := {cwgs}, namedBarriers := {nbars} }}\n\n\
                     def asmProg : AsmProg := {{\n  name := {},\n  blocks := [\n    {blocks}\n  ]\n}}\n\n",
                    lean_str(&f.name),
                ));
            }
        }
        s.push_str(&format!("end Kernels.{mname}.Spec\n\n"));
        s.push_str(&format!(
            "namespace Kernels.{mname}.Proof\nopen AMDGPU AMDGPU.StatementCheck Kernels.{mname}.Spec\n\n"
        ));
        s.push_str("theorem ledger_audited : Assumption.summary assumptions = expectedLedger := rfl\n\n");
        s.push_str(&arith_thm);
        if spec_slice.is_empty() {
            s.push_str(
                "theorem shared_lifetime_safe : ∀ s ∈ protoSpecs, ProtoSafe s := by\n  \
                 have h : (protoSpecs.all checkProtoBool) = true := by kernel_rfl\n  \
                 intro s hs\n  \
                 exact checkProtoBool_sound ((List.all_eq_true.mp h) s hs)\n\n",
            );
        } else {
            let mut ok_names = Vec::with_capacity(proto_chunks.len());
            for ci in 0..proto_chunks.len() {
                let ok_nm = format!("protoChunk_{ci}_ok");
                s.push_str(&format!(
                    "theorem {ok_nm} : (protoChunk_{ci}.all checkProtoBool) = true := by kernel_rfl\n"
                ));
                ok_names.push(ok_nm);
            }
            s.push_str(&format!(
                "\ntheorem shared_lifetime_safe : protoSpecs ≠ [] ∧ ∀ s ∈ protoSpecs, ProtoSafe s := by\n  \
                 refine checkProtoChunks_parts (chunks := protoChunks) (by kernel_rfl) ?_\n  \
                 simp only [protoChunks, List.all_cons, List.all_nil, Bool.and_true, {}]\n\n",
                ok_names.join(", ")
            ));
        }
        if include_asm {
            if let Some((_, _, _, _, _, ref witness)) = asm_rendered {
                s.push_str(&format!(
                    "def asmWitness : List AsmState := [\n    {witness}\n]\n\n\
                     theorem asm_lifetime_safe : AsmPathSafe asmProg launchCfg :=\n  \
                       checkAsmWitness_sound (witness := asmWitness) (by kernel_rfl)\n\n"
                ));
            }
        }
        s.push_str(&format!("#check_theorem \"Kernels.{mname}.Spec\" ledger_audited\n"));
        s.push_str(&format!("#check_theorem \"Kernels.{mname}.Spec\" spatial_and_contract_arith\n"));
        s.push_str(&format!("#check_theorem \"Kernels.{mname}.Spec\" shared_lifetime_safe\n"));
        if include_asm && asm_rendered.is_some() {
            s.push_str(&format!("#check_theorem \"Kernels.{mname}.Spec\" asm_lifetime_safe\n"));
        }
        s.push_str(&format!("\nend Kernels.{mname}.Proof\n"));
        s
    };

    let out = build_module(&mod_name, &rendered_specs, true);
    let total_proto_bytes: usize = rendered_specs.iter().map(|s| s.len()).sum();
    let mut verify_shards = Vec::new();
    if proto_specs.len() > 8 || total_proto_bytes > 140_000 {
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        let mut start = 0usize;
        let mut cur_bytes = 0usize;
        for (i, rs) in rendered_specs.iter().enumerate() {
            if i > start && ((i - start) >= 8 || cur_bytes + rs.len() > 140_000) {
                ranges.push((start, i));
                start = i;
                cur_bytes = 0;
            }
            cur_bytes += rs.len();
        }
        if start < rendered_specs.len() {
            ranges.push((start, rendered_specs.len()));
        }
        if ranges.len() > 1 {
            for (si, &(lo, hi)) in ranges.iter().enumerate() {
                if si == 0 {
                    verify_shards.push(build_module(&format!("{mod_name}_s0"), &rendered_specs[lo..hi], true));
                } else {
                    verify_shards.push(render_proto_only_lean(&format!("{mod_name}_s{si}"), &proto_specs[lo..hi])?);
                }
            }
        }
    }
    let (asm_blocks, asm_insts) = asm_rendered.as_ref().map_or((0, 0), |x| (x.0, x.1));

    let trusted_total = led.assume_trusted
        + led.tile_trust
        + led.region_trust
        + led.wg_structural
        + led.asm_opaque
        + led.timing_trust
        + led.hazard_trust
        + led.g5_trusted;
    Ok(LeanKernelBundle {
        kernel_name: f.name.clone(),
        mod_name,
        target: target.to_string(),
        lean_source: out,
        verify_shards,
        proto_scenarios: proto_specs.len(),
        asm_blocks,
        asm_insts,
        host_contracts: led.host_contracts,
        trusted_assumes: trusted_total,
        untracked_accesses: led.untracked_bytes_only,
    })
}

/// Locate the `lake` executable (`AMDC_LEAN_LAKE`, `$ELAN_HOME/bin/lake`, `$HOME/.elan/bin/lake`, or `lake` on `PATH`).
pub fn lake_bin() -> Option<String> {
    let mut candidates = Vec::new();
    if let Ok(v) = std::env::var("AMDC_LEAN_LAKE") {
        if !v.is_empty() {
            candidates.push(v);
        }
    }
    if let Ok(eh) = std::env::var("ELAN_HOME") {
        if !eh.is_empty() {
            candidates.push(format!("{eh}/bin/lake"));
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        if !home.is_empty() {
            candidates.push(format!("{home}/.elan/bin/lake"));
        }
    }
    candidates.push("lake".to_string());
    for c in candidates {
        if Command::new(&c).arg("--version").output().map(|o| o.status.success()).unwrap_or(false) {
            return Some(c);
        }
    }
    None
}

/// Locate the repository's `formal/` Lean 4 package directory.
pub fn find_formal_dir() -> Result<PathBuf, String> {
    if let Ok(d) = std::env::var("AMDC_FORMAL_DIR") {
        let p = PathBuf::from(d);
        if p.join("lakefile.lean").exists() {
            return Ok(p);
        }
    }
    let cwd = std::env::current_dir().map_err(|e| e.to_string())?;
    let mut cur: Option<&Path> = Some(&cwd);
    while let Some(dir) = cur {
        let cand = dir.join("formal");
        if cand.join("lakefile.lean").exists() {
            return Ok(cand);
        }
        cur = dir.parent();
    }
    let manifest_cand = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../formal");
    if manifest_cand.join("lakefile.lean").exists() {
        return Ok(manifest_cand);
    }
    Err("cannot locate `formal/lakefile.lean` (set AMDC_FORMAL_DIR)".to_string())
}

/// Cached direct `lean` execution environment resolved once via `lake env`.
#[derive(Clone, Debug)]
pub struct LeanEnv {
    pub lake_bin: String,
    pub lean_bin: String,
    pub lean_path: Option<String>,
    pub formal_dir: PathBuf,
}

static LEAN_TMP_SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn toolchain_dir_from_formal(formal_dir: &Path) -> Option<PathBuf> {
    let tc_raw = std::fs::read_to_string(formal_dir.join("lean-toolchain")).ok()?;
    let tc = tc_raw.trim().replace('/', "--").replace(':', "---");
    if tc.is_empty() {
        return None;
    }
    let mut roots = Vec::new();
    if let Ok(eh) = std::env::var("ELAN_HOME") {
        if !eh.is_empty() {
            roots.push(PathBuf::from(eh));
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        if !home.is_empty() {
            roots.push(PathBuf::from(home).join(".elan"));
        }
    }
    for r in roots {
        let p = r.join("toolchains").join(&tc).join("bin");
        if p.join("lean").exists() {
            return Some(p);
        }
    }
    None
}

fn formal_oleans_fresh(formal_dir: &Path) -> bool {
    let lib = formal_dir.join(".lake/build/lib/lean");
    let modules = [
        "Core/Data",
        "Core/Correctness",
        "Core/SharedLifetime",
        "Core/AsmLifetime",
        "Assumption/Ledger",
        "Lemmas/LifetimeSound",
        "Tactics/KernelRfl",
        "Tests/StatementCheck",
    ];
    let lakefile_t = std::fs::metadata(formal_dir.join("lakefile.lean"))
        .and_then(|m| m.modified())
        .ok();
    for m in &modules {
        let Ok(om) = std::fs::metadata(lib.join(format!("{m}.olean"))).and_then(|x| x.modified()) else {
            return false;
        };
        let Ok(sm) = std::fs::metadata(formal_dir.join(format!("{m}.lean"))).and_then(|x| x.modified()) else {
            return false;
        };
        if om < sm {
            return false;
        }
        if let Some(lt) = lakefile_t {
            if om < lt {
                return false;
            }
        }
    }
    true
}

/// Ensure `formal/` core library `.olean` artifacts are built once before running parallel Lean checks,
/// and resolve the direct toolchain `lean` binary + `LEAN_PATH` (bypassing `elan` shims and redundant
/// `lake` lock acquisitions when `.olean`s are already up to date).
pub fn prepare_lean_env(lake: &str, formal_dir: &Path) -> Result<LeanEnv, String> {
    let tc_bin = toolchain_dir_from_formal(formal_dir);
    let direct_lake = tc_bin
        .as_ref()
        .map(|b| b.join("lake"))
        .filter(|p| p.exists())
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_else(|| lake.to_string());

    if !formal_oleans_fresh(formal_dir) {
        let out = Command::new(&direct_lake)
            .current_dir(formal_dir)
            .args(["--wfail", "build"])
            .output()
            .map_err(|e| format!("failed to invoke `{direct_lake} --wfail build`: {e}"))?;
        if !out.status.success() {
            let stdout = String::from_utf8_lossy(&out.stdout);
            let stderr = String::from_utf8_lossy(&out.stderr);
            return Err(format!("`{direct_lake} --wfail build` failed:\n{stdout}\n{stderr}"));
        }
    }

    let lean_bin = tc_bin
        .as_ref()
        .map(|b| b.join("lean"))
        .filter(|p| p.exists())
        .or_else(|| Path::new(&direct_lake).parent().map(|d| d.join("lean")).filter(|p| p.exists()))
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_else(|| "lean".to_string());

    let olean_lib = formal_dir.join(".lake/build/lib/lean");
    let lp = if olean_lib.exists() {
        Some(olean_lib.to_string_lossy().to_string())
    } else {
        Command::new(&direct_lake)
            .current_dir(formal_dir)
            .args(["env", "printenv", "LEAN_PATH"])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
            .filter(|s| !s.is_empty())
    };

    Ok(LeanEnv {
        lake_bin: direct_lake,
        lean_bin,
        lean_path: lp,
        formal_dir: formal_dir.to_path_buf(),
    })
}

/// Ensure `formal/` core library `.olean` artifacts are built once before running parallel `lake env lean` checks.
pub fn ensure_formal_built(lake: &str, formal_dir: &Path) -> Result<(), String> {
    prepare_lean_env(lake, formal_dir).map(|_| ())
}

/// Typecheck a `.lean` source string using a pre-resolved `LeanEnv` (direct `lean` invocation when
/// `LEAN_PATH` is available, falling back to `lake env lean`).
pub fn check_lean_with_env(env: &LeanEnv, lean_src: &str, tag: &str) -> Result<(), String> {
    let seq = LEAN_TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp = std::env::temp_dir().join(format!("amdc-lean-{}-{seq}.lean", std::process::id()));
    std::fs::write(&tmp, lean_src).map_err(|e| format!("write {}: {e}", tmp.display()))?;
    let out = if let Some(ref lp) = env.lean_path {
        Command::new(&env.lean_bin)
            .current_dir(&env.formal_dir)
            .env("LEAN_PATH", lp)
            .arg("-s512000")
            .arg(&tmp)
            .output()
    } else {
        Command::new(&env.lake_bin)
            .current_dir(&env.formal_dir)
            .args(["env", "lean", "-s512000"])
            .arg(&tmp)
            .output()
    };
    let _ = std::fs::remove_file(&tmp);
    let out = out.map_err(|e| format!("failed to run Lean on `{tag}`: {e}"))?;
    if !out.status.success() {
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!("Lean 4 verification failed for `{tag}`:\n{stdout}{stderr}"));
    }
    Ok(())
}

/// Strip leading `import ...` and comment headers from a generated `.lean` module body so multiple
/// kernel namespaces can be checked in a single `lean` invocation.
pub fn strip_lean_imports(lean_src: &str) -> String {
    lean_src
        .lines()
        .filter(|l| {
            let t = l.trim();
            !t.starts_with("--") && !t.starts_with("import ") && !t.starts_with("set_option ")
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Combine arbitrary `.lean` module sources (with disjoint `Kernels.*` namespaces) into one Lean file.
pub fn combine_lean_sources(sources: &[&str], need_asm: bool) -> String {
    let mut out = String::new();
    out.push_str("-- SPDX-License-Identifier: Apache-2.0\n");
    out.push_str("import Core.Data\nimport Core.SharedLifetime\n");
    if need_asm {
        out.push_str("import Core.AsmLifetime\n");
    }
    out.push_str("import Assumption.Ledger\nimport Lemmas.LifetimeSound\nimport Tactics.KernelRfl\nimport Tests.StatementCheck\n\n");
    out.push_str("set_option maxRecDepth 200000\nset_option maxHeartbeats 20000000\n\n");
    for src in sources {
        out.push_str(&strip_lean_imports(src));
        out.push('\n');
    }
    out
}

/// Combine multiple `LeanKernelBundle`s into one Lean file sharing a single import header.
pub fn combine_lean_bundles(bundles: &[&LeanKernelBundle]) -> String {
    let need_asm = bundles.iter().any(|b| b.target == "gfx1250");
    let srcs: Vec<&str> = bundles.iter().map(|b| b.lean_source.as_str()).collect();
    combine_lean_sources(&srcs, need_asm)
}

/// Typecheck a generated `.lean` module directly with Lean 4's kernel via `lake env lean`
/// (passing `-s512000` stack size for large generated kernel tables).
pub fn check_lean_source(lake: &str, formal_dir: &Path, lean_src: &str, tag: &str) -> Result<(), String> {
    let seq = LEAN_TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp = std::env::temp_dir().join(format!("amdc-lean-{}-{seq}.lean", std::process::id()));
    std::fs::write(&tmp, lean_src).map_err(|e| format!("write {}: {e}", tmp.display()))?;
    let out = Command::new(lake)
        .current_dir(formal_dir)
        .args(["env", "lean", "-s512000"])
        .arg(&tmp)
        .output();
    let _ = std::fs::remove_file(&tmp);
    let out = out.map_err(|e| format!("failed to run `{lake} env lean`: {e}"))?;
    if !out.status.success() {
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!("Lean 4 verification failed for `{tag}`:\n{stdout}{stderr}"));
    }
    Ok(())
}
