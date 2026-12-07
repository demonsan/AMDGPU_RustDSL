//! End-to-end Lean 4 (`v4.35.0`) formal verification tests:
//! 1. `formal/` package (`lake --wfail build`), `Tests/Statements.lean` (`#check_theorem`),
//!    `Tools/contract_index.py --check`, and live compiler ↔ `Spec.lean` sync check.
//! 2. Positive verification of representative `gfx950` and `gfx1250` kernels (`probe_g1250_add`,
//!    `probe_g1250_tdm`, `probe_g1250_tdm_ring`, `mla_g1250_qh16_p1`, `gemm_mxfp8_bs_v4`, and
//!    `T128_BF16_AB` 2,069-inst Mode-2 MXFP4 GEMM).
//! 3. Seven negative mutation tests confirming Lean 4's kernel rejects:
//!    - (N1) `SharedLifetime` O1 missing `wait_tensor` completion before `ds_load`
//!    - (N2) `SharedLifetime` O3 premature `lds_ring` slot overwrite without separating barrier
//!    - (N3) `SharedLifetime` `lds_reuse` (`tile_over`) alias overlap race without barrier
//!    - (N4) `AsmLifetime` Mode-2 missing `s_wait_alu` WAR hazard across VGPR MSB window `v256`
//!    - (N5) `AsmLifetime` undrained `tensor_load_to_lds` at `s_endpgm` (`GV-1250-TDM-DRAIN`)
//!    - (N6) `AsmLifetime` illegal cluster barrier `-3` on non-cluster launch (`GV-1250-BARRIER`)
//!    - (N7) Tampered `expectedLedger` + `sorry` / custom `axiom` / unreviewed module in `#check_theorem`
//!
//! When `lake` (`Lean 4`) is not installed on the host, the tests print `SKIPPED` and succeed cleanly.
#![forbid(unsafe_code)]

use std::process::Command;
use std::sync::OnceLock;

use amdgpu_codegen::gpu_protocol::export_proto_specs;
use amdgpu_codegen::gpu_verify_1250::export_asm_cfg_and_witness;
use amdgpu_codegen::lean_export::{
    check_lean_with_env, combine_lean_bundles, export_kernel_lean, find_formal_dir, lake_bin,
    prepare_lean_env, render_asm_block, render_asm_only_lean, render_proto_only_lean,
    render_proto_spec, LeanEnv,
};
use amdgpu_dsl::{DType, Ext, FnBuilder, MemTy, Op, Opnd};

fn shared_lean_env() -> Option<&'static LeanEnv> {
    static ENV: OnceLock<Option<LeanEnv>> = OnceLock::new();
    ENV.get_or_init(|| {
        let Some(lake) = lake_bin() else {
            eprintln!("SKIPPED: Lean 4 `lake` not found on PATH / ELAN_HOME / AMDC_LEAN_LAKE");
            return None;
        };
        let formal_dir = find_formal_dir().expect("locate formal/lakefile.lean");
        let env = prepare_lean_env(&lake, &formal_dir).expect("`lake --wfail build` in formal/ must succeed");
        Some(env)
    })
    .as_ref()
}

#[test]
fn formal_package_statements_and_spec_sync() {
    let formal_dir = find_formal_dir().expect("locate formal/lakefile.lean");

    // 1. Contract index check (runs with Python 3 even when `lake` is absent).
    let py = ["python3", "python"]
        .into_iter()
        .find(|p| Command::new(p).arg("--version").output().map(|o| o.status.success()).unwrap_or(false))
        .expect("python3 or python available");
    let ci = Command::new(py)
        .arg(formal_dir.join("Tools/contract_index.py"))
        .arg("--check")
        .output()
        .expect("run contract_index.py --check");
    assert!(
        ci.status.success(),
        "contract_index.py --check failed:\n{}{}",
        String::from_utf8_lossy(&ci.stdout),
        String::from_utf8_lossy(&ci.stderr)
    );

    // 2. Verify live compiler output matches handwritten `Spec.lean` models byte-for-byte on CFG & ring protocol.
    let add_spec = std::fs::read_to_string(formal_dir.join("Kernels/ProbeG1250Add/Spec.lean"))
        .expect("read ProbeG1250Add/Spec.lean");
    let add_compiled = amdgpu_codegen::compile_target(&amdgpu_kernels::probes::g1250::probe_g1250_add(), "gfx1250")
        .expect("compile probe_g1250_add");
    let add_exp = export_asm_cfg_and_witness("probe_g1250_add", &add_compiled.asm);
    let add_blocks = add_exp.blocks.iter().map(render_asm_block).collect::<Vec<_>>().join(",\n    ");
    assert!(
        add_spec.contains(&add_blocks),
        "ProbeG1250Add/Spec.lean `asmProg` drifted from live `probe_g1250_add` gfx1250 assembly"
    );

    let tdm_spec = std::fs::read_to_string(formal_dir.join("Kernels/ProbeG1250Tdm/Spec.lean"))
        .expect("read ProbeG1250Tdm/Spec.lean");
    let tdm_compiled = amdgpu_codegen::compile_target(&amdgpu_kernels::probes::g1250::probe_g1250_tdm(), "gfx1250")
        .expect("compile probe_g1250_tdm");
    let tdm_exp = export_asm_cfg_and_witness("probe_g1250_tdm", &tdm_compiled.asm);
    let tdm_blocks = tdm_exp.blocks.iter().map(render_asm_block).collect::<Vec<_>>().join(",\n    ");
    assert!(
        tdm_spec.contains(&tdm_blocks),
        "ProbeG1250Tdm/Spec.lean `asmProg` drifted from live `probe_g1250_tdm` gfx1250 assembly"
    );

    let ring_fn = amdgpu_kernels::probes::g1250::probe_g1250_tdm_ring();
    let ring_tgt = amdgpu_codegen::target::by_name("gfx1250").unwrap();
    let ring_rep = amdgpu_codegen::target::with_target(ring_tgt, || {
        amdgpu_codegen::gpu_verify::verify_ir_protocol(&ring_fn)
    });
    let ring_protos = amdgpu_codegen::target::with_target(ring_tgt, || export_proto_specs(&ring_fn, &ring_rep));
    assert_eq!(ring_protos.len(), 1);
    let ring_rendered = render_proto_spec(&ring_protos[0]).expect("render_proto_spec");
    // Normalize whitespace to compare structural fields cleanly.
    let norm = |s: &str| s.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(
        norm(&tdm_spec).contains(&norm(&ring_rendered)),
        "ProbeG1250Tdm/Spec.lean `tdmRingProto` drifted from live `probe_g1250_tdm_ring` protocol"
    );

    // 3. Run `Tests/Statements.lean` (`#check_theorem` on all end-to-end `Correct` theorems) if Lean is present.
    let Some(env) = shared_lean_env() else {
        return;
    };
    let out = Command::new(&env.lake_bin)
        .current_dir(&env.formal_dir)
        .args(["env", "lean", "-s512000", "Tests/Statements.lean"])
        .output()
        .expect("run lake env lean Tests/Statements.lean");
    assert!(
        out.status.success(),
        "Tests/Statements.lean failed:\n{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn positive_representative_gfx950_and_gfx1250_kernels() {
    let Some(env) = shared_lean_env() else {
        return;
    };

    let cases: Vec<(&str, &str)> = vec![
        ("probe_g1250_add", "gfx1250"),
        ("probe_g1250_tdm", "gfx1250"),
        ("probe_g1250_tdm_ring", "gfx1250"),
        ("mla_g1250_qh16_p1", "gfx1250"),
        ("gemm_mxfp8_bs_v4", "gfx950"),
        (
            "gemm_g1250_tdm_stage_f4_128x128_ks4_s2_epit_roles_bf16_cw64_pre3_sshuf_row1_nat_mode2_msbg_xb2_cfe_mulshl",
            "gfx1250",
        ),
    ];

    let mut bundles = Vec::with_capacity(cases.len());
    for (name, tgt) in &cases {
        let f = amdgpu_kernels::kernel_by_name(name).unwrap_or_else(|| panic!("missing kernel {name}"));
        let b = export_kernel_lean(&f, tgt).unwrap_or_else(|e| panic!("export_kernel_lean({name}, {tgt}) failed: {e}"));
        bundles.push(b);
    }

    let refs: Vec<&_> = bundles.iter().collect();
    let combined = combine_lean_bundles(&refs);
    check_lean_with_env(env, &combined, "positive_representative_bundle")
        .expect("all 6 representative gfx950 & gfx1250 kernels must pass Lean 4 verification");
}

/// The gfx1250 ISA probes of the block-scale converts, the new WMMA atoms, the transposing / async copies, the lane permutes, the cache
/// hints, the f32 atomics, the opt-in clauses, the wave32 reductions and the non-matrix stage weave pass Lean 4 as one bundle.
#[test]
fn positive_gfx1250_isa_probes() {
    let Some(env) = shared_lean_env() else {
        return;
    };
    let names = [
        "probe_g1250_cvt_pk8",
        "probe_g1250_wmma_bf16",
        "probe_g1250_wmma_scale_f8f8",
        "probe_g1250_wmma_scale_f8f4",
        "probe_g1250_wmma_scale_f4f4",
        "probe_g1250_bpermute",
        "probe_g1250_gtr16",
        "probe_g1250_gtr4",
        "probe_g1250_store_async",
        "probe_g1250_nt",
        "probe_g1250_atomics_f32",
        "probe_g1250_clause",
        "probe_g1250_wave32_reduce",
        "probe_g1250_bweave_nonmatrix",
        "probe_g1250_wmma_scale_mode2",
        "probe_g1250_mx_fp4",
        "probe_g1250_mx_fp8",
    ];
    let mut bundles = Vec::with_capacity(names.len());
    for name in names {
        let f = amdgpu_kernels::kernel_by_name(name).unwrap_or_else(|| panic!("missing kernel {name}"));
        bundles.push(export_kernel_lean(&f, "gfx1250").unwrap_or_else(|e| panic!("export_kernel_lean({name}) failed: {e}")));
    }
    let refs: Vec<&_> = bundles.iter().collect();
    let combined = combine_lean_bundles(&refs);
    check_lean_with_env(env, &combined, "positive_gfx1250_isa_probe_bundle").expect("the new gfx1250 ISA probes must pass Lean 4 verification");
}

fn build_alias_reuse_race_kernel() -> amdgpu_dsl::Function {
    // 2 waves (64 threads): `B` reuses `A` (`lds_reuse("B", "A")`), wave 0 reads `A` while wave 1
    // writes `B` WITH NO separating workgroup barrier (`GV-TILE-ALIAS-RACE` / `ReusePairSafe` violation).
    let mut b = FnBuilder::new("mut_alias_reuse_race", 64);
    b.arg("out", DType::Ptr, 0, 8);
    b.arg_tensor("out", Ext::c(256));
    b.lds(256);
    b.lds_tile("A", 0, 256);
    b.lds_tile("B", 0, 256);
    b.lds_reuse("B", "A");

    let po = b.let_(Op::KernargPtr { offset: 0 });
    let tid = b.let_(Op::WorkitemId);
    let off = b.let_(Op::ShlI32(Opnd::Val(tid), Opnd::I32(2)));
    let zero_f = b.let_(Op::ConstF32(1.0));

    // Initial seeded write to A + barrier so O1 on A holds; the bug is ONLY the missing barrier before B overwrites A!
    b.tile_produce("A", 0, 0);
    b.store_lds(off, zero_f, MemTy::B32, false);
    b.tile_end();
    b.wait_lds(0);
    b.barrier();

    b.tile_consume("A", 0, 0);
    let v = b.load_lds(off, MemTy::B32);
    b.tile_end();
    b.wait_lds(0);
    // Missing `b.barrier()` here! `B` immediately overwrites `A`'s `[0, 256)` bytes while other waves read `A`.
    b.tile_produce("B", 0, 0);
    b.store_lds(off, v, MemTy::B32, false);
    b.tile_end();
    b.wait_lds(0);

    let qo = b.let_(Op::PtrAdd { base: Opnd::Val(po), byte_off: Opnd::Val(off) });
    b.store_global(qo, 0, v, MemTy::B32, false);
    b.finish()
}

#[test]
fn negative_lifetime_and_trust_gate_mutations_are_rejected_by_lean() {
    let Some(env) = shared_lean_env() else {
        return;
    };

    let g1250 = amdgpu_codegen::target::by_name("gfx1250").unwrap();

    // N1: SharedLifetime O1 violation — `tdm_ring_with(false, true)` omits `wait_tensor` before `ds_load`.
    let f_o1 = amdgpu_kernels::probes::g1250::tdm_ring_with(false, true);
    let rep_o1 = amdgpu_codegen::target::with_target(g1250, || amdgpu_codegen::gpu_verify::verify_ir_protocol(&f_o1));
    let specs_o1 = amdgpu_codegen::target::with_target(g1250, || export_proto_specs(&f_o1, &rep_o1));
    let lean_n1 = render_proto_only_lean("neg_o1_missing_wait_tensor", &specs_o1).expect("render N1");

    // N2: SharedLifetime O3 violation — `tdm_ring_with(true, false)` omits the slot-reuse barrier before overwriting slot 0.
    let f_o3 = amdgpu_kernels::probes::g1250::tdm_ring_with(true, false);
    let rep_o3 = amdgpu_codegen::target::with_target(g1250, || amdgpu_codegen::gpu_verify::verify_ir_protocol(&f_o3));
    let specs_o3 = amdgpu_codegen::target::with_target(g1250, || export_proto_specs(&f_o3, &rep_o3));
    let lean_n2 = render_proto_only_lean("neg_o3_premature_ring_overwrite", &specs_o3).expect("render N2");

    // N3: SharedLifetime `ReusePairSafe` (`lds_reuse` / `tile_over`) violation without separating barrier.
    let f_alias = build_alias_reuse_race_kernel();
    let rep_alias = amdgpu_codegen::target::with_target(g1250, || amdgpu_codegen::gpu_verify::verify_ir_protocol(&f_alias));
    let specs_alias = amdgpu_codegen::target::with_target(g1250, || export_proto_specs(&f_alias, &rep_alias));
    let lean_n3 = render_proto_only_lean("neg_alias_reuse_race", &specs_alias).expect("render N3");

    // N4: AsmLifetime Mode-2 missing `s_wait_alu` WAR hazard across VGPR MSB window 1 (`v256`).
    let asm_mode2_war = "\
.text
.globl mut_mode2_msb_war
mut_mode2_msb_war:
    s_setreg_imm32_b32 hwreg(HW_REG_WAVE_MODE, 25, 1), 1
    s_mov_b64 s[0:1], 0
    v_nop
    global_prefetch_b8 v0, s[0:1] scope:SCOPE_SE
    s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2
    s_set_vgpr_msb 0x44
    ds_load_b128 v[0:3], v0
    s_set_vgpr_msb 0x01
    v_mov_b32_e32 v0, 0
    s_wait_dscnt 0x0
    s_wait_alu 0x0000
    s_endpgm
.amdhsa_kernel mut_mode2_msb_war
    .amdhsa_named_barrier_count 0
.end_amdhsa_kernel
";
    // Note on MSBs above: `0x44` sets `src1 (ADDR for VDS)` = 1 (`v256`)? Wait: let's check VDS ADDR role!
    // In `VGPR_OFF` matrix, VDS `ADDR` is `SRC0` (bits 1:0 = `0x01` -> `v256`), and VOP1 `VDST` is `DST` (bits 7:6 = `0x40` -> `v256`)!
    // Let's use `0x01` (`SRC0 = 1`, so `ds_load_b128` reads `ADDR = v256`) followed by `0x40` (`DST = 1`, so `v_mov_b32` overwrites `v256` while `VM_VSRC > 0`)!
    let asm_mode2_war_exact = asm_mode2_war
        .replace("s_set_vgpr_msb 0x44", "s_set_vgpr_msb 0x01")
        .replace("s_set_vgpr_msb 0x01\n    v_mov_b32_e32 v0, 0", "s_set_vgpr_msb 0x40\n    v_mov_b32_e32 v0, 0");
    let exp_n4 = export_asm_cfg_and_witness("mut_mode2_msb_war", &asm_mode2_war_exact);
    let lean_n4 = render_asm_only_lean("neg_mode2_msb_war", &exp_n4);

    // N5: AsmLifetime undrained `tensor_load_to_lds` at `s_endpgm` (`GV-1250-TDM-DRAIN`).
    let tdm_compiled = amdgpu_codegen::compile_target(&amdgpu_kernels::probes::g1250::probe_g1250_tdm(), "gfx1250")
        .expect("compile probe_g1250_tdm");
    let asm_undrained_tdm = tdm_compiled.asm.replace("s_wait_tensorcnt 0x0", "s_nop 0");
    let exp_n5 = export_asm_cfg_and_witness("mut_undrained_tdm", &asm_undrained_tdm);
    let lean_n5 = render_asm_only_lean("neg_undrained_tdm", &exp_n5);

    // N6: AsmLifetime illegal cluster barrier `-3` on non-cluster launch (`clusterWgs = 1`, `GV-1250-BARRIER`).
    let asm_bad_cluster_bar = tdm_compiled
        .asm
        .replace("s_barrier_signal -1", "s_barrier_signal -3")
        .replace("s_barrier_wait -1", "s_barrier_wait -3");
    let exp_n6 = export_asm_cfg_and_witness("mut_bad_cluster_bar", &asm_bad_cluster_bar);
    let lean_n6 = render_asm_only_lean("neg_bad_cluster_bar", &exp_n6);

    // N7a: Tampered Trust Ledger (`g5Trusted := 1` -> `g5Trusted := 0` on `probe_g1250_tdm`).
    let tdm_bundle = export_kernel_lean(&amdgpu_kernels::probes::g1250::probe_g1250_tdm(), "gfx1250")
        .expect("export probe_g1250_tdm");
    assert!(tdm_bundle.lean_source.contains("g5Trusted := 1"));
    let lean_n7a = tdm_bundle.lean_source.replace("g5Trusted := 1", "g5Trusted := 0");

    // N7b: `#check_theorem` rejects `sorry`, custom `axiom`, and unreviewed `Lemmas.*` constants in theorem statement.
    let lean_n7b_sorry = "\
import Tests.StatementCheck
namespace Kernels.NegSorry
open AMDGPU.StatementCheck
theorem bad_sorry : 1 + 1 = 3 := sorry
#check_theorem \"Kernels.NegSorry\" bad_sorry
end Kernels.NegSorry
";
    let lean_n7c_axiom = "\
import Tests.StatementCheck
namespace Kernels.NegAxiom
open AMDGPU.StatementCheck
axiom magic_axiom : 1 + 1 = 3
theorem bad_axiom : 1 + 1 = 3 := magic_axiom
#check_theorem \"Kernels.NegAxiom\" bad_axiom
end Kernels.NegAxiom
";
    let lean_n7d_imported_unreviewed = "\
import Lemmas.LifetimeSound
import Tests.StatementCheck
namespace Kernels.NegImportedUnreviewed
open AMDGPU AMDGPU.StatementCheck
theorem bad_stmt (h : @AMDGPU.checkProtoBool_sound = @AMDGPU.checkProtoBool_sound) : True := trivial
#check_theorem \"Kernels.NegImportedUnreviewed\" bad_stmt
end Kernels.NegImportedUnreviewed
";

    // N7e: `#check_theorem` rejects Proof-namespace helper definitions leaked into theorem statements.
    let lean_n7e_proof_leak = "\
import Tests.StatementCheck
namespace Kernels.NegProofLeak.Spec
def specVal : Nat := 1
end Kernels.NegProofLeak.Spec
namespace Kernels.NegProofLeak.Proof
open AMDGPU.StatementCheck Kernels.NegProofLeak.Spec
def secretHelper : Nat := 1
theorem leaked_stmt : specVal = secretHelper := rfl
#check_theorem \"Kernels.NegProofLeak.Spec\" leaked_stmt
end Kernels.NegProofLeak.Proof
";

    // N8: SharedLifetime `O3_WriteWriteSafe` (`GV-TILE-RACE`) — two roles write distinct versions to
    // the same shared `(tile = 0, slot = 0)` in overlapping barrier phases (`[0, 2)` vs `[0, 2)`).
    let lean_n8_ww_race = "\
import Core.SharedLifetime
import Lemmas.LifetimeSound
namespace Kernels.NegWriteWriteRace
open AMDGPU
def badSpec : ProtoSpec := {
  tiles := [{ name := \"T\", base := 0, slotSize := 256, slots := 1 }],
  events := [
    pev 0 0 true 0 0 false 0 0 0 0 (some 1) (some 2) 0 false true false false false false false 0 256 [],
    pev 1 1 true 0 0 false 1 0 0 0 (some 1) (some 2) 0 false true false false false false false 0 256 []
  ]
}
theorem bad_ww : ProtoSafe badSpec := checkProtoBool_sound (@Eq.refl Bool true)
end Kernels.NegWriteWriteRace
";

    // N9: SharedLifetime `CarrySafe` (`GV-TILE-CARRY`) — carried stage `c` (`carried = true`) at `ord = 1`
    // clobbered by a non-carried, non-`iter2` event on another role at `ord = 2` before persistent handoff.
    let lean_n9_carry_clobber = "\
import Core.SharedLifetime
import Lemmas.LifetimeSound
namespace Kernels.NegCarryClobber
open AMDGPU
def badCarrySpec : ProtoSpec := {
  tiles := [{ name := \"T\", base := 0, slotSize := 256, slots := 1 }],
  events := [
    pev 0 0 true 0 0 false 1 1 0 0 (some 1) (some 3) 1 false true false false false true false 0 256 [],
    pev 1 1 true 0 0 false 0 2 0 2 (some 3) (some 4) 2 false true false false false false false 0 256 []
  ]
}
theorem bad_carry : ProtoSafe badCarrySpec := checkProtoBool_sound (@Eq.refl Bool true)
end Kernels.NegCarryClobber
";

    // N10: AsmLifetime fail-closed rejection of indirect branch (`s_setpc_b64 s[0:1]`), empty `.s`,
    // out-of-range named barrier (`s_barrier_join 5`), and short scaled-WMMA `s_clause` padded with `s_nop`.
    let exp_n10_empty = export_asm_cfg_and_witness("mut_empty_asm", "");
    let lean_n10a = render_asm_only_lean("neg_empty_asm", &exp_n10_empty);
    let asm_indirect = tdm_compiled.asm.replace("s_endpgm", "s_setpc_b64 s[0:1]\n    s_endpgm");
    let exp_n10_ind = export_asm_cfg_and_witness("mut_indirect_br", &asm_indirect);
    let lean_n10b = render_asm_only_lean("neg_indirect_br", &exp_n10_ind);
    let asm_bad_join = tdm_compiled.asm.replace("s_endpgm", "s_barrier_join 5\n    s_endpgm");
    let exp_n10_join = export_asm_cfg_and_witness("mut_bad_join", &asm_bad_join);
    let lean_n10c = render_asm_only_lean("neg_bad_join", &exp_n10_join);
    let asm_short_clause_nop = "\
    s_clause 0x1
    s_nop 0
    v_wmma_scale_f32_16x16x128_f8f6f4 v[0:7], v[8:15], v[16:23], v[0:7]
    s_endpgm
";
    let exp_n10_clause = export_asm_cfg_and_witness("mut_clause_nop", asm_short_clause_nop);
    let lean_n10d = render_asm_only_lean("neg_clause_nop", &exp_n10_clause);

    // N11: `Ext::Sym` injective encoding — `"x-y"` and `"x_y"` must NOT alias to the same Lean binder.
    let fn_sym_alias = {
        let mut b = FnBuilder::new("mut_sym_alias", 32);
        b.arg("sym_buf", DType::Ptr, 0, 8);
        b.arg_tensor("sym_buf", Ext::sym("x-y") - Ext::sym("x_y"));
        b.finish()
    };
    let exp_n11 = export_kernel_lean(&fn_sym_alias, "gfx1250").expect("export sym-alias negative kernel");

    // N12: Negative `ka_range` lower bound must NOT be clamped to `0` (`ka_range(8, -8, -4)` cannot prove `ka_8 ≥ 0`).
    let fn_neg_ka = {
        let mut b = FnBuilder::new("mut_neg_ka", 32);
        b.arg("neg_ka_buf", DType::Ptr, 0, 8);
        b.arg("neg_len", DType::I32, 8, 4);
        b.arg_tensor("neg_ka_buf", Ext::ka(8));
        let mut f = b.finish();
        f.contract.ka_ranges.push((8, -8, -4));
        f
    };
    let exp_n12 = export_kernel_lean(&fn_neg_ka, "gfx1250").expect("export neg-ka negative kernel");

    let final_cases: Vec<(&str, &str, Option<&str>)> = vec![
        ("N1_O1_missing_wait_tensor", &lean_n1, None),
        ("N2_O3_premature_ring_overwrite", &lean_n2, None),
        ("N3_alias_reuse_race", &lean_n3, None),
        ("N4_mode2_msb_war", &lean_n4, None),
        ("N5_undrained_tdm", &lean_n5, None),
        ("N6_bad_cluster_barrier", &lean_n6, None),
        ("N7a_tampered_ledger", &lean_n7a, None),
        ("N7b_sorry_rejected", lean_n7b_sorry, Some("sorryAx")),
        ("N7c_custom_axiom_rejected", lean_n7c_axiom, Some("magic_axiom")),
        (
            "N7d_imported_unreviewed_mod_rejected",
            lean_n7d_imported_unreviewed,
            Some("Lemmas.LifetimeSound"),
        ),
        (
            "N7e_proof_namespace_leak_rejected",
            lean_n7e_proof_leak,
            Some("secretHelper"),
        ),
        ("N8_write_write_race_rejected", lean_n8_ww_race, None),
        ("N9_carry_clobber_rejected", lean_n9_carry_clobber, None),
        ("N10a_empty_asm_rejected", &lean_n10a, None),
        ("N10b_indirect_branch_rejected", &lean_n10b, None),
        ("N10c_bad_barrier_join_rejected", &lean_n10c, None),
        ("N10d_short_wmma_clause_with_nop_rejected", &lean_n10d, None),
        ("N11_sym_ident_collision_rejected", &exp_n11.lean_source, None),
        ("N12_negative_ka_range_rejected", &exp_n12.lean_source, None),
    ];

    // N13: Fail-closed `export_kernel_lean` on `Severity::Error` (`GV-ASSUME-VIOLATED` on `gfx1250`) —
    // violated `b.assume` must be rejected rather than silently downgraded to `.assumeTrusted`.
    {
        let mut b = FnBuilder::new("mut_violated_assume_g1250", 32);
        let c100 = b.c_i32(100);
        let v = b.declare_vars(&[(DType::I32, Opnd::Val(c100))])[0];
        b.assume(v, Ext::c(0), Ext::c(16));
        let f_bad_assume = b.finish();
        let err = export_kernel_lean(&f_bad_assume, "gfx1250")
            .expect_err("violated b.assume on gfx1250 must fail closed in export_kernel_lean");
        assert!(err.contains("GV-ASSUME-VIOLATED"), "expected GV-ASSUME-VIOLATED error, got: {err}");
    }

    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for (tag, src, expected_substr) in final_cases {
            handles.push(s.spawn(move || {
                let res = check_lean_with_env(env, src, tag);
                assert!(
                    res.is_err(),
                    "negative mutation `{tag}` unexpectedly PASSED Lean 4 verification!\nSource:\n{src}"
                );
                if let Some(needle) = expected_substr {
                    let err = res.unwrap_err();
                    assert!(
                        err.contains(needle),
                        "negative mutation `{tag}` failed as expected, but error did not mention `{needle}`:\n{err}"
                    );
                }
            }));
        }
        for h in handles {
            h.join().expect("negative mutation thread panicked");
        }
    });
}
