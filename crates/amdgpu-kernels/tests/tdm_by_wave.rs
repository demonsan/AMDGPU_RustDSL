//! `FnBuilder::tensor_load_by_wave`: one tensor load per wave, its operand chosen by a wave-uniform selector (the vendor's issue shape: wave 0
//! A, wave 1 B, wave 2 the A scales, wave 3 the B scales - four tensor queues in parallel instead of two loads back to back per wave).
//! The IR is the per-wave `if sel == k` chain, so the verifier reasons per wave (which tile / slot / version each wave's load produces, the
//! descriptor bounds of every arm, each wave's own tensor counter); the `tdmsel` lowering token if-converts the chain into descriptor word
//! selects (`s_cmp_eq_u32` + `s_cselect_b32`) and ONE `tensor_load_to_lds`.
//! * the legal kernel compiles with and without the token (the token: one tensor load, selects, no branch);
//! * mutations: a wave producing another wave's tile (one tile never produced), a missing landing wait, an arm out of its tensor, an arm
//!   writing another tile's LDS bytes, two arms of different cache policy (not if-converted: branches) - each rejected / handled.

use amdgpu_dsl::{DType, Ext, FnBuilder, Function, Op, Opnd, TdmArm, TdmCpol, TensorTile};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Case {
    Legal,
    /// wave 3 issues wave 2's load (tile `t2` again, same descriptor): `t3` is never produced, its readers find stale bytes
    DupTile,
    /// no `wait_tensor(0)` before the barrier: the readers read bytes a load may still be writing
    NoWait,
    /// arm 1 starts past the end of its tensor
    OutOfTensor,
    /// arm 1 lands at tile `t0`'s LDS bytes while it declares `t1`
    WrongLds,
    /// arm 2 with another cache policy: the chain is not if-converted (still legal: branches)
    MixedCpol,
}

const WAVES: i32 = 4;

fn kernel(c: Case, token: bool) -> Function {
    let mut b = FnBuilder::new("tdm_by_wave", 32 * WAVES as u32);
    b.arg("src", DType::Ptr, 0, 8);
    b.arg("dst", DType::Ptr, 8, 8);
    b.arg_tensor("src", Ext::c(4 * 512));
    b.arg_tensor("dst", Ext::c(1 << 16));
    b.lds(4096);
    for k in 0..WAVES {
        b.lds_tile(&format!("t{k}"), (k * 512) as i64, 512);
    }
    if token {
        b.lower_opts(&["tdmsel"]);
    }
    let ps = b.let_(Op::KernargPtr { offset: 0 });
    let pd = b.let_(Op::KernargPtr { offset: 8 });
    let tid = b.let_(Op::WorkitemId);
    let w5 = b.let_(Op::LshrI32(Opnd::Val(tid), Opnd::I32(5)));
    let wid = b.let_(Op::ReadFirstLane(Opnd::Val(w5)));
    // 16 x 8 f32 = 512 bytes per tile; tile k = rows 8 k .. 8 k + 7 of a 16-wide tensor
    let tile = TensorTile { data_size: 4, tensor_dim: [Opnd::I32(16), Opnd::I32(8)], stride0: Opnd::I32(16), tile: [16, 8], pad: None, wg_mask: 0 };
    let mut arms: Vec<TdmArm> = Vec::new();
    for k in 0..WAVES {
        let goff = if c == Case::OutOfTensor && k == 1 { 4 * 512 } else { k * 512 };
        let lds = if c == Case::WrongLds && k == 1 { 0 } else { k * 512 };
        let (g0, g1) = b.tensor_desc_2d(&tile, Opnd::Val(ps), Opnd::I32(goff), Opnd::I32(lds));
        let arm = TdmArm { tile: format!("t{k}"), slot: Opnd::I32(0), version: Opnd::I32(0), g0: Opnd::Val(g0), g1: Opnd::Val(g1) };
        if c == Case::DupTile && k == 3 {
            let prev = arms[2].clone();
            arms.push(prev);
        } else {
            arms.push(arm);
        }
    }
    if c == Case::MixedCpol {
        // two policies: built by hand (the builder takes one); the chain then holds arms of different policies
        let conds: Vec<_> = (0..WAVES - 1).map(|k| b.cmp(amdgpu_dsl::CmpPred::Eq, amdgpu_dsl::CmpTy::I32, Opnd::Val(wid), Opnd::I32(k))).collect();
        for k in 0..WAVES as usize {
            if k + 1 < WAVES as usize {
                b.begin_if(Opnd::Val(conds[k]));
            }
            let a = &arms[k];
            b.tile_produce(&a.tile, a.slot, a.version);
            let cp = if k == 2 { TdmCpol { th: 1, scope: 0, nv: false } } else { TdmCpol::default() };
            b.tensor_load_to_lds(a.g0, a.g1, None, cp);
            b.tile_end();
            if k + 1 < WAVES as usize {
                b.else_();
            }
        }
        for _ in 0..WAVES - 1 {
            b.end_if();
        }
    } else {
        b.tensor_load_by_wave(Opnd::Val(wid), &arms, TdmCpol::default());
    }
    if c != Case::NoWait {
        b.wait_tensor(0);
    }
    b.barrier();
    // every wave reads one dword of every tile and stores it
    let lane = b.let_(Op::AndI32(Opnd::Val(tid), Opnd::I32(31)));
    let l4 = b.let_(Op::ShlI32(Opnd::Val(lane), Opnd::I32(2)));
    for k in 0..WAVES {
        let a = b.let_(Op::AddI32(Opnd::Val(l4), Opnd::I32(k * 512)));
        b.tile_consume(&format!("t{k}"), Opnd::I32(0), Opnd::I32(0));
        let v = b.let_(Op::LoadLdsB32 { addr: Opnd::Val(a) });
        b.tile_end();
        let o = b.let_(Op::ShlI32(Opnd::Val(tid), Opnd::I32(4)));
        let o2 = b.let_(Op::AddI32(Opnd::Val(o), Opnd::I32(k * 4)));
        let p = b.let_(Op::PtrAdd { base: Opnd::Val(pd), byte_off: Opnd::Val(o2) });
        b.store_global(p, 0, v, amdgpu_dsl::MemTy::B32, false);
    }
    b.finish()
}

fn compile(c: Case, token: bool) -> Result<String, String> {
    amdgpu_codegen::compile_target(&kernel(c, token), "gfx1250").map(|x| x.asm)
}

fn count(asm: &str, mn: &str) -> usize {
    asm.lines().filter(|l| l.trim_start().starts_with(mn)).count()
}

#[test]
fn one_load_per_wave_compiles_with_and_without_the_select_lowering() {
    let br = compile(Case::Legal, false).unwrap_or_else(|e| panic!("branches: {e}"));
    assert_eq!(count(&br, "tensor_load_to_lds"), WAVES as usize, "{br}");
    let sel = compile(Case::Legal, true).unwrap_or_else(|e| panic!("tdmsel: {e}"));
    assert_eq!(count(&sel, "tensor_load_to_lds"), 1, "{sel}");
    assert!(count(&sel, "s_cselect_b32") >= 1 && count(&sel, "s_cmp_eq_u32") == (WAVES - 1) as usize, "{sel}");
    // no branch around the load: the only branches left (if any) are not between the compares and the load
    let lines: Vec<&str> = sel.lines().map(|l| l.trim()).collect();
    let ld = lines.iter().position(|l| l.starts_with("tensor_load_to_lds")).unwrap();
    let first_cmp = lines.iter().position(|l| l.starts_with("s_cmp_eq_u32")).unwrap();
    assert!(first_cmp < ld && !lines[first_cmp..ld].iter().any(|l| l.starts_with("s_cbranch") || l.starts_with("s_branch")), "{sel}");
}

#[test]
fn a_wave_loading_another_waves_tile_is_rejected() {
    for token in [false, true] {
        let e = compile(Case::DupTile, token).err().expect("compiled");
        assert!(e.contains("GV-TILE"), "{e}");
    }
}

#[test]
fn a_missing_landing_wait_is_rejected() {
    for token in [false, true] {
        let e = compile(Case::NoWait, token).err().expect("compiled");
        assert!(e.contains("GV-TILE") || e.contains("GV-PROTO"), "{e}");
    }
}

#[test]
fn an_arm_out_of_its_tensor_is_rejected() {
    let e = compile(Case::OutOfTensor, true).err().expect("compiled");
    assert!(e.contains("GV-GLB-OOB") || e.contains("GV-TDM"), "{e}");
}

#[test]
fn an_arm_writing_another_tiles_bytes_is_rejected() {
    let e = compile(Case::WrongLds, true).err().expect("compiled");
    assert!(e.contains("GV-1250-TDM-DESC") || e.contains("GV-TILE") || e.contains("GV-PROTO"), "{e}");
}

#[test]
fn arms_of_different_cache_policies_stay_branches() {
    let asm = compile(Case::MixedCpol, true).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(count(&asm, "tensor_load_to_lds"), WAVES as usize, "{asm}");
}

/// The K-loop shape of the vendor-ordered stage: the A role (waves 0, 1) and the B role (waves 2, 3) split by a wave-divergent `if`;
/// inside each role ONE tensor load per wave, chosen by the wave's index within the role (`tensor_load_by_wave`): wave 0 the A tile,
/// wave 1 the A scales, wave 2 the B tile, wave 3 the B scales. Two-slot rings, the next stage issued while the current slot is read.
#[derive(Clone, Copy, PartialEq, Eq)]
enum LoopCase {
    Legal,
    /// no barrier between the reads of a slot and the next issue into it: a later stage overwrites bytes another wave still reads
    NoBarrier,
    /// the B role's second wave issues the B tile again (the B scales never land)
    DupInRole,
}

fn loop_kernel(c: LoopCase, token: bool) -> Function {
    let mut b = FnBuilder::new("tdm_by_wave_loop", 128);
    b.arg("src", DType::Ptr, 0, 8);
    b.arg("dst", DType::Ptr, 8, 8);
    b.arg_tensor("src", Ext::c(4 * 512));
    b.arg_tensor("dst", Ext::c(1 << 16));
    b.lds(8192);
    let names = ["A", "SA", "B", "SB"];
    for (k, n) in names.iter().enumerate() {
        b.lds_ring(n, (k * 1024) as i64, 512, 2);
    }
    if token {
        b.lower_opts(&["tdmsel"]);
    }
    let ps = b.let_(Op::KernargPtr { offset: 0 });
    let pd = b.let_(Op::KernargPtr { offset: 8 });
    let tid = b.let_(Op::WorkitemId);
    let w5 = b.let_(Op::LshrI32(Opnd::Val(tid), Opnd::I32(5)));
    let wid = b.let_(Op::ReadFirstLane(Opnd::Val(w5)));
    let role_b = b.cmp(amdgpu_dsl::CmpPred::Ge, amdgpu_dsl::CmpTy::I32, Opnd::Val(wid), Opnd::I32(2));
    let win = b.let_(Op::AndI32(Opnd::Val(wid), Opnd::I32(1)));
    let tile = TensorTile { data_size: 4, tensor_dim: [Opnd::I32(16), Opnd::I32(8)], stride0: Opnd::I32(16), tile: [16, 8], pad: None, wg_mask: 0 };
    // the stage of slot `s` (version `v`) by every wave: one load each
    let stage = |b: &mut FnBuilder, s: Opnd, v: Opnd| {
        let sl = b.let_(Op::ShlI32(s, Opnd::I32(9)));
        let mut arms_for = |b: &mut FnBuilder, ks: [usize; 2]| -> Vec<TdmArm> {
            ks.iter()
                .map(|&k| {
                    let lds = b.let_(Op::AddI32(Opnd::Val(sl), Opnd::I32((k * 1024) as i32)));
                    let (g0, g1) = b.tensor_desc_2d(&tile, Opnd::Val(ps), Opnd::I32((k * 512) as i32), Opnd::Val(lds));
                    TdmArm { tile: names[k].to_string(), slot: s, version: v, g0: Opnd::Val(g0), g1: Opnd::Val(g1) }
                })
                .collect()
        };
        b.begin_if(Opnd::Val(role_b));
        let mut ab = arms_for(b, [2, 3]);
        if c == LoopCase::DupInRole {
            ab[1] = ab[0].clone();
        }
        b.tensor_load_by_wave(Opnd::Val(win), &ab, TdmCpol::default());
        b.else_();
        let aa = arms_for(b, [0, 1]);
        b.tensor_load_by_wave(Opnd::Val(win), &aa, TdmCpol::default());
        b.end_if();
    };
    stage(&mut b, Opnd::I32(0), Opnd::I32(0));
    b.wait_tensor(0);
    b.barrier();
    let lane = b.let_(Op::AndI32(Opnd::Val(tid), Opnd::I32(31)));
    let l4 = b.let_(Op::ShlI32(Opnd::Val(lane), Opnd::I32(2)));
    let vars = b.begin_loop(&[(DType::I32, Opnd::I32(0))]);
    let it = Opnd::Var(vars[0]);
    let nx = b.add_i32(it, Opnd::I32(1));
    let cur = b.let_(Op::AndI32(it, Opnd::I32(1)));
    let nxt = b.let_(Op::AndI32(Opnd::Val(nx), Opnd::I32(1)));
    // the next stage into the other slot, while this one is read
    stage(&mut b, Opnd::Val(nxt), Opnd::Val(nx));
    let cs = b.let_(Op::ShlI32(Opnd::Val(cur), Opnd::I32(9)));
    for (k, n) in names.iter().enumerate() {
        let a0 = b.let_(Op::AddI32(Opnd::Val(cs), Opnd::Val(l4)));
        let a = b.let_(Op::AddI32(Opnd::Val(a0), Opnd::I32((k * 1024) as i32)));
        b.tile_consume(n, Opnd::Val(cur), it);
        let v = b.let_(Op::LoadLdsB32 { addr: Opnd::Val(a) });
        b.tile_end();
        let o = b.let_(Op::ShlI32(Opnd::Val(tid), Opnd::I32(4)));
        let o2 = b.let_(Op::AddI32(Opnd::Val(o), Opnd::I32((k * 4) as i32)));
        let p = b.let_(Op::PtrAdd { base: Opnd::Val(pd), byte_off: Opnd::Val(o2) });
        b.store_global(p, 0, v, amdgpu_dsl::MemTy::B32, false);
    }
    b.wait_lds(0);
    b.wait_tensor(0);
    if c != LoopCase::NoBarrier {
        b.barrier();
    }
    b.set_var(vars[0], nx);
    let done = b.cmp(amdgpu_dsl::CmpPred::Ge, amdgpu_dsl::CmpTy::I32, nx, Opnd::I32(4));
    b.break_if(done);
    b.end_loop();
    b.finish()
}

fn compile_loop(c: LoopCase, token: bool) -> Result<String, String> {
    amdgpu_codegen::compile_target(&loop_kernel(c, token), "gfx1250").map(|x| x.asm)
}

#[test]
fn one_load_per_wave_inside_a_loop_and_a_role_split_is_proved() {
    let br = compile_loop(LoopCase::Legal, false).unwrap_or_else(|e| panic!("branches: {e}"));
    let sel = compile_loop(LoopCase::Legal, true).unwrap_or_else(|e| panic!("tdmsel: {e}"));
    // two role arms x (prologue + loop) issue sites: with the select lowering one load per role arm and site
    assert_eq!(count(&sel, "tensor_load_to_lds"), 4, "{sel}");
    assert_eq!(count(&br, "tensor_load_to_lds"), 8, "{br}");
}

#[test]
fn a_loop_without_the_barrier_before_the_next_issue_is_rejected() {
    for token in [false, true] {
        let e = compile_loop(LoopCase::NoBarrier, token).err().expect("compiled");
        assert!(e.contains("GV-TILE") || e.contains("GV-PROTO"), "{e}");
    }
}

#[test]
fn a_role_wave_issuing_its_partners_operand_is_rejected() {
    for token in [false, true] {
        let e = compile_loop(LoopCase::DupInRole, token).err().expect("compiled");
        assert!(e.contains("GV-TILE") || e.contains("GV-1250-TDM-DESC"), "{e}");
    }
}
/// Multicast arms in a 4-workgroup cluster: every arm a row multicast (mask `3 << (2 y)`, the workgroups with the same y) whose request
/// must be the same in the whole row. `per_x_arm`: arm 2's request depends on the workgroup's x - the partners named by its mask would
/// issue different requests for wave 2's operand (the rendezvous never completes).
fn mcast_kernel(per_x_arm: Option<usize>, token: bool) -> Function {
    let mut b = FnBuilder::new("tdm_by_wave_mcast", 32 * WAVES as u32);
    b.arg("src", DType::Ptr, 0, 8);
    b.arg_tensor("src", Ext::c(1 << 20));
    b.lds(4 * 2048);
    for k in 0..WAVES {
        b.lds_tile(&format!("t{k}"), (k * 2048) as i64, 2048);
    }
    if token {
        b.lower_opts(&["tdmsel"]);
    }
    let ps = b.let_(Op::KernargPtr { offset: 0 });
    let tid = b.let_(Op::WorkitemId);
    let w5 = b.let_(Op::LshrI32(Opnd::Val(tid), Opnd::I32(5)));
    let wid = b.let_(Op::ReadFirstLane(Opnd::Val(w5)));
    let t6 = b.let_(Op::ReadTtmp { idx: 6 });
    let wx = b.let_(Op::AndI32(Opnd::Val(t6), Opnd::I32(15)));
    let t4 = b.let_(Op::LshrI32(Opnd::Val(t6), Opnd::I32(4)));
    let wy = b.let_(Op::AndI32(Opnd::Val(t4), Opnd::I32(15)));
    let sh = b.let_(Op::MulI32(Opnd::Val(wy), Opnd::I32(2)));
    let bits = b.let_(Op::ShlI32(Opnd::I32(3), Opnd::Val(sh)));
    let mask = b.let_(Op::AndI32(Opnd::Val(bits), Opnd::I32(0xffff)));
    let tile = TensorTile { data_size: 4, tensor_dim: [Opnd::I32(512), Opnd::I32(1)], stride0: Opnd::I32(512), tile: [512, 1], pad: None, wg_mask: 0 };
    let mut arms: Vec<TdmArm> = Vec::new();
    for k in 0..WAVES {
        // the row's own tile k (a function of y and the arm), or - the mutation - a per-x tile for one arm
        let axis = if per_x_arm == Some(k as usize) { wx } else { wy };
        let r = b.let_(Op::ShlI32(Opnd::Val(axis), Opnd::I32(13)));
        let off = b.let_(Op::AddI32(Opnd::Val(r), Opnd::I32(k * 2048)));
        let (g0, g1) = b.tensor_desc_2d_m(&tile, Opnd::Val(ps), Opnd::Val(off), Opnd::I32(k * 2048), Some(Opnd::Val(mask)));
        arms.push(TdmArm { tile: format!("t{k}"), slot: Opnd::I32(0), version: Opnd::I32(0), g0: Opnd::Val(g0), g1: Opnd::Val(g1) });
    }
    b.tensor_load_by_wave(Opnd::Val(wid), &arms, TdmCpol::default());
    b.wait_tensor(0);
    b.barrier();
    let mut f = b.finish();
    f.kd.push(("cluster_dims".into(), 4));
    f
}

#[test]
fn row_multicast_arms_with_the_rows_own_requests_compile() {
    for token in [false, true] {
        amdgpu_codegen::compile_target(&mcast_kernel(None, token), "gfx1250").unwrap_or_else(|e| panic!("tdmsel {token}: {e}"));
    }
}

#[test]
fn an_arm_whose_multicast_request_differs_across_partners_is_rejected() {
    for token in [false, true] {
        let e = amdgpu_codegen::compile_target(&mcast_kernel(Some(2), token), "gfx1250").err().expect("compiled");
        assert!(e.contains("GV-1250-MCAST-REQ"), "{e}");
    }
    // the rule names the arm: the finding is about wave 2's load only
    let v = amdgpu_codegen::gpu_verify_1250::verify_ir(&mcast_kernel(Some(2), false));
    assert_eq!(v.iter().filter(|x| x.rule == "GV-1250-MCAST-REQ").count(), 1, "{v:?}");
}

/// The `_op1` miscompile (2026-11-25): descriptors used by TWO chains (so their tuples are built) whose group-1 word 0 is a computed value
/// (`constant fields + mask`, a single-use word the tuple build writes straight into the tuple slot). The select lowering re-read that
/// word's original register - which nothing writes any more - and the hardware read whatever the allocator put there (a launch input):
/// strict-clean IR, wrong results. Fixed (a built tuple is read from its own registers; a skipped one from words snapshotted at its
/// definition) and caught independently by the MIR check (MIR-UNDEF-READ: a read of a register nothing writes).
fn shared_desc_kernel(token: bool) -> Function {
    let mut b = FnBuilder::new("tdm_by_wave_shared", 32 * WAVES as u32);
    b.arg("src", DType::Ptr, 0, 8);
    b.arg("dst", DType::Ptr, 8, 8);
    b.arg("m", DType::I32, 16, 4);
    b.arg_tensor("src", Ext::c(4 * 512));
    b.arg_tensor("dst", Ext::c(1 << 16));
    b.lds(4096);
    for k in 0..WAVES {
        b.lds_tile(&format!("t{k}"), (k * 512) as i64, 512);
    }
    if token {
        b.lower_opts(&["tdmsel"]);
    }
    let ps = b.let_(Op::KernargPtr { offset: 0 });
    let pd = b.let_(Op::KernargPtr { offset: 8 });
    let km = b.let_(Op::KernargI32 { offset: 16 });
    // a computed mask that is provably zero (no cluster): the word is `constant fields + mask`, a computed value
    let mask = b.let_(Op::AndI32(Opnd::Val(km), Opnd::I32(0)));
    let tid = b.let_(Op::WorkitemId);
    let w5 = b.let_(Op::LshrI32(Opnd::Val(tid), Opnd::I32(5)));
    let wid = b.let_(Op::ReadFirstLane(Opnd::Val(w5)));
    let lane = b.let_(Op::AndI32(Opnd::Val(tid), Opnd::I32(31)));
    let l4 = b.let_(Op::ShlI32(Opnd::Val(lane), Opnd::I32(2)));
    let mut descs = Vec::new();
    for k in 0..WAVES {
        // tile k and the scales: two shapes, so group 1 differs between the arms (data size, dims, stride)
        let tile = if k % 2 == 0 {
            TensorTile { data_size: 4, tensor_dim: [Opnd::I32(16), Opnd::I32(8)], stride0: Opnd::I32(16), tile: [16, 8], pad: None, wg_mask: 0 }
        } else {
            TensorTile { data_size: 2, tensor_dim: [Opnd::I32(32), Opnd::I32(8)], stride0: Opnd::I32(32), tile: [32, 8], pad: None, wg_mask: 0 }
        };
        let (g0, g1) = b.tensor_desc_2d_m(&tile, Opnd::Val(ps), Opnd::I32(k * 512), Opnd::I32(k * 512), Some(Opnd::Val(mask)));
        descs.push((g0, g1));
    }
    for round in 0..2i32 {
        let arms: Vec<TdmArm> = descs.iter().enumerate().map(|(k, &(g0, g1))| TdmArm { tile: format!("t{k}"), slot: Opnd::I32(0), version: Opnd::I32(round), g0: Opnd::Val(g0), g1: Opnd::Val(g1) }).collect();
        b.tensor_load_by_wave(Opnd::Val(wid), &arms, TdmCpol::default());
        b.wait_tensor(0);
        b.barrier();
        for k in 0..WAVES {
            let a = b.let_(Op::AddI32(Opnd::Val(l4), Opnd::I32(k * 512)));
            b.tile_consume(&format!("t{k}"), Opnd::I32(0), Opnd::I32(round));
            let v = b.let_(Op::LoadLdsB32 { addr: Opnd::Val(a) });
            b.tile_end();
            let o = b.let_(Op::ShlI32(Opnd::Val(tid), Opnd::I32(5)));
            let o2 = b.let_(Op::AddI32(Opnd::Val(o), Opnd::I32(round * 16 + k * 4)));
            let p = b.let_(Op::PtrAdd { base: Opnd::Val(pd), byte_off: Opnd::Val(o2) });
            b.store_global(p, 0, v, amdgpu_dsl::MemTy::B32, false);
        }
        b.wait_lds(0);
        b.barrier();
    }
    b.finish()
}

#[test]
fn shared_descriptors_with_a_computed_word_select_their_own_registers() {
    for token in [false, true] {
        let asm = amdgpu_codegen::compile_target(&shared_desc_kernel(token), "gfx1250").unwrap_or_else(|e| panic!("tdmsel {token}: {e}")).asm;
        let loads = count(&asm, "tensor_load_to_lds");
        assert_eq!(loads, if token { 2 } else { 2 * WAVES as usize }, "{asm}");
    }
}
