//! The deferred steady-window stage (`PipeBody::stage_steady`, kernel token `tdmq<N>`): the steady window's tensor stage goes out after WMMA N
//! of sub-step 0 instead of at the window start. Nothing in the verifier trusts the new placement: the tile protocol simulates the produce
//! where it now stands (the version it writes, the slot, its completion by the window's own waits, every read of its bytes), the cluster
//! barrier's alternation is a dataflow over the final statement order, and the tensor-drain bound is computed on the emitted text.
//! These tests pin that down on the real kernels:
//! * the deferred variants compile with every gfx1250 rule on;
//! * the same kernel with the deferred stage DROPPED, or moved PAST the window's end (after its drain and barrier, in flight into the next
//!   window), is rejected by the tile protocol.
use amdgpu_codegen::compile_target;
use amdgpu_dsl::{Function, Op, Stmt};

const BASE: &str = "exp_gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_sp3_wo2_sega";

fn kernel(sfx: &str) -> Function {
    let n = format!("{BASE}{sfx}");
    amdgpu_kernels::registry::kernel_by_name(&n).unwrap_or_else(|| panic!("`{n}` is not registered"))
}

/// The deferred stage's produce regions: `TileProduce .. TileEnd` ranges at the top level of a loop body (no `if` opened inside the loop) that follow a
/// WMMA of the same straight-line run with no barrier / wait in between. (The prologue / carry / tile-0 stages sit inside `if`s; the window-start stage precedes the WMMAs.)
fn deferred_ranges(f: &Function) -> Vec<(usize, usize)> {
    let st = f.stmts();
    let mut out = Vec::new();
    let mut depth_if = 0i32;
    let mut loop_if: Vec<i32> = vec![-1];
    let mut wmma_seen = false;
    let mut i = 0;
    while i < st.len() {
        match &st[i] {
            Stmt::BeginLoop { .. } => {
                wmma_seen = false;
                loop_if.push(depth_if);
            }
            Stmt::EndLoop => {
                wmma_seen = false;
                loop_if.pop();
            }
            Stmt::BeginIf { .. } => depth_if += 1,
            Stmt::EndIf => depth_if -= 1,
            Stmt::Let { op: Op::Wmma { .. }, .. } => wmma_seen = true,
            // (a barrier / a wait closes the run: the window-start stage follows the previous window's drain and barrier)
            Stmt::Barrier | Stmt::BarrierWait { .. } | Stmt::BarrierSignal { .. } | Stmt::WaitTensor { .. } => wmma_seen = false,
            Stmt::TileProduce { .. } if depth_if == *loop_if.last().unwrap() && wmma_seen => {
                let mut j = i;
                while !matches!(st[j], Stmt::TileEnd) {
                    j += 1;
                }
                out.push((i, j));
                i = j;
            }
            _ => {}
        }
        i += 1;
    }
    out
}

fn tile_error(f: &Function) -> String {
    match compile_target(f, "gfx1250") {
        Ok(_) => panic!("the mutated kernel compiled"),
        Err(e) => {
            assert!(e.contains("GV-TILE") || e.contains("GV-PROTO"), "rejected, but not by the tile protocol: {e}");
            e
        }
    }
}

#[test]
fn the_deferred_variants_compile_with_every_rule() {
    for sfx in ["_tdmq22", "_ord3_jit6_tdmq22"] {
        let f = kernel(sfx);
        assert!(!deferred_ranges(&f).is_empty(), "{sfx}: no deferred stage found (the test no longer sees the form)");
        compile_target(&f, "gfx1250").unwrap_or_else(|e| panic!("{sfx}: {e}"));
    }
    // the window-start form has no produce after a WMMA at a loop body's top level
    assert!(deferred_ranges(&kernel("")).is_empty(), "the base kernel unexpectedly has a deferred stage");
}

#[test]
fn a_dropped_deferred_stage_is_rejected() {
    let f = kernel("_tdmq22");
    let rs = deferred_ranges(&f);
    let mut flat: Vec<Stmt> = Vec::new();
    for (i, s) in f.stmts().iter().enumerate() {
        if !rs.iter().any(|&(a, b)| i >= a && i <= b) {
            flat.push(s.clone());
        }
    }
    let mut g = f.clone();
    g.set_stmts(flat);
    let e = tile_error(&g);
    assert!(e.contains("GV-TILE-STALE") || e.contains("STALE"), "{e}");
}

#[test]
fn a_deferred_stage_past_the_windows_drain_is_rejected() {
    // move every deferred produce to the end of its loop body: after the window's tensor drain and barrier, still in flight when the next
    // window reads the slot
    let f = kernel("_tdmq22");
    let rs = deferred_ranges(&f);
    let st = f.stmts();
    let mut flat: Vec<Stmt> = Vec::new();
    let mut held: Vec<Stmt> = Vec::new();
    let mut depth = 0i32;
    let mut hold_depth = -1i32;
    for (i, s) in st.iter().enumerate() {
        if rs.iter().any(|&(a, b)| i >= a && i <= b) {
            if hold_depth < 0 {
                hold_depth = depth;
            }
            held.push(s.clone());
            continue;
        }
        match s {
            Stmt::BeginLoop { .. } => depth += 1,
            Stmt::EndLoop => {
                if depth == hold_depth && !held.is_empty() {
                    flat.append(&mut held);
                    hold_depth = -1;
                }
                depth -= 1;
            }
            _ => {}
        }
        flat.push(s.clone());
    }
    assert!(held.is_empty(), "a deferred stage outside a loop");
    let mut g = f.clone();
    g.set_stmts(flat);
    tile_error(&g);
}
