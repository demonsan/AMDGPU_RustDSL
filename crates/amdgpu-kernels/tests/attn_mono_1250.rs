//! Integration tests for `dsv41_attn_mono_g1250*` and `dsv41_attn_mono.graph.json`.

#![forbid(unsafe_code)]

use amdgpu_dsl::{Function, Op, Opnd, Stmt, SysValOp, ValueId};
use amdgpu_graph::opgraph::{roofline, skeleton, Budget, Cut, Graph, KernelCut, Store, SyncTier, Val};

#[test]
fn dsv41_attn_mono_graph_roofline_and_skeleton_stay_synchronized() {
    let raw = include_str!("../src/mono/dsv41_attn_mono.graph.json");
    let g = Graph::from_json_str(raw).expect("valid mono graph");
    assert_eq!(Graph::from_json_str(&g.to_json_string()).unwrap(), g, "mono graph roundtrips");

    let all: Vec<String> = g.nodes.iter().map(|n| n.id.clone()).collect();
    let cut = Cut { kernels: vec![KernelCut { name: "dsv41_attn_mono_g1250".into(), nodes: all.clone() }] };
    let budget = Budget::for_graph(&g);
    assert_eq!((budget.vgprs, budget.agprs, budget.lds_bytes), (256, 0, 320 * 1024));
    let cr = g.evaluate_cut(&cut, budget).expect("mono cut fits 16-wave gfx1250 budget");
    assert_eq!(cr.cut_edges.len(), 0);

    let rates = roofline::HwRates::gfx1250_calibrated();
    let slow_rates = rates.at_clock_ghz(1.98);
    for m in [36, 72, 96, 128] {
        let roof = g.evaluate_mono_roofline(Some(m), rates).unwrap();
        let roof_slow = g.evaluate_mono_roofline(Some(m), slow_rates).unwrap();
        assert_eq!(roof.total_weight_bytes_unique, 130_695_904);
        assert_eq!(roof.total_ext_read_bytes, m as u64 * (51_296 + 128 + 8 + 640 * (4 + 1024)));
        assert_eq!(roof.total_weight_bytes_fetched, roof.total_weight_bytes_unique, "1.0x weight read at M={m}");
        assert!(!roof.l2_spills_to_hbm, "hot RW live L2 intermediates stay inside cap at M={m}");
        assert!(roof.warnings.is_empty(), "unexpected warnings at M={m}: {:?}", roof.warnings);
        assert!(roof.sync_windows.iter().all(|w| w.hoisted_weight_bytes <= roofline::MAX_SYNC_HOIST_BYTES));
        assert_eq!(roof.t_sol_calibrated_ns, roof_slow.t_sol_calibrated_ns, "MCLK HBM SOL invariant at M={m}");
        assert!(roof_slow.t_freq_aware_sol_ns > roof.t_freq_aware_sol_ns, "throttled SCLK raises composite SOL at M={m}");
    }

    use SyncTier::{FullChipGlobal as Full, HalfChipLocal as Half};
    let roof96 = g.evaluate_mono_roofline(Some(96), rates).unwrap();
    assert_eq!(roof96.sync_windows.iter().map(|w| w.tier).collect::<Vec<_>>(), [Full, Full, Half, Half, Half, Full]);
    let mcast_names: Vec<_> = g.edges.iter().filter(|e| matches!(e.store, Store::ClusterMcast(_))).map(|e| e.name.as_str()).collect();
    assert_eq!(mcast_names, ["qr_mxfp8", "qr_scale", "q_roped", "y_woa_mxfp8", "y_woa_scale"]);

    let mut bad = g.clone();
    bad.nodes.iter_mut().find(|n| n.id == "wo_b_split").unwrap().params = vec![
        ("bm".into(), Val::Int(32)),
        ("n".into(), Val::Int(5120)),
        ("k".into(), Val::Int(8192)),
        ("cluster_m".into(), Val::Int(1)),
    ];
    let bad_roof = bad.evaluate_mono_roofline(Some(96), rates).unwrap();
    assert!(bad_roof.warnings.iter().any(|w| w.contains("3x weight re-read")), "{:?}", bad_roof.warnings);

    for w in [1, 2, 4, 8] {
        let mut bad_c = g.clone();
        bad_c.attrs.retain(|(k, _)| k != "cluster_x");
        bad_c.attrs.push(("cluster_x".into(), Val::Int(w)));
        assert!(bad_c.validate().is_err(), "cluster_x={w} must be rejected");
    }

    let kc = roofline::emit_kloop_contract_json(&g, &[(36, 0.20), (72, 0.35), (96, 0.25), (128, 0.20)], 0.90).unwrap();
    assert!(
        kc.contains("\"schema\": \"kloop.intake_contract/1\"")
            && kc.contains("\"name\": \"m128\"")
            && kc.contains("\"freq_sol_us\":")
    );
    let kc_slow = roofline::emit_kloop_contract_json_at_clk(&g, &[(128, 1.0)], 0.90, 1.98).unwrap();
    assert!(kc_slow.contains("\"eval_clk_ghz\": 1.98"));

    let reg = amdgpu_kernels::stage_registry::registry();
    for n in &g.nodes {
        let d = reg.iter().find(|d| d.key == n.stage).expect("registered stage");
        assert_eq!(n.prim.code(), format!("{:?}", d.prim));
    }
    let refs: Vec<&str> = all.iter().map(|s| s.as_str()).collect();
    let skel = skeleton::generate(&g, "dsv41_attn_mono_g1250", &refs, "dsv41_attn_mono.graph.json", reg).unwrap();
    let shipped = include_str!("../src/mono/skeleton_dsv41_attn_mono.rs");
    assert_eq!(skel.trim_end(), shipped.replace("\r\n", "\n").trim_end());
}

const WOA_EXPERIMENTS: [&str; 6] = ["route", "aid", "gl2", "aid_gl2", "s5", "aid_s5"];
const HW_EXPERIMENTS: [&str; 6] = ["route_hw", "aid_hw", "woa_w_hw", "wqb_w_hw", "wob_w_hw", "pv_hi_hw"];

#[test]
fn mono_experiments_require_exact_bm128_w16_names() {
    let experiments = WOA_EXPERIMENTS.into_iter().chain(HW_EXPERIMENTS).chain(["kcluster", "joint_hw", "joint_qy_hw"]);
    let refused = |name: &str| {
        assert!(amdgpu_kernels::mono::by_name(name).is_none(), "{name}");
        if name.contains("_hw") || name.contains("_joint") {
            assert!(amdgpu_kernels::kernel_by_name(name).is_none(), "{name}");
            assert!(!amdgpu_kernels::gfx1250_kernel_names().contains(&name), "{name}");
        }
    };
    refused("dsv41_attn_mono_g1250_bm128_hw");
    for suffix in ["joint", "joint_qy", "joint_hw_reverse", "joint_hw_local", "joint_hw_remote",
        "joint_qy_hw_local", "joint_qy_hw_remote", "joint_qy_hw_reverse", "joint_hw_qy"] {
        refused(&format!("dsv41_attn_mono_g1250_bm128_{suffix}"));
    }
    for mode in ["joint_hw", "joint_qy_hw"] {
        let name = format!("dsv41_attn_mono_g1250_bm128_{mode}");
        assert!(!amdgpu_kernels::gfx1250_kernel_names().contains(&name.as_str()));
        assert!(!amdgpu_kernels::kernel_names().contains(&name.as_str()));
    }
    for suffix in ["pv_hi", "pv_hi_hw_local", "pv_hi_hw_remote", "pv_hi_hw_identity"] {
        refused(&format!("dsv41_attn_mono_g1250_bm128_{suffix}"));
    }
    for projection in ["woa", "wqb", "wob"] {
        for suffix in ["w", "hw", "w_hw_remote", "w_hw_local"] {
            refused(&format!("dsv41_attn_mono_g1250_bm128_{projection}_{suffix}"));
        }
    }
    for mode in experiments.clone() {
        for bucket in ["", "_bm16", "_bm48", "_bm80", "_bm96"] {
            refused(&format!("dsv41_attn_mono_g1250{bucket}_{mode}"));
        }
        // In particular, _aid_hw_reverse is a host setting, not a kernel.
        for extra in experiments.clone().chain(["w8", "stamps", "nopf", "w8_gl2", "w8_nopf_stamps", "reverse"]) {
            for suffix in [format!("{mode}_{extra}"), format!("{extra}_{mode}")] {
                if !WOA_EXPERIMENTS.contains(&suffix.as_str()) {
                    refused(&format!("dsv41_attn_mono_g1250_bm128_{suffix}"));
                }
            }
        }
    }
}

type Defs<'a> = std::collections::HashMap<ValueId, &'a Op>;

fn function_defs(f: &Function) -> Defs<'_> {
    f.stmts().iter().filter_map(|s| match s {
        Stmt::Let { dst, op } => Some((*dst, op)),
        _ => None,
    }).collect()
}

// Follow each load's descriptor back to the ABI, independent of instruction scheduling.
fn check_woa_streams(f: &Function, defs: &Defs<'_>, expected_shifts: usize, gl2: bool) {
    use amdgpu_stage::g1250_attn_mono::{COLD_NT, RW_DEV};

    let mut control = None;
    let (mut w, mut sw, mut shifts) = (0, 0, 0);
    for stmt in f.stmts() {
        let Stmt::Let { dst, op } = stmt else { continue };
        match op {
            Op::WorkgroupIdX | Op::WorkgroupIdY | Op::WorkgroupIdZ => panic!("{}: noncluster raster", f.name),
            Op::KernargI32 { offset: 284 } => assert!(control.replace(*dst).is_none(), "duplicate control read"),
            Op::LshrI32(Opnd::Val(v), _) if Some(*v) == control => shifts += 1,
            Op::PtrAdd { byte_off: Opnd::I32(off), .. } if *off == 89 * 1024 * 1024 + 4096 => {
                panic!("{}: obsolete routing table", f.name);
            }
            Op::BufferLoadN { rsrc: Opnd::Val(r), cache, .. } => {
                let Op::BufferRsrc { base: Opnd::Val(p), num_records } = defs[r] else { continue };
                match defs[p] {
                    Op::KernargPtr { offset: 168 | 176 } => {
                        assert_eq!(*cache, if gl2 { RW_DEV } else { COLD_NT });
                        match *num_records {
                            33_554_432 => w += 1,
                            32_768 => sw += 1,
                            _ => panic!("{}: unexpected WoA descriptor", f.name),
                        }
                    }
                    Op::KernargPtr { offset: 64 | 72 | 88 | 96 | 184 | 192 } => assert_eq!(*cache, COLD_NT),
                    _ => {}
                }
            }
            _ => {}
        }
    }
    assert_eq!((w, sw, control.is_some()), (16, 4, expected_shifts != 0), "{}", f.name);
    assert_eq!(shifts, expected_shifts, "{}", f.name);
}

const ARRIVAL: [&str; 9] = ["release", "barrier", "cluster", "atomic", "atomic", "atomic", "cluster", "barrier", "acquire"];

// Scheduling must not add metadata loads, hardware reads, atomics or synchronization.
fn mono_protocol(stmts: &[Stmt]) -> Vec<&'static str> {
    stmts.iter().filter_map(|s| Some(match s {
        Stmt::Let { op: Op::ReadTtmp { .. }, .. } => "ttmp",
        Stmt::Let { op: Op::BufferLoadN { .. }, .. } => "load",
        Stmt::Let { op: Op::BufferAtomicRet { .. }, .. } | Stmt::BufferAtomicNoRet { .. } => "atomic",
        Stmt::BufferStoreN { .. } => "store",
        Stmt::TensorLoadToLds { .. } => "tdm",
        Stmt::Assume { .. } => "assume",
        Stmt::FenceRelease { wb: false } => "release",
        Stmt::FenceAcquire { inv: false } => "acquire",
        Stmt::FenceRelease { wb: true } => "release_wb",
        Stmt::FenceAcquire { inv: true } => "acquire_inv",
        Stmt::Barrier => "barrier",
        Stmt::ClusterBarrier => "cluster",
        _ => return None,
    })).collect()
}

fn check_tickets(stmts: &[Stmt], defs: &Defs<'_>, steps: usize, half_steps: std::ops::Range<usize>) {
    let tickets: Vec<_> = stmts.iter().filter_map(|s| match s {
        Stmt::Let { op: Op::BufferAtomicRet { voff: Some(Opnd::Val(v)), .. }, .. } => Some(*v),
        _ => None,
    }).collect();
    assert_eq!(tickets.len(), 3 * steps);
    // Each arrival/poll pair uses either byte offset 8*step or word 2*step + half.
    for (step, group) in tickets.chunks_exact(3).enumerate() {
        assert_eq!(group[0], group[1]);
        let Op::Select { a: Opnd::Val(base), .. } = defs[&group[0]] else { panic!("unmasked ticket") };
        if half_steps.contains(&step) {
            let Op::ShlI32(Opnd::Val(word), _) = defs[base] else { panic!("expected half ticket") };
            let Op::AddI32(_, Opnd::Val(offset)) = defs[word] else { panic!("missing half offset") };
            assert!(matches!(defs[offset], Op::ConstI32(v) if *v == 2 * step as i32));
        } else {
            assert!(matches!(defs[base], Op::ConstI32(v) if *v == 8 * step as i32));
        }
    }
}

fn check_kcluster_protocol(baseline: &Function, f: &Function, defs: &Defs<'_>) {
    use amdgpu_stage::g1250_attn_mono::{RW_DEV, RW_SE};

    // Keep the S0 statistics and S1 commit rendezvous on either side of the local handoff.
    let sync = |f: &Function| mono_protocol(f.stmts()).into_iter()
        .filter(|s| !matches!(*s, "ttmp" | "load")).collect::<Vec<_>>();
    let mut expected = sync(baseline);
    let edge = expected.windows(ARRIVAL.len()).enumerate().filter(|(_, w)| *w == ARRIVAL).nth(1).unwrap().0;
    expected.splice(edge..edge + ARRIVAL.len(), ["release", "barrier", "cluster", "acquire"]);
    assert_eq!(sync(f), expected);
    let stmts = f.stmts();
    check_tickets(stmts, defs, 8, 3..6);

    // Both unicast transfers and all four pairs of partial stores must be in the same guard.
    let tdm = stmts.iter().position(|s| matches!(s, Stmt::TensorLoadToLds { .. })).unwrap();
    let begin = stmts[..tdm].iter().rposition(|s| matches!(s, Stmt::BeginIf { .. })).unwrap();
    let end = begin + stmts[begin..].iter().position(|s| matches!(s, Stmt::EndIf)).unwrap();
    assert!(tdm < end);
    let body = &stmts[begin..end];
    let Stmt::BeginIf { cond: Opnd::Val(guard) } = &body[0] else { panic!("missing TDM guard") };
    let Op::CmpLtI32(Opnd::Val(local), _) = defs[guard] else { panic!("expected cluster predicate") };
    let Op::AndI32(Opnd::Val(c), _) = defs[local] else { panic!("expected cluster within half") };
    let Op::AndI32(Opnd::Val(raw), _) = defs[c] else { panic!("expected physical cluster") };
    assert!(matches!(defs[raw], Op::ReadTtmp { idx: 9 }));
    assert_eq!(body.iter().filter(|s| matches!(s, Stmt::TensorLoadToLds { .. })).count(), 2);
    assert_eq!(body.iter().filter(|s| matches!(s, Stmt::BufferStoreN { .. })).count(), 8);
    assert!(!body.iter().any(|s| matches!(s, Stmt::ClusterBarrier | Stmt::FenceRelease { .. })));

    // Before GEMM the only scoped scratch reads are local partials, x² and Sinkhorn.
    let handoff = stmts[..begin].iter().rposition(|s| matches!(s, Stmt::FenceAcquire { .. })).unwrap();
    let reads = |region: &[Stmt], policy| region.iter().filter(|s| {
        matches!(s, Stmt::Let { op: Op::BufferLoadN { cache, .. }, .. } if *cache == policy)
    }).count();
    assert_eq!(reads(&stmts[..handoff], RW_SE), 16);
    assert_eq!(reads(&stmts[..handoff], RW_DEV), 10);
    assert_eq!(reads(&stmts[handoff..begin], RW_DEV), 10);
}

fn check_baseline_trust(baseline: &Function, f: &Function) {
    use amdgpu_codegen::{gpu_verify, target};
    assert_eq!(f.kd, baseline.kd);
    target::with_target(target::by_name("gfx1250").unwrap(), || {
        let ledger = gpu_verify::verify_ir(f).ledger();
        assert_eq!(ledger, gpu_verify::verify_ir(baseline).ledger());
        assert_eq!(ledger.hazard_trust, 0);
    });
}

// Evaluate the emitted integer expressions, substituting only the specified external inputs.
fn eval_i32(
    defs: &Defs<'_>, x: Opnd, wg: i32, tid: i32, input: &impl Fn(ValueId, &Op) -> i32, memo: &mut [(i32, i32)],
) -> i32 {
    use amdgpu_dsl::{CmpPred, CmpTy};
    let id = match x {
        Opnd::I32(n) => return n,
        Opnd::Val(id) => id,
        _ => panic!("unexpected integer operand {x:?}"),
    };
    // One cache per fixed set of external inputs. ReadFirstLane changes the thread key.
    let thread = wg * 512 + tid;
    if let Some(&(key, value)) = memo.get(id as usize) {
        if key == thread { return value; }
    }
    let mut eval = |v| eval_i32(defs, v, wg, tid, input, memo);
    let value = match *defs[&id] {
        Op::ConstI32(n) => n,
        Op::ReadTtmp { idx: 6 } => wg % 16,
        Op::ReadTtmp { idx: 9 } => wg / 16,
        Op::WorkitemId => tid,
        Op::ReadFirstLane(a) => eval_i32(defs, a, wg, tid & !31, input, memo),
        Op::AndI32(a, b) => eval(a) & eval(b),
        Op::XorI32(a, b) => eval(a) ^ eval(b),
        Op::ShlI32(a, b) => eval(a) << eval(b),
        Op::LshrI32(a, b) => ((eval(a) as u32) >> eval(b)) as i32,
        // The PV loops materialize their induction variables with exactly this copy.
        Op::AddI32(Opnd::Var(_), Opnd::I32(0)) => input(id, defs[&id]),
        Op::AddI32(a, b) => eval(a) + eval(b),
        Op::MulI32(a, b) => eval(a) * eval(b),
        Op::MinI32(a, b) => eval(a).min(eval(b)),
        Op::CmpLtI32(a, b) | Op::Cmp { pred: CmpPred::Lt, ty: CmpTy::I32, a, b } => (eval(a) < eval(b)) as i32,
        Op::CmpGeI32(a, b) | Op::Cmp { pred: CmpPred::Ge, ty: CmpTy::I32, a, b } => (eval(a) >= eval(b)) as i32,
        Op::Cmp { pred: CmpPred::Eq, ty: CmpTy::I32, a, b } => (eval(a) == eval(b)) as i32,
        Op::NotI1(a) => (eval(a) == 0) as i32,
        Op::Select { cond, a, b, .. } => {
            let selected = if eval(cond) != 0 { a } else { b };
            eval(selected)
        }
        ref op => input(id, op),
    };
    if let Some(slot) = memo.get_mut(id as usize) { *slot = (thread, value); }
    value
}

fn prelude_value(defs: &Defs<'_>, x: Opnd, wg: i32, tid: i32, hw: i32) -> i32 {
    eval_i32(defs, x, wg, tid, &|_, op| match op {
        Op::SysVal { op: SysValOp::GetReg, imm: 0x2818 } => hw,
        _ => panic!("unexpected prelude op {op:?}"),
    }, &mut [])
}

fn check_hw_protocol(f: &Function, defs: &Defs<'_>, baseline: &[&str], placed: bool) -> ValueId {
    use amdgpu_dsl::MemTy;
    use amdgpu_stage::g1250_attn_mono::{OOB_OFF, RW_DEV};

    let stmts = f.stmts();
    let is_tag = |r: &ValueId| {
        let Op::BufferRsrc { base: Opnd::Val(p), num_records } = defs[r] else { return false };
        let Op::PtrAdd { base: Opnd::Val(base), byte_off: Opnd::I32(off) } = defs[p] else { return false };
        if *off != 90 * 1024 * 1024 - 512 { return false; }
        assert!(matches!(defs[base], Op::KernargPtr { offset: 248 }));
        assert_eq!(*num_records, 260);
        true
    };
    let mut blocks = Vec::new();
    let (mut election, mut store, mut load) = (None, None, None);
    for (i, stmt) in stmts.iter().enumerate() {
        match stmt {
            Stmt::BeginIf { .. } | Stmt::BeginLoop { .. } => blocks.push(i),
            Stmt::Else => *blocks.last_mut().unwrap() = i,
            Stmt::EndIf | Stmt::EndLoop => { blocks.pop(); }
            Stmt::FenceAcquire { inv: true } | Stmt::FenceRelease { wb: true } => panic!("{}: broad fence", f.name),
            Stmt::Let { op: Op::AtomicGlobal { .. } | Op::AtomicAddU32 { .. } | Op::AtomicLds { .. }, .. }
            | Stmt::AtomicGlobalNoRet { .. } | Stmt::AtomicLdsNoRet { .. } => panic!("{}: extra atomic", f.name),
            Stmt::Let { op: Op::SysVal { op: SysValOp::GetReg, imm }, .. } => {
                assert_eq!(*imm, 0x2818, "{}: HW_ID2", f.name);
                let &[begin] = blocks.as_slice() else { panic!("expected one election guard") };
                assert!(election.replace(begin).is_none(), "duplicate hardware read");
                let Stmt::BeginIf { cond: Opnd::Val(guard) } = &stmts[begin] else { panic!("unguarded HW_ID2") };
                let Op::AnyLane(first) = defs[guard] else { panic!("missing wave election") };
                for wg in 0..256 {
                    for wave in 0..16 {
                        let elected = (0..32).any(|lane| prelude_value(defs, *first, wg, wave * 32 + lane, 0) != 0);
                        assert_eq!(elected, wg == 0 && wave == 0, "{}: WG {wg} wave {wave}", f.name);
                    }
                }
            }
            Stmt::BufferStoreN { rsrc: Opnd::Val(r), voff, soff, imm, value, ty, hi, cache } if is_tag(r) => {
                assert_eq!(blocks, [election.expect("store before HW_ID2")]);
                assert!(store.replace(i).is_none(), "duplicate tag store");
                assert_eq!((*ty, *cache, *soff, *imm, *hi), (MemTy::B32, RW_DEV, Opnd::I32(0), 0, false));
                for hw in 0..64 {
                    let offset = |lane| prelude_value(defs, voff.unwrap(), 0, lane, hw);
                    assert_eq!((offset(0), offset(1)), (0, 4 * (hw + 1)));
                    assert!((2..32).all(|lane| offset(lane) == OOB_OFF));
                    assert_eq!(prelude_value(defs, *value, 0, 0, hw) >> 3, 0x80 + hw);
                }
            }
            Stmt::Let { dst, op: Op::BufferLoadN { rsrc: Opnd::Val(r), voff, soff, imm, ty, cache } } if is_tag(r) => {
                assert!(blocks.is_empty(), "all waves must load the published tag");
                assert!(load.replace((i, *dst)).is_none(), "duplicate tag load");
                assert_eq!((*ty, *cache, *voff, *soff, *imm), (MemTy::B32, RW_DEV, None, Opnd::I32(0), 0));
            }
            _ => {}
        }
    }

    // Remove only the two verified accesses. Both full arrivals (not the earlier local
    // handoff) must publish before the read, which immediately follows S0 -> S1.
    let store = store.expect("missing tag store");
    let (load, tag) = load.expect("missing tag load");
    let before = mono_protocol(&stmts[..store]);
    let between = mono_protocol(&stmts[store + 1..load]);
    assert!(!before.iter().any(|s| matches!(*s, "load" | "store" | "atomic" | "tdm")));
    assert_eq!(between.windows(ARRIVAL.len()).filter(|w| *w == ARRIVAL).count(), 2);
    assert!(between.ends_with(&ARRIVAL));
    let remaining = [before, between, mono_protocol(&stmts[load + 1..])].concat();
    assert_eq!(remaining, baseline, "{}", f.name);
    check_tickets(stmts, defs, 9, 4..7);

    // Follow the broadcast into the domain XOR. Only aid_hw may reverse it, via bit 20.
    let constant = |id: &ValueId, n| matches!(defs[id], Op::ConstI32(v) if *v == n);
    assert!(defs.values().any(|op| {
        let Op::XorI32(Opnd::Val(domain), Opnd::Val(reverse)) = op else { return false };
        let Op::LshrI32(Opnd::Val(sum), Opnd::Val(two)) = defs[domain] else { return false };
        let Op::AddI32(_, Opnd::Val(rotation)) = defs[sum] else { return false };
        let Op::AndI32(Opnd::Val(broadcast), Opnd::Val(mask)) = defs[rotation] else { return false };
        if !constant(two, 2) || !constant(mask, 7) || defs[broadcast] != &Op::ReadFirstLane(Opnd::Val(tag)) {
            return false;
        }
        if !placed { return constant(reverse, 0); }
        matches!(defs[reverse], Op::LshrI32(Opnd::Val(p), Opnd::Val(bit))
            if matches!(defs[p], Op::KernargI32 { offset: 284 }) && constant(bit, 20))
    }), "{}: missing shared HW rotation or wrong reverse field", f.name);
    tag
}

fn check_b_weight_buffers(baseline: &Function, f: &Function, defs: &Defs<'_>, scale: u32) {
    use amdgpu_dsl::Ext;

    let padded = if scale == 96 { "wq_b_s" } else { "wo_b_s" };
    assert_eq!(f.contract.extents.len(), baseline.contract.extents.len());
    for (e, original) in f.contract.extents.iter().zip(&baseline.contract.extents) {
        assert_eq!(e.arg, original.arg);
        assert_eq!(e.logical, original.logical);
        if e.arg != padded {
            assert_eq!(e.alloc, original.alloc, "{}: {}", f.name, e.arg);
        }
    }
    for (arg, off) in [("wq_b_w", 88), ("wq_b_s", 96), ("wo_b_w", 184), ("wo_b_s", 192)] {
        let bytes = match off {
            88 | 184 => 40 * 1024 * 1024,
            _ if off == scale => 65536,
            _ => 40960,
        };
        assert!(f.args.iter().any(|a| a.name == arg && a.kernarg_offset == off));
        let extents = f.contract.extents.iter().filter(|e| e.arg == arg).map(|e| &e.alloc);
        assert!(extents.eq([&Ext::c(bytes as i64)]), "{}: {arg} extent", f.name);
        let ptr = Op::KernargPtr { offset: off };
        let records = defs.values().filter_map(|op| match op {
            Op::BufferRsrc { base: Opnd::Val(p), num_records } if defs[p] == &ptr => Some(*num_records),
            _ => None,
        });
        assert!(records.eq([bytes]), "{}: {arg} descriptor", f.name);
    }
}

fn check_weight_only(baseline: &Function, f: &Function, defs: &Defs<'_>, tag: ValueId, mode: &str) {
    use amdgpu_dsl::{facts::stmt_value_uses, MemTy};
    use amdgpu_stage::g1250_attn_mono::{KA_WO_A_S, KA_WO_A_W};

    let (weight, scale, after_tdm, steps) = match mode {
        "woa_w_hw" => (KA_WO_A_W, KA_WO_A_S, 7, 4),
        "wqb_w_hw" => (88, 96, 4, 5),
        "wob_w_hw" => (184, 192, 9, 6),
        _ => panic!("unknown weight mode {mode}"),
    };
    // Only address arithmetic and the selected vector offsets may use the map.
    // A load ends the walk: its payload is not an address dependency.
    let mut mapped = std::collections::HashSet::new();
    let (mut w, mut sw) = (Vec::new(), Vec::new());
    let mut tdm = 0;
    for stmt in f.stmts() {
        if matches!(stmt, Stmt::TensorLoadToLds { .. }) { tdm += 1; }
        if let Stmt::Let { dst, op: Op::KernargI32 { offset: 284 } } = stmt {
            assert_eq!(tdm, after_tdm, "{mode}: map must follow the selected activation transfers");
            mapped.insert(*dst);
            continue;
        }
        if mapped.is_empty() || !stmt_value_uses(stmt).iter().any(|id| mapped.contains(id)) { continue; }
        match stmt {
            Stmt::Let { dst, op: Op::LshrI32(..) | Op::ShlI32(..) | Op::AndI32(..) | Op::XorI32(..) | Op::AddI32(..) } => {
                mapped.insert(*dst);
            }
            Stmt::Let { dst, op: Op::Select { cond: Opnd::Val(c), a: Opnd::Val(v), b: Opnd::I32(_), .. } } => {
                assert!(!mapped.contains(c) && mapped.contains(v));
                mapped.insert(*dst);
            }
            Stmt::Let { op: Op::BufferLoadN {
                rsrc: Opnd::Val(r), voff: Some(Opnd::Val(v)), soff: Opnd::I32(0), imm, ty, ..
            }, .. } => {
                assert!(mapped.contains(v) && !mapped.contains(r));
                let Op::BufferRsrc { base: Opnd::Val(p), .. } = defs[r] else { panic!("unexpected descriptor") };
                match (defs[p], *ty) {
                    (Op::KernargPtr { offset }, MemTy::B128) if *offset == weight => {
                        assert_eq!(*imm, (w.len() % 4) as u32 * 512);
                        w.push((*v, *imm));
                    }
                    (Op::KernargPtr { offset }, MemTy::B32) if *offset == scale && *imm == 0 => sw.push(*v),
                    _ => panic!("{mode}: weight map escaped projection: {stmt:?}"),
                }
            }
            _ => panic!("unexpected weight map use: {stmt:?}"),
        }
    }
    assert_eq!((w.len(), sw.len()), (4 * steps, steps), "{mode}");
    for parts in w.chunks_exact(4) { assert!(parts.iter().all(|p| p.0 == parts[0].0)); }
    if mode == "woa_w_hw" {
        check_weight_offsets(defs, tag, &w, &sw);
    } else {
        check_b_weight_buffers(baseline, f, defs, scale);
        check_b_weight_offsets(defs, tag, &w, &sw, mode == "wqb_w_hw");
    }
}

// Evaluate every logical 16-column x 1024-K unit under the tags for queues 0 and 48.
// Complementing the host image and map swaps adjacent 16 KiB units, never the task.
fn check_weight_offsets(defs: &Defs<'_>, tag: ValueId, w: &[(ValueId, u32)], sw: &[ValueId]) {
    const UNIT: i32 = 1 << 14;
    for (published, map) in [(0x400, 0), (0x585, 0x1_a53c)] {
        let rotation = published & 7;
        for (control, flip) in [(map, 0), (map ^ 0x1_ffff, UNIT)] {
            let input = |id, op: &Op| match op {
                Op::KernargI32 { offset: 284 } => control,
                Op::BufferLoadN { .. } if id == tag => published,
                _ => panic!("unexpected weight address input {op:?}"),
            };
            for wg in 0..256 {
                let c = wg / 16;
                let domain = ((c + rotation) / 4) & 1;
                let rank = c % 4 + 4 * (c / 8);
                for wave in 0..8 {
                    let n = rank * 32 + (wg % 16) / 4 * 8 + wave;
                    let u = 4 * n + wg % 4;
                    let (page, q) = (u / 64, u % 64);
                    let flag = (domain ^ (map >> page) ^ (q >> 2) ^ (q >> 5)) & 1;
                    let w_base = (2 * u + flag) * UNIT;
                    let sw_base = (domain ^ (map >> 16)) * UNIT + (n / 2) * 128 + (wg % 4) * 32;
                    // All four issue groups, including both ends of the W unit and SW segment.
                    for (step, lane) in [(0, 0), (2, 7), (5, 16), (7, 31)] {
                        let tid = (wave + (step % 2) * 8) * 32 + lane;
                        let t = (step / 2) as usize;
                        let addr = |v| eval_i32(defs, Opnd::Val(v), wg, tid, &input, &mut []);
                        let (a, s) = (addr(w[4 * t].0), addr(sw[t]));
                        assert_eq!(a, (w_base ^ flip) + step * 2048 + lane * 16);
                        assert_eq!(s, (sw_base ^ flip) + step * 4);
                        assert!(a >= 0 && a + 1536 + 16 <= 2048 * UNIT);
                        assert!(s >= 0 && s + 4 <= 2 * UNIT);
                    }
                }
            }
        }
    }
}

// Host scatter model: start from a logical 16-output x 128-K block, not the
// kernel's hoisted bases. Each domain has 1280 granules and 32 KiB padded SW.
fn b_weight_block(wqb: bool, n: i32, k: i32, map: i32) -> (i32, i32) {
    let (d, u, inside, s) = if wqb {
        let (d, j) = (n / 1024, n % 1024);
        let (u, inside) = if k < 8 {
            (j, k * 2048)
        } else {
            (1024 + j / 4, j % 4 * 4096 + (k - 8) * 2048)
        };
        (d, u, inside, j / 2 * 64 + k * 4)
    } else {
        let kl = k % 32;
        (k / 32, 4 * n + kl / 8, kl % 8 * 2048, n / 2 * 128 + kl * 4)
    };
    let slot = (d ^ (map >> (u / 64)) ^ (u / 4) ^ (u / 32)) & 1;
    let w = (2 * u + slot) * 16384 + inside;
    let sw = (s / 16384) * 32768 + (d ^ (map >> 20)) * 16384 + s % 16384;
    (w, sw)
}

fn check_b_weight_offsets(defs: &Defs<'_>, tag: ValueId, w: &[(ValueId, u32)], sw: &[ValueId], wqb: bool) {
    use amdgpu_stage::g1250_attn_mono::OOB_OFF;

    let published = 0x585; // Queue 48: nonzero rotation, unchanged when bit 20 flips.
    let (cols, blocks) = if wqb { (2048, 10) } else { (320, 64) };
    let phases = 0xd_29a5;
    for map in [phases, phases ^ 0x1f_ffff] {
        let input = |id, op: &Op| match op {
            Op::KernargI32 { offset: 284 } => map,
            Op::BufferLoadN { .. } if id == tag => published,
            _ => panic!("unexpected weight address input {op:?}"),
        };
        let mut memo = vec![(-1, 0); *defs.keys().max().unwrap() as usize + 1];
        let mut hits = vec![0u8; (cols * blocks) as usize];
        let mut scale_hits = vec![0u8; hits.len() / 2];
        for wg in 0..256 {
            let c = wg / 16;
            let half = ((c + (published & 7)) / 4) % 2;
            let rank = c % 4 + 4 * (c / 8);
            let local = rank * 16 + wg % 16;
            let tile = if wqb { half * 128 + local } else { local % 40 };
            for wave in 0..16 {
                let n = tile * 8 + wave % 8;
                for lane in [0, 7, 16, 31] {
                    let tid = wave * 32 + lane;
                    let mut addr = |v| eval_i32(defs, Opnd::Val(v), wg, tid, &input, &mut memo);
                    for (t, (parts, &word)) in w.chunks_exact(4).zip(sw).enumerate() {
                        let step = 2 * t as i32 + wave / 8;
                        let kl = (local / 40) * 12 + step;
                        let s = addr(word);
                        // Two dummy quads per half and the last four blocks of the short split.
                        if !wqb && (local >= 120 || kl >= 32) {
                            assert_eq!(s, OOB_OFF);
                            for &(v, _) in parts { assert_eq!(addr(v), OOB_OFF); }
                            continue;
                        }
                        let k = if wqb { step } else { half * 32 + kl };
                        assert!((0..cols).contains(&n) && (0..blocks).contains(&k));
                        let (base, expected_s) = b_weight_block(wqb, n, k, map);
                        assert_eq!(s, expected_s, "SW wg={wg} tid={tid} n={n} k={k} map={map:#x}");
                        assert!((0..=65536 - 4).contains(&s));
                        for (part, &(v, imm)) in parts.iter().enumerate() {
                            let a = addr(v) + imm as i32;
                            assert_eq!(a, base + part as i32 * 512 + lane * 16, "W wg={wg} tid={tid} n={n} k={k} map={map:#x}");
                            assert!((0..=40 * 1024 * 1024 - 16).contains(&a));
                        }
                        if lane == 0 {
                            hits[(n * blocks + k) as usize] += 1;
                            scale_hits[(n / 2 * blocks + k) as usize] += 1;
                        }
                    }
                }
            }
        }
        assert!(hits.iter().all(|&h| h == 1), "missing or repeated logical W block");
        assert!(scale_hits.iter().all(|&h| h == 2), "each SW word serves two adjacent N blocks");
    }
}

#[test]
fn pv_hi_hw_only_remaps_s3_pv_vector_offsets() {
    use amdgpu_dsl::{facts::stmt_value_uses, DType, MemTy};
    use amdgpu_stage::g1250_attn_mono::{OOB_OFF, RW_SE};

    let f = amdgpu_kernels::kernel_by_name("dsv41_attn_mono_g1250_bm128_pv_hi_hw").unwrap();
    let baseline = amdgpu_kernels::mono::by_name("dsv41_attn_mono_g1250_bm128").unwrap();
    let defs = function_defs(&f);
    let tag = check_hw_protocol(&f, &defs, &mono_protocol(baseline.stmts()), false);

    // Find r_o independently of the map. S4 reuses the base, but not the bound.
    let mut descriptors = defs.iter().filter_map(|(&id, op)| {
        let Op::BufferRsrc { base: Opnd::Val(p), num_records: 67_108_864 } = op else { return None };
        let Op::PtrAdd { base: Opnd::Val(base), byte_off: Opnd::I32(16_777_216) } = defs[p] else { return None };
        (defs[base] == &Op::KernargPtr { offset: 248 }).then_some(id)
    });
    let pv = descriptors.next().expect("missing PV descriptor");
    assert!(descriptors.next().is_none());

    let exchange = f.contract.tiles.iter().find(|t| t.name == "MLA_EXCHANGE").unwrap();
    let (mut flags, mut flow) = (Vec::new(), Vec::new());
    let (mut stores, mut loads) = (Vec::new(), Vec::new());
    let mut mapped = std::collections::HashSet::new();
    let mut control = None;
    let (mut tdm, mut depth) = (0, 0);
    for stmt in f.stmts() {
        match stmt {
            Stmt::TensorLoadToLds { .. } => tdm += 1,
            Stmt::BeginIf { .. } | Stmt::BeginLoop { .. } => depth += 1,
            Stmt::EndIf | Stmt::EndLoop => depth -= 1,
            Stmt::Let { dst, op: Op::LoadLdsB32 { addr: Opnd::Val(a) } } if tdm == 5 && control.is_none() => {
                // Only these five conflict words are inputs to the pass/window bounds.
                assert_eq!(defs[a], &Op::ConstI32(exchange.base as i32 + 128 * flags.len() as i32));
                flags.push(*dst);
            }
            Stmt::Let { op: Op::KernargF32 { offset: 284 } | Op::KernargPtr { offset: 284 }
                | Op::KernargPreload { dword: 71 }, .. } => panic!("unexpected PV control read: {stmt:?}"),
            Stmt::Let { dst, op: Op::KernargI32 { offset: 284 } } => {
                assert_eq!((tdm, depth, flags.len()), (5, 0, 5));
                assert!(control.replace(*dst).is_none(), "duplicate PV control");
                mapped.insert(*dst);
                continue;
            }
            _ => {}
        }
        if control.is_some() && loads.is_empty() && matches!(stmt,
            Stmt::BeginLoop { .. } | Stmt::BreakIf { .. } | Stmt::SetVar { .. } | Stmt::EndLoop
            | Stmt::BeginIf { .. } | Stmt::Else | Stmt::EndIf
        ) {
            flow.push(stmt);
        }

        // Walk every use, including non-Let statements. Stop at the load, not its payload.
        let uses = stmt_value_uses(stmt);
        if !uses.contains(&pv) && !uses.iter().any(|id| mapped.contains(id)) { continue; }
        assert_eq!(tdm, 5, "PV use outside MLA: {stmt:?}");
        if uses.contains(&control.expect("PV access before map")) {
            assert!(matches!(stmt, Stmt::Let { op: Op::LshrI32(Opnd::Val(v), _), .. } if Some(*v) == control));
        }
        let (accesses, r, v, imm, cache) = match stmt {
            Stmt::Let { dst, op: Op::LshrI32(..) | Op::ShlI32(..) | Op::AndI32(..) | Op::XorI32(..)
                | Op::AddI32(..) | Op::CmpGeI32(..) | Op::Select { ty: DType::I32, .. } } => {
                assert!(!uses.contains(&pv));
                mapped.insert(*dst);
                continue;
            }
            Stmt::BufferStoreN { rsrc: Opnd::Val(r), voff: Some(Opnd::Val(v)), soff: Opnd::I32(0), imm,
                value: Opnd::Val(data), ty: MemTy::B128, hi: false, cache } => {
                assert_eq!((depth, flow.len()), (2, 2));
                assert!(!mapped.contains(data));
                (&mut stores, r, v, imm, cache)
            }
            Stmt::Let { op: Op::BufferLoadN { rsrc: Opnd::Val(r), voff: Some(Opnd::Val(v)), soff: Opnd::I32(0),
                imm, ty: MemTy::B128, cache }, .. } => {
                assert_eq!(depth, 0);
                (&mut loads, r, v, imm, cache)
            }
            _ => panic!("PV map or descriptor escaped: {stmt:?}"),
        };
        assert_eq!((*r, *cache), (pv, RW_SE));
        let Op::Select { cond: Opnd::Val(mask), a: Opnd::Val(addr), b: Opnd::I32(OOB_OFF), .. } = defs[v] else {
            panic!("PV offset must be masked last: {stmt:?}");
        };
        assert!(mapped.contains(v) && mapped.contains(addr) && !mapped.contains(mask));
        assert_eq!(*imm, (accesses.len() % 2) as u32 * 16);
        if *imm == 16 { assert_eq!(accesses.last(), Some(&Opnd::Val(*v))); }
        accesses.push(Opnd::Val(*v));
    }
    assert_eq!((stores.len(), loads.len()), (8, 32));
    check_pv_offsets(&defs, tag, &flags, &flow, &stores, &loads);
}

// x is relative to the logical 32 MiB half. Pair indices are absolute from
// scratch, not from r_o; only the compact phase index skips the gap.
fn pv_voff(d: i32, x: i32, word: i32) -> i32 {
    const MIB: i32 = 1 << 20;
    if x < 16 * MIB || word & 0x1_0000 != 0 { return d * 32 * MIB + x; }
    let u = (x - 16 * MIB) >> 14;
    let pair = 1024 + 1024 * (u >> 9) + (u & 511);
    let slot = (d ^ (word >> (u >> 6)) ^ (pair >> 2) ^ (pair >> 5)) & 1;
    let absolute = (2 * pair + slot) * 16384 + (x & 16383);
    absolute - 16 * MIB
}

fn check_pv_offsets(
    defs: &Defs<'_>, tag: ValueId, flags: &[ValueId], flow: &[&Stmt], stores: &[Opnd], loads: &[Opnd],
) {
    use amdgpu_stage::g1250_attn_mono::OOB_OFF;

    // Bind only the actual loop variables. Check both initializers, back edges
    // and exits against each bounded traversal, including width-one odd starts.
    let [Stmt::BeginLoop { vars: outer, init: pass_init }, Stmt::BeginLoop { vars: inner, init: row_init },
        Stmt::BreakIf { cond: row_done }, Stmt::SetVar { var: row_var, value: row_next }, Stmt::EndLoop,
        Stmt::BreakIf { cond: pass_done }, Stmt::SetVar { var: pass_var, value: pass_next }, Stmt::EndLoop] = flow
    else { panic!("unexpected PV loop structure: {flow:?}") };
    assert_eq!(outer.as_slice(), [*pass_var]);
    assert_eq!(inner.as_slice(), [*row_var]);
    assert_eq!(pass_init.as_slice(), [Opnd::I32(0)]);
    let &[start] = row_init.as_slice() else { panic!("missing window start") };
    let published = 0x585; // rotation 5
    let phases = 0x96b5;
    // Sample paired clusters at early, middle and final sequence groups.
    let groups = [0, 4, 2, 6, 11, 15].into_iter().flat_map(|c| 16 * c..16 * c + 16);
    let mut memo = vec![(-1, 0); *defs.keys().max().unwrap() as usize + 1];
    for word in [phases, phases ^ 0xffff, phases | 0x1_0000] {
        for (rows, flag, width) in [(128, 0, 8i32), (125, 8, 4), (128, 4, 2), (125, 2, 1)] {
            let external = |id, op: &Op| match op {
                Op::BufferLoadN { .. } if id == tag => published,
                Op::KernargI32 { offset: 264 } => rows,
                Op::KernargI32 { offset: 284 } => word,
                _ => panic!("unexpected PV input {op:?}"),
            };
            for row in (0..8).step_by(width.min(2) as usize) {
                let pass = row / width;
                let end = (pass + 1) * width;
                let input = |id, op: &Op| match op {
                    Op::LoadLdsB32 { .. } if flags.contains(&id) => flag,
                    Op::AddI32(Opnd::Var(v), Opnd::I32(0)) if v == pass_var => pass,
                    Op::AddI32(Opnd::Var(v), Opnd::I32(0)) if v == row_var => row,
                    _ => external(id, op),
                };
                memo.fill((-1, 0));
                for wg in groups.clone() {
                    let (c, w) = (wg / 16, wg % 16);
                    let d = ((c + (published & 7)) >> 2) & 1;
                    let rank = c % 4 + 4 * (c / 8);
                    let base = 8 * (2 * rank + w / 8);
                    let (group, s) = (w / 4 % 2, w % 4);
                    for tid in [0, 15, 16, 31, 255, 256, 496, 511] {
                        let (wave, g, head) = (tid / 32, tid / 16 % 2, tid % 16);
                        // Each checked voff covers the verified pair at immediates 0 and 16.
                        let check = |actual, split, m, chunk, live| {
                            let x = (((group * 4 + split) * 128 + m) * 64 + chunk) * 512 + head * 32;
                            let expected = if live && m < rows {
                                assert!((0..=64 * 1024 * 1024 - 32).contains(&actual));
                                pv_voff(d, x, word)
                            } else { OOB_OFF };
                            assert_eq!(actual, expected,
                                "wg={wg} tid={tid} split={split} m={m} chunk={chunk} width={width} word={word:#x}");
                        };
                        // The reader's WG split selects columns, not the source split.
                        if row == 0 {
                            for (i, &v) in loads.iter().step_by(2).enumerate() {
                                let (rp, s_idx) = (i as i32 / 4, i as i32 % 4);
                                let off = eval_i32(defs, v, wg, tid, &external, &mut memo);
                                check(off, s_idx, base + 2 * rp + wave / 8, 16 * s + 2 * (wave % 8) + g, true);
                            }
                        }
                        let mut eval = |x| eval_i32(defs, x, wg, tid, &input, &mut memo);
                        assert_eq!(eval(start), pass * width);
                        assert_eq!((eval(*row_next), eval(*row_done)), (row + 2, (row + 2 >= end) as i32));
                        assert_eq!((eval(*pass_next), eval(*pass_done)), (pass + 1, (end == 8) as i32));
                        for (i, &v) in stores.iter().step_by(2).enumerate() {
                            let (t, j) = (i as i32 / 2, i as i32 % 2);
                            check(eval(v), s, base + row + t, wave * 4 + 2 * j + g, row + t < end);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn hw_routes_publish_once_and_compile_as_clustered_bm128_w16() {
    check_bm128_experiments(&HW_EXPERIMENTS);
}

#[test]
fn woa_experiments_compile_as_clustered_bm128_with_the_host_abi() {
    check_bm128_experiments(&WOA_EXPERIMENTS);
}

#[test]
fn kcluster_compiles_with_local_handoff_and_baseline_abi() {
    check_bm128_experiments(&["kcluster"]);
}

fn register_count(asm: &str, field: &str) -> u32 {
    asm.lines().find_map(|l| l.trim().strip_prefix(field)?.trim().parse().ok())
        .unwrap_or_else(|| panic!("missing {field}"))
}

fn check_bm128_experiments(modes: &[&str]) {
    use amdgpu_codegen::{RUNG_FREE_PHASES, RUNG_UNSCHEDULED};
    use amdgpu_dsl::{DType, Ext};
    let baseline = amdgpu_kernels::mono::by_name("dsv41_attn_mono_g1250_bm128").unwrap();
    let protocol = mono_protocol(baseline.stmts());
    for &mode in modes {
        let hw = HW_EXPERIMENTS.contains(&mode);
        // Two legacy route fields or one HW reverse bit. Placement extracts W/SW once
        // and A/SA once per stage, for six additional direct shifts of the control.
        let (control, shifts) = match mode {
            "route" | "aid" | "aid_gl2" | "aid_s5" => (Some(("aid_control", 30)), if mode == "route" { 2 } else { 2 + 6 }),
            "aid_hw" => (Some(("hw_placement", 21)), 1 + 6),
            "woa_w_hw" => (Some(("woa_weight_map", 17)), 2),
            "wqb_w_hw" => (Some(("wqb_weight_map", 21)), 3), // head, tail, SW
            "wob_w_hw" => (Some(("wob_weight_map", 21)), 2),
            "pv_hi_hw" => (Some(("pv_hi_map", 17)), 2), // identity and page phases
            "route_hw" | "gl2" | "s5" | "kcluster" => (None, 0),
            _ => panic!("unknown experiment {mode}"),
        };
        let gl2 = matches!(mode, "gl2" | "aid_gl2");
        let name = format!("dsv41_attn_mono_g1250_bm128_{mode}");
        assert!(!amdgpu_kernels::gfx1250_kernel_names().contains(&name.as_str()));
        let f = if hw {
            assert!(!amdgpu_kernels::kernel_names().contains(&name.as_str()));
            amdgpu_kernels::kernel_by_name(&name)
        } else {
            amdgpu_kernels::mono::by_name(&name)
        }.unwrap_or_else(|| panic!("{name}: missing"));
        assert_eq!(f.name, name);
        assert_eq!(f.contract.grid_defs, [(0, Ext::c(256)), (1, Ext::c(1)), (2, Ext::c(1))]);
        assert!(f.kd.iter().any(|(k, v)| k == "cluster_dims" && *v == 16));
        let scratch = f.contract.extents.iter().find(|e| e.arg == "scratch").unwrap();
        assert_eq!(scratch.alloc, Ext::c(90 * 1024 * 1024));
        assert_eq!(f.kernarg_size, if control.is_some() { 288 } else { 284 });
        let extra = f.args.iter().filter(|a| a.kernarg_offset >= 284)
            .map(|a| (a.kernarg_offset, a.name.as_str(), a.ty, a.size));
        assert!(extra.eq(control.map(|(arg, _)| (284, arg, DType::I32, 4))), "{name}");
        let ranges = f.contract.ka_ranges.iter().copied().filter(|r| r.0 == 284);
        assert!(ranges.eq(control.map(|(_, bits)| (284, 0, (1i64 << bits) - 1))), "{name}");
        let defs = function_defs(&f);
        if hw {
            assert_eq!(f.workgroup_size, 512);
            assert_eq!(f.sched_opts, baseline.sched_opts);
            assert_eq!(f.lower_opts, baseline.lower_opts);
            fn abi(a: &amdgpu_dsl::Arg) -> (u32, &str, DType, u32) {
                (a.kernarg_offset, &a.name, a.ty, a.size)
            }
            assert!(f.args.iter().filter(|a| a.kernarg_offset < 284).map(abi).eq(baseline.args.iter().map(abi)), "{name}");
            let tag = check_hw_protocol(&f, &defs, &protocol, mode == "aid_hw");
            if matches!(mode, "woa_w_hw" | "wqb_w_hw" | "wob_w_hw") {
                check_weight_only(&baseline, &f, &defs, tag, mode);
            }
            check_baseline_trust(&baseline, &f);
        } else if mode == "kcluster" {
            check_kcluster_protocol(&baseline, &f, &defs);
            check_baseline_trust(&baseline, &f);
        } else {
            assert_eq!(mono_protocol(f.stmts()), protocol, "{name}");
        }
        check_woa_streams(&f, &defs, shifts, gl2);

        let c = amdgpu_codegen::compile_target(&f, "gfx1250").unwrap_or_else(|e| panic!("{name}: {e}"));
        let rung = amdgpu_codegen::last_rung().1;
        assert!(!matches!(rung, RUNG_UNSCHEDULED | RUNG_FREE_PHASES), "{name}: scheduler fallback rung {rung}");
        for expected in [
            "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2", "s_wait_alu",
            ".cluster_workgroups: 16", ".max_flat_workgroup_size: 512", ".group_segment_fixed_size: 327680",
            ".kernarg_segment_size: 288", ".private_segment_fixed_size: 0", ".vgpr_spill_count: 0", ".sgpr_spill_count: 0",
            "ttmp6", "ttmp9", "s_barrier_signal -3", "s_barrier_wait -3",
        ] {
            assert!(c.asm.contains(expected), "{name}: missing {expected}");
        }
        assert_eq!(c.asm.contains("aid_control"), matches!(control, Some(("aid_control", _))), "{name}");
        assert_eq!(c.asm.contains("woa_weight_map"), mode == "woa_w_hw", "{name}");
        assert_eq!(c.asm.contains("wqb_weight_map"), mode == "wqb_w_hw", "{name}");
        assert_eq!(c.asm.contains("wob_weight_map"), mode == "wob_w_hw", "{name}");
        assert_eq!(c.asm.contains("pv_hi_map"), mode == "pv_hi_hw", "{name}");
        if mode == "pv_hi_hw" {
            let mut metadata = c.asm.lines().map(str::trim).skip_while(|l| *l != "- .name: \"pv_hi_map\"");
            assert!(metadata.next().is_some(), "{name}: missing PV control metadata");
            assert!(metadata.take(4).eq([".offset: 284", ".size: 4", ".value_kind: by_value", ".value_type: i32"]));
        }
        if hw {
            assert_eq!(c.asm.contains("hw_placement"), mode == "aid_hw", "{name}");
            assert!((1..=256).contains(&register_count(&c.asm, ".vgpr_count:")), "{name}");
            assert!((1..=106).contains(&register_count(&c.asm, ".sgpr_count:")), "{name}");
            let mut reads = c.asm.lines().map(str::trim).filter(|l| l.starts_with("s_getreg_b32 "));
            assert!(reads.next().unwrap().ends_with(", hwreg(24, 0, 6)"), "{name}: expected HW_ID2");
            assert!(reads.next().is_none(), "{name}: duplicate hardware read");
            assert!(!c.asm.contains("global_inv") && !c.asm.contains("global_wb"), "{name}");
            let atoms: Vec<_> = c.asm.lines().map(str::trim).filter(|l| l.contains("_atomic_")).collect();
            assert_eq!(atoms.len(), 27, "{name}");
            for line in atoms {
                assert!(line.starts_with("buffer_atomic_add_u32 ") && line.contains("th:TH_ATOMIC_RETURN")
                    && line.contains("scope:SCOPE_DEV"), "{name}: {line}");
            }
        }
        assert!((1..=256).contains(&c.vgpr), "{name}: {} VGPRs", c.vgpr);
        for forbidden in ["memtime", "s_get_shader_cycles", "ds_permute", "ds_bpermute", "s_set_vgpr_msb"] {
            assert!(!c.asm.contains(forbidden), "{name}: unexpected {forbidden}");
        }
        let tdm: Vec<_> = c.asm.lines().filter(|l| l.contains("tensor_load_to_lds")).collect();
        assert_eq!(tdm.len(), 9, "{name}: expected 2 + 2 + 1 + 2 + 2 loads");
        for line in tdm {
            assert!(line.contains("scope:SCOPE_DEV") && !line.contains("th:") && !line.contains(" nv"), "{name}: {line}");
        }
    }
}

#[test]
fn joint_experiments_compile_and_pass_ir_audit() {
    use amdgpu_codegen::{RUNG_FREE_PHASES, RUNG_UNSCHEDULED};
    use amdgpu_dsl::{DType, Ext};
    use amdgpu_kernels::mono::{aid_cert::audit_bm128_w16_aid, by_name};
    use SyncTier::{FullChipGlobal as Full, HalfChipLocal as Half};

    let g = Graph::from_json_str(include_str!("../src/mono/dsv41_attn_mono.graph.json")).unwrap();
    let baseline = by_name("dsv41_attn_mono_g1250_bm128").unwrap();
    assert!(audit_bm128_w16_aid(&baseline, &g).is_err());
    for (mode, tdms, meta, arena, qy) in [
        ("route_hw", 9, 0, 1, 0), ("pv_hi_hw", 9, 0, 1, 0),
        ("joint_hw", 9, 9, 4, 0), ("joint_qy_hw", 27, 11, 4, 4),
    ] {
        let name = format!("dsv41_attn_mono_g1250_bm128_{mode}");
        let f = amdgpu_kernels::kernel_by_name(&name).unwrap();
        let cert = audit_bm128_w16_aid(&f, &g).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(cert.kernel, name);
        assert!(cert.static_logical_model_only && !cert.has_half_local_arena_conflict);
        assert_eq!(cert.sync_tiers, [Full, Full, Half, Half, Half, Full]);
        assert_eq!((cert.tdm_count, cert.meta_loads, cert.arena_descriptors, cert.qy_descriptors), (tdms, meta, arena, qy));
        assert!(cert.logical_edges.iter().map(|e| (e.name, e.useful_pairs, e.cross_domain_pairs)).eq([
            ("QR_S1_S2", 32768, 16384), ("Q_S2_S3", 16384, 0), ("PV_internal", 1024, 0),
            ("O_S3_S4", 16384, 0), ("WO_A_internal", 4096, 0), ("Y_S4_S5", 10240, 0), ("P_S5_S6", 960, 480),
        ]));
        if meta == 0 { continue; } // The existing HW test compiles both controls.

        let slot = if qy == 0 { "joint_slot" } else { "joint_qy_slot" };
        fn abi(a: &amdgpu_dsl::Arg) -> (u32, &str, DType, u32) {
            (a.kernarg_offset, &a.name, a.ty, a.size)
        }
        assert_eq!(f.kernarg_size, 288);
        assert!(f.args.iter().map(abi).eq(baseline.args.iter().map(abi).chain([(284, slot, DType::I32, 4)])));
        assert!(f.contract.ka_ranges.iter().copied().filter(|r| r.0 == 284).eq([(284, 0, 31)]));
        for (arg, size) in [("wq_b_s", 65536), ("wo_a_s", 32768), ("wo_b_s", 65536)] {
            assert!(f.contract.extents.iter().filter(|e| e.arg == arg).map(|e| &e.alloc).eq([&Ext::c(size)]));
        }
        let defs = function_defs(&f);
        check_baseline_trust(&baseline, &f);
        check_tickets(f.stmts(), &defs, 9, 4..7);
        joint::check_addresses(&f, &defs, qy != 0);

        let c = amdgpu_codegen::compile_target(&f, "gfx1250").unwrap_or_else(|e| panic!("{name}: {e}"));
        let rung = amdgpu_codegen::last_rung().1;
        assert!(!matches!(rung, RUNG_UNSCHEDULED | RUNG_FREE_PHASES), "{name}: fallback rung {rung}");
        assert!((1..=256).contains(&c.vgpr));
        assert!((1..=256).contains(&register_count(&c.asm, ".vgpr_count:")));
        assert!((1..=106).contains(&register_count(&c.asm, ".sgpr_count:")));
        for (field, value) in [(".cluster_workgroups:", 16), (".max_flat_workgroup_size:", 512),
            (".group_segment_fixed_size:", 320 * 1024), (".kernarg_segment_size:", 288),
            (".private_segment_fixed_size:", 0), (".vgpr_spill_count:", 0), (".sgpr_spill_count:", 0)] {
            assert_eq!(register_count(&c.asm, field), value, "{name}: {field}");
        }
        let arg = format!("- .name: \"{slot}\"");
        let mut metadata = c.asm.lines().map(str::trim).skip_while(|l| *l != arg.as_str());
        assert!(metadata.next().is_some());
        assert!(metadata.take(4).eq([".offset: 284", ".size: 4", ".value_kind: by_value", ".value_type: i32"]));
        for op in ["global_inv", "global_wb", "memtime", "s_get_shader_cycles", "ds_permute", "ds_bpermute", "s_set_vgpr_msb"] {
            assert!(!c.asm.contains(op), "{name}: unexpected {op}");
        }
        let mut counts = [0usize; 3];
        for line in c.asm.lines().map(str::trim) {
            if line.starts_with("s_getreg_b32 ") {
                assert!(line.ends_with(", hwreg(24, 0, 6)"));
                counts[0] += 1;
            } else if line.contains("_atomic_") {
                assert!(line.starts_with("buffer_atomic_add_u32 ") && line.contains("th:TH_ATOMIC_RETURN")
                    && line.contains("scope:SCOPE_DEV"));
                counts[1] += 1;
            } else if line.contains("tensor_load_to_lds") {
                assert!(line.contains("scope:SCOPE_DEV") && !line.contains("th:") && !line.contains(" nv"), "{line}");
                counts[2] += 1;
            }
        }
        assert_eq!(counts, [1, 27, tdms], "{name}");
    }
}

mod joint {
    use super::*;
    use amdgpu_dsl::{MemTy, VarId};
    use amdgpu_stage::g1250_attn_mono::OOB_OFF;

    const MIB: i32 = 1 << 20;
    const SLOT: i32 = 16384;
    const TAG: i32 = 0x585;

    #[derive(Default)]
    struct Addresses {
        // Index by the backing kernarg or by the scratch descriptor, not by
        // a guessed range of SSA IDs. Keep all masked vector offsets.
        w: [Vec<Opnd>; 3],
        sw: [Vec<Opnd>; 3],
        partial: [Vec<Opnd>; 4],
        grouped: [Vec<Opnd>; 2],
        split: [Vec<Opnd>; 4],
        tensors: Vec<(Opnd, Opnd)>,
        inputs: std::collections::HashMap<ValueId, u32>,
        flags: Vec<ValueId>,
        loops: Vec<VarId>,
    }

    fn collect(f: &Function, defs: &Defs<'_>, qy: bool) -> Addresses {
        let mut a = Addresses::default();
        let mut partial = 0usize;
        let mut in_pv = false;
        for stmt in f.stmts() {
            match stmt {
                Stmt::TensorLoadToLds { g0: Opnd::Val(g0), .. } => {
                    let Op::RsrcCat { words: [_, dst, Opnd::Val(lo), _] } = defs[g0] else { panic!("TDM g0") };
                    let Op::PtrLo(Opnd::Val(p)) = defs[lo] else { panic!("TDM pointer") };
                    let Op::PtrAdd { base: Opnd::Val(b), byte_off } = defs[p] else { panic!("TDM offset") };
                    assert_eq!(defs[b], &Op::KernargPtr { offset: 248 });
                    a.tensors.push((*byte_off, *dst));
                }
                Stmt::Let { dst, op: Op::LoadLdsB32 { .. } } if !in_pv && partial == 1 && a.flags.len() < 5 => {
                    a.flags.push(*dst);
                }
                Stmt::Let { op: Op::BufferRsrc { num_records: 67_108_864, base: Opnd::Val(p) }, .. }
                    if matches!(defs[p], Op::PtrAdd { byte_off: Opnd::I32(16_777_216), .. }) => partial += 1,
                Stmt::BeginLoop { vars, .. } if in_pv && a.loops.len() < 2 => {
                    assert_eq!(vars.len(), 1);
                    a.loops.push(vars[0]);
                }
                _ => {}
            }
            let (load, r, voff, soff, imm, ty) = match *stmt {
                Stmt::Let { dst, op: Op::BufferLoadN { rsrc: Opnd::Val(r), voff, soff, imm, ty, .. } } =>
                    (Some(dst), r, voff, soff, imm, ty),
                Stmt::BufferStoreN { rsrc: Opnd::Val(r), voff, soff, imm, ty, .. } => (None, r, voff, soff, imm, ty),
                _ => continue,
            };
            let Op::BufferRsrc { base: Opnd::Val(p), num_records } = defs[&r] else { continue };
            let (stream, expected_ty) = match *defs[p] {
                Op::KernargPtr { offset } if [88, 96, 168, 176, 184, 192].contains(&offset) => {
                    assert!(load.is_some());
                    let i = [88, 168, 184].iter().position(|&w| offset == w || offset == w + 8).unwrap();
                    if [88, 168, 184][i] == offset {
                        assert_eq!(*num_records, [40, 32, 40][i] << 20);
                        (&mut a.w[i], MemTy::B128)
                    } else {
                        assert_eq!(*num_records, [65536, 32768, 65536][i]);
                        (&mut a.sw[i], MemTy::B32)
                    }
                }
                Op::PtrAdd { base: Opnd::Val(b), byte_off: Opnd::I32(off) } if defs[&b] == &(Op::KernargPtr { offset: 248 }) => {
                    if off == 90 * MIB - 512 || off == 90 * MIB - 2048 {
                        if let Some(id) = load {
                            a.inputs.insert(id, if off == 90 * MIB - 512 { 5 } else { imm / 4 });
                            if imm == 12 && partial == 1 { in_pv = true; }
                        }
                        continue;
                    }
                    if off == 16 * MIB {
                        let stream = &mut a.partial[partial - 1];
                        assert_eq!(load.is_some(), partial == 4 || partial < 3 && stream.len() >= 8);
                        (stream, MemTy::B128)
                    } else if off == 80 * MIB || off == 84 * MIB {
                        assert!(load.is_none());
                        let i = usize::from(off == 84 * MIB);
                        (&mut a.grouped[i], [MemTy::B64, MemTy::U8][i])
                    } else if qy && off % 32768 == 0 && [204, 460, 468, 504].contains(&(off / 32768)) {
                        let i = [204, 460, 468, 504].iter().position(|&u| off == u * 32768).unwrap();
                        assert_eq!(load.is_some(), i == 1 && !a.split[i].is_empty());
                        (&mut a.split[i], [MemTy::B128, MemTy::B64, MemTy::B64, MemTy::U8][i])
                    } else { continue; }
                }
                _ => continue,
            };
            assert_eq!((ty, soff), (expected_ty, Opnd::I32(0)));
            let Some(Opnd::Val(v)) = voff else { panic!("missing vector offset") };
            assert!(matches!(defs[&v], Op::Select { b: Opnd::I32(OOB_OFF), .. }), "mask must be last");
            if imm != 0 { assert_eq!(stream.last(), Some(&Opnd::Val(v))); }
            if matches!(defs[p], Op::KernargPtr { .. }) && ty == MemTy::B128 {
                assert_eq!(imm, (stream.len() % 4) as u32 * 512);
            } else if *num_records == 64 << 20 {
                assert_eq!(imm, (stream.len() % 2) as u32 * 16);
            } else { assert_eq!(imm, 0); }
            stream.push(Opnd::Val(v));
        }
        assert!(a.w.iter().map(Vec::len).eq([20, 16, 24]));
        assert!(a.sw.iter().map(Vec::len).eq([5, 4, 6]));
        assert!(a.partial.iter().map(Vec::len).eq([40, 16, 8, 12]));
        assert!(a.grouped.iter().map(Vec::len).eq([4, 4]));
        assert!(a.split.iter().map(Vec::len).eq(if qy { [4, 17, 1, 1] } else { [0; 4] }));
        assert_eq!((a.flags.len(), a.loops.len()), (5, 2));
        a
    }

    // Independent absolute-pair model. For the partial arena use relative
    // pairs; for Q/ML/Y/YS aux bit p is already indexed by absolute page p.
    fn pair(d: i32, u: i32, phases: i32) -> i32 {
        let sel = (d ^ (phases >> (u / 64)) ^ (u / 4) ^ (u / 32)) & 1;
        (2 * u + sel) * SLOT
    }

    fn arena(d: i32, x: i32, phases: i32) -> i32 {
        assert!((0..=32 * MIB - 32).contains(&x));
        pair(d, x / SLOT, phases) + x % SLOT
    }

    fn grouped(d: i32, x: i32, aux: i32, scale: bool) -> i32 {
        let bytes = if scale { 4 * SLOT } else { 2 * MIB };
        assert!((0..bytes).contains(&x));
        pair(d, x / SLOT, if scale { aux >> 2 } else { aux }) + x % SLOT
    }

    fn masked(active: bool, off: i32) -> i32 { if active { off } else { OOB_OFF } }

    #[derive(Clone, Copy)]
    struct Sample {
        wg: i32, tid: i32, rows: i32, row: i32, words: [i32; 5],
    }

    impl Sample {
        fn route(self) -> (i32, i32, i32) {
            let c = self.wg / 16;
            (((c + (TAG & 7)) / 4) & 1, c % 4 + 4 * (c / 8), self.wg % 16)
        }

        fn weights(self, a: &Addresses, eval: &mut impl FnMut(Opnd) -> i32) {
            let (d, rank, w) = self.route();
            let (wave, lane) = (self.tid / 32, self.tid % 32);
            let local = 16 * rank + w;
            for (i, tile) in [128 * d + local, local / 4, local % 40].into_iter().enumerate() {
                let n = tile * 8 + wave % 8;
                let map = self.words[i];
                for (t, &sw) in a.sw[i].iter().enumerate() {
                    let k = 2 * t as i32 + wave / 8;
                    let kl = local / 40 * 12 + k;
                    let active = i != 2 || (local < 120 && kl < 32);
                    let (base, s) = match i {
                        0 => b_weight_block(true, n, k, map),
                        1 => (pair(d, n * 4 + w % 4, map) + k * 2048,
                            (d ^ (map >> 16)) * SLOT + n / 2 * 128 + w % 4 * 32 + k * 4),
                        _ if active => b_weight_block(false, n, d * 32 + kl, map),
                        _ => (0, 0),
                    };
                    assert_eq!(eval(sw), masked(active, s));
                    // collect checked all four immediates and the shared voff.
                    assert_eq!(eval(a.w[i][4 * t]), masked(active, base + lane * 16));
                    if active {
                        assert!((0..=[40, 32, 40][i] * MIB - 2048).contains(&base));
                        assert!((0..=[65536, 32768, 65536][i] - 4).contains(&s));
                    }
                }
            }
        }

        fn mla(self, a: &Addresses, eval: &mut impl FnMut(Opnd) -> i32, qy: bool) {
            let (d, rank, w) = self.route();
            let (wave, lane, head) = (self.tid / 32, self.tid / 16 % 2, self.tid % 16);
            let (group, split) = (w / 4 % 2, w % 4);
            let base = rank * 16 + w / 8 * 8;
            let [_, _, _, phases, aux] = self.words;
            let pv = |s, m, chunk| {
                let x = (((4 * group + s) * 128 + m) * 64 + chunk) * 512 + head * 32;
                masked(m < self.rows, arena(d, x, phases))
            };
            let ml = |s, m| {
                let x = ((s * 128 + m) * 32 + group * 16 + head) * 8;
                pair(d, 460 + x / SLOT, aux) + x % SLOT - 460 * 32768
            };
            for (i, &v) in a.partial[0][..8].iter().step_by(2).enumerate() {
                let m = base + self.row + i as i32 / 2;
                assert_eq!(eval(v), pv(split, m, wave * 4 + (i as i32 % 2) * 2 + lane));
            }
            if qy {
                let m = base + wave / 2;
                assert_eq!(eval(a.split[1][0]), masked(wave % 2 == 0 && lane == 0 && m < self.rows, ml(split, m)));
            }
            for rp in 0..4 {
                let m = base + 2 * rp + wave / 8;
                for s in 0..4 {
                    let i = (4 * rp + s) as usize;
                    assert_eq!(eval(a.partial[0][8 + 2 * i]), pv(s, m, 16 * split + 2 * (wave % 8) + lane));
                    if qy { assert_eq!(eval(a.split[1][1 + i]), masked(m < self.rows, ml(s, m))); }
                }
                // Grouped activations include zero-padded rows, unlike PV and ML.
                let h = group * 16 + self.tid / 16 % 16;
                let col = h % 8 * 512 + split * 128 + head * 8;
                let x = ((h / 8 * 4 + col / 1024) * 128 + m) * 1024 + col % 1024;
                let sx = (h / 8 * 128 + m) * 128 + col / 32;
                assert_eq!(eval(a.grouped[0][rp as usize]), grouped(d, x, aux, false));
                assert_eq!(eval(a.grouped[1][rp as usize]), masked(head % 4 == 0, grouped(d, sx, aux, true)));
            }
        }

        fn projections(self, a: &Addresses, eval: &mut impl FnMut(Opnd) -> i32, qy: bool) {
            let (d, rank, w) = self.route();
            let local = rank * 16 + w;
            let [_, _, _, phases, aux] = self.words;
            let col = self.tid % 16 * 8;
            for mt in 0..4 {
                let m = self.tid / 16 + mt * 32;
                let live = m < self.rows;
                let x = ((w % 4 * 128 + m) * 4096 + local / 4 * 128 + col) * 4;
                let y = 8 * MIB + ((local / 40 * 128 + m) * 5120 + local % 40 * 128 + col) * 4;
                assert_eq!(eval(a.partial[1][2 * mt as usize]), masked(live, arena(d, x, phases)));
                assert_eq!(eval(a.partial[2][2 * mt as usize]), masked(live && local < 120, arena(d, y, phases)));
                if qy {
                    let q = pair(d, 204 + 128 * (local / 64) + m, aux) + (local % 64 * 128 + col) * 2;
                    assert_eq!(eval(a.split[0][mt as usize]), masked(live, q - 204 * 32768));
                }
            }
            let m = w * 8 + self.tid / 64;
            let c = rank * 512 + self.tid % 64 * 8;
            for s in 0..4 {
                let x = ((s * 128 + m) * 4096 + c) * 4;
                assert_eq!(eval(a.partial[1][8 + 2 * s as usize]), masked(m < self.rows, arena(d, x, phases)));
            }
            if qy {
                let slab = c / 1536;
                let x = m * 1536 + c % 1536;
                let y = pair(d, 468 + 12 * slab + x / SLOT, aux) + x % SLOT;
                let ys = pair(d, 504 + slab / 2, aux) + slab % 2 * 6144 + x / 32;
                assert_eq!(eval(a.split[2][0]), y - 468 * 32768);
                assert_eq!(eval(a.split[3][0]), masked(self.tid % 4 == 0, ys - 504 * 32768));
            }
            // S6 is raw again. Its half has no bearing on the six producer slots.
            let m = self.tid / 4;
            let c = (self.wg / 16 * 10 + w) * 32 + self.tid % 4 * 8;
            let live = w < 10 && m < self.rows;
            for s in 0..3 {
                let x = 8 * MIB + ((s * 128 + m) * 5120 + c) * 4;
                let lo = eval(a.partial[3][2 * s as usize]);
                let hi = eval(a.partial[3][6 + 2 * s as usize]);
                assert_eq!(lo, masked(live, arena(0, x, phases)));
                assert_eq!(hi, masked(live, arena(1, x, phases)));
                if live { assert_eq!(hi, lo ^ SLOT); }
            }
        }

        fn tensors(self, a: &Addresses, eval: &mut impl FnMut(Opnd) -> i32, qy: bool, gemm: i32, mla: i32) {
            let (d, rank, w) = self.route();
            let wave = self.tid / 32;
            let aux = self.words[4];
            let mut at = |i: usize| {
                let (src, dst) = a.tensors[i];
                (eval(src), eval(dst))
            };
            let k = w % 4;
            let x = ((rank / 2 * 4 + k) * 128 + wave * 8) * 1024;
            let sx = (rank / 2 * 128 + wave * 8) * 128 + k * 32;
            let i = if qy { 12 } else { 5 };
            assert_eq!(at(i), (80 * MIB + grouped(d, x, aux, false), gemm + wave * 8 * 1056));
            assert_eq!(at(i + 1), (84 * MIB + grouped(d, sx, aux, true), gemm + 128 * 1056 + wave * 8 * 32));
            if !qy || self.tid != 0 { return; }
            // A quad's contiguous multicast pieces may not overlap at either
            // endpoint. Account for hardware padding in the LDS intervals.
            let slab = ((rank * 16 + w) / 40).min(2);
            let mut sources = Vec::new();
            for (first, pieces, start, step) in [(4, 8, mla, 16640), (14, 13, gemm, 17408)] {
                let mut end = start;
                for r in 0..pieces {
                    let (src, dst) = at(first + r as usize);
                    let (u, inner, len) = if first == 4 {
                        (204 + 128 * (w / 4 % 2) + rank * 16 + w / 8 * 8 + r, 0, SLOT)
                    } else if r < 12 { (468 + 12 * slab + r, 0, SLOT) }
                    else { (504 + slab / 2, slab % 2 * 6144, 6144) };
                    assert_eq!((src, dst), (pair(d, u, aux) + inner, start + r * step));
                    assert_eq!(dst, end);
                    end += if len == SLOT { step } else { len };
                    sources.push((src, src + len));
                }
                assert_eq!(end - start, if first == 4 { 128 * 1040 } else { 128 * (12 * 136 + 48) });
            }
            sources.sort_unstable();
            assert!(sources.windows(2).all(|w| w[0].1 <= w[1].0));
        }
    }

    pub(super) fn check_addresses(f: &Function, defs: &Defs<'_>, qy: bool) {
        let a = collect(f, defs, qy);
        let tile = |name: &str| f.contract.tiles.iter().find(|t| t.name == name).unwrap().base as i32;
        let (gemm, mla) = (tile("GEMM_A"), tile("MLA_Q"));
        let mut memo = vec![(-1, 0); *defs.keys().max().unwrap() as usize + 1];
        let local = [0xd_29a5, 0x1_a53c, 0x15_96ab, 0x6d39_24ab, if qy { 0xad } else { 5 }];
        let masks = [0x1f_ffff, 0x1_ffff, 0x1f_ffff, -1, if qy { 255 } else { 7 }];
        let remote = std::array::from_fn(|i| local[i] ^ masks[i]);
        for words in [local, remote] {
            for (rows, row) in [(128, 0), (128, 6), (125, 6)] {
                memo.fill((-1, 0));
                let input = |id, op: &Op| match op {
                    Op::KernargI32 { offset: 264 } => rows,
                    Op::BufferLoadN { .. } => match a.inputs[&id] { 5 => TAG, i => words[i as usize] },
                    Op::LoadLdsB32 { .. } if a.flags.contains(&id) => 0,
                    Op::AddI32(Opnd::Var(v), Opnd::I32(0)) if *v == a.loops[0] => 0,
                    Op::AddI32(Opnd::Var(v), Opnd::I32(0)) if *v == a.loops[1] => row,
                    _ => panic!("unexpected joint input {id}: {op:?}"),
                };
                // Paired ranks, quad edges, short split, dummy quads and raw S6 nonowners.
                for c in [0, 4, 2, 6, 3, 7, 8, 12, 9, 13, 10, 14, 11, 15] {
                    for w in [0, 3, 4, 7, 8, 9, 10, 15] {
                        let wg = 16 * c + w;
                        for tid in [0, 15, 16, 31, 255, 256, 448, 463, 508, 511] {
                            let mut eval = |v| eval_i32(defs, v, wg, tid, &input, &mut memo);
                            let sample = Sample { wg, tid, rows, row, words };
                            sample.mla(&a, &mut eval, qy);
                            if row == 0 {
                                sample.weights(&a, &mut eval);
                                sample.tensors(&a, &mut eval, qy, gemm, mla);
                            }
                            if rows != 128 || row == 0 { sample.projections(&a, &mut eval, qy); }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn all_dsv41_attn_mono_buckets_compile_and_pass_gfx1250_verifiers() {
    let listed = amdgpu_kernels::gfx1250_kernel_names();
    for name in [
        "dsv41_attn_mono_g1250_cluster_check",
        "dsv41_attn_mono_g1250_bm16",
        "dsv41_attn_mono_g1250_bm48",
        "dsv41_attn_mono_g1250_bm80",
        "dsv41_attn_mono_g1250_bm96",
        "dsv41_attn_mono_g1250_bm128",
    ] {
        assert!(listed.contains(&name), "{name} missing from gfx1250_kernel_names()");
        let f = amdgpu_kernels::kernel_by_name(name).unwrap_or_else(|| panic!("{name}: missing"));
        assert!(f.kd.iter().any(|(k, v)| k == "cluster_dims" && *v == 16), "{name}: missing cluster_dims=16");
        if !name.ends_with("_cluster_check") {
            let mib = if name.ends_with("_bm128") { 90 } else { 68 };
            let scratch = f.contract.extents.iter().find(|e| e.arg == "scratch").unwrap();
            assert_eq!(scratch.alloc, amdgpu_dsl::Ext::c(mib * 1024 * 1024));
        }
        let c = amdgpu_codegen::compile_target(&f, "gfx1250").unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(c.asm.contains("s_barrier_signal -3") && c.asm.contains("s_barrier_wait -3"));
        assert_eq!(c.asm.contains("tensor_load_to_lds"), !name.ends_with("_cluster_check"));
        assert!(c.asm.contains(".cluster_workgroups: 16"), "{name}");
        assert!(c.asm.contains(".max_flat_workgroup_size: 512"), "{name}");
        assert!(c.asm.contains(".group_segment_fixed_size: 327680"), "{name}");
        assert!(c.asm.contains(".private_segment_fixed_size: 0"), "{name}");
        assert!(!c.asm.contains("s_set_vgpr_msb") && !c.asm.contains("ds_permute") && !c.asm.contains("ds_bpermute"), "{name}");
        if !name.ends_with("_cluster_check") {
            assert!(c.asm.contains("HW_REG_WAVE_SCHED_MODE"), "{name}: expected mode2 SCHED_MODE=2 prologue");
            assert!(c.asm.contains("s_wait_alu"), "{name}: expected mode2 s_wait_alu waits");
        }
        let waves_per_simd = ((f.workgroup_size + 31) / 32 + 3) / 4;
        let max_safe_vgprs = ((1024 / waves_per_simd.max(1)) / 16 * 16).min(1024);
        let vgprs = register_count(&c.asm, ".vgpr_count:");
        assert!(
            (1..=max_safe_vgprs).contains(&vgprs),
            "{name}: vgpr_count={vgprs} exceeds persistent co-residency limit {max_safe_vgprs}"
        );
    }

    for name in [
        "dsv41_attn_mono_g1250_bm16_w8",
        "dsv41_attn_mono_g1250_bm48_w8",
        "dsv41_attn_mono_g1250_bm80_w8",
        "dsv41_attn_mono_g1250_bm96_w8",
        "dsv41_attn_mono_g1250_bm128_w8",
    ] {
        let f = amdgpu_kernels::kernel_by_name(name).unwrap_or_else(|| panic!("{name}: missing"));
        for (key, value) in [("cluster_dims", 16), ("sched_xdl_nostall", 1), ("wmma_reuse", 2)] {
            assert!(f.kd.iter().any(|(k, v)| k == key && *v == value), "{name}: missing {key}={value}");
        }
        let bm128 = name.ends_with("_bm128_w8");
        let mib = if bm128 { 90 } else { 68 };
        let scratch = f.contract.extents.iter().find(|e| e.arg == "scratch").unwrap_or_else(|| panic!("{name}: missing scratch"));
        assert_eq!(scratch.alloc, amdgpu_dsl::Ext::c(mib * 1024 * 1024), "{name}");
        let c = amdgpu_codegen::compile_target(&f, "gfx1250").unwrap_or_else(|e| panic!("{name}: {e}"));
        for expected in [
            "s_barrier_signal -3",
            "s_barrier_wait -3",
            "tensor_load_to_lds",
            ".cluster_workgroups: 16",
            ".max_flat_workgroup_size: 256",
            ".group_segment_fixed_size: 327680",
            ".private_segment_fixed_size: 0",
            "HW_REG_WAVE_SCHED_MODE",
            "s_wait_alu",
        ] {
            assert!(c.asm.contains(expected), "{name}: missing {expected}");
        }
        assert!(!c.asm.contains("ds_permute") && !c.asm.contains("ds_bpermute"), "{name}");
        // Eight waves per workgroup: two waves share the 1024 VGPRs on each SIMD.
        let vgprs = register_count(&c.asm, ".vgpr_count:");
        assert!((1..=512).contains(&vgprs), "{name}: expected 1..=512 VGPRs per wave, got {vgprs}");
        if bm128 {
            assert!((257..=512).contains(&vgprs), "{name}: expected 257..=512 VGPRs per wave, got {vgprs}");
            assert!(c.asm.contains("s_set_vgpr_msb"), "{name}: missing s_set_vgpr_msb");
        }
    }
}
