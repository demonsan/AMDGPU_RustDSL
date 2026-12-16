//! The op graph (amdgpu_graph::opgraph): JSON round trip, computed boundary classes, cuts (C4 edges, scope / budget checks), the review text.
use amdgpu_graph::opgraph::json::Json;
use amdgpu_graph::opgraph::*;

fn node(id: &str, prim: Prim, stage: &str, vgprs: u32) -> Node {
    Node { id: id.into(), prim, stage: stage.into(), params: vec![("k".into(), Val::Int(256)), ("act".into(), Val::Str("relu".into()))], resources: Resources { vgprs, agprs: 0, lds_bytes: 1024, barriers: 0 }, roles: vec!["all".into()], barrier_phase: 0, phase: Phase::Loop, hook: None }
}

fn frag(name: &str, table: Vec<i64>) -> FragLayout {
    FragLayout { name: name.into(), threads: 64, values: 8, elem_bits: 32, table }
}
fn identity() -> Vec<i64> {
    (0..64 * 8).collect()
}
/// lane t holds what lane t ^ 1 held (a quad-local swap)
fn swapped() -> Vec<i64> {
    (0..64 * 8).map(|i| { let (t, v) = (i % 64, i / 64); (t ^ 1) + 64 * v }).collect()
}

fn edge(name: &str, from: Option<&str>, to: &[&str], hint: Option<Class>) -> Edge {
    Edge { name: name.into(), from: from.map(|s| s.into()), to: to.iter().map(|s| s.to_string()).collect(), dtype: "f32".into(), shape: vec![32, 64], layout: "row-major".into(), producer: None, consumer: None, scope: Scope::Wave, store: Store::Vgpr, class_hint: hint, abi: None, carried: false }
}

/// x -> A -> h -> E -> g -> B -> y
fn chain() -> Graph {
    let mut e1 = edge("h", Some("A"), &["E"], None);
    e1.producer = Some(frag("h", identity()));
    e1.consumer = Some(frag("h", identity()));
    let mut x = edge("x", None, &["A"], None);
    x.abi = Some((0, 8));
    x.class_hint = Some(Class::C4);
    let mut y = edge("y", Some("B"), &[], None);
    y.abi = Some((24, 8));
    Graph { name: "chain".into(), attrs: vec![("threads".into(), Val::Int(256))], nodes: vec![node("A", Prim::A, "gemm", 100), node("E", Prim::E, "map", 20), node("B", Prim::A, "gemm", 100)], edges: vec![x, e1, edge("g", Some("E"), &["B"], Some(Class::C0)), y], groups: Vec::new() }
}

#[test]
fn json_round_trips() {
    let g = chain();
    let s = g.to_json_string();
    let back = Graph::from_json_str(&s).expect("parses");
    assert_eq!(back, g);
    assert_eq!(back.to_json_string(), s, "the text form is stable");
    assert!(Json::parse("{\"a\": [1, 2, {\"b\": \"x\\ny\"}], \"c\": true, \"d\": null}").is_ok());
    assert!(Json::parse("{\"a\": 1,}").is_err());
}

#[test]
fn the_class_is_computed_from_the_layouts() {
    let g = chain();
    assert_eq!(g.class(g.edge("h").unwrap()).unwrap(), Class::C0);
    let mut e = g.edge("h").unwrap().clone();
    e.consumer = Some(frag("h", swapped()));
    let c = g.class(&e).unwrap();
    assert!(c > Class::C0 && c < Class::C3, "a lane swap inside a quad is a cross-lane class, got {c:?}");
    e.class_hint = Some(Class::C0);
    assert!(g.class(&e).unwrap_err().contains("declared class C0"), "a hint that disagrees with the layouts is an error");
    let mut bare = edge("z", Some("A"), &["E"], None);
    bare.class_hint = None;
    assert!(g.class(&bare).is_err(), "no layouts and no hint");
}

#[test]
fn a_single_kernel_cut_keeps_every_edge_on_chip() {
    let g = chain();
    let cut = Cut { kernels: vec![KernelCut { name: "all".into(), nodes: vec!["B".into(), "A".into(), "E".into()] }] };
    let r = g.evaluate_cut(&cut, Budget::default()).expect("fits");
    assert_eq!(r.kernels.len(), 1);
    assert_eq!(r.kernels[0].stages, vec!["A", "E", "B"], "dependence order, whatever the cut lists");
    assert!(r.cut_edges.is_empty());
    assert_eq!(r.kernels[0].internal.iter().map(|e| (e.tensor.as_str(), e.class)).collect::<Vec<_>>(), vec![("h", Class::C0), ("g", Class::C0)]);
    assert_eq!(r.kernels[0].inputs, vec!["x"]);
    assert_eq!(r.kernels[0].outputs, vec!["y"]);
    assert_eq!(r.kernels[0].resources.vgprs, 100, "the largest stage footprint");
    let text = r.text(&g);
    assert!(text.contains("on-chip h A -> E : C0 (wave)") && text.contains("kernel all"), "{text}");
}

#[test]
fn cutting_an_edge_makes_it_c4_and_splits_the_kernels() {
    let g = chain();
    let cut = Cut { kernels: vec![KernelCut { name: "k1".into(), nodes: vec!["A".into(), "E".into()] }, KernelCut { name: "k2".into(), nodes: vec!["B".into()] }] };
    let r = g.evaluate_cut(&cut, Budget::default()).unwrap();
    assert_eq!(r.cut_edges.len(), 1);
    assert_eq!((r.cut_edges[0].tensor.as_str(), r.cut_edges[0].class), ("g", Class::C4));
    assert_eq!(r.kernels[0].outputs, vec!["g"]);
    assert_eq!(r.kernels[1].inputs, vec!["g"]);
}

#[test]
fn scope_and_budget_and_coverage_are_checked() {
    let mut g = chain();
    let one = Cut { kernels: vec![KernelCut { name: "all".into(), nodes: vec!["A".into(), "E".into(), "B".into()] }] };
    // a tensor that may not stay on chip must be cut
    g.edges[2].scope = Scope::None;
    assert!(g.evaluate_cut(&one, Budget::default()).unwrap_err().contains("may not stay on chip"));
    g.edges[2].scope = Scope::Grid;
    assert!(g.evaluate_cut(&one, Budget::default()).unwrap_err().contains("grid-level"));
    g.edges[2].scope = Scope::Wave;
    // block scope: at least C3
    g.edges[2].scope = Scope::Block;
    let r = g.evaluate_cut(&one, Budget::default()).unwrap();
    assert_eq!(r.kernels[0].internal[1].class, Class::C3);
    g.edges[2].scope = Scope::Wave;
    // budget
    assert!(g.evaluate_cut(&one, Budget { vgprs: 50, ..Budget::default() }).unwrap_err().contains("exceeds the budget"));
    // coverage
    let missing = Cut { kernels: vec![KernelCut { name: "k".into(), nodes: vec!["A".into(), "E".into()] }] };
    assert!(g.evaluate_cut(&missing, Budget::default()).unwrap_err().contains("in no kernel"));
    let twice = Cut { kernels: vec![KernelCut { name: "k".into(), nodes: vec!["A".into(), "E".into(), "B".into()] }, KernelCut { name: "j".into(), nodes: vec!["A".into()] }] };
    assert!(g.evaluate_cut(&twice, Budget::default()).unwrap_err().contains("two kernels"));
}

#[test]
fn structural_errors() {
    let mut g = chain();
    g.edges.push(edge("h", Some("A"), &["E"], Some(Class::C0)));
    assert!(g.validate().unwrap_err().contains("duplicate tensor"));
    let mut g = chain();
    g.edges.push(edge("back", Some("B"), &["A"], Some(Class::C0)));
    assert!(g.validate().unwrap_err().contains("cycle"));
    let mut g = chain();
    g.edges[1].to = vec!["nope".into()];
    assert!(g.validate().unwrap_err().contains("unknown consumer"));
}

// ---------------------------------------------------------------- skeleton generation: weave groups and cut-edge slots

use amdgpu_graph::opgraph::skeleton::generate as generate_with;
use amdgpu_stage::stage::{Prim as StagePrim, StageDesc};

/// The stage registry the generator consults for its `move.*` suggestions (the shipped one lives in `amdgpu-kernels`; the keys the tests need are listed here).
fn reg() -> Vec<StageDesc> {
    [("move.row_frags", StagePrim::M), ("move.lds_image", StagePrim::M), ("map.store_bf16", StagePrim::E), ("map.epilogue_chain", StagePrim::E)]
        .iter()
        .map(|&(key, prim)| StageDesc { key, prim, params: &[], doc: "" })
        .collect()
}
fn generate(g: &Graph, kernel: &str, nodes: &[&str], graph_file: &str) -> Result<String, String> {
    generate_with(g, kernel, nodes, graph_file, &reg())
}

fn two_stage_graph() -> Graph {
    // the FMHA shape: v_phase = softmax (sm), m_phase = pv + qk woven by one weaver; qk produces the S of the NEXT iteration (loop-carried edge s)
    let mut g = chain();
    g.nodes = vec![node("sm", Prim::O, "online.softmax", 40), node("pv", Prim::A, "mma.pv", 100), node("qk", Prim::A, "mma.qk", 100)];
    g.edges = vec![
        { let mut e = edge("x", None, &["qk"], Some(Class::C4)); e.abi = Some((0, 8)); e },
        { let mut e = edge("s", Some("qk"), &["sm"], Some(Class::C0)); e.carried = true; e },
        edge("p", Some("sm"), &["pv"], Some(Class::C0)),
        { let mut e = edge("o", Some("pv"), &[], Some(Class::C4)); e.abi = Some((8, 8)); e },
    ];
    g.groups = vec![Group { name: "m_phase".into(), label: "m_phase".into(), nodes: vec!["pv".into(), "qk".into()] }];
    g
}

#[test]
fn a_weave_group_is_one_slot_with_a_default_composition_and_member_constructors() {
    let mut g = two_stage_graph();
    g.validate().unwrap();
    let text = generate(&g, "attn", &["sm", "pv", "qk"], "attn.graph.json").unwrap();
    assert!(text.contains("fn m_phase(&mut self, b: &mut FnBuilder, cx: &mut Self::Cx) {"), "{text}");
    assert!(text.contains("amdgpu_stage::stage::compose(\"m_phase\", vec![self.pv_stage(&*cx), self.qk_stage(&*cx)])"), "{text}");
    assert!(text.contains("fn qk_stage<'a>(&'a self, cx: &'a Self::Cx) -> amdgpu_stage::stage::StageInst<'a>;"), "{text}");
    assert!(!text.contains("fn qk(&mut self") && !text.contains("fn pv(&mut self"), "grouped nodes have no slots of their own");
    assert!(text.find("slots.sm(b, &mut cx);").unwrap() < text.find("slots.m_phase(b, &mut cx);").unwrap(), "{text}");
    assert_eq!(text, generate(&g, "attn", &["sm", "pv", "qk"], "attn.graph.json").unwrap(), "deterministic");
    assert_eq!(Graph::from_json_str(&g.to_json_string()).unwrap(), g, "groups survive the JSON round trip");
    // the members must be consecutive in the dependence order
    let mut far = g.clone();
    far.nodes.push(node("post", Prim::E, "map.epilogue_chain", 10));
    far.edges.push(edge("q", Some("pv"), &["post"], Some(Class::C0)));
    far.edges.push(edge("r", Some("post"), &["qk"], Some(Class::C0)));
    assert!(generate(&far, "attn", &["sm", "pv", "qk", "post"], "attn.graph.json").unwrap_err().contains("not consecutive"));
    // structural errors
    g.groups[0].nodes = vec!["pv".into()];
    assert!(g.validate().unwrap_err().contains("at least two"));
    g.groups[0].nodes = vec!["pv".into(), "nope".into()];
    assert!(g.validate().unwrap_err().contains("unknown node"));
}

#[test]
fn cut_edges_become_store_and_load_slots() {
    let g = two_stage_graph();
    // kernel a = sm (p leaves, the carried s arrives), kernel b = the m_phase group (p arrives, s leaves)
    let a = generate(&g, "a", &["sm"], "attn.graph.json").unwrap();
    assert!(a.contains("fn store_p(&mut self, _b: &mut FnBuilder, _cx: &mut Self::Cx) {") && a.contains("cut out: p to pv") && a.contains("cut in : s from qk"), "{a}");
    assert!(a.find("slots.load_s(b, &mut cx);").unwrap() < a.find("slots.sm(b, &mut cx);").unwrap(), "the load precedes its first consumer");
    assert!(a.find("slots.sm(b, &mut cx);").unwrap() < a.find("slots.store_p(b, &mut cx);").unwrap(), "the store follows its producer");
    assert!(a.contains("todo!(\"slot load_s") && a.contains("a `move.row_frags` stage"), "the default body names the registry stage: {a}");
    let b = generate(&g, "b", &["pv", "qk"], "attn.graph.json").unwrap();
    assert!(b.contains("fn load_p(") && b.contains("fn store_s(") && b.contains("fn m_phase("), "{b}");
    assert!(b.find("slots.load_p(b, &mut cx);").unwrap() < b.find("slots.m_phase(b, &mut cx);").unwrap());
    assert!(b.find("slots.m_phase(b, &mut cx);").unwrap() < b.find("slots.store_s(b, &mut cx);").unwrap());
    // a group split by the cut is an error
    assert!(generate(&g, "c", &["sm", "pv"], "attn.graph.json").unwrap_err().contains("split by the cut"));
}

#[test]
fn mono_roofline_tracks_live_l2_max_sync_tier_and_optional_mhc() {
    use SyncTier::{FullChipGlobal as Full, HalfChipLocal as Half};
    let mut g = chain();
    g.attrs.extend([("mode".into(), Val::Str("mono".into())), ("cluster_x".into(), Val::Int(16))]);
    let hot = |name, from, to, tier| {
        let mut e = edge(name, Some(from), &[to], Some(Class::C3));
        e.store = Store::L2Rw(tier);
        e.scope = Scope::Grid;
        e
    };
    g.edges = vec![hot("ae", "A", "E", Half), hot("eb", "E", "B", Half), hot("ab", "A", "B", Full)];
    let evaluate = |g: &Graph| g.evaluate_mono_roofline(Some(64), roofline::HwRates::gfx1250_calibrated()).unwrap();
    let tiers = |g: &Graph| evaluate(g).sync_windows.iter().map(|w| w.tier).collect::<Vec<_>>();
    assert_eq!(tiers(&g), [Half, Full]);
    g.edges.push(hot("ae_full", "A", "E", Full));
    // A's publication now covers the skip edge as well. Order cannot weaken the plan.
    assert_eq!(tiers(&g), [Full, Half]);
    g.edges.reverse();
    assert_eq!(tiers(&g), [Full, Half]);
    let r = evaluate(&g);
    let sync_sum: f64 = r.sync_windows.iter().map(|w| w.sync_ns).sum();
    assert!((r.t_persist_sol_ns - r.t_sol_calibrated_ns - sync_sum).abs() < 1e-6);
    assert_eq!(r.peak_hot_rw_l2_bytes, 4 * 8192);
    g.nodes.push(node("C", Prim::E, "map", 20));
    g.edges.push(hot("bc", "B", "C", Half));
    assert_eq!(evaluate(&g).peak_hot_rw_l2_bytes, 4 * 8192);
    g.nodes.pop();
    g.edges.pop();
    // Partial mono skeleton cuts are rejected!
    assert!(generate(&g, "synth_mono", &["A", "E"], "synth.json").unwrap_err().contains("requires all 3 graph nodes"));
}

#[test]
fn cluster_dependent_graphs_reject_singleton_and_non16_mono_launches() {
    let mut g = chain();
    g.attrs.push(("mode".into(), Val::Str("mono".into())));
    for width in [None, Some(-1), Some(0), Some(1), Some(2), Some(4), Some(8), Some(17)] {
        g.attrs.retain(|(k, _)| k != "cluster_x");
        if let Some(x) = width {
            g.attrs.push(("cluster_x".into(), Val::Int(x)));
        }
        assert!(g.validate().unwrap_err().contains("cluster_x"), "width {width:?} should fail mono validation");
    }
    g.attrs.retain(|(k, _)| k != "cluster_x");
    g.attrs.push(("cluster_x".into(), Val::Int(16)));
    g.validate().unwrap();

    g.attrs.push(("cluster_y".into(), Val::Int(2)));
    assert!(g.validate().is_err());
    // Non-mono multicast graph still allows 2..=16 and rejects 0/1/17!
    g.attrs.clear();
    g.edges[1].store = Store::ClusterMcast(SyncTier::SeCluster);
    for bad in [None, Some(0), Some(1), Some(17)] {
        g.attrs.retain(|(k, _)| k != "cluster_x");
        if let Some(x) = bad {
            g.attrs.push(("cluster_x".into(), Val::Int(x)));
        }
        assert!(g.validate().unwrap_err().contains("cluster_x"));
    }
    g.attrs.retain(|(k, _)| k != "cluster_x");
    g.attrs.push(("cluster_x".into(), Val::Int(4)));
    g.validate().unwrap();
}

#[test]
fn mono_contract_at_nominal_clock_is_continuous_and_distinct_from_mixed_calibration() {
    let mut g = chain();
    // Keep the composite SOL compute-bound so a WMMA jump is visible even after JSON rounding.
    g.nodes[0].params.push(("flops".into(), Val::Int(100_000_000_000)));
    let base = roofline::HwRates::gfx1250_calibrated();
    let nominal = base.at_clock_ghz(2.40);
    let nearby = base.at_clock_ghz(2.3999);
    assert!((nominal.wmma_fp8_flops / nearby.wmma_fp8_flops - 1.0).abs() < 5e-5);
    assert!((nominal.wmma_bf16_flops / nearby.wmma_bf16_flops - 1.0).abs() < 5e-5);

    let buckets = [(128, 1.0)];
    let expected = |rates| {
        let report = g.evaluate_mono_roofline(Some(128), rates).unwrap();
        format!("\"freq_sol_us\": {:.2}", report.t_freq_aware_sol_ns / 1e3)
    };
    assert_ne!(expected(base), expected(nominal));
    let default = roofline::emit_kloop_contract_json(&g, &buckets, 0.90).unwrap();
    assert!(default.contains(&expected(base)));
    assert!(default.contains("\"wmma_clk_ghz\": 2.17"), "{default}");
    let mixed = g.evaluate_mono_roofline(Some(128), base).unwrap().text();
    assert!(mixed.contains("SCLK = 2.40 GHz, WMMA = 2.17 GHz / nominal 2.40 GHz"));
    for rates in [nominal, nearby] {
        let json = roofline::emit_kloop_contract_json_at_clk(&g, &buckets, 0.90, rates.eval_clk_ghz).unwrap();
        assert!(json.contains(&expected(rates)), "{json}");
        assert!(json.contains("\"wmma_clk_ghz\": 2.40"), "{json}");
    }
}

#[test]
fn mono_roofline_labels_only_nonzero_stage_scratch() {
    for key in ["stage_rw_bytes", "stage_rw_bytes_per_row"] {
        let mut g = chain();
        let report = |g: &Graph| g.evaluate_mono_roofline(Some(64), roofline::HwRates::gfx1250_calibrated()).unwrap().text();
        assert!(report(&g).contains("live RW edges (excl. stage scratch)"));
        g.nodes[0].params.push((key.into(), Val::Int(0)));
        assert!(report(&g).contains("live RW edges (excl. stage scratch)"));
        g.nodes[1].params.push((key.into(), Val::Int(1024)));
        assert!(report(&g).contains("live RW L2 (edges + stage scratch)"));
    }
}

#[test]
fn mono_roofline_scales_sclk_terms_while_preserving_mclk_hbm_and_stage_scratch() {
    use SyncTier::FullChipGlobal as Full;
    let mut g = chain();
    g.attrs.extend([
        ("mode".into(), Val::Str("mono".into())),
        ("cluster_x".into(), Val::Int(16)),
        ("l2_cap_bytes".into(), Val::Int(64 * 1024 * 1024)),
    ]);
    g.nodes[0].params.extend([
        ("m".into(), Val::Int(128)),
        ("n".into(), Val::Int(4096)),
        ("k".into(), Val::Int(4096)),
        ("serial_ns".into(), Val::Int(2000)),
        ("stage_rw_bytes_per_row".into(), Val::Int(524_288)),
    ]);
    for e in &mut g.edges {
        if e.from.is_some() && !e.to.is_empty() {
            e.store = Store::L2Rw(Full);
            e.scope = Scope::Grid;
        }
    }

    let base = roofline::HwRates::gfx1250_calibrated();
    let slow = base.at_clock_ghz(1.92);
    let cold = base.at_clock_ghz(1.60);
    // Chaining `at_clock_ghz` must be idempotent for the same target frequency.
    let slow_again = cold.at_clock_ghz(1.92);
    assert!((slow.wmma_fp8_flops - slow_again.wmma_fp8_flops).abs() < 1.0);
    assert!((slow.sync_ns[3] - slow_again.sync_ns[3]).abs() < 1e-9);
    // MCLK-governed HBM bandwidth stays invariant across SCLK throttling.
    assert_eq!(base.hbm_sol_read_bps, slow.hbm_sol_read_bps);
    assert_eq!(base.hbm_write_bps, slow.hbm_write_bps);

    let r_nom = g.evaluate_mono_roofline(Some(128), base).unwrap();
    let r_slow = g.evaluate_mono_roofline(Some(128), slow).unwrap();
    let r_cold = g.evaluate_mono_roofline(Some(128), cold).unwrap();
    // 128 * 512 KiB = 64 MiB intra-stage scratch + live edge > 64 MiB L2 cap -> spills to HBM!
    assert!(r_nom.l2_spills_to_hbm);
    assert_eq!(r_nom.t_sol_calibrated_ns, r_slow.t_sol_calibrated_ns);
    assert!(r_nom.t_wmma_ns < r_slow.t_wmma_ns && r_slow.t_wmma_ns < r_cold.t_wmma_ns);
    assert!(r_nom.t_freq_aware_sol_ns < r_slow.t_freq_aware_sol_ns && r_slow.t_freq_aware_sol_ns < r_cold.t_freq_aware_sol_ns);

    // Compressing intra-stage scratch by 2x (bf16 vs f32 = 256 KiB/row -> 32 MiB) eliminates L2 spill.
    g.nodes[0].params.retain(|(k, _)| k != "stage_rw_bytes_per_row");
    g.nodes[0].params.push(("stage_rw_bytes_per_row".into(), Val::Int(262_144)));
    assert!(!g.evaluate_mono_roofline(Some(128), slow).unwrap().l2_spills_to_hbm);
}
