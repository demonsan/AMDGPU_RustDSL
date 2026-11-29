//! Shape templates (`amdc::template`): the oracle of the fast path. For every value of the declared domain a template lookup either declines or returns assembly byte-identical to the full compile; values outside
//! the verified sets (and outside the domain) are never served; a request through a template yields the same `.s`, `.co` and info as the full path.

use amdc::jitc::{compile_in_memory, compile_request, load, Req};
use amdc::template::{build, build_multi, lookup, write};
use amdgpu_codegen::backend::OwnTail;
use amdgpu_codegen::{compile_with_options, CompileOptions};

fn tmp(tag: &str) -> String {
    let d = std::env::temp_dir().join(format!("amdc-tpl-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d.to_string_lossy().to_string()
}

fn full(kernel: &str, p: &str, v: i64) -> Option<String> {
    let (f, _) = load(kernel, &[(p.to_string(), v.to_string())], None).ok()?;
    compile_with_options(&f, &OwnTail, &CompileOptions { verify: true }).ok().map(|c| c.asm)
}

#[test]
fn a_template_serves_exactly_the_full_compile_on_every_value_of_its_domain() {
    let dir = tmp("exh");
    // (kernel, parameter, lo, hi, step, minimum share of the domain that must be served)
    for (k, p, lo, hi, st, min_share) in [("rmsnorm_quant_fp8_n4096", "m", 4, 256, 4, 0.9), ("silu_mul_bf16_d4096", "m", 1, 200, 1, 0.9), ("gemm_a8w8_rowcol_fp8_64", "m", 64, 4096, 64, 0.9), ("pa_decode16_bf16_hd128_p16_f", "H", 1, 130, 1, 0.9)] {
        let (t, n, _, _, _) = build(k, &[], p, lo, hi, st, 8);
        assert!(!t.classes.is_empty(), "{k}: no class");
        write(&dir, &t).unwrap();
        let mut served = 0;
        for i in 0..n as i64 {
            let v = lo + i * st;
            let got = lookup(&dir, k, &[(p.to_string(), v.to_string())], "own");
            if let Some(asm) = got {
                served += 1;
                assert_eq!(Some(asm), full(k, p, v), "{k} {p}={v}: the template differs from the full compile");
            }
        }
        assert!(served as f64 >= min_share * n as f64, "{k}: only {served} of {n} values are served");
        // outside the domain, with another backend or other bindings: never served
        assert!(lookup(&dir, k, &[(p.to_string(), (hi + st * 1000).to_string())], "own").is_none());
        assert!(lookup(&dir, k, &[(p.to_string(), lo.to_string())], "llvm-tail").is_none());
        assert!(lookup(&dir, k, &[(p.to_string(), lo.to_string()), ("zzz".into(), "1".into())], "own").is_none());
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_request_through_a_template_produces_the_outputs_of_the_full_path() {
    let dir = tmp("req");
    let (t, ..) = build("rmsnorm_quant_fp8_n4096", &[], "m", 4, 128, 4, 4);
    write(&format!("{dir}/t"), &t).unwrap();
    let run = |tag: &str, tpl: bool, m: i64| {
        let (s, co, info) = (format!("{dir}/{tag}.s"), format!("{dir}/{tag}.co"), format!("{dir}/{tag}.json"));
        let r = compile_request(&Req {
            kernel: "rmsnorm_quant_fp8_n4096".into(),
            spec: vec![("m".into(), m.to_string())],
            backend: "own".into(),
            out_s: Some(s.clone()),
            co: Some(co.clone()),
            info: Some(info.clone()),
            template_dir: tpl.then(|| format!("{dir}/t")),
            ..Default::default()
        });
        (r.code, r.msg, std::fs::read(&s).unwrap(), std::fs::read(&co).unwrap(), std::fs::read(&info).unwrap())
    };
    for m in [4, 40, 100, 128] {
        let (a, b) = (run("a", true, m), run("b", false, m));
        assert!(a.1.contains("verified shape template") && !b.1.contains("verified shape template"), "m={m}: {} / {}", a.1, b.1);
        assert_eq!((a.0, a.2, a.3, a.4), (b.0, b.2, b.3, b.4), "m={m}");
    }
    // a value outside the domain takes the full path
    let o = run("c", true, 4000);
    assert!(o.0 == 0 && !o.1.contains("verified shape template"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn multi_param_binary_co_templates_match_full_compile_under_one_ms_on_gfx950_and_gfx1250() {
    let dir = tmp("multi");
    // 1) 3-parameter (m, n, k) GEMM template on gfx950 (`m = 64*MT`, `n = 128*NT`, `k = 128*KT`):
    //    8 corner points of `{320, 576} x {1408, 1664} x {2176, 2432}` + interior shapes + power-of-two shapes
    let mut pts_950: Vec<Vec<i64>> = Vec::new();
    for m in [320, 576] {
        for n in [1408, 1664] {
            for k in [2176, 2432] {
                pts_950.push(vec![m, n, k]);
            }
        }
    }
    pts_950.extend([vec![832, 1920, 2688], vec![128, 128, 128], vec![4096, 4096, 1024]]);
    let k950 = "gemm_a8w8_rowcol_fp8_64";
    let (t950, _, ok950, _, _) = build_multi("gfx950", k950, &[], &["m", "n", "k"], &pts_950, 8);
    assert_eq!(ok950, pts_950.len());
    assert!(t950.classes.iter().any(|c| !c.holes.is_empty() && c.bin.as_ref().map_or(false, |b| !b.slots.is_empty())), "must synthesize multi-param affine binary .co slots");
    assert!(t950.classes.iter().all(|c| c.bin.is_some()), "gfx950 multi-param GEMM must synthesize binary .co patch");
    write(&dir, &t950).unwrap();
    for pt in &pts_950 {
        let sp = vec![("m".into(), pt[0].to_string()), ("n".into(), pt[1].to_string()), ("k".into(), pt[2].to_string())];
        let hit = compile_in_memory(&Req { kernel: k950.into(), spec: sp.clone(), backend: "own".into(), template_dir: Some(dir.clone()), ..Default::default() }, true, true, true).unwrap();
        let full = compile_in_memory(&Req { kernel: k950.into(), spec: sp, backend: "own".into(), ..Default::default() }, true, true, true).unwrap();
        assert!(hit.msg.contains("verified shape template"), "expected template hit at {pt:?}, got: {}", hit.msg);
        assert_eq!(hit.asm, full.asm, "asm mismatch at {pt:?}");
        assert_eq!(hit.co, full.co, ".co mismatch at {pt:?}");
        assert_eq!(hit.info, full.info, "info.json mismatch at {pt:?}");
    }

    // 2) gfx1250 shipped MXFP4 GEMM (`PCC_BF16_AB_VL_ZC`): in-process `.co` ELF + 2-parameter `(k, tiles_y)` (with `n=4096, lg_tiles_x=4, ystep=16`) binary template < 1 ms per instance
    let k1250 = "gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_pad272_persist_static_vloop_pre3_vcarry_vlite_wo2_mode2_msbg_sshuf_row1_vrow1_nat_vsch_vrg_zc_xb2_cfe_mulshl_tdmh_whold8_msbtie";
    let fixed_1250 = vec![("ystep".to_string(), "16".to_string()), ("lg_tiles_x".to_string(), "4".to_string()), ("n".to_string(), "4096".to_string())];
    let mut pts_1250: Vec<Vec<i64>> = Vec::new();
    for k in [3072, 5120] {
        for ty in [80, 112] {
            pts_1250.push(vec![k, ty]);
        }
    }
    pts_1250.extend([vec![6144, 144], vec![4096, 16], vec![8192, 32], vec![8192, 64]]);
    let (t1250, _, ok1250, sz1250, notes1250) = build_multi("gfx1250", k1250, &fixed_1250, &["k", "tiles_y"], &pts_1250, 8);
    assert_eq!(ok1250, pts_1250.len());
    assert!(t1250.classes.iter().any(|c| !c.holes.is_empty() && c.bin.as_ref().map_or(false, |b| !b.slots.is_empty())), "gfx1250 MXFP4 GEMM must synthesize affine binary .co slots: classes={} sizes={sz1250:?} notes={notes1250:?} ledgers={:?} co_lens={:?}", t1250.classes.len(), t1250.classes.iter().map(|c| c.ledger).collect::<Vec<_>>(), t1250.classes.iter().map(|c| c.bin.as_ref().map(|b| b.base_co.len())).collect::<Vec<_>>());
    assert!(t1250.classes.iter().all(|c| c.bin.is_some()), "gfx1250 MXFP4 GEMM must synthesize binary .co patch");
    write(&dir, &t1250).unwrap();
    for pt in &pts_1250 {
        let mut sp = fixed_1250.clone();
        sp.extend([("k".into(), pt[0].to_string()), ("tiles_y".into(), pt[1].to_string())]);
        let hit = compile_in_memory(&Req { kernel: k1250.into(), target: "gfx1250".into(), spec: sp.clone(), backend: "own".into(), template_dir: Some(dir.clone()), ..Default::default() }, true, true, true).unwrap();
        let full = compile_in_memory(&Req { kernel: k1250.into(), target: "gfx1250".into(), spec: sp, backend: "own".into(), ..Default::default() }, true, true, true).unwrap();
        assert!(hit.msg.contains("verified shape template"));
        assert_eq!(hit.asm, full.asm, "gfx1250 asm mismatch at {pt:?}");
        assert_eq!(hit.co, full.co, "gfx1250 .co mismatch at {pt:?}");
        assert_eq!(hit.info, full.info, "gfx1250 info.json mismatch at {pt:?}");
        let co = hit.co.as_ref().unwrap();
        assert_eq!(&co[0..4], b"\x7fELF");
        assert_eq!(u16::from_le_bytes([co[18], co[19]]), 0xe0); // EM_AMDGPU
        assert_eq!(u32::from_le_bytes([co[48], co[49], co[50], co[51]]) & 0xff, 0x49); // EF_AMDGPU_MACH_AMDGCN_GFX1250
    }

    // 3) Latency check: 64 in-process `.co` + `info.json` instance compilations across both targets must average well under 1.0 ms!
    let t0 = std::time::Instant::now();
    let reps = 64usize;
    for i in 0..reps {
        let pt = &pts_1250[i % pts_1250.len()];
        let mut sp = fixed_1250.clone();
        sp.extend([("k".into(), pt[0].to_string()), ("tiles_y".into(), pt[1].to_string())]);
        let out = compile_in_memory(&Req { kernel: k1250.into(), target: "gfx1250".into(), spec: sp, backend: "own".into(), template_dir: Some(dir.clone()), ..Default::default() }, false, true, true).unwrap();
        assert!(out.co.unwrap().len() > 4096);
    }
    let per_1250_ms = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;
    let t1 = std::time::Instant::now();
    for i in 0..reps {
        let pt = &pts_950[i % pts_950.len()];
        let sp = vec![("m".into(), pt[0].to_string()), ("n".into(), pt[1].to_string()), ("k".into(), pt[2].to_string())];
        let out = compile_in_memory(&Req { kernel: k950.into(), target: "gfx950".into(), spec: sp, backend: "own".into(), template_dir: Some(dir.clone()), ..Default::default() }, false, true, true).unwrap();
        assert!(out.co.unwrap().len() > 1024);
    }
    let per_950_ms = t1.elapsed().as_secs_f64() * 1e3 / reps as f64;
    eprintln!("binary template instance .co latency: gfx1250 MXFP4 GEMM = {per_1250_ms:.4} ms, gfx950 GEMM = {per_950_ms:.4} ms");
    assert!(per_1250_ms < 1.0, "gfx1250 instance compile {per_1250_ms:.3} ms >= 1.0 ms");
    assert!(per_950_ms < 1.0, "gfx950 instance compile {per_950_ms:.3} ms >= 1.0 ms");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn auto_backend_and_corrupted_templates_do_not_serve_wrong_or_unverified_outputs() {
    use amdc::jitc::{compile_in_memory, Req};
    use amdc::template::{build, lookup_fast, write};

    let dir = tmp("template_guards");
    let (t, _, ok, _, _) = build("silu_mul_bf16_d4096", &[], "m", 4, 8, 1, 2);
    assert_eq!(ok, 5);
    write(&dir, &t).unwrap();

    // 1) `silu_mul_bf16_d4096` resolves `auto` -> `llvm-tail` on gfx950, so `backend: "own"` must hit the template while `backend: "auto"` must NOT hit the `"own"` template.
    let sp = vec![("m".into(), "6".into())];
    let hit_own = compile_in_memory(&Req { kernel: "silu_mul_bf16_d4096".into(), spec: sp.clone(), backend: "own".into(), template_dir: Some(dir.clone()), ..Default::default() }, true, false, true).unwrap();
    assert!(hit_own.msg.contains("verified shape template"));
    assert!(hit_own.info.as_deref().unwrap().contains("\"backend\":\"own\""));
    if let Ok(out_auto) = compile_in_memory(&Req { kernel: "silu_mul_bf16_d4096".into(), spec: sp.clone(), backend: "auto".into(), template_dir: Some(dir.clone()), ..Default::default() }, true, false, true) {
        assert!(!out_auto.msg.contains("verified shape template"), "`auto` on an llvm-tail kernel must not serve an `own` template");
        assert!(out_auto.info.as_deref().unwrap().contains("\"backend\":\"llvm-tail\""));
    }

    // 2) Corrupting any byte in the `.tpl` file invalidates its SHA-256 digest: `lookup_fast` returns `None` (no panic) and `compile_in_memory` falls back to the full compile.
    let bad_dir = tmp("template_corrupt");
    write(&bad_dir, &t).unwrap();
    for ent in std::fs::read_dir(&bad_dir).unwrap().flatten() {
        let p = ent.path();
        if p.extension().and_then(|e| e.to_str()) == Some("tpl") {
            let mut s = std::fs::read_to_string(&p).unwrap();
            s.push_str("\n# tampered\n");
            std::fs::write(&p, s).unwrap();
        }
    }
    assert!(lookup_fast(&bad_dir, "gfx950", "silu_mul_bf16_d4096", &sp, "own", true, true).is_none());
    let fallback = compile_in_memory(&Req { kernel: "silu_mul_bf16_d4096".into(), spec: sp, backend: "own".into(), template_dir: Some(bad_dir.clone()), ..Default::default() }, true, true, true).unwrap();
    assert!(!fallback.msg.contains("verified shape template"), "corrupted template must fall back to full compile");
    assert_eq!(fallback.asm, hit_own.asm);

    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&bad_dir);
}