//! The gfx1250 row / token stage library instantiated into the G5 kernel families (`rows::g1250`, `rope::g1250`; docs/g1250-rows.md), checked on the
//! host only (no GPU):
//! * every canonical DSv4 / DSv3 kernel (norm + MX quantization, dual RMSNorm, clamped SwiGLU, QK-norm + RoPE + paged cache; the Small `_w8` / `_s`, the
//!   Medium base and the Large `_nt` regimes) compiles for `gfx1250` through the verifiers (IR verify, GV-STAGE hand-over contracts, tile protocol,
//!   global / tensor bounds, G5 hang rules), assembles in-process to a code object, and its instruction lines encode like the pinned `llvm-mc`;
//! * representative kernels pass the Lean 4 export / check;
//! * every kernel name of `plan_for_target(.., "gfx1250")` and of the `amdgpu_graph::dispatch::g1250_*` rules resolves in `by_name` and compiles.

use amdgpu_graph::dispatch::*;
use std::collections::BTreeSet;
use std::process::Command;

/// The canonical DSv4 / DSv3 widths (norm / quant rows), SwiGLU widths and head shapes.
const NORM_N: [u32; 4] = [1280, 5120, 7168, 4096];
const SWIGLU_D: [u32; 4] = [2304, 3072, 18432, 512];

/// The canonical kernels: every family in every regime for the DSv4 shapes.
fn canonical() -> Vec<String> {
    let mut v = Vec::new();
    for n in NORM_N {
        for sfx in ["_w8", "", "_nt"] {
            v.push(format!("rmsnorm_bf16_g1250_n{n}{sfx}"));
            v.push(format!("add_rmsnorm_bf16_g1250_n{n}{sfx}"));
            for t in ["mxfp8", "mxfp4"] {
                for ps in ["", "preshuf_"] {
                    v.push(format!("rmsnorm_quant_{t}_g1250_{ps}n{n}{sfx}"));
                    v.push(format!("add_rmsnorm_quant_{t}_g1250_{ps}n{n}{sfx}"));
                }
            }
        }
        for sfx in ["", "_nt"] {
            for t in ["mxfp8", "mxfp4"] {
                for ps in ["", "preshuf_"] {
                    v.push(format!("quant_{t}_g1250_{ps}k{n}{sfx}"));
                }
            }
        }
    }
    for (q, kv) in [(1280, 512), (1536, 512)] {
        for sfx in ["_w8", "", "_nt"] {
            v.push(format!("dual_rmsnorm_quant_mxfp8_g1250_q{q}_kv{kv}{sfx}"));
            // aiter's contract: the second slice stays bf16
            v.push(format!("dual_rmsnorm_quant_mxfp8_kbf16_g1250_q{q}_kv{kv}{sfx}"));
        }
        v.push(format!("dual_rmsnorm_quant_mxfp8_g1250_preshuf_q{q}_kv{kv}_w4"));
    }
    // row slots per CTA of the norm kernels, the store-only NT SwiGLU
    for n in [5120, 7168] {
        for sfx in ["_w8_r2", "_w4_r4", "_w4_r8"] {
            v.push(format!("rmsnorm_quant_mxfp8_g1250_n{n}{sfx}"));
            v.push(format!("rmsnorm_bf16_g1250_n{n}{sfx}"));
        }
    }
    // the packed-f32 forms (`_pk`: pk math, in-place convert source, instruction-offset addresses; `_one`: one row per `32 w`-thread CTA): the plain norm of every output / layout, the add form, the dual
    for n in [4096, 5120, 6144, 7168, 8192, 1280] {
        for sfx in ["_pk", "_w4_pk", "_w4_pk_one", "_w4_r2_pk_one", "_w8_pk_one", "_w2_pk_one", "_w8_pk"] {
            v.push(format!("rmsnorm_quant_mxfp8_g1250_n{n}{sfx}"));
        }
    }
    for sfx in ["_w4_pk_one", "_w4_r2_pk_one", "_pk"] {
        v.push(format!("rmsnorm_quant_mxfp4_g1250_n5120{sfx}"));
        v.push(format!("rmsnorm_quant_mxfp8_g1250_preshuf_n5120{sfx}"));
        v.push(format!("rmsnorm_bf16_g1250_n5120{sfx}"));
    }
    for sfx in ["_pk", "_w4_pk_one", "_w8_pk"] {
        v.push(format!("add_rmsnorm_quant_mxfp8_g1250_n5120{sfx}"));
    }
    for (q, kv) in [(1280, 512), (1536, 512)] {
        for sfx in ["_pk", "_w2_pk", "_w4_pk_one", "_w8_pk_one", "_w2_pk_one"] {
            v.push(format!("dual_rmsnorm_quant_mxfp8_kbf16_g1250_q{q}_kv{kv}{sfx}"));
            v.push(format!("dual_rmsnorm_quant_mxfp8_g1250_q{q}_kv{kv}{sfx}"));
        }
    }
    v.push("swiglu_limit_quant_mxfp8_g1250_d18432_sn".to_string());
    for d in SWIGLU_D {
        for sfx in ["_s", "", "_nt"] {
            v.push(format!("swiglu_limit_bf16_g1250_d{d}{sfx}"));
            for t in ["mxfp8", "mxfp4"] {
                for ps in ["", "preshuf_"] {
                    v.push(format!("swiglu_limit_quant_{t}_g1250_{ps}d{d}{sfx}"));
                }
            }
        }
    }
    for style in ["neox", "gptj"] {
        for (h, dn) in [(16, 128), (1, 512), (8, 64), (128, 0), (5, 128)] {
            v.push(format!("qknorm_rope_g1250_{style}_bf16_h{h}_dn{dn}_dr64"));
            for cache in ["bf16", "fp8", "mxfp4"] {
                v.push(format!("qknorm_rope_kvcache_g1250_{style}_{cache}_h{h}_dn{dn}_dr64"));
                // head slots per wave (a head count that is not a multiple of 8 R takes the masked tail)
                for r in [2, 4, 8] {
                    v.push(format!("qknorm_rope_kvcache_g1250_{style}_{cache}_h{h}_dn{dn}_dr64_r{r}"));
                }
            }
        }
    }
    v
}

/// Runs `f` over `items` on all cores; the failures (name, message), sorted.
fn par<T: Sync, F: Fn(&T) -> Result<(), String> + Sync>(items: &[T], f: F) -> Vec<String> {
    let jobs = std::thread::available_parallelism().map_or(4, |n| n.get()).min(items.len().max(1));
    let next = std::sync::atomic::AtomicUsize::new(0);
    let bad = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..jobs {
            s.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(it) = items.get(i) else { break };
                if let Err(e) = f(it) {
                    bad.lock().unwrap().push(e);
                }
            });
        }
    });
    let mut b = bad.into_inner().unwrap();
    b.sort();
    b
}

fn compile(name: &str) -> Result<amdgpu_codegen::Compiled, String> {
    let f = amdgpu_kernels::kernel_by_name(name).ok_or_else(|| format!("{name}: not in the registry"))?;
    amdgpu_codegen::compile_target(&f, "gfx1250").map_err(|e| format!("{name}: {}", e.lines().take(6).collect::<Vec<_>>().join(" | ")))
}

/// The G5 / IR verifiers as the gfx1250 pipeline runs them, reported separately: no error findings (IR verify with GV-STAGE and the tile protocol).
fn verify(name: &str) -> Result<(), String> {
    let f = amdgpu_kernels::kernel_by_name(name).ok_or_else(|| format!("{name}: not in the registry"))?;
    let tgt = amdgpu_codegen::target::by_name("gfx1250").unwrap();
    let rep = amdgpu_codegen::target::with_target(tgt, || amdgpu_codegen::gpu_verify::verify_ir(&f));
    let errs: Vec<String> = rep.findings.iter().filter(|x| x.severity == amdgpu_codegen::gpu_verify::Severity::Error).map(|x| format!("[{}] {}", x.code, x.msg)).collect();
    if errs.is_empty() {
        Ok(())
    } else {
        Err(format!("{name}: {}", errs.join(" | ")))
    }
}

#[test]
fn the_canonical_kernels_compile_verify_and_assemble_for_gfx1250() {
    let names = canonical();
    assert!(names.len() > 250, "{}", names.len());
    let bad = par(&names, |n| {
        let c = compile(n)?;
        assert!(c.asm.contains(".amdhsa_wavefront_size32 1"), "{n}");
        if n.ends_with("_nt") {
            assert!(c.asm.contains("TH_LOAD_NT") || c.asm.contains("TH_STORE_NT"), "{n}: no streaming hint");
        }
        verify(n)?;
        amdgpu_codegen::amdgpu_target::gfx1250_co::assemble(&c.asm).map(|co| assert!(co.len() > 64, "{n}")).map_err(|e| format!("{n}: in-process .co: {e}"))
    });
    assert!(bad.is_empty(), "{} of {} kernels fail:\n{}", bad.len(), names.len(), bad.join("\n"));
}

/// The streaming forms use the non-temporal hints and `s_clause` load groups; the multi-wave forms exchange through LDS; the quad scales are bytes.
#[test]
fn the_regime_forms_have_their_signature_instructions() {
    let asm = |n: &str| compile(n).unwrap_or_else(|e| panic!("{e}")).asm;
    let nt = asm("rmsnorm_quant_mxfp8_g1250_n5120_nt");
    assert!(nt.contains("s_clause") && nt.contains("global_load_b128") && nt.contains("th:TH_LOAD_NT") && nt.contains("th:TH_STORE_NT"), "{nt}");
    let w8 = asm("rmsnorm_quant_mxfp8_g1250_n5120_w8");
    assert!(w8.contains("ds_store_b32") && w8.contains("ds_load_b32") && w8.contains("s_barrier_signal"), "{w8}");
    assert!(w8.contains("v_cvt_scalef32_pk8_fp8_f32") && w8.contains("buffer_store_b8"), "{w8}");
    let q4 = asm("quant_mxfp4_g1250_preshuf_k4096");
    assert!(q4.contains("v_cvt_scalef32_pk8_fp4_bf16"), "the pure quantizer takes the bf16 fast path");
    let rope = asm("qknorm_rope_kvcache_g1250_neox_mxfp4_h16_dn128_dr64");
    assert!(rope.contains("row_xmask:4") || rope.contains("row_xmask"), "{rope}");
    // the Small SwiGLU tile split runs one 256-column step per wave
    let s = asm("swiglu_limit_bf16_g1250_d2304_s");
    let base = asm("swiglu_limit_bf16_g1250_d2304");
    assert!(s.lines().count() * 3 < base.lines().count(), "the _s form is one step: {} vs {} lines", s.lines().count(), base.lines().count());
}

fn mc() -> Option<String> {
    let c = std::env::var("GFX1250_MC").unwrap_or_else(|_| "/opt/rocm/llvm/bin/llvm-mc".into());
    let ok = Command::new(&c).arg("--version").output().map(|o| o.status.success()).unwrap_or(false);
    if !ok {
        eprintln!("SKIPPED: no gfx1250 llvm-mc at {c} (set GFX1250_MC)");
    }
    ok.then_some(c)
}

/// llvm-mc's bytes for each line (one encoding per input line).
fn oracle(mc: &str, lines: &[String]) -> Vec<Vec<u8>> {
    use std::io::Write;
    let mut child = Command::new(mc)
        .args(["-triple=amdgcn-amd-amdhsa", "-mcpu=gfx1250", "-show-encoding"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all((lines.join("\n") + "\n").as_bytes()).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|l| l.split("encoding: [").nth(1))
        .map(|e| e.trim_end_matches(']').split(',').map(|x| u8::from_str_radix(x.trim().trim_start_matches("0x"), 16).unwrap()).collect())
        .collect()
}

#[test]
fn the_emitted_instructions_encode_like_llvm_mc() {
    let Some(mc) = mc() else { return };
    let names = canonical();
    let per: Vec<Vec<String>> = {
        let out = std::sync::Mutex::new(Vec::new());
        par(&names, |n| {
            let c = compile(n)?;
            out.lock().unwrap().push(c.asm.lines().map(|l| l.trim().to_string()).filter(|l| ["s_", "v_", "global_", "ds_", "buffer_"].iter().any(|p| l.starts_with(p)) && !l.starts_with("s_branch") && !l.starts_with("s_cbranch")).collect());
            Ok(())
        });
        out.into_inner().unwrap()
    };
    let lines: Vec<String> = per.into_iter().flatten().collect::<BTreeSet<_>>().into_iter().collect();
    assert!(lines.len() > 500, "{} distinct instruction lines", lines.len());
    let want = oracle(&mc, &lines);
    assert_eq!(want.len(), lines.len(), "llvm-mc gave {} encodings for {} lines", want.len(), lines.len());
    let mut bad = Vec::new();
    for (l, w) in lines.iter().zip(&want) {
        match amdgpu_codegen::amdgpu_target::gfx1250_co::encode_line(l, 0, &|_| Some(0)) {
            Ok(b) if &b == w => {}
            Ok(b) => bad.push(format!("{l}: ours {b:02x?} llvm-mc {w:02x?}")),
            Err(e) => bad.push(format!("{l}: {e}")),
        }
    }
    assert!(bad.is_empty(), "{} of {} lines differ:\n{}", bad.len(), lines.len(), bad.join("\n"));
}

/// The code object of a whole kernel assembled in-process holds the same `.text` as clang's for the same assembly.
#[test]
fn representative_kernels_encode_like_clang() {
    let Some(mc) = mc() else { return };
    let bin = std::path::Path::new(&mc).parent().unwrap().to_path_buf();
    let dir = std::env::temp_dir().join(format!("g1250_rows_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for k in ["rmsnorm_quant_mxfp8_g1250_n5120_w8", "add_rmsnorm_quant_mxfp4_g1250_preshuf_n7168", "dual_rmsnorm_quant_mxfp8_g1250_q1536_kv512_nt", "swiglu_limit_quant_mxfp4_g1250_preshuf_d2304_s", "qknorm_rope_kvcache_g1250_gptj_fp8_h16_dn128_dr64"] {
        let c = compile(k).unwrap_or_else(|e| panic!("{e}"));
        let (s, o, t) = (dir.join(format!("{k}.s")), dir.join(format!("{k}.o")), dir.join(format!("{k}.text")));
        std::fs::write(&s, &c.asm).unwrap();
        let st = Command::new(bin.join("clang")).args(["-x", "assembler", "-target", "amdgcn-amd-amdhsa", "-mcpu=gfx1250", "-c"]).arg(&s).arg("-o").arg(&o).status().unwrap();
        assert!(st.success(), "{k}: clang");
        let st = Command::new(bin.join("llvm-objcopy")).args(["-O", "binary", "--only-section=.text"]).arg(&o).arg(&t).status().unwrap();
        assert!(st.success(), "{k}: objcopy");
        let want = std::fs::read(&t).unwrap();
        let body: String = c.asm.lines().take_while(|l| !l.starts_with(".size")).collect::<Vec<_>>().join("\n");
        let got = amdgpu_codegen::amdgpu_target::gfx1250_co::encode_text(&body).unwrap_or_else(|e| panic!("{k}: {e}"));
        assert_eq!(got, want[..got.len().min(want.len())].to_vec(), "{k}: .text differs");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

// ---- Lean 4 ----

fn lean_env() -> Option<&'static amdgpu_codegen::lean_export::LeanEnv> {
    use amdgpu_codegen::lean_export::{find_formal_dir, lake_bin, prepare_lean_env};
    static ENV: std::sync::OnceLock<Option<amdgpu_codegen::lean_export::LeanEnv>> = std::sync::OnceLock::new();
    ENV.get_or_init(|| {
        let Some(lake) = lake_bin() else {
            eprintln!("SKIPPED: Lean 4 `lake` not found on PATH / ELAN_HOME / AMDC_LEAN_LAKE");
            return None;
        };
        let formal = find_formal_dir().expect("locate formal/lakefile.lean");
        Some(prepare_lean_env(&lake, &formal).expect("`lake --wfail build` in formal/ must succeed"))
    })
    .as_ref()
}

/// Representative kernels of every family and regime pass the Lean 4 export and machine check as one bundle (the protocol of the multi-wave LDS
/// exchange, the register lifetimes of the woven tails, the paged-store descriptors).
#[test]
fn representative_kernels_pass_lean() {
    use amdgpu_codegen::lean_export::{check_lean_with_env, combine_lean_bundles, export_kernel_lean};
    let Some(env) = lean_env() else { return };
    let names = [
        "rmsnorm_bf16_g1250_n5120_w8",
        "add_rmsnorm_quant_mxfp8_g1250_preshuf_n7168_w8",
        "rmsnorm_quant_mxfp4_g1250_n5120",
        "rmsnorm_quant_mxfp8_g1250_preshuf_n5120_nt",
        "quant_mxfp4_g1250_preshuf_k4096",
        "dual_rmsnorm_quant_mxfp8_g1250_q1280_kv512_w8",
        "dual_rmsnorm_quant_mxfp8_g1250_q1536_kv512",
        "swiglu_limit_quant_mxfp8_g1250_d2304_s",
        "swiglu_limit_quant_mxfp4_g1250_preshuf_d18432_nt",
        "qknorm_rope_g1250_neox_bf16_h16_dn128_dr64",
        "qknorm_rope_kvcache_g1250_neox_mxfp4_h16_dn128_dr64",
        "qknorm_rope_kvcache_g1250_gptj_fp8_h1_dn512_dr64",
    ];
    let bundles: Vec<_> = names
        .iter()
        .map(|n| {
            let f = amdgpu_kernels::kernel_by_name(n).unwrap_or_else(|| panic!("missing kernel {n}"));
            export_kernel_lean(&f, "gfx1250").unwrap_or_else(|e| panic!("export_kernel_lean({n}) failed: {e}"))
        })
        .collect();
    let refs: Vec<&_> = bundles.iter().collect();
    check_lean_with_env(env, &combine_lean_bundles(&refs), "g1250_rows_bundle").expect("the representative row kernels must pass Lean 4 verification");
}

// ---- the graph layer ----

/// Every name of the gfx1250 launch plans of the canonical graphs resolves and compiles.
#[test]
fn the_gfx1250_launch_plans_name_buildable_kernels() {
    let names: Vec<String> = amdgpu_graph::fusion::canonical::g1250_op_names().into_iter().collect();
    assert!(names.len() >= 40, "too few planned kernels: {names:?}");
    let bad = par(&names, |n| compile(n).map(|_| ()));
    assert!(bad.is_empty(), "planned kernels that do not build:\n{}", bad.join("\n"));
}

/// Every kernel the `g1250_*` dispatch rules choose over a grid of shapes resolves and compiles.
#[test]
fn the_g1250_dispatch_rules_name_buildable_kernels() {
    let ms = [1u64, 2, 8, 16, 17, 64, 512, 513, 4096, 4097];
    let widths = [512u64, 1024, 1280, 1536, 2048, 2304, 3072, 4096, 5120, 7168, 8192];
    let mut names = BTreeSet::new();
    for &m in &ms {
        for &n in &widths {
            for add in [false, true] {
                names.insert(g1250_rmsnorm_kernel(m, n, add).unwrap());
            }
            for t in ["mxfp8", "mxfp4"] {
                for ps in [false, true] {
                    names.insert(g1250_rmsnorm_quant_kernel(m, n, t, ps).unwrap());
                    names.insert(g1250_add_rmsnorm_quant_kernel(m, n, t, ps).unwrap());
                    names.insert(g1250_quant_kernel(m, n, t, ps).unwrap());
                }
            }
        }
        for (q, kv) in [(1280u64, 512u64), (1536, 512)] {
            for ps in [false, true] {
                names.insert(g1250_dual_rmsnorm_quant_kernel(m, q, kv, "mxfp8", ps).unwrap());
            }
        }
        for d in [512u64, 1024, 1536, 2048, 2304, 3072, 4096, 5120, 7168, 18432] {
            names.insert(g1250_swiglu_kernel(m, d, "bf16", false).unwrap());
            for t in ["mxfp8", "mxfp4"] {
                for ps in [false, true] {
                    names.insert(g1250_swiglu_quant_kernel(m, d, t, ps).unwrap());
                }
            }
        }
    }
    for style in ["neox", "gptj"] {
        for cache in ["none", "bf16", "fp8", "mxfp4"] {
            for (h, dn) in [(16u64, 128u64), (1, 512), (8, 64), (128, 0)] {
                names.insert(g1250_qknorm_rope_cache_kernel(style, cache, h, dn, 64).unwrap());
            }
        }
    }
    let names: Vec<String> = names.into_iter().collect();
    let bad = par(&names, |n| compile(n).map(|_| ()));
    assert!(bad.is_empty(), "{} of {} dispatched kernels do not build:\n{}", bad.len(), names.len(), bad.join("\n"));
}

/// Names outside the families' sets are not kernels (no panic, `None`).
#[test]
fn names_outside_the_set_are_rejected() {
    for n in [
        "rmsnorm_bf16_g1250_n5121",
        "rmsnorm_bf16_g1250_n5120_w3",
        "rmsnorm_bf16_g1250_n5120_s",
        "rmsnorm_bf16_g1250_preshuf_n5120",
        "quant_mxfp8_g1250_k5120_w8",
        "swiglu_limit_bf16_g1250_preshuf_d2304",
        "dual_rmsnorm_quant_mxfp8_g1250_q1280",
        "qknorm_rope_kvcache_g1250_neox_bf16_h8_dn100_dr64",
        "qknorm_rope_kvcache_g1250_neox_bf16_h8_dn128_dr32",
        "qknorm_rope_g1250_neox_fp8_h8_dn128_dr64",
    ] {
        assert!(amdgpu_kernels::kernel_by_name(n).is_none(), "{n} must not be a kernel");
    }
}
