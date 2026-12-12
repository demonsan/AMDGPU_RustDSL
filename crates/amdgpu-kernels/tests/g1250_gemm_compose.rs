//! The gfx1250 GEMM / epilogue stage library instantiated into the G1 kernel families (`gemm::g1250`, docs/g1250-gemm-compose.md), checked on the host only (no GPU):
//! * every kernel family (`gemm_a8w8_mxfp8`, `gemm_a8w4_mxfp`, `gemm_a4w4_mxfp4` at `K % 256 == 0`, `gemm_a16w16_bf16`, `router_gemv_bf16`, `bmm_*`, `gemm_splitk_reduce_g1250`) in the
//!   S / M / L tiles and the `_splitk` / `_bias` / `_bias_add` / `_qfp8` / `_qfp4` epilogue forms compiles for `gfx1250` through the verifiers (IR verify, GV-STAGE hand-over contracts,
//!   tile protocol of the TDM rings, global / tensor bounds, G5 hang rules), assembles in-process to a code object, and its instruction lines encode like the pinned `llvm-mc`;
//! * representative kernels pass the Lean 4 export / check (`ProtoSafe` of the TDM LDS rings, `AsmPathSafe` of the emitted assembly);
//! * every kernel name of `plan_for_target(.., "gfx1250")` and of the `amdgpu_graph::dispatch::g1250_gemm_*` rules resolves in `by_name` and compiles.

use amdgpu_graph::dispatch::*;
use std::collections::BTreeSet;
use std::process::Command;

const TILES: [&str; 5] = ["32x128", "64x128", "128x128", "256x128", "256x256_c4x4"];
const SMALL_TILES: [&str; 3] = ["32x128", "64x128", "128x128"];

/// The canonical kernels: every family in every regime and epilogue form.
fn canonical() -> Vec<String> {
    let mut v = Vec::new();
    for t in TILES {
        for sfx in ["", "_splitk", "_bias", "_bias_add"] {
            // (no grid z in a cluster launch: the cluster tile has no split-K form)
            if sfx == "_splitk" && t.contains("_c4x4") {
                continue;
            }
            v.push(format!("gemm_a8w8_mxfp8_g1250_{t}{sfx}"));
            v.push(format!("gemm_a8w4_mxfp_g1250_{t}{sfx}"));
            v.push(format!("gemm_a16w16_bf16_g1250_{t}{sfx}"));
        }
        for sfx in ["_qfp8", "_qfp4"] {
            v.push(format!("gemm_a8w8_mxfp8_g1250_{t}{sfx}"));
        }
    }
    for t in SMALL_TILES {
        for sfx in ["", "_splitk", "_bias", "_bias_add"] {
            v.push(format!("gemm_a4w4_mxfp4_g1250_{t}{sfx}"));
        }
        v.push(format!("bmm_a8w8_mxfp8_g1250_{t}"));
        v.push(format!("bmm_a16w16_bf16_g1250_{t}"));
    }
    for n in [128, 256, 384] {
        for k in [2560, 5120, 7168] {
            v.push(format!("router_gemv_bf16_g1250_n{n}_k{k}"));
            v.push(format!("router_gemv_bf16_g1250_n{n}_k{k}_bf16"));
        }
    }
    for s in 2..=16 {
        v.push(format!("gemm_splitk_reduce_g1250_s{s}"));
        v.push(format!("gemm_splitk_reduce_g1250_s{s}_w8"));
    }
    // the atomic split-K epilogue (`_splitka`: every split adds its bf16 tile into the zeroed C with `global_atomic_pk_add_bf16`) and the kernel that zeroes C
    v.push("gemm_zero_g1250_bf16".to_string());
    for base in ["gemm_a8w8_mxfp8", "gemm_a8w4_mxfp", "gemm_a4w4_mxfp4"] {
        for t in ["32x128", "64x128", "128x128"] {
            for sfx in ["_splitka", "_splitka_r3_la", "_splitka_r3_la_k2", "_splitka_r3_la_bps"] {
                if base == "gemm_a4w4_mxfp4" && sfx.ends_with("_k2") {
                    continue;
                }
                v.push(format!("{base}_g1250_{t}{sfx}"));
            }
        }
    }
    for t in ["64x128w4", "128x128w4"] {
        v.push(format!("gemm_a8w8_mxfp8_g1250_{t}_splitka_r3_la_bps"));
    }
    // the shuffled-scale (`_ssh`) forms: 128-byte scale tiles
    for base in ["gemm_a8w8_mxfp8", "gemm_a8w4_mxfp"] {
        for t in ["128x128w4", "256x128w4", "256x256w4"] {
            for sfx in ["_r3_la_ssh", "_r3_la_bps_ps_ssh", "_r4_la_bps_ps_ssh"] {
                v.push(format!("{base}_g1250_{t}{sfx}"));
            }
        }
    }
    for base in ["gemm_a8w8_mxfp8", "gemm_a8w4_mxfp"] {
        for t in ["32x128", "64x128", "128x128", "256x128", "64x128w4"] {
            for sfx in ["_r3_la_ssh", "_splitk_r3_la_ssh", "_ssh"] {
                v.push(format!("{base}_g1250_{t}{sfx}"));
            }
        }
        v.push(format!("{base}_g1250_128x128_splitka_r3_la_ssh"));
    }
    // the batched FP8 GEMM with the whole K = 512 range in ONE ring slot (`_k4`) and the larger batched tiles
    for t in ["32x128", "64x64", "64x128", "64x128w4"] {
        v.push(format!("bmm_a8w8_mxfp8_g1250_{t}_k4"));
        v.push(format!("bmm_a8w8_mxfp8_g1250_{t}_k4_bps"));
    }
    for t in ["64x128", "128x128", "256x128", "64x128w4", "128x128w4", "256x128w4"] {
        v.push(format!("bmm_a8w8_mxfp8_g1250_{t}_la_k2"));
        v.push(format!("bmm_a8w8_mxfp8_g1250_{t}_k2"));
    }
    // the deeper ring with relaxed tensor waits (`_r3`), the A-fragment look-ahead (`_la`) and the split cluster barrier (`_sp`): every tile of the four GEMM families, the split-K and batched forms
    for t in TILES {
        for ring in ["_r3", "_la", "_r3_la"] {
            for base in ["gemm_a8w8_mxfp8", "gemm_a8w4_mxfp", "gemm_a16w16_bf16"] {
                v.push(format!("{base}_g1250_{t}{ring}"));
            }
            if SMALL_TILES.contains(&t) {
                v.push(format!("gemm_a4w4_mxfp4_g1250_{t}{ring}"));
                v.push(format!("gemm_a8w8_mxfp8_g1250_{t}_splitk{ring}"));
                v.push(format!("gemm_a4w4_mxfp4_g1250_{t}_splitk{ring}"));
                v.push(format!("bmm_a8w8_mxfp8_g1250_{t}{ring}"));
                v.push(format!("bmm_a16w16_bf16_g1250_{t}{ring}"));
            }
        }
    }
    for sfx in ["_r3_sp", "_sp_la", "_r3_sp_la", "_r3_la_m2_xb", "_co", "_r3_la_co"] {
        v.push(format!("gemm_a8w8_mxfp8_g1250_256x256_c4x4{sfx}"));
    }
    // cooperative whole-tile loads (one tensor load per wave), 256 K per ring slot (`_k2`: the FP8 families, no cluster tile) and the scheduling options
    for base in ["gemm_a8w8_mxfp8", "gemm_a8w4_mxfp"] {
        for t in ["32x128", "64x128", "128x128", "256x128"] {
            for sfx in ["_co", "_r3_la_co", "_la_k2", "_k2"] {
                v.push(format!("{base}_g1250_{t}{sfx}"));
            }
            if t != "256x128" {
                v.push(format!("{base}_g1250_{t}_r3_la_k2"));
                v.push(format!("{base}_g1250_{t}_splitk_r3_la_k2"));
                v.push(format!("{base}_g1250_{t}_splitk_co"));
            }
        }
        v.push(format!("{base}_g1250_128x128_r3_la_m2_xb"));
    }
    v.push("gemm_a8w4_mxfp_g1250_256x256_c4x4_co".to_string());
    // the 8-wave `256x256` tile (2 x 4 waves, 512 VGPRs per wave) and the LDS segment separation (`_seg`: A and B ring slots in different 64 KB LDS segments)
    for t in ["256x256w8", "256x256w8_c4x4"] {
        for sfx in ["", "_seg", "_la", "_la_seg", "_bias", "_bias_seg", "_bias_add_la_seg", "_qfp8_seg", "_qfp4_la_seg", "_co", "_r3_la"] {
            v.push(format!("gemm_a8w8_mxfp8_g1250_{t}{sfx}"));
        }
        for sfx in ["", "_la", "_la_seg", "_bias_seg"] {
            v.push(format!("gemm_a16w16_bf16_g1250_{t}{sfx}"));
        }
    }
    // the opt-in forms (docs/g1250-gemm-compose.md section 6; CPU-verified only): the 2 x 2-wave (128-thread) `w4` tiles, the pre-shuffled B (`_bps`: the B ring first in the LDS) and the persistent tile
    // loop (`_ps`) on #1 / #2 / #3, the 4-slot ring (`_r4`), and the skinny `_bps` kernels (split-K, `_k2`)
    for base in ["gemm_a8w8_mxfp8", "gemm_a8w4_mxfp", "gemm_a4w4_mxfp4"] {
        for t in ["64x128w4", "128x128w4", "64x256w4", "128x256w4", "256x128w4", "256x256w4"] {
            for sfx in ["", "_r3_la", "_bps", "_r3_la_bps", "_r4_la_bps", "_r4_la_bps_ps", "_r4_bps_ps", "_la_bps_ps"] {
                v.push(format!("{base}_g1250_{t}{sfx}"));
            }
        }
        for t in ["32x128", "64x128", "128x128"] {
            for sfx in ["_bps", "_r3_la_bps", "_splitk_bps", "_splitk_r3_la_bps", "_r4_la_bps_ps"] {
                v.push(format!("{base}_g1250_{t}{sfx}"));
            }
            if base != "gemm_a4w4_mxfp4" {
                for sfx in ["_r3_la_k2_bps", "_splitk_r3_la_k2_bps"] {
                    v.push(format!("{base}_g1250_{t}{sfx}"));
                }
            }
        }
        v.push(format!("{base}_g1250_64x64_r4_bps"));
    }
    for sfx in ["_bias_r4_la_bps_ps", "_bias_add_r3_bps", "_qfp8_r3_bps", "_qfp4_r3_bps_ps"] {
        v.push(format!("gemm_a8w8_mxfp8_g1250_128x128w4{sfx}"));
        v.push(format!("gemm_a8w8_mxfp8_g1250_256x256w4{sfx}"));
    }
    for t in ["32x128", "64x64", "64x128", "128x128", "64x128w4"] {
        for sfx in ["_r4", "_r3_bps", "_r4_bps", "_bps"] {
            v.push(format!("bmm_a8w8_mxfp8_g1250_{t}{sfx}"));
        }
    }
    v.push("bmm_a16w16_bf16_g1250_64x64_r4_bps".to_string());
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
    assert!(names.len() > 90, "{}", names.len());
    let bad = par(&names, |n| {
        verify(n)?;
        let c = compile(n)?;
        assert!(c.asm.contains(".amdhsa_wavefront_size32 1"), "{n}");
        // the LDS the kernel declares (rings + the epilogue scratch overlaid on them) fits a workgroup's 320 KiB
        let lds = amdgpu_kernels::kernel_by_name(n).unwrap().lds_bytes;
        assert!(lds <= 320 * 1024, "{n}: {lds} bytes of LDS");
        amdgpu_codegen::amdgpu_target::gfx1250_co::assemble(&c.asm).map(|co| assert!(co.len() > 64, "{n}")).map_err(|e| format!("{n}: in-process .co: {e}"))
    });
    assert!(bad.is_empty(), "{} of {} kernels fail:\n{}", bad.len(), names.len(), bad.join("\n"));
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
    assert!(lines.len() > 300, "{} distinct instruction lines", lines.len());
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
    let dir = std::env::temp_dir().join(format!("g1250_gemm_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for k in [
        "gemm_a8w8_mxfp8_g1250_128x128_bias_add",
        "gemm_a8w8_mxfp8_g1250_256x256_c4x4_qfp8",
        "gemm_a8w4_mxfp_g1250_64x128_splitk",
        "gemm_a4w4_mxfp4_g1250_32x128",
        "gemm_a16w16_bf16_g1250_256x128_bias",
        "bmm_a8w8_mxfp8_g1250_64x128",
        "router_gemv_bf16_g1250_n384_k7168",
        "gemm_splitk_reduce_g1250_s8",
        "gemm_a8w8_mxfp8_g1250_256x256w4_r4_la_bps_ps",
        "gemm_a4w4_mxfp4_g1250_256x256w4_r4_la_bps_ps",
        "bmm_a8w8_mxfp8_g1250_64x64_r4_bps",
    ] {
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

/// Representative kernels of every family pass the Lean 4 export and machine check as one bundle: `ProtoSafe` (the TDM LDS rings: produce / consume / barrier protocol of the
/// operand tiles, the private epilogue scratch over the dead rings) and `AsmPathSafe` (the emitted assembly).
#[test]
fn representative_kernels_pass_lean() {
    use amdgpu_codegen::lean_export::{check_lean_with_env, combine_lean_bundles, export_kernel_lean};
    let Some(env) = lean_env() else { return };
    let names = [
        "gemm_a8w8_mxfp8_g1250_128x128",
        "gemm_a8w8_mxfp8_g1250_32x128_splitk",
        "gemm_a8w8_mxfp8_g1250_256x256_c4x4_bias_add",
        "gemm_a8w8_mxfp8_g1250_64x128_qfp4",
        "gemm_a8w4_mxfp_g1250_128x128_bias",
        "gemm_a4w4_mxfp4_g1250_32x128",
        // the CPU-verified opt-in q4 tensor-store kernels: the swapped FP4 x FP8 atom (`ScaleF4F8_16x16x128`) and the cross-tile carry (`GV-TILE-CARRY`, the epilogue staging over the dead slots 2 / 3)
        "gemm_a8w4_mxfp_g1250_256x256w4_c4x4_r4_la_co_bps_ps_q4_ssh_opt_etdm",
        "gemm_a8w8_mxfp8_g1250_256x256w4_c4x4_r4_la_co_bps_ps_q4_ssh_opt_etdm_carry_u4",
        "gemm_a8w4_mxfp_g1250_256x256w4_c4x4_r4_la_co_bps_ps_q4_ssh_opt_etdm_carry_u4_a14",
        "gemm_a16w16_bf16_g1250_256x128",
        "bmm_a8w8_mxfp8_g1250_32x128",
        "router_gemv_bf16_g1250_n256_k5120",
        "gemm_splitk_reduce_g1250_s4",
        // the opt-in forms: the 2 x 2-wave persistent pre-shuffled tiles (`ProtoSafe` of the planar B-first rings and of the tile loop), the skinny `_bps` split-K kernel, the fast batched kernel
        "gemm_a8w8_mxfp8_g1250_256x256w4_r4_la_bps_ps",
        "gemm_a8w4_mxfp_g1250_256x256w4_r4_la_bps_ps",
        "gemm_a4w4_mxfp4_g1250_256x256w4_r4_la_bps_ps",
        "gemm_a8w8_mxfp8_g1250_32x128_splitk_r3_la_k2_bps",
        "bmm_a8w8_mxfp8_g1250_64x64_r4_bps",
    ];
    let chunks: Vec<String> = (0..(names.len() + 1) / 2).map(|i| i.to_string()).collect();
    let bad = par(&chunks, |ci| {
        let i: usize = ci.parse().unwrap();
        let slice = &names[2 * i..(2 * i + 2).min(names.len())];
        let bundles: Vec<_> = slice
            .iter()
            .map(|n| {
                let f = amdgpu_kernels::kernel_by_name(n).ok_or_else(|| format!("missing kernel {n}"))?;
                export_kernel_lean(&f, "gfx1250").map_err(|e| format!("export_kernel_lean({n}) failed: {e}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let refs: Vec<&_> = bundles.iter().collect();
        check_lean_with_env(env, &combine_lean_bundles(&refs), &format!("g1250_gemm_bundle_{i}"))
    });
    assert!(bad.is_empty(), "the representative GEMM kernels must pass Lean 4 verification:\n{}", bad.join("\n"));
}

// ---- the graph layer ----

/// Every name of the gfx1250 launch plans of the canonical graphs resolves and compiles.
#[test]
fn the_gfx1250_launch_plans_name_buildable_kernels() {
    let names: Vec<String> = amdgpu_graph::fusion::canonical::g1250_op_names().into_iter().filter(|n| ["gemm_", "bmm_", "router_"].iter().any(|p| n.starts_with(p))).collect();
    assert!(names.len() >= 30, "too few planned GEMM kernels: {names:?}");
    let bad = par(&names, |n| verify(n).and_then(|_| compile(n).map(|_| ())));
    assert!(bad.is_empty(), "planned kernels that do not build:\n{}", bad.join("\n"));
}

/// Every kernel the `g1250_gemm_*` / `g1250_bmm_*` dispatch rules choose over a grid of shapes resolves and compiles.
#[test]
fn the_g1250_gemm_dispatch_rules_name_buildable_kernels() {
    let ms = [1u64, 8, 16, 17, 32, 33, 64, 65, 128, 512, 513, 1024, 4096, 4224];
    let ns = [128u64, 256, 384, 1024, 1280, 2304, 4096, 5120];
    let ks = [64u64, 128, 256, 512, 1280, 2304, 2560, 5120, 7168];
    let mut names = BTreeSet::new();
    for kind in ["mxfp8", "a8w4", "mxfp4", "bf16", "bf16_router"] {
        for epi in ["", "bias", "bias_add", "qfp8", "qfp4"] {
            for &m in &ms {
                for &n in &ns {
                    for &k in &ks {
                        if let Some(p) = g1250_gemm_config_epi(kind, epi, m, n, k, 256) {
                            names.insert(p.kernel);
                            names.extend(p.reduce);
                            names.extend(p.zero);
                        }
                    }
                }
            }
        }
    }
    for kind in ["mxfp8", "bf16"] {
        for b in [1u64, 64, 128] {
            for &m in &[1u64, 8, 32, 33, 64, 65, 512, 2048] {
                for (n, k) in [(512u64, 128u64), (128, 512), (256, 256)] {
                    names.extend(g1250_bmm_kernel(kind, b, m, n, k));
                }
            }
        }
    }
    // the opt-in plans (`g1250_mx_gemm_ps_plan`, `g1250_bmm_fast_plan`) over the same grids: every kernel they name builds (the shipped rules above are unchanged)
    let mut ps_names = BTreeSet::new();
    for kind in ["mxfp8", "a8w4", "mxfp4"] {
        for &m in &ms {
            for &n in &ns {
                for &k in &ks {
                    if let Some(p) = g1250_mx_gemm_ps_plan(kind, m, n, k, 256) {
                        ps_names.insert(p.kernel);
                        ps_names.extend(p.reduce);
                        ps_names.extend(p.zero);
                        ps_names.extend(p.alternatives);
                    }
                }
            }
        }
    }
    for (b, m, n, k) in [(128u64, 64u64, 128u64, 512u64), (64, 32, 512, 128 * 3), (32, 64, 512, 512), (128, 1024, 128, 1024), (16, 16, 256, 640)] {
        ps_names.extend(g1250_bmm_fast_plan("mxfp8", b, m, n, k, 256).map(|p| p.kernel));
    }
    assert!(ps_names.iter().any(|n| n.ends_with("_bps_ps")) && ps_names.iter().any(|n| n.starts_with("bmm_") && n.ends_with("_r4_bps")), "{ps_names:?}");
    names.extend(ps_names);
    let names: Vec<String> = names.into_iter().collect();
    assert!(names.len() > 60, "{} dispatched GEMM kernels", names.len());
    let bad = par(&names, |n| verify(n).and_then(|_| compile(n).map(|_| ())));
    assert!(bad.is_empty(), "{} of {} dispatched kernels do not build:\n{}", bad.len(), names.len(), bad.join("\n"));
}

/// The 4-quadrant cluster window (`_q4`) and the tensor-store bf16 epilogue (`_etdm`): the promoted Large FP8 kernels, the plain-grid forms and the batched `_etdm` kernels build (verify + compile); the combinations outside
/// the set (`_etdm` on a non-FP8 x FP8 family or a split-K kernel, `_q4` without the relaxed ring, with `_k2`) are not kernels.
#[test]
fn the_q4_and_etdm_kernels_build_and_the_other_combinations_are_rejected() {
    let ok: Vec<String> = [
        "gemm_a8w8_mxfp8_g1250_256x256w4_c4x4_r4_la_co_bps_ps_q4_ssh_opt_etdm",
        "gemm_a8w8_mxfp8_g1250_256x256w4_c4x4_r4_la_co_bps_ps_q4_ssh_opt",
        "gemm_a8w4_mxfp_g1250_256x256w4_c4x4_r4_la_co_bps_ps_q4_ssh_opt",
        // the swapped-operand tensor-store epilogue of the FP8 x FP4 kernel (the atom is issued as FP4 x FP8: `ScaleF4F8_16x16x128`) and the cross-tile carry of both FP8 families
        "gemm_a8w4_mxfp_g1250_256x256w4_c4x4_r4_la_co_bps_ps_q4_ssh_opt_etdm",
        "gemm_a8w4_mxfp_g1250_256x256w4_r4_la_bps_q4_ssh_opt_etdm",
        "gemm_a8w8_mxfp8_g1250_256x256w4_c4x4_r4_la_co_bps_ps_q4_ssh_opt_etdm_carry",
        "gemm_a8w4_mxfp_g1250_256x256w4_c4x4_r4_la_co_bps_ps_q4_ssh_opt_etdm_carry",
        "gemm_a8w8_mxfp8_g1250_256x256w4_r4_la_co_bps_ps_q4_ssh_opt_etdm_carry",
        "gemm_a8w8_mxfp8_g1250_256x256w4_r4_la_co_bps_q4_ssh_opt_etdm",
        "gemm_a8w8_mxfp8_g1250_256x256w4_r3_la_bps_ps_q4_ssh_opt",
        "bmm_a8w8_mxfp8_g1250_32x128_k4_etdm",
        "bmm_a8w8_mxfp8_g1250_64x128_k4_etdm",
        "bmm_a8w8_mxfp8_g1250_128x128_etdm",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    let bad = par(&ok, |n| verify(n).and_then(|_| compile(n).map(|_| ())));
    assert!(bad.is_empty(), "{}", bad.join("\n"));
    for n in [
        "gemm_a16w16_bf16_g1250_128x128_etdm",
        // `_etdm` on the FP8 x FP4 family: one atom per slot only (`_k2` is two), no batch
        "gemm_a8w4_mxfp_g1250_256x256w4_r4_la_k2_bps_q4_ssh_opt_etdm",
        // `_carry` needs the persistent 4-slot pre-shuffled q4 tensor-store kernel on the `256x256w4` tile (and `_etdm` before it)
        "gemm_a8w8_mxfp8_g1250_256x256w4_c4x4_r4_la_co_bps_ps_q4_ssh_opt_carry",
        "gemm_a8w8_mxfp8_g1250_256x256w4_c4x4_r3_la_co_bps_ps_q4_ssh_opt_etdm_carry",
        "gemm_a8w8_mxfp8_g1250_128x256w4_r4_la_bps_ps_q4_ssh_opt_etdm_carry",
        "gemm_a8w8_mxfp8_g1250_256x256w4_c4x4_r4_la_co_bps_q4_ssh_opt_etdm_carry",
        "gemm_a8w4_mxfp_g1250_256x256w4_c4x4_r4_la_co_bps_ps_q4_ssh_opt_carry",
        "gemm_a8w8_mxfp8_g1250_32x128_splitk_etdm",
        "gemm_a8w8_mxfp8_g1250_256x256w4_la_co_bps_ps_q4_ssh",
        "gemm_a8w8_mxfp8_g1250_256x256w4_r4_la_k2_q4",
        "gemm_a4w4_mxfp4_g1250_256x256w4_r4_la_q4",
        "bmm_a8w8_mxfp8_g1250_64x128_r4_q4",
    ] {
        assert!(amdgpu_kernels::kernel_by_name(n).is_none(), "{n} must not be a kernel");
    }
}

/// The signature of the FP8 x FP4 tensor-store epilogue (the swapped atom: FP4 A x FP8 B, `matrix_a_fmt` only) and of the cross-tile carry: the next tile's first two K slots (8 tensor loads of the 4 waves' coop stage: 4 per slot) are issued BEFORE
/// the epilogue's first `tensor_store_from_lds` (between the last full drain of the K loop and the store), and not in the kernel without `_carry`; the staging region lies in the dead slots (LDS <= 320 KiB, no spill).
#[test]
fn the_swapped_fp4_atom_and_the_carry_have_their_signatures() {
    let asm = |n: &str| compile(n).unwrap_or_else(|e| panic!("{e}")).asm;
    let stem = "gemm_a8w4_mxfp_g1250_256x256w4_c4x4_r4_la_co_bps_ps_q4_ssh_opt";
    let e = asm(&format!("{stem}_etdm"));
    assert!(e.contains("tensor_store_from_lds"), "the tensor-store epilogue");
    let wmma: Vec<&str> = e.lines().filter(|l| l.contains("v_wmma_scale_f32_16x16x128_f8f6f4")).collect();
    assert!(!wmma.is_empty() && wmma.iter().all(|l| l.contains("matrix_a_fmt:MATRIX_FMT_FP4") && !l.contains("matrix_b_fmt")), "the swapped FP8 x FP4 atom is the FP4 x FP8 atom (matrix_a_fmt FP4 only)");
    let loads_before_first_store = |a: &str| {
        let st = a.find("tensor_store_from_lds").expect("a tensor store");
        let before = &a[..st];
        let from = before.rfind("s_wait_tensorcnt 0x0").expect("the K loop's drain");
        before[from..].matches("tensor_load_to_lds").count()
    };
    assert_eq!(loads_before_first_store(&e), 0, "no carry: nothing is issued between the K loop's drain and the epilogue's first store");
    for base in ["gemm_a8w4_mxfp_g1250_256x256w4_c4x4_r4_la_co_bps_ps_q4_ssh_opt", "gemm_a8w8_mxfp8_g1250_256x256w4_c4x4_r4_la_co_bps_ps_q4_ssh_opt"] {
        for sfx in ["_etdm_carry_u4", "_etdm_carry_fcp_u4", "_etdm_carry_xcd_u4"] {
            let name = format!("{base}{sfx}");
            let c = compile(&name).unwrap_or_else(|e| panic!("{e}"));
            assert!(!c.asm.contains("ds_permute") && !c.asm.contains("ds_bpermute"), "{name}");
        }
        let name = format!("{base}_etdm_carry");
        let c = compile(&name).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(loads_before_first_store(&c.asm), 2, "{name}: the next tile's K slots 0 and 1 (1 branchless tensor_load_by_wave per slot = 4 loads across the 4 waves) before the first tensor store");
        let field = |k: &str| -> i64 { c.asm.lines().find_map(|l| l.trim().strip_prefix(k)).and_then(|v| v.trim().parse().ok()).unwrap_or_else(|| panic!("{name}: {k}")) };
        assert!(field(".group_segment_fixed_size:") <= 320 * 1024, "{name}: LDS");
        assert_eq!(field(".private_segment_fixed_size:"), 0, "{name}: scratch (no spill)");
        assert!(!c.asm.contains("ds_permute") && !c.asm.contains("ds_bpermute"), "{name}");
    }
}

/// Names outside the families' sets are not kernels (no panic, `None`).
#[test]
fn gemm_names_outside_the_set_are_rejected() {
    for n in [
        "gemm_a8w8_mxfp8_g1250_16x128",
        "gemm_a8w8_mxfp8_g1250_256x256",
        "gemm_a8w8_mxfp8_g1250_256x256_c4x4_splitk",
        "gemm_a8w8_mxfp8_g1250_256x256_c4x4_splitka",
        "gemm_a8w8_mxfp8_g1250_32x128_splitka_ps",
        "gemm_a8w8_mxfp8_g1250_256x256w8_splitka",
        "gemm_a8w4_mxfp_g1250_64x128_qfp8",
        "gemm_a4w4_mxfp4_g1250_256x128",
        "gemm_a4w4_mxfp4_g1250_64x128_qfp4",
        "gemm_a16w16_bf16_g1250_64x128_qfp8",
        "bmm_a8w8_mxfp8_g1250_256x128_k4",
        "bmm_a16w16_bf16_g1250_256x128",
        "bmm_a8w8_mxfp8_g1250_64x128_k4_k2",
        "gemm_a8w8_mxfp8_g1250_64x128_k4",
        "bmm_a16w16_bf16_g1250_64x128_bias",
        "router_gemv_bf16_g1250_n100_k2560",
        "router_gemv_bf16_g1250_n128_k4096",
        "gemm_splitk_reduce_g1250_s1",
        "gemm_splitk_reduce_g1250_s17",
        // the 8-wave `256x256` tile: FP8 x FP8 / BF16 unbatched, no split-K (the other families and forms are outside the set)
        "gemm_a8w8_mxfp8_g1250_256x256w8_splitk",
        "gemm_a8w4_mxfp_g1250_256x256w8_la_seg",
        "gemm_a4w4_mxfp4_g1250_256x256w8",
        "bmm_a8w8_mxfp8_g1250_256x256w8",
        "gemm_a8w8_mxfp8_g1250_64x128w8",
        // `_seg` needs the 2-slot ring and A / B slots of at most 64 KB (`_k2`: 69,632 B; `_r3`: 3 slots)
        "gemm_a8w8_mxfp8_g1250_256x128_k2_seg",
        "gemm_a8w8_mxfp8_g1250_256x256w8_r3_la_seg",
        // the opt-in forms: `_bps` splits the 16-row B blocks over the waves (the 16-wave `256x128` and the cluster tiles have none), `_ps` is the plain launch (no cluster / split-K / batch), no `_seg` / `_co` with `_bps`
        "gemm_a8w8_mxfp8_g1250_256x128_bps",
        "gemm_a8w8_mxfp8_g1250_256x256_c4x4_bps",
        "gemm_a8w8_mxfp8_g1250_256x256_c4x4_ps",
        "gemm_a8w8_mxfp8_g1250_32x128_splitk_ps",
        "gemm_a8w8_mxfp8_g1250_256x256w4_seg_bps",
        "gemm_a8w8_mxfp8_g1250_256x256w4_co_bps",
        "gemm_a8w8_mxfp8_g1250_256x256w4_bps_ps_ps",
        "gemm_a8w4_mxfp_g1250_256x256w4_qfp8",
        "bmm_a8w8_mxfp8_g1250_64x64_r4_bps_ps",
        "bmm_a8w8_mxfp8_g1250_256x128_k4",
    ] {
        assert!(amdgpu_kernels::kernel_by_name(n).is_none(), "{n} must not be a kernel");
    }
}

/// `_seg` (LDS segment separation): every A ring slot and every B ring slot sit in different 64 KB LDS segments (the A slots in `[0, 128K)`, the B slots in `[128K, 256K)`, the scales behind),
/// and the 8-wave `256x256` tile stays inside its 512-VGPR budget (the zero accumulators of the 32 blocks are ONE shared fragment: 624 VGPRs with `_la` otherwise) and the LDS of the workgroup.
#[test]
fn the_segment_separated_w8_tile_fits_its_budget() {
    use amdgpu_stage::gemm::tdm_mx::{MxGemmCfg, MxGemmKind, MxTile, SEG_BYTES};
    let mut cfg = MxGemmCfg::new(MxGemmKind::MxFp8, MxTile::T256X256W8_C4X4);
    cfg.seg_sep = true;
    assert!(cfg.seg_sep_ok());
    let s = cfg.slot_bytes();
    // the slots of A: [0, 36864) and [64K, 64K + 36864); of B: [128K, ..) and [192K, ..): four different 64 KB windows
    let win = |base: i64, bytes: i64| (base / SEG_BYTES, (base + bytes - 1) / SEG_BYTES);
    let slots = [win(0, s[0]), win(SEG_BYTES, s[0]), win(2 * SEG_BYTES, s[1]), win(3 * SEG_BYTES, s[1])];
    for (i, w) in slots.iter().enumerate() {
        assert_eq!(w.0, w.1, "slot {i} crosses a 64 KB window");
        assert_eq!(w.0, i as i64, "slot {i} is not alone in its window");
    }
    assert_eq!(cfg.ring_bytes(), 4 * SEG_BYTES + 2 * (s[2] + s[3]));
    assert_eq!(MxTile::T256X256W8_C4X4.name(), "256x256w8_c4x4");
    for (name, vgprs, lds) in [
        ("gemm_a8w8_mxfp8_g1250_256x256w8_c4x4_la_seg", 448, 270_000),
        ("gemm_a8w8_mxfp8_g1250_256x256w8_c4x4_seg", 448, 270_000),
        ("gemm_a8w8_mxfp8_g1250_256x256w8_la", 448, 320 * 1024),
        ("gemm_a16w16_bf16_g1250_256x256w8_c4x4_la_seg", 448, 270_000),
    ] {
        let c = compile(name).unwrap_or_else(|e| panic!("{e}"));
        let field = |key: &str| -> i64 { c.asm.lines().find_map(|l| l.trim().strip_prefix(key)).unwrap_or_else(|| panic!("{name}: no {key}")).trim().parse().expect("number") };
        let (v, l) = (field(".vgpr_count:"), field(".group_segment_fixed_size:"));
        assert!(v <= vgprs, "{name}: {v} VGPRs (> {vgprs})");
        assert!(l <= lds, "{name}: {l} B of LDS (> {lds}: an LDS spill)");
        assert_eq!(field(".private_segment_fixed_size:"), 0, "{name}: scratch");
    }
}

/// The signature instructions of each family: the TDM ring, the scaled / unscaled atom, the LDS-staged epilogue, the multicast cluster, the quantizer, the split-K reduce.
#[test]
fn the_families_have_their_signature_instructions() {
    let asm = |n: &str| compile(n).unwrap_or_else(|e| panic!("{e}")).asm;
    let f8 = asm("gemm_a8w8_mxfp8_g1250_128x128");
    assert!(f8.contains("tensor_load_to_lds") && f8.contains("s_wait_tensorcnt") && f8.contains("v_wmma_scale_f32_16x16x128_f8f6f4") && !f8.contains("MATRIX_FMT_FP4"), "{f8}");
    assert!(f8.contains("ds_store_b32") && f8.contains("v_cvt_pk_bf16_f32") && f8.contains("buffer_store_b128"), "the LDS-staged bf16 epilogue");
    let f84 = asm("gemm_a8w4_mxfp_g1250_64x128");
    assert!(f84.contains("matrix_b_fmt:MATRIX_FMT_FP4") && !f84.contains("matrix_a_fmt:MATRIX_FMT_FP4"), "{f84}");
    let f4 = asm("gemm_a4w4_mxfp4_g1250_32x128");
    assert!(f4.contains("matrix_a_fmt:MATRIX_FMT_FP4") && f4.contains("matrix_b_fmt:MATRIX_FMT_FP4"), "{f4}");
    let bf = asm("gemm_a16w16_bf16_g1250_64x128");
    assert!(bf.contains("v_wmma_f32_16x16x32_bf16") && !bf.contains("v_wmma_scale"), "{bf}");
    let cl = asm("gemm_a8w8_mxfp8_g1250_256x256_c4x4");
    assert!(cl.contains("s_barrier_signal") && cl.contains("cluster") || cl.contains("-3"), "the cluster barrier");
    let q4 = asm("gemm_a8w8_mxfp8_g1250_64x128_qfp4");
    assert!(q4.contains("v_cvt_scalef32_pk8_fp4_f32") && q4.contains("buffer_store_b8"), "{q4}");
    let q8 = asm("gemm_a8w8_mxfp8_g1250_64x128_qfp8");
    assert!(q8.contains("v_cvt_scalef32_pk8_fp8_f32") && q8.contains("buffer_store_b64"), "{q8}");
    let red = asm("gemm_splitk_reduce_g1250_s4");
    assert!(red.matches("buffer_load_b128").count() >= 4 && red.contains("buffer_store_b64"), "{red}");
    let rt = asm("router_gemv_bf16_g1250_n256_k5120");
    assert!(rt.contains("buffer_load_b128") && !rt.contains("v_wmma") && !rt.contains("atomic"), "the router GEMV is wave-local and atomic-free (deterministic)");
}

#[test]
fn persistent_carry_store_overlap_verifies() {
    for name in [
        "gemm_a8w8_mxfp8_g1250_256x256w4_c4x4_r4_la_co_bps_ps_q4_ssh_opt_etdm_carry_u4_ov",
        "gemm_a8w4_mxfp_g1250_256x256w4_c4x4_r4_la_co_bps_ps_q4_ssh_opt_etdm_carry_fcp_u4_ov_a14",
    ] {
        let c = compile(name).unwrap_or_else(|e| panic!("{name}: {e}"));
        let st = c.asm.find("tensor_store_from_lds").expect("tensor store");
        let last_st = c.asm.rfind("tensor_store_from_lds").expect("last tensor store");
        let k_drain = c.asm[..st].rfind("s_wait_tensorcnt 0x0").expect("K-loop drain");
        assert_eq!(c.asm[k_drain..st].matches("tensor_load_to_lds").count(), 0, "{name}: stores issue before carried loads");
        assert!(c.asm[last_st..].matches("tensor_load_to_lds").count() >= 2, "{name}: carried loads follow stores");
        assert!(c.asm.contains(".private_segment_fixed_size: 0"), "{name}: 0 scratch");
    }
}

#[test]
#[should_panic(expected = "carry_ov requires 4-wave cooperative carry")]
fn carry_ov_rejects_non_carry_cfg() {
    use amdgpu_stage::gemm::tdm_mx::{MxGemmCfg, MxGemmKind, MxTile};
    let mut cfg = MxGemmCfg::new(MxGemmKind::MxFp8, MxTile::T128X128);
    cfg.carry_ov = true;
    cfg.check();
}

#[test]
#[should_panic(expected = "carry_ov requires 4-wave cooperative carry")]
fn carry_ov_rejects_eight_wave_tile() {
    use amdgpu_stage::gemm::tdm_mx::{MxGemmCfg, MxGemmKind, MxTile};
    let mut cfg = MxGemmCfg::new(MxGemmKind::MxFp8, MxTile::T256X256W8_C4X4);
    cfg.lock = false;
    cfg.slots = 4;
    cfg.relax = true;
    cfg.coop = true;
    cfg.bpre = true;
    cfg.persist = true;
    cfg.q4 = true;
    cfg.sshuf = true;
    cfg.etdm = true;
    cfg.carry = true;
    cfg.carry_ov = true;
    cfg.check();
}

#[test]
#[should_panic(expected = "carry_ov requires plain Bf16 epilogue")]
fn carry_ov_rejects_non_bf16_epilogue() {
    use amdgpu_stage::gemm::tdm_mx::{build_mx_gemm, G1250GemmEpi, MxGemmCfg, MxGemmKind, MxTile};
    let mut cfg = MxGemmCfg::new(MxGemmKind::MxFp8, MxTile::T256X256W4_C4X4);
    cfg.lock = false;
    cfg.slots = 4;
    cfg.relax = true;
    cfg.coop = true;
    cfg.bpre = true;
    cfg.persist = true;
    cfg.q4 = true;
    cfg.sshuf = true;
    cfg.etdm = true;
    cfg.carry = true;
    cfg.carry_ov = true;
    let _ = build_mx_gemm("bad_carry_ov", cfg, G1250GemmEpi::BiasAddBf16 { has_residual: false });
}
