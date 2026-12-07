//! The gfx1250 DSA indexer stage library instantiated into the kernel families `#11` paged MQA logits, `#12` per-row top-K + argmax and `#13` rotate + MX quantization
//! (`topk::g1250`; docs/g1250-indexer.md), checked on the host only (no GPU):
//! * every canonical variant compiles for `gfx1250` through the verifiers (IR verify with GV-STAGE and the LDS tile protocol, G5 hang rules), assembles in-process to a code object, and its
//!   instruction lines encode like the pinned `llvm-mc` (representative kernels also like clang's `.text`);
//! * representative kernels pass the Lean 4 export / check (`ProtoSafe` + `AsmPathSafe` + ledger);
//! * every kernel name of the `amdgpu_graph::dispatch::g1250_{mqa_logits,topk_per_row,rotate_quant}_kernel` rules and of the canonical gfx1250 graphs resolves and compiles.

use amdgpu_graph::dispatch::*;
use std::collections::BTreeSet;
use std::process::Command;


/// The canonical kernels: every family in every regime for the DSv4 indexer shapes.
fn canonical() -> Vec<String> {
    let mut v = Vec::new();
    // #11 paged MQA logits: FP8 and MXFP4, Small (_s) / Medium / Large (_rowgrp), 16 / 32 / 64 heads
    for t in ["fp8", "mxfp4"] {
        for h in [16, 32, 64] {
            for sfx in ["_s", "", "_rowgrp"] {
                v.push(format!("paged_mqa_logits_g1250_{t}_h{h}_d128{sfx}"));
            }
        }
    }
    // #11 over the preshuffled cache (direct loads, one 16x16x128 WMMA): Small / base, 16 / 32 / 64 heads
    for h in [16, 32, 64] {
        for sfx in ["_s", ""] {
            v.push(format!("paged_mqa_logits_g1250_fp8_preshuf_h{h}_d128{sfx}"));
        }
    }
    // #12 per-row top-K (+ the fast 2-pass form) and the vocabulary argmax
    for m in ["decode", "prefill", "plain"] {
        for k in [128, 512, 1024, 2048] {
            v.push(format!("topk_per_row_g1250_{m}_f32_k{k}"));
            v.push(format!("topk_per_row_g1250_{m}_f32_k{k}_fast"));
        }
    }
    // the register-resident exact select: E keys per thread of 256 / 512 / 1024 threads
    for m in ["decode", "prefill", "plain"] {
        for reg in ["1", "2", "4", "8", "16", "8x256", "4x512", "32x512", "16x128", "16x256", "s32x512", "8x256_tm", "s32x512_tm"] {
            v.push(format!("topk_per_row_g1250_{m}_f32_k512_reg{reg}"));
        }
        v.push(format!("topk_per_row_g1250_{m}_f32_k2048_reg4"));
    }
    // the opt-in single-launch multi-CTA select (`dispatch::g1250_topk_mcta_plan`): every mode, K, and the CTA counts of the plans
    for m in ["decode", "prefill", "plain"] {
        for k in [512, 1024, 2048] {
            for g in [2, 4, 16, 64] {
                v.push(format!("topk_per_row_g1250_{m}_f32_k{k}_mcta{g}"));
            }
        }
    }
    // the opt-in multi-CTA sampled-pivot select (`dispatch::g1250_topk_msamp_plan`)
    for m in ["decode", "prefill", "plain"] {
        for g in [1, 2, 4, 8, 64] {
            v.push(format!("topk_per_row_g1250_{m}_f32_k1024_msamp{g}"));
        }
        v.push(format!("topk_per_row_g1250_{m}_f32_k512_msamp4"));
        v.push(format!("topk_per_row_g1250_{m}_f32_k2048_msamp4"));
    }
    v.push("topk_per_row_g1250_decode_f32_k1_mcta8".to_string());
    v.push("topk_per_row_g1250_decode_f32_k1".to_string());
    v.push("topk_per_row_g1250_plain_f32_k2047_fast".to_string());
    for vocab in [129280, 128256, 32000, 8] {
        v.push(format!("argmax_bf16_g1250_v{vocab}"));
    }
    // #13 rotate + MX quantization
    for t in ["mxfp8", "mxfp4"] {
        for h in [1, 16, 32, 64] {
            for sfx in ["", "_nt", "_invrope", "_invrope_nt", "_rms", "_rms_invrope"] {
                v.push(format!("rotate_quant_g1250_{t}_h{h}_d128{sfx}"));
            }
            if h > 1 {
                for sfx in ["_s", "_invrope_s", "_s_r2", "_s_r4", "_s_r8", "_invrope_s_r2", "_invrope_s_r8"] {
                    v.push(format!("rotate_quant_g1250_{t}_h{h}_d128{sfx}"));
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
    let bad = par(&names, |n| {
        verify(n)?;
        let c = compile(n)?;
        assert!(c.asm.contains(".amdhsa_wavefront_size32 1"), "{n}");
        let lds = amdgpu_kernels::kernel_by_name(n).unwrap().lds_bytes;
        assert!(lds <= 320 * 1024, "{n}: {lds} bytes of LDS");
        amdgpu_codegen::amdgpu_target::gfx1250_co::assemble(&c.asm).map(|co| assert!(co.len() > 64, "{n}")).map_err(|e| format!("{n}: in-process .co: {e}"))
    });
    assert!(bad.is_empty(), "{} of {} kernels fail:\n{}", bad.len(), names.len(), bad.join("\n"));
}

/// The regime forms have their signature instructions: the TDM ring + WMMA of the logits kernels, the wave32 scan (row_shr + readlane, no row_bcast) of the top-K, the quad DPP exchanges of the rotation.
#[test]
fn the_regime_forms_have_their_signature_instructions() {
    let asm = |n: &str| compile(n).unwrap_or_else(|e| panic!("{e}")).asm;
    let fp8 = asm("paged_mqa_logits_g1250_fp8_h64_d128");
    assert!(fp8.contains("tensor_load_to_lds") && fp8.contains("v_wmma_f32_16x16x64_fp8_fp8") && fp8.contains("v_permlane_xor_b32") && fp8.contains("buffer_store_b32"), "{fp8}");
    assert!(!fp8.contains("v_wmma_scale"), "the FP8 form is unscaled");
    let fp4 = asm("paged_mqa_logits_g1250_mxfp4_h32_d128_s");
    assert!(fp4.contains("tensor_load_to_lds") && fp4.contains("v_wmma_scale_f32_16x16x128_f8f6f4"), "{fp4}");
    // the Small form splits the context over grid y: it reads the chunk index; the row-group form scores 16 rows per page: many more WMMAs than the one-row form
    let rowgrp = asm("paged_mqa_logits_g1250_fp8_h16_d128_rowgrp");
    let one = asm("paged_mqa_logits_g1250_fp8_h16_d128");
    let wmmas = |a: &str| a.lines().filter(|l| l.trim_start().starts_with("v_wmma")).count();
    assert!(wmmas(&rowgrp) >= 8 * wmmas(&one), "row group {} vs one row {}", wmmas(&rowgrp), wmmas(&one));
    // the preshuffled-cache form reads the key tiles straight into VGPRs (`global_load_b128`), scores them with the 16x16x128 WMMA and uses no tensor data mover / LDS / barrier
    let pre = asm("paged_mqa_logits_g1250_fp8_preshuf_h64_d128_s");
    assert!(pre.contains("global_load_b128") && pre.contains("v_wmma_f32_16x16x128_fp8_fp8") && pre.contains("v_permlane16_swap_b32"), "{pre}");
    assert!(!pre.contains("tensor_load_to_lds") && !pre.contains("s_barrier") && !pre.contains("ds_load"), "the preshuffled form has no LDS / TDM / barrier");
    // (16 heads = one head tile = two K = 64 WMMAs per window; the pipeline emits the window for the prologue-free steady loop and the peeled tail)
    assert!(wmmas(&one) >= 2 && wmmas(&one) % 2 == 0, "{} WMMAs", wmmas(&one));
    // the top-K select: DPP row scans, the readlane tail join, LDS histogram atomics; never the gfx9 row broadcast
    let tk = asm("topk_per_row_g1250_decode_f32_k512");
    assert!(tk.contains("row_shr:1") && tk.contains("row_shr:8") && tk.contains("v_readlane_b32") && tk.contains("ds_add_u32") && !tk.contains("row_bcast"), "{tk}");
    // `_fast` halves the histogram passes
    let fast = asm("topk_per_row_g1250_decode_f32_k512_fast");
    let adds = |a: &str| a.lines().filter(|l| l.trim_start().starts_with("ds_add")).count();
    assert!(adds(&fast) < adds(&tk), "fast {} vs exact {} LDS atomics", adds(&fast), adds(&tk));
    // the exact form compacts the candidates into LDS (docs/g1250-indexer.md 2.2): the counter atomic that hands out the slots returns (`ds_add_rtn_u32`), the keys / columns go through `ds_store_b32`,
    // and the kernel carries the lane-private histogram + the two candidate tiles (a `_fast` kernel, whose rows hold at most 4096 columns, has none of them)
    let lds = |a: &str| -> u32 { a.lines().find_map(|l| l.trim().strip_prefix(".amdhsa_group_segment_fixed_size ")).and_then(|v| v.trim().parse().ok()).expect("group segment size") };
    assert!(lds(&tk) >= 100_000 && lds(&fast) < 8_000, "exact {} B / fast {} B of LDS", lds(&tk), lds(&fast));
    assert!(tk.contains("ds_add_rtn_u32") && tk.contains("ds_store_b32") && tk.contains("ds_load_b32"), "{tk}");
    // the multi-CTA select: the device-scope histogram exchange (buffer atomics, SC1 stores / loads, release / acquire, the generation ticket + bounded poll), the same LDS histograms + DPP scans, the 256-thread
    // CTA; no ds_permute / ds_bpermute
    for n in ["topk_per_row_g1250_decode_f32_k512_mcta16", "topk_per_row_g1250_prefill_f32_k1024_mcta4", "topk_per_row_g1250_plain_f32_k2048_mcta64"] {
        let mc = asm(n);
        assert!(mc.contains("buffer_atomic_add_u32") && mc.contains("scope:SCOPE_DEV") && mc.contains("global_wb") && mc.contains("global_inv") && mc.contains("ds_add_u32") && mc.contains("row_shr:8") && mc.contains("s_barrier_signal"), "{n}: {mc}");
        assert!(!mc.contains("ds_permute") && !mc.contains("ds_bpermute") && !mc.contains("row_bcast"), "{n}");
        assert!(lds(&mc) < 40_000, "{n}: {} B of LDS", lds(&mc));
    }
    let rq = asm("rotate_quant_g1250_mxfp4_h16_d128_invrope");
    assert!(rq.contains("quad_perm:[1,0,3,2]") && rq.contains("quad_perm:[2,3,0,1]") && rq.contains("v_cvt_scalef32_pk8_fp4_f32") && rq.contains("row_xmask:4"), "{rq}");
    let nt = asm("rotate_quant_g1250_mxfp8_h32_d128_nt");
    assert!(nt.contains("TH_LOAD_NT") && nt.contains("TH_STORE_NT") && nt.contains("v_cvt_scalef32_pk8_fp8_f32"), "{nt}");
    let am = asm("argmax_bf16_g1250_v129280");
    assert!(am.contains("s_barrier_signal") && am.contains("ds_store_b32") && am.contains("v_permlane_xor_b32"), "{am}");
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
            out.lock().unwrap().push(c.asm.lines().map(|l| l.trim().to_string()).filter(|l| ["s_", "v_", "global_", "ds_", "buffer_", "tensor_"].iter().any(|p| l.starts_with(p)) && !l.starts_with("s_branch") && !l.starts_with("s_cbranch")).collect());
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
    let dir = std::env::temp_dir().join(format!("g1250_indexer_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for k in representative() {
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

/// One kernel of every family and regime (the clang / Lean checks).
fn representative() -> [&'static str; 19] {
    [
        "topk_per_row_g1250_decode_f32_k512_reg8x256",
        "topk_per_row_g1250_prefill_f32_k512_regs32x512",
        "topk_per_row_g1250_decode_f32_k1024_msamp4",
        "topk_per_row_g1250_decode_f32_k512_mcta16",
        "topk_per_row_g1250_prefill_f32_k1024_mcta4",
        "topk_per_row_g1250_plain_f32_k2048_mcta64",
        "paged_mqa_logits_g1250_fp8_h64_d128_s",
        "paged_mqa_logits_g1250_fp8_preshuf_h32_d128_s",
        "paged_mqa_logits_g1250_fp8_h32_d128",
        "paged_mqa_logits_g1250_fp8_h16_d128_rowgrp",
        "paged_mqa_logits_g1250_mxfp4_h64_d128_s",
        "paged_mqa_logits_g1250_mxfp4_h32_d128_rowgrp",
        "topk_per_row_g1250_decode_f32_k512",
        "topk_per_row_g1250_prefill_f32_k2048_fast",
        "topk_per_row_g1250_plain_f32_k1024",
        "argmax_bf16_g1250_v129280",
        "rotate_quant_g1250_mxfp8_h64_d128_invrope_s",
        "rotate_quant_g1250_mxfp4_h32_d128_nt",
        "rotate_quant_g1250_mxfp4_h1_d128_rms_invrope",
    ]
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

/// Representative kernels of every family and regime pass the Lean 4 export and machine check as one bundle: `ProtoSafe` (the TDM ring of the logits kernels, the LDS histogram / counter / wave-total
/// tiles of the top-K, the block-reduction slots), `AsmPathSafe` (the emitted assembly) and the register ledger.
#[test]
fn representative_kernels_pass_lean() {
    use amdgpu_codegen::lean_export::{check_lean_with_env, combine_lean_bundles, export_kernel_lean};
    let Some(env) = lean_env() else { return };
    let bundles: Vec<_> = representative()
        .iter()
        .map(|n| {
            let f = amdgpu_kernels::kernel_by_name(n).unwrap_or_else(|| panic!("missing kernel {n}"));
            export_kernel_lean(&f, "gfx1250").unwrap_or_else(|e| panic!("export_kernel_lean({n}) failed: {e}"))
        })
        .collect();
    let refs: Vec<&_> = bundles.iter().collect();
    check_lean_with_env(env, &combine_lean_bundles(&refs), "g1250_indexer_bundle").expect("the representative indexer kernels must pass Lean 4 verification");
}

// ---- the graph layer ----

/// Every name of the gfx1250 launch plans of the canonical graphs resolves and compiles.
#[test]
fn the_gfx1250_launch_plans_name_buildable_kernels() {
    let names: Vec<String> = amdgpu_graph::fusion::canonical::g1250_op_names().into_iter().filter(|n| ["paged_mqa", "topk_per_row", "argmax", "rotate_quant"].iter().any(|p| n.starts_with(p))).collect();
    assert!(names.len() >= 25, "too few planned indexer kernels: {names:?}");
    let bad = par(&names, |n| compile(n).map(|_| ()));
    assert!(bad.is_empty(), "planned kernels that do not build:\n{}", bad.join("\n"));
}

/// Every kernel the `g1250_{mqa_logits,topk_per_row,rotate_quant,argmax}` dispatch rules choose over a grid of shapes resolves and compiles.
#[test]
fn the_g1250_indexer_dispatch_rules_name_buildable_kernels() {
    let mut names = BTreeSet::new();
    for t in [1u64, 2, 4, 5, 8, 9, 15, 16, 64, 2048] {
        for h in [16u64, 32, 64] {
            for ctx in [64u64, 511, 512, 4096, 65536] {
                for dt in ["fp8", "mxfp4"] {
                    names.insert(g1250_mqa_logits_kernel(t, h, ctx, dt).unwrap());
                }
            }
        }
        for h in [1u64, 16, 32, 64] {
            for dt in ["mxfp8", "mxfp4"] {
                for inv in [false, true] {
                    names.insert(g1250_rotate_quant_kernel(t, h, dt, inv).unwrap());
                }
            }
        }
        for ctx in [100u64, 1024, 1025, 2048, 2049, 4096, 4097, 16384, 65536, 131072, 1 << 20] {
            for k in [1u64, 128, 512, 1024, 2048] {
                for m in ["decode", "prefill", "plain"] {
                    names.insert(g1250_topk_per_row_kernel(t, ctx, k, m).unwrap());
                    // the opt-in multi-CTA plans
                    if let Some(p) = g1250_topk_mcta_plan(t, ctx, k, m) {
                        names.insert(p.kernel);
                    }
                    // the opt-in sampled-pivot selects
                    if let Some(n) = g1250_topk_fast_plan(t, ctx, k, m) {
                        names.insert(n);
                    }
                    if let Some(p) = g1250_topk_msamp_plan(t, ctx, k, m) {
                        names.insert(p.kernel);
                    }
                }
            }
        }
    }
    for v in [8u64, 32000, 128256, 129280] {
        names.insert(g1250_argmax_kernel(v).unwrap());
    }
    let names: Vec<String> = names.into_iter().collect();
    let bad = par(&names, |n| compile(n).map(|_| ()));
    assert!(bad.is_empty(), "{} of {} dispatched kernels do not build:\n{}", bad.len(), names.len(), bad.join("\n"));
}

/// Names outside the families' sets are not kernels (no panic, `None`).
#[test]
fn names_outside_the_set_are_rejected() {
    for n in [
        "paged_mqa_logits_g1250_fp8_h24_d128",
        "paged_mqa_logits_g1250_fp8_h64_d64",
        "paged_mqa_logits_g1250_fp8_h64_d128_nt",
        "paged_mqa_logits_g1250_bf16_h64_d128",
        "topk_per_row_g1250_decode_f32_k0",
        "topk_per_row_g1250_decode_f32_k2049",
        "topk_per_row_g1250_decode_f32_k512_slow",
        "topk_per_row_g1250_batch_f32_k512",
        "topk_per_row_g1250_decode_f32_k512_mcta",
        "topk_per_row_g1250_decode_f32_k512_mcta1",
        "topk_per_row_g1250_decode_f32_k512_mcta3",
        "topk_per_row_g1250_decode_f32_k512_mcta128",
        "topk_per_row_g1250_decode_f32_k0_mcta4",
        "topk_per_row_g1250_decode_f32_k2049_mcta4",
        "topk_per_row_g1250_decode_f32_k512_mctax",
        "topk_per_row_g1250_decode_f32_k512_fast_mcta4",
        "argmax_bf16_g1250_v129281",
        "argmax_bf16_g1250_v0",
        "rotate_quant_g1250_mxfp8_h8_d128",
        "rotate_quant_g1250_mxfp8_h1_d128_s",
        "rotate_quant_g1250_mxfp8_h16_d128_rms_s",
        "rotate_quant_g1250_mxfp8_h16_d64",
        "rotate_quant_g1250_int8_h16_d128",
    ] {
        assert!(amdgpu_kernels::kernel_by_name(n).is_none(), "{n} must not be a kernel");
    }
}
