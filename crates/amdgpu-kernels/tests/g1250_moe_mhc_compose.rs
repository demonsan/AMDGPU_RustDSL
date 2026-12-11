//! The gfx1250 MoE (#14 gate, #15 route sort + quantizing scatter, #16 / #17 grouped expert GEMMs + combine) and hyper-connection (#21 `hc_sinkhorn_mix`) stage libraries instantiated into
//! their kernel families (`moe::g1250`, `rows::g1250_mhc`; docs/g1250-moe-mhc.md), checked on the host only (no GPU):
//! * every canonical variant compiles for `gfx1250` through the verifiers (IR verify with GV-STAGE and the LDS tile protocol, G5 hang rules), assembles in-process to a code object, and its
//!   instruction lines encode like the pinned `llvm-mc` (representative kernels also like clang's `.text`);
//! * representative kernels pass the Lean 4 export / check (`ProtoSafe` + `AsmPathSafe` + ledger);
//! * every kernel name of the `amdgpu_graph::dispatch::g1250_{moe_plan,mhc_kernel}` rules and of the canonical gfx1250 graphs (the full DSv4 decoder block) resolves and compiles.

use amdgpu_graph::dispatch::*;
use std::collections::BTreeSet;
use std::process::Command;

/// The `(D, I)` of the DSv4 / DSv3 experts (and a TP-sharded one).
const DI: [(u32, u32); 4] = [(5120, 2304), (7168, 2048), (7168, 3072), (7168, 384)];

/// The canonical kernels.
fn canonical() -> Vec<String> {
    let mut v = Vec::new();
    // #14 the gate
    for e in [128, 256, 384] {
        for k in [3, 6, 8] {
            v.push(format!("moe_fused_gate_g1250_sqrtsoftplus_e{e}_k{k}"));
            v.push(format!("moe_fused_gate_g1250_sqrtsoftplus_e{e}_k{k}_dualbias"));
        }
    }
    for (e, g, tg, k) in [(256, 8, 4, 8), (256, 8, 8, 8), (384, 16, 8, 6), (256, 16, 8, 8), (128, 8, 4, 6), (384, 16, 16, 8)] {
        v.push(format!("moe_fused_gate_g1250_sigmoid_e{e}_g{g}_tg{tg}_k{k}"));
    }
    // #14 the opt-in 1-wave-per-row grouped gate (`dispatch::g1250_moe_gate_fast_plan`)
    for sfx in ["", "_r2", "_r4", "_r8", "_sigmoid", "_sigmoid_r2", "_sigmoid_r4", "_sigmoid_r8"] {
        v.push(format!("moe_fused_gate_g1250_e256_g8_k8_1w{sfx}"));
    }
    // #14 the 4-rows-per-wave grouped gate (8 lanes per row, one group of 32 experts per lane; the dispatched large-M form)
    for sfx in ["", "_sigmoid", "_sigmoid_w2", "_sigmoid_w4", "_sigmoid_w8", "_w4"] {
        v.push(format!("moe_fused_gate_g1250_e256_g8_k8_4r{sfx}"));
    }
    // #15 the sort and the quantizing scatter
    for e in [128, 256, 384, 512] {
        for k in [6, 8] {
            for bm in [16, 32, 64, 128] {
                v.push(format!("moe_sorting_g1250_e{e}_k{k}_b{bm}"));
            }
        }
    }
    v.push("moe_sorting_g1250_e8_k1_b16".to_string());
    // the opt-in single-launch multi-CTA sort (`dispatch::g1250_moe_sort_mcta_plan`)
    for e in [256, 384, 512] {
        for bm in [16, 32, 64, 128] {
            v.push(format!("moe_sorting_g1250_e{e}_k8_m{bm}_mcta"));
        }
    }
    for n in [2, 16, 64, 256] {
        v.push(format!("moe_sorting_g1250_e384_k6_m64_mcta{n}"));
    }
    // the default exchange-free multi-CTA sort (`dispatch::g1250_moe_sort_x_ctas`)
    for e in [128, 256, 384, 512] {
        for bm in [16, 32, 64, 128] {
            for n in [1, 16, 256] {
                v.push(format!("moe_sorting_g1250_e{e}_k6_m{bm}_x{n}"));
            }
        }
    }
    v.push("moe_sorting_g1250_e8_k1_m16_x2".to_string());
    // the route sort with the quantizing scatter fused in (`dispatch::g1250_moe_sort_qs_kernel`): CTA counts, E / K / BM, both MX formats, both scale layouts, the row widths of the dispatch rule (W 4 up to D 8192, 8 up to 16384)
    v.extend(fused_sqs_names());
    v.push("moe_sorting_g1250_e8_k1_m16_mcta4".to_string());
    for t in ["mxfp8", "mxfp4"] {
        for k in [6, 8] {
            for d in [5120, 7168] {
                v.push(format!("moe_quant_scatter_g1250_{t}_k{k}_d{d}"));
            }
        }
    }
    // #16 / #17 the grouped GEMMs, the combine
    for a in ["a8w4", "a4w4"] {
        for bm in [16, 32, 64, 128] {
            for (d, i) in DI {
                for sfx in ["", "_qfp8", "_qfp4"] {
                    v.push(format!("grouped_moe_stage1_g1250_{a}_bm{bm}_d{d}_i{i}{sfx}"));
                }
                for sfx in ["", "_atomic"] {
                    if a == "a8w4" || i % 256 == 0 {
                        v.push(format!("grouped_moe_stage2_g1250_{a}_bm{bm}_i{i}_d{d}{sfx}"));
                    }
                }
            }
        }
    }
    // the ring / look-ahead / cooperative-load option suffixes of the grouped GEMMs (silicon sweep of section 8.7)
    for sfx in ["_r3", "_la", "_co", "_r3_la"] {
        // (`_co` is a real cooperative-load form now: the stage-1 gate / up halves of the unshuffled B tile have no cooperative form)
        if sfx != "_co" {
            v.push(format!("grouped_moe_stage1_g1250_a8w4_bm128_d5120_i2304_qfp8{sfx}"));
            v.push(format!("grouped_moe_stage1_g1250_a4w4_bm128_d5120_i2304_qfp4{sfx}"));
        }
        v.push(format!("grouped_moe_stage2_g1250_a4w4_bm128_i2304_d5120{sfx}"));
    }
    // the default option forms (`dispatch::g1250_moe_opts`: pre-shuffled weights, K-shuffled scales, 1 x 4-wave tiles, 256-K slots) and the other options of section 8.10 (the 4-quadrant loop `_q4`, the 2 x 2-wave tile `_w4`, `_n256`)
    for a in ["a8w4", "a4w4"] {
        for (d, i) in DI {
            let k2 = if a == "a8w4" && i % 256 == 0 { "_k2" } else { "" };
            let q = if a == "a8w4" { "qfp8" } else { "qfp4" };
            let k2s1 = if a == "a8w4" { "_k2" } else { "" };
            let mut forms: Vec<(u32, String, String)> = vec![
                (16, format!("{k2s1}_bps_opt_r3"), format!("{k2}_bps_opt_r3")),
                (32, "_bps_ssh_opt_r3".into(), "_bps_ssh_opt_w14_r3".into()),
                (64, "_bps_ssh_opt_w14_r3".into(), "_bps_ssh_opt_w14_r3_n256_nt".into()),
                (128, "_k2_bps_opt_r3".into(), if i % 256 == 0 { "_k2_bps_opt_r3".into() } else { "_bps_opt_r3".into() }),
            ];
            if i % 256 == 0 {
                forms.push((64, "_bps_ssh_q4_w4_opt".into(), "_bps_ssh_q4_w4_opt".into()));
                forms.push((64, "_bps_ssh_q4_opt_w14".into(), "_bps_ssh_q4_opt_w14_n256".into()));
                forms.push((128, "_bps_ssh_q4_w4_opt".into(), "_bps_ssh_opt_w4_r3_n256".into()));
            }
            for (bm, s1, s2) in forms {
                // (a4w4 needs `I % 256`; a4w4 has no `_k2` form: its 128-K slots are the `_ssh` / `_q4` kinds, its default 256-K slot kind the `_bps` one)
                if (a == "a4w4" && (i % 256 != 0 || s1.contains("_k2"))) || (bm == 16 && a == "a4w4" && false) {
                    continue;
                }
                v.push(format!("grouped_moe_stage1_g1250_{a}_bm{bm}_d{d}_i{i}_{q}{s1}"));
                v.push(format!("grouped_moe_stage2_g1250_{a}_bm{bm}_i{i}_d{d}{s2}"));
            }
        }
    }
    for t in ["mxfp8", "mxfp4"] {
        for sfx in ["_np", "_ssh", "_ssh_np", "_np_w2", "_np_w4", "_np_w8", "_ssh_np_w4"] {
            v.push(format!("moe_quant_scatter_g1250_{t}_k6_d5120{sfx}"));
        }
    }
    for k in [6, 8] {
        for d in [5120, 7168] {
            for sfx in ["", "_shared", "_idx", "_shared_idx"] {
                v.push(format!("moe_gather_reduce_g1250_k{k}_d{d}{sfx}"));
            }
        }
    }
    v.push("moe_sorting_g1250_e48_k6_m64_x64_idx".to_string());
    v.push("moe_sort_quant_scatter_g1250_e48_k6_m64_x256_mxfp8_d5120_ssh_w2_idx".to_string());
    v.push("grouped_moe_stage1_g1250_a4w4_bm64_d5120_i2304_qfp4_bps_ssh_co_la_opt_w14_r3_c2x1_xr_a14".to_string());
    v.push("grouped_moe_stage2_g1250_a4w4_bm64_i2304_d5120_bps_ssh_co_la_opt_w14_r3_n256_nt_c4x1_xr_a14".to_string());
    v.push("grouped_moe_stage2_g1250_a8w4_bm64_i2304_d5120_contig_bps_ssh_rs_opt_w14_r3_n512_nt_xr_a14".to_string());
    // #21 the hyper-connection residual seam
    for d in [512, 2560, 5120, 7168] {
        for sfx in ["", "_rmsnorm_mxfp8", "_rmsnorm_mxfp8_preshuf"] {
            v.push(format!("hc_sinkhorn_mix_g1250_hc4_d{d}{sfx}"));
            // the split form of the small token counts: the projection slices and the Sinkhorn mix over the workspace partials
            v.push(format!("hc_sinkhorn_apply_g1250_hc4_d{d}{sfx}"));
        }
        v.push(format!("hc_sinkhorn_dot_part_g1250_hc4_d{d}"));
    }
    // the WMMA form (BM = 16 tokens per CTA, prepacked bf16 hi / lo hc_fn): the single-CTA tile (L) and the single-launch column splits (S / M)
    for d in [512, 2560, 5120, 7168] {
        for split in [1, 2, 4, 8, 16, 32] {
            for sfx in ["", "_rmsnorm_mxfp8", "_rmsnorm_mxfp8_preshuf"] {
                let s = if split > 1 { format!("_s{split}") } else { String::new() };
                if d % (32 * split) == 0 {
                    v.push(format!("hc_sinkhorn_wmma_g1250_hc4_d{d}{s}{sfx}"));
                }
            }
        }
    }
    // the delayed seam (`mega`: one pass over h_in, the tensor data mover's input ring): every supported (width, split, form)
    for d in [512, 2560, 5120, 7168] {
        for split in [1u32, 2, 4, 8, 16, 32] {
            for (quant, preshuf) in [(false, false), (true, false), (true, true)] {
                // (`lo`: the opt-in low-register form `_v256`)
                for lo in [false, true] {
                    let cfg = amdgpu_stage::g1250_mega::MegaCfg { d, split, quant, preshuf, lo };
                    if cfg.valid() {
                        let s = if split > 1 { format!("_s{split}") } else { String::new() };
                        v.push(format!("hc_mega_wmma_g1250_hc4_d{d}{s}{}{}{}", if quant { "_rmsnorm_mxfp8" } else { "" }, if preshuf { "_preshuf" } else { "" }, if lo { "_v256" } else { "" }));
                    }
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

/// The fused route sort + quantizing scatter kernels (`moe_sort_quant_scatter_g1250_*`) of a grid of shapes.
fn fused_sqs_names() -> Vec<String> {
    let mut v = Vec::new();
    for (e, k) in [(48, 6), (384, 6), (512, 8)] {
        for bm in [16, 64, 128] {
            for n in [1, 256] {
                for t in ["mxfp8", "mxfp4"] {
                    for (d, w) in [(5120, 4), (7168, 4), (16384, 8)] {
                        for ssh in ["", "_ssh"] {
                            v.push(format!("moe_sort_quant_scatter_g1250_e{e}_k{k}_m{bm}_x{n}_{t}_d{d}{ssh}_w{w}"));
                        }
                    }
                }
            }
        }
    }
    for w in [2, 4, 8] {
        v.push(format!("moe_sort_quant_scatter_g1250_e48_k6_m32_x64_mxfp4_d5120_ssh_w{w}"));
    }
    v
}

/// The CTA of the fused route sort + quantizing scatter is 1024 threads = 8 waves per SIMD: its code must fit 128 VGPRs (`g1250_bench.py` refuses a launch over the SIMD limit).
#[test]
fn the_fused_sort_quantizing_scatter_fits_the_register_budget_of_a_1024_thread_cta() {
    let names = fused_sqs_names();
    let bad = par(&names, |n| {
        let c = compile(n)?;
        if c.vgpr > 128 {
            return Err(format!("{n}: {} VGPRs (> 128 at 1024 threads)", c.vgpr));
        }
        Ok(())
    });
    assert!(bad.is_empty(), "{} of {} fused kernels over the register budget:\n{}", bad.len(), names.len(), bad.join("\n"));
}

/// The IR verifiers as the gfx1250 pipeline runs them: no error findings (GV-STAGE hand-overs, the LDS tile protocol, descriptor / global / tensor bounds).
fn verify(name: &str) -> Result<(), String> {
    let f = amdgpu_kernels::kernel_by_name(name).ok_or_else(|| format!("{name}: not in the registry"))?;
    let tgt = amdgpu_codegen::target::by_name("gfx1250").unwrap();
    let rep = amdgpu_codegen::target::with_target(tgt, || amdgpu_codegen::gpu_verify::verify_ir(&f));
    let errs: Vec<String> = rep.findings.iter().filter(|x| x.severity == amdgpu_codegen::gpu_verify::Severity::Error).take(6).map(|x| format!("[{}] {}", x.code, x.msg)).collect();
    if errs.is_empty() {
        Ok(())
    } else {
        Err(format!("{name}: {}", errs.join(" | ")))
    }
}

#[test]
fn the_canonical_kernels_compile_verify_and_assemble_for_gfx1250() {
    let names = canonical();
    assert!(!names.is_empty(), "no canonical kernels");
    eprintln!("checking {} canonical kernels", names.len());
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

/// One kernel of every family (the clang / Lean checks).
fn representative() -> Vec<&'static str> {
    vec![
        "moe_fused_gate_g1250_sqrtsoftplus_e256_k8",
        "moe_fused_gate_g1250_sqrtsoftplus_e384_k6_dualbias",
        "moe_fused_gate_g1250_sigmoid_e256_g8_tg4_k8",
        "moe_fused_gate_g1250_e256_g8_k8_1w_sigmoid_r8",
        "moe_fused_gate_g1250_e256_g8_k8_1w",
        "moe_sorting_g1250_e256_k8_b64",
        "moe_sorting_g1250_e256_k8_m64_mcta",
        "moe_sorting_g1250_e384_k6_m128_mcta64",
        "moe_sorting_g1250_e384_k6_m128_x256",
        "moe_sort_quant_scatter_g1250_e48_k6_m32_x256_mxfp4_d5120_ssh",
        "moe_quant_scatter_g1250_mxfp8_k8_d7168",
        "moe_quant_scatter_g1250_mxfp4_k6_d5120",
        "grouped_moe_stage1_g1250_a8w4_bm16_d7168_i2048_qfp8",
        "grouped_moe_stage1_g1250_a4w4_bm64_d5120_i2304",
        "grouped_moe_stage1_g1250_a4w4_bm64_d5120_i2304_qfp4_bps_ssh_opt_w14_r3_ps_a14",
        "grouped_moe_stage1_g1250_a4w4_bm128_d5120_i2304_qfp4_bps_ssh_rs_f4_opt_w4_r3_xr_a14",
        "grouped_moe_stage1_g1250_a8w4_bm64_d5120_i2304_qfp8_bps_ssh_rs_opt_w14_r3_n256_xr_a14",
        "grouped_moe_stage2_g1250_a8w4_bm16_i2048_d7168_atomic",
        "grouped_moe_stage2_g1250_a4w4_bm128_i3072_d7168",
        "grouped_moe_stage2_g1250_a8w4_bm64_i2304_d5120_bps_ssh_rs_opt_w14_r3_n512_nt_xr_a14",
        "moe_gather_reduce_g1250_k8_d7168_shared",
        "hc_sinkhorn_mix_g1250_hc4_d7168",
        "hc_sinkhorn_mix_g1250_hc4_d5120_rmsnorm_mxfp8_preshuf",
        "hc_sinkhorn_dot_part_g1250_hc4_d7168",
        "hc_sinkhorn_apply_g1250_hc4_d5120_rmsnorm_mxfp8_preshuf",
        "hc_sinkhorn_wmma_g1250_hc4_d5120_s32",
        "hc_sinkhorn_wmma_g1250_hc4_d7168_s8_rmsnorm_mxfp8_preshuf",
        "hc_sinkhorn_wmma_g1250_hc4_d5120_rmsnorm_mxfp8",
        // the delayed seam: the low-register forms (`_v256`: <= 256 VGPRs, no VGPR bank switch: the register ledger of the Lean check), the split-1 form and D = 7168 at L with its ONE input slot per wave
        "hc_mega_wmma_g1250_hc4_d5120_v256_a14",
        "hc_mega_wmma_g1250_hc4_d5120_s32_rmsnorm_mxfp8_preshuf_v256",
        "hc_mega_wmma_g1250_hc4_d7168",
        "hc_mega_wmma_g1250_hc4_d7168_rmsnorm_mxfp8_preshuf_v256",
    ]
}

/// The code object of a whole kernel assembled in-process holds the same `.text` as clang's for the same assembly.
#[test]
fn representative_kernels_encode_like_clang() {
    let Some(mc) = mc() else { return };
    let bin = std::path::Path::new(&mc).parent().unwrap().to_path_buf();
    let dir = std::env::temp_dir().join(format!("g1250_moe_mhc_{}", std::process::id()));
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

/// Representative kernels of every family pass the Lean 4 export and machine check as one bundle: `ProtoSafe` (the TDM rings, the sort's LDS tiles, the mHC reduction tiles), `AsmPathSafe` (the
/// emitted assembly) and the register ledger.
#[test]
fn representative_kernels_pass_lean() {
    use amdgpu_codegen::lean_export::{check_lean_with_env, combine_lean_bundles, export_kernel_lean};
    let Some(env) = lean_env() else { return };
    let names = representative();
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
        check_lean_with_env(env, &combine_lean_bundles(&refs), &format!("g1250_moe_mhc_bundle_{i}"))
    });
    assert!(bad.is_empty(), "the representative MoE / mHC kernels must pass Lean 4 verification:\n{}", bad.join("\n"));
}

/// The refined opt-in delayed seam (`_xr<G>` XCD-local workgroup raster, `_m2` mode 2, `_xb` `sched_xdl_nostall`, `_sr` scheduler options; the names `g1250_mhc_mega_kernel_opt` returns for the 32-way split forms): every width / form
/// compiles, stays in 256 VGPRs, has the arrival atomics at device scope and no `ds_permute`; a raster other than a power of two <= SPLIT is no name.
#[test]
fn the_refined_mega_kernels_compile_and_keep_the_exchange_contract() {
    let mut names = Vec::new();
    for d in [5120u32, 7168] {
        for sfx in ["", "_rmsnorm_mxfp8", "_rmsnorm_mxfp8_preshuf"] {
            names.push(format!("hc_mega_wmma_g1250_hc4_d{d}_s32{sfx}_xr8_v256_m2_xb_sr"));
            names.push(format!("hc_mega_wmma_g1250_hc4_d{d}_s32{sfx}_xr8_v256"));
        }
    }
    names.push("hc_mega_wmma_g1250_hc4_d5120_s32_xr".to_string());
    names.push("hc_mega_wmma_g1250_hc4_d5120_s16_xr16_v256".to_string());
    let bad = par(&names, |n| {
        let asm = compile(n)?.asm;
        let v: i64 = asm.lines().find_map(|l| l.trim().strip_prefix(".vgpr_count:")).and_then(|v| v.trim().parse().ok()).unwrap_or(0);
        let lo = n.contains("_v256");
        if (lo && v > 256) || asm.contains("ds_permute") || asm.contains("ds_bpermute") || ((n.contains("_s32") || n.contains("_s16")) && !asm.contains("buffer_atomic_add_u32")) {
            return Err(format!("{n}: {v} VGPRs"));
        }
        if n.contains("_s32") {
            assert_arrival_atomics_are_device_scope(&asm, n);
        }
        Ok(())
    });
    assert!(bad.is_empty(), "{}", bad.join("\n"));
    for n in ["hc_mega_wmma_g1250_hc4_d5120_xr8_v256", "hc_mega_wmma_g1250_hc4_d5120_s4_xr8", "hc_mega_wmma_g1250_hc4_d5120_s32_xr3", "hc_mega_wmma_g1250_hc4_d5120_s32_xr64"] {
        assert!(amdgpu_kernels::kernel_by_name(n).is_none(), "{n}");
    }
}

/// The opt-in low-register delayed seam (`_v256`, `MegaCfg::lo`): every valid form compiles with at most 256 VGPRs, NO `s_set_vgpr_msb` (no VGPR bank switch), no spill and at most 320 KiB of LDS; D = 7168 at L (`split = 1`)
/// builds with ONE input slot per wave (325,888 B of LDS, 229,632 of them the staged collapse); the shipped two-slot forms keep their sizes.
#[test]
fn the_low_register_mega_kernels_stay_in_256_vgprs_without_bank_switches() {
    let field = |asm: &str, k: &str| -> i64 { asm.lines().find_map(|l| l.trim().strip_prefix(k)).and_then(|v| v.trim().parse().ok()).unwrap_or_else(|| panic!("{k}")) };
    let lo: Vec<String> = canonical().into_iter().filter(|n| n.starts_with("hc_mega_wmma_") && n.ends_with("_v256")).collect();
    assert!(lo.len() >= 20 && lo.iter().any(|n| n.contains("d7168_v256")) && lo.iter().any(|n| n.contains("_s32_")), "{lo:?}");
    let bad = par(&lo, |n| {
        let asm = compile(n)?.asm;
        let (v, l, s) = (field(&asm, ".vgpr_count:"), field(&asm, ".group_segment_fixed_size:"), field(&asm, ".private_segment_fixed_size:"));
        let msb = asm.lines().filter(|l| l.trim_start().starts_with("s_set_vgpr_msb")).count();
        if v > 256 || msb != 0 || s != 0 || l > 320 * 1024 || asm.contains("ds_permute") || asm.contains("ds_bpermute") {
            return Err(format!("{n}: {v} VGPRs, {msb} s_set_vgpr_msb, {s} B scratch, {l} B LDS"));
        }
        Ok(())
    });
    assert!(bad.is_empty(), "{}", bad.join("\n"));
    // D = 7168 at L: one input slot (the two-slot form would need 377,088 B); the shipped D = 5120 two-slot sizes are unchanged
    let l = |n: &str| field(&compile(n).unwrap_or_else(|e| panic!("{e}")).asm, ".group_segment_fixed_size:");
    assert_eq!(l("hc_mega_wmma_g1250_hc4_d7168"), 325_888);
    assert_eq!(l("hc_mega_wmma_g1250_hc4_d7168_v256"), 325_888);
    assert_eq!((l("hc_mega_wmma_g1250_hc4_d5120"), l("hc_mega_wmma_g1250_hc4_d5120_s32")), (311_552, 154_880));
}

/// Names outside the families' sets are not kernels (no panic, `None`).
#[test]
fn names_outside_the_set_are_rejected() {
    for n in [
        // the delayed seam: `_v256` is the last suffix; an odd chunk count per wave, an over-wide stream (the collapse alone exceeds the LDS) and a misspelt form are no kernels
        "hc_mega_wmma_g1250_hc4_d5120_v256_s32",
        "hc_mega_wmma_g1250_hc4_d5120_s32_v128",
        "hc_mega_wmma_g1250_hc4_d5120_s4_v256",
        "hc_mega_wmma_g1250_hc4_d16384_v256",
        "hc_mega_wmma_g1250_hc4_d5120_preshuf_v256",
        "moe_fused_gate_g1250_sqrtsoftplus_e100_k8",
        "moe_fused_gate_g1250_sqrtsoftplus_e256_k9",
        "moe_fused_gate_g1250_sqrtsoftplus_e256_k0",
        "moe_fused_gate_g1250_sigmoid_e256_g4_tg2_k8",
        "moe_fused_gate_g1250_sigmoid_e256_g8_tg9_k8",
        "moe_fused_gate_g1250_tanh_e256_k8",
        "moe_fused_gate_g1250_e256_g8_k8_1w_r3",
        "moe_fused_gate_g1250_e256_g8_k8_4r_w3",
        "moe_fused_gate_g1250_e256_g8_k8_4r_tanh",
        "moe_fused_gate_g1250_e256_g8_k8_1w_tanh",
        "moe_fused_gate_g1250_e256_g8_k8_2w",
        "moe_fused_gate_g1250_e384_g8_k8_1w",
        "moe_fused_gate_g1250_e256_g16_k8_1w",
        "moe_sorting_g1250_e256_k8_b48",
        "moe_sorting_g1250_e4_k8_b64",
        "moe_sorting_g1250_e256_k8_m48_mcta",
        "moe_sorting_g1250_e256_k8_m64_mcta3",
        "moe_sorting_g1250_e256_k8_m64_mcta1",
        "moe_sorting_g1250_e256_k8_m64_mcta512",
        "moe_sorting_g1250_e256_k8_m64_mctax",
        "moe_sorting_g1250_e4_k8_m64_mcta",
        "moe_sorting_g1250_e256_k17_m64_mcta",
        "moe_sorting_g1250_e256_k8_m64",
        "moe_sorting_g1250_e256_k8_m48_x4",
        "moe_sorting_g1250_e256_k8_m64_x3",
        "moe_sorting_g1250_e256_k8_m64_x512",
        "moe_sorting_g1250_e256_k8_m64_x0",
        "moe_sorting_g1250_e4_k8_m64_x4",
        "moe_sorting_g1250_e256_k17_m64_x4",
        "moe_quant_scatter_g1250_mxfp6_k8_d7168",
        "moe_quant_scatter_g1250_mxfp8_k8_d7100",
        "grouped_moe_stage1_g1250_a8w8_bm16_d7168_i2048",
        "grouped_moe_stage1_g1250_a8w4_bm48_d7168_i2048",
        "grouped_moe_stage1_g1250_a8w4_bm16_d7168_i2000",
        "grouped_moe_stage1_g1250_a8w4_bm16_d7100_i2048",
        "grouped_moe_stage1_g1250_a8w4_bm64_d5120_i2304_qfp8_w4_q4",
        "grouped_moe_stage2_g1250_a8w4_bm16_i2048_d7168_qfp8",
        "grouped_moe_stage2_g1250_a4w4_bm32_i2000_d7168",
        "moe_gather_reduce_g1250_k0_d7168",
        "moe_gather_reduce_g1250_k17_d7168",
        "moe_gather_reduce_g1250_k8_d7167",
        "hc_sinkhorn_mix_g1250_hc2_d7168",
        "hc_sinkhorn_mix_g1250_hc4_d7100",
        "hc_sinkhorn_mix_g1250_hc4_d7168_preshuf",
        "hc_sinkhorn_mix_g1250_hc4_d7168_rmsnorm_mxfp4",
        "hc_sinkhorn_dot_part_g1250_hc4_d7168_rmsnorm_mxfp8",
        "hc_sinkhorn_dot_part_g1250_hc4_d7100",
        "hc_sinkhorn_apply_g1250_hc4_d7168_preshuf",
        "hc_sinkhorn_apply_g1250_hc2_d7168",
        "hc_sinkhorn_wmma_g1250_hc2_d7168",
        "hc_sinkhorn_wmma_g1250_hc4_d7100",
        "hc_sinkhorn_wmma_g1250_hc4_d7168_preshuf",
        "hc_sinkhorn_wmma_g1250_hc4_d7168_s0",
        "hc_sinkhorn_wmma_g1250_hc4_d7168_s1",
        "hc_sinkhorn_wmma_g1250_hc4_d7168_s3",
        "hc_sinkhorn_wmma_g1250_hc4_d7168_s64",
        "hc_sinkhorn_wmma_g1250_hc4_d7168_sx",
        "hc_sinkhorn_wmma_g1250_hc4_d05120",
        "hc_sinkhorn_wmma_g1250_hc4_d5120_rmsnorm_mxfp8_s2",
        "hc_sinkhorn_wmma_g1250_hc4_d5120_rmsnorm_mxfp4",
    ] {
        assert!(amdgpu_kernels::kernel_by_name(n).is_none(), "{n} must not be a kernel");
    }
}

// ---- the graph layer ----

/// Every kernel `plan_for_target(.., "gfx1250")` plans over ALL canonical graphs (rows, GEMMs, attention, the DSA indexer, the MoE and hyper-connection families and the full DSv4 decoder block)
/// resolves in the registry and compiles.
#[test]
fn the_gfx1250_launch_plans_name_buildable_kernels() {
    let names: Vec<String> = amdgpu_graph::fusion::canonical::g1250_op_names().into_iter().collect();
    for p in ["moe_fused_gate_g1250", "moe_sort_quant_scatter_g1250", "grouped_moe_stage1_g1250", "grouped_moe_stage2_g1250", "moe_gather_reduce_g1250", "hc_sinkhorn_mix_g1250"] {
        assert!(names.iter().any(|n| n.starts_with(p)), "no planned kernel of the family {p}: {names:?}");
    }
    assert!(names.len() >= 250, "too few planned kernels: {}", names.len());
    let bad = par(&names, |n| compile(n).map(|_| ()));
    assert!(bad.is_empty(), "planned kernels that do not build:\n{}", bad.join("\n"));
}

/// The decoder block graph plans end to end: the mHC + RmsNorm + MXFP8 fusion, the MoE (gather-reduce combine in every regime, with the shared expert) and the gate.
#[test]
fn the_decoder_block_plans_the_fused_seams() {
    let graphs = amdgpu_graph::fusion::canonical::graphs_1250_moe_mhc();
    let mut seen = BTreeSet::new();
    for text in &graphs {
        let g = amdgpu_graph::fusion::ModelGraph::from_json_str(text).unwrap_or_else(|e| panic!("{e}\n{text}"));
        let p = amdgpu_graph::fusion::plan_for_target(&g, "gfx1250").unwrap();
        assert!(p.errors.is_empty(), "{:?}\n{text}", p.errors);
        for l in &p.launches {
            seen.insert(l.rule);
        }
    }
    for r in ["hc_sinkhorn_mix+rmsnorm+quant_mx.g1250", "hc_sinkhorn_mix.g1250", "moe_gate.g1250", "fused_moe.g1250", "gemm.g1250", "mla_decode.g1250"] {
        assert!(seen.contains(r), "rule {r} never fired: {seen:?}");
    }
}

/// Every kernel the `g1250_{moe_plan, moe_gate_kernel, mhc_kernel}` dispatch rules choose over a grid of shapes resolves and compiles.
#[test]
fn the_g1250_moe_and_mhc_dispatch_rules_name_buildable_kernels() {
    let mut names = BTreeSet::new();
    for m in [1u64, 2, 8, 16, 17, 64, 256, 257, 4096] {
        for (e, k, d, inter) in [(256u64, 8u64, 7168u64, 2048u64), (384, 6, 7168, 3072), (128, 3, 5120, 2304), (256, 8, 7168, 384)] {
            for act in ["a8w4", "a4w4"] {
                for shared in [false, true] {
                    if let Some(p) = g1250_moe_plan_ex(m, e, k, d, inter, act, shared) {
                        names.extend(p.kernels());
                    } else {
                        assert!(act == "a4w4" && inter % 256 != 0, "plan expected for m {m} e {e} k {k} d {d} i {inter} {act}");
                    }
                }
            }
        }
        for (e, k) in [(128u64, 3u64), (256, 8), (384, 6), (512, 8)] {
            for dual in [false, true] {
                names.insert(g1250_moe_gate_kernel("sqrtsoftplus", e, k, 0, 0, dual).unwrap());
            }
        }
        names.insert(g1250_moe_gate_kernel("sigmoid", 256, 8, 8, 4, false).unwrap());
        names.insert(g1250_moe_gate_kernel("sigmoid", 384, 6, 16, 8, false).unwrap());
        // the shape-dependent default of the grouped sigmoid gate: the 1-wave form and the 4-rows-per-wave form
        names.insert(g1250_moe_gate_kernel_m(m, "sigmoid", 256, 8, 8, 4, false).unwrap());
        names.insert(g1250_moe_gate_kernel_m(4096, "sigmoid", 256, 8, 8, 4, false).unwrap());
        // the opt-in multi-CTA sort plans
        for (e, k) in [(256u64, 8u64), (384, 6), (512, 8)] {
            for bm in [16u64, 32, 64, 128] {
                if let Some(p) = g1250_moe_sort_mcta_plan(m, e, k, bm) {
                    names.insert(p.kernel);
                }
            }
        }
        // the opt-in 1-wave gate plans
        for rpc in [1u32, 2, 4, 8] {
            for score in ["sigmoid", "sqrtsoftplus"] {
                names.insert(g1250_moe_gate_fast_plan(m, score, 256, 8, 8, 4, rpc).unwrap().kernel);
            }
        }
        for d in [512u64, 2560, 5120, 7168] {
            for (fuse, ps) in [(false, false), (true, false), (true, true)] {
                names.insert(g1250_mhc_kernel(m, 4, d, fuse, ps).unwrap());
                // the opt-in WMMA form: the split rule over the token counts (the plan's kernel resolves and compiles for every shape)
                names.insert(g1250_mhc_wmma_plan(m, 4, d, fuse, ps).unwrap().kernel);
                if let Some(p) = g1250_mhc_mega_plan(m, 4, d, fuse, ps) {
                    names.insert(p.kernel);
                }
                // the opt-in low-register form and D = 7168 at L (one input slot per wave): the CPU-verified plans (silicon timing pending)
                for v256 in [false, true] {
                    if let Some(p) = g1250_mhc_mega_plan_opt(m, 4, d, fuse, ps, v256) {
                        names.insert(p.kernel);
                    }
                }
            }
        }
    }
    for m in [128u64, 512, 1024, 2048, 4096] {
        for d in [5120u64, 7168] {
            names.insert(g1250_mhc_wmma_kernel(m, 4, d, true, true).unwrap());
        }
    }
    let names: Vec<String> = names.into_iter().collect();
    assert!(names.len() > 60, "{} names", names.len());
    let bad = par(&names, |n| compile(n).map(|_| ()));
    assert!(bad.is_empty(), "{} of {} dispatched kernels do not build:\n{}", bad.len(), names.len(), bad.join("\n"));
}

/// Every `buffer_atomic_add_u32` of a cross-CTA arrival protocol (the generation ticket and each poll of the counter) is the returning form at DEVICE scope: `scope:SCOPE_DEV` is
/// `mega_mhc_gfx1250.cu`'s `DEV = 2 << 3`; without it the atomic runs at the default CU scope and a counter written by a CTA on another WGP can be seen through stale CU-scope cache state.
fn assert_arrival_atomics_are_device_scope(asm: &str, name: &str) {
    let atoms: Vec<&str> = asm.lines().map(|l| l.trim()).filter(|l| l.starts_with("buffer_atomic_add_u32")).collect();
    assert!(atoms.len() >= 2, "{name}: the ticket and the poll atomics");
    for l in atoms {
        assert!(l.contains("th:TH_ATOMIC_RETURN") && l.ends_with("scope:SCOPE_DEV"), "{name}: arrival atomic without device scope: `{l}`");
    }
}

/// The signature instructions of the families: the TDM ring + scaled WMMA + wave-uniform tile branch of the grouped GEMMs, the packed-bf16 atomics of the Small combine, the DPP group reductions
/// of the gate, the cross-wave exchange tile of the hyper-connection kernel.
#[test]
fn the_families_have_their_signature_instructions() {
    let asm = |n: &str| compile(n).unwrap_or_else(|e| panic!("{e}")).asm;
    let s1 = asm("grouped_moe_stage1_g1250_a8w4_bm16_d7168_i2048_qfp8");
    assert!(s1.contains("tensor_load_to_lds") && s1.contains("v_wmma_scale_f32_16x16x128_f8f6f4") && s1.contains("v_cvt_scalef32_pk8_fp8_f32") && s1.contains("s_cbranch"), "{s1}");
    let s4 = asm("grouped_moe_stage1_g1250_a4w4_bm64_d5120_i2304");
    assert!(s4.contains("tensor_load_to_lds") && s4.contains("v_wmma_scale_f32_16x16x128_f8f6f4") && !s4.contains("v_cvt_scalef32_pk8_fp8_f32"), "{s4}");
    let at = asm("grouped_moe_stage2_g1250_a8w4_bm16_i2048_d7168_atomic");
    assert!(at.contains("global_atomic_pk_add_bf16") && at.contains("tensor_load_to_lds"), "{at}");
    let base = asm("grouped_moe_stage2_g1250_a8w4_bm64_i2048_d7168");
    assert!(!base.contains("atomic") && base.contains("buffer_store_b128"), "{base}");
    let gate = asm("moe_fused_gate_g1250_sqrtsoftplus_e256_k8");
    assert!(gate.contains("v_log_f32") && gate.contains("v_sqrt_f32") && gate.contains("quad_perm"), "{gate}");
    // the 1-wave gate: one wave per row, the quad exchanges + the all-reduces are DPP / `v_permlane_xor_b32` only: no LDS, no barrier, no ds_permute / ds_bpermute
    for n in ["moe_fused_gate_g1250_e256_g8_k8_1w", "moe_fused_gate_g1250_e256_g8_k8_1w_r8", "moe_fused_gate_g1250_e256_g8_k8_1w_sigmoid", "moe_fused_gate_g1250_e256_g8_k8_1w_sigmoid_r8"] {
        let g1 = asm(n);
        assert!(g1.contains("quad_perm:[1,0,3,2]") && g1.contains("quad_perm:[2,3,0,1]") && g1.contains("row_xmask:4") && g1.contains("row_xmask:8") && g1.contains("v_permlane_xor_b32"), "{n}: {g1}");
        assert!(!g1.contains("ds_") && !g1.contains("s_barrier") && !g1.contains("global_atomic") && !g1.contains("buffer_atomic"), "{n}: {g1}");
        assert!(g1.contains(".amdhsa_group_segment_fixed_size 0"), "{n}: LDS");
        let spill = g1.lines().find(|l| l.contains("vgpr_spill_count") || l.contains("scratch")).map(|l| l.to_string());
        assert!(spill.map_or(true, |l| l.contains(" 0")), "{n}: spills");
    }
    // the 4-rows-per-wave gate: the quad / half-mirror DPP all-reduces and the 3-input maxima, the staged `s` values in the wave's private LDS region (one b128 store + one b32 load each), no ds_permute / ds_bpermute
    for n in ["moe_fused_gate_g1250_e256_g8_k8_4r_sigmoid", "moe_fused_gate_g1250_e256_g8_k8_4r_sigmoid_w4"] {
        let g4 = asm(n);
        assert!(g4.contains("quad_perm:[1,0,3,2]") && g4.contains("quad_perm:[2,3,0,1]") && g4.contains("row_half_mirror") && g4.contains("v_max3_i32") && g4.contains("v_min3_i32") && g4.contains("ds_store_b128") && g4.contains("ds_load_b32"), "{n}: {g4}");
        assert!(!g4.contains("ds_permute") && !g4.contains("ds_bpermute") && !g4.contains("s_barrier") && !g4.contains("global_atomic") && !g4.contains("buffer_atomic"), "{n}");
    }
    // the multi-CTA sort: the device-scope count exchange (SC1 stores + release, the generation ticket + bounded poll, acquire + SC1 loads), the same LDS counting + DPP scan, no ds_permute / ds_bpermute
    for n in ["moe_sorting_g1250_e256_k8_m64_mcta", "moe_sorting_g1250_e384_k6_m128_mcta64"] {
        let mc = asm(n);
        assert!(mc.contains("buffer_atomic_add_u32") && mc.contains("scope:SCOPE_DEV") && mc.contains("global_wb") && mc.contains("global_inv") && mc.contains("ds_add_u32") && mc.contains("row_shr:8"), "{n}: {mc}");
        assert!(!mc.contains("ds_permute") && !mc.contains("ds_bpermute"), "{n}");
        assert!(mc.contains("s_barrier_signal"), "{n}");
        // every arrival-counter atomic (the ticket and each poll) is performed at DEVICE scope (`mega_mhc_gfx1250.cu`: `DEV = 2 << 3`), never at the default CU scope
        assert_arrival_atomics_are_device_scope(&mc, n);
    }
    // the exchange-free multi-CTA sort: the LDS counting + DPP scan of the one-CTA sort, NO cross-CTA exchange (no global atomic, no device-scope access, no L2 write-back / invalidate), no ds_permute / ds_bpermute
    for n in ["moe_sorting_g1250_e384_k6_m128_x256", "moe_sorting_g1250_e256_k8_m64_x64"] {
        let x = asm(n);
        assert!(x.contains("ds_add_u32") && x.contains("row_shr:8") && x.contains("s_barrier_signal"), "{n}: {x}");
        assert!(!x.contains("buffer_atomic") && !x.contains("global_atomic") && !x.contains("SCOPE_DEV") && !x.contains("global_wb") && !x.contains("global_inv"), "{n}: {x}");
        assert!(!x.contains("ds_permute") && !x.contains("ds_bpermute"), "{n}");
    }
    let sort = asm("moe_sorting_g1250_e256_k8_b64");
    assert!(sort.contains("ds_add_u32") && sort.contains("s_barrier_signal"), "{sort}");
    // the scan of the padded counts is the wave32 DPP scan + the wave totals through LDS (no Hillis-Steele ping-pong: 1 barrier instead of 10)
    assert!(sort.contains("row_shr:1") && sort.contains("row_shr:8") && sort.contains("v_readlane_b32"), "{sort}");
    assert_eq!(sort.matches("s_barrier_signal").count(), 5, "{sort}");
    let part = asm("hc_sinkhorn_dot_part_g1250_hc4_d7168");
    assert!(part.contains("buffer_load_b128") && part.contains("buffer_store_b32") && part.contains("s_barrier_signal") && !part.contains("global_atomic"), "{part}");
    let apply = asm("hc_sinkhorn_apply_g1250_hc4_d7168_rmsnorm_mxfp8");
    assert!(apply.contains("v_rcp_f32") && apply.contains("v_cvt_scalef32_pk8_fp8_f32") && !apply.contains("hc_fn"), "{apply}");
    // the WMMA form: bf16 hi / lo WMMAs straight from global loads (no TDM, no LDS operands), the DPP Sinkhorn (row_xmask / quad_perm: no ds_permute / ds_bpermute), the arrival counter of the split
    // form (a device-scope atomic + release / acquire), the fused norm + MXFP8 quantization
    let w = asm("hc_sinkhorn_wmma_g1250_hc4_d5120_s32_rmsnorm_mxfp8_preshuf");
    assert!(w.contains("v_wmma_f32_16x16x32_bf16") && w.contains("row_xmask:4") && w.contains("quad_perm") && w.contains("v_permlane_xor_b32") && w.contains("v_cvt_scalef32_pk8_fp8_f32"), "{w}");
    // (the exchange publishes with device-scope stores and polls with device-scope loads: no L2 write-back / invalidate)
    assert!(w.contains("buffer_atomic_add_u32") && w.contains("scope:SCOPE_DEV") && !w.contains("global_wb") && !w.contains("global_inv"), "{w}");
    assert_arrival_atomics_are_device_scope(&w, "hc_sinkhorn_wmma_g1250_hc4_d5120_s32_rmsnorm_mxfp8_preshuf");
    assert!(!w.contains("ds_permute") && !w.contains("ds_bpermute") && !w.contains("tensor_load_to_lds"), "{w}");
    // the delayed seam: the tensor data mover's input ring, packed f32 FMAs, WMMAs from the LDS operand slot, DPP gates; the split form's arrival atomics are device scope
    let m = asm("hc_mega_wmma_g1250_hc4_d5120_s32_rmsnorm_mxfp8_preshuf");
    assert!(m.contains("tensor_load_to_lds") && m.contains("s_wait_tensorcnt") && m.contains("v_pk_fma_f32") && m.contains("v_wmma_f32_16x16x32_bf16") && m.contains("row_xmask:4") && m.contains("quad_perm") && m.contains("v_cvt_scalef32_pk8_fp8_bf16"), "{m}");
    assert!(m.contains("buffer_atomic_add_u32") && !m.contains("ds_permute") && !m.contains("ds_bpermute"), "{m}");
    assert_arrival_atomics_are_device_scope(&m, "hc_mega_wmma_g1250_hc4_d5120_s32_rmsnorm_mxfp8_preshuf");
    let m1 = asm("hc_mega_wmma_g1250_hc4_d5120");
    assert!(m1.contains("tensor_load_to_lds") && m1.contains("th:TH_STORE_NT") && !m1.contains("buffer_atomic") && !m1.contains("ds_permute") && !m1.contains("ds_bpermute"), "{m1}");
    let w1 = asm("hc_sinkhorn_wmma_g1250_hc4_d7168");
    assert!(w1.contains("v_wmma_f32_16x16x32_bf16") && w1.contains("th:TH_STORE_NT") && !w1.contains("buffer_atomic") && !w1.contains("ds_permute") && !w1.contains("ds_bpermute"), "{w1}");
    let hc = asm("hc_sinkhorn_mix_g1250_hc4_d7168_rmsnorm_mxfp8");
    assert!(hc.contains("v_readlane_b32") && hc.contains("ds_store_b32") && hc.contains("v_cvt_scalef32_pk8_fp8_f32") && hc.contains("s_barrier_signal"), "{hc}");
}
