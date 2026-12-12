//! The gfx1250 MLA stage library (`amdgpu_stage::attention::mla_v4`, docs/g1250-mla-v4.md) and the Wave-2 compiler opt-ins (`unpin_async`, `msblive`, `addrhoist`), checked on the host only (no GPU):
//! * every canonical kernel of the families - dense / sparse / 2-source absorbed decode at qh 8 .. 128 (single and `_kvsplit`), the non-absorbed prefill (a8w8 / bf16, causal, block-sparse), the compressed-KV
//!   kernels, `mla_reduce` - compiles for `gfx1250` through the verifiers (IR verify with GV-STAGE and the tile protocol of the TDM / async rings, global / tensor bounds, the G5 hang rules), assembles
//!   in-process to a code object, and its instruction lines encode like the pinned `llvm-mc`;
//! * representative kernels pass the Lean 4 export / check (`ProtoSafe`, `AsmPathSafe`, ledger), the `msblive` ones included (`AsmLifetime` with the VGPR windows joined at the CFG merges);
//! * the three Wave-2 compiler tokens do what they claim on small kernels: fewer `s_set_vgpr_msb`, no matrix-pipe `va_vdst(0)` drain in front of the address-fed loads, address arithmetic scheduled
//!   across the async copies;
//! * every kernel of `plan_for_target(.., "gfx1250")` and of the `amdgpu_graph::dispatch::g1250_mla_*` rules resolves in `by_name` and compiles.

use amdgpu_dsl::*;
use amdgpu_graph::dispatch::*;
use std::collections::BTreeSet;
use std::process::Command;

/// The canonical kernels of the families.
fn canonical() -> Vec<String> {
    let mut v = Vec::new();
    for h in [8, 16, 32, 64, 128] {
        v.push(format!("mla_decode_g1250_qh{h}"));
        v.push(format!("mla_decode_g1250_qh{h}_kvsplit"));
    }
    for h in [16, 32, 64] {
        for src in ["", "_2src"] {
            v.push(format!("mla_decode_sparse_g1250_qh{h}{src}"));
            v.push(format!("mla_decode_sparse_g1250_qh{h}{src}_kvsplit"));
        }
    }
    for t in ["a8w8", "bf16"] {
        for c in ["", "_causal"] {
            for sp in ["", "_sparse"] {
                v.push(format!("mla_prefill_g1250_{t}_hd192_v128{c}{sp}"));
            }
        }
    }
    for r in [2, 4] {
        for d in ["bf16", "fp8"] {
            v.push(format!("fused_compress_kv_g1250_r{r}_d512_{d}"));
        }
    }
    v.push("mla_reduce_g1250_d512".to_string());
    for s in [2, 4, 8, 16, 32] {
        v.push(format!("mla_reduce_g1250_d512_s{s}"));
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
    compile_f(&f)
}

fn compile_f(f: &Function) -> Result<amdgpu_codegen::Compiled, String> {
    amdgpu_codegen::compile_target(f, "gfx1250").map_err(|e| format!("{}: {}", f.name, e.lines().take(6).collect::<Vec<_>>().join(" | ")))
}

/// The IR verifiers as the gfx1250 pipeline runs them (GV-STAGE hand-over contracts, tile protocol, bounds): no error findings.
fn verify(name: &str) -> Result<(), String> {
    let f = amdgpu_kernels::kernel_by_name(name).ok_or_else(|| format!("{name}: not in the registry"))?;
    let tgt = amdgpu_codegen::target::by_name("gfx1250").unwrap();
    let rep = amdgpu_codegen::target::with_target(tgt, || amdgpu_codegen::gpu_verify::verify_ir(&f));
    let errs: Vec<String> = rep.findings.iter().filter(|x| x.severity == amdgpu_codegen::gpu_verify::Severity::Error).map(|x| format!("[{}] {}", x.code, x.msg)).collect();
    if errs.is_empty() {
        Ok(())
    } else {
        Err(format!("{name}: {}", errs.iter().take(4).cloned().collect::<Vec<_>>().join(" | ")))
    }
}

#[test]
fn the_canonical_kernels_compile_verify_and_assemble_for_gfx1250() {
    let names = canonical();
    assert_eq!(names.len(), 40, "{}", names.len());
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

fn instruction_lines(asm: &str) -> Vec<String> {
    asm.lines().map(|l| l.trim().to_string()).filter(|l| ["s_", "v_", "global_", "ds_", "buffer_", "tensor_"].iter().any(|p| l.starts_with(p)) && !l.starts_with("s_branch") && !l.starts_with("s_cbranch")).collect()
}

fn v41_canonical() -> Vec<String> {
    vec![
        "mla_v41_g1250_qh64_a8w4".into(),
        "mla_v41_g1250_qh64_a8w4_c".into(),
        "mla_v41_g1250_qh64_a8w8".into(),
        "mla_v41_g1250_qh64_a8w8_c".into(),
    ]
}

fn tdm_sparse_canonical() -> Vec<String> {
    let mut v = Vec::new();
    for h in [16, 32, 64, 128] {
        for src in ["", "_2src"] {
            for sp in ["", "_kvsplit"] {
                v.push(format!("mla_decode_sparse_g1250_qh{h}_ih_tdm{src}{sp}"));
            }
        }
    }
    v
}

#[test]
fn the_emitted_instructions_encode_like_llvm_mc() {
    let Some(mc) = mc() else { return };
    let names: Vec<String> = canonical().into_iter().chain(fast_canonical()).chain(v41_canonical()).chain(tdm_sparse_canonical()).collect();
    let per: Vec<Vec<String>> = {
        let out = std::sync::Mutex::new(Vec::new());
        par(&names, |n| {
            let c = compile(n)?;
            out.lock().unwrap().push(instruction_lines(&c.asm));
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
    let dir = std::env::temp_dir().join(format!("g1250_mla_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for k in [
        "mla_decode_g1250_qh16",
        "mla_decode_g1250_qh64_kvsplit",
        "mla_decode_sparse_g1250_qh32_2src",
        // the fast generation: independent head waves (dense single / split / two-page, sparse 2-source) and the wide prefill (8 waves, 1 and 2 Q tiles per wave)
        "mla_decode_g1250_qh16_ih",
        "mla_decode_g1250_qh64_ih_kvsplit",
        "mla_decode_g1250_qh128_ih",
        "mla_decode_g1250_qh32_ih_p2",
        "mla_decode_sparse_g1250_qh64_ih_2src",
        "mla_prefill_g1250_bf16_m32x8_causal",
        "mla_prefill_g1250_a8w8_bm128_sparse",
        "mla_prefill_g1250_a8w8_hd192_v128_causal",
        "mla_prefill_g1250_bf16_hd192_v128_sparse",
        "fused_compress_kv_g1250_r4_d512_fp8",
        "mla_reduce_g1250_d512_s8",
        "mla_v41_g1250_qh64_a8w4",
        "mla_v41_g1250_qh64_a8w4_c",
        "mla_decode_sparse_g1250_qh64_ih_tdm_2src",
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

// ---- the fast generation (docs/g1250-mla-v4.md section 9): independent head waves, permlane softmax, Fp8_16x16x128, the wide-tile prefill ----

/// The fast kernels: dense decode qh16 .. 128 (+ the two-page `_p2` for qh <= 64), sparse qh32 .. 128 (+ `_2src`), single and `_kvsplit`; the prefill `{a8w8, bf16} x {bm128, m32x8} x {causal} x {sparse}`.
fn fast_canonical() -> Vec<String> {
    let mut v = Vec::new();
    for h in [16, 32, 64, 128] {
        for sp in ["", "_kvsplit"] {
            v.push(format!("mla_decode_g1250_qh{h}_ih{sp}"));
            if h <= 64 {
                v.push(format!("mla_decode_g1250_qh{h}_ih_p2{sp}"));
            }
        }
    }
    for h in [32, 64, 128] {
        for src in ["", "_2src"] {
            for sp in ["", "_kvsplit"] {
                v.push(format!("mla_decode_sparse_g1250_qh{h}_ih{src}{sp}"));
            }
        }
    }
    for t in ["a8w8", "bf16"] {
        for w in ["bm128", "m32x8"] {
            for c in ["", "_causal"] {
                for sp in ["", "_sparse"] {
                    v.push(format!("mla_prefill_g1250_{t}_{w}{c}{sp}"));
                }
            }
        }
    }
    v
}

/// The VGPR count of a compiled kernel (the descriptor's `.amdhsa_next_free_vgpr`).
fn next_free_vgpr(asm: &str) -> u32 {
    asm.lines().find_map(|l| l.trim().strip_prefix(".amdhsa_next_free_vgpr ").and_then(|v| v.trim().parse().ok())).expect("a VGPR count in the descriptor")
}

/// Every fast kernel verifies (GV-STAGE, the tile protocol, bounds), compiles for gfx1250 through the hang rules, assembles in-process, stays inside the LDS and the launch-time register budget of its
/// wave count (8 waves = 2 per SIMD: at most 512 VGPRs), spills nothing, and its softmax exchange is `v_permlane_xor_b32` only (no `ds_permute` / `ds_bpermute`, no private exchange tile).
#[test]
fn the_fast_kernels_compile_verify_and_assemble_for_gfx1250() {
    let names = fast_canonical();
    assert_eq!(names.len(), 14 + 12 + 16, "{}", names.len());
    let bad = par(&names, |n| {
        verify(n)?;
        let c = compile(n)?;
        let f = amdgpu_kernels::kernel_by_name(n).unwrap();
        assert!(f.lds_bytes <= 320 * 1024, "{n}: {} bytes of LDS", f.lds_bytes);
        let asm = &c.asm;
        assert!(!asm.contains("ds_permute") && !asm.contains("ds_bpermute") && !asm.contains("scratch_"), "{n}: a LDS permute / a spill");
        assert!(asm.contains("v_permlane_xor_b32"), "{n}: the softmax exchange is one v_permlane_xor_b32");
        let waves = f.workgroup_size / 32;
        let vgprs = next_free_vgpr(asm);
        assert!(waves < 8 || vgprs <= 512, "{n}: {vgprs} VGPRs with {waves} waves (2 per SIMD: at most 512)");
        amdgpu_codegen::amdgpu_target::gfx1250_co::assemble(asm).map(|co| assert!(co.len() > 64, "{n}")).map_err(|e| format!("{n}: in-process .co: {e}"))
    });
    assert!(bad.is_empty(), "{} of {} fast kernels fail:\n{}", bad.len(), names.len(), bad.join("\n"));
}

/// The signature instructions of the fast generation: the K = 128 WMMA for the nope dims, the single permlane exchange, no private exchange tiles (the LDS holds the ring and the table only), and the
/// wide prefill's 8 waves with 1 / 2 Q tiles per wave (the K / V fragment reads shared by the tiles).
#[test]
fn the_fast_families_have_their_signature_instructions() {
    let asm = |n: &str| compile(n).unwrap_or_else(|e| panic!("{e}")).asm;
    let d = asm("mla_decode_g1250_qh64_ih");
    assert!(d.contains("v_wmma_f32_16x16x128_fp8_fp8") && d.contains("v_wmma_f32_16x16x64_fp8_fp8") && d.contains("ds_load_tr8_b64") && d.contains("tensor_load_to_lds"), "{d}");
    // the page maximum: one permlane per window (the loop body) + the row sum at the end; the exchange is not an LDS round trip
    assert_eq!(d.matches("v_permlane_xor_b32").count(), 4, "{d}");
    let lds = |n: &str| amdgpu_kernels::kernel_by_name(n).unwrap().lds_bytes;
    // ring of 4 x 37888 + the 4 KiB page table: no RED / PBUF / ABUF tiles
    assert_eq!(lds("mla_decode_g1250_qh64_ih"), 4 * 37888 + 4096);
    // all qh share ONE wave program: the instruction count does not grow with the heads (independent waves)
    let wm = |n: &str| asm(n).matches("v_wmma_").count();
    assert_eq!(wm("mla_decode_g1250_qh16_ih"), wm("mla_decode_g1250_qh128_ih"));
    // the two-page window: the PV product is a K = 128 WMMA too
    let p2 = asm("mla_decode_g1250_qh32_ih_p2");
    assert!(p2.matches("v_wmma_f32_16x16x128_fp8_fp8").count() > 3 * d.matches("v_wmma_f32_16x16x128_fp8_fp8").count(), "{p2}");
    // sparse: per-token async gathers, no tensor loads; qh16 would put 72 copies per lane past the 6-bit ASYNCcnt and is not a fast sparse kernel
    let s = asm("mla_decode_sparse_g1250_qh32_ih");
    assert!(s.contains("global_load_async_to_lds_b128") && s.contains("s_wait_asynccnt") && !s.contains("tensor_load_to_lds"), "{s}");
    assert!(asm("mla_decode_sparse_g1250_qh64_ih_2src").contains("s_cselect_b64"));
    assert!(amdgpu_kernels::kernel_by_name("mla_decode_sparse_g1250_qh16_ih").is_none() && amdgpu_kernels::kernel_by_name("mla_decode_g1250_qh8_ih").is_none());
    assert!(amdgpu_kernels::kernel_by_name("mla_decode_g1250_qh128_ih_p2").is_none());
    // prefill: 3-slot 128-key super-tile ring on bf16 (`3 * (64,128 + 45,056) = 327,552` B on 8-wave `m32x8` with `97.0%` = `131,072 / 135,168` lockstep cross-`64 KiB`-segment offset separation; `6 * 45,056 = 270,336` B on 4-wave `m32x4`)
    let (b1, b2) = (asm("mla_prefill_g1250_bf16_bm128"), asm("mla_prefill_g1250_bf16_m32x8"));
    assert!(b1.contains("v_wmma_f32_16x16x32_bf16") && b1.contains("ds_load_tr16_b128") && b1.contains("v_permlane_xor_b32"), "{b1}");
    assert!(b2.matches("ds_load_tr16_b128").count() <= b1.matches("ds_load_tr16_b128").count() + 8 && b2.matches("v_wmma_f32_16x16x32_bf16").count() >= 2 * b1.matches("v_wmma_f32_16x16x32_bf16").count() - 8);
    let ring = |n: &str| amdgpu_kernels::kernel_by_name(n).unwrap().lds_bytes;
    let sub_bytes: usize = 64 * 432 + 64 * 272;
    let hi_off: usize = 64_128;
    let slot_stride: usize = hi_off + sub_bytes;
    assert_eq!(ring("mla_prefill_g1250_bf16_m32x8"), (3 * slot_stride) as u32);
    assert_eq!(ring("mla_prefill_g1250_bf16_m32x4"), (6 * sub_bytes) as u32);
    let cross_seg_bytes: usize = (0..3)
        .map(|s| (0..sub_bytes).filter(|&x| (s * slot_stride + x) / 65_536 != (s * slot_stride + hi_off + x) / 65_536).count())
        .sum();
    assert_eq!(cross_seg_bytes, 131_072);
    assert_eq!(amdgpu_kernels::kernel_by_name("mla_prefill_g1250_bf16_m32x8").unwrap().workgroup_size, 256);
    let a = asm("mla_prefill_g1250_a8w8_m32x8_causal_sparse");
    assert!(a.contains("v_wmma_f32_16x16x64_fp8_fp8") && a.contains("ds_load_tr8_b64") && a.contains("v_cvt_pk_fp8_f32"), "{a}");
}

/// Names outside the fast sets are not kernels.
#[test]
fn fast_mla_names_outside_the_set_are_rejected() {
    for n in [
        "mla_decode_g1250_qh24_ih",
        "mla_decode_g1250_qh256_ih",
        "mla_decode_g1250_qh16_ih_2src",
        "mla_decode_sparse_g1250_qh16_ih",
        "mla_decode_g1250_qh64_ih_p3",
        "mla_decode_g1250_qh64_p2_ih",
        "mla_prefill_g1250_bf16_m16x8",
        "mla_prefill_g1250_bf16_m32x8_sparse_causal",
        "mla_prefill_g1250_fp16_m32x8",
    ] {
        assert!(amdgpu_kernels::kernel_by_name(n).is_none(), "{n} must not be a kernel");
    }
}

// ---- the family structure: the signature instructions of each stage ----

#[test]
fn the_families_have_their_signature_instructions() {
    let asm = |n: &str| compile(n).unwrap_or_else(|e| panic!("{e}")).asm;
    // dense decode: the tensor data mover ring, the fp8 WMMA, the transposing V reads, the base-2 softmax
    let d = asm("mla_decode_g1250_qh16");
    assert!(d.contains("tensor_load_to_lds") && d.contains("s_wait_tensorcnt") && d.contains("v_wmma_f32_16x16x64_fp8_fp8") && d.contains("ds_load_tr8_b64") && d.contains("v_exp_f32"), "{d}");
    assert!(d.contains("v_cvt_pk_bf16_f32") && d.contains("global_store_b128"), "the bf16 LDS-staged output");
    // multi-tile: the K / V fragments are shared: the WMMA count scales with the Q tiles, the LDS reads do not
    let (d1, d4) = (asm("mla_decode_g1250_qh16"), asm("mla_decode_g1250_qh64"));
    let (w1, w4) = (d1.matches("v_wmma_f32_16x16x64_fp8_fp8").count(), d4.matches("v_wmma_f32_16x16x64_fp8_fp8").count());
    assert!(w4 >= 4 * w1 - 8 && w4 <= 4 * w1 + 8, "qh64 runs 4 Q tiles of WMMAs: {w1} -> {w4}");
    assert!(d4.matches("ds_load_tr8_b64").count() <= 2 * d1.matches("ds_load_tr8_b64").count() + 8, "the V reads are shared by the Q tiles");
    // kv split: f32 partials; the 2-source form selects its pool with s_cselect_b64
    let sp = asm("mla_decode_g1250_qh16_kvsplit");
    assert!(sp.contains("v_wmma_f32_16x16x64_fp8_fp8") && !sp.contains("v_cvt_pk_bf16_f32"), "the partials are f32");
    // sparse: per-token async gathers (no tensor loads), unpinned
    let s = asm("mla_decode_sparse_g1250_qh16");
    assert!(s.contains("global_load_async_to_lds_b128") && s.contains("s_wait_asynccnt") && !s.contains("tensor_load_to_lds"), "{s}");
    assert!(asm("mla_decode_sparse_g1250_qh32_2src").contains("s_cselect_b64"), "the page's source pool select");
    // prefill: fp8 (3 x 64) and bf16 (6 x 32) K, the register-resident P
    let a8 = asm("mla_prefill_g1250_a8w8_hd192_v128");
    assert!(a8.contains("v_wmma_f32_16x16x64_fp8_fp8") && a8.contains("ds_load_tr8_b64") && a8.contains("v_cvt_pk_fp8_f32") && a8.contains("tensor_load_to_lds"), "{a8}");
    let b16 = asm("mla_prefill_g1250_bf16_hd192_v128_causal");
    assert!(b16.contains("v_wmma_f32_16x16x32_bf16") && b16.contains("ds_load_tr16_b128") && !b16.contains("v_wmma_f32_16x16x64_fp8"), "{b16}");
    // compress: the pooling + norm + MXFP8 quantizer; the reduce: wave-wide 16-byte loads, no atomics
    let c = asm("fused_compress_kv_g1250_r4_d512_fp8");
    assert!(c.contains("v_cvt_scalef32_pk8_fp8_f32") && c.contains("buffer_load_b128"), "{c}");
    let r = asm("mla_reduce_g1250_d512_s8");
    assert!(r.matches("global_load_b128").count() >= 8 && !r.contains("atomic") && r.contains("v_exp_f32"), "{r}");
    // the partials are read once: non-temporal loads (the default; `_cached` is the ordinary-load experiment form)
    assert!(r.matches("th:TH_LOAD_NT").count() >= 8, "{r}");
    assert!(!asm("mla_reduce_g1250_d512_s8_cached").contains("th:TH_LOAD_NT"));
}

/// The experiment forms of the reduce (`_a<N>` look-ahead, `_cached`) and of the dense fast decode (`_r<N>` ring depth, `_xb`) compile through the verifiers; their malformed spellings are no kernels.
#[test]
fn the_mla_experiment_suffixes_compile_and_malformed_ones_are_rejected() {
    let ok: Vec<String> = [
        "mla_reduce_g1250_d512_s32_a16",
        "mla_reduce_g1250_d512_s32_a4_cached",
        "mla_reduce_g1250_d512_s16_cached",
        "mla_decode_g1250_qh64_ih_r5_kvsplit",
        "mla_decode_g1250_qh64_ih_xb_kvsplit",
        "mla_decode_g1250_qh128_ih_r5_xb_kvsplit",
        "mla_decode_g1250_qh32_ih_r3",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    let bad = par(&ok, |n| compile(n).map(|_| ()));
    assert!(bad.is_empty(), "{}", bad.join("\n"));
    for n in ["mla_reduce_g1250_d512_s32_a0", "mla_reduce_g1250_d512_s32_a33", "mla_reduce_g1250_d512_a8", "mla_reduce_g1250_d512_s6_cached", "mla_decode_g1250_qh64_ih_r9", "mla_decode_g1250_qh64_ih_r1", "mla_decode_sparse_g1250_qh64_ih_xb"] {
        assert!(amdgpu_kernels::kernel_by_name(n).is_none(), "{n} must not be a kernel");
    }
}

/// Names outside the families' sets are not kernels (no panic, `None`).
#[test]
fn mla_names_outside_the_set_are_rejected() {
    for n in [
        "mla_decode_g1250_qh24",
        "mla_decode_g1250_qh256",
        "mla_decode_sparse_g1250_qh8",
        "mla_decode_sparse_g1250_qh128",
        "mla_decode_g1250_qh16_2src",
        "mla_prefill_g1250_fp16_hd192_v128",
        "mla_prefill_g1250_bf16_hd128_v128",
        "mla_prefill_g1250_bf16_hd192_v128_sparse_causal",
        "fused_compress_kv_g1250_r3_d512_bf16",
        "fused_compress_kv_g1250_r2_d256_bf16",
        "fused_compress_kv_g1250_r2_d512_fp4",
        "mla_reduce_g1250_d512_s1",
        "mla_reduce_g1250_d512_s3",
        "mla_reduce_g1250_d512_s64",
    ] {
        assert!(amdgpu_kernels::kernel_by_name(n).is_none(), "{n} must not be a kernel");
    }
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

/// Representative kernels of every family pass the Lean 4 export and machine check as one bundle: `ProtoSafe` (the TDM / async LDS rings and the exchange tiles), `AsmPathSafe` (the emitted assembly, the
/// `msblive` VGPR windows joined at the CFG merges) and the assumption ledger.
#[test]
fn representative_kernels_pass_lean() {
    use amdgpu_codegen::lean_export::{check_lean_with_env, combine_lean_bundles, export_kernel_lean};
    let Some(env) = lean_env() else { return };
    let names = [
        "mla_decode_g1250_qh16",
        "mla_decode_g1250_qh32",
        "mla_decode_g1250_qh64_kvsplit",
        "mla_decode_sparse_g1250_qh16",
        "mla_decode_sparse_g1250_qh32_2src",
        // the fast generation: independent head waves (dense single / split / two-page / 8 waves, sparse 2-source) and the wide prefill (8 waves, 1 and 2 Q tiles per wave)
        "mla_decode_g1250_qh16_ih",
        "mla_decode_g1250_qh64_ih_kvsplit",
        "mla_decode_g1250_qh128_ih",
        "mla_decode_g1250_qh32_ih_p2",
        "mla_decode_sparse_g1250_qh64_ih_2src",
        "mla_prefill_g1250_bf16_m32x8_causal",
        "mla_prefill_g1250_a8w8_bm128_sparse",
        "mla_prefill_g1250_a8w8_hd192_v128_causal",
        "mla_prefill_g1250_bf16_hd192_v128_sparse",
        "fused_compress_kv_g1250_r2_d512_bf16",
        "mla_reduce_g1250_d512_s4",
        "mla_reduce_g1250_d512",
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
        check_lean_with_env(env, &combine_lean_bundles(&refs), &format!("g1250_mla_bundle_{i}"))
    });
    assert!(bad.is_empty(), "the representative MLA kernels must pass Lean 4 verification:\n{}", bad.join("\n"));
}

// ---- the graph layer ----

/// Every MLA name of the gfx1250 launch plans of the canonical graphs resolves and compiles.
#[test]
fn the_gfx1250_launch_plans_name_buildable_kernels() {
    let names: Vec<String> = amdgpu_graph::fusion::canonical::g1250_op_names().into_iter().filter(|n| ["mla_", "fused_compress_kv_"].iter().any(|p| n.starts_with(p))).collect();
    assert!(names.len() >= 20, "too few planned MLA kernels: {names:?}");
    let bad = par(&names, |n| verify(n).and_then(|_| compile(n).map(|_| ())));
    assert!(bad.is_empty(), "planned kernels that do not build:\n{}", bad.join("\n"));
}

/// Every kernel the `g1250_mla_*` dispatch rules choose over a grid of shapes resolves and compiles.
#[test]
fn the_g1250_mla_dispatch_rules_name_buildable_kernels() {
    let mut names = BTreeSet::new();
    for &b in &[1u64, 2, 8, 64, 256] {
        for &qh in &[8u64, 16, 32, 64, 128] {
            for &ctx in &[64u64, 448, 1024, 4096, 16384, 65536] {
                for sparse in [false, true] {
                    for two_src in [false, true] {
                        if let Some(p) = g1250_mla_decode_plan_ex(b, qh, ctx, sparse, two_src, 256) {
                            names.insert(p.kernel);
                            names.extend(p.reduce);
                        }
                    }
                }
            }
        }
    }
    // the opt-in fast plans (`g1250_mla_fast_plan_ex`, `g1250_mla_fast_prefill_kernel`)
    for &b in &[1u64, 2, 8, 64, 256] {
        for &qh in &[16u64, 32, 64, 128] {
            for &ctx in &[64u64, 448, 1024, 4096, 16384, 65536] {
                for sparse in [false, true] {
                    for two_src in [false, true] {
                        for p2 in [false, true] {
                            if let Some(p) = g1250_mla_fast_plan_ex(b, qh, ctx, sparse, two_src, 256, p2) {
                                names.insert(p.kernel);
                                names.extend(p.reduce);
                            }
                        }
                    }
                }
            }
        }
    }
    for dt in ["fp8", "bf16"] {
        for causal in [false, true] {
            for sparse in [false, true] {
                for s in [4096u64, 384] {
                    names.extend(g1250_mla_fast_prefill_kernel(dt, causal, sparse, s, 192, 128));
                }
            }
        }
    }
    for dt in ["fp8", "bf16"] {
        for causal in [false, true] {
            for sparse in [false, true] {
                names.extend(g1250_mla_prefill_kernel(dt, causal, sparse, 4096, 192, 128));
            }
        }
    }
    for r in [2u64, 4] {
        for dt in ["bf16", "fp8"] {
            names.extend(g1250_compress_kv_kernel(r, dt, 512));
        }
    }
    let names: Vec<String> = names.into_iter().collect();
    assert!(names.len() > 25, "{} dispatched MLA kernels", names.len());
    let bad = par(&names, |n| verify(n).and_then(|_| compile(n).map(|_| ())));
    assert!(bad.is_empty(), "{} of {} dispatched kernels do not build:\n{}", bad.len(), names.len(), bad.join("\n"));
}

/// The gfx1250 kernel list of the registry resolves.
#[test]
fn the_registry_lists_the_mla_kernels() {
    let listed: BTreeSet<&str> = amdgpu_kernels::registry::gfx1250_kernel_names().iter().copied().collect();
    for n in canonical() {
        assert!(listed.contains(n.as_str()), "{n} missing from gfx1250_kernel_names");
    }
}

// ---- Wave-2 compiler opt-ins ----

fn count(asm: &str, pat: &str) -> usize {
    asm.lines().filter(|l| l.trim().starts_with(pat)).count()
}

/// A loop of fp8 WMMAs over `nacc` accumulators (more than 256 VGPRs), operands in low registers: the loop body ends in a high VGPR window.
fn msb_loop(name: &str, nacc: usize) -> Function {
    let k = WmmaKind::Fp8_16x16x64;
    let mut b = FnBuilder::new(name, 128);
    b.arg("out", DType::Ptr, 0, 8);
    b.arg("iters", DType::I32, 8, 4);
    b.sym_range("ITERS", 1, 1 << 20);
    b.ka_is(8, Ext::sym("ITERS"));
    b.arg_tensor("out", Ext::grid_x() * Ext::c(512));
    let po = b.let_(Op::KernargPtr { offset: 0 });
    let iters = b.let_(Op::KernargI32 { offset: 8 });
    let tid = b.let_(Op::WorkitemId);
    let wg = b.let_(Op::WorkgroupIdX);
    let fa: Vec<_> = (0..2).map(|i| b.frag_cat(&vec![Opnd::I32(0x3838_3838 + i); 8])).collect();
    let fb: Vec<_> = (0..2).map(|i| b.frag_cat(&vec![Opnd::I32(0x3030_3030 + i); 8])).collect();
    let z = b.c_i32(0);
    let mut inits: Vec<(DType, Opnd)> = vec![(DType::I32, Opnd::Val(z))];
    for _ in 0..nacc {
        let za = b.frag_cat(&vec![Opnd::I32(0); 8]);
        inits.push((k.acc_ty(), Opnd::Val(za)));
    }
    let v = b.begin_loop(&inits);
    let it = v[0];
    let acc: Vec<_> = v[1..].to_vec();
    b.assume_trusted(it, Ext::c(0), Ext::sym("ITERS") - Ext::c(1), "loop counter: the loop exits at it >= iters");
    for j in 0..nacc {
        let d = b.wmma(k, fa[j % 2], fb[j % 2], Some(Opnd::Var(acc[j])));
        b.set_var(acc[j], Opnd::Val(d));
    }
    let tn = b.bind_i32(varx(it) + 1);
    b.set_var(it, Opnd::Val(tn));
    let fin = b.cmp(CmpPred::Ge, CmpTy::I32, tn, iters);
    b.break_if(fin);
    b.end_loop();
    let mut x = Opnd::I32(0);
    for a in &acc {
        let s = b.frag_slice(Opnd::Var(*a), 0, 1);
        let y = b.let_(Op::XorI32(x, Opnd::Val(s)));
        x = Opnd::Val(y);
    }
    let o = b.bind_i32(ev(wg) * 512 + ev(tid) * 4);
    let q = b.let_(Op::PtrAdd { base: Opnd::Val(po), byte_off: Opnd::Val(o) });
    b.store_global(q, 0, x, MemTy::B32, false);
    b.finish()
}

/// `msblive`: the VGPR window state is carried across the CFG edges instead of being reset at every block end: strictly fewer `s_set_vgpr_msb` on a multi-block loop kernel past 256 VGPRs,
/// still accepted by every verifier of the pipeline (`gpu_verify_1250::enforce_asm` runs inside `compile_target`) and by Lean's `AsmLifetime`.
#[test]
fn msblive_carries_the_vgpr_windows_across_blocks() {
    let f = msb_loop("w2_msb_loop", 36);
    let base = compile_f(&f).unwrap_or_else(|e| panic!("{e}"));
    assert!(base.vgpr > 256, "the kernel must need the VGPR windows: {} VGPRs", base.vgpr);
    let mut g = f.clone();
    g.lower_opts.push("msblive".into());
    let live = compile_f(&g).unwrap_or_else(|e| panic!("{e}"));
    let (nb, nl) = (count(&base.asm, "s_set_vgpr_msb"), count(&live.asm, "s_set_vgpr_msb"));
    assert!(nl < nb, "msblive: {nl} window switches against the default {nb}");
    // the loop-carried state: the loop body no longer resets the windows before its back edge
    let body = |asm: &str| asm.split("BB1:").nth(1).unwrap().split("BB2:").next().unwrap().to_string();
    assert!(count(&body(&live.asm), "s_set_vgpr_msb") < count(&body(&base.asm), "s_set_vgpr_msb"), "the loop body switches fewer windows per iteration");
    // a kernel without the token is bit-identical to the default
    assert_eq!(compile_f(&f).unwrap().asm, base.asm);
    // the shipped multi-tile decode kernels carry the token and keep passing
    for n in ["mla_decode_g1250_qh32", "mla_prefill_g1250_a8w8_hd192_v128"] {
        let k = amdgpu_kernels::kernel_by_name(n).unwrap();
        assert!(k.lower_opts.iter().any(|o| o == "msblive"), "{n}");
        compile_f(&k).unwrap_or_else(|e| panic!("{e}"));
    }
    // Lean: AsmLifetime / AsmPathSafe with the windows joined at the merges
    if let Some(env) = lean_env() {
        use amdgpu_codegen::lean_export::{check_lean_with_env, combine_lean_bundles, export_kernel_lean};
        let bundle = export_kernel_lean(&g, "gfx1250").unwrap_or_else(|e| panic!("export_kernel_lean(msblive) failed: {e}"));
        check_lean_with_env(env, &combine_lean_bundles(&[&bundle]), "g1250_msblive").expect("an msblive kernel must pass Lean 4 verification");
    }
}

/// A Mode-2 loop: two runs of WMMAs, then the address of this iteration's side load (VALU) and the load, folded into a running xor.
fn hoist_loop(name: &str) -> Function {
    let k = WmmaKind::Fp8_16x16x64;
    let mut b = FnBuilder::new(name, 128);
    b.arg("src", DType::Ptr, 0, 8);
    b.arg("out", DType::Ptr, 8, 8);
    b.arg("iters", DType::I32, 16, 4);
    b.sym_range("ITERS", 1, 1024);
    b.ka_is(16, Ext::sym("ITERS"));
    b.arg_tensor("src", (Ext::sym("ITERS") + Ext::c(2)) * Ext::c(4096));
    b.arg_tensor("out", Ext::grid_x() * Ext::c(512));
    let ps = b.let_(Op::KernargPtr { offset: 0 });
    let po = b.let_(Op::KernargPtr { offset: 8 });
    let iters = b.let_(Op::KernargI32 { offset: 16 });
    let tid = b.let_(Op::WorkitemId);
    let wg = b.let_(Op::WorkgroupIdX);
    let fa = b.frag_cat(&vec![Opnd::I32(0x3838_3838); 8]);
    let fb = b.frag_cat(&vec![Opnd::I32(0x3030_3030); 8]);
    let z = b.c_i32(0);
    let mut inits: Vec<(DType, Opnd)> = vec![(DType::I32, Opnd::Val(z)), (DType::I32, Opnd::Val(z))];
    for _ in 0..8 {
        let za = b.frag_cat(&vec![Opnd::I32(0); 8]);
        inits.push((k.acc_ty(), Opnd::Val(za)));
    }
    let v = b.begin_loop(&inits);
    let (it, xs) = (v[0], v[1]);
    let acc: Vec<_> = v[2..].to_vec();
    b.assume_trusted(it, Ext::c(0), Ext::sym("ITERS") - Ext::c(1), "loop counter: the loop exits at it >= iters");
    for _r in 0..2 {
        for j in 0..8 {
            let d = b.wmma(k, fa, fb, Some(Opnd::Var(acc[j])));
            b.set_var(acc[j], Opnd::Val(d));
        }
    }
    let off = b.bind_i32((varx(it) + 1) * 4096 + ev(tid) * 32);
    let p = b.let_(Op::PtrAdd { base: Opnd::Val(ps), byte_off: Opnd::Val(off) });
    let l = b.load_global(p, 0, MemTy::B128);
    let w0 = b.frag_slice(Opnd::Val(l), 0, 1);
    let nx = b.let_(Op::XorI32(Opnd::Var(xs), Opnd::Val(w0)));
    b.set_var(xs, Opnd::Val(nx));
    let tn = b.bind_i32(varx(it) + 1);
    b.set_var(it, Opnd::Val(tn));
    let fin = b.cmp(CmpPred::Ge, CmpTy::I32, tn, iters);
    b.break_if(fin);
    b.end_loop();
    let mut x = Opnd::Var(xs);
    for a in &acc {
        let s = b.frag_slice(Opnd::Var(*a), 0, 1);
        let y = b.let_(Op::XorI32(x, Opnd::Val(s)));
        x = Opnd::Val(y);
    }
    let o = b.bind_i32(ev(wg) * 512 + ev(tid) * 4);
    let q = b.let_(Op::PtrAdd { base: Opnd::Val(po), byte_off: Opnd::Val(o) });
    b.store_global(q, 0, x, MemTy::B32, false);
    b.finish()
}

/// The `s_wait_alu va_vdst(0)` waits that follow a WMMA in their block with no wait in between: the full matrix-pipe drains right in front of a consumer.
fn wmma_drains(asm: &str) -> usize {
    let (mut n, mut seen) = (0, false);
    for l in asm.lines().map(|l| l.trim()) {
        if l.ends_with(':') && l.starts_with("BB") {
            seen = false;
        } else if l.starts_with("v_wmma") {
            seen = true;
        } else if let Some(v) = l.strip_prefix("s_wait_alu ") {
            let imm = u32::from_str_radix(v.trim().trim_start_matches("0x"), 16).unwrap();
            if (imm >> 12) & 0xf == 0 && seen {
                n += 1;
            }
            seen = false;
        }
    }
    n
}

/// `addrhoist` (with `mode2`): the address arithmetic of the load behind a WMMA run moves ahead of the run, one early `s_wait_alu va_vdst(0)` replaces the drain of the matrix pipe in front of the load.
#[test]
fn addrhoist_removes_the_matrix_pipe_drain_in_front_of_address_fed_loads() {
    let mut f = hoist_loop("w2_hoist_loop");
    f.lower_opts.push("mode2".into());
    let base = compile_f(&f).unwrap_or_else(|e| panic!("{e}"));
    let mut g = f.clone();
    g.lower_opts.push("addrhoist".into());
    let live = compile_f(&g).unwrap_or_else(|e| panic!("{e}"));
    assert!(wmma_drains(&base.asm) >= 1, "the default schedule drains the matrix pipe in front of the load");
    assert_eq!(wmma_drains(&live.asm), 0, "no drain behind the WMMAs after the hoist");
    assert_ne!(base.asm, live.asm);
    // without the token the output is the default's
    let mut h = f.clone();
    h.lower_opts.push("mode2".into());
    assert_eq!(compile_f(&h).unwrap().asm, base.asm);
    // the same kernel without mode 2 ignores the token
    let mut n = hoist_loop("w2_hoist_loop");
    let plain = compile_f(&n).unwrap().asm;
    n.lower_opts.push("addrhoist".into());
    assert_eq!(compile_f(&n).unwrap().asm, plain);
}

/// A loop of async global -> LDS bursts with per-copy address arithmetic and a checksum chain between them.
fn async_loop(name: &str) -> Function {
    let mut b = FnBuilder::new(name, 128);
    b.arg("src", DType::Ptr, 0, 8);
    b.arg("out", DType::Ptr, 8, 8);
    b.arg("iters", DType::I32, 16, 4);
    b.sym_range("ITERS", 1, 1024);
    b.ka_is(16, Ext::sym("ITERS"));
    b.arg_tensor("src", (Ext::sym("ITERS") + Ext::c(1)) * Ext::c(8192));
    b.arg_tensor("out", Ext::grid_x() * Ext::c(512));
    b.lds(8192);
    let ps = b.let_(Op::KernargPtr { offset: 0 });
    let po = b.let_(Op::KernargPtr { offset: 8 });
    let iters = b.let_(Op::KernargI32 { offset: 16 });
    let tid = b.let_(Op::WorkitemId);
    let wg = b.let_(Op::WorkgroupIdX);
    let z = b.c_i32(0);
    let v = b.begin_loop(&[(DType::I32, Opnd::Val(z)), (DType::I32, Opnd::Val(z))]);
    let (it, xs) = (v[0], v[1]);
    b.assume_trusted(it, Ext::c(0), Ext::sym("ITERS") - Ext::c(1), "loop counter: the loop exits at it >= iters");
    let mut sum = Opnd::Var(xs);
    for k in 0..4 {
        let off = b.bind_i32(varx(it) * 8192 + ev(tid) * 16 + (2048 * k));
        let p = b.let_(Op::PtrAdd { base: Opnd::Val(ps), byte_off: Opnd::Val(off) });
        let la = b.bind_i32(ev(tid) * 16 + (2048 * k));
        b.load_async_lds_b128(Opnd::Val(la), Opnd::Val(p), 0);
        let t = b.let_(Op::XorI32(sum, Opnd::Val(off)));
        sum = Opnd::Val(t);
    }
    b.wait_counter(WaitCtr::Async, 0);
    b.barrier();
    b.set_var(xs, sum);
    let tn = b.bind_i32(varx(it) + 1);
    b.set_var(it, Opnd::Val(tn));
    let fin = b.cmp(CmpPred::Ge, CmpTy::I32, tn, iters);
    b.break_if(fin);
    b.end_loop();
    let o = b.bind_i32(ev(wg) * 512 + ev(tid) * 4);
    let q = b.let_(Op::PtrAdd { base: Opnd::Val(po), byte_off: Opnd::Val(o) });
    b.store_global(q, 0, Opnd::Var(xs), MemTy::B32, false);
    b.finish()
}

/// Non-async instructions of the loop body (`BB1`) ahead of the first async copy.
fn before_first_async(asm: &str) -> usize {
    let body = asm.split("BB1:").nth(1).unwrap().split("BB2:").next().unwrap();
    body.lines().map(|l| l.trim()).take_while(|l| !l.starts_with("global_load_async_to_lds")).filter(|l| l.starts_with("v_") || l.starts_with("s_")).count()
}

/// `unpin_async`: the async copies are scheduled like any memory operation (ordered against every other memory / fence operation and against each other, in-order ASYNCcnt), so the address
/// arithmetic of the later copies moves ahead of the first one; the asynccnt wait keeps its place and every verifier of the pipeline still accepts the result.
#[test]
fn unpin_async_lets_the_scheduler_interleave_address_math_across_async_copies() {
    let mut f = async_loop("w2_async_loop");
    f.sched_opts = Some("reorder,xbar".into());
    let pinned = compile_f(&f).unwrap_or_else(|e| panic!("{e}"));
    let mut g = f.clone();
    g.lower_opts.push("unpin_async".into());
    let free = compile_f(&g).unwrap_or_else(|e| panic!("{e}"));
    assert!(before_first_async(&free.asm) > before_first_async(&pinned.asm), "address math ahead of the copies: {} (unpinned) vs {} (pinned)", before_first_async(&free.asm), before_first_async(&pinned.asm));
    // the four copies keep their order and the wait stays behind all of them
    let body = free.asm.split("BB1:").nth(1).unwrap().split("BB2:").next().unwrap().to_string();
    let wait = body.find("s_wait_asynccnt").expect("the asynccnt wait");
    assert_eq!(body.matches("global_load_async_to_lds_b128").count(), 4);
    assert!(body.rfind("global_load_async_to_lds_b128").unwrap() < wait, "the wait follows the copies");
    // without the token the schedule is the pinned one (and the golden kernels never carry the token)
    assert_eq!(compile_f(&f).unwrap().asm, pinned.asm);
    // the sparse decode kernels carry it and verify
    let k = amdgpu_kernels::kernel_by_name("mla_decode_sparse_g1250_qh16").unwrap();
    assert!(k.lower_opts.iter().any(|o| o == "unpin_async"));
}

// ---- MLA v4.1 (`mla_v41_g1250_qh64_{a8w4,a8w8}[_c]`) and TDM-gather sparse decode (`_ih_tdm`) ----

#[test]
fn the_v41_and_tdm_sparse_kernels_compile_verify_and_assemble_for_gfx1250() {
    let mut names = v41_canonical();
    names.extend(tdm_sparse_canonical());
    names.extend(["mla_v41_g1250_qh64_a8w4_r3", "mla_v41_g1250_qh64_a8w4_nolazy", "mla_v41_g1250_qh64_a8w4_p8"].map(String::from));
    let bad = par(&names, |n| {
        verify(n)?;
        let c = compile(n)?;
        let f = amdgpu_kernels::kernel_by_name(n).unwrap();
        assert!(f.lds_bytes <= 320 * 1024, "{n}: {} bytes of LDS", f.lds_bytes);
        let asm = &c.asm;
        assert!(!asm.contains("ds_permute") && !asm.contains("ds_bpermute") && !asm.contains("scratch_"), "{n}: LDS permute or scratch spill");
        assert!(asm.contains("v_permlane_xor_b32") && asm.contains("tensor_load_to_lds"), "{n}: missing permlane softmax or TDM gather");
        let waves = f.workgroup_size / 32;
        let vgprs = next_free_vgpr(asm);
        assert!(vgprs <= 1024 && (waves < 8 || vgprs <= 512), "{n}: {vgprs} VGPRs at {waves} waves");
        let co = amdgpu_codegen::amdgpu_target::gfx1250_co::assemble(asm).map_err(|e| format!("{n}: .co: {e}"))?;
        if !n.ends_with("_p8") {
            let shoff = u64::from_le_bytes(co[40..48].try_into().unwrap()) as usize;
            let text_sh = &co[shoff + 6 * 64..shoff + 7 * 64];
            assert_eq!(u64::from_le_bytes(text_sh[16..24].try_into().unwrap()), 0x4000, "{n}: .text VA not 16 KiB aligned");
            assert_eq!(u64::from_le_bytes(text_sh[48..56].try_into().unwrap()), 0x4000, "{n}: .text align != 0x4000");
        }
        Ok(())
    });
    assert!(bad.is_empty(), "v41 / tdm_sparse failures:\n{}", bad.join("\n"));

    // Signature checks on `mla_v41_g1250_qh64_a8w4[_c]`
    let a4 = compile("mla_v41_g1250_qh64_a8w4").unwrap().asm;
    assert!(
        a4.contains("v_wmma_scale16_f32_16x16x128_f8f6f4")
            && a4.contains("matrix_a_scale_fmt:MATRIX_SCALE_FMT_E4M3")
            && a4.contains("v_wmma_scale_f32_16x16x128_f8f6f4")
            && a4.contains("v_wmma_f32_16x16x32_bf16")
            && a4.contains("v_cvt_scale_pk8_bf16_fp4")
            && a4.contains("v_cvt_scale_pk8_bf16_fp8")
            && a4.contains("v_pk_mul_bf16")
            && a4.contains("ds_load_tr16_b128")
            && !a4.contains("s_barrier_signal -3")
    );
    let a4c = compile("mla_v41_g1250_qh64_a8w4_c").unwrap().asm;
    assert!(a4c.contains("s_barrier_signal -3") && a4c.contains(".amdc_dynamic_cluster: 1") && a4c.contains(".cluster_workgroups: 16"));

    // Dispatch & compose rules for `mla_v41`
    use amdgpu_graph::compose::g1250_mla_v41;
    use amdgpu_graph::dispatch::{g1250_mla_v41_plan, g1250_mla_v41_splits};
    assert_eq!(g1250_mla_v41_splits(1, 512, 256), 16);
    assert_eq!(g1250_mla_v41_splits(16, 16 * 512, 256), 16);
    assert_eq!(g1250_mla_v41_splits(64, 64 * 512, 256), 4);
    assert_eq!(g1250_mla_v41_splits(96, 96 * 512, 256), 1);
    assert_eq!(g1250_mla_v41_splits(16, 16 * 1024, 256), 16);
    assert_eq!(g1250_mla_v41_splits(64, 64 * 1024, 256), 4);
    let p1 = g1250_mla_v41_plan(96, 64, 512, true, 96 * 512, None, 256).unwrap();
    assert_eq!((p1.kernel.as_str(), p1.splits, p1.grid, p1.cluster), ("mla_v41_g1250_qh64_a8w4", 1, (1, 96, 1), (0, 0, 0)));
    let p8 = g1250_mla_v41_plan(16, 64, 512, true, 16 * 1024, None, 256).unwrap();
    assert_eq!((p8.kernel.as_str(), p8.splits, p8.grid, p8.cluster), ("mla_v41_g1250_qh64_a8w4_c", 16, (16, 16, 1), (16, 1, 1)));
    assert_eq!(g1250_mla_v41(16, false, 16 * 1024, None, 256).unwrap().kernels, vec!["mla_v41_g1250_qh64_a8w8_c".to_string()]);
    assert!(g1250_mla_v41_plan(1001, 64, 512, true, 1001 * 512, Some(2), 256).is_none());
    assert!(g1250_mla_v41_plan(16385, 64, 512, true, 16385 * 512, Some(1), 256).is_none());

    for bad_name in ["mla_v41_g1250_qh32_a8w4", "mla_v41_g1250_qh64_a4w4", "mla_v41_g1250_qh64_a8w4_r5", "mla_v41_g1250_qh64_a8w8_r5", "mla_decode_sparse_g1250_qh8_ih_tdm"] {
        assert!(amdgpu_kernels::kernel_by_name(bad_name).is_none(), "{bad_name} must be rejected");
    }
    assert!(
        a4.contains("v_max3_num_f32") && a4.contains("v_pk_mul_f32") && a4.contains("v_pk_add_f32") && !a4.contains("v_pk_fma_f32") && a4.contains(".amdhsa_group_segment_fixed_size 231936") && !a4.contains("lds-spill"),
        "mla_v41_g1250_qh64_a8w4 must use straight-line rounded v_pk_mul_f32 + v_pk_add_f32 + v_max3_num_f32 with zero LDS spills (231936 B)"
    );
}

#[test]
fn v41_representative_kernels_pass_lean() {
    use amdgpu_codegen::lean_export::{check_lean_with_env, export_kernel_lean};
    let Some(env) = lean_env() else { return };
    let mut shards: Vec<(String, String)> = Vec::new();
    for n in ["mla_v41_g1250_qh64_a8w4", "mla_v41_g1250_qh64_a8w4_c", "mla_decode_sparse_g1250_qh64_ih_tdm_2src", "mla_decode_sparse_g1250_qh64_ih_tdm_kvsplit"] {
        let f = amdgpu_kernels::kernel_by_name(n).unwrap_or_else(|| panic!("missing kernel {n}"));
        let b = export_kernel_lean(&f, "gfx1250").unwrap_or_else(|e| panic!("export_kernel_lean({n}) failed: {e}"));
        if b.verify_shards.is_empty() {
            shards.push((n.to_string(), b.lean_source));
        } else {
            for (i, sh) in b.verify_shards.into_iter().enumerate() {
                shards.push((format!("{n}_shard{i}"), sh));
            }
        }
    }
    let bad = par(&shards.iter().map(|(k, _)| k.clone()).collect::<Vec<_>>(), |tag| {
        let src = &shards.iter().find(|(k, _)| k == tag).unwrap().1;
        check_lean_with_env(env, src, tag)
    });
    assert!(bad.is_empty(), "Lean 4 verification failed on v41/tdm_sparse:\n{}", bad.join("\n"));
}
