//! gfx1250 (MI450, CDNA5): the per-instruction tables and the pipeline of the gfx1250 target, built in stages (docs/gfx1250-plan.md):
//! G0 the target plumbing (`--target gfx1250`), G1 the wave32 MIR ops, encoding and both emitters, G2 waits / hazards, G3 TDM / async LDS /
//! split barriers, G5 the hang-safety verifier.

use amdgpu_dsl::Function;

pub mod check;
pub mod cse;
pub mod dse;
pub mod vopd;
pub mod msbgroup;
pub mod addrhoist;

/// The relaxed scheduling mode 2 for the compiler's own code: the kernel's `mode2` token or `AMDC_MODE2` (`AMDC_NO_MODE2` off).
pub fn mode2_enabled(m: &crate::mir::MFunction) -> bool {
    (!m.exact || crate::exact::release::released(crate::exact::release::WAITS)) && std::env::var("AMDC_NO_MODE2").is_err() && (m.mode2 || (!m.exact && std::env::var("AMDC_MODE2").is_ok()))
}
pub mod emit;
pub mod hazards;
pub mod matorder;
pub mod msb;
pub mod reuse;
pub mod pramp;
pub mod waits;

thread_local! {
    static XNACK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static PRELOAD: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    static LAST_PRELOAD: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// The `PRELOAD` dword count at which the most recent gfx1250 `compile_with_options` succeeded (`amdc ladder-hints`).
pub fn last_preload() -> u32 {
    LAST_PRELOAD.with(|c| c.get())
}

/// The kernarg dwords the hardware preloads into s[2 ..] for the kernel being compiled (`.amdhsa_user_sgpr_kernarg_preload_length`; LLVM
/// does the same for `inreg` kernel arguments on gfx1250, no compatibility prologue): the kernel's kernarg reads at those offsets become
/// SGPR copies instead of scalar loads. Up to 16 dwords (the user SGPRs are s[0:1] + the preload).
pub fn preload_n() -> u32 {
    PRELOAD.with(|c| c.get())
}

/// Whether the kernel runs with XNACK (translation-fault replay) enabled: `kd` fact `xnack` (default off, as our code objects declare it).
/// The address-translation counter (XCNT) only matters then: a replayed memory operation re-reads its operand registers, so they may not
/// be overwritten before its translation is done. LLVM's SIInsertWaitcnts tracks XCNT and waits on it only when
/// `ST.hasWaitXcnt() && ST.isXNACKEnabled()` (the VMEM_GROUP / SMEM_GROUP events are generated only with XNACK).
pub fn xnack() -> bool {
    XNACK.with(|c| c.get())
}

/// Compiles `f` for gfx1250 (G1: the shared lowering / scheduling / allocation, then the gfx1250 emitter; wave32 kernels without
/// divergent control flow, v0..v255, no AGPRs; the waits are the gfx950 ones mapped conservatively onto the split counters).
pub fn compile(f: &Function) -> Result<crate::Compiled, String> {
    compile_with_options(f, "own", &crate::CompileOptions::default())
}

/// The pinned gfx1250 llc directory (backend.gfx1250.lock): `ROCM_LLVM_BIN_GFX1250`, else `/opt/rocm/llvm/bin`.
pub fn llvm_bin() -> std::path::PathBuf {
    std::env::var("ROCM_LLVM_BIN_GFX1250").map(std::path::PathBuf::from).unwrap_or_else(|_| "/opt/rocm/llvm/bin".into())
}

/// Compiles `f` for gfx1250 with the `own` tail (the gfx1250 emitter) or the `llvm-tail` (the allocated MIR through the pinned gfx1250 llc
/// from `gcn-create-vopd`: LLVM computes the waits, hazards and the kernel prologue; our auto waits are not exported).
pub fn compile_with(f: &Function, backend: &str) -> Result<crate::Compiled, String> {
    compile_with_options(f, backend, &crate::CompileOptions::default())
}

struct G1250TlsGuard {
    old_xn: bool,
    old_pre: u32,
}

impl Drop for G1250TlsGuard {
    fn drop(&mut self) {
        PRELOAD.with(|c| c.set(self.old_pre));
        XNACK.with(|c| c.set(self.old_xn));
    }
}

/// `compile_with` with explicit `CompileOptions` (`verify: false` skips the pure-IR bounds / protocol / bank-warning re-walks when an
/// offline certificate already verified the IR, while ALWAYS keeping the G5 hang-safety IR/MIR/ASM verifiers enabled).
pub fn compile_with_options(f: &Function, backend: &str, opts: &crate::CompileOptions) -> Result<crate::Compiled, String> {
    crate::env_flags::scope(|| {
        if f.workgroup_size > 1024 {
            return Err(format!("{}: workgroup size {} (gfx1250: at most 1024 work-items)", f.name, f.workgroup_size));
        }
        let xn = f.kd.iter().rev().find(|(k, _)| k == "xnack").map_or(false, |(_, v)| *v != 0);
        let old = XNACK.with(|c| c.replace(xn));
        // the kernarg preload: the author's (exact: kd `user_sgpr_kernarg_preload_length`, read through `KernargPreload`) or, for the own
        // tail, every kernarg dword up to `preload_max` (default 16, up to 30 when opted in via `kd`; unless `preload_hint` already records that `PRELOAD > 0` runs out of SGPRs)
        let pmax = f.kd.iter().rev().find(|(k, _)| k == "preload_max").map_or(16u32, |(_, v)| (*v).clamp(0, 30) as u32);
        let default_pre = if f.exact || backend != "own" || f.kd.iter().any(|(k, _)| k == "user_sgpr_kernarg_preload_length") { 0 } else { f.kernarg_size.div_ceil(4).min(pmax) };
        let pre = f.preload_hint.map_or(default_pre, |h| h.min(default_pre));
        let oldp = PRELOAD.with(|c| c.replace(pre));
        let _tls_guard = G1250TlsGuard { old_xn: old, old_pre: oldp };
        // (an exact kernel's released properties, the replica ladder: crate::exact::release)
        let mut r = crate::exact::release::with(f, || compile_inner(f, backend, opts));
        // the preloaded dwords are reserved SGPRs: a kernel that runs out of SGPRs compiles again without the preload (scalar loads instead)
        if pre > 0 && matches!(&r, Err(e) if e.contains("out of SGPRs")) {
            PRELOAD.with(|c| c.set(0));
            r = compile_inner(f, backend, opts);
        }
        if r.is_ok() {
            let used = PRELOAD.with(|c| c.get());
            LAST_PRELOAD.with(|c| c.set(used));
        }
        r
    })
}

fn compile_inner(f: &Function, backend: &str, opts: &crate::CompileOptions) -> Result<crate::Compiled, String> {
    let _cb = emit::scope_cluster_bar_counter();
    let (mut m, alloc) = crate::lower_and_allocate(f)?;
    // dead writes the allocation exposed (descriptor words rewritten before use; `dse.rs`)
    if backend == "own" && !f.exact {
        crate::timing::time("gfx1250-dse", || {
            dse::dse(&mut m, &alloc);
            dse::tdm_first(&mut m, &alloc);
        });
    }
    // G5: the hang-safety rules are compile errors (docs/gfx1250-hang-rules.md): the kernel IR here, the final instruction text below
    crate::timing::time("gfx1250-enforce-ir", || crate::gpu_verify_1250::enforce(f, &m, &alloc))?;
    if opts.verify {
        // Single `verify_ir` pass covers both the LDS tile protocol (`verify_ir_protocol`) and the global / tensor / LDS bounds
        // (`GV-GLB-*`, `GV-TDM-*`, `GV-LDS-*`), without compiling the kernel a second time (`gpu_verify::analyse` previously re-ran
        // `compile_mir_alloc` + `verify_ir_protocol` from scratch!).
        let warn_tile = std::env::var("AMDC_TILE_PROTO_WARN").is_ok();
        if f.exact {
            let proto = crate::timing::time("gfx1250-verify-proto", || crate::gpu_verify::verify_ir_protocol(f));
            let mut errs: Vec<String> = Vec::new();
            for e in proto.errors().iter() {
                let line = format!("[{}] {}", e.code, e.msg);
                if warn_tile && e.code.starts_with("GV-TILE-") {
                    eprintln!("warning: (AMDC_TILE_PROTO_WARN) {}: {}", f.name, line);
                } else {
                    errs.push(line);
                }
            }
            if !errs.is_empty() {
                return Err(format!("{}: tile protocol: {} violation(s)\n  {}", f.name, errs.len(), errs.join("\n  ")));
            }
        } else {
            let g = crate::timing::time("gfx1250-verify-ir", || {
                let mut rep = crate::gpu_verify::verify_ir(f);
                rep.merge(crate::gpu_verify::verify_mir(f, &m, &alloc));
                rep
            });
            let mut proto_errs: Vec<String> = Vec::new();
            let mut bound_errs: Vec<String> = Vec::new();
            for e in g.errors().iter() {
                let line = format!("[{}] {}", e.code, e.msg);
                if e.code.starts_with("GV-TILE-") || e.code.starts_with("GV-PROTO-") {
                    if e.code == "GV-TILE-ESCAPE" || e.code == "GV-TILE-PRIVATE-ESCAPE" || (e.code == "GV-TILE-UNTAGGED-OVERLAP" && !warn_tile) {
                        bound_errs.push(line);
                    } else if warn_tile && e.code.starts_with("GV-TILE-") {
                        eprintln!("warning: (AMDC_TILE_PROTO_WARN) {}: {}", f.name, line);
                    } else {
                        proto_errs.push(line);
                    }
                } else if e.code.starts_with("GV-GLB") || e.code.starts_with("GV-TDM") || e.code.starts_with("GV-LDS") || e.code == "GV-ASSUME-COMPUTED" {
                    bound_errs.push(line);
                }
            }
            if !proto_errs.is_empty() {
                return Err(format!("{}: tile protocol: {} violation(s)\n  {}", f.name, proto_errs.len(), proto_errs.join("\n  ")));
            }
            if !bound_errs.is_empty() {
                return Err(format!("{}: gfx1250 global / tensor bounds: {} violation(s)\n  {}", f.name, bound_errs.len(), bound_errs.join("\n  ")));
            }
        }
    }
    // VGPR-window grouping (opt-in `msbgroup` / AMDC_MSB_GROUP): fewer s_set_vgpr_msb switches; before the wait / hazard plans (they read this order)
    let mut m = m;
    if backend == "own" {
        let (nb, saved) = crate::timing::time("gfx1250-msbgroup", || msbgroup::group(&mut m, &alloc));
        if nb > 0 && std::env::var("AMDC_SCHED_VERBOSE").is_ok() {
            eprintln!("{}: msbgroup: {nb} block(s) reordered, {saved} window switch(es) saved", f.name);
        }
    }
    // Mode-2 address-VALU hoist (opt-in `mode2` + `addrhoist`): the address arithmetic ahead of the WMMAs it follows (`addrhoist.rs`)
    if backend == "own" && addrhoist::enabled(&m, &f.lower_opts) {
        let n = crate::timing::time("gfx1250-addrhoist", || addrhoist::hoist(&mut m, &alloc));
        if n > 0 && std::env::var("AMDC_SCHED_VERBOSE").is_ok() {
            eprintln!("{}: addrhoist: {n} instruction(s) hoisted", f.name);
        }
    }
    // the static LDS bank-conflict report (lds_banks.rs): a warning per access above WARN_WAYS ways (`AMDC_NO_BANK_WARN` silences it)
    if opts.verify && !f.exact && std::env::var("AMDC_NO_BANK_WARN").is_err() {
        let r = crate::timing::time("gfx1250-lds-banks", || crate::lds_banks::report(f, 32));
        let worst: Vec<&crate::lds_banks::Entry> = r.entries.iter().filter(|e| e.ways > crate::lds_banks::WARN_WAYS).collect();
        if !worst.is_empty() {
            let w = worst.iter().map(|e| e.ways).max().unwrap_or(0);
            eprintln!("warning: {}: {} LDS access(es) with more than {}-way bank conflicts (worst {w}-way, first at stmt {}); `amdc lds-banks {}` lists them", f.name, worst.len(), crate::lds_banks::WARN_WAYS, worst[0].stmt, f.name);
        }
    }
    // the compiler's waits, checked with the gfx1250 counters themselves (independent of the shared pass's model)
    if backend == "own" && (!m.exact || crate::exact::release::released(crate::exact::release::WAITS)) {
        let errs = crate::timing::time("gfx1250-verify-waits", || {
            let plan = waits::plan(&m, &alloc);
            check::verify_planned(&m, &alloc, &plan)
        });
        // (`AMDC_WAIT_CHECK_WARN`: report and continue, to inspect the code of a failing kernel; never for code that runs)
        if !errs.is_empty() && std::env::var("AMDC_WAIT_CHECK_WARN").is_ok() {
            eprintln!("{}: gfx1250 wait self-check (warning only): {} missing wait(s)\n  {}", f.name, errs.len(), errs.join("\n  "));
        } else if !errs.is_empty() {
            return Err(format!("{}: gfx1250 wait self-check: {} missing wait(s) in the compiler's own output\n  {}", f.name, errs.len(), errs.join("\n  ")));
        }
    }
    // VOPD dual issue (opt-in `AMDC_VOPD`): the pairs, before the hazard plan the emitter computes
    if backend == "own" {
        crate::timing::time("gfx1250-vopd", || vopd::select(&m, &alloc));
    } else {
        vopd::clear();
    }
    // (the `clause` lowering token is the kernel descriptor entry `clause` = 1: both switch the emitter's `s_clause` formation on)
    // (so is `msblive`: cross-block `s_set_vgpr_msb` liveness, `msb::live_resolve`)
    let kd_tok: Vec<(String, i64)> = f.kd.iter().cloned().chain(["clause", "msblive"].iter().filter(|t| f.lower_opts.iter().any(|o| o == **t) && !f.kd.iter().any(|(k, _)| k == **t)).map(|t| (t.to_string(), 1))).collect();
    let kd: &[(String, i64)] = &kd_tok;
    let asm = match backend {
        "own" => crate::timing::time("gfx1250-emit", || emit::emit_kd(&m, &alloc, kd))?,
        "llvm-tail" => {
            let own_only: Vec<String> = m
                .blocks
                .iter()
                .flat_map(|b| b.insts.iter())
                .filter(|i| matches!(i.op, crate::mir::MOp::TensorLoadToLds | crate::mir::MOp::TensorStoreFromLds | crate::mir::MOp::SWaitTensor | crate::mir::MOp::SWaitCtr | crate::mir::MOp::SBarrierSignal | crate::mir::MOp::SBarrierWait | crate::mir::MOp::SSetVgprMsb))
                .map(|i| format!("{:?}", i.op))
                .collect();
            if !f.kd.is_empty() {
                return Err(format!("{}: author kernel-descriptor directives (`kd`) are an own-tail (exact) feature", f.name));
            }
            if !own_only.is_empty() {
                return Err(format!("{}: the gfx1250 LLVM tail has no rows for {own_only:?} (use the own tail)", f.name));
            }
            let mut t = crate::backend::LlvmTail::new();
            t.tools = crate::backend::LlvmTools { bin: llvm_bin() };
            t.drop_auto_waits = true;
            let mir = t.export_mir(&m, &alloc)?;
            let asm = t.run_llc(&m.name, &mir, crate::backend::llvm20::START_PASS_PREFERENCE[0])?;
            crate::backend::declare_unnatural_args(&asm, &m)
        }
        b => return Err(format!("unknown backend `{b}` (own, llvm-tail)")),
    };
    // the relaxed scheduling mode is allowed only as the exact-mode statement the exact verifier models (check.rs); any other write of the
    // mode register stays a GV-1250-SCHED-MODE error
    let modeled = f.exact && f.stmts().iter().any(|s| matches!(s, amdgpu_dsl::Stmt::SetSchedMode { .. }));
    // an exact REPLAY trusted on the author's binary (`g5:exact_replay_trust`, listed by trusted_items): the asm-level rules in
    // REPLAY_TRUSTED_ASM are not enforced either (the relaxed scheduling mode's VALU -> memory waits are an open modelling question)
    let replay = f.exact && f.kd.iter().any(|(k, v)| k == "g5:exact_replay_trust" && *v != 0);
    let mut off: Vec<&str> = Vec::new();
    if modeled {
        off.push("GV-1250-SCHED-MODE");
    }
    if replay {
        off.extend(crate::gpu_verify_1250::REPLAY_TRUSTED_ASM);
        // (released waits are the compiler's: their relaxed-mode obligations are enforced again)
        if crate::exact::release::released(crate::exact::release::WAITS) {
            off.retain(|r| *r != "GV-1250-MODE2-WAIT");
        }
    }
    if off.is_empty() {
        crate::timing::time("gfx1250-enforce-asm", || crate::gpu_verify_1250::enforce_asm(&f.name, &asm))?;
    } else {
        crate::timing::time("gfx1250-enforce-asm", || crate::gpu_verify_1250::with_rules_disabled(&off, || crate::gpu_verify_1250::enforce_asm(&f.name, &asm)))?;
    }
    Ok(crate::Compiled { asm, vgpr: alloc.max_v, sgpr: alloc.max_s })
}

/// Test hook: the ABI-input check of `f` compiled with the own tail's preload, with the start sequence's scratch pair `pair` (None: the
/// emitter's choice). The mutation tests pass the pair of the 2026-11-18 hang.
pub fn start_sequence_check(f: &Function, pair: Option<u32>) -> Result<(), String> {
    crate::target::with_target(crate::target::by_name("gfx1250").ok_or("gfx1250")?, || {
        let pmax = f.kd.iter().rev().find(|(k, _)| k == "preload_max").map_or(16u32, |(_, v)| (*v).clamp(0, 30) as u32);
        let default_pre = if f.exact || f.kd.iter().any(|(k, _)| k == "user_sgpr_kernarg_preload_length") { 0 } else { f.kernarg_size.div_ceil(4).min(pmax) };
        let pre = f.preload_hint.map_or(default_pre, |h| h.min(default_pre));
        let old = XNACK.with(|c| c.get());
        let oldp = PRELOAD.with(|c| c.replace(pre));
        let _tls_guard = G1250TlsGuard { old_xn: old, old_pre: oldp };
        crate::lower_and_allocate(f).and_then(|(m, a)| emit::abi_inputs_intact(&m, &a, pair.unwrap_or((2 + pre).next_multiple_of(2).max(6)), pre))
    })
}
