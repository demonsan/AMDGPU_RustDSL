//! The JIT compile request, as a library (docs/compile-time.md): kernel (+ specialization) -> compile once -> the specialization certificate -> assembly, code object and `jit-info` JSON, with every message
//! returned as text (the CLI prints it, `amdc serve` sends it back). One implementation behind `amdc emit --co --info`, `amdc serve` and `amdc certify-batch`.
//!
//! Fast template path (`Req::template_dir`): a verified multi-parameter binary `.co` template (`crate::template`) already proved `verify_ir`,
//! register/wait/G5 legality, and byte-for-byte `.s`/`.co` equivalence at `template-build` time. Hitting a verified template therefore skips
//! `dsl-build` (`kernel_by_name` cached as an empty-body contract shell), `verify_ir`, `format!("{f:?}")`, and text re-assembly, patching `.co`
//! immediates directly in memory in ~20-100 us (< 1 ms per instance).

use crate::jit::{assemble_inproc, infer_target, info_json_arch, resources};
use crate::md5;
use amdgpu_codegen::backend::{self, TailBackend};
use amdgpu_codegen::gpu_verify::{verify_ir, verify_mir, Report};
use amdgpu_codegen::{compile_target_with_options, compile_with_mir, CompileOptions};
use amdgpu_dsl::specialize::SpecValue;
use amdgpu_dsl::Function;
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};

pub type Spec = (Vec<(String, u32, SpecValue)>, Vec<(u32, i64)>);

#[derive(Default, Clone, Debug)]
pub struct Req {
    pub kernel: String,
    /// Optional target (`""` = infer `"gfx1250"` for `_g1250` kernels, else `"gfx950"`).
    pub target: String,
    /// `name=value` bindings
    pub spec: Vec<(String, String)>,
    pub backend: String,
    pub out_s: Option<String>,
    pub co: Option<String>,
    pub info: Option<String>,
    pub from_ir: Option<String>,
    pub cert_cache: Option<String>,
    /// the shape-template directory (`amdc template-build`); a verified template replaces the compile
    pub template_dir: Option<String>,
    pub no_verify: bool,
}

#[derive(Debug)]
pub struct Resp {
    /// 0 ok; 1 error; 2 bad request; 3 the in-process assembler cannot encode the kernel (assembly and info are written: use the external assembler)
    pub code: u8,
    pub msg: String,
}

#[derive(Debug)]
pub struct MemOut {
    pub asm: Option<String>,
    pub co: Option<Vec<u8>>,
    pub info: Option<String>,
    pub msg: String,
}

struct CachedShell {
    shell: Function,
    /// Whether `amdgpu_codegen::resolve_backend("auto", &f)` selects `"own"` on `gfx950`.
    auto_own: bool,
}

fn shell_cache() -> &'static Mutex<HashMap<String, Arc<CachedShell>>> {
    static S: OnceLock<Mutex<HashMap<String, Arc<CachedShell>>>> = OnceLock::new();
    S.get_or_init(|| Mutex::new(HashMap::new()))
}

fn load_cached_shell(kernel: &str) -> Result<Arc<CachedShell>, String> {
    if let Some(s) = shell_cache().lock().unwrap().get(kernel).cloned() {
        return Ok(s);
    }
    let mut f = amdgpu_kernels::kernel_by_name(kernel).ok_or_else(|| format!("unknown kernel: {kernel}"))?;
    let auto_own = amdgpu_codegen::resolve_backend("auto", &f).0 == "own";
    f.set_body(Vec::new());
    let arc = Arc::new(CachedShell { shell: f, auto_own });
    shell_cache().lock().unwrap().insert(kernel.to_string(), arc.clone());
    Ok(arc)
}

/// Cached empty-body `Function` shell (args + contract + metadata only; 0 body statements) so template hits specialize `Contract` in < 5 us.
pub fn load_shell(kernel: &str, spec: &[(String, String)]) -> Result<(Function, Spec), String> {
    let entry = load_cached_shell(kernel)?;
    let base = &entry.shell;
    if spec.is_empty() {
        return Ok((base.clone(), (Vec::new(), Vec::new())));
    }
    let vals = amdgpu_dsl::specialize::check(base, spec)?;
    let derived = amdgpu_dsl::specialize::close(base, &vals)?.derived;
    let g = amdgpu_dsl::specialize::specialize(base, spec)?;
    Ok((g, (vals, derived)))
}

/// Pre-populates the in-process contract shell for `kernel` (optional warm-up so even the first template hit does zero `dsl-build`).
pub fn warm_shell(kernel: &str) -> bool {
    load_shell(kernel, &[]).is_ok()
}

/// The kernel of a request, specialized by its bindings.
pub fn load(kernel: &str, spec: &[(String, String)], from_ir: Option<&str>) -> Result<(Function, Spec), String> {
    let f = match from_ir {
        Some(path) => {
            let text = fs::read_to_string(path).map_err(|e| format!("cannot read {path}: {e}"))?;
            amdgpu_dsl::ir_text::parse(&text).map_err(|e| format!("{path}: {e}"))?
        }
        None => amdgpu_kernels::kernel_by_name(kernel).ok_or_else(|| format!("unknown kernel: {kernel}"))?,
    };
    if spec.is_empty() {
        return Ok((f, (Vec::new(), Vec::new())));
    }
    let vals = amdgpu_dsl::specialize::check(&f, spec)?;
    let derived = amdgpu_dsl::specialize::close(&f, &vals)?.derived;
    let g = amdgpu_dsl::specialize::specialize(&f, spec)?;
    Ok((g, (vals, derived)))
}

/// The content address of a kernel's IR: md5 of every field of the (specialized) `Function`.
pub fn cert_key(f: &Function) -> String {
    md5::hex(format!("{f:?}").as_bytes())
}

type Ledger5 = [usize; 5];

fn ledger_of(r: &Report) -> Ledger5 {
    let l = r.ledger();
    [l.assume_trusted, l.tile_trust, l.region_trust, l.asm_opaque, l.timing_trust]
}

fn cache_read(dir: &str, key: &str) -> Option<Ledger5> {
    let t = fs::read_to_string(Path::new(dir).join(format!("{key}.cert"))).ok()?;
    let mut it = t.split_whitespace();
    if it.next()? != "ok" {
        return None;
    }
    let mut l = [0usize; 5];
    for x in l.iter_mut() {
        *x = it.next()?.parse().ok()?;
    }
    Some(l)
}

fn cache_write(dir: &str, key: &str, l: Ledger5, kernel: &str) {
    let _ = fs::create_dir_all(dir);
    let tmp = Path::new(dir).join(format!(".{key}.{}.tmp", std::process::id()));
    if fs::write(&tmp, format!("ok {} {} {} {} {}\n{kernel}\n", l[0], l[1], l[2], l[3], l[4])).is_ok() {
        let _ = fs::rename(&tmp, Path::new(dir).join(format!("{key}.cert")));
    }
}

/// The IR-level certificate of `f` for the offline pre-population (`amdc certify-batch`): Ok(true) = computed and stored, Ok(false) = already cached, Err = does not verify.
pub fn certify_ir_cached(f: &Function, dir: &str) -> Result<bool, String> {
    let key = cert_key(f);
    if cache_read(dir, &key).is_some() {
        return Ok(false);
    }
    let r = verify_ir(f);
    let errs = r.errors();
    if !errs.is_empty() {
        return Err(errs.iter().map(|e| format!("  [{}] {}", e.code, e.msg)).collect::<Vec<_>>().join("\n"));
    }
    cache_write(dir, &key, ledger_of(&r), &f.name);
    Ok(true)
}

fn bad(msg: String) -> Resp {
    Resp { code: 2, msg }
}

/// In-memory compile of one request (used by `compile_request` and direct in-process JIT benchmarks; writes no files).
pub fn compile_in_memory(r: &Req, want_asm: bool, want_co: bool, want_info: bool) -> Result<MemOut, (u8, String)> {
    let tgt = infer_target(Some(r.target.as_str()), &r.kernel);
    let req_be = if r.backend.is_empty() { "auto" } else { r.backend.as_str() };

    // Fast path: verified multi-parameter binary `.co` template hit (skips full `dsl-build`, `verify_ir`, and text re-assembly!).
    // When `req_be == "auto"` on `gfx950`, only serve an `"own"` template if `resolve_backend("auto", &f)` actually selects `"own"` (never when it selects `"llvm-tail"`).
    if r.from_ir.is_none() && (req_be == "own" || req_be == "auto") {
        if let Some(d) = &r.template_dir {
            let entry = load_cached_shell(&r.kernel).map_err(|e| (2u8, e))?;
            let eff_own = req_be == "own" || tgt != "gfx950" || entry.auto_own;
            if eff_own {
                if let Some(hit) = crate::template::lookup_fast(d, tgt, &r.kernel, &r.spec, "own", want_asm, want_co) {
                    let base = &entry.shell;
                    let (f_shell, spec) = if r.spec.is_empty() {
                        (base.clone(), (Vec::new(), Vec::new()))
                    } else {
                        let vals = amdgpu_dsl::specialize::check(base, &r.spec).map_err(|e| (2u8, e))?;
                        let derived = amdgpu_dsl::specialize::close(base, &vals).map_err(|e| (2u8, e))?.derived;
                        let g = amdgpu_dsl::specialize::specialize(base, &r.spec).map_err(|e| (2u8, e))?;
                        (g, (vals, derived))
                    };
                    let certify = !spec.0.is_empty() && !r.no_verify;
                    let mut msg = String::new();
                    if certify {
                        let total: usize = hit.ledger.iter().sum();
                        let cn = &f_shell.contract;
                        let contracts = cn.extents.len() + cn.ka_ranges.len() + cn.grid_defs.len() + cn.ka_defs.len() + cn.ka_sets.len() + cn.ka_pow2.len() + cn.sym_ranges.len();
                        msg.push_str(&format!(
                            "verified {}: certificate: {total} trusted assumes, {contracts} trusted contracts, 0 unproven (IR certificate from the cache) (assembly from a verified shape template)\n",
                            f_shell.name
                        ));
                    }
                    let info = want_info.then(|| info_json_arch(&f_shell, &spec.0, &spec.1, "own", &hit.target, hit.res, "registry"));
                    return Ok(MemOut { asm: hit.asm, co: hit.co, info, msg });
                }
            }
        }
    }

    let (f, spec) = load(&r.kernel, &r.spec, r.from_ir.as_deref()).map_err(|e| (2u8, e))?;
    let certify = (r.from_ir.is_some() || !spec.0.is_empty()) && !r.no_verify;
    let resolved = if tgt != "gfx950" {
        if req_be == "auto" { "own".to_string() } else { req_be.to_string() }
    } else {
        amdgpu_codegen::resolve_backend(req_be, &f).0
    };

    let key = certify.then(|| cert_key(&f));
    let cached = match (&key, &r.cert_cache) {
        (Some(k), Some(d)) => cache_read(d, k),
        _ => None,
    };
    let ir_thread = if certify && cached.is_none() {
        let fc = f.clone();
        Some(std::thread::spawn(move || verify_ir(&fc)))
    } else {
        None
    };

    let (asm, mir_rep) = if tgt == "gfx950" {
        let Some(tail) = backend::backend_by_name(&resolved) else {
            return Err((2, format!("unknown backend: {resolved} (own | llvm-tail | auto)")));
        };
        let tail: &dyn TailBackend = tail.as_ref();
        match compile_with_mir(&f, tail, &CompileOptions { verify: !certify }) {
            Ok((c, m, alloc)) => {
                let mr = if certify { verify_mir(&f, &m, &alloc) } else { Report::default() };
                (c.asm, mr)
            }
            Err(e) => return Err((1, format!("compile error:\n{e}\n"))),
        }
    } else {
        match compile_target_with_options(&f, tgt, &resolved, &CompileOptions { verify: !certify }) {
            Ok(c) => (c.asm, Report::default()),
            Err(e) => return Err((1, format!("compile error:\n{e}\n"))),
        }
    };

    let mut msg = String::new();
    if certify {
        let (ir_ledger, mut errs): (Ledger5, Vec<String>) = match (cached, ir_thread) {
            (Some(l), _) => (l, Vec::new()),
            (None, Some(h)) => match h.join() {
                Ok(rep) => (ledger_of(&rep), rep.errors().iter().map(|e| format!("[{}] {}", e.code, e.msg)).collect()),
                Err(_) => return Err((1, "the certificate thread panicked\n".into())),
            },
            (None, None) => ([0; 5], Vec::new()),
        };
        let ir_ok = errs.is_empty();
        errs.extend(mir_rep.errors().iter().map(|e| format!("[{}] {}", e.code, e.msg)));
        let ml = ledger_of(&mir_rep);
        let total: usize = ir_ledger.iter().sum::<usize>() + ml.iter().sum::<usize>();
        let cn = &f.contract;
        let contracts = cn.extents.len() + cn.ka_ranges.len() + cn.grid_defs.len() + cn.ka_defs.len() + cn.ka_sets.len() + cn.ka_pow2.len() + cn.sym_ranges.len();
        msg.push_str(&format!(
            "verified {}: certificate: {total} trusted assumes, {contracts} trusted contracts, {} unproven{}\n",
            f.name,
            errs.len(),
            if cached.is_some() { " (IR certificate from the cache)" } else { "" }
        ));
        if !errs.is_empty() {
            for e in &errs {
                msg.push_str(&format!("  {e}\n"));
            }
            return Err((1, msg));
        }
        if let (Some(k), Some(d), true, None) = (&key, &r.cert_cache, ir_ok, cached) {
            cache_write(d, k, ir_ledger, &f.name);
        }
    }

    let info = if want_info {
        let source = match r.from_ir.as_deref().and_then(|p| fs::read_to_string(p).ok()) {
            Some(t) => format!("ir:{}", crate::jit::fnv_hex(&t)),
            None => "registry".to_string(),
        };
        Some(info_json_arch(&f, &spec.0, &spec.1, &resolved, tgt, resources(&asm), &source))
    } else {
        None
    };

    let co = if want_co {
        match assemble_inproc(tgt, &asm) {
            Ok(b) => Some(b),
            Err(e) => {
                msg.push_str(&format!("note: in-process assembler cannot encode this kernel ({e}); use the external assembler\n"));
                return Err((3, msg));
            }
        }
    } else {
        None
    };

    Ok(MemOut { asm: want_asm.then_some(asm), co, info, msg })
}

/// Compiles one request, writing the requested output files.
pub fn compile_request(r: &Req) -> Resp {
    // Note: if `co` fails with code 3, callers expect `out_s` and `info` to have been written on the fallback path: ask for `asm`/`info` too when `out_s`/`info` are set.
    match compile_in_memory(r, r.out_s.is_some(), r.co.is_some(), r.info.is_some()) {
        Ok(m) => {
            if let (Some(p), Some(asm)) = (&r.out_s, &m.asm) {
                if let Err(e) = fs::write(p, asm) {
                    return Resp { code: 1, msg: format!("cannot write {p}: {e}\n") };
                }
            }
            if let (Some(p), Some(j)) = (&r.info, &m.info) {
                if let Err(e) = fs::write(p, j) {
                    return Resp { code: 1, msg: format!("cannot write {p}: {e}\n") };
                }
            }
            if let (Some(p), Some(co)) = (&r.co, &m.co) {
                if let Err(e) = fs::write(p, co) {
                    return Resp { code: 1, msg: format!("cannot write {p}: {e}\n") };
                }
            }
            Resp { code: 0, msg: m.msg }
        }
        Err((3, msg)) => {
            // Re-run without `want_co` so `out_s` and `info` are written for external-clang fallback
            if let Ok(m) = compile_in_memory(r, r.out_s.is_some(), false, r.info.is_some()) {
                if let (Some(p), Some(asm)) = (&r.out_s, &m.asm) {
                    let _ = fs::write(p, asm);
                }
                if let (Some(p), Some(j)) = (&r.info, &m.info) {
                    let _ = fs::write(p, j);
                }
            }
            Resp { code: 3, msg }
        }
        Err((code, msg)) => Resp { code, msg },
    }
}

/// The certificate-cache directory the Python JIT uses for this compiler: `<cache>/certs/<sha256(amdc)[:24]>` (`AMDGPU_JIT_CACHE_DIR`, else `~/.cache/amdgpu_jit`).
pub fn default_cert_dir() -> Result<String, String> {
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let bytes = fs::read(&exe).map_err(|e| format!("{}: {e}", exe.display()))?;
    let root = match std::env::var("AMDGPU_JIT_CACHE_DIR").ok().filter(|v| !v.is_empty()) {
        Some(d) => d,
        None => format!("{}/.cache/amdgpu_jit", std::env::var("HOME").map_err(|_| "HOME is not set".to_string())?),
    };
    Ok(format!("{root}/certs/{}", &crate::sha256::hex(&bytes)[..24]))
}

/// `amdc certify-batch FILE [--cert-cache DIR] [--jobs N]`
pub fn certify_batch(file: &str, dir: &str, jobs: usize) -> (usize, usize, usize, Vec<String>) {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let text = fs::read_to_string(file).unwrap_or_default();
    let lines: Vec<(String, String)> = text
        .lines()
        .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
        .map(|l| {
            let (k, s) = l.split_once('\t').unwrap_or((l, ""));
            (k.trim().to_string(), s.trim().to_string())
        })
        .collect();
    let next = AtomicUsize::new(0);
    let (stored, cached) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let failed = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|sc| {
        for _ in 0..jobs.max(1) {
            sc.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some((k, s)) = lines.get(i) else { break };
                let spec = if s.is_empty() { Ok(Vec::new()) } else { amdgpu_dsl::specialize::parse_bindings(s) };
                let r = spec.and_then(|sp| load(k, &sp, None)).and_then(|(f, _)| certify_ir_cached(&f, dir));
                match r {
                    Ok(true) => {
                        stored.fetch_add(1, Ordering::Relaxed);
                    }
                    Ok(false) => {
                        cached.fetch_add(1, Ordering::Relaxed);
                    }
                    Err(e) => failed.lock().unwrap().push(format!("{k} {s}: {e}")),
                }
            });
        }
    });
    (lines.len(), stored.into_inner(), cached.into_inner(), failed.into_inner().unwrap())
}

// ------------------------------------------------------------------------------------------------------------------------------ the server

fn unesc(s: &str) -> String {
    let mut out = String::new();
    let mut it = s.chars();
    while let Some(c) = it.next() {
        if c == '\\' {
            match it.next() {
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some(o) => out.push(o),
                None => {}
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn esc(s: &str) -> String {
    s.replace('\\', "\\\\").replace('\n', "\\n").replace('\t', "\\t")
}

fn opt(s: &str) -> Option<String> {
    if s == "-" || s.is_empty() {
        None
    } else {
        Some(unesc(s))
    }
}

/// One request line: `id TAB kernel[@target] TAB name=v,name=v|- TAB backend TAB out_s|- TAB co|- TAB info|- TAB from_ir|- TAB cert_cache|- TAB flags [TAB template_dir]`
pub fn parse_line(line: &str) -> Result<(String, Req), String> {
    let f: Vec<&str> = line.split('\t').collect();
    if f.len() < 10 {
        return Err(format!("request needs 10 (or 11) tab-separated fields, got {}", f.len()));
    }
    let spec = match opt(f[2]) {
        Some(s) => amdgpu_dsl::specialize::parse_bindings(&s)?,
        None => Vec::new(),
    };
    let raw_k = unesc(f[1]);
    let (kernel, target) = match raw_k.split_once('@') {
        Some((k, t)) => (k.to_string(), t.to_string()),
        None => (raw_k, String::new()),
    };
    Ok((
        f[0].to_string(),
        Req {
            kernel,
            target,
            spec,
            backend: unesc(f[3]),
            out_s: opt(f[4]),
            co: opt(f[5]),
            info: opt(f[6]),
            from_ir: opt(f[7]),
            cert_cache: opt(f[8]),
            template_dir: f.get(10).and_then(|x| opt(x)),
            no_verify: f[9].contains("no-verify"),
        },
    ))
}

pub fn response_line(id: &str, r: &Resp) -> String {
    format!("{id}\t{}\t{}\n", r.code, esc(&r.msg))
}

/// `amdc serve [--jobs N]`
pub fn serve(jobs: usize) -> std::io::Result<()> {
    use std::io::{BufRead, Write};
    use std::sync::{mpsc, Arc, Mutex};
    let (tx, rx) = mpsc::channel::<String>();
    let rx = Arc::new(Mutex::new(rx));
    let out = Arc::new(Mutex::new(std::io::stdout()));
    let mut workers = Vec::new();
    for _ in 0..jobs.max(1) {
        let (rx, out) = (rx.clone(), out.clone());
        workers.push(std::thread::spawn(move || loop {
            let line = { rx.lock().unwrap().recv() };
            let Ok(line) = line else { break };
            let resp = match parse_line(&line) {
                Ok((id, req)) => {
                    let r = std::panic::catch_unwind(|| compile_request(&req)).unwrap_or_else(|_| Resp { code: 1, msg: "the compiler panicked\n".into() });
                    response_line(&id, &r)
                }
                Err(e) => {
                    let id = line.split('\t').next().unwrap_or("?").to_string();
                    response_line(&id, &bad(e))
                }
            };
            let mut o = out.lock().unwrap();
            let _ = o.write_all(resp.as_bytes());
            let _ = o.flush();
        }));
    }
    for line in std::io::stdin().lock().lines() {
        let line = line?;
        if !line.trim().is_empty() {
            let _ = tx.send(line);
        }
    }
    drop(tx);
    for w in workers {
        let _ = w.join();
    }
    Ok(())
}
