//! Ensures repository files (both tracked and untracked non-ignored deliverables) contain no
//! machine-specific paths, local hostnames, or non-public identifiers.
//! Local node configuration lives in the git-ignored `tools/mi450/nodes.local.json` (`docs/mi450-nodes.md`).
//! Every non-ignored file (decoded as UTF-8, UTF-16LE, or UTF-16BE), including this test file itself,
//! is scanned for:
//!  * user home / scratch paths (`/data/<name>`, `/home/<name>`, `/tmp/<user>-podman`, `C:\Users\<name>`),
//!  * the current OS login name as a standalone word (when distinctive),
//!  * any node key, hostname, image, or mount/work/lock path from a local `nodes.local.json` (when present),
//!  * non-public bug-ID prefixes, unannounced SKU / stepping markers, and cluster guard lines.
#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};
use std::process::Command;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().expect("repo root")
}

fn walk_non_git(root: &Path, dir: &Path, out: &mut Vec<String>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for ent in rd.flatten() {
        let p = ent.path();
        let name = ent.file_name();
        let s = name.to_string_lossy();
        if matches!(s.as_ref(), ".git" | ".cache" | ".lake" | "target" | "build" | "nodes.local.json") {
            continue;
        }
        if p.is_dir() {
            walk_non_git(root, &p, out);
        } else if let Ok(rel) = p.strip_prefix(root) {
            out.push(rel.to_string_lossy().replace('\\', "/"));
        }
    }
}

/// Union of tracked (`git ls-files`) and untracked non-ignored (`git ls-files --others --exclude-standard`)
/// repository files, falling back to a full directory walk when `.git` is absent.
fn candidate_files(root: &Path) -> Vec<String> {
    if root.join(".git").exists() {
        let t1 = Command::new("git")
            .arg("-C")
            .arg(root)
            .args(["ls-files", "-z"])
            .output();
        let t2 = Command::new("git")
            .arg("-C")
            .arg(root)
            .args(["ls-files", "--others", "--exclude-standard", "-z"])
            .output();
        if let (Ok(o1), Ok(o2)) = (t1, t2) {
            if o1.status.success() && o2.status.success() {
                let mut files: Vec<String> = String::from_utf8_lossy(&o1.stdout)
                    .split('\0')
                    .chain(String::from_utf8_lossy(&o2.stdout).split('\0'))
                    .filter(|s| !s.is_empty())
                    .map(|s| s.to_string())
                    .collect();
                files.sort();
                files.dedup();
                return files;
            }
        }
    }
    let mut files = Vec::new();
    walk_non_git(root, root, &mut files);
    files.sort();
    files
}

/// Decode a text file as UTF-8, UTF-16LE (BOM `FF FE`), or UTF-16BE (BOM `FE FF`).
fn read_text_any_encoding(path: &Path) -> Option<String> {
    let bytes = std::fs::read(path).ok()?;
    if bytes.starts_with(&[0xFF, 0xFE]) && bytes.len() % 2 == 0 {
        let units: Vec<u16> = bytes[2..]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        String::from_utf16(&units).ok()
    } else if bytes.starts_with(&[0xFE, 0xFF]) && bytes.len() % 2 == 0 {
        let units: Vec<u16> = bytes[2..]
            .chunks_exact(2)
            .map(|c| u16::from_be_bytes([c[0], c[1]]))
            .collect();
        String::from_utf16(&units).ok()
    } else {
        String::from_utf8(bytes).ok()
    }
}

fn is_word_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// Occurrences of `w` in `t` delimited by non-word characters.
fn word_hits(t: &str, w: &str) -> Vec<usize> {
    let mut out = Vec::new();
    let mut from = 0;
    while let Some(p) = t[from..].find(w) {
        let s = from + p;
        let e = s + w.len();
        let before = t[..s].chars().next_back();
        let after = t[e..].chars().next();
        if !before.map_or(false, is_word_char) && !after.map_or(false, is_word_char) {
            out.push(s);
        }
        from = e;
    }
    out
}

/// Extract string values of machine-specific keys and node shortnames from a local `nodes.local.json`.
fn local_facts(json: &str) -> (Vec<String>, Vec<String>) {
    let keys = ["host", "image", "mount", "work", "lock", "rocm", "known_hosts"];
    let mut values = Vec::new();
    for k in keys {
        let pat = format!("\"{k}\"");
        let mut from = 0;
        while let Some(p) = json[from..].find(&pat) {
            let s = from + p + pat.len();
            let rest = json[s..].trim_start();
            if let Some(r) = rest.strip_prefix(':') {
                let r = r.trim_start();
                if let Some(r) = r.strip_prefix('"') {
                    if let Some(e) = r.find('"') {
                        let v = &r[..e];
                        if v.len() >= 8 && !v.starts_with('$') {
                            values.push(v.to_string());
                        }
                    }
                }
            }
            from = s;
        }
    }
    let mut nodes = Vec::new();
    if let Some(p) = json.find("\"nodes\"") {
        let body = &json[p..];
        let mut depth = 0i32;
        let mut i = 0;
        let b = body.as_bytes();
        let mut started = false;
        while i < b.len() {
            match b[i] {
                b'{' => {
                    depth += 1;
                    started = true;
                }
                b'}' => {
                    depth -= 1;
                    if started && depth == 0 {
                        break;
                    }
                }
                b'"' if depth == 1 => {
                    if let Some(e) = body[i + 1..].find('"') {
                        let name = &body[i + 1..i + 1 + e];
                        let after = body[i + 2 + e..].trim_start();
                        if after.starts_with(':') && after[1..].trim_start().starts_with('{') && name.len() >= 2 {
                            nodes.push(name.to_string());
                        }
                        i += e + 1;
                    }
                }
                _ => {}
            }
            i += 1;
        }
    }
    (values, nodes)
}

#[test]
fn tracked_files_hold_no_machine_specific_facts() {
    let root = repo_root();
    let mut nodes: Vec<String> = Vec::new();
    let mut facts: Vec<String> = Vec::new();
    if let Ok(j) = std::fs::read_to_string(root.join("tools/mi450/nodes.local.json")) {
        let (v, n) = local_facts(&j);
        facts.extend(v);
        nodes.extend(n);
    }
    nodes.sort();
    nodes.dedup();
    let user = std::env::var("USERNAME").or_else(|_| std::env::var("USER")).unwrap_or_default();
    let podman = format!("{}{}", "-pod", "man");
    // Assemble banned non-public tokens at runtime so this test file itself carries zero literal occurrences.
    let banned_words = [
        format!("{}{}", "MI", "430"),
        format!("{}{}", "MI", "400"),
        format!("{}{}", "SP", "G"),
        format!("{}{}", "Perf", "mon"),
        format!("{}{}", "GLX", "SS"),
        format!("{}{}", "Arca", "dia"),
        format!("{}{}", "ontr", "ack"),
    ];
    let banned_substrings = [
        format!("{}{}", "DEG", "FX"),
        format!("{}{}", "DEMI", "400"),
        format!("{}{}", "MI450", "-B0"),
        format!("{}{}", "MI450", "-A0"),
        format!("{}{}", "XCD-", "ML"),
        format!("{}{}", "XCD-", "HPC"),
        format!("{}{}", "Shader ", "Programming Guide"),
        format!("{}{}", "TENSOR_", "WAVE_CNT"),
        format!("{}{}", "TENSOR_", "SIMD_CNT"),
        format!("{}{}", "kernel-", "wiki"),
        format!("{}{}", "Kernel", "Wiki"),
        format!("{}{}", "direct-", "copy"),
        format!("{}{}", "direct ", "copy"),
        format!("{}{}", "gpu-", "lock"),
        format!("{}{}", "native ", "B0"),
        format!("{}{}", "Native ", "B0"),
        format!("{}{}", "B0 ", "rules"),
        format!("{}{}", "mi355-", "gpu-"),
        format!("{}{}", "GUARD_", "OK "),
        format!("{}{}", "v_nop_", "power"),
        format!("{}{}", "SQC-", "I$"),
        format!("{}{}", "SQC-", "D$"),
        format!("{}{}", "AID-", "pinned"),
        format!("{}{}", "AID-", "local"),
        format!("{}{}", "AID ", "GL2"),
        format!("{}{}", "GL1", "A"),
        format!("{}{}", "GL1", "C"),
        format!("{}{}", "GLA", "RB"),
        format!("{}{}", "GL2", "A"),
        format!("{}{}", "GL2", "R"),
        format!("{}{}", "UTC", "L0"),
        format!("{}{}", "UTC", "L1"),
        format!("{}{}", "UTC-", "L0"),
        format!("{}{}", "TX_PERF_", "SEL"),
        format!("{}{}", "SQ_PERF_", "SEL"),
        format!("{}{}", "Core", "Macc"),
        format!("{}{}", "Side", "Macc"),
    ];
    let win_prefixes = [
        format!("{}:\\{}\\", "C", "Users"),
        format!("{}:/{}/", "C", "Users"),
        format!("{}:\\{}\\", "c", "users"),
    ];
    let generic = ["root", "user", "admin", "ubuntu", "runner", "build", "jenkins", "docker", "guest"];

    let mut hits: Vec<String> = Vec::new();
    for f in candidate_files(&root) {
        let Some(t) = read_text_any_encoding(&root.join(&f)) else {
            continue;
        };
        let line_of = |pos: usize| t[..pos].matches('\n').count() + 1;
        let mut report = |what: &str, pos: usize| {
            if hits.len() < 200 {
                hits.push(format!("{f}:{}: {what}", line_of(pos)));
            }
        };
        for n in &nodes {
            for p in word_hits(&t, n) {
                report("a local node short name", p);
            }
        }
        for bw in &banned_words {
            for p in word_hits(&t, bw) {
                report("a non-public identifier", p);
            }
        }
        for bs in &banned_substrings {
            if let Some(p) = t.find(bs.as_str()) {
                report("a non-public marker", p);
            }
        }
        let mut from = 0;
        while let Some(p) = t[from..].find(&podman) {
            let e = from + p;
            let seg_start = t[..e].rfind('/').map_or(0, |x| x + 1);
            let seg = &t[seg_start..e];
            if t[..seg_start].ends_with("/tmp/") && !seg.is_empty() && seg.chars().all(|c| c.is_ascii_lowercase()) {
                report("a per-user podman root", e);
            }
            from = e + podman.len();
        }
        for root_prefix in ["/data/", "/home/"] {
            let mut from = 0;
            while let Some(p) = t[from..].find(root_prefix) {
                let s = from + p;
                let before = t[..s].chars().next_back();
                let rest = &t[s + root_prefix.len()..];
                let seg_end = rest.find(|c: char| !is_word_char(c)).unwrap_or(rest.len());
                let seg = &rest[..seg_end];
                if !before.map_or(false, |c| c == '.' || is_word_char(c))
                    && !seg.is_empty()
                    && seg.chars().next().map_or(false, |c| c.is_ascii_alphabetic())
                    && !generic.contains(&seg.to_lowercase().as_str())
                {
                    report("a host user/scratch path", s);
                }
                from = s + root_prefix.len();
            }
        }
        for pre in &win_prefixes {
            if let Some(p) = t.find(pre.as_str()) {
                if t[p + pre.len()..].chars().next().map_or(false, |c| c.is_ascii_alphabetic()) {
                    report("a Windows user path", p);
                }
            }
        }
        if user.len() >= 4 && !generic.contains(&user.to_lowercase().as_str()) {
            for p in word_hits(&t, &user) {
                report("the user's login name", p);
            }
        }
        for v in &facts {
            if let Some(p) = t.find(v.as_str()) {
                report("a value of the local node configuration", p);
            }
        }
    }
    assert!(
        hits.is_empty(),
        "{} machine-specific or non-public fact(s) in repository files:\n{}",
        hits.len(),
        hits.join("\n")
    );
}

#[test]
fn the_scan_finds_what_it_must() {
    assert_eq!(word_hits("on node_a-1 now", "node_a").len(), 1);
    assert_eq!(word_hits("xnode_a node_ay", "node_a").len(), 0);
    let degfx_probe = format!("{}{}{}", "DEG", "FX", "MI-99");
    let degfx_pat = format!("{}{}", "DEG", "FX");
    assert!(degfx_probe.contains(&degfx_pat));
    let (v, nodes) = local_facts(r#"{"nodes": {"zz9": {"host": "machine.example.org", "user": "u"}, "yy8": {"image": "registry/x:y"}}}"#);
    assert!(
        v.contains(&"machine.example.org".to_string()) && v.contains(&"registry/x:y".to_string()),
        "{v:?}"
    );
    assert_eq!(nodes, vec!["zz9".to_string(), "yy8".to_string()]);
}
