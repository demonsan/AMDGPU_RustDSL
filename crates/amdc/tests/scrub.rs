//! No machine-specific facts in tracked files: the repository is public material only (node facts live in the git-ignored
//! `tools/mi450/nodes.local.json`, docs/mi450-nodes.md). Every file `git ls-files` lists is scanned for
//!  * the MI450 node short names as words (the built-in list, plus every node key of a local `nodes.local.json`),
//!  * workspace / branch tags of the team's machines (`kopt-`),
//!  * user data / home / scratch paths (`/data/<name>`, `/shared/amdgpu`, `*_qle` homes, `/tmp/<user>-podman`, `C:\Users\<name>`),
//!  * the current user's login name as a word,
//!  * the host names, images, mount / work / lock paths of a local `nodes.local.json` (when the file exists).
//! The patterns are assembled at run time so this file does not contain them literally (it is also skipped).

use std::path::{Path, PathBuf};
use std::process::Command;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().expect("repo root")
}

fn tracked(root: &Path) -> Vec<String> {
    let out = Command::new("git").arg("-C").arg(root).args(["ls-files", "-z"]).output().expect("git ls-files (git is required for this check)");
    assert!(out.status.success(), "git ls-files failed");
    String::from_utf8_lossy(&out.stdout).split('\0').filter(|s| !s.is_empty()).map(|s| s.to_string()).collect()
}

fn is_word_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// Occurrences of `w` in `t` delimited by non-word characters (a following `-<digit>` GPU suffix is allowed).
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

/// The string values of `"key": "value"` pairs for the given keys, and the keys of the `nodes` object, from a JSON text (no parser:
/// the file is small and flat enough; a missed value only weakens the check).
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
                        // a value specific enough to be a fact of the machine (not "/data" alone)
                        if v.len() >= 8 && !v.starts_with('$') {
                            values.push(v.to_string());
                        }
                    }
                }
            }
            from = s;
        }
    }
    // node keys: `"<name>": {` directly inside "nodes"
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
    let self_path = "crates/amdc/tests/scrub.rs";
    // the node short names, assembled (letter + two digits)
    let mut nodes: Vec<String> = [('e', "08"), ('a', "08"), ('d', "01"), ('f', "01")].iter().map(|(c, n)| format!("{c}{n}")).collect();
    let mut facts: Vec<String> = Vec::new();
    if let Ok(j) = std::fs::read_to_string(root.join("tools/mi450/nodes.local.json")) {
        let (v, n) = local_facts(&j);
        facts.extend(v);
        nodes.extend(n);
    }
    nodes.sort();
    nodes.dedup();
    let user = std::env::var("USERNAME").or_else(|_| std::env::var("USER")).unwrap_or_default();
    let tag = format!("{}{}", "ko", "pt-");
    // (a home directory of the `<user>_qle` form is followed by `/`; a per-user podman root is `/tmp/<letters>-podman`, while the generic
    // `/tmp/${USER}-podman` is fine)
    let path_marks: Vec<String> = vec![format!("/{}/", "shared") + "amdgpu", format!("_{}/", "qle")];
    let podman = format!("{}{}", "-pod", "man");
    let mut hits: Vec<String> = Vec::new();
    for f in tracked(&root) {
        if f == self_path {
            continue;
        }
        let Ok(t) = std::fs::read_to_string(root.join(&f)) else { continue }; // binary / non-UTF-8: skipped
        let line_of = |pos: usize| t[..pos].matches('\n').count() + 1;
        let mut report = |what: &str, pos: usize| {
            if hits.len() < 200 {
                hits.push(format!("{f}:{}: {what}", line_of(pos)));
            }
        };
        for n in &nodes {
            for p in word_hits(&t, n) {
                report("a node short name", p);
            }
        }
        if let Some(p) = t.find(&tag) {
            report("a machine workspace / branch tag", p);
        }
        for m in &path_marks {
            if let Some(p) = t.find(m.as_str()) {
                report("a user path", p);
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
        // `/data/<name>` (not `../data/...`, a relative repository path)
        let mut from = 0;
        while let Some(p) = t[from..].find("/data/") {
            let s = from + p;
            let before = t[..s].chars().next_back();
            let next = t[s + 6..].chars().next();
            if !before.map_or(false, |c| c == '.' || is_word_char(c)) && next.map_or(false, |c| c.is_ascii_alphabetic()) {
                report("a /data/<name> path", s);
            }
            from = s + 6;
        }
        for pre in ["C:\\Users\\", "C:/Users/", "c:\\users\\"] {
            if let Some(p) = t.find(pre) {
                if t[p + pre.len()..].chars().next().map_or(false, |c| c.is_ascii_alphabetic()) {
                    report("a Windows user path", p);
                }
            }
        }
        // (the login name of the machine the test runs on: only a distinctive one - at least 4 characters and not a generic account name;
        // a short / generic account name of a build node, e.g. a 3-letter one, is an ordinary word in the sources)
        let generic = ["root", "user", "admin", "ubuntu", "runner", "build", "jenkins", "docker", "guest"];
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
    assert!(hits.is_empty(), "{} machine-specific fact(s) in tracked files (move them to the git-ignored tools/mi450/nodes.local.json):\n{}", hits.len(), hits.join("\n"));
}

#[test]
fn the_scan_finds_what_it_must() {
    // the checks themselves: a word match, the /data rule
    let n = format!("{}{}", 'e', "08");
    assert_eq!(word_hits(&format!("on {n}-1 now"), &n).len(), 1);
    assert_eq!(word_hits(&format!("x{n} {n}y"), &n).len(), 0);
    let (v, nodes) = local_facts(r#"{"nodes": {"zz9": {"host": "machine.example.org", "user": "u"}, "yy8": {"image": "registry/x:y"}}}"#);
    assert!(v.contains(&"machine.example.org".to_string()) && v.contains(&"registry/x:y".to_string()), "{v:?}");
    assert_eq!(nodes, vec!["zz9".to_string(), "yy8".to_string()]);
}
