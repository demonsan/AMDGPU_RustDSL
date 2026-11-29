//! Thread-local snapshot of `AMDC_*` environment switches for the duration of a top-level compile or verifier run.
//!
//! Calling `std::env::var` inside per-instruction / per-statement loops acquires the OS environment lock on every call (millions of calls
//! per batch on Windows and Linux). `scope` snapshots the hot flags once on entry and clears the snapshot on exit (RAII), so nested loops
//! read a `Copy` struct from TLS while direct unit-test calls outside `scope` still consult `std::env::var` live after `set_var`.

use std::cell::Cell;

#[derive(Clone, Copy, Debug)]
pub struct EnvFlags {
    pub t950_compat: bool,
    pub t950_lat: bool,
    pub fill_vcc: bool,
    pub waw_debug: bool,
    pub waw_old_limits: bool,
    pub gw_debug: bool,
    pub gv_lds_trace: bool,
    pub phi_coalesce: bool,
    pub zero_c: bool,
    pub lanes_off: bool,
    pub lanes_debug: bool,
    pub coalesce_debug: bool,
    pub keep_author_ctr: bool,
    pub ds_store_low: bool,
    pub tp_lru: bool,
    pub ra_firstfit: bool,
    pub role_off: bool,
    pub role_liveness: bool,
    pub role_debug: bool,
    pub wait_bound_old: bool,
    pub wait_join_old: bool,
    pub wait_debug: bool,
    pub trans_proven_old: bool,
    pub cse_debug: bool,
    pub mode2_llvm: bool,
    pub mode2_nosat_all: bool,
    pub mode2_nosat_vm: bool,
    pub mode2_why: bool,
    pub allow_store_pad: bool,
}

impl EnvFlags {
    pub fn from_env() -> Self {
        let nosat = std::env::var("AMDC_MODE2_NOSAT").ok();
        Self {
            t950_compat: std::env::var_os("AMDC_T950_COMPAT").is_some(),
            t950_lat: std::env::var_os("AMDC_T950_LAT").is_some(),
            fill_vcc: std::env::var("AMDC_NO_FILL_VCC").map_or(true, |v| v.is_empty()),
            waw_debug: std::env::var("AMDC_WAW_DEBUG").map_or(false, |v| !v.is_empty()),
            waw_old_limits: std::env::var_os("AMDC_WAW_OLD_LIMITS").is_some(),
            gw_debug: std::env::var("AMDC_GW_DEBUG").map_or(false, |v| !v.is_empty()),
            gv_lds_trace: std::env::var_os("AMDC_GV_LDS_TRACE").is_some(),
            phi_coalesce: std::env::var("AMDC_PHI_COALESCE").map_or(false, |v| v == "1"),
            zero_c: std::env::var("AMDC_ZERO_C").map_or(false, |v| v == "1"),
            lanes_off: std::env::var_os("AMDC_LANES_OFF").is_some(),
            lanes_debug: std::env::var_os("AMDC_LANES_DEBUG").is_some(),
            coalesce_debug: std::env::var("AMDC_COALESCE_DEBUG").map_or(false, |v| !v.is_empty()),
            keep_author_ctr: std::env::var("AMDC_KEEP_AUTHOR_CTR").map_or(false, |v| v == "1"),
            ds_store_low: std::env::var_os("AMDC_DS_STORE_LOW").is_some(),
            tp_lru: std::env::var("AMDC_TP_LRU").map_or(false, |v| v == "1"),
            ra_firstfit: std::env::var_os("AMDC_RA_FIRSTFIT").is_some(),
            role_off: std::env::var_os("AMDC_ROLE_OFF").is_some(),
            role_liveness: std::env::var("AMDC_ROLE_LIVENESS").map_or(false, |v| v == "1"),
            role_debug: std::env::var_os("AMDC_ROLE_DEBUG").is_some(),
            wait_bound_old: std::env::var_os("AMDC_WAIT_BOUND_OLD").is_some(),
            wait_join_old: std::env::var_os("AMDC_WAIT_JOIN_OLD").is_some(),
            wait_debug: std::env::var_os("AMDC_WAIT_DEBUG").is_some(),
            trans_proven_old: std::env::var_os("AMDC_TRANS_PROVEN_OLD").is_some(),
            cse_debug: std::env::var_os("AMDC_CSE_DEBUG").is_some(),
            mode2_llvm: std::env::var("AMDC_MODE2_LLVM").map_or(true, |v| v != "0"),
            mode2_nosat_all: nosat.as_deref() == Some("1"),
            mode2_nosat_vm: matches!(nosat.as_deref(), Some("1" | "vm")),
            mode2_why: std::env::var_os("AMDC_MODE2_WHY").is_some(),
            allow_store_pad: std::env::var("AMDC_ALLOW_STORE_PAD").map_or(false, |v| !v.is_empty() && v != "0"),
        }
    }
}

thread_local! {
    static SNAP: Cell<Option<EnvFlags>> = const { Cell::new(None) };
}

struct Guard(bool);

impl Drop for Guard {
    fn drop(&mut self) {
        if self.0 {
            SNAP.with(|c| c.set(None));
        }
    }
}

/// Runs `f` with a thread-local `EnvFlags` snapshot (no-op if an outer scope already installed one).
#[inline]
pub fn scope<R>(f: impl FnOnce() -> R) -> R {
    let installed = SNAP.with(|c| {
        if c.get().is_none() {
            c.set(Some(EnvFlags::from_env()));
            true
        } else {
            false
        }
    });
    let _g = Guard(installed);
    f()
}

/// Reads a flag from the active snapshot if inside `scope`, else evaluates `live`.
#[inline]
pub fn get(pick: impl FnOnce(EnvFlags) -> bool, live: impl FnOnce() -> bool) -> bool {
    match SNAP.with(|c| c.get()) {
        Some(fl) => pick(fl),
        None => live(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scope_snapshots_and_restores_live_fallback() {
        let mut live_calls = 0usize;
        assert!(!get(|fl| fl.cse_debug, || { live_calls += 1; false }));
        assert_eq!(live_calls, 1);

        let r = scope(|| {
            let mut inner_live = 0usize;
            let v1 = get(|fl| fl.mode2_llvm, || { inner_live += 1; false });
            let v2 = scope(|| get(|fl| fl.mode2_llvm, || { inner_live += 1; false }));
            assert_eq!(inner_live, 0, "inside scope must read TLS snapshot without calling live()");
            assert_eq!(v1, v2);
            42
        });
        assert_eq!(r, 42);

        // After scope exits (even nested), SNAP is cleared and live() is consulted again.
        assert!(get(|_| false, || { live_calls += 1; true }));
        assert_eq!(live_calls, 2);
    }
}
