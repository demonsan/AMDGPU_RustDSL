//! Analytical Roofline, Weight-Read Multiplier Audit, Prologue Hoist Planner, and `kloop` Contract Emitter for `opgraph` (`gfx1250` Mono-Kernel Agent Pipeline).
//!
//! Models logical cold (`GlobalNt` / `Global`) vs L2-resident Read-Write (`L2Rw` / `ClusterMcast`) byte budgets, matrix FLOPs,
//! 4-tier sync overheads (`WgBarrier` / `SeCluster` / `HalfChipLocal` / `FullChipGlobal`), conflict-aware cold-weight prologue hoisting
//! (capped at `16 MiB` per cross-workgroup sync window to avoid head-of-line blocking on `4 B` scalar sync reads), and `kloop` JSON contracts.

use super::{Edge, Graph, Node, Prim, Scope, Store, SyncTier, Val};

/// Maximum cold-weight prefetch bytes hoisted into one cross-workgroup sync window (`16 MiB`: avoids shared-FIFO head-of-line blocking against `4 B` sync polls).
pub const MAX_SYNC_HOIST_BYTES: u64 = 16 * 1024 * 1024;
/// Maximum software instruction prefetch bytes per sync window (`48 KiB` inside `64 KiB` L1I).
pub const MAX_INST_PREFETCH_BYTES: u32 = 48 * 1024;
/// Default on-chip L2 residency cap (`64 MiB` conservative half-socket slice) below which `L2Rw` / `ClusterMcast` edges incur `0` HBM bytes.
pub const DEFAULT_L2_RESIDENT_CAP_BYTES: u64 = 64 * 1024 * 1024;

/// Nominal maximum compute shader clock on `gfx1250` (`2.40 GHz`, KFD `max_engine_clk_fcompute = 2400 MHz`).
pub const NOMINAL_GFX1250_CLK_GHZ: f64 = 2.40;
/// Measured shader clock under sustained `16x16x32` / `16x16x128` WMMA microbenchmarks (`2.17 GHz`).
pub const CALIBRATED_WMMA_CLK_GHZ: f64 = 2.17;

/// Reference hardware rates for `gfx1250` roofline estimation (calibrated against cold-rotating CUDAGraph measurements).
///
/// Separates **MCLK-governed** off-chip DRAM rates (`hbm_*_bps`, invariant to shader clock `SCLK` throttling)
/// from **SCLK-governed** compute, on-chip L2/LDS, and cycle-domain barrier rates (scaled via [`HwRates::at_clock_ghz`]).
#[derive(Clone, Copy, Debug)]
pub struct HwRates {
    /// Nominal maximum shader engine clock in GHz (`2.40` on `gfx1250`).
    pub nominal_clk_ghz: f64,
    /// Shader clock in GHz at which SCLK-coupled fields (`l2_rw_bps`, `sync_ns`) are currently evaluated.
    pub eval_clk_ghz: f64,
    /// Shader clock in GHz at which `wmma_*_flops` are currently evaluated.
    pub wmma_clk_ghz: f64,
    /// Peak random-data HBM read bandwidth in bytes/second (`19.39 TB/s` asymptotic; `12.13 TB/s` single-pass `150–200 MB` CUDAGraph SOL).
    pub hbm_peak_read_bps: f64,
    pub hbm_sol_read_bps: f64,
    pub hbm_write_bps: f64,
    pub l2_rw_bps: f64,
    pub wmma_fp8_flops: f64,
    pub wmma_bf16_flops: f64,
    /// Sync latency per tier in nanoseconds at `eval_clk_ghz`: `[WgBarrier, SeCluster, HalfChipLocal, FullChipGlobal]`.
    pub sync_ns: [f64; 4],
}

impl HwRates {
    pub fn gfx1250_calibrated() -> Self {
        Self {
            nominal_clk_ghz: NOMINAL_GFX1250_CLK_GHZ,
            eval_clk_ghz: NOMINAL_GFX1250_CLK_GHZ,
            wmma_clk_ghz: CALIBRATED_WMMA_CLK_GHZ,
            hbm_peak_read_bps: 19.39e12,
            hbm_sol_read_bps: 12.13e12,
            hbm_write_bps: 18.97e12,
            l2_rw_bps: 64.0e12,
            wmma_fp8_flops: 15.69e15,
            wmma_bf16_flops: 4.39e15,
            sync_ns: [15.0, 120.0, 388.0, 687.0],
        }
    }

    /// Returns a frequency-adjusted copy evaluated at `f_clk_ghz` (`SCLK` in GHz).
    ///
    /// * Off-chip HBM bandwidth (`hbm_*_bps`) is governed by `MCLK` and stays unchanged.
    /// * `wmma_*_flops` and `l2_rw_bps` scale linearly with `SCLK`; cycle-domain `sync_ns` scales inversely with `SCLK`.
    pub fn at_clock_ghz(&self, f_clk_ghz: f64) -> Self {
        let f = f_clk_ghz.max(0.1);
        let sclk_ratio = f / self.eval_clk_ghz.max(0.1);
        let wmma_ratio = f / self.wmma_clk_ghz.max(0.1);
        Self {
            nominal_clk_ghz: self.nominal_clk_ghz,
            eval_clk_ghz: f,
            wmma_clk_ghz: f,
            hbm_peak_read_bps: self.hbm_peak_read_bps,
            hbm_sol_read_bps: self.hbm_sol_read_bps,
            hbm_write_bps: self.hbm_write_bps,
            l2_rw_bps: self.l2_rw_bps * sclk_ratio,
            wmma_fp8_flops: self.wmma_fp8_flops * wmma_ratio,
            wmma_bf16_flops: self.wmma_bf16_flops * wmma_ratio,
            sync_ns: self.sync_ns.map(|ns| ns / sclk_ratio),
        }
    }

    pub fn sync_cost_ns(&self, tier: SyncTier) -> f64 {
        match tier {
            SyncTier::WgBarrier => self.sync_ns[0],
            SyncTier::SeCluster => self.sync_ns[1],
            SyncTier::HalfChipLocal => self.sync_ns[2],
            SyncTier::FullChipGlobal => self.sync_ns[3],
        }
    }
}

/// Bits per element of an `opgraph` dtype tag (`fp4`/`mxfp4` = 4, `fp8`/`mxfp8`/`e8m0`/`u8`/`i8` = 8, `bf16`/`f16` = 16, `f32`/`i32`/`u32` = 32, `i64`/`u64` = 64).
pub fn dtype_bits(dt: &str) -> Result<u64, String> {
    Ok(match dt {
        "fp4" | "mxfp4" | "u4" | "i4" => 4,
        "fp8" | "mxfp8" | "bf8" | "e8m0" | "ue8m0" | "u8" | "i8" => 8,
        "bf16" | "f16" | "fp16" | "u16" | "i16" => 16,
        "f32" | "fp32" | "u32" | "i32" => 32,
        "f64" | "u64" | "i64" => 64,
        other => return Err(format!("unknown dtype '{other}' for byte estimation")),
    })
}

/// Exact logical byte size of `e` (replacing negative symbolic dim `-1` with `m_override`, and `-2` with `m_override / 32` when provided).
pub fn edge_bytes(e: &Edge, m_override: Option<i64>) -> Result<u64, String> {
    let bits = dtype_bits(&e.dtype)?;
    let mut elems: u128 = 1;
    for &d in &e.shape {
        let dim = if d == -1 {
            m_override.ok_or_else(|| format!("edge '{}' has symbolic dim -1 without m_override", e.name))?
        } else if d == -2 {
            let m = m_override.ok_or_else(|| format!("edge '{}' has symbolic dim -2 without m_override", e.name))?;
            (m + 31) / 32
        } else {
            d
        };
        if dim < 0 {
            return Err(format!("edge '{}' has negative resolved dim {dim}", e.name));
        }
        elems = elems.saturating_mul(dim as u128);
    }
    Ok(((elems * bits as u128 + 7) / 8) as u64)
}

#[derive(Clone, Debug)]
pub struct StageRoofline {
    pub id: String,
    pub stage: String,
    pub weight_bytes: u64,
    /// `> 1` when `bm < m` without `cluster_m` multicast covering all M-tiles.
    pub weight_reread_factor: u64,
    pub ext_read_bytes: u64,
    pub ext_write_bytes: u64,
    pub l2_rw_bytes: u64,
    pub flops: u64,
    pub wmma_dtype: String,
    pub t_peak_hbm_ns: f64,
    pub t_wmma_ns: f64,
    pub warnings: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct SyncWindowPlan {
    pub from_stage: String,
    pub to_stage: String,
    pub tensor: String,
    pub tier: SyncTier,
    pub sync_ns: f64,
    /// Cold weight bytes of `to_stage` hoisted into the poll window (`<= MAX_SYNC_HOIST_BYTES`).
    pub hoisted_weight_bytes: u64,
    pub inst_prefetch_bytes: u32,
}

#[derive(Clone, Debug)]
pub struct MonoRooflineReport {
    pub graph_name: String,
    pub m_rows: i64,
    /// Shader clock (`SCLK` in GHz) used to evaluate L2 RW, serial chains, and sync windows.
    pub eval_clk_ghz: f64,
    /// Shader clock in GHz used to evaluate WMMA throughput.
    pub wmma_clk_ghz: f64,
    pub nominal_clk_ghz: f64,
    pub stages: Vec<StageRoofline>,
    pub sync_windows: Vec<SyncWindowPlan>,
    pub total_weight_bytes_unique: u64,
    pub total_weight_bytes_fetched: u64,
    pub total_ext_read_bytes: u64,
    pub total_ext_write_bytes: u64,
    pub peak_hot_rw_l2_bytes: u64,
    /// At least one stage contributed scratch to the live L2 footprint.
    pub has_stage_scratch: bool,
    pub l2_spills_to_hbm: bool,
    pub total_flops: u64,
    /// Asymptotic `19.39 TB/s` weight+ext HBM bound (`MCLK`-governed, ns).
    pub t_hbm_peak_ns: f64,
    /// Calibrated single-pass stream SOL bound (`kloop` `sol_ns` model, `MCLK`-governed, ns).
    pub t_sol_calibrated_ns: f64,
    /// Serial-cost scenario: modeled syncs (`@ eval_clk_ghz`), serial chains (`@ eval_clk_ghz`), and HBM SOL (ns).
    pub t_persist_sol_ns: f64,
    /// Frequency-aware stage-composite persistent SOL: `max(t_persist_sol_ns, sum_i max(t_hbm_sol_i, t_wmma_i, t_l2_i) + sync + serial)` (ns).
    pub t_freq_aware_sol_ns: f64,
    /// Compute bound across all stages (`@ wmma_clk_ghz`, ns).
    pub t_wmma_ns: f64,
    /// Unhidden sync tail after subtracting overlapped prologue weight hoist time (ns).
    pub unhidden_sync_ns: f64,
    /// Target latency at `90%` of `t_sol_calibrated_ns` (`sol_ns / 0.90`, ns).
    pub target_90pct_sol_ns: f64,
    pub warnings: Vec<String>,
}

fn node_int(n: &Node, key: &str) -> Option<i64> {
    n.params.iter().find_map(|(k, v)| if k == key { if let Val::Int(i) = v { Some(*i) } else { None } } else { None })
}

fn node_str<'a>(n: &'a Node, key: &str) -> Option<&'a str> {
    n.params.iter().find_map(|(k, v)| if k == key { if let Val::Str(s) = v { Some(s.as_str()) } else { None } } else { None })
}

fn is_cold_weight_input(e: &Edge) -> bool {
    if e.from.is_some() {
        return false;
    }
    match e.store {
        Store::GlobalNt => true,
        Store::Global => {
            e.name.starts_with("w_")
                || e.name.starts_with("wq")
                || e.name.starts_with("wo")
                || e.name.contains("weight")
                || e.name.contains("_fn")
                || e.name.ends_with("_scale")
                || e.name.contains("norm_w")
                || e.name.contains("gamma")
                || e.name.contains("sink")
        }
        _ => false,
    }
}

fn stage_flops(n: &Node, m_rows: i64) -> (u64, String) {
    let dt = node_str(n, "wmma_dtype").unwrap_or("fp8").to_string();
    if let Some(per_row) = node_int(n, "flops_per_row") {
        return ((per_row.max(0) as u64) * m_rows as u64, dt);
    }
    if let Some(explicit) = node_int(n, "flops") {
        return (explicit.max(0) as u64, dt);
    }
    if !matches!(n.prim, Prim::A | Prim::O) {
        return (0, dt);
    }
    let m = node_int(n, "m").filter(|&v| v > 0).unwrap_or(m_rows).max(1) as u64;
    let b = node_int(n, "batch").unwrap_or(1).max(1) as u64;
    if let (Some(nn), Some(kk)) = (node_int(n, "n"), node_int(n, "k")) {
        return (2 * b * m * (nn.max(0) as u64) * (kk.max(0) as u64), dt);
    }
    if let (Some(h), Some(kv_len), Some(d)) = (node_int(n, "heads"), node_int(n, "kv_len"), node_int(n, "head_dim")) {
        return (4 * m * (h.max(0) as u64) * (kv_len.max(0) as u64) * (d.max(0) as u64), "bf16".into());
    }
    (0, dt)
}

impl Graph {
    /// Evaluates the analytical & calibrated Mono-Kernel Roofline of `self` at token count `m_override` (defaulting to graph attr `m` or `96`).
    pub fn evaluate_mono_roofline(&self, m_override: Option<i64>, rates: HwRates) -> Result<MonoRooflineReport, String> {
        self.validate()?;
        let m_rows = m_override.or_else(|| self.attr_int("m")).unwrap_or(96);
        if m_rows <= 0 || self.attr_int("max_m").is_some_and(|limit| m_rows > limit) {
            return Err(format!("invalid mono row count {m_rows}"));
        }
        if self.edges.iter().any(|e| e.carried) {
            return Err("mono roofline does not support loop-carried dependencies".into());
        }
        let order = self.topo_order()?;
        let mut stages = Vec::with_capacity(order.len());
        let mut live_by_stage = Vec::with_capacity(order.len());
        let mut total_w_unique = 0u64;
        let mut total_w_fetched = 0u64;
        let mut total_ext_rd = 0u64;
        let mut total_ext_wr = 0u64;
        let mut total_flops = 0u64;
        let mut total_wmma_ns = 0.0f64;
        let mut global_warnings = Vec::new();

        for &ni in &order {
            let n = &self.nodes[ni];
            let mut w_bytes = 0u64;
            let mut ext_rd = 0u64;
            let mut ext_wr = 0u64;
            let mut l2_rw = 0u64;
            let mut warns = Vec::new();

            let m_eff = node_int(n, "m").filter(|&v| v > 0).unwrap_or(m_rows).max(1) as u64;
            let bm = node_int(n, "bm").filter(|&v| v > 0).map(|v| v as u64).unwrap_or(m_eff);
            let m_tiles = (m_eff + bm - 1) / bm;
            let cluster_m = node_int(n, "cluster_m").unwrap_or(1).max(1) as u64;
            // Hardware cluster multicast merges at most 5 requests per return.
            let eff_mcast = cluster_m.min(5);
            let reread = if matches!(n.prim, Prim::A) && m_tiles > 1 {
                (m_tiles + eff_mcast - 1) / eff_mcast
            } else {
                1
            };

            for e in &self.edges {
                let b = edge_bytes(e, Some(m_rows))?;
                if e.to.iter().any(|t| t == &n.id) {
                    if e.from.is_none() {
                        if is_cold_weight_input(e) {
                            w_bytes += b;
                        } else {
                            ext_rd += b;
                        }
                    } else {
                        match e.store {
                            Store::L2Rw(_) | Store::ClusterMcast(_) | Store::Vgpr | Store::Agpr | Store::Lds(_) => l2_rw += b,
                            Store::Global | Store::GlobalNt => ext_rd += b,
                        }
                    }
                }
                if e.from.as_deref() == Some(n.id.as_str()) {
                    if e.to.is_empty() {
                        ext_wr += b;
                    } else {
                        match e.store {
                            Store::L2Rw(_) | Store::ClusterMcast(_) => {
                                l2_rw += b;
                            }
                            Store::Global | Store::GlobalNt => ext_wr += b,
                            Store::Vgpr | Store::Agpr | Store::Lds(_) => {}
                        }
                    }
                }
            }

            if reread > 1 && w_bytes > 0 {
                let msg = format!(
                    "stage '{}': bm={} < m={} (m_tiles={}, cluster_m={}) causes {}x weight re-read ({:.2} MB -> {:.2} MB)",
                    n.id,
                    bm,
                    m_eff,
                    m_tiles,
                    cluster_m,
                    reread,
                    w_bytes as f64 / 1e6,
                    (w_bytes * reread) as f64 / 1e6
                );
                warns.push(msg.clone());
                global_warnings.push(msg);
            }

            let stage_scratch = (node_int(n, "stage_rw_bytes").unwrap_or(0).max(0) as u64)
                + (node_int(n, "stage_rw_bytes_per_row").unwrap_or(0).max(0) as u64) * m_eff;
            // Scratch occupies one live buffer but contributes both a write and a read.
            live_by_stage.push(stage_scratch);
            l2_rw += 2 * stage_scratch;

            let (flops, wmma_dt) = stage_flops(n, m_rows);
            let peak_flops = if wmma_dt == "bf16" || wmma_dt == "f16" { rates.wmma_bf16_flops } else { rates.wmma_fp8_flops };
            let t_wmma_ns = (flops as f64 / peak_flops) * 1e9;
            let fetched_rd = w_bytes * reread + ext_rd;
            let t_peak_hbm_ns = (fetched_rd as f64 / rates.hbm_peak_read_bps + ext_wr as f64 / rates.hbm_write_bps) * 1e9;

            total_w_unique += w_bytes;
            total_w_fetched += w_bytes * reread;
            total_ext_rd += ext_rd;
            total_ext_wr += ext_wr;
            total_flops += flops;
            total_wmma_ns += t_wmma_ns;

            stages.push(StageRoofline {
                id: n.id.clone(),
                stage: n.stage.clone(),
                weight_bytes: w_bytes,
                weight_reread_factor: reread,
                ext_read_bytes: ext_rd,
                ext_write_bytes: ext_wr,
                l2_rw_bytes: l2_rw,
                flops,
                wmma_dtype: wmma_dt,
                t_peak_hbm_ns,
                t_wmma_ns,
                warnings: warns,
            });
        }

        let stage_map: std::collections::HashMap<&str, usize> = stages.iter().enumerate().map(|(i, s)| (s.id.as_str(), i)).collect();

        // Compute true peak simultaneously-live hot RW L2 bytes across topological stage boundaries
        // (including both live inter-stage edges and intra-stage split-combine scratch buffers).
        let has_stage_scratch = live_by_stage.iter().any(|&bytes| bytes != 0);
        for e in &self.edges {
            if !matches!(e.store, Store::L2Rw(_) | Store::ClusterMcast(_)) || e.to.is_empty() {
                continue;
            }
            let Some(prod_idx) = e.from.as_deref().and_then(|f| stage_map.get(f)).copied() else {
                continue;
            };
            let Some(last_cons) = e.to.iter().filter_map(|t| stage_map.get(t.as_str()).copied()).max() else {
                continue;
            };
            let b = edge_bytes(e, Some(m_rows))?;
            for slot in &mut live_by_stage[prod_idx..=last_cons] {
                *slot += b;
            }
        }
        let peak_hot_rw = live_by_stage.into_iter().max().unwrap_or(0);
        let l2_cap = self.attr_int("l2_cap_bytes").map(|v| v.max(0) as u64).unwrap_or(DEFAULT_L2_RESIDENT_CAP_BYTES);
        let l2_spills = peak_hot_rw > l2_cap;
        if l2_spills {
            global_warnings.push(format!(
                "L2Rw peak live intermediates ({:.2} MiB) exceed L2 cap ({:.2} MiB): mark cold weights global_nt and alias dead intermediate scratch",
                peak_hot_rw as f64 / (1024.0 * 1024.0),
                l2_cap as f64 / (1024.0 * 1024.0)
            ));
        }

        let edge_tier = |e: &Edge| -> SyncTier {
            e.store.sync_tier().unwrap_or_else(|| match e.scope {
                Scope::Wave | Scope::Block => SyncTier::WgBarrier,
                Scope::Grid | Scope::None => SyncTier::FullChipGlobal,
            })
        };

        // A full-grid rendezvous publishes all earlier producers, including
        // edges whose next consumer skips one or more intervening stages.
        let mut first_unpublished = 0;
        let mut sync_windows = Vec::new();
        let mut unhidden_sync_ns = 0.0f64;
        for (i, w) in stages.windows(2).enumerate() {
            let (prev_s, next_s) = (&w[0], &w[1]);
            // Consider ALL edges produced at `<= i` and consumed at `i + 1`, selecting the strongest required sync tier!
            let best = self
                .edges
                .iter()
                .filter(|e| {
                    e.from.as_deref().and_then(|f| stage_map.get(f)).copied().is_some_and(|p| first_unpublished <= p && p <= i)
                        && e.to.iter().any(|t| t == &next_s.id)
                })
                .max_by_key(|e| (edge_tier(e), e.from.as_deref() == Some(prev_s.id.as_str())));
            if let Some(edge) = best {
                let tier = edge_tier(edge);
                if tier == SyncTier::FullChipGlobal {
                    first_unpublished = i + 1;
                }
                let s_ns = rates.sync_cost_ns(tier);
                let hoist = if matches!(tier, SyncTier::HalfChipLocal | SyncTier::FullChipGlobal) {
                    next_s.weight_bytes.min(MAX_SYNC_HOIST_BYTES)
                } else {
                    0
                };
                let inst_pf = if stages.len() >= 4 && matches!(tier, SyncTier::HalfChipLocal | SyncTier::FullChipGlobal) {
                    MAX_INST_PREFETCH_BYTES
                } else {
                    0
                };
                let overlapped_ns = (hoist as f64 / rates.hbm_sol_read_bps) * 1e9;
                unhidden_sync_ns += (s_ns - overlapped_ns).max(0.0);
                sync_windows.push(SyncWindowPlan {
                    from_stage: prev_s.id.clone(),
                    to_stage: next_s.id.clone(),
                    tensor: edge.name.clone(),
                    tier,
                    sync_ns: s_ns,
                    hoisted_weight_bytes: hoist,
                    inst_prefetch_bytes: inst_pf,
                });
            }
        }

        let spill_bytes = if l2_spills { peak_hot_rw - l2_cap } else { 0 };
        let eff_rd = total_w_fetched + total_ext_rd + spill_bytes;
        let eff_wr = total_ext_wr + spill_bytes;
        let t_hbm_peak_ns = (eff_rd as f64 / rates.hbm_peak_read_bps + eff_wr as f64 / rates.hbm_write_bps) * 1e9;
        let wr_sol_ns = (eff_wr as f64 / rates.hbm_write_bps * 1e9).max(if eff_wr > 0 { 1_700.0 } else { 0.0 });
        let sync_total_ns: f64 = sync_windows.iter().map(|w| w.sync_ns).sum();
        let clk_scale = rates.nominal_clk_ghz / rates.eval_clk_ghz.max(0.1);
        let serial_ns: f64 = self
            .nodes
            .iter()
            .map(|n| (node_int(n, "serial_ns").unwrap_or(0).max(0) as f64) * clk_scale)
            .sum();
        let t_sol_calibrated_ns = (eff_rd as f64 / rates.hbm_sol_read_bps) * 1e9 + wr_sol_ns;
        let t_persist_sol_ns = t_sol_calibrated_ns + sync_total_ns + serial_ns;
        let stage_composite_ns: f64 = stages
            .iter()
            .map(|st| {
                let st_rd = st.weight_bytes * st.weight_reread_factor + st.ext_read_bytes;
                let st_hbm = (st_rd as f64 / rates.hbm_sol_read_bps + st.ext_write_bytes as f64 / rates.hbm_write_bps) * 1e9;
                let st_l2 = (st.l2_rw_bytes as f64 / rates.l2_rw_bps) * 1e9;
                st_hbm.max(st.t_wmma_ns).max(st_l2)
            })
            .sum::<f64>()
            + ((spill_bytes as f64 / rates.hbm_sol_read_bps) + (spill_bytes as f64 / rates.hbm_write_bps)) * 1e9
            + sync_total_ns
            + serial_ns;
        let t_freq_aware_sol_ns = t_persist_sol_ns.max(stage_composite_ns);
        let target_90pct_sol_ns = t_sol_calibrated_ns / 0.90;

        Ok(MonoRooflineReport {
            graph_name: self.name.clone(),
            m_rows,
            eval_clk_ghz: rates.eval_clk_ghz,
            wmma_clk_ghz: rates.wmma_clk_ghz,
            nominal_clk_ghz: rates.nominal_clk_ghz,
            stages,
            sync_windows,
            total_weight_bytes_unique: total_w_unique,
            total_weight_bytes_fetched: total_w_fetched,
            total_ext_read_bytes: total_ext_rd,
            total_ext_write_bytes: total_ext_wr,
            peak_hot_rw_l2_bytes: peak_hot_rw,
            has_stage_scratch,
            l2_spills_to_hbm: l2_spills,
            total_flops,
            t_hbm_peak_ns,
            t_sol_calibrated_ns,
            t_persist_sol_ns,
            t_freq_aware_sol_ns,
            t_wmma_ns: total_wmma_ns,
            unhidden_sync_ns,
            target_90pct_sol_ns,
            warnings: global_warnings,
        })
    }
}

impl MonoRooflineReport {
    pub fn text(&self) -> String {
        let clocks = if (self.wmma_clk_ghz - self.eval_clk_ghz).abs() > 1e-6 {
            format!(
                "SCLK = {:.2} GHz, WMMA = {:.2} GHz / nominal {:.2} GHz",
                self.eval_clk_ghz, self.wmma_clk_ghz, self.nominal_clk_ghz
            )
        } else {
            format!("SCLK = {:.2} / {:.2} GHz", self.eval_clk_ghz, self.nominal_clk_ghz)
        };
        let mut s = format!("=== Mono Roofline Report: {} (M = {} rows, {clocks}) ===\n", self.graph_name, self.m_rows);
        s.push_str(&format!(
            "  weights (unique / fetched): {:.2} MB / {:.2} MB (reread ratio {:.2}x)\n",
            self.total_weight_bytes_unique as f64 / 1e6,
            self.total_weight_bytes_fetched as f64 / 1e6,
            if self.total_weight_bytes_unique > 0 {
                self.total_weight_bytes_fetched as f64 / self.total_weight_bytes_unique as f64
            } else {
                1.0
            }
        ));
        s.push_str(&format!(
            "  external HBM read / write : {:.2} MB / {:.2} MB\n",
            self.total_ext_read_bytes as f64 / 1e6,
            self.total_ext_write_bytes as f64 / 1e6
        ));
        let live_label = if self.has_stage_scratch {
            "live RW L2 (edges + stage scratch)"
        } else {
            "live RW edges (excl. stage scratch)"
        };
        s.push_str(&format!(
            "  {live_label}: {:.2} MiB (spills_to_hbm = {})\n",
            self.peak_hot_rw_l2_bytes as f64 / (1024.0 * 1024.0),
            self.l2_spills_to_hbm
        ));
        s.push_str(&format!(
            "  total matrix FLOPs        : {:.2} GFLOPs (T_wmma = {:.2} us @ {:.2} GHz)\n",
            self.total_flops as f64 / 1e9,
            self.t_wmma_ns / 1e3,
            self.wmma_clk_ghz
        ));
        s.push_str(&format!(
            "  asymptotic HBM floor      : {:.2} us (@ 19.39 TB/s)\n",
            self.t_hbm_peak_ns / 1e3
        ));
        s.push_str(&format!(
            "  estimated kloop SOL       : {:.2} us (persist = {:.2} us, freq-aware = {:.2} us @ SCLK {:.2} GHz; 90% kloop <= {:.2} us, unhidden sync = {:.2} us)\n",
            self.t_sol_calibrated_ns / 1e3,
            self.t_persist_sol_ns / 1e3,
            self.t_freq_aware_sol_ns / 1e3,
            self.eval_clk_ghz,
            self.target_90pct_sol_ns / 1e3,
            self.unhidden_sync_ns / 1e3
        ));
        s.push_str("  stages:\n");
        for st in &self.stages {
            s.push_str(&format!(
                "    - {:16} [{}] w={:6.2} MB ({}x) ext_rd={:5.2} MB ext_wr={:4.2} MB l2_rw={:5.2} MB flops={:5.2} GF peak_hbm={:5.2} us wmma={:4.2} us\n",
                st.id,
                st.stage,
                st.weight_bytes as f64 / 1e6,
                st.weight_reread_factor,
                st.ext_read_bytes as f64 / 1e6,
                st.ext_write_bytes as f64 / 1e6,
                st.l2_rw_bytes as f64 / 1e6,
                st.flops as f64 / 1e9,
                st.t_peak_hbm_ns / 1e3,
                st.t_wmma_ns / 1e3
            ));
        }
        if !self.sync_windows.is_empty() {
            s.push_str("  sync & prologue hoist plan:\n");
            for sw in &self.sync_windows {
                s.push_str(&format!(
                    "    - {} -> {} ({}) : tier={} ({:.0} ns), hoist_weights={:.2} MiB, inst_prefetch={} KiB\n",
                    sw.from_stage,
                    sw.to_stage,
                    sw.tensor,
                    sw.tier.name(),
                    sw.sync_ns,
                    sw.hoisted_weight_bytes as f64 / (1024.0 * 1024.0),
                    sw.inst_prefetch_bytes / 1024
                ));
            }
        }
        for w in &self.warnings {
            s.push_str(&format!("  WARN: {w}\n"));
        }
        s
    }
}

/// Emits a `kloop.intake_contract/1`-compatible JSON summary for `buckets` (`(m_rows, weight)` pairs, e.g. `[(36, 0.25), (72, 0.45), (96, 0.30)]`).
/// Keeps the mixed calibration baseline (WMMA at 2.17 GHz, L2 and synchronization at 2.40 GHz).
pub fn emit_kloop_contract_json(g: &Graph, buckets: &[(i64, f64)], min_sol_fraction: f64) -> Result<String, String> {
    emit_kloop_contract_json_with_rates(g, buckets, min_sol_fraction, HwRates::gfx1250_calibrated())
}

/// Frequency-aware variant of [`emit_kloop_contract_json`] evaluated at shader clock `f_clk_ghz`.
pub fn emit_kloop_contract_json_at_clk(g: &Graph, buckets: &[(i64, f64)], min_sol_fraction: f64, f_clk_ghz: f64) -> Result<String, String> {
    let rates = HwRates::gfx1250_calibrated().at_clock_ghz(f_clk_ghz);
    emit_kloop_contract_json_with_rates(g, buckets, min_sol_fraction, rates)
}

fn emit_kloop_contract_json_with_rates(g: &Graph, buckets: &[(i64, f64)], min_sol_fraction: f64, rates: HwRates) -> Result<String, String> {
    let mut b_entries = Vec::with_capacity(buckets.len());
    for &(m, weight) in buckets {
        let rep = g.evaluate_mono_roofline(Some(m), rates)?;
        let bytes_read = rep.total_weight_bytes_unique + rep.total_ext_read_bytes;
        let bytes_written = rep.total_ext_write_bytes;
        b_entries.push(format!(
            "    {{\"name\": \"m{m}\", \"m\": {m}, \"weight\": {weight:.4}, \"bytes_read\": {bytes_read}, \"bytes_written\": {bytes_written}, \"flops\": {}, \"bound\": \"memory\", \"est_sol_us\": {:.2}, \"persist_sol_us\": {:.2}, \"freq_sol_us\": {:.2}, \"target_90pct_us\": {:.2}}}",
            rep.total_flops,
            rep.t_sol_calibrated_ns / 1e3,
            rep.t_persist_sol_ns / 1e3,
            rep.t_freq_aware_sol_ns / 1e3,
            rep.target_90pct_sol_ns / 1e3
        ));
    }
    Ok(format!(
        "{{\n  \"schema\": \"kloop.intake_contract/1\",\n  \"op\": {:?},\n  \"kind\": \"fusion\",\n  \"target_gfx\": \"gfx1250\",\n  \"nominal_clk_ghz\": {:.2},\n  \"eval_clk_ghz\": {:.2},\n  \"wmma_clk_ghz\": {:.2},\n  \"min_sol_fraction\": {min_sol_fraction:.2},\n  \"buckets\": [\n{}\n  ]\n}}\n",
        g.name,
        rates.nominal_clk_ghz,
        rates.eval_clk_ghz,
        rates.wmma_clk_ghz,
        b_entries.join(",\n")
    ))
}
