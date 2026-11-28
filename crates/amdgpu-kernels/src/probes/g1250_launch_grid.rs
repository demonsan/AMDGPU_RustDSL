//! The launch-grid contract of the gfx1250 GEMM kernels (the CPU-testable twin of `tests/gpu/g1250_launch_grid.h`; both implement the same function and are tested against
//! `tests/gpu/launch_grid_vectors.txt`). A persistent cluster kernel launched with a grid its tile loop does not expect leaves a cluster barrier waiting for workgroups that never
//! arrive; the kernel declares its kind in the code object (`.amdc_persistent_grid`: 1 persistent cluster, 2 persistent without cluster, absent = not persistent) and every host
//! refuses any other grid right before the launch.

/// `kind`: 0 not persistent (grid = tile grid), 1 persistent cluster (TX, GYS grid), 2 persistent without cluster; `smoke`: the host's first (one cluster / one tile column group) launch;
/// (tx, ty) the tile grid, (gx, gy) the launch grid, (cx, cy) the launch's cluster (1, 1 = none). `Ok` when the grid is legal, else the reason.
pub fn grid_error(kind: i32, smoke: bool, gx: i64, gy: i64, tx: i64, ty: i64, cx: i64, cy: i64) -> Result<(), &'static str> {
    if cx < 1 || cy < 1 || tx < 1 || ty < 1 || gx < 1 || gy < 1 {
        return Err("a grid / tile / cluster dimension is not positive");
    }
    match kind {
        0 => {
            if smoke {
                return if ((gx == cx && gy == cy) || (gx == 1 && gy == 1)) && tx % cx == 0 && ty % cy == 0 { Ok(()) } else { Err("smoke launch of a non-persistent kernel: one cluster (or one workgroup) of a tile grid that divides by the cluster") };
            }
            if gx != tx || gy != ty {
                return Err("a non-persistent kernel needs the grid (N / BN, M / BM)");
            }
            if tx % cx != 0 || ty % cy != 0 {
                return Err("the tile grid must divide by the cluster");
            }
            Ok(())
        }
        1 => {
            if cx * cy <= 1 {
                return Err("a persistent cluster kernel launched without a cluster");
            }
            if tx % cx != 0 {
                return Err("persistent cluster: the tile columns must divide by the cluster columns");
            }
            if gx != tx {
                return Err("persistent cluster: gridDim.x must be the tile columns (N / BN)");
            }
            if gy % cy != 0 {
                return Err("persistent cluster: GYS (gridDim.y) must be a multiple of the cluster rows");
            }
            if ty % gy != 0 {
                return Err("persistent cluster: GYS must divide the tile rows (every workgroup of a cluster runs the same number of tiles)");
            }
            if smoke && gy != cy {
                return Err("persistent cluster: the smoke launch is one cluster row group (gridDim.y = cluster rows)");
            }
            Ok(())
        }
        2 => {
            if cx * cy > 1 {
                return Err("a persistent kernel without cluster launched with a cluster");
            }
            if tx & (tx - 1) != 0 {
                return Err("persistent: the tile columns (N / BN) must be a power of two");
            }
            if gy != 1 {
                return Err("persistent: gridDim.y must be 1");
            }
            if gx % tx != 0 {
                return Err("persistent: the workgroup count must be a multiple of the tile columns");
            }
            if smoke {
                return if gx == tx { Ok(()) } else { Err("persistent: the smoke launch is one workgroup per tile column") };
            }
            if gx > tx * ty {
                return Err("persistent: more workgroups than tiles");
            }
            Ok(())
        }
        _ => Err("unknown persistent-grid kind"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const VECTORS: &str = include_str!("../../../../tests/gpu/launch_grid_vectors.txt");

    #[test]
    fn the_shared_vectors_hold() {
        let mut n = 0;
        for (ln, line) in VECTORS.lines().enumerate() {
            let l = line.trim();
            if l.is_empty() || l.starts_with('#') {
                continue;
            }
            let f: Vec<&str> = l.split_whitespace().collect();
            assert_eq!(f.len(), 9, "line {}: {l}", ln + 1);
            let v: Vec<i64> = f[..8].iter().map(|x| x.parse().expect("number")).collect();
            let got = grid_error(v[0] as i32, v[1] == 1, v[2], v[3], v[4], v[5], v[6], v[7]);
            let want_ok = f[8] == "ok";
            assert_eq!(got.is_ok(), want_ok, "line {}: {l} -> {got:?}", ln + 1);
            n += 1;
        }
        assert!(n >= 30, "the vector file was read ({n} vectors)");
    }

    #[test]
    fn the_skinny_dispatch_choices_are_legal_launches() {
        use crate::probes::g1250_gemm_dispatch::{choose_skinny, skinny_m_pad};
        for &(n, k) in &[(7168i64, 2048i64), (2112, 7168), (24576, 1536), (32768, 512), (7168, 16384), (4096, 7168), (7168, 18432), (4096, 4096), (8192, 8192), (16384, 16384)] {
            for &m in &[1i64, 16, 64, 128] {
                if let Some(c) = choose_skinny(m, n, k) {
                    let (bm, bn) = (c.block.0 as i64, c.block.1 as i64);
                    assert!(grid_error(0, false, n / bn, skinny_m_pad(m) / bm, n / bn, skinny_m_pad(m) / bm, 1, 1).is_ok(), "{m} {n} {k}");
                }
            }
        }
    }

    #[test]
    fn the_shipped_dispatch_choices_are_legal_launches() {
        // every kernel of the dispatch module on its documented host options launches a legal grid (default PERSIST = min(256, tiles) for the persistent ones)
        use crate::probes::g1250_gemm_dispatch::{choose, choose_bf16_ab_shuffled, choose_bf16_aiter_b_shuffled, choose_bf16_shuffled, choose_shuffled};
        for &(m, n, k) in &[(2048i64, 2048i64, 2048i64), (4096, 2048, 2048), (3072, 3072, 4096), (4096, 4096, 1024), (4096, 4096, 4096), (8192, 8192, 2048), (8192, 8192, 8192), (12288, 8192, 4096), (16384, 16384, 4096), (5120, 5120, 2048)] {
            for c in [choose(m, n, k), choose_shuffled(m, n, k), choose_bf16_shuffled(m, n, k), choose_bf16_ab_shuffled(m, n, k), choose_bf16_aiter_b_shuffled(m, n, k)].into_iter().flatten() {
                let (bm, bn) = (c.block.0 as i64, c.block.1 as i64);
                let (tx, ty) = (n / bn, m / bm);
                let (cx, cy) = c.cluster.map(|(x, y)| (x as i64, y as i64)).unwrap_or((1, 1));
                if c.persistent {
                    let persist = if tx * ty < 256 { tx * ty } else { 256 };
                    if cx * cy > 1 {
                        let gy = persist / tx;
                        assert!(grid_error(1, false, tx, gy, tx, ty, cx, cy).is_ok(), "{} {m}x{n}x{k}: GYS {gy}", c.kernel);
                    } else {
                        assert!(grid_error(2, false, persist, 1, tx, ty, 1, 1).is_ok(), "{} {m}x{n}x{k}", c.kernel);
                    }
                } else {
                    assert!(grid_error(0, false, tx, ty, tx, ty, cx, cy).is_ok(), "{} {m}x{n}x{k}", c.kernel);
                }
            }
        }
    }
}