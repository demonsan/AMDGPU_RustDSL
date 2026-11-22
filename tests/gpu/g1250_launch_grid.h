// The launch-grid contract of the gfx1250 GEMM kernels, checked in EVERY host right before a launch. Pure logic (no HIP): the same function lives in
// crates/amdgpu-kernels/src/probes/g1250_launch_grid.rs; both are tested against tests/gpu/launch_grid_vectors.txt.
//
// Why it exists: a persistent cluster kernel launched with a grid its tile loop does not expect (workgroups of a cluster running different tile counts, or a missing cluster)
// leaves a cluster barrier waiting for workgroups that never arrive: a hang. The kernel declares its kind in the code object (`.amdc_persistent_grid`: 1 = persistent cluster,
// 2 = persistent without cluster, absent = not persistent) and the host refuses any other grid.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unistd.h>

// kind: 0 = not persistent (grid = tile grid), 1 = persistent cluster, 2 = persistent without cluster; smoke: the host's first (one cluster / one tile column group) launch.
// tx, ty: the tile grid (N / BN, M / BM); gx, gy: the launch grid; cx, cy: the cluster of the launch (1, 1 = none). Returns nullptr when the grid is legal, else the reason.
static inline const char* g1250_grid_error(int kind, bool smoke, long gx, long gy, long tx, long ty, long cx, long cy) {
    if (cx < 1 || cy < 1 || tx < 1 || ty < 1 || gx < 1 || gy < 1) return "a grid / tile / cluster dimension is not positive";
    if (kind == 0) {
        if (smoke) return ((gx == cx && gy == cy) || (gx == 1 && gy == 1)) && tx % cx == 0 && ty % cy == 0 ? nullptr : "smoke launch of a non-persistent kernel: one cluster (or one workgroup) of a tile grid that divides by the cluster";
        if (gx != tx || gy != ty) return "a non-persistent kernel needs the grid (N / BN, M / BM)";
        if (tx % cx || ty % cy) return "the tile grid must divide by the cluster";
        return nullptr;
    }
    if (kind == 1) {
        if (cx * cy <= 1) return "a persistent cluster kernel launched without a cluster";
        if (tx % cx) return "persistent cluster: the tile columns must divide by the cluster columns";
        if (gx != tx) return "persistent cluster: gridDim.x must be the tile columns (N / BN)";
        if (gy % cy) return "persistent cluster: GYS (gridDim.y) must be a multiple of the cluster rows";
        if (ty % gy) return "persistent cluster: GYS must divide the tile rows (every workgroup of a cluster runs the same number of tiles)";
        if (smoke && gy != cy) return "persistent cluster: the smoke launch is one cluster row group (gridDim.y = cluster rows)";
        return nullptr;
    }
    if (kind == 2) {
        if (cx * cy > 1) return "a persistent kernel without cluster launched with a cluster";
        if ((tx & (tx - 1)) != 0) return "persistent: the tile columns (N / BN) must be a power of two";
        if (gy != 1) return "persistent: gridDim.y must be 1";
        if (gx % tx) return "persistent: the workgroup count must be a multiple of the tile columns";
        if (smoke) return gx == tx ? nullptr : "persistent: the smoke launch is one workgroup per tile column";
        if (gx > tx * ty) return "persistent: more workgroups than tiles";
        return nullptr;
    }
    return "unknown persistent-grid kind";
}

// the kernel's declared kind (g1250_co_meta.h reads `.amdc_persistent_grid`); refuses and exits (code 2) when the grid is illegal
static inline void g1250_grid_refuse_if(int kind, bool smoke, long gx, long gy, long tx, long ty, long cx, long cy, const char* kname) {
    const char* e = g1250_grid_error(kind, smoke, gx, gy, tx, ty, cx, cy);
    if (!e) return;
    fprintf(stderr, "LAUNCH-REFUSED: kernel %s (persistent-grid kind %d): %s (grid %ld x %ld, tiles %ld x %ld, cluster %ld x %ld%s; no kernel was launched)\n", kname, kind, e, gx, gy, tx, ty, cx, cy, smoke ? ", smoke launch" : "");
    _exit(2);
}
