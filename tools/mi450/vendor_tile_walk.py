#!/usr/bin/env python3
"""Reference model of a banded persistent tile walk for a 4 x 4-cluster 256 x 256-tile GEMM (the order the vendor's gfx1250 ps kernel uses,
reconstructed from its prologue / tile bookkeeping): cluster tiles of (4 * 256)^2 outputs, column bands of 2^lgx cluster tiles, row-major
inside a band, band after band; every cluster starts at its linear id and advances by the number of clusters.

usage: vendor_tile_walk.py M N [clusters_x clusters_y] [--wg X Y]   (default 4 x 4 clusters = 256 workgroups)"""
import sys

def walk(M, N, gx=4, gy=4, cd=4):
    lgx, lgy = gx.bit_length() - 1, gy.bit_length() - 1
    rows, cols = -(-M // (256 * cd)), -(-N // (256 * cd))
    full = (cols >> lgx) << lgx
    rem = cols - full
    total = rows * cols
    out = {}
    for cy in range(gy):
        for cx in range(gx):
            t = (cy << lgx) + cx
            seq = []
            while t < total:
                if t < full * rows:
                    q = t >> lgx
                    g, r = divmod(q, rows)
                    crow, ccol = r, (g << lgx) + (t & ((1 << lgx) - 1))
                else:
                    u = t - full * rows
                    crow, ccol = divmod(u, rem)
                    ccol += full
                seq.append((crow, ccol))
                t += 1 << (lgx + lgy)
            out[(cx, cy)] = seq
    return out, rows, cols

def main():
    argv = sys.argv[1:]
    if '--wg' in argv:
        k = argv.index('--wg'); argv = argv[:k] + argv[k + 3:]
    a = argv
    M, N = int(a[0]), int(a[1])
    gx, gy = (int(a[2]), int(a[3])) if len(a) >= 4 else (4, 4)
    w, rows, cols = walk(M, N, gx, gy)
    print(f"M={M} N={N}: cluster tiles {rows} x {cols}, {gx * gy} clusters, iterations {max(len(s) for s in w.values())}")
    its = max(len(s) for s in w.values())
    for i in range(its):
        cells = sorted(s[i] for s in w.values() if i < len(s))
        rs = sorted(set(c[0] for c in cells)); cs = sorted(set(c[1] for c in cells))
        print(f"  iter {i}: cluster rows {rs} x cluster cols {cs} -> output rows {rs[0] * 1024}..{(rs[-1] + 1) * 1024 - 1}, cols {cs[0] * 1024}..{(cs[-1] + 1) * 1024 - 1}")
    if '--wg' in sys.argv:
        i = sys.argv.index('--wg'); wx, wy = int(sys.argv[i + 1]), int(sys.argv[i + 2])
        cx, cy, px, py = wx // 4, wy // 4, wx % 4, wy % 4
        print(f"  WG ({wx},{wy}) = cluster ({cx},{cy}) position ({px},{py}): tiles (row, col) = " + ', '.join(f"({r * 4 + py},{c * 4 + px})" for r, c in w[(cx, cy)]))

if __name__ == '__main__':
    main()
