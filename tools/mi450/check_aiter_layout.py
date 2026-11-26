"""Check-only probe: do the own host's device operand images (DUMP_LAYOUT=<prefix>) equal aiter's public preshuffle layouts?

usage: check_aiter_layout.py <prefix> M N K
Reference (public ROCm/aiter, aiter/ops/shuffle.py):
  shuffle_weight_f4(x [rows][K/2]) = x.view(rows/16, 16, kp/16, 16).permute(0, 2, 1, 3)   (16 x 16-byte tiles, no row exchange)
  shuffle_scale_f4(s [rows][K/32], MXFP4) = 32-row x 4-column tiles, [rows/32][cols/4][32][4]  (rows, cols already multiples here)
Prints, per operand, whether the device image equals row-major, the aiter tile layout or neither. aiter's BpreShuffle contract =
A row-major, SA scale-shuffled, B tiled, SB scale-shuffled; ABpreShuffle = the same with A tiled."""
import sys
import numpy as np

pre, M, N, K = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
rd = lambda n: np.fromfile(f'{pre}.{n}', dtype=np.uint8)
kp = K // 2


def tile16(x, rows):
    return x.reshape(rows // 16, 16, kp // 16, 16).transpose(0, 2, 1, 3).reshape(-1)


def shuf_scale(s, rows, cols):
    return s.reshape(rows // 32, 32, cols // 4, 4).transpose(0, 2, 1, 3).reshape(-1)


res = {}
for nm, rows, kind in (('A', M, 'data'), ('B', N, 'data'), ('SA', M, 'scale'), ('SB', N, 'scale')):
    rm, dev = rd(f'{nm}.rm'), rd(f'{nm}.dev')
    if kind == 'data':
        cand = {'row-major': rm, 'aiter shuffle_weight_f4': tile16(rm, rows)}
    else:
        cand = {'row-major': rm, 'aiter shuffle_scale_f4': shuf_scale(rm, rows, K // 32)}
    hit = [k for k, v in cand.items() if v.size == dev.size and np.array_equal(v, dev)]
    res[nm] = hit[0] if hit else 'NEITHER (own layout)'
    print(f'{nm:2s}: {res[nm]}')
bp = res['A'] == 'row-major' and res['B'].startswith('aiter') and res['SA'].startswith('aiter') and res['SB'].startswith('aiter')
abp = res['A'].startswith('aiter') and res['B'].startswith('aiter') and res['SA'].startswith('aiter') and res['SB'].startswith('aiter')
print('contract:', 'aiter BpreShuffle' if bp else 'aiter ABpreShuffle' if abp else 'NOT an aiter contract')
