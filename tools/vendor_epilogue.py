#!/usr/bin/env python3
"""The code after the K loop of a gfx1250 GEMM listing (llvm-objdump -d): mnemonic histogram, the cvt / ds_store / tensor-store pattern, the LDS store offsets and the VALU used for addressing.
Counts and classes only (mnemonics, offsets, register numbers; no operand text of the listing is printed). usage: vendor_epilogue.py LISTING [minwmma]"""
import re
import sys
from collections import Counter

path = sys.argv[1]
minw = int(sys.argv[2]) if len(sys.argv) > 2 else 100
ins = []
labels = {}
for ln in open(path, errors='replace'):
    ln = ln.rstrip('\n')
    ml = re.match(r'^[0-9A-Fa-f]+ <([^>]+)>:', ln)
    if ml:
        labels[ml.group(1)] = len(ins)
        continue
    m = re.match(r'^\t([a-z_.][a-z_0-9.]*)\s*(.*?)\s*(//\s*([0-9A-Fa-f]{12}):\s*(.*))?$', ln)
    if m:
        ins.append((m.group(1), m.group(2), int(m.group(4), 16) if m.group(4) else None, m.group(5) or ''))
addr = {a: i for i, (_, _, a, _) in enumerate(ins) if a is not None}
loops = []
for i, (mn, op, a, _) in enumerate(ins):
    if mn.startswith('s_cbranch') or mn.startswith('s_branch'):
        lab = op.split()[0] if op else ''
        if lab in labels:
            if labels[lab] < i:
                loops.append((labels[lab], i))
            continue
        try:
            v = int(op.split()[0], 0)
        except Exception:
            continue
        if v >= 0x8000:
            v -= 0x10000
        t = a + 4 + v * 4 if a is not None else None
        if t in addr and addr[t] < i:
            loops.append((addr[t], i))


def nw(l):
    return sum(1 for k in range(l[0], l[1] + 1) if ins[k][0].startswith('v_wmma') and not ins[k][0].startswith('v_wmma_ld'))


cand = [l for l in loops if nw(l) >= minw]
tg, br = min(cand, key=lambda l: l[1] - l[0])
post = ins[br + 1:]
print(f'instructions after the K loop: {len(post)}')
h = Counter(mn for mn, _, _, _ in post)
print('mnemonic histogram (top 28):', dict(h.most_common(28)))
# the span from the first cvt to the last ds_store / tensor op
idx = [i for i, (mn, _, _, _) in enumerate(post) if mn.startswith('v_cvt') or mn.startswith('ds_store') or mn.startswith('tensor_store') or mn.startswith('.long')]
print('first / last cvt-or-store-or-tensor instruction at', idx[0], '/', idx[-1], 'of', len(post))
# run-length pattern of the classes in that span
def tok(mn, raw):
    if mn.startswith('v_cvt'):
        return 'C'
    if mn.startswith('ds_store'):
        return 'Z' + mn.split('_')[-1]
    if mn.startswith('tensor_store'):
        return 'TS'
    if mn.startswith('.long') or mn.startswith('tensor_'):
        return 'T?' + (raw.split()[0][:4] if raw else '')
    if mn.startswith('s_wait'):
        return 'w'
    if mn.startswith('s_barrier'):
        return 'B'
    if mn.startswith('s_set_vgpr_msb'):
        return 'm'
    if mn.startswith('v_'):
        return 'v'
    if mn.startswith('s_'):
        return 's'
    return '?'
seq = [tok(mn, raw) for mn, _, _, raw in post[idx[0]:idx[-1] + 1]]
seq = [t for t in seq if t not in ('m',)]
out = []
for t in seq:
    if out and out[-1][0] == t:
        out[-1][1] += 1
    else:
        out.append([t, 1])
s = ' '.join(f'{t}x{n}' if n > 1 else t for t, n in out)
print('pattern (C cvt, Zb128 ds_store, v other VALU, s SALU, w wait, B barrier, TS tensor store, T? raw tensor word):')
print(s if len(s) < 2600 else s[:2600] + ' ...')
# the stores
stores = [(mn, op) for mn, op, _, _ in post if mn.startswith('ds_store')]
offs = []
areg = Counter()
for mn, op in stores:
    m = re.search(r'offset:(\d+)', op)
    offs.append(int(m.group(1)) if m else 0)
    r = re.match(r'\s*v(\d+)|\s*v\[(\d+)', op)
    if r:
        areg[int(r.group(1) or r.group(2))] += 1
print(f'ds_store: {len(stores)} ({dict(Counter(m for m, _ in stores))}); distinct address registers {len(areg)} ({dict(areg)}); offsets: {len(set(offs))} distinct, min {min(offs)}, max {max(offs)}')
so = sorted(set(offs))
print('offset list:', so if len(so) <= 80 else so[:80])
print('offset strides:', dict(Counter(b - a for a, b in zip(so, so[1:])).most_common(6)))
# the VALU between the loop end and the first cvt: what computes the addresses
pre = post[:idx[0]]
print('before the first cvt:', len(pre), 'instructions; mnemonics:', dict(Counter(mn for mn, _, _, _ in pre).most_common(22)))
# cvt forms
cv = Counter(mn for mn, _, _, _ in post if mn.startswith('v_cvt'))
print('cvt forms:', dict(cv))
vv = Counter(mn for mn, _, _, _ in post[idx[0]:idx[-1] + 1] if mn.startswith('v_') and not mn.startswith('v_cvt'))
print('other VALU between the first cvt and the last store:', dict(vv.most_common(20)))
# raw tensor words
tw = [(raw.split() if raw else []) for mn, op, _, raw in post if mn.startswith('.long') or mn.startswith('tensor_')]
print('tensor / raw-word instructions after the loop:', len(tw), '| first dword of each (class):', dict(Counter(w[0][:6] if w else '?' for w in tw).most_common(6)))
