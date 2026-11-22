#!/usr/bin/env python3
"""Structure of the hot loop of an llvm-objdump listing (counts only): the order of WMMAs / LDS loads / waits / barriers / tensor operations
between the synchronisation points. usage: vendor_struct.py LISTING [objdump|own]"""
import re
import sys
from collections import Counter

path = sys.argv[1]
fmt = sys.argv[2] if len(sys.argv) > 2 else 'objdump'
ins = []
labels = {}
for ln in open(path, errors='replace'):
    ln = ln.rstrip('\n')
    if fmt == 'objdump':
        m = re.match(r'^\t([a-z_.][a-z_0-9.]*)\s*([^/]*?)\s*(//\s*([0-9A-Fa-f]{12}):.*)?$', ln)
        if not m:
            continue
        ins.append((m.group(1), m.group(2), int(m.group(4), 16) if m.group(4) else None))
    else:
        s = ln.strip()
        if s.endswith(':') and not s.startswith('.'):
            labels[s[:-1]] = len(ins)
            continue
        if not s or s.startswith(('.', ';', '#')):
            continue
        p = s.split(None, 1)
        ins.append((p[0], p[1] if len(p) > 1 else '', None))
addr = {a: i for i, (_, _, a) in enumerate(ins) if a is not None}
loops = []
for i, (mn, op, a) in enumerate(ins):
    if mn.startswith('s_cbranch') or mn.startswith('s_branch'):
        if fmt == 'own':
            lab = op.split()[0] if op else ''
            if lab in labels and labels[lab] < i:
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
cand = [l for l in loops if nw(l) >= 200]
tg, br = min(cand, key=lambda l: l[1] - l[0])
print(f'loop [{tg}..{br}] {br - tg + 1} instructions, {nw((tg, br))} WMMAs')
tok = []
for mn, op, a in ins[tg:br + 1]:
    if mn.startswith('v_wmma') and not mn.startswith('v_wmma_ld'):
        tok.append('W')
    elif mn.startswith('v_wmma_ld'):
        tok.append('l')
    elif mn.startswith('ds_load'):
        tok.append('L')
    elif mn.startswith('ds_store'):
        tok.append('Z')
    elif mn == 's_barrier_wait':
        tok.append('B')
    elif mn.startswith('s_barrier_signal'):
        tok.append('S')
    elif mn == 's_wait_tensorcnt':
        tok.append('C' + op.split()[0].replace('0x', ''))
    elif mn == 's_wait_dscnt':
        tok.append('D')
    elif mn.startswith('.long') and op.split()[0].lower().startswith('0xd03'):
        tok.append('T')
    elif mn.startswith('tensor_load'):
        tok.append('T')
    elif mn.startswith('tensor_store'):
        tok.append('Y')
    elif mn == 's_set_vgpr_msb':
        tok.append('m')
# compress: runs of the same token (ignore l, m inside to keep it readable: keep only W L D B S C T)
keep = [t for t in tok if t[0] in 'WLDBSCTYZ']
out = []
for t in keep:
    if out and out[-1][0] == t:
        out[-1][1] += 1
    else:
        out.append([t, 1])
print(' '.join(f'{t}x{n}' if n > 1 else t for t, n in out))
c = Counter(t[0] for t in keep)
print('totals:', dict(c))
# WMMAs between consecutive barrier waits
pos = [i for i, t in enumerate(keep) if t == 'B']
gaps = [sum(1 for t in keep[a:b] if t == 'W') for a, b in zip(pos, pos[1:])]
print('barrier waits:', len(pos), ' WMMAs between consecutive barrier waits:', gaps)
tpos = [i for i, t in enumerate(keep) if t == 'T']
print('tensor ops:', len(tpos), ' WMMAs between them:', [sum(1 for t in keep[a:b] if t == 'W') for a, b in zip(tpos, tpos[1:])])
# prologue: tensor ops before the first WMMA of the whole kernel
first_w = next(i for i, (mn, _, _) in enumerate(ins) if mn.startswith('v_wmma') and not mn.startswith('v_wmma_ld'))
pt = sum(1 for mn, op, _ in ins[:first_w] if (mn.startswith('.long') and op.split()[0].lower().startswith('0xd03')) or mn.startswith('tensor_load'))
print(f'tensor ops before the first WMMA of the kernel: {pt}; instructions before it: {first_w}')
