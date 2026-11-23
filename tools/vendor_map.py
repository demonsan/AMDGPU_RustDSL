#!/usr/bin/env python3
"""Structure map of the hot loop of a gfx1250 GEMM listing (llvm-objdump -d, or our own .s): counts and classes only (no instruction text is printed).
usage: vendor_map.py LISTING [objdump|own]
Prints: kernel totals by class; the largest WMMA loop (the K loop): per-iteration WMMA count, accumulator / fragment / scale register layout (distinct sets, contiguous
ranges), LDS read pattern (width, address registers, offsets), tensor operations, waits, barriers, VGPR-MSB switches, and the interleave of loads between WMMA groups."""
import re
import sys
from collections import Counter, defaultdict

path = sys.argv[1]
fmt = sys.argv[2] if len(sys.argv) > 2 else 'objdump'
ins = []
labels = {}
for ln in open(path, errors='replace'):
    ln = ln.rstrip('\n')
    if fmt == 'objdump':
        ml = re.match(r'^[0-9A-Fa-f]+ <([^>]+)>:', ln)
        if ml:
            labels[ml.group(1)] = len(ins)
            continue
        m = re.match(r'^\t([a-z_.][a-z_0-9.]*)\s*(.*?)\s*(//\s*([0-9A-Fa-f]{12}):.*)?$', ln)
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


def is_wmma(mn):
    return mn.startswith('v_wmma') and not mn.startswith('v_wmma_ld')


def cls(mn):
    if is_wmma(mn):
        return 'wmma'
    if mn.startswith('ds_load') or mn.startswith('ds_read'):
        return 'ds_load'
    if mn.startswith('ds_store') or mn.startswith('ds_write'):
        return 'ds_store'
    if mn.startswith('tensor_load') or (mn.startswith('.long')):
        return 'tensor_load'
    if mn.startswith('tensor_store'):
        return 'tensor_store'
    if mn.startswith('global_store') or mn.startswith('buffer_store'):
        return 'global_store'
    if mn.startswith('global_load') or mn.startswith('buffer_load'):
        return 'global_load'
    if mn.startswith('s_wait'):
        return 'wait'
    if mn.startswith('s_barrier'):
        return 'barrier'
    if mn.startswith('s_set_vgpr_msb'):
        return 'msb'
    if mn.startswith('s_cbranch') or mn.startswith('s_branch'):
        return 'branch'
    if mn.startswith('v_wmma_ld'):
        return 'wmma_ld_scale'
    if mn.startswith('v_cvt'):
        return 'cvt'
    if mn.startswith('v_'):
        return 'valu'
    if mn.startswith('s_'):
        return 'salu'
    return 'other'


tot = Counter(cls(m) for m, _, _ in ins)
print('kernel instructions:', len(ins), dict(sorted(tot.items())))
maxv = 0
for mn, op, _ in ins:
    pass
print('highest VGPR index referenced (physical, msb-resolved): see per-loop layout below')

loops = []
for i, (mn, op, a) in enumerate(ins):
    if mn.startswith('s_cbranch') or mn.startswith('s_branch'):
        if fmt == 'own':
            lab = op.split()[0] if op else ''
            if lab in labels and labels[lab] < i:
                loops.append((labels[lab], i))
            continue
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
    return sum(1 for k in range(l[0], l[1] + 1) if is_wmma(ins[k][0]))


minw = int(sys.argv[3]) if len(sys.argv) > 3 else 100
cand = [l for l in loops if nw(l) >= minw]
tg, br = min(cand, key=lambda l: l[1] - l[0])
body = ins[tg:br + 1]
print(f'K loop: instructions [{tg}..{br}] = {len(body)}, WMMAs {nw((tg, br))}; before the loop {tg} instructions, after {len(ins) - br - 1}')
bt = Counter(cls(m) for m, _, _ in body)
print('loop classes:', dict(sorted(bt.items())))
pre = Counter(cls(m) for m, _, _ in ins[:tg])
post = Counter(cls(m) for m, _, _ in ins[br + 1:])
print('before-loop classes:', dict(sorted(pre.items())))
print('after-loop classes:', dict(sorted(post.items())))


def regs(op):
    """the vector registers of an operand list as PHYSICAL ranges (objdump annotates the s_set_vgpr_msb-resolved range in a comment after each logical one)"""
    out = []
    for m in re.finditer(r'\bv\[(\d+):(\d+)\](?:\s*/\*v\[(\d+):(\d+)\]\*/)?|\bv(\d+)\b(?:\s*/\*v(\d+)\*/)?', op):
        if m.group(1) is not None:
            if m.group(3) is not None:
                out.append((int(m.group(3)), int(m.group(4))))
            else:
                out.append((int(m.group(1)), int(m.group(2))))
        else:
            v = int(m.group(6)) if m.group(6) is not None else int(m.group(5))
            out.append((v, v))
    return out


# --- WMMA operand layout
dst, aa, bb, cc, sa, sb = set(), set(), set(), set(), set(), set()
wm = Counter()
for mn, op, _ in body:
    if is_wmma(mn):
        wm[mn] += 1
        r = regs(op)
        if len(r) >= 4:
            dst.add(r[0]); aa.add(r[1]); bb.add(r[2]); cc.add(r[3])
        if len(r) >= 5:
            sa.add(r[4])
        if len(r) >= 6:
            sb.add(r[5])
print('WMMA kinds:', dict(wm))


def span(s):
    if not s:
        return 'none'
    lo = min(x[0] for x in s); hi = max(x[1] for x in s)
    tot = len({r for x in s for r in range(x[0], x[1] + 1)})
    return f'{len(s)} distinct blocks, {tot} registers, physical v{lo}..v{hi}'


def span_old(s):
    if not s:
        return 'none'
    lo = min(x[0] for x in s); hi = max(x[1] for x in s)
    return f'{len(s)} distinct, v{lo}..v{hi}'


print('WMMA dst:', span(dst), '| acc-in (C):', span(cc), '| same-reg accumulate:', dst == cc)
print('A fragments:', span(aa), '| B fragments:', span(bb), '| scale A regs:', span(sa), '| scale B regs:', span(sb))
widths = Counter(len(range(x[0], x[1] + 1)) for x in dst)
print('accumulator block widths (regs):', dict(widths), '| total accumulator regs:', sum(x[1] - x[0] + 1 for x in dst))
print('A frag widths:', dict(Counter(x[1] - x[0] + 1 for x in aa)), '| B frag widths:', dict(Counter(x[1] - x[0] + 1 for x in bb)))

# --- LDS reads / writes
ld = defaultdict(list)
for mn, op, _ in body:
    if cls(mn) == 'ds_load':
        m = re.search(r'offset:(\d+)', op)
        off = int(m.group(1)) if m else 0
        r = regs(op)
        ld[mn].append((r[1][0] if len(r) > 1 else -1, off, r[0]))
for mn, lst in ld.items():
    addrs = {a for a, _, _ in lst}
    offs = sorted({o for _, o, _ in lst})
    dsts = sorted({d for _, _, d in lst})
    print(f'{mn}: {len(lst)} per iteration, {len(addrs)} distinct address registers, {len(offs)} distinct offsets (min {offs[0]}, max {offs[-1]}), {len(dsts)} distinct destination blocks (v{dsts[0][0]}..v{dsts[-1][1]})')
    # offset stride histogram
    if len(offs) > 1:
        st = Counter(b - a for a, b in zip(offs, offs[1:]))
        print('   offset strides:', dict(st.most_common(6)))
stz = Counter(mn for mn, _, _ in body if cls(mn) == 'ds_store')
if stz:
    print('ds stores in the loop:', dict(stz))

# --- tensor ops, waits, barriers
tens = [i for i, (mn, op, _) in enumerate(body) if cls(mn) == 'tensor_load']
tsto = [i for i, (mn, op, _) in enumerate(body) if cls(mn) == 'tensor_store']
print('tensor loads in the loop:', len(tens), '| tensor stores:', len(tsto))
waits = Counter()
for mn, op, _ in body:
    if mn.startswith('s_wait'):
        waits[mn + (' ' + op.split()[0] if op and mn in ('s_wait_tensorcnt', 's_wait_dscnt', 's_wait_loadcnt', 's_wait_storecnt') else '')] += 1
print('waits:', dict(waits.most_common(12)))
bar = Counter()
for mn, op, _ in body:
    if mn.startswith('s_barrier'):
        bar[mn + (' ' + op.split()[0] if op else '')] += 1
print('barriers:', dict(bar))
print('s_set_vgpr_msb in the loop:', bt.get('msb', 0), '| s_nop / s_delay:', sum(1 for m, _, _ in body if m in ('s_nop', 's_delay_alu')))

# --- interleave pattern: tokens W L D B S C T Y Z, run-length compressed
tok = []
for mn, op, a in body:
    c = cls(mn)
    if c == 'wmma':
        tok.append('W')
    elif c == 'ds_load':
        tok.append('L')
    elif c == 'ds_store':
        tok.append('Z')
    elif mn == 's_barrier_wait':
        tok.append('B')
    elif mn.startswith('s_barrier_signal'):
        tok.append('S')
    elif mn == 's_wait_tensorcnt':
        tok.append('C' + op.split()[0].replace('0x', ''))
    elif mn == 's_wait_dscnt':
        tok.append('D')
    elif c == 'tensor_load':
        tok.append('T')
    elif c == 'tensor_store':
        tok.append('Y')
out = []
for t in tok:
    if out and out[-1][0] == t:
        out[-1][1] += 1
    else:
        out.append([t, 1])
seq = ' '.join(f'{t}x{n}' if n > 1 else t for t, n in out)
print('sequence (W wmma, L ds_load, D wait_dscnt, B barrier_wait, S barrier_signal, Cn wait_tensorcnt n, T tensor load, Z ds_store):')
print(seq if len(seq) < 2400 else seq[:2400] + ' ...')
# WMMAs between consecutive barrier waits / tensor ops / and the loads per 8 WMMAs
pos = [i for i, t in enumerate(tok) if t == 'B']
print('WMMAs between consecutive barrier waits:', [sum(1 for t in tok[a:b] if t == 'W') for a, b in zip(pos, pos[1:])])
pos = [i for i, t in enumerate(tok) if t == 'T']
print('WMMAs between consecutive tensor loads:', [sum(1 for t in tok[a:b] if t == 'W') for a, b in zip(pos, pos[1:])])
wi = [i for i, t in enumerate(tok) if t == 'W']
gl = []
for g in range(0, len(wi), 8):
    lo = wi[g - 1] if g else -1
    hi = wi[min(g + 8, len(wi)) - 1]
    gl.append(sum(1 for t in tok[lo + 1:hi + 1] if t == 'L'))
print('ds_loads issued in each group of 8 WMMAs:', gl)

# --- operand counts, scale handling, flags
nops = Counter()
for mn, op, _ in body:
    if is_wmma(mn):
        nops[len(regs(op))] += 1
print('WMMA vector-register operands per instruction (dst, A, B, C [, scale A, scale B]):', dict(nops))
ldsc = [(mn, op) for mn, op, _ in body if mn.startswith('v_wmma_ld')]
if ldsc:
    d = set()
    for mn, op in ldsc:
        for r in regs(op):
            d.add(r)
    print(f'v_wmma_ld_* in the loop: {len(ldsc)} ({dict(Counter(m for m, _ in ldsc))}), distinct vector operands {len(d)}; WMMAs per ld_scale: {nw((tg, br)) / len(ldsc):.2f}')
fl = Counter()
for mn, op, _ in body:
    if mn.startswith('v_wmma'):
        for f in ('matrix_a_reuse', 'matrix_b_reuse', 'matrix_a_scale', 'matrix_b_scale:MATRIX_SCALE_ROW1', 'matrix_b_scale', 'matrix_a_fmt', 'matrix_b_fmt'):
            if f in op:
                fl[f] += 1
print('WMMA / ld_scale modifier counts:', dict(fl))
# register file: the physical registers touched by the loop, by role
allr = set()
for mn, op, _ in body:
    for r in regs(op):
        allr.update(range(r[0], r[1] + 1))
print(f'physical VGPRs touched in the loop: {len(allr)} (v{min(allr)}..v{max(allr)}); in 256-register banks: ' + str(dict(sorted(Counter(x // 256 for x in allr).items()))))
accr = {r for x in dst for r in range(x[0], x[1] + 1)}
print(f'accumulators: {len(accr)} registers in banks ' + str(dict(sorted(Counter(x // 256 for x in accr).items()))))