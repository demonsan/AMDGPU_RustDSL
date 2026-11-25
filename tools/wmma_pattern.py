"""tools/wmma_pattern.py <kernel.s> [--loop N]: the WMMA stream of a gfx1250 kernel's steady loop as hardware sees it, for comparing two kernels.
Physical VGPRs through s_set_vgpr_msb (imm[1:0] src0, [3:2] src1, [5:4] src2, [7:6] dst; public LLVM AMDGPU), the scale operands unwindowed.
Prints (1) operand identity of consecutive WMMAs (same A / same B / same accumulator / none) and the run lengths of the shared operand, the reuse
hints present; (2) the accumulator (D) and A / B / scale base-register strides and their VGPR bank (base % 8) histograms; (3) the instruction
mix between consecutive WMMAs (how many WMMAs are adjacent); (4) a timeline of the loop: one character per WMMA = what is issued after it
(D = ds_load, S = ds_store, T = tensor load / store, B = barrier, W = a wait, m = s_set_vgpr_msb only, . = nothing), 64 WMMAs per row;
(5) the DS / TDM overlap: for every tensor issue, the DS loads issued within 8 WMMAs before / after it."""
import re, sys, collections

path = sys.argv[1]
lines = open(path).read().splitlines()
ins, labels = [], {}
for n, l in enumerate(lines):
    s = l.split('//')[0].split(';')[0].strip()
    if not s or s.startswith('.'):
        continue
    if s.endswith(':'):
        labels[s[:-1]] = len(ins)
        continue
    p = s.split(None, 1)
    ins.append((n + 1, p[0], p[1] if len(p) > 1 else ''))
best = None
for i, (_, mn, ops) in enumerate(ins):
    if mn.startswith('s_cbranch') or mn == 's_branch':
        t = ops.split(',')[0].strip()
        if t in labels and labels[t] <= i:
            nw = sum(1 for k in range(labels[t], i + 1) if ins[k][1].startswith('v_wmma'))
            if best is None or nw > best[2]:
                best = (labels[t], i, nw)
lo, hi, nw = best
print(f"steady loop: lines {ins[lo][0]}..{ins[hi][0]}, {nw} WMMAs")
rng = re.compile(r'v\[(\d+):(\d+)\]|\bv(\d+)\b')
def regs(op):
    out = []
    for m in rng.finditer(op):
        out.append((int(m.group(3)), int(m.group(3))) if m.group(3) is not None else (int(m.group(1)), int(m.group(2))))
    return out
msb = 0
W = []          # per WMMA: dict
events = []     # (wmma index after which it is issued, kind)
cur_between = []
for k in range(lo, hi + 1):
    n, mn, ops = ins[k]
    if mn == 's_set_vgpr_msb':
        msb = int(ops.split()[0], 0) & 0xff
        events.append((len(W) - 1, 'm'))
        continue
    if mn.startswith('v_wmma'):
        ol = [o.strip() for o in re.split(r',(?![^\[]*\])', ops)]
        vo = [o for o in ol[1:] if regs(o)]
        sh = [(msb >> 0) & 3, (msb >> 2) & 3, (msb >> 4) & 3, 0, 0]
        ph = []
        for j, o in enumerate(vo[:5]):
            a, b = regs(o)[0]
            ph.append((a + sh[j] * 256, b + sh[j] * 256))
        d = regs(ol[0])[0]
        dph = (d[0] + ((msb >> 6) & 3) * 256, d[1] + ((msb >> 6) & 3) * 256)
        W.append({'D': dph, 'A': ph[0], 'B': ph[1], 'C': ph[2] if len(ph) > 2 else None, 'SA': ph[3] if len(ph) > 3 else None, 'SB': ph[4] if len(ph) > 4 else None,
                  'ra': 'matrix_a_reuse' in ops, 'rb': 'matrix_b_reuse' in ops, 'between': len(cur_between)})
        cur_between = []
        continue
    kind = None
    if mn.startswith('ds_load'): kind = 'D'
    elif mn.startswith('ds_store'): kind = 'S'
    elif mn.startswith('tensor_'): kind = 'T'
    elif mn.startswith('s_barrier'): kind = 'B'
    elif mn.startswith('s_wait'): kind = 'W'
    if kind:
        events.append((len(W) - 1, kind))
    cur_between.append(mn)
n_w = len(W)
print(f"{n_w} WMMAs decoded")
# (1) consecutive identity
cls = collections.Counter()
runA, runB = [], []
ra = rb = 1
for i in range(1, n_w):
    p, q = W[i - 1], W[i]
    sa, sb = p['A'] == q['A'], p['B'] == q['B']
    cls[('A' if sa else '-') + ('B' if sb else '-')] += 1
    ra = ra + 1 if sa else (runA.append(ra) or 1)
    rb = rb + 1 if sb else (runB.append(rb) or 1)
print('consecutive WMMA operand identity (A, B): ', dict(cls))
print('run lengths of a shared A:', dict(collections.Counter(runA)), ' shared B:', dict(collections.Counter(runB)))
print('reuse hints present: a_reuse', sum(w['ra'] for w in W), ' b_reuse', sum(w['rb'] for w in W), 'of', n_w)
adj = collections.Counter(w['between'] for w in W)
print('instructions between a WMMA and the previous one (histogram):', dict(sorted(adj.items())))
# (2) strides and banks
def strides(key):
    c = collections.Counter()
    for i in range(1, n_w):
        a, b = W[i - 1][key], W[i][key]
        if a and b:
            c[b[0] - a[0]] += 1
    return dict(c.most_common(6))
def banks(key):
    c = collections.Counter()
    for w in W:
        if w[key]:
            c[w[key][0] % 8] += 1
    return dict(sorted(c.items()))
for key in ('D', 'A', 'B', 'SA', 'SB'):
    print(f"{key}: base stride between consecutive WMMAs {strides(key)}; base % 8 {banks(key)}")
# accumulator order within the first 32 WMMAs
print('D base of the first 40 WMMAs:', [w['D'][0] for w in W[:40]])
print('A base of the first 40 WMMAs:', [w['A'][0] for w in W[:40]])
print('B base of the first 40 WMMAs:', [w['B'][0] for w in W[:40]])
# (4) timeline
tl = [[] for _ in range(n_w + 1)]
for (after, kind) in events:
    tl[max(0, min(after, n_w - 1))].append(kind)
print('timeline (what is issued after each WMMA; 64 per row):')
pri = 'TSDBWm'
for r0 in range(0, n_w, 64):
    row = ''
    for i in range(r0, min(n_w, r0 + 64)):
        k = tl[i]
        row += next((c for c in pri if c in k), '.')
    print(f'  {r0:4d} {row}')
# (5) DS / TDM overlap
tidx = [i for i in range(n_w) if 'T' in tl[i]]
print('tensor issues after WMMA', tidx)
for i in tidx:
    nd = sum(tl[j].count('D') for j in range(max(0, i - 8), min(n_w, i + 9)))
    print(f'  tensor after WMMA {i}: ds_loads issued within +-8 WMMAs: {nd}')
