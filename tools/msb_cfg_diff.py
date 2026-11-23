#!/usr/bin/env python3
"""MSB-window semantic diff of two gfx1250 assemblies emitted by `amdc` from the SAME instruction stream (e.g. an exact replay and the
same replay with `AMDC_EXACT_RELEASE=msb`).

For every instruction that is not an `s_set_vgpr_msb`, the MSB state in effect is computed along the CFG (labels, `s_branch`,
`s_cbranch_*`, fall-through), and every VGPR operand is turned into its physical register (encoded number + 256 x the bank of the MSB field
the operand uses). The two streams are aligned by instruction order (the MSB instructions removed) and every operand whose physical
register differs is reported, plus every block whose predecessors enter it with different MSB states.

Field of an operand (the VGPR_MSB layout: bits 1:0 src0, 3:2 src1, 5:4 src2, 7:6 vdst / vdata): VALU dst 3, srcN N; DS load dst 3 /
addr 0; DS store addr 0, data 1, 2; global / buffer load dst 3, vaddr 0; buffer store vdata 3, vaddr 0; global store vaddr 0, vdata 3;
the fused scaled WMMA (verbatim words): vdst 3, A 0, B 1, C 2 (its scale operands ignore the MSB).

usage: msb_cfg_diff.py A.s B.s [--max N]
"""
import re
import sys

LABEL = re.compile(r'^([A-Za-z_.$][\w.$]*):\s*$')
VREG = re.compile(r'\bv(\d+)\b|\bv\[(\d+):(\d+)\]')


def parse(path):
    ins = []          # (kind, payload)
    for raw in open(path, encoding='utf-8', errors='replace'):
        l = raw.rstrip('\n')
        s = l.strip()
        if not s or s.startswith(('.', ';', '//')) and not s.startswith('.long'):
            m = LABEL.match(s)
            if m:
                ins.append(('label', m.group(1)))
            continue
        m = LABEL.match(s)
        if m:
            ins.append(('label', m.group(1)))
            continue
        if s.startswith('.long'):
            words = [int(x, 16) for x in re.findall(r'0x([0-9a-fA-F]+)', s.split('//')[0])]
            text = s.split('//', 1)[1].strip() if '//' in s else ''
            ins.append(('ins', {'text': text, 'words': words}))
            continue
        ins.append(('ins', {'text': s.split('//')[0].strip(), 'words': None}))
    return ins


def op_of(t):
    return t.split()[0] if t else ''


def operands(t):
    """the VGPR operands of a printed instruction: [(position, first reg, last reg)]"""
    o = op_of(t)
    rest = t[len(o):]
    out = []
    for k, part in enumerate([p.strip() for p in rest.split(',')]):
        m = VREG.search(part.split()[0] if part.split() else part)
        if m:
            if m.group(1):
                out.append((k, int(m.group(1)), int(m.group(1))))
            else:
                out.append((k, int(m.group(2)), int(m.group(3))))
    return out


def field(op, k):
    if op.startswith('v_'):
        return 3 if k == 0 else (k - 1 if k <= 3 else None)
    if op.startswith(('ds_load', 'ds_read')):
        return {0: 3, 1: 0}.get(k)
    if op.startswith('ds_'):
        return {0: 0, 1: 1, 2: 2}.get(k)
    if op.startswith(('global_load', 'buffer_load', 'flat_load')):
        return {0: 3, 1: 0}.get(k)
    if op.startswith('buffer_store'):
        return {0: 3, 1: 0}.get(k)
    if op.startswith(('global_store', 'flat_store')):
        return {0: 0, 1: 3}.get(k)
    if op.startswith(('global_prefetch', 'flat_prefetch')):
        return {0: 0}.get(k)
    return None


def vgpr_ops(x):
    t, w = x['text'], x['words']
    op = op_of(t)
    if op.startswith('v_wmma_scale') and w and len(w) == 4:
        v = lambda f: f - 256
        return op, [(3, w[2] & 0xFF, 15), (0, v(w[3] & 0x1FF), 15), (1, v((w[3] >> 9) & 0x1FF), 7), (2, v((w[3] >> 18) & 0x1FF), 15)]
    res = []
    for k, a, b in operands(t):
        f = field(op, k)
        if f is not None:
            res.append((f, a, b - a))
    return op, res


def flow(ins):
    """blocks and the MSB state at every instruction (None if the predecessors disagree: reported)"""
    blocks, cur = [], []
    for kind, p in ins:
        if kind == 'label':
            if cur:
                blocks.append(cur)
            cur = [('label', p)]
            continue
        cur.append(('ins', p))
        o = op_of(p['text'])
        if o.startswith(('s_branch', 's_cbranch', 's_endpgm', 's_setpc')):
            blocks.append(cur)
            cur = []
    if cur:
        blocks.append(cur)
    lab = {}
    for i, b in enumerate(blocks):
        if b and b[0][0] == 'label':
            lab[b[0][1]] = i
    succ = []
    for i, b in enumerate(blocks):
        last = b[-1][1] if b and b[-1][0] == 'ins' else None
        o = op_of(last['text']) if last else ''
        s = []
        if o.startswith(('s_branch', 's_cbranch')):
            tgt = last['text'].split()[-1]
            if tgt in lab:
                s.append(lab[tgt])
        if not o.startswith(('s_branch', 's_endpgm', 's_setpc')) and i + 1 < len(blocks):
            s.append(i + 1)
        succ.append(s)
    entry = [set() for _ in blocks]
    entry[0].add(0)
    work = [0]
    exitst = [None] * len(blocks)
    while work:
        i = work.pop()
        for st in list(entry[i]):
            s = st
            for kind, p in blocks[i]:
                if kind == 'ins' and op_of(p['text']) == 's_set_vgpr_msb':
                    s = int(p['text'].split()[1], 0) & 0xFF if not p['words'] else p['words'][0] & 0xFF
            for j in succ[i]:
                if s not in entry[j]:
                    entry[j].add(s)
                    work.append(j)
    out = []      # (block, index in block, instr, state or None)
    conflicts = []
    for i, b in enumerate(blocks):
        st = entry[i]
        if len(st) > 1:
            conflicts.append((i, b[0][1] if b and b[0][0] == 'label' else f'#{i}', sorted(st)))
        s = next(iter(st)) if len(st) == 1 else None
        for k, (kind, p) in enumerate(b):
            if kind != 'ins':
                continue
            if op_of(p['text']) == 's_set_vgpr_msb':
                s = int(p['text'].split()[1], 0) & 0xFF if not p['words'] else p['words'][0] & 0xFF
                continue
            out.append((i, k, p, s, sorted(st) if len(st) > 1 else None))
    return out, conflicts


def phys(op_list, s):
    res = []
    for f, a, n in op_list:
        bank = (s >> (2 * f)) & 3 if s is not None else None
        res.append((f, a + 256 * bank if bank is not None else f'?{a}', n))
    return res


def main():
    a, b = sys.argv[1], sys.argv[2]
    mx = int(sys.argv[sys.argv.index('--max') + 1]) if '--max' in sys.argv else 20
    A, ca = flow(parse(a))
    B, cb = flow(parse(b))
    print(f'{a}: {len(A)} instructions, {len(ca)} blocks entered with different MSB states')
    print(f'{b}: {len(B)} instructions, {len(cb)} blocks entered with different MSB states')
    for c in cb[:mx]:
        print('  B conflict: block', c[0], c[1], 'states', [hex(x) for x in c[2]])
    if len(A) != len(B):
        print('instruction streams differ in length: alignment by order is not valid')
    n = 0
    for x, y in zip(A, B):
        opx, ox = vgpr_ops(x[2])
        opy, oy = vgpr_ops(y[2])
        if opx != opy:
            print('  op mismatch at', x[0], x[1], opx, opy)
            break
        px, py = phys(ox, x[3]), phys(oy, y[3])
        if px != py:
            n += 1
            if n <= mx:
                print(f'  DIFF block {y[0]} #{y[1]} {opy}: A {px} (state {x[3]:#x}) | B {py} (state ' + (f'{y[3]:#x}' if y[3] is not None else f'conflict {y[4]}') + ')')
    print(f'{n} instructions whose physical VGPR operands differ')


if __name__ == '__main__':
    main()
