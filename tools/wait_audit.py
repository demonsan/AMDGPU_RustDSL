#!/usr/bin/env python3
"""Wait audit of the innermost WMMA loops of a gfx1250 listing (llvm-objdump -d): every FULL drain (`s_wait_dscnt 0`, `s_wait_kmcnt 0`, `s_wait_loadcnt 0`, `s_wait_storecnt 0`, `s_wait_tensorcnt 0`,
`s_wait_idle`) inside a loop, with what is in flight at that point (counted in program order over TWO iterations so the carry-over across the back edge shows), whether it directly precedes a barrier
signal / wait (then it is a protocol requirement, not a plan artefact) and a rough estimate of the cycles it exposes: the remaining latency of the youngest outstanding operation of the drained kind
(model: LDS 180, SMEM 250, global load 700 cycles; WMMA 16 cycles, any other instruction 2 cycles of elapsed time). Counts and classes only.
usage: wait_audit.py LISTING [minwmma=8]"""
import re
import sys
from collections import Counter

path = sys.argv[1]
minw = int(sys.argv[2]) if len(sys.argv) > 2 else 8
ins, labels = [], {}
for ln in open(path, errors='replace'):
    ln = ln.rstrip('\n')
    ml = re.match(r'^[0-9A-Fa-f]+ <([^>]+)>:', ln)
    if ml:
        labels[ml.group(1)] = len(ins)
        continue
    m = re.match(r'^\t([a-z_.][a-z_0-9.]*)\s*(.*?)\s*(//\s*([0-9A-Fa-f]{12}):.*)?$', ln)
    if m:
        ins.append((m.group(1), m.group(2), int(m.group(4), 16) if m.group(4) else None))
addr = {a: i for i, (_, _, a) in enumerate(ins) if a is not None}
loops = []
for i, (mn, op, a) in enumerate(ins):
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


wl = [l for l in loops if nw(l) >= minw]
inner = [l for l in wl if not any(o != l and o[0] >= l[0] and o[1] <= l[1] for o in wl)]
KIND = {'ds': 'dscnt', 'smem': 'kmcnt', 'load': 'loadcnt', 'store': 'storecnt', 'tensor': 'tensorcnt'}
LAT = {'ds': 180, 'smem': 250, 'load': 700, 'store': 400, 'tensor': 2000}


def kind(mn):
    if mn.startswith('ds_') or mn.startswith('lds_'):
        return 'ds'
    if mn.startswith('s_load') or mn.startswith('s_buffer_load'):
        return 'smem'
    if mn.startswith('global_load') or mn.startswith('buffer_load') or mn.startswith('flat_load') or mn.startswith('scratch_load'):
        return 'load'
    if mn.startswith('global_store') or mn.startswith('buffer_store') or mn.startswith('flat_store'):
        return 'store'
    if mn.startswith('tensor_') or mn.startswith('.long'):
        return 'tensor'
    return None


def waitkind(mn, op):
    for k, w in KIND.items():
        if mn == f's_wait_{w}':
            try:
                n = int(op.split()[0], 0)
            except Exception:
                n = 0
            return k, n
    if mn in ('s_wait_idle',):
        return 'all', 0
    return None


print(f'{len(inner)} innermost WMMA loop(s) with >= {minw} WMMAs')
for (h, e) in inner:
    body = ins[h:e + 1]
    # simulate two iterations; report the second
    q = {k: [] for k in KIND}          # per kind: list of elapsed-cycle clocks at issue (in order)
    clock = 0
    rows = []
    wm_idx = 0
    for it in range(2):
        for j, (mn, op, _) in enumerate(body):
            if it == 1:
                pass
            k = kind(mn)
            if k:
                q[k].append(clock)
            wk = waitkind(mn, op)
            if wk and it == 1:
                kk, n = wk
                kinds = list(KIND) if kk == 'all' else [kk]
                for x in kinds:
                    pend = q[x]
                    if kk == 'all' or n == 0:
                        if pend:
                            youngest = pend[-1]
                            exposed = max(0, LAT[x] - (clock - youngest))
                            # is the next real instruction a barrier op?
                            nxt = next((body[t][0] for t in range(j + 1, min(j + 6, len(body))) if not body[t][0].startswith(('s_set_vgpr', 's_nop', 's_wait', 's_delay'))), '')
                            rows.append((j, x, len(pend), exposed, nxt.startswith('s_barrier'), wm_idx))
            if wk:
                kk, n = wk
                for x in (list(KIND) if kk == 'all' else [kk]):
                    if len(q[x]) > n:
                        q[x] = q[x][len(q[x]) - n:] if n else []
            if mn.startswith('v_wmma') and not mn.startswith('v_wmma_ld'):
                clock += 16
                if it == 1:
                    wm_idx += 1
            else:
                clock += 2
    # waits that are not full drains but sit at the head: report the first waits of the body too
    head = [(j, body[j][0], body[j][1].split()[0] if body[j][1] else '') for j in range(min(40, len(body))) if body[j][0].startswith('s_wait')][:4]
    tot = sum(r[3] for r in rows)
    need = sum(r[3] for r in rows if r[4])
    print(f'-- loop [{h}..{e}]: {len(body)} instructions, {nw((h, e))} WMMAs; first waits (idx, op, count): {head}')
    cnt = Counter((r[1], r[4]) for r in rows)
    desc = {}
    for (k, b), c in cnt.items():
        desc[k + (' (before a barrier op)' if b else '')] = c
    print('   full drains with something in flight: %d %s; estimated exposed cycles per iteration %d (of which immediately before a barrier op %d, i.e. protocol-required)' % (len(rows), desc, tot, need))
    for r in rows[:14]:
        print(f'   at +{r[0]} (after WMMA #{r[5]}): drain {r[1]} with {r[2]} in flight, exposed ~{r[3]} cycles{" [before a barrier op]" if r[4] else ""}')
    if len(rows) > 14:
        print(f'   ... {len(rows) - 14} more')
