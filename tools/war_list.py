"""tools/war_list.py <kernel.s>: list the s_wait_alu (va_vdst) waits of a gfx1250 kernel's steady loop as WAR hazards: for each wait, the next VGPR-writing
instruction, the WMMA that last read one of its destination registers, and the distance in WMMAs.
Physical registers through s_set_vgpr_msb (imm[1:0] src0, [3:2] src1, [5:4] src2, [7:6] dst; public LLVM AMDGPU)."""
import re, sys

path = sys.argv[1]
lines = open(path).read().splitlines()
ins = []  # (lineno, mnemonic, ops, label)
labels = {}
for n, l in enumerate(lines):
    s = l.split('//')[0].strip()
    if not s or s.startswith('.'):
        continue
    if s.endswith(':'):
        labels[s[:-1]] = len(ins)
        continue
    parts = s.split(None, 1)
    ins.append((n + 1, parts[0], parts[1] if len(parts) > 1 else ''))

# the steady loop: the backward branch whose body has the most WMMAs
best = None
for i, (_, mn, ops) in enumerate(ins):
    if mn.startswith('s_cbranch') or mn == 's_branch':
        t = ops.split(',')[0].strip()
        if t in labels and labels[t] <= i:
            nw = sum(1 for k in range(labels[t], i + 1) if ins[k][1].startswith('v_wmma'))
            if best is None or nw > best[2]:
                best = (labels[t], i, nw)
lo, hi, nw = best
print(f"steady loop: instructions {lo}..{hi} (lines {ins[lo][0]}..{ins[hi][0]}), {nw} WMMAs")

rng = re.compile(r'v\[(\d+):(\d+)\]|\bv(\d+)\b')
def regs(op):
    out = []
    for m in rng.finditer(op):
        if m.group(3) is not None:
            out.append((int(m.group(3)), int(m.group(3))))
        else:
            out.append((int(m.group(1)), int(m.group(2))))
    return out

msb = 0
# run the loop twice: the first pass establishes the readers carried around the back edge
last_read = {}  # phys vgpr -> (wmma index in the iteration, global wmma counter, line)
wcount = 0
rows = []
for it in range(2):
    widx = 0
    pending = None
    for k in range(lo, hi + 1):
        n, mn, ops = ins[k]
        if mn == 's_set_vgpr_msb':
            v = int(ops.split()[0], 0)
            msb = v & 0xff
            continue
        if mn == 's_wait_alu':
            v = int(ops.split()[0], 0)
            vd = (v >> 12) & 0xf
            if vd < 15:
                pending = (n, vd)
            continue
        ops_l = [o.strip() for o in re.split(r',(?![^\[]*\])', ops)] if ops else []
        if mn.startswith('v_wmma'):
            # dst, src0, src1, src2 (+ scale operands)
            # src0, src1, src2 through their windows, then the scale operands UNWINDOWED (the reading under which every measured wait's va_vdst = 2 x the WMMA distance)
            vops = [o for o in ops_l[1:] if regs(o)]
            sh = [(msb >> 0) & 3, (msb >> 2) & 3, (msb >> 4) & 3, 0, 0]
            for j, o in enumerate(vops[:5]):
                (a, b) = regs(o)[0]
                base = sh[j] * 256
                for p in range(a + base, b + base + 1):
                    last_read[p] = (widx, wcount, n)
            widx += 1
            wcount += 1
            continue
        # a VGPR-writing instruction after a pending wait
        is_valu = mn.startswith('v_') and not mn.startswith('v_wmma')
        if pending and ops_l and (mn.startswith('ds_load') or mn.startswith('v_') or mn.startswith('global_load')):
            d = regs(ops_l[0])
            if d:
                a, b = d[0]
                base = ((msb >> 6) & 3) * 256
                rd = [last_read[p] for p in range(a + base, b + base + 1) if p in last_read]
                if it == 1:
                    if rd:
                        r0 = max(rd, key=lambda x: x[1])
                        rows.append((pending[0], pending[1], n, mn, f"v[{a + base}:{b + base}]", r0[0], r0[2], wcount - r0[1] - (1 if isinstance(r0[0], int) else 0), widx))
                    else:
                        rows.append((pending[0], pending[1], n, mn, f"v[{a + base}:{b + base}]", None, None, None, widx))
            pending = None
        # non-WMMA VALU sources (src0 / src1 / src2 windows)
        if is_valu and len(ops_l) > 1:
            sh = [(msb >> 0) & 3, (msb >> 2) & 3, (msb >> 4) & 3]
            for j, o in enumerate(ops_l[1:4]):
                for (a, b) in regs(o):
                    base = sh[min(j, 2)] * 256
                    for q in range(a + base, b + base + 1):
                        last_read[q] = (f"{mn}", wcount, n)
print(f"{len(rows)} va_vdst waits in the steady loop")
print("wait_line va_vdst | write_line insn dst | after WMMA# | last reader WMMA# (line) | WMMAs between")
for w in rows:
    print(f"{w[0]:6} vd={w[1]:2} | {w[2]:6} {w[3]:14} {w[4]:12} | {w[8]:4} | {str(w[5]):>4} ({w[6]}) | {w[7]}")

