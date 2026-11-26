"""Text edit of an emitted gfx1250 kernel (energy_ab `TEXT_EDIT`): set the temporal hint of the tensor loads inside the steady loops.

usage: tdm_th_edit.py kernel.s [TH_LOOPS=<th of loop 1>,<th of loop 2>,...] [other VAR=value tokens, ignored]
The steady loops are the innermost back edges with 256 WMMAs in their body, in text order; loop i's `tensor_load_to_lds` get `th:<value i>`
(e.g. TH_LOAD_HT, TH_LOAD_RT_NT; LLVM SIDefines.h CPol). Any existing th / scope modifier of those instructions is replaced."""
import re
import sys

path = sys.argv[1]
ths = []
for a in sys.argv[2:]:
    if a.startswith('TH_LOOPS='):
        ths = a.split('=', 1)[1].split(',')
L = open(path).read().split('\n')
labels = {}
for i, l in enumerate(L):
    s = l.strip()
    if re.fullmatch(r'[A-Za-z_.$][\w.$]*:', s):
        labels[s[:-1]] = i
loops = []
for i, l in enumerate(L):
    s = l.split('//')[0].strip()
    m = re.match(r'(s_branch|s_cbranch_\w+)\s+(\S+)$', s)
    if m and m.group(2) in labels and labels[m.group(2)] < i:
        a = labels[m.group(2)]
        if sum(1 for j in range(a, i) if L[j].strip().startswith('v_wmma')) == 256:
            loops.append((a, i))
loops = [lp for lp in loops if not any(o != lp and lp[0] < o[0] and o[1] < lp[1] for o in loops)]
n = 0
for k, (a, b) in enumerate(loops):
    if k >= len(ths) or not ths[k]:
        continue
    for j in range(a, b + 1):
        code, sep, com = L[j].partition('//')
        if code.strip().startswith('tensor_load_to_lds'):
            code = re.sub(r'\s+(th|scope):\S+', '', code.rstrip())
            L[j] = f'{code} th:{ths[k]}' + ((' //' + com) if sep else '')
            n += 1
open(path, 'w').write('\n'.join(L))
print(f'tdm_th_edit: {len(loops)} steady loops, {n} tensor loads re-hinted ({",".join(ths)})', file=sys.stderr)
