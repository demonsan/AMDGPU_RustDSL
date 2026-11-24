"""tools/tdm_ops.py <kernel.s> [--seq]: the TDM operation structure of a gfx1250 kernel: per basic-block the tensor_load_to_lds / tensor_store_from_lds /
s_wait_tensorcnt sequence, and the PEAK number of outstanding tensor operations per wave (abstract interpretation over the CFG: the in-order queue,
an issue adds one, `s_wait_tensorcnt n` leaves at most n; join = max; loops iterate to a fixpoint; both arms of every conditional branch are explored,
so the peak is the maximum over the role arms and over the tile-loop carry). --seq also prints the sequence of every block that has a TDM op."""
import re, sys

path = sys.argv[1]
seq = '--seq' in sys.argv
lines = open(path).read().splitlines()
blocks = []      # [label, [(lineno, kind, arg, text)], succs]
cur = None
labels = {}
def new_block(name):
    global cur
    cur = {'name': name, 'ops': [], 'term': None, 'succ': [], 'fall': True}
    blocks.append(cur)
    labels[name] = len(blocks) - 1
new_block('entry')
for n, l in enumerate(lines):
    s = l.split(';')[0].split('//')[0].strip()
    if not s or s.startswith('.'):
        continue
    if re.match(r'^[A-Za-z_.$][\w.$]*:$', s):
        new_block(s[:-1])
        continue
    m = re.match(r'(\S+)\s*(.*)', s)
    mn, ops = m.group(1), m.group(2)
    if mn == 'tensor_load_to_lds':
        cur['ops'].append((n + 1, 'issue', 'L', s))
    elif mn == 'tensor_store_from_lds':
        cur['ops'].append((n + 1, 'issue', 'S', s))
    elif mn == 's_wait_tensorcnt':
        cur['ops'].append((n + 1, 'wait', int(ops.split()[0], 0), s))
    elif mn in ('s_branch',):
        cur['term'] = ops.strip(); cur['fall'] = False
        new_block('_after%d' % n)
    elif mn.startswith('s_cbranch'):
        cur['term'] = ops.strip()
        new_block('_next%d' % n)
    elif mn == 's_endpgm':
        cur['fall'] = False
        new_block('_end%d' % n)
for i, b in enumerate(blocks):
    if b['term'] and b['term'] in labels:
        b['succ'].append(labels[b['term']])
    if b['fall'] and i + 1 < len(blocks):
        b['succ'].append(i + 1)
# abstract interpretation: state = max outstanding at block entry
INF = -1
entry = [INF] * len(blocks)
entry[0] = 0
work = [0]
peak = 0
peak_at = None
while work:
    i = work.pop()
    o = entry[i]
    for (ln, kind, arg, text) in blocks[i]['ops']:
        if kind == 'issue':
            o += 1
            if o > peak:
                peak, peak_at = o, (ln, text)
        else:
            o = min(o, arg)
    for j in blocks[i]['succ']:
        if o > entry[j]:
            entry[j] = o
            work.append(j)
nl = sum(1 for b in blocks for x in b['ops'] if x[2] == 'L')
ns = sum(1 for b in blocks for x in b['ops'] if x[2] == 'S')
nw = sum(1 for b in blocks for x in b['ops'] if x[1] == 'wait')
print(f'{path}: tensor loads {nl}, stores {ns}, waits {nw}; PEAK outstanding tensor ops per wave = {peak} (first reached at line {peak_at[0] if peak_at else "-"})')
if seq:
    for i, b in enumerate(blocks):
        if b['ops']:
            print(f"-- block {b['name']} (entry outstanding <= {entry[i]})")
            for (ln, kind, arg, text) in b['ops']:
                print(f'   {ln}: {text}')
