"""Scalar emulation of a gfx1250 GEMM kernel text with the f4gemm persistent-cluster ABI (80-byte preloaded kernarg) for the barrier check: every wave of one
4 x 4 cluster runs its SALU + lane-0 VALU over the persistent tile walk; barrier signal / wait events are recorded per wave.

usage: replica_emu.py file.s M N K [--cluster cx cy] [--grid gx gy]   (default: cluster (0,0), persistent grid 16 x 16 workgroups)
Checks: workgroup barrier (-1): every wave of a workgroup signals and waits the same number of times; cluster barrier (-3):
every wave waits the same number of times, each workgroup signals exactly once per phase (sum of its waves' signals = the waits),
and the k-th signal of a workgroup precedes the k-th wait of its signalling wave."""
import re, sys, struct, collections

MASK = 0xffffffff
args = [a for a in sys.argv[1:]]
path = args[0]; M, N, K = int(args[1]), int(args[2]), int(args[3])
CX = CY = 0
GX = GY = 16
if '--cluster' in args:
    i = args.index('--cluster'); CX, CY = int(args[i + 1]), int(args[i + 2])
if '--grid' in args:
    i = args.index('--grid'); GX, GY = int(args[i + 1]), int(args[i + 2])

ins, labels = [], {}
for raw in open(path).read().split('\n'):
    code, _, com = raw.partition('//')
    s = code.strip()
    if s.startswith('.long'):
        words = [int(w, 0) for w in s[5:].split(',')]
        c = re.sub(r'\((verbatim words|registers re-encoded)\)', '', com).strip()
        mn = c.split()[0] if c else ''
        if mn.startswith('tensor_'):
            w2 = words[2] if len(words) > 2 else 0
            ins.append((mn, [f's[{w2 & 0xff}:{(w2 & 0xff) + 3}]', f's[{(w2 >> 8) & 0xff}:{((w2 >> 8) & 0xff) + 7}]'])); continue
        s = c
    if not s: continue
    if s.startswith('.amdhsa') or s.startswith('.end_amdhsa'): break
    if s.endswith(':'):
        labels[s[:-1]] = len(ins); continue
    if s.startswith('.'): continue
    p = s.split(None, 1)
    ops = [o.strip() for o in re.split(r',(?![^\[\(]*[\]\)])', p[1])] if len(p) > 1 else []
    ins.append((p[0], ops))

def f32(x): return struct.unpack('<f', struct.pack('<I', x & MASK))[0]
def u32f(f):
    return struct.unpack('<I', struct.pack('<f', f))[0]
def i32(x): x &= MASK; return x - (1 << 32) if x & 0x80000000 else x

LX = (GX // 4).bit_length() - 1; LY = (GY // 4).bit_length() - 1

def run(wx, wy, wave):
    s = [0] * 128; ttmp = {}; v = {}; msb = [0]; ev = []
    ka = [0] * 20
    ptr = {0: 1 << 44, 2: 2 << 44, 4: 3 << 44, 6: 4 << 44, 8: 5 << 44}
    for k, p in ptr.items(): ka[k] = p & MASK; ka[k + 1] = p >> 32
    ka[10], ka[11], ka[12], ka[13], ka[14] = N * 2, K // 2, K // 2, K // 128 * 4, K // 128 * 4
    ka[15], ka[16], ka[17], ka[18], ka[19] = M, N, K, LX, LY
    for i in range(20): s[2 + i] = ka[i]
    s[22], s[23], s[24] = CX * 4 + wx, CY * 4 + wy, 0
    ttmp[9] = CX; ttmp[7] = CY; ttmp[6] = wx | (wy << 4) | (3 << 12) | (3 << 16); ttmp[8] = wave << 25
    v[0] = wave * 32
    st = {'scc': 0, 'vcc': 0}
    def rd(o):
        o = o.strip()
        m = re.fullmatch(r's(\d+)', o)
        if m: return s[int(m.group(1))]
        m = re.fullmatch(r'ttmp(\d+)', o)
        if m: return ttmp.get(int(m.group(1)), 0)
        if o in ('null',): return 0
        if o in ('exec_lo', 'exec'): return MASK
        if o in ('vcc_lo', 'vcc'): return st['vcc']
        return int(o, 0) & MASK
    def rd64(o):
        m = re.fullmatch(r's\[(\d+):(\d+)\]', o)
        if m: a = int(m.group(1)); return s[a] | (s[a + 1] << 32)
        return int(o, 0) & ((1 << 64) - 1)
    def wr(o, val):
        m = re.fullmatch(r's(\d+)', o)
        if m: s[int(m.group(1))] = val & MASK; return
        m = re.fullmatch(r's\[(\d+):(\d+)\]', o)
        if m: a = int(m.group(1)); s[a] = val & MASK; s[a + 1] = (val >> 32) & MASK; return
        if o in ('null', 'exec_lo', 'exec', 'exec_hi', 'm0'): return
        if o in ('vcc_lo', 'vcc'): st['vcc'] = val & MASK; return
        raise RuntimeError('write ' + o)
    def vr(o, slot):
        m = re.fullmatch(r'v(\d+)', o)
        if m: return v.get(int(m.group(1)) + 256 * ((msb[0] >> (2 * slot)) & 3))
        if re.fullmatch(r's\d+|ttmp\d+|vcc_lo|vcc', o): return rd(o)
        try: return int(o, 0) & MASK
        except ValueError: return None
    pc = 0; steps = 0
    while pc < len(ins):
        steps += 1
        if steps > 5_000_000: raise RuntimeError('step budget')
        mn, ops = ins[pc]; pc += 1
        scc = st['scc']
        if mn == 's_endpgm': break
        if mn == 's_branch': pc = labels[ops[0]]; continue
        if mn == 's_cbranch_scc0':
            if not scc: pc = labels[ops[0]]
            continue
        if mn == 's_cbranch_scc1':
            if scc: pc = labels[ops[0]]
            continue
        if mn == 's_set_vgpr_msb': msb[0] = int(ops[0], 0) & 0xff; continue
        if mn.startswith('s_barrier'):
            ev.append(('sig' if 'signal' in mn else 'wait', int(ops[0]))); continue
        if mn.startswith(('s_wait', 's_setreg', 'v_nop', 'ds_', 'v_wmma', 'global_prefetch', 's_prefetch', 's_version', 's_nop',
                          's_code_end', 'v_cvt_pk', 'tensor_')):
            continue
        if mn == 's_getreg_b32': wr(ops[0], 0); continue
        if mn == 's_get_pc_i64': wr(ops[0], 0); continue
        a = lambda k: rd(ops[k])
        if mn == 's_mov_b32': wr(ops[0], a(1)); continue
        if mn == 's_mov_b64': wr(ops[0], rd64(ops[1])); continue
        if mn == 's_add_co_u32': r = a(1) + a(2); st['scc'] = int(r > MASK); wr(ops[0], r); continue
        if mn == 's_add_co_i32': r = i32(a(1)) + i32(a(2)); st['scc'] = int(not (-2**31 <= r < 2**31)); wr(ops[0], r); continue
        if mn == 's_addk_co_i32':
            imm = i32(int(ops[1], 0) | (0xffff0000 if int(ops[1], 0) & 0x8000 else 0)) if int(ops[1], 0) < 0x10000 else i32(int(ops[1], 0))
            r = i32(rd(ops[0])) + imm; st['scc'] = int(not (-2**31 <= r < 2**31)); wr(ops[0], r); continue
        if mn == 's_add_co_ci_u32': r = a(1) + a(2) + scc; st['scc'] = int(r > MASK); wr(ops[0], r); continue
        if mn == 's_sub_co_u32': r = a(1) - a(2); st['scc'] = int(r < 0); wr(ops[0], r); continue
        if mn == 's_sub_co_i32': r = i32(a(1)) - i32(a(2)); st['scc'] = int(not (-2**31 <= r < 2**31)); wr(ops[0], r); continue
        if mn == 's_sub_co_ci_u32': r = a(1) - a(2) - scc; st['scc'] = int(r < 0); wr(ops[0], r); continue
        if mn == 's_add_nc_u64': wr(ops[0], (rd64(ops[1]) + rd64(ops[2])) & ((1 << 64) - 1)); continue
        if mn == 's_and_b32': r = a(1) & a(2); st['scc'] = int(r != 0); wr(ops[0], r); continue
        if mn == 's_or_b32': r = a(1) | a(2); st['scc'] = int(r != 0); wr(ops[0], r); continue
        if mn == 's_lshl_b32': r = (a(1) << (a(2) & 31)) & MASK; st['scc'] = int(r != 0); wr(ops[0], r); continue
        if mn == 's_lshr_b32': r = a(1) >> (a(2) & 31); st['scc'] = int(r != 0); wr(ops[0], r); continue
        if mn == 's_bfe_u32':
            c = a(2); off, w = c & 31, (c >> 16) & 0x7f
            r = (a(1) >> off) & ((1 << w) - 1) if w else 0; st['scc'] = int(r != 0); wr(ops[0], r); continue
        if mn == 's_bitset0_b32': wr(ops[0], rd(ops[0]) & ~(1 << (a(1) & 31))); continue
        if mn == 's_bitset1_b32': wr(ops[0], rd(ops[0]) | (1 << (a(1) & 31))); continue
        if mn == 's_ctz_i32_b32':
            x = a(1); wr(ops[0], (x & -x).bit_length() - 1 if x else MASK); continue
        if mn == 's_mul_i32': wr(ops[0], (i32(a(1)) * i32(a(2))) & MASK); continue
        if mn == 's_mul_hi_u32': wr(ops[0], (a(1) * a(2)) >> 32); continue
        if mn == 's_max_i32': x, y = i32(a(1)), i32(a(2)); st['scc'] = int(x > y); wr(ops[0], max(x, y)); continue
        if mn == 's_min_u32': x, y = a(1), a(2); st['scc'] = int(x < y); wr(ops[0], min(x, y)); continue
        if mn == 's_min_i32': x, y = i32(a(1)), i32(a(2)); st['scc'] = int(x < y); wr(ops[0], min(x, y)); continue
        if mn.startswith('s_cmp_'):
            x, y = a(0), a(1)
            if mn.endswith('_i32'): x, y = i32(x), i32(y)
            op = mn.split('_')[2]
            st['scc'] = int({'eq': x == y, 'lg': x != y, 'lt': x < y, 'le': x <= y, 'gt': x > y, 'ge': x >= y}[op]); continue
        if mn == 's_cselect_b32': wr(ops[0], a(1) if scc else a(2)); continue
        if mn == 's_cselect_b64': wr(ops[0], rd64(ops[1]) if scc else rd64(ops[2])); continue
        if mn.startswith('v_'):
            if mn == 'v_readfirstlane_b32':
                x = vr(ops[1], 0)
                if x is None: raise RuntimeError(f'readfirstlane of an unknown value at {pc - 1}')
                wr(ops[0], x); continue
            if mn.startswith('v_cmp_'):
                x, y = vr(ops[1], 0), vr(ops[2], 1)
                r = None if x is None or y is None else int({'le': x <= y, 'lt': x < y, 'eq': x == y, 'gt': x > y, 'ge': x >= y}[mn.split('_')[2]])
                dst = ops[0]
                if dst in ('vcc_lo', 'vcc'): st['vcc'] = r if r is not None else 0
                elif dst.startswith('s'): wr(dst, r or 0)
                continue
            d = re.fullmatch(r'v(\d+)', ops[0])
            if not d: continue
            x = [vr(o, j) for j, o in enumerate(ops[1:4])]
            r = None
            if all(t is not None for t in x[:2] if t is not None) and None not in x[:max(1, len(ops) - 1 if len(ops) <= 3 else 2)]:
                try:
                    if mn == 'v_mov_b32_e32': r = x[0]
                    elif mn.startswith('v_and_b32'): r = x[0] & x[1]
                    elif mn == 'v_lshrrev_b32_e32': r = x[1] >> (x[0] & 31)
                    elif mn == 'v_lshlrev_b32_e32': r = (x[1] << (x[0] & 31)) & MASK
                    elif mn == 'v_add_nc_u32_e32': r = (x[0] + x[1]) & MASK
                    elif mn.startswith('v_sub_nc_u32'): r = (x[0] - x[1]) & MASK
                    elif mn.startswith('v_subrev_nc_u32'): r = (x[1] - x[0]) & MASK
                    elif mn == 'v_mul_lo_u32': r = (x[0] * x[1]) & MASK
                    elif mn == 'v_mul_hi_u32': r = (x[0] * x[1]) >> 32
                    elif mn.startswith('v_mul_u32_u24'): r = ((x[0] & 0xffffff) * (x[1] & 0xffffff)) & MASK
                    elif mn == 'v_cvt_f32_u32_e32': r = u32f(float(x[0]))
                    elif mn == 'v_cvt_u32_f32_e32':
                        f = f32(x[0]); r = 0 if f != f or f <= 0 else min(int(f), MASK)
                    elif mn == 'v_rcp_iflag_f32': f = f32(x[0]); r = u32f(1.0 / f if f else float('inf'))
                    elif mn == 'v_mul_f32_e32': r = u32f(f32(x[0]) * f32(x[1]))
                    elif mn.startswith('v_cndmask_b32'): r = x[1] if ((rd(ops[3]) if len(ops) > 3 else st['vcc']) & 1) else x[0]
                except (TypeError, OverflowError):
                    r = None
            v[int(d.group(1)) + 256 * ((msb[0] >> 6) & 3)] = r
            continue
        raise RuntimeError(f'unhandled {mn} {ops} at {pc - 1}')
    return ev, steps

per = {}
for wy in range(4):
    for wx in range(4):
        for w in range(4):
            per[(wx, wy, w)] = run(wx, wy, w)[0]
bad = 0
def cnt(evs, kind, bid): return sum(1 for e in evs if e == (kind, bid))
print(f'{path}: M={M} N={N} K={K}, cluster ({CX},{CY}) of a {GX}x{GY} persistent grid: 64 waves emulated')
for wy in range(4):
    for wx in range(4):
        sig1 = [cnt(per[(wx, wy, w)], 'sig', -1) for w in range(4)]; wai1 = [cnt(per[(wx, wy, w)], 'wait', -1) for w in range(4)]
        if len(set(sig1 + wai1)) != 1:
            bad += 1; print(f'  WG ({wx},{wy}): workgroup barrier -1 signal {sig1} wait {wai1}: UNBALANCED') if bad < 8 else None
w3 = {k: cnt(e, 'wait', -3) for k, e in per.items()}
if len(set(w3.values())) != 1:
    bad += 1; print('  cluster barrier -3 waits differ between waves:', sorted(set(w3.values())))
phases = next(iter(w3.values()))
for wy in range(4):
    for wx in range(4):
        s3 = [cnt(per[(wx, wy, w)], 'sig', -3) for w in range(4)]
        if sum(s3) != phases:
            bad += 1; print(f'  WG ({wx},{wy}): cluster signals per wave {s3} (sum {sum(s3)}) vs {phases} phases: UNBALANCED') if bad < 8 else None
        for w in range(4):
            k = 0; seen = 0
            for e in per[(wx, wy, w)]:
                if e == ('sig', -3): seen += 1
                if e == ('wait', -3):
                    k += 1
                    if s3[w] and seen < k:
                        bad += 1; print(f'  WG ({wx},{wy}) wave {w}: cluster wait #{k} before its own signal #{k}') if bad < 8 else None
                        break
print(f'  workgroup barrier -1 per wave: {sorted(set(cnt(e, "sig", -1) for e in per.values()))}; cluster phases: {phases}; '
      f'signalling waves per WG: {sorted(set(tuple(w for w in range(4) if cnt(per[(x, y, w)], "sig", -3)) for x in range(4) for y in range(4)))}')
print('  BARRIER CHECK:', 'PASS' if not bad else f'FAIL ({bad})')

