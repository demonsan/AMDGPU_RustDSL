#!/usr/bin/env python3
"""gfx1250 disassembly -> normalized instruction stream (the first stage of the gfx1250 exact lifter; docs/exact-mode.md).

Input: `llvm-objdump -d --mcpu=gfx1250` text of one kernel (node toolchain). Output: JSON lines, one instruction each:
    {"addr", "words": [hex dwords], "op", "args": [operands, physical register names], "mods": [modifiers], "cls", "raw": bool, ...}

What the objdump text does not give directly is made explicit here:
- VGPR banking: gfx1250 addresses 1024 VGPRs through `s_set_vgpr_msb`; objdump prints the encoded register and the physical one in a
  comment (`v[64:67] /*v[832:835]*/`). The stream carries the PHYSICAL register; the encoded one stays in `enc_args`.
- Words the disassembler cannot print (`.long`): instructions are rebuilt from the raw dwords. A tensor-data-mover instruction (VIMAGE
  encoding, op field 196 / 197) is 3 dwords; its third dword is usually mis-decoded as a 4-byte VOPC by objdump, so it is re-absorbed here.
  Decoded fields: op, cpol (th = dword1[22:20], scope = dword1[19:18]), SGPR groups g0..g3 (dword2 bytes, 0x7C = none). Any other `.long`
  run is kept as an opaque RAW instruction with the words of the following mis-decoded line absorbed when its encoding says so.

    python3 tools/isa_parse_gfx1250.py kernel.dis [--out kernel.jsonl] [--summary]
"""
import json, re, sys, collections

LINE = re.compile(r'^\t(?P<op>[a-z_0-9.]+)(?P<rest>.*?)\s*// (?P<addr>[0-9A-F]+): (?P<words>[0-9A-F ]+?)(?:\s*<.*>)?$')
# TDM ops of the VIMAGE encoding (bits [31:26] = 0b110100), op field [21:14]
TDM_OPS = {196: 'tensor_load_to_lds', 197: 'tensor_store_from_lds'}
NULL_SGPR = 0x7C


def split_args(s):
    """Top-level comma split that keeps `/*..*/` comments and brackets with their operand."""
    out, cur, depth, i = [], '', 0, 0
    while i < len(s):
        if s.startswith('/*', i):
            j = s.find('*/', i)
            cur += s[i:j + 2]
            i = j + 2
            continue
        c = s[i]
        if c in '[(':
            depth += 1
        elif c in '])':
            depth -= 1
        if c == ',' and depth == 0:
            out.append(cur.strip())
            cur = ''
        else:
            cur += c
        i += 1
    if cur.strip():
        out.append(cur.strip())
    return out


def phys(tok):
    """(physical, encoded) register spelling of one operand token."""
    m = re.match(r'^(?P<enc>\S+?)\s*/\*(?P<phys>[vsa]\[?[0-9:]+\]?(\.[lh])?)\*/$', tok)
    if m:
        return m.group('phys'), m.group('enc')
    m = re.match(r'^(?P<enc>\S+)/\*Invalid register.*\*/$', tok)
    if m:
        return m.group('enc'), m.group('enc')
    return tok, tok


def classify(op):
    for pre, c in [('v_wmma', 'wmma'), ('v_swmmac', 'wmma'), ('tensor_', 'tdm'), ('s_wait_', 'wait'), ('s_barrier', 'barrier'), ('ds_', 'lds'),
                   ('global_load_async', 'async'), ('global_', 'global'), ('buffer_', 'buffer'), ('s_load', 'smem'), ('s_buffer_load', 'smem'),
                   ('s_prefetch', 'prefetch'), ('s_cbranch', 'branch'), ('s_branch', 'branch'), ('s_set_vgpr_msb', 'msb'), ('s_setreg', 'hwreg'),
                   ('s_getreg', 'hwreg'), ('s_nop', 'nop'), ('v_nop', 'nop'), ('s_endpgm', 'end'), ('v_', 'valu'), ('s_', 'salu')]:
        if op.startswith(pre):
            return c
    return 'other'


def decode_tdm(w0, w1, w2):
    if (w0 >> 26) != 0b110100:
        return None
    opn = (w0 >> 14) & 0xFF
    if opn not in TDM_OPS:
        return None
    g = [(w2 >> (8 * k)) & 0xFF for k in range(4)]
    return dict(op=TDM_OPS[opn], cpol=dict(th=(w1 >> 20) & 7, scope=(w1 >> 18) & 3), g0=f's{g[0]}', g1=f's{g[1]}',
                g2=None if g[2] == NULL_SGPR else f's{g[2]}', g3=None if g[3] == NULL_SGPR else f's{g[3]}')


SWMMA = 'v_wmma_scale_f32_32x16x128_f4'


def _swmma_key(w):
    # the fused scaled WMMA's 4 dwords without the register fields (ld_scale dword1: scale sources [17:0]; WMMA dword2: vdst [7:0],
    # dword3: src0 / src1 / src2 [26:0]) and with Inst{78} (dword2 bit 14) set: the modifier bits only
    return (w[0], w[1] & ~0x3FFFF, (w[2] | 0x4000) & ~0xFF, w[3] & ~0x7FFFFFF)


def rejoin_scaled_wmma(recs):
    """objdump decodes the 16-byte `v_wmma_scale_f32_32x16x128_f4` only when Inst{78} (dword2 bit 14) is set; with it clear it prints the
    8-byte `v_wmma_ld_scale_paired_b32`, a `.long 0xcc88....` and a garbage line holding dword3. Re-join those four words into the fused
    instruction: operands from the register fields, the modifiers from a correctly decoded instance with the same non-register bits."""
    mods_of = {}
    for r in recs:
        if r['op'] == SWMMA and len(r['words']) == 4:
            ops = [x.strip() for x in r['rest'].split(',')]
            if len(ops) == 6:
                last = ops[5].split()
                mods_of.setdefault(_swmma_key(r['words']), ' '.join(last[1:]))
    out = []
    i = 0
    n_fixed = 0
    while i < len(recs):
        r = recs[i]
        nxt = recs[i + 1] if i + 1 < len(recs) else None
        nn = recs[i + 2] if i + 2 < len(recs) else None
        if (r['op'] == 'v_wmma_ld_scale_paired_b32' and len(r['words']) == 2 and nxt and nxt['op'] == '.long' and len(nxt['words']) == 1
                and (nxt['words'][0] >> 16) == 0xCC88 and not (nxt['words'][0] >> 14) & 1 and nn and len(nn['words']) == 1):
            w = [r['words'][0], r['words'][1], nxt['words'][0], nn['words'][0]]
            key = _swmma_key(w)
            if key not in mods_of:
                raise SystemExit(f"rejoin_scaled_wmma: no correctly decoded instance with the modifier bits of the words at {r['addr']:#x}: " + ' '.join(f'{x:08X}' for x in w))
            v = lambda f: f - 256
            d, a, bb, c = w[2] & 0xFF, v(w[3] & 0x1FF), v((w[3] >> 9) & 0x1FF), v((w[3] >> 18) & 0x1FF)
            s0, s1 = v(w[1] & 0x1FF), v((w[1] >> 9) & 0x1FF)
            mods = mods_of[key]
            rest = f'v[{d}:{d + 15}], v[{a}:{a + 15}], v[{bb}:{bb + 7}], v[{c}:{c + 15}], v{s0}, v{s1}' + (f' {mods}' if mods else '')
            out.append(dict(addr=r['addr'], op=SWMMA, rest=rest, words=w, rejoined=True))
            n_fixed += 1
            i += 3
            continue
        out.append(r)
        i += 1
    if n_fixed:
        import sys
        print(f'rejoin_scaled_wmma: {n_fixed} fused scaled WMMAs re-joined (Inst{{78}} = 0)', file=sys.stderr)
    return out


def parse(text):
    lines = [l for l in text.splitlines() if l.startswith('\t') and '//' in l]
    recs = []
    for l in lines:
        m = LINE.match(l)
        if not m:
            continue
        recs.append(dict(addr=int(m.group('addr'), 16), op=m.group('op'), rest=m.group('rest').strip(), words=[int(w, 16) for w in m.group('words').split()]))
    # (the Inst{78} = 0 scaled WMMAs stay as the ld_scale_paired record + the matrix half's raw words: the front end's `decode_vop3px2`
    # decodes them with the MSB state)
    out = []
    i = 0
    while i < len(recs):
        r = recs[i]
        if r['op'] == '.long':
            w0 = r['words'][0]
            nxt = recs[i + 1] if i + 1 < len(recs) else None
            nn = recs[i + 2] if i + 2 < len(recs) else None
            # a 3-dword TDM: .long w0, .long w1, then a mis-decoded 4-byte line holding w2
            # (dword1 may itself decode as a 4-byte instruction, e.g. 0x00000000)
            if nxt and len(nxt['words']) == 1 and nn and len(nn['words']) == 1:
                t = decode_tdm(w0, nxt['words'][0], nn['words'][0])
                if t:
                    out.append(dict(addr=r['addr'], words=[w0, nxt['words'][0], nn['words'][0]], op=t['op'], args=[a for a in (t['g0'], t['g1'], t['g2'], t['g3']) if a],
                                    mods=[f"th:{t['cpol']['th']}", f"scope:{t['cpol']['scope']}"], cls='tdm', raw=True, absorbed=[nxt['op'], nn['op']]))
                    i += 3
                    continue
            # any other undecodable word: kept opaque; a following 1-dword line is absorbed when the run is an 8-byte (VOP3 / VOP3P / VIMAGE...)
            # encoding (bits [31:30] = 0b11 and not SOP*)
            words = [w0]
            if (w0 >> 30) == 0b11 and (w0 >> 28) != 0b1011 and nxt and len(nxt['words']) == 1 and nxt['op'] != '.long':
                words.append(nxt['words'][0])
                out.append(dict(addr=r['addr'], words=words, op='raw', args=[], mods=[], cls='raw', raw=True, absorbed=nxt['op']))
                i += 2
                continue
            out.append(dict(addr=r['addr'], words=words, op='raw', args=[], mods=[], cls='raw', raw=True))
            i += 1
            continue
        toks = split_args(r['rest'])
        args, enc, mods = [], [], []
        for t in toks:
            # modifiers: key:value or bare flags after the operands
            if re.match(r'^[a-z_]+(:[^\s]+)?$', t) and not re.match(r'^(v|s|a|ttmp|vcc|exec|m0|null|scc|off)', t):
                mods.append(t)
                continue
            # `matrix_a_reuse` style trailing flags glued after the last operand
            parts = t.split(' ')
            head = ' '.join(p for p in parts if not re.match(r'^[a-z_]+(:[^\s]+)?$', p) or p.startswith(('v', 's', 'a', 'ttmp', 'vcc', 'exec', 'm0', 'null')) or '/*' in p)
            mods += [p for p in parts if re.match(r'^[a-z_]+:[^\s]+$', p) or p in ('matrix_a_reuse', 'matrix_b_reuse', 'neg_lo:[1,0]', 'offen', 'idxen', 'nt', 'glc', 'slc', 'dlc')]
            p, e = phys(head.strip() if head.strip() else t)
            args.append(p)
            enc.append(e)
        out.append(dict(addr=r['addr'], words=r['words'], op=r['op'], args=args, enc_args=enc, mods=mods, cls=classify(r['op']),
                        text=(r['op'] + ' ' + re.sub(r'\s*/\*.*?\*/', '', r['rest'])).strip(), raw=False))
        i += 1
    fix_msb(out)
    return out


VREG = re.compile(r'^v(\d+)(\.[lh])?$|^v\[(\d+):(\d+)\]$')


def _vbase(tok):
    m = VREG.match(tok)
    if not m:
        return None
    return int(m.group(1)) if m.group(1) else int(m.group(3))


def _targets(out):
    """Branch-target addresses (s_branch / s_cbranch_*: SOPP simm16 in words, from the next instruction)."""
    tg = set()
    for r in out:
        if r['op'].startswith(('s_branch', 's_cbranch')):
            k = r['words'][0] & 0xffff
            k = k - 0x10000 if k >= 0x8000 else k
            tg.add(r['addr'] + 4 + 4 * k)
    return tg


def msb_states(out):
    """The `s_set_vgpr_msb` state in force at each record, by dataflow over the CFG (not layout order): a block starts at the entry,
    at a branch target and after a terminator; its entry state is the common exit state of its predecessors (fall-through and branch
    sources), 0 at the kernel entry. Predecessors that disagree are an error if the block reads VGPRs before its own s_set_vgpr_msb.
    Returns the per-record state list."""
    tg = _targets(out)
    starts = {0}
    for i, r in enumerate(out):
        if r['addr'] in tg:
            starts.add(i)
        if r['op'].startswith(('s_branch', 's_cbranch', 's_endpgm', 's_setpc')) and i + 1 < len(out):
            starts.add(i + 1)
    starts = sorted(starts)
    bend = {s: (starts[k + 1] if k + 1 < len(starts) else len(out)) for k, s in enumerate(starts)}
    at = {out[s]['addr']: s for s in starts}
    succ = {}
    for s in starts:
        last = out[bend[s] - 1]
        op = last['op']
        nx = [bend[s]] if bend[s] < len(out) else []
        if op.startswith('s_branch'):
            k = last['words'][0] & 0xffff; k = k - 0x10000 if k >= 0x8000 else k
            succ[s] = [at[last['addr'] + 4 + 4 * k]]
        elif op.startswith('s_cbranch'):
            k = last['words'][0] & 0xffff; k = k - 0x10000 if k >= 0x8000 else k
            succ[s] = [at[last['addr'] + 4 + 4 * k]] + nx
        elif op.startswith(('s_endpgm', 's_setpc')):
            succ[s] = []
        else:
            succ[s] = nx
    def exit_state(s, e):
        for i in range(s, bend[s]):
            if out[i]['op'] == 's_set_vgpr_msb':
                e = out[i]['words'][0] & 0xff
        return e
    entry = {0: {0}}
    work = [0]
    while work:
        s = work.pop()
        ins = entry[s]
        x = exit_state(s, next(iter(ins))) if len(ins) == 1 else None
        outs = {x} if x is not None else ({exit_state(s, e) for e in ins})
        for t in succ[s]:
            old = entry.get(t, set())
            new = old | outs
            if new != old:
                entry[t] = new; work.append(t)
    st = [0] * len(out)
    for s in starts:
        ins = entry.get(s, {0})
        cur = next(iter(ins)) if len(ins) == 1 else None
        for i in range(s, bend[s]):
            r = out[i]
            if r['op'] == 's_set_vgpr_msb':
                cur = r['words'][0] & 0xff
            elif cur is None and not r.get('raw') and any(_vbase(a) is not None for a in r.get('args', [])):
                raise SystemExit(f"{r['addr']:#x} {r['op']}: predecessors disagree on the s_set_vgpr_msb state {sorted(ins)} at this block")
            st[i] = cur if cur is not None else 0
    return st


def fix_msb(out):
    """objdump tracks `s_set_vgpr_msb` in layout order but forgets it at a branch target: from a label to the next s_set_vgpr_msb it
    prints the ENCODED registers only. Rebuild their physical registers: the MSB state in layout order, and for each (mnemonic, operand
    position) the MSB field it uses, learned from the instructions objdump printed while it knew the state (bank 0 included). An operand
    always in bank 0, also under states where no field is 0, ignores the MSB (the WMMA scale operands). Returns the number fixed."""
    tg = _targets(out)
    cand, zero, cand_ann = {}, {}, {}
    s, tracked = 0, True
    for r in out:
        if r['addr'] in tg:
            tracked = False
        if r['op'] == 's_set_vgpr_msb':
            s, tracked = r['words'][0] & 0xff, True
            continue
        if not tracked or r.get('raw') or 'enc_args' not in r:
            continue
        for k, (a, e) in enumerate(zip(r['args'], r['enc_args'])):
            pa, pe = _vbase(a), _vbase(e)
            if pa is None or pe is None:
                continue
            bank = (pa - pe) // 256
            key = (r['op'], k)
            fit = {f for f in range(4) if (s >> (2 * f)) & 3 == bank}
            cand[key] = cand.get(key, {0, 1, 2, 3}) & fit
            # the evidence of the annotated operands alone (a bank > 0): used when all the evidence contradicts itself (objdump's own MSB
            # tracking can be lost at labels it sees and we do not, and then it prints bank-0 numbers under a non-zero field)
            if bank:
                cand_ann[key] = cand_ann.get(key, {0, 1, 2, 3}) & fit
            zero[key] = zero.get(key, True) and bank == 0
    # the state in force at each record follows the CFG (a block entered by a branch starts with its predecessors' state, not with the
    # last s_set_vgpr_msb in layout order)
    st = msb_states(out)
    tracked, fixed = True, 0
    for i, r in enumerate(out):
        s = st[i]
        r['msb_in'] = s
        if r['addr'] in tg:
            tracked = False
        if r['op'] == 's_set_vgpr_msb':
            tracked = True
            continue
        if s == 0 or r.get('raw') or 'enc_args' not in r:
            continue
        new = list(r['args'])
        for k, e in enumerate(r['enc_args']):
            pe = _vbase(e)
            if pe is None:
                continue
            # in a tracked region objdump's own annotation is authoritative; an unannotated operand there is rebuilt too (objdump can
            # lose its MSB state at labels we do not see, and then prints bank-0 numbers under a non-zero field)
            if tracked and _vbase(r['args'][k]) != pe:
                continue
            key = (r['op'], k)
            fs = cand.get(key) or cand_ann.get(key)
            if (not fs or len({(s >> (2 * f)) & 3 for f in fs}) != 1) and (fs or not zero.get(key, False)):
                # no (or ambiguous) evidence: the VGPR_MSB layout (bits 1:0 src0, 3:2 src1, 5:4 src2, 7:6 vdst / vdata), with the memory
                # operand roles as learned on the vendor kernels (DS: vdst 3, addr 0, data 1; buffer / global: vdst / vdata 3, vaddr 0)
                op = r['op']
                dflt = None
                if op.startswith('v_') and k < 4:
                    dflt = 3 if k == 0 else k - 1
                elif op.startswith('ds_load') or op.startswith('ds_read'):
                    dflt = {0: 3, 1: 0}.get(k)
                elif op.startswith('ds_'):
                    dflt = {0: 0, 1: 1, 2: 2}.get(k)
                elif op.startswith(('global_load', 'flat_load', 'buffer_load')):
                    dflt = {0: 3, 1: 0}.get(k)
                elif op.startswith('buffer_store'):
                    dflt = {0: 3, 1: 0}.get(k)
                elif op.startswith(('global_store', 'flat_store')):
                    dflt = {0: 0, 1: 3}.get(k)
                elif op.startswith(('global_prefetch', 'flat_prefetch')):
                    dflt = {0: 0}.get(k)
                if dflt is not None:
                    fs = {dflt}
            if not fs and zero.get(key):
                continue
            if not fs:
                raise SystemExit(f"{r['addr']:#x} {r['op']}: operand {k} under MSB state {s:#x}: no instance to learn its MSB field")
            banks = {(s >> (2 * f)) & 3 for f in fs}
            if len(banks) != 1:
                raise SystemExit(f"{r['addr']:#x} {r['op']}: operand {k}: MSB field ambiguous ({sorted(fs)}) under state {s:#x}")
            bank = banks.pop()
            if bank:
                m = VREG.match(e)
                new[k] = f'v{pe + 256 * bank}{m.group(2) or ""}' if m.group(1) else f'v[{pe + 256 * bank}:{int(m.group(4)) + 256 * bank}]'
        if new != r['args']:
            r['args'] = new
            r['msb_fixed'] = True
            fixed += 1
    return fixed


def selftest():
    """Synthetic lines built from the public CDNA5 VIMAGE encoding (no vendor content): a TDM load whose dword1 decodes as a 4-byte instruction,
    a banked VGPR operand, an opaque 8-byte run."""
    w0 = (0b110100 << 26) | (196 << 14)                  # DMASK = 0, DIM = 0
    w1 = (2 << 20)                                       # TH = 2, SCOPE = 0, VADDR4 = 0
    w2 = 0x7C7C2420                                      # VADDR0 = s32, VADDR1 = s36, VADDR2 / 3 = NULL
    text = '\n'.join([
        f'\t.long 0x{w0:08x}                       // 000000000100: {w0:08X}',
        f'\tv_cndmask_b32_e32 v0, s0, v0             // 000000000104: {w1:08X}',
        f'\tv_cmp_ge_u16_e32 vcc_lo, s32, v18.l      // 000000000108: {w2:08X}',
        '\tds_load_b128 v[64:67] /*v[832:835]*/, v76 offset:7168 // 00000000010C: DBFC1C00 4000004C',
        '\t.long 0xcc880064                       // 000000000114: CC880064',
        '\tv_min_num_f64_e32 v[1:2], v[8:9], v[8:9] // 000000000118: 1A021108',
        '\ts_endpgm                               // 00000000011C: BFB00000',
    ])
    ins = parse(text)
    assert [x['op'] for x in ins] == ['tensor_load_to_lds', 'ds_load_b128', 'raw', 's_endpgm'], [x['op'] for x in ins]
    t0 = ins[0]
    assert t0['args'] == ['s32', 's36'] and t0['mods'] == ['th:2', 'scope:0'] and t0['words'] == [w0, w1, w2], t0
    assert ins[1]['args'][0] == 'v[832:835]' and ins[1]['enc_args'][0] == 'v[64:67]', ins[1]
    assert ins[2]['words'] == [0xCC880064, 0x1A021108], ins[2]
    print('selftest ok')


def main():
    if '--selftest' in sys.argv:
        return selftest()
    src = sys.argv[1]
    o = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else None
    ins = parse(open(src, encoding='utf-8', errors='replace').read())
    if o:
        with open(o, 'w') as f:
            for x in ins:
                f.write(json.dumps(x) + '\n')
    if '--summary' in sys.argv or not o:
        c = collections.Counter(x['cls'] for x in ins)
        print(f'{len(ins)} instructions; ' + ', '.join(f'{k} {n}' for k, n in c.most_common()))
        raw = collections.Counter((x['op'], tuple(x['mods'])) for x in ins if x['raw'])
        for k, n in raw.most_common(8):
            print(f'  raw {k[0]} {" ".join(k[1])}: {n}')


if __name__ == '__main__':
    main()
