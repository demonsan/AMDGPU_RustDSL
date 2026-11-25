set -u
cd "$SRC"
O="$W/rcbin"; mkdir -p $O/en
A="$CARGO_TARGET_DIR/release/amdc"; CL=/opt/rocm/llvm/bin/clang
cargo build --release --bin amdc -j 32 > $W/build.log 2>&1
B=gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_sp3_wo2_sega
$A emit $B --target gfx1250 --backend=own --out $O/en/kd.s > $O/en/kd.log 2>&1 || { echo EMIT-FAIL; exit 4; }
$CL -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx1250 -mcode-object-version=6 -o $O/en/kd.co $O/en/kd.s 2>/dev/null || exit 5
VD=$BASE/vendor/gfx1250/f4gemm
cat > $O/kd.py <<'EOF'
import struct, subprocess, sys
def kd(co, label):
    out = subprocess.run(['/opt/rocm/llvm/bin/llvm-readelf', '-sW', co], capture_output=True, text=True).stdout
    syms = [l.split() for l in out.splitlines() if '.kd' in l]
    for s in syms:
        name = s[-1]
        subprocess.run(['/opt/rocm/llvm/bin/llvm-objcopy', '-O', 'binary', '--only-section=.rodata', co, '/tmp/rodata.bin'])
        data = open('/tmp/rodata.bin', 'rb').read()
        # the kd symbol value is an address in .rodata: take the first 64 bytes at the symbol's offset within .rodata
        sec = subprocess.run(['/opt/rocm/llvm/bin/llvm-readelf', '-SW', co], capture_output=True, text=True).stdout
        base = 0
        for l in sec.splitlines():
            if '.rodata' in l:
                f = l.replace('[', ' ').replace(']', ' ').split()
                base = int(f[f.index('.rodata') + 2], 16)
        off = int(s[1], 16) - base
        d = data[off:off+64]
        g, p, ka = struct.unpack_from('<III', d, 0)
        r3, r1, r2, kcp = struct.unpack_from('<IIIH', d, 44)
        print(f'{label} {name[:60]}: lds={g} private={p} kernarg={ka} rsrc3={r3:#010x} rsrc1={r1:#010x} rsrc2={r2:#010x} code_props={kcp:#06x}')
kd(sys.argv[1], sys.argv[2])
EOF
for f in f4gemm_bf16_mxfp4_BpreShuffle_256x256_4x4_ps f4gemm_bf16_mxfp4_ABpreShuffle_256x256_4x4_ps; do python3 $O/kd.py $VD/$f.co vendor_${f:20:6} 2>&1 | head -3; done
python3 $O/kd.py $O/en/kd.co ours_p_s3 2>&1 | head -3
grep -E '^\s*\.amdhsa_' $O/en/kd.s | head -40