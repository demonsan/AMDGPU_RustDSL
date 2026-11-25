set -u
cd "$SRC"
O="$W/rcbin"; mkdir -p $O/en
A="$CARGO_TARGET_DIR/release/amdc"; CL=/opt/rocm/llvm/bin/clang
cargo build --release --bin amdc -j 32 > $W/build.log 2>&1
H="-x hip -O2 -w --offload-arch=gfx1250 --rocm-path=/opt/rocm -std=c++17 -Itests/gpu -L/opt/rocm/lib -lamdhip64 -Wl,-rpath,/opt/rocm/lib"
[ -x $O/own_host_d ] && [ $O/own_host_d -nt tests/gpu/g1250_f4own_host.cpp ] || mxbuild /opt/rocm/bin/amdclang++ $H tests/gpu/g1250_f4own_host.cpp -o $O/own_host_d || { echo HOST-BUILD-FAIL; exit 6; }
B=gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_sp3_wo2_sega
$A emit $B --target gfx1250 --backend=own --out $O/en/k0.s > $O/en/k0.log 2>&1 || { echo EMIT-FAIL; exit 4; }
words() { python3 - "$1" <<'EOF'
import subprocess, struct, re, sys
co = sys.argv[1]
syms = subprocess.run(['/opt/rocm/llvm/bin/llvm-readelf','-sW',co],capture_output=True,text=True).stdout
secs = subprocess.run(['/opt/rocm/llvm/bin/llvm-readelf','-SW',co],capture_output=True,text=True).stdout
data = open(co,'rb').read()
for l in syms.splitlines():
    if l.strip().endswith('.kd'):
        addr = int(l.split()[1],16)
        for s in secs.splitlines():
            m = re.match(r'\s*\[\s*\d+\]\s+(\S+)\s+\S+\s+([0-9a-f]+)\s+([0-9a-f]+)\s+([0-9a-f]+)', s)
            if m:
                a, o, sz = int(m.group(2),16), int(m.group(3),16), int(m.group(4),16)
                if a <= addr < a + sz:
                    w = struct.unpack('<16I', data[o+addr-a:o+addr-a+64])
                    print('rsrc3=%#x rsrc1=%#x rsrc2=%#x preload=%#x' % (w[11], w[12], w[13], w[14])); sys.exit()
EOF
}
mk() { name=$1; shift; cp $O/en/k0.s $O/en/$name.s; for kv in "$@"; do k=${kv%%=*}; v=${kv#*=}; if grep -q "^[[:space:]]*\.amdhsa_$k " $O/en/$name.s; then sed -i -E "s/^([[:space:]]*\.amdhsa_$k )[0-9]+/\1$v/" $O/en/$name.s; else sed -i -E "s/^([[:space:]]*\.amdhsa_next_free_vgpr .*)/\1\n    .amdhsa_$k $v/" $O/en/$name.s; fi; done; $CL -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx1250 -mcode-object-version=6 -o $O/en/$name.co $O/en/$name.s 2>$O/en/$name.err || { echo "ASM-FAIL $name: $(head -2 $O/en/$name.err)"; return 1; }; echo "$name: $(words $O/en/$name.co)"; }
mk base
for v in 1 2 8 63 128 255; do mk p$v inst_pref_size=$v; done
grep -n 'inst_pref' $O/en/p255.s | head -3
cat $O/en/p255.err | head -3