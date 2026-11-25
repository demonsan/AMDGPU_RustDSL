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
mk() { name=$1; shift; cp $O/en/k0.s $O/en/$name.s; for kv in "$@"; do k=${kv%%=*}; v=${kv#*=}; sed -i -E "s/^([[:space:]]*\.amdhsa_$k )[0-9]+/\1$v/" $O/en/$name.s; done; $CL -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx1250 -mcode-object-version=6 -o $O/en/$name.co $O/en/$name.s 2>$O/en/$name.err || { echo "ASM-FAIL $name: $(head -2 $O/en/$name.err)"; return 1; }; echo "$name: $(words $O/en/$name.co)"; }
mk base
mk pref255 inst_pref_size=255
mk pref63 inst_pref_size=63
mk pref16 inst_pref_size=16
mk den0 float_denorm_mode_32=0
[ -n "${IDLE_GPU:-}" ] || { echo NO-IDLE-GPU; exit 7; }
echo "GPU $IDLE_GPU: bit-exact check of pref255 / den0"
for v in pref255 den0; do
  for sh in "4096 4096 2048" "8192 8192 8192" "16384 16384 4096"; do
    set -- $sh
    r=$(gpurun timeout 90 env PROBE_WATCHDOG_S=30 CLUSTER=4,4 SCALE_SHUF=1 OUT_BF16=1 BPRESHUF=1 CHECK_ROWS=32 $O/own_host_d $O/en/$v.co $B $1 $2 $3 2 256 256 128 2>&1 | grep -E '^\{"host"|REFUSED|HANG|FAIL|timeout|rror' | head -1 | cut -c1-600 | sed -E 's/.*"bad":([0-9]+).*/bad=\1/')
    echo "$v $sh: ${r:-NO-RESULT}"
    case "$r" in bad=0) ;; *) echo "ANOMALY: stop"; exit 9 ;; esac
  done
  sleep 10
done