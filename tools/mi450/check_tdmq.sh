set -u
cd "$SRC"
O="$W/rcbin"; mkdir -p $O/en
A="$CARGO_TARGET_DIR/release/amdc"; CL=/opt/rocm/llvm/bin/clang
cargo build --release --bin amdc -j 32 > $W/build.log 2>&1
H="-x hip -O2 -w --offload-arch=gfx1250 --rocm-path=/opt/rocm -std=c++17 -Itests/gpu -L/opt/rocm/lib -lamdhip64 -Wl,-rpath,/opt/rocm/lib"
[ -x $O/own_host_d ] && [ $O/own_host_d -nt tests/gpu/g1250_f4own_host.cpp ] || mxbuild /opt/rocm/bin/amdclang++ $H tests/gpu/g1250_f4own_host.cpp -o $O/own_host_d || { echo HOST-BUILD-FAIL; exit 6; }
[ -n "${IDLE_GPU:-}" ] || { echo NO-IDLE-GPU; exit 7; }
B=gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_sp3_wo2_sega
echo "GPU $IDLE_GPU: bit-exact check of the tdmq variants"
for v in _tdmq22 _tdmq8 _tdmq28 _tdmq16 _ord3_jit6_tdmq22; do
  K=exp_${B}$v
  $A emit $K --target gfx1250 --backend=own --out $O/en/j.s > $O/en/j.log 2>&1 || { echo "EMIT-FAIL $v"; exit 4; }
  $CL -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx1250 -mcode-object-version=6 -o $O/en/j.co $O/en/j.s 2>/dev/null || exit 5
  for sh in "4096 4096 2048" "8192 8192 8192" "16384 16384 4096"; do
    set -- $sh
    r=$(gpurun timeout 90 env PROBE_WATCHDOG_S=30 CLUSTER=4,4 SCALE_SHUF=1 OUT_BF16=1 BPRESHUF=1 CHECK_ROWS=32 $O/own_host_d $O/en/j.co $K $1 $2 $3 2 256 256 128 2>&1 | grep -E '^\{"host"|REFUSED|HANG|FAIL|timeout|rror' | head -1 | cut -c1-600 | sed -E 's/.*"bad":([0-9]+).*/bad=\1/')
    echo "$v $sh: ${r:-NO-RESULT}"
    case "$r" in bad=0) ;; *) echo "ANOMALY: stop"; exit 9 ;; esac
  done
  sleep 10
done