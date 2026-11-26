set -u
cd "$SRC"
O="$W/rcbin"; mkdir -p $O/en
A="$CARGO_TARGET_DIR/release/amdc"; CL=/opt/rocm/llvm/bin/clang
cargo build --release --bin amdc -j 32 > $W/build.log 2>&1
H="-x hip -O2 -w --offload-arch=gfx1250 --rocm-path=/opt/rocm -std=c++17 -Itests/gpu -L/opt/rocm/lib -lamdhip64 -Wl,-rpath,/opt/rocm/lib"
[ -x $O/own_host_d ] && [ $O/own_host_d -nt tests/gpu/g1250_f4own_host.cpp ] || mxbuild /opt/rocm/bin/amdclang++ $H tests/gpu/g1250_f4own_host.cpp -o $O/own_host_d || { echo HOST-BUILD-FAIL; exit 6; }
[ -n "${IDLE_GPU:-}" ] || { echo NO-IDLE-GPU; exit 7; }
V=exp_gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_pad272_persist_static_vloop_vcarry_vlite_wo2_mode2_msbg_sshuf_row1
echo "GPU $IDLE_GPU: HW confirmation of the fixed carry variants (CHECK_ROWS=256)"
for v in ${V} ${V}_vsch ${V}_vrow1_op1_op1m_vsch ${V}_vrow1_op1b_vsch; do
  $A emit $v --target gfx1250 --backend=own --out $O/en/f.s > $O/en/f.log 2>&1 || { echo "EMIT-FAIL ${v: -24}: $(head -2 $O/en/f.log | cut -c1-300)"; exit 4; }
  $CL -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx1250 -mcode-object-version=6 -o $O/en/f.co $O/en/f.s 2>/dev/null || exit 5
  for sh in "4096 1024 4096" "4096 4096 2048" "8192 8192 8192" "16384 16384 4096" "16384 16384 8192"; do
    set -- $sh
    pe=""; case "$1 $2" in "4096 1024") pe="PERSIST=16";; esac
    gpurun timeout 90 env PROBE_WATCHDOG_S=30 CLUSTER=4,4 SCALE_SHUF=1 OUT_BF16=1 BPRESHUF=1 CHECK_ROWS=256 MISMAP=1 $pe $O/own_host_d $O/en/f.co $v $1 $2 $3 2 256 256 128 > $O/en/f.out 2>&1
    r=$(grep -E '^\{"host"' $O/en/f.out | head -1 | sed -E 's/.*"bad":([0-9]+).*/bad=\1/')
    echo "${v: -24} $sh $pe: ${r:-NO-RESULT}"
    case "$r" in bad=0) ;; *) echo "ANOMALY: stop"; grep -E 'mismatch' $O/en/f.out | head -10 | cut -c1-200; awk '/^  row/ { nz=0; for (i=3;i<=NF;i++) if ($i+0 != 0) nz=1; if (nz) print }' $O/en/f.out | head -12 | cut -c1-300; exit 9 ;; esac
  done
  sleep 10
done