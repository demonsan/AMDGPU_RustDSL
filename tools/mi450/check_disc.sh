set -u
cd "$SRC"
O="$W/rcbin"; mkdir -p $O/en
A="$CARGO_TARGET_DIR/release/amdc"; CL=/opt/rocm/llvm/bin/clang
cargo build --release --bin amdc -j 32 > $W/build.log 2>&1
H="-x hip -O2 -w --offload-arch=gfx1250 --rocm-path=/opt/rocm -std=c++17 -Itests/gpu -L/opt/rocm/lib -lamdhip64 -Wl,-rpath,/opt/rocm/lib"
[ -x $O/own_host_d ] && [ $O/own_host_d -nt tests/gpu/g1250_f4own_host.cpp ] || mxbuild /opt/rocm/bin/amdclang++ $H tests/gpu/g1250_f4own_host.cpp -o $O/own_host_d || { echo HOST-BUILD-FAIL; exit 6; }
[ -n "${IDLE_GPU:-}" ] || { echo NO-IDLE-GPU; exit 7; }
V=exp_gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_pad272_persist_static_vloop_vcarry_vlite_wo2_mode2_msbg_sshuf_row1_vrow1
echo "GPU $IDLE_GPU: discriminators D1 / D2 on op1b_vsch at 16384 16384 8192 (CHECK_ROWS=256)"
for v in ${V}_op1b_vsch_dsc1 ${V}_op1b_vsch_dsc2; do
  $A emit $v --target gfx1250 --backend=own --out $O/en/d.s > $O/en/d.log 2>&1 || { echo "EMIT-FAIL ${v: -14}: $(head -2 $O/en/d.log | cut -c1-300)"; continue; }
  $CL -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx1250 -mcode-object-version=6 -o $O/en/d.co $O/en/d.s 2>/dev/null || exit 5
  gpurun timeout 90 env PROBE_WATCHDOG_S=30 CLUSTER=4,4 SCALE_SHUF=1 OUT_BF16=1 BPRESHUF=1 CHECK_ROWS=256 MISMAP=1 $O/own_host_d $O/en/d.co $v 16384 16384 8192 2 256 256 128 > $O/en/d.out 2>&1
  r=$(grep -E '^\{"host"' $O/en/d.out | head -1 | sed -E 's/.*"bad":([0-9]+).*/bad=\1/')
  echo "${v: -14}: ${r:-NO-RESULT}"
  grep -E 'mismatch' $O/en/d.out | head -3 | cut -c1-160
  awk '/^  row/ { nz=0; for (i=3;i<=NF;i++) if ($i+0 != 0) nz=1; if (nz) print }' $O/en/d.out | head -6 | cut -c1-260
  sleep 10
done