set -u
cd "$SRC"
O="$W/rcbin"; mkdir -p $O/en
A="$CARGO_TARGET_DIR/release/amdc"; CL=/opt/rocm/llvm/bin/clang
cargo build --release --bin amdc -j 32 > $W/build.log 2>&1
H="-x hip -O2 -w --offload-arch=gfx1250 --rocm-path=/opt/rocm -std=c++17 -Itests/gpu -L/opt/rocm/lib -lamdhip64 -Wl,-rpath,/opt/rocm/lib -pthread"
[ -x $O/own_host_d ] && [ $O/own_host_d -nt tests/gpu/g1250_f4own_host.cpp ] || mxbuild /opt/rocm/bin/amdclang++ $H tests/gpu/g1250_f4own_host.cpp -o $O/own_host_d || { echo HOST-BUILD-FAIL; exit 6; }
[ -n "${IDLE_GPU:-}" ] || { echo NO-IDLE-GPU; exit 7; }
V0=exp_gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_pad272_persist_static_vloop_vcarry_vlite_wo2
echo "GPU $IDLE_GPU: R1 / R2 at 16384 16384 8192: band 8192..10239 + 256 sampled rows"
for pair in "R1_no_mode2:${V0}_msbg_sshuf_row1_vrow1_op1b_vsch" "R2_no_vsch:${V0}_mode2_msbg_sshuf_row1_vrow1_op1b"; do
  lbl=${pair%%:*}; v=${pair#*:}
  $A emit $v --target gfx1250 --backend=own --out $O/en/r.s > $O/en/r.log 2>&1 || { echo "EMIT-FAIL $lbl"; continue; }
  $CL -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx1250 -mcode-object-version=6 -o $O/en/r.co $O/en/r.s 2>/dev/null || exit 5
  gpurun timeout 1500 env PROBE_WATCHDOG_S=30 CLUSTER=4,4 SCALE_SHUF=1 OUT_BF16=1 BPRESHUF=1 CHECK_BAND=1 CHECK_BAND0=8192 CHECK_ROWS=2048 CHECK_SAMPLED_TOO=1 $O/own_host_d $O/en/r.co $v 16384 16384 8192 1 256 256 128 > $O/en/r.out 2>&1
  echo "=== $lbl"
  grep -E '^band check|^footprint' $O/en/r.out | cut -c1-200
  grep -E '^  block' $O/en/r.out | head -8 | cut -c1-200
  grep -E '^  mismatch' $O/en/r.out | head -4 | cut -c1-160
  grep -E '^\{"host"' $O/en/r.out | sed -E 's/"kernel":"[^"]*",//' | cut -c1-240
  sleep 10
done