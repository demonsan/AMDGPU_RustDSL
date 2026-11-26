set -u
cd "$SRC"
O="$W/rcbin"; mkdir -p $O/en
A="$CARGO_TARGET_DIR/release/amdc"; CL=/opt/rocm/llvm/bin/clang
cargo build --release --bin amdc -j 32 > $W/build.log 2>&1
H="-x hip -O2 -w --offload-arch=gfx1250 --rocm-path=/opt/rocm -std=c++17 -Itests/gpu -L/opt/rocm/lib -lamdhip64 -Wl,-rpath,/opt/rocm/lib -pthread"
[ -x $O/own_host_d ] && [ $O/own_host_d -nt tests/gpu/g1250_f4own_host.cpp ] || mxbuild /opt/rocm/bin/amdclang++ $H tests/gpu/g1250_f4own_host.cpp -o $O/own_host_d || { echo HOST-BUILD-FAIL; exit 6; }
[ -n "${IDLE_GPU:-}" ] || { echo NO-IDLE-GPU; exit 7; }
V0=exp_gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_pad272_persist_static_vloop_vcarry_vlite_wo2
B=gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_sp3_wo2_sega
echo "GPU $IDLE_GPU: 3 x 3 band comparison + control at 16384 16384 8192 (band 8192..10239 + 256 sampled rows)"
for pair in "op1b_vsch:${V0}_mode2_msbg_sshuf_row1_vrow1_op1b_vsch" "R1_mode0:${V0}_msbg_sshuf_row1_vrow1_op1b_vsch" "R2_novsch:${V0}_mode2_msbg_sshuf_row1_vrow1_op1b" "P_S3_ctrl:${B}"; do
  lbl=${pair%%:*}; v=${pair#*:}
  $A emit $v --target gfx1250 --backend=own --out $O/en/c.s > $O/en/c.log 2>&1 || { echo "EMIT-FAIL $lbl"; continue; }
  $CL -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx1250 -mcode-object-version=6 -o $O/en/c.co $O/en/c.s 2>/dev/null || exit 5
  for run in 1 2 3; do
    gpurun timeout 1500 env PROBE_WATCHDOG_S=30 CLUSTER=4,4 SCALE_SHUF=1 OUT_BF16=1 BPRESHUF=1 CHECK_BAND=1 CHECK_BAND0=8192 CHECK_ROWS=2048 CHECK_SAMPLED_TOO=1 $O/own_host_d $O/en/c.co $v 16384 16384 8192 1 256 256 128 > $O/en/c.out 2>&1
    bandbad=$(grep -E '^band check' $O/en/c.out | sed -E 's/.*columns: ([0-9]+) wrong.*/\1/')
    blocks=$(grep -E '^footprint' $O/en/c.out | sed -E 's/footprint: ([0-9]+) blocks.*/\1/')
    samp=$(grep -E '^\{"host"' $O/en/c.out | tail -1 | sed -E 's/.*"bad":([0-9]+).*/\1/')
    tr=$(grep -E '^  block' $O/en/c.out | sed -E 's/.*tile row ([0-9]+), tile col ([0-9]+).*/\1:\2/' | sort -u | head -6 | tr '\n' ' ')
    echo "$lbl run $run: band wrong=${bandbad:-?} blocks=${blocks:-?} sampled wrong=${samp:-?} tiles(row:col)= $tr"
    sleep 10
  done
done