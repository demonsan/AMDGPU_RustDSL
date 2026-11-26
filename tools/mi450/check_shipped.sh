set -u
cd "$SRC"
O="$W/rcbin"; mkdir -p $O/en
A="$CARGO_TARGET_DIR/release/amdc"; CL=/opt/rocm/llvm/bin/clang
cargo build --release --bin amdc -j 32 > $W/build.log 2>&1
H="-x hip -O2 -w --offload-arch=gfx1250 --rocm-path=/opt/rocm -std=c++17 -Itests/gpu -L/opt/rocm/lib -lamdhip64 -Wl,-rpath,/opt/rocm/lib -pthread"
[ -x $O/own_host_d ] && [ $O/own_host_d -nt tests/gpu/g1250_f4own_host.cpp ] || mxbuild /opt/rocm/bin/amdclang++ $H tests/gpu/g1250_f4own_host.cpp -o $O/own_host_d || { echo HOST-BUILD-FAIL; exit 6; }
[ -x $O/mla_host_d ] && [ $O/mla_host_d -nt tests/gpu/g1250_mla_host.cpp ] || mxbuild /opt/rocm/bin/amdclang++ $H tests/gpu/g1250_mla_host.cpp -o $O/mla_host_d || { echo MLA-HOST-BUILD-FAIL; exit 6; }
[ -n "${IDLE_GPU:-}" ] || { echo NO-IDLE-GPU; exit 7; }
PCC=gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry
echo "GPU $IDLE_GPU: shipped mode-2 kernels, new default wait model: GEMM band (rows 8192..10239) + 256 sampled rows at 16384 16384 8192, 3 runs each; MLA ws / ws2 / ws4 with the MLA host, 3 runs each"
gemm() {
  lbl=$1; v=$2; obf=$3; bpre=$4
  $A emit $v --target gfx1250 --backend=own --out $O/en/g.s > $O/en/g.log 2>&1 || { echo "EMIT-FAIL $lbl: $(head -2 $O/en/g.log | cut -c1-200)"; return; }
  $CL -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx1250 -mcode-object-version=6 -o $O/en/g.co $O/en/g.s 2>/dev/null || exit 5
  for run in 1 2 3; do
    gpurun timeout 1500 env PROBE_WATCHDOG_S=30 CLUSTER=4,4 SCALE_SHUF=1 OUT_BF16=$obf BPRESHUF=$bpre CHECK_BAND=1 CHECK_BAND0=8192 CHECK_ROWS=2048 CHECK_SAMPLED_TOO=1 $O/own_host_d $O/en/g.co $v 16384 16384 8192 1 256 256 128 > $O/en/g.out 2>&1
    bandbad=$(grep -E '^band check' $O/en/g.out | sed -E 's/.*columns: ([0-9]+) wrong.*/\1/')
    samp=$(grep -E '^\{"host"' $O/en/g.out | tail -1 | sed -E 's/.*"bad":([0-9]+).*/\1/')
    echo "$lbl run $run: band wrong=${bandbad:-?} sampled wrong=${samp:-?}"
    sleep 10
  done
}
gemm PCC_S_V2_f32 ${PCC}_sshuf_row1_static_spread_split_mode2_msbg 0 0
gemm PCC_BF16_S_V2_diag ${PCC}_bf16_cw128_diag_sshuf_row1_static_spread_split_mode2_msbg 1 1
gemm PCC_BF16_P_S_pad272 ${PCC}_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg 1 1
gemm PCC_BF16_P_S3 ${PCC}_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_sp3_wo2_sega 1 1
for k in mla_g1250_qh16_ws mla_g1250_qh16_ws2 mla_g1250_qh16_ws4; do
  $A emit $k --target gfx1250 --backend=own --out $O/en/m.s > $O/en/m.log 2>&1 || { echo "EMIT-FAIL $k: $(head -2 $O/en/m.log | cut -c1-200)"; continue; }
  $CL -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx1250 -mcode-object-version=6 -o $O/en/m.co $O/en/m.s 2>/dev/null || exit 5
  for run in 1 2 3; do
    r=$(gpurun timeout 300 env PROBE_WATCHDOG_S=30 CHECK_B=16 $O/mla_host_d $O/en/m.co $k 16 8192 16 20 2>&1 | grep -E 'MLA_OK|MLA_FAIL|mismatch|us' | head -3 | tr '\n' ' ' | cut -c1-260)
    echo "$k run $run: $r"
    sleep 10
  done
done
