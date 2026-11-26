set -u
cd "$SRC"
O="$W/rcbin"; mkdir -p $O/en
A="$CARGO_TARGET_DIR/release/amdc"; CL=/opt/rocm/llvm/bin/clang
cargo build --release --bin amdc -j 32 > $W/build.log 2>&1
H="-x hip -O2 -w --offload-arch=gfx1250 --rocm-path=/opt/rocm -std=c++17 -Itests/gpu -L/opt/rocm/lib -lamdhip64 -Wl,-rpath,/opt/rocm/lib -pthread"
[ -x $O/own_host_d ] && [ $O/own_host_d -nt tests/gpu/g1250_f4own_host.cpp ] || mxbuild /opt/rocm/bin/amdclang++ $H tests/gpu/g1250_f4own_host.cpp -o $O/own_host_d || { echo HOST-BUILD-FAIL; exit 6; }
[ -n "${IDLE_GPU:-}" ] || { echo NO-IDLE-GPU; exit 7; }
B=gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_sp3_wo2_sega
V=exp_gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_pad272_persist_static_vloop_vcarry_vlite_wo2_mode2_msbg_sshuf_row1_vrow1
F=exp_gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_persist_static_vloop_pre3_vchunk_vfour_mode2_msbg_sshuf_row1_vrow1
echo "GPU $IDLE_GPU: WMMA reuse variants: bit-exact (4096x1024x4096 P16, 8192^3, 16384^2 x 4096) + band at 16384^2 x 8192; stop at the first wrong element / anomaly"
chk() {
  lbl=$1; v=$2; envs=$3; mode=$4
  env $envs $A emit $v --target gfx1250 --backend=own --out $O/en/c.s > $O/en/c.log 2>&1 || { echo "EMIT-FAIL $lbl: $(head -2 $O/en/c.log | cut -c1-200)"; exit 4; }
  $CL -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx1250 -mcode-object-version=6 -o $O/en/c.co $O/en/c.s 2>/dev/null || exit 5
  for sh in "4096 1024 4096" "8192 8192 8192" "16384 16384 4096"; do
    set -- $sh
    pe=""; case "$1 $2" in "4096 1024") pe="PERSIST=16";; esac
    gpurun timeout 90 env PROBE_WATCHDOG_S=30 CLUSTER=4,4 SCALE_SHUF=1 OUT_BF16=1 BPRESHUF=$mode CHECK_ROWS=256 $pe $O/own_host_d $O/en/c.co $v $1 $2 $3 1 256 256 128 > $O/en/c.out 2>&1
    rc=$?; r=$(grep -E '^\{"host"' $O/en/c.out | tail -1 | sed -E 's/.*"bad":([0-9]+).*/bad=\1/')
    echo "$lbl $sh $pe: rc=$rc ${r:-NO-RESULT}"
    case $rc in 0) ;; *) echo "STOP (rc=$rc): $lbl"; grep -E 'REFUSED|mismatch' $O/en/c.out | head -3 | cut -c1-200; exit 9 ;; esac
  done
  gpurun timeout 1500 env PROBE_WATCHDOG_S=30 CLUSTER=4,4 SCALE_SHUF=1 OUT_BF16=1 BPRESHUF=$mode CHECK_BAND=1 CHECK_BAND0=8192 CHECK_ROWS=2048 CHECK_SAMPLED_TOO=1 $O/own_host_d $O/en/c.co $v 16384 16384 8192 1 256 256 128 > $O/en/c.out 2>&1
  rc=$?; echo "$lbl band 16384x16384x8192: rc=$rc $(grep -E '^band check' $O/en/c.out | sed -E 's/.*columns: ([0-9]+) wrong.*/band wrong=\1/') $(grep -E '^\{"host"' $O/en/c.out | tail -1 | sed -E 's/.*"bad":([0-9]+).*/sampled wrong=\1/')"
  case $rc in 0) ;; *) echo "STOP (rc=$rc): $lbl"; exit 9 ;; esac
  sleep 8
}
chk "ps3_wide" "${B}" "AMDC_WMMA_REUSE=wide" 1
chk "ps3_wide_ord3" "exp_${B}_ord3" "AMDC_WMMA_REUSE=wide" 1
chk "vsch_wide" "${V}_vsch" "AMDC_WMMA_REUSE=wide" 1
chk "vsch_wide_ord3" "${V}_ord3_vsch" "AMDC_WMMA_REUSE=wide" 1
chk "ab_wide" "${F}_vsch" "AMDC_WMMA_REUSE=wide" 4
chk "ab_wide_ord3" "${F}_ord3_vsch" "AMDC_WMMA_REUSE=wide" 4
chk "vsch_default_ord3" "${V}_ord3_vsch" "X=1" 1
chk "ab_default_ord3" "${F}_ord3_vsch" "X=1" 4
