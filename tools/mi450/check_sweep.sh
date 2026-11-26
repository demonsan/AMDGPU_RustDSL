set -u
cd "$SRC"
O="$W/rcbin"; mkdir -p $O/en
A="$CARGO_TARGET_DIR/release/amdc"; CL=/opt/rocm/llvm/bin/clang
cargo build --release --bin amdc -j 32 > $W/build.log 2>&1
H="-x hip -O2 -w --offload-arch=gfx1250 --rocm-path=/opt/rocm -std=c++17 -Itests/gpu -L/opt/rocm/lib -lamdhip64 -Wl,-rpath,/opt/rocm/lib -pthread"
[ -x $O/own_host_d ] && [ $O/own_host_d -nt tests/gpu/g1250_f4own_host.cpp ] || mxbuild /opt/rocm/bin/amdclang++ $H tests/gpu/g1250_f4own_host.cpp -o $O/own_host_d || { echo HOST-BUILD-FAIL; exit 6; }
[ -n "${IDLE_GPU:-}" ] || { echo NO-IDLE-GPU; exit 7; }
V=exp_gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_pad272_persist_static_vloop_vcarry_vlite_wo2_mode2_msbg_sshuf_row1_vrow1
echo "GPU $IDLE_GPU: scheduler-token sweep on the vloop (vsch recipe, one knob at a time): band 8192..10239 + 256 sampled rows at 16384 16384 8192, 1 run each; stop at the first wrong element or anomaly"
chk() {
  lbl=$1; envs=$2
  env $envs $A emit $V --target gfx1250 --backend=own --out $O/en/c.s > $O/en/c.log 2>&1 || { echo "EMIT-FAIL $lbl: $(head -2 $O/en/c.log | cut -c1-200)"; return; }
  $CL -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx1250 -mcode-object-version=6 -o $O/en/c.co $O/en/c.s 2>/dev/null || exit 5
  gpurun timeout 1500 env PROBE_WATCHDOG_S=30 CLUSTER=4,4 SCALE_SHUF=1 OUT_BF16=1 BPRESHUF=1 CHECK_BAND=1 CHECK_BAND0=8192 CHECK_ROWS=2048 CHECK_SAMPLED_TOO=1 $O/own_host_d $O/en/c.co $V 16384 16384 8192 1 256 256 128 > $O/en/c.out 2>&1
  rc=$?
  bandbad=$(grep -E '^band check' $O/en/c.out | sed -E 's/.*columns: ([0-9]+) wrong.*/\1/')
  samp=$(grep -E '^\{"host"' $O/en/c.out | tail -1 | sed -E 's/.*"bad":([0-9]+).*/\1/')
  echo "$lbl: rc=$rc band wrong=${bandbad:-?} sampled wrong=${samp:-?}  lines=$(grep -c -E '^\s+(s_|v_|ds_)' $O/en/c.s)"
  case $rc in 0) ;; *) echo "STOP (rc=$rc): $lbl"; grep -E 'mismatch|^  block' $O/en/c.out | head -4 | cut -c1-200; exit 9 ;; esac
  sleep 10
}
chk "ref_war32" "AMDC_PHI_COALESCE=1 AMDC_SCHED=1 AMDC_SCHED_OPTS=reorder,ldshoist,limit=1000 AMDC_SCHED_WMMA_WAR=32"
chk "war16" "AMDC_PHI_COALESCE=1 AMDC_SCHED=1 AMDC_SCHED_OPTS=reorder,ldshoist,limit=1000 AMDC_SCHED_WMMA_WAR=16"
chk "war48" "AMDC_PHI_COALESCE=1 AMDC_SCHED=1 AMDC_SCHED_OPTS=reorder,ldshoist,limit=1000 AMDC_SCHED_WMMA_WAR=48"
chk "war64" "AMDC_PHI_COALESCE=1 AMDC_SCHED=1 AMDC_SCHED_OPTS=reorder,ldshoist,limit=1000 AMDC_SCHED_WMMA_WAR=64"
chk "hoist16" "AMDC_PHI_COALESCE=1 AMDC_SCHED=1 AMDC_SCHED_OPTS=reorder,ldshoist,limit=1000,hoist=16 AMDC_SCHED_WMMA_WAR=32"
chk "hoist128" "AMDC_PHI_COALESCE=1 AMDC_SCHED=1 AMDC_SCHED_OPTS=reorder,ldshoist,limit=1000,hoist=128 AMDC_SCHED_WMMA_WAR=32"
chk "hzfill" "AMDC_PHI_COALESCE=1 AMDC_SCHED=1 AMDC_SCHED_OPTS=reorder,ldshoist,limit=1000,hzfill AMDC_SCHED_WMMA_WAR=32"
chk "ldahead4" "AMDC_PHI_COALESCE=1 AMDC_SCHED=1 AMDC_SCHED_OPTS=reorder,ldshoist,limit=1000,ldahead32=4 AMDC_SCHED_WMMA_WAR=32"
chk "ldahead8" "AMDC_PHI_COALESCE=1 AMDC_SCHED=1 AMDC_SCHED_OPTS=reorder,ldshoist,limit=1000,ldahead32=8 AMDC_SCHED_WMMA_WAR=32"
chk "wsink" "AMDC_PHI_COALESCE=1 AMDC_SCHED=1 AMDC_SCHED_OPTS=reorder,ldshoist,limit=1000,wsink AMDC_SCHED_WMMA_WAR=32"
chk "ldsink8" "AMDC_PHI_COALESCE=1 AMDC_SCHED=1 AMDC_SCHED_OPTS=reorder,ldshoist,limit=1000,ldsink=8 AMDC_SCHED_WMMA_WAR=32"
chk "slotfill" "AMDC_PHI_COALESCE=1 AMDC_SCHED=1 AMDC_SCHED_OPTS=reorder,ldshoist,limit=1000,slotfill AMDC_SCHED_WMMA_WAR=32"
