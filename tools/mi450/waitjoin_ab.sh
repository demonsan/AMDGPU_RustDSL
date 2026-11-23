# The gfx1250 wait plan with join states (new) vs the former per-block entry (AMDC_WAIT_JOIN_OLD=1): correctness first (one cluster /
# one workgroup, then a full check), then paired timing; the MLA through mla_pair.sh. Stop at the first anomaly.
set -u
type mxbuild >/dev/null 2>&1 || mxbuild() { "$@"; }   # (mi450-exec defines it: HIP hosts are built inside the docker image on node3)
cd "$SRC"; O=$W/wjoin; rm -rf $O; mkdir -p $O
[ -z "${IDLE_GPU:-}" ] && { echo NO-IDLE-GPU; exit 251; }
cargo build -q --release --bin amdc 2>&1 | grep -E "^error" | head -3
A="$CARGO_TARGET_DIR/release/amdc"; CL=/opt/rocm/llvm/bin/clang
mxbuild /opt/rocm/bin/amdclang++ -x hip -O2 --offload-arch=gfx1250 --rocm-path=/opt/rocm -std=c++17 -I tests/gpu tests/gpu/g1250_f4own_host.cpp -o $O/host -L/opt/rocm/lib -lamdhip64 -Wl,-rpath,/opt/rocm/lib 2>&1 | grep error | head -3
export PROBE_WATCHDOG_S=60 CHECK_ROWS=16
P=gemm_g1250_tdm_stage_f4_
# kernel | env | small check shape | full check shape | timing shape
LIST="${P}256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry_sshuf_row1|CLUSTER=4,4 SCALE_SHUF=1|1024 1024 2048 3 256 256 128|4096 4096 4096 3 256 256 128|8192 8192 8192 10 256 256 128
${P}256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry_bf16_cw128_diag_sshuf_row1|CLUSTER=4,4 SCALE_SHUF=1 OUT_BF16=1 BPRESHUF=1|1024 1024 2048 3 256 256 128|4096 4096 4096 3 256 256 128|8192 8192 8192 10 256 256 128
${P}256x256_ks4_s2_epit_roles_c4x4_lock_sshuf_row1|CLUSTER=4,4 SCALE_SHUF=1|1024 1024 2048 3 256 256 128|4096 4096 4096 3 256 256 128|4096 4096 4096 10 256 256 128
${P}256x128_ks4_s2_epit_roles_c4x4_lock_sshuf_row1|CLUSTER=4,4 SCALE_SHUF=1|1024 512 2048 3 256 128 128|4096 2048 4096 3 256 128 128|4096 2048 4096 10 256 128 128
${P}64x64_ks4_s2_epit_roles_bf16_e7|OUT_BF16=1|64 64 2048 3 64 64 128|64 8192 2048 3 64 64 128|64 8192 2048 20 64 64 128"
echo "$LIST" | while IFS='|' read k envs s1 s2 s3; do
  for v in old new; do
    if [ $v = old ]; then AMDC_WAIT_JOIN_OLD=1 $A emit $k --target gfx1250 --backend=own --out $O/$v.s >/dev/null 2>$O/err; else $A emit $k --target gfx1250 --backend=own --out $O/$v.s >/dev/null 2>$O/err; fi || { echo "$k $v emit failed: $(tail -1 $O/err)"; exit 4; }
    $A hang-scan $O/$v.s >/dev/null 2>&1 || { echo "$k $v: hang-scan findings"; exit 4; }
    $CL -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx1250 -mcode-object-version=6 -o $O/$v.co $O/$v.s || exit 5
    r1=$(env $envs gpurun $O/host $O/$v.co $k $s1 2>&1 | grep -oE '"bad":[0-9]+|HANG|REFUSED.*' | head -1)
    [ "$r1" = '"bad":0' ] || { echo "STOP $k $v small: $r1"; exit 3; }
    r2=$(env $envs CHECK_ROWS=0 gpurun $O/host $O/$v.co $k $s2 2>&1 | grep -oE '"bad":[0-9]+|HANG' | head -1)
    [ "$r2" = '"bad":0' ] || { echo "STOP $k $v full: $r2"; exit 3; }
  done
  echo "== ${k#$P}: old / new waits: $(grep -c 's_wait_' $O/old.s) / $(grep -c 's_wait_' $O/new.s); correct"
  for r in 1 2 3; do
    echo "   $s3: old $(env $envs gpurun $O/host $O/old.co $k $s3 2>&1 | grep -oE '"us":[0-9.]+' | cut -d: -f2) new $(env $envs gpurun $O/host $O/new.co $k $s3 2>&1 | grep -oE '"us":[0-9.]+' | cut -d: -f2)"
  done
done
for k in mla_g1250_qh16_ws mla_g1250_qh16_ws2 mla_g1250_qh16_ws4; do
  echo "== $k: A old waits, B new"
  NOVENDOR=1 KA=$k KB=$k A_ENV="AMDC_WAIT_JOIN_OLD=1" B_ENV="X=1" bash tools/mi450/mla_pair.sh 2>&1 | grep -E "^(KA|KB) |STOP|MLA-PAIR-OK|MLA_FAIL|HANG" | head -26
done
