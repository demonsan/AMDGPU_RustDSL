# Re-validation of the persist-carry kernels whose tile row is now CLAMPED (GV-ASSUME-COMPUTED, g1250-g100): old = OLD_REV (default
# origin/Main before the change), new = this tree. Per kernel: one cluster (16 workgroups, data check), a full check at 4096^3 (PERSIST=256),
# then 3 paired timings at the dispatch shape. Needs -Bundle (the old build comes from a worktree). Stop at the first anomaly.
set -u
type mxbuild >/dev/null 2>&1 || mxbuild() { "$@"; }   # (mi450-exec defines it: HIP hosts are built inside the docker image)
cd "$SRC"; O=$W/clamp; rm -rf $O; mkdir -p $O
[ -z "${IDLE_GPU:-}" ] && { echo NO-IDLE-GPU; exit 251; }
OLD_REV=${OLD_REV:-13aa62da}
cargo build -q --release --bin amdc 2>&1 | grep -E "^error" | head -3
A="$CARGO_TARGET_DIR/release/amdc"; CL=/opt/rocm/llvm/bin/clang
rm -rf $W/old_src; git worktree prune; git worktree add -q -f $W/old_src $OLD_REV || { echo "STOP: no worktree for $OLD_REV (run with -Bundle)"; exit 4; }
(cd $W/old_src && CARGO_TARGET_DIR=$W/target_old cargo build -q --release --bin amdc 2>&1 | grep -E "^error" | head -3)
AO=$W/target_old/release/amdc
mxbuild /opt/rocm/bin/amdclang++ -x hip -O2 --offload-arch=gfx1250 --rocm-path=/opt/rocm -std=c++17 -I tests/gpu tests/gpu/g1250_f4own_host.cpp -o $O/host -L/opt/rocm/lib -lamdhip64 -Wl,-rpath,/opt/rocm/lib 2>&1 | grep error | head -3
[ -x $O/host ] || { echo "STOP: host build"; exit 6; }
export PROBE_WATCHDOG_S=60
P=gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry
KS=${KS:-"${P} ${P}_sshuf_row1 ${P}_sshuf_row1_static_spread_split_mode2_msbg ${P}_bf16_cw128_diag ${P}_bf16_cw128_diag_sshuf_row1 ${P}_bf16_cw128_diag_hv_sshuf_row1 ${P}_bf16_cw128_diag_sshuf_row1_static_spread_split_mode2_msbg ${P}_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg ${P}_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_sp3_wo2_sega"}
for k in $KS; do
  envs="CLUSTER=4,4"
  case $k in *sshuf*) envs="$envs SCALE_SHUF=1";; esac
  case $k in *_bf16*) envs="$envs OUT_BF16=1";; esac
  for v in old new; do
    if [ $v = old ]; then $AO emit $k --target gfx1250 --backend=own --out $O/$v.s >/dev/null 2>$O/err; else $A emit $k --target gfx1250 --backend=own --out $O/$v.s >/dev/null 2>$O/err; fi || { echo "STOP $k $v emit: $(tail -1 $O/err)"; exit 4; }
    $A hang-scan $O/$v.s >/dev/null 2>&1 || { echo "STOP $k $v: hang-scan findings"; exit 4; }
    $CL -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx1250 -mcode-object-version=6 -o $O/$v.co $O/$v.s || exit 5
    # the B layout the kernel expects (the host refuses a wrong BPRESHUF): try the plain layout, then the preshuffled one
    bp=0
    r1=$(export $envs PERSIST=16 CHECK_ROWS=16 ; gpurun $O/host $O/$v.co $k 1024 1024 4096 3 256 256 128 2>&1)
    m=$(echo "$r1" | sed -nE 's/.*needs B pre-shuffle mode ([0-9]+).*/\1/p' | head -1)
    if [ -n "$m" ]; then bp=$m; r1=$(export $envs BPRESHUF=$bp PERSIST=16 CHECK_ROWS=16; gpurun $O/host $O/$v.co $k 1024 1024 4096 3 256 256 128 2>&1); fi
    b1=$(echo "$r1" | grep -oE '"bad":[0-9]+|HANG|REFUSED.*' | head -1)
    [ "$b1" = '"bad":0' ] || { echo "STOP $k $v 1 cluster: $b1 :: $(echo "$r1" | tail -2 | tr '\n' ' ' | cut -c1-300)"; exit 3; }
    b2=$(export $envs BPRESHUF=$bp CHECK_ROWS=0; gpurun $O/host $O/$v.co $k 4096 4096 4096 3 256 256 128 2>&1 | grep -oE '"bad":[0-9]+|HANG' | head -1)
    [ "$b2" = '"bad":0' ] || { echo "STOP $k $v full 4096^3: $b2"; exit 3; }
    eval "BP_$v=$bp"
  done
  cmp -s $O/old.s $O/new.s && same=identical || same="$(diff $O/old.s $O/new.s | grep -c '^[<>]') lines differ"
  echo "== ${k#gemm_g1250_tdm_stage_f4_}: correct (1 cluster, 4096^3 full) old and new; text $same"
  for r in 1 2 3; do
    to=$(export $envs BPRESHUF=$BP_old; gpurun $O/host $O/old.co $k 8192 8192 8192 10 256 256 128 2>&1 | grep -oE '"us":[0-9.]+' | cut -d: -f2)
    tn=$(export $envs BPRESHUF=$BP_new; gpurun $O/host $O/new.co $k 8192 8192 8192 10 256 256 128 2>&1 | grep -oE '"us":[0-9.]+' | cut -d: -f2)
    echo "   8192^3: old $to new $tn"
  done
done
git worktree remove -f $W/old_src 2>/dev/null
echo CLAMP-AB-DONE
