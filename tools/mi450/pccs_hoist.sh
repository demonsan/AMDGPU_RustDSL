# PCC-S: the window's end-of-window sync hoisted under the tail WMMAs (sweave HOIST). 1 cluster (1024 x 1024 x 2048: the carry needs >= 4 slots) checked first, then 4096^3 full check, then 8192^3 timing.
set -u
type mxbuild >/dev/null 2>&1 || mxbuild() { "$@"; }   # (mi450-exec defines it: HIP hosts are built inside the docker image on node3)
cd "$SRC"; O=$W/hoist; mkdir -p $O
[ -z "${IDLE_GPU:-}" ] && { echo NO-IDLE-GPU; exit 251; }
cargo build -q --release --bin amdc 2>&1 | grep -E "^error" | head -3
A="$CARGO_TARGET_DIR/release/amdc"; CL=/opt/rocm/llvm/bin/clang
K=gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry_sshuf_row1
mxbuild /opt/rocm/bin/amdclang++ -x hip -O2 --offload-arch=gfx1250 --rocm-path=/opt/rocm -std=c++17 -I tests/gpu tests/gpu/g1250_f4own_host.cpp -o $O/own_host -L/opt/rocm/lib -lamdhip64 -Wl,-rpath,/opt/rocm/lib 2>&1 | grep error | head -3
export PROBE_WATCHDOG_S=60 CLUSTER=4,4 SCALE_SHUF=1
VARS=${VARS:-"base:: i:ifskip: ih1:ifskip:sweave=1/1/0/1 ih16:ifskip:sweave=1/1/0/16 ih32:ifskip:sweave=1/1/0/32 ih64:ifskip:sweave=1/1/0/64"}
for v in $VARS; do
  n=${v%%:*}; r=${v#*:}; la=${r%%:*}; so=${r#*:}
  if [ -n "$so" ]; then AMDC_LOWER_ADD=$la AMDC_SCHED=1 AMDC_SCHED_OPTS=$so $A emit $K --target gfx1250 --backend=own --out $O/$n.s >/dev/null 2>$O/$n.err; else AMDC_LOWER_ADD=$la $A emit $K --target gfx1250 --backend=own --out $O/$n.s >/dev/null 2>$O/$n.err; fi
  [ -s $O/$n.s ] || { echo "$n: emit failed: $(tail -1 $O/$n.err | cut -c1-150)"; continue; }
  $CL -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx1250 -mcode-object-version=6 -o $O/$n.co $O/$n.s 2>/dev/null || { echo "$n: assemble failed"; continue; }
  # hang-safety: the new GV-1250-BR-SCC rule on the emitted text
  $A hang-scan $O/$n.s >/dev/null 2>&1 || { echo "$n: hang-scan findings: $($A hang-scan $O/$n.s 2>&1 | head -3)"; continue; }
  r1=$(gpurun $O/own_host $O/$n.co $K 1024 1024 2048 3 256 256 128 2>&1 | grep -oE '"bad":[0-9]+|HANG' | head -1)
  [ "$(echo $r1 | grep -c '"bad":0')" = 1 ] || { echo "$n: 1 cluster K1024 not clean: $r1"; exit 3; }
  r2=$(gpurun $O/own_host $O/$n.co $K 4096 4096 4096 3 256 256 128 2>&1 | grep -oE '"bad":[0-9]+|HANG' | head -1)
  echo "$n: 1cluster $r1, 4096 full $r2"; case "$r1$r2" in *HANG*|"") echo "STOP at $n (anomaly)"; exit 3;; esac; echo "$r1$r2" | grep -q "\"bad\":[1-9]" && { echo "STOP at $n (wrong results)"; exit 3; }
done
for rr in 1 2 3; do for v in $VARS; do n=${v%%:*}; [ -s $O/$n.co ] || continue; echo "$n 8192: $(CHECK_ROWS=16 gpurun $O/own_host $O/$n.co $K 8192 8192 8192 20 256 256 128 2>&1 | grep -oE '"bad":[0-9]+|"us":[0-9.]+' | tr '\n' ' ')"; done; done