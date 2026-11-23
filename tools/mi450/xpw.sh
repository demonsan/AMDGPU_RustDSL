# xpipe stamps kernel: authored vs the general scheduler variants. Stage 0 = one cluster, checked; then 8192^3 stamped (cycles per window = loop / 64).
set -u
type mxbuild >/dev/null 2>&1 || mxbuild() { "$@"; }   # (mi450-exec defines it: HIP hosts are built inside the docker image on node3)
cd "$SRC"; O=$W/xpw; mkdir -p $O
cargo build -q --release -j 64 --bin amdc 2>&1 | grep -E "^error" | head -3
[ -z "${IDLE_GPU:-}" ] && { echo NO-IDLE-GPU; exit 251; }
A="$CARGO_TARGET_DIR/release/amdc"; CL=/opt/rocm/llvm/bin/clang
K=${K:-exp_gemm_g1250_tdm_stage_f4_256x256_ks1_s4_epit_roles_c4x4_lock_relax_xpipe_stamps}
mxbuild /opt/rocm/bin/amdclang++ -x hip -O2 --offload-arch=gfx1250 --rocm-path=/opt/rocm -std=c++17 -I tests/gpu tests/gpu/g1250_f4own_host.cpp -o $O/own_host -L/opt/rocm/lib -lamdhip64 -Wl,-rpath,/opt/rocm/lib 2>&1 | grep error | head -3
export PROBE_WATCHDOG_S=60 CHECK_ROWS=16 CLUSTER=4,4 SCALE_SHUF=1 BPRESHUF=3
for v in ${VARS:-"base:" "s1:1:" "s1x:1:xbar"}; do
  name=${v%%:*}; rest=${v#*:}; mode=${rest%%:*}; opts=${rest#*:}
  rm -f $O/$name.s
  la=""; case "$name" in i*) la=ifskip;; esac
  if [ -z "$mode" ]; then AMDC_LOWER_ADD=$la $A emit $K --target gfx1250 --backend=own --out $O/$name.s >/dev/null 2>$O/$name.err; else AMDC_LOWER_ADD=$la AMDC_SCHED=$mode AMDC_SCHED_OPTS=$opts $A emit $K --target gfx1250 --backend=own --out $O/$name.s >/dev/null 2>$O/$name.err; fi; grep -m2 -E "GV-|rror|falling" $O/$name.err | cut -c1-200
  $CL -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx1250 -mcode-object-version=6 -o $O/$name.co $O/$name.s 2>/dev/null || { echo "$name: assemble failed"; continue; }
  echo "[$name] $(python3 $W/shape.py $O/$name.s | cut -c1-120)"
  r=$(STAMPS=1 gpurun $O/own_host $O/$name.co $K 1024 1024 1024 3 256 256 128 2>&1 | grep -E '"bad"|HANG|FAIL' | head -1); echo "  1 cluster K1024: $(echo "$r" | grep -oE '"bad":[0-9]+|HANG|FAIL')"; echo "$r" | grep -q '"bad":0' || { echo "STOP $name"; continue; }
  r=$(STAMPS=1 gpurun $O/own_host $O/$name.co $K 8192 8192 8192 3 256 256 128 2>&1); echo "$r" | grep -E '"bad"' | grep -oE '"bad":[0-9]+|"us":[0-9.]+' | tr '\n' ' '; echo; echo "  loop: $(echo "$r" | grep -oE '"loop":[0-9]+' | head -1)"
done