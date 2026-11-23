# PCC 8192^3: default vs AMDC_WMMA_WAIT_BATCH=1 - correctness, timing (short and sustained, alternating, 3 reps), WMMA issue counters (PME GPU 0)
set -u
type mxbuild >/dev/null 2>&1 || mxbuild() { "$@"; }   # (mi450-exec defines it: HIP hosts are built inside the docker image on node3)
cd "$SRC"; O=$W/wb; rm -rf $O; mkdir -p $O
[ -z "${IDLE_GPU:-}" ] && { echo NO-IDLE-GPU; exit 251; }
cargo build -q --release -j 64 --bin amdc 2>&1 | grep -E "^error" | head -3
A="$CARGO_TARGET_DIR/release/amdc"; CL=/opt/rocm/llvm/bin/clang
K=gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry
$A emit $K --target gfx1250 --backend=own --out $O/a.s >/dev/null 2>&1 && AMDC_WMMA_WAIT_BATCH=1 $A emit $K --target gfx1250 --backend=own --out $O/b.s >/dev/null 2>&1 || exit 4
for v in a b; do $CL -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx1250 -mcode-object-version=6 -o $O/$v.co $O/$v.s || exit 5; done
mxbuild /opt/rocm/bin/amdclang++ -x hip -O2 --offload-arch=gfx1250 --rocm-path=/opt/rocm -std=c++17 -I tests/gpu tests/gpu/g1250_f4own_host.cpp -o $O/own_host -L/opt/rocm/lib -lamdhip64 -Wl,-rpath,/opt/rocm/lib || exit 6
echo "GPU: $IDLE_GPU"; export PROBE_WATCHDOG_S=60 CHECK_ROWS=16 CLUSTER=4,4
run() { out=$(gpurun $O/own_host $O/$1.co $K 8192 8192 8192 $2 256 256 128 2>&1 | grep -E '^\{"host"|HANG|FAIL' | head -1); echo "$1 reps=$2: $(echo "$out" | sed -E 's/.*"bad":([0-9]+),"maxrel":([0-9.e+-]+),"us":([0-9.]+),"tflops":([0-9.]+).*/bad=\1 us=\3 tflops=\4/')"; echo "$out" | grep -q '"bad":0' || { echo STOP; exit 3; }; }
for r in 1 2 3; do run a 3000; run b 3000; done
for r in 1 2 3; do run a 30000; run b 30000; done
echo DONE-TIMING