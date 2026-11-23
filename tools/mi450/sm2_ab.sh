# PCC 8192^3: default vs SCHED_MODE bit 2 set at the start (the vendor's `s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 2, 1), 1`)
set -u
type mxbuild >/dev/null 2>&1 || mxbuild() { "$@"; }   # (mi450-exec defines it: HIP hosts are built inside the docker image on node3)
cd "$SRC"; O=$W/sm2; rm -rf $O; mkdir -p $O
[ -z "${IDLE_GPU:-}" ] && { echo NO-IDLE-GPU; exit 251; }
A="$CARGO_TARGET_DIR/release/amdc"; CL=/opt/rocm/llvm/bin/clang
K=gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry
$A emit $K --target gfx1250 --backend=own --out $O/a.s >/dev/null 2>&1 || exit 4
awk '{print} /global_prefetch_b8 v0, s\[[0-9]+:[0-9]+\] scope:SCOPE_SE/ && !d {print "    s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 2, 1), 1"; d=1}' $O/a.s > $O/b.s
grep -c "SCHED_MODE, 2, 1" $O/b.s
for v in a b; do $CL -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx1250 -mcode-object-version=6 -o $O/$v.co $O/$v.s 2>&1 | grep -v -E "warning|CCC|Adding" | head -2; done
mxbuild /opt/rocm/bin/amdclang++ -x hip -O2 --offload-arch=gfx1250 --rocm-path=/opt/rocm -std=c++17 -I tests/gpu tests/gpu/g1250_f4own_host.cpp -o $O/own_host -L/opt/rocm/lib -lamdhip64 -Wl,-rpath,/opt/rocm/lib 2>&1 | grep error
echo "GPU: $IDLE_GPU"; export PROBE_WATCHDOG_S=60 CHECK_ROWS=16 CLUSTER=4,4
run() { out=$(gpurun $O/own_host $O/$1.co $K $3 $3 $3 $2 256 256 128 2>&1 | grep -E '^\{"host"|HANG|FAIL' | head -1); echo "$1 $3 reps=$2: $(echo "$out" | sed -E 's/.*"bad":([0-9]+),"maxrel":([0-9.e+-]+),"us":([0-9.]+),"tflops":([0-9.]+).*/bad=\1 us=\3 tflops=\4/')"; echo "$out" | grep -q '"bad":0' || { echo STOP; exit 3; }; }
run b 3 4096
for r in 1 2 3; do run a 3000 8192; run b 3000 8192; done
for r in 1 2 3; do run a 30000 8192; run b 30000 8192; done
for r in 1 2; do run a 3000 4096; run b 3000 4096; done
echo DONE