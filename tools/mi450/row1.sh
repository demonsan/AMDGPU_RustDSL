set -u
type mxbuild >/dev/null 2>&1 || mxbuild() { "$@"; }   # (mi450-exec defines it: HIP hosts are built inside the docker image on node3)
cd "$SRC"; O=$W/row1; mkdir -p $O
[ -z "${IDLE_GPU:-}" ] && { echo NO-IDLE-GPU; exit 251; }
cargo build -q --release -j 64 --bin amdc 2>&1 | grep -E "^error" -A6 | head
A="$CARGO_TARGET_DIR/release/amdc"; CL=/opt/rocm/llvm/bin/clang
for k in probe_g1250_wmma_f4 probe_g1250_wmma_f4_row1; do $A emit $k --target gfx1250 --backend=own --out $O/$k.s >/dev/null 2>&1 || exit 4; $CL -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx1250 -mcode-object-version=6 -o $O/$k.co $O/$k.s || exit 5; grep -E "v_wmma" $O/$k.s; done
# our encoder vs llvm-mc for the row1 line
grep -E "v_wmma" $O/probe_g1250_wmma_f4_row1.s | sed 's/^\s*//' > $O/l.s; /opt/rocm/llvm/bin/llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1250 -show-encoding $O/l.s 2>&1 | grep encoding
/opt/rocm/llvm/bin/llvm-objdump -d --mcpu=gfx1250 $O/probe_g1250_wmma_f4_row1.co 2>/dev/null | grep -A1 "v_wmma" | head -3
mxbuild /opt/rocm/bin/amdclang++ -x hip -O2 --offload-arch=gfx1250 --rocm-path=/opt/rocm -std=c++17 tests/gpu/g1250_wmma_probe_host.cpp -o $O/host -L/opt/rocm/lib -lamdhip64 -Wl,-rpath,/opt/rocm/lib 2>&1 | grep error | head -3
export PROBE_WATCHDOG_S=10
for wc in 1 0; do
gpurun $O/host $O/probe_g1250_wmma_f4.co probe_g1250_wmma_f4 f4 $wc 2>&1 | grep -E "WMMA_|bad|FAIL" | head -2
gpurun $O/host $O/probe_g1250_wmma_f4_row1.co probe_g1250_wmma_f4_row1 f4r1 $wc 2>&1 | grep -E "WMMA_|bad|FAIL" | head -2
done