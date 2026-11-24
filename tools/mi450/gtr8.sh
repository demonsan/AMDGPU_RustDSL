set -u
type mxbuild >/dev/null 2>&1 || mxbuild() { "$@"; }   # (mi450-exec defines it: HIP hosts are built inside the docker image on node3)
cd "$SRC"; O=$W/gtr8; mkdir -p $O
[ -z "${IDLE_GPU:-}" ] && { echo NO-IDLE-GPU; exit 251; }
cargo build -q --release -j 64 --bin amdc 2>&1 | grep -E "^error" -A8 | head -20
A="$CARGO_TARGET_DIR/release/amdc"; CL=/opt/rocm/llvm/bin/clang
$A emit probe_g1250_gtr8 --target gfx1250 --backend=own --out $O/k.s 2>&1 | grep -v "^wrote" | head -5
grep -E "global_load_tr8|ds_load_tr8" $O/k.s
grep -E "global_load_tr8" $O/k.s | sed 's/^\s*//' > $O/l.s; /opt/rocm/llvm/bin/llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1250 -show-encoding $O/l.s 2>&1 | grep -oE "encoding.*"
$A co probe_g1250_gtr8 --target gfx1250 --out $O/own.co >/dev/null 2>&1 && /opt/rocm/llvm/bin/llvm-objdump -d --mcpu=gfx1250 $O/own.co 2>/dev/null | grep -E "global_load_tr8" | head -2
$CL -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx1250 -mcode-object-version=6 -o $O/k.co $O/k.s || exit 5
mxbuild /opt/rocm/bin/amdclang++ -x hip -O2 --offload-arch=gfx1250 --rocm-path=/opt/rocm -std=c++17 tests/gpu/g1250_gtr8_host.cpp -o $O/host -L/opt/rocm/lib -lamdhip64 -Wl,-rpath,/opt/rocm/lib 2>&1 | grep error
export PROBE_WATCHDOG_S=10
gpurun $O/host $O/k.co probe_g1250_gtr8