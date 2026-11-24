set -u
type mxbuild >/dev/null 2>&1 || mxbuild() { "$@"; }   # (mi450-exec defines it: HIP hosts are built inside the docker image on node3)
cd "$SRC"; O=$W/tr16; mkdir -p $O
cargo build -q --release -j 64 --bin amdc 2>&1 | grep -E "^error" -A8 | head -20
A="$CARGO_TARGET_DIR/release/amdc"; CL=/opt/rocm/llvm/bin/clang
$A emit probe_g1250_tr16 --target gfx1250 --backend=own --out $O/k.s 2>&1 | grep -v "^wrote" | head -5
grep -E "ds_load_tr16|s_wait_dscnt" $O/k.s
grep -E "ds_load_tr16" $O/k.s | sed 's/^\s*//' > $O/l.s; /opt/rocm/llvm/bin/llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1250 -show-encoding $O/l.s 2>&1 | grep -oE "encoding.*"
$A emit probe_g1250_tr16 --target gfx950 --backend=own --out /tmp/x.s 2>&1 | grep -oE "needs --target gfx1250.*" | head -1
$CL -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx1250 -mcode-object-version=6 -o $O/k.co $O/k.s || exit 5
mxbuild /opt/rocm/bin/amdclang++ -x hip -O2 --offload-arch=gfx1250 --rocm-path=/opt/rocm -std=c++17 tests/gpu/g1250_probe_host.cpp -o $O/host -L/opt/rocm/lib -lamdhip64 -Wl,-rpath,/opt/rocm/lib 2>&1 | grep error | head -3
[ -z "${IDLE_GPU:-}" ] && { echo NO-IDLE-GPU; exit 251; }
export PROBE_WATCHDOG_S=10
gpurun $O/host tr16 $O/k.co probe_g1250_tr16 2>&1 | tail -34