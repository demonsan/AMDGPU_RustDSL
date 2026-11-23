set -u
type mxbuild >/dev/null 2>&1 || mxbuild() { "$@"; }   # (mi450-exec defines it: HIP hosts are built inside the docker image on node3)
cd "$SRC"
O=$W/bw; mkdir -p $O
[ -z "${IDLE_GPU:-}" ] && { echo NO-IDLE-GPU; exit 251; }
cargo build -q --release -j 64 --bin amdc 2>&1 | grep -E "^error" -A6 | head -12
A="$CARGO_TARGET_DIR/release/amdc"; CL=/opt/rocm/llvm/bin/clang
for k in probe_g1250_bw_tdm probe_g1250_bw_page probe_g1250_bw_page_nopad probe_g1250_bw_page_1wg; do $A emit $k --target gfx1250 --backend=own --out $O/$k.s > $O/$k.log 2>&1 || { tail -3 $O/$k.log | cut -c1-300; exit 4; }; $CL -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx1250 -mcode-object-version=6 -o $O/$k.co $O/$k.s || exit 5; done
mxbuild /opt/rocm/bin/amdclang++ -x hip -O2 --offload-arch=gfx1250 --rocm-path=/opt/rocm -std=c++17 tests/gpu/g1250_bw_host.cpp -o $O/host -L/opt/rocm/lib -lamdhip64 -Wl,-rpath,/opt/rocm/lib 2>&1 | grep error | head -3
echo "GPU: $IDLE_GPU"; export PROBE_WATCHDOG_S=30
run() { out=$(gpurun $O/host $O/$1.co $1 $2 $3 ${4:-20} 2>&1); echo "$out" | grep -E '^\{"host"|HANG|FAIL|rror' | head -2; echo "$out" | grep -q '"ok":true' || { echo "STOP: $1 $2 $3"; exit 3; }; }
run probe_g1250_bw_page 1 4 3
run probe_g1250_bw_page_nopad 1 4 3
run probe_g1250_bw_page_1wg 1 4 3
for r in 1 2; do for cfg in "1024 16" "4096 16" "4096 64"; do set -- $cfg; for k in ${KS:-probe_g1250_bw_tdm probe_g1250_bw_page probe_g1250_bw_page_nopad probe_g1250_bw_page_1wg}; do run $k $1 $2; done; done; done
echo BW-DONE