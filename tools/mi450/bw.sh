# HBM read-bandwidth probes (probe_g1250_bw_load / _tdm, tests/gpu/g1250_bw_host.cpp): smallest first, stop at the first failure.
set -u
type mxbuild >/dev/null 2>&1 || mxbuild() { "$@"; }   # (mi450-exec defines it: HIP hosts are built inside the docker image on node3)
cd "$SRC"
O=$W/bw; rm -rf $O; mkdir -p $O
[ -z "${IDLE_GPU:-}" ] && { echo NO-IDLE-GPU; exit 251; }
cargo build -q --release -j 64 --bin amdc 2>&1 | grep -E "^error" | head -3
A="$CARGO_TARGET_DIR/release/amdc"; CL=/opt/rocm/llvm/bin/clang
for k in probe_g1250_bw_load probe_g1250_bw_tdm; do $A emit $k --target gfx1250 --backend=own --out $O/$k.s > $O/$k.log 2>&1 || { tail -3 $O/$k.log; exit 4; }; $CL -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx1250 -mcode-object-version=6 -o $O/$k.co $O/$k.s || exit 5; done
mxbuild /opt/rocm/bin/amdclang++ -x hip -O2 --offload-arch=gfx1250 --rocm-path=/opt/rocm -std=c++17 tests/gpu/g1250_bw_host.cpp -o $O/host -L/opt/rocm/lib -lamdhip64 -Wl,-rpath,/opt/rocm/lib 2>&1 | grep -E "error" | head; [ -x $O/host ] || exit 6
echo "GPU: $IDLE_GPU"; export PROBE_WATCHDOG_S=30
run() { out=$(gpurun $O/host $O/$1.co $1 $2 $3 ${4:-20} 2>&1); echo "$out" | grep -E '^\{"host"|HANG|FAIL|rror' | head -2; echo "$out" | grep -q '"ok":true' || { echo "STOP: $1 $2 MiB iters $3"; exit 3; }; }
# 1 WG first
run probe_g1250_bw_load 1 64 3
run probe_g1250_bw_tdm 1 64 3
for k in ${KS:-probe_g1250_bw_load probe_g1250_bw_tdm}; do
  for cfg in ${CFGS:-"64 16" "256 16" "1024 16" "4096 16" "4096 64" "2048 128"}; do set -- $cfg; run $k $1 $2; done
done
echo BW-DONE