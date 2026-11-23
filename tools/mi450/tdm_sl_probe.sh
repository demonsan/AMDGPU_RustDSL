# Evidence probe for g5:tdm_store_before_later_load (tests/gpu/g1250_tdm_sl_host.cpp): one workgroup first, then a full grid many times;
# stops at the first anomaly (a mismatch, a hang, an error).
set -u
type mxbuild >/dev/null 2>&1 || mxbuild() { "$@"; }   # (mi450-exec defines it: HIP hosts are built inside the docker image on node3)
cd "$SRC"; O=$W/tdmsl; rm -rf $O; mkdir -p $O
[ -z "${IDLE_GPU:-}" ] && { echo NO-IDLE-GPU; exit 251; }
cargo build -q --release --bin amdc 2>&1 | grep -E "^error" | head -3
A="$CARGO_TARGET_DIR/release/amdc"; CL=/opt/rocm/llvm/bin/clang
K=probe_g1250_tdm_store_then_load
$A emit $K --target gfx1250 --backend=own --out $O/k.s >/dev/null 2>$O/err || { echo "EMIT-FAIL: $(tail -2 $O/err)"; exit 4; }
$A hang-scan $O/k.s >/dev/null 2>&1 || { echo "hang-scan findings"; exit 4; }
$CL -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx1250 -mcode-object-version=6 -o $O/k.co $O/k.s || exit 5
mxbuild /opt/rocm/bin/amdclang++ -x hip -O2 -w --offload-arch=gfx1250 --rocm-path=/opt/rocm -std=c++17 tests/gpu/g1250_tdm_sl_host.cpp -o $O/host -L/opt/rocm/lib -lamdhip64 -Wl,-rpath,/opt/rocm/lib || exit 6
export PROBE_WATCHDOG_S=15
for step in "1 1" "1 200" "256 50" "4096 50"; do
  set -- $step
  r=$(gpurun $O/host $O/k.co $1 $2 2>&1 | tail -3)
  echo "wgs=$1 launches=$2: $r"
  echo "$r" | grep -q '"ok":true' || { echo STOP; exit 3; }
done
echo TDM-SL-PROBE-OK
