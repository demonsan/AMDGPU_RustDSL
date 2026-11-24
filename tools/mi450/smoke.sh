# gfx1250 smoke: build the trivial kernel + host with the node's ROCm clang, run on the idle GPU under gpurun (hard timeout, gpu-lock on node2). Needs the repo synced ($SRC).
set -e
type mxbuild >/dev/null 2>&1 || mxbuild() { "$@"; }   # (mi450-exec defines it: HIP hosts are built inside the docker image on node3)
export ROCM=${ROCM:-/opt/rocm}
O="$W/smoke"; mkdir -p "$O"
mxbuild $ROCM/bin/amdclang++ -x hip --offload-arch=gfx1250 --cuda-device-only -O1 -o "$O/smoke.co" "$SRC/tests/gpu/smoke_kernel.hip"
mxbuild $ROCM/bin/amdclang++ -x c++ -O1 -D__HIP_PLATFORM_AMD__ -I$ROCM/include "$SRC/tests/gpu/smoke_host.cpp" -o "$O/smoke_host" -L$ROCM/lib -lamdhip64 -Wl,-rpath,$ROCM/lib
echo "built: $(ls -la $O/smoke.co | awk '{print $5}') bytes code object"
echo "GPU: ${IDLE_GPU:-none}"
gpurun "$O/smoke_host" "$O/smoke.co"
