# Docker mode smoke test (mi450-exec.ps1 on a docker node): the host builds amdc and the code object; the HIP host program is built IN the container (mxbuild), the GPU run goes through gpurun -> the node's GPU lock on the
# host -> docker run of the node's image. One workgroup of probe_g1250_add first; stops at the first anomaly.
set -u
cd "$SRC"; O=$W/dsmoke; rm -rf $O; mkdir -p $O
echo "docker: $(docker version --format '{{.Server.Version}}' 2>&1 | head -1)"
docker image inspect "$MX_IMAGE" --format 'image: {{.Id}}' 2>&1 | head -1 || { echo "STOP: image $MX_IMAGE not present"; exit 3; }
[ -z "${IDLE_GPU:-}" ] && { echo NO-IDLE-GPU; exit 251; }
cargo build -q --release --bin amdc 2>&1 | grep -E "^error" | head -3
A="$CARGO_TARGET_DIR/release/amdc"; CL=/opt/rocm/llvm/bin/clang
$A emit probe_g1250_add --target gfx1250 --backend=own --out $O/k.s >/dev/null 2>&1 || { echo EMIT-FAIL; exit 4; }
$CL -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx1250 -mcode-object-version=6 -o $O/k.co $O/k.s || exit 5
echo "container rocm: $(docker run --rm --entrypoint '' "$MX_IMAGE" bash -c 'ls -d /opt/rocm* | tr "\n" " "; ls /opt/rocm/lib/libamdhip64.so.* 2>/dev/null | head -2 | tr "\n" " "')"
mxbuild /opt/rocm/bin/amdclang++ -x hip -O2 -w --offload-arch=gfx1250 --rocm-path=/opt/rocm -std=c++17 tests/gpu/g1250_probe_host.cpp -o $O/host -L/opt/rocm/lib -lamdhip64 -Wl,-rpath,/opt/rocm/lib || { echo "STOP: host build in the container failed"; exit 6; }
export PROBE_WATCHDOG_S=15
echo "--- inside the container (1 workgroup):"
gpurun bash -c 'echo "in container: $(cat /etc/os-release | grep PRETTY | cut -d= -f2) uid=$(id -u) HIP_VISIBLE_DEVICES=$HIP_VISIBLE_DEVICES"; ls /dev/kfd >/dev/null && echo kfd-ok'
rc=$?; [ $rc -ne 0 ] && { echo "STOP: container shell rc=$rc"; exit 3; }
gpurun $O/host add $O/k.co probe_g1250_add 1 2>&1 | tail -3
rc=${PIPESTATUS[0]}
echo "probe rc=$rc; containers left: $(docker ps -q --filter name=mx-$(basename $W) | wc -l)"
