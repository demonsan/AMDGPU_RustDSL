set -u
type mxbuild >/dev/null 2>&1 || mxbuild() { "$@"; }   # (mi450-exec defines it: HIP hosts are built inside the docker image on node3)
cd "$SRC"; O=$W/bwgs; mkdir -p $O
[ -z "${IDLE_GPU:-}" ] && { echo NO-IDLE-GPU; exit 251; }
cargo build -q --release -j 64 --bin amdc 2>&1 | grep -E "^error" -A5 | head
A="$CARGO_TARGET_DIR/release/amdc"; CL=/opt/rocm/llvm/bin/clang
KS=${KS:-"probe_g1250_bw_page_1wg probe_g1250_bw_pagew_d probe_g1250_bw_pagew_2d probe_g1250_bw_pagew_4d probe_g1250_bw_pagew_5 probe_g1250_bw_pagew_45 probe_g1250_bw_pagew_65"}
for k in $KS; do $A emit $k --target gfx1250 --backend=own --out $O/$k.s > $O/$k.log 2>&1 || { tail -3 $O/$k.log | cut -c1-300; exit 4; }; $CL -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx1250 -mcode-object-version=6 -o $O/$k.co $O/$k.s 2>/dev/null || exit 5; done
mxbuild /opt/rocm/bin/amdclang++ -x hip -O2 --offload-arch=gfx1250 --rocm-path=/opt/rocm -std=c++17 tests/gpu/g1250_bw_host.cpp -o $O/host -L/opt/rocm/lib -lamdhip64 -Wl,-rpath,/opt/rocm/lib 2>&1 | grep error
echo "GPU: $IDLE_GPU"; export PROBE_WATCHDOG_S=30
run() { out=$(gpurun $O/host $O/$1.co $1 $2 $3 ${4:-20} 2>&1); echo "$out" | grep -E '^\{"host"|HANG|FAIL|rror' | head -2 | sed -E 's/.*"kernel":"([a-z0-9_]+)".*"us":([0-9.]+),"gbs":([0-9.]+),"bad":([0-9]+).*/\1 us=\2 GB\/s=\3 bad=\4/'; echo "$out" | grep -q '"ok":true' || { echo "STOP: $1 $2 $3"; exit 3; }; }
for k in $KS; do run $k 1 4 3; done
for r in 1 2; do for k in $KS; do run $k 4096 64; done; done
echo BW-DONE