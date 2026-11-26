set -u
cd "$SRC"
O="$W/rcbin"; mkdir -p $O/en
A="$CARGO_TARGET_DIR/release/amdc"; CL=/opt/rocm/llvm/bin/clang
cargo build --release --bin amdc -j 32 > $W/build.log 2>&1
H="-x hip -O2 -w --offload-arch=gfx1250 --rocm-path=/opt/rocm -std=c++17 -Itests/gpu -L/opt/rocm/lib -lamdhip64 -Wl,-rpath,/opt/rocm/lib -pthread"
[ -x $O/mla_host_d ] && [ $O/mla_host_d -nt tests/gpu/g1250_mla_host.cpp ] || mxbuild /opt/rocm/bin/amdclang++ $H tests/gpu/g1250_mla_host.cpp -o $O/mla_host_d || { echo MLA-HOST-BUILD-FAIL; exit 6; }
[ -n "${IDLE_GPU:-}" ] || { echo NO-IDLE-GPU; exit 7; }
echo "GPU $IDLE_GPU: MLA new (default) vs old (AMDC_MODE2_LLVM=0) wait model, paired alternating timing, B=16 ctx=8192"
for k in mla_g1250_qh16_ws mla_g1250_qh16_ws2 mla_g1250_qh16_ws4; do
  $A emit $k --target gfx1250 --backend=own --out $O/en/n.s > $O/en/n.log 2>&1 || { echo "EMIT-FAIL new $k"; continue; }
  AMDC_MODE2_LLVM=0 $A emit $k --target gfx1250 --backend=own --out $O/en/o.s > $O/en/o.log 2>&1 || { echo "EMIT-FAIL old $k"; continue; }
  $CL -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx1250 -mcode-object-version=6 -o $O/en/n.co $O/en/n.s 2>/dev/null || exit 5
  $CL -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx1250 -mcode-object-version=6 -o $O/en/o.co $O/en/o.s 2>/dev/null || exit 5
  for run in 1 2 3; do
    gpurun timeout 300 env PROBE_WATCHDOG_S=30 CHECK_B=4 CO2=$O/en/o.co KERNEL2=$k $O/mla_host_d $O/en/n.co $k 16 8192 16 20 > $O/en/p.out 2>&1
    rc=$?; case $rc in 0|1) ;; *) echo "ANOMALY (exit $rc): $k: stop"; head -6 $O/en/p.out | cut -c1-200; exit 9 ;; esac
    echo "$k run $run (us = new, us2 = old): $(grep -E '"paired"' $O/en/p.out | cut -c1-200) $(grep -c MLA_OK $O/en/p.out) ok-lines"
    sleep 10
  done
done