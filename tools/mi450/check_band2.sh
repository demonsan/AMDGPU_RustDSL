set -u
cd "$SRC"
O="$W/rcbin"; mkdir -p $O/en
A="$CARGO_TARGET_DIR/release/amdc"; CL=/opt/rocm/llvm/bin/clang
cargo build --release --bin amdc -j 32 > $W/build.log 2>&1
H="-x hip -O2 -w --offload-arch=gfx1250 --rocm-path=/opt/rocm -std=c++17 -Itests/gpu -L/opt/rocm/lib -lamdhip64 -Wl,-rpath,/opt/rocm/lib -pthread"
[ -x $O/own_host_d ] && [ $O/own_host_d -nt tests/gpu/g1250_f4own_host.cpp ] || mxbuild /opt/rocm/bin/amdclang++ $H tests/gpu/g1250_f4own_host.cpp -o $O/own_host_d || { echo HOST-BUILD-FAIL; exit 6; }
[ -n "${IDLE_GPU:-}" ] || { echo NO-IDLE-GPU; exit 7; }
V=exp_gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_pad272_persist_static_vloop_vcarry_vlite_wo2_mode2_msbg_sshuf_row1_vrow1_op1b_vsch
$A emit $V --target gfx1250 --backend=own --out $O/en/m.s > $O/en/m.log 2>&1 || { echo EMIT-FAIL; head -2 $O/en/m.log; exit 4; }
$CL -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx1250 -mcode-object-version=6 -o $O/en/m.co $O/en/m.s 2>/dev/null || exit 5
echo "GPU $IDLE_GPU: M1 full band check, op1b_vsch, 16384 16384 8192, rows 8192..10239"
gpurun timeout 1500 env PROBE_WATCHDOG_S=30 CLUSTER=4,4 SCALE_SHUF=1 OUT_BF16=1 BPRESHUF=1 CHECK_BAND=1 CHECK_BAND0=8192 CHECK_ROWS=2048 $O/own_host_d $O/en/m.co $V 16384 16384 8192 1 256 256 128 > $O/en/m.out 2>&1
echo "output lines: $(wc -l < $O/en/m.out)"
grep -v -E 'CCC_OVERRIDE|Adding argument|argument unused' $O/en/m.out | cut -c1-330 | head -90