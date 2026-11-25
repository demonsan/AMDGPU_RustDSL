set -u
cd "$SRC"
O="$W/rcbin"; mkdir -p $O/en
A="$CARGO_TARGET_DIR/release/amdc"; CL=/opt/rocm/llvm/bin/clang
cargo build --release --bin amdc -j 32 > $W/build.log 2>&1
H="-x hip -O2 -w --offload-arch=gfx1250 --rocm-path=/opt/rocm -std=c++17 -Itests/gpu -L/opt/rocm/lib -lamdhip64 -Wl,-rpath,/opt/rocm/lib"
[ -x $O/own_host_d ] && [ $O/own_host_d -nt tests/gpu/g1250_f4own_host.cpp ] || mxbuild /opt/rocm/bin/amdclang++ $H tests/gpu/g1250_f4own_host.cpp -o $O/own_host_d || exit 6
[ -x $O/vendor_host_d ] && [ $O/vendor_host_d -nt tests/gpu/g1250_f4gemm_host.cpp ] || mxbuild /opt/rocm/bin/amdclang++ $H tests/gpu/g1250_f4gemm_host.cpp -o $O/vendor_host_d || exit 6
[ -n "${IDLE_GPU:-}" ] || { echo NO-IDLE-GPU; exit 7; }
VD=$BASE/vendor/gfx1250/f4gemm
B=gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_sp3_wo2_sega
$A emit $B --target gfx1250 --backend=own --out $O/en/g.s > $O/en/g.log 2>&1 || exit 4
$CL -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx1250 -mcode-object-version=6 -o $O/en/g.co $O/en/g.s 2>/dev/null || exit 5
echo "--- vendor host:"
gpurun timeout 60 env PROBE_WATCHDOG_S=30 SAMPLES=1 MIN_SAMPLE_MS=50 WARMUP=2 $O/vendor_host_d $VD/f4gemm_bf16_mxfp4_BpreShuffle_256x256_4x4_ps.co _ZN5aiter44f4gemm_bf16_mxfp4_BpreShuffle_256x256_4x4_psE 16384 16384 8192 1 20 60000 2>&1 | grep -i -E 'grid|block|cluster|launch|persist|wg|workgroup|tiles' | head -8
echo "--- own host:"
gpurun timeout 60 env PROBE_WATCHDOG_S=30 CLUSTER=4,4 SCALE_SHUF=1 OUT_BF16=1 BPRESHUF=1 CHECK_ROWS=0 SKIPCHECK=1 $O/own_host_d $O/en/g.co $B 16384 16384 8192 20 256 256 128 2>&1 | grep -i -E 'grid|block|cluster|launch|persist|wg|workgroup|tiles' | head -8