set -u
cd "$SRC"
O="$W/rcbin"
/opt/rocm/llvm/bin/llvm-objdump -s -j .rodata $O/en/kd.co 2>&1 | head -12
/opt/rocm/llvm/bin/llvm-readelf -SW $O/en/kd.co 2>&1 | head -14