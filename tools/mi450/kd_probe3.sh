set -u
cd "$SRC"
O="$W/rcbin"
VD=$BASE/vendor/gfx1250/f4gemm
dump() { /opt/rocm/llvm/bin/llvm-objcopy -O binary --only-section=.rodata "$1" $O/ro.bin 2>/dev/null; echo "$2: $(xxd -l 64 -p $O/ro.bin | tr -d '\n' | fold -w 8 | paste -sd' ')"; }
dump $VD/f4gemm_bf16_mxfp4_BpreShuffle_256x256_4x4_ps.co vendorB
dump $VD/f4gemm_bf16_mxfp4_ABpreShuffle_256x256_4x4_ps.co vendorAB
dump $O/en/kd.co ours
echo "(words 0..15 little endian: [0]=lds [1]=private [2]=kernarg ... [11]=rsrc3 [12]=rsrc1 [13]=rsrc2 [14]=props|preload)"