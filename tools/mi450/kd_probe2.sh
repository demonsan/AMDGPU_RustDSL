set -u
cd "$SRC"
O="$W/rcbin"
VD=$BASE/vendor/gfx1250/f4gemm
OBJ=/opt/rocm/llvm/bin/llvm-objdump
for f in BpreShuffle ABpreShuffle; do
  $OBJ -d --mcpu=gfx1250 $VD/f4gemm_bf16_mxfp4_${f}_256x256_4x4_ps.co 2>/dev/null | awk '/\.amdhsa_kernel/{p=1} p{print} /\.end_amdhsa_kernel/{p=0}' > $O/kd_vendor_$f.txt
  echo "== vendor $f: $(wc -l < $O/kd_vendor_$f.txt) lines"
done
$OBJ -d --mcpu=gfx1250 $O/en/kd.co 2>/dev/null | awk '/\.amdhsa_kernel/{p=1} p{print} /\.end_amdhsa_kernel/{p=0}' > $O/kd_ours.txt
echo "== ours: $(wc -l < $O/kd_ours.txt) lines"
echo "--- vendor (BpreShuffle) directives:"; grep -v '^\s*\.end\|^\s*\.amdhsa_kernel' $O/kd_vendor_BpreShuffle.txt | sed 's/^\s*//'
echo "--- diff ours vs vendor B (< ours, > vendor):"
diff <(sed 's/^\s*//' $O/kd_ours.txt | grep -v '^\.amdhsa_kernel') <(sed 's/^\s*//' $O/kd_vendor_BpreShuffle.txt | grep -v '^\.amdhsa_kernel') || true