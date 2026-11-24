# Which encoding detail makes SQ_INST_CYCLES_VALU_WMMA 4 per scaled WMMA for us and ~0.56 for the vendor? probe_g1250_wmma_loop (64
# register-only scaled f4 WMMAs per iteration) in variants of the same text, each timed and counted (PMC, PME-armed GPU 0):
#   base    as emitted (operand reuse default: 56 / 64 matrix_a_reuse)
#   noreuse AMDC_NO_WMMA_REUSE
#   row1    matrix_b_scale:MATRIX_SCALE_ROW1 on every WMMA (the scales are uniform, so the result is the same)
#   s2v0    the scale prefix's src2 = v0 instead of the inline 0 (the vendor's encoding; raw words)
#   b78     the matrix half's op_sel_hi bit Inst{78} cleared (256 of the vendor's 1024 WMMAs; raw words)
set -u
type mxbuild >/dev/null 2>&1 || mxbuild() { "$@"; }   # (mi450-exec defines it: HIP hosts are built inside the docker image on node3)
cd "$SRC"; O=$W/wmmaissue; rm -rf $O; mkdir -p $O
[ -z "${IDLE_GPU:-}" ] && { echo NO-IDLE-GPU; exit 251; }
cargo build -q --release -j 64 --bin amdc 2>&1 | grep -E "^error" | head -3
A="$CARGO_TARGET_DIR/release/amdc"; CL=/opt/rocm/llvm/bin/clang; MC=/opt/rocm/llvm/bin/llvm-mc
K=probe_g1250_wmma_loop
$A emit $K --target gfx1250 --backend=own --out $O/base.s >/dev/null 2>&1 || exit 4
AMDC_NO_WMMA_REUSE=1 $A emit $K --target gfx1250 --backend=own --out $O/noreuse.s >/dev/null 2>&1 || exit 4
sed -E 's/^(\s*v_wmma_scale_f32_32x16x128_f4 .*)$/\1 matrix_b_scale:MATRIX_SCALE_ROW1/' $O/base.s > $O/row1.s
# raw variants: every WMMA line through llvm-mc, the bytes patched, back as .long words
python3 - $O <<'EOF'
import re, subprocess, sys
o = sys.argv[1]
src = open(f"{o}/base.s").read().splitlines()
wl = [l.strip() for l in src if l.strip().startswith("v_wmma_scale")]
r = subprocess.run(["/opt/rocm/llvm/bin/llvm-mc", "-triple=amdgcn-amd-amdhsa", "-mcpu=gfx1250", "-show-encoding"], input="\n".join(wl) + "\n", capture_output=True, text=True)
enc = {}
for line in r.stdout.splitlines():
    m = re.search(r"^\s*(v_wmma\S+ .*?)\s*; encoding: \[(.*)\]", line)
    if m:
        b = [int(x, 16) for x in m.group(2).split(",")]
        w = [b[4*i] | b[4*i+1] << 8 | b[4*i+2] << 16 | b[4*i+3] << 24 for i in range(len(b) // 4)]
        enc[" ".join(m.group(1).split())] = w
assert len(enc) >= 1, r.stderr[:500]
def emit(name, patch):
    out = []
    for l in src:
        t = " ".join(l.strip().split())
        if t in enc:
            w = patch(list(enc[t]))
            out.append("    .long " + ", ".join(f"0x{x:08x}" for x in w) + "   // " + t)
        else:
            out.append(l)
    open(f"{o}/{name}.s", "w").write("\n".join(out) + "\n")
def s2v0(w):
    w[1] = (w[1] & ~(0x1ff << 18)) | (256 << 18)
    return w
def b78(w):
    w[2] &= ~(1 << 14)
    return w
emit("s2v0", s2v0)
emit("b78", b78)
print("patched", len(enc), "distinct WMMA lines")
EOF
for v in base noreuse row1 s2v0 b78; do $CL -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx1250 -mcode-object-version=6 -o $O/$v.co $O/$v.s 2>&1 | grep -v warning | head -2; done
mxbuild /opt/rocm/bin/amdclang++ -x hip -O2 --offload-arch=gfx1250 --rocm-path=/opt/rocm -std=c++17 tests/gpu/g1250_loop_host.cpp -o $O/host -L/opt/rocm/lib -lamdhip64 -Wl,-rpath,/opt/rocm/lib 2>&1 | grep error | head -3
echo "GPU: $IDLE_GPU"; export PROBE_WATCHDOG_S=20
for v in base noreuse row1 s2v0 b78; do echo "$v: $(gpurun $O/host $O/$v.co $K 1 4 3 2>&1 | grep -oE '"us":[0-9.]+|HANG|rror' | head -1) (1 WG)"; done
for r in 1 2; do for v in base noreuse row1 s2v0 b78; do echo "$v: $(gpurun $O/host $O/$v.co $K 1024 2000 5 2>&1 | grep -oE '"us":[0-9.]+|HANG|rror' | head -1)"; done; done
echo TIMING-DONE
