# Sustained power / energy A/B of GEMM kernels at the node's power cap (a mi450-exec payload; Docker flow: the GPU run goes through gpurun).
#
# Why: at 16384^2 the MI450 sits at its 2.5 kW socket cap in sustained runs, so time = energy per WMMA / power: a kernel that spends fewer joules per
# WMMA wins even with more cycles per tile, and 12-launch bursts (the usual timing loop) hide the throttling (the shipped bf16 kernel is 8 - 17 % slower
# sustained than in bursts, the vendor 1 - 2 %). Sustained numbers are the production truth for big GEMMs.
#
# Usage:   mi450-exec.ps1 -Node <node> -Sync -Tag <tag> -Repo <checkout> -TimeoutSec 3000 -GpuTimeoutSec 2600 -PayloadFile tools/mi450/energy_ab.sh
# Config:  a shell file (default tools/mi450/energy_ab.conf in the synced checkout; override with ENERGY_AB_CONF=<path relative to the checkout>) that sets
#            SHAPES="16384x16384x8192 8192x8192x4096"        # MxNxK, M and N multiples of 256, K a multiple of 1024
#            SECONDS_RUN=2                                   # sustained duration of every run (STANDING LIMIT: at most 2 s)
#            ROUNDS=2                                        # alternating rounds (kernels are interleaved inside a round; at most 2)
#          (standing limits since 2026-11-24: >= 10 s cool-down between legs, ~60 s GPU-busy per payload; anomaly -> stop)
#            KERNELS=( "label|own|<kernel name for `amdc emit`>|<BPRESHUF mode>[|<VAR=value for the emit, e.g. AMDC_NO_WMMA_REUSE=1>]"      # our kernel, bf16 output, host mode 1 (BPRESHUF=1), 4 (A + B tiles), 5
#                      "vendorB|vendorB"  "vendorAB|vendorAB" )                       # the vendor's BpreShuffle / ABpreShuffle 256x256 ps kernel
# Output:  per run: loaded samples (power >= 2000 W), mean socket power (W), mean GFX clock (mean over the GFX domains of amd-smi), us per launch,
#          nJ per WMMA (power x us / WMMAs per launch), and the time against the first kernel of the list; raw samples in $W/pw_<label>_<shape>_<round>.txt.
# No-smi nodes (MX_NOSMI=1 from mi450-exec, or ENERGY_AB_NOSMI=1): TIMING-ONLY mode - the same sustained, alternating runs
#          (>= SECONDS_RUN per launch loop), us per launch and the time against the first kernel; no power / clock sampling, no nJ.
# Method:  amd-smi metric --power --clock every ~0.3 s while the kernel loops (own_host: iters = SECONDS_RUN / the calibrated us; vendor_host:
#          MIN_SAMPLE_MS); samples from t0 + 1 s to t1 - 0.5 s with power >= 2000 W; WMMAs per launch = (M / 256) (N / 256) x 8 x 16 x (K / 128).
set -u
cd "$SRC"
CONF=${ENERGY_AB_CONF:-tools/mi450/energy_ab.conf}
[ -f "$CONF" ] || { echo "no config $CONF"; exit 2; }
. "$CONF"
: "${SHAPES:?}" "${KERNELS:?}"
SECONDS_RUN=${SECONDS_RUN:-2}; ROUNDS=${ROUNDS:-2}; SKIP_START=${SKIP_START:-1.0}   # SKIP_START: seconds of a run before the power samples count (the short legs use 0.5)
# STANDING LIMITS (2026-11-24: sustained high-power runs can trigger system-instability hangs): at most 2 s per kernel run, at most
# 2 rounds, a cool-down of at least 10 s between legs, and at most ~60 s of GPU-busy time per payload (estimated: legs x (run + its
# calibration) - refused above it). The limits are not configurable upward.
COOL=${COOL_S:-10}; [ "$COOL" -lt 10 ] && COOL=10
awk -v s="$SECONDS_RUN" 'BEGIN{exit !(s + 0 > 2)}' && { echo "energy_ab: SECONDS_RUN=$SECONDS_RUN capped to 2 (standing limit)"; SECONDS_RUN=2; }
[ "$ROUNDS" -gt 2 ] && { echo "energy_ab: ROUNDS=$ROUNDS capped to 2 (standing limit)"; ROUNDS=2; }
NOSMI=0; { [ "${MX_NOSMI:-0}" = 1 ] || [ "${ENERGY_AB_NOSMI:-0}" = 1 ]; } && NOSMI=1
O="$W/rcbin"; mkdir -p $O/en
A="$CARGO_TARGET_DIR/release/amdc"; CL=/opt/rocm/llvm/bin/clang
cargo build --release --bin amdc -j 32 > $W/build.log 2>&1
H="-x hip -O2 -w --offload-arch=gfx1250 --rocm-path=/opt/rocm -std=c++17 -Itests/gpu -L/opt/rocm/lib -lamdhip64 -Wl,-rpath,/opt/rocm/lib"
[ -x $O/own_host_d ] && [ $O/own_host_d -nt tests/gpu/g1250_f4own_host.cpp ] || mxbuild /opt/rocm/bin/amdclang++ $H tests/gpu/g1250_f4own_host.cpp -o $O/own_host_d || { echo "HOST-BUILD-FAIL own"; exit 6; }
[ -x $O/vendor_host_d ] && [ $O/vendor_host_d -nt tests/gpu/g1250_f4gemm_host.cpp ] || mxbuild /opt/rocm/bin/amdclang++ $H tests/gpu/g1250_f4gemm_host.cpp -o $O/vendor_host_d || { echo "HOST-BUILD-FAIL vendor"; exit 6; }
VD=$BASE/vendor/gfx1250/f4gemm
declare -A CO KN MODE KIND REN
LABELS=()
for e in "${KERNELS[@]}"; do
  IFS='|' read -r label kind name mode eenv renv <<< "$e"
  REN[$label]=${renv:-}   # extra environment of the host run (own kernels), e.g. SCALE_LO=124 SCALE_N=7
  LABELS+=("$label"); KIND[$label]=$kind
  case $kind in
    own) KN[$label]=$name; MODE[$label]=${mode:-1}; CO[$label]=$O/en/$label.co
         env X=1 $(for tk in ${eenv:-}; do case $tk in STRIP_*) ;; *) echo $tk;; esac; done) $A emit $name --target gfx1250 --backend=own --out $O/en/$label.s > $O/en/$label.log 2>&1 || { echo "EMIT-FAIL $label: $(head -2 $O/en/$label.log | cut -c1-240)"; exit 4; }
         case "${eenv:-}" in *STRIP_ALU=1*) sed -i '/^[[:space:]]*s_wait_alu/d' $O/en/$label.s;; esac
         # accounting-only deletion variants (the result is wrong, never used for correctness): STRIP_DSCNT / STRIP_TENSOR remove every s_wait_dscnt / s_wait_tensorcnt of the kernel
         case "${eenv:-}" in *STRIP_DSCNT=1*) sed -i '/^[[:space:]]*s_wait_dscnt/d' $O/en/$label.s;; esac
         case "${eenv:-}" in *STRIP_TENSOR=1*) sed -i '/^[[:space:]]*s_wait_tensorcnt/d' $O/en/$label.s;; esac
         case "${eenv:-}" in *STRIP_TDM=1*) sed -i '/^[[:space:]]*tensor_load_to_lds/d' $O/en/$label.s;; esac   # (every TDM load, prologue included: accounting only)
         for tk in ${eenv:-}; do case $tk in STRIP_TDMG1=*) g1=${tk#STRIP_TDMG1=}; sed -i "/^[[:space:]]*tensor_load_to_lds.*s\\[$g1\\]/d" $O/en/$label.s;; esac; done   # (the TDM loads whose group-1 descriptor registers are s[<g1>], e.g. 88:95: one operand class)
         for kv in ${eenv:-}; do case $kv in TEXT_EDIT=*) python3 "$SRC/${kv#TEXT_EDIT=}" $O/en/$label.s ${eenv} || { echo "TEXT-EDIT-FAIL $label"; exit 4; };; esac; done   # a text edit of the emitted kernel (e.g. tools/mi450/tdm_th_edit.py TH_LOOPS=...)
         for kdt in ${eenv:-}; do case $kdt in KD_*=*) kdn=${kdt#KD_}; kdk=${kdn%%=*}; kdv=${kdn#*=}; if grep -q "^[[:space:]]*\.amdhsa_$kdk " $O/en/$label.s; then sed -i -E "s/^([[:space:]]*\.amdhsa_$kdk )[0-9]+/\1$kdv/" $O/en/$label.s; else sed -i -E "s/^([[:space:]]*\.amdhsa_next_free_vgpr .*)/\1\n    .amdhsa_$kdk $kdv/" $O/en/$label.s; fi;; esac; done   # kernel-descriptor mutations (accounting): KD_<amdhsa directive>=<value>   # energy accounting ONLY (wrong results): drop every s_wait_alu
         $CL -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx1250 -mcode-object-version=6 -o ${CO[$label]} $O/en/$label.s 2>/dev/null || { echo "CLANG-FAIL $label"; exit 5; } ;;
    vendorB)  CO[$label]=$VD/f4gemm_bf16_mxfp4_BpreShuffle_256x256_4x4_ps.co;  KN[$label]=_ZN5aiter44f4gemm_bf16_mxfp4_BpreShuffle_256x256_4x4_psE ;;
    vendorAB) CO[$label]=$VD/f4gemm_bf16_mxfp4_ABpreShuffle_256x256_4x4_ps.co; KN[$label]=_ZN5aiter45f4gemm_bf16_mxfp4_ABpreShuffle_256x256_4x4_psE ;;
    vco)      CO[$label]=$name; KN[$label]=$mode ;;   # any vendor-ABI code object (e.g. a replica built outside the repo): "label|vco|<co path>|<kernel>"
    *) echo "unknown kind $kind"; exit 2 ;;
  esac
done
[ -n "${IDLE_GPU:-}" ] || { echo "NO-IDLE-GPU: refusing to run (no GPU lock held)"; exit 7; }
NSH=$(echo $SHAPES | wc -w); NLEG=$((NSH * ROUNDS * ${#LABELS[@]}))
BUSY=$(awk -v n=$NLEG -v s=$SECONDS_RUN 'BEGIN{printf "%d", n * (s + 0.5)}')   # (+ 0.5 s: the 20-launch calibration of our kernels)
[ "$BUSY" -le 60 ] || { echo "energy_ab: REFUSED - $NLEG legs x ${SECONDS_RUN} s = ~${BUSY} s of GPU-busy time (the standing limit is ~60 s per payload): fewer shapes / kernels / rounds"; exit 3; }
G=$IDLE_GPU
echo "GPU $G $(hostname) $(date +%H:%M:%S); shapes: $SHAPES; ${SECONDS_RUN}s x $ROUNDS rounds$([ $NOSMI = 1 ] && echo '; TIMING ONLY (no smi on this node: no power / clock / nJ)')"
own_run() { l=$1; it=$2; gpurun timeout 90 env PROBE_WATCHDOG_S=30 CLUSTER=4,4 SCALE_SHUF=1 OUT_BF16=1 BPRESHUF=${MODE[$l]} CHECK_ROWS=0 SKIPCHECK=1 ${REN[$l]:-} $O/own_host_d ${CO[$l]} ${KN[$l]} $M $N $K $it 256 256 128 2>&1; }
vend_run() { l=$1; gpurun timeout 90 env PROBE_WATCHDOG_S=30 SAMPLES=1 MIN_SAMPLE_MS=$((SECONDS_RUN * 1000)) WARMUP=20 ${REN[$l]:-} $O/vendor_host_d ${CO[$l]} ${KN[$l]} $M $N $K 1 20 60000 2>&1; }
us_of() { grep -E '^\{"host"' | sed -nE 's/.*"us":([0-9.]+).*/\1/p' | head -1; }
# (nosmi-guarded: the sampler only runs when NOSMI = 0; mi450-exec's payload scan accepts this line)
sampler() { out=$1; while :; do t=$(date +%s.%N); amd-smi metric -g $G --power --clock 2>/dev/null | awk -v t=$t '/SOCKET_POWER/ {p=$2} /CLK:/ && !/MIN_CLK|MAX_CLK/ {c+=$2; n++} END {printf "%s %s %.0f\n", t, p, (n ? c/n : 0)}' >> $out; done; }
measure() { l=$1; tag=$2; f=$W/pw_${l}_${tag}.txt; : > $f
  echo "[leg $l $tag $(date +%H:%M:%S)]"   # progress line: a stalled leg is located by the last one printed
  sleep $COOL   # the cool-down between legs (standing limit)
  if [ "${KIND[$l]}" = own ]; then us0=$(own_run $l 20 | us_of); it=$(awk -v s=$SECONDS_RUN -v u=${us0:-1000} -v cap=${ITERS_CAP:-20000} 'BEGIN{v=int(s*1e6/u); if (v<50) v=50; if (v>cap) v=cap; print v}'); fi
  if [ $NOSMI = 1 ]; then
    if [ "${KIND[$l]}" = own ]; then out=$(own_run $l $it); else out=$(vend_run $l); fi
    us=$(echo "$out" | us_of)
    awk -v us=${us:-0} -v l=$l -v base=${BASE_US:-0} -v ss=$SKIP_START 'BEGIN{ if (us > 0) {d = base > 0 ? sprintf("%+.1f %%", (us / base - 1) * 100) : "base"; printf "%-14s %9.2f us (sustained)  %s\n", l, us, d} else printf "%-14s no time (run failed?)\n", l }'
    LAST_US=$us
    return
  fi
  sampler $f & SP=$!; sleep 1.0; t0=$(date +%s.%N)
  if [ "${KIND[$l]}" = own ]; then out=$(own_run $l $it); else out=$(vend_run $l); fi
  t1=$(date +%s.%N); kill $SP 2>/dev/null; wait $SP 2>/dev/null
  us=$(echo "$out" | us_of)
  awk -v a=$t0 -v b=$t1 -v us=${us:-0} -v l=$l -v M=$M -v N=$N -v K=$K -v base=${BASE_US:-0} -v ss=$SKIP_START 'BEGIN{s=0;c=0;n=0} {if ($1 > a + ss && $1 < b - 0.5 && $2 >= 2000) {s += $2; c += $3; n++}}
    END {if (n && us > 0) {p = s / n; w = (M / 256) * (N / 256) * 8 * 16 * (K / 128); jl = p * us * 1e-6; d = base > 0 ? sprintf("%+.1f %%", (us / base - 1) * 100) : "base"; printf "%-14s %2d samples  %7.1f W  %5.0f MHz  %9.2f us  %7.3f nJ/WMMA  %s\n", l, n, p, c / n, us, jl / w * 1e9, d} else printf "%-14s no usable samples (%d, us %s)\n", l, n, us}' $f
  LAST_US=$us
}
for shape in $SHAPES; do
  IFS=x read -r M N K <<< "$shape"
  if [ $NOSMI = 1 ]; then echo "### $shape: sustained (timing only)"; else echo "### $shape: sustained, loaded samples (power >= 2000 W)"; fi
  for r in $(seq 1 $ROUNDS); do
    BASE_US=0; first=1
    for l in "${LABELS[@]}"; do
      measure $l ${shape}_$r
      [ $first = 1 ] && { BASE_US=$LAST_US; first=0; }
    done
    echo "--"
  done
done
