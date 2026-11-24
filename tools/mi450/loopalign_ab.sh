# Loop-head alignment A/B (AMDC_LOOP_ALIGN = 0 / 6 / 7): encoder byte check vs clang, one cluster first, the 4096^3 full check, then paired
# 8192^3 timing; the MLA through mla_pair.sh. Stop at the first anomaly.
set -u
type mxbuild >/dev/null 2>&1 || mxbuild() { "$@"; }   # (mi450-exec defines it: HIP hosts are built inside the docker image on node3)
cd "$SRC"; O=$W/lalign; rm -rf $O; mkdir -p $O
[ -z "${IDLE_GPU:-}" ] && { echo NO-IDLE-GPU; exit 251; }
cargo build -q --release --bin amdc 2>&1 | grep -E "^error" | head -3
A="$CARGO_TARGET_DIR/release/amdc"; CL=/opt/rocm/llvm/bin/clang
mxbuild /opt/rocm/bin/amdclang++ -x hip -O2 --offload-arch=gfx1250 --rocm-path=/opt/rocm -std=c++17 -I tests/gpu tests/gpu/g1250_f4own_host.cpp -o $O/own_host -L/opt/rocm/lib -lamdhip64 -Wl,-rpath,/opt/rocm/lib 2>&1 | grep error | head -3
KS=${KS:-"gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry_sshuf_row1 gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry_bf16_cw128_diag_sshuf_row1"}
ALIGNS=${ALIGNS:-"0 6 7"}
# 1. the in-process encoder vs clang with the padding (scratch test, removed afterwards)
cat > crates/amdgpu-kernels/tests/zz_enc_align.rs <<'EOF'
use std::process::Command;
#[test]
fn enc() {
    let ks = std::env::var("KS").unwrap_or_default();
    let dir = std::env::temp_dir().join(format!("encal_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for k in ks.split_whitespace() {
        let f = amdgpu_kernels::kernel_by_name(k).unwrap();
        let c = amdgpu_codegen::compile_target(&f, "gfx1250").unwrap();
        let (s, o, t) = (dir.join(format!("{k}.s")), dir.join(format!("{k}.o")), dir.join(format!("{k}.text")));
        std::fs::write(&s, &c.asm).unwrap();
        assert!(Command::new("/opt/rocm/llvm/bin/clang").args(["-x", "assembler", "-target", "amdgcn-amd-amdhsa", "-mcpu=gfx1250", "-c"]).arg(&s).arg("-o").arg(&o).status().unwrap().success());
        assert!(Command::new("/opt/rocm/llvm/bin/llvm-objcopy").args(["-O", "binary", "--only-section=.text"]).arg(&o).arg(&t).status().unwrap().success());
        let want = std::fs::read(&t).unwrap();
        let body: String = c.asm.lines().take_while(|l| !l.starts_with(".size")).collect::<Vec<_>>().join("\n");
        let got = amdgpu_codegen::amdgpu_target::gfx1250_co::encode_text(&body).unwrap();
        let same = got == want[..got.len().min(want.len())].to_vec();
        println!("ENC {k}: {} bytes, aligns {}, byte-identical to clang: {same}", got.len(), c.asm.lines().filter(|l| l.trim().starts_with(".p2align") ).count());
        assert!(same);
    }
}
EOF
for al in $ALIGNS; do AMDC_LOOP_ALIGN=$al KS="$KS mla_g1250_qh16_ws" cargo test -q --release -p amdgpu-kernels --test zz_enc_align -- --nocapture 2>&1 | grep -E "^ENC|panicked" | sed "s/^/[align $al] /"; done
rm -f crates/amdgpu-kernels/tests/zz_enc_align.rs
export PROBE_WATCHDOG_S=60 CLUSTER=4,4 SCALE_SHUF=1 CHECK_ROWS=16
for k in $KS; do
  case $k in *bf16*) export OUT_BF16=1 BPRESHUF=1;; *) unset OUT_BF16 BPRESHUF;; esac
  for al in $ALIGNS; do
    AMDC_LOOP_ALIGN=$al $A emit $k --target gfx1250 --backend=own --out $O/$k.$al.s >/dev/null 2>$O/err || { echo "$k a$al: emit failed $(tail -1 $O/err)"; exit 4; }
    $A hang-scan $O/$k.$al.s >/dev/null 2>&1 || { echo "$k a$al: hang-scan findings"; exit 4; }
    $CL -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx1250 -mcode-object-version=6 -o $O/$k.$al.co $O/$k.$al.s || exit 5
    r1=$(gpurun $O/own_host $O/$k.$al.co $k 1024 1024 2048 3 256 256 128 2>&1 | grep -oE '"bad":[0-9]+|HANG|REFUSED.*' | head -1)
    [ "$r1" = '"bad":0' ] || { echo "STOP $k a$al one cluster: $r1"; exit 3; }
    r2=$(CHECK_ROWS=0 gpurun $O/own_host $O/$k.$al.co $k 4096 4096 4096 3 256 256 128 2>&1 | grep -oE '"bad":[0-9]+|HANG' | head -1)
    [ "$r2" = '"bad":0' ] || { echo "STOP $k a$al 4096: $r2"; exit 3; }
    echo "$k a$al: one cluster $r1, 4096 $r2"
  done
  for rr in 1 2 3; do for al in $ALIGNS; do
    echo "${k:44:60} a$al 8192: $(gpurun $O/own_host $O/$k.$al.co $k 8192 8192 8192 20 256 256 128 2>&1 | grep -oE '"bad":[0-9]+|"us":[0-9.]+' | tr '\n' ' ')"
  done; done
done
unset OUT_BF16 BPRESHUF
for al in 6 7; do
  echo "== mla_g1250_qh16_ws: A align 0, B align $al"
  NOVENDOR=1 KA=mla_g1250_qh16_ws KB=mla_g1250_qh16_ws A_ENV="X=1" B_ENV="AMDC_LOOP_ALIGN=$al" bash tools/mi450/mla_pair.sh 2>&1 | grep -E "^(KA|KB) |STOP|MLA-PAIR-OK|MLA_FAIL|HANG" | head -26
done
