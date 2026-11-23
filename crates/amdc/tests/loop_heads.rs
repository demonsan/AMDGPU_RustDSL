//! The loop heads of the shipped gfx1250 kernels (tests/golden/loop_heads.tsv) must not move unnoticed: loop speed depends on the code's
//! placement, so a moved loop is re-tuned on hardware (tools/mi450/place_tune.sh) before the golden file is regenerated (tests/golden/README.md).

#[test]
fn the_shipped_gfx1250_loops_have_not_moved() {
    let golden = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/golden/loop_heads.tsv");
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_amdc"))
        .args(["loop-heads", "--shipped", "--check"])
        .arg(&golden)
        .output()
        .expect("run amdc");
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{text}");
}
