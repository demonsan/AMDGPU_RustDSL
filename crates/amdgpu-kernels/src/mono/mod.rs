//! `gfx1250` persistent Attention Mono kernels (`dsv41_attn_mono_g1250*`),
//! instantiated over the `opgraph`-generated [`skeleton_dsv41_attn_mono::Dsv41AttnMonoG1250MonoSlots`] trait.

pub mod aid_cert;
pub mod skeleton_dsv41_attn_mono;

use amdgpu_dsl::{FnBuilder, Function};
use amdgpu_stage::g1250_attn_mono::{
    emit_cluster_sync, emit_mhc_delayed_seam, emit_mla_h64_bf16, emit_prelude_for_mode, emit_stamp, emit_wo_a_quant,
    emit_wo_b_split, emit_wq_b_rope, emit_wqkv_a_norm, MonoCfg, MonoCtx, WoaMode,
};
use amdgpu_stage::g1250_attn_mono_w8::{
    emit_mhc_delayed_seam_w8, emit_mla_h64_bf16_w8, emit_wo_a_quant_w8, emit_wo_b_split_w8, emit_wq_b_rope_w8,
    emit_wqkv_a_norm_w8, MONO_W8_THREADS,
};

use skeleton_dsv41_attn_mono::{build_dsv41_attn_mono_g1250, Dsv41AttnMonoG1250MonoSlots};

struct MonoImpl {
    cfg: MonoCfg,
    woa: WoaMode,
    kcluster: bool,
}

impl Dsv41AttnMonoG1250MonoSlots for MonoImpl {
    type Cx = MonoCtx;

    fn prelude(&mut self, b: &mut FnBuilder) -> Self::Cx {
        let mut cx = emit_prelude_for_mode(b, self.cfg, self.woa);
        cx.kcluster = self.kcluster;
        if self.woa.uses_hw() {
            cx.publish_hw_route(b);
        }
        emit_stamp(b, &cx, 0);
        cx
    }

    fn stage_attn_mhc(&mut self, b: &mut FnBuilder, cx: &mut Self::Cx) {
        if self.cfg.w8 {
            emit_mhc_delayed_seam_w8(b, cx, true);
        } else {
            emit_mhc_delayed_seam(b, cx, true);
        }
        emit_stamp(b, cx, 1);
    }

    fn sync_attn_mhc_to_wqkv_a_norm(&mut self, b: &mut FnBuilder, cx: &mut Self::Cx) {
        if cx.kcluster {
            // S0 already published the global statistics. Only X and its scales are needed locally.
            b.fence_release_lite();
            b.barrier();
            b.cluster_barrier();
            b.fence_acquire_lite();
        } else {
            emit_cluster_sync(b, cx, false);
            if self.woa.uses_hw() {
                cx.load_hw_rotation(b);
            }
        }
        emit_stamp(b, cx, 2);
    }

    fn stage_wqkv_a_norm(&mut self, b: &mut FnBuilder, cx: &mut Self::Cx) {
        if self.cfg.w8 {
            emit_wqkv_a_norm_w8(b, cx);
        } else {
            emit_wqkv_a_norm(b, cx);
        }
        emit_stamp(b, cx, 3);
    }

    fn sync_wqkv_a_norm_to_wq_b_rope(&mut self, b: &mut FnBuilder, cx: &mut Self::Cx) {
        emit_cluster_sync(b, cx, false);
        emit_stamp(b, cx, 4);
    }

    fn stage_wq_b_rope(&mut self, b: &mut FnBuilder, cx: &mut Self::Cx) {
        if self.cfg.w8 {
            emit_wq_b_rope_w8(b, cx);
        } else {
            cx.begin_woa_stages(b, self.woa);
            emit_wq_b_rope(b, cx);
        }
        emit_stamp(b, cx, 5);
    }

    fn sync_wq_b_rope_to_mla_h64_bf16(&mut self, b: &mut FnBuilder, cx: &mut Self::Cx) {
        emit_cluster_sync(b, cx, true);
        emit_stamp(b, cx, 6);
    }

    fn stage_mla_h64_bf16(&mut self, b: &mut FnBuilder, cx: &mut Self::Cx) {
        if self.cfg.w8 {
            emit_mla_h64_bf16_w8(b, cx);
        } else {
            emit_mla_h64_bf16(b, cx);
        }
        emit_stamp(b, cx, 7);
    }

    fn sync_mla_h64_bf16_to_wo_a_quant(&mut self, b: &mut FnBuilder, cx: &mut Self::Cx) {
        emit_cluster_sync(b, cx, true);
        emit_stamp(b, cx, 8);
    }

    fn stage_wo_a_quant(&mut self, b: &mut FnBuilder, cx: &mut Self::Cx) {
        if self.cfg.w8 {
            emit_wo_a_quant_w8(b, cx);
        } else {
            emit_wo_a_quant(b, cx);
        }
        emit_stamp(b, cx, 9);
    }

    fn sync_wo_a_quant_to_wo_b_split(&mut self, b: &mut FnBuilder, cx: &mut Self::Cx) {
        emit_cluster_sync(b, cx, true);
        emit_stamp(b, cx, 10);
    }

    fn stage_wo_b_split(&mut self, b: &mut FnBuilder, cx: &mut Self::Cx) {
        if self.cfg.w8 {
            emit_wo_b_split_w8(b, cx);
        } else {
            emit_wo_b_split(b, cx);
            cx.end_woa_stages();
        }
        emit_stamp(b, cx, 11);
    }

    fn sync_wo_b_split_to_ffn_mhc(&mut self, b: &mut FnBuilder, cx: &mut Self::Cx) {
        emit_cluster_sync(b, cx, false);
        emit_stamp(b, cx, 12);
    }

    fn stage_ffn_mhc(&mut self, b: &mut FnBuilder, cx: &mut Self::Cx) {
        if self.cfg.w8 {
            emit_mhc_delayed_seam_w8(b, cx, false);
        } else {
            emit_mhc_delayed_seam(b, cx, false);
        }
        emit_stamp(b, cx, 13);
    }
}

/// Check launch coordinates and a bounded production rendezvous without TDM.
fn cluster_check(name: &str) -> Function {
    use amdgpu_dsl::{ev, DType, Ext, Op, Opnd};
    use amdgpu_stage::g1250_attn_mono::{leader_rendezvous, MONO_LDS_BYTES, MONO_THREADS};
    let mut b = FnBuilder::new(name, MONO_THREADS);
    let bytes = 256 * MONO_THREADS * 4;
    b.arg("hits", DType::Ptr, 0, 8);
    b.arg("sync_ctr", DType::Ptr, 8, 8);
    b.arg("reserved", DType::I32, 280, 4);
    b.arg_tensor("hits", Ext::c(bytes as i64));
    b.arg_tensor("sync_ctr", Ext::c(64 * 4));
    b.grid_is(0, Ext::c(256));
    b.grid_is(1, Ext::c(1));
    b.grid_is(2, Ext::c(1));
    b.lds(MONO_LDS_BYTES as u32);
    let ptr = b.let_(Op::KernargPtr { offset: 0 });
    let psync = b.let_(Op::KernargPtr { offset: 8 });
    let desc = b.buffer_desc(ptr, bytes);
    let r_sync = b.buffer_desc(psync, 64 * 4);
    let tid = b.let_(Op::WorkitemId);
    let wave = b.bind_i32(ev(tid).lshr(5));
    let t6 = b.let_(Op::ReadTtmp { idx: 6 });
    let t9 = b.let_(Op::ReadTtmp { idx: 9 });
    let wic = b.let_(Op::AndI32(Opnd::Val(t6), Opnd::I32(15)));
    let cid = b.let_(Op::AndI32(Opnd::Val(t9), Opnd::I32(15)));
    let wg = b.bind_i32(ev(cid) * 16 + ev(wic));

    let half = b.bind_i32(ev(cid).lshr(3));
    leader_rendezvous(&mut b, r_sync, tid, wave, wic, half, 0, false);
    let offset = b.bind_i32((ev(wg) * MONO_THREADS as i32 + ev(tid)) * 4);
    let one = b.c_i32(1);
    b.buffer_atomic_add_ret_dev(desc, offset, 0i32, 0, one);
    let mut f = b.finish();
    f.lower_opts.push("ralru".into());
    f.kd.push(("cluster_dims".into(), 16));
    f
}

fn build_w8_slots<S: Dsv41AttnMonoG1250MonoSlots>(name: &str, slots: &mut S) -> Function {
    let mut fb = FnBuilder::new(name, MONO_W8_THREADS);
    let b = &mut fb;
    let mut cx = slots.prelude(b);
    slots.stage_attn_mhc(b, &mut cx);
    slots.sync_attn_mhc_to_wqkv_a_norm(b, &mut cx);
    slots.stage_wqkv_a_norm(b, &mut cx);
    slots.sync_wqkv_a_norm_to_wq_b_rope(b, &mut cx);
    slots.stage_wq_b_rope(b, &mut cx);
    slots.sync_wq_b_rope_to_mla_h64_bf16(b, &mut cx);
    slots.stage_mla_h64_bf16(b, &mut cx);
    slots.sync_mla_h64_bf16_to_wo_a_quant(b, &mut cx);
    slots.stage_wo_a_quant(b, &mut cx);
    slots.sync_wo_a_quant_to_wo_b_split(b, &mut cx);
    slots.stage_wo_b_split(b, &mut cx);
    slots.sync_wo_b_split_to_ffn_mhc(b, &mut cx);
    slots.stage_ffn_mhc(b, &mut cx);
    let mut f = fb.finish();
    f.kd.push(("cluster_dims".into(), 16));
    f
}

/// Resolve `dsv41_attn_mono_g1250[_bm{16,48,80,96,128}][_w8][_nopf][_stamps]`
/// or one explicit BM128 W16 experiment:
/// `_bm128_{route,aid,route_hw,aid_hw,pv_hi_hw,woa_w_hw,wqb_w_hw,wob_w_hw,gl2,aid_gl2,s5,aid_s5,kcluster}`,
/// `_bm128_joint_hw`, or `_bm128_joint_qy_hw` (static verification only; never launch).
pub fn by_name(name: &str) -> Option<Function> {
    if name == "dsv41_attn_mono_g1250_cluster_check" {
        return Some(cluster_check(name));
    }
    // Match complete experiment names before parsing legacy suffixes.
    let (mut rest, woa, kcluster) = match name.strip_prefix("dsv41_attn_mono_g1250")? {
        "_bm128_kcluster" => ("_bm128", WoaMode::Baseline, true),
        "_bm128_route" => ("_bm128", WoaMode::Route, false),
        "_bm128_aid" => ("_bm128", WoaMode::Aid, false),
        "_bm128_route_hw" => ("_bm128", WoaMode::RouteHw, false),
        "_bm128_pv_hi_hw" => ("_bm128", WoaMode::PvHiHw, false),
        "_bm128_joint_hw" => ("_bm128", WoaMode::JointHw, false),
        "_bm128_joint_qy_hw" => ("_bm128", WoaMode::JointQyHw, false),
        "_bm128_aid_hw" => ("_bm128", WoaMode::AidHw, false),
        "_bm128_woa_w_hw" => ("_bm128", WoaMode::WeightHw, false),
        "_bm128_wqb_w_hw" => ("_bm128", WoaMode::WqbWeightHw, false),
        "_bm128_wob_w_hw" => ("_bm128", WoaMode::WobWeightHw, false),
        "_bm128_gl2" => ("_bm128", WoaMode::Gl2, false),
        "_bm128_aid_gl2" => ("_bm128", WoaMode::AidGl2, false),
        "_bm128_s5" => ("_bm128", WoaMode::S5, false),
        "_bm128_aid_s5" => ("_bm128", WoaMode::AidS5, false),
        rest => (rest, WoaMode::Baseline, false),
    };
    let mut pf = true;
    let mut stamps = false;
    let mut w8 = false;
    loop {
        if let Some(r) = rest.strip_suffix("_nopf") {
            pf = false;
            rest = r;
        } else if let Some(r) = rest.strip_suffix("_stamps") {
            stamps = true;
            rest = r;
        } else if let Some(r) = rest.strip_suffix("_w8") {
            w8 = true;
            rest = r;
        } else {
            break;
        }
    }
    let bm = match rest {
        "_bm128" => 128,
        "" | "_bm96" => 96,
        "_bm80" => 80,
        "_bm48" => 48,
        "_bm16" => 16,
        _ => return None,
    };
    let mut cfg = if w8 { MonoCfg::new_w8(bm) } else { MonoCfg::new(bm) };
    cfg.inst_prefetch = pf;
    cfg.stamps = stamps;
    let mut slots = MonoImpl { cfg, woa, kcluster };
    let mut f = if w8 {
        build_w8_slots(name, &mut slots)
    } else {
        build_dsv41_attn_mono_g1250(name, &mut slots)
    };
    f.kd.extend([
        ("preload_max".into(), 8),
        ("sched_xdl_nostall".into(), 1),
        ("wmma_reuse".into(), 2),
        ("text_align".into(), 14),
        ("inst_pref_size".into(), -1),
    ]);
    f.lower_opts.extend(
        [
            "dce",
            "scalarize",
            "scalarize2",
            "zeroinit",
            "zeroc",
            "phicoalesce",
            "tdmsel",
            "mulshl",
            "addrhoist",
            "ifskip",
            "cfclean",
            "msbgroup",
            "vopd",
            "mode2",
        ]
        .into_iter()
        .map(String::from),
    );
    if w8 {
        // `256` threads = `8` waves/WG = `2` waves/SIMD -> `512` VGPRs/wave (`s_set_vgpr_msb` + `msblive`).
        f.lower_opts.extend(["msblive".into(), "ralru".into()]);
        f.sched_opts = Some("reorder,ldshoist,limit=480,wmmawar=32,msbtie".into());
    } else if bm == 128 && !stamps {
        f.lower_opts.extend(["ralru".into(), "racompact".into()]);
        f.sched_opts = Some("reorder,ldshoist,limit=156,wmmawar=32,msbtie".into());
    } else if bm == 128 {
        f.lower_opts.push("racompact".into());
        f.sched_opts = Some("reorder,ldshoist,limit=156,wmmawar=32,msbtie".into());
    } else {
        f.sched_opts = Some("reorder,ldshoist,limit=224,wmmawar=32,msbtie".into());
    }
    Some(f)
}
