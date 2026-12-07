//! L1 model-level op graphs, fusion rules and launch plans (docs/l1-graph.md). The input is a small JSON graph of framework ops (rmsnorm,
//! quant, rope, MoE, attention, ...). The rules (`rules.rs`) map op subgraphs onto the existing fused kernels and their dispatch rules
//! (`crate::dispatch`). The output is a deterministic launch plan (`amdc graph plan`) whose launches name the Python wrapper that executes
//! them. The layer only chooses kernel names and parameters; it never changes code generation.

pub mod canonical;
pub mod rules;
pub mod rules_1250;

use crate::opgraph::json::Json;

/// The closed op vocabulary (docs/l1-graph.md §3). Floats in attributes are JSON strings (the reader has integers only).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpKind {
    /// a + b -> c
    Add,
    /// x, gamma -> y (`eps`)
    RmsNorm,
    /// x -> q, scale: dynamic per-token, scale = max|x| / 448 (fp8 e4m3) or / 127 (int8) (`to`)
    QuantToken,
    /// x -> q, scale: dynamic per group of 128 (fp8) (`to`, `group`)
    QuantGroup,
    /// x -> q, scale: MXFP4 (e2m1 + E8M0 per 32) in the shuffled a4w4 scale layout (`to`)
    QuantMx,
    /// x -> q: static per-tensor fp8, q = x / scale (`to`, `scale`)
    QuantStatic,
    /// x [M, 2D] -> y [M, D]: act(gate) * up (`act`)
    ActMul,
    /// x, positions, cos_sin -> y (`style`)
    Rope,
    /// x, gamma -> y: per-head RMSNorm (`eps`)
    QkNorm,
    /// x0, gamma0, x1, gamma1 -> y0, y1: two RMSNorms of two slices in one launch (`eps`; gfx1250 fuses it with the two `QuantMx`)
    DualRmsNorm,
    /// k, v, slot_mapping, key_cache, value_cache [, scales] -> (caches written in place; blocked fp8: k_scales, v_scales) (`layout`)
    KvCacheWrite,
    /// gating -> weights, ids (`k`, `renorm`)
    TopkSoftmax,
    /// x, w1, w2, ids, weights -> y: the two-stage MoE (`act`, `dtype`, `experts`, `inter`)
    MoeExperts,
    /// q, k, v [, q_scale, k_scale, v_scale] -> o [, lse]: prefill attention, BSHD: bf16 (`causal`) or MXFP8 (fp8 q / k / v with the E8M0
    /// scales and the V descale)
    Attention,
    /// q, k_cache, v_cache, block_table, context_lens -> o: paged decode (`max_context`)
    PagedAttention,
    /// q, kv_cache, block_table, context_lens -> o: MLA decode
    MlaAttention,
    /// q, k, v, o, do, lse -> dq, dk, dv: attention backward, hd128 bf16 BSHD (`causal`)
    AttentionBwd,
    /// a, b [, a_scale, b_scale] -> c [M, N] bf16 = A B^T, B preshuffled (`kind`: bf16 | fp8_rowcol | i8_rowcol | fp8_blockscale | mxfp4; gfx1250: mxfp8 | a8w4 | mxfp4 | bf16 | bf16_router)
    Gemm,
    /// a, b, b_scale [, a_scale] -> c: MXFP4-weight GEMM (`kind`: a16w4 | a8w4)
    GemmW4,
    /// gfx1250: a [B, M, K], b [B, N, K] [, a_scale, b_scale] -> c [B, M, N] bf16: the batched GEMM of the MLA projections (`kind`: mxfp8 | bf16)
    BatchedGemm,
    /// gfx1250: x [M, N], bias [N] -> y [M, N]: the per-column bias add (fuses into the GEMM epilogue)
    Bias,
    /// gfx1250: x [T, 512], gamma [512] -> y [T / R, 512] (+ E8M0 scales): the hierarchical compressed KV, `R` latent rows mean-pooled and RMSNorm'ed (`r`, `to`: bf16 | fp8, `eps`)
    CompressKv,
    /// x, w -> y: implicit-GEMM convolution, bf16 NDHWC (`r`, `s`, `t`, `stride`, `pad`, `dil`, `rows`, `channels_out`)
    Conv,
    /// x [, weights] -> y [T, D]: the MoE top-k sum, weighted or plain
    MoeReduce,
    /// logits -> ids: greedy
    Argmax,
    /// logits, u -> ids: temperature sampling (`temperature`, `top_k`, `top_p`)
    Sample,
    /// logits, seq_lens | row_starts, row_ends -> indices: the sparse-attention indexer top-k (`mode`: decode | prefill, `next_n`)
    TopkPerRow,
    /// gfx1250: q, k_cache, k_scale, head_w, page_table, ctx_lens [, q_scale (mxfp4)] -> logits [T, stride]: the DSA indexer's weighted multi-head scores over a paged index-key cache,
    /// `sum_h head_w[t, h] relu(q[t, h] . K[k] * scale)` (`dtype`: fp8 | mxfp4)
    PagedMqaLogits,
    /// gfx1250: x [T, H, 128] -> q, scale: the orthonormal 32-point Walsh-Hadamard rotation of every MX block and the MX 1x32 quantization (`to`: mxfp8 | mxfp4); after a `Rope` with the attribute `inverse`
    /// the rotation fuses with the inverse RoPE
    RotateQuant,
    /// causal conv1d: fwd x, weight, bias, cu_seqlens, cache_indices, has_initial, conv_states -> out; update x, weight, bias, state
    /// [, state_indices] -> out (`mode`: fwd | update, `silu`, `max_seqlen`)
    CausalConv1d,
    /// gfx1250: scores [M, E], bias [E] [, bias_alt [E], alt_mask [M] (dual bias)] -> weights [M, K] f32, ids [M, K] i32: the DSv4 expert gate (`score`: sqrtsoftplus | sigmoid, `k`, `routed_scale`,
    /// sigmoid: `groups`, `topk_groups`; the renormalised weights are `routed_scale * s / sum(s of the chosen)`)
    MoeGate,
    /// gfx1250: x [M, D] bf16, topk_weights [M, K], topk_ids [M, K], w13 [E, 2 I, D / 2], w13_scale, w2 [E, D, I / 2], w2_scale [, shared_out [M, D]] -> y [M, D] bf16: the grouped MoE (route sort, quantizing
    /// scatter, stage 1 + clamped SwiGLU + MX quantization, stage 2, weighted combine; `experts`, `inter`, `act`: a8w4 | a4w4, `limit`)
    FusedMoE,
    /// gfx1250: h_in [T, 4, D], sublayer_out [T, D], hc_fn [24, 4 D] f32, hc_scale [3] f32, hc_base [24] f32 -> h_out [T, 4, D], x_next [T, D]: the hyper-connection residual seam (`hc`: 4, `sinkhorn_iters`: 20, `hc_eps`,
    /// `rms_eps`); fuses with the following `RmsNorm` + `QuantMx` (mxfp8)
    HcSinkhornMix,
}

impl OpKind {
    pub fn from_name(s: &str) -> Option<OpKind> {
        Some(match s {
            "add" => OpKind::Add,
            "rmsnorm" => OpKind::RmsNorm,
            "quant_token" => OpKind::QuantToken,
            "quant_group" => OpKind::QuantGroup,
            "quant_mx" => OpKind::QuantMx,
            "quant_static" => OpKind::QuantStatic,
            "act_mul" => OpKind::ActMul,
            "rope" => OpKind::Rope,
            "qknorm" => OpKind::QkNorm,
            "dual_rmsnorm" => OpKind::DualRmsNorm,
            "kvcache_write" => OpKind::KvCacheWrite,
            "topk_softmax" => OpKind::TopkSoftmax,
            "moe_experts" => OpKind::MoeExperts,
            "attention" => OpKind::Attention,
            "paged_attention" => OpKind::PagedAttention,
            "mla_attention" => OpKind::MlaAttention,
            "attention_bwd" => OpKind::AttentionBwd,
            "gemm" => OpKind::Gemm,
            "gemm_w4" => OpKind::GemmW4,
            "bmm" => OpKind::BatchedGemm,
            "bias" => OpKind::Bias,
            "compress_kv" => OpKind::CompressKv,
            "conv" => OpKind::Conv,
            "moe_reduce" => OpKind::MoeReduce,
            "argmax" => OpKind::Argmax,
            "sample" => OpKind::Sample,
            "topk_per_row" => OpKind::TopkPerRow,
            "paged_mqa_logits" => OpKind::PagedMqaLogits,
            "rotate_quant" => OpKind::RotateQuant,
            "causal_conv1d" => OpKind::CausalConv1d,
            "moe_gate" => OpKind::MoeGate,
            "fused_moe" => OpKind::FusedMoE,
            "hc_sinkhorn_mix" => OpKind::HcSinkhornMix,
            _ => return None,
        })
    }
    /// (inputs min, inputs max, outputs min, outputs max)
    fn arity(self) -> (usize, usize, usize, usize) {
        match self {
            OpKind::Add => (2, 2, 1, 1),
            OpKind::RmsNorm | OpKind::QkNorm => (2, 2, 1, 1),
            OpKind::DualRmsNorm => (4, 4, 2, 2),
            OpKind::QuantToken | OpKind::QuantGroup | OpKind::QuantMx => (1, 1, 2, 2),
            OpKind::QuantStatic | OpKind::ActMul => (1, 1, 1, 1),
            OpKind::Rope => (3, 3, 1, 1),
            OpKind::KvCacheWrite => (5, 5, 0, 2),
            OpKind::TopkSoftmax => (1, 1, 2, 2),
            OpKind::MoeExperts => (5, 5, 1, 1),
            OpKind::Attention => (3, 7, 1, 2),
            OpKind::PagedAttention => (5, 5, 1, 1),
            OpKind::MlaAttention => (4, 4, 1, 1),
            OpKind::AttentionBwd => (6, 6, 3, 3),
            OpKind::Gemm => (2, 4, 1, 1),
            OpKind::GemmW4 => (3, 4, 1, 1),
            OpKind::BatchedGemm => (2, 4, 1, 1),
            OpKind::Bias => (2, 2, 1, 1),
            OpKind::CompressKv => (2, 2, 1, 2),
            OpKind::Conv => (2, 2, 1, 1),
            OpKind::MoeReduce => (1, 2, 1, 1),
            OpKind::Argmax => (1, 1, 1, 1),
            OpKind::Sample => (2, 2, 1, 1),
            OpKind::TopkPerRow => (2, 3, 1, 1),
            OpKind::PagedMqaLogits => (6, 7, 1, 1),
            OpKind::RotateQuant => (1, 1, 2, 2),
            OpKind::CausalConv1d => (4, 7, 1, 1),
            OpKind::MoeGate => (2, 4, 2, 2),
            OpKind::FusedMoE => (7, 8, 1, 1),
            OpKind::HcSinkhornMix => (5, 5, 2, 2),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Dim {
    N(i64),
    Sym(String),
}

#[derive(Clone, Debug)]
pub struct TensorDecl {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<Dim>,
}

#[derive(Clone, Debug)]
pub struct OpNode {
    pub id: String,
    pub kind: OpKind,
    pub ins: Vec<String>,
    pub outs: Vec<String>,
    pub attrs: Vec<(String, Json)>,
}

impl OpNode {
    pub fn attr(&self, k: &str) -> Option<&Json> {
        self.attrs.iter().find(|(n, _)| n == k).map(|(_, v)| v)
    }
    pub fn attr_str(&self, k: &str) -> Option<&str> {
        self.attr(k).and_then(|v| v.str())
    }
    pub fn attr_int(&self, k: &str) -> Option<i64> {
        self.attr(k).and_then(|v| v.int())
    }
    pub fn attr_bool(&self, k: &str) -> Option<bool> {
        self.attr(k).and_then(|v| v.bool().or_else(|| v.int().map(|i| i != 0)))
    }
}

/// A model-level op graph (docs/l1-graph.md §2). Ops are listed in a topological order (checked).
#[derive(Clone, Debug)]
pub struct ModelGraph {
    pub tensors: Vec<TensorDecl>,
    pub dims: Vec<(String, i64)>,
    pub ops: Vec<OpNode>,
    pub outputs: Vec<String>,
    pub cus: u64,
}

impl ModelGraph {
    pub fn from_json_str(s: &str) -> Result<ModelGraph, String> {
        let j = Json::parse(s)?;
        let obj = |k: &str| -> Result<&[(String, Json)], String> {
            match j.get(k) {
                Some(Json::Obj(v)) => Ok(v),
                None => Ok(&[]),
                _ => Err(format!("graph: `{k}` must be an object")),
            }
        };
        let mut tensors = Vec::new();
        for (name, t) in obj("tensors")? {
            let dtype = t.get("dtype").and_then(|d| d.str()).ok_or(format!("tensor {name}: dtype"))?.to_string();
            let shape = t
                .get("shape")
                .and_then(|s| s.arr())
                .ok_or(format!("tensor {name}: shape"))?
                .iter()
                .map(|d| match d {
                    Json::Int(i) => Ok(Dim::N(*i)),
                    Json::Str(s) => Ok(Dim::Sym(s.clone())),
                    _ => Err(format!("tensor {name}: a dim is an integer or a symbol")),
                })
                .collect::<Result<Vec<_>, _>>()?;
            tensors.push(TensorDecl { name: name.clone(), dtype, shape });
        }
        let dims = obj("dims")?.iter().map(|(k, v)| v.int().map(|i| (k.clone(), i)).ok_or(format!("dims.{k}: integer"))).collect::<Result<Vec<_>, _>>()?;
        let strs = |v: Option<&Json>, what: &str| -> Result<Vec<String>, String> {
            match v {
                None => Ok(Vec::new()),
                Some(Json::Arr(a)) => a.iter().map(|x| x.str().map(|s| s.to_string()).ok_or(format!("{what}: strings"))).collect(),
                _ => Err(format!("{what}: an array")),
            }
        };
        let mut ops = Vec::new();
        for o in j.get("ops").and_then(|o| o.arr()).ok_or("graph: `ops` array")? {
            let id = o.get("id").and_then(|x| x.str()).ok_or("op: id")?.to_string();
            let kn = o.get("op").and_then(|x| x.str()).ok_or(format!("op {id}: op"))?;
            let kind = OpKind::from_name(kn).ok_or(format!("op {id}: unknown op `{kn}`"))?;
            let attrs = match o.get("attrs") {
                Some(Json::Obj(v)) => v.clone(),
                None => Vec::new(),
                _ => return Err(format!("op {id}: attrs must be an object")),
            };
            ops.push(OpNode { kind, ins: strs(o.get("in"), &format!("op {id}: in"))?, outs: strs(o.get("out"), &format!("op {id}: out"))?, attrs, id });
        }
        let outputs = strs(j.get("outputs"), "outputs")?;
        let cus = j.get("target").and_then(|t| t.get("cus")).and_then(|c| c.int()).unwrap_or(256) as u64;
        let g = ModelGraph { tensors, dims, ops, outputs, cus };
        g.validate()?;
        Ok(g)
    }

    fn validate(&self) -> Result<(), String> {
        let mut produced: Vec<&str> = Vec::new();
        for o in &self.ops {
            let (imin, imax, omin, omax) = o.kind.arity();
            if o.ins.len() < imin || o.ins.len() > imax || o.outs.len() < omin || o.outs.len() > omax {
                return Err(format!("op {}: {:?} takes {imin}..={imax} inputs and {omin}..={omax} outputs", o.id, o.kind));
            }
            for t in o.ins.iter().chain(o.outs.iter()) {
                if self.tensor(t).is_none() {
                    return Err(format!("op {}: undeclared tensor `{t}`", o.id));
                }
            }
            for t in &o.ins {
                if self.producer(t).is_some_and(|p| !produced.contains(&self.ops[p].id.as_str())) {
                    return Err(format!("op {}: `{t}` is produced by a later op (ops must be in topological order)", o.id));
                }
            }
            for t in &o.outs {
                if self.ops.iter().filter(|p| p.outs.contains(t)).count() > 1 {
                    return Err(format!("tensor `{t}` has more than one producer"));
                }
            }
            produced.push(&o.id);
        }
        for t in &self.outputs {
            if self.tensor(t).is_none() {
                return Err(format!("outputs: undeclared tensor `{t}`"));
            }
        }
        Ok(())
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorDecl> {
        self.tensors.iter().find(|t| t.name == name)
    }
    pub fn dtype(&self, name: &str) -> &str {
        self.tensor(name).map(|t| t.dtype.as_str()).unwrap_or("")
    }
    /// The concrete shape (symbols resolved through `dims`).
    pub fn shape(&self, name: &str) -> Result<Vec<i64>, String> {
        let t = self.tensor(name).ok_or(format!("undeclared tensor `{name}`"))?;
        t.shape
            .iter()
            .map(|d| match d {
                Dim::N(i) => Ok(*i),
                Dim::Sym(s) => self.dims.iter().find(|(k, _)| k == s).map(|(_, v)| *v).ok_or(format!("tensor `{name}`: dim `{s}` is not bound in `dims`")),
            })
            .collect()
    }
    pub fn producer(&self, t: &str) -> Option<usize> {
        self.ops.iter().position(|o| o.outs.iter().any(|x| x == t))
    }
    /// (op index, input index) of every read of `t`
    pub fn consumers(&self, t: &str) -> Vec<(usize, usize)> {
        let mut v = Vec::new();
        for (i, o) in self.ops.iter().enumerate() {
            for (k, x) in o.ins.iter().enumerate() {
                if x == t {
                    v.push((i, k));
                }
            }
        }
        v
    }
    pub fn is_output(&self, t: &str) -> bool {
        self.outputs.iter().any(|x| x == t)
    }
}

/// One planned launch group: one or more kernels, executed by one Python wrapper (`py`) with the bindings `bind` (wrapper parameter ->
/// graph tensor).
#[derive(Clone, Debug, PartialEq)]
pub struct Launch {
    pub rule: &'static str,
    pub covers: Vec<String>,
    pub kernels: Vec<String>,
    pub py: &'static str,
    pub bind: Vec<(&'static str, String)>,
    pub params: Vec<(String, Json)>,
    /// plan-owned workspaces (name, bytes); the contents are undefined at the start of a launch, EXCEPT a workspace whose name ends in `_ctr` (the arrival counters of a multi-CTA kernel): it is zeroed ONCE at allocation and every launch leaves it zero again
    pub workspaces: Vec<(String, i64)>,
    /// multi-kernel launches: each kernel with the tensors / workspaces it reads and writes, in launch order (empty for one kernel)
    pub steps: Vec<KStep>,
}

/// One kernel of a multi-kernel launch (docs/l1-graph.md step 3: the per-launch data flow through the plan-owned workspaces).
#[derive(Clone, Debug, PartialEq)]
pub struct KStep {
    pub kernel: String,
    pub reads: Vec<String>,
    pub writes: Vec<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Rejected {
    pub rule: &'static str,
    pub at: String,
    pub why: String,
}

#[derive(Clone, Debug, PartialEq, Default)]
pub struct Plan {
    pub launches: Vec<Launch>,
    pub rejected: Vec<Rejected>,
    /// ops no rule covers (no kernel exists for them alone, or the shapes are unsupported)
    pub errors: Vec<(String, String)>,
}

impl Plan {
    pub fn to_json(&self) -> Json {
        let launches = self
            .launches
            .iter()
            .map(|l| {
                Json::Obj(vec![
                    ("rule".into(), Json::Str(l.rule.into())),
                    ("covers".into(), Json::Arr(l.covers.iter().map(|c| Json::Str(c.clone())).collect())),
                    ("kernels".into(), Json::Arr(l.kernels.iter().map(|c| Json::Str(c.clone())).collect())),
                    ("py".into(), Json::Str(l.py.into())),
                    ("bind".into(), Json::Obj(l.bind.iter().map(|(k, v)| (k.to_string(), Json::Str(v.clone()))).collect())),
                    ("params".into(), Json::Obj(l.params.clone())),
                    ("workspaces".into(), Json::Arr(l.workspaces.iter().map(|(n, b)| Json::Obj(vec![("name".into(), Json::Str(n.clone())), ("bytes".into(), Json::Int(*b))])).collect())),
                    (
                        "steps".into(),
                        Json::Arr(
                            l.steps
                                .iter()
                                .map(|s| {
                                    let strs = |v: &[String]| Json::Arr(v.iter().map(|x| Json::Str(x.clone())).collect());
                                    Json::Obj(vec![("kernel".into(), Json::Str(s.kernel.clone())), ("reads".into(), strs(&s.reads)), ("writes".into(), strs(&s.writes))])
                                })
                                .collect(),
                        ),
                    ),
                ])
            })
            .collect();
        let rejected = self
            .rejected
            .iter()
            .map(|r| Json::Obj(vec![("rule".into(), Json::Str(r.rule.into())), ("at".into(), Json::Str(r.at.clone())), ("why".into(), Json::Str(r.why.clone()))]))
            .collect();
        let errors = self.errors.iter().map(|(op, why)| Json::Obj(vec![("op".into(), Json::Str(op.clone())), ("why".into(), Json::Str(why.clone()))])).collect();
        Json::Obj(vec![("launches".into(), Json::Arr(launches)), ("rejected".into(), Json::Arr(rejected)), ("errors".into(), Json::Arr(errors))])
    }
}

/// A rule step: the op kind and its links to the previous step (previous step's output index, this step's input index).
pub struct Step {
    pub kind: OpKind,
    pub links: &'static [(usize, usize)],
}

/// A fusion rule (docs/l1-graph.md §4): a chain pattern, the interior tensors the kernel still writes (`exposes`: (step, output index)), and
/// the plan function (Err = the shapes / dtypes / attributes are outside the fused kernel's supported set; the reason is reported).
pub struct Rule {
    pub name: &'static str,
    pub steps: &'static [Step],
    pub exposes: &'static [(usize, usize)],
    pub plan: fn(&ModelGraph, &[usize]) -> Result<Launch, String>,
}

/// Plans the graph: maximal munch over the ops in order (longest rules first), then the single-op rules for the rest.
pub fn plan(g: &ModelGraph) -> Plan {
    plan_with(g, true)
}

/// `plan` with the fused rules switched off (`fuse = false`): every op through its single-op rule (the unfused reference plan of the
/// numerics check, docs/l1-graph.md §7.3).
pub fn plan_with(g: &ModelGraph, fuse: bool) -> Plan {
    let rs: Vec<&Rule> = if fuse { rules::FUSED.iter().collect() } else { Vec::new() };
    plan_rules(g, rs, vec![false; g.ops.len()], Vec::new(), rules::single)
}

/// The architectures the launch plans know (docs/l1-graph.md).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TargetArch {
    /// MI355X (CDNA4, wave64): the shipped rules (`plan`)
    Gfx950,
    /// MI450 (wave32): the gfx1250 row / token families (`rules_1250`, docs/g1250-rows.md)
    Gfx1250,
}

impl TargetArch {
    pub fn from_name(s: &str) -> Option<TargetArch> {
        match s {
            "gfx950" => Some(TargetArch::Gfx950),
            "gfx1250" => Some(TargetArch::Gfx1250),
            _ => None,
        }
    }
}

/// Plans the graph for a target: `gfx950` is exactly [`plan`]; `gfx1250` fuses the row families (`rules_1250`: `Add + RmsNorm + QuantMx`, `RmsNorm +
/// QuantMx`, `Add + RmsNorm`, `ActMul(silu, limit) + QuantMx`, `DualRmsNorm + 2 QuantMx`, `QkNorm + Rope + KvCacheWrite`) with the shape-regime kernels of
/// `crate::dispatch::g1250_*`. Err: an unknown target.
pub fn plan_for_target(g: &ModelGraph, target: &str) -> Result<Plan, String> {
    match TargetArch::from_name(target).ok_or_else(|| format!("unknown target `{target}` (gfx950 | gfx1250)"))? {
        TargetArch::Gfx950 => Ok(plan(g)),
        TargetArch::Gfx1250 => {
            let mut covered = vec![false; g.ops.len()];
            let (duals, rejected) = rules_1250::match_dual(g, &covered);
            let mut pre = Vec::new();
            for (ops, l) in duals {
                for &i in &ops {
                    covered[i] = true;
                }
                pre.push((ops[0], l));
            }
            let mut p = plan_rules(g, rules_1250::FUSED_1250.iter().chain(rules_1250::FUSED_MHC_1250.iter()).collect(), covered, pre, rules_1250::single_1250);
            p.rejected.extend(rejected.into_iter().map(|(at, why)| Rejected { rule: "dual_rmsnorm+quant_mx.g1250", at, why }));
            Ok(p)
        }
    }
}

/// Maximal munch of `rules` (longest first) over the ops not yet `covered`, then `single` for the rest; `pre` are launches already planned (at their op index).
fn plan_rules(g: &ModelGraph, mut rs: Vec<&Rule>, mut covered: Vec<bool>, pre: Vec<(usize, Launch)>, single: fn(&ModelGraph, usize) -> Result<Launch, String>) -> Plan {
    rs.sort_by_key(|r| std::cmp::Reverse(r.steps.len()));
    let mut out = Plan::default();
    let mut launches: Vec<(usize, Launch)> = pre;
    for s in 0..g.ops.len() {
        if covered[s] {
            continue;
        }
        for r in &rs {
            match match_rule(g, r, s, &covered) {
                Ok(None) => {}
                Ok(Some(m)) => match (r.plan)(g, &m) {
                    Ok(l) => {
                        for &i in &m {
                            covered[i] = true;
                        }
                        launches.push((s, l));
                        break;
                    }
                    Err(why) => out.rejected.push(Rejected { rule: r.name, at: g.ops[s].id.clone(), why }),
                },
                Err(why) => out.rejected.push(Rejected { rule: r.name, at: g.ops[s].id.clone(), why }),
            }
        }
    }
    for (i, o) in g.ops.iter().enumerate() {
        if !covered[i] {
            match single(g, i) {
                Ok(l) => launches.push((i, l)),
                Err(why) => out.errors.push((o.id.clone(), why)),
            }
        }
    }
    launches.sort_by_key(|(i, _)| *i);
    out.launches = launches.into_iter().map(|(_, l)| l).collect();
    out
}

/// Ok(None): the pattern does not start here; Ok(Some(ops)): a structural match; Err: structural match with an interior tensor that escapes.
fn match_rule(g: &ModelGraph, r: &Rule, s: usize, covered: &[bool]) -> Result<Option<Vec<usize>>, String> {
    if g.ops[s].kind != r.steps[0].kind {
        return Ok(None);
    }
    let mut m = vec![s];
    for (si, st) in r.steps.iter().enumerate().skip(1) {
        let prev = &g.ops[m[si - 1]];
        let (po, pi) = st.links[0];
        let Some(t) = prev.outs.get(po) else { return Ok(None) };
        let cand = g.consumers(t).into_iter().find(|&(c, k)| {
            k == pi && !covered[c] && g.ops[c].kind == st.kind && st.links.iter().all(|&(o2, i2)| prev.outs.get(o2).is_some_and(|x| g.ops[c].ins.get(i2) == Some(x)))
        });
        let Some((c, _)) = cand else { return Ok(None) };
        m.push(c);
    }
    // interior tensors: read only inside the match and not graph outputs, unless the rule exposes them
    for (si, st) in r.steps.iter().enumerate().skip(1) {
        for &(po, _) in st.links {
            if r.exposes.contains(&(si - 1, po)) {
                continue;
            }
            let t = &g.ops[m[si - 1]].outs[po];
            if g.is_output(t) {
                return Err(format!("interior tensor `{t}` is a graph output"));
            }
            if let Some(&(c, _)) = g.consumers(t).iter().find(|(c, _)| !m.contains(c)) {
                return Err(format!("interior tensor `{t}` is also read by op {}", g.ops[c].id));
            }
        }
    }
    Ok(Some(m))
}

/// `amdc graph plan`: the plan of a JSON graph as pretty JSON.
pub fn plan_json(text: &str) -> Result<(String, bool), String> {
    let g = ModelGraph::from_json_str(text)?;
    let p = plan(&g);
    Ok((p.to_json().to_string_pretty(), p.errors.is_empty()))
}
