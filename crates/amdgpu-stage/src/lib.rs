//! L2 stage layer (docs/refactor-4layer-plan.md): pipeline composition over the L3 function layer `amdgpu-tile`.
//!
//! * [`g1250_rows`] / [`g1250_indexer`]: the gfx1250 row / token and DSA indexer stage libraries (docs/g1250-rows.md, docs/g1250-indexer.md).
//! * [`g1250_moe`] / [`g1250_mhc`]: the gfx1250 MoE (gate, route scatter, grouped expert GEMMs, combine) and hyper-connection stage libraries (docs/g1250-moe-mhc.md).
//! * [`stage`]: the stage instance / composition API and the stage registry (fusion stage library); the woven order comes from the Weaver (`amdgpu-codegen`).
//! * [`pipeline`]: the tile pipeline driver (`Cadence::{TwoPhaseOffset, OneWindow, RegStaged}`) with its body trait.
//! * [`contract_stage`]: producer / consumer fragment-layout contracts between stages.
//! * [`components`]: grid / split index maths shared by the attention families.
//! * [`templates`]: the L2 pipeline templates extracted from the kernel families (docs/l2-templates.md).
//!
//! Moved from `amdgpu-tile` (M7 of docs/crate-split.md); `TileIt` stays in `amdgpu_tile::lane` (L3 data).

#![forbid(unsafe_code)]

pub mod attention;
pub mod components;
pub mod contract_stage;
pub mod g1250_attn_mono;
pub mod g1250_attn_mono_w8;
pub mod g1250_indexer;
pub mod g1250_mega;
pub mod g1250_mhc;
pub mod g1250_moe;
pub mod g1250_rows;
pub mod gemm;
pub mod mori_cco;
pub mod mori_rdma;
pub mod pipeline;
pub mod stage;
pub mod templates;
pub mod weave;
pub mod weave_auto;

pub use pipeline::{Cadence, PipeBody, Pipeline};
