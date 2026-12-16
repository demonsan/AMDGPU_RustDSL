//! Mori CCO compute-communication fused kernels and SDMA/LSA phase kernels (`gfx950` / MI355X).

pub mod a2a_gemm;
pub mod a2a_gemm_8w;
pub mod a2a_gemm_cu;
pub mod g1250_comm;
pub mod gemm_a2a;
pub mod gemm_a2a_8w;
pub mod gemm_a2a_cu;
pub mod phases;
pub mod rdma_ops;

use amdgpu_dsl::Function;

pub fn by_name(name: &str) -> Option<Function> {
    phases::by_name(name)
        .or_else(|| g1250_comm::by_name(name))
        .or_else(|| rdma_ops::by_name(name))
        .or_else(|| gemm_a2a_cu::by_name(name))
        .or_else(|| gemm_a2a_8w::by_name(name))
        .or_else(|| gemm_a2a::by_name(name))
        .or_else(|| a2a_gemm_cu::by_name(name))
        .or_else(|| a2a_gemm_8w::by_name(name))
        .or_else(|| a2a_gemm::by_name(name))
}
