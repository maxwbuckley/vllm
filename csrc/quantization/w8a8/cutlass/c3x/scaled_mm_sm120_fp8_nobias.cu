#include "scaled_mm_sm120_fp8_dispatch.cuh"
#include "core/utils.hpp"
#include "cutlass_extensions/epilogue/scaled_mm_epilogues_c3x.hpp"

namespace vllm {

void cutlass_scaled_mm_sm120_fp8_nobias(torch::stable::Tensor& out,
                                        torch::stable::Tensor const& a,
                                        torch::stable::Tensor const& b,
                                        torch::stable::Tensor const& a_scales,
                                        torch::stable::Tensor const& b_scales) {
  if (vllm_is_batch_invariant()) {
    return cutlass_scaled_mm_sm120_fp8_batch_invariant_epilogue<
        c3x::ScaledEpilogue>(out, a, b, a_scales, b_scales);
  }
  return cutlass_scaled_mm_sm120_fp8_epilogue<c3x::ScaledEpilogue>(
      out, a, b, a_scales, b_scales);
}

}  // namespace vllm
