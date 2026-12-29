#include "scaled_mm_sm100_fp8_dispatch.cuh"
#include "core/utils.hpp"

namespace vllm {

void cutlass_scaled_mm_sm100_fp8_nobias(torch::stable::Tensor& out,
                                        torch::stable::Tensor const& a,
                                        torch::stable::Tensor const& b,
                                        torch::stable::Tensor const& a_scales,
                                        torch::stable::Tensor const& b_scales) {
  if (vllm_is_batch_invariant()) {
    return cutlass_scaled_mm_sm100_fp8_batch_invariant_epilogue<false>(
        out, a, b, a_scales, b_scales);
  }
  return cutlass_scaled_mm_sm100_fp8_epilogue<false>(out, a, b, a_scales,
                                                     b_scales);
}

}  // namespace vllm
