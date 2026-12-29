#include "grouped_topk_kernels.cuh"

namespace vllm::moe {
VLLM_GROUPED_TOPK_INSTANTIATE(, __nv_bfloat16, float, int32_t, SCORING_SIGMOID);
VLLM_GROUPED_TOPK_INSTANTIATE(, __nv_bfloat16, half, int32_t, SCORING_SIGMOID);
VLLM_GROUPED_TOPK_INSTANTIATE(, __nv_bfloat16, __nv_bfloat16, int32_t,
                              SCORING_SIGMOID);
}  // namespace vllm::moe
