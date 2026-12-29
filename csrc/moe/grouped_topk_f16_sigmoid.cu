#include "grouped_topk_kernels.cuh"

namespace vllm::moe {
VLLM_GROUPED_TOPK_INSTANTIATE(, half, float, int32_t, SCORING_SIGMOID);
VLLM_GROUPED_TOPK_INSTANTIATE(, half, half, int32_t, SCORING_SIGMOID);
VLLM_GROUPED_TOPK_INSTANTIATE(, half, __nv_bfloat16, int32_t, SCORING_SIGMOID);
}  // namespace vllm::moe
