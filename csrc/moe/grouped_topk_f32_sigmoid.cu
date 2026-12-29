#include "grouped_topk_kernels.cuh"

namespace vllm::moe {
VLLM_GROUPED_TOPK_INSTANTIATE(, float, float, int32_t, SCORING_SIGMOID);
VLLM_GROUPED_TOPK_INSTANTIATE(, float, half, int32_t, SCORING_SIGMOID);
VLLM_GROUPED_TOPK_INSTANTIATE(, float, __nv_bfloat16, int32_t, SCORING_SIGMOID);
}  // namespace vllm::moe
