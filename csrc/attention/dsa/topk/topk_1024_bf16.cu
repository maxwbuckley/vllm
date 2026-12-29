#include "topk_impl.cuh"

namespace vllm::dsa_topk {
VLLM_PERSISTENT_TOPK_INSTANTIATE(, 1024, __nv_bfloat16);
}
