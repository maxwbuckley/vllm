#include "fused_minimax_m3_qknorm_rope_kv_insert_kernel.cuh"

namespace vllm::minimax_m3_fused_ops {
VLLM_MINIMAX_M3_INSTANTIATE(, c10::BFloat16, __nv_bfloat16,
                            Fp8KVCacheDataType::kAuto, false);
}
