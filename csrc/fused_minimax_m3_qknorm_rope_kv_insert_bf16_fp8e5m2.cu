#include "fused_minimax_m3_qknorm_rope_kv_insert_kernel.cuh"

namespace vllm::minimax_m3_fused_ops {
VLLM_MINIMAX_M3_INSTANTIATE(, c10::BFloat16, uint8_t,
                            Fp8KVCacheDataType::kFp8E5M2, false);
}
