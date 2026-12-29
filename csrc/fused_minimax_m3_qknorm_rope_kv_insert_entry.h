/*
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the vLLM project
 *
 * Declaration of the fused MiniMax-M3 qknorm/rope/kv-insert launcher, split
 * one unit per (scalar_t, kv_cache_dtype) variant so Ninja compiles them in
 * parallel. The API unit only needs this header; the kernel bodies stay in
 * fused_minimax_m3_qknorm_rope_kv_insert_kernel.cuh.
 */

#pragma once

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "core/vec_dtypes/dtype_fp8.cuh"
#include "torch_utils.h"

namespace vllm {
namespace minimax_m3_fused_ops {

constexpr int kHeadDim = 128;

#define VLLM_MINIMAX_M3_LAUNCH_SIG(SCALAR_T, CACHE_T)                          \
  SCALAR_T *qkv, SCALAR_T *q_out, uint8_t *q_fp8_out, void *index_q_out,       \
      SCALAR_T const *q_norm_w, SCALAR_T const *k_norm_w,                      \
      SCALAR_T const *iq_norm_w, SCALAR_T const *ik_norm_w,                    \
      SCALAR_T const *cos_sin_cache, int64_t const *positions,                 \
      int64_t const *slot_mapping, int64_t const *index_slot_mapping,          \
      CACHE_T *kv_cache, void *index_cache, float const eps,                   \
      float const q_fp8_inv_scale, int const rotary_dim, int const num_tokens, \
      int const nq, int const nkv, int const niq, int const block_size,        \
      int64_t const kv_s_block, int64_t const kv_s_head,                       \
      int64_t const kv_s_token, int64_t const kv_s_dim,                        \
      int64_t const idx_s_block, bool const has_index, bool const insert_kv,   \
      bool const process_index, bool const fp8_idx, bool const nvfp4_idx,      \
      float const *kv_k_scale, float const *kv_v_scale, bool const write_qkv,  \
      bool const slots_fit_int32, cudaStream_t stream

template <typename scalar_t, typename cache_t, Fp8KVCacheDataType kv_dt,
          bool kNvfp4 = false>
void launchFusedMiniMaxM3(VLLM_MINIMAX_M3_LAUNCH_SIG(scalar_t, cache_t));

#define VLLM_MINIMAX_M3_INSTANTIATE(EXT, SCALAR_T, CACHE_T, KV_DT, NVFP4)  \
  EXT template void launchFusedMiniMaxM3<SCALAR_T, CACHE_T, KV_DT, NVFP4>( \
      VLLM_MINIMAX_M3_LAUNCH_SIG(SCALAR_T, CACHE_T))

VLLM_MINIMAX_M3_INSTANTIATE(extern, c10::Half, uint16_t,
                            Fp8KVCacheDataType::kAuto, false);
VLLM_MINIMAX_M3_INSTANTIATE(extern, c10::Half, uint8_t,
                            Fp8KVCacheDataType::kFp8E4M3, false);
VLLM_MINIMAX_M3_INSTANTIATE(extern, c10::BFloat16, __nv_bfloat16,
                            Fp8KVCacheDataType::kAuto, false);
VLLM_MINIMAX_M3_INSTANTIATE(extern, c10::BFloat16, uint8_t,
                            Fp8KVCacheDataType::kFp8E4M3, false);
#ifndef USE_ROCM
VLLM_MINIMAX_M3_INSTANTIATE(extern, c10::Half, uint8_t,
                            Fp8KVCacheDataType::kFp8E5M2, false);
VLLM_MINIMAX_M3_INSTANTIATE(extern, c10::Half, uint8_t,
                            Fp8KVCacheDataType::kAuto, true);
VLLM_MINIMAX_M3_INSTANTIATE(extern, c10::BFloat16, uint8_t,
                            Fp8KVCacheDataType::kFp8E5M2, false);
VLLM_MINIMAX_M3_INSTANTIATE(extern, c10::BFloat16, uint8_t,
                            Fp8KVCacheDataType::kAuto, true);
#endif

}  // namespace minimax_m3_fused_ops
}  // namespace vllm
