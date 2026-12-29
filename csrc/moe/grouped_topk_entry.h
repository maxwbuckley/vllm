/*
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the vLLM project
 *
 * Declaration of grouped_topk's invokeNoAuxTc launcher, split across
 * (T, ScoringFunc) units so Ninja compiles them in parallel.
 */

#pragma once

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "moeTopKFuncs.cuh"

namespace vllm {
namespace moe {

inline constexpr int PDLEnableTokens = 16;

// Scoring function enums
enum ScoringFunc {
  SCORING_NONE = 0,    // no activation function
  SCORING_SIGMOID = 1  // apply sigmoid
};

template <typename T, typename BiasT, typename IdxT, ScoringFunc SF>
void invokeNoAuxTc(T* scores, float* topk_values, IdxT* topk_indices,
                   BiasT const* bias, bool const* is_padding,
                   int64_t const num_tokens, int64_t const num_experts,
                   int64_t const n_group, int64_t const topk_group,
                   int64_t const topk, bool const renormalize,
                   double const routed_scaling_factor, bool const enable_pdl,
                   cudaStream_t const stream);

#define VLLM_GROUPED_TOPK_INSTANTIATE(EXT, T, BiasT, IdxT, SF)               \
  EXT template void invokeNoAuxTc<T, BiasT, IdxT, SF>(                       \
      T * scores, float* topk_values, IdxT* topk_indices, BiasT const* bias, \
      bool const* is_padding, int64_t const num_tokens,                      \
      int64_t const num_experts, int64_t const n_group,                      \
      int64_t const topk_group, int64_t const topk, bool const renormalize,  \
      double const routed_scaling_factor, bool const enable_pdl,             \
      cudaStream_t const stream)

VLLM_GROUPED_TOPK_INSTANTIATE(extern, float, float, int32_t, SCORING_SIGMOID);
VLLM_GROUPED_TOPK_INSTANTIATE(extern, float, half, int32_t, SCORING_SIGMOID);
VLLM_GROUPED_TOPK_INSTANTIATE(extern, float, __nv_bfloat16, int32_t,
                              SCORING_SIGMOID);
VLLM_GROUPED_TOPK_INSTANTIATE(extern, half, float, int32_t, SCORING_SIGMOID);
VLLM_GROUPED_TOPK_INSTANTIATE(extern, half, half, int32_t, SCORING_SIGMOID);
VLLM_GROUPED_TOPK_INSTANTIATE(extern, half, __nv_bfloat16, int32_t,
                              SCORING_SIGMOID);
VLLM_GROUPED_TOPK_INSTANTIATE(extern, __nv_bfloat16, float, int32_t,
                              SCORING_SIGMOID);
VLLM_GROUPED_TOPK_INSTANTIATE(extern, __nv_bfloat16, half, int32_t,
                              SCORING_SIGMOID);
VLLM_GROUPED_TOPK_INSTANTIATE(extern, __nv_bfloat16, __nv_bfloat16, int32_t,
                              SCORING_SIGMOID);
VLLM_GROUPED_TOPK_INSTANTIATE(extern, float, float, int32_t, SCORING_NONE);
VLLM_GROUPED_TOPK_INSTANTIATE(extern, float, half, int32_t, SCORING_NONE);
VLLM_GROUPED_TOPK_INSTANTIATE(extern, float, __nv_bfloat16, int32_t,
                              SCORING_NONE);
VLLM_GROUPED_TOPK_INSTANTIATE(extern, half, float, int32_t, SCORING_NONE);
VLLM_GROUPED_TOPK_INSTANTIATE(extern, half, half, int32_t, SCORING_NONE);
VLLM_GROUPED_TOPK_INSTANTIATE(extern, half, __nv_bfloat16, int32_t,
                              SCORING_NONE);
VLLM_GROUPED_TOPK_INSTANTIATE(extern, __nv_bfloat16, float, int32_t,
                              SCORING_NONE);
VLLM_GROUPED_TOPK_INSTANTIATE(extern, __nv_bfloat16, half, int32_t,
                              SCORING_NONE);
VLLM_GROUPED_TOPK_INSTANTIATE(extern, __nv_bfloat16, __nv_bfloat16, int32_t,
                              SCORING_NONE);

}  // namespace moe
}  // namespace vllm
