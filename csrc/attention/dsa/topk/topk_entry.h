/*
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the vLLM project
 *
 * Declaration of the persistent TopK launcher, split one unit per
 * (TopK, InT) variant so Ninja compiles them in parallel.
 */

#pragma once

#include <cstdint>
#include <cuda_bf16.h>

#include "torch_utils.h"

namespace vllm {
namespace dsa_topk {

#define VLLM_PERSISTENT_TOPK_SIG                                             \
  const torch::stable::Tensor &logits, const torch::stable::Tensor &lengths, \
      torch::stable::Tensor &output, torch::stable::Tensor &workspace,       \
      int64_t max_seq_len

template <int TopK, typename InT>
void launch_persistent_topk(VLLM_PERSISTENT_TOPK_SIG);

#define VLLM_PERSISTENT_TOPK_INSTANTIATE(EXT, TOPK, IN_T) \
  EXT template void launch_persistent_topk<TOPK, IN_T>(VLLM_PERSISTENT_TOPK_SIG)

VLLM_PERSISTENT_TOPK_INSTANTIATE(extern, 512, float);
VLLM_PERSISTENT_TOPK_INSTANTIATE(extern, 512, __nv_bfloat16);
VLLM_PERSISTENT_TOPK_INSTANTIATE(extern, 1024, float);
VLLM_PERSISTENT_TOPK_INSTANTIATE(extern, 1024, __nv_bfloat16);
VLLM_PERSISTENT_TOPK_INSTANTIATE(extern, 2048, float);
VLLM_PERSISTENT_TOPK_INSTANTIATE(extern, 2048, __nv_bfloat16);

}  // namespace dsa_topk
}  // namespace vllm
