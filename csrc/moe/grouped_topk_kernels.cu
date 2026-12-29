/*
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the vLLM project
 *
 * Public entry point for grouped_topk. Kernel instantiations live in
 * per-variant units (grouped_topk_<dtype>_<scoring>.cu).
 */

#include <cstdint>
#include <optional>
#include <tuple>

#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>

#include "grouped_topk_entry.h"
#include "torch_utils.h"

std::tuple<torch::stable::Tensor, torch::stable::Tensor> grouped_topk(
    torch::stable::Tensor const& scores, int64_t n_group, int64_t topk_group,
    int64_t topk, bool renormalize, double routed_scaling_factor,
    torch::stable::Tensor const& bias, int64_t scoring_func,
    const std::optional<torch::stable::Tensor>& is_padding) {
  const auto data_type = scores.scalar_type();
  const auto bias_type = bias.scalar_type();
  STD_TORCH_CHECK(scores.dim() == 2, "scores must be a 2D Tensor");
  const int64_t num_tokens = scores.size(0);
  const int64_t num_experts = scores.size(1);
  STD_TORCH_CHECK(n_group > 0, "n_group must be positive");
  STD_TORCH_CHECK(topk > 0, "topk must be positive");
  STD_TORCH_CHECK(topk_group > 0, "topk_group must be positive");
  STD_TORCH_CHECK(topk_group <= n_group, "topk_group must be <= n_group");
  STD_TORCH_CHECK(num_experts % n_group == 0,
                  "num_experts should be divisible by n_group");
  STD_TORCH_CHECK(n_group <= 32,
                  "n_group should be smaller than or equal to 32 for now");
  STD_TORCH_CHECK(topk <= 32,
                  "topk should be smaller than or equal to 32 for now");
  STD_TORCH_CHECK(topk <= topk_group * (num_experts / n_group),
                  "topk must be <= topk_group * (num_experts / n_group)");
  STD_TORCH_CHECK(
      scoring_func == vllm::moe::SCORING_NONE ||
          scoring_func == vllm::moe::SCORING_SIGMOID,
      "scoring_func must be SCORING_NONE (0) or SCORING_SIGMOID (1)");

  const bool* is_padding_ptr = nullptr;
  if (is_padding.has_value()) {
    STD_TORCH_CHECK(
        is_padding->scalar_type() == torch::headeronly::ScalarType::Bool,
        "is_padding must be bool");
    STD_TORCH_CHECK(is_padding->dim() == 1 && is_padding->size(0) == num_tokens,
                    "is_padding must have one entry per token");
    STD_TORCH_CHECK(is_padding->is_contiguous(),
                    "is_padding must be contiguous");
    STD_TORCH_CHECK(is_padding->device() == scores.device(),
                    "is_padding must be on the scores device");
    is_padding_ptr = is_padding->const_data_ptr<bool>();
  }

  // Always output float32 for topk_values (eliminates Python-side conversion)
  auto topk_values = torch::stable::new_empty(
      scores, {num_tokens, topk}, torch::headeronly::ScalarType::Float);
  auto topk_indices = torch::stable::new_empty(
      scores, {num_tokens, topk}, torch::headeronly::ScalarType::Int);
  const bool pdl_flag = num_tokens <= vllm::moe::PDLEnableTokens;

  const torch::stable::accelerator::DeviceGuard device_guard(
      scores.get_device_index());
  const cudaStream_t stream =
      get_current_cuda_stream(scores.get_device_index());
  auto const sf = static_cast<vllm::moe::ScoringFunc>(scoring_func);

#define LAUNCH_KERNEL_SF(T, BiasT, IdxT)                                      \
  do {                                                                        \
    switch (sf) {                                                             \
      case vllm::moe::SCORING_NONE:                                           \
        vllm::moe::invokeNoAuxTc<T, BiasT, IdxT, vllm::moe::SCORING_NONE>(    \
            reinterpret_cast<T*>(scores.mutable_data_ptr()),                  \
            reinterpret_cast<float*>(topk_values.mutable_data_ptr()),         \
            reinterpret_cast<IdxT*>(topk_indices.mutable_data_ptr()),         \
            reinterpret_cast<BiasT const*>(bias.data_ptr()), is_padding_ptr,  \
            num_tokens, num_experts, n_group, topk_group, topk, renormalize,  \
            routed_scaling_factor, pdl_flag, stream);                         \
        break;                                                                \
      case vllm::moe::SCORING_SIGMOID:                                        \
        vllm::moe::invokeNoAuxTc<T, BiasT, IdxT, vllm::moe::SCORING_SIGMOID>( \
            reinterpret_cast<T*>(scores.mutable_data_ptr()),                  \
            reinterpret_cast<float*>(topk_values.mutable_data_ptr()),         \
            reinterpret_cast<IdxT*>(topk_indices.mutable_data_ptr()),         \
            reinterpret_cast<BiasT const*>(bias.data_ptr()), is_padding_ptr,  \
            num_tokens, num_experts, n_group, topk_group, topk, renormalize,  \
            routed_scaling_factor, pdl_flag, stream);                         \
        break;                                                                \
      default:                                                                \
        STD_TORCH_CHECK(false, "Unsupported scoring_func");                   \
        break;                                                                \
    }                                                                         \
  } while (0)

#define LAUNCH_KERNEL(T, IdxT)                                         \
  do {                                                                 \
    switch (bias_type) {                                               \
      case torch::headeronly::ScalarType::Half:                        \
        LAUNCH_KERNEL_SF(T, half, IdxT);                               \
        break;                                                         \
      case torch::headeronly::ScalarType::Float:                       \
        LAUNCH_KERNEL_SF(T, float, IdxT);                              \
        break;                                                         \
      case torch::headeronly::ScalarType::BFloat16:                    \
        LAUNCH_KERNEL_SF(T, __nv_bfloat16, IdxT);                      \
        break;                                                         \
      default:                                                         \
        STD_TORCH_CHECK(                                               \
            false,                                                     \
            "Invalid bias dtype, only supports float16, float32, and " \
            "bfloat16");                                               \
        break;                                                         \
    }                                                                  \
  } while (0)

  switch (data_type) {
    case torch::headeronly::ScalarType::Half:
      // Handle Float16
      LAUNCH_KERNEL(half, int32_t);
      break;
    case torch::headeronly::ScalarType::Float:
      // Handle Float32
      LAUNCH_KERNEL(float, int32_t);
      break;
    case torch::headeronly::ScalarType::BFloat16:
      // Handle BFloat16
      LAUNCH_KERNEL(__nv_bfloat16, int32_t);
      break;
    default:
      // Handle other data types
      STD_TORCH_CHECK(
          false, "Invalid dtype, only supports float16, float32, and bfloat16");
      break;
  }
#undef LAUNCH_KERNEL
#undef LAUNCH_KERNEL_SF
  return {topk_values, topk_indices};
}
