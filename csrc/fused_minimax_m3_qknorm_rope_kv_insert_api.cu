/*
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the vLLM project
 *
 * Public entry point of the fused MiniMax-M3 qknorm/rope/kv-insert op.
 * Kernel instantiations live in per-variant units; this file only validates
 * arguments and dispatches.
 */

#include <climits>
#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <type_traits>

#include "dispatch_utils.h"
#include "fused_minimax_m3_qknorm_rope_kv_insert_entry.h"
#ifdef USE_ROCM
  #include "quantization/w8a8/fp8/amd/quant_utils.cuh"
  #include "quantization/w8a8/fp8/common.cuh"
#else
  #include "quantization/w8a8/fp8/nvidia/quant_utils.cuh"
#endif

// clang-format off
#define CALL_FUSED_MINIMAX_M3_IMPL(CACHE_T, KV_DTYPE, NVFP4)              \
  vllm::minimax_m3_fused_ops::launchFusedMiniMaxM3<st, CACHE_T, KV_DTYPE,      \
                                                   NVFP4>(                \
      reinterpret_cast<st*>(qkv.data_ptr()),                                   \
      q_out.has_value() ? reinterpret_cast<st*>(q_out->data_ptr()) : nullptr,  \
      q_fp8_out.has_value()                                                     \
          ? reinterpret_cast<uint8_t*>(q_fp8_out->data_ptr())                  \
          : nullptr,                                                           \
      index_q_out.has_value()                                                  \
          ? reinterpret_cast<void*>(index_q_out->data_ptr())                   \
          : nullptr,                                                           \
      reinterpret_cast<st const*>(q_norm_weight.data_ptr()),                   \
      reinterpret_cast<st const*>(k_norm_weight.data_ptr()),                   \
      process_index                                                            \
          ? reinterpret_cast<st const*>(index_q_norm_weight->data_ptr())       \
          : nullptr,                                                           \
      process_index                                                            \
          ? reinterpret_cast<st const*>(index_k_norm_weight->data_ptr())       \
          : nullptr,                                                           \
      reinterpret_cast<st const*>(cos_sin_cache.data_ptr()),                   \
      reinterpret_cast<int64_t const*>(positions.data_ptr()),                  \
      insert_kv ? reinterpret_cast<int64_t const*>(slot_mapping->data_ptr())   \
                : nullptr,                                                     \
      (insert_kv && process_index)                                             \
          ? reinterpret_cast<int64_t const*>(                                  \
                effective_index_slot_mapping->data_ptr())                      \
          : nullptr,                                                           \
      insert_kv ? reinterpret_cast<CACHE_T*>(kv_cache->data_ptr()) : nullptr,  \
      (insert_kv && process_index)                                             \
          ? reinterpret_cast<void*>(index_cache->data_ptr())                   \
          : nullptr,                                                           \
      static_cast<float>(eps), 1.0f / static_cast<float>(q_fp8_scale),          \
      static_cast<int>(rotary_dim), num_tokens, nq, nkv, niq,                  \
      static_cast<int>(block_size), kv_s_block, kv_s_head, kv_s_token,         \
      kv_s_dim, idx_s_block, has_index, insert_kv, process_index, fp8_idx,     \
      nvfp4_idx, kv_k_scale_ptr, kv_v_scale_ptr, write_qkv, slots_fit_int32,  \
      stream)
#define CALL_FUSED_MINIMAX_M3(_RAW_T, CACHE_T, KV_DTYPE)                       \
  CALL_FUSED_MINIMAX_M3_IMPL(CACHE_T, KV_DTYPE, false)
// clang-format on

// ────────────────────────────────────────────────────────────────────────────
// Torch op wrapper
// ────────────────────────────────────────────────────────────────────────────
void fused_minimax_m3_qknorm_rope_kv_insert(
    torch::stable::Tensor& qkv,  // [N, qkv_row] (packs index if sparse)
    torch::stable::Tensor const& q_norm_weight,  // [128]
    torch::stable::Tensor const& k_norm_weight,  // [128]
    torch::stable::Tensor const& cos_sin_cache,  // [max_pos, rotary_dim]
    torch::stable::Tensor const& positions,      // [N] i64
    int64_t num_heads, int64_t num_kv_heads, int64_t rotary_dim, double eps,
    std::optional<torch::stable::Tensor> index_q_norm_weight,  // [128]
    std::optional<torch::stable::Tensor> index_k_norm_weight,  // [128]
    int64_t num_index_heads,                                  // niq; 0 => dense
    std::optional<torch::stable::Tensor> slot_mapping,        // [N] i64
    std::optional<torch::stable::Tensor> index_slot_mapping,  // [N] i64
    std::optional<torch::stable::Tensor> kv_cache,     // [nb,nkv,bs,2*128]
    std::optional<torch::stable::Tensor> index_cache,  // [nb,bs,128]
    int64_t block_size,
    std::optional<torch::stable::Tensor> q_out,  // [N, nq*128] contiguous
    std::optional<torch::stable::Tensor>
        index_q_out,  // [N, niq*128] contiguous
    const std::string& kv_cache_dtype, bool skip_index_branch,
    std::optional<torch::stable::Tensor>
        q_fp8_out,  // [N, nq*128] contiguous E4M3
    double q_fp8_scale,
    std::optional<torch::stable::Tensor> kv_k_scale,  // [] f32, NVFP4 only
    std::optional<torch::stable::Tensor> kv_v_scale, bool write_qkv) {
  STD_TORCH_CHECK(qkv.is_cuda() && qkv.is_contiguous(),
                  "qkv must be contiguous CUDA");
  STD_TORCH_CHECK(
      qkv.scalar_type() == torch::headeronly::ScalarType::Half ||
          qkv.scalar_type() == torch::headeronly::ScalarType::BFloat16,
      "qkv must be float16 or bfloat16");
  STD_TORCH_CHECK(
      positions.is_cuda() &&
          positions.scalar_type() == torch::headeronly::ScalarType::Long,
      "positions must be int64 CUDA");
  STD_TORCH_CHECK(cos_sin_cache.is_cuda() && cos_sin_cache.is_contiguous(),
                  "cos_sin_cache must be contiguous CUDA");
  STD_TORCH_CHECK(cos_sin_cache.scalar_type() == qkv.scalar_type(),
                  "cos_sin_cache dtype must match qkv");
  STD_TORCH_CHECK(
      cos_sin_cache.dim() == 2 && cos_sin_cache.size(1) == rotary_dim,
      "cos_sin_cache shape [max_pos, rotary_dim]");

  STD_TORCH_CHECK(q_norm_weight.scalar_type() == qkv.scalar_type() &&
                      k_norm_weight.scalar_type() == qkv.scalar_type(),
                  "q/k norm weight dtype must match qkv");
  STD_TORCH_CHECK(
      q_norm_weight.numel() == vllm::minimax_m3_fused_ops::kHeadDim &&
          k_norm_weight.numel() == vllm::minimax_m3_fused_ops::kHeadDim,
      "q/k norm weight must have 128 elements");
  STD_TORCH_CHECK(rotary_dim > 0 && rotary_dim % 8 == 0 &&
                      rotary_dim <= vllm::minimax_m3_fused_ops::kHeadDim,
                  "rotary_dim must be a positive multiple of 8 and <= 128");

  int const num_tokens = static_cast<int>(qkv.size(0));
  int const nq = static_cast<int>(num_heads);
  int const nkv = static_cast<int>(num_kv_heads);
  int const niq = static_cast<int>(num_index_heads);

  // The sparse layer packs the index branch ([index_q (niq heads) | index_k
  // (1 head)]) right after [q|k|v] in the same row; the dense layer does not.
  bool const has_index = niq > 0;
  bool const insert_kv = kv_cache.has_value();
  bool const process_index = has_index && !skip_index_branch;
  bool const nvfp4_kv = kv_cache_dtype == "nvfp4";
  vllm::Fp8KVCacheDataType const kv_dt =
      nvfp4_kv ? vllm::Fp8KVCacheDataType::kAuto
               : vllm::get_fp8_kv_cache_data_type(kv_cache_dtype);
  int const kHeadDim = vllm::minimax_m3_fused_ops::kHeadDim;
  // fp8 outputs must use the e4m3 flavour this device converts natively.
#ifdef USE_ROCM
  static auto const kFp8 = is_fp8_ocp()
                               ? torch::headeronly::ScalarType::Float8_e4m3fn
                               : torch::headeronly::ScalarType::Float8_e4m3fnuz;
#else
  static constexpr auto kFp8 = torch::headeronly::ScalarType::Float8_e4m3fn;
#endif
  int const expected_row =
      (nq + 2 * nkv + (has_index ? niq + 1 : 0)) * kHeadDim;
  STD_TORCH_CHECK(qkv.size(1) == expected_row,
                  "qkv last dim must be (num_heads + 2*num_kv_heads"
                  " + num_index_heads + 1) * 128 for sparse, "
                  "(num_heads + 2*num_kv_heads) * 128 for dense");

  STD_TORCH_CHECK(!nvfp4_kv || has_index,
                  "nvfp4 kv_cache requires the index branch (sparse layer)");
  STD_TORCH_CHECK(has_index || !skip_index_branch,
                  "skip_index_branch requires sparse qkv rows");
  if (process_index) {
    STD_TORCH_CHECK(
        index_q_norm_weight.has_value() && index_k_norm_weight.has_value(),
        "index branch requires both index norm weights");
    STD_TORCH_CHECK(index_q_norm_weight->scalar_type() == qkv.scalar_type() &&
                        index_k_norm_weight->scalar_type() == qkv.scalar_type(),
                    "index norm weights dtype must match qkv");
    STD_TORCH_CHECK(index_q_norm_weight->numel() == kHeadDim &&
                        index_k_norm_weight->numel() == kHeadDim,
                    "index norm weights must have 128 elements");
  }
  // kv_cache strides (logical shape [nb, nkv, bs, 2*head_dim]). Read straight
  // off the tensor so the kernel honours whatever physical layout the attention
  // backend allocated (NHD: stride order (0,2,1,3); HND: (0,1,2,3)). No new
  // op argument is needed -- the strides ride along with the tensor itself.
  int64_t kv_s_block = 0, kv_s_head = 0, kv_s_token = 0, kv_s_dim = 0;
  torch::stable::Tensor const* effective_index_slot_mapping = nullptr;
  if (insert_kv) {
    STD_TORCH_CHECK(
        slot_mapping.has_value() && slot_mapping->is_cuda() &&
            slot_mapping->scalar_type() == torch::headeronly::ScalarType::Long,
        "insert mode requires int64 CUDA slot_mapping");
    if (process_index) {
      STD_TORCH_CHECK(
          !index_slot_mapping.has_value() ||
              (index_slot_mapping->is_cuda() &&
               index_slot_mapping->scalar_type() ==
                   torch::headeronly::ScalarType::Long &&
               index_slot_mapping->numel() == slot_mapping->numel()),
          "index_slot_mapping must be int64 CUDA with slot_mapping length");
    }
    // Main attention KV cache: auto matches qkv, fp8 and nvfp4 use uint8
    // storage.
    if (nvfp4_kv) {
      STD_TORCH_CHECK(
          kv_cache->scalar_type() == torch::headeronly::ScalarType::Byte,
          "nvfp4 kv_cache must use uint8 storage");
    } else if (kv_dt == vllm::Fp8KVCacheDataType::kAuto) {
      STD_TORCH_CHECK(kv_cache->scalar_type() == qkv.scalar_type(),
                      "auto kv_cache dtype must match qkv");
    } else {
      STD_TORCH_CHECK(
          kv_cache->scalar_type() == torch::headeronly::ScalarType::Byte,
          "fp8 kv_cache must use uint8 storage");
    }
    // Indexer index-K cache: independent dtype -- qkv dtype, fp8 e4m3, or
    // uint8 packed NVFP4 pages.
    if (process_index) {
      STD_TORCH_CHECK(
          index_cache.has_value() &&
              (index_cache->scalar_type() == qkv.scalar_type() ||
               index_cache->scalar_type() == kFp8 ||
               index_cache->scalar_type() ==
                   torch::headeronly::ScalarType::Byte),
          "insert mode requires index_cache matching qkv dtype, this "
          "device's fp8 e4m3 dtype, or uint8 (nvfp4)");
    }
    STD_TORCH_CHECK(kv_cache->dim() == 4 && kv_cache->stride(3) == 1,
                    "kv_cache must be [nb,nkv,bs,2*head_dim] with contiguous "
                    "content dim (stride(3)==1)");
    if (nvfp4_kv) {
      // Packed HND pages [nb, 2*nkv, bs, 72]: slot 2*head + side is one
      // contiguous [bs, 72] block, which the store addresses directly.
      int64_t const full_dim = kHeadDim / 2 + kHeadDim / 16;
      STD_TORCH_CHECK(
          kv_cache->size(1) == 2 * nkv && kv_cache->size(2) == block_size &&
              kv_cache->size(3) == full_dim &&
              kv_cache->stride(2) == full_dim &&
              kv_cache->stride(1) == block_size * full_dim &&
              block_size % 4 == 0,
          "nvfp4 kv_cache must be HND [nb, 2*num_kv_heads, block_size, 72] "
          "with contiguous pages and block_size % 4 == 0");
      for (auto const* scale : {&kv_k_scale, &kv_v_scale}) {
        STD_TORCH_CHECK(
            scale->has_value() && (*scale)->is_cuda() &&
                (*scale)->scalar_type() ==
                    torch::headeronly::ScalarType::Float &&
                (*scale)->numel() >= 1,
            "nvfp4 kv_cache requires float32 CUDA kv_k_scale and kv_v_scale");
      }
    }
    kv_s_block = kv_cache->stride(0);
    kv_s_head = kv_cache->stride(1);
    kv_s_token = kv_cache->stride(2);
    kv_s_dim = kv_cache->stride(3);
    if (process_index) {
      effective_index_slot_mapping = index_slot_mapping.has_value()
                                         ? &index_slot_mapping.value()
                                         : &slot_mapping.value();
    }
  }
  // Optional contiguous gather targets: when given, the normed/roped q (and
  // index_q) are written here instead of in place, so callers avoid a separate
  // .contiguous() copy.  index_q_out only makes sense on the sparse path.
  if (q_out.has_value()) {
    STD_TORCH_CHECK(
        q_out->is_cuda() && q_out->is_contiguous() &&
            q_out->scalar_type() == qkv.scalar_type(),
        "q_out must be a contiguous CUDA tensor matching qkv dtype");
    STD_TORCH_CHECK(
        q_out->numel() == static_cast<int64_t>(num_tokens) * nq * kHeadDim,
        "q_out must have num_tokens * num_heads * 128 elements");
  }
  if (q_fp8_out.has_value()) {
    STD_TORCH_CHECK(q_fp8_out->is_cuda() && q_fp8_out->is_contiguous() &&
                        q_fp8_out->scalar_type() == kFp8,
                    "q_fp8_out must be a contiguous CUDA tensor of this "
                    "device's fp8 e4m3 dtype");
    STD_TORCH_CHECK(
        q_fp8_out->numel() == static_cast<int64_t>(num_tokens) * nq * kHeadDim,
        "q_fp8_out must have num_tokens * num_heads * 128 elements");
    STD_TORCH_CHECK(std::isfinite(q_fp8_scale) && q_fp8_scale > 0.0,
                    "q_fp8_scale must be finite and positive");
  }
  STD_TORCH_CHECK(write_qkv || (!q_out.has_value() && q_fp8_out.has_value()),
                  "write_qkv=False writes q only to q_fp8_out: pass q_fp8_out "
                  "and no q_out");
  if (index_q_out.has_value()) {
    STD_TORCH_CHECK(process_index,
                    "index_q_out requires index branch processing");
    STD_TORCH_CHECK(
        index_q_out->is_cuda() && index_q_out->is_contiguous() &&
            (index_q_out->scalar_type() == qkv.scalar_type() ||
             index_q_out->scalar_type() == kFp8),
        "index_q_out must be contiguous CUDA, qkv dtype or this device's fp8 "
        "e4m3 dtype");
    STD_TORCH_CHECK(index_q_out->numel() ==
                        static_cast<int64_t>(num_tokens) * niq * kHeadDim,
                    "index_q_out must have num_tokens * num_index_heads * 128 "
                    "elements");
  }

  // fp8 index path: the index-K cache and index-Q outputs are e4m3 bytes while
  // q/k/v + q_out stay qkv dtype. Both index outputs must agree. The NVFP4
  // index path keeps e4m3 index-Q and stores index-K as packed NVFP4 pages.
  bool const nvfp4_idx =
      process_index && insert_kv &&
      index_cache->scalar_type() == torch::headeronly::ScalarType::Byte;
  bool const fp8_idx =
      process_index &&
      (nvfp4_idx ||
       (index_cache.has_value() && index_cache->scalar_type() == kFp8) ||
       (index_q_out.has_value() && index_q_out->scalar_type() == kFp8));
  int64_t idx_s_block = 0;
  if (nvfp4_idx) {
#ifdef USE_ROCM
    STD_TORCH_CHECK(false, "nvfp4 index_cache is not supported on ROCm");
#endif
    int64_t const page_width = kHeadDim / 2 + kHeadDim / 16;
    STD_TORCH_CHECK(
        index_cache->dim() == 3 && index_cache->size(1) == block_size &&
            index_cache->size(2) == page_width && index_cache->stride(2) == 1 &&
            index_cache->stride(1) == page_width &&
            index_cache->stride(0) >= block_size * page_width,
        "nvfp4 index_cache must be [nb, block_size, 72] uint8 with "
        "contiguous pages");
    idx_s_block = index_cache->stride(0);
  }
  if (fp8_idx) {
    STD_TORCH_CHECK(!index_cache.has_value() || nvfp4_idx ||
                        index_cache->scalar_type() == kFp8,
                    "fp8 index path: index_cache must be fp8 e4m3");
    STD_TORCH_CHECK(
        !index_q_out.has_value() || index_q_out->scalar_type() == kFp8,
        "fp8 index path: index_q_out must be fp8 e4m3");
  }

  STD_TORCH_CHECK(!nvfp4_kv || insert_kv,
                  "nvfp4 kv_cache_dtype requires kv_cache (insert mode)");
  float const* kv_k_scale_ptr =
      nvfp4_kv ? kv_k_scale->const_data_ptr<float>() : nullptr;
  float const* kv_v_scale_ptr =
      nvfp4_kv ? kv_v_scale->const_data_ptr<float>() : nullptr;

  // The row-group kernel indexes cache slots in 32 bits.
  bool const slots_fit_int32 =
      !insert_kv ||
      (kv_cache->size(0) * block_size <= INT32_MAX &&
       (!process_index || index_cache->size(0) * block_size <= INT32_MAX));

  const torch::stable::accelerator::DeviceGuard device_guard(
      qkv.get_device_index());
  auto stream = get_current_cuda_stream(qkv.get_device_index());

  if (nvfp4_kv) {
#ifndef USE_ROCM
    VLLM_STABLE_DISPATCH_HALF_TYPES(
        qkv.scalar_type(), "fused_minimax_m3_qknorm_rope_kv_insert_nvfp4", [&] {
          using st = scalar_t;
          CALL_FUSED_MINIMAX_M3_IMPL(uint8_t, vllm::Fp8KVCacheDataType::kAuto,
                                     true);
        });
#else
    STD_TORCH_CHECK(false, "nvfp4 kv_cache is not supported on ROCm");
#endif
    return;
  }

  VLLM_STABLE_DISPATCH_HALF_TYPES(
      qkv.scalar_type(), "fused_minimax_m3_qknorm_rope_kv_insert", [&] {
        using st = scalar_t;
        using auto_cache_t =
            std::conditional_t<std::is_same_v<st, c10::BFloat16>, __nv_bfloat16,
                               uint16_t>;
        if (kv_dt == vllm::Fp8KVCacheDataType::kAuto) {
          CALL_FUSED_MINIMAX_M3(st, auto_cache_t,
                                vllm::Fp8KVCacheDataType::kAuto);
        } else if (kv_dt == vllm::Fp8KVCacheDataType::kFp8E4M3) {
          CALL_FUSED_MINIMAX_M3(st, uint8_t,
                                vllm::Fp8KVCacheDataType::kFp8E4M3);
#ifndef USE_ROCM
        } else if (kv_dt == vllm::Fp8KVCacheDataType::kFp8E5M2) {
          CALL_FUSED_MINIMAX_M3(st, uint8_t,
                                vllm::Fp8KVCacheDataType::kFp8E5M2);
#endif
        } else {
          STD_TORCH_CHECK(
              false, "Unsupported data type of kv cache: ", kv_cache_dtype);
        }
      });
}

#undef CALL_FUSED_MINIMAX_M3
#undef CALL_FUSED_MINIMAX_M3_IMPL
