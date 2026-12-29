// Public entry point for persistent_topk. Instantiations live in per-variant
// units (topk_<k>_<dtype>.cu); this file only validates and dispatches.

#include "ops.h"
#include "topk_entry.h"

namespace {

template <int TopK>
void launch_persistent_topk_dtype(const torch::stable::Tensor& logits,
                                  const torch::stable::Tensor& lengths,
                                  torch::stable::Tensor& output,
                                  torch::stable::Tensor& workspace,
                                  int64_t max_seq_len) {
  if (logits.scalar_type() == torch::headeronly::ScalarType::BFloat16) {
    vllm::dsa_topk::launch_persistent_topk<TopK, __nv_bfloat16>(
        logits, lengths, output, workspace, max_seq_len);
  } else {
    vllm::dsa_topk::launch_persistent_topk<TopK, float>(logits, lengths, output,
                                                        workspace, max_seq_len);
  }
}

}  // namespace

void persistent_topk(const torch::stable::Tensor& logits,
                     const torch::stable::Tensor& lengths,
                     torch::stable::Tensor& output,
                     torch::stable::Tensor& workspace, int64_t k,
                     int64_t max_seq_len) {
  STD_TORCH_CHECK(logits.is_cuda(), "logits must be CUDA tensor");
  STD_TORCH_CHECK(lengths.is_cuda(), "lengths must be CUDA tensor");
  STD_TORCH_CHECK(output.is_cuda(), "output must be CUDA tensor");
  STD_TORCH_CHECK(
      logits.scalar_type() == torch::headeronly::ScalarType::Float ||
          logits.scalar_type() == torch::headeronly::ScalarType::BFloat16,
      "logits must be float32 or bfloat16");
  STD_TORCH_CHECK(
      logits.scalar_type() != torch::headeronly::ScalarType::BFloat16 ||
          logits.stride(1) == 1,
      "bfloat16 logits columns must be contiguous");
  STD_TORCH_CHECK(lengths.scalar_type() == torch::headeronly::ScalarType::Int,
                  "lengths must be int32");
  STD_TORCH_CHECK(output.scalar_type() == torch::headeronly::ScalarType::Int,
                  "output must be int32");
  STD_TORCH_CHECK(logits.dim() == 2, "logits must be 2D");
  STD_TORCH_CHECK(lengths.dim() == 1 || lengths.dim() == 2,
                  "lengths must be 1D or 2D");
  STD_TORCH_CHECK(lengths.is_contiguous(), "lengths must be contiguous");
  STD_TORCH_CHECK(output.dim() == 2, "output must be 2D");

  const int64_t num_rows = logits.size(0);

  STD_TORCH_CHECK(lengths.numel() == num_rows, "lengths size mismatch");
  STD_TORCH_CHECK(output.size(0) == num_rows && output.size(1) == k,
                  "output size mismatch");
  STD_TORCH_CHECK(
      k == 512 || k == 1024 || k == 2048,
      "persistent_topk supports k=512, k=1024, or k=2048, got k=", k);

  const torch::stable::accelerator::DeviceGuard device_guard(
      logits.get_device_index());

  if (k == 512) {
    launch_persistent_topk_dtype<512>(logits, lengths, output, workspace,
                                      max_seq_len);
  } else if (k == 1024) {
    launch_persistent_topk_dtype<1024>(logits, lengths, output, workspace,
                                       max_seq_len);
  } else {
    launch_persistent_topk_dtype<2048>(logits, lengths, output, workspace,
                                       max_seq_len);
  }
}
