# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Entropy-gated deferred verification for FLy speculative decoding.

FLy defers a high-entropy rejection when the next `W` draft tokens would be
accepted natively. The rejection kernel applies these decisions.
"""

import math

import torch

import vllm.envs as envs
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON, tl, triton

if HAS_TRITON:

    @triton.jit
    def _fly_topk_stage1_kernel(
        logits_ptr,
        out_ptr,
        stride_row,
        V,
        TOP_K: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        blk = tl.program_id(1)
        local_idx = tl.arange(0, BLOCK_V)
        offs = blk * BLOCK_V + local_idx
        mask = offs < V
        x = tl.load(
            logits_ptr + row * stride_row + offs,
            mask=mask,
            other=float("-inf"),
        ).to(tl.float32)
        has_nan = tl.sum((x != x).to(tl.int32), axis=0) > 0
        base = (row * tl.num_programs(1) + blk) * TOP_K
        for k in tl.static_range(TOP_K):
            m = tl.max(x, axis=0)
            idx = tl.argmax(x, axis=0)
            tl.store(out_ptr + base + k, tl.where(has_nan, float("nan"), m))
            x = tl.where(local_idx == idx, float("-inf"), x)

    @triton.jit
    def _fly_topk_stage2_kernel(
        cand_ptr,
        ent_ptr,
        N_CAND,
        TOP_K: tl.constexpr,
        BLOCK_C: tl.constexpr,
        INV_LOG_K: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_C)
        mask = offs < N_CAND
        x = tl.load(
            cand_ptr + row * N_CAND + offs,
            mask=mask,
            other=float("-inf"),
        )
        has_nan = tl.sum((x != x).to(tl.int32), axis=0) > 0
        m0 = tl.max(x, axis=0)
        idx0 = tl.argmax(x, axis=0)
        x = tl.where(offs == idx0, float("-inf"), x)
        # Online softmax over the TOP_K largest values shifted by m0.
        # Compute sum(exp(m_k - m0)) and sum((m_k - m0) * exp(m_k - m0)):
        # H = log(Z) - (1/Z) * sum(d_k * exp(d_k)), numerically stable and
        # identical to -sum(p_k * log(p_k))!
        all_neginf = m0 == float("-inf")
        sum_e = tl.where(all_neginf, 0.0, 1.0)
        sum_de = 0.0
        for _ in tl.static_range(TOP_K - 1):
            mk = tl.max(x, axis=0)
            idxk = tl.argmax(x, axis=0)
            x = tl.where(offs == idxk, float("-inf"), x)
            dk = mk - m0
            ek = tl.where(mk > float("-inf"), tl.exp(dk), 0.0)
            sum_e += ek
            sum_de += tl.where(ek > 0.0, dk * ek, 0.0)
        h = (tl.log(sum_e) - sum_de / sum_e) * INV_LOG_K
        invalid = has_nan | all_neginf | (m0 == float("inf"))
        # Match PyTorch `torch.where(top_probs > 0, ...)` which yields 0.0 on
        # NaN/-inf/+inf rows so FLy never defers on degenerate logits.
        h = tl.where(invalid, 0.0, tl.maximum(h, 0.0))
        tl.store(ent_ptr + row, h)


def _compute_fly_entropy_sm110_triton(values: torch.Tensor, top_k: int) -> torch.Tensor:
    num_rows, vocab_size = values.shape
    block_v = 4096
    n_blk = triton.cdiv(vocab_size, block_v)
    n_cand = n_blk * top_k
    cand = torch.empty((num_rows, n_cand), device=values.device, dtype=torch.float32)
    ent = torch.empty((num_rows,), device=values.device, dtype=torch.float32)
    _fly_topk_stage1_kernel[(num_rows, n_blk)](
        values,
        cand,
        values.stride(0),
        vocab_size,
        TOP_K=top_k,
        BLOCK_V=block_v,
        num_warps=8,
    )
    block_c = triton.next_power_of_2(n_cand)
    _fly_topk_stage2_kernel[(num_rows,)](
        cand,
        ent,
        n_cand,
        TOP_K=top_k,
        BLOCK_C=block_c,
        INV_LOG_K=1.0 / math.log(top_k),
        num_warps=4,
    )
    return ent


def _should_use_fly_entropy_sm110_triton(
    values: torch.Tensor, top_k: int, *, from_logits: bool
) -> bool:
    """Return True iff the CUDA SM110 fused Triton FLy top-k fast path is
    eligible for `(values, top_k, from_logits)`."""
    return (
        HAS_TRITON
        and from_logits
        and not envs.VLLM_BATCH_INVARIANT
        and current_platform.is_cuda()
        and current_platform.is_device_capability(110)
        and values.is_cuda
        and values.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and values.stride(-1) == 1
        and values.shape[0] > 0
        and 8192 <= values.shape[-1] <= 1_048_576
        and 2 <= top_k <= 8
    )


def compute_fly_entropy(
    values: torch.Tensor, entropy_top_k: int, *, from_logits: bool = False
) -> torch.Tensor:
    """Normalized top-k entropy in `[0, 1]`.

    Takes the largest `k` target scores, renormalizes them into a
    distribution over those `k` candidates only, then divides the Shannon
    entropy by `log(k)` so that `fly_entropy_threshold` keeps the same
    meaning for every `fly_entropy_top_k`.
    """
    if values.ndim != 2:
        raise ValueError("FLy expects 2-D target probabilities or logits")
    if values.shape[-1] == 0:
        raise ValueError("FLy requires a non-empty target vocabulary")

    if entropy_top_k <= 0:
        raise ValueError("fly_entropy_top_k must be greater than zero")
    top_k = min(entropy_top_k, values.shape[-1])
    # k=1 is degenerate after renormalization (always [1.0]) and log(1)=0.
    if top_k <= 1:
        return torch.zeros(values.shape[0], dtype=torch.float32, device=values.device)

    # On Jetson AGX Thor (CUDA SM110), avoid materializing an FP32 copy of the
    # full [M, V] logits tensor and running general radix topk for small top_k.
    if _should_use_fly_entropy_sm110_triton(values, top_k, from_logits=from_logits):
        return _compute_fly_entropy_sm110_triton(values, top_k)

    values = values.to(torch.float32)

    top_values = torch.topk(values, k=top_k, dim=-1).values
    if from_logits:
        top_probs = torch.softmax(top_values, dim=-1)
    else:
        mass = top_values.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        top_probs = top_values / mass

    entropy_terms = torch.where(
        top_probs > 0,
        top_probs * top_probs.log(),
        torch.zeros_like(top_probs),
    )
    return (-entropy_terms.sum(dim=-1)) / math.log(top_k)
