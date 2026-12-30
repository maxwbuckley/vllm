# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HyperConnection (Gated Residual) utilities — NVIDIA model variant.

Implements the HyperConnection residual scheme proposed in
"HyperConnections" (https://arxiv.org/abs/2409.19606). This NVIDIA variant
delays each HC combine to the following HC mix boundary. HC glue kernels,
including fused combine+RMSNorm, live in `ops/hc.py`; projections remain
standard vLLM Linear modules.

Hidden states between layers have shape `[..., HC*HS]` with HS inner
(HC outer, HS inner — checkpoint-native layout).

Typical usage inside a transformer decoder layer::

    self.attn_hc = GatedResidual(hc_config)

    hidden_states, block_input, injection = self.attn_hc.mix(hidden_states)
    attention_output = attention(block_input)
    hidden_states, block_input, injection = self.mlp_hc.combine_and_mix(
        hidden_states, attention_output, injection
    )
"""

import torch
from torch import nn

import vllm.envs as envs
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.models.utils import maybe_prefix
from vllm.platforms import current_platform

from ..common.hyperconnection import (
    GroupedGemmaRMSNorm,
    HyperConnectionConfig,
)
from .ops.cute_dsl.hc_down_silu import MAX_FUSED_M, hc_down_silu
from .ops.hc import (
    SM100_DOWN_MIN_M,
    SM110_CUTEDSL_DOWN_MAX_M,
    SM110_DOWN_MIN_M,
    BlockOutput,
    GatedSharedMoEOutput,
    grouped_gemma_rmsnorm,
    hc_combine,
    hc_combine_norm,
    hc_down_silu_fp8_triton,
    hc_down_silu_sm100,
    hc_down_silu_sm100_supported,
    hc_down_silu_triton,
    hc_gate_mix,
    hc_silu,
    hc_up_gate_mix_fp8_triton,
    hc_up_gate_mix_small_m_supported,
    hc_up_gate_mix_tcgen05,
    hc_up_gate_mix_tcgen05_supported,
    hc_up_gate_mix_triton,
    hc_up_gate_mix_triton_supported,
    is_cuda_sm110,
)

# ---------------------------------------------------------------------------
# Gated-residual variant
# ---------------------------------------------------------------------------
_HC_EXPLICIT_TOKENS = ("hyper_connection", "input_mix_weight")


def _pattern_explicitly_requires_hc(pat: str) -> bool:
    """Return True iff `pat` is an exact or fnmatch glob (never a `re:` regex)
    containing a literal `hyper_connection` or `input_mix_weight` token outside
    any `[...]` character class."""
    import re

    if pat.startswith("re:"):
        return False
    # Strip fnmatch bracket expressions (`[seq]`, `[!seq]`, `[]seq]`, `[!]seq]`)
    # so character classes like `*[hyper_connection]*` cannot spoof literals.
    literal_skeleton = re.sub(r"\[!?\]?[^\]]*\]", "\0", pat)
    if "[" in literal_skeleton:
        return False
    return any(tok in literal_skeleton for tok in _HC_EXPLICIT_TOKENS)


def _hc_explicit_target_quant_config(
    quant_config: QuantizationConfig | None,
    layer_prefix: str,
) -> QuantizationConfig | None:
    """On CUDA SM110 (Jetson AGX Thor), opt an individual HyperConnection
    projection into quantization only when `quantization_config.targets`
    matches `layer_prefix` (and all of its fused shards) via explicit
    non-regex (`fnmatch`/exact) patterns naming `hyper_connection` or
    `input_mix_weight`. Non-Thor GPUs, ROCm, `re:` regex targets, broad globs
    (e.g. `*attn*`), and checkpoint-level schemes keep the projection in
    BF16."""
    if quant_config is None or not is_cuda_sm110():
        return None
    online_cfg = getattr(quant_config, "online_quantization_config", None)
    if online_cfg is None and hasattr(quant_config, "args"):
        online_cfg = quant_config
    args = getattr(online_cfg, "args", None)
    targets = getattr(args, "targets", None)
    if not targets:
        return None
    from vllm.model_executor.layers.quantization.utils.config_utils import (
        find_matching_patterns,
    )

    fused_mapping = (
        getattr(quant_config, "packed_modules_mapping", None)
        or getattr(online_cfg, "packed_modules_mapping", None)
        or {}
    )
    per_shard_matches = find_matching_patterns(
        layer_prefix, targets, fused_mapping, use_fnmatch=True
    )
    if not per_shard_matches or any(len(m) == 0 for m in per_shard_matches):
        return None
    if all(
        all(_pattern_explicitly_requires_hc(pat) for pat in shard)
        for shard in per_shard_matches
    ):
        return quant_config
    return None


class GatedResidual(nn.Module):
    """Gated HyperConnection with learnable low-rank mixing and injection.

    `combine_and_mix()` runs the pre pipeline (grouped GemmaRMSNorm -> merged
    low-rank down+inject GEMM -> silu -> up GEMM -> sigmoid -> gated mean
    over the HC streams). When passed a pending block output, it fuses its
    residual combine with the RMSNorm. A missing injection selects unit-weight
    combine. Final mixers use `use_combine=False` and do not produce a new
    injection.

    Weights: the norm owns the grouped GemmaRMSNorm affine; the projections
    are vLLM Linear modules (merged replicated linear for down+inject).
    Eligible down+inject projections use the fused SiLU GEMM; other projections
    use their Linear module's GEMM dispatch.
    """

    def __init__(
        self,
        config: HyperConnectionConfig,
        use_combine: bool = True,
        prefix: str = "",
        quant_config: QuantizationConfig | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.hc_lowrank = config.hc_lowrank
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.use_combine = use_combine

        norm_size = (
            self.hyper_hidden_size if config.hc_per_branch_norm else config.hidden_size
        )
        group_size = config.hidden_size if config.hc_per_branch_norm else None
        # Normalize each H-sized HC stream independently while retaining a
        # separate affine weight for every element of the HC*H layout.
        self.hc_norm = GroupedGemmaRMSNorm(
            norm_size,
            eps=config.rms_norm_eps,
            group_size=group_size,
            dtype=config.params_dtype,
        )

        # -- vLLM Linear weights --------------------------------------------
        # The merged skinny-GEMM shape is physically padded to 16 rows to ensure
        # good alignment and performant implementation chosen by CuBLAS heuristics.
        self.pad_size = (-(self.hc_lowrank + self.hc_count)) % 16 if use_combine else 0
        if use_combine:
            down_prefix = maybe_prefix(prefix, "input_mix_weight_down_block_inject")
            self.input_mix_weight_down_block_inject = MergedColumnParallelLinear(
                self.hyper_hidden_size,
                [self.hc_lowrank, self.hc_count],
                padding_size=self.pad_size,
                bias=False,
                params_dtype=config.params_dtype,
                quant_config=_hc_explicit_target_quant_config(
                    quant_config, down_prefix
                ),
                prefix=down_prefix,
                return_bias=False,
                disable_tp=True,
            )
            down_unquantized = isinstance(
                self.input_mix_weight_down_block_inject.quant_method,
                UnquantizedLinearMethod,
            )
            weight = self.input_mix_weight_down_block_inject.weight
            self._use_hc_down_silu = (
                down_unquantized
                and weight.shape[1] % 8 == 0
                and weight.dtype == torch.bfloat16
                and current_platform.has_device_capability(90)
            )
            self._use_hc_down_silu_sm100 = (
                down_unquantized
                and not envs.VLLM_BATCH_INVARIANT
                and hc_down_silu_sm100_supported(weight, self.hc_lowrank, self.hc_count)
            )
            self._use_hc_down_silu_triton = (
                down_unquantized
                and not envs.VLLM_BATCH_INVARIANT
                and current_platform.is_device_capability_family(80)
                and weight.shape[1] % 1024 == 0  # BLOCK_K 128 x split-K 8
            )
            # Measured on A100, A10, L40S, L4 and RTX 3080: the Triton path is
            # never slower than Linear + hc_silu up to these M, and cuBLAS wins
            # at most M above them on the datacenter GPUs.
            self._hc_down_triton_max_m = 32 if weight.shape[1] > 8192 else 64
        else:
            self._use_hc_down_silu = False
            self._use_hc_down_silu_sm100 = False
            self._use_hc_down_silu_triton = False
            down_prefix = maybe_prefix(prefix, "input_mix_weight_down")
            self.input_mix_weight_down = ReplicatedLinear(
                self.hyper_hidden_size,
                self.hc_lowrank,
                bias=False,
                params_dtype=config.params_dtype,
                quant_config=_hc_explicit_target_quant_config(
                    quant_config, down_prefix
                ),
                prefix=down_prefix,
                return_bias=False,
            )
        up_prefix = maybe_prefix(prefix, "input_mix_weight_up")
        self.input_mix_weight_up = ReplicatedLinear(
            self.hc_lowrank,
            self.hyper_hidden_size,
            bias=False,
            params_dtype=config.params_dtype,
            quant_config=_hc_explicit_target_quant_config(quant_config, up_prefix),
            prefix=up_prefix,
            return_bias=False,
        )
        up_unquantized = isinstance(
            self.input_mix_weight_up.quant_method, UnquantizedLinearMethod
        )
        w_up = self.input_mix_weight_up.weight
        batch_invariant = envs.VLLM_BATCH_INVARIANT
        self._use_hc_up_gate_mix_small_m = (
            up_unquantized
            and not batch_invariant
            and hc_up_gate_mix_small_m_supported(w_up, self.hc_count)
        )
        self._use_hc_up_gate_mix_tcgen05 = (
            up_unquantized
            and not batch_invariant
            and hc_up_gate_mix_tcgen05_supported(w_up, self.hc_count)
        )
        self._use_hc_up_gate_mix_triton = (
            up_unquantized
            and not batch_invariant
            and hc_up_gate_mix_triton_supported(w_up, self.hc_count)
        )
        self._is_sm110 = is_cuda_sm110()
        down_min_table = SM110_DOWN_MIN_M if self._is_sm110 else SM100_DOWN_MIN_M
        self._tcgen05_down_min_m = down_min_table.get(
            (self.hidden_size, self.hc_lowrank), 512 if self._is_sm110 else 9
        )
        if self._use_hc_up_gate_mix_small_m and (
            current_platform.is_device_capability_family(100)
            or self._is_sm110
            or current_platform.is_device_capability(90)
            or current_platform.is_device_capability_family(120)
            or current_platform.is_device_capability_family(80)
        ):
            # CuTe DSL is imported only where the kernel can run.
            from .ops.cute_dsl.hc_up_gate_mix_small_m import hc_up_gate_mix_small_m

            # Covers M <= 32, the largest threshold in _up_gate_mix.
            hc_up_gate_mix_small_m.register_warmup(
                self.hidden_size,
                self.hc_lowrank,
                32,
                w_up.dtype,
                # Processed-weight loading builds the model on meta.
                torch.accelerator.current_device_index(),
            )

    @staticmethod
    def _extract_fp8_per_channel(
        linear: nn.Module,
        expected_k: int,
        min_n: int,
        *,
        exact_n: bool = False,
        expected_device: torch.device | None = None,
        require_dynamic_token_act: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Return zero-copy `(w_fp8 [N, K], w_scale [N])` if `linear` uses
        `Fp8PtpcOnlineLinearMethod` with transposed `(K, N)` FP8 weights whose
        `.t()` is contiguous `(N, K)` and contiguous FP32 per-channel scales."""
        from vllm.model_executor.layers.quantization.online.fp8 import (
            Fp8PtpcOnlineLinearMethod,
        )
        from vllm.model_executor.layers.quantization.utils.quant_utils import (
            kFp8DynamicTokenSym,
            kFp8StaticChannelSym,
        )

        qmethod = getattr(linear, "quant_method", None)
        if not isinstance(qmethod, Fp8PtpcOnlineLinearMethod):
            return None
        if qmethod.weight_quant_key != kFp8StaticChannelSym:
            return None
        allowed_act_keys = (
            (kFp8DynamicTokenSym,)
            if require_dynamic_token_act
            else (None, kFp8DynamicTokenSym)
        )
        if qmethod.activation_quant_key not in allowed_act_keys:
            return None
        if getattr(linear, "bias", None) is not None:
            return None
        w = getattr(linear, "weight", None)
        w_scale = getattr(linear, "weight_scale", None)
        if (
            not isinstance(w, torch.Tensor)
            or not isinstance(w_scale, torch.Tensor)
            or w.dtype != torch.float8_e4m3fn
            or w_scale.dtype != torch.float32
            or w.ndim != 2
            or w.shape[0] != expected_k
            or (w.shape[1] != min_n if exact_n else w.shape[1] < min_n)
            or w_scale.device != w.device
            or (expected_device is not None and w.device != expected_device)
        ):
            return None
        w_nk = w.t()
        if not w_nk.is_contiguous():
            return None
        n = w_nk.shape[0]
        if w_scale.shape not in ((n,), (n, 1)) or not w_scale.is_contiguous():
            return None
        return w_nk, w_scale.view(-1)

    def _down_and_inject(
        self, xn: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Down projection + SiLU; also returns injection logits if combined."""
        num_tokens = xn.shape[0]
        if not self.use_combine:
            if (
                self._is_sm110
                and not envs.VLLM_BATCH_INVARIANT
                and isinstance(self.input_mix_weight_down, ReplicatedLinear)
                and 0 <= num_tokens <= 32
                and xn.stride(1) == 1
                and xn.shape[1] % 128 == 0
                and xn.dtype in (torch.bfloat16, torch.float16)
            ):
                fp8_ws = self._extract_fp8_per_channel(
                    self.input_mix_weight_down,
                    xn.shape[1],
                    self.hc_lowrank,
                    expected_device=xn.device,
                )
                if fp8_ws is not None:
                    return hc_down_silu_fp8_triton(
                        xn,
                        fp8_ws[0],
                        fp8_ws[1],
                        self.hc_lowrank,
                        self.hc_count,
                        has_injection=False,
                    )
            return hc_silu(self.input_mix_weight_down(xn), self.hc_count), None

        # LoRA wraps the module after __init__; its delta must not be skipped.
        is_plain_linear = isinstance(
            self.input_mix_weight_down_block_inject, MergedColumnParallelLinear
        )
        if (
            self._is_sm110
            and is_plain_linear
            and not envs.VLLM_BATCH_INVARIANT
            and 0 <= num_tokens <= 32
            and xn.stride(1) == 1
            and xn.shape[1] % 128 == 0
            and xn.dtype in (torch.bfloat16, torch.float16)
        ):
            fp8_ws = self._extract_fp8_per_channel(
                self.input_mix_weight_down_block_inject,
                xn.shape[1],
                self.hc_lowrank + self.hc_count,
                expected_device=xn.device,
            )
            if fp8_ws is not None:
                return hc_down_silu_fp8_triton(
                    xn,
                    fp8_ws[0],
                    fp8_ws[1],
                    self.hc_lowrank,
                    self.hc_count,
                    has_injection=True,
                )
        use_sm100 = self._use_hc_down_silu_sm100 and is_plain_linear
        if use_sm100 and num_tokens >= self._tcgen05_down_min_m:
            return hc_down_silu_sm100(
                xn, self.input_mix_weight_down_block_inject.weight
            )
        if self._is_sm110:
            cutedsl_max_m = SM110_CUTEDSL_DOWN_MAX_M
        else:
            cutedsl_max_m = self._tcgen05_down_min_m - 1 if use_sm100 else MAX_FUSED_M
        if (
            is_plain_linear
            and self._use_hc_down_silu
            and not envs.VLLM_BATCH_INVARIANT
            and 1 <= num_tokens <= cutedsl_max_m
        ):
            return hc_down_silu(
                xn,
                self.input_mix_weight_down_block_inject.weight,
                self.hc_lowrank,
                self.hc_count,
            )
        if (
            self._use_hc_down_silu_triton
            and 1 <= num_tokens <= self._hc_down_triton_max_m
        ):
            return hc_down_silu_triton(
                xn,
                self.input_mix_weight_down_block_inject.weight,
                self.hc_lowrank,
                self.hc_count,
            )
        down_and_injection = self.input_mix_weight_down_block_inject(xn)
        split_sizes = [self.hc_lowrank, self.hc_count, self.pad_size]
        lowrank, injection, _ = down_and_injection.split(split_sizes, dim=-1)
        return hc_silu(lowrank, self.hc_count), injection

    def _up_gate_mix(self, lowrank: torch.Tensor, xn: torch.Tensor) -> torch.Tensor:
        """Up projection, sigmoid gate and gated mean over the HC streams."""
        num_tokens = xn.shape[0]
        w_up = self.input_mix_weight_up.weight
        # LoRA wraps the module after __init__; its delta must not be skipped.
        lora = not isinstance(self.input_mix_weight_up, ReplicatedLinear)
        sm100 = current_platform.is_device_capability_family(100)
        sm110 = self._is_sm110
        sm90 = current_platform.is_device_capability(90)
        sm120 = current_platform.is_device_capability_family(120)
        sm80 = current_platform.is_device_capability_family(80)

        if (
            not lora
            and sm110
            and not envs.VLLM_BATCH_INVARIANT
            and num_tokens >= 0
            and self.hc_count == 4
            and self.hc_lowrank % 64 == 0
            and xn.shape[1] % 128 == 0
            and lowrank.stride(1) == 1
            and xn.stride(1) == 1
            and lowrank.dtype == xn.dtype
            and xn.dtype in (torch.bfloat16, torch.float16)
        ):
            fp8_ws = self._extract_fp8_per_channel(
                self.input_mix_weight_up,
                self.hc_lowrank,
                xn.shape[1],
                exact_n=True,
                expected_device=xn.device,
                require_dynamic_token_act=(num_tokens > 32),
            )
            if fp8_ws is not None:
                return hc_up_gate_mix_fp8_triton(
                    lowrank, xn, fp8_ws[0], fp8_ws[1], self.hc_count
                )

        if not lora and (sm100 or sm110) and self._use_hc_up_gate_mix_tcgen05:
            if 1 <= num_tokens <= 32:
                from .ops.cute_dsl.hc_up_gate_mix_small_m import hc_up_gate_mix_small_m

                return hc_up_gate_mix_small_m(lowrank, xn, w_up)
            if num_tokens > 32:
                return hc_up_gate_mix_tcgen05(lowrank, xn, w_up)

        if not lora and (sm110 or sm120):
            if self._use_hc_up_gate_mix_small_m and 1 <= num_tokens <= 32:
                from .ops.cute_dsl.hc_up_gate_mix_small_m import hc_up_gate_mix_small_m

                return hc_up_gate_mix_small_m(lowrank, xn, w_up)
            if self._use_hc_up_gate_mix_triton and num_tokens > 32:
                return hc_up_gate_mix_triton(lowrank, xn, w_up)

        if not lora and sm90:
            if self._use_hc_up_gate_mix_small_m and num_tokens <= 16:
                from .ops.cute_dsl.hc_up_gate_mix_small_m import hc_up_gate_mix_small_m

                return hc_up_gate_mix_small_m(lowrank, xn, w_up)
            # #66791 built the Triton kernel for long prefill.
            if self._use_hc_up_gate_mix_triton and num_tokens >= 512:
                return hc_up_gate_mix_triton(lowrank, xn, w_up)

        if not lora and sm80:
            if self._use_hc_up_gate_mix_small_m and num_tokens < 32:
                from .ops.cute_dsl.hc_up_gate_mix_small_m import hc_up_gate_mix_small_m

                return hc_up_gate_mix_small_m(lowrank, xn, w_up)
            if self._use_hc_up_gate_mix_triton and num_tokens >= 32:
                return hc_up_gate_mix_triton(lowrank, xn, w_up)

        gate = self.input_mix_weight_up(lowrank)  # [M, D]
        return hc_gate_mix(xn, gate, self.hc_count)

    def mix(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        xn = grouped_gemma_rmsnorm(
            hidden_states,
            self.hc_norm.weight,
            self.config.rms_norm_eps,
            self.hc_count,
        )

        lowrank, injection = self._down_and_inject(xn)
        block_input = self._up_gate_mix(lowrank, xn)

        return hidden_states, block_input, injection

    def combine_and_mix(
        self,
        hidden_states: torch.Tensor,
        prev_block_output: BlockOutput,
        prev_injection: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Consume a pending combine, then prepare the next block input.

        `hidden_states` is the multi-stream state from before the pending
        block's mix. Its combine with `block_output` is fused with this
        module's input RMSNorm. A missing injection applies the block output
        to every stream with unit weight.
        """
        hidden_states, xn = hc_combine_norm(
            hidden_states,
            prev_block_output,
            prev_injection,
            self.hc_norm.weight,
            self.config.rms_norm_eps,
            self.hc_count,
        )

        lowrank, injection = self._down_and_inject(xn)
        block_input = self._up_gate_mix(lowrank, xn)

        return hidden_states, block_input, injection

    def combine(
        self,
        hidden_states: torch.Tensor,
        block_output: BlockOutput,
        injection: torch.Tensor | None,
    ) -> torch.Tensor:
        return hc_combine(hidden_states, block_output, injection, self.hc_count)

    @property
    def hyper_hidden_size(self) -> int:
        return self.hc_count * self.hidden_size


__all__ = [
    "GatedResidual",
    "GatedSharedMoEOutput",
    "GroupedGemmaRMSNorm",
    "HyperConnectionConfig",
]
