# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
from pathlib import Path

import torch
import torch.nn as nn

from vllm.config import VllmConfig, replace
from vllm.config.quantization import QuantSpec
from vllm.logger import init_logger
from vllm.lora.layers.base import BaseLayerWithLoRA
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization.online.lm_head import (
    build_draft_vocab_indices,
    quantized_lm_head_copy,
)
from vllm.model_executor.model_loader import get_model
from vllm.model_executor.model_loader.utils import get_draft_load_config
from vllm.model_executor.models.utils import PPMissingLayer, resolve_lm_head
from vllm.utils.mem_utils import device_memory_info

logger = init_logger(__name__)


def _should_share(eagle: nn.Module, flag: str, draft, target) -> bool:
    """Share unless the draft declares its own copy that differs from the target.

    A draft that declares its own copy but has no top-level one (e.g. MTP
    heads stored per layer) keeps it.
    """
    if not getattr(eagle, flag, False):
        return True
    if draft is None or target is None:
        return False
    # A quantized layer registers packed weights (`weight_packed`, `qweight`,
    # ...) instead of `weight`, or stores it in 8 bits or fewer, so the two
    # copies cannot be compared. Keep the draft's own copy rather than assuming
    # it matches the target.
    w = getattr(draft, "weight", None)
    target_w = getattr(target, "weight", None)
    if not isinstance(w, torch.Tensor) or not isinstance(target_w, torch.Tensor):
        return False
    if w.element_size() < 2 or target_w.element_size() < 2:
        return False
    # torch.equal on GPU allocates a bool mask the size of the input.
    # Use the faster GPU path when there is plenty of headroom;
    # otherwise compare on CPU.
    if w.is_cuda and device_memory_info(w.device)[0] < w.numel() * 2:
        return torch.equal(w.cpu(), target_w.cpu())
    return torch.equal(w, target_w)


def _load_special_token_ids(model_config) -> list[int]:
    """Read tokenizer special/added token IDs without loading full tokenizer."""
    ids: set[int] = set()
    hf_cfg = getattr(model_config, "hf_config", None)
    for attr in ("eos_token_id", "bos_token_id", "pad_token_id"):
        val = getattr(hf_cfg, attr, None)
        if isinstance(val, int):
            ids.add(val)
        elif isinstance(val, (list, tuple)):
            ids.update(int(x) for x in val if isinstance(x, int))
    model_path = getattr(model_config, "tokenizer", None) or getattr(
        model_config, "model", None
    )
    if model_path:
        tc_path: Path | None = Path(model_path) / "tokenizer_config.json"
        if not tc_path.is_file():
            tc_path = None
            try:
                from transformers.utils.hub import cached_file

                resolved = cached_file(
                    str(model_path),
                    "tokenizer_config.json",
                    revision=getattr(model_config, "tokenizer_revision", None)
                    or getattr(model_config, "revision", None),
                    local_files_only=True,
                )
                if resolved is not None:
                    tc_path = Path(resolved)
            except Exception as exc:
                logger.warning(
                    "Could not resolve cached tokenizer_config.json for %s: %s",
                    model_path,
                    exc,
                )
        if tc_path is not None and tc_path.is_file():
            try:
                data = json.loads(tc_path.read_text(encoding="utf-8"))
                for k in data.get("added_tokens_decoder", {}):
                    ids.add(int(k))
            except Exception as exc:
                logger.warning(
                    "Failed to parse added_tokens_decoder from %s: %s",
                    tc_path,
                    exc,
                )
    return sorted(ids)


def share_target_lm_head(
    draft_model: nn.Module,
    target_lm_head: nn.Module | None,
    quantization: QuantSpec | None,
    can_share: bool = True,
    vocab_indices: torch.Tensor | None = None,
) -> nn.Module | None:
    """Install the target lm_head, or its quantized/trimmed copy, on a drafter
    that shares it. Returns the installed head, or None if the drafter keeps
    its own.
    """
    if quantization is not None:
        for module in draft_model.modules():
            if isinstance(module, LogitsProcessor):
                module.allow_quantized_head = True
    if (
        quantization is not None
        and vocab_indices is None
        and getattr(draft_model, "quantizes_own_lm_head", False)
    ):
        # The drafter built its own lm_head with this quantization.
        return None
    draft_lm_head = getattr(draft_model, "lm_head", None)
    if not (
        can_share
        and target_lm_head is not None
        and _should_share(draft_model, "has_own_lm_head", draft_lm_head, target_lm_head)
    ):
        if quantization is not None or vocab_indices is not None:
            raise ValueError(
                "draft_lm_head_quantization and draft_lm_head_vocab_size need "
                "a drafter that shares the target lm_head."
            )
        return None
    head = target_lm_head
    if quantization is not None or vocab_indices is not None:
        head = quantized_lm_head_copy(
            target_lm_head, quantization, vocab_indices=vocab_indices
        )
    if draft_lm_head is not None:
        del draft_model.lm_head
    draft_model.lm_head = head
    if vocab_indices is not None:
        head_device = next(head.parameters()).device
        draft_model.draft_to_target_token_ids = vocab_indices.to(
            device=head_device, dtype=torch.int64
        )
        n_sub = int(vocab_indices.numel())
        for module in draft_model.modules():
            if isinstance(module, LogitsProcessor):
                module.org_vocab_size = n_sub
                module.vocab_size = getattr(head, "num_embeddings_padded", n_sub)
    return head


def get_target_lm_head(target_model: nn.Module, target_language_model: nn.Module):
    """The target's lm_head — from get_language_model() for
    *ForConditionalGeneration targets, else the top-level module."""
    return resolve_lm_head(target_model, target_language_model)


def maybe_share_target_embed(
    draft_model: nn.Module, draft_inner: nn.Module, target_inner: nn.Module
) -> None:
    """Share the target input embedding with the drafter when needed."""
    target_embed = getattr(target_inner, "embed_tokens", None) or getattr(
        target_inner, "embedding", None
    )
    if isinstance(target_embed, PPMissingLayer):
        target_embed = None
    # The drafter does not use the target's LoRA adapter.
    if isinstance(target_embed, BaseLayerWithLoRA):
        target_embed = target_embed.base_layer
    draft_embed = getattr(draft_inner, "embed_tokens", None)

    if target_embed is None:
        if hasattr(draft_inner, "embed_tokens") and not getattr(
            draft_model, "has_own_embed_tokens", False
        ):
            raise RuntimeError(
                f"{type(draft_model).__name__} needs the target input embedding, "
                "but it is unavailable on this PP stage"
            )
        return

    if _should_share(draft_model, "has_own_embed_tokens", draft_embed, target_embed):
        if draft_embed is not None:
            del draft_inner.embed_tokens
        draft_inner.embed_tokens = target_embed


def load_eagle_model(target_model: nn.Module, vllm_config: VllmConfig) -> nn.Module:
    from vllm.compilation.backends import set_model_tag

    speculative_config = vllm_config.speculative_config
    assert speculative_config is not None
    draft_model_config = speculative_config.draft_model_config
    vllm_config = speculative_config.apply_draft_overrides(vllm_config)
    draft_load_config = get_draft_load_config(vllm_config)
    if draft_load_config is not vllm_config.load_config:
        vllm_config = replace(vllm_config, load_config=draft_load_config)
    with set_model_tag("eagle_head"):
        eagle_model = get_model(
            vllm_config=vllm_config, model_config=draft_model_config
        )

    target_language_model = (
        target_model.get_language_model()
        if hasattr(target_model, "get_language_model")
        else target_model
    )
    target_inner = target_language_model.model
    draft_inner = eagle_model.model

    maybe_share_target_embed(eagle_model, draft_inner, target_inner)

    target_lm_head = get_target_lm_head(target_model, target_language_model)
    vocab_indices: torch.Tensor | None = None
    draft_vocab_size = speculative_config.draft_lm_head_vocab_size
    if draft_vocab_size is not None and target_lm_head is not None:
        org_vocab_size = getattr(target_lm_head, "org_vocab_size", 0)
        if draft_vocab_size >= org_vocab_size:
            raise ValueError(
                f"draft_lm_head_vocab_size ({draft_vocab_size}) must be "
                f"strictly smaller than target lm_head vocab size "
                f"({org_vocab_size})."
            )
        special_ids = _load_special_token_ids(
            speculative_config.target_model_config or vllm_config.model_config
        )
        vocab_indices = build_draft_vocab_indices(
            org_vocab_size,
            draft_vocab_size,
            special_token_ids=special_ids,
        )

    draft_head = share_target_lm_head(
        eagle_model,
        target_lm_head,
        speculative_config.draft_lm_head_quantization,
        vocab_indices=vocab_indices,
    )
    if draft_head is not None:
        # MTP layers route logits through layer.shared_head.head, not
        # eagle_model.lm_head, so the per-layer copies need fixing up too.
        layers = getattr(draft_inner, "layers", None)
        if layers is not None:
            items = layers.values() if isinstance(layers, nn.ModuleDict) else layers
            for layer in items:
                sh = getattr(layer, "shared_head", None)
                if sh is not None and hasattr(sh, "head"):
                    del sh.head
                    sh.head = draft_head

    # MTP shares topk_indices_buffer with the target model. We update
    # every module in the draft that holds a buffer reference so that
    # the per-layer indexer and sparse-attention backends all point to
    # the target's buffer.
    if hasattr(target_inner, "topk_indices_buffer"):
        target_buffer = target_inner.topk_indices_buffer
        if target_buffer is not None:
            for _, module in draft_inner.named_modules():
                if hasattr(module, "topk_indices_buffer"):
                    module.topk_indices_buffer = target_buffer

    if speculative_config.method == "mtp":
        configure_mtp_draft = getattr(
            target_language_model, "configure_mtp_draft", None
        )
        if configure_mtp_draft is not None:
            configure_mtp_draft(eagle_model)

    return eagle_model
