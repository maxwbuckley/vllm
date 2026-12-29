# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit and SM110 GPU fuzz tests for Jetson AGX Thor (SM110) UMA optimizations."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform


def _is_thor_cuda() -> bool:
    return bool(
        current_platform.is_cuda()
        and torch.cuda.is_available()
        and current_platform.is_device_capability(110)
    )


requires_thor = pytest.mark.skipif(
    not _is_thor_cuda(), reason="Requires NVIDIA Jetson AGX Thor (CUDA SM110) GPU"
)


def _fake_platform(
    *,
    is_cuda: bool,
    cap: tuple[int, int] | None,
    is_rocm: bool = False,
) -> SimpleNamespace:
    cap_int = None if cap is None else cap[0] * 10 + cap[1]
    return SimpleNamespace(
        is_cuda=lambda: is_cuda,
        is_rocm=lambda: is_rocm,
        is_xpu=lambda: False,
        get_device_capability=lambda device_id=0: cap,
        is_device_capability=lambda c, device_id=0: (
            cap_int is not None
            and ((cap == c) if isinstance(c, tuple) else (cap_int == c))
        ),
        is_device_capability_family=lambda fam, device_id=0: (
            cap_int is not None and (cap_int // 10) == (fam // 10)
        ),
    )


# ---------------------------------------------------------------------------
# CPU Unit Tests (strict SM110 architecture isolation)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "is_cuda, cap, expected_offload",
    [
        (True, (11, 0), False),  # Jetson AGX Thor UMA -> GPU-resident PLE
        (True, (10, 0), True),  # SM100 discrete HBM -> keep CPU offload
        (True, (9, 0), True),  # SM90 Hopper -> keep CPU offload
        (True, (8, 0), True),  # SM80 Ampere -> keep CPU offload
        (True, (12, 0), True),  # SM120 -> keep CPU offload
        (False, (11, 0), True),  # ROCm gfx1100 reports (11, 0) -> untouched!
    ],
)
def test_engram_default_cpu_offload_on_thor_only(
    monkeypatch, is_cuda, cap, expected_offload
):
    from vllm import platforms
    from vllm.config.engram import EngramConfig
    from vllm.config.vllm import VllmConfig

    monkeypatch.setattr(
        platforms,
        "current_platform",
        _fake_platform(is_cuda=is_cuda, cap=cap, is_rocm=not is_cuda),
    )

    dummy_mc = SimpleNamespace(
        architecture="Qwen4ExpForConditionalGeneration",
        hf_text_config=SimpleNamespace(ple_layer_ids=[1, 20]),
    )
    dummy_pc = SimpleNamespace(
        use_ubatching=False,
        data_parallel_size=1,
        world_size=1,
    )
    dummy_cfg = SimpleNamespace(
        model_config=dummy_mc,
        speculative_config=None,
        parallel_config=dummy_pc,
        load_config=SimpleNamespace(load_format="auto"),
        engram_config=None,
    )

    monkeypatch.setattr(
        EngramConfig, "verify_model_config", lambda self, mc: None
    )
    monkeypatch.setattr(
        EngramConfig, "resolve_dp_shared_memory", lambda self, pc, mc: None
    )
    monkeypatch.setattr(
        EngramConfig, "verify_parallel_config", lambda self, pc: None
    )
    VllmConfig._resolve_and_verify_engram_config(dummy_cfg)
    assert dummy_cfg.engram_config is not None
    assert dummy_cfg.engram_config.cpu_offload is expected_offload


def test_engram_explicit_cpu_offload_override_preserved_on_thor(monkeypatch):
    from vllm import platforms
    from vllm.config.engram import EngramConfig
    from vllm.config.vllm import VllmConfig

    monkeypatch.setattr(
        platforms,
        "current_platform",
        _fake_platform(is_cuda=True, cap=(11, 0), is_rocm=False),
    )
    dummy_mc = SimpleNamespace(
        architecture="Qwen4ExpForConditionalGeneration",
        hf_text_config=SimpleNamespace(ple_layer_ids=[1, 20]),
    )
    explicit_cfg = EngramConfig(cpu_offload=True)
    dummy_cfg = SimpleNamespace(
        model_config=dummy_mc,
        speculative_config=None,
        parallel_config=SimpleNamespace(use_ubatching=False),
        load_config=SimpleNamespace(load_format="auto"),
        engram_config=explicit_cfg,
    )
    monkeypatch.setattr(
        EngramConfig, "verify_model_config", lambda self, mc: None
    )
    monkeypatch.setattr(
        EngramConfig, "resolve_dp_shared_memory", lambda self, pc, mc: None
    )
    monkeypatch.setattr(
        EngramConfig, "verify_parallel_config", lambda self, pc: None
    )
    VllmConfig._resolve_and_verify_engram_config(dummy_cfg)
    assert dummy_cfg.engram_config is explicit_cfg
    assert dummy_cfg.engram_config.cpu_offload is True


@pytest.mark.parametrize(
    "is_cuda, cap",
    [
        (True, (10, 0)),
        (True, (9, 0)),
        (False, (11, 0)),  # ROCm gfx1100
    ],
)
def test_uva_buffer_l2_cached_alloc_noop_on_non_thor(monkeypatch, is_cuda, cap):
    from vllm.v1.worker.gpu import buffer_utils

    monkeypatch.setattr(
        buffer_utils,
        "current_platform",
        _fake_platform(is_cuda=is_cuda, cap=cap, is_rocm=not is_cuda),
    )
    assert (
        buffer_utils._alloc_sm110_l2_cached_host_tensor((4, 16), torch.int32) is None
    )


# ---------------------------------------------------------------------------
# Live Thor SM110 GPU Fuzz Tests
# ---------------------------------------------------------------------------


@requires_thor
def test_fuzz_pinned_ple_u32_kernel_matches_byte_kernel_sm110():
    from vllm.models.qwen4_exp.common.ngram_embedding import (
        _lookup_ple_embedding_from_pinned_kernel,
        _lookup_ple_embedding_from_pinned_u32_kernel,
    )
    from vllm.triton_utils import triton

    torch.manual_seed(7)
    for num_rows, row_bytes, vocab_start, vocab_end in (
        (1, 256, 0, 512),
        (17, 128, 100, 400),
        (256, 512, 0, 1024),
        (64, 192, 50, 200),
    ):
        weight = torch.randint(
            0, 256, (vocab_end - vocab_start, row_bytes), dtype=torch.uint8, device="cuda"
        )
        ids = torch.randint(
            0, vocab_end + 32, (num_rows,), dtype=torch.int64, device="cuda"
        )
        out_u8 = torch.empty((num_rows, row_bytes), dtype=torch.uint8, device="cuda")
        out_u32 = torch.empty((num_rows, row_bytes), dtype=torch.uint8, device="cuda")

        _lookup_ple_embedding_from_pinned_kernel[(num_rows,)](
            weight,
            ids,
            out_u8,
            row_bytes,
            vocab_start,
            vocab_end,
            BLOCK_D=triton.next_power_of_2(row_bytes),
        )
        row_words = row_bytes // 4
        _lookup_ple_embedding_from_pinned_u32_kernel[(num_rows,)](
            weight.reshape(-1).view(torch.int32),
            ids,
            out_u32.reshape(-1).view(torch.int32),
            row_words,
            vocab_start,
            vocab_end,
            BLOCK_W=triton.next_power_of_2(row_words),
        )
        assert torch.equal(out_u8, out_u32), (
            f"u32 pinned PLE kernel mismatch for ({num_rows}, {row_bytes})"
        )


@requires_thor
def test_fuzz_sm110_l2_cached_uva_buffer_coherency():
    import gc

    from vllm.v1.worker.gpu.buffer_utils import (
        UvaBuffer,
        _alloc_sm110_l2_cached_host_tensor,
    )

    torch.cuda.init()
    for shape, dtype in (
        ((16,), torch.int32),
        ((8, 32), torch.int64),
        ((4, 64), torch.float32),
        ((3, 17), torch.uint8),
    ):
        raw = _alloc_sm110_l2_cached_host_tensor(shape, dtype)
        assert raw is not None and raw.is_pinned()
        assert tuple(raw.shape) == shape and raw.dtype == dtype

        buf = UvaBuffer(shape, dtype)
        assert buf.cpu.is_pinned()
        vals = torch.arange(buf.cpu.numel(), dtype=dtype).reshape(shape)
        buf.cpu.copy_(vals)
        gpu_view = buf.uva()
        assert gpu_view.is_cuda
        assert torch.equal(gpu_view.cpu(), vals)
        # Mutate via GPU kernel and verify coherent CPU visibility
        gpu_view.add_(1)
        torch.cuda.synchronize()
        assert torch.equal(buf.cpu, vals + 1)
        del gpu_view, buf, raw
    gc.collect()
