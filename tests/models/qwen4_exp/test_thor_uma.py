# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit and SM110 GPU tests for Jetson AGX Thor (SM110) UMA optimizations."""

from __future__ import annotations

import gc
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
# CPU Unit Tests (strict SM110 architecture isolation & fallback contracts)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "is_cuda, cap, dp_size, expected_offload",
    [
        (True, (11, 0), 1, False),  # Thor UMA DP=1 -> GPU-resident PLE
        (True, (11, 0), 2, True),  # Thor DP>1 -> preserve shared host tables
        (True, (10, 0), 1, True),  # SM100 discrete HBM -> keep CPU offload
        (True, (9, 0), 1, True),  # SM90 Hopper -> keep CPU offload
        (True, (8, 0), 1, True),  # SM80 Ampere -> keep CPU offload
        (True, (12, 0), 1, True),  # SM120 -> keep CPU offload
        (False, (11, 0), 1, True),  # ROCm gfx1100 reports (11, 0) -> untouched
    ],
)
def test_engram_default_cpu_offload_on_thor_only(
    monkeypatch, is_cuda, cap, dp_size, expected_offload
):
    from vllm.config import vllm as vllm_cfg_mod
    from vllm.config.engram import EngramConfig

    monkeypatch.setattr(
        vllm_cfg_mod,
        "current_platform",
        _fake_platform(is_cuda=is_cuda, cap=cap, is_rocm=not is_cuda),
    )
    dummy_mc = SimpleNamespace(
        architecture="Qwen4ExpForConditionalGeneration",
        hf_text_config=SimpleNamespace(ple_layer_ids=[1, 20]),
    )
    dummy_pc = SimpleNamespace(
        use_ubatching=False,
        data_parallel_size=dp_size,
        world_size=dp_size,
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        enable_eplb=False,
    )
    dummy_cfg = SimpleNamespace(
        model_config=dummy_mc,
        speculative_config=None,
        parallel_config=dummy_pc,
        load_config=SimpleNamespace(load_format="auto"),
        engram_config=None,
    )
    monkeypatch.setattr(
        EngramConfig, "resolve_dp_shared_memory", lambda self, pc, mc: None
    )
    monkeypatch.setattr(EngramConfig, "verify_parallel_config", lambda self, pc: None)
    vllm_cfg_mod.VllmConfig._resolve_and_verify_engram_config(dummy_cfg)
    assert dummy_cfg.engram_config is not None
    assert dummy_cfg.engram_config.cpu_offload is expected_offload


def test_engram_explicit_cpu_offload_override_preserved_on_thor(monkeypatch):
    from vllm.config import vllm as vllm_cfg_mod
    from vllm.config.engram import EngramConfig

    monkeypatch.setattr(
        vllm_cfg_mod,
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
        parallel_config=SimpleNamespace(use_ubatching=False, data_parallel_size=1),
        load_config=SimpleNamespace(load_format="auto"),
        engram_config=explicit_cfg,
    )
    monkeypatch.setattr(
        EngramConfig, "resolve_dp_shared_memory", lambda self, pc, mc: None
    )
    monkeypatch.setattr(EngramConfig, "verify_parallel_config", lambda self, pc: None)
    vllm_cfg_mod.VllmConfig._resolve_and_verify_engram_config(dummy_cfg)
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
def test_registered_host_alloc_noop_on_non_thor(monkeypatch, is_cuda, cap):
    from vllm.utils import host_memory

    reg_calls: list[int] = []
    monkeypatch.setattr(
        host_memory,
        "current_platform",
        _fake_platform(is_cuda=is_cuda, cap=cap, is_rocm=not is_cuda),
    )
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(
        host_memory, "register_host_range", lambda ptr, n: reg_calls.append(n) or 0
    )
    assert host_memory.alloc_registered_host_cpu_tensor((4, 16), torch.int32) is None
    assert reg_calls == []


def test_registered_host_alloc_handles_register_failure_without_buffer_error(
    monkeypatch,
):
    from vllm.utils import host_memory

    monkeypatch.setattr(
        host_memory,
        "current_platform",
        _fake_platform(is_cuda=True, cap=(11, 0), is_rocm=False),
    )
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(host_memory, "register_host_range", lambda ptr, n: 2)
    monkeypatch.setattr(
        host_memory, "host_error_text", lambda err: f"mock error {err}"
    )
    # Must return None cleanly rather than raising BufferError on mmap.close().
    assert host_memory.alloc_registered_host_cpu_tensor((4, 16), torch.int32) is None


def test_registered_host_unregister_failure_retains_mapping(monkeypatch):
    from vllm.utils import host_memory

    before = len(host_memory._LEAKED_REGISTERED_MAPPINGS)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(host_memory, "unregister_host_range", lambda ptr: 7)
    monkeypatch.setattr(
        host_memory, "host_error_text", lambda err: f"mock error {err}"
    )
    sentinel = object()
    host_memory._unregister_registered_mmap(sentinel, 0x1000)  # type: ignore[arg-type]
    assert len(host_memory._LEAKED_REGISTERED_MAPPINGS) == before + 1
    assert host_memory._LEAKED_REGISTERED_MAPPINGS.pop() is sentinel


# ---------------------------------------------------------------------------
# Live Thor SM110 GPU Tests
# ---------------------------------------------------------------------------


@requires_thor
def test_sm110_l2_cached_uva_buffer_coherency_views_and_growth():
    from vllm.utils.host_memory import alloc_registered_host_cpu_tensor
    from vllm.v1.worker.gpu.buffer_utils import UvaBuffer, UvaBufferPool

    torch.cuda.init()
    for shape, dtype in (
        ((16,), torch.int32),
        ((8, 32), torch.int64),
        ((4, 64), torch.float32),
        ((3, 17), torch.uint8),
    ):
        raw = alloc_registered_host_cpu_tensor(shape, dtype)
        assert raw is not None and raw.is_pinned()
        assert tuple(raw.shape) == shape and raw.dtype == dtype

        buf = UvaBuffer(shape, dtype)
        assert buf.cpu.is_pinned()
        vals = torch.arange(buf.cpu.numel(), dtype=dtype).reshape(shape)
        buf.cpu.copy_(vals)
        gpu_view = buf.uva()
        assert gpu_view.is_cuda
        assert torch.equal(gpu_view.cpu(), vals)
        # Keep only the GPU view alive across parent UvaBuffer deletion.
        del buf
        gc.collect()
        gpu_view.add_(1)
        torch.cuda.synchronize()
        assert torch.equal(gpu_view.cpu(), vals + 1)
        del gpu_view, raw

    # Exercise repeated CPU rewrite -> GPU L2 read coherency on reused pool
    # slots (no reallocation) before exercising growth.
    pool = UvaBufferPool(16, torch.int32, max_concurrency=2)
    for step in range(24):
        src = torch.full((16,), step * 7 + 3, dtype=torch.int32)
        uva = pool.copy_to_uva(src)
        gpu_sum = int(uva.sum().item())
        assert gpu_sum == int(src.sum().item()), f"L2 coherency mismatch at step {step}"
    for n in (4, 8, 32, 128):
        src = torch.arange(n, dtype=torch.int32)
        uva = pool.copy_to_uva(src)
        assert torch.equal(uva.cpu(), src)
    torch.cuda.synchronize()
    del pool
    gc.collect()
