# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit and SM110 GPU fuzz tests for Jetson AGX Thor (SM110) optimizations."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from vllm.platforms import current_platform


def _is_thor() -> bool:
    return bool(
        torch.cuda.is_available() and current_platform.is_device_capability(110)
    )


requires_thor = pytest.mark.skipif(
    not _is_thor(), reason="Requires NVIDIA Jetson AGX Thor (SM110) GPU"
)


# ---------------------------------------------------------------------------
# CPU Unit Tests (platform-independent, no GPU required)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cap, expected",
    [
        ((8, 0), False),
        ((8, 9), False),
        ((9, 0), False),
        ((10, 0), True),
        ((10, 3), True),
        ((11, 0), True),
        ((12, 0), False),
        ((12, 1), False),
    ],
)
def test_hc_tcgen05_arch_gate(monkeypatch, cap, expected):
    from vllm.models.qwen4_exp.nvidia.ops import hc

    fake_platform = SimpleNamespace(
        is_device_capability_family=lambda fam: (cap[0] * 10 + cap[1]) // 10
        == fam // 10,
        is_device_capability=lambda c: (cap[0] * 10 + cap[1]) == c,
    )
    monkeypatch.setattr(hc, "current_platform", fake_platform)
    assert hc._is_tcgen05_arch() is expected


def test_sm110_hc_thresholds_present():
    from vllm.models.qwen4_exp.nvidia.ops.hc import (
        SM100_DOWN_MIN_M,
        SM110_CUTEDSL_DOWN_MAX_M,
        SM110_DOWN_MIN_M,
    )

    assert SM110_CUTEDSL_DOWN_MAX_M == 2
    assert set(SM110_DOWN_MIN_M.keys()) == set(SM100_DOWN_MIN_M.keys())
    assert all(v >= 256 for v in SM110_DOWN_MIN_M.values())


def test_sm110_skinny_gemm_plans_registered():
    from vllm.models.qwen4_exp.nvidia.low_latency_gemm import (
        QWEN4_EXP_GEMM_PLANS_BY_CAPABILITY,
        QWEN4_EXP_SM110_GEMM_PLANS,
        SkinnyGemmConfig,
    )

    assert QWEN4_EXP_GEMM_PLANS_BY_CAPABILITY[(11, 0)] is QWEN4_EXP_SM110_GEMM_PLANS
    assert len(QWEN4_EXP_SM110_GEMM_PLANS) >= 15
    for (n, k), m_map in QWEN4_EXP_SM110_GEMM_PLANS.items():
        assert n > 0 and k > 0 and k % 16 == 0
        for m, cfg in m_map.items():
            assert isinstance(cfg, SkinnyGemmConfig)
            assert cfg.num_rows == m


def test_rust_frontend_default_on_thor_only(monkeypatch):
    from vllm.entrypoints.launchers import frontend_selection as fs
    from vllm import platforms

    args = SimpleNamespace(api_server_count=None)
    facts = fs.ModelFacts(
        runner_type="generate",
        supports_transcription=False,
        supports_multimodal_inputs=True,
        requires_rust_frontend=False,
        mistral_tokenizer=False,
    )
    monkeypatch.setattr(fs, "_overridden_platform_hooks", lambda: [])
    monkeypatch.setattr(fs, "_third_party_plugins", lambda group: [])

    # On Thor (CUDA SM110): multimodal is NOT excluded by outside_rollout_scope
    monkeypatch.setattr(
        platforms,
        "current_platform",
        SimpleNamespace(is_cuda=lambda: True, is_device_capability=lambda c: c == 110),
    )
    assert fs._is_thor_sm110() is True
    assert fs.outside_rollout_scope(args, facts) is None

    # On non-Thor CUDA (e.g. SM100 / SM90): upstream behavior unchanged
    monkeypatch.setattr(
        platforms,
        "current_platform",
        SimpleNamespace(is_cuda=lambda: True, is_device_capability=lambda c: False),
    )
    assert fs._is_thor_sm110() is False
    assert fs.outside_rollout_scope(args, facts) == "multimodal"

    # On non-CUDA (CPU / ROCm / XPU): upstream behavior unchanged
    monkeypatch.setattr(
        platforms,
        "current_platform",
        SimpleNamespace(is_cuda=lambda: False, is_device_capability=lambda c: True),
    )
    assert fs._is_thor_sm110() is False
    assert fs.outside_rollout_scope(args, facts) == "multimodal"


def test_mtp_online_draft_quantization_override(monkeypatch):
    from vllm.model_executor.layers.quantization.online.base import (
        OnlineQuantizationConfig,
    )
    from vllm.models.qwen4_exp.nvidia import mtp

    fake_ckpt_qc = SimpleNamespace(
        exclude_modules=["lm_head", "mtp*"],
        ignored_layers=None,
        quantized_layers=None,
        get_name=lambda: "modelopt_mixed",
    )

    monkeypatch.setattr(mtp, "get_draft_quant_config", lambda vc: fake_ckpt_qc)
    monkeypatch.setattr(mtp, "configure_quant_config", lambda qc, cls: None)

    draft_mc = SimpleNamespace(model="dummy")
    spec_cfg = SimpleNamespace(
        draft_model_config=draft_mc, quantization="nvfp4_per_token"
    )

    # Use a minimal dataclass-like object that supports dataclasses.replace
    from dataclasses import dataclass

    @dataclass
    class FakeVllmConfig:
        model_config: object
        speculative_config: object
        quant_config: object = None

    vc = FakeVllmConfig(model_config=SimpleNamespace(), speculative_config=spec_cfg)
    out = mtp._make_draft_vllm_config(vc, mtp_start_layer_idx=40, num_mtp_layers=1)
    assert isinstance(out.quant_config, OnlineQuantizationConfig)
    assert "*hyper_connection*" in out.quant_config.ignored_layers
    assert "*mlp.gate" in out.quant_config.ignored_layers
    assert "lm_head" in out.quant_config.ignored_layers

    # When speculative_config.quantization is None, keep checkpoint config unchanged
    vc_none = FakeVllmConfig(
        model_config=SimpleNamespace(),
        speculative_config=SimpleNamespace(
            draft_model_config=draft_mc, quantization=None
        ),
    )
    out_none = mtp._make_draft_vllm_config(
        vc_none, mtp_start_layer_idx=40, num_mtp_layers=1
    )
    assert out_none.quant_config is fake_ckpt_qc


def test_online_nvfp4_moe_sm110_selects_weight_only(monkeypatch):
    from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import NvFp4MoeBackend
    from vllm.model_executor.layers.quantization.online import nvfp4 as onvfp4

    seen_calls = []

    def fake_select(config, weight_key, activation_key):
        seen_calls.append(activation_key)
        return NvFp4MoeBackend.MARLIN, object

    monkeypatch.setattr(onvfp4, "select_nvfp4_moe_backend", fake_select)
    monkeypatch.setattr(
        onvfp4,
        "current_platform",
        SimpleNamespace(
            is_device_capability_family=lambda f: False,
            is_device_capability=lambda c: c == 110,
            is_rocm=lambda: False,
        ),
    )
    monkeypatch.setattr(
        onvfp4.OnlineMoEMethodBase, "__init__", lambda self, moe: setattr(self, "moe", moe)
    )
    method = onvfp4.Nvfp4OnlineMoEMethod(moe=SimpleNamespace())
    assert seen_calls == [None]
    assert method.nvfp4_backend == NvFp4MoeBackend.MARLIN
    assert method.per_token_activation is False

    # Non-SM100/SM110 (e.g. SM121) must still be rejected
    monkeypatch.setattr(
        onvfp4,
        "current_platform",
        SimpleNamespace(
            is_device_capability_family=lambda f: False,
            is_device_capability=lambda c: False,
            is_rocm=lambda: False,
        ),
    )
    with pytest.raises(ValueError, match="SM100/SM110"):
        onvfp4.Nvfp4OnlineMoEMethod(moe=SimpleNamespace())


def test_fa4_cmake_widens_fp8_gate():
    cmake = Path(__file__).resolve().parents[3] / "cmake/external_projects/vllm_flash_attn.cmake"
    if not cmake.exists():
        pytest.skip("Not running inside vLLM source checkout")
    txt = cmake.read_text()
    assert "assert arch // 10 in [10, 11] or native_fp8," in txt


# ---------------------------------------------------------------------------
# Live Thor SM110 GPU Fuzz Tests
# ---------------------------------------------------------------------------


@requires_thor
def test_fuzz_hc_kernels_sm110():
    import vllm._custom_ops  # noqa: F401
    from vllm.models.qwen4_exp.nvidia.ops.cute_dsl.hc_up_gate_mix_small_m import (
        hc_up_gate_mix_small_m,
    )

    # Load standalone SM110 HC library if running on a wheel built without sm_110 cubins
    so_path = "/home/max/runs/libqwen4_hc_sm110.so"
    if os.path.exists(so_path):
        ctypes.CDLL(so_path)
        hc_down_op = torch.ops._C_thor.qwen4_exp_hc_down_silu
        hc_up_op = torch.ops._C_thor.qwen4_exp_hc_up_gate_mix
    else:
        hc_down_op = torch.ops._C.qwen4_exp_hc_down_silu
        hc_up_op = torch.ops._C.qwen4_exp_hc_up_gate_mix

    gen = torch.Generator(device="cuda").manual_seed(20261229)
    HC = 4
    for H, R in [(2048, 256), (2560, 320)]:
        pad = 12 if R == 256 else 28
        w_down = torch.randn((R + HC + pad, HC * H), generator=gen, dtype=torch.bfloat16, device="cuda") * 0.02
        w_up = torch.randn((HC * H, R), generator=gen, dtype=torch.bfloat16, device="cuda") * 0.02

        for M in [1, 2, 3, 7, 16, 20, 31, 32, 33, 63, 64, 127, 256, 512, 1024]:
            scale = 0.5 if M % 2 == 0 else 1.5
            xn = torch.randn((M, HC * H), generator=gen, dtype=torch.bfloat16, device="cuda") * scale

            # Reference down + SiLU + inject
            acc_ref = xn.float() @ w_down[: R + HC].float().T
            lr_ref = F.silu(acc_ref[:, :R] / HC).to(torch.bfloat16)
            inj_ref = acc_ref[:, R : R + HC].to(torch.bfloat16)

            lr_out = torch.empty((M, R), dtype=torch.bfloat16, device="cuda")
            inj_out = torch.empty((M, HC), dtype=torch.bfloat16, device="cuda")
            hc_down_op(lr_out, inj_out, xn, w_down)
            assert not torch.isnan(lr_out).any() and not torch.isinf(lr_out).any()
            assert not torch.isnan(inj_out).any() and not torch.isinf(inj_out).any()
            assert F.cosine_similarity(lr_out.float().flatten(), lr_ref.float().flatten(), dim=0) > 0.9999
            assert F.cosine_similarity(inj_out.float().flatten(), inj_ref.float().flatten(), dim=0) > 0.9999

            # Reference up + gate mix
            gate_ref = torch.sigmoid(lr_ref.float() @ w_up.float().T)
            up_ref = (
                (gate_ref.view(M, HC, H) * xn.float().view(M, HC, H))
                .sum(dim=1)
                .div(HC)
                .to(torch.bfloat16)
            )
            up_tc = torch.empty((M, H), dtype=torch.bfloat16, device="cuda")
            hc_up_op(up_tc, lr_ref, xn, w_up)
            assert not torch.isnan(up_tc).any() and not torch.isinf(up_tc).any()
            assert F.cosine_similarity(up_tc.float().flatten(), up_ref.float().flatten(), dim=0) > 0.9999

            if M <= 32:
                up_sm = hc_up_gate_mix_small_m(lr_ref, xn, w_up)
                assert not torch.isnan(up_sm).any() and not torch.isinf(up_sm).any()
                assert F.cosine_similarity(up_sm.float().flatten(), up_ref.float().flatten(), dim=0) > 0.9999


@requires_thor
def test_fuzz_skinny_gemm_sm110():
    from vllm.models.qwen4_exp.nvidia.low_latency_gemm import (
        QWEN4_EXP_SM110_GEMM_PLANS,
        shape_dynamic_skinny_gemm,
    )

    assert shape_dynamic_skinny_gemm.is_available()
    gen = torch.Generator(device="cuda").manual_seed(1337)
    for (n, k), m_map in QWEN4_EXP_SM110_GEMM_PLANS.items():
        w = torch.randn((n, k), generator=gen, dtype=torch.bfloat16, device="cuda") * 0.03
        for m, cfg in m_map.items():
            for scale in (0.1, 1.0, 4.0):
                x = torch.randn((m, k), generator=gen, dtype=torch.bfloat16, device="cuda") * scale
                ref = F.linear(x, w)
                out = shape_dynamic_skinny_gemm(x, w, cfg)
                assert not torch.isnan(out).any() and not torch.isinf(out).any()
                cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
                assert cos > 0.9998, f"Skinny GEMM mismatch for ({n},{k}) M={m} scale={scale}: cos={cos}"


@requires_thor
def test_fuzz_fa4_fp8_sm110():
    import vllm.vllm_flash_attn.cute.interface as fa4

    gen = torch.Generator(device="cuda").manual_seed(9001)
    for head_dim in (128, 256):
        for seq_len in (64, 257, 1024):
            for causal in (True, False):
                b, h, hkv = 1, 16, 2
                q = torch.randn((b, seq_len, h, head_dim), generator=gen, dtype=torch.bfloat16, device="cuda") * 0.4
                k = torch.randn((b, seq_len, hkv, head_dim), generator=gen, dtype=torch.bfloat16, device="cuda") * 0.4
                v = torch.randn((b, seq_len, hkv, head_dim), generator=gen, dtype=torch.bfloat16, device="cuda") * 0.4

                q_r = q.float().transpose(1, 2)
                k_r = k.float().transpose(1, 2).repeat_interleave(h // hkv, dim=1)
                v_r = v.float().transpose(1, 2).repeat_interleave(h // hkv, dim=1)
                ref = F.scaled_dot_product_attention(q_r, k_r, v_r, is_causal=causal).transpose(1, 2)

                desc = torch.full((b, hkv), 1.0, dtype=torch.float32, device="cuda")
                out_fp8 = fa4._flash_attn_fwd(
                    q.to(torch.float8_e4m3fn),
                    k.to(torch.float8_e4m3fn),
                    v.to(torch.float8_e4m3fn),
                    causal=causal,
                    q_descale=desc,
                    k_descale=desc,
                    v_descale=desc,
                )[0]
                assert not torch.isnan(out_fp8).any() and not torch.isinf(out_fp8).any()
                cos = F.cosine_similarity(out_fp8.float().flatten(), ref.flatten(), dim=0).item()
                assert cos > 0.998, f"FA4 FP8 mismatch D={head_dim} S={seq_len} causal={causal}: cos={cos}"
