# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit and SM110 GPU fuzz tests for Jetson AGX Thor (SM110) optimizations."""

from __future__ import annotations

import dataclasses
import subprocess
import sys
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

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
# CPU Unit Tests (architecture isolation & contract tests)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "is_cuda, cap, expected",
    [
        (True, (8, 0), False),
        (True, (8, 9), False),
        (True, (9, 0), False),
        (True, (10, 0), True),
        (True, (10, 3), True),
        (True, (11, 0), True),
        (True, (11, 1), False),
        (True, (12, 0), False),
        (True, (12, 1), False),
        # ROCm gfx1100/1101/1102 also reports capability (11, 0) — must stay False
        (False, (11, 0), False),
        (False, (10, 0), False),
    ],
)
def test_hc_tcgen05_arch_gate(monkeypatch, is_cuda, cap, expected):
    from vllm.models.qwen4_exp.nvidia.ops import hc

    plat = _fake_platform(is_cuda=is_cuda, cap=cap, is_rocm=not is_cuda)
    monkeypatch.setattr(hc, "current_platform", plat)
    assert hc._is_tcgen05_arch() is expected
    assert hc.is_cuda_sm110() is (is_cuda and cap == (11, 0))


def test_sm110_hc_thresholds_and_gemm_plans():
    from vllm.models.qwen4_exp.nvidia.low_latency_gemm import (
        QWEN4_EXP_GEMM_PLANS_BY_CAPABILITY,
        QWEN4_EXP_SM110_GEMM_PLANS,
        SkinnyGemmConfig,
    )
    from vllm.models.qwen4_exp.nvidia.ops.hc import (
        SM100_DOWN_MIN_M,
        SM110_CUTEDSL_DOWN_MAX_M,
        SM110_DOWN_MIN_M,
    )

    assert SM110_CUTEDSL_DOWN_MAX_M == 16
    assert set(SM110_DOWN_MIN_M.keys()) == set(SM100_DOWN_MIN_M.keys())
    assert all(v >= 256 for v in SM110_DOWN_MIN_M.values())
    assert QWEN4_EXP_GEMM_PLANS_BY_CAPABILITY[(11, 0)] is QWEN4_EXP_SM110_GEMM_PLANS
    assert len(QWEN4_EXP_SM110_GEMM_PLANS) >= 17
    for (n, k), m_map in QWEN4_EXP_SM110_GEMM_PLANS.items():
        assert n > 0 and k > 0 and k % 16 == 0
        for m, cfg in m_map.items():
            assert isinstance(cfg, SkinnyGemmConfig)
            assert cfg.num_rows == m
            assert cfg.block_size % 32 == 0
            assert k % (cfg.block_size * cfg.vector_width) == 0
            assert n % cfg.outputs_per_block == 0


def test_rust_frontend_default_on_thor_only(monkeypatch):
    from vllm import platforms
    from vllm.entrypoints.launchers import frontend_selection as fs
    from vllm.platforms.cuda import NvmlCudaPlatform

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

    class _FakeNvmlThor(NvmlCudaPlatform):
        @classmethod
        def is_cuda(cls) -> bool:
            return True

        @classmethod
        def is_device_capability(cls, capability, device_id=0) -> bool:
            return capability == 110

    class _FakeNvmlHopper(NvmlCudaPlatform):
        @classmethod
        def is_cuda(cls) -> bool:
            return True

        @classmethod
        def is_device_capability(cls, capability, device_id=0) -> bool:
            return False

    monkeypatch.setattr(platforms, "current_platform", _FakeNvmlThor())
    assert fs._is_thor_sm110() is True
    assert fs.outside_rollout_scope(args, facts) is None

    monkeypatch.setattr(platforms, "current_platform", _FakeNvmlHopper())
    assert fs._is_thor_sm110() is False
    assert fs.outside_rollout_scope(args, facts) == "multimodal"

    # ROCm gfx1100 reports capability (11, 0) but is_cuda() is False
    monkeypatch.setattr(
        platforms,
        "current_platform",
        _fake_platform(is_cuda=False, cap=(11, 0), is_rocm=True),
    )
    assert fs._is_thor_sm110() is False
    assert fs.outside_rollout_scope(args, facts) == "multimodal"


def test_frontend_selection_does_not_initialize_cuda_in_fresh_process():
    """Verify _is_thor_sm110() never triggers torch.cuda._lazy_init()."""
    code = (
        "import torch\n"
        "from vllm.entrypoints.launchers import frontend_selection as fs\n"
        "assert not torch.cuda.is_initialized()\n"
        "_ = fs._is_thor_sm110()\n"
        "assert not torch.cuda.is_initialized(), 'CUDA was initialized!'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize("cap", [(8, 0), (8, 9), (9, 0), (10, 0), (12, 0)])
def test_mtp_override_strictly_noop_on_non_thor_gpus(monkeypatch, cap):
    from vllm.models.qwen4_exp.nvidia import mtp

    fake_ckpt_qc = SimpleNamespace(
        exclude_modules=["lm_head", "mtp*"],
        ignored_layers=None,
        quantized_layers={},
        get_name=lambda: "modelopt_mixed",
    )
    monkeypatch.setattr(mtp, "current_platform", _fake_platform(is_cuda=True, cap=cap))
    monkeypatch.setattr(mtp, "get_draft_quant_config", lambda vc: fake_ckpt_qc)
    monkeypatch.setattr(mtp, "configure_quant_config", lambda qc, cls: None)

    @dataclass
    class FakeVllmConfig:
        model_config: object
        speculative_config: object
        quant_config: object = None

    vc = FakeVllmConfig(
        model_config=SimpleNamespace(),
        speculative_config=SimpleNamespace(
            draft_model_config=SimpleNamespace(model="dummy"),
            quantization="nvfp4_per_token",
        ),
    )
    out = mtp._make_draft_vllm_config(vc, mtp_start_layer_idx=40, num_mtp_layers=1)
    assert out.quant_config is fake_ckpt_qc


def test_mtp_online_draft_quantization_override_and_partial_exclusion(monkeypatch):
    from vllm.model_executor.layers.quantization.online.base import (
        OnlineQuantizationConfig,
    )
    from vllm.models.qwen4_exp.nvidia import mtp

    monkeypatch.setattr(
        mtp, "current_platform", _fake_platform(is_cuda=True, cap=(11, 0))
    )
    monkeypatch.setattr(mtp, "configure_quant_config", lambda qc, cls: None)

    @dataclass
    class FakeVllmConfig:
        model_config: object
        speculative_config: object
        quant_config: object = None

    draft_mc = SimpleNamespace(model="dummy")

    # Whole-MTP exclusion on Thor -> applies validated online scheme
    whole_excl_qc = SimpleNamespace(
        exclude_modules=["lm_head", "mtp*"],
        ignored_layers=None,
        quantized_layers={"model.layers.0.mlp.experts": {"quant_algo": "NVFP4"}},
        get_name=lambda: "modelopt_mixed",
    )
    monkeypatch.setattr(mtp, "get_draft_quant_config", lambda vc: whole_excl_qc)
    vc = FakeVllmConfig(
        model_config=SimpleNamespace(),
        speculative_config=SimpleNamespace(
            draft_model_config=draft_mc, quantization="nvfp4_per_token"
        ),
    )
    out = mtp._make_draft_vllm_config(vc, mtp_start_layer_idx=40, num_mtp_layers=1)
    assert isinstance(out.quant_config, OnlineQuantizationConfig)
    assert "*hyper_connection*" in out.quant_config.ignored_layers
    assert "*mlp.gate" in out.quant_config.ignored_layers
    assert "lm_head" in out.quant_config.ignored_layers

    # Partial exclusion (e.g. only mtp.layers.0.mlp.gate) with serialized
    # MTP experts MUST NOT discard checkpoint quantization metadata
    partial_excl_qc = SimpleNamespace(
        exclude_modules=["mtp.layers.0.mlp.gate"],
        ignored_layers=None,
        quantized_layers={"mtp.layers.0.mlp.experts": {"quant_algo": "NVFP4"}},
        get_name=lambda: "modelopt_mixed",
    )
    monkeypatch.setattr(mtp, "get_draft_quant_config", lambda vc: partial_excl_qc)
    out_partial = mtp._make_draft_vllm_config(
        vc, mtp_start_layer_idx=40, num_mtp_layers=1
    )
    assert out_partial.quant_config is partial_excl_qc

    # When speculative_config.quantization is None, keep checkpoint config
    monkeypatch.setattr(mtp, "get_draft_quant_config", lambda vc: whole_excl_qc)
    vc_none = FakeVllmConfig(
        model_config=SimpleNamespace(),
        speculative_config=SimpleNamespace(
            draft_model_config=draft_mc, quantization=None
        ),
    )
    out_none = mtp._make_draft_vllm_config(
        vc_none, mtp_start_layer_idx=40, num_mtp_layers=1
    )
    assert out_none.quant_config is whole_excl_qc


def test_online_nvfp4_moe_sm110_and_rocm_gfx1100_isolation(monkeypatch):
    from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import NvFp4MoeBackend
    from vllm.model_executor.layers.quantization.online import nvfp4 as onvfp4
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kNvfp4DynamicToken,
    )

    seen_calls = []

    def fake_select(config, weight_key, activation_key):
        seen_calls.append(activation_key)
        return NvFp4MoeBackend.MARLIN, object

    monkeypatch.setattr(onvfp4, "select_nvfp4_moe_backend", fake_select)
    monkeypatch.setattr(
        onvfp4.OnlineMoEMethodBase,
        "__init__",
        lambda self, moe: setattr(self, "moe", moe),
    )

    # 1. CUDA SM110 (Thor) -> weight-only activation_key=None
    monkeypatch.setattr(
        onvfp4,
        "current_platform",
        _fake_platform(is_cuda=True, cap=(11, 0), is_rocm=False),
    )
    assert onvfp4.Nvfp4OnlineMoEMethod.default_activation_quant_key() is None
    method = onvfp4.Nvfp4OnlineMoEMethod(moe=SimpleNamespace())
    assert seen_calls == [None]
    assert method.per_token_activation is False

    # 2. ROCm gfx1100 ALSO reports (11, 0) -> MUST keep kNvfp4DynamicToken!
    seen_calls.clear()
    monkeypatch.setattr(
        onvfp4,
        "current_platform",
        _fake_platform(is_cuda=False, cap=(11, 0), is_rocm=True),
    )
    assert (
        onvfp4.Nvfp4OnlineMoEMethod.default_activation_quant_key() == kNvfp4DynamicToken
    )
    method_rocm = onvfp4.Nvfp4OnlineMoEMethod(moe=SimpleNamespace())
    assert seen_calls == [kNvfp4DynamicToken]
    assert method_rocm.per_token_activation is True

    # 3. Direct reload mode resolves matching None activation on CUDA SM110
    # and constructs ModelOptNvFp4FusedMoE with W4A16_NVFP4 (use_a16=True)
    from vllm.config.quantization import _ONLINE_SHORTHANDS
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.model_executor.layers.quantization import modelopt
    from vllm.model_executor.layers.quantization.online import (
        base as obase,
    )
    from vllm.model_executor.layers.quantization.online import (
        loading as oloading,
    )

    monkeypatch.setattr(
        onvfp4,
        "current_platform",
        _fake_platform(is_cuda=True, cap=(11, 0), is_rocm=False),
    )
    cfg = obase.OnlineQuantizationConfig(_ONLINE_SHORTHANDS["nvfp4_per_token"])
    resolved = cfg.resolve_quant_method_cls(RoutedExperts, "model.layers.0.mlp.experts")
    assert resolved is not None
    _, _, _, qspec, qcls = resolved
    assert qcls is onvfp4.Nvfp4OnlineMoEMethod
    assert qspec.activation is None
    assert obase._default_activation_quant_key(qcls) is None

    direct_seen = []

    def fake_modelopt_select(config, weight_key, activation_key):
        direct_seen.append(activation_key)
        return NvFp4MoeBackend.MARLIN, object

    monkeypatch.setattr(modelopt, "select_nvfp4_moe_backend", fake_modelopt_select)
    monkeypatch.setattr(
        modelopt, "is_global_sf_supported_for_nvfp4_backend", lambda b: False
    )
    monkeypatch.setattr(
        modelopt.FusedMoEMethodBase,
        "__init__",
        lambda self, moe: setattr(self, "moe", moe),
    )
    fake_layer = RoutedExperts.__new__(RoutedExperts)
    fake_layer.moe_config = SimpleNamespace()
    direct_method = oloading.checkpoint_method(
        fake_layer, qspec, obase._default_activation_quant_key(qcls)
    )
    assert direct_method is not None
    assert direct_method.use_a16 is True
    assert direct_method.quant_config.quant_method == "W4A16_NVFP4"
    assert direct_seen == [None]

    # 4. Non-SM100/SM110 CUDA (e.g. SM121 / SM90) -> still rejected
    monkeypatch.setattr(
        onvfp4,
        "current_platform",
        _fake_platform(is_cuda=True, cap=(12, 1), is_rocm=False),
    )
    with pytest.raises(ValueError, match="SM100/SM110"):
        onvfp4.Nvfp4OnlineMoEMethod(moe=SimpleNamespace())


def test_fa4_fp8_kv_gate_sm110_and_non_thor(monkeypatch):
    from vllm.v1.attention.backends import fa_utils

    monkeypatch.setattr(fa_utils, "get_flash_attn_version", lambda **kw: 4)

    monkeypatch.setattr(
        fa_utils, "current_platform", _fake_platform(is_cuda=True, cap=(11, 0))
    )
    assert fa_utils.flash_attn_supports_kv_cache_dtype("fp8") is True

    # ROCm gfx1100 reporting (11, 0) must stay False
    monkeypatch.setattr(
        fa_utils,
        "current_platform",
        _fake_platform(is_cuda=False, cap=(11, 0), is_rocm=True),
    )
    assert fa_utils.flash_attn_supports_kv_cache_dtype("fp8") is False

    # SM120 must stay False
    monkeypatch.setattr(
        fa_utils, "current_platform", _fake_platform(is_cuda=True, cap=(12, 0))
    )
    assert fa_utils.flash_attn_supports_kv_cache_dtype("fp8") is False


# ---------------------------------------------------------------------------
# Live Thor SM110 GPU Fuzz Tests
# ---------------------------------------------------------------------------


def _assert_numerics(
    out: torch.Tensor,
    ref: torch.Tensor,
    *,
    atol: float,
    rtol: float,
    min_cos: float,
    max_row_rel: float,
    label: str,
) -> None:
    assert torch.isfinite(out).all(), f"{label}: non-finite values"
    o_f = out.float()
    r_f = ref.float()
    cos = F.cosine_similarity(o_f.reshape(-1), r_f.reshape(-1), dim=0).item()
    assert cos >= min_cos, f"{label}: cosine {cos:.6f} < {min_cos}"
    torch.testing.assert_close(o_f, r_f, atol=atol, rtol=rtol)
    # Per-row relative error catches uniform scaling / single-row corruption
    if o_f.ndim >= 2:
        o_2d = o_f.reshape(o_f.shape[0], -1)
        r_2d = r_f.reshape(r_f.shape[0], -1)
        row_err = (o_2d - r_2d).norm(dim=-1) / r_2d.norm(dim=-1).clamp(min=1e-4)
        worst = row_err.max().item()
        assert worst <= max_row_rel, (
            f"{label}: worst per-row rel err {worst:.5f} > {max_row_rel}"
        )


@requires_thor
def test_fuzz_hc_kernels_sm110():
    import vllm._custom_ops  # noqa: F401
    from vllm.models.qwen4_exp.nvidia.ops.cute_dsl.hc_down_silu import hc_down_silu
    from vllm.models.qwen4_exp.nvidia.ops.cute_dsl.hc_up_gate_mix_small_m import (
        hc_up_gate_mix_small_m,
    )

    torch.manual_seed(42)
    h, hc_count, rank = 2048, 4, 256
    hd = h * hc_count

    # 1. CuTe small-M up+gate+mix and down+silu across Thor dispatch boundaries
    for m in (1, 2, 4, 8, 16, 32):
        xn = torch.randn(m, hd, device="cuda", dtype=torch.bfloat16) * 0.5
        lowrank = torch.randn(m, rank, device="cuda", dtype=torch.bfloat16) * 0.5
        w_up = torch.randn(hd, rank, device="cuda", dtype=torch.bfloat16) * 0.05

        out = hc_up_gate_mix_small_m(lowrank, xn, w_up)
        gate = F.linear(lowrank, w_up)
        ref = (
            (xn.float() * torch.sigmoid(gate.float()))
            .view(m, hc_count, h)
            .mean(dim=1)
            .to(torch.bfloat16)
        )
        _assert_numerics(
            out,
            ref,
            atol=0.05,
            rtol=0.05,
            min_cos=0.9999,
            max_row_rel=0.02,
            label=f"hc_up_gate_mix_small_m M={m}",
        )

    for m in (1, 2, 4, 6, 8, 16):
        xn = torch.randn(m, hd, device="cuda", dtype=torch.bfloat16) * 0.5
        w_down = (
            torch.randn(rank + hc_count, hd, device="cuda", dtype=torch.bfloat16) * 0.02
        )
        lr, inj = hc_down_silu(xn, w_down, rank, hc_count)
        full = F.linear(xn, w_down)
        ref_lr = F.silu(full[:, :rank].float() * (1.0 / hc_count)).to(torch.bfloat16)
        ref_inj = full[:, rank : rank + hc_count]
        _assert_numerics(
            lr,
            ref_lr,
            atol=0.05,
            rtol=0.05,
            min_cos=0.9999,
            max_row_rel=0.03,
            label=f"hc_down_silu M={m}",
        )
        _assert_numerics(
            inj,
            ref_inj,
            atol=0.05,
            rtol=0.05,
            min_cos=0.9999,
            max_row_rel=0.03,
            label=f"hc_down_silu inj M={m}",
        )

    # 2. Shipped _C tcgen05 kernels across M=512..2048 (incl. 1600 2-CTA boundary)
    if not (
        hasattr(torch.ops._C, "qwen4_exp_hc_down_silu")
        and hasattr(torch.ops._C, "qwen4_exp_hc_up_gate_mix")
    ):
        return

    w_down = (
        torch.randn(rank + hc_count, hd, device="cuda", dtype=torch.bfloat16) * 0.02
    )
    w_up = torch.randn(hd, rank, device="cuda", dtype=torch.bfloat16) * 0.05
    for m in (33, 511, 512, 1599, 1600, 1601, 2048):
        xn = torch.randn(m, hd, device="cuda", dtype=torch.bfloat16) * 0.5
        lr = torch.empty(m, rank, device="cuda", dtype=torch.bfloat16)
        inj = torch.empty(m, hc_count, device="cuda", dtype=torch.bfloat16)
        try:
            torch.ops._C.qwen4_exp_hc_down_silu(lr, inj, xn, w_down)
        except RuntimeError as exc:
            if "no kernel image" in str(exc).lower() or "sm_110" in str(exc).lower():
                pytest.skip(f"vllm._C was built without SM110 HC cubins: {exc}")
            raise
        full = F.linear(xn, w_down)
        ref_lr = F.silu(full[:, :rank].float() * (1.0 / hc_count)).to(torch.bfloat16)
        ref_inj = full[:, rank : rank + hc_count]
        _assert_numerics(
            lr,
            ref_lr,
            atol=0.05,
            rtol=0.05,
            min_cos=0.9999,
            max_row_rel=0.03,
            label=f"_C.hc_down_silu M={m}",
        )
        _assert_numerics(
            inj,
            ref_inj,
            atol=0.05,
            rtol=0.05,
            min_cos=0.9999,
            max_row_rel=0.03,
            label=f"_C.hc_down_silu inj M={m}",
        )

        out = torch.empty(m, h, device="cuda", dtype=torch.bfloat16)
        torch.ops._C.qwen4_exp_hc_up_gate_mix(out, lr, xn, w_up)
        gate = F.linear(lr, w_up)
        ref_out = (
            (xn.float() * torch.sigmoid(gate.float()))
            .view(m, hc_count, h)
            .mean(dim=1)
            .to(torch.bfloat16)
        )
        _assert_numerics(
            out,
            ref_out,
            atol=0.05,
            rtol=0.05,
            min_cos=0.9999,
            max_row_rel=0.02,
            label=f"_C.hc_up_gate_mix M={m}",
        )


@requires_thor
def test_fuzz_skinny_gemm_sm110():
    from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import (
        shape_dynamic_skinny_gemm,
    )
    from vllm.models.qwen4_exp.nvidia.low_latency_gemm import (
        QWEN4_EXP_SM110_GEMM_PLANS,
    )

    torch.manual_seed(123)
    for (n, k), m_map in QWEN4_EXP_SM110_GEMM_PLANS.items():
        w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.05
        for m, cfg in m_map.items():
            x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 0.5
            out = shape_dynamic_skinny_gemm(x, w, cfg)
            ref = F.linear(x, w)
            _assert_numerics(
                out,
                ref,
                atol=0.05,
                rtol=0.05,
                min_cos=0.9999,
                max_row_rel=0.02,
                label=f"skinny_gemm ({m},{n},{k})",
            )


@requires_thor
def test_fuzz_fa4_fp8_sm110():
    """Fuzz FA4 CuTe FP8 forward on SM110 including non-unit descale tensors."""
    try:
        from vllm.vllm_flash_attn.cute import interface as fa4
    except ImportError:
        pytest.skip("FA4 CuTe DSL not installed")

    torch.manual_seed(99)
    for seqlen, d, (dq, dk, dv) in (
        (256, 128, (0.35, 1.40, 0.75)),
        (1024, 128, (1.25, 0.50, 1.80)),
        (512, 256, (0.60, 0.80, 1.15)),
    ):
        q = (torch.randn(1, seqlen, 8, d, device="cuda") * 0.5).to(torch.float8_e4m3fn)
        k = (torch.randn(1, seqlen, 2, d, device="cuda") * 0.5).to(torch.float8_e4m3fn)
        v = (torch.randn(1, seqlen, 2, d, device="cuda") * 0.5).to(torch.float8_e4m3fn)
        q_descale = torch.full((1, 2), dq, device="cuda", dtype=torch.float32)
        k_descale = torch.full((1, 2), dk, device="cuda", dtype=torch.float32)
        v_descale = torch.full((1, 2), dv, device="cuda", dtype=torch.float32)
        try:
            out = fa4._flash_attn_fwd(
                q,
                k,
                v,
                q_descale=q_descale,
                k_descale=k_descale,
                v_descale=v_descale,
                causal=True,
            )[0]
        except AssertionError as exc:
            msg = str(exc)
            if "FP8" in msg or "SM100" in msg or "arch" in msg:
                pytest.skip(f"Installed FA4 wheel lacks SM110 FP8 gate: {exc}")
            raise

        qf = (q.float() * dq).transpose(1, 2)
        kf = (k.float() * dk).transpose(1, 2).repeat_interleave(4, dim=1)
        vf = (v.float() * dv).transpose(1, 2).repeat_interleave(4, dim=1)
        ref = F.scaled_dot_product_attention(qf, kf, vf, is_causal=True).transpose(1, 2)
        _assert_numerics(
            out,
            ref,
            atol=0.15,
            rtol=0.10,
            min_cos=0.995,
            max_row_rel=0.08,
            label=f"FA4 FP8 S={seqlen} D={d}",
        )


# ---------------------------------------------------------------------------
# Push-160tps Feature Unit Tests (NVFP4 W4A4, Trimmed Draft LM Head,
# Draft Early Exit Threshold, Opt-in HC Quantization, MTP Dense W4A4)
# ---------------------------------------------------------------------------


def test_nvfp4_w4a4_shorthand_and_cutlass_gate(monkeypatch):
    from vllm.config.quantization import (
        _ONLINE_SHORTHANDS,
        QUANT_KEY_NAMES,
        QuantizationConfigArgs,
    )
    from vllm.model_executor.layers.quantization import (
        QUANTIZATION_METHODS,
        get_quantization_config,
    )
    from vllm.model_executor.layers.quantization.online import nvfp4 as onvfp4
    from vllm.model_executor.layers.quantization.online.base import (
        OnlineQuantizationConfig,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kNvfp4Dynamic,
        kNvfp4Static,
    )

    assert "nvfp4_w4a4" in QUANTIZATION_METHODS
    assert get_quantization_config("nvfp4_w4a4") is OnlineQuantizationConfig
    assert QUANT_KEY_NAMES["nvfp4_dynamic"] == kNvfp4Dynamic
    w4a4 = _ONLINE_SHORTHANDS["nvfp4_w4a4"]
    assert w4a4.linear is not None
    assert w4a4.linear.weight == kNvfp4Static
    assert w4a4.linear.activation == kNvfp4Dynamic
    assert w4a4.moe is None

    w4a16 = _ONLINE_SHORTHANDS["nvfp4_weight_only"]
    assert w4a16.linear is not None
    assert w4a16.linear.weight == kNvfp4Static
    assert w4a16.linear.activation is None

    # draft_lm_head shorthand coercion accepts nvfp4_w4a4
    draft_args = QuantizationConfigArgs(draft_lm_head="nvfp4_w4a4")
    assert draft_args.draft_lm_head is not None
    assert draft_args.draft_lm_head.weight == kNvfp4Static
    assert draft_args.draft_lm_head.activation == kNvfp4Dynamic

    monkeypatch.setattr(onvfp4.OnlineLinearBase, "__init__", lambda self: None)

    # Non-Thor CUDA (SM100, SM120) and ROCm gfx1100 must reject nvfp4_w4a4
    monkeypatch.setattr(onvfp4, "cutlass_fp4_supported", lambda: True)
    for is_cuda, cap in ((True, (10, 0)), (True, (12, 0)), (False, (11, 0))):
        monkeypatch.setattr(
            onvfp4,
            "current_platform",
            _fake_platform(is_cuda=is_cuda, cap=cap, is_rocm=not is_cuda),
        )
        with pytest.raises(ValueError, match="SM110"):
            onvfp4.Nvfp4WeightOnlyOnlineLinearMethod(activation_quant_key=kNvfp4Dynamic)

    # SM110 without CUTLASS FP4 kernels also rejects nvfp4_w4a4
    monkeypatch.setattr(
        onvfp4,
        "current_platform",
        _fake_platform(is_cuda=True, cap=(11, 0), is_rocm=False),
    )
    monkeypatch.setattr(onvfp4, "cutlass_fp4_supported", lambda: False)
    with pytest.raises(ValueError, match="CUTLASS FP4"):
        onvfp4.Nvfp4WeightOnlyOnlineLinearMethod(activation_quant_key=kNvfp4Dynamic)
    # Weight-only path stays unaffected when CUTLASS FP4 is unavailable
    wo = onvfp4.Nvfp4WeightOnlyOnlineLinearMethod(activation_quant_key=None)
    assert wo.activation_quant_key is None


def test_mtp_sm110_dense_linear_quantization_uses_w4a4_when_supported(
    monkeypatch,
):
    from vllm.model_executor.layers.quantization.online.base import (
        OnlineQuantizationConfig,
    )
    from vllm.model_executor.layers.quantization.utils import nvfp4_utils
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kNvfp4Dynamic,
        kNvfp4Static,
    )
    from vllm.models.qwen4_exp.nvidia import mtp

    monkeypatch.setattr(mtp, "configure_quant_config", lambda qc, cls: None)

    @dataclass
    class FakeVllmConfig:
        model_config: object
        speculative_config: object
        quant_config: object = None

    whole_excl_qc = SimpleNamespace(
        exclude_modules=["lm_head", "mtp*"],
        ignored_layers=None,
        quantized_layers={"model.layers.0.mlp.experts": {"quant_algo": "NVFP4"}},
        get_name=lambda: "modelopt_mixed",
    )
    monkeypatch.setattr(mtp, "get_draft_quant_config", lambda vc: whole_excl_qc)

    vc = FakeVllmConfig(
        model_config=SimpleNamespace(),
        speculative_config=SimpleNamespace(
            draft_model_config=SimpleNamespace(model="dummy"),
            quantization="nvfp4_per_token",
        ),
    )

    # Thor SM110 with CUTLASS FP4 -> MTP dense linears use nvfp4_w4a4
    monkeypatch.setattr(
        mtp, "current_platform", _fake_platform(is_cuda=True, cap=(11, 0))
    )
    monkeypatch.setattr(nvfp4_utils, "cutlass_fp4_supported", lambda: True)
    out_w4a4 = mtp._make_draft_vllm_config(vc, mtp_start_layer_idx=40, num_mtp_layers=1)
    assert isinstance(out_w4a4.quant_config, OnlineQuantizationConfig)
    assert out_w4a4.quant_config.args.linear is not None
    assert out_w4a4.quant_config.args.linear.weight == kNvfp4Static
    assert out_w4a4.quant_config.args.linear.activation == kNvfp4Dynamic

    # Fallback when CUTLASS FP4 is unavailable -> nvfp4_weight_only
    monkeypatch.setattr(nvfp4_utils, "cutlass_fp4_supported", lambda: False)
    out_wo = mtp._make_draft_vllm_config(vc, mtp_start_layer_idx=40, num_mtp_layers=1)
    assert isinstance(out_wo.quant_config, OnlineQuantizationConfig)
    assert out_wo.quant_config.args.linear is not None
    assert out_wo.quant_config.args.linear.activation is None

    # ROCm gfx1100 reports (11, 0) but is_cuda() is False -> strictly no-op
    monkeypatch.setattr(
        mtp,
        "current_platform",
        _fake_platform(is_cuda=False, cap=(11, 0), is_rocm=True),
    )
    out_rocm = mtp._make_draft_vllm_config(vc, mtp_start_layer_idx=40, num_mtp_layers=1)
    assert out_rocm.quant_config is whole_excl_qc


def test_build_draft_vocab_indices_and_lm_head_sm110_isolation(monkeypatch):
    from vllm import platforms
    from vllm.model_executor.layers.quantization.online.lm_head import (
        _dequantize_fp8_per_channel_lm_head,
        _slice_nvfp4_w4a4_lm_head,
        build_draft_vocab_indices,
    )

    # Exact cardinality, sorted order, and high special token retention
    specials = [0, 1, 248044, 248045, 248076, 999999, -1]
    idx = build_draft_vocab_indices(
        org_vocab_size=248320,
        draft_vocab_size=65536,
        special_token_ids=specials,
    )
    assert idx.shape == (65536,)
    assert idx.dtype == torch.int64
    idx_list = idx.tolist()
    assert idx_list == sorted(set(idx_list))
    for tid in (0, 1, 248044, 248045, 248076):
        assert tid in idx_list
    assert 999999 not in idx_list

    with pytest.raises(ValueError, match="draft_vocab_size"):
        build_draft_vocab_indices(248320, 0)
    with pytest.raises(ValueError, match="draft_vocab_size"):
        build_draft_vocab_indices(248320, 300000)
    with pytest.raises(ValueError, match="special tokens"):
        build_draft_vocab_indices(1024, 64, special_token_ids=range(100))

    # Both SM110 lm_head helpers must return None on non-SM110 and ROCm gfx1100
    dummy_head = SimpleNamespace(
        bias=None,
        weight=torch.empty(64, 64, dtype=torch.float8_e4m3fn),
        weight_scale=torch.ones(64, 1),
        quant_method=object(),
        tp_size=1,
    )
    for is_cuda, cap in ((True, (9, 0)), (True, (10, 0)), (False, (11, 0))):
        monkeypatch.setattr(
            platforms,
            "current_platform",
            _fake_platform(is_cuda=is_cuda, cap=cap, is_rocm=not is_cuda),
        )
        assert _dequantize_fp8_per_channel_lm_head(dummy_head) is None
        assert _slice_nvfp4_w4a4_lm_head(dummy_head, None, idx) is None


def test_hc_explicit_target_quant_config_opt_in_isolation(monkeypatch):
    from vllm.config.quantization import QuantizationConfigArgs
    from vllm.model_executor.layers.quantization.online.base import (
        OnlineQuantizationConfig,
    )
    from vllm.models.qwen4_exp.nvidia import hyperconnection as nvhc
    from vllm.models.qwen4_exp.nvidia.ops import hc as hc_ops

    attn_up = "model.layers.0.attn_hyper_connection.input_mix_weight_up"
    attn_down = (
        "model.layers.0.attn_hyper_connection.input_mix_weight_down_block_inject"
    )
    mlp_up = "model.layers.0.mlp_hyper_connection.input_mix_weight_up"
    packed = {
        "input_mix_weight_down_block_inject": [
            "input_mix_weight_down",
            "block_inject_weight",
            "_input_mix_padding",
        ]
    }

    hc_targets = OnlineQuantizationConfig(
        QuantizationConfigArgs(targets={"*hyper_connection*": "nvfp4_w4a4"})
    )
    hc_targets.packed_modules_mapping = packed
    up_targets = OnlineQuantizationConfig(
        QuantizationConfigArgs(targets={"*input_mix_weight_up*": "nvfp4_w4a4"})
    )
    up_targets.packed_modules_mapping = packed

    # On non-Thor CUDA and ROCm gfx1100, always returns None
    for is_cuda, cap in ((True, (9, 0)), (True, (10, 0)), (False, (11, 0))):
        monkeypatch.setattr(
            hc_ops,
            "current_platform",
            _fake_platform(is_cuda=is_cuda, cap=cap, is_rocm=not is_cuda),
        )
        assert nvhc._hc_explicit_target_quant_config(hc_targets, attn_up) is None
        assert nvhc._hc_explicit_target_quant_config(up_targets, attn_up) is None

    # On CUDA SM110, strictly opt-in per projection via explicit HC patterns
    monkeypatch.setattr(
        hc_ops,
        "current_platform",
        _fake_platform(is_cuda=True, cap=(11, 0), is_rocm=False),
    )
    assert nvhc._hc_explicit_target_quant_config(None, attn_up) is None

    broad = OnlineQuantizationConfig(QuantizationConfigArgs(linear="nvfp4_w4a4"))
    assert nvhc._hc_explicit_target_quant_config(broad, attn_up) is None

    other_targets = OnlineQuantizationConfig(
        QuantizationConfigArgs(targets={"*self_attn*": "nvfp4_w4a4"})
    )
    assert nvhc._hc_explicit_target_quant_config(other_targets, attn_up) is None

    assert nvhc._hc_explicit_target_quant_config(hc_targets, attn_up) is hc_targets
    assert nvhc._hc_explicit_target_quant_config(hc_targets, attn_down) is hc_targets
    assert nvhc._hc_explicit_target_quant_config(up_targets, attn_up) is up_targets
    assert nvhc._hc_explicit_target_quant_config(up_targets, attn_down) is None

    # Mixed narrow HC target + broad non-HC pattern (*attn*) must NOT opt
    # attn_hyper_connection projections into quantization.
    mixed_targets = OnlineQuantizationConfig(
        QuantizationConfigArgs(
            targets={
                "*mlp_hyper_connection.input_mix_weight_up": "nvfp4_w4a4",
                "*attn*": "fp8_per_channel",
            }
        )
    )
    mixed_targets.packed_modules_mapping = packed
    assert nvhc._hc_explicit_target_quant_config(mixed_targets, mlp_up) is mixed_targets
    assert nvhc._hc_explicit_target_quant_config(mixed_targets, attn_up) is None
    assert nvhc._hc_explicit_target_quant_config(mixed_targets, attn_down) is None

    # Explicit non-regex glob + unrelated `re:` target (including POSIX classes)
    # opts in ONLY the explicitly targeted MLP HC projection; all `re:` targets
    # keep HC projections in BF16.
    mixed_glob_and_regex = OnlineQuantizationConfig(
        QuantizationConfigArgs(
            targets={
                "*mlp_hyper_connection.input_mix_weight_up": "nvfp4_w4a4",
                r"re:model\.layers\.[[:digit:]]+\.attn.*": "fp8_per_channel",
            }
        )
    )
    mixed_glob_and_regex.packed_modules_mapping = packed
    assert (
        nvhc._hc_explicit_target_quant_config(mixed_glob_and_regex, mlp_up)
        is mixed_glob_and_regex
    )
    assert nvhc._hc_explicit_target_quant_config(mixed_glob_and_regex, attn_up) is None
    assert (
        nvhc._hc_explicit_target_quant_config(mixed_glob_and_regex, attn_down) is None
    )

    # `re:` patterns (alternations, POSIX classes, optional HC quantifiers) and
    # fnmatch bracket-class spoofing never opt HC projections into quantization.
    for rejected_pat in (
        r"re:model\.layers\.[[:digit:]]+\.attn.*",
        r"re:.*(?:mlp_hyper_connection\.input_mix_weight_up$|attn.*)",
        r"re:.*(?:mlp_hyper_connection\.input_mix_weight_up$|attn.*weight.*)",
        r"re:.*(?:mlp_hyper_connection\.input_mix_weight_up$|model\.layers\.[[:digit:]]+\.attn.*)",
        r"re:.*(?:hyper_connection)?.*attn.*",
        r"re:.*attn.*(?:hyper_connection)?",
        "*[hyper_connection]*",
        "*[]hyper_connection]*",
        "*[!hyper_connection]*",
        "*hyper_[x]connection*",
    ):
        rejected_cfg = OnlineQuantizationConfig(
            QuantizationConfigArgs(targets={rejected_pat: "nvfp4_w4a4"})
        )
        rejected_cfg.packed_modules_mapping = packed
        for proj in (mlp_up, attn_up, attn_down):
            assert nvhc._hc_explicit_target_quant_config(rejected_cfg, proj) is None


def test_draft_vocab_and_early_exit_spec_config_validation(monkeypatch):
    from vllm import platforms
    from vllm.config.speculative import SpeculativeConfig
    from vllm.v1.worker.gpu.spec_decode.eagle.config import (
        Eagle3SpeculatorConfig,
        EagleSpeculatorConfig,
    )
    from vllm.v1.worker.gpu.spec_decode.gemma4.config import (
        Gemma4MTPSpeculatorConfig,
    )
    from vllm.v1.worker.gpu.spec_decode.mtp.config import MTPSpeculatorConfig
    from vllm.v1.worker.gpu.spec_decode.multi_module_mtp.config import (
        MultiModuleMTPSpeculatorConfig,
    )

    assert SpeculativeConfig.draft_lm_head_vocab_size is None
    assert SpeculativeConfig.draft_early_exit_threshold is None

    # Speculator-level option exclusions
    assert "draft_lm_head_vocab_size" in MTPSpeculatorConfig.supported_options
    assert "draft_lm_head_vocab_size" in EagleSpeculatorConfig.supported_options
    assert "draft_lm_head_vocab_size" not in Eagle3SpeculatorConfig.supported_options
    assert "draft_lm_head_vocab_size" not in Gemma4MTPSpeculatorConfig.supported_options
    assert (
        "draft_early_exit_threshold" not in Gemma4MTPSpeculatorConfig.supported_options
    )
    assert (
        "draft_lm_head_vocab_size"
        not in MultiModuleMTPSpeculatorConfig.supported_options
    )
    assert (
        "draft_early_exit_threshold"
        not in MultiModuleMTPSpeculatorConfig.supported_options
    )

    def _run_validate(
        *,
        is_cuda: bool = True,
        cap: tuple[int, int] = (11, 0),
        tp: int = 1,
        dp: int = 1,
        pp: int = 1,
        pcp: int = 1,
        draft_tp: int | None = None,
        num_speculative_tokens: int = 5,
        draft_sample_method: str = "greedy",
        use_local_argmax_reduction: bool | None = None,
        target_lm_head_quantization: str | None = None,
        draft_lm_head_vocab_size: int | None = None,
        draft_early_exit: bool | None = None,
        draft_early_exit_threshold: float | None = None,
        enable_adaptive_verification: bool = False,
    ) -> SpeculativeConfig:
        monkeypatch.setattr(
            platforms,
            "current_platform",
            _fake_platform(is_cuda=is_cuda, cap=cap, is_rocm=not is_cuda),
        )
        from pydantic.fields import FieldInfo
        from pydantic_core import PydanticUndefined

        cfg = object.__new__(SpeculativeConfig)
        for field_name, field_obj in SpeculativeConfig.__dataclass_fields__.items():
            default = field_obj.default
            if isinstance(default, FieldInfo):
                if default.default is not PydanticUndefined:
                    setattr(cfg, field_name, default.default)
                elif default.default_factory is not None:
                    setattr(cfg, field_name, default.default_factory())
            elif default is not dataclasses.MISSING:
                setattr(cfg, field_name, default)
            elif field_obj.default_factory is not dataclasses.MISSING:
                setattr(cfg, field_name, field_obj.default_factory())
        cfg.method = "mtp"
        cfg.num_speculative_tokens = num_speculative_tokens
        cfg.draft_sample_method = draft_sample_method
        cfg.use_local_argmax_reduction = use_local_argmax_reduction
        cfg.target_lm_head_quantization = target_lm_head_quantization
        cfg.draft_lm_head_vocab_size = draft_lm_head_vocab_size
        cfg.draft_early_exit = draft_early_exit
        cfg.draft_early_exit_threshold = draft_early_exit_threshold
        cfg.enable_adaptive_verification = enable_adaptive_verification
        cfg.draft_tensor_parallel_size = draft_tp
        cfg.target_parallel_config = SimpleNamespace(
            tensor_parallel_size=tp,
            data_parallel_size=dp,
            pipeline_parallel_size=pp,
            prefill_context_parallel_size=pcp,
            enable_eplb=False,
        )
        cfg.target_model_config = SimpleNamespace(
            hf_config=SimpleNamespace(model_type="qwen4_exp"),
            hf_text_config=SimpleNamespace(model_type="qwen4_exp"),
            is_hybrid=False,
        )
        cfg._validate_draft_options(MTPSpeculatorConfig)
        return cfg

    # Valid SM110 configurations succeed and compile_factors() ignores both fields
    c_base = _run_validate()
    c_trim = _run_validate(draft_lm_head_vocab_size=65536)
    c_exit = _run_validate(draft_early_exit=True, draft_early_exit_threshold=0.5)
    assert c_base.compile_factors() == c_trim.compile_factors()
    assert c_base.compile_factors() == c_exit.compile_factors()

    # Non-Thor CUDA & ROCm gfx1100 reject both options
    for is_cuda, cap in ((True, (10, 0)), (True, (12, 0)), (False, (11, 0))):
        with pytest.raises(ValueError, match="SM110"):
            _run_validate(is_cuda=is_cuda, cap=cap, draft_lm_head_vocab_size=65536)
        with pytest.raises(ValueError, match="SM110"):
            _run_validate(
                is_cuda=is_cuda,
                cap=cap,
                draft_early_exit=True,
                draft_early_exit_threshold=0.5,
            )

    # Invalid draft_lm_head_vocab_size cases
    for bad_v in (0, -64, 65):
        with pytest.raises(ValueError, match="multiple of 64"):
            _run_validate(draft_lm_head_vocab_size=bad_v)
    with pytest.raises(ValueError, match="greedy"):
        _run_validate(
            draft_lm_head_vocab_size=65536, draft_sample_method="probabilistic"
        )
    with pytest.raises(ValueError, match="use_local_argmax_reduction"):
        _run_validate(draft_lm_head_vocab_size=65536, use_local_argmax_reduction=True)
    with pytest.raises(ValueError, match="target_lm_head_quantization"):
        _run_validate(draft_lm_head_vocab_size=65536, target_lm_head_quantization="fp8")
    with pytest.raises(ValueError, match="tensor_parallel_size == 1"):
        _run_validate(draft_lm_head_vocab_size=65536, tp=2)
    with pytest.raises(ValueError, match="tensor_parallel_size == 1"):
        _run_validate(draft_lm_head_vocab_size=65536, draft_tp=2)

    # Invalid draft_early_exit_threshold / early_exit cases
    with pytest.raises(ValueError, match="draft_early_exit=True"):
        _run_validate(draft_early_exit=False, draft_early_exit_threshold=0.5)
    with pytest.raises(ValueError, match="enable_adaptive_verification"):
        _run_validate(
            draft_early_exit=True,
            draft_early_exit_threshold=0.6,
            enable_adaptive_verification=True,
        )
    for bad_th in (0.0, 1.0, -0.1, 1.5, float("nan")):
        with pytest.raises(ValueError, match="between 0 and 1"):
            _run_validate(draft_early_exit=True, draft_early_exit_threshold=bad_th)
    with pytest.raises(ValueError, match="pipeline parallelism"):
        _run_validate(draft_early_exit=True, draft_early_exit_threshold=0.5, pp=2)


@requires_thor
def test_sample_draft_remaps_trimmed_vocab_ids():
    """Verify DraftModelSpeculator.sample_draft remaps draft IDs via d2t."""
    from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator

    device = torch.device("cuda")
    spec = object.__new__(MTPSpeculator)
    spec.use_draft_logits = False
    spec.use_local_argmax_reduction = False
    spec.acceptance_estimator = None
    d2t = torch.tensor([10, 200, 248044, 248076], dtype=torch.int64, device=device)
    spec.model = SimpleNamespace(draft_to_target_token_ids=d2t)
    logits = torch.tensor(
        [
            [0.1, 5.0, -1.0, 0.2],
            [-2.0, 0.0, 0.5, 9.0],
            [3.0, 1.0, 2.0, 0.0],
        ],
        dtype=torch.float32,
        device=device,
    )
    sampled = spec.sample_draft(
        logits,
        idx_mapping=torch.arange(3, device=device),
        sample_src_positions=None,
        temperature=None,
        seeds=None,
        draft_logits=None,
        draft_step=0,
        logits_as_input=True,
    )
    assert sampled.tolist() == [200, 248076, 10]


def _ensure_single_rank_tp():
    from vllm.distributed import (
        ensure_model_parallel_initialized,
        init_distributed_environment,
        parallel_state,
    )

    if parallel_state._TP is None:
        init_distributed_environment(1, 0, "tcp://127.0.0.1:29561", 0, "nccl")
        ensure_model_parallel_initialized(1, 1)


@requires_thor
def test_fuzz_nvfp4_w4a4_linear_and_noncontiguous_sm110():
    """Fuzz online nvfp4_w4a4 across Qwen4 dense shapes and strided inputs."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.config.quantization import QuantizationConfigArgs
    from vllm.model_executor.layers.linear import ReplicatedLinear
    from vllm.model_executor.layers.quantization.online.base import (
        OnlineQuantizationConfig,
    )
    from vllm.utils.torch_utils import set_default_torch_dtype

    torch.manual_seed(77)
    vcfg = VllmConfig()
    vcfg.model_config = SimpleNamespace(
        dtype=torch.bfloat16, is_moe=False, quantization_config=None
    )
    qcfg = OnlineQuantizationConfig(QuantizationConfigArgs(linear="nvfp4_w4a4"))
    shapes = [
        (2048, 12288),
        (4096, 2048),
        (2048, 8192),
        (2048, 1024),
        (512, 2048),
        (256, 8192),
    ]
    with set_current_vllm_config(vcfg), set_default_torch_dtype(torch.bfloat16):
        _ensure_single_rank_tp()
        with torch.device("cuda"):
            for k, n in shapes:
                layer = ReplicatedLinear(
                    k, n, bias=False, quant_config=qcfg, disable_tp=True
                )
                w = torch.randn(n, k, dtype=torch.bfloat16) * 0.05
                layer.weight = torch.nn.Parameter(w.clone(), requires_grad=False)
                layer.quant_method.process_weights_after_loading(layer)
                for m in (1, 5, 6, 64):
                    x = torch.randn(m, k, dtype=torch.bfloat16) * 0.5
                    y, _ = layer(x)
                    ref = F.linear(x, w)
                    cos = F.cosine_similarity(
                        y.float().reshape(-1), ref.float().reshape(-1), dim=0
                    ).item()
                    assert cos >= 0.985, f"nvfp4_w4a4 ({m},{k},{n}) cos={cos}"
                # Regression test: non-contiguous strided slice (e.g. hc_down_silu)
                buf = torch.randn(6, k + 16, dtype=torch.bfloat16) * 0.5
                x_strided = buf[:, :k]
                assert not x_strided.is_contiguous()
                y_s, _ = layer(x_strided)
                ref_s = F.linear(x_strided, w)
                cos_s = F.cosine_similarity(
                    y_s.float().reshape(-1), ref_s.float().reshape(-1), dim=0
                ).item()
                assert cos_s >= 0.985, f"nvfp4_w4a4 strided ({k},{n}) cos={cos_s}"


@requires_thor
def test_fuzz_lm_head_trim_slice_and_refresh_sm110():
    """Fuzz SM110 FP8->NVFP4 and NVFP4->NVFP4 bit-exact trimmed draft lm_head."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.config.quantization import QuantizationConfigArgs
    from vllm.model_executor.layers.quantization.online.base import (
        OnlineQuantizationConfig,
    )
    from vllm.model_executor.layers.quantization.online.lm_head import (
        build_draft_vocab_indices,
        quantized_lm_head_copy,
        refresh_quantized_lm_heads,
    )
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
    from vllm.utils.torch_utils import set_default_torch_dtype

    torch.manual_seed(88)
    vcfg = VllmConfig()
    vcfg.model_config = SimpleNamespace(
        dtype=torch.bfloat16, is_moe=False, quantization_config=None
    )
    v_full, v_draft, k = 16384, 4096, 2048
    idx = build_draft_vocab_indices(
        v_full, v_draft, special_token_ids=[0, 1, 16300, 16383]
    )
    w4a4_spec = QuantizationConfigArgs(draft_lm_head="nvfp4_w4a4").draft_lm_head

    with set_current_vllm_config(vcfg), set_default_torch_dtype(torch.bfloat16):
        _ensure_single_rank_tp()
        with torch.device("cuda"):
            # 1. Target nvfp4_w4a4 lm_head -> bit-exact sliced draft lm_head
            qcfg_w4 = OnlineQuantizationConfig(
                QuantizationConfigArgs(targets={"re:.*lm_head$": "nvfp4_w4a4"})
            )
            lm_w4 = ParallelLMHead(
                v_full,
                k,
                params_dtype=torch.bfloat16,
                prefix="lm_head",
                disable_tp=True,
                quant_config=qcfg_w4,
            )
            lm_w4.weight = torch.nn.Parameter(
                torch.randn(v_full, k, dtype=torch.bfloat16) * 0.05,
                requires_grad=False,
            )
            lm_w4.quant_method.process_weights_after_loading(lm_w4)
            draft_w4 = quantized_lm_head_copy(lm_w4, w4a4_spec, vocab_indices=idx)
            x = torch.randn(6, k, dtype=torch.bfloat16) * 0.5
            y_full = lm_w4.quant_method.apply(lm_w4, x)[:, idx.cuda()]
            y_sub = draft_w4.quant_method.apply(draft_w4, x)
            assert torch.equal(y_full, y_sub), (
                f"max diff={(y_full - y_sub).abs().max().item()}"
            )
            # Mutate source weights & scales and verify in-place refresh updates
            # derived outputs while preserving CUDA-graph parameter addresses.
            w_ptr = draft_w4.weight.data_ptr()
            lm_w4.weight.data.bitwise_xor_(0x33)
            refresh_quantized_lm_heads(draft_w4)
            assert draft_w4.weight.data_ptr() == w_ptr
            y_full_new = lm_w4.quant_method.apply(lm_w4, x)[:, idx.cuda()]
            y_sub_new = draft_w4.quant_method.apply(draft_w4, x)
            assert torch.equal(y_full_new, y_sub_new)
            assert not torch.equal(y_sub_new, y_sub)

            # 2. Target fp8_per_channel lm_head -> dequantized trimmed nvfp4_w4a4
            qcfg_fp8 = OnlineQuantizationConfig(
                QuantizationConfigArgs(targets={"re:.*lm_head$": "fp8_per_channel"})
            )
            lm_fp8 = ParallelLMHead(
                v_full,
                k,
                params_dtype=torch.bfloat16,
                prefix="lm_head",
                disable_tp=True,
                quant_config=qcfg_fp8,
            )
            w_bf16 = torch.randn(v_full, k, dtype=torch.bfloat16) * 0.05
            lm_fp8.weight = torch.nn.Parameter(w_bf16.clone(), requires_grad=False)
            lm_fp8.quant_method.process_weights_after_loading(lm_fp8)
            draft_from_fp8 = quantized_lm_head_copy(
                lm_fp8, w4a4_spec, vocab_indices=idx
            )
            y_f8 = draft_from_fp8.quant_method.apply(draft_from_fp8, x)
            ref_f8 = F.linear(x, w_bf16[idx.cuda()])
            cos_f8 = F.cosine_similarity(
                y_f8.float().reshape(-1), ref_f8.float().reshape(-1), dim=0
            ).item()
            assert cos_f8 >= 0.985, f"FP8->NVFP4 trimmed draft cos={cos_f8}"


@requires_thor
def test_fuzz_gated_residual_opt_in_nvfp4_w4a4_sm110():
    """Fuzz opt-in quantized GatedResidual on SM110 vs BF16 reference."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.config.quantization import QuantizationConfigArgs
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.quantization.online.base import (
        OnlineQuantizationConfig,
    )
    from vllm.models.qwen4_exp.common.hyperconnection import (
        HyperConnectionConfig,
    )
    from vllm.models.qwen4_exp.nvidia.hyperconnection import GatedResidual
    from vllm.utils.torch_utils import set_default_torch_dtype

    torch.manual_seed(91)
    vcfg = VllmConfig()
    vcfg.model_config = SimpleNamespace(
        dtype=torch.bfloat16, is_moe=False, quantization_config=None
    )
    hc_cfg = HyperConnectionConfig(
        hc_count=4,
        hidden_size=2048,
        params_dtype=torch.bfloat16,
        hc_lowrank=256,
        rms_norm_eps=1e-6,
        hc_per_branch_norm=True,
    )
    with set_current_vllm_config(vcfg), set_default_torch_dtype(torch.bfloat16):
        _ensure_single_rank_tp()
        with torch.device("cuda"):
            qcfg_none = OnlineQuantizationConfig(
                QuantizationConfigArgs(targets={"*self_attn*": "nvfp4_w4a4"})
            )
            hc_ref = GatedResidual(
                hc_cfg,
                prefix="model.layers.0.attn_hyper_connection",
                quant_config=qcfg_none,
            )
            assert isinstance(
                hc_ref.input_mix_weight_down_block_inject.quant_method,
                UnquantizedLinearMethod,
            )

            qcfg_hc = OnlineQuantizationConfig(
                QuantizationConfigArgs(targets={"*hyper_connection*": "nvfp4_w4a4"})
            )
            qcfg_hc.packed_modules_mapping = {
                "input_mix_weight_down_block_inject": [
                    "input_mix_weight_down",
                    "block_inject_weight",
                    "_input_mix_padding",
                ]
            }
            hc_q = GatedResidual(
                hc_cfg,
                prefix="model.layers.0.attn_hyper_connection",
                quant_config=qcfg_hc,
            )
            assert not isinstance(
                hc_q.input_mix_weight_down_block_inject.quant_method,
                UnquantizedLinearMethod,
            )
            assert not isinstance(
                hc_q.input_mix_weight_up.quant_method, UnquantizedLinearMethod
            )
            w_d = torch.randn(272, 8192, dtype=torch.bfloat16) * 0.02
            w_d[260:].zero_()
            w_u = torch.randn(8192, 256, dtype=torch.bfloat16) * 0.02
            hc_ref.input_mix_weight_down_block_inject.weight.data.copy_(w_d)
            hc_ref.input_mix_weight_up.weight.data.copy_(w_u)
            hc_q.input_mix_weight_down_block_inject.weight = torch.nn.Parameter(
                w_d.clone(), requires_grad=False
            )
            hc_q.input_mix_weight_up.weight = torch.nn.Parameter(
                w_u.clone(), requires_grad=False
            )
            hc_q.input_mix_weight_down_block_inject.quant_method.process_weights_after_loading(
                hc_q.input_mix_weight_down_block_inject
            )
            hc_q.input_mix_weight_up.quant_method.process_weights_after_loading(
                hc_q.input_mix_weight_up
            )
            h = torch.randn(6, 8192, dtype=torch.bfloat16)
            _, bi_ref, inj_ref = hc_ref.mix(h)
            _, bi_q, inj_q = hc_q.mix(h)
            cos_bi = F.cosine_similarity(
                bi_ref.float().reshape(-1), bi_q.float().reshape(-1), dim=0
            ).item()
            cos_inj = F.cosine_similarity(
                inj_ref.float().reshape(-1), inj_q.float().reshape(-1), dim=0
            ).item()
            assert cos_bi >= 0.995, f"HC block_input cos={cos_bi}"
            assert cos_inj >= 0.97, f"HC inject cos={cos_inj}"


@requires_thor
def test_draft_early_exit_fixed_threshold_batch_invariant_sm110():
    """Verify fixed-threshold early exit normalizes by real batch size so
    stopping probability does not drift with concurrency."""
    from vllm.v1.worker.gpu.spec_decode.draft_early_exit import DraftEarlyExit

    device = torch.device("cuda")
    # Predicted survival at step 1 = conf[0]^2.
    # For conf=0.5 -> predicted=0.25 < 0.60 (must stop for ALL batch sizes).
    # For conf=0.9 -> predicted=0.81 >= 0.60 (must continue for ALL batch sizes).
    for num_reqs in (1, 4, 8, 16):
        ee = DraftEarlyExit(
            max_num_reqs=num_reqs,
            num_speculative_steps=5,
            device=device,
            default_threshold=0.6,
            normalize_mean=True,
        )
        idx_mapping = torch.arange(num_reqs, dtype=torch.int32, device=device)
        step = torch.tensor(1, dtype=torch.int32, device=device)

        conf_low = torch.full((num_reqs, 5), 0.5, dtype=torch.float32, device=device)
        ee._decide(step, conf_low, idx_mapping, num_reqs, 5, advance=False)
        assert bool(ee._continue.item()) is False, (
            f"Expected early stop at batch_size={num_reqs} with survival=0.25"
        )

        conf_high = torch.full((num_reqs, 5), 0.9, dtype=torch.float32, device=device)
        ee._decide(step, conf_high, idx_mapping, num_reqs, 5, advance=False)
        assert bool(ee._continue.item()) is True, (
            f"Expected continue at batch_size={num_reqs} with survival=0.81"
        )


def test_fly_entropy_triton_sm110_isolation(monkeypatch):
    """Verify the fused Triton FLy top-k fast path predicate is strictly gated
    to CUDA SM110 (excluding non-Thor CUDA GPUs, ROCm gfx110x, and
    VLLM_BATCH_INVARIANT) and validates tensor/shape/stride preconditions."""
    import vllm.envs as envs
    from vllm.v1.worker.gpu.spec_decode import fly as fly_mod

    class _FakeCudaTensor:
        def __init__(self, shape=(4, 8192), dtype=torch.bfloat16, inner_stride=1):
            self.is_cuda = True
            self.shape = shape
            self.dtype = dtype
            self._inner_stride = inner_stride

        def stride(self, dim=-1):
            return self._inner_stride if dim in (-1, 1) else self.shape[1]

    fake_cuda = _FakeCudaTensor()
    monkeypatch.setattr(fly_mod, "HAS_TRITON", True)
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)

    # Off-Thor CUDA GPUs and ROCm gfx110x must NEVER select the SM110 fast path.
    for is_cuda, cap in (
        (True, (8, 0)),
        (True, (9, 0)),
        (True, (10, 0)),
        (True, (12, 0)),
        (False, (11, 0)),
    ):
        monkeypatch.setattr(
            fly_mod,
            "current_platform",
            _fake_platform(is_cuda=is_cuda, cap=cap, is_rocm=not is_cuda),
        )
        assert not fly_mod._should_use_fly_entropy_sm110_triton(
            fake_cuda, 3, from_logits=True
        )

    # CUDA SM110 selects the fast path iff batch invariance is disabled and
    # all preconditions hold.
    monkeypatch.setattr(
        fly_mod,
        "current_platform",
        _fake_platform(is_cuda=True, cap=(11, 0), is_rocm=False),
    )
    assert fly_mod._should_use_fly_entropy_sm110_triton(fake_cuda, 3, from_logits=True)
    assert not fly_mod._should_use_fly_entropy_sm110_triton(
        fake_cuda, 3, from_logits=False
    )
    assert not fly_mod._should_use_fly_entropy_sm110_triton(
        _FakeCudaTensor(shape=(0, 8192)), 3, from_logits=True
    )
    assert not fly_mod._should_use_fly_entropy_sm110_triton(
        _FakeCudaTensor(shape=(4, 1_048_577)), 3, from_logits=True
    )
    assert not fly_mod._should_use_fly_entropy_sm110_triton(
        _FakeCudaTensor(inner_stride=2), 3, from_logits=True
    )
    assert not fly_mod._should_use_fly_entropy_sm110_triton(
        fake_cuda, 9, from_logits=True
    )

    # Batch-invariant mode and missing Triton must disable the SM110 fast path.
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    assert not fly_mod._should_use_fly_entropy_sm110_triton(
        fake_cuda, 3, from_logits=True
    )
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(fly_mod, "HAS_TRITON", False)
    assert not fly_mod._should_use_fly_entropy_sm110_triton(
        fake_cuda, 3, from_logits=True
    )


def test_gated_residual_extract_fp8_per_channel_guards(monkeypatch):
    """Verify GatedResidual._extract_fp8_per_channel accepts only exact
    Fp8PtpcOnlineLinearMethod layouts, rejects unsafe wrapper shapes, and
    keeps FP8 HC routing disabled off Thor or under VLLM_BATCH_INVARIANT."""
    import pytest

    import vllm.envs as envs
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.linear import (
        MergedColumnParallelLinear,
        ReplicatedLinear,
        UnquantizedLinearMethod,
    )
    from vllm.model_executor.layers.quantization.online.fp8 import (
        Fp8PtpcOnlineLinearMethod,
    )
    from vllm.models.qwen4_exp.nvidia import hyperconnection as nvhc
    from vllm.models.qwen4_exp.nvidia.hyperconnection import GatedResidual
    from vllm.models.qwen4_exp.nvidia.ops.hc import (
        hc_down_silu_fp8_triton,
        hc_up_gate_mix_fp8_triton,
    )

    vcfg = VllmConfig()
    vcfg.model_config = SimpleNamespace(
        dtype=torch.bfloat16, is_moe=False, quantization_config=None
    )
    K, N = 256, 512
    w_nk = torch.zeros(N, K, dtype=torch.float8_e4m3fn)
    w_kn = w_nk.t()  # (K, N) whose .t() is contiguous (N, K)
    scale = torch.ones(N, 1, dtype=torch.float32)
    with set_current_vllm_config(vcfg):
        qmethod_w8a8 = Fp8PtpcOnlineLinearMethod()
        qmethod_w8a16 = Fp8PtpcOnlineLinearMethod(activation_quant_key=None)

    good = SimpleNamespace(
        weight=w_kn, weight_scale=scale, bias=None, quant_method=qmethod_w8a8
    )
    res = GatedResidual._extract_fp8_per_channel(
        good,
        K,
        N,
        exact_n=True,
        expected_device=w_kn.device,
        require_dynamic_token_act=True,
    )
    assert res is not None
    assert res[0].shape == (N, K) and res[0].is_contiguous()
    assert res[1].shape == (N,) and res[1].is_contiguous()
    assert res[1].data_ptr() == scale.data_ptr()

    # Weight-only Fp8PtpcOnlineLinearMethod accepted for W8A16, rejected for W8A8
    good_wo = SimpleNamespace(
        weight=w_kn, weight_scale=scale, bias=None, quant_method=qmethod_w8a16
    )
    assert (
        GatedResidual._extract_fp8_per_channel(
            good_wo, K, N, require_dynamic_token_act=False
        )
        is not None
    )
    assert (
        GatedResidual._extract_fp8_per_channel(
            good_wo, K, N, require_dynamic_token_act=True
        )
        is None
    )

    # Rejects missing/other quant_method, bias, wrong dtype/scale/layout/device/N
    no_qm = SimpleNamespace(weight=w_kn, weight_scale=scale, bias=None)
    assert GatedResidual._extract_fp8_per_channel(no_qm, K, N) is None

    unquant_qm = SimpleNamespace(
        weight=w_kn,
        weight_scale=scale,
        bias=None,
        quant_method=UnquantizedLinearMethod(),
    )
    assert GatedResidual._extract_fp8_per_channel(unquant_qm, K, N) is None

    with_bias = SimpleNamespace(
        weight=w_kn,
        weight_scale=scale,
        bias=torch.zeros(N),
        quant_method=qmethod_w8a8,
    )
    assert GatedResidual._extract_fp8_per_channel(with_bias, K, N) is None

    bf16_w = SimpleNamespace(
        weight=torch.zeros(K, N, dtype=torch.bfloat16),
        weight_scale=scale,
        bias=None,
        quant_method=qmethod_w8a8,
    )
    assert GatedResidual._extract_fp8_per_channel(bf16_w, K, N) is None

    bf16_scale = SimpleNamespace(
        weight=w_kn,
        weight_scale=torch.ones(N, 1, dtype=torch.bfloat16),
        bias=None,
        quant_method=qmethod_w8a8,
    )
    assert GatedResidual._extract_fp8_per_channel(bf16_scale, K, N) is None

    per_tensor = SimpleNamespace(
        weight=w_kn,
        weight_scale=torch.ones(1, dtype=torch.float32),
        bias=None,
        quant_method=qmethod_w8a8,
    )
    assert GatedResidual._extract_fp8_per_channel(per_tensor, K, N) is None

    bad_scale_shape = SimpleNamespace(
        weight=w_kn,
        weight_scale=torch.ones(1, N, dtype=torch.float32),
        bias=None,
        quant_method=qmethod_w8a8,
    )
    assert GatedResidual._extract_fp8_per_channel(bad_scale_shape, K, N) is None

    noncontig_scale = SimpleNamespace(
        weight=w_kn,
        weight_scale=torch.ones(N, 2, dtype=torch.float32)[:, :1],
        bias=None,
        quant_method=qmethod_w8a8,
    )
    assert GatedResidual._extract_fp8_per_channel(noncontig_scale, K, N) is None

    noncontig_kn = torch.zeros(K, N, dtype=torch.float8_e4m3fn)  # .t() not contiguous
    bad_layout = SimpleNamespace(
        weight=noncontig_kn, weight_scale=scale, bias=None, quant_method=qmethod_w8a8
    )
    assert GatedResidual._extract_fp8_per_channel(bad_layout, K, N) is None

    assert (
        GatedResidual._extract_fp8_per_channel(
            good, K, N, expected_device=torch.device("meta")
        )
        is None
    )

    # Padded N allowed when exact_n=False, rejected when exact_n=True
    assert (
        GatedResidual._extract_fp8_per_channel(good, K, N - 16, exact_n=False)
        is not None
    )
    assert GatedResidual._extract_fp8_per_channel(good, K, N - 16, exact_n=True) is None

    # Standalone FP8 wrapper boundary validation rejects out-of-bounds shapes
    with pytest.raises(ValueError, match="K % 128"):
        hc_down_silu_fp8_triton(
            torch.zeros(4, 129, dtype=torch.bfloat16),
            torch.zeros(68, 129, dtype=torch.float8_e4m3fn),
            torch.ones(68, dtype=torch.float32),
            64,
            4,
        )
    with pytest.raises(ValueError, match="rank % 64"):
        hc_up_gate_mix_fp8_triton(
            torch.zeros(4, 96, dtype=torch.bfloat16),
            torch.zeros(4, 256, dtype=torch.bfloat16),
            torch.zeros(256, 96, dtype=torch.float8_e4m3fn),
            torch.ones(256, dtype=torch.float32),
            4,
        )
    with pytest.raises(ValueError, match="multiple of"):
        hc_up_gate_mix_fp8_triton(
            torch.zeros(4, 64, dtype=torch.bfloat16),
            torch.zeros(4, 400, dtype=torch.bfloat16),
            torch.zeros(400, 64, dtype=torch.float8_e4m3fn),
            torch.ones(400, dtype=torch.float32),
            4,
        )

    # CPU-level routing isolation for GatedResidual._down_and_inject & _up_gate_mix
    class _StubReplicated(ReplicatedLinear):
        def __init__(self, w, ws, out_dim):
            torch.nn.Module.__init__(self)
            self.weight = w
            self.weight_scale = ws
            self.bias = None
            self.quant_method = qmethod_w8a8
            self._out_dim = out_dim

        def forward(self, x):
            return torch.zeros(x.shape[0], self._out_dim, dtype=x.dtype)

    class _StubMerged(MergedColumnParallelLinear):
        def __init__(self, w, ws, out_dim):
            torch.nn.Module.__init__(self)
            self.weight = w
            self.weight_scale = ws
            self.bias = None
            self.quant_method = qmethod_w8a8
            self._out_dim = out_dim

        def forward(self, x):
            return torch.zeros(x.shape[0], self._out_dim, dtype=x.dtype)

    def _boom(*args, **kwargs):
        raise AssertionError("SM110 FP8 HC kernel must not run")

    monkeypatch.setattr(nvhc, "hc_down_silu_fp8_triton", _boom)
    monkeypatch.setattr(nvhc, "hc_up_gate_mix_fp8_triton", _boom)
    monkeypatch.setattr(nvhc, "hc_silu", lambda x, hc: torch.zeros_like(x))
    monkeypatch.setattr(
        nvhc,
        "hc_gate_mix",
        lambda xn, g, hc: torch.zeros(xn.shape[0], xn.shape[1] // hc, dtype=xn.dtype),
    )

    w_dn_comb = torch.zeros(80, 256, dtype=torch.float8_e4m3fn).t()
    ws_dn_comb = torch.ones(80, 1, dtype=torch.float32)
    w_dn_only = torch.zeros(64, 256, dtype=torch.float8_e4m3fn).t()
    ws_dn_only = torch.ones(64, 1, dtype=torch.float32)
    w_up_stub = torch.zeros(256, 64, dtype=torch.float8_e4m3fn).t()
    ws_up_stub = torch.ones(256, 1, dtype=torch.float32)

    for is_sm110, batch_inv in ((False, False), (True, True)):
        monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", batch_inv)
        monkeypatch.setattr(
            nvhc,
            "current_platform",
            _fake_platform(
                is_cuda=True, cap=(11, 0) if is_sm110 else (9, 0), is_rocm=False
            ),
        )
        for use_combine in (True, False):
            gr = object.__new__(GatedResidual)
            torch.nn.Module.__init__(gr)
            gr._is_sm110 = is_sm110
            gr.use_combine = use_combine
            gr.hc_lowrank = 64
            gr.hc_count = 4
            gr.pad_size = 12
            gr._use_hc_down_silu_sm100 = False
            gr._use_hc_down_silu = False
            gr._use_hc_down_silu_triton = False
            gr._use_hc_up_gate_mix_tcgen05 = False
            gr._use_hc_up_gate_mix_small_m = False
            gr._use_hc_up_gate_mix_triton = False
            gr.input_mix_weight_down = _StubReplicated(w_dn_only, ws_dn_only, 64)
            gr.input_mix_weight_down_block_inject = _StubMerged(
                w_dn_comb, ws_dn_comb, 80
            )
            gr.input_mix_weight_up = _StubReplicated(w_up_stub, ws_up_stub, 256)
            xn_cpu = torch.zeros(4, 256, dtype=torch.bfloat16)
            lr_cpu, _ = gr._down_and_inject(xn_cpu)
            out_cpu = gr._up_gate_mix(lr_cpu, xn_cpu)
            assert lr_cpu.shape == (4, 64)
            assert out_cpu.shape == (4, 64)


@requires_thor
def test_fuzz_fly_entropy_triton_sm110(monkeypatch):
    """Live SM110 GPU fuzz: fused Triton FLy top-k entropy matches PyTorch
    fallback across dtypes, vocab sizes, top_k, degenerate logit rows,
    positive fast-path dispatch, batch invariance, empty batch, and strides."""
    import vllm.envs as envs
    from vllm.v1.worker.gpu.spec_decode import fly as fly_mod

    calls = {"triton": 0}
    orig_triton = fly_mod._compute_fly_entropy_sm110_triton

    def _track_triton(values, top_k):
        calls["triton"] += 1
        return orig_triton(values, top_k)

    monkeypatch.setattr(fly_mod, "_compute_fly_entropy_sm110_triton", _track_triton)
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)

    def _ref_fly_entropy(values: torch.Tensor, top_k: int) -> torch.Tensor:
        with monkeypatch.context() as mp:
            mp.setattr(
                fly_mod,
                "current_platform",
                _fake_platform(is_cuda=True, cap=(9, 0), is_rocm=False),
            )
            return fly_mod.compute_fly_entropy(values, top_k, from_logits=True)

    torch.manual_seed(42)
    expected_calls = 0
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        for vocab_size in (8192, 65536, 248320):
            for top_k in (2, 3, 5, 8):
                logits = torch.randn(9, vocab_size, device="cuda", dtype=dtype) * 3.0
                # Edge rows: NaN, all -inf, +inf, single finite, all equal, huge spread
                logits[3, vocab_size // 3] = float("nan")
                logits[4, :] = float("-inf")
                logits[5, 17] = float("inf")
                logits[6, :] = float("-inf")
                logits[6, 42] = 2.5
                logits[7, :] = 1.0
                logits[8, :] = -1e4
                logits[8, 0] = 1e4
                logits[8, 1] = 1e4

                got = fly_mod.compute_fly_entropy(logits, top_k, from_logits=True)
                expected_calls += 1
                ref = _ref_fly_entropy(logits, top_k)
                max_diff = (got - ref).abs().max().item()
                assert max_diff < 1e-5, (
                    f"FLy mismatch dtype={dtype} V={vocab_size} k={top_k}: "
                    f"max_diff={max_diff}, got={got}, ref={ref}"
                )
                assert got[3].item() == 0.0
                assert got[4].item() == 0.0
                assert got[5].item() == 0.0
                assert got[6].item() == 0.0
                assert abs(got[7].item() - 1.0) < 1e-5
    assert calls["triton"] == expected_calls

    # Max vocabulary boundary (1_048_576) uses fast path and matches reference
    max_v_logits = torch.randn(2, 1_048_576, device="cuda", dtype=torch.bfloat16)
    got_maxv = fly_mod.compute_fly_entropy(max_v_logits, 3, from_logits=True)
    ref_maxv = _ref_fly_entropy(max_v_logits, 3)
    assert calls["triton"] == expected_calls + 1
    assert (got_maxv - ref_maxv).abs().max().item() < 1e-5

    # Fallback checks on real CUDA tensors: VLLM_BATCH_INVARIANT, off-Thor,
    # M=0 empty batch, non-unit inner stride, and from_logits=False
    before_fallbacks = calls["triton"]
    small = torch.randn(4, 8192, device="cuda", dtype=torch.bfloat16)

    with monkeypatch.context() as mp:
        mp.setattr(envs, "VLLM_BATCH_INVARIANT", True)
        out_bi = fly_mod.compute_fly_entropy(small, 3, from_logits=True)
        assert out_bi.shape == (4,) and torch.isfinite(out_bi).all()

    for is_cuda, cap in ((True, (9, 0)), (True, (10, 0)), (False, (11, 0))):
        with monkeypatch.context() as mp:
            mp.setattr(
                fly_mod,
                "current_platform",
                _fake_platform(is_cuda=is_cuda, cap=cap, is_rocm=not is_cuda),
            )
            out_off = fly_mod.compute_fly_entropy(small, 3, from_logits=True)
            assert out_off.shape == (4,) and torch.isfinite(out_off).all()

    out_empty = fly_mod.compute_fly_entropy(
        torch.empty(0, 8192, device="cuda", dtype=torch.bfloat16),
        3,
        from_logits=True,
    )
    assert out_empty.shape == (0,)

    strided = torch.randn(4, 16384, device="cuda", dtype=torch.bfloat16)[:, ::2]
    assert strided.stride(-1) == 2
    out_strided = fly_mod.compute_fly_entropy(strided, 3, from_logits=True)
    assert out_strided.shape == (4,) and torch.isfinite(out_strided).all()

    probs = torch.softmax(small, dim=-1)
    out_p = fly_mod.compute_fly_entropy(probs, 3, from_logits=False)
    assert out_p.shape == (4,) and torch.isfinite(out_p).all()
    assert calls["triton"] == before_fallbacks


@requires_thor
def test_fuzz_fused_fp8_hc_sm110(monkeypatch):
    """Live SM110 GPU fuzz for fused Triton FP8 HyperConnection kernels
    (`hc_down_silu_fp8_triton` + `hc_up_gate_mix_fp8_triton`) across BF16/FP16,
    rank 256/320, split-K 1/4/8, decode W8A16, prefill W8A8, zero/nonfinite
    rows, offset views, M=0, CUDA graph capture/replay, and full
    `GatedResidual`."""
    import torch.nn.functional as F

    import vllm.envs as envs
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.config.quantization import QuantizationConfigArgs
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.quantization.online.base import (
        OnlineQuantizationConfig,
    )
    from vllm.models.qwen4_exp.nvidia import hyperconnection as nvhc
    from vllm.models.qwen4_exp.nvidia.hyperconnection import (
        GatedResidual,
        HyperConnectionConfig,
    )
    from vllm.models.qwen4_exp.nvidia.ops.cute_dsl.hc_down_silu import hc_down_silu
    from vllm.models.qwen4_exp.nvidia.ops.hc import (
        hc_down_silu_fp8_triton,
        hc_up_gate_mix_fp8_triton,
    )
    from vllm.utils.torch_utils import set_default_torch_dtype

    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)
    torch.manual_seed(123)
    H, R, HC = 2048, 256, 4
    w_down = torch.randn(272, HC * H, device="cuda", dtype=torch.bfloat16) * 0.02
    w_down[260:].zero_()
    wd_sc = (w_down.abs().amax(dim=1).float() / 448.0).clamp(min=1e-12)
    wd_fp8 = (w_down.float() / wd_sc[:, None]).to(torch.float8_e4m3fn).contiguous()

    w_up = torch.randn(HC * H, R, device="cuda", dtype=torch.bfloat16) * 0.02
    wu_sc = (w_up.abs().amax(dim=1).float() / 448.0).clamp(min=1e-12)
    wu_fp8 = (w_up.float() / wu_sc[:, None]).to(torch.float8_e4m3fn).contiguous()

    # 1. Decode M=1..32 across BF16 & FP16 (with & without injection, offset views)
    for act_dtype in (torch.bfloat16, torch.float16):
        for M in (1, 5, 6, 7, 16, 32):
            xn_pad = torch.randn(M, HC * H + 32, device="cuda", dtype=act_dtype) * 0.5
            xn = xn_pad[:, : HC * H]  # non-contiguous outer stride
            lr, inj = hc_down_silu_fp8_triton(
                xn, wd_fp8, wd_sc, R, HC, has_injection=True
            )
            assert not torch.isnan(lr).any() and not torch.isnan(inj).any()
            if act_dtype == torch.bfloat16:
                ref_lr, ref_inj = hc_down_silu(xn.contiguous(), w_down, R, HC)
            else:
                wd_dq = wd_fp8[: R + HC].float() * wd_sc[: R + HC, None]
                raw = xn.float() @ wd_dq.t()
                ref_lr = F.silu(raw[:, :R] / HC).to(act_dtype)
                ref_inj = raw[:, R : R + HC].to(act_dtype)
            assert (
                F.cosine_similarity(
                    lr.float().flatten(), ref_lr.float().flatten(), dim=0
                ).item()
                > 0.998
            )
            assert (
                F.cosine_similarity(
                    inj.float().flatten(), ref_inj.float().flatten(), dim=0
                ).item()
                > 0.998
            )
            lr_noinj, inj_none = hc_down_silu_fp8_triton(
                xn,
                wd_fp8[:R].contiguous(),
                wd_sc[:R].contiguous(),
                R,
                HC,
                has_injection=False,
            )
            assert inj_none is None
            assert (lr_noinj - lr).abs().max().item() <= 1e-5

            u = hc_up_gate_mix_fp8_triton(lr, xn, wu_fp8, wu_sc, HC)
            ref_gate = torch.sigmoid(lr.float() @ (wu_fp8.float() * wu_sc[:, None]).t())
            ref_u = (
                (ref_gate.view(M, HC, H) * xn.float().view(M, HC, H))
                .mean(dim=1)
                .to(act_dtype)
            )
            assert not torch.isnan(u).any()
            assert (
                F.cosine_similarity(
                    u.float().flatten(), ref_u.float().flatten(), dim=0
                ).item()
                > 0.9999
            )

    # 2. Additional supported shapes: rank-320 (block_k=64), split-K 4 (K=512),
    #    and split-K 1 (K=128) for both decode W8A16 and prefill W8A8
    for h_sub, r_sub in ((2560, 320), (128, 64), (32, 64)):
        k_sub = HC * h_sub
        wd_s = (
            torch.randn(r_sub + HC, k_sub, device="cuda", dtype=torch.bfloat16) * 0.02
        )
        wds_sc = (wd_s.abs().amax(dim=1).float() / 448.0).clamp(min=1e-12)
        wds_fp8 = (wd_s.float() / wds_sc[:, None]).to(torch.float8_e4m3fn).contiguous()
        wu_s = torch.randn(k_sub, r_sub, device="cuda", dtype=torch.bfloat16) * 0.02
        wus_sc = (wu_s.abs().amax(dim=1).float() / 448.0).clamp(min=1e-12)
        wus_fp8 = (wu_s.float() / wus_sc[:, None]).to(torch.float8_e4m3fn).contiguous()
        for m_sub in (6, 40):
            xn_s = torch.randn(m_sub, k_sub, device="cuda", dtype=torch.bfloat16) * 0.5
            lr_s, inj_s = hc_down_silu_fp8_triton(
                xn_s, wds_fp8, wds_sc, r_sub, HC, has_injection=True
            )
            raw_s = xn_s.float() @ (wds_fp8.float() * wds_sc[:, None]).t()
            assert (
                F.cosine_similarity(
                    lr_s.float().flatten(),
                    F.silu(raw_s[:, :r_sub] / HC).flatten(),
                    dim=0,
                ).item()
                > 0.999
            )
            u_s = hc_up_gate_mix_fp8_triton(lr_s, xn_s, wus_fp8, wus_sc, HC)
            ref_g = torch.sigmoid(
                lr_s.float() @ (wus_fp8.float() * wus_sc[:, None]).t()
            )
            ref_us = (
                ref_g.view(m_sub, HC, h_sub) * xn_s.float().view(m_sub, HC, h_sub)
            ).mean(dim=1)
            assert (
                F.cosine_similarity(
                    u_s.float().flatten(), ref_us.flatten(), dim=0
                ).item()
                > 0.999
            )

    # 3. M=0 empty tensors + Prefill W8A8 M=33, 64, 128, 257 (non-contiguous
    #    lowrank, zero rows, and inf/NaN row isolation)
    lr0, inj0 = hc_down_silu_fp8_triton(
        torch.empty(0, HC * H, device="cuda", dtype=torch.bfloat16),
        wd_fp8,
        wd_sc,
        R,
        HC,
        has_injection=True,
    )
    assert lr0.shape == (0, R) and inj0 is not None and inj0.shape == (0, HC)
    u0 = hc_up_gate_mix_fp8_triton(
        torch.empty(0, R, device="cuda", dtype=torch.bfloat16),
        torch.empty(0, HC * H, device="cuda", dtype=torch.bfloat16),
        wu_fp8,
        wu_sc,
        HC,
    )
    assert u0.shape == (0, H)

    for act_dtype, m_list in (
        (torch.bfloat16, (33, 64, 128, 257)),
        (torch.float16, (40,)),
    ):
        for M in m_list:
            xn = torch.randn(M, HC * H, device="cuda", dtype=act_dtype) * 0.5
            lr_pad = torch.randn(M, R + 16, device="cuda", dtype=act_dtype) * 0.5
            lr = lr_pad[:, :R]  # non-contiguous outer stride
            u = hc_up_gate_mix_fp8_triton(lr, xn, wu_fp8, wu_sc, HC)
            ref_gate = torch.sigmoid(lr.float() @ (wu_fp8.float() * wu_sc[:, None]).t())
            ref_u = (
                (ref_gate.view(M, HC, H) * xn.float().view(M, HC, H))
                .mean(dim=1)
                .to(act_dtype)
            )
            assert not torch.isnan(u).any()
            assert (
                F.cosine_similarity(
                    u.float().flatten(), ref_u.float().flatten(), dim=0
                ).item()
                > 0.9995
            )

    # W8A8 zero/inf/NaN edge rows stay finite or isolated to their own rows
    xn_edge = torch.randn(40, HC * H, device="cuda", dtype=torch.bfloat16) * 0.5
    lr_edge = torch.randn(40, R, device="cuda", dtype=torch.bfloat16) * 0.5
    lr_edge[0].zero_()
    lr_edge[1, 3] = float("inf")
    lr_edge[2, 5] = float("nan")
    u_edge = hc_up_gate_mix_fp8_triton(lr_edge, xn_edge, wu_fp8, wu_sc, HC)
    assert torch.isfinite(u_edge[0]).all()
    expected_zero = (0.5 * xn_edge[0].float().view(HC, H)).mean(dim=0)
    assert (u_edge[0].float() - expected_zero).abs().max().item() < 2e-2
    assert torch.isfinite(u_edge[3:]).all()

    # 4. Full GatedResidual end-to-end with fp8_per_channel (use_combine=True &
    #    False), including M=0, off-Thor/batch-invariant fallback, and CUDA graph
    #    capture + replay
    vcfg = VllmConfig()
    vcfg.model_config = SimpleNamespace(
        dtype=torch.bfloat16, is_moe=False, quantization_config=None
    )
    hc_cfg = HyperConnectionConfig(
        hc_count=4,
        hidden_size=H,
        params_dtype=torch.bfloat16,
        hc_lowrank=R,
        rms_norm_eps=1e-6,
        hc_per_branch_norm=True,
    )
    calls = {"down": 0, "up": 0}
    orig_down = nvhc.hc_down_silu_fp8_triton
    orig_up = nvhc.hc_up_gate_mix_fp8_triton

    def _track_down(*args, **kwargs):
        calls["down"] += 1
        return orig_down(*args, **kwargs)

    def _track_up(*args, **kwargs):
        calls["up"] += 1
        return orig_up(*args, **kwargs)

    monkeypatch.setattr(nvhc, "hc_down_silu_fp8_triton", _track_down)
    monkeypatch.setattr(nvhc, "hc_up_gate_mix_fp8_triton", _track_up)

    with set_current_vllm_config(vcfg), set_default_torch_dtype(torch.bfloat16):
        _ensure_single_rank_tp()
        with torch.device("cuda"):
            qcfg_fp8 = OnlineQuantizationConfig(
                QuantizationConfigArgs(
                    targets={"*hyper_connection*": "fp8_per_channel"}
                )
            )
            qcfg_fp8.packed_modules_mapping = {
                "input_mix_weight_down_block_inject": [
                    "input_mix_weight_down",
                    "block_inject_weight",
                    "_input_mix_padding",
                ]
            }
            for use_combine in (True, False):
                hc_ref = GatedResidual(
                    hc_cfg,
                    prefix="model.layers.0.attn_hyper_connection",
                    quant_config=None,
                    use_combine=use_combine,
                )
                hc_q = GatedResidual(
                    hc_cfg,
                    prefix="model.layers.0.attn_hyper_connection",
                    quant_config=qcfg_fp8,
                    use_combine=use_combine,
                )
                down_mod_ref = (
                    hc_ref.input_mix_weight_down_block_inject
                    if use_combine
                    else hc_ref.input_mix_weight_down
                )
                down_mod_q = (
                    hc_q.input_mix_weight_down_block_inject
                    if use_combine
                    else hc_q.input_mix_weight_down
                )
                assert not isinstance(down_mod_q.quant_method, UnquantizedLinearMethod)
                assert not isinstance(
                    hc_q.input_mix_weight_up.quant_method, UnquantizedLinearMethod
                )
                wd = w_down if use_combine else w_down[:R].contiguous()
                down_mod_ref.weight.data.copy_(wd)
                hc_ref.input_mix_weight_up.weight.data.copy_(w_up)
                down_mod_q.weight = torch.nn.Parameter(wd.clone(), requires_grad=False)
                hc_q.input_mix_weight_up.weight = torch.nn.Parameter(
                    w_up.clone(), requires_grad=False
                )
                down_mod_q.quant_method.process_weights_after_loading(down_mod_q)
                hc_q.input_mix_weight_up.quant_method.process_weights_after_loading(
                    hc_q.input_mix_weight_up
                )
                # Empty batch M=0 through integrated GatedResidual._down_and_inject
                # & _up_gate_mix
                xn0 = torch.empty(0, HC * H, dtype=torch.bfloat16)
                lr0_q, inj0_q = hc_q._down_and_inject(xn0)
                bi0_q = hc_q._up_gate_mix(lr0_q, xn0)
                assert lr0_q.shape == (0, R) and bi0_q.shape == (0, H)
                if use_combine:
                    assert inj0_q is not None and inj0_q.shape == (0, HC)
                else:
                    assert inj0_q is None

                for M in (6, 64):
                    h = torch.randn(M, HC * H, dtype=torch.bfloat16)
                    _, bi_ref, inj_ref = hc_ref.mix(h)
                    _, bi_q, inj_q = hc_q.mix(h)
                    cos_bi = F.cosine_similarity(
                        bi_ref.float().reshape(-1), bi_q.float().reshape(-1), dim=0
                    ).item()
                    assert cos_bi > 0.998, (
                        f"use_combine={use_combine} M={M}: cos_bi={cos_bi}"
                    )
                    if use_combine:
                        cos_inj = F.cosine_similarity(
                            inj_ref.float().reshape(-1),
                            inj_q.float().reshape(-1),
                            dim=0,
                        ).item()
                        assert cos_inj > 0.998, f"M={M}: cos_inj={cos_inj}"
                    else:
                        assert inj_q is None

                if use_combine:
                    # Verify VLLM_BATCH_INVARIANT disables SM110 FP8 kernels
                    c_before = (calls["down"], calls["up"])
                    with monkeypatch.context() as mp:
                        mp.setattr(envs, "VLLM_BATCH_INVARIANT", True)
                        _, bi_inv, _ = hc_q.mix(
                            torch.randn(6, HC * H, dtype=torch.bfloat16)
                        )
                        assert torch.isfinite(bi_inv).all()
                    assert (calls["down"], calls["up"]) == c_before

                    # Verify CUDA graph capture & replay (decode M=6 + prefill M=64)
                    for m_cg in (6, 64):
                        h_cg = torch.randn(m_cg, HC * H, dtype=torch.bfloat16)
                        _, bi_eager, inj_eager = hc_q.mix(h_cg)
                        torch.accelerator.synchronize()
                        g = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g):
                            _, bi_g, inj_g = hc_q.mix(h_cg)
                        g.replay()
                        torch.accelerator.synchronize()
                        assert (bi_g - bi_eager).abs().max().item() < 1e-2
                        assert (inj_g - inj_eager).abs().max().item() < 1e-2

    # M=0 (2) + M=6 (2) + CUDA graph capture M=6 (2: eager+capture) = 6 down calls
    assert calls["down"] == 6
    # M=0 (2) + M=6,64 (4) + CUDA graph M=6,64 (4) = 10 up calls
    assert calls["up"] == 10
