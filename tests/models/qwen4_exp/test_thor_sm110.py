# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit and SM110 GPU fuzz tests for Jetson AGX Thor (SM110) optimizations."""

from __future__ import annotations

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

    assert SM110_CUTEDSL_DOWN_MAX_M == 2
    assert set(SM110_DOWN_MIN_M.keys()) == set(SM100_DOWN_MIN_M.keys())
    assert all(v >= 256 for v in SM110_DOWN_MIN_M.values())
    assert QWEN4_EXP_GEMM_PLANS_BY_CAPABILITY[(11, 0)] is QWEN4_EXP_SM110_GEMM_PLANS
    assert len(QWEN4_EXP_SM110_GEMM_PLANS) >= 15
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
    monkeypatch.setattr(
        mtp, "current_platform", _fake_platform(is_cuda=True, cap=cap)
    )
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
        onvfp4.Nvfp4OnlineMoEMethod.default_activation_quant_key()
        == kNvfp4DynamicToken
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

    monkeypatch.setattr(
        fa_utils, "get_flash_attn_version", lambda **kw: 4
    )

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

    for m in (1, 2):
        xn = torch.randn(m, hd, device="cuda", dtype=torch.bfloat16) * 0.5
        w_down = (
            torch.randn(rank + hc_count, hd, device="cuda", dtype=torch.bfloat16)
            * 0.02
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
        q = (torch.randn(1, seqlen, 8, d, device="cuda") * 0.5).to(
            torch.float8_e4m3fn
        )
        k = (torch.randn(1, seqlen, 2, d, device="cuda") * 0.5).to(
            torch.float8_e4m3fn
        )
        v = (torch.randn(1, seqlen, 2, d, device="cuda") * 0.5).to(
            torch.float8_e4m3fn
        )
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
        ref = F.scaled_dot_product_attention(qf, kf, vf, is_causal=True).transpose(
            1, 2
        )
        _assert_numerics(
            out,
            ref,
            atol=0.15,
            rtol=0.10,
            min_cos=0.995,
            max_row_rel=0.08,
            label=f"FA4 FP8 S={seqlen} D={d}",
        )
