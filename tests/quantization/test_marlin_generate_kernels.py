# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import subprocess
import sys
from pathlib import Path

import pytest

GEN_SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "csrc"
    / "quantization"
    / "marlin"
    / "generate_kernels.py"
)


@pytest.mark.parametrize(
    ("spec", "expected_a", "expected_b"),
    [
        (None, {"float16", "bfloat16"}, {"u4", "u4b8", "u8b128", "fe4m3fn", "fe2m1f"}),
        ("bfloat16:fe2m1f", {"bfloat16"}, {"fe2m1f"}),
        ("bf16:nvfp4;bf16:fp8", {"bfloat16"}, {"fe2m1f", "fe4m3fn"}),
        ("fe2m1f", {"float16", "bfloat16"}, {"fe2m1f"}),
        ("fp16:u4,bf16:u8b128", {"float16", "bfloat16"}, {"u4", "u8b128"}),
    ],
)
def test_marlin_generate_kernels_dtype_filter(
    tmp_path: Path, spec: str | None, expected_a: set[str], expected_b: set[str]
) -> None:
    cmd = [sys.executable, str(GEN_SCRIPT), "11.0a,12.0a", str(tmp_path)]
    if spec is not None:
        cmd.append(f"--dtypes={spec}")
    subprocess.check_call(cmd)

    cu_files = sorted(p.name for p in tmp_path.glob("*.cu"))
    selector = (tmp_path / "kernel_selector.h").read_text()

    assert cu_files
    seen_a = {f.removesuffix(".cu").split("_")[2] for f in cu_files}
    seen_b = {f.removesuffix(".cu").split("_")[3] for f in cu_files}
    assert seen_a == expected_a
    assert seen_b == expected_b

    for b_type in ("kU4", "kU4B8", "kU8B128", "kFE4M3fn", "kFE2M1f"):
        in_selector = f"b_type == vllm::{b_type}" in selector
        in_cu = b_type[1:].lower() in seen_b
        assert in_selector == in_cu


@pytest.mark.parametrize("bad_spec", ["bogus", "bf16:bogus", "fp32:fe2m1f", "u4:bf16"])
def test_marlin_generate_kernels_invalid_dtype_filter(
    tmp_path: Path, bad_spec: str
) -> None:
    res = subprocess.run(
        [
            sys.executable,
            str(GEN_SCRIPT),
            "12.0a",
            str(tmp_path),
            f"--dtypes={bad_spec}",
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode != 0
    assert "ValueError" in res.stderr
