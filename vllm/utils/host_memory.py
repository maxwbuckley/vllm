# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host memory registration for CUDA/HIP/XPU DMA transfers, and core dump exclusion."""

import ctypes
import functools
import math
import mmap
import weakref
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary

logger = init_logger(__name__)

HOST_REGISTER_CHUNK_BYTES = 256 << 30


def exclude_from_core_dump(mmap_obj: mmap.mmap) -> None:
    """Leave the mapping out of core dumps (MADV_DONTDUMP, Linux 3.4+).

    A CPU KV cache can be hundreds of GiB, so a crashing worker would
    otherwise write all of it to disk. Failure only costs a larger dump.
    """
    madv_dontdump = getattr(mmap, "MADV_DONTDUMP", None)
    if madv_dontdump is None:
        return
    try:
        mmap_obj.madvise(madv_dontdump)
    except OSError as e:
        logger.warning(
            "MADV_DONTDUMP failed; core dumps will include the CPU KV cache: %s", e
        )


@functools.cache
def _cudart() -> "CudaRTLibrary":
    # torch.cuda.cudart() has no cudaGetLastError to drain a failure with.
    from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary

    return CudaRTLibrary()


def register_host_range(ptr: int, nbytes: int) -> int:
    """Register a host range; return the error code, clearing it on failure
    so the next kernel launch check does not raise it."""
    if current_platform.is_xpu():
        return 0 if torch.ops._C.xpu_host_register(ptr, nbytes) else 1
    cudart = _cudart()
    err = cudart.cudaHostRegister(ptr, nbytes, 0)
    if err != 0:
        cudart.cudaGetLastError()
    return err


def unregister_host_range(ptr: int) -> int:
    """Unregister a range from register_host_range; return the error code."""
    if current_platform.is_xpu():
        return 0 if torch.ops._C.xpu_host_unregister(ptr) else 1
    cudart = _cudart()
    err = cudart.cudaHostUnregister(ptr)
    if err != 0:
        cudart.cudaGetLastError()
    return err


def host_error_text(err: int) -> str:
    """Describe an error code returned by the (un)register helpers."""
    if current_platform.is_xpu():
        return f"xpu_host_(un)register failed (code={err})"
    return f"{_cudart().cudaGetErrorString(ctypes.c_int(err))} (code={err})"


def pin_tensor(tensor: torch.Tensor) -> None:
    """Register one CPU range, bypassing the caching host allocator's rounding."""
    if (err := register_host_range(tensor.data_ptr(), tensor.nbytes)) != 0:
        raise RuntimeError(f"Host memory registration failed: {host_error_text(err)}.")


def unpin_tensor(tensor: torch.Tensor) -> None:
    """Unregister exactly the range passed to pin_tensor."""
    if (err := unregister_host_range(tensor.data_ptr())) != 0:
        raise RuntimeError(
            f"Host memory unregistration failed: {host_error_text(err)}."
        )


def host_registration_ranges(
    tensor_sizes: list[int],
    num_blocks: int,
    total_size: int,
    max_chunk_bytes: int = HOST_REGISTER_CHUNK_BYTES,
    *,
    page_size: int = mmap.PAGESIZE,
) -> tuple[tuple[int, int], ...]:
    """Split a shared pool without bisecting any tensor's host block.

    Keep registration boundaries aligned to the backing pages. CUDA batch
    copies reject descriptors spanning adjacent registrations.
    """
    if total_size % page_size:
        raise ValueError("Host pool must be page aligned.")
    if max_chunk_bytes < page_size:
        raise ValueError("Host registration chunks must span at least one page.")

    tensors: list[tuple[int, int, int]] = []
    tensor_start = 0
    for tensor_size in tensor_sizes:
        if tensor_size % num_blocks:
            raise ValueError(
                f"Host tensor size {tensor_size} is not divisible by "
                f"{num_blocks} blocks."
            )
        tensor_end = tensor_start + tensor_size
        tensors.append((tensor_start, tensor_end, tensor_size // num_blocks))
        tensor_start = tensor_end
    if tensor_start > total_size:
        raise ValueError("Host tensors exceed the shared host pool.")

    def last_safe_boundary(lower: int, upper: int) -> int | None:
        best = None
        for start, end, block_bytes in tensors:
            first_block = max(0, (lower - start) // block_bytes + 1)
            last_block = min(num_blocks, (min(upper, end) - start) // block_bytes)
            if first_block > last_block:
                continue
            divisor = math.gcd(block_bytes, page_size)
            if start % divisor:
                continue
            period = page_size // divisor
            if period == 1:
                residue = 0
            else:
                # Find block boundaries that are also backing-page boundaries.
                residue = (
                    (-start // divisor) * pow(block_bytes // divisor, -1, period)
                ) % period
            block = last_block - (last_block - residue) % period
            if block >= first_block:
                candidate = start + block * block_bytes
                best = candidate if best is None else max(best, candidate)

        if upper >= tensor_start:
            candidate = upper // page_size * page_size
            if candidate >= tensor_start and candidate > lower:
                best = candidate if best is None else max(best, candidate)
        return best

    ranges: list[tuple[int, int]] = []
    start = 0
    while total_size - start > max_chunk_bytes:
        end = last_safe_boundary(start, start + max_chunk_bytes)
        if end is None:
            raise ValueError(
                "No block and page boundary fits the registration chunk limit."
            )
        ranges.append((start, end))
        start = end
    ranges.append((start, total_size))
    return tuple(ranges)


# Retain mappings whose CUDA unregistration failed so the OS does not unmap or
# reuse virtual addresses that CUDA still tracks as registered.
_LEAKED_REGISTERED_MAPPINGS: list[mmap.mmap] = []


def _unregister_registered_mmap(mapping: mmap.mmap, pointer: int) -> None:
    """Drain GPU readers, unregister `pointer`, and release `mapping`."""
    try:
        if torch.cuda.is_initialized():
            torch.accelerator.synchronize()
        err = unregister_host_range(pointer)
    except Exception as exc:
        logger.debug("cudaHostUnregister of UMA buffer failed: %s", exc)
        _LEAKED_REGISTERED_MAPPINGS.append(mapping)
        return
    if err != 0:
        logger.warning(
            "cudaHostUnregister of UMA buffer failed: %s", host_error_text(err)
        )
        _LEAKED_REGISTERED_MAPPINGS.append(mapping)


def alloc_registered_host_cpu_tensor(
    size: int | Sequence[int], dtype: torch.dtype
) -> torch.Tensor | None:
    """Allocate a zeroed CPU tensor backed by `cudaHostRegister` on SM110.

    Per the CUDA for Tegra application note (cf. `host_pinned_kv.py`), memory
    from `cudaHostAlloc` (`pin_memory=True`) is uncached in the iGPU L2 cache,
    whereas `cudaHostRegister` memory is L2-cached with full CPU coherency.
    Returns None on non-SM110 platforms or if registration fails so callers
    can fall back to `pin_memory=True`.
    """
    if not (
        current_platform.is_cuda()
        and torch.cuda.is_initialized()
        and current_platform.is_device_capability(110)
    ):
        return None
    shape = (size,) if isinstance(size, int) else tuple(size)
    numel = 1
    for dim in shape:
        numel *= dim
    nbytes = numel * dtype.itemsize
    if nbytes == 0:
        return None
    page_size = mmap.PAGESIZE
    alloc_bytes = ((nbytes + page_size - 1) // page_size) * page_size
    try:
        mapping = mmap.mmap(
            -1, alloc_bytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS
        )
        mapping.madvise(mmap.MADV_DONTFORK)
        exclude_from_core_dump(mapping)
        owner = np.frombuffer(mapping, dtype=np.uint8)
        ptr = owner.ctypes.data
        err = register_host_range(ptr, alloc_bytes)
    except (AssertionError, AttributeError, OSError, RuntimeError) as exc:
        logger.debug("UMA host buffer registration unavailable: %s", exc)
        return None
    if err != 0:
        logger.debug(
            "cudaHostRegister of UMA buffer failed (%s); falling back to pin_memory.",
            host_error_text(err),
        )
        # Do not call mapping.close() while `owner` holds an exported buffer;
        # dropping both references unmaps cleanly via refcounting.
        return None
    finalizer = weakref.finalize(owner, _unregister_registered_mmap, mapping, ptr)
    finalizer.atexit = False  # type: ignore[misc]
    buf = torch.from_numpy(owner[:nbytes])
    if not buf.is_pinned():
        logger.debug("CUDA did not pin registered UMA buffer; using pin_memory.")
        return None
    return buf.view(dtype).view(shape)
