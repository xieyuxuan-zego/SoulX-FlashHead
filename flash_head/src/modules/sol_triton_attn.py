# Copyright 2024-2025 The Spark-H3 / Sol-Attn / Sol-Engine Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# This file extracts the minimal, self-contained pointer-based Triton path
# from Spark-H3 / Sol-Attn / Sol-Engine
# ``sol_attn/triton_ref/{fwd.py,preprocess.py}`` (Apache License 2.0).
# It intentionally has no CuTe, cuda-python, tensor-descriptor or external
# Spark-H3 path dependency and runs with PyTorch + Triton 3.2.0 on SM80+ GPUs.
"""Pure Triton sparse self-attention (Sol-Attn pointer path) and policy helpers."""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl


BLOCK = 64
GROUP = 32
HEAD_DIM = 128
SUMMARY_PAD = 64
THRESHOLD_GROUP_SIZE = 64
MIN_SOL_TOKENS = 128

DEFAULT_SELF_ATTN_MODE = "sage"
DEFAULT_SOL_TAU = 1.0
DEFAULT_SOL_GUARD = "guard"
VALID_SELF_ATTN_MODES = ("sage", "sol_triton")
VALID_SOL_GUARDS = ("step0only", "guard", "all")


@dataclass(frozen=True)
class SelfAttnConfig:
    mode: str
    tau: float
    guard: str


def self_attn_mode() -> str:
    raw = os.environ.get("FLASHHEAD_SELF_ATTN_MODE", DEFAULT_SELF_ATTN_MODE)
    mode = str(raw).strip().lower()
    if mode not in VALID_SELF_ATTN_MODES:
        raise RuntimeError(
            "unknown FLASHHEAD_SELF_ATTN_MODE=%r (allowed %s)"
            % (raw, VALID_SELF_ATTN_MODES)
        )
    return mode


def sol_tau() -> float:
    raw = os.environ.get("FLASHHEAD_SOL_TAU", str(DEFAULT_SOL_TAU))
    try:
        tau = float(raw)
    except (TypeError, ValueError):
        raise RuntimeError(
            "invalid FLASHHEAD_SOL_TAU=%r (expected positive finite float)" % (raw,)
        )
    if not math.isfinite(tau) or tau <= 0.0:
        raise RuntimeError(
            "invalid FLASHHEAD_SOL_TAU=%r (expected positive finite float)" % (raw,)
        )
    return tau


def sol_guard() -> str:
    raw = os.environ.get("FLASHHEAD_SOL_GUARD", DEFAULT_SOL_GUARD)
    guard = str(raw).strip().lower()
    if guard not in VALID_SOL_GUARDS:
        raise RuntimeError(
            "unknown FLASHHEAD_SOL_GUARD=%r (allowed %s)"
            % (raw, VALID_SOL_GUARDS)
        )
    return guard


def read_self_attn_config() -> SelfAttnConfig:
    """Read and validate all self-attention environment switches."""
    return SelfAttnConfig(mode=self_attn_mode(), tau=sol_tau(), guard=sol_guard())


def is_dense_self_attn(
    step_idx: Optional[int],
    layer_idx: Optional[int],
    num_layers: Optional[int],
    mode: str,
    guard: str,
) -> bool:
    """Return True when the policy selects SageAttention (dense) for this call."""
    if mode not in VALID_SELF_ATTN_MODES:
        raise RuntimeError(
            "unknown self attention mode %r (allowed %s)"
            % (mode, VALID_SELF_ATTN_MODES)
        )
    if guard not in VALID_SOL_GUARDS:
        raise RuntimeError(
            "unknown sol guard %r (allowed %s)" % (guard, VALID_SOL_GUARDS)
        )
    if mode == "sage":
        return True
    if guard == "all":
        return False
    if step_idx is None:
        return True
    step = int(step_idx)
    if guard == "step0only":
        return step <= 0
    # guard: Step 0 all dense plus first/last two layers dense on later steps.
    if step <= 0:
        return True
    if layer_idx is None or num_layers is None:
        return True
    n = int(num_layers)
    guarded = (0, max(0, n - 2), max(0, n - 1))
    return int(layer_idx) in guarded


def can_use_sol_triton(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> bool:
    """Cheap eligibility check; invalid shapes/dtypes fall back to SageAttention."""
    try:
        if not (torch.is_tensor(q) and torch.is_tensor(k) and torch.is_tensor(v)):
            return False
        if q.ndim != 4 or q.shape != k.shape or q.shape != v.shape:
            return False
        if q.shape[1] < MIN_SOL_TOKENS or q.shape[3] != HEAD_DIM:
            return False
        if any(t.dtype != torch.bfloat16 for t in (q, k, v)):
            return False
        if not q.is_cuda or k.device != q.device or v.device != q.device:
            return False
        if not (q.is_contiguous() and k.is_contiguous() and v.is_contiguous()):
            return False
        if torch.cuda.get_device_capability(q.device)[0] < 8:
            return False
        return True
    except Exception:
        return False


def _validate_inputs(q, k, v, tau, force_local_blocks):
    if not (torch.is_tensor(q) and torch.is_tensor(k) and torch.is_tensor(v)):
        raise TypeError("q, k, and v must be torch.Tensor")
    if q.ndim != 4 or q.shape != k.shape or q.shape != v.shape:
        raise ValueError("q, k, and v must share shape [B, T, H, 128]")
    if q.shape[1] < MIN_SOL_TOKENS:
        raise ValueError(
            "sol_triton_attn requires T >= %d tokens, got %d"
            % (MIN_SOL_TOKENS, int(q.shape[1]))
        )
    if q.shape[3] != HEAD_DIM:
        raise ValueError(
            "sol_triton_attn requires head_dim == %d, got %d"
            % (HEAD_DIM, int(q.shape[3]))
        )
    if any(t.dtype != torch.bfloat16 for t in (q, k, v)):
        raise TypeError("q, k, and v must use torch.bfloat16")
    if q.device.type != "cuda" or k.device != q.device or v.device != q.device:
        raise ValueError("q, k, and v must be on the same CUDA device")
    if not (q.is_contiguous() and k.is_contiguous() and v.is_contiguous()):
        raise ValueError("q, k, and v must be contiguous BTHD tensors")
    arch = torch.cuda.get_device_capability(q.device)
    if arch[0] < 8:
        raise RuntimeError(
            "sol_triton_attn requires compute capability >= 8.0, got SM%d%d"
            % (arch[0], arch[1])
        )
    tau = float(tau)
    if not math.isfinite(tau):
        raise RuntimeError("sol_triton_attn tau must be finite, got %r" % (tau,))
    if not isinstance(force_local_blocks, bool):
        raise TypeError("force_local_blocks must be a bool")


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=warps, num_stages=stages)
        for warps in (4, 8)
        for stages in (1, 2)
    ],
    key=["T"],
)
@triton.jit
def _reduce_kv_kernel(
    k,
    v,
    kc,
    vc,
    T,
    TP,
    NPAD,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    block, batch_head = tl.program_id(0), tl.program_id(1)
    batch, head = batch_head // H, batch_head % H
    tokens = block * BLOCK + tl.arange(0, BLOCK)
    dims = tl.arange(0, D)
    valid = tokens < T
    offsets = (
        ((batch * TP + tokens[:, None]).to(tl.int64) * H + head) * D
        + dims[None, :]
    )
    k_values = tl.load(k + offsets, mask=valid[:, None], other=0.0)
    v_values = tl.load(v + offsets, mask=valid[:, None], other=0.0)
    block_len = tl.minimum(BLOCK, T - block * BLOCK).to(tl.float32)
    summary_offsets = (
        ((batch * NPAD + block) * H + head) * D + dims
    )
    tl.store(kc + summary_offsets, tl.sum(k_values, axis=0) / block_len)
    tl.store(vc + summary_offsets, tl.sum(v_values, axis=0))


@triton.jit
def _reduce_kc_stats_kernel(
    kc,
    kc_mean,
    kc_var_diag,
    NPAD,
    H: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    GROUP: tl.constexpr,
):
    batch_head = tl.program_id(0)
    batch, head = batch_head // H, batch_head % H
    blocks = tl.max_contiguous(tl.arange(0, GROUP), GROUP)
    dims = tl.arange(0, D)
    total = tl.zeros((D,), dtype=tl.float32)
    total_sq = tl.zeros((D,), dtype=tl.float32)
    count = tl.full((), 0.0, dtype=tl.float32)
    for start in range(0, N, GROUP):
        block_indices = start + blocks
        valid = block_indices < N
        offsets = (
            ((batch * NPAD + block_indices[:, None]) * H + head) * D
            + dims[None, :]
        )
        values = tl.load(
            kc + offsets,
            mask=valid[:, None],
            other=0.0,
        ).to(tl.float32)
        total += tl.sum(values, axis=0)
        total_sq += tl.sum(values * values, axis=0)
        count += tl.sum(valid.to(tl.float32), axis=0)
    mean = total / count
    variance = tl.maximum(total_sq / count - mean * mean, 0.0)
    tl.store(kc_mean + batch_head * D + dims, mean)
    tl.store(kc_var_diag + batch_head * D + dims, variance)


@triton.jit
def _compute_diag_threshold_kernel(
    q,
    kc_mean,
    kc_var_diag,
    threshold,
    scale,
    T,
    TP,
    H: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    TAU: tl.constexpr,
):
    q_block, batch_head = tl.program_id(0), tl.program_id(1)
    batch, head = batch_head // H, batch_head % H
    tokens = q_block * BLOCK + tl.arange(0, BLOCK)
    dims = tl.arange(0, D)
    valid = tokens < T
    offsets = (
        ((batch * TP + tokens[:, None]).to(tl.int64) * H + head) * D
        + dims[None, :]
    )
    q_values = tl.load(q + offsets, mask=valid[:, None], other=0.0)
    q_len = tl.minimum(BLOCK, T - q_block * BLOCK).to(tl.float32)
    q_centroid = tl.sum(q_values.to(tl.float32), axis=0) / q_len
    mean_kc = tl.load(kc_mean + batch_head * D + dims)
    var_kc = tl.load(kc_var_diag + batch_head * D + dims)
    log2_scale = scale * 1.4426950408889634
    mean = tl.sum(q_centroid * mean_kc, axis=0) * log2_scale
    variance = tl.sum(
        q_centroid * q_centroid * var_kc,
        axis=0,
    ) * (log2_scale * log2_scale)
    std = tl.sqrt(tl.maximum(variance, 0.0) + 1.0e-6)
    tl.store(
        threshold + (batch * N + q_block) * H + head,
        mean + TAU * std,
    )


@triton.autotune(
    configs=[
        triton.Config({"BV": 128}, num_warps=4, num_stages=1),
        triton.Config({"BV": 128}, num_warps=8, num_stages=1),
        triton.Config({"BV": 128}, num_warps=4, num_stages=2),
        triton.Config({"BV": 64}, num_warps=4, num_stages=1),
    ],
    key=["T"],
)
@triton.jit
def _forward_ptr(
    q_ptr,
    k_ptr,
    v_ptr,
    kc_ptr,
    vc_ptr,
    threshold_ptr,
    o_ptr,
    scale,
    T,
    NPAD,
    FORCE_LOCAL_BLOCKS: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    NT: tl.constexpr,
    BV: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
):
    v_tile, q_block, batch_head = (
        tl.program_id(0),
        tl.program_id(1),
        tl.program_id(2),
    )
    batch, head = batch_head // H, batch_head % H
    group_offsets = tl.max_contiguous(
        tl.arange(0, GROUP_SIZE),
        GROUP_SIZE,
    )
    token_offsets = tl.max_contiguous(
        tl.arange(0, BLOCK_SIZE),
        BLOCK_SIZE,
    )
    dims = tl.arange(0, D)
    value_dims = v_tile * BV + tl.arange(0, BV)
    q_tokens = q_block * BLOCK_SIZE + token_offsets
    q_valid = q_tokens < T
    q_offsets = (
        ((batch * T + q_tokens[:, None]).to(tl.int64) * H + head) * D
        + dims[None, :]
    )
    q = tl.load(q_ptr + q_offsets, mask=q_valid[:, None], other=0.0)
    q_len = tl.minimum(BLOCK_SIZE, T - q_block * BLOCK_SIZE).to(tl.float32)

    output = tl.zeros([BLOCK_SIZE, BV], dtype=tl.float32)
    row_sum = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    row_max = tl.full((BLOCK_SIZE,), -float("inf"), tl.float32)
    scale_log2 = scale * 1.4426950408889634
    route_threshold = tl.load(
        threshold_ptr + (batch * NT + q_block) * H + head
    )

    for group_start in range(0, NT, GROUP_SIZE):
        block_indices = group_start + group_offsets
        valid = block_indices < NT
        kc_offsets = (
            ((batch * NPAD + block_indices[:, None]) * H + head) * D
            + dims[None, :]
        )
        vc_offsets = (
            ((batch * NPAD + block_indices[:, None]) * H + head) * D
            + value_dims[None, :]
        )
        kc = tl.load(kc_ptr + kc_offsets)
        vc = tl.load(vc_ptr + vc_offsets)
        scores = tl.dot(q, kc.T).to(tl.float32) * scale_log2
        exact = (
            (tl.sum(scores, axis=0) / q_len > route_threshold)
            | (FORCE_LOCAL_BLOCKS & (tl.abs(q_block - block_indices) <= 1))
        )
        exact = exact & valid

        approximate = valid & ~exact
        has_approximate = tl.sum(approximate.to(tl.int32), axis=0) > 0
        approximate_scores = tl.where(
            approximate[None, :],
            scores,
            -float("inf"),
        )
        safe_scores = tl.where(has_approximate, approximate_scores, 0.0)
        config_max = tl.maximum(row_max, tl.max(safe_scores, axis=1))
        new_max = tl.where(has_approximate, config_max, row_max)
        alpha = tl.math.exp2(
            tl.where(has_approximate, row_max - new_max, 0.0)
        )
        probability = tl.math.exp2(
            safe_scores
            - tl.where(has_approximate, new_max, 0.0)[:, None]
        )
        probability = tl.where(
            has_approximate & approximate[None, :],
            probability,
            0.0,
        )
        output = output * alpha[:, None] + tl.dot(
            probability.to(vc.dtype),
            vc,
        )
        lengths = tl.minimum(
            BLOCK_SIZE,
            tl.maximum(0, T - block_indices * BLOCK_SIZE),
        ).to(tl.float32)
        row_sum = row_sum * alpha + tl.sum(
            probability * lengths[None, :],
            axis=1,
        )
        row_max = new_max

        exact_offsets = tl.where(exact, group_offsets, GROUP_SIZE)
        num_exact = tl.sum(exact.to(tl.int32), axis=0)
        for _ in range(num_exact):
            offset = tl.min(exact_offsets)
            block = group_start + offset
            exact_offsets = tl.where(
                group_offsets == offset,
                GROUP_SIZE,
                exact_offsets,
            )
            kv_tokens = block * BLOCK_SIZE + token_offsets
            kv_valid = kv_tokens < T
            k_offsets = (
                ((batch * T + kv_tokens[:, None]).to(tl.int64) * H + head)
                * D
                + dims[None, :]
            )
            k = tl.load(
                k_ptr + k_offsets,
                mask=kv_valid[:, None],
                other=0.0,
            )
            exact_scores = tl.dot(q, k.T).to(tl.float32) * scale_log2
            exact_scores += tl.where(
                kv_valid[None, :],
                0.0,
                -float("inf"),
            )
            new_max = tl.maximum(row_max, tl.max(exact_scores, axis=1))
            alpha = tl.math.exp2(row_max - new_max)
            exact_probability = tl.math.exp2(
                exact_scores - new_max[:, None]
            )
            row_sum = row_sum * alpha + tl.sum(
                exact_probability,
                axis=1,
            )
            v_offsets = (
                ((batch * T + kv_tokens[:, None]).to(tl.int64) * H + head)
                * D
                + value_dims[None, :]
            )
            v = tl.load(
                v_ptr + v_offsets,
                mask=kv_valid[:, None],
                other=0.0,
            )
            output = output * alpha[:, None] + tl.dot(
                exact_probability.to(v.dtype),
                v,
            )
            row_max = new_max

    output_offsets = (
        ((batch * T + q_tokens[:, None]).to(tl.int64) * H + head) * D
        + value_dims[None, :]
    )
    tl.store(
        o_ptr + output_offsets,
        (output / row_sum[:, None]).to(tl.bfloat16),
        mask=q_valid[:, None],
    )


def _reduce_kv(k: torch.Tensor, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    batch, tokens, heads, head_dim = k.shape
    blocks = triton.cdiv(tokens, BLOCK)
    padded_blocks = triton.cdiv(blocks, SUMMARY_PAD) * SUMMARY_PAD
    kc = torch.zeros(
        (batch, padded_blocks, heads, head_dim),
        device=k.device,
        dtype=torch.bfloat16,
    )
    vc = torch.zeros_like(kc)
    _reduce_kv_kernel[(blocks, batch * heads)](
        k,
        v,
        kc,
        vc,
        tokens,
        tokens,
        padded_blocks,
        heads,
        head_dim,
        BLOCK,
    )
    return kc, vc


def _compute_diag_threshold(
    q: torch.Tensor,
    kc: torch.Tensor,
    tau: float,
    scale: float,
) -> torch.Tensor:
    batch, tokens, heads, head_dim = q.shape
    blocks = triton.cdiv(tokens, BLOCK)
    batch_heads = batch * heads
    kc_mean = torch.empty(
        (batch_heads, head_dim),
        device=q.device,
        dtype=torch.float32,
    )
    kc_var_diag = torch.empty_like(kc_mean)
    threshold = torch.empty(
        (batch, blocks, heads),
        device=q.device,
        dtype=torch.float32,
    )
    _reduce_kc_stats_kernel[(batch_heads,)](
        kc,
        kc_mean,
        kc_var_diag,
        kc.shape[1],
        heads,
        blocks,
        head_dim,
        THRESHOLD_GROUP_SIZE,
        num_warps=4,
        num_stages=2,
    )
    _compute_diag_threshold_kernel[(blocks, batch_heads)](
        q,
        kc_mean,
        kc_var_diag,
        threshold,
        scale,
        tokens,
        tokens,
        heads,
        blocks,
        head_dim,
        BLOCK,
        tau,
        num_warps=4,
        num_stages=2,
    )
    return threshold


def _prepare(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tau: float,
    scale: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    kc, vc = _reduce_kv(k, v)
    threshold = _compute_diag_threshold(q, kc, tau, scale)
    return kc, vc, threshold


def sol_triton_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tau: float = 1.0,
    force_local_blocks: bool = True,
) -> torch.Tensor:
    """Run pointer-based pure Triton Sol-Attn on contiguous BF16 BTHD inputs.

    q/k/v: [B, T, H, 128] contiguous BF16 CUDA (T >= 128); returns same shape.
    """
    _validate_inputs(q, k, v, tau, force_local_blocks)
    scale = HEAD_DIM ** -0.5
    tau = float(tau)
    batch, tokens, heads, head_dim = q.shape
    blocks = triton.cdiv(tokens, BLOCK)
    kc, vc, threshold = _prepare(q, k, v, tau, scale)
    output = torch.empty_like(v)
    grid = lambda meta: (head_dim // meta["BV"], blocks, batch * heads)
    _forward_ptr[grid](
        q,
        k,
        v,
        kc,
        vc,
        threshold,
        output,
        scale,
        tokens,
        kc.shape[1],
        FORCE_LOCAL_BLOCKS=bool(force_local_blocks),
        H=heads,
        D=head_dim,
        NT=blocks,
        BLOCK_SIZE=BLOCK,
        GROUP_SIZE=GROUP,
    )
    return output


__all__ = [
    "BLOCK",
    "GROUP",
    "HEAD_DIM",
    "MIN_SOL_TOKENS",
    "SelfAttnConfig",
    "can_use_sol_triton",
    "is_dense_self_attn",
    "read_self_attn_config",
    "self_attn_mode",
    "sol_guard",
    "sol_tau",
    "sol_triton_attn",
]
