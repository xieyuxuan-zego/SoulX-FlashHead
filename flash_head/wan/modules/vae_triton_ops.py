"""Fused RMSNorm + SiLU for WanVAE channels_last_3d tensors.

The WanVAE decoder/encoder applies ``RMS_norm`` (no affine bias by default)
followed by ``nn.SiLU`` on channels_last_3d tensors.  The eager sequence makes
several full-tensor passes (square/reduce/normalize/scale/gamma/zero-bias/SiLU).
This kernel reads the channels_last_3d tensor once, computes the L2 norm over
the contiguous channel dimension in fp32 with the same ``eps=1e-12`` clamp as
``F.normalize``, applies ``sqrt(C) * gamma`` (and optional bias), applies SiLU,
and writes the result once back in the input dtype and layout.
"""

import torch
import triton
import triton.language as tl


# Static launch configurations keyed by channel count (tuned on RTX 4090).
# Values are (BLOCK_M, num_warps); BLOCK_C is next_power_of_2(C).
STATIC_CFG = {
    96: (2, 2),
    192: (2, 8),
    384: (8, 8),
}


@triton.jit
def _rmsnorm_silu_kernel(
    X, GAMMA, BIAS, Y, M,
    C: tl.constexpr, BLOCK_C: tl.constexpr, BLOCK_M: tl.constexpr,
    HAS_BIAS: tl.constexpr, SCALE: tl.constexpr, EPS: tl.constexpr,
    IS_BF16: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_C)
    mask = (rows[:, None] < M) & (cols[None, :] < C)
    offs = rows[:, None] * C + cols[None, :]
    x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    sumsq = tl.sum(x * x, axis=1)
    # F.normalize computes the L2 norm in fp32 then stores the bf16/fp16 result;
    # replicate the eager elementwise rounding points so the fused output is
    # numerically identical to RMS_norm + SiLU (all arithmetic is fp32).
    denom = tl.maximum(tl.sqrt(sumsq), EPS)
    gamma = tl.load(GAMMA + cols, mask=cols < C, other=0.0).to(tl.float32)
    bias = tl.load(BIAS + cols, mask=cols < C, other=0.0).to(tl.float32) if HAS_BIAS else 0.0
    if IS_BF16:
        denom = denom.to(tl.bfloat16).to(tl.float32)
        normed = (x / denom[:, None]).to(tl.bfloat16).to(tl.float32)
        scaled = (normed * SCALE).to(tl.bfloat16).to(tl.float32)
        y = (scaled * gamma[None, :]).to(tl.bfloat16).to(tl.float32)
        if HAS_BIAS:
            y = (y + bias[None, :]).to(tl.bfloat16).to(tl.float32)
        out = (y * tl.sigmoid(y)).to(tl.bfloat16)
    else:
        denom = denom.to(tl.float16).to(tl.float32)
        normed = (x / denom[:, None]).to(tl.float16).to(tl.float32)
        scaled = (normed * SCALE).to(tl.float16).to(tl.float32)
        y = (scaled * gamma[None, :]).to(tl.float16).to(tl.float32)
        if HAS_BIAS:
            y = (y + bias[None, :]).to(tl.float16).to(tl.float32)
        out = (y * tl.sigmoid(y)).to(tl.float16)
    tl.store(Y + offs, out, mask=mask)


def can_fuse(x, gamma, bias=None):
    """Whether x/gamma/bias can take the fused channels_last_3d kernel."""
    if not torch.is_tensor(x) or not x.is_cuda or x.dim() != 5:
        return False
    if x.dtype not in (torch.float16, torch.bfloat16):
        return False
    if torch.is_grad_enabled():
        return False
    if not torch.is_tensor(gamma) or gamma.numel() != x.shape[1]:
        return False
    if torch.is_tensor(bias) and bias.numel() != x.shape[1]:
        return False
    block_c = triton.next_power_of_2(x.shape[1])
    return 0 < block_c <= 1024 and x.numel() > 0


def fused_rmsnorm_silu(x, gamma, bias=None, scale=None, eps=1e-12,
                       block_m=None, num_warps=None):
    """Return SiLU(normalize(x, dim=1) * scale * gamma + bias) on CUDA.

    x: [B, C, T, H, W], bf16/fp16, channels_last_3d (or any layout; converted).
    gamma: [C]; bias: [C] tensor, scalar tensor, or None/0.0 (skipped).
    """
    if not can_fuse(x, gamma, bias):
        raise ValueError("unsupported fused_rmsnorm_silu input")
    c = x.shape[1]
    if scale is None:
        scale = float(c) ** 0.5
    gamma_t = gamma.contiguous()
    has_bias = torch.is_tensor(bias) and bias.numel() > 0
    bias_t = bias.contiguous() if has_bias else gamma_t

    x_cl = x
    if not x.is_contiguous(memory_format=torch.channels_last_3d):
        x_cl = x.contiguous(memory_format=torch.channels_last_3d)
    out = torch.empty(
        x_cl.shape, device=x_cl.device, dtype=x_cl.dtype,
        memory_format=torch.channels_last_3d,
    )
    block_c = triton.next_power_of_2(c)
    if block_m is None or num_warps is None:
        cfg_bm, cfg_warps = STATIC_CFG.get(c, (max(1, min(32, 2048 // block_c)), 4))
        if block_m is None:
            block_m = cfg_bm
        if num_warps is None:
            num_warps = cfg_warps
    m = x_cl.numel() // c
    grid = (triton.cdiv(m, block_m),)
    is_bf16 = x_cl.dtype == torch.bfloat16
    _rmsnorm_silu_kernel[grid](
        x_cl, gamma_t, bias_t, out, m,
        C=c, BLOCK_C=block_c, BLOCK_M=block_m,
        HAS_BIAS=has_bias, SCALE=float(scale), EPS=float(eps),
        IS_BF16=is_bf16, num_warps=num_warps,
    )
    return out


def rmsnorm_silu_or_none(x, gamma, bias=None, scale=None, eps=1e-12):
    """Try the fused kernel, returning None when unsupported (eager fallback)."""
    if not can_fuse(x, gamma, bias):
        return None
    return fused_rmsnorm_silu(x, gamma, bias, scale=scale, eps=eps)
