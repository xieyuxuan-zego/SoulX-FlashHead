"""FP16 Tensor Core accumulation for VAE decoder convolutions."""

import copy
import torch
import triton
import triton.language as tl

# Fixed-shape launch configurations for the 768x1024 Pro VAE decode shapes.
# The autotuned baseline spent ~120 s on first-call Triton autotuning; these
# static configs trade a small steady-state cost for faster startup.
CONV_CFG = (128, 128, 32, 0, 8, 3)      # BM, BN, BK, GROUP_M, num_warps, num_stages
UPSAMPLE_CFG = (128, 128, 32, 0, 8, 3)

_STATS = {
    "fused_cached_calls": 0,
    "legacy_fp16conv_calls": 0,
    "upsample_calls": 0,
    "pad_counts": [0, 0, 0],
}


def reset_stats():
    _STATS["fused_cached_calls"] = 0
    _STATS["legacy_fp16conv_calls"] = 0
    _STATS["upsample_calls"] = 0
    _STATS["pad_counts"] = [0, 0, 0]


def get_stats():
    out = copy.deepcopy(_STATS)
    out["conv_cfg"] = list(CONV_CFG)
    out["upsample_cfg"] = list(UPSAMPLE_CFG)
    return out


@triton.autotune(
    configs=[
        triton.Config({"BM": 64, "BN": 64, "BK": 32, "GROUP_M": 0}, num_warps=4, num_stages=3),
        triton.Config({"BM": 128, "BN": 64, "BK": 32, "GROUP_M": 0}, num_warps=4, num_stages=3),
        triton.Config({"BM": 64, "BN": 128, "BK": 32, "GROUP_M": 0}, num_warps=4, num_stages=3),
        triton.Config({"BM": 128, "BN": 128, "BK": 32, "GROUP_M": 0}, num_warps=8, num_stages=3),
        triton.Config({"BM": 128, "BN": 64, "BK": 64, "GROUP_M": 0}, num_warps=4, num_stages=3),
        triton.Config({"BM": 64, "BN": 64, "BK": 64, "GROUP_M": 0}, num_warps=4, num_stages=3),
        triton.Config({"BM": 128, "BN": 128, "BK": 64, "GROUP_M": 0}, num_warps=8, num_stages=3),
        triton.Config({"BM": 256, "BN": 64, "BK": 64, "GROUP_M": 0}, num_warps=8, num_stages=3),
        triton.Config({"BM": 256, "BN": 64, "BK": 32, "GROUP_M": 0}, num_warps=4, num_stages=3),
        triton.Config({"BM": 256, "BN": 128, "BK": 32, "GROUP_M": 0}, num_warps=8, num_stages=3),
        triton.Config({"BM": 256, "BN": 64, "BK": 64, "GROUP_M": 8}, num_warps=8, num_stages=3),
        triton.Config({"BM": 256, "BN": 64, "BK": 32, "GROUP_M": 8}, num_warps=4, num_stages=3),
    ],
    key=["CI", "CO", "D", "H", "W"],
)
@triton.jit
def _conv3d(X, WEIGHT, BIAS, Y, HAS_BIAS: tl.constexpr,
            CI: tl.constexpr, CO: tl.constexpr, D: tl.constexpr,
            H: tl.constexpr, W: tl.constexpr,
            BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
            GROUP_M: tl.constexpr):
    M: tl.constexpr = (D - 2) * H * W
    if GROUP_M:
        # Process neighboring output-channel tiles together to reuse input data.
        pid = tl.program_id(0) + tl.program_id(1) * tl.num_programs(0)
        num_m, num_n = triton.cdiv(M, BM), triton.cdiv(CO, BN)
        group = pid // (GROUP_M * num_n)
        first_m = group * GROUP_M
        group_m = tl.minimum(num_m - first_m, GROUP_M)
        row_block = first_m + pid % (GROUP_M * num_n) % group_m
        col_block = pid % (GROUP_M * num_n) // group_m
    else:
        row_block, col_block = tl.program_id(0), tl.program_id(1)
    rows = row_block * BM + tl.arange(0, BM)
    cols = col_block * BN + tl.arange(0, BN)
    ot, oh, ow = rows // (H * W), rows // W % H, rows % W
    kk = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float16)
    for block in range(triton.cdiv(CI * 27, BK)):
        k = block * BK + kk
        ic, kx, ky, kt = k % CI, k // CI % 3, k // (CI * 3) % 3, k // (CI * 9)
        it = ot[:, None] + kt[None, :]
        ih = oh[:, None] + ky[None, :] - 1
        iw = ow[:, None] + kx[None, :] - 1
        a = tl.load(
            X + ((it * H + ih) * W + iw) * CI + ic[None, :],
            (rows[:, None] < M) & (k[None, :] < CI * 27)
            & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W), 0,
        )
        b = tl.load(
            WEIGHT + cols[None, :] * (CI * 27) + k[:, None],
            (cols[None, :] < CO) & (k[:, None] < CI * 27), 0,
        )
        acc = tl.dot(a, b, acc, out_dtype=tl.float16)
    value = acc.to(tl.float32)
    if HAS_BIAS:
        value += tl.load(BIAS + cols[None, :], cols[None, :] < CO, 0).to(tl.float32)
    tl.store(Y + rows[:, None] * CO + cols[None, :], value,
             (rows[:, None] < M) & (cols[None, :] < CO))


def conv3d_fp16_accum(x, weight, bias):
    """3x3x3, stride 1, spatial padding 1; preserve the input tensor dtype."""
    _STATS["legacy_fp16conv_calls"] += 1
    dtype = x.dtype
    x = x.to(torch.float16).contiguous(memory_format=torch.channels_last_3d)
    weight = weight.to(torch.float16).contiguous(memory_format=torch.channels_last_3d)
    batch, channels, depth, height, width = x.shape
    out_channels = weight.shape[0]
    output = torch.empty(
        (batch, out_channels, depth - 2, height, width), device=x.device,
        dtype=dtype, memory_format=torch.channels_last_3d,
    )
    grid = lambda meta: (triton.cdiv((depth - 2) * height * width, meta["BM"]),
                         triton.cdiv(out_channels, meta["BN"]))
    _conv3d[grid](x, weight, bias if bias is not None else output, output,
                  bias is not None, channels, out_channels, depth, height, width)
    return output


@triton.jit
def _upsample_conv2d(X, WEIGHT, BIAS, Y, N: tl.constexpr,
                     CI: tl.constexpr, CO: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    OH: tl.constexpr = H * 2
    OW: tl.constexpr = W * 2
    M: tl.constexpr = N * OH * OW
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    on, oh, ow = rows // (OH * OW), rows // OW % OH, rows % OW
    kk = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float16)
    for block in range(triton.cdiv(CI * 9, BK)):
        k = block * BK + kk
        ic, kx, ky = k % CI, k // CI % 3, k // (CI * 3)
        ih = oh[:, None] + ky[None, :] - 1
        iw = ow[:, None] + kx[None, :] - 1
        # Read directly from the pre-resize tensor: nearest-exact, scale 2.
        a = tl.load(
            X + ((on[:, None] * H + ih // 2) * W + iw // 2) * CI + ic[None, :],
            (rows[:, None] < M) & (k[None, :] < CI * 9)
            & (ih >= 0) & (ih < OH) & (iw >= 0) & (iw < OW), 0,
        )
        b = tl.load(
            WEIGHT + cols[None, :] * (CI * 9) + k[:, None],
            (cols[None, :] < CO) & (k[:, None] < CI * 9), 0,
        )
        acc = tl.dot(a, b, acc, out_dtype=tl.float16)
    value = acc.to(tl.float32)
    value += tl.load(BIAS + cols[None, :], cols[None, :] < CO, 0).to(tl.float32)
    tl.store(Y + rows[:, None] * CO + cols[None, :], value,
             (rows[:, None] < M) & (cols[None, :] < CO))


def upsample_conv2d_fp16_accum(x, weight, bias):
    """Fuse 2x nearest-exact resize and 3x3 Conv2d with spatial padding 1."""
    _STATS["upsample_calls"] += 1
    dtype = x.dtype
    x = x.to(torch.float16).contiguous(memory_format=torch.channels_last)
    weight = weight.to(torch.float16).contiguous(memory_format=torch.channels_last)
    batch, channels, height, width = x.shape
    out_channels = weight.shape[0]
    output = torch.empty(
        (batch, out_channels, height * 2, width * 2), device=x.device,
        dtype=dtype, memory_format=torch.channels_last,
    )
    BM, BN, BK, _group_m, warps, stages = UPSAMPLE_CFG
    grid = (triton.cdiv(batch * height * width * 4, BM), triton.cdiv(out_channels, BN))
    _upsample_conv2d[grid](x, weight, bias, output, batch, channels, out_channels, height, width,
                           BM=BM, BN=BN, BK=BK, num_warps=warps, num_stages=stages)
    return output


@triton.jit
def _conv3d_cached(X, CACHE, WEIGHT, BIAS, Y, HAS_BIAS: tl.constexpr,
                   CI: tl.constexpr, CO: tl.constexpr, DO: tl.constexpr,
                   H: tl.constexpr, W: tl.constexpr, PAD,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                   GROUP_M: tl.constexpr):
    M: tl.constexpr = DO * H * W
    if GROUP_M:
        pid = tl.program_id(0) + tl.program_id(1) * tl.num_programs(0)
        num_m, num_n = triton.cdiv(M, BM), triton.cdiv(CO, BN)
        group = pid // (GROUP_M * num_n)
        first_m = group * GROUP_M
        group_m = tl.minimum(num_m - first_m, GROUP_M)
        row_block = first_m + pid % (GROUP_M * num_n) % group_m
        col_block = pid % (GROUP_M * num_n) // group_m
    else:
        row_block, col_block = tl.program_id(0), tl.program_id(1)
    rows = row_block * BM + tl.arange(0, BM)
    cols = col_block * BN + tl.arange(0, BN)
    ot, oh, ow = rows // (H * W), rows // W % H, rows % W
    kk = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float16)
    for block in range(triton.cdiv(CI * 27, BK)):
        k = block * BK + kk
        ic, kx, ky, kt = k % CI, k // CI % 3, k // (CI * 3) % 3, k // (CI * 9)
        it = ot[:, None] + kt[None, :]
        ih = oh[:, None] + ky[None, :] - 1
        iw = ow[:, None] + kx[None, :] - 1
        spatial_ok = (rows[:, None] < M) & (k[None, :] < CI * 27) & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
        from_cur = it >= 2
        frame = it - 2
        frame_c = it - PAD
        ptr_cur = X + ((frame * H + ih) * W + iw) * CI + ic[None, :]
        ptr_cache = CACHE + ((frame_c * H + ih) * W + iw) * CI + ic[None, :]
        ptr = tl.where(from_cur, ptr_cur, ptr_cache)
        mask = spatial_ok & (it >= PAD)
        a = tl.load(ptr, mask, 0).to(tl.float16)
        b = tl.load(WEIGHT + cols[None, :] * (CI * 27) + k[:, None],
                    (cols[None, :] < CO) & (k[:, None] < CI * 27), 0).to(tl.float16)
        acc = tl.dot(a, b, acc, out_dtype=tl.float16)
    value = acc.to(tl.float32)
    if HAS_BIAS:
        value += tl.load(BIAS + cols[None, :], cols[None, :] < CO, 0).to(tl.float32)
    tl.store(Y + rows[:, None] * CO + cols[None, :], value,
             (rows[:, None] < M) & (cols[None, :] < CO))



def conv3d_fp16_accum_cached(x, cache_x, weight, bias, pad_left):
    """Fused cache-concat + spatial-pad + fp16-accum 3x3x3 Conv3d.

    x: [1, CI, T, H, W] channels_last_3d (bf16/fp16)
    cache_x: [1, CI, 2-pad_left, H, W] channels_last_3d or None
    pad_left: number of leading zero temporal frames (0,1,2)
    """
    _STATS["fused_cached_calls"] += 1
    if 0 <= int(pad_left) <= 2:
        _STATS["pad_counts"][int(pad_left)] += 1
    dtype = x.dtype
    batch, channels, depth_out, height, width = x.shape
    if cache_x is None:
        cache_ptr = x
        cache_t = 0
    else:
        cache_ptr = cache_x
        cache_t = cache_x.shape[2]
    assert batch == 1 and pad_left + cache_t == 2, (batch, pad_left, cache_t)
    out_channels = weight.shape[0]
    output = torch.empty(
        (batch, out_channels, depth_out, height, width), device=x.device,
        dtype=dtype, memory_format=torch.channels_last_3d,
    )
    BM, BN, BK, GROUP_M, warps, stages = CONV_CFG
    grid = (triton.cdiv(depth_out * height * width, BM), triton.cdiv(out_channels, BN))
    _conv3d_cached[grid](x, cache_ptr, weight, bias if bias is not None else output, output,
                         bias is not None, channels, out_channels, depth_out, height, width,
                         pad_left, BM=BM, BN=BN, BK=BK, GROUP_M=GROUP_M,
                         num_warps=warps, num_stages=stages)
    return output
