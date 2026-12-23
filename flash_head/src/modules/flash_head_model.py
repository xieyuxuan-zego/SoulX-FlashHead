import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Tuple, Optional
from einops import rearrange
from diffusers import ModelMixin
from diffusers.configuration_utils import ConfigMixin, register_to_config
from flash_head.configs.inference_config import AUDIO_SDPA, USE_LOSSY_ACCEL
from flash_head.src.modules.sol_triton_attn import (
    MIN_SOL_TOKENS,
    can_use_sol_triton,
    is_dense_self_attn,
    read_self_attn_config,
    sol_triton_attn,
)
import torch.cuda.amp as amp
import torch.distributed as dist


def _usp_enabled():
    return (dist.is_initialized()
            and os.environ.get("FLASHHEAD_USE_USP", "1").lower() not in ("0", "false", "no"))


if int(os.getenv("WORLD_SIZE", "1")) > 1:
    from xfuser.core.distributed import (
        get_sequence_parallel_rank,
        get_sequence_parallel_world_size,
        get_sp_group,
    )
    from xfuser.core.long_ctx_attention import xFuserLongContextAttention
try:
    import flash_attn_interface
    FLASH_ATTN_3_AVAILABLE = True
except ModuleNotFoundError:
    FLASH_ATTN_3_AVAILABLE = False

try:
    import flash_attn
    FLASH_ATTN_2_AVAILABLE = True
except ModuleNotFoundError:
    FLASH_ATTN_2_AVAILABLE = False

try:
    from sageattention import sageattn
    SAGE_ATTN_AVAILABLE = True
except ModuleNotFoundError:
    SAGE_ATTN_AVAILABLE = False
    
    
# fuse q/k RMSNorm + RoPE into one Triton kernel (single-GPU path, bf16)
USE_FUSED_RMSNORM_ROPE = True
try:
    from flash_head.src.modules.fused_rmsnorm_rope import rmsnorm_rope
    FUSED_RMSNORM_ROPE_AVAILABLE = True
except ImportError:
    FUSED_RMSNORM_ROPE_AVAILABLE = False

def flash_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, num_heads: int, compatibility_mode=False):
    if compatibility_mode:
        q = rearrange(q, "b s (n d) -> b n s d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b n s d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b n s d", n=num_heads)
        x = F.scaled_dot_product_attention(q, k, v)
        x = rearrange(x, "b n s d -> b s (n d)", n=num_heads)
    elif SAGE_ATTN_AVAILABLE:
        q = rearrange(q, "b s (n d) -> b s n d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b s n d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b s n d", n=num_heads)
        x = sageattn(q, k, v, tensor_layout="NHD", is_causal=False)
        x = rearrange(x, "b s n d -> b s (n d)", n=num_heads)
    elif FLASH_ATTN_3_AVAILABLE:
        q = rearrange(q, "b s (n d) -> b s n d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b s n d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b s n d", n=num_heads)
        x = flash_attn_interface.flash_attn_func(q, k, v)
        x = rearrange(x, "b s n d -> b s (n d)", n=num_heads)
    elif FLASH_ATTN_2_AVAILABLE:
        q = rearrange(q, "b s (n d) -> b s n d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b s n d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b s n d", n=num_heads)
        x = flash_attn.flash_attn_func(q, k, v)
        x = rearrange(x, "b s n d -> b s (n d)", n=num_heads)
    else:
        q = rearrange(q, "b s (n d) -> b n s d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b n s d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b n s d", n=num_heads)
        x = F.scaled_dot_product_attention(q, k, v)
        x = rearrange(x, "b n s d -> b s (n d)", n=num_heads)
    return x

def sinusoidal_embedding_1d(dim, position):
    sinusoid = torch.outer(position.type(torch.float64), torch.pow(
        10000, -torch.arange(dim//2, dtype=torch.float64, device=position.device).div(dim//2)))
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    return x.to(position.dtype)


def precompute_freqs_cis_3d(dim: int, end: int = 1024, theta: float = 10000.0):
    # 3d rope precompute
    f_freqs_cis = precompute_freqs_cis(dim - 2 * (dim // 3), end, theta)
    h_freqs_cis = precompute_freqs_cis(dim // 3, end, theta)
    w_freqs_cis = precompute_freqs_cis(dim // 3, end, theta)
    return torch.cat([f_freqs_cis, h_freqs_cis, w_freqs_cis], dim=1)


def precompute_freqs_cis(dim: int, end: int = 1024, theta: float = 10000.0):
    # 1d rope precompute
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)
                   [: (dim // 2)].double() / dim))
    freqs = torch.outer(torch.arange(end, device=freqs.device), freqs)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # complex64
    return freqs_cis

def pad_freqs(original_tensor, target_len):
    seq_len, s1, s2 = original_tensor.shape
    pad_size = target_len - seq_len
    padding_tensor = torch.ones(
        pad_size,
        s1,
        s2,
        dtype=original_tensor.dtype,
        device=original_tensor.device)
    padded_tensor = torch.cat([original_tensor, padding_tensor], dim=0)
    return padded_tensor

def rope_cos_sin(freqs, grid_sizes):
    """
    Real cos/sin RoPE table for an (f, h, w) grid: two float64 tensors of shape [f*h*w, 1, C // 2].
    Same numbers as the complex freqs_i in rope_apply; build it once per forward and share it across blocks.
    """
    c = freqs.size(1)
    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
    (f, h, w) = grid_sizes
    freqs_i = torch.cat([
        freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
        freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
        freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
    ],
                        dim=-1).reshape(f * h * w, 1, -1)
    return freqs_i.real.contiguous(), freqs_i.imag.contiguous()

def usp_fused_rope_enabled():
    return os.environ.get("FLASHHEAD_USP_FUSED_ROPE", "1").strip().lower() not in (
        "0", "false", "no", "off", "")


def can_use_fused_rope(x):
    return bool(USE_FUSED_RMSNORM_ROPE and USE_LOSSY_ACCEL
                and FUSED_RMSNORM_ROPE_AVAILABLE and x.is_cuda
                and x.shape[0] == 1 and x.dtype == torch.bfloat16)


DEFAULT_USP_COMM_OPT = "off"
_VALID_USP_COMM_OPT = ("off", "packed")


def usp_comm_opt_mode():
    mode = os.environ.get("FLASHHEAD_USP_COMM_OPT", DEFAULT_USP_COMM_OPT).strip().lower()
    if not mode:
        mode = DEFAULT_USP_COMM_OPT
    if mode not in _VALID_USP_COMM_OPT:
        raise RuntimeError("unknown FLASHHEAD_USP_COMM_OPT=%r (allowed %s)"
                           % (mode, _VALID_USP_COMM_OPT))
    return mode


def rope_cos_sin_usp(freqs, grid_sizes, s_per_rank, sp_size, sp_rank):
    """Real fp64 RoPE table for one USP rank slice.

    Matches rope_apply(..., use_usp=True) including pad_freqs (1+0j padding ->
    cos=1.0, sin=0.0) and chunking along the sequence dimension.
    """
    c = freqs.size(1)
    freq_chunks = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
    f, h, w = (int(v) for v in grid_sizes)
    seq_len = f * h * w
    freqs_i = torch.cat([
        freq_chunks[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
        freq_chunks[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
        freq_chunks[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
    ], dim=-1).reshape(seq_len, 1, -1)
    s_per_rank = int(s_per_rank)
    sp_size = int(sp_size)
    sp_rank = int(sp_rank)
    target_len = s_per_rank * sp_size
    if target_len > seq_len:
        padding = torch.ones((target_len - seq_len, 1, freqs_i.shape[-1]),
                             dtype=freqs_i.dtype, device=freqs_i.device)
        freqs_i = torch.cat([freqs_i, padding], dim=0)
    start = sp_rank * s_per_rank
    freqs_i = freqs_i[start:start + s_per_rank]
    return freqs_i.real.contiguous(), freqs_i.imag.contiguous()


def sage_attn_nhd(q, k, v):
    """Attention callable shared by single and USP packed paths (NHD layout)."""
    if SAGE_ATTN_AVAILABLE:
        return sageattn(q, k, v, tensor_layout="NHD", is_causal=False)
    q_ = q.permute(0, 2, 1, 3)
    k_ = k.permute(0, 2, 1, 3)
    v_ = v.permute(0, 2, 1, 3)
    out = F.scaled_dot_product_attention(q_, k_, v_)
    return out.permute(0, 2, 1, 3)


def self_attn_dispatch_nhd(q, k, v, cfg, step_idx=None, layer_idx=None,
                          num_layers=None):
    """Dispatch NHD self-attention; returns (out, used_sparse)."""
    if is_dense_self_attn(step_idx, layer_idx, num_layers,
                          cfg.mode, cfg.guard):
        return sage_attn_nhd(q, k, v), False
    if can_use_sol_triton(q, k, v):
        return sol_triton_attn(q, k, v, tau=cfg.tau,
                               force_local_blocks=True), True
    return sage_attn_nhd(q, k, v), False


def _packed_ulysses_group(sp_size):
    if not dist.is_initialized() or int(sp_size) <= 1:
        return None
    try:
        from yunchang.globals import PROCESS_GROUP
    except Exception:
        return None
    pg = getattr(PROCESS_GROUP, "ULYSSES_PG", None)
    if pg is None:
        return None
    try:
        if dist.get_world_size(pg) != int(sp_size):
            return None
    except Exception:
        return None
    return pg


def _sol_or_sage_nhd(q, k, v, sol_tau):
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    if can_use_sol_triton(q, k, v):
        return sol_triton_attn(q, k, v, tau=float(sol_tau),
                               force_local_blocks=True)
    return sage_attn_nhd(q, k, v)


def usp_packed_attention(q, k, v, group, attn_fn=None):
    """Ulysses Q/K/V packed all-to-all (ring_degree == 1).

    q/k/v: [B, S_local, H, D] -> full-sequence half-heads attention ->
    [B, S_local, H, D].  Replaces three QKV all_to_all + one Out all_to_all
    by one packed QKV all_to_all + one Out all_to_all.
    """
    b, s_local, h, d = q.shape
    sp_size = dist.get_world_size(group)
    if sp_size <= 1:
        if attn_fn is None:
            return sage_attn_nhd(q, k, v)
        return attn_fn(q, k, v)
    h_local = h // sp_size
    assert h_local * sp_size == h, (h, sp_size)
    qkv = torch.stack((q, k, v), dim=0).contiguous()
    send = qkv.reshape(3, b, s_local, sp_size, h_local, d) \
              .permute(3, 0, 1, 2, 4, 5).contiguous()
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send, group=group)
    unpacked = recv.permute(1, 2, 0, 3, 4, 5).contiguous()
    q_sp = unpacked[0].reshape(b, sp_size * s_local, h_local, d)
    k_sp = unpacked[1].reshape(b, sp_size * s_local, h_local, d)
    v_sp = unpacked[2].reshape(b, sp_size * s_local, h_local, d)
    out_sp = (sage_attn_nhd(q_sp, k_sp, v_sp) if attn_fn is None
              else attn_fn(q_sp, k_sp, v_sp))
    out_send = out_sp.reshape(b, sp_size, s_local, h_local, d) \
                      .permute(1, 0, 2, 3, 4).contiguous()
    out_recv = torch.empty_like(out_send)
    dist.all_to_all_single(out_recv, out_send, group=group)
    return out_recv.permute(1, 2, 0, 3, 4).contiguous() \
                   .reshape(b, s_local, sp_size * h_local, d)


def _usp_sparse_attention_off(q, k, v, group, sol_tau):
    from yunchang.comm.all_to_all import SeqAllToAll4D
    q_sp = SeqAllToAll4D.apply(group, q, 2, 1)
    k_sp = SeqAllToAll4D.apply(group, k, 2, 1)
    v_sp = SeqAllToAll4D.apply(group, v, 2, 1)
    out_sp = _sol_or_sage_nhd(q_sp, k_sp, v_sp, sol_tau)
    return SeqAllToAll4D.apply(group, out_sp, 1, 2)


def can_use_usp_sparse(q, k, v, sp_size):
    if int(sp_size) <= 1 or _packed_ulysses_group(sp_size) is None:
        return False
    if not (torch.is_tensor(q) and torch.is_tensor(k) and torch.is_tensor(v)):
        return False
    if q.ndim != 4 or q.shape != k.shape or q.shape != v.shape:
        return False
    if q.shape[3] != 128 or q.shape[1] * int(sp_size) < MIN_SOL_TOKENS:
        return False
    if q.shape[2] % int(sp_size) != 0:
        return False
    if any(t.dtype != torch.bfloat16 for t in (q, k, v)):
        return False
    if not q.is_cuda or k.device != q.device or v.device != q.device:
        return False
    return True


def usp_attention_forward(q, k, v, attn, sp_size, use_sparse=False,
                          sol_tau=1.0):
    if use_sparse and int(sp_size) > 1:
        group = _packed_ulysses_group(sp_size)
        if group is not None:
            if usp_comm_opt_mode() == "packed":
                return usp_packed_attention(
                    q, k, v, group,
                    attn_fn=lambda q_, k_, v_: _sol_or_sage_nhd(
                        q_, k_, v_, sol_tau))
            return _usp_sparse_attention_off(q, k, v, group, sol_tau)
    if usp_comm_opt_mode() == "packed":
        group = _packed_ulysses_group(sp_size)
        if group is not None:
            return usp_packed_attention(q, k, v, group)
    return attn(None, query=q, key=k, value=v)


def rope_apply(x, freqs, grid_sizes, use_usp=False, sp_size=1, sp_rank=0, rope=None):
    """
    x:          [B, L, N, C].
    grid_sizes: [B, 3].
    freqs:      [M, C // 2].
    rope:       optional (cos, sin) from rope_cos_sin, used by the single-GPU path.
    """
    s, n, c = x.size(1), x.size(2), x.size(3) // 2
    x_i = x[0, :s].to(torch.float64).reshape(s, n, -1, 2) # [L, N, C/2, 2]: (a, b) pairs

    if use_usp:
        # split freqs
        freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1) # [[N, head_dim/2], [N, head_dim/2], [N, head_dim/2]] # T H W 极坐标
        (f, h, w) = grid_sizes
        seq_len = f * h * w
        freqs_i = torch.cat([
            freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
        ],
                            dim=-1).reshape(seq_len, 1, -1) # seq_lens, 1,  3 * dim / 2 (T H W)
        # apply rotary embedding
        freqs_i = pad_freqs(freqs_i, s * sp_size)
        s_per_rank = s
        freqs_i_rank = freqs_i[(sp_rank * s_per_rank):((sp_rank + 1) *
                                                        s_per_rank), :, :]
        x_i = torch.view_as_real(torch.view_as_complex(x_i) * freqs_i_rank).flatten(2)
        x_i = torch.cat([x_i, x[0, s:]])
    else:
        # Same rotation as the complex multiply, written as real arithmetic so torch.compile can fuse it
        # (Inductor cannot generate code for complex ops). Still float64, so the result is bit-identical.
        cos, sin = rope[:2] if rope is not None else rope_cos_sin(freqs, grid_sizes)
        a, b = x_i.unbind(-1)
        x_i = torch.stack([a * cos - b * sin, a * sin + b * cos], dim=-1).flatten(2)
    return x_i.unsqueeze(0).to(x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)

    def forward(self, x):
        dtype = x.dtype
        return self.norm(x.float()).to(dtype) * self.weight

class SelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)

        self.use_usp = _usp_enabled()
        self.sp_size = get_sequence_parallel_world_size() if self.use_usp else 1
        self.sp_rank = get_sequence_parallel_rank() if self.use_usp else 0
        # Keep the wrapper out of nn.Module registration (stateless, no state_dict change).
        self.__dict__["_usp_attn"] = None

    def _get_usp_attn(self):
        attn = self.__dict__.get("_usp_attn")
        if attn is None:
            from xfuser.core.long_ctx_attention import xFuserLongContextAttention
            from yunchang.kernels import AttnType
            attn_type = AttnType.SAGE_AUTO if SAGE_ATTN_AVAILABLE else AttnType.FA
            attn = xFuserLongContextAttention(attn_type=attn_type)
            self.__dict__["_usp_attn"] = attn
        return attn

    def forward(self, x, freqs, grid_sizes, rope=None, step_idx=None,
                layer_idx=None, num_layers=None):
        b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim
        cfg = read_self_attn_config()
        use_sol = cfg.mode == "sol_triton"
        if rope is not None and len(rope) == 4:
            # fused path: RMSNorm + RoPE in one Triton kernel, rope[2:] = fp32 cos/sin [L, head_dim // 2]
            q = rmsnorm_rope(self.q(x)[0], self.norm_q.weight, rope[2], rope[3], self.norm_q.eps)[None]
            k = rmsnorm_rope(self.k(x)[0], self.norm_k.weight, rope[2], rope[3], self.norm_k.eps)[None]
            v = self.v(x)
            if self.use_usp:
                q = q.view(b, s, n, d)
                k = k.view(b, s, n, d)
                v = v.view(b, s, n, d)
                sparse = use_sol and not is_dense_self_attn(
                    step_idx, layer_idx, num_layers, cfg.mode, cfg.guard)
                x = usp_attention_forward(
                    q, k, v, self._get_usp_attn(), self.sp_size,
                    use_sparse=sparse, sol_tau=cfg.tau).flatten(2)
                return self.o(x)
            sparse = use_sol and not is_dense_self_attn(
                step_idx, layer_idx, num_layers, cfg.mode, cfg.guard)
            if sparse:
                out, _ = self_attn_dispatch_nhd(
                    q.view(b, s, n, d), k.view(b, s, n, d),
                    v.view(b, s, n, d), cfg, step_idx, layer_idx, num_layers)
                return self.o(out.flatten(2))
            x = flash_attention(q=q, k=k, v=v, num_heads=self.num_heads)
            return self.o(x)
        q = self.norm_q(self.q(x)).view(b, s, n, d)
        k = self.norm_k(self.k(x)).view(b, s, n, d)
        v = self.v(x)

        if self.use_usp:
            q = rope_apply(q, freqs, grid_sizes, self.use_usp, self.sp_size, self.sp_rank)
            k = rope_apply(k, freqs, grid_sizes, self.use_usp, self.sp_size, self.sp_rank)
            sparse = use_sol and not is_dense_self_attn(
                step_idx, layer_idx, num_layers, cfg.mode, cfg.guard)
            x = usp_attention_forward(
                q, k, v.view(b, s, n, d), self._get_usp_attn(), self.sp_size,
                use_sparse=sparse, sol_tau=cfg.tau).flatten(2)
        else:
            q_r = rope_apply(q, freqs, grid_sizes, rope=rope)
            k_r = rope_apply(k, freqs, grid_sizes, rope=rope)
            sparse = use_sol and not is_dense_self_attn(
                step_idx, layer_idx, num_layers, cfg.mode, cfg.guard)
            if sparse:
                out, _ = self_attn_dispatch_nhd(
                    q_r, k_r, v.view(b, s, n, d), cfg, step_idx,
                    layer_idx, num_layers)
                x = out.flatten(2)
            else:
                x = flash_attention(
                    q=q_r.flatten(2),
                    k=k_r.flatten(2),
                    v=v,
                    num_heads=self.num_heads
                )
        return self.o(x)


class CrossAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, eps: float = 1e-6, has_image_input: bool = False):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)
        self.has_image_input = has_image_input
        if has_image_input:
            self.k_img = nn.Linear(dim, dim)
            self.v_img = nn.Linear(dim, dim)
            self.norm_k_img = RMSNorm(dim, eps=eps)

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        if self.has_image_input:
            img = y[:, :257]
            ctx = y[:, 257:]
        else:
            ctx = y
        q = self.norm_q(self.q(x))
        k = self.norm_k(self.k(ctx))
        v = self.v(ctx)
        x = flash_attention(q, k, v, num_heads=self.num_heads, compatibility_mode=AUDIO_SDPA)
        if self.has_image_input:
            k_img = self.norm_k_img(self.k_img(img))
            v_img = self.v_img(img)
            y = flash_attention(q, k_img, v_img, num_heads=self.num_heads)
            x = x + y
        return self.o(x)

class DiTAudioBlock(nn.Module):
    def __init__(self, has_image_input: bool, dim: int, num_heads: int, ffn_dim: int, eps: float = 1e-6, i=0, num_layers=0):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.ffn_dim = ffn_dim
        self.i = i
        self.num_layers = num_layers

        self.self_attn = SelfAttention(dim, num_heads, eps)
        self.cross_attn = CrossAttention(
            dim, num_heads, eps, has_image_input=has_image_input)
        self.norm1 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(dim, eps=eps)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(
            approximate='tanh'), nn.Linear(ffn_dim, dim))
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)

        self.use_usp = _usp_enabled()
        self.sp_size = get_sequence_parallel_world_size() if self.use_usp else 1
        self.sp_rank = get_sequence_parallel_rank() if self.use_usp else 0

    def forward(self, x, context, t_mod, freqs, grid_sizes, rope=None,
                step_idx=None):
        e = (self.modulation.to(dtype=t_mod.dtype, device=t_mod.device) + t_mod).chunk(6, dim=1)

        y = self.self_attn(
            self.norm1(x) * (1 + e[1]) + e[0], freqs, grid_sizes, rope,
            step_idx=step_idx, layer_idx=self.i, num_layers=self.num_layers)

        x = x + y * e[2]

        x_1 = rearrange(self.norm3(x), 'b (f l) c -> (b f) l c', f=context.shape[1])
        context_1 = context.squeeze(0)

        if self.use_usp:
            context_1 = context_1.unsqueeze(1).repeat(1, self.sp_size, 1, 1).flatten(0,1)
            context_1 = torch.chunk(context_1, self.sp_size, dim=0)[self.sp_rank]

        x = x + self.cross_attn(x_1, context_1).flatten(0, 1).unsqueeze(0)

        y = self.ffn(self.norm2(x) * (1 + e[4]) + e[3])
        x = x + y * e[5]

        return x

class MLP(torch.nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.proj = torch.nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, in_dim),
            nn.GELU(),
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim)
        )

    def forward(self, x):
        return self.proj(x)


class Head(nn.Module):
    def __init__(self, dim: int, out_dim: int, patch_size: Tuple[int, int, int], eps: float):
        super().__init__()
        self.dim = dim
        self.patch_size = patch_size
        self.norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.head = nn.Linear(dim, out_dim * math.prod(patch_size))
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x, t_mod):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            t_mod(Tensor): Shape [B*21, C]
        """
        B, L, D = x.shape
        F = t_mod.shape[0] // B
        shift, scale = (self.modulation.to(dtype=t_mod.dtype, device=t_mod.device).unsqueeze(1) + t_mod.unflatten(dim=0, sizes=(B, t_mod.shape[0]//B)).unsqueeze(2)).chunk(2, dim=2)

        x = rearrange(x, 'b (f l) d -> b f l d', f=F)
        x = (self.head(self.norm(x) * (1 + scale) + shift))
        x = rearrange(x, 'b f l d -> b (f l) d')
        return x

class WanModelAudioProject(ModelMixin, ConfigMixin):
    _no_split_modules = ['DiTAudioBlock']
    @register_to_config
    def __init__(
        self,
        dim: int,
        in_dim: int,
        ffn_dim: int,
        out_dim: int,
        text_dim: int,
        freq_dim: int,
        eps: float,
        vae_stride: Tuple[int, int, int],
        patch_size: Tuple[int, int, int],
        num_heads: int,
        num_layers: int,
        has_image_input: bool,
        **kwargs,
    ):
        super().__init__()
        self.dim = dim
        self.freq_dim = freq_dim
        self.has_image_input = has_image_input
        self.patch_size = patch_size

        self.patch_embedding = nn.Conv3d(
            in_dim, dim, kernel_size=patch_size, stride=patch_size)
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, dim),
            nn.GELU(approximate='tanh'),
            nn.Linear(dim, dim)
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim)
        )
        self.time_projection = nn.Sequential(
            nn.SiLU(), nn.Linear(dim, dim * 6))
        self.blocks = nn.ModuleList([
            DiTAudioBlock(has_image_input, dim, num_heads, ffn_dim, eps, i, num_layers)
            for i in range(num_layers)
        ])
        self.head = Head(dim, out_dim, patch_size, eps)
        head_dim = dim // num_heads
        self.freqs = precompute_freqs_cis_3d(head_dim)

        self.audio_emb = MLP(768, dim)

        if has_image_input:
            self.img_emb = MLP(1280, dim)

        # init audio adapter
        audio_window = 5
        vae_scale = vae_stride[0]
        intermediate_dim = 512
        output_dim = 1536
        context_tokens = 32
        norm_output_audio = True
        self.audio_window = audio_window
        self.vae_scale = vae_scale
        self.audio_proj = AudioProjModel(
                    seq_len=audio_window,
                    seq_len_vf=audio_window+vae_scale-1,
                    intermediate_dim=intermediate_dim,
                    output_dim=output_dim,
                    context_tokens=context_tokens,
                    norm_output_audio=norm_output_audio,
                )

        self.use_usp = _usp_enabled()
        self.sp_size = get_sequence_parallel_world_size() if self.use_usp else 1
        self.sp_rank = get_sequence_parallel_rank() if self.use_usp else 0

    def get_usp_rope(self, grid_sizes, s_per_rank):
        cache = getattr(self, "_usp_rope_cache", None)
        if cache is None:
            cache = {}
            self._usp_rope_cache = cache
        key = (tuple(int(v) for v in grid_sizes), int(s_per_rank),
               int(self.sp_size), int(self.sp_rank))
        rope = cache.get(key)
        if rope is None:
            cos64, sin64 = rope_cos_sin_usp(self.freqs, grid_sizes, s_per_rank,
                                            self.sp_size, self.sp_rank)
            cos32 = cos64.view(cos64.shape[0], -1).float().contiguous()
            sin32 = sin64.view(sin64.shape[0], -1).float().contiguous()
            rope = (cos64, sin64, cos32, sin32)
            cache[key] = rope
        return rope

    def patchify(self, x: torch.Tensor):
        x = self.patch_embedding(x)
        grid_size = x.shape[2:]
        x = rearrange(x, 'b c f h w -> b (f h w) c').contiguous()
        return x, grid_size  # x, grid_size: (f, h, w)

    def unpatchify(self, x: torch.Tensor, grid_size: torch.Tensor):
        return rearrange(
            x, 'b (f h w) (x y z c) -> b c (f x) (h y) (w z)',
            f=grid_size[0], h=grid_size[1], w=grid_size[2], 
            x=self.patch_size[0], y=self.patch_size[1], z=self.patch_size[2]
        )

    def forward(self,
                x: torch.Tensor,  #(1, 16, 9, 64, 64))
                timestep: torch.Tensor, #(9,)
                context: torch.Tensor, #(5, 33, 12, 768)
                y: Optional[torch.Tensor] = None, #(1, 16, 9, 64, 64)
                use_gradient_checkpointing: bool = False,
                use_gradient_checkpointing_offload: bool = False,
                step_idx: Optional[int] = None,
                **kwargs,
                ):
        _dit_opt = getattr(self, "_dit_optimizer", None)
        if _dit_opt is not None:
            return _dit_opt.forward(self, x, timestep, context, y,
                                    step_idx=step_idx)

        if self.freqs.device != x.device:
            self.freqs = self.freqs.to(x.device)

        x = torch.cat([x, y], dim=1) # (1, 32, 9, 64, 64)
        x, grid_sizes = self.patchify(x)
        t = self.time_embedding(
            sinusoidal_embedding_1d(self.freq_dim, timestep.to(dtype=x.dtype)))
        t_mod = self.time_projection(t).unflatten(1, (6, self.dim))   # (bsz, 6, 1536) 

        # ==================== 音频条件处理 ====================
        # 输入: context (bsz, 81, 5, 12, 768)
        # - 81 帧 = 1 (第一帧) + 80 (后续帧, 每4帧对应VAE压缩后的1帧)
        # - 5 是音频窗口大小 (audio_window)
        # - 12 是音频特征的 blocks
        # - 768 是音频特征维度
        
        audio_cond = context.to(device=x.device, dtype=x.dtype)
        
        # 1. 第一帧：直接使用完整的5帧音频窗口
        first_frame_audio = audio_cond[:, :1, ...]  # (bsz, 1, 5, 12, 768)
        
        # 2. 后续帧：需要根据帧位置选择不同的音频窗口
        # 将 32 帧重排为 (8 个 VAE latent, 每个4帧)
        latter_frames_audio = rearrange(
            audio_cond[:, 1:, ...], 
            "b (n_latent n_frame) w s c -> b n_latent n_frame w s c", 
            n_frame=self.vae_scale  # vae_scale=4
        )  # (bsz, 8, 4, 5, 12, 768)
        
        mid_idx = self.audio_window // 2  # 窗口中心索引: 5//2=2
        
        # 为每个 latent 的4帧选择合适的音频窗口:
        # - 第1帧 (帧索引0): 无过去，取前3帧窗口 [:mid_idx+1] = [:3]
        # - 中间帧 (帧索引1-2): 取中心1帧 [mid_idx:mid_idx+1] = [2:3]
        # - 第4帧 (帧索引3): 无未来，取后3帧窗口 [mid_idx:] = [2:]
        
        first_of_group = latter_frames_audio[:, :, :1, :mid_idx+1, ...]  # (bsz, 8, 1, 3, 12, 768)
        middle_of_group = latter_frames_audio[:, :, 1:-1, mid_idx:mid_idx+1, ...]  # (bsz, 8, 2, 1, 12, 768)
        last_of_group = latter_frames_audio[:, :, -1:, mid_idx:, ...]  # (bsz, 8, 1, 3, 12, 768)
        
        # 合并并展平窗口维度: (n_frame, window) -> (n_frame * window)
        latter_frames_audio_processed = torch.cat([
            rearrange(first_of_group, "b n_latent n_f w s c -> b n_latent (n_f w) s c"),
            rearrange(middle_of_group, "b n_latent n_f w s c -> b n_latent (n_f w) s c"),
            rearrange(last_of_group, "b n_latent n_f w s c -> b n_latent (n_f w) s c"),
        ], dim=2)  # (bsz, 8, 1*3 + 2*1 + 1*3, 12, 768) = (bsz, 8, 8, 12, 768)
        
        # 3. 通过 AudioProjModel 投影到 DiT 所需的特征空间
        context = self.audio_proj(
            first_frame_audio, 
            latter_frames_audio_processed
        ).to(x.dtype)  # (bsz, 9, 32, 1536)

        if self.use_usp:
            x = torch.chunk(x, self.sp_size, dim=1)[self.sp_rank]
            rope = None
            if usp_fused_rope_enabled() and can_use_fused_rope(x):
                rope = self.get_usp_rope(grid_sizes, x.shape[1])
        else:
            # RoPE cos/sin table: built once per forward and shared by all blocks
            rope = rope_cos_sin(self.freqs, grid_sizes)
            if (rope is not None and USE_FUSED_RMSNORM_ROPE and USE_LOSSY_ACCEL
                    and FUSED_RMSNORM_ROPE_AVAILABLE and x.is_cuda
                    and x.shape[0] == 1 and x.dtype == torch.bfloat16):
                rope = rope + tuple(t.view(t.shape[0], -1).float() for t in rope)   # + fp32 cos/sin for the fused kernel
        for block in self.blocks:
            x = block(x, context, t_mod, self.freqs, grid_sizes, rope,
                      step_idx=step_idx)
        x = self.head(x, t)   # (bsz, 9*32*32, 64)
        if self.use_usp:
            x = get_sp_group().all_gather(x, dim=1)
        x = self.unpatchify(x, grid_sizes)  # (bsz, 16, 21, 64, 64)
        return x


class AudioProjModel(ModelMixin, ConfigMixin):
    def __init__(
        self,
        seq_len=5,
        seq_len_vf=12,
        blocks=12,  
        channels=768, 
        intermediate_dim=512,
        output_dim=768,
        context_tokens=32,
        norm_output_audio=False,
    ):
        super().__init__()

        self.seq_len = seq_len
        self.blocks = blocks
        self.channels = channels
        self.input_dim = seq_len * blocks * channels  
        self.input_dim_vf = seq_len_vf * blocks * channels
        self.intermediate_dim = intermediate_dim
        self.context_tokens = context_tokens
        self.output_dim = output_dim

        # define multiple linear layers
        self.proj1 = nn.Linear(self.input_dim, intermediate_dim)
        self.proj1_vf = nn.Linear(self.input_dim_vf, intermediate_dim)
        self.proj2 = nn.Linear(intermediate_dim, intermediate_dim)
        self.proj3 = nn.Linear(intermediate_dim, context_tokens * output_dim)
        self.norm = nn.LayerNorm(output_dim) if norm_output_audio else nn.Identity()

    def forward(self, audio_embeds, audio_embeds_vf):
        video_length = audio_embeds.shape[1] + audio_embeds_vf.shape[1]
        B, _, _, S, C = audio_embeds.shape

        # process audio of first frame
        audio_embeds = rearrange(audio_embeds, "bz f w b c -> (bz f) w b c")
        batch_size, window_size, blocks, channels = audio_embeds.shape
        audio_embeds = audio_embeds.view(batch_size, window_size * blocks * channels)

        # process audio of latter frame
        audio_embeds_vf = rearrange(audio_embeds_vf, "bz f w b c -> (bz f) w b c")
        batch_size_vf, window_size_vf, blocks_vf, channels_vf = audio_embeds_vf.shape
        audio_embeds_vf = audio_embeds_vf.view(batch_size_vf, window_size_vf * blocks_vf * channels_vf)

        # first projection
        audio_embeds = torch.relu(self.proj1(audio_embeds)) 
        audio_embeds_vf = torch.relu(self.proj1_vf(audio_embeds_vf)) 
        audio_embeds = rearrange(audio_embeds, "(bz f) c -> bz f c", bz=B)
        audio_embeds_vf = rearrange(audio_embeds_vf, "(bz f) c -> bz f c", bz=B)
        audio_embeds_c = torch.concat([audio_embeds, audio_embeds_vf], dim=1) 
        batch_size_c, N_t, C_a = audio_embeds_c.shape
        audio_embeds_c = audio_embeds_c.view(batch_size_c*N_t, C_a)

        # second projection
        audio_embeds_c = torch.relu(self.proj2(audio_embeds_c))

        context_tokens = self.proj3(audio_embeds_c).reshape(batch_size_c*N_t, self.context_tokens, self.output_dim)

        # normalization and reshape
        with amp.autocast(dtype=torch.float32):
            context_tokens = self.norm(context_tokens)
        context_tokens = rearrange(context_tokens, "(bz f) m c -> bz f m c", f=video_length)

        return context_tokens