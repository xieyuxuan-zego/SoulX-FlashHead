"""DiT inference optimizations for single-GPU Pro.

Modes (selected by environment variables at pipeline construction):
  off                  : keep original eager behavior
  compile_blocks       : torch.compile ONE functional DiT block and reuse it for all 30 blocks
  graph                : capture the deterministic full DiT forward in a CUDA Graph (eager blocks)
  compile_blocks_graph : CUDA Graph capture of the forward that calls the shared compiled block

The persistent state of the diffusion sampler (timestep schedule, noise RNG, latent history, audio context)
stays outside the compiled block / captured graph.  Only the deterministic DiT forward is compiled/captured.
"""
from __future__ import annotations

import os
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from einops import rearrange

from flash_head.src.modules.fused_rmsnorm_rope import rmsnorm_rope
from flash_head.src.modules.flash_head_model import (
    can_use_fused_rope,
    can_use_usp_sparse,
    is_dense_self_attn,
    read_self_attn_config,
    rope_cos_sin,
    rope_cos_sin_usp,
    self_attn_dispatch_nhd,
    sinusoidal_embedding_1d,
    usp_attention_forward,
    usp_fused_rope_enabled,
)
from flash_head.configs.inference_config import AUDIO_SDPA, USE_LOSSY_ACCEL

try:
    from sageattention import sageattn as _sageattn
except Exception:  # pragma: no cover
    _sageattn = None


def _sage_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Attention callable used by the functional block (NHD layout, bf16 in/out)."""
    if _sageattn is not None:
        return _sageattn(q, k, v, tensor_layout="NHD", is_causal=False)
    # fallback: use torch SDPA (only for environments without sageattention)
    q_ = q.permute(0, 2, 1, 3)
    k_ = k.permute(0, 2, 1, 3)
    v_ = v.permute(0, 2, 1, 3)
    out = F.scaled_dot_product_attention(q_, k_, v_)
    return out.permute(0, 2, 1, 3)


# ---------------------------------------------------------------------------
# Shared functional DiT block.  All 30 blocks have the same shapes and code;
# passing the weights as tensor inputs lets Dynamo/Inductor compile the graph
# once and reuse it for every block (avoiding a 30-layer full-model graph).
# ---------------------------------------------------------------------------

PARAM_COUNT = 27
DUAL_PRE_COUNT = 9
DUAL_POST_COUNT = 18


def extract_block_params(block) -> Tuple[torch.Tensor, ...]:
    if getattr(block.cross_attn, "has_image_input", False):
        raise RuntimeError("dit_opt does not support has_image_input=True")
    sa = block.self_attn
    ca = block.cross_attn
    ffn0, ffn2 = block.ffn[0], block.ffn[2]
    return (
        sa.q.weight, sa.q.bias,
        sa.k.weight, sa.k.bias,
        sa.v.weight, sa.v.bias,
        sa.o.weight, sa.o.bias,
        sa.norm_q.weight, sa.norm_k.weight,
        ca.q.weight, ca.q.bias,
        ca.k.weight, ca.k.bias,
        ca.v.weight, ca.v.bias,
        ca.o.weight, ca.o.bias,
        ca.norm_q.weight, ca.norm_k.weight,
        block.norm3.weight, block.norm3.bias,
        ffn0.weight, ffn0.bias,
        ffn2.weight, ffn2.bias,
        block.modulation,
    )


def functional_dit_block(
    x: torch.Tensor,          # [1, L, D] bf16
    context: torch.Tensor,    # [F, 32, D] bf16 (F=9)
    t_mod: torch.Tensor,      # [1, 6, D] bf16
    cos32: torch.Tensor,      # [L, head_dim/2] fp32
    sin32: torch.Tensor,      # [L, head_dim/2] fp32
    params: List[torch.Tensor],
    num_heads: int,
    eps: float,
):
    (qw, qb, kw, kb, vw, vb, ow, ob, nqw, nkw,
     cqw, cqb, ckw, ckb, cvw, cvb, cow, cob, cnqw, cnkw,
     n3w, n3b, f0w, f0b, f2w, f2b, modulation) = params

    # ---- modulation ----
    t_mod_ = t_mod.to(dtype=x.dtype)
    e = (modulation.to(dtype=t_mod_.dtype) + t_mod_).chunk(6, dim=1)

    # ---- self attention (fused RMSNorm+RoPE kernel, same as original path) ----
    x_n1 = F.layer_norm(x, (x.shape[-1],), None, None, eps) * (1 + e[1]) + e[0]
    q = rmsnorm_rope(F.linear(x_n1, qw, qb)[0], nqw, cos32, sin32, eps)[None]
    k = rmsnorm_rope(F.linear(x_n1, kw, kb)[0], nkw, cos32, sin32, eps)[None]
    v = F.linear(x_n1, vw, vb)

    b, s, _ = q.shape
    q_a = rearrange(q, "b s (n d) -> b s n d", n=num_heads)
    k_a = rearrange(k, "b s (n d) -> b s n d", n=num_heads)
    v_a = rearrange(v, "b s (n d) -> b s n d", n=num_heads)
    attn_out = _sage_attn(q_a, k_a, v_a)
    attn_out = rearrange(attn_out, "b s n d -> b s (n d)", n=num_heads)
    y = F.linear(attn_out, ow, ob)
    x = x + y * e[2]

    # ---- cross attention ----
    x_1 = rearrange(F.layer_norm(x, (x.shape[-1],), n3w, n3b, eps),
                    "b (f l) c -> (b f) l c", f=context.shape[1])
    ctx_1 = context.squeeze(0)
    # CrossAttention.norm_q / norm_k are RMSNorm (fp32 normalize -> cast -> weight multiply)
    cq = F.linear(x_1, cqw, cqb)
    cq_f = cq.float()
    cq = (cq_f * torch.rsqrt(cq_f.pow(2).mean(dim=-1, keepdim=True) + eps)).to(cq.dtype) * cnqw
    ck = F.linear(ctx_1, ckw, ckb)
    ck_f = ck.float()
    ck = (ck_f * torch.rsqrt(ck_f.pow(2).mean(dim=-1, keepdim=True) + eps)).to(ck.dtype) * cnkw
    cv = F.linear(ctx_1, cvw, cvb)
    b2, s2, _ = cq.shape
    cq_a = rearrange(cq, "b s (n d) -> b s n d", n=num_heads)
    ck_a = rearrange(ck, "b s (n d) -> b s n d", n=num_heads)
    cv_a = rearrange(cv, "b s (n d) -> b s n d", n=num_heads)
    if AUDIO_SDPA:
        cattn = F.scaled_dot_product_attention(
            cq_a.transpose(1, 2), ck_a.transpose(1, 2), cv_a.transpose(1, 2)
        ).transpose(1, 2)
    else:
        cattn = _sage_attn(cq_a, ck_a, cv_a)
    cattn = rearrange(cattn, "b s n d -> b s (n d)", n=num_heads)
    cout = F.linear(cattn, cow, cob).flatten(0, 1).unsqueeze(0)
    x = x + cout

    # ---- FFN ----
    y = F.layer_norm(x, (x.shape[-1],), None, None, eps) * (1 + e[4]) + e[3]
    y = F.linear(F.gelu(F.linear(y, f0w, f0b), approximate="tanh"), f2w, f2b)
    x = x + y * e[5]
    return x


def extract_dual_params(block):
    if getattr(block.cross_attn, "has_image_input", False):
        raise RuntimeError("dit_opt does not support has_image_input=True")
    sa = block.self_attn
    ca = block.cross_attn
    ffn0, ffn2 = block.ffn[0], block.ffn[2]
    pre = (
        sa.q.weight, sa.q.bias,
        sa.k.weight, sa.k.bias,
        sa.v.weight, sa.v.bias,
        sa.norm_q.weight, sa.norm_k.weight,
        block.modulation,
    )
    post = (
        sa.o.weight, sa.o.bias,
        ca.q.weight, ca.q.bias,
        ca.k.weight, ca.k.bias,
        ca.v.weight, ca.v.bias,
        ca.o.weight, ca.o.bias,
        ca.norm_q.weight, ca.norm_k.weight,
        block.norm3.weight, block.norm3.bias,
        ffn0.weight, ffn0.bias,
        ffn2.weight, ffn2.bias,
    )
    if len(pre) != DUAL_PRE_COUNT or len(post) != DUAL_POST_COUNT:
        raise RuntimeError("unexpected dual parameter counts %d + %d"
                           % (len(pre), len(post)))
    return pre, post


def functional_dit_pre_attn(x, t_mod, cos32, sin32, pre_params, num_heads, eps):
    """Dual-GPU two-part compiled block: modulation + LayerNorm + QKV + fused RoPE."""
    qw, qb, kw, kb, vw, vb, nqw, nkw, modulation = pre_params
    t_mod_ = t_mod.to(dtype=x.dtype)
    e = (modulation.to(dtype=t_mod_.dtype) + t_mod_).chunk(6, dim=1)
    x_n1 = F.layer_norm(x, (x.shape[-1],), None, None, eps) * (1 + e[1]) + e[0]
    q = rmsnorm_rope(F.linear(x_n1, qw, qb)[0], nqw, cos32, sin32, eps)[None]
    k = rmsnorm_rope(F.linear(x_n1, kw, kb)[0], nkw, cos32, sin32, eps)[None]
    v = F.linear(x_n1, vw, vb)
    q = rearrange(q, "b s (n d) -> b s n d", n=num_heads)
    k = rearrange(k, "b s (n d) -> b s n d", n=num_heads)
    v = rearrange(v, "b s (n d) -> b s n d", n=num_heads)
    return q, k, v, e[2], e[3], e[4], e[5]


def functional_dit_post_attn(x, attn_out, context_rank, e2, e3, e4, e5,
                             post_params, num_heads, eps):
    """Dual-GPU two-part compiled block: Self-Attn out + Cross-Attn + FFN."""
    (ow, ob, cqw, cqb, ckw, ckb, cvw, cvb, cow, cob,
     cnqw, cnkw, n3w, n3b, f0w, f0b, f2w, f2b) = post_params
    attn_out = rearrange(attn_out, "b s n d -> b s (n d)", n=num_heads)
    y = F.linear(attn_out, ow, ob)
    x = x + y * e2

    x_1 = rearrange(F.layer_norm(x, (x.shape[-1],), n3w, n3b, eps),
                    "b (f l) c -> (b f) l c", f=context_rank.shape[0])
    cq = F.linear(x_1, cqw, cqb)
    cq_f = cq.float()
    cq = (cq_f * torch.rsqrt(cq_f.pow(2).mean(dim=-1, keepdim=True) + eps)).to(cq.dtype) * cnqw
    ck = F.linear(context_rank, ckw, ckb)
    ck_f = ck.float()
    ck = (ck_f * torch.rsqrt(ck_f.pow(2).mean(dim=-1, keepdim=True) + eps)).to(ck.dtype) * cnkw
    cv = F.linear(context_rank, cvw, cvb)
    cq_a = rearrange(cq, "b s (n d) -> b s n d", n=num_heads)
    ck_a = rearrange(ck, "b s (n d) -> b s n d", n=num_heads)
    cv_a = rearrange(cv, "b s (n d) -> b s n d", n=num_heads)
    if AUDIO_SDPA:
        cattn = F.scaled_dot_product_attention(
            cq_a.transpose(1, 2), ck_a.transpose(1, 2), cv_a.transpose(1, 2)
        ).transpose(1, 2)
    else:
        cattn = _sage_attn(cq_a, ck_a, cv_a)
    cattn = rearrange(cattn, "b s n d -> b s (n d)", n=num_heads)
    cout = F.linear(cattn, cow, cob).flatten(0, 1).unsqueeze(0)
    x = x + cout

    y = F.layer_norm(x, (x.shape[-1],), None, None, eps) * (1 + e4) + e3
    y = F.linear(F.gelu(F.linear(y, f0w, f0b), approximate="tanh"), f2w, f2b)
    x = x + y * e5
    return x


def _read_dynamo_frames():
    try:
        from torch._dynamo.utils import counters
        out = {}
        for group in ("stats", "aot_autograd", "inductor", "frames"):
            try:
                vals = counters.get(group, {})
                if vals:
                    out[group] = {str(k): int(v) if isinstance(v, (int, float)) else v
                                  for k, v in dict(vals).items()}
            except Exception:
                pass
        return out
    except Exception as exc:
        return {"error": "%s: %s" % (type(exc).__name__, exc)}


class CompiledBlockStack:
    """Shared compiled block function applied repeatedly with per-block weights."""

    def __init__(self, model, compile_mode="default", fullgraph=True,
                 dynamic=False, use_cuda_graphs=False):
        self.model = model
        self.num_heads = int(model.config.num_heads)
        self.eps = float(getattr(model.config, "eps", 1e-6))
        self.block_params = [list(extract_block_params(b)) for b in model.blocks]
        if len(self.block_params) and len(self.block_params[0]) != PARAM_COUNT:
            raise RuntimeError("unexpected parameter count %d" % len(self.block_params[0]))
        # Inductor defaults to min(32, cpu_count) persistent compile worker subprocesses.
        # One shared block graph does not need that pool, and on this 64-core host the
        # idle pool retained ~9 GiB RSS; default to one in-process compile thread.
        self.compile_threads = int(os.environ.get("FLASHHEAD_DIT_COMPILE_THREADS", "1"))
        import torch._inductor.config as inductor_config
        inductor_config.compile_threads = self.compile_threads
        if compile_mode in ("", "default"):
            # keep manual CUDA Graph capture possible later; Inductor's own cudagraphs off
            fn = torch.compile(functional_dit_block, fullgraph=fullgraph, dynamic=dynamic,
                               options={"triton.cudagraphs": bool(use_cuda_graphs)})
        else:
            fn = torch.compile(functional_dit_block, mode=compile_mode,
                               fullgraph=fullgraph, dynamic=dynamic)
        self.fn = fn
        self.compile_mode = compile_mode
        self.fullgraph = fullgraph
        self.dynamic = dynamic
        self.compile_seconds = 0.0
        self.compile_calls = 0
        self._compiled = False
        self.dynamo_frames_before = _read_dynamo_frames()
        self.dynamo_frames_after = None

    def run(self, model, x, context, t_mod, cos32, sin32):
        if not self._compiled:
            t0 = torch.cuda.Event(enable_timing=True)
            t1 = torch.cuda.Event(enable_timing=True)
            # CPU wall around first call is what matters for cold compile cost
            import time
            tt = time.monotonic()
            self.compile_seconds = 0.0
            self._compile_t0 = tt
        out = x
        for bp in self.block_params:
            out = self.fn(out, context, t_mod, cos32, sin32, bp, self.num_heads, self.eps)
        if not self._compiled:
            import time
            self.compile_seconds = time.monotonic() - self._compile_t0
            self.compile_calls += 1
            self._compiled = True
            self.dynamo_frames_after = _read_dynamo_frames()
        return out


class CompiledDualBlockStack:
    """Shared pair of compiled pre/post-attention functions for USP dual GPU."""

    def __init__(self, model, compile_mode="default", fullgraph=True,
                 dynamic=False, use_cuda_graphs=False):
        self.model = model
        self.num_heads = int(model.config.num_heads)
        self.eps = float(getattr(model.config, "eps", 1e-6))
        self.pre_params = []
        self.post_params = []
        for b in model.blocks:
            pre, post = extract_dual_params(b)
            self.pre_params.append(list(pre))
            self.post_params.append(list(post))
        self.compile_threads = int(os.environ.get("FLASHHEAD_DIT_COMPILE_THREADS", "1"))
        import torch._inductor.config as inductor_config
        inductor_config.compile_threads = self.compile_threads

        def _compile(fn):
            if compile_mode in ("", "default"):
                return torch.compile(fn, fullgraph=fullgraph, dynamic=dynamic,
                                     options={"triton.cudagraphs": bool(use_cuda_graphs)})
            return torch.compile(fn, mode=compile_mode, fullgraph=fullgraph,
                                 dynamic=dynamic,
                                 options={"triton.cudagraphs": bool(use_cuda_graphs)})

        self.pre_fn = _compile(functional_dit_pre_attn)
        self.post_fn = _compile(functional_dit_post_attn)
        self.compile_mode = compile_mode
        self.fullgraph = fullgraph
        self.dynamic = dynamic
        self.compile_seconds = 0.0
        self.compile_calls = 0
        self._compiled = False
        self._compile_t0 = 0.0
        self.dynamo_frames_before = _read_dynamo_frames()
        self.dynamo_frames_after = None

    def run(self, model, x, context_rank, t_mod, cos32, sin32, attn_fn):
        if not self._compiled:
            import time
            self._compile_t0 = time.monotonic()
        out = x
        for pre, post in zip(self.pre_params, self.post_params):
            q, k, v, e2, e3, e4, e5 = self.pre_fn(
                out, t_mod, cos32, sin32, pre, self.num_heads, self.eps)
            attn_out = attn_fn(q, k, v)
            out = self.post_fn(out, attn_out, context_rank, e2, e3, e4, e5,
                               post, self.num_heads, self.eps)
        if not self._compiled:
            import time
            self.compile_seconds = time.monotonic() - self._compile_t0
            self.compile_calls += 1
            self._compiled = True
            self.dynamo_frames_after = _read_dynamo_frames()
        return out


class CompiledSparseBlockStack:
    """Two-stage compiled block stack for sol_triton self-attention (single GPU).

    pre_attn (compiled) -> policy-dispatched Self-Attention outside the graph ->
    post_attn (compiled; O proj/residual + untouched Sage audio cross-attn +
    FFN).  Compiled once, fullgraph=True and dynamic=False.
    """

    def __init__(self, model, compile_mode="default", compile_threads=1):
        self.model = model
        self.num_heads = int(model.config.num_heads)
        self.eps = float(getattr(model.config, "eps", 1e-6))
        self.pre_params = []
        self.post_params = []
        for b in model.blocks:
            pre, post = extract_dual_params(b)
            self.pre_params.append(list(pre))
            self.post_params.append(list(post))
        self.compile_threads = int(compile_threads)
        import torch._inductor.config as inductor_config
        inductor_config.compile_threads = self.compile_threads
        if compile_mode in ("", "default"):
            opts = {"triton.cudagraphs": False}
            self.pre_fn = torch.compile(
                functional_dit_pre_attn, fullgraph=True, dynamic=False,
                options=opts)
            self.post_fn = torch.compile(
                functional_dit_post_attn, fullgraph=True, dynamic=False,
                options=opts)
        else:
            self.pre_fn = torch.compile(
                functional_dit_pre_attn, mode=compile_mode, fullgraph=True,
                dynamic=False)
            self.post_fn = torch.compile(
                functional_dit_post_attn, mode=compile_mode, fullgraph=True,
                dynamic=False)
        self.compile_mode = compile_mode
        self.fullgraph = True
        self.dynamic = False
        self.compile_seconds = 0.0
        self.compile_calls = 0
        self._compiled = False
        self._compile_t0 = 0.0
        self.dynamo_frames_before = _read_dynamo_frames()
        self.dynamo_frames_after = None

    def run(self, model, x, context_flat, t_mod, cos32, sin32, attn_fn):
        if not self._compiled:
            import time
            self._compile_t0 = time.monotonic()
        out = x
        for layer_idx, (pre, post) in enumerate(zip(self.pre_params,
                                                    self.post_params)):
            q, k, v, e2, e3, e4, e5 = self.pre_fn(
                out, t_mod, cos32, sin32, pre, self.num_heads, self.eps)
            attn_out = attn_fn(q, k, v, layer_idx)
            out = self.post_fn(out, attn_out, context_flat, e2, e3, e4, e5,
                               post, self.num_heads, self.eps)
        if not self._compiled:
            import time
            self.compile_seconds = time.monotonic() - self._compile_t0
            self.compile_calls += 1
            self._compiled = True
            self.dynamo_frames_after = _read_dynamo_frames()
        return out


class DitOptimizer:
    def __init__(self, model, mode: str, compile_mode: str = "default",
                 fullgraph: bool = True, dynamic: bool = False):
        self.model = model
        self.mode = mode
        self.compile_mode = compile_mode
        self.fullgraph = fullgraph
        self.dynamic = dynamic
        self.is_usp = bool(getattr(model, "use_usp", False))
        self.self_attn_cfg = read_self_attn_config()
        self.self_attn_mode = self.self_attn_cfg.mode
        self.sol_tau = self.self_attn_cfg.tau
        self.sol_guard = self.self_attn_cfg.guard
        self.block_stack: Optional[CompiledBlockStack] = None
        self.dual_block_stack: Optional[CompiledDualBlockStack] = None
        self.sparse_block_stack: Optional[CompiledSparseBlockStack] = None
        self.functional_params = [list(extract_block_params(b)) for b in model.blocks]
        self.num_heads = int(model.config.num_heads)
        self.eps = float(getattr(model.config, "eps", 1e-6))
        self._usp_attn = None
        if self.self_attn_mode == "sol_triton" and mode in (
                "graph", "compile_blocks_graph"):
            raise RuntimeError(
                "FLASHHEAD_SELF_ATTN_MODE=sol_triton does not support "
                "FLASHHEAD_DIT_MODE=%s" % mode)
        if self.self_attn_mode == "sol_triton" and mode == "functional_eager":
            raise RuntimeError(
                "FLASHHEAD_SELF_ATTN_MODE=sol_triton does not support "
                "FLASHHEAD_DIT_MODE=functional_eager")
        if mode in ("compile_blocks", "compile_blocks_graph"):
            if self.is_usp:
                if mode != "compile_blocks":
                    raise RuntimeError("dual USP only supports FLASHHEAD_DIT_MODE=compile_blocks")
                self.dual_block_stack = CompiledDualBlockStack(
                    model, compile_mode=compile_mode, fullgraph=fullgraph,
                    dynamic=dynamic, use_cuda_graphs=False)
            elif self.self_attn_mode == "sol_triton":
                if mode != "compile_blocks":
                    raise RuntimeError("sol_triton only supports FLASHHEAD_DIT_MODE=compile_blocks")
                self.sparse_block_stack = CompiledSparseBlockStack(
                    model, compile_mode=compile_mode,
                    compile_threads=int(os.environ.get(
                        "FLASHHEAD_DIT_COMPILE_THREADS", "1")))
            else:
                self.block_stack = CompiledBlockStack(
                    model, compile_mode=compile_mode, fullgraph=fullgraph,
                    dynamic=dynamic, use_cuda_graphs=False)
        self.graph = None
        self.graph_meta = {}
        self.forward_calls = 0
        self.graph_replays = 0
        self.rope_cache = {}
        self.last_forward_timing = {}
        self.dense_self_attn_calls = 0
        self.sparse_self_attn_calls = 0
        self.self_attn_fallback_calls = 0
        self.dense_self_attn_calls_total = 0
        self.sparse_self_attn_calls_total = 0
        self.self_attn_fallback_calls_total = 0

    def _get_usp_attn(self):
        if self._usp_attn is None:
            from flash_head.src.modules.flash_head_model import SAGE_ATTN_AVAILABLE
            from xfuser.core.long_ctx_attention import xFuserLongContextAttention
            from yunchang.kernels import AttnType
            attn_type = AttnType.SAGE_AUTO if SAGE_ATTN_AVAILABLE else AttnType.FA
            self._usp_attn = xFuserLongContextAttention(attn_type=attn_type)
        return self._usp_attn

    def reset_request_stats(self):
        self.dense_self_attn_calls = 0
        self.sparse_self_attn_calls = 0
        self.self_attn_fallback_calls = 0

    def _record_self_attn(self, used_sparse, fallback=False):
        if used_sparse:
            self.sparse_self_attn_calls += 1
            self.sparse_self_attn_calls_total += 1
        else:
            self.dense_self_attn_calls += 1
            self.dense_self_attn_calls_total += 1
            if fallback:
                self.self_attn_fallback_calls += 1
                self.self_attn_fallback_calls_total += 1

    def _record_dense_blocks(self, count):
        self.dense_self_attn_calls += int(count)
        self.dense_self_attn_calls_total += int(count)

    def _forward_usp_impl(self, model, x, t, t_mod, context, grid_sizes,
                          use_compiled, step_idx=None):
        x = torch.chunk(x, model.sp_size, dim=1)[model.sp_rank]
        fused_rope = usp_fused_rope_enabled() and can_use_fused_rope(x)
        rope = model.get_usp_rope(grid_sizes, x.shape[1]) if fused_rope else None
        num_layers = len(model.blocks)
        cfg = self.self_attn_cfg
        if use_compiled and self.dual_block_stack is not None and rope is not None:
            context_1 = context.squeeze(0)
            context_1 = context_1.unsqueeze(1).repeat(
                1, model.sp_size, 1, 1).flatten(0, 1)
            context_rank = torch.chunk(context_1, model.sp_size, dim=0)[model.sp_rank]
            cos32, sin32 = rope[2], rope[3]
            attn = self._get_usp_attn()
            layer_state = [0]

            def attn_fn(q, k, v):
                layer_idx = layer_state[0]
                layer_state[0] = layer_idx + 1
                dense = is_dense_self_attn(
                    step_idx, layer_idx, num_layers, cfg.mode, cfg.guard)
                if dense:
                    self._record_self_attn(False)
                    return usp_attention_forward(
                        q, k, v, attn, model.sp_size, use_sparse=False)
                if can_use_usp_sparse(q, k, v, model.sp_size):
                    self._record_self_attn(True)
                    return usp_attention_forward(
                        q, k, v, attn, model.sp_size, use_sparse=True,
                        sol_tau=cfg.tau)
                self._record_self_attn(False, fallback=True)
                return usp_attention_forward(
                    q, k, v, attn, model.sp_size, use_sparse=False)

            x = self.dual_block_stack.run(
                model, x, context_rank, t_mod, cos32, sin32, attn_fn)
        else:
            for layer_idx, block in enumerate(model.blocks):
                dense = is_dense_self_attn(
                    step_idx, layer_idx, num_layers, cfg.mode, cfg.guard)
                x = block(x, context, t_mod, model.freqs, grid_sizes, rope,
                          step_idx=step_idx)
                self._record_self_attn(not dense)
        x = model.head(x, t)
        from xfuser.core.distributed import get_sp_group
        x = get_sp_group().all_gather(x, dim=1)
        x = model.unpatchify(x, grid_sizes)
        return x

    # -- pure forward (same math as WanModelAudioProject.forward) -----------
    def _forward_impl(self, model, x, timestep, context, y, use_compiled: bool,
                      step_idx=None):
        if model.freqs.device != x.device:
            model.freqs = model.freqs.to(x.device)

        x = torch.cat([x, y], dim=1)
        x, grid_sizes = model.patchify(x)
        t = model.time_embedding(
            sinusoidal_embedding_1d(model.freq_dim, timestep.to(dtype=x.dtype)))
        t_mod = model.time_projection(t).unflatten(1, (6, model.dim))

        audio_cond = context.to(device=x.device, dtype=x.dtype)
        first_frame_audio = audio_cond[:, :1, ...]
        latter_frames_audio = rearrange(
            audio_cond[:, 1:, ...],
            "b (n_latent n_frame) w s c -> b n_latent n_frame w s c",
            n_frame=model.vae_scale)
        mid_idx = model.audio_window // 2
        first_of_group = latter_frames_audio[:, :, :1, :mid_idx + 1, ...]
        middle_of_group = latter_frames_audio[:, :, 1:-1, mid_idx:mid_idx + 1, ...]
        last_of_group = latter_frames_audio[:, :, -1:, mid_idx:, ...]
        latter_frames_audio_processed = torch.cat([
            rearrange(first_of_group, "b n_latent n_f w s c -> b n_latent (n_f w) s c"),
            rearrange(middle_of_group, "b n_latent n_f w s c -> b n_latent (n_f w) s c"),
            rearrange(last_of_group, "b n_latent n_f w s c -> b n_latent (n_f w) s c"),
        ], dim=2)
        context = model.audio_proj(first_frame_audio, latter_frames_audio_processed).to(x.dtype)

        if model.use_usp:
            return self._forward_usp_impl(model, x, t, t_mod, context,
                                          grid_sizes, use_compiled,
                                          step_idx=step_idx)

        # rope table: cache the two fp64 tensors by grid, convert fp32 for fused kernel
        grid_key = tuple(int(v) for v in grid_sizes)
        rope = self.rope_cache.get(grid_key)
        if rope is None:
            rope64 = rope_cos_sin(model.freqs, grid_sizes)
            cos32 = rope64[0].view(rope64[0].shape[0], -1).float().contiguous()
            sin32 = rope64[1].view(rope64[1].shape[0], -1).float().contiguous()
            rope = (rope64[0], rope64[1], cos32, sin32)
            self.rope_cache[grid_key] = rope
        cos32, sin32 = rope[2], rope[3]

        cfg = self.self_attn_cfg
        num_layers = len(model.blocks)
        if use_compiled and self.sparse_block_stack is not None:
            context_flat = context.squeeze(0)

            def attn_fn(q, k, v, layer_idx):
                dense = is_dense_self_attn(
                    step_idx, layer_idx, num_layers, cfg.mode, cfg.guard)
                out, used_sparse = self_attn_dispatch_nhd(
                    q, k, v, cfg, step_idx, layer_idx, num_layers)
                self._record_self_attn(
                    used_sparse, fallback=(not dense and not used_sparse))
                return out

            x = self.sparse_block_stack.run(
                model, x, context_flat, t_mod, cos32, sin32, attn_fn)
        elif use_compiled and self.block_stack is not None:
            x = self.block_stack.run(model, x, context, t_mod, cos32, sin32)
            self._record_dense_blocks(num_layers)
        elif self.mode == "functional_eager":
            for bp in self.functional_params:
                x = functional_dit_block(x, context, t_mod, cos32, sin32, bp,
                                         self.num_heads, self.eps)
            self._record_dense_blocks(num_layers)
        else:
            # eager reference path identical to original forward
            rope_full = rope if (x.is_cuda and x.shape[0] == 1 and x.dtype == torch.bfloat16
                                 and USE_LOSSY_ACCEL) else None
            for layer_idx, block in enumerate(model.blocks):
                dense = is_dense_self_attn(
                    step_idx, layer_idx, num_layers, cfg.mode, cfg.guard)
                x = block(x, context, t_mod, model.freqs, grid_sizes, rope_full,
                          step_idx=step_idx)
                self._record_self_attn(not dense)
        x = model.head(x, t)
        x = model.unpatchify(x, grid_sizes)
        return x

    def _capture_graph(self, model, template_x, template_t, template_context, template_y):
        if self.graph is not None:
            return
        import time
        t0 = time.monotonic()
        sx = template_x.clone()
        sy = template_y.clone()
        sc = template_context.clone()
        st = template_t.clone()
        use_compiled = self.block_stack is not None
        # warmup on a side stream (3 iterations) so Triton / cudnn / compiler work is not captured
        warm_stream = torch.cuda.Stream()
        warm_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warm_stream):
            for _ in range(3):
                _ = self._forward_impl(model, sx, st, sc, sy, use_compiled)
        torch.cuda.current_stream().wait_stream(warm_stream)
        # ensure warmup finished before capture
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        capture_stream = torch.cuda.Stream()
        capture_stream.wait_stream(torch.cuda.current_stream())
        # capture on side stream
        with torch.cuda.graph(self.graph, stream=capture_stream):
            out = self._forward_impl(model, sx, st, sc, sy, use_compiled,
                                     step_idx=None)
        torch.cuda.current_stream().wait_stream(capture_stream)
        torch.cuda.synchronize()
        self.static_x = sx
        self.static_y = sy
        self.static_context = sc
        self.static_t = st
        self.static_out = out
        self.graph_meta = {
            "capture_s": time.monotonic() - t0,
            "warmup_iters": 3,
            "use_compiled_blocks": use_compiled,
            "static_input_shapes": {
                "x": list(sx.shape), "y": list(sy.shape),
                "context": list(sc.shape), "timestep": list(st.shape),
            },
            "static_out_shape": list(out.shape),
        }

    def forward(self, model, x, timestep, context, y, step_idx=None):
        self.forward_calls += 1
        mode = self.mode
        if mode in ("graph", "compile_blocks_graph"):
            if self.graph is None:
                self._capture_graph(model, x, timestep, context, y)
            # copy new inputs into static buffers (shape fixed for a request)
            self.static_x.copy_(x)
            self.static_y.copy_(y)
            self.static_context.copy_(context)
            self.static_t.copy_(timestep)
            self.graph.replay()
            self.graph_replays += 1
            self._record_dense_blocks(len(model.blocks))
            return self.static_out
        use_compiled = (self.block_stack is not None or
                        self.dual_block_stack is not None or
                        self.sparse_block_stack is not None)
        return self._forward_impl(model, x, timestep, context, y, use_compiled,
                                  step_idx=step_idx)

    def summary(self):
        d = {
            "mode": self.mode,
            "forward_calls": self.forward_calls,
            "graph_replays": self.graph_replays,
            "compile_mode": self.compile_mode,
            "fullgraph": self.fullgraph,
            "dynamic": self.dynamic,
            "compiled_block_shared": (self.block_stack is not None or
                                      self.dual_block_stack is not None or
                                      self.sparse_block_stack is not None),
            "rope_cache_keys": len(self.rope_cache),
            "graph": self.graph_meta,
            "self_attn_mode": self.self_attn_mode,
            "sol_tau": self.sol_tau,
            "sol_guard": self.sol_guard,
            "dense_self_attn_calls": self.dense_self_attn_calls,
            "sparse_self_attn_calls": self.sparse_self_attn_calls,
            "self_attn_fallback_calls": self.self_attn_fallback_calls,
            "dense_self_attn_calls_total": self.dense_self_attn_calls_total,
            "sparse_self_attn_calls_total": self.sparse_self_attn_calls_total,
            "self_attn_fallback_calls_total": self.self_attn_fallback_calls_total,
        }
        if self.sparse_block_stack is not None:
            b = self.sparse_block_stack
            d["sparse_block_compile"] = {
                "compile_seconds_first_forward": b.compile_seconds,
                "compile_calls": b.compile_calls,
                "blocks_reusing_one_pair": len(b.pre_params),
                "inductor_compile_threads": b.compile_threads,
                "fullgraph": b.fullgraph,
                "dynamic": b.dynamic,
                "dynamo_frames_before": b.dynamo_frames_before,
                "dynamo_frames_after": b.dynamo_frames_after,
            }
        if self.block_stack is not None:
            b = self.block_stack
            d["block_compile"] = {
                "compile_seconds_first_forward": b.compile_seconds,
                "compile_calls": b.compile_calls,
                "blocks_reusing_one_function": len(b.block_params),
                "inductor_compile_threads": b.compile_threads,
                "dynamo_frames_before": b.dynamo_frames_before,
                "dynamo_frames_after": b.dynamo_frames_after,
            }
        if self.dual_block_stack is not None:
            b = self.dual_block_stack
            d["dual_block_compile"] = {
                "compile_seconds_first_forward": b.compile_seconds,
                "compile_calls": b.compile_calls,
                "blocks_reusing_one_pair": len(b.pre_params),
                "inductor_compile_threads": b.compile_threads,
                "dynamo_frames_before": b.dynamo_frames_before,
                "dynamo_frames_after": b.dynamo_frames_after,
            }
        return d


ALLOWED_MODES = ("off", "functional_eager", "compile_blocks", "graph", "compile_blocks_graph")


def maybe_enable_dit_optimizer(model):
    self_attn_cfg = read_self_attn_config()
    mode = os.environ.get("FLASHHEAD_DIT_MODE", "off").strip()
    if mode in ("", "none", "baseline"):
        mode = "off"
    if mode not in ALLOWED_MODES:
        raise RuntimeError("unknown FLASHHEAD_DIT_MODE=%r (allowed %s)" % (mode, ALLOWED_MODES))
    if mode == "off":
        model._dit_optimizer = None
        return None
    compile_mode = os.environ.get("FLASHHEAD_DIT_COMPILE_MODE", "default")
    fullgraph = os.environ.get("FLASHHEAD_DIT_FULLGRAPH", "1") == "1"
    dynamic = os.environ.get("FLASHHEAD_DIT_DYNAMIC", "0") == "1"
    opt = DitOptimizer(model, mode, compile_mode=compile_mode,
                       fullgraph=fullgraph, dynamic=dynamic)
    model._dit_optimizer = opt
    print("DIT_OPT_ENABLED %s" % {
        "mode": mode, "compile_mode": compile_mode,
        "fullgraph": fullgraph, "dynamic": dynamic,
        "blocks": len(model.blocks),
        "use_usp": bool(getattr(model, "use_usp", False)),
        "self_attn_mode": self_attn_cfg.mode,
        "sol_tau": self_attn_cfg.tau,
        "sol_guard": self_attn_cfg.guard,
    }, flush=True)
    return opt
