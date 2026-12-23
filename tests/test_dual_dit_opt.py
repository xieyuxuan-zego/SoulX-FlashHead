"""Tests for Phase 1A/1B/1C dual-GPU DiT optimizations."""

import json
import os
import subprocess
import sys
import tempfile
import unittest

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

if "--comm-worker" in sys.argv:
    # torchrun workers set WORLD_SIZE=2 before importing flash_head.
    from flash_head.xfuser_compat import apply as _compat_apply
    from flash_head.xfuser_compat import patch_ring_sage_attention as _compat_patch

    _compat_apply()
    _compat_patch()

from flash_head.src.modules.flash_head_model import (
    RMSNorm,
    precompute_freqs_cis_3d,
    rope_apply,
    rope_cos_sin_usp,
    usp_attention_forward,
    usp_packed_attention,
)
from flash_head.src.modules.fused_rmsnorm_rope import rmsnorm_rope


def _rel_l2(a, b):
    af = a.float()
    bf = b.float()
    return float((torch.linalg.vector_norm(af - bf) /
                  torch.linalg.vector_norm(bf).clamp_min(1e-12)).item())


def _max_abs(a, b):
    return float((a.float() - b.float()).abs().max().item())


class _FakeUspAttn:
    """Deterministic stand-in for xFuserLongContextAttention in math equivalence tests."""

    def __call__(self, attn, query, key, value, **kwargs):
        return (query.float() * 0.5 + key.float() * 0.25 + value.float() * 0.25).to(query.dtype)


class DualDitOptTests(unittest.TestCase):
    def test_rope_cos_sin_usp_matches_original(self):
        freqs = precompute_freqs_cis_3d(128)
        torch.manual_seed(20261223)
        cases = [((9, 64, 48), 13824), ((9, 63, 47), 13325)]
        for grid, s_per_rank in cases:
            for rank in (0, 1):
                x = torch.randn(1, s_per_rank, 12, 128, dtype=torch.bfloat16)
                ref = rope_apply(x, freqs, grid, use_usp=True, sp_size=2, sp_rank=rank)
                cos64, sin64 = rope_cos_sin_usp(freqs, grid, s_per_rank, 2, rank)
                self.assertEqual(tuple(cos64.shape), (s_per_rank, 1, 64))
                self.assertEqual(cos64.dtype, torch.float64)
                self.assertEqual(sin64.dtype, torch.float64)
                x_i = x[0, :s_per_rank].to(torch.float64).reshape(s_per_rank, 12, -1, 2)
                a, b = x_i.unbind(-1)
                cos = cos64.view(s_per_rank, 1, 64)
                sin = sin64.view(s_per_rank, 1, 64)
                real = torch.stack([a * cos - b * sin, a * sin + b * cos],
                                   dim=-1).flatten(2)
                out = real.unsqueeze(0).to(x.dtype)
                self.assertTrue(torch.equal(out, ref), (grid, rank))
                if grid == (9, 63, 47) and rank == 1:
                    # pad_freqs uses 1+0j for the single padded token at index 26649.
                    self.assertTrue(bool((cos64[-1] == 1.0).all().item()))
                    self.assertTrue(bool((sin64[-1] == 0.0).all().item()))

    def test_fused_rope_matches_reference(self):
        if not torch.cuda.is_available():
            self.skipTest("needs CUDA GPU")
        torch.manual_seed(11)
        grid = (9, 64, 48)
        s_per_rank = 13824
        dim, heads, head_dim = 1536, 12, 128
        freqs = precompute_freqs_cis_3d(head_dim).cuda()
        norm = RMSNorm(dim, eps=1e-6).cuda().to(torch.bfloat16)
        with torch.no_grad():
            norm.weight.copy_(1 + 0.1 * torch.randn(dim, device="cuda"))
        for rank in (0, 1):
            x = torch.randn(1, s_per_rank, dim, device="cuda",
                            dtype=torch.bfloat16)
            with torch.no_grad():
                ref = rope_apply(norm(x).view(1, s_per_rank, heads, head_dim),
                                 freqs, grid, use_usp=True, sp_size=2,
                                 sp_rank=rank).flatten(2)
                cos64, sin64 = rope_cos_sin_usp(freqs, grid, s_per_rank, 2, rank)
                cos32 = cos64.view(s_per_rank, -1).float().contiguous()
                sin32 = sin64.view(s_per_rank, -1).float().contiguous()
                out = rmsnorm_rope(x[0], norm.weight, cos32, sin32, norm.eps)[None]
            max_abs = _max_abs(out, ref)
            rel_l2 = _rel_l2(out, ref)
            print("FUSED_ROPE_METRICS rank=%d max_abs_diff=%.6f rel_l2=%.6e" %
                  (rank, max_abs, rel_l2), flush=True)
            self.assertTrue(bool(torch.isfinite(out.float()).all().item()))
            self.assertLess(rel_l2, 2e-3)
            self.assertLess(max_abs, 0.125)
            del x, ref, out
            torch.cuda.empty_cache()

    def test_dual_functional_blocks_match_eager(self):
        if not torch.cuda.is_available():
            self.skipTest("needs CUDA GPU")
        from flash_head.src.modules.dit_opt import (
            extract_dual_params,
            functional_dit_post_attn,
            functional_dit_pre_attn,
        )
        from flash_head.src.modules.flash_head_model import DiTAudioBlock

        old_comm = os.environ.get("FLASHHEAD_USP_COMM_OPT")
        os.environ["FLASHHEAD_USP_COMM_OPT"] = "off"
        try:
            torch.manual_seed(5)
            dim, heads, head_dim, ffn_dim = 192, 2, 96, 384
            grid = (9, 4, 8)  # 288 full tokens -> 144 local tokens
            s_per_rank = 144
            freqs = precompute_freqs_cis_3d(head_dim).cuda()
            context = torch.randn(1, 9, 32, dim, device="cuda",
                                  dtype=torch.bfloat16)
            t_mod = torch.randn(1, 6, dim, device="cuda",
                                dtype=torch.bfloat16)
            x = torch.randn(1, s_per_rank, dim, device="cuda",
                            dtype=torch.bfloat16)
            block = DiTAudioBlock(False, dim, heads, ffn_dim, eps=1e-6).cuda()
            block = block.to(dtype=torch.bfloat16)
            fake = _FakeUspAttn()
            for rank in (0, 1):
                block.use_usp = True
                block.sp_size = 2
                block.sp_rank = rank
                block.self_attn.use_usp = True
                block.self_attn.sp_size = 2
                block.self_attn.sp_rank = rank
                block.self_attn.__dict__["_usp_attn"] = fake
                cos64, sin64 = rope_cos_sin_usp(freqs, grid, s_per_rank, 2, rank)
                rope = (cos64, sin64,
                        cos64.view(s_per_rank, -1).float().contiguous(),
                        sin64.view(s_per_rank, -1).float().contiguous())
                with torch.no_grad():
                    ref = block(x, context, t_mod, freqs, grid, rope)
                    pre, post = extract_dual_params(block)
                    q, k, v, e2, e3, e4, e5 = functional_dit_pre_attn(
                        x, t_mod, rope[2], rope[3], list(pre), heads, 1e-6)
                    attn_out = fake(None, query=q, key=k, value=v)
                    ctx1 = context.squeeze(0)
                    ctx1 = ctx1.unsqueeze(1).repeat(1, 2, 1, 1).flatten(0, 1)
                    context_rank = torch.chunk(ctx1, 2, dim=0)[rank]
                    out = functional_dit_post_attn(
                        x, attn_out, context_rank, e2, e3, e4, e5,
                        list(post), heads, 1e-6)
                max_abs = _max_abs(out, ref)
                rel_l2 = _rel_l2(out, ref)
                print("DUAL_BLOCK_METRICS rank=%d max_abs_diff=%.6f rel_l2=%.6e" %
                      (rank, max_abs, rel_l2), flush=True)
                self.assertTrue(bool(torch.isfinite(out.float()).all().item()))
                self.assertLess(max_abs, 0.125)
                self.assertLess(rel_l2, 5e-3)
        finally:
            if old_comm is None:
                os.environ.pop("FLASHHEAD_USP_COMM_OPT", None)
            else:
                os.environ["FLASHHEAD_USP_COMM_OPT"] = old_comm

    def test_packed_comm_matches_xfuser_2rank(self):
        if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
            self.skipTest("needs 2 CUDA GPUs")
        with tempfile.TemporaryDirectory() as folder:
            out_path = os.path.join(folder, "comm_equiv.json")
            env = os.environ.copy()
            env.pop("WORLD_SIZE", None)
            env.pop("RANK", None)
            env.pop("LOCAL_RANK", None)
            cmd = [
                sys.executable, "-m", "torch.distributed.run", "--standalone",
                "--nproc_per_node=2", "--max_restarts=0",
                os.path.abspath(__file__), "--comm-worker", out_path,
            ]
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True,
                                  timeout=300)
            self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
            with open(out_path) as f:
                result = json.load(f)
            print("PACKED_COMM_EQUIV", json.dumps(result, sort_keys=True),
                  flush=True)
            self.assertTrue(result["finite"])
            self.assertTrue(result["bit_equal"])
            self.assertEqual(result["max_abs_diff"], 0.0)
            self.assertLess(result["rel_l2"], 1e-6)


def _comm_worker(out_path):
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    from flash_head.xfuser_compat import apply, patch_ring_sage_attention
    apply()
    patch_ring_sage_attention()
    import torch.distributed as dist

    dist.init_process_group("nccl")
    try:
        from xfuser.core.distributed import (
            init_distributed_environment,
            initialize_model_parallel,
        )
        init_distributed_environment(rank=dist.get_rank(),
                                     world_size=dist.get_world_size())
        initialize_model_parallel(
            sequence_parallel_degree=dist.get_world_size(),
            ring_degree=1, ulysses_degree=dist.get_world_size())
        from xfuser.core.long_ctx_attention import xFuserLongContextAttention
        from yunchang.globals import PROCESS_GROUP
        from yunchang.kernels import AttnType

        torch.manual_seed(100 + rank)
        q = torch.randn(1, 13824, 12, 128, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(1, 13824, 12, 128, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(1, 13824, 12, 128, device="cuda", dtype=torch.bfloat16)
        attn = xFuserLongContextAttention(attn_type=AttnType.SAGE_AUTO)
        with torch.no_grad():
            out_off = attn(None, query=q, key=k, value=v)
            out_packed = usp_packed_attention(
                q, k, v, PROCESS_GROUP.ULYSSES_PG)
            old = os.environ.get("FLASHHEAD_USP_COMM_OPT")
            try:
                os.environ["FLASHHEAD_USP_COMM_OPT"] = "off"
                out_switch_off = usp_attention_forward(q, k, v, attn, world)
                os.environ["FLASHHEAD_USP_COMM_OPT"] = "packed"
                out_switch_packed = usp_attention_forward(q, k, v, attn, world)
            finally:
                if old is None:
                    os.environ.pop("FLASHHEAD_USP_COMM_OPT", None)
                else:
                    os.environ["FLASHHEAD_USP_COMM_OPT"] = old
        max_abs = _max_abs(out_off, out_packed)
        rel_l2 = _rel_l2(out_off, out_packed)
        finite = bool(torch.isfinite(out_packed.float()).all().item() and
                      torch.isfinite(out_off.float()).all().item())
        bit_equal = bool(torch.equal(out_off, out_packed))
        switch_equal = bool(torch.equal(out_switch_off, out_off) and
                            torch.equal(out_switch_packed, out_packed))
        tensor_max = torch.tensor([max_abs], device="cuda")
        tensor_rel = torch.tensor([rel_l2], device="cuda")
        tensor_bits = torch.tensor([1.0 if bit_equal else 0.0], device="cuda")
        tensor_switch = torch.tensor([1.0 if switch_equal else 0.0], device="cuda")
        tensor_finite = torch.tensor([1.0 if finite else 0.0], device="cuda")
        dist.all_reduce(tensor_max, op=dist.ReduceOp.MAX)
        dist.all_reduce(tensor_rel, op=dist.ReduceOp.MAX)
        dist.all_reduce(tensor_bits, op=dist.ReduceOp.MIN)
        dist.all_reduce(tensor_switch, op=dist.ReduceOp.MIN)
        dist.all_reduce(tensor_finite, op=dist.ReduceOp.MIN)
        if rank == 0:
            result = {
                "max_abs_diff": float(tensor_max.item()),
                "rel_l2": float(tensor_rel.item()),
                "bit_equal": bool(tensor_bits.item() > 0.5),
                "switch_equal": bool(tensor_switch.item() > 0.5),
                "finite": bool(tensor_finite.item() > 0.5),
                "shape": list(out_packed.shape),
                "world_size": world,
            }
            with open(out_path, "w") as f:
                json.dump(result, f, indent=2, sort_keys=True)
        dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--comm-worker":
        _comm_worker(sys.argv[2])
    else:
        unittest.main()
