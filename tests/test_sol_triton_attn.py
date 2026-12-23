"""Tests for the pure Triton sol_triton self-attention integration."""

import json
import os
import subprocess
import sys
import tempfile
import unittest

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from flash_head.src.modules.sol_triton_attn import (
    MIN_SOL_TOKENS,
    can_use_sol_triton,
    is_dense_self_attn,
    read_self_attn_config,
    sol_triton_attn,
)


def _rel_l2(a, b):
    af = a.float()
    bf = b.float()
    return float((torch.linalg.vector_norm(af - bf) /
                  torch.linalg.vector_norm(bf).clamp_min(1e-12)).item())


def _max_abs(a, b):
    return float((a.float() - b.float()).abs().max().item())


class SolTritonPolicyTests(unittest.TestCase):
    def test_policy_call_distribution(self):
        cases = [
            ("sage", "step0only", (1080, 0), [[270, 0]] * 4),
            ("sage", "guard", (1080, 0), [[270, 0]] * 4),
            ("sage", "all", (1080, 0), [[270, 0]] * 4),
            ("sol_triton", "step0only", (270, 810),
             [[270, 0], [0, 270], [0, 270], [0, 270]]),
            ("sol_triton", "guard", (351, 729),
             [[270, 0], [27, 243], [27, 243], [27, 243]]),
            ("sol_triton", "all", (0, 1080), [[0, 270]] * 4),
        ]
        for mode, guard, expected, expected_steps in cases:
            dense = sparse = 0
            per_step = [[0, 0] for _ in range(4)]
            for block in range(9):
                for step in range(4):
                    for layer in range(30):
                        if is_dense_self_attn(step, layer, 30, mode, guard):
                            dense += 1
                            per_step[step][0] += 1
                        else:
                            sparse += 1
                            per_step[step][1] += 1
            self.assertEqual((dense, sparse), expected, (mode, guard))
            self.assertEqual(per_step, expected_steps, (mode, guard))
            print("SOL_POLICY_COUNTS mode=%s guard=%s dense=%d sparse=%d steps=%s" %
                  (mode, guard, dense, sparse, per_step), flush=True)

    def test_missing_step_idx_falls_back_dense(self):
        for guard in ("step0only", "guard"):
            dense = sparse = 0
            for block in range(9):
                for layer in range(30):
                    if is_dense_self_attn(None, layer, 30, "sol_triton", guard):
                        dense += 1
                    else:
                        sparse += 1
            self.assertEqual((dense, sparse), (270, 0), guard)
        dense = sparse = 0
        for block in range(9):
            for layer in range(30):
                if is_dense_self_attn(None, layer, 30, "sol_triton", "all"):
                    dense += 1
                else:
                    sparse += 1
        self.assertEqual((dense, sparse), (0, 270))

    def test_invalid_env_and_args_raise_runtime_error(self):
        keys = ["FLASHHEAD_SELF_ATTN_MODE", "FLASHHEAD_SOL_TAU",
                "FLASHHEAD_SOL_GUARD"]
        saved = {k: os.environ.get(k) for k in keys}
        try:
            for k in keys:
                os.environ.pop(k, None)
            cfg = read_self_attn_config()
            self.assertEqual((cfg.mode, cfg.tau, cfg.guard),
                             ("sage", 1.0, "guard"))
            invalid = [
                {"FLASHHEAD_SELF_ATTN_MODE": "invalid"},
                {"FLASHHEAD_SELF_ATTN_MODE": "sol_triton",
                 "FLASHHEAD_SOL_GUARD": "invalid"},
                {"FLASHHEAD_SELF_ATTN_MODE": "sol_triton",
                 "FLASHHEAD_SOL_TAU": "0"},
                {"FLASHHEAD_SELF_ATTN_MODE": "sol_triton",
                 "FLASHHEAD_SOL_TAU": "-1.0"},
                {"FLASHHEAD_SELF_ATTN_MODE": "sol_triton",
                 "FLASHHEAD_SOL_TAU": "abc"},
                {"FLASHHEAD_SELF_ATTN_MODE": "sol_triton",
                 "FLASHHEAD_SOL_TAU": "nan"},
                {"FLASHHEAD_SELF_ATTN_MODE": "sol_triton",
                 "FLASHHEAD_SOL_TAU": "inf"},
            ]
            for override in invalid:
                for k in keys:
                    os.environ.pop(k, None)
                os.environ.update(override)
                with self.assertRaises(RuntimeError):
                    read_self_attn_config()
            with self.assertRaises(RuntimeError):
                is_dense_self_attn(0, 0, 30, "bogus", "guard")
            with self.assertRaises(RuntimeError):
                is_dense_self_attn(0, 0, 30, "sol_triton", "bogus")
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


class SolTritonMathTests(unittest.TestCase):
    def test_input_eligibility_fallback_conditions(self):
        cpu = torch.randn(1, 256, 2, 128, dtype=torch.bfloat16)
        self.assertFalse(can_use_sol_triton(cpu, cpu, cpu))
        with self.assertRaises(ValueError):
            sol_triton_attn(cpu, cpu, cpu, tau=1.0)
        if not torch.cuda.is_available():
            return
        cuda = torch.randn(1, 256, 2, 128, device="cuda",
                           dtype=torch.bfloat16)
        self.assertTrue(can_use_sol_triton(cuda, cuda, cuda))
        self.assertFalse(can_use_sol_triton(
            cuda, cuda, cuda.half()))
        self.assertFalse(can_use_sol_triton(
            cuda[:, :, :, :64].contiguous(),
            cuda[:, :, :, :64].contiguous(),
            cuda[:, :, :, :64].contiguous()))
        small = torch.randn(1, MIN_SOL_TOKENS - 64, 2, 128, device="cuda",
                            dtype=torch.bfloat16)
        self.assertFalse(can_use_sol_triton(small, small, small))
        base = torch.randn(1, 2, 256, 128, device="cuda",
                           dtype=torch.bfloat16)
        non_contig = base.transpose(1, 2)
        self.assertEqual(tuple(non_contig.shape), (1, 256, 2, 128))
        self.assertFalse(non_contig.is_contiguous())
        self.assertFalse(can_use_sol_triton(
            non_contig, non_contig.contiguous(), non_contig.contiguous()))

    def test_exact_and_sparse_outputs(self):
        if not torch.cuda.is_available():
            self.skipTest("needs CUDA GPU")
        for shape in ((1, 512, 6, 128), (1, 2048, 12, 128)):
            torch.manual_seed(shape[1])
            q = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
            k = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
            v = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
            with torch.no_grad():
                ref = F.scaled_dot_product_attention(
                    q.transpose(1, 2), k.transpose(1, 2),
                    v.transpose(1, 2)).transpose(1, 2)
                out_exact = sol_triton_attn(
                    q, k, v, tau=-100.0, force_local_blocks=True)
                out_tau1 = sol_triton_attn(
                    q, k, v, tau=1.0, force_local_blocks=True)
            rel = _rel_l2(out_exact, ref)
            max_abs = _max_abs(out_exact, ref)
            rel_sparse = _rel_l2(out_tau1, ref)
            finite = bool(torch.isfinite(out_exact.float()).all().item() and
                          torch.isfinite(out_tau1.float()).all().item())
            print("SOL_MATH shape=%s rel_l2_exact=%.6e max_abs_exact=%.6f "
                  "rel_l2_tau1=%.6e finite=%s" % (
                      list(shape), rel, max_abs, rel_sparse, finite),
                  flush=True)
            self.assertEqual(tuple(out_exact.shape), tuple(shape))
            self.assertEqual(out_exact.dtype, torch.bfloat16)
            self.assertEqual(tuple(out_tau1.shape), tuple(shape))
            self.assertEqual(out_tau1.dtype, torch.bfloat16)
            self.assertTrue(finite)
            self.assertLess(rel, 3e-3, shape)
            del q, k, v, ref, out_exact, out_tau1
            torch.cuda.empty_cache()

    def test_usp_sparse_2rank_equivalence(self):
        if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
            self.skipTest("needs 2 CUDA GPUs")
        with tempfile.TemporaryDirectory() as folder:
            out_path = os.path.join(folder, "usp_sol_equiv.json")
            env = os.environ.copy()
            env.pop("WORLD_SIZE", None)
            env.pop("RANK", None)
            env.pop("LOCAL_RANK", None)
            cmd = [
                sys.executable, "-m", "torch.distributed.run", "--standalone",
                "--nproc_per_node=2", "--max_restarts=0",
                os.path.abspath(__file__), "--usp-worker", out_path,
            ]
            proc = subprocess.run(cmd, env=env, capture_output=True,
                                  text=True, timeout=600)
            self.assertEqual(proc.returncode, 0,
                             proc.stdout + "\n" + proc.stderr)
            with open(out_path) as f:
                result = json.load(f)
            print("USP_SOL_EQUIV " + json.dumps(result, sort_keys=True),
                  flush=True)
            self.assertTrue(result["finite"])
            self.assertEqual(result["shape"], [1, 2048, 12, 128])
            for mode in ("off", "packed"):
                rec = result["modes"][mode]
                self.assertTrue(rec["finite"], mode)
                self.assertEqual(rec["shape"], [1, 2048, 12, 128], mode)
                self.assertLess(rec["max_abs_diff"], 1e-3, mode)
                self.assertTrue(rec["bit_equal"], mode)
                self.assertEqual(rec["max_abs_diff"], 0.0, mode)
                self.assertEqual(rec["rel_l2"], 0.0, mode)


def _usp_worker(out_path):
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
        from flash_head.src.modules.flash_head_model import usp_attention_forward

        class _DenseShouldNotBeCalled:
            def __call__(self, attn, query, key, value, **kwargs):
                raise RuntimeError("dense attention fallback called in sparse test")

        torch.manual_seed(20261224)
        full_q = torch.randn(1, 2048, 12, 128,
                             dtype=torch.float32).to(torch.bfloat16).cuda()
        full_k = torch.randn(1, 2048, 12, 128,
                             dtype=torch.float32).to(torch.bfloat16).cuda()
        full_v = torch.randn(1, 2048, 12, 128,
                             dtype=torch.float32).to(torch.bfloat16).cuda()
        with torch.no_grad():
            if rank == 0:
                ref = sol_triton_attn(full_q, full_k, full_v, tau=1.0,
                                      force_local_blocks=True)
            else:
                ref = torch.empty_like(full_q)
            dist.broadcast(ref, src=0)
            local_q = full_q[:, rank * 1024:(rank + 1) * 1024].contiguous()
            local_k = full_k[:, rank * 1024:(rank + 1) * 1024].contiguous()
            local_v = full_v[:, rank * 1024:(rank + 1) * 1024].contiguous()
            dense_stub = _DenseShouldNotBeCalled()
            modes = {}
            for mode in ("off", "packed"):
                os.environ["FLASHHEAD_USP_COMM_OPT"] = mode
                out_local = usp_attention_forward(
                    local_q, local_k, local_v, dense_stub, world,
                    use_sparse=True, sol_tau=1.0)
                gathered = [torch.empty_like(out_local) for _ in range(world)]
                dist.all_gather(gathered, out_local.contiguous())
                if rank == 0:
                    full_out = torch.cat(gathered, dim=1)
                    rec = {
                        "max_abs_diff": _max_abs(full_out, ref),
                        "rel_l2": _rel_l2(full_out, ref),
                        "bit_equal": bool(torch.equal(full_out, ref)),
                        "finite": bool(torch.isfinite(full_out.float()).all().item()),
                        "shape": list(full_out.shape),
                    }
                    modes[mode] = rec
                    print("USP_SOL_MODE mode=%s %s" %
                          (mode, json.dumps(rec, sort_keys=True)), flush=True)
                dist.barrier()
        if rank == 0:
            result = {
                "finite": all(r["finite"] for r in modes.values()),
                "shape": [1, 2048, 12, 128],
                "modes": modes,
                "world_size": world,
            }
            with open(out_path, "w") as f:
                json.dump(result, f, indent=2, sort_keys=True)
        dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--usp-worker":
        _usp_worker(sys.argv[2])
    else:
        unittest.main()
