"""Tests for fused WanVAE RMSNorm+SiLU and static conv config tables."""

import copy
import os
import sys
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from flash_head.wan.modules import conv_fp16
from flash_head.wan.modules.vae import Decoder3d, RMS_norm, ResidualBlock
from flash_head.wan.modules.vae_triton_ops import fused_rmsnorm_silu


def _rel_l2(a, b):
    af = a.float()
    bf = b.float()
    return float((torch.linalg.vector_norm(af - bf) /
                  torch.linalg.vector_norm(bf).clamp_min(1e-12)).item())


def _max_abs(a, b):
    return float((a.float() - b.float()).abs().max().item())


class VaeTritonOpsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("needs CUDA GPU 0")
        cls._orig_grad = torch.is_grad_enabled()
        torch.set_grad_enabled(False)

    @classmethod
    def tearDownClass(cls):
        torch.set_grad_enabled(cls._orig_grad)

    def test_fused_real_shapes_match_eager(self):
        torch.manual_seed(20261223)
        shapes = [
            (1, 96, 4, 1024, 768),
            (1, 192, 4, 512, 384),
            (1, 384, 2, 256, 192),
        ]
        for shape in shapes:
            channels = shape[1]
            x = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
            x = x.contiguous(memory_format=torch.channels_last_3d)
            norm = RMS_norm(channels, images=False).cuda().to(torch.bfloat16)
            with torch.no_grad():
                norm.gamma.copy_(
                    (1.0 + 0.1 * torch.randn(norm.gamma.shape, device="cuda")).to(
                        torch.bfloat16))
            with torch.no_grad():
                ref = nn.SiLU()(norm(x))
            out = fused_rmsnorm_silu(x, norm.gamma, None)
            self.assertEqual(out.shape, x.shape)
            self.assertEqual(out.dtype, torch.bfloat16)
            self.assertTrue(out.is_contiguous(memory_format=torch.channels_last_3d))
            self.assertTrue(bool(torch.isfinite(out.float()).all().item()))
            self.assertLess(_rel_l2(out, ref), 1e-3, shape)
            self.assertLess(_max_abs(out, ref), 0.125, shape)
            del x, ref, out, norm
            torch.cuda.empty_cache()

    def test_fused_bias_noncontiguous_zero_fp16(self):
        torch.manual_seed(7)
        channels = 192
        base = torch.randn((1, channels, 2, 32, 24), device="cuda",
                           dtype=torch.bfloat16)
        base = base.contiguous(memory_format=torch.channels_last_3d)
        # Strided channels-last slice: channel stride is still 1, but not contiguous.
        x_nc = base[:, :, :, ::2, :]
        self.assertFalse(x_nc.is_contiguous(memory_format=torch.channels_last_3d))
        # Also test standard NCDHW contiguous input.
        x_std = base[:, :, :, :16, :].contiguous()
        self.assertFalse(x_std.is_contiguous(memory_format=torch.channels_last_3d))
        norm = RMS_norm(channels, images=False, bias=True).cuda().to(torch.bfloat16)
        with torch.no_grad():
            norm.gamma.copy_((1.0 + 0.1 * torch.randn(
                norm.gamma.shape, device="cuda")).to(torch.bfloat16))
            norm.bias.copy_((0.05 * torch.randn(
                norm.bias.shape, device="cuda")).to(torch.bfloat16))
        for x in (x_nc, x_std):
            with torch.no_grad():
                ref = nn.SiLU()(norm(x))
            out = fused_rmsnorm_silu(x, norm.gamma, norm.bias)
            self.assertEqual(out.shape, x.shape)
            self.assertTrue(out.is_contiguous(memory_format=torch.channels_last_3d))
            self.assertLess(_rel_l2(out, ref), 1e-3)
            self.assertLess(_max_abs(out, ref), 0.125)
        # Zero input must stay finite with and without bias.
        zero = torch.zeros((1, channels, 1, 16, 16), device="cuda",
                           dtype=torch.bfloat16)
        zero = zero.contiguous(memory_format=torch.channels_last_3d)
        out_zero = fused_rmsnorm_silu(zero, norm.gamma, None)
        self.assertTrue(bool(torch.isfinite(out_zero.float()).all().item()))
        self.assertEqual(float(out_zero.abs().max().item()), 0.0)
        out_zero_b = fused_rmsnorm_silu(zero, norm.gamma, norm.bias)
        with torch.no_grad():
            ref_zero_b = nn.SiLU()(norm(zero))
        self.assertTrue(bool(torch.isfinite(out_zero_b.float()).all().item()))
        self.assertLess(_rel_l2(out_zero_b, ref_zero_b), 1e-3)
        # fp16 quick check.
        x16 = base[:, :, :1, :16, :32].to(torch.float16).contiguous(
            memory_format=torch.channels_last_3d)
        norm16 = RMS_norm(channels, images=False).cuda().to(torch.float16)
        with torch.no_grad():
            ref16 = nn.SiLU()(norm16(x16))
        out16 = fused_rmsnorm_silu(x16, norm16.gamma, None)
        self.assertEqual(out16.dtype, torch.float16)
        self.assertLess(_rel_l2(out16, ref16), 1e-3)

    def test_residual_block_state_dict_and_equivalence(self):
        torch.manual_seed(11)
        block = ResidualBlock(96, 96).cuda().to(torch.bfloat16).eval()
        keys_ref = list(block.state_dict().keys())
        x = torch.randn((1, 96, 2, 16, 16), device="cuda", dtype=torch.bfloat16)
        x = x.contiguous(memory_format=torch.channels_last_3d)
        old = os.environ.get("FLASHHEAD_VAE_FUSED_NORM_SILU")
        try:
            os.environ["FLASHHEAD_VAE_FUSED_NORM_SILU"] = "0"
            out_ref = block(x)
            os.environ["FLASHHEAD_VAE_FUSED_NORM_SILU"] = "1"
            out_fused = block(x)
            self.assertEqual(keys_ref, list(block.state_dict().keys()))
        finally:
            if old is None:
                os.environ.pop("FLASHHEAD_VAE_FUSED_NORM_SILU", None)
            else:
                os.environ["FLASHHEAD_VAE_FUSED_NORM_SILU"] = old
        self.assertTrue(bool(torch.isfinite(out_fused.float()).all().item()))
        self.assertLess(_rel_l2(out_fused, out_ref), 1e-3)
        self.assertLess(_max_abs(out_fused, out_ref), 0.05)

    def test_residual_inplace_add_equivalence(self):
        torch.manual_seed(19)
        block = ResidualBlock(96, 96).cuda().to(torch.bfloat16).eval()
        x = torch.randn((1, 96, 2, 16, 16), device="cuda", dtype=torch.bfloat16)
        x = x.contiguous(memory_format=torch.channels_last_3d)
        x_orig = x.clone()
        old = os.environ.get("FLASHHEAD_VAE_FUSED_NORM_SILU")
        try:
            os.environ["FLASHHEAD_VAE_FUSED_NORM_SILU"] = "0"
            out_inplace = block(x)
            # Explicit out-of-place reference of the original forward.
            h = block.shortcut(x_orig)
            ref = x_orig
            for layer in block.residual:
                ref = layer(ref)
            ref = ref + h
        finally:
            if old is None:
                os.environ.pop("FLASHHEAD_VAE_FUSED_NORM_SILU", None)
            else:
                os.environ["FLASHHEAD_VAE_FUSED_NORM_SILU"] = old
        self.assertTrue(torch.equal(x, x_orig))
        self.assertTrue(torch.equal(out_inplace, ref))
        self.assertTrue(out_inplace.is_contiguous(memory_format=torch.channels_last_3d))

    def test_decoder_state_dict_and_equivalence(self):
        torch.manual_seed(13)
        decoder = Decoder3d(
            dim=16, z_dim=4, dim_mult=[1, 2], num_res_blocks=1,
            attn_scales=[], temperal_upsample=[True, False], dropout=0.0,
        ).cuda().to(torch.bfloat16).eval()
        keys_ref = list(decoder.state_dict().keys())
        z = torch.randn((1, 4, 1, 4, 4), device="cuda", dtype=torch.bfloat16)
        old = os.environ.get("FLASHHEAD_VAE_FUSED_NORM_SILU")
        try:
            os.environ["FLASHHEAD_VAE_FUSED_NORM_SILU"] = "0"
            out_ref = decoder(z)
            os.environ["FLASHHEAD_VAE_FUSED_NORM_SILU"] = "1"
            out_fused = decoder(z)
            self.assertEqual(keys_ref, list(decoder.state_dict().keys()))
        finally:
            if old is None:
                os.environ.pop("FLASHHEAD_VAE_FUSED_NORM_SILU", None)
            else:
                os.environ["FLASHHEAD_VAE_FUSED_NORM_SILU"] = old
        self.assertEqual(out_fused.shape, out_ref.shape)
        self.assertTrue(bool(torch.isfinite(out_fused.float()).all().item()))
        self.assertLess(_rel_l2(out_fused, out_ref), 2e-3)
        self.assertLess(_max_abs(out_fused, out_ref), 0.1)

    def test_conv_table_lookup_and_stats(self):
        old_table = os.environ.get("FLASHHEAD_VAE_STATIC_TABLE")
        old_conv_table = copy.deepcopy(conv_fp16.CONV_CFG_TABLE)
        old_up_table = copy.deepcopy(conv_fp16.UPSAMPLE_CFG_TABLE)
        try:
            os.environ["FLASHHEAD_VAE_STATIC_TABLE"] = "1"
            cfg, src = conv_fp16.select_conv_cfg(192, 192, 4, 512, 384)
            self.assertEqual(src, "exact")
            self.assertEqual(cfg, (128, 64, 32, 0, 4, 3))
            cfg, src = conv_fp16.select_conv_cfg(192, 192, 4, 300, 256)
            self.assertEqual(src, "coarse")
            self.assertEqual(cfg, (128, 64, 32, 0, 4, 3))
            cfg, src = conv_fp16.select_conv_cfg(96, 96, 4, 1024, 768)
            self.assertEqual(src, "miss")
            self.assertEqual(cfg, conv_fp16.CONV_CFG)
            cfg, src = conv_fp16.select_upsample_cfg(4, 384, 192, 256, 192)
            self.assertEqual(src, "exact")
            self.assertEqual(cfg, (256, 64, 32, 0, 8, 3))
            cfg, src = conv_fp16.select_upsample_cfg(4, 384, 192, 40, 40)
            self.assertEqual(src, "coarse")
            self.assertEqual(cfg, (256, 64, 32, 0, 8, 3))
            cfg, src = conv_fp16.select_upsample_cfg(4, 10, 10, 40, 40)
            self.assertEqual(src, "miss")
            self.assertEqual(cfg, conv_fp16.UPSAMPLE_CFG)

            os.environ["FLASHHEAD_VAE_STATIC_TABLE"] = "0"
            cfg, src = conv_fp16.select_conv_cfg(192, 192, 4, 512, 384)
            self.assertEqual(src, "disabled")
            self.assertEqual(cfg, conv_fp16.CONV_CFG)
            cfg, src = conv_fp16.select_upsample_cfg(4, 384, 192, 256, 192)
            self.assertEqual(src, "disabled")

            # Actual wrapper hit (small synthetic key) with exact/coarse stats
            # and numerical equivalence against the default config.
            os.environ["FLASHHEAD_VAE_STATIC_TABLE"] = "0"
            torch.manual_seed(17)
            x = torch.randn((1, 96, 1, 16, 16), device="cuda", dtype=torch.bfloat16)
            x = x.contiguous(memory_format=torch.channels_last_3d)
            cache = torch.randn((1, 96, 2, 16, 16), device="cuda",
                                dtype=torch.bfloat16)
            cache = cache.contiguous(memory_format=torch.channels_last_3d)
            weight = torch.randn((96, 96, 3, 3, 3), device="cuda",
                                 dtype=torch.bfloat16)
            weight = weight.contiguous(memory_format=torch.channels_last_3d)
            bias = torch.randn((96,), device="cuda", dtype=torch.bfloat16)
            ref = conv_fp16.conv3d_fp16_accum_cached(x, cache, weight, bias, 0)

            os.environ["FLASHHEAD_VAE_STATIC_TABLE"] = "1"
            conv_fp16.reset_stats()
            conv_fp16.CONV_CFG_TABLE = {(96, 96, 1, 16, 16): (64, 64, 32, 0, 4, 3)}
            out = conv_fp16.conv3d_fp16_accum_cached(x, cache, weight, bias, 0)
            st = conv_fp16.get_stats()
            self.assertEqual(st["conv_table_exact_hits"], 1)
            self.assertEqual(st["conv_table_hits"], 1)
            self.assertLess(_rel_l2(out, ref), 1e-6)
            self.assertLessEqual(_max_abs(out, ref), 1e-4)

            # Upsample wrapper hit with a coarse key.
            up_x = torch.randn((2, 32, 8, 8), device="cuda", dtype=torch.bfloat16)
            up_w = torch.randn((16, 32, 3, 3), device="cuda",
                               dtype=torch.bfloat16)
            up_b = torch.randn((16,), device="cuda", dtype=torch.bfloat16)
            os.environ["FLASHHEAD_VAE_STATIC_TABLE"] = "0"
            up_ref = conv_fp16.upsample_conv2d_fp16_accum(up_x, up_w, up_b)
            os.environ["FLASHHEAD_VAE_STATIC_TABLE"] = "1"
            conv_fp16.reset_stats()
            conv_fp16.UPSAMPLE_CFG_TABLE = {(32, 16): (128, 64, 32, 0, 4, 3)}
            up_out = conv_fp16.upsample_conv2d_fp16_accum(up_x, up_w, up_b)
            st = conv_fp16.get_stats()
            self.assertEqual(st["upsample_table_coarse_hits"], 1)
            self.assertEqual(st["upsample_table_hits"], 1)
            self.assertLess(_rel_l2(up_out, up_ref), 1e-4)
            self.assertLessEqual(_max_abs(up_out, up_ref), 0.02)
        finally:
            if old_table is None:
                os.environ.pop("FLASHHEAD_VAE_STATIC_TABLE", None)
            else:
                os.environ["FLASHHEAD_VAE_STATIC_TABLE"] = old_table
            conv_fp16.CONV_CFG_TABLE = old_conv_table
            conv_fp16.UPSAMPLE_CFG_TABLE = old_up_table
            conv_fp16.reset_stats()


if __name__ == "__main__":
    unittest.main(verbosity=2)
