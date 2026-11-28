"""Verification tests for M890P Decode lm_head route_a accelerator and exact4 guards."""

import os
import sys
import types
import unittest
from unittest.mock import patch

import torch

from rtp_llm.models_py.kernels.ppu import ppu_lm_head


class PpuLmHeadGuardTest(unittest.TestCase):
    def test_prefill_and_exact4_guards_fall_back_without_importing_route_a(self):
        hidden = torch.empty((8, 4096), dtype=torch.bfloat16)
        weight = torch.empty((128, 4096), dtype=torch.bfloat16)
        with patch.dict(os.environ, {"ROLE_TYPE": "PREFILL"}):
            self.assertIsNone(ppu_lm_head.bf16_lm_head_route_a(hidden, weight))
        with patch.dict(os.environ, {"DSV4_PPU_LM_HEAD_ROUTE_A": "0"}):
            self.assertIsNone(ppu_lm_head.bf16_lm_head_route_a(hidden, weight))
        with patch.dict(os.environ, {"DSV4_PPU_DEEPGEMM_PACKAGE": "deep_gemm_exact4"}):
            self.assertTrue(ppu_lm_head._is_exact4_active())
            self.assertIsNone(ppu_lm_head.bf16_lm_head_route_a(hidden, weight))
        fake_exact4 = types.ModuleType("deep_gemm_exact4")
        with patch.dict(sys.modules, {"deep_gemm": fake_exact4}):
            self.assertTrue(ppu_lm_head._is_exact4_active())
            self.assertIsNone(ppu_lm_head.bf16_lm_head_route_a(hidden, weight))


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_name() == "ZW-M890P",
    "requires a PPU M890P",
)
class PpuLmHeadM890PTest(unittest.TestCase):
    @torch.inference_mode()
    def test_route_a_lm_head_parity(self):
        if ppu_lm_head._is_exact4_active():
            self.skipTest("exact4 active in this process")
        device = torch.device("cuda")
        torch.manual_seed(20261128)
        weight = torch.randn((129280, 4096), device=device, dtype=torch.bfloat16) * 0.02
        for m in (1, 8, 40, 48, 64):
            hidden = torch.randn((m, 4096), device=device, dtype=torch.bfloat16)
            ref = torch.mm(hidden, weight.t(), out_dtype=torch.float32)
            got = ppu_lm_head.bf16_lm_head_route_a(hidden, weight)
            torch.cuda.synchronize()
            self.assertIsNotNone(got)
            self.assertEqual(got.dtype, torch.float32)
            self.assertEqual(tuple(got.shape), (m, 129280))
            if m >= 8:
                self.assertTrue(
                    torch.equal(got.view(torch.uint8), ref.view(torch.uint8)),
                    f"lm_head route_a not bit-exact at M={m}",
                )
            else:
                self.assertLessEqual(float((got - ref).abs().max()), 1e-4)


if __name__ == "__main__":
    unittest.main()
