"""Verification tests for M890P Split-CTA IEEE mHC pre-norm-quant & uint4 post-sum."""

import os
import unittest
from unittest.mock import patch

import torch


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_name() == "ZW-M890P",
    "requires a PPU M890P",
)
class PpuMhcCudaTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(20261128)

    @torch.inference_mode()
    def test_post_sum_uint4_bit_exact_and_graph_replay(self):
        from rtp_llm.models_py.kernels.ppu.hc.post_kernel import mhc_post_fwd
        from rtp_llm.models_py.kernels.ppu.hc.ppu_hc_sum import hc_post_sum

        device = torch.device("cuda")
        for m in (1, 8, 40, 48, 128):
            routed = torch.randn((1, m, 4096), device=device, dtype=torch.bfloat16)
            shared = torch.randn_like(routed)
            res = torch.randn((1, m, 4, 4096), device=device, dtype=torch.bfloat16)
            post = torch.rand((1, m, 4, 1), device=device, dtype=torch.float32)
            comb = torch.rand((1, m, 4, 4), device=device, dtype=torch.float32)

            # FUSE_SUM=True (MoE)
            res_ref = res.clone()
            res_opt = res.clone()
            with patch.dict(os.environ, {"DSV4_PPU_DECODE_MHC_CUDA_POST_SUM": "0"}):
                hc_post_sum(routed, shared, res_ref, post, comb)
            with patch.dict(os.environ, {"DSV4_PPU_DECODE_MHC_CUDA_POST_SUM": "1"}):
                out = hc_post_sum(routed, shared, res_opt, post, comb)
            torch.cuda.synchronize()
            self.assertEqual(out.data_ptr(), res_opt.data_ptr())
            self.assertTrue(
                torch.equal(res_ref.view(torch.uint8), res_opt.view(torch.uint8)),
                f"FUSE_SUM=True mismatch at M={m}",
            )

            # FUSE_SUM=False (Attention)
            res_ref = res.clone()
            res_opt = res.clone()
            with patch.dict(os.environ, {"DSV4_PPU_DECODE_MHC_CUDA_POST_SUM": "0"}):
                mhc_post_fwd(routed, res_ref, post, comb, out=res_ref)
            with patch.dict(os.environ, {"DSV4_PPU_DECODE_MHC_CUDA_POST_SUM": "1"}):
                mhc_post_fwd(routed, res_opt, post, comb, out=res_opt)
            torch.cuda.synchronize()
            self.assertTrue(
                torch.equal(res_ref.view(torch.uint8), res_opt.view(torch.uint8)),
                f"FUSE_SUM=False mismatch at M={m}",
            )

        # CUDA Graph capture & replay on FUSE_SUM=True and False
        routed = torch.randn((1, 48, 4096), device=device, dtype=torch.bfloat16)
        shared = torch.randn_like(routed)
        res_opt = torch.randn((1, 48, 4, 4096), device=device, dtype=torch.bfloat16)
        post = torch.rand((1, 48, 4, 1), device=device, dtype=torch.float32)
        comb = torch.rand((1, 48, 4, 4), device=device, dtype=torch.float32)
        cap_stream = torch.cuda.Stream(device=device)
        cap_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(cap_stream):
            hc_post_sum(routed, shared, res_opt, post, comb)
            mhc_post_fwd(routed, res_opt, post, comb, out=res_opt)
        torch.cuda.current_stream().wait_stream(cap_stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=cap_stream):
            hc_post_sum(routed, shared, res_opt, post, comb)
            mhc_post_fwd(routed, res_opt, post, comb, out=res_opt)
        routed.normal_()
        shared.normal_()
        res_opt.normal_()
        res_ref = res_opt.clone()
        with patch.dict(os.environ, {"DSV4_PPU_DECODE_MHC_CUDA_POST_SUM": "0"}):
            hc_post_sum(routed, shared, res_ref, post, comb)
            mhc_post_fwd(routed, res_ref, post, comb, out=res_ref)
        graph.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(res_ref.view(torch.uint8), res_opt.view(torch.uint8)))

    @torch.inference_mode()
    def test_splitcta_ieee_pre_norm_quant_accuracy_and_graph(self):
        from rtp_llm.models_py.kernels.ppu.hc.ppu_hc_pre_quant import (
            hc_pre_norm_quantized,
        )
        from rtp_llm.models_py.modules.dsv4.ppu.hc.ppu_hc_prenorm import (
            tf32_hc_prenorm_partials,
        )

        device = torch.device("cuda")
        fn = torch.randn((24, 16384), device=device, dtype=torch.float32) * 0.01
        scale = torch.randn((3,), device=device, dtype=torch.float32) * 0.1
        base = torch.randn((24,), device=device, dtype=torch.float32) * 0.1
        nw = torch.randn((4096,), device=device, dtype=torch.bfloat16)

        for col_scales, ue8m0 in ((True, False), (True, True), (False, False)):
            for m in (1, 8, 40, 48, 128):
                for std in (0.0, 1e-30, 1.0, 1e4):
                    res = torch.randn((1, m, 4, 4096), device=device, dtype=torch.bfloat16) * std
                    partials, squares = tf32_hc_prenorm_partials(res.view(m, 16384), fn)
                    ry, rp, rc, (rq, rqs) = hc_pre_norm_quantized(
                        partials, squares, scale, base, res, nw,
                        1e-6, 1e-6, 20, 1e-6,
                        column_scales=col_scales, scale_ue8m0=ue8m0, use_splitcta=False,
                    )
                    oy, op, oc, (oq, oqs) = hc_pre_norm_quantized(
                        partials, squares, scale, base, res, nw,
                        1e-6, 1e-6, 20, 1e-6,
                        column_scales=col_scales, scale_ue8m0=ue8m0, use_splitcta=True,
                    )
                    torch.cuda.synchronize()
                    self.assertLessEqual(float((op - rp).abs().max()), 1e-6)
                    self.assertLessEqual(float((oc - rc).abs().max()), 1e-6)
                    torch.testing.assert_close(oy.float(), ry.float(), rtol=1e-2, atol=1e-2)
                    # Scale derives from BF16-rounded group amax / 448: a 1-BF16-ULP
                    # rounding tie on the max element shifts gscale by <= 1 BF16 ULP / 448
                    # (or 2x on a UE8M0 power-of-2 boundary while halving qout), which can
                    # shift at most a tiny fraction of elements by 1 FP8 E4M3 ULP (12.5%).
                    deq_o = oq.float().view(m, 32, 128) * oqs.unsqueeze(-1)
                    deq_r = rq.float().view(m, 32, 128) * rqs.unsqueeze(-1)
                    torch.testing.assert_close(deq_o, deq_r, rtol=0.13, atol=0.1)
                    exact_frac = float((oq.view(torch.uint8) == rq.view(torch.uint8)).float().mean())
                    if not ue8m0:
                        torch.testing.assert_close(oqs, rqs, rtol=1e-2, atol=1e-4)
                        self.assertGreaterEqual(exact_frac, 0.999)
                    if std == 0.0:
                        self.assertTrue(
                            torch.equal(oq.view(torch.uint8), rq.view(torch.uint8)),
                            f"Signed-zero FP8 mismatch for col={col_scales}, ue8m0={ue8m0}, M={m}",
                        )

        # CUDA Graph capture & replay
        res = torch.randn((1, 48, 4, 4096), device=device, dtype=torch.bfloat16)
        partials, squares = tf32_hc_prenorm_partials(res.view(48, 16384), fn)
        cap_stream = torch.cuda.Stream(device=device)
        cap_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(cap_stream):
            hc_pre_norm_quantized(
                partials, squares, scale, base, res, nw, 1e-6, 1e-6, 20, 1e-6, use_splitcta=True
            )
        torch.cuda.current_stream().wait_stream(cap_stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=cap_stream):
            oy, op, oc, (oq, oqs) = hc_pre_norm_quantized(
                partials, squares, scale, base, res, nw, 1e-6, 1e-6, 20, 1e-6, use_splitcta=True
            )
        res.normal_()
        p2, s2 = tf32_hc_prenorm_partials(res.view(48, 16384), fn)
        partials.copy_(p2)
        squares.copy_(s2)
        ry, rp, rc, (rq, rqs) = hc_pre_norm_quantized(
            partials, squares, scale, base, res, nw, 1e-6, 1e-6, 20, 1e-6, use_splitcta=False
        )
        graph.replay()
        torch.cuda.synchronize()
        self.assertLessEqual(float((op - rp).abs().max()), 1e-6)
        self.assertLessEqual(float((oc - rc).abs().max()), 1e-6)
        self.assertEqual(float((oq.float() - rq.float()).abs().max()), 0.0)


if __name__ == "__main__":
    unittest.main()
