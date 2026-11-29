"""Guard the EP8 dispatcher while exposing large-EP tiles as an explicit profile."""
import os
import sys
import types
import unittest
from contextlib import contextmanager
from unittest.mock import patch

from rtp_llm.models_py.kernels.ppu.attention.ppu_attention_gemm import decode_attention_gemm_config


@contextmanager
def _mock_num_sms(sms: int):
    fake_dg = types.ModuleType("deep_gemm")
    fake_dg.get_num_sms = lambda: sms
    with patch.dict(sys.modules, {"deep_gemm": fake_dg}):
        yield


class AttentionGemmConfigTest(unittest.TestCase):
    def test_d8_keeps_small_shapes_on_the_library_dispatcher(self):
        with _mock_num_sms(39):
            for ep in (1, 8):
                for m in (2, 4, 6, 12):
                    for n, k in ((32768, 1024), (4096, 8192)):
                        self.assertIsNone(
                            decode_attention_gemm_config(
                                m, n, k, ep_size=ep, tp_size=1,
                                profile="large_ep_full",
                            )
                        )
                self.assertIsNotNone(
                    decode_attention_gemm_config(24, 1024, 4096, groups=8, ep_size=ep)
                )

    def test_large_ep_tiles_need_no_opt_in(self):
        with _mock_num_sms(39):
            for ep in (16, 32):
                for m in (2, 4, 6, 12):
                    for n, k in ((32768, 1024), (4096, 8192)):
                        self.assertIsNotNone(
                            decode_attention_gemm_config(m, n, k, ep_size=ep, tp_size=1)
                        )
                self.assertIsNone(decode_attention_gemm_config(3, 4096, 8192, ep_size=ep))
                self.assertIsNone(decode_attention_gemm_config(4, 4096, 2048, ep_size=ep))
                self.assertIsNone(
                    decode_attention_gemm_config(4, 4096, 8192, groups=8, ep_size=ep)
                )

    def test_wo_a_small_tile_requires_profile_and_exact_topology(self):
        with _mock_num_sms(39):
            # m=4 is only qualified for EP16; m=2/6/12 for both large-EP sizes.
            for ep in (16, 32):
                for m in (2, 4, 6, 12):
                    got = decode_attention_gemm_config(
                        m, 1024, 4096, groups=8, ep_size=ep, tp_size=1,
                        profile="large_ep_full",
                    )
                    if m == 4 and ep == 32:
                        self.assertIsNone(got)
                    else:
                        self.assertEqual(got[1:7], (16, 64, 128, 16, 16, 4))
            # Any of: small EP, TP>1, missing profile, wrong shape or groups must
            # fall back instead of widening the qualified set.
            for kwargs in (
                {"ep_size": 8, "tp_size": 1, "profile": "large_ep_full"},
                {"ep_size": 16, "tp_size": 2, "profile": "large_ep_full"},
                {"ep_size": 16, "tp_size": 1, "profile": "auto"},
            ):
                self.assertIsNone(
                    decode_attention_gemm_config(2, 1024, 4096, groups=8, **kwargs)
                )
            self.assertIsNone(
                decode_attention_gemm_config(
                    2, 1024, 4096, groups=1, ep_size=16, tp_size=1,
                    profile="large_ep_full",
                )
            )
            self.assertIsNone(
                decode_attention_gemm_config(
                    2, 2048, 4096, groups=8, ep_size=16, tp_size=1,
                    profile="large_ep_full",
                )
            )

    def test_kernel_ignores_process_environment(self):
        # Topology and the profile are kernel arguments now; a stale shell
        # export must not widen the qualified set.
        with patch.dict(os.environ, {
            "EP_SIZE": "32", "TP_SIZE": "1", "DSV4_PPU_WOA_SMALL_TILE": "1",
        }):
            with _mock_num_sms(39):
                self.assertIsNone(
                    decode_attention_gemm_config(2, 1024, 4096, groups=8, ep_size=8)
                )
                self.assertIsNotNone(
                    decode_attention_gemm_config(
                        2, 1024, 4096, groups=8, ep_size=16, tp_size=1,
                        profile="large_ep_full",
                    )
                )

    def test_old_qualified_shapes_are_identical_for_all_ep_sizes(self):
        with _mock_num_sms(39):
            for m, n, k in ((8, 32768, 1024), (24, 32768, 1024), (8, 4096, 8192)):
                original = decode_attention_gemm_config(m, n, k, ep_size=8)
                self.assertIsNotNone(original)
                for ep in (16, 32):
                    self.assertEqual(
                        decode_attention_gemm_config(m, n, k, ep_size=ep), original
                    )

    def test_dspark_m36_m40_m48_m56_tiles(self):
        with _mock_num_sms(39):
            for m in (36, 40, 48, 56):
                wq_b = decode_attention_gemm_config(m, 32768, 1024, ep_size=8)
                self.assertIsNotNone(wq_b)
                self.assertEqual(wq_b[1:7], (64, 64, 128, 32, 32, 3))
                wo_b = decode_attention_gemm_config(m, 4096, 8192, ep_size=8)
                self.assertIsNotNone(wo_b)
                self.assertEqual(wo_b[1:7], (32, 128, 128, 32, 32, 6))
            for m in (36, 40, 48):
                wo_a = decode_attention_gemm_config(m, 1024, 4096, groups=8, ep_size=8)
                self.assertIsNotNone(wo_a)
                self.assertEqual(wo_a[1:7], (64, 256, 128, 32, 64, 4))
            self.assertIsNone(
                decode_attention_gemm_config(56, 1024, 4096, groups=8, ep_size=8)
            )

    def test_highbs_m320_m384_tiles_and_rollback(self):
        with _mock_num_sms(39):
            for m in (320, 384):
                wo_b = decode_attention_gemm_config(m, 4096, 8192, ep_size=8)
                self.assertIsNotNone(wo_b)
                self.assertEqual(wo_b[1:7], (192, 256, 128, 48, 64, 4))
                wq_b = decode_attention_gemm_config(m, 32768, 1024, ep_size=8)
                self.assertIsNotNone(wq_b)
                self.assertEqual(wq_b[1:7], (192, 256, 128, 48, 64, 3))
                wo_a = decode_attention_gemm_config(m, 1024, 4096, groups=8, ep_size=8)
                self.assertIsNotNone(wo_a)
                self.assertEqual(wo_a[1:7], (192, 256, 128, 48, 64, 4))
            with patch.dict(os.environ, {"DSV4_PPU_HIGHBS_ATTN_TILES": "0"}):
                self.assertIsNone(decode_attention_gemm_config(384, 4096, 8192, ep_size=8))
                self.assertIsNone(decode_attention_gemm_config(384, 32768, 1024, ep_size=8))
                self.assertIsNone(decode_attention_gemm_config(384, 1024, 4096, groups=8, ep_size=8))

    def test_different_sm_allocation_keeps_the_library_dispatcher(self):
        with _mock_num_sms(20):
            self.assertIsNone(decode_attention_gemm_config(4, 4096, 8192, ep_size=32))
            self.assertIsNone(decode_attention_gemm_config(48, 4096, 8192, ep_size=8))
            self.assertIsNone(decode_attention_gemm_config(48, 1024, 4096, groups=8, ep_size=8))


if __name__ == "__main__":
    unittest.main()
