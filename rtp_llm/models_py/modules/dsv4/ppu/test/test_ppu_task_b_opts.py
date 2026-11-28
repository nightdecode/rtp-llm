"""Verification tests for Task B PPU decode kernel optimizations.

Covers:
1. HCA C128 16-way column split bitwise parity + CUDA Graph replay (N=48, hits 0..8)
2. PPUPagedMqaLogitsFP4 native next_n=width (2..6) bitwise parity + TopK exact match
3. Fused DSpARK Markov Tensor-Cell greedy step exact argmax parity + CUDA Graph replay
"""

import unittest

import torch


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_name() == "ZW-M890P",
    "requires a PPU M890P",
)
class PpuTaskBOptimizationsTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(20261127)

    @torch.inference_mode()
    def test_hca_split16_bitwise_parity_and_graph_replay(self):
        from rtp_llm.models_py.kernels.ppu.attention.compressor import (
            run_fused_compress_kv_write,
        )

        device = torch.device("cuda")
        bsz, q_len = 8, 6
        n = bsz * q_len
        state_cache = torch.randn((128, 256, 1024), device=device, dtype=torch.float32) * 0.5
        kv_ref = torch.zeros((32, 256, 584), device=device, dtype=torch.uint8)
        kv_opt = torch.zeros_like(kv_ref)
        block_table = torch.randint(1, 120, (bsz, 256), device=device, dtype=torch.int32)
        reqs = torch.arange(bsz, device=device, dtype=torch.int32).repeat_interleave(q_len)
        raw_kv = torch.randn((n, 512), device=device, dtype=torch.float32) * 0.5
        raw_score = torch.randn((n, 512), device=device, dtype=torch.float32) * 0.5
        ape = torch.randn((128, 512), device=device, dtype=torch.float32) * 0.1
        weight = torch.randn((512,), device=device, dtype=torch.bfloat16) * 0.5 + 1.0
        cs = torch.randn((512, 64), device=device, dtype=torch.float32)
        cu = torch.arange(0, (bsz + 1) * q_len, q_len, device=device, dtype=torch.int64)
        slot_mapping = torch.arange(n, device=device, dtype=torch.int64)

        for hits in (0, 1, 2, 4, 8):
            pos_list, starts_list, kv_slots_list = [], [], []
            for r in range(bsz):
                sp = (34560 - 4) if r < hits else (34560 + 20)
                starts_list.append(sp)
                for q in range(q_len):
                    p = sp + q
                    pos_list.append(p)
                    kv_slots_list.append((r * 256 + q) if ((p + 1) % 128 == 0) else -1)
            positions = torch.tensor(pos_list, device=device, dtype=torch.int64)
            starts = torch.tensor(starts_list, device=device, dtype=torch.int64)
            kv_slots = torch.tensor(kv_slots_list, device=device, dtype=torch.int64)

            kv_ref.zero_()
            kv_opt.zero_()
            common = dict(
                state_cache=state_cache,
                token_to_req_indices=reqs,
                positions=positions,
                slot_mapping=slot_mapping,
                block_table=block_table,
                rms_norm_weight=weight,
                rms_norm_eps=1e-6,
                cos_sin_cache=cs,
                kv_slot_mapping=kv_slots,
                kv_raw=raw_kv,
                score_raw=raw_score,
                ape=ape,
                seq_start=0,
                disable_raw_path=False,
                head_dim=512,
                rope_head_dim=64,
                compress_ratio=128,
                overlap=False,
                state_tokens_per_block=256,
                is_decode=True,
                seq_start_per_req=starts,
                cu_seq_per_req=cu,
            )
            run_fused_compress_kv_write(kv_cache=kv_ref, hca_split=False, **common)
            run_fused_compress_kv_write(kv_cache=kv_opt, hca_split=True, **common)
            torch.cuda.synchronize()
            self.assertTrue(
                torch.equal(kv_ref, kv_opt),
                f"HCA split-16 mismatch at hits={hits}",
            )

        # Verify CUDA Graph capture & replay with mutated inputs on a side stream
        cap_stream = torch.cuda.Stream(device=device)
        cap_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(cap_stream):
            run_fused_compress_kv_write(kv_cache=kv_opt, hca_split=True, **common)
        torch.cuda.current_stream().wait_stream(cap_stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=cap_stream):
            run_fused_compress_kv_write(kv_cache=kv_opt, hca_split=True, **common)
        raw_kv.normal_()
        raw_score.normal_()
        kv_ref.zero_()
        kv_opt.zero_()
        run_fused_compress_kv_write(kv_cache=kv_ref, hca_split=False, **common)
        graph.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(kv_ref, kv_opt))

    @torch.inference_mode()
    def test_paged_score_next_n_bitwise_parity(self):
        from rtp_llm.models_py.kernels.ppu.jit.ppu_fp4_indexer import (
            paged_score,
            paged_score_schedule,
            topk_decode,
        )

        device = torch.device("cuda")
        bsz, heads, page_size, max_blocks = 8, 64, 64, 160
        max_ctx = max_blocks * page_size
        kv_pool = torch.randint(
            0, 255, (bsz * max_blocks + 8, page_size, 68), device=device, dtype=torch.uint8
        )
        kv_pool[..., 64:] = 127
        bt = torch.arange(bsz * max_blocks, device=device, dtype=torch.int32).reshape(
            bsz, max_blocks
        )

        for width in (2, 3, 4, 5, 6):
            tokens = bsz * width
            q = torch.randint(-128, 127, (bsz, width, heads, 64), device=device, dtype=torch.int8)
            qs = torch.full((bsz, width, heads), 0x7F7F7F7F, device=device, dtype=torch.int32)
            w = torch.rand((tokens, heads), device=device, dtype=torch.float32) * 0.2 + 0.05
            lens_2d = torch.zeros((bsz, width), device=device, dtype=torch.int32)
            for r in range(bsz):
                base = 0 if r == bsz - 1 else (100 if r == bsz - 2 else 8400 + r * 37)
                for j in range(width):
                    lens_2d[r, j] = (base + j // 2) if base > 0 else 0
            lens_flat = lens_2d.reshape(tokens, 1).contiguous()
            bt_rep = bt.repeat_interleave(width, dim=0).contiguous()

            s1 = paged_score_schedule(lens_flat, page_size, heads)
            sn = paged_score_schedule(lens_2d, page_size, heads)
            l1 = paged_score(
                q.reshape(tokens, 1, heads, 64),
                qs.reshape(tokens, 1, heads),
                w,
                kv_pool,
                bt_rep,
                lens_flat,
                max_ctx,
                schedule=s1,
            ).reshape(tokens, max_ctx)
            ln = paged_score(
                q, qs, w, kv_pool, bt, lens_2d, max_ctx, schedule=sn
            ).reshape(tokens, max_ctx)
            torch.cuda.synchronize()
            for row in range(tokens):
                length = int(lens_flat[row, 0].item())
                if length > 0:
                    self.assertTrue(
                        torch.equal(l1[row, :length], ln[row, :length]),
                        f"Logits mismatch at width={width} row={row}",
                    )
            o1 = torch.empty((tokens, 512), device=device, dtype=torch.int32)
            on = torch.empty((tokens, 512), device=device, dtype=torch.int32)
            topk_decode(l1, lens_flat.reshape(-1), o1, canonical_in_kernel=True)
            topk_decode(ln, lens_flat.reshape(-1), on, canonical_in_kernel=True)
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(o1, on), f"TopK mismatch at width={width}")

    @torch.inference_mode()
    def test_dspark_markov_fused_greedy_parity_and_graph(self):
        from rtp_llm.models_py.kernels.ppu.speculative.ppu_dspark_markov import (
            dspark_markov_greedy_chain,
            dspark_markov_greedy_step,
        )

        device = torch.device("cuda")
        bsz, gamma, vocab, rank = 8, 5, 129280, 256
        w1 = torch.randn((vocab, rank), device=device, dtype=torch.bfloat16) * 0.1
        w2 = torch.randn((vocab, rank), device=device, dtype=torch.bfloat16) * 0.1
        base_logits = torch.randn((bsz, gamma, vocab), device=device, dtype=torch.float32) * 3.0
        anchors = torch.randint(0, vocab, (bsz,), device=device, dtype=torch.int32)
        prev = anchors.to(torch.int64)
        out = torch.empty((bsz,), device=device, dtype=torch.int64)

        ref_cols = []
        for step in range(gamma):
            prop_step = base_logits.select(1, step)  # strided [B, V] view!
            ref = (
                torch.mm(w1.index_select(0, prev), w2.t(), out_dtype=torch.float32)
                + prop_step
            ).argmax(-1)
            got = dspark_markov_greedy_step(prev, w1, w2, prop_step, out=out)
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(got, ref), f"Markov argmax mismatch at step={step}")
            ref_cols.append(ref)
            prev = got

        # Full chain helper (matching C++ SpeculativeSampler::sampleDSparkDraftGreedy)
        ref_chain = torch.stack(ref_cols, dim=1).to(torch.int32)
        padded_logits = torch.cat(
            [base_logits.reshape(bsz * gamma, vocab), torch.full((bsz * gamma, 64), 1e6, device=device)],
            dim=1,
        ).contiguous()
        got_chain = dspark_markov_greedy_chain(padded_logits, anchors, w1, w2, vocab, gamma)
        torch.cuda.synchronize()
        self.assertIsNotNone(got_chain)
        self.assertEqual(got_chain.dtype, torch.int32)
        self.assertEqual(tuple(got_chain.shape), (bsz, gamma))
        self.assertTrue(got_chain.is_contiguous())
        self.assertTrue(torch.equal(got_chain, ref_chain))

        # Verify d2t_map mapping path
        d2t_map = torch.randperm(vocab, device=device, dtype=torch.int32)
        prev_d2t = anchors.to(torch.int64)
        ref_d2t_cols = []
        for step in range(gamma):
            prop_step = base_logits.select(1, step)
            draft_tok = (
                torch.mm(w1.index_select(0, prev_d2t), w2.t(), out_dtype=torch.float32)
                + prop_step
            ).argmax(-1)
            mapped_tok = d2t_map.index_select(0, draft_tok)
            ref_d2t_cols.append(mapped_tok)
            prev_d2t = mapped_tok.to(torch.int64)
        ref_d2t_chain = torch.stack(ref_d2t_cols, dim=1).to(torch.int32)
        got_d2t_chain = dspark_markov_greedy_chain(
            padded_logits, anchors, w1, w2, vocab, gamma, d2t_map=d2t_map
        )
        torch.cuda.synchronize()
        self.assertIsNotNone(got_d2t_chain)
        self.assertTrue(torch.equal(got_d2t_chain, ref_d2t_chain))

        # CUDA Graph capture & replay
        prop0 = base_logits.select(1, 0)
        cap_stream = torch.cuda.Stream(device=device)
        cap_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(cap_stream):
            dspark_markov_greedy_step(prev, w1, w2, prop0, out=out)
        torch.cuda.current_stream().wait_stream(cap_stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=cap_stream):
            dspark_markov_greedy_step(prev, w1, w2, prop0, out=out)
        prev.copy_(torch.randint(0, vocab, (bsz,), device=device, dtype=torch.int64))
        base_logits.normal_(std=3.0)
        ref = (
            torch.mm(w1.index_select(0, prev), w2.t(), out_dtype=torch.float32) + prop0
        ).argmax(-1)
        graph.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(out, ref))


if __name__ == "__main__":
    unittest.main()
