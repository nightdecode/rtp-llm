import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from rtp_llm.models_py.modules.dsv4.ppu.attention.fp8.indexer import IndexerFP8
from rtp_llm.models_py.modules.dsv4.ppu.attention.ppu_fp4_indexer import (
    PpuFP4Compressor,
    PpuFP4Indexer,
)


class PpuFP4IndexerRequestSlicesTest(unittest.TestCase):
    def test_only_fp4_prepares_request_slices(self):
        for cls in (IndexerFP8, PpuFP4Indexer):
            with self.subTest(indexer=cls.__name__):
                indexer = cls.__new__(cls)
                torch.nn.Module.__init__(indexer)
                indexer.freqs_cis = torch.zeros((32, 1), dtype=torch.complex64)
                indexer.compress_ratio = 4
                indexer._kv_block_table = None
                indexer._kv_eb = 0

                # FP8 must not copy Q/K bounds to the host for unused slices.
                def cpu(tensor):
                    if cls is IndexerFP8:
                        raise AssertionError("unexpected host copy")
                    return tensor

                with patch.object(torch.Tensor, "cpu", cpu):
                    meta = indexer.prepare(
                        1,
                        5,
                        0,
                        torch.device("cpu"),
                        use_varlen=True,
                        batch_size=2,
                        cu_seqlens=torch.tensor([0, 2, 5]),
                        input_lengths=torch.tensor([2, 3]),
                        prefix_lengths=torch.tensor([14, 17]),
                        position_ids=torch.tensor([14, 15, 17, 18, 19]),
                        req_id_per_token=torch.tensor([0, 0, 1, 1, 1]),
                        has_prefix=True,
                    )
                self.assertEqual(
                    meta.request_score_slices,
                    ((0, 2, 0, 4), (2, 5, 4, 9)) if cls is PpuFP4Indexer else None,
                )

    def test_varlen_scores_each_request_against_local_k_slice(self):
        indexer = PpuFP4Indexer.__new__(PpuFP4Indexer)
        torch.nn.Module.__init__(indexer)
        indexer._cp_ctx = None
        indexer._kv_pool_view = torch.empty((1, 1, 68), dtype=torch.uint8)
        indexer._kv_block_table = torch.ones((2, 1), dtype=torch.int32)
        indexer._kv_eb = 1
        indexer.n_heads = 2
        indexer.index_topk = 2
        indexer.weight_scale = 1.0
        indexer.weights_proj = torch.empty((2, 3))
        indexer.freqs_cis = torch.zeros((32, 1), dtype=torch.complex64)
        indexer._prefill_score_chunk_rows = 0
        indexer._propagate_pool_to_nested = Mock()
        indexer._clear_nested_pool = Mock()
        indexer._compute_indexer_q = Mock(
            return_value=torch.zeros((5, 2, 128), dtype=torch.bfloat16)
        )
        indexer.compressor = Mock()
        indexer.compressor._profile_label = ""

        meta = SimpleNamespace(
            M=5,
            T=9,
            sp_int=0,
            freqs_cis_slice=torch.zeros((5, 1), dtype=torch.complex64),
            compressor_meta=SimpleNamespace(positions=torch.arange(5)),
            block_table_i32=torch.ones((2, 1), dtype=torch.int32),
            cu_kv_seqlens=torch.tensor([0, 4, 9], dtype=torch.int32),
            ks=torch.tensor([0, 0, 4, 4, 4], dtype=torch.int32),
            ke=torch.tensor([1, 4, 5, 7, 9], dtype=torch.int32),
            request_score_slices=((0, 2, 0, 4), (2, 5, 4, 9)),
        )
        x = torch.zeros((5, 3), dtype=torch.bfloat16)
        qr = torch.zeros((5, 3), dtype=torch.bfloat16)
        gathered_k = torch.arange(9 * 64, dtype=torch.int8).reshape(9, 64)
        gathered_scale = torch.arange(9, dtype=torch.int32).reshape(9, 1)
        score_calls = []
        topk_calls = []

        def fake_score(q_pair, k_pair, weights, starts, ends, **kwargs):
            score_calls.append(
                {
                    "rows": q_pair[0].shape[0],
                    "width": k_pair[0].shape[0],
                    "starts": starts.clone(),
                    "ends": ends.clone(),
                }
            )
            return torch.zeros(
                (q_pair[0].shape[0], k_pair[0].shape[0]), dtype=torch.bfloat16
            )

        def fake_topk(logits, starts, ends, out):
            topk_calls.append((logits.shape, starts.clone(), ends.clone()))
            out.fill_(0)
            return out

        indexer._score = fake_score
        with patch(
            "rtp_llm.models_py.modules.dsv4.ppu.attention.ppu_fp4_indexer.F.linear",
            return_value=torch.zeros((5, 2), dtype=torch.bfloat16),
        ), patch(
            "rtp_llm.models_py.modules.dsv4.ppu.attention.ppu_fp4_indexer.quantize_q",
            return_value=(
                torch.zeros((5, 2, 128), dtype=torch.int8),
                torch.ones((5, 2), dtype=torch.int32),
                torch.zeros((5, 2), dtype=torch.bfloat16),
            ),
        ), patch(
            "rtp_llm.models_py.modules.dsv4.ppu.attention.ppu_fp4_indexer.gather_k",
            return_value=(gathered_k, gathered_scale),
        ) as gather, patch(
            "rtp_llm.models_py.modules.dsv4.ppu.attention.ppu_fp4_indexer.topk_bf16",
            side_effect=fake_topk,
        ):
            result = indexer.forward(x, qr, meta, workspace=object())

        gather.assert_called_once()
        self.assertEqual(result.shape, (5, 2))
        self.assertEqual([call["width"] for call in score_calls], [4, 5])
        self.assertEqual([call["rows"] for call in score_calls], [2, 3])
        self.assertTrue(torch.equal(score_calls[0]["starts"], torch.tensor([0, 0])))
        self.assertTrue(torch.equal(score_calls[0]["ends"], torch.tensor([1, 4])))
        self.assertTrue(torch.equal(score_calls[1]["starts"], torch.tensor([0, 0, 0])))
        self.assertTrue(torch.equal(score_calls[1]["ends"], torch.tensor([1, 3, 5])))
        self.assertEqual([shape for shape, _, _ in topk_calls], [(2, 4), (3, 5)])
        indexer._clear_nested_pool.assert_called_once()

    def test_cp_unsharded_forward_and_pending_nested_use_rank_local_positions(self):
        indexer = PpuFP4Indexer.__new__(PpuFP4Indexer)
        torch.nn.Module.__init__(indexer)
        indexer._cp_ctx = SimpleNamespace(cp_size=8, kv_cache_sharded=False)
        indexer._kv_pool_view = torch.empty((1, 1, 68), dtype=torch.uint8)
        indexer._kv_block_table = torch.ones((1, 1), dtype=torch.int32)
        indexer._kv_eb = 1
        indexer.n_heads = 2
        indexer.index_topk = 2
        indexer.weight_scale = 1.0
        indexer.weights_proj = torch.empty((2, 3))
        indexer.freqs_cis = torch.zeros((64, 1), dtype=torch.complex64)
        indexer._prefill_score_chunk_rows = 0
        indexer._propagate_pool_to_nested = Mock()
        indexer._clear_nested_pool = Mock()
        indexer._compute_indexer_q = Mock(
            return_value=torch.zeros((4, 2, 128), dtype=torch.bfloat16)
        )
        indexer.compressor = Mock()
        indexer.compressor._profile_label = ""
        indexer._score = Mock(return_value=torch.zeros((4, 8), dtype=torch.bfloat16))

        rank_local_pos = torch.tensor([0, 1, 30, 31], dtype=torch.int32)
        full_cp_pos = torch.arange(32, dtype=torch.int64)
        meta = SimpleNamespace(
            M=4,
            T=8,
            sp_int=0,
            freqs_cis_slice=torch.zeros((4, 1), dtype=torch.complex64),
            positions_d=rank_local_pos,
            compressor_meta=SimpleNamespace(positions=full_cp_pos),
            block_table_i32=torch.ones((1, 1), dtype=torch.int32),
            cu_kv_seqlens=torch.tensor([0, 8], dtype=torch.int32),
            ks=torch.zeros(4, dtype=torch.int32),
            ke=torch.tensor([1, 1, 8, 8], dtype=torch.int32),
            request_score_slices=((0, 4, 0, 8),),
        )
        x = torch.zeros((4, 3), dtype=torch.bfloat16)
        qr = torch.zeros((4, 3), dtype=torch.bfloat16)
        events = []

        def fake_quantize_q(q, weights, weight_scale, freqs, positions):
            self.assertTrue(torch.equal(positions, rank_local_pos))
            events.append("quantize_q")
            return (
                torch.zeros((4, 2, 64), dtype=torch.int8),
                torch.ones((4, 2, 1), dtype=torch.int32),
                torch.zeros((4, 2), dtype=torch.float32),
            )

        def fake_gather(*args, **kwargs):
            events.append("gather_k")
            return (
                torch.zeros((8, 64), dtype=torch.int8),
                torch.ones((8, 1), dtype=torch.int32),
            )

        with patch(
            "rtp_llm.models_py.modules.dsv4.ppu.attention.ppu_fp4_indexer.F.linear",
            return_value=torch.zeros((4, 2), dtype=torch.bfloat16),
        ), patch(
            "rtp_llm.models_py.modules.dsv4.ppu.attention.ppu_fp4_indexer.quantize_q",
            side_effect=fake_quantize_q,
        ), patch(
            "rtp_llm.models_py.modules.dsv4.ppu.attention.ppu_fp4_indexer.gather_k",
            side_effect=fake_gather,
        ), patch(
            "rtp_llm.models_py.modules.dsv4.ppu.attention.ppu_fp4_indexer.topk_bf16",
            side_effect=lambda logits, s, e, out: out.fill_(0),
        ):
            pending = object()
            out = indexer.forward_with_pending_nested(
                x,
                qr,
                meta,
                pending,
                before_gather_k=lambda: events.append("before_gather_k"),
            )

        self.assertEqual(out.shape, (4, 2))
        indexer.compressor.finish_prefill.assert_called_once_with(pending)
        self.assertEqual(events, ["quantize_q", "before_gather_k", "gather_k"])

        indexer._cp_ctx = SimpleNamespace(cp_size=8, kv_cache_sharded=True)
        with self.assertRaisesRegex(RuntimeError, "indexer_cp_plan"):
            indexer.forward(x, qr, meta, workspace=object())

    def test_cp_sharded_forward_uses_single_all_gather_and_restore(self):
        indexer = PpuFP4Indexer.__new__(PpuFP4Indexer)
        torch.nn.Module.__init__(indexer)
        indexer._cp_ctx = SimpleNamespace(cp_size=2, cp_rank=0, kv_cache_sharded=True)
        indexer._kv_pool_view = torch.empty((2, 4, 68), dtype=torch.uint8)
        indexer._kv_block_table = torch.ones((1, 1), dtype=torch.int32)
        indexer._kv_eb = 4
        indexer.n_heads = 2
        indexer.index_topk = 2
        indexer.weight_scale = 1.0
        indexer.weights_proj = torch.empty((2, 3))
        indexer.freqs_cis = torch.zeros((64, 1), dtype=torch.complex64)
        indexer._prefill_score_chunk_rows = 0
        indexer._score_precompiled = True
        indexer._propagate_pool_to_nested = Mock()
        indexer._clear_nested_pool = Mock()
        indexer._compute_indexer_q = Mock(
            return_value=torch.zeros((4, 2, 128), dtype=torch.bfloat16)
        )
        indexer.compressor = Mock()
        indexer._score = Mock(return_value=torch.zeros((4, 6), dtype=torch.bfloat16))

        rank0_packed = torch.arange(4 * 68, dtype=torch.uint8).reshape(4, 68)
        rank1_packed = (torch.arange(4 * 68, dtype=torch.uint8) + 100).reshape(4, 68)
        gathered_packed = torch.cat([rank0_packed, rank1_packed], dim=0)
        restore_indices = torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.int64)
        plan = SimpleNamespace(
            per_req_local_kv_lens=torch.tensor([4], dtype=torch.int64),
            per_req_actual_local_kv_lens=torch.tensor([4], dtype=torch.int64),
            total_local_T=4,
            restore_indices=restore_indices,
        )
        meta = SimpleNamespace(
            M=4,
            T=6,
            sp_int=0,
            freqs_cis_slice=torch.zeros((4, 1), dtype=torch.complex64),
            positions_d=torch.tensor([0, 1, 22, 23], dtype=torch.int32),
            compressor_meta=SimpleNamespace(positions=torch.arange(24, dtype=torch.int64)),
            block_table_i32=torch.ones((1, 1), dtype=torch.int32),
            cu_kv_seqlens=torch.tensor([0, 6], dtype=torch.int32),
            ks=torch.zeros(4, dtype=torch.int32),
            ke=torch.tensor([1, 1, 6, 6], dtype=torch.int32),
            request_score_slices=((0, 4, 0, 6),),
            indexer_cp_plan=plan,
        )
        x = torch.zeros((4, 3), dtype=torch.bfloat16)
        qr = torch.zeros((4, 3), dtype=torch.bfloat16)
        seen_k = []

        def fake_score(q_pair, k_pair, w, ks, ke, width):
            seen_k.append((k_pair[0].clone(), k_pair[1].clone(), width))
            return torch.zeros((4, width), dtype=torch.bfloat16)

        indexer._score = fake_score
        with patch(
            "rtp_llm.models_py.modules.dsv4.ppu.attention.ppu_fp4_indexer.F.linear",
            return_value=torch.zeros((4, 2), dtype=torch.bfloat16),
        ), patch(
            "rtp_llm.models_py.modules.dsv4.ppu.attention.ppu_fp4_indexer.quantize_q",
            return_value=(
                torch.zeros((4, 2, 64), dtype=torch.int8),
                torch.ones((4, 2, 1), dtype=torch.int32),
                torch.zeros((4, 2), dtype=torch.float32),
            ),
        ), patch(
            "rtp_llm.models_py.modules.dsv4.ppu.attention.ppu_fp4_indexer.gather_k_cp_padded",
            return_value=rank0_packed,
        ) as cp_gather, patch(
            "rtp_llm.models_py.modules.dsv4.ppu.attention.ppu_fp4_indexer.all_gather",
            return_value=gathered_packed,
        ) as ag, patch(
            "rtp_llm.models_py.modules.dsv4.ppu.attention.ppu_fp4_indexer.topk_bf16",
            side_effect=lambda logits, s, e, out: out.fill_(0),
        ):
            out = indexer.forward(x, qr, meta, workspace=object())

        self.assertEqual(out.shape, (4, 2))
        cp_gather.assert_called_once()
        ag.assert_called_once()
        self.assertEqual(len(seen_k), 1)
        got_k, got_ks, width = seen_k[0]
        self.assertEqual(width, 6)
        expected = gathered_packed.index_select(0, restore_indices)
        self.assertTrue(torch.equal(got_k, expected[:, :64].contiguous().view(torch.int8)))
        self.assertTrue(
            torch.equal(got_ks, expected[:, 64:].contiguous().view(torch.int32).squeeze(-1))
        )

    def test_cp_sharded_compressor_launch_cold_and_prefix_read_before_write(self):
        for has_prefix in (False, True):
            with self.subTest(has_prefix=has_prefix):
                comp = PpuFP4Compressor.__new__(PpuFP4Compressor)
                torch.nn.Module.__init__(comp)
                comp._cp_ctx = SimpleNamespace(cp_size=8, cp_rank=0, kv_cache_sharded=True)
                comp._state_pool_3d = torch.zeros((3, 2, 512), dtype=torch.float32)
                comp._kv_pool_view = torch.zeros((2, 64, 68), dtype=torch.uint8)
                comp._state_block_table = torch.ones((1, 2), dtype=torch.int32)
                comp._state_eb = 2
                comp._state_tokens_per_block = 2048
                comp._kv_eb = 64
                comp.overlap = True
                comp.compress_ratio = 4
                comp.norm = SimpleNamespace(weight=torch.ones(128, dtype=torch.float32))
                comp.norm_eps = 1e-6
                comp.ape = torch.zeros((8, 128), dtype=torch.float32)
                comp.freqs_cis = torch.zeros((64, 32), dtype=torch.complex64)

                fused = torch.randn((8, 512), dtype=torch.float32)
                kv_flat = fused[:, :256]
                score_flat = fused[:, 256:]
                meta = SimpleNamespace(
                    positions=torch.arange(8, dtype=torch.int64),
                    b_idx=torch.zeros(8, dtype=torch.int64),
                    state_slots=torch.tensor([0, 1, -1, -1, -1, -1, -1, -1], dtype=torch.int64),
                    kv_slots=torch.tensor([-1, -1, -1, 0, -1, -1, -1, 1], dtype=torch.int64),
                    has_prefix=has_prefix,
                    is_batched=True,
                    seq_start_per_req=torch.tensor([2048 if has_prefix else 0], dtype=torch.int64),
                    cu_seq_per_req=torch.tensor([0, 8], dtype=torch.int64),
                )
                events = []
                gathered_state = torch.zeros((2, 16, 512), dtype=torch.float32)
                gathered_bt = torch.tensor([[1, 0]], dtype=torch.int32)

                def fake_build_plans(m, bt, state_entries, state_tokens, seq_start):
                    events.append(("build_plans", state_entries, state_tokens, bt is gathered_bt))
                    return (
                        torch.zeros((8, 16), dtype=torch.uint8),
                        torch.zeros((8, 8), dtype=torch.uint8),
                        torch.zeros((8,), dtype=torch.int32),
                    )

                def fake_compress4(state, inp, ape, c, w):
                    events.append(("compress4", tuple(state.shape), tuple(w.shape)))
                    return torch.zeros((8, 128), dtype=torch.float32)

                def fake_write_states(inp, pool, slots):
                    events.append(("write_states", tuple(pool.shape)))

                def fake_norm_rope_store(*args, **kwargs):
                    events.append(("norm_rope_store",))

                with patch(
                    "rtp_llm.models_py.modules.dsv4.ppu.attention.ppu_fp4_indexer._build_cp_full_state_read_cache",
                    return_value=(gathered_state, gathered_bt),
                ) as gather_state, patch(
                    "rtp_llm.models_py.modules.dsv4.ppu.attention.ppu_fp4_indexer.build_plans",
                    side_effect=fake_build_plans,
                ), patch(
                    "rtp_llm.models_py.modules.dsv4.ppu.attention.ppu_fp4_indexer.compress4",
                    side_effect=fake_compress4,
                ), patch(
                    "rtp_llm.models_py.modules.dsv4.ppu.attention.ppu_fp4_indexer.write_states",
                    side_effect=fake_write_states,
                ), patch(
                    "rtp_llm.models_py.modules.dsv4.ppu.attention.ppu_fp4_indexer.norm_rope_store",
                    side_effect=fake_norm_rope_store,
                ):
                    comp._launch(kv_flat, score_flat, meta, seq_start=0)

                if has_prefix:
                    gather_state.assert_called_once()
                    self.assertEqual(
                        events,
                        [
                            ("build_plans", 16, 2048, True),
                            ("compress4", (2, 16, 512), (0, 8)),
                            ("write_states", (3, 2, 512)),
                            ("norm_rope_store",),
                        ],
                    )
                else:
                    gather_state.assert_not_called()
                    self.assertEqual(
                        events,
                        [
                            ("build_plans", 16, 2048, False),
                            ("compress4", (1, 4, 512), (0, 8)),
                            ("write_states", (3, 2, 512)),
                            ("norm_rope_store",),
                        ],
                    )

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA/PPU device")
    def test_gpu_fp4_cp_write_states_and_gather_k_cp_padded_parity(self):
        from rtp_llm.models_py.kernels.ppu.attention.ppu_fp4_indexer_cache import (
            gather_k,
            gather_k_cp_padded,
            write_states,
        )
        from rtp_llm.models_py.modules.dsv4.cp import (
            build_kv_allgather_restore_indices,
            cp_actual_owned_kv_lens,
            cp_padded_local_kv_lens,
        )

        device = torch.device("cuda")
        # 1. write_states on odd num_blocks=5, local_eb=2 (10 slots, not divisible by 4).
        state_pool = torch.full((5, 2, 512), -9.0, dtype=torch.float32, device=device)
        fused = torch.randn((6, 512), dtype=torch.float32, device=device)
        slots = torch.tensor([-1, 0, 9, -1, 5, 10], dtype=torch.int64, device=device)
        write_states(fused, state_pool, slots)
        flat = state_pool.view(-1, 512)
        self.assertTrue(torch.equal(flat[0], fused[1]))
        self.assertTrue(torch.equal(flat[9], fused[2]))
        self.assertTrue(torch.equal(flat[5], fused[4]))
        for untouched in (1, 2, 3, 4, 6, 7, 8):
            self.assertTrue(torch.all(flat[untouched] == -9.0))

        # 2. gather_k_cp_padded 8-rank round-robin parity vs unsharded gather_k.
        cp_size = 8
        eb = 64
        req_lens = [130, 600, 12]
        total_T = sum(req_lens)
        max_global_blocks = max((t + eb - 1) // eb for t in req_lens)
        total_blocks = sum((t + eb - 1) // eb for t in req_lens) + 1
        full_cache = torch.randint(
            0, 256, (total_blocks, eb, 68), dtype=torch.uint8, device=device
        )
        full_bt = torch.zeros((len(req_lens), max_global_blocks), dtype=torch.int32, device=device)
        next_blk = 1
        for r, t in enumerate(req_lens):
            n_blk = (t + eb - 1) // eb
            for b in range(n_blk):
                full_bt[r, b] = next_blk
                next_blk += 1
        cu_full = torch.tensor([0, 130, 730, 742], dtype=torch.int32, device=device)
        ref_k, ref_ks = gather_k(full_cache, full_bt, cu_full, total_T, eb)

        per_req = torch.tensor(req_lens, dtype=torch.int64, device=device)
        padded_lens = cp_padded_local_kv_lens(per_req, cp_size, eb)
        total_padded = int(padded_lens.sum().item())
        restore = build_kv_allgather_restore_indices(
            per_req, cp_size, eb, device, total_kv_len=total_T, total_local_kv=total_padded
        )
        rank_outputs = []
        for rank in range(cp_size):
            actual_lens = cp_actual_owned_kv_lens(per_req, cp_size, eb, rank)
            max_local_blocks = max((int(x) + eb - 1) // eb for x in actual_lens.tolist())
            local_bt = torch.zeros((len(req_lens), max(max_local_blocks, 1)), dtype=torch.int32, device=device)
            for r, t in enumerate(req_lens):
                n_blk = (t + eb - 1) // eb
                local_idx = 0
                for g_blk in range(rank, n_blk, cp_size):
                    local_bt[r, local_idx] = full_bt[r, g_blk]
                    local_idx += 1
            packed = gather_k_cp_padded(
                full_cache, local_bt, padded_lens, actual_lens, total_padded, eb
            )
            rank_outputs.append(packed)

        gathered = torch.cat(rank_outputs, dim=0)
        restored = gathered.index_select(0, restore)
        got_k = restored[:, :64].contiguous().view(torch.int8)
        got_ks = restored[:, 64:].contiguous().view(torch.int32)
        self.assertTrue(torch.equal(got_k, ref_k))
        self.assertTrue(torch.equal(got_ks, ref_ks))

        # 3. Bounds safety: NULL (-1), OOB physical (>= num_blocks), and narrow BT_STRIDE.
        bad_bt = torch.tensor([[-1, total_blocks + 5]], dtype=torch.int32, device=device)
        bad_padded = torch.tensor([eb * 3], dtype=torch.int64, device=device)
        bad_actual = torch.tensor([eb * 3], dtype=torch.int64, device=device)
        safe_out = gather_k_cp_padded(
            full_cache, bad_bt, bad_padded, bad_actual, eb * 3, eb
        )
        self.assertEqual(tuple(safe_out.shape), (eb * 3, 68))
        self.assertTrue(torch.all(safe_out == 0))

    def test_ppu_fp8_compressor_read_before_write_and_hca_skip(self):
        from rtp_llm.models_py.modules.dsv4.ppu.attention.fp8.compressor import (
            CompressorFP8 as PpuCompressorFP8,
        )

        for label, overlap, compress_ratio, expect_gather in (
            ("csa_prefix_read_before_write", True, 4, True),
            ("hca_aligned_skips_gather", False, 128, False),
        ):
            with self.subTest(label=label):
                comp = PpuCompressorFP8.__new__(PpuCompressorFP8)
                torch.nn.Module.__init__(comp)
                comp._cp_ctx = SimpleNamespace(cp_size=8, cp_rank=0, kv_cache_sharded=True)
                comp._state_pool_3d = torch.zeros((3, 2, 1024), dtype=torch.float32)
                comp._kv_pool_view = torch.zeros((2, 64, 584), dtype=torch.uint8)
                comp._state_block_table = torch.ones((1, 2), dtype=torch.int32)
                comp._kv_block_table = torch.ones((1, 2), dtype=torch.int32)
                comp._cos_sin_cache = torch.zeros((64, 64), dtype=torch.float32)
                comp._state_tokens_per_block = 2048
                comp._platform_provider = None
                comp.overlap = overlap
                comp.compress_ratio = compress_ratio
                comp.head_dim = 512
                comp.rope_head_dim = 64
                comp.norm = SimpleNamespace(weight=torch.ones(512, dtype=torch.bfloat16))
                comp.norm_eps = 1e-6
                comp.ape = torch.zeros((compress_ratio, 512 * (1 + int(overlap))), dtype=torch.float32)

                kv_flat = torch.randn((8, 512 * (1 + int(overlap))), dtype=torch.float32)
                score_flat = torch.randn((8, 512 * (1 + int(overlap))), dtype=torch.float32)
                meta = SimpleNamespace(
                    positions=torch.arange(2048, 2056, dtype=torch.int64),
                    token_to_req=torch.zeros(8, dtype=torch.int32),
                    state_slots=torch.arange(8, dtype=torch.int64),
                    kv_slots=torch.full((8,), -1, dtype=torch.int64),
                    has_prefix=True,
                    is_batched=True,
                    seq_start_per_req=torch.tensor([2048], dtype=torch.int64),
                    cu_seq_per_req=torch.tensor([0, 8], dtype=torch.int64),
                )
                events = []
                gathered_state = torch.zeros((2, 16, 1024), dtype=torch.float32)
                gathered_bt = torch.tensor([[1, 0]], dtype=torch.int32)

                def fake_gather(*args, **kwargs):
                    events.append("gather_state")
                    return gathered_state, gathered_bt

                def fake_compress(*args, **kwargs):
                    events.append(("compress_kv_write", args[0] is gathered_state))

                def fake_save(*args, **kwargs):
                    events.append("save_partial_states")

                with patch(
                    "rtp_llm.models_py.modules.dsv4.ppu.attention.fp8.compressor._build_cp_full_state_read_cache",
                    side_effect=fake_gather,
                ), patch(
                    "rtp_llm.models_py.modules.dsv4.ppu.attention.fp8.compressor.run_fused_compress_kv_write",
                    side_effect=fake_compress,
                ), patch(
                    "rtp_llm.models_py.modules.dsv4.ppu.attention.fp8.compressor.run_save_partial_states",
                    side_effect=fake_save,
                ):
                    comp._launch(kv_flat, score_flat, meta, seq_start=2048, is_decode=False)

                if expect_gather:
                    self.assertEqual(
                        events,
                        [
                            "gather_state",
                            ("compress_kv_write", True),
                            "save_partial_states",
                        ],
                    )
                else:
                    self.assertEqual(
                        events,
                        [
                            ("compress_kv_write", False),
                            "save_partial_states",
                        ],
                    )


if __name__ == "__main__":
    unittest.main()
