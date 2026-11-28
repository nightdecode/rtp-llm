"""PPU MTP hidden ownership and embedding fusion regressions."""

import gc
import types
import unittest
import weakref
from unittest.mock import Mock, patch

import torch

from rtp_llm.models_py.model_desc.deepseek_v4_ppu.base_model import Dsv4MtpHiddenBufferSpec, Dsv4SharedRuntimeBufferStore
from rtp_llm.models_py.model_desc.deepseek_v4_ppu.model import PpuDeepSeekV4Model as DeepSeekV4Model
from rtp_llm.models_py.model_desc.deepseek_v4_ppu.mtp_model import PpuDeepSeekV4MtpModel as DeepSeekV4MtpModel
from rtp_llm.models_py.modules.dsv4.ppu.transformer import PpuV4Transformer as V4Transformer
from rtp_llm.models_py.model_desc.deepseek_v4_mtp_model import DeepSeekV4MtpModel as GenericDeepSeekV4MtpModel


class _RuntimeModule(torch.nn.Module):
    _bind_runtime_buffers = V4Transformer._bind_runtime_buffers
    _bind_prefill_workspace_dims = V4Transformer._bind_prefill_workspace_dims
    _allocate_mtp_last_hidden_buffer = V4Transformer._allocate_mtp_last_hidden_buffer


class PpuMtpHiddenTest(unittest.TestCase):
    def test_mtp_constructor_binds_provider_through_platform_parent(self):
        from rtp_llm.models_py.model_desc.deepseek_v4_ppu.base_model import DeepSeekV4Model as BaseModel
        provider = object()
        captured = []

        def initialize(model, *args, **kwargs):
            captured.append(kwargs["platform_provider"])
            model._v4_args = types.SimpleNamespace(
                n_layers=1, hc_mult=4, compress_ratios=[0],
                fp8_kv_cache=True, max_tokens_per_rank=128,
            )

        with patch.object(BaseModel, "__init__", initialize), patch(
            "rtp_llm.models_py.model_desc.deepseek_v4_ppu.model.build_provider",
            return_value=provider,
        ) as build:
            model = DeepSeekV4MtpModel(object(), object(), object(), object(), 8)
        build.assert_called_once()
        self.assertEqual(captured, [provider])
        self.assertEqual(model._v4_args.n_hash_layers, 0)

    def test_mtp_workspace_capacity_uses_ppu_runtime_parent(self):
        for method in (
            "_resolve_shared_token_capacity", "_resolve_mtp_hidden_token_capacity",
            "_resolve_prefill_q_token_capacity", "_resolve_prefill_q_dim",
            "_bind_runtime_buffers",
        ):
            with self.subTest(method=method):
                self.assertIs(getattr(DeepSeekV4MtpModel, method), getattr(DeepSeekV4Model, method))

    def test_mtp_fusion_restores_tp_embedding_for_normal_and_chunked_paths(self):
        class ContiguousRMSNorm(torch.nn.RMSNorm):
            def forward(self, value):
                # The native fusion norm requires row-contiguous inputs.
                if not value.is_contiguous():
                    raise ValueError("RMSNorm input must be contiguous")
                return super().forward(value)

        dim, hc = 8, 2
        weight = torch.arange(8 * dim, dtype=torch.float32).reshape(8, dim)
        ids = torch.tensor([1, 3, 2, 5, 4])
        positions = torch.tensor([0, 11, 12, 13, 14])
        hidden = torch.arange(5 * hc * dim, dtype=torch.float32).reshape(5, hc, dim)
        for model_type, tp_size in ((GenericDeepSeekV4MtpModel, 1), (DeepSeekV4MtpModel, 1), (DeepSeekV4MtpModel, 4)):
            for chunk_tokens in (2, 100):
                with self.subTest(model_type=model_type.__name__, tp_size=tp_size, chunk_tokens=chunk_tokens):
                    local_dim = dim // tp_size
                    v4 = types.SimpleNamespace(
                        args=types.SimpleNamespace(tp_size=tp_size, dim=dim),
                        embed=torch.nn.Embedding.from_pretrained(weight[:, :local_dim]),
                    )
                    v4._embed = types.MethodType(V4Transformer._embed, v4)
                    model = object.__new__(model_type)
                    torch.nn.Module.__init__(model)
                    values = dict(
                        v4=v4,
                        enorm=ContiguousRMSNorm(dim),
                        hnorm=torch.nn.RMSNorm(dim),
                        e_proj=torch.nn.Identity(),
                        h_proj=torch.nn.Identity(),
                        _mtp_fusion_chunk_tokens=lambda: chunk_tokens,
                        _mtp_fusion_chunk_logged=True,
                    )
                    for name, value in values.items():
                        setattr(model, name, value)

                    def gather(local, *, tp_size):
                        # Simulate the other column shards of the same checkpoint.
                        full = torch.cat(
                            [local + rank * local_dim for rank in range(tp_size)],
                            dim=-1,
                        )
                        return full.t().contiguous().t()

                    embedded = torch.nn.functional.embedding(ids, weight)
                    embedded[positions == 0] = 0
                    expected = model.hnorm(hidden) + model.enorm(embedded).unsqueeze(1)
                    with patch(
                        "rtp_llm.models_py.modules.dsv4.ppu.transformer.tp_gather_hidden",
                        side_effect=gather,
                    ) as collective, patch(
                        "torch.cuda.is_current_stream_capturing", return_value=False
                    ):
                        actual = model._build_fused(ids, hidden.clone(), positions)
                    torch.testing.assert_close(actual, expected)
                    self.assertEqual(
                        collective.call_count,
                        (3 if chunk_tokens == 2 else 1) if tp_size > 1 else 0,
                    )

    def test_optional_fusion_fallback_gathers_once_and_capture_bypasses_chunking(self):
        ids, positions = torch.tensor([1, 2, 3]), torch.tensor([0, 1, 2])
        embedding = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        hidden = torch.ones(3, 2, 4)
        expected = hidden + torch.where(
            positions[:, None] == 0, torch.zeros_like(embedding), embedding
        )[:, None]
        for capture in (False, True):
            for supported in (False, True):
                with self.subTest(capture=capture, supported=supported):
                    model = object.__new__(DeepSeekV4MtpModel)
                    torch.nn.Module.__init__(model)
                    # Both normal and captured decode use the same TP gather hook.
                    gather = Mock(return_value=embedding)
                    model.v4 = types.SimpleNamespace(_embed=gather)
                    model.enorm = model.hnorm = model.e_proj = model.h_proj = torch.nn.Identity()
                    model._mtp_fusion_chunk_tokens = lambda: 1 if capture else 10
                    model._mtp_input_fusion = Mock(return_value=expected if supported else None)
                    with patch("torch.cuda.is_current_stream_capturing", return_value=capture):
                        actual = model._build_fused(ids, hidden, positions)
                    torch.testing.assert_close(actual, expected)
                    gather.assert_called_once_with(ids)
                    model._mtp_input_fusion.assert_called_once()

    @staticmethod
    def _make_module_model():
        return types.SimpleNamespace(
            _platform_provider=types.SimpleNamespace(owns_runtime_buffers=True),
            v4=_RuntimeModule(),
            _shared_runtime_buffers=None,
            _is_speculative=False,
            _prefill_cp_size=1,
            _capture_aux_hidden_layer_ids=(),
            _v4_args=types.SimpleNamespace(dim=4, hc_mult=2),
            _resolve_prefill_q_token_capacity=lambda: 8,
            _resolve_prefill_q_dim=lambda: 16,
            _resolve_mtp_hidden_token_capacity=lambda: 7,
            _resolve_mtp_last_hidden_token_capacity=lambda: 2,
        )

    def test_target_and_draft_share_singleton_mtp_hidden_storage(self):
        target, draft = self._make_module_model(), self._make_module_model()
        for model in (target, draft):
            model._is_speculative = True
            model._capture_aux_hidden_layer_ids = (40, 41, 42)
            model.v4.args = model._v4_args
            model.v4.register_buffer("_mtp_last_hidden_buffer", None, persistent=False)
            DeepSeekV4Model._bind_runtime_buffers(model, torch.device("cpu"))
            self.assertEqual(tuple(model.v4._mtp_hidden_buffer.shape), (7, 12))
            self.assertEqual(tuple(model.v4._mtp_last_hidden_buffer.shape), (2, 12))
        self.assertIs(target._shared_runtime_buffers, draft._shared_runtime_buffers)
        self.assertIs(target._shared_runtime_buffers, Dsv4SharedRuntimeBufferStore.instance())
        self.assertEqual(
            target.v4._mtp_hidden_buffer.data_ptr(),
            draft.v4._mtp_hidden_buffer.data_ptr(),
        )
        self.assertTrue(Dsv4SharedRuntimeBufferStore.mtp_hidden_requested())

    def test_shared_store_rejects_hc_dim_mismatch_and_capacity_growth(self):
        target = self._make_module_model()
        target._is_speculative = True
        target._capture_aux_hidden_layer_ids = (40, 41, 42)
        target.v4.args = target._v4_args
        target.v4.register_buffer("_mtp_last_hidden_buffer", None, persistent=False)
        DeepSeekV4Model._bind_runtime_buffers(target, torch.device("cpu"))

        wrong_width = self._make_module_model()
        wrong_width._is_speculative = True
        wrong_width._capture_aux_hidden_layer_ids = ()  # hc_mult=2 -> width 8 != 12
        wrong_width.v4.args = wrong_width._v4_args
        with self.assertRaisesRegex(RuntimeError, "incompatible MTP hidden width"):
            DeepSeekV4Model._bind_runtime_buffers(wrong_width, torch.device("cpu"))

        larger_cap = self._make_module_model()
        larger_cap._is_speculative = True
        larger_cap._capture_aux_hidden_layer_ids = (40, 41, 42)
        larger_cap._resolve_mtp_hidden_token_capacity = lambda: 16
        larger_cap.v4.args = larger_cap._v4_args
        with self.assertRaisesRegex(RuntimeError, "cannot grow MTP hidden capacity"):
            DeepSeekV4Model._bind_runtime_buffers(larger_cap, torch.device("cpu"))

    def test_unchunked_prefill_target_and_dspark_draft_match_capacity_and_share_buffer(self):
        from rtp_llm.models_py.model_desc.deepseek_v4_ppu.dspark_model import (
            PpuDeepSeekV4DSparkModel,
        )

        # Both target and DSpARK draft resolve the same capacity when PREFILL_CHUNK_SIZE=0.
        self.assertIs(
            PpuDeepSeekV4DSparkModel._bind_runtime_buffers,
            DeepSeekV4Model._bind_runtime_buffers,
        )
        self.assertIs(
            PpuDeepSeekV4DSparkModel._resolve_mtp_hidden_token_capacity,
            DeepSeekV4Model._resolve_mtp_hidden_token_capacity,
        )
        models = []
        for cls in (DeepSeekV4Model, PpuDeepSeekV4DSparkModel):
            m = object.__new__(cls)
            torch.nn.Module.__init__(m)
            m.v4 = _RuntimeModule()
            m.v4.args = types.SimpleNamespace(
                dim=4, hc_mult=4, n_heads=8, head_dim=8, tp_size=4,
                max_seq_len=256, max_tokens_per_rank=256,
            )
            m._v4_args = m.v4.args
            m._shared_runtime_buffers = None
            m._is_speculative = True
            m._is_decode_role = False
            m._prefill_cp_size = 1
            m._prefill_scheduler_chunked = False
            m._prefill_scheduler_token_capacity = 256
            m._max_generate_batch_size = 8
            m._max_context_batch_size = 32
            m._gen_num_per_cycle = 5
            m._capture_aux_hidden_layer_ids = (10, 20, 30)
            m._bind_runtime_buffers(torch.device("cpu"))
            models.append(m)
        target, draft = models
        self.assertIs(target._shared_runtime_buffers, draft._shared_runtime_buffers)
        self.assertEqual(tuple(target.v4._mtp_hidden_buffer.shape), (256, 12))
        self.assertEqual(
            target.v4._mtp_hidden_buffer.data_ptr(),
            draft.v4._mtp_hidden_buffer.data_ptr(),
        )

    def test_module_destruction_does_not_leave_weights_in_global_subscribers(self):
        model = self._make_module_model()
        model.v4.register_parameter("weight", torch.nn.Parameter(torch.ones(2)))
        DeepSeekV4Model._bind_runtime_buffers(model, torch.device("cpu"))
        store = model._shared_runtime_buffers
        module_ref, weight_ref = weakref.ref(model.v4), weakref.ref(model.v4.weight)
        del model
        gc.collect()
        self.assertIsNone(module_ref())
        self.assertIsNone(weight_ref())
        # Binding another module prunes dead weak references.
        other = self._make_module_model()
        DeepSeekV4Model._bind_runtime_buffers(other, torch.device("cpu"))
        self.assertEqual(len(store._subscribers), 1)
        self.assertIs(store._subscribers[0](), other.v4)

    def setUp(self) -> None:
        Dsv4SharedRuntimeBufferStore._reset_for_test()

    def tearDown(self) -> None:
        Dsv4SharedRuntimeBufferStore._reset_for_test()

    @staticmethod
    def _make_store(
        mtp: bool = False, token_capacity: int = 7
    ) -> Dsv4SharedRuntimeBufferStore:
        if mtp:
            Dsv4SharedRuntimeBufferStore.enable_mtp_hidden()
            mtp_hidden = Dsv4MtpHiddenBufferSpec(
                token_capacity=token_capacity, hc_dim=3
            )
        else:
            mtp_hidden = None
        return Dsv4SharedRuntimeBufferStore.get_or_create(
            device=torch.device("cpu"),
            dtype=torch.bfloat16,
            mtp_hidden=mtp_hidden,
        )

if __name__ == "__main__":
    unittest.main()
