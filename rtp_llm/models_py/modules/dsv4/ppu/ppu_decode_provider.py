"""Decode composition with engine-owned DP/EP resources."""

import weakref

import torch
from rtp_llm.models_py.modules.dsv4.ppu.manifest import (
    DECODE_EXECUTION_OPTIONS,
    _check_execution_options,
)
from rtp_llm.models_py.modules.dsv4.ppu.ppu_module_provider import PpuModuleProvider


class PpuDecodeProvider(PpuModuleProvider):
    name = "m890p-dsv4-fp4-decode-candidate"
    indexer_mode = "FP4"
    _moe_hint = "capacity"
    _moe_output_dtype = torch.bfloat16

    def build_moe(self, default_factory, *args, **kwargs):
        from rtp_llm.models_py.modules.dsv4.ppu.moe.ppu_ep_moe import PpuEPMoE

        if not kwargs.get("is_decode_role"):
            raise ValueError("PPU Decode MoE requires Decode resources")
        return PpuEPMoE(
            *args,
            platform_provider=self,
            strategy_type=self._build_moe_strategy,
            strategy_kwargs={},
            **kwargs,
        )

    def _build_moe_strategy(self, cfg):
        # Select after PpuEPMoE has built the complete model/topology config.
        from rtp_llm.models_py.modules.dsv4.ppu.moe.ppu_deepep_fp4 import (
            PpuDeepEPFP4Strategy,
        )

        strategy_type = PpuDeepEPFP4Strategy
        strategy_kwargs = {
            "expected_m_policy": self._moe_hint,
            "output_dtype": self._moe_output_dtype,
            "gemm_tile": self._moe_tile,
        }
        if self._moe_backend == "deepep_w4a8":
            from rtp_llm.models_py.modules.dsv4.ppu.moe.ppu_deepep_w4a8 import (
                PpuDeepEPW4A8Strategy,
            )

            strategy_type = PpuDeepEPW4A8Strategy
        if self._moe_backend == "gc_moe_w4a8":
            from rtp_llm.models_py.modules.dsv4.ppu.moe.ppu_gc_moe_w4a8 import (
                PpuGCMoEW4A8Strategy,
            )

            strategy_type = PpuGCMoEW4A8Strategy
            strategy_kwargs = {"resources": self._gc_resources}
        if self._moe_backend == "megamoe":
            from rtp_llm.models_py.modules.dsv4.ppu.moe.ppu_mega_moe import (
                PpuMegaMoEFP4Strategy,
                PpuMegaMoEFP8Strategy,
                PpuMegaMoEW4A8Strategy,
            )

            plain = self._mega_mode == "plain"
            exact_w4a8 = (
                plain
                and self._exact_backend == "w4a8"
                and PpuMegaMoEW4A8Strategy.can_handle(cfg)
                and PpuMegaMoEW4A8Strategy.package_is_available(
                    self._mega_fp8_module_name
                )
            )
            exact_routea = (
                plain
                and not exact_w4a8
                and PpuMegaMoEFP8Strategy.can_handle(cfg)
                and PpuMegaMoEFP8Strategy.package_is_available(
                    self._mega_fp8_module_name
                )
            )
            exact = exact_w4a8 or exact_routea
            strategy_type = (
                PpuMegaMoEW4A8Strategy
                if exact_w4a8
                else (PpuMegaMoEFP8Strategy if exact_routea else PpuMegaMoEFP4Strategy)
            )
            strategy_kwargs = {} if exact else strategy_kwargs
            strategy_kwargs["resources"] = self._mega_resources
            strategy_kwargs["module_name"] = (
                self._mega_fp8_module_name if exact else self._mega_module_name
            )
            if exact_w4a8 and self._w4a8_max_tokens is not None:
                strategy_kwargs["max_tokens"] = self._w4a8_max_tokens
            elif not exact:
                strategy_kwargs["streamed"] = self._mega_streamed
        return strategy_type(cfg, **strategy_kwargs)

    def __init__(
        self, execution_options, *, ep_size=None, tp_size=None, attn_profile="auto"
    ):
        super().__init__(execution_options)
        from rtp_llm.models_py.kernels.ppu.runtime import PpuStreamPool

        self._ep_size = ep_size
        self._tp_size = tp_size
        self._attn_profile = attn_profile
        # 16-way HCA column split strictly outperforms the monolithic 1-CTA
        # kernel across 0..8 boundary hits on EP8..EP32 decode (12.4 vs 105.2 us
        # on 1-hit, 3.4 vs 5.4 us on 0-hit), hiding HCA inside the attention window.
        self._hca_split = True
        support = _check_execution_options(
            self.execution_options, DECODE_EXECUTION_OPTIONS
        )
        if not support.supported:
            raise ValueError(support.reason)
        mtp_overlap = self.execution_options.get("DSV4_PPU_MTP_QUERY_OVERLAP", "0")
        if mtp_overlap not in ("0", "1"):
            raise ValueError("DSV4_PPU_MTP_QUERY_OVERLAP must be 0 or 1")
        self._mtp_query_overlap = mtp_overlap == "1"
        mtp_metadata = self.execution_options.get("DSV4_PPU_MTP_METADATA_GRAPH", "0")
        if mtp_metadata not in ("0", "1"):
            raise ValueError("DSV4_PPU_MTP_METADATA_GRAPH must be 0 or 1")
        self._mtp_metadata_graph = mtp_metadata == "1"
        mtp_moe_hint = self.execution_options.get("DSV4_PPU_MTP_MOE_HINT", "capacity")
        if mtp_moe_hint not in ("capacity", "batch"):
            raise ValueError("DSV4_PPU_MTP_MOE_HINT must be capacity or batch")
        self._moe_hint = mtp_moe_hint
        self._moe_tile = self.execution_options.get("DSV4_PPU_MTP_MOE_TILE", "auto")
        if self._moe_tile not in ("auto", "n128"):
            raise ValueError("DSV4_PPU_MTP_MOE_TILE must be auto or n128")
        mask_inactive = self.execution_options.get("DSV4_PPU_MTP_MASK_INACTIVE", "0")
        if mask_inactive not in ("0", "1"):
            raise ValueError("DSV4_PPU_MTP_MASK_INACTIVE must be 0 or 1")
        self._mask_inactive = mask_inactive == "1"
        if self._mask_inactive and not self._mtp_metadata_graph:
            raise ValueError("Inactive MoE masking requires PPU metadata Graph")
        batch_indexer = self.execution_options.get("DSV4_PPU_MTP_BATCH_INDEXER", "0")
        if batch_indexer not in ("0", "1"):
            raise ValueError("DSV4_PPU_MTP_BATCH_INDEXER must be 0 or 1")
        self._mtp_batch_indexer = batch_indexer == "1"
        self._decode_fusions = self._bool("DSV4_PPU_DECODE_FUSIONS", False)
        # FP8 wo_a quantizes the sparse-attention output; the BF16 default
        # keeps the official precision boundary, so it is a separate opt-in.
        self._decode_wo_a_fp8 = self._bool("DSV4_PPU_DECODE_WO_A_FP8", False)
        # One GEMM for all MTP queries in the fused C4 store instead of one per
        # query; differs from the per-query loop only at FP32 rounding level.
        self._indexer_fold_projection = self._bool(
            "DSV4_PPU_INDEXER_FOLDED_PROJECTION", False
        )
        self._moe_backend = self.execution_options.get(
            "DSV4_PPU_DECODE_MOE_BACKEND", "deepep"
        )
        if self._moe_backend not in ("deepep", "deepep_w4a8", "megamoe", "gc_moe_w4a8"):
            raise ValueError(
                "DSV4_PPU_DECODE_MOE_BACKEND must be deepep, deepep_w4a8, megamoe or gc_moe_w4a8"
            )
        legacy_overlap = [
            name
            for name in (
                "DSV4_PPU_MEGAMOE_STREAMED",
                "DSV4_PPU_MEGAMOE_SHARED_STAGED",
            )
            if name in self.execution_options
        ]
        if legacy_overlap:
            raise ValueError(
                "DSV4_PPU_MEGAMOE_STREAMED and DSV4_PPU_MEGAMOE_SHARED_STAGED "
                "were replaced by DSV4_PPU_MEGAMOE_MODE=plain|streamed|staged"
            )
        self._mega_mode = self.execution_options.get("DSV4_PPU_MEGAMOE_MODE", "plain")
        if self._mega_mode not in ("plain", "streamed", "staged"):
            raise ValueError("DSV4_PPU_MEGAMOE_MODE must be plain, streamed or staged")
        if self._mega_mode != "plain" and self._moe_backend != "megamoe":
            raise ValueError("MegaMoE overlap modes require the MegaMoE backend")
        self._mega_streamed = self._mega_mode == "streamed"
        self._shared_staged = self._mega_mode == "staged"
        exact_backend = self.execution_options.get(
            "DSV4_PPU_MEGAMOE_EXACT_BACKEND", "w4a8"
        )
        if exact_backend not in ("w4a8", "routea"):
            raise ValueError("DSV4_PPU_MEGAMOE_EXACT_BACKEND must be w4a8 or routea")
        self._exact_backend = exact_backend
        # The exact strategies run the single shared expert through Route A's
        # MegaMoE scheduler, which needs eight EP1 expert slots and pays for the
        # seven unreachable ones.  "linear" drops to the plain FP8 linears the
        # TP MegaMoE prefill strategy already uses for the same weights.
        exact_shared = self.execution_options.get(
            "DSV4_PPU_MEGAMOE_EXACT_SHARED", "megamoe"
        )
        if exact_shared not in ("megamoe", "linear"):
            raise ValueError(
                "DSV4_PPU_MEGAMOE_EXACT_SHARED must be megamoe or linear"
            )
        self.exact_shared_expert = exact_shared == "megamoe"
        w4a8_max_tokens = self.execution_options.get(
            "DSV4_PPU_MEGAMOE_W4A8_MAX_TOKENS"
        )
        self._w4a8_max_tokens = None
        if w4a8_max_tokens is not None:
            try:
                self._w4a8_max_tokens = int(w4a8_max_tokens)
            except (TypeError, ValueError):
                raise ValueError(
                    "DSV4_PPU_MEGAMOE_W4A8_MAX_TOKENS must be a positive integer"
                ) from None
            if self._w4a8_max_tokens <= 0:
                raise ValueError(
                    "DSV4_PPU_MEGAMOE_W4A8_MAX_TOKENS must be a positive integer"
                )
        self._mega_resources = None
        self._gc_resources = None
        self._mega_module_name = "deep_gemm_mega"
        self._mega_fp8_module_name = "deep_gemm"
        if self._moe_backend == "gc_moe_w4a8":
            from rtp_llm.models_py.modules.dsv4.ppu.moe.ppu_gc_moe_w4a8 import (
                PpuGCMoEResources,
            )

            self._gc_resources = PpuGCMoEResources()
        if self._moe_backend == "megamoe":
            package = self.execution_options.get(
                "DSV4_PPU_MEGAMOE_PACKAGE", self._mega_module_name
            )
            if package != self._mega_module_name:
                raise ValueError("DSV4_PPU_MEGAMOE_PACKAGE must be deep_gemm_mega")
            from rtp_llm.models_py.modules.dsv4.ppu.moe.ppu_mega_moe import (
                PpuMegaMoEResources,
            )

            self._mega_resources = PpuMegaMoEResources()
        self.stream_pool = PpuStreamPool()
        self._decode_attention_refs = []
        self._dg_bf16_gemm_nt = None
        if self._bool("DSV4_PPU_DG_BF16_SMALL_M", True):
            try:
                import deep_gemm

                fn = getattr(deep_gemm, "bf16_gemm_nt", None)
                if callable(fn):
                    self._dg_bf16_gemm_nt = fn
            except ImportError:
                pass

    def disable_eplb(self) -> None:
        if self._gc_resources is not None and getattr(self._gc_resources, "eplb", None) is not None:
            self._gc_resources.eplb.disable()

    def on_decode_step_done(self) -> None:
        if self._gc_resources is not None and getattr(self._gc_resources, "eplb", None) is not None:
            self._gc_resources.eplb.on_decode_step_done()

    def run_bf16_fp32_linear(self, default_factory, *args, **kwargs):
        del default_factory
        if len(args) == 2:
            x, weight = args
        else:
            x = kwargs["x"]
            weight = kwargs["weight"]
        if (
            self._dg_bf16_gemm_nt is not None
            and x.is_cuda
            and x.ndim == 2
            and weight.ndim == 2
            and x.dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16
            and 0 < x.shape[0] <= 128
            and weight.shape[0] % 8 == 0
            and x.shape[1] % 64 == 0
        ):
            x_c = x if x.is_contiguous() else x.contiguous()
            w_c = weight if weight.is_contiguous() else weight.contiguous()
            out = torch.empty(
                (x_c.shape[0], w_c.shape[0]), device=x.device, dtype=torch.float32
            )
            self._dg_bf16_gemm_nt(x_c, w_c, out)
            return out
        return torch.mm(x, weight.t(), out_dtype=torch.float32)

    def build_fp8_linear(self, default_factory, *args, **kwargs):
        return super().build_fp8_linear(
            default_factory, *args, quantization="v2_column", **kwargs
        )

    def build_wo_a_fp8_linear(self, default_factory, *args, **kwargs):
        linear = super().build_wo_a_fp8_linear(
            default_factory, *args, quantization="v2_row", **kwargs
        )
        linear.fuse_inverse_rope_quant = self._decode_wo_a_fp8
        return linear

    def build_shared_expert(self, *args, **kwargs):
        shared = super().build_shared_expert(*args, **kwargs)
        shared.fuse_activation_quant = self._decode_fusions
        return shared

    def build_attention(self, default_factory, *args, **kwargs):
        attention = super().build_attention(
            default_factory,
            *args,
            decode_stream_pool=self.stream_pool,
            decode_qkv_mode="merged",
            decode_indexer_mode="overlap",
            decode_mtp_overlap=self._mtp_query_overlap,
            decode_mtp_batch_indexer=self._mtp_batch_indexer,
            **kwargs,
        )
        attention._fuse_qkv_quant = self._decode_fusions
        self._decode_attention_refs.append(weakref.ref(attention))
        from rtp_llm.models_py.modules.dsv4.ppu.attention.ppu_wo_a import (
            PpuWoAFp8Linear,
        )
        from rtp_llm.models_py.modules.factory.linear.ppu_impl.fp8_linear import (
            PpuFp8Linear,
        )

        for linear in (attention.wq_b, attention.wo_a, attention.wo_b):
            if type(linear) in (PpuFp8Linear, PpuWoAFp8Linear):
                linear._decode_attention_gemm = self._decode_fusions
                linear._attn_gemm_ep_size = self._ep_size
                linear._attn_gemm_tp_size = self._tp_size
                linear._attn_gemm_profile = self._attn_profile
        if attention.indexer is not None:
            attention.indexer.compressor._fuse_decode_queries = self._decode_fusions
            attention.indexer.compressor._fold_decode_projection = (
                self._indexer_fold_projection
            )
            attention.indexer._fuse_query_slices = self._decode_fusions
            attention.indexer._fuse_topk_order = self._decode_fusions
            attention.indexer.compressor._fuse_decode_store = self._decode_fusions
        return attention

    def build_shared_expert_executor(self, **kwargs):
        from rtp_llm.models_py.modules.dsv4.ppu.moe.ppu_shared_expert import (
            PpuSharedExpertExecutor,
        )

        return PpuSharedExpertExecutor(
            stream_pool=self.stream_pool,
            start_before_routing=True,
            staged=self._shared_staged,
        )

    def build_hc_unit(self, *args, **kwargs):
        from rtp_llm.models_py.modules.dsv4.ppu.hc.ppu_hc import PpuHCUnit

        return PpuHCUnit(
            *args,
            options=self.execution_options,
            allow_graph=True,
            fuse_prenorm=True,
            fuse_norm=True,
            fuse_moe_sum=self._decode_fusions,
            fuse_pre_quant=self._decode_fusions,
            **kwargs,
        )

    def build_hc_head(self, *args, **kwargs):
        if not self._decode_fusions:
            return super().build_hc_head(*args, **kwargs)
        from rtp_llm.models_py.modules.dsv4.ppu.hc.ppu_hc_head import PpuDecodeHCHead

        tp_size, tp_rank = kwargs.pop("tp_size"), kwargs.pop("tp_rank")
        head = PpuDecodeHCHead(*args, options=self.execution_options, **kwargs)
        head.tp_size, head.tp_rank = tp_size, tp_rank
        return head

    def build_mtp_input_fusion(self, enorm, hnorm, e_proj, h_proj):
        if not self._decode_fusions:
            return None
        from rtp_llm.models_py.modules.dsv4.ppu.mtp.ppu_mtp_input import (
            PpuMtpInputFusion,
        )

        return PpuMtpInputFusion(enorm, hnorm, e_proj, h_proj)

    def build_decode_metadata(self, default_factory, *args, **kwargs):
        from rtp_llm.models_py.modules.dsv4.fp8.decode.decode_fmha_impl import (
            DSv4DecodeFmhaImplFP8,
        )
        from rtp_llm.models_py.modules.dsv4.ppu.metadata.ppu_decode_metadata import (
            PpuDecodeMetadataGraph,
        )

        if default_factory is not DSv4DecodeFmhaImplFP8:
            if self._mtp_metadata_graph:
                raise ValueError("PPU metadata Graph requires the FP8 Decode factory")
            return default_factory(*args, **kwargs)
        config = args[0] if args else kwargs.get("config")
        if getattr(config, "q_len", 1) != 1 and not self._mtp_metadata_graph:
            # Verify and draft catch-up use the framework multi-token updater,
            # whose slot mappings include speculative ring entries.
            return default_factory(*args, **kwargs)
        tables = {}
        for reference in self._decode_attention_refs:
            attention = reference()
            if attention is None:
                raise RuntimeError(
                    "Decode Attention was released before metadata construction"
                )
            table = attention.freqs_cis
            tables[id(table)] = table
        if not tables:
            raise ValueError("Shared RoPE requires constructed Decode Attention layers")
        return PpuDecodeMetadataGraph(
            *args,
            fused_state_slots=True,
            mask_inactive=self._mask_inactive,
            shared_rope_tables=tuple(tables.values()),
            **kwargs,
        )
