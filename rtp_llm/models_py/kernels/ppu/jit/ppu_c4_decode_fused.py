"""Native HGGC parallel launcher for c4_decode_queries_store on ZW-M890P."""
import os
from pathlib import Path

import torch

_CUH_INCLUDE = ('"' + str(Path(__file__).with_name("ppu_c4_decode_fused.cuh")) + '"',)
_RT_CACHE = None
_M890P_CACHE = {}

_TEMPLATE = """
if (batch_size > 0 && num_queries > 0) {
    const int threads = num_queries * 32;
    ppu_c4_decode_fused::ppu_c4_decode_queries_store_kernel<<<batch_size, threads, 0, stream>>>(
        state, kv_input, ape, weight, freqs_cis,
        positions, requests, state_slots, kv_slots, block_table,
        kvcache, eps, batch_size, num_queries,
        block_stride, input_stride_q, input_stride_b,
        max_blocks, state_entries, state_tokens, int64_mask
    );
}
"""


def _is_m890p(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    val = _M890P_CACHE.get(idx)
    if val is None:
        val = torch.cuda.get_device_name(idx) == "ZW-M890P"
        _M890P_CACHE[idx] = val
    return val


def try_ppu_c4_decode_queries_store(
    state: torch.Tensor,
    projected: torch.Tensor,
    ape: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    freqs: torch.Tensor,
    positions: torch.Tensor,
    requests: torch.Tensor,
    state_slots: torch.Tensor,
    kv_slots: torch.Tensor,
    block_table: torch.Tensor,
    state_entries: int,
    state_tokens: int,
    cache: torch.Tensor,
    dtype_mask: int,
) -> bool:
    global _RT_CACHE
    if os.environ.get("DSV4_PPU_C4_DECODE_FUSED", "1") == "0":
        return False
    if not _is_m890p(state.device):
        return False
    width = int(projected.shape[0])
    batch = int(projected.shape[1])
    if width <= 0 or width > 8 or batch <= 0:
        return False
    if (
        projected.stride(2) != 1
        or state.dtype != torch.float32
        or projected.dtype != torch.float32
        or ape.dtype != torch.float32
        or weight.dtype != torch.float32
        or freqs.dtype != torch.float32
        or cache.dtype != torch.uint8
        or not state.is_contiguous()
        or not ape.is_contiguous()
        or not weight.is_contiguous()
        or not freqs.is_contiguous()
        or not cache.is_contiguous()
        or not positions.is_contiguous()
        or not requests.is_contiguous()
        or not state_slots.is_contiguous()
        or not kv_slots.is_contiguous()
        or block_table.stride(1) != 1
    ):
        return False
    if _RT_CACHE is None:
        if torch.cuda.is_current_stream_capturing():
            return False
        from rtp_llm.models_py.kernels.ppu.jit.ppu_jit_compiler import compile_and_load

        _RT_CACHE = compile_and_load(
            name="rtp_dsv4_c4_decode_queries_store_par_v2",
            keys={"V": "1"},
            includes=_CUH_INCLUDE,
            arg_defs=(
                ("state", torch.float32),
                ("kv_input", torch.float32),
                ("ape", torch.float32),
                ("weight", torch.float32),
                ("freqs_cis", torch.float32),
                ("positions", torch.uint8),
                ("requests", torch.uint8),
                ("state_slots", torch.uint8),
                ("kv_slots", torch.uint8),
                ("block_table", torch.uint8),
                ("kvcache", torch.uint8),
                ("eps", float),
                ("batch_size", int),
                ("num_queries", int),
                ("block_stride", int),
                ("input_stride_q", int),
                ("input_stride_b", int),
                ("max_blocks", int),
                ("state_entries", int),
                ("state_tokens", int),
                ("int64_mask", int),
                ("stream", torch.cuda.Stream),
            ),
            template=_TEMPLATE,
            compiler="hgcc",
        )
    stream = torch.cuda.current_stream(state.device)
    _RT_CACHE(
        state,
        projected,
        ape,
        weight,
        freqs,
        positions.view(torch.uint8),
        requests.view(torch.uint8),
        state_slots.view(torch.uint8),
        kv_slots.view(torch.uint8),
        block_table.view(torch.uint8),
        cache,
        float(eps),
        batch,
        width,
        int(block_table.stride(0)),
        int(projected.stride(0)),
        int(projected.stride(1)),
        int(block_table.shape[1]),
        int(state_entries),
        int(state_tokens),
        int(dtype_mask),
        stream,
    )
    return True
