"""Full-slot MXFP4 expert execution for PPU DeepEP low-latency payloads."""

import torch
from rtp_llm.models_py.kernels.ppu.jit.ppu_mxfp4_moe import silu_mul_masked_mxfp4


def full_slot_mxfp4_views(payload, scales):
    """Validate metadata without copying payloads or synchronizing counts."""
    if payload.ndim != 3 or scales.ndim != 3:
        raise ValueError("Grouped MXFP4 data and scales must have rank 3")
    e, m, packed_k = payload.shape
    if (
        e <= 0
        or m <= 0
        or packed_k <= 0
        or packed_k % 32
        or scales.shape != (e, m, packed_k // 32)
        or payload.dtype != torch.uint8
        or scales.dtype != torch.uint16
        or payload.device != scales.device
        or not payload.is_cuda
        or not payload.is_contiguous()
        or not scales.transpose(-1, -2).is_contiguous()
    ):
        raise ValueError(
            "Grouped MXFP4 requires packed uint8 and mn-major uint16 scales"
        )
    return payload, scales


def tensor_spans_overlap(a, b):
    """Conservative byte-span overlap, including holes in strided views."""
    if a.device != b.device or not a.numel() or not b.numel():
        return False

    def span(tensor):
        start = tensor.data_ptr()
        last = sum(
            (size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride())
        )
        return start, start + (last + 1) * tensor.element_size()

    a0, a1 = span(a)
    b0, b1 = span(b)
    return a0 < b1 and b0 < a1


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _sf_per_stage_size(block_mn: int, block_k: int) -> tuple[int, int]:
    bpp = 2
    smem_sf_k = _ceil_div(block_k, 32)
    base_smem_sf_size = block_mn * smem_sf_k * bpp
    if block_mn <= 64:
        return base_smem_sf_size, 0
    aiu_num_on_m = _ceil_div(block_mn, 64)
    sf_padding_size = 16 * aiu_num_on_m * bpp
    invalid_sf_element_size = 16 * bpp
    return base_smem_sf_size + sf_padding_size, invalid_sf_element_size


def _fp4_smem_config(
    num_stages: int,
    block_m: int,
    block_n: int,
    warp_m: int,
    warp_n: int,
    block_k: int = 128,
    bpp: int = 1,
) -> tuple[int, int, int]:
    del warp_m, warp_n
    swizzle_mode = 128
    block_n_padding = 0
    smem_size_d = block_m * (block_n + block_n_padding) * 2
    smem_size_a = num_stages * block_m * block_k * bpp
    smem_size_b = num_stages * block_n * block_k * bpp
    smem_sfa_per_stage, invalid_sfa = _sf_per_stage_size(block_m, block_k)
    smem_sfb_per_stage, invalid_sfb = _sf_per_stage_size(block_n, block_k)
    smem_size_sfa = num_stages * smem_sfa_per_stage * bpp - invalid_sfa
    smem_size_sfb = num_stages * smem_sfb_per_stage * bpp - invalid_sfb
    smem_size = max(
        smem_size_d, smem_size_a + smem_size_b + smem_size_sfa + smem_size_sfb
    )
    return smem_size, swizzle_mode, block_n_padding


def _decode_tile_configs(gemm_tile, experts, hidden, inter, expected_m):
    if gemm_tile not in ("auto", "n128"):
        raise ValueError("PPU MoE GEMM tile must be auto or n128")
    if gemm_tile == "auto" or (experts, hidden, inter) != (32, 4096, 2048) or expected_m > 16:
        return None
    import deep_gemm

    # A launch hint only: masked GEMMs still traverse every device-side count.
    return (deep_gemm.get_num_sms(), 32, 128, 128, 32, 64, 2,
            _fp4_smem_config(2, 32, 128, 32, 64, 128))


def mxfp4_experts_masked(
    expert_x, weight13, weight2, counts, *, expected_m, swiglu_limit=None, out=None,
    gemm_tile="auto",
):
    """Two masked GEMMs and fused SwiGLU; all valid rows retain full capacity.

    DeepEP owns counts in [0, M]. Their values remain on device and are passed
    unchanged to all three kernels. Inactive rows of the result are undefined.
    ``expected_m`` only guides launch geometry; skewed routes may exceed it.
    """
    import deep_gemm

    if not isinstance(expert_x, tuple) or len(expert_x) != 2:
        raise ValueError("Expert input must be a packed MXFP4 (data, scale) tuple")
    x, scale = full_slot_mxfp4_views(*expert_x)
    w13, s13 = full_slot_mxfp4_views(*weight13)
    w2, s2 = full_slot_mxfp4_views(*weight2)
    e, m, packed_d = x.shape
    d = packed_d * 2
    inter = w13.shape[1] // 2
    if (
        w13.shape != (e, 2 * inter, packed_d)
        or w2.shape != (e, d, inter // 2)
        or inter % 256
        or w13.device != x.device
        or w2.device != x.device
        or counts.shape != (e,)
        or counts.dtype != torch.int32
        or counts.device != x.device
        or not counts.is_contiguous()
    ):
        raise ValueError(
            "Masked MXFP4 expert weight/count geometry does not match input"
        )
    if not isinstance(expected_m, int) or expected_m <= 0:
        raise ValueError("expected_m must be a positive host integer")
    if out is None:
        out = torch.empty((e, m, d), dtype=torch.bfloat16, device=x.device)
    elif (
        out.shape != (e, m, d)
        or out.dtype != torch.bfloat16
        or out.device != x.device
        or not out.is_contiguous()
        or any(
            tensor_spans_overlap(out, t) for t in (x, scale, w13, s13, w2, s2, counts)
        )
    ):
        raise ValueError("Expert output must be a disjoint contiguous BF16 full slot")

    configs = _decode_tile_configs(gemm_tile, e, d, inter, expected_m)
    launch_kwargs = {"configs": configs} if configs is not None else {}
    gate_up = torch.empty((e, m, 2 * inter), dtype=torch.bfloat16, device=x.device)
    deep_gemm.m_grouped_gemm_fp4_fp4_bf16_nt_masked(
        (x, scale), (w13, s13), None, gate_up, counts, expected_m, **launch_kwargs
    )
    hidden = silu_mul_masked_mxfp4(gate_up, counts, swiglu_limit, expected_m)
    deep_gemm.m_grouped_gemm_fp4_fp4_bf16_nt_masked(
        hidden, (w2, s2), None, out, counts, expected_m, **launch_kwargs
    )
    return out
