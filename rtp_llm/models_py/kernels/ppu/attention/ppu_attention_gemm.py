"""Qualified M890P decode tiles for the DSV4 attention projections."""

from functools import lru_cache

# (groups, N, K) -> M -> (block M, block N, warp M, warp N, stages).
# Keep unmeasured shapes on the library's normal dispatch path.
# M = 36/48 are DSpARK verify blocks (6 rows for each of 6/8 requests), M = 40
# is DSpARK draft proposal (5 rows for 8 requests), and M = 56 covers 7x8/8x7
# verify blocks. One M890P card (cold-ring CUDA Graph), library default -> tile:
# wq_b (M = 36/40/48/56) 32.6/32.9/33.1/33.9 -> 26.9/27.2/27.5/28.3 us;
# wo_a (M = 36/40/48)    26.7/27.1/27.0      -> 25.8/26.1/26.2 us with (64, 256, 32, 64, 4);
# wo_b (M = 36/40/48/56) 34.0/34.2/33.9/34.0 -> 29.3/29.3/29.0/28.9 us with (32, 128, 32, 32, 6)
# (123.9 KB smem fits 2 CTAs/SM inside 256 KB TSM -> 64 CTAs in 1 wave).
_TILES = {
    (1, 32768, 1024): {
        8: (16, 128, 16, 32, 3),
        16: (32, 64, 16, 32, 4),
        24: (32, 64, 16, 32, 4),
        32: (32, 64, 16, 32, 4),
        36: (64, 64, 32, 32, 3),
        40: (64, 64, 32, 32, 3),
        48: (64, 64, 32, 32, 3),
        56: (64, 64, 32, 32, 3),
    },
    (8, 1024, 4096): {
        8: (16, 128, 16, 32, 4),
        16: (16, 128, 16, 32, 4),
        24: (32, 64, 16, 32, 4),
        32: (32, 64, 16, 32, 4),
        36: (64, 256, 32, 64, 4),
        40: (64, 256, 32, 64, 4),
        48: (64, 256, 32, 64, 4),
    },
    (1, 4096, 8192): {
        8: (16, 64, 16, 16, 4),
        16: (16, 64, 16, 16, 4),
        24: (16, 64, 16, 16, 4),
        32: (16, 64, 16, 16, 4),
        36: (32, 128, 32, 32, 6),
        40: (32, 128, 32, 32, 6),
        48: (32, 128, 32, 32, 6),
        56: (32, 128, 32, 32, 6),
    },
}

_LARGE_EP_TILES = {
    (1, 32768, 1024): {m: (16, 128, 16, 32, 3) for m in (2, 4, 6, 12)},
    (1, 4096, 8192): {m: (16, 64, 16, 16, 4) for m in (2, 4, 6, 12)},
}


@lru_cache(maxsize=None)
def _config(tile, k, sms):
    from deep_gemm.jit_kernels.gemm_fp8 import get_smem_config

    bm, bn, wm, wn, stages = tile
    return sms, bm, bn, 128, wm, wn, stages, get_smem_config(stages, k, bm, bn)


def decode_attention_gemm_config(
    m, n, k, *, groups=1, ep_size=None, tp_size=None, profile="auto"
):
    """Return None for unqualified geometry or a different SM allocation.

    ``ep_size`` / ``tp_size`` come from the model's parallelism config and
    ``profile`` from ``DSV4_PPU_DECODE_ATTN_PROFILE``; kernels never read the
    process environment for topology.
    """
    tile = _TILES.get((groups, n, k), {}).get(m)
    if tile is None and ep_size in (16, 32):
        tile = _LARGE_EP_TILES.get((groups, n, k), {}).get(m)
    if (
        tile is None
        and profile == "large_ep_full"
        and ep_size in (16, 32)
        and tp_size == 1
        and (groups, n, k) == (8, 1024, 4096)
        and (m in (2, 6, 12) or (m == 4 and ep_size == 16))
    ):
        tile = (16, 64, 16, 16, 4)
    if tile is None:
        return None
    from deep_gemm.jit_kernels.utils import get_num_sms

    sms = get_num_sms()
    if sms != 39:
        return None
    return _config(tile, k, sms)
