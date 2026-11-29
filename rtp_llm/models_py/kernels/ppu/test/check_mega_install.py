"""Check independent ownership and both import orders without allocating on a PPU."""

import importlib.metadata as metadata
import os
import subprocess
import sys
from itertools import combinations, permutations


_REQUIRED_DEEP_GEMM_CALLABLES = (
    "m_grouped_gemm_fp8_nvfp4_bf16_nt_nopad",
    "m_grouped_gemm_fp8_fp4_bf16_nt_masked",
    "bf16_gemm_nt",
    "preprocess_weights_and_scales",
    "tf32_hc_prenorm_gemm",
    "fp8_fp4_mqa_logits",
    "fp8_fp4_paged_mqa_logits",
    "get_paged_mqa_logits_metadata",
    "fp8_einsum",
    "fp8_gemm_nt",
    "get_num_sms",
    "get_col_major_tma_aligned_tensor",
)

_REQUIRED_PREPROCESS_MODES = (
    "W4A8_MXFP4_MMA",
    "W4A8_NVFP4",
    "W4A8_NVFP4_FP8",
)


def check_install():
    packages = ("deep_gemm", "deep_gemm_mega")
    distributions = [metadata.distribution(name) for name in packages]
    for left, right in combinations(distributions, 2):
        overlap = {p.locate().resolve() for p in left.files or ()} & {
            p.locate().resolve() for p in right.files or ()
        }
        if overlap:
            raise RuntimeError(f"DeepGEMM packages own overlapping files: {overlap}")
    for order in permutations(packages):
        env = os.environ.copy()
        key = "RTP_PPU_MEGA_LUT_PATH"
        env.pop(key, None)
        if order[0] == "deep_gemm_mega":
            env[key] = "/custom/megamoe/lut"
        subprocess.run(
            [
                sys.executable,
                "-c",
                "\n".join(
                    [
                        "import torch",
                        f"import {order[0]}",
                        f"import {order[1]}",
                        "import deep_gemm",
                        "assert getattr(deep_gemm, '_C', None) is not None, 'deep_gemm must be the precompiled 1.1.0+ build'",
                        f"for name in {_REQUIRED_DEEP_GEMM_CALLABLES!r}:",
                        "    assert callable(getattr(deep_gemm, name, None)), f'deep_gemm missing callable {name}'",
                        f"for mode in {_REQUIRED_PREPROCESS_MODES!r}:",
                        "    assert hasattr(deep_gemm.PreprocessMode, mode), f'deep_gemm.PreprocessMode missing {mode}'",
                        "from pathlib import Path",
                        "import deep_gemm_mega",
                        "import ast, os",
                        "bundled = Path(deep_gemm_mega.__file__).parent / 'configs/dsv4_flash_bm64'",
                        f"assert os.environ[{key!r}] == "
                        + (repr(env[key]) if key in env else "str(bundled)"),
                        "from deep_gemm_mega import mega",
                        "native = deep_gemm_mega.deep_gemm_mega_cpp",
                        "assert mega._C is native",
                        "tree = ast.parse(Path(mega.__file__).read_text())",
                        "required = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == '_C'}",
                        "missing = sorted(name for name in required if not callable(getattr(native, name, None)))",
                        "assert not missing, f'MegaMoE native APIs missing from {native.__file__}: {missing}'",
                        "num_bytes, slice_buffers = native.get_symm_buffer_size_for_mega_moe(8, 256, 128, 6, 4096, 2048, 'fp4xfp4', 'swiglu', 0)",
                        "assert isinstance(num_bytes, int) and num_bytes > 0 and callable(slice_buffers)",
                        "print(f'Validated MegaMoE native APIs: {sorted(required)}; buffer_bytes={num_bytes}')",
                        "for name in ('get_symm_buffer_for_mega_moe', 'transform_weights_for_mega_moe', 'mega_moe_pre_dispatch', 'fp4_fp4_mega_moe'):",
                        "    assert callable(getattr(deep_gemm_mega, name))",
                        "assert (Path(deep_gemm_mega.__file__).parent / 'configs/dsv4_flash_bm64/ZW-M890P_fp4_megamoe.lut').is_file()",
                        "import ctypes",
                        "for kind, entries in (('sparse', ('create', 'begin', 'finish', 'destroy')), ('signal', ('create', 'exchange', 'destroy'))):",
                        "    library = ctypes.CDLL(str(Path(deep_gemm_mega.__file__).parent / 'lib' / f'lib{kind}_gin.so'))",
                        "    for entry in entries:",
                        "        assert getattr(library, f'{kind}_gin_{entry}') is not None",
                    ]
                ),
            ],
            env=env,
            check=True,
        )
    print(f"Independent DeepGEMM installations: {[d.version for d in distributions]}")


if __name__ == "__main__":
    check_install()
