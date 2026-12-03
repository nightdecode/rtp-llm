"""Load frozen SGLang kernels through RTP-owned, content-addressed JIT modules.

The source bundle retains its original FP4 Indexer directory for compatibility.
Model adapters select explicit symbols; this loader never imports SGLang Python.
On PPU hosts with native ``hgcc``, kernels compile directly with native HGGC
flags shared with ``ppu_jit_compiler`` and load via ``tvm_ffi.load_module``.
"""

import fcntl
import hashlib
import json
import os
import re
import subprocess
import uuid
from functools import lru_cache
from pathlib import Path
from threading import Lock

_build_lock = Lock()

_PPU_NVCC_WORKAROUND_FLAGS = (
    "-mllvm",
    "-ppu-patch-fence-ppu=false",
    "-mllvm",
    "-wno-loop-miss-transform",
    "-mllvm",
    "-ppu-simt-branch=false",
    "-mllvm",
    "-ppu-cg-to-kp1=true",
    "-mllvm",
    "-ppu-fix-uninit=true",
)


@lru_cache(maxsize=1)
def _source_bundle():
    root = Path(__file__).with_name("dsv4_ppu") / "fp4_indexer"
    manifest = json.loads((root / "source-manifest.json").read_text())
    digest = hashlib.sha256()
    for name, expected in sorted(manifest["sources"].items()):
        data = (root / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise RuntimeError(f"Modified frozen SGLang source: {name}")
        digest.update(name.encode())
        digest.update(data)
    return root, digest.hexdigest()[:16]


def _translate_hgcc_flags(extra_cuda_cflags):
    translated = []
    for flag in extra_cuda_cflags:
        if flag in ("-use_fast_math", "--use_fast_math"):
            translated.append("--use-fast-math")
        else:
            translated.append(flag)
    return tuple(translated)


def _should_use_hgcc(tvm_ffi_mod) -> bool:
    mode = os.environ.get("RTP_PPU_SGLANG_JIT_COMPILER", "auto").strip().lower()
    if mode == "nvcc":
        return False
    if mode == "hgcc":
        return True
    if mode != "auto":
        raise ValueError(
            f"Unsupported RTP_PPU_SGLANG_JIT_COMPILER={mode!r}; expected 'auto', 'hgcc', or 'nvcc'"
        )
    if not hasattr(tvm_ffi_mod, "load_module"):
        return False
    from rtp_llm.models_py.kernels.ppu.jit.ppu_jit_compiler import _resolve_compiler

    return Path(_resolve_compiler("hgcc")).is_file()


def _load_sglang_kernel_hgcc(
    name, header, symbol, arch, extra_cuda_cflags, root, source_digest, tvm_ffi_mod
):
    from tvm_ffi.libinfo import (
        find_dlpack_include_path,
        find_include_path,
        find_libtvm_ffi,
    )

    from rtp_llm.models_py.kernels.ppu.jit.ppu_jit_compiler import (
        _cache_root,
        _compiler_flags,
        _resolve_compiler,
        _sdk_root,
    )

    compiler_bin = _resolve_compiler("hgcc")
    sdk = _sdk_root()
    tvm_lib_dir = str(Path(find_libtvm_ffi()).resolve().parent)

    include_dirs = [str(root / "compat" / "hggc_shims")]
    for sdk_inc in (sdk / "targets" / "x86_64-linux" / "include", sdk / "include"):
        if sdk_inc.is_dir():
            include_dirs.append(str(sdk_inc))
    include_dirs.extend(
        [
            str(root / "compat"),
            str(root / "include"),
            str(find_include_path()),
            str(find_dlpack_include_path()),
        ]
    )

    extra_flags = [
        f"-DSGL_CUDA_ARCH={arch[0] * 100 + arch[1] * 10}",
        *_translate_hgcc_flags(extra_cuda_cflags),
        f"-L{tvm_lib_dir}",
        "-ltvm_ffi",
        f"--linker-options=-rpath,{tvm_lib_dir}",
    ]
    sdk_lib = sdk / "lib"
    if sdk_lib.is_dir():
        extra_flags.extend([f"-L{sdk_lib}", "-lhggc", "-lhggcrt1"])

    flags = _compiler_flags("hgcc", include_dirs, extra_flags)
    source = root / header
    cu_text = (
        f'#include "{source}"\n'
        f"TVM_FFI_DLL_EXPORT_TYPED_FUNC(forward, ({symbol}));\n"
    )
    signature = hashlib.sha256(
        json.dumps(
            ["sglang_hgcc_v1", compiler_bin, source_digest, header, symbol, list(flags)]
        ).encode("utf-8")
    ).hexdigest()[:16]

    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_") or "kernel"
    cache_root = _cache_root()
    kernel_dir = (
        cache_root
        / f"rtp_sg_hgcc_{safe_name}_{arch[0]}{arch[1]}_{source_digest}_{signature}"
    )
    so_path = kernel_dir / "kernel.so"

    if not so_path.is_file():
        cache_root.mkdir(parents=True, exist_ok=True)
        lock_path = cache_root / ".rtp_sglang_hgcc.lock"
        with _build_lock:
            fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT, 0o666)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                if not so_path.is_file():
                    kernel_dir.mkdir(parents=True, exist_ok=True)
                    unique_tag = f"{os.getpid()}.{uuid.uuid4().hex[:12]}"
                    src_path = kernel_dir / f"kernel.{unique_tag}.cu"
                    tmp_so = kernel_dir / f"kernel.{unique_tag}.so"
                    src_path.write_text(cu_text, encoding="utf-8")
                    env = os.environ.copy()
                    for var in ("CPATH", "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH"):
                        env.pop(var, None)
                    env["PPU_SDK"] = str(sdk)
                    env["PPU_HOME"] = str(sdk)
                    env["PPU_PATH"] = str(sdk)
                    cmd = [compiler_bin, str(src_path), "-o", str(tmp_so), *flags]
                    result = subprocess.run(
                        cmd,
                        cwd=str(kernel_dir),
                        env=env,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        check=False,
                    )
                    if result.returncode != 0 or not tmp_so.is_file():
                        raise RuntimeError(
                            f"SGLang HGGC JIT compilation failed for {name} (rc={result.returncode}):\n"
                            f"cmd: {' '.join(cmd)}\n{result.stdout}"
                        )
                    os.replace(str(tmp_so), str(so_path))
                    final_src = kernel_dir / "kernel.cu"
                    if not final_src.is_file():
                        os.replace(str(src_path), str(final_src))
                    else:
                        src_path.unlink(missing_ok=True)
            finally:
                os.close(fd)

    return tvm_ffi_mod.load_module(str(so_path), keep_module_alive=True)


@lru_cache(maxsize=None)
def load_sglang_kernel(name, header, symbol, arch, extra_cuda_cflags=()):
    """Build one explicit entry point. Warm it up before graph capture."""
    import tvm_ffi

    root, source_digest = _source_bundle()
    if _should_use_hgcc(tvm_ffi):
        return _load_sglang_kernel_hgcc(
            name, header, symbol, arch, extra_cuda_cflags, root, source_digest, tvm_ffi
        )

    from tvm_ffi.cpp import load_inline
    from rtp_llm.models_py.kernels.ppu.jit.ppu_jit_compiler import _resolve_compiler

    source = root / header
    flags = [
        f"-DSGL_CUDA_ARCH={arch[0] * 100 + arch[1] * 10}",
        "-std=c++20",
        "-O3",
        "--expt-relaxed-constexpr",
        *extra_cuda_cflags,
    ]
    if Path(_resolve_compiler("hgcc")).is_file():
        flags.extend(_PPU_NVCC_WORKAROUND_FLAGS)
    signature = hashlib.sha256(
        json.dumps([header, symbol, flags]).encode()
    ).hexdigest()[:12]
    # TVM FFI otherwise invokes nvidia-smi, which is absent on PPU hosts.
    with _build_lock:
        previous = os.environ.get("TVM_FFI_CUDA_ARCH_LIST")
        os.environ["TVM_FFI_CUDA_ARCH_LIST"] = f"{arch[0]}.{arch[1]}"
        try:
            return load_inline(
                f"rtp_sg_{name}_{arch[0]}{arch[1]}_{source_digest}_{signature}",
                cpp_sources=[],
                cuda_sources=[
                    f'#include "{source}"',
                    f"TVM_FFI_DLL_EXPORT_TYPED_FUNC(forward, ({symbol}));",
                ],
                extra_cflags=["-std=c++20", "-O3"],
                extra_cuda_cflags=flags,
                extra_include_paths=[str(root / "compat"), str(root / "include")],
            )
        finally:
            if previous is None:
                os.environ.pop("TVM_FFI_CUDA_ARCH_LIST", None)
            else:
                os.environ["TVM_FFI_CUDA_ARCH_LIST"] = previous
