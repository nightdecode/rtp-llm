"""Self-contained nvcc/hgcc JIT compiler for RTP-owned PPU .cuh kernels.

Decouples local PPU CUDA/HGCC headers (e.g., ``ppu_mhc_cuda.cuh`` and
``fused_permute.cuh``) from DeepGEMM 1.0.0's removed ``deep_gemm.jit`` package
while preserving cross-process build locking, content-addressed caching, and
zero-overhead ctypes launch compatible with CUDA Graph capture.
"""

from __future__ import annotations

import ctypes
import fcntl
import hashlib
import os
import re
import subprocess
import uuid
from pathlib import Path
from typing import Any, Mapping, Sequence, Tuple

import torch

_RUNTIME_CACHE: dict[tuple, "_PpuJitRuntime"] = {}

_TYPE_SPEC = {
    torch.float32: ("float*", ctypes.c_void_p, "tensor"),
    torch.bfloat16: ("__nv_bfloat16*", ctypes.c_void_p, "tensor"),
    torch.float16: ("__half*", ctypes.c_void_p, "tensor"),
    torch.float8_e4m3fn: ("void*", ctypes.c_void_p, "tensor"),
    torch.int8: ("int8_t*", ctypes.c_void_p, "tensor"),
    torch.uint8: ("uint8_t*", ctypes.c_void_p, "tensor"),
    torch.int32: ("int*", ctypes.c_void_p, "tensor"),
    torch.int64: ("int64_t*", ctypes.c_void_p, "tensor"),
    torch.cuda.Stream: ("cudaStream_t", ctypes.c_void_p, "stream"),
    int: ("int", ctypes.c_int, "int"),
    float: ("float", ctypes.c_float, "float"),
}


def _cache_root() -> Path:
    root = (
        os.environ.get("RTP_PPU_JIT_CACHE_DIR")
        or os.environ.get("DG_CACHE_DIR")
        or str(Path.home() / ".cache" / "rtp_ppu_jit")
    )
    return Path(root)


def _sdk_root() -> Path:
    return Path(
        os.environ.get("PPU_SDK")
        or os.environ.get("PPU_HOME")
        or "/usr/local/PPU_SDK"
    )


def _resolve_compiler(compiler: str) -> str:
    sdk = _sdk_root()
    if compiler == "nvcc":
        explicit = os.environ.get("RTP_PPU_NVCC")
        if explicit:
            return explicit
        candidates = (
            sdk / "CUDA_SDK" / "bin" / "nvcc",
            Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")) / "bin" / "nvcc",
        )
        for cand in candidates:
            if cand.is_file():
                return str(cand)
        return str(candidates[0])
    if compiler == "hgcc":
        explicit = (
            os.environ.get("DG_JIT_HGCC_COMPILER")
            or os.environ.get("DG_HGCC_COMPILER")
            or os.environ.get("RTP_PPU_HGCC")
        )
        if explicit:
            return explicit
        return str(sdk / "bin" / "hgcc")
    raise ValueError(f"Unsupported PPU JIT compiler {compiler!r}; expected 'nvcc' or 'hgcc'")


def _deep_gemm_include_dirs() -> Tuple[str, ...]:
    import deep_gemm

    base = Path(deep_gemm.__file__).resolve().parent / "include"
    dirs = []
    actlize = base / "actlize_v1.0.0"
    if actlize.is_dir():
        dirs.append(str(actlize))
    if base.is_dir():
        dirs.append(str(base))
    if not dirs:
        raise RuntimeError(f"deep_gemm include directory not found under {base}")
    return tuple(dirs)


def _format_template(template: str, keys: Mapping[str, Any]) -> str:
    rendered = template
    for key, value in keys.items():
        rendered = rendered.replace("{" + str(key) + "}", str(value))
    return rendered


def _generate_source(
    includes: Sequence[str],
    arg_defs: Sequence[Tuple[str, Any]],
    template: str,
    keys: Mapping[str, Any],
    *,
    compiler: str = "nvcc",
) -> str:
    arg_types = [t for _, t in arg_defs]
    if compiler == "hgcc":
        lines = ["#include <stdint.h>"]
        if torch.bfloat16 in arg_types:
            lines.append("#include <hggc_bf16.h>")
        if torch.float16 in arg_types:
            lines.append("#include <hggc_fp16.h>")
    else:
        lines = ["#include <cuda_runtime.h>", "#include <stdint.h>"]
        if torch.bfloat16 in arg_types:
            lines.append("#include <cuda_bf16.h>")
        if torch.float16 in arg_types:
            lines.append("#include <cuda_fp16.h>")
    for inc in includes:
        stripped = inc.strip()
        if not (stripped.startswith('"') or stripped.startswith("<")):
            stripped = f'"{stripped}"'
        lines.append(f"#include {stripped}")

    params = []
    for arg_name, arg_type in arg_defs:
        if arg_type not in _TYPE_SPEC:
            raise TypeError(f"Unsupported PPU JIT argument type {arg_type!r} for {arg_name!r}")
        cpp_type = _TYPE_SPEC[arg_type][0]
        if compiler == "hgcc":
            if arg_type is torch.cuda.Stream:
                cpp_type = "hggcStream_t"
            elif arg_type is torch.bfloat16:
                cpp_type = "__ppu_bfloat16*"
        params.append(f"{cpp_type} {arg_name}")

    body = _format_template(template, keys)
    lines.append("")
    lines.append(f'extern "C" int launch({", ".join(params)}) {{')
    lines.append("    int __return_code = 0;")
    for raw_line in body.splitlines():
        lines.append(f"    {raw_line}" if raw_line else "")
    if compiler == "hgcc":
        lines.append("    if (__return_code == 0) {")
        lines.append("        hggcError_t __launch_err = hggcGetLastError();")
        lines.append("        if (__launch_err != hggcSuccess) { __return_code = static_cast<int>(__launch_err); }")
        lines.append("    }")
    else:
        lines.append("    if (__return_code == 0) {")
        lines.append("        cudaError_t __launch_err = cudaGetLastError();")
        lines.append("        if (__launch_err != cudaSuccess) { __return_code = static_cast<int>(__launch_err); }")
        lines.append("    }")
    lines.append("    return __return_code;")
    lines.append("}")
    lines.append("")
    return "\n".join(lines)


def _compiler_flags(
    compiler: str,
    include_dirs: Sequence[str],
    extra_flags: Sequence[str],
) -> Tuple[str, ...]:
    flags = []
    if compiler == "nvcc":
        flags.extend(
            [
                "-shared",
                "-std=c++17",
                "-O3",
                "-DNDEBUG",
                "-gencode=arch=compute_89,code=sm_89",
                "--expt-relaxed-constexpr",
                "--expt-extended-lambda",
                "--diag-suppress=39,174,177,940",
                "--compiler-options=-fPIC,-O3,-Wno-deprecated-declarations,-Wno-abi",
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
            ]
        )
    elif compiler == "hgcc":
        flags.extend(
            [
                "-shared",
                "-x",
                "hg",
                "-arch=ppu_15",
                "-std=c++20",
                "-O3",
                "-dopt",
                "3",
                "-DNDEBUG",
                "-DUSE_HGGC",
                "-DUSE_CLANG",
                "-DUSE_ACWRAPPER",
                "--compiler-options=-fPIC,-O3,-Wno-deprecated-declarations,-Wno-abi",
                "-ftemplate-depth=8192",
                "--expt-relaxed-constexpr",
                "--expt-extended-lambda",
                "-Xllvm",
                "-ppu-patch-fence-ppu=false",
                "-Xllvm",
                "-wno-loop-miss-transform",
                "-Xllvm",
                "-ppu-cg-to-kp1=true",
                "-Xllvm",
                "-ppu-fix-uninit=true",
                "-Xllvm",
                "-ppu-simt-branch=false",
            ]
        )
    else:
        raise ValueError(f"Unsupported PPU JIT compiler {compiler!r}")
    for inc_dir in include_dirs:
        flags.append(f"-I{inc_dir}")
    flags.extend(extra_flags)
    return tuple(flags)


_LOCAL_INCLUDE_RE = re.compile(r'^\s*#\s*include\s+"([^"]+)"', re.MULTILINE)


def _hash_header_recursive(
    header_path: Path,
    include_dirs: Sequence[Path],
    visited: set[Path],
    hasher: "hashlib._Hash",
) -> None:
    try:
        resolved = header_path.resolve()
    except OSError:
        resolved = header_path
    if resolved in visited or not resolved.is_file():
        return
    visited.add(resolved)
    content = resolved.read_bytes()
    hasher.update(str(resolved).encode("utf-8"))
    hasher.update(b"\0")
    hasher.update(content)
    hasher.update(b"\0")
    text = content.decode("utf-8", errors="ignore")
    search_dirs = (resolved.parent, *include_dirs)
    for rel_inc in _LOCAL_INCLUDE_RE.findall(text):
        rel_path = Path(rel_inc)
        candidates = [rel_path] if rel_path.is_absolute() else [d / rel_path for d in search_dirs]
        for candidate in candidates:
            if candidate.is_file():
                _hash_header_recursive(candidate, include_dirs, visited, hasher)
                break


def _hash_build_inputs(
    compiler_bin: str,
    flags: Sequence[str],
    source: str,
    includes: Sequence[str],
    include_dirs: Sequence[str] = (),
) -> str:
    hasher = hashlib.sha256()
    hasher.update(b"rtp_ppu_jit_v2\0")
    hasher.update(compiler_bin.encode("utf-8"))
    hasher.update(b"\0")
    for flag in flags:
        hasher.update(flag.encode("utf-8"))
        hasher.update(b"\0")
    hasher.update(source.encode("utf-8"))
    hasher.update(b"\0")
    search_dirs = tuple(Path(d) for d in include_dirs)
    visited: set[Path] = set()
    for inc in includes:
        path_str = inc.strip().strip('"')
        inc_path = Path(path_str)
        if inc_path.is_file():
            _hash_header_recursive(inc_path, search_dirs, visited, hasher)
        else:
            for d in search_dirs:
                candidate = d / path_str
                if candidate.is_file():
                    _hash_header_recursive(candidate, search_dirs, visited, hasher)
                    break
    return hasher.hexdigest()


class _PpuJitRuntime:
    """Loaded shared-library launcher with pre-bound ctypes signature."""

    def __init__(self, name: str, so_path: Path, arg_defs: Sequence[Tuple[str, Any]]):
        self.name = name
        self.path = so_path.parent
        self.so_path = so_path
        self._lib = ctypes.CDLL(str(so_path))
        self._fn = self._lib.launch
        self._fn.argtypes = [_TYPE_SPEC[t][1] for _, t in arg_defs]
        self._fn.restype = ctypes.c_int
        self._kinds = tuple(_TYPE_SPEC[t][2] for _, t in arg_defs)

    def __call__(self, *args: Any) -> int:
        if len(args) != len(self._kinds):
            raise TypeError(
                f"{self.name} expects {len(self._kinds)} arguments, got {len(args)}"
            )
        c_args = []
        for value, kind in zip(args, self._kinds):
            if kind == "tensor":
                c_args.append(value.data_ptr())
            elif kind == "stream":
                c_args.append(value.cuda_stream)
            elif kind == "int":
                c_args.append(int(value))
            else:
                c_args.append(float(value))
        rc = self._fn(*c_args)
        if rc != 0:
            raise RuntimeError(f"PPU JIT kernel {self.name} returned error code {rc}")
        return rc


def compile_and_load(
    *,
    name: str,
    keys: Mapping[str, Any],
    includes: Sequence[str],
    arg_defs: Sequence[Tuple[str, Any]],
    template: str,
    compiler: str = "nvcc",
    include_deep_gemm_actlize: bool = False,
    extra_flags: Sequence[str] = (),
) -> _PpuJitRuntime:
    """Compile (or reuse cached) PPU kernel shared library and return a launcher."""
    normalized_keys = tuple(sorted((str(k), str(v)) for k, v in keys.items()))
    normalized_includes = tuple(includes)
    normalized_arg_defs = tuple(arg_defs)
    normalized_extra = tuple(extra_flags)
    mem_key = (
        name,
        compiler,
        bool(include_deep_gemm_actlize),
        normalized_keys,
        normalized_includes,
        normalized_arg_defs,
        normalized_extra,
    )
    cached = _RUNTIME_CACHE.get(mem_key)
    if cached is not None:
        return cached

    include_dirs: list[str] = []
    if include_deep_gemm_actlize:
        include_dirs.extend(_deep_gemm_include_dirs())
    compiler_bin = _resolve_compiler(compiler)
    flags = _compiler_flags(compiler, include_dirs, normalized_extra)
    source = _generate_source(
        normalized_includes, normalized_arg_defs, template, keys, compiler=compiler
    )
    digest = _hash_build_inputs(
        compiler_bin, flags, source, normalized_includes, include_dirs=include_dirs
    )

    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_") or "kernel"
    cache_root = _cache_root()
    kernel_dir = cache_root / f"{safe_name}.{digest[:16]}"
    so_path = kernel_dir / "kernel.so"

    if not so_path.is_file():
        cache_root.mkdir(parents=True, exist_ok=True)
        lock_path = cache_root / ".rtp_ppu_jit.lock"
        fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT, 0o666)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            if not so_path.is_file():
                kernel_dir.mkdir(parents=True, exist_ok=True)
                unique_tag = f"{os.getpid()}.{uuid.uuid4().hex[:12]}"
                src_path = kernel_dir / f"kernel.{unique_tag}.cu"
                tmp_so = kernel_dir / f"kernel.{unique_tag}.so"
                src_path.write_text(source, encoding="utf-8")
                cmd = [compiler_bin, str(src_path), "-o", str(tmp_so), *flags]
                result = subprocess.run(
                    cmd,
                    cwd=str(kernel_dir),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    check=False,
                )
                if result.returncode != 0 or not tmp_so.is_file():
                    raise RuntimeError(
                        f"PPU JIT compilation failed for {name} (rc={result.returncode}):\n"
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

    runtime = _PpuJitRuntime(name, so_path, normalized_arg_defs)
    _RUNTIME_CACHE[mem_key] = runtime
    return runtime
