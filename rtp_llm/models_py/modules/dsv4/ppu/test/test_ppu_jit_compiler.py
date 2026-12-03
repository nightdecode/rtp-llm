"""CPU unit tests for the self-contained PPU nvcc/hgcc JIT compiler."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import torch

from rtp_llm.models_py.kernels.ppu.jit import ppu_jit_compiler as jit


class PpuJitCompilerTest(unittest.TestCase):
    def tearDown(self):
        jit._RUNTIME_CACHE.clear()

    def test_generate_source_handles_types_and_templates(self):
        src = jit._generate_source(
            includes=('"/tmp/sample.cuh"',),
            arg_defs=(
                ("x", torch.bfloat16),
                ("q", torch.float8_e4m3fn),
                ("s", torch.float32),
                ("m", int),
                ("eps", float),
                ("stream", torch.cuda.Stream),
            ),
            template="constexpr bool FLAG = {FLAG};\n__return_code = 0;",
            keys={"FLAG": "true"},
        )
        self.assertIn("#include <cuda_runtime.h>", src)
        self.assertIn("#include <cuda_bf16.h>", src)
        self.assertIn('#include "/tmp/sample.cuh"', src)
        self.assertIn(
            'extern "C" int launch(__nv_bfloat16* x, void* q, float* s, int m, float eps, cudaStream_t stream)',
            src,
        )
        self.assertIn("constexpr bool FLAG = true;", src)

    def test_generate_source_hgcc_uses_hggc_stream_without_cuda_runtime(self):
        src = jit._generate_source(
            includes=('"/tmp/perm.cuh"',),
            arg_defs=(
                ("src_a", torch.float8_e4m3fn),
                ("src_sfa", torch.float32),
                ("dim0", int),
                ("stream", torch.cuda.Stream),
            ),
            template="__return_code = 0;",
            keys={},
            compiler="hgcc",
        )
        self.assertNotIn("cuda_runtime.h", src)
        self.assertNotIn("cuda_bf16.h", src)
        self.assertIn("void* src_a, float* src_sfa, int dim0, hggcStream_t stream", src)

    def test_generate_source_hgcc_uses_ppu_bfloat16_header_and_type(self):
        src = jit._generate_source(
            includes=('"/tmp/mhc.cuh"',),
            arg_defs=(
                ("routed", torch.bfloat16),
                ("post", torch.float32),
                ("stream", torch.cuda.Stream),
            ),
            template="__return_code = 0;",
            keys={},
            compiler="hgcc",
        )
        self.assertIn("#include <hggc_bf16.h>", src)
        self.assertNotIn("cuda_bf16.h", src)
        self.assertIn("__ppu_bfloat16* routed, float* post, hggcStream_t stream", src)

    def test_hash_invalidates_when_local_header_changes(self):
        with tempfile.TemporaryDirectory() as td:
            nested = Path(td) / "nested.cuh"
            nested.write_text("// nested v1\n", encoding="utf-8")
            hdr = Path(td) / "k.cuh"
            hdr.write_text('#include "nested.cuh"\n// v1\n', encoding="utf-8")
            h1 = jit._hash_build_inputs("nvcc", ("-O3",), "src", (f'"{hdr}"',))
            nested.write_text("// nested v2\n", encoding="utf-8")
            h_nested = jit._hash_build_inputs("nvcc", ("-O3",), "src", (f'"{hdr}"',))
            self.assertNotEqual(h1, h_nested)
            hdr.write_text('#include "nested.cuh"\n// v2\n', encoding="utf-8")
            h2 = jit._hash_build_inputs("nvcc", ("-O3",), "src", (f'"{hdr}"',))
            self.assertNotEqual(h_nested, h2)

    def test_generate_source_checks_launch_error(self):
        nvcc_src = jit._generate_source(
            includes=(), arg_defs=(), template="", keys={}, compiler="nvcc"
        )
        self.assertIn("cudaGetLastError()", nvcc_src)
        hgcc_src = jit._generate_source(
            includes=(), arg_defs=(), template="", keys={}, compiler="hgcc"
        )
        self.assertIn("hggcGetLastError()", hgcc_src)

    def test_compiler_flags_and_cache_reuse(self):
        with tempfile.TemporaryDirectory() as td:
            fake_cmd_calls = []

            def fake_run(cmd, cwd, stdout, stderr, text, check):
                fake_cmd_calls.append(cmd)
                out_idx = cmd.index("-o") + 1
                Path(cmd[out_idx]).write_bytes(b"fake-so")
                res = MagicMock()
                res.returncode = 0
                res.stdout = ""
                return res

            fake_lib = MagicMock()
            fake_lib.launch.return_value = 0

            with (
                patch.dict(os.environ, {"RTP_PPU_JIT_CACHE_DIR": td}),
                patch.object(jit.subprocess, "run", side_effect=fake_run),
                patch.object(jit.ctypes, "CDLL", return_value=fake_lib),
            ):
                rt1 = jit.compile_and_load(
                    name="unit_test_kernel",
                    keys={"K": "1"},
                    includes=(),
                    arg_defs=(("x", torch.float32), ("n", int)),
                    template="__return_code = 0;",
                    compiler="nvcc",
                )
                rt2 = jit.compile_and_load(
                    name="unit_test_kernel",
                    keys={"K": "1"},
                    includes=(),
                    arg_defs=(("x", torch.float32), ("n", int)),
                    template="__return_code = 0;",
                    compiler="nvcc",
                )
                self.assertIs(rt1, rt2)
                self.assertEqual(len(fake_cmd_calls), 1)
                self.assertIn("-shared", fake_cmd_calls[0])
                # Clearing memory cache should hit the on-disk .so without recompiling.
                jit._RUNTIME_CACHE.clear()
                rt3 = jit.compile_and_load(
                    name="unit_test_kernel",
                    keys={"K": "1"},
                    includes=(),
                    arg_defs=(("x", torch.float32), ("n", int)),
                    template="__return_code = 0;",
                    compiler="nvcc",
                )
                self.assertEqual(len(fake_cmd_calls), 1)
                t = torch.zeros(4, dtype=torch.float32)
                self.assertEqual(rt3(t, 4), 0)
                fake_lib.launch.assert_called_once_with(t.data_ptr(), 4)

    def test_hgcc_flags_include_actlize_and_ppu_arch(self):
        flags = jit._compiler_flags("hgcc", ("/opt/dg/include/actlize_v1.0.0",), ())
        self.assertIn("-x", flags)
        self.assertIn("hg", flags)
        self.assertIn("-arch=ppu_15", flags)
        self.assertIn("-DUSE_HGGC", flags)
        self.assertIn("-I/opt/dg/include/actlize_v1.0.0", flags)


if __name__ == "__main__":
    unittest.main()
