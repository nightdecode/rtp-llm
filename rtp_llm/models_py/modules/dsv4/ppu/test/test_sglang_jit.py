"""PPU JIT must use the selected device without probing nvidia-smi."""

import os
import sys
import unittest
from types import ModuleType
from unittest.mock import patch

from rtp_llm.models_py.kernels.ppu.jit import sglang_jit


class SglangJitTest(unittest.TestCase):
    def test_architecture_and_environment_restoration(self):
        for previous in (None, "9.0"):
            for fail in (False, True):
                with self.subTest(previous=previous, fail=fail):
                    ffi = ModuleType("tvm_ffi")
                    cpp = ModuleType("tvm_ffi.cpp")
                    result = object()

                    def build(*args, **kwargs):
                        self.assertEqual(os.environ["TVM_FFI_CUDA_ARCH_LIST"], "8.9")
                        if fail:
                            raise RuntimeError("compile failed")
                        return result

                    cpp.load_inline = build
                    ffi.cpp = cpp
                    sglang_jit.load_sglang_kernel.cache_clear()
                    with patch.dict(sys.modules, {"tvm_ffi": ffi, "tvm_ffi.cpp": cpp}), patch.dict(os.environ):
                        if previous is None:
                            os.environ.pop("TVM_FFI_CUDA_ARCH_LIST", None)
                        else:
                            os.environ["TVM_FFI_CUDA_ARCH_LIST"] = previous
                        args = ("test", "test.cuh", "test", (8, 9))
                        if fail:
                            with self.assertRaisesRegex(RuntimeError, "compile failed"):
                                sglang_jit.load_sglang_kernel(*args)
                        else:
                            self.assertIs(sglang_jit.load_sglang_kernel(*args), result)
                        self.assertEqual(os.environ.get("TVM_FFI_CUDA_ARCH_LIST"), previous)
        sglang_jit.load_sglang_kernel.cache_clear()

    def test_hgcc_native_compilation_and_cache(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import MagicMock

        with tempfile.TemporaryDirectory() as td:
            fake_hgcc = Path(td) / "hgcc"
            fake_hgcc.write_text("#!/bin/sh\n", encoding="utf-8")
            fake_calls = []
            loaded_paths = []
            fake_mod = object()

            def fake_run(cmd, cwd, env, stdout, stderr, text, check):
                fake_calls.append((cmd, env))
                out_idx = cmd.index("-o") + 1
                Path(cmd[out_idx]).write_bytes(b"fake-hgcc-so")
                res = MagicMock()
                res.returncode = 0
                res.stdout = ""
                return res

            ffi = ModuleType("tvm_ffi")
            libinfo = ModuleType("tvm_ffi.libinfo")
            libinfo.find_include_path = lambda: "/opt/tvm_ffi/include"
            libinfo.find_dlpack_include_path = lambda: "/opt/tvm_ffi/dlpack"
            libinfo.find_libtvm_ffi = lambda: "/opt/tvm_ffi/lib/libtvm_ffi.so"

            def fake_load(path, keep_module_alive=True):
                loaded_paths.append((path, keep_module_alive))
                return fake_mod

            ffi.load_module = fake_load
            ffi.libinfo = libinfo
            sglang_jit.load_sglang_kernel.cache_clear()
            try:
                with (
                    patch.dict(
                        sys.modules,
                        {"tvm_ffi": ffi, "tvm_ffi.libinfo": libinfo},
                    ),
                    patch.dict(
                        os.environ,
                        {
                            "RTP_PPU_JIT_CACHE_DIR": td,
                            "RTP_PPU_HGCC": str(fake_hgcc),
                            "RTP_PPU_SGLANG_JIT_COMPILER": "auto",
                            "CPATH": "/should/be/removed",
                        },
                    ),
                    patch.object(sglang_jit.subprocess, "run", side_effect=fake_run),
                ):
                    mod = sglang_jit.load_sglang_kernel(
                        "fp4_c4",
                        "csrc/deepseek_v4/c4_v2.cuh",
                        "FlashCompress4Kernel<128,fp32_t,fp32_t,false>::run_prefill",
                        (8, 9),
                        ("-use_fast_math",),
                    )
                    self.assertIs(mod, fake_mod)
                    self.assertEqual(len(fake_calls), 1)
                    cmd, env = fake_calls[0]
                    self.assertEqual(cmd[0], str(fake_hgcc))
                    self.assertIn("-arch=ppu_15", cmd)
                    self.assertIn("-DUSE_HGGC", cmd)
                    self.assertIn("--use-fast-math", cmd)
                    self.assertNotIn("-use_fast_math", cmd)
                    self.assertIn("-Xllvm", cmd)
                    self.assertIn("-ppu-patch-fence-ppu=false", cmd)
                    self.assertIn("-ltvm_ffi", cmd)
                    self.assertNotIn("CPATH", env)
                    self.assertTrue(loaded_paths[0][1])
            finally:
                sglang_jit.load_sglang_kernel.cache_clear()


if __name__ == "__main__":
    unittest.main()
