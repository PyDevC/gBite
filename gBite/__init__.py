from typing import Callable
from torch._dynamo import register_backend
import ctypes
import torch
import torch_mlir.fx as fx
import gBite.gbite_runtime as runtime
from gBite.linker import build_shared_lib


__all__ = [
    "bite_compile",
    "bite_compile_mlir",
]

@register_backend
def bite_compile(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor], **kwargs) -> Callable:
    from gBite.frontend import compile_trace

    compiled = compile_trace(gm, example_inputs, kwargs=kwargs)
    return gm

import ctypes
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
import torch


def _find_rocm_paths() -> tuple[Path, Path]:
    """Locate the directory containing hip/hip_runtime.h and libamdhip64.so."""
    search_roots = []
    if os.environ.get("ROCM_PATH"):
        search_roots.append(Path(os.environ["ROCM_PATH"]))
    if os.environ.get("ROCM_HOME"):
        search_roots.append(Path(os.environ["ROCM_HOME"]))
    search_roots.extend(sorted(Path("/opt").glob("rocm*"), reverse=True))

    hip_inc = None
    hip_lib = None

    for root in search_roots:
        if not root.exists():
            continue
        if not hip_inc:
            for header in root.rglob("hip/hip_runtime.h"):
                # Exclude clang openmp wrapper headers
                if "openmp_wrappers" not in str(header):
                    hip_inc = header.parent.parent
                    break
        if not hip_lib:
            for lib in root.rglob("libamdhip64.so"):
                hip_lib = lib.parent
                break
        if hip_inc and hip_lib:
            return hip_inc, hip_lib

    raise FileNotFoundError(
        "Could not locate hip/hip_runtime.h or libamdhip64.so under /opt/rocm*."
    )


def _link_shared_object(
    obj_bytes: bytes,
    so_path: str | Path,
    device: str,
    runner_cpp_path: str | Path | None = None,
) -> Path:
    """Compile runner.cpp and link it with the generated ELF object bytes into a .so."""
    so_path = Path(so_path).resolve()

    if runner_cpp_path is None:
        runner_cpp = Path(__file__).resolve().parent.parent / "runner.cpp"
    else:
        runner_cpp = Path(runner_cpp_path).resolve()

    if not runner_cpp.is_file():
        raise FileNotFoundError(f"Runtime shim not found at: {runner_cpp}")

    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        raise RuntimeError("Neither 'g++' nor 'clang++' was found in PATH.")

    with tempfile.TemporaryDirectory() as tmpdir:
        obj_path = Path(tmpdir) / "module.o"
        obj_path.write_bytes(obj_bytes)

        if device == "rocm":
            hip_inc, hip_lib = _find_rocm_paths()
            backend_flags = [
                "-DGBITE_ROCM_RUNTIME",
                "-D__HIP_PLATFORM_AMD__",
                f"-I{hip_inc}",
                f"-L{hip_lib}",
                f"-Wl,-rpath,{hip_lib}",
                "-lamdhip64",
            ]
        elif device == "cuda":
            cuda_home = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
            backend_flags = [
                "-DGBITE_CUDA_RUNTIME",
                f"-I{cuda_home / 'include'}",
                f"-L{cuda_home / 'lib64'}",
                f"-L{cuda_home / 'lib64/stubs'}",
                "-lcuda",
            ]
        else:
            raise ValueError(f"Unsupported device: {device}")

        cmd = [
            compiler,
            "-O3",
            "-shared",
            "-fPIC",
            "-Wl,-Bsymbolic",
            str(obj_path),
            str(runner_cpp),
            *backend_flags,
            "-o",
            str(so_path),
        ]

        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(
                f"Failed to compile and link {so_path}:\n"
                f"Command: {' '.join(cmd)}\n"
                f"Stderr:\n{res.stderr}"
            )

    return so_path


class CompiledModule:
    def __init__(self, so_path: str | Path, func_name: str = "bert_model"):
        self.so_path = Path(so_path).resolve()
        self.lib = ctypes.CDLL(str(self.so_path))
        self.fn = getattr(self.lib, f"_myrt_packed_{func_name}")
        self.fn.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self.fn.restype = None

    def __call__(self, *tensors: torch.Tensor):
        c_tensors = [t.contiguous() for t in tensors]
        ptr_array = (ctypes.c_void_p * len(c_tensors))(
            *[ctypes.c_void_p(t.data_ptr()) for t in c_tensors]
        )
        self.fn(ptr_array)
        if torch.cuda.is_available():
            torch.cuda.synchronize()


def bite_compile_mlir(
    model: torch.nn.Module,
    example_inputs: list[torch.Tensor],
    device: str = "rocm",
    chipset: str = "gfx1101",
    so_path: str | Path = "bert_model.so",
    runner_cpp_path: str | Path | None = None,
) -> CompiledModule:
    import torch_mlir.fx as fx
    import gBite.gbite_runtime as runtime

    module = fx.export_and_import(
        model,
        *example_inputs,
        output_type=fx.OutputType.LINALG_ON_TENSORS,
        func_name=model._get_name(),
    )

    compiler = runtime.CompileToLLVM(module)
    compiler.lower_to_gpu(device, chipset)

    obj_bytes = compiler.build_obj_code()
    linked_so = _link_shared_object(
        obj_bytes=obj_bytes,
        so_path=so_path,
        device=device,
        runner_cpp_path=runner_cpp_path,
    )

    return CompiledModule(linked_so, func_name=model._get_name())
