from typing import Callable
from torch._dynamo import register_backend
import ctypes
import os
import shutil
import subprocess
import tempfile
import torch
import torch_mlir.fx as fx
from pathlib import Path
import gBite.gbite_runtime as runtime
from gBite.linker import find_mlir_runtime_lib
from gBite.runtime_shim import MAX_RANK, dtype_code, generate_shim_source


def _configure_rocblas_tensile_path() -> None:
    if os.environ.get("ROCBLAS_TENSILE_LIBPATH"):
        return

    candidates: list[Path] = []
    try:
        torch_lib = Path(torch.__file__).parent / "lib"
        candidates.append(torch_lib / "rocblas" / "library")
    except (AttributeError, TypeError):
        pass
    for env_var in ("ROCM_PATH", "ROCM_HOME"):
        if os.environ.get(env_var):
            candidates.append(Path(os.environ[env_var]) / "lib" / "rocblas" / "library")
    candidates.extend(sorted(Path("/opt").glob("rocm*/lib/rocblas/library"), reverse=True))

    for candidate in candidates:
        if candidate.is_dir():
            os.environ["ROCBLAS_TENSILE_LIBPATH"] = str(candidate)
            return


_configure_rocblas_tensile_path()


__all__ = [
    "bite_compile",
    "bite_compile_mlir",
]

@register_backend
def bite_compile(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor], **kwargs) -> Callable:
    from gBite.frontend import compile_trace

    compiled = compile_trace(gm, example_inputs, kwargs=kwargs)
    return gm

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


def _find_rocblas_lib_dir() -> Path:
    """Locate the directory containing librocblas.so."""
    search_roots: list[Path] = []
    for env_var in ("ROCM_PATH", "ROCM_HOME"):
        if os.environ.get(env_var):
            search_roots.append(Path(os.environ[env_var]))
    search_roots.extend(sorted(Path("/opt").glob("rocm*"), reverse=True))
    for entry in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep):
        if entry:
            search_roots.append(Path(entry))

    for root in search_roots:
        if not root.is_dir():
            continue
        for lib in root.rglob("librocblas.so"):
            return lib.parent

    raise FileNotFoundError(
        "Could not locate librocblas.so. Set ROCM_PATH to your ROCm "
        "installation (e.g. /opt/rocm-7.2.0)."
    )


def _link_shared_object(
    obj_bytes: bytes,
    so_path: str | Path,
    device: str,
    blas_backend: str = "rocblas",
    shim_source: str | None = None,
    func_name: str | None = None,
) -> Path:
    if device not in ("rocm", "cuda"):
        raise ValueError(f"Unsupported device: {device}")
    if blas_backend not in ("cblas", "rocblas"):
        raise ValueError(
            f"Unsupported BLAS backend: {blas_backend!r} "
            "(expected 'rocblas' or 'cblas')"
        )
    if device == "cuda" and blas_backend == "rocblas":
        raise ValueError("rocBLAS requires device='rocm'")

    so_path = Path(so_path).resolve()
    runtime_lib = find_mlir_runtime_lib(device)
    runtime_dir = runtime_lib.parent

    link_flags = [
        f"-L{runtime_dir}",
        f"-Wl,-rpath,{runtime_dir}",
        "-lmlir_rocm_runtime" if device == "rocm" else "-lmlir_cuda_runtime",
    ]
    if blas_backend == "rocblas":
        rocblas_dir = _find_rocblas_lib_dir()
        link_flags += [
            f"-L{rocblas_dir}",
            f"-Wl,-rpath,{rocblas_dir}",
            "-lrocblas",
        ]
    else:  # cblas
        link_flags += ["-l:libopenblas.so.0"]

    # The shim calls hipMalloc/hipMemcpy (or their CUDA equivalents) directly.
    if device == "rocm":
        _, hip_lib = _find_rocm_paths()
        link_flags += [
            f"-L{hip_lib}",
            f"-Wl,-rpath,{hip_lib}",
            "-lamdhip64",
        ]
    else:
        cuda_lib = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")) / "lib64"
        link_flags += [f"-L{cuda_lib}", f"-Wl,-rpath,{cuda_lib}", "-lcudart"]

    compiler = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not compiler:
        raise RuntimeError("No C compiler ('cc'/'gcc'/'clang') found in PATH.")

    with tempfile.TemporaryDirectory() as tmpdir:
        obj_path = Path(tmpdir) / "module.o"
        obj_path.write_bytes(obj_bytes)

        objects = [str(obj_path)]
        if shim_source:
            cxx = (
                shutil.which("c++")
                or shutil.which("g++")
                or shutil.which("clang++")
            )
            if not cxx:
                raise RuntimeError("No C++ compiler found for the runtime shim.")
            shim_cpp = Path(tmpdir) / f"gbite_shim_{func_name or 'model'}.cpp"
            shim_obj = Path(tmpdir) / "gbite_shim.o"
            shim_cpp.write_text(shim_source)
            device_flag = (
                "-DGBITE_CUDA_RUNTIME"
                if device == "cuda"
                else "-DGBITE_ROCM_RUNTIME"
            )
            compile_cmd = [
                cxx,
                "-x",
                "c++",
                "-std=c++17",
                "-fPIC",
                device_flag,
                "-c",
                str(shim_cpp),
                "-o",
                str(shim_obj),
            ]
            res = subprocess.run(compile_cmd, capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(
                    f"Failed to compile runtime shim:\n"
                    f"Command: {' '.join(compile_cmd)}\n"
                    f"Stderr:\n{res.stderr}"
                )
            objects.append(str(shim_obj))

        cmd = [
            compiler,
            "-shared",
            "-fPIC",
            "-Wl,-Bsymbolic",
            *objects,
            *link_flags,
            "-o",
            str(so_path),
        ]

        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(
                f"Failed to link {so_path}:\n"
                f"Command: {' '.join(cmd)}\n"
                f"Stderr:\n{res.stderr}"
            )

    return so_path


class GBiteTensor(ctypes.Structure):
    """Mirror of the `GBiteTensor` struct in the generated C++ shim."""

    _fields_ = [
        ("data", ctypes.c_void_p),
        ("sizes", ctypes.c_int64 * MAX_RANK),
        ("strides", ctypes.c_int64 * MAX_RANK),
        ("rank", ctypes.c_int32),
        ("dtype", ctypes.c_int32),
        ("element_size", ctypes.c_int32),
    ]


def _fill_tensor_desc(desc: GBiteTensor, tensor: torch.Tensor, dtype: str) -> None:
    """Populate one GBiteTensor descriptor from a contiguous CPU tensor."""
    if tensor.dim() > MAX_RANK:
        raise ValueError(f"tensor rank {tensor.dim()} exceeds shim limit {MAX_RANK}")
    desc.data = ctypes.c_void_p(tensor.data_ptr())
    desc.rank = tensor.dim()
    desc.dtype = dtype_code(dtype)
    desc.element_size = tensor.element_size()
    for d in range(MAX_RANK):
        desc.sizes[d] = tensor.shape[d] if d < tensor.dim() else 0
        # Inputs are made contiguous before this point, so these are the
        # row-major strides of the device buffer the shim allocates too.
        desc.strides[d] = tensor.stride(d) if d < tensor.dim() else 0


class CompiledModule:
    def __init__(
        self,
        so_path: str | Path,
        func_name: str = "bert_model",
        input_sig: list[tuple[int, str]] | None = None,
        output_sig: list[tuple[int, str]] | None = None,
        output_shapes: list[tuple[int, ...]] | None = None,
        output_dtypes: list[torch.dtype] | None = None,
    ):
        self.so_path = Path(so_path).resolve()
        self.lib = ctypes.CDLL(str(self.so_path))
        self.func_name = func_name
        self.input_sig = list(input_sig or [])
        self.output_sig = list(output_sig or [])
        self.output_shapes = list(output_shapes or [])
        self.output_dtypes = list(output_dtypes or [])

        self.fn = getattr(self.lib, f"gbite_run_{func_name}")
        self.fn.argtypes = [
            ctypes.POINTER(GBiteTensor),
            ctypes.c_int32,
            ctypes.POINTER(GBiteTensor),
            ctypes.c_int32,
        ]
        self.fn.restype = None

    def __call__(self, *tensors: torch.Tensor):
        if len(tensors) != len(self.input_sig):
            raise ValueError(
                f"expected {len(self.input_sig)} input tensor(s), got {len(tensors)}"
            )

        in_tensors = [t.detach().cpu().contiguous() for t in tensors]
        in_desc = (GBiteTensor * len(in_tensors))()
        for desc, tensor, (_, dtype) in zip(in_desc, in_tensors, self.input_sig):
            _fill_tensor_desc(desc, tensor, dtype)

        out_tensors = [
            torch.empty(shape, dtype=dtype)
            for shape, dtype in zip(self.output_shapes, self.output_dtypes)
        ]
        out_desc = (GBiteTensor * len(out_tensors))()
        for desc, tensor, (_, dtype) in zip(out_desc, out_tensors, self.output_sig):
            _fill_tensor_desc(desc, tensor, dtype)

        self.fn(in_desc, len(in_desc), out_desc, len(out_desc))
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        if len(out_tensors) == 1:
            return out_tensors[0]
        return tuple(out_tensors)


def bite_compile_mlir(
    model: torch.nn.Module,
    example_inputs: list[torch.Tensor],
    device: str = "rocm",
    chipset: str = "gfx1101",
    so_path: str | Path = "bert_model.so",
    blas_backend: str = "rocblas",
) -> CompiledModule:
    module = fx.export_and_import(
        model,
        *example_inputs,
        output_type=fx.OutputType.LINALG_ON_TENSORS,
        func_name=model._get_name(),
    )

    compiler = runtime.CompileToLLVM(module)
    compiler.lower_to_gpu(device, chipset, blas_backend)

    signatures = compiler.signature()
    if not signatures:
        raise RuntimeError("no tensor signature was captured from the model")
    func_name = model._get_name()
    sig = next((s for s in signatures if s[0] == func_name), signatures[0])
    func_name, input_sig, output_sig = sig
    input_sig = [tuple(s) for s in input_sig]
    output_sig = [tuple(s) for s in output_sig]

    cpu_inputs = [t.detach().cpu() for t in example_inputs]
    with torch.no_grad():
        example_outputs = model(*cpu_inputs)
    if not isinstance(example_outputs, (tuple, list)):
        example_outputs = (example_outputs,)
    output_shapes = [tuple(o.shape) for o in example_outputs]
    output_dtypes = [o.dtype for o in example_outputs]

    shim_source = generate_shim_source(func_name, input_sig, output_sig)

    obj_bytes = compiler.build_obj_code()
    linked_so = _link_shared_object(
        obj_bytes=obj_bytes,
        so_path=so_path,
        device=device,
        blas_backend=blas_backend,
        shim_source=shim_source,
        func_name=func_name,
    )

    return CompiledModule(
        linked_so,
        func_name=func_name,
        input_sig=input_sig,
        output_sig=output_sig,
        output_shapes=output_shapes,
        output_dtypes=output_dtypes,
    )
