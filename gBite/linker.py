import ctypes
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def find_mlir_runtime_lib(device: str) -> Path:
    """Locate libmlir_rocm_runtime.so or libmlir_cuda_runtime.so automatically."""
    lib_name = (
        "libmlir_rocm_runtime.so"
        if device == "rocm"
        else "libmlir_cuda_runtime.so"
    )

    # 1. Check standard environment paths (LD_LIBRARY_PATH, CONDA_PREFIX, VIRTUAL_ENV)
    search_dirs: list[Path] = []
    for env_var in ("LD_LIBRARY_PATH", "CONDA_PREFIX", "VIRTUAL_ENV"):
        val = os.environ.get(env_var)
        if val:
            for entry in val.split(os.pathsep):
                p = Path(entry)
                search_dirs.extend([p, p / "lib", p / "lib64"])

    # 2. Check installed Python packages (torch_mlir, mlir, gBite)
    for mod_name in ("torch_mlir", "mlir", "gBite"):
        try:
            mod = __import__(mod_name)
            candidate_roots: list[Path] = []

            if getattr(mod, "__file__", None):
                candidate_roots.append(Path(mod.__file__).resolve().parent)
            if getattr(mod, "__path__", None):
                candidate_roots.extend(Path(p).resolve() for p in mod.__path__)

            for mod_dir in candidate_roots:
                search_dirs.extend(
                    [
                        mod_dir,
                        mod_dir / "_mlir_libs",
                        mod_dir / "lib",
                        mod_dir.parent / "_mlir_libs",
                    ]
                )
        except ImportError:
            pass

    # 3. Check system library directories
    search_dirs.extend(
        [
            Path("/usr/local/lib"),
            Path("/usr/lib"),
            Path("/usr/lib/x86_64-linux-gnu"),
            Path("/opt/rocm/lib"),
            Path("/usr/local/cuda/lib64"),
        ]
    )

    for d in search_dirs:
        candidate = d / lib_name
        if candidate.is_file():
            return candidate.resolve()

    # 4. Fallback: search user's home/work directory (faster than scanning '/')
    for root in (Path.home(), Path("/opt")):
        if root.exists():
            for match in root.rglob(lib_name):
                if match.is_file():
                    return match.resolve()

    raise FileNotFoundError(
        f"Could not find {lib_name}. Set LD_LIBRARY_PATH to your LLVM/MLIR build lib directory."
    )


def build_shared_lib(
    obj_bytes: bytes,
    output_so: str | Path = "bert_model.so",
    device: str = "rocm",
) -> Path:
    """Link raw ELF object bytes into a shared library (.so) against MLIR's GPU runtime."""
    output_so = Path(output_so).resolve()
    runtime_lib = find_mlir_runtime_lib(device)
    runtime_dir = runtime_lib.parent
    runtime_flag = (
        "-lmlir_rocm_runtime" if device == "rocm" else "-lmlir_cuda_runtime"
    )

    compiler = shutil.which("gcc") or shutil.which("clang")
    if not compiler:
        raise RuntimeError("Neither 'gcc' nor 'clang' was found in PATH.")

    with tempfile.TemporaryDirectory() as tmpdir:
        obj_path = Path(tmpdir) / "module.o"
        obj_path.write_bytes(obj_bytes)

        cmd = [
            compiler,
            "-shared",
            "-fPIC",
            str(obj_path),
            f"-L{runtime_dir}",
            f"-Wl,-rpath,{runtime_dir}",
            runtime_flag,
            "-o",
            str(output_so),
        ]

        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(
                f"Failed to link {output_so}:\nCommand: {' '.join(cmd)}\nStderr:\n{res.stderr}"
            )

    return output_so
