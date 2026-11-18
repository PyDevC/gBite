import functools
import hashlib
import os
from pathlib import Path

import torch

from torch_mlir import ir
from torch_mlir.dialects import torch as torch_d

CACHE_DIR = Path(os.environ.get("GBITE_CACHE_DIR", "~/.cache/gbite")).expanduser()
CACHE_VERSION = 1


def key(model: torch.nn.Module, example_inputs) -> str:
    h = hashlib.blake2b(digest_size=16)
    h.update(str(CACHE_VERSION).encode())
    h.update(torch.__version__.encode())
    h.update(repr(model).encode())
    for arg in example_inputs:
        if isinstance(arg, torch.Tensor):
            h.update(f"{tuple(arg.shape)} {tuple(arg.stride())} {arg.dtype}".encode())
        else:
            h.update(repr(arg).encode())
    return h.hexdigest()


def load(path: Path) -> ir.Module:
    context = ir.Context()
    torch_d.register_dialect(context)
    return ir.Module.parse(path.read_text(), context=context)


def memoize(fn):
    """Cache the MLIR module produced by fn(model, example_inputs) on disk."""

    @functools.wraps(fn)
    def wrapper(model, example_inputs):
        path = CACHE_DIR / f"{key(model, example_inputs)}.mlir"
        if path.exists():
            return load(path)

        module = fn(model, example_inputs)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(str(module))
        return module

    return wrapper
