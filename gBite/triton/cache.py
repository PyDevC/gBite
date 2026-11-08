"""Lazy Triton compilation and a content-addressed kernel cache.

The external ``triton`` package is imported only inside :meth:`LazyKernel.get`.
Importing :mod:`gBite.triton` must therefore work on machines where Triton is
not installed, which is what lets the front end and IR tests run anywhere.
"""

from __future__ import annotations

import hashlib
import linecache
from typing import Any, Iterable

import torch

from .codegen import _sanitize, generate_source
from .program import TritonKernel


class TritonCompileError(RuntimeError):
    """A Triton kernel failed to compile.

    The message always includes the kernel name and a stable Triton Blocked IR
    dump so a failure can be reproduced without the runtime environment.
    """

    def __init__(
        self,
        kernel: TritonKernel,
        message: str,
        cause: BaseException | None = None,
    ) -> None:
        self.kernel = kernel
        self.cause = cause
        self.dump = kernel.print()
        detail = f"{message}\nKernel: {kernel.name}\nTriton Blocked IR:\n{self.dump}"
        super().__init__(detail)


class LazyKernel:
    """One generated Triton kernel that compiles on first use."""

    def __init__(
        self,
        kernel: TritonKernel,
        *,
        source: str | None = None,
    ) -> None:
        self.kernel = kernel
        self.source = source if source is not None else generate_source(kernel)
        self._compiled: Any = None

    @property
    def manifest(self):
        return self.kernel.manifest

    @property
    def compiled(self) -> bool:
        return self._compiled is not None

    def get(self) -> Any:
        """Return the compiled Triton callable, compiling it if necessary."""

        if self._compiled is not None:
            return self._compiled

        try:
            import triton
            import triton.language as tl
        except Exception as exc:  # pragma: no cover - depends on environment
            raise TritonCompileError(
                self.kernel,
                "Triton is not available in this environment",
                exc,
            ) from exc

        namespace: dict[str, Any] = {
            "__name__": f"gBite_generated_{self.kernel.manifest.source_name}",
            "torch": torch,
            "triton": triton,
            "tl": tl,
        }
        try:
            # Triton's ``@jit`` decorator retrieves the decorated function's
            # source with ``inspect.getsourcelines``.  ``exec`` alone gives the
            # function a synthetic filename that ``inspect`` cannot read, so
            # register the source in ``linecache`` under that filename first.
            digest = hashlib.sha256(
                self.source.encode("utf-8")
            ).hexdigest()[:16]
            filename = f"<gBite:{_sanitize(self.kernel.name)}:{digest}>"
            linecache.cache[filename] = (
                len(self.source),
                None,
                self.source.splitlines(keepends=True),
                filename,
            )
            code = compile(self.source, filename, "exec")
            exec(code, namespace)
            source_name = _sanitize(
                self.kernel.manifest.source_name or self.kernel.name
            )
            function = namespace[source_name]
        except Exception as exc:
            raise TritonCompileError(
                self.kernel,
                f"Failed to compile Triton kernel: {exc}",
                exc,
            ) from exc

        self._compiled = function
        return function


class KernelCache:
    """A deterministic in-memory cache from IR content to :class:`LazyKernel`."""

    def __init__(self) -> None:
        self._entries: dict[str, LazyKernel] = {}

    @staticmethod
    def key(kernel: TritonKernel) -> str:
        payload = kernel.to_json()
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, kernel: TritonKernel) -> LazyKernel:
        key = self.key(kernel)
        entry = self._entries.get(key)
        if entry is None:
            entry = LazyKernel(kernel)
            self._entries[key] = entry
        return entry

    def compile(self, kernel: TritonKernel) -> Any:
        return self.get(kernel).get()

    def clear(self) -> None:
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)


def compile_kernel(
    kernel: TritonKernel,
    cache: KernelCache | None = None,
) -> Any:
    """Compile one kernel, optionally through a shared cache."""

    if cache is not None:
        return cache.compile(kernel)
    return LazyKernel(kernel).get()


def lazy_kernels(
    kernels: Iterable[TritonKernel],
    cache: KernelCache | None = None,
) -> tuple[LazyKernel, ...]:
    if cache is None:
        return tuple(LazyKernel(kernel) for kernel in kernels)
    return tuple(cache.get(kernel) for kernel in kernels)


__all__ = [
    "KernelCache",
    "LazyKernel",
    "TritonCompileError",
    "compile_kernel",
    "lazy_kernels",
]
