"""Compare eager, Inductor, and gBite on the M12 BERT encoder.

This mirrors ``examples/gBite/run.py``: the same ``bert_pytorch.BERT`` model,
the same static ``(batch, seq_len)`` inputs, and the same ``bite_compile``
backend.  It reports cold compile time, warm latency quantiles, peak GPU
memory, and (for gBite) the number of generated kernels.

Run it on the CUDA machine that runs ``run.py``::

    python examples/gBite/bench.py
    python examples/gBite/bench.py --inductor-modes default reduce-overhead
    python examples/gBite/bench.py --batch-size 2 --seq-len 256 --rep 200

Notes
-----
* gBite specializes on static shapes, so every backend uses ``dynamic=False``.
* ``max-autotune`` can take several minutes to compile; it is opt-in.
* ``reduce-overhead`` uses CUDA graphs and needs stable input addresses; the
  script reuses the same input tensors for every timed call.
* TF32 is disabled by default so the fp32 comparison is like-for-like.  Pass
  ``--allow-tf32`` to let Inductor use tensor cores.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Sequence

import torch

from gBite import bite_compile
from gBite.runtime import compiled_programs


@dataclass
class Row:
    """One benchmarked backend."""

    backend: str
    compile_ms: float = 0.0
    p20_ms: float = float("nan")
    p50_ms: float = float("nan")
    p80_ms: float = float("nan")
    peak_mb: float = float("nan")
    max_abs_error: float = float("nan")
    kernels: int | None = None
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _as_tensor(output: Any) -> torch.Tensor:
    if isinstance(output, (tuple, list)):
        return output[0]
    return output


def _synchronize() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _measure_events(
    fn: Callable[[], Any], warmup_ms: float, rep_ms: float
) -> tuple[float, float, float]:
    """Fallback timer used when ``triton.testing`` is unavailable."""

    fn()
    _synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    warmup_start = time.perf_counter()
    while (time.perf_counter() - warmup_start) * 1000.0 < warmup_ms:
        fn()
    _synchronize()

    samples: list[float] = []
    total = 0.0
    while total < rep_ms:
        start.record()
        fn()
        end.record()
        _synchronize()
        elapsed = float(start.elapsed_time(end))
        samples.append(elapsed)
        total += elapsed

    samples.sort()
    last = len(samples) - 1

    def quantile(fraction: float) -> float:
        return samples[min(last, max(0, int(round(fraction * last))))]

    return quantile(0.2), quantile(0.5), quantile(0.8)


def _measure(
    fn: Callable[[], Any], warmup_ms: float, rep_ms: float
) -> tuple[float, float, float]:
    """Return ``(p20, p50, p80)`` latency in milliseconds."""

    try:
        from triton.testing import do_bench
    except Exception:  # pragma: no cover - depends on the environment
        return _measure_events(fn, warmup_ms, rep_ms)

    values = do_bench(
        fn, warmup=warmup_ms, rep=rep_ms, quantiles=[0.2, 0.5, 0.8]
    )
    if isinstance(values, (list, tuple)):
        p20, p50, p80 = (float(value) for value in values)
        return p20, p50, p80
    value = float(values)
    return value, value, value


def _peak_memory(fn: Callable[[], Any]) -> float:
    """Peak allocated GPU memory in MiB for one call."""

    _synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    fn()
    _synchronize()
    return torch.cuda.max_memory_allocated() / (1024.0 ** 2)


def _cold_compile(
    build: Callable[[], Callable[..., Any]],
    inputs: tuple[torch.Tensor, ...],
) -> tuple[float, Callable[..., Any], Any]:
    """Build ``build()`` and time its first call (the real compile trigger)."""

    torch._dynamo.reset()
    compiled = build()
    _synchronize()
    start = time.perf_counter()
    output = compiled(*inputs)
    _synchronize()
    return (time.perf_counter() - start) * 1000.0, compiled, output


def _make_model(vocab_size: int) -> Any:
    try:
        from bert_pytorch import BERT
    except ImportError as exc:  # pragma: no cover - user environment
        raise SystemExit(
            "This benchmark needs the `bert_pytorch` package. Install it in "
            "the environment that runs the benchmark."
        ) from exc

    model = BERT(vocab_size)
    model.eval()
    return model


def _benchmark_backend(
    name: str,
    build: Callable[[], Callable[..., Any]],
    inputs: tuple[torch.Tensor, ...],
    reference: torch.Tensor,
    warmup_ms: float,
    rep_ms: float,
    kernels: int | None = None,
) -> Row:
    try:
        compile_ms, compiled, output = _cold_compile(build, inputs)
    except Exception as exc:  # keep the remaining backends running
        return Row(name, note=f"compile failed: {exc!r}")

    result = _as_tensor(output)
    max_abs = (reference - result).abs().max().item()
    fn = lambda: compiled(*inputs)
    try:
        p20, p50, p80 = _measure(fn, warmup_ms, rep_ms)
        peak = _peak_memory(fn)
    except Exception as exc:  # pragma: no cover - environment dependent
        return Row(
            name,
            compile_ms=compile_ms,
            max_abs_error=max_abs,
            kernels=kernels,
            note=f"measure failed: {exc!r}",
        )
    return Row(
        name,
        compile_ms=compile_ms,
        p20_ms=p20,
        p50_ms=p50,
        p80_ms=p80,
        peak_mb=peak,
        max_abs_error=max_abs,
        kernels=kernels,
    )


def _fmt(value: float, width: int = 8) -> str:
    if value != value:  # NaN
        return "-".rjust(width)
    return f"{value:.3f}".rjust(width)


def _print_table(rows: Sequence[Row], eager_p50: float | None) -> None:
    header = (
        f"{'backend':<24} {'compile ms':>11} {'p20 ms':>8} {'p50 ms':>8} "
        f"{'p80 ms':>8} {'speedup':>8} {'peak MB':>8} {'max abs':>10} "
        f"{'kernels':>8}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        speedup = "-"
        if eager_p50 and row.p50_ms == row.p50_ms and row.p50_ms > 0:
            speedup = f"{eager_p50 / row.p50_ms:.2f}x"
        kernels = "-" if row.kernels is None else str(row.kernels)
        print(
            f"{row.backend:<24} "
            f"{_fmt(row.compile_ms, 11)} "
            f"{_fmt(row.p20_ms)} "
            f"{_fmt(row.p50_ms)} "
            f"{_fmt(row.p80_ms)} "
            f"{speedup:>8} "
            f"{_fmt(row.peak_mb)} "
            f"{_fmt(row.max_abs_error, 10)} "
            f"{kernels:>8}"
        )
        if row.note:
            print(f"  note: {row.note}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vocab-size", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument(
        "--warmup", type=float, default=25.0, help="warmup time in ms"
    )
    parser.add_argument(
        "--rep", type=float, default=100.0, help="measurement time in ms"
    )
    parser.add_argument(
        "--inductor-modes",
        nargs="+",
        default=["default", "reduce-overhead"],
        help="torch.compile modes to benchmark for Inductor",
    )
    parser.add_argument(
        "--skip-inductor", action="store_true", help="do not run Inductor"
    )
    parser.add_argument(
        "--skip-gbite", action="store_true", help="do not run gBite"
    )
    parser.add_argument(
        "--allow-tf32",
        action="store_true",
        help="let Inductor use TF32 (off by default for an fp32 comparison)",
    )
    parser.add_argument(
        "--json", action="store_true", help="also print machine-readable rows"
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    if not torch.cuda.is_available():
        raise SystemExit("This benchmark needs a CUDA device.")

    torch.manual_seed(args.seed)
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = bool(args.allow_tf32)
    torch.backends.cudnn.allow_tf32 = bool(args.allow_tf32)

    device = torch.device("cuda")
    model = _make_model(args.vocab_size).to(device)
    input_ids = torch.randint(
        0,
        args.vocab_size,
        (args.batch_size, args.seq_len),
        device=device,
    )
    segment_info = torch.zeros(
        (args.batch_size, args.seq_len), dtype=torch.long, device=device
    )
    inputs = (input_ids, segment_info)

    reference = _as_tensor(model(*inputs))
    rows: list[Row] = []

    # -- eager ----------------------------------------------------------
    eager_fn = lambda: model(*inputs)
    for _ in range(3):
        eager_fn()
    _synchronize()
    eager_p20, eager_p50, eager_p80 = _measure(
        eager_fn, args.warmup, args.rep
    )
    rows.append(
        Row(
            "eager",
            compile_ms=0.0,
            p20_ms=eager_p20,
            p50_ms=eager_p50,
            p80_ms=eager_p80,
            peak_mb=_peak_memory(eager_fn),
            max_abs_error=0.0,
        )
    )

    # -- Inductor -------------------------------------------------------
    if not args.skip_inductor:
        for mode in args.inductor_modes:
            rows.append(
                _benchmark_backend(
                    f"inductor:{mode}",
                    lambda mode=mode: torch.compile(
                        model,
                        backend="inductor",
                        mode=mode,
                        dynamic=False,
                    ),
                    inputs,
                    reference,
                    args.warmup,
                    args.rep,
                )
            )

    # -- gBite ----------------------------------------------------------
    if not args.skip_gbite:
        before = len(compiled_programs())
        build = lambda: torch.compile(
            model, backend=bite_compile, dynamic=False
        )
        try:
            compile_ms, compiled, output = _cold_compile(build, inputs)
            result = _as_tensor(output)
            max_abs = (reference - result).abs().max().item()
            programs = compiled_programs()[before:]
            reports = [program.report() for program in programs]
            kernels = (
                sum(report["kernel_count"] for report in reports)
                if reports
                else None
            )
            fallback = [
                report["fallback"]
                for report in reports
                if not report["fallback_empty"]
            ]
            fn = lambda: compiled(*inputs)
            p20, p50, p80 = _measure(fn, args.warmup, args.rep)
            peak = _peak_memory(fn)
            note = ""
            if fallback:
                note = f"non-empty fallback report: {fallback}"
            rows.append(
                Row(
                    "gbite",
                    compile_ms=compile_ms,
                    p20_ms=p20,
                    p50_ms=p50,
                    p80_ms=p80,
                    peak_mb=peak,
                    max_abs_error=max_abs,
                    kernels=kernels,
                    note=note,
                )
            )
        except Exception as exc:  # pragma: no cover - environment dependent
            rows.append(Row("gbite", note=f"failed: {exc!r}"))

    print(
        f"device={torch.cuda.get_device_name(0)} "
        f"batch={args.batch_size} seq={args.seq_len} "
        f"vocab={args.vocab_size} tf32={args.allow_tf32}"
    )
    _print_table(rows, eager_p50)
    if args.json:
        print(json.dumps([row.to_dict() for row in rows], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
