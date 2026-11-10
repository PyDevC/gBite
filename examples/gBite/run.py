"""M12 end-to-end harness: compile and run a BERT encoder with gBite.

Run on a CUDA machine with ``bert_pytorch`` installed::

    python examples/gBite/run.py

The script builds a small BERT-family encoder in eval mode, runs eager as the
reference, compiles the model with ``torch.compile(model, backend=bite_compile)``,
and then:

* checks that the measured path is a gBite ``CompiledProgram`` and not a silent
  eager fallback;
* compares the compiled output against eager within a dtype-appropriate
  tolerance;
* prints the kernel count, per-kernel CUDA timings, and the frontend fallback
  report.
"""

from __future__ import annotations

import json
import sys
from typing import Any

import torch

from gBite import bite_compile, last_compiled_program


def _make_model(vocab_size: int) -> Any:
    try:
        from bert_pytorch import BERT
    except ImportError as exc:  # pragma: no cover - user environment
        raise SystemExit(
            "This harness needs the `bert_pytorch` package. Install it in the "
            "environment that runs the benchmark."
        ) from exc

    model = BERT(vocab_size)
    model.eval()
    return model


def _tolerance(dtype: torch.dtype) -> dict[str, float]:
    if dtype in (torch.float16, torch.bfloat16):
        return {"atol": 2e-2, "rtol": 2e-2}
    return {"atol": 1e-3, "rtol": 1e-3}


def main() -> int:
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        print(
            "warning: no CUDA device found; gBite kernels need Triton on a GPU",
            file=sys.stderr,
        )

    vocab_size = 1000
    batch_size = 1
    seq_len = 128
    model = _make_model(vocab_size).to(device)

    input_ids = torch.randint(
        0, vocab_size, (batch_size, seq_len), device=device
    )
    segment_info = torch.zeros(
        (batch_size, seq_len), dtype=torch.long, device=device
    )

    with torch.no_grad():
        eager = model(input_ids, segment_info)

    compiled_model = torch.compile(model, backend=bite_compile)
    with torch.no_grad():
        compiled = compiled_model(input_ids, segment_info)

    program = last_compiled_program()
    if program is None:
        raise SystemExit(
            "no gBite CompiledProgram was produced; the measured path silently "
            "fell back to eager"
        )

    reference = eager[0] if isinstance(eager, tuple) else eager
    result = compiled[0] if isinstance(compiled, tuple) else compiled
    tolerance = _tolerance(result.dtype)
    max_abs = (reference - result).abs().max().item()
    matches = torch.allclose(reference, result, **tolerance)

    timings = {}
    try:
        timings = program.profile()
    except Exception as exc:  # pragma: no cover - depends on the traced inputs
        print(
            f"warning: per-kernel profiling failed: {exc}",
            file=sys.stderr,
        )
    report = program.report(timings=timings)

    print(f"device={device} dtype={result.dtype}")
    print(f"max_abs_error={max_abs:.6g} tolerance={tolerance}")
    print(f"matches_eager={matches}")
    print("report=" + json.dumps(report, indent=2, default=str))

    if not matches:
        raise SystemExit("compiled output does not match eager within tolerance")
    if not report["fallback_empty"]:
        print(
            "warning: frontend fallback report is not empty: "
            f"{report['fallback']}",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
