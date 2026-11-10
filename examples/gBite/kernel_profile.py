"""Per-kernel profile for the compiled BERT encoder.

The benchmark answers *how fast* gBite is; this script answers *where the time
goes*.  It compiles the same model as ``run.py``/``bench.py``, times every
launch site with CUDA events, and prints the slowest kernels together with the
schedule decisions that matter for tuning:

* whether the kernel is a ``tl.dot`` contraction or a generic block reduction;
* its launch grid, tile, block-K, warp/stage counts;
* the size of the generated Triton source.

Run it on the same CUDA/ROCm machine as the other harnesses::

    python examples/gBite/kernel_profile.py
    python examples/gBite/kernel_profile.py --top 40
    python examples/gBite/kernel_profile.py --dump-source <kernel-name>

Kernel names are printed by the summary, so a follow-up ``--dump-source`` is a
copy/paste away.
"""

from __future__ import annotations

import argparse
import sys
from typing import Any, Sequence

import torch

from gBite import bite_compile
from gBite.block.analysis import (
    collect_reductions,
    find_contraction,
    find_contractions,
    kernel_domain,
)
from gBite.ir.loop import BinaryOp, Index, Load, Program, Var
from gBite.ir.loop.printer import program_to_text
from gBite.runtime import compiled_programs


def _make_model(vocab_size: int) -> Any:
    try:
        from bert_pytorch import BERT
    except ImportError as exc:  # pragma: no cover - user environment
        raise SystemExit(
            "This profiler needs the `bert_pytorch` package. Install it in "
            "the environment that runs the benchmark."
        ) from exc

    model = BERT(vocab_size)
    model.eval()
    return model


def _lazy_kernels(program: Any) -> dict[str, Any]:
    return {lazy.manifest.name: lazy for lazy in program.kernels}


def _block_attrs(lazy: Any) -> dict[str, Any]:
    attrs = getattr(lazy.kernel, "attrs", {}) or {}
    block = attrs.get("block")
    return block if isinstance(block, dict) else {}


def _schedule_text(lazy: Any) -> str:
    block = _block_attrs(lazy)
    tile = block.get("tile")
    block_k = block.get("block_k")
    tile_text = "x".join(str(item) for item in tile) if tile else "-"
    if block_k is not None:
        tile_text = f"{tile_text} k={block_k}"
    return tile_text


def _source_kb(lazy: Any) -> float:
    source = getattr(lazy, "source", "") or ""
    return len(source) / 1024.0


def _domain_text(lazy: Any) -> str:
    block = _block_attrs(lazy)
    axes = block.get("domain") or ()
    names = [
        axis.get("name", "?") if isinstance(axis, dict) else str(axis)
        for axis in axes
    ]
    return ",".join(names) if names else "-"


def _reduction_text(lazy: Any) -> str:
    block = _block_attrs(lazy)
    plan = block.get("reduction") or {}
    specs = plan.get("specs") or ()
    parts = []
    for spec in specs:
        axes = ",".join(spec.get("axes") or ())
        parts.append(f"{spec.get('op', '?')}({axes})")
    if not parts:
        return "none"
    kind = plan.get("kind", "?")
    phase = plan.get("phase", "?")
    return f"{kind}/{phase} " + "; ".join(parts)


def _component_names(load: Load) -> list[str]:
    index = load.index
    if isinstance(index, Index):
        components = index.components
    elif isinstance(index, (tuple, list)):
        components = tuple(index)
    else:
        components = (index,)
    return [
        component.name if isinstance(component, Var) else type(component).__name__
        for component in components
    ]


def _operand_summary(reduce: Any) -> str:
    value = reduce.value
    if not isinstance(value, BinaryOp) or value.op != "mul":
        return f"value={type(value).__name__}"
    left, right = value.left, value.right
    if not isinstance(left, Load) or not isinstance(right, Load):
        return "operands are not direct loads"
    return (
        f"left[{','.join(_component_names(left))}] "
        f"right[{','.join(_component_names(right))}]"
    )


def _why_generic(loop_kernel: Any) -> str:
    if loop_kernel is None:
        return "-"
    reductions = collect_reductions(loop_kernel.body)
    domain = kernel_domain(loop_kernel)
    domain_text = ",".join(axis.name for axis in domain)
    contraction = find_contraction(loop_kernel)
    if contraction is not None:
        return (
            f"dot m={contraction.m_axis} n={contraction.n_axis} "
            f"k={contraction.k_axis} domain={domain_text}"
        )
    if not reductions:
        return f"no reduction domain={domain_text}"
    details = "; ".join(_operand_summary(reduce) for reduce in reductions)
    contractions = find_contractions(loop_kernel)
    if len(contractions) == 1:
        info = contractions[0]
        return (
            f"contraction m={info.m_axis} n={info.n_axis} "
            f"k={info.k_axis} domain={domain_text} "
            f"(M/N are not the trailing domain axes)"
        )
    if len(contractions) > 1:
        return (
            f"reductions={len(reductions)} contractions={len(contractions)} "
            f"domain={domain_text} {details}"
        )
    return (
        f"reductions={len(reductions)} domain={domain_text} {details}"
    )


def _kernel_rows(program: Any, timings: dict[str, float]) -> list[dict[str, Any]]:
    lazy_by_name = _lazy_kernels(program)
    loop_kernels = tuple(getattr(program, "loop_kernels", ()))
    rows: list[dict[str, Any]] = []
    for index, spec in enumerate(program.manifest.kernels):
        lazy = lazy_by_name.get(spec.name)
        attrs = getattr(lazy.kernel, "attrs", {}) if lazy is not None else {}
        loop_kernel = (
            loop_kernels[index] if index < len(loop_kernels) else None
        )
        rows.append(
            {
                "name": spec.name,
                "grid": tuple(spec.grid),
                "time_ms": float(timings.get(spec.name, 0.0)),
                "dot": bool(attrs.get("contraction")),
                "tile": _schedule_text(lazy) if lazy is not None else "-",
                "warps": spec.num_warps,
                "stages": spec.num_stages,
                "source_kb": _source_kb(lazy) if lazy is not None else 0.0,
                "domain": _domain_text(lazy) if lazy is not None else "-",
                "reduction": _reduction_text(lazy) if lazy is not None else "-",
                "why": _why_generic(loop_kernel),
                "lazy": lazy,
                "loop": loop_kernel,
            }
        )
    return rows


def _fmt_grid(grid: Sequence[Any]) -> str:
    return "x".join(str(item) for item in grid) if grid else "-"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vocab-size", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--top", type=int, default=25)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument(
        "--dump-source",
        metavar="KERNEL",
        default=None,
        help="print the generated Triton source for one kernel name",
    )
    parser.add_argument(
        "--dump-loop",
        metavar="KERNEL",
        default=None,
        help="print the Loop IR for one kernel name",
    )
    args = parser.parse_args(argv)

    if not torch.cuda.is_available():
        raise SystemExit("This profiler needs a CUDA device.")

    torch.manual_seed(0)
    torch.set_grad_enabled(False)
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

    before = len(compiled_programs())
    compiled = torch.compile(model, backend=bite_compile, dynamic=False)
    with torch.no_grad():
        compiled(*inputs)

    programs = list(compiled_programs()[before:])
    if not programs:
        raise SystemExit(
            "no gBite CompiledProgram was produced; the measured path silently "
            "fell back to eager"
        )

    all_rows: list[dict[str, Any]] = []
    for index, program in enumerate(programs):
        # Do not pass ``inputs`` here: the manifest also lists the model
        # parameters, and Dynamo supplies those when it calls the program.
        # ``profile()`` defaults to the exact inputs recorded by that call.
        timings = program.profile(
            warmup=args.warmup, iterations=args.iterations
        )
        rows = _kernel_rows(program, timings)
        for row in rows:
            if len(programs) > 1:
                row["name"] = f"[{index}] {row['name']}"
        all_rows.extend(rows)

    total_ms = sum(row["time_ms"] for row in all_rows)
    dot_ms = sum(row["time_ms"] for row in all_rows if row["dot"])
    dot_count = sum(1 for row in all_rows if row["dot"])
    generic_count = len(all_rows) - dot_count

    print(
        f"device={torch.cuda.get_device_name(0)} "
        f"batch={args.batch_size} seq={args.seq_len} "
        f"vocab={args.vocab_size}"
    )
    print(
        f"kernels={len(all_rows)} dot={dot_count} generic={generic_count} "
        f"total={total_ms:.3f} ms dot_total={dot_ms:.3f} ms"
    )
    print()

    header = (
        f"{'#':>3} {'kernel':<42} {'grid':>16} {'kind':>5} "
        f"{'tile':>18} {'w':>3} {'s':>3} {'srcKB':>7} {'ms':>8} {'%':>6}"
    )
    print(header)
    print("-" * len(header))
    ordered = sorted(all_rows, key=lambda row: row["time_ms"], reverse=True)
    for position, row in enumerate(ordered[: args.top], start=1):
        share = 100.0 * row["time_ms"] / total_ms if total_ms else 0.0
        print(
            f"{position:>3} {row['name'][:42]:<42} "
            f"{_fmt_grid(row['grid']):>16} "
            f"{'dot' if row['dot'] else 'gen':>5} "
            f"{row['tile']:>18} "
            f"{row['warps']:>3} {row['stages']:>3} "
            f"{row['source_kb']:>7.1f} "
            f"{row['time_ms']:>8.3f} {share:>5.1f}%"
        )
        print(
            f"      domain={row['domain']}  "
            f"reduce={row['reduction']}  why={row['why']}"
        )

    print()
    print("by kind:")
    for kind, predicate in (
        ("dot", lambda row: row["dot"]),
        ("generic", lambda row: not row["dot"]),
    ):
        rows = [row for row in all_rows if predicate(row)]
        elapsed = sum(row["time_ms"] for row in rows)
        share = 100.0 * elapsed / total_ms if total_ms else 0.0
        print(
            f"  {kind:<8} count={len(rows):>4} "
            f"time={elapsed:>9.3f} ms ({share:5.1f}%)"
        )

    if args.dump_source is not None:
        match = next(
            (row for row in all_rows if row["name"] == args.dump_source), None
        )
        if match is None or match["lazy"] is None:
            raise SystemExit(f"unknown kernel {args.dump_source!r}")
        print()
        print(f"# source for {args.dump_source}")
        print(match["lazy"].source)

    if args.dump_loop is not None:
        match = next(
            (row for row in all_rows if row["name"] == args.dump_loop), None
        )
        if match is None or match["loop"] is None:
            raise SystemExit(f"unknown kernel {args.dump_loop!r}")
        print()
        print(f"# loop IR for {args.dump_loop}")
        print(program_to_text(Program(body=list(match["loop"].body))))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
