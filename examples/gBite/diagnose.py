"""Node-level numerical diagnosis for the gBite BERT harness.

Run on the same CUDA machine as ``run.py``::

    python examples/gBite/diagnose.py

The script compiles the model, then executes each compiled Tensor IR graph
node-by-node with eager PyTorch and compares every materialized workspace with
the buffer the compiled program produced.  The first mismatching node is the
earliest incorrect lowering, which is usually much more useful than the final
``max_abs_error``.

Workspace reuse is disabled for the diagnostic run so an earlier value is not
overwritten by a later kernel that reuses its storage.
"""

from __future__ import annotations

import sys
from typing import Any

import torch

from gBite import bite_compile
from gBite.frontend import compile_trace
from gBite.ir.interpret.tensor import TensorInterpreter
from gBite.runtime import compiled_programs
from gBite.runtime.wrapper import _eval_dim


def _make_model(vocab_size: int) -> Any:
    from bert_pytorch import BERT

    model = BERT(vocab_size)
    model.eval()
    return model


def _fresh_workspaces(
    specs: Any, bindings: Any, device: torch.device
) -> dict[str, torch.Tensor]:
    """Allocate every workspace separately (no lifetime-based reuse)."""

    result: dict[str, torch.Tensor] = {}
    for spec in specs:
        shape = tuple(_eval_dim(dim, bindings) for dim in spec.shape)
        result[spec.name] = torch.empty(
            shape, dtype=spec.dtype, device=device
        )
    return result


_SHAPE_MISMATCH_PRINTS = 0


def _compare(
    name: str,
    reference: torch.Tensor,
    actual: torch.Tensor,
    tolerance: float,
) -> tuple[float, bool]:
    global _SHAPE_MISMATCH_PRINTS
    if reference.shape != actual.shape:
        if _SHAPE_MISMATCH_PRINTS < 10:
            print(
                f"MISMATCH {name}: shape {tuple(actual.shape)} != "
                f"{tuple(reference.shape)}"
            )
            _SHAPE_MISMATCH_PRINTS += 1
        return float("inf"), False
    diff = (actual.float() - reference.float()).abs()
    max_abs = float(diff.max().item()) if diff.numel() else 0.0
    return max_abs, max_abs <= tolerance


class _RecordingFxInterpreter(torch.fx.Interpreter):
    """Run an FX graph eagerly and keep every node's output."""

    def __init__(self, module: Any) -> None:
        super().__init__(module)
        self.node_outputs: dict[str, Any] = {}

    def run_node(self, node: Any) -> Any:  # type: ignore[override]
        result = super().run_node(node)
        self.node_outputs[node.name] = result
        return result


def _structure(value: Any) -> Any:
    if isinstance(value, (tuple, list)):
        return type(value).__name__, [_structure(item) for item in value]
    return type(value).__name__


def _diagnose_frontend(program: Any, tolerance: float) -> int:
    """Compare the pre-decomposition Tensor IR against eager FX execution."""

    print()
    print("--- frontend: Tensor IR vs eager FX ---")
    if getattr(program, "fx_graph", None) is None:
        print("skip: no FX graph attached to the compiled program")
        return 0

    output_node = program.fx_graph.graph.output_node()
    print(f"fx output structure: {_structure(output_node.args)}")
    print(f"output treedef: {program.output_treedef!r}")

    raw_graph = compile_trace(
        program.fx_graph, program.last_inputs, strict=True
    )
    print(f"raw graph inputs={len(raw_graph.inputs)}")
    print(f"raw graph constants={len(raw_graph.constants)}")
    print(f"raw graph nodes={len(raw_graph.nodes)}")
    print(
        "raw graph output shapes:",
        [(value.name, tuple(value.shape)) for value in raw_graph.outputs],
    )
    if len(raw_graph.inputs) != len(program.last_inputs):
        print(
            "skip: raw graph inputs do not match the compiled inputs "
            f"({len(raw_graph.inputs)} != {len(program.last_inputs)})"
        )
        return 0

    constants = dict(program.constants)
    for name, value in raw_graph.constants.items():
        if name in constants:
            continue
        path = value.binding_path
        if path is not None and path in constants:
            constants[name] = constants[path]

    interpreter = TensorInterpreter(raw_graph, constants=constants)
    with torch.no_grad():
        interpreter.run(*program.last_inputs)

    fx_interpreter = _RecordingFxInterpreter(program.fx_graph)
    with torch.no_grad():
        fx_interpreter.run(*program.last_inputs)

    checked = 0
    mismatches: list[tuple[float, str, str]] = []
    for node in raw_graph.topological_sort():
        provenance = getattr(node, "provenance", None)
        fx_name = getattr(provenance, "name", None)
        if not fx_name:
            continue
        fx_result = fx_interpreter.node_outputs.get(fx_name)
        ir_result = interpreter.node_outputs.get(node.id)
        if fx_result is None or ir_result is None:
            continue
        ir_values = (
            ir_result if isinstance(ir_result, tuple) else (ir_result,)
        )
        indices = list(
            getattr(node, "output_indices", range(len(node.outputs)))
        )
        for slot, value in enumerate(node.outputs):
            if slot >= len(ir_values):
                continue
            ir_value = ir_values[slot]
            if not torch.is_tensor(ir_value):
                continue
            index = indices[slot] if slot < len(indices) else slot
            if isinstance(fx_result, (tuple, list)):
                if index >= len(fx_result):
                    continue
                eager_value = fx_result[index]
            else:
                if index != 0:
                    continue
                eager_value = fx_result
            if not torch.is_tensor(eager_value):
                continue
            checked += 1
            max_abs, ok = _compare(
                f"fx {fx_name}[{index}] -> {value.name}",
                eager_value,
                ir_value,
                tolerance,
            )
            if not ok:
                mismatches.append((max_abs, fx_name, value.name))

    print(f"checked {checked} frontend values")
    if not mismatches:
        print("all frontend values match eager FX within tolerance")
        return 0

    mismatches.sort(key=lambda item: item[0], reverse=True)
    print(f"{len(mismatches)} frontend mismatch(es); largest first:")
    for max_abs, fx_name, value_name in mismatches[:40]:
        print(f"  {max_abs:.6g}  fx {fx_name}  ->  {value_name}")
    return 1


def _diagnose_program(program: Any, tolerance: float) -> int:
    graph = program.graph
    print()
    print(f"--- program {getattr(program.manifest, 'source_name', None) or '<graph>'} ---")
    print(f"manifest inputs={len(program.manifest.inputs)}")
    print(f"manifest constants={len(program.manifest.constants)}")
    print(f"manifest outputs={len(program.manifest.outputs)}")
    print(
        "manifest output shapes:",
        [(spec.name, tuple(spec.shape)) for spec in program.manifest.outputs],
    )
    print(f"graph inputs={len(graph.inputs)}")
    print(f"graph constants={len(graph.constants)}")
    print(f"graph nodes={len(graph.nodes)}")
    print(f"last inputs={len(program.last_inputs)}")
    print(
        "graph input shapes:",
        [
            (value.name, tuple(value.shape))
            for value in graph.inputs[:4]
        ],
    )
    print(
        "graph output shapes:",
        [(value.name, tuple(value.shape)) for value in graph.outputs],
    )

    if len(program.last_inputs) != len(graph.inputs):
        print(
            "skip: compiled inputs do not match the Tensor IR graph inputs "
            f"({len(program.last_inputs)} != {len(graph.inputs)})"
        )
        return 0

    constants = dict(program.constants)
    for name, value in graph.constants.items():
        if name in constants:
            continue
        path = value.binding_path
        if path is not None and path in constants:
            constants[name] = constants[path]

    interpreter = TensorInterpreter(graph, constants=constants)
    with torch.no_grad():
        interpreter.run(*program.last_inputs)

    checked = 0
    mismatches: list[tuple[float, str, str]] = []
    for node in graph.topological_sort():
        node_result = interpreter.node_outputs.get(node.id)
        if node_result is None:
            continue
        if isinstance(node_result, tuple):
            pairs = list(zip(node.outputs, node_result))
        else:
            pairs = [(node.outputs[0], node_result)]
        for value, expected in pairs:
            if not torch.is_tensor(expected):
                continue
            actual = program.last_buffers.get(value.name)
            if actual is None:
                continue
            checked += 1
            max_abs, ok = _compare(
                f"{node.name}:{value.name}", expected, actual, tolerance
            )
            if not ok:
                mismatches.append((max_abs, node.name, value.name))

    print(f"checked {checked} materialized values")
    if not mismatches:
        print("all materialized node outputs match eager within tolerance")
        return 0

    mismatches.sort(key=lambda item: item[0], reverse=True)
    print(f"{len(mismatches)} mismatching value(s); largest first:")
    for max_abs, node_name, value_name in mismatches[:40]:
        print(f"  {max_abs:.6g}  {node_name}  ->  {value_name}")
    return 1


def main() -> int:
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        print("error: gBite Triton kernels need a CUDA device", file=sys.stderr)
        return 2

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

    programs = [
        program
        for program in compiled_programs()
        if getattr(program, "graph", None) is not None
    ]
    if not programs:
        print("error: no gBite program with an attached Tensor IR graph")
        return 2

    # Compare the *default* allocation path first (workspace reuse enabled).
    # That is what run.py and real callers execute; the fresh-workspace rerun
    # below is only for node-by-node inspection.
    reference = eager[0] if isinstance(eager, tuple) else eager
    result = compiled[0] if isinstance(compiled, tuple) else compiled
    tolerance = 1e-3
    print(
        f"eager shape={tuple(reference.shape)} "
        f"compiled shape={tuple(result.shape)}"
    )
    final_max, final_ok = _compare(
        "final output", reference, result, tolerance
    )
    print(f"final max_abs_error={final_max:.6g} ok={final_ok}")

    # Re-run with distinct workspace allocations so we can inspect every value.
    for program in programs:
        program._allocate_workspaces = _fresh_workspaces  # type: ignore[method-assign]
    with torch.no_grad():
        fresh = compiled_model(input_ids, segment_info)
    fresh_result = fresh[0] if isinstance(fresh, tuple) else fresh
    fresh_max, fresh_ok = _compare(
        "fresh-workspace output", reference, fresh_result, tolerance
    )
    print(f"fresh max_abs_error={fresh_max:.6g} ok={fresh_ok}")

    failures = 0 if final_ok else 1
    for program in programs:
        if not program.last_inputs:
            continue
        try:
            failures += _diagnose_frontend(program, tolerance)
        except Exception:  # pragma: no cover - diagnostic only
            import traceback

            traceback.print_exc()
            failures += 1
        try:
            failures += _diagnose_program(program, tolerance)
        except Exception:  # pragma: no cover - diagnostic only
            import traceback

            traceback.print_exc()
            failures += 1
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
