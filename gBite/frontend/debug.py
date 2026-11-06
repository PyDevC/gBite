"""Debug facility to debug Traced Tensor + Compute IR from FxGraphLowering"""

from .graph import FxGraphLowering
from gBite.ir.printer import TensorComputeIRPrinter

def _fmt_result(r):
    rs = r if isinstance(r, tuple) else (r,)
    return ", ".join(f"%{t.name}: {t.dtype}{list(t.shape)}" for t in rs)

def print_tensor_compute_ir(lowering: FxGraphLowering):
    printer = TensorComputeIRPrinter(lowering)
    print("main() {")
    for inp in printer.inputs.values():
        print("\t", end="")
        printer.print(inp)

    for op in printer.operations:
        print(f"\t{_fmt_result(op.result)} = ", end="")
        printer.print(op)

    if lowering.unlowered:
        print("unlowered:")
        for target, nodes in lowering.unlowered.items():
            print(f"\t{target}: {len(nodes)} ({nodes[0]} .. {nodes[-1]})")

    print("}")
