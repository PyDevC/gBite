from .tensor import *
from .compute import *
from gBite.ir.func import IRFunction
from gBite.ir.module import IRModule

class IRVisitor:
    def visit(self, node) -> str:
        method_name = f"visit_{type(node).__name__}"
        visitor = getattr(self, method_name, self.generic_method)
        return visitor(node)

    def generic_method(self, node) -> str:
        raise ValueError(f"No visitor method possible for {type(node).__name__}.")

class Printer(IRVisitor):
    def __init__(self, ir_module: IRModule):
        self.main_func = ir_module.get_start_point()
        self.other_funcs = {name:func for name, func in ir_module.kernel_funcs.items() if name != "main"}

    def get_formatted(self, node) -> str:
        return self.visit(node)

    def _fmt_result(self, r):
        rs = r if isinstance(r, tuple) else (r,)
        return ", ".join(f"%{t.name}: {t.dtype}{list(t.shape)}" for t in rs)

    def print(self):
        for func in self.other_funcs.values():
            self.print_func(func)

        self.print_func(self.main_func)

    def print_func(self, func: IRFunction):
        # print function signature
        print(func.name, end="()")
        print("{")

        print("\tParams:")
        print()
        for params in func.params:
            print(f"\t{self.get_formatted(params)}")

        print()
        print("\tBody:")
        print()
        for op in func.body:
            print(f"\t{self._fmt_result(op.result)}", end=" = ")
            print(self.get_formatted(op))

        print(f"\treturn {self._fmt_result(func.body[-1].result)}")
        print("}")

class TensorIRPrinter(Printer):
    def name(self, t: TensorType) -> str:
        return f"%{t.name}"

    def type_str(self, t: TensorType) -> str:
        return f"{t.dtype}{t.shape}"

    def result_str(self, r) -> str:
        rs = r if isinstance(r, (tuple, list)) else (r,)
        return ", ".join(f"{self.name(t)}: {self.type_str(t)}" for t in rs)

    def operand(self, x) -> str:
        """Operands print as %name only. Types appear once, on the defining line."""
        if isinstance(x, TensorType):
            return self.name(x)
        if isinstance(x, TensorView):
            return f"{self.name(x.view_of)}_view"
        if isinstance(x, (list, tuple)):
            return "[" + ", ".join(self.operand(i) for i in x) + "]"
        return repr(x)

    def call(self, name: str, operands=(), **attrs) -> str:
        parts = [self.operand(o) for o in operands if o is not None]
        parts += [f"{k}={self.operand(v)}" for k, v in attrs.items() if v is not None]
        return f"{name}({', '.join(parts)})"

    def format_op(self, node) -> str:
        return f"{self.result_str(node.result)} = {self.visit(node)}"

    def get_TensorOp_name(self, op: TensorOp) -> str:
        return op.name.lower()

    def visit_TensorType(self, node: TensorType) -> str:
        return f"{self.name(node)}: {self.type_str(node)}"

    def visit_TensorView(self, node: TensorView) -> str:
        return f"{self.operand(node)}: {self.type_str(node.view_of)}"

    def visit_PointwiseOp(self, node: PointwiseOp) -> str:
        op = self.get_TensorOp_name(node.op)
        return self.call(f"tensor.{op}", [node.tensor, node.other])

    def visit_ShapeOp(self, node: ShapeOp) -> str:
        op = self.get_TensorOp_name(node.op)
        return self.call(
            f"tensor.{op}", [node.tensor],
            dim=node.dim, dims=node.dims, shape=node.shape_arg,
        )

    def visit_TensorIndexOp(self, node: TensorIndexOp) -> str:
        op = self.get_TensorOp_name(node.op)
        return self.call(f"tensor.{op}", [node.tensors])

    def visit_TensorReduceOp(self, node: TensorReduceOp) -> str:
        op = self.get_TensorOp_name(node.op)
        return self.call(
            f"tensor.{op}", [node.tensor],
            dim=node.dim, keepdim=node.keepdim, dtype=node.dtype,
            correction=getattr(node, "correction", None),
        )

    def visit_TensorSliceOp(self, node: TensorSliceOp) -> str:
        attrs = dict(zip(("dim", "start", "end", "step"), node.slice))
        return self.call("tensor.slice", [node.tensor], **attrs)

    def visit_TensorCloneOp(self, node: TensorCloneOp) -> str:
        return self.call("tensor.clone", [node.tensor])

    def visit_TensorConstructOp(self, node: TensorConstructOp) -> str:
        op = self.get_TensorOp_name(node.op)
        return self.call(f"tensor.{op}", [node.tensor_like])

    def visit_MatmulOp(self, node: MatmulOp) -> str:
        return self.call("tensor.matmul", [node.x_tensor, node.y_tensor])

class TensorComputeIRPrinter(TensorIRPrinter):
    def visit_SoftmaxOp(self, node: SoftmaxOp) -> str:
        return self.call("compute.softmax", [node.tensor], dims=node.dims)

    def visit_MatmulOp(self, node: MatmulOp) -> str:
        return self.call("compute.matmul", [node.x_tensor, node.y_tensor])

    def visit_BMatmulOp(self, node: BMatmulOp) -> str:
        return self.call("compute.bmatmul", [node.x_tensor, node.y_tensor])

    def visit_AddmmOp(self, node) -> str:
        return self.call("compute.addmm", [node.bias, node.tensor, node.weight])

    def visit_BatchNormOp(self, node: BatchNormOp) -> str:
        return self.call("compute.batchnorm", [node.tensor])

    def visit_LayerNormOp(self, node: LayerNormOp) -> str:
        return self.call("compute.layernorm", [node.tensor])

    def visit_LinearOp(self, node: LinearOp) -> str:
        return self.call("compute.linear", [node.tensor, node.weight])

    def visit_EmbeddingOp(self, node: EmbeddingOp) -> str:
        return self.call("compute.embedding", [node.tensor, node.weight])

    def visit_DropoutOp(self, node: DropoutOp) -> str:
        return self.call("compute.dropout", [node.tensor], p=node.p)
