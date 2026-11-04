from .tensor import *
from .compute import *

class IRVisitor:
    def visit(self, node) -> str:
        method_name = f"visit_{type(node).__name__}"
        visitor = getattr(self, method_name, self.generic_method)
        return visitor(node)

    def generic_method(self, node) -> str:
        raise ValueError(f"No visitor method possible for {type(node).__name__}.")

class Printer(IRVisitor):
    def __init__(self, ir_module):
        self.operations = ir_module.operations
        self.inputs = ir_module.graph_inputs

    def get_formatted(self, node) -> str:
        return self.visit(node)

class TensorIRPrinter(Printer):
    def __init__(self, ir_module):
        super().__init__(ir_module)
        self.ambigous_tensor_id = -1

    def tensor_name(self, tensor: TensorType):
        if tensor.name:
            return tensor.name

        self.ambigous_tensor_id += 1
        return "%amb_tensor" + str(self.ambigous_tensor_id)

    def visit_TensorType(self, node: TensorType) -> str:
        return f"{self.tensor_name(node)}: {node.dtype}{node.shape}"

    def visit_TensorView(self, node: TensorView) -> str:
        return f"{self.tensor_name(node.view_of)}_view: {node.view_of.dtype}{node.view_of.shape}"

    def get_TensorOp_name(self, op: TensorOp):
        return op.name.lower()

    def visit_PointwiseOp(self, node: PointwiseOp) -> str:
        op = self.get_TensorOp_name(node.op)
        tensor = self.visit_TensorType(node.tensor)
        other = self.visit_TensorType(node.other) if isinstance(node.other, TensorType) else node.other
        return f"tensor.{op}({tensor}, {other})"

    def visit_ShapeOp(self, node: ShapeOp) -> str:
        op = self.get_TensorOp_name(node.op)
        tensor = self.visit_TensorType(node.tensor) if isinstance(node.tensor, TensorType) else self.visit_TensorView(node.tensor)
        dims = [node.dim] if node.dim else node.dims
        shape = node.shape_arg
        return f"tensor.{op}({tensor}, dims={dims}, shape={shape})"

    def visit_TensorIndexOp(self, node: TensorIndexOp) -> str:
        op = self.get_TensorOp_name(node.op)
        if isinstance(node.tensors, (tuple, list)):
            tensors = []
            for tensor in node.tensors:
                if isinstance(tensor, TensorType):
                    tensors.append(self.visit_TensorType(tensor))
                elif isinstance(tensor, TensorView):
                    tensors.append(self.visit_TensorView(tensor))
                else:
                    raise ValueError(f"Value of type {type(tensor).__name__} cannot be indexed.")

            t_names = "[" + ", ".join([t for t in tensors]) + "]"
            return f"tensor.{op}({t_names})"

        else:
            tensor = node.tensors
            if isinstance(tensor, TensorType):
                t_name = self.visit_TensorType(tensor)
            elif isinstance(tensor, TensorView):
                t_name = self.visit_TensorView(tensor)
            else:
                raise ValueError(f"Value of type {type(tensor).__name__} cannot be indexed.")

            return f"tensor.{op}({t_name})"

    def visit_TensorReduceOp(self, node: TensorReduceOp) -> str:
        op = self.get_TensorOp_name(node.op)
        tensor = self.visit_TensorType(node.tensor)
        dim = node.dim
        dtype = node.dtype

        return f"tensor.{op}({tensor}, dim={dim}, dtype={dtype})"

    def visit_TensorSliceOp(self, node: TensorSliceOp) -> str:
        tensor = self.visit_TensorType(node.tensor)
        return f"tensor.slice({tensor}, {node.slice})"

    def visit_TensorCloneOp(self, node: TensorCloneOp) -> str:
        tensor = self.visit_TensorType(node.tensor)
        return f"tensor.clone({tensor})"

    def visit_TensorConstructOp(self, node: TensorConstructOp) -> str:
        op = self.get_TensorOp_name(node.op)
        tensor_like = self.visit_TensorType(node.tensor_like)

        return f"tensor.{op}({tensor_like})"

class TensorComputeIRPrinter(TensorIRPrinter):
    def __init__(self, ir_module):
        super().__init__(ir_module)

    def visit_SoftmaxOp(self, node: SoftmaxOp) -> str:
        tensor = self.visit_TensorType(node.tensor)
        return f"compute.softmax({tensor}, dims={node.dims})"

    def visit_MatmulOp(self, node: MatmulOp) -> str:
        x_tensor = self.visit_TensorType(node.x_tensor)
        y_tensor = self.visit_TensorType(node.y_tensor)
        return f"compute.matmul({x_tensor}, {y_tensor})"

    def visit_BatchNormOp(self, node: BatchNormOp) -> str:
        tensor = self.visit_TensorType(node.tensor)
        return f"compute.batchnorm({tensor})"

    def visit_LayerNormOp(self, node: LayerNormOp) -> str:
        tensor = self.visit_TensorType(node.tensor)
        return f"compute.layernorm({tensor})"

    def visit_BMatmulOp(self, node: BMatmulOp) -> str:
        x_tensor = self.visit_TensorType(node.x_tensor)
        y_tensor = self.visit_TensorType(node.y_tensor)
        return f"compute.bmatmul({x_tensor}, {y_tensor})"

    def visit_LinearOp(self, node: LinearOp) -> str:
        tensor = self.visit_TensorType(node.tensor)
        weight = self.visit_TensorType(node.weight)
        return f"compute.linear({tensor}, {weight})"

    def visit_EmbeddingOp(self, node: EmbeddingOp) -> str:
        tensor = self.visit_TensorType(node.tensor)
        weight = self.visit_TensorType(node.weight)
        return f"compute.embedding({tensor}, {weight})"

    def visit_DropoutOp(self, node: DropoutOp) -> str:
        tensor = self.visit_TensorType(node.tensor)
        return f"compute.dropout({tensor}, p={node.p})"
