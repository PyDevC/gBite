from gBite.ir.builder import IRBuilder
from gBite.ir.compute.compute import BMatmulOp, BatchNormOp, EmbeddingOp, SoftmaxOp, LinearOp, AddmmOp
from gBite.ir.func import IRFunction
from gBite.ir.tensor import PointwiseOp, TensorOp, TensorReduceOp, TensorType, TensorIndexOp, ShapeOp, MatmulOp

def key_of(op):
    return (type(op), getattr(op, "op", None))

def remap_operands(op, sub):
    for k, v in vars(op).items():
        if k == "result":
            continue
        if isinstance(v, TensorType) and v in sub:
            setattr(op, k, sub[v])
        elif isinstance(v, (list, tuple)) and any(isinstance(e, TensorType) for e in v):
            setattr(op, k, type(v)(sub.get(e, e) if isinstance(e, TensorType) else e for e in v))

class DecomposePass:
    def __init__(self, rules):
        self.rules = rules

    def run(self, func):
        out, sub = [], {}
        for op in func.body:
            remap_operands(op, sub)
            rule = self.rules.get(key_of(op)) or self.rules.get((type(op), None))
            if rule is None:
                out.append(op)
                continue
            new = rule(IRBuilder(out, op.result.name), op)
            assert new.shape == op.result.shape and new.dtype == op.result.dtype, \
                f"{op.result.name}: {new.shape}/{new.dtype} != {op.result.shape}/{op.result.dtype}"
            sub[op.result] = new
        return IRFunction(func.name, func.params, out)

rules = {}

def decompose_rule(op_cls, enum=None):
    def wrapper(fn):
        rules[(op_cls, enum)] = fn
        return fn
    return wrapper

def norm_dims(dim, rank):
    if dim is None: return list(range(rank))
    dims = [dim] if isinstance(dim, int) else list(dim)
    return sorted(d % rank for d in dims)

def reduce_shape(shape, dim, keepdim):
    dims = norm_dims(dim, len(shape))
    return [1 if i in dims else s for i, s in enumerate(shape)] if keepdim \
        else [s for i, s in enumerate(shape) if i not in dims]

@decompose_rule(SoftmaxOp)
def softmax_rule(b: IRBuilder, op: SoftmaxOp):
    x = op.tensor
    dims = op.dims
    r_shape = reduce_shape(x.shape, dims, True)
    reduce_max = b.emit(TensorReduceOp(TensorOp.Max, x, dims, True), r_shape, x.dtype) # max
    sub = b.emit(PointwiseOp(TensorOp.Sub, x, reduce_max), x.shape, x.dtype)
    e = b.emit(PointwiseOp(TensorOp.Exp, sub), x.shape, x.dtype) # exp(x - max(x))
    denominator = b.emit(TensorReduceOp(TensorOp.Sub, e, dims, True), r_shape, x.dtype) # sum(exp(x - max(x)))
    return b.emit(PointwiseOp(TensorOp.Div, e, denominator), x.shape, x.dtype) # softmax complete formula

@decompose_rule(EmbeddingOp)
def embedding_rule(b: IRBuilder, op: EmbeddingOp):
    idx = op.tensor
    weight = op.weight
    shape = list(idx.shape) + list(weight.shape[1:])
    return b.emit(TensorIndexOp(TensorOp.Gather, [weight, idx]), shape, weight.dtype)

@decompose_rule(LinearOp)
def linear_rule(b: IRBuilder, op: LinearOp):
    tensor = op.tensor
    weight = op.weight
    shape = weight.shape
    shape[0], shape[1] = shape[1], shape[0]
    weight_T = b.emit(ShapeOp(TensorOp.Transpose, weight, dims=(0, 1)), shape, weight.dtype)
    return b.emit(MatmulOp(tensor, weight_T), (tensor.shape[0], weight_T.shape[1]), tensor.dtype)

@decompose_rule(AddmmOp)
def addmm_rule(b: IRBuilder, op: AddmmOp):
    tensor = op.tensor
    weight = op.weight
    mm = b.emit(MatmulOp(tensor, weight),
                (tensor.shape[0], weight.shape[1]), op.tensor.dtype)
    return b.emit(PointwiseOp(TensorOp.Add, mm, op.bias), mm.shape, mm.dtype)

@decompose_rule(BatchNormOp)
def batchnorm_rule(b: IRBuilder, op: BatchNormOp):
    tensor = op.tensor
    mean = b.emit(TensorReduceOp(TensorOp.Mean, tensor, dim=(0, 2, 3), keepdim=True),
                  reduce_shape(tensor.shape, dim=(0, 2, 3), keepdim=True), tensor.dtype)
    var = b.emit(TensorReduceOp(TensorOp.Var, tensor, dim=(0, 2, 3), keepdim=True),
                  reduce_shape(tensor.shape, dim=(0, 2, 3), keepdim=True), tensor.dtype)

    x_sub_mean = b.emit(PointwiseOp(TensorOp.Sub, tensor, mean), tensor.shape, tensor.dtype)
    sqrt_var = b.emit(PointwiseOp(TensorOp.Sqrt, var), var.shape, var.dtype)

    return b.emit(PointwiseOp(TensorOp.Div, x_sub_mean, sqrt_var), op.result.shape, op.result.dtype)

@decompose_rule(BMatmulOp)
def bmatmul_rule(b: IRBuilder, op: BMatmulOp):
    return b.emit(MatmulOp(op.x_tensor, op.y_tensor), op.result.shape, op.result.dtype)
