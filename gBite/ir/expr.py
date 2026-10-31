from typing import Iterator

class Expr:
    def children(self) -> tuple["Expr", ...]:
        return ()

def walk(expr: Expr) -> Iterator[Expr]:
    yield expr

    for c in expr.children():
        yield from walk(c)

class Var(Expr):
    def __init__(self, name, dtype, shape):
        self.name = name
        self.dtype = dtype
        self.shape = shape

    def __repr__(self) -> str:
        return self.name

class Const(Expr):
    def __init__(self, value):
        self.value = value

    def __repr__(self) -> str:
        return "@C: " + self.value

class BinaryExpr(Expr):
    def __init__(self, op, left, right):
        self.op = op
        self.left = left
        self.right = right

    def children(self):
        return (self.left, self.right)

    def __repr__(self) -> str:
        return f"( {self.left} {self.op} {self.right} )"


class UnaryExpr(Expr):
    def __init__(self, op, right):
        self.op = op
        self.right = right

    def children(self):
        return (self.right)

    def __repr__(self) -> str:
        return str(self.op) + str(self.right)

class CastExpr(Expr):
    def __init__(self, operand, dtype):
        self.operand = operand
        self.dtype = dtype

    def children(self):
        return (self.operand, )

    def __repr__(self) -> str:
        return f"cast({self.operand}, {self.dtype})"

class WhereExpr(Expr):
    def __init__(self, cond, x, y):
        self.cond = cond
        self.x = x
        self.y = y

    def children(self):
        return (self.cond, self.x, self.y)

    def __repr__(self) -> str:
        return f"Where({self.cond}, {self.x}, {self.y})"

class LoadExpr(Expr):
    def __init__(self, buffer, index):
        self.buffer = buffer
        self.index = index

    def children(self):
        return (self.index, )

    def __repr__(self) -> str:
        return f"load.buffer({self.buffer}, {self.index})"

class CallExpr(Expr):
    def __init__(self, name, params):
        self.name = name
        self.params = params

    def children(self):
        return self.params

    def __repr__(self) -> str:
        return f"{self.name}({(",".join(self.params))})"

class ReduceExpr(Expr):
    def __init__(self, op, value, args):
        self.op = op
        self.value = value
        self.args = args

    def children(self):
        return (self.value, )

    def __repr__(self) -> str:
        return f"reduce.{self.op}({self.value}, <{self.args}>)"

class MatmulExpr(Expr):
    def __init__(self, x, y, dtype):
        self.x = x
        self.y = y
        self.dtype = dtype

    def children(self):
        return (self.x, self.y)

    def __repr__(self) -> str:
        return f"matmul({self.x}, {self.y})"
