"""Shape environment for symbolic shapes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


Dim = int | str | "SymDim" | "ShapeExpr"


@dataclass
class SymDim:
    id: int
    name: str
    provenance: Any = None


@dataclass
class ShapeExpr:
    expr: Any


@dataclass
class Constraint:
    kind: str
    args: tuple[Any, ...]


@dataclass
class ViewFact:
    base: Any
    index_map: Any


class ShapeEnv:
    def __init__(self) -> None:
        self.symbols: dict[int, SymDim] = {}
        self.constraints: list[Constraint] = []

    def is_equal(self, dim_a: Any, dim_b: Any) -> bool:
        if isinstance(dim_a, int) and isinstance(dim_b, int):
            return dim_a == dim_b
        return dim_a == dim_b

    def is_divisible(self, dim: Any, factor: int) -> bool:
        if isinstance(dim, int):
            return dim % factor == 0
        for c in self.constraints:
            if c.kind == "divisible" and len(c.args) >= 2 and c.args[0] == dim and c.args[1] == factor:
                return True
        return False

    def bound(self, dim: Any) -> tuple[Any, Any] | None:
        for c in self.constraints:
            if c.kind == "bound" and len(c.args) >= 3 and c.args[0] == dim:
                return (c.args[1], c.args[2])
        return None

    def simplify(self, expr: Any) -> Any:
        return expr

    def prove(self, constraint: Constraint) -> bool:
        if constraint.kind == "divisible" and len(constraint.args) >= 2:
            return self.is_divisible(constraint.args[0], constraint.args[1])
        if constraint.kind == "equal" and len(constraint.args) >= 2:
            return self.is_equal(constraint.args[0], constraint.args[1])
        return False

    def guard_set(self, program: Any) -> list[Constraint]:
        return list(self.constraints)

    def classify(self, program: Any, runtime_shape: Any) -> Any:
        return None

