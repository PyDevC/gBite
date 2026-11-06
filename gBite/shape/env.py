"""Symbolic shape environment for the gBite compiler.

The representation is deliberately small. It covers the facts that shape
inference, loop formation, fusion, fission, and bucket dispatch need:

* symbolic dimensions (:class:`SymDim`) and expressions (:class:`ShapeExpr`)
  over integer constants;
* equality, divisibility, alignment, and bound constraints;
* simplification and proof queries that are sound when they answer ``True``;
* classification of a runtime shape into a shape class/bucket.

The environment never *assumes* a fact. A query returns ``False``/``None`` when
it cannot prove the fact, which lets a pass choose a conservative lowering.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

import math
import operator


class ShapeError(ValueError):
    """A shape expression or constraint cannot be represented or proven."""


# ---------------------------------------------------------------------------
# Dimensions and expressions
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class SymDim:
    """A named symbolic dimension.

    Identity is the integer ``id``. ``name`` and ``provenance`` are diagnostic
    only and do not participate in equality or hashing, so two views of the
    same frontend symbol compare equal.
    """

    id: int
    name: str
    provenance: Any = None

    def __eq__(self, other: Any) -> bool:
        return isinstance(other, SymDim) and self.id == other.id

    def __hash__(self) -> int:
        return hash(("SymDim", self.id))

    def __repr__(self) -> str:
        return self.name

    # Arithmetic sugar. These do not simplify; ``ShapeEnv.simplify`` does.
    def _expr(self, op: str, other: Any) -> "ShapeExpr":
        return ShapeExpr(op, (self, other))

    def __add__(self, other: Any) -> "ShapeExpr":
        return self._expr("add", other)

    def __radd__(self, other: Any) -> "ShapeExpr":
        return ShapeExpr("add", (other, self))

    def __sub__(self, other: Any) -> "ShapeExpr":
        return self._expr("sub", other)

    def __rsub__(self, other: Any) -> "ShapeExpr":
        return ShapeExpr("sub", (other, self))

    def __mul__(self, other: Any) -> "ShapeExpr":
        return self._expr("mul", other)

    def __rmul__(self, other: Any) -> "ShapeExpr":
        return ShapeExpr("mul", (other, self))

    def __floordiv__(self, other: Any) -> "ShapeExpr":
        return self._expr("floordiv", other)

    def __rfloordiv__(self, other: Any) -> "ShapeExpr":
        return ShapeExpr("floordiv", (other, self))

    def __mod__(self, other: Any) -> "ShapeExpr":
        return self._expr("mod", other)

    def __rmod__(self, other: Any) -> "ShapeExpr":
        return ShapeExpr("mod", (other, self))

    def __pow__(self, other: Any) -> "ShapeExpr":
        return self._expr("pow", other)

    def __neg__(self) -> "ShapeExpr":
        return ShapeExpr("neg", (self,))


@dataclass(frozen=True)
class ShapeExpr:
    """A small integer expression tree.

    ``op`` is one of ``add``, ``sub``, ``mul``, ``floordiv``, ``mod``, ``pow``,
    ``min``, ``max``, or ``neg``. Arguments are ``int``, :class:`SymDim`, or
    nested :class:`ShapeExpr` values.
    """

    op: str
    args: tuple[Any, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "args", tuple(self.args))

    def __repr__(self) -> str:
        if self.op == "neg":
            return f"(-{self.args[0]!r})"
        symbol = {"add": "+", "sub": "-", "mul": "*", "floordiv": "//", "mod": "%", "pow": "**"}
        if self.op in symbol:
            return f"({self.args[0]!r} {symbol[self.op]} {self.args[1]!r})"
        return f"{self.op}({', '.join(repr(arg) for arg in self.args)})"

    # Arithmetic sugar mirrors SymDim.
    def __add__(self, other: Any) -> "ShapeExpr":
        return ShapeExpr("add", (self, other))

    def __radd__(self, other: Any) -> "ShapeExpr":
        return ShapeExpr("add", (other, self))

    def __sub__(self, other: Any) -> "ShapeExpr":
        return ShapeExpr("sub", (self, other))

    def __rsub__(self, other: Any) -> "ShapeExpr":
        return ShapeExpr("sub", (other, self))

    def __mul__(self, other: Any) -> "ShapeExpr":
        return ShapeExpr("mul", (self, other))

    def __rmul__(self, other: Any) -> "ShapeExpr":
        return ShapeExpr("mul", (other, self))

    def __floordiv__(self, other: Any) -> "ShapeExpr":
        return ShapeExpr("floordiv", (self, other))

    def __mod__(self, other: Any) -> "ShapeExpr":
        return ShapeExpr("mod", (self, other))

    def __pow__(self, other: Any) -> "ShapeExpr":
        return ShapeExpr("pow", (self, other))

    def __neg__(self) -> "ShapeExpr":
        return ShapeExpr("neg", (self,))


Dim = int | SymDim | ShapeExpr

_EXPR_OPS = {
    "add": operator.add,
    "sub": operator.sub,
    "mul": operator.mul,
    "floordiv": operator.floordiv,
    "mod": operator.mod,
    "pow": operator.pow,
    "min": min,
    "max": max,
}


def _as_dim(value: Any) -> Dim:
    """Validate and normalize a dimension-like value."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, (SymDim, ShapeExpr)):
        return value
    raise ShapeError(f"Unsupported dimension value {value!r} ({type(value).__name__})")


def dim_add(left: Any, right: Any) -> Dim:
    return ShapeExpr("add", (_as_dim(left), _as_dim(right)))


def dim_sub(left: Any, right: Any) -> Dim:
    return ShapeExpr("sub", (_as_dim(left), _as_dim(right)))


def dim_mul(left: Any, right: Any) -> Dim:
    return ShapeExpr("mul", (_as_dim(left), _as_dim(right)))


def dim_floordiv(left: Any, right: Any) -> Dim:
    return ShapeExpr("floordiv", (_as_dim(left), _as_dim(right)))


def dim_mod(left: Any, right: Any) -> Dim:
    return ShapeExpr("mod", (_as_dim(left), _as_dim(right)))


def dim_min(*values: Any) -> Dim:
    return ShapeExpr("min", tuple(_as_dim(value) for value in values))


def dim_max(*values: Any) -> Dim:
    return ShapeExpr("max", tuple(_as_dim(value) for value in values))


def free_symbols(value: Any) -> tuple[SymDim, ...]:
    """Return the distinct symbols in an expression, in first-use order."""
    found: list[SymDim] = []

    def visit(item: Any) -> None:
        if isinstance(item, SymDim):
            if item not in found:
                found.append(item)
        elif isinstance(item, ShapeExpr):
            for arg in item.args:
                visit(arg)

    visit(value)
    return tuple(found)


def substitute(value: Any, bindings: Mapping[SymDim | int, Any]) -> Dim:
    """Replace symbols in ``value`` using ``bindings``.

    Keys may be :class:`SymDim` objects or symbol ids. The result is
    simplified by the caller's environment; this helper only substitutes.
    """
    if isinstance(value, SymDim):
        if value in bindings:
            return _as_dim(bindings[value])
        if value.id in bindings:  # type: ignore[operator]
            return _as_dim(bindings[value.id])  # type: ignore[index]
        return value
    if isinstance(value, ShapeExpr):
        return ShapeExpr(value.op, tuple(substitute(arg, bindings) for arg in value.args))
    return _as_dim(value)


def evaluate(value: Any, bindings: Mapping[SymDim | int, Any]) -> int:
    """Evaluate a fully-bound expression to an int, raising when unbound."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, SymDim):
        if value in bindings:
            return int(bindings[value])
        if value.id in bindings:  # type: ignore[operator]
            return int(bindings[value.id])  # type: ignore[index]
        raise ShapeError(f"Symbol {value.name!r} is not bound")
    if isinstance(value, ShapeExpr):
        args = [evaluate(arg, bindings) for arg in value.args]
        if value.op == "neg":
            return -args[0]
        function = _EXPR_OPS.get(value.op)
        if function is None:
            raise ShapeError(f"Unsupported shape expression operator {value.op!r}")
        return int(function(*args))
    raise ShapeError(f"Cannot evaluate {value!r}")


# ---------------------------------------------------------------------------
# Constraints, view facts, buckets
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Constraint:
    """A runtime fact over symbolic dimensions.

    Kinds:

    * ``("equal", (a, b))``       -- ``a == b``
    * ``("divisible", (a, f))``   -- ``a % f == 0``
    * ``("alignment", (a, f))``   -- ``a`` is f-aligned (a stronger divisibility)
    * ``("bound", (a, lo, hi))``  -- ``lo <= a <= hi`` (``None`` is unbounded)
    """

    kind: str
    args: tuple[Any, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "args", tuple(self.args))
        if self.kind not in {"equal", "divisible", "alignment", "bound"}:
            raise ShapeError(f"Unknown constraint kind {self.kind!r}")
        expected = {"equal": 2, "divisible": 2, "alignment": 2, "bound": 3}
        if len(self.args) != expected[self.kind]:
            raise ShapeError(
                f"Constraint {self.kind!r} expects {expected[self.kind]} "
                f"arguments, got {len(self.args)}"
            )

    def __repr__(self) -> str:
        return f"{self.kind}{self.args!r}"


def equal(left: Any, right: Any) -> Constraint:
    return Constraint("equal", (_as_dim(left), _as_dim(right)))


def divisible(dim: Any, factor: int) -> Constraint:
    if not isinstance(factor, int) or factor <= 0:
        raise ShapeError(f"Divisibility factor must be a positive int, got {factor!r}")
    return Constraint("divisible", (_as_dim(dim), int(factor)))


def alignment(dim: Any, factor: int) -> Constraint:
    if not isinstance(factor, int) or factor <= 0:
        raise ShapeError(f"Alignment factor must be a positive int, got {factor!r}")
    return Constraint("alignment", (_as_dim(dim), int(factor)))


def bound(dim: Any, low: int | None, high: int | None) -> Constraint:
    if low is not None and high is not None and low > high:
        raise ShapeError(f"Empty bound {low}..{high} for {dim!r}")
    return Constraint("bound", (_as_dim(dim), low, high))


@dataclass(frozen=True)
class ViewFact:
    """A view value's base and index-map metadata."""

    base: Any
    index_map: Any = None


@dataclass(frozen=True)
class ShapeClass:
    """A set of runtime shapes described by named parameters and constraints."""

    params: tuple[tuple[str, Dim], ...] = ()
    constraints: tuple[Constraint, ...] = ()

    def names(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self.params)

    def as_mapping(self) -> dict[str, Dim]:
        return dict(self.params)


@dataclass(frozen=True)
class Bucket:
    """A concrete runtime shape that satisfies a :class:`ShapeClass`."""

    shape_class: ShapeClass
    values: Mapping[str, int]

    def __getitem__(self, name: str) -> int:
        return self.values[name]

    @property
    def signature(self) -> tuple[tuple[str, int], ...]:
        return tuple(sorted(self.values.items()))


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------


class ShapeEnv:
    """Symbolic dimensions, constraints, simplification, and proof queries."""

    def __init__(
        self,
        *,
        bindings: Mapping[Any, Any] | None = None,
        constraints: Iterable[Constraint] | None = None,
    ) -> None:
        self._symbols: dict[int, SymDim] = {}
        self._constraints: list[Constraint] = []
        self._next_symbol_id = 0
        self._parent: dict[int, int] = {}
        self._constant_assignments: dict[int, int] = {}
        self._view_facts: list[ViewFact] = []
        self._bindings: dict[Any, int] = {}
        if bindings:
            self.bind(bindings)
        for constraint in constraints or ():
            self.add_constraint(constraint)

    # -- symbols -------------------------------------------------------
    def symbol(self, name: str | None = None, *, provenance: Any = None) -> SymDim:
        symbol = SymDim(
            self._next_symbol_id,
            name if name is not None else f"s{self._next_symbol_id}",
            provenance,
        )
        self._next_symbol_id += 1
        self._symbols[symbol.id] = symbol
        self._parent[symbol.id] = symbol.id
        return symbol

    def register(self, symbol: SymDim) -> SymDim:
        if symbol.id in self._symbols and self._symbols[symbol.id] is not symbol:
            raise ShapeError(f"Symbol id {symbol.id} is already registered")
        self._symbols[symbol.id] = symbol
        self._parent.setdefault(symbol.id, symbol.id)
        self._next_symbol_id = max(self._next_symbol_id, symbol.id + 1)
        return symbol

    @property
    def symbols(self) -> tuple[SymDim, ...]:
        return tuple(self._symbols.values())

    @property
    def constraints(self) -> tuple[Constraint, ...]:
        return tuple(self._constraints)

    @property
    def view_facts(self) -> tuple[ViewFact, ...]:
        return tuple(self._view_facts)

    @property
    def bindings(self) -> Mapping[Any, int]:
        return dict(self._bindings)

    def add_view_fact(self, fact: ViewFact) -> None:
        self._view_facts.append(fact)

    # -- binding / specialization -------------------------------------
    def bind(self, bindings: Mapping[Any, Any]) -> "ShapeEnv":
        for key, value in bindings.items():
            if isinstance(key, SymDim):
                self._bindings[key.id] = int(value)
            elif isinstance(key, str):
                matches = [symbol for symbol in self._symbols.values() if symbol.name == key]
                if not matches:
                    raise ShapeError(f"No symbol named {key!r}")
                if len(matches) > 1:
                    raise ShapeError(f"Ambiguous symbol name {key!r}")
                self._bindings[matches[0].id] = int(value)
            else:
                self._bindings[int(key)] = int(value)
        return self

    def specialize(self, bindings: Mapping[Any, Any]) -> "ShapeEnv":
        """Return an independent environment with concrete substitutions.

        Specialization is the concrete-only mode required by the plan. It does
        not build a second graph or a concrete-only representation: it is the
        same symbolic environment with a binding table.
        """
        specialized = ShapeEnv(constraints=self._constraints)
        for symbol in self._symbols.values():
            specialized.register(symbol)
        specialized._next_symbol_id = self._next_symbol_id
        specialized._constant_assignments = dict(self._constant_assignments)
        specialized._parent = dict(self._parent)
        specialized._view_facts = list(self._view_facts)
        specialized.bind(bindings)
        return specialized

    def is_specialized(self) -> bool:
        return bool(self._bindings)

    # -- constraints ---------------------------------------------------
    def add_constraint(self, constraint: Constraint) -> Constraint:
        if constraint not in self._constraints:
            self._constraints.append(constraint)
        if constraint.kind == "equal":
            left, right = constraint.args
            if isinstance(left, SymDim) and isinstance(right, SymDim):
                self._union(left.id, right.id)
            elif isinstance(left, SymDim) and isinstance(right, int):
                self._constant_assignments[self._find(left.id)] = int(right)
            elif isinstance(right, SymDim) and isinstance(left, int):
                self._constant_assignments[self._find(right.id)] = int(left)
        return constraint

    def equal(self, left: Any, right: Any) -> Constraint:
        return self.add_constraint(equal(left, right))

    def divisible(self, dim: Any, factor: int) -> Constraint:
        return self.add_constraint(divisible(dim, factor))

    def aligned(self, dim: Any, factor: int) -> Constraint:
        return self.add_constraint(alignment(dim, factor))

    def bounded(self, dim: Any, low: int | None, high: int | None) -> Constraint:
        return self.add_constraint(bound(dim, low, high))

    def _find(self, symbol_id: int) -> int:
        parent = self._parent.get(symbol_id, symbol_id)
        while parent != symbol_id:
            grandparent = self._parent.get(parent, parent)
            self._parent[symbol_id] = grandparent
            symbol_id, parent = parent, grandparent
        return symbol_id

    def _union(self, left: int, right: int) -> None:
        left_root = self._find(left)
        right_root = self._find(right)
        if left_root != right_root:
            # Keep the lower id as the representative for determinism.
            if left_root <= right_root:
                self._parent[right_root] = left_root
            else:
                self._parent[left_root] = right_root

    # -- simplification ------------------------------------------------
    def simplify(self, value: Any) -> Dim:
        """Simplify constant subexpressions and algebraic identities."""
        if isinstance(value, bool):
            return int(value)
        if isinstance(value, int):
            return value
        if isinstance(value, SymDim):
            return value
        if not isinstance(value, ShapeExpr):
            raise ShapeError(f"Cannot simplify {value!r}")

        op = value.op
        args = tuple(self.simplify(arg) for arg in value.args)

        if op == "neg":
            (operand,) = args
            if isinstance(operand, int):
                return -operand
            if isinstance(operand, ShapeExpr) and operand.op == "neg":
                return operand.args[0]
            return ShapeExpr("neg", (operand,))

        if op == "add":
            terms: list[Dim] = []
            constant = 0
            for arg in self._flatten(op, args):
                if isinstance(arg, int):
                    constant += arg
                else:
                    terms.append(arg)
            if constant:
                terms.append(constant)
            if not terms:
                return 0
            terms = self._combine_like_terms(terms)
            if len(terms) == 1:
                return terms[0]
            return ShapeExpr("add", tuple(terms))

        if op == "mul":
            factors: list[Dim] = []
            constant = 1
            for arg in self._flatten(op, args):
                if isinstance(arg, int):
                    constant *= arg
                    if constant == 0:
                        return 0
                else:
                    factors.append(arg)
            if constant != 1 or not factors:
                factors.insert(0, constant)
            if len(factors) == 1:
                return factors[0]
            return ShapeExpr("mul", tuple(factors))

        if op == "sub":
            left, right = args
            if isinstance(left, int) and isinstance(right, int):
                return left - right
            if right == 0:
                return left
            if left == right:
                return 0
            if isinstance(left, ShapeExpr) and left.op == "add" and isinstance(right, int):
                terms = list(left.args)
                if right in terms:
                    terms.remove(right)
                    return self.simplify(ShapeExpr("add", tuple(terms)))
            if isinstance(right, int) and right < 0:
                return self.simplify(ShapeExpr("add", (left, -right)))
            return ShapeExpr("sub", (left, right))

        if op == "floordiv":
            left, right = args
            if isinstance(left, int) and isinstance(right, int):
                if right == 0:
                    raise ShapeError("Division by zero in shape expression")
                return left // right
            if right == 1:
                return left
            if left == 0:
                return 0
            # (x * d) // d -> x
            if isinstance(left, ShapeExpr) and left.op == "mul":
                factors = list(left.args)
                if right in factors:
                    rest = factors.copy()
                    rest.remove(right)
                    return self.simplify(ShapeExpr("mul", tuple(rest)) if rest else 1)
            return ShapeExpr("floordiv", (left, right))

        if op == "mod":
            left, right = args
            if isinstance(left, int) and isinstance(right, int):
                if right == 0:
                    raise ShapeError("Modulo by zero in shape expression")
                return left % right
            if right == 1:
                return 0
            if left == right:
                return 0
            return ShapeExpr("mod", (left, right))

        if op == "pow":
            base, exponent = args
            if isinstance(base, int) and isinstance(exponent, int):
                return base ** exponent
            if exponent == 0:
                return 1
            if exponent == 1:
                return base
            return ShapeExpr("pow", (base, exponent))

        if op in {"min", "max"}:
            if all(isinstance(arg, int) for arg in args):
                return min(args) if op == "min" else max(args)
            unique: list[Dim] = []
            for arg in args:
                if arg not in unique:
                    unique.append(arg)
            if len(unique) == 1:
                return unique[0]
            return ShapeExpr(op, tuple(unique))

        raise ShapeError(f"Unsupported shape expression operator {op!r}")

    @staticmethod
    def _flatten(op: str, args: tuple[Any, ...]) -> list[Any]:
        flat: list[Any] = []
        for arg in args:
            if isinstance(arg, ShapeExpr) and arg.op == op:
                flat.extend(arg.args)
            else:
                flat.append(arg)
        return flat

    @staticmethod
    def _term_parts(term: Any) -> tuple[SymDim | None, int]:
        """Split ``term`` into a symbol and its integer coefficient.

        Returns ``(None, 0)`` for terms that are not a single symbol or an
        integer multiple of one, so callers can leave them untouched.
        """
        coefficient = 1
        candidate: Any = term
        if isinstance(candidate, ShapeExpr) and candidate.op == "mul":
            remaining: list[Any] = []
            for factor in candidate.args:
                if isinstance(factor, int):
                    coefficient *= factor
                else:
                    remaining.append(factor)
            if len(remaining) != 1:
                return None, 0
            candidate = remaining[0]
        if isinstance(candidate, SymDim):
            return candidate, coefficient
        return None, 0

    def _combine_like_terms(self, terms: list[Dim]) -> list[Dim]:
        """Accumulate ``k * symbol`` terms and keep first-use order.

        This is deliberately syntactic: it never consults constraints, so it is
        safe to call from :meth:`simplify`.
        """
        order: list[SymDim] = []
        coefficients: dict[SymDim, int] = {}
        opaque: list[tuple[int, Dim]] = []
        for position, term in enumerate(terms):
            symbol, coefficient = self._term_parts(term)
            if symbol is None:
                opaque.append((position, term))
                continue
            if symbol not in coefficients:
                order.append(symbol)
                coefficients[symbol] = 0
            coefficients[symbol] += coefficient

        combined: list[tuple[int, Dim]] = []
        first_positions: dict[SymDim, int] = {}
        for position, term in enumerate(terms):
            symbol, _ = self._term_parts(term)
            if symbol is not None:
                first_positions.setdefault(symbol, position)
        for symbol in order:
            coefficient = coefficients[symbol]
            if coefficient == 0:
                continue
            if coefficient == 1:
                value: Dim = symbol
            else:
                value = ShapeExpr("mul", (coefficient, symbol))
            combined.append((first_positions.get(symbol, 0), value))
        combined.extend(opaque)
        combined.sort(key=lambda item: item[0])
        return [term for _, term in combined]

    def _symbol_constant(self, symbol: SymDim) -> int | None:
        """Return a constant assigned to ``symbol`` or its union root."""
        root = self._find(symbol.id)
        if root in self._constant_assignments:
            return self._constant_assignments[root]
        if symbol.id in self._bindings:
            return self._bindings[symbol.id]
        if root in self._bindings:
            return self._bindings[root]
        return None

    def _known_divisor(self, value: Any) -> int:
        """Return a known divisor of ``value`` (``0`` means "any divisor").

        Unlike :meth:`is_divisible`, this is a best-effort fact collector. It
        returns ``1`` when no non-trivial divisor is known.
        """
        value = self.simplify(value)
        if isinstance(value, int):
            return abs(value)
        if isinstance(value, SymDim):
            root = self._find(value.id)
            constant = self._symbol_constant(value)
            if constant is not None:
                return abs(constant)
            divisor = 1
            for constraint in self._constraints:
                if constraint.kind not in {"divisible", "alignment"}:
                    continue
                target, factor = constraint.args
                if (
                    isinstance(target, SymDim)
                    and self._find(target.id) == root
                    and isinstance(factor, int)
                ):
                    factor = abs(factor)
                    if factor == 0:
                        continue
                    divisor = divisor // math.gcd(divisor, factor) * factor
            return divisor
        if isinstance(value, ShapeExpr):
            if value.op in {"add", "sub"}:
                divisor = 0
                for arg in value.args:
                    divisor = math.gcd(divisor, self._known_divisor(arg))
                return divisor
            if value.op == "mul":
                divisor = 1
                for arg in value.args:
                    part = self._known_divisor(arg)
                    if part == 0:
                        return 0
                    divisor *= part
                return divisor
            if value.op == "floordiv":
                left, right = value.args
                divisor = self._known_divisor(left)
                if isinstance(right, int) and right > 0 and divisor != 0:
                    return divisor // right if divisor % right == 0 else 1
                return 1
            if value.op == "pow":
                base, exponent = value.args
                if isinstance(exponent, int) and exponent >= 0:
                    divisor = self._known_divisor(base)
                    if divisor == 0:
                        return 0
                    return divisor ** exponent
                return 1
            if value.op in {"min", "max"}:
                divisor = 0
                for arg in value.args:
                    divisor = math.gcd(divisor, self._known_divisor(arg))
                return divisor
            if value.op == "neg":
                return self._known_divisor(value.args[0])
            if value.op == "mod":
                return 1
        return 1

    # -- evaluation ----------------------------------------------------
    def evaluate(self, value: Any, bindings: Mapping[Any, Any] | None = None) -> int:
        merged = dict(self._bindings)
        if bindings:
            for key, item in bindings.items():
                if isinstance(key, SymDim):
                    merged[key] = item
                elif isinstance(key, str):
                    matches = [symbol for symbol in self._symbols.values() if symbol.name == key]
                    if not matches:
                        raise ShapeError(f"No symbol named {key!r}")
                    for symbol in matches:
                        merged[symbol] = item
                else:
                    merged[int(key)] = item
        return evaluate(self.simplify(value), merged)

    def is_concrete(self, value: Any) -> bool:
        return not free_symbols(value)

    # -- queries -------------------------------------------------------
    def is_equal(self, left: Any, right: Any) -> bool:
        left = self.simplify(left)
        right = self.simplify(right)
        if isinstance(left, int) and isinstance(right, int):
            return left == right
        if left == right:
            return True
        if isinstance(left, SymDim) and isinstance(right, SymDim):
            if self._find(left.id) == self._find(right.id):
                return True
        if isinstance(left, SymDim) and isinstance(right, int):
            return self._symbol_constant(left) == right
        if isinstance(right, SymDim) and isinstance(left, int):
            return self._symbol_constant(right) == left
        if not free_symbols(left) and not free_symbols(right):
            try:
                return self.evaluate(left) == self.evaluate(right)
            except ShapeError:
                return False
        # Direct equality constraint, in either orientation.
        for constraint in self._constraints:
            if constraint.kind != "equal":
                continue
            first, second = constraint.args
            if (first == left and second == right) or (first == right and second == left):
                return True
        # Last resort: a symbolic difference that simplifies to zero.
        if isinstance(left, int) or isinstance(right, int):
            return False
        difference = self.simplify(ShapeExpr("sub", (left, right)))
        return difference == 0

    def is_divisible(self, dim: Any, factor: int) -> bool:
        if not isinstance(factor, int) or factor <= 0:
            raise ShapeError(f"Divisibility factor must be a positive int, got {factor!r}")
        if factor == 1:
            return True
        dim = self.simplify(dim)
        if isinstance(dim, int):
            return dim % factor == 0

        divisor = self._known_divisor(dim)
        if divisor == 0 or divisor % factor == 0:
            return True

        # A specialized symbol answers from its bound value.
        if isinstance(dim, SymDim):
            constant = self._symbol_constant(dim)
            if constant is not None:
                return constant % factor == 0
            root = self._find(dim.id)
            for constraint in self._constraints:
                if constraint.kind in {"divisible", "alignment"}:
                    target, value = constraint.args
                    if isinstance(target, SymDim) and self._find(target.id) == root:
                        if isinstance(value, int) and value % factor == 0:
                            return True
            return False

        if isinstance(dim, ShapeExpr):
            op = dim.op
            if op == "add":
                return all(self.is_divisible(arg, factor) for arg in dim.args)
            if op == "sub":
                return all(self.is_divisible(arg, factor) for arg in dim.args)
            if op == "mul":
                return any(
                    self.is_divisible(arg, factor) or (isinstance(arg, int) and arg % factor == 0)
                    for arg in dim.args
                )
            if op == "floordiv":
                left, right = dim.args
                if isinstance(right, int) and right > 0:
                    if self.is_divisible(left, factor * right):
                        return True
                return False
            if op == "pow":
                base, exponent = dim.args
                if isinstance(exponent, int) and exponent == 0:
                    return True
                return self.is_divisible(base, factor)
            if op in {"min", "max"}:
                return all(self.is_divisible(arg, factor) for arg in dim.args)
            if op == "neg":
                return self.is_divisible(dim.args[0], factor)
            if op == "mod":
                return False

        # Explicit divisibility constraint on the whole expression.
        for constraint in self._constraints:
            if constraint.kind in {"divisible", "alignment"}:
                target, value = constraint.args
                if target == dim and isinstance(value, int) and value % factor == 0:
                    return True
        return False

    def bound(self, dim: Any) -> tuple[int | None, int | None] | None:
        dim = self.simplify(dim)
        if isinstance(dim, int):
            return dim, dim

        if isinstance(dim, SymDim):
            root = self._find(dim.id)
            constant = self._symbol_constant(dim)
            if constant is not None:
                return constant, constant
            low: int | None = None
            high: int | None = None
            found = False
            for constraint in self._constraints:
                if constraint.kind != "bound":
                    continue
                target, lower, upper = constraint.args
                if isinstance(target, SymDim) and self._find(target.id) == root:
                    found = True
                    if lower is not None:
                        low = lower if low is None else max(low, lower)
                    if upper is not None:
                        high = upper if high is None else min(high, upper)
            return (low, high) if found else None

        if isinstance(dim, ShapeExpr):
            op = dim.op
            bounds = [self.bound(arg) for arg in dim.args]
            known = [item for item in bounds if item is not None]
            if op == "add":
                if len(known) != len(bounds):
                    return None
                lows = [low for low, _ in known if low is not None]
                highs = [high for _, high in known if high is not None]
                return (
                    sum(lows) if len(lows) == len(known) else None,
                    sum(highs) if len(highs) == len(known) else None,
                )
            if op == "sub":
                left, right = known if len(known) == 2 else (None, None)
                if left is None or right is None:
                    return None
                if left[0] is None or right[1] is None or left[1] is None or right[0] is None:
                    return None
                return left[0] - right[1], left[1] - right[0]
            if op == "mul":
                if len(known) != len(bounds):
                    return None
                if any(low is None or high is None for low, high in known):
                    return None
                lows = [low for low, _ in known]
                highs = [high for _, high in known]
                if any(value is None for value in lows + highs):
                    return None
                if min(lows) < 0:  # sign analysis is out of scope
                    return None
                product_low = 1
                product_high = 1
                for low, high in known:
                    product_low *= low
                    product_high *= high
                return product_low, product_high
            if op == "floordiv":
                left, right = bounds if len(bounds) == 2 else (None, None)
                if left is None or right is None or right[0] != right[1]:
                    return None
                divisor = right[0]
                if divisor is None or divisor <= 0:
                    return None
                if left[0] is None or left[1] is None:
                    return None
                return left[0] // divisor, left[1] // divisor
            if op == "mod":
                right = bounds[1] if len(bounds) > 1 else None
                if right is not None and right[0] == right[1] and right[0] is not None and right[0] > 0:
                    return 0, right[0] - 1
                return None
            if op == "neg":
                operand = bounds[0] if bounds else None
                if operand is None or operand[0] is None or operand[1] is None:
                    return None
                return -operand[1], -operand[0]
            if op in {"min", "max"}:
                if len(known) != len(bounds):
                    return None
                if any(low is None or high is None for low, high in known):
                    return None
                lows = [low for low, _ in known]
                highs = [high for _, high in known]
                if any(value is None for value in lows + highs):
                    return None
                if op == "min":
                    return min(lows), min(highs)
                return max(lows), max(highs)

        return None

    def prove(self, constraint: Constraint) -> bool:
        if constraint.kind == "equal":
            return self.is_equal(*constraint.args)
        if constraint.kind in {"divisible", "alignment"}:
            return self.is_divisible(*constraint.args)
        if constraint.kind == "bound":
            target, low, high = constraint.args
            bounds = self.bound(target)
            if bounds is None:
                return False
            actual_low, actual_high = bounds
            if low is not None and (actual_low is None or actual_low < low):
                return False
            if high is not None and (actual_high is None or actual_high > high):
                return False
            return True
        raise ShapeError(f"Unknown constraint kind {constraint.kind!r}")

    # -- guards / buckets ---------------------------------------------
    def guard_set(self, program: Any = None) -> list[Constraint]:
        """Return the minimum guard set currently required by the environment.

        Constraints whose facts are already derivable from the rest of the
        environment are dropped. The order is deterministic (insertion order).
        """
        constraints = (
            list(program.constraints)
            if isinstance(program, ShapeClass)
            else list(self._constraints)
        )
        unique: list[Constraint] = []
        for constraint in constraints:
            if constraint not in unique and any(
                free_symbols(arg) for arg in constraint.args
            ):
                unique.append(constraint)

        required: list[Constraint] = []
        for index, constraint in enumerate(unique):
            probe = ShapeEnv()
            for symbol in self._symbols.values():
                probe.register(symbol)
            probe._next_symbol_id = self._next_symbol_id
            probe._constant_assignments = dict(self._constant_assignments)
            probe._parent = dict(self._parent)
            probe._bindings = dict(self._bindings)
            probe._constraints = [
                item for position, item in enumerate(unique) if position != index
            ]
            if not probe.prove(constraint):
                required.append(constraint)
        return required

    def classify(
        self,
        program: Any,
        runtime_shape: Mapping[str, Any] | Iterable[Any],
    ) -> Bucket | None:
        """Classify a runtime shape into ``program``'s shape class.

        Returns ``None`` when a runtime value violates a constraint. This is the
        wrapper's minimum safety check, not a compilation guard.
        """
        shape_class = _as_shape_class(program, self)
        if isinstance(runtime_shape, Mapping):
            values = {name: int(runtime_shape[name]) for name in shape_class.names()}
        else:
            sequence = list(runtime_shape)
            if len(sequence) != len(shape_class.params):
                raise ShapeError(
                    f"Expected {len(shape_class.params)} shape value(s), got {len(sequence)}"
                )
            values = {
                name: int(value)
                for (name, _), value in zip(shape_class.params, sequence)
            }

        bindings = {name: value for name, value in values.items()}
        for constraint in shape_class.constraints:
            if not _constraint_holds(constraint, bindings, self):
                return None
        return Bucket(shape_class, values)

    # -- diagnostics ---------------------------------------------------
    def __repr__(self) -> str:
        return f"ShapeEnv(symbols={self.symbols!r}, constraints={self._constraints!r})"


def _constraint_dim(constraint: Constraint) -> Any:
    if constraint.kind in {"equal", "divisible", "alignment"}:
        return constraint.args[0]
    if constraint.kind == "bound":
        return constraint.args[0]
    return None


def _as_shape_class(program: Any, env: ShapeEnv) -> ShapeClass:
    if isinstance(program, ShapeClass):
        return program
    if isinstance(program, ShapeEnv):
        return ShapeClass(
            tuple((symbol.name, symbol) for symbol in program.symbols),
            program.constraints,
        )
    if isinstance(program, Mapping):
        return ShapeClass(tuple(program.items()), tuple(env.constraints))
    if hasattr(program, "shape_params"):
        params: list[tuple[str, Dim]] = []
        for item in program.shape_params:
            if isinstance(item, tuple) and len(item) == 2:
                name, dim = item
            else:
                name, dim = str(item), item
            params.append((str(name), _as_dim(dim)))
        constraints = tuple(getattr(program, "constraints", ()) or env.constraints)
        return ShapeClass(tuple(params), constraints)
    raise ShapeError(f"Cannot derive a shape class from {program!r}")


def _constraint_value(constraint_value: Any, bindings: Mapping[str, Any]) -> int:
    if isinstance(constraint_value, str):
        if constraint_value not in bindings:
            raise ShapeError(f"Shape parameter {constraint_value!r} is not bound")
        return int(bindings[constraint_value])
    if isinstance(constraint_value, SymDim):
        for name, value in bindings.items():
            if name == constraint_value.name:
                return int(value)
        raise ShapeError(f"Symbol {constraint_value.name!r} is not bound")
    if isinstance(constraint_value, int):
        return constraint_value
    # Expressions over named parameters: substitute by name.
    mapping = {name: _as_dim(value) for name, value in bindings.items()}
    symbols = {symbol.name: symbol for symbol in free_symbols(constraint_value)}
    substituted = substitute(
        constraint_value,
        {symbols[name]: value for name, value in mapping.items() if name in symbols},
    )
    return evaluate(substituted, {})


def _constraint_holds(
    constraint: Constraint,
    bindings: Mapping[str, Any],
    env: ShapeEnv | None = None,
) -> bool:
    if constraint.kind == "equal":
        left, right = constraint.args
        return _constraint_value(left, bindings) == _constraint_value(right, bindings)
    if constraint.kind in {"divisible", "alignment"}:
        target, factor = constraint.args
        return _constraint_value(target, bindings) % int(factor) == 0
    if constraint.kind == "bound":
        target, low, high = constraint.args
        value = _constraint_value(target, bindings)
        if low is not None and value < int(low):
            return False
        if high is not None and value > int(high):
            return False
        return True
    raise ShapeError(f"Unknown constraint kind {constraint.kind!r}")


# ---------------------------------------------------------------------------
# PyTorch bridge
# ---------------------------------------------------------------------------


class TorchShapeBridge:
    """Thin adapter from PyTorch ``SymInt`` values to gBite dimensions.

    The bridge intentionally exposes no PyTorch symbolic API to the rest of the
    compiler. It only needs a name and a stable identity for each frontend
    symbol; expression parsing is added when the frontend starts producing
    composite ``SymInt`` expressions.
    """

    def __init__(self, env: ShapeEnv | None = None) -> None:
        self.env = env or ShapeEnv()
        self._by_identity: dict[int, SymDim] = {}
        self._by_name: dict[str, SymDim] = {}

    def dim(self, value: Any, *, name: str | None = None) -> Dim:
        if isinstance(value, bool):
            return int(value)
        if isinstance(value, int):
            return value
        if isinstance(value, (SymDim, ShapeExpr)):
            return value

        identity = id(value)
        if identity in self._by_identity:
            return self._by_identity[identity]

        symbol_name = name or _torch_symbol_name(value) or f"sym_{len(self._by_name)}"
        if symbol_name in self._by_name:
            symbol = self._by_name[symbol_name]
        else:
            symbol = self.env.symbol(symbol_name, provenance=value)
            self._by_name[symbol_name] = symbol
        self._by_identity[identity] = symbol
        return symbol

    def shape(self, shape: Iterable[Any], *, names: Iterable[str] | None = None) -> tuple[Dim, ...]:
        name_list = list(names) if names is not None else None
        return tuple(
            self.dim(item, name=name_list[index] if name_list else None)
            for index, item in enumerate(shape)
        )

    def from_torch_shape_env(self, torch_env: Any) -> ShapeEnv:
        """Adopt concrete guards from a PyTorch ``ShapeEnv`` when available."""
        for expression in getattr(torch_env, "guards", ()) or ():
            text = str(expression)
            # PyTorch guard strings are diagnostic here; unsupported forms are
            # ignored rather than guessed.
            if " % " in text:
                left, right = text.split(" % ", 1)
                try:
                    self.env.divisible(self._symbol_for_text(left.strip()), int(right.split()[0]))
                except (ShapeError, ValueError):
                    continue
        return self.env

    def _symbol_for_text(self, text: str) -> SymDim:
        if text in self._by_name:
            return self._by_name[text]
        symbol = self.env.symbol(text)
        self._by_name[text] = symbol
        return symbol


def _torch_symbol_name(value: Any) -> str | None:
    """Best-effort stable name for a duck-typed SymInt-like value."""
    node = getattr(value, "node", None)
    for candidate in (
        getattr(node, "expr", None),
        getattr(value, "name", None),
    ):
        if candidate is not None:
            text = str(candidate)
            if text and text.isidentifier():
                return text
    return None


__all__ = [
    "ShapeError",
    "Dim",
    "SymDim",
    "ShapeExpr",
    "Constraint",
    "ViewFact",
    "ShapeClass",
    "Bucket",
    "ShapeEnv",
    "free_symbols",
    "substitute",
    "evaluate",
    "equal",
    "divisible",
    "alignment",
    "bound",
    "dim_add",
    "dim_sub",
    "dim_mul",
    "dim_floordiv",
    "dim_mod",
    "dim_min",
    "dim_max",
    "TorchShapeBridge",
]
