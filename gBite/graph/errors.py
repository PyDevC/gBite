"""Errors raised while building or verifying an IR graph."""


class GraphError(RuntimeError):
    """Base class for graph construction and rewrite errors."""


class GraphVerifyError(GraphError):
    """Raised when an invariant of a graph is violated."""
