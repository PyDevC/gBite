from dataclasses import dataclass
from typing import Any, List

from .expr import Expr, Var

class Stmt:
    def children(self): return ()

@dataclass
class AssignStmt(Stmt):
    target: Var
    expr: Expr

@dataclass
class StoreStmt(Stmt):
    buffer: List[Any]
    index: Expr
    value: Expr

@dataclass
class BlockStmt(Stmt):
    stmts: list
    def children(self): return tuple(self.stmts)
