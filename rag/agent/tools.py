"""Tools the agent can call alongside retrieval (Layer 5).

Kept deliberately small — a calculator is enough to demonstrate tool routing.
Add structured-DB-query or web tools the same way: a name, a description the
planner sees, and a pure `run` function.
"""
from __future__ import annotations

import ast
import operator
from dataclasses import dataclass
from typing import Callable

_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg,
    ast.Mod: operator.mod,
}


def _safe_eval(node):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.BinOp):
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp):
        return _OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("unsupported expression")


def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression like '3 * (4 + 2)'."""
    return str(_safe_eval(ast.parse(expression, mode="eval").body))


@dataclass
class Tool:
    name: str
    description: str
    run: Callable[[str], str]


REGISTRY: dict[str, Tool] = {
    "calculator": Tool(
        name="calculator",
        description="Evaluate an arithmetic expression. Input: the expression string.",
        run=calculator,
    ),
}
