"""sympy / numpy 工具白名单。

只允许预定义 op，不执行模型生成的任意 Python 代码。
"""

from __future__ import annotations

import json
import re
from typing import List, Optional, Sequence

MAX_EXPR_CHARS = 500
MAX_MATRIX_DIM = 50
MAX_ARRAY_ITEMS = 10000
MAX_CALLS = 4

_ALLOWED_EXPR = re.compile(r"^[0-9A-Za-z_+\-*/^().,\s\[\]]+$")

try:  # 可选依赖：未安装时给出明确提示
    import sympy as sp

    SYMPY_AVAILABLE = True
except ImportError:  # pragma: no cover
    sp = None
    SYMPY_AVAILABLE = False

try:
    import numpy as np

    NUMPY_AVAILABLE = True
except ImportError:  # pragma: no cover
    np = None
    NUMPY_AVAILABLE = False


def available() -> dict:
    return {"sympy": SYMPY_AVAILABLE, "numpy": NUMPY_AVAILABLE}


def _parse_expr(expr: str):
    expr = str(expr).strip().replace("^", "**")
    if len(expr) > MAX_EXPR_CHARS:
        raise ValueError("表达式过长")
    if not _ALLOWED_EXPR.match(expr):
        raise ValueError("表达式包含不允许的字符")
    if "=" in expr:
        left, right = expr.split("=", 1)
        expr = f"({left}) - ({right})"
    return sp.sympify(expr)


def _matrix(value, integer: bool = False):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            raise ValueError("matrix 必须是二维数组或 JSON 数组字符串")
    if not isinstance(value, list) or not value:
        raise ValueError("matrix 必须是非空二维列表")
    if len(value) > MAX_MATRIX_DIM:
        raise ValueError("矩阵行数过大")
    rows = []
    for row in value:
        if not isinstance(row, list) or not row:
            raise ValueError("matrix 必须是非空二维列表")
        if len(row) > MAX_MATRIX_DIM:
            raise ValueError("矩阵列数过大")
        rows.append([int(item) if integer else sp.sympify(item) for item in row])
    return sp.Matrix(rows)


def _array(value):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            raise ValueError("array 必须是数组或 JSON 数组字符串")
    if not isinstance(value, list) or not value:
        raise ValueError("array 必须是非空列表")
    flat = value
    if isinstance(value[0], list):
        flat = [item for row in value for item in row]
    if len(flat) > MAX_ARRAY_ITEMS:
        raise ValueError("数组元素过多")
    return np.array(value, dtype=float)


def _to_json(value):
    """把 numpy 标量/复数转成可 JSON 序列化的 Python 值。"""
    if isinstance(value, complex):
        if abs(value.imag) < 1e-12:
            return round(float(value.real), 12)
        return {"real": round(float(value.real), 12), "imag": round(float(value.imag), 12)}
    if hasattr(value, "tolist"):
        return _to_json(value.tolist())
    if isinstance(value, list):
        return [_to_json(item) for item in value]
    if isinstance(value, (int, float)):
        rounded = round(value, 12)
        if isinstance(rounded, float) and rounded.is_integer():
            return int(rounded)
        return rounded
    return str(value)


def run_tool(call: dict) -> dict:
    call_id = str(call.get("id", "c?"))
    tool = str(call.get("tool", ""))
    op = str(call.get("op", ""))
    args = call.get("args") or {}
    if not isinstance(args, dict):
        return {"id": call_id, "ok": False, "error": "args 必须是对象"}

    try:
        if tool == "sympy":
            if not SYMPY_AVAILABLE:
                raise ValueError("未安装 sympy，请运行 pip install sympy")
            result = _run_sympy(op, args)
        elif tool == "numpy":
            if not NUMPY_AVAILABLE:
                raise ValueError("未安装 numpy，请运行 pip install numpy")
            result = _run_numpy(op, args)
        else:
            raise ValueError(f"不支持的工具：{tool}")
        return {"id": call_id, "ok": True, "result": result}
    except Exception as exc:
        return {"id": call_id, "ok": False, "error": str(exc)}


def _arg(args: dict, *names: str):
    for name in names:
        if name in args:
            return args[name]
    raise ValueError(f"缺少参数：{names[0]}")


def _run_sympy(op: str, args: dict):
    if op in ("det", "inv", "eigenvals"):
        matrix = _matrix(_arg(args, "matrix", "array", "a"))
        if op == "det":
            return sp.sstr(matrix.det())
        if op == "inv":
            return sp.sstr(matrix.inv())
        return sp.sstr(matrix.eigenvals())

    expr = _parse_expr(_arg(args, "expr", "expression", "equation"))
    symbol = sp.symbols(str(args.get("symbol", "x")))

    if op == "simplify":
        return sp.sstr(sp.simplify(expr))
    if op == "expand":
        return sp.sstr(sp.expand(expr))
    if op == "factor":
        return sp.sstr(sp.factor(expr))
    if op == "solve":
        return sp.sstr(sp.solve(expr, symbol))
    if op == "diff":
        return sp.sstr(
            sp.diff(expr, symbol, int(args.get("order", args.get("n", 1))))
        )
    if op == "integrate":
        lower = args.get("lower", args.get("a", args.get("start")))
        upper = args.get("upper", args.get("b", args.get("end")))
        if lower is not None and upper is not None:
            value = sp.integrate(
                expr, (symbol, _parse_expr(lower), _parse_expr(upper))
            )
        else:
            value = sp.integrate(expr, symbol)
        return sp.sstr(value)
    if op == "limit":
        return sp.sstr(
            sp.limit(expr, symbol, _parse_expr(_arg(args, "point", "at", "value", "to")))
        )
    if op == "series":
        return sp.sstr(sp.series(expr, symbol, 0, int(args.get("n", 6))))
    if op == "latex":
        return sp.latex(expr)
    if op == "evalf":
        return sp.sstr(sp.N(expr, int(args.get("digits", 12))))
    raise ValueError(f"不支持的 sympy op：{op}")


def _run_numpy(op: str, args: dict):
    array = _array(_arg(args, "array", "matrix", "a", "values"))
    if op == "det":
        return _to_json(np.linalg.det(array))
    if op == "inv":
        return _to_json(np.linalg.inv(array))
    if op == "eig":
        values, vectors = np.linalg.eig(array)
        return {"values": _to_json(values), "vectors": _to_json(vectors)}
    if op == "solve":
        b = _array(_arg(args, "b", "vector", "rhs"))
        return _to_json(np.linalg.solve(array, b))
    if op == "norm":
        return _to_json(np.linalg.norm(array))
    if op == "mean":
        return _to_json(np.mean(array))
    if op == "std":
        return _to_json(np.std(array))
    if op == "dot":
        b = _array(_arg(args, "b", "vector", "rhs"))
        return _to_json(np.dot(array, b))
    if op == "matmul":
        b = _array(_arg(args, "b", "matrix2", "other"))
        return _to_json(np.matmul(array, b))
    if op == "rank":
        return int(np.linalg.matrix_rank(array))
    raise ValueError(f"不支持的 numpy op：{op}")


def run_calls(calls: Sequence[dict], limit: int = MAX_CALLS) -> List[dict]:
    results = []
    for call in list(calls)[:limit]:
        if not isinstance(call, dict):
            continue
        results.append(run_tool(call))
    return results


def format_results(results: Sequence[dict]) -> str:
    if not results:
        return ""
    lines = []
    for result in results:
        if result.get("ok"):
            lines.append(f"[{result['id']}] ok: {result['result']}")
        else:
            lines.append(f"[{result['id']}] error: {result.get('error', '未知错误')}")
    return "\n".join(lines)
