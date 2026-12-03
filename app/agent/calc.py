"""A small, safe calculator for the agent's `calculate` tool.

Expressions are parsed with `ast` and evaluated by walking an allow-list of
node types, so nothing in the input can reach Python's `eval`, attributes,
names or imports. Dates are supported through explicit functions only.
"""

import ast
import calendar
import operator
from datetime import date

MAX_EXPRESSION_LENGTH = 300
MAX_EXPONENT = 100
MAX_MAGNITUDE = 1e15


class CalcError(ValueError):
    pass


def _as_date(value) -> date:
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError:
            pass
    raise CalcError(f"Expected a date like '2024-07-01', got {value!r}")


def _as_number(value) -> float | int:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise CalcError(f"Expected a number, got {value!r}")
    return value


def _add_months(d, months) -> date:
    d, months = _as_date(d), int(_as_number(months))
    month_index = d.month - 1 + months
    year, month = d.year + month_index // 12, month_index % 12 + 1
    day = min(d.day, calendar.monthrange(year, month)[1])
    return date(year, month, day)


def _percent_change(old, new) -> float:
    old, new = _as_number(old), _as_number(new)
    if old == 0:
        raise CalcError("percent_change is undefined when the old value is 0")
    return (new - old) / old * 100


def _round(value, digits=0):
    return round(_as_number(value), int(_as_number(digits)))


FUNCTIONS = {
    "date": _as_date,
    "days_between": lambda a, b: (_as_date(b) - _as_date(a)).days,
    "add_days": lambda d, n: date.fromordinal(_as_date(d).toordinal() + int(_as_number(n))),
    "add_weeks": lambda d, n: date.fromordinal(_as_date(d).toordinal() + 7 * int(_as_number(n))),
    "add_months": _add_months,
    "percent_change": _percent_change,
    "round": _round,
    "min": lambda *xs: min(_as_number(x) for x in xs),
    "max": lambda *xs: max(_as_number(x) for x in xs),
    "abs": lambda x: abs(_as_number(x)),
}

_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY = {ast.USub: operator.neg, ast.UAdd: operator.pos}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, int | float | str):
            raise CalcError(f"Unsupported value: {node.value!r}")
        return node.value

    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_as_number(_eval(node.operand)))

    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        left, right = _eval(node.left), _eval(node.right)
        # The one date operation allowed without a function: date - date = days.
        if isinstance(node.op, ast.Sub) and isinstance(left, date) and isinstance(right, date):
            return (left - right).days
        left, right = _as_number(left), _as_number(right)
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT:
            raise CalcError(f"Exponent too large (max {MAX_EXPONENT})")
        try:
            result = _BINARY[type(node.op)](left, right)
        except ZeroDivisionError as exc:
            raise CalcError("Division by zero") from exc
        except OverflowError as exc:
            raise CalcError("Result out of range") from exc
        # Checked at every step so nested powers can't build huge intermediates.
        if isinstance(result, complex) or abs(result) > MAX_MAGNITUDE:
            raise CalcError("Result out of range")
        return result

    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        if node.func.id not in FUNCTIONS:
            raise CalcError(f"Unknown function {node.func.id!r}. Allowed: {sorted(FUNCTIONS)}")
        if node.keywords:
            raise CalcError("Keyword arguments are not supported")
        args = [_eval(arg) for arg in node.args]
        try:
            return FUNCTIONS[node.func.id](*args)
        except TypeError as exc:
            raise CalcError(f"Wrong number of arguments for {node.func.id}()") from exc
        except (OverflowError, ValueError) as exc:
            if isinstance(exc, CalcError):
                raise
            raise CalcError(f"{node.func.id}() failed: {exc}") from exc

    raise CalcError(f"Unsupported syntax: {type(node).__name__}")


def evaluate(expression: str) -> int | float | str:
    """Evaluate an expression. Numbers come back as int/float, dates as ISO strings."""
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise CalcError(f"Expression too long (max {MAX_EXPRESSION_LENGTH} characters)")
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as exc:
        raise CalcError(f"Could not parse expression: {exc.msg}") from exc

    result = _eval(tree)

    if isinstance(result, date):
        return result.isoformat()
    if isinstance(result, str):
        raise CalcError("Expression evaluated to text, not a number or date")
    if abs(result) > MAX_MAGNITUDE or result != result:  # result != result catches NaN
        raise CalcError("Result out of range")
    if isinstance(result, float):
        result = round(result, 6)
        if result.is_integer():
            return int(result)
    return result
