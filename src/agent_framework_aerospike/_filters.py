from __future__ import annotations

import math
from collections.abc import Mapping

from aerospike_sdk import Exp
from agent_framework import Filter, FilterGroup

_COMPARISONS = {
    "eq": "eq",
    "ne": "ne",
    "gt": "gt",
    "gte": "ge",
    "lt": "lt",
    "lte": "le",
}


def _scalar_bin(name, value):
    if isinstance(value, bool):
        return Exp.bool_bin(name)
    if isinstance(value, int):
        return Exp.int_bin(name)
    if isinstance(value, float) and math.isfinite(value):
        return Exp.float_bin(name)
    if isinstance(value, str):
        return Exp.string_bin(name)
    raise NotImplementedError(f"Unsupported filter value type: {type(value).__name__}")


def _numeric_compare(name, value, op, kind):
    if kind == "int" and isinstance(value, float):
        if op == "eq":
            if not value.is_integer():
                return Exp.val(False)
            value = int(value)
        else:
            value, op = {
                "gt": (math.floor(value) + 1, "gte"),
                "gte": (math.ceil(value), "gte"),
                "lt": (math.ceil(value) - 1, "lte"),
                "lte": (math.floor(value), "lte"),
            }[op]
    if kind == "int":
        if value < -(2**63) or value >= 2**63:
            return Exp.val(
                (value < 0 and op in ("gt", "gte"))
                or (value > 0 and op in ("lt", "lte"))
            )
        literal = value
    else:
        literal = float(value)
        if isinstance(value, int) and literal != value:
            if op == "eq":
                return Exp.val(False)
            if op in ("gt", "gte"):
                op = "gte" if literal > value else "gt"
            else:
                op = "lte" if literal < value else "lt"
    return getattr(Exp, _COMPARISONS[op])(
        getattr(Exp, kind + "_bin")(name), Exp.val(literal)
    )


def _compare(name, value, op):
    _scalar_bin(name, value)
    if op == "ne":
        return Exp.not_(_compare(name, value, "eq"))
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        clauses = []
        for kind, particle in (("int", 1), ("float", 2)):
            clauses.extend(
                [
                    Exp.eq(Exp.bin_type(name), Exp.val(particle)),
                    _numeric_compare(name, value, op, kind),
                ]
            )
        return Exp.cond([*clauses, Exp.val(False)])
    particle = 17 if isinstance(value, bool) else 3
    predicate = getattr(Exp, _COMPARISONS[op])(_scalar_bin(name, value), Exp.val(value))
    return Exp.cond(
        [Exp.eq(Exp.bin_type(name), Exp.val(particle)), predicate, Exp.val(False)]
    )


def _combine(expressions, operator):
    if not expressions:
        return Exp.val(operator == "and")
    return (
        expressions[0]
        if len(expressions) == 1
        else getattr(Exp, operator + "_")(expressions)
    )


def translate_filter(expression, fields: Mapping[str, str] | None = None):
    if expression is None:
        return None
    if isinstance(expression, FilterGroup):
        parts = [translate_filter(child, fields) for child in expression.filters]
        return (
            Exp.not_(parts[0])
            if expression.operator == "not"
            else _combine(parts, expression.operator)
        )
    if not isinstance(expression, Filter):
        raise TypeError("Expected a portable Filter or FilterGroup")
    name, op, value = expression.field_name, expression.operator, expression.value
    if "." in name:
        raise NotImplementedError("Nested filter paths are unsupported")
    if fields is not None:
        if name not in fields:
            raise ValueError(f"Unknown filter field: {name}")
        name = fields[name]
    if op == "exists":
        return Exp.bin_exists(name)
    if op in _COMPARISONS:
        predicate = _compare(name, value, op)
    elif op == "between":
        predicate = _combine(
            [_compare(name, value[0], "gte"), _compare(name, value[1], "lte")], "and"
        )
    elif op in ("in", "not_in"):
        predicate = _combine([_compare(name, item, "eq") for item in value], "or")
        if op == "not_in":
            predicate = Exp.not_(predicate)
    elif op in ("contains", "contains_any", "contains_all"):
        values = [value] if op == "contains" else value
        for item in values:
            _scalar_bin(name, item)
        predicate = _combine(
            [Exp.in_list(Exp.val(item), Exp.list_bin(name)) for item in values],
            "and" if op == "contains_all" else "or",
        )
        predicate = Exp.cond(
            [Exp.eq(Exp.bin_type(name), Exp.val(20)), predicate, Exp.val(False)]
        )
    else:
        raise NotImplementedError(f"Unsupported filter operator: {op}")
    return Exp.cond([Exp.bin_exists(name), predicate, Exp.val(False)])
