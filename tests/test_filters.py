import pytest
from aerospike_sdk import Exp
from agent_framework import Filter, FilterGroup

from agent_framework_aerospike._filters import translate_filter


def encoded(expression):
    return expression.base64()


@pytest.mark.parametrize(
    "op,native",
    [
        ("eq", "eq"),
        ("ne", "ne"),
        ("gt", "gt"),
        ("gte", "ge"),
        ("lt", "lt"),
        ("lte", "le"),
    ],
)
def test_comparison(op, native):
    actual = translate_filter(Filter("age", op, 4), {"age": "years"})
    assert "years" in actual._debug_inner()
    compare = Exp.eq if op == "ne" else getattr(Exp, native)
    expected = Exp.cond(
        [
            Exp.eq(Exp.bin_type("years"), Exp.val(1)),
            compare(Exp.int_bin("years"), Exp.val(4)),
            Exp.eq(Exp.bin_type("years"), Exp.val(2)),
            compare(Exp.float_bin("years"), Exp.val(4.0)),
            Exp.val(False),
        ]
    )
    if op == "ne":
        expected = Exp.not_(expected)
    assert encoded(actual) == encoded(
        Exp.cond([Exp.bin_exists("years"), expected, Exp.val(False)])
    )


@pytest.mark.parametrize(
    "value,kind", [(True, "bool"), ('a" or true', "string"), (1.5, "float")]
)
def test_scalar_types(value, kind):
    predicate = Exp.eq(getattr(Exp, kind + "_bin")("x"), Exp.val(value))
    if kind == "float":
        predicate = Exp.cond(
            [
                Exp.eq(Exp.bin_type("x"), Exp.val(1)),
                Exp.val(False),
                Exp.eq(Exp.bin_type("x"), Exp.val(2)),
                predicate,
                Exp.val(False),
            ]
        )
    else:
        predicate = Exp.cond(
            [
                Exp.eq(Exp.bin_type("x"), Exp.val(17 if kind == "bool" else 3)),
                predicate,
                Exp.val(False),
            ]
        )
    expected = Exp.cond([Exp.bin_exists("x"), predicate, Exp.val(False)])
    assert encoded(translate_filter(Filter("x", "eq", value))) == encoded(expected)


def test_groups():
    a, b = Filter("a", "eq", 1), Filter("b", "eq", 2)
    for name in ("and", "or"):
        expected = getattr(Exp, name + "_")([translate_filter(a), translate_filter(b)])
        assert encoded(translate_filter(FilterGroup(name, [a, b]))) == encoded(expected)
    assert encoded(translate_filter(FilterGroup("not", [a]))) == encoded(
        Exp.not_(translate_filter(a))
    )


@pytest.mark.parametrize(
    "op,value",
    [
        ("in", [1, 2]),
        ("not_in", [1, 2]),
        ("contains", "x"),
        ("contains_any", ["x", "y"]),
        ("contains_all", ["x", "y"]),
        ("between", [1, 2]),
        ("exists", None),
    ],
)
def test_membership_and_between(op, value):
    assert translate_filter(Filter("x", op, value)).base64()


@pytest.mark.parametrize(
    "op,value",
    [
        ("contains_text", "text"),
        ("starts_with", "x"),
        ("ends_with", "x"),
        ("is_null", None),
        ("is_not_null", None),
        ("aerospike.custom", 1),
    ],
)
def test_unsupported(op, value):
    with pytest.raises(NotImplementedError, match=op):
        translate_filter(Filter("x", op, value))


def test_unknown_field():
    with pytest.raises(ValueError, match="Unknown"):
        translate_filter(Filter("secret", "eq", 1), {"known": "known"})


def test_nested_path_refused():
    with pytest.raises(NotImplementedError, match="path"):
        translate_filter(Filter("data.nested", "eq", 1))


def test_empty_and_absent():
    assert translate_filter(None) is None
    assert translate_filter(Filter("x", "in", [])).base64()
    assert translate_filter(Filter("x", "contains_all", [])).base64()
