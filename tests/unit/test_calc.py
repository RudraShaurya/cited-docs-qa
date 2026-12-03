import pytest

from app.agent.calc import CalcError, evaluate


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("38 * 26.44", 1004.72),
        ("(26.44 - 23.23) / 23.23 * 100", 13.818338),
        ("percent_change(23.23, 26.44)", 13.818338),
        ("round(percent_change(882.80, 1004.90), 2)", 13.83),
        ("2 ** 10", 1024),
        ("-4 + 10 // 3", -1),
        ("max(4, 7, 2) - min(3, 1)", 6),
        ("0.1 + 0.2", 0.3),
    ],
)
def test_arithmetic(expression, expected):
    assert evaluate(expression) == expected


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("days_between('2024-07-01', '2026-07-01')", 730),
        ("date('2026-07-01') - date('2024-07-01')", 730),
        ("add_days('2024-02-27', 3)", "2024-03-01"),
        ("add_weeks('2026-01-01', 12)", "2026-03-26"),
        ("add_months('2024-01-31', 1)", "2024-02-29"),
        ("add_months('2025-11-15', 14)", "2027-01-15"),
        ("days_between('2024-07-01', '2026-07-01') / 7", 104.285714),
    ],
)
def test_dates(expression, expected):
    assert evaluate(expression) == expected


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('echo hi')",
        "().__class__.__bases__",
        "open('secrets.txt')",
        "x + 1",
        "[1, 2, 3]",
        "lambda: 1",
        "round(x=1)",
        "'a' * 3",
        "True + 1",
        "9 ** 9 ** 9",
        "10 ** 200",
        "1 / 0",
        "(-8) ** 0.5",
        "date('not a date')",
        "percent_change(0, 5)",
        "1 +",
        "1" + " + 1" * 200,
    ],
)
def test_rejects_unsafe_or_invalid_input(expression):
    with pytest.raises(CalcError):
        evaluate(expression)
