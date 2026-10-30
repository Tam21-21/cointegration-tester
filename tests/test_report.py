"""Tests for report.py: the report says what the result says, and nothing else."""

import re

import numpy as np
import pandas as pd
import pytest

import report
import run

# The long dash the project never uses, built from its code so it never appears in this file.
LONG_DASH = chr(0x2014)


# Wrap series from a formula into a price table.
def prices(columns):
    n = len(next(iter(columns.values())))
    panel = pd.DataFrame({"date": pd.bdate_range("2011-01-03", periods=n)})
    for name, values in columns.items():
        panel[name] = np.exp(np.asarray(values) / 100)
    return panel


# A finished case A study on a pair built to be cointegrated.
@pytest.fixture
def case_a(cointegrated_pair):
    y, x = cointegrated_pair(n=800, seed=0)
    return run.study(prices({"Y": y, "X": x}), ["Y", "X"])


# A finished case B study where y = x1 + x2 + noise.
@pytest.fixture
def case_b():
    generator = np.random.default_rng(4)
    x1 = 100 + np.cumsum(generator.normal(size=1000))
    x2 = 100 + np.cumsum(generator.normal(size=1000))
    y = x1 + x2 + generator.normal(scale=0.5, size=1000)
    return run.study(prices({"Y": y, "X1": x1, "X2": x2}), ["Y", "X1", "X2"])


# A finished study on two unrelated random walks.
@pytest.fixture
def unrelated(independent_pair):
    y, x = independent_pair(n=800, seed=0)
    return run.study(prices({"Y": y, "X": x}), ["Y", "X"])


# The level-two headings of a report, in order.
def headings(text):
    return [line for line in text.splitlines() if line.startswith("## ")]


def test_case_a_has_every_section_in_order(case_a):
    found = headings(report.build(case_a))

    expected = [
        "## Are the series stationary?",
        "## How many lags?",
        "## Long-run relation (least squares)",
        "## Engle-Granger cointegration test",
        "## Johansen cointegration test",
        "## Verdict",
        "## One-equation error correction model (Engle-Granger, step 2)",
        "## Vector error correction model (VECM)",
        "## Granger causality",
        "## Conclusion",
    ]
    assert found == expected


def test_case_b_puts_johansen_before_the_pairs(case_b):
    found = headings(report.build(case_b))

    assert found.index("## Johansen cointegration test") < found.index("## Engle-Granger on each pair")
    assert found[-1] == "## Conclusion"


def test_no_raw_python_value_or_internal_label_reaches_the_report(case_a, case_b, unrelated):
    for result in (case_a, case_b, unrelated):
        text = report.build(result)
        # Whole words only: "nan" is inside "Hannan-Quinn".
        for word in ["None", "nan", "True", "False"]:
            assert not re.search(rf"\b{word}\b", text), f"{word!r} found in the report"
        for label in ["all the others", "five_minutes", LONG_DASH]:
            assert label not in text, f"{label!r} found in the report"


def test_the_numbers_in_the_report_are_the_result_numbers(case_b):
    text = report.build(case_b)

    assert report.number(case_b["johansen"]["tests"][0]["trace"]) in text
    assert report.number(case_b["model"]["relations"][0]["series"][0]["alpha"]) in text


def test_equation_writes_the_signs_right():
    relation = {"coefficients": [1.0, -1.4, 0.74], "constant": -4.78}

    assert report.equation(["Y", "A", "B"], relation) == "Y = 4.7800 + 1.4000 A - 0.7400 B"


def test_the_chart_is_drawn(tmp_path, case_a):
    path = tmp_path / "chart.png"

    report.chart(case_a, path)

    assert path.stat().st_size > 0


def test_dropped_dates_and_a_lowered_minimum_are_written_in_the_report(case_a):
    case_a["settings"] = {"dropped_rows": 3, "min_rows": 100, "min_rows_default": 250}

    text = report.build(case_a)

    assert "3 date(s) of the file were left out" in text
    assert "lowered on purpose to 100" in text
