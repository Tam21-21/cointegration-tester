"""Tests for run.py: counting the series and following the flowchart.

Two rules matter most here, because they decide what the report says:

  1. two series go to case A, three to twelve to case B, anything else is refused;
  2. the model follows the flowchart: VAR on the levels, VECM, or VAR on the changes.
"""

import json

import numpy as np
import pandas as pd
import pytest

import cointegration
import run


# Wrap series from a formula into a price table; logs then give the formula back, scaled.
def prices(columns):
    n = len(next(iter(columns.values())))
    panel = pd.DataFrame({"date": pd.bdate_range("2011-01-03", periods=n)})
    for name, values in columns.items():
        panel[name] = np.exp(np.asarray(values) / 100)
    return panel


# Three series where y = x1 + x2 + noise: one relation for the system.
def three_way(n=1000, seed=4):
    generator = np.random.default_rng(seed)
    x1 = 100 + np.cumsum(generator.normal(size=n))
    x2 = 100 + np.cumsum(generator.normal(size=n))
    return {"Y": x1 + x2 + generator.normal(scale=0.5, size=n), "X1": x1, "X2": x2}


@pytest.mark.parametrize("names", [["A"], [f"S{i}" for i in range(13)], ["A", "B", "A"]])
def test_counting_refuses_what_the_tests_cannot_handle(names):
    with pytest.raises(cointegration.CointegrationProblem):
        run.check_count(names)


def test_two_series_follow_case_a(cointegrated_pair):
    y, x = cointegrated_pair(n=800, seed=0)

    result = run.study(prices({"Y": y, "X": x}), ["Y", "X"])

    assert result["case"] == "A"
    assert result["verdicts"]["engle_granger"] is True
    assert result["model"]["kind"] == "vecm"
    assert "ecm" in result


def test_three_series_follow_case_b():
    columns = three_way()

    result = run.study(prices(columns), ["Y", "X1", "X2"])

    assert result["case"] == "B"
    assert result["johansen"]["rank"] == 1
    assert [one["x"] for one in result["pairs"]] == ["X1", "X2"]
    assert result["model"]["kind"] == "vecm"


def test_an_unrelated_pair_gets_a_var_on_the_changes(independent_pair):
    y, x = independent_pair(n=800, seed=0)

    result = run.study(prices({"Y": y, "X": x}), ["Y", "X"])

    assert result["model"]["kind"] == "var_changes"
    assert "ecm" not in result


def test_stationary_series_get_a_var_on_the_levels(stationary_series):
    result = run.study(
        prices({"A": stationary_series(n=800, seed=0), "B": stationary_series(n=800, seed=7)}), ["A", "B"]
    )

    assert result["branch"] == "stationary"
    assert result["model"]["kind"] == "var_levels"


def test_a_clash_studies_the_cointegrated_pair_on_its_own(monkeypatch, cointegrated_pair, random_walk):
    # Force Johansen to find no relation, while Engle-Granger finds Y and X tied.
    original = cointegration.johansen

    # The real Johansen test, with its rank forced to 0.
    def no_relation(levels, k):
        result = original(levels, k)
        result["rank"] = 0
        return result

    monkeypatch.setattr(cointegration, "johansen", no_relation)
    y, x = cointegrated_pair(n=800, seed=0)
    columns = {"Y": y, "X": x, "Z": random_walk(n=800, seed=5)}

    result = run.study(prices(columns), ["Y", "X", "Z"])

    assert result["verdicts"]["clash"] is True
    assert result["model"]["kind"] == "none"
    assert [one["series"] for one in result["pair_studies"]] == [["Y", "X"]]
    # On its own, the pair keeps Engle-Granger's relation and gets its VECM.
    assert result["pair_studies"][0]["model"]["kind"] == "vecm"


def test_the_result_is_saved_as_report_json_and_chart(tmp_path, cointegrated_pair):
    y, x = cointegrated_pair(n=600, seed=0)
    result = run.study(prices({"Y": y, "X": x}), ["Y", "X"])

    report_path, json_path, chart_path = run.save(result, "test_pair", folder=tmp_path)

    reloaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert reloaded["model"]["kind"] == "vecm"
    assert "chart" not in reloaded
    assert "statsmodels" in reloaded["run"]
    assert report_path.read_text(encoding="utf-8").startswith("# Cointegration study: Y, X")
    assert chart_path.stat().st_size > 0


def test_the_period_unit_is_read_from_the_dates():
    assert run.period_unit(pd.bdate_range("2011-01-03", periods=50)) == "day"
    assert run.period_unit(pd.date_range("2011-01-01", periods=50, freq="MS")) == "month"
    assert run.period_unit(pd.date_range("2011-01-07", periods=50, freq="W-FRI")) == "week"
    assert run.period_unit(pd.date_range("2012-01-03 14:30", periods=50, freq="min")) == "minute"
    assert run.period_unit(pd.date_range("2012-01-03 14:30", periods=50, freq="5min")) == "five_minutes"
    assert run.period_unit(pd.date_range("2012-01-03 14:30", periods=50, freq="h")) == "hour"
    assert run.period_unit(pd.date_range("2012-01-03 14:30", periods=50, freq="15min")) == "period"


def test_intraday_dates_keep_their_time_of_day(cointegrated_pair):
    y, x = cointegrated_pair(n=600, seed=0)
    panel = prices({"Y": y, "X": x})
    panel["date"] = pd.date_range("2024-01-02 09:30", periods=600, freq="min")

    result = run.study(panel, ["Y", "X"])

    assert result["unit"] == "minute"
    assert result["start"] == "2024-01-02 09:30"
    assert result["end"] == "2024-01-02 19:29"
