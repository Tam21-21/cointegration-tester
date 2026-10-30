"""Tests for models.py: the half-life, the models and their causality tests.

The series are built from formulas, so who closes the gap and who leads whom
is known before the code runs.
"""

import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa.stattools import grangercausalitytests

import cointegration
import models


# Two series tied by y - x: y closes the gap, x widens it, and the gap still closes overall.
def adjusting_pair(n=3000, seed=0):
    generator = np.random.default_rng(seed)
    y, x = np.zeros(n), np.zeros(n)
    for t in range(1, n):
        gap = y[t - 1] - x[t - 1]
        common = generator.normal()
        y[t] = y[t - 1] - 0.2 * gap + common + 0.5 * generator.normal()
        x[t] = x[t - 1] - 0.1 * gap + common + 0.5 * generator.normal()
    return np.column_stack([y, x])


# Two random walks where today's change in x moves y tomorrow.
def leading_pair(n=1000, seed=0):
    generator = np.random.default_rng(seed)
    dx = generator.normal(size=n)
    dy = generator.normal(size=n)
    dy[1:] += 0.5 * dx[:-1]
    return np.column_stack([np.cumsum(dy), np.cumsum(dx)])


def test_the_half_life_of_a_half_is_one_period():
    assert models.half_life(0.5) == pytest.approx(1.0)


def test_no_half_life_when_the_gap_does_not_shrink():
    for factor in (1.0, 1.2, -1.0, -1.5):
        assert models.half_life(factor) is None


def test_a_gap_that_flips_sign_but_shrinks_still_has_a_half_life():
    # Half of the gap survives each period, with its sign flipped: its size halves each period.
    assert models.half_life(-0.5) == pytest.approx(1.0)
    assert models.half_life(0.0) == 0.0


def test_the_half_life_of_a_known_gamma():
    # gamma = -0.141051: half the gap closes in about 4.6 periods, not 1/0.141 = 7.
    assert models.half_life(1 - 0.141051) == pytest.approx(4.56, abs=0.01)


def test_the_sign_rule_finds_the_series_that_widens_the_gap():
    result = models.vecm(adjusting_pair(), 0, 1, ["Y", "X"])
    y, x = result["relations"][0]["series"]

    # Both alphas are negative, yet only Y closes the gap: X enters the gap with a minus sign.
    assert y["alpha"] < 0 and x["alpha"] < 0
    assert y["closes_gap"] is True and y["significant"] is True
    assert x["closes_gap"] is False and x["significant"] is True
    # Overall the gap shrinks by about 10% a period, a half-life near 6.6 periods.
    assert result["gap_speed"][0][0] == pytest.approx(-0.1, abs=0.03)
    assert result["gap_half_lives"][0] == pytest.approx(6.6, abs=2.0)


def test_the_ecm_keeps_the_version_with_the_lower_aic(cointegrated_pair):
    y, x = cointegrated_pair(n=800, seed=0)
    residual = cointegration.long_run(y, x)["residuals"]

    result = models.ecm(y, x, residual, 2, ["Y", "X"])

    assert [one["lags"] for one in result["candidates"]] == [0, 2]
    assert result["kept"]["aic"] == min(one["aic"] for one in result["candidates"])


def test_the_ecm_finds_the_pull_back(cointegrated_pair):
    y, x = cointegrated_pair(n=800, seed=0)
    residual = cointegration.long_run(y, x)["residuals"]

    kept = models.ecm(y, x, residual, 1, ["Y", "X"])["kept"]

    # Here the gap is pure noise, so almost all of it closes within one period.
    assert kept["gamma"] == pytest.approx(-1.0, abs=0.1)
    assert kept["gamma_p"] < 0.05
    assert kept["half_life"] < 1


def test_a_var_on_changes_with_no_lag_is_not_fitted(independent_pair):
    y, x = independent_pair(n=500, seed=0)

    result = models.var_changes(np.column_stack([y, x]), 0, ["Y", "X"])

    assert result["fitted"] is False
    assert "p-1 = 0" in result["why"]


def test_granger_finds_a_planted_lead():
    result = models.var_changes(leading_pair(), 1, ["Y", "X"])
    tests = {(one["causing"], one["caused"]): one for one in result["granger"]}

    assert tests[("X", "Y")]["significant"] is True
    assert tests[("Y", "X")]["significant"] is False


def test_granger_on_changes_equals_the_statsmodels_pairwise_test():
    levels = leading_pair()
    ours = [one for one in models.var_changes(levels, 1, ["Y", "X"])["granger"] if one["causing"] == "X"][0]

    changes = pd.DataFrame(np.diff(levels, axis=0), columns=["Y", "X"])
    pairwise = grangercausalitytests(changes[["Y", "X"]], maxlag=1)[1][0]["ssr_ftest"]

    assert ours["f"] == pytest.approx(pairwise[0])
    assert ours["p_value"] == pytest.approx(pairwise[1])


def test_the_vecm_has_no_short_run_test_without_lags(cointegrated_pair):
    y, x = cointegrated_pair(n=800, seed=0)

    assert models.vecm(np.column_stack([y, x]), 0, 1, ["Y", "X"])["granger"] == []


def test_the_vecm_short_run_test_with_lags(cointegrated_pair):
    y, x = cointegrated_pair(n=800, seed=0)

    tests = models.vecm(np.column_stack([y, x]), 2, 1, ["Y", "X"])["granger"]

    assert [(one["causing"], one["caused"]) for one in tests] == [("X", "Y"), ("Y", "X")]
    assert all(one["df"][0] == 2 for one in tests)


def test_residual_checks_give_three_tests_per_equation():
    noise = np.random.default_rng(0).normal(size=(500, 2))

    result = models.residual_checks(noise, ["A", "B"])

    assert [one["equation"] for one in result["equations"]] == ["A", "B"]
    for one in result["equations"]:
        for test in ("autocorrelation", "normality", "heteroskedasticity"):
            assert 0 <= one[test]["p_value"] <= 1
        # Pure noise has no leftover pattern.
        assert one["autocorrelation"]["p_value"] > 0.01
