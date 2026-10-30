"""Tests for cointegration.py: lags, Engle-Granger and Johansen.

The Johansen function is checked against statsmodels' own VECM machinery, and
every test on relationships uses series where the answer is known.
"""

import numpy as np
import pytest
from statsmodels.tsa.adfvalues import mackinnoncrit
from statsmodels.tsa.stattools import coint
from statsmodels.tsa.vector_ar.vecm import VECM, _endog_matrices, _sij

import cointegration
import tables
from unit_root import max_lag


# Three series where y = x1 + x2 + noise: one relation that ties all three, which no pair can see.
def three_way(n=1000, seed=4):
    generator = np.random.default_rng(seed)
    x1 = np.cumsum(generator.normal(size=n))
    x2 = np.cumsum(generator.normal(size=n))
    y = x1 + x2 + generator.normal(scale=0.5, size=n)
    return np.column_stack([y, x1, x2])


def test_verdict_calls_a_10_percent_only_rejection_borderline():
    values = {"1%": -4.0, "5%": -3.4, "10%": -3.1}

    result = cointegration.verdict(-3.2, values, rejects_below=True)

    assert result == {"rejected_at": ["10%"], "rejected": False, "borderline": True}


def test_verdict_for_a_test_that_rejects_above():
    values = {"1%": 41.20, "5%": 35.19, "10%": 32.27}

    result = cointegration.verdict(40.0, values, rejects_below=False)

    assert result["rejected_at"] == ["5%", "10%"]
    assert result["rejected"] is True


@pytest.mark.parametrize("k", [0, 1, 3])
def test_johansen_equals_the_statsmodels_vecm_eigenvalues(k):
    levels = three_way()
    ours = cointegration.johansen(levels, k)

    _, changes, lagged_levels, lagged_changes = _endog_matrices(levels.T, None, None, k, "ci")
    if k == 0:
        lagged_changes = np.zeros((0, changes.shape[1]))
    theirs = np.sort(np.real(_sij(lagged_changes, changes, lagged_levels)[5]))[::-1][:3]

    assert [row["eigenvalue"] for row in ours["tests"]] == pytest.approx(theirs, abs=1e-10)


def test_the_relation_equals_the_statsmodels_vecm(cointegrated_pair):
    y, x = cointegrated_pair(n=800, seed=0)
    levels = np.column_stack([y, x])

    relation = cointegration.johansen(levels, 1)["relations"][0]
    fit = VECM(levels, k_ar_diff=1, coint_rank=1, deterministic="ci").fit()

    assert relation["coefficients"] == pytest.approx(fit.beta.ravel(), abs=1e-6)
    assert relation["constant"] == pytest.approx(fit.det_coef_coint[0, 0], abs=1e-6)


def test_johansen_finds_a_real_relationship(cointegrated_pair):
    y, x = cointegrated_pair(n=800, seed=0)

    assert cointegration.johansen(np.column_stack([y, x]), 1)["rank"] == 1


def test_johansen_finds_nothing_between_unrelated_walks(independent_pair):
    y, x = independent_pair(n=800, seed=0)

    assert cointegration.johansen(np.column_stack([y, x]), 1)["rank"] == 0


def test_a_three_way_relation_that_no_pair_can_see():
    levels = three_way()

    assert cointegration.johansen(levels, 1)["rank"] == 1
    assert cointegration.engle_granger(levels[:, 0], levels[:, 1])["verdict"]["rejected"] is False
    assert cointegration.engle_granger(levels[:, 0], levels[:, 2])["verdict"]["rejected"] is False


def test_more_than_twelve_series_is_refused():
    generator = np.random.default_rng(0)
    levels = np.cumsum(generator.normal(size=(300, 13)), axis=0)

    with pytest.raises(cointegration.CointegrationProblem) as raised:
        cointegration.johansen(levels, 0)

    assert "2 to 12" in str(raised.value)


def test_engle_granger_equals_statsmodels_coint(cointegrated_pair):
    y, x = cointegrated_pair(n=800, seed=0)

    ours = cointegration.engle_granger(y, x)
    statistic, p_value, _ = coint(y, x, trend="c", maxlag=max_lag(len(y)), autolag="aic")

    assert ours["statistic"] == pytest.approx(statistic)
    assert ours["p_value"] == pytest.approx(p_value)


def test_engle_granger_finds_a_real_relationship(cointegrated_pair):
    y, x = cointegrated_pair(n=800, seed=0)

    result = cointegration.engle_granger(y, x)

    assert result["verdict"]["rejected"] is True
    assert result["long_run"]["b"] == pytest.approx(2.0, abs=0.05)


def test_engle_granger_rejects_an_unrelated_pair(independent_pair):
    y, x = independent_pair(n=800, seed=0)

    assert cointegration.engle_granger(y, x)["verdict"]["rejected"] is False


def test_the_trap_judges_the_same_statistic_with_ordinary_adf_values(independent_pair):
    y, x = independent_pair(n=800, seed=0)

    result = cointegration.engle_granger(y, x)
    ordinary = mackinnoncrit(N=1, regression="n", nobs=result["n_obs"] - result["lags"] - 1)

    # One statistic, two tables: the ordinary ADF values are far less demanding.
    assert result["trap"]["critical_values"]["5%"] == pytest.approx(ordinary[1], abs=1e-6)
    assert result["trap"]["critical_values"]["5%"] > result["critical_values"]["5%"]


def test_choose_lags_never_returns_zero(independent_pair):
    y, x = independent_pair(n=500, seed=0)

    lags = cointegration.choose_lags(np.column_stack([y, x]))

    assert lags["p"] >= 1
    assert lags["k"] == lags["p"] - 1


def test_the_mhm_table_matches_an_eviews_output():
    # The 5% values an EViews output printed, for 3, 2 and 1 untied series.
    assert tables.MHM_TRACE[3][1] == pytest.approx(35.19275, abs=0.01)
    assert tables.MHM_TRACE[2][1] == pytest.approx(20.26184, abs=0.01)
    assert tables.MHM_TRACE[1][1] == pytest.approx(9.164546, abs=0.01)
    assert tables.MHM_MAX_EIG[3][1] == pytest.approx(22.29962, abs=0.01)
    assert tables.MHM_MAX_EIG[2][1] == pytest.approx(15.89210, abs=0.01)
