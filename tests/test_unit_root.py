"""Tests for unit_root.py: the sequential ADF strategy.

Each series is built from a formula, so whether it wanders is known in advance.
"""

import numpy as np
import pytest

import tables
import unit_root


def test_max_lag_is_schwert_rounded_down_as_eviews():
    # EViews prints maxlag=11 for 95 observations and 35 for about 7,960.
    assert unit_root.max_lag(95) == 11
    assert unit_root.max_lag(7960) == 35


def test_a_random_walk_is_i1_and_keeps_no_constant(random_walk):
    # The sequential strategy runs up to three tests, so it wrongly calls about
    # 1 pure random walk in 10 stationary (see tests/test_known_answers.py).
    # Seed 1 is one of those; the fixture's default seed 0 is not.
    one = unit_root.integration_order(random_walk(n=1000, seed=0), "RW")

    assert one["order"] == "I(1)"
    assert one["levels"]["retained"]["model"] == 1
    assert one["drift_or_trend"] is False


def test_a_walk_with_a_drift_keeps_its_constant():
    # Each step adds 0.5 on average: a drift, which case 2 of Johansen does not allow for.
    generator = np.random.default_rng(3)
    walk = np.cumsum(0.5 + generator.normal(size=1000))

    one = unit_root.integration_order(walk, "DRIFT")

    assert one["levels"]["retained"]["model"] in (2, 3)
    assert one["drift_or_trend"] is True


def test_a_mean_reverting_series_is_i0(stationary_series):
    one = unit_root.integration_order(stationary_series(n=1000, seed=0), "AR")

    assert one["order"] == "I(0)"
    assert one["drift_or_trend"] is False


def test_the_strategy_starts_at_model_3_and_goes_down_in_order(random_walk):
    sequence = unit_root.adf_sequential(random_walk(n=500, seed=2))

    tried = [one["model"] for one in sequence["tried"]]

    assert tried == [3, 2, 1][: len(tried)]
    assert sequence["retained"] is sequence["tried"][-1]


def test_the_dickey_fuller_table_is_used_while_the_unit_root_stands(random_walk):
    first = unit_root.adf_sequential(random_walk(n=500, seed=2))["tried"][0]

    assert first["unit_root"] is True
    trend = first["checks"][0]
    assert trend["term"] == "trend"
    assert trend["source"]["table"] == "dickey-fuller"
    # About 500 observations: the T=500 row of the table, 2.78 at 5%.
    assert trend["threshold"] == 2.78


def test_the_normal_law_is_used_once_the_unit_root_is_rejected(stationary_series):
    first = unit_root.adf_sequential(stationary_series(n=1000, seed=0))["tried"][0]

    assert first["unit_root"] is False
    assert first["checks"][0]["source"]["table"] == "normal"
    assert first["checks"][0]["threshold"] == unit_root.NORMAL_5


def test_missing_values_are_refused():
    with pytest.raises(unit_root.UnitRootProblem):
        unit_root.adf_model([1.0, np.nan] + [1.0] * 100, 1)


def test_the_dickey_fuller_rows_are_the_closest_tabulated_size():
    assert tables.df_row(tables.DF_TERMS["model 3 trend"], 95)["row"] == 100
    assert tables.df_row(tables.DF_TERMS["model 2 constant"], 323)["5%"] == 2.53
    assert tables.df_row(tables.DF_TERMS["model 3 constant"], 7960)["row"] == "inf"
