"""Run the tests many times on made-up data and count how often they are right.

A test at 5 % should raise a false alarm about 5 times in 100 when there is
nothing to find, and should find a strong relation almost every time. These
tests count that on 200 data sets per case. The bounds are wide enough that a
correct test passes, and narrow enough that a broken one (one that always says
yes, or never does) fails. The seeds are fixed, so the counts are the same on
every run.

The full study is checked the same way, more slowly, by examples/monte_carlo.py.
"""

import numpy as np

import cointegration
import unit_root

REPEATS = 200
N = 500


# Two independent random walks: nothing to find.
def unrelated(generator):
    return np.cumsum(generator.normal(size=(N, 2)), axis=0)


# y = 1.5 x + a gap that keeps 80 % of itself each period: one relation to find.
def tied(generator):
    x = np.cumsum(generator.normal(size=N))
    gap = np.zeros(N)
    shocks = generator.normal(size=N)
    for t in range(1, N):
        gap[t] = 0.8 * gap[t - 1] + shocks[t]
    return np.column_stack([1.5 * x + gap, x])


# The share of data sets on which a test says yes.
def rate(make, says_yes, seed):
    generator = np.random.default_rng(seed)
    return sum(says_yes(make(generator)) for _ in range(REPEATS)) / REPEATS


# Engle-Granger says yes at 5 %.
def engle_granger_yes(levels):
    return cointegration.engle_granger(levels[:, 0], levels[:, 1])["verdict"]["rejected"]


# Johansen finds at least one relation at 5 %, with one lagged change.
def johansen_yes(levels):
    return cointegration.johansen(levels, 1)["rank"] > 0


def test_engle_granger_false_alarms_are_near_five_percent():
    assert 0.02 <= rate(unrelated, engle_granger_yes, seed=1) <= 0.09


def test_johansen_false_alarms_are_near_five_percent():
    assert 0.02 <= rate(unrelated, johansen_yes, seed=2) <= 0.09


def test_engle_granger_finds_a_real_relation():
    assert rate(tied, engle_granger_yes, seed=3) >= 0.95


def test_johansen_finds_a_real_relation():
    assert rate(tied, johansen_yes, seed=4) >= 0.95


def test_the_hedge_ratio_is_found():
    generator = np.random.default_rng(5)
    slopes = [cointegration.long_run(*tied(generator).T)["b"] for _ in range(50)]

    assert abs(np.median(slopes) - 1.5) < 0.01


def test_the_sequential_adf_calls_some_random_walks_stationary():
    # A known limit of running up to three ADF tests in a row: more false alarms
    # than the 5 % of one test. Measured here so the README can state it.
    generator = np.random.default_rng(6)
    walks = [np.cumsum(generator.normal(size=N)) for _ in range(100)]
    share = sum(unit_root.integration_order(walk, "W")["order"] == "I(0)" for walk in walks) / len(walks)

    assert 0.05 <= share <= 0.20
