"""Shared setup for the tests.

Two jobs:

  1. Make the cointegration scripts importable, so a test can say
     `import data` rather than working out a path.
  2. Build small fake series whose right answer we already know, so a test can
     check the code finds it.

The tests never read real prices. Every series here is built from a
formula, which is the point: if we made the data, we know what the answer has
to be, so a passing test means the code is right and not just consistent.

Run them from the project folder with:

    python -m pytest
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# The scripts live in src/, next to this folder.
SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC))


# Build a date column of plain weekdays, which is close enough to a trading week.
def trading_days(n):
    """Return n business days starting at the beginning of 2011."""
    return pd.bdate_range("2011-01-03", periods=n)


# A random walk: today is yesterday plus a random step. This is I(1) by construction.
@pytest.fixture
def random_walk():
    """Return a function that builds a random walk of length n.

    A random walk never settles at a level, so a stationarity test should fail
    to reject on the levels. Its first difference is pure noise, so the same
    test should reject easily on the differences. That is the definition of
    I(1), and it is what a price series usually looks like.

    The seed makes it the same walk every run, so a test cannot pass one day
    and fail the next.
    """

    # Build one random walk from a seed.
    def build(n=1000, seed=0, start=100.0, step=1.0):
        generator = np.random.default_rng(seed)
        steps = generator.normal(scale=step, size=n)
        return start + np.cumsum(steps)

    return build


# An AR(1) series that pulls back to its mean. This is I(0) by construction.
@pytest.fixture
def stationary_series():
    """Return a function that builds a series which always comes back.

    Each day is half of yesterday plus noise, so it is pulled towards zero
    instead of wandering. A stationarity test should reject the unit root on
    the levels. This is the opposite of the random walk above, and it is what
    a tradeable spread should look like.
    """

    # Build one series that keeps coming back to zero.
    def build(n=1000, seed=0, phi=0.5):
        generator = np.random.default_rng(seed)
        noise = generator.normal(size=n)
        series = np.zeros(n)
        for i in range(1, n):
            series[i] = phi * series[i - 1] + noise[i]
        return series

    return build


# Two series tied together: y is 2 times x plus small noise, so they cannot drift apart.
@pytest.fixture
def cointegrated_pair():
    """Return a function building two series that are genuinely cointegrated.

    x is a random walk, so it wanders. y is 2 times x plus a little noise, so
    it wanders in exactly the same way. Neither series is stationary on its
    own, but the gap between y and 2x is, which is what cointegration means.

    The known answers: the long-run slope must come back near 2.0, and both
    the Engle-Granger and the Johansen test must find the relationship.
    """

    # Build y = beta * x + noise, where x is a random walk.
    def build(n=1000, seed=0, beta=2.0, noise=0.5):
        generator = np.random.default_rng(seed)
        x = 100.0 + np.cumsum(generator.normal(size=n))
        y = beta * x + generator.normal(scale=noise, size=n)
        return y, x

    return build


# Two unrelated random walks. Any test that finds a relationship here is wrong.
@pytest.fixture
def independent_pair():
    """Return a function building two series with nothing to do with each other.

    Both wander, but for different reasons and with different random numbers.
    There is no relationship to find, so both cointegration tests should fail
    to reject, and the VECM should be skipped.

    This is the control that catches a test which says yes to everything.
    """

    # Build two random walks from different random numbers.
    def build(n=1000, seed=0):
        first = np.random.default_rng(seed)
        second = np.random.default_rng(seed + 1000)
        y = 100.0 + np.cumsum(first.normal(size=n))
        x = 100.0 + np.cumsum(second.normal(size=n))
        return y, x

    return build


# Wrap two arrays into the date-plus-columns table the code expects.
@pytest.fixture
def as_panel():
    """Return a function turning plain arrays into the table shape we use."""

    # Put the arrays side by side under a date column.
    def build(columns):
        """columns is a dict of {ticker: array}. All arrays must be the same length."""
        lengths = {len(values) for values in columns.values()}
        if len(lengths) != 1:
            raise ValueError(f"columns have different lengths: {lengths}")
        n = lengths.pop()
        table = pd.DataFrame({"date": trading_days(n)})
        for ticker, series in columns.items():
            table[ticker] = series
        return table

    return build
