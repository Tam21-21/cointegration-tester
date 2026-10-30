"""Make the example price file, examples/prices.csv, from made-up series.

    python examples/make_example_data.py

The prices are invented, so the right answer is known before the study runs:

    TWIN_A, TWIN_B   tied together: the log of TWIN_A is 0.5 + 1.2 times the
                     log of TWIN_B plus a gap that keeps closing (each day 10 %
                     of it disappears, so half of it is gone in about 6.6 days).
                     The study should find cointegration.
    LONER            a random walk of its own. Tested with TWIN_A or TWIN_B,
                     the study should find no cointegration.

The random numbers come from a fixed seed, so the file is the same every time.
Seed 0 was chosen because the study gets every answer right on it. With other
seeds the ADF step sometimes calls a pure random walk stationary (15 times in
100 for this walk, see "Limits" in the README), and the example would then
show that error instead of the main path.
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent

# The fixed seed, so anyone who runs this script gets the same file.
SEED = 0

# About eight years of trading days.
N_DAYS = 2000

# The long-run relation: log TWIN_A = A + B * log TWIN_B + gap.
A, B = 0.5, 1.2

# The share of yesterday's gap still there today: 0.9, so 10 % closes each day.
GAP_KEPT = 0.9


# A random walk of log prices: each day adds a random daily return.
def log_random_walk(generator, start, volatility):
    return np.log(start) + np.cumsum(generator.normal(scale=volatility, size=N_DAYS))


# A gap that keeps closing: today's gap is GAP_KEPT times yesterday's plus a small shock.
def closing_gap(generator, volatility):
    shocks = generator.normal(scale=volatility, size=N_DAYS)
    gap = np.zeros(N_DAYS)
    for day in range(1, N_DAYS):
        gap[day] = GAP_KEPT * gap[day - 1] + shocks[day]
    return gap


# Build the three price series and return them with their dates.
def make_prices():
    generator = np.random.default_rng(SEED)
    log_b = log_random_walk(generator, start=50.0, volatility=0.012)
    log_a = A + B * log_b + closing_gap(generator, volatility=0.01)
    log_loner = log_random_walk(generator, start=80.0, volatility=0.015)
    return pd.DataFrame({
        "date": pd.bdate_range("2017-01-02", periods=N_DAYS).strftime("%Y-%m-%d"),
        # Rounded to the cent, like real prices.
        "TWIN_A": np.round(np.exp(log_a), 2),
        "TWIN_B": np.round(np.exp(log_b), 2),
        "LONER": np.round(np.exp(log_loner), 2),
    })


# Write the example file next to this script.
def main():
    path = HERE / "prices.csv"
    make_prices().to_csv(path, index=False)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
