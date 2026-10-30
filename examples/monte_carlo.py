"""Check the study on many made-up data sets where the right answer is known.

    python examples/monte_carlo.py

Each case is built from a formula, run through the whole study (run.study,
the same as the command line) many times with different random numbers, and
counted. A test at 5 % should raise a false alarm about 5 times in 100 when
there is nothing to find, and should find a real relation most of the time.

    unrelated   two independent random walks: nothing to find
    tied        log y = 0.5 + 1.2 log x + a gap that keeps 90 % of itself
                each day (half-life 6.6 days): one relation to find
    three       log y = 0.5 log x1 + 0.5 log x2 + gap: one relation that ties
                all three series

Takes a few minutes. Prints one table; the README's numbers come from it.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import run  # noqa: E402  (the path above has to be set first)

# How many data sets per case, and how many days in each.
REPEATS = 200
N_DAYS = 1000

# The tied case: log y = A + B log x + gap, and the share of the gap kept each day.
A, B, GAP_KEPT = 0.5, 1.2, 0.9


# Log prices of a random walk starting at 50.
def walk(generator):
    return np.log(50.0) + np.cumsum(generator.normal(scale=0.012, size=N_DAYS))


# A gap that keeps GAP_KEPT of itself each day, plus a small shock.
def gap(generator):
    shocks = generator.normal(scale=0.01, size=N_DAYS)
    values = np.zeros(N_DAYS)
    for day in range(1, N_DAYS):
        values[day] = GAP_KEPT * values[day - 1] + shocks[day]
    return values


# Turn log prices into the price table the study reads.
def prices(columns):
    panel = pd.DataFrame({"date": pd.bdate_range("2015-01-01", periods=N_DAYS)})
    for name, logs in columns.items():
        panel[name] = np.exp(logs)
    return panel


# One made-up data set of the case asked for.
def make(case, generator):
    if case == "unrelated":
        return prices({"Y": walk(generator), "X": walk(generator)})
    if case == "tied":
        x = walk(generator)
        return prices({"Y": A + B * x + gap(generator), "X": x})
    x1, x2 = walk(generator), walk(generator)
    return prices({"Y": 0.5 * x1 + 0.5 * x2 + gap(generator), "X1": x1, "X2": x2})


# Run the study on REPEATS data sets of one case and count what it found.
def count(case):
    generator = np.random.default_rng(2026)
    found = {"walks": 0, "walk_i0": 0, "engle_granger": 0, "johansen": 0, "rank_1": 0, "stationary": 0}
    slopes, half_lives = [], []
    for _ in range(REPEATS):
        panel = make(case, generator)
        names = [column for column in panel.columns if column != "date"]
        result = run.study(panel, names)
        # Every X here is a pure random walk, so calling it I(0) is an error.
        for one in result["unit_roots"][1:]:
            found["walks"] += 1
            found["walk_i0"] += one["order"] == "I(0)"
        if result["branch"] == "stationary":
            found["stationary"] += 1
            continue
        found["johansen"] += result["johansen"]["rank"] > 0
        found["rank_1"] += result["johansen"]["rank"] == 1
        if case != "three":
            found["engle_granger"] += result["verdicts"]["engle_granger"]
            slopes.append(result["engle_granger"]["long_run"]["b"])
        if result["model"]["kind"] == "vecm" and result["model"]["gap_half_lives"][0] is not None:
            half_lives.append(result["model"]["gap_half_lives"][0])
    return found, slopes, half_lives


# A count as a share of the data sets.
def share(value, total=REPEATS):
    return f"{100 * value / total:.1f} %"


# Run the three cases and print what each one found.
def main():
    print(f"{REPEATS} made-up data sets per case, {N_DAYS} days each.")
    found, _, _ = count("unrelated")
    print("\nunrelated (nothing to find)")
    print(f"    false alarm: Engle-Granger {share(found['engle_granger'])}, Johansen {share(found['johansen'])}")
    print(f"    pure random walk called stationary: {share(found['walk_i0'], found['walks'])}")
    found, slopes, half_lives = count("tied")
    print("\ntied (one relation to find)")
    print(f"    relation found: Engle-Granger {share(found['engle_granger'])}, Johansen {share(found['johansen'])}")
    print(f"    missed because both series were called stationary: {share(found['stationary'])}")
    print(f"    long-run slope b: median {np.median(slopes):.3f}, true value {B}")
    print(f"    VECM half-life: median {np.median(half_lives):.1f} days, "
          f"true value {np.log(0.5) / np.log(GAP_KEPT):.1f}")
    found, _, half_lives = count("three")
    print("\nthree (one relation that ties all three series)")
    print(f"    Johansen finds exactly 1 relation: {share(found['rank_1'])}, at least 1: {share(found['johansen'])}")
    print(f"    VECM half-life: median {np.median(half_lives):.1f} days, "
          f"true value {np.log(0.5) / np.log(GAP_KEPT):.1f}")


if __name__ == "__main__":
    main()
