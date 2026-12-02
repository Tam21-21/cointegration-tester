"""Tests for rolling.py: the study on a moving window.

Four rules matter most here, because the periods on the chart rest on them:

  1. a window is judged exactly as a single run on the same dates would judge it;
  2. a window uses nothing that came after its last date;
  3. a relation that holds is found in most windows, and unrelated series in few;
  4. a relation that breaks half way is found before the break and lost after it.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import cointegration
import rolling
import run

ROLLING = Path(__file__).resolve().parent.parent / "src" / "rolling.py"


# A pair of prices whose gap keeps a share `kept` of itself each day: 0.5 comes back fast, 1.0 never does.
def pair(kept, n=900, seed=3):
    generator = np.random.default_rng(seed)
    x = np.log(50.0) + np.cumsum(generator.normal(scale=0.012, size=n))
    shocks = generator.normal(scale=0.01, size=n)
    kept = np.broadcast_to(kept, n)
    gap = np.zeros(n)
    for day in range(1, n):
        gap[day] = kept[day] * gap[day - 1] + shocks[day]
    panel = pd.DataFrame({"date": pd.bdate_range("2011-01-03", periods=n)})
    panel["Y"], panel["X"] = np.exp(0.5 + 1.2 * x + gap), np.exp(x)
    return panel


def test_windows_start_as_early_as_the_data_allows_and_the_last_one_ends_on_the_last_row():
    assert rolling.window_ends(n_rows=1050, window=300, step=250) == [300, 550, 800, 1050]
    assert rolling.window_ends(n_rows=1000, window=300, step=250) == [300, 550, 800, 1000]
    assert rolling.window_ends(n_rows=300, window=300, step=1) == [300]
    assert len(rolling.window_ends(n_rows=1000, window=300, step=1)) == 701


@pytest.mark.parametrize("n_rows, window, step, min_rows", [
    (1000, 100, 1, 250),   # under the minimum
    (400, 500, 1, 250),    # longer than the data
    (1000, 500, 0, 250),   # a step that never moves
])
def test_windows_the_data_cannot_carry_are_refused(n_rows, window, step, min_rows):
    with pytest.raises(rolling.RollingProblem):
        rolling.check_window(n_rows, window, step, min_rows)


def test_a_window_under_the_minimum_is_allowed_once_the_minimum_is_lowered():
    rolling.check_window(n_rows=1000, window=100, step=1, min_rows=100)


def test_only_the_three_levels_of_the_tables_are_accepted():
    assert rolling.asked_levels("5%, 10%") == ["5%", "10%"]
    for bad in ("2%", "5%,5%", "five"):
        with pytest.raises(rolling.RollingProblem):
            rolling.asked_levels(bad)


def test_a_window_is_judged_exactly_as_a_single_run_on_the_same_dates():
    panel = pair(kept=0.5)
    rows = rolling.scan(panel, ["Y", "X"], window=300, step=200)

    for end, (_, one) in zip(rolling.window_ends(len(panel), 300, 200), rows.iterrows()):
        alone = run.study(panel.iloc[end - 300 : end].reset_index(drop=True), ["Y", "X"])
        assert one["end"] == panel["date"].iloc[end - 1]
        assert one["engle_granger_statistic"] == alone["engle_granger"]["statistic"]
        assert one["engle_granger_5%"] == alone["verdicts"]["engle_granger"]
        assert one["johansen_rank_5%"] == alone["johansen"]["rank"]
        assert one["slope"] == alone["engle_granger"]["long_run"]["b"]


def test_a_window_uses_nothing_that_came_after_its_last_date():
    panel = pair(kept=0.5)
    changed = panel.copy()
    changed.loc[600:, ["Y", "X"]] *= 3.0  # rewrite the future of the first windows

    before = rolling.scan(panel, ["Y", "X"], window=300, step=100)
    after = rolling.scan(changed, ["Y", "X"], window=300, step=100)

    untouched = before["end"] <= panel["date"].iloc[599]
    assert untouched.sum() == 4
    pd.testing.assert_frame_equal(before[untouched], after[untouched])


def test_the_z_score_is_the_last_gap_counted_in_spreads_of_the_window():
    panel = pair(kept=0.5)
    one = rolling.scan(panel, ["Y", "X"], window=300, step=300).iloc[-1]
    window = np.log(panel[["Y", "X"]].to_numpy()[-300:])
    gap = window[:, 0] - one["constant"] - one["slope"] * window[:, 1]

    assert one["gap"] == pytest.approx(gap[-1])
    assert one["z"] == pytest.approx(gap[-1] / np.std(gap, ddof=1))


def test_a_relation_that_holds_is_found_in_most_windows_and_unrelated_series_in_few():
    tied = rolling.scan(pair(kept=0.5), ["Y", "X"], window=300, step=20)
    unrelated = rolling.scan(pair(kept=1.0), ["Y", "X"], window=300, step=20)

    assert tied["engle_granger_5%"].eq(True).mean() > 0.85
    assert unrelated["engle_granger_5%"].eq(True).mean() < 0.15


def test_a_relation_that_breaks_half_way_is_found_before_the_break_and_lost_after_it():
    n, window = 1600, 300
    kept = np.r_[np.full(n // 2, 0.5), np.full(n // 2, 1.0)]
    panel = pair(kept, n=n)
    rows = rolling.scan(panel, ["Y", "X"], window=window, step=20)

    # Windows wholly before the break, and windows wholly after it.
    before = rows[rows["end"] <= panel["date"].iloc[n // 2 - 1]]
    after = rows[rows["start"] >= panel["date"].iloc[n // 2]]
    assert before["engle_granger_5%"].eq(True).mean() > 0.85
    assert after["engle_granger_5%"].eq(True).mean() < 0.25


def test_a_looser_level_never_says_yes_less_often():
    rows = rolling.scan(pair(kept=0.97), ["Y", "X"], window=300, step=20)

    for test in ("engle_granger", "johansen_rank"):
        strict, usual, loose = (rows[f"{test}_{level}"].fillna(0).astype(int) for level in ("1%", "5%", "10%"))
        assert (strict <= usual).all() and (usual <= loose).all()


def test_yes_windows_in_a_row_are_grouped_into_periods():
    rows = pd.DataFrame({"end": pd.bdate_range("2020-01-01", periods=7)})
    flag = pd.Series([True, True, False, True, False, False, True])

    found = rolling.periods(rows, flag)

    assert [one["windows"] for one in found] == [2, 1, 1]
    assert found[0]["first"] == rows["end"].iloc[0] and found[0]["last"] == rows["end"].iloc[1]
    assert rolling.periods(rows, pd.Series([False] * 7)) == []


def test_several_cores_give_the_same_rows_as_one():
    panel = pair(kept=0.5, n=600)

    one = rolling.scan(panel, ["Y", "X"], window=300, step=60, jobs=1)
    two = rolling.scan(panel, ["Y", "X"], window=300, step=60, jobs=2)

    pd.testing.assert_frame_equal(one, two)


def test_three_series_get_the_johansen_verdict_and_one_engle_granger_per_pair():
    generator = np.random.default_rng(4)
    n = 700
    x1 = np.log(50.0) + np.cumsum(generator.normal(scale=0.012, size=n))
    x2 = np.log(50.0) + np.cumsum(generator.normal(scale=0.012, size=n))
    panel = pd.DataFrame({"date": pd.bdate_range("2011-01-03", periods=n)})
    panel["Y"] = np.exp(0.5 * x1 + 0.5 * x2 + generator.normal(scale=0.005, size=n))
    panel["X1"], panel["X2"] = np.exp(x1), np.exp(x2)

    rows = rolling.scan(panel, ["Y", "X1", "X2"], window=350, step=70)

    assert rows["johansen_5%"].eq(True).mean() > 0.8
    assert {"engle_granger_X1_5%", "engle_granger_X2_5%", "z"} <= set(rows.columns)
    labels = [label for label, _ in rolling.shown_tests(["Y", "X1", "X2"])]
    assert labels == ["Johansen, all series", "Engle-Granger, Y and X1", "Engle-Granger, Y and X2"]


def test_the_rank_is_read_at_the_level_asked_for():
    tests = [
        {"trace_verdict": {"rejected_at": ["5%", "10%"]}},
        {"trace_verdict": {"rejected_at": ["10%"]}},
        {"trace_verdict": {"rejected_at": []}},
    ]

    assert cointegration.sequential_rank(tests, "trace_verdict", "1%") == 0
    assert cointegration.sequential_rank(tests, "trace_verdict") == 1
    assert cointegration.sequential_rank(tests, "trace_verdict", "10%") == 2


# Run the command line from a given folder and return the finished process.
def run_cli(arguments, folder):
    return subprocess.run(
        [sys.executable, str(ROLLING)] + [str(one) for one in arguments],
        cwd=folder, capture_output=True, text=True,
    )


def test_a_run_writes_the_rows_the_json_and_the_chart(tmp_path):
    prices = tmp_path / "prices.csv"
    pair(kept=0.5, n=500).to_csv(prices, index=False)

    done = run_cli([prices, "--window", 300, "--step", 50, "--level", "5%,10%", "--out", tmp_path / "out"], tmp_path)

    assert done.returncode == 0, done.stderr
    names = sorted(path.name for path in (tmp_path / "out").iterdir())
    assert names == ["Y__X__rolling_300.csv", "Y__X__rolling_300.json", "Y__X__rolling_300.png"]
    details = json.loads((tmp_path / "out" / "Y__X__rolling_300.json").read_text(encoding="utf-8"))
    rows = pd.read_csv(tmp_path / "out" / details["rows_file"])
    assert details["windows"] == len(rows) == 5
    assert details["last_window_ends"] == rows["end"].iloc[-1] == "2012-11-30"
    assert [(one["test"], one["level"]) for one in details["tests"]] == [
        ("Engle-Granger", "5%"), ("Engle-Granger", "10%"), ("Johansen", "5%"), ("Johansen", "10%"),
    ]
    assert details["tests"][0]["windows_yes"] == int(rows["engle_granger_5%"].sum())


def test_a_window_under_the_minimum_stops_with_a_clear_message(tmp_path):
    prices = tmp_path / "prices.csv"
    pair(kept=0.5, n=500).to_csv(prices, index=False)

    done = run_cli([prices, "--window", 100, "--out", tmp_path / "out"], tmp_path)

    assert done.returncode == 1
    assert "under the minimum of 250" in done.stderr
    assert not (tmp_path / "out").exists()
