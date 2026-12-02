"""Tests for backtest.py: the z-score rule on the windows of rolling.py.

Four rules matter most here, because a result that breaks one of them is fake:

  1. the rule does what it says: enter beyond the entry, leave at the exit or when the switch turns off;
  2. no decision earns a return it could have seen: it is traded later, and earns later still;
  3. the money is counted by hand in a small case, costs included;
  4. a gap built to come back makes money, and the same rule on a gap that wanders does not get a free ride.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import backtest
import rolling

BACKTEST = Path(__file__).resolve().parent.parent / "src" / "backtest.py"
ROLLING = Path(__file__).resolve().parent.parent / "src" / "rolling.py"
NAN = float("nan")


# The side held after each window, for a list of z values and a switch that is on unless said otherwise.
def sides(z, allowed=None, entry=2.0, exit_at=0.0):
    allowed = [True] * len(z) if allowed is None else allowed
    return backtest.decide(z, allowed, [1.0] * len(z), entry, exit_at)


def test_the_rule_sells_a_high_gap_buys_a_low_one_and_leaves_at_the_exit():
    held = sides([0.5, 2.5, 1.0, 0.1, -0.1, -2.5, -1.0, 0.0, 0.3])

    assert held["side"].tolist() == [0, -1, -1, -1, 0, 1, 1, 0, 0]
    assert held["closed"].tolist() == ["", "", "", "", backtest.BACK, "", "", backtest.BACK, ""]


def test_a_gap_that_jumps_across_closes_one_trade_and_opens_the_other_on_the_same_window():
    held = sides([2.5, -2.5])

    assert held["side"].tolist() == [-1, 1]
    assert held["closed"].tolist() == ["", backtest.BACK]


def test_nothing_is_opened_while_the_switch_is_off_and_an_open_trade_is_closed_when_it_turns_off():
    held = sides([2.5, 2.5, 1.5, 1.5, 2.5], allowed=[False, True, True, False, False])

    assert held["side"].tolist() == [0, -1, -1, 0, 0]
    assert held["closed"].tolist() == ["", "", "", backtest.SWITCH_OFF, ""]


def test_a_window_that_was_not_tested_closes_the_trade_and_opens_nothing():
    held = sides([-2.5, NAN, NAN, -2.5])

    assert held["side"].tolist() == [1, 0, 0, 1]
    assert held["closed"].tolist() == ["", backtest.NO_Z, "", ""]


def test_an_exit_above_zero_closes_before_the_gap_is_all_the_way_back():
    held = sides([2.5, 0.8, 0.4], exit_at=0.5)

    assert held["side"].tolist() == [-1, -1, 0]


def test_the_money_is_split_between_the_two_series_by_the_slope_of_the_entry_date():
    held = backtest.decide([2.5, 1.0], [True, True], [3.0, 9.0], entry=2.0, exit_at=0.0)

    # Sold gap with b = 3: a quarter of the money sells y, three quarters buy x; a later b changes nothing.
    assert held["weight_y"].tolist() == [-0.25, -0.25]
    assert held["weight_x"].tolist() == [0.75, 0.75]
    alone = backtest.decide([2.5], [True], [3.0], entry=2.0, exit_at=0.0, legs="y")
    assert (alone["weight_y"].iloc[0], alone["weight_x"].iloc[0]) == (-1.0, 0.0)


@pytest.mark.parametrize("entry, exit_at, cost, delay", [(2, 2, 0, 1), (2, -1, 0, 1), (2, 0, -0.1, 1), (2, 0, 0, -1)])
def test_settings_the_rule_cannot_follow_are_refused(entry, exit_at, cost, delay):
    with pytest.raises(backtest.BacktestProblem):
        backtest.check_settings(entry, exit_at, cost, delay)


# Eight dates of prices where y rises 10% on every date and x never moves.
def rising():
    dates = pd.bdate_range("2021-01-04", periods=8)
    return pd.DataFrame({"date": dates, "y": 100 * 1.1 ** np.arange(8), "x": np.full(8, 50.0)})


def test_a_decision_is_traded_one_row_later_and_earns_from_the_row_after_that():
    prices = rising()
    # Buy the gap on the third date, close on the sixth; b = 1, so half the money is in y.
    decisions = backtest.decide([0, 0, -3, -1, -1, 0, 0, 0], [True] * 8, [1.0] * 8, entry=2.0, exit_at=0.0)

    daily = backtest.account(prices, prices["date"], decisions, cost=0.0, delay=1)

    # Decided on row 2, traded on row 3, earns rows 4 to 7 (closing decided on row 5 takes effect on row 7).
    assert daily["side"].tolist() == [0, 0, 0, 0, 1, 1, 1, 0]
    assert daily["gross"].tolist() == pytest.approx([0, 0, 0, 0, 0.05, 0.05, 0.05, 0])
    with_no_delay = backtest.account(prices, prices["date"], decisions, cost=0.0, delay=0)
    assert with_no_delay["side"].tolist() == [0, 0, 0, 1, 1, 1, 0, 0]


def test_the_cost_is_paid_once_to_open_and_once_to_close_and_the_trade_shows_both():
    prices = rising()
    decisions = backtest.decide([0, 0, -3, -1, -1, 0, 0, 0], [True] * 8, [1.0] * 8, entry=2.0, exit_at=0.0)

    daily = backtest.account(prices, prices["date"], decisions, cost=0.01, delay=1)
    listed = backtest.trades(daily, prices["date"], decisions, cost=0.01, delay=1)

    assert daily["cost"].tolist() == pytest.approx([0, 0, 0, 0, 0.01, 0, 0, 0.01])
    assert daily["money"].iloc[-1] == pytest.approx(1.04 * 1.05 * 1.05 * 0.99)
    assert len(listed) == 1
    assert listed[0]["decided"] == prices["date"].iloc[2] and listed[0]["closed"] == prices["date"].iloc[5]
    assert listed[0]["rows_held"] == 3 and listed[0]["why_closed"] == backtest.BACK
    assert listed[0]["result"] == pytest.approx(1.05 ** 3 - 1 - 0.02)


def test_a_trade_still_open_at_the_end_is_listed_and_pays_only_its_opening():
    prices = rising()
    decisions = backtest.decide([0, 0, -3, -1, -1, -1, -1, -1], [True] * 8, [1.0] * 8, entry=2.0, exit_at=0.0)

    daily = backtest.account(prices, prices["date"], decisions, cost=0.01, delay=1)
    listed = backtest.trades(daily, prices["date"], decisions, cost=0.01, delay=1)

    assert listed[0]["closed"] is None and listed[0]["why_closed"] == backtest.END
    assert listed[0]["rows_held"] == 4
    assert listed[0]["result"] == pytest.approx(1.05 ** 4 - 1 - 0.01)
    assert daily["cost"].sum() == pytest.approx(0.01)


def test_windows_that_are_not_dates_of_the_prices_are_refused():
    prices = rising()
    decisions = backtest.decide([0.0], [True], [1.0], entry=2.0, exit_at=0.0)

    with pytest.raises(backtest.BacktestProblem):
        backtest.account(prices, pd.DatetimeIndex(["2030-01-01"]), decisions, cost=0.0, delay=1)


def test_windows_every_few_rows_hold_their_decision_until_the_next_window():
    prices = rising()
    # Windows end on rows 1, 4 and 7 only: buy on row 1, close on row 4.
    decisions = backtest.decide([-3, 0.5, 0.5], [True] * 3, [1.0] * 3, entry=2.0, exit_at=0.0)

    daily = backtest.account(prices, prices["date"].iloc[[1, 4, 7]], decisions, cost=0.0, delay=1)

    assert daily["side"].tolist() == [0, 0, 0, 1, 1, 1, 0, 0]


def test_the_last_row_of_a_period_closes_what_is_open_and_opens_nothing():
    held = backtest.decide([2.5, 1.5, 2.5, 2.5], [True] * 4, [1.0] * 4, entry=2.0, exit_at=0.0,
                           last=[False, True, False, True])

    assert held["side"].tolist() == [-1, 0, -1, 0]
    assert held["closed"].tolist() == ["", backtest.PERIOD_END, "", backtest.PERIOD_END]


# Two windows on six dates of flat prices: the first line says y = x, the second says y = 2x.
def two_lines():
    tested = pd.DataFrame({"date": pd.bdate_range("2021-01-04", periods=6), "y": np.e ** 2, "x": np.e})
    rows = pd.DataFrame({
        "end": tested["date"].iloc[[1, 3]].to_numpy(), "tested": True,
        "constant": [0.0, np.log(2.0)], "slope": [1.0, 1.0], "gap_spread": [0.5, 0.25],
    })
    return tested, rows


def test_a_frozen_line_is_read_from_the_date_after_its_window_to_the_date_the_next_one_ends():
    tested, rows = two_lines()

    read = backtest.frozen(tested, rows)

    # Nothing before the first window has ended. The first line covers rows 2 and 3, the second rows 4 and 5.
    assert read["date"].tolist() == tested["date"].iloc[2:].tolist()
    assert read["window"].tolist() == [0, 0, 1, 1]
    assert read["last"].tolist() == [False, True, False, True]
    # ln y - ln x = 1 against the first line, in spreads of 0.5; 1 - ln 2 against the second, in spreads of 0.25.
    assert read["z"].tolist() == pytest.approx([2.0, 2.0, (1 - np.log(2.0)) / 0.25, (1 - np.log(2.0)) / 0.25])


def test_frozen_lines_need_windows_several_rows_apart():
    tested, rows = two_lines()
    every_row = pd.DataFrame({"end": tested["date"].iloc[1:].to_numpy(), "tested": True,
                              "constant": 0.0, "slope": 1.0, "gap_spread": 0.5})

    for unusable in (rows.iloc[:1], every_row):
        with pytest.raises(backtest.BacktestProblem):
            backtest.frozen(tested, unusable)


def test_with_frozen_lines_a_period_whose_test_failed_is_not_traded():
    tested, rows = two_lines()
    rows["engle_granger_5%"] = [False, True]
    prices = tested.copy()

    runs = {one["run"]: one for one in backtest.run_all(prices, rows, ["5%"], entry=1.0, exit_at=0.0, cost=0.0,
                                                         delay=0, tested=tested)}

    # z is above the entry everywhere. The first period is refused by the test, the second is traded.
    assert runs["switch at 5%"]["summary"]["periods"] == 2
    assert runs["switch at 5%"]["summary"]["periods_allowed"] == 1
    assert [trade["decided"] for trade in runs["switch at 5%"]["trades"]] == [tested["date"].iloc[4]]
    assert runs["no switch"]["summary"]["periods_allowed"] == 2
    # One trade per period: opened on its first date, closed on its last one.
    assert [trade["why_closed"] for trade in runs["no switch"]["trades"]] == [backtest.PERIOD_END] * 2
    assert [trade["decided"] for trade in runs["no switch"]["trades"]] == tested["date"].iloc[[2, 4]].tolist()


# A pair of prices whose gap keeps a share `kept` of itself each day, as in the rolling tests.
def pair(kept, n=1500, seed=5):
    generator = np.random.default_rng(seed)
    x = np.log(50.0) + np.cumsum(generator.normal(scale=0.012, size=n))
    shocks = generator.normal(scale=0.01, size=n)
    gap = np.zeros(n)
    for day in range(1, n):
        gap[day] = kept * gap[day - 1] + shocks[day]
    panel = pd.DataFrame({"date": pd.bdate_range("2011-01-03", periods=n)})
    panel["Y"], panel["X"] = np.exp(0.5 + 1.2 * x + gap), np.exp(x)
    return panel


def test_a_gap_built_to_come_back_makes_money_and_one_that_wanders_is_kept_out_by_the_switch():
    results = {}
    for label, kept in (("comes back", 0.9), ("wanders", 1.0)):
        panel = pair(kept)
        rows = rolling.scan(panel, ["Y", "X"], window=300, step=5)
        prices = panel.set_axis(["date", "y", "x"], axis=1)
        results[label] = {
            one["run"]: one["summary"]
            for one in backtest.run_all(prices, rows, ["5%"], entry=2.0, exit_at=0.0, cost=0.0005, delay=1)
        }

    back, wanders = results["comes back"], results["wanders"]
    assert back["switch at 5%"]["trades"] >= 5
    assert back["switch at 5%"]["trades_won"] >= back["switch at 5%"]["trades"] - 1
    assert back["switch at 5%"]["total_return"] > 0.05
    # With no relation the switch is almost never on, so it trades far less than the rule left alone.
    assert wanders["switch at 5%"]["share_of_rows_in_a_trade"] < 0.5 * wanders["no switch"]["share_of_rows_in_a_trade"]


def test_frozen_lines_make_money_on_a_gap_built_to_come_back():
    panel = pair(kept=0.9)
    rows = rolling.scan(panel, ["Y", "X"], window=300, step=100)
    prices = panel.set_axis(["date", "y", "x"], axis=1)

    runs = {one["run"]: one["summary"]
            for one in backtest.run_all(prices, rows, ["5%"], entry=2.0, exit_at=0.0, cost=0.0005, delay=1,
                                        tested=prices)}

    assert runs["no switch"]["periods"] == 12
    assert 6 <= runs["switch at 5%"]["periods_allowed"] <= runs["no switch"]["periods_allowed"] <= 12
    assert runs["switch at 5%"]["trades"] >= 5
    assert runs["switch at 5%"]["total_return"] > 0.05


def test_the_summary_counts_the_trades_and_the_worst_drop():
    dates = pd.bdate_range("2021-01-04", periods=5)
    net = np.array([0.0, 0.10, -0.20, 0.05, 0.0])
    daily = pd.DataFrame({"date": dates, "side": [0, 1, 1, 1, 0], "gross": net, "cost": 0.0, "net": net,
                          "money": np.cumprod(1 + net)})
    listed = [{"rows_held": 3, "result": -0.076, "why_closed": backtest.SWITCH_OFF}]

    numbers = backtest.summary(daily, listed)

    assert numbers["trades"] == 1 and numbers["trades_won"] == 0 and numbers["closed_by_the_switch"] == 1
    assert numbers["share_of_rows_in_a_trade"] == pytest.approx(0.6)
    assert numbers["total_return"] == pytest.approx(1.1 * 0.8 * 1.05 - 1)
    assert numbers["worst_drop"] == pytest.approx(-0.20)


# Run one of the two command lines from a given folder and return the finished process.
def run_cli(script, arguments, folder):
    return subprocess.run(
        [sys.executable, str(script)] + [str(one) for one in arguments],
        cwd=folder, capture_output=True, text=True,
    )


def test_a_run_writes_the_dates_the_json_and_the_chart_with_one_column_per_level(tmp_path):
    prices = tmp_path / "prices.csv"
    panel = pair(kept=0.9, n=700)
    # A second pair of columns, as adjusted prices would be: the same moves from another starting level.
    panel["Y_ADJ"], panel["X_ADJ"] = panel["Y"] * 2, panel["X"] * 3
    panel.to_csv(prices, index=False)
    out = tmp_path / "out"
    scanned = run_cli(ROLLING, [prices, "--columns", "Y,X", "--window", 300, "--step", 5, "--level", "5%,10%",
                                "--out", out], tmp_path)
    assert scanned.returncode == 0, scanned.stderr

    done = run_cli(BACKTEST, [prices, out / "Y__X__rolling_300.json", "--cost", 0.001,
                              "--trade-columns", "Y_ADJ,X_ADJ", "--out", out], tmp_path)

    assert done.returncode == 0, done.stderr
    stem = "Y__X__rolling_300__backtest"
    assert {f"{stem}.csv", f"{stem}.json", f"{stem}.png"} <= {path.name for path in out.iterdir()}
    details = json.loads((out / f"{stem}.json").read_text(encoding="utf-8"))
    assert [one["run"] for one in details["runs"]] == ["switch at 5%", "switch at 10%", "no switch"]
    assert details["settings"]["traded_columns"] == ["Y_ADJ", "X_ADJ"] and details["settings"]["delay"] == 1
    daily = pd.read_csv(out / f"{stem}.csv")
    assert daily["money (switch at 5%)"].iloc[-1] == pytest.approx(1 + details["runs"][0]["summary"]["total_return"])
    assert "trades" in done.stdout and "no switch" in done.stdout


def test_a_frozen_run_says_so_in_its_files_and_counts_the_periods(tmp_path):
    prices = tmp_path / "prices.csv"
    pair(kept=0.9, n=700).to_csv(prices, index=False)
    out = tmp_path / "out"
    scanned = run_cli(ROLLING, [prices, "--window", 300, "--step", 100, "--out", out], tmp_path)
    assert scanned.returncode == 0, scanned.stderr

    done = run_cli(BACKTEST, [prices, out / "Y__X__rolling_300.json", "--cost", 0.001, "--freeze", "--out", out],
                   tmp_path)

    assert done.returncode == 0, done.stderr
    details = json.loads((out / "Y__X__rolling_300__frozen__backtest.json").read_text(encoding="utf-8"))
    assert details["settings"]["freeze"] is True
    assert details["runs"][0]["summary"]["periods"] == 4
    assert "periods allowed" in done.stdout


def test_a_frozen_run_on_windows_one_row_apart_stops_with_a_clear_message(tmp_path):
    prices = tmp_path / "prices.csv"
    pair(kept=0.9, n=320).to_csv(prices, index=False)
    out = tmp_path / "out"
    assert run_cli(ROLLING, [prices, "--window", 300, "--out", out], tmp_path).returncode == 0

    done = run_cli(BACKTEST, [prices, out / "Y__X__rolling_300.json", "--cost", 0.001, "--freeze", "--out", out],
                   tmp_path)

    assert done.returncode == 1
    assert "several rows apart" in done.stderr


def test_a_run_with_no_cost_given_stops_before_doing_anything(tmp_path):
    done = run_cli(BACKTEST, ["prices.csv", "windows.json"], tmp_path)

    assert done.returncode == 2
    assert "--cost" in done.stderr


def test_windows_on_three_series_are_refused(tmp_path):
    (tmp_path / "three.json").write_text(json.dumps({"series": ["A", "B", "C"], "rows_file": "three.csv"}))
    pd.DataFrame({"start": ["2020-01-01"], "end": ["2021-01-01"]}).to_csv(tmp_path / "three.csv", index=False)

    done = run_cli(BACKTEST, ["prices.csv", tmp_path / "three.json", "--cost", 0], tmp_path)

    assert done.returncode == 1
    assert "trades one pair" in done.stderr
