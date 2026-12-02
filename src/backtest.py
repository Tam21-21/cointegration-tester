"""Try a z-score rule on a pair of prices, using the windows rolling.py already studied.

    python src/rolling.py examples/prices.csv --columns TWIN_A,TWIN_B --window 500
    python src/backtest.py examples/prices.csv results/TWIN_A__TWIN_B__rolling_500.json --cost 0.001

The gap is ln y - a - b ln x, fitted on each window. z is where the gap stands
on the window's last date, counted in spreads of that window's gap. The rule,
read once per window:

    switch   trade only while the pair passes the Engle-Granger test at the
             chosen level on the window ending that date
    enter    z above +ENTRY: sell the gap (sell y, buy x); z below -ENTRY: buy it
    leave    when z is back at EXIT, or as soon as the switch turns off

The rule is run once per level asked for and once with no switch at all, so
the columns of the output show side by side what the switch changes.

With --freeze the windows are read the way pairs trading is usually tested:
fit, freeze, trade, fit again. Each window's line, its spread and its test
result are kept until the next window ends; z is measured against that frozen
line on every date in between, and a trade still open when the next window
ends is closed there. Make the windows with a step as long as a trading
period, for example --window 1250 --step 250.

How the money is counted, per unit of money put in the trade:

    weights  1/(1+|b|) in y and b/(1+|b|) in x, on opposite sides, with the
             b of the entry date kept until the trade is closed
    delay    a decision read on one date is traded DELAY rows later (1 by
             default) and earns from the row after that, so no decision ever
             earns a return it could have seen
    cost     COST is paid on every unit of money bought or sold; opening a
             trade costs it once, closing it once more

Two limits. A test on past prices says what would have happened, not what
will. And a handful of trades proves nothing, however good they look: read
the number of trades before the return.

It writes three files into results/ (or the folder given with --out): a CSV
with one row per date, a JSON file with the settings, the summary and every
trade, and a chart of the money over time.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to a file, no screen needed

import matplotlib.dates as mdates  # noqa: E402  (the backend has to be set first)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import data  # noqa: E402
import rolling  # noqa: E402
import run  # noqa: E402

# The colour of a bought gap and of a sold gap on the chart.
LONG, SHORT = "#1b64be", "#f47230"

# Why a trade was closed.
BACK, SWITCH_OFF, NO_Z, END = "z back at the exit", "switch off", "window not tested", "end of the data"
PERIOD_END = "end of the period"


class BacktestProblem(Exception):
    """Raised when the rule cannot be run on what it was given."""


# Refuse settings the rule cannot follow.
def check_settings(entry, exit_at, cost, delay):
    if not 0 <= exit_at < entry:
        raise BacktestProblem(f"need 0 <= exit < entry, got exit {exit_at} and entry {entry}.")
    if cost < 0:
        raise BacktestProblem(f"the cost cannot be negative, got {cost}.")
    if delay < 0:
        raise BacktestProblem(f"the delay cannot be negative, got {delay}.")


# Read the windows rolling.py saved: its settings, and one row per window.
def read_scan(path):
    path = Path(path)
    try:
        details = json.loads(path.read_text(encoding="utf-8"))
        rows = pd.read_csv(path.parent / details["rows_file"], parse_dates=["start", "end"])
    except FileNotFoundError as problem:
        raise BacktestProblem(f"{problem.filename}: no such file.") from None
    except (json.JSONDecodeError, KeyError) as problem:
        raise BacktestProblem(f"{path}: not a JSON file written by rolling.py ({problem!r}).") from None
    if len(details["series"]) != 2:
        raise BacktestProblem(
            f"the rule trades one pair, the windows are on {len(details['series'])} series: "
            f"{', '.join(details['series'])}."
        )
    return details, rows


# Walk the windows in order and decide what is held after each one.
# z and allowed have one value per window; slope is the b of that window.
# last marks the last row of each trading period (--freeze): whatever is open is closed there
# and nothing is opened. Without it, no row is the last of anything.
# Returns one row per window: the side (+1 bought gap, -1 sold gap, 0 nothing), the money in y
# and in x per unit of money in the trade, and why a trade was closed on that window, if one was.
def decide(z, allowed, slope, entry, exit_at, legs="both", last=None):
    side, weight_y, weight_x = 0, 0.0, 0.0
    last = [False] * len(z) if last is None else last
    out = []
    for value, on, b, ends in zip(z, allowed, slope, last):
        closed = ""
        if side != 0:
            if np.isnan(value):
                closed = NO_Z
            elif not on:
                closed = SWITCH_OFF
            elif (side == 1 and value >= -exit_at) or (side == -1 and value <= exit_at):
                closed = BACK
            elif ends:
                closed = PERIOD_END
            if closed:
                side, weight_y, weight_x = 0, 0.0, 0.0
        if side == 0 and on and not ends and not np.isnan(value) and abs(value) > entry:
            # A high gap means y is dear against x: sell it. A low gap: buy it.
            side = -1 if value > 0 else 1
            if legs == "both":
                weight_y, weight_x = side / (1 + abs(b)), -side * b / (1 + abs(b))
            else:
                weight_y, weight_x = float(side), 0.0
        out.append({"side": side, "weight_y": weight_y, "weight_x": weight_x, "closed": closed})
    return pd.DataFrame(out)


# Put the decisions on every date of the prices and count the money, one row per date.
# prices has the date and the two traded columns, y first; decisions has one row per window date.
def account(prices, window_dates, decisions, cost, delay):
    dates = prices["date"]
    missing = pd.Index(window_dates).difference(pd.Index(dates))
    if len(missing):
        raise BacktestProblem(
            f"{len(missing)} window date(s) are not in the prices with every column filled, "
            f"the first is {missing[0]}. The prices and the windows must come from the same file."
        )
    traded = prices.columns[1:3]
    returns = prices[traded].pct_change().fillna(0.0).to_numpy()
    # What was decided on each date: the last window's decision, nothing before the first window.
    decided = decisions[["side", "weight_y", "weight_x"]].set_axis(pd.Index(window_dates))
    decided = decided.reindex(pd.Index(dates)).ffill().fillna(0.0)
    # Decided on row t, traded on row t + delay, so it earns from row t + delay + 1.
    held = decided.shift(1 + delay).fillna(0.0).to_numpy()
    gross = held[:, 1] * returns[:, 0] + held[:, 2] * returns[:, 1]
    moved = np.abs(np.diff(held[:, 1:], axis=0, prepend=0.0)).sum(axis=1)
    net = gross - cost * moved
    return pd.DataFrame({
        "date": dates.to_numpy(),
        "side": held[:, 0].astype(int),
        "gross": gross,
        "cost": cost * moved,
        "net": net,
        "money": np.cumprod(1 + net),
    })


# List every trade: when it was decided, when it earned, how it ended and what it made after costs.
def trades(daily, window_dates, decisions, cost, delay):
    dates = pd.Index(daily["date"])
    out, opened = [], None
    for date, (_, one), before in zip(window_dates, decisions.iterrows(), [0] + decisions["side"].tolist()[:-1]):
        if opened is not None and (one["closed"] or one["side"] != before):
            out.append(finish(daily, dates, opened, date, one["closed"], cost, delay))
            opened = None
        if one["side"] != 0 and opened is None:
            opened = {"decided": date, "side": int(one["side"])}
    if opened is not None:
        out.append(finish(daily, dates, opened, None, END, cost, delay))
    return out


# Close the books on one trade: its dates, its length and its return after the two costs.
def finish(daily, dates, opened, closed_on, reason, cost, delay):
    # The first row that earns, and the row on which the closing takes effect (past the data: never).
    first = dates.get_loc(opened["decided"]) + 1 + delay
    leaves = len(dates) if closed_on is None else dates.get_loc(closed_on) + 1 + delay
    earned = daily["gross"].iloc[first:min(leaves, len(dates))]
    # Opening is paid once; closing too, unless the data ended before the trade could be closed.
    paid = cost * (2 if leaves < len(dates) else 1) if len(earned) else 0.0
    return {
        "decided": opened["decided"],
        "closed": closed_on,
        "side": "bought the gap" if opened["side"] == 1 else "sold the gap",
        "rows_held": int(len(earned)),
        "result": float(np.prod(1 + earned) - 1 - paid),
        "why_closed": reason,
    }


# The numbers that sum one run up. The yearly ones scale by the number of rows per year in the data.
def summary(daily, listed):
    years = (daily["date"].iloc[-1] - daily["date"].iloc[0]).days / 365.25
    rows_per_year = (len(daily) - 1) / years
    net, money = daily["net"], daily["money"]
    spread = float(net.std(ddof=1))
    results = [one["result"] for one in listed if one["rows_held"]]
    return {
        "trades": len(listed),
        "trades_won": int(sum(result > 0 for result in results)),
        "closed_by_the_switch": int(sum(one["why_closed"] == SWITCH_OFF for one in listed)),
        "closed_at_the_period_end": int(sum(one["why_closed"] == PERIOD_END for one in listed)),
        "average_rows_held": float(np.mean([one["rows_held"] for one in listed])) if listed else None,
        "share_of_rows_in_a_trade": float((daily["side"] != 0).mean()),
        "total_return": float(money.iloc[-1] - 1),
        "yearly_return": float(money.iloc[-1] ** (1 / years) - 1),
        "yearly_risk": spread * float(np.sqrt(rows_per_year)),
        "return_per_unit_of_risk": float(net.mean() / spread * np.sqrt(rows_per_year)) if spread else None,
        "worst_drop": float((money / money.cummax() - 1).min()),
        "costs_paid": float(daily["cost"].sum()),
    }


# What the rule reads on each date when every window's line is frozen until the next window ends.
# tested has the date and the two tested prices, y first. Returns one row per date after the first
# window: the window whose line is in force, z against that line, and whether the period ends there.
def frozen(tested, rows):
    dates = tested["date"].to_numpy()
    logs = np.log(tested[tested.columns[1:3]].to_numpy(dtype=float))
    ends = rows["end"].to_numpy()
    if len(rows) < 2 or len(rows) == len(tested) - int(np.searchsorted(dates, ends[0])):
        raise BacktestProblem(
            "--freeze needs windows several rows apart, so that each line has a period to be traded on. "
            "Make them with a step, for example --window 1250 --step 250."
        )
    # The window in force on a date is the last one that ended before it.
    window = np.searchsorted(ends, dates, side="left") - 1
    after = window >= 0
    window = window[after]
    columns = {name: rows[name].to_numpy(dtype=float) if name in rows else np.full(len(rows), np.nan)
               for name in ("constant", "slope", "gap_spread")}
    gap = logs[after, 0] - columns["constant"][window] - columns["slope"][window] * logs[after, 1]
    return pd.DataFrame({
        "date": dates[after],
        "window": window,
        "z": gap / columns["gap_spread"][window],
        "slope": columns["slope"][window],
        # A period ends on the date its next window ends, or on the last date of the data.
        "last": np.r_[window[1:] != window[:-1], True],
    })


# Run the rule once per level, and once with no switch, on the same windows and prices.
# With tested prices given, every window's line is frozen until the next window ends (--freeze);
# without them, each window is read on its own last date.
def run_all(prices, rows, levels, entry, exit_at, cost, delay, legs="both", tested=None):
    if tested is None:
        read = pd.DataFrame({
            "date": rows["end"].to_numpy(),
            "window": np.arange(len(rows)),
            "z": rows["z"].to_numpy(dtype=float) if "z" in rows else np.full(len(rows), np.nan),
            "slope": rows["slope"].to_numpy(dtype=float) if "slope" in rows else np.full(len(rows), np.nan),
        })
        last = None
    else:
        read = frozen(tested, rows)
        last = read["last"].to_numpy()
    switches = [(f"switch at {level}", rolling.flags(rows, f"engle_granger_{level}").to_numpy()) for level in levels]
    # With no switch every window is traded, except those the study could not test: they have no line.
    switches.append(("no switch", rolling.flags(rows, "tested").to_numpy()))
    out = []
    for label, on in switches:
        allowed = on[read["window"].to_numpy()]
        decisions = decide(read["z"].to_numpy(), allowed, read["slope"].to_numpy(), entry, exit_at, legs, last)
        daily = account(prices, read["date"], decisions, cost, delay)
        listed = trades(daily, read["date"], decisions, cost, delay)
        numbers = summary(daily, listed)
        if tested is not None:
            # A period is one window's line being traded; it counts as allowed when its test passed.
            used = np.unique(read["window"].to_numpy())
            numbers = {"periods": int(len(used)), "periods_allowed": int(on[used].sum()), **numbers}
        out.append({"run": label, "daily": daily, "trades": listed, "summary": numbers, "read": read})
    return out


# Draw the money over time for every run, and under it one strip per run showing which side was held.
def chart(runs, path):
    figure, (top, strips) = plt.subplots(
        2, 1, figsize=(11, 4.4 + 0.45 * len(runs)), sharex=True,
        gridspec_kw={"height_ratios": [3.2, 0.45 * len(runs) + 0.3], "hspace": 0.1},
    )
    for one in runs:
        top.plot(one["daily"]["date"], one["daily"]["money"], label=one["run"], linewidth=1.3)
    top.axhline(1, color="grey", linewidth=0.5)
    top.set_title("Money over time after costs, starting from 1", fontsize=10, loc="left")
    top.legend(frameon=False, ncol=len(runs), loc="upper left")
    for position, one in enumerate(runs):
        y, daily = len(runs) - 1 - position, one["daily"]
        hold = daily["date"].diff().median()
        for side, colour in ((1, LONG), (-1, SHORT)):
            held = rolling.periods(daily.rename(columns={"date": "end"}), daily["side"] == side)
            strips.broken_barh(
                [rolling.bar(span["first"], span["last"] + hold) for span in held], (y - 0.3, 0.6),
                color=colour, linewidth=0,
            )
        strips.text(
            1.01, y, f"trades: {one['summary']['trades']}", transform=strips.get_yaxis_transform(),
            va="center", fontsize=9,
        )
    strips.set_yticks(range(len(runs)))
    strips.set_yticklabels([one["run"] for one in runs][::-1])
    strips.set_ylim(-0.6, len(runs) - 0.4)
    strips.tick_params(axis="y", length=0)
    strips.set_title("Blue: the gap is bought. Orange: the gap is sold.", fontsize=9, loc="left")
    strips.xaxis.set_major_formatter(mdates.ConciseDateFormatter(strips.xaxis.get_major_locator()))
    for axis in (top, strips):
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    strips.spines["left"].set_visible(False)
    figure.subplots_adjust(left=0.14, right=0.9, top=0.93, bottom=0.07)
    figure.savefig(path, dpi=110)
    plt.close(figure)


# Write the dates, the settings with the summaries and trades, and the chart; return where they went.
def save(runs, rows, settings, name, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rows_path, json_path, chart_path = folder / f"{name}.csv", folder / f"{name}.json", folder / f"{name}.png"
    dates = rolling.date_format(rows)
    table = pd.DataFrame({"date": runs[0]["daily"]["date"]})
    table = table.merge(runs[0]["read"][["date", "z"]], on="date", how="left")
    for one in runs:
        for column in ("side", "net", "money"):
            table[f"{column} ({one['run']})"] = one["daily"][column].to_numpy()
    table.to_csv(rows_path, index=False, date_format=dates)
    details = {
        "settings": settings,
        "runs": [
            {
                "run": one["run"],
                "summary": one["summary"],
                "trades": [
                    dict(trade, decided=trade["decided"].strftime(dates),
                         closed=trade["closed"].strftime(dates) if trade["closed"] is not None else None)
                    for trade in one["trades"]
                ],
            }
            for one in runs
        ],
        "rows_file": rows_path.name,
        "run": run.run_details(),
    }
    json_path.write_text(json.dumps(details, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    chart(runs, chart_path)
    return [rows_path, json_path, chart_path]


# The summaries side by side as plain text, one column per run.
def side_by_side(runs):
    lines = [
        ("periods", "periods", "{:d}"),
        ("periods allowed", "periods_allowed", "{:d}"),
        ("trades", "trades", "{:d}"),
        ("trades won", "trades_won", "{:d}"),
        ("closed by the switch", "closed_by_the_switch", "{:d}"),
        ("closed at the period end", "closed_at_the_period_end", "{:d}"),
        ("average rows held", "average_rows_held", "{:.1f}"),
        ("share of rows in a trade", "share_of_rows_in_a_trade", "{:.1%}"),
        ("total return", "total_return", "{:.1%}"),
        ("yearly return", "yearly_return", "{:.1%}"),
        ("yearly risk", "yearly_risk", "{:.1%}"),
        ("return per unit of risk", "return_per_unit_of_risk", "{:.2f}"),
        ("worst drop", "worst_drop", "{:.1%}"),
        ("costs paid", "costs_paid", "{:.1%}"),
    ]
    width = max(len(one["run"]) for one in runs) + 2
    out = [" " * 26 + "".join(one["run"].rjust(width) for one in runs)]
    for label, key, shape in lines:
        if key not in runs[0]["summary"]:
            continue  # the periods exist only with --freeze
        cells = [one["summary"][key] for one in runs]
        out.append(label.ljust(26) + "".join(("NA" if cell is None else shape.format(cell)).rjust(width) for cell in cells))
    return "\n".join(out)


# Read the command line, load the windows and the prices, run the rule and save the result.
def main():
    parser = argparse.ArgumentParser(
        description="Try a z-score rule on a pair of prices, using the windows saved by rolling.py."
    )
    parser.add_argument("csv", help="the CSV file of prices the windows were made from")
    parser.add_argument("windows", help="the JSON file rolling.py saved for the pair")
    parser.add_argument(
        "--trade-columns", default=None,
        help="the two price columns the money is counted on, y first, when they differ from the "
             "tested ones (for futures: prices adjusted for the change of contract)",
    )
    parser.add_argument(
        "--level", default=None,
        help=f"the level of the switch, or several to compare: {rolling.LEVELS_HELP} (default: those of the windows)",
    )
    parser.add_argument("--entry", type=float, default=2.0, help="open a trade when z is beyond this (default 2)")
    parser.add_argument("--exit", type=float, default=0.0, help="close it when z is back at this (default 0)")
    parser.add_argument(
        "--cost", type=float, required=True,
        help="the cost of buying or selling, as a share of the money traded, e.g. 0.001 for 0.1%%",
    )
    parser.add_argument("--delay", type=int, default=1, help="rows between a decision and its trade (default 1)")
    parser.add_argument(
        "--legs", choices=["both", "y"], default="both",
        help="trade y against x (both, the default) or y alone",
    )
    parser.add_argument(
        "--freeze", action="store_true",
        help="keep each window's line until the next window ends, and close open trades there",
    )
    parser.add_argument("--out", default=str(run.RESULTS), help="the folder the files go to (default results/)")
    parser.add_argument("--name", default=None, help="the output file name, instead of one built from the windows")
    args = parser.parse_args()

    try:
        check_settings(args.entry, args.exit, args.cost, args.delay)
        details, rows = read_scan(args.windows)
        levels = rolling.asked_levels(args.level) if args.level else details["levels"]
        names = details["series"]
        traded = [name.strip() for name in args.trade_columns.split(",")] if args.trade_columns else names
        if len(traded) != 2:
            raise BacktestProblem(f"--trade-columns takes two columns, y first; got {args.trade_columns!r}.")
        panel, _ = data.load_csv(args.csv, list(dict.fromkeys(names + traded)), min_rows=2)
        # Keep the dates the windows cover: nothing is decided before the first one or after the last.
        covered = (panel["date"] >= rows["start"].min()) & (panel["date"] <= rows["end"].max())
        prices = panel.loc[covered, ["date"] + traded].set_axis(["date", "y", "x"], axis=1).reset_index(drop=True)
        tested = panel.loc[covered, ["date"] + names].set_axis(["date", "y", "x"], axis=1).reset_index(drop=True)
        runs = run_all(
            prices, rows, levels, args.entry, args.exit, args.cost, args.delay, args.legs,
            tested if args.freeze else None,
        )
    except (data.DataProblem, rolling.RollingProblem, BacktestProblem) as problem:
        parser.exit(1, f"error: {problem}\n")
    settings = {
        "source": Path(args.csv).name,
        "windows": Path(args.windows).name,
        "tested_columns": names,
        "traded_columns": traded,
        "window": details["settings"]["window"],
        "step": details["settings"]["step"],
        "levels": levels,
        "entry": args.entry,
        "exit": args.exit,
        "cost": args.cost,
        "delay": args.delay,
        "legs": args.legs,
        "freeze": args.freeze,
    }
    name = args.name or Path(args.windows).stem + ("__frozen" if args.freeze else "") + "__backtest"
    for path in save(runs, rows, settings, run.safe_name(name), args.out):
        print(f"Saved {path}")
    print(side_by_side(runs))


if __name__ == "__main__":
    main()
