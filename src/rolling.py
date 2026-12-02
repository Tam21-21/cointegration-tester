"""Find when the series were cointegrated: the whole study, run again on a moving window.

    python src/rolling.py examples/prices.csv --columns TWIN_A,TWIN_B --window 500
    python src/rolling.py examples/prices.csv --columns TWIN_A,TWIN_B --window 500 --step 5 --level 5%,10% --jobs 4

A window is the last WINDOW rows ending on one date. The study of run.py runs
on it unchanged, so a window is judged exactly as a single run on those dates
would judge it. Then the window moves STEP rows forward and the study runs again.

How to read a yes: over the WINDOW rows ending on that date, the series passed
the test. It speaks about the whole window, not about its last day, and it
uses nothing that came after that date.

Three things to keep in mind:

    false alarms    at 5%, unrelated series pass about one window in twenty.
                    Neighbouring windows share almost all their rows, so the
                    false yeses come in blocks that look like a real period.
    short periods   a period much shorter than the window is mostly missed:
                    the rows around it spoil the test for the whole window.
    slow gaps       the slower the gap closes, the longer the window has to be
                    before the test can see the relation at all.

It writes three files into results/ (or the folder given with --out): a CSV
with one row per window, a JSON file with the settings and the periods found,
and a chart with those periods marked under the prices.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to a file, no screen needed

import matplotlib.dates as mdates  # noqa: E402  (the backend has to be set first)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import cointegration  # noqa: E402
import data  # noqa: E402
import run  # noqa: E402
import unit_root  # noqa: E402
from tables import LEVELS  # noqa: E402

# The three levels as a help text shows them: argparse reads a lone % as the start of a format.
LEVELS_HELP = ", ".join(LEVELS).replace("%", "%%")

# The colour of a yes, of a window the study could not test, and of the rows before the first window.
YES, SKIPPED, EMPTY = "#1b64be", "#9a9a9a", "#f2f2f2"


class RollingProblem(Exception):
    """Raised when the windows cannot be built, or when one of them cannot be studied."""


# Refuse a window the data or the minimum number of rows cannot carry.
def check_window(n_rows, window, step, min_rows):
    if step < 1:
        raise RollingProblem(f"the step must be at least 1 row, got {step}.")
    if window < min_rows:
        raise RollingProblem(
            f"a window of {window} rows is under the minimum of {min_rows}. "
            "Lower --min-rows on purpose to allow it."
        )
    if window > n_rows:
        raise RollingProblem(f"a window of {window} rows needs at least {window} shared rows, the data has {n_rows}.")


# The row count at which each window ends: the first as early as the data allows, then one every
# STEP rows, and one more on the last row when the steps do not land on it, so the newest data is always studied.
def window_ends(n_rows, window, step):
    ends = list(range(window, n_rows + 1, step))
    return ends if ends[-1] == n_rows else ends + [n_rows]


# The levels asked for on the command line, checked against the three the tables hold.
def asked_levels(text):
    levels = [level.strip() for level in text.split(",")]
    unknown = [level for level in levels if level not in LEVELS]
    if unknown or len(set(levels)) != len(levels):
        raise RollingProblem(f"--level takes {', '.join(LEVELS)}, each once, separated by commas; got {text!r}.")
    return levels


# Study one window and keep one row of it. The task is the window's prices, the series and the lag criterion.
def one_window(task):
    panel, names, criterion = task
    try:
        result = run.study(panel, names, criterion)
    except (data.DataProblem, cointegration.CointegrationProblem, unit_root.UnitRootProblem) as problem:
        first, last = panel["date"].iloc[0], panel["date"].iloc[-1]
        raise RollingProblem(f"window {first} to {last}: {problem}") from None
    return row(result)


# What one finished study says, flattened into one row of the output.
def row(result):
    names = result["series"]
    out = {
        "start": result["start"],
        "end": result["end"],
        # False when every series is already stable on its own: the study then runs no cointegration test.
        "tested": result["branch"] == "cointegration",
        "lags": result["lags"]["k"],
    }
    if not out["tested"]:
        return out
    tests = result["johansen"]["tests"]
    out["johansen_trace"] = tests[0]["trace"]
    for level in LEVELS:
        rank = cointegration.sequential_rank(tests, "trace_verdict", level)
        out[f"johansen_rank_{level}"] = rank
        # A rank equal to the number of series means each one is stable alone, which is not cointegration.
        out[f"johansen_{level}"] = 0 < rank < len(names)
    if result["case"] == "A":
        pair = result["engle_granger"]
        out["engle_granger_statistic"] = pair["statistic"]
        for level in LEVELS:
            out[f"engle_granger_{level}"] = level in pair["verdict"]["rejected_at"]
        out["constant"], out["slope"] = pair["long_run"]["a"], pair["long_run"]["b"]
        gap = pair["long_run"]["residuals"]
    else:
        for pair in result["pairs"]:
            for level in LEVELS:
                out[f"engle_granger_{pair['x']}_{level}"] = level in pair["verdict"]["rejected_at"]
        gap = result["chart"]["gap"]
    # Where the gap stands on the window's last row, counted in standard deviations of the window's gap.
    # For three series or more there is a gap only when a relation was fitted.
    if gap is not None:
        spread = float(np.std(gap, ddof=1))
        out["gap"], out["gap_spread"] = float(gap[-1]), spread
        out["z"] = float((gap[-1] - np.mean(gap)) / spread)
    return out


# Run the study on every window, on one core or on several, and return one row per window.
def scan(panel, names, window, step=1, criterion="aic", jobs=1):
    tasks = [
        (panel.iloc[end - window : end].reset_index(drop=True), names, criterion)
        for end in window_ends(len(panel), window, step)
    ]
    if jobs == 1:
        rows = [one_window(task) for task in tasks]
    else:
        # Each window is independent, so several cores can share them; the rows come back in order.
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            rows = list(pool.map(one_window, tasks, chunksize=max(1, len(tasks) // (jobs * 8))))
    table = pd.DataFrame(rows)
    # A window that was not tested has no rank: keep the ranks whole numbers with an empty cell there.
    for column in table.columns:
        if column.startswith("johansen_rank_"):
            table[column] = table[column].astype("Int64")
    table["end"] = pd.to_datetime(table["end"])
    table["start"] = pd.to_datetime(table["start"])
    return table


# The tests the chart and the summary show: a label and the start of its columns in the rows.
def shown_tests(names):
    if len(names) == 2:
        return [("Engle-Granger", "engle_granger"), ("Johansen", "johansen")]
    pairs = [(f"Engle-Granger, {names[0]} and {x}", f"engle_granger_{x}") for x in names[1:]]
    return [("Johansen, all series", "johansen")] + pairs


# One test at one level as a column of True and False, False where the window was not tested.
def flags(rows, column):
    if column not in rows:
        return pd.Series(False, index=rows.index)
    return rows[column].eq(True)


# The stretches of windows in a row that say yes: the first and last end date, and how many windows.
def periods(rows, flag):
    values = flag.to_numpy()
    edges = np.flatnonzero(np.diff(np.r_[False, values, False].astype(int)))
    return [
        {"first": rows["end"].iloc[a], "last": rows["end"].iloc[b - 1], "windows": int(b - a)}
        for a, b in zip(edges[::2], edges[1::2])
    ]


# How a date is written: with the time of day only when the data has one.
def date_format(rows):
    intraday = bool((rows["end"] != rows["end"].dt.normalize()).any())
    return "%Y-%m-%d %H:%M" if intraday else "%Y-%m-%d"


# The usual time between two windows, which is how long one yes or no stays the latest answer.
def stride(rows):
    return rows["end"].diff().median() if len(rows) > 1 else pd.Timedelta(days=1)


# Count, for each test and level shown, the share of windows that say yes and the periods they form.
def summary(rows, names, levels):
    out, dates = [], date_format(rows)
    for label, column in shown_tests(names):
        for level in levels:
            flag = flags(rows, f"{column}_{level}")
            out.append({
                "test": label,
                "level": level,
                "windows_yes": int(flag.sum()),
                "share_yes": float(flag.mean()),
                "periods": [
                    {"first": one["first"].strftime(dates), "last": one["last"].strftime(dates),
                     "windows": one["windows"]}
                    for one in periods(rows, flag)
                ],
            })
    return out


# Draw the log prices, and under them one strip per test and level, marked on the dates whose window says yes.
def chart(panel, names, rows, levels, window, path):
    tests = [(label, column, level) for label, column in shown_tests(names) for level in levels]
    figure, (top, strips) = plt.subplots(
        2, 1, figsize=(11, 4.2 + 0.45 * len(tests)), sharex=True,
        gridspec_kw={"height_ratios": [3.2, 0.45 * len(tests) + 0.3], "hspace": 0.1},
    )
    logs, hold = np.log(panel[names].to_numpy()), stride(rows)
    for i, name in enumerate(names):
        top.plot(panel["date"], logs[:, i] - logs[0, i], label=name, linewidth=1.2)
    # Shade the prices where the first test at the first level says yes.
    for one in periods(rows, flags(rows, f"{tests[0][1]}_{tests[0][2]}")):
        top.axvspan(one["first"], one["last"] + hold, color=YES, alpha=0.12, linewidth=0)
    top.axhline(0, color="grey", linewidth=0.5)
    top.set_title(
        f"Log prices, starting from 0. Shaded: {tests[0][0]} says yes at {tests[0][2]} "
        f"for the {window} rows ending on that date",
        fontsize=10, loc="left",
    )
    top.legend(frameon=False, ncol=len(names), loc="upper right")

    first_end = rows["end"].iloc[0]
    for position, (label, column, level) in enumerate(tests):
        y = len(tests) - 1 - position
        flag = flags(rows, f"{column}_{level}")
        strips.broken_barh([bar(panel["date"].iloc[0], first_end)], (y - 0.3, 0.6), color=EMPTY, linewidth=0)
        strips.broken_barh(
            [bar(one["first"], one["last"] + hold) for one in periods(rows, ~rows["tested"])],
            (y - 0.3, 0.6), color=SKIPPED, linewidth=0,
        )
        strips.broken_barh(
            [bar(one["first"], one["last"] + hold) for one in periods(rows, flag)],
            (y - 0.3, 0.6), color=YES, linewidth=0,
        )
        strips.text(
            1.01, y, f"{100 * flag.mean():.0f}% of windows", transform=strips.get_yaxis_transform(),
            va="center", fontsize=9,
        )
    strips.set_yticks(range(len(tests)))
    strips.set_yticklabels([f"{label}, {level}" for label, _, level in tests][::-1])
    strips.set_ylim(-0.6, len(tests) - 0.4)
    strips.tick_params(axis="y", length=0)
    strips.set_title(
        "Blue: yes. Dark grey: not tested, every series was stable alone. Pale: before the first full window.",
        fontsize=9, loc="left",
    )
    strips.xaxis.set_major_formatter(mdates.ConciseDateFormatter(strips.xaxis.get_major_locator()))
    for axis in (top, strips):
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    strips.spines["left"].set_visible(False)
    figure.subplots_adjust(left=0.24, right=0.87, top=0.93, bottom=0.07)
    figure.savefig(path, dpi=110)
    plt.close(figure)


# One bar of a strip, from one date to another, in the units the date axis draws with.
def bar(first, last):
    left = mdates.date2num(first)
    return (left, mdates.date2num(last) - left)


# Write the rows, the settings with the periods, and the chart; return where they went.
def save(panel, names, rows, levels, settings, name, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rows_path, json_path, chart_path = folder / f"{name}.csv", folder / f"{name}.json", folder / f"{name}.png"
    dates = date_format(rows)
    rows.to_csv(rows_path, index=False, date_format=dates)
    details = {
        "series": names,
        "y": names[0],
        "windows": len(rows),
        "first_window_ends": rows["end"].iloc[0].strftime(dates),
        "last_window_ends": rows["end"].iloc[-1].strftime(dates),
        "not_tested": int((~rows["tested"]).sum()),
        "levels": levels,
        "tests": summary(rows, names, levels),
        "settings": settings,
        "rows_file": rows_path.name,
        "run": run.run_details(),
    }
    json_path.write_text(json.dumps(details, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    chart(panel, names, rows, levels, settings["window"], chart_path)
    return [rows_path, json_path, chart_path]


# Read the command line, load the data, study every window and save the result.
def main():
    parser = argparse.ArgumentParser(
        description="Find when 2 to 12 price series were cointegrated: the study of run.py on a moving window."
    )
    run.shared_arguments(parser)
    parser.add_argument("--window", type=int, required=True, help="rows in each window, e.g. 500")
    parser.add_argument("--step", type=int, default=1, help="rows between two windows (default 1: one window per row)")
    parser.add_argument(
        "--level", default="5%",
        help=f"the level a yes is read at, or several to compare: {LEVELS_HELP} (default 5%%)",
    )
    parser.add_argument("--jobs", type=int, default=1, help="processor cores to use (default 1)")
    args = parser.parse_args()

    names = run.asked_names(args)
    try:
        levels = asked_levels(args.level)
        if names:
            run.check_count(names)
        if args.jobs < 1:
            raise RollingProblem(f"--jobs must be at least 1, got {args.jobs}.")
        panel, dropped = data.load_csv(args.csv, names, args.start, args.end, args.min_rows)
        names = names or [column for column in panel.columns if column != "date"]
        check_window(len(panel), args.window, args.step, args.min_rows)
        rows = scan(panel, names, args.window, args.step, args.criterion, args.jobs)
    except (data.DataProblem, cointegration.CointegrationProblem, RollingProblem) as problem:
        parser.exit(1, f"error: {problem}\n")
    settings = {
        "source": Path(args.csv).name,
        "window": args.window,
        "step": args.step,
        "criterion": args.criterion,
        "min_rows": args.min_rows,
        "min_rows_default": data.MIN_ROWS,
        "dropped_rows": dropped,
    }
    name = args.name or "__".join(names) + f"__rolling_{args.window}"
    for path in save(panel, names, rows, levels, settings, run.safe_name(name), args.out):
        print(f"Saved {path}")
    for one in summary(rows, names, levels):
        print(f"{one['test']}, {one['level']}: yes in {one['windows_yes']} of {len(rows)} windows "
              f"({100 * one['share_yes']:.1f}%), {len(one['periods'])} period(s)")


if __name__ == "__main__":
    main()
