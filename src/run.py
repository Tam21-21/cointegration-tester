"""Run the whole cointegration study on 2 to 12 price series from a CSV file.

    python src/run.py examples/prices.csv
    python src/run.py examples/prices.csv --columns GOLD_A,GOLD_B
    python src/run.py examples/prices.csv --columns GOLD_A,GOLD_B --start 2015-01-01 --end 2019-12-31

The first series is y, the one being explained. The script counts them:

    2 series      case A: Engle-Granger first, Johansen to check
    3 to 12       case B: Johansen first, Engle-Granger on y and each x

Then it follows the usual flowchart: every series stationary -> VAR on the
levels; cointegration -> VECM; none -> VAR on the changes; and the Granger
causality test on whichever model was fitted.

It writes a Markdown report, a JSON file with the same numbers and a chart
into results/ (or the folder given with --out).
"""

import argparse
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import cointegration
import data
import models
import report
import unit_root

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


# Refuse a list the tests cannot handle, before any work is done.
def check_count(names):
    if len(names) < 2:
        raise cointegration.CointegrationProblem(f"need at least 2 series, got {names}.")
    if len(names) > cointegration.MAX_SERIES:
        raise cointegration.CointegrationProblem(
            f"{len(names)} series: the Johansen table stops at {cointegration.MAX_SERIES}."
        )
    if len(set(names)) != len(names):
        raise cointegration.CointegrationProblem(f"a series appears twice in {names}.")


# Name the length of one period from the spacing of the dates: minute, five minutes, hour, day, week, month or period.
def period_unit(dates):
    gap = pd.Series(dates).diff().median()
    if gap == pd.Timedelta(minutes=1):
        return "minute"
    if gap == pd.Timedelta(minutes=5):
        return "five_minutes"
    if gap == pd.Timedelta(hours=1):
        return "hour"
    if gap < pd.Timedelta(days=1):
        return "period"
    if gap <= pd.Timedelta(days=5):
        return "day"
    if pd.Timedelta(days=6) <= gap <= pd.Timedelta(days=8):
        return "week"
    if pd.Timedelta(days=25) <= gap <= pd.Timedelta(days=35):
        return "month"
    return "period"


# The whole study, from the list of series to the causality tests.
def study(panel, names, criterion="aic"):
    check_count(names)
    data.check_moves(panel, names)
    logs = data.take_logs(panel)
    levels = logs[names].to_numpy()
    cointegration.check_not_copies(levels, names)
    # Intraday data shows the time of day as well as the date.
    intraday = bool((panel["date"] != panel["date"].dt.normalize()).any())
    time_format = "%Y-%m-%d %H:%M" if intraday else "%Y-%m-%d"
    result = {
        "series": names,
        "y": names[0],
        "case": "A" if len(names) == 2 else "B",
        "start": panel["date"].iloc[0].strftime(time_format),
        "end": panel["date"].iloc[-1].strftime(time_format),
        "time_format": time_format,
        "n_obs": len(panel),
        "unit": period_unit(panel["date"]),
        "chart": {"dates": panel["date"].to_numpy(), "logs": levels, "gap": None},
    }

    # Unit roots, level and change, for every series.
    result["unit_roots"] = [unit_root.integration_order(logs[name], name) for name in names]
    orders = [one["order"] for one in result["unit_roots"]]
    result["all_i1"] = all(order == "I(1)" for order in orders)
    # Johansen's case 2 assumes no drift and no trend in the levels: say if a series has one.
    result["drift_series"] = [one["name"] for one in result["unit_roots"] if one["drift_or_trend"]]

    result["lags"] = cointegration.choose_lags(levels, criterion)

    # Stationary series need no cointegration test, only a VAR on the levels.
    if all(order == "I(0)" for order in orders):
        result["branch"] = "stationary"
        result["model"] = models.var_levels(levels, result["lags"]["p"], names)
        return result

    result["branch"] = "cointegration"
    if result["case"] == "A":
        case_a(result, levels, names)
    else:
        case_b(result, panel, levels, names, criterion)
    return result


# Case A, two series: Engle-Granger first, Johansen to check, then the model.
def case_a(result, levels, names):
    lags = result["lags"]
    engle_granger = cointegration.engle_granger(levels[:, 0], levels[:, 1])
    johansen = cointegration.johansen(levels, lags["k"])
    result["engle_granger"] = engle_granger
    result["johansen"] = johansen
    by_engle_granger = engle_granger["verdict"]["rejected"]
    by_johansen = johansen["rank"] > 0
    result["verdicts"] = {
        "engle_granger": by_engle_granger,
        "johansen": by_johansen,
        "agree": by_engle_granger == by_johansen,
    }
    # Engle-Granger alone finding a relation still means one relation for a pair.
    rank = johansen["rank"] if johansen["rank"] > 0 else int(by_engle_granger)
    result["model"] = fit_model(levels, names, lags, rank)
    if rank == 1:
        result["chart"]["gap"] = engle_granger["long_run"]["residuals"]
    # The one-equation ECM is Engle-Granger's second step, so it needs Engle-Granger's yes.
    if by_engle_granger and rank == 1:
        result["ecm"] = models.ecm(
            levels[:, 0], levels[:, 1], engle_granger["long_run"]["residuals"], lags["k"], names
        )


# Case B, three to twelve series: Johansen first, Engle-Granger on y and each x.
def case_b(result, panel, levels, names, criterion):
    lags = result["lags"]
    johansen = cointegration.johansen(levels, lags["k"])
    result["johansen"] = johansen
    pairs = []
    for i in range(1, len(names)):
        one = cointegration.engle_granger(levels[:, 0], levels[:, i])
        one["x"] = names[i]
        pairs.append(one)
    result["pairs"] = pairs
    cointegrated = [one["x"] for one in pairs if one["verdict"]["rejected"]]
    result["verdicts"] = {
        "johansen_rank": johansen["rank"],
        "cointegrated_pairs": cointegrated,
        # The only real clash: no relation for the system, yet one for a pair.
        "clash": johansen["rank"] == 0 and len(cointegrated) > 0,
    }
    if result["verdicts"]["clash"]:
        result["model"] = {"kind": "none", "why": "clash"}
        # Each cointegrated pair is studied on its own, as case A, on the same dates.
        result["pair_studies"] = [
            study(panel[["date", names[0], x]].copy(), [names[0], x], criterion) for x in cointegrated
        ]
        return
    result["model"] = fit_model(levels, names, lags, johansen["rank"])
    if result["model"]["kind"] == "vecm":
        relation = result["model"]["relations"][0]
        beta = np.array([one["beta"] for one in relation["series"]])
        result["chart"]["gap"] = levels @ beta + relation["constant"]


# Fit the model the flowchart asks for, given the number of relations found.
def fit_model(levels, names, lags, rank):
    if rank >= len(names):
        # Full rank means every series behaves as stationary: the VAR on the levels.
        model = models.var_levels(levels, lags["p"], names)
        model["why"] = "full rank"
        return model
    if rank >= 1:
        return models.vecm(levels, lags["k"], rank, names)
    return models.var_changes(levels, lags["k"], names)


# Record what produced these numbers, so they can be reproduced later.
def run_details():
    import statsmodels

    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        # Not a git copy (a downloaded ZIP), or git is not installed.
        commit = "unknown"
    return {
        "run_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "git_commit": commit,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "statsmodels": statsmodels.__version__,
    }


# Keep what JSON can hold: every number, but not the arrays behind the chart.
def for_json(value):
    if isinstance(value, dict):
        return {
            key: for_json(item)
            for key, item in value.items()
            if key != "chart" and not isinstance(item, np.ndarray)
        }
    if isinstance(value, list):
        return [for_json(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


# Write the report, the JSON and the chart, and return where they went.
def save(result, name, folder=RESULTS):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    result["run"] = run_details()
    report_path = folder / f"{name}.md"
    json_path = folder / f"{name}.json"
    chart_path = folder / f"{name}.png"
    report.chart(result, chart_path)
    report_path.write_text(report.build(result, chart_path.name), encoding="utf-8")
    json_path.write_text(
        json.dumps(for_json(result), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return [report_path, json_path, chart_path]


# The arguments every script shares: the file, the series, the period, the lags and where to save.
def shared_arguments(parser):
    parser.add_argument("csv", help="a CSV file with a date column and one column per price series")
    parser.add_argument(
        "--columns", default=None,
        help="the price columns to use, y first, separated by commas (default: every column but the date)",
    )
    parser.add_argument("--start", default=None, help="first date kept, e.g. 2015-01-01")
    parser.add_argument("--end", default=None, help="last date kept, e.g. 2019-12-31")
    parser.add_argument(
        "--criterion", choices=["aic", "bic", "hqic"], default="aic",
        help="the information criterion that picks the number of lags (default aic)",
    )
    parser.add_argument(
        "--min-rows", type=int, default=data.MIN_ROWS,
        help=f"fewest shared rows accepted (default {data.MIN_ROWS}); lowering it is written in the output",
    )
    parser.add_argument("--out", default=str(RESULTS), help="the folder the files go to (default results/)")
    parser.add_argument(
        "--name", default=None,
        help="the output file name, instead of one built from the series and dates",
    )


# The series named on the command line, y first, or None when every column is to be used.
def asked_names(args):
    return [name.strip() for name in args.columns.split(",")] if args.columns else None


# Keep only letters, digits, dots, dashes and underscores, so the name is a safe file name.
def safe_name(name):
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)


# Read the command line, load the data, run the study and save it.
def main():
    parser = argparse.ArgumentParser(
        description="Cointegration study on 2 to 12 price series from a CSV file (y first)."
    )
    shared_arguments(parser)
    args = parser.parse_args()

    names = asked_names(args)
    try:
        if names:
            check_count(names)
        panel, dropped = data.load_csv(args.csv, names, args.start, args.end, args.min_rows)
        names = names or [column for column in panel.columns if column != "date"]
        result = study(panel, names, args.criterion)
    except (data.DataProblem, cointegration.CointegrationProblem) as problem:
        parser.exit(1, f"error: {problem}\n")
    result["settings"] = {
        "source": Path(args.csv).name,
        "criterion": args.criterion,
        "min_rows": args.min_rows,
        "min_rows_default": data.MIN_ROWS,
        "dropped_rows": dropped,
    }
    name = "__".join(names)
    if args.start or args.end:
        name += f"__{args.start or 'start'}_{args.end or 'end'}"
    if args.name:
        name = args.name
    for path in save(result, safe_name(name), args.out):
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
