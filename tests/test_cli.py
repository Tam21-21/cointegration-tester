"""Tests for the command line: run src/run.py the way a user would.

Each test starts a new Python process on a small made-up file, so these tests
see what a user sees: the files written, the exit code and the error message.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RUN = Path(__file__).resolve().parent.parent / "src" / "run.py"


# Run the command line from a given folder and return the finished process.
def run_cli(arguments, folder):
    return subprocess.run(
        [sys.executable, str(RUN)] + [str(one) for one in arguments],
        cwd=folder, capture_output=True, text=True,
    )


# Write a price file with two tied series and one unrelated series.
def write_prices(path, n=400, seed=0):
    generator = np.random.default_rng(seed)
    x = np.cumsum(generator.normal(scale=0.01, size=n))
    y = 0.8 * x + generator.normal(scale=0.005, size=n)
    z = np.cumsum(generator.normal(scale=0.01, size=n))
    pd.DataFrame({
        "date": pd.bdate_range("2020-01-01", periods=n).strftime("%Y-%m-%d"),
        "Y": np.exp(4 + y), "X": np.exp(3 + x), "Z": np.exp(5 + z),
    }).to_csv(path, index=False)
    return path


def test_a_run_writes_the_report_the_json_and_the_chart(tmp_path):
    prices = write_prices(tmp_path / "prices.csv")

    done = run_cli([prices, "--columns", "Y,X", "--out", tmp_path / "out"], tmp_path)

    assert done.returncode == 0, done.stderr
    names = sorted(path.name for path in (tmp_path / "out").iterdir())
    assert names == ["Y__X.json", "Y__X.md", "Y__X.png"]
    result = json.loads((tmp_path / "out" / "Y__X.json").read_text(encoding="utf-8"))
    assert result["verdicts"]["engle_granger"] is True
    assert result["settings"]["dropped_rows"] == 0


def test_every_column_is_used_when_none_is_given(tmp_path):
    prices = write_prices(tmp_path / "prices.csv")

    done = run_cli([prices, "--out", tmp_path / "out"], tmp_path)

    assert done.returncode == 0, done.stderr
    assert (tmp_path / "out" / "Y__X__Z.md").exists()


def test_it_runs_from_any_folder_and_writes_to_results_by_default(tmp_path):
    # Started from a folder that has nothing to do with the project.
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    prices = write_prices(elsewhere / "prices.csv")

    done = run_cli([prices, "--columns", "Y,X", "--name", "from_elsewhere"], elsewhere)

    default = RUN.parent.parent / "results"
    written = [default / f"from_elsewhere.{ending}" for ending in ("md", "json", "png")]
    try:
        assert done.returncode == 0, done.stderr
        assert all(path.exists() for path in written)
    finally:
        for path in written:
            path.unlink(missing_ok=True)


def test_start_and_end_go_into_the_file_name(tmp_path):
    prices = write_prices(tmp_path / "prices.csv", n=600)

    done = run_cli([prices, "--columns", "Y,X", "--start", "2020-03-01", "--end", "2021-12-31",
                    "--out", tmp_path / "out"], tmp_path)

    assert done.returncode == 0, done.stderr
    assert (tmp_path / "out" / "Y__X__2020-03-01_2021-12-31.md").exists()


def test_a_bad_column_ends_with_a_clear_message_and_no_traceback(tmp_path):
    prices = write_prices(tmp_path / "prices.csv")

    done = run_cli([prices, "--columns", "Y,GOLD", "--out", tmp_path / "out"], tmp_path)

    assert done.returncode == 1
    assert "no column GOLD. It has: date, Y, X, Z" in done.stderr
    assert "Traceback" not in done.stderr
    assert not (tmp_path / "out").exists()


def test_a_series_named_twice_is_refused(tmp_path):
    prices = write_prices(tmp_path / "prices.csv")

    done = run_cli([prices, "--columns", "Y,Y"], tmp_path)

    assert done.returncode == 1
    assert "appears twice" in done.stderr


def test_a_missing_file_is_named(tmp_path):
    done = run_cli([tmp_path / "nowhere.csv"], tmp_path)

    assert done.returncode == 1
    assert "nowhere.csv: no such file" in done.stderr
    assert "Traceback" not in done.stderr


def test_a_flat_series_is_refused(tmp_path):
    path = write_prices(tmp_path / "prices.csv")
    table = pd.read_csv(path)
    table["Z"] = 10.0
    table.to_csv(path, index=False)

    done = run_cli([path, "--columns", "Y,Z"], tmp_path)

    assert done.returncode == 1
    assert "Z: the price never changes" in done.stderr


def test_a_copied_series_is_refused(tmp_path):
    path = write_prices(tmp_path / "prices.csv")
    table = pd.read_csv(path)
    table["Z"] = 3 * table["Y"]
    table.to_csv(path, index=False)

    done = run_cli([path, "--columns", "Y,Z"], tmp_path)

    assert done.returncode == 1
    assert "exact copy" in done.stderr
    assert "Traceback" not in done.stderr


def test_odd_column_names_still_give_safe_file_names(tmp_path):
    path = write_prices(tmp_path / "prices.csv")
    table = pd.read_csv(path).rename(columns={"Y": "Gold ETF", "X": "Silver/ETF"})
    table.to_csv(path, index=False)

    done = run_cli([path, "--columns", "Gold ETF,Silver/ETF", "--out", tmp_path / "out"], tmp_path)

    assert done.returncode == 0, done.stderr
    assert (tmp_path / "out" / "Gold_ETF__Silver_ETF.md").exists()


def test_the_help_lists_every_option(tmp_path):
    done = run_cli(["--help"], tmp_path)

    assert done.returncode == 0
    for option in ("--columns", "--start", "--end", "--criterion", "--min-rows", "--out", "--name"):
        assert option in done.stdout


def test_every_script_can_print_its_help():
    # Python 3.14 checks the help texts as soon as the options are declared, so this also guards every run.
    for script in ("run.py", "rolling.py", "backtest.py"):
        done = subprocess.run([sys.executable, str(RUN.parent / script), "--help"], capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
        assert "usage:" in done.stdout
