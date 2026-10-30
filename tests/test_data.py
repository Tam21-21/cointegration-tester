"""Tests for data.py: the loading rules that protect every later test.

Every test builds its own tiny file, so the right answer is known before the
code runs.
"""

import numpy as np
import pandas as pd
import pytest

import data


# Write a small CSV file and return its path.
def write_csv(folder, text):
    path = folder / "prices.csv"
    path.write_text(text)
    return path


def test_columns_are_read_in_the_order_asked(tmp_path):
    path = write_csv(tmp_path, "date,A,B\n2020-01,1,10\n2020-02,2,20\n")

    panel, _ = data.load_csv(path, ["B", "A"], min_rows=1)

    assert list(panel.columns) == ["date", "B", "A"]
    assert list(panel["B"]) == [10, 20]


def test_every_column_but_the_date_is_used_when_none_is_asked(tmp_path):
    path = write_csv(tmp_path, "A,Date,B\n1,2020-01-01,10\n2,2020-01-02,20\n")

    panel, _ = data.load_csv(path, min_rows=1)

    # The date column is found whatever its case and its place.
    assert list(panel.columns) == ["date", "A", "B"]


def test_a_missing_column_says_what_is_there(tmp_path):
    path = write_csv(tmp_path, "date,A,B\n2020-01,1,10\n")

    with pytest.raises(data.DataProblem) as raised:
        data.load_csv(path, ["A", "C"], min_rows=1)

    assert "C" in str(raised.value)
    assert "It has: date, A, B" in str(raised.value)


def test_a_file_without_a_date_column_is_refused(tmp_path):
    path = write_csv(tmp_path, "day,A,B\n2020-01,1,10\n")

    with pytest.raises(data.DataProblem) as raised:
        data.load_csv(path, min_rows=1)

    assert "named 'date'" in str(raised.value)


def test_a_missing_file_is_named(tmp_path):
    with pytest.raises(data.DataProblem) as raised:
        data.load_csv(tmp_path / "nowhere.csv")

    assert "nowhere.csv: no such file" in str(raised.value)


def test_an_empty_file_is_refused(tmp_path):
    path = write_csv(tmp_path, "")

    with pytest.raises(data.DataProblem) as raised:
        data.load_csv(path)

    assert "cannot be read as a CSV file" in str(raised.value)


def test_a_date_with_a_missing_price_is_dropped_not_filled(tmp_path):
    # A has no price on 2020-02: the date goes for both series, and nothing is invented.
    path = write_csv(tmp_path, "date,A,B\n2020-01,1,10\n2020-02,,20\n2020-03,3,30\n")

    panel, dropped = data.load_csv(path, ["A", "B"], min_rows=1)

    assert dropped == 1
    assert list(panel["date"].dt.strftime("%Y-%m")) == ["2020-01", "2020-03"]
    assert list(panel["B"]) == [10, 30]


def test_text_in_a_price_column_is_refused_with_its_line(tmp_path):
    path = write_csv(tmp_path, "date,A,B\n2020-01,1,10\n2020-02,oops,20\n")

    with pytest.raises(data.DataProblem) as raised:
        data.load_csv(path, ["A", "B"], min_rows=1)

    assert "column A" in str(raised.value)
    assert "'oops' on line 3" in str(raised.value)


def test_an_endless_price_is_refused_with_its_line(tmp_path):
    path = write_csv(tmp_path, "date,A,B\n2020-01,1,10\n2020-02,inf,20\n")

    with pytest.raises(data.DataProblem) as raised:
        data.load_csv(path, ["A", "B"], min_rows=1)

    assert "column A holds 1 endless value(s) (inf), the first on line 3" in str(raised.value)


def test_a_date_that_cannot_be_read_is_refused(tmp_path):
    path = write_csv(tmp_path, "date,A,B\n2020-01-01,1,10\nyesterday,2,20\n")

    with pytest.raises(data.DataProblem) as raised:
        data.load_csv(path, ["A", "B"], min_rows=1)

    assert "cannot be read as dates" in str(raised.value)


def test_repeated_dates_are_refused(tmp_path):
    path = write_csv(tmp_path, "date,A,B\n2020-01,1,10\n2020-01,2,20\n")

    with pytest.raises(data.DataProblem) as raised:
        data.load_csv(path, ["A", "B"], min_rows=1)

    assert "repeated date" in str(raised.value)


def test_dates_are_sorted(tmp_path):
    path = write_csv(tmp_path, "date,A,B\n2020-03,3,30\n2020-01,1,10\n2020-02,2,20\n")

    panel, _ = data.load_csv(path, ["A", "B"], min_rows=1)

    assert list(panel["A"]) == [1, 2, 3]


def test_start_and_end_cut_the_sample_and_are_kept(tmp_path):
    path = write_csv(tmp_path, "date,A,B\n2020-01,1,10\n2020-02,2,20\n2020-03,3,30\n2020-04,4,40\n")

    panel, _ = data.load_csv(path, ["A", "B"], start="2020-02", end="2020-03", min_rows=1)

    assert list(panel["A"]) == [2, 3]


def test_too_few_rows_is_refused(tmp_path):
    path = write_csv(tmp_path, "date,A,B\n2020-01,1,10\n2020-02,2,20\n2020-03,3,30\n")

    with pytest.raises(data.DataProblem) as raised:
        data.load_csv(path, ["A", "B"])

    # The message says how many rows there were and how many are needed.
    assert "only 3" in str(raised.value)
    assert str(data.MIN_ROWS) in str(raised.value)


def test_times_with_a_time_zone_are_turned_into_utc(tmp_path):
    # Winter and summer offsets in the same file: one hour of New York trading on each side of a clock change.
    path = write_csv(
        tmp_path,
        "date,A,B\n2024-03-08 09:30:00-05:00,1,10\n2024-03-11 09:30:00-04:00,2,20\n",
    )

    panel, _ = data.load_csv(path, ["A", "B"], min_rows=1)

    assert list(panel["date"]) == [pd.Timestamp("2024-03-08 14:30"), pd.Timestamp("2024-03-11 13:30")]


def test_dates_are_read_as_dates(tmp_path):
    path = write_csv(tmp_path, "date,A,B\n2020-01,1,10\n2020-02,2,20\n")

    panel, _ = data.load_csv(path, ["A", "B"], min_rows=1)

    assert panel["date"].iloc[0] == pd.Timestamp("2020-01-01")


def test_logs_are_taken_and_the_date_is_left_alone(as_panel):
    panel = as_panel({"A": [1.0, np.e], "B": [10.0, 100.0]})

    logged = data.take_logs(panel)

    assert logged["A"].tolist() == pytest.approx([0.0, 1.0])
    assert logged["date"].equals(panel["date"])
    # The original table is not changed.
    assert panel["A"].tolist() == [1.0, np.e]


def test_a_price_at_or_below_zero_is_refused(as_panel):
    panel = as_panel({"A": [1.0, 0.0], "B": [10.0, 11.0]})

    with pytest.raises(data.DataProblem) as raised:
        data.take_logs(panel)

    assert "at or below zero" in str(raised.value)
