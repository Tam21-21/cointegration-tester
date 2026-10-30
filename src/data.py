"""Load the prices from a CSV file and put them in logs.

    load_csv    the chosen price columns of a CSV file that has a date column
    take_logs   every price in logs

The CSV needs one date column (named "date", in any case) and one column per
price series. Rules:

- Only the dates where every chosen series has a price are kept. A missing
  price is never filled forward: an invented flat day would look like a real
  day of zero change and push every test towards stationarity. The number of
  dates dropped this way is returned, so the report can say it.
- A price must be a number above zero, because the study works on logs,
  and must move at least once.
- A date may appear only once.
- A time with a time zone is turned into UTC.
"""

import numpy as np
import pandas as pd

# Fewer shared rows than this and the tests mean nothing: about one trading year of days.
MIN_ROWS = 250


class DataProblem(Exception):
    """Raised when the file cannot be read as prices, or holds too few rows."""


# Read the chosen columns of a CSV file (every column but the date when none is chosen).
# Return the prices and the number of dates dropped because a series had no price.
def load_csv(path, columns=None, start=None, end=None, min_rows=MIN_ROWS):
    try:
        table = pd.read_csv(path)
    except FileNotFoundError:
        raise DataProblem(f"{path}: no such file.") from None
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as problem:
        raise DataProblem(f"{path}: cannot be read as a CSV file ({problem}).") from None
    date = date_column(path, table)
    if columns is None:
        columns = [column for column in table.columns if column != date]
    columns = list(columns)
    missing = [column for column in columns if column not in table.columns]
    if missing:
        raise DataProblem(
            f"{path}: no column {', '.join(missing)}. It has: {', '.join(map(str, table.columns))}"
        )
    if date in columns:
        raise DataProblem(f"{path}: the date column {date!r} cannot also be a price series.")
    panel = table[[date] + columns].rename(columns={date: "date"})
    for column in columns:
        check_numbers(path, panel, column)
    panel["date"] = read_dates(path, panel["date"])
    complete = panel.dropna()
    dropped = len(panel) - len(complete)
    return cut(complete, columns, start, end, min_rows), dropped


# Find the date column: the one named "date", whatever its case.
def date_column(path, table):
    found = [column for column in table.columns if str(column).strip().lower() == "date"]
    if len(found) != 1:
        raise DataProblem(
            f"{path}: needs exactly one column named 'date', found {len(found)}. "
            f"It has: {', '.join(map(str, table.columns))}"
        )
    return found[0]


# Refuse a price column that holds text or an endless value, and say which value is the problem.
def check_numbers(path, panel, column):
    if pd.api.types.is_numeric_dtype(panel[column]):
        endless = panel[column][np.isinf(panel[column])]
        if len(endless):
            raise DataProblem(
                f"{path}: column {column} holds {len(endless)} endless value(s) (inf), "
                f"the first on line {endless.index[0] + 2} of the file."
            )
        return
    numbers = pd.to_numeric(panel[column], errors="coerce")
    bad = panel[column][numbers.isna() & panel[column].notna()]
    raise DataProblem(
        f"{path}: column {column} holds {len(bad)} value(s) that are not numbers, "
        f"the first is {bad.iloc[0]!r} on line {bad.index[0] + 2} of the file."
    )


# Turn the date column into dates, and say which value cannot be read.
def read_dates(path, values):
    try:
        # A time with a zone, such as 09:30-05:00, is turned into UTC; a time without one is kept as it is.
        dates = pd.to_datetime(values, utc=True)
    except (ValueError, TypeError) as problem:
        raise DataProblem(f"{path}: the date column cannot be read as dates ({problem}).") from None
    return dates.dt.tz_localize(None)


# Sort by date, keep the period asked for, and refuse repeated dates or too short a sample.
def cut(panel, names, start, end, min_rows):
    panel = panel.sort_values("date").reset_index(drop=True)
    repeated = panel["date"][panel["date"].duplicated()]
    if len(repeated):
        raise DataProblem(
            f"{', '.join(names)}: {len(repeated)} repeated date(s) in the data, the first is {repeated.iloc[0]}."
        )
    if start is not None:
        panel = panel[panel["date"] >= pd.Timestamp(start)]
    if end is not None:
        panel = panel[panel["date"] <= pd.Timestamp(end)]
    panel = panel.reset_index(drop=True)
    if len(panel) < min_rows:
        raise DataProblem(
            f"{', '.join(names)}: only {len(panel)} shared rows between "
            f"{start or 'the start'} and {end or 'the end'}, need at least {min_rows}."
        )
    return panel


# Refuse a series whose price never changes: no test can say anything about it.
def check_moves(panel, names):
    flat = [name for name in names if panel[name].nunique() == 1]
    if flat:
        raise DataProblem(
            f"{', '.join(flat)}: the price never changes over the {len(panel)} rows, so there is nothing to test."
        )


# Replace every price with its log, refusing prices at or below zero.
def take_logs(panel):
    logged = panel.copy()
    for column in panel.columns:
        if column == "date":
            continue
        bad = int((panel[column] <= 0).sum())
        if bad:
            raise DataProblem(f"{column}: {bad} price(s) at or below zero have no log.")
        logged[column] = np.log(panel[column])
    return logged
