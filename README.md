# cointegration-tester

[![tests](https://github.com/Tam21-21/cointegration-tester/actions/workflows/tests.yml/badge.svg)](https://github.com/Tam21-21/cointegration-tester/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-blue)
[![license](https://img.shields.io/github/license/Tam21-21/cointegration-tester)](LICENSE)

Give it a CSV of prices. It tells you whether the series move together over the long run, and writes the full econometric study as a report.

![Example chart: two made-up prices and the gap between them](examples/report/TWIN_A__TWIN_B.png)

## What it does

Two prices are **cointegrated** when each one wanders on its own, but the gap between them keeps coming back to the same level. That is the idea behind pairs trading: when the gap is wide, bet on it closing.

This tool runs the classic tests on 2 to 12 price series, in the standard order, and writes every number into a report you can read:

1. **Are the prices stationary?** Augmented Dickey-Fuller test on each series, in level and in change.
2. **How many lags?** A VAR (vector autoregression, a model where each series is explained by the recent past of all of them) picks the number of lags with AIC, BIC or HQ.
3. **Is there a long-run relation?** The Engle-Granger test and the Johansen test, side by side.
4. **How does the gap close?** An error correction model (VECM) if a relation is found, a VAR in changes if not. It gives the hedge ratio, which series closes the gap, and the half-life: how long half of a gap takes to disappear.
5. **Does one series help predict the other?** Granger causality tests on the fitted model.
6. **Is the model sound?** Residual checks for autocorrelation, normality and changing variance.

Each run writes three files: a Markdown report, a JSON file with the same numbers, and a chart. See the [example report](examples/report/TWIN_A__TWIN_B.md).

## Quick start

You need Python 3.12 or newer.

```bash
git clone https://github.com/Tam21-21/cointegration-tester.git
cd cointegration-tester
python -m pip install -r requirements.txt

python src/run.py examples/prices.csv --columns TWIN_A,TWIN_B
```

The report, the JSON and the chart appear in `results/`.

The example prices are made up (`examples/make_example_data.py`), so the right answer is known: `TWIN_A` and `TWIN_B` are tied together, `LONER` is not. Try `--columns TWIN_A,LONER` to see a pair with no relation.

## Use your own prices

Put your prices in a CSV file with one `date` column and one column per series:

```csv
date,AAA,BBB
2020-01-02,143.95,14.47
2020-01-03,145.86,14.66
2020-01-06,147.39,14.81
```

Then run:

```bash
python src/run.py my_prices.csv --columns AAA,BBB
```

The first column you name is the series being explained (y). Use adjusted prices (for splits and dividends) when you have them. Dates can be daily, weekly, monthly or intraday (`2024-01-02 09:30`).

| Option | What it does | Default |
|---|---|---|
| `--columns A,B,C` | the series to test, y first | every column but the date |
| `--start 2015-01-01` | first date kept | the first date in the file |
| `--end 2019-12-31` | last date kept | the last date in the file |
| `--criterion bic` | how the number of lags is chosen: `aic`, `bic` or `hqic` | `aic` |
| `--min-rows 100` | the fewest rows accepted; a lower value is written in the report | 250 |
| `--out folder` | where the files go | `results/` |
| `--name my_study` | the file name | built from the series and dates |

What the tool does with your file:

- It keeps only the dates where every series has a price, and says in the report how many it dropped. It never fills in a missing price.
- It refuses, with a message saying what is wrong and where: a missing column, text in a price column, a price at or below zero, a repeated date, a price that never moves, or two series that are copies of each other.

## Find when the series were cointegrated

Relations between real prices come and go. `rolling.py` runs the same study on a moving window and marks the dates where it passes:

```bash
python src/rolling.py my_prices.csv --columns AAA,BBB --window 500
```

A window is the last 500 rows ending on one date. A yes on a date means: the 500 rows ending that day passed the test. It speaks about the whole window, not about its last day, and it uses nothing that came after it.

It takes the options above, plus:

| Option | What it does | Default |
|---|---|---|
| `--window 500` | rows in each window (required, at least `--min-rows`) | |
| `--step 5` | rows between two windows | 1 |
| `--level 5%,10%` | the level a yes is read at: `1%`, `5%`, `10%`, or several to compare | `5%` |
| `--jobs 4` | processor cores to use | 1 |

It writes a CSV with one row per window (both tests at the three levels, the slope, and z: where the gap stands on the window's last date, counted in spreads of that window's gap), a JSON file with the periods found, and a chart with those periods marked under the prices.

## Try a z-score rule

`backtest.py` replays a simple rule on a pair, using the windows `rolling.py` saved:

```bash
python src/rolling.py my_prices.csv --columns AAA,BBB --window 500 --level 5%,10%
python src/backtest.py my_prices.csv results/AAA__BBB__rolling_500.json --cost 0.001
```

The rule: trade only while the pair passes the Engle-Granger test on the window ending that date. Sell the gap when z is above 2, buy it when z is below -2, close when z is back at 0 or as soon as the test stops passing. It runs once per level and once with no switch at all, side by side.

| Option | What it does | Default |
|---|---|---|
| `--cost 0.001` | the cost of buying or selling, as a share of the money traded (required) | |
| `--entry 2` | open a trade when z is beyond this | 2 |
| `--exit 0` | close it when z is back at this | 0 |
| `--delay 1` | rows between a decision and its trade | 1 |
| `--legs y` | trade y alone, not y against x | `both` |
| `--trade-columns A_ADJ,B_ADJ` | the columns the money is counted on, when they differ from the tested ones | the tested ones |
| `--level 5%` | the level of the switch | those of the windows |
| `--freeze` | fit, freeze, trade, fit again (see below) | off |

A decision read on one date is traded one row later and earns from the row after that, so it never earns a return it could have seen. For futures, test the real prices and count the money on prices adjusted for the change of contract (`--trade-columns`).

Read every row, the test and the trade get in each other's way: a stretched gap is what the rule wants to trade and also what makes the test fail. `--freeze` reads the windows the way pairs trading is usually tested. Each window's line, its spread and its test result are kept until the next window ends, z is measured against that frozen line on every date in between, and a trade still open when the next window ends is closed there:

```bash
python src/rolling.py my_prices.csv --columns AAA,BBB --window 1250 --step 250
python src/backtest.py my_prices.csv results/AAA__BBB__rolling_1250.json --cost 0.001 --freeze
```

## Checked on made-up data

The tests and the example run on series built from a formula, so the right answer is known. `examples/monte_carlo.py` runs the whole study 200 times per case, on 1,000 days each:

| Case | What should happen | What happened |
|---|---|---|
| Two unrelated random walks | a false alarm about 5 % of the time | Engle-Granger 6.5 %, Johansen 5.0 % |
| Two tied series (true slope 1.2, true half-life 6.6 days) | the relation is found | found 92 % of the time; median slope 1.203, median half-life 6.2 days |
| Three series tied by one relation | Johansen finds one relation | exactly one relation 94.5 % of the time |

All 8 % of misses in the second case come from the first step (see Limits).

## Limits

- **The stationarity step can be wrong.** It runs up to three ADF tests in a row, so it calls a pure random walk stationary about 1 time in 10 (between 7.5 and 15 % in the simulations), not 1 in 20. When that happens to every series, the study skips the cointegration tests. The report always shows each step, so you can see it.
- **Johansen always uses case 2**: a constant inside the long-run relation, no trend. If a series has a clear drift, the report says so.
- **Cointegration in the past does not promise it in the future.** Relations between real prices break. Test on one period, check on the next.
- **The critical value tables stop at 12 series.**
- **A moving window raises false alarms in blocks.** At 5 %, unrelated series pass about one window in twenty, and neighbouring windows share almost all their rows, so the false yeses sit next to each other and look like a real period.
- **A moving window misses short periods and slow gaps.** A period much shorter than the window is mostly missed, and the slower the gap closes, the longer the window must be before the test sees the relation at all.
- **A backtest is not a promise.** It says what a rule would have done on past prices. A handful of trades proves nothing: read the number of trades before the return.

## How the code is organised

```
src/
  run.py            the command line: reads the file, runs the study, saves the files
  rolling.py        the study on a moving window: when the series were cointegrated
  backtest.py       a z-score rule on a pair, on the windows of rolling.py
  data.py           reads the CSV and checks it
  unit_root.py      ADF tests (stationarity)
  cointegration.py  lag choice, Engle-Granger, Johansen
  models.py         error correction models, VARs, Granger causality, residual checks
  report.py         writes the Markdown report and draws the chart
  tables.py         critical value tables, each with its source
examples/
  prices.csv              made-up prices with a known answer
  make_example_data.py    makes prices.csv
  monte_carlo.py          the check on made-up data above
  report/                 the example report
tests/                    the tests, all on made-up data
```

## Run the tests

```bash
python -m pytest
```

They also run on every push, on Linux, Windows and macOS with Python 3.12 to 3.14 (the badge at the top).

## References

- Dickey, D. A. and Fuller, W. A. (1981). Likelihood ratio statistics for autoregressive time series with a unit root. *Econometrica*, 49(4), 1057-1072.
- Engle, R. F. and Granger, C. W. J. (1987). Co-integration and error correction: representation, estimation, and testing. *Econometrica*, 55(2), 251-276.
- Engle, R. F. and Yoo, B. S. (1987). Forecasting and testing in co-integrated systems. *Journal of Econometrics*, 35(1), 143-159.
- Johansen, S. (1991). Estimation and hypothesis testing of cointegration vectors in Gaussian vector autoregressive models. *Econometrica*, 59(6), 1551-1580.
- MacKinnon, J. G., Haug, A. A. and Michelis, L. (1999). Numerical distribution functions of likelihood ratio tests for cointegration. *Journal of Applied Econometrics*, 14(5), 563-577.

## License

[MIT](LICENSE)
