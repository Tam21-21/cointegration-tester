# Cointegration study: TWIN_A, TWIN_B

|  |  |
| :--- | ---: |
| Explained series (y) | TWIN_A |
| Explanatory series | TWIN_B |
| Period | 2017-01-02 to 2024-08-30 |
| Observations | 2000 (trading days) |
| Approach | case A: two series, Engle-Granger first, Johansen to check |
| Prices | in logs |

Made on 2026-10-30 22:30:50 UTC by `src/run.py` (statsmodels 0.14.6). No number is typed by hand.

![Chart](TWIN_A__TWIN_B.png)

## Are the series stationary?

Augmented Dickey-Fuller (ADF) test, with the sequential strategy: start from model 3 (constant and trend), drop the trend when it is not significant (model 2), then the constant (model 1). The null hypothesis is a unit root: the series wanders and does not come back to a level. While it is not rejected, the t-statistics of the constant and of the trend are read in the Dickey-Fuller table, not in the Student t table. Lags chosen by AIC.

| Series | Level: model kept | ADF t | 5 % | Prob. | Change: model kept | ADF t | 5 % | Prob. | Order |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TWIN_A | 1 (no constant, no trend) | -1.1026 | -1.9411 | 0.2448 | 1 (no constant, no trend) | -45.3430 | -1.9411 | 0.0000 | I(1) |
| TWIN_B | 1 (no constant, no trend) | -1.3058 | -1.9411 | 0.1771 | 1 (no constant, no trend) | -45.0474 | -1.9411 | 0.0000 | I(1) |

**TWIN_A, level.** Model 3: ADF t = -2.19 > -3.41, unit root not rejected; t of the trend = 1.80 < 2.78 (Dickey-Fuller, T=inf), not significant; t of the constant = 2.17 < 3.08 (Dickey-Fuller, T=inf), not significant. Model 2: ADF t = -1.28 > -2.86, unit root not rejected; t of the constant = 1.23 < 2.52 (Dickey-Fuller, T=inf), not significant. Model 1: ADF t = -1.10 > -1.94, unit root not rejected. Model kept: 1 (no constant, no trend), 0 lag(s).

**TWIN_A, change.** Model 3: ADF t = -45.35 < -3.41, unit root rejected; t of the trend = 0.35 < 1.96 (normal distribution), not significant; t of the constant = 0.22 < 1.96 (normal distribution), not significant. Model 2: ADF t = -45.36 < -2.86, unit root rejected; t of the constant = 1.05 < 1.96 (normal distribution), not significant. Model 1: ADF t = -45.34 < -1.94, unit root rejected. Model kept: 1 (no constant, no trend), 0 lag(s).

**TWIN_B, level.** Model 3: ADF t = -1.77 > -3.41, unit root not rejected; t of the trend = 1.55 < 2.78 (Dickey-Fuller, T=inf), not significant; t of the constant = 1.74 < 3.08 (Dickey-Fuller, T=inf), not significant. Model 2: ADF t = -0.94 > -2.86, unit root not rejected; t of the constant = 0.86 < 2.52 (Dickey-Fuller, T=inf), not significant. Model 1: ADF t = -1.31 > -1.94, unit root not rejected. Model kept: 1 (no constant, no trend), 0 lag(s).

**TWIN_B, change.** Model 3: ADF t = -45.06 < -3.41, unit root rejected; t of the trend = 0.40 < 1.96 (normal distribution), not significant; t of the constant = 0.28 < 1.96 (normal distribution), not significant. Model 2: ADF t = -45.07 < -2.86, unit root rejected; t of the constant = 1.26 < 1.96 (normal distribution), not significant. Model 1: ADF t = -45.05 < -1.94, unit root rejected. Model kept: 1 (no constant, no trend), 0 lag(s).

**Conclusion.** Every series is I(1): it wanders in level and becomes stationary in change. This is what the cointegration tests assume.

**Johansen case.** No series keeps a constant or a trend in level: no drift, which fits case 2 (a constant only inside the relation).

## How many lags?

A VAR is fitted on the series in level, with a constant, with 1 to 12 lags, on the same sample (1988 observations). Each criterion picks the number of lags p that makes it smallest.

| Criterion | Lags p |
| :--- | ---: |
| Akaike (AIC) | 1 * |
| Schwarz (SC) | 1 |
| Hannan-Quinn (HQ) | 1 |

\* criterion used.

The error correction model is written in changes, which uses up one lag: Johansen and the model use p - 1 = 0 lag(s).
With p - 1 = 0, the model has no short-run terms, only the error correction.

## Long-run relation (least squares)

    ln(TWIN_A) = a + b ln(TWIN_B) + residual

Sample: 2017-01-02 to 2024-08-30, 2000 observations.

| Variable | Coefficient | Std. error | t | Prob. |
| :--- | ---: | ---: | ---: | ---: |
| C | 0.5666 | 0.0089 | 63.4839 | 0.0000 |
| ln(TWIN_B) | 1.1816 | 0.0024 | 482.3601 | 0.0000 |

R² = 0.9915, Durbin-Watson = 0.2063.

**Reading.** When TWIN_B rises by 1 %, TWIN_A rises by 1.18 % on average. High t-statistics prove nothing on their own: two wandering series often give a spurious regression. A very low Durbin-Watson points to a persistent residual, and that is exactly what the next test looks at.

## Engle-Granger cointegration test

Is the residual of the long-run relation stationary? ADF test with no constant and no trend, lags chosen by AIC. The residual was fitted to be as small as possible, so it needs the Engle-Granger critical values, not those of the ordinary ADF test.

| Critical values | ADF t | 1 % | 5 % | 10 % | Prob. | No cointegration |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Engle-Granger, MacKinnon (values for this sample size) | -10.4177 | -3.9019 | -3.3392 | -3.0466 | 0.0000 | rejected at 1 % |
| Engle and Yoo (1987), row T=200 | -10.4177 | -4.07 | -3.37 | -3.02 |  | rejected at 1 % |
| Ordinary ADF, not to be used here | -10.4177 | -2.5669 | -1.9411 | -1.6167 | 0.0000 | rejected at 1 % |

Lags kept: 0. Sample: 2017-01-02 to 2024-08-30, 2000 observations.

**Reading.** The residual is stationary at 5 %: the two series are cointegrated.

## Johansen cointegration test

Case 2: a constant only inside the long-run relation, no trend (EViews option 2). Lags in changes: 0. Critical values of MacKinnon, Haug and Michelis (1999), the ones EViews shows. The test is read from the top and stops at the first hypothesis that is not rejected.

Sample: 2017-01-03 to 2024-08-30, 1999 observations.

**Trace test**

| Hypothesis | Eigenvalue | Statistic | 1 % | 5 % | 10 % | Conclusion |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| No relation | 0.0518 | 108.6907 | 25.08 | 20.26 | 17.98 | rejected at 1 % |
| At most 1 | 0.0012 | 2.4524 | 12.76 | 9.16 | 7.56 | not rejected |

**Maximum eigenvalue test**

| Hypothesis | Eigenvalue | Statistic | 1 % | 5 % | 10 % | Conclusion |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| No relation | 0.0518 | 106.2383 | 20.16 | 15.89 | 13.91 | rejected at 1 % |
| At most 1 | 0.0012 | 2.4524 | 12.76 | 9.16 | 7.56 | not rejected |

The trace test finds **1 relation(s)** at 5 %, the maximum eigenvalue test finds 1.

**Relation(s) normalised on y**, written as EViews does (y + b x + ... + C = 0):

|  | TWIN_A | TWIN_B | C |
| :--- | ---: | ---: | ---: |
| Relation 1 | 1.0000 | -1.1817 | -0.5666 |

That is: TWIN_A = 0.5666 + 1.1817 TWIN_B.

## Verdict

| Test | Cointegration at 5 %? |
| :--- | ---: |
| Engle-Granger | yes |
| Johansen (trace) | yes, 1 relation |

The two tests agree.

## One-equation error correction model (Engle-Granger, step 2)

    D(TWIN_A) = c + b0 D(TWIN_B) + gamma residual(-1) [+ lags]

Two versions are fitted, with p - 1 lags and with no lag; the one with the lower Akaike criterion is kept.

| Version | gamma | t | Prob. | AIC | Observations |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 0 lag(s) (kept) | -0.1031 | -10.4142 | 0.0000 | -6.3789 | 1999 |

| Variable | Coefficient | t | Prob. |
| :--- | ---: | ---: | ---: |
| C | -0.0000 | -0.0297 | 0.9763 |
| D(TWIN_B) | 1.1851 | 63.8826 | 0.0000 |
| gap(-1) | -0.1031 | -10.4142 | 0.0000 |

**Reading.** gamma = -0.1031: each period, TWIN_A closes 10.3 % of the gap that is left. Half of the gap is gone after 6.37 trading days (half-life = ln(0.5) / ln(1 + gamma)). The figure 1/|gamma| = 9.70 trading days is an average time: the gap never disappears completely, it shrinks by a share of what is left.

**Residual checks** (12 lags)

| Equation | Autocorrelation (Ljung-Box), Prob. | Normality (Jarque-Bera), Prob. | Heteroskedasticity (ARCH), Prob. |
| :--- | ---: | ---: | ---: |
| D(TWIN_A) | 0.9384 | 0.0283 | 0.3176 |

Prob. above 0.05: the test finds no problem. Financial returns often fail the normality test (large moves are more frequent than a normal distribution allows): worth noting, without invalidating the model.

## Vector error correction model (VECM)

Case 2: the constant is only inside the relation, as in the Johansen test. Rank 1, 0 lag(s) in changes. Sample: 2017-01-03 to 2024-08-30, 1999 observations.

**Relation 1**: the gap is 1.0000 TWIN_A - 1.1817 TWIN_B - 0.5666.

| Series | alpha | t | Prob. | beta | alpha x beta | Effect on the gap | 1/\|alpha\| (trading days) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TWIN_A | -0.0934 | -5.4071 | 0.0000 | 1.0000 | -0.0934 | closes it | 10.7 |
| TWIN_B | 0.0082 | 0.6890 | 0.4908 | -1.1817 | -0.0097 | closes it (not significant) | 121.5 |

**Reading.** A series closes the gap only if its alpha and its beta have opposite signs (alpha x beta < 0). A negative alpha is not enough: a series that enters the relation with a minus sign and has a negative alpha widens the gap.

The gap as a whole moves by -0.1031 per period (beta'alpha): half of the gap is gone after 6.4 trading days.

**Residual checks** (12 lags)

| Equation | Autocorrelation (Ljung-Box), Prob. | Normality (Jarque-Bera), Prob. | Heteroskedasticity (ARCH), Prob. |
| :--- | ---: | ---: | ---: |
| TWIN_A | 0.8542 | 0.1576 | 0.2986 |
| TWIN_B | 0.7719 | 0.4685 | 0.4016 |

Prob. above 0.05: the test finds no problem. Financial returns often fail the normality test (large moves are more frequent than a normal distribution allows): worth noting, without invalidating the model.

## Granger causality

The test is run on the fitted model. "Granger causality" only means that the past of one series helps predict the other: it is not economic causation.

In the VECM, the short run is tested on the lagged changes, once the gap is taken into account (the EViews block test). The long run goes through the gap: it is the alpha of each series, in the VECM table.

The model has no lagged change (p - 1 = 0): there is no short-run test. The only route for prediction is the gap, read in the alphas.

## Conclusion

- Stationarity: every series is I(1).
- Engle-Granger: cointegration. Johansen: 1 relation(s).
- One-equation error correction: gamma = -0.1031, half-life 6.4 trading days.
- VECM: TWIN_A close(s) the gap; half of the gap is gone after 6.4 trading days.
- Causality: no short-run test possible (p - 1 = 0), the only route for prediction is the gap.
