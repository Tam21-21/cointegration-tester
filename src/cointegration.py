"""The cointegration tests.

    choose_lags     how many lags the VAR needs
    long_run        ln y = a + b ln x by least squares
    engle_granger   is the residual of that relation stationary? (Engle and Granger, 1987)
    johansen        how many long-run relations tie the series (Johansen, 1988, 1991)
    verdict         at which of the 1, 5 and 10% levels a test rejects

Engle-Granger works on two series. Johansen works on 2 to 12 series, the
size of its critical value table.
"""

import numpy as np
import statsmodels.api as sm
from scipy.linalg import eigh
from statsmodels.stats.stattools import durbin_watson
from statsmodels.tsa.adfvalues import mackinnoncrit, mackinnonp
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller

import tables
from unit_root import max_lag

# The lag search goes up to 12 lags.
MAX_LAGS = 12

# Johansen's critical value table covers up to 12 series.
MAX_SERIES = 12


class CointegrationProblem(Exception):
    """Raised when a test cannot be run on the data it was given."""


# Say at which of the 1, 5 and 10% levels a test rejects its null hypothesis.
def verdict(statistic, critical_values, rejects_below):
    levels = []
    for level in tables.LEVELS:
        if rejects_below:
            hit = statistic < critical_values[level]
        else:
            hit = statistic > critical_values[level]
        if hit:
            levels.append(level)
    return {
        "rejected_at": levels,
        "rejected": "5%" in levels,
        "borderline": levels == ["10%"],
    }


# Refuse series that are exact copies of each other up to a constant factor: in logs they add nothing new.
def check_not_copies(levels, names):
    levels = np.asarray(levels, dtype=float)
    with_constant = np.column_stack([levels, np.ones(len(levels))])
    if np.linalg.matrix_rank(with_constant) < with_constant.shape[1]:
        raise CointegrationProblem(
            f"{', '.join(names)}: a series is an exact copy of another (the same prices up to a constant "
            "factor), or an exact mix of the others, so the tests cannot run."
        )


# Fit VARs of 1 to 12 lags on the log levels and let AIC, SC and HQ choose p.
def choose_lags(levels, criterion="aic", max_lags=MAX_LAGS):
    levels = np.asarray(levels, dtype=float)
    scores = VAR(levels).select_order(max_lags, trend="c").ics
    # p = 0 is left out: a VAR on wandering levels needs at least one lag.
    chosen = {name: int(np.argmin(scores[name][1:])) + 1 for name in ("aic", "bic", "hqic")}
    p = chosen[criterion]
    return {
        "aic": chosen["aic"],
        "bic": chosen["bic"],
        "hqic": chosen["hqic"],
        "criterion": criterion,
        "p": p,
        "k": p - 1,
        "max_lags": max_lags,
        "n_obs": len(levels) - max_lags,
    }


# Fit ln y = a + b ln x by least squares; b is the hedge ratio.
def long_run(y, x):
    fit = sm.OLS(np.asarray(y, dtype=float), sm.add_constant(np.asarray(x, dtype=float))).fit()
    return {
        "a": float(fit.params[0]),
        "b": float(fit.params[1]),
        "a_se": float(fit.bse[0]),
        "b_se": float(fit.bse[1]),
        "a_t": float(fit.tvalues[0]),
        "b_t": float(fit.tvalues[1]),
        "a_p": float(fit.pvalues[0]),
        "b_p": float(fit.pvalues[1]),
        "r_squared": float(fit.rsquared),
        "durbin_watson": float(durbin_watson(fit.resid)),
        "n_obs": int(fit.nobs),
        "residuals": np.asarray(fit.resid),
    }


# Test the residual of the long-run relation with the Engle-Granger critical values.
def engle_granger(y, x):
    relation = long_run(y, x)
    residual = relation["residuals"]
    n_obs = len(residual)
    # ADF with no constant and no trend on the residual, lags by AIC.
    statistic, plain_p, lags, _, plain_critical, _ = adfuller(
        residual, maxlag=max_lag(n_obs), regression="n", autolag="AIC"
    )
    # The residual was fitted to be small, so it needs its own critical values:
    # MacKinnon's for two series and this sample size, the same as statsmodels' coint().
    critical = dict(zip(tables.LEVELS, (float(v) for v in mackinnoncrit(N=2, regression="c", nobs=n_obs - 1))))
    plain = {level: float(plain_critical[level]) for level in tables.LEVELS}
    engle_yoo = tables.engle_yoo_row(n_obs)
    return {
        "long_run": relation,
        "statistic": float(statistic),
        "lags": int(lags),
        "n_obs": n_obs,
        "critical_values": critical,
        "p_value": float(mackinnonp(statistic, regression="c", N=2)),
        "verdict": verdict(statistic, critical, rejects_below=True),
        # The Engle and Yoo table, shown beside the MacKinnon values the decision uses.
        "engle_yoo": engle_yoo,
        "engle_yoo_verdict": verdict(statistic, engle_yoo, rejects_below=True),
        # The classic trap: the same statistic judged with ordinary ADF values.
        "trap": {
            "critical_values": plain,
            "p_value": float(plain_p),
            "verdict": verdict(statistic, plain, rejects_below=True),
        },
    }


# Johansen's trace and maximum eigenvalue tests, case 2: the constant sits only inside the relation.
def johansen(levels, k):
    y = np.asarray(levels, dtype=float)
    n_series = y.shape[1]
    if not 2 <= n_series <= MAX_SERIES:
        raise CointegrationProblem(
            f"Johansen needs 2 to {MAX_SERIES} series, the size of its table; got {n_series}."
        )
    if k < 0:
        raise CointegrationProblem(f"the number of lagged changes cannot be negative, got {k}.")
    changes = np.diff(y, axis=0)
    n_obs = len(changes) - k
    z0 = changes[k:]  # the changes to explain
    z1 = np.column_stack([y[k:-1], np.ones(n_obs)])  # last period's levels, and the relation's constant
    if k > 0:
        # Remove from both what the lagged changes already explain.
        z2 = np.column_stack([changes[k - i - 1 : len(changes) - i - 1] for i in range(k)])
        z0 = z0 - z2 @ np.linalg.lstsq(z2, z0, rcond=None)[0]
        z1 = z1 - z2 @ np.linalg.lstsq(z2, z1, rcond=None)[0]
    s00 = z0.T @ z0 / n_obs
    s01 = z0.T @ z1 / n_obs
    s11 = z1.T @ z1 / n_obs
    # Each eigenvalue measures how strongly one combination of the levels pulls the changes.
    try:
        eigenvalues, vectors = eigh(s01.T @ np.linalg.solve(s00, s01), s11)
    except np.linalg.LinAlgError as problem:
        raise CointegrationProblem(
            "a series is an exact copy of another, or an exact mix of the others "
            f"(the same prices up to a constant factor), so the test cannot run ({problem})."
        ) from None
    order = np.argsort(eigenvalues)[::-1][:n_series]
    eigenvalues, vectors = eigenvalues[order], vectors[:, order]
    if eigenvalues[0] >= 1 - 1e-12:
        raise CointegrationProblem("the series are (almost) identical, so the test cannot run.")
    tests = []
    for r in range(n_series):
        trace = float(-n_obs * np.log(1 - eigenvalues[r:]).sum())
        max_eig = float(-n_obs * np.log(1 - eigenvalues[r]))
        trace_values, max_values = tables.mhm_values(n_series - r)
        tests.append({
            "rank_at_most": r,
            "eigenvalue": float(eigenvalues[r]),
            "trace": trace,
            "trace_critical_values": trace_values,
            "trace_verdict": verdict(trace, trace_values, rejects_below=False),
            "max_eig": max_eig,
            "max_eig_critical_values": max_values,
            "max_eig_verdict": verdict(max_eig, max_values, rejects_below=False),
        })
    return {
        "n_series": n_series,
        "k": k,
        "n_obs": n_obs,
        "tests": tests,
        # The trace test decides the rank; the maximum eigenvalue test is shown beside it.
        "rank": sequential_rank(tests, "trace_verdict"),
        "rank_max_eig": sequential_rank(tests, "max_eig_verdict"),
        "relations": [normalise(vectors[:, j]) for j in range(n_series)],
    }


# Count the hypotheses rejected in a row from rank 0: the first one kept is the rank.
# The level is the decision level, 5% unless another one of the table's three is asked for.
def sequential_rank(tests, key, level="5%"):
    rank = 0
    for test in tests:
        if level not in test[key]["rejected_at"]:
            break
        rank += 1
    return rank


# Divide a relation by its y coefficient, as EViews prints it: y + b*x + ... + c = 0.
def normalise(vector):
    if abs(vector[0]) < 1e-12:
        return None
    scaled = vector / vector[0]
    return {"coefficients": [float(v) for v in scaled[:-1]], "constant": float(scaled[-1])}
