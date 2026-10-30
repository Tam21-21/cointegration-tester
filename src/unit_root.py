"""Is each series stationary? The sequential ADF strategy.

Start with the most general ADF regression, then remove
the trend, then the constant, when it is not significant:

    model 3   dY = rho*Y(-1) + c + b*t + lagged dY    constant and trend
    model 2   dY = rho*Y(-1) + c + lagged dY          constant
    model 1   dY = rho*Y(-1) + lagged dY              neither

The null hypothesis is a unit root: the series wanders. A statistic below the
5% critical value rejects it, and the series is stationary.

While the unit root is not rejected, the t-statistics of the constant and of
the trend do not follow the usual Student t distribution, so they are compared
with the Dickey-Fuller table (tables.DF_TERMS). Once it is rejected, the usual
1.96 applies.

The number of lagged dY is chosen by AIC, up to Schwert's maximum, as EViews
does it.
"""

import numpy as np
from statsmodels.tsa.stattools import adfuller

import tables

# The usual two-sided 5% value, used once the unit root is rejected.
NORMAL_5 = 1.96

# The statsmodels name of each of the three models.
REGRESSION = {3: "ct", 2: "c", 1: "n"}

# What each model checks, in order: the first term decides.
TERMS = {
    3: [("trend", "model 3 trend"), ("constant", "model 3 constant")],
    2: [("constant", "model 2 constant")],
}


class UnitRootProblem(Exception):
    """Raised when a series cannot be tested."""


# The largest lag the AIC may pick: Schwert's rule, rounded down as EViews does.
def max_lag(n_obs):
    return int(12 * (n_obs / 100) ** 0.25)


# Run one ADF regression and keep what the strategy reads off it.
def adf_model(series, model):
    series = np.asarray(series, dtype=float)
    if np.isnan(series).any():
        raise UnitRootProblem(
            f"{int(np.isnan(series).sum())} missing value(s), so the ADF test cannot run."
        )
    statistic, p_value, critical, store = adfuller(
        series,
        maxlag=max_lag(len(series)),
        regression=REGRESSION[model],
        autolag="AIC",
        regresults=True,
    )
    fit = store.resols
    result = {
        "model": model,
        "statistic": float(statistic),
        "p_value": float(p_value),
        "critical_values": {level: float(critical[level]) for level in tables.LEVELS},
        "lags": int(store.usedlag),
        "n_obs": int(fit.nobs),
        "unit_root": bool(statistic > critical["5%"]),
    }
    # statsmodels names the constant "const" and puts the trend in the last column.
    if model in (2, 3):
        result["constant_t"] = float(fit.tvalues[fit.model.exog_names.index("const")])
    if model == 3:
        result["trend_t"] = float(fit.tvalues[-1])
    return result


# Compare the t of the trend or the constant with the right threshold.
def check_terms(one):
    checks = []
    for term, table in TERMS[one["model"]]:
        if one["unit_root"]:
            row = tables.df_row(tables.DF_TERMS[table], one["n_obs"])
            threshold, source = row["5%"], {"table": "dickey-fuller", "row": row["row"]}
        else:
            threshold, source = NORMAL_5, {"table": "normal", "row": None}
        t = one[f"{term}_t"]
        checks.append({
            "term": term,
            "t": t,
            "threshold": threshold,
            "source": source,
            "significant": bool(abs(t) > threshold),
        })
    return checks


# The strategy: model 3, then 2, then 1, stopping where the trend or constant matters.
def adf_sequential(series):
    tried = []
    for model in (3, 2):
        one = adf_model(series, model)
        one["checks"] = check_terms(one)
        tried.append(one)
        if one["checks"][0]["significant"]:
            return {"tried": tried, "retained": one}
    tried.append(adf_model(series, 1))
    return {"tried": tried, "retained": tried[-1]}


# Test the level, then the change: I(0), I(1) or unclear.
def integration_order(levels, name):
    levels = np.asarray(levels, dtype=float)
    level = adf_sequential(levels)
    change = adf_sequential(np.diff(levels))
    if not level["retained"]["unit_root"]:
        order = "I(0)"
    elif not change["retained"]["unit_root"]:
        order = "I(1)"
    else:
        order = "unclear"
    # A wandering series that kept its constant or its trend has a drift or a
    # trend in its level, which Johansen's case 2 does not allow for.
    drift = order != "I(0)" and level["retained"]["model"] in (2, 3)
    return {
        "name": name,
        "levels": level,
        "changes": change,
        "order": order,
        "drift_or_trend": bool(drift),
    }
