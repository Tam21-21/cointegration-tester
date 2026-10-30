"""The models estimated once the tests are done, and how to read them.

    ecm              one-equation error correction model (Engle-Granger, step 2)
    vecm             vector error correction model, case 2
    var_changes      VAR on the changes when nothing is cointegrated (a "DVAR")
    var_levels       VAR on the levels when every series is stationary
    residual_checks  what a model left behind in its errors
    half_life        periods for half of a gap to disappear

Each model carries its own Granger causality test, run on that model as the
usual flowchart shows: estimate the VAR, VECM or DVAR, then test causality.

"Granger causality" does not mean one series causes another. It only means
the past of one helps predict the other.
"""

import numpy as np
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.stats.stattools import jarque_bera
from statsmodels.tsa.vector_ar.vecm import VECM

from tables import SIGNIFICANCE

# Lags used by the residual checks: a year of months, about two weeks of trading days.
CHECK_LAGS = 12


# Periods for half of a gap to disappear when a share `factor` of it survives each period.
def half_life(factor):
    # A negative factor flips the gap's sign each period, so what shrinks is its size.
    size = abs(float(factor))
    if size >= 1:
        return None  # the gap never shrinks
    if size == 0:
        return 0.0  # the whole gap closes at once
    return float(np.log(0.5) / np.log(size))


# Three checks per equation: leftover autocorrelation, bell curve, changing variance.
def residual_checks(residuals, names):
    residuals = np.asarray(residuals, dtype=float)
    if residuals.ndim == 1:
        residuals = residuals[:, None]
    equations = []
    for i, name in enumerate(names):
        errors = residuals[:, i]
        ljung = acorr_ljungbox(errors, lags=[CHECK_LAGS], return_df=True)
        jb_stat, jb_p, _, _ = jarque_bera(errors)
        arch_stat, arch_p, _, _ = het_arch(errors, nlags=CHECK_LAGS)
        equations.append({
            "equation": name,
            "autocorrelation": {"statistic": float(ljung["lb_stat"].iloc[0]), "p_value": float(ljung["lb_pvalue"].iloc[0])},
            "normality": {"statistic": float(jb_stat), "p_value": float(jb_p)},
            "heteroskedasticity": {"statistic": float(arch_stat), "p_value": float(arch_p)},
        })
    return {"lags": CHECK_LAGS, "equations": equations}


# One Granger test result, in the shape the report reads.
def granger_row(causing, caused, f_value, p_value, df):
    return {
        "causing": causing,
        "caused": caused,
        "f": float(f_value),
        "p_value": float(p_value),
        "df": [int(value) for value in df],
        "significant": bool(p_value < SIGNIFICANCE),
        "borderline": bool(SIGNIFICANCE <= p_value < 0.10),
    }


# The lags 1 to k of each series, one block of columns per series, from row k on.
def lag_blocks(data, k):
    return [
        np.column_stack([data[k - i : len(data) - i, s] for i in range(1, k + 1)])
        for s in range(data.shape[1])
    ]


# Fit each equation by least squares and test whether the lags of one series, or of all the others, can be dropped.
def granger_tests(targets, first_columns, blocks, names):
    regressors = np.column_stack([first_columns] + blocks)
    start, k = first_columns.shape[1], blocks[0].shape[1]
    tests, residuals = [], []
    for i, caused in enumerate(names):
        fit = sm.OLS(targets[:, i], regressors).fit()
        residuals.append(fit.resid)
        others = [j for j in range(len(names)) if j != i]
        groups = [([j], names[j]) for j in others]
        if len(others) > 1:
            groups.append((others, "all the others"))
        for causing, label in groups:
            columns = [start + j * k + lag for j in causing for lag in range(k)]
            one = fit.f_test(np.eye(regressors.shape[1])[columns])
            tests.append(granger_row(label, caused, np.squeeze(one.fvalue), one.pvalue, (one.df_num, one.df_denom)))
    return tests, np.column_stack(residuals)


# The one-equation ECM: dy on dx and last period's gap, with and without k lags, kept by AIC.
def ecm(y, x, gap, k, names):
    dy, dx, gap_before = np.diff(y), np.diff(x), np.asarray(gap, dtype=float)[:-1]
    candidates = [fit_ecm(dy, dx, gap_before, 0, names)]
    if k > 0:
        candidates.append(fit_ecm(dy, dx, gap_before, k, names))
    kept = min(candidates, key=lambda one: one["aic"])
    return {"kind": "ecm", "candidates": candidates, "kept": kept}


# One ECM regression with a given number of lags of dy and dx.
def fit_ecm(dy, dx, gap_before, lags, names):
    y_name, x_name = names
    rows = slice(lags, None)
    columns = [dx[rows], gap_before[rows]]
    labels = [f"D({x_name})", "gap(-1)"]
    for i in range(1, lags + 1):
        columns += [dy[lags - i : len(dy) - i], dx[lags - i : len(dx) - i]]
        labels += [f"D({y_name})(-{i})", f"D({x_name})(-{i})"]
    fit = sm.OLS(dy[rows], sm.add_constant(np.column_stack(columns))).fit()
    gamma = float(fit.params[2])
    return {
        "lags": lags,
        "n_obs": int(fit.nobs),
        "terms": [
            {"name": name, "coefficient": float(c), "t": float(t), "p_value": float(p)}
            for name, c, t, p in zip(["C"] + labels, fit.params, fit.tvalues, fit.pvalues)
        ],
        "gamma": gamma,
        "gamma_t": float(fit.tvalues[2]),
        "gamma_p": float(fit.pvalues[2]),
        "r_squared": float(fit.rsquared),
        # AIC per observation, the way EViews prints it, so the two fits compare as on the slide.
        "aic": float(fit.aic / fit.nobs),
        "half_life": half_life(1 + gamma),
        "average_time": float(1 / abs(gamma)) if gamma else None,
        "checks": residual_checks(fit.resid, [f"D({y_name})"]),
    }


# Fit the VECM with the constant only inside the relation (case 2), as the Johansen test assumed.
def vecm(levels, k, rank, names):
    levels = np.asarray(levels, dtype=float)
    fit = VECM(levels, k_ar_diff=k, coint_rank=rank, deterministic="ci").fit()
    beta, alpha, constant = fit.beta, fit.alpha, fit.det_coef_coint[0]
    relations = []
    for j in range(rank):
        series = []
        for i, name in enumerate(names):
            # The gap is beta'y + constant. A series closes the gap only when its
            # reaction alpha and its place in the relation beta have opposite signs.
            pull = float(alpha[i, j] * beta[i, j])
            series.append({
                "name": name,
                "beta": float(beta[i, j]),
                "alpha": float(alpha[i, j]),
                "alpha_t": float(fit.tvalues_alpha[i, j]),
                "alpha_p": float(fit.pvalues_alpha[i, j]),
                "significant": bool(fit.pvalues_alpha[i, j] < SIGNIFICANCE),
                "pull": pull,
                "closes_gap": bool(pull < 0),
                # The "speed of adjustment" 1/|alpha|: an average time, not a time to full correction.
                "average_time": float(1 / abs(alpha[i, j])) if alpha[i, j] else None,
            })
        relations.append({"constant": float(constant[j]), "series": series})
    # How each gap moves per period, all series together; the share left after one period.
    speed = beta.T @ alpha
    survives = np.sort(np.abs(np.linalg.eigvals(np.eye(rank) + speed)))[::-1]
    return {
        "kind": "vecm",
        "k": k,
        "rank": rank,
        "n_obs": int(fit.nobs),
        "relations": relations,
        "gap_speed": [[float(v) for v in row] for row in speed],
        "gap_half_lives": [half_life(value) for value in survives],
        "checks": residual_checks(fit.resid, names),
        "granger": vecm_granger(levels, k, beta, constant, names),
    }


# Short-run Granger tests inside the VECM: the lagged changes, once the gaps are in the equation.
def vecm_granger(levels, k, beta, constant, names):
    if k == 0:
        return []
    changes = np.diff(levels, axis=0)
    # Each gap one period before the change it explains; no constant outside the relation (case 2).
    gaps = levels[:-1] @ beta + constant
    tests, _ = granger_tests(changes[k:], gaps[k:], lag_blocks(changes, k), names)
    return tests


# The model when nothing is cointegrated: a VAR on the changes with k lags.
def var_changes(levels, k, names):
    if k == 0:
        return {
            "kind": "var_changes",
            "fitted": False,
            "k": 0,
            "why": "p-1 = 0: the information criterion keeps no lag, so no past change is used to predict another.",
        }
    changes = np.diff(np.asarray(levels, dtype=float), axis=0)
    constant = np.ones((len(changes) - k, 1))
    tests, residuals = granger_tests(changes[k:], constant, lag_blocks(changes, k), names)
    return {
        "kind": "var_changes",
        "fitted": True,
        "k": k,
        "n_obs": len(changes) - k,
        "checks": residual_checks(residuals, names),
        "granger": tests,
    }


# The model when every series is stationary: a VAR on the levels with p lags.
def var_levels(levels, p, names):
    levels = np.asarray(levels, dtype=float)
    constant = np.ones((len(levels) - p, 1))
    tests, residuals = granger_tests(levels[p:], constant, lag_blocks(levels, p), names)
    return {
        "kind": "var_levels",
        "fitted": True,
        "p": p,
        "n_obs": len(levels) - p,
        "checks": residual_checks(residuals, names),
        "granger": tests,
    }
