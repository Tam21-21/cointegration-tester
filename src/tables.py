"""Critical value tables, typed in from where they were printed.

Every table names its source, so any number can be checked by hand. Nothing
here computes a statistic.

    DF_TERMS      Dickey-Fuller values for the constant and the trend of the
                  ADF regression (Dickey and Fuller, 1981)
    ENGLE_YOO     Engle-Granger values for two series (Engle and Yoo, 1987)
    MHM_TRACE     Johansen trace test, case 2 (MacKinnon, Haug, Michelis)
    MHM_MAX_EIG   Johansen maximum eigenvalue test, case 2
"""

# The decision level of every test, fixed before anything runs.
SIGNIFICANCE = 0.05

# The three levels every table shows, in this order.
LEVELS = ["1%", "5%", "10%"]

# Dickey-Fuller critical values for the t-statistics of the constant and of
# the trend in the ADF regression, used while the unit root is not rejected.
# Source: Dickey and Fuller (1981), Econometrica 49(4), as reprinted in the
# econometrics course notes this project started from. Keys are sample sizes, "inf"
# for an endless sample. Each row gives the 1%, 5% and 10% values.
DF_TERMS = {
    "model 3 constant": {
        100: (3.78, 3.11, 2.73),
        250: (3.74, 3.09, 2.73),
        500: (3.72, 3.08, 2.72),
        "inf": (3.71, 3.08, 2.72),
    },
    "model 3 trend": {
        100: (3.53, 2.79, 2.38),
        250: (3.49, 2.79, 2.38),
        500: (3.48, 2.78, 2.38),
        "inf": (3.46, 2.78, 2.38),
    },
    "model 2 constant": {
        100: (3.22, 2.54, 2.17),
        250: (3.19, 2.53, 2.16),
        500: (3.18, 2.52, 2.16),
        "inf": (3.18, 2.52, 2.16),
    },
}

# Engle-Granger critical values for two series, Engle and Yoo (1987, p.157).
# Keys are sample sizes; each row gives the 1%, 5% and 10% values. Shown
# beside the MacKinnon values the code decides with, so the two tables can be
# compared.
ENGLE_YOO = {
    50: (-4.32, -3.67, -3.28),
    100: (-4.07, -3.37, -3.03),
    200: (-4.07, -3.37, -3.02),
}

# Johansen critical values for case 2, the constant only inside the long-run
# relation (EViews option 2). Source: MacKinnon, Haug and Michelis, Table 2
# "Case 1*", working paper of September 1996, published in the Journal of
# Applied Econometrics 14 (1999). Key: number of series minus the rank being
# tested. Each row gives the 1%, 5% and 10% values. Checked against the
# an EViews output: 9.164546, 20.26184 and 35.19275 (trace) and
# 15.89210 and 22.29962 (maximum eigenvalue) round to the 5% column.
MHM_TRACE = {
    1: (12.76, 9.16, 7.56),
    2: (25.08, 20.26, 17.98),
    3: (41.20, 35.19, 32.27),
    4: (61.27, 54.08, 50.53),
    5: (85.34, 76.97, 72.77),
    6: (113.42, 103.84, 99.02),
    7: (145.40, 134.68, 129.23),
    8: (181.51, 169.61, 163.50),
    9: (221.45, 208.45, 201.69),
    10: (265.53, 251.27, 243.96),
    11: (313.75, 298.17, 290.17),
    12: (365.64, 348.99, 340.38),
}

MHM_MAX_EIG = {
    1: (12.76, 9.16, 7.56),
    2: (20.16, 15.89, 13.91),
    3: (27.07, 22.30, 20.05),
    4: (33.73, 28.59, 26.12),
    5: (40.29, 34.81, 32.17),
    6: (46.75, 40.96, 38.16),
    7: (53.12, 47.07, 44.13),
    8: (59.51, 53.19, 50.11),
    9: (65.79, 59.24, 56.05),
    10: (72.10, 65.30, 61.99),
    11: (78.29, 71.33, 67.93),
    12: (84.51, 77.38, 73.85),
}


# Pick the Dickey-Fuller row for a sample size: the closest tabulated one.
def df_row(table, n_obs):
    # The closest tabulated size, and the endless-sample row above 500.
    if n_obs > 500:
        size = "inf"
    else:
        size = min([100, 250, 500], key=lambda one: abs(one - n_obs))
    return {"row": size, **dict(zip(LEVELS, table[size]))}


# Pick the Engle-Yoo row closest to the sample size (95 observations are read on the 100 row).
def engle_yoo_row(n_obs):
    size = min(ENGLE_YOO, key=lambda one: abs(one - n_obs))
    return {"row": size, **dict(zip(LEVELS, ENGLE_YOO[size]))}


# The Johansen critical values when `untied` series are left out of the relations tested.
def mhm_values(untied):
    return dict(zip(LEVELS, MHM_TRACE[untied])), dict(zip(LEVELS, MHM_MAX_EIG[untied]))
