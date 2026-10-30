"""Turn a finished study into a Markdown report, and draw its chart.

The report follows the order of the study: chart, stationarity, lags, the
cointegration tests, the verdict, the model, the residual checks, causality.
It computes no statistic: every number comes from the result dictionary that
run.py built, so each one can be traced back to the function that made it.
"""

import matplotlib

matplotlib.use("Agg")  # draw to a file, no screen needed

import matplotlib.pyplot as plt  # noqa: E402  (the backend has to be set first)
import pandas as pd  # noqa: E402

from tables import LEVELS  # noqa: E402

# Plain names of the period units.
UNITS = {
    "minute": "trading minutes",
    "five_minutes": "5-minute periods",
    "hour": "trading hours",
    "day": "trading days",
    "week": "weeks",
    "month": "months",
    "period": "periods",
}

# Names of the three ADF models.
MODELS = {3: "3 (constant and trend)", 2: "2 (constant)", 1: "1 (no constant, no trend)"}

# Names of the terms the ADF strategy checks.
TERMS = {"trend": "the trend", "constant": "the constant"}


# Write a number with a fixed number of decimals, or "NA" when there is none.
def number(value, places=4):
    if value is None:
        return "NA"
    return f"{value:.{places}f}"


# Build a Markdown table: first column on the left, numbers on the right.
def table(headers, rows):
    lines = ["| " + " | ".join(cell_text(cell) for cell in headers) + " |",
             "| " + " | ".join([":---"] + ["---:"] * (len(headers) - 1)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(cell_text(cell) for cell in row) + " |")
    return "\n".join(lines)


# One table cell as text, with any | escaped so it does not split the cell in two.
def cell_text(cell):
    return str(cell).replace("|", "\\|")


# Say in words at which level a null hypothesis is rejected.
def verdict_words(verdict):
    if not verdict["rejected_at"]:
        return "not rejected"
    if verdict["borderline"]:
        return "rejected only at 10 %: weak"
    return f"rejected at {verdict['rejected_at'][0].replace('%', ' %')}"


# The dates and size of the last n_obs rows, which is the sample a test used.
def span(result, n_obs):
    dates = result["chart"]["dates"]
    first = pd.Timestamp(dates[-n_obs]).strftime(result["time_format"])
    last = pd.Timestamp(dates[-1]).strftime(result["time_format"])
    return f"{first} to {last}, {n_obs} observations"


# Write a normalised relation y + b*x + ... + c = 0 as y = ... .
def equation(names, relation):
    text = f"{names[0]} = {number(-relation['constant'])}"
    for name, coefficient in zip(names[1:], relation["coefficients"][1:]):
        sign = "-" if coefficient > 0 else "+"
        text += f" {sign} {number(abs(coefficient))} {name}"
    return text


# ---------------------------------------------------------------------------
# The sections, in the order of the study
# ---------------------------------------------------------------------------


# Title, what was studied, and the chart.
def header(result, chart_name):
    names = result["series"]
    unit = UNITS[result["unit"]]
    case = (
        "A: two series, Engle-Granger first, Johansen to check"
        if result["case"] == "A"
        else "B: three series or more, Johansen first, Engle-Granger on the pairs to check"
    )
    out = [f"# Cointegration study: {', '.join(names)}", ""]
    out.append(table(["", ""], [
        ["Explained series (y)", names[0]],
        ["Explanatory series", ", ".join(names[1:])],
        ["Period", f"{result['start']} to {result['end']}"],
        ["Observations", f"{result['n_obs']} ({unit})"],
        ["Approach", f"case {case}"],
        ["Prices", "in logs"],
    ]))
    out.append("")
    run = result.get("run")
    if run:
        out.append(f"Made on {run['run_utc']} by `src/run.py` "
                   f"(statsmodels {run['statsmodels']}). No number is typed by hand.")
        out.append("")
    settings = result.get("settings", {})
    if settings.get("dropped_rows"):
        out.append(f"**Note:** {settings['dropped_rows']} date(s) of the file were left out because at least "
                   "one series had no price on them. Missing prices are never filled in.")
        out.append("")
    if settings and settings["min_rows"] < settings["min_rows_default"]:
        out.append(f"**Warning:** the minimum of {settings['min_rows_default']} observations was "
                   f"lowered on purpose to {settings['min_rows']} for this study.")
        out.append("")
    if chart_name:
        out.append(f"![Chart]({chart_name})")
        out.append("")
    return "\n".join(out)


# The ADF tests, level and change, with the sequential strategy.
def unit_roots(result):
    out = ["## Are the series stationary?", ""]
    out.append("Augmented Dickey-Fuller (ADF) test, with the sequential strategy: start from model 3 "
               "(constant and trend), drop the trend when it is not significant (model 2), then the "
               "constant (model 1). The null hypothesis is a unit root: the series wanders and does not "
               "come back to a level. While it is not rejected, the t-statistics of the constant and of the "
               "trend are read in the Dickey-Fuller table, not in the Student t table. Lags chosen by AIC.")
    out.append("")
    rows = []
    for one in result["unit_roots"]:
        level, change = one["levels"]["retained"], one["changes"]["retained"]
        rows.append([
            one["name"],
            MODELS[level["model"]], number(level["statistic"]), number(level["critical_values"]["5%"]),
            number(level["p_value"]),
            MODELS[change["model"]], number(change["statistic"]), number(change["critical_values"]["5%"]),
            number(change["p_value"]),
            one["order"],
        ])
    out.append(table(
        ["Series", "Level: model kept", "ADF t", "5 %", "Prob.",
         "Change: model kept", "ADF t", "5 %", "Prob.", "Order"],
        rows,
    ))
    out.append("")
    for one in result["unit_roots"]:
        out.append(f"**{one['name']}, level.** " + strategy_words(one["levels"]))
        out.append("")
        out.append(f"**{one['name']}, change.** " + strategy_words(one["changes"]))
        out.append("")
    if result["all_i1"]:
        out.append("**Conclusion.** Every series is I(1): it wanders in level and becomes stationary in "
                   "change. This is what the cointegration tests assume.")
    else:
        out.append("**Warning.** Not every series is I(1): "
                   + ", ".join(f"{one['name']} is {one['order']}" for one in result["unit_roots"])
                   + ". The cointegration tests assume I(1) series, so read their result with care.")
    out.append("")
    if result["drift_series"]:
        out.append(f"**Johansen case.** {', '.join(result['drift_series'])} keeps a constant or a trend in "
                   "level (a drift). The usual rule for the deterministic terms would point to case 3 or 4; "
                   "this study always uses case 2, so keep this point in mind.")
    else:
        out.append("**Johansen case.** No series keeps a constant or a trend in level: no drift, which fits "
                   "case 2 (a constant only inside the relation).")
    out.append("")
    return "\n".join(out)


# The models tried by the sequential strategy, and how each was read.
def strategy_words(sequence):
    sentences = []
    for one in sequence["tried"]:
        cv = one["critical_values"]["5%"]
        if one["unit_root"]:
            text = f"Model {one['model']}: ADF t = {number(one['statistic'], 2)} > {number(cv, 2)}, unit root not rejected"
        else:
            text = f"Model {one['model']}: ADF t = {number(one['statistic'], 2)} < {number(cv, 2)}, unit root rejected"
        for check in one.get("checks", []):
            side = ">" if check["significant"] else "<"
            meaning = "significant" if check["significant"] else "not significant"
            source = check["source"]
            where = f"Dickey-Fuller, T={source['row']}" if source["table"] == "dickey-fuller" else "normal distribution"
            text += (f"; t of {TERMS[check['term']]} = {number(abs(check['t']), 2)} {side} "
                     f"{number(check['threshold'], 2)} ({where}), {meaning}")
        sentences.append(text + ".")
    retained = sequence["retained"]
    sentences.append(f"Model kept: {MODELS[retained['model']]}, {retained['lags']} lag(s).")
    return " ".join(sentences)


# How many lags the VAR needs, by each information criterion.
def lags(result):
    lag = result["lags"]
    out = ["## How many lags?", ""]
    out.append(f"A VAR is fitted on the series in level, with a constant, with 1 to {lag['max_lags']} "
               f"lags, on the same sample ({lag['n_obs']} observations). Each criterion picks the "
               "number of lags p that makes it smallest.")
    out.append("")
    names = {"aic": "Akaike (AIC)", "bic": "Schwarz (SC)", "hqic": "Hannan-Quinn (HQ)"}
    out.append(table(["Criterion", "Lags p"], [
        [names[key], f"{lag[key]}{' *' if key == lag['criterion'] else ''}"] for key in ["aic", "bic", "hqic"]
    ]))
    out.append("")
    out.append("\\* criterion used.")
    out.append("")
    if lag["p"] == lag["max_lags"]:
        out.append(f"The criterion used picks the largest number of lags tried ({lag['max_lags']}): "
                   "a longer search might pick more.")
        out.append("")
    out.append(f"The error correction model is written in changes, which uses up one lag: "
               f"Johansen and the model use p - 1 = {lag['k']} lag(s).")
    if lag["k"] == 0:
        out.append("With p - 1 = 0, the model has no short-run terms, only the error correction.")
    out.append("")
    return "\n".join(out)


# The long-run regression of case A, laid out like EViews.
def long_run(result):
    relation = result["engle_granger"]["long_run"]
    y, x = result["series"]
    out = ["## Long-run relation (least squares)", ""]
    out.append(f"    ln({y}) = a + b ln({x}) + residual")
    out.append("")
    out.append(f"Sample: {span(result, relation['n_obs'])}.")
    out.append("")
    out.append(table(["Variable", "Coefficient", "Std. error", "t", "Prob."], [
        ["C", number(relation["a"]), number(relation["a_se"]), number(relation["a_t"]), number(relation["a_p"])],
        [f"ln({x})", number(relation["b"]), number(relation["b_se"]), number(relation["b_t"]), number(relation["b_p"])],
    ]))
    out.append("")
    out.append(f"R² = {number(relation['r_squared'])}, Durbin-Watson = {number(relation['durbin_watson'])}.")
    out.append("")
    out.append(f"**Reading.** When {x} rises by 1 %, {y} rises by {number(relation['b'], 2)} % on average. "
               "High t-statistics prove nothing on their own: two wandering series often give a spurious "
               "regression. A very low Durbin-Watson points to a persistent residual, and that is exactly "
               "what the next test looks at.")
    out.append("")
    return "\n".join(out)


# The Engle-Granger test, with the Engle-Yoo table and the wrong way beside it.
def engle_granger(result):
    test = result["engle_granger"]
    out = ["## Engle-Granger cointegration test", ""]
    out.append("Is the residual of the long-run relation stationary? ADF test with no constant and no "
               "trend, lags chosen by AIC. The residual was fitted to be as small as possible, so it needs "
               "the Engle-Granger critical values, not those of the ordinary ADF test.")
    out.append("")
    out.append(engle_granger_table(test))
    out.append("")
    out.append(f"Lags kept: {test['lags']}. Sample: {span(result, test['n_obs'])}.")
    out.append("")
    out.append("**Reading.** " + engle_granger_words(test))
    out.append("")
    return "\n".join(out)


# The three ways of judging the same Engle-Granger statistic, side by side.
def engle_granger_table(test):
    t = number(test["statistic"])
    ey = test["engle_yoo"]
    rows = [
        ["Engle-Granger, MacKinnon (values for this sample size)", t]
        + [number(test["critical_values"][level]) for level in LEVELS]
        + [number(test["p_value"]), verdict_words(test["verdict"])],
        [f"Engle and Yoo (1987), row T={ey['row']}", t]
        + [number(ey[level], 2) for level in LEVELS]
        + ["", verdict_words(test["engle_yoo_verdict"])],
        ["Ordinary ADF, not to be used here", t]
        + [number(test["trap"]["critical_values"][level]) for level in LEVELS]
        + [number(test["trap"]["p_value"]), verdict_words(test["trap"]["verdict"])],
    ]
    return table(["Critical values", "ADF t", "1 %", "5 %", "10 %", "Prob.", "No cointegration"], rows)


# What the Engle-Granger result means, in one or two sentences.
def engle_granger_words(test):
    if test["verdict"]["rejected"]:
        text = "The residual is stationary at 5 %: the two series are cointegrated."
    elif test["verdict"]["borderline"]:
        text = ("The residual is stationary only at 10 %: the cointegration is weak and is not kept at "
                "the 5 % level fixed in advance.")
    else:
        text = "The residual is not stationary: no cointegration according to Engle-Granger."
    if test["trap"]["verdict"]["rejected"] != test["verdict"]["rejected"]:
        text += (" With the ordinary ADF values, the conclusion would be the opposite: this is exactly "
                 "the trap these critical values avoid.")
    return text


# The Johansen tables, trace and maximum eigenvalue, laid out like EViews.
def johansen(result):
    test = result["johansen"]
    names = result["series"]
    out = ["## Johansen cointegration test", ""]
    out.append(f"Case 2: a constant only inside the long-run relation, no trend (EViews option 2). "
               f"Lags in changes: {test['k']}. Critical values of MacKinnon, Haug and Michelis (1999), "
               "the ones EViews shows. The test is read from the top and stops at the first hypothesis "
               "that is not rejected.")
    out.append("")
    out.append(f"Sample: {span(result, test['n_obs'])}.")
    out.append("")
    labels = ["No relation"] + [f"At most {r}" for r in range(1, test["n_series"])]
    for key, title in [("trace", "Trace test"), ("max_eig", "Maximum eigenvalue test")]:
        out.append(f"**{title}**")
        out.append("")
        out.append(table(
            ["Hypothesis", "Eigenvalue", "Statistic", "1 %", "5 %", "10 %", "Conclusion"],
            [
                [labels[row["rank_at_most"]], number(row["eigenvalue"]), number(row[key])]
                + [number(row[f"{key}_critical_values"][level], 2) for level in LEVELS]
                + [verdict_words(row[f"{key}_verdict"])]
                for row in test["tests"]
            ],
        ))
        out.append("")
    out.append(f"The trace test finds **{test['rank']} relation(s)** at 5 %, the maximum eigenvalue "
               f"test finds {test['rank_max_eig']}.")
    if test["rank"] != test["rank_max_eig"]:
        out.append("The two tests disagree; the rank kept is the trace test's.")
    out.append("")
    if 0 < test["rank"] < test["n_series"]:
        out.append("**Relation(s) normalised on y**, written as EViews does (y + b x + ... + C = 0):")
        out.append("")
        rows = []
        for j in range(test["rank"]):
            relation = test["relations"][j]
            if relation is None:
                rows.append([f"Relation {j + 1}"] + ["NA"] * (len(names) + 1))
                continue
            rows.append([f"Relation {j + 1}"] + [number(v) for v in relation["coefficients"]] + [number(relation["constant"])])
        out.append(table([""] + names + ["C"], rows))
        out.append("")
        first = test["relations"][0]
        if first is not None:
            out.append(f"That is: {equation(names, first)}.")
            out.append("")
    if test["rank"] >= 2:
        out.append("With several relations there is no single gap to follow: several combinations of the "
                   "series are stationary at the same time.")
        out.append("")
    if test["rank"] == test["n_series"]:
        out.append("**Full rank**: the test says every series behaves as stationary, which contradicts the "
                   "unit root tests. The model kept is a VAR in level.")
        out.append("")
    return "\n".join(out)


# Case B: Engle-Granger on y and each x.
def pairs(result):
    y = result["y"]
    out = ["## Engle-Granger on each pair", ""]
    out.append(f"{y} is regressed on each other series, then the residual is tested as above.")
    out.append("")
    rows = []
    for test in result["pairs"]:
        rows.append([
            f"{y} and {test['x']}", number(test["long_run"]["b"]), number(test["statistic"]),
            number(test["critical_values"]["5%"]), number(test["p_value"]), verdict_words(test["verdict"]),
        ])
    out.append(table(["Pair", "b", "ADF t", "5 %", "Prob.", "No cointegration"], rows))
    out.append("")
    return "\n".join(out)


# Both verdicts side by side, with no winner picked.
def verdict(result):
    verdicts = result["verdicts"]
    out = ["## Verdict", ""]
    if result["case"] == "A":
        test = result["engle_granger"]
        words = "yes" if test["verdict"]["rejected"] else ("weak (10 % only)" if test["verdict"]["borderline"] else "no")
        rank = result["johansen"]["rank"]
        out.append(table(["Test", "Cointegration at 5 %?"], [
            ["Engle-Granger", words],
            ["Johansen (trace)", f"yes, {rank} relation" if rank else "no"],
        ]))
        out.append("")
        if verdicts["agree"]:
            out.append("The two tests agree.")
        else:
            out.append("The two tests disagree. Neither is named the winner: Engle-Granger first fixes the "
                       "relation and then tests the residual, Johansen estimates and tests the relation at "
                       "the same time. The disagreement is worth discussing.")
    else:
        rows = [["Johansen, whole system", f"{verdicts['johansen_rank']} relation(s)"]]
        for test in result["pairs"]:
            words = "yes" if test["verdict"]["rejected"] else ("weak (10 % only)" if test["verdict"]["borderline"] else "no")
            rows.append([f"Engle-Granger, {result['y']} and {test['x']}", words])
        out.append(table(["Test", "Cointegration at 5 %?"], rows))
        out.append("")
        out.append("A relation of the system can tie all the series at once, which no pair sees on its "
                   "own: the two readings can therefore differ without either one being wrong.")
        if verdicts["clash"]:
            out.append("")
            out.append("Here, Johansen finds no relation for the system while a pair is cointegrated: no "
                       "model is fitted for the system, and each cointegrated pair is studied on its own "
                       "below (case A, same dates).")
    out.append("")
    return "\n".join(out)


# The one-equation ECM (case A), both versions and the one kept.
def ecm(result):
    model = result["ecm"]
    kept = model["kept"]
    y, x = result["series"]
    unit = UNITS[result["unit"]]
    out = ["## One-equation error correction model (Engle-Granger, step 2)", ""]
    out.append(f"    D({y}) = c + b0 D({x}) + gamma residual(-1) [+ lags]")
    out.append("")
    out.append("Two versions are fitted, with p - 1 lags and with no lag; the one with the lower Akaike "
               "criterion is kept.")
    out.append("")
    out.append(table(["Version", "gamma", "t", "Prob.", "AIC", "Observations"], [
        [f"{one['lags']} lag(s){' (kept)' if one is kept else ''}", number(one["gamma"]),
         number(one["gamma_t"]), number(one["gamma_p"]), number(one["aic"]), one["n_obs"]]
        for one in model["candidates"]
    ]))
    out.append("")
    out.append(table(["Variable", "Coefficient", "t", "Prob."], [
        [term["name"], number(term["coefficient"]), number(term["t"]), number(term["p_value"])] for term in kept["terms"]
    ]))
    out.append("")
    gamma = kept["gamma"]
    if gamma < 0 and kept["gamma_p"] < 0.05:
        out.append(f"**Reading.** gamma = {number(gamma)}: each period, {y} closes "
                   f"{number(-gamma * 100, 1)} % of the gap that is left. Half of the gap is gone after "
                   f"{number(kept['half_life'], 2)} {unit} (half-life = ln(0.5) / ln(1 + gamma)). The "
                   f"figure 1/|gamma| = {number(kept['average_time'], 2)} {unit} is an average time: "
                   "the gap never disappears completely, it shrinks by a share of what is left.")
    else:
        out.append(f"**Reading.** gamma = {number(gamma)} is not negative and significant at 5 %: "
                   "the equation shows no return towards the long-run relation.")
    out.append("")
    out.append(checks(kept["checks"]))
    return "\n".join(out)


# The model the flowchart asked for: VECM, VAR on the changes, VAR on the levels, or none.
def model(result):
    fitted = result["model"]
    if fitted["kind"] == "vecm":
        return vecm(result)
    if fitted["kind"] == "none":
        return "## Model for the system\n\nNone: see the verdict above and the pair studies below.\n"
    out = []
    if fitted["kind"] == "var_changes":
        out += ["## VAR in changes (no cointegration)", ""]
        if not fitted["fitted"]:
            out.append("No VAR is fitted: with p - 1 = 0, the criterion keeps no lag, so no past change "
                       "is used to predict another.")
            out.append("")
            return "\n".join(out)
        out.append(f"{fitted['k']} lag(s), with a constant. Sample: {span(result, fitted['n_obs'])}.")
    else:
        why = "full rank in the Johansen test" if fitted.get("why") == "full rank" else "every series is stationary"
        out += [f"## VAR in level ({why})", ""]
        out.append(f"{fitted['p']} lag(s), with a constant. Sample: {span(result, fitted['n_obs'])}.")
    out.append("")
    out.append(checks(fitted["checks"]))
    return "\n".join(out)


# The VECM: the relation, who closes the gap, and how fast.
def vecm(result):
    fitted = result["model"]
    names = result["series"]
    unit = UNITS[result["unit"]]
    out = ["## Vector error correction model (VECM)", ""]
    out.append(f"Case 2: the constant is only inside the relation, as in the Johansen test. "
               f"Rank {fitted['rank']}, {fitted['k']} lag(s) in changes. "
               f"Sample: {span(result, fitted['n_obs'])}.")
    out.append("")
    for j, relation in enumerate(fitted["relations"]):
        coefficients = [one["beta"] for one in relation["series"]]
        terms = " ".join(f"{'+' if c >= 0 else '-'} {number(abs(c))} {name}" for c, name in zip(coefficients, names))
        out.append(f"**Relation {j + 1}**: the gap is "
                   + terms.removeprefix("+ ")
                   + f" {'+' if relation['constant'] >= 0 else '-'} {number(abs(relation['constant']))}.")
        out.append("")
        out.append(table(
            ["Series", "alpha", "t", "Prob.", "beta", "alpha x beta", "Effect on the gap", f"1/|alpha| ({unit})"],
            [
                [one["name"], number(one["alpha"]), number(one["alpha_t"]), number(one["alpha_p"]),
                 number(one["beta"]), number(one["pull"]),
                 ("closes it" if one["closes_gap"] else "widens it") + ("" if one["significant"] else " (not significant)"),
                 number(one["average_time"], 1)]
                for one in relation["series"]
            ],
        ))
        out.append("")
    out.append("**Reading.** A series closes the gap only if its alpha and its beta have opposite signs "
               "(alpha x beta < 0). A negative alpha is not enough: a series that enters the relation with "
               "a minus sign and has a negative alpha widens the gap.")
    out.append("")
    speeds = [row[j] for j, row in enumerate(fitted["gap_speed"])]
    if fitted["rank"] == 1:
        half = fitted["gap_half_lives"][0]
        if half is None:
            out.append(f"The gap as a whole moves by {number(speeds[0])} per period: it does not close.")
        else:
            out.append(f"The gap as a whole moves by {number(speeds[0])} per period (beta'alpha): "
                       f"half of the gap is gone after {number(half, 1)} {unit}.")
    else:
        halves = ", ".join("NA" if h is None else f"{number(h, 1)} {unit}" for h in fitted["gap_half_lives"])
        out.append(f"Half-lives of the gaps, from the slowest to the fastest: {halves}.")
    out.append("")
    out.append(checks(fitted["checks"]))
    return "\n".join(out)


# The residual checks of a model, one row per equation.
def checks(result):
    out = [f"**Residual checks** ({result['lags']} lags)", ""]
    out.append(table(
        ["Equation", "Autocorrelation (Ljung-Box), Prob.", "Normality (Jarque-Bera), Prob.", "Heteroskedasticity (ARCH), Prob."],
        [
            [one["equation"], number(one["autocorrelation"]["p_value"]), number(one["normality"]["p_value"]),
             number(one["heteroskedasticity"]["p_value"])]
            for one in result["equations"]
        ],
    ))
    out.append("")
    out.append("Prob. above 0.05: the test finds no problem. Financial returns often fail the normality "
               "test (large moves are more frequent than a normal distribution allows): worth noting, without "
               "invalidating the model.")
    out.append("")
    return "\n".join(out)


# Granger causality on the model that was fitted.
def causality(result):
    fitted = result["model"]
    out = ["## Granger causality", ""]
    out.append("The test is run on the fitted model. \"Granger causality\" only means that the past of one "
               "series helps predict the other: it is not economic causation.")
    out.append("")
    if fitted["kind"] == "none":
        out.append("No model for the system: see the pair studies below.")
        out.append("")
        return "\n".join(out)
    if fitted["kind"] == "vecm":
        out.append("In the VECM, the short run is tested on the lagged changes, once the gap is taken into "
                   "account (the EViews block test). The long run goes through the gap: it is the alpha of "
                   "each series, in the VECM table.")
        out.append("")
    tests = fitted.get("granger", [])
    if not tests:
        out.append("The model has no lagged change (p - 1 = 0): there is no short-run test. "
                   + ("The only route for prediction is the gap, read in the alphas." if fitted["kind"] == "vecm" else ""))
        out.append("")
        return "\n".join(out)
    rows = []
    for one in tests:
        conclusion = "rejected at 5 %: helps predict" if one["significant"] else (
            "rejected only at 10 %: weak" if one["borderline"] else "not rejected")
        causing = "The other series together" if one["causing"] == "all the others" else one["causing"]
        verb = "do" if one["causing"] == "all the others" else "does"
        rows.append([f"{causing} {verb} not help predict {one['caused']}", number(one["f"]),
                     f"{one['df'][0]}, {one['df'][1]}", number(one["p_value"]), conclusion])
    out.append(table(["Null hypothesis", "F", "Degrees of freedom", "Prob.", "Conclusion"], rows))
    out.append("")
    return "\n".join(out)


# A short summary of what the study found, from the same numbers.
def conclusion(result):
    unit = UNITS[result["unit"]]
    fitted = result["model"]
    out = ["## Conclusion", ""]
    if result["all_i1"]:
        out.append("- Stationarity: every series is I(1).")
    else:
        out.append("- Stationarity: " + ", ".join(f"{one['name']} is {one['order']}" for one in result["unit_roots"]) + ".")
    if result["branch"] == "stationary":
        out.append("- Every series is stationary: no cointegration test, a VAR in level.")
    elif result["case"] == "A":
        test = result["engle_granger"]["verdict"]
        words = "cointegration" if test["rejected"] else ("weak cointegration, at 10 % only" if test["borderline"] else "no cointegration")
        out.append(f"- Engle-Granger: {words}. Johansen: {result['johansen']['rank']} relation(s).")
    else:
        verdicts = result["verdicts"]
        out.append(f"- Johansen: {verdicts['johansen_rank']} relation(s) for the system. Engle-Granger: "
                   f"{len(verdicts['cointegrated_pairs'])} cointegrated pair(s) out of {len(result['pairs'])}.")
    if "ecm" in result:
        kept = result["ecm"]["kept"]
        out.append(f"- One-equation error correction: gamma = {number(kept['gamma'])}, "
                   f"half-life {number(kept['half_life'], 1)} {unit}.")
    if fitted["kind"] == "vecm":
        series = fitted["relations"][0]["series"]
        closing = [one["name"] for one in series if one["significant"] and one["closes_gap"]]
        widening = [one["name"] for one in series if one["significant"] and not one["closes_gap"]]
        text = "- VECM: " + (f"{', '.join(closing)} close(s) the gap" if closing else "no series closes the gap significantly")
        if widening:
            text += f", {', '.join(widening)} widen(s) it"
        half = fitted["gap_half_lives"][0]
        text += f"; half of the gap is gone after {number(half, 1)} {unit}." if half else "; the gap does not close."
        out.append(text)
    elif fitted["kind"] == "var_changes":
        out.append("- No cointegration kept: VAR in changes" + ("." if fitted["fitted"] else ", with no lag kept."))
    elif fitted["kind"] == "none":
        out.append("- No model for the system: see the pair studies.")
    tests = fitted.get("granger", [])
    if fitted["kind"] != "none":
        found = [
            f"{one['causing']} helps predict {one['caused']}"
            for one in tests
            if one["significant"] and one["causing"] != "all the others"
        ]
        if not tests:
            out.append("- Causality: no short-run test possible (p - 1 = 0)"
                       + (", the only route for prediction is the gap." if fitted["kind"] == "vecm" else "."))
        elif found:
            out.append(f"- Granger causality at 5 %: {'; '.join(found)}.")
        else:
            out.append("- Granger causality: none at 5 %.")
    out.append("")
    return "\n".join(out)


# The pair studies of case B, when the system and a pair disagree.
def pair_studies(result):
    out = []
    for sub in result.get("pair_studies", []):
        text = build(sub, None)
        # One heading level lower, so each pair study sits inside this report.
        out.append("\n".join("#" + line if line.startswith("#") else line for line in text.splitlines()))
    return "\n".join(out)


# Build the whole report as one piece of text.
def build(result, chart_name=None):
    parts = [header(result, chart_name), unit_roots(result), lags(result)]
    if result["branch"] == "stationary":
        parts += [model(result), causality(result), conclusion(result)]
    elif result["case"] == "A":
        parts += [long_run(result), engle_granger(result), johansen(result), verdict(result)]
        if "ecm" in result:
            parts.append(ecm(result))
        parts += [model(result), causality(result), conclusion(result)]
    else:
        parts += [johansen(result), pairs(result), verdict(result), model(result), causality(result), conclusion(result)]
        parts.append(pair_studies(result))
    return "\n".join(parts).rstrip() + "\n"


# Draw the log prices, and the gap to the long-run relation when there is one.
def chart(result, path):
    data = result["chart"]
    has_gap = data["gap"] is not None
    figure, axes = plt.subplots(2 if has_gap else 1, 1, figsize=(10, 7 if has_gap else 4), sharex=True, squeeze=False)
    top = axes[0][0]
    for i, name in enumerate(result["series"]):
        top.plot(data["dates"], data["logs"][:, i] - data["logs"][0, i], label=name, linewidth=1)
    top.axhline(0, color="grey", linewidth=0.5)
    top.set_title("Log prices, starting from 0")
    top.legend()
    if has_gap:
        bottom = axes[1][0]
        bottom.plot(data["dates"], data["gap"], color="black", linewidth=1)
        bottom.axhline(0, color="grey", linewidth=0.5)
        bottom.set_title("Gap to the long-run relation")
    figure.tight_layout()
    figure.savefig(path, dpi=110)
    plt.close(figure)
