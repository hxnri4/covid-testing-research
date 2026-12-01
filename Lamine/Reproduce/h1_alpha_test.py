"""Test H1: does alpha change when testing conditions change?

alpha = infection rate among untested people / infection rate among tested people
Testing conditions = Oxford testing level 2 (anyone with symptoms) versus
level 3 (people without symptoms too), as prepared in H1_policy_comparison.csv.

Measuring alpha
---------------
Take two consecutive antibody rounds of a state with the same testing level.

    ds   = rise in anti-N seroprevalence = share of people newly infected
    P, T = PCR positives and tests over the same weeks, N = population

    infection rate among tested   = P / T                  (positivity)
    infection rate among untested = (ds - P/N) / (1 - T/N)
    alpha = untested rate / tested rate

A PCR test stays positive for about two weeks, so positivity is a two-week
snapshot. Every interval is therefore rescaled to a 14-day window, the usual
gap between CDC rounds. Antibodies appear about two weeks after a positive
PCR test, so the PCR days are taken LAG days before the antibody interval.
Anti-N antibodies come from infection only, so vaccination does not add to ds.

Testing H1
----------
With y = untested infections per person and x = positivity * (1 - T/N),
y = alpha * x. Fits use generalised least squares with the sampling error
taken from the survey 95% CIs: an interval uses two rounds and neighbouring
intervals share one. Variation beyond sampling error widens the standard
errors through a dispersion factor.

    cell model : one alpha per state and level    -> per-state and joint tests
    model A    : alpha = state + delta * level 3  -> pooled test of H1
    model B    : model A + linear time trend      -> separates level from time

Run from any folder:  python h1_alpha_test.py
Reads  ../Results/H1_policy_comparison.csv, pcr.csv, policy.csv
Writes ../Results/H1_alpha_intervals.csv, H1_alpha_estimates.csv,
       H1_alpha_tests.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import linalg, stats

here = Path(__file__).resolve().parent
results = here.parent / "Results"

WINDOW = 14  # days: alpha is expressed for a 14-day window
LAG = 14  # days between the PCR window and the antibody interval
SENSITIVITY_LAGS = [0, 7, 21]
Z = stats.norm.ppf(0.975)

# 1. Data --------------------------------------------------------------------
rounds = pd.read_csv(
    results / "H1_policy_comparison.csv",
    parse_dates=["collection_start", "collection_end"],
)
rounds = rounds.sort_values(["state", "round"]).reset_index(drop=True)
rounds["level"] = rounds["policy_min"].astype(int)
length = (rounds["collection_end"] - rounds["collection_start"]).dt.days
rounds["mid"] = rounds["collection_start"] + pd.to_timedelta(length // 2, unit="D")
rounds["days"] = length + 1
rounds["se"] = (rounds["ci95_upper"] - rounds["ci95_lower"]) / (2 * Z)
states = sorted(rounds["state"].unique())

pcr = pd.read_csv(
    here / "pcr.csv",
    usecols=["state", "date", "overall_outcome", "new_results_reported"],
)
pcr = pcr[pcr["state"].isin(states)].copy()
pcr["date"] = pd.to_datetime(pcr["date"], format="%Y/%m/%d")
pcr = pcr.pivot(
    index=["state", "date"],
    columns="overall_outcome",
    values="new_results_reported",
)[["Positive", "Negative"]]

policy = pd.read_csv(
    here / "policy.csv",
    usecols=["CountryCode", "Jurisdiction", "RegionCode", "Date", "H2_Testing.policy"],
    dtype={"Date": str},
)
policy = policy.query("CountryCode == 'USA' and Jurisdiction == 'STATE_TOTAL'")
policy.index = pd.MultiIndex.from_arrays(
    [
        policy["RegionCode"].str.removeprefix("US_"),
        pd.to_datetime(policy["Date"], format="%Y%m%d"),
    ],
    names=["state", "date"],
)
policy = policy["H2_Testing.policy"]
assert policy.index.is_unique, "policy.csv has duplicate state-days"


# 2. Intervals between consecutive rounds -------------------------------------
def pcr_window(state, start, end):
    """PCR positives, tests and testing level over the days [start, end)."""
    days = pd.date_range(start, end - pd.Timedelta(days=1))
    counts = pcr.loc[state].reindex(days)
    levels = policy.loc[state].reindex(days)
    complete = bool(counts.notna().all().all() and counts.ge(0).all().all()
                    and counts.sum(axis=1).gt(0).all())
    level = levels.iloc[0] if levels.notna().all() and levels.nunique() == 1 else np.nan
    return counts["Positive"].sum(), counts.to_numpy().sum(), complete, level


def build_intervals(lag=LAG, source="raw"):
    """One row per pair of consecutive rounds with the same testing level.

    source="raw": PCR summed from pcr.csv over the lagged interval.
    source="prepared": PCR of the two rounds' own collection windows, as
    stored in H1_policy_comparison.csv (no lag, no extra file needed).
    """
    rows = []
    for state, g in rounds.groupby("state"):
        for (_, a), (_, b) in zip(g.iloc[:-1].iterrows(), g.iloc[1:].iterrows()):
            if a["level"] != b["level"]:
                continue  # the testing level changed between these rounds
            days = (b["mid"] - a["mid"]).days
            start = a["mid"] - pd.Timedelta(days=lag)
            end = b["mid"] - pd.Timedelta(days=lag)
            if source == "raw":
                positives, tests, complete, level = pcr_window(state, start, end)
                if not complete:
                    note = "incomplete PCR days"
                elif level != b["level"]:
                    note = "testing level differs in PCR window"
                else:
                    note = "ok"
            else:
                share = days / (a["days"] + b["days"])
                positives = share * (a["pcr_positive"] + b["pcr_positive"])
                tests = share * (a["pcr_volume"] + b["pcr_volume"])
                start, end, note = a["collection_start"], b["collection_end"], "ok"
            rows.append({
                "state": state,
                "level": b["level"],
                "round_from": a["round"],
                "round_to": b["round"],
                "mid_from": a["mid"],
                "mid_to": b["mid"],
                "days": days,
                "pcr_start": start,
                "pcr_end": end - pd.Timedelta(days=1) if source == "raw" else end,
                "sero_from": a["seroprevalence"],
                "sero_to": b["seroprevalence"],
                "se_from": a["se"],
                "se_to": b["se"],
                "pcr_positive": positives,
                "pcr_tests": tests,
                "population": (a["population_mean"] + b["population_mean"]) / 2,
                "note": note,
            })

    iv = pd.DataFrame(rows)
    scale = WINDOW / iv["days"]
    iv["new_infected"] = scale * (iv["sero_to"] - iv["sero_from"])
    iv["detected"] = scale * iv["pcr_positive"] / iv["population"]
    iv["tested_share"] = scale * iv["pcr_tests"] / iv["population"]
    iv["rate_tested"] = iv["pcr_positive"] / iv["pcr_tests"]
    iv["rate_untested"] = (iv["new_infected"] - iv["detected"]) / (1 - iv["tested_share"])
    iv["alpha"] = iv["rate_untested"] / iv["rate_tested"]
    iv["y"] = iv["new_infected"] - iv["detected"]
    iv["x"] = iv["rate_tested"] * (1 - iv["tested_share"])
    middle = iv["mid_from"] + pd.to_timedelta(iv["days"] / 2, unit="D")
    iv["months"] = (middle - pd.Timestamp("2021-01-01")).dt.days / 30.44
    return iv


# 3. Generalised least squares -------------------------------------------------
def round_matrix(iv):
    """Interval-by-round matrix (+1 end round, -1 start round) and round SEs."""
    keys = sorted(set(zip(iv["state"], iv["round_from"])) | set(zip(iv["state"], iv["round_to"])))
    column = {key: j for j, key in enumerate(keys)}
    A = np.zeros((len(iv), len(keys)))
    se = np.zeros(len(keys))
    for i, r in enumerate(iv.itertuples()):
        A[i, column[(r.state, r.round_to)]] += 1
        A[i, column[(r.state, r.round_from)]] -= 1
        se[column[(r.state, r.round_to)]] = r.se_to
        se[column[(r.state, r.round_from)]] = r.se_from
    return A, se


def gls(iv, columns):
    """Fit y = X b with the survey sampling covariance of y."""
    A, se = round_matrix(iv)
    B = (WINDOW / iv["days"].to_numpy())[:, None] * A
    V = B @ np.diag(se**2) @ B.T
    L = np.linalg.cholesky(V)
    X = np.column_stack([np.asarray(c, dtype=float) for c in columns.values()])
    Xw = linalg.solve_triangular(L, X, lower=True)
    yw = linalg.solve_triangular(L, iv["y"].to_numpy(), lower=True)
    b = np.linalg.lstsq(Xw, yw, rcond=None)[0]
    resid = yw - Xw @ b
    df = len(yw) - X.shape[1]
    phi = resid @ resid / df  # 1 = scatter fully explained by survey sampling error
    cov = max(phi, 1.0) * np.linalg.inv(Xw.T @ Xw)
    return {"names": list(columns), "b": b, "cov": cov, "df": df, "phi": phi, "n": len(yw)}


def t_test(fit, weights):
    c = np.array([weights.get(name, 0.0) for name in fit["names"]])
    estimate = c @ fit["b"]
    se = np.sqrt(c @ fit["cov"] @ c)
    margin = stats.t.ppf(0.975, fit["df"]) * se
    p = 2 * stats.t.sf(abs(estimate / se), fit["df"])
    return {"estimate": estimate, "se": se, "ci_low": estimate - margin,
            "ci_high": estimate + margin, "stat": estimate / se, "df": fit["df"], "p_value": p}


def wald_test(fit, contrasts):
    C = np.array([[w.get(name, 0.0) for name in fit["names"]] for w in contrasts])
    Cb = C @ fit["b"]
    F = Cb @ np.linalg.solve(C @ fit["cov"] @ C.T, Cb) / len(C)
    return {"stat": F, "df": f"{len(C)}, {fit['df']}",
            "p_value": stats.f.sf(F, len(C), fit["df"])}


def cell_model(iv):
    x = iv["x"].to_numpy()
    cells = iv[["state", "level"]].drop_duplicates().sort_values(["state", "level"])
    columns = {
        f"{s} L{lv}": x * (iv["state"].eq(s) & iv["level"].eq(lv)).to_numpy()
        for s, lv in cells.itertuples(index=False)
    }
    return gls(iv, columns)


def level_model(iv, trend=False):
    x = iv["x"].to_numpy()
    columns = {s: x * iv["state"].eq(s).to_numpy() for s in sorted(iv["state"].unique())}
    columns["delta"] = x * iv["level"].eq(3).to_numpy()
    if trend:
        columns["trend"] = x * iv["months"].to_numpy()
    return gls(iv, columns)


def both_levels(iv):
    counts = iv.groupby("state")["level"].nunique()
    return list(counts[counts.eq(2)].index)


# 4. Analysis ------------------------------------------------------------------
def analyse(iv):
    iv = iv[iv["note"].eq("ok")].reset_index(drop=True)
    cell = cell_model(iv)
    paired = both_levels(iv)
    differences = {s: t_test(cell, {f"{s} L3": 1, f"{s} L2": -1}) for s in paired}
    return {
        "iv": iv,
        "cell": cell,
        "differences": differences,
        "joint": wald_test(cell, [{f"{s} L3": 1, f"{s} L2": -1} for s in paired]),
        "mean_difference": t_test(
            cell, {k: v / len(paired) for s in paired for k, v in ((f"{s} L3", 1), (f"{s} L2", -1))}
        ),
        "model_a": t_test(level_model(iv), {"delta": 1}),
        "model_b": t_test(level_model(iv, trend=True), {"delta": 1}),
        "trend": t_test(level_model(iv, trend=True), {"trend": 1}),
        "phi": cell["phi"],
    }


def regime_totals(iv):
    """First-to-last-round accounting per state and level (no model)."""
    rows = []
    for (state, level), g in iv.groupby(["state", "level"]):
        A, se = round_matrix(g)
        numerator = (g["days"] * g["y"]).sum()  # = 14 * sum(ds - P/N)
        denominator = (g["days"] * g["x"]).sum()
        var = WINDOW**2 * np.sum((A.sum(axis=0) * se) ** 2)
        rows.append({"state": state, "level": level, "alpha_total": numerator / denominator,
                     "alpha_total_se": np.sqrt(var) / denominator})
    return pd.DataFrame(rows)


main_iv = build_intervals()
main = analyse(main_iv)
iv = main["iv"]

# Estimates per state and level
cell = main["cell"]
estimates = []
for name, b, var in zip(cell["names"], cell["b"], np.diag(cell["cov"])):
    state, level = name.split(" L")
    g = iv[iv["state"].eq(state) & iv["level"].eq(int(level))]
    margin = stats.t.ppf(0.975, cell["df"]) * np.sqrt(var)
    estimates.append({
        "state": state,
        "level": int(level),
        "intervals": len(g),
        "rounds": f"{g['round_from'].min()}-{g['round_to'].max()}",
        "pcr_from": g["pcr_start"].min().date(),
        "pcr_to": g["pcr_end"].max().date(),
        "new_infected_14d": np.average(g["new_infected"], weights=g["days"]),
        "rate_tested": g["pcr_positive"].sum() / g["pcr_tests"].sum(),
        "tested_share_14d": np.average(g["tested_share"], weights=g["days"]),
        "alpha": b,
        "alpha_se": np.sqrt(var),
        "alpha_ci_low": b - margin,
        "alpha_ci_high": b + margin,
    })
estimates = pd.DataFrame(estimates).merge(regime_totals(iv), on=["state", "level"])

# Tests of H1 (main specification first, then checks)
tests = []


def add(analysis, spec, result, data):
    tests.append({"analysis": analysis, "spec": spec, **result,
                  "intervals": len(data["iv"]), "states": data["iv"]["state"].nunique()})


spec = f"raw PCR, lag {LAG} d"
add("joint: alpha(L3) = alpha(L2) in every state", spec, main["joint"], main)
add("model A: common level-3 shift (delta)", spec, main["model_a"], main)
add("model B: delta with linear time trend", spec, main["model_b"], main)
add("model B: time trend per month", spec, main["trend"], main)
add("mean of state differences (equal weights)", spec, main["mean_difference"], main)
for state, result in main["differences"].items():
    add(f"{state}: alpha(L3) - alpha(L2)", spec, result, main)

for lag in SENSITIVITY_LAGS:
    check = analyse(build_intervals(lag=lag))
    add("joint: alpha(L3) = alpha(L2) in every state", f"raw PCR, lag {lag} d", check["joint"], check)
    add("model A: common level-3 shift (delta)", f"raw PCR, lag {lag} d", check["model_a"], check)
    add("model B: delta with linear time trend", f"raw PCR, lag {lag} d", check["model_b"], check)

check = analyse(build_intervals(source="prepared"))
add("joint: alpha(L3) = alpha(L2) in every state", "prepared table PCR only", check["joint"], check)
add("model A: common level-3 shift (delta)", "prepared table PCR only", check["model_a"], check)
add("model B: delta with linear time trend", "prepared table PCR only", check["model_b"], check)

for state in states:
    check = analyse(main_iv[main_iv["state"].ne(state)])
    add("model A: common level-3 shift (delta)", f"without {state}", check["model_a"], check)
    add("model B: delta with linear time trend", f"without {state}", check["model_b"], check)

totals = estimates.pivot(index="state", columns="level", values=["alpha_total", "alpha_total_se"])
difference = totals[("alpha_total", 3)] - totals[("alpha_total", 2)]
diff_se = np.sqrt(totals[("alpha_total_se", 3)] ** 2 + totals[("alpha_total_se", 2)] ** 2)
mean_diff, mean_se = difference.mean(), np.sqrt((diff_se**2).sum()) / len(difference)
tests.append({
    "analysis": "mean of state differences (equal weights)",
    "spec": "first-to-last-round totals, sampling error only",
    "estimate": mean_diff, "se": mean_se,
    "ci_low": mean_diff - Z * mean_se, "ci_high": mean_diff + Z * mean_se,
    "stat": mean_diff / mean_se, "df": np.inf,
    "p_value": 2 * stats.norm.sf(abs(mean_diff / mean_se)),
    "intervals": len(iv), "states": len(difference),
})
tests = pd.DataFrame(tests)

# 5. Save and print -------------------------------------------------------------
main_iv.to_csv(results / "H1_alpha_intervals.csv", index=False, float_format="%.6g")
estimates.to_csv(results / "H1_alpha_estimates.csv", index=False, float_format="%.6g")
tests.to_csv(results / "H1_alpha_tests.csv", index=False, float_format="%.6g")

pd.set_option("display.width", 200, "display.max_columns", 30)
print(f"Intervals: {len(main_iv)} built, {len(iv)} used "
      f"({main_iv['note'].value_counts().to_dict()})")
print(f"Dispersion (1 = survey sampling error only): {main['phi']:.2f}\n")
print("alpha by state and testing level (main specification)")
print(estimates[["state", "level", "intervals", "rounds", "rate_tested", "new_infected_14d",
                 "alpha", "alpha_ci_low", "alpha_ci_high", "alpha_total"]].round(3).to_string(index=False))
print("\nTests of H1")
print(tests[["analysis", "spec", "estimate", "ci_low", "ci_high", "stat", "df", "p_value"]]
      .round(3).to_string(index=False))
