"""Train Fixed-alpha and Changing-alpha epidemiological models to predict
next-round CDC anti-N seroprevalence (H2).

Inputs:
  - Results/H2_sero.csv (from h2_sero_prepa.py)
  - Results/H1_filtered.csv (for 25-state 100% Roche Elecsys subset flag)
  - Reproduce/pcr.csv, Reproduce/policy.csv, Reproduce/pop.csv

Outputs:
  - Results/H2_predictions.csv (out-of-sample & full-sample predictions for H2 comparison)
"""
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import StandardScaler

here = Path(__file__).resolve().parent
results_dir = here.parent / "Results" if (here.parent / "Results").exists() else here
reproduce_dir = here if (here / "pcr.csv").exists() else here.parent / "Reproduce"

h2 = pd.read_csv(results_dir / "H2_sero.csv")
h1_f = pd.read_csv(results_dir / "H1_filtered.csv")
roche_states = set(h1_f["state"].unique())

pcr = pd.read_csv(
    reproduce_dir / "pcr.csv",
    usecols=["state", "state_fips", "date", "overall_outcome", "new_results_reported"],
)
pcr = pcr[pcr["state"].isin(h2["state"])].copy()
states_fips = pcr[["state", "state_fips"]].drop_duplicates()
pcr["date"] = pd.to_datetime(pcr["date"], format="%Y/%m/%d")
pcr = (
    pcr.pivot(index=["state", "date"], columns="overall_outcome", values="new_results_reported")[
        ["Positive", "Negative"]
    ]
    .reset_index()
)

policies = pd.read_csv(
    reproduce_dir / "policy.csv",
    usecols=["CountryCode", "Jurisdiction", "RegionCode", "Date", "H2_Testing.policy"],
)
policies = policies.query("CountryCode == 'USA' and Jurisdiction == 'STATE_TOTAL'").copy()
policies["state"] = policies["RegionCode"].str.removeprefix("US_")
policies["date"] = pd.to_datetime(policies["Date"], format="%Y%m%d")
policies = policies.rename(columns={"H2_Testing.policy": "policy"})

pop = pd.read_csv(reproduce_dir / "pop.csv", encoding="latin1").query("SUMLEV == 40").melt(
    id_vars="STATE",
    value_vars=["POPESTIMATE2020", "POPESTIMATE2021", "POPESTIMATE2022"],
    var_name="year",
    value_name="population",
).rename(columns={"STATE": "state_fips"})
pop["year"] = pop["year"].str[-4:].astype(int)

daily = (
    pcr.merge(policies[["state", "date", "policy"]], on=["state", "date"], how="left")
    .merge(states_fips, on="state", how="left")
)
daily["year"] = daily["date"].dt.year
daily = daily.merge(pop, on=["state_fips", "year"], how="left")
daily["tests"] = daily["Positive"] + daily["Negative"]
daily["tests_per_100k"] = daily["tests"] / daily["population"] * 100_000
daily["open_testing"] = daily["policy"].eq(3).astype(float)

pairs = h2[h2["usable"] & h2["next_seroprevalence"].notna()].copy()
pairs["collection_mid"] = pd.to_datetime(pairs["collection_mid"])
pairs["next_collection_mid"] = pd.to_datetime(pairs["next_collection_mid"])

agg_rows = []
for idx, row in pairs.iterrows():
    sub = daily[
        (daily["state"] == row["state"])
        & (daily["date"] > row["collection_mid"])
        & (daily["date"] <= row["next_collection_mid"])
    ]
    agg_rows.append({
        "idx": idx,
        "pos_sum": sub["Positive"].sum(),
        "tests_sum": sub["tests"].sum(),
        "pop_mean": sub["population"].mean(),
        "tests_per_100k_day": sub["tests_per_100k"].mean(),
        "policy_mean": sub["policy"].mean(),
        "open_testing_share": sub["open_testing"].mean(),
    })

df = pairs.join(pd.DataFrame(agg_rows).set_index("idx"))
bad_qa = ((df["state"] == "WA") & (df["round"].between(25, 29))) | ((df["state"] == "IA") & (df["round"] == 30))
df = df[~bad_qa & (df["tests_sum"] > 0) & df["policy_mean"].notna()].copy()

df["S_t"] = df["seroprevalence"]
df["S_next"] = df["next_seroprevalence"]
df["dS"] = df["S_next"] - df["S_t"]
df["waning_term"] = df["S_t"] * df["days_to_next"]

df["confirmed_rate"] = df["pos_sum"] / df["pop_mean"]
df["pcr_positivity"] = df["pos_sum"] / df["tests_sum"]
df["tested_share"] = (df["tests_sum"] / df["pop_mean"]).clip(upper=0.99)
df["untested_exposure"] = df["pcr_positivity"] * (1.0 - df["tested_share"])
df["log_test_rate"] = np.log(df["tests_per_100k_day"])
df["roche_25_state"] = df["state"].isin(roche_states)

df["susc_c"] = (1.0 - df["S_t"]) * df["confirmed_rate"]
df["susc_u"] = (1.0 - df["S_t"]) * df["untested_exposure"]
df["susc_u_policy"] = df["susc_u"] * df["policy_mean"]
df["susc_u_logtest"] = df["susc_u"] * df["log_test_rate"]
df["susc_u_pos"] = df["susc_u"] * df["pcr_positivity"]

FORMULA_FIXED_GLOBAL = "dS ~ waning_term + susc_c + susc_u - 1"
FORMULA_CHANGING_GLOBAL = "dS ~ waning_term + susc_c + susc_u + susc_u_policy + susc_u_logtest + susc_u_pos - 1"
FORMULA_FIXED_STATE = "dS ~ waning_term + susc_c + susc_u:C(state) - 1"
FORMULA_CHANGING_STATE = "dS ~ waning_term + susc_c + susc_u:C(state) + susc_u_policy + susc_u_logtest + susc_u_pos - 1"

m1_full = smf.ols(FORMULA_FIXED_GLOBAL, data=df).fit(cov_type="cluster", cov_kwds={"groups": df["state"]})
m2_full = smf.ols(FORMULA_CHANGING_GLOBAL, data=df).fit(cov_type="cluster", cov_kwds={"groups": df["state"]})

df = df.sort_values(["next_collection_mid", "state"]).reset_index(drop=True)
df["pred_fixed_temporal"] = np.nan
df["pred_changing_temporal"] = np.nan
df["pred_changing_ridge_temporal"] = np.nan
feat_cols = ["waning_term", "susc_c", "susc_u", "susc_u_policy", "susc_u_logtest", "susc_u_pos"]

for r in sorted(df["round"].unique()):
    if r < 10:
        continue
    test_mask = df["round"] == r
    cutoff_date = df.loc[test_mask, "collection_mid"].min()
    train_mask = df["next_collection_mid"] <= cutoff_date
    if train_mask.sum() < 50:
        continue

    m1 = smf.ols(FORMULA_FIXED_GLOBAL, data=df[train_mask]).fit()
    m2 = smf.ols(FORMULA_CHANGING_GLOBAL, data=df[train_mask]).fit()

    scaler = StandardScaler(with_mean=False)
    X_tr = scaler.fit_transform(df.loc[train_mask, feat_cols])
    X_te = scaler.transform(df.loc[test_mask, feat_cols])
    ridge = RidgeCV(alphas=np.logspace(-3, 2, 30), fit_intercept=False).fit(X_tr, df.loc[train_mask, "dS"])

    df.loc[test_mask, "pred_fixed_temporal"] = (df.loc[test_mask, "S_t"] + m1.predict(df[test_mask])).clip(0, 1)
    df.loc[test_mask, "pred_changing_temporal"] = (df.loc[test_mask, "S_t"] + m2.predict(df[test_mask])).clip(0, 1)
    df.loc[test_mask, "pred_changing_ridge_temporal"] = (df.loc[test_mask, "S_t"] + ridge.predict(X_te)).clip(0, 1)

gkf = GroupKFold(n_splits=5)
df["pred_fixed_statecv"] = np.nan
df["pred_changing_statecv"] = np.nan
for tr_idx, te_idx in gkf.split(df, df["dS"], groups=df["state"]):
    m1 = smf.ols(FORMULA_FIXED_GLOBAL, data=df.iloc[tr_idx]).fit()
    m2 = smf.ols(FORMULA_CHANGING_GLOBAL, data=df.iloc[tr_idx]).fit()
    df.loc[df.index[te_idx], "pred_fixed_statecv"] = (df.iloc[te_idx]["S_t"] + m1.predict(df.iloc[te_idx])).clip(0, 1)
    df.loc[df.index[te_idx], "pred_changing_statecv"] = (df.iloc[te_idx]["S_t"] + m2.predict(df.iloc[te_idx])).clip(0, 1)

kf = KFold(n_splits=10, shuffle=True, random_state=42)
df["pred_fixed_kf10"] = np.nan
df["pred_changing_kf10"] = np.nan
df["pred_statefixed_kf10"] = np.nan
df["pred_statechanging_kf10"] = np.nan
for tr_idx, te_idx in kf.split(df):
    m1 = smf.ols(FORMULA_FIXED_GLOBAL, data=df.iloc[tr_idx]).fit()
    m2 = smf.ols(FORMULA_CHANGING_GLOBAL, data=df.iloc[tr_idx]).fit()
    m1_s = smf.ols(FORMULA_FIXED_STATE, data=df.iloc[tr_idx]).fit()
    m2_s = smf.ols(FORMULA_CHANGING_STATE, data=df.iloc[tr_idx]).fit()
    df.loc[df.index[te_idx], "pred_fixed_kf10"] = (df.iloc[te_idx]["S_t"] + m1.predict(df.iloc[te_idx])).clip(0, 1)
    df.loc[df.index[te_idx], "pred_changing_kf10"] = (df.iloc[te_idx]["S_t"] + m2.predict(df.iloc[te_idx])).clip(0, 1)
    df.loc[df.index[te_idx], "pred_statefixed_kf10"] = (df.iloc[te_idx]["S_t"] + m1_s.predict(df.iloc[te_idx])).clip(0, 1)
    df.loc[df.index[te_idx], "pred_statechanging_kf10"] = (df.iloc[te_idx]["S_t"] + m2_s.predict(df.iloc[te_idx])).clip(0, 1)

df["estimated_alpha_fixed"] = m1_full.params["susc_u"]
df["estimated_alpha_changing"] = (
    m2_full.params["susc_u"]
    + m2_full.params["susc_u_policy"] * df["policy_mean"]
    + m2_full.params["susc_u_logtest"] * df["log_test_rate"]
    + m2_full.params["susc_u_pos"] * df["pcr_positivity"]
)

export_cols = [
    "state", "roche_25_state", "round", "next_round",
    "collection_mid", "next_collection_mid", "days_to_next",
    "seroprevalence", "next_seroprevalence", "next_ci95_lower", "next_ci95_upper", "change_to_next",
    "confirmed_rate", "pcr_positivity", "tests_per_100k_day", "policy_mean", "open_testing_share",
    "estimated_alpha_fixed", "estimated_alpha_changing",
    "pred_fixed_statecv", "pred_changing_statecv",
    "pred_fixed_kf10", "pred_changing_kf10",
    "pred_statefixed_kf10", "pred_statechanging_kf10",
    "pred_fixed_temporal", "pred_changing_temporal", "pred_changing_ridge_temporal",
]
df[export_cols].to_csv(results_dir / "H2_predictions.csv", index=False, float_format="%.6g")
print("Saved H2_predictions.csv successfully.")
