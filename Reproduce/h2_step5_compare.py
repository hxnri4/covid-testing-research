"""
Step 5 - Test H2: does a time-varying alpha predict the next antibody survey round
more accurately than a constant alpha?

Input : Paul/H2_predictions_final.csv  (Step 4 out-of-sample predictions)
Output: Results/H2_step5_comparison.csv      (accuracy + tests per scheme and subset)
        Results/H2_step5_round_level_DM.csv  (classic Diebold-Mariano on round means)
        Figures/h2_step5_model_comparison.png

Run from the repository root:  python Reproduce/h2_step5_compare.py
Needs: pandas, numpy, statsmodels, matplotlib
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
IN = ROOT / "Paul" / "H2_predictions_final.csv"
OUT_RES = ROOT / "Results"; OUT_FIG = ROOT / "Figures"
OUT_RES.mkdir(exist_ok=True); OUT_FIG.mkdir(exist_ok=True)
B = 2000                              # bootstrap replications
rng = np.random.default_rng(2026)     # fixed seed for reproducibility

df = pd.read_csv(IN)
SCHEMES = {  # name: (fixed-alpha column, changing-alpha column)
    "temporal (primary)":      ("pred_fixed_temporal",  "pred_changing_temporal"),
    "temporal, ridge":         ("pred_fixed_temporal",  "pred_changing_ridge_temporal"),
    "state-grouped CV":        ("pred_fixed_statecv",   "pred_changing_statecv"),
    "10-fold CV":              ("pred_fixed_kf10",      "pred_changing_kf10"),
    "10-fold CV, state-fixed": ("pred_statefixed_kf10", "pred_statechanging_kf10"),
}

def loss_diff(sub, f, c):
    """|error fixed| - |error changing| in percentage points (>0: changing alpha better)."""
    y = sub.next_seroprevalence
    return (sub[f] - y).abs() * 100 - (sub[c] - y).abs() * 100

def analyse(sub, f, c):
    y = sub.next_seroprevalence * 100
    ef, ec = sub[f] * 100 - y, sub[c] * 100 - y
    d = ef.abs() - ec.abs()
    out = dict(n_intervals=len(sub), n_states=sub.state.nunique(),
               MAE_fixed_pp=ef.abs().mean(), MAE_changing_pp=ec.abs().mean(),
               dMAE_pp_fixed_minus_changing=d.mean())
    # Diebold-Mariano-type test: regress d on a constant, SE clustered
    X = np.ones((len(d), 1))
    g2 = np.column_stack([pd.factorize(sub.state)[0], pd.factorize(sub["round"])[0]])
    r2 = sm.OLS(d.values, X).fit(cov_type="cluster", cov_kwds={"groups": g2})      # state x round
    r1 = sm.OLS(d.values, X).fit(cov_type="cluster", cov_kwds={"groups": g2[:, 0]})  # state only
    out.update(DM_t_twoway=r2.tvalues[0], DM_p_twoway_state_round=r2.pvalues[0],
               DM_p_state_cluster=r1.pvalues[0])
    # state-block bootstrap of the mean differential
    st = sub.state.values; us = np.unique(st); idx = {s: np.where(st == s)[0] for s in us}
    bs = [d.values[np.concatenate([idx[s] for s in rng.choice(us, len(us))])].mean() for _ in range(B)]
    out["stateboot_ci95_lo"], out["stateboot_ci95_hi"] = np.percentile(bs, [2.5, 97.5])
    out["share_intervals_changing_better"] = (d > 0).mean()
    out["RMSE_fixed_pp"] = np.sqrt((ef ** 2).mean()); out["RMSE_changing_pp"] = np.sqrt((ec ** 2).mean())
    lo, hi = sub.next_ci95_lower * 100, sub.next_ci95_upper * 100
    out["CIcoverage_fixed"] = ((sub[f] * 100 >= lo) & (sub[f] * 100 <= hi)).mean()
    out["CIcoverage_changing"] = ((sub[c] * 100 >= lo) & (sub[c] * 100 <= hi)).mean()
    return out

def round_level(sub, f, c):
    """Classic DM: mean loss differential per round, t-test with HAC (Newey-West, 1 lag)."""
    d = loss_diff(sub, f, c)
    s = d.groupby(sub["round"]).mean().sort_index()
    r = sm.OLS(s.values, np.ones((len(s), 1))).fit(cov_type="HAC", cov_kwds={"maxlags": 1})
    rr = sub["round"].values; ur = np.unique(rr); idx = {k: np.where(rr == k)[0] for k in ur}
    bs = [d.values[np.concatenate([idx[k] for k in rng.choice(ur, len(ur))])].mean() for _ in range(B)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(n_rounds=len(s), DM_round_t=r.tvalues[0], DM_round_p=r.pvalues[0],
                rboot_lo=lo, rboot_hi=hi, rounds_changing_better=int((s > 0).sum()))

rows, rlrows = [], []
for name, (f, c) in SCHEMES.items():
    sub = df[df[f].notna() & df[c].notna()]
    rows.append(dict(scheme=name, subset="all", **analyse(sub, f, c)))
    rlrows.append(dict(scheme=name, subset="all", **round_level(sub, f, c)))

f, c = SCHEMES["temporal (primary)"]
T = df[df[f].notna()].copy()
SUBSETS = {
    "pre-Omicron (rounds 10-27)": T["round"] <= 27,
    "Omicron (rounds 28-29)": T["round"] >= 28,
    "regular gap (<=30 days)": T.days_to_next <= 30,
    "long gap (>30 days)": T.days_to_next > 30,
    "25 Roche states": T.roche_25_state,
    "other states": ~T.roche_25_state,
    "excluding round 24 (summer pause)": T["round"] != 24,
}
for k, msk in SUBSETS.items():
    rows.append(dict(scheme="temporal (primary)", subset=k, **analyse(T[msk], f, c)))
for k in ["regular gap (<=30 days)", "pre-Omicron (rounds 10-27)", "excluding round 24 (summer pause)"]:
    rlrows.append(dict(scheme="temporal (primary)", subset=k, **round_level(T[SUBSETS[k]], f, c)))

pd.DataFrame(rows).round(4).to_csv(OUT_RES / "H2_step5_comparison.csv", index=False)
pd.DataFrame(rlrows).round(4).to_csv(OUT_RES / "H2_step5_round_level_DM.csv", index=False)

# ---------------- figure ----------------
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlelocation": "left"})
main = pd.DataFrame(rows[:len(SCHEMES)])
se = main.dMAE_pp_fixed_minus_changing / main.DM_t_twoway
labels = ["Temporal forecast\n(primary H2 test)", "Temporal, ridge-\nregularised", "State-grouped CV",
          "10-fold CV", "10-fold CV,\nstate-specific α"]
BLUE, GREY, RED = "#1f5fa8", "#8c8c8c", "#c0504d"
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw={"width_ratios": [1, 1.2], "wspace": 0.6})
yy = np.arange(len(main))[::-1]
for y, dm, s, sch in zip(yy, main.dMAE_pp_fixed_minus_changing, se, main.scheme):
    a.errorbar(dm, y, xerr=1.96 * s, fmt="o", color=BLUE if "temporal" in sch else GREY, ms=5, capsize=2.5, lw=1.2)
a.axvline(0, color="0.3", lw=0.8, ls="--")
a.set_yticks(yy); a.set_yticklabels(labels)
a.set_xlabel("MAE difference (pp)\n← fixed α better    changing α better →")
a.set_title("No scheme separates the models"); a.margins(x=0.1, y=0.08)
pr = loss_diff(T, f, c).groupby(T["round"]).mean()
b.bar(pr.index, pr.values, color=[RED if r == 24 else BLUE for r in pr.index], width=0.7)
b.axhline(0, color="0.3", lw=0.8); b.axvspan(27.5, 29.5, color="0.9", zorder=0)
b.set_ylim(-1.85, 0.45)
b.text(28.5, 0.42, "Omicron", ha="center", va="top", fontsize=7, color="0.35")
b.annotate("round 24 → 25:\n~2.5-month summer\npause in surveys", xy=(24, pr.loc[24]), xytext=(17.5, -1.25),
           fontsize=7, color=RED, ha="center", arrowprops=dict(arrowstyle="-", color=RED, lw=0.7))
b.set_xlabel("Round forecast from (k → k+1)"); b.set_ylabel("MAE difference (pp)")
b.set_title("Fixed α's edge comes from one round"); b.set_xticks(range(10, 30, 2)); b.margins(x=0.03)
for ax, l, dx in ((a, "a", -0.8), (b, "b", -0.22)):
    ax.text(dx, 1.02, l, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")
fig.savefig(OUT_FIG / "h2_step5_model_comparison.png", dpi=300, bbox_inches="tight")
print("Done:", OUT_RES / "H2_step5_comparison.csv")
