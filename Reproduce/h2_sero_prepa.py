"""Prepare the antibody (seroprevalence) table for H2.

Input : sero.csv  (CDC Nationwide Commercial Laboratory Seroprevalence Survey)
Output: H2_sero.csv  one row per state and survey round (rounds 1-30),
        sorted by state and date, with the NEXT usable round's result
        attached so the H2 models can be trained to predict it.

Cleaning follows Henri's h1_create_merge.py, so both tables use the same
definitions (all-ages anti-N cumulative prevalence, statewide estimates,
values as fractions 0-1, same survey_note codes).

Usage: put sero.csv in the same folder as this script and run it
       (VS Code play button works). H2_sero.csv is written next to it.
       Optional: python h2_sero_prepare.py path/to/sero.csv path/to/H2_sero.csv
"""
import sys
from pathlib import Path

import pandas as pd

here = Path(__file__).resolve().parent
source = Path(sys.argv[1]) if len(sys.argv) > 1 else here / "sero.csv"
output = Path(sys.argv[2]) if len(sys.argv) > 2 else here / "H2_sero.csv"
if not source.exists():
    sys.exit(f"sero.csv not found at {source}\n"
             "Download it from the repo (Reproduce/sero.csv) and put it in this folder.")

# 1. Keep only the columns we need: all-ages anti-N cumulative prevalence.
#    Anti-N antibodies come from infection, not vaccination, so vaccines do
#    not inflate the numbers. CDC only reports this series for rounds 1-30.
age_group = " [Anti-N, All Ages Cumulative Prevalence, Rounds 1-30 only]"
column_names = {
    "Site": "state",
    "Round": "round",
    "Date Range of Specimen Collection": "collection_period",
    "Catchment FIPS Code Description": "area",
    "Catchment population": "catchment_population",
    "n" + age_group: "sample_size",
    "Rate (%)" + age_group: "seroprevalence",
    "Lower CI" + age_group: "ci95_lower",
    "Upper CI" + age_group: "ci95_upper",
    "CI Flag" + age_group: "ci_flag",
}
surveys = pd.read_csv(source, usecols=list(column_names)).rename(columns=column_names)

# 2. 50 states only (drop national rows, DC and Puerto Rico), rounds 1-30.
surveys = surveys.query(
    "round <= 30 and area == 'Statewide' and state not in ['US', 'DC', 'PR']"
).copy()

# 3. Turn "Nov 25 -  Dec 9, 2020" into a start date and an end date.
#    The year is only written once, at the end, and a window can cross
#    New Year (e.g. Dec 28 - Jan 10, 2021).
dates = surveys["collection_period"].str.split(" - ", expand=True)
start = dates[0].str.strip()
end = dates[1].str.strip()
start = start.where(start.str.contains(",", na=False), start + ", " + end.str[-4:])
surveys["collection_start"] = pd.to_datetime(start, format="%b %d, %Y")
surveys["collection_end"] = pd.to_datetime(end, format="%b %d, %Y")
crosses_year = surveys["collection_start"] > surveys["collection_end"]
surveys.loc[crosses_year, "collection_start"] -= pd.DateOffset(years=1)
surveys["collection_mid"] = (
    surveys["collection_start"]
    + (surveys["collection_end"] - surveys["collection_start"]) / 2
).dt.normalize()

# 4. Quality. CDC codes 666 = no specimens, 777 = fewer than 75 people.
#    A survey is valid if it has a real estimate that sits inside its CI.
valid = (
    surveys["sample_size"].gt(0)
    & surveys["ci95_lower"].ge(0)
    & surveys["seroprevalence"].between(surveys["ci95_lower"], surveys["ci95_upper"])
    & surveys["ci95_upper"].le(100)
)
surveys["survey_note"] = (
    surveys["seroprevalence"]
    .map({666: "no_specimens", 777: "suppressed_n_lt_75"})
    .fillna("unavailable")
)
surveys.loc[valid, "survey_note"] = (
    surveys.loc[valid, "ci_flag"].map({1: "wide_ci", 2: "zero_positive"}).fillna("ok")
)
estimates = ["seroprevalence", "ci95_lower", "ci95_upper"]
surveys[estimates] = surveys[estimates].where(valid, axis=0) / 100
surveys["ci_width"] = surveys["ci95_upper"] - surveys["ci95_lower"]
surveys["usable"] = surveys["survey_note"].eq("ok")

# 5. Attach the next usable round of the same state: this is what H2 predicts.
surveys = surveys.sort_values(["state", "collection_mid"]).reset_index(drop=True)
nxt = surveys[surveys["usable"]].copy()
group = nxt.groupby("state")
nxt["next_round"] = group["round"].shift(-1)
nxt["next_collection_mid"] = group["collection_mid"].shift(-1)
nxt["next_seroprevalence"] = group["seroprevalence"].shift(-1)
nxt["next_ci95_lower"] = group["ci95_lower"].shift(-1)
nxt["next_ci95_upper"] = group["ci95_upper"].shift(-1)
next_cols = [c for c in nxt.columns if c.startswith("next_")]
surveys = surveys.join(nxt[next_cols])

surveys["next_round"] = surveys["next_round"].astype("Int64")
surveys["days_to_next"] = (surveys["next_collection_mid"] - surveys["collection_mid"]).dt.days
surveys["change_to_next"] = surveys["next_seroprevalence"] - surveys["seroprevalence"]
surveys["usable_index"] = surveys[surveys["usable"]].groupby("state").cumcount() + 1
surveys["usable_index"] = surveys["usable_index"].astype("Int64")

# 6. Save.
columns = [
    "state", "round", "usable_index", "collection_start", "collection_end",
    "collection_mid", "catchment_population", "sample_size", "seroprevalence",
    "ci95_lower", "ci95_upper", "ci_width", "survey_note", "usable",
    "next_round", "next_collection_mid", "days_to_next", "next_seroprevalence",
    "next_ci95_lower", "next_ci95_upper", "change_to_next",
]
surveys[columns].to_csv(output, index=False, date_format="%Y-%m-%d")

# 7. Short summary for the README / the group.
u = surveys[surveys["usable"]]
pairs = u["next_seroprevalence"].notna()
print(f"rows: {len(surveys)}  states: {surveys['state'].nunique()}  rounds: 1-{surveys['round'].max()}")
print(f"usable rounds: {len(u)}  ({surveys['usable'].mean():.0%})")
print(f"usable rounds per state: min {u.groupby('state').size().min()}, "
      f"median {u.groupby('state').size().median():.0f}, max {u.groupby('state').size().max()}")
print(f"(round, next round) pairs to predict: {pairs.sum()}")
print(f"pairs where the next round is lower (waning or noise): "
      f"{(u.loc[pairs, 'change_to_next'] < 0).sum()}")
print(f"median days between rounds: {u['days_to_next'].median():.0f}")
print(f"dates: {surveys['collection_start'].min():%Y-%m-%d} to {surveys['collection_end'].max():%Y-%m-%d}")
print("survey_note counts:")
print(surveys["survey_note"].value_counts().to_string())