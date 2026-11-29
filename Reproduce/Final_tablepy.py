import pandas as pd

df = pd.read_csv("H1_merged.csv")

min_sample_size = 500
max_ci_width = 0.10
min_rounds = 10
min_rounds_per_policy = 3

ci_width = df["ci95_upper"] - df["ci95_lower"]

quality_filter = (
    df["valid_survey"].eq(True)
    & df["complete_core"].eq(True)
    & df["Roche_Elecsys_perc"].eq(100)
    & df["sample_size"].ge(min_sample_size)
    & df["ci95_lower"].ge(0)
    & df["seroprevalence"].between(df["ci95_lower"], df["ci95_upper"])
    & df["ci95_upper"].le(1)
    & ci_width.le(max_ci_width)
    & df["survey_note"].eq("ok")
    & df["collection_days"].gt(0)
    & df["pcr_days"].eq(df["collection_days"])
    & df["pcr_per_100k_per_day"].gt(0)
    & df["pcr_per_100k_per_day"].lt(float("inf"))
    & df["quality_alert"].fillna("").str.strip().eq("")
)

filtered = df[quality_filter].copy()

rounds_per_state = filtered.groupby("state")["round"].transform("size")
filtered = filtered[rounds_per_state.ge(min_rounds)].copy()

filtered.to_csv("H1_filtered.csv", index=False, float_format="%.9g")

policy_filter = (
    filtered["period"].eq("B")
    & filtered["policy_min"].eq(filtered["policy_max"])
    & filtered["policy_min"].isin([2, 3])
)

comparison = filtered[policy_filter].copy()

policy_counts = (
    comparison.groupby(["state", "policy_min"])
    .size()
    .unstack(fill_value=0)
    .reindex(columns=[2, 3], fill_value=0)
)

eligible_states = policy_counts[
    policy_counts[2].ge(min_rounds_per_policy)
    & policy_counts[3].ge(min_rounds_per_policy)
    & policy_counts.sum(axis=1).ge(min_rounds)
].index

comparison = comparison[comparison["state"].isin(eligible_states)].copy()

quality_columns = [
    "sample_size",
    "valid_survey",
    "complete_core",
    "survey_note",
    "collection_days",
    "pcr_days",
    "Roche_Elecsys_perc",
    "Abbott_Architect_perc",
    "Ortho_VITROS_perc",
    "assay_source",
    "quality_alert",
]

filtered = filtered.drop(columns=quality_columns)
df = comparison.drop(columns=quality_columns)

filtered.to_csv("H1_filtered.csv", index=False, float_format="%.9g")
df.to_csv("H1_policy_comparison.csv", index=False, float_format="%.9g")

print(f"Filtered data: {len(filtered)} rounds, {filtered['state'].nunique()} states")
print(f"Policy comparison: {len(comparison)} rounds, {comparison['state'].nunique()} states")

print(filtered.columns)