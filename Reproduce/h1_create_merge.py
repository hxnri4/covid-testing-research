import pandas as pd

age_group = " [Anti-N, All Ages Cumulative Prevalence, Rounds 1-30 only]"

column_names = {
    "Site": "state",
    "Round": "round",
    "Date Range of Specimen Collection": "collection_period",
    "Catchment FIPS Code Description": "area",
    "n" + age_group: "sample_size",
    "Rate (%)" + age_group: "seroprevalence",
    "Lower CI" + age_group: "ci95_lower",
    "Upper CI" + age_group: "ci95_upper",
    "CI Flag" + age_group: "ci_flag",
}

surveys = pd.read_csv("sero.csv", usecols=list(column_names))
surveys = surveys.rename(columns=column_names)
surveys = surveys.query("round <= 30 and state not in ['US', 'DC', 'PR']").copy()
surveys["period"] = pd.cut(
    surveys["round"], [0, 6, 24, 30], labels=["A", "B", "C"]
)

dates = surveys["collection_period"].str.split(" - ", expand=True)
start_date = dates[0].str.strip()
end_date = dates[1].str.strip()

start_date = start_date.where(
    start_date.str.contains(",", na=False),
    start_date + ", " + end_date.str[-4:],
)

surveys["collection_start"] = pd.to_datetime(start_date, format="%b %d, %Y")
surveys["collection_end"] = pd.to_datetime(end_date, format="%b %d, %Y")

crosses_year = surveys["collection_start"] > surveys["collection_end"]
surveys.loc[crosses_year, "collection_start"] -= pd.DateOffset(years=1)

surveys["collection_days"] = (
    surveys["collection_end"] - surveys["collection_start"]
).dt.days + 1

estimate_columns = ["seroprevalence", "ci95_lower", "ci95_upper"]

valid_survey = (
    surveys["area"].eq("Statewide")
    & surveys["collection_start"].notna()
    & surveys["sample_size"].gt(0)
    & surveys["ci95_lower"].ge(0)
    & surveys["seroprevalence"].between(
        surveys["ci95_lower"], surveys["ci95_upper"]
    )
    & surveys["ci95_upper"].le(100)
)

surveys["valid_survey"] = valid_survey

surveys["survey_note"] = (
    surveys["seroprevalence"]
    .map({666: "no_specimens", 777: "suppressed_n_lt_75"})
    .fillna("unavailable")
)

surveys.loc[valid_survey, "survey_note"] = (
    surveys.loc[valid_survey, "ci_flag"]
    .map({1: "wide_ci", 2: "zero_positive"})
    .fillna("ok")
)

surveys[estimate_columns] = (
    surveys[estimate_columns].where(valid_survey, axis=0) / 100
)

pcr = pd.read_csv(
    "pcr.csv",
    usecols=[
        "state",
        "state_name",
        "state_fips",
        "date",
        "overall_outcome",
        "new_results_reported",
    ],
)

pcr = pcr[pcr["state"].isin(surveys["state"])].copy()
states = pcr[["state", "state_name", "state_fips"]].drop_duplicates()
pcr["date"] = pd.to_datetime(pcr["date"], format="%Y/%m/%d")

pcr = pcr.pivot(
    index=["state", "date"],
    columns="overall_outcome",
    values="new_results_reported",
)
pcr = pcr[["Positive", "Negative"]].reset_index()

policies = pd.read_csv(
    "policy.csv",
    usecols=[
        "CountryCode",
        "Jurisdiction",
        "RegionCode",
        "Date",
        "H2_Testing.policy",
    ],
)

policies = policies.query(
    "CountryCode == 'USA' and Jurisdiction == 'STATE_TOTAL'"
).copy()

policies["state"] = policies["RegionCode"].str.removeprefix("US_")
policies["date"] = pd.to_datetime(policies["Date"], format="%Y%m%d")
policies = policies.rename(columns={"H2_Testing.policy": "policy"})

daily_data = pcr.merge(
    policies[["state", "date", "policy"]],
    on=["state", "date"],
    how="left",
)

keys = ["state", "round"]

survey_days = surveys[
    keys + ["collection_start", "collection_end"]
].dropna().copy()

survey_days["date"] = [
    pd.date_range(start, end)
    for start, end in zip(
        survey_days["collection_start"], survey_days["collection_end"]
    )
]

survey_days = survey_days.explode("date")
survey_days = survey_days.merge(
    daily_data, on=["state", "date"], how="left"
)
survey_days = survey_days.merge(
    states[["state", "state_fips"]], on="state", how="left"
)
survey_days["year"] = survey_days["date"].dt.year

population = pd.read_csv("pop.csv", encoding="latin1")
population = population.query("SUMLEV == 40")

population = population.melt(
    id_vars="STATE",
    value_vars=[
        "POPESTIMATE2020",
        "POPESTIMATE2021",
        "POPESTIMATE2022",
    ],
    var_name="year",
    value_name="population",
).rename(columns={"STATE": "state_fips"})

population["year"] = population["year"].str[-4:].astype(int)

survey_days = survey_days.merge(
    population, on=["state_fips", "year"], how="left"
)

survey_days["tests"] = survey_days["Positive"] + survey_days["Negative"]
survey_days["pcr_valid"] = (
    survey_days["Positive"].ge(0)
    & survey_days["Negative"].ge(0)
    & survey_days["tests"].gt(0)
)
survey_days["tests_per_100k"] = (
    survey_days["tests"] / survey_days["population"] * 100_000
)
survey_days["open_testing"] = survey_days["policy"].eq(3)

round_totals = survey_days.groupby(keys).agg(
    pcr_days=("pcr_valid", "sum"),
    pcr_positive=("Positive", "sum"),
    pcr_negative=("Negative", "sum"),
    pcr_volume=("tests", "sum"),
    pcr_per_100k_per_day=("tests_per_100k", "mean"),
    population_mean=("population", "mean"),
    population_days=("population", "count"),
    policy_days=("policy", "count"),
    policy_min=("policy", "min"),
    policy_max=("policy", "max"),
    days_open_testing=("open_testing", "sum"),
)

df = surveys.merge(round_totals, on=keys, how="left")
df = df.merge(states, on="state", how="left")

df["pcr_positivity"] = df["pcr_positive"] / df["pcr_volume"]

all_pcr_days = df["pcr_days"].eq(df["collection_days"])
pcr_columns = [
    "pcr_positive",
    "pcr_negative",
    "pcr_volume",
    "pcr_positivity",
    "pcr_per_100k_per_day",
]
df.loc[~all_pcr_days, pcr_columns] = pd.NA

df["complete_core"] = (
    df["valid_survey"]
    & all_pcr_days
    & df["policy_days"].eq(df["collection_days"])
    & df["population_days"].eq(df["collection_days"])
)

assay_columns = [
    "Roche_Elecsys_perc",
    "Abbott_Architect_perc",
    "Ortho_VITROS_perc",
]

assays = pd.read_csv(
    "assay.csv",
    usecols=["state", "survey_round"] + assay_columns,
)
assays = assays.dropna(subset=["survey_round"])
assays = assays.rename(columns={"survey_round": "round"})

df = df.merge(assays, on=keys, how="left")

df["assay_source"] = ""
df.loc[df["Roche_Elecsys_perc"].notna(), "assay_source"] = "replication"

protocol_assignment = (
    df["period"].eq("C")
    & df["valid_survey"]
    & df["Roche_Elecsys_perc"].isna()
)
df.loc[protocol_assignment, assay_columns] = [100, 0, 0]
df.loc[protocol_assignment, "assay_source"] = "protocol"

df["quality_alert"] = ""
df.loc[
    df["state"].eq("WA") & df["round"].between(25, 29),
    "quality_alert",
] = "CDC: incomplete negative tests (WA)"
df.loc[
    df["state"].eq("IA") & df["round"].eq(30),
    "quality_alert",
] = "CDC: incomplete negative tests (IA)"

output_columns = [
    "period",
    "state",
    "state_name",
    "round",
    "collection_start",
    "collection_end",
    "collection_days",
    "sample_size",
    *estimate_columns,
    "valid_survey",
    "complete_core",
    "survey_note",
    "pcr_days",
    *pcr_columns,
    "population_mean",
    "policy_days",
    "policy_min",
    "policy_max",
    "days_open_testing",
    *assay_columns,
    "assay_source",
    "quality_alert",
]

df = df[output_columns].sort_values(keys)
df.to_csv(
    "H1_merged.csv",
    index=False,
    float_format="%.9g",
    lineterminator="\n",
)