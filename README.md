# Research Methods

1. ***Background***
    - Estimate COVID-19 infections when only part of the population is tested.
2. ***Hypothesis H1***
    - Alpha = infection rate among untested people / infection rate among tested people.
    - Alpha changes when testing conditions change.
3. ***Collect data over time***
    - **CDC** - antibody prevalence, sample sizes and confidence intervals.
    - Antibodies indicate previous infections across the population.
    - **HHS** - positive and negative PCR results.
    - **Oxford** - rules on test access.
    - **U.S. Census** - population size.
    - **Garcia-Carreras** - antibody test methods.
4. ***Merge the tables***
    - One row per state and survey round.
    - 50 states, 30 rounds, 1,500 rows.
    - Match PCR results and testing rules by state and day.
    - Add each state's annual population estimate.
    - Sum tests over each survey's actual collection dates.
    - Calculate positivity and daily tests per 100,000 people.
    - PCR counts include repeat tests.
    - Add antibody test methods by state and round.
5. ***Filter rows and states***
    - Antibody test - 100% Roche.
    - Sample size - at least 500.
    - 95% confidence interval - at most 10 percentage points wide.
    - valid_survey and complete_core - True.
    - survey_note - ok.
    - quality_alert - empty.
    - Complete PCR data for every collection day.
    - Valid, positive testing intensity, with no high minimum.
    - At least 10 suitable rounds per state.
    - Thresholds chosen for our analysis.
    - Result - 581 rounds across 25 states.
6. ***Compare testing levels 2 and 3***
    - October 2020 to July 2021.
    - Level 2 - access for everyone with symptoms.
    - Level 3 - access also without symptoms.
    - Remove rounds with a rule change during collection.
    - At least 3 rounds per level and 10 per state.
    - Result - 67 rounds across Alabama, Arkansas, Florida and Kentucky.
7. ***Prepare the modelling table***
    - Code provided to remove quality-only columns after filtering.
    - Keep antibody estimates, confidence limits, PCR measures, dates and testing rules.
8. Next step
    - Estimate alpha and test H1 using the prepared data.