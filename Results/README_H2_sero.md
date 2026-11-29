# H2 antibody table (`H2_sero.csv`)

**Source:** CDC Nationwide Commercial Laboratory Seroprevalence Survey (`Reproduce/sero.csv`), all-ages anti-N cumulative prevalence, statewide, rounds 1-30.
**Script:** `h2_sero_prepare.py` (same cleaning rules as `h1_create_merge.py`, so the two tables match).

Run: `python h2_sero_prepare.py Reproduce/sero.csv Results/H2_sero.csv`

## What is in it
- One row per state and round: 50 states × 30 rounds = 1,500 rows, from Jul 2020 to Feb 2022.
- Values are fractions (0.105 = 10.5%), as in Henri's table.
- `usable` = True when `survey_note == "ok"`. That covers 1,423 rows (95%).
- `next_*` = the next **usable** round of the same state. This is what the H2 models predict.
- **1,373 (round, next round) pairs** to predict.

## Key columns
| column | meaning |
|---|---|
| `collection_mid` | middle day of the collection window |
| `seroprevalence`, `ci95_lower`, `ci95_upper` | survey estimate and 95% CI |
| `next_seroprevalence` | the target for H2 |
| `days_to_next` | gap to the next round (median 14 days) |
| `change_to_next` | next minus current |

## Things to know before modelling
1. **The series sometimes goes down.** In 458 of the 1,373 pairs, the next round is lower than the current one. Anti-N antibodies fade, and each round is a new sample, so it carries noise. A model that only allows increases will be biased.
2. **There is a gap in summer 2021.** CDC moved from rounds every 2 weeks to rounds every 4 weeks, with a pause of about 2.5 months between rounds 24 and 25. For example, MA jumps from 8.6% to 21.6%.
3. **There is a sharp rise in Dec 2021 to Feb 2022 (Omicron).** If the last rounds are held out as the test set, they are the hardest to predict.
4. **Rounds 31+ are not included.** CDC stopped publishing the all-ages anti-N series after round 30.
