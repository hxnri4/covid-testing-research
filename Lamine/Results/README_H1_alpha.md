# H1: does α change with testing conditions?

α is the infection rate among untested people divided by the infection rate among tested people. Testing conditions are measured by the Oxford testing level: 2 (anyone with symptoms) or 3 (people without symptoms too).

Run `python Reproduce/h1_alpha_test.py` from any folder. The script needs pandas, numpy and scipy, and reads `Results/H1_policy_comparison.csv` (antibody rounds by state and testing level), `Reproduce/pcr.csv` (HHS daily PCR results) and `Reproduce/policy.csv` (Oxford daily testing level). If `H1_policy_comparison.csv` is missing, run `h1_create_merge.py` and then `Final_tablepy.py` first.

## Answer
**H1 is not supported.** α changes over time, but there is no evidence that it changes with the testing level.
- α does differ between the two testing periods within states (joint test p = 0.001), but not in a consistent direction: it is higher under level 3 in AL, and lower under level 3 in AR, FL and KY.
- With a common time trend in the model, the level-3 effect is −0.01 (95% CI −0.08 to 0.05, p = 0.67), while α falls by 0.028 per month (p < 0.001).
- That level effect is not significant in any robustness check (all p ≥ 0.09).

With only four switches, though, the level effect's CI is about as wide as α itself, so moderate effects in either direction cannot be ruled out.

## How α is measured
Take two consecutive antibody rounds of one state with the same testing level.

| quantity | formula | source |
|---|---|---|
| new infections per person | rise in anti-N seroprevalence | CDC antibody survey |
| infection rate among tested | PCR positives / PCR tests | HHS PCR |
| infection rate among untested | (new infections − positives / population) / (1 − tests / population) | both |
| α | untested rate / tested rate | |

- Anti-N antibodies come only from infection, so vaccination does not inflate the rise.
- A PCR test stays positive for about two weeks, so positivity is a two-week snapshot. Every interval is rescaled to a 14-day window, the usual gap between rounds.
- Antibodies take about two weeks to appear. PCR days are therefore taken 14 days before the antibody interval.
- Example: α = 0.13 means an untested person was 13% as likely to be infected as a tested person over the same two weeks.

**Fitting.** Write y = untested infections per person and x = positivity × (1 − tests / population). Then y = α · x. α is fitted by generalised least squares:
- The weights come from the survey 95% CIs.
- Each interval uses two rounds, and neighbouring intervals share one. Their errors are therefore correlated, and the fit allows for that.
- Scatter beyond sampling error (1.41 times the expected amount here) widens the standard errors.

## Which states and rounds
The prepared table has four states. Each changed testing level once in the window, two of them in each direction, so a time trend and a level effect can be told apart.

| state | change | date |
|---|---|---|
| AL | 3 → 2 | 1 Feb 2021 |
| AR | 2 → 3 | 5 Jan 2021 |
| FL | 2 → 3 | 25 Apr 2021 |
| KY | 3 → 2 | 18 Mar 2021 |

- Rounds 7 to 24: round midpoints from late Oct 2020 to early Jul 2021. AL and KY go back to level 3 on 19 Jul 2021, after this window.
- There are 59 intervals between consecutive rounds with the same level. 3 are dropped because their PCR window crosses the switch date, so **56 are used**.

## α by state and testing level
Rows are in time order within each state.

| state | level | rounds | positivity | new infections per 14 d | α (95% CI) | α from period totals |
|---|---|---|---|---|---|---|
| AL | 3 | 7 to 12 | 15.0% | 2.16% | 0.13 (0.09 to 0.17) | 0.11 |
| AL | 2 | 15 to 24 | 6.5% | 0.13% | −0.01 (−0.07 to 0.05) | 0.00 |
| AR | 2 | 8 to 10 | 10.3% | 2.38% | 0.19 (0.06 to 0.31) | 0.19 |
| AR | 3 | 13 to 24 | 5.1% | 0.55% | 0.08 (0.01 to 0.15) | 0.11 |
| FL | 2 | 7 to 18 | 9.5% | 1.29% | 0.08 (0.06 to 0.10) | 0.09 |
| FL | 3 | 20 to 24 | 5.2% | −0.62% | −0.10 (−0.33 to 0.12) | −0.17 |
| KY | 3 | 7 to 15 | 15.6% | 1.48% | 0.05 (0.03 to 0.07) | 0.04 |
| KY | 2 | 18 to 24 | 3.6% | 0.27% | 0.13 (−0.05 to 0.30) | 0.05 |

As a check on the fitted α, "α from period totals" uses only the total antibody rise and the total PCR counts of the period, with no model. It falls within the fitted α's 95% CI in every row.

## Tests of H1

| test | estimate (95% CI) | p |
|---|---|---|
| α(level 3) = α(level 2) in every state (joint) | F = 5.22 on 4 and 48 df | 0.001 |
| AL: α(3) − α(2) | +0.14 (0.07 to 0.22) | < 0.001 |
| AR: α(3) − α(2) | −0.10 (−0.25 to 0.04) | 0.16 |
| FL: α(3) − α(2) | −0.18 (−0.41 to 0.04) | 0.11 |
| KY: α(3) − α(2) | −0.08 (−0.25 to 0.10) | 0.38 |
| mean of the four differences (equal weights) | −0.06 (−0.14 to 0.03) | 0.18 |
| model A: common level-3 shift | +0.05 (−0.01 to 0.12) | 0.11 |
| **model B: level-3 shift with a time trend** | **−0.01 (−0.08 to 0.05)** | **0.67** |
| model B: time trend, per month | −0.028 (−0.041 to −0.014) | < 0.001 |

**Model A** has one α per state plus a common shift under level 3. It weights states by precision, so AL's precise difference sets its sign. With equal weights (the "mean" row), the sign flips.

**Model B** adds a linear time trend in α:
- Level 3 came first in AL and KY, and last in AR and FL.
- If α only fell over time, AL and KY would show α(3) > α(2), and AR and FL would show α(3) < α(2).
- AL, AR and FL follow that pattern. KY does not, but its difference is imprecise.
- Model B fits the trend and the level together. The trend accounts for the differences and leaves a level effect close to zero.

## Robustness

| check | joint test p | model A shift (p) | model B shift (p) |
|---|---|---|---|
| main: PCR lag 14 d | 0.001 | +0.054 (0.11) | −0.014 (0.67) |
| PCR lag 0 d | 0.087 | +0.033 (0.25) | −0.017 (0.60) |
| PCR lag 7 d | 0.039 | +0.038 (0.19) | −0.023 (0.48) |
| PCR lag 21 d | 0.001 | +0.102 (0.006) | −0.013 (0.78) |
| PCR from the prepared table only, no lag | 0.062 | +0.035 (0.22) | −0.014 (0.65) |
| without AL | — | −0.111 (0.04) | −0.088 (0.09) |
| without AR | — | +0.086 (0.02) | −0.015 (0.75) |
| without FL | — | +0.072 (0.02) | +0.013 (0.72) |
| without KY | — | +0.071 (0.07) | −0.008 (0.81) |

- Model A's shift changes sign depending on which state is left out, so it is not a stable result.
- Model B's shift stays small and is never significant.
- A model-free check gives the same answer: the mean of the four differences in "α from period totals" is −0.06 (95% CI −0.14 to 0.02, p = 0.14).

## Things to know
1. The antibody rise undercounts infections in 2021. α is at or below zero for AL level 2 and FL level 3. That would mean fewer people became antibody-positive than tested PCR-positive, which cannot be true. The undercount has two causes: anti-N antibodies fade over time, and people infected after vaccination make them less often. This drift is probably a large part of the time trend, and it matters for H1 because all four switches happened in early 2021.
2. There are only four switches, and the "without" rows show that each state carries a lot of weight.
3. PCR data count tests, not people. Repeat tests lower positivity. Level 3 adds testing of people without symptoms, so the tested rate (the bottom of α) moves with the level by design.
4. Antibody samples come from commercial labs, from blood drawn for other reasons. They are not a random sample of residents.
5. The testing level is each state's stated policy. What labs actually did may have lagged behind the switch date.
6. The 14-day window does not drive the result: a different window rescales α in both levels by about the same factor, so the comparison holds.
7. The time trend is linear, a simplification over nine months.

## Files written
| file | rows | content |
|---|---|---|
| `H1_alpha_intervals.csv` | 59 | one row per pair of consecutive rounds; `note` = `ok` if used |
| `H1_alpha_estimates.csv` | 8 | α per state and level, with 95% CI and the period-totals value |
| `H1_alpha_tests.csv` | 30 | every test above |
