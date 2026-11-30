# H2 Predictive Models: Fixed $\alpha$ vs. Changing $\alpha$ (`H2_predictions.csv`)

**Team Step:** Step 4 — Train two models to predict next-round seroprevalence ($S_{s,k+1}$), one with fixed $\alpha$ and one with changing $\alpha_{s,k}$.  
**Script:** `Reproduce/h2_train_models.py`  
**Inputs:** `Results/H2_sero.csv`, `Results/H1_filtered.csv`, `Reproduce/pcr.csv`, `Reproduce/policy.csv`, `Reproduce/pop.csv`  
**Outputs:**
- `Results/H2_predictions.csv` (out-of-sample and full-sample predictions for Step 5 hypothesis testing)
- `Figures/fig1_h2_model_comparison.png` (observed vs. predicted seroprevalence and error over time)
- `Figures/fig2_alpha_dynamics.png` (estimated $\hat{\alpha}_{s,k}$ vs. testing conditions and within-state trajectories)

---

## 1. Pipeline Steps Executed

1. **Inter-Survey Interval Alignment (`(collection_mid, next_collection_mid]`):**
   - Started from `Results/H2_sero.csv`, which contains **1,373 usable `(round, next_round)` pairs** across 50 U.S. states from July 2020 to February 2022.
   - Unlike H1 (which aggregates PCR tests and policies inside a single round's collection window), predicting `next_seroprevalence` ($S_{s,k+1}$) from `seroprevalence` ($S_{s,k}$) requires aggregating daily positive/negative PCR tests (`pcr.csv`), Oxford testing access policies (`policy.csv`, variable `H2_Testing.policy`), and annual state population (`pop.csv`) over the elapsed interval `(collection_mid, next_collection_mid]` of length `days_to_next` (median 14 days).
2. **Quality Filtering & Upstream Consistency:**
   - Applied the exact CDC quality-alert exclusions defined in `h1_create_merge.py`—removing Washington rounds 25–29 and Iowa round 30 (`CDC: incomplete negative tests`)—leaving **1,368 clean interval observations across 49 states**.
   - Added a boolean indicator (`roche_25_state`) identifying the 25 states in `Results/H1_filtered.csv` that used 100% Roche Elecsys assays throughout the study period ($n = 718$ intervals).
3. **Epidemiological Transition Modeling:**
   - Over interval $k \rightarrow k+1$ in state $s$ (population $N_{s,k}$, duration $\Delta t_{s,k} = \text{days\_to\_next}$), define:
     - **Confirmed PCR case rate:** $c_{s,k} = \frac{\text{Positive}_{s,k}}{N_{s,k}}$
     - **PCR test positivity:** $\text{pos}_{s,k} = \frac{\text{Positive}_{s,k}}{\text{Tests}_{s,k}}$
     - **Untested exposure base:** $u_{s,k} = \text{pos}_{s,k} \cdot \left(1 - \frac{\text{Tests}_{s,k}}{N_{s,k}}\right)$
   - Scaling total new infections ($\beta_c c_{s,k} + \alpha_{s,k} u_{s,k}$) by the remaining susceptible fraction $(1 - S_{s,k})$ and accounting for anti-N antibody waning ($-\lambda S_{s,k} \Delta t_{s,k}$) yields the structural state-transition equation:
     $$S_{s,k+1} - S_{s,k} = -\lambda (S_{s,k} \cdot \Delta t_{s,k}) + (1 - S_{s,k})\Big[\beta_c c_{s,k} + \alpha_{s,k}\,u_{s,k}\Big] + \varepsilon_{s,k}$$
   - **Model 1 (Fixed $\alpha$):** Replicates the original paper's assumption by holding $\alpha_{s,k} = \alpha_0$ constant over time (also evaluated against a state-specific constant baseline $\alpha_{s,k} = \alpha_s$).
   - **Model 2 (Changing $\alpha_{s,k}$):** Parameterizes $\alpha_{s,k}$ within each state as a function of local testing conditions—mean Oxford testing access policy ($\text{policy}_{s,k}$), log daily PCR tests per 100k ($\log(\text{tests\_per\_100k}_{s,k})$), and PCR test positivity ($\text{pos}_{s,k}$):
     $$\alpha_{s,k} = \alpha_0 + \gamma_1\,\text{policy}_{s,k} + \gamma_2\log(\text{tests\_per\_100k}_{s,k}) + \gamma_3\,\text{pos}_{s,k}$$
4. **Out-of-Sample Validation Schemes:**
   - **5-Fold State-Grouped Cross-Validation (`GroupKFold`):** Predicts unseen states (`pred_fixed_statecv`, `pred_changing_statecv`).
   - **10-Fold Cross-Validation (`KFold`):** Evaluates both the global-$\alpha_0$ baseline (`pred_fixed_kf10`, `pred_changing_kf10`) and the within-state fixed-$\alpha_s$ baseline (`pred_statefixed_kf10`, `pred_statechanging_kf10`).
   - **Expanding-Window Temporal Forecast (Rounds $\ge 10$):** Trains strictly on intervals completed on or before `collection_mid` (`next_collection_mid <= cutoff_date`) to prevent future data leakage (`pred_fixed_temporal`, `pred_changing_temporal`, and Ridge-regularized `pred_changing_ridge_temporal`).

---

## 2. Key Empirical Results

### A. Full-Sample Parameter Estimates ($n = 1,368$, State-Clustered Standard Errors)

| Parameter / Fit Statistic | Model 1: Fixed $\alpha$ | Model 2: Changing $\alpha_{s,k}$ | Epidemiological Interpretation |
| :--- | :---: | :---: | :--- |
| **Waning/Drift term ($\lambda$ on $S_t \Delta t$)** | $+0.0012^{**}$ ($0.0004$) | $+0.0010$ ($0.0005$) | Absorbs cumulative momentum over long intervals (see Limitations) |
| **Confirmed PCR scaling ($\beta_c$)** | $+2.7797^{***}$ ($0.410$) | $+3.0531^{***}$ ($0.544$) | Scales confirmed cases to account for unrecorded infections and repeat tests |
| **Baseline untested ratio ($\alpha_0$)** | $+0.0157$ ($0.028$) | $+0.5244$ ($0.283$) | Intercept of the untested-to-tested infection risk ratio |
| **Testing policy ($\gamma_1$, `policy_mean`)** | — | $+0.0279$ ($0.034$, $p=0.416$) | Minimal residual effect once testing volume and positivity are controlled |
| **Log daily tests/100k ($\gamma_2$)** | — | $-0.1344^{*}$ ($0.059$, $p=0.022$) | Higher testing volume captures milder cases, reducing $\alpha_{s,k}$ |
| **PCR positivity ($\gamma_3$)** | — | $+1.0834^{***}$ ($0.177$, $p<0.001$) | High positivity signals rationed testing, raising untested risk $\alpha_{s,k}$ |
| **In-Sample $R^2$ / AIC / BIC** | $0.4998$ / $-5306.3$ / $-5290.6$ | **$0.5297$ / $-5384.8$ / $-5353.4$** | Substantial fit improvement ($\Delta\text{BIC} = -62.8$) |
| **Joint Wald Test ($\gamma_1=\gamma_2=\gamma_3=0$)** | — | **$F = 43.44$ ($p = 1.99 \times 10^{-9}$)** | Rejects constant $\alpha$ (supports H1; within-state $F = 103.63, p = 2.58 \times 10^{-22}$) |

### B. Out-of-Sample Predictive Accuracy (H2 Model Comparison)

| Validation Regime | Sample ($n$) | Fixed $\alpha$ RMSE / MAE | Changing $\alpha$ RMSE / MAE | $\Delta$ RMSE | Paired Error Test ($p$-value) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **1. 5-Fold State-Grouped CV (49 States)** | 1,368 | 3.52 pp / 2.37 pp | **3.45 pp / 2.31 pp** | **$-2.00\%$** | Wilcoxon AE $p = 3.29 \times 10^{-6}$ |
| **2. 5-Fold State-Grouped CV (25 Roche States)** | 718 | 3.15 pp / 2.29 pp | **3.03 pp / 2.21 pp** | **$-4.07\%$** | Paired $t = 2.72$ ($p = 0.0066$) |
| **3. 10-Fold CV (Global $\alpha_0$ Baseline)** | 1,368 | 3.50 pp / 2.37 pp | **3.43 pp / 2.30 pp** | **$-2.16\%$** | Paired $t = 1.98$ ($p = 0.0481$) |
| **4. 10-Fold CV (State-Fixed $\alpha_s$ Baseline)** | 1,368 | 3.58 pp / 2.43 pp | **3.46 pp / 2.35 pp** | **$-3.31\%$** | Paired $t = 2.97$ ($p = 0.0030$) |
| **5. Expanding-Window Temporal OOS (Rounds 10–29)** | 957 | **4.38 pp / 2.80 pp** | 4.63 pp / 2.88 pp | $+5.85\%$ | Paired $t = -4.42$ ($p = 1.08 \times 10^{-5}$) |
| **6. Temporal OOS — Pre-Omicron (Rounds 10–27)** | 868 | **3.85 pp / 2.45 pp** | 4.14 pp / 2.54 pp | $+7.60\%$ | Paired $t = -5.18$ ($p = 2.78 \times 10^{-7}$) |
| **7. Temporal OOS — Omicron Wave (Rounds 28–29)** | 89 | 7.85 pp / 6.23 pp | 7.98 pp / **6.21 pp** | $+1.64\%$ | $p = 0.563$ (no significant difference) |

- **Summary for H2:** Across all cross-sectional and within-state out-of-sample splits—most notably on the clean **25-state 100% Roche Elecsys subset** ($-4.07\%$ RMSE) and against a **state-fixed $\alpha_s$ baseline** ($-3.31\%$ RMSE)—allowing $\alpha_{s,k}$ to vary with testing conditions significantly reduces prediction error and increases CDC 95% confidence-interval coverage from **70.6% to 72.0%**. Under strict forward temporal extrapolation from early rounds, the additional interaction parameters introduce estimation variance on small early training sets unless regularized (Ridge temporal OOS narrows the RMSE to $4.57\text{ pp}$).

---

## 3. Column Guide for `H2_predictions.csv` (Handoff to Step 5 & Step 6)

| Column(s) | Description |
| :--- | :--- |
| `state`, `roche_25_state`, `round`, `next_round` | State abbreviation, 100% Roche Elecsys assay flag (`H1_filtered.csv`), and round indices |
| `collection_mid`, `next_collection_mid`, `days_to_next` | Interval start/end midpoints and elapsed gap in days |
| `seroprevalence`, `next_seroprevalence`, `change_to_next` | Current ($S_{s,k}$), target ($S_{s,k+1}$), and observed change ($S_{s,k+1} - S_{s,k}$) as fractions (0–1) |
| `next_ci95_lower`, `next_ci95_upper` | CDC 95% confidence bounds for `next_seroprevalence` (used to evaluate CI coverage) |
| `confirmed_rate`, `pcr_positivity`, `tests_per_100k_day`, `policy_mean`, `open_testing_share` | Interval testing and incidence covariates aggregated over `(collection_mid, next_collection_mid]` |
| `estimated_alpha_fixed`, `estimated_alpha_changing` | Full-sample estimated $\hat{\alpha}_0$ and $\hat{\alpha}_{s,k}$ for H1/H2 interpretation and plotting |
| `pred_fixed_statecv`, `pred_changing_statecv` | Primary out-of-sample predictions from 5-fold state-grouped CV |
| `pred_fixed_kf10`, `pred_changing_kf10` | Out-of-sample predictions from 10-fold CV (global $\alpha_0$ baseline) |
| `pred_statefixed_kf10`, `pred_statechanging_kf10` | Out-of-sample predictions from 10-fold CV (state-specific constant $\alpha_s$ baseline) |
| `pred_fixed_temporal`, `pred_changing_temporal`, `pred_changing_ridge_temporal` | Leak-free expanding-window temporal out-of-sample forecasts (rounds 10–29) |

---

## 4. Methodological & Data Limitations

1. **Omicron Regime Break & Unrecorded At-Home Testing (Rounds 28–29):**
   - Beginning in late 2021, widespread **at-home rapid antigen tests** were excluded from laboratory PCR counts (`pcr.csv`), and Omicron's immune escape drove substantial reinfections among previously seropositive individuals (violating the linear $(1 - S_{s,k})$ susceptibility assumption). Consequently, RMSE roughly doubles for both models during rounds 28–29 (~7.85–7.98 pp) and 95% CI coverage drops from ~74% to ~43–46%.
2. **Summer 2021 CDC Cadence Pause (~76–116 Day Gap):**
   - Between rounds 24 and 25, CDC paused collection for roughly 2.5 months while shifting from biweekly to monthly surveys. Linearizing epidemic dynamics over an 80+ day gap smooths over intra-interval wave peaks and causes the $S_{s,k}\Delta t_{s,k}$ term to absorb positive cumulative growth rather than purely isolating biological anti-N antibody waning.
3. **Repeat PCR Testing & Policy Saturation:**
   - HHS PCR counts (`pcr.csv`) reflect total tests rather than unique individuals, so $\text{Tests}_{s,k}/N_{s,k}$ slightly overstates the tested population fraction. In addition, Oxford `H2_Testing.policy` was already at level 3 (open testing) for over 74% of state-days, leaving limited statutory policy variation compared to empirical PCR positivity and per-capita testing volume.
4. **Unconstrained Linear $\alpha_{s,k}$ Sign:**
   - Because $\alpha_{s,k}$ is parameterized linearly without a non-negativity link (e.g., $\exp(\cdot)$), intervals with very low PCR positivity ($<3\%$) and high testing intensity ($>700$ tests/100k/day) yield slightly negative implied $\hat{\alpha}_{s,k}$ values (acting as an effective offset to $\beta_c > 1$ from repeat PCR testing).