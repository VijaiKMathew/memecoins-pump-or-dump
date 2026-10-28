# Frontier Agent Playbook — Complete Execution Results

**Source Playbook:** [`agent_specs/FRONTIER_AGENT_PLAYBOOK.md`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/docs/specs/agent_specs/FRONTIER_AGENT_PLAYBOOK.md)  
**Executed:** 2026-10-28  
**Competition:** `memecoins-pump-or-dump`

---

## 1. Saved Output Files Index

| Master Prompt | Role | Saved Output File | Key Deliverables Included |
|---|---|---|---|
| **Master Prompt 1** | Quantitative Strategist & Asymmetric Payoff Modeler | [`PROMPT_01_QUANT_STRATEGIST_RESULTS.md`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/docs/specs/agent_specs/PROMPT_01_QUANT_STRATEGIST_RESULTS.md) | • Competing-Risks Survival Cascade over $L \in \{1.5, 3, 4, 5, 7, 10\}$ + Conditional Miss Regressor $\mu_{\text{miss}} \in [-1.0, -0.5]$<br>• Exact step-up marginal EV table proving why $\text{tp}=5 \to 7$ requires $h_7 > 69.5\%$ (vs. $50.0\%$ empirical Decile-9 continuation in `lift_by_decile.csv`)<br>• Shared-slope + L2-shrunk per-level intercept Platt calibration + cumulative-minimum monotonicity projection<br>• Dual-Critic (`EV_struct` + `EV_direct`) + Epistemic Seed LCB + `SCRC-I` ($\ge 20$ analogues, shrunk PnL $> 0$) implementation |
| **Master Prompt 2** | Causal Market Microstructure & Cross-Venue Feature Architect | [`PROMPT_02_FEATURE_ARCHITECT_RESULTS.md`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/docs/specs/agent_specs/PROMPT_02_FEATURE_ARCHITECT_RESULTS.md) | • 85-feature causal Polars/NumPy DAG (`float32`, `< 8 min` on 4 CPU cores)<br>• Block A: Two-pointer Empirical-Bayes reputation (38,448 tokens, `1h` lag + `2h` day-boundary embargo)<br>• Block B: Cross-venue curve-to-AMM inventory exit (`curve_inventory_exit_share`, `curve_whale3_exit_share`)<br>• Block C: Nested sub-windows (`0-15s`, `15-30s`, `30-45s`, `45-60s`, `55-60s`) + Constant-Product physics (`pool_sol_needed_5x`, `ballistic_eta_5x`, `trend_efficiency`)<br>• Block D: $O(N)$ recursive bivariate Hawkes potentials ($\beta \in \{0.5, 0.15, 0.05\}\text{ s}^{-1}$)<br>• Block E: Sparse PPMI + 16-dim `TruncatedSVD` + `LGBMRegressor` cabal `wallet_student` |
| **Master Prompt 3** | Out-of-the-Box Research Synthesizer | [`PROMPT_03_RESEARCH_SYNTHESIZER_RESULTS.md`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/docs/specs/agent_specs/PROMPT_03_RESEARCH_SYNTHESIZER_RESULTS.md) | • Grounded diagnostic synthesis of 16-fold OOF (`scratch/honest_tp_sweep_agg.csv`, `scratch/lift_by_decile.csv`, `scratch/threshold_sweep.csv`)<br>• **Upgrade 1:** Cross-Venue Curve-to-AMM Inventory Exit + TVL-Drain & Idle-Cessation Hazards (`F-10`, `F-15`)<br>• **Upgrade 2:** Conditional Continuation Cascade $\{1.5, 3, 5, 7\}$ with $69.5\%$ Step-Up Hurdle Gating (`F-04`, `F-05`)<br>• **Upgrade 3:** Inductive Selective Conformal Risk Control (`SCRC-I`) + Epistemic Seed LCB (`F-01`, `F-02`, `F-07`, `F-08`, `F-14`)<br>• Paired 16-fold walk-forward promotion protocol (`B0 -> A1 -> A2 -> A3`) |
| **Master Prompt 4** | Zero-Tolerance Code Reviewer & DQ Gatekeeper | [`PROMPT_04_CODE_AUDITOR_RESULTS.md`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/docs/specs/agent_specs/PROMPT_04_CODE_AUDITOR_RESULTS.md) | • **`VERDICT: FAIL`** on current repo state with 6 exact line-by-line surgical code replacements:<br>1. `src/qaggle/features.py:27-115` (unsigned `sol > 0` bug, `failed == 1` volume contamination, missing WSOL inversion, leaked `_curve_last_ts`)<br>2. `notebooks/kernels/starter2_kernel.py:27-60,127-133` & `tools/eval/starter2_features.py` (missing `base_token == WSOL` inversion)<br>3. `notebooks/kernels/starter2_kernel.py:148-156` & `tools/eval/starter2_features.py:166-174` (missing `day_start - 7200` embargo in reputation loop, `F-06`)<br>4. `notebooks/kernels/starter2_kernel.py:182` (missing `train_archive.csv` join)<br>5. `tools/eval/experiments/exp004_rep.py:185` (`is_test = 0` hardcoded on test rows)<br>6. `notebooks/kernels/starter2_kernel.py:210` (`sample_submission.csv` alignment & atomic write) |

---

## 2. Executive Synthesis Across All 4 Prompts

### 2.1 Why the Current Pipeline Plateaus at `19.77%` Precision (`+19.0` over 16 Folds, `-1.30` Live LB)
1. **Microstructure Sign Corruption (`Prompt 4` Defect 1 & 2):**
   - In `src/qaggle/features.py` and `tools/eval/experiments/exp004_rep.py`, using `sol > 0` to detect buys treats 100% of sells as buys (`sol` is unsigned).
   - In `starter2_features.py` and `notebooks/kernels/starter2_kernel.py`, checking `direction.str.startswith("B")` without inverting when `base_token == WSOL` misclassifies WSOL-base memecoin dumps as buys.
2. **Half the Reputation History Is Unused (`Prompt 4` Defect 4):**
   - `starter2_features.py` and `notebooks/kernels/starter2_kernel.py` load only `train.csv` (`17,911` rows) and ignore `train_archive.csv` (`20,537` rows), leaving 53% of resolved wallet/creator history on the table.
3. **Unobserved Cross-Venue Insider Dumps (`Prompt 2` Block B & `Prompt 3` Upgrade 1):**
   - High first-minute AMM volume (`amm_sol`) and price runup (`ret60`) conflate organic demand with curve whales dumping pre-migration inventory into retail AMM buyers (`curve_inventory_exit_share`).
4. **Unpenalized Seed Variance & Uncalibrated Tail Thresholds (`Prompt 1` & `Prompt 3` Upgrade 3):**
   - Taking the top 1% of raw scores (`Q = 1.0`) forces ~5.4 trades/day even when seed disagreement is high or the trailing calibration cohort is underwater.

### 2.2 Immediate Execution Order (Using the `docs/specs/agent_specs/` Task Contracts)
1. **Apply Audit Fixes (`TASK_01` + `Prompt 4` Replacements):** Fix WSOL inversion, `failed == 0` filtering, `_curve_last_ts` removal, and `day_start - 7200` reputation embargo across `src/qaggle/features.py`, `tools/eval/starter2_features.py`, and `notebooks/kernels/starter2_kernel.py`.
2. **Expand Causal Reputation to All 38,448 Tokens (`TASK_02` + `Prompt 2` Block A):** Join `train_archive.csv + train.csv` with Empirical-Bayes shrinkage (`prior = 5` for creators, `prior = 10` for top-15 AMM buyers weighted by $\sqrt{\text{buy\_sol}}$).
3. **Add Cross-Venue Inventory Exit, AMM Physics & Hawkes Potentials (`TASK_05` + `Prompt 2` Blocks B–D):** Add `curve_inventory_exit_share`, `curve_whale3_exit_share`, `pool_sol_needed_5x`, `ballistic_eta_5x`, and $O(N)$ Hawkes potentials.
4. **Enable Continuation Cascade + `SCRC-I` Abstention Gate (`TASK_03` + `Prompt 1` & `Prompt 3` Upgrades 2–3):** Gate entry on `s_LCB = mean(p) - 0.5 * std(p)` clearing the out-of-time `SCRC-I` cohort profitability hurdle ($\ge 20$ calibration analogues with positive shrunk PnL).
