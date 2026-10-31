# Frontier Agent Playbook: Steering to Win *Memecoins Pump or Dump* (Gold Medal Global Optima Edition)
> **Current state:** [`docs/status/CURRENT_STATE.md`](../../status/CURRENT_STATE.md) — champion (`EXP-018`), evidence, ranked roadblocks, and 5-Basin Global Optima roadmap. Where this document disagrees with it, `CURRENT_STATE.md` wins.


This playbook defines **what and how to ask ultra-intelligent frontier reasoning models** (e.g., **Gemini Argon / Pro**, **Fable**, **Claude 3.5 Opus**, **OpenAI o1/o3**) to architect, audit, escape local optima, and push past the **Gold Medal Cutoff** in the Kaggle competition `memecoins-pump-or-dump`.

---

## 1. Executive Context & Live Standings (2026-10-31, Revision 5.0)

To get a gold medal from a frontier model, you must feed it the **exact empirical reality of the battlefield**, not abstract generalities:

- **Competition Scale:** 287 teams on Kaggle, 134 teams in the Official Bot League. On Kaggle competitions with $< 500$ teams, **Gold Medal is strictly Top 10**!
- **Dual Leaderboard Cutoffs:**
  * **Official Telegram Bot League (`ranking_history.csv`, Score of Record):** Rank 1 (`quantative`) = **+126.91 SOL** · Rank 2 (`wukiwi`) = **+59.72 SOL** · Rank 3 (`zabojeb`) = **+50.10 SOL** · **Rank 10 (Gold Line) = +11.44 SOL** · Rank 20 = **+3.40 SOL** · Rank 50 = **−1.79 SOL**. Over 79% of bot-league teams are net negative (`−2,405.62 SOL` combined loss).
  * **Kaggle Public Sandbox LB (1 rotating day):** Rank 1 (`@voropaew`) = **+199.27 PnL** · Rank 2 (`Misha Shikhov`) = **+117.20 PnL** · **Rank 10 (Gold Line) = +31.38 PnL** · Rank 50 = **0.00 PnL**.
- **The Certified Two-Window Repo Baseline (`EXP-018` Champion):**
  * Policy: `score = rep_buyer_rate5 + 0.22 * rep_best_buyer_rate5`, threshold = `99.8th` percentile over 30-day training window, fixed `tp = 5`, gated by discrete causal trailing 24h market activity (`rec_r >= 0.04`, `min_mkt_hit5_24h=0.04`) and anti-Sybil Jito bundle filter (`bundled_buys_count <= 2.0`).
  * Walk-Forward Performance: **+26.06 SOL** over 37 embargoed daily folds (`24.49%` precision vs `21.28%` cold-day break-even, worst day **−2.00 SOL**), and **+2.40 SOL** on the 21 truly disjoint earlier folds (`2026-08-30 → 09-19`, `28.57%` precision, worst day **−1.00 SOL**, flipping `EXP-011`'s `−22.79 / −31.29 SOL` disjoint failure). Published kernel: `vijaikm/memecoins-early-buyer-reputation-policy` (`v5` ready / `v4` pinned, 51.1s CPU runtime).
- **Why `EXP-018` Is a Local Optimum Floor & How We Reach the Global Optimum (> +31.38 SOL):**
  1. **Harness Arm Collapse (`F-29`, Fixed in `EXP-019`):** Previously, all 5 `AlphaArm` structural kicks mutated `cfg` into the exact same un-gated `step_up_tp = 7.0` state without `min_mkt_hit5_24h = 0.04`, causing all 5 arms to collapse to a single candidate that scored `−0.20` on the disjoint window (`EXP-017`). Every arm is now anchored on the `EXP-018` floor and explores a distinct orthogonal basin.
  2. **Single-Signal Recall Ceiling (`R1`):** Top-8 early-buyer reputation sits dormant when smart money rotates into fresh burner wallets (`hist_n < 3`) or when organic runners are propelled by zero curve insider exits (`curve_inventory_exit_share <= 0.25`) + accelerating late-minute AMM buy flow (`a_late_buy_share >= 0.35`).
  3. **Single-Barrier Payoff Ceiling (`R2`):** Fixed `tp = 5` caps reward at `+3.70` per hit. Stepping up to `tp in {7, 10}` (`+5.70` to `+8.70` per hit) strictly when `min_mkt_hit5_24h >= 0.04`, `a_sol >= 180 SOL`, `bundled_buys_count <= 2.0`, and $P(\max_x \ge 7 \mid \max_x \ge 5) \ge 0.69$ unlocks `+5.0 to +10.0 SOL` in additional upside without breaking disjoint window sign consistency.
  4. **Homogeneous Miss Assumption (`R4`):** Conditioning entry and `tp` on expected miss recovery ($\mathbb{E}[\max(\text{final}_x - 1.3, -1) \mid \text{miss}] > -0.75$) and negative creator rug veto (`creator_rug_rate_shrunk <= 0.55`) lowers the effective break-even precision bar from `21.28%` to `~15.5%`.

```mermaid
flowchart TD
    subgraph FrontierBrain["Tier 1: Frontier Brain (Argon / Fable / o1 / Opus)"]
        F1["Prompt 1: Regime-Gated Multi-Barrier Option Math & Miss Recovery\nEscape fixed tp=5 ceiling; scale to tp in {7, 10} above EXP-018 floor"]
        F2["Prompt 2: Co-Buy PPMI Spectral Graph & Cross-Venue Exit Filter\nPropagate reputation to burner wallets & filter curve dumps"]
        F3["Prompt 3: S6E10 Multi-Pillar Consensus, EVT Tail & SCRC-I Gate\nCombine orthogonal basins without arm collapse (F-29)"]
        F4["Prompt 4: Zero-Tolerance 29-Point DQ & Anti-Collapse Auditor\nVerify batch invariance, 2h embargo, and disjoint 21f OOS > 0"]
    end

    subgraph Execution["Tier 2: 5-Basin Global Leap Engine & Flash Workers (uv run python)"]
        E1["src/qaggle/harness/global_leap.py (5 Non-Collapsing AlphaArms + UCB1 Elasticity Bandit + Pareto Archive)"]
        E2["tools/eval/subgroup_diagnostics.py & dormancy_monitor.py (Cohort & Dormancy Profiling)"]
        E3["tools/loop/neighborhood_search.py & merge_champion.py (EXP-018 Anchored Two-Window Assembler)"]
        E4["tools/checks/two_window_gate.py & promotion_gate.py (37f Primary + 21f Disjoint OOS Gate)"]
    end

    FrontierBrain -->|"Architects Formulas & Specs (TASK_01..TASK_08)"| Execution
    Execution -->|"Feeds Empirical Diagnostics & Logs"| FrontierBrain
```

---

## 2. Copy-Paste Master Prompts for Frontier Models (Argon / Fable / Opus / o1)

### Master Prompt 1: The Quantitative Strategist & Multi-Barrier Global Optima Modeler

```markdown
You are the Chief Quantitative Strategist for the live Solana algorithmic trading competition "Memecoins Pump or Dump" (slug: `memecoins-pump-or-dump`).

### Official Competition Contract & Payoff Matrix:
- Decision Clock: `t = mt + 60s` (exactly 60 seconds after AMM migration `mt`). One-token-one-decision.
- Action:
  * Abstain (`tp = 0`): Payoff = `0.00`
  * Enter (`tp in [3, 100]`):
    - If sustained `max_x >= tp` in `(mt + 60s, mt + 3660s]` (after trimming top `max(1%, 1)` trades):
      Payoff = `tp - 1.30`
    - Otherwise (missed target):
      Payoff = `max(final_x - 1.30, -1.00)`
- Break-Even Precision Under Cold Market Conditions (where misses floor at `-1.00`):
  * `tp = 3`: hit `+1.70`, break-even precision = `37.04%`
  * `tp = 5`: hit `+3.70`, break-even precision = `21.28%`
  * `tp = 7`: hit `+5.70`, break-even precision = `14.93%`
  * `tp = 10`: hit `+8.70`, break-even precision = `10.31%`

### Empirical Ground Truth & The Local-to-Global Optima Bottleneck:
1. Current Live Standings (2026-10-31):
   - Total teams: 287 on Kaggle (Gold Medal Top 10 cutoff = `+31.38`), 134 on the Official Bot League (Gold Medal Top 10 cutoff = `+11.44`, Top 20 = `+3.40`, Top 50 = `-1.79`).
2. Our Certified Champion Policy (`EXP-018`, `rep_buyer_regime_bundle_gated_tp5`):
   - `score = rep_buyer_rate5 + 0.22 * rep_best_buyer_rate5` (early-buyer Bayesian-shrunk reputation).
   - Fixed 30-day training threshold at 99.8th percentile, fixed `tp = 5`.
   - Gated by discrete causal trailing 24h market activity (`rec_r >= 0.04`) and anti-Sybil Jito bundle filter (`bundled_buys_count <= 2.0`).
   - Result: Walk-forward `+26.06 SOL` (37 folds, 24.49% precision, worst day `-2.00`), disjoint earlier OOS `+2.40 SOL` (21 folds `2026-08-30..09-19`, 28.57% precision, worst day `-1.00`, flipping `EXP-011`'s `-22.79` failure).
3. Falsified Local-Optima Traps (DO NOT REOPEN):
   - Continuous threshold scaling `(rec_r / base_r)^0.5` (`regime_adaptive=True`) degraded 37f CV to `+10.24` and disjoint OOS to `-7.35` (`EXP-017`). Keep the discrete `min_mkt_hit5_24h = 0.04` floor!
   - Un-gated step-up (`step_up_tp = 7.0` without `min_mkt_hit5_24h = 0.04`) scored `+36.36` on 37f CV but `-0.20` (20.0% precision) on disjoint OOS (`EXP-017`).

### Your Directives:
1. **Regime-Gated Conjunctive Multi-Barrier Step-Up (`Basin 2`):**
   Anchored on the `EXP-018` floor (`min_mkt_hit5_24h = 0.04` and `bundled_buys_count <= 2.0`), derive the exact conjunctive rule and conditional continuation probability $P(\max\_x \ge L \mid \max\_x \ge 5, x)$ for stepping up from $L=5$ (`+3.70`) to $L=7$ (`+5.70`) or $L=10$ (`+8.70`) on deep AMM pools (`a_sol >= 180 SOL`) so that BOTH 37f CV exceeds `+32.0 SOL` AND disjoint 21f OOS remains strictly `> +2.40 SOL`.
2. **Conditional Miss-Recovery Gate (`Basin 5`):**
   Formulate a regularized out-of-fold estimator for $\hat{m}(x, L) = \mathbb{E}[\max(\text{final\_x} - 1.30, -1.00) \mid \max\_x < L, x]$ using pool depth (`a_sol`), curve exit (`curve_inventory_exit_share`), and creator rug rate (`creator_rug_rate_shrunk`). Show how gating on $\hat{m}(x, 5) > -0.75$ increases net EV per trade without violating batch invariance.
3. **Selective Conformal Risk Control (`SCRC-I`):**
   Define a 5-seed epistemic lower-confidence-bound rule that abstains (`tp = 0`) whenever seed disagreement $\sigma(x)$ or low calibration analogue count ($N_{\text{analogue}} < 15$) threatens cold-day precision.
```

---

### Master Prompt 2: Causal Microstructure, Cabal Graph & Sybil Hunter (`Basins 1, 3 & 4`)

```markdown
You are a Solana On-Chain Microstructure Specialist & Graph Data Architect designing the high-alpha feature engine for `memecoins-pump-or-dump` to break out of the single-feature reputation local optimum (`EXP-018`).

### Critical Microstructure Invariants:
- `sol` is ALWAYS unsigned (`sol >= 0`). Direction lives in `direction` and inverts when `base_token == WSOL` (`F-20`).
- Reverted curve swaps (`failed == 1`) have zero executed volume (`F-20`).
- Ties at `ts_rel == 0.0` must use closed-form self-exclusion (`cum_sum() - own_term`), never `.shift(1)` (`F-21`).
- Every historical label lookup must satisfy `mt_past <= min(mt_curr - 3600, day_start - 7200)` (`F-03`, `F-06`).

### Your Directives:
Design vectorized Polars features that add orthogonal recall and precision on top of `rep_buyer_rate5 + 0.22 * rep_best_buyer_rate5`:
1. **Basin 4 — 30-Day Full-Breadth Roster & 1-Hop Burner Sybil Graph (`propagate_burner_reputation`):**
   How do we combine full-participant entry-minute buyer reputation (`breadth_reputation_features`) with 1-hop co-buy spectral transfer (`propagate_burner_reputation` + PPMI `TruncatedSVD`) so fresh burner wallets (`hist_n < 3`) co-buying with known elite wallets inherit shrunk positive reputation?
2. **Basin 1 — Cross-Venue Curve-to-AMM Inventory Exit & Creator Rug Veto:**
   Formulate `curve_inventory_exit_share` (fraction of bonding-curve accumulation dumped in the first 60s of AMM trading) and `creator_rug_rate_shrunk` (empirical-Bayes rate of creator launches closing at `final_x <= 0.30`). Derive exact exclusion thresholds that eliminate post-migration insider dumps.
3. **Basin 3 — Constant-Product AMM Physics & Late-Minute Hawkes Order Flow:**
   Combine constant-product SOL reachability ($\Delta \text{SOL}_L = R_{\text{SOL}}^{\text{eff}} (\sqrt{L}-1)$) with seconds 45–60 buy share (`a_late_buy_share >= 0.35`) and $O(N)$ Hawkes whale-to-retail excitation (`hawkes_whale_to_retail_excite`) to identify organic runners on active-regime days.
```

---

### Master Prompt 3: Non-Collapsing 5-Basin Global Optima Synthesizer (`playground-series-s6e10` × `quantum-circuit`)

```markdown
Review our Global Leap & Basin Hopping engine (`src/qaggle/harness/global_leap.py` and `tools/harness/run_global_leap_harness.py`) and synthesize a multi-pillar consensus policy that escapes the `EXP-018` local optimum (`+26.06 SOL` 37f / `+2.40 SOL` disjoint 21f) to cross the Gold Medal line (`> +31.38 SOL` 37f / `> +11.44 SOL` 14d Bot League).

### Anti-Collapse Requirement (`F-29`):
Ensure the 5 `AlphaArm` levers (`SYBIL_BUNDLE_GATE`, `MULTI_BARRIER_STEPUP`, `REGIME_ADAPTIVE`, `REPUTATION_BREADTH`, `ORTHOGONAL_CONSENSUS`) explore 5 mathematically distinct, non-collapsing basins anchored on `min_mkt_hit5_24h = 0.04` and `max_bundled_buys = 2.0`, and prove how `ParetoArchive.synthesize_consensus_expression` combines non-dominated score formulas without diluting tail precision below `24.5%`.
```

---

### Master Prompt 4: Zero-Tolerance Principal Code Auditor & 29-Point DQ Gatekeeper

```markdown
You are the Principal Security & Quantitative Code Auditor for the `memecoins-pump-or-dump` repository.
Audit the attached `git diff` against every binding rule in `AGENTS.md` and all 29 failure modes (`F-01` through `F-29`) in `docs/status/FAILURE_ATLAS.md`.

### 29-Point Failure Atlas & Anti-Local-Optima Checklist:
1. **Future / Label Leakage Checks (`F-03`, `F-06`, `F-13`):**
   - [ ] No feature uses swaps with `ts_rel > 60` or `ts > mt + 60s`.
   - [ ] Every historical outcome lookup enforces `mt_past <= min(mt_curr - 3600, day_start - 7200)`.
   - [ ] No raw timestamps or label helpers (`_maxx`, `_fx`, `_curve_last_ts`) enter model features.
2. **One-Token-One-Decision & Batch-Invariance Checks (`F-01`, `F-02`, `F-08`, `F-22`):**
   - [ ] ZERO test-day rankings (`rank`), test quantiles (`np.quantile(p_test)`), or `nlargest`.
   - [ ] Removing 20 rows from `test.csv` leaves every surviving token's `tp` 100% identical (`check_batch_invariance.py`).
3. **Microstructure & Calibration Checks (`F-20`, `F-21`, `F-23`, `F-25`, `F-27`):**
   - [ ] `sol` treated as unsigned; `direction` inverted on `base_token == WSOL`; `failed == 0` enforced on curve volume/price.
   - [ ] Closed-form self-exclusion (`cum_sum() - own_term`) used on tied timestamps (`ts_rel == 0.0`).
   - [ ] Logistic log-loss `fit_platt` used in logit space; explicit `--source fresh30` path verified.
4. **Two-Window & Anti-Collapse Checks (`F-28`, `F-29`):**
   - [ ] Discrete causal 24h regime gate (`min_mkt_hit5_24h >= 0.04`) and bundle gate (`bundled_buys_count <= 2.0`) preserved so disjoint 21f OOS (`2026-08-30 → 09-19`) is strictly positive (`>= +2.40 SOL`).
   - [ ] All 5 `AlphaArm` kicks produce distinct `(config, score_expr)` states (zero arm collapse).
```

---

## 3. Copy-Paste Prompts for Flash / Fast Worker Models (`TASK_01` – `TASK_08`)

Once a Tier-1 Frontier model (Argon / Fable / Opus / o1) has reviewed the architecture, dispatch implementation to fast **Tier-2 Flash models** (`Gemini Flash`, `Claude Haiku`, `Qwen 2.5 Coder`) using the atomic task specs in `docs/specs/agent_specs/`:

| Flash Task Spec | Target Files | Copy-Paste Flash Prompt |
|---|---|---|
| [`TASK_01_FIX_DIRECTION_AND_BUY_SELL_BUG.md`](TASK_01_FIX_DIRECTION_AND_BUY_SELL_BUG.md) | `src/qaggle/features.py`, `tools/eval/experiments/exp004_rep.py` | `"Read docs/specs/agent_specs/TASK_01_FIX_DIRECTION_AND_BUY_SELL_BUG.md and apply Steps 1-2 to fix unsigned sol direction, WSOL inversion, failed==0 separation, and F-25 buyer share normalization. Run the Section 3 verification commands."` |
| [`TASK_02_BUILD_CAUSAL_WALLET_REPUTATION.md`](TASK_02_BUILD_CAUSAL_WALLET_REPUTATION.md) | `src/qaggle/reputation.py` | `"Read docs/specs/agent_specs/TASK_02_BUILD_CAUSAL_WALLET_REPUTATION.md and implement the two-pointer causal creator and wallet reputation engine with 1h resolution lag + 2h day embargo and Empirical-Bayes shrinkage. Run the Section 3 self-tests."` |
| [`TASK_03_TWO_STAGE_LIGHTGBM_CASCADE.md`](TASK_03_TWO_STAGE_LIGHTGBM_CASCADE.md) | `src/qaggle/metric.py`, `tools/eval/cascade_model.py` | `"Read docs/specs/agent_specs/TASK_03_TWO_STAGE_LIGHTGBM_CASCADE.md and implement pnl_vectorized and the 5-seed two-stage LightGBM survival cascade with out-of-time hurdle calibration. Run the Section 3 verification commands."` |
| [`TASK_04_SELF_CONTAINED_KAGGLE_NOTEBOOK.md`](TASK_04_SELF_CONTAINED_KAGGLE_NOTEBOOK.md) | `notebooks/pipelines/submission_pipeline.py`, `notebooks/kernels/reputation_policy.py` | `"Read docs/specs/agent_specs/TASK_04_SELF_CONTAINED_KAGGLE_NOTEBOOK.md and verify the self-contained Kaggle submission pipeline with dynamic path discovery, atomic .tmp replacement, and all-zero fallback protection."` |
| [`TASK_05_FRONTIER_RESEARCH_ALPHA_MODULES.md`](TASK_05_FRONTIER_RESEARCH_ALPHA_MODULES.md) | `src/qaggle/features.py`, `src/qaggle/reputation.py`, `src/qaggle/ev_engine.py` | `"Read docs/specs/agent_specs/TASK_05_FRONTIER_RESEARCH_ALPHA_MODULES.md and implement cross-venue inventory exit, constant-product AMM physics, O(N) Hawkes potentials, PPMI+TruncatedSVD cabal embeddings, and the dual-critic SCRC-I engine."` |
| [`TASK_06_GOLD_MEDAL_REGIME_BURNER_AND_EVT_UPGRADE.md`](TASK_06_GOLD_MEDAL_REGIME_BURNER_AND_EVT_UPGRADE.md) | `src/qaggle/reputation.py`, `src/qaggle/ev_engine.py`, `tools/eval/wf_repcut.py`, `notebooks/kernels/reputation_policy.py`, `tests/test_alpha_modules.py` | `"Read docs/specs/agent_specs/TASK_06_GOLD_MEDAL_REGIME_BURNER_AND_EVT_UPGRADE.md and implement discrete 24h regime gating, propagate_burner_reputation, fit_evt_gpd_tail, gpd_tail_survival, competing_risks_step_up_tp, fit_platt_monotonic, and scrc_i_seed_gate. Run Section 3 verification."` |
| [`TASK_07_ZERO_DQ_26_POINT_AUDIT_FIXES.md`](TASK_07_ZERO_DQ_26_POINT_AUDIT_FIXES.md) | `tools/eval/wf_rep.py`, `tools/eval/wf_stage2.py`, `tools/eval/experiments/exp004_rep.py`, `tools/eval/wf_fast.py`, `tools/eval/full_pipeline.py`, `tools/eval/rep_sensitivity.py`, `src/qaggle/features.py` | `"Read docs/specs/agent_specs/TASK_07_ZERO_DQ_26_POINT_AUDIT_FIXES.md and apply the 4 Failure Atlas fixes (F-23 logistic Platt, F-25 non-creator buyer share, F-20 failed==0 Hawkes filter, and is_test=1 tagging). Run Section 3 verification."` |
| [`TASK_08_GLOBAL_OPTIMA_MULTI_PILLAR_BREAKTHROUGH.md`](TASK_08_GLOBAL_OPTIMA_MULTI_PILLAR_BREAKTHROUGH.md) | `src/qaggle/policy.py`, `src/qaggle/harness/global_leap.py`, `tools/harness/run_global_leap_harness.py`, `tools/harness/run_tree_search.py`, `tools/loop/neighborhood_search.py`, `tools/loop/merge_champion.py`, `tests/test_global_leap_harness.py`, `tests/test_policy_and_gates.py` | `"Read docs/specs/agent_specs/TASK_08_GLOBAL_OPTIMA_MULTI_PILLAR_BREAKTHROUGH.md and wire min_mkt_hit5_24h=0.04 into ReputationPolicyConfig, anchor all harnesses on EXP-018, and de-collapse the 5 AlphaArm structural kicks (F-29 fix). Run Section 3 verification."` |

---

## 4. Autonomous Global Leap & Basin Hopping Loop (`s6e10` × `quantum-circuit`)

To break out of the `EXP-018` local optimum (`+26.06 SOL` current 37f / `+2.40 SOL` disjoint 21f) into the 5 non-collapsing Global Optima basins, execute the integrated Global Leap suite:

```bash
# 1. Run S6E10 Subgroup & Cohort Friction Diagnostics
uv run python tools/eval/subgroup_diagnostics.py

# 2. Run Quantum-Circuit UCB1 Elasticity Bandit & Non-Collapsing 5-Basin Harness
uv run python tools/harness/run_global_leap_harness.py --cycles 6

# 3. Run Deep Orthogonal Tree Search (Root -> BR-A2 -> BR-G0 EXP-018 -> BR-G1/G2 Step-Up & Consensus)
uv run python tools/harness/run_tree_search.py

# 4. Run Santa/Quantum-Circuit Neighborhood Search & Two-Window Champion Assembler
uv run python tools/loop/neighborhood_search.py --max-evals 18
uv run python tools/loop/merge_champion.py
uv run python tools/harness/track_harness_impact.py
```
