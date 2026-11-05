# Comprehensive Investigation & Quantitative Promotion Gates Analysis

**Agent:** `teamwork_explorer` (`teamwork_explorer_survey_3`)  
**Date:** 2026-10-31 / 2026-11-01  
**Target Repository:** `memecoins-pump-or-dump`  
**Milestone:** Survey, Validation Infrastructure, Quantitative Promotion Gates, & Top 10 Roadmap Integration  
**Authoritative References:** `configs/competition.json`, `AGENTS.md`, `src/qaggle/metric.py`, `src/qaggle/windows.py`, `src/qaggle/policy.py`, `tools/checks/promotion_gate.py`, `tools/checks/two_window_gate.py`, `tools/checks/check_submission.py`, `tools/checks/check_pitfalls.py`, `tools/checks/check_batch_invariance.py`, `tools/checks/check_kernel_readiness.py`, `tools/loop/merge_champion.py`, `docs/status/CURRENT_STATE.md`, `docs/status/FAILURE_ATLAS.md`.

---

## Executive Summary

This report establishes the complete quantitative validation standard, execution invariants, and promotion framework for the Memecoins Pump or Dump Kaggle competition.

The objective of this competition is **sum PnL** over 14 unseen post-freeze daily trading windows (`2026-12-01` to `2026-12-14`). The official evaluation is executed by the competition host's automated Telegram bot (`@pumpfun_competition_bot`) re-running published Kaggle notebooks in a 4-core, CPU-only sandbox without internet access. Because the daily test window rotates continuously and single-day public leaderboards have high variance, local validation must enforce strict multi-window robustness.

The repository's validation system is anchored on three foundational pillars:
1. **The 37-Fold Primary Embargoed Walk-Forward CV Window (`2026-09-21` to `2026-10-27`):** 30-day training history with a strict 2-hour timestamp embargo (`day_start - 7200s`) ensuring zero future outcome leakage.
2. **The 21-Fold Truly Disjoint Earlier Window (`2026-08-30` to `2026-09-19`):** A historical bear-market regime used as an out-of-sample stress test to eliminate false-positive champions that overfit October momentum (`F-28`).
3. **Mechanical Invariance & Promotion Gates:** Requiring ex-best-day robustness (`ex_best1 >= 0`), active green day ratio (`>= 1/3`), realized precision above cold-day break-even (`21.28%` at `tp=5`), one-token-one-decision batch invariance, and a minimum architectural leap (`cv_delta >= +2.0 SOL`).

---

## 1. Code-Level Examination of Validation & Gate Infrastructure

### 1.1 Payoff Metric & Mathematics (`src/qaggle/metric.py`, `tools/eval/metric.py`)

The payoff per token is formally defined in `src/qaggle/metric.py:24-32`:

$$\text{PnL}(tp, \max_x, \text{final}_x) = \begin{cases} 0.0 & \text{if } tp = 0 \\ tp - 1.0 - 0.30 & \text{if } tp \in [3, 100] \text{ and } \max_x \ge tp \\ \max(\text{final}_x - 1.0 - 0.30, -1.0) & \text{if } tp \in [3, 100] \text{ and } \max_x < tp \end{cases}$$

Key mathematical properties:
- **Skip Option ($tp = 0$):** Yields identically $0.00$ SOL. This is a free capital preservation option. A policy that executes zero trades on a dead or toxic day suffers zero loss.
- **Transaction Friction:** Every trade incurs a fixed fee of $FEE = 0.30$ SOL.
- **Hit Payoff:** For $tp = 5.0$, a hit yields $5.0 - 1.0 - 0.30 = +3.70$ SOL. For $tp = 7.0$, a hit yields $7.0 - 1.0 - 0.30 = +5.70$ SOL. For $tp = 10.0$, a hit yields $10.0 - 1.0 - 0.30 = +8.70$ SOL.
- **Contractual Loss Floor:** The loss on a miss is bounded below by $LOSS\_FLOOR = -1.00$ SOL. If a token completely rugs ($\text{final}_x = 0$), the loss is $-1.00$ SOL (not $-1.30$).
- **Terminal Liquidity Softening:** If a token retains liquidity at the end of the 60-minute window (e.g. $\text{final}_x = 0.70$), the realized loss is $0.70 - 1.0 - 0.30 = -0.60$ SOL.

#### Break-Even Precision Calculation:
Under the conservative "cold day" assumption where all misses are total losses ($\text{loss} = -1.00$ SOL):

$$\mathbb{E}[\text{PnL}] = p \cdot (tp - 1.30) + (1 - p) \cdot (-1.00) \ge 0 \implies p \ge \frac{1.00}{tp - 0.30}$$

This yields the exact `COLD_BREAKEVEN` constants defined in `tools/checks/promotion_gate.py:45`:
- $tp = 3.0 \implies p \ge 1 / 2.70 = 37.04\% \approx \mathbf{37.0\%}$
- $tp = 4.0 \implies p \ge 1 / 3.70 = 27.03\% \approx \mathbf{27.0\%}$
- $tp = 5.0 \implies p \ge 1 / 4.70 = 21.2766\% \approx \mathbf{21.28\%}$
- $tp = 7.0 \implies p \ge 1 / 6.70 = 14.925\% \approx \mathbf{14.9\%}$
- $tp = 10.0 \implies p \ge 1 / 9.70 = 10.309\% \approx \mathbf{10.3\%}$
- $tp = 15.0 \implies p \ge 1 / 14.70 = 6.802\% \approx \mathbf{6.8\%}$

Empirical verification via `tools/eval/baseline.py`:
- `train.csv tp=0: sumPnL=0.00`
- `train.csv tp=3: sumPnL=-8766.50`
- `train.csv tp=5: sumPnL=-9698.22`
- `train.csv tp=10: sumPnL=-10333.90`
A naive fixed-tp strategy without selectivity loses ~9,700 SOL because baseline token success rates are only ~4–5%. Extreme selectivity and adherence to the cold break-even precision bar are non-negotiable.

---

### 1.2 Promotion Gate Specification (`tools/checks/promotion_gate.py`)

`tools/checks/promotion_gate.py` implements a mechanical 9-point checklist. A candidate policy that fails any check is immediately rejected and cannot replace the champion:

1. **Total Walk-Forward PnL:** $\text{total} > 0$. The strategy must be net profitable over the primary walk-forward folds.
2. **Ex-Best-1-Day Robustness:** $\text{ex\_best1} = \text{total} - \max(\text{day\_pnl}) \ge 0$. Mitigates `F-04` (fat-tail champion where a single outlier day carries 100% of the PnL).
3. **Green Active Days Ratio:** $\text{green\_active} \ge \frac{\text{active\_days}}{3}$. At least 33.3% of the days on which the policy took at least one trade must yield strictly positive PnL ($\text{pnl} > 0$). (Days with 0 takes are not counted against this ratio).
4. **Minimum Active Days:** $\text{active\_days} \ge 5$. The policy must not trade on only 1 to 4 days.
5. **Worst-Day Drawdown Limit:** $\text{worst} \ge -|\text{worst\_day\_takes}|$. No single day may lose more than 1.0 SOL per token taken (preventing anomalous accounting or un-floored losses).
6. **Realized Precision vs. Cold-Day Break-Even:** $\text{precision} \ge \text{COLD\_BREAKEVEN}[tp]$ (e.g. $\ge 21.28\%$ at $tp=5$). The strategy's edge cannot rely on misses happening to be shallow in a benign period.
7. **Sufficient Evidence (Takes):** $\text{takes} \ge 30$.
8. **Sufficient Evidence (Hits):** $\text{hits} \ge 5$.
9. **Out-of-Sample (OOS) Replication:** An OOS window must be supplied, satisfying $\text{oos.total} > 0$ and $\text{oos.ex\_best1} \ge 0$.

---

### 1.3 Two-Window Replication Gate (`tools/checks/two_window_gate.py`)

Created to resolve Pending Task `P-02` and prevent promotion of candidates whose PnL flips sign between market regimes (`F-28`):
- **Canonical Windows (`src/qaggle/windows.py`):**
  - Primary Window: Last 37 labeled days (`2026-09-21` to `2026-10-27`).
  - Disjoint Earlier Window: 21 labeled days immediately preceding the primary window (`2026-08-30` to `2026-09-19`).
  - Minimum total labeled days required: $37 + 21 = 58$ days.
- **Two-Window Consistency Invariants:**
  - $\text{recent.total} > 0.0$ AND $\text{earlier.total} > 0.0$.
  - No sign flip: $(\text{recent.total} > 0.0) == (\text{earlier.total} > 0.0)$.
  - $\text{recent.ex\_best1} \ge 0.0$ AND $\text{earlier.ex\_best1} \ge 0.0$.
  - Precision $\ge \text{COLD\_BREAKEVEN}[tp]$ on **both** windows.
  - Multi-seed consistency: If per-seed totals are provided, at least 66% of evaluated seeds must produce positive PnL ($\text{pos\_frac} \ge 0.66$).

---

### 1.4 Submission Schema & Freshness Gate (`tools/checks/check_submission.py`, `src/qaggle/package.py`)

Ensures submission compliance and protects against daily rotation failures (`F-17`, `P-08`):
- **Header:** Exact match `['mint', 'tp']`.
- **Mint Integrity:**
  - Row count must exactly match `sample_submission.csv` (len = expected mints).
  - No duplicate mints allowed.
  - No unknown mints; all expected mints must be present.
- **Decision Domain:**
  - Every `tp` must be a valid, finite number.
  - Domain constraint: $tp \in \{0\} \cup [3.0, 100.0]$. Values in $(0, 3)$ or $> 100$ or NaN trigger immediate failure.
- **Rotating Freshness Audit (`check_data_freshness`):**
  - Compares the `mtime` of `sample_submission.csv` and `test.csv` against the newest `day_*_all_swaps.parquet`.
  - Emits `STALE DATA WARNING` if the CSVs lag the newest tape. Because the Kaggle test set rotates daily, running against stale CSVs produces `SubmissionStatus.ERROR` ("N rows but M expected").

---

### 1.5 Pitfall Gate (`tools/checks/check_pitfalls.py`)

Scans `tools/`, `src/`, and `notebooks/` for anti-patterns and rules violations:
- `rank\s*\(\s*pct`: Detects test-batch percentile ranking (violates one-token-one-decision).
- `nlargest\s*\(\s*\d+`: Detects best-N-per-day selection (strictly banned by Competition Rule 4).
- `StandardScaler.*fit.*test|fit.*test.*transform`: Detects test-set fitted scaling.
- `requests\.get|urllib\.request|socket\.|explorer|rpc`: Detects internet connectivity, blockchain explorers, or Solana RPC calls.
- `pickle\.load|torch\.load.*\.pt|joblib\.load`: Detects pre-trained model weights.
- `base64\.b64decode`: Detects obfuscated weight blobs or code payloads.

---

### 1.6 Batch Invariance Audit (`tools/checks/check_batch_invariance.py`)

Mechanically enforces the one-token-one-decision principle (`F-08`):
- Refits the model once on training data.
- Scores the full test set: $\mathbf{tp}_{\text{full}} = \text{decide}(\text{model}(\text{TE}))$.
- Selects a random subset with 20 tokens removed: $\text{TE}_{\text{sub}} = \text{TE} \setminus \{20 \text{ rows}\}$.
- Scores the subset: $\mathbf{tp}_{\text{sub}} = \text{decide}(\text{model}(\text{TE}_{\text{sub}}))$.
- Assertion: For every surviving token $i \in \text{TE}_{\text{sub}}$, requires $\mathbf{tp}_{\text{full}}[i] == \mathbf{tp}_{\text{sub}}[i]$.
- Any feature or logic that computes test-set mean, standard deviation, rank, or quantile will fail this assertion immediately.
- Verified locally:
  ```
  tokens: full=369 subset=349 | takes full=0 subset=0
  PASS: every surviving token's tp is unchanged after removing 20 tokens (batch invariant)
  ```

---

### 1.7 Kernel Readiness Gate (`tools/checks/check_kernel_readiness.py`)

Audits candidate kernels before submission to Kaggle or the Telegram bot:
- **Determinism:** Runs the pipeline twice under a fixed seed (`PIPELINE_SEED=123`) and requires byte-identical submission files (`hashlib.sha256(file_a) == hashlib.sha256(file_b)`).
- **Mint & Domain:** Runs `check_submission.py` and verifies mint set and $tp \in \{0\} \cup [3, 100]$.
- **Pitfall Scan:** Runs `check_pitfalls.py`.
- **Runtime Budget:** Verifies total execution time is under the 1-hour bot budget (default safety timeout: 1800s).

---

## 2. Complete Taxonomy of Failure Modes (`F-01` through `F-29`)

The repository's failure atlas documents 29 distinct operational and statistical failure modes. The critical failures governing validation design include:

| ID | Failure Mode | Symptom | Root Cause | Mechanical Countermeasure |
|---|---|---|---|---|
| **F-01** | Per-day top-N ranking | Policy changes if unrelated tokens removed; craters on unseen days | Violates one-token-one-decision; test-set rank leakage | `check_batch_invariance.py` and `check_pitfalls.py` banning `nlargest`/`rank` |
| **F-02** | Evaluation-day threshold tuning | Tiny public score, negative on unseen bot days | Threshold fitted on evaluation-day scores | Thresholds derived strictly from training window (`wf_repcut.py`) |
| **F-03** | Future leakage in features | Artificially inflated CV (+2000 SOL) | Trades beyond `snapshot + 60s` included in aggregates | Causal cutoff at `snapshot + 60s`; cumulative windows only |
| **F-04** | Fat-tail champion | Positive walk-forward sum, but single day makes 100% of PnL | Top-day concentration in trading outcomes | `ex_best1 >= 0` check in `promotion_gate.py` |
| **F-06** | History spill across day boundaries | Wallet stats computed with day's own future outcomes | Missing timestamp embargo | Strict embargo cutoff: outcome `mt <= day_start - 7200` |
| **F-08** | Batch-dependent normalization | First-token prediction changes when subsequent tokens removed | Feature engine computed test-day aggregates (`z-score`) | `check_batch_invariance.py` assertion |
| **F-17** | Stale champion CSV after rotation | `main.py` fails with row count/mint errors | `test.csv` rotates daily on Kaggle | `check_data_freshness()` in `package.py`; regenerate baseline |
| **F-20** | Dead reputation block (single-day roster) | `rep_known_share == 0.0` for 14 straight days; features constant | Passed only evaluation day's roster instead of historical union | Pass trailing 30-day union roster to feature builder |
| **F-21** | `shift(1)` over tied timestamps | Feature values change based on row order; invariance fails | Multiple swaps with `ts_rel == 0.0` in event stream | Use self-exclusion (`cum_sum() - own_term`) instead of `shift(1)` |
| **F-23** | Least-squares Platt scaling in probability space | Probabilities collapse to ~0.5; precision 0.000 | `y ~ a*z + b` fitted in prob space then passed to sigmoid | Fit Platt coefficients via logistic log-loss (`fit_platt`) |
| **F-27** | CLI source flag fall-through | `--source fresh30` silently used cached full-history frame | Flag accepted by argparse but not branched in loader | Explicit path mapping + tests proving frames differ |
| **F-28** | Two-window sign flip & bear drought collapse | EXP-011 scored +31.86 recent but **-31.29** on disjoint earlier window | Unconditioned trading during low-base-rate bear periods (<4% 5x) | Causal 24h market gate (`rec_r >= 0.04`) + bundle gate (`<= 2.0`) in EXP-018 |
| **F-29** | Global-leap arm collapse to identical local optimum | All 5 arms converged to identical un-gated `tp=7` candidate (`-0.20` disjoint) | `apply_structural_kick` overwrote arm configs without regime floor | Anchored all arms on EXP-018 safe floor; deduplicated `(config, score_expr)` |

---

## 3. Exact Quantitative Promotion Standards

To replace an incumbent champion in `CHAMPION.json`, an experimental candidate must clear the following **10 Quantitative Gates**:

```
+----------------------------------------------------------------------------------------------------+
|                                    CANDIDATE PROMOTION GATE                                        |
+----------------------------------------------------------------------------------------------------+
|  1. Primary CV PnL:        sum(PnL) > 0 over 37 embargoed folds (2026-09-21 -> 2026-10-27)         |
|  2. Disjoint OOS PnL:      sum(PnL) > 0 over 21 disjoint folds (2026-08-30 -> 2026-09-19)          |
|  3. Primary Ex-Best-1:     Primary total - max(single_day_pnl) >= 0.00 SOL                         |
|  4. Disjoint Ex-Best-1:    Disjoint total - max(single_day_pnl) >= 0.00 SOL                        |
|  5. Active Green Days:     green_active_days >= (active_days / 3) and active_days >= 5             |
|  6. Cold Breakeven Prec:   realized_precision >= COLD_BREAKEVEN[tp] (21.28% at tp=5, 14.93% at tp=7)|
|  7. Statistical Evidence:  takes >= 30 and hits >= 5                                               |
|  8. Drawdown Bound:        worst_day >= -worst_day_takes and worst_day >= -2.00 SOL                |
|  9. Batch Invariance:      100% token decision invariance under random test subset deletion        |
| 10. Architectural Leap:    Primary CV delta >= +2.00 SOL over incumbent on identical frame/window  |
+----------------------------------------------------------------------------------------------------+
```

### Detailed Parameter Standards:

1. **Embargoed Walk-Forward Window:**
   - Primary evaluation folds: $N = 37$ days.
   - Training history length: $\tau_{\text{train}} = 30$ days ($2,592,000$ seconds).
   - Timestamp embargo: $\tau_{\text{embargo}} = 7,200$ seconds (2 hours) before scoring day start (`mt <= day_start - 7200`). This ensures all tokens migrating up to 23:00 on day $d-1$ have resolved their 60-minute post-migration evaluation window.
   - Threshold calibration: Quantiles computed over resolved training tokens within $[day\_start - 30d, day\_start - 2h]$. Calibration slice: last 5 days of training window used for Platt scaling.
2. **Disjoint Earlier Window Replication:**
   - 21 days from `2026-08-30` to `2026-09-19`.
   - Must achieve strictly positive PnL ($\text{total} > 0$) and $\text{ex\_best1} \ge 0$.
   - Why critical: 5x base rate during this period was $3.54\%$ vs $5.70\%$ in October. Any policy lacking causal market regime gating will over-trade and incur severe drawdowns.
3. **Ex-Best-1-Day Robustness:**
   - $\sum_{i \ne \text{best}} \text{PnL}_i \ge 0.00$. If removing the single highest-earning day turns net PnL negative, the result is considered an artifact of variance.
4. **Active Green Days Ratio:**
   - Active trading days are defined as days where $\text{takes} > 0$.
   - Requirement: $\text{green\_active} \ge \frac{\text{active\_days}}{3}$.
   - Siting out dead days ($\text{takes} = 0, \text{pnl} = 0$) is treated as neutral capital preservation, not a lost day.
5. **Realized Precision vs. Cold Breakeven:**
   - At $tp = 5$: Precision must be $\ge 21.28\%$.
   - At $tp = 7$: Precision must be $\ge 14.93\%$.
   - At $tp = 10$: Precision must be $\ge 10.31\%$.
6. **Drawdown Bounds:**
   - Worst single-day loss must not exceed the number of takes on that day ($\text{worst} \ge -\text{takes}$).
   - The operational benchmark established by EXP-018 limits worst single-day loss to $\ge -2.00$ SOL across all 58 evaluated folds.
7. **Batch Invariance Check:**
   - Passing `tools/checks/check_batch_invariance.py` with zero discrepancies between full test evaluation and subset evaluation.
8. **Multi-Seed Stability:**
   - Evaluated across at least 3 seeds (e.g. 42, 7, 123).
   - $\ge 66\%$ of seeds must be strictly positive.
   - Seed standard deviation must be smaller than the performance delta over the incumbent.
9. **Architectural Leap Requirement (`LEAP_MIN_DELTA`):**
   - Enforced by `tools/loop/merge_champion.py:46`.
   - The candidate must achieve $\Delta_{\text{CV}} \ge +2.00$ SOL over the incumbent re-measured on the exact same frame and window. Local micro-tuning ($+0.1$ SOL) is rejected to avoid churn and overfitting.

---

## 4. Competition Execution Invariants

All submitted pipelines and Kaggle kernels must satisfy the strict execution sandbox constraints defined in `configs/competition.json`:

1. **Pure CPU Execution (No GPU):**
   - Sandbox environment: 4 CPU cores, 31 GB RAM.
   - Accelerator availability: None. Any script or library that requires CUDA, MPS, or GPU initialization will fail.
2. **Strict Time Budget (< 1h Wall-Clock):**
   - The official Telegram evaluation bot executes the notebook over 14 daily test sets within a 1-hour total wall-clock allocation.
   - Safe operational budget: Notebook must complete in $\le 1800$ seconds (30 minutes) on local 4-core CPU, allowing a $2\times$ safety margin for Kaggle virtualization overhead.
   - Efficient computation:
     - Use Polars lazy execution and vectorized expressions for swap aggregations.
     - Avoid per-trade Python `for` loops.
     - LightGBM inference configured with `n_jobs=4`.
3. **No External Internet Access:**
   - Network access is disabled (`internet=False`).
   - No Solana RPC calls, no requests to `api.pump.fun`, `solscan.io`, `birdeye.so`, or any web endpoints.
   - All feature extraction must be computed strictly from the competition tape files attached to the environment.
4. **Self-Contained Training (No Pre-Trained Weights):**
   - Models must be fitted from scratch inside the run using the provided training data (`train.csv`, `pumpfun_token_creation.csv`, and daily swap parquets).
   - Embedding external `.pkl`, `.pt`, `.joblib`, `.bin`, or base64-encoded weight blobs is an explicit rule violation that will result in prize disqualification during code audit. Hyperparameter constants are permitted.
5. **Causal Decision Integrity (No Future Lookahead):**
   - Entry price is fixed at the last trade executed at or before `migration + 60s`.
   - No features may use trades occurring after `migration + 60s`.
   - Decision for token $i$ must be completely causal and independent: token $i$'s decision cannot depend on subsequent tokens, the total number of tokens in the test set, or whole-day distribution statistics.

---

## 5. Integration of Quantitative Gates into the Top 10 Roadmap

To progress from the certified local optimum (`EXP-018`: `+26.06 SOL` 37f CV / `+2.40 SOL` disjoint OOS) to the Gold Medal Top 10 target (`> +31.38 SOL` Kaggle LB / `> +11.44 SOL` 14-day Bot League), the 5 orthogonal basins must be developed in phased work packages. Each phase is bound by explicit entry criteria, execution standards, and promotion gates:

```mermaid
flowchart TD
    subgraph P1["Phase 1: Anti-Sybil Bundle & Exit Gate (Basin 1)"]
        P1_Req["Add curve_inventory_exit_share <= 0.25 & creator_rug_rate <= 0.55"]
        P1_Gate["Gate: CV >= +28.0 SOL | OOS >= +2.50 SOL | Worst Day >= -1.50 SOL"]
    end

    subgraph P2["Phase 2: Multi-Barrier Asymmetric Step-Up (Basin 2)"]
        P2_Req["Add tp=7 step-up at 99.92th pct on a_sol >= 180 & P(7|5) >= 0.69"]
        P2_Gate["Gate: CV >= +31.50 SOL | OOS >= +3.00 SOL | Leap Delta >= +2.0 SOL"]
    end

    subgraph P3["Phase 3: Causal Regime Gating & Late Flow (Basin 3)"]
        P3_Req["Keep rec_r >= 0.04 | Add a_late_buy_share >= 0.35 & Hawkes excite"]
        P3_Gate["Gate: Active recall >= 6 takes/20f | Precision >= 23.0% | Zero drought takes"]
    end

    subgraph P4["Phase 4: Network Reputation Breadth (Basin 4)"]
        P4_Req["30d full participant roster + 1-hop burner co-buy PPMI SVD propagation"]
        P4_Gate["Gate: rep_known_share > 0.70 | CV >= +33.0 SOL | OOS >= +4.00 SOL"]
    end

    subgraph P5["Phase 5: Multi-Pillar Consensus & Miss Critic (Basin 5)"]
        P5_Req["S6E10 Pareto consensus + miss-recovery critic E[loss|miss] > -0.75 + SCRC-I"]
        P5_Gate["Gate: CV > +35.0 SOL | OOS > +5.00 SOL | 14d Bot > +11.44 SOL | PBO < 0.20"]
    end

    subgraph P6["Phase 6: Kernel Hardening & Bot Pinning"]
        P6_Req["check_kernel_readiness.py | Determinism audit | Runtime < 1800s"]
        P6_Gate["Action: Kaggle push v7/v8 | Telegram bot /use v7 | Verify main.py"]
    end

    P1 --> P2 --> P3 --> P4 --> P5 --> P6
```

### Phase-by-Phase Quantitative Gates:

#### Phase 1: Anti-Sybil Bundle Filter & Cross-Venue Exit Veto (`Basin 1: SYBIL_BUNDLE_GATE`)
- **Mathematical Hypothesis:** Bonding curve accumulators wash-trade pre-migration and dump immediately post-migration into the AMM. Filtering `bundled_buys_count <= 2.0`, `curve_inventory_exit_share <= 0.25`, and vetoing repeat rug creators (`creator_rug_rate_shrunk <= 0.55`) eliminates the toxic insider cohort identified in subgroup diagnostics (`PnL/take = -0.608 SOL`).
- **Required Gate Metrics:**
  - 37-fold Walk-Forward CV: $\ge \mathbf{+28.00\text{ SOL}}$
  - 21-fold Disjoint OOS: $\ge \mathbf{+2.50\text{ SOL}}$
  - Realized Precision: $\ge \mathbf{26.5\%}$ (vs 21.28% cold bar)
  - Worst Single-Day Loss: $\ge \mathbf{-1.50\text{ SOL}}$ (improved from $-2.00$ SOL)
  - Invariance: 100% batch invariant via `check_batch_invariance.py`

#### Phase 2: Multi-Barrier Asymmetric Payoffs & Continuation Step-Up (`Basin 2: MULTI_BARRIER_STEPUP`)
- **Mathematical Hypothesis:** When a token reaches $5\times$ in a deep AMM liquidity pool ($a\_sol \ge 180$ SOL) with clean bundle structure, empirical continuation $P(\max_x \ge 7 \mid \max_x \ge 5) \ge 0.695$. Stepping up from $tp = 5$ ($+3.70$ SOL) to $tp = 7$ ($+5.70$ SOL) captures $+2.00$ SOL of extra surplus per winner without reducing hit precision below the $14.93\%$ breakeven threshold.
- **Required Gate Metrics:**
  - 37-fold Walk-Forward CV: $\ge \mathbf{+31.50\text{ SOL}}$ (crossing the Kaggle Top 10 bar)
  - 21-fold Disjoint OOS: $\ge \mathbf{+3.00\text{ SOL}}$ (preventing the un-gated collapse observed in EXP-017)
  - Architectural Leap Delta: $\Delta_{\text{CV}} \ge \mathbf{+2.00\text{ SOL}}$ over incumbent on the same frame
  - Conditional Continuation: Fitted $P(\max_x \ge 7 \mid \max_x \ge 5) \ge 0.69$

#### Phase 3: Discrete Causal 24h Regime Gating & Late Order-Flow Acceleration (`Basin 3: REGIME_ADAPTIVE`)
- **Mathematical Hypothesis:** Continuous threshold scaling (`regime_adaptive=True`) failed on the disjoint bear window (scoring $-7.35$ SOL) because score distribution shift is non-linear. Replacing it with the discrete causal gate ($\text{min\_mkt\_hit5\_24h} = 0.04$) paired with late-minute AMM order-flow acceleration ($a\_late\_buy\_share \ge 0.35$ and Hawkes self-excitation) captures organic community runners on active days while maintaining complete dormancy during bear droughts.
- **Required Gate Metrics:**
  - Active Regime Recall: $\ge 6$ takes over the trailing 20 folds
  - Active Precision: $\ge \mathbf{23.0\%}$
  - Bear Drought Preservation: Exactly $0$ takes and $0.00$ SOL loss during 14 drought folds in the disjoint window
  - Invariance: No test-set lookahead in computing 24h trailing base rates (`mt <= cutoff - 7200`)

#### Phase 4: Full-Participant Network Reputation & 1-Hop Burner Propagation (`Basin 4: REPUTATION_BREADTH`)
- **Mathematical Hypothesis:** Smart traders rotate into fresh burner wallets ($n < 3$), causing top-8 buyer lists to miss active cabals. Expanding to all first-minute AMM participants (`breadth_reputation_features`) and applying 1-hop co-buy spectral reputation transfer (`propagate_burner_reputation` with PPMI TruncatedSVD) restores wallet coverage.
- **Required Gate Metrics:**
  - Reputation Coverage: $\text{rep\_known\_share} > \mathbf{0.70}$ across all folds
  - 37-fold Walk-Forward CV: $\ge \mathbf{+33.00\text{ SOL}}$
  - 21-fold Disjoint OOS: $\ge \mathbf{+4.00\text{ SOL}}$
  - Realized Precision: $\ge \mathbf{28.0\%}$

#### Phase 5: Multi-Pillar Orthogonal Consensus & Miss-Recovery Critic (`Basin 5: ORTHOGONAL_CONSENSUS`)
- **Mathematical Hypothesis:** Synthesizing distinct Pareto-optimal score pillars (`ParetoArchive.synthesize_consensus_expression`) with a conditional miss-recovery critic ($\mathbb{E}[\max(\text{final}_x - 1.3, -1) \mid \text{miss}] > -0.75$) and 5-seed Selective Conformal Risk Control (`SCRC-I`) ensures robust out-of-distribution performance.
- **Required Gate Metrics:**
  - 37-fold Walk-Forward CV: $\ge \mathbf{+35.00\text{ SOL}}$
  - 21-fold Disjoint OOS: $\ge \mathbf{+5.00\text{ SOL}}$
  - 14-day Bot League Target: $\ge \mathbf{+11.44\text{ SOL}}$ (Top 10 Gold Medal threshold)
  - Probability of Backtest Overfitting (CSCV PBO): $\mathbf{PBO < 0.20}$
  - Multi-Seed Conformal Lower Confidence Bound: $\text{LCB}_{90\%} > 0.00$ SOL across 5 seeds

#### Phase 6: Production Kernel Packaging & Pinned Bot Promotion
- **Mathematical Hypothesis:** Code running in local development must execute deterministically in the Kaggle Linux container and Telegram bot environment without exceeding resource limits.
- **Required Gate Metrics:**
  - Determinism: Byte-identical output across consecutive runs (`check_kernel_readiness.py`)
  - Runtime Budget: Total execution time $\le \mathbf{1800\text{ seconds}}$ on 4-core CPU
  - Clean Checker: `check_submission.py` and `check_pitfalls.py` return 0 exit code
  - Host Deployment: Push published notebook via Kaggle API, send `/use <version>` to `@pumpfun_competition_bot`, and verify `main.py` reports clean manifest.

---

## 6. Verification and Audit Checklist

Before declaring any roadmap phase or model promotion complete, the engineer must execute the following canonical verification commands:

```bash
# 1. Metric selftest and unit tests (111+ tests green)
uv run python tools/eval/metric.py --selftest
uv run pytest

# 2. Batch invariance audit (mechanical one-token-one-decision check)
uv run python tools/checks/check_batch_invariance.py

# 3. Pitfall scanner (no rank, no internet, no test scaling, no embedded weights)
uv run python tools/checks/check_pitfalls.py --file configs/competition.json

# 4. Two-window and promotion gate audit across primary (37f) and disjoint (21f) windows
uv run python tools/checks/two_window_gate.py --recent scratch/cand_curr_agg.csv --earlier scratch/cand_disjoint_agg.csv
uv run python tools/checks/promotion_gate.py --results scratch/cand_curr_agg.csv --oos scratch/cand_disjoint_agg.csv

# 5. Component assembler and leap threshold verification
uv run python tools/loop/merge_champion.py

# 6. Kernel readiness and determinism test
uv run python tools/checks/check_kernel_readiness.py --max-days 2

# 7. Final champion manifest audit
uv run python main.py
```
