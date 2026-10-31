# Master Strategy & Execution Runbook: Gold Medal & Top-10 Leaderboard Path (Revision 5.0 — Global Optima Edition)
> **Current state:** see [`docs/status/CURRENT_STATE.md`](../status/CURRENT_STATE.md) — champion, evidence, ranked roadblocks, next steps. This document is the tactical Top-10 / Gold Medal runbook; where it disagrees with CURRENT_STATE, CURRENT_STATE wins.

**Target Competition:** Memecoins Pump or Dump (`memecoins-pump-or-dump`)  
**Target Rank:** Top 10 / Gold Medal (`> +31.38 SOL` Kaggle LB · `> +11.44 SOL` 32d / `> +6.50 to +11.50 SOL` 14d Official Telegram Bot League)  
**Active Certified Champion:** `EXP-018` (`rep_buyer_regime_bundle_gated_tp5`: **+26.06 SOL** 37f CV / **+2.40 SOL** disjoint 21f OOS)  
**Scoring Window:** 14 unseen post-freeze days (`2026-12-01` to `2026-12-14`)  
**Last Updated:** `2026-10-31` (Revision 5.0)

---

## 1. Executive Summary & The Gold Medal Math

The public Kaggle leaderboard displays only **one rotating 24-hour test day** (where Top 10 is **+31.38 SOL**). However, official competition prizes and medals are awarded exclusively by the organizers' automated Telegram bot (`@pumpfun_competition_bot`) re-running pinned notebooks over **14 unseen daily windows** (`2026-12-01` to `2026-12-14`).

### Mathematical Requirements for Gold Medal / Top 10:
- **14-Day Cumulative Target:** **+6.50 to +11.50+ SOL** on the 14-day bot evaluation window (and **> +31.38 SOL** over the 37-fold walk-forward benchmark, with **≥ +4.00 SOL** on the 21-fold disjoint earlier window).
- **Payoff Structure:**
  - $tp = 0 \to 0.00$ payoff (Skip — free capital preservation option).
  - $tp = 5 \to +3.70$ on hit, $\approx -0.85$ to $-1.00$ on miss. Cold-day break-even precision is **$21.28\%$**.
  - $tp = 7 \to +5.70$ on hit, $\approx -0.85$ to $-1.00$ on miss. Cold-day break-even precision is **$14.93\%$** (step-up over $tp=5$ requires conditional continuation $P(\max_x \ge 7 \mid \max_x \ge 5) \ge 69.5\%$).
  - $tp = 10 \to +8.70$ on hit, $\approx -0.90$ to $-1.00$ on miss. Cold-day break-even precision is **$10.31\%$**.
- **Why Local Parameter Tweaking Plateaus at `+26.06 SOL` (`F-29` Diagnosis):**
  - **EXP-018** (`rep_buyer_rate5 + 0.22 * rep_best_buyer_rate5`, `q = 0.998, tp = 5`, gated by causal 24h market 5x rate `rec_r >= 0.04` and Jito bundle count `bundled_buys_count <= 2.0`) solved the Two-Window Sign Flip (`F-28`), flipping the disjoint 21-fold window from `−31.29 SOL` to **+2.40 SOL** (`28.57%` precision, worst day `−1.00 SOL`) and achieving **+26.06 SOL** on 37 current folds (`24.49%` precision, worst day `−2.00 SOL`).
  - However, fixed `tp = 5` caps every runner at `+3.70 SOL`, top-8 buyer lists miss rotating 1-hop burner wallets, and previously (`F-29`) the Global Leap harness mutated all 5 `AlphaArm` levers to an un-gated `step_up_tp = 7.0` state without `min_mkt_hit5_24h = 0.04`.
  - **In Revision 5.0 (`EXP-019`), `src/qaggle/policy.py` and `src/qaggle/harness/global_leap.py` are unified on the `EXP-018` floor (`min_mkt_hit5_24h = 0.04`, `max_bundled_buys = 2.0`), unlocking 5 non-collapsing Global Optima basins.**

---

## 2. The 5 Non-Collapsing Global Optima Basins (`TASK_08` Architecture)

```mermaid
flowchart TD
    Floor["EXP-018 Certified Floor\nscore = rep_buyer_rate5 + 0.22 * rep_best_buyer_rate5\nmin_mkt_hit5_24h = 0.04 & max_bundled_buys = 2.0\n(+26.06 CV / +2.40 Disjoint OOS)"]

    Floor --> B1["Basin 1: SYBIL_BUNDLE_GATE\n+ curve_inventory_exit_share <= 0.25\n+ creator_rug_rate_shrunk <= 0.55\n(+1.5 to +3.0 SOL 14d lift)"]
    Floor --> B2["Basin 2: MULTI_BARRIER_STEPUP\n+ Conjunctive tp=7/10 at 99.92th pct\n+ a_sol >= 180 SOL & P(7|5) >= 0.69\n(+3.0 to +8.0 SOL 14d lift)"]
    Floor --> B3["Basin 3: REGIME_ADAPTIVE\n+ Discrete rec_r >= 0.04 floor\n+ a_late_buy_share >= 0.35 & Hawkes excite\n(+2.0 to +4.5 SOL 14d lift)"]
    Floor --> B4["Basin 4: REPUTATION_BREADTH\n+ 1-Hop Burner Co-Buy Propagation (0.80 decay)\n+ PPMI SVD Cabal + 0.015 * rep_known_share\n(+2.5 to +5.0 SOL 14d lift)"]

    B1 --> B5["Basin 5: ORTHOGONAL_CONSENSUS\nS6E10 Multi-Pillar Consensus + Miss-Recovery Gate\nE[loss | miss] > -0.75 + 5-Seed SCRC-I LCB"]
    B2 --> B5
    B3 --> B5
    B4 --> B5

    B5 --> Gate["Two-Window Gate + Promotion Gate + PBO < 0.20\nTarget: > +35.0 CV / >= +4.0 Disjoint / > +11.44 14d Bot"]
```

| Basin | `AlphaArm` Lever | Mechanism & Key Parameters | Target Lift (14d / 37f) | Primary Files |
|---|---|---|---|---|
| **Basin 1** | `SYBIL_BUNDLE_GATE` | `max_bundled_buys = 2.0` + cross-venue curve dump gate (`max_curve_exit_share = 0.25`) + deployer rug veto (`creator_rug_rate_shrunk <= 0.55`). | `+1.5 to +3.0 SOL` (14d) · Worst day `>= -1.50` | `src/qaggle/policy.py`, `src/qaggle/features.py` |
| **Basin 2** | `MULTI_BARRIER_STEPUP` | Anchored on `min_mkt_hit5_24h = 0.04`; step up from `tp=5` (`+3.70`) to `tp=7` (`+5.70`) or `tp=10` (`+8.70`) when `score >= 99.92th` pct, `min_step_up_sol = 180.0`, and calibrated $P(7\mid 5) \ge 0.69$. | `+3.0 to +8.0 SOL` (14d) · `+4.0 to +9.0 SOL` (37f) | `src/qaggle/policy.py`, `src/qaggle/ev_engine.py` |
| **Basin 3** | `REGIME_ADAPTIVE` | Discrete causal 24h market gate (`min_mkt_hit5_24h = 0.04`) paired with late-minute AMM order-flow acceleration (`min_late_buy_share = 0.35`, `min_a_sol = 75.0`). | `+2.0 to +4.5 SOL` (14d) · `>= 5` takes / 20f | `src/qaggle/policy.py`, `tools/eval/regime_feature_scan.py` |
| **Basin 4** | `REPUTATION_BREADTH` | Full-participant 30d buyer roster + 1-hop burner co-buy spectral propagation (`propagate_burner_reputation`) + PPMI `TruncatedSVD` + `0.015 * rep_known_share`. | `+2.5 to +5.0 SOL` (14d) · Disjoint prec `>= 30%` | `src/qaggle/reputation.py`, `tools/eval/wf_repcut.py` |
| **Basin 5** | `ORTHOGONAL_CONSENSUS` | S6E10 Multi-Pillar Consensus (`ParetoArchive.synthesize_consensus_expression`) + conditional miss-recovery gate ($\mathbb{E}[\text{loss}\mid\text{miss}] > -0.75$) + 5-seed `SCRC-I` LCB. | `+2.0 to +4.5 SOL` (14d) · `PBO < 0.20` | `src/qaggle/harness/global_leap.py`, `src/qaggle/model_engine.py` |

---

## 3. Step-by-Step Execution Runbook

### Step 1: Daily Data Sync & Dormancy Telemetry
```bash
uv run python tools/ops/daily_automation.py
uv run python tools/ops/dormancy_monitor.py --days 20 --source fresh30
```

### Step 2: Run the 5-Basin Global Leap & Tree Search Suite
```bash
# 1. Structured tree search across BR-G0 (EXP-018), BR-G1 (Regime + Step-Up tp=7), and BR-G2 (S6E10 Consensus)
uv run python tools/harness/run_tree_search.py

# 2. Multi-cycle UCB1 + Structural Kick exploration across all 5 non-collapsing Global Optima basins
uv run python tools/harness/run_global_leap_harness.py --cycles 6

# 3. Santa neighborhood perturbation screen around EXP-018
uv run python tools/loop/neighborhood_search.py --max-evals 18

# 4. Update docs/status/HARNESS_TRACKER.md with latest milestone & Pareto telemetry
uv run python tools/harness/track_harness_impact.py
```

### Step 3: Verify Three-Window & Statistical Promotion Gates
```bash
# Evaluate candidate on Current 37f, Prior 37f, and Truly Disjoint 21f (2026-08-31 -> 09-20)
uv run python tools/eval/wf_repcut.py --source fresh30 \
  --score "rep_buyer_rate5 + 0.22 * rep_best_buyer_rate5" \
  --max-bundled-buys 2 --fold-range=-37: --out-prefix scratch/cand_curr

uv run python tools/eval/wf_repcut.py --source fresh30 \
  --score "rep_buyer_rate5 + 0.22 * rep_best_buyer_rate5" \
  --max-bundled-buys 2 --fold-range=-58:-37 --out-prefix scratch/cand_disjoint

# Mechanical two-window and promotion gates
uv run python tools/checks/two_window_gate.py --recent scratch/cand_curr_agg.csv --earlier scratch/cand_disjoint_agg.csv
uv run python tools/checks/promotion_gate.py --results scratch/cand_curr_agg.csv --oos scratch/cand_disjoint_agg.csv

# 10-seed CSCV PBO (< 0.20), stationary block bootstrap, and batch invariance
uv run python tools/eval/validation.py --seeds 10
uv run python tools/checks/check_batch_invariance.py
uv run python tools/checks/check_kernel_readiness.py --max-days 2
```

### Step 4: Promote & Pin Kernel Version (`v5` / `v6`) on `@pumpfun_competition_bot`
1. Only when all mechanical gates pass (`Current 37f > +26.06`, `Disjoint 21f >= +2.40`, `ex_best1 >= 0`, `worst_day >= -2.00`, `PBO < 0.20`), run:
   ```bash
   uv run python tools/loop/merge_champion.py --promote
   uv run python main.py
   ```
2. Port the winning parameters to `notebooks/kernels/reputation_policy.py` and `notebooks/published/reputation_policy_cascade.ipynb`, push to Kaggle (`kaggle kernels push -p notebooks/published`), upload to `@pumpfun_competition_bot`, and pin with `/use`.
