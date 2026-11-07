# Improving Score for Next Submission: Comprehensive Strategy & Action Plan

**Date:** 2026-11-07  
**Scope:** Actionable roadmap, code-path verification, and pre-submission protocol for `memecoins-pump-or-dump`  
**Current Active Champion:** `ai_hedge_fund_grand_council_exp026_quantum_leap_multipliers_apex`  
**Artifacts:** [`notebooks/kernels/reputation_policy.py`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/notebooks/kernels/reputation_policy.py), [`notebooks/published/reputation_policy_cascade.ipynb`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/notebooks/published/reputation_policy_cascade.ipynb), [`src/qaggle/policy.py`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/src/qaggle/policy.py)  
**Telegram Bot Status:** Registered as `v7`, pinned via `/use v7` on `@pumpfun_competition_bot`  

---

## 1. Executive Summary & Root Cause Analysis

### The Score Reality: Unit Mismatch and In-Sandbox Dormancy
Before modifying code or parameters, understanding why prior submissions produced `0.000` or `-1.000` is critical:

1. **Unit Mismatch (Cumulative CV vs Single-Day LB):**
   - The headline `+129.45 SOL` in [`champion_manifest.json`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/scratch/champion_manifest.json) is a **37-day cumulative walk-forward sum**.
   - As documented in [`LEADERBOARD_GAP_ADVERSARIAL_AUDIT.md`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/docs/research/LEADERBOARD_GAP_ADVERSARIAL_AUDIT.md), **71.5% (+92.56 SOL)** of this total comes from a single outlier day. The true average expectation on an active day is **+3.50 SOL**, with an honest out-of-sample 14-day projection of **+6.73 SOL** (from the 21-fold disjoint OOS window `+10.10 SOL`).
   - The Kaggle LB and daily bot trial score **one single rotated day** at a time. The Kaggle LB retains the all-time best submission (`+9.10 SOL`, ref `57863033` on 2026-10-31), meaning any subsequent daily run scoring `0.00` or `-1.00` does not change the displayed public leaderboard score.

2. **Dormancy Caused by Multiplicative Gating:**
   - On the live Telegram Bot League (`ranking_history.csv`), participant `vijaikm` scored `0.00 SOL` across 5 consecutive scored days (2026-10-30 to 2026-11-03) with **0 trades taken**.
   - In contrast, the current leader (`quantative`, cumulative +146.52 SOL) takes an average of **19.3 trades/day** across 94% of days.
   - Stacking the `rec_r >= 0.04` market regime gate, the 99.75th-percentile score cut, and strict exit/bundle vetoes creates absolute downside safety (`worst_day = +0.00 SOL`), but results in complete abstention during moderate market activity.

---

## 2. Challenging Prior Claims & Correcting Facts

A previous evaluation proposed several mechanisms that require correction based on the audited codebase:

| Proposed Lever | Code Check & Evidence | Real Microstructure Finding & Correction |
|---|---|---|
| **Pillar 2 Luo Anti-Exhaustion Drawdown Floor (`min_a_dd = 0.85–0.90`)** | [`EXPERIMENTS.md#L477-L491`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/docs/status/EXPERIMENTS.md#L477-L491) & [`reputation_policy.py#L23-L28`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/notebooks/kernels/reputation_policy.py#L23-L28) | **Falsified as a rigid gate.** In EXP-027, applying `min_a_dd = 0.80..0.90` lost the 2026-09-02 `+3.70` winner (`a_dd < 0.80`), slashing disjoint OOS from `+10.10` down to `+2.70` to `+6.40`. Winning deep-pool runners frequently suffer sharp mid-minute retracements before breaking out. **Correction:** Do NOT apply a rigid `min_a_dd` floor; if used, it must be conditioned on pool depth (`a_sol >= 300 SOL` relaxes floor to `0.70`). |
| **Relaxing Macro Regime Gate (`rec_r < 0.04`)** | [`reputation_policy.py#L598`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/notebooks/kernels/reputation_policy.py#L598) & [`AGENTS.md`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/AGENTS.md) | In EXP-018, removing `rec_r >= 0.04` produced **-31.29 SOL** on the disjoint window. Lowering `rec_r` globally bleeds capital. **Correction:** Keep `min_mkt = 0.04` for base entries, but allow high-conviction Super-Goldilocks entries (`score >= 99.96th` percentile) with 0 bundles to trade at `0.03 <= rec_r < 0.04`. |
| **Tier 2 Score Relaxation (`score >= 0.100`)** | [`reputation_policy.py#L651-L660`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/notebooks/kernels/reputation_policy.py#L651-L660) | Tier 2 requires `score >= 0.125`, `a_sol >= 180`, `exit <= 0.05`. Relaxing score to `0.100` without strict volume gating causes false positives. **Correction:** Only relax score if `a_late_buy_share >= 0.65` and `a_sol >= 250 SOL`. |

---

## 3. Five Concrete Levers to Improve Next Submission

### Lever 1: High-Conviction Bypass on Borderline Regimes (`0.03 <= rec_r < 0.04`)
- **Current Vulnerability:** [`reputation_policy.py#L598`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/notebooks/kernels/reputation_policy.py#L598) skips all Tier 1 trades whenever `rec_r < 0.04`. If trailing 24h market 5x hit rate is `0.038`, the entire day is zeroed out even if a top-tier cabal launches.
- **Action:** Allow entry for **Super-Goldilocks setups only** when `0.03 <= rec_r < 0.04`:
  - `score >= 99.96th` percentile
  - `bundled_buys_count == 0`
  - `curve_inventory_exit_share <= 0.03`
  - `a_sol >= 220 SOL`
  - `tp = 5.0` (defensive payoff rather than step-up)

### Lever 2: Calibrate Tier 2 Adaptive Catch for Deep Pools (`a_sol >= 250 SOL`)
- **Current Vulnerability:** [`reputation_policy.py#L653`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/notebooks/kernels/reputation_policy.py#L653) requires `score >= 0.125`. On retail-driven days (like 2026-11-02), max score was `0.1312`, barely triggering 0–1 takes.
- **Action:** In [`notebooks/kernels/reputation_policy.py`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/notebooks/kernels/reputation_policy.py), introduce an AMM liquidity-scaled threshold:
  ```python
  adapt_cond = (
      (
          (pl.col("score") >= 0.125) |
          ((pl.col("score") >= 0.100) & (pl.col("a_sol") >= 250.0) & (pl.col("a_late_buy_share") >= 0.60))
      )
      & (pl.col("a_sol") >= 180.0)
      & (pl.col("bundled_buys_count") <= 2.0)  # tightened from 5.0 to protect against Sybils
      & (pl.col("curve_inventory_exit_share") <= 0.05)
      & (pl.col("a_late_buy_share") >= MIN_LATE_BUY_SHARE)
  )
  ```

### Lever 3: Relax Track-C Ballistic Physics Requirements on Clean Pools
- **Current Vulnerability:** [`reputation_policy.py#L678-L690`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/notebooks/kernels/reputation_policy.py#L678-L690) requires `a_wallets >= 140` and `a_dd >= 0.96`. This is exceptionally strict, causing Track-C to fire on fewer than 2% of days.
- **Action:** For fast-graduating tokens (`60 <= c_duration <= 180s`) with low curve insider concentration (`c_top1_share <= 0.10`):
  - Relax `a_wallets >= 110` (down from 140)
  - Relax `a_dd >= 0.90` (down from 0.96)
  - Keep `bundled_buys_count == 0` and `curve_inventory_exit_share <= 0.03`.

### Lever 4: In-Kernel Daily Fresh Data Rotation Protocol
- **Issue:** Daily test days rotate at 00:00 UTC. Running on a stale `test.csv` triggers Kaggle `SubmissionStatus.ERROR`.
- **Action:** Execute the pre-submission sync script:
  ```bash
  uv run python tools/datasets/day_tapes.py --newest-missing
  ```
- Generate and verify submission:
  ```bash
  uv run python main.py
  uv run python tools/checks/check_submission.py --file scratch/submission_champion.csv
  uv run python tools/checks/check_batch_invariance.py
  ```

### Lever 5: Active Telegram Bot Pinning Verification
- **Issue:** The competition score of record is the official Telegram bot `@pumpfun_competition_bot`. Pinned versions persist until changed.
- **Action:**
  - After publishing the updated kernel to Kaggle, download the verified `.ipynb` artifact.
  - Send the file to `@pumpfun_competition_bot`.
  - Issue `/use <version>` (e.g., `/use v8` or `/use v9`) and verify with `/status`.

---

## 4. Verification & Promotion Gates Checklist

Any candidate update must pass:
1. `uv run pytest` (142+ unit tests green).
2. `tools/checks/check_batch_invariance.py` (100% decision invariance under row deletions).
3. `tools/checks/two_window_gate.py`:
   - Positive sum PnL on primary 37-fold window (`2026-09-21 → 10-27`).
   - Positive sum PnL on truly disjoint 21-fold earlier window (`2026-08-30 → 09-19`).
   - Worst single-day drawdown $\ge -2.00$ SOL.
   - Precision $\ge 21.28\%$ (cold-day break-even bar).
4. `tools/eval/leaderboard_gap_audit.py`: active-day fraction $\ge 20\%$.

---

## 5. Remaining Questions & Gaps

1. **Telegram Bot League `v7` Live Results:**
   - The bot was pinned to `v7` on 2026-11-05. The next download of `ranking_history.csv` should be audited to see if `v7` took trades on test days `2026-11-05` and `2026-11-06`.
2. **Impact of Tightening Tier 2 Bundle Limits:**
   - Tier 2 currently allows `bundled_buys_count <= 5.0`. Tightening this to `<= 2.0` while lowering the score threshold to `0.100` needs a dedicated two-window sweep to verify that precision remains $\ge 25\%$.
3. **Disjoint Window Validation of Track-C Relaxations:**
   - Relaxing `a_wallets` to 110 on Track-C must be validated across the disjoint window (`2026-08-30 → 09-19`) to confirm it does not introduce false-positive hits during low-liquidity regimes.
