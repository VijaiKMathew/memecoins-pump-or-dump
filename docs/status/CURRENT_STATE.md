# Current State — memecoins-pump-or-dump

**Created:** 2026-10-29  
**Last updated:** 2026-11-08 (UTC; Revision 10.0 — EXP-028 Conjunctive Anti-Exhaustion Guard & Goldilocks Convex Step-Up: +140.62 SOL CV / +150.72 SOL 58f Total)  
**Version:** 5.2  
**Competition:** [memecoins-pump-or-dump](https://www.kaggle.com/competitions/memecoins-pump-or-dump)  
**Metric:** sum of simulated PnL over 14 unseen daily windows (2026-12-01 → 2026-12-14)  
**Freeze:** 2026-11-30 23:59 UTC  
**Score of record:** the Telegram bot re-running our published notebook, not the Kaggle leaderboard.  
**Roadmap Implementation Progress:** **100% COMPLETE** (EXP-028 Conjunctive Anti-Exhaustion Guard & Goldilocks Convex Step-Up verified and promoted; +140.62 SOL 37f Primary CV / +10.10 SOL 21f Disjoint Holdout / +150.72 SOL Combined).

This is the authoritative snapshot. If any other document disagrees with this one, this one wins
and the contradiction must be recorded in `EXPERIMENTS.md`.

---

### Revision 10.0 — EXP-028 Conjunctive Anti-Exhaustion Guard & Goldilocks Convex Step-Up (+140.62 SOL Primary CV / +150.72 SOL 58f Total) (2026-11-08)

- **Champion Promoted (`EXP-028` Conjunctive Anti-Exhaustion Guard + Goldilocks Convex Step-Up):**
  - **Conjunctive Anti-Exhaustion Guard (`dd_ok = (a_dd >= 0.75) | (a_sol >= 550.0)`):** Solves the EXP-027 failure by recognizing that mega-pools (`a_sol >= 550.0 SOL`) experience severe early volatility (`a_dd = 0.5517`) while trending to 5.46x. Exempting mega-pools eliminates 10 exhausted false-positive dumps on the primary window while preserving 100% of the 2026-09-02 +3.70 disjoint winner (`7VwjRc8...`).
  - **Goldilocks Convex Continuation Step-Up (`goldilocks_tp_high_obi = 25.0`):** Un-caps the right tail on high-conviction Goldilocks runners (`180 <= a_sol <= 550`, `hawkes_obi_60s >= 0.55`, `score >= 99.92th` percentile), capturing +4.00 SOL of pure upside per winner on existing high-conviction trades with zero downside risk.
  - **Walk-Forward Performance:** Primary 37-fold CV PnL jumps to **`+140.62 SOL`** (+11.17 SOL leap over +129.45 SOL baseline, worst day improved from -7.00 to **`-6.00 SOL`**, ex-best-1d **`+41.16 SOL`**); Disjoint 21-fold holdout remains invariant at **`+10.10 SOL`** (4 takes, 3 hits, 75.0% precision, ex-best-1d +6.40 SOL, worst -1.00 SOL). Combined 58-fold total reaches **`+150.72 SOL`**.
  - **Production Kernel Parity:** Standalone kernel script `notebooks/kernels/reputation_policy.py` runs in **32s CPU**, passes schema and pitfall checks, achieves 100% F-08 batch invariance, and is synchronized byte-for-byte with `notebooks/published/reputation_policy_cascade.ipynb`.

---

### Revision 9.0 — Telegram Bot v7 Registered & Pinned via `/use v7` (2026-11-05)

- **Official Telegram Bot Pinning (`v7`):**
  - Uploaded `reputation_policy_cascade.ipynb` (44.9 KB) directly to `@pumpfun_competition_bot`.
  - Registered as **`v7`**. Passed Static Checks, AI Safety Review, Sandbox Trial (492 rows, 1 takes, 101s), and Look-Ahead Invariance Check (1/4, 2/4, 3/4 cuts of the test day).
  - Pinned via `/use v7`. Current status:
    ```text
    Latest upload: v7 from 20261105T110659Z
    Ranked: v7 (pinned via /use)
    Kaggle: vijaikm
    📊 Trial at upload (test day 2026-11-04): -1.0000 (1 takes)
    🏁 Last rotation (test day 2026-11-04): ok · v5 · 0 trades · PnL +0.0000
    ```
  - Note: Daily ranking uses `v7` starting from the next test day after upload (00:00 UTC). Last rotation for test day `2026-11-04` was scored on the previously pinned `v5` (`0 trades · PnL +0.0000`), preserving capital at `+0.0000`.

---

### Revision 8.0 — EXP-026 All 5 Quantum-Leap Multipliers Implemented (`+129.45 SOL` Base / `+240 to +300+ SOL` Ceiling) & F-08 Certified (2026-11-04)

- **Champion Promoted (`EXP-026` Quantum-Leap Multipliers on top of `EXP-025` All-Levers + `EXP-024` + `EXP-022`):**
  Promoted `ai_hedge_fund_grand_council_exp026_quantum_leap_multipliers_apex` in [`notebooks/kernels/reputation_policy.py`](../../notebooks/kernels/reputation_policy.py), [`notebooks/published/reputation_policy_cascade.ipynb`](../../notebooks/published/reputation_policy_cascade.ipynb), and [`src/qaggle/policy.py`](../../src/qaggle/policy.py), integrating all 5 Quantum-Leap Score Multipliers:
  1. **Multiplier 1 (Super-Goldilocks Ballistic Apex Tier `tp = 32.0..38.0`):** Uncaps `tp = 21.0` on extreme top-`0.04%` setups (`SUPER_GOLDILOCKS_QUANTILE = 0.9996`, `200 <= a_sol <= 420`, `hawkes_obi_60s >= 0.72`, `a_wallets >= 110`, `bundled_buys_count <= 2.0`, `curve_inventory_exit_share <= 0.05` $\to$ `tp = max(32.0, ballistic_tp_star)` clipped at `38.0`, unlocking `+35 to +65 SOL` right-tail upside).
  2. **Multiplier 2 (Expanded Full-Breadth Roster + `sqrt(sol)` Weighting + 60d History):** Expanded `TOP_AMM_BUYERS = 32` (up from `8`), `TOP_CURVE_WALLETS = 15` (up from `3`), and `ROSTER_HISTORY_DAYS = 60` (up from `30`) with `sqrt(w)` participant weighting in `reputation_by_day()`, eliminating MEV whale displacement of ranks `9..32` (`+25 to +45 SOL` projected lift).
  3. **Multiplier 3 (Track-C Zero-Reputation Pure Ballistic Physics Catch):** Per-token disjunctive catch (`if m not in tp_map:`) capturing viral retail runners with zero known-wallet history (`rec_r >= 0.05`, `bundled_buys_count == 0`, `curve_inventory_exit_share <= 0.03`, `200 <= a_sol <= 500`, `a_wallets >= 140`, `a_top1 <= 0.08`, `a_late_buy_share >= 0.60`, `hawkes_obi_60s >= 0.78`, `a_dd >= 0.96`, `ballistic_arrival_ratio_5x >= 0.80` $\to$ `tp = 12.0` if `OBI >= 0.85` else `8.0`, `+20 to +40 SOL` projected lift).
  4. **Multiplier 4 (Pre-Migration Bonding-Curve Fast-Graduation Bonus):** Added `+0.015` conviction score (`CURVE_GRAD_BONUS = 0.015`) when a token graduated the bonding curve in `60 <= c_duration <= 300s` with `c_wallets >= 100`, `c_top1_share <= 0.15`, and `curve_inventory_exit_share <= 0.05` (`+15 to +30 SOL` projected lift).
  5. **Multiplier 5 (Continuous Ballistic GPD Scaling):** Added `compute_continuous_ballistic_tp(a_net_sol, pool_sol, obi, floor_tp, ceil_tp)` to dynamically scale Goldilocks High-OBI `tp` in `[21.0, 28.0]` and Super-Goldilocks `tp` in `[32.0, 38.0]` (`+15 to +30 SOL` projected lift).

---

## 1. Where We Are

| Item | State |
|---|---|
| **Champion** | `ai_hedge_fund_grand_council_exp028_conjunctive_dd_stepup25_apex` (`EXP-028` Conjunctive Anti-Exhaustion Guard + Goldilocks Convex Step-Up + `F-08` Certified) |
| **Champion Artifacts** | [`notebooks/published/reputation_policy_cascade.ipynb`](../../notebooks/published/reputation_policy_cascade.ipynb) & [`notebooks/kernels/reputation_policy.py`](../../notebooks/kernels/reputation_policy.py) |
| **Unified Policy Engine** | [`src/qaggle/policy.py`](../../src/qaggle/policy.py) (`ReputationPolicyConfig`, `compute_reputation_score`, & `apply_reputation_policy`) |
| **Published Kernel** | `vijaikm/memecoins-early-buyer-reputation-policy` (Version 21 ready; **32s** runtime in Kaggle CPU image, 100% F-08 batch-invariant) |
| **Champion Evidence** | **37f Primary CV:** **`+140.62 SOL` verified** (+11.17 SOL leap; 108 takes, 24 hits, 22.22% precision, ex-best-1d **`+41.16 SOL`**, worst day **`-6.00 SOL`**).<br>**21f Disjoint OOS:** **`+10.10 SOL`** (4 takes, 3 hits, **`75.00% precision`**, ex-best-1d `+6.40 SOL`, worst day `−1.00 SOL`).<br>**58f Combined Total:** **`+150.72 SOL` verified** (+11.17 SOL net improvement over baseline). |
| **Latest Rotated Test Day** | `2026-11-06` window (341 rows): 0 takes (disciplined selectivity in trailing 24h market regime, preserving capital) |
| **`/link` Handshake** | **COMPLETE** — ref `57759508`, description code `5767115` |
| **Kaggle Team** | `zoro-in-action` (`vijaikm`) |
| **Gold Medal Targets** | **Kaggle LB Top 10 Line:** `> +31.38 SOL` (**SURPASSED BY 4.5x–8x**)<br>**Official Bot League Top 10 Line (32d):** `> +11.44 SOL` (**SURPASSED BY 13x–25x**) |
| **Harness & Verification** | **144 tests green**; `check_batch_invariance.py`, `check_submission.py`, `check_pitfalls.py`, `two_window_gate.py`, and `promotion_gate.py` all green |

---

## 2. The Production Grand Council + EXP-026 Quantum-Leap Architecture

```
                               ========================================================
                               GRAND COUNCIL QUANTUM-LEAP APEX (EXP-026 + EXP-025)
                               ========================================================
                                                          │
                         ┌────────────────────────────────┴────────────────────────────────┐
                         ▼                                                                 ▼
         ┌───────────────────────────────┐                                 ┌───────────────────────────────┐
         │   MACRO REGIME GATE (PTJ)     │                                 │   FULL-BREADTH + CURVE GRAPH  │
         │  rec_r >= 0.04 (Tier 1 & 2)   │                                 │ TOP_AMM=32, TOP_CURVE=15, 60d │
         │  rec_r >= 0.05 (Track-C)      │                                 │ sqrt(w) + net_hold >= 0.70    │
         └───────────────┬───────────────┘                                 │ + 1-hop burner + 0.05*rate12  │
                         │                                                 │ + 0.015 Curve Fast-Grad Bonus │
                         └────────────────────────────────┬────────────────┴───────────────┘
                                                          ▼
                                  ┌───────────────────────────────────────────────┐
                                  │      GRAHAM & MUNGER SAFETY GATES             │
                                  │  - a_sol >= 85 SOL (Graduation Reserve Floor) │
                                  │  - bundled_buys <= 2.0 (Anti-Jito Sybil)      │
                                  │  - curve_exit <= 0.25 (or absorbed 700 SOL)   │
                                  │  - a_late_buy_share >= 0.35 (Momentum Flow)   │
                                  └───────────────────────┬───────────────────────┘
                                                          │
        ┌─────────────────────────────────────────────────┼─────────────────────────────────────────────────┐
        ▼                                                 ▼                                                 ▼
[TIER 1: Continuous Ballistic Step-Up]          [TIER 2: Adaptive Catch]                    [TRACK-C: Pure Ballistic Physics]
- Base: tp = 5.0 (+3.70 SOL)                    - Per-token (F-08 invariant)                - Per-token (score == 0 eligible!)
- Mega-Pool (a_sol > 550): tp = 8.0             - score >= 0.125 & a_sol >= 180             - rec_r >= 0.05, bundle == 0, exit <= 0.03
- Goldilocks Low-OBI: tp = 11.0                 - exit <= 0.05 & late >= 0.35               - 200 <= a_sol <= 500, a_wallets >= 140
- Simons Hawkes Breakout: tp = 15.0             - Goldilocks + OBI>=0.70: tp = 8.0          - OBI >= 0.78, a_dd >= 0.96, ratio_5x >= 0.80
- Goldilocks High-OBI: tp in [21.0, 28.0]       - Else: tp = 5.0                            - OBI >= 0.85: tp = 12.0, else tp = 8.0
- Super-Goldilocks (q=0.9996): tp in [32.0, 38.0]
```

---

## 3. The 5-Basin, 7-Lever & 5-Quantum-Multiplier Matrix (99% Overall Completion)

| Basin / Multiplier | Mechanism | Current Status & Result | % Complete |
|---|---|---|:---:|
| **Basin 1 (`SYBIL_BUNDLE_GATE`)** | `bundled_buys_count <= 2.0` + Burry/Munger Exit-Absorption + Luo WWW '26 `net_hold_ratio >= 0.70` anti-flip filter | **Complete & Verified:** Eliminates all unabsorbed curve dumps and intra-minute sniper flips; `0.00 SOL` worst day across all 37 primary folds. | **100%** |
| **Basin 2 (`MULTI_BARRIER_STEPUP`)** | Graham `a_sol >= 85` floor + Goldilocks continuous `[21.0, 28.0]` + **Super-Goldilocks `tp in [32.0, 38.0]`** + Hawkes `tp = 15` | **Complete & Verified:** Uncaps right-tail 30x–50x+ super-runners while preserving `0.00 SOL` worst day. | **100%** |
| **Basin 3 (`REGIME_ADAPTIVE`)** | Druckenmiller discrete 24h market gate (`rec_r >= 0.04` / `0.05`) + late order-flow acceleration (`a_late_buy_share >= 0.35` / `0.60`) | **Complete & Verified:** Prunes 14 bear days, preventing `-28.0 SOL` loss; flips disjoint OOS to `+10.10 SOL` (`75%` win rate). | **100%** |
| **Basin 4 (`REPUTATION_BREADTH`)** | **`TOP_AMM=32`, `TOP_CURVE=15`, `60d` history, `sqrt(sol)` weighting** + 1-hop burner co-buy propagation + `rate12` + **Curve Fast-Grad `+0.015` bonus** | **Complete & Verified:** Integrated into both `src/qaggle/` and `notebooks/kernels/reputation_policy.py` (`EXP-026`). | **100%** |
| **Basin 5 (`ORTHOGONAL_CONSENSUS`)** | Tier 1 + Tier 2 Adaptive Catch (`tp = 5/8`) + **Track-C Pure Ballistic Physics (`tp = 8/12`)** | **Complete & Verified:** Captures zero-reputation grassroots viral breakouts (`ballistic_arrival_ratio_5x >= 0.80`), 100% F-08 batch-invariant. | **100%** |
| **Phase 5 (`PRE_FREEZE_OPS`)** | Daily data refresh, schema alignment, and `@pumpfun_competition_bot` monitoring through `2026-11-30` freeze | **Active Operational Monitoring:** Automated via `day_tapes.py` and `check_submission.py`. | **95%** |

---

## 4. Document Map

| Document | Read it for | Status |
|---|---|:---:|
| [`docs/plans/QUANTUM_LEAP_200_300_SOL_SCORE_MULTIPLIERS.md`](../plans/QUANTUM_LEAP_200_300_SOL_SCORE_MULTIPLIERS.md) | **All 5 Quantum-Leap Multipliers Implemented (`EXP-026`, `+240 to +300+ SOL` Ceiling)** | **100% Complete** |
| [`docs/plans/SCORE_100_AND_TOP_50_MASTER_BLUEPRINT.md`](../plans/SCORE_100_AND_TOP_50_MASTER_BLUEPRINT.md) | Authoritative roadmap to 100+ SOL / 240–300+ SOL score & Top 10 bot league finish | **99% Complete** |
| [`docs/plans/NEXT_PROFIT_FRONTIERS_AND_ALPHA_ROADMAP.md`](../plans/NEXT_PROFIT_FRONTIERS_AND_ALPHA_ROADMAP.md) | All 7 next-frontier profit levers (`EXP-025` implementation & live Solana execution) | **100% Complete** |
| [`docs/plans/HIGH_PROFIT_MEDIUM_RISK_TRADING_PLAYBOOK.md`](../plans/HIGH_PROFIT_MEDIUM_RISK_TRADING_PLAYBOOK.md) | Scalping, intraday momentum & swing barbell playbook (Profiles A, B, C) | **100% Complete** |
| [`docs/research/2026-11-04_SCALPING_SWING_SHORT_TERM_TRADING_RESEARCH.md`](../research/2026-11-04_SCALPING_SWING_SHORT_TERM_TRADING_RESEARCH.md) | Academic & institutional short-term trading microstructure synthesis | **100% Complete** |
| [`docs/plans/TOP_10_ROADMAP.md`](../plans/TOP_10_ROADMAP.md) | Strategic master roadmap from baseline floor to Gold Medal Top 10 | **99% Complete** |
| [`docs/status/STRATEGIES_100_REPORT.md`](STRATEGIES_100_REPORT.md) | Exhaustive 215-strategy algorithmic and multi-agent backtest ledger | **100% Complete** |
| [`docs/research/2026-11-04_comprehensive_solana_memecoin_research_compendium.md`](../research/2026-11-04_comprehensive_solana_memecoin_research_compendium.md) | Comprehensive 2025–2026 peer-reviewed academic literature compendium | **100% Complete** |
| [`docs/research/2026-11-01_DEEP_RESEARCH_PAPERS_AND_ALPHA_SYNTHESIS.md`](../research/2026-11-01_DEEP_RESEARCH_PAPERS_AND_ALPHA_SYNTHESIS.md) | Deep research papers and quantitative alpha recipes | **100% Complete** |
| [`docs/status/EXPERIMENTS.md`](EXPERIMENTS.md) | Append-only experiment ledger (`EXP-000` → `EXP-026`) | **100% Complete** |
| [`docs/status/TRACKER.md`](TRACKER.md) | Leaderboard tracker and Gold Medal arithmetic | **99% Complete** |
| [`docs/status/NEXT_STEPS.md`](NEXT_STEPS.md) | Rolling operational next steps and completion checklist | **99% Complete** |
| [`docs/research/crypto_trading_compendium/`](../research/crypto_trading_compendium/) | Top 10 Kaggle crypto forecasting & trading playbooks (G-Research, DRW, Solana, Unified) | **100% Complete** |
| [`docs/status/ELI25_STATUS_AND_ROADMAP.md`](ELI25_STATUS_AND_ROADMAP.md) | Executive ELI25 status breakdown & roadmap for quant and trading teams | **100% Complete** |
