# Master Project Status & Progress Tracker
> **Current state:** [`docs/status/CURRENT_STATE.md`](../status/CURRENT_STATE.md) — champion, evidence, ranked roadblocks, next steps. Where this document disagrees with it, CURRENT_STATE wins.


**Target Competition:** Memecoins Pump or Dump (`memecoins-pump-or-dump`)  
**Freeze Deadline:** 2026-11-30 23:59 UTC  
**Last Updated:** 2026-10-29 09:45 UTC+5:30  
**Current Champion:** `rep_buyer_plus_best_top0.2pct_tp5` (EXP-011, WF: **+26.56 PnL**, OOS: **+32.86 PnL**, Prec: 23.6%)  
**Kaggle Team:** `zoro-in-action` (User: `vijaikm`, Rank: **131 / 287**, Score: **+2.70 PnL**)  
**Gold Medal Target:** Rank 10 Cutoff (**> +31.38 PnL**)  

---

## 1. Overall Progress Completion

| Milestone Area | Status | % Completed | Highlights |
|---|---|:---:|---|
| **1. Data Lake & Ingestion** | Complete | **100%** | Full 38,828 tokens (`train_archive.csv` + `train.csv`) + daily swap tapes downloaded, integrity verified. |
| **2. Harness & Evaluation Gates** | Complete | **100%** | Fixed 2x cache bug; strict promotion gate, 30d walk-forward, 2h embargo, out-of-sample replication. |
| **3. Causal Audit & Bug Fixes** | Complete | **100%** | Solved direction polarity, WSOL inversion, failed-swap separation, batch-invariance. |
| **4. Feature Engineering Breadth** | In Progress | **45%** | Early-buyer reputation (top-8/15) built; full-breadth participant scoring & continuation targets yet to build. |
| **5. Model Engine & Calibration** | In Progress | **60%** | Two-stage cascade & EV models (`wf_stage2`, `wf_ev2`) operational; miss-recovery regressor pending. |
| **6. Notebooks & Packaging** | Active | **70%** | Kernels published and run in 251s on Kaggle CPU; 5-notebook roadmap structured. |
| **7. Telegram Bot `/link` Handshake**| **Pending User Action** | **0%** | Requires user Telegram message to `@pumpfun_competition_bot` with `/link` before freeze. |
| **OVERALL PROJECT COMPLETION** | **ACTIVE SPRINT** | **68%** | **Rigorous foundation complete; entering Alpha Discovery Sprint.** |

---

## 2. Status Ledger: Promoted, Reverted, and Yet-to-Start

### A. Promoted Items (In Production / Champion Infrastructure)
- **`EXP-011` (`rep_buyer_plus_best_top0.2pct_tp5`):** Current Production Champion (`CHAMPION.json`). Walk-forward **+26.56 PnL** over 37 folds, **+32.86 PnL** on 21 out-of-sample folds, 23.6% precision (clears 21.28% cold-day bar). Published kernel: `vijaikm/memecoins-early-buyer-reputation-policy` (v3).
- **`EXP-000` (`baseline_all_zero`):** Proven Safety Floor. Score is 0.00; protects ranking against negative blowouts that currently sink 161+ teams.
- **`EXP-001` (Daily Embargoed Walk-Forward):** 66-day daily folds protocol established; proved unconditional taking loses $-21,025$ PnL.
- **`EXP-002` (Incremental Day Parquet Ingestion):** Automated tape verification and cache streaming.
- **`EXP-007` (Audit Defect Resolution):** Corrected buy/sell trade direction, raw SOL sign handling, and atomic submission formatting.
- **`EXP-008` (Mechanical Promotion Gate):** `tools/checks/promotion_gate.py` enforcing ex-best-1 $\ge 0$, green folds $\ge 1/3$, and out-of-sample window replication.
- **Kaggle Published Submission:** `vijaikm/memecoins-tp10-cascade` running on Kaggle CPU image in 251s with all-zero fallback.

### B. Reverted Items (Tested and Rejected by Gates)
- **`EXP-003` (Basic Tape Features + EV):** Reverted. LB $-3.647$, WF $-8.91$. Proved arbitrary EV thresholds with low precision decay capital.
- **`EXP-004` (Unembargoed Early-Buyer Rep):** Reverted. WF $-23.70$; failed due to lack of sample shrinkage and small take count.
- **`EXP-005` (Starter-1 Minimal Counts):** Reverted. WF $-4.40$ over 7 folds.
- **`EXP-006` (Starter-2 Cascade Port):** Reverted. Appeared $+19.0$ locally on buggy un-embargoed features, but printed $-1.30$ and $-6.21$ on live windows.
- **`EXP-007` (5-Seed Cascade on Corrected Features):** Reverted for promotion. Best absolute cut was $+0.70$ (indistinguishable from noise).
- **`EXP-008` (Two-Stage `rep97` Policy):** Reverted for promotion. Scored $+5.71$ on recent window (10-11..10-26) but crashed to $-14.35$ out-of-sample (09-25..10-10).

### C. Yet to Start (The Alpha Discovery Sprint)
1. **Full-Breadth Wallet Reputation (`tools/eval/starter2_features.py`):**
   - Score all entry-minute buyers across 38k tokens (not just top-8/15).
   - Add empirical Bayes shrinkage with recency weighting.
2. **Continuation Model $P(\text{reach } 7 \mid \text{reach } 5)$:**
   - Fit on resolved winners; trigger $tp=7$ upgrade only when $P(7 \mid 5) > 69\%$.
3. **Fitted Miss-Recovery Regressor:**
   - Model $\mathbb{E}[\text{loss} \mid \text{miss}]$ so high-liquidity tokens exit at $-0.40$ rather than $-1.00$.
4. **PumpSwap Microstructure Flow:**
   - Order Flow Imbalance (OFI), Kyle's $\lambda$, intra-minute drawdown from open, late-buyer volume (sec 45–60).
5. **Telegram Bot Handshake (`/link`):**
   - User action on Telegram to link Kaggle handle for prize eligibility.
