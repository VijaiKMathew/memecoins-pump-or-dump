# Master Strategy & Execution Runbook: Top-10 Leaderboard Path
> **Current state:** see [`docs/status/CURRENT_STATE.md`](../status/CURRENT_STATE.md) — champion, evidence, ranked roadblocks, next steps. This document is a snapshot from its date; where it disagrees with CURRENT_STATE, CURRENT_STATE wins.


**Target Competition:** Memecoins Pump or Dump (`memecoins-pump-or-dump`)  
**Target Rank:** Top 10 (Cutoff: ~31.38 PnL; Leaders: 62.69–199.27 PnL)  
**Scoring Window:** 14 unseen post-freeze days (2026-12-01 to 2026-12-14)  
**Date Created:** 2026-10-28  

---

## 1. Executive Summary & The Top-10 Math

The public leaderboard displays only **one single 455-token test day** (cutoff for Top 10 is **31.38**). However, the competition prizes are awarded exclusively by the organizers' automated bot re-running notebooks over **14 unseen daily windows** (2026-12-01 to 2026-12-14).

### Mathematical Requirements to Medals / Top 10:
- **Daily Target:** $+2.25$ to $+4.50$ PnL/day. Over 14 days, this yields $+31.50$ to $+63.00$ cumulative PnL, securing a Top-10 spot.
- **Payoff Structure:**
  - $tp = 0 \to 0$ payoff (Skip).
  - $tp = 5 \to +3.70$ on hit, $\approx -0.85$ to $-1.00$ on miss. Break-even precision is **$18.7\%$** (or **$21.3\%$** on cold days).
  - $tp = 7 \to +5.70$ on hit, $\approx -0.85$ to $-1.00$ on miss. Break-even precision is **$12.9\%$** (or **$14.9\%$** on cold days).
  - $tp = 10 \to +8.70$ on hit, $\approx -0.90$ to $-1.00$ on miss. Break-even precision is **$9.3\%$** (or **$10.3\%$** on cold days).
- **The Core Law Discovered in Audit EXP-007 / EXP-008:**
  - Aggressive taking ($> 15$ takes/day) inevitably hits the $-1.00$ floor repeatedly, destroying score down to $-20.0$ PnL.
  - At the same time, single-stage models sitting at $16–17\%$ precision fail out-of-sample replication (recent window $+5.71$ vs earlier window $-14.35$).
  - **To reach Top 10 safely without luck dependence, the model requires an out-of-sample feature AUC $\ge 0.72$ and sustained precision $\ge 25\%$ across both windows.**

---

## 2. Current State of the Repository

### What Is Verified & Working
1. **Data Lake Completed:**
   - All 38,828 historical tokens (`train_archive.csv` + `train.csv`).
   - Daily swap parquets for bonding curves and AMMs downloaded and verified.
   - Deduped feature cache in `data/processed/` loaded via `qaggle.dataset.load_dataset`.
2. **Harness & Promotion Gates:**
   - `tools/checks/promotion_gate.py`: Mechanical gate enforcing positive total, ex-best-1 $\ge 0$, green folds $\ge 1/3$, and out-of-sample replication.
   - `tools/eval/wf_stage2.py`: The official two-stage walk-forward evaluator (30-day window, 2h embargo, thresholds from trailing calibration).
   - `tools/checks/check_batch_invariance.py`: Verified passing (one-token-one-decision audit).
3. **Published Submissions & Handshake:**
   - Kernel published at `vijaikm/memecoins-early-buyer-reputation-policy` (completes in 51.1s on Kaggle CPU, byte-identical output).
   - Champion ledger set to `rep_buyer_regime_bundle_gated_tp5` (EXP-018), which cleared the
     promotion gate and solved the two-window dilemma: **+26.06 SOL** over 37 current folds (24.49% precision),
     and **+2.40 SOL** on the truly disjoint earlier 21 folds (28.57% precision, worst day -1.00 SOL).
     The all-zero fallback is retained only as the do-no-harm floor.

---

## 3. The 4 Alpha Frontiers to Reach Top 10

The recent audit proved that parameter tuning on existing features cannot cross the break-even threshold. Reaching Top 10 requires extracting the 4 missing alpha signals:

```mermaid
flowchart TD
    subgraph F1["Frontier 1: Full-Breadth Wallet Reputation"]
        A1["Score all entry-minute buyers (not just top 8)"] --> A2["Empirical Bayes shrinkage with recency weighting"]
    end
    subgraph F2["Frontier 2: Continuation Model P(7|5)"]
        B1["Fit P(max_x >= 7 | max_x >= 5) on resolved winners"] --> B2["Step up tp to 7 only when continuation prob > 69%"]
    end
    subgraph F3["Frontier 3: Miss-Recovery Regressor"]
        C1["Predict E[loss | miss] = max(final_x - 1.3, -1.0)"] --> C2["Tokens retaining pool liquidity exit at -0.4 instead of -1.0"]
    end
    subgraph F4["Frontier 4: Asymmetric Flow Microstructure"]
        D1["PumpSwap AMM buy flow acceleration"] --> D2["Late buy ratio (sec 45-60) and Kyle's lambda"]
    end

    F1 --> Model["Two-Stage EV Engine (wf_ev2.py)"]
    F2 --> Model
    F3 --> Model
    F4 --> Model
    Model --> Gate["tools/checks/promotion_gate.py"]
```

### Frontier 1: Full-Breadth Wallet Reputation
- **Current Bottleneck:** The current pipeline checks only top-8 or top-15 buyers. 82% of tokens have unmapped creators.
- **The Alpha:** Track all wallets participating in the first 60 seconds across the 38k token history. Early-buyer reputation (`rep_buyer_rate5`) provides $3.2\times$ lift (16.0% vs 4.98% base rate). Expanding coverage to all first-minute buyers increases take opportunities while keeping precision high.

### Frontier 2: Continuation Classifier $P(\text{reach } 7 \mid \text{reach } 5)$
- **The Alpha:** A token hitting $5x$ has an empirical $47\%$ chance to reach $7x$.
- When $P(\text{reach } 7 \mid \text{reach } 5) > 69\%$, the expected value of selecting $tp=7$ strictly dominates $tp=5$ ($+5.70$ vs $+3.70$). Training a dedicated continuation head on resolved winners eliminates premature exits on runners.

### Frontier 3: Miss-Recovery Regressor
- **The Alpha:** Misses are not all $-1.00$. Tokens with genuine organic buyers often close the hour at $0.70x$ to $0.90x$ of entry price, yielding a loss of only $-0.40$ to $-0.60$ instead of the $-1.00$ floor.
- Incorporating an empirical miss-recovery prediction into the EV formula ($P \cdot (tp - 1.3) + (1-P) \cdot \mathbb{E}[\text{loss} \mid \text{miss}]$) raises the net EV on tokens with deep pools.

### Frontier 4: Microstructure Flow & Order Imbalance
- **The Alpha:** On PumpSwap parquets, `a_late_buy_share` (volume arriving in seconds 45–60) shows clean monotone separation (6.39% down to 2.99%). Adding Kyle's $\lambda$, intra-minute drawdown, and Order Flow Imbalance (OFI) filters out tokens whose volume is purely front-loaded sniper dumps.

---

## 4. Step-by-Step Execution Plan

### Step 1: Human-Only Telegram / Kaggle Handshake (/link)
> [!IMPORTANT]
> The competition rules mandate that the Telegram bot must verify your Kaggle account before freeze.
1. Open Telegram and search for [@pumpfun_competition_bot](https://t.me/pumpfun_competition_bot).
2. Type `/link` to receive your unique token code.
3. Make a submission on Kaggle containing that code in the description.

### Step 2: Extract Full-Breadth Wallet & Continuation Features
1. Run feature augmentation: expand `tools/eval/starter2_features.py` with:
   - Full participant wallet scoring (`rep_buyer_rate5_broad`).
   - Miss-recovery target: `target_miss_payoff = clip(final_x - 1.3, -1.0, 0.0)`.
   - Continuation target: `target_p7_given_p5`.
2. Inspect AUC using `python tools/eval/feature_auc.py --level 5`. Target: best feature $\ge 0.70$ AUC.

### Step 3: Run the Walk-Forward Sweep across Both Windows
1. Execute `tools/eval/wf_stage2.py` on recent window (2026-10-11 to 2026-10-26):
   ```bash
   python tools/eval/wf_stage2.py --preset rep97 --fold-range -16:0 > scratch/wf_stage2_recent_agg.csv
   ```
2. Execute `tools/eval/wf_stage2.py` on out-of-sample window (2026-09-25 to 2026-10-10):
   ```bash
   python tools/eval/wf_stage2.py --preset rep97 --fold-range -32:-16 > scratch/wf_stage2_oos_agg.csv
   ```
3. Evaluate against the promotion gate:
   ```bash
   python tools/checks/promotion_gate.py --results scratch/wf_stage2_recent_agg.csv --oos scratch/wf_stage2_oos_agg.csv
   ```

### Step 4: Promote and Export to Kaggle Kernel
1. Once a candidate policy passes all 6 promotion checks:
   - Update `CHAMPION.json` with the new sum PnL.
   - Run `python main.py` to write the verified champion manifest.
2. Update `notebooks/published/tp10_abs035_published.ipynb` with the winning model parameters.
3. Push kernel update to Kaggle using `kaggle kernels push -p notebooks/published`.
