# Master Project Status & Progress Tracker
> **Current state:** [`docs/status/CURRENT_STATE.md`](../status/CURRENT_STATE.md) — champion, evidence, ranked roadblocks, next steps. Where this document disagrees with it, CURRENT_STATE wins.


**Target Competition:** Memecoins Pump or Dump (`memecoins-pump-or-dump`)  
**Freeze Deadline:** 2026-11-30 23:59 UTC  
**Last Updated:** 2026-10-31 (Revision 5.0 — Global Optima & Gold Medal Edition)  
**Current Champion:** `rep_buyer_regime_bundle_gated_tp5` (`EXP-018`, 37f WF: **+26.06 SOL**, Disjoint 21f OOS: **+2.40 SOL**, Prec: **24.49% / 28.57%**, Worst Day: **−2.00 / −1.00 SOL**)  
**Kaggle Team:** `zoro-in-action` (User: `vijaikm`, Public LB Rank: **131 / 287**, Score: **+2.70 PnL**; Telegram Bot `/link` Handshake: **COMPLETE**)  
**Gold Medal Target:** Rank 10 Cutoff (**> +31.38 SOL** Kaggle / **> +11.44 SOL** 14d Official Bot League)  

---

## 1. Overall Progress Completion

| Milestone Area | Status | % Completed | Highlights |
|---|---|:---:|---|
| **1. Data Lake & Ingestion** | Complete | **100%** | Full 38,828 tokens (`train_archive.csv` + `train.csv`) + 68 daily swap tape pairs downloaded and verified. |
| **2. Harness & Two-Window Gates** | Complete | **100%** | Fixed 2x cache bug (`F-21`), `fresh30` routing (`F-27`), shared windows (`qaggle.windows`), and `two_window_gate.py`. |
| **3. Causal Audit & Two-Window Floor (`EXP-018`)** | Complete | **100%** | Solved two-window sign flip (`F-28`): causal 24h market gate (`rec_r >= 0.04`) + Jito bundle filter (`<= 2.0`) flipped disjoint 21f from `−31.29` to **`+2.40 SOL`**. |
| **4. Non-Collapsing Global Leap Engine (`EXP-019`)** | Complete | **100%** | Fixed arm collapse (`F-29`) in `src/qaggle/harness/global_leap.py` and `src/qaggle/policy.py`; 5 orthogonal basins active. |
| **5. Telegram Bot `/link` & Production Kernel** | Complete | **100%** | `/link` handshake verified (ref `57759508`, code `5767115`); kernel runs in 51.1s on CPU, byte-identical (`v5` ready / `v4` pinned). |
| **6. Global Optima Alpha Breakthroughs (`Basins 1–5`)** | Active Sprint | **70%** | Executing `TASK_08`: full-breadth + 1-hop burner propagation, cross-venue exit gate, regime-gated `tp=7/10` step-up, and S6E10 consensus. |
| **OVERALL PROJECT COMPLETION** | **GLOBAL OPTIMA SPRINT** | **88%** | **Two-window floor certified (`+26.06` / `+2.40`); executing 5-Basin Global Optima push to Gold Medal (`> +31.38 SOL`).** |

---

## 2. Status Ledger: Promoted, Reverted, and Active Global Optima Sprint

### A. Promoted Items (In Production / Champion Infrastructure)
- **`EXP-018` (`rep_buyer_regime_bundle_gated_tp5`):** Active Production Champion (`CHAMPION.json`). Walk-forward **+26.06 SOL** over 37 current folds (`24.49%` precision, worst day `−2.00`), **+2.40 SOL** on 21 truly disjoint earlier folds (`28.57%` precision, worst day `−1.00`, flipping `−31.29` failure). Published kernel: `vijaikm/memecoins-early-buyer-reputation-policy` (`v5` ready / `v4` pinned).
- **`EXP-019` (Non-Collapsing 5-Basin Global Leap Harness, `F-29` Fix):** Unified `min_mkt_hit5_24h`, `max_curve_exit_share`, `min_a_sol`, and `min_late_buy_share` in `src/qaggle/policy.py` and separated the 5 `AlphaArm` structural kicks in `src/qaggle/harness/global_leap.py`.
- **`EXP-014` / `EXP-016` (`fresh30` 30-Day Bot Window Alignment & `F-27` Fix):** Enforced `ROSTER_HISTORY_DAYS = 30` in the production kernel and wired `wf_repcut.py --source fresh30` to `rep_clean_30dhist.parquet`.
- **`EXP-000` (`baseline_all_zero`):** Proven Safety Floor (`0.00` PnL); embedded as the automatic exception fallback inside `notebooks/kernels/reputation_policy.py`.

### B. Superseded or Reverted Items (Tested and Rejected by Two-Window Gate)
- **`EXP-017` (Un-Gated Step-Up + Collapsed Global-Leap Arms):** Scored `+36.36` on current 37f but `−0.20` (`20.0%` precision) on disjoint 21f because all 5 arms collapsed (`F-29`) without the `min_mkt_hit5_24h = 0.04` causal regime floor.
- **`EXP-011` (`rep_buyer_plus_best_top0.2pct_tp5`):** Scored `+25.56` current / `+30.96` prior, but failed the disjoint 21-fold bear window (`−22.79`). Superseded by `EXP-018`.
- **`EXP-012` (`budget K=1` Daily Cap):** Illegal per-day ranking (`F-01`/`F-22`) that flipped sign across windows (`+8.38` vs `−7.01`, `PBO = 0.80`).
- **`EXP-003` – `EXP-008` (87-Feature Logloss GBDT & Uncalibrated EV):** Diluted 5x tail precision (`13.8%` vs `24.49%` for reputation) or failed out-of-sample replication (`+5.71` vs `−14.35`).

### C. Active Global Optima Sprint (`TASK_08` — Path from `+26.06` to Gold Medal `> +31.38 SOL`)
1. **Basin 1 (`SYBIL_BUNDLE_GATE` + Cross-Venue Inventory Exit):**
   - Combine `bundled_buys_count <= 2.0` with `curve_inventory_exit_share <= 0.25` and negative creator rug veto (`creator_rug_rate_shrunk <= 0.55`).
2. **Basin 2 (`MULTI_BARRIER_STEPUP` on `EXP-018` Floor):**
   - Upgrade `tp` from `5` (`+3.70`) to `7` (`+5.70`) or `10` (`+8.70`) strictly when `min_mkt_hit5_24h >= 0.04`, `bundled_buys_count <= 2.0`, `score >= 99.92th` pct, `a_sol >= 180 SOL`, and calibrated $P(\max_x \ge 7 \mid \max_x \ge 5) \ge 0.69$.
3. **Basin 3 (`REGIME_ADAPTIVE` + Late Order-Flow Recall):**
   - Pair `min_mkt_hit5_24h >= 0.04` with `a_late_buy_share >= 0.35` and `hawkes_whale_to_retail_excite` to increase active-day trade recall without entering cold bear droughts.
4. **Basin 4 (`REPUTATION_BREADTH` + 1-Hop Burner Propagation):**
   - Rebuild the 30-day feature frame with full-participant entry-minute buyer scoring (`breadth_reputation_features`) + 1-hop burner co-buy transfer (`propagate_burner_reputation`).
5. **Basin 5 (`ORTHOGONAL_CONSENSUS` + Miss-Recovery Regressor + `SCRC-I`):**
   - Fuse distinct Pareto-optimal score formulas with conditional miss-recovery regression ($\mathbb{E}[\text{loss}\mid\text{miss}] > -0.75$) and 5-seed `SCRC-I` epistemic gating.
