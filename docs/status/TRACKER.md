# Leaderboard Tracker & Watch

**Created:** 2026-10-27  
**Last updated:** 2026-10-31 (Revision 5.0 — Global Optima & Gold Medal Edition)  
**Metric:** sum PnL (higher is better; skip = 0)  
**Competition:** `memecoins-pump-or-dump`  
**Current Teams:** 287 (Kaggle Public Sandbox) / 134 (Official Telegram Bot League)  
**Our Team:** `zoro-in-action` (User: `vijaikm`, Public LB Rank: **131 / 287**, Score: **+2.70000**; Bot Handshake `/link`: **COMPLETE**)  

Visible score = one rotating test day (320–455 tokens).  
Final score = sum of 14 unseen daily windows (`2026-12-01 → 2026-12-14`) evaluated inside the organizer bot sandbox (`@pumpfun_competition_bot`).  

---

## Live Standings Snapshot (Official Full Sync)

| Rank | Team Name | Team Members | Public LB (1d) | Official Bot League (32d) | Notes / Target Tier |
|---|---|---|---:|---:|---|
| **1** | **hft fund hire me @voropaew** / **quantative** | zabojeb / quantative | **+199.27** | **+126.91** (`quantative`) | High-volume multi-barrier hit rate |
| **2** | **Misha Shikhov** / **wukiwi** | mishashikhov / wukiwi | **+117.20** | **+59.72** (`wukiwi`) | Selective regime-switching (`+0.47 PnL/take`) |
| **3** | **Roman Pakhomov** / **zabojeb** | mjjsty / zabojeb | **+80.16** | **+50.10** (`zabojeb`) | Consistent high-payoff selection |
| **4** | **Simon marc** | simonmarc | **+78.80** | — | Early leader |
| **5** | **Quant** | quantative | **+63.61** | — | Top tier quant desk |
| **6** | **Tip_Krut** | tipkrut | **+62.69** | — | Active climber |
| **7** | **alchnost' @ slopus labs** | slopus | **+60.19** | — | High efficiency (7 subs) |
| **8** | **ikapeykin** | ikapeykin | **+34.62** | — | Solid positive margin |
| **9** | **anon676767** | anon676767 | **+31.62** | — | |
| **10** | **M.Devian Rafi Rhefanza Zackary** / **g33k4n** | mdevian / g33k4n | **+31.38** | **+11.44** (`Top 10 Bot`) | **GOLD MEDAL CUTOFF LINE (Rank 10)** |
| **20** | **Top 20 Cutoff** | — | **+23.24** | **+3.40** (`Top 20 Bot`) | Silver / High-Tier Cutoff |
| **50** | **Top 50 Cutoff** | — | **0.00** | **−1.79** (`Top 50 Bot`) | Capital Preservation Floor |
| **131** | **zoro-in-action (OUR TEAM)** | **vijaikm** | **+2.70** | **Linked (`v5` ready)** | **Champion `EXP-018`: +26.06 (37f) / +2.40 (21f disjoint)** |

Refresh with: `kaggle competitions leaderboard memecoins-pump-or-dump --download -p scratch/`

---

## Target Arithmetic & Breakthrough Roadmap to Gold Medal (Top 10)

- **Total teams:** 287 on Kaggle, 134 in the Official Bot League. On Kaggle competitions under 500 teams, **Gold Medal is strictly Top 10**!
- **Dual Cutoffs for Top 10 (Gold Medal):**
  * **Official Bot League (Score of Record):** **> +11.44 SOL** cumulative across scored days (`~+6.0 to +12.0 SOL` over 14 days).
  * **Kaggle Public LB / 37-Fold Walk-Forward Benchmark:** **> +31.38 SOL**.
- **Empirical Field Distribution:**
  * On Kaggle LB: only 23 teams (`8.0%`) are positive, 103 (`35.9%`) sit at `0.00`, and 161 (`56.1%`) are negative.
  * In the Official Bot League: 28 teams (`20.9%`) are positive, while 106 teams (`79.1%`) are net negative (losing **−2,405.62 SOL** combined).
- **How We Escape the `EXP-018` Local Optimum (`+26.06 SOL`) to Reach the Global Optimum (`> +31.38 SOL`):**
  1. **Certified Two-Window Floor (`EXP-018`):** `rep_buyer_rate5 + 0.22 * rep_best_buyer_rate5` at `q = 0.998`, `tp = 5`, gated by causal 24h market activity (`rec_r >= 0.04`) and anti-Sybil Jito bundle filter (`bundled_buys_count <= 2.0`). Scores **+26.06 SOL** on current 37 folds (`24.49%` precision, worst day `−2.00`) and **+2.40 SOL** on the disjoint 21-fold bear window (`28.57%` precision, worst day `−1.00`).
  2. **Basin 1 (`SYBIL_BUNDLE_GATE` + Inventory Exit):** Add `curve_inventory_exit_share <= 0.25` and negative creator rug veto (`creator_rug_rate_shrunk <= 0.55`) to eliminate post-migration curve-whale dumps.
  3. **Basin 2 (`MULTI_BARRIER_STEPUP`):** Anchor on `min_mkt_hit5_24h = 0.04` and step up from `tp = 5` (`+3.70`) to `tp = 7` (`+5.70`) or `tp = 10` (`+8.70`) when `score >= 99.92th` pct, `a_sol >= 180 SOL`, and fitted continuation $P(\max_x \ge 7 \mid \max_x \ge 5) \ge 0.69$.
  4. **Basin 3 (`REGIME_ADAPTIVE` + Flow Recall):** Pair the discrete 24h regime gate (`min_mkt_hit5_24h = 0.04`) with late-minute order flow (`a_late_buy_share >= 0.35` & `hawkes_whale_to_retail_excite`) to capture organic momentum on active days.
  5. **Basin 4 (`REPUTATION_BREADTH`):** Expand from top-8 buyers to full 30-day entry-minute participants + 1-hop burner Sybil propagation (`propagate_burner_reputation`).
  6. **Basin 5 (`ORTHOGONAL_CONSENSUS`):** Fuse Pareto-optimal score pillars (`ParetoArchive.synthesize_consensus_expression`) with conditional miss-recovery regression ($\mathbb{E}[\text{loss}\mid\text{miss}] > -0.75$) and 5-seed `SCRC-I` LCB gating.

### Champion Progression Ledger (`EXP-000` → `EXP-019`)

| Policy | Walk-forward (37 folds) | Disjoint OOS (21 folds) | Precision | Worst Day | Status |
|---|---:|---:|---:|---:|---|
| **EXP-018 `rep_buyer_rate5 + 0.22*rep_best_buyer_rate5`, bundle<=2, rec_r>=0.04, tp=5** | **+26.06** | **+2.40** (disjoint 21f) | **24.49%** (disjoint **28.57%**) | **−2.00** (disjoint **−1.00**) | **🏆 Active Champion (`EXP-018`)** |
| EXP-017 un-gated step-up + collapsed arms (`F-29`) | +36.36 | −0.20 (disjoint 21f) | 22.0% (disjoint 20.0%) | −2.00 | Rejected (arm collapse / no 24h regime gate) |
| EXP-011 `rep_buyer_rate5 + 0.2*rep_best_buyer_rate5`, top-0.2%, tp=5 | +25.56 | −22.79 (disjoint 21f) | 23.29% | −4.30 | Superseded (failed disjoint bear window) |
| EXP-010 same, bonus 0.1 | +31.26 | +32.16 (within-win) | 25.0% | −4.30 | Superseded (within-window peak) |
| EXP-009 plain `rep_buyer_rate5` | +19.11 | +16.31 (within-win) | 23.5% | −4.30 | Superseded |
| EXP-008 two-stage / EV policies | +5.71 | −14.35 | 16.7% | −10.00 | Rejected |
| EXP-000 `baseline_all_zero` | 0.00 | 0.00 | — | 0.00 | Do-no-harm fallback floor |

Authoritative snapshot: [`docs/status/CURRENT_STATE.md`](CURRENT_STATE.md).
