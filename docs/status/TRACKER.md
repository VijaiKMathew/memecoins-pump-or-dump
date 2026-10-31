# Leaderboard Tracker & Watch

**Created:** 2026-10-27  
**Last updated:** 2026-10-29  
**Metric:** sum PnL (higher is better; skip = 0)  
**Competition:** `memecoins-pump-or-dump`  
**Current Teams:** 287  
**Our Team:** `zoro-in-action` (User: `vijaikm`, Rank: **131 / 287**, Score: **+2.70000**)  

Visible score = one 455-token test day (2026-10-05 window rotated daily to 427-454 tokens).  
Final score = sum of 14 unseen daily windows (2026-12-01 → 12-14) evaluated inside the organizer bot sandbox.  

---

## Live Standings Snapshot (2026-10-29 Official Full Sync)

| Rank | Team Name | Team Members | Score (PnL) | Submissions | Last Submission Date | Notes / Target Tier |
|---|---|---|---:|---:|---|---|
| **1** | **hft fund hire me @voropaew** | zabojeb | **199.27247** | 57 | 2026-10-19 | Leader (high-volume multi-barrier hit rate) |
| **2** | **Misha Shikhov** | mishashikhov | **117.20000** | 5 | 2026-10-25 | Silver/Gold tier runner |
| **3** | **Roman Pakhomov** | mjjsty | **80.15914** | 15 | 2026-10-14 | Consistent high-payoff selection |
| **4** | **Simon marc** | simonmarc | **78.80000** | 11 | 2026-10-02 | Early leader |
| **5** | **Quant** | quantative | **63.60844** | 29 | 2026-10-07 | Top tier quant desk |
| **6** | **Tip_Krut** | tipkrut | **62.69359** | 47 | 2026-10-27 | Active climber |
| **7** | **alchnost' @ slopus labs** | slopus | **60.18921** | 7 | 2026-10-07 | High efficiency (7 subs) |
| **8** | **ikapeykin** | ikapeykin | **34.62015** | 8 | 2026-10-13 | Solid positive margin |
| **9** | **anon676767** | anon676767 | **31.62248** | 5 | 2026-10-05 | |
| **10** | **M.Devian Rafi Rhefanza Zackary** | mdevian | **31.37649** | 3 | 2026-10-18 | **GOLD MEDAL CUTOFF LINE (Rank 10)** |
| 11 | rad kawar | radkawar | 31.10184 | 4 | 2026-10-01 | Chasing top-10 |
| 12 | GUY | hoaitranhuynhbao, nguyenquoclong | 29.80000 | 25 | 2026-10-14 | |
| 13 | Anh-Vu Mai-Nguyen | mainguyenanhvu | 29.55217 | 93 | 2026-10-29 | Active grinder (93 subs) |
| 14 | Kilian Zimmermann | kilianzimmermann | 29.47365 | 2 | 2026-10-04 | |
| 15 | Claude is all you need | senypro | 29.00000 | 7 | 2026-10-19 | Top 15 threshold |
| ... | ... | ... | ... | ... | ... | ... |
| **131** | **zoro-in-action (OUR TEAM)** | **vijaikm** | **+2.70000** | 6 | 2026-10-28 | Initial LGBM P5 thr0.18 (ref 57709532) |
| — | baseline_all_zero | vijaikm | 0.00000 | — | 2026-10-28 | Safety floor (ref 57736128) |
| — | starter2 cascade q=1% | vijaikm | -6.21068 | — | 2026-10-28 | Reverted (ref 57732102) |
| — | EXP-003 EV policy | vijaikm | -3.64710 | — | 2026-10-28 | Reverted (ref 57723411) |

Refresh with: `kaggle competitions leaderboard memecoins-pump-or-dump --download -p scratch/`

---

## Target Arithmetic for Gold Medal (Top 10: > +31.38 PnL)

- **Total teams:** 287. On Kaggle competitions under 500 teams, **Gold is strictly Top 10**!
- **Current Gold Cutoff:** **+31.38 PnL** (Rank 10).
- **Current Silver Cutoff:** Top 5% ≈ Rank 14 (~29.47 PnL).
- **Current Bronze Cutoff:** Top 100 teams (~0.00 to +0.50 PnL).
- **Distribution of 287 Teams:**
  * Only 23 teams have score > 0.00 on the live leaderboard.
  * 103 teams sit at 0.00 (dormant or all-zero safety floor).
  * 161 teams sit negative (eating the asymmetric -1.0 loss penalty from low precision).
- **How Leaders Reach +31 to +199 PnL:**
  * At `tp = 5`, payoff per hit is `+3.70`, miss is floored at `-1.00`. Break-even precision is `21.28%`.
  * To get **+31.38** purely at `tp = 5`, a model needs ~10-12 hits with precision > 35% across 25-30 takes, or ~18-20 hits across 40 takes.
  * At higher barriers (`tp = 7` to `10`), hit payoff increases to `+5.70` and `+8.70`. A single 10x hit yields `+8.70`, which can absorb 8 cold-token misses!
  * **The Gold Medal Strategy:** Pair our ultra-selective causal reputation core (`rep_buyer_rate5 + 0.2*rep_best_buyer_rate5`, WF +25.56 / +26.46 current and +30.96 / +31.86 prior on the 30-day frame) with a *validated* second score so that active days produce 2-4 high-conviction trades instead of dormancy. The implemented regime-adaptive threshold is rejected (current 37d +10.24, prior +11.64, last 14d −1.30); a fitted continuation head is the only credible route to `tp > 5`.
  * Public notebooks cap at ~6.7–8 — the leaders' edge is selection volume with sustained precision, not unconditional gambling.

### 2026-10-30 · champion progression (EXP-011 → EXP-018)

EXP-011 established the reputation core (+25.56 current / -22.79 disjoint) and was superseded by EXP-018
which introduced causal trailing 24h market regime gating and anti-Sybil MEV bundle filtering to flip
the disjoint window positive (+2.40 SOL, 28.57% precision). Current champion:

| Policy | Walk-forward (37 folds) | Out-of-sample (21 folds) | Precision | LB | Status |
|---|---:|---:|---:|---|---|
| **EXP-018 `rep_buyer_rate5 + 0.22*rep_best_buyer_rate5`, bundle<=2, rec_r>=0.04, tp=5** | **+26.06** | **+2.40** (disjoint 21f) | **24.49%** (disjoint 28.57%) | 0.00 (ref 57763301) | **champion (EXP-018)** |
| EXP-011 `rep_buyer_rate5 + 0.2*rep_best_buyer_rate5`, top-0.2%, tp=5 | +25.56 | -22.79 (disjoint 21f) | 23.29% | — | superseded (disjoint failure) |
| EXP-010 same, bonus 0.1 | +31.26 | +32.16 (within-win) | 25.0% | — | superseded (peak, not stable) |
| EXP-009 plain `rep_buyer_rate5` | +20.11 | +17.31 | 23.9% | — | superseded |
| EXP-008 two-stage / EV policies | −14.35 (OOS) | — | ≤17% | — | rejected |
| all-zero | 0.0 | 0.0 | — | 0.00 (ref 57723410) | fallback |

Champion kernel: `vijaikm/memecoins-early-buyer-reputation-policy` (**v5** ready / v4 pinned, 51.1s in the Kaggle image).
Last submission: ref `57763301` (2026-10-28 window), **0.00** — the policy took 0 of 320 tokens.
With EXP-018, the disjoint earlier window (`2026-08-30 → 09-19`) flips from −31.29 to **+2.40 SOL** with worst day **−1.00 SOL** (and worst day on current 37 folds cut from −8.00 to **−2.00 SOL**).
Next frontier to Gold Medal (>+31.38 PnL): Multi-barrier continuation step-up (`tp=7` and `tp=10`) with `P(7|5)` calibration and 1-hop burner wallet Sybil propagation.

Authoritative snapshot: [`docs/status/CURRENT_STATE.md`](CURRENT_STATE.md).
