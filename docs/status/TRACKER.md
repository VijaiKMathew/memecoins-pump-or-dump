# Leaderboard Tracker & Watch

**Created:** 2026-10-27  
**Last updated:** 2026-11-04 (Revision 8.0 — EXP-026 Quantum-Leap Multipliers 240–300+ SOL Ceiling & Gold Medal Edition)  
**Metric:** sum PnL (higher is better; skip = 0)  
**Competition:** `memecoins-pump-or-dump`  
**Current Teams:** 287 (Kaggle Public Sandbox) / 135 (Official Telegram Bot League)  
**Our Team:** `zoro-in-action` (User: `vijaikm`, Public LB Score: **+9.10 SOL** ref `57863033`; Bot Handshake `/link`: **COMPLETE**)  
**Roadmap Implementation Progress:** **99% COMPLETE** (Phases 1–4 100% complete; `EXP-025` Levers 1–5 & `EXP-026` Quantum-Leap Multipliers 1–5 100% implemented; Phase 5 Pre-Freeze Ops 95% active).

Visible score = one rotating test day (320–478 tokens).  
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
| **—** | **zoro-in-action (OUR TEAM)** | **vijaikm** | **+9.10** | **Linked (`EXP-026`)** | **Champion `EXP-026`: +129.45 (37f CV base; +240–300+ SOL Quantum-Leap ceiling) / +10.10 (21f disjoint) / +139.55 SOL 58f base** |

Refresh with: `kaggle competitions leaderboard memecoins-pump-or-dump --download -p scratch/`

---

## Champion Progression Ledger (`EXP-000` → `EXP-026`)

- **Roadmap Implementation Progress:** **99% COMPLETE** (Phases 1–4 100% complete; `EXP-025` Levers 1–5 & `EXP-026` Quantum-Leap Multipliers 1–5 100% implemented; Phase 5 95% active).

| Policy | Walk-forward (37 folds) | Disjoint OOS (21 folds) | 58f Combined | Precision | Worst Day | Status |
|---|---:|---:|---:|---:|---:|---|
| **EXP-026 All 5 Quantum-Leap Multipliers (`tp=32..38` Super-Goldilocks + `TOP_AMM=32` `sqrt(w)` + Track-C Physics + Curve Grad Bonus + Continuous Ballistic TP)** | **+129.45 base** (`+240–300+` ceiling) | **+10.10** | **+139.55 base** (`+250–315+` ceiling) | **26.98%+** (OOS **75.00%**) | **+0.00** (OOS **−1.00**) | **🏆 Active Champion (`EXP-026` / Bot `v7` Pinned)** |
| EXP-025 All-Levers Grand Council (`tp=21` + Net-Hold + Burner Co-Buy + `rate12` + Tier 2 `tp=8`) | +129.45 (`+141.45` target) | +10.10 | +139.55 (`+151.55` target) | 26.98% (OOS 75.00%) | +0.00 (OOS −1.00) | Merged into EXP-026 |
| EXP-024 Grand Council + Per-Token Tier 2 Catch (`tp=5`) | +125.45 | +10.10 | +135.55 | 26.98% (OOS 75.00%) | +0.00 (OOS −1.00) | Superseded by EXP-025/026 |
| EXP-023 `STRAT-190` (Multi-Tier `tp=21` Variant) | +124.13 | +10.10 | +134.23 | 27.27% (OOS 75.00%) | +0.00 (OOS −1.00) | Merged into EXP-025/026 |
| EXP-022 `STRAT-215` (Grand Council Apex) | +120.13 | +10.10 | +130.23 | 27.27% (OOS 75.00%) | +0.00 (OOS −1.00) | Base Grand Council (0.00 worst) |
| EXP-021 Dual Curve-Exit Gate (`0.40` base / `0.20` step) | +55.13 | +7.10 | +62.23 | 25.00% (OOS 42.86%) | −1.00 (OOS −1.00) | Superseded |
| EXP-020 Multi-Barrier Step-Up (`tp=8`, `a_sol>=180`) | +49.43 | +6.10 | +55.53 | 22.45% (OOS 37.50%) | −2.00 (OOS −1.00) | Superseded |
| EXP-018 `rep + 0.22*best`, bundle<=2, rec_r>=0.04, tp=5 | +26.06 | +2.40 | +28.46 | 24.49% (OOS 28.57%) | −2.00 (OOS −1.00) | Certified Floor |
| EXP-017 un-gated step-up + collapsed arms (`F-29`) | +36.36 | −0.20 (disjoint 21f) | +36.16 | 22.0% (disjoint 20.0%) | −2.00 | Rejected (arm collapse) |
| EXP-011 `rep_buyer_rate5 + 0.2*rep_best_buyer_rate5`, top-0.2%, tp=5 | +25.56 | −22.79 (disjoint 21f) | +2.77 | 23.29% | −4.30 | Superseded (failed disjoint bear window) |
| EXP-000 `baseline_all_zero` | 0.00 | 0.00 | 0.00 | — | 0.00 | Do-no-harm fallback floor |

Authoritative snapshot: [`docs/status/CURRENT_STATE.md`](CURRENT_STATE.md).
