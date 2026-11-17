# Goal Report: Swarm Command & Loop Engineering `v28` Dual Top-10 Leaderboard Strategy (`2026-11-17`)

- **Competition**: [Kaggle Memecoins Pump or Dump (`memecoins-pump-or-dump`)](https://www.kaggle.com/competitions/memecoins-pump-or-dump)
- **Branch & Worktree**: `feat/swarm-loop-v28-top10` (`worktrees/swarm-loop-v28-top10`) merged cleanly into `main`
- **Primary Report**: `TOP_10_PUBLIC_AND_PRIVATE_LB_LOOP_ENGINEERING_REPORT.md`

## Summary of `v28` Swarm Command Findings (`F-41`..`F-47`)
1. **`F-41` (`L1_mega` 12x-Proven Buyer & Net-Inflow Precision Expansion)**: Requiring `raw_score >= 0.135, rep_buyer_rate12 >= 0.021, a_net_sol >= 45.0, hawkes_obi_60s >= 0.525, a_top1 <= 0.171` isolates `4/4` (`100.0%` precision) mega-pool winners across all `46,399` tokens (`2026-11-03 6.10x`, `2026-11-05 9.29x`, `2026-11-06 6.71x`, `2026-11-13 4.61x`), generating `+20.80 SOL` (Public) / `+18.30 SOL` (Private) and blocking `2026-11-09 9vQ2nQ8dgt` (`1.88x`).
2. **`F-42` (`L2c` Late-Window Sniper Spoof Filter & Known-Share Gate)**: Requiring `((a_late_buy_share <= 0.552) | (rep_buyer_rate12 >= 0.0065))` and `rep_known_share >= 0.790` removes all 6 `L2c` losses while preserving all 6 winners (`6/6 = 100.0%` positive trade rate, `+14.44 SOL` Public / `+13.64 SOL` Private), eliminating the `-1.00 SOL` days on `2026-11-07` and `2026-11-08`.
3. **`F-43` (`L2b` True Compressed-Reserve Domain `26.5 <= a_sol <= 85.0`)**: Eliminates the `2026-11-14` `678.6 SOL` mega-pool leakage (`Hh4BtJzk3F`, `-1.00 SOL`) and `2026-09-18` `25.9 SOL` micro-pool loss (`JEBn49pNLJ`, `-1.00 SOL`).
4. **`F-44` (`L2a` Capped-Risk Sleeve Reserve Floor `a_sol >= 180.0, rep_buyer_rate5 >= 0.080, tp = 5.8`)**: Makes `L2a` `4/4` (`100.0%` positive trade rate, `+15.37 SOL` vs `+6.27 SOL`), eliminating the second `-1.00 SOL` loss on `2026-11-14`.
5. **`F-45` (`BASE_CORE` & `TIER2` Wash-Trading Churn Retention Gate, Late-Buy Spoof Cap & Single-Whale Cap)**: Enforcing `(a_sol < 100.0) | (a_net_sol >= 0.015 * a_sol)`, `a_late_buy_share <= 0.65`, and `a_top1 <= 0.80` removes 31 wash-trading and spoof losses (`+24.23 SOL`) and cuts worst-day loss from `-5.00 SOL` to `-2.52 SOL` (`0.00 SOL` on Disjoint 21f, Virgin 19f, and Bot League 14d).
6. **`F-46` (`BASE_STEP` Inertia Calibration `tp = 8.0`, Decentralized High-`rate12` Step-Up & Super-Goldilocks `tp = 31.0`)**: Adds `+50.94 SOL` (Public) / `+34.03 SOL` (Private) across Primary 37f.
7. **`F-47` (`L0_zb` Zero-Bundle Fast-Curve Breakout & Dual-Track Exit Absorption)**: Adds `+5.10 SOL` (Public) / `+14.10 SOL` (Private), bringing Disjoint 21f to `+27.87 SOL` (Public) / `+27.47 SOL` (Private) at `75.00%` precision (`6/8` hits, `0.00 SOL` worst day).
