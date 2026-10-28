# Leaderboard Tracker & Watch

**Created:** 2026-10-27
**Last updated:** 2026-10-27
**Metric:** sum PnL (higher is better; skip = 0)
**Competition:** `memecoins-pump-or-dump`

Visible score = one 455-token test day (2026-10-05 window). Final score =
sum of 14 unseen daily windows (2026-12-01 → 12-14). Visible rank ≠ final;
a policy with a positive median daily PnL beats a board-gamer.

## Live Standings Snapshot (2026-10-27)

| Tier | Team | Public Score | Notes |
|---|---|---|---|
| Rank 1 (Leader) | hft fund hire me @voropaew | **199.27** | submitted 10-19 |
| Rank 2 | Misha Shikhov | 117.20 | 10-25 |
| Rank 3 | Roman Pakhomov | 80.16 | 10-14 |
| Rank 4 | Simon marc | 78.80 | |
| Rank 5 | Quant | 63.61 | |
| Rank 6 | Tip_Krut | 62.69 | 10-27 (still climbing) |
| Rank 7 | alchnost' @ slopus labs | 60.19 | |
| Rank 8 | ikapeykin | 34.62 | |
| Rank 9 | anon676767 | 31.62 | |
| Rank 10 (cutoff) | M Devian R R Zackary | **31.38** | top-10 target line |
| Ours | baseline_all_zero (champion) | 0.00 | ref 57723410 |
| Ours | EXP-003 EV policy | −3.65 | ref 57723411 (WF −8.91) |
| Ours | creation-only LGBM P5 thr0.18 | +2.70 | ref 57709532 — **demoted**: WF −4.40/7d |
| Ours | starter2 cascade q=1% (other session) | −1.30 / −6.21 | claimed WF +19.0/16d; WF≠live |
| Ours | all-zero champion | **0.00** | ref 57736128 (current champion) |

Refresh with: `uv run python tools/kaggle/kaggle_ops.py leaderboard`.

## Champion Progression

| EXP | Policy | Walk-fwd sum PnL | Per-day min | LB | Status |
|---|---|---:|---:|---:|---|
| EXP-000 | all-zero skip | 0.0 | 0.0 | — | champion |
| EXP-001 | fixed-tp frontier (no info) | −21025.8 | −523.1 | — | rejected |
| EXP-003 | tape features + per-level EV, margin .25 | −8.91 | −8.90 | −3.65 | reverted |
| EXP-004 | + creator/wallet reputation, margin .25 | −23.70 | −9.30 | — | reverted |
| EXP-004b | same, quantile top-1% | −30.69 | −10.00 | — | reverted |
| EXP-007 | spec suite TASK_01–05 (fixed features) | −20.18 (rep) / −14.90 (cascade tp5) | −9.83 | — | reverted |

Sum over ~14 day-folds; column "Per-day min" = worst fold (robustness).

## Target arithmetic for top-10 (~31 visible)

Visible day 455 tokens. Ways writers reached 30–200: 30–80 targeted takes
at tp 3–10 with sustained-hit precision 25–40% (break-even per take at
tp=5 ≈ 17.6%, at tp=10 ≈ 13.4%), *or* a wider net with margin > 0.
Public notebooks cap at ~6.7–8 — the leaders' edge is selection volume
with kept precision, not exotic tp choices.
