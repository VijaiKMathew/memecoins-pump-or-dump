# Submissions ledger (append-only)
> **Current state:** [`docs/status/CURRENT_STATE.md`](../status/CURRENT_STATE.md) — champion, evidence, ranked roadblocks, next steps. Where this document disagrees with it, CURRENT_STATE wins.


| date | source | file | checks | walk-fwd | kaggle/bot | notes |
|---|---|---|---|---|---|---|
| 2026-10-27 | `tools/eval/baseline.py` | `scratch/submission_baseline.csv` ✅ | check_submission + check_pitfalls pass | n/a (no decision) | — | all-zero baseline |

Note: scoring happens on the Telegram bot pipeline; 5 *failed* attempts/day
is the enforced limit (discussion 743975). Log every CSV promoted to
`submissions/` with its walk-forward table reference in EXPERIMENTS.md.

| 2026-10-30 | `notebooks/published/reputation_policy_cascade.ipynb` (v5, EXP-018) | `notebooks/kernels/reputation_policy.py` | check_kernel_readiness + check_submission + check_pitfalls + check_batch_invariance + two_window_gate pass | **+26.06** (37 current folds, 24.49% prec, worst -2.00) / **+2.40** (21 disjoint folds, 28.57% prec, worst -1.00) | **Bot v5 verified locally (51.1s CPU, byte-identical); ready for `/use v5` on `@pumpfun_competition_bot`** | Promoted Champion (`EXP-018`): adds causal trailing 24h market activity gate (`rec_r >= 0.04`) and anti-Sybil Jito bundle gate (`bundled_buys_count <= 2.0`), flipping disjoint 21f from -31.29 to +2.40 SOL. |
| 2026-10-29 | `notebooks/published/reputation_policy_cascade.ipynb` (v4, EXP-014) | Telegram bot upload | pass | +25.56 current / +30.96 prior (fresh30) | **ref 57763301 LB 0.000 / Bot v4 pinned (`/use v4`)** | 30-day rolling roster history enforced (`ROSTER_HISTORY_DAYS = 30`); 50s CPU runtime; 0 takes on cold 2026-10-28 window. |
| 2026-10-29 | `notebooks/published/reputation_policy_cascade.ipynb` (v3) | Telegram bot upload | pass | +26.56 (37 folds, cache) | **Bot v3 registered & verified** | Static check passed, AI safety passed, sandbox trial passed, look-ahead check passed (quarter/half/three-quarters test day cut invariance verified). Bot trial on 2026-10-28: +0.0000 (0 takes, cold day). Pin set via `/use v3`. |
| 2026-10-29 | `sample_submission.csv` via Telegram `/link` | ref 57759508 (code: 5767115) | pass | — | **57759508 LB 0.000** | Handshake verified: linked as `vijaikm`. Bot v1 trial score: +0.0000 |
| 2026-10-28 | `scratch/submission_baseline.csv` | champion all-zero | pass | — | **57723410 LB 0.000** | champion submission |
| 2026-10-28 | `scratch/submission_exp003.csv` | EXP-003 EV policy | pass | −8.91 (6 folds) | **57723411 LB −3.647** | reverted; WF sign matched LB |
| 2026-10-27 | `scratch/submission_initial.csv` | creation-only LGBM P5 thr0.18 (other session) | pass | — | **57709532 LB +2.700** | best repo submission so far |
| 2026-10-28 | `scratch/submission_starter2.csv` | starter2 port: tape+launch+wallet-reputation cascade, tp=5, Q=1% | check_submission + check_pitfalls pass | +19.0 (16 folds, 10/16 green, 19.8% prec) | **57725383 LB −1.300** | 6 takes, 1 hit; reverted (champion unchanged) |
| 2026-10-28 | `scratch/submission_starter2_q2.csv` | starter2 q=2% (stale 454-row window) | pass locally | +16.6 (16 folds) | **57731855 ERROR** | 454 rows vs 427 expected — data rotated; invalid |
| 2026-10-28 | `scratch/submission_starter2.csv` | starter2 cascade q=1% tp=5, fresh 10-27 window (427 rows) | pass | +19.0 (16 folds) | **57732102 LB −6.211** | 18 takes, ~3 hits (16.7% prec, below 21.3% cold-day bar) |
| 2026-10-28 | `scratch/submission_baseline.csv` | all-zero (re-promoted after WF demotion) | pass | 0.0 | **57736128 LB 0.000** | champion |
| 2026-10-28 | `submissions/submission_starter2*.csv` | starter2 cascade q=1% (other session) | pass | +19.0/16d (claimed) | 57725383 LB −1.300 / 57732102 LB −6.211 | not promoted: WF≠live |
| 2026-10-28 | `scratch/submission_starter1.csv` | starter1 counts tp=5 | pass | −4.40/7d | — | not submitted |
| 2026-10-28 | `submissions/submission_rep_policy_2026-10-27.csv` | EXP-009 reputation policy (tp=5, abs cut 99.8th pct) | check_submission + check_pitfalls pass | +19.11 (37 folds), OOS +16.31 | not submitted (daily limit 5/5 used; policy takes 0 tokens on the 10-27 window) | champion artifact |
| 2026-10-28 | `submissions/submission_rep_policy_final.csv` | EXP-011 champion: rep_buyer_rate5 + 0.2*rep_best_buyer_rate5, tp=5, abs cut 99.8th pct | check_submission + check_pitfalls pass | +26.56 (37 folds), OOS +32.86 | pending (5/5 daily quota used; policy takes 0 tokens on the 10-27 window) | champion artifact, kernel v3 published |
