# Adversarial audit: why the leaderboard score is not jumping

**Date:** 2026-11-06
**Question:** the repo claims `+129.45 SOL` (37-fold CV) and a `+240 to +300+ SOL`
"Quantum-Leap ceiling", yet the Kaggle public leaderboard is stuck around `+9.10`
and the two most recent kernel versions scored `0.000` and `-1.000`. Why does the
score not jump by a huge amount?

**Verdict:** this is **not primarily a modelling bug**. It is a category error
(a 37-day sum is being compared with a one-day score) layered on top of a policy
that is deliberately near-dormant, plus extreme day-concentration in the CV total.
A single day's score cannot jump by `+129`; and on most days the policy does not
trade at all.

---

## 1. The two numbers are not the same unit

| quantity | what it is | value |
|---|---|---:|
| `cv_score` | **sum of PnL over 37 labelled days** | `+129.45 SOL` |
| per-day CV average | `129.45 / 37` | `+3.50 SOL/day` |
| best CV day | `129.45 - ex_best_1(+36.89)` | `+92.56 SOL` |
| best-day share of CV | `92.56 / 129.45` | **71.5%** |
| Kaggle public LB | **one rotating day**, best submission retained | `+9.10 SOL` |
| latest kernel days | `v19` / `v20` (2026-11-04) | `0.000` / `-1.000` |
| diluted OOS | 21 disjoint earlier days, **4 takes total** | `+10.10 SOL` |

The public leaderboard is a **single day**. The `+129.45` is the sum of 37 days.
Even if the CV were perfectly honest, one day's expected contribution is
`+3.50`, not `+129.45`. Quoting the sum next to the one-day LB ("4-8x gold medal
targets") is the single largest source of the false expectation.

---

## 2. Where the CV total actually comes from

The 37-fold total is dominated by one day:

- total `+129.45`, ex-best-1-day `+36.89` → the best day is `+92.56`.
- **~72% of the entire 37-fold PnL is a single day.**
- The same shape appears at the certified floor (EXP-018, per-day frame in
  `scratch/wf_repcut_rows.csv`, `q=0.002`, `tp=5`, 21 days):

```
days                    21
total PnL               +4.50
takes / hits            15 / 4   (26.67% precision)
active days             10 / 21  (47.6%)
zero-take days          11
best day                +6.40
best-day share of total 142.2%   <-- the best day is larger than the whole total
ex-best-1-day           -1.90    <-- remove one day and the strategy is negative
worst / median / p90    -1.84 / 0.00 / +1.70
```

This is a lottery-like payoff, not a smoothly compounding one. On a random
single day the modal outcome is **0.00 (no trade)** or **-1.00 (one miss)**.
That is exactly what the recent leaderboard shows.

---

## 3. Five root causes, ranked

### R1 — The policy is near-dormant in the live bot league (largest effect)

`ranking_history.csv` (39 days, 153 participants):

```
participant  days  active_days  takes  cum_pnl  avg_takes/day
vijaikm         5       0          0     0.00      0.00
quantative     36      34        694   146.52     19.28
```

Our bot took **zero trades on all five scored days** (2026-10-30 → 2026-11-03).
Zero trades → `0.000` PnL → the leaderboard cannot move. The champion is built to
skip: the causal 24h regime gate (`rec_r >= 0.04`), the 99.8th-percentile score
cut, and the anti-Sybil gates stack multiplicatively. This is the documented
"selectivity moat", but it has crossed into **inactivity**.

A 0.00 worst day is not risk control here; it is the arithmetic of not
participating. The `0.00 SOL worst day` headline in `CHAMPION.json` should be
read as "we did not trade", not "we controlled drawdown".

### R2 — Single-day payoff is discrete and small at 1–2 takes/day

The champion takes `63 / 37 = 1.70` tokens per day on CV. On the disjoint OOS it
takes `4 / 21 = 0.19` per day. With `~27%` precision, a one-take day is:

- `+3.70` with probability `~27%` (hit at `tp=5`),
- `-1.00` with probability `~73%` (miss).

So the expected single-day result is close to zero and the *variance* is one
unit. To move a one-day LB by tens of SOL you need either many takes or a high
`tp` hit. Our `tp=32..38` tiers are rare by construction (`q=0.9996`,
`a_wallets >= 110`, `OBI >= 0.72`, ...), so they almost never fire on a given day.

### R3 — The top of the leaderboard is a different regime: high activity

`ranking_history.csv` makes the structural difference explicit:

- top cumulative participant `quantative`: 694 takes over 36 days (`19.3/day`),
  34/36 active days (94%), cumulative `+146.52`.
- our team: 0 takes over 5 days (0% active), cumulative `0.00`.
- per participant-day PnL: mean `-0.72`, median `0.00`, p90 `+4.40`,
  p99 `+15.20`, max `+55.61`.
- takes bucket means: `1` take `-0.02`; `3–5` takes `-0.81`; `>50` takes
  `-13.23`; but the top single days are multi-take days (`+55.61` on 55 takes,
  `+35.00` on 11 takes, `+30.50` on 2 takes).

Overtrading is negative on average, but **zero trading is also zero**. The
winning region is "many *high-quality* takes", which is where the top teams live
and where our policy does not.

### R4 — The honest out-of-sample expectation is ~+10, not ~+130

- 21 disjoint earlier folds: `+10.10`, **4 takes**, 3 hits (`75%` precision),
  ex-best-1 `+6.40`.
- Linear 14-day expectation from that window: `10.10 / 21 * 14 = +6.73`.
- The live 5-day bot window: `0.00`.

`+129.45` is an in-window CV total whose hyperparameters were selected on the
same folds (the repo already documents this upward bias in EXP-011). It is an
optimistic upper bound, not the expected 14-day score. The gap between `+129.45`
and `+10.10` is the model-risk the docs were not carrying.

### R5 — Kaggle retains the best submission, so bad days never lower the displayed score

The displayed `+9.10` (ref `57863033`, 2026-11-02) is the best single day so far.
Later submissions at `0.000` (ref `58016335`) and `-1.000` (refs `58016976`,
`58020740`) do **not** replace it. Therefore:

- the public score only moves when a new day beats `+9.10`;
- with a one-take policy, a new day beats `+9.10` only via a multi-hit day or a
  high-`tp` hit;
- a `-1` day looks like "the score is not jumping", but it is actually a
  non-qualifying day that Kaggle discards.

This is why the LB can look frozen while the kernel "improves" in CV.

---

## 4. Steelman: "the policy is right, the LB is just one noisy day"

Partially true, and it is why the correct response is **not** to abandon
selectivity. But the steelman fails on two counts:

1. **Dormancy is not noise.** Five consecutive scored days with zero takes is a
   structural property of the gate stack, not a bad draw. If the live regime
   keeps `rec_r < 0.04`, the bot will keep scoring `0.00` through the 14-day
   window.
2. **The best-day concentration survives the OOS cut.** Even the disjoint OOS
   is `+10.10` with 4 takes and an ex-best-1 of `+6.40`; the point estimate is
   thin. Reporting `+129.45` as the expected result is not supported by any
   out-of-sample window.

The honest framing is: **"we have a sparse, right-tail option strategy whose
in-sample sum is large but whose per-day expectation is a few SOL and whose live
take rate has recently been zero."**

---

## 5. What would actually make the score jump

Ranked by expected effect, not by CV optics:

1. **Raise the live take rate on active days** (target several high-quality
   takes/day, not 0–1). The top teams are at `5–20/day`. This is the only lever
   that changes the *number of draws* from the payoff distribution. It must be
   validated on both windows with the existing two-window and precision gates —
   do not simply lower the quantile.
2. **Keep the cold-day skip, but define "cold" causally and less aggressively.**
   The current gate can zero out a whole week; a rolling activity floor plus a
   per-day *minimum exploration* rule (still one-token-one-decision, no best-N
   ranking) would prevent long zero streaks.
3. **Report per-day distribution, not the sum.** Median day, active-day fraction,
   ex-best-1, and best-day share belong next to every CV number. This audit tool
   computes them automatically.
4. **Treat `0.00 worst day` as suspicious until active-day fraction is shown.**
   A dormancy gate should be part of promotion evidence.
5. **Stop quoting the projected `+240–300` ceiling.** It is a projection with no
   out-of-sample support; it actively misleads prioritisation.

---

## 6. Implemented in this change

- `tools/eval/leaderboard_gap_audit.py`
  - `summarize_daily_pnl`: per-day total, takes/hits/precision, active-day
    fraction, zero-take days, best-day share, ex-best-1, median/p90, linear
    14-day expectation.
  - `dormancy_verdict`: fails promotion evidence whose active-day fraction or
    takes-per-active-day is too low (defaults `20%` / `1.0`).
  - `ranking_participant_summary`: live bot-league dormancy from
    `ranking_history.csv`.
  - CLI prints a markdown report, writes JSON, and exits non-zero on a dormancy
    failure.
- `tests/test_leaderboard_gap_audit.py`: 10 unit tests covering the math, the
  dormancy gate, and the live-participant summariser.
- This report.

No champion-policy constants were changed: increasing the take rate is a strategy
change that must pass the two-window gate on both the 37-fold primary and the 21-
fold disjoint window. This change makes the failure mode measurable and blockable
first.

---

## 7. Reproduction

```bash
uv run python tools/eval/leaderboard_gap_audit.py \
  --wf-rows scratch/wf_repcut_rows.csv --q 0.002 --tp 5 \
  --ranking-history data/competition/ranking_history.csv \
  --participant vijaikm \
  --out scratch/leaderboard_gap_audit.json
```

Observed on 2026-11-06: 21-day frame `+4.50` total, best-day share `142.2%`,
ex-best-1 `-1.90`; live participant `vijaikm` 0 active days / 5, 0 takes.

## 8. Limitations

- `scratch/wf_repcut_rows.csv` is an EXP-018-era per-day frame (21 days), not the
  current 37-fold champion frame; it is used to show the *shape* of the
  distribution, which is corroborated by the champion manifest aggregates
  (`+129.45` total, `ex-best-1 +36.89`).
- `ranking_history.csv` is the public bot-league record and lags Kaggle; it is
  the best available proxy for live dormancy.
- A single-day LB comparison is inherently noisy; this audit does not claim the
  policy is bad, only that the *expected change per day* is small and the
  documented comparison was mis-scaled.
