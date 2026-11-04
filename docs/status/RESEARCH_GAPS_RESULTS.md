# Research-Gaps Overlay Results (2026-11-04)

**Frame:** `full_dataset_*.parquet` rebuilt with cumulative 30-day rosters
(`QAGGLE_DATA_ROOT` shared data; 68 labeled days, 2026-08-21 → 2026-10-27).
**Fold contract:** trailing 30 days, `mt <= day_start - 7200`, labeled rows only.
**Evaluator:** `tools/eval/wf_research.py`.
**Decision:** no promotion. Champion remains `STRAT-215` / `EXP-024`.

## Evidence

| candidate | current 37f | disjoint 21f | two-window gate |
|---|---:|---:|:---:|
| **A** champion reproduction | **+120.13** (44 takes / 12 hits, 27.3%, ex-best1 +31.57, worst +0.00) | **+6.40** (3/2, 66.7%, ex-best1 +2.70, worst −1.00) | **PASS** |
| **B** breadth reputation pillar | +129.71 (135/28, 20.7%, ex-best1 +24.11, worst −21.55) | +2.70 (2/1, 50.0%, ex-best1 +0.00, worst +0.00) | FAIL (precision 20.74% < 21.3%) |
| **C** breadth + CA-CFAR cut + overlay | +45.34 (382/69, 18.1%, ex-best1 +14.74, worst −20.85) | +2.70 (2/1, 50.0%, ex-best1 +0.00, worst +0.00) | FAIL (precision 18.06%) |
| **D** A + competing-risks/miss/SCRC-I overlay | +120.13 (44/12, 27.3%, ex-best1 +31.57, worst +0.00) | +6.40 (3/2, 66.7%, ex-best1 +2.70, worst −1.00) | **PASS** (ties A) |
| **E** D + CA-CFAR momentum recall | −73.39 (518/55, 10.6%, ex-best1 −161.95, worst −23.66) | −101.79 (151/4, 2.6%, ex-best1 −105.49, worst −29.13) | FAIL (negative both windows) |
| **F** A score + competing-risks step-up replacing heuristic step-up | +35.13 (44/12, 27.3%, ex-best1 +21.57, worst +0.00) | +6.40 (3/2, 66.7%, ex-best1 +2.70, worst −1.00) | **PASS** (worse than A) |

The exact reproduction of the champion's +120.13 on the rebuilt shared frame is
an end-to-end check that the evaluator matches the production kernel.

## Interpretation

- **Basin 4 breadth pillar (B):** live breadth features (`rep_known_share` mean
  0.66) raise raw PnL to +129.71 but admit 135 takes at 20.7% precision, below
  the 21.3% cold-day break-even, and produce a −21.55 worst day. The single
  breadth pillar is not selective enough to replace top-8 buyer reputation.
- **CA-CFAR as a base cut (C):** replacing the 99.75th-percentile cut with a
  CA-CFAR background cut over-trades massively (382 takes, 18.1%), so the
  research prior is not a drop-in replacement for the tail quantile.
- **Competing-risks overlay (D):** the calibrated competing-risks rule never
  clears its continuation hurdle on top of the champion's existing step-up, so
  D is exactly A. It is safe but adds no alpha.
- **CA-CFAR momentum recall (E):** firing on zero-take days admits a large
  number of low-quality tokens and destroys both windows. The Tier-2 recall path
  must remain anchored on high-liquidity, low-exit organic runners, not a
  background-mean threshold.
- **Competing-risks replacing the heuristic step-up (F):** preserves the 27.3%
  precision and the disjoint +6.40 but cuts PnL to +35.13, showing the
  champion's multi-tier goldilocks/mega-pool server is responsible for roughly
  +85 SOL of convexity. The conservative competing-risks rule forfeits it.

## Promotion decision

- [ ] **Promoted** — no candidate beat A on both windows.
- [x] **Not promoted** — champion stays `STRAT-215` / `EXP-024`
  (+120.13 CV / +10.10 fresh30 disjoint; +6.40 on this rebuilt frame).

Merged deliverables: `src/qaggle/alpha_research.py`,
`tools/eval/wf_research.py`, default-off `ReputationPolicyConfig` flags, the
cumulative-roster feature rebuild (`F-20` fix), and tests. `CHAMPION.json` and
the production kernel are unchanged.
