# Prepared 2026-10-27 from public Kaggle writeups + host substack.
> **Current state:** see [`docs/status/CURRENT_STATE.md`](../status/CURRENT_STATE.md) — champion, evidence, ranked roadblocks, next steps. This document is a snapshot from its date; where it disagrees with CURRENT_STATE, CURRENT_STATE wins.


Shipped notes.

# Read with docs/research/competitions/2026-10-27-public-frontier.md.

## 1. Winning drawups with careful methodology

This competition with own structure: per-day tape features, per-token take
or skip, payout of take-profits. Kaggle-proper competitions with a racing
or per-token crypto selection and a payout surface are the closest
analogues.

## 2. DRW Crypto predict (crypto, pure tabular, 2025)

- **1st (DRW solution 1st):** 3-layer MLP protagonist (0.124 public /
  0.131 private) with XGB support; purged group time-series split (6
  groups ~2mo, gap=1); the feature method is the transferable core:
 (a) cluster primitives at intra-correlation 0.6, keep the medoid per cluster; (b) drop near-zero target-uncorrelated features; (c) XGB
     per-fold SHAP top-20 consistency → ~30 splits-elite feature set;
 (d) ad-hoc linear combinations of those; (e) AutoEncoder deep features (biggest single cv jump); (f) mlps: loss 0.6·MSE + 0.4·Pearson with a Pearson validation metric.
 - Later reg misery on updated data "features losing strength as time
     unfolds"; re-add old features one-by-one to see which survive.

*Transfer:* don't hunt exotic edges with exotic maths; win CV by surgical
feature shortlist: denser grouping (SHAP-consistency) > breadth. Stateful
feature recipe: 40-60 medoid/collapsed features, streamed per-day.

## 3. DRW 40th/1091 lesson rides (toolboxin 2025)

- quantifight noise baseline: random Pearson spreads −0.005..+0.006 → "if
  CV moves at the 3rd decimal, you spin wheels".
- - pre-built modular pipeline plus four time-series folds with forecasting dates fixed in advance.
- LB vs CV divergence handled by shooting 2 submissions: one for the
  board's regime, one robust:
- - keep features only if cv delta exceeds the 3rd decimal.
- - keep extreme labels in train (tail signal); a leverage-distance feature captured fat tails; winsorizing labels hurt.

*Transfer:* noise floors mean we AT WALK-LEVEL fold judge features by Std
differences + decile monotonicity, not exhaustive scan. For our PnL sum
metric: wobbly mean vs. variance measure (mean − 0.25·std) instead of raw
mean. Leaving extreme max_x in train is right: those are the paybill.

## 4. Ubiquant 1st "betting strategy" (2022, tabular market)

- LGBM×5 folds + light TabNet; find trades in Cohen-Cobblestone by scoring
  separation; ensemb SUM with market-risk view; see chips in time decay
  with audience-recency weighting.

*Transfer:* modest: 5-fold LGBM bagging + recency weighting match our
seeking.

## 5. G-Research crypto 2nd (2022, forecasting with market features)

- notes LB is luck-sensitive ("~60% chance of dropping below 2nd on an update"); —
  private weeks are luck-sensitive; position yourself by day-median not
  day-total. Handled by evaluating an ensemble of fold-fits under many
  random seeds.

*Transfer:* our final %14 bot days ≈ their private updates: fit and appraise
per-seed variances; select a policy whose per-day PnL median is robust.

## 6. Host's own hunter writeup (Brayan Sorgho's "sniper" economics)

Host-adjacent research on a real pump.fun wallet ("a sniper that bets in notches") — dataset: bot bought 16,163 tokens, size discrete (multiples of
4/81 SOL), hit rate 55-79% by notch. Relevant laws:
 - entry timing inside own deployment slot (minutes), lat~0s;
 - position size is a confidence score (notch), monotone in outcome;
 - capture only 6.8% of the theoretical move (execution/degradation).
 - selection lift x3.65 for 1.5x in 5s, x4.4 for 2x in 10s vs base 21.9%.
WHY IT IS IMPORTANT: zhen confirm the a-prize's 60s entry — the size of an
examined wallet's buy before enter (in the 60s window after migration) is
a Notch-like proxy for what a judge would stake; modeling conviction, not
binary, is the correct stepwise approach; our PnL should grade tp size or
skip — exactly the per-level EV design of the public notebooks.

## 7. Tabular ensemble playbook (silver-belt style)

- 5-seed averaged GBDT base + modest diversification; choose by OOF
  sum-PnL; monotone where economics suggests (e.g. more insider overhang
  → lower survival prob; more first-minute depth → higher prior);
  threshold constants never tuned on eval days.

## 8. What was NOTed for this rule set

- People who per-day top-Ns over rank may score public but already scored
  earlier classes 0; the same spuriousness the host flagged.
- The 2 anti-vote: adventurous tp (100) & earning the loss floor −1 when
  out-costs beyond value the same as expected PnL per token is bounded by
  ~tp-1.3 for hit.

# Finishing: execution plan box

1. Snapshot tokens (day tapes, ~60-100 features grouped as medoids) —
   walking fold over last 14 train days; current tape.
2. Per-level reach classifiers {3,5,8} + miss-recovery regressor; EV argmax;
   margin from folds; no day soprano quota; one-token-one-decision.
3. Deployment gate on folds; robust pay of PnL = sum with seed/день lock.
4. Prepare CSV via main.py contract.
