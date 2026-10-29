# Public frontier notes — notes for a top-10 (memecoins-pump-or-dump)
> **Historical snapshot** (written 2026-10-28); the current picture is [`docs/status/CURRENT_STATE.md`](../../status/CURRENT_STATE.md).


**Created:** 2026-10-27. Sources: Kaggle leaderboard (2026-10-27), all 4
discussion topics, 12 public notebooks (full sources in
`references/kaggle/`, concatenated in `references/kaggle/NOTEBANK.md`).

## 0. Leaderboard (2026-10-27)

| rank | team | score | noted |
|---|---|---|---|
| 1 | hft fund hire me @voropaew | **199.272** | submitted 10-19 |
| 2 | Misha Shikhov | 117.20 | 10-25 |
| 3 | Roman Pakhomov | 80.16 | 10-14 |
| 4 | Simon marc | 78.80 | |
| 5 | Quant | 63.61 | |
| 6 | Tip_Krut | 62.69 | 10-27 |
| 7 | alchnost' @ slopus labs | 60.19 | |
| 8 | ikapeykin | 34.62 | |
| 9 | anon676767 | 31.62 | |
| 10 | M Devian Rafi Rhefanza Zackary | 31.38 | |

Best public notebook LB: **6.67892** (kozykappa "reference"), "reach
classifier" example cited at **7.9** by the host. The gap to top 10 (~31)
is mostly *trade count × modest edge*, not 10x precision: with ~455 test
tokens/day, 199 PnL ≈ many winning entries across a day at tp≈5–10 with
sustained hit rate well above the ~17% break-even precision per take.

## 1. Discussion thread facts (host = Parrot Explorator)

- **743975 (rules):** No code-competition; ranking done by organizers from
  14 post-freeze bot days (verifiable, notebooks published after Nov 30).
  Practical bot limit: only 5 *failed* attempts/day count as a limit.
- **744649 (host advice):** "0 PnL is a perfect result." Suggested
  simplification: binary classification, buy at fixed tp=5 vs skip; then
  move to choosing tp flexibly. AI-assisted-start guide linked in Overview.
- **748285:** dataset download via web UI is broken (size); use API/CLI.
- Prizes / Vietnam eligibility: logistics only.

## 2. What the field's public notebooks do (consensus core)

Everyone converges on: per-day tape scans of `day_*_{pumpfun,pumpswap}
_all_swaps.parquet`, features from (a) curve phase (pre-migration, all
ts_rel<0), (b) AMM first 60s after migration (entry window), (c) launch
metadata (`pumpfun_token_creation.csv` — bundle/dev/insider fields,
name/symbol stats, gas/instructions), (d) **resolved wallet + creator +
market histories** cut at `day_start − 7200s` (2h embargo). Models:
multi-level LightGBM, EV = p(hit)·(tp−1.3) + (1−p)·E[held-payoff|miss],
skip unless EV ≥ margin.

## 3. Per-notebook digest (short forms)

Full digests are appended at the bottom of `references/kaggle/NOTEBANK.md`
research; the compact versions:

1. **avikdas567 solana-amm-microstructure (+40 SOL over 16 folds, claims
   top-1% at depth q=1%)**: ~60 features; 30 HF microstructure features in
   the entry minute (OFI, Kyle's λ, flow acceleration, Top1Share, HHI,
   entropy, intra-minute drawdown, fast-flipper rate), general curve-phase
   block (~50: durations, fill velocity, failed-ratio, late sol inflow),
   launch/insider block (bundle regex stats, gas, dev, token2022, age) and
   an 818k-wallet empirical-Bayes reputation θ=(k+0.6)/(n+10). Two-stage
   LGBM cascade: P(max_x≥1.5)·P(max_x≥5|survive); tp=5; top 1% of the day
   (NB: per-day top-N violates this comp's one-token rule — keep the
   features/p-model, replace the rule with an EV-margin).
2. **chaitanyajamble predictions-6**: ~90 features after Spearman dedupe;
   per-level classifiers on tp grid {3,4,5,7,10,15}; adds creator
   reputation (resolved hit-rates as-of, decay), wallet reputation from
   top-15 first-minute buyers, market regime (3d/24h/6h event rates),
   insider_overhang, text stats of name/symbol, per-window curve volume
   shares (600/120/30s). Platt calibration; EV argmax with min_ev grid
   picked on risk-adjusted OOF (mean −0.25·std).
3. **parrotexplorator full-feature (HOST)**: ~60-70 features, cascade but
   plain binary ≈ cascade; fixed tp=5, threshold fixed from "top 1% of
   last 5 train days" (model frozen before test — legal here); quotes
   precision 20-40% vs break-even ~17%; says wallet reputation multiplies
   everything, depth is the most sensitive knob.
4. **parrotexplorator minimal**: 6 features, single LGBM P(max_x≥5),
   threshold from top1% of 5 days. Baseline template.
5. **kozykappa LB 6.67892 (the strongest public)**: largest feature set
   (~200): per-window trade/concentration/reserve/launch blocks, log-return
   microstructure (realized vol, autocorr, trend efficiency, largest
   jump), slot multiplicity, liquidity reserve features, plus a streaming
   9-dim wallet/creator/market history engine (Beta-shrinkage posteriors,
   global+windows 6h/1d/3d, relative skill vs market baseline). Per-level
   classifiers {3,4,5,7,10,15} + **a per-level miss-recovery regressor**
   (LGBMRegressor on held payoff of misses) instead of a constant; EV with
   fixed margin 0.1; heavy causal audit (`test_history_causality`,
   batch-invariance asserts, atomic submission).
6. **honest CPU baseline**: regression instead of classifiers: LGBMRegressor
   on payoff directly for levels {3,5,10}; threshold on a priori grid on
   last 5 train days with eligibility gates; skip-all if gate fails.
7. **walkforward_validation (v6)**: archive + current (last 60d), token
   local only; CatBoost payoff regression + 2× LGBM hit probs
   probability/cat/blend heads; fixed level margin grid; deployment
   *abstention gate*: submit only if check PnL>0, ≥10 trades, ≥3 positive
   days, best-day removal robustness. 3-day block CV.
8. **iwance wallet_transformer**: 300 features: 12×5s micro matrix,
   per-participant (top-32) tables, wallet history columns with shrinkage,
   wallet sequence transformer (small multimodal encoder, CPU), name/symbol
   raw-byte text channel, URL metadata (ipfs/pinata/handle length).
   Production pick was the LGBM payoff model with "guarded admission":
   cohort eligibility (≥20 analogues, cohort PnL>0, shrunk mean payoff>0)
   before tp is emitted.
9. **ev_rug_risk**: 12-level tp grid {3..100} with **fitted per-level miss
   regressor**; separate rug-risk feature branch (wash trading shares,
   full-exit share, insider bundle interaction, depth drawdown, late sell
   accel); margin=0.1, cap=10. Policy variants by margin/cap only.
10. **retrained_expected_profit v5**: dual-estimator consensus
    (min(hit-EV, direct-EV)) with constrained CatBoost-lite Platt
    calibration + recency-weighted OOF calibration (10d half-life);
    primary file requires BOTH estimators > 0.25; 1%/day cap.
11. **archives_ht_cpu**: official reference + `train_archive.csv` history
    (2× longer), cascade 1.5× then 5×, depth 1%, 5 seeds. Confirms archive
    is the cheap way to deepen wallet histories.
12. **artemgoncarov causal_reference_benchmark** (turned into kozykappa's
    line): reach+miss ensemble, fractional tp grid, no top-K, batch
    invariance asserted to 1e-12.

## 4. Top-10 execution plan distilled

An entry at ~31 needs roughly: 20–40 targeted trades/day's test pool at
tp 3–8 with 25–35% sustained-hit precision, or a lower-margin wider net
evolving. Concretely, in priority order:

1. Copy the robust skeleton: **kozykappa's causal reference/max-quality
   features + kozykappa miss-recovery + jamble creator/wallet rep +
   parrot's fixed-depth-threshold (computed from history, no test ranks)
   + a deployment abstention gate** (walkforward_validation).
2. Feature priorities (by repeated claim): wallet/creator resolved
   reputations from `train_archive.csv` + parquet audience histories;
   first-minute AMM microstructure (OFI/Kyle λ/flow accel/drawdown/
   concentration); late-vs-early volume; failed-trade accounting;
   bundle/insider overhang; depth (reserve) turnover.
3. Fit: run per-level reach classifiers {3,4,5,7,10} + fitted miss
   regressor clipped to [−1, tp−1.3]; EV argmax; margin 0.1–0.5 fixed from
   train-only OOF; **cap tp ≤ 10** (field consensus; 100 is bag-holder).
4. Validation: 14-day embargoed daily folds (AGENTS walkforward), report
   sum + worst-day + seed spread. Promote only on sum-PnL with positive
   worst-fold preference (see `docs/guides/first-guides` plan W3).
5. Rules to protect: no per-day top-N (one token one decision), thresholds
   & margins from train folds only, batch invariance assert, atomic CSV.
6. Notebook budget: CPU only, ~3.5-4h — kozykappa raw feature extraction
   is 37–50 min; cache to `data/processed/token_snapshots_*.parquet`
   locally, do NOT embed weights: train in kernel each run, keep features
   minimal enough for a 1h-bot; verify by timing the notebook version.
