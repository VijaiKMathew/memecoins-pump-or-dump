# Next steps (rolling; append, never rewrite history)

**Last updated:** 2026-10-27

## Now (Week-1 closures, see first-4-weeks plan)

- [x] EXP-000 in `docs/status/EXPERIMENTS.md`; champion = all-zero.
- [x] Replace `tools/eval/walkforward.py` placeholder with real daily
      folds (done 2026-10-27; 65 folds, 38,448 rows; fixed:5 = −21025.8,
      EV-argmax = 0 → skip-all is the tape-free line, see EXP-001).
- [x] EXP-001: fixed-tp frontier — confirmed: unconditional taking loses;
      measured line is 0.
- [ ] Tape features on the newest day's parquet (day 2026-10-26 fetched
      via `--newest-missing`): snapshot blocks per the public frontier doc
      §2/§4.2, cache to `data/processed/`; walk-forward needs tape history
      → run a backfill of exactly the last 14 days for fold depth, or
      switch folds to the visible-day train regime (30d tape).
- [ ] EXP-002b hourly-feature EV once per-day tape history exists.
- [ ] Daily job `tools/ops/daily_automation.py` scheduled; keep exactly the
      newest missing day's parquets locally.
- [ ] Build feature pipeline EXP-003 on the newest day's tape (the
      kozykappa-style snapshot blocks) — cache to `data/processed/`.

## Next (Week 2)

- [ ] Wallet/creator resolved reputation engine (buyers in entry window,
      2h/day embargo), features per the public frontier doc §4.2.
- [ ] Per-level reach classifiers {3,5,7,10} + miss-recovery regressor;
      EV-argmax with margin fixed from folds.
- [ ] Deployment abstention gate (worst-fold>0, ≥10 takes, best-trade
      removal robustness).

## Deferred

- [ ] Full 818k-wallet graph reputation (avikdas567 scale) — needs all
      parquet days; only if Week-2 profile says precision is the binding
      constraint and runtimes hold inside the bot budget.
- [ ] Notebook port + clean-room rule audit before freeze (2026-11-30).

## After EXP-003 (2026-10-28)

- [x] Tape features + EV policy implemented end-to-end in a worktree, merged,
      submitted (ref 57723411, LB −3.647, WF −8.91) → reverted.
- [ ] Beat +2.70 (creation-only LGBM, ref 57709532): add the wallet/creator
      resolved-reputation block (highest-leverage feature family per the
      public frontier doc) on top of the EXP-003 snapshots.
- [ ] 14-day tape history: the WF harness needs more than 8 days to separate
      margins; today the margin sweep is flat-negative.
- [ ] Re-run EXP-003 with `--margin` chosen by trailing-3-fold OOF only.

## After EXP-004 (2026-10-28) — the measured bottleneck

**Fact:** tp=5 break-even precision ≈19.6% vs 5.1% base rate → need ~4x lift.
Best feature today: `rep_best_buyer_rate5` AUC 0.630; best tape feature
`a_late_share` 0.598. Creator history ≈0.516 (82% of mints have no prior).
Conclusion: **no threshold/margin tuning can fix this**; coverage must grow.

- [ ] Reputation breadth: all entry-window wallets (not top-8), known = n≥1,
      prior_n 3–5, SOL-weighted; add elite-share features (share of buyers in
      the wallet's top decile of rate5) and repeat-buyer overlap features.
- [ ] Microstructure depth: per-15s buckets (n/sol/buys/wallets/ret per
      bucket), OFI, Kyle λ, flow acceleration, entropy/HHI, intra-minute
      drawdown, failed-trade ratio, depth turnover — the avikdas567 block.
- [ ] Market/regime: prior-3d resolved hit rates by hour bucket; token supply
      of migrations in last 1h/6h.
- [ ] Re-run the AUC gate (`tools/eval/feature_auc.py --level 5`) and only
      then the 14-day WF. Target: best AUC ≥0.72 before expecting positive EV.
- [ ] Keep champion = all-zero until a policy has positive WF; the +2.70
      (ref 57709532, other session, 2 takes) is day-luck, not a champion.
