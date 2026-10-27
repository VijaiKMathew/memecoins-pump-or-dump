# Failure atlas (append-only; one entry per observed failure mode)

Causal patterns of "what breaks" for trading-style submissions. Seed from
public notebooks' self-reports; add your own rows as EXPs land.

| id | failure mode | symptom | root cause | counter |
|---|---|---|---|---|
| F-01 | per-day top-N ranking in test | policy differs if tokens removed; LB craters on unseen days | violates one-token-one-decision | per-token EV threshold only (rules) |
| F-02 | threshold tuned on eval days | tiny public score, fails final bot days | test-fitted constants | thresholds + margins from fold-train only |
| F-03 | future in features | includes trades beyond mt+60s snapshot / uses later-migration tokens | pool aggregation whole-day | cut tape at snapshot+60s; cumulative windows |
| F-04 | fat-tail champion | walk-forward sum positive but one fold makes 100% of it | top-trades concentration (metric trims sustained-max only) | remove best `k` (folds, trades) when promoting |
| F-05 | tp=100 bag-holder bets | final_x rarely recovers; floor −1 eats PnL | upside of sustained tp=100 ≈ 98.7, hit prob ~0 | cap tp ≤ 10 until P(sustain ≥ 100) > few % |
| F-06 | history spill across day boundary | wallet stats computed with day's own future outcomes | embargo missing | outcome `mt_j` cutoff = `day_start − 7200` (kozykappa audit) |
| F-07 | public-LB chasing | sum over the single visible day ≠ 14-day mean | n=1 visible day | pick max total OOF with worst-day guard |
| F-08 | batch-dependent normalization | first-token prediction ≠ its top-half row prediction | any feature uses test-day aggregates | batch-invariance assert (rtol 1e-7) |
| F-09 | runtime blowout in notebook | feature engine >1h bot budget | per-trade python loops | Polars group-by; cache locally, time the notebook path |
