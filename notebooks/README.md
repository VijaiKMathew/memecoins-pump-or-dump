> **Current state:** [`docs/status/CURRENT_STATE.md`](../docs/status/CURRENT_STATE.md).

# Notebooks

All league notebooks must:

- train inside the run from attached competition data;
- run CPU-only with internet disabled;
- decide one token at a time, with no test ranks, best-N, or test-fitted scaling;
- write an atomic `submission.csv` aligned to the current `sample_submission.csv`.

## Current Notebooks

| File | Role |
|---|---|
| **`published/reputation_policy_cascade.ipynb`** | **CHAMPION (`EXP-018`)** — early-buyer reputation policy (`rep_buyer_rate5 + 0.22 * rep_best_buyer_rate5`, `tp=5`, `99.8th` percentile over 30-day training window, gated by causal trailing 24h market activity `rec_r >= 0.04` and anti-Sybil bundle filter `bundled_buys_count <= 2.0`). **+26.06 SOL** over 37 current folds, **+2.40 SOL** over 21 disjoint earlier folds. Published as `vijaikm/memecoins-early-buyer-reputation-policy` (`v5` ready / `v4` pinned, 51.1s CPU runtime) |
| **`kernels/reputation_policy.py`** | Exact stand-alone Python script backing `published/reputation_policy_cascade.ipynb`; writes byte-identical `submission.csv` for the live window |
| `published/starter2_cascade_corrected.ipynb` | Earlier corrected-feature cascade (all-zero on the live window) — kept for provenance |
| `published/tp10_abs035_published.ipynb` | Superseded: published as `vijaikm/memecoins-tp10-cascade` |
| `kernels/starter2_cascade.ipynb` | Self-contained local cascade notebook, `tp=10` absolute cut |
| `kernels/starter2_kernel.py` | Plain-Python source for the cascade and atomic submission path |
| `pipelines/submission_pipeline.py` | Self-contained submission pipeline used by the dry-run tests |
| `analysis/eda_top50_deep_analysis.ipynb` | Deep EDA and roadblock analysis |
| `reference/starter1/`, `reference/starter2/`, `reference/starter3/` | Organiser reference notebooks retained for provenance |

## Contract

The canonical policy, evidence, and 5-Basin Global Optima Gold Medal roadmap live in
`docs/status/CURRENT_STATE.md` and `docs/plans/TOP_50_LEADERBOARD_PLAN.md`; the notebook is the
deployment surface, not the source of truth for promotion.
