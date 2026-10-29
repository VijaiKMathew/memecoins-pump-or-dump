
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
| **`published/reputation_policy_cascade.ipynb`** | **CHAMPION** — early-buyer reputation policy (tp=5, absolute cut at the 99.8th percentile of the score over the 30-day training window). Published as `vijaikm/memecoins-early-buyer-reputation-policy` (v3) |
| `kernels/reputation_policy.py` | Same logic as a plain script; writes `submission.csv` for the live window |
| `published/starter2_cascade_corrected.ipynb` | Earlier corrected-feature cascade (all-zero on the live window) — kept for provenance |
| `published/tp10_abs035_published.ipynb` | Superseded: published as `vijaikm/memecoins-tp10-cascade` |
| `kernels/starter2_cascade.ipynb` | Self-contained local cascade notebook, `tp=10` absolute cut |
| `kernels/starter2_kernel.py` | Plain-Python source for the cascade and atomic submission path |
| `pipelines/submission_pipeline.py` | Self-contained submission pipeline used by the dry-run tests |
| `analysis/eda_top50_deep_analysis.ipynb` | Deep EDA and roadblock analysis |
| `reference/starter1/`, `reference/starter2/`, `reference/starter3/` | Organiser reference notebooks retained for provenance |

## Contract

The canonical policy and evidence are in `docs/plans/TOP_50_LEADERBOARD_PLAN.md` and
`docs/status/`; the notebook is the deployment surface, not the source of truth for promotion.
