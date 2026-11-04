# Research-Gaps Overlay — Design

**Date:** 2026-11-04
**Branch:** `research/research-gaps`
**Status:** Approved
**Scope owner:** research compendium `docs/research/2026-11-04_comprehensive_solana_memecoin_research_compendium.md`

## Problem

The compendium's "remaining research gaps" are implemented only as offline helpers:

- Basin 4 full-breadth reputation + 1-hop burner propagation exists in
  `qaggle.reputation` and is materialised in 68 `data/processed/full_dataset_*.parquet`
  day files, but it is not wired into the certified policy path.
- Basin 2/5 competing-risks step-up exists in `qaggle.ev_engine` but is not connected
  to the policy or certified against the champion.
- The CA-CFAR sustained-reaction detector exists only as an ad-hoc strategy entry in
  `tools/eval/backtest_100_strategies.py` (`STRAT-038`).
- The miss-recovery critic and SCRC-I seed gate primitives exist in
  `qaggle.ev_engine`, but no evaluator certifies them on both windows.

## Goals

1. Add an opt-in research overlay that can be evaluated through the same legal
   walk-forward contract as the champion.
2. Certify every candidate on the current 37 folds **and** the disjoint earlier 21 folds
   on the same frame and the same windows.
3. Merge research code even when no candidate passes the gates; promote champion
   artifacts only when a candidate beats the re-measured champion on both windows.

## Non-goals

- No changes to the production kernel or published notebook unless promotion passes.
- No new heavyweight GBDT pipeline, no test-day quantiles, no daily take caps.
- No network access, no pre-trained artefacts, no changes to raw competition data.

## Architecture

### `src/qaggle/alpha_research.py` (new, pure)

- `ca_cfar_threshold(train_scores, guard_frac=0.10, k=4.2) -> float`
  CA-CFAR cut: drop the top `guard_frac` guard cells, estimate background mean/std
  from the remaining reference cells, return `mu + k * sigma`.
- `fit_level_calibrators(train_df, feature_cols, levels, seed, ...) -> LevelModel`
  Thin wrapper over `qaggle.ev_engine.fit_dual_estimators`.
- `competing_risks_select(model, eval_df, levels, miss_payoff, safety_margin, ...)`
  Calls `estimate_competing_risks_hazards` then `competing_risks_step_up_tp`.
- `fit_miss_recovery_critic(train_df, feature_cols, base_tp=5.0, seed=...)`
  Ridge regression on miss rows predicting `max(final_x - 1.3, -1.0)`.
- `predict_miss_loss(critic, eval_df) -> np.ndarray`.
- `scrci_admit(seed_evs, analogue_count, ...) -> tuple[bool, float]`
  Wrapper over `qaggle.ev_engine.scrc_i_seed_gate`.
- `apply_research_overlay(eval_df, base_tp, ...) -> np.ndarray`
  Per-token only; base selection is unchanged. Each token is evaluated independently,
  so removing any other token cannot change its `tp` (batch invariance).

### `src/qaggle/policy.py`

Add opt-in fields to `ReputationPolicyConfig`, all default `False`:

- `use_ca_cfar_threshold`, `ca_cfar_guard_frac`, `ca_cfar_k`
- `use_competing_risks_step_up`, `competing_risk_levels`, `step_up_miss_payoff`,
  `step_up_safety_margin`
- `use_miss_recovery_gate`, `min_miss_recovery`
- `use_scrci_gate`, `scrci_seeds`, `scrci_lam`, `scrci_tau_star`

With every flag `False`, `apply_reputation_policy` must be byte-identical to the
current champion path; a regression test enforces this.

### `tools/eval/wf_research.py` (new)

- Loads `processed_root()/full_dataset_*.parquet` (honours `QAGGLE_DATA_ROOT`),
  dedupes on `(mint, mt)`, joins `rep_buyer_rate5` / `rep_best_buyer_rate5` from
  `rep_clean_30dhist.parquet` on `(mint, day)`.
- Fold contract: labeled rows only, trailing 30 days, `mt <= day_start - 7200`;
  evaluation-day rows never influence thresholds or calibration.
- Candidate variants:
  - `A`: champion reproduction (`rep_buyer_rate5 + 0.22 * rep_best_buyer_rate5`,
    base q=0.9975, step q=0.9992, the certified gates).
  - `B`: breadth pillar
    (`rep_hit5_wmean + 0.25 * rep_hit5_max + 0.015 * rep_known_share`) with the
    same gates.
  - `C`: `B` with the base quantile cut replaced by the CA-CFAR cut, plus
    competing-risks step-up + miss-recovery critic + SCRC-I seed gate.
- Window selection: `--window current` (2026-09-21 → 2026-10-27, 37 folds),
  `--window disjoint` (2026-08-30 → 2026-09-19, 21 folds),
  `--window prior` (2026-09-20 → 2026-10-26, 37 folds), `--window all`.
- Emits the standard gate JSON (`total`, `ex_best1`, `takes`, `hits`, `prec`,
  `worst`, `per_seed_totals`) plus a per-fold CSV.

## Validation

`tests/test_alpha_research.py` must cover:

1. CA-CFAR: guard cells excluded, deterministic, monotone in `k`.
2. Competing risks: lower probability cannot raise `tp`; hurdle boundary cases.
3. Miss-recovery critic: finite predictions, fitted only on miss rows.
4. SCRC-I: admit/reject boundaries.
5. Batch invariance: `apply_research_overlay` output for a token is unchanged when
   another token is removed.
6. Defaults: all research flags `False` reproduces `apply_reputation_policy`.
7. Causal embargo: calibration frames contain no row after `day_start - 7200`.

## Promotion rules

- Re-measure the champion (`A`) on the same `full_dataset` frame and windows.
- Promote only if a candidate beats `A`'s total on both windows, has
  `ex_best1 >= 0` on both, and passes `tools/checks/two_window_gate.py` and
  `tools/checks/promotion_gate.py`.
- On promotion update `CHAMPION.json`, `notebooks/kernels/reputation_policy.py`,
  `notebooks/published/reputation_policy_cascade.ipynb`, `docs/status/CURRENT_STATE.md`,
  and append `docs/status/EXPERIMENTS.md`.
- On rejection merge the module, tests, evaluator, and a no-promotion report; leave
  `CHAMPION.json` and the production kernel untouched.

## Worktree mechanics

- Worktree at `worktrees/research-gaps` (already git-ignored).
- Commands run with `QAGGLE_DATA_ROOT=<main repo>`; never symlink `data/`.
- Merge back to `main` only after the full suite is green.

## Risks

- `full_dataset` lacks `quote_reserve_depletion_rate` and
  `amm_fresh_capital_ratio`; the hazard estimator falls back to documented defaults.
- Per-fold LightGBM × seeds may be slow; bound seeds and folds, and fall back to
  monotone Platt calibration if a fold exceeds the CPU budget.
- The overlay may not beat the champion. That is an acceptable outcome handled
  explicitly by the rejection path.
