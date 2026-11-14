# Design — Dormancy Fix, Portfolio Policy, and Honest Optuna Search

**Date:** 2026-11-14
**Author:** opencode (adversarial review + design session)
**Status:** Approved by user ("Approved - execute as designed")
**Scope:** `memecoins-pump-or-dump` — competition closes 2026-11-30 23:59 UTC; final scoring
is the bot re-running the published notebook on 14 unseen days (2026-12-01 → 2026-12-14).

---

## 1. Problem statement (measured, 2026-11-14)

The score of record is the sum of PnL over 14 unseen daily windows. The current champion
cannot produce a score because it does not trade.

Measured on the **real rotated test day** (`2026-11-13`, 325 tokens) with freshly
downloaded competition data:

| quantity | value |
|---|---|
| trailing-24h market hit-5x rate `rec_r` | `0.0451` (regime gate `>= 0.04` was **open**) |
| test-day score | min `0.0116` · median `0.0604` · **max `0.1596`** |
| training-window score quantiles | p99 `0.1654` · **p99.75 = cut `0.1961`** |
| tokens clearing the cut | **0** |
| champion submission | `325 rows, 0 bought` |

The day's entire score distribution sits below the 30-day 99.75th percentile. The score
cut alone zeroes the day; the remaining gates never execute. This is not market
drought — the regime gate was open.

**Mechanism.** `rep_buyer_rate5 = Σ(rate5f · known · √w) / Σ(√w)` over non-creator
participants: the denominator counts *all* participants, the numerator only *known*
ones. When the roster's known-share drifts (fresh burner wallets, market rotation to new
smart money), the score shrinks mechanically while the cut stays pinned to a 30-day
percentile of the old scale. Signal scale and cut anchor drift apart.

**Consequence.** Every score-of-record window is exposed to a 0.0000 day. The repo's own
audit (`docs/research/LEADERBOARD_GAP_ADVERSARIAL_AUDIT.md`) already flagged dormancy as
the largest effect (bot league: 0 takes across 11 consecutive scored days), and
EXP-027→029 added further hand-tuned thresholds (+289.81 SOL 37f CV, +11.10 SOL disjoint
OOS) without adding a single live take.

**Secondary defect.** `uv run pytest` — the verification command in `AGENTS.md` — is
broken: `.venv/bin/pytest` carries a shebang for the pre-move repository path
(`.../Other-AI-stuff/kaggle/...`), so `uv run pytest` silently falls back to the system
Homebrew Python 3.14 (no `polars`), yielding **16 collection errors** and the false
impression that the suite is red. The suite is green (146 passed, 3 skipped) only via
`uv run python -m pytest`.

---

## 2. Goals and non-goals

### Goals
1. **Never score a silent 0.0000 through a mechanical defect** (degraded features, stale
   data, broken environment, distribution drift).
2. **Trade on every day the market is live**, at positive expected value, with a bounded
   worst day.
3. **Make every promoted number honest**: hyperparameters selected on inner folds,
   reported on outer folds, corrected for the ~34 prior logged experiments.
4. **Reduce risk** with executable guardrails that block promotion, not prose.
5. **Adversarially review the entire codebase** and fix or explicitly accept every
   finding.

### Non-goals
- Maximising the 37-fold CV sum. It is an in-sample quantity whose hyperparameters were
  selected on the same folds; it will fall under nested evaluation and that is expected.
- Buying the best N tokens of a day. Forbidden by Rules section 4.
- Per-day take caps, test-day quantiles, test-fitted scaling, internet, on-chain lookups,
  pre-trained weights. All remain forbidden.
- Shipping an untested policy change before the 2026-11-30 freeze.

---

## 3. Architecture

```
submission.csv
      |
[L0] Data & feature contract  -> abort loudly on degraded input (never a_sol=0 default)
      |
[L1] Core   (sparse, right-tail)   tp = 5 .. 38     0-3 takes/day
[L2] Sleeve (broad, capped risk)  tp = 5           4-8 takes/day
      |                            (disjoint from L1)
      v
  per-token, per-day, no ranking, no cap, no eval-day quantile
```

### L0 — Data & feature contract

- Remove both silent `except Exception:` blocks in `notebooks/kernels/reputation_policy.py`
  (lines ~515 and ~618). They replace *every* feature with defaults (`a_sol=0`,
  `a_wallets=0`, `a_late_buy_share=0`), which the gates then read as "nothing qualifies" —
  a 0.0000 day with exit code 0 and no error signal.
- Structured extractor: each feature block returns `(frame, status)`. On failure the run
  aborts with a non-zero status and a diagnostic naming the failed block, the missing
  column, and the tape day. A degraded run must never emit a submission.
- `tools/checks/check_feature_completeness.py`: fails when >5% of test tokens lack AMM
  features, or when the feature row count does not match the tape's token count.
- `tools/checks/check_data_freshness.py`: the test day must equal the newest tape day on
  disk and the newest day published by the competition. (Our local copy was 3 days stale
  until 2026-11-14 05:37 UTC.)

### L1 — Core (sparse, right-tail)

Preserved: reputation score → tiered `tp` ladder (`5, 6, 8, 11, 15, 19.5, 25, 32, 38`),
the anti-Sybil gates (`bundled_buys_count <= 2`), the exit-absorption veto, the
anti-exhaustion floor, the Super-Goldilocks / Hawkes / mega-pool tiers.

Two changes:

1. **Scale-stable score.** Add `rep_buyer_rate5_known` = `Σ(rate5f · known · √w) /
   Σ(known · √w)` — the mean rate over *known* participants only, with a self-normalising
   denominator that does not move when unknown wallets join the roster. The score becomes
   a blend of the diluted score and the known-share-normalised score, plus the existing
   `rep_best_buyer_rate5` and `rep_buyer_rate12` terms.
2. **Shift-robust cut.** Replace the bare training-window percentile with an
   **empirical-precision cut**: the smallest score `s` such that the training window's
   `P(max_x >= 5 | score >= s)` is at or above the target precision. Precision is a
   property of the label, so it survives distribution shift; a percentile does not. The
   percentile is retained as a fallback when the precision curve is too flat to invert.

### L2 — Sleeve (broad, capped risk)

- A second selector over the same per-token snapshot, disjoint from the core.
- Its cut is an **absolute number calibrated on the training window** to hit a target
  take count (default 6/day). This is legal: a fixed threshold derived from training
  days, applied to the eval day, with every token above it taken regardless of how many
  that is. It is *not* a best-N-of-day ranking and *not* a per-day cap.
- `tp = 5` fixed in the sleeve, so maximum loss is `−1.00 SOL` per take and the day's
  sleeve loss is bounded by `sleeve_takes × 1.00`.
- Signal: the scale-stable reputation score plus the physical features that the core
  ignores at the mid-tail (`a_sol`, `a_dd`, `a_top1`, `a_late_buy_share`,
  `a_buy_share`, `bundled_buys_count`). The exact form is a search dimension.

**Design gate.** If the sleeve cannot reach ≥2 takes/day at ≥26% precision on *both*
windows under nested evaluation, it does not ship; the plan reverts to the core plus the
L1 fixes and the objective becomes right-tail reliability.

---

## 4. Simulation substrate

Two measurements make this cheap and honest:

- The cached research frame (`data/processed/full_dataset_<day>.parquet`) reproduces the
  kernel's features to float32 rounding — `a_sol`, `a_net_sol`, `a_wallets`,
  `a_buy_share`, `a_dd`, `a_late_buy_share`, `a_top1`: relative error ~2e-8,
  correlation `1.000000`.
- The cached **reputation** columns come from a *different* roster engine than production,
  so every walk-forward number computed on them describes a different policy than the one
  that ships. They must be rebuilt.

### Deliverables

| artefact | role |
|---|---|
| `src/qaggle/frame_builder.py` | production-faithful frame: the kernel's roster + reputation engine × the kernel's feature extractor, for every tape day → `data/processed/prod_frame_<day>.parquet` |
| `src/qaggle/simulator.py` | vectorised embargoed walk-forward over the production frame; per-token, per-day, no ranking |
| `tools/checks/check_kernel_parity.py` | simulator vs kernel decision parity on N days; hard-fails promotion on mismatch |

Target: full 85-fold simulation in ≲60 ms, versus 45 s per kernel run today.

---

## 5. Search design

### 5.1 Fast candidate generator

`tools/optuna/search.py` — Optuna over a ~20-dimensional *structural* space:
score expression, core/sleeve cut rules, per-gate relax flags, sleeve tp, regime dial
grid, `rate12` weight, curve-graduation bonus weight. Objective is the fast simulator's
robustness score; every trial is appended to `docs/status/trials.jsonl`.

### 5.2 Nested truth

`tools/optuna/nested_search.py` — hyperparameters are selected on **inner** folds and
scored on **outer** folds only. Three windows:

| window | days | role |
|---|---|---|
| primary | 37 folds, 2026-09-21 → 10-27 | in-sample-tuned region (all prior EXP) |
| disjoint | 21 folds, 2026-08-30 → 09-19 | the window that flipped EXP-011 (−22.79) and EXP-018 (+2.40) |
| **virgin** | 2026-11-03 → 11-12 (10 folds) | **untouched by any prior experiment** — the cleanest test of today's work |

### 5.3 Objective

Maximise `J = min(primary_ex_best1_per_day, disjoint_ex_best1_per_day)` subject to:

- `worst_day >= -3.0 SOL` on every window
- `active_day_fraction >= 0.60` on primary and disjoint
- `takes_per_active_day` in `[2, 12]`
- precision `>= 26%` (break-even at `tp=5` on a cold day is `21.28%`)
- both primary and disjoint window totals `> 0`
- `PBO <= 0.5` (CSCV over outer folds)
- deflated Sharpe positive after counting **all** prior trials (34 logged EXP + every
  Optuna trial)

Tie-break on total PnL, then on the lowest take count.

### 5.4 Overfitting controls

- Search space is structural, not 60 knobs.
- Every trial logged with its full parameter vector and outer-fold result.
- PBO and deflated Sharpe computed before any promotion.
- Seed spread reported (seeds 42 / 7 / 123); the repo's rule "seed spread exceeding the
  gap between configs ⇒ do not promote" applies.

---

## 6. Guardrails and gates

| check | blocks promotion when |
|---|---|
| `tools/checks/check_dormancy.py` (new) | active-day fraction `< 0.60`, or a zero-take streak `>= 3` days, on any window |
| `tools/checks/check_feature_completeness.py` (new) | `> 5%` of test tokens lack AMM features |
| `tools/checks/check_kernel_parity.py` (new) | simulator decisions differ from kernel decisions on the parity days |
| `tools/checks/check_data_freshness.py` (new) | test day ≠ newest tape day, or train/test row counts are stale |
| `tools/checks/promotion_gate.py` | existing checks **plus** the four above |
| `tools/checks/two_window_gate.py` | existing checks **plus** dormancy on both windows |
| `tools/eval/leaderboard_gap_audit.py` | already exists — wire its dormancy verdict into both gates |
| `tools/datasets/data_guard.py` | currently a **no-op stub** — implement as a real manifest/hash check over `data/competition/` |

Environment repair: make `uv run pytest` work (recreate the venv or fix the console-script
shebangs) and assert it in `tests/test_integrity.py`.

---

## 7. Exhaustive adversarial review

Scope: `src/`, `tools/`, `notebooks/`, `tests/`. Output:
`docs/status/ADVERSARIAL_REVIEW_2026-11-14.md` — every finding with severity, location,
and disposition (fixed / accepted-with-rationale / deferred). Accepted risks are appended
to `AGENTS.md`'s failure log.

Findings already confirmed and queued for fixing:

| # | severity | location | finding |
|---|---|---|---|
| 1 | **critical** | `.venv/bin/pytest` | stale shebang → `uv run pytest` runs system Python 3.14 without deps; 16 collection errors |
| 2 | **critical** | kernel L515, L618 | silent `except Exception` → all features default to `a_sol=0` → 0 takes, exit 0 |
| 3 | **critical** | kernel `main()` | score cut is a distribution percentile → whole-day distribution shift ⇒ 0 takes |
| 4 | **major** | kernel `load_labels()` | renames `finalx`→`final_x` *after* selecting `final_x` — unreachable; latent `ColumnNotFoundError` |
| 5 | **major** | kernel L675 | `if MIN_A_DD_FLOOR is not None` — dead branch (constant is `0.75`) |
| 6 | **major** | `tools/datasets/data_guard.py` | the "never modify raw data" guardrail is a print-only stub |
| 7 | **major** | `tools/datasets/refresh_competition.py` (new) | `parents[1]` resolved to `tools/` instead of the repo root — wrote 796 MB to `tools/data/` |
| 8 | **major** | `docs/status/CURRENT_STATE.md` | claims `+289.81 SOL` CV and "5 Promotion Gates Green" as if they were out-of-sample; an in-sample sum presented next to a one-day score |
| 9 | **minor** | 7 files in `tools/checks/` | uncommitted import-reordering churn; consolidate |

---

## 8. Execution order

| phase | contents | exit gate |
|---|---|---|
| **0** | environment repair (`uv run pytest`), data refresh to the current test day, findings 1/2/4/5/6/7 | 146+ tests green via `uv run pytest`; kernel runs clean on the current test day |
| **1** | `frame_builder.py`, `simulator.py`, `check_kernel_parity.py`; production frame for all tape days | parity check green; simulator reproduces the kernel's decisions |
| **2** | exhaustive adversarial review of `src/`, `tools/`, `notebooks/`, `tests/`; fixes | review document with every finding dispositioned |
| **3** | `tools/optuna/` — fast generator + nested truth + trial registry + PBO/DSR | candidate set with honest outer-fold scores |
| **4** | portfolio policy: L1 score/cut fixes + L2 sleeve; promote only if it clears every gate | `promotion_gate` + `two_window_gate` + dormancy + parity all green |
| **5** | guardrail hardening, docs refresh (`CURRENT_STATE.md`, `EXPERIMENTS.md`, `TRACKER.md`), `AGENTS.md` learned rules, kernel parity + Kaggle smoke test | published notebook byte-identical to local; submission valid |

Phases 0–2 are strictly risk-reducing and shippable on their own. Phase 4 is the only
phase that changes the policy, and it is gated.

---

## 9. Risks

| risk | likelihood | mitigation |
|---|---|---|
| Nested evaluation shows the +289.81 CV is illusory | **certain** | that is the point; the honest number is what ships |
| Sleeve cannot reach the precision bar | likely | design gate in §3; falls back to core + L1 fixes |
| Overfitting the virgin window by iterating on it | medium | the virgin window is scored once per candidate; report and stop |
| Distribution shift on the 14 unseen days | certain | shift-robust precision cut; per-day absolute cuts re-derived from the trailing 30 days |
| Kernel/runtime regression breaks the bot | medium | `check_kernel_readiness.py` + parity check + a smoke test on the real Kaggle image before the freeze |
| Kaggle quota waste | low | only the `/link` handshake and one final smoke test |

---

## 10. Verification

```bash
uv sync && uv run pytest                        # environment repaired: must be green
uv run python tools/checks/check_data_freshness.py
uv run python tools/checks/check_feature_completeness.py
uv run python tools/checks/check_kernel_parity.py
uv run python tools/checks/check_dormancy.py
uv run python tools/checks/check_submission.py --file scratch/submission.csv
uv run python tools/checks/check_pitfalls.py --file scratch/submission.csv
uv run python tools/checks/check_batch_invariance.py
uv run python tools/checks/promotion_gate.py
uv run python tools/checks/two_window_gate.py
uv run python tools/eval/leaderboard_gap_audit.py
```
