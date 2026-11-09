# BRIEFING — 2026-11-07T18:47:00Z

## Mission
Verify candidate model across two-window walk-forward validation and submission verification, ensuring silver medal performance (> +31.38 SOL 37f / > +4.0 SOL disjoint 21f) and strict invariant compliance.

## 🔒 My Identity
- Archetype: implementer
- Roles: implementer, qa, specialist
- Working directory: /Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_worker_m1_flash/
- Original parent: d00c2c3b-7d7f-4a87-96c2-54405c46fd8a
- Milestone: M1

## 🔒 Key Constraints
- Pure CPU execution within Kaggle runtime budget (< 60s CPU).
- Offline execution with no external lookups or API calls.
- Strict causal evaluation without future lookahead.
- Two-window walk-forward validation (37-fold primary + 21-fold disjoint holdout).
- Pass check_submission, check_pitfalls, and check_batch_invariance.
- Genuine implementation with no hardcoded test results, facade logic, or cheating.

## Current Parent
- Conversation ID: d00c2c3b-7d7f-4a87-96c2-54405c46fd8a
- Updated: 2026-11-07T18:47:00Z

## Task Summary
- **What to build**: Verify candidate model across two-window walk-forward validation and submission verification, ensuring silver medal performance (> +31.38 SOL 37f / > +4.0 SOL disjoint 21f) and strict invariant compliance.
- **Success criteria**: Metric self-test passes, main.py passes, two_window_gate.py passes, check_submission.py passes, check_pitfalls.py passes, check_batch_invariance.py passes, pytest passes.
- **Interface contracts**: .agents/teamwork/PROJECT.md
- **Code layout**: .agents/teamwork/PROJECT.md § Code Layout

## Key Decisions Made
- Confirmed champion manifest (`scratch/champion_manifest.json`) via `main.py`.
- Verified candidate policy (`multi_barrier_stepup_tp8_exit_gated_leap`) via `tools/loop/merge_champion.py` (+55.13 SOL primary 37f, +7.10 SOL disjoint 21f, +29.07 CV delta vs baseline, 25.0% precision vs 21.28% cold bar).
- Certified two-window gate via `tools/checks/two_window_gate.py` with zero sign flips and positive ex-best1 on both windows.
- Verified production kernel `notebooks/kernels/reputation_policy.py` generates valid submission in 27s CPU (< 60s budget).
- Validated submission schema and constraints via `check_submission.py`, `check_pitfalls.py`, and `check_batch_invariance.py`.
- Ran targeted pytest across entire test suite: 143 passed, 0 failed.

## Artifact Index
- scratch/submission_candidate.csv — Validated candidate submission CSV
- scratch/measured_policy.json — Two-window evaluation receipt
- handoff.md — Final 5-component handoff report

## Change Tracker
- **Files modified**: scratch/submission_candidate.csv, scratch/measured_recent.json, scratch/measured_earlier.json, scratch/measured_policy.json
- **Build status**: PASS
- **Pending issues**: None

## Quality Status
- **Build/test result**: PASS (143/143 tests passed)
- **Lint status**: Clean
- **Tests added/modified**: Full suite verified

## Loaded Skills
None
