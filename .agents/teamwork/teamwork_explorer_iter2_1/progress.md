# Progress Log - Explorer 1 (Baseline & Evaluation Harness Explorer)

Last visited: 2026-11-08T11:58:00Z

## Status
- Finished comprehensive investigation of walk-forward evaluation scripts and harness:
  - Identified all primary eval scripts (`src/qaggle/policy.py`, `tools/eval/backtest_100_strategies.py`, `tools/eval/wf_repcut.py`, `tools/eval/wf_stage2.py`, `tools/eval/multi_barrier_eval.py`, `tools/checks/two_window_gate.py`, `tools/checks/promotion_gate.py`, `tools/loop/merge_champion.py`).
  - Audited date definitions: 67 total labeled days; 37-fold primary window (`2026-09-20` to `2026-10-26`), 21-fold disjoint earlier window (`2026-08-30` to `2026-09-19`) via `qaggle.windows.primary_and_disjoint_days`.
  - Re-measured exact baseline metrics for safe floor `EXP-018` (+26.06 primary / +2.40 disjoint) and champions `EXP-025` (+129.45 base / +10.10 disjoint) & `EXP-026` (+129.45 base, +240 to +300+ target / +10.10 disjoint).
  - Validated exact clean CLI commands for running walk-forward evaluations, two-window gates, and pitfall/submission checks.
  - Documented exact structure and conventions of `docs/status/EXPERIMENTS.md`.
- Next: Update BRIEFING.md and write comprehensive `handoff.md`.
