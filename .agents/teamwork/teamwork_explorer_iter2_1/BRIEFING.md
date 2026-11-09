# BRIEFING — 2026-11-08T11:59:00Z

## Mission
Investigate the repository's embargoed walk-forward evaluation framework, determine evaluation protocols for 37-fold and 21-fold windows, verify baseline metrics (EXP-018, EXP-025, EXP-026), establish exact clean CLI invocations, and examine EXPERIMENTS.md structure.

## 🔒 My Identity
- Archetype: explorer
- Roles: investigation, synthesis
- Working directory: /Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_explorer_iter2_1
- Original parent: 141f62f1-9fa7-4c18-bb4f-71b688401c58
- Milestone: Baseline & Evaluation Harness Investigation

## 🔒 Key Constraints
- Read-only investigation — do NOT implement
- No code modifications in src/ or tools/ (except reports in working directory)
- Must read ORIGINAL_REQUEST.md and PROJECT.md first
- All outputs delivered via handoff.md and send_message

## Current Parent
- Conversation ID: 141f62f1-9fa7-4c18-bb4f-71b688401c58
- Updated: 2026-11-08T11:59:00Z

## Investigation State
- **Explored paths**:
  - `src/qaggle/windows.py`, `src/qaggle/policy.py`, `src/qaggle/dataset.py`
  - `tools/eval/wf_repcut.py`, `tools/eval/wf_stage2.py`, `tools/eval/backtest_100_strategies.py`, `tools/eval/multi_barrier_eval.py`
  - `tools/checks/two_window_gate.py`, `tools/checks/promotion_gate.py`, `tools/checks/check_submission.py`, `tools/checks/check_pitfalls.py`, `tools/checks/check_batch_invariance.py`
  - `tools/loop/merge_champion.py`, `CHAMPION.json`, `docs/status/CURRENT_STATE.md`, `docs/status/EXPERIMENTS.md`
- **Key findings**:
  - Fold windows are defined by `qaggle.windows.primary_and_disjoint_days`: Primary (last 37 labeled days: `2026-09-20` to `2026-10-26`), Disjoint (prior 21 labeled days: `2026-08-30` to `2026-09-19`).
  - Safe floor `EXP-018`: 37f CV = +26.06 SOL (49 takes, 12 hits, 24.5% prec, worst -2.00, ex1 +12.50); 21f OOS = +2.40 SOL (7 takes, 2 hits, 28.6% prec, worst -1.00).
  - Incumbent champion `EXP-025` / `EXP-026`: 37f CV = +129.45 SOL (63 takes, 17 hits, 26.98% prec, worst +0.00, ex1 +36.89); 21f OOS = +10.10 SOL (4 takes, 3 hits, 75.0% prec, worst -1.00, ex1 +6.40).
  - Walk-forward runner `walk_forward_reputation_policy` in `src/qaggle/policy.py` runs in ~1.5s on cached frame without lookahead leakage.
- **Unexplored areas**: None for this investigation objective.

## Key Decisions Made
- Confirmed single source of truth for evaluation is `src/qaggle/policy.py::walk_forward_reputation_policy` and `qaggle.windows.primary_and_disjoint_days`.

## Artifact Index
- DISPATCH.md — Initial dispatch message
- BRIEFING.md — Persistent context & situational awareness
- progress.md — Liveness heartbeat
- handoff.md — Final 5-component handoff report
