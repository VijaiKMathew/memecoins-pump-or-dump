# BRIEFING — 2026-11-07T18:28:30Z

## Mission
Investigate and document the validation infrastructure, promotion gates, invariant checks, CLI tools, and datasets for the competition repository.

## 🔒 My Identity
- Archetype: explorer
- Roles: investigator, synthesis
- Working directory: /Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_explorer_survey_2_rep/
- Original parent: d00c2c3b-7d7f-4a87-96c2-54405c46fd8a
- Milestone: Validation Infrastructure & Invariant Verification Tools Survey

## 🔒 Key Constraints
- Read-only investigation — do NOT implement
- Inspect files with view_file, do not run long commands
- Output handoff.md with 5 sections (Observation, Logic Chain, Caveats, Conclusion, Verification Method)

## Current Parent
- Conversation ID: d00c2c3b-7d7f-4a87-96c2-54405c46fd8a
- Updated: not yet

## Investigation State
- **Explored paths**:
  - `tools/eval/metric.py` & `src/qaggle/metric.py`: PnL calculation, fee=0.3, floor=-1.0, bounds [3, 100].
  - `main.py` & `src/qaggle/champion.py`: Champion validation, writing manifest to `scratch/champion_manifest.json`.
  - `tools/checks/promotion_gate.py`: 8 specific criteria (total > 0, ex_best1 >= 0, green_active >= 1/3, active_days >= 5, worst >= -worst_takes, takes >= 30, hits >= 5, OOS total > 0 & ex_best1 >= 0, cold break-even precision).
  - `tools/checks/two_window_gate.py`: Dual-window sign consistency, ex_best1 >= 0 on both windows, cold-day breakeven precision on both, seed consistency (>= 66% positive seeds).
  - `tools/checks/check_submission.py` & `src/qaggle/package.py`: Exact mint match, [mint, tp] header, row count, tp validity ({0} U [3, 100]), stale data warning against newest day tape.
  - `tools/checks/check_pitfalls.py`: Regex checks for test-ranking, nlargest, test-fitted scalers, network/RPC lookups, pickled weights, base64 blobs.
  - `tools/checks/check_batch_invariance.py`: Refits cascade on train, verifies full test set vs subset with 20 items dropped yields identical tp for surviving items.
  - `tools/eval/wf_repcut.py`, `wf_stage2.py`, `wf_research.py`, `src/qaggle/windows.py`: Window definitions (primary 37 folds `[-37:]`, disjoint 21 folds `[-58:-37]`), trailing 30-day window, 7200s embargo.
  - `data/competition/`, `data/processed/`, `src/qaggle/dataset.py`: Raw CSVs + day tapes, processed Parquets, mandatory deduplication by `(mint, mt)`.
- **Key findings**: Complete mapping of gates, thresholds, evaluation CLI commands, and dataset pipelines obtained.
- **Unexplored areas**: None within the survey scope.

## Key Decisions Made
- All quantitative criteria, command templates, and verification steps gathered for handoff report.

## Artifact Index
- DISPATCH.md — Task instructions
- BRIEFING.md — Persistent working memory
- progress.md — Liveness heartbeat
- handoff.md — Final investigation report
