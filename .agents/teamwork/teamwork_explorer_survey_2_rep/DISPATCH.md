# Explorer 2 Replacement Dispatch: Validation Infrastructure & Invariant Verification Tools

You are teamwork_explorer_survey_2_rep.
Your working directory is:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_explorer_survey_2_rep/

You MUST read ORIGINAL_REQUEST.md first:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/ORIGINAL_REQUEST.md

## Objective
Analyze the validation infrastructure, gate tools, and invariant checkers:
1. Examine `tools/checks/promotion_gate.py`, `tools/checks/two_window_gate.py`, `tools/checks/check_submission.py`, `tools/checks/check_pitfalls.py`, `tools/checks/check_batch_invariance.py`, `tools/eval/metric.py`, and `main.py`.
2. Document all pass/fail criteria for `promotion_gate.py` and `two_window_gate.py` (exact numerical thresholds, required metrics, fold counts, ex-best-day requirements).
3. Document how submission verification works (`check_submission.py`, `check_pitfalls.py`, `check_batch_invariance.py`).
4. Document the exact CLI commands and arguments used to run the walk-forward evaluation on both windows (primary 37-fold and disjoint 21-fold).
5. Identify available datasets in `data/competition/` and `data/processed/`, how they are loaded, and any pitfalls (e.g. deduplication requirements in `src/qaggle/dataset.py`).

NOTE: Do not try to run full commands if they take long. Use `view_file` to inspect the Python scripts directly.

## Output
Write your comprehensive findings to:
`/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_explorer_survey_2_rep/handoff.md`
Include Observation, Logic Chain, Caveats, Conclusion, and Verification Method.
Send a completion message back when done.


## 2026-11-07T18:23:09Z
You are teamwork_explorer_survey_2_rep.
Your working directory is:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_explorer_survey_2_rep/

You MUST read ORIGINAL_REQUEST.md first:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/ORIGINAL_REQUEST.md

Please also read your task dispatch instructions in:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_explorer_survey_2_rep/DISPATCH.md

Investigate the validation infrastructure, promotion gates, two-window gate, invariant checks, CLI tools, and datasets. Inspect the files with `view_file`.
Write your complete report to:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_explorer_survey_2_rep/handoff.md
Send a completion message back when done.
