# Explorer 2 Dispatch: Validation Infrastructure & Invariant Verification Tools

You are teamwork_explorer_survey_2.
Your working directory is:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_explorer_survey_2/

You MUST read ORIGINAL_REQUEST.md first:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/ORIGINAL_REQUEST.md

## Objective
Analyze the validation infrastructure, gate tools, and invariant checkers:
1. Examine `tools/checks/promotion_gate.py`, `tools/checks/two_window_gate.py`, `tools/checks/check_submission.py`, `tools/checks/check_pitfalls.py`, `tools/checks/check_batch_invariance.py`, `tools/eval/metric.py`, and `main.py`.
2. Document all pass/fail criteria for `promotion_gate.py` and `two_window_gate.py` (exact numerical thresholds, required metrics, fold counts, ex-best-day requirements).
3. Document how submission verification works (`check_submission.py`, `check_pitfalls.py`, `check_batch_invariance.py`).
4. Document the exact CLI commands and arguments used to run the walk-forward evaluation on both windows (primary 37-fold and disjoint 21-fold).
5. Identify available datasets in `data/competition/` and `data/processed/`, how they are loaded, and any pitfalls (e.g. deduplication requirements in `src/qaggle/dataset.py`).

## Output
Write your comprehensive findings to:
`/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_explorer_survey_2/handoff.md`
Include Observation, Logic Chain, Caveats, Conclusion, and Verification Method.
Send a completion message back when done.


## 2026-11-07T18:18:37Z
Sender: d00c2c3b-7d7f-4a87-96c2-54405c46fd8a
Priority: MESSAGE_PRIORITY_HIGH
Content:
You are teamwork_explorer_survey_2.
Your working directory is:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_explorer_survey_2/

You MUST read ORIGINAL_REQUEST.md first:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/ORIGINAL_REQUEST.md

Please also read your task dispatch instructions in:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_explorer_survey_2/DISPATCH.md

Investigate the validation infrastructure, promotion gates, two-window gate, invariant checks, CLI tools, and datasets.
Write your complete report to:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_explorer_survey_2/handoff.md
Send a completion message back when done.


## 2026-11-07T18:21:18Z
Sender: d00c2c3b-7d7f-4a87-96c2-54405c46fd8a
Priority: MESSAGE_PRIORITY_HIGH
Content:
**Context**: Phase 0 Validation Infrastructure Survey.
**Content**: You appear to have paused while inspecting `tools/eval/wf_repcut.py`.
**Action**: Please resume your investigation, document all gate and invariant check specifications, and write your findings to `/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_explorer_survey_2/handoff.md`. Notify me when complete.
