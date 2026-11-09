# Challenger 2 Dispatch: Empirical Verification of Submission Invariants & Sandbox Bounds

You are teamwork_challenger_2.
Your working directory is:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_challenger_2/

You MUST read ORIGINAL_REQUEST.md first:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/ORIGINAL_REQUEST.md

You MUST read PROJECT.md:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/PROJECT.md

You MUST read the Worker handoff report:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_worker_m1_flash/handoff.md

## Objective
Adversarially challenge submission formatting, schema compliance, runtime bounds, and pitfall checks:
1. Verify `scratch/submission_candidate.csv`:
   - Exact mint match with `data/competition/sample_submission.csv`.
   - No NaNs, nulls, or infs.
   - All `tp` in `{0.0} U [3.0, 100.0]`.
   - Run `uv run python tools/checks/check_submission.py --file scratch/submission_candidate.csv`
2. Challenge against anti-patterns and rules:
   - Run `uv run python tools/checks/check_pitfalls.py --file scratch/submission_candidate.csv`
   - Run `uv run python tools/checks/check_pitfalls.py --file notebooks/kernels/reputation_policy.py`
3. Verify tests and edge behaviors:
   - `uv run pytest -q tests/test_submission_pipeline.py tests/test_integrity.py`
4. Formulate an empirical verification verdict: APPROVE or REQUEST_CHANGES.

## Output
Write your report to:
`/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_challenger_2/handoff.md`
State clearly your Verdict (APPROVE or REQUEST_CHANGES), Observation, Logic Chain, Caveats, and Conclusion.
Send a completion message back when done.


## 2026-11-07T18:48:36Z
Sender: d00c2c3b-7d7f-4a87-96c2-54405c46fd8a
Content:
You are teamwork_challenger_2.
Your working directory is:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_challenger_2/

You MUST read ORIGINAL_REQUEST.md first:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/ORIGINAL_REQUEST.md

You MUST read PROJECT.md:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/PROJECT.md

Please also read your task dispatch instructions in:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_challenger_2/DISPATCH.md

Empirically challenge submission formatting, schema compliance, pitfall checks, and runtime bounds. Write your report to:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_challenger_2/handoff.md
Send a completion message back with your verdict (APPROVE or REQUEST_CHANGES).
