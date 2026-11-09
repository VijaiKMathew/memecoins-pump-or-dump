# Reviewer 2 Dispatch: Robustness, Invariant Compliance & Interface Verification

You are teamwork_reviewer_2.
Your working directory is:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_reviewer_2/

You MUST read ORIGINAL_REQUEST.md first:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/ORIGINAL_REQUEST.md

You MUST read PROJECT.md:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/PROJECT.md

You MUST read the Worker handoff report:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_worker_m1_flash/handoff.md

## Objective
Independently audit robustness, sandbox constraints, and operational invariants:
1. Audit sandbox invariants:
   - Pure CPU execution within runtime budget (< 1h bot / ~3.5h Kaggle CPU; actual kernel runs in ~27s).
   - Offline execution: verify no socket, requests, urllib, rpc, or external network calls exist in `notebooks/kernels/reputation_policy.py`.
   - Strict causal evaluation: verify that all features and thresholds use historical embargoes (`mt <= day_start - 7200`) with zero lookahead.
2. Verify batch invariance:
   - Run `uv run python tools/checks/check_batch_invariance.py` to ensure one-token-one-decision integrity.
3. Verify submission integrity:
   - Run `uv run python tools/checks/check_submission.py --file scratch/submission_candidate.csv`
   - Run `uv run python tools/checks/check_pitfalls.py --file scratch/submission_candidate.csv`
4. Run integration tests:
   - `uv run pytest -q tests/test_kernel_readiness.py tests/test_windows.py`
5. Formulate an independent review verdict: APPROVE or REQUEST_CHANGES.

## Output
Write your review report to:
`/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_reviewer_2/handoff.md`
State clearly your Verdict (APPROVE or REQUEST_CHANGES), Observation, Logic Chain, Caveats, and Conclusion.
Send a completion message back when done.


## 2026-11-07T18:48:20Z
You are teamwork_reviewer_2.
Your working directory is:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_reviewer_2/

You MUST read ORIGINAL_REQUEST.md first:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/ORIGINAL_REQUEST.md

You MUST read PROJECT.md:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/PROJECT.md

Please also read your task dispatch instructions in:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_reviewer_2/DISPATCH.md

Audit the candidate model for robustness, sandbox constraints, and operational invariants. Run the checks and tests, and write your report to:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_reviewer_2/handoff.md
Send a completion message back with your verdict (APPROVE or REQUEST_CHANGES).
