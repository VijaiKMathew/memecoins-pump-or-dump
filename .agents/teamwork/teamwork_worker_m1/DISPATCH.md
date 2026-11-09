# Worker 1 Dispatch: Implementation, Two-Window Validation & Submission Verification

You are teamwork_worker_m1.
Your working directory is:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_worker_m1/

You MUST read ORIGINAL_REQUEST.md first:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/ORIGINAL_REQUEST.md

You MUST read PROJECT.md:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/PROJECT.md

## MANDATORY INTEGRITY WARNING
DO NOT CHEAT. All implementations must be genuine. DO NOT hardcode test results, create dummy/facade implementations, or circumvent the intended task. A teamwork_auditor will independently verify your work. Integrity violations WILL be detected and your work WILL be rejected.

## Objective
Verify the candidate model across two-window walk-forward validation and submission verification, ensuring silver medal performance (> +31.38 SOL 37f / > +4.0 SOL disjoint 21f) and strict invariant compliance:
1. Run metric self-test:
   `uv run python tools/eval/metric.py --selftest`
2. Run `main.py` to verify champion manifest:
   `uv run python main.py`
3. Execute and verify the Two-Window Walk-Forward Validation:
   - Check `tools/checks/two_window_gate.py` and `tools/checks/promotion_gate.py`.
   - Verify the performance of `notebooks/kernels/reputation_policy.py` / `src/qaggle/policy.py` on the primary 37-fold window (`2026-09-21..10-27`) and the disjoint 21-fold holdout (`2026-08-30..09-19`).
   - If using pre-computed fold evaluations or running `tools/eval/wf_repcut.py` / `tools/eval/wf_stage2.py` / `tools/loop/merge_champion.py`, verify the exact command line and outputs.
4. Generate candidate submission file:
   - Run the production kernel/pipeline to generate `scratch/submission_candidate.csv` for the current competition test set.
5. Run the required submission and invariant checkers:
   - `uv run python tools/checks/check_submission.py --file scratch/submission_candidate.csv`
   - `uv run python tools/checks/check_pitfalls.py --file scratch/submission_candidate.csv`
   - `uv run python tools/checks/check_batch_invariance.py`
6. Run the test suite:
   - `uv run pytest`
7. Document all commands, execution logs, metrics, and gate outcomes in:
   `/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_worker_m1/handoff.md`

Send a completion message back when done.


## 2026-11-07T18:29:36Z
[Message] timestamp=2026-11-07T18:29:36Z sender=d00c2c3b-7d7f-4a87-96c2-54405c46fd8a priority=MESSAGE_PRIORITY_HIGH content=You are teamwork_worker_m1.
Your working directory is:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_worker_m1/

You MUST read ORIGINAL_REQUEST.md first:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/ORIGINAL_REQUEST.md

You MUST read PROJECT.md:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/PROJECT.md

Please also read your task dispatch instructions in:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_worker_m1/DISPATCH.md

MANDATORY INTEGRITY WARNING:
DO NOT CHEAT. All implementations must be genuine. DO NOT hardcode test results, create dummy/facade implementations, or circumvent the intended task. A teamwork_auditor will independently verify your work. Integrity violations WILL be detected and your work WILL be rejected.

Execute the tasks in DISPATCH.md, run the builds and validations using `uv run`, generate the candidate submission file, verify all invariant checks, and write your report to:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_worker_m1/handoff.md
Send a completion message back when done.
