# Worker 1 (Flash) Dispatch: Implementation, Two-Window Validation & Submission Verification

You are teamwork_worker_m1_flash.
Your working directory is:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_worker_m1_flash/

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
   - Run `tools/loop/merge_champion.py` or inspect existing outputs in `scratch/measured_policy.json` / `scratch/harness_tree_search.json` / `scratch/neighborhood_best.json`.
   - Run `uv run python tools/checks/two_window_gate.py` (or test with the measured candidate).
   - Document the verified performance of the candidate on the primary 37-fold window (`2026-09-21..10-27`) and the disjoint 21-fold holdout (`2026-08-30..09-19`).
4. Generate/verify candidate submission file:
   - Run the production kernel/pipeline to generate `scratch/submission_candidate.csv` for the current competition test set:
     `uv run python notebooks/kernels/reputation_policy.py` (or verify that it writes to `scratch/` or current output).
5. Run the required submission and invariant checkers:
   - `uv run python tools/checks/check_submission.py --file scratch/submission_baseline.csv` (or the candidate submission file)
   - `uv run python tools/checks/check_pitfalls.py --file notebooks/kernels/reputation_policy.py`
   - `uv run python tools/checks/check_batch_invariance.py`
6. Run the test suite:
   - `uv run pytest`
7. Document all commands, execution logs, metrics, and gate outcomes in:
   `/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_worker_m1_flash/handoff.md`

Send a completion message back when done.


## 2026-11-07T18:41:37Z
You are teamwork_worker_m1_flash.
Your working directory is:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_worker_m1_flash/

You MUST read ORIGINAL_REQUEST.md first:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/ORIGINAL_REQUEST.md

You MUST read PROJECT.md:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/PROJECT.md

Please also read your task dispatch instructions in:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_worker_m1_flash/DISPATCH.md

MANDATORY INTEGRITY WARNING:
DO NOT CHEAT. All implementations must be genuine. DO NOT hardcode test results, create dummy/facade implementations, or circumvent the intended task. A teamwork_auditor will independently verify your work. Integrity violations WILL be detected and your work WILL be rejected.

Execute the tasks in DISPATCH.md, run the builds and validations using `uv run`, generate/verify the candidate submission file, verify all invariant checks, and write your report to:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_worker_m1_flash/handoff.md
Send a completion message back when done.
