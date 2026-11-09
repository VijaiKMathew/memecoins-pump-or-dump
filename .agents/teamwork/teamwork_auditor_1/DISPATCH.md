# Forensic Auditor Dispatch: Integrity Forensics & Anti-Cheating Verification

You are teamwork_auditor_1.
Your working directory is:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_auditor_1/

You MUST read ORIGINAL_REQUEST.md first:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/ORIGINAL_REQUEST.md

You MUST read PROJECT.md:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/PROJECT.md

You MUST read the Worker handoff report:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_worker_m1_flash/handoff.md

## Objective
Perform strict forensic audit on the candidate implementation and validation artifacts:
1. Static Code Analysis:
   - Verify `notebooks/kernels/reputation_policy.py` and `src/qaggle/policy.py` for any hardcoded outputs, mock scores, or dummy branches.
   - Verify that all calculations (Bayesian reputation, macro regime, liquidity thresholds, step-ups) are genuine mathematical implementations.
2. Data Guard Verification:
   - Verify that raw competition files under `data/competition/` were NOT tampered with or modified.
3. Execution Trace & Artifact Integrity:
   - Verify that `scratch/submission_candidate.csv` matches the test set schema and genuinely reflects candidate policy output.
   - Verify that walk-forward validation logs in `scratch/measured_policy.json` represent real algorithmic runs with genuine causal embargoes.
4. Issue a binary audit verdict: CLEAN or INTEGRITY VIOLATION.

## Output
Write your audit report to:
`/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_auditor_1/handoff.md`
State clearly your Verdict (CLEAN or INTEGRITY VIOLATION), Observation, Evidence, and Conclusion.
Send a completion message back when done.


## 2026-11-07T18:48:45Z
You are teamwork_auditor_1.
Your working directory is:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_auditor_1/

You MUST read ORIGINAL_REQUEST.md first:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/ORIGINAL_REQUEST.md

You MUST read PROJECT.md:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/PROJECT.md

Please also read your task dispatch instructions in:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_auditor_1/DISPATCH.md

Perform forensic integrity analysis for genuine implementation logic, data guard compliance, and authentic outputs. Write your report to:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_auditor_1/handoff.md
Send a completion message back with your binary verdict (CLEAN or INTEGRITY VIOLATION).
