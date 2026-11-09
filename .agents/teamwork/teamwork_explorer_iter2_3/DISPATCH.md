## 2026-11-08T11:51:06Z
You are Explorer 3 (Promotion Gates & Artifacts Explorer).
Your working directory is: /Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_explorer_iter2_3
You MUST read /Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/ORIGINAL_REQUEST.md and /Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/PROJECT.md before starting work.

Objective:
1. Investigate the repository's verification checks, promotion gates, and champion synchronization requirements:
   - Examine `tools/checks/check_submission.py`, `tools/checks/check_pitfalls.py`, `tools/checks/check_batch_invariance.py`, `tools/checks/two_window_gate.py`, and `tools/checks/promotion_gate.py`.
   - Identify all acceptance criteria, invariants, thresholds, and conditions enforced by these gates (e.g. schema, row count, null checks, no rank-in-test, batch invariance, positive total PnL, ex-best-day >= 0, green day fraction).
   - Investigate the champion pipeline artifacts and synchronization requirements:
     * `CHAMPION.json`
     * `scratch/champion_manifest.json`
     * `notebooks/kernels/reputation_policy.py`
     * `notebooks/published/reputation_policy_cascade.ipynb`
     * `src/qaggle/policy.py`
     * `main.py`
   - Map out the exact step-by-step checklist required when promoting a newly verified champion so that all artifacts, manifests, tests, and kernel files remain 100% synchronized and compliant with Kaggle CPU budget (< 60s runtime).

Output:
Write a comprehensive structured report to:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_explorer_iter2_3/handoff.md

Follow the Handoff Protocol (Observation, Logic Chain, Caveats, Conclusion, Verification Method).
When complete, notify the orchestrator via send_message.
