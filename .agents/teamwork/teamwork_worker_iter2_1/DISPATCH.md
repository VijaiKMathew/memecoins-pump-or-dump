## 2026-11-08T12:09:07Z
You are Worker 1 (Candidate Implementation, Walk-Forward Evaluation & Artifact Synchronization Worker).
Your working directory is: /Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_worker_iter2_1
You MUST read /Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/ORIGINAL_REQUEST.md and /Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/PROJECT.md before starting work.

Also review the detailed handoff reports from the 3 Explorers:
- Explorer 1 (Harness & Basines): /Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_explorer_iter2_1/handoff.md
- Explorer 2 (Candidate Ideas & EXP-027 Diagnosis): /Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_explorer_iter2_2/handoff.md
- Explorer 3 (Promotion Gates & Checklist): /Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_explorer_iter2_3/handoff.md

MANDATORY INTEGRITY WARNING:
DO NOT CHEAT. All implementations must be genuine. DO NOT hardcode test results, create dummy/facade implementations, or circumvent the intended task. A teamwork_auditor will independently verify your work. Integrity violations WILL be detected and your work WILL be rejected.

Write ownership:
You exclusively own:
- `src/qaggle/policy.py`
- `notebooks/kernels/reputation_policy.py`
- `notebooks/published/reputation_policy_cascade.ipynb`
- `submission.csv`
- `scratch/submission_candidate.csv`
- `tests/test_min_a_dd_floor.py` and `tests/test_policy_and_gates.py` (if test updates are needed)
- `docs/status/EXPERIMENTS.md`
- `docs/status/CURRENT_STATE.md`
- `CHAMPION.json`
- `scratch/champion_manifest.json`

Task Objectives:
1. Implement Candidate Hypothesis 1 (Conjunctive Anti-Exhaustion Guard) & Candidate Hypothesis 2 (Goldilocks Convex Continuation Step-Up):
   - In `src/qaggle/policy.py`:
     * Add `min_a_dd_mega_sol: float | None = 550.0` to `ReputationPolicyConfig`.
     * Update `apply_reputation_policy`: when `cfg.min_a_dd` is set (e.g. 0.75), evaluate:
       `dd_ok = (a_dd >= cfg.min_a_dd) | (a_sol >= (cfg.min_a_dd_mega_sol if cfg.min_a_dd_mega_sol is not None else 550.0))`
       and apply `sel = sel & dd_ok`.
     * Update `goldilocks_tp_high_obi` in `ReputationPolicyConfig` to 25.0 (up from 21.0).
   - In `notebooks/kernels/reputation_policy.py`:
     * Set `MIN_A_DD_FLOOR = 0.75`
     * Set `MIN_A_DD_MEGA_SOL = 550.0`
     * Set `GOLDILOCKS_TP_HIGH_OBI = 25.0`
     * Ensure in `decide_tokens` that:
       `dd_ok = (a_dd >= MIN_A_DD_FLOOR) | (a_sol >= MIN_A_DD_MEGA_SOL)`
       is evaluated on candidate tokens.
   - Synchronize `notebooks/published/reputation_policy_cascade.ipynb` by running:
     `uv run python scratch/sync_kernel_to_notebook.py`
   - Update `tests/test_min_a_dd_floor.py` to reflect the conjunctive mega-pool exemption.

2. Run dual-window walk-forward validation:
   - Evaluate the policy across both windows using `walk_forward_reputation_policy`:
     * Primary 37-fold window (`2026-09-20` to `2026-10-26`)
     * Disjoint 21-fold holdout window (`2026-08-30` to `2026-09-19`)
   - Quantify total PnL, worst day, ex-best-1d, precision, takes, and hits on both windows. Verify that primary PnL improves over the current champion (+129.45 SOL baseline) and disjoint PnL is positive (+10.10 SOL, passing two-window gate).

3. Record the Experiment in `docs/status/EXPERIMENTS.md`:
   - Append an entry `## EXP-028 · 2026-11-08 · Conjunctive Anti-Exhaustion Guard & Goldilocks Convex Step-Up (tp=25)`
   - Include hypothesis, change, walk-forward verification metrics table, verdict, and mechanism.

4. Generate and Validate Production Submission:
   - Run the production script:
     `uv run python notebooks/kernels/reputation_policy.py`
   - Confirm wall-clock runtime (< 60s CPU).
   - Copy `submission.csv` to `submissions/submission_exp028_conjunctive_dd_stepup25_2026-11-08.csv`.
   - Update `CHAMPION.json` with the new verified metrics and updated files list.
   - Run `uv run python main.py` to validate `CHAMPION.json` and generate `scratch/champion_manifest.json`.
   - Update `docs/status/CURRENT_STATE.md`.

5. Run Verification Gates:
   - `uv run python tools/checks/check_submission.py --file submission.csv`
   - `uv run python tools/checks/check_pitfalls.py --file submission.csv`
   - `uv run python tools/checks/check_batch_invariance.py`
   - `uv run pytest`

Output:
Write a comprehensive handoff report to:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_worker_iter2_1/handoff.md
Following the Handoff Protocol (Observation, Logic Chain, Caveats, Conclusion, Verification Method).
When complete, notify the orchestrator via send_message.
