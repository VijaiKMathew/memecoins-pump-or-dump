# BRIEFING — 2026-11-07T18:55:00Z

## Mission
Adversarially verify and stress-test two-window PnL calculations, gating stability, and batch invariance for candidate policy and submission pipeline.

## 🔒 My Identity
- Archetype: empirical_challenger
- Roles: critic, specialist
- Working directory: /Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_challenger_1
- Original parent: d00c2c3b-7d7f-4a87-96c2-54405c46fd8a
- Milestone: M1
- Instance: 1 of 1

## 🔒 Key Constraints
- Review-only — do NOT modify implementation code (report findings/bugs, do not fix them directly)
- Empirical verification mandatory — write and run real stress tests, harnesses, oracles
- Rely only on reproducible evidence, not claims or pre-existing logs
- Layout compliance: write only to own directory (.agents/teamwork/teamwork_challenger_1/)

## Current Parent
- Conversation ID: d00c2c3b-7d7f-4a87-96c2-54405c46fd8a
- Updated: 2026-11-07T18:55:00Z

## Review Scope
- **Files reviewed**: `tools/eval/metric.py`, `src/qaggle/metric.py`, `tools/checks/two_window_gate.py`, `tools/checks/check_batch_invariance.py`, `src/qaggle/policy.py`, `notebooks/kernels/reputation_policy.py`, `tools/loop/merge_champion.py`, `scratch/measured_recent.json`, `scratch/measured_earlier.json`, `scratch/measured_policy.json`, `submission.csv`, `scratch/submission_candidate.csv`
- **Interface contracts**: `PROJECT.md`, `AGENTS.md`
- **Review criteria**: PnL math correctness, boundary handling, non-trivial batch invariance when takes > 0, gate rejection of adversarial inputs, deterministic reproducibility

## Key Decisions Made
- Confirmed metric calculation correctness across 100,000 cases (vectorized vs scalar discrepancy = 0.00e+00).
- Confirmed two-window gate robustness against all adversarial failure modes (sign flip, negative ex-best1, cold bar, seed inconsistency).
- Addressed trivial zero-take testing in `check_batch_invariance.py` by constructing an active-day stress harness across all 8 historical active days (288 tests, 0 violations).
- Verified standalone kernel execution time (42s CPU) and output validity against competition rules.
- Verdict formulated: **APPROVE**.

## Artifact Index
- `.agents/teamwork/teamwork_challenger_1/DISPATCH.md` — dispatch instructions
- `.agents/teamwork/teamwork_challenger_1/BRIEFING.md` — persistent memory & state
- `.agents/teamwork/teamwork_challenger_1/progress.md` — heartbeat and progress tracker
- `.agents/teamwork/teamwork_challenger_1/handoff.md` — final handoff report

## Attack Surface
- **Hypotheses tested**:
  - H1: Metric function might fail on boundary inputs (`tp=3.0`, `tp=100.0`, `final_x - 1.3 > -1.0`, `final_x - 1.3 < -1.0`) or show vectorized discrepancy. (Falsified: 100% exact match).
  - H2: Two-window gate might silently allow sign flips, negative ex-best-day, or sub-breakeven precision. (Falsified: strictly rejects all failure modes).
  - H3: Batch invariance might fail when tested on active days with takes > 0 under shuffling or token deletion. (Falsified: 288 tests yielded 0 violations).
- **Vulnerabilities found**:
  - Existing `check_batch_invariance.py` evaluated the deprecated `starter2_model` where `takes full=0 subset=0`, masking any potential batch dependence on non-trivial active days. Empirical stress harness on `apply_reputation_policy` resolved this by testing 288 non-trivial active day permutations.
- **Untested angles**:
  - Extreme multi-gigabyte tape parquet streaming under low RAM conditions (out of scope for M1 policy verification).

## Loaded Skills
- None specified
