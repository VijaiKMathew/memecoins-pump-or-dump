# BRIEFING — 2026-11-08T12:40:00Z

## Mission
Empirically and adversarially stress-test EXP-028 claims (+140.62 SOL 37f, +10.10 SOL disjoint 21f), check for leakage/lookahead, boundary conditions, edge cases, NaN handling, ex-best-1-day robustness, and deliver an empirical verdict.

## 🔒 My Identity
- Archetype: empirical_challenger
- Roles: critic, specialist
- Working directory: /Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_challenger_iter2_1
- Original parent: 141f62f1-9fa7-4c18-bb4f-71b688401c58
- Milestone: iteration_2_validation
- Instance: 1 of 1

## 🔒 Key Constraints
- Review-only — do NOT modify implementation code directly unless temporary test harnesses outside .agents/teamwork/
- Never trust worker claims or logs without running independent verification code
- Empirically reproduce all results; if a bug cannot be reproduced empirically, it does not count
- .agents/teamwork/ holds metadata only

## Current Parent
- Conversation ID: 141f62f1-9fa7-4c18-bb4f-71b688401c58
- Updated: 2026-11-08T12:40:00Z

## Review Scope
- **Files to review**:
  - `src/qaggle/policy.py`
  - `notebooks/kernels/reputation_policy.py`
  - `notebooks/published/reputation_policy_cascade.ipynb`
  - `tools/eval/wf_rep.py`
  - `tools/eval/wf_stage2.py`
  - `tools/checks/two_window_gate.py`
  - `tools/checks/promotion_gate.py`
  - `tests/test_policy.py`, `tests/test_min_a_dd_floor.py`, `tests/test_exp028_adversarial_oracle.py`
  - Worker 1 handoff: `.agents/teamwork/teamwork_worker_iter2_1/handoff.md`
- **Interface contracts**: `PROJECT.md` / `AGENTS.md` / `tasks/SYSTEM_CONTRACT.md`
- **Review criteria**: correctness, empirical replication, leakage/lookahead freedom, boundary & NaN safety, ex-best-1 robustness

## Attack Surface
- **Hypotheses tested**:
  - Did EXP-028 leak future data via `a_sol`, `a_dd`, or lookahead in 2h embargo? -> REJECTED: Embargo `mt <= day_start - 7200` is strictly enforced.
  - Does the +140.62 / +10.10 result hold with strict embargo and clean cache? -> CONFIRMED: 100% empirical replication.
  - Does `a_sol >= 550.0` or null/NaN `a_dd`/`a_sol` trigger crashes, false triggers, or NaNs in production? -> TESTED: Handled cleanly without leaks or exceptions.
  - Is ex-best-1-day robustness strictly >= 0 on both windows? -> CONFIRMED: +41.16 SOL (37f) and +6.40 SOL (21f).
  - Is the test-day batch invariance preserved? -> CONFIRMED: Passed `check_batch_invariance.py`.
- **Vulnerabilities found**:
  - Polars 3-valued logic on null `a_dd`: `null >= 0.75` returns `null` in Polars (which drops token in kernel) vs `.fill_null(1.0)` in `policy.py` (which keeps token). However, in empirical dataset, 100% of tokens with null `a_dd` also have null `a_sol`, which fails `a_sol >= 85.0` in both engines. Zero divergence observed in practice.
- **Untested angles**:
  - Performance on live unseen days (2026-12-01 to 2026-12-14) depends on future market conditions, mitigated by causal 24h market rate gate.

## Loaded Skills
- None explicitly loaded.

## Key Decisions Made
- Confirmed empirical validity of EXP-028: primary 37f +140.62 SOL, disjoint 21f +10.10 SOL.
- Verified that 9 false-positive exhaustion dumps are vetoed, saving +9.00 SOL and reducing worst day to -6.00 SOL.
- Verified that the 2026-09-02 mega-pool winner (`a_sol = 2123.8 SOL`, +3.70 SOL) is 100% preserved.
- Verified that Goldilocks step-up to tp=25 adds +6.90 SOL on confirmed runners without downside risk.
- Approved EXP-028 promotion.

## Artifact Index
- `.agents/teamwork/teamwork_challenger_iter2_1/DISPATCH.md` — Inbound instructions
- `.agents/teamwork/teamwork_challenger_iter2_1/BRIEFING.md` — Situational awareness
- `.agents/teamwork/teamwork_challenger_iter2_1/progress.md` — Liveness heartbeat
- `.agents/teamwork/teamwork_challenger_iter2_1/handoff.md` — Final adversarial report
- `tests/test_exp028_adversarial_oracle.py` — Adversarial stress-test oracle
