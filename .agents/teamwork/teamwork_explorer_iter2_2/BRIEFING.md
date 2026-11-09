# BRIEFING — 2026-11-08T17:36:30Z

## Mission
Investigate promising candidate ideas and optimization levers across the 5 orthogonal basins (especially EXP-021 through EXP-027 and the `min_a_dd` failure on disjoint OOS) to formulate 2-3 concrete, testable candidate hypotheses for improving walk-forward validation PnL.

## 🔒 My Identity
- Archetype: explorer
- Roles: Candidate Ideas & Basins Explorer
- Working directory: /Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_explorer_iter2_2
- Original parent: 141f62f1-9fa7-4c18-bb4f-71b688401c58
- Milestone: Candidate Ideation & Optimization Levers (Iteration 2)

## 🔒 Key Constraints
- Read-only investigation — do NOT implement or modify project code directly
- Must comply with strict two-window validation (37-fold primary + 21-fold disjoint holdout)
- Focus on escaping the single-signal local optimum without falling into pitfalls (e.g. F-28, F-29, test-day leakage)

## Current Parent
- Conversation ID: 141f62f1-9fa7-4c18-bb4f-71b688401c58
- Updated: not yet

## Investigation State
- **Explored paths**:
  - `docs/status/EXPERIMENTS.md` (EXP-020 through EXP-027)
  - `docs/status/CURRENT_STATE.md`, `CHAMPION.json`
  - `docs/specs/agent_specs/TASK_08_GLOBAL_OPTIMA_MULTI_PILLAR_BREAKTHROUGH.md`
  - `src/qaggle/policy.py`, `src/qaggle/harness/global_leap.py`, `notebooks/kernels/reputation_policy.py`
  - `tests/test_policy_and_gates.py`, `tests/test_min_a_dd_floor.py`
  - Empirical walk-forward evaluation across all 38,828 deduplicated tokens (37f primary and 21f disjoint)
- **Key findings**:
  1. Root cause of EXP-027 `min_a_dd` failure identified: Unconditional `a_dd >= 0.80` killed the 2026-09-02 winner (`mint = 7VwjRc8...`, `a_sol = 2123.8 SOL`, `a_dd = 0.5517`, `max_x = 5.46x`, `+3.70 SOL`). In mega-pools (`a_sol >= 550.0 SOL`), violent opening rebalancing naturally dips down to 0.55 before rallying past 5x.
  2. Conjunctive unlock mechanism: Conditioning the floor on non-mega pools (`(a_dd >= 0.75) | (a_sol >= 550.0)`) prunes 10 exhausted dumpers on primary 37f (lifting PnL from `+128.41` to `+133.71 SOL`, improving worst day from `-7.00` to `-6.00 SOL`, and lifting precision from `23.73%` to `25.00%`) while retaining 100% of disjoint 21f OOS (`+10.10 SOL`, 75.0% precision).
  3. Tier 2 Adaptive Catch bundle leakage: `adaptive_catch_max_bundles = 5.0` contributed directly to the `-7.00 SOL` worst day. Tightening to `4.0` restores worst day to `-2.00 SOL` and lifts PnL to `+130.02 SOL`.
  4. Convex step-up unlock: Goldilocks High-OBI tier (`obi >= 0.55`, `180 <= a_sol <= 550`) captures super-runners (e.g. `7uj4xHw...` reaching 31x). Raising `goldilocks_tp_high_obi` from `21.0` to `25.0` nets `+135.31 SOL` (+6.90 SOL lift) on primary while preserving disjoint OOS at `+10.10 SOL`.
  5. Combining Conjunctive Anti-Exhaustion Guard + Goldilocks TP 25.0 delivers `+140.61 SOL` primary (+12.20 SOL lift) and `+10.10 SOL` disjoint (`+150.71 SOL` 58f combined total).
- **Unexplored areas**:
  - Live Telegram bot execution on unseen post-freeze rotations.

## Key Decisions Made
- Formulate 3 distinct testable candidate hypotheses:
  - Hypothesis 1: Conjunctive Anti-Exhaustion Liquidity Guard (`(a_dd >= 0.75) | (a_sol >= 550.0)`)
  - Hypothesis 2: Goldilocks Ballistic Continuation Rescaling (`goldilocks_tp_high_obi = 25.0`)
  - Hypothesis 3: Anti-Sybil Bundle Guard on Tier 2 Adaptive Catch (`adaptive_catch_max_bundles = 4.0` or `3.0`)
- Deliver comprehensive handoff report to `handoff.md`.

## Artifact Index
- DISPATCH.md — record of orchestrator dispatch
- progress.md — liveness heartbeat
- handoff.md — final comprehensive report
