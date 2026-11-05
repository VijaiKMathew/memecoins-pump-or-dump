# BRIEFING — 2026-11-01T03:26:00Z

## Mission
Empirically verify and stress-test the claims, numbers, and mechanisms in `docs/plans/TOP_10_ROADMAP.md`.

## 🔒 My Identity
- Archetype: empirical-challenger
- Roles: critic, specialist
- Working directory: /Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_challenger_1
- Original parent: 9bef1b7b-f35b-4c74-9e78-5abb2623335f
- Milestone: top10-roadmap-verification
- Instance: 1 of 1

## 🔒 Key Constraints
- Review-only — do NOT modify implementation code
- Must run verification code directly (no trusting worker claims or logs)
- Empirical verification of claims, payoff math, batch invariance, test suite

## Current Parent
- Conversation ID: 9bef1b7b-f35b-4c74-9e78-5abb2623335f
- Updated: 2026-11-01T03:26:00Z

## Review Scope
- **Files to review**: docs/plans/TOP_10_ROADMAP.md, CHAMPION.json, scratch/neighborhood_best.json, tools/eval/metric.py, tools/checks/check_batch_invariance.py, tools/checks/check_kernel_readiness.py
- **Interface contracts**: AGENTS.md, tasks/SYSTEM_CONTRACT.md
- **Review criteria**: empirical correctness, stress testing, reproducibility, math exactness

## Key Decisions Made
- Confirmed EXP-020 walk-forward metrics (+37.36 SOL CV, +6.10 SOL OOS, 49 takes, 11 hits, -2.00 worst day, +7.80 ex-best-1).
- Confirmed baseline EXP-018 metrics (+26.06 SOL CV, +2.40 SOL OOS, 49 takes, 12 hits, -2.00 worst day, +12.50 ex-best-1).
- Confirmed payoff math $p^* = 1/(tp - 0.30)$ (21.28% at tp=5, 14.93% at tp=7) and metric selftest.
- Confirmed batch invariance (369 vs 349 tokens: 100% invariant tp decisions).
- Confirmed 111/111 unit tests passing in 15.76s.
- Confirmed kernel readiness: 2 passes in 3.7s and 4.2s, byte-identical.
- Discovered critical stress condition: in disjoint earlier window, all 3 step-up tokens ($tp=7$) were rugs (max_x < 2.1), so $tp=7$ had 0% precision in OOS, but survived because $tp=5$ hits carried $+11.10$ SOL and all 3 would have lost -1.0 SOL anyway. Strict gating ($a_{\text{sol}} \ge 180$, $\tau_{99.92\%}$, $r_{\text{24h}} \ge 0.04$) is mandatory.

## Artifact Index
- DISPATCH.md — incoming dispatch records
- progress.md — liveness heartbeat and subtask tracking
- handoff.md — 5-component handoff report

## Attack Surface
- **Hypotheses tested**:
  - H1: EXP-020 leap replication (+37.36 SOL CV / +6.10 SOL OOS) -> CONFIRMED.
  - H2: Breakeven precision formula $p^* = 1/(tp - 0.30)$ -> CONFIRMED (21.28% at tp=5, 14.93% at tp=7).
  - H3: Ranking history census (135 teams, 32 scored days, 70.37% bleeding) -> CONFIRMED.
  - H4: Batch invariance under row deletion -> CONFIRMED.
  - H5: Unit test suite green -> CONFIRMED (111 tests passing).
- **Vulnerabilities found**:
  - Step-up tp=7 did not generate any hits in the disjoint earlier window (0/3 hits), but did not increase drawdown because all 3 were complete rugs that would have missed at tp=5 anyway.
  - Mean miss loss across entire token population is -0.7769 SOL (-0.6755 in deep clean pools), but taken trades in the extreme reputation tail can still hit full rug floor (-1.00 SOL).
- **Untested angles**:
  - Real-time execution during live 14-day bot evaluation (2026-12-01 to 2026-12-14).

## Loaded Skills
- None
