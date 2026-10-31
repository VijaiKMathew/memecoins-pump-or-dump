# Documentation Map

Root policy files stay at the repository root:

- [`AGENTS.md`](../AGENTS.md) — binding competition, data, notebook, validation, and 5-Basin Global Optima rules
- [`CLAUDE.md`](../CLAUDE.md) and [`GEMINI.md`](../GEMINI.md) — assistant entry points
- [`tasks/SYSTEM_CONTRACT.md`](../tasks/SYSTEM_CONTRACT.md) and [`tasks/RUNBOOK_WORKER.md`](../tasks/RUNBOOK_WORKER.md) — Tier-2 Flash Worker contracts (`TASK_01`–`TASK_08`)

## Canonical Documents

| Document | Read it for |
|---|---|
| [`status/CURRENT_STATE.md`](status/CURRENT_STATE.md) | **Authoritative snapshot (Rev 5.0)**: `EXP-018` champion (`+26.06` / `+2.40`), ranked roadblocks, and the 5-Basin Global Optima Gold Medal roadmap |
| [`plans/TOP_50_LEADERBOARD_PLAN.md`](plans/TOP_50_LEADERBOARD_PLAN.md) | Master execution plan, frame-aware benchmark matrix, and Gold Medal Global Optima roadmap |
| [`plans/TOP_50_TO_TOP_20_LONG_RUN_PLAN.md`](plans/TOP_50_TO_TOP_20_LONG_RUN_PLAN.md) | Long-run campaign design from Top 50 → Top 20 → Top 10 (Gold Medal) |
| [`plans/TOP_10_LEADERBOARD_RUNBOOK.md`](plans/TOP_10_LEADERBOARD_RUNBOOK.md) | Tactical runbook for breaking past the `+31.38 SOL` (Kaggle) / `+11.44 SOL` (Bot League) Gold Medal cutoffs |
| [`status/HARNESS_TRACKER.md`](status/HARNESS_TRACKER.md) | Automated Global Leap & Harness² progression ledger (Local Optima vs. Global Optima) |
| [`status/TOP_50_ROADBLOCKS.md`](status/TOP_50_ROADBLOCKS.md) | Historical blockers, evidence integrity audit, and go/no-go checklist |
| [`status/EXPERIMENTS.md`](status/EXPERIMENTS.md) | Append-only experiment history (`EXP-000` → `EXP-019`) and measured outcomes |
| [`status/SUBMISSIONS.md`](status/SUBMISSIONS.md) | Submitted references, LB/bot results, and disposition |
| [`status/NEXT_STEPS.md`](status/NEXT_STEPS.md) | Rolling next-action list and Global Optima execution queue |
| [`status/TRACKER.md`](status/TRACKER.md) | Leaderboard watch and champion progression |
| [`status/FAILURE_ATLAS.md`](status/FAILURE_ATLAS.md) | Known failure modes (`F-01`–`F-29`) and mechanical countermeasures |
| [`status/TRIAL_REGISTRY.md`](status/TRIAL_REGISTRY.md) | Append-only trial log with multiple-comparison reporting |
| [`status/PROJECT_STATUS_REPORT.md`](status/PROJECT_STATUS_REPORT.md) | Milestone-by-milestone progress tracker |
| [`specs/agent_specs/FRONTIER_AGENT_PLAYBOOK.md`](specs/agent_specs/FRONTIER_AGENT_PLAYBOOK.md) | Tier-1 Frontier Architect prompts + Tier-2 Flash Worker dispatch (`TASK_01`–`TASK_08`) |

## Directory Guide

| Directory | Contents |
|---|---|
| [`guides/`](guides/) | Onboarding, harness, architecture, and operating playbooks |
| [`plans/`](plans/) | Canonical Gold Medal / Top-10 / Top-20 / Top-50 plans |
| [`research/`](research/) | Public-frontier notes, cohort analysis, similar-competition research, and transfer blueprints |
| [`status/`](status/) | Experiments, submissions, leaderboard tracker, roadblocks, and failure atlas |
| [`specs/agent_specs/`](specs/agent_specs/) | Agent task contracts (`TASK_01`–`TASK_08`) and implementation/audit records |
| [`deep_dive/`](deep_dive/) | Long-form project, data-forensics and pipeline analysis |

## Status vs. Plan

- **Plan** documents describe intended future work, Global Optima basin-hopping, and promotion gates.
- **Status** documents record observed evidence, submissions, and current blockers.
- **Research** documents are source material and may include self-reported public claims.
- **Specs** are implementation contracts; they do not override `AGENTS.md` or the official rules.

When documents disagree, use the official competition pages first, then `AGENTS.md`, then
`docs/status/CURRENT_STATE.md`, then the plan. Record any resolved contradiction in `EXPERIMENTS.md`.
