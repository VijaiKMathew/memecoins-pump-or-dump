# Documentation Map

Root policy files stay at the repository root:

- [`AGENTS.md`](../AGENTS.md) — binding competition, data, notebook, and validation rules
- [`CLAUDE.md`](../CLAUDE.md) and [`GEMINI.md`](../GEMINI.md) — assistant entry points

## Canonical Documents

| Document | Read it for |
|---|---|
| [`status/CURRENT_STATE.md`](status/CURRENT_STATE.md) | **Authoritative snapshot**: champion, evidence, ranked roadblocks, next steps |
| [`plans/TOP_50_LEADERBOARD_PLAN.md`](plans/TOP_50_LEADERBOARD_PLAN.md) | Current dual-track execution plan, calendar, and promotion gates |
| [`status/TOP_50_ROADBLOCKS.md`](status/TOP_50_ROADBLOCKS.md) | Current blockers, evidence integrity issues, and go/no-go checklist |
| [`status/EXPERIMENTS.md`](status/EXPERIMENTS.md) | Append-only experiment history and measured outcomes |
| [`status/SUBMISSIONS.md`](status/SUBMISSIONS.md) | Submitted references, LB results, and disposition |
| [`status/NEXT_STEPS.md`](status/NEXT_STEPS.md) | Rolling next-action list |
| [`status/TRACKER.md`](status/TRACKER.md) | Leaderboard watch and champion progression |
| [`status/FAILURE_ATLAS.md`](status/FAILURE_ATLAS.md) | Known failure modes and countermeasures |
| [`status/TRIAL_REGISTRY.md`](status/TRIAL_REGISTRY.md) | Append-only trial log with multiple-comparison reporting |
| [`status/PROJECT_STATUS_REPORT.md`](status/PROJECT_STATUS_REPORT.md) | Milestone-by-milestone progress |
| [`status/IMPLEMENTATION_STATUS_2026-10-28.md`](status/IMPLEMENTATION_STATUS_2026-10-28.md) | Snapshot of the six-workstream implementation status |
| [`status/VALIDATION_20261028T171606Z.md`](status/VALIDATION_20261028T171606Z.md) | Seeds, block bootstrap, PBO/DSR and the confirmation block |

## Directory Guide

| Directory | Contents |
|---|---|
| [`guides/`](guides/) | Onboarding, harness, architecture, and operating playbooks |
| [`plans/`](plans/) | Canonical plan plus supplementary strategy drafts |
| [`research/`](research/) | Public-frontier notes, similar-competition research, and transfer blueprints |
| [`status/`](status/) | Experiments, submissions, leaderboard tracker, roadblocks, and failure atlas |
| [`specs/agent_specs/`](specs/agent_specs/) | Agent task contracts and implementation/audit records |
| [`deep_dive/`](deep_dive/) | Long-form project, data-forensics and pipeline analysis |

## Status vs. Plan

- **Plan** documents describe intended future work and promotion gates.
- **Status** documents record observed evidence, submissions, and current blockers.
- **Research** documents are source material and may include self-reported public claims.
- **Specs** are implementation contracts; they do not override `AGENTS.md` or the official rules.

When documents disagree, use the official competition pages first, then `AGENTS.md`, then the
latest status ledger, then the plan. Record any resolved contradiction in the relevant ledger.
