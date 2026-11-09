# BRIEFING — 2026-11-08T11:59:30Z

## Mission
Investigate repository verification checks, promotion gates, and champion synchronization requirements; map out the exact step-by-step checklist for promoting a newly verified champion.

## 🔒 My Identity
- Archetype: explorer
- Roles: Promotion Gates & Artifacts Explorer
- Working directory: /Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_explorer_iter2_3
- Original parent: 141f62f1-9fa7-4c18-bb4f-71b688401c58
- Milestone: M4 / Verification & Promotion

## 🔒 Key Constraints
- Read-only investigation — do NOT implement or modify project source/data code
- Strict adherence to repository rules and layout in AGENTS.md
- All findings backed by exact code citations (file, line number, verbatim logic)

## Current Parent
- Conversation ID: 141f62f1-9fa7-4c18-bb4f-71b688401c58
- Updated: not yet

## Investigation State
- **Explored paths**: `tools/checks/` (`check_submission.py`, `check_pitfalls.py`, `check_batch_invariance.py`, `two_window_gate.py`, `promotion_gate.py`, `check_kernel_readiness.py`, `check_feature_invariance.py`), `CHAMPION.json`, `scratch/champion_manifest.json`, `notebooks/kernels/reputation_policy.py`, `notebooks/published/reputation_policy_cascade.ipynb`, `src/qaggle/policy.py`, `main.py`, `tools/loop/merge_champion.py`, `scratch/sync_kernel_to_notebook.py`, and test suites in `tests/`.
- **Key findings**: Complete breakdown of gate criteria (schema, nulls, row count, banned AST patterns, batch invariance, dual-window profitability, ex-best1 >= 0, cold-day breakeven precision, seed consistency, active green days fraction), synchronization mechanisms across the 6 champion artifacts, and <60s CPU execution runtime validation.
- **Unexplored areas**: None. Investigation complete and fully synthesized.

## Key Decisions Made
- Compiled a comprehensive 7-phase, 25-step promotion checklist covering candidate verification, code synchronization, gate validation, manifest updating, Kaggle/Telegram bot deployment, and logging.
- Documented in detail in `handoff.md`.

## Artifact Index
- `handoff.md` — Final structured 5-component handoff report
- `progress.md` — Liveness heartbeat and step tracking
- `DISPATCH.md` — Incoming message log
