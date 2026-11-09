# BRIEFING — 2026-11-07T18:25:00Z

## Mission
Investigate the current champion architecture, parameters, baseline performance on 37-fold and disjoint 21-fold windows, and execution flow (EXP-018 baseline and EXP-025/EXP-026 evolutions).

## 🔒 My Identity
- Archetype: explorer
- Roles: survey, analysis, synthesis
- Working directory: /Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_explorer_survey_1
- Original parent: 9bef1b7b-f35b-4c74-9e78-5abb2623335f
- Milestone: Competitive landscape and benchmark gap survey
- Current Parent: d00c2c3b-7d7f-4a87-96c2-54405c46fd8a
- Current Milestone: Champion Architecture and Baseline Performance Analysis

## 🔒 Key Constraints
- Read-only investigation — do NOT implement
- Do NOT modify codebase or write outside assigned directory
- Deliver analysis in analysis.md and summarize in handoff.md
- All findings backed by exact file paths, line numbers, and metrics
- Preserve all 🔒 sections

## Current Parent
- Conversation ID: d00c2c3b-7d7f-4a87-96c2-54405c46fd8a
- Updated: 2026-11-07T18:25:00Z

## Investigation State
- **Explored paths**: [`notebooks/published/reputation_policy_cascade.ipynb`, `notebooks/kernels/reputation_policy.py`, `docs/status/CURRENT_STATE.md`, `src/qaggle/policy.py`, `tools/eval/wf_rep.py`, `tools/eval/wf_stage2.py`, `AGENTS.md`, `CHAMPION.json`, `docs/status/EXPERIMENTS.md`, `tools/checks/two_window_gate.py`, `tools/checks/promotion_gate.py`, `src/qaggle/windows.py`, `tests/test_policy_and_gates.py`]
- **Key findings**:
  1. EXP-018 baseline champion established the foundational 2-gate architecture: discrete causal 24h market regime gate (`rec_r >= 0.04`) + anti-Sybil bundle overhang gate (`bundled_buys_count <= 2.0`), cutting drawdowns from -8.00 to -2.00 on 37f (+26.06 SOL, 24.5% prec) and flipping disjoint 21f from -31.29 to +2.40 SOL (28.6% prec).
  2. The production codebase has evolved through EXP-025/EXP-026: Grand Council multi-tier barriers (Goldilocks continuous tp=21..28, Super-Goldilocks tp=32..38, Simons Hawkes tp=15, mega-pool tp=8, base tp=5), Graham 85 SOL reserve floor, Burry/Munger exit-absorption, full-breadth 32 AMM / 15 curve roster with sqrt(sol) weighting, Luo WWW '26 net_hold >= 0.70 anti-flip filter, Losavio '26 1-hop burner co-buy propagation, curve fast-graduation bonus (+0.015), Tier 2 Adaptive Catch (tp=5/8), and Track-C Pure Ballistic Physics catch (tp=8/12).
  3. Performance on primary 37f: +26.06 SOL (EXP-018) -> +129.45 SOL verified base (+240 to +300+ SOL ceiling, EXP-026) with 0.00 SOL worst day. Performance on disjoint 21f: +2.40 SOL (EXP-018) -> +10.10 SOL (EXP-026, 75.0% prec, worst day -1.00 SOL).
  4. Execution flow: pure CPU, 51-53s runtime in Kaggle CPU image, atomic CSV generation, wrapped in exception fallback to all-zero submission, zero external network access, fully batch-invariant.
- **Unexplored areas**: None for champion survey task.

## Key Decisions Made
- Analyzed both foundational EXP-018 architecture (as explicitly requested) and full evolved EXP-025/EXP-026 production kernel so caller has complete historical and current operational context.

## Artifact Index
- DISPATCH.md — Received dispatch instructions
- BRIEFING.md — Situational awareness
- progress.md — Heartbeat and progress tracking
- handoff.md — Comprehensive 5-component handoff report
