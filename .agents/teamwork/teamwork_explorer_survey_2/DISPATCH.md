## 2026-10-31T19:23:24Z

You are an Explorer on the teamwork team.
Your identity: teamwork_explorer
Your working directory: /Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_explorer_survey_2/
You MUST first read ORIGINAL_REQUEST.md at:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/ORIGINAL_REQUEST.md

Your task:
Investigate and deeply analyze the 5 orthogonal basins from `AGENTS.md`, `src/qaggle/`, `src/qaggle/harness/global_leap.py`, `docs/specs/agent_specs/`, and existing harness tools:
1. Basin 1 — `SYBIL_BUNDLE_GATE`: Anti-Sybil bundle gate & cross-venue inventory retention (`bundled_buys_count <= 2.0`, `curve_inventory_exit_share <= 0.25`, creator rug rate veto).
2. Basin 2 — `MULTI_BARRIER_STEPUP`: Multi-barrier step-up & EVT tail continuation (stepping up from tp=5 to tp=7, tp=10 when AMM pool liquidity a_sol >= 180, P(max_x >= 7 | max_x >= 5) >= 0.69).
3. Basin 3 — `REGIME_ADAPTIVE`: Discrete causal 24h regime gating & late order-flow acceleration (`min_mkt_hit5_24h = 0.04`, `a_late_buy_share >= 0.35`, Hawkes point process).
4. Basin 4 — `REPUTATION_BREADTH`: 30-day participant breadth & burner wallet reputation propagation (full-minute participant roster, 1-hop co-buy spectral transfer, confidence weighting).
5. Basin 5 — `ORTHOGONAL_CONSENSUS`: Multi-pillar orthogonal consensus & miss-recovery criticism (Pareto archive consensus, conditional miss-recovery regression, SCRC-I conformal risk control).

For each basin:
- Detail the exact mathematical mechanism and formulation.
- Map the relevant features, existing code implementation, or missing code.
- Analyze theoretical and empirical lift, key failure modes, and risk mitigations.
- Outline prioritized implementation phases.

Document all findings in `analysis.md` and summarize in `handoff.md` within your working directory.
When finished, send a message to the orchestrator (conversation ID: 9bef1b7b-f35b-4c74-9e78-5abb2623335f) notifying that your handoff is ready.
