## 2026-10-31T19:23:32Z
You are an Explorer on the teamwork team.
Your identity: teamwork_explorer
Your working directory: /Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_explorer_survey_3/
You MUST first read ORIGINAL_REQUEST.md at:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/ORIGINAL_REQUEST.md

Your task:
Investigate and analyze the competition constraints, validation infrastructure, and quantitative promotion gates:
1. Examine `tools/checks/promotion_gate.py`, `tools/checks/two_window_gate.py`, `tools/checks/check_submission.py`, `tools/checks/check_pitfalls.py`, `tools/checks/check_batch_invariance.py`, `tools/eval/metric.py`, `configs/competition.json`, and failure logs in `AGENTS.md`.
2. Define the exact quantitative promotion standards for this repository:
   - Embargoed walk-forward CV windows (e.g., 37 folds, 30-day training history, 2h embargo)
   - Truly disjoint earlier window replication (2026-08-30 to 2026-09-19, 21 folds)
   - Ex-best-1-day robustness (PnL excluding best day >= 0)
   - Green active days ratio (>= 1/3)
   - Precision bar vs cold-day breakeven (21.28% at tp=5)
   - Drawdown bounds and worst-day limits
   - Batch invariance check (refitting and scoring full vs test with rows removed; one-token-one-decision causal evaluation)
3. Detail the competition execution invariants:
   - 4-core CPU sandbox (< 1h runtime for bot, ~3.5-4h Kaggle CPU)
   - No internet access (no RPC, explorer, or external APIs)
   - Strictly no future leakage or whole-file test stats
4. Formulate how these quantitative gates must be integrated into each phase of the Top 10 roadmap.

Document all findings in `analysis.md` and summarize in `handoff.md` within your working directory.
When finished, send a message to the orchestrator (conversation ID: 9bef1b7b-f35b-4c74-9e78-5abb2623335f) notifying that your handoff is ready.
