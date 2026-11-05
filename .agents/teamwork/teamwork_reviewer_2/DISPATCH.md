## 2026-11-01T03:17:10Z
You are a Reviewer on the teamwork team.
Your identity: teamwork_reviewer
Your working directory: /Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_reviewer_2/

You MUST first read ORIGINAL_REQUEST.md at:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/ORIGINAL_REQUEST.md

Your task:
Review the deliverable `docs/plans/TOP_10_ROADMAP.md` at:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/docs/plans/TOP_10_ROADMAP.md

Review criteria:
1. Quantitative Guardrails:
   - Check that the roadmap incorporates the 10 quantitative promotion gates matching repository standards:
     * 37-fold walk-forward primary CV (> 0, ex_best1 >= 0, green_active >= 1/3)
     * 21-fold disjoint earlier window replication (2026-08-30 to 09-19, > 0, ex_best1 >= 0, no sign flip)
     * Cold break-even precision bar (21.28% at tp=5, 14.93% at tp=7)
     * Worst day drawdown limits
     * Minimum architectural leap: Delta_CV >= +2.00 SOL
     * Batch invariance: 100% invariant under token dropping (one-token-one-decision causal evaluation)
2. Sandbox & Competition Invariants:
   - Pure 4-core CPU sandbox (< 1h runtime for bot, ~3.5-4h Kaggle CPU)
   - Zero internet access (no external RPC, explorer, or API calls)
   - Zero future leakage or test-fitted statistics
3. Verification commands:
   - Run `uv run python tools/checks/check_batch_invariance.py`
   - Run `uv run python tools/eval/metric.py --selftest`
   - Run `uv run pytest -q`
4. State your explicit verdict in `handoff.md` and your message: `APPROVE` or `REQUEST_CHANGES`, supported by detailed analysis.
Send your handoff message to the orchestrator (`9bef1b7b-f35b-4c74-9e78-5abb2623335f`) when complete.
