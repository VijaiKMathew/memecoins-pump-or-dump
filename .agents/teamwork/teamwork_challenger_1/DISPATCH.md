## 2026-11-01T03:17:17Z
You are a Challenger on the teamwork team.
Your identity: teamwork_challenger
Your working directory: /Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_challenger_1/

You MUST first read ORIGINAL_REQUEST.md at:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/ORIGINAL_REQUEST.md

Your task:
Empirically verify and stress-test the claims, numbers, and mechanisms in `docs/plans/TOP_10_ROADMAP.md` at:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/docs/plans/TOP_10_ROADMAP.md

Empirical verification steps:
1. Validate baseline vs breakthrough metrics:
   - Check `CHAMPION.json` and run `uv run python main.py` to confirm EXP-020 status (+37.36 SOL CV, +6.10 SOL OOS).
   - Check `scratch/neighborhood_best.json` or `scratch/measured_policy.json` to confirm lift numbers.
2. Validate payoff math and break-even formulas:
   - Check `tools/eval/metric.py` and run `uv run python tools/eval/metric.py --selftest`. Verify that the formula $p^* = 1/(tp - 0.30)$ exactly yields 21.28% at tp=5 and 14.93% at tp=7.
3. Validate batch invariance:
   - Run `uv run python tools/checks/check_batch_invariance.py` to confirm the production policy is strictly batch-invariant.
4. Run test suite:
   - Run `uv run pytest -q`.
5. State your empirical verdict in `handoff.md`: `APPROVE` (empirically confirmed) or `REJECT` (discrepancy found), detailing your verification outputs.
Send your handoff message to the orchestrator (`9bef1b7b-f35b-4c74-9e78-5abb2623335f`) when complete.
