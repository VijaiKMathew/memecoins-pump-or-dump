# Original User Request

## Initial Request — 2026-10-31T19:20:00Z

Analyze the competitive landscape and current gaps for the Memecoins Pump or Dump Kaggle competition, and produce a comprehensive, actionable execution roadmap saved to `docs/plans/TOP_10_ROADMAP.md` to achieve a Top 10 leaderboard finish (> +31.38 SOL Kaggle / > +11.44 SOL on the 14-day bot league).

Integrity mode: development

## Verification Resources
- `AGENTS.md`: Authoritative competition rules, evaluation rules, local commands, and failure log.
- `docs/status/CURRENT_STATE.md`: Current champion benchmarks, active roadblocks, and historical experiments.
- `tools/checks/promotion_gate.py` and `tools/checks/two_window_gate.py`: Canonical promotion and multi-window replication gates.
- `configs/competition.json`: Competition sandbox invariants (CPU-only, memory, runtime limits).

## Requirements

### R1. Competitive Benchmark and Gap Analysis
Analyze the current champion (`EXP-020 Multi-Barrier Step-Up Leap`, +37.36 SOL on 37-fold walk-forward CV, +6.10 SOL on 21-fold disjoint earlier window OOS) against the Top 10 target thresholds (> +31.38 SOL Kaggle / > +11.44 SOL on the 14-day bot league). Quantify the remaining PnL gap, tail ceiling limitations, cold-regime drawdowns, and organic runner recall deficits.

### R2. Comprehensive 5-Basin Breakthrough Roadmap
Develop an actionable execution roadmap saved to `docs/plans/TOP_10_ROADMAP.md` structured across all 5 orthogonal basins:
1. Anti-Sybil bundle gate & cross-venue inventory retention
2. Multi-barrier step-up & EVT tail continuation
3. Discrete causal 24h regime gating & late order-flow acceleration
4. 30-day participant breadth & burner wallet reputation propagation
5. Multi-pillar orthogonal consensus & miss-recovery criticism
For each basin, define the mathematical mechanism, core hypotheses, expected PnL lift, risk mitigations, and prioritized implementation phases.

### R3. Quantitative Promotion Gates and Competition Guardrails
Incorporate explicit, objective promotion gates matching repository standards into each roadmap phase (embargoed walk-forward CV, disjoint earlier-window replication, max drawdown limits, and precision vs. breakeven). Ensure all proposed initiatives strictly satisfy competition invariants: 4-core CPU runtime budget (< 1h), no internet access, no test lookahead, and strictly one-token-one-decision causal evaluation.

## Acceptance Criteria

### Roadmap Deliverable Structure
- [ ] The file `docs/plans/TOP_10_ROADMAP.md` exists and contains detailed sections for all 5 orthogonal basins.
- [ ] The roadmap documents the baseline metrics of the current champion (`EXP-020`) and details the gap to Top 10 (> +31.38 SOL Kaggle / > +11.44 SOL 14-day bot league).
- [ ] Each basin includes explicit hypotheses, architectural mechanisms, and expected CV / OOS impact.
- [ ] Phased work packages include quantitative verification gates: positive walk-forward CV sum PnL, disjoint earlier-window replication (`2026-08-30 → 09-19`), ex-best-day robustness (`>= 0`), and batch invariance.
- [ ] Every proposed initiative explicitly respects competition constraints: pure CPU execution within the runtime limit, no external API/RPC calls, and zero future leakage.
