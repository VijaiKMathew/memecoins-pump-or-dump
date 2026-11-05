## 2026-11-01T03:11:18Z

You are a Worker on the teamwork team.
Your identity: teamwork_worker
Your working directory: /Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_worker_roadmap_1/

You MUST read ORIGINAL_REQUEST.md before starting work:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/ORIGINAL_REQUEST.md

MANDATORY INTEGRITY WARNING:
DO NOT CHEAT. All implementations must be genuine. DO NOT hardcode test results, create dummy/facade implementations, or circumvent the intended task. A teamwork_auditor will independently verify your work. Integrity violations WILL be detected and your work WILL be rejected.

FILE OWNERSHIP:
You have exclusive write ownership of:
/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/docs/plans/TOP_10_ROADMAP.md
Do NOT modify any other files in `docs/` or `src/`.

INPUT SURVEY EVIDENCE (Read these files thoroughly):
1. Benchmark & Gap Survey (Explorer 1):
   - `/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_explorer_survey_1/handoff.md`
   - `/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_explorer_survey_1/analysis.md`
2. 5-Basin Technical Investigation (Explorer 2):
   - `/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_explorer_survey_2/handoff.md`
   - `/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_explorer_survey_2/analysis.md`
3. Guardrails & Validation Infrastructure (Explorer 3):
   - `/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_explorer_survey_3/handoff.md`
   - `/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/.agents/teamwork/teamwork_explorer_survey_3/analysis.md`

TASK:
Produce the comprehensive, production-grade, authoritative execution roadmap saved to `docs/plans/TOP_10_ROADMAP.md`. It must achieve all Acceptance Criteria in ORIGINAL_REQUEST.md:
1. Executive Summary & Competitive Landscape:
   - Decouple Public Kaggle Sandbox (> +31.38 SOL Top 10 cutoff, 1-day slice) vs Official Bot League (> +11.44 SOL Top 10 cutoff, 32-day record, official 14-day post-freeze scoring of record). Document the field census (70.37% losing -2,464.50 SOL).
   - Baseline Floor EXP-018 (+26.06 SOL CV / +2.40 SOL OOS, fixed tp=5) vs Breakthrough Leap EXP-020 (+37.36 SOL CV / +6.10 SOL OOS, step-up tp=7 on a_sol >= 180, +11.30 lift on CV, +3.70 lift on OOS).
   - Quantified Gap Analysis across all 4 required dimensions:
     * PnL Gap: +5.98 SOL surplus over Kaggle Top 10, but a +7.37 SOL remaining drought gap under severe bear regimes.
     * Tail Ceiling: Continuation dynamics (54.7% to 7x, 63.0% to 10x), why fixed tp=5 forfeited alpha, and how conjunctive liquidity gating (a_sol >= 180) enables safe step-up.
     * Cold-Regime Drawdowns: Discrete causal 24h market activity gate (rec_r >= 0.04), anti-Sybil bundle gate (bundled_buys <= 2.0), and falsification of the -1.00 miss assumption (mean miss loss is -0.6755 SOL, lowering breakeven precision to 10.60% at tp=7).
     * Organic Runner Recall: 99.17% recall deficit of wallet reputation due to burner churn, contrasted with the 88.19% of runners showing late AMM acceleration and 61.17% curve inventory retention.
2. Comprehensive 5-Basin Technical Roadmap:
   - Detailed coverage of all 5 orthogonal basins:
     1. Basin 1 — `SYBIL_BUNDLE_GATE` (Anti-Sybil & Cross-Venue Inventory Retention)
     2. Basin 2 — `MULTI_BARRIER_STEPUP` (Regime-Gated Conjunctive Continuation & EVT Tail Step-Up)
     3. Basin 3 — `REGIME_ADAPTIVE` (Discrete Causal 24h Regime Gate + Late Order-Flow Acceleration)
     4. Basin 4 — `REPUTATION_BREADTH` (30-Day Full-Participant Roster + 1-Hop Burner Sybil Propagation)
     5. Basin 5 — `ORTHOGONAL_CONSENSUS` (Multi-Pillar Consensus + Miss-Recovery Critic + SCRC-I)
   - For EACH basin include: mathematical formulation & equations, core hypotheses, expected PnL lift, risk mitigations, and implementation phases.
3. Phased Implementation & Quantitative Promotion Gates:
   - Structure phased work packages with explicit pass/fail quantitative gates matching repository standards:
     * 37-fold walk-forward primary CV (> 0, ex_best1 >= 0, green_active >= 1/3, precision >= cold breakeven)
     * 21-fold disjoint earlier window replication (2026-08-30 to 09-19, > 0, ex_best1 >= 0, no sign flip)
     * Minimum architectural leap: Delta_CV >= +2.00 SOL over incumbent on identical frame
     * Batch invariance: 100% bit-for-bit invariant under token dropping
     * Competition invariants: 4-core CPU sandbox (< 1800s wall time), no internet/RPC access, zero future leakage.
