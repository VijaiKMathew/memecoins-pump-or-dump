# Orchestrator Dispatch Log

## 2026-11-07T18:17:23Z
Substantially improve the model score to achieve silver medal tier performance in the Memecoins Pump or Dump competition.

Integrity mode: development

## Requirements

### R1. Comprehensive Feature and Policy Optimization
Explore candidate improvements across both feature engineering and decision policy to substantially increase model performance toward reaching the silver medal tier.

### R2. Competition Invariants and Operational Constraints
Comply strictly with competition sandbox invariants: pure CPU execution within the runtime budget, offline execution with no external lookups or API calls, and strict causal evaluation without future lookahead.

## Acceptance Criteria

### Two-Window Walk-Forward Validation
- [ ] Candidate model achieves positive sum PnL and outperforms the current champion on the primary 37-fold walk-forward validation window.
- [ ] Candidate model achieves positive sum PnL on the disjoint 21-fold historical validation window (`two_window_gate.py` passes).
- [ ] Ex-best-day PnL is non-negative (`>= 0`) across evaluation windows to ensure robustness against single-day outliers.

### Submission Verification
- [ ] Generated submission file passes formatting, schema, pitfall, and batch invariance checks (`check_submission.py`, `check_pitfalls.py`, and `check_batch_invariance.py`).

Working directory: .agents/teamwork/orchestrator/
Original request file: .agents/teamwork/ORIGINAL_REQUEST.md
Project root: /Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump


## 2026-11-08T17:18:25Z
Iteratively implement and evaluate ideas to improve the walk-forward validation PnL in the memecoins-pump-or-dump repository, updating the champion pipeline when improvements are verified and maintaining an experiment log.

Working directory: /Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump
Integrity mode: development

## Requirements

### R1. Candidate Idea Implementation and Logging
Iteratively implement and evaluate candidate ideas aimed at improving the walk-forward validation score. Maintain an experiment log tracking each tested idea, its rationale, and its quantitative results.

### R2. Champion Pipeline Updates
When a candidate idea demonstrates verified score improvement over the current baseline, update the repository's champion policy and associated artifacts while adhering to repository constraints.

### R3. Walk-Forward Verification and Gate Compliance
Evaluate candidate modifications using the repository's embargoed walk-forward evaluation framework and verify that any promoted champion passes the repository's verification and promotion gates.

## Acceptance Criteria

### Performance and Validation
- [ ] Tested candidate iterations are recorded in an experiment log with hypotheses, configurations, and evaluation metrics.
- [ ] Any promoted policy achieves a positive score improvement on the repository's embargoed walk-forward evaluation over the existing champion baseline.
- [ ] Any updated champion policy successfully passes tools/checks/check_submission.py, tools/checks/check_pitfalls.py, tools/checks/check_batch_invariance.py, and tools/checks/two_window_gate.py.
