# Current State — memecoins-pump-or-dump

**Created:** 2026-10-29  
**Last updated:** 2026-10-29 (UTC)  
**Version:** 1.0  
**Competition:** [memecoins-pump-or-dump](https://www.kaggle.com/competitions/memecoins-pump-or-dump)  
**Metric:** sum of simulated PnL over 14 unseen daily windows (2026-12-01 → 2026-12-14)  
**Freeze:** 2026-11-30 23:59 UTC  
**Score of record:** the Telegram bot re-running our published notebook, not the Kaggle leaderboard.

This is the authoritative snapshot. If any other document disagrees with this one, this one wins
and the contradiction must be recorded in `EXPERIMENTS.md`.

---

## 1. Where we are

| item | state |
|---|---|
| Champion | `rep_buyer_plus_best_top0.2pct_tp5` (EXP-011) |
| Champion artifact | `notebooks/published/reputation_policy_cascade.ipynb` |
| Published kernel | `vijaikm/memecoins-early-buyer-reputation-policy` (**v4**, runs in 50s in the Kaggle CPU image, output byte-identical to local) |
| Champion evidence | Under the bot's own 30-day tape window (EXP-014): **+23.86** over 37 embargoed folds, **+30.16** on 21 disjoint earlier folds, **22.9% precision** against a 21.3% cold-day break-even, ex-best-1-day +10.60 / +16.90. With the full local history: +26.56 / +32.86, 23.6% precision |
| Last Kaggle submission | ref `57763301`, 2026-10-28 window, **0.00** (the policy took 0 of 320 tokens) |
| `/link` handshake | already done — ref `57759508`, description `5767115` (COMPLETE) |
| Kaggle team | `zoro-in-action` (`vijaikm`) |
| Harness | 74 tests green; metric, submission, pitfalls and batch-invariance gates green; promotion gate enforced in CI-style use |
| Repository | single branch `main`, all worktrees merged, working tree clean |

### The policy in one line
Buy a token at `tp = 5` when the wallets that bought it early have a track record of reaching 5x on
their own earlier tokens, and only when that score is in the top 0.2% of the 30-day training window.

```
score(token) = rep_buyer_rate5 + 0.2 * rep_best_buyer_rate5
threshold    = 99.8th percentile of score over the 30-day training window
decision     = tp = 5 where score >= threshold, else 0
```

---

## 2. What the evidence says (and what it does not)

**Established.**

- The single strongest feature is early-buyer wallet reputation. Its top 1% reaches **16.0% at 5x**
  and **7.5% at 10x** against base rates of 4.98% and 1.37%.
- The 87-feature GBDT blend is **worse** in the tail than that one feature (13.8% vs 16.0% at 5x):
  logloss optimisation does not care about the extreme tail a selection policy lives in.
- At `tp = 5` a trade needs **21.3% precision** to break even on a cold day (misses floored at
  -1.0) or 17.35% when misses average -0.78. The champion reaches 23.6%.
- Only the **0.2% depth** clears the precision bar across threshold windows. At 0.5% the precision
  is 17.8% and no exclusion filter rescues it.
- The policy **dominates the all-zero fallback**: on the last 12 folds it took nothing and scored
  exactly 0.00, never worse, while over the full history it made +26.6 / +32.9.

**Not established — do not claim it.**

- The edge is *not* significant in the statistical sense: 15-18 hits across 37 folds. It is
  consistent across windows and survives out-of-sample replication, but the confidence interval
  still touches the break-even line.
- The bonus weight 0.1 scored higher (+31.26) than the shipped 0.2 (+26.56). The peak was
  selected on the same folds and is upward-biased; 0.2 was chosen because it survives more
  hyperparameter perturbations (6/10 vs 4/10) and no configuration of it collapses.
- Nothing has been validated at the `tp in {5, 7, 10}` multi-barrier level.

---

## 3. Roadblocks (ranked by how much they cost)

### R1 — Live dormancy (the binding one)
The policy has taken **0 tokens on six consecutive visible days** (2026-10-23 → 10-28). The cause
is not threshold drift: shorter threshold windows (5/10/15/20d) are dormant on 11-12 of the last 12
folds too, and the reputation signal still hits **25.0% precision** at its best depth in the
current regime. Today's tokens are genuinely *less reputable* than the last ten days' best, so
declining them is correct behaviour — but if the regime does not recover before 1 December, the
bot scores **0.00 on all fourteen scored days** and the ranking is decided by the other teams.
*Exit criterion:* a second, independent score that still separates in the current regime, or
evidence that the reputation distribution is recovering.

### R2 — Single barrier caps the upside
`tp = 5` pays +3.70 per hit. Leaders posting 60-199 PnL catch 7x-10x sustained barriers with
>15% precision. A per-token level choice needs P(reach 7 | reach 5) > 69% to step up; the empirical
continuation in the top decile is ~47-50%, so the gate must refuse most step-ups.
*Exit criterion:* a continuation model fitted on the resolved subpopulation, validated
out-of-sample.

### R3 — Burner / sybil cabal blindness
The top-k buyer lists miss fresh burner wallets funded by a common deployer or co-buying in
bundles. The deployer head (`rep_creator_rate5`) currently has **no lift** in the tail; the
research claim (6.72% vs 4.73% for deployers with a prior 5x win) is not reproduced by the
feature as built.
*Exit criterion:* a creator-level head that separates in the live regime, not only in-sample.

### R4 — Miss-side dominates the loss
For a token that misses, `final_x` is usually ~0.05, so the -1.0 floor binds. Predicting "this one
bleeds to 0.4 instead of 0" is worth more than another point of hit rate. The miss-recovery
regressor exists (`wf_ev2.py`) but the EV policy built on it measured negative.
*Exit criterion:* a miss-recovery model whose calibration survives the shrinkage test.

### R7 — Measurement must match the bot's window
The local tape is 69 days; the bot sees 30. A measurement meant to predict bot behaviour must use
the 30-day roster history (`--source fresh30`), or it will overstate the policy. Handled in EXP-014
and in the shipped notebook.

### R5 — Operational: the data rotates daily
`test.csv` moved from 454 rows (10-26) to 427 (10-27) to **320 (10-28)** inside one working
session; a stale file returns `SubmissionStatus.ERROR`. Always refresh the five small CSVs and
the new day's two parquets before building a submission.
*Exit criterion:* a scripted daily refresh (the other session's `tools/ops/daily_automation.py`
exists) wired to the submission step.

### R6 — Elite bandwidth is still required
The `/link` handshake needs one Kaggle submission with the bot's code as the description, and the
notebook must reach the bot before the freeze. **Owner: the human account holder.**

---

## 4. Next steps

**Immediate (before the freeze, owner = account holder)**

1. Upload `notebooks/published/reputation_policy_cascade.ipynb` to
   [@pumpfun_competition_bot](https://t.me/pumpfun_competition_bot) and send `/link`.
2. Make the `/link` submission (one submission, the bot's code as the description).
3. Pin the version with `/use vN` once the trial run returns.

**Research, in priority order**

4. **A second score for the current regime** (R1). Screen every feature for precision on the
   *last 20 folds only*; anything that clears 21.3% at tp=5 in the current regime is a candidate to
   combine with the reputation score. The screening harness is `tools/eval/wf_repcut.py --score`.
5. **Continuation-gated multi-barrier** (R2): fit P(reach L | reach 5) on the resolved
   subpopulation, step up only above the 69% gate, and validate on the disjoint window.
6. **Creator-level head** (R3): rebuild the deployer track record so it actually separates, then
   re-run the full-feature scan.
7. **Miss-recovery calibration** (R4): check the shrinkage weight on a held-out slice; only use it
   if the calibrated EV beats the fixed tp=5 rule out-of-sample.

**Engineering hygiene (keep doing)**

8. Re-run `tools/checks/promotion_gate.py` on every candidate — a positive walk-forward number
   alone is not a promotion.
9. Re-run the whole 37-fold + OOS suite after any feature change; a one-day window shift moved a
   config by 25 PnL points.
10. Refresh the data before every submission and notebook run (R5).

---

## 5. How to reproduce the champion numbers

```bash
uv run python tools/datasets/download_all.py            # refresh the tape (all 145 files)
uv run python tools/eval/wf_repcut.py --source fresh --score \
    "rep_buyer_rate5 + 0.2 * rep_best_buyer_rate5" --fold-range=-37:   # 37-fold total
uv run python tools/eval/wf_repcut.py --source fresh --score \
    "rep_buyer_rate5 + 0.2 * rep_best_buyer_rate5" --fold-range=-16:   # recent window
uv run python tools/checks/promotion_gate.py \
    --results scratch/wf_repcut_combined_agg.csv --oos scratch/wf_repcut_oos_full_agg.csv
uv run python notebooks/kernels/reputation_policy.py    # writes submission.csv for the live window
```

---

## 6. Document map

| Document | Read it for |
|---|---|
| `AGENTS.md` | binding rules, failure log, learned rules |
| `status/EXPERIMENTS.md` | append-only experiment ledger (EXP-000 … EXP-012) |
| `status/FAILURE_ATLAS.md` | failure modes F-01 … F-22 with counters |
| `status/TRACKER.md` | leaderboard watch and champion progression |
| `status/SUBMISSIONS.md` | every submission ref, score and disposition |
| `status/TOP_50_ROADBLOCKS.md` | the organisers'-session roadblock analysis and closure matrix |
| `status/PROJECT_STATUS_REPORT.md` | milestone-by-milestone progress |
| `status/TRIAL_REGISTRY.md` | append-only trial log with multiple-comparison reporting |
| `status/NEXT_STEPS.md` | rolling action list |
| `plans/TOP_50_LEADERBOARD_PLAN.md` | execution plan and promotion gates |
| `plans/TOP_10_LEADERBOARD_RUNBOOK.md` | the runbook for the next push |
| `specs/agent_specs/` | the four frontier prompts and their audit findings |
