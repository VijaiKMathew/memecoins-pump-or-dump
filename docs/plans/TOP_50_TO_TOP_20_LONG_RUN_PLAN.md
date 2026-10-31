# Top 50 → Top 20 → Top 10 (Gold Medal): Metrics, Roadblocks, and Global Optima Execution Plan (Revision 5.0)

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` (recommended) or `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reach the official bot-league Top 20 (`> +3.40 SOL`) and Top 10 / Gold Medal (`> +11.44 SOL` 14d Bot League / `> +31.38 SOL` Kaggle LB) by escaping the `EXP-018` local optimum (`+26.06` CV / `+2.40` disjoint) across the 5 non-collapsing Global Optima basins ([`TASK_08`](../specs/agent_specs/TASK_08_GLOBAL_OPTIMA_MULTI_PILLAR_BREAKTHROUGH.md)).

**Architecture:** Three layers. First, a trustworthy measurement layer (30-day bot frame, disjoint window, daily dormancy telemetry). Second, a 5-basin Global Optima alpha layer anchored on `EXP-018` (`min_mkt_hit5_24h = 0.04`, `max_bundled_buys = 2.0`): (1) `SYBIL_BUNDLE_GATE` (`curve_inventory_exit_share <= 0.25` + deployer rug veto), (2) `MULTI_BARRIER_STEPUP` (calibrated `tp = 7 / 10` continuation at $P(7\mid 5) \ge 0.69$), (3) `REGIME_ADAPTIVE` (late AMM flow acceleration on active regimes), (4) `REPUTATION_BREADTH` (1-hop burner co-buy propagation + PPMI SVD cabal), and (5) `ORTHOGONAL_CONSENSUS` (S6E10 multi-pillar consensus + miss-recovery gate). Third, a promotion layer that refuses any candidate failing the current, prior, and disjoint windows.

**Tech Stack:** Python 3 via `uv`, Polars, pandas, NumPy, scikit-learn/LightGBM where already present, the repo's `qaggle` package, Kaggle CPU image, Telegram `@pumpfun_competition_bot`.

## Global Constraints

- The score of record is the bot re-running the published notebook on the 14 unseen days `2026-12-01 → 2026-12-14`, not the Kaggle public leaderboard.
- Freeze: `2026-11-30 23:59 UTC`. No feature-family changes after `2026-11-20`.
- One token, one decision. No per-day take cap, no test-day quantile, no test-day rank, no test-fitted scaling.
- Thresholds must come from a trailing training window with the 2-hour day-boundary embargo.
- CPU only, 4 cores / 31 GB. Kernel target `< 15 min`; hard bot budget `< 1 h`; Kaggle CPU budget `< 4 h`.
- Every candidate must be measured on the same three windows: current 37 folds, prior 37 folds, disjoint 21 folds (`2026-08-31 → 2026-09-20`).
- Every experiment is registered in `docs/status/trials.jsonl`; unregistered trials do not count as evidence.
- Data rotates daily: refresh the five small CSVs and the new day's two parquets before every submission or notebook run.
- Never promote on a single-window win. `two_window_gate.py`, `promotion_gate.py`, and `check_batch_invariance.py` are mandatory.

---

## 0. One-Page Decision

**Where we are (measured 2026-10-31, Revision 5.0):**

| Item | Value |
|---|---|
| Official bot-league model | `rep_buyer_regime_bundle_gated_tp5` (`EXP-018`, pinned **v5**: score = `rep_buyer_rate5 + 0.22 * rep_best_buyer_rate5`, `q=0.998`, `tp=5`, `rec_r >= 0.04`, `bundled_buys_count <= 2.0`) |
| Current 37 folds | **+26.06 PnL**, 49 takes / 12 hits, **24.49% precision** (bar 21.28%), worst day **−2.00 PnL** (halved drawdown) |
| Prior 37 folds | **+30.96 PnL**, 77 / 19, 24.68%, ex-best-1 +15.00 |
| Disjoint 21 folds | **+2.40 PnL**, 7 takes / 2 hits, **28.57% precision**, worst day **−1.00 PnL** (flips the −22.79 to −31.29 failure) |
| Global Leap Harness (`EXP-019`) | De-collapsed all 5 `AlphaArm` structural kicks (`F-29` fix) on top of `EXP-018` (`min_mkt_hit5_24h = 0.04`) |
| Last 20 visible days | Telemetry tracked via `tools/ops/dormancy_monitor.py` |
| Public Kaggle LB | +2.70, rank 131 / 287 (top 50 = +11.40, top 20 = +23.24, top 10 = +31.38) |
| Official bot league, 32-day cumulative | Top 50 = −1.79, Top 20 = +3.40, Top 10 = +11.44 |

**The strategic progression:** The two-window dilemma was resolved by `EXP-018` (causal regime gate + anti-Sybil bundle gate), flipping the disjoint window positive (`+2.40 SOL`) and cutting drawdown down to `−2.00 SOL` max. Furthermore, `EXP-019` fixed the 5-arm harness collapse (`F-29`) in `src/qaggle/policy.py` and `src/qaggle/harness/global_leap.py`.
The path to **Gold Medal / Top 10 (> +31.38 PnL Kaggle / > +11.44 SOL Bot League)** is no longer local parameter tweaks, but executing the 5 non-collapsing Global Optima basins (`TASK_08`):
1. **Basin 4 (`REPUTATION_BREADTH`):** 1-hop burner wallet Sybil propagation (`propagate_burner_reputation`) + PPMI SVD (`cabal_score_max`) + `0.015 * rep_known_share`.
2. **Basin 3 (`REGIME_ADAPTIVE`):** Discrete `min_mkt_hit5_24h = 0.04` floor paired with late-minute AMM order-flow acceleration (`a_late_buy_share >= 0.35`).
3. **Basin 2 (`MULTI_BARRIER_STEPUP`):** Multi-barrier continuation step-up (`tp=7` and `tp=10`) conditioned on high AMM pool reserves (`a_sol >= 180`) and $P(7 \mid 5) \ge 0.69$.
4. **Basin 1 (`SYBIL_BUNDLE_GATE`):** Cross-venue curve exit (`curve_inventory_exit_share <= 0.25`) and negative creator anti-rug veto (`creator_rug_rate_shrunk <= 0.55`).
5. **Basin 5 (`ORTHOGONAL_CONSENSUS`):** S6E10 multi-pillar consensus + conditional miss-recovery gate ($\mathbb{E}[\text{loss}\mid\text{miss}] > -0.75$).

**Recommended target:** official bot-league **Top 20** (`+3.0 to +5.0 PnL` over 14d) as the immediate milestone, and **Top 10 / Gold Medal** (`+6.5 to +11.5+ PnL` over 14d; `> +35.0 SOL` over 37f CV and `>= +4.0 SOL` over 21f disjoint OOS) as the Global Optima breakthrough target.

---

## 1. Leaderboard Arithmetic: What Score Is Actually Needed

Two different boards must never be mixed:

| Board | What it measures | Top 50 | Top 20 | Top 10 |
|---|---|---:|---:|---:|
| Kaggle public LB | One rotating visible day, sandbox only | **+11.40** | **+23.24** | **+31.38** |
| Official bot league (32 days cumulative) | The score of record, re-run by the bot | **−1.79** | **+3.40** | **+11.44** |
| Approx. 14-day equivalent (bot) | Linear scale of the 32-day cutoffs | **≈ 0** | **≈ +1.5** | **≈ +5.0** |

The 14-day equivalent is approximate because the final 14 days may be hotter or colder than the
32-day sample. Use **+3 to +5** as the Top-20 operating target and **+6 to +11** as the Top-10
stretch target. The gap between Top 50 and Top 20 is small in absolute PnL; the gap between Top 20
and Top 10 is not.

### 1.1 PnL per trade

For a take at level `L`, a hit pays `L − 1.30` and a typical miss pays `−1.00`. With `h` hits and
`n` takes:

```
PnL = h * (L - 1.30) - (n - h) = h * (L - 0.30) - n
```

Break-even precision by level:

| Level | Hit payoff | Break-even precision |
|---|---:|---:|
| `tp=5` | +3.70 | **21.28%** |
| `tp=7` | +5.70 | **14.93%** |
| `tp=10` | +8.70 | **10.31%** |
| `tp=15` | +13.70 | **6.80%** |

### 1.2 Hits required for the public Kaggle targets

These are raw arithmetic, before the sustained-max trim of the top `max(1%, 1)` trades.

| Target | Takes | `tp=5` hits (precision) | `tp=7` hits (precision) | `tp=10` hits (precision) |
|---|---:|---:|---:|---:|
| Top 50 (+11.40) | 20 | 7 (35%) | 5 (25%) | 4 (20%) |
| Top 50 (+11.40) | 30 | 9 (30%) | 7 (23%) | 5 (17%) |
| Top 50 (+11.40) | 50 | 14 (28%) | 10 (20%) | 7 (14%) |
| Top 20 (+23.24) | 20 | 10 (50%) | 7 (35%) | 5 (25%) |
| Top 20 (+23.24) | 30 | 12 (40%) | 8 (27%) | 6 (20%) |
| Top 20 (+23.24) | 50 | 16 (32%) | 11 (22%) | 8 (16%) |
| Top 10 (+31.38) | 30 | 14 (47%) | 9 (30%) | 7 (23%) |
| Top 10 (+31.38) | 50 | 18 (36%) | 12 (24%) | 9 (18%) |

**Interpretation:** at `tp=5`, Top 20 needs 30–50 takes at 32–40% precision, or 20 takes at 50%.
At `tp=7`, Top 20 needs 30–50 takes at 22–27%. At `tp=10`, it needs 30–50 takes at 16–20%. The
current champion has 23.3% precision on the current window but only 12.9% on the disjoint window.
Precision, not take volume, is the binding constraint.

### 1.3 Hits required for the official 14-day bot targets

Assume the same per-trade payoff.

| Target | Takes | `tp=5` hits | `tp=7` hits | `tp=10` hits |
|---|---:|---:|---:|---:|
| Top 50 (≈0) | 10 | 3 | 2 | 2 |
| Top 20 (+3.40) | 10 | 3 | 2 | 2 |
| Top 20 (+5.00) | 10 | 4 | 2 | 2 |
| Top 10 (+11.44) | 10 | 5 | 4 | 3 |
| Top 10 (+11.44) | 20 | 7 | 5 | 4 |
| Top 10 (+11.44) | 30 | 9 | 7 | 5 |

**This is the most useful number in the document:** Top 20 does not require a miracle. It requires
roughly **three to four hits over 14 days** at `tp=5`, with no catastrophic miss cluster. The
champion's last 14 days produced **4 takes, 1 hit, +0.70**. The shortest path is to convert two or
three dormant days into one or two high-quality takes without lowering the precision bar.

---

## 2. Metrics to Fix, in Priority Order

Do not optimize AUC, log-loss, accuracy, or F1. They are not the objective and a previous 87-feature
GBDT with better log-loss was worse in the 5x tail (13.8% vs 16.0%). Optimize the following.

| # | Metric | Current | Target | Why it matters | How to measure |
|---|---|---|---:|---|---|
| M1 | **14-day bot sum PnL** | +0.70 last 14d | **≥ +3.0** (Top 20), ≥ +6.0 (Top 10) | The actual prize metric | `wf_repcut --fold-range=-14:` + paper ledger |
| M2 | **Active-day rate** | 5 / 20 = 25% | **≥ 50%** | Dormancy caps the number of hits | `dormancy_monitor.py --days 20` |
| M3 | **Score headroom** (`max_score / threshold`) | median 0.80; 12 straight days < 1.0 | **≥ 0.95 on ≥ 50% of days** | A policy that never gets near the threshold cannot trade | `scratch/dormancy_monitor_*.csv` |
| M4 | **Precision vs break-even** | 23.3% current / 12.9% disjoint | **≥ 28% on all three windows** | The only thing that makes `tp=5` pay | `wf_repcut` agg `prec` column |
| M5 | **Hits per 14 days** | 1 (last 14d) | **≥ 4** (Top 20), ≥ 6 (Top 10) | The numerator of PnL | `wf_repcut` rows, 14-day slice |
| M6 | **Takes per day** | 1.97 current / 0 last 6d | **0.5–2.0**, never > 10 | League data: > 10/day is monotonically negative | `wf_repcut` agg `takes_day` |
| M7 | **PnL per take** | +0.35 current / −0.37 disjoint | **≥ +0.50 on all three windows** | Converts precision into bankroll | `agg["pnl_per_take"]` |
| M8 | **Ex-best-1-day PnL** | +9.60 current / −28.19 disjoint | **≥ +3.0 on all three** | Prevents one lucky day from carrying the result | `agg["ex_best1"]` |
| M9 | **Worst single day** | −4.30 current / −8.85 disjoint | **≥ −3.0** | A single −8 day erases two Top-20 weeks | `agg["worst"]` |
| M10 | **Miss severity / floor occupancy** | not yet tracked | **< 75% of misses at −1.00**; mean miss ≥ −0.85 | Misses, not hits, dominate the loss | `wf_repcut` rows + `final_x` distribution |
| M11 | **Payoff mix** | 100% `tp=5` | **60–70% tp5, 20–30% tp7, 10% tp10+** | Raises payoff per hit without lowering precision | policy `tp` distribution |
| M12 | **Cross-window sign consistency** | FAIL (`−22.79`) | **positive on current, prior, disjoint** | The only defense against regime overfit | `two_window_gate.py` |
| M13 | **PBO (probability of backtest overfit)** | 0.686 previously | **< 0.20** | Separates edge from selection noise | `validation.py` |
| M14 | **Seed spread** | ~13 PnL points across seeds | **≥ 8/10 seeds positive** | A config that flips sign across seeds is not an edge | `validation.py --seeds 10` |
| M15 | **Kernel runtime** | 50 s | **< 15 min**, hard cap < 1 h | A timeout contributes 0 for the day | `check_kernel_readiness.py` |
| M16 | **Submission validity** | stale-row errors occurred | **0 invalid submissions** | One invalid day is a zero day | `check_submission.py` + freshness check |

### 2.1 What each metric tells you

- **M2/M3 are the leading indicators.** If `max_score / threshold` stays below 0.9 for a week, no
  amount of threshold tuning helps. The score distribution has moved and a second signal is needed.
- **M4 is the gate.** At `tp=5`, anything below 21.28% is structurally negative on a cold day. The
  current 23.29% has almost no buffer. Aim for 28%+ so a colder regime does not flip the sign.
- **M5 is the score.** Top 20 is three to four hits in 14 days. Concentrate on converting dormant
  days into one clean take, not on taking more tokens every day.
- **M7/M8/M9 are the risk controls.** A +25 backtest with a −8.85 worst day and −28.19 ex-best is a
  fragile backtest. A +12 backtest with worst day −2 and ex-best +5 is a deployable policy.
- **M12 is non-negotiable.** The champion fails it today. Until a candidate passes all three
  windows, it is a research result, not a champion.

### 2.2 Metrics not to focus on

| Metric | Why not |
|---|---|
| AUC / ROC | Measures ranking across all tokens; the policy lives in the top 0.2% tail |
| Log-loss / Brier alone | Calibration is useful, but tail precision is what pays |
| Accuracy / F1 | The classes are wildly imbalanced and `tp=0` is a valid skip |
| Public Kaggle rank | One visible day, rotated daily, not the final score |
| Number of features | The best signal is still one reputation feature |
| Total takes | More takes below break-even increase losses |

---

## 3. Roadblocks Mapped to Metrics

| ID | Roadblock | Metrics hurt | Evidence (2026-10-30) | Root cause | Fix | Exit criterion |
|---|---|---|---|---|---|---|
| **R1** | Live dormancy / regime dependence | M2, M3, M5, M6, M1 | 5 active days / 20; median headroom 0.80; 12 consecutive dormant days; last 14d +0.70 on 4 takes | The absolute 99.8th-percentile cut is calibrated to a hotter reputation regime; today's top token is below yesterday's threshold | Add a second, orthogonal score that still separates in the cold regime; use a causal regime-conditioned threshold only if it survives the disjoint window | ≥ 5 takes over the last 20 folds at ≥ 21.3% precision **and** positive on disjoint 21 folds |
| **R2** | Single-barrier payoff ceiling | M7, M5, M11 | Current 37f `tp=15` = +67.49 (7 hits, 9.59%, ex-best +11.57) but disjoint `tp=15` = −30.99 (2 hits, 3.23%) | High-`tp` wins are concentrated in the current window; unconditional step-up is a lottery | Fit `P(reach 7 \| reach 5)` and `P(reach 10 \| reach 5)` on the resolved subpopulation; step up only above the 69% continuation gate | Step-up cohort positive on current, prior, and disjoint; step-up precision ≥ 14.93% at `tp=7`; no worse worst-day |
| **R3** | Burner / sybil cabal blindness | M4, M10, M9 | `rep_creator_rate5` has no tail lift; top-8 buyer lists miss fresh burner wallets; bundle > 2 cohort is negative | Roster only sees the first AMM buyers; deployer graph is not wired into the 30-day build | Full-breadth entry-minute participants + 1-hop burner propagation + `bundled_buys_count <= 2` risk gate | Precision lift on the disjoint window, not only the cache; worst day improves toward −2.0 |
| **R4** | Miss-side loss floor | M10, M9, M7 | Most misses end near `final_x ≈ 0.05`, so the −1.00 floor binds | The model optimizes hit probability, not the conditional miss payoff | Fit a miss-recovery regressor; gate entries by `E[max(final_x − 1.3, −1) \| miss] > −0.75` | Mean miss ≥ −0.85 and PnL/take improves on all three windows |
| **R5** | Non-stationarity / disjoint-window failure | M12, M8, M9 | Current +25.56, prior +30.96, disjoint −22.79 | Unknown: regime, roster coverage, or a genuine non-stationary edge | **Diagnose before adding alpha:** day-by-day PnL attribution, roster `rep_known_share` drift, base-rate drift, score-distribution KS | Written attribution; if a bug, fix and re-run; if regime, require regime conditioning; no promotion until disjoint ≥ 0 |
| **R6** | Frame / provenance mismatch | M12, M4 | `fresh30` now reads the correct file, but the builder is not committed as a reproducible CLI | Measurement can silently use the 69-day cache | Commit `tools/datasets/build_rep_frames.py`; record SHA-256 of both frames; print the path on every run | One command regenerates both frames deterministically; hash recorded in the run manifest |
| **R7** | Daily data rotation | M16 | `test.csv` moved 454 → 427 → 320 rows in one session | Stale CSVs return `SubmissionStatus.ERROR` | `daily_automation.py` + `check_data_freshness()` before every run; record row count | Zero stale submissions; row count matches `sample_submission.csv` |
| **R8** | Multiple-testing / overfitting | M13, M14 | PBO 0.686 previously; many unregistered trials | Selecting the best of many configs inflates the winner | Register every trial; require PBO < 0.20, 10 seeds, deflated check | Gate passes, not just a high single total |
| **R9** | Deployment / runtime | M15, M16 | v4 runs in 50 s and is pinned; `/link` complete | Mostly closed; a kernel change can still break determinism or runtime | Three clean-room runs; batch invariance; feature invariance; pinned version | Three identical decisions, runtime < 15 min, zero pitfalls |
| **R10** | Objective confusion | All | Public LB rank 1 = +199; bot league top 10 = +11.44 | The public board rewards one-day variance; the final is a 14-day sum | Use public LB only for smoke tests; select on walk-forward distribution and lower bound | No decision made from a single Kaggle day |

### 3.1 The binding order

1. **R5** — explain the disjoint failure before trusting any total.
2. **R1** — break dormancy with a second score, or the bot scores near zero.
3. **R2** — raise payoff per hit with a validated continuation head.
4. **R3/R4** — improve tail precision and reduce miss severity.
5. **R6–R9** — keep the evidence valid and the deployment alive.

Do not work on R2 before R1: a multi-barrier policy that never takes a token has no upside.

---

## 4. The Strategy That Reaches Top 20

### 4.1 Defensive floor

The official Top-50 line is currently **−1.79** over 32 days. An all-zero policy is approximately
Top 50 already. Therefore:

- Never ship a policy with a negative worst day worse than −3 unless it has a clearly positive
  disjoint window.
- Keep the all-zero fallback wrapper in the kernel (`try/except → tp=0`).
- A policy that trades 4 times in 14 days and hits 2 is better than a policy that trades 40 times
  at 15% precision.

### 4.2 Alpha priority

| Priority | Lever | Expected 14-day lift | Cost | Risk |
|---|---|---:|---|---|
| 1 | Break dormancy with a second score | +2 to +6 | 1 week | Lowering precision below break-even |
| 2 | Validated `tp=7` / `tp=10` step-up | +3 to +10 | 1 week | High-`tp` lottery; concentrated wins |
| 3 | Miss-recovery gate | +2 to +4 | 3–4 days | Overfitting the miss model |
| 4 | Full-breadth reputation + burner propagation | +2 to +5 | 1 week | Roster runtime and coverage bugs |
| 5 | Bundle / sybil exclusion | +1 to +2, worst-day −4.3 → −2.0 | 2 days | Fewer takes |
| 6 | Creator/deployer head | +1 to +4 | 1 week | 82% of mints have no creator history |
| 7 | Consensus of orthogonal scores | +2 to +5 | 3 days | Correlated pillars, false diversification |

### 4.3 Target portfolio

A realistic Top-20 policy looks like this over 14 scored days:

- **8–14 takes**, 0.6–1.0 per day, not 20–30.
- **4–5 hits**, realized precision 35–45%.
- **`tp` mix:** 6–8 at `tp=5`, 2–3 at `tp=7`, 1 at `tp=10`.
- **Sum PnL:** +5 to +8, worst day ≥ −2, ex-best-1 ≥ +2.
- **Active on 7–10 of 14 days**, with no run of more than 3 dormant days.

That is a modest, defensible policy. It does not need the +199 public-LB lottery.

---

## 5. Long-Run Campaign Design

The purpose of a long run is not to "let the model run longer." It is to execute a pre-registered
queue of experiments with checkpointing, stop rules, and a clean evidence trail.

### 5.1 Run unit

Every run writes to a unique directory:

```
scratch/runs/<UTC timestamp>/
  manifest.json          # git commit, config, windows, seeds, data hashes
  data_sha256.txt        # hashes of every input frame
  current_agg.csv        # 37-fold current window
  prior_agg.csv          # 37-fold prior window
  disjoint_agg.csv       # 21-fold disjoint window
  dormancy.csv           # last 20 days, headroom + takes
  scan.csv               # regime feature scan
  harness.json           # global-leap output
  neighborhood.json      # neighborhood-search output
  gate.txt               # two_window_gate + promotion_gate output
  run.jsonl              # append-only telemetry
```

### 5.2 Run cycle (one unit of work)

Each cycle is 45–90 minutes and ends with a decision:

1. Verify data freshness and hashes.
2. Run the baseline champion on current/prior/disjoint.
3. Run one experiment from the pre-registered queue.
4. Run `two_window_gate` and `promotion_gate`.
5. Append one line to `run.jsonl` and `trials.jsonl`.
6. Decide: keep, kick, or kill.

### 5.3 Long-run templates

| Template | Duration | Contents | Use |
|---|---:|---|---|
| **Diagnostic run** | 4 h | Baseline + disjoint attribution + dormancy + feature scan + subgroup diagnostics | Understand the current failure before changing anything |
| **Alpha run** | 8 h | 6 Global Leap cycles + 18 neighborhood evals + merge + gates | Search the neighborhood of the champion |
| **Certification run** | 12 h | 10-seed validation + PBO + batch/feature invariance + kernel readiness | Certify one candidate for promotion |
| **Paper-trade run** | 7–14 days | Run pinned v4 and candidate side by side on visible rotations | Confirm the live delta before `/use` |

### 5.4 Stop rules (kill criteria)

Stop the run and write a rejection note if any of these is true:

- Data hash changed mid-run.
- Candidate is negative on the disjoint window.
- Candidate precision on active days is below the level-specific break-even.
- Candidate worst day is worse than the incumbent by more than 1.0.
- Two consecutive cycles produce no new Pareto point or no +0.5 PnL improvement.
- Kernel runtime exceeds 45 minutes.
- The same candidate has been evaluated under more than three names without registration.

### 5.5 Parallelism and safety

- Run one harness process at a time. The harness writes shared `scratch/*.json` artifacts.
- Use separate `--out-prefix` directories per run; never overwrite another session's output.
- Do not run `neighborhood_search.py` and `run_global_leap_harness.py` concurrently.
- Keep `data/competition/` read-only; never symlink it into a worktree.
- Before deleting `scratch/`, check `ps` for other sessions downloading or evaluating.
- Wrap every download in `timeout=`; a hung connection previously blocked a run for two hours.

### 5.6 Command template for a diagnostic run

```bash
RUN="scratch/runs/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$RUN"
git rev-parse HEAD > "$RUN/git_commit.txt"
shasum -a 256 data/processed/rep_clean_30dhist.parquet \
  data/processed/rep_clean.parquet data/competition/test.csv \
  > "$RUN/data_sha256.txt"

uv run python tools/eval/wf_repcut.py --source fresh30 \
  --score "rep_buyer_rate5 + 0.2 * rep_best_buyer_rate5" \
  --fold-range=-37: --out-prefix "$RUN/current" 2>&1 | tee "$RUN/current.log"

uv run python tools/eval/wf_repcut.py --source fresh30 \
  --score "rep_buyer_rate5 + 0.2 * rep_best_buyer_rate5" \
  --fold-range=-38:-1 --out-prefix "$RUN/prior" 2>&1 | tee "$RUN/prior.log"

uv run python tools/eval/wf_repcut.py --source fresh30 \
  --score "rep_buyer_rate5 + 0.2 * rep_best_buyer_rate5" \
  --fold-range=-58:-37 --out-prefix "$RUN/disjoint" 2>&1 | tee "$RUN/disjoint.log"

uv run python tools/ops/dormancy_monitor.py --days 20 --source fresh30 \
  --out "$RUN/dormancy.csv" 2>&1 | tee "$RUN/dormancy.log"

uv run python tools/eval/regime_feature_scan.py --recent-folds 20 \
  --earlier-folds 21 --out "$RUN/scan.csv" 2>&1 | tee "$RUN/scan.log"

uv run python tools/checks/two_window_gate.py \
  --recent "$RUN/current_agg.csv" --earlier "$RUN/disjoint_agg.csv" \
  2>&1 | tee "$RUN/gate.txt"
```

### 5.7 Command template for an alpha run

```bash
RUN="scratch/runs/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$RUN"

uv run python tools/harness/run_global_leap_harness.py --cycles 6 \
  2>&1 | tee "$RUN/harness.log"

uv run python tools/loop/neighborhood_search.py --max-evals 18 \
  2>&1 | tee "$RUN/neighborhood.log"

uv run python tools/loop/merge_champion.py 2>&1 | tee "$RUN/merge.log"

uv run python tools/harness/track_harness_impact.py 2>&1 | tee "$RUN/impact.log"
```

Do not run `merge_champion.py --promote` unless the gate file is green and the candidate has been
registered in `docs/status/trials.jsonl`.

---

## 6. Phased Execution Plan to the Freeze

### Phase P0 — Evidence freeze and current-truth dashboard (2026-10-30 → 2026-11-01)

**Objective:** Make every later decision reproducible and make the disjoint failure visible.

- [ ] **P0-1: Create the run manifest.** Record git commit, data hashes, current/prior/disjoint
  aggregates, and dormancy table in `scratch/runs/<run_id>/`.
  - Command: §5.6 template.
  - Acceptance: all files exist; `current_agg.csv` reproduces +25.56 at `q=0.002, tp=5`; `disjoint_agg.csv` reproduces −22.79.
  - Commit: `docs: add top50-to-top20 run manifest`.

- [ ] **P0-2: Reproduce the champion's three windows one more time from a clean shell.**
  - Acceptance: current +25.56, prior +30.96, disjoint −22.79; the printed `fresh30` path is `data/processed/rep_clean_30dhist.parquet`.
  - If any number differs by more than 0.5, stop and audit the frame before continuing.

- [ ] **P0-3: Build a one-page metric dashboard.**
  - Required columns: date, active, takes, hits, precision, PnL, headroom, ex-best-1, worst day.
  - Acceptance: the dashboard shows the 12-day dormancy and the 0.80 median headroom.

- [ ] **P0-4: Freeze the experiment queue.** Write the eight hypotheses in §7 into
  `docs/status/TRIAL_REGISTRY.md` before running any of them.
  - Acceptance: every hypothesis has a pre-registered success bar and a kill condition.

**Exit gate:** a clean run directory, a reproducible baseline, and a written queue. No model changes.

### Phase P1 — Diagnose the disjoint failure (2026-11-02 → 2026-11-08)

**Objective:** Answer why the same policy is +25.56 current and −22.79 disjoint. This is the highest-value week.

- [ ] **P1-1: Day-by-day PnL attribution on the disjoint window.**
  - Use `scratch/runs/<id>/disjoint_rows.csv`.
  - For each day, record takes, hits, PnL, `max_x` distribution, `final_x` distribution, `rep_known_share`, and market base rate (`mean(max_x >= 5)`).
  - Acceptance: identify the 3 worst days and whether they share a cohort (bundle, low depth, low known-share, cold regime).

- [ ] **P1-2: Score-distribution drift test.**
  - Compare the champion score distribution on disjoint vs current: median, 99th, 99.8th percentile, and KS statistic.
  - Acceptance: state whether the threshold is structurally too high in the disjoint regime.

- [ ] **P1-3: Roster coverage test.**
  - Compare `rep_known_share` and the number of resolved wallets available per day across the three windows.
  - Acceptance: rule out F-20-style roster wiring as the cause; if known-share collapses, fix the roster before any alpha work.

- [ ] **P1-4: Regime feature scan on both windows.**
  - Command: `uv run python tools/eval/regime_feature_scan.py --recent-folds 20 --earlier-folds 21 --out scratch/runs/<id>/scan.csv`.
  - Acceptance: a table of every feature's recent and earlier precision at the 99.8th percentile; no promotion from this table alone.

- [ ] **P1-5: Write the diagnosis.**
  - File: `docs/status/DISJOINT_WINDOW_DIAGNOSIS.md`.
  - Required conclusion: one of `implementation bug`, `roster coverage`, `regime shift`, or `non-stationary edge`.
  - Acceptance: the conclusion is supported by at least two independent metrics, not one day.

**Exit gate:** a written diagnosis. If it is an implementation bug, fix it and re-run P0. If it is a
regime shift, proceed to P2 with a regime-conditioned design. If it is a non-stationary edge, do not
promote this policy family without a second signal.

### Phase P2 — Break dormancy with a second score (2026-11-09 → 2026-11-15)

**Objective:** Get at least five high-quality takes in the last 20 folds without losing the disjoint window.

- [ ] **P2-1: Full-breadth reputation build.**
  - Wire `full_breadth_participants`, `propagate_burner_reputation`, and the 30-day roster union into the frame used by the kernel.
  - Files: `src/qaggle/reputation.py`, `notebooks/kernels/reputation_policy.py`.
  - Acceptance: `rep_known_share > 0` on every fold; no single-day roster; runtime still < 15 min.

- [ ] **P2-2: Second-score screen.**
  - Test at least: `rep_hit8_wmean`, `rep_elite_share`, `cabal_score_max`, `a_late_buy_share`, `c_sol_buy_share`, `a_sol_sell`, `curve_inventory_exit_share`, `hawkes_obi_60s`.
  - For each, compute recent and earlier precision at the 99.8th percentile and the disjoint PnL.
  - Acceptance: at least one feature adds ≥ 3 takes in the last 20 folds at ≥ 21.3% precision and is non-negative on the disjoint window.

- [ ] **P2-3: Combine the second score with the reputation score.**
  - Start with a simple additive or rank-average score; do not fit a 50-feature model.
  - Test weights `0.1`, `0.2`, `0.3`, and a conjunctive gate (`score_a >= q_a AND score_b >= q_b`).
  - Acceptance: the combined score beats +25.56 current and is positive on the disjoint window.

- [ ] **P2-4: Regime-conditioned threshold, only as a fallback.**
  - Command: `wf_repcut --regime-adaptive`.
  - Historical result: +10.24 current, worse than fixed. Keep only if the second-score version fails and the regime version passes the disjoint gate.
  - Acceptance: do not ship a regime scaler that lowers precision below 21.3%.

- [ ] **P2-5: Bundle/sybil risk gate.**
  - Add `--max-bundled-buys 2`; accept the small sum cost if the worst day improves from −4.3 to −2.0.
  - Acceptance: worst day ≥ −2.5 and disjoint window not worse than the incumbent.

**Exit gate:** a candidate with ≥ 5 takes in the last 20 folds, precision ≥ 21.3%, positive current,
and non-negative disjoint. If no candidate exists, stop and reconsider the policy family rather than
lowering the bar.

### Phase P3 — Raise payoff per hit and reduce miss severity (2026-11-16 → 2026-11-22)

**Objective:** Add a validated `tp=7/10` step-up and a miss-recovery gate.

- [ ] **P3-1: Fit `P(reach 7 | reach 5)` and `P(reach 10 | reach 5)`.**
  - Population: resolved tokens with `max_x >= 5`.
  - Features: only information available at entry (reputation, depth, bundle, flow, regime).
  - Validation: out-of-fold on current, prior, and disjoint.
  - Acceptance: AUC ≥ 0.65 and a calibration slope in `[0.8, 1.2]`; the 69% continuation gate must select a cohort with realized step-up precision ≥ 14.93% at `tp=7`.

- [ ] **P3-2: Conjunctive step-up test.**
  - Rule: `tp=7` only when `score >= 99.9th` AND `a_sol >= 150` AND `bundled_buys_count <= 2` AND `P(7|5) >= 0.69`.
  - Acceptance: improves current and prior without a negative disjoint window; worst day not worse.

- [ ] **P3-3: Miss-recovery regressor.**
  - Target: `max(final_x - 1.3, -1)` on misses.
  - Gate: expected miss > −0.75.
  - Acceptance: mean miss improves from the current distribution to ≥ −0.85 and PnL/take improves on all three windows.

- [ ] **P3-4: Portfolio test.**
  - Combine the best second score, the bundle gate, the step-up, and the miss gate.
  - Acceptance: 14-day target +3 to +5, worst day ≥ −3, ex-best-1 ≥ +2, and no more than 2 takes/day.

**Exit gate:** a candidate with a better payoff mix than 100% `tp=5` and a positive disjoint window.
If the step-up only helps the current window, keep `tp=5` and ship the second score alone.

### Phase P4 — Certification and kernel port (2026-11-23 → 2026-11-26)

**Objective:** Prove the winner is not a multiple-testing artifact and put it in the bot.

- [ ] **P4-1: Run the full gate suite.**
  - `uv run pytest -q`
  - `uv run python tools/checks/check_batch_invariance.py`
  - `uv run python tools/checks/check_feature_invariance.py`
  - `uv run python tools/checks/check_pitfalls.py --file <candidate.csv>`
  - `uv run python tools/checks/check_submission.py --file <candidate.csv>`
  - `uv run python tools/checks/check_kernel_readiness.py --max-days 2`
  - Acceptance: zero failures, zero warnings that affect a decision.

- [ ] **P4-2: Run `validation.py --seeds 10`.**
  - Acceptance: ≥ 8/10 seeds positive, PBO < 0.20, deflated check non-negative, bootstrap 5% lower bound > 0 on the 14-day sum.

- [ ] **P4-3: Port the candidate into the kernel.**
  - Files: `notebooks/kernels/reputation_policy.py`, `notebooks/published/reputation_policy_cascade.ipynb`.
  - Acceptance: self-contained, no repo imports, no caches, trains inside the run, runtime < 15 min, byte-identical decisions across three runs.

- [ ] **P4-4: Paper-trade the candidate against pinned v4 for 3–5 visible rotations.**
  - Record both decisions and PnL in `docs/status/SUBMISSIONS.md`.
  - Acceptance: candidate is not worse than v4 on the visible paper ledger, or the difference is explained by one cold day.

**Exit gate:** a certified candidate and a kernel that reproduces it. If any gate fails, v4 remains
pinned and the candidate is logged as rejected.

### Phase P5 — Pre-freeze lock (2026-11-27 → 2026-11-30)

- [ ] Refresh all five small CSVs and the newest two parquets.
- [ ] Re-run the final kernel on the live window; validate the exact row count.
- [ ] Upload the final notebook to `@pumpfun_competition_bot`.
- [ ] Run `/use vN` and confirm `/status` shows the active version and linked account.
- [ ] Verify the all-zero fallback wrapper is intact.
- [ ] Freeze feature definitions and stop editing the kernel.

### Phase P6 — Scoring window (2026-12-01 → 2026-12-14)

- Monitor `/status` and `/chart` daily.
- Do not edit, re-upload, or re-pin the kernel.
- Record daily PnL and any bot anomalies in `docs/status/SUBMISSIONS.md`.
- If the bot returns an invalid file or a zero day, document it; do not panic-switch versions.

---

## 7. Pre-Registered Experiment Queue

Register these before running. Each row is one experiment, not a family of free parameters.

| ID | Hypothesis | Config | Windows | Success bar | Kill condition |
|---|---|---|---|---|---|
| **H1** | A second orthogonal score restores activity in the cold regime | reputation + full-breadth/flow score, `q=0.998`, `tp=5` | current, prior, disjoint | ≥ 5 takes last 20f, ≥ 21.3% precision, disjoint ≥ 0 | disjoint < 0 or precision < 21.3% |
| **H2** | Bundle exclusion is a cheap drawdown reducer | `bundled_buys_count <= 2` | current, prior, disjoint | worst day ≥ −2.5, total ≥ incumbent −1.0 | total drops > 2.0 without worst-day improvement |
| **H3** | Continuation is predictable above 69% | `P(7\|5)` head + step-up | current, prior, disjoint | step-up cohort precision ≥ 14.93% at `tp=7`, all windows positive | disjoint < 0 or precision < 14.93% |
| **H4** | Miss severity is predictable | miss-recovery regressor + gate | current, prior, disjoint | mean miss ≥ −0.85, PnL/take improves | no improvement on two windows |
| **H5** | Creator/deployer history separates | creator career head + reputation | current, prior, disjoint | precision lift ≥ 2pp on disjoint | no lift on disjoint |
| **H6** | Full-breadth roster improves coverage | all entry-minute participants + burner propagation | current, prior, disjoint | `rep_known_share` increases and precision does not fall | precision falls below 21.3% |
| **H7** | Consensus of orthogonal scores is more robust | rank-average of H1/H5/H6 pillars | current, prior, disjoint | better worst day and ex-best-1 than the best pillar | no improvement in risk metrics |
| **H8** | The winner survives multiple testing | best candidate, 10 seeds | current, prior, disjoint | PBO < 0.20, ≥ 8/10 seeds positive | PBO ≥ 0.20 or seed spread > 5 PnL |

**Discipline:** do not add a new feature family after 2026-11-20. After that date the only allowed
changes are bug fixes, threshold selection from trailing data, and deployment fixes.

---

## 8. Promotion Gate (Go / No-Go)

A candidate may replace pinned v4 only if every box is checked.

- [ ] **Current window:** total > 0, ex-best-1 ≥ 0, precision ≥ 21.28% at `tp=5` (or the level-specific bar), worst day ≥ −3.0.
- [ ] **Prior window:** total > 0, ex-best-1 ≥ 0.
- [ ] **Disjoint window:** total > 0, ex-best-1 ≥ 0. **This is the box the current champion fails.**
- [ ] **Improvement:** ≥ +2.0 PnL over v4 on the current window and ≥ +1.0 on the disjoint window.
- [ ] **Activity:** ≥ 5 takes on the last 20 folds, active on ≥ 50% of days in the last 20.
- [ ] **Risk:** worst day ≥ −3.0; no single day carries the result.
- [ ] **Robustness:** ≥ 8/10 seeds positive; PBO < 0.20; deflated check non-negative.
- [ ] **Causality:** `check_batch_invariance.py`, `check_feature_invariance.py`, `check_pitfalls.py`, `check_submission.py` pass.
- [ ] **Deployment:** kernel < 15 min, self-contained, three identical runs.
- [ ] **Registry:** every evaluated config is in `docs/status/trials.jsonl`.

If any box fails, the candidate is rejected. Log the rejection and move to the next hypothesis.

---

## 9. Daily Operating Runbook

### Every day (15 minutes)

```bash
# 1. Refresh the rotating data before anything else.
uv run python tools/ops/daily_automation.py

# 2. Check the champion's live dormancy and headroom.
uv run python tools/ops/dormancy_monitor.py --days 20 --source fresh30 \
  --out scratch/dormancy_$(date -u +%Y%m%d).csv

# 3. Rebuild the live submission and validate it.
uv run python notebooks/kernels/reputation_policy.py
uv run python main.py
uv run python tools/checks/check_submission.py --file scratch/submission.csv
uv run python tools/checks/check_pitfalls.py --file scratch/submission.csv

# 4. Append the day's result to the ledgers.
# docs/status/SUBMISSIONS.md, docs/status/TRACKER.md, docs/status/trials.jsonl
```

### Every Monday (2 hours)

- Re-run the current/prior/disjoint suite on the incumbent.
- Refresh the leaderboard snapshot and cutoffs.
- Review the dormancy trend: active days, median headroom, consecutive zeros.
- Register the week's trials and update `docs/status/TRIAL_REGISTRY.md`.
- Delete nothing; archive old run directories only after confirming no other session is using them.

### Every promotion attempt

- Run the full gate suite.
- Run `validation.py --seeds 10`.
- Update `CHAMPION.json` only after the gates pass.
- Publish the notebook, upload, `/use vN`, and paper-trade before trusting the live score.

---

## 10. Risk Register

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Disjoint failure is a regime shift, not a bug | High | High | Diagnose in P1; require a second signal; do not promote on current-only evidence |
| Lowering the threshold to break dormancy destroys precision | High | High | Pre-register the precision bar; reject any candidate below 21.3% at `tp=5` |
| `tp=7/10` step-up is a current-window artifact | High | High | Require the disjoint window and a calibrated `P(7\|5)` ≥ 69% |
| Multiple-testing winner | High | Medium | Register every trial; PBO < 0.20; 10 seeds |
| Roster coverage bug returns (F-20) | Medium | High | Assert `rep_known_share > 0` on every fold; test single-day vs 30-day roster |
| Data rotates mid-run | Medium | Medium | Hash inputs; refresh before submissions; abort on mismatch |
| Kernel timeout or non-determinism | Medium | High | Three clean-room runs; `check_kernel_readiness.py`; all-zero fallback |
| Concurrent session edits the same files | Medium | Medium | Unique run directories; no destructive cleanup; check `ps` first |
| Public LB temptation | Medium | Medium | Public LB is a smoke test only; decisions use the bot windows |

---

## 11. What Success Looks Like

### Top 50 (minimum acceptable)

- 14-day sum ≥ 0, ideally +1 to +2.
- Worst day ≥ −3.
- At least 6 active days out of 14.
- No invalid submission.
- The all-zero fallback is intact.

### Top 20 (recommended target)

- 14-day sum +3 to +5.
- 8–14 takes, 4–5 hits, precision ≥ 30%.
- Worst day ≥ −2.5, ex-best-1 ≥ +2.
- Positive on current, prior, and disjoint.
- PBO < 0.20, ≥ 8/10 seeds positive.
- Kernel runtime < 15 min.

### Top 10 (stretch, only if the data supports it)

- 14-day sum +6 to +11.
- 5–9 hits, precision ≥ 35% at `tp=5`, or a validated `tp=7/10` mix.
- All of the above, plus a live paper-trade delta over v4.

---

## 12. Document Map

| Document | Read it for |
|---|---|
| [`docs/status/CURRENT_STATE.md`](../status/CURRENT_STATE.md) | Authoritative champion, evidence, ranked roadblocks |
| [`docs/status/TOP_50_ROADBLOCKS.md`](../status/TOP_50_ROADBLOCKS.md) | Historical roadblock analysis and closure matrix |
| [`docs/plans/TOP_50_LEADERBOARD_PLAN.md`](TOP_50_LEADERBOARD_PLAN.md) | Prior master plan, experiment ledger, benchmark matrix |
| [`docs/status/FAILURE_ATLAS.md`](../status/FAILURE_ATLAS.md) | Failure modes F-01 … F-27 and mechanical guards |
| [`docs/status/EXPERIMENTS.md`](../status/EXPERIMENTS.md) | Append-only experiment ledger |
| [`docs/status/TRIAL_REGISTRY.md`](../status/TRIAL_REGISTRY.md) | Multiple-testing registry |
| [`docs/status/SUBMISSIONS.md`](../status/SUBMISSIONS.md) | Submission refs and live outcomes |
| [`AGENTS.md`](../../AGENTS.md) | Binding rules and learned failure log |

---

## 13. Reproducible Command Suite

```bash
uv sync

# Tests and integrity
uv run pytest -q
uv run python tools/eval/metric.py --selftest
uv run python tools/checks/check_batch_invariance.py
uv run python tools/checks/check_feature_invariance.py
uv run python tools/checks/check_kernel_readiness.py --max-days 2

# Champion across the three windows
uv run python tools/eval/wf_repcut.py --source fresh30 \
  --score "rep_buyer_rate5 + 0.2 * rep_best_buyer_rate5" \
  --fold-range=-37: --out-prefix scratch/current
uv run python tools/eval/wf_repcut.py --source fresh30 \
  --score "rep_buyer_rate5 + 0.2 * rep_best_buyer_rate5" \
  --fold-range=-38:-1 --out-prefix scratch/prior
uv run python tools/eval/wf_repcut.py --source fresh30 \
  --score "rep_buyer_rate5 + 0.2 * rep_best_buyer_rate5" \
  --fold-range=-58:-37 --out-prefix scratch/disjoint

# Gates
uv run python tools/checks/two_window_gate.py \
  --recent scratch/current_agg.csv --earlier scratch/disjoint_agg.csv
uv run python tools/checks/promotion_gate.py \
  --results scratch/current_agg.csv --oos scratch/disjoint_agg.csv

# Diagnostics
uv run python tools/ops/dormancy_monitor.py --days 20 --source fresh30 \
  --out scratch/dormancy.csv
uv run python tools/eval/regime_feature_scan.py --recent-folds 20 \
  --earlier-folds 21 --out scratch/scan.csv
uv run python tools/eval/subgroup_diagnostics.py

# Long-run search
uv run python tools/harness/run_global_leap_harness.py --cycles 6
uv run python tools/loop/neighborhood_search.py --max-evals 18
uv run python tools/loop/merge_champion.py
uv run python tools/harness/track_harness_impact.py

# Validation
uv run python tools/eval/validation.py --seeds 10

# Live submission
uv run python notebooks/kernels/reputation_policy.py
uv run python main.py
```

---

## 14. Bottom Line

The project does not have a modeling-ideas problem. It has a **measurement and robustness problem**
(the disjoint window is −22.79) and a **dormancy problem** (5 active days in 20). Fix those two
before adding another feature. The quickest path to Top 50 is to protect capital and produce a
small positive 14-day total. The quickest path to Top 20 is to convert two or three dormant days
into high-quality takes and add a validated `tp=7` step-up, while refusing any candidate that is
negative on the disjoint window.

The single most important sentence in this plan: **do not promote a policy that is positive only
on the current window.** The current champion already is that policy, and the official score is
decided on days no one has seen.
