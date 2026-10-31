# Current State — memecoins-pump-or-dump

**Created:** 2026-10-29  
**Last updated:** 2026-10-31 (UTC; Revision 5.0 — Global Optima & Anti-Collapse Edition)  
**Version:** 2.0  
**Competition:** [memecoins-pump-or-dump](https://www.kaggle.com/competitions/memecoins-pump-or-dump)  
**Metric:** sum of simulated PnL over 14 unseen daily windows (2026-12-01 → 2026-12-14)  
**Freeze:** 2026-11-30 23:59 UTC  
**Score of record:** the Telegram bot re-running our published notebook, not the Kaggle leaderboard.

This is the authoritative snapshot. If any other document disagrees with this one, this one wins
and the contradiction must be recorded in `EXPERIMENTS.md`.

### Revision 5.0 — Global Optima Breakthrough Roadmap & Arm De-Collapse (`F-29` fix, 2026-10-31)

- **Why the Previous Global-Leap Harness Stalled in a Local Optimum (`F-29`):**
  In `EXP-017`, all five `AlphaArm` structural kicks (`SYBIL_BUNDLE_GATE`, `MULTI_BARRIER_STEPUP`,
  `REGIME_ADAPTIVE`, `REPUTATION_BREADTH`, `ORTHOGONAL_CONSENSUS`) mutated `ReputationPolicyConfig`
  into the **exact same** un-gated `step_up_tp = 7.0` state without the `EXP-018` causal 24h market
  activity floor (`min_mkt_hit5_24h = 0.04`). As a result, all 5 arms collapsed into a single
  configuration that failed the disjoint `2026-08-30 → 09-19` window (`−0.20 SOL`, 20.0% precision).
- **Remediation & Unification (`EXP-019`):**
  1. Wired `min_mkt_hit5_24h`, `max_curve_exit_share`, `min_a_sol`, and `min_late_buy_share` directly
     into `src/qaggle/policy.py::ReputationPolicyConfig` so the harness, tree search, neighborhood
     search, and `merge_champion.py` all start from the certified `EXP-018` two-window floor
     (`+26.06 SOL` current 37f / `+2.40 SOL` disjoint 21f).
  2. Re-architected `src/qaggle/harness/global_leap.py` and `tools/harness/run_global_leap_harness.py`
     so each of the 5 `AlphaArm` levers explores a **genuinely orthogonal basin** anchored on the
     `EXP-018` floor (`min_mkt_hit5_24h=0.04`, `max_bundled_buys=2.0`), preventing arm collapse.
  3. Added [`docs/specs/agent_specs/TASK_08_GLOBAL_OPTIMA_MULTI_PILLAR_BREAKTHROUGH.md`](../specs/agent_specs/TASK_08_GLOBAL_OPTIMA_MULTI_PILLAR_BREAKTHROUGH.md)
     and synchronized all repository `.md` files and agent contracts (`configs/agents.json`,
     `tasks/SYSTEM_CONTRACT.md`, `tasks/RUNBOOK_WORKER.md`).

### Revision 4.3 — causal regime + bundle gate champion promotion (2026-10-30)

- **Champion promoted (`EXP-018`):** Solved the "Two-Window Dilemma" (`F-28`) by implementing a
  discrete causal trailing 24h market activity gate (`rec_r >= 0.04`) and an anti-Sybil bundle gate
  (`bundled_buys_count <= 2.0`) on top of `rep_buyer_rate5 + 0.22 * rep_best_buyer_rate5`.
  This flips the truly disjoint 21-fold window (`2026-08-30 → 09-19`) from **−31.29 / −22.79 SOL** to
  **+2.40 SOL** (28.57% precision, worst day −1.00 SOL) while improving current 37-fold PnL to
  **+26.06 SOL** (24.49% precision, worst day −2.00 SOL).
- **Two-Window Consistency:** Passes sign consistency across adjacent and disjoint windows.
- **Production readiness:** Updated `notebooks/kernels/reputation_policy.py` and published notebook
  `notebooks/published/reputation_policy_cascade.ipynb`. Verified byte-identical determinism,
  batch-invariance, and 51.1s execution time via `tools/checks/check_kernel_readiness.py`.

---

## 1. Where we are

| item | state |
|---|---|
| Champion | `rep_buyer_regime_bundle_gated_tp5` (`EXP-018`, certified two-window safe floor) |
| Champion artifact | `notebooks/published/reputation_policy_cascade.ipynb` & `notebooks/kernels/reputation_policy.py` |
| Published kernel | `vijaikm/memecoins-early-buyer-reputation-policy` (Runs in 51.1s in the Kaggle CPU image, output byte-identical to local, `v5` ready / `v4` pinned in `@pumpfun_competition_bot`) |
| Champion evidence | Current 37 folds (`2026-09-21..10-27`): **+26.06 SOL**, 49 takes, 12 hits, **24.49% precision**, worst day **−2.00 SOL**. Disjoint earlier 21 folds (`2026-08-30..09-19`): **+2.40 SOL**, 7 takes, 2 hits, **28.57% precision**, worst day **−1.00 SOL**. Prior 37-fold window (`2026-09-20..10-26`): **+30.96 SOL** (`+31.86` within-window OOS). |
| Last Kaggle submission | ref `57763301`, `2026-10-28` window, **0.00** (the policy took 0 of 320 tokens on a cold day) |
| `/link` handshake | **COMPLETE** — ref `57759508`, description `5767115` |
| Kaggle team | `zoro-in-action` (`vijaikm`) |
| Gold Medal Cutoffs | **Kaggle LB (Top 10 of 287 teams):** **> +31.38 SOL** · **Official Bot League (Top 10 of 134 teams, 32d):** **> +11.44 SOL** (Top 20: `+3.40 SOL`, Top 50: `−1.79 SOL`) |
| Harness | **111+ tests green**; metric, submission, pitfalls, batch-invariance, promotion, and two-window gates green; 5 non-collapsing Global Optima basins wired |

### The `EXP-018` floor policy in one block
Buy a token at `tp = 5` when the wallets that bought it early have a track record of reaching 5x on
their own earlier tokens (`99.8th` percentile over the 30-day training window), **provided** the
trailing 24-hour market 5x base rate is active (`rec_r >= 0.04`) and the launch is not an insider
Jito bundle (`bundled_buys_count <= 2.0`):

```
score(token) = rep_buyer_rate5 + 0.22 * rep_best_buyer_rate5
threshold    = 99.8th percentile of score over the 30-day training window (mt <= day_start - 7200)
gates        = (mkt_hit5_24h >= 0.04) AND (bundled_buys_count <= 2.0)
decision     = tp = 5 where (score >= threshold and gates), else 0
```

---

## 2. Why `EXP-018` Is a Local Optimum Floor — and What Separates It from the Global Optimum

### What `EXP-018` Solved (The Defensive Floor)
- **Solved Two-Window Sign Flip (`F-28`):** The earlier disjoint window (`2026-08-30 → 09-19`) was a
  severe bear drought (`3.54%` 5x base rate vs `5.70%` in October). Unconditioned models (`EXP-011`)
  kept taking 2–3 trades/day and lost **−22.79 to −31.29 SOL**. The discrete causal 24h market gate
  (`rec_r >= 0.04`) + Jito bundle filter (`bundled_buys_count <= 2.0`) sits out 14 dead drought days
  and flips the disjoint window to **+2.40 SOL** (`28.57%` precision, worst day **−1.00 SOL**).
- **Cut Max Drawdown by 75%:** Worst single-day loss dropped from `−8.00` (cached) / `−4.30` (30d)
  down to **−2.00 SOL** across 58 total evaluated days.

### Why `EXP-018` Alone Cannot Guarantee Gold Medal (Local Optima Traps)
1. **Local Optimum Trap 1 — Single-Signal Recall Ceiling (`R1`):**
   `EXP-018` only scores top-8 AMM buyers + top-3 curve buyers with `hist_n >= 3`. When smart
   traders rotate into fresh burner wallets (`hist_n < 3`) or when an organic community runner is
   propelled by zero curve-holder dumping (`curve_inventory_exit_share == 0`) + accelerating late
   AMM buy flow (`a_late_buy_share >= 0.40`), `EXP-018` assigns a near-zero score and sits dormant.
2. **Local Optimum Trap 2 — Fixed `tp = 5` Payoff Cap (`R2`):**
   Every winning trade is capped at `+3.70 SOL`, even when a token has deep AMM liquidity
   (`a_sol >= 180 SOL`), clean bundle structure (`<= 2`), and high continuation probability
   $P(\max_x \ge 7 \mid \max_x \ge 5) \ge 0.69$, where stepping up to `tp = 7` (`+5.70`) or
   `tp = 10` (`+8.70`) adds `+2.00` to `+5.00 SOL` per hit.
3. **Local Optimum Trap 3 — Homogeneous `−1.00` Miss Assumption (`R4`):**
   A flat `99.8th` percentile cut treats every miss as `−1.00 SOL`. In reality, tokens with deep
   pools (`a_sol >= 200 SOL`), low curve exit (`curve_inventory_exit_share <= 0.15`), and non-rug
   creators retain terminal liquidity (`final_x ~ 0.65–0.85`), losing only `−0.45` to `−0.65 SOL`
   on a miss (which lowers the break-even precision bar from `21.28%` to `15.5%`).
4. **Local Optimum Trap 4 — Global-Leap Arm Collapse (`F-29`, Fixed in Rev 5.0):**
   Previously, `apply_structural_kick` in `global_leap.py` mutated all 5 arms to the exact same
   un-gated `step_up_tp = 7.0` state, preventing true multi-basin exploration.

---

## 3. The 5-Basin Breakthrough Roadmap to Global Optima (Gold Medal Top 10)

To move from our certified `+26.06 SOL` local optimum floor to the **Global Optimum (`> +31.38 SOL`
37f CV / Kaggle LB and `> +11.44 SOL` 14d Official Bot League)** without ever sacrificing disjoint
window positivity (`> +2.40 SOL`), we execute across **Five Non-Collapsing Orthogonal Basins**:

| Basin | Alpha Arm (`AlphaArm`) | Mathematical Mechanism | Target Metrics & Gate Bar |
|---|---|---|---|
| **Basin 1** | `SYBIL_BUNDLE_GATE` | **Cross-Venue Anti-Rug Gate:** `bundled_buys_count <= 2.0` **AND** `curve_inventory_exit_share <= 0.25` **AND** negative creator rug veto (`creator_rug_rate_shrunk <= 0.55`). | Precision **≥ 26.5%**, worst day **≥ −2.00 SOL**, disjoint 21f **> +2.40 SOL**. |
| **Basin 2** | `MULTI_BARRIER_STEPUP` | **Regime-Gated Conjunctive Continuation & EVT Step-Up:** Keep `min_mkt_hit5_24h = 0.04` floor; upgrade `tp` from `5` (`+3.70`) to `7` (`+5.70`) or `10` (`+8.70`) **only** when `score >= 99.92th` pct, `a_sol >= 180 SOL`, `bundled_buys_count <= 2`, and fitted $P(\max_x \ge 7 \mid \max_x \ge 5) \ge 0.69$. | Lifts 37f CV to **+31.50 – +36.50 SOL** while keeping disjoint 21f **> +2.40 SOL** (unlike un-gated `EXP-017` which scored `−0.20`). |
| **Basin 3** | `REGIME_ADAPTIVE` | **Discrete 24h Regime Gate + Late Order-Flow Recall:** Keep `min_mkt_hit5_24h = 0.04` (never use continuous `regime_adaptive=True` which scored `−7.35` disjoint) and pair with late-minute buy flow (`a_late_buy_share >= 0.35`, `hawkes_whale_to_retail_excite`). | Converts dormant active-regime days into **≥ 6 takes over last 20 folds** at **≥ 23% precision**. |
| **Basin 4** | `REPUTATION_BREADTH` | **30-Day Full-Participant Roster + 1-Hop Burner Propagation:** Score all entry-minute buyers (`breadth_reputation_features`) + transfer warm cabal scores to fresh burner wallets (`propagate_burner_reputation` + PPMI `TruncatedSVD`) + `+ 0.015 * rep_known_share`. | Expands `rep_known_share` to **> 0.70** on all folds; unmasks rotating smart-money burner rings. |
| **Basin 5** | `ORTHOGONAL_CONSENSUS` | **S6E10 Multi-Pillar Consensus + Miss-Recovery Critic + `SCRC-I`:** Weighted consensus across distinct Pareto-optimal score pillars + conditional miss-recovery regression ($\mathbb{E}[\text{loss}\mid\text{miss}] > -0.75$) + 5-seed `SCRC-I` LCB gate. | **Global Optimum:** 37f CV **> +33.0 SOL**, disjoint 21f **> +4.0 SOL**, 14d Bot League **> +11.44 SOL (Top 10 Gold)**. |

---

## 4. Next Steps (Ordered by Expected Value per Hour)

1. **Pin `v5` on `@pumpfun_competition_bot` (Owner Action, 2 minutes):**
   - Upload `notebooks/published/reputation_policy_cascade.ipynb` (`EXP-018`) to `@pumpfun_competition_bot` and send `/use v5` so the live bot immediately benefits from the `rec_r >= 0.04` + `bundled_buys_count <= 2.0` gates.
2. **Execute Non-Collapsing 5-Basin Global Leap Search (`TASK_08`):**
   - Run `uv run python tools/harness/run_global_leap_harness.py --cycles 6` and `uv run python tools/harness/run_tree_search.py` (now anchored on `EXP-018` with `F-29` de-collapsed basins).
3. **Rebuild Full-Breadth + Burner-Propagated 30d Feature Frame (`Basin 4`):**
   - Wire `breadth_reputation_features` and `propagate_burner_reputation` into `data/processed/rep_clean_30dhist.parquet` so `rep_known_share`, `rep_hit8_wmean`, and `cabal_score_max` are available on `fresh30`.
4. **Certify Regime-Gated Conjunctive `tp = 7` Step-Up (`Basin 2`):**
   - Run `tools/checks/two_window_gate.py` and `tools/checks/promotion_gate.py` on `BR-G1` / `BR-G2` (`min_mkt_hit5_24h=0.04`, `max_bundled_buys=2.0`, `step_up_tp=7.0`, `step_up_quantile=0.9992`, `min_step_up_sol=180.0`) across `fresh30` current 37f, prior 37f, and disjoint 21f.
5. **Pre-Freeze Daily Data Rotation & Verification (`R5`):**
   - Refresh the 5 CSVs and newest day parquets daily (`uv run python tools/datasets/day_tapes.py --newest-missing`) and verify with `check_kernel_readiness.py`.

---

## 5. How to Reproduce the Champion & Global Optima Numbers

```bash
# 1. Run full unit & invariance test suite (111+ tests)
uv run pytest

# 2. Run 5-Basin Non-Collapsing Global Leap Harness & Tree Search
uv run python tools/harness/run_global_leap_harness.py --cycles 6
uv run python tools/harness/run_tree_search.py

# 3. Run Santa/Quantum-Circuit Neighborhood Search & Two-Window Champion Verifier
uv run python tools/loop/neighborhood_search.py --max-evals 18
uv run python tools/loop/merge_champion.py

# 4. Run Production Bot Kernel & Readiness Audit
uv run python notebooks/kernels/reputation_policy.py
uv run python tools/checks/check_kernel_readiness.py --max-days 2
uv run python main.py
```

---

## 6. Document Map

| Document | Read it for |
|---|---|
| [`AGENTS.md`](../../AGENTS.md) | Binding rules, failure log (`F-01`–`F-29`), and 5-Basin Global Optima architecture |
| [`status/HARNESS_TRACKER.md`](HARNESS_TRACKER.md) | Automated Global Leap progression ledger (Local Optima vs. Global Optima) |
| [`status/EXPERIMENTS.md`](EXPERIMENTS.md) | Append-only experiment ledger (`EXP-000` … `EXP-019`) |
| [`status/FAILURE_ATLAS.md`](FAILURE_ATLAS.md) | Failure modes `F-01` … `F-29` with mechanical countermeasures |
| [`status/TRACKER.md`](TRACKER.md) | Leaderboard watch and Gold Medal arithmetic |
| [`status/SUBMISSIONS.md`](SUBMISSIONS.md) | Every submission ref, score, and bot version disposition |
| [`status/NEXT_STEPS.md`](NEXT_STEPS.md) | Rolling action list and Global Optima queue |
| [`plans/TOP_50_LEADERBOARD_PLAN.md`](../plans/TOP_50_LEADERBOARD_PLAN.md) | Master execution plan and frame-aware benchmark matrix |
| [`plans/TOP_50_TO_TOP_20_LONG_RUN_PLAN.md`](../plans/TOP_50_TO_TOP_20_LONG_RUN_PLAN.md) | Long-run campaign design from Top 50 → Top 20 → Top 10 Gold Medal |
| [`plans/TOP_10_LEADERBOARD_RUNBOOK.md`](../plans/TOP_10_LEADERBOARD_RUNBOOK.md) | Tactical runbook for the Gold Medal breakthrough |
| [`specs/agent_specs/FRONTIER_AGENT_PLAYBOOK.md`](../specs/agent_specs/FRONTIER_AGENT_PLAYBOOK.md) | Tier-1 Frontier prompts & Tier-2 Flash Worker tasks (`TASK_01`–`TASK_08`) |
