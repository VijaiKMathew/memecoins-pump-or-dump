# Task 08: Global Optima Multi-Pillar Breakthrough — De-Collapsing the 5 Alpha Basins & Escaping the `EXP-018` Local Optimum (Flash / Worker Model Spec)
> **Current state:** [`docs/status/CURRENT_STATE.md`](../../status/CURRENT_STATE.md) — champion, evidence, ranked roadblocks, next steps. Where this document disagrees with it, CURRENT_STATE wins.

## Target Files
1. `src/qaggle/policy.py`
2. `src/qaggle/harness/global_leap.py`
3. `tools/harness/run_global_leap_harness.py`
4. `tools/harness/run_tree_search.py`
5. `tools/loop/neighborhood_search.py`
6. `tools/loop/merge_champion.py`
7. `tests/test_global_leap_harness.py`
8. `tests/test_policy_and_gates.py`

---

## 0. Copy-Paste System Prompt for Flash / Fast Coding Models

```markdown
You are a fast, surgical Python / Polars / NumPy implementation agent executing **TASK_08** in the `memecoins-pump-or-dump` repository.
Follow these strict rules:
1. Only edit the listed Target Files (`src/qaggle/policy.py`, `src/qaggle/harness/global_leap.py`, `tools/harness/run_global_leap_harness.py`, `tools/harness/run_tree_search.py`, `tools/loop/neighborhood_search.py`, `tools/loop/merge_champion.py`, `tests/test_global_leap_harness.py`, `tests/test_policy_and_gates.py`).
2. Do NOT introduce any test-batch rankings (`rank`), test quantiles (`np.quantile(p_test)`), `nlargest`, or future label leakage (`mt_past` must satisfy `mt_past <= day_start - 7200`).
3. Ensure all 5 `AlphaArm` structural kicks explore genuinely distinct, non-collapsing basins anchored on the `EXP-018` safe floor (`min_mkt_hit5_24h=0.04`, `max_bundled_buys=2.0`, `best_buyer_weight=0.22`), and run the verification command block at the end of this spec.
```

---

## 1. ELI25 ("Explain Like I'm 25"): Why Models Get Stuck at Local Optima & How This Task Breaks Through to the Global Optimum

Our active champion (`EXP-018`: `rep_buyer_regime_bundle_gated_tp5`) solved the catastrophic Two-Window Sign Flip (`F-28`), lifting the 37-fold walk-forward score to **+26.06 SOL** (`24.49%` precision, worst day `−2.00 SOL`) and flipping the disjoint 21-fold bear window (`2026-08-30 → 09-19`) from `−31.29 SOL` to **+2.40 SOL** (`28.57%` precision, worst day `−1.00 SOL`).

However, two structural bugs kept the automated optimization harness trapped at a local optimum (`F-29`):
1. **Un-Wired Causal Regime Floor in `src/qaggle/policy.py`:** `ReputationPolicyConfig` lacked `min_mkt_hit5_24h`, `max_curve_exit_share`, `min_a_sol`, and `min_late_buy_share`. Every harness run (`run_global_leap_harness.py`, `neighborhood_search.py`, `merge_champion.py`) was still starting from the old `EXP-011` seed (`−22.79` disjoint) and evaluating candidates *without* the causal 24h market activity gate (`rec_r >= 0.04`).
2. **5-Arm Collapse (`F-29`):** In `src/qaggle/harness/global_leap.py` and `tools/harness/run_global_leap_harness.py`, all 5 `AlphaArm` kicks (`SYBIL_BUNDLE_GATE`, `MULTI_BARRIER_STEPUP`, `REGIME_ADAPTIVE`, `REPUTATION_BREADTH`, `ORTHOGONAL_CONSENSUS`) were overwriting `cfg` to the exact same un-gated `step_up_tp = 7.0` state, causing all 5 arms to collapse to a single candidate that failed the disjoint window (`−0.20 SOL` in `EXP-017`).

```mermaid
flowchart TB
    Floor["Certified Two-Window Floor (EXP-018)\n• score = rep_buyer_rate5 + 0.22 * rep_best_buyer_rate5\n• min_mkt_hit5_24h = 0.04 (Causal 24h Bear-Drought Gate)\n• max_bundled_buys = 2.0 (Anti-Sybil Jito Bundle Gate)\n• 37f CV: +26.06 SOL | 21f Disjoint OOS: +2.40 SOL"]

    subgraph Basins["Five Non-Collapsing Global Optima Basins (F-29 Fix)"]
        B1["Basin 1: SYBIL_BUNDLE_GATE\n+ curve_inventory_exit_share <= 0.25\n+ creator_rug_rate_shrunk <= 0.55"]
        B2["Basin 2: MULTI_BARRIER_STEPUP\n+ step_up_tp = 7.0 at 99.92th pct\n+ min_step_up_sol = 180.0 SOL\n+ P(7|5) >= 0.69"]
        B3["Basin 3: REGIME_ADAPTIVE\n+ min_mkt_hit5_24h = 0.04\n+ min_late_buy_share = 0.35\n+ Hawkes order-flow recall"]
        B4["Basin 4: REPUTATION_BREADTH\n+ 0.25 * rep_best_buyer_rate5\n+ 0.015 * rep_known_share\n+ 1-hop burner propagation"]
        B5["Basin 5: ORTHOGONAL_CONSENSUS\n+ S6E10 Pareto score fusion\n+ Miss-recovery E[loss|miss] > -0.75\n+ 5-seed SCRC-I LCB gate"]
    end

    GlobalOpt["Global Optimum (Gold Medal Top 10)\n• 37f CV > +31.38 SOL | 21f Disjoint OOS > +4.00 SOL\n• 14d Official Bot League > +11.44 SOL\n• Worst Single Day >= -2.00 SOL"]

    Floor --> B1 & B2 & B3 & B4 & B5
    B1 & B2 & B3 & B4 & B5 --> GlobalOpt
```

---

## 2. Surgical Requirements

1. **`src/qaggle/policy.py`:**
   - Extend `ReputationPolicyConfig` with `min_mkt_hit5_24h: float | None = None`, `max_curve_exit_share: float | None = None`, `min_a_sol: float = 0.0`, and `min_late_buy_share: float = 0.0`.
   - In `calibrate_policy_thresholds()`, when `cfg.min_mkt_hit5_24h is not None`, compute the trailing-24h resolved 5x hit rate `mkt_rec` over `(mt >= cutoff_ts - 86400) & np.isfinite(mx)` (fallback `0.05` if `< 20` tokens); if `mkt_rec < cfg.min_mkt_hit5_24h`, return `(float("inf"), float("inf"))` so the policy safely sits out cold bear-drought days with zero batch dependence.
   - In `apply_reputation_policy()`, enforce `max_curve_exit_share`, `min_a_sol`, and `min_late_buy_share` when those columns exist on `eval_df`.
2. **`src/qaggle/harness/global_leap.py` & `tools/harness/run_global_leap_harness.py`:**
   - Anchor `root_state` on `EXP-018` (`best_buyer_weight=0.22, max_bundled_buys=2.0, min_mkt_hit5_24h=0.04`).
   - Ensure `apply_structural_kick()` and `build_arm_candidate()` produce **5 distinct `(config, score_expr)` states** across the 5 `AlphaArm` values (never collapsing to identical configs).
3. **`tools/harness/run_tree_search.py`, `tools/loop/neighborhood_search.py`, `tools/loop/merge_champion.py`:**
   - Anchor neighborhood seeds and incumbent comparisons on `EXP-018` (`min_mkt_hit5_24h=0.04`, `max_bundled_buys=2.0`, `best_buyer_weight=0.22`) and add tree branches `BR-G0` (`EXP-018` floor), `BR-G1` (Regime-Gated Conjunctive Step-Up `tp=7`), and `BR-G2` (Regime-Gated S6E10 Consensus).
4. **Unit Tests (`tests/test_global_leap_harness.py` & `tests/test_policy_and_gates.py`):**
   - Assert that `apply_structural_kick()` across all 5 `AlphaArm` values produces 5 distinct `(kicked.config, kicked.score_expr)` pairs (`len(unique_kicks) == 5`), proving `F-29` arm collapse cannot recur.
   - Assert that `calibrate_policy_thresholds()` with `min_mkt_hit5_24h=0.04` returns `inf` when the trailing-24h 5x hit rate is below `4%` and returns the normal quantile threshold when active.

---

## 3. Verification Commands for Flash Models

```bash
# Preferred (when uv is on PATH):
uv run pytest tests/test_global_leap_harness.py tests/test_policy_and_gates.py -v
uv run pytest -q
uv run python tools/harness/run_global_leap_harness.py --dry-run
uv run python tools/checks/check_pitfalls.py --file scratch/submission_baseline.csv
uv run python main.py
```

```bash
# Fallback (in sandboxes without uv on PATH):
PYTHONPATH=src python3 -m py_compile src/qaggle/policy.py src/qaggle/harness/global_leap.py tools/harness/run_global_leap_harness.py tools/harness/run_tree_search.py tools/loop/neighborhood_search.py tools/loop/merge_champion.py
PYTHONPATH=src python3 tests/test_global_leap_harness.py
PYTHONPATH=src python3 main.py
```
