# Autonomous Worker System Contract (Flash / Haiku / Qwen Execution Tier)

**Created:** 2026-10-29  
**Last updated:** 2026-10-31  
**Version:** 3.0 (Global Optima & Anti-Collapse Edition)  

This contract defines the immutable rules, baseline metrics, non-collapsing basin-hopping laws, command patterns, and verification standards for small and medium execution agents (**Gemini 2.5 Flash, Gemini 2.0 Flash, Claude Haiku, Qwen 2.5 Coder**) operating on `memecoins-pump-or-dump` under the **Architect & Bricklayer** workflow (synthesized from `kaggle/quantum-circuit` and `kaggle/playground-series-s6e10`).

---

## 1. Current Champion Baseline & Global Optima Breakthrough Targets

* **Current Promoted Champion (Certified Two-Window Safe Floor):** `rep_buyer_regime_bundle_gated_tp5` (`EXP-018`, `CHAMPION.json`):
  * **37-Fold Embargoed Walk-Forward PnL:** **`+26.06 SOL`** (49 takes / 12 hits, `24.49%` precision, worst day **`-2.00 SOL`**).
  * **21-Fold Disjoint Earlier OOS PnL (`2026-08-30 → 09-19`):** **`+2.40 SOL`** (7 takes / 2 hits, `28.57%` precision, worst day **`-1.00 SOL`**, flips previous `-31.29 / -22.79 SOL` failure).
  * **Causal Gating Floor:** Gated by discrete trailing 24h market activity rate (`rec_r >= 0.04`, `min_mkt_hit5_24h=0.04`) and anti-Sybil Jito bundle filter (`bundled_buys_count <= 2.0`).
  * **Kernel:** `notebooks/published/reputation_policy_cascade.ipynb` / `notebooks/kernels/reputation_policy.py` (51.1s execution time, byte-identical).
* **Why `EXP-018` Is a Local Optimum Floor & How We Break Through to the Global Optimum (Gold Medal > +31.38 SOL Kaggle / > +11.44 SOL 14d Bot League):**
  * **Basin 1 (`SYBIL_BUNDLE_GATE` + Inventory Exit):** Combine `bundled_buys_count <= 2.0` with cross-venue bonding-curve exit exclusion (`curve_inventory_exit_share <= 0.25`) and negative creator rug veto (`creator_rug_rate_shrunk <= 0.55`).
  * **Basin 2 (`MULTI_BARRIER_STEPUP`):** Anchor on `min_mkt_hit5_24h=0.04` and step up from `tp = 5` (`+3.70`) to `tp = 7` (`+5.70`) or `tp = 10` (`+8.70`) on deep liquidity pools (`a_sol >= 180 SOL`, `score >= 99.92th` pct) where calibrated continuation $P(\ge 7x \mid \ge 5x) \ge 0.69$.
  * **Basin 3 (`REGIME_ADAPTIVE` + Flow Recall):** Pair the discrete 24h regime gate (`min_mkt_hit5_24h=0.04`) with late-minute AMM order-flow acceleration (`a_late_buy_share >= 0.35` & `hawkes_whale_to_retail_excite`) to convert dormant active-regime days into high-precision takes.
  * **Basin 4 (`REPUTATION_BREADTH`):** Full-participant 30d entry-minute buyer scoring + 1-hop seed/co-buy burner propagation (`propagate_burner_reputation`) + known-share confidence bonus (`+ 0.015 * rep_known_share`).
  * **Basin 5 (`ORTHOGONAL_CONSENSUS`):** S6E10-style multi-pillar consensus fusing distinct Pareto-optimal score expressions + conditional miss-recovery regression ($\mathbb{E}[\text{loss}\mid\text{miss}] > -0.75$) + 5-seed `SCRC-I` LCB gate.

### Assigned Flash Worker Task Queue (`docs/specs/agent_specs/`)

| Task ID | Spec File | Target File(s) | Assigned Test Oracle | Target Invariant / Lift |
| :--- | :--- | :--- | :--- | :--- |
| **`TASK_01`** | `docs/specs/agent_specs/TASK_01_FIX_DIRECTION_AND_BUY_SELL_BUG.md` | `src/qaggle/features.py` | `tests/test_integrity.py` | Unsigned `sol`, WSOL inversion, `failed == 0` separation |
| **`TASK_02`** | `docs/specs/agent_specs/TASK_02_BUILD_CAUSAL_WALLET_REPUTATION.md` | `src/qaggle/reputation.py` | `tests/test_reputation.py` | 1h resolution lag + 2h day embargo + EB shrinkage |
| **`TASK_03`** | `docs/specs/agent_specs/TASK_03_TWO_STAGE_LIGHTGBM_CASCADE.md` | `src/qaggle/metric.py`, `tools/eval/cascade_model.py` | `tests/test_metric.py` | Vectorized PnL + 5-seed Stage-1 cached cascade |
| **`TASK_04`** | `docs/specs/agent_specs/TASK_04_SELF_CONTAINED_KAGGLE_NOTEBOOK.md` | `notebooks/pipelines/submission_pipeline.py`, `notebooks/kernels/reputation_policy.py` | `tests/test_submission_pipeline.py` | Self-contained 30d bot script + atomic `.tmp` fallback |
| **`TASK_05`** | `docs/specs/agent_specs/TASK_05_FRONTIER_RESEARCH_ALPHA_MODULES.md` | `src/qaggle/features.py`, `src/qaggle/ev_engine.py` | `tests/test_alpha_modules.py` | Cross-venue exit, AMM physics, $O(N)$ Hawkes, PPMI SVD |
| **`TASK_06`** | `docs/specs/agent_specs/TASK_06_GOLD_MEDAL_REGIME_BURNER_AND_EVT_UPGRADE.md` | `src/qaggle/reputation.py`, `src/qaggle/ev_engine.py`, `src/qaggle/policy.py` | `tests/test_alpha_modules.py`, `tests/test_policy_and_gates.py` | Discrete 24h regime gate, burner propagation, EVT GPD, step-up `tp=7` |
| **`TASK_07`** | `docs/specs/agent_specs/TASK_07_ZERO_DQ_26_POINT_AUDIT_FIXES.md` | `tools/eval/wf_*.py`, `src/qaggle/features.py` | `tests/test_integrity.py` | Logistic Platt (`F-23`), order-invariant Hawkes (`F-21`) |
| **`TASK_08`** | `docs/specs/agent_specs/TASK_08_GLOBAL_OPTIMA_MULTI_PILLAR_BREAKTHROUGH.md` | `src/qaggle/policy.py`, `src/qaggle/harness/global_leap.py`, `tools/harness/run_global_leap_harness.py` | `tests/test_global_leap_harness.py`, `tests/test_policy_and_gates.py` | Non-collapsing 5-Basin Global Optima search (`F-29` fix) + `EXP-018` floor |

---

## 2. Environment & Command Invariants

1. **Interpreter Rule**:
   - **Always** execute Python commands through `uv run python` (or `uv run pytest`).
   - **Never** invoke bare `python3`, `python`, or system `pip`.
2. **Strict File Boundary Scope**:
   - Modify **only** the target file(s) specified in your assigned task spec.
   - Never scan or modify `data/competition/` directly; always load cached features through `qaggle.dataset.load_dataset()` (which enforces `(mint, mt)` deduplication).
3. **Type Annotations**:
   - All Python modules must start with `from __future__ import annotations` and include type hints on arguments and return values.

---

## 3. Binding Competition & Disqualification Guardrails (`F-01` – `F-29`)

- **One-Token-One-Decision Batch Invariance (`F-01`, `F-08`, `F-22`)**:
  - Never rank test tokens against each other, take test-day quantiles, or apply a daily take budget (`decide_budget` is illegal in submissions). Removing 20 rows from `test.csv` must leave every surviving token's `tp` 100% identical (`tools/checks/check_batch_invariance.py`).
- **Strict Causal Cutoffs (`F-03`, `F-06`)**:
  - Every historical wallet/creator lookup must enforce `mt_past <= min(mt_current - 3600, day_start - 7200)`.
- **Microstructure Sign & Tie Invariants (`F-20`, `F-21`)**:
  - `sol` is always unsigned (`sol >= 0`); classify buys/sells using `direction` and invert when `base_token == WSOL`. Exclude `failed != 0` curve swaps from volume/price sums.
  - Never use `.shift(1)` over tied timestamps (`ts_rel == 0.0`); use closed-form self-exclusion (`cum_sum() - own_term`).
- **Anti-Collapse & Two-Window Guardrails (`F-28`, `F-29`)**:
  - Never let the 5 `AlphaArm` structural kicks collapse into the same `(config, score_expr)` state (`F-29`). Every arm must explore a distinct orthogonal basin while preserving the `EXP-018` safe floor (`min_mkt_hit5_24h=0.04`, `max_bundled_buys=2.0`).
- **Falsified Dead-Ends (NEVER Reopen)**:
  1. Do **not** train uncalibrated 87-feature logloss GBDT blends as the primary tail selector (dilutes 5x tail precision from 24.5% down to 13.8%).
  2. Do **not** use `scale_pos_weight = auto` or least-squares Platt scaling in probability space (`F-23`; always use `qaggle.ev_engine.fit_platt`).
  3. Do **not** use un-gated continuous `regime_adaptive=True` threshold scaling without the discrete `min_mkt_hit5_24h >= 0.04` floor (scored `-7.35` on the disjoint window in `EXP-017`).
  4. Do **not** promote any policy on a single window without passing `tools/checks/two_window_gate.py` across both the recent 37-fold window and the disjoint earlier 21-fold OOS window (`2026-08-30 → 09-19`).

---

## 4. Autonomous 5-Step Flash TDD Loop

1. **Read Only Assigned Files**: Read your assigned task spec, the target file(s), and the test oracle file.
2. **Run Baseline Oracle**: Execute `uv run pytest <test_oracle_file> -v`.
3. **Apply Surgical Edit**: Implement the exact mathematical specification within the target file(s).
4. **Verify Green Oracle & Repository Gates**:
   ```bash
   uv run pytest
   uv run python tools/checks/check_pitfalls.py --file scratch/submission_baseline.csv
   uv run python tools/checks/check_batch_invariance.py
   uv run python tools/harness/run_global_leap_harness.py --dry-run
   ```
5. **Emit Completion Signal**: Once all commands exit `0`, output `TASK_COMPLETED_SUCCESSFULLY` and stop.
