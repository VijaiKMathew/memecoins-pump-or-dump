# Autonomous Worker System Contract (Flash / Haiku / Qwen Execution Tier)

**Created:** 2026-10-29  
**Last updated:** 2026-10-29  
**Version:** 2.0  

This contract defines the immutable rules, baseline metrics, command patterns, and verification standards for small and medium execution agents (**Gemini 2.5 Flash, Gemini 2.0 Flash, Claude Haiku, Qwen 2.5 Coder**) operating on `memecoins-pump-or-dump` under the **Architect & Bricklayer** workflow (synthesized from `kaggle/quantum-circuit` and `kaggle/playground-series-s6e10`).

---

## 1. Current Champion Baseline & Global Leap Targets

* **Current Promoted Champion:** `rep_buyer_regime_bundle_gated_tp5` (`EXP-018`, `CHAMPION.json`):
  * **37-Fold Embargoed Walk-Forward PnL:** **`+26.06 SOL`** (49 takes / 12 hits, `24.49%` precision, worst day **`-2.00 SOL`**).
  * **21-Fold Disjoint Earlier OOS PnL:** **`+2.40 SOL`** (7 takes / 2 hits, `28.57%` precision, worst day **`-1.00 SOL`**, flips previous `-31.29 SOL` failure).
  * **Causal Gating:** Gated by trailing 24h market activity rate (`rec_r >= 0.04`) and anti-Sybil bundle filter (`bundled_buys_count <= 2.0`).
  * **Kernel:** `notebooks/published/reputation_policy_cascade.ipynb` / `notebooks/kernels/reputation_policy.py` (51.1s execution time, byte-identical).
* **Global Leap Frontier to Gold Medal (> +31.38 SOL):**
  * **Conjunctive Multi-Barrier Step-Up (`tp = 7` & `tp = 10`):** Target high-liquidity tokens (`a_sol >= 150 SOL`) where conditional continuation probability $P(\ge 7x \mid \ge 5x) \ge 0.65$ to extract $+5.70$ SOL per hit without diluting precision.
  * **Burner Sybil Graph Propagation (`AlphaArm.REPUTATION_BREADTH`):** 1-hop seed wallet link propagation (`propagate_burner_reputation`) to unmask rotating smart wallets on active days.
  * **Negative Creator Reputation (`R3`):** Absolute deployer exclusion filter for creators with chronic rug records.

### Assigned Flash Worker Task Queue (`docs/specs/agent_specs/`)

| Task ID | Spec File | Target File(s) | Assigned Test Oracle | Target Invariant / Lift |
| :--- | :--- | :--- | :--- | :--- |
| **`TASK_01`** | `docs/specs/agent_specs/TASK_01_FIX_DIRECTION_AND_BUY_SELL_BUG.md` | `src/qaggle/features.py` | `tests/test_integrity.py` | Unsigned `sol`, WSOL inversion, `failed == 0` separation |
| **`TASK_02`** | `docs/specs/agent_specs/TASK_02_BUILD_CAUSAL_WALLET_REPUTATION.md` | `src/qaggle/reputation.py` | `tests/test_reputation.py` | 1h resolution lag + 2h day embargo + EB shrinkage |
| **`TASK_05`** | `docs/specs/agent_specs/TASK_05_FRONTIER_RESEARCH_ALPHA_MODULES.md` | `src/qaggle/features.py`, `src/qaggle/ev_engine.py` | `tests/test_alpha_modules.py` | Cross-venue exit, AMM physics, $O(N)$ Hawkes, PPMI SVD |
| **`TASK_06`** | `docs/specs/agent_specs/TASK_06_GOLD_MEDAL_REGIME_BURNER_AND_EVT_UPGRADE.md` | `src/qaggle/reputation.py`, `src/qaggle/ev_engine.py`, `src/qaggle/policy.py` | `tests/test_alpha_modules.py`, `tests/test_policy_and_gates.py` | Regime-conditioned threshold, burner propagation, EVT GPD, step-up `tp=7` |
| **`TASK_07`** | `docs/specs/agent_specs/TASK_07_ZERO_DQ_26_POINT_AUDIT_FIXES.md` | `tools/eval/wf_*.py`, `src/qaggle/features.py` | `tests/test_integrity.py` | Logistic Platt (`F-23`), order-invariant Hawkes (`F-21`) |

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

## 3. Binding Competition & Disqualification Guardrails (`F-01` – `F-26`)

- **One-Token-One-Decision Batch Invariance (`F-01`, `F-08`, `F-22`)**:
  - Never rank test tokens against each other, take test-day quantiles, or apply a daily take budget (`decide_budget` is illegal in submissions). Removing 20 rows from `test.csv` must leave every surviving token's `tp` 100% identical (`tools/checks/check_batch_invariance.py`).
- **Strict Causal Cutoffs (`F-03`, `F-06`)**:
  - Every historical wallet/creator lookup must enforce `mt_past <= min(mt_current - 3600, day_start - 7200)`.
- **Microstructure Sign & Tie Invariants (`F-20`, `F-21`)**:
  - `sol` is always unsigned (`sol >= 0`); classify buys/sells using `direction` and invert when `base_token == WSOL`. Exclude `failed != 0` curve swaps from volume/price sums.
  - Never use `.shift(1)` over tied timestamps (`ts_rel == 0.0`); use closed-form self-exclusion (`cum_sum() - own_term`).
- **Falsified Dead-Ends (NEVER Reopen)**:
  1. Do **not** train uncalibrated 87-feature logloss GBDT blends as the primary tail selector (dilutes 5x tail precision from 23.6% down to 13.8%).
  2. Do **not** use `scale_pos_weight = auto` or least-squares Platt scaling in probability space (`F-23`; always use `qaggle.ev_engine.fit_platt`).
  3. Do **not** promote any policy on a single window without passing `tools/checks/two_window_gate.py` across both the recent window and the disjoint earlier OOS window.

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
