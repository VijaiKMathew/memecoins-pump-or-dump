# AI Agent Workflow Suite: Winning *Memecoins Pump or Dump* (`docs/specs/agent_specs/`)
> **Current state:** see [`docs/status/CURRENT_STATE.md`](../../status/CURRENT_STATE.md) — champion (`EXP-018`), evidence, ranked roadblocks, and the 5-Basin Global Optima roadmap. Where this document disagrees with `CURRENT_STATE.md`, `CURRENT_STATE.md` wins.


This directory contains the complete operational specifications, master prompts, and surgical micro-task contracts to execute a **Two-Tier AI Quantitative Engineering System** (`Architect & Bricklayer`) for the Kaggle competition `memecoins-pump-or-dump`.

---

## 1. ELI25 ("Explain Like I'm 25"): Why a Two-Tier Agent Architecture Wins

If you ask a massive frontier reasoning model (e.g., **Gemini Argon / Pro**, **Fable**, **Claude 3.5 Opus**, **OpenAI o1/o3**) to *"write the whole Kaggle pipeline from scratch,"* two bad things happen:
1. It burns tokens typing boilerplate Pandas/Polars syntax and inevitably introduces a subtle temporal leak (like forgetting that a token migrating 20 minutes ago hasn't finished its 1-hour outcome window yet, or using unsigned `sol > 0` as a buy filter).
2. Conversely, if you ask a fast small/medium coding model (**Gemini Flash**, **Claude Haiku**, **GPT-4o-mini**, **Qwen 2.5 Coder**) to *"figure out how to beat the leaderboard,"* it lacks the game-theoretic depth to realize that `scale_pos_weight = auto` collapses precision below the `21.3%` break-even hurdle and loses `-21,000` PnL, or that mutating all 5 search arms to the same configuration traps the optimizer in a single-window local optimum (`F-29`).

**The Solution — Split the Brain from the Hands:**
- **Tier 1: The Frontier Agent (Chief Quantitative Officer & Auditor):** Reasons through asymmetric barrier-option payoffs ($tp \in \{0\} \cup [3, 100]$), designs strict causal DAGs, defines empirical-Bayes shrinkage and conformal risk gates (`SCRC-I`), formulates the **5 Non-Collapsing Global Optima Basins**, and audits every `git diff` against the 29 failure modes in `docs/status/FAILURE_ATLAS.md`.
- **Tier 2: Small / Medium Flash Models (Tactical Polars & GBDT Engineers):** Pick up a single atomic `TASK_0X_*.md` spec (`TASK_01` through `TASK_08`) from this folder, write the exact constrained Polars/LightGBM/NumPy functions within explicit 3-file boundaries (`tasks/SYSTEM_CONTRACT.md` & `tasks/RUNBOOK_WORKER.md`), and run the built-in self-tests and gates.

---

## 2. Directory Map & Execution Sequence (`TASK_01` – `TASK_08`)

| File | Target Model Tier | Scope & What Is Implemented |
|---|---|---|
| [`FRONTIER_AGENT_PLAYBOOK.md`](FRONTIER_AGENT_PLAYBOOK.md) | **Tier 1 Frontier Models** (Argon / Fable / Opus / o1) + **Tier 2 Flash Dispatcher** | **4 Copy-Paste Master Prompts to win Gold Medal (> +31.38 PnL Kaggle / > +11.44 PnL Bot League)** + **Copy-Paste Flash Worker Dispatch Prompts** for `TASK_01` through `TASK_08`. |
| [`TASK_01_FIX_DIRECTION_AND_BUY_SELL_BUG.md`](TASK_01_FIX_DIRECTION_AND_BUY_SELL_BUG.md) | **Tier 2 Flash Models** (Gemini Flash / Haiku / Qwen) | Fixes the unsigned `sol >= 0` bug and `WSOL` base-token inversion in `src/qaggle/features.py` and `tools/eval/experiments/exp004_rep.py`, separates `failed == 1` curve swaps, fixes `F-25` non-creator buyer share normalization (`rep_wshare_rate5`), removes leaked `_curve_last_ts`, and sets `is_test = 1` on test rows. |
| [`TASK_02_BUILD_CAUSAL_WALLET_REPUTATION.md`](TASK_02_BUILD_CAUSAL_WALLET_REPUTATION.md) | **Tier 2 Flash Models** (Gemini Flash / Haiku / Qwen) | Builds `src/qaggle/reputation.py` over the full 38,828-token history (`train_archive.csv + train.csv`), enforcing **both** the 1-hour outcome resolution lag (`mt_past + 3600 <= mt_curr`) **and** the 2-hour day-boundary embargo (`mt_past <= day_start - 7200`), with Empirical-Bayes prior shrinkage for creators and first-minute AMM buyers. |
| [`TASK_03_TWO_STAGE_LIGHTGBM_CASCADE.md`](TASK_03_TWO_STAGE_LIGHTGBM_CASCADE.md) | **Tier 2 Flash Models** (Gemini Flash / Haiku / Qwen) | Adds `pnl_vectorized` to `src/qaggle/metric.py` and implements `tools/eval/cascade_model.py`: a 5-seed averaged two-stage survival cascade (`P(alive) * P(hit | alive)`) that caches Stage-1 predictions across `tp` sweeps and calibrates the scalar hurdle $\tau$ strictly on trailing resolved training days. |
| [`TASK_04_SELF_CONTAINED_KAGGLE_NOTEBOOK.md`](TASK_04_SELF_CONTAINED_KAGGLE_NOTEBOOK.md) | **Tier 2 Flash Models** (Gemini Flash / Haiku / Qwen) | Implements a complete, self-contained `notebooks/pipelines/submission_pipeline.py` and `notebooks/kernels/reputation_policy.py` that resolve `/kaggle/input/competitions/memecoins-pump-or-dump` and flat/partitioned parquets, train inside the 1-hour / 4-CPU-core budget, and write an atomic `submission.csv` with all-zero fallback protection. |
| [`TASK_05_FRONTIER_RESEARCH_ALPHA_MODULES.md`](TASK_05_FRONTIER_RESEARCH_ALPHA_MODULES.md) | **Tier 2 Flash Models** (Gemini Flash / Haiku / Qwen) | Implements the 5 research-backed frontier upgrades: (1) Cross-Venue Curve-to-AMM Inventory Exit (`curve_inventory_exit_share`, `amm_fresh_capital_ratio`), (2) Constant-Product AMM Physics (`pool_sol_needed_5x`, `ballistic_arrival_ratio_5x`, `quote_reserve_depletion_rate`), (3) $O(N)$ Recursive Bivariate Hawkes Potentials (`hawkes_whale_to_retail_excite`), (4) Sparse PPMI + `TruncatedSVD` Cabal `wallet_student`, and (5) Dual-Estimator Consensus with `SCRC-I` Cohort Guard. |
| [`TASK_06_GOLD_MEDAL_REGIME_BURNER_AND_EVT_UPGRADE.md`](TASK_06_GOLD_MEDAL_REGIME_BURNER_AND_EVT_UPGRADE.md) | **Tier 2 Flash Models** (Gemini Flash / Haiku / Qwen) | **Gold Medal Top-10 Upgrade Spec (> +31.38 PnL):** Implements discrete causal 24h regime gating (`min_mkt_hit5_24h=0.04`) and `regime_conditioned_threshold`, 1-hop burner Sybil reputation propagation (`propagate_burner_reputation`), Extreme Value Theory (`EVT`) Generalized Pareto (`GPD`) tail survival (`fit_evt_gpd_tail`, `gpd_tail_survival`), competing-risks step-up (`estimate_competing_risks_hazards`, `competing_risks_step_up_tp`), joint monotonic Platt scaling (`fit_platt_monotonic`), and 5-seed epistemic / PAC `SCRC-I` gates (`scrc_i_seed_gate`, `calibrate_scrc_i_pac_threshold`). |
| [`TASK_07_ZERO_DQ_26_POINT_AUDIT_FIXES.md`](TASK_07_ZERO_DQ_26_POINT_AUDIT_FIXES.md) | **Tier 2 Flash Models** (Gemini Flash / Haiku / Qwen) | **Failure Atlas Remediation Spec:** Fixes `F-23` least-squares `_platt` regression in `tools/eval/wf_rep.py` and `tools/eval/wf_stage2.py`, `F-25` silent zero `rep_wshare_rate5` buyer-share normalization in `tools/eval/experiments/exp004_rep.py`, `F-20` reverted curve swap filtering in Hawkes `_event_stream` (`src/qaggle/features.py`), and `is_test = 1` tagging across `wf_fast.py`, `full_pipeline.py`, and `rep_sensitivity.py`. |
| [`TASK_08_GLOBAL_OPTIMA_MULTI_PILLAR_BREAKTHROUGH.md`](TASK_08_GLOBAL_OPTIMA_MULTI_PILLAR_BREAKTHROUGH.md) | **Tier 2 Flash Models** (Gemini Flash / Haiku / Qwen) | **Non-Collapsing 5-Basin Global Optima Spec (`F-29` Fix):** Wires `min_mkt_hit5_24h`, `max_curve_exit_share`, `min_a_sol`, and `min_late_buy_share` into `src/qaggle/policy.py`, anchors all search harnesses on the certified `EXP-018` floor (`+26.06` CV / `+2.40` disjoint OOS), and separates the 5 `AlphaArm` structural kicks into distinct, non-collapsing global basins. |

---

## 3. End-to-End Two-Tier Execution Architecture (Mermaid)

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant Frontier as Tier 1: Frontier Brain<br/>(Argon / Fable / Opus / o1)
    participant Worker as Tier 2: Flash Worker<br/>(Gemini Flash / Haiku / Qwen)
    participant Harness as Local Verification Gate<br/>(pytest + two_window_gate + 37f/21f WF)

    User->>Frontier: Run Master Prompts 1-3 (FRONTIER_AGENT_PLAYBOOK.md)
    Frontier-->>User: Validates mathematical invariants & selects TASK_01..TASK_08
    User->>Worker: Assigns atomic spec (TASK_01 .. TASK_08) under 3-file rule
    Worker->>Worker: Implements exact Polars / LightGBM / NumPy code within file boundaries
    Worker->>Harness: Runs pytest + check_submission + check_pitfalls + run_global_leap_harness
    Harness-->>Worker: Pass / Fail + Walk-Forward 37-Fold CV & 21-Fold Disjoint OOS PnL Table
    Worker-->>User: Returns git diff + runtime + two-window metrics
    User->>Frontier: Paste git diff into Master Prompt 4 (29-Point DQ & Anti-Collapse Auditor)
    Frontier-->>User: Audits batch invariance, 2h embargo, arm diversity & disjoint OOS -> Approves Promotion
```

---

## 4. Copy-Paste Flash Model Runner Prompt (Universal Template)

When assigning any `TASK_0X_*.md` file in this directory to a **Flash model**, paste this exact prompt:

```markdown
Read `docs/specs/agent_specs/TASK_08_GLOBAL_OPTIMA_MULTI_PILLAR_BREAKTHROUGH.md` (and `tasks/SYSTEM_CONTRACT.md`) in full.
Execute every step strictly within the listed Target Files:
1. Do not modify any file outside the Target Files list.
2. Preserve all causal cutoffs (`mt_past <= min(mt_curr - 3600, day_start - 7200)`), discrete 24h regime gating (`min_mkt_hit5_24h=0.04`), WSOL base-token inversions, `failed == 0` filters, non-collapsing 5-arm diversity (`F-29`), and one-token-one-decision batch invariance.
3. Run the verification commands in Section 3 of the spec and report the exact output and `git diff --stat`.
```

---

## 5. Environment & Command Execution Note (Avoiding Exit Code 127)

Depending on how your shell or subagent runner invokes commands:
- **Preferred (when `uv` is on `PATH`):**
  ```bash
  uv run python tools/eval/metric.py --selftest
  uv run pytest
  uv run python tools/checks/check_submission.py --file scratch/submission_baseline.csv
  uv run python tools/checks/check_pitfalls.py --file scratch/submission_baseline.csv
  uv run python tools/harness/run_global_leap_harness.py --cycles 6
  uv run python tools/eval/subgroup_diagnostics.py
  uv run python tools/loop/neighborhood_search.py --max-evals 18
  uv run python tools/loop/merge_champion.py
  uv run python main.py
  ```
- **Fallback (in subagent sandboxes where `uv` is not on the default `PATH`):**
  ```bash
  PYTHONPATH=src python3 -m py_compile src/qaggle/*.py tools/eval/*.py notebooks/kernels/*.py
  PYTHONPATH=src python3 tools/checks/check_pitfalls.py --file scratch/submission_baseline.csv
  PYTHONPATH=src python3 main.py
  ```
Every `TASK_0X_*.md` file in this directory includes both command forms so automated verification never fails with `Exit code 127`.
