# AI Agent Workflow Suite: Winning *Memecoins Pump or Dump* (`docs/specs/agent_specs/`)

This directory contains the complete operational specifications, master prompts, and surgical micro-task contracts to execute a **Two-Tier AI Quantitative Engineering System** for the Kaggle competition `memecoins-pump-or-dump`.

---

## 1. ELI25 ("Explain Like I'm 25"): Why a Two-Tier Agent Architecture Wins

If you ask a massive frontier reasoning model (e.g., **Gemini Argon / Pro**, **Fable**, **Claude 3.5 Opus**, **OpenAI o1/o3**) to *"write the whole Kaggle pipeline from scratch,"* two bad things happen:
1. It burns tokens typing boilerplate Pandas/Polars syntax and inevitably introduces a subtle temporal leak (like forgetting that a token migrating 20 minutes ago hasn't finished its 1-hour outcome window yet, or using unsigned `sol > 0` as a buy filter).
2. Conversely, if you ask a fast small/medium coding model (**Gemini Flash**, **Claude Haiku**, **GPT-4o-mini**, **Local 8B/70B**) to *"figure out how to beat the leaderboard,"* it lacks the game-theoretic depth to realize that `scale_pos_weight = auto` collapses precision below the `21.3%` break-even hurdle and loses `-21,000` PnL.

**The Solution — Split the Brain from the Hands:**
- **Tier 1: The Frontier Agent (Chief Quantitative Officer & Auditor):** Reasons through asymmetric barrier-option payoffs ($tp \in \{0\} \cup [3, 100]$), designs strict causal DAGs, defines empirical-Bayes shrinkage and conformal risk gates (`SCRC-I`), and audits every `git diff` against the competition's disqualification traps.
- **Tier 2: Small / Medium Models (Tactical Polars & GBDT Engineers):** Pick up a single atomic `TASK_0X_*.md` spec from this folder, write the exact constrained Polars/LightGBM functions, and run the built-in self-tests and `check_pitfalls.py` verifier.

---

## 2. Directory Map & Execution Sequence

| File | Target Audience | Scope & What Was Upgraded |
|---|---|---|
| [`FRONTIER_AGENT_PLAYBOOK.md`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/docs/specs/agent_specs/FRONTIER_AGENT_PLAYBOOK.md) | **Tier 1 Frontier Models** (Argon / Fable / Opus / o1) | **4 Copy-Paste Master Prompts:** (1) Asymmetric Barrier Payoff & Dual-Critic EV Math, (2) Causal Microstructure & Cross-Venue Alpha DAG, (3) Out-of-the-Box Research Alpha (Hawkes, PPMI Spectral Cabal Graph, Competing-Risks Survival, SCRC-I), and (4) Zero-Tolerance DQ Code Auditor. |
| [`TASK_01_FIX_DIRECTION_AND_BUY_SELL_BUG.md`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/docs/specs/agent_specs/TASK_01_FIX_DIRECTION_AND_BUY_SELL_BUG.md) | **Tier 2 Worker Models** (Flash / Haiku / 4o-mini) | Fixes the unsigned `sol >= 0` bug and `WSOL` base-token inversion in `src/qaggle/features.py` **and** `tools/eval/experiments/exp004_rep.py`, adds `"direction"` and `"base_token"` to `build_day()` parquet column readers, separates `failed == 1` curve swaps, removes leaked `_curve_last_ts`, and fixes `is_test = 1`. |
| [`TASK_02_BUILD_CAUSAL_WALLET_REPUTATION.md`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/docs/specs/agent_specs/TASK_02_BUILD_CAUSAL_WALLET_REPUTATION.md) | **Tier 2 Worker Models** (Flash / Haiku / 4o-mini) | Builds `src/qaggle/reputation.py` over the full 38,448-token history (`train_archive.csv + train.csv`), enforcing **both** the 1-hour outcome resolution lag (`mt_past + 3600 <= mt_curr`) **and** the 2-hour day-boundary embargo (`mt_past <= day_start - 7200`), with Empirical-Bayes prior shrinkage for creators and top-15 first-minute AMM buyers. |
| [`TASK_03_TWO_STAGE_LIGHTGBM_CASCADE.md`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/docs/specs/agent_specs/TASK_03_TWO_STAGE_LIGHTGBM_CASCADE.md) | **Tier 2 Worker Models** (Flash / Haiku / 4o-mini) | Adds `pnl_vectorized` to `src/qaggle/metric.py` and implements `tools/eval/cascade_model.py`: a 5-seed averaged two-stage survival cascade (`P(alive) * P(hit | alive)`) that caches Stage-1 predictions across `tp` sweeps and calibrates the scalar hurdle $\tau$ strictly on trailing resolved training days. |
| [`TASK_04_SELF_CONTAINED_KAGGLE_NOTEBOOK.md`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/docs/specs/agent_specs/TASK_04_SELF_CONTAINED_KAGGLE_NOTEBOOK.md) | **Tier 2 Worker Models** (Flash / Haiku / 4o-mini) | Implements a complete, self-contained `notebooks/pipelines/submission_pipeline.py` that resolves both `/kaggle/input/competitions/memecoins-pump-or-dump` and flat/partitioned (`trades/day=...`) parquets, trains inside the 1-hour / 4-CPU-core budget, and writes an atomic `submission.csv` with fallback protection. |
| [`TASK_05_FRONTIER_RESEARCH_ALPHA_MODULES.md`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/docs/specs/agent_specs/TASK_05_FRONTIER_RESEARCH_ALPHA_MODULES.md) | **Tier 2 Worker Models** (Flash / Haiku / 4o-mini) | Implements the 5 research-paper-backed frontier upgrades: (1) Cross-Venue Curve-to-AMM Inventory Exit (`curve_inventory_exit_share`), (2) Constant-Product AMM Physics (`pool_sol_needed_5x`), (3) $O(N)$ Recursive Bivariate Hawkes Order-Flow Potentials, (4) Sparse PPMI + `TruncatedSVD` Cabal `wallet_student`, and (5) Dual-Estimator Consensus with `SCRC-I` Cohort Guard. |

---

## 3. End-to-End Two-Tier Execution Architecture (Mermaid)

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant Frontier as Tier 1: Frontier Brain<br/>(Argon / Fable / Opus / o1)
    participant Worker as Tier 2: Tactical Worker<br/>(Flash / Haiku / 4o-mini)
    participant Harness as Local Verification Gate<br/>(pytest + check_pitfalls + 16-fold WF)

    User->>Frontier: Run Master Prompts 1-3 (FRONTIER_AGENT_PLAYBOOK.md)
    Frontier-->>User: Validates mathematical invariants & selects next TASK_0X_*.md
    User->>Worker: Assigns atomic spec (TASK_01 -> TASK_02 -> TASK_03 -> TASK_04 -> TASK_05)
    Worker->>Worker: Implements exact Polars / LightGBM code within file boundaries
    Worker->>Harness: Runs unit test + check_submission.py + check_pitfalls.py
    Harness-->>Worker: Pass / Fail + Walk-Forward 16-Fold PnL Table
    Worker-->>User: Returns git diff + runtime + 16-fold metrics
    User->>Frontier: Paste git diff into Master Prompt 4 (DQ Auditor)
    Frontier-->>User: Audits batch invariance, 2h embargo & seed stability -> Approves Promotion
```

---

## 4. Environment & Command Execution Note (Avoiding Exit Code 127)

Depending on how your shell or subagent runner invokes commands:
- **Preferred (when `uv` is on `PATH`):**
  ```bash
  uv run python tools/eval/metric.py --selftest
  uv run pytest
  uv run python tools/checks/check_submission.py --file scratch/submission_baseline.csv
  uv run python tools/checks/check_pitfalls.py --file scratch/submission_baseline.csv
  ```
- **Fallback (in subagent sandboxes where `uv` is not on the default `PATH`):**
  ```bash
  PYTHONPATH=src python3 tools/eval/metric.py --selftest
  PYTHONPATH=src python3 tools/checks/check_submission.py --file scratch/submission_baseline.csv
  PYTHONPATH=src python3 tools/checks/check_pitfalls.py --file scratch/submission_baseline.csv
  ```
Every `TASK_0X_*.md` file in this directory includes both command forms so automated verification never fails with `Exit code 127`.
