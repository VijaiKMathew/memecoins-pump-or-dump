# Autonomous Worker Execution Runbook (Flash / Haiku / Qwen Tier)

**Created:** 2026-10-29  
**Last updated:** 2026-10-29  
**Version:** 2.0  

This runbook guides small and medium AI coding models (**Gemini 2.5 Flash, Gemini 2.0 Flash, Claude Haiku, Qwen 2.5 Coder**) through deterministic, low-token execution of atomic task specifications (`docs/specs/agent_specs/TASK_01_*.md` – `TASK_07_*.md`) and Global Leap harness experiments.

---

## 1. Context-Window Discipline (The 3-File Rule)

Flash models achieve maximum speed and zero hallucination when they restrict their context window strictly to **3 files per task**:
1. **The Assigned Task Specification** (`docs/specs/agent_specs/TASK_0X_*.md` or `tasks/SYSTEM_CONTRACT.md`).
2. **The Target Module** (e.g., `src/qaggle/policy.py`, `src/qaggle/reputation.py`, `src/qaggle/ev_engine.py`).
3. **The Standalone Test Oracle** (e.g., `tests/test_policy_and_gates.py`, `tests/test_alpha_modules.py`).

> [!IMPORTANT]
> **What Flash Models Must NEVER Do:**
> - Never run recursive searches (`rglob`) across `data/competition/` (18.5 GB of raw swap parquets).
> - Never modify raw files under `data/competition/`.
> - Never weaken or delete assertions in `tests/` or `tools/checks/promotion_gate.py`.
> - Never invoke bare `python` or `python3` — always use `uv run python` and `uv run pytest`.

---

## 2. The 5-Step Flash TDD Execution Loop

```mermaid
flowchart LR
    S1["1. Read Task Spec<br/>(TASK_01 .. TASK_07)"] --> S2["2. Run Baseline Oracle<br/>(uv run pytest)"]
    S2 --> S3["3. Surgical Edit<br/>(Causal & Batch-Invariant)"]
    S3 --> S4["4. Re-Run Test Suite<br/>(100% Green Required)"]
    S4 --> S5["5. Run Global Leap & Gates<br/>(two_window_gate + merge_champion)"]
```

### Step 1: Pre-Flight Oracle Execution
Run the assigned test oracle to inspect baseline behavior:
```bash
uv run pytest tests/test_policy_and_gates.py tests/test_alpha_modules.py -v
```

### Step 2: Surgical Modification
1. Edit **only** the `Target File(s)` listed in the task spec.
2. Ensure `from __future__ import annotations` is present and all functions carry type annotations.
3. Preserve causal cutoffs (`mt_past <= min(mt_curr - 3600, day_start - 7200)`) and one-token-one-decision batch invariance.

### Step 3: TDD Green Loop
Re-run the full unit test suite until 100% pass with exit code `0`:
```bash
uv run pytest
```

### Step 4: Global Leap & Two-Window Gate Verification
Verify that the candidate escapes local optima and passes both disjoint windows:
```bash
uv run python tools/harness/run_global_leap_harness.py --cycles 5
uv run python tools/loop/merge_champion.py
uv run python tools/checks/check_pitfalls.py --file scratch/submission_baseline.csv
```

### Step 5: Completion Output
When all checks return exit code `0`, output:
```text
TASK_COMPLETED_SUCCESSFULLY
- Task ID: TASK_0X
- Target File(s): <path>
- Oracle Status: PASS
- Two-Window Gate: PASS
- Measured 37f CV / 21f OOS PnL: <values>
```
