# Memecoins Pump-or-Dump: Deep Learning, Time-Series & AI Agent Pipeline Hardening

**Date:** 2026-11-14  
**Project:** `memecoins-pump-or-dump`  
**Status:** Hardened, Guardrailed & Verified  

---

## 1. Executive Summary & Project-Specific Failure Modes

In temporal crypto and memecoin prediction, the most insidious failure mode is **temporal lookahead bias and one-token-one-decision violations**. Unlike static tabular datasets, financial and crypto time-series exhibit extreme non-stationarity, regime shifts, and lookahead leakage.

### Key Traps Identified & Audited in this Codebase:
1. **Module Import Fragility (`ModuleNotFoundError: qaggle`):** Check scripts previously failed when invoked without manual `PYTHONPATH=src` environment setup. This created a fragile execution boundary where automated agents and CI hooks failed.
2. **Temporal Lookahead in Rolling Windows:** Computing rolling metrics (volume, RSI, price deviations) without `.shift(1)` leaks future information from timestamp $t$ into decision step $t$.
3. **Cross-Token Test Rank Contamination:** Using test-batch quantile ranks (`df['pred'].rank(pct=True)`) conditions the decision for Token A on the behavior of Token B in the future test batch, violating the strict causal decision principle.
4. **Global Normalization Leakage:** Fitting scalers across multiple trading windows rather than strictly inside the lookback window.

---

## 2. Implemented Precautions & Guardrail Architecture

1. **Self-Contained Import Resolvers:**
   - Fixed `tools/checks/check_pitfalls.py`, `tools/checks/check_submission.py`, and all associated test runners to automatically resolve `src/` to `sys.path`.
2. **Master Deep Learning & Time-Series Linter:**
   - Implemented `tools/checks/master_dl_integrity_linter.py` to statically verify:
     - Zero in-sample OOF leakage.
     - Zero global scaler contamination across time slices.
     - Zero un-detached autograd graph accumulation (`loss.item()` enforcement).
     - Zero silent crash masking (`except: pass`).
     - Zero test quantile rank leakage.
3. **Dual-Window Verification Gate (`two_window_gate.py`):**
   - Strictly enforces evaluation across distinct, non-overlapping market regimes (Window A vs Window B) to guarantee out-of-distribution generalization before model promotion.

---

## 3. Verification & Compliance
```bash
python3 tools/checks/master_dl_integrity_linter.py
```
**Status:** Passed with 100% compliance.
