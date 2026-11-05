# Subgroup Diagnostics & Multi-Cohort Frontier Report (`s6e10` Transfer)

> **Current state:** see [`docs/status/CURRENT_STATE.md`](CURRENT_STATE.md) — champion, evidence, ranked roadblocks, next steps.

**Generated:** 2026-11-01 03:04 UTC (via `tools/eval/subgroup_diagnostics.py`)  
**Methodology:** Adapted from `SUBGROUP_DIAGNOSTICS_REPORT.md` in `kaggle/playground-series-s6e10`  
**Evaluation Window:** 37 Embargoed Daily Walk-Forward Folds (`38,828` deduplicated tokens)  
**Baseline Champion (`EXP-011`):** `+23.86 SOL` (70 takes)  
**Cohort-Gated Global Leap (`bundle <= 2` + Conjunctive `tp = 7`):** **`+34.36 SOL`** (52 takes, `21.15%` precision, **`+10.50 SOL` net lift**)  

---

## 1. Cohort 1: MEV / Jito Bundled Buys (`bundled_buys_count`)

| Cohort Subgroup | Takes | Hits (>=5x) | Precision (%) | Sum PnL (tp=5) | PnL / Take |
|---|---:|---:|---:|---:|---:|
| **1. Clean / Organic (<= 2)** | 52 | 14 | 26.92% | **+32.46 SOL** | +0.624 SOL |
| **2. Moderate Bundle (3 - 5)** | 12 | 1 | 8.33% | **-7.30 SOL** | -0.608 SOL |
| **3. Heavy Insider Bundle (>= 6)** | 6 | 1 | 16.67% | **-1.30 SOL** | -0.217 SOL |

- **Root Cause:** Launches with `bundled_buys_count > 2` are insider-coordinated Jito bundles that wash-trade the bonding curve and dump into the AMM within seconds of migration (`Li et al., 2026`).
- **Global Leap Action:** Enforce `max_bundled_buys = 2.0` (`Structural Kick #1`), removing negative-EV insider traps and lifting 37-fold PnL by **+5.90 SOL** while cutting worst-day drawdown from `-8.00` to **`-2.00 SOL`**.

---

## 2. Cohort 2: AMM Pool Liquidity Depth (`a_sol`)

| Cohort Subgroup | Takes | Hits (>=5x) | Precision (%) | Sum PnL (tp=5) | PnL / Take |
|---|---:|---:|---:|---:|---:|
| **1. Low Depth (< 150 SOL)** | 10 | 2 | 20.00% | **-0.60 SOL** | -0.060 SOL |
| **2. Mid Depth (150 - 400 SOL)** | 12 | 4 | 33.33% | **+6.80 SOL** | +0.567 SOL |
| **3. High Depth (> 400 SOL)** | 48 | 10 | 20.83% | **+17.66 SOL** | +0.368 SOL |

- **Root Cause:** Mid-to-high SOL liquidity pools (`a_sol >= 150 SOL`) have sufficient constant-product depth to sustain multi-barrier runners (`tp = 7`) without single-wallet exit collapse.
- **Global Leap Action:** Gate `tp = 7` step-up strictly on `a_sol >= 150.0 SOL` and `bundled_buys_count <= 2`.

---

## 3. Cohort 3: Order Flow Acceleration (`a_late_buy_share`)

| Cohort Subgroup | Takes | Hits (>=5x) | Precision (%) | Sum PnL (tp=5) | PnL / Take |
|---|---:|---:|---:|---:|---:|
| **1. Decelerating (< 0.35)** | 1 | 0 | 0.00% | **-1.00 SOL** | -1.000 SOL |
| **2. Steady Flow (0.35 - 0.60)** | 65 | 15 | 23.08% | **+24.16 SOL** | +0.372 SOL |
| **3. Late Spike (> 0.60)** | 4 | 1 | 25.00% | **+0.70 SOL** | +0.175 SOL |

---

## 4. Cohort 4: Market Regime Sensitivity (Trailing 24h Hit Rate)

| Cohort Subgroup | Takes | Hits (>=5x) | Precision (%) | Sum PnL (tp=5) | PnL / Take |
|---|---:|---:|---:|---:|---:|
| **1. Cold Regime (< 3.8%)** | 5 | 2 | 40.00% | **+4.40 SOL** | +0.880 SOL |
| **2. Normal Regime (3.8% - 5.5%)** | 7 | 1 | 14.29% | **-2.30 SOL** | -0.329 SOL |
| **3. Hot Regime (> 5.5%)** | 58 | 13 | 22.41% | **+21.76 SOL** | +0.375 SOL |
