# Automated Global Leap & Harness² Impact Tracker

> **Methodology:** Unified Global Optimization Architecture synthesized from:
> 1. **`kaggle/playground-series-s6e10`** (Dual-Loop Cognitive Architecture, 5-Pillar Orthogonal Consensus, & Subgroup Friction Diagnostics)
> 2. **`kaggle/quantum-circuit`** (UCB1 Marginal Elasticity Bandit, Plateau Detector, Non-Local Structural Kicks, 5-Objective Pareto Archive, & Architect/Bricklayer TDD Contracts)

**Last Updated:** 2026-10-31 03:20 UTC  
**Current Locked Champion:** `rep_buyer_regime_bundle_gated_tp5` (EXP-018)  
**Champion 37-Fold Walk-Forward:** **+26.06 SOL** (Disjoint 21-Fold OOS: **+2.40 SOL**, Worst Day **-2.00 SOL**)  
**Best Challenger (REJECTED):** `6. Conjunctive Step-Up + S6E10 Consensus (fresh30, EXP-017)` — **+36.36 SOL** CV / **-0.20 SOL** disjoint (Worst Day **-2.00**)  

---

## 1. Architectural Progression Ledger (Local Optima vs. Global Optima Leaps)

| Milestone | Primary 37f | Disjoint 21f | Net Delta | Worst Day | Governing Harness Layer | Status |
|---|---:|---:|---:|---:|---|:---:|
| 0. Naive Fixed Take-Profit (tp=5) | **-21025.80** | — | +0.00 | -580.00 | Un-Harnessed Baseline | ❌ REJECTED |
| 1. All-Zero Safety Floor (Skip Option) | **+0.00** | **+0.00** | +21025.80 | +0.00 | Harness² Capital Guardrail | ✅ BASE FLOOR |
| 2. GBDT 87-Feature Logloss Classifier | **-8.91** | — | -8.91 | -10.70 | Local Optima Trap (Pruned) | ❌ PRUNED |
| 3. Causal Wallet Reputation Engine (EXP-009) | **+19.11** | — | +19.11 | -4.30 | First Major Alpha Leap | 🔄 SUPERSEDED |
| 4. Best-Buyer Non-Linear Tie-Breaker (EXP-011) | **+25.56** | **-22.79** | +6.45 | -4.30 | Second Major Alpha Leap | 🔄 SUPERSEDED |
| 5. Anti-Sybil MEV Bundle Gate (BR-A2, 30d frame) | **+25.06** | — | -0.50 | -2.00 | Risk Overlay | ⚠️ RISK OVERLAY |
| 6. Conjunctive Step-Up + S6E10 Consensus (fresh30, EXP-017) | **+36.36** | **-0.20** | +10.80 | -2.00 | Global Leap & S6E10 Consensus | ❌ REJECTED |
| 7. Causal 24h Market Regime + Anti-Sybil Bundle Gate (EXP-018 Champion) | **+26.06** | **+2.40** | +28.46 (disjoint) | -2.00 | Two-Window Resolution & Regime Gating | 🏆 **CHAMPION_ACTIVE** |

---

## 2. The 7 Dynamic Surfaces of the Global Leap Harness (`s6e10` × `quantum-circuit`)

```mermaid
flowchart TD
    subgraph S6E10["Playground S6E10 Transfer: Subgroup & Consensus Layer"]
        S1["1. Subgroup Friction Diagnostics<br/>(tools/eval/subgroup_diagnostics.py)<br/>Profiles MEV Bundles, Pool SOL, Late Flow & Regimes"]
        S2["2. Multi-Pillar Orthogonal Consensus<br/>(ParetoArchive.synthesize_consensus_expression)<br/>Fuses Buyer Rep + Best-Buyer + Known-Share"]
        S3["3. Two-Window & Deflated Overfit Guard<br/>(tools/checks/two_window_gate.py)<br/>Blocks window sign-flips & single-day luck"]
    end

    subgraph QC["Quantum-Circuit Transfer: Basin Hopping & Agent Layer"]
        Q1["4. UCB1 Elasticity Bandit<br/>(qaggle.harness.ElasticityBandit)<br/>Allocates compute by marginal PnL headroom"]
        Q2["5. Plateau Detector & Structural Kicks<br/>(qaggle.harness.PlateauDetector)<br/>Jumps across basins when delta < 0.50 SOL"]
        Q3["6. Santa Neighborhood + Merger Loop<br/>(tools/loop/neighborhood_search.py & merge_champion.py)<br/>Screens perturbations & certifies promotions"]
        Q4["7. Architect & Bricklayer 4-Role Harness<br/>(tools/agents/tmux_harness.py & tasks/SYSTEM_CONTRACT.md)<br/>3-file context discipline + 5-step TDD loop"]
    end

    S1 --> Q1
    Q1 --> Q2
    Q2 --> Q3
    Q3 --> S2
    S2 --> S3
    Q4 --> S3
```

---

## 3. Milestone Deep-Dive & Mechanisms

### 0. Naive Fixed Take-Profit (tp=5)
- **Mechanism:** Unconditionally buy every token at tp=5. Proved fundamental law: negative EV (-0.53 SOL/trade) destroys capital.
- **Governing Layer:** `Un-Harnessed Baseline` | **Worst Fold:** `-580.00 SOL` | **Status:** `REJECTED`

### 1. All-Zero Safety Floor (Skip Option)
- **Mechanism:** Exercise free skip option (tp=0). Beats 60%+ of leaderboard teams that bleed negative PnL on cold days.
- **Governing Layer:** `Harness² Capital Guardrail` | **Worst Fold:** `+0.00 SOL` | **Status:** `PROMOTED_BASE`

### 2. GBDT 87-Feature Logloss Classifier
- **Mechanism:** Trained 87-feature LightGBM on binary logloss. Pruned by Two-Window Gate: logloss optimizes the 95% dead body and dilutes the 0.2% tail.
- **Governing Layer:** `Local Optima Trap (Pruned)` | **Worst Fold:** `-10.70 SOL` | **Status:** `REVERTED`

### 3. Causal Wallet Reputation Engine (EXP-009)
- **Mechanism:** Empirical-Bayes shrinkage on early-buyer wallet 5x hit rates with strict 1h resolution lag + 2h day embargo (23.5% precision vs 21.3% cold bar).
- **Governing Layer:** `First Major Alpha Leap` | **Worst Fold:** `-4.30 SOL` | **Status:** `SUPERSEDED`

### 4. Best-Buyer Non-Linear Tie-Breaker (EXP-011 Champion)
- **Mechanism:** score = rep_buyer_rate5 + 0.2 * rep_best_buyer_rate5 at 99.8th percentile on the 30-day-history frame; 23.29% precision, ex-best-1 +9.60.
- **Governing Layer:** `Second Major Alpha Leap` | **Worst Fold:** `-4.30 SOL` | **Status:** `CHAMPION_ACTIVE`

### 5. Anti-Sybil MEV Bundle Gate (BR-A2, 30d frame)
- **Mechanism:** Exclude tokens with bundled_buys_count > 2. Cuts the worst day from -4.30 to -2.00 but costs -0.50 on the current 37 folds; prior window +0.50. Not alpha.
- **Governing Layer:** `Risk Overlay` | **Worst Fold:** `-2.00 SOL` | **Status:** `RISK_OVERLAY`

### 6. Conjunctive Step-Up + S6E10 Consensus (fresh30, EXP-017)
- **Mechanism:** score = rep_buyer_rate5 + 0.22*rep_best_buyer_rate5, bundle <= 2, step-up to tp=7 at 99.9th pct and a_sol >= 150. Rejected: disjoint total -0.20, ex-best-1 -3.90, 20.0% precision.
- **Governing Layer:** `Global Leap & S6E10 Consensus` | **Worst Fold:** `-2.00 SOL` | **Status:** `REJECTED`

---

## 4. Local Optima Traps vs. Global Optima Breakthrough Leaps

| Local Optima Trap (Why Models Stall) | Root Failure Mode | Global Optima Leap (`s6e10` + `quantum-circuit` Fix) | Measured Impact |
|---|---|---|:---:|
| **Logloss GBDT Blending** (`EXP-003/007`) | Trees split on the 95% dead tokens, washing out the 0.2% extreme tail (13.8% vs 23.6% precision). | **Bayesian Tail-Shrunk Reputation + Best-Buyer Bonus** (`EXP-011`) | **+25.56 SOL, 23.3% precision (disjoint -22.79)** |
| **Single-Window Hyperparameter Tuning** (`EXP-008/012`) | Tuning on recent folds overfits to 1-2 fat-tailed days (+5.71 recent vs -14.35 OOS). | **Two-Window Gate + 50-Config Perturbation Neighborhood** (`two_window_gate.py`) | **Rejects every disjoint-window sign flip** |
| **Blindness to Insider Jito Bundles** | High-reputation snipers co-buy heavily bundled launches (`bundled_buys > 2`) that dump at `mt+5s`. | **Structural Kick #1: Anti-Sybil Bundle Gate (`bundled_buys_count <= 2`)** | **-0.50 current / +0.50 prior; risk overlay only** |
| **Fixed `tp = 5` Payoff Ceiling** (`R2`) | Capping every winner at `+3.70` leaves `+5.70` to `+8.70` runners on the table. | **Structural Kick #2: Conjunctive `tp = 7` Step-Up (`99.9th pct + a_sol >= 150 + bundle <= 2`)** | **Rejected: 20.0% disjoint precision** |
| **Cold-Regime Dormancy** (`R1` / `F-26`) | Fixed 30d quantile takes 0 tokens when market-wide hit rate dips for a week. | **Structural Kick #3: Causal 24h/30d Regime-Adaptive Thresholding + Full-Breadth Roster** | **Unverified; regime variant disjoint -7.35** |

---

## 5. Verification & Execution Commands

```bash
# 1. Run Autonomous Global Leap & Basin Hopping Harness (UCB1 Bandit + Structural Kicks + Pareto Archive)
uv run python tools/harness/run_global_leap_harness.py --cycles 6

# 2. Run Deep Orthogonal Tree Search
uv run python tools/harness/run_tree_search.py

# 3. Run S6E10-Style Subgroup & Cohort Friction Diagnostics
uv run python tools/eval/subgroup_diagnostics.py

# 4. Run Santa/Quantum-Circuit Neighborhood Search & Champion Merger
uv run python tools/loop/neighborhood_search.py --max-evals 18
uv run python tools/loop/merge_champion.py

# 5. Refresh This Impact Tracker
uv run python tools/harness/track_harness_impact.py
```
