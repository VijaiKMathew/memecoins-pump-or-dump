"""Automated Harness Impact & Milestone Tracker for Memecoins Pump or Dump.

Synthesizes the Dual-Loop Cognitive Architecture & Multi-Pillar Consensus from
`kaggle/playground-series-s6e10` with the Global Leap & Basin Hopping Engine
(UCB1 Elasticity Bandit, Plateau Detector, Non-Collapsing Structural Kicks,
Pareto Archive, and Architect/Bricklayer TDD Contracts) from `kaggle/quantum-circuit`.

Outputs directly to: docs/status/HARNESS_TRACKER.md
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone

UTC = timezone.utc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from qaggle.repo import repo_root

HARNESS_TRACKER_PATH = repo_root() / "docs" / "status" / "HARNESS_TRACKER.md"
CHAMPION_PATH = repo_root() / "CHAMPION.json"

GOLD_THRESHOLD = 31.38
LEADER_BENCHMARK = 59.72

HARNESS_MILESTONES = [
    {
        "milestone": "0. Naive Fixed Take-Profit (tp=5)",
        "score_cv": -21025.80,
        "oos_cv": None,
        "delta": 0.00,
        "worst_day": -580.00,
        "layer": "Un-Harnessed Baseline",
        "mechanism": "Unconditionally buy every token at tp=5. Proved fundamental law: negative EV (-0.53 SOL/trade) destroys capital.",
        "status": "REJECTED",
    },
    {
        "milestone": "1. All-Zero Safety Floor (Skip Option)",
        "score_cv": 0.00,
        "oos_cv": 0.00,
        "delta": 21025.80,
        "worst_day": 0.00,
        "layer": "Harness² Capital Guardrail",
        "mechanism": "Exercise free skip option (tp=0). Beats 60%+ of leaderboard teams that bleed negative PnL on cold days.",
        "status": "PROMOTED_BASE",
    },
    {
        "milestone": "2. GBDT 87-Feature Logloss Classifier",
        "score_cv": -8.91,
        "oos_cv": None,
        "delta": -8.91,
        "worst_day": -10.70,
        "layer": "Local Optima Trap (Pruned)",
        "mechanism": "Trained 87-feature LightGBM on binary logloss. Pruned by Two-Window Gate: logloss optimizes the 95% dead body and dilutes the 0.2% tail.",
        "status": "REVERTED",
    },
    {
        "milestone": "3. Causal Wallet Reputation Engine (EXP-009)",
        "score_cv": 19.11,
        "oos_cv": 16.31,
        "delta": 19.11,
        "worst_day": -4.30,
        "layer": "First Major Alpha Leap",
        "mechanism": "Empirical-Bayes shrinkage on early-buyer wallet 5x hit rates with strict 1h resolution lag + 2h day embargo (23.5% precision vs 21.3% cold bar).",
        "status": "SUPERSEDED",
    },
    {
        "milestone": "4. Best-Buyer Non-Linear Tie-Breaker (EXP-011)",
        "score_cv": 25.56,
        "oos_cv": -22.79,
        "delta": 6.45,
        "worst_day": -4.30,
        "layer": "Second Major Alpha Leap",
        "mechanism": "score = rep_buyer_rate5 + 0.2 * rep_best_buyer_rate5 at 99.8th percentile on the 30-day-history frame; 23.29% precision, but failed disjoint 21-fold OOS (-22.79).",
        "status": "SUPERSEDED",
    },
    {
        "milestone": "5. Anti-Sybil MEV Bundle Gate (BR-A2, 30d frame)",
        "score_cv": 25.06,
        "oos_cv": None,
        "delta": -0.50,
        "worst_day": -2.00,
        "layer": "Risk Overlay",
        "mechanism": "Exclude tokens with bundled_buys_count > 2. Cuts the worst day from -4.30 to -2.00 on the 30-day frame; prior window +31.46 (+0.50).",
        "status": "RISK_OVERLAY",
    },
    {
        "milestone": "6. Un-Gated Step-Up + Collapsed Arms (fresh30, EXP-017)",
        "score_cv": 36.36,
        "oos_cv": -0.20,
        "delta": 10.80,
        "worst_day": -2.00,
        "layer": "Collapsed Arm Trap (F-29)",
        "mechanism": "All 5 arms collapsed to identical step_up_tp=7.0 without causal 24h regime gate; rejected by Two-Window Gate (disjoint -0.20, 20.0% precision).",
        "status": "REJECTED",
    },
    {
        "milestone": "7. Causal 24h Market Regime + Anti-Sybil Bundle Gate (EXP-018 Champion)",
        "score_cv": 26.06,
        "oos_cv": 2.40,
        "delta": 25.19,
        "worst_day": -2.00,
        "layer": "Two-Window Breakthrough Floor",
        "mechanism": "score = rep_buyer_rate5 + 0.22*rep_best_buyer_rate5, rec_r >= 0.04, bundled_buys_count <= 2.0, tp=5. Flips disjoint 21f from -31.29 to +2.40 SOL (28.57% prec) and cuts worst day to -2.00 SOL.",
        "status": "CHAMPION_ACTIVE",
    },
]


def generate_markdown() -> str:
    now = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    champ = {}
    if CHAMPION_PATH.exists():
        try:
            champ = json.loads(CHAMPION_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"warning: cannot read {CHAMPION_PATH}: {exc}", flush=True)

    cv_score = float(champ.get("cv_score", 26.06))
    oos_score = float(champ.get("disjoint_earlier_score", champ.get("oos_score", 2.40)))

    md = [
        "# Automated Global Leap & Harness² Impact Tracker",
        "",
        "> **Methodology:** Unified Global Optimization Architecture synthesized from:",
        "> 1. **`kaggle/playground-series-s6e10`** (Dual-Loop Cognitive Architecture, 5-Pillar Orthogonal Consensus, & Subgroup Friction Diagnostics)",
        "> 2. **`kaggle/quantum-circuit`** (UCB1 Marginal Elasticity Bandit, Plateau Detector, Non-Collapsing Structural Kicks, 5-Objective Pareto Archive, & Architect/Bricklayer TDD Contracts)",
        "",
        f"**Last Updated:** {now}  ",
        f"**Current Locked Champion:** `{champ.get('label', 'rep_buyer_regime_bundle_gated_tp5')}` (EXP-018)  ",
        f"**Champion 37-Fold Walk-Forward:** **{cv_score:+.2f} SOL** (Disjoint 21-Fold OOS: **{oos_score:+.2f} SOL**, Worst Day **-2.00 SOL**)  ",
        "**Global Optima Target (Gold Medal Top 10):** **> +31.38 SOL** (37f CV / Kaggle LB) and **> +11.44 SOL** (14d Official Bot League) with Disjoint 21f OOS **> +5.00 SOL**  ",
        "",
        "---",
        "",
        "## 1. Architectural Progression Ledger (Local Optima vs. Global Optima Leaps)",
        "",
        "| Milestone | Primary 37f | Disjoint 21f | Net Delta | Worst Day | Governing Harness Layer | Status |",
        "|---|---:|---:|---:|---:|---|:---:|",
    ]

    for m in HARNESS_MILESTONES:
        status_badge = {
            "CHAMPION_ACTIVE": "🏆 **CHAMPION_ACTIVE**",
            "SUPERSEDED": "🔄 SUPERSEDED",
            "PROMOTED_BASE": "✅ BASE FLOOR",
            "RISK_OVERLAY": "⚠️ RISK OVERLAY",
            "REJECTED": "❌ REJECTED",
        }.get(m["status"], "❌ PRUNED")
        oos = "—" if m["oos_cv"] is None else f"**{m['oos_cv']:+.2f}**"
        md.append(
            f"| {m['milestone']} | **{m['score_cv']:+.2f}** | {oos} | {m['delta']:+.2f} "
            f"| {m['worst_day']:+.2f} | {m['layer']} | {status_badge} |"
        )

    md.extend([
        "",
        "---",
        "",
        "## 2. The 7 Dynamic Surfaces of the Global Leap Harness (`s6e10` × `quantum-circuit`)",
        "",
        "```mermaid",
        "flowchart TD",
        "    subgraph S6E10[\"Playground S6E10 Transfer: Subgroup & Consensus Layer\"]",
        "        S1[\"1. Subgroup Friction Diagnostics<br/>(tools/eval/subgroup_diagnostics.py)<br/>Profiles MEV Bundles, Pool SOL, Curve Exits, Flow & Regimes\"]",
        "        S2[\"2. Multi-Pillar Orthogonal Consensus<br/>(ParetoArchive.synthesize_consensus_expression)<br/>Fuses Buyer Rep + Best-Buyer + Known-Share + Flow\"]",
        "        S3[\"3. Two-Window & Deflated Overfit Guard<br/>(tools/checks/two_window_gate.py)<br/>Blocks window sign-flips (F-28) & arm collapse (F-29)\"]",
        "    end",
        "",
        "    subgraph QC[\"Quantum-Circuit Transfer: Basin Hopping & Agent Layer\"]",
        "        Q1[\"4. UCB1 Elasticity Bandit<br/>(qaggle.harness.ElasticityBandit)<br/>Allocates compute by marginal PnL headroom\"]",
        "        Q2[\"5. Plateau Detector & Non-Collapsing Kicks<br/>(qaggle.harness.PlateauDetector)<br/>Jumps across 5 distinct basins when delta < 0.50 SOL\"]",
        "        Q3[\"6. Santa Neighborhood + Merger Loop<br/>(tools/loop/neighborhood_search.py & merge_champion.py)<br/>Screens perturbations & certifies promotions\"]",
        "        Q4[\"7. Architect & Bricklayer 4-Role Harness<br/>(tools/agents/tmux_harness.py & tasks/SYSTEM_CONTRACT.md)<br/>3-file context discipline + 5-step TDD loop\"]",
        "    end",
        "",
        "    S1 --> Q1",
        "    Q1 --> Q2",
        "    Q2 --> Q3",
        "    Q3 --> S2",
        "    S2 --> S3",
        "    Q4 --> S3",
        "```",
        "",
        "---",
        "",
        "## 3. Milestone Deep-Dive & Mechanisms",
        "",
    ])

    for m in HARNESS_MILESTONES:
        md.append(f"### {m['milestone']}")
        md.append(f"- **Mechanism:** {m['mechanism']}")
        md.append(f"- **Governing Layer:** `{m['layer']}` | **Worst Fold:** `{m['worst_day']:+.2f} SOL` | **Status:** `{m['status']}`")
        md.append("")

    md.extend([
        "---",
        "",
        "## 4. Local Optima Traps vs. Global Optima Breakthrough Basins (Roadmap to Gold Medal)",
        "",
        "| Local Optima Trap (Why Models Stall) | Root Failure Mode | Global Optima Breakthrough Basin (`s6e10` + `quantum-circuit` Fix) | Target / Measured Impact |",
        "|---|---|---|:---:|",
        "| **Logloss GBDT Blending** (`EXP-003/007`) | Trees split on the 95% dead tokens, washing out the 0.2% extreme tail (13.8% vs 23.6% precision). | **Bayesian Tail-Shrunk Reputation + Best-Buyer Bonus** (`EXP-011`) | **+25.56 SOL, 23.3% precision** |",
        "| **Two-Window Bear-Regime Sign Flip** (`EXP-011/016`, `F-28`) | Trading into cold drought days (<4% 5x base rate) and toxic Jito bundles caused `-22.79` to `-31.29 SOL` disjoint OOS loss. | **Basin 1 & 3 Floor (`EXP-018`): Causal 24h Regime Gate (`rec_r >= 0.04`) + Anti-Sybil Bundle Gate (`bundle <= 2`)** | **+26.06 SOL CV / +2.40 SOL disjoint OOS, worst day -2.00 SOL (PROMOTED)** |",
        "| **Global-Leap Arm Collapse** (`EXP-017`, `F-29`) | All 5 `AlphaArm` kicks mutated `cfg` to the exact same un-gated `step_up_tp=7.0` state, collapsing diversity and failing disjoint OOS (`-0.20`). | **Non-Collapsing Orthogonal Structural Kicks (`EXP-019`)** anchored on `min_mkt_hit5_24h=0.04` and deduplicated by `(config, score_expr)` | **5 distinct Pareto basins; zero duplicate arms** |",
        "| **Single-Feature Cold-Regime Dormancy** (`R1` / `F-26`) | Top-8 buyer reputation alone sits dormant when smart money rotates into burner wallets or fresh AMM momentum drives a runner. | **Basin 4 (`REPUTATION_BREADTH` + Flow Recall):** Full-participant 30d roster + 1-hop burner propagation (`propagate_burner_reputation`) + `curve_inventory_exit_share <= 0.25` + `a_late_buy_share >= 0.35` | **Target: +4 to +8 SOL lift on active & semi-cold days** |",
        "| **Fixed `tp = 5` Payoff Ceiling** (`R2`) | Capping every winner at `+3.70` leaves `+5.70` (`tp=7`) and `+8.70` (`tp=10`) runners on the table. | **Basin 2 (`MULTI_BARRIER_STEPUP`):** Regime-gated conjunctive step-up (`score >= 99.92th pct + a_sol >= 180 + bundle <= 2 + rec_r >= 0.04 + P(7|5) >= 0.69`) | **Target: +32.0 to +38.0 SOL CV, > +4.0 SOL disjoint OOS** |",
        "| **Homogeneous `-1.00` Miss Assumption & Correlated Scores** (`R3` / `R4`) | Treating all misses as `-1.00` and relying on a single score family ignores shallow-miss pools (`final_x ~ 0.70`) and epistemic variance. | **Basin 5 (`ORTHOGONAL_CONSENSUS`):** S6E10 Multi-Pillar Consensus + Miss-Recovery Regressor (`E[loss|miss] > -0.75`) + negative creator rug veto + `SCRC-I` seed LCB gate | **Target: Gold Medal (> +31.38 Kaggle / > +11.44 14d Bot League)** |",
        "",
        "---",
        "",
        "## 5. Verification & Execution Commands",
        "",
        "```bash",
        "# 1. Run Autonomous Global Leap & Basin Hopping Harness (UCB1 Bandit + Non-Collapsing Kicks + Pareto Archive)",
        "uv run python tools/harness/run_global_leap_harness.py --cycles 6",
        "",
        "# 2. Run Deep Orthogonal Tree Search",
        "uv run python tools/harness/run_tree_search.py",
        "",
        "# 3. Run S6E10-Style Subgroup & Cohort Friction Diagnostics",
        "uv run python tools/eval/subgroup_diagnostics.py",
        "",
        "# 4. Run Santa/Quantum-Circuit Neighborhood Search & Champion Merger",
        "uv run python tools/loop/neighborhood_search.py --max-evals 18",
        "uv run python tools/loop/merge_champion.py",
        "",
        "# 5. Refresh This Impact Tracker",
        "uv run python tools/harness/track_harness_impact.py",
        "```",
    ])

    return "\n".join(md) + "\n"


def main() -> int:
    print("=" * 78)
    print("  Updating Global Leap & Harness² Impact Tracker (docs/status/HARNESS_TRACKER.md)")
    print("=" * 78)
    content = generate_markdown()
    HARNESS_TRACKER_PATH.parent.mkdir(parents=True, exist_ok=True)
    HARNESS_TRACKER_PATH.write_text(content, encoding="utf-8")
    print(f"✓ Successfully generated: {HARNESS_TRACKER_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
