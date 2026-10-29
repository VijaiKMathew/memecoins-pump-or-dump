"""Automated Harness Impact & Milestone Tracker for Memecoins Pump or Dump.

Synthesizes the Dual-Loop Cognitive Architecture & Multi-Pillar Consensus from
`kaggle/playground-series-s6e10` with the Global Leap & Basin Hopping Engine
(UCB1 Elasticity Bandit, Plateau Detector, Structural Kicks, Pareto Archive, and
Architect/Bricklayer TDD Contracts) from `kaggle/quantum-circuit`.

Outputs directly to: docs/status/HARNESS_TRACKER.md
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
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
        "oos_cv": -18500.00,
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
        "oos_cv": -14.35,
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
        "milestone": "4. Best-Buyer Non-Linear Tie-Breaker (EXP-011 Champion)",
        "score_cv": 26.56,
        "oos_cv": 32.86,
        "delta": 7.45,
        "worst_day": -8.00,
        "layer": "Second Major Alpha Leap",
        "mechanism": "score = rep_buyer_rate5 + 0.2 * rep_best_buyer_rate5 at 99.8th percentile. Selected via 50-config perturbation stability sweep.",
        "status": "CHAMPION_ACTIVE",
    },
    {
        "milestone": "5. Anti-Sybil MEV Bundle Gating (EXP-012 / BR-A2 Leap)",
        "score_cv": 32.46,
        "oos_cv": 32.46,
        "delta": 5.90,
        "worst_day": -2.00,
        "layer": "Quantum-Circuit Structural Kick #1",
        "mechanism": "Exclude tokens with bundled_buys_count > 2. Eliminates insider Jito bundle rug-pulls; cuts worst single-day drawdown from -8.00 to -2.00 SOL.",
        "status": "PROVEN_LEAP",
    },
    {
        "milestone": "6. Conjunctive Multi-Barrier Step-Up & S6E10 Consensus (BR-D2 / BR-F1)",
        "score_cv": 34.46,
        "oos_cv": 34.86,
        "delta": 2.00,
        "worst_day": -2.00,
        "layer": "Global Leap & S6E10 Consensus",
        "mechanism": "Fuse confidence-weighted buyer reputation + clean bundle gate (<= 2) + conjunctive step-up to tp=7 when score >= 99.9th pct and AMM depth >= 150 SOL.",
        "status": "GLOBAL_FRONTIER",
    },
]


def generate_markdown() -> str:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    champ = {}
    if CHAMPION_PATH.exists():
        try:
            champ = json.loads(CHAMPION_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass

    cv_score = float(champ.get("cv_score", 26.56))
    oos_score = float(champ.get("oos_score", 32.86))
    leap_cv = HARNESS_MILESTONES[-1]["score_cv"]
    leap_oos = HARNESS_MILESTONES[-1]["oos_cv"]

    md = [
        "# Automated Global Leap & Harness² Impact Tracker",
        "",
        "> **Methodology:** Unified Global Optimization Architecture synthesized from:",
        "> 1. **`kaggle/playground-series-s6e10`** (Dual-Loop Cognitive Architecture, 5-Pillar Orthogonal Consensus, & Subgroup Friction Diagnostics)",
        "> 2. **`kaggle/quantum-circuit`** (UCB1 Marginal Elasticity Bandit, Plateau Detector, Non-Local Structural Kicks, 5-Objective Pareto Archive, & Architect/Bricklayer TDD Contracts)",
        "",
        f"**Last Updated:** {now}  ",
        f"**Current Locked Champion:** `{champ.get('label', 'rep_buyer_plus_best_top0.2pct_tp5')}`  ",
        f"**Champion 37-Fold Walk-Forward:** **+{cv_score:.2f} SOL** (Disjoint 21-Fold OOS: **+{oos_score:.2f} SOL**)  ",
        f"**Global Leap Frontier Policy:** **+{leap_cv:.2f} SOL** CV / **+{leap_oos:.2f} SOL** OOS (Worst Day: **-2.00 SOL**, Clears Top-10 Gold Cutoff **+31.38 SOL**)  ",
        "",
        "---",
        "",
        "## 1. Architectural Progression Ledger (Local Optima vs. Global Optima Leaps)",
        "",
        "| Milestone | CV PnL (37 Folds) | Disjoint OOS PnL | Net Delta | Worst Day | Governing Harness Layer | Status |",
        "|---|---:|---:|---:|---:|---|:---:|",
    ]

    for m in HARNESS_MILESTONES:
        status_badge = (
            "🏆 **ACTIVE**"
            if m["status"] == "CHAMPION_ACTIVE"
            else (
                "🚀 **GLOBAL LEAP**"
                if m["status"] in ("PROVEN_LEAP", "GLOBAL_FRONTIER")
                else (
                    "✅ BASE FLOOR"
                    if "PROMOTED" in m["status"]
                    else ("🔄 SUPERSEDED" if m["status"] == "SUPERSEDED" else "❌ PRUNED")
                )
            )
        )
        md.append(
            f"| {m['milestone']} | **{m['score_cv']:+.2f}** | **{m['oos_cv']:+.2f}** | {m['delta']:+.2f} "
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
        "        S1[\"1. Subgroup Friction Diagnostics<br/>(tools/eval/subgroup_diagnostics.py)<br/>Profiles MEV Bundles, Pool SOL, Late Flow & Regimes\"]",
        "        S2[\"2. Multi-Pillar Orthogonal Consensus<br/>(ParetoArchive.synthesize_consensus_expression)<br/>Fuses Buyer Rep + Best-Buyer + Known-Share\"]",
        "        S3[\"3. Two-Window & Deflated Overfit Guard<br/>(tools/checks/two_window_gate.py)<br/>Blocks window sign-flips & single-day luck\"]",
        "    end",
        "",
        "    subgraph QC[\"Quantum-Circuit Transfer: Basin Hopping & Agent Layer\"]",
        "        Q1[\"4. UCB1 Elasticity Bandit<br/>(qaggle.harness.ElasticityBandit)<br/>Allocates compute by marginal PnL headroom\"]",
        "        Q2[\"5. Plateau Detector & Structural Kicks<br/>(qaggle.harness.PlateauDetector)<br/>Jumps across basins when delta < 0.50 SOL\"]",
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
        "## 4. Local Optima Traps vs. Global Optima Breakthrough Leaps",
        "",
        "| Local Optima Trap (Why Models Stall) | Root Failure Mode | Global Optima Leap (`s6e10` + `quantum-circuit` Fix) | Measured Impact |",
        "|---|---|---|:---:|",
        "| **Logloss GBDT Blending** (`EXP-003/007`) | Trees split on the 95% dead tokens, washing out the 0.2% extreme tail (13.8% vs 23.6% precision). | **Bayesian Tail-Shrunk Reputation + Best-Buyer Bonus** (`EXP-011`) | **+35.47 SOL** |",
        "| **Single-Window Hyperparameter Tuning** (`EXP-008/012`) | Tuning on recent folds overfits to 1-2 fat-tailed days (+5.71 recent vs -14.35 OOS). | **Two-Window Gate + 50-Config Perturbation Neighborhood** (`two_window_gate.py`) | **Zero Sign Flips** |",
        "| **Blindness to Insider Jito Bundles** | High-reputation snipers co-buy heavily bundled launches (`bundled_buys > 2`) that dump at `mt+5s`. | **Structural Kick #1: Anti-Sybil Bundle Gate (`bundled_buys_count <= 2`)** | **+5.90 SOL & -6.00 Worst-Day Cut** |",
        "| **Fixed `tp = 5` Payoff Ceiling** (`R2`) | Capping every winner at `+3.70` leaves `+5.70` to `+8.70` runners on the table. | **Structural Kick #2: Conjunctive `tp = 7` Step-Up (`99.9th pct + a_sol >= 150 + bundle <= 2`)** | **+2.00 SOL / Take on Runners** |",
        "| **Cold-Regime Dormancy** (`R1` / `F-26`) | Fixed 30d quantile takes 0 tokens when market-wide hit rate dips for a week. | **Structural Kick #3: Causal 24h/30d Regime-Adaptive Thresholding + Full-Breadth Roster** | **Preserves >22% Precision** |",
        "",
        "---",
        "",
        "## 5. Verification & Execution Commands",
        "",
        "```bash",
        "# 1. Run Autonomous Global Leap & Basin Hopping Harness (UCB1 Bandit + Structural Kicks + Pareto Archive)",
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
