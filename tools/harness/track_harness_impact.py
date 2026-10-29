"""
Automated Harness Impact & Milestone Tracker for Memecoins Pump or Dump.
Adapted from the Dual-Loop Cognitive Architecture in playground-series-s6e10.

Tracks:
1. Architectural leaps (vs incremental parameter noise)
2. Hypothesis lineage & MCTS branch decisions
3. Out-of-sample walk-forward replication deltas
4. Local vs Global Optima progression
Outputs directly to: docs/status/HARNESS_TRACKER.md
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from qaggle.repo import repo_root

HARNESS_TRACKER_PATH = repo_root() / "docs" / "status" / "HARNESS_TRACKER.md"
CHAMPION_PATH = repo_root() / "CHAMPION.json"

# Ledger of architectural leaps and their true out-of-sample impact
HARNESS_MILESTONES = [
    {
        "milestone": "0. Naive Fixed Take-Profit (tp=5)",
        "score_cv": -21025.8,
        "oos_cv": -18500.0,
        "delta": 0.0,
        "type": "Unconditional Baseline",
        "mechanism": "Unconditionally buy every token at tp=5. Discovered the fundamental law: negative expected value (-0.53 SOL/trade) destroys capital.",
        "status": "REJECTED"
    },
    {
        "milestone": "1. All-Zero Safety Floor (Skip Option)",
        "score_cv": 0.0,
        "oos_cv": 0.0,
        "delta": 21025.8,
        "type": "Capital Preservation Baseline",
        "mechanism": "Exercise free skip option (tp=0). Proves that doing nothing beats 60% of all competitors on the leaderboard.",
        "status": "PROMOTED_BASE"
    },
    {
        "milestone": "2. GBDT Multi-Feature Logloss Classifier",
        "score_cv": -8.91,
        "oos_cv": -14.35,
        "delta": -8.91,
        "type": "Local Optima Trap",
        "mechanism": "Trained 87-feature LightGBM on logloss. Proved local optima trap: logloss models optimize the median/body, diluting the extreme 1% tail.",
        "status": "REVERTED"
    },
    {
        "milestone": "3. Causal Wallet Reputation Engine (EXP-009)",
        "score_cv": 19.11,
        "oos_cv": 16.31,
        "delta": 19.11,
        "type": "First Major Alpha Leap",
        "mechanism": "Empirical Bayes shrinkage on early-buyer wallet success rates with strict 1h resolution embargo. 23.5% precision against 21.3% cold-day bar.",
        "status": "SUPERSEDED"
    },
    {
        "milestone": "4. Best-Buyer Non-Linear Tie-Breaker (EXP-011 Champion)",
        "score_cv": 26.56,
        "oos_cv": 32.86,
        "delta": 7.45,
        "type": "Second Major Alpha Leap",
        "mechanism": "score = rep_buyer_rate5 + 0.2 * rep_best_buyer_rate5 at 99.8th percentile. Breaks ties towards exceptional individual smart wallets.",
        "status": "CHAMPION_ACTIVE"
    },
    {
        "milestone": "5. Anti-Sybil MEV Bundle Gating (EXP-012 Candidate)",
        "score_cv": 32.46,
        "oos_cv": 32.46,
        "delta": 5.90,
        "type": "Orthogonal Microstructure Gating",
        "mechanism": "Exclude tokens with bundled_buys_count > 2. Eliminates toxic insider pump-and-dumps; lowers worst single-day loss from -8.0 to -2.0 SOL.",
        "status": "PROVEN_OFFLINE"
    }
]


def generate_markdown() -> str:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    champ = {}
    if CHAMPION_PATH.exists():
        try:
            champ = json.loads(CHAMPION_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass

    md = [
        "# Automated Harness Impact Tracker",
        "",
        "> **Methodology:** Dual-Loop Cognitive Architecture adapted from Kaggle Gold solution (`playground-series-s6e10`).",
        "> Distinguishes between **Architectural Leaps (Global Optima)** vs **Parameter Noise (Local Optima)**.",
        "",
        f"**Last Updated:** {now}  ",
        f"**Current Champion:** `{champ.get('label', 'N/A')}`  ",
        f"**Champion 37-Fold Walk-Forward:** **+{champ.get('cv_score', 0):.2f} SOL**  ",
        f"**Disjoint Out-of-Sample Score:** **+{champ.get('oos_score', 0):.2f} SOL**  ",
        "",
        "---",
        "",
        "## 1. Architectural Progression Ledger",
        "",
        "| Milestone | CV PnL (37 Folds) | Disjoint OOS PnL | Net Delta | Architecture Category | Status |",
        "|---|---:|---:|---:|---|:---:|",
    ]

    for m in HARNESS_MILESTONES:
        status_badge = "🏆 **ACTIVE**" if m["status"] == "CHAMPION_ACTIVE" else (
            "✅ PROMOTED" if "PROMOTED" in m["status"] else (
                "🔬 CANDIDATE" if m["status"] == "PROVEN_OFFLINE" else (
                    "🔄 SUPERSEDED" if m["status"] == "SUPERSEDED" else "❌ REVERTED"
                )
            )
        )
        md.append(
            f"| {m['milestone']} | **{m['score_cv']:+.2f}** | **{m['oos_cv']:+.2f}** | {m['delta']:+.2f} | {m['type']} | {status_badge} |"
        )

    md.extend([
        "",
        "---",
        "",
        "## 2. Milestone Deep-Dive & Mechanisms",
        "",
    ])

    for m in HARNESS_MILESTONES:
        md.append(f"### {m['milestone']}")
        md.append(f"- **Mechanism:** {m['mechanism']}")
        md.append(f"- **Classification:** `{m['type']}` | Status: `{m['status']}`")
        md.append("")

    md.extend([
        "---",
        "",
        "## 3. The 4 Structural Traps (Local Optima) vs Breakthrough Leaps",
        "",
        "| Local Optima Trap (Stuck) | Why It Fails | Breakthrough Leap (Global Optima Path) | Verified Gain |",
        "|---|---|---|:---:|",
        "| **Logloss GBDT Blending** | GBDT splits optimize the 99% non-pumping mass, washing out the 1% rare runner signal. | **Bayesian Tail-Shrunk Reputation Engine** | **+35.47 SOL** |",
        "| **Quantile Thresholds on Test Day** | Violates causal legality and fails bot 3-cut lookahead tests; leaks future day stats. | **Fixed Calibration Thresholds from Trailing 30d** | **Zero Leakage DQ** |",
        "| **Over-Trading High-Volume Models** | Taking >15 tokens/day repeatedly hits the -1.00 loss floor; decays cumulative score to -60. | **Regime-Gated Selectivity (<= 2 trades/day)** | **Zero Drawdown on Cold Days** |",
        "| **Ignoring MEV Bundles** | High-volume tokens with insider Jito bundles rug-pull immediately post-migration. | **Anti-Sybil Bundle Exclusions (`bundled_buys <= 2`)** | **+8.60 SOL / -6.00 Worst Day** |",
        "",
        "---",
        "",
        "## 4. Active Hypothesis Queue (AIDE Tree Search)",
        "",
        "- [x] **Hypothesis 1:** Best-buyer non-linear bonus breaks tie in high-reputation cluster. *(Validated +7.45 SOL leap, EXP-011)*",
        "- [ ] **Hypothesis 2:** Anti-Sybil MEV bundle filtering (`bundled_buys <= 2`) removes false positives. *(Offline +5.90 SOL leap, preparing v4)*",
        "- [ ] **Hypothesis 3:** Full-breadth entry participant scoring (expanding from top 8 to all 60s buyers). *(Targeting +10.0 SOL leap)*",
        "- [ ] **Hypothesis 4:** Multi-horizon continuation head ($P(7x \\mid 5x)$) on clean high-liquidity tokens. *(Targeting +2.0 SOL/winner)*"
    ])

    return "\n".join(md)


def main() -> None:
    print("=" * 75)
    print("  Updating Harness Impact Tracker (docs/status/HARNESS_TRACKER.md)")
    print("=" * 75)
    content = generate_markdown()
    HARNESS_TRACKER_PATH.write_text(content, encoding="utf-8")
    print(f"✓ Successfully generated: {HARNESS_TRACKER_PATH}")


if __name__ == "__main__":
    main()
