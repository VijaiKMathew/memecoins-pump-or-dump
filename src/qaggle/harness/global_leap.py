"""Global Leap & Basin Hopping Search Engine for Memecoins Pump or Dump.

Synthesizes the global optimization architectures from:
1. `kaggle/quantum-circuit` (`vqcc.search.global_leap` & `vqcc.search.neighborhood`):
   - Multi-Armed Bandit (UCB1 + Marginal PnL Headroom Elasticity) across 5 orthogonal alpha arms.
   - Plateau Detector identifying when local hill-climbing stalls or hits live regime dormancy.
   - Basin Hopping & Non-Collapsing Structural Kicks (`apply_structural_kick`) to escape local
     optima into distinct global basins (`F-29` fix: each arm explores an orthogonal mechanism
     anchored on the EXP-018 causal regime + bundle gate floor).
   - Metropolis Simulated Annealing acceptance criterion allowing controlled thermal exploration.
   - Non-Dominated 5-Objective Pareto Archive across (CV PnL, OOS PnL, Ex-Best-1d, Precision, -|Worst Day|).
   - Santa-style Seed -> Neighborhood -> Structural Kick -> Two-Window Verification loop.
2. `kaggle/playground-series-s6e10` (`stack_pinnacle_apex` & `SUBGROUP_DIAGNOSTICS_REPORT`):
   - Multi-Pillar Orthogonal Consensus synthesis combining Wallet Reputation, Anti-Sybil Bundle Gating,
     Microstructure Order Flow Acceleration, and Multi-Barrier Continuation Step-Up.
   - Subgroup & Cohort friction diagnostics (MEV Bundle, Pool Depth, Flow Acceleration, Cold/Hot Regime).
"""

from __future__ import annotations

import dataclasses
import enum
import math
import random
from dataclasses import asdict, dataclass, field
from typing import Any

from qaggle.policy import ReputationPolicyConfig


class AlphaArm(str, enum.Enum):
    """The five orthogonal global-optima exploration arms."""

    REPUTATION_BREADTH = "reputation_breadth"
    SYBIL_BUNDLE_GATE = "sybil_bundle_gate"
    REGIME_ADAPTIVE = "regime_adaptive"
    MULTI_BARRIER_STEPUP = "multi_barrier_stepup"
    ORTHOGONAL_CONSENSUS = "orthogonal_consensus"


@dataclass
class PolicyCandidateState:
    """State of a policy candidate in the causal walk-forward search space."""

    arm: AlphaArm
    name: str
    config: ReputationPolicyConfig
    score_expr: str = "rep_buyer_rate5 + 0.22 * rep_best_buyer_rate5"
    min_a_sol: float = 0.0
    min_late_buy: float = 0.0
    cv_pnl: float = 0.0
    oos_pnl: float = 0.0
    ex_best1: float = 0.0
    oos_ex_best1: float = 0.0
    precision: float = 0.0
    takes: int = 0
    hits: int = 0
    worst_day: float = 0.0
    active_recent12: int = 0
    passed_gates: bool = False
    is_leap: bool = False
    gate_reasons: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def composite_utility(self) -> float:
        """Risk-adjusted two-window utility: mean(CV, OOS) + 0.25*min(ex_best1, oos_ex_best1) - 0.5*|worst_day|."""
        if not self.passed_gates:
            return -1e6 + self.cv_pnl
        two_win_mean = 0.5 * (self.cv_pnl + self.oos_pnl)
        tail_guard = 0.25 * min(self.ex_best1, self.oos_ex_best1)
        drawdown_pen = 0.5 * abs(min(0.0, self.worst_day))
        return round(two_win_mean + tail_guard - drawdown_pen, 4)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["arm"] = self.arm.value
        payload["composite_utility"] = self.composite_utility
        return payload


class PlateauDetector:
    """Detects when an optimization arm stalls in a local optimum or live dormancy."""

    def __init__(self, window_size: int = 3, min_delta_pnl: float = 0.50) -> None:
        self.window_size = window_size
        self.min_delta_pnl = min_delta_pnl
        self.history: dict[AlphaArm, list[float]] = {arm: [] for arm in AlphaArm}
        self.stall_counters: dict[AlphaArm, int] = {arm: 0 for arm in AlphaArm}

    def record_score(self, arm: AlphaArm, cv_pnl: float, active_recent12: int = 1) -> bool:
        """Record evaluated PnL and return True if the arm is trapped in a local optimum."""
        if not math.isfinite(cv_pnl):
            return False

        hist = self.history[arm]
        hist.append(cv_pnl)

        if len(hist) < 2:
            if active_recent12 == 0 and arm == AlphaArm.REGIME_ADAPTIVE:
                self.stall_counters[arm] += 1
            return self.is_plateaued(arm)

        best_prev = max(hist[:-1])
        improvement = cv_pnl - best_prev

        if improvement < self.min_delta_pnl:
            self.stall_counters[arm] += 1
        else:
            self.stall_counters[arm] = 0

        return self.is_plateaued(arm)

    def is_plateaued(self, arm: AlphaArm) -> bool:
        """Check whether the arm has exceeded its stall window."""
        return self.stall_counters[arm] >= self.window_size

    def reset_arm(self, arm: AlphaArm) -> None:
        """Reset stall counter after a structural kick."""
        self.stall_counters[arm] = 0


class ElasticityBandit:
    """Multi-Armed Bandit using UCB1 weighted by Marginal PnL Headroom Elasticity."""

    def __init__(self, exploration_weight: float = 1.414) -> None:
        self.c = exploration_weight
        self.counts: dict[AlphaArm, int] = {arm: 0 for arm in AlphaArm}
        self.total_rewards: dict[AlphaArm, float] = {arm: 0.0 for arm in AlphaArm}
        # Baseline PnL achieved per arm (EXP-018 champion = +26.06 SOL on fresh30, +2.40 disjoint)
        self.best_pnl: dict[AlphaArm, float] = {
            AlphaArm.REPUTATION_BREADTH: 26.06,
            AlphaArm.SYBIL_BUNDLE_GATE: 26.06,
            AlphaArm.REGIME_ADAPTIVE: 26.06,
            AlphaArm.MULTI_BARRIER_STEPUP: 26.06,
            AlphaArm.ORTHOGONAL_CONSENSUS: 26.06,
        }
        # Theoretical PnL ceiling per arm based on cohort/oracle decomposition
        self.theoretical_caps: dict[AlphaArm, float] = {
            AlphaArm.REPUTATION_BREADTH: 45.0,    # Full participant roster + burner Sybil propagation
            AlphaArm.SYBIL_BUNDLE_GATE: 38.0,     # Clean bundle <= 2 + curve inventory exit exclusion
            AlphaArm.REGIME_ADAPTIVE: 42.0,       # Causal 24h regime gate (rec_r >= 0.04) + flow recall
            AlphaArm.MULTI_BARRIER_STEPUP: 65.0,  # Selective step-up to tp in {7, 10, 15} on runners
            AlphaArm.ORTHOGONAL_CONSENSUS: 58.0,  # S6E10-style multi-pillar consensus fusion
        }

    def compute_elasticity(self, arm: AlphaArm) -> float:
        """Compute marginal PnL elasticity for investing exploration budget in `arm`."""
        cur = max(1.0, self.best_pnl[arm])
        cap = self.theoretical_caps[arm]
        headroom_ratio = max(1.0, cap / cur)
        return max(0.05, (headroom_ratio ** 0.5) - 1.0)

    def select_arm(self, total_rounds: int) -> AlphaArm:
        """Select the highest-leverage arm via elasticity-weighted UCB1."""
        for arm in AlphaArm:
            if self.counts[arm] == 0:
                return arm

        best_arm = AlphaArm.SYBIL_BUNDLE_GATE
        best_score = -float("inf")

        for arm in AlphaArm:
            avg_reward = self.total_rewards[arm] / self.counts[arm]
            exploration = self.c * math.sqrt(math.log(max(1, total_rounds)) / self.counts[arm])
            elasticity = self.compute_elasticity(arm)
            ucb_score = (avg_reward + exploration) * (1.0 + elasticity)
            if ucb_score > best_score:
                best_score = ucb_score
                best_arm = arm

        return best_arm

    def update(self, arm: AlphaArm, reward: float, current_pnl: float | None = None) -> None:
        """Update bandit statistics with observed PnL reward."""
        self.counts[arm] += 1
        self.total_rewards[arm] += reward
        if current_pnl is not None and current_pnl > self.best_pnl[arm]:
            self.best_pnl[arm] = current_pnl


class ParetoArchive:
    """Maintains a non-dominated multi-objective Pareto frontier of valid policies."""

    def __init__(self, max_size: int = 32) -> None:
        self.max_size = max_size
        self.archive: list[PolicyCandidateState] = []

    @staticmethod
    def dominates(a: PolicyCandidateState, b: PolicyCandidateState) -> bool:
        """Return True if `a` Pareto-dominates `b` across (cv_pnl, oos_pnl, ex_best1, precision, worst_day)."""
        if not a.passed_gates:
            return False
        if not b.passed_gates:
            return True

        not_worse = (
            a.cv_pnl >= b.cv_pnl
            and a.oos_pnl >= b.oos_pnl
            and a.ex_best1 >= b.ex_best1
            and a.precision >= b.precision
            and a.worst_day >= b.worst_day
        )
        strictly_better = (
            a.cv_pnl > b.cv_pnl
            or a.oos_pnl > b.oos_pnl
            or a.ex_best1 > b.ex_best1
            or a.precision > b.precision
            or a.worst_day > b.worst_day
        )
        return not_worse and strictly_better

    def add(self, candidate: PolicyCandidateState) -> bool:
        """Add candidate if it passes promotion gates and is non-dominated."""
        if not candidate.passed_gates:
            return False

        for member in self.archive:
            if self.dominates(member, candidate):
                return False

        self.archive = [m for m in self.archive if not self.dominates(candidate, m)]
        self.archive.append(candidate)

        if len(self.archive) > self.max_size:
            self.archive.sort(key=lambda c: c.composite_utility, reverse=True)
            self.archive = self.archive[: self.max_size]
        return True

    def get_best(self, arm: AlphaArm | None = None) -> PolicyCandidateState | None:
        """Return the highest composite-utility candidate in the Pareto archive."""
        pool = [c for c in self.archive if arm is None or c.arm == arm]
        if not pool:
            return None
        return max(pool, key=lambda c: c.composite_utility)

    def synthesize_consensus_expression(self, top_k: int = 3) -> str:
        """S6E10-style multi-pillar consensus expression across top distinct score formulas."""
        seen_exprs: list[str] = []
        for cand in sorted(self.archive, key=lambda c: c.composite_utility, reverse=True):
            if cand.score_expr not in seen_exprs:
                seen_exprs.append(cand.score_expr)
            if len(seen_exprs) >= top_k:
                break
        if not seen_exprs:
            return "rep_buyer_rate5 + 0.22 * rep_best_buyer_rate5"
        if len(seen_exprs) == 1:
            return seen_exprs[0]
        weights = [0.60, 0.25, 0.15][: len(seen_exprs)]
        w_sum = sum(weights)
        terms = [f"{w / w_sum:.3f} * ({expr})" for w, expr in zip(weights, seen_exprs)]
        return " + ".join(terms)


def generate_policy_neighborhood(
    seed: ReputationPolicyConfig,
    radius: int = 1,
) -> list[ReputationPolicyConfig]:
    """Generate fine-grained causal hyperparameter neighbors around `seed`."""
    q_grid = sorted({seed.score_quantile, 0.9975, 0.998, 0.9985}) if radius == 1 else sorted(
        {seed.score_quantile, 0.997, 0.9975, 0.998, 0.9985, 0.999}
    )
    w_grid = sorted({seed.best_buyer_weight, 0.18, 0.20, 0.22, 0.25}) if radius == 1 else sorted(
        {seed.best_buyer_weight, 0.15, 0.18, 0.20, 0.22, 0.25, 0.30}
    )
    b_grid: list[float | None] = [seed.max_bundled_buys, 2.0, 3.0]
    m_grid: list[float | None] = [seed.min_mkt_hit5_24h, 0.04, 0.035]
    exit_grid: list[float | None] = [seed.max_curve_exit_share, 0.45, 0.50, None]
    step_grid: list[float | None] = [seed.step_up_tp, 7.0, None]

    seen: set[tuple[Any, ...]] = set()
    neighbors: list[ReputationPolicyConfig] = []

    for q in q_grid:
        for w in w_grid:
            for b in b_grid:
                for mkt in m_grid:
                    for ex in exit_grid:
                        for stp in step_grid:
                            cfg = dataclasses.replace(
                                seed,
                                score_quantile=q,
                                best_buyer_weight=w,
                                max_bundled_buys=b,
                                min_mkt_hit5_24h=mkt,
                                max_curve_exit_share=ex,
                                step_up_tp=stp,
                            )
                            key = (
                                cfg.base_tp,
                                cfg.score_quantile,
                                cfg.best_buyer_weight,
                                cfg.max_bundled_buys,
                                cfg.min_mkt_hit5_24h,
                                cfg.max_curve_exit_share,
                                cfg.regime_adaptive,
                                cfg.step_up_tp,
                            )
                            if key not in seen:
                                seen.add(key)
                                neighbors.append(cfg)

    neighbors.sort(
        key=lambda c: (
            abs(c.score_quantile - seed.score_quantile) * 1000.0
            + abs(c.best_buyer_weight - seed.best_buyer_weight) * 10.0
            + (0.0 if c.max_bundled_buys == seed.max_bundled_buys else 1.0)
            + (0.0 if c.min_mkt_hit5_24h == seed.min_mkt_hit5_24h else 0.75)
            + (0.0 if c.max_curve_exit_share == seed.max_curve_exit_share else 0.6)
            + (0.0 if c.step_up_tp == seed.step_up_tp else 0.5)
        )
    )
    return neighbors


class GlobalLeapOptimizer:
    """Master Global Leap Optimizer combining Basin Hopping, Elasticity Bandit & Pareto Archive."""

    def __init__(
        self,
        baseline_pnl: float = 26.06,
        leap_delta: float = 2.0,
        initial_temp: float = 1.0,
        cooling_rate: float = 0.88,
        min_temp: float = 0.05,
        seed: int = 2026,
    ) -> None:
        self.baseline_pnl = baseline_pnl
        self.leap_delta = leap_delta
        self.temp = initial_temp
        self.cooling_rate = cooling_rate
        self.min_temp = min_temp
        self.rng = random.Random(seed)
        self.bandit = ElasticityBandit()
        self.plateau_detector = PlateauDetector(window_size=2, min_delta_pnl=0.50)
        self.pareto = ParetoArchive()
        self.history: list[dict[str, Any]] = []

    def metropolis_accept(self, current_pnl: float, candidate_pnl: float) -> bool:
        """Metropolis criterion for maximizing PnL (accepts improvements + thermal jumps)."""
        if not math.isfinite(candidate_pnl):
            return False
        if candidate_pnl >= current_pnl:
            return True
        if self.temp <= 0.0:
            return False
        delta = current_pnl - candidate_pnl
        scale = max(2.0, abs(current_pnl) * 0.15)
        prob = math.exp(-delta / max(1e-6, scale * self.temp))
        return self.rng.random() < prob

    def cool_down(self) -> None:
        """Advance simulated annealing temperature schedule."""
        self.temp = max(self.min_temp, self.temp * self.cooling_rate)

    def apply_structural_kick(
        self,
        state: PolicyCandidateState,
        target_arm: AlphaArm | None = None,
    ) -> PolicyCandidateState:
        """Apply a non-local, non-collapsing structural kick to leap out of a local optimum basin.

        Remediation for F-29: Each arm mutates a distinct orthogonal dimension anchored on the
        EXP-018 safe floor (`max_bundled_buys=2.0`, `min_mkt_hit5_24h=0.04`) so the 5 arms never
        collapse to identical `(config, score_expr)` states.
        """
        arm = target_arm or state.arm
        cfg = state.config
        score_expr = state.score_expr
        min_a_sol = state.min_a_sol
        min_late_buy = state.min_late_buy
        mechanism = ""

        if arm == AlphaArm.SYBIL_BUNDLE_GATE:
            # Basin 1 Kick: Anti-Sybil Jito bundle gate + Cross-Venue curve inventory exit filter + causal 24h floor
            cfg = dataclasses.replace(
                cfg,
                score_quantile=0.9975,
                best_buyer_weight=0.22,
                max_bundled_buys=2.0,
                min_mkt_hit5_24h=0.04,
                max_curve_exit_share=0.45,
                step_up_tp=None,
            )
            score_expr = "rep_buyer_rate5 + 0.22 * rep_best_buyer_rate5"
            mechanism = "Basin 1: Anti-Sybil Jito bundle gate (<=2) + cross-venue curve exit gate (<=0.45) + 24h regime floor"

        elif arm == AlphaArm.MULTI_BARRIER_STEPUP:
            # Basin 2 Kick: Conjunctive step-up to tp=7 on top 0.08% reputation + AMM depth >= 180 SOL + causal 24h floor
            cfg = dataclasses.replace(
                cfg,
                best_buyer_weight=0.22,
                max_bundled_buys=2.0,
                min_mkt_hit5_24h=0.04,
                step_up_tp=7.0,
                step_up_quantile=0.9992,
                min_step_up_sol=180.0,
            )
            score_expr = "rep_buyer_rate5 + 0.22 * rep_best_buyer_rate5"
            mechanism = "Basin 2: Regime-gated conjunctive multi-barrier step-up (tp=7 at 99.92th pct + a_sol>=180 + rec_r>=0.04)"

        elif arm == AlphaArm.REGIME_ADAPTIVE:
            # Basin 3 Kick: Discrete causal 24h regime gate (rec_r >= 0.04) + late-flow acceleration filter
            cfg = dataclasses.replace(
                cfg,
                best_buyer_weight=0.22,
                max_bundled_buys=2.0,
                min_mkt_hit5_24h=0.04,
                min_late_buy_share=0.35,
                regime_adaptive=False,
                step_up_tp=None,
            )
            score_expr = "rep_buyer_rate5 + 0.22 * rep_best_buyer_rate5"
            mechanism = "Basin 3: Discrete causal 24h regime gate (rec_r>=0.04) + late-minute order-flow acceleration (>=0.35)"

        elif arm == AlphaArm.REPUTATION_BREADTH:
            # Basin 4 Kick: Confidence-weighted reputation breadth + 0.25 best-buyer tie-breaker + causal 24h floor
            cfg = dataclasses.replace(
                cfg,
                best_buyer_weight=0.25,
                max_bundled_buys=2.0,
                min_mkt_hit5_24h=0.04,
                step_up_tp=None,
            )
            score_expr = "rep_buyer_rate5 + 0.25 * rep_best_buyer_rate5 + 0.015 * rep_known_share"
            mechanism = "Basin 4: Broadened buyer reputation + 0.25 best-buyer tie-breaker + known-share confidence bonus"

        else:
            # Basin 5 Kick (S6E10 Orthogonal Consensus): Fuse Pareto-optimal score expressions + regime & bundle gates + step-up
            cfg = dataclasses.replace(
                cfg,
                best_buyer_weight=0.22,
                max_bundled_buys=2.0,
                min_mkt_hit5_24h=0.04,
                step_up_tp=7.0,
                step_up_quantile=0.9992,
                min_step_up_sol=180.0,
            )
            score_expr = self.pareto.synthesize_consensus_expression(top_k=3)
            if score_expr in (
                "rep_buyer_rate5 + 0.2 * rep_best_buyer_rate5",
                "rep_buyer_rate5 + 0.22 * rep_best_buyer_rate5",
            ):
                score_expr = (
                    "0.75 * (rep_buyer_rate5 + 0.22 * rep_best_buyer_rate5) "
                    "+ 0.25 * (rep_buyer_rate5 + 0.25 * rep_best_buyer_rate5 + 0.015 * rep_known_share)"
                )
            mechanism = "Basin 5: S6E10 multi-pillar consensus score + causal 24h regime gate + bundle<=2 + selective tp=7 step-up"

        return PolicyCandidateState(
            arm=arm,
            name=f"{arm.value}_leap",
            config=cfg,
            score_expr=score_expr,
            min_a_sol=min_a_sol,
            min_late_buy=min_late_buy,
            metadata={"kicked": True, "mechanism": mechanism},
        )
