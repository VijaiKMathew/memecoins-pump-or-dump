"""qaggle shared library for memecoins-pump-or-dump."""

# ruff: noqa: F401

from __future__ import annotations

from qaggle.agents import load_agents, role_command
from qaggle.metric import (
    FEE,
    LOSS_FLOOR,
    TP_MAX,
    TP_MIN,
    pnl_single,
    pnl_sum,
    pnl_vectorized,
)
from qaggle.runlog import append_event, events_log_path

__all__ = [
    "FEE",
    "LOSS_FLOOR",
    "TP_MAX",
    "TP_MIN",
    "append_event",
    "events_log_path",
    "load_agents",
    "pnl_single",
    "pnl_sum",
    "pnl_vectorized",
    "role_command",
]

try:
    from qaggle.harness import (
        AlphaArm,
        ElasticityBandit,
        GlobalLeapOptimizer,
        ParetoArchive,
        PlateauDetector,
        PolicyCandidateState,
        generate_policy_neighborhood,
    )
    from qaggle.policy import (
        ReputationPolicyConfig,
        apply_reputation_policy,
        calibrate_policy_thresholds,
        compute_reputation_score,
        walk_forward_reputation_policy,
    )

    __all__.extend([
        "AlphaArm",
        "ElasticityBandit",
        "GlobalLeapOptimizer",
        "ParetoArchive",
        "PlateauDetector",
        "PolicyCandidateState",
        "ReputationPolicyConfig",
        "apply_reputation_policy",
        "calibrate_policy_thresholds",
        "compute_reputation_score",
        "generate_policy_neighborhood",
        "walk_forward_reputation_policy",
    ])
except ImportError:
    pass
