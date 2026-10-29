"""qaggle shared library for memecoins-pump-or-dump."""

from __future__ import annotations

from qaggle.agents import load_agents, role_command
from qaggle.metric import FEE, LOSS_FLOOR, TP_MAX, TP_MIN, pnl_single, pnl_sum, pnl_vectorized
from qaggle.runlog import append_event, events_log_path

__all__ = [
    "FEE",
    "LOSS_FLOOR",
    "TP_MIN",
    "TP_MAX",
    "pnl_single",
    "pnl_sum",
    "pnl_vectorized",
    "load_agents",
    "role_command",
    "append_event",
    "events_log_path",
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
        "ReputationPolicyConfig",
        "compute_reputation_score",
        "calibrate_policy_thresholds",
        "apply_reputation_policy",
        "walk_forward_reputation_policy",
        "AlphaArm",
        "ElasticityBandit",
        "GlobalLeapOptimizer",
        "ParetoArchive",
        "PlateauDetector",
        "PolicyCandidateState",
        "generate_policy_neighborhood",
    ])
except ImportError:
    pass
