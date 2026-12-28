"""M4 learned agents: pure-JAX policy, behavior cloning, PPO self-play.

Design: docs/training.md (M4 implementation). Settings:
configs/training/bc.json and configs/training/ppo.json.
"""
from tradewar.training.policy import (
    FEATURE_DIM_NOTE,
    build_features,
    entropy,
    greedy_actions,
    init_params,
    log_prob,
    personality_dim,
    policy_forward,
    sample_actions,
)

__all__ = [
    "FEATURE_DIM_NOTE",
    "personality_dim",
    "build_features",
    "entropy",
    "greedy_actions",
    "init_params",
    "log_prob",
    "policy_forward",
    "sample_actions",
]
