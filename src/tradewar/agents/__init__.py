"""Agent layer: versioned contracts, registry, classical cores (M2).

Importing this package registers the classical cores. Learned cores
arrive at M4 behind the same contracts (docs/components/agent.md).
"""
from tradewar.agents import classical  # noqa: F401  (registers cores)
from tradewar.agents.registry import build_composition, get_core, load_roster

# The learned core (tradewar.agents.learned) registers itself on import;
# it is imported explicitly by training/evaluation code so the classical
# path stays importable without the JAX stack.
__all__ = ["classical", "build_composition", "get_core", "load_roster"]
