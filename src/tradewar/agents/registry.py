"""Agent registry and roster loading (docs/components/agent.md section 7.4).

Config refers only to registered core names; adding a core never touches
the engine or controller. Composition = per-actor {core, personality},
with optional difficulty-preset core overrides (agent.md section 5).
"""
import json
from pathlib import Path

from tradewar.agents.schemas import PERSONALITY_FIELDS, default_personality

CORE_REGISTRY = {}


def register_core(name):
    def decorator(fn):
        if name in CORE_REGISTRY:
            raise ValueError(f"duplicate agent core registration: {name}")
        CORE_REGISTRY[name] = fn
        fn.core_name = name
        return fn

    return decorator


def _register_classical_cores():
    # Namespace packages have no __init__.py side effect, so importing the
    # classical module here (lazily, at lookup time) is what registers its
    # cores. Top-level would be circular: classical imports register_core.
    from tradewar.agents import classical  # noqa: F401


def get_core(name):
    _register_classical_cores()
    try:
        return CORE_REGISTRY[name]
    except KeyError:
        raise ValueError(
            f"unknown agent core {name!r}; registered: {sorted(CORE_REGISTRY)}"
        ) from None


def core_names():
    _register_classical_cores()
    return sorted(CORE_REGISTRY)


def load_roster(path=None):
    if path is None:
        path = (
            Path(__file__).resolve().parents[3]
            / "configs" / "agents" / "classical_roster.json"
        )
    with open(path) as f:
        roster = json.load(f)
    for actor, entry in roster.get("composition", {}).items():
        get_core(entry["core"])
        unknown = set(entry.get("personality", {})) - set(PERSONALITY_FIELDS) - {"sector_priority"}
        if unknown:
            raise ValueError(f"{actor} personality has unknown fields: {sorted(unknown)}")
    return roster


def build_composition(actor_ids, roster, preset=None):
    """Resolve a roster into {actor: {core, personality}} for `actor_ids`."""
    override = None
    if preset is not None:
        presets = roster.get("difficulty_presets", {})
        if preset not in presets:
            raise ValueError(f"unknown difficulty preset: {preset}")
        override = presets[preset]["core"]
        get_core(override)
    composition = {}
    raw = roster.get("composition", {})
    for actor in actor_ids:
        if actor not in raw:
            raise ValueError(f"roster has no composition entry for {actor}")
        entry = raw[actor]
        core = override or entry["core"]
        get_core(core)
        personality = {}
        authored = entry.get("personality", {})
        for field in PERSONALITY_FIELDS:
            if field in authored:
                value = float(authored[field])
                if not 0.0 <= value <= 1.0:
                    raise ValueError(f"{actor} personality {field} must be in [0, 1]")
                personality[field] = value
        if "sector_priority" in authored:
            personality["sector_priority"] = {
                sector: float(value)
                for sector, value in authored["sector_priority"].items()
            }
        composition[actor] = {"core": core, "personality": personality}
    return composition


def with_default_personality(personality, sectors):
    merged = default_personality(sectors)
    merged.update(personality or {})
    return merged
