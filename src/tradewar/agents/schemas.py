"""Versioned agent contracts for M2 (docs/components/agent.md section 7.3).

Observation and mask dicts are produced by the engine
(tradewar/engine/multi_country.build_observation / build_mask); agents
only consume them. The action dict is the factored vocabulary shared by
classical cores, the turn controller, and (via absolute levels) the
human Godot payload: {type, partner, sector, tier} or do_nothing.
Loading a mismatched schema version must fail loudly (agent.md 7.3).
"""
from tradewar.engine.multi_country import SCHEMA_VERSION

__all__ = [
    "SCHEMA_VERSION",
    "ACTION_TYPES",
    "ACTION_KINDS",
    "JAX_ACTION_KINDS",
    "TIERS",
    "PERSONALITY_FIELDS",
    "default_personality",
    "make_context",
    "validate_action",
]

# Schema v3 factored vocabulary (order matches the JAX kind codes 1..7
# for the v2 kinds; v3 kinds append at 8..15 in JAX_ACTION_KINDS, where
# the Python-side "retaliate" splits into three JAX kinds by mode).
ACTION_KINDS = (
    "raise_tariff",
    "cut_tariff",
    "propose_deal",
    "accept_deal",
    "grant_exemption",
    "file_dispute",
    "subsidize",
    "join_bloc",
    "leave_bloc",
    "impose_export_control",
    "lift_export_control",
    "retaliate",
    "apply_remedy",
)
# JAX kind names (index = kind code, 0 = do_nothing). Retaliate modes
# are separate kinds here; the Python dict uses type="retaliate" with
# sector="mirror"/"broad"/<sector id> for sector_matched.
JAX_ACTION_KINDS = ACTION_KINDS[:11] + (
    "retaliate_mirror",
    "retaliate_sector",
    "retaliate_broad",
    "apply_remedy",
)
RETALIATE_MODES = ("mirror", "broad")
ACTION_TYPES = ACTION_KINDS + ("do_nothing",)
TIERS = ("low", "medium", "high")
PERSONALITY_FIELDS = (
    "aggression",
    "retaliation_proportion",
    "patience",
    "deal_seeking",
    "risk_tolerance",
    "trust_decay",
)


def default_personality(sectors):
    """Neutral personality vector (fields canonical in docs/parameters.md)."""
    personality = {field: 0.5 for field in PERSONALITY_FIELDS}
    personality["sector_priority"] = {sector: 0.5 for sector in sectors}
    return personality


def validate_action(action, actor, actors, sectors):
    """Raise ValueError unless `action` is a well-formed factored action."""
    if not isinstance(action, dict):
        raise ValueError("action must be a dict")
    kind = action.get("type")
    if kind not in ACTION_TYPES:
        raise ValueError(f"unknown action type: {kind}")
    if kind == "do_nothing":
        return action
    if kind == "leave_bloc":
        return action
    if kind == "join_bloc":
        # Partner field carries the bloc id (validated against the
        # world config by the engine; schemas stay config-agnostic).
        partner = action.get("partner")
        if not isinstance(partner, str) or not partner or partner == actor:
            raise ValueError(f"invalid bloc for {actor}: {partner}")
        return action
    if kind == "retaliate":
        # Sector field carries the mode: "mirror"/"broad" or a sector
        # id (sector_matched). Partner validation below applies.
        partner = action.get("partner")
        if partner == actor or partner not in actors:
            raise ValueError(f"invalid partner for {actor}: {partner}")
        mode = action.get("sector")
        if mode not in sectors and mode not in RETALIATE_MODES:
            raise ValueError(f"invalid retaliate mode/sector: {mode}")
        if action.get("tier", "medium") not in TIERS:
            raise ValueError(f"invalid tier: {action.get('tier')}")
        return action
    partner = action.get("partner")
    sector = action.get("sector")
    tier = action.get("tier", "medium")
    if kind == "subsidize":
        # Subsidy targets the actor's own sector; partner is optional and
        # must be the actor itself when present.
        if partner is not None and partner != actor:
            raise ValueError(f"invalid partner for {actor}: {partner}")
    elif partner == actor or partner not in actors:
        raise ValueError(f"invalid partner for {actor}: {partner}")
    if sector not in sectors:
        raise ValueError(f"invalid sector: {sector}")
    if tier not in TIERS:
        raise ValueError(f"invalid tier: {tier}")
    return action


def make_context(actor, observation, mask, personality, sectors):
    """Assemble one agent decision context, rejecting schema mismatches."""
    for name, payload in (("observation", observation), ("mask", mask)):
        version = payload.get("schema_version")
        if version != SCHEMA_VERSION:
            raise ValueError(
                f"{name} schema version {version!r} != supported {SCHEMA_VERSION}"
            )
    if observation.get("actor") != actor or mask.get("actor") != actor:
        raise ValueError("observation/mask actor mismatch with context actor")
    merged = default_personality(sectors)
    merged.update(personality or {})
    priorities = dict(merged.get("sector_priority") or {})
    for sector in sectors:
        priorities.setdefault(sector, 0.5)
    merged["sector_priority"] = priorities
    return {
        "schema_version": SCHEMA_VERSION,
        "actor": actor,
        "observation": observation,
        "mask": mask,
        "personality": merged,
    }
