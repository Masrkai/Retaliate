"""Learned decision core (M4): JAX policy behind the M2 dict contracts.

Registered as ``learned``. Set the active policy with
``set_policy(params, env)`` (params from BC/PPO checkpoints), then the
headless controller and Godot path treat it exactly like a classical
core. Decisions are greedy (argmax) so the core is deterministic,
satisfying the contract tests in docs/components/agent.md section 7.6.
"""
import jax
import jax.numpy as jnp
import numpy as np

from tradewar.agents.registry import register_core
from tradewar.agents.schemas import JAX_ACTION_KINDS
from tradewar.envs.jax_env import SHOCK_KINDS, EnvState, make_env
from tradewar.training.policy import (
    build_features,
    greedy_actions,
    personalities_to_array,
)

_KIND_NAMES = ("do_nothing",) + tuple(JAX_ACTION_KINDS)
_TIER_NAMES = ("low", "medium", "high")

_STATE = {"params": None, "env": None}


def set_policy(params, env=None):
    _STATE["params"] = params
    _STATE["env"] = env if env is not None else make_env()


def clear_policy():
    _STATE["params"] = None
    _STATE["env"] = None


def _mask_array(ctx, env):
    n, s = env.num_actors, env.num_sectors
    arr = np.zeros((env.num_kinds, n, s, 3), dtype=bool)
    actor = ctx["actor"]
    actor_idx = env.actor_ids.index(actor)
    mask = ctx["mask"]

    def fill(kind_idx, per_partner):
        for p_idx, partner in enumerate(env.actor_ids):
            if partner == actor:
                continue
            for s_idx, sector in enumerate(env.sector_ids):
                tiers = per_partner.get(partner, {}).get(sector, {})
                for t_idx, tier in enumerate(_TIER_NAMES):
                    arr[kind_idx, p_idx, s_idx, t_idx] = bool(tiers.get(tier, False))

    # JAX kind order: 1..7 v2 kinds (indices 0..6), then v3 kinds.
    for kind_idx, key in enumerate(
        ("raise", "cut", "propose_deal", "accept_deal", "exemption", "dispute")
    ):
        fill(kind_idx, mask.get(key, {}))
    for s_idx, sector in enumerate(env.sector_ids):
        tiers = mask.get("subsidize", {}).get(sector, {})
        for t_idx, tier in enumerate(_TIER_NAMES):
            arr[6, actor_idx, s_idx, t_idx] = bool(tiers.get(tier, False))
    # join_bloc (7): partner axis carries bloc indices.
    for b_idx, bloc_id in enumerate(getattr(env, "bloc_ids", ())):
        if mask.get("join_bloc", {}).get(bloc_id):
            arr[7, b_idx, :, :] = True
    # leave_bloc (8): self partner convention.
    if mask.get("leave_bloc"):
        arr[8, actor_idx, :, :] = True
    fill(9, mask.get("export_impose", {}))
    fill(10, mask.get("export_lift", {}))
    # Retaliate kinds (11=mirror, 12=sector, 13=broad): oracle mask is
    # per-partner mode flags; expand to the (partner, sector, tier) mask.
    ret_mask = mask.get("retaliate", {}) or {}
    for p_idx, partner in enumerate(env.actor_ids):
        if partner == actor:
            continue
        entry = ret_mask.get(partner, {})
        if entry.get("mirror"):
            arr[11, p_idx, :, :] = True
        if entry.get("broad"):
            arr[13, p_idx, :, :] = True
        matched = entry.get("sector_matched", {}) or {}
        for s_idx, sector in enumerate(env.sector_ids):
            if matched.get(sector):
                arr[12, p_idx, s_idx, :] = True
    fill(14, mask.get("remedy", {}))
    return arr


def _features_for_ctx(ctx, env):
    actor = ctx["actor"]
    i = env.actor_ids.index(actor)
    n, s = env.num_actors, env.num_sectors
    tariffs = np.zeros((n, n, s))
    matrix = ctx["observation"]["tariff_matrix"]
    for a_idx, importer in enumerate(env.actor_ids):
        for b_idx, exporter in enumerate(env.actor_ids):
            for k_idx, sector in enumerate(env.sector_ids):
                tariffs[a_idx, b_idx, k_idx] = float(matrix[importer][exporter][sector])
    tariffs_j = jnp.asarray(tariffs)
    own = ctx["observation"]["own_stats"]
    approval = np.zeros(n); approval[i] = float(own["approval"])
    capital = np.zeros(n); capital[i] = float(own["political_capital"])
    reserves = np.zeros(n); reserves[i] = float(own["reserves"])
    obs_ctx = ctx["observation"]
    proposals = np.zeros((n, n, s), dtype=bool)
    prop_expiry = np.zeros((n, n, s), dtype=np.int32)
    for prop in obs_ctx.get("incoming_proposals", []):
        if prop.get("proposer") in env.actor_ids and prop.get("partner") in env.actor_ids:
            proposals[
                env.actor_ids.index(prop["proposer"]),
                env.actor_ids.index(prop["partner"]),
                env.sector_ids.index(prop["sector"]),
            ] = True
            prop_expiry[
                env.actor_ids.index(prop["proposer"]),
                env.actor_ids.index(prop["partner"]),
                env.sector_ids.index(prop["sector"]),
            ] = int(prop.get("expires_turn", 0))
    credibility = np.full((n, n), 0.5)
    for partner, value in (obs_ctx.get("credibility") or {}).items():
        j = env.actor_ids.index(partner)
        credibility[i, j] = credibility[j, i] = float(value)
    dispute = np.zeros((n, s))
    for sector, value in (obs_ctx.get("dispute_pressure") or {}).items():
        dispute[i, env.sector_ids.index(sector)] = float(value)
    sub_boost = np.zeros((n, s))
    sub_remain = np.zeros((n, s), dtype=np.int32)
    for sector, entry in (obs_ctx.get("subsidies") or {}).items():
        k = env.sector_ids.index(sector)
        sub_boost[i, k] = float(entry.get("boost", 0.0))
        sub_remain[i, k] = int(entry.get("remaining", 0))
    # Schema v3 reconstruction from the dict observation (best effort:
    # remedies/filings are own-row only, as in the oracle observation).
    bloc_ids = getattr(env, "bloc_ids", ())
    membership = obs_ctx.get("membership") or {}
    bloc_arr = np.array([
        bloc_ids.index(membership.get(a)) if membership.get(a) in bloc_ids else -1
        for a in env.actor_ids
    ], dtype=np.int32)
    restrict = np.zeros((n, n, s))
    for exporter, by_imp in (obs_ctx.get("export_restrictions") or {}).items():
        for importer, by_sec in (by_imp or {}).items():
            for sector, value in (by_sec or {}).items():
                restrict[env.actor_ids.index(exporter), env.actor_ids.index(importer),
                         env.sector_ids.index(sector)] = float(value)
    remedy_level = np.full((n, n, s), -1.0)
    remedy_remain = np.zeros((n, n, s), dtype=np.int32)
    for partner, by_sec in (obs_ctx.get("remedies") or {}).items():
        for sector, entry in (by_sec or {}).items():
            remedy_level[i, env.actor_ids.index(partner), env.sector_ids.index(sector)] = float(entry.get("level", -1.0))
            remedy_remain[i, env.actor_ids.index(partner), env.sector_ids.index(sector)] = int(entry.get("remaining", 0))
    last_step_arr = np.zeros((n, n, s))
    for source, by_sec in (obs_ctx.get("incoming_raises_last_turn") or {}).items():
        for sector, step in (by_sec or {}).items():
            last_step_arr[env.actor_ids.index(source), i, env.sector_ids.index(sector)] = float(step)
    shock = (obs_ctx.get("global") or {}).get("active_shock") or {}
    shock_kind = SHOCK_KINDS.index(shock["kind"]) + 1 if shock.get("kind") in SHOCK_KINDS else 0
    shock_actor = env.actor_ids.index(shock["actor"]) if shock.get("actor") in env.actor_ids else -1
    state = EnvState(
        tariffs=tariffs_j,
        approval=jnp.asarray(approval),
        capital=jnp.asarray(capital),
        reserves=jnp.asarray(reserves),
        turn=jnp.asarray(int(obs_ctx.get("turn", 1)), dtype=jnp.int32),
        rng=jax.random.PRNGKey(0),
        proposals=jnp.asarray(proposals),
        proposal_expiry=jnp.asarray(prop_expiry),
        deal_level=jnp.full((n, n, s), -1.0),
        deal_expiry=jnp.zeros((n, n, s), dtype=jnp.int32),
        credibility=jnp.asarray(credibility),
        dispute_pressure=jnp.asarray(dispute),
        subsidy_boost=jnp.asarray(sub_boost),
        subsidy_remaining=jnp.asarray(sub_remain),
        shock_kind=jnp.asarray(shock_kind, dtype=jnp.int32),
        shock_actor=jnp.asarray(shock_actor, dtype=jnp.int32),
        shock_magnitude=jnp.asarray(float(shock.get("magnitude", 0.0))),
        shock_remaining=jnp.asarray(int(shock.get("remaining", 0)), dtype=jnp.int32),
        shock_cooldown=jnp.asarray(0, dtype=jnp.int32),
        last_dir=jnp.zeros((n, n, s), dtype=jnp.int32),
        last_dir_turn=jnp.full((n, n, s), -100, dtype=jnp.int32),
        bloc_id=jnp.asarray(bloc_arr),
        bloc_cooldown_until=jnp.zeros((n,), dtype=jnp.int32),
        export_restrict=jnp.asarray(restrict),
        remedy_level=jnp.asarray(remedy_level),
        remedy_remaining=jnp.asarray(remedy_remain),
        dispute_filed_turn=jnp.full((n, n, s), -100, dtype=jnp.int32),
        last_step=jnp.asarray(last_step_arr),
    )
    obs = env.observation(state)
    pers = personalities_to_array(env, {actor: ctx["personality"]})
    feats = build_features(env, obs, pers)
    return np.asarray(feats[i]), _mask_array(ctx, env)


@register_core("learned")
def learned(contexts, rngs=None):
    """Greedy learned-policy decisions for a batch of contexts."""
    params = _STATE["params"]
    if params is None:
        raise ValueError("learned core used before set_policy(params, env); see tradewar.agents.learned")
    env = _STATE["env"]
    if not contexts:
        return {}
    xs, masks = [], []
    for ctx in contexts:
        x, m = _features_for_ctx(ctx, env)
        xs.append(x)
        masks.append(m)
    x = jnp.asarray(np.stack(xs))
    m = jnp.asarray(np.stack(masks))
    acts = np.asarray(
        greedy_actions(params, x, m, env.num_actors, env.num_sectors, env.action_budget)
    )
    out = {}
    for idx, ctx in enumerate(contexts):
        actions = []
        for slot in range(env.action_budget):
            kind, partner, sector, tier = (int(v) for v in acts[idx, slot])
            if kind == 0:
                continue
            kind_name = _KIND_NAMES[kind]
            if kind_name == "join_bloc":
                actions.append({
                    "type": "join_bloc",
                    "partner": env.bloc_ids[partner],
                    "sector": env.sector_ids[sector],
                    "tier": _TIER_NAMES[tier],
                })
                continue
            if kind_name == "leave_bloc":
                actions.append({"type": "leave_bloc", "sector": env.sector_ids[sector]})
                continue
            if kind_name == "retaliate_mirror":
                actions.append({
                    "type": "retaliate", "partner": env.actor_ids[partner],
                    "sector": "mirror", "tier": _TIER_NAMES[tier],
                })
                continue
            if kind_name == "retaliate_broad":
                actions.append({
                    "type": "retaliate", "partner": env.actor_ids[partner],
                    "sector": "broad", "tier": _TIER_NAMES[tier],
                })
                continue
            if kind_name == "retaliate_sector":
                actions.append({
                    "type": "retaliate", "partner": env.actor_ids[partner],
                    "sector": env.sector_ids[sector], "tier": _TIER_NAMES[tier],
                })
                continue
            action = {
                "type": kind_name,
                "sector": env.sector_ids[sector],
                "tier": _TIER_NAMES[tier],
            }
            if kind_name != "subsidize":
                action["partner"] = env.actor_ids[partner]
            actions.append(action)
        out[ctx["actor"]] = actions or [{"type": "do_nothing"}]
    return out
