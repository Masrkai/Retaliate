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
from tradewar.envs.jax_env import EnvState, make_env
from tradewar.training.policy import (
    build_features,
    greedy_actions,
    personalities_to_array,
)

_KIND_NAMES = ("do_nothing", "raise_tariff", "cut_tariff")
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
    arr = np.zeros((2, n, s, 3), dtype=bool)
    actor = ctx["actor"]
    for kind_idx, key in enumerate(("raise", "cut")):
        per_partner = ctx["mask"].get(key, {})
        for p_idx, partner in enumerate(env.actor_ids):
            if partner == actor:
                continue
            for s_idx, sector in enumerate(env.sector_ids):
                tiers = per_partner.get(partner, {}).get(sector, {})
                for t_idx, tier in enumerate(_TIER_NAMES):
                    arr[kind_idx, p_idx, s_idx, t_idx] = bool(tiers.get(tier, False))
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
    state = EnvState(
        tariffs=tariffs_j,
        approval=jnp.asarray(approval),
        capital=jnp.asarray(capital),
        reserves=jnp.asarray(reserves),
        turn=jnp.asarray(int(ctx["observation"].get("turn", 1)), dtype=jnp.int32),
        rng=jax.random.PRNGKey(0),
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
            actions.append(
                {
                    "type": _KIND_NAMES[kind],
                    "partner": env.actor_ids[partner],
                    "sector": env.sector_ids[sector],
                    "tier": _TIER_NAMES[tier],
                }
            )
        out[ctx["actor"]] = actions or [{"type": "do_nothing"}]
    return out
