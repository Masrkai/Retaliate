"""M4 learned policy: pure-JAX MLP with factored masked heads.

One shared network for all actors (parameter sharing). Per-actor
features come from the JAX env observation (tariffs, own stats,
own outcome, global) plus static world data and the personality
vector, with an actor one-hot for identity. Actions are
``action_budget`` independent slots; within a slot the distribution
is hierarchical: kind (do_nothing/raise/cut) masked by legality,
then partner, sector, and tier masked by the engine mask
conditioned on the earlier choices. ``do_nothing`` slots carry no
partner/sector/tier term. All sampling uses Gumbel argmax tricks
so shapes stay fixed under ``jit``/``vmap`` with no data-dependent
control flow.
"""
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from tradewar.agents.schemas import PERSONALITY_FIELDS
from tradewar.engine import multi_country

_MASKED = -1e30
FEATURE_DIM_NOTE = "dim = 4*N*S + 2*S + 14 + N + personality_dim(env)"


def personality_dim(env):
    return len(PERSONALITY_FIELDS) + env.num_sectors


def personalities_to_array(env, personalities):
    """{actor: personality dict} (or (N,P) array) -> (N, 6+S) float array."""
    if personalities is None:
        arr = np.full((env.num_actors, personality_dim(env)), 0.5)
        return jnp.asarray(arr)
    if isinstance(personalities, np.ndarray) or hasattr(personalities, "shape"):
        return jnp.asarray(personalities)
    rows = []
    for actor in env.actor_ids:
        entry = personalities.get(actor, {}) if isinstance(personalities, dict) else {}
        if "personality" in entry:
            entry = entry["personality"]
        row = [float(entry.get(f, 0.5)) for f in PERSONALITY_FIELDS]
        priorities = entry.get("sector_priority") or {}
        row += [float(priorities.get(s, 0.5)) for s in env.sector_ids]
        rows.append(row)
    return jnp.asarray(np.asarray(rows, dtype=np.float64))


def feature_dim(env):
    n, s = env.num_actors, env.num_sectors
    # Base blocks plus schema-v3 blocks appended in build_features:
    # bloc id scalar (1) + same-bloc row (n) + imposed/received
    # restriction rows (2 * n * s).
    return 4 * n * s + 2 * s + 5 + 7 + 2 + personality_dim(env) + n + n * s + n + 2 * s + 6 + 1 + n + 2 * n * s


def build_features(env, obs, personalities):
    """Per-actor feature matrix (N, F) from a JAX env observation."""
    n, s = env.num_actors, env.num_sectors
    tariffs = obs["tariffs"]
    scale = jnp.where(env.tariff_ceiling > 0, env.tariff_ceiling, 1.0)
    row = tariffs / scale
    col = jnp.transpose(tariffs, (1, 0, 2)) / scale
    flows = env.baseline_flows[:, :n, :]
    imp_denom = jnp.where(env.baseline_imports_sector > 0, env.baseline_imports_sector, 1.0)
    import_share = flows / imp_denom[:, None, :]
    exp_denom = jnp.where(env.baseline_exports_sector > 0, env.baseline_exports_sector, 1.0)
    export_share = jnp.transpose(flows, (1, 0, 2)) / exp_denom[:, None, :]
    sector_feats = jnp.concatenate(
        [env.lobbying, env.domestic_output / jnp.where(env.gdp > 0, env.gdp, 1.0)[:, None]],
        axis=-1,
    )
    gdp_norm = (env.gdp / jnp.max(jnp.where(env.gdp > 0, env.gdp, 1.0)))[:, None]
    own_stats = jnp.concatenate([obs["actor_stats"], gdp_norm], axis=-1)
    own_outcome = jnp.clip(obs["own_outcome"], -10.0, 10.0)
    global_feats = jnp.broadcast_to(obs["global_stats"], (n, obs["global_stats"].shape[0]))
    proposals_in = jnp.transpose(obs["proposals"], (1, 0, 2)).astype(jnp.float64)
    shock_feats = jnp.broadcast_to(obs["shock_feats"], (n, obs["shock_feats"].shape[0]))
    # Schema v3 blocks (absent in hand-built legacy obs dicts -> zeros).
    bloc_id = obs.get("bloc_id", jnp.full((n,), -1, dtype=jnp.int32))
    same_bloc = ((bloc_id[:, None] == bloc_id[None, :]) & (bloc_id[:, None] >= 0)).astype(jnp.float64)
    bloc_scalar = (jnp.maximum(bloc_id, 0).astype(jnp.float64) / max(1, getattr(env, "num_blocs", 1)))[:, None]
    restrict = obs.get("export_restrict", jnp.zeros((n, n, s)))
    restrict_received = jnp.transpose(restrict, (1, 0, 2)).reshape(n, n * s)
    restrict_imposed = restrict.reshape(n, n * s)
    parts = [
        row.reshape(n, n * s),
        col.reshape(n, n * s),
        import_share.reshape(n, n * s),
        export_share.reshape(n, n * s),
        sector_feats,
        own_stats,
        own_outcome,
        global_feats,
        jnp.asarray(personalities),
        jnp.eye(n),
        proposals_in.reshape(n, n * s),
        obs["credibility"],
        obs["dispute_pressure"],
        obs["subsidy_boost"],
        shock_feats,
        bloc_scalar,
        same_bloc,
        restrict_imposed,
        restrict_received,
    ]
    return jnp.clip(jnp.concatenate(parts, axis=-1), -10.0, 10.0)


def init_params(key, in_dim, num_actors, num_sectors, action_budget, hidden=128, num_kinds=3):
    keys = jax.random.split(key, 8)

    def xavier(k, fan_in, fan_out, scale=1.0):
        limit = scale * np.sqrt(6.0 / (fan_in + fan_out))
        return jax.random.uniform(k, (fan_in, fan_out), dtype=jnp.float64, minval=-limit, maxval=limit)

    def small(k, fan_in, fan_out):
        return jax.random.normal(k, (fan_in, fan_out), dtype=jnp.float64) * 0.01

    k = action_budget
    return {
        "w1": xavier(keys[0], in_dim, hidden),
        "b1": jnp.zeros(hidden),
        "w2": xavier(keys[1], hidden, hidden),
        "b2": jnp.zeros(hidden),
        "kind_w": small(keys[2], hidden, k * (num_kinds + 1)),
        "kind_b": jnp.zeros(k * (num_kinds + 1)),
        "partner_w": small(keys[3], hidden, k * num_actors),
        "partner_b": jnp.zeros(k * num_actors),
        "sector_w": small(keys[4], hidden, k * num_sectors),
        "sector_b": jnp.zeros(k * num_sectors),
        "tier_w": small(keys[5], hidden, k * 3),
        "tier_b": jnp.zeros(k * 3),
        "value_w": small(keys[6], hidden, 1),
        "value_b": jnp.zeros(1),
    }


def policy_forward(params, x, num_actors, num_sectors, action_budget):
    k = action_budget
    num_kinds = params["kind_w"].shape[1] // k - 1
    lead = x.shape[:-1]
    h = jnp.tanh(x @ params["w1"] + params["b1"])
    h = jnp.tanh(h @ params["w2"] + params["b2"])
    return {
        "kind": (h @ params["kind_w"] + params["kind_b"]).reshape(lead + (k, num_kinds + 1)),
        "partner": (h @ params["partner_w"] + params["partner_b"]).reshape(lead + (k, num_actors)),
        "sector": (h @ params["sector_w"] + params["sector_b"]).reshape(lead + (k, num_sectors)),
        "tier": (h @ params["tier_w"] + params["tier_b"]).reshape(lead + (k, 3)),
        "value": (h @ params["value_w"] + params["value_b"])[..., 0],
    }


def _derived_masks(mask):
    partner_any = mask.any(axis=-1).any(axis=-1)  # (..., K, N)
    sector_any = mask.any(axis=-1)  # (..., K, N, S)
    ones = jnp.ones(mask.shape[:-4] + (1,), dtype=bool)
    kind_mask = jnp.concatenate([ones, partner_any.any(axis=-1)], axis=-1)  # (..., K+1)
    return kind_mask, partner_any, sector_any


def _masked(logits, allowed):
    return jnp.where(allowed, logits, _MASKED)


def _flatten(logits_dict, mask, actions=None):
    """Flatten leading batch and slot dims into rows of (kind, partner, ...)."""
    kind_logits = logits_dict["kind"]
    lead, k = kind_logits.shape[:-2], kind_logits.shape[-2]

    def flat_slots(a):
        return a.reshape(int(np.prod(lead)) * k, *a.shape[len(lead) + 1:])

    def flat_mask(a):
        # Masks have no slot axis; broadcast over slots, then flatten.
        expanded = jnp.broadcast_to(
            jnp.expand_dims(a, axis=len(lead)), lead + (k,) + a.shape[len(lead):]
        )
        return expanded.reshape(int(np.prod(lead)) * k, *expanded.shape[len(lead) + 1:])

    kind_mask, partner_any, sector_any = _derived_masks(mask)
    out = {
        "kind": flat_slots(kind_logits),
        "partner": flat_slots(logits_dict["partner"]),
        "sector": flat_slots(logits_dict["sector"]),
        "tier": flat_slots(logits_dict["tier"]),
        "kind_mask": flat_mask(kind_mask),
        "partner_any": flat_mask(partner_any),
        "sector_any": flat_mask(sector_any),
        "tier_mask": flat_mask(mask),
        "lead": lead,
        "k": k,
        "batch": int(np.prod(lead)),
    }
    if actions is not None:
        out["actions"] = actions.reshape((out["batch"] * k, 4))
    return out


def _gather_kind(arr2, kind_idx):
    rows = jnp.arange(arr2.shape[0])
    return arr2[rows, kind_idx]


def _conditional_masks(f, kind_idx, partner, sector):
    partner_mask = _gather_kind(f["partner_any"], kind_idx)
    rows = jnp.arange(f["partner_any"].shape[0])
    sector_mask = f["sector_any"][rows, kind_idx, partner]
    tier_mask = f["tier_mask"][rows, kind_idx, partner, sector]
    return partner_mask, sector_mask, tier_mask


def _pick(logits, allowed, noise=None):
    picked_logits = _masked(logits, allowed)
    if noise is not None:
        picked_logits = picked_logits + noise
    return jnp.argmax(picked_logits, axis=-1)


def sample_actions(params, x, mask, num_actors, num_sectors, action_budget, key):
    out = policy_forward(params, x, num_actors, num_sectors, action_budget)
    return sample_from_logits(out, mask, key)


def sample_from_logits(logits_dict, mask, key):
    """Sample actions from an existing ``policy_forward`` output (one forward)."""
    f = _flatten(logits_dict, mask)
    rows = f["kind"].shape[0]
    k1, k2, k3, k4 = jax.random.split(key, 4)
    kind = _pick(f["kind"], f["kind_mask"], jax.random.gumbel(k1, f["kind"].shape))
    kind_idx = jnp.clip(kind - 1, 0, f["partner_any"].shape[-2] - 1)
    partner_mask = _gather_kind(f["partner_any"], kind_idx)
    partner = _pick(f["partner"], partner_mask, jax.random.gumbel(k2, f["partner"].shape))
    sector_mask_all = f["sector_any"]
    r = jnp.arange(rows)
    sector_mask = sector_mask_all[r, kind_idx, partner]
    sector = _pick(f["sector"], sector_mask, jax.random.gumbel(k3, f["sector"].shape))
    tier_mask = f["tier_mask"][r, kind_idx, partner, sector]
    tier = _pick(f["tier"], tier_mask, jax.random.gumbel(k4, f["tier"].shape))
    active = (kind > 0).astype(jnp.int32)
    actions = jnp.stack(
        [
            kind.astype(jnp.int32),
            partner.astype(jnp.int32) * active,
            sector.astype(jnp.int32) * active,
            tier.astype(jnp.int32) * active,
        ],
        axis=-1,
    )
    return actions.reshape(f["lead"] + (f["k"], 4))


def greedy_actions(params, x, mask, num_actors, num_sectors, action_budget):
    out = policy_forward(params, x, num_actors, num_sectors, action_budget)
    f = _flatten(out, mask)
    rows = f["kind"].shape[0]
    kind = _pick(f["kind"], f["kind_mask"])
    kind_idx = jnp.clip(kind - 1, 0, f["partner_any"].shape[-2] - 1)
    partner = _pick(f["partner"], _gather_kind(f["partner_any"], kind_idx))
    r = jnp.arange(rows)
    sector = _pick(f["sector"], f["sector_any"][r, kind_idx, partner])
    tier = _pick(f["tier"], f["tier_mask"][r, kind_idx, partner, sector])
    active = (kind > 0).astype(jnp.int32)
    actions = jnp.stack(
        [
            kind.astype(jnp.int32),
            partner.astype(jnp.int32) * active,
            sector.astype(jnp.int32) * active,
            tier.astype(jnp.int32) * active,
        ],
        axis=-1,
    )
    return actions.reshape(f["lead"] + (f["k"], 4))


def log_prob(params, x, mask, actions, num_actors, num_sectors, action_budget):
    out = policy_forward(params, x, num_actors, num_sectors, action_budget)
    return log_prob_from_logits(out, mask, actions)


def log_prob_from_logits(out, mask, actions):
    """Log-prob of actions under an existing forward output (one forward)."""
    f = _flatten(out, mask, actions)
    act = f["actions"]
    kind, partner, sector, tier = act[:, 0], act[:, 1], act[:, 2], act[:, 3]
    kind_lp_all = jax.nn.log_softmax(_masked(f["kind"], f["kind_mask"]), axis=-1)
    kind_lp = jnp.take_along_axis(
        kind_lp_all, jnp.clip(kind, 0, f["kind_mask"].shape[-1] - 1)[:, None], axis=-1
    )[:, 0]
    kind_idx = jnp.clip(kind - 1, 0, f["partner_any"].shape[-2] - 1)
    partner_mask, sector_mask, tier_mask = _conditional_masks(f, kind_idx, partner, sector)
    partner_lp_all = jax.nn.log_softmax(_masked(f["partner"], partner_mask), axis=-1)
    partner_lp = jnp.take_along_axis(partner_lp_all, jnp.clip(partner, 0, partner_lp_all.shape[-1] - 1)[:, None], axis=-1)[:, 0]
    sector_lp_all = jax.nn.log_softmax(_masked(f["sector"], sector_mask), axis=-1)
    sector_lp = jnp.take_along_axis(sector_lp_all, jnp.clip(sector, 0, sector_lp_all.shape[-1] - 1)[:, None], axis=-1)[:, 0]
    tier_lp_all = jax.nn.log_softmax(_masked(f["tier"], tier_mask), axis=-1)
    tier_lp = jnp.take_along_axis(tier_lp_all, jnp.clip(tier, 0, 2)[:, None], axis=-1)[:, 0]
    active = (kind > 0).astype(jnp.float64)
    slot_lp = kind_lp + active * (partner_lp + sector_lp + tier_lp)
    return slot_lp.reshape(f["lead"] + (f["k"],)).sum(axis=-1)


def entropy(params, x, mask, num_actors, num_sectors, action_budget):
    out = policy_forward(params, x, num_actors, num_sectors, action_budget)
    return entropy_from_logits(out, mask)


def entropy_from_logits(out, mask):
    """Exact hierarchical entropy from an existing forward output."""
    f = _flatten(out, mask)

    def ent(logits, allowed):
        lp = jax.nn.log_softmax(_masked(logits, allowed), axis=-1)
        return -jnp.sum(jnp.exp(lp) * lp, axis=-1), jnp.exp(lp)

    h_kind, p_kind = ent(f["kind"], f["kind_mask"])
    total = h_kind
    for branch in range(f["partner_any"].shape[-2]):
        p_branch = p_kind[:, branch + 1]
        partner_allowed = f["partner_any"][:, branch]
        lp_p = jax.nn.log_softmax(_masked(f["partner"], partner_allowed), axis=-1)
        p_p = jnp.exp(lp_p)
        h_p = -jnp.sum(p_p * lp_p, axis=-1)
        sector_allowed = f["sector_any"][:, branch]  # (rows, N, S)
        lp_s = jax.nn.log_softmax(
            _masked(f["sector"][:, None, :], sector_allowed), axis=-1
        )
        p_s = jnp.exp(lp_s)
        h_s = -jnp.sum(p_s * lp_s, axis=-1)  # (rows, N)
        tier_allowed = f["tier_mask"][:, branch]  # (rows, N, S, 3)
        lp_t = jax.nn.log_softmax(
            _masked(f["tier"][:, None, None, :], tier_allowed), axis=-1
        )
        h_t = -jnp.sum(jnp.exp(lp_t) * lp_t, axis=-1)  # (rows, N, S)
        expected_sector_tier = h_s + jnp.sum(p_s * h_t, axis=-1)
        branch_h = h_p + jnp.sum(p_p * expected_sector_tier, axis=-1)
        total = total + p_branch * branch_h
    return total.reshape(f["lead"] + (f["k"],)).sum(axis=-1)


# -- hand-rolled Adam + global-norm clipping (pure JAX) --

def adam_init(params):
    return {
        "m": jax.tree_util.tree_map(jnp.zeros_like, params),
        "v": jax.tree_util.tree_map(jnp.zeros_like, params),
        "t": 0,
    }


def adam_update(params, grads, state, lr, beta1=0.9, beta2=0.999, eps=1e-8):
    t = state["t"] + 1
    m = jax.tree_util.tree_map(lambda m_, g: beta1 * m_ + (1 - beta1) * g, state["m"], grads)
    v = jax.tree_util.tree_map(lambda v_, g: v_ * beta2 + (1 - beta2) * g * g, state["v"], grads)
    m_hat = jax.tree_util.tree_map(lambda m_: m_ / (1 - beta1 ** t), m)
    v_hat = jax.tree_util.tree_map(lambda v_: v_ / (1 - beta2 ** t), v)
    new_params = jax.tree_util.tree_map(lambda p, mh, vh: p - lr * mh / (jnp.sqrt(vh) + eps), params, m_hat, v_hat)
    return new_params, {"m": m, "v": v, "t": t}


def clip_grads(grads, max_norm):
    flat = jax.tree_util.tree_leaves(grads)
    norm = jnp.sqrt(sum(jnp.sum(g * g) for g in flat))
    scale = jnp.minimum(1.0, max_norm / (norm + 1e-12))
    return jax.tree_util.tree_map(lambda g: g * scale, grads)


# -- checkpoint save/load with model card --

def save_checkpoint(path, params, card):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {key: np.asarray(value) for key, value in params.items()}
    np.savez(path, **arrays)
    card_path = path.with_suffix(".card.json")
    card_path.write_text(json.dumps(card, indent=2, sort_keys=True) + "\n")
    return path, card_path


def load_checkpoint(path, expected_schema_version=None):
    path = Path(path)
    card_path = path.with_suffix(".card.json")
    if expected_schema_version is not None and card_path.exists():
        card = json.loads(card_path.read_text())
        if card.get("schema_version") != expected_schema_version:
            raise ValueError(
                f"checkpoint schema version {card.get('schema_version')!r} "
                f"!= supported {expected_schema_version!r}"
            )
    with np.load(path) as data:
        params = {key: jnp.asarray(data[key]) for key in data.files}
    return params


SCHEMA_VERSION = multi_country.SCHEMA_VERSION
