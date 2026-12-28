"""M3: custom pure-JAX parallel env mirroring the M2 engine.

The oracle is tradewar/engine/multi_country.py (kept unchanged, still
the Godot path). This module reproduces its outcome algebra
(compute_outcomes), legality mask (build_mask), and batched constraint
filter (apply_actions) plus end_turn meter updates in fixed-shape
arrays, vectorized with vmap over parallel envs. Decisions and scope:
docs/training.md (M3 implementation). x64 is enabled at import so
results match the float64 oracle; throughput is measured by
tradewar.envs.benchmark.

Array contracts (N actors, S sectors, K = action_budget slots):
- state.tariffs: (N, N, S) importer -> exporter(actor) -> sector.
  ROW is never tariffed in M2, so exporter axes in outcome math use
  N+1 columns with a zero ROW tariff column appended.
- actions: (N, K, 4) int32 [kind, partner, sector, tier]; kind
  0=do_nothing, 1=raise_tariff, 2=cut_tariff; tier 0/1/2 = low/med/high.
  Invalid/self/duplicated/over-budget/unaffordable/no-op slots are
  skipped by the constraint filter, exactly as apply_actions skips
  them. There is no pending queue across steps: actions apply at the
  end of the step that receives them, matching end_turn semantics, so
  the filter base level is always the current tariff.
- reward: interim equal-weight sum of the five logged components
  (M2 reward_equal_weight; final weights are M4).
- turn mirrors M2: reset turn=1, each step increments it, and done is
  true once episode_length steps have been taken.
"""
import json
from pathlib import Path
from typing import NamedTuple

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

from tradewar.engine import multi_country

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ENV_CONFIG = REPO_ROOT / "configs" / "training" / "jax_env.json"
SCHEMA_VERSION = multi_country.SCHEMA_VERSION

KIND_DO_NOTHING = 0
KIND_RAISE = 1
KIND_CUT = 2
_KIND_BY_NAME = {
    "do_nothing": KIND_DO_NOTHING,
    "raise_tariff": KIND_RAISE,
    "cut_tariff": KIND_CUT,
}
_TIER_BY_NAME = {"low": 0, "medium": 1, "high": 2}
REWARD_COMPONENT_NAMES = (
    "welfare",
    "approval",
    "sector_protection",
    "world_trade_collapse",
    "reputation",
)
_EPS = 1e-12


class EnvState(NamedTuple):
    tariffs: jax.Array  # (N, N, S)
    approval: jax.Array  # (N,)
    capital: jax.Array  # (N,)
    reserves: jax.Array  # (N,)
    turn: jax.Array  # scalar int32, M2-style (starts at 1)
    rng: jax.Array  # PRNG key, advanced each step (no stochastic dynamics in M3)


def load_env_config(path=None):
    with open(path or DEFAULT_ENV_CONFIG) as f:
        cfg = json.load(f)
    for field in ("episode_length", "num_envs", "seed"):
        if field not in cfg:
            raise ValueError(f"env config missing {field}")
    if int(cfg["episode_length"]) <= 0 or int(cfg["num_envs"]) <= 0:
        raise ValueError("episode_length and num_envs must be positive")
    return cfg


class JaxTradeWarEnv:
    """One stylized world (from a multi_country cfg) as a JAX parallel env."""

    def __init__(self, cfg, episode_length=20, reward_weights=None):
        self.cfg = cfg
        if reward_weights is None:
            reward_weights = {}
        if isinstance(reward_weights, dict):
            weights = [float(reward_weights.get(name, 1.0)) for name in REWARD_COMPONENT_NAMES]
        else:
            weights = [float(v) for v in reward_weights]
            if len(weights) != len(REWARD_COMPONENT_NAMES):
                raise ValueError("reward_weights must have one value per component")
        self.reward_weights = jnp.asarray(weights)
        self.episode_length = int(episode_length)
        if self.episode_length <= 0:
            raise ValueError("episode_length must be positive")
        self.actor_ids = tuple(multi_country.country_ids(cfg))
        self.sector_ids = tuple(multi_country.sector_ids(cfg))
        self.num_actors = len(self.actor_ids)
        self.num_sectors = len(self.sector_ids)
        self.action_budget = int(cfg["action_budget"])

        n, s = self.num_actors, self.num_sectors
        flows = multi_country.baseline_flows(cfg)
        exporter_ids = list(self.actor_ids) + [multi_country.ROW_ID]
        baseline = np.zeros((n, n + 1, s))
        for i, importer in enumerate(self.actor_ids):
            for j, exporter in enumerate(exporter_ids):
                for k, sector in enumerate(self.sector_ids):
                    # Self-flows are absent from M2 import_shares: zero-filled.
                    baseline[i, j, k] = flows[importer].get(exporter, {}).get(sector, 0.0)
        self.baseline_flows = jnp.asarray(baseline)  # (N, N+1, S)
        self.baseline_volume = float(baseline.sum())

        by_id = {c["id"]: c for c in cfg["countries"]}
        self.gdp = jnp.asarray([float(by_id[c]["gdp"]) for c in self.actor_ids])
        self.openness = jnp.asarray(
            [float(by_id[c]["openness"]) for c in self.actor_ids]
        )
        self.domestic_output = jnp.asarray(
            [
                [multi_country.domestic_output(cfg, c, sec) for sec in self.sector_ids]
                for c in self.actor_ids
            ]
        )  # (N, S)
        self.lobbying = jnp.asarray(
            [
                [multi_country.lobbying_weights(cfg, c)[sec] for sec in self.sector_ids]
                for c in self.actor_ids
            ]
        )  # (N, S), mean-normalized per actor
        self.baseline_imports_sector = self.baseline_flows.sum(axis=1)  # (N, S)
        self.baseline_imports = self.baseline_imports_sector.sum(axis=1)  # (N,)
        self.baseline_exports_sector = self.baseline_flows[:, :n, :].sum(axis=0)  # (N, S)

        # Scalars mirror docs/parameters.md via the world cfg (single source).
        self.pass_through = float(cfg["pass_through"])
        self.elasticity = float(cfg["trade_elasticity"])
        self.imported_input_share = float(cfg["imported_input_share"])
        self.domestic_diversion_share = float(cfg["domestic_diversion_share"])
        self.tariff_ceiling = float(cfg["tariff_ceiling"])
        steps = cfg["tier_steps"]
        costs = cfg["political_capital"]["costs"]
        self.tier_steps = jnp.asarray(
            [float(steps["low"]), float(steps["medium"]), float(steps["high"])]
        )
        self.tier_costs = jnp.asarray(
            [float(costs["low"]), float(costs["medium"]), float(costs["high"])]
        )
        self.capital_cap = float(cfg["political_capital"]["cap"])
        self.capital_start = float(cfg["political_capital"]["start"])
        self.capital_regen = float(cfg["political_capital"]["regen_per_turn"])
        self.approval_start = float(cfg["approval"]["start"])
        self.approval_baseline = float(cfg["approval"]["baseline"])
        self.approval_drift = float(cfg["approval"]["drift_back"])
        self.approval_price_weight = float(cfg["approval"]["price_weight"])
        self.approval_employment_weight = float(cfg["approval"]["employment_weight"])
        self.collapse_threshold = float(cfg["reward"]["collapse_threshold"])
        self.collapse_penalty = float(cfg["reward"]["collapse_penalty"])

        self._batched_step_jit = None
        self._batched_reset_jit = None

    # -- static features for encoders (not part of per-step observation) --
    def static_features(self):
        return {
            "baseline_flows": self.baseline_flows,
            "domestic_output": self.domestic_output,
            "lobbying": self.lobbying,
            "baseline_imports_sector": self.baseline_imports_sector,
            "baseline_exports_sector": self.baseline_exports_sector,
            "gdp": self.gdp,
            "openness": self.openness,
            "tier_steps": self.tier_steps,
            "tier_costs": self.tier_costs,
        }

    # -- outcome algebra (mirrors multi_country.compute_outcomes) --
    def compute_outcomes(self, tariffs):
        n, s = self.num_actors, self.num_sectors
        phi = self.pass_through
        flows = self.baseline_flows
        t_actor = jnp.clip(tariffs, 0.0, self.tariff_ceiling)
        zeros_row = jnp.zeros((n, 1, s), dtype=t_actor.dtype)
        t = jnp.concatenate([t_actor, zeros_row], axis=1)  # (N, N+1, S), ROW last

        multiplier = (1.0 + phi * t) ** -self.elasticity
        quantity = multiplier * flows
        border = jnp.maximum(0.0, 1.0 - (1.0 - phi) * t)
        displaced = jnp.maximum(flows - quantity, 0.0)
        active = (t > 0.0) & (displaced > 0.0)

        revenue_sector = (t * border * quantity).sum(axis=1)
        consumer_sector = (
            phi * t * quantity + 0.5 * phi * t * displaced
        ).sum(axis=1)
        loss_full = (1.0 - phi) * t * quantity + 0.5 * (1.0 - phi) * t * displaced
        export_loss_sector = loss_full[:, :n, :].sum(axis=0)  # exporter-major (N, S)

        total_sector = self.baseline_imports_sector
        ratio = flows / jnp.where(total_sector > 0.0, total_sector, 1.0)[:, None, :]
        weighted = phi * (ratio * t * multiplier).sum(axis=1)
        input_cost_sector = (
            self.imported_input_share * self.domestic_output * weighted
        )

        diversion = self.domestic_diversion_share
        domestic_qty_sector = jnp.where(active, diversion * displaced, 0.0).sum(axis=1)
        domestic_gain_sector = jnp.where(
            active, 0.5 * phi * t * (diversion * displaced), 0.0
        ).sum(axis=1)

        remainder = jnp.where(active, (1.0 - diversion) * displaced, 0.0)  # (i,j,s)
        alt_total = total_sector[:, None, :] - flows  # (i,j,s)
        safe_alt = jnp.where(alt_total > 0.0, alt_total, 1.0)
        # Diversion factored over recipients k (avoids an (i,j,k,s) tensor):
        # qty[i,j,k] = remainder[i,j] * F[i,k] / alt[i,j] for k != j, so
        # sum_j qty = F[i,k] * (sum_j coeff[i,j] - coeff[i,k]).
        coeff = jnp.where(alt_total > 0.0, remainder / safe_alt, 0.0)
        excl_coeff = coeff.sum(axis=1, keepdims=True) - coeff  # (i,k,s)
        post_flows = quantity + flows * excl_coeff  # (i,k,s)

        gain_coeff = jnp.where(alt_total > 0.0, 0.5 * phi * t * coeff, 0.0)
        excl_gain = gain_coeff.sum(axis=1, keepdims=True) - gain_coeff
        diverted_gain_sector = (flows * excl_gain).sum(axis=0)[:n, :]
        diverted_volume = (flows * excl_coeff).sum(axis=(0, 2))[:n]

        consumer_loss = consumer_sector.sum(axis=1)
        tariff_revenue = revenue_sector.sum(axis=1)
        producer_gain = domestic_gain_sector.sum(axis=1)
        diverted_producer_gain = diverted_gain_sector.sum(axis=1)
        imported_input_cost = input_cost_sector.sum(axis=1)
        export_producer_loss = export_loss_sector.sum(axis=1)
        domestic_diverted_volume = domestic_qty_sector.sum(axis=1)

        welfare = (
            -consumer_loss
            + producer_gain
            + diverted_producer_gain
            - imported_input_cost
            - export_producer_loss
            + tariff_revenue
        )
        sec_net = (
            domestic_gain_sector
            + diverted_gain_sector
            - export_loss_sector
            - input_cost_sector
        )
        employment_signal = (
            jnp.where(
                self.domestic_output > 0.0,
                self.lobbying * sec_net / jnp.where(self.domestic_output > 0.0, self.domestic_output, 1.0),
                0.0,
            ).sum(axis=1)
            / s
        )
        price_pain = jnp.where(
            self.baseline_imports > 0.0,
            consumer_loss / jnp.where(self.baseline_imports > 0.0, self.baseline_imports, 1.0),
            0.0,
        )
        approval_signal = (
            -self.approval_price_weight * price_pain
            + self.approval_employment_weight * employment_signal
        )
        world_volume = post_flows.sum()
        world_index = (
            100.0 * world_volume / self.baseline_volume
            if self.baseline_volume
            else jnp.asarray(100.0)
        )
        collapse = jnp.where(
            world_index < 100.0 * self.collapse_threshold,
            jnp.asarray(-self.collapse_penalty),
            jnp.asarray(0.0),
        )
        welfare_norm = jnp.where(
            self.gdp > 0.0,
            welfare / jnp.where(self.gdp > 0.0, self.gdp, 1.0),
            0.0,
        )
        reward_components = jnp.stack(
            [
                welfare_norm,
                approval_signal,
                employment_signal,
                jnp.broadcast_to(collapse, welfare.shape),
                jnp.zeros_like(welfare),
            ],
            axis=-1,
        )  # (N, 5): welfare, approval, sector_protection, collapse, reputation
        return {
            "consumer_loss": consumer_loss,
            "producer_gain": producer_gain,
            "diverted_producer_gain": diverted_producer_gain,
            "imported_input_cost": imported_input_cost,
            "export_producer_loss": export_producer_loss,
            "tariff_revenue": tariff_revenue,
            "diverted_volume": diverted_volume,
            "domestic_diverted_volume": domestic_diverted_volume,
            "baseline_imports": self.baseline_imports,
            "welfare_change": welfare,
            "welfare_pct_gdp": 100.0 * welfare_norm,
            "price_pain_fraction": price_pain,
            "employment_signal": employment_signal,
            "approval_signal": approval_signal,
            "producer_net_sector": sec_net,
            "reward_components": reward_components,
            "reward_equal_weight": reward_components.sum(axis=-1),
            "reward": reward_components @ self.reward_weights,
            "post_flows": post_flows,
            "world_trade_volume": world_volume,
            "world_trade_index": world_index,
        }

    # -- mask (mirrors multi_country.build_mask at a step boundary) --
    def build_mask(self, state):
        n, s = self.num_actors, self.num_sectors
        actors = jnp.arange(n)
        affordable = self.tier_costs[None, None, None, :] <= (
            state.capital[:, None, None, None] + _EPS
        )
        not_self = (actors[:, None] != actors[None, :])[:, None, :, None, None]
        raise_ok = (state.tariffs < self.tariff_ceiling - _EPS)[:, :, :, None] & affordable
        cut_ok = (state.tariffs > _EPS)[:, :, :, None] & affordable
        mask = jnp.stack([raise_ok, cut_ok], axis=1) & not_self  # (N,2,N,S,3)
        return {"mask": mask, "do_nothing": jnp.ones((n,), dtype=bool)}

    # -- observation --
    def _observation(self, state, outcomes):
        gdp_safe = jnp.where(self.gdp > 0.0, self.gdp, 1.0)
        actor_stats = jnp.stack(
            [
                state.approval / 100.0,
                state.capital / self.capital_cap,
                state.reserves / gdp_safe,
                self.openness,
            ],
            axis=-1,
        )  # (N, 4)
        own_outcome = jnp.stack(
            [
                outcomes["welfare_pct_gdp"] / 100.0,
                outcomes["tariff_revenue"] / gdp_safe,
                outcomes["consumer_loss"] / gdp_safe,
                outcomes["approval_signal"],
                outcomes["employment_signal"],
                outcomes["price_pain_fraction"],
                outcomes["reward"],
            ],
            axis=-1,
        )  # (N, 7)
        global_stats = jnp.stack(
            [
                outcomes["world_trade_index"] / 100.0,
                state.turn.astype(jnp.float64) / (self.episode_length + 1),
            ]
        )
        return {
            "tariffs": state.tariffs,
            "actor_stats": actor_stats,
            "own_outcome": own_outcome,
            "global_stats": global_stats,
        }

    def observation(self, state):
        return self._observation(state, self.compute_outcomes(state.tariffs))

    # -- reset / step --
    def reset(self, key):
        n, s = self.num_actors, self.num_sectors
        return EnvState(
            tariffs=jnp.zeros((n, n, s)),
            approval=jnp.full((n,), self.approval_start),
            capital=jnp.full((n,), self.capital_start),
            reserves=jnp.zeros((n,)),
            turn=jnp.asarray(1, dtype=jnp.int32),
            rng=key,
        )

    def zero_actions(self):
        return np.zeros(
            (self.num_actors, self.action_budget, 4), dtype=np.int32
        )

    def actions_from_dicts(self, actions_by_actor):
        """Convert M2 factored action dicts to the (N, K, 4) int array.

        Unknown partner/sector/tier entries become do_nothing slots,
        matching apply_actions skipping undecodable actions. Lists
        longer than K=action_budget slots are truncated, so exact
        equivalence with apply_actions is guaranteed for inputs within
        the slot contract (at most K entries per actor)."""
        out = np.zeros((self.num_actors, self.action_budget, 4), dtype=np.int32)
        actor_index = {a: i for i, a in enumerate(self.actor_ids)}
        sector_index = {s_: i for i, s_ in enumerate(self.sector_ids)}
        for actor, actions in (actions_by_actor or {}).items():
            if actor not in actor_index:
                continue
            i = actor_index[actor]
            for slot, action in enumerate(actions[: self.action_budget]):
                kind = _KIND_BY_NAME.get(action.get("type"))
                if kind is None or kind == KIND_DO_NOTHING:
                    continue
                partner = action.get("partner")
                sector = action.get("sector")
                tier_name = action.get("tier", "medium")
                if (
                    partner not in actor_index
                    or partner == actor
                    or sector not in sector_index
                    or tier_name not in _TIER_BY_NAME
                ):
                    continue
                out[i, slot] = (
                    kind,
                    actor_index[partner],
                    sector_index[sector],
                    _TIER_BY_NAME[tier_name],
                )
        return out

    def step(self, state, actions):
        n = self.num_actors
        if actions.shape != (n, self.action_budget, 4):
            raise ValueError(
                f"actions must have shape ({n}, {self.action_budget}, 4), "
                f"got {actions.shape}"
            )
        actors = jnp.arange(n)
        tariffs = state.tariffs
        spent = jnp.zeros((n,), dtype=tariffs.dtype)
        seen = jnp.zeros((n, n, self.num_sectors), dtype=bool)
        cell_count = jnp.zeros((n,), dtype=jnp.int32)
        tier_steps = self.tier_steps
        for slot in range(self.action_budget):
            kind = actions[:, slot, 0]
            partner_raw = actions[:, slot, 1]
            sector_raw = actions[:, slot, 2]
            tier_raw = actions[:, slot, 3]
            partner = jnp.clip(partner_raw, 0, n - 1)
            sector = jnp.clip(sector_raw, 0, self.num_sectors - 1)
            tier = jnp.clip(tier_raw, 0, 2)
            valid = (
                ((kind == KIND_RAISE) | (kind == KIND_CUT))
                & (partner_raw >= 0)
                & (partner_raw < n)
                & (partner_raw != actors)
                & (sector_raw >= 0)
                & (sector_raw < self.num_sectors)
                & (tier_raw >= 0)
                & (tier_raw < 3)
            )
            base = tariffs[actors, partner, sector]
            step_size = tier_steps[tier]
            level = jnp.where(kind == KIND_RAISE, base + step_size, base - step_size)
            level = jnp.clip(level, 0.0, self.tariff_ceiling)

            already_seen = seen[actors, partner, sector]
            attempt = valid & ~already_seen
            seen = seen.at[actors, partner, sector].set(
                jnp.where(attempt, True, already_seen)
            )

            delta = jnp.abs(level - base)
            cost_tier = jnp.where(
                delta <= tier_steps[0] + _EPS,
                0,
                jnp.where(delta <= tier_steps[1] + _EPS, 1, 2),
            )
            cost = jnp.where(delta > 0.0, self.tier_costs[cost_tier], 0.0)
            affordable = cost <= (state.capital - spent) + _EPS
            accept = attempt & (level != base) & affordable & (cell_count < self.action_budget)
            tariffs = tariffs.at[actors, partner, sector].set(
                jnp.where(accept, level, base)
            )
            spent = spent + jnp.where(accept, cost, 0.0)
            cell_count = cell_count + accept.astype(jnp.int32)

        new_capital = jnp.clip(
            state.capital - spent + self.capital_regen, 0.0, self.capital_cap
        )
        outcomes = self.compute_outcomes(tariffs)
        new_reserves = state.reserves + outcomes["tariff_revenue"]
        new_approval = jnp.clip(
            state.approval
            + self.approval_drift * (self.approval_baseline - state.approval)
            + 100.0 * outcomes["approval_signal"],
            0.0,
            100.0,
        )
        new_rng, _ = jax.random.split(state.rng)
        next_state = EnvState(
            tariffs=tariffs,
            approval=new_approval,
            capital=new_capital,
            reserves=new_reserves,
            turn=state.turn + 1,
            rng=new_rng,
        )
        done = next_state.turn > self.episode_length
        info = dict(outcomes)
        info["spent"] = spent
        return (
            next_state,
            self._observation(next_state, outcomes),
            outcomes["reward"],
            done,
            info,
        )

    # -- batched (parallel envs) --
    def batched_reset(self, keys):
        return jax.vmap(self.reset)(keys)

    def batched_step(self, states, actions):
        return jax.vmap(self.step)(states, actions)

    def batched_step_jit(self):
        if self._batched_step_jit is None:
            self._batched_step_jit = jax.jit(jax.vmap(self.step))
        return self._batched_step_jit

    def batched_reset_jit(self):
        if self._batched_reset_jit is None:
            self._batched_reset_jit = jax.jit(jax.vmap(self.reset))
        return self._batched_reset_jit


def make_env(cfg=None, episode_length=None, env_config=None, reward_weights=None):
    if env_config is None:
        env_config = load_env_config()
    if cfg is None:
        cfg = multi_country.load_config()
    if episode_length is None:
        episode_length = int(env_config["episode_length"])
    return JaxTradeWarEnv(cfg, episode_length=episode_length, reward_weights=reward_weights)


__all__ = [
    "DEFAULT_ENV_CONFIG",
    "SCHEMA_VERSION",
    "EnvState",
    "JaxTradeWarEnv",
    "load_env_config",
    "make_env",
]
