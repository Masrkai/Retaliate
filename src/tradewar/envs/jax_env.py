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
- actions: (N, K, 4) int32 [kind, partner, sector, tier]; kind codes
  follow schemas.ACTION_KINDS (1=raise, 2=cut, 3=propose_deal,
  4=accept_deal, 5=grant_exemption, 6=file_dispute, 7=subsidize;
  partner=self for subsidize); tier 0/1/2 = low/med/high.
  Invalid/self/duplicated/over-budget/unaffordable/no-op slots are
  skipped by the constraint filter, exactly as apply_actions skips
  them. There is no pending queue across steps: actions apply at the
  end of the step that receives them, matching end_turn semantics, so
  the filter base level is always the current tariff. Shock draws use
  the state PRNG key (distribution matches the oracle; the exact draw
  sequence is env-specific). The persistent-flows spike (cfg flag) is
  Python-only and rejected here.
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

from tradewar.agents.schemas import ACTION_KINDS, JAX_ACTION_KINDS
from tradewar.engine import multi_country

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ENV_CONFIG = REPO_ROOT / "configs" / "training" / "jax_env.json"
SCHEMA_VERSION = multi_country.SCHEMA_VERSION

KIND_DO_NOTHING = 0
KIND_RAISE = 1
KIND_CUT = 2
KIND_PROPOSE_DEAL = 3
KIND_ACCEPT_DEAL = 4
KIND_EXEMPTION = 5
KIND_DISPUTE = 6
KIND_SUBSIDIZE = 7
KIND_JOIN_BLOC = 8
KIND_LEAVE_BLOC = 9
KIND_IMPOSE_EXPORT = 10
KIND_LIFT_EXPORT = 11
KIND_RETALIATE_MIRROR = 12
KIND_RETALIATE_SECTOR = 13
KIND_RETALIATE_BROAD = 14
KIND_APPLY_REMEDY = 15
NUM_KINDS = len(JAX_ACTION_KINDS)
KIND_NAMES = ("do_nothing",) + tuple(JAX_ACTION_KINDS)
_KIND_BY_NAME = {name: idx for idx, name in enumerate(KIND_NAMES)}
SHOCK_KINDS = (
    "commodity_price_spike",
    "supply_chain_disruption",
    "currency_swing",
    "demand_slump",
)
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
    rng: jax.Array  # PRNG key, advanced each step (shock draws)
    proposals: jax.Array  # (N, N, S) bool proposer -> partner
    proposal_expiry: jax.Array  # (N, N, S) int32 last valid turn
    deal_level: jax.Array  # (N, N, S) float agreed max, -1 = no deal
    deal_expiry: jax.Array  # (N, N, S) int32
    credibility: jax.Array  # (N, N) float pair stock
    dispute_pressure: jax.Array  # (N, S) float received pressure
    subsidy_boost: jax.Array  # (N, S) float active output boost fraction
    subsidy_remaining: jax.Array  # (N, S) int32
    shock_kind: jax.Array  # scalar int32 0=none, 1..4 per SHOCK_KINDS
    shock_actor: jax.Array  # scalar int32, -1 = none
    shock_magnitude: jax.Array  # scalar float
    shock_remaining: jax.Array  # scalar int32
    shock_cooldown: jax.Array  # scalar int32
    last_dir: jax.Array  # (N, N, S) int32 last tariff direction
    last_dir_turn: jax.Array  # (N, N, S) int32
    # Schema v3 (M9): blocs, export restrictions, remedies, filings.
    bloc_id: jax.Array  # (N,) int32, -1 = no bloc
    bloc_cooldown_until: jax.Array  # (N,) int32 last blocked turn
    export_restrict: jax.Array  # (N, N, S) exporter -> importer fraction
    remedy_level: jax.Array  # (N, N, S) float, -1 = no remedy
    remedy_remaining: jax.Array  # (N, N, S) int32
    dispute_filed_turn: jax.Array  # (N, N, S) int32 filer -> target, -1 none
    last_step: jax.Array  # (N, N, S) float last accepted tariff delta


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
        if cfg.get("persistent_flows"):
            raise ValueError(
                "persistent_flows spike is Python-only; the JAX env mirrors the static oracle"
            )
        # Schema v2 constants mirror the oracle cfg (single source).
        self.num_kinds = NUM_KINDS
        self.pass_through_sector = jnp.asarray(
            [multi_country._sector_param(cfg, "pass_through", s) for s in self.sector_ids]
        )
        self.elasticity_sector = jnp.asarray(
            [multi_country._sector_param(cfg, "trade_elasticity", s) for s in self.sector_ids]
        )
        self.input_share_sector = jnp.asarray(
            [multi_country._sector_param(cfg, "imported_input_share", s) for s in self.sector_ids]
        )
        self.diversion_sector = jnp.asarray(
            [multi_country._sector_param(cfg, "domestic_diversion_share", s) for s in self.sector_ids]
        )
        self.cell_floor = jnp.asarray(
            [
                [
                    [multi_country._cell_floor(cfg, i, j, s) for s in self.sector_ids]
                    for j in self.actor_ids
                ]
                for i in self.actor_ids
            ]
        )
        self.cell_ceiling = jnp.asarray(
            [
                [
                    [multi_country._cell_ceiling(cfg, i, j, s) for s in self.sector_ids]
                    for j in self.actor_ids
                ]
                for i in self.actor_ids
            ]
        )
        init_tariffs = multi_country.initial_tariffs(cfg)
        self.initial_tariffs = jnp.asarray(
            [
                [[init_tariffs[i][j][s] for s in self.sector_ids] for j in self.actor_ids]
                for i in self.actor_ids
            ]
        )
        self.energy_sector = (
            self.sector_ids.index("energy") if "energy" in self.sector_ids else -1
        )
        mech = multi_country._mech_cfg(cfg)
        self.mech = mech
        self.subsidy_boost_by_tier = jnp.asarray(
            [mech["subsidy_boost"][t] for t in ("low", "medium", "high")]
        )
        self.subsidy_debit_by_tier = jnp.asarray(
            [mech["subsidy_debit"][t] for t in ("low", "medium", "high")]
        )
        self.subsidy_cost_by_tier = jnp.asarray(
            [mech["subsidy_cost"][t] for t in ("low", "medium", "high")]
        )
        self.shock_magnitudes = jnp.asarray(
            [float((mech["shock_specs"].get(k) or {}).get("magnitude", 0.1)) for k in SHOCK_KINDS]
        )
        self.shock_durations = jnp.asarray(
            [int((mech["shock_specs"].get(k) or {}).get("duration_turns", 2)) for k in SHOCK_KINDS],
            dtype=jnp.int32,
        )
        # Schema v3 constants (blocs / export controls / remedy / capacity).
        blocs = multi_country._blocs(cfg)
        self.bloc_ids = tuple(b["id"] for b in blocs)
        self.num_blocs = len(blocs)
        self.bloc_eligible = jnp.asarray(
            [
                [actor in (b.get("eligible") or []) for b in blocs]
                for actor in self.actor_ids
            ],
            dtype=bool,
        ) if blocs else jnp.zeros((self.num_actors, 0), dtype=bool)
        self.bloc_internal_rate = jnp.asarray(
            [-1.0 if b.get("internal_rate", 0.0) == "pref" else float(b.get("internal_rate", 0.0))
             for b in blocs]
        )
        self.export_steps = jnp.asarray(
            [mech["export_steps"][t] for t in ("low", "medium", "high")]
        )
        cap_cfg = multi_country._capacity_cfg(cfg)
        self.capacity_enabled = cap_cfg is not None
        self.capacity_headroom = float(cap_cfg["headroom"]) if cap_cfg else 3.0
        self.transship_premium = float(cap_cfg["premium"]) if cap_cfg else 0.10
        self.transship_seizure = float(cap_cfg["seizure"]) if cap_cfg else 0.25
        self.transship_enabled = bool(cap_cfg["enabled"]) if cap_cfg else False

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

    def _shock_factors(self, shock, n, s):
        """Array shock factors (traced kind/actor/magnitude supported)."""
        ones = jnp.ones((n, n + 1, s))
        if shock is None:
            return ones, jnp.asarray(1.0), jnp.asarray(0.0)
        kind = shock.get("kind_idx", shock.get("kind"))
        if isinstance(kind, str):
            kind_idx = SHOCK_KINDS.index(kind) + 1 if kind in SHOCK_KINDS else 0
        else:
            kind_idx = kind
        actor = shock.get("actor_idx", shock.get("actor", -1))
        if isinstance(actor, str):
            actor_idx = self.actor_ids.index(actor) if actor in self.actor_ids else -1
        else:
            actor_idx = actor
        mag = jnp.asarray(float(shock.get("magnitude", 0.0))) if not hasattr(shock.get("magnitude", 0.0), "shape") else shock.get("magnitude")
        kind_idx = jnp.asarray(kind_idx)
        actor_idx = jnp.asarray(actor_idx)
        if self.energy_sector >= 0:
            energy_mask = (jnp.arange(s)[None, None, :] == self.energy_sector)
        else:
            energy_mask = jnp.zeros((1, 1, s), dtype=bool)
        actor_mask = (jnp.arange(n)[:, None, None] == actor_idx[None, None, None]) if hasattr(actor_idx, "shape") else (jnp.arange(n)[:, None, None] == actor_idx)
        factor = jnp.where((kind_idx == 1) & energy_mask, 1.0 + mag, 1.0)
        factor = jnp.where((kind_idx == 3) & actor_mask, 1.0 + mag, factor)
        factor = jnp.broadcast_to(factor, (n, n + 1, s)) + jnp.zeros((n, n + 1, s))
        vol = jnp.where((kind_idx == 2) | (kind_idx == 4), 1.0 - mag, jnp.asarray(1.0))
        supply_mag = jnp.where(kind_idx == 2, mag, jnp.asarray(0.0))
        return factor, vol, supply_mag

    def _dyn_ceiling(self, bloc_id):
        """Live tariff ceiling matrix (N, N, S) given membership (N,)."""
        if self.num_blocs == 0:
            return self.cell_ceiling
        b_i = bloc_id[:, None]
        b_j = bloc_id[None, :]
        same = (b_i >= 0) & (b_i == b_j)  # (N, N)
        safe = jnp.clip(b_i, 0, self.num_blocs - 1)  # (N, 1)
        rate = self.bloc_internal_rate[safe]  # (N, 1), -1 means Pref floor
        rate_full = jnp.broadcast_to(rate[:, :, None], self.cell_ceiling.shape)
        internal_full = jnp.where(rate_full >= 0.0, rate_full, self.cell_floor)
        dyn = jnp.where(same[:, :, None], jnp.minimum(self.cell_ceiling, internal_full), self.cell_ceiling)
        return jnp.maximum(dyn, self.cell_floor)

    # -- outcome algebra (mirrors multi_country.compute_outcomes) --
    def _waterfill_tensor(self, pool, weights, caps):
        """Proportional allocation with caps over the recipient axis.

        pool (...,), weights/caps (..., K): mirrors the oracle
        `_waterfill` (capped recipients hand excess back to the pool).
        Fixed iteration bound = K + 1 (enough for every recipient to cap).
        """
        def body(carry):
            placed, remaining, cap_rem, active = carry
            total_w = jnp.sum(jnp.where(active, weights, 0.0), axis=-2)
            safe_w = jnp.where(total_w > 0.0, total_w, 1.0)
            alloc = jnp.where(
                active,
                jnp.expand_dims(remaining, axis=-2) * weights
                / jnp.expand_dims(safe_w, axis=-2),
                0.0,
            )
            capped = active & (alloc > cap_rem + 1e-12)
            any_capped = jnp.any(capped, axis=-2)
            give_cap = jnp.where(capped, cap_rem, 0.0)
            alloc_final = jnp.where(
                active & ~jnp.expand_dims(any_capped, axis=-2), alloc, 0.0
            )
            placed = placed + give_cap + alloc_final
            remaining = jnp.maximum(
                0.0, remaining - jnp.sum(give_cap + alloc_final, axis=-2)
            )
            cap_rem = cap_rem - give_cap
            active = jnp.where(jnp.expand_dims(any_capped, axis=-2), active & ~capped, False)
            return placed, remaining, cap_rem, active

        init = (
            jnp.zeros_like(weights),
            pool,
            caps,
            (weights > 0.0) & (caps > 0.0),
        )

        def cond(carry):
            _placed, remaining, _cap_rem, active = carry
            return jnp.any(remaining > 1e-12) & jnp.any(active)

        placed, remaining, _, _ = jax.lax.while_loop(cond, body, init)
        return placed, remaining

    def _capacity_diversion(self, flows, t, phi, displaced, allowed):
        """Capacity/transshipment diversion (Mechanics 5.15), tensor form.

        Mirrors the oracle capacity branch cell-for-cell: domestic cap,
        water-filled foreign allocation, one-hop transshipment with a
        deterministic seized fraction, remainder unmet.
        """
        n, s = self.num_actors, self.num_sectors
        headroom = self.capacity_headroom
        domestic_cap = headroom * self.domestic_output[:, None, :]  # (i,1,s)
        domestic_qty = jnp.minimum(self.diversion_sector * displaced, domestic_cap)
        domestic_gain_sector = (0.5 * phi * t * domestic_qty).sum(axis=1)
        pool = displaced - domestic_qty  # (i,j,s)
        # Weights/recipients over exporter axis k (actors + ROW).
        not_self_jk = 1.0 - jnp.eye(n + 1, dtype=flows.dtype)  # (j,k)
        weights = flows[:, None, :, :] * not_self_jk[None, :, :, None]  # (i,j,k,s)
        caps = headroom * weights
        placed, remaining = self._waterfill_tensor(pool, weights, caps)
        post_flows = allowed + placed.sum(axis=1)
        gain_tensor = 0.5 * phi * t[:, :, None, :] * placed
        diverted_gain_sector = gain_tensor.sum(axis=(0, 1))[:n, :]
        diverted_volume = placed.sum(axis=(0, 1, 3))[:n]
        # Transshipment via actor intermediaries k (never ROW, as oracle).
        consumer_extra_sector = jnp.zeros((n, s))
        unmet_sector = remaining.sum(axis=1)
        transshipped_sector = jnp.zeros((n, s))
        seized_sector = jnp.zeros((n, s))
        final_unmet_cells = remaining
        if self.transship_enabled:
            # Eligibility E[i,j,k,s]: flows[i,k,s] > 0 and flows[k,j,s] > 0,
            # intermediary k an actor distinct from importer i and source j.
            ik_e = jnp.broadcast_to(flows[:, :n, :][:, None, :, :], (n, n + 1, n, s))
            flows_kj = jnp.transpose(flows[:n, :, :], (1, 0, 2))  # (j,k,s)
            kj_e = jnp.broadcast_to(flows_kj[None, :, :, :], (n, n + 1, n, s))
            k_actor = jnp.arange(n)
            not_i = k_actor[None, None, :, None] != jnp.arange(n)[:, None, None, None]
            not_j = k_actor[None, None, :, None] != jnp.arange(n + 1)[None, :, None, None]
            elig_mask = (ik_e > 0.0) & (kj_e > 0.0) & not_i & not_j
            weights_t = jnp.where(elig_mask, ik_e, 0.0)
            caps_t = headroom * weights_t
            attempts, remaining2 = self._waterfill_tensor(remaining, weights_t, caps_t)
            attempt_total = attempts.sum(axis=2)  # (i,j,s)
            seized = self.transship_seizure * attempt_total
            delivered = attempts * (1.0 - self.transship_seizure)
            delivered_total = delivered.sum(axis=2)
            post_flows = post_flows.at[:, :n, :].add(delivered.sum(axis=1))
            margin = self.transship_premium * delivered
            diverted_gain_sector = diverted_gain_sector + margin.sum(axis=(0, 1))
            consumer_extra_sector = consumer_extra_sector + (
                self.transship_premium * delivered_total
                + phi * jnp.maximum(t, 0.1) * seized
            ).sum(axis=1)
            transshipped_sector = transshipped_sector + delivered_total.sum(axis=1)
            seized_sector = seized_sector + seized.sum(axis=1)
            final_unmet_cells = remaining2
            unmet_sector = remaining2.sum(axis=1)
        # Shortage loss on the final unmet pool, per (i,j,s) - oracle parity.
        consumer_extra_sector = consumer_extra_sector + (
            0.5 * phi * jnp.maximum(t, 0.1) * final_unmet_cells
        ).sum(axis=1)
        return {
            "post_flows": post_flows,
            "domestic_gain_sector": domestic_gain_sector,
            "domestic_qty_sector": domestic_qty.sum(axis=1),
            "diverted_gain_sector": diverted_gain_sector,
            "diverted_volume": diverted_volume,
            "consumer_extra_sector": consumer_extra_sector,
            "unmet_sector": unmet_sector,
            "transshipped_sector": transshipped_sector,
            "seized_sector": seized_sector,
        }

    def compute_outcomes(self, tariffs, shock=None, subsidies=None, reputation=None,
                         export_restrict=None, bloc_id=None):
        n, s = self.num_actors, self.num_sectors
        phi = self.pass_through_sector
        flows = self.baseline_flows
        if bloc_id is None:
            bloc_id = jnp.full((n,), -1, dtype=jnp.int32)
        t_actor = jnp.clip(tariffs, self.cell_floor, self._dyn_ceiling(bloc_id))
        zeros_row = jnp.zeros((n, 1, s), dtype=t_actor.dtype)
        t = jnp.concatenate([t_actor, zeros_row], axis=1)  # (N, N+1, S), ROW last
        shock_factor, vol_factor, supply_mag = self._shock_factors(shock, n, s)

        price_factor = (1.0 + phi * t) * shock_factor
        multiplier = price_factor ** -self.elasticity_sector
        quantity_raw = multiplier * flows * vol_factor
        # Export controls (5.13): exporter-major restrict -> (i,j,s).
        if export_restrict is None:
            restrict_full = jnp.zeros_like(quantity_raw)
        else:
            restrict_actor = jnp.clip(
                jnp.transpose(export_restrict, (1, 0, 2)), 0.0, 1.0
            )
            restrict_full = jnp.concatenate(
                [restrict_actor, jnp.zeros((n, 1, s), dtype=restrict_actor.dtype)], axis=1
            )
        allowed = quantity_raw * (1.0 - restrict_full)
        banned = quantity_raw - allowed
        quantity = allowed
        border = jnp.maximum(0.0, 1.0 - (1.0 - phi) * t)
        displaced_price = jnp.maximum(flows - quantity_raw, 0.0)
        displaced = displaced_price + banned
        active = (displaced > 0.0) & ((t > 0.0) | (banned > 0.0))

        revenue_sector = (t * border * allowed).sum(axis=1)
        extra_rate = jnp.maximum(price_factor - 1.0 - phi * t, 0.0)
        consumer_sector = (
            phi * t * allowed + 0.5 * phi * t * displaced_price
            + phi * t * banned + 0.5 * phi * t * banned
            + extra_rate * allowed + 0.5 * extra_rate * displaced_price
            + extra_rate * banned
        ).sum(axis=1)
        loss_full = (
            (1.0 - phi) * t * allowed + 0.5 * (1.0 - phi) * t * displaced_price
            + (1.0 - phi) * t * banned + 0.5 * (1.0 - phi) * t * banned
        )
        export_loss_sector = loss_full[:, :n, :].sum(axis=0)  # exporter-major (N, S)
        export_restricted_sector = banned[:, :n, :].sum(axis=0)

        total_sector = self.baseline_imports_sector
        ratio = flows / jnp.where(total_sector > 0.0, total_sector, 1.0)[:, None, :]
        weighted = (ratio * (phi * t * multiplier + restrict_full * phi * 0.5)).sum(axis=1)
        input_cost_sector = (
            self.input_share_sector * self.domestic_output * weighted
        ) * (1.0 + supply_mag)

        diversion = self.diversion_sector
        unmet_sector = jnp.zeros((n, s))
        transshipped_sector = jnp.zeros((n, s))
        seized_sector = jnp.zeros((n, s))
        if self.capacity_enabled:
            cap = self._capacity_diversion(flows, t, phi, jnp.where(active, displaced, 0.0), allowed)
            post_flows = cap["post_flows"]
            domestic_qty_sector = cap["domestic_qty_sector"]
            domestic_gain_sector = cap["domestic_gain_sector"]
            diverted_gain_sector = cap["diverted_gain_sector"]
            diverted_volume = cap["diverted_volume"]
            consumer_sector = consumer_sector + cap["consumer_extra_sector"]
            unmet_sector = cap["unmet_sector"]
            transshipped_sector = cap["transshipped_sector"]
            seized_sector = cap["seized_sector"]
        else:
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
        if subsidies is not None:
            domestic_gain_sector = domestic_gain_sector + subsidies * self.domestic_output
        export_restricted_volume = export_restricted_sector.sum(axis=1)
        unmet_demand = unmet_sector.sum(axis=1)
        transshipped_volume = transshipped_sector.sum(axis=1)
        seized_volume = seized_sector.sum(axis=1)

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
                jnp.zeros_like(welfare) if reputation is None else reputation,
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
            "export_restricted_volume": export_restricted_volume,
            "unmet_demand": unmet_demand,
            "transshipped_volume": transshipped_volume,
            "seized_volume": seized_volume,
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
        dyn_ceiling = self._dyn_ceiling(state.bloc_id)
        raise_ok = (state.tariffs < dyn_ceiling - _EPS)[:, :, :, None] & affordable
        cut_ok = (state.tariffs > self.cell_floor + _EPS)[:, :, :, None] & affordable
        cap = state.capital[:, None, None]
        turn = state.turn
        deal_active = (state.deal_expiry >= turn) & (state.deal_level >= 0.0)
        busy = (
            deal_active
            | jnp.transpose(deal_active, (1, 0, 2))
            | state.proposals
            | jnp.transpose(state.proposals, (1, 0, 2))
        )
        propose_ok = (
            (cap + _EPS >= self.mech["deal_propose_cost"]) & ~busy
        )[:, :, :, None] & jnp.ones((1, 1, 1, 3), dtype=bool)
        accept_ok = (
            jnp.transpose(state.proposals, (1, 0, 2))
            & (turn <= jnp.transpose(state.proposal_expiry, (1, 0, 2)))
        )[:, :, :, None] & jnp.ones((1, 1, 1, 3), dtype=bool)
        exemption_ok = (
            (state.tariffs > self.cell_floor + _EPS)
            & (cap + _EPS >= self.tier_costs[1])
        )[:, :, :, None] & jnp.ones((1, 1, 1, 3), dtype=bool)
        dispute_ok = jnp.broadcast_to(
            (cap + _EPS >= self.mech["dispute_cost"])[:, :, :, None], (n, n, s, 3)
        ) & jnp.ones((1, 1, 1, 3), dtype=bool)
        subsidize_ok = jnp.broadcast_to(
            (state.subsidy_remaining <= 0)[:, None, :, None]
            & (self.subsidy_cost_by_tier[None, None, None, :] <= state.capital[:, None, None, None] + _EPS)
            & (
                state.reserves[:, None, None, None] + _EPS
                >= (self.subsidy_debit_by_tier[None, None, None, :] * self.gdp[:, None, None, None])
            ),
            (n, n, s, 3),
        ) & (actors[:, None] == actors[None, :])[:, :, None, None]
        # Schema v3 masks (Mechanics 5.12-5.14).
        ones3 = jnp.ones((1, 1, 1, 3), dtype=bool)
        if self.num_blocs > 0:
            join_cond = (
                self.bloc_eligible
                & (state.bloc_id[:, None] != jnp.arange(self.num_blocs)[None, :])
                & (state.bloc_id[:, None] == -1)
                & (turn > state.bloc_cooldown_until)[:, None]
                & (state.capital[:, None] + _EPS >= self.mech["bloc_join_cost"])
            )  # (N, B)
            join_ok = join_cond[:, :, None, None] & ones3
            join_full = jnp.zeros((n, n, s, 3), dtype=bool).at[:, : self.num_blocs, :, :].set(join_ok)
        else:
            join_full = jnp.zeros((n, n, s, 3), dtype=bool)
        leave_ok = jnp.broadcast_to(
            ((state.bloc_id >= 0) & (state.capital + _EPS >= self.mech["bloc_leave_cost"]))[:, None, None, None],
            (n, n, s, 3),
        ) & (actors[:, None] == actors[None, :])[:, :, None, None]
        impose_ok = (state.export_restrict < 1.0 - 1e-9)[:, :, :, None] & affordable
        lift_ok = (state.export_restrict > 1e-9)[:, :, :, None] & affordable
        # Incoming raises last turn: partner j raised on actor i at turn-1.
        incoming = (
            jnp.transpose(state.last_dir, (1, 0, 2)) == 1
        ) & (jnp.transpose(state.last_dir_turn, (1, 0, 2)) == turn - 1)  # (i,j,s)
        below_ceil = state.tariffs < dyn_ceiling - _EPS
        ret_any_capital = (state.capital + _EPS >= self.tier_costs[0])[:, None, None, None]
        ret_mirror_ok = (incoming & below_ceil)[:, :, :, None] & ret_any_capital & ones3
        ret_sector_ok = ret_mirror_ok
        incoming_any = incoming.any(axis=2)  # (i,j)
        ret_broad_ok = (
            incoming_any[:, :, None] & below_ceil
        )[:, :, :, None] & ret_any_capital & ones3
        # Pressure received by the partner (j) in sector s: [i,j,s] = pressure[j,s].
        pressure_on_partner = jnp.transpose(
            jnp.broadcast_to(state.dispute_pressure[:, None, :], (n, n, s)), (1, 0, 2)
        )
        remedy_unlocked = (
            (state.dispute_filed_turn >= 0)
            & ((turn - state.dispute_filed_turn) >= self.mech["remedy_delay"])
            & (pressure_on_partner >= self.mech["remedy_threshold"])
        )
        remedy_ok = (
            remedy_unlocked[:, :, :, None]
            & below_ceil[:, :, :, None]
            & (self.tier_costs[None, None, None, :] * self.mech["remedy_cost_factor"]
               <= state.capital[:, None, None, None] + _EPS)
        )
        kinds = [
            raise_ok, cut_ok, propose_ok, accept_ok, exemption_ok, dispute_ok,
            subsidize_ok, join_full, leave_ok, impose_ok, lift_ok,
            ret_mirror_ok, ret_sector_ok, ret_broad_ok, remedy_ok,
        ]
        mask = jnp.stack(kinds, axis=1)  # (N,15,N,S,3)
        kind_axis = jnp.arange(self.num_kinds)[None, :, None, None, None]
        self_partner = (actors[:, None] == actors[None, :])[:, None, :, None, None]
        mask = mask & not_self
        mask = jnp.where(kind_axis == KIND_SUBSIDIZE - 1, mask | (jnp.stack(kinds, axis=1) & self_partner), mask)
        mask = jnp.where(kind_axis == KIND_LEAVE_BLOC - 1, jnp.stack(kinds, axis=1) & self_partner, mask)
        mask = jnp.where(kind_axis == KIND_JOIN_BLOC - 1, jnp.stack(kinds, axis=1), mask)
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
        shock_feats = jnp.concatenate(
            [
                jnp.asarray([(state.shock_kind == k).astype(jnp.float64) for k in (1, 2, 3, 4)]),
                jnp.asarray([state.shock_magnitude, state.shock_remaining.astype(jnp.float64) / 4.0]),
            ]
        )
        return {
            "tariffs": state.tariffs,
            "actor_stats": actor_stats,
            "own_outcome": own_outcome,
            "global_stats": global_stats,
            "proposals": state.proposals,
            "credibility": state.credibility,
            "dispute_pressure": state.dispute_pressure,
            "subsidy_boost": state.subsidy_boost,
            "shock_feats": shock_feats,
            "bloc_id": state.bloc_id,
            "export_restrict": state.export_restrict,
            "remedy_level": state.remedy_level,
        }

    def _effective_tariffs(self, state, tariffs=None):
        base = state.tariffs if tariffs is None else tariffs
        return jnp.where(state.remedy_remaining > 0, state.remedy_level, base)

    def observation(self, state):
        outcomes = self.compute_outcomes(
            self._effective_tariffs(state),
            export_restrict=state.export_restrict,
            bloc_id=state.bloc_id,
        )
        return self._observation(state, outcomes)

    # -- reset / step --
    def reset(self, key):
        n, s = self.num_actors, self.num_sectors
        return EnvState(
            tariffs=jnp.asarray(self.initial_tariffs),
            approval=jnp.full((n,), self.approval_start),
            capital=jnp.full((n,), self.capital_start),
            reserves=jnp.zeros((n,)),
            turn=jnp.asarray(1, dtype=jnp.int32),
            rng=key,
            proposals=jnp.zeros((n, n, s), dtype=bool),
            proposal_expiry=jnp.zeros((n, n, s), dtype=jnp.int32),
            deal_level=jnp.full((n, n, s), -1.0),
            deal_expiry=jnp.zeros((n, n, s), dtype=jnp.int32),
            credibility=jnp.full((n, n), self.mech["credibility_start"]),
            dispute_pressure=jnp.zeros((n, s)),
            subsidy_boost=jnp.zeros((n, s)),
            subsidy_remaining=jnp.zeros((n, s), dtype=jnp.int32),
            shock_kind=jnp.asarray(0, dtype=jnp.int32),
            shock_actor=jnp.asarray(-1, dtype=jnp.int32),
            shock_magnitude=jnp.asarray(0.0),
            shock_remaining=jnp.asarray(0, dtype=jnp.int32),
            shock_cooldown=jnp.asarray(0, dtype=jnp.int32),
            last_dir=jnp.zeros((n, n, s), dtype=jnp.int32),
            last_dir_turn=jnp.full((n, n, s), -100, dtype=jnp.int32),
            bloc_id=jnp.full((n,), -1, dtype=jnp.int32),
            bloc_cooldown_until=jnp.zeros((n,), dtype=jnp.int32),
            export_restrict=jnp.zeros((n, n, s)),
            remedy_level=jnp.full((n, n, s), -1.0),
            remedy_remaining=jnp.zeros((n, n, s), dtype=jnp.int32),
            dispute_filed_turn=jnp.full((n, n, s), -100, dtype=jnp.int32),
            last_step=jnp.zeros((n, n, s)),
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
                atype = action.get("type")
                # Schema v3 dict conventions (see schemas.JAX_ACTION_KINDS).
                if atype == "join_bloc":
                    bloc = action.get("partner")
                    if bloc not in self.bloc_ids:
                        continue
                    out[i, slot] = (KIND_JOIN_BLOC, self.bloc_ids.index(bloc), 0, 0)
                    continue
                if atype == "leave_bloc":
                    out[i, slot] = (KIND_LEAVE_BLOC, i, 0, 0)
                    continue
                if atype == "retaliate":
                    partner = action.get("partner")
                    mode = action.get("sector")
                    tier_name = action.get("tier", "medium")
                    if partner not in actor_index or partner == actor or tier_name not in _TIER_BY_NAME:
                        continue
                    if mode == "mirror":
                        out[i, slot] = (KIND_RETALIATE_MIRROR, actor_index[partner], 0, _TIER_BY_NAME[tier_name])
                    elif mode == "broad":
                        out[i, slot] = (KIND_RETALIATE_BROAD, actor_index[partner], 0, _TIER_BY_NAME[tier_name])
                    elif mode in sector_index:
                        out[i, slot] = (KIND_RETALIATE_SECTOR, actor_index[partner], sector_index[mode], _TIER_BY_NAME[tier_name])
                    continue
                kind = _KIND_BY_NAME.get(atype)
                if kind is None or kind == KIND_DO_NOTHING:
                    continue
                partner = action.get("partner")
                sector = action.get("sector")
                tier_name = action.get("tier", "medium")
                if kind == KIND_SUBSIDIZE:
                    # Subsidy partner convention: self (omitted partner ok).
                    if partner is None:
                        partner = actor
                    if partner != actor or sector not in sector_index or tier_name not in _TIER_BY_NAME:
                        continue
                elif (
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
        turn = state.turn
        tariffs = state.tariffs
        spent = jnp.zeros((n,), dtype=tariffs.dtype)
        seen = jnp.zeros((n, n, self.num_sectors), dtype=bool)
        slots_used = jnp.zeros((n,), dtype=jnp.int32)
        proposals = state.proposals
        prop_expiry = state.proposal_expiry
        deal_level = state.deal_level
        deal_expiry = state.deal_expiry
        dispute = state.dispute_pressure
        sub_boost = state.subsidy_boost
        sub_remain = state.subsidy_remaining
        reserves_cur = state.reserves
        last_dir = state.last_dir
        last_dir_turn = state.last_dir_turn
        # Schema v3 state + previous-turn snapshot for retaliate (5.14).
        bloc_id = state.bloc_id
        bloc_cooldown = state.bloc_cooldown_until
        export_restrict = state.export_restrict
        remedy_level = state.remedy_level
        remedy_remain = state.remedy_remaining
        filed_turn = state.dispute_filed_turn
        last_step = state.last_step
        prev_last_dir = state.last_dir
        prev_last_dir_turn = state.last_dir_turn
        prev_last_step = state.last_step
        erratic = jnp.zeros((n,), dtype=jnp.int32)
        mech = self.mech
        tier_steps = self.tier_steps
        for slot in range(self.action_budget):
            kind = actions[:, slot, 0]
            partner_raw = actions[:, slot, 1]
            sector_raw = actions[:, slot, 2]
            tier_raw = actions[:, slot, 3]
            partner = jnp.clip(partner_raw, 0, n - 1)
            sector = jnp.clip(sector_raw, 0, self.num_sectors - 1)
            tier = jnp.clip(tier_raw, 0, 2)
            in_range = (
                (partner_raw >= 0)
                & (partner_raw < n)
                & (sector_raw >= 0)
                & (sector_raw < self.num_sectors)
                & (tier_raw >= 0)
                & (tier_raw < 3)
            )
            has_slot = slots_used < self.action_budget
            available_cap = state.capital - spent
            dyn_ceiling = self._dyn_ceiling(bloc_id)
            # Tariff-family kinds (raise/cut/exemption).
            is_tariff = (kind == KIND_RAISE) | (kind == KIND_CUT) | (kind == KIND_EXEMPTION)
            valid_tariff = is_tariff & in_range & (partner_raw != actors)
            base = tariffs[actors, partner, sector]
            step_size = jnp.where(kind == KIND_EXEMPTION, tier_steps[1], tier_steps[tier])
            raw_level = jnp.where(kind == KIND_RAISE, base + step_size, base - step_size)
            level = jnp.clip(
                raw_level,
                self.cell_floor[actors, partner, sector],
                dyn_ceiling[actors, partner, sector],
            )
            already_seen = seen[actors, partner, sector]
            attempt = valid_tariff & ~already_seen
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
            cost = jnp.where(
                (kind == KIND_EXEMPTION) & (delta > 0.0),
                jnp.asarray(mech["exemption_cost"]),
                cost,
            )
            affordable = cost <= available_cap + _EPS
            accept = attempt & (level != base) & affordable & has_slot
            tariffs = tariffs.at[actors, partner, sector].set(
                jnp.where(accept, level, base)
            )
            spent = spent + jnp.where(accept, cost, 0.0)
            slots_used = slots_used + accept.astype(jnp.int32)
            direction = jnp.where(level > base, 1, jnp.where(level < base, -1, 0)).astype(jnp.int32)
            prev_dir = last_dir[actors, partner, sector]
            is_erratic = (
                accept
                & (prev_dir == -direction)
                & (direction != 0)
                & ((turn - last_dir_turn[actors, partner, sector]) <= 2)
            )
            erratic = erratic + is_erratic.astype(jnp.int32)
            last_dir = last_dir.at[actors, partner, sector].set(
                jnp.where(accept, direction, prev_dir)
            )
            last_dir_turn = last_dir_turn.at[actors, partner, sector].set(
                jnp.where(accept, turn, last_dir_turn[actors, partner, sector])
            )
            last_step = last_step.at[actors, partner, sector].set(
                jnp.where(accept, jnp.abs(level - base), last_step[actors, partner, sector])
            )
            available_cap = state.capital - spent
            has_slot = slots_used < self.action_budget
            # Propose deal.
            deal_active_now = (deal_expiry >= turn) & (deal_level >= 0.0)
            busy_cell = (
                deal_active_now[actors, partner, sector]
                | deal_active_now[partner, actors, sector]
                | proposals[actors, partner, sector]
                | proposals[partner, actors, sector]
            )
            accept_p = (
                (kind == KIND_PROPOSE_DEAL)
                & in_range
                & (partner_raw != actors)
                & ~busy_cell
                & has_slot
                & (jnp.asarray(mech["deal_propose_cost"]) <= available_cap + _EPS)
            )
            proposals = proposals.at[actors, partner, sector].set(
                jnp.where(accept_p, True, proposals[actors, partner, sector])
            )
            prop_expiry = prop_expiry.at[actors, partner, sector].set(
                jnp.where(accept_p, turn + 2, prop_expiry[actors, partner, sector])
            )
            spent = spent + jnp.where(accept_p, jnp.asarray(mech["deal_propose_cost"]), 0.0)
            slots_used = slots_used + accept_p.astype(jnp.int32)
            available_cap = state.capital - spent
            has_slot = slots_used < self.action_budget
            # Accept deal (reciprocal medium-tier cuts, direct-apply).
            has_prop = proposals[partner, actors, sector] & (
                turn <= prop_expiry[partner, actors, sector]
            )
            accept_a = (
                (kind == KIND_ACCEPT_DEAL)
                & in_range
                & (partner_raw != actors)
                & has_prop
                & has_slot
            )
            lvl_pa = jnp.clip(
                tariffs[partner, actors, sector] - tier_steps[1],
                self.cell_floor[partner, actors, sector],
                dyn_ceiling[partner, actors, sector],
            )
            lvl_ap = jnp.clip(
                tariffs[actors, partner, sector] - tier_steps[1],
                self.cell_floor[actors, partner, sector],
                dyn_ceiling[actors, partner, sector],
            )
            tariffs = tariffs.at[partner, actors, sector].set(
                jnp.where(accept_a, lvl_pa, tariffs[partner, actors, sector])
            )
            tariffs = tariffs.at[actors, partner, sector].set(
                jnp.where(accept_a, lvl_ap, tariffs[actors, partner, sector])
            )
            deal_level = deal_level.at[partner, actors, sector].set(
                jnp.where(accept_a, lvl_pa, deal_level[partner, actors, sector])
            )
            deal_level = deal_level.at[actors, partner, sector].set(
                jnp.where(accept_a, lvl_ap, deal_level[actors, partner, sector])
            )
            deal_expiry = deal_expiry.at[partner, actors, sector].set(
                jnp.where(accept_a, turn + mech["deal_duration"], deal_expiry[partner, actors, sector])
            )
            deal_expiry = deal_expiry.at[actors, partner, sector].set(
                jnp.where(accept_a, turn + mech["deal_duration"], deal_expiry[actors, partner, sector])
            )
            proposals = proposals.at[partner, actors, sector].set(
                jnp.where(accept_a, False, proposals[partner, actors, sector])
            )
            slots_used = slots_used + accept_a.astype(jnp.int32)
            has_slot = slots_used < self.action_budget
            # File dispute.
            accept_d = (
                (kind == KIND_DISPUTE)
                & in_range
                & (partner_raw != actors)
                & has_slot
                & (jnp.asarray(mech["dispute_cost"]) <= available_cap + _EPS)
            )
            dispute = dispute.at[partner, sector].add(
                jnp.where(accept_d, jnp.asarray(mech["dispute_pressure"]), 0.0)
            )
            spent = spent + jnp.where(accept_d, jnp.asarray(mech["dispute_cost"]), 0.0)
            filed_turn = filed_turn.at[actors, partner, sector].set(
                jnp.where(accept_d, turn, filed_turn[actors, partner, sector])
            )
            slots_used = slots_used + accept_d.astype(jnp.int32)
            available_cap = state.capital - spent
            has_slot = slots_used < self.action_budget
            # Subsidize own sector (partner == actor convention).
            sub_cost = self.subsidy_cost_by_tier[tier]
            sub_debit = self.subsidy_debit_by_tier[tier] * self.gdp[actors]
            accept_s = (
                (kind == KIND_SUBSIDIZE)
                & in_range
                & (partner_raw == actors)
                & (sub_remain[actors, sector] <= 0)
                & has_slot
                & (sub_cost <= available_cap + _EPS)
                & (sub_debit <= reserves_cur + _EPS)
            )
            reserves_cur = reserves_cur - jnp.where(accept_s, sub_debit, 0.0)
            spent = spent + jnp.where(accept_s, sub_cost, 0.0)
            sub_boost = sub_boost.at[actors, sector].set(
                jnp.where(accept_s, self.subsidy_boost_by_tier[tier], sub_boost[actors, sector])
            )
            sub_remain = sub_remain.at[actors, sector].set(
                jnp.where(accept_s, jnp.asarray(mech["subsidy_duration"], dtype=jnp.int32), sub_remain[actors, sector])
            )
            slots_used = slots_used + accept_s.astype(jnp.int32)
            available_cap = state.capital - spent
            has_slot = slots_used < self.action_budget
            # Schema v3: join/leave bloc (partner axis = bloc index for join).
            if self.num_blocs > 0:
                join_eligible = self.bloc_eligible[actors, jnp.clip(partner_raw, 0, self.num_blocs - 1)]
            else:
                join_eligible = jnp.zeros((n,), dtype=bool)
            accept_j = (
                (kind == KIND_JOIN_BLOC)
                & (partner_raw >= 0)
                & (partner_raw < self.num_blocs)
                & join_eligible
                & (bloc_id == -1)
                & (turn > bloc_cooldown)
                & has_slot
                & (jnp.asarray(mech["bloc_join_cost"]) <= available_cap + _EPS)
            )
            bloc_id = jnp.where(accept_j, partner, bloc_id)
            spent = spent + jnp.where(accept_j, jnp.asarray(mech["bloc_join_cost"]), 0.0)
            slots_used = slots_used + accept_j.astype(jnp.int32)
            available_cap = state.capital - spent
            has_slot = slots_used < self.action_budget
            accept_l = (
                (kind == KIND_LEAVE_BLOC)
                & (bloc_id >= 0)
                & has_slot
                & (jnp.asarray(mech["bloc_leave_cost"]) <= available_cap + _EPS)
            )
            spent = spent + jnp.where(accept_l, jnp.asarray(mech["bloc_leave_cost"]), 0.0)
            bloc_cooldown = jnp.where(
                accept_l, turn + jnp.asarray(mech["bloc_cooldown"], dtype=jnp.int32), bloc_cooldown
            )
            bloc_id = jnp.where(accept_l, jnp.asarray(-1, dtype=jnp.int32), bloc_id)
            slots_used = slots_used + accept_l.astype(jnp.int32)
            available_cap = state.capital - spent
            has_slot = slots_used < self.action_budget
            # Schema v3: export controls (exporter -> importer matrix).
            exp_cost = self.tier_costs[tier]
            exp_current = export_restrict[actors, partner, sector]
            exp_new = jnp.clip(
                exp_current
                + jnp.where(kind == KIND_IMPOSE_EXPORT, self.export_steps[tier], -self.export_steps[tier]),
                0.0, 1.0,
            )
            accept_e = (
                ((kind == KIND_IMPOSE_EXPORT) | (kind == KIND_LIFT_EXPORT))
                & in_range
                & (partner_raw != actors)
                & has_slot
                & (exp_new != exp_current)
                & (exp_cost <= available_cap + _EPS)
            )
            export_restrict = export_restrict.at[actors, partner, sector].set(
                jnp.where(accept_e, exp_new, exp_current)
            )
            spent = spent + jnp.where(accept_e, exp_cost, 0.0)
            slots_used = slots_used + accept_e.astype(jnp.int32)
            available_cap = state.capital - spent
            has_slot = slots_used < self.action_budget
            # Schema v3: retaliate bundles (one slot, per-cell capital).
            is_ret = (
                (kind == KIND_RETALIATE_MIRROR)
                | (kind == KIND_RETALIATE_SECTOR)
                | (kind == KIND_RETALIATE_BROAD)
            )
            ret_any = jnp.zeros((n,), dtype=bool)
            incoming_by_sector = (
                (prev_last_dir[partner, actors, :] == 1)
                & (prev_last_dir_turn[partner, actors, :] == turn - 1)
            )  # (N, S): partner raised on actor last turn
            incoming_any_ret = incoming_by_sector.any(axis=1)
            for sc in range(self.num_sectors):
                inc_sc = incoming_by_sector[:, sc]
                eligible_sc = jnp.where(
                    kind == KIND_RETALIATE_MIRROR, inc_sc,
                    jnp.where(
                        kind == KIND_RETALIATE_SECTOR, inc_sc & (sector == sc),
                        incoming_any_ret,
                    ),
                )
                step_sc = jnp.where(
                    kind == KIND_RETALIATE_MIRROR,
                    prev_last_step[partner, actors, sc],
                    tier_steps[tier],
                )
                base_sc = tariffs[actors, partner, sc]
                level_sc = jnp.clip(
                    base_sc + step_sc,
                    self.cell_floor[actors, partner, sc],
                    dyn_ceiling[actors, partner, sc],
                )
                delta_sc = jnp.abs(level_sc - base_sc)
                cost_tier_sc = jnp.where(
                    delta_sc <= tier_steps[0] + _EPS, 0,
                    jnp.where(delta_sc <= tier_steps[1] + _EPS, 1, 2),
                )
                cost_sc = jnp.where(delta_sc > 0.0, self.tier_costs[cost_tier_sc], 0.0)
                accept_sc = (
                    is_ret
                    & (partner_raw >= 0) & (partner_raw < n) & (partner_raw != actors)
                    & (tier_raw >= 0) & (tier_raw < 3)
                    & eligible_sc
                    & ~seen[actors, partner, sc]
                    & (level_sc > base_sc + _EPS)
                    & (cost_sc <= (state.capital - spent) + _EPS)
                    & has_slot
                )
                seen = seen.at[actors, partner, sc].set(
                    jnp.where(accept_sc, True, seen[actors, partner, sc])
                )
                tariffs = tariffs.at[actors, partner, sc].set(
                    jnp.where(accept_sc, level_sc, base_sc)
                )
                spent = spent + jnp.where(accept_sc, cost_sc, 0.0)
                ret_any = ret_any | accept_sc
                prev_dir_sc = last_dir[actors, partner, sc]
                is_erratic_sc = (
                    accept_sc
                    & (prev_dir_sc == -1)
                    & ((turn - last_dir_turn[actors, partner, sc]) <= 2)
                )
                erratic = erratic + is_erratic_sc.astype(jnp.int32)
                last_dir = last_dir.at[actors, partner, sc].set(
                    jnp.where(accept_sc, jnp.asarray(1, dtype=jnp.int32), prev_dir_sc)
                )
                last_dir_turn = last_dir_turn.at[actors, partner, sc].set(
                    jnp.where(accept_sc, turn, last_dir_turn[actors, partner, sc])
                )
                last_step = last_step.at[actors, partner, sc].set(
                    jnp.where(accept_sc, delta_sc, last_step[actors, partner, sc])
                )
            slots_used = slots_used + ret_any.astype(jnp.int32)
            available_cap = state.capital - spent
            has_slot = slots_used < self.action_budget
            # Schema v3: apply remedy (provisional duty overlay).
            remedy_cost = self.tier_costs[tier] * mech["remedy_cost_factor"]
            remedy_base = tariffs[actors, partner, sector]
            remedy_level_new = jnp.clip(
                remedy_base + tier_steps[tier],
                self.cell_floor[actors, partner, sector],
                dyn_ceiling[actors, partner, sector],
            )
            remedy_unlocked_now = (
                (filed_turn[actors, partner, sector] >= 0)
                & ((turn - filed_turn[actors, partner, sector]) >= mech["remedy_delay"])
                & (dispute[partner, sector] >= mech["remedy_threshold"])
            )
            accept_r = (
                (kind == KIND_APPLY_REMEDY)
                & in_range
                & (partner_raw != actors)
                & remedy_unlocked_now
                & (remedy_level_new > remedy_base + _EPS)
                & (remedy_cost <= available_cap + _EPS)
                & has_slot
            )
            remedy_level = remedy_level.at[actors, partner, sector].set(
                jnp.where(accept_r, remedy_level_new, remedy_level[actors, partner, sector])
            )
            remedy_remain = remedy_remain.at[actors, partner, sector].set(
                jnp.where(
                    accept_r,
                    jnp.asarray(mech["remedy_duration"], dtype=jnp.int32),
                    remedy_remain[actors, partner, sector],
                )
            )
            spent = spent + jnp.where(accept_r, remedy_cost, 0.0)
            slots_used = slots_used + accept_r.astype(jnp.int32)

        # Deal breach/expiry, credibility (mirrors _advance_deals).
        breach = (deal_expiry >= turn) & (deal_level >= 0.0) & (tariffs > deal_level + 1e-9)
        expired = (deal_expiry > 0) & (turn > deal_expiry)
        broken_events = breach.sum(axis=(1, 2)).astype(jnp.int32)
        pair_broken = breach.any(axis=2)
        pair_broken = pair_broken | jnp.transpose(pair_broken)
        pair_kept = expired.any(axis=2)
        pair_kept = (pair_kept | jnp.transpose(pair_kept)) & ~pair_broken
        credibility = state.credibility
        credibility = jnp.where(
            pair_broken,
            jnp.clip(credibility - mech["credibility_broken"], 0.0, 1.0),
            credibility,
        )
        credibility = jnp.where(
            pair_kept,
            jnp.clip(credibility + mech["credibility_kept"], 0.0, 1.0),
            credibility,
        )
        credibility = credibility + mech["credibility_drift"] * (
            mech["credibility_start"] - credibility
        )
        clear = expired | breach
        clear_both = clear | jnp.transpose(clear, (1, 0, 2))
        deal_level = jnp.where(clear_both, jnp.asarray(-1.0), deal_level)
        deal_expiry = jnp.where(clear_both, 0, deal_expiry)
        proposals = proposals & (turn <= prop_expiry)
        dispute = dispute * mech["dispute_decay"]
        # Shock draw (state PRNG; sequence is env-specific by design).
        k1, k2 = jax.random.split(state.rng)
        u = jax.random.uniform(k1)
        draw_kind = jax.random.randint(k2, (), 1, 5, dtype=jnp.int32)
        k3, k4 = jax.random.split(k2)
        draw_actor = jax.random.randint(k3, (), 0, n, dtype=jnp.int32)
        has_shock = state.shock_remaining > 0
        can_draw = bool(mech["shocks_enabled"]) & (state.shock_cooldown <= 0) & ~has_shock
        draw = can_draw & (u < mech["shock_probability"])
        shock_kind = jnp.where(has_shock, state.shock_kind, jnp.where(draw, draw_kind, 0))
        shock_actor = jnp.where(
            has_shock, state.shock_actor, jnp.where(draw, draw_actor, -1)
        )
        shock_mag = jnp.where(
            has_shock,
            state.shock_magnitude,
            jnp.where(draw, self.shock_magnitudes[jnp.clip(draw_kind - 1, 0, 3)], 0.0),
        )
        shock_rem = jnp.where(
            has_shock,
            state.shock_remaining,
            jnp.where(draw, self.shock_durations[jnp.clip(draw_kind - 1, 0, 3)], 0),
        )
        cooldown_now = jnp.where(
            has_shock | draw,
            state.shock_cooldown,
            jnp.where(state.shock_cooldown > 0, state.shock_cooldown - 1, 0),
        )
        reputation_vec = (
            -0.15 * broken_events.astype(jnp.float64)
            - 0.02 * erratic.astype(jnp.float64)
        )
        effective_tariffs = jnp.where(remedy_remain > 0, remedy_level, tariffs)
        outcomes = self.compute_outcomes(
            effective_tariffs,
            shock={
                "kind_idx": shock_kind,
                "actor_idx": shock_actor,
                "magnitude": shock_mag,
            },
            subsidies=sub_boost,
            reputation=reputation_vec,
            export_restrict=export_restrict,
            bloc_id=bloc_id,
        )
        # Countdowns after outcomes (subsidy/shock include this turn).
        remedy_remain_next = jnp.where(remedy_remain > 0, remedy_remain - 1, 0)
        remedy_level_next = jnp.where(remedy_remain_next > 0, remedy_level, -1.0)
        sub_remain_next = jnp.where(sub_remain > 0, sub_remain - 1, 0)
        sub_boost_next = jnp.where(sub_remain_next > 0, sub_boost, 0.0)
        shock_rem_next = jnp.where(shock_rem > 0, shock_rem - 1, 0)
        shock_expired = (shock_rem > 0) & (shock_rem_next <= 0)
        cooldown_next = jnp.where(
            shock_expired, jnp.asarray(mech["shock_cooldown"], dtype=jnp.int32), cooldown_now
        )
        shock_kind_next = jnp.where(shock_rem_next > 0, shock_kind, 0)
        shock_actor_next = jnp.where(shock_rem_next > 0, shock_actor, -1)
        shock_mag_next = jnp.where(shock_rem_next > 0, shock_mag, 0.0)

        new_capital = jnp.clip(
            state.capital - spent + self.capital_regen, 0.0, self.capital_cap
        )
        new_reserves = reserves_cur + outcomes["tariff_revenue"]
        new_approval = jnp.clip(
            state.approval
            + self.approval_drift * (self.approval_baseline - state.approval)
            + 100.0 * outcomes["approval_signal"],
            0.0,
            100.0,
        )
        new_rng, _ = jax.random.split(k4)
        next_state = EnvState(
            tariffs=tariffs,
            approval=new_approval,
            capital=new_capital,
            reserves=new_reserves,
            turn=turn + 1,
            rng=new_rng,
            proposals=proposals,
            proposal_expiry=prop_expiry,
            deal_level=deal_level,
            deal_expiry=deal_expiry,
            credibility=credibility,
            dispute_pressure=dispute,
            subsidy_boost=sub_boost_next,
            subsidy_remaining=sub_remain_next,
            shock_kind=shock_kind_next.astype(jnp.int32),
            shock_actor=shock_actor_next.astype(jnp.int32),
            shock_magnitude=shock_mag_next,
            shock_remaining=shock_rem_next.astype(jnp.int32),
            shock_cooldown=cooldown_next.astype(jnp.int32),
            last_dir=last_dir,
            last_dir_turn=last_dir_turn,
            bloc_id=bloc_id.astype(jnp.int32),
            bloc_cooldown_until=bloc_cooldown.astype(jnp.int32),
            export_restrict=export_restrict,
            remedy_level=remedy_level_next,
            remedy_remaining=remedy_remain_next.astype(jnp.int32),
            dispute_filed_turn=filed_turn.astype(jnp.int32),
            last_step=last_step,
        )
        done = next_state.turn > self.episode_length
        info = dict(outcomes)
        info["spent"] = spent
        info["broken_deals"] = broken_events
        info["erratic_reversals"] = erratic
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
