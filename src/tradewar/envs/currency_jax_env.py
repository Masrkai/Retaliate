"""C4 pure-JAX parallel environment for Currency War (docs/setting2.md).

Mirrors tradewar/engine/currency_multi_country.py in fixed-shape arrays
and uses vmap over parallel envs, following the same conventions as
tradewar/envs/jax_env.py.

Action encoding per actor: (K, 3) int32 = [kind, partner, tier]
  kind:
    0 = do_nothing
    1 = devalue
    2 = appreciate
    3 = intervene_buy
    4 = intervene_sell
    5 = propose_accord
    6 = accept_accord
  tier: 0/1/2 = low/medium/high
"""
from typing import NamedTuple

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

from tradewar.engine import currency_multi_country as cmc

SETTING = "currency_war"
SCHEMA_VERSION = cmc.SCHEMA_VERSION
KIND_DO_NOTHING = 0
KIND_DEVALUE = 1
KIND_APPRECIATE = 2
KIND_INTERVENE_BUY = 3
KIND_INTERVENE_SELL = 4
KIND_PROPOSE_ACCORD = 5
KIND_ACCEPT_ACCORD = 6
NUM_KINDS = 6
_EPS = 1e-12


class CurrencyEnvState(NamedTuple):
    fx_index: jax.Array        # (N,)
    inflation: jax.Array       # (N,)
    fx_reserves: jax.Array     # (N,)
    approval: jax.Array        # (N,)
    capital: jax.Array         # (N,)
    turn: jax.Array            # scalar int32
    rng: jax.Array             # PRNG key
    proposals: jax.Array       # (N, N) bool proposer -> partner
    proposal_expiry: jax.Array # (N, N) int32
    accord_center: jax.Array   # (N, N) float, -1 = inactive
    accord_expiry: jax.Array   # (N, N) int32
    credibility: jax.Array     # (N, N) float
    last_dir: jax.Array        # (N,) int32
    last_dir_turn: jax.Array   # (N,) int32


class JaxCurrencyWarEnv:
    """Vectorized pure-JAX Currency War env mirroring currency_multi_country."""

    def __init__(self, cfg=None, episode_length=20):
        self.cfg = cfg if cfg is not None else cmc.load_config()
        self.episode_length = int(episode_length)
        self.actor_ids = tuple(cmc.country_ids(self.cfg))
        self.sector_ids = tuple(cmc.sector_ids(self.cfg))
        self.num_actors = len(self.actor_ids)
        self.num_sectors = len(self.sector_ids)
        self.action_budget = int(self.cfg.get("action_budget", 3))
        self.num_kinds = NUM_KINDS

        n, s = self.num_actors, self.num_sectors
        flows = cmc.baseline_flows(self.cfg)
        exp_ids = list(self.actor_ids) + [cmc.ROW_ID]
        baseline = np.zeros((n, n + 1, s))
        for i, imp in enumerate(self.actor_ids):
            for j, exp in enumerate(exp_ids):
                for k, sec in enumerate(self.sector_ids):
                    baseline[i, j, k] = flows[imp].get(exp, {}).get(sec, 0.0)
        self.baseline_flows = jnp.asarray(baseline)
        self.baseline_volume = float(baseline.sum())

        by_id = {c["id"]: c for c in self.cfg["countries"]}
        self.gdp = jnp.asarray([float(by_id[c]["gdp"]) for c in self.actor_ids])
        self.openness = jnp.asarray([float(by_id[c]["openness"]) for c in self.actor_ids])
        self.debt_share = jnp.asarray([float(by_id[c].get("foreign_debt_share", 0.0)) for c in self.actor_ids])
        self.reserves_start = jnp.asarray([float(by_id[c].get("fx_reserves_start", 100.0)) for c in self.actor_ids])
        self.domestic_output = jnp.asarray([
            [cmc.domestic_output(self.cfg, c, sec) for sec in self.sector_ids]
            for c in self.actor_ids
        ])
        self.lobbying = jnp.asarray([
            [cmc.lobbying_weights(self.cfg, c)[sec] for sec in self.sector_ids]
            for c in self.actor_ids
        ])
        self.baseline_imports_sector = self.baseline_flows.sum(axis=1)
        self.baseline_imports = self.baseline_imports_sector.sum(axis=1)

        mech = cmc._mech_cfg(self.cfg)
        self.mech = mech
        self.fx_min = float(self.cfg.get("fx_min", 0.5))
        self.fx_max = float(self.cfg.get("fx_max", 1.5))
        self.phi = float(self.cfg["fx_pass_through"])
        self.elasticity = float(self.cfg["trade_elasticity"])
        self.input_share = float(self.cfg["imported_input_share"])
        self.diversion = float(self.cfg["domestic_diversion_share"])
        self.fx_steps = jnp.asarray([mech["fx_step"][t] for t in ("low", "medium", "high")])
        self.fx_cap_costs = jnp.asarray([mech["fx_cap_cost"][t] for t in ("low", "medium", "high")])
        self.interv_res_frac = jnp.asarray([mech["interv_reserve_frac"][t] for t in ("low", "medium", "high")])
        self.interv_cap_costs = jnp.asarray([mech["interv_cap_cost"][t] for t in ("low", "medium", "high")])
        self.capital_cap = float(self.cfg["political_capital"]["cap"])
        self.capital_start = float(self.cfg["political_capital"]["start"])
        self.capital_regen = float(self.cfg["political_capital"]["regen_per_turn"])
        self.approval_start = float(self.cfg["approval"]["start"])
        self.approval_baseline = float(self.cfg["approval"]["baseline"])
        self.approval_drift = float(self.cfg["approval"]["drift_back"])
        self.approval_price_w = float(self.cfg["approval"]["price_weight"])
        self.approval_emp_w = float(self.cfg["approval"]["employment_weight"])
        self.collapse_threshold = float(self.cfg["reward"]["collapse_threshold"])
        self.collapse_penalty = float(self.cfg["reward"]["collapse_penalty"])
        rw = self.cfg.get("reward", {}).get("weights") or {}
        self.reward_weights = jnp.asarray([
            float(rw.get("welfare", 1.0)),
            float(rw.get("approval", 1.0)),
            float(rw.get("sector_protection", 0.25)),
            float(rw.get("world_trade_collapse", 1.0)),
            float(rw.get("reputation", 1.0)),
        ])
        self._step_jit = None
        self._reset_jit = None

    def compute_outcomes(self, fx_index, inflation=None, reputation=None):
        n, s = self.num_actors, self.num_sectors
        fx_actor = jnp.clip(fx_index, self.fx_min, self.fx_max)
        fx_all = jnp.concatenate([fx_actor, jnp.asarray([1.0])], axis=0)  # ROW = 1.0
        rel_fx = fx_all[None, :] / fx_actor[:, None]  # (i, j)
        price_delta = self.phi * (rel_fx - 1.0)
        price_factor = jnp.maximum(0.05, 1.0 + price_delta)
        mult = price_factor ** -self.elasticity  # (i, j)
        flows = self.baseline_flows
        qty = jnp.maximum(0.0, mult[:, :, None] * flows)
        displaced = flows - qty

        pd3 = price_delta[:, :, None]
        pos = pd3 > 0.0
        neg = pd3 < 0.0
        pos_disp = jnp.maximum(displaced, 0.0)
        neg_disp = jnp.maximum(-displaced, 0.0)

        consumer = jnp.where(
            pos, pd3 * qty + 0.5 * pd3 * pos_disp,
            jnp.where(neg, -((-pd3) * flows + 0.5 * (-pd3) * neg_disp), 0.0),
        ).sum(axis=(1, 2))

        exp_loss = jnp.where(pos, -0.5 * pd3 * pos_disp, 0.0)
        exp_gain = jnp.where(neg, 0.5 * (-pd3) * neg_disp + 0.25 * (-pd3) * jnp.maximum(qty - flows, 0.0), 0.0)
        export_gain_sector = (exp_loss + exp_gain)[:, :n, :].sum(axis=0)

        total_sec = self.baseline_imports_sector
        ratio = flows / jnp.where(total_sec > 0.0, total_sec, 1.0)[:, None, :]
        weighted_pd = (ratio * pd3 * mult[:, :, None]).sum(axis=1)
        input_cost_sector = self.input_share * self.domestic_output * weighted_pd

        active_div = pos & (displaced > 0.0)
        dom_gain_sector = jnp.where(active_div, 0.5 * pd3 * self.diversion * displaced, 0.0).sum(axis=1)
        rem = jnp.where(active_div, (1.0 - self.diversion) * displaced, 0.0)
        alt_total = total_sec[:, None, :] - flows
        safe_alt = jnp.where(alt_total > 0.0, alt_total, 1.0)
        coeff = jnp.where(alt_total > 0.0, rem / safe_alt, 0.0)
        excl_coeff = coeff.sum(axis=1, keepdims=True) - coeff
        post_flows = qty + flows * excl_coeff
        gain_coeff = jnp.where(alt_total > 0.0, 0.5 * pd3 * coeff, 0.0)
        excl_gain = gain_coeff.sum(axis=1, keepdims=True) - gain_coeff
        div_gain_sector = (flows * excl_gain).sum(axis=0)[:n, :]

        depreciation = jnp.maximum(0.0, 1.0 / fx_actor - 1.0)
        infl = jnp.zeros((n,)) if inflation is None else jnp.maximum(0.0, inflation)
        inflation_cost = (
            self.mech["inflation_welfare_weight"]
            * (infl + self.mech["inflation_feed"] * depreciation)
            * self.openness * self.gdp
        )
        debt_cost = self.mech["debt_cost_scale"] * self.debt_share * depreciation * self.gdp

        producer_gain = dom_gain_sector.sum(axis=1)
        div_gain = div_gain_sector.sum(axis=1)
        export_gain = export_gain_sector.sum(axis=1)
        input_cost = input_cost_sector.sum(axis=1)
        welfare = -consumer + producer_gain + div_gain + export_gain - input_cost - inflation_cost - debt_cost

        sec_net = dom_gain_sector + div_gain_sector + export_gain_sector - input_cost_sector
        emp_sig = (
            jnp.where(self.domestic_output > 0.0, self.lobbying * sec_net / jnp.where(self.domestic_output > 0.0, self.domestic_output, 1.0), 0.0).sum(axis=1)
            / s
        )
        price_pain = jnp.where(self.baseline_imports > 0.0, consumer / jnp.where(self.baseline_imports > 0.0, self.baseline_imports, 1.0), 0.0) + 0.5 * infl
        app_sig = -self.approval_price_w * price_pain + self.approval_emp_w * emp_sig

        world_vol = post_flows.sum()
        world_idx = 100.0 * world_vol / self.baseline_volume if self.baseline_volume else jnp.asarray(100.0)
        collapse = jnp.where(world_idx < 100.0 * self.collapse_threshold, jnp.asarray(-self.collapse_penalty), jnp.asarray(0.0))
        welfare_norm = welfare / jnp.where(self.gdp > 0.0, self.gdp, 1.0)
        rep = jnp.zeros((n,)) if reputation is None else reputation
        comps = jnp.stack([welfare_norm, app_sig, emp_sig, jnp.broadcast_to(collapse, (n,)), rep], axis=-1)
        return {
            "welfare_change": welfare,
            "welfare_pct_gdp": 100.0 * welfare_norm,
            "inflation_cost": inflation_cost,
            "debt_service_cost": debt_cost,
            "approval_signal": app_sig,
            "employment_signal": emp_sig,
            "world_trade_index": world_idx,
            "reward_components": comps,
            "reward": comps @ self.reward_weights,
        }

    def build_features(self, state):
        """Per-actor feature vector (N, F) specific to Setting 2 (Currency War)."""
        n = self.num_actors
        gdp_safe = jnp.where(self.gdp > 0.0, self.gdp, 1.0)
        own = jnp.stack([
            state.fx_index,
            state.inflation,
            state.fx_reserves / gdp_safe,
            state.approval / 100.0,
            state.capital / self.capital_cap,
            self.openness,
            self.debt_share,
            self.gdp / jnp.max(gdp_safe),
        ], axis=-1)
        fx_all = jnp.broadcast_to(state.fx_index[None, :], (n, n))
        inf_all = jnp.broadcast_to(state.inflation[None, :], (n, n))
        prop_in = jnp.transpose(state.proposals).astype(jnp.float64)
        turn_feat = jnp.full((n, 1), state.turn.astype(jnp.float64) / (self.episode_length + 1))
        return jnp.clip(jnp.concatenate([own, fx_all, inf_all, prop_in, state.credibility, turn_feat, jnp.eye(n)], axis=-1), -10.0, 10.0)

    def build_mask(self, state):
        n = self.num_actors
        fx, cap, res = state.fx_index, state.capital, state.fx_reserves
        deval_ok = (fx[:, None] > self.fx_min + _EPS) & (self.fx_cap_costs[None, :] <= cap[:, None] + _EPS)
        appr_ok = (fx[:, None] < self.fx_max - _EPS) & (self.fx_cap_costs[None, :] <= cap[:, None] + _EPS)
        ibuy_ok = (fx[:, None] > self.fx_min + _EPS) & (self.interv_cap_costs[None, :] <= cap[:, None] + _EPS)
        res_need = self.interv_res_frac[None, :] * self.gdp[:, None]
        isell_ok = (fx[:, None] < self.fx_max - _EPS) & (self.interv_cap_costs[None, :] <= cap[:, None] + _EPS) & (res[:, None] + _EPS >= res_need)
        not_self = jnp.arange(n)[:, None] != jnp.arange(n)[None, :]
        active = (state.accord_expiry >= state.turn) & (state.accord_center >= 0.0)
        busy = active | jnp.transpose(active) | state.proposals | jnp.transpose(state.proposals)
        prop_ok = not_self & ~busy & (cap[:, None] + _EPS >= self.mech["accord_propose_cost"])
        acc_ok = not_self & jnp.transpose(state.proposals) & (state.turn <= jnp.transpose(state.proposal_expiry))
        return {
            "devalue": deval_ok,
            "appreciate": appr_ok,
            "intervene_buy": ibuy_ok,
            "intervene_sell": isell_ok,
            "propose_accord": prop_ok,
            "accept_accord": acc_ok,
            "do_nothing": jnp.ones((n,), dtype=bool),
        }

    def reset(self, key):
        n = self.num_actors
        return CurrencyEnvState(
            fx_index=jnp.ones((n,)),
            inflation=jnp.zeros((n,)),
            fx_reserves=self.reserves_start,
            approval=jnp.full((n,), self.approval_start),
            capital=jnp.full((n,), self.capital_start),
            turn=jnp.asarray(1, dtype=jnp.int32),
            rng=key,
            proposals=jnp.zeros((n, n), dtype=bool),
            proposal_expiry=jnp.zeros((n, n), dtype=jnp.int32),
            accord_center=jnp.full((n, n), -1.0),
            accord_expiry=jnp.zeros((n, n), dtype=jnp.int32),
            credibility=jnp.full((n, n), self.mech["cred_start"]),
            last_dir=jnp.zeros((n,), dtype=jnp.int32),
            last_dir_turn=jnp.full((n,), -100, dtype=jnp.int32),
        )

    def zero_actions(self):
        return np.zeros((self.num_actors, self.action_budget, 3), dtype=np.int32)

    def step(self, state, actions):
        n = self.num_actors
        actors = jnp.arange(n)
        turn = state.turn
        fx = state.fx_index
        res = state.fx_reserves
        cap = state.capital
        props = state.proposals
        prop_exp = state.proposal_expiry
        acc_c = state.accord_center
        acc_exp = state.accord_expiry
        last_dir = state.last_dir
        last_turn = state.last_dir_turn
        erratic = jnp.zeros((n,), dtype=jnp.int32)

        for slot in range(self.action_budget):
            kind = actions[:, slot, 0]
            partner = jnp.clip(actions[:, slot, 1], 0, n - 1)
            tier = jnp.clip(actions[:, slot, 2], 0, 2)
            step_sz = self.fx_steps[tier]

            # Devalue / Appreciate
            is_dev = kind == KIND_DEVALUE
            is_app = kind == KIND_APPRECIATE
            fx_cost = self.fx_cap_costs[tier]
            new_fx_da = jnp.clip(jnp.where(is_dev, fx - step_sz, fx + step_sz), self.fx_min, self.fx_max)
            ok_da = (is_dev | is_app) & (jnp.abs(new_fx_da - fx) > _EPS) & (fx_cost <= cap + _EPS)
            dir_da = jnp.where(new_fx_da > fx, 1, -1).astype(jnp.int32)
            erratic = erratic + (ok_da & (last_dir == -dir_da) & ((turn - last_turn) <= 2)).astype(jnp.int32)
            fx = jnp.where(ok_da, new_fx_da, fx)
            cap = cap - jnp.where(ok_da, fx_cost, 0.0)
            last_dir = jnp.where(ok_da, dir_da, last_dir)
            last_turn = jnp.where(ok_da, turn, last_turn)

            # Intervene buy / sell
            is_ib = kind == KIND_INTERVENE_BUY
            is_is = kind == KIND_INTERVENE_SELL
            icost = self.interv_cap_costs[tier]
            rdelta = self.interv_res_frac[tier] * self.gdp
            new_fx_i = jnp.clip(jnp.where(is_ib, fx - step_sz, fx + step_sz), self.fx_min, self.fx_max)
            can_res = jnp.where(is_is, res + _EPS >= rdelta, True)
            ok_i = (is_ib | is_is) & (jnp.abs(new_fx_i - fx) > _EPS) & (icost <= cap + _EPS) & can_res
            fx = jnp.where(ok_i, new_fx_i, fx)
            res = jnp.where(ok_i, jnp.maximum(0.0, res + jnp.where(is_ib, rdelta, -rdelta)), res)
            cap = cap - jnp.where(ok_i, icost, 0.0)

            # Propose accord
            active_now = (acc_exp >= turn) & (acc_c >= 0.0)
            busy = active_now[actors, partner] | active_now[partner, actors] | props[actors, partner] | props[partner, actors]
            ok_p = (kind == KIND_PROPOSE_ACCORD) & (partner != actors) & ~busy & (cap + _EPS >= self.mech["accord_propose_cost"])
            props = props.at[actors, partner].set(jnp.where(ok_p, True, props[actors, partner]))
            prop_exp = prop_exp.at[actors, partner].set(jnp.where(ok_p, turn + 2, prop_exp[actors, partner]))
            cap = cap - jnp.where(ok_p, self.mech["accord_propose_cost"], 0.0)

            # Accept accord
            has_prop = props[partner, actors] & (turn <= prop_exp[partner, actors])
            ok_a = (kind == KIND_ACCEPT_ACCORD) & (partner != actors) & has_prop
            acc_c = acc_c.at[partner, actors].set(jnp.where(ok_a, fx[partner], acc_c[partner, actors]))
            acc_c = acc_c.at[actors, partner].set(jnp.where(ok_a, fx[actors], acc_c[actors, partner]))
            acc_exp = acc_exp.at[partner, actors].set(jnp.where(ok_a, turn + self.mech["accord_duration"], acc_exp[partner, actors]))
            acc_exp = acc_exp.at[actors, partner].set(jnp.where(ok_a, turn + self.mech["accord_duration"], acc_exp[actors, partner]))
            props = props.at[partner, actors].set(jnp.where(ok_a, False, props[partner, actors]))

        breach = (acc_exp >= turn) & (acc_c >= 0.0) & (jnp.abs(fx[:, None] - acc_c) > self.mech["accord_band"] + 1e-9)
        expired = (acc_exp > 0) & (turn > acc_exp)
        broken_cnt = breach.sum(axis=1).astype(jnp.int32)
        pair_broken = breach | jnp.transpose(breach)
        pair_kept = (expired | jnp.transpose(expired)) & ~pair_broken
        cred = jnp.where(pair_broken, jnp.clip(state.credibility - self.mech["cred_broken"], 0.0, 1.0), state.credibility)
        cred = jnp.where(pair_kept, jnp.clip(cred + self.mech["cred_kept"], 0.0, 1.0), cred)
        cred = cred + self.mech["cred_drift"] * (self.mech["cred_start"] - cred)
        clear = expired | breach | jnp.transpose(expired | breach)
        acc_c = jnp.where(clear, jnp.asarray(-1.0), acc_c)
        acc_exp = jnp.where(clear, 0, acc_exp)
        props = props & (turn <= prop_exp)

        rep = -0.15 * broken_cnt.astype(jnp.float64) - 0.02 * erratic.astype(jnp.float64)
        outcomes = self.compute_outcomes(fx, inflation=state.inflation, reputation=rep)

        depreciation = jnp.maximum(0.0, 1.0 / fx - 1.0)
        new_inf = jnp.maximum(0.0, state.inflation * (1.0 - self.mech["inflation_decay"]) + self.mech["inflation_feed"] * depreciation)
        new_app = jnp.clip(
            state.approval + self.approval_drift * (self.approval_baseline - state.approval) + 100.0 * outcomes["approval_signal"],
            0.0, 100.0,
        )
        new_cap = jnp.clip(cap + self.capital_regen, 0.0, self.capital_cap)
        new_rng, _ = jax.random.split(state.rng)

        next_state = CurrencyEnvState(
            fx_index=fx,
            inflation=new_inf,
            fx_reserves=res,
            approval=new_app,
            capital=new_cap,
            turn=turn + 1,
            rng=new_rng,
            proposals=props,
            proposal_expiry=prop_exp,
            accord_center=acc_c,
            accord_expiry=acc_exp,
            credibility=cred,
            last_dir=last_dir,
            last_dir_turn=last_turn,
        )
        done = next_state.turn > self.episode_length
        return next_state, self.build_features(next_state), outcomes["reward"], done, outcomes

    def batched_reset_jit(self):
        if self._reset_jit is None:
            self._reset_jit = jax.jit(jax.vmap(self.reset))
        return self._reset_jit

    def batched_step_jit(self):
        if self._step_jit is None:
            self._step_jit = jax.jit(jax.vmap(self.step))
        return self._step_jit


def make_env(cfg=None, episode_length=20):
    return JaxCurrencyWarEnv(cfg=cfg, episode_length=episode_length)
