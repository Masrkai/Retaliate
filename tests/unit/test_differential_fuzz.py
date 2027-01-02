"""HARD tier (round 3): randomized differential parity across engines.

Round 2's JAX parity matrix was handcrafted step scenarios plus one
long gated random sequence. This file is the round-3 cross-check axis:

- short multi-seed randomized differential sequences run by DEFAULT
  (shocks off, reserves funded both sides): Python oracle and JAX env
  step the same seeded-random legal-format action dicts and must agree
  turn by turn on tariffs, approval, capital, reserves and reward;
- generated-shock lifecycle structure in BOTH engines at
  probability 1.0 (KNOWN-11 taxonomy, below): spell starts, cooldown
  spacing, magnitudes and finiteness agree structurally even though
  the draw streams do not;
- two-country oracle differential over seeded-random tariff pairs,
  extending the five spot cases in test_status_oracles.

KNOWN-11 taxonomy (pinned, not endorsed): with probability < 1 the
generated sequences differ by construction - Python draws from a
fresh Random(cfg seed, turn) over the cfg kinds keys (actor drawn
only for currency_swing), JAX draws from a threaded PRNG key over
the fixed four SHOCK_KINDS (actor always drawn). Forced-shock parity
is exact (test_v2_mechanics). Unification would need a shared
per-turn hash draw implemented in both engines; until then only
lifecycle structure is common contract.
"""
import copy
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

try:
    import jax
    import numpy as np
except ImportError:  # pragma: no cover - JAX is a declared dependency
    jax = None
    np = None

from tradewar.engine import multi_country


def _cfg(shocks_enabled=False):
    cfg = copy.deepcopy(multi_country.load_config())
    cfg["shocks"] = dict(cfg.get("shocks") or {}, enabled=shocks_enabled)
    return cfg


def _random_turns(rng, actors, sectors, bloc_ids, turns, max_actions=3):
    kinds = ("raise_tariff", "cut_tariff", "propose_deal", "accept_deal",
             "grant_exemption", "file_dispute", "subsidize", "join_bloc",
             "leave_bloc", "impose_export_control", "lift_export_control",
             "apply_remedy", "retaliate")

    def rand_action(actor):
        kind = rng.choice(kinds)
        partner = rng.choice([a for a in actors if a != actor])
        sector = rng.choice(sectors)
        tier = rng.choice(("low", "medium", "high"))
        if kind == "join_bloc":
            return {"type": kind, "partner": rng.choice(list(bloc_ids))}
        if kind == "leave_bloc":
            return {"type": kind}
        if kind == "subsidize":
            return {"type": kind, "sector": sector, "tier": tier}
        if kind == "retaliate":
            return {"type": kind, "partner": partner,
                    "sector": rng.choice(["mirror", "broad"] + list(sectors)), "tier": tier}
        return {"type": kind, "partner": partner, "sector": sector, "tier": tier}

    turns_out = []
    for _ in range(turns):
        turn = {}
        for actor in actors:
            chosen = [rand_action(actor) for _ in range(rng.randrange(0, max_actions + 1))]
            if chosen:
                turn[actor] = chosen
        turns_out.append(turn)
    return turns_out


def _multi_cfg_from_two_country(two_cfg):
    # Local copy of the round-2 mapping (test_status_oracles): ROW
    # share zeroed so multi reduces to the M1 payoff.
    countries = []
    for c in two_cfg["countries"]:
        partner = [o for o in two_cfg["countries"] if o["id"] != c["id"]][0]
        flow = float(c["imports_from"][partner["id"]])
        countries.append({
            "id": c["id"], "name": c["name"], "gdp": float(c["gdp"]),
            "openness": flow / float(c["gdp"]),
            "output_share": {"manufacturing": 1.0},
            "export_mix": {"manufacturing": 1.0},
            "lobbying": {"manufacturing": 1.0},
            "import_shares": {partner["id"]: 1.0, "ROW": 0.0},
        })
    return {
        "schema_version": 1, "seed": 1,
        "pass_through": two_cfg["pass_through"],
        "trade_elasticity": two_cfg["trade_elasticity"],
        "imported_input_share": two_cfg["imported_input_share"],
        "domestic_diversion_share": two_cfg["domestic_diversion_share"],
        "domestic_output_share_of_gdp": 0.3,
        "tariff_ceiling": two_cfg["tariff_ceiling"],
        "tier_steps": {"low": 0.05, "medium": 0.15, "high": 0.25},
        "action_budget": 4,
        "political_capital": {"cap": 100.0, "start": 100.0, "regen_per_turn": 20.0,
                              "costs": {"low": 5.0, "medium": 10.0, "high": 15.0}},
        "approval": {"start": 50.0, "baseline": 50.0, "drift_back": 0.1,
                     "price_weight": 0.6, "employment_weight": 0.4},
        "reward": {"collapse_threshold": 0.5, "collapse_penalty": 1.0},
        "sectors": [{"id": "manufacturing", "name": "Manufacturing"}],
        "row_export_mix": {"manufacturing": 1.0},
        "countries": countries,
    }


class TestTwoCountryRandomDifferential(unittest.TestCase):
    def test_random_tariff_pairs_match_two_country_oracle(self):
        from tradewar.engine import two_country

        two_cfg = two_country.load_config()
        multi_cfg = _multi_cfg_from_two_country(two_cfg)
        multi_country.validate_config(multi_cfg)
        rng = random.Random(7101)
        pairs = [(0.0, 0.0), (1.0, 1.0)]
        pairs += [(rng.uniform(0.0, 1.0), rng.uniform(0.0, 1.0)) for _ in range(10)]
        for ta, tb in pairs:
            with self.subTest(tariffs=(round(ta, 4), round(tb, 4))):
                two = two_country.compute_outcomes(
                    {"A": {"B": ta}, "B": {"A": tb}}, two_cfg)
                multi = multi_country.compute_outcomes(
                    {"A": {"B": {"manufacturing": ta}},
                     "B": {"A": {"manufacturing": tb}}}, multi_cfg)
                self.assertAlmostEqual(
                    multi["world_trade_volume"], two["world_trade_volume"], places=6)
                self.assertAlmostEqual(
                    multi["world_trade_index"], two["world_trade_index"], places=9)
                for cid in ("A", "B"):
                    for key in ("consumer_loss", "producer_gain",
                                "imported_input_cost", "export_producer_loss",
                                "tariff_revenue", "welfare_change", "welfare_pct_gdp"):
                        self.assertAlmostEqual(
                            multi["countries"][cid][key],
                            two["countries"][cid][key], places=6, msg=f"{cid}.{key}")


@unittest.skipUnless(jax is not None, "JAX not installed")
class TestRandomDifferentialPythonJax(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tradewar.envs.jax_env import JaxTradeWarEnv

        cls.cfg = _cfg(shocks_enabled=False)
        cls.env = JaxTradeWarEnv(cls.cfg, episode_length=40)

    def _oracle_tariffs(self, oracle):
        return np.array([
            [[oracle["tariffs"][i][j][s] for s in self.env.sector_ids]
             for j in self.env.actor_ids]
            for i in self.env.actor_ids])

    def test_short_random_sequences_match_python_oracle(self):
        # Two seeds x 8 turns in the DEFAULT run (round 2's random
        # sequence was 30 turns and long-gated only). Reserves funded
        # identically so subsidy paths can fire in both engines.
        for seed in (11, 22):
            with self.subTest(seed=seed):
                rng = random.Random(seed)
                turns = _random_turns(
                    rng, self.env.actor_ids, self.env.sector_ids,
                    self.env.bloc_ids, turns=8)
                jax_state = self.env.reset(jax.random.PRNGKey(seed))._replace(
                    reserves=np.full((8,), 20_000.0, dtype=np.float64))
                oracle = multi_country.initial_state(self.cfg)
                for cid in oracle["reserves"]:
                    oracle["reserves"][cid] = 20_000.0
                for turn_no, actions in enumerate(turns, start=1):
                    jax_state, _obs, reward, _done, _info = self.env.step(
                        jax_state, self.env.actions_from_dicts(actions))
                    multi_country.end_turn(oracle, {}, self.cfg, agent_actions=actions)
                    with self.subTest(seed=seed, turn=turn_no):
                        np.testing.assert_allclose(
                            np.asarray(jax_state.tariffs, dtype=float),
                            self._oracle_tariffs(oracle), rtol=1e-9, atol=1e-7)
                        for idx, cid in enumerate(self.env.actor_ids):
                            np.testing.assert_allclose(
                                float(jax_state.approval[idx]), oracle["approval"][cid],
                                rtol=1e-9, atol=1e-7, err_msg=f"{cid}.approval")
                            np.testing.assert_allclose(
                                float(jax_state.capital[idx]),
                                oracle["political_capital"][cid],
                                rtol=1e-9, atol=1e-7, err_msg=f"{cid}.capital")
                            np.testing.assert_allclose(
                                float(jax_state.reserves[idx]), oracle["reserves"][cid],
                                rtol=1e-9, atol=1e-7, err_msg=f"{cid}.reserves")
                            np.testing.assert_allclose(
                                float(np.asarray(reward, dtype=float)[idx]),
                                oracle["outcomes"]["countries"][cid]["reward_equal_weight"],
                                rtol=1e-9, atol=1e-7, err_msg=f"{cid}.reward")

    def test_generated_shock_spell_structure_both_engines(self):
        # KNOWN-11 structural contract at probability 1.0 with one
        # shipped kind: the draw always succeeds when eligible in both
        # engines, so spell starts (steps 1, 7, ...) and the
        # duration+cooldown period agree even though the underlying
        # RNG streams are unrelated. Post-step state shows the shock
        # only on a spell's first turn (remaining already decremented).
        from tradewar.envs.jax_env import JaxTradeWarEnv

        cfg = _cfg(shocks_enabled=True)
        cfg["shocks"] = {
            "enabled": True, "probability_per_turn": 1.0, "cooldown_turns": 4,
            "kinds": {"commodity_price_spike": {"magnitude": 0.10, "duration_turns": 2}},
        }
        oracle = multi_country.initial_state(cfg)
        py_visible = []
        for step in range(1, 13):
            multi_country.end_turn(oracle, {}, cfg, agent_actions={})
            if oracle.get("shock"):
                py_visible.append(step)
                self.assertEqual(oracle["shock"]["kind"], "commodity_price_spike")
                self.assertAlmostEqual(oracle["shock"]["magnitude"], 0.10)
            self.assertTrue(
                all(v == v and abs(v) != float("inf")
                    for row in oracle["outcomes"]["countries"].values()
                    for v in (row["welfare_pct_gdp"], row["reward_equal_weight"])))
        self.assertEqual(py_visible, [1, 7])

        env = JaxTradeWarEnv(cfg, episode_length=20)
        state = env.reset(jax.random.PRNGKey(5))
        jax_visible = []
        for step in range(1, 13):
            state, _obs, reward, _done, _info = env.step(state, env.zero_actions())
            self.assertTrue(np.all(np.isfinite(np.asarray(reward, dtype=float))))
            if int(state.shock_kind) != 0:
                jax_visible.append(step)
                self.assertAlmostEqual(float(state.shock_magnitude), 0.10)
        self.assertEqual(jax_visible, [1, 7])


if __name__ == "__main__":
    unittest.main()
