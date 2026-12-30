"""Schema v2 mechanics: deals, subsidies, disputes, shocks (tariff-war-gaps plan)."""
import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

try:
    import jax
    import numpy as np
except ImportError:  # pragma: no cover
    jax = None
    np = None

from tradewar.engine import multi_country


def _cfg():
    cfg = multi_country.load_config()
    cfg["shocks"] = dict(cfg.get("shocks") or {}, enabled=False)
    return cfg


def _end(state, cfg, actions=None):
    return multi_country.end_turn(state, {}, cfg, agent_actions=actions or {})


class TestDeals(unittest.TestCase):
    def _setup_pair(self):
        cfg = _cfg()
        state = multi_country.initial_state(cfg)
        state["tariffs"]["USA"]["CHN"]["electronics"] = 0.3
        state["tariffs"]["CHN"]["USA"]["electronics"] = 0.3
        state["outcomes"] = multi_country.compute_outcomes(state["tariffs"], cfg)
        return cfg, state

    def _propose_accept(self, cfg, state):
        _end(state, cfg, {"USA": [{"type": "propose_deal", "partner": "CHN", "sector": "electronics", "tier": "low"}]})
        self.assertEqual(len(state["proposals"]), 1)
        _end(state, cfg, {"CHN": [{"type": "accept_deal", "partner": "USA", "sector": "electronics", "tier": "low"}]})
        self.assertEqual(len(state["deals"]), 1)

    def test_deal_lifecycle_and_breach(self):
        cfg, state = self._setup_pair()
        self._propose_accept(cfg, state)
        # Reciprocal one-medium-tier cuts applied at acceptance.
        self.assertAlmostEqual(state["tariffs"]["USA"]["CHN"]["electronics"], 0.15)
        self.assertAlmostEqual(state["tariffs"]["CHN"]["USA"]["electronics"], 0.15)
        self.assertEqual(state["deals"][0]["expires_turn"], 2 + 8)
        # Mask: accept no longer legal, propose blocked while deal active.
        mask = multi_country.build_mask(state, cfg, "USA")
        self.assertFalse(mask["propose_deal"]["CHN"]["electronics"]["low"])
        # USA breaks the deal by raising above the agreed level.
        _end(state, cfg, {"USA": [{"type": "raise_tariff", "partner": "CHN", "sector": "electronics", "tier": "high"}]})
        self.assertEqual(state["deals"], [])
        cred = state["credibility"][multi_country._pair_key("USA", "CHN")]
        self.assertLess(cred, 0.5)
        rep = state["outcomes"]["countries"]["USA"]["reward_components"]["reputation"]
        self.assertLess(rep, 0.0)
        rep_chn = state["outcomes"]["countries"]["CHN"]["reward_components"]["reputation"]
        self.assertEqual(rep_chn, 0.0)

    def test_deal_kept_expiry_raises_credibility(self):
        cfg, state = self._setup_pair()
        self._propose_accept(cfg, state)
        for _ in range(9):
            _end(state, cfg)
        self.assertEqual(state["deals"], [])
        cred = state["credibility"][multi_country._pair_key("USA", "CHN")]
        self.assertGreaterEqual(cred, 0.54)

    def test_proposal_lapses_without_accept(self):
        cfg, state = self._setup_pair()
        _end(state, cfg, {"USA": [{"type": "propose_deal", "partner": "CHN", "sector": "electronics", "tier": "low"}]})
        _end(state, cfg)
        _end(state, cfg)
        _end(state, cfg)  # partner had turns 2 and 3 to accept; lapses at turn 4 processing
        self.assertEqual(state["proposals"], [])

    def test_deal_farming_never_gains_reputation(self):
        cfg, state = self._setup_pair()
        for _cycle in range(2):
            self._propose_accept(cfg, state)
            for _ in range(9):
                _end(state, cfg)
                for cid in multi_country.country_ids(cfg):
                    rep = state["outcomes"]["countries"][cid]["reward_components"]["reputation"]
                    self.assertLessEqual(rep, 0.0)
            for value in state["credibility"].values():
                self.assertLessEqual(value, 1.0)

    def test_dove_accepts_trusted_proposal(self):
        from tradewar.agents.registry import build_composition, load_roster, with_default_personality
        from tradewar.game.controller import build_contexts, collect_actions, make_rngs

        cfg, state = self._setup_pair()
        state["proposals"].append({
            "proposer": "CHN", "partner": "USA", "sector": "electronics",
            "turn": 1, "expires_turn": 3,
        })
        composition = build_composition(multi_country.country_ids(cfg), load_roster())
        composition["USA"] = {
            "core": "dove",
            "personality": with_default_personality({}, multi_country.sector_ids(cfg)),
        }
        contexts = build_contexts(state, cfg, composition, actors=["USA"])
        actions = collect_actions(contexts, composition, make_rngs(cfg, 1, actors=["USA"]))
        types = [a["type"] for a in actions["USA"]]
        self.assertIn("accept_deal", types)


class TestSubsidiesDisputesExemptions(unittest.TestCase):
    def test_subsidy_mask_debit_and_expiry(self):
        cfg = _cfg()
        state = multi_country.initial_state(cfg)
        mask = multi_country.build_mask(state, cfg, "USA")
        self.assertFalse(any(mask["subsidize"]["energy"].values()))  # no reserves yet
        state["reserves"]["USA"] = 1000.0
        _end(state, cfg, {"USA": [{"type": "subsidize", "sector": "energy", "tier": "medium"}]})
        # Medium debit is 1 percent of GDP (USA GDP 27000 bn -> 270).
        revenue = state["outcomes"]["countries"]["USA"]["tariff_revenue"]
        self.assertAlmostEqual(state["reserves"]["USA"], 1000.0 - 270.0 + revenue, places=6)
        self.assertEqual(state["subsidies"]["USA"]["energy"]["remaining"], 3)
        boost_gain = 0.05 * multi_country.domestic_output(cfg, "USA", "energy")
        self.assertGreaterEqual(
            state["outcomes"]["countries"]["USA"]["sectors"]["energy"]["producer_gain"],
            boost_gain - 1e-9,
        )
        for _ in range(3):
            _end(state, cfg)
        self.assertNotIn("USA", state["subsidies"])

    def test_dispute_pressure_decays(self):
        cfg = _cfg()
        state = multi_country.initial_state(cfg)
        _end(state, cfg, {"USA": [{"type": "file_dispute", "partner": "CHN", "sector": "energy", "tier": "low"}]})
        self.assertAlmostEqual(state["dispute_pressure"]["CHN"]["energy"], 0.5)
        obs = multi_country.build_observation(state, cfg, "CHN")
        self.assertAlmostEqual(obs["dispute_pressure"]["energy"], 0.5)
        _end(state, cfg)
        self.assertAlmostEqual(state["dispute_pressure"]["CHN"]["energy"], 0.25)

    def test_exemption_respects_pref_floor(self):
        cfg = _cfg()
        cfg["pref_floor"] = {"USA": {"CHN": {"electronics": 0.1}}}
        multi_country.validate_config(cfg)
        state = multi_country.initial_state(cfg)
        state["tariffs"]["USA"]["CHN"]["electronics"] = 0.3
        _end(state, cfg, {"USA": [{"type": "grant_exemption", "partner": "CHN", "sector": "electronics", "tier": "low"}]})
        self.assertAlmostEqual(state["tariffs"]["USA"]["CHN"]["electronics"], 0.15)
        _end(state, cfg, {"USA": [{"type": "grant_exemption", "partner": "CHN", "sector": "electronics", "tier": "low"}]})
        self.assertAlmostEqual(state["tariffs"]["USA"]["CHN"]["electronics"], 0.1)
        mask = multi_country.build_mask(state, cfg, "USA")
        self.assertFalse(mask["exemption"]["CHN"]["electronics"]["low"])


class TestShocksCalibrationPersistence(unittest.TestCase):
    def test_shock_determinism_and_expiry(self):
        cfg = _cfg()
        cfg["shocks"] = {
            "enabled": True,
            "probability_per_turn": 1.0,
            "cooldown_turns": 10,
            "kinds": {"commodity_price_spike": {"magnitude": 0.10, "duration_turns": 2}},
        }
        runs = []
        for _ in range(2):
            state = multi_country.initial_state(cfg)
            _end(state, cfg)
            runs.append(copy.deepcopy(state["shock"]))
            self.assertIsNotNone(state["shock"])
            self.assertLess(state["outcomes"]["world_trade_index"], 100.0)
        self.assertEqual(runs[0], runs[1])
        state = multi_country.initial_state(cfg)
        _end(state, cfg)
        _end(state, cfg)
        _end(state, cfg)
        self.assertIsNone(state["shock"])  # expired, cooldown blocks redraw

    def test_per_sector_elasticity_and_baseline_tariffs(self):
        cfg = _cfg()
        cfg["sector_params"] = {"electronics": {"trade_elasticity": 6.0}}
        cfg["baseline_tariffs"] = {"USA": {"CHN": {"electronics": 0.2}}}
        multi_country.validate_config(cfg)
        state = multi_country.initial_state(cfg)
        self.assertAlmostEqual(state["tariffs"]["USA"]["CHN"]["electronics"], 0.2)
        steep = multi_country.compute_outcomes(state["tariffs"], cfg)
        flat_cfg = _cfg()
        flat_cfg["baseline_tariffs"] = cfg["baseline_tariffs"]
        flat = multi_country.compute_outcomes(state["tariffs"], flat_cfg)
        self.assertLess(steep["world_trade_index"], flat["world_trade_index"])

    def test_persistent_flows_spike(self):
        cfg = _cfg()
        cfg["persistent_flows"] = True
        cfg["flow_persistence"] = 0.5
        state = multi_country.initial_state(cfg)
        base_cell = multi_country.baseline_flows(cfg)["USA"]["CHN"]["electronics"]
        _end(state, cfg, {"USA": [{"type": "raise_tariff", "partner": "CHN", "sector": "electronics", "tier": "high"}]})
        self.assertLess(state["flow_baseline"]["USA"]["CHN"]["electronics"], base_cell)
        cfg2 = _cfg()
        state2 = multi_country.initial_state(cfg2)
        _end(state2, cfg2, {"USA": [{"type": "raise_tariff", "partner": "CHN", "sector": "electronics", "tier": "high"}]})
        self.assertEqual(
            state2["flow_baseline"]["USA"]["CHN"]["electronics"], base_cell
        )


class TestClosureAndMetrics(unittest.TestCase):
    def test_metrics_history_and_fields(self):
        cfg = _cfg()
        state = multi_country.initial_state(cfg)
        _end(state, cfg, {"USA": [{"type": "raise_tariff", "partner": "CHN", "sector": "energy", "tier": "medium"}]})
        metrics = state["metrics"]["USA"]
        for key in ("trade_balance_bn", "employment_signal", "price_pain_fraction", "sector_employment"):
            self.assertIn(key, metrics)
        self.assertEqual(set(metrics["sector_employment"]), set(multi_country.sector_ids(cfg)))
        self.assertEqual(len(state["metrics_history"]), 1)
        self.assertEqual(state["metrics_history"][0]["turn"], 1)

    def test_terminal_on_zero_approval(self):
        cfg = _cfg()
        state = multi_country.initial_state(cfg)
        state["approval"]["USA"] = 0.0
        before = state["turn"]
        out = multi_country.end_turn(state, {}, cfg, agent_actions={})
        self.assertEqual(out["turn"], before)
        self.assertEqual(out["terminal"]["status"], "lost")

    def test_scenario_payload_via_handle(self):
        cfg = _cfg()
        state = multi_country.initial_state(cfg)
        out = multi_country.handle(
            state, {"type": "scenario", "scenario_id": "bilateral_escalation", "actor": "USA"}, cfg
        )
        self.assertEqual(out["scenario"]["id"], "bilateral_escalation")
        self.assertAlmostEqual(out["tariffs"]["USA"]["CHN"]["steel_metals"], 0.25)
        self.assertEqual(out["terminal"]["status"], "ongoing")


@unittest.skipUnless(jax is not None, "JAX not installed")
class TestJaxV2(unittest.TestCase):
    def test_forced_shock_and_subsidy_equivalence(self):
        from tradewar.envs.jax_env import JaxTradeWarEnv

        cfg = _cfg()
        env = JaxTradeWarEnv(cfg, episode_length=20)
        tariffs = np.zeros((8, 8, 5))
        tariffs[0, 1, 2] = 0.3
        tdict = {
            i: {
                j: {s: float(tariffs[env.actor_ids.index(i)][env.actor_ids.index(j)][k]) for k, s in enumerate(env.sector_ids)}
                for j in env.actor_ids
            }
            for i in env.actor_ids
        }
        subs = np.zeros((8, 5))
        subs[0, 1] = 0.05
        rep = np.zeros(8)
        rep[0] = -0.15
        got = env.compute_outcomes(
            tariffs,
            shock={"kind": "commodity_price_spike", "actor": -1, "magnitude": 0.1},
            subsidies=subs,
            reputation=rep,
        )
        want = multi_country.compute_outcomes(
            tdict,
            cfg,
            shock={"kind": "commodity_price_spike", "actor": None, "magnitude": 0.1},
            subsidies={"USA": {"energy": 0.05}},
            reputation={"USA": -0.15},
        )
        self.assertAlmostEqual(float(got["world_trade_index"]), want["world_trade_index"], places=9)
        for idx, cid in enumerate(env.actor_ids):
            self.assertAlmostEqual(
                float(got["welfare_change"][idx]),
                want["countries"][cid]["welfare_change"],
                places=7,
            )
            self.assertAlmostEqual(
                float(got["reward_components"][idx][4]),
                want["countries"][cid]["reward_components"]["reputation"],
                places=9,
            )

    def test_jax_deal_step_and_breach(self):
        from tradewar.envs.jax_env import JaxTradeWarEnv

        cfg = _cfg()
        env = JaxTradeWarEnv(cfg, episode_length=20)
        state = env.reset(jax.random.PRNGKey(3))
        tariffs = np.asarray(state.tariffs).copy()
        tariffs[0, 1, 0] = 0.3
        tariffs[1, 0, 0] = 0.3
        state = state._replace(tariffs=jax.numpy.asarray(tariffs))
        acts = env.zero_actions()
        acts[0, 0] = (3, 1, 0, 0)  # USA proposes to CHN agri_food
        state, _o, _r, _d, _info = env.step(state, acts)
        self.assertTrue(bool(state.proposals[0, 1, 0]))
        acts = env.zero_actions()
        acts[1, 0] = (4, 0, 0, 0)  # CHN accepts USA proposal
        state, _o, _r, _d, _info = env.step(state, acts)
        self.assertGreaterEqual(float(state.deal_level[0, 1, 0]), 0.0)
        self.assertAlmostEqual(float(state.tariffs[0, 1, 0]), 0.15, places=9)
        acts = env.zero_actions()
        acts[1, 0] = (1, 0, 0, 2)  # CHN raises back above agreed level
        state, _o, _r, _d, info = env.step(state, acts)
        self.assertGreaterEqual(float(info["broken_deals"][1]), 1.0)
        self.assertLess(float(state.credibility[0, 1]), 0.5)


if __name__ == "__main__":
    unittest.main()
