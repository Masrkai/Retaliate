"""Unit tests for Setting 2 Currency War (C1, C3, C5, and optional C4 JAX)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from tradewar.advisor import currency_advisor
from tradewar.benchmark import currency_nash
from tradewar.engine import currency_multi_country as cmc
from tradewar.engine import currency_two_country as c2
from tradewar.training.train_currency import run_degenerate_audit

try:
    import jax
    import numpy as np
except ImportError:
    jax = None
    np = None


class TestCurrencyTwoCountryAndNash(unittest.TestCase):
    def test_baseline_zero_welfare(self):
        cfg = c2.load_config()
        out = c2.compute_outcomes({"A": 1.0, "B": 1.0}, cfg)
        self.assertAlmostEqual(out["world_trade_index"], 100.0)
        for cid in ("A", "B"):
            self.assertAlmostEqual(out["countries"][cid]["welfare_change"], 0.0)

    def test_mutual_devaluation_worse_than_baseline(self):
        cfg = c2.load_config()
        result = currency_nash.solve(cfg)
        for cid in ("A", "B"):
            self.assertTrue(result["validation"]["mutual_max_deval_worse_than_baseline"][cid])

    def test_intervene_sell_zero_reserves_rejected(self):
        cfg = c2.load_config()
        state = c2.initial_state(cfg)
        state["fx_reserves"]["A"] = 0.0
        with self.assertRaises(ValueError):
            c2.apply_action(state, {"type": "intervene_sell", "actor": "A", "tier": "low"}, cfg)


class TestCurrencyMultiCountry(unittest.TestCase):
    def setUp(self):
        self.cfg = cmc.load_config()
        self.cfg["shocks"] = dict(self.cfg.get("shocks") or {}, enabled=False)

    def test_initial_state_and_determinism(self):
        s1 = cmc.initial_state(self.cfg)
        s2 = cmc.initial_state(self.cfg)
        self.assertEqual(s1["engine"], "currency_multi_country")
        self.assertEqual(s1["setting"], "currency_war")
        self.assertEqual(s1["outcomes"], s2["outcomes"])
        self.assertEqual(len(s1["actors"]), 8)

    def test_devaluation_raises_inflation_and_debt_service(self):
        state = cmc.initial_state(self.cfg)
        cmc.end_turn(state, {}, self.cfg, agent_actions={"BRA": [{"type": "devalue", "tier": "high"}]})
        self.assertLess(state["fx_index"]["BRA"], 1.0)
        self.assertGreater(state["inflation"]["BRA"], 0.0)
        self.assertGreater(state["outcomes"]["countries"]["BRA"]["debt_service_cost"], 0.0)

    def test_zero_reserves_masks_intervene_sell(self):
        state = cmc.initial_state(self.cfg)
        state["fx_reserves"]["USA"] = 0.0
        mask = cmc.build_mask(state, self.cfg, "USA")
        self.assertFalse(any(mask["intervene_sell"].values()))
        self.assertTrue(mask["do_nothing"])
        self.assertTrue(any(mask["intervene_buy"].values()))

    def test_accord_lifecycle_and_breach(self):
        state = cmc.initial_state(self.cfg)
        cmc.end_turn(state, {}, self.cfg, agent_actions={"USA": [{"type": "propose_accord", "partner": "CHN"}]})
        self.assertEqual(len(state["proposals"]), 1)
        cmc.end_turn(state, {}, self.cfg, agent_actions={"CHN": [{"type": "accept_accord", "partner": "USA"}]})
        self.assertEqual(len(state["accords"]), 1)
        cmc.end_turn(state, {}, self.cfg, agent_actions={"CHN": [{"type": "devalue", "tier": "high"}]})
        self.assertEqual(state["accords"], [])
        self.assertLess(state["outcomes"]["countries"]["CHN"]["reward_components"]["reputation"], 0.0)

    def test_scenarios_load_and_apply(self):
        for sid in ("competitive_devaluation", "reserve_defense", "capital_flight"):
            scen = cmc.load_scenario(sid)
            state = cmc.apply_scenario(self.cfg, scen)
            self.assertEqual(state["terminal"]["status"], "ongoing")
            lines = currency_advisor.advise(state, self.cfg, scen["human_actor"])
            self.assertGreater(len(lines), 0)

    def test_bridge_file_protocol_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            req, resp, st = tmp / "req.json", tmp / "resp.json", tmp / "state.json"
            req.write_text(json.dumps({"type": "devalue", "actor": "USA", "tier": "medium"}))
            self.assertEqual(cmc.main([str(req), str(resp), str(st)]), 0)
            req.write_text(json.dumps({"type": "end_turn", "actor": "USA"}))
            self.assertEqual(cmc.main([str(req), str(resp), str(st)]), 0)
            out = json.loads(resp.read_text())
            self.assertEqual(out["turn"], 2)
            self.assertAlmostEqual(out["fx_index"]["USA"], 0.90, places=6)

    def test_policy_rate_hike_and_cut(self):
        state = cmc.initial_state(self.cfg)
        state["inflation"]["USA"] = 0.08
        cmc.end_turn(state, {}, self.cfg, agent_actions={"USA": [{"type": "hike_rate", "tier": "high"}]})
        self.assertGreater(state["policy_rate"]["USA"], 0.04)
        self.assertGreater(state["fx_index"]["USA"], 1.0)
        self.assertLess(state["inflation"]["USA"], 0.08)
        old_rate = state["policy_rate"]["USA"]
        old_fx = state["fx_index"]["USA"]
        cmc.end_turn(state, {}, self.cfg, agent_actions={"USA": [{"type": "cut_rate", "tier": "medium"}]})
        self.assertLess(state["policy_rate"]["USA"], old_rate)
        self.assertLess(state["fx_index"]["USA"], old_fx)

    def test_trade_balance_reserve_feedback_respects_floor(self):
        cfg = dict(self.cfg, reserve_trade_balance_pass_through=0.05)
        state = cmc.initial_state(cfg)
        before_usa = state["fx_reserves"]["USA"]
        cmc.end_turn(state, {}, cfg, agent_actions={})
        after_usa = state["fx_reserves"]["USA"]
        self.assertGreaterEqual(after_usa, 0.0)
        self.assertNotEqual(before_usa, after_usa)

    def test_classical_agents_use_policy_rate_and_credibility(self):
        from tradewar.agents import currency_classical

        state = cmc.initial_state(self.cfg)
        state["inflation"]["USA"] = 0.10
        ctx = {
            "actor": "USA",
            "observation": cmc.build_observation(state, self.cfg, "USA"),
            "mask": cmc.build_mask(state, self.cfg, "USA"),
            "personality": {"aggression": 0.4, "deal_seeking": 0.8},
        }
        self.assertEqual(currency_classical.decide("inflation_averse", ctx)[0]["type"], "hike_rate")

        # Low-credibility partner is skipped by band_keeper for accord proposals.
        state["fx_index"]["CHN"] = 0.80
        state["credibility"][cmc._pair_key("USA", "CHN")] = 0.20
        ctx["observation"] = cmc.build_observation(state, self.cfg, "USA")
        ctx["mask"] = cmc.build_mask(state, self.cfg, "USA")
        act = currency_classical.decide("band_keeper", ctx)[0]
        self.assertNotEqual(act.get("type"), "propose_accord")

    def test_currency_league_runs_and_conserves_elo(self):
        from tradewar.training.currency_league import ELO_START, default_members, run_league

        members = default_members(include_learned=False)
        report = run_league(self.cfg, members=members, seeds=(0,), turns=6)
        self.assertEqual(len(report["ranking"]), len(members))
        total_elo = sum(report["ratings"].values())
        self.assertAlmostEqual(total_elo, ELO_START * len(members), places=6)

    def test_learned_checkpoint_rejects_wrong_setting(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "bad.npz"
            ckpt.write_bytes(b"")
            ckpt.with_suffix(".card.json").write_text(json.dumps({"setting": "trade_war"}))
            with self.assertRaises(ValueError):
                cmc._load_currency_checkpoint(str(ckpt))

    def test_clear_queue_removes_only_actors_pending_actions(self):
        state = cmc.initial_state(self.cfg)
        state = cmc.handle(state, {"type": "devalue", "actor": "USA", "tier": "high"}, self.cfg)
        state = cmc.handle(state, {"type": "devalue", "actor": "CHN", "tier": "low"}, self.cfg)
        state = cmc.handle(state, {"type": "clear_queue", "actor": "USA"}, self.cfg)
        self.assertEqual([a["actor"] for a in state["pending_actions"]], ["CHN"])

    def test_degenerate_audit_runs(self):
        report = run_degenerate_audit(self.cfg, turns=10, seed=1)
        self.assertEqual(len(report["results"]), 3)


@unittest.skipUnless(jax is not None, "JAX not installed")
class TestCurrencyJaxEnv(unittest.TestCase):
    def test_jax_matches_python_baseline_and_deval(self):
        from tradewar.envs.currency_jax_env import make_env

        cfg = cmc.load_config()
        cfg["shocks"] = dict(cfg.get("shocks") or {}, enabled=False)
        env = make_env(cfg, episode_length=20)
        fx_vec = np.ones(8)
        fx_vec[1] = 0.85  # CHN devalues
        fx_dict = {cid: float(fx_vec[i]) for i, cid in enumerate(env.actor_ids)}
        got = env.compute_outcomes(fx_vec)
        want = cmc.compute_outcomes(fx_dict, cfg)
        self.assertAlmostEqual(float(got["world_trade_index"]), want["world_trade_index"], places=8)
        for i, cid in enumerate(env.actor_ids):
            self.assertAlmostEqual(
                float(got["welfare_change"][i]),
                want["countries"][cid]["welfare_change"],
                places=6,
            )


if __name__ == "__main__":
    unittest.main()
