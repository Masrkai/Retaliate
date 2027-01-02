"""Schema v3 mechanics (M9): blocs, export controls, retaliate/remedy,
capacity-limited diversion with transshipment (Mechanics 5.12-5.15)."""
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


def _join(state, cfg, actor, bloc):
    _end(state, cfg, {actor: [{"type": "join_bloc", "partner": bloc}]})


class TestBlocs(unittest.TestCase):
    def test_join_clamps_intra_bloc_tariffs(self):
        cfg = _cfg()
        state = multi_country.initial_state(cfg)
        _end(state, cfg, {
            "USA": [{"type": "join_bloc", "partner": "americas"}],
            "CAN": [{"type": "join_bloc", "partner": "americas"}],
        })
        self.assertEqual(state["membership"]["USA"], "americas")
        self.assertEqual(state["membership"]["CAN"], "americas")
        # Intra-bloc raise clamps to the 0.0 internal rate: no change.
        _end(state, cfg, {"USA": [{"type": "raise_tariff", "partner": "CAN", "sector": "steel_metals", "tier": "high"}]})
        self.assertEqual(state["tariffs"]["USA"]["CAN"]["steel_metals"], 0.0)
        # Mask: member cannot join another bloc; eligible MEX can join.
        mask_usa = multi_country.build_mask(state, cfg, "USA")
        self.assertFalse(mask_usa["join_bloc"]["pacific"])
        self.assertFalse(mask_usa["raise"]["CAN"]["steel_metals"]["low"])
        mask_mex = multi_country.build_mask(state, cfg, "MEX")
        self.assertTrue(mask_mex["join_bloc"]["americas"])
        self.assertFalse(mask_mex["join_bloc"]["pacific"])  # not eligible

    def test_leave_cooldown(self):
        cfg = _cfg()
        state = multi_country.initial_state(cfg)
        _join(state, cfg, "USA", "americas")
        _end(state, cfg, {"USA": [{"type": "leave_bloc"}]})
        self.assertIsNone(state["membership"]["USA"])
        # Cooldown: join masked until turn > leave_turn + 4.
        for expected in (False, False, False, False, True):
            mask = multi_country.build_mask(state, cfg, "USA")
            self.assertEqual(mask["join_bloc"]["americas"], expected, f"turn {state['turn']}")
            _end(state, cfg)


class TestExportControls(unittest.TestCase):
    def test_embargo_zeroes_flow_and_revenue(self):
        cfg = _cfg()
        tariffs = multi_country.initial_tariffs(cfg)
        flows = multi_country.baseline_flows(cfg)
        base = flows["USA"]["CHN"]["electronics"]
        self.assertGreater(base, 0)
        out = multi_country.compute_outcomes(
            tariffs, cfg,
            export_restrictions={"CHN": {"USA": {"electronics": 1.0}}},
        )
        self.assertEqual(out["trade_flows"]["USA"]["CHN"]["electronics"], 0.0)
        chn = out["countries"]["CHN"]
        self.assertAlmostEqual(chn["export_restricted_volume"], base, places=6)

    def test_impose_and_lift_actions(self):
        cfg = _cfg()
        state = multi_country.initial_state(cfg)
        _end(state, cfg, {"USA": [{"type": "impose_export_control", "partner": "CHN", "sector": "electronics", "tier": "medium"}]})
        self.assertAlmostEqual(state["export_restrictions"]["USA"]["CHN"]["electronics"], 0.5)
        _end(state, cfg, {"USA": [{"type": "lift_export_control", "partner": "CHN", "sector": "electronics", "tier": "low"}]})
        self.assertAlmostEqual(state["export_restrictions"]["USA"]["CHN"]["electronics"], 0.25)
        # Mask reflects remaining room in both directions.
        mask = multi_country.build_mask(state, cfg, "USA")
        self.assertTrue(mask["export_impose"]["CHN"]["electronics"]["low"])
        self.assertTrue(mask["export_lift"]["CHN"]["electronics"]["low"])


class TestRetaliateAndRemedy(unittest.TestCase):
    def test_retaliate_mirror(self):
        cfg = _cfg()
        state = multi_country.initial_state(cfg)
        # Masked with no incoming raises.
        _end(state, cfg, {"USA": [{"type": "retaliate", "partner": "CHN", "sector": "mirror", "tier": "medium"}]})
        self.assertEqual(state["tariffs"]["USA"]["CHN"]["electronics"], 0.0)
        # CHN raises two sectors; USA mirrors next turn in one slot.
        _end(state, cfg, {"CHN": [
            {"type": "raise_tariff", "partner": "USA", "sector": "electronics", "tier": "medium"},
            {"type": "raise_tariff", "partner": "USA", "sector": "energy", "tier": "medium"},
        ]})
        self.assertEqual(state["incoming_raises"]["CHN"]["USA"]["electronics"], 0.15)
        mask = multi_country.build_mask(state, cfg, "USA")
        self.assertTrue(mask["retaliate"]["CHN"]["mirror"])
        _end(state, cfg, {"USA": [{"type": "retaliate", "partner": "CHN", "sector": "mirror", "tier": "medium"}]})
        self.assertAlmostEqual(state["tariffs"]["USA"]["CHN"]["electronics"], 0.15)
        self.assertAlmostEqual(state["tariffs"]["USA"]["CHN"]["energy"], 0.15)
        self.assertEqual(state["tariffs"]["USA"]["CHN"]["agri_food"], 0.0)

    def test_remedy_unlock_and_expiry(self):
        cfg = _cfg()
        state = multi_country.initial_state(cfg)
        _end(state, cfg, {"USA": [{"type": "file_dispute", "partner": "CHN", "sector": "steel_metals", "tier": "low"}]})
        # Too early: delay is 3 turns.
        _end(state, cfg, {"USA": [{"type": "apply_remedy", "partner": "CHN", "sector": "steel_metals", "tier": "medium"}]})
        self.assertEqual(state.get("remedies"), {})
        _end(state, cfg)  # turn 3 completes
        _end(state, cfg)  # turn 4 completes; filing age check at turn 4 action time
        mask = multi_country.build_mask(state, cfg, "USA")
        # At turn 5 the filing is 4 turns old; pressure decayed to 0.0625?
        # Pressure after filings: t1 .5, t2 .25, t3 .125, t4 .0625 < 0.1.
        # So unlock requires the pressure from a fresh filing too - file again.
        _end(state, cfg, {"USA": [{"type": "file_dispute", "partner": "CHN", "sector": "steel_metals", "tier": "low"}]})
        mask = multi_country.build_mask(state, cfg, "USA")
        self.assertTrue(mask["remedy"]["CHN"]["steel_metals"]["medium"])
        _end(state, cfg, {"USA": [{"type": "apply_remedy", "partner": "CHN", "sector": "steel_metals", "tier": "medium"}]})
        self.assertIn("steel_metals", state["remedies"]["USA"]["CHN"])
        # Duty is live in outcomes for 4 turns, then reverts.
        self.assertGreater(state["outcomes"]["countries"]["USA"]["tariff_revenue"], 0.0)
        for _ in range(4):
            _end(state, cfg)
        self.assertEqual(state.get("remedies"), {})


class TestCapacity(unittest.TestCase):
    def test_waterfill_caps_and_conservation(self):
        placed, remaining = multi_country._waterfill(
            100.0, {"a": 40.0, "b": 60.0}, {"a": 10.0, "b": 1000.0}
        )
        self.assertAlmostEqual(placed["a"], 10.0)
        self.assertAlmostEqual(sum(placed.values()) + remaining, 100.0)

    def test_capacity_bounds_diversion_and_unmet(self):
        cfg = _cfg()
        cfg["capacity"] = {"headroom_fraction": 0.2}
        tariffs = multi_country.initial_tariffs(cfg)
        tariffs["USA"]["CHN"]["electronics"] = 1.0
        legacy_cfg = _cfg()
        legacy_cfg.pop("capacity", None)
        legacy_cfg.pop("transshipment", None)
        out_cap = multi_country.compute_outcomes(tariffs, cfg)
        out_leg = multi_country.compute_outcomes(tariffs, legacy_cfg)
        usa = out_cap["countries"]["USA"]
        self.assertGreaterEqual(usa["unmet_demand"], 0.0)
        self.assertGreaterEqual(usa["transshipped_volume"], 0.0)
        self.assertGreaterEqual(usa["seized_volume"], 0.0)
        self.assertLessEqual(
            out_cap["world_trade_index"], out_leg["world_trade_index"] + 1e-9
        )


@unittest.skipIf(jax is None, "JAX not available")
class TestJaxEquivalenceV3(unittest.TestCase):
    def _env_and_cfg(self):
        from tradewar.envs.jax_env import make_env

        cfg = _cfg()
        env = make_env(cfg=cfg, episode_length=20)
        return env, cfg

    def test_bloc_export_retaliate_sequence_matches_oracle(self):
        env, cfg = self._env_and_cfg()
        jax_state = env.reset(jax.random.PRNGKey(3))
        oracle_state = multi_country.initial_state(cfg)
        turns = [
            {"USA": [{"type": "join_bloc", "partner": "americas"}],
             "CAN": [{"type": "join_bloc", "partner": "americas"}]},
            {"CHN": [{"type": "raise_tariff", "partner": "USA", "sector": "electronics", "tier": "medium"}],
             "USA": [{"type": "impose_export_control", "partner": "CHN", "sector": "electronics", "tier": "medium"}]},
            {"USA": [{"type": "retaliate", "partner": "CHN", "sector": "mirror", "tier": "medium"},
                     {"type": "raise_tariff", "partner": "CAN", "sector": "steel_metals", "tier": "high"}]},
        ]
        for actions in turns:
            jax_state, _obs, _rew, _done, _info = env.step(
                jax_state, env.actions_from_dicts(actions)
            )
            _end(oracle_state, cfg, actions)
        oracle_tariffs = np.zeros((8, 8, 5))
        for ai, a in enumerate(env.actor_ids):
            for bi, b in enumerate(env.actor_ids):
                for si, s in enumerate(env.sector_ids):
                    oracle_tariffs[ai, bi, si] = float(oracle_state["tariffs"][a][b][s])
        self.assertTrue(np.allclose(np.asarray(jax_state.tariffs), oracle_tariffs, atol=1e-9))
        self.assertEqual(int(jax_state.bloc_id[env.actor_ids.index("USA")]), 0)
        self.assertAlmostEqual(float(jax_state.export_restrict[0, 1, env.sector_ids.index("electronics")]), 0.5)

    def test_capacity_outcomes_match_oracle(self):
        from tradewar.envs.jax_env import make_env

        cfg = _cfg()
        cfg["capacity"] = {"headroom_fraction": 0.5}
        env = make_env(cfg=cfg, episode_length=20)
        tariffs = multi_country.initial_tariffs(cfg)
        tariffs["USA"]["CHN"]["electronics"] = 1.0
        tariffs["USA"]["CHN"]["energy"] = 0.5
        restrictions = {"CHN": {"USA": {"electronics": 0.5}}}
        membership = {a: None for a in env.actor_ids}
        membership["USA"] = "americas"
        membership["CAN"] = "americas"
        oracle = multi_country.compute_outcomes(
            tariffs, cfg, export_restrictions=restrictions, membership=membership
        )
        restrict_arr = np.zeros((8, 8, 5))
        restrict_arr[env.actor_ids.index("CHN"), env.actor_ids.index("USA"),
                     env.sector_ids.index("electronics")] = 0.5
        bloc_arr = np.full((8,), -1, dtype=np.int32)
        bloc_arr[env.actor_ids.index("USA")] = 0
        bloc_arr[env.actor_ids.index("CAN")] = 0
        tarr = np.asarray([[ [tariffs[a][b][s] for s in env.sector_ids]
                             for b in env.actor_ids] for a in env.actor_ids])
        got = env.compute_outcomes(
            tarr, export_restrict=restrict_arr, bloc_id=bloc_arr
        )
        self.assertAlmostEqual(float(got["world_trade_index"]), oracle["world_trade_index"], places=6)
        for idx, actor in enumerate(env.actor_ids):
            self.assertAlmostEqual(
                float(got["welfare_change"][idx]),
                oracle["countries"][actor]["welfare_change"], places=4,
            )
            self.assertAlmostEqual(
                float(got["unmet_demand"][idx]),
                oracle["countries"][actor]["unmet_demand"], places=4,
            )


if __name__ == "__main__":
    unittest.main()
