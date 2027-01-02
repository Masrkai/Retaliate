"""M3 JAX env equivalence tests against the M2 oracle engine."""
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


def _tariffs_dict(env, arr):
    return {
        i: {
            j: {
                s: float(arr[env.actor_ids.index(i)][env.actor_ids.index(j)][k])
                for k, s in enumerate(env.sector_ids)
            }
            for j in env.actor_ids
        }
        for i in env.actor_ids
    }


@unittest.skipUnless(jax is not None, "JAX not installed")
class TestJaxEnv(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tradewar.envs.jax_env import JaxTradeWarEnv

        cls.cfg = multi_country.load_config()
        # Shock draw sequences are env-specific (documented in jax_env);
        # equivalence here covers the deterministic mechanics. Forced-shock
        # equivalence lives in test_v2_mechanics.py.
        cls.cfg["shocks"] = dict(cls.cfg.get("shocks") or {}, enabled=False)
        cls.env = JaxTradeWarEnv(cls.cfg, episode_length=20)
        cls.key = jax.random.PRNGKey(7)

    def assert_close(self, got, want, msg=""):
        np.testing.assert_allclose(
            np.asarray(got, dtype=float), np.asarray(want, dtype=float),
            rtol=1e-9, atol=1e-7, err_msg=msg,
        )

    def _check_outcomes(self, tariffs_arr):
        oracle = multi_country.compute_outcomes(
            _tariffs_dict(self.env, tariffs_arr), self.cfg
        )
        got = self.env.compute_outcomes(tariffs_arr)
        self.assert_close(got["world_trade_index"], oracle["world_trade_index"])
        self.assert_close(got["world_trade_volume"], oracle["world_trade_volume"])
        for idx, cid in enumerate(self.env.actor_ids):
            want = oracle["countries"][cid]
            for field in (
                "consumer_loss", "producer_gain", "diverted_producer_gain",
                "imported_input_cost", "export_producer_loss", "tariff_revenue",
                "welfare_change", "welfare_pct_gdp", "approval_signal",
                "employment_signal", "price_pain_fraction", "diverted_volume",
                "domestic_diverted_volume",
            ):
                self.assert_close(got[field][idx], want[field], f"{cid}.{field}")
            self.assert_close(got["reward"][idx], want["reward_equal_weight"], f"{cid}.reward")
            for name, key in (
                ("welfare", "welfare"), ("approval", "approval"),
                ("sector_protection", "sector_protection"),
                ("world_trade_collapse", "world_trade_collapse"),
                ("reputation", "reputation"),
            ):
                self.assert_close(
                    got["reward_components"][idx, {"welfare": 0, "approval": 1, "sector_protection": 2, "world_trade_collapse": 3, "reputation": 4}[name]],
                    want["reward_components"][key], f"{cid}.reward.{name}",
                )
            for k, sector in enumerate(self.env.sector_ids):
                self.assert_close(
                    got["producer_net_sector"][idx, k],
                    want["sectors"][sector]["producer_net"],
                    f"{cid}.{sector}.producer_net",
                )
        # Post flows incl. ROW exporter column.
        want_flows = np.zeros((8, 9, 5))
        for i, importer in enumerate(self.env.actor_ids):
            for j, exporter in enumerate(list(self.env.actor_ids) + ["ROW"]):
                for k, sector in enumerate(self.env.sector_ids):
                    # Self-flows absent from M2 post_flows: zero.
                    want_flows[i, j, k] = oracle["trade_flows"][importer].get(exporter, {}).get(sector, 0.0)
        self.assert_close(got["post_flows"], want_flows, "post_flows")

    def test_compute_outcomes_equivalence(self):
        n, s = self.env.num_actors, self.env.num_sectors
        rng = np.random.default_rng(3)
        random_t = rng.uniform(0.0, 0.8, size=(n, n, s))
        for i in range(n):
            random_t[i, i, :] = 0.0
        cases = {
            "free_trade": np.zeros((n, n, s)),
            "mutual_war": np.zeros((n, n, s)),
            "ceiling_everywhere": np.ones((n, n, s)),
            "random": random_t,
        }
        cases["mutual_war"][0, 1, :] = 0.25
        cases["mutual_war"][1, 0, :] = 0.25
        for i in range(n):
            cases["ceiling_everywhere"][i, i, :] = 0.0
        for name, tariffs in cases.items():
            with self.subTest(case=name):
                self._check_outcomes(tariffs)

    def test_step_equivalence_multiturn(self):
        turns = [
            {
                "USA": [{"type": "raise_tariff", "partner": "CHN", "sector": "steel_metals", "tier": "high"}],
                "CHN": [{"type": "raise_tariff", "partner": "USA", "sector": "steel_metals", "tier": "high"}],
                "EU": [{"type": "raise_tariff", "partner": "CHN", "sector": "electronics", "tier": "medium"}],
                "MEX": [{"type": "do_nothing"}],
            },
            {
                "USA": [
                    {"type": "cut_tariff", "partner": "CHN", "sector": "steel_metals", "tier": "low"},
                    {"type": "raise_tariff", "partner": "EU", "sector": "energy", "tier": "medium"},
                ],
                "JPN": [{"type": "raise_tariff", "partner": "CHN", "sector": "agri_food", "tier": "low"}],
            },
            {
                # Duplicate cell (second USA slot) is skipped by both filters.
                # Lists stay within K=action_budget slots (the env contract;
                # longer M2 lists are truncated in actions_from_dicts).
                "USA": [
                    {"type": "raise_tariff", "partner": "CHN", "sector": "steel_metals", "tier": "medium"},
                    {"type": "raise_tariff", "partner": "CHN", "sector": "steel_metals", "tier": "high"},
                    {"type": "raise_tariff", "partner": "EU", "sector": "energy", "tier": "low"},
                    {"type": "raise_tariff", "partner": "JPN", "sector": "services", "tier": "low"},
                ],
            },
            {},
        ]
        jax_state = self.env.reset(self.key)
        oracle_state = multi_country.initial_state(self.cfg)
        for turn, actions in enumerate(turns, start=1):
            with self.subTest(turn=turn):
                jax_state, _obs, reward, _done, _info = self.env.step(
                    jax_state, self.env.actions_from_dicts(actions)
                )
                multi_country.end_turn(
                    oracle_state, {}, self.cfg, agent_actions=actions
                )
                want_tariffs = np.array(
                    [
                        [
                            [oracle_state["tariffs"][i][j][s] for s in self.env.sector_ids]
                            for j in self.env.actor_ids
                        ]
                        for i in self.env.actor_ids
                    ]
                )
                self.assert_close(jax_state.tariffs, want_tariffs, "tariffs")
                for idx, cid in enumerate(self.env.actor_ids):
                    self.assert_close(jax_state.approval[idx], oracle_state["approval"][cid], f"{cid}.approval")
                    self.assert_close(jax_state.capital[idx], oracle_state["political_capital"][cid], f"{cid}.capital")
                    self.assert_close(jax_state.reserves[idx], oracle_state["reserves"][cid], f"{cid}.reserves")
                    self.assert_close(
                        reward[idx],
                        oracle_state["outcomes"]["countries"][cid]["reward_equal_weight"],
                        f"{cid}.reward",
                    )

    def test_step_insufficient_capital_skips(self):
        actions = {"USA": [{"type": "raise_tariff", "partner": "CHN", "sector": "energy", "tier": "low"}]}
        jax_state = self.env.reset(self.key)._replace(
            capital=self.env.reset(self.key).capital.at[0].set(4.0)
        )
        jax_state, _o, _r, _d, info = self.env.step(
            jax_state, self.env.actions_from_dicts(actions)
        )
        oracle_state = multi_country.initial_state(self.cfg)
        oracle_state["political_capital"]["USA"] = 4.0
        multi_country.end_turn(oracle_state, {}, self.cfg, agent_actions=actions)
        self.assertEqual(float(info["spent"][0]), 0.0)
        self.assertEqual(float(jax_state.tariffs[0, 1, 1]), 0.0)
        self.assert_close(jax_state.capital[0], oracle_state["political_capital"]["USA"])

    def test_duplicate_and_self_slots_skipped(self):
        # Slot array built directly: dup cell, self-partner, then a legal cell.
        acts = self.env.zero_actions()
        acts[0, 0] = (1, 1, 0, 0)  # USA raise CHN agri low
        acts[0, 1] = (1, 1, 0, 2)  # duplicate cell, skipped
        acts[0, 2] = (1, 0, 0, 0)  # self partner, skipped
        acts[0, 3] = (1, 2, 1, 0)  # USA raise EU energy low
        state = self.env.reset(self.key)
        nxt, _o, _r, _d, info = self.env.step(state, acts)
        self.assert_close(float(info["spent"][0]), 10.0)
        self.assert_close(nxt.tariffs[0, 1, 0], 0.05)
        self.assert_close(nxt.tariffs[0, 2, 1], 0.05)
        self.assertEqual(float(nxt.tariffs[0, 0, 0]), 0.0)

    def test_mask_matches_oracle(self):
        # Non-trivial tariffs/capital state in both engines.
        jax_state = self.env.reset(self.key)
        tariffs = np.asarray(jax_state.tariffs).copy()
        tariffs[0, 1, 0] = 0.2
        tariffs[0, 2, 1] = 1.0  # ceiling: raise forbidden, cut allowed
        capital = np.asarray(jax_state.capital).copy()
        capital[0] = 12.0  # low+medium affordable, high not
        capital[1] = 4.0   # nothing affordable
        jax_state = jax_state._replace(
            tariffs=tariffs, capital=capital
        )
        oracle_state = multi_country.initial_state(self.cfg)
        for i, a in enumerate(self.env.actor_ids):
            oracle_state["political_capital"][a] = float(capital[i])
            for j, p in enumerate(self.env.actor_ids):
                oracle_state["tariffs"][a][p] = {
                    s: float(tariffs[i, j, k])
                    for k, s in enumerate(self.env.sector_ids)
                }
        got = np.asarray(self.env.build_mask(jax_state)["mask"])
        self.assertEqual(got.shape, (8, self.env.num_kinds, 8, 5, 3))
        for i, actor in enumerate(self.env.actor_ids):
            want = multi_country.build_mask(oracle_state, self.cfg, actor)
            self.assertTrue(want["do_nothing"])
            for j, partner in enumerate(self.env.actor_ids):
                if partner == actor:
                    self.assertFalse(got[i, :6, j].any())
                    continue
                for k, sector in enumerate(self.env.sector_ids):
                    for t_idx, tier in enumerate(("low", "medium", "high")):
                        self.assertEqual(
                            bool(got[i, 0, j, k, t_idx]),
                            want["raise"][partner][sector][tier],
                            f"{actor} raise {partner} {sector} {tier}",
                        )
                        self.assertEqual(
                            bool(got[i, 1, j, k, t_idx]),
                            want["cut"][partner][sector][tier],
                            f"{actor} cut {partner} {sector} {tier}",
                        )
                        for kind_idx, key in (
                            (2, "propose_deal"),
                            (3, "accept_deal"),
                            (4, "exemption"),
                            (5, "dispute"),
                        ):
                            self.assertEqual(
                                bool(got[i, kind_idx, j, k, t_idx]),
                                want[key][partner][sector][tier],
                                f"{actor} {key} {partner} {sector} {tier}",
                            )
                for k, sector in enumerate(self.env.sector_ids):
                    for t_idx, tier in enumerate(("low", "medium", "high")):
                        self.assertEqual(
                            bool(got[i, 6, i, k, t_idx]),
                            want["subsidize"][sector][tier],
                            f"{actor} subsidize {sector} {tier}",
                        )

    def test_shapes_done_and_zero_episode(self):
        from tradewar.envs.jax_env import JaxTradeWarEnv

        env = JaxTradeWarEnv(self.cfg, episode_length=3)
        state = env.reset(self.key)
        self.assertEqual(state.tariffs.shape, (8, 8, 5))
        dones = []
        for _ in range(3):
            state, obs, reward, done, _info = env.step(state, env.zero_actions())
            dones.append(bool(done))
        self.assertEqual(dones, [False, False, True])
        self.assertEqual(obs["tariffs"].shape, (8, 8, 5))
        self.assertEqual(obs["actor_stats"].shape, (8, 4))
        self.assertEqual(obs["own_outcome"].shape, (8, 7))
        self.assertEqual(obs["global_stats"].shape, (2,))
        self.assertEqual(reward.shape, (8,))
        self.assert_close(state.tariffs, np.zeros((8, 8, 5)))

    def test_determinism_and_batch_invariance(self):
        keys = jax.random.split(jax.random.PRNGKey(11), 4)
        states = self.env.batched_reset(keys)
        rng = np.random.default_rng(5)
        acts = np.zeros((4, 8, self.env.action_budget, 4), dtype=np.int32)
        acts[:, :, :, 0] = rng.integers(0, 3, size=acts[:, :, :, 0].shape)
        acts[:, :, :, 1] = rng.integers(0, 8, size=acts[:, :, :, 1].shape)
        acts[:, :, :, 2] = rng.integers(0, 5, size=acts[:, :, :, 2].shape)
        acts[:, :, :, 3] = rng.integers(0, 3, size=acts[:, :, :, 3].shape)
        step = self.env.batched_step_jit()
        first = step(states, acts)
        second = step(states, acts)
        np.testing.assert_array_equal(
            np.asarray(first[0].tariffs), np.asarray(second[0].tariffs)
        )
        np.testing.assert_array_equal(
            np.asarray(first[2]), np.asarray(second[2])
        )
        # Batch invariance: env 0 via vmap equals a single step.
        single_state = self.env.reset(keys[0])
        single = self.env.step(single_state, acts[0])
        self.assert_close(first[0].tariffs[0], single[0].tariffs)
        self.assert_close(first[2][0], single[2])

    def test_actions_from_dicts_invalid_become_noop(self):
        acts = self.env.actions_from_dicts(
            {
                "USA": [
                    {"type": "raise_tariff", "partner": "NOWHERE", "sector": "energy", "tier": "low"},
                    {"type": "raise_tariff", "partner": "CHN", "sector": "nope", "tier": "low"},
                    {"type": "explode", "partner": "CHN", "sector": "energy", "tier": "low"},
                    {"type": "raise_tariff", "partner": "CHN", "sector": "energy", "tier": "extreme"},
                ],
                "CHN": [{"type": "cut_tariff", "partner": "USA", "sector": "energy"}],
            }
        )
        self.assertEqual(acts[0].sum(), 0)
        # Missing tier defaults to medium (index 1), matching M2 decode.
        self.assertEqual(tuple(acts[1, 0]), (2, 0, 1, 1))


if __name__ == "__main__":
    unittest.main()
