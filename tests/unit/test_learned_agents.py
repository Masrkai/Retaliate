"""M4 contract tests for the learned policy and its M2 adapter."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

try:
    import jax
    import numpy as np
except ImportError:  # pragma: no cover - JAX is a declared dependency
    jax = None
    np = None


@unittest.skipUnless(jax is not None, "JAX not installed")
class TestLearnedPolicy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tradewar.envs.jax_env import make_env
        from tradewar.training.policy import (
            build_features,
            feature_dim,
            init_params,
            personalities_to_array,
        )
        from tradewar.training.ppo import default_personalities

        cls.env = make_env(episode_length=5)
        cls.pers = default_personalities(cls.env)
        state = cls.env.reset(jax.random.PRNGKey(3))
        x = build_features(cls.env, cls.env.observation(state), cls.pers)
        assert int(x.shape[-1]) == feature_dim(cls.env)
        cls.params = init_params(
            jax.random.PRNGKey(4), int(x.shape[-1]), cls.env.num_actors,
            cls.env.num_sectors, cls.env.action_budget, hidden=32,
            num_kinds=cls.env.num_kinds,
        )
        cls.state = state

    def _check_legal(self, acts, mask):
        acts = np.asarray(acts)
        mask = np.asarray(mask)
        lead = acts.shape[:-2]
        flat_acts = acts.reshape(-1, 4)
        flat_mask = np.broadcast_to(mask, lead + mask.shape[-4:]).reshape(-1, *mask.shape[-4:])
        for row, a in enumerate(flat_acts):
            kind, partner, sector, tier = (int(v) for v in a)
            self.assertIn(kind, range(self.env.num_kinds + 1))
            if kind == 0:
                continue
            actor = row // acts.shape[-2]
            if kind in (7, 9):  # subsidize / leave_bloc: self partner convention
                self.assertEqual(actor, partner)
            elif kind == 8:  # join_bloc: partner axis is the bloc index
                self.assertLess(partner, self.env.num_blocs)
            else:
                self.assertNotEqual(actor, partner)
            self.assertTrue(
                bool(flat_mask[actor, kind - 1, partner, sector, tier]),
                f"illegal action {a} for actor idx {actor}",
            )

    def test_sample_and_greedy_respect_mask(self):
        from tradewar.training.policy import build_features, greedy_actions, sample_actions

        env = self.env
        x = build_features(env, env.observation(self.state), self.pers)
        mask = env.build_mask(self.state)["mask"]
        for seed in range(5):
            acts = sample_actions(
                self.params, x, mask, env.num_actors, env.num_sectors,
                env.action_budget, jax.random.PRNGKey(seed),
            )
            self._check_legal(acts, mask)
        greedy = greedy_actions(
            self.params, x, mask, env.num_actors, env.num_sectors, env.action_budget
        )
        self._check_legal(greedy, mask)

    def test_determinism_and_batch_invariance(self):
        from tradewar.training.policy import build_features, greedy_actions

        env = self.env
        states = env.batched_reset(jax.random.split(jax.random.PRNGKey(9), 3))
        obs = jax.vmap(lambda st: env.observation(st))(states)
        masks = jax.vmap(lambda st: env.build_mask(st)["mask"])(states)
        xs = jax.vmap(lambda o: build_features(env, o, self.pers))(obs)
        fn = jax.jit(
            lambda p, x, m: greedy_actions(p, x, m, env.num_actors, env.num_sectors, env.action_budget)
        )
        first = np.asarray(fn(self.params, xs, masks))
        second = np.asarray(fn(self.params, xs, masks))
        np.testing.assert_array_equal(first, second)
        single = np.asarray(fn(self.params, xs[0], masks[0]))
        np.testing.assert_array_equal(first[0], single)

    def test_log_prob_and_entropy_finite(self):
        from tradewar.training.policy import build_features, entropy, log_prob, sample_actions

        env = self.env
        x = build_features(env, env.observation(self.state), self.pers)
        mask = env.build_mask(self.state)["mask"]
        acts = sample_actions(
            self.params, x, mask, env.num_actors, env.num_sectors,
            env.action_budget, jax.random.PRNGKey(1),
        )
        lp = log_prob(self.params, x, mask, acts, env.num_actors, env.num_sectors, env.action_budget)
        ent = entropy(self.params, x, mask, env.num_actors, env.num_sectors, env.action_budget)
        self.assertTrue(np.all(np.isfinite(np.asarray(lp))))
        self.assertTrue(np.all(np.asarray(ent) > 0))

    def test_weighted_reward_matches_components(self):
        from tradewar.envs.jax_env import make_env

        weights = {"welfare": 1.0, "approval": 1.0, "sector_protection": 0.25,
                   "world_trade_collapse": 1.0, "reputation": 1.0}
        env = make_env(episode_length=5, reward_weights=weights)
        tariffs = np.zeros((env.num_actors, env.num_actors, env.num_sectors))
        tariffs[0, 1, 2] = 0.25
        out = env.compute_outcomes(jax.numpy.asarray(tariffs))
        w = np.asarray(env.reward_weights)
        np.testing.assert_allclose(np.asarray(out["reward"]), np.asarray(out["reward_components"]) @ w)
        np.testing.assert_allclose(
            np.asarray(out["reward_equal_weight"]), np.asarray(out["reward_components"]).sum(axis=-1)
        )

    def test_checkpoint_schema_mismatch_fails_loudly(self):
        from tradewar.training.policy import load_checkpoint, save_checkpoint

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ckpt.npz"
            save_checkpoint(path, self.params, {"schema_version": 999})
            with self.assertRaises(ValueError):
                load_checkpoint(path, expected_schema_version=1)
            loaded = load_checkpoint(path, expected_schema_version=999)
            self.assertEqual(set(loaded), set(self.params))

    def test_adapter_actions_are_legal_dicts(self):
        from tradewar.agents import learned as learned_core
        from tradewar.agents.registry import build_composition, load_roster
        from tradewar.agents.schemas import validate_action
        from tradewar.engine import multi_country
        from tradewar.game.controller import build_contexts

        env = self.env
        cfg = multi_country.load_config()
        composition = build_composition(env.actor_ids, load_roster())
        for actor in composition:
            composition[actor]["core"] = "learned"
        state = multi_country.initial_state(cfg)
        state["tariffs"]["USA"]["CHN"]["steel_metals"] = 0.4
        contexts = build_contexts(state, cfg, composition)
        learned_core.set_policy(self.params, env)
        try:
            out = learned_core.learned(contexts, {})
        finally:
            learned_core.clear_policy()
        self.assertEqual(set(out), set(env.actor_ids))
        for ctx in contexts:
            actor = ctx["actor"]
            self.assertLessEqual(len(out[actor]), env.action_budget)
            for action in out[actor]:
                validate_action(action, actor, ctx["observation"]["actors"], ctx["observation"]["sectors"])
                if action["type"] == "do_nothing":
                    continue
                kind_keys = {
                    "raise_tariff": "raise",
                    "cut_tariff": "cut",
                    "propose_deal": "propose_deal",
                    "accept_deal": "accept_deal",
                    "grant_exemption": "exemption",
                    "file_dispute": "dispute",
                }
                if action["type"] == "subsidize":
                    self.assertTrue(
                        ctx["mask"]["subsidize"][action["sector"]][action["tier"]],
                        f"{actor} illegal {action}",
                    )
                elif action["type"] == "join_bloc":
                    self.assertTrue(
                        ctx["mask"]["join_bloc"][action["partner"]],
                        f"{actor} illegal {action}",
                    )
                elif action["type"] == "leave_bloc":
                    self.assertTrue(ctx["mask"]["leave_bloc"], f"{actor} illegal {action}")
                elif action["type"] == "retaliate":
                    entry = ctx["mask"]["retaliate"][action["partner"]]
                    if action["sector"] in ("mirror", "broad"):
                        ok = entry[action["sector"]]
                    else:
                        ok = entry["sector_matched"][action["sector"]]
                    self.assertTrue(ok, f"{actor} illegal {action}")
                elif action["type"] in ("impose_export_control", "lift_export_control", "apply_remedy"):
                    v3_keys = {
                        "impose_export_control": "export_impose",
                        "lift_export_control": "export_lift",
                        "apply_remedy": "remedy",
                    }
                    self.assertTrue(
                        ctx["mask"][v3_keys[action["type"]]][action["partner"]][action["sector"]][action["tier"]],
                        f"{actor} illegal {action}",
                    )
                else:
                    self.assertTrue(
                        ctx["mask"][kind_keys[action["type"]]][action["partner"]][action["sector"]][action["tier"]],
                        f"{actor} illegal {action}",
                    )


if __name__ == "__main__":
    unittest.main()
