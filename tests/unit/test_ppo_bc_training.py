"""M4 smoke tests: GAE arithmetic, tiny BC run, tiny PPO run."""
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


@unittest.skipUnless(jax is not None, "JAX not installed")
class TestGaE(unittest.TestCase):
    def test_gae_by_hand(self):
        from tradewar.training.ppo import compute_gae

        rewards = np.array([[[1.0]], [[1.0]], [[1.0]]])  # (T,E,N)
        values = np.zeros_like(rewards)
        adv, ret = compute_gae(rewards, values, gamma=0.5, gae_lambda=1.0)
        # lambda=1: A_t = sum_{k>=t} gamma^(k-t) r_k
        np.testing.assert_allclose(adv[:, 0, 0], [1.75, 1.5, 1.0])
        np.testing.assert_allclose(ret[:, 0, 0], [1.75, 1.5, 1.0])


@unittest.skipUnless(jax is not None, "JAX not installed")
class TestTinyTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tradewar.engine import multi_country
        from tradewar.envs.jax_env import make_env

        cls.cfg = multi_country.load_config()
        cls.env = make_env(cls.cfg, episode_length=5)

    def test_bc_tiny_run(self):
        from tradewar.training.behavior_cloning import generate_dataset, train_bc, imitation_accuracy

        dataset = generate_dataset(self.env, self.cfg, episodes=2, turns=5, seed=11)
        self.assertGreater(dataset["features"].shape[0], 0)
        cfg = {"seed": 5, "learning_rate": 0.001, "batch_size": 64, "steps": 20, "hidden_width": 32, "value_coef": 0.1}
        params, history = train_bc(self.env, dataset, cfg)
        self.assertTrue(all(np.isfinite(h["loss"]) for h in history))
        acc = imitation_accuracy(self.env, params, dataset)
        self.assertGreaterEqual(acc, 0.0)
        self.assertLessEqual(acc, 1.0)

    def test_ppo_tiny_run(self):
        from tradewar.training.ppo import train_ppo

        cfg = {
            "seed": 6, "learning_rate": 0.0003, "discount": 0.99, "gae_lambda": 0.95,
            "clip_range": 0.2, "entropy_coef": 0.01, "entropy_coef_final": 0.002,
            "value_coef": 0.5, "ppo_epochs": 2, "minibatch_size": 256,
            "max_grad_norm": 0.5, "num_envs": 8, "rollout_length": 5,
            "iterations": 2, "hidden_width": 32,
        }
        params, history = train_ppo(self.env, cfg, log=None)
        self.assertEqual(len(history), 2)
        self.assertTrue(all(np.isfinite(h["mean_reward"]) for h in history))
        flat = np.concatenate([np.asarray(v).ravel() for v in params.values()])
        self.assertTrue(np.all(np.isfinite(flat)))


if __name__ == "__main__":
    unittest.main()
