"""M3 throughput smoke test.

The milestone gate (>=100,000 warm country-steps/sec at 256 envs,
docs/parameters.md section 4.2) is checked by
`uv run python -m tradewar.envs.benchmark`; this test only guards
against order-of-magnitude regressions in CI, where absolute timing
is runner-dependent, so its floor is deliberately far below the gate.
"""
import sys
import time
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


@unittest.skipUnless(jax is not None, "JAX not installed")
class TestJaxThroughput(unittest.TestCase):
    def test_batched_step_throughput_smoke(self):
        from tradewar.envs.jax_env import JaxTradeWarEnv

        env = JaxTradeWarEnv(multi_country.load_config(), episode_length=20)
        num_envs = 32
        keys = jax.random.split(jax.random.PRNGKey(13), num_envs)
        states = env.batched_reset(keys)
        acts = np.tile(env.zero_actions()[None], (num_envs, 1, 1, 1))
        step = env.batched_step_jit()
        for _ in range(3):  # warmup / JIT compile
            states, _o, _r, _d, _i = step(states, acts)
            states.tariffs.block_until_ready()
        steps = 20
        start = time.perf_counter()
        for _ in range(steps):
            states, _o, _r, _d, _i = step(states, acts)
            states.tariffs.block_until_ready()
        elapsed = time.perf_counter() - start
        rate = steps * num_envs * env.num_actors / elapsed
        self.assertGreater(rate, 20_000.0, f"only {rate:.0f} country-steps/sec")


if __name__ == "__main__":
    unittest.main()
