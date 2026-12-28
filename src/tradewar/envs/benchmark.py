"""M3 throughput benchmark: warm country-steps/sec for the JAX env.

Runs full episodes (zero actions) for a batch of parallel envs under
one jitted vmap/scan rollout, after warmup calls that pay JIT compile.
Floor: docs/parameters.md section 4.2 (M3: at least 100,000
country-steps/sec warm, 256 envs x 8 actors, laptop CPU).

Run: uv run python -m tradewar.envs.benchmark [--num-envs N]
     [--repeats R] [--min-country-steps-per-sec F]
Exit code 0 when the measured rate meets the floor, else 1.
"""
import argparse
import time

import jax
import numpy as np

from tradewar.engine import multi_country
from tradewar.envs.jax_env import load_env_config, make_env

DEFAULT_MIN_COUNTRY_STEPS_PER_SEC = 100_000.0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--repeats", type=int, default=20,
                        help="timed macro-rollouts after warmup")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--min-country-steps-per-sec", type=float,
                        default=DEFAULT_MIN_COUNTRY_STEPS_PER_SEC)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)

    env_cfg = load_env_config()
    num_envs = int(args.num_envs or env_cfg["num_envs"])
    seed = int(env_cfg["seed"] if args.seed is None else args.seed)
    env = make_env(multi_country.load_config(),
                   episode_length=int(env_cfg["episode_length"]))

    batched_reset = env.batched_reset_jit()
    batched_step = env.batched_step_jit()
    zero_seq = np.zeros(
        (env.episode_length, num_envs, env.num_actors, env.action_budget, 4),
        dtype=np.int32,
    )

    def rollout(states):
        def scan_fn(st, act):
            nxt, _obs, reward, _done, _info = batched_step(st, act)
            return nxt, reward
        return jax.lax.scan(scan_fn, states, zero_seq)

    rollout_jit = jax.jit(rollout)

    def macro(key):
        states = batched_reset(jax.random.split(key, num_envs))
        final, rewards = rollout_jit(states)
        return final.tariffs, rewards

    key = jax.random.PRNGKey(seed)
    for _ in range(args.warmup):  # pay JIT compile outside the timing
        key, sub = jax.random.split(key)
        tariffs, rewards = macro(sub)
        tariffs.block_until_ready()
        rewards.block_until_ready()

    start = time.perf_counter()
    for _ in range(args.repeats):
        key, sub = jax.random.split(key)
        tariffs, rewards = macro(sub)
        tariffs.block_until_ready()
        rewards.block_until_ready()
    elapsed = time.perf_counter() - start

    country_steps = args.repeats * env.episode_length * num_envs * env.num_actors
    rate = country_steps / elapsed if elapsed > 0 else 0.0
    print(f"jax={jax.__version__} devices={jax.devices()}")
    print(f"num_envs={num_envs} actors={env.num_actors} "
          f"episode_length={env.episode_length} repeats={args.repeats}")
    print(f"country_steps={country_steps} elapsed_s={elapsed:.3f}")
    print(f"country_steps_per_sec={rate:.1f}")
    print(f"floor={args.min_country_steps_per_sec:.1f} "
          f"result={'PASS' if rate >= args.min_country_steps_per_sec else 'FAIL'}")
    return 0 if rate >= args.min_country_steps_per_sec else 1


if __name__ == "__main__":
    raise SystemExit(main())
