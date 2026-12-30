"""M4 PPO self-play on the M3 JAX env (hand-rolled pure JAX).

All actors share one policy (parameter sharing). A rollout is one
episode per parallel env (``rollout_length == episode_length``), so
the final step is terminal and GAE needs no truncation bootstrap.
Advantages are computed independently per (env, actor) stream over
the shared-policy actor-steps.
"""
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from tradewar.agents.registry import build_composition, load_roster
from tradewar.agents.registry import with_default_personality
from tradewar.training.policy import (
    adam_init,
    adam_update,
    build_features,
    clip_grads,
    entropy_from_logits,
    init_params,
    log_prob_from_logits,
    personalities_to_array,
    policy_forward,
    sample_from_logits,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PPO_CONFIG = REPO_ROOT / "configs" / "training" / "ppo.json"


def load_ppo_config(path=None):
    with open(path or DEFAULT_PPO_CONFIG) as f:
        return json.load(f)


def default_personalities(env, roster=None):
    roster = roster if roster is not None else load_roster()
    composition = build_composition(env.actor_ids, roster)
    personalities = {
        actor: with_default_personality(comp["personality"], env.sector_ids)
        for actor, comp in composition.items()
    }
    return personalities_to_array(env, personalities)


def compute_gae(rewards, values, gamma, gae_lambda):
    """rewards/values: (T, E, N). Returns advantages, returns (same shape)."""
    rewards = np.asarray(rewards, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    advantages = np.zeros_like(rewards)
    running = np.zeros(rewards.shape[1:])
    for t in reversed(range(rewards.shape[0])):
        next_value = values[t + 1] if t + 1 < rewards.shape[0] else np.zeros_like(values[t])
        delta = rewards[t] + gamma * next_value - values[t]
        running = delta + gamma * gae_lambda * running
        advantages[t] = running
    return advantages, advantages + values


def train_ppo(env, cfg, params=None, key=None, personalities=None, log=print, eval_fn=None, eval_every=0):
    """Run PPO self-play; returns (params, history list of per-iteration dicts).

    If ``eval_fn(params, iteration) -> float`` is given with
    ``eval_every > 0``, it is scored periodically and the best-scoring
    params seen are returned instead of the final ones.
    """
    cfg = dict(cfg)
    key = key if key is not None else jax.random.PRNGKey(int(cfg.get("seed", 0)))
    n, s, k = env.num_actors, env.num_sectors, env.action_budget
    num_envs = int(cfg.get("num_envs", 64))
    rollout = int(cfg.get("rollout_length", env.episode_length))
    if rollout != env.episode_length:
        raise ValueError("rollout_length must equal env episode_length in M4 (terminal bootstrap)")
    iterations = int(cfg.get("iterations", 10))
    gamma = float(cfg.get("discount", 0.99))
    gae_lambda = float(cfg.get("gae_lambda", 0.95))
    clip = float(cfg.get("clip_range", 0.2))
    value_coef = float(cfg.get("value_coef", 0.5))
    ent_start = float(cfg.get("entropy_coef", 0.01))
    ent_final = float(cfg.get("entropy_coef_final", ent_start))
    lr = float(cfg.get("learning_rate", 3e-4))
    epochs = int(cfg.get("ppo_epochs", 4))
    minibatch = int(cfg.get("minibatch_size", 4096))
    max_grad = float(cfg.get("max_grad_norm", 0.5))
    pers = personalities if personalities is not None else default_personalities(env)

    x0 = build_features(env, env.observation(env.reset(jax.random.PRNGKey(0))), pers)
    if params is None:
        params = init_params(key, int(x0.shape[-1]), n, s, k, int(cfg.get("hidden_width", 128)), num_kinds=getattr(env, "num_kinds", 3))
    opt_state = adam_init(params)

    def loss_fn(p, xb, mb, ab, old_lp, adv, ret):
        out = policy_forward(p, xb, n, s, k)  # one forward for all heads
        new_lp = log_prob_from_logits(out, mb, ab)
        ratio = jnp.exp(new_lp - old_lp)
        adv_norm = (adv - jnp.mean(adv)) / (jnp.std(adv) + 1e-8)
        surr1 = ratio * adv_norm
        surr2 = jnp.clip(ratio, 1.0 - clip, 1.0 + clip) * adv_norm
        policy_loss = -jnp.minimum(surr1, surr2)
        value_loss = (out["value"] - ret) ** 2
        ent = entropy_from_logits(out, mb)
        return jnp.mean(policy_loss + value_coef * value_loss), (jnp.mean(policy_loss), jnp.mean(value_loss), jnp.mean(ent))

    def joint_loss(p, xb, mb, ab, old_lp, adv, ret, ent_coef):
        base, aux = loss_fn(p, xb, mb, ab, old_lp, adv, ret)
        return base - ent_coef * aux[2], aux

    @jax.jit
    def update_step_joint(p, opt, xb, mb, ab, old_lp, adv, ret, ent_coef):
        (loss, aux), grads = jax.value_and_grad(joint_loss, has_aux=True)(
            p, xb, mb, ab, old_lp, adv, ret, ent_coef
        )
        grads = clip_grads(grads, max_grad)
        new_p, new_opt = adam_update(p, grads, opt, lr)
        return new_p, new_opt, loss, aux[2]

    @jax.jit
    def rollout_policy(p, x, m, rng_key):
        out = policy_forward(p, x, n, s, k)  # one forward per rollout step
        actions = sample_from_logits(out, m, rng_key)
        lp = log_prob_from_logits(out, m, actions)
        return actions, lp, out["value"]

    step_jit = env.batched_step_jit()
    reset_jit = env.batched_reset_jit()
    history = []
    best_params, best_score = None, None
    rng = np.random.default_rng(int(cfg.get("seed", 0)))
    for it in range(iterations):
        ent_coef = ent_start + (ent_final - ent_start) * (it / max(1, iterations - 1))
        keys = jax.random.split(key, 2)
        rollout_key, key = keys[0], keys[1]
        states = reset_jit(jax.random.split(rollout_key, num_envs))
        obs = jax.vmap(lambda st: env.observation(st))(states)
        xs, ms, acts, lps, vals, rews, comps, worlds = [], [], [], [], [], [], [], []
        for t in range(rollout):
            x = jax.vmap(lambda o: build_features(env, o, pers))(obs)
            m = jax.vmap(lambda st: env.build_mask(st)["mask"])(states)
            step_key, rollout_key = jax.random.split(rollout_key)
            a, lp, v = rollout_policy(params, x, m, step_key)
            states, obs, reward, done, info = step_jit(states, a)
            xs.append(np.asarray(x))
            ms.append(np.asarray(m))
            acts.append(np.asarray(a))
            lps.append(np.asarray(lp))
            vals.append(np.asarray(v))
            rews.append(np.asarray(reward))
            comps.append(np.asarray(info["reward_components"]))
            worlds.append(np.asarray(info["world_trade_index"]))
        rewards = np.stack(rews)  # (T,E,N)
        values = np.stack(vals)
        advantages, returns = compute_gae(rewards, values, gamma, gae_lambda)
        # Flatten (T,E,N) -> actor-steps (T*E*N,)
        x_flat = jnp.asarray(np.stack(xs).reshape(-1, np.stack(xs).shape[-1]))
        m_flat = jnp.asarray(np.stack(ms).reshape(-1, *np.stack(ms).shape[3:]))
        a_flat = jnp.asarray(np.stack(acts).reshape(-1, k, 4))
        lp_flat = jnp.asarray(np.stack(lps).reshape(-1))
        adv_flat = jnp.asarray(advantages.reshape(-1))
        ret_flat = jnp.asarray(returns.reshape(-1))
        total = int(x_flat.shape[0])
        losses = []
        for _epoch in range(epochs):
            perm = rng.permutation(total)
            for start in range(0, total, minibatch):
                idx = perm[start:start + minibatch]
                if len(idx) < 8:
                    continue
                params, opt_state, loss, _ent = update_step_joint(
                    params, opt_state, x_flat[idx], m_flat[idx], a_flat[idx],
                    lp_flat[idx], adv_flat[idx], ret_flat[idx], jnp.asarray(ent_coef),
                )
                losses.append(float(loss))
        comp_mean = np.stack(comps).mean(axis=(0, 1, 2)).tolist()
        entry = {
            "iteration": it,
            "mean_reward": float(rewards.mean()),
            "episode_reward": float(rewards.sum(axis=0).mean()),
            "world_index_last": float(np.asarray(worlds[-1]).mean()) if worlds else None,
            "reward_components": {
                name: float(comp_mean[i])
                for i, name in enumerate(
                    ["welfare", "approval", "sector_protection", "world_trade_collapse", "reputation"]
                )
            },
            "mean_loss": float(np.mean(losses)) if losses else 0.0,
            "entropy_coef": float(ent_coef),
        }
        history.append(entry)
        if eval_fn is not None and eval_every and ((it + 1) % eval_every == 0 or it == iterations - 1):
            score = float(eval_fn(params, it))
            entry["eval_score"] = score
            if best_score is None or score > best_score:
                best_score = score
                best_params = jax.tree_util.tree_map(lambda a: jnp.array(a), params)
            if log is not None:
                log(f"  eval iter {it}: score={score:.4f} best={best_score:.4f}")
        if log is not None:
            log(
                f"iter {it}: reward/step={entry['mean_reward']:.5f} "
                f"episode={entry['episode_reward']:.4f} loss={entry['mean_loss']:.4f} "
                f"welfare={entry['reward_components']['welfare']:.5f}"
            )
    if best_params is not None:
        if log is not None:
            log(f"returning best checkpoint by eval score={best_score:.4f}")
        return best_params, history
    return params, history
