"""M4 evaluation: learned vs classical head-to-head, degenerate baselines.

Head-to-head runs in the M2 oracle through the headless controller:
a focal actor (learned) faces a uniform classical composition, paired
by seed against the same composition with a classical focal actor.
Degenerate baselines (do-nothing, max-tariffs) run in the JAX env
against the same all-same-policy conditions as the learned agent.
"""
import jax
import jax.numpy as jnp
import numpy as np

from tradewar.agents import learned as learned_core
from tradewar.agents.registry import build_composition, load_roster
from tradewar.engine import multi_country
from tradewar.game.controller import make_rngs, run_turn
from tradewar.training.behavior_cloning import weighted_reward
from tradewar.training.policy import build_features, greedy_actions
from tradewar.training.ppo import default_personalities


def _uniform_composition(cfg, core, focal_actor=None, focal_core=None, roster=None):
    roster = roster if roster is not None else load_roster()
    composition = build_composition(multi_country.country_ids(cfg), roster)
    if core is not None:
        for actor in composition:
            composition[actor]["core"] = core
    if focal_actor is not None:
        composition[focal_actor]["core"] = focal_core
    return composition


def _episode_reward(cfg, composition, seed, turns, reward_weights=None):
    state = multi_country.initial_state(cfg)
    rngs = make_rngs(cfg, seed)
    total = {a: 0.0 for a in multi_country.country_ids(cfg)}
    for _ in range(int(turns)):
        state, _actions = run_turn(state, cfg, composition, rngs)
        for cid in multi_country.country_ids(cfg):
            total[cid] += weighted_reward(
                state["outcomes"]["countries"][cid]["reward_components"], reward_weights
            )
    return total, state


def evaluate_vs_classical(cfg, params, env, opponent_core="utility", focal_actor="USA", seeds=(0,), turns=20, reward_weights=None):
    """Paired-seed focal reward: learned focal vs classical focal.

    ``opponent_core=None`` evaluates against the mixed classical roster
    (classical focal = that actor's roster core).
    """
    learned_core.set_policy(params, env)
    roster = load_roster()
    roster_comp = build_composition(multi_country.country_ids(cfg), roster)
    classical_focal = opponent_core if opponent_core is not None else roster_comp[focal_actor]["core"]
    learned_comp = _uniform_composition(cfg, opponent_core, focal_actor, "learned", roster=roster)
    classical_comp = _uniform_composition(cfg, opponent_core, focal_actor, classical_focal, roster=roster)
    learned_scores, classical_scores = [], []
    for seed in seeds:
        learned_total, _ = _episode_reward(cfg, learned_comp, int(seed), turns, reward_weights)
        classical_total, _ = _episode_reward(cfg, classical_comp, int(seed), turns, reward_weights)
        learned_scores.append(learned_total[focal_actor])
        classical_scores.append(classical_total[focal_actor])
    learned_arr = np.asarray(learned_scores)
    classical_arr = np.asarray(classical_scores)
    return {
        "opponent": opponent_core if opponent_core is not None else "roster",
        "focal_actor": focal_actor,
        "seeds": [int(s) for s in seeds],
        "learned_mean": float(learned_arr.mean()) if len(learned_arr) else 0.0,
        "classical_mean": float(classical_arr.mean()) if len(classical_arr) else 0.0,
        "paired_diff_mean": float((learned_arr - classical_arr).mean()) if len(learned_arr) else 0.0,
        "learned_scores": learned_scores,
        "classical_scores": classical_scores,
    }


def evaluate_all_classical(cfg, params, env, cores=("utility", "tit_for_tat", "hawk", "dove", "opportunist"), focal_actor="USA", seeds=(0, 1), turns=20, reward_weights=None):
    rows = [
        evaluate_vs_classical(cfg, params, env, core, focal_actor, seeds, turns, reward_weights)
        for core in cores
    ]
    rows.append(
        evaluate_vs_classical(cfg, params, env, None, focal_actor, seeds, turns, reward_weights)
    )
    return rows


def _max_tariff_actions(mask, num_actors, num_sectors, action_budget):
    """Greedy legal high-tier raises on distinct cells (numpy, batched)."""
    mask = np.asarray(mask)
    envs, _actors = mask.shape[0], mask.shape[1]
    acts = np.zeros((envs, num_actors, action_budget, 4), dtype=np.int32)
    for e in range(envs):
        for i in range(num_actors):
            slot = 0
            for partner in range(num_actors):
                if slot >= action_budget:
                    break
                if partner == i:
                    continue
                for sector in range(num_sectors):
                    if slot >= action_budget:
                        break
                    for tier in (2, 1, 0):
                        if mask[e, i, 0, partner, sector, tier]:
                            acts[e, i, slot] = (1, partner, sector, tier)
                            slot += 1
                            break
    return acts


def rollout_fixed_policy(env, policy, params=None, num_envs=16, seed=0, personalities=None):
    """All-actors-same-policy rollout in the JAX env."""
    pers = personalities if personalities is not None else default_personalities(env)
    key = jax.random.PRNGKey(int(seed))
    states = env.batched_reset_jit()(jax.random.split(key, int(num_envs)))
    step_jit = env.batched_step_jit()
    total_reward = np.zeros((int(num_envs), env.num_actors))
    comp_sum = np.zeros((env.num_actors, 5))
    world_last = []
    greedy = jax.jit(lambda p, x, m: greedy_actions(p, x, m, env.num_actors, env.num_sectors, env.action_budget))
    for _t in range(env.episode_length):
        if policy == "do_nothing":
            acts = jnp.asarray(
                np.zeros((int(num_envs), env.num_actors, env.action_budget, 4), dtype=np.int32)
            )
        elif policy == "max_tariff":
            m = jax.vmap(lambda st: env.build_mask(st)["mask"])(states)
            acts = jnp.asarray(
                _max_tariff_actions(m, env.num_actors, env.num_sectors, env.action_budget)
            )
        elif policy == "learned_greedy":
            if params is None:
                raise ValueError("learned_greedy rollout needs params")
            obs = jax.vmap(lambda st: env.observation(st))(states)
            x = jax.vmap(lambda o: build_features(env, o, pers))(obs)
            m = jax.vmap(lambda st: env.build_mask(st)["mask"])(states)
            acts = greedy(params, x, m)
        else:
            raise ValueError(f"unknown fixed policy {policy!r}")
        states, _obs, reward, _done, info = step_jit(states, acts)
        total_reward += np.asarray(reward)
        comp_sum += np.asarray(info["reward_components"]).sum(axis=0)
        world_last = np.asarray(info["world_trade_index"]).tolist()
    names = ["welfare", "approval", "sector_protection", "world_trade_collapse", "reputation"]
    steps = env.episode_length * int(num_envs) * env.num_actors
    return {
        "policy": policy,
        "num_envs": int(num_envs),
        "mean_episode_reward_per_actor": float(total_reward.mean()),
        "per_actor_episode_reward": total_reward.mean(axis=0).tolist(),
        "reward_components_per_actor_step": {
            name: float(comp_sum[:, i].sum() / steps) for i, name in enumerate(names)
        },
        "world_trade_index_final_mean": float(np.mean(world_last)) if world_last else 0.0,
        "final_average_tariff": float(np.asarray(states.tariffs).mean()),
    }
