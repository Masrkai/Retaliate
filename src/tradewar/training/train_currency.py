"""C4 Currency War RL entry point: degenerate audit + masked BC/PPO in JAX.

Supports:
  - Degenerate-strategy audit (always_devalue vs do_nothing vs classical roster)
    without requiring JAX installed (uses the stdlib oracle).
  - Optional behavior-cloning warm start from the upgraded classical roster
    (including hike_rate / cut_rate).
  - Masked clipped PPO with GAE (reusing compute_gae from ppo.py) over 7 actions:
    do_nothing, devalue(med), appreciate(med), intervene_buy(low),
    intervene_sell(low), hike_rate(med), cut_rate(med).
  - Saves checkpoints tagged ``setting: "currency_war"`` so Godot inference
    and Setting 1 checkpoints can never be mixed up.

Examples:
  PYTHONPATH=src python3 -m tradewar.training.train_currency --audit-only
  PYTHONPATH=src python3 -m tradewar.training.train_currency --quick
  PYTHONPATH=src python3 -m tradewar.training.train_currency --bc-episodes 20
"""
import argparse
import json
import random
import zlib
from pathlib import Path

from tradewar.agents import currency_classical
from tradewar.engine import currency_multi_country as cmc

REPO_ROOT = Path(__file__).resolve().parents[3]
SETTING = "currency_war"
ACTIONS = cmc._LEARNED_ACTIONS


def _run_oracle_policy(cfg, policy_name, turns=20, seed=0):
    state = cmc.initial_state(cfg)
    with open(cmc.DEFAULT_ROSTER) as f:
        roster = json.load(f)
    totals = {cid: 0.0 for cid in cmc.country_ids(cfg)}
    for _ in range(int(turns)):
        actions = {}
        for cid in cmc.country_ids(cfg):
            if policy_name == "do_nothing":
                actions[cid] = [{"type": "do_nothing"}]
            elif policy_name == "always_devalue":
                actions[cid] = [{"type": "devalue", "tier": "high"}]
            elif policy_name == "roster":
                entry = roster.get("composition", {}).get(cid, {})
                core = entry.get("core", "band_keeper")
                obs = cmc.build_observation(state, cfg, cid)
                mask = cmc.build_mask(state, cfg, cid)
                ctx = {"actor": cid, "observation": obs, "mask": mask, "personality": entry.get("personality", {})}
                rng = random.Random(seed + int(state["turn"]) * 10007 + zlib.crc32(cid.encode()))
                actions[cid] = currency_classical.decide(core, ctx, rng)
            else:
                raise ValueError(f"unknown policy: {policy_name}")
        cmc.end_turn(state, {}, cfg, agent_actions=actions)
        for cid in cmc.country_ids(cfg):
            totals[cid] += float(state["outcomes"]["countries"][cid]["reward_weighted"])
    mean_reward = sum(totals.values()) / len(totals)
    mean_fx = sum(state["fx_index"].values()) / len(state["fx_index"])
    mean_inf = sum(state["inflation"].values()) / len(state["inflation"])
    return {
        "policy": policy_name,
        "mean_episode_reward": round(mean_reward, 4),
        "mean_final_fx": round(mean_fx, 4),
        "mean_final_inflation": round(mean_inf, 4),
        "world_trade_index_final": round(float(state["outcomes"]["world_trade_index"]), 2),
    }


def run_degenerate_audit(cfg=None, turns=20, seed=0):
    cfg = cfg if cfg is not None else cmc.load_config()
    rows = [_run_oracle_policy(cfg, name, turns=turns, seed=seed) for name in ("do_nothing", "always_devalue", "roster")]
    by_name = {r["policy"]: r for r in rows}
    return {
        "setting": SETTING,
        "turns": int(turns),
        "results": rows,
        "always_devalue_worse_than_do_nothing": (
            by_name["always_devalue"]["mean_episode_reward"] < by_name["do_nothing"]["mean_episode_reward"]
        ),
    }


def _action_id_from_dict(action):
    kind = action.get("type", "do_nothing")
    for idx, (ak, _tier) in enumerate(ACTIONS):
        if ak == kind:
            return idx
    return 0


def _mask_vec(state, cfg, actor):
    mask = cmc.build_mask(state, cfg, actor)
    return [
        True if kind == "do_nothing" else bool(mask.get(kind, {}).get(tier, False))
        for kind, tier in ACTIONS
    ]


def train_ppo_currency(cfg=None, quick=False, bc_episodes=0, checkpoint="models/currency_ppo.npz"):
    import jax
    import jax.numpy as jnp
    import numpy as np

    from tradewar.training.policy import adam_init, adam_update, clip_grads
    from tradewar.training.ppo import compute_gae

    cfg = cfg if cfg is not None else cmc.load_config()
    with open(cmc.DEFAULT_ROSTER) as f:
        roster = json.load(f)
    ids = cmc.country_ids(cfg)
    n = len(ids)
    num_acts = len(ACTIONS)
    turns = 20
    iterations = 4 if quick else 40
    hidden = 64 if quick else 128
    lr = 3e-4
    gamma = 0.99
    gae_lambda = 0.95
    clip_eps = 0.2
    ent_coef = 0.01

    sample_state = cmc.initial_state(cfg)
    f_dim = int(cmc._learned_feature_vec(sample_state, cfg, ids[0]).shape[0])
    key = jax.random.PRNGKey(int(cfg.get("seed", 42)))
    k1, k2, k3, k4 = jax.random.split(key, 4)

    def xavier(k, fi, fo):
        lim = float(np.sqrt(6.0 / (fi + fo)))
        return jax.random.uniform(k, (fi, fo), dtype=jnp.float64, minval=-lim, maxval=lim)

    params = {
        "w1": xavier(k1, f_dim, hidden), "b1": jnp.zeros(hidden),
        "w2": xavier(k2, hidden, hidden), "b2": jnp.zeros(hidden),
        "pi_w": jax.random.normal(k3, (hidden, num_acts), dtype=jnp.float64) * 0.01, "pi_b": jnp.zeros(num_acts),
        "v_w": jax.random.normal(k4, (hidden, 1), dtype=jnp.float64) * 0.01, "v_b": jnp.zeros(1),
    }
    opt = adam_init(params)

    def forward(p, x):
        h = jnp.tanh(x @ p["w1"] + p["b1"])
        h = jnp.tanh(h @ p["w2"] + p["b2"])
        return h @ p["pi_w"] + p["pi_b"], (h @ p["v_w"] + p["v_b"])[..., 0]

    # Optional BC warm start from the upgraded classical roster.
    if bc_episodes > 0:
        bx, bm, ba = [], [], []
        for ep in range(int(bc_episodes)):
            st = cmc.initial_state(cfg)
            for _ in range(turns):
                acts_d = {}
                for cid in ids:
                    entry = roster.get("composition", {}).get(cid, {})
                    obs = cmc.build_observation(st, cfg, cid)
                    msk = cmc.build_mask(st, cfg, cid)
                    ctx = {"actor": cid, "observation": obs, "mask": msk, "personality": entry.get("personality", {})}
                    rng = random.Random(ep + int(st["turn"]) * 10007 + zlib.crc32(cid.encode()))
                    chosen = currency_classical.decide(entry.get("core", "band_keeper"), ctx, rng)
                    acts_d[cid] = chosen
                    bx.append(cmc._learned_feature_vec(st, cfg, cid))
                    bm.append(_mask_vec(st, cfg, cid))
                    ba.append(_action_id_from_dict(chosen[0]))
                cmc.end_turn(st, {}, cfg, agent_actions=acts_d)
        bx_j = jnp.asarray(np.stack(bx))
        bm_j = jnp.asarray(np.asarray(bm, dtype=bool))
        ba_j = jnp.asarray(np.asarray(ba, dtype=np.int32))

        def bc_loss(p, xb, mb, ab):
            logits, _ = forward(p, xb)
            masked = jnp.where(mb, logits, -1e30)
            lp = jax.nn.log_softmax(masked, axis=-1)
            return -jnp.mean(jnp.take_along_axis(lp, ab[:, None], axis=-1)[:, 0])

        @jax.jit
        def bc_step(p, o):
            loss, grads = jax.value_and_grad(bc_loss)(p, bx_j, bm_j, ba_j)
            p, o = adam_update(p, clip_grads(grads, 1.0), o, 1e-3)
            return p, o, loss

        for s in range(40 if quick else 150):
            params, opt, bl = bc_step(params, opt)
            if s % 40 == 0:
                print(f"BC step {s}: loss={float(bl):.4f}")

    # Clipped PPO with GAE and strict action masking.
    def ppo_loss(p, xb, mb, ab, old_lp, adv, ret):
        logits, val = forward(p, xb)
        masked = jnp.where(mb, logits, -1e30)
        lp_all = jax.nn.log_softmax(masked, axis=-1)
        new_lp = jnp.take_along_axis(lp_all, ab[:, None], axis=-1)[:, 0]
        probs = jnp.exp(lp_all)
        ent = -jnp.sum(probs * lp_all, axis=-1)
        ratio = jnp.exp(new_lp - old_lp)
        adv_n = (adv - jnp.mean(adv)) / (jnp.std(adv) + 1e-8)
        surr = jnp.minimum(ratio * adv_n, jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_n)
        return -jnp.mean(surr) + 0.5 * jnp.mean((val - ret) ** 2) - ent_coef * jnp.mean(ent)

    @jax.jit
    def ppo_update(p, o, xb, mb, ab, old_lp, adv, ret):
        loss, grads = jax.value_and_grad(ppo_loss)(p, xb, mb, ab, old_lp, adv, ret)
        p, o = adam_update(p, clip_grads(grads, 0.5), o, lr)
        return p, o, loss

    history = []
    for it in range(iterations):
        st = cmc.initial_state(cfg)
        xs, ms, acts, lps, vals, rews = [], [], [], [], [], []
        for _ in range(turns):
            x_np = np.stack([cmc._learned_feature_vec(st, cfg, cid) for cid in ids])
            m_np = np.asarray([_mask_vec(st, cfg, cid) for cid in ids], dtype=bool)
            logits, v = forward(params, jnp.asarray(x_np))
            masked = jnp.where(jnp.asarray(m_np), logits, -1e30)
            key, sk = jax.random.split(key)
            a_id = jax.random.categorical(sk, masked, axis=-1)
            lp_all = jax.nn.log_softmax(masked, axis=-1)
            lp = jnp.take_along_axis(lp_all, a_id[:, None], axis=-1)[:, 0]
            acts_d = {}
            for i, cid in enumerate(ids):
                kind, tier = ACTIONS[int(a_id[i])]
                acts_d[cid] = [{"type": kind}] if kind == "do_nothing" else [{"type": kind, "tier": tier}]
            cmc.end_turn(st, {}, cfg, agent_actions=acts_d)
            r_np = np.asarray([float(st["outcomes"]["countries"][cid]["reward_weighted"]) for cid in ids])
            xs.append(x_np)
            ms.append(m_np)
            acts.append(np.asarray(a_id))
            lps.append(np.asarray(lp))
            vals.append(np.asarray(v))
            rews.append(r_np)
        r_arr = np.stack(rews)[:, None, :]  # (T, 1, N)
        v_arr = np.stack(vals)[:, None, :]
        adv_arr, ret_arr = compute_gae(r_arr, v_arr, gamma, gae_lambda)
        xb = jnp.asarray(np.stack(xs).reshape(-1, f_dim))
        mb = jnp.asarray(np.stack(ms).reshape(-1, num_acts))
        ab = jnp.asarray(np.stack(acts).reshape(-1))
        olp = jnp.asarray(np.stack(lps).reshape(-1))
        adv_j = jnp.asarray(adv_arr.reshape(-1))
        ret_j = jnp.asarray(ret_arr.reshape(-1))
        for _epoch in range(3):
            params, opt, loss = ppo_update(params, opt, xb, mb, ab, olp, adv_j, ret_j)
        entry = {"iteration": it, "mean_reward": float(r_arr.mean()), "loss": float(loss)}
        history.append(entry)
        print(f"PPO iter {it}: reward/step={entry['mean_reward']:.5f} loss={entry['loss']:.4f}")

    out_path = REPO_ROOT / checkpoint
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **{k: np.asarray(v) for k, v in params.items()})
    card = {
        "setting": SETTING,
        "schema_version": cmc.SCHEMA_VERSION,
        "feature_dim": f_dim,
        "action_count": num_acts,
        "actions": [k for k, _ in ACTIONS],
        "bc_episodes": int(bc_episodes),
        "history_tail": history[-3:],
    }
    out_path.with_suffix(".card.json").write_text(json.dumps(card, indent=2) + "\n")
    print(f"saved {out_path}")
    return card


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only", action="store_true", help="run stdlib degenerate-strategy audit only")
    parser.add_argument("--quick", action="store_true", help="tiny JAX training smoke run")
    parser.add_argument("--bc-episodes", type=int, default=10, help="BC warm-start episodes (0 to skip)")
    parser.add_argument("--turns", type=int, default=20)
    args = parser.parse_args(argv)

    audit = run_degenerate_audit(turns=args.turns)
    print(json.dumps(audit, indent=2))
    if args.audit_only:
        return 0
    train_ppo_currency(quick=args.quick, bc_episodes=args.bc_episodes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
