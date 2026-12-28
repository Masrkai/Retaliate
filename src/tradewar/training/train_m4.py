"""M4 training entry point: BC warm start, then PPO self-play, then eval.

Run: PYTHONPATH=src uv run python -m tradewar.training.train_m4
Smoke run: add --quick (tiny BC steps and PPO iterations).
Continue from a checkpoint (dense finishing phase): add
--init-checkpoint models/m4_ppo.npz --checkpoint models/m4_ppo2.npz
--ppo-iterations 80 --ppo-epochs 6 --ppo-minibatch-size 1024
--entropy-coef 0.003 --entropy-final 0.0005 --eval-every 20

Checkpoints and the JSON report go to models/ (gitignored, binary
checkpoints are never committed per CONTRIBUTING.md).
"""
import argparse
import json
from pathlib import Path

import jax
import numpy as np

from tradewar.engine import multi_country
from tradewar.envs.jax_env import make_env
from tradewar.training.behavior_cloning import generate_dataset, load_bc_config, train_bc, imitation_accuracy
from tradewar.training.evaluate import evaluate_all_classical, evaluate_vs_classical, rollout_fixed_policy
from tradewar.training.policy import SCHEMA_VERSION, load_checkpoint, save_checkpoint
from tradewar.training.ppo import load_ppo_config, train_ppo

REPO_ROOT = Path(__file__).resolve().parents[3]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="tiny smoke configuration")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--eval-seeds", type=int, default=5)
    parser.add_argument("--init-checkpoint", help="load params and skip BC (continuation)")
    parser.add_argument("--checkpoint", help="output PPO checkpoint path (defaults to config)")
    parser.add_argument("--report-path", help="output report JSON path (defaults to models/m4_report.json)")
    parser.add_argument("--ppo-iterations", type=int)
    parser.add_argument("--ppo-epochs", type=int)
    parser.add_argument("--ppo-minibatch-size", type=int)
    parser.add_argument("--ppo-num-envs", type=int)
    parser.add_argument("--entropy-coef", type=float)
    parser.add_argument("--entropy-final", type=float)
    parser.add_argument("--eval-every", type=int, default=0, help="score and keep best checkpoint every N iterations")
    args = parser.parse_args(argv)

    cfg = multi_country.load_config()
    bc_cfg = load_bc_config()
    ppo_cfg = load_ppo_config()
    reward_weights = ppo_cfg.get("reward_weights")
    env = make_env(cfg, reward_weights=reward_weights)
    if args.quick:
        bc_cfg.update({"episodes": 6, "steps": 30, "batch_size": 256})
        ppo_cfg.update({"num_envs": 16, "iterations": 2, "minibatch_size": 1024, "ppo_epochs": 2})
    for attr, key in (
        ("ppo_iterations", "iterations"), ("ppo_epochs", "ppo_epochs"),
        ("ppo_minibatch_size", "minibatch_size"), ("ppo_num_envs", "num_envs"),
        ("entropy_coef", "entropy_coef"), ("entropy_final", "entropy_coef_final"),
    ):
        value = getattr(args, attr)
        if value is not None:
            ppo_cfg[key] = value

    bc_history, bc_acc = [], None
    if args.init_checkpoint:
        init_path = Path(args.init_checkpoint)
        if not init_path.is_absolute():
            init_path = REPO_ROOT / init_path
        params = load_checkpoint(init_path, expected_schema_version=SCHEMA_VERSION)
        print(f"PPO self-play (continuation from {init_path}) ...")
    else:
        print("generating BC dataset from classical roster ...")
        dataset = generate_dataset(
            env, cfg, episodes=int(bc_cfg["episodes"]), turns=int(bc_cfg["turns"]),
            seed=int(bc_cfg["seed"]), discount=float(bc_cfg["discount"]), reward_weights=reward_weights,
        )
        print(f"dataset actor-steps: {dataset['features'].shape[0]}")
        params, bc_history = train_bc(env, dataset, bc_cfg)
        seen = int(min(8192, dataset["features"].shape[0]))
        held = {"features": dataset["features"][-seen:], "masks": dataset["masks"][-seen:], "actions": dataset["actions"][-seen:]}
        bc_acc = imitation_accuracy(env, params, held)
        print(f"BC done loss={bc_history[-1]['loss']:.4f} heldout slot-match={bc_acc:.3f}")
        bc_card = {
            "schema_version": SCHEMA_VERSION,
            "stage": "behavior_cloning",
            "bc_config": bc_cfg,
            "heldout_slot_match": bc_acc,
            "bc_history_tail": bc_history[-3:],
        }
        save_checkpoint(REPO_ROOT / bc_cfg["checkpoint"], params, bc_card)
        print("PPO self-play ...")

    def _eval_score(p, _it):
        vs = evaluate_vs_classical(
            cfg, p, env, "utility", seeds=(0, 1, 2), reward_weights=reward_weights
        )
        self_play = rollout_fixed_policy(env, "learned_greedy", params=p, num_envs=16, seed=7)
        return float(vs["paired_diff_mean"] + self_play["mean_episode_reward_per_actor"])

    params, ppo_history = train_ppo(
        env, ppo_cfg, params=params,
        eval_fn=_eval_score if args.eval_every else None,
        eval_every=args.eval_every,
    )
    report = {
        "bc": {"heldout_slot_match": bc_acc, "history_tail": bc_history[-3:]},
        "init_checkpoint": args.init_checkpoint,
        "ppo_history": ppo_history,
    }
    if not args.skip_eval:
        print("evaluating vs classical cores (paired seeds) ...")
        seeds = tuple(range(int(args.eval_seeds)))
        report["vs_classical"] = evaluate_all_classical(cfg, params, env, seeds=seeds, reward_weights=reward_weights)
        for row in report["vs_classical"]:
            print(
                f"  vs {row['opponent']}: learned={row['learned_mean']:.4f} "
                f"classical={row['classical_mean']:.4f} diff={row['paired_diff_mean']:+.4f}"
            )
        print("degenerate baselines (JAX env, all-same-policy) ...")
        report["fixed_policies"] = {
            name: rollout_fixed_policy(env, name, params=params, num_envs=32, seed=7)
            for name in ("do_nothing", "max_tariff", "learned_greedy")
        }
        for name, row in report["fixed_policies"].items():
            print(f"  {name}: episode reward/actor={row['mean_episode_reward_per_actor']:.4f}")
    ppo_card = {
        "schema_version": SCHEMA_VERSION,
        "stage": "ppo_continuation" if args.init_checkpoint else "ppo_self_play",
        "init_checkpoint": args.init_checkpoint,
        "ppo_config": ppo_cfg,
        "bc_config": bc_cfg,
        "reward_weights": reward_weights,
        "history_tail": ppo_history[-3:],
        "evaluation": report.get("vs_classical"),
    }
    out_checkpoint = Path(args.checkpoint) if args.checkpoint else REPO_ROOT / ppo_cfg["checkpoint"]
    if not out_checkpoint.is_absolute():
        out_checkpoint = REPO_ROOT / out_checkpoint
    save_checkpoint(out_checkpoint, params, ppo_card)
    report_path = Path(args.report_path) if args.report_path else REPO_ROOT / "models" / "m4_report.json"
    if not report_path.is_absolute():
        report_path = REPO_ROOT / report_path
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {report_path}")
    return report


if __name__ == "__main__":
    main()
