"""Currency War Elo league: round-robin across classical cores + learned policy.

Mirrors src/tradewar/training/league.py without requiring JAX when running
classical-only. Automatically includes models/currency_ppo.npz when present.

Run: PYTHONPATH=src python3 -m tradewar.training.currency_league
"""
import argparse
import itertools
import json
import random
import zlib
from pathlib import Path

from tradewar.agents import currency_classical
from tradewar.engine import currency_multi_country as cmc

REPO_ROOT = Path(__file__).resolve().parents[3]
ELO_K = 32.0
ELO_START = 1500.0


def elo_expected(ra, rb):
    return 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))


def elo_update(ra, rb, score_a, k=ELO_K):
    na = ra + k * (score_a - elo_expected(ra, rb))
    nb = rb + k * ((1.0 - score_a) - elo_expected(rb, ra))
    return na, nb


def default_members(include_learned=True):
    members = [{"name": f"classical_{c}", "core": c} for c in currency_classical.CORES]
    members.append({"name": "baseline_do_nothing", "core": "do_nothing"})
    members.append({"name": "baseline_always_devalue", "core": "always_devalue"})
    ckpt = REPO_ROOT / "models" / "currency_ppo.npz"
    if include_learned and ckpt.exists():
        members.append({"name": "currency_ppo", "core": "learned", "checkpoint": "models/currency_ppo.npz"})
    return members


def _decide_member(member, state, cfg, actor, personality, seed):
    core = member["core"]
    if core == "do_nothing":
        return [{"type": "do_nothing"}]
    if core == "always_devalue":
        return [{"type": "devalue", "tier": "high"}]
    if core == "learned":
        return cmc._learned_action(state, cfg, actor, member.get("checkpoint", "models/currency_ppo.npz"))
    obs = cmc.build_observation(state, cfg, actor)
    mask = cmc.build_mask(state, cfg, actor)
    ctx = {"actor": actor, "observation": obs, "mask": mask, "personality": personality}
    rng = random.Random(seed + int(state["turn"]) * 10007 + zlib.crc32(actor.encode()))
    return currency_classical.decide(core, ctx, rng)


def _play_episode(cfg, focal_member, opp_member, focal_actor="USA", turns=20, seed=0):
    state = cmc.initial_state(cfg)
    with open(cmc.DEFAULT_ROSTER) as f:
        roster = json.load(f)
    total = 0.0
    for _ in range(int(turns)):
        actions = {}
        for cid in cmc.country_ids(cfg):
            pers = roster.get("composition", {}).get(cid, {}).get("personality", {})
            mem = focal_member if cid == focal_actor else opp_member
            actions[cid] = _decide_member(mem, state, cfg, cid, pers, seed)
        cmc.end_turn(state, {}, cfg, agent_actions=actions)
        total += float(state["outcomes"]["countries"][focal_actor]["reward_weighted"])
    return total


def run_league(cfg=None, members=None, seeds=(0, 1), turns=20, focal_actor="USA"):
    cfg = cfg if cfg is not None else cmc.load_config()
    members = members if members is not None else default_members()
    ratings = {m["name"]: ELO_START for m in members}
    matches = []
    for ma, mb in itertools.combinations(members, 2):
        a_scores = [_play_episode(cfg, ma, mb, focal_actor, turns, s) for s in seeds]
        b_scores = [_play_episode(cfg, mb, ma, focal_actor, turns, s) for s in seeds]
        am = sum(a_scores) / max(1, len(a_scores))
        bm = sum(b_scores) / max(1, len(b_scores))
        score_a = 1.0 if am > bm + 1e-9 else (0.0 if am < bm - 1e-9 else 0.5)
        ratings[ma["name"]], ratings[mb["name"]] = elo_update(ratings[ma["name"]], ratings[mb["name"]], score_a)
        matches.append({"a": ma["name"], "b": mb["name"], "score_a": score_a, "a_mean": round(am, 4), "b_mean": round(bm, 4)})
    ranking = [{"name": n, "elo": round(r, 1)} for n, r in sorted(ratings.items(), key=lambda kv: -kv[1])]
    return {"setting": "currency_war", "ranking": ranking, "ratings": ratings, "matches": matches}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--turns", type=int, default=20)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--classical-only", action="store_true")
    parser.add_argument("--out", default="models/currency_league_report.json")
    args = parser.parse_args(argv)
    report = run_league(members=default_members(include_learned=not args.classical_only), seeds=tuple(args.seeds), turns=args.turns)
    out = REPO_ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["ranking"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
