"""M5 small league: population, round-robin Elo, exploiter check, dashboard.

League members are registry entries only (docs/training.md sections 1
and 4): a classical core name, or a learned checkpoint path resolved
through the registered ``learned`` core. The league never sees member
internals. A match seats member A as the focal actor against a
uniform composition of member B (and the return match with roles
swapped, same seed), so the paired-seed focal comparison of
``evaluate.py`` generalizes to member-vs-member ratings.

The exploiter check is a best-response search over the available
core library against a frozen member (docs/training.md section 3):
if the best response beats the frozen member's own focal score
against the same opponents by more than the configured margin, the
frozen member is flagged brittle. A PPO-trained exploiter against
frozen opponents remains a follow-up; the self-play PPO loop shares
parameters across actors and cannot freeze opponents yet.
"""
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np

from tradewar.agents import learned as learned_core
from tradewar.agents.registry import build_composition, load_roster
from tradewar.engine import multi_country
from tradewar.game.controller import make_rngs, run_turn
from tradewar.training.behavior_cloning import weighted_reward
from tradewar.training.policy import SCHEMA_VERSION, load_checkpoint

REPO_ROOT = Path(__file__).resolve().parents[3]
CLASSICAL_CORES = ("tit_for_tat", "hawk", "dove", "utility", "opportunist")
DEFAULT_CHECKPOINTS = (
    ("v2_bc", "models/m4_bc.npz"),
    ("v2_ppo", "models/v2_ppo.npz"),
    ("v2_ppo_long", "models/v2_ppo_long.npz"),
)
ELO_K = 32.0
ELO_START = 1500.0
EXPLOITER_MARGIN = 0.05


def elo_expected(rating_a, rating_b):
    return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / 400.0))


def elo_update(rating_a, rating_b, score_a, k=ELO_K):
    """score_a in [0, 1]; returns (new_a, new_b) conserving the pair sum."""
    new_a = rating_a + k * (score_a - elo_expected(rating_a, rating_b))
    new_b = rating_b + k * ((1.0 - score_a) - elo_expected(rating_b, rating_a))
    return new_a, new_b


def default_members(include_learned=True):
    """Population: 5 classical cores plus M4 checkpoints that exist locally."""
    members = [{"name": f"classical_{core}", "core": core} for core in CLASSICAL_CORES]
    if include_learned:
        for name, rel_path in DEFAULT_CHECKPOINTS:
            if (REPO_ROOT / rel_path).exists():
                members.append({"name": name, "core": "learned", "checkpoint": rel_path})
    return members


def _uniform_composition(cfg, core, roster):
    composition = build_composition(multi_country.country_ids(cfg), roster)
    if core is not None:
        for actor in composition:
            composition[actor]["core"] = core
    return composition


def _play_episode(cfg, composition, seed, turns, reward_weights, focal_actor):
    """One headless episode; returns focal reward and behavior tallies."""
    state = multi_country.initial_state(cfg)
    rngs = make_rngs(cfg, seed)
    focal_total = 0.0
    actions_by_type = {"raise_tariff": 0, "cut_tariff": 0, "do_nothing": 0}
    escalations = 0
    for _ in range(int(turns)):
        state, actions = run_turn(state, cfg, composition, rngs)
        focal_total += weighted_reward(
            state["outcomes"]["countries"][focal_actor]["reward_components"],
            reward_weights,
        )
        for action_list in actions.values():
            if any(a.get("type") == "raise_tariff" for a in action_list):
                escalations += 1
            for action in action_list:
                kind = action.get("type", "do_nothing")
                actions_by_type[kind] = actions_by_type.get(kind, 0) + 1
    avg_tariff = sum(
        state["tariffs"][focal_actor][partner][sector]
        for partner in multi_country.country_ids(cfg) if partner != focal_actor
        for sector in multi_country.sector_ids(cfg)
    ) / max(
        1,
        (len(multi_country.country_ids(cfg)) - 1) * len(multi_country.sector_ids(cfg)),
    )
    return {
        "focal_reward": float(focal_total),
        "world_trade_index": float(state["outcomes"]["world_trade_index"]),
        "focal_mean_tariff": float(avg_tariff),
        "actions_by_type": actions_by_type,
        "escalation_turns": escalations,
    }


def _seat_member(cfg, member, env, roster, focal_actor, opponent):
    """Composition with `member` focal vs uniform `opponent` others.

    `opponent` is a member dict, a core name, or None (mixed roster).
    A learned member on either side loads its checkpoint into the
    registered learned core (single global policy slot, as in
    evaluate.py); focal takes precedence in learned-vs-learned seats.
    """
    opponent_core = opponent["core"] if isinstance(opponent, dict) else opponent
    composition = _uniform_composition(cfg, opponent_core, roster)
    composition[focal_actor]["core"] = member["core"]
    composition[focal_actor]["personality"] = build_composition(
        multi_country.country_ids(cfg), roster
    )[focal_actor]["personality"]
    for side in (opponent, member):
        if isinstance(side, dict) and side["core"] == "learned":
            params = load_checkpoint(
                REPO_ROOT / side["checkpoint"], expected_schema_version=SCHEMA_VERSION
            )
            learned_core.set_policy(params, env)
    return composition


def play_match(cfg, member_a, member_b, env, seeds=(0,), turns=20,
               focal_actor="USA", reward_weights=None, roster=None):
    """Paired-seed match: each member focal vs the other uniform, swapped."""
    roster = roster if roster is not None else load_roster()
    paired = []
    tallies = {member_a["name"]: [], member_b["name"]: []}
    for seed in seeds:
        for focal_member, opp_member in ((member_a, member_b), (member_b, member_a)):
            composition = _seat_member(
                cfg, focal_member, env, roster, focal_actor, opp_member
            )
            result = _play_episode(
                cfg, composition, int(seed), turns, reward_weights, focal_actor
            )
            result["focal"] = focal_member["name"]
            result["opponent"] = opp_member["name"]
            result["seed"] = int(seed)
            paired.append(result)
            tallies[focal_member["name"]].append(result)
    # Score from the A-focal-vs-B and B-focal-vs-A paired means.
    score_a = _match_score(tallies[member_a["name"]], tallies[member_b["name"]])
    learned_core.clear_policy()
    return {"score_a": score_a, "games": paired}


def _match_score(a_results, b_results):
    a_mean = float(np.mean([r["focal_reward"] for r in a_results])) if a_results else 0.0
    b_mean = float(np.mean([r["focal_reward"] for r in b_results])) if b_results else 0.0
    if a_mean > b_mean:
        return 1.0
    if a_mean < b_mean:
        return 0.0
    return 0.5


def run_league(cfg, members, env, seeds=(0, 1), turns=20, focal_actor="USA",
               reward_weights=None):
    """Full round-robin: Elo ratings, match table, behavior dashboard."""
    ratings = {m["name"]: ELO_START for m in members}
    by_name = {m["name"]: m for m in members}
    matches = []
    dashboard = {
        m["name"]: {
            "games_as_focal": 0,
            "focal_reward_mean": 0.0,
            "world_trade_index_mean": 0.0,
            "focal_mean_tariff": 0.0,
            "actions_by_type": {"raise_tariff": 0, "cut_tariff": 0, "do_nothing": 0},
            "escalation_turns": 0,
            "_reward_sum": 0.0,
            "_trade_sum": 0.0,
            "_tariff_sum": 0.0,
        }
        for m in members
    }
    for member_a, member_b in itertools.combinations(members, 2):
        result = play_match(
            cfg, member_a, member_b, env, seeds, turns, focal_actor, reward_weights
        )
        new_a, new_b = elo_update(
            ratings[member_a["name"]], ratings[member_b["name"]], result["score_a"]
        )
        ratings[member_a["name"]], ratings[member_b["name"]] = new_a, new_b
        matches.append({
            "a": member_a["name"],
            "b": member_b["name"],
            "score_a": result["score_a"],
            "a_focal_reward_mean": float(np.mean([
                g["focal_reward"] for g in result["games"] if g["focal"] == member_a["name"]
            ])),
            "b_focal_reward_mean": float(np.mean([
                g["focal_reward"] for g in result["games"] if g["focal"] == member_b["name"]
            ])),
        })
        for game in result["games"]:
            row = dashboard[game["focal"]]
            row["games_as_focal"] += 1
            row["_reward_sum"] += game["focal_reward"]
            row["_trade_sum"] += game["world_trade_index"]
            row["_tariff_sum"] += game["focal_mean_tariff"]
            row["escalation_turns"] += game["escalation_turns"]
            for kind, count in game["actions_by_type"].items():
                row["actions_by_type"][kind] = row["actions_by_type"].get(kind, 0) + count
    for row in dashboard.values():
        games = max(1, row["games_as_focal"])
        row["focal_reward_mean"] = row.pop("_reward_sum") / games
        row["world_trade_index_mean"] = row.pop("_trade_sum") / games
        row["focal_mean_tariff"] = row.pop("_tariff_sum") / games
    ranked = sorted(ratings.items(), key=lambda item: -item[1])
    return {
        "members": members,
        "ratings": {name: float(value) for name, value in ratings.items()},
        "ranking": [{"name": name, "elo": float(value)} for name, value in ranked],
        "matches": matches,
        "dashboard": dashboard,
        "focal_actor": focal_actor,
        "seeds": [int(s) for s in seeds],
        "turns": int(turns),
        "_by_name": by_name,
    }


def exploiter_test(cfg, frozen_member, opponent_cores, env, seeds=(0, 1), turns=20,
                   focal_actor="USA", reward_weights=None, margin=EXPLOITER_MARGIN,
                   roster=None):
    """Best-response search: can any core beat the frozen member's focal score?

    The frozen member's baseline is its focal reward against itself
    uniform-matched per opponent core in `opponent_cores` is avoided:
    instead the baseline seats the frozen member focal against the
    mixed roster, and each candidate core focal against the frozen
    member uniform. A candidate exceeding the baseline by `margin`
    flags the frozen member brittle.
    """
    roster = roster if roster is not None else load_roster()
    # Mixed-roster baseline: frozen focal, everyone else per roster
    # (_uniform_composition with core=None keeps the roster cores).
    baseline_comp = _seat_member(cfg, frozen_member, env, roster, focal_actor, None)
    baseline_scores = [
        _play_episode(cfg, baseline_comp, int(seed), turns, reward_weights, focal_actor)["focal_reward"]
        for seed in seeds
    ]
    baseline_mean = float(np.mean(baseline_scores)) if baseline_scores else 0.0
    candidates = []
    for core in opponent_cores:
        member = {"name": f"classical_{core}", "core": core} if core != "learned" else None
        if member is not None:
            composition = _seat_member(cfg, member, env, roster, focal_actor, frozen_member)
        else:
            continue
        scores = [
            _play_episode(cfg, composition, int(seed), turns, reward_weights, focal_actor)["focal_reward"]
            for seed in seeds
        ]
        candidates.append({
            "core": core,
            "focal_reward_mean": float(np.mean(scores)) if scores else 0.0,
        })
    learned_core.clear_policy()
    best = max(candidates, key=lambda c: c["focal_reward_mean"], default=None)
    # Seat context differs (x-vs-frozen vs frozen-vs-roster), so the
    # margin test compares the best response to the frozen member
    # against the frozen member focal in the same seat, computed here
    # as its score vs itself-uniform via the baseline seat swap: use
    # candidate seat with frozen member focal for a like-for-like read.
    self_comp = _seat_member(cfg, frozen_member, env, roster, focal_actor, frozen_member)
    self_scores = [
        _play_episode(cfg, self_comp, int(seed), turns, reward_weights, focal_actor)["focal_reward"]
        for seed in seeds
    ]
    learned_core.clear_policy()
    self_mean = float(np.mean(self_scores)) if self_scores else 0.0
    brittle = bool(best and best["focal_reward_mean"] > self_mean + margin)
    return {
        "frozen_member": frozen_member["name"],
        "baseline_vs_roster_mean": baseline_mean,
        "self_seat_mean": self_mean,
        "margin": margin,
        "candidates": candidates,
        "best_response": best,
        "brittle": brittle,
    }


def select_presets(league_result, exploiter_results):
    """Hard = top-Elo learned member passing the exploiter check.

    Expert = Hard (sandbox levers applied at selection time in the
    roster config; see docs/questions.md section 9.5).
    """
    by_name = league_result["_by_name"]
    brittle = {r["frozen_member"] for r in exploiter_results if r["brittle"]}
    for entry in league_result["ranking"]:
        member = by_name[entry["name"]]
        if member["core"] == "learned" and entry["name"] not in brittle:
            return {"hard": entry["name"], "expert": entry["name"]}
    return {"hard": None, "expert": None}


def run_m5(cfg, env, members=None, seeds=(0, 1), turns=20, focal_actor="USA",
           reward_weights=None, exploiter_margin=EXPLOITER_MARGIN):
    """League round-robin plus exploiter checks and preset selection."""
    started = time.time()
    members = members if members is not None else default_members()
    league = run_league(cfg, members, env, seeds, turns, focal_actor, reward_weights)
    exploiter_results = [
        exploiter_test(cfg, member, CLASSICAL_CORES, env, seeds, turns,
                       focal_actor, reward_weights, exploiter_margin)
        for member in members
    ]
    presets = select_presets(league, exploiter_results)
    league.pop("_by_name", None)
    return {
        "stage": "m5_league",
        "schema_version": SCHEMA_VERSION,
        "elapsed_seconds": round(time.time() - started, 3),
        "focal_actor": focal_actor,
        "seeds": [int(s) for s in seeds],
        "turns": int(turns),
        "league": league,
        "exploiter": exploiter_results,
        "difficulty_presets": presets,
    }


def main(argv=None):
    import argparse

    from tradewar.envs.jax_env import make_env
    from tradewar.training.ppo import load_ppo_config

    parser = argparse.ArgumentParser(description="M5 small league round-robin")
    parser.add_argument("--out", default="models/m5_league_report.json")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--turns", type=int, default=20)
    parser.add_argument("--classical-only", action="store_true")
    args = parser.parse_args(argv)
    cfg = multi_country.load_config()
    weights = load_ppo_config().get("reward_weights")
    env = make_env(reward_weights=weights)
    members = default_members(include_learned=not args.classical_only)
    report = run_m5(cfg, env, members, seeds=tuple(args.seeds), turns=args.turns,
                    reward_weights=weights)
    out = Path(args.out)
    if not out.is_absolute():
        out = REPO_ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"league ranking: {[r['name'] for r in report['league']['ranking']]}")
    print(f"presets: {report['difficulty_presets']} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
