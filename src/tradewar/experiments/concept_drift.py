"""Concept Drift & Non-Stationarity experiment on multi-country Currency War.

Demonstrates Advanced ML Adaptive/Online ML (7.pdf / 7_1.pdf) and AIE 314
Lec 4 multi-agent non-stationarity warning:
  - Opponents play `opponent_before` until `drift_turn`, then suddenly switch
    to `opponent_after` (sudden concept drift).
  - Optional capital-flight shock hits the focal actor at `drift_turn`.
  - Runs a parallel no-drift control episode to isolate the drift impact.
  - Runs a simple running-mean threshold drift detector on the focal reward
    stream (prequential monitoring).
"""
import json
import random
import zlib
from typing import List

from tradewar.agents import currency_classical
from tradewar.engine import currency_multi_country as cmc

POLICY_OPTIONS = tuple(list(currency_classical.CORES.keys()) + ["do_nothing", "always_devalue"])


def _clamp_int(val, lo: int, hi: int, default: int) -> int:
    try:
        return max(lo, min(hi, int(val)))
    except (TypeError, ValueError):
        return default


def _choose(policy: str, state: dict, cfg: dict, actor: str, personality: dict, seed: int) -> List[dict]:
    if policy == "do_nothing":
        return [{"type": "do_nothing"}]
    if policy == "always_devalue":
        return [{"type": "devalue", "tier": "high"}]
    obs = cmc.build_observation(state, cfg, actor)
    mask = cmc.build_mask(state, cfg, actor)
    ctx = {"actor": actor, "observation": obs, "mask": mask, "personality": personality}
    rng = random.Random(seed + int(state["turn"]) * 10007 + zlib.crc32(actor.encode()))
    return currency_classical.decide(policy, ctx, rng)


def _apply_shock(state: dict, cfg: dict, focal_actor: str) -> None:
    fx = float(state["fx_index"][focal_actor])
    state["fx_index"][focal_actor] = round(max(float(cfg.get("fx_min", 0.5)), fx - 0.15), 3)
    state["fx_reserves"][focal_actor] = round(max(0.0, float(state["fx_reserves"][focal_actor]) * 0.70), 2)
    state["inflation"][focal_actor] = round(float(state["inflation"][focal_actor]) + 0.06, 3)
    state["outcomes"] = cmc.compute_outcomes(
        state["fx_index"], cfg, state["inflation"], state.get("policy_rate")
    )


def _rollout(
    cfg: dict,
    roster: dict,
    focal_actor: str,
    focal_policy: str,
    opp_before: str,
    opp_after: str,
    turns: int,
    drift_turn: int,
    shock_enabled: bool,
    apply_drift: bool,
    seed: int,
):
    state = cmc.initial_state(cfg)
    ids = cmc.country_ids(cfg)
    rewards: List[float] = []
    fx_hist: List[float] = []
    infl_hist: List[float] = []

    for t in range(1, turns + 1):
        if apply_drift and shock_enabled and t == drift_turn:
            _apply_shock(state, cfg, focal_actor)
        opp_pol = opp_after if (apply_drift and t >= drift_turn) else opp_before
        actions = {}
        for cid in ids:
            pers = roster.get("composition", {}).get(cid, {}).get("personality", {})
            pol = focal_policy if cid == focal_actor else opp_pol
            actions[cid] = _choose(pol, state, cfg, cid, pers, seed)
        cmc.end_turn(state, {}, cfg, agent_actions=actions)
        rewards.append(round(float(state["outcomes"]["countries"][focal_actor]["reward_weighted"]), 4))
        fx_hist.append(round(float(state["fx_index"][focal_actor]), 3))
        infl_hist.append(round(100.0 * float(state["inflation"][focal_actor]), 2))
    return rewards, fx_hist, infl_hist


def _detect_drift(rewards: List[float], warmup: int = 4, sigma_mult: float = 2.0) -> int:
    """Simple prequential mean-shift detector (returns 1-based turn or -1)."""
    if len(rewards) <= warmup + 1:
        return -1
    base = rewards[:warmup]
    mean = sum(base) / len(base)
    var = sum((x - mean) ** 2 for x in base) / max(1, len(base))
    std = max(var ** 0.5, 0.015)
    for idx in range(warmup, len(rewards)):
        if abs(rewards[idx] - mean) > sigma_mult * std:
            return idx + 1
    return -1


def run(params: dict = None) -> dict:
    params = params or {}
    cfg = cmc.load_config()
    with open(cmc.DEFAULT_ROSTER) as f:
        roster = json.load(f)
    ids = cmc.country_ids(cfg)

    focal_actor = str(params.get("focal_actor", ids[0]))
    if focal_actor not in ids:
        focal_actor = ids[0]
    focal_policy = str(params.get("focal_policy", "band_keeper"))
    if focal_policy not in POLICY_OPTIONS:
        focal_policy = "band_keeper"
    opp_before = str(params.get("opponent_before", "band_keeper"))
    if opp_before not in POLICY_OPTIONS:
        opp_before = "band_keeper"
    opp_after = str(params.get("opponent_after", "beggar_thy_neighbor"))
    if opp_after not in POLICY_OPTIONS:
        opp_after = "beggar_thy_neighbor"
    turns = _clamp_int(params.get("turns", 24), 8, 50, 24)
    drift_turn = _clamp_int(params.get("drift_turn", turns // 2), 3, turns - 2, turns // 2)
    shock_enabled = bool(params.get("shock_enabled", True))
    seed = _clamp_int(params.get("seed", 0), 0, 100000, 0)

    drift_r, drift_fx, drift_infl = _rollout(
        cfg, roster, focal_actor, focal_policy, opp_before, opp_after,
        turns, drift_turn, shock_enabled, True, seed,
    )
    ctrl_r, _, _ = _rollout(
        cfg, roster, focal_actor, focal_policy, opp_before, opp_after,
        turns, drift_turn, False, False, seed,
    )

    pre = drift_r[: drift_turn - 1]
    post = drift_r[drift_turn - 1 :]
    pre_mean = sum(pre) / max(1, len(pre))
    post_mean = sum(post) / max(1, len(post))
    drop = post_mean - pre_mean
    ctrl_post_mean = sum(ctrl_r[drift_turn - 1 :]) / max(1, len(ctrl_r[drift_turn - 1 :]))
    detected = _detect_drift(drift_r, warmup=max(3, min(6, drift_turn - 1)))

    return {
        "experiment": "concept_drift",
        "params": {
            "focal_actor": focal_actor,
            "focal_policy": focal_policy,
            "opponent_before": opp_before,
            "opponent_after": opp_after,
            "turns": turns,
            "drift_turn": drift_turn,
            "shock_enabled": shock_enabled,
            "seed": seed,
        },
        "metrics": {
            "pre_drift_mean": round(pre_mean, 4),
            "post_drift_mean": round(post_mean, 4),
            "control_post_mean": round(ctrl_post_mean, 4),
            "drift_delta": round(drop, 4),
            "vs_control_delta": round(post_mean - ctrl_post_mean, 4),
            "drift_detected_turn": detected,
            "final_fx": drift_fx[-1],
            "final_inflation_pct": drift_infl[-1],
        },
        "chart": {
            "title": f"Concept Drift at Turn {drift_turn} ({opp_before} -> {opp_after})",
            "x_labels": [str(t) for t in range(1, turns + 1)],
            "series": [
                {"name": "With Drift", "color": "#e03131", "values": drift_r},
                {"name": "No-Drift Control", "color": "#2f9e44", "values": ctrl_r},
            ],
            "ref_line_y": None,
            "ref_label": "",
            "vline_index": drift_turn - 1,
        },
        "summary_lines": [
            f"Focal: {focal_actor} ({focal_policy}) | Shift T{drift_turn}: {opp_before} -> {opp_after} | Shock={shock_enabled}",
            f"Reward: pre-drift={pre_mean:+.4f} -> post-drift={post_mean:+.4f} (delta={drop:+.4f})",
            f"No-Drift Control post-T{drift_turn}: {ctrl_post_mean:+.4f} (gap={post_mean - ctrl_post_mean:+.4f})",
            f"Prequential Detector Alert: {'Turn ' + str(detected) if detected > 0 else 'No alert'} | End FX={drift_fx[-1]:.3f}, Infl={drift_infl[-1]:.1f}%",
        ],
    }
