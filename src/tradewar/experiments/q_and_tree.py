"""2-Country Tabular Q-Learning + Finite-Horizon Backward-Induction Game Tree.

Runs directly on tradewar.engine.currency_two_country (stdlib-only, zero JAX):
  - Solves simultaneous-move Nash equilibrium via currency_nash.solve().
  - Solves alternating-move finite-horizon SPNE via backward induction
    (AIE 314 Lec 5: extensive-form game trees).
  - Trains a tabular Q-learning agent with epsilon-greedy decay against a
    chosen opponent policy (AIE 314 Lec 2-3 & Adv ML Model-Free RL).
  - Reports the discrete state-space explosion from 2 actors to 8 actors.
"""
import math
import random
from typing import Dict, List, Tuple

from tradewar.benchmark import currency_nash
from tradewar.engine import currency_two_country as c2

ACTIONS = ("devalue", "hold", "appreciate")


def _clamp_int(val, lo: int, hi: int, default: int) -> int:
    try:
        return max(lo, min(hi, int(val)))
    except (TypeError, ValueError):
        return default


def _clamp_float(val, lo: float, hi: float, default: float) -> float:
    try:
        return max(lo, min(hi, float(val)))
    except (TypeError, ValueError):
        return default


def _step_fx(fx: float, action: str, step: float, lo: float, hi: float) -> float:
    if action == "devalue":
        return round(max(lo, min(hi, fx - step)), 4)
    if action == "appreciate":
        return round(max(lo, min(hi, fx + step)), 4)
    return round(max(lo, min(hi, fx)), 4)


def _fx_to_idx(fx: float, lo: float, step: float, n_levels: int) -> int:
    idx = int(round((fx - lo) / max(step, 1e-6)))
    return max(0, min(n_levels - 1, idx))


def _opponent_action(opp_policy: str, my_fx: float, opp_fx: float, step: float, lo: float, hi: float, rng: random.Random) -> str:
    if opp_policy == "tit_for_tat":
        if my_fx < opp_fx - 0.01:
            return "devalue"
        if my_fx > opp_fx + 0.01:
            return "appreciate"
        return "hold"
    if opp_policy == "always_devalue":
        return "devalue"
    if opp_policy == "random":
        return rng.choice(ACTIONS)
    return "hold"


def _backward_induction(
    fx_a: float,
    fx_b: float,
    depth: int,
    turn: str,
    actor_a: str,
    actor_b: str,
    step: float,
    lo: float,
    hi: float,
    gamma: float,
    cfg: dict,
    memo: Dict[Tuple[float, float, int, str], Tuple[float, float, str]],
) -> Tuple[float, float, str]:
    """Alternating-move finite-horizon SPNE via backward induction."""
    key = (round(fx_a, 3), round(fx_b, 3), depth, turn)
    if key in memo:
        return memo[key]
    out = c2.compute_outcomes({actor_a: fx_a, actor_b: fx_b}, cfg)
    wa = float(out["countries"][actor_a]["welfare_change"])
    wb = float(out["countries"][actor_b]["welfare_change"])
    if depth <= 0:
        res = (wa, wb, "hold")
        memo[key] = res
        return res

    best = None
    for act in ACTIONS:
        if turn == "A":
            na = _step_fx(fx_a, act, step, lo, hi)
            va_next, vb_next, _ = _backward_induction(
                na, fx_b, depth - 1, "B", actor_a, actor_b, step, lo, hi, gamma, cfg, memo
            )
            val_a = wa + gamma * va_next
            val_b = wb + gamma * vb_next
            if best is None or val_a > best[0]:
                best = (val_a, val_b, act)
        else:
            nb = _step_fx(fx_b, act, step, lo, hi)
            va_next, vb_next, _ = _backward_induction(
                fx_a, nb, depth - 1, "A", actor_a, actor_b, step, lo, hi, gamma, cfg, memo
            )
            val_a = wa + gamma * va_next
            val_b = wb + gamma * vb_next
            if best is None or val_b > best[1]:
                best = (val_a, val_b, act)
    memo[key] = best
    return best


def run(params: dict = None) -> dict:
    params = params or {}
    cfg = c2.load_config()
    ids = c2.country_ids(cfg)
    actor_a, actor_b = ids[0], ids[1]
    lo = float(cfg.get("fx_min", 0.5))
    hi = float(cfg.get("fx_max", 1.5))

    episodes = _clamp_int(params.get("episodes", 250), 20, 1500, 250)
    horizon = _clamp_int(params.get("horizon", 10), 4, 24, 10)
    alpha = _clamp_float(params.get("alpha", 0.20), 0.01, 0.9, 0.20)
    gamma = _clamp_float(params.get("gamma", 0.90), 0.1, 0.99, 0.90)
    eps_start = _clamp_float(params.get("epsilon_start", 0.45), 0.05, 1.0, 0.45)
    eps_end = _clamp_float(params.get("epsilon_end", 0.05), 0.0, 0.5, 0.05)
    tree_depth = _clamp_int(params.get("tree_depth", 4), 1, 6, 4)
    opp_policy = str(params.get("opponent_policy", "tit_for_tat"))
    if opp_policy not in ("hold", "tit_for_tat", "always_devalue", "random"):
        opp_policy = "tit_for_tat"
    seed = _clamp_int(params.get("seed", 0), 0, 100000, 0)
    fx_step = 0.10
    n_levels = int(round((hi - lo) / fx_step)) + 1

    rng = random.Random(seed)

    # 1. Simultaneous-move Nash benchmark
    nash = currency_nash.solve(cfg)

    # 2. Extensive-form game tree (backward induction SPNE)
    memo: Dict[Tuple[float, float, int, str], Tuple[float, float, str]] = {}
    spne_a, spne_b, spne_root_act = _backward_induction(
        1.0, 1.0, tree_depth, "A", actor_a, actor_b, fx_step, lo, hi, gamma, cfg, memo
    )

    # 3. Tabular Q-learning for Actor A
    q_table: Dict[Tuple[int, int], List[float]] = {}
    ep_rewards: List[float] = []
    ep_td_errors: List[float] = []

    for ep in range(episodes):
        frac = ep / max(1, episodes - 1)
        eps = eps_start + (eps_end - eps_start) * frac
        fx_a, fx_b = 1.0, 1.0
        total_r = 0.0
        td_sum = 0.0

        for _ in range(horizon):
            s = (_fx_to_idx(fx_a, lo, fx_step, n_levels), _fx_to_idx(fx_b, lo, fx_step, n_levels))
            q_row = q_table.setdefault(s, [0.0] * len(ACTIONS))
            if rng.random() < eps:
                a_idx = rng.randrange(len(ACTIONS))
            else:
                max_q = max(q_row)
                best_idxs = [i for i, v in enumerate(q_row) if abs(v - max_q) < 1e-12]
                a_idx = rng.choice(best_idxs)
            act_a = ACTIONS[a_idx]
            act_b = _opponent_action(opp_policy, fx_a, fx_b, fx_step, lo, hi, rng)

            nfx_a = _step_fx(fx_a, act_a, fx_step, lo, hi)
            nfx_b = _step_fx(fx_b, act_b, fx_step, lo, hi)
            out = c2.compute_outcomes({actor_a: nfx_a, actor_b: nfx_b}, cfg)
            r = float(out["countries"][actor_a]["welfare_change"])
            ns = (_fx_to_idx(nfx_a, lo, fx_step, n_levels), _fx_to_idx(nfx_b, lo, fx_step, n_levels))
            next_max = max(q_table.setdefault(ns, [0.0] * len(ACTIONS)))
            td = r + gamma * next_max - q_row[a_idx]
            q_row[a_idx] += alpha * td

            fx_a, fx_b = nfx_a, nfx_b
            total_r += r
            td_sum += abs(td)

        ep_rewards.append(total_r)
        ep_td_errors.append(td_sum / horizon)

    # Greedy evaluation rollout (no exploration)
    fx_a, fx_b = 1.0, 1.0
    greedy_return = 0.0
    greedy_path = []
    eval_rng = random.Random(seed + 999)
    for _ in range(horizon):
        s = (_fx_to_idx(fx_a, lo, fx_step, n_levels), _fx_to_idx(fx_b, lo, fx_step, n_levels))
        q_row = q_table.get(s, [0.0] * len(ACTIONS))
        a_idx = max(range(len(ACTIONS)), key=lambda i: q_row[i])
        act_a = ACTIONS[a_idx]
        act_b = _opponent_action(opp_policy, fx_a, fx_b, fx_step, lo, hi, eval_rng)
        fx_a = _step_fx(fx_a, act_a, fx_step, lo, hi)
        fx_b = _step_fx(fx_b, act_b, fx_step, lo, hi)
        out = c2.compute_outcomes({actor_a: fx_a, actor_b: fx_b}, cfg)
        greedy_return += float(out["countries"][actor_a]["welfare_change"])
        greedy_path.append(act_a)

    # Bin rewards into ~25 chart points for smooth visualization
    n_bins = min(25, max(5, episodes // 10))
    bin_size = max(1, math.ceil(episodes / n_bins))
    reward_curve = []
    td_curve = []
    x_labels = []
    for i in range(0, episodes, bin_size):
        chunk_r = ep_rewards[i : i + bin_size]
        chunk_td = ep_td_errors[i : i + bin_size]
        reward_curve.append(round(sum(chunk_r) / len(chunk_r), 2))
        td_curve.append(round(sum(chunk_td) / len(chunk_td), 2))
        x_labels.append(str(i + len(chunk_r)))

    # Q-table explosion comparison (AIE 314 Lec 3)
    states_2p = n_levels ** 2
    states_8p = n_levels ** 8
    first_q_mean = sum(ep_rewards[: max(1, episodes // 5)]) / max(1, episodes // 5)
    last_q_mean = sum(ep_rewards[-max(1, episodes // 5) :]) / max(1, episodes // 5)

    return {
        "experiment": "q_and_tree",
        "params": {
            "episodes": episodes,
            "horizon": horizon,
            "alpha": alpha,
            "gamma": gamma,
            "epsilon_start": eps_start,
            "epsilon_end": eps_end,
            "tree_depth": tree_depth,
            "opponent_policy": opp_policy,
            "seed": seed,
        },
        "nash": {
            "converged": nash["converged"],
            "fx_index": nash["nash_fx"],
            "welfare_a": round(float(nash["scenarios"]["nash"]["welfare"][actor_a]), 2),
            "welfare_b": round(float(nash["scenarios"]["nash"]["welfare"][actor_b]), 2),
            "mutual_max_deval_a": round(float(nash["scenarios"]["mutual_max_devaluation"]["welfare"][actor_a]), 2),
        },
        "spne": {
            "tree_depth": tree_depth,
            "root_action_a": spne_root_act,
            "value_a": round(spne_a, 2),
            "value_b": round(spne_b, 2),
            "nodes_visited": len(memo),
        },
        "q_learning": {
            "states_visited": len(q_table),
            "total_states_2p": states_2p,
            "total_states_8p": states_8p,
            "early_avg_return": round(first_q_mean, 2),
            "late_avg_return": round(last_q_mean, 2),
            "greedy_eval_return": round(greedy_return, 2),
            "final_fx_a": fx_a,
            "final_fx_b": fx_b,
            "greedy_actions": greedy_path[:8],
        },
        "chart": {
            "title": "Q-Learning Episode Return vs. Training Progress",
            "x_labels": x_labels,
            "series": [
                {"name": "Mean Return", "color": "#2f9e44", "values": reward_curve},
            ],
            "ref_line_y": None,
            "ref_label": "",
            "vline_index": -1,
        },
        "summary_lines": [
            f"2-Country Nash: E[A]={nash['nash_fx'][actor_a]:.2f}, E[B]={nash['nash_fx'][actor_b]:.2f} | Welfare A={nash['scenarios']['nash']['welfare'][actor_a]:.1f}",
            f"Mutual Deval (Prisoner's Dilemma): Welfare A={nash['scenarios']['mutual_max_devaluation']['welfare'][actor_a]:.1f}",
            f"Backward Induction SPNE (depth {tree_depth}): root='{spne_root_act}', V(A)={spne_a:.1f}, nodes={len(memo)}",
            f"Q-Learning ({episodes} eps vs {opp_policy}): {first_q_mean:.1f} -> {last_q_mean:.1f} (greedy eval {greedy_return:.1f})",
            f"Q-Table size: 2 actors = {states_2p} states | 8 actors = {states_8p:,} states (Lec 3 motivation)",
        ],
    }
