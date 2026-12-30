"""Active Learning vs. Random Sampling experiment on Currency War states.

Directly demonstrates Advanced ML Active Learning (6.pdf / 6_1.pdf):
  - Rolls out real Currency War trajectories using currency_multi_country.
  - Builds a pool of unlabeled state feature vectors, labeled on demand by a
    chosen classical oracle core from currency_classical.CORES.
  - Compares a user-selected query strategy:
      * entropy: Shannon entropy of softmax policy probabilities
      * margin: smallest gap between top-2 predicted class probabilities
      * least_confidence: 1 - max(p)
      * committee: Query-by-Committee disagreement across all 5 classical cores
      * random: passive random sampling
  - Trains a lightweight stdlib softmax linear classifier (zero JAX/sklearn
    required) and plots test accuracy vs. number of oracle queries alongside
    the passive random baseline.
"""
import json
import math
import random
import zlib
from typing import List, Tuple

from tradewar.agents import currency_classical
from tradewar.engine import currency_multi_country as cmc

LABEL_NAMES = (
    "do_nothing",
    "devalue",
    "appreciate",
    "intervene_buy",
    "intervene_sell",
    "hike_rate",
    "cut_rate",
)
LABEL_TO_IDX = {name: i for i, name in enumerate(LABEL_NAMES)}
STRATEGIES = ("entropy", "margin", "least_confidence", "committee", "random")


def _clamp_int(val, lo: int, hi: int, default: int) -> int:
    try:
        return max(lo, min(hi, int(val)))
    except (TypeError, ValueError):
        return default


def _extract_features(obs: dict, actor: str) -> List[float]:
    own = obs["own_stats"]
    fx_map = obs["fx_index"]
    others = [float(v) for k, v in fx_map.items() if k != actor]
    avg_other = sum(others) / max(1, len(others))
    min_other = min(others) if others else 1.0
    max_other = max(others) if others else 1.0
    res_ratio = float(own["fx_reserves"]) / max(float(own["gdp"]), 1.0)
    return [
        float(own["fx_index"]) - 1.0,
        float(own["inflation"]) * 5.0,
        float(own.get("policy_rate", 0.04)) * 10.0,
        min(res_ratio * 5.0, 2.0),
        float(own["fx_index"]) - avg_other,
        min_other - 1.0,
        max_other - 1.0,
        float(obs["turn"]) / 24.0,
        1.0,  # bias term
    ]


def _canonical_label(actions: List[dict]) -> int:
    if not actions:
        return 0
    kind = str(actions[0].get("type", "do_nothing"))
    return LABEL_TO_IDX.get(kind, 0)


def _softmax(logits: List[float]) -> List[float]:
    m = max(logits)
    exps = [math.exp(max(-30.0, min(30.0, z - m))) for z in logits]
    s = sum(exps) or 1.0
    return [e / s for e in exps]


def _predict_probs(weights: List[List[float]], x: List[float]) -> List[float]:
    logits = [sum(w * xi for w, xi in zip(row, x)) for row in weights]
    return _softmax(logits)


def _train_softmax(
    X: List[List[float]],
    y: List[int],
    n_classes: int,
    n_features: int,
    epochs: int = 80,
    lr: float = 0.25,
    l2: float = 1e-3,
) -> List[List[float]]:
    weights = [[0.0] * n_features for _ in range(n_classes)]
    n = max(1, len(X))
    for _ in range(epochs):
        grads = [[0.0] * n_features for _ in range(n_classes)]
        for xi, yi in zip(X, y):
            p = _predict_probs(weights, xi)
            for c in range(n_classes):
                err = p[c] - (1.0 if c == yi else 0.0)
                for j in range(n_features):
                    grads[c][j] += err * xi[j]
        scale = lr / n
        for c in range(n_classes):
            for j in range(n_features):
                weights[c][j] -= scale * grads[c][j] + lr * l2 * weights[c][j]
    return weights


def _accuracy(weights: List[List[float]], X: List[List[float]], y: List[int]) -> float:
    if not X:
        return 0.0
    correct = 0
    for xi, yi in zip(X, y):
        p = _predict_probs(weights, xi)
        pred = max(range(len(p)), key=lambda i: p[i])
        if pred == yi:
            correct += 1
    return correct / len(X)


def _committee_disagreement(votes: List[int]) -> float:
    """Normalized vote entropy across the 5 classical cores."""
    counts = {}
    for v in votes:
        counts[v] = counts.get(v, 0) + 1
    n = len(votes)
    if n <= 1:
        return 0.0
    ent = -sum((c / n) * math.log((c / n) + 1e-12) for c in counts.values())
    return ent / math.log(len(LABEL_NAMES))


def _query_score(strategy: str, weights: List[List[float]], item: dict) -> float:
    if strategy == "committee":
        return float(item["committee_score"])
    p = _predict_probs(weights, item["x"])
    if strategy == "entropy":
        return -sum(pi * math.log(pi + 1e-12) for pi in p)
    if strategy == "margin":
        sp = sorted(p, reverse=True)
        return -(sp[0] - (sp[1] if len(sp) > 1 else 0.0))
    if strategy == "least_confidence":
        return 1.0 - max(p)
    return 0.0


def _collect_pool(pool_size: int, oracle_core: str, seed: int) -> List[dict]:
    cfg = cmc.load_config()
    with open(cmc.DEFAULT_ROSTER) as f:
        roster = json.load(f)
    ids = cmc.country_ids(cfg)
    rng = random.Random(seed)
    pool: List[dict] = []
    ep = 0

    while len(pool) < pool_size:
        ep += 1
        state = cmc.initial_state(cfg)
        # Randomize starting perturbations so the pool covers rich crisis states
        for cid in ids:
            state["fx_index"][cid] = round(max(0.55, min(1.45, 1.0 + rng.uniform(-0.32, 0.32))), 3)
            state["inflation"][cid] = round(rng.uniform(0.0, 0.22), 3)
            state["policy_rate"][cid] = round(rng.uniform(0.005, 0.12), 3)
        state["outcomes"] = cmc.compute_outcomes(state["fx_index"], cfg, state["inflation"], state["policy_rate"])

        for _ in range(10):
            if len(pool) >= pool_size:
                break
            actor = rng.choice(ids)
            obs = cmc.build_observation(state, cfg, actor)
            mask = cmc.build_mask(state, cfg, actor)
            pers = roster.get("composition", {}).get(actor, {}).get("personality", {})
            ctx = {"actor": actor, "observation": obs, "mask": mask, "personality": pers}
            oracle_act = currency_classical.decide(oracle_core, ctx, rng)
            y = _canonical_label(oracle_act)
            votes = [
                _canonical_label(currency_classical.decide(cname, ctx, rng))
                for cname in currency_classical.CORES
            ]
            pool.append({
                "x": _extract_features(obs, actor),
                "y": y,
                "committee_score": _committee_disagreement(votes),
            })
            # Advance environment with mixed policies
            actions = {}
            for cid in ids:
                c_obs = cmc.build_observation(state, cfg, cid)
                c_mask = cmc.build_mask(state, cfg, cid)
                c_pers = roster.get("composition", {}).get(cid, {}).get("personality", {})
                c_core = rng.choice(list(currency_classical.CORES.keys()))
                c_rng = random.Random(seed + ep * 97 + zlib.crc32(cid.encode()))
                actions[cid] = currency_classical.decide(
                    c_core,
                    {"actor": cid, "observation": c_obs, "mask": c_mask, "personality": c_pers},
                    c_rng,
                )
            cmc.end_turn(state, {}, cfg, agent_actions=actions)
    return pool


def _run_loop(
    pool_train: List[dict],
    X_test: List[List[float]],
    y_test: List[int],
    strategy: str,
    init_size: int,
    budget: int,
    batch_size: int,
    seed: int,
) -> Tuple[List[int], List[float]]:
    rng = random.Random(seed)
    idxs = list(range(len(pool_train)))
    rng.shuffle(idxs)
    labeled_idx = idxs[:init_size]
    unlabeled_idx = idxs[init_size:]
    n_features = len(pool_train[0]["x"])

    counts: List[int] = []
    accs: List[float] = []

    while True:
        X_tr = [pool_train[i]["x"] for i in labeled_idx]
        y_tr = [pool_train[i]["y"] for i in labeled_idx]
        weights = _train_softmax(X_tr, y_tr, len(LABEL_NAMES), n_features)
        counts.append(len(labeled_idx))
        accs.append(round(100.0 * _accuracy(weights, X_test, y_test), 2))
        if len(labeled_idx) >= init_size + budget or not unlabeled_idx:
            break
        k = min(batch_size, (init_size + budget) - len(labeled_idx), len(unlabeled_idx))
        if strategy == "random":
            chosen = rng.sample(unlabeled_idx, k)
        else:
            scored = [(i, _query_score(strategy, weights, pool_train[i])) for i in unlabeled_idx]
            scored.sort(key=lambda kv: -kv[1])
            chosen = [i for i, _ in scored[:k]]
        chosen_set = set(chosen)
        labeled_idx.extend(chosen)
        unlabeled_idx = [i for i in unlabeled_idx if i not in chosen_set]
    return counts, accs


def run(params: dict = None) -> dict:
    params = params or {}
    strategy = str(params.get("strategy", "entropy"))
    if strategy not in STRATEGIES:
        strategy = "entropy"
    oracle_core = str(params.get("oracle_core", "inflation_averse"))
    if oracle_core not in currency_classical.CORES:
        oracle_core = "inflation_averse"
    pool_size = _clamp_int(params.get("pool_size", 240), 100, 600, 240)
    budget = _clamp_int(params.get("query_budget", 80), 20, 200, 80)
    init_size = _clamp_int(params.get("init_size", 16), 8, 40, 16)
    batch_size = _clamp_int(params.get("batch_size", 8), 2, 25, 8)
    seed = _clamp_int(params.get("seed", 0), 0, 100000, 0)

    all_items = _collect_pool(pool_size, oracle_core, seed)
    rng = random.Random(seed + 17)
    rng.shuffle(all_items)
    split = max(40, int(len(all_items) * 0.25))
    test_items = all_items[:split]
    train_pool = all_items[split:]
    budget = min(budget, max(10, len(train_pool) - init_size))

    X_test = [it["x"] for it in test_items]
    y_test = [it["y"] for it in test_items]

    counts, strat_accs = _run_loop(train_pool, X_test, y_test, strategy, init_size, budget, batch_size, seed)
    _, rand_accs = _run_loop(train_pool, X_test, y_test, "random", init_size, budget, batch_size, seed)

    final_s = strat_accs[-1] if strat_accs else 0.0
    final_r = rand_accs[-1] if rand_accs else 0.0
    area_s = sum(strat_accs) / max(1, len(strat_accs))
    area_r = sum(rand_accs) / max(1, len(rand_accs))
    gain = round(final_s - final_r, 2)

    return {
        "experiment": "active_learning",
        "params": {
            "strategy": strategy,
            "oracle_core": oracle_core,
            "pool_size": pool_size,
            "query_budget": budget,
            "init_size": init_size,
            "batch_size": batch_size,
            "seed": seed,
        },
        "metrics": {
            "final_strategy_acc_pct": final_s,
            "final_random_acc_pct": final_r,
            "avg_strategy_acc_pct": round(area_s, 2),
            "avg_random_acc_pct": round(area_r, 2),
            "final_gain_pct_pts": gain,
            "test_size": len(test_items),
            "train_pool_size": len(train_pool),
        },
        "chart": {
            "title": f"Active Learning ({strategy}) vs. Random Sampling",
            "x_labels": [str(c) for c in counts],
            "series": [
                {"name": strategy, "color": "#1c7ed6", "values": strat_accs},
                {"name": "random", "color": "#868e96", "values": rand_accs},
            ],
            "ref_line_y": None,
            "ref_label": "",
            "vline_index": -1,
        },
        "summary_lines": [
            f"Oracle: {oracle_core} | Pool={len(train_pool)}, Test={len(test_items)}, Budget={budget} queries",
            f"Final Accuracy: {strategy} = {final_s:.1f}% vs. random = {final_r:.1f}% ({gain:+.1f} pts)",
            f"Mean Learning Curve: {strategy} = {area_s:.1f}% vs. random = {area_r:.1f}%",
        ],
    }
