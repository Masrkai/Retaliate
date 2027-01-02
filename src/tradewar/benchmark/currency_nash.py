"""C1 Nash benchmark: dense-grid best responses on the currency_two_country payoff.

Follows the pattern of tradewar/benchmark/nash.py (docs/setting2.md section 6):
  - Checks whether a unilateral devaluation can pay.
  - Checks whether symmetric mutual devaluation leaves both countries worse
    off than the E = 1.0 no-move baseline (inflation + debt bills remain while
    bilateral competitiveness cancels out).

Run: PYTHONPATH=src python3 -m tradewar.benchmark.currency_nash
"""
import json
from pathlib import Path

from tradewar.engine import currency_two_country

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_GRID_STEP = 0.01
MAX_ITERS = 40
TOLERANCE = 0.005


def _best_response(actor, partner, partner_fx, cfg, step=DEFAULT_GRID_STEP):
    lo = float(cfg.get("fx_min", 0.5))
    hi = float(cfg.get("fx_max", 1.5))
    best_fx = 1.0
    best_welfare = None
    cur = lo
    while cur <= hi + 1e-9:
        fx = {actor: round(cur, 6), partner: partner_fx}
        value = currency_two_country.compute_outcomes(fx, cfg)["countries"][actor]["welfare_change"]
        if best_welfare is None or value > best_welfare:
            best_welfare = value
            best_fx = round(cur, 6)
        cur += step
    return best_fx, float(best_welfare)


def solve(cfg=None, step=DEFAULT_GRID_STEP, max_iters=MAX_ITERS, tolerance=TOLERANCE):
    if cfg is None:
        cfg = currency_two_country.load_config()
    ids = currency_two_country.country_ids(cfg)
    a, b = ids[0], ids[1]

    unilateral = {}
    for actor, partner in ((a, b), (b, a)):
        fx_star, w_star = _best_response(actor, partner, 1.0, cfg, step)
        unilateral[actor] = {"fx_index": fx_star, "welfare": w_star}

    cur_fx = {a: 1.0, b: 1.0}
    converged = False
    for _ in range(max_iters):
        next_a, _ = _best_response(a, b, cur_fx[b], cfg, step)
        next_b, _ = _best_response(b, a, next_a, cfg, step)
        if abs(next_a - cur_fx[a]) <= tolerance and abs(next_b - cur_fx[b]) <= tolerance:
            cur_fx = {a: next_a, b: next_b}
            converged = True
            break
        cur_fx = {a: next_a, b: next_b}

    baseline_out = currency_two_country.compute_outcomes({a: 1.0, b: 1.0}, cfg)
    nash_out = currency_two_country.compute_outcomes(cur_fx, cfg)
    mutual_min_fx = float(cfg.get("fx_min", 0.5))
    mutual_min_out = currency_two_country.compute_outcomes({a: mutual_min_fx, b: mutual_min_fx}, cfg)

    scenarios = {
        "baseline": {
            "fx_index": {a: 1.0, b: 1.0},
            "welfare": {c: baseline_out["countries"][c]["welfare_change"] for c in ids},
        },
        "unilateral_" + a: {
            "fx_index": {a: unilateral[a]["fx_index"], b: 1.0},
            "welfare": {
                c: currency_two_country.compute_outcomes({a: unilateral[a]["fx_index"], b: 1.0}, cfg)["countries"][c]["welfare_change"]
                for c in ids
            },
        },
        "unilateral_" + b: {
            "fx_index": {a: 1.0, b: unilateral[b]["fx_index"]},
            "welfare": {
                c: currency_two_country.compute_outcomes({a: 1.0, b: unilateral[b]["fx_index"]}, cfg)["countries"][c]["welfare_change"]
                for c in ids
            },
        },
        "nash": {
            "fx_index": cur_fx,
            "welfare": {c: nash_out["countries"][c]["welfare_change"] for c in ids},
            "welfare_pct_gdp": {c: nash_out["countries"][c]["welfare_pct_gdp"] for c in ids},
        },
        "mutual_max_devaluation": {
            "fx_index": {a: mutual_min_fx, b: mutual_min_fx},
            "welfare": {c: mutual_min_out["countries"][c]["welfare_change"] for c in ids},
        },
    }

    validation = {
        "unilateral_can_pay": {
            c: scenarios[f"unilateral_{c}"]["welfare"][c] >= scenarios["baseline"]["welfare"][c] - 1e-9
            for c in ids
        },
        "mutual_max_deval_worse_than_baseline": {
            c: scenarios["mutual_max_devaluation"]["welfare"][c] < scenarios["baseline"]["welfare"][c]
            for c in ids
        },
        "nash_no_worse_than_mutual_max_deval": {
            c: scenarios["nash"]["welfare"][c] >= scenarios["mutual_max_devaluation"]["welfare"][c] - 1e-9
            for c in ids
        },
    }
    return {
        "engine": currency_two_country.ENGINE_ID,
        "converged": converged,
        "nash_fx": cur_fx,
        "unilateral_optimal_fx": {c: unilateral[c]["fx_index"] for c in ids},
        "scenarios": scenarios,
        "validation": validation,
    }


def main():
    result = solve()
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
