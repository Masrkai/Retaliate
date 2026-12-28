"""Two-country Nash / optimal-tariff benchmark (M1, docs/training.md 2).

Method: dense-grid best responses over the shared engine payoff
(tradewar/engine/two_country.py, the single payoff source). Each
country's unilateral optimum is its best response to a zero partner
tariff. The Nash equilibrium is the fixed point of simultaneous
iterated best responses starting from free trade, with deterministic
smallest-tariff tie-breaking. Grid resolution, convergence tolerance,
and iteration cap live in configs/benchmark/two_country_nash.json.

Validation predicates (Mechanics 5.8): a unilateral optimum tariff is
positive and pays against a passive partner, while at the mutual Nash
equilibrium both sides are worse off than at free trade, and neither
side can gain by deviating to zero or to the ceiling against the
partner's Nash tariff.
"""
import json
import sys
from pathlib import Path

from tradewar.engine.two_country import compute_outcomes, country_ids, load_config

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BENCHMARK_CONFIG = REPO_ROOT / "configs" / "benchmark" / "two_country_nash.json"


def load_benchmark_config(path=None):
    with open(path or DEFAULT_BENCHMARK_CONFIG) as f:
        return json.load(f)


def load_engine_config(benchmark_cfg):
    engine_path = Path(benchmark_cfg["engine_config"])
    if not engine_path.is_absolute():
        engine_path = REPO_ROOT / engine_path
    return load_config(engine_path)


def _grid(ceiling, step):
    values = []
    value = 0.0
    while value <= ceiling + 1e-12:
        values.append(round(value, 10))
        value += step
    if values[-1] < ceiling:
        values.append(ceiling)
    return values


class _Solver:
    def __init__(self, cfg, bench_cfg):
        self.cfg = cfg
        ids = country_ids(cfg)
        if len(ids) != 2:
            raise ValueError("Nash benchmark requires exactly two countries")
        self.a, self.b = ids
        self.ceiling = float(cfg["tariff_ceiling"])
        self.grid = _grid(self.ceiling, float(bench_cfg["grid_step"]))
        self.tolerance = float(bench_cfg["tolerance"])
        self.max_iterations = int(bench_cfg["max_iterations"])

    def outcomes(self, tariff_a, tariff_b):
        tariffs = {self.a: {self.b: tariff_a}, self.b: {self.a: tariff_b}}
        return compute_outcomes(tariffs, self.cfg)

    def welfare(self, country, tariff_a, tariff_b):
        return self.outcomes(tariff_a, tariff_b)["countries"][country][
            "welfare_change"
        ]

    def best_response(self, country, partner_tariff):
        best_tariff = 0.0
        best_welfare = None
        for own in self.grid:
            if country == self.a:
                welfare = self.welfare(country, own, partner_tariff)
            else:
                welfare = self.welfare(country, partner_tariff, own)
            if best_welfare is None or welfare > best_welfare:
                best_tariff = own
                best_welfare = welfare
        return best_tariff

    def scenario(self, tariff_a, tariff_b):
        outcomes = self.outcomes(tariff_a, tariff_b)
        return {
            "tariffs": {self.a: tariff_a, self.b: tariff_b},
            "welfare": {
                cid: data["welfare_change"]
                for cid, data in outcomes["countries"].items()
            },
            "welfare_pct_gdp": {
                cid: data["welfare_pct_gdp"]
                for cid, data in outcomes["countries"].items()
            },
            "world_trade_index": outcomes["world_trade_index"],
        }


def solve(engine_cfg, bench_cfg):
    solver = _Solver(engine_cfg, bench_cfg)
    a, b, ceiling = solver.a, solver.b, solver.ceiling

    unilateral = {a: solver.best_response(a, 0.0), b: solver.best_response(b, 0.0)}

    tariffs = {a: 0.0, b: 0.0}
    converged = False
    iterations = 0
    for iterations in range(1, solver.max_iterations + 1):
        new_tariffs = {
            a: solver.best_response(a, tariffs[b]),
            b: solver.best_response(b, tariffs[a]),
        }
        shift = max(abs(new_tariffs[a] - tariffs[a]), abs(new_tariffs[b] - tariffs[b]))
        tariffs = new_tariffs
        if shift <= solver.tolerance:
            converged = True
            break

    scenarios = {
        "free_trade": solver.scenario(0.0, 0.0),
        f"unilateral_{a}": solver.scenario(unilateral[a], 0.0),
        f"unilateral_{b}": solver.scenario(0.0, unilateral[b]),
        "nash": solver.scenario(tariffs[a], tariffs[b]),
        "mutual_max": solver.scenario(ceiling, ceiling),
    }

    def welfare_at(scenario, country):
        return scenarios[scenario]["welfare"][country]

    validation = {
        "unilateral_optimum_positive": {
            a: unilateral[a] > 0.0,
            b: unilateral[b] > 0.0,
        },
        "unilateral_gain_positive": {
            a: welfare_at(f"unilateral_{a}", a) > welfare_at("free_trade", a),
            b: welfare_at(f"unilateral_{b}", b) > welfare_at("free_trade", b),
        },
        "mutual_nash_worse_than_free_trade": {
            cid: welfare_at("nash", cid) < welfare_at("free_trade", cid)
            for cid in (a, b)
        },
        "nash_is_best_response": {
            a: abs(solver.best_response(a, tariffs[b]) - tariffs[a]) <= solver.tolerance,
            b: abs(solver.best_response(b, tariffs[a]) - tariffs[b]) <= solver.tolerance,
        },
        "max_tariffs_worse_than_nash": {
            cid: welfare_at("mutual_max", cid) < welfare_at("nash", cid)
            for cid in (a, b)
        },
    }

    return {
        "engine": "two_country_one_sector",
        "countries": [a, b],
        "grid_step": float(bench_cfg["grid_step"]),
        "tolerance": solver.tolerance,
        "converged": converged,
        "iterations": iterations,
        "unilateral_optimal_tariffs": unilateral,
        "nash_tariffs": tariffs,
        "scenarios": scenarios,
        "validation": validation,
    }


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    bench_cfg = load_benchmark_config(argv[0] if argv else None)
    result = solve(load_engine_config(bench_cfg), bench_cfg)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
