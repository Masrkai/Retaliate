"""M1 exit tests: the two-country engine matches the Nash benchmark.

The benchmark solver and these tests share the engine payoff (the
single source in tradewar/engine/two_country.py); the checks here are
the validation predicates of docs/components/game_mechanics.md 5.8
and docs/training.md section 2, plus an independent coarse-grid
best-response recomputation against the engine.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from tradewar.benchmark import nash
from tradewar.engine import two_country

BENCH = nash.load_benchmark_config()
CFG = nash.load_engine_config(BENCH)
RESULT = nash.solve(CFG, BENCH)


def welfare(country, a_on_b, b_on_a):
    tariffs = {"A": {"B": a_on_b}, "B": {"A": b_on_a}}
    return two_country.compute_outcomes(tariffs, CFG)["countries"][country][
        "welfare_change"
    ]


def coarse_best_response(country, partner_tariff):
    best_tariff, best_welfare = 0.0, None
    tariff = 0.0
    while tariff <= CFG["tariff_ceiling"] + 1e-9:
        value = welfare(
            country,
            tariff if country == "A" else partner_tariff,
            partner_tariff if country == "A" else tariff,
        )
        if best_welfare is None or value > best_welfare:
            best_tariff, best_welfare = tariff, value
        tariff += 0.005
    return best_tariff


class TestNashBenchmark(unittest.TestCase):
    def test_solver_converged_and_validation_predicates(self):
        self.assertTrue(RESULT["converged"])
        for check, per_country in RESULT["validation"].items():
            for country, passed in per_country.items():
                self.assertTrue(passed, f"{check} failed for {country}")

    def test_nash_matches_unilateral_optima(self):
        # Best responses are separable in this payoff, so the Nash
        # fixed point equals each side's unilateral optimum.
        for cid in ("A", "B"):
            self.assertAlmostEqual(
                RESULT["nash_tariffs"][cid],
                RESULT["unilateral_optimal_tariffs"][cid],
                delta=BENCH["tolerance"] + BENCH["grid_step"],
            )
            self.assertGreater(RESULT["nash_tariffs"][cid], 0.0)
            self.assertLess(RESULT["nash_tariffs"][cid], CFG["tariff_ceiling"])

    def test_engine_best_response_matches_benchmark(self):
        nash_tariffs = RESULT["nash_tariffs"]
        for country, partner in (("A", "B"), ("B", "A")):
            expected = coarse_best_response(country, nash_tariffs[partner])
            self.assertAlmostEqual(
                expected,
                nash_tariffs[country],
                delta=0.01,
                msg=f"engine best response for {country} disagrees with benchmark",
            )

    def test_mutual_nash_worse_than_free_trade_but_unilateral_pays(self):
        scenarios = RESULT["scenarios"]
        for cid in ("A", "B"):
            self.assertLess(scenarios["nash"]["welfare"][cid], 0.0)
            self.assertGreater(
                scenarios[f"unilateral_{cid}"]["welfare"][cid], 0.0
            )
            # Degenerate max-tariffs-everywhere is not optimal either.
            self.assertLess(
                scenarios["mutual_max"]["welfare"][cid],
                scenarios["nash"]["welfare"][cid],
            )

    def test_larger_country_hurt_less_as_share_of_gdp(self):
        pct = RESULT["scenarios"]["nash"]["welfare_pct_gdp"]
        self.assertGreater(pct["A"], pct["B"])


if __name__ == "__main__":
    unittest.main()
