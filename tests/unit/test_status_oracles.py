"""HARD + KNOWN-1 refinement (round 2): oracles, mock status, parameter sync.

Three status claims get pinned here:

1. Parity: multi_country with a symmetric two-country/one-sector config
   (ROW share zeroed) reproduces the M1 two_country payoff component by
   component - the module-header claim that multi "generalizes" M1 and
   reduces to it for a single partner. World volume/index also match
   because with no third supplier there is nowhere for diversion to add
   volume: the remainder vanishes in both engines.
2. Nash boundary refinement of KNOWN-1: validation predicates hold at
   pass-through 0.8 and 0.85 and break at 0.9, 0.95, 1.0 in exactly three
   predicate groups (unilateral optimum positive/gain, mutual Nash worse
   than free trade); nash_is_best_response still holds at 1.0 because the
   fixed point is trivially free trade. Solver is fast (~0.1s/solve), so
   this stays in the default run.
3. Mock engine status: the M0 spike is not the production economy - no
   outcomes/schema/capital state, an explicit terms-of-trade term that
   Mechanics 5.8 forbids in the real engine, and retaliation embedded in
   the engine itself rather than emergent from agents.

Parameter sync asserts docs/parameters.md section 1 starting points equal
the shipped stylized/two-country config values, so a silent calibration
edit fails here instead of drifting from the single source of truth.
KNOWN-5 already pins four globals; this extends coverage to every other
numeric row of section 1 that has a config home.
"""
import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

REPO = Path(__file__).resolve().parents[2]


def _multi_cfg_from_two_country(two_cfg):
    """Map the M1 calibration onto a multi_country config (ROW share 0).

    domestic_output/gdp is 0.3 for both M1 countries, so the global
    domestic_output_share_of_gdp reproduces both domestic outputs.
    """
    countries = []
    for c in two_cfg["countries"]:
        partner = [o for o in two_cfg["countries"] if o["id"] != c["id"]][0]
        flow = float(c["imports_from"][partner["id"]])
        countries.append({
            "id": c["id"], "name": c["name"], "gdp": float(c["gdp"]),
            "openness": flow / float(c["gdp"]),
            "output_share": {"manufacturing": 1.0},
            "export_mix": {"manufacturing": 1.0},
            "lobbying": {"manufacturing": 1.0},
            "import_shares": {partner["id"]: 1.0, "ROW": 0.0},
        })
    return {
        "schema_version": 1, "seed": 1,
        "pass_through": two_cfg["pass_through"],
        "trade_elasticity": two_cfg["trade_elasticity"],
        "imported_input_share": two_cfg["imported_input_share"],
        "domestic_diversion_share": two_cfg["domestic_diversion_share"],
        "domestic_output_share_of_gdp": 0.3,
        "tariff_ceiling": two_cfg["tariff_ceiling"],
        "tier_steps": {"low": 0.05, "medium": 0.15, "high": 0.25},
        "action_budget": 4,
        "political_capital": {"cap": 100.0, "start": 100.0, "regen_per_turn": 20.0,
                              "costs": {"low": 5.0, "medium": 10.0, "high": 15.0}},
        "approval": {"start": 50.0, "baseline": 50.0, "drift_back": 0.1,
                     "price_weight": 0.6, "employment_weight": 0.4},
        "reward": {"collapse_threshold": 0.5, "collapse_penalty": 1.0},
        "sectors": [{"id": "manufacturing", "name": "Manufacturing"}],
        "row_export_mix": {"manufacturing": 1.0},
        "countries": countries,
    }


class TestTwoCountryParity(unittest.TestCase):
    def test_multi_reduces_to_two_country_payoff(self):
        from tradewar.engine import multi_country, two_country

        two_cfg = two_country.load_config()
        multi_cfg = _multi_cfg_from_two_country(two_cfg)
        multi_country.validate_config(multi_cfg)
        cases = [(0.0, 0.0), (0.25, 0.0), (0.0, 0.4), (0.3, 0.2), (1.0, 1.0)]
        for ta, tb in cases:
            with self.subTest(tariffs=(ta, tb)):
                two = two_country.compute_outcomes(
                    {"A": {"B": ta}, "B": {"A": tb}}, two_cfg)
                multi = multi_country.compute_outcomes(
                    {"A": {"B": {"manufacturing": ta}},
                     "B": {"A": {"manufacturing": tb}}}, multi_cfg)
                self.assertAlmostEqual(
                    multi["world_trade_volume"], two["world_trade_volume"], places=6)
                self.assertAlmostEqual(
                    multi["world_trade_index"], two["world_trade_index"], places=9)
                for cid in ("A", "B"):
                    for key in ("consumer_loss", "producer_gain",
                                "imported_input_cost", "export_producer_loss",
                                "tariff_revenue", "welfare_change", "welfare_pct_gdp"):
                        self.assertAlmostEqual(
                            multi["countries"][cid][key],
                            two["countries"][cid][key], places=6, msg=f"{cid}.{key}")


class TestNashPassThroughSweep(unittest.TestCase):
    def _solve(self, pass_through):
        from tradewar.benchmark import nash

        bench = nash.load_benchmark_config()
        cfg = copy.deepcopy(nash.load_engine_config(bench))
        cfg["pass_through"] = pass_through
        return nash.solve(cfg, bench), bench

    @staticmethod
    def _bad_groups(result):
        bad = []
        for group, checks in result["validation"].items():
            values = checks.values() if isinstance(checks, dict) else [checks]
            if not all(values):
                bad.append(group)
        return bad

    def test_validation_holds_at_0_8_and_0_85(self):
        for value in (0.8, 0.85):
            result, _ = self._solve(value)
            with self.subTest(pass_through=value):
                self.assertTrue(result["converged"])
                self.assertEqual(self._bad_groups(result), [])

    def test_validation_breaks_at_0_9_and_above_in_named_groups(self):
        # Why: KNOWN-1 pins only the 0.8/1.0 corners. The sweep shows the
        # break starts at 0.9 (exporter absorption (1-phi) shrinks enough
        # that unilateral optima collapse to ~0) and that the fixed-point
        # predicate itself still holds - the equilibrium is free trade,
        # which trivially is a best response to itself.
        expected_bad = {
            "unilateral_optimum_positive",
            "unilateral_gain_positive",
            "mutual_nash_worse_than_free_trade",
        }
        for value in (0.9, 0.95, 1.0):
            result, _ = self._solve(value)
            with self.subTest(pass_through=value):
                self.assertEqual(set(self._bad_groups(result)), expected_bad)
                self.assertTrue(result["validation"]["nash_is_best_response"]["A"])
                self.assertTrue(result["validation"]["nash_is_best_response"]["B"])


class TestMockEngineStatus(unittest.TestCase):
    def test_mock_state_is_spike_shaped_not_production_shaped(self):
        # Why: the mock is a fallback spike (README M0). Its state carries
        # none of the production contract (no schema_version, outcomes,
        # political capital, reserves, deals) - code that assumes the v3
        # shape must never be pointed at the mock, and this pin keeps the
        # divergence explicit instead of accidental.
        from tradewar.engine import mock_engine, multi_country

        mock_cfg = mock_engine.load_config()
        mock_state = mock_engine.initial_state(mock_cfg)
        for key in ("schema_version", "outcomes", "political_capital",
                    "reserves", "deals", "membership", "engine"):
            self.assertNotIn(key, mock_state)
        self.assertEqual(mock_state["metrics"]["USA"]["gdp_index"], 100.0)
        self.assertEqual(mock_state["metrics"]["USA"]["approval"], 50.0)
        self.assertNotEqual(mock_engine.DEFAULT_CONFIG, multi_country.DEFAULT_CONFIG)
        self.assertEqual(multi_country.DEFAULT_CONFIG.name, "stylized_world.json")

    def test_mock_metrics_have_explicit_terms_of_trade_term(self):
        # Why: Mechanics 5.8 forbids a separate terms-of-trade term in the
        # real engine (double counting). The mock deliberately includes
        # one (coefficients.terms_of_trade_gain): foreign tariffs on you
        # RAISE your mock gdp_index. Pinning the divergence explains why
        # mock metrics must never be compared with multi_country welfare.
        from tradewar.engine import mock_engine

        cfg = mock_engine.load_config()
        state = mock_engine.initial_state(cfg)
        for sector in state["tariffs"]["CHN"]["USA"]:
            state["tariffs"]["CHN"]["USA"][sector] = 0.5
        mock_engine.compute_metrics(state, cfg)
        self.assertGreater(state["metrics"]["USA"]["gdp_index"], 100.0)
        self.assertGreater(float(cfg["coefficients"]["terms_of_trade_gain"]), 0.0)


class TestParameterSync(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tradewar.engine import multi_country, two_country

        cls.cfg = multi_country.load_config()
        cls.two = two_country.load_config()

    def test_stylized_config_matches_parameters_section_1(self):
        cfg = self.cfg
        self.assertEqual(len(cfg["countries"]), 8)
        self.assertEqual(len(cfg["sectors"]), 5)
        self.assertEqual(cfg["action_budget"], 4)
        self.assertEqual(cfg["tariff_ceiling"], 1.0)
        self.assertEqual(cfg["pass_through"], 0.8)
        self.assertEqual(cfg["trade_elasticity"], 3.0)
        self.assertEqual(cfg["imported_input_share"], 0.3)
        self.assertEqual(cfg["domestic_output_share_of_gdp"], 0.3)
        self.assertEqual(cfg["domestic_diversion_share"], 0.4)
        self.assertEqual(cfg["tier_steps"], {"low": 0.05, "medium": 0.15, "high": 0.25})
        self.assertEqual(cfg["approval"]["start"], 50.0)
        self.assertEqual(cfg["approval"]["baseline"], 50.0)
        self.assertEqual(cfg["approval"]["drift_back"], 0.10)
        self.assertEqual(cfg["approval"]["price_weight"], 0.6)
        self.assertEqual(cfg["approval"]["employment_weight"], 0.4)
        cap = cfg["political_capital"]
        self.assertEqual((cap["cap"], cap["start"], cap["regen_per_turn"]), (100.0, 100.0, 20.0))
        self.assertEqual(cap["costs"], {"low": 5.0, "medium": 10.0, "high": 15.0})
        self.assertEqual(cfg["reward"], {"collapse_threshold": 0.5, "collapse_penalty": 1.0})

    def test_mechanism_blocks_match_parameters_section_1(self):
        cfg = self.cfg
        self.assertEqual(cfg["deal"]["duration_turns"], 8)
        self.assertEqual(cfg["deal"]["propose_cost"], 10.0)
        self.assertEqual(cfg["deal"]["exemption_cost"], 10.0)
        self.assertEqual(cfg["deal"]["credibility"],
                         {"start": 0.5, "kept": 0.05, "broken": 0.15, "drift": 0.05})
        self.assertEqual(cfg["subsidy"]["duration_turns"], 4)
        self.assertEqual(cfg["subsidy"]["boost"], {"low": 0.02, "medium": 0.05, "high": 0.10})
        self.assertEqual(cfg["subsidy"]["debit_gdp_fraction"],
                         {"low": 0.005, "medium": 0.01, "high": 0.02})
        self.assertEqual(cfg["subsidy"]["costs"], {"low": 10.0, "medium": 15.0, "high": 20.0})
        self.assertEqual(cfg["dispute"], {"cost": 5.0, "pressure": 1.0, "decay": 0.5})
        for bloc in cfg["blocs"]:
            self.assertEqual(bloc["internal_rate"], 0.0)
        self.assertEqual(cfg["bloc"], {"join_cost": 15.0, "leave_cost": 15.0,
                                       "rejoin_cooldown_turns": 4})
        self.assertEqual(cfg["export_control"]["steps"],
                         {"low": 0.25, "medium": 0.5, "high": 1.0})
        self.assertEqual(cfg["remedy"], {"delay_turns": 3, "pressure_threshold": 0.1,
                                         "duration_turns": 4, "cost_factor": 0.5})
        self.assertEqual(cfg["capacity"], {"headroom_fraction": 3.0})
        self.assertEqual(cfg["transshipment"],
                         {"enabled": True, "premium": 0.1, "seizure_fraction": 0.25})

    def test_shock_specs_match_parameters_section_1(self):
        shocks = self.cfg["shocks"]
        self.assertTrue(shocks["enabled"])
        self.assertEqual(shocks["probability_per_turn"], 0.1)
        self.assertEqual(shocks["cooldown_turns"], 4)
        self.assertEqual(shocks["kinds"], {
            "commodity_price_spike": {"magnitude": 0.10, "duration_turns": 2},
            "supply_chain_disruption": {"magnitude": 0.10, "duration_turns": 3},
            "currency_swing": {"magnitude": 0.08, "duration_turns": 2},
            "demand_slump": {"magnitude": 0.05, "duration_turns": 3},
        })

    def test_two_country_config_mirrors_the_same_globals(self):
        # Why: two_country_one_sector.json's own comment promises its
        # globals mirror parameters.md section 1. A recalibration must
        # update both configs together or the Nash oracle stops being the
        # same economy as the production engine at n=2 (parity test above).
        for key in ("pass_through", "trade_elasticity", "imported_input_share",
                    "domestic_diversion_share", "tariff_ceiling"):
            self.assertEqual(self.two[key], self.cfg[key], key)

    def test_lobbying_weights_normalized_mean_one(self):
        # Why: Mechanics 5.6 - lobbying multipliers are mean-normalized to
        # 1 per country regardless of authored values. (Authored raw range
        # in the shipped config is 0.2-1.6; parameters.md's 0.5-2.0 row
        # describes the authored tier range, drift noted in findings.)
        from tradewar.engine import multi_country

        for cid in multi_country.country_ids(self.cfg):
            weights = multi_country.lobbying_weights(self.cfg, cid)
            self.assertAlmostEqual(
                sum(weights.values()) / len(weights), 1.0, places=12, msg=cid)
            self.assertTrue(all(0.0 < w <= 2.0 for w in weights.values()), cid)


if __name__ == "__main__":
    unittest.main()
