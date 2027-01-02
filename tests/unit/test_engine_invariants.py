"""HARD tier: engine invariants that must never fail (docs/testing.md).

These pin the accounting and bounds the design promises in
docs/components/game_mechanics.md sections 5.2-5.8 (global pass-through,
constant-elasticity volume floored at zero, welfare = consumer + producer
+ revenue with no separate terms-of-trade term) and 5.1 (capital costs
clamped at the cap, approval clamped to 0-100). A failure here is always
a bug - never a calibration disagreement. Calibration magnitudes live in
tests/balance/ (hard controlled cases) and the advisory tier, not here.
"""
import copy
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from tradewar.engine import multi_country

REPO = Path(__file__).resolve().parents[2]
STYLIZED = REPO / "configs" / "world" / "stylized_world.json"
REAL = REPO / "configs" / "world" / "real_world_2023.json"

NONNEGATIVE_KEYS = (
    "consumer_loss", "producer_gain", "diverted_producer_gain",
    "imported_input_cost", "export_producer_loss", "tariff_revenue",
    "diverted_volume", "domestic_diverted_volume",
    "export_restricted_volume", "unmet_demand", "transshipped_volume",
    "seized_volume",
)


def zero_tariffs(cfg):
    return {
        i: {j: {s: 0.0 for s in multi_country.sector_ids(cfg)}
            for j in multi_country.country_ids(cfg)}
        for i in multi_country.country_ids(cfg)
    }


def full_tariffs(cfg, level):
    tariffs = zero_tariffs(cfg)
    for i in tariffs:
        for j in tariffs[i]:
            if i != j:
                for s in tariffs[i][j]:
                    tariffs[i][j][s] = level
    return tariffs


class TestShippedConfigs(unittest.TestCase):
    def test_both_shipped_configs_validate_and_initialise(self):
        # Why: both configs are committed inputs (stylized playable default,
        # real 2023 BACI calibration). If either stops validating, every
        # downstream system (Godot bridge, JAX env, training) breaks at load.
        for path in (STYLIZED, REAL):
            with self.subTest(config=path.name):
                cfg = multi_country.load_config(path)
                state = multi_country.initial_state(cfg)
                self.assertEqual(state["schema_version"], multi_country.SCHEMA_VERSION)
                self.assertEqual(len(multi_country.country_ids(cfg)), 8)

    def test_default_config_is_the_stylized_one(self):
        # Why: docs/tasks.md M9 - the D8 switch gate (TRAINS) was not met, so
        # the stylized config remains the playable default. Changing the
        # default is a deliberate milestone decision, not a refactor side
        # effect. Removal condition: docs/testing.md, KNOWN-2.
        self.assertEqual(multi_country.DEFAULT_CONFIG, STYLIZED)


class TestOutcomeAccounting(unittest.TestCase):
    def setUp(self):
        self.cfg = multi_country.load_config()

    def test_free_trade_is_the_baseline(self):
        # Why: Mechanics 5.3/5.8 - zero tariffs mean zero price factors, so
        # every component is zero and post flows equal baseline flows. This
        # is the anchor every other outcome is measured against.
        out = multi_country.compute_outcomes(zero_tariffs(self.cfg), self.cfg)
        flows = multi_country.baseline_flows(self.cfg)
        self.assertAlmostEqual(out["world_trade_index"], 100.0)
        self.assertAlmostEqual(out["world_trade_volume"], out["baseline_world_trade_volume"])
        for cid, country in out["countries"].items():
            for key in NONNEGATIVE_KEYS:
                self.assertEqual(country[key], 0.0, f"{cid}.{key} at free trade")
            self.assertEqual(country["welfare_change"], 0.0, cid)
        for i in out["trade_flows"]:
            for j in out["trade_flows"][i]:
                for s in out["trade_flows"][i][j]:
                    self.assertAlmostEqual(out["trade_flows"][i][j][s], flows[i][j][s])

    def test_welfare_decomposition_identity(self):
        # Why: Mechanics 5.8 - welfare is consumer + producer (+diverted)
        # - inputs - export losses + revenue, with NO separate terms-of-trade
        # term (double-counting rule). If a future term is added it must be
        # added here deliberately, with a docs change first.
        out = multi_country.compute_outcomes(full_tariffs(self.cfg, 0.5), self.cfg)
        for cid, c in out["countries"].items():
            expected = (
                -c["consumer_loss"] + c["producer_gain"] + c["diverted_producer_gain"]
                - c["imported_input_cost"] - c["export_producer_loss"] + c["tariff_revenue"]
            )
            self.assertAlmostEqual(c["welfare_change"], expected, places=6, msg=cid)

    def test_sector_components_sum_to_country_components(self):
        # Why: sector detail feeds the Godot sector panel and advisor news.
        # If sector and country totals drift apart, the UI explains a
        # different game than the engine plays.
        out = multi_country.compute_outcomes(full_tariffs(self.cfg, 0.75), self.cfg)
        for cid, c in out["countries"].items():
            for key in ("consumer_loss", "producer_gain", "diverted_producer_gain",
                        "tariff_revenue", "export_producer_loss"):
                sector_sum = sum(sec[key] for sec in c["sectors"].values())
                self.assertAlmostEqual(sector_sum, c[key], places=6, msg=f"{cid}.{key}")

    def test_reward_components_sum_to_equal_weight_reward(self):
        # Why: the reward definition (Mechanics, Reward design) is a sum of
        # named components; components are logged separately so weights can
        # change without touching agent code. The equal-weight sum must
        # always equal the sum of its parts.
        out = multi_country.compute_outcomes(full_tariffs(self.cfg, 0.25), self.cfg)
        for cid, c in out["countries"].items():
            self.assertAlmostEqual(
                c["reward_equal_weight"], sum(c["reward_components"].values()), places=9, msg=cid
            )

    def test_legacy_baseline_flows_conserve_openness_for_every_importer(self):
        # Why: the legacy derivation F = GDP * openness * share * mix must
        # sum (incl. ROW) to GDP*openness for every importer - the measured
        # baseline_flows_bn path replaces this, it does not rescale it
        # (see test_multi_country_engine.py). The existing test checks USA
        # only; this extends the conservation law to all 8 importers.
        cfg = copy.deepcopy(self.cfg)
        cfg.pop("baseline_flows_bn", None)
        flows = multi_country.baseline_flows(cfg)
        for country in cfg["countries"]:
            total = sum(v for by_j in flows[country["id"]].values() for v in by_j.values())
            self.assertAlmostEqual(total, country["gdp"] * country["openness"], places=4, msg=country["id"])


class TestBoundsAndMonotonicity(unittest.TestCase):
    def setUp(self):
        self.cfg = multi_country.load_config()

    def test_outcomes_stay_finite_and_nonnegative_at_ceiling_tariffs(self):
        # Why: Mechanics 5.3 floors volume at zero; border_factor floors at
        # zero too. At the 100% ceiling on every cell, nothing may go
        # negative or non-finite - the UI and JAX reward read these numbers
        # directly. Checked on both shipped configs (different calibrations).
        for path in (STYLIZED, REAL):
            cfg = multi_country.load_config(path)
            out = multi_country.compute_outcomes(
                full_tariffs(cfg, float(cfg["tariff_ceiling"])), cfg
            )
            with self.subTest(config=path.name):
                self.assertTrue(math.isfinite(out["world_trade_index"]))
                self.assertGreaterEqual(out["world_trade_volume"], 0.0)
                self.assertLessEqual(out["world_trade_index"], 100.0 + 1e-6)
                for i, by_j in out["trade_flows"].items():
                    for j, by_s in by_j.items():
                        for s, value in by_s.items():
                            self.assertTrue(math.isfinite(value), f"{i}->{j} {s}")
                            self.assertGreaterEqual(value, 0.0, f"{i}->{j} {s}")
                for cid, c in out["countries"].items():
                    self.assertTrue(math.isfinite(c["welfare_change"]), cid)
                    for key in NONNEGATIVE_KEYS:
                        self.assertGreaterEqual(c[key], 0.0, f"{cid}.{key}")

    def test_bilateral_volume_is_monotone_in_own_tariff(self):
        # Why: Mechanics 5.3 - quantity = flow * (1 + phi*t)^-elasticity is
        # decreasing in t before diversion. Diversion can only add flow to
        # OTHER cells, never back into the tariffed cell, so the tariffed
        # cell itself must be non-increasing across the whole tier range.
        levels = [0.0, 0.05, 0.10, 0.25, 0.50, 1.0]
        volumes = []
        for level in levels:
            tariffs = zero_tariffs(self.cfg)
            tariffs["USA"]["CHN"]["electronics"] = level
            out = multi_country.compute_outcomes(tariffs, self.cfg)
            volumes.append(out["trade_flows"]["USA"]["CHN"]["electronics"])
        for before, after in zip(volumes, volumes[1:]):
            self.assertLessEqual(after, before + 1e-9)
        self.assertLess(volumes[-1], volumes[0])

    def test_world_trade_index_never_exceeds_baseline_and_falls_at_ceiling(self):
        # Why: a unilateral tariff displaces demand; at most the
        # non-domestic share reappears as third-country/ROW flow, so world
        # volume cannot exceed the free-trade baseline at any tariff level
        # (guards diversion double-counting), and at the ceiling it must be
        # strictly below baseline. Endpoint-only: intermediate levels pass
        # through capacity caps whose binding regime can shift, so the
        # hard invariant is the bound, not strict step-by-step monotonicity.
        levels = (0.0, 0.1, 0.25, 0.5, 1.0)
        indices = []
        for level in levels:
            tariffs = zero_tariffs(self.cfg)
            for s in multi_country.sector_ids(self.cfg):
                tariffs["USA"]["CHN"][s] = level
            out = multi_country.compute_outcomes(tariffs, self.cfg)
            indices.append(out["world_trade_index"])
            self.assertLessEqual(out["world_trade_index"], 100.0 + 1e-9, f"level={level}")
        self.assertLess(indices[-1], indices[0])

    def test_baseline_tariff_above_ceiling_is_clamped_not_rejected(self):
        # Why: _clamp_level (Mechanics 5.1 ceiling) clamps config-supplied
        # baseline tariffs rather than rejecting the config - a measured
        # TRAINS cell above the design ceiling must not make the world
        # unloadable. Contrast with validate_config, which rejects negative.
        cfg = copy.deepcopy(self.cfg)
        cfg["baseline_tariffs"] = {"USA": {"CHN": {"electronics": 2.0}}}
        tariffs = multi_country.initial_tariffs(cfg)
        self.assertEqual(tariffs["USA"]["CHN"]["electronics"], float(cfg["tariff_ceiling"]))

    def test_meters_stay_in_bounds_after_broad_war_turns(self):
        # Why: approval is clamped to 0-100 and capital to [0, cap] in
        # end_turn (Mechanics 5.8/5.1) - the Godot meters and the terminal
        # checks assume these bounds invariantly, including under sustained
        # max-tariff turns where approval collapses toward zero.
        cfg = copy.deepcopy(self.cfg)
        cfg["shocks"] = dict(cfg.get("shocks") or {}, enabled=False)
        state = multi_country.initial_state(cfg)
        cap = float(cfg["political_capital"]["cap"])
        for _ in range(6):
            state["tariffs"] = full_tariffs(cfg, 1.0)
            multi_country.end_turn(state, {}, cfg, agent_actions={})
            for cid in multi_country.country_ids(cfg):
                self.assertGreaterEqual(state["approval"][cid], 0.0, cid)
                self.assertLessEqual(state["approval"][cid], 100.0, cid)
                self.assertGreaterEqual(state["political_capital"][cid], 0.0, cid)
                self.assertLessEqual(state["political_capital"][cid], cap, cid)


if __name__ == "__main__":
    unittest.main()
