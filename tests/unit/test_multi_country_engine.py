"""Unit tests for the M2 selected-actor engine (stdlib unittest)."""
import copy
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from tradewar.engine import multi_country

CFG = multi_country.load_config()
ACTORS = multi_country.country_ids(CFG)
SECTORS = multi_country.sector_ids(CFG)


def all_cells(actor, partner, level):
    return {actor: {partner: {s: level for s in SECTORS}}}


def merge_tariffs(*parts):
    tariffs = {i: {j: {s: 0.0 for s in SECTORS} for j in ACTORS} for i in ACTORS}
    for part in parts:
        for actor, partners in part.items():
            for partner, sectors in partners.items():
                tariffs[actor][partner].update(sectors)
    return tariffs


class TestMultiCountryEngine(unittest.TestCase):
    def test_initial_state(self):
        state = multi_country.initial_state(CFG)
        self.assertEqual(state["engine"], "multi_country_stylized")
        self.assertEqual(state["actors"], ACTORS)
        self.assertEqual(state["sectors"], SECTORS)
        self.assertEqual(len(ACTORS), 8)
        self.assertEqual(len(SECTORS), 5)
        self.assertEqual(state["turn"], 1)
        for cid in ACTORS:
            self.assertEqual(state["approval"][cid], 50.0)
            self.assertEqual(state["political_capital"][cid], 100.0)
            self.assertEqual(state["outcomes"]["countries"][cid]["welfare_change"], 0.0)
            self.assertEqual(state["metrics"][cid]["gdp_index"], 100.0)
        self.assertAlmostEqual(state["outcomes"]["world_trade_index"], 100.0)

    def test_baseline_flows_match_openness(self):
        flows = multi_country.baseline_flows(CFG)
        usa_total = sum(
            value for sectors in flows["USA"].values() for value in sectors.values()
        )
        self.assertAlmostEqual(usa_total, 27000.0 * 0.14, places=6)
        self.assertIn("ROW", flows["USA"])

    def test_measured_baseline_flows_bn_override_derivation(self):
        cfg = copy.deepcopy(CFG)
        cfg["baseline_flows_bn"] = {"USA": {"CAN": {"energy": 10.0}}}
        multi_country.validate_config(cfg)
        flows = multi_country.baseline_flows(cfg)
        self.assertEqual(flows["USA"]["CAN"]["energy"], 10.0)
        # Dense zero-fill: unlisted cells and exporters are 0.0, and the
        # measured matrix replaces (not rescales) the legacy derivation.
        self.assertEqual(flows["USA"]["CAN"]["electronics"], 0.0)
        self.assertEqual(flows["USA"]["ROW"]["energy"], 0.0)
        self.assertEqual(flows["CAN"]["USA"]["energy"], 0.0)
        self.assertEqual(flows["CHN"]["USA"]["agri_food"], 0.0)

    def test_baseline_flows_bn_validation_rejects_bad_cells(self):
        bad_matrices = [
            {"USA": {"CAN": {"unknown_sector": 1.0}}},
            {"USA": {"CAN": {"energy": -1.0}}},
            {"USA": {"USA": {"energy": 1.0}}},
            {"XXX": {"CAN": {"energy": 1.0}}},
            {"USA": {"XXX": {"energy": 1.0}}},
        ]
        for bad in bad_matrices:
            cfg = copy.deepcopy(CFG)
            cfg["baseline_flows_bn"] = bad
            with self.assertRaises(ValueError):
                multi_country.validate_config(cfg)

    def test_initial_state_carries_baseline_flows(self):
        state = multi_country.initial_state(CFG)
        flows = multi_country.baseline_flows(CFG)
        self.assertEqual(state["baseline_flows"], flows)
        self.assertGreater(state["baseline_flows"]["USA"]["CHN"]["electronics"], 0.0)

    def test_set_tariff_queues_with_cost_until_end_turn(self):
        state = multi_country.initial_state(CFG)
        multi_country.apply_set_tariff(
            state,
            {"actor": "USA", "partner": "CHN", "sector": "steel_metals", "level": 0.1},
            CFG,
        )
        self.assertEqual(state["pending"]["USA"]["CHN"]["steel_metals"], 0.1)
        self.assertEqual(state["tariffs"]["USA"]["CHN"]["steel_metals"], 0.0)
        self.assertEqual(state["pending_costs"]["USA"], 10.0)
        multi_country.end_turn(state, {}, CFG)
        self.assertEqual(state["turn"], 2)
        self.assertEqual(state["tariffs"]["USA"]["CHN"]["steel_metals"], 0.1)
        self.assertEqual(state["pending"], {})
        self.assertGreater(state["outcomes"]["countries"]["USA"]["tariff_revenue"], 0.0)
        self.assertLess(state["outcomes"]["world_trade_index"], 100.0)

    def test_capital_budget_and_validation(self):
        state = multi_country.initial_state(CFG)
        for partner in ("CHN", "EU"):
            for sector in ("energy", "steel_metals"):
                if partner == "EU" and sector == "steel_metals":
                    continue
                multi_country.apply_set_tariff(
                    state,
                    {"actor": "USA", "partner": partner, "sector": sector, "level": 1.0},
                    CFG,
                )
        # 3 high-tier cells = 45 capital queued; a 4th fits the budget, a 5th does not.
        multi_country.apply_set_tariff(
            state,
            {"actor": "USA", "partner": "EU", "sector": "steel_metals", "level": 0.05},
            CFG,
        )
        with self.assertRaises(ValueError):
            multi_country.apply_set_tariff(
                state,
                {"actor": "USA", "partner": "JPN", "sector": "energy", "level": 0.1},
                CFG,
            )
        with self.assertRaises(ValueError):
            multi_country.apply_set_tariff(
                state,
                {"actor": "USA", "partner": "USA", "sector": "energy", "level": 0.1},
                CFG,
            )
        multi_country.end_turn(state, {}, CFG)
        self.assertEqual(state["political_capital"]["USA"], 100.0 - 45.0 - 5.0 + 20.0)

    def test_requeue_same_cell_replaces_not_stacks_cost(self):
        state = multi_country.initial_state(CFG)

        def set_eu(level):
            multi_country.apply_set_tariff(
                state,
                {"actor": "EU", "partner": "CHN", "sector": "electronics", "level": level},
                CFG,
            )
            return state["pending_costs"].get("EU", 0.0)

        self.assertEqual(set_eu(0.40), 15.0)
        self.assertEqual(set_eu(0.40), 15.0)
        self.assertEqual(set_eu(0.10), 10.0)
        self.assertEqual(set_eu(0.40), 15.0)
        self.assertEqual(set_eu(0.0), 0.0)
        self.assertEqual(state["pending"]["EU"]["CHN"]["electronics"], 0.0)

    def test_turn4_revision_frees_capital_for_new_cell(self):
        # Regression for the Godot turn-4 failure: revising EU->CHN
        # electronics stacked pending costs to 45, so the later EU->IND
        # tariff was rejected and shown as a blank "engine exited 1".
        state = multi_country.initial_state(CFG)
        state["political_capital"]["EU"] = 45.0
        for level in (0.40, 0.10, 0.40):
            multi_country.apply_set_tariff(
                state,
                {"actor": "EU", "partner": "CHN", "sector": "electronics", "level": level},
                CFG,
            )
        self.assertEqual(state["pending_costs"].get("EU", 0.0), 15.0)
        multi_country.apply_set_tariff(
            state,
            {"actor": "EU", "partner": "IND", "sector": "services", "level": 1.0},
            CFG,
        )
        self.assertEqual(state["pending_costs"].get("EU", 0.0), 30.0)
        multi_country.end_turn(state, {}, CFG)
        self.assertEqual(state["political_capital"]["EU"], 35.0)
        self.assertEqual(state["tariffs"]["EU"]["CHN"]["electronics"], 0.40)
        self.assertEqual(state["tariffs"]["EU"]["IND"]["services"], 1.0)
        self.assertEqual(state["pending"], {})
        self.assertEqual(state["pending_costs"], {})

    def test_revision_at_zero_available_uses_refund_credit(self):
        state = multi_country.initial_state(CFG)
        state["political_capital"]["USA"] = 15.0

        def set_usa(partner, level):
            multi_country.apply_set_tariff(
                state,
                {"actor": "USA", "partner": partner, "sector": "steel_metals", "level": level},
                CFG,
            )

        set_usa("CHN", 0.40)
        self.assertEqual(state["pending_costs"].get("USA", 0.0), 15.0)
        # Available is now 0, but revising the same cell is net-free.
        set_usa("CHN", 1.0)
        self.assertEqual(state["pending_costs"].get("USA", 0.0), 15.0)
        # Cancelling the pending cell refunds it instead of trapping the player.
        set_usa("CHN", 0.0)
        self.assertEqual(state["pending_costs"].get("USA", 0.0), 0.0)
        set_usa("EU", 0.05)
        self.assertEqual(state["pending_costs"].get("USA", 0.0), 5.0)

    def test_failed_set_tariff_leaves_state_unchanged(self):
        state = multi_country.initial_state(CFG)
        state["political_capital"]["USA"] = 10.0
        multi_country.apply_set_tariff(
            state,
            {"actor": "USA", "partner": "CHN", "sector": "steel_metals", "level": 0.10},
            CFG,
        )
        before = copy.deepcopy(state)
        with self.assertRaises(ValueError):
            multi_country.apply_set_tariff(
                state,
                {"actor": "USA", "partner": "EU", "sector": "energy", "level": 0.10},
                CFG,
            )
        self.assertEqual(state, before)
        with self.assertRaises(ValueError):
            multi_country.apply_set_tariff(
                state,
                {"actor": "USA", "partner": "USA", "sector": "energy", "level": 0.10},
                CFG,
            )
        self.assertEqual(state, before)

    def test_legacy_stacked_pending_costs_recomputed_on_load(self):
        state = multi_country.initial_state(CFG)
        state["political_capital"]["EU"] = 45.0
        state["pending"] = {
            "EU": {"CHN": {"electronics": 0.40}, "IND": {"services": 0.0}}
        }
        state["pending_costs"] = {"EU": 45.0}
        loaded = multi_country.handle(state, {"type": "get_state", "actor": "EU"}, CFG)
        self.assertEqual(loaded["pending_costs"].get("EU", 0.0), 15.0)
        multi_country.apply_set_tariff(
            loaded,
            {"actor": "EU", "partner": "IND", "sector": "services", "level": 1.0},
            CFG,
        )
        self.assertEqual(loaded["pending_costs"].get("EU", 0.0), 30.0)

    def test_pending_cost_invariant_under_random_revisions(self):
        rng = random.Random(20261229)
        state = multi_country.initial_state(CFG)
        for cid in ACTORS:
            state["political_capital"][cid] = 30.0
        costs = CFG["political_capital"]["costs"]
        levels = (0.0, 0.05, 0.10, 0.25, 0.40, 1.0)
        for _ in range(200):
            actor = rng.choice(ACTORS)
            partner = rng.choice([c for c in ACTORS if c != actor])
            sector = rng.choice(SECTORS)
            before = copy.deepcopy(state)
            try:
                multi_country.apply_set_tariff(
                    state,
                    {
                        "actor": actor,
                        "partner": partner,
                        "sector": sector,
                        "level": rng.choice(levels),
                    },
                    CFG,
                )
            except ValueError:
                self.assertEqual(state, before)
                continue
            expected = 0.0
            for p, cells in state["pending"].get(actor, {}).items():
                for s, pending_level in cells.items():
                    delta = abs(pending_level - state["tariffs"][actor][p][s])
                    if delta > 1e-12:
                        tier = multi_country._tier_for_delta(delta, CFG)
                        expected += float(costs[tier])
            self.assertEqual(state["pending_costs"].get(actor, 0.0), expected)
            self.assertGreaterEqual(
                state["political_capital"][actor] - expected, -1e-9
            )

    def test_diversion_third_country_gains(self):
        tariffs = merge_tariffs(all_cells("USA", "CHN", 0.5))
        outcomes = multi_country.compute_outcomes(tariffs, CFG)
        flows = multi_country.baseline_flows(CFG)
        mex_baseline = sum(flows["USA"]["MEX"].values())
        mex_post = sum(outcomes["trade_flows"]["USA"]["MEX"].values())
        self.assertGreater(mex_post, mex_baseline)
        self.assertGreater(outcomes["countries"]["MEX"]["diverted_volume"], 0.0)
        self.assertGreater(outcomes["countries"]["MEX"]["diverted_producer_gain"], 0.0)
        self.assertGreater(outcomes["countries"]["USA"]["consumer_loss"], 0.0)
        self.assertGreater(outcomes["countries"]["CHN"]["export_producer_loss"], 0.0)
        self.assertGreater(outcomes["countries"]["USA"]["imported_input_cost"], 0.0)

    def test_mutual_war_worse_than_free_trade_and_max(self):
        free = multi_country.compute_outcomes(merge_tariffs(), CFG)
        war = multi_country.compute_outcomes(
            merge_tariffs(all_cells("USA", "CHN", 0.25), all_cells("CHN", "USA", 0.25)),
            CFG,
        )
        maxed = multi_country.compute_outcomes(
            merge_tariffs(all_cells("USA", "CHN", 1.0), all_cells("CHN", "USA", 1.0)),
            CFG,
        )
        for cid in ("USA", "CHN"):
            self.assertLess(war["countries"][cid]["welfare_change"], free["countries"][cid]["welfare_change"])
            self.assertLess(maxed["countries"][cid]["welfare_change"], war["countries"][cid]["welfare_change"])
        self.assertLess(war["world_trade_volume"], free["world_trade_volume"])
        self.assertGreaterEqual(war["world_trade_volume"], 0.0)

    def test_larger_economy_hurt_less_symmetric_case(self):
        cfg = _symmetric_two_country_cfg()
        tariffs = {
            "A": {"B": {"manufacturing": 0.25}},
            "B": {"A": {"manufacturing": 0.25}},
        }
        outcomes = multi_country.compute_outcomes(tariffs, cfg)
        self.assertLess(outcomes["countries"]["A"]["welfare_change"], 0.0)
        self.assertLess(outcomes["countries"]["B"]["welfare_change"], 0.0)
        self.assertGreater(
            outcomes["countries"]["A"]["welfare_pct_gdp"],
            outcomes["countries"]["B"]["welfare_pct_gdp"],
        )

    def test_deterministic(self):
        tariffs = merge_tariffs(all_cells("USA", "CHN", 0.1))
        self.assertEqual(
            multi_country.compute_outcomes(tariffs, CFG),
            multi_country.compute_outcomes(tariffs, CFG),
        )

    def test_approval_drops_under_broad_tariffs(self):
        state = multi_country.initial_state(CFG)
        for partner in ACTORS:
            if partner != "USA":
                state["tariffs"]["USA"][partner] = {s: 0.5 for s in SECTORS}
        multi_country.end_turn(state, {}, CFG)
        self.assertLess(state["approval"]["USA"], 50.0)
        for cid in ACTORS:
            self.assertGreaterEqual(state["approval"][cid], 0.0)
            self.assertLessEqual(state["approval"][cid], 100.0)

    def test_mask_and_observation(self):
        state = multi_country.initial_state(CFG)
        state["tariffs"]["USA"]["CHN"]["electronics"] = 0.2
        state["outcomes"] = multi_country.compute_outcomes(state["tariffs"], CFG)
        mask = multi_country.build_mask(state, CFG, "USA")
        self.assertTrue(mask["cut"]["CHN"]["electronics"]["low"])
        self.assertFalse(mask["cut"]["EU"]["energy"]["low"])
        self.assertTrue(mask["raise"]["EU"]["energy"]["low"])
        self.assertNotIn("USA", mask["raise"])
        self.assertTrue(mask["do_nothing"])

        obs = multi_country.build_observation(state, CFG, "USA")
        self.assertEqual(obs["schema_version"], multi_country.SCHEMA_VERSION)
        self.assertEqual(obs["actor"], "USA")
        self.assertEqual(len(obs["partners"]), 7)
        self.assertEqual(obs["partners"][0]["own_tariffs_by_sector"].keys(), set(SECTORS))
        self.assertEqual(obs["global"]["tier_steps"]["medium"], 0.15)

    def test_main_roundtrip_with_ai_retaliation(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            req, resp, state_path = tmp / "r.json", tmp / "o.json", tmp / "s.json"
            req.write_text(json.dumps(
                {"type": "set_tariff", "actor": "USA", "partner": "CHN",
                 "sector": "steel_metals", "level": 0.1}
            ))
            self.assertEqual(multi_country.main([str(req), str(resp), str(state_path)]), 0)
            self.assertEqual(json.loads(resp.read_text())["pending"]["USA"]["CHN"]["steel_metals"], 0.1)
            req.write_text(json.dumps({"type": "end_turn", "actor": "USA"}))
            self.assertEqual(multi_country.main([str(req), str(resp), str(state_path)]), 0)
            state = json.loads(resp.read_text())
            self.assertEqual(state["engine"], "multi_country_stylized")
            self.assertEqual(state["turn"], 2)
            self.assertEqual(state["tariffs"]["USA"]["CHN"]["steel_metals"], 0.1)
            self.assertIn("approval", state["metrics"]["USA"])


def _symmetric_two_country_cfg():
    """Controlled size case: identical openness/shares, A twice B's GDP."""
    country = lambda cid, gdp: {  # noqa: E731
        "id": cid,
        "name": cid,
        "gdp": gdp,
        "openness": 0.2,
        "output_share": {"manufacturing": 1.0},
        "export_mix": {"manufacturing": 1.0},
        "lobbying": {"manufacturing": 1.0},
        "import_shares": {},
    }
    a = country("A", 100.0)
    b = country("B", 50.0)
    a["import_shares"] = {"B": 0.5, "ROW": 0.5}
    b["import_shares"] = {"A": 0.5, "ROW": 0.5}
    return {
        "schema_version": 1,
        "seed": 1,
        "pass_through": 0.8,
        "trade_elasticity": 3.0,
        "imported_input_share": 0.3,
        "domestic_diversion_share": 0.4,
        "domestic_output_share_of_gdp": 0.3,
        "tariff_ceiling": 1.0,
        "tier_steps": {"low": 0.05, "medium": 0.15, "high": 0.25},
        "action_budget": 4,
        "political_capital": {
            "cap": 100.0, "start": 100.0, "regen_per_turn": 20.0,
            "costs": {"low": 5.0, "medium": 10.0, "high": 15.0},
        },
        "approval": {
            "start": 50.0, "baseline": 50.0, "drift_back": 0.1,
            "price_weight": 0.6, "employment_weight": 0.4,
        },
        "reward": {"collapse_threshold": 0.5, "collapse_penalty": 1.0},
        "sectors": [{"id": "manufacturing", "name": "Manufacturing"}],
        "row_export_mix": {"manufacturing": 1.0},
        "countries": [a, b],
    }


if __name__ == "__main__":
    unittest.main()
