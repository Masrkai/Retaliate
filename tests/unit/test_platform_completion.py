"""HARD tier (round 2): platform completion - agents, controller, advisor,
scenarios, file protocol, tools.

Existing suites cover these subsystems at smoke level (m6 playable, file
protocol happy/error paths, m7 fixture builds, generic mask respect). This
file pins the branch-level behaviour round 1/2 left implicit:

- classical cores' v2/v3 branches in crafted states (tit-for-tat bundle vs
  cell raises, hawk export controls, dove bloc join/lift, utility remedy,
  opportunist bloc shelter) - each core must emit its documented special
  action when legal and never when the mask forbids it;
- controller contracts (seeded RNG streams, composition errors, core
  output validation, save schema loudness, replay bounds, what-if
  isolation from the saved record);
- advisor template branches (shock, dispute, proposal, jobs, deficit,
  low approval, index, fallback) and news/heat rules;
- scenario validation, operator boundaries, win-all/lose-precedence;
- file-protocol failure types (malformed JSON propagates, reset ignores
  corrupt state, config path threading, unknown type handled);
- TRAINS aggregation (trade weighting, percent coercion, numeric BACI
  codes, zero-weight plain-mean fallback, skipped rows) and validator
  negative checks.
"""
import copy
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

from tradewar.advisor.advisor import advise, heat_matrix, news_headlines
from tradewar.agents.registry import build_composition, load_roster, with_default_personality
from tradewar.engine import file_protocol, multi_country
from tradewar.game import controller, scenarios as scenario_mod


def _cfg():
    cfg = copy.deepcopy(multi_country.load_config())
    cfg["shocks"] = dict(cfg.get("shocks") or {}, enabled=False)
    return cfg


def _actions(state, cfg, actor, core):
    composition = {actor: {
        "core": core,
        "personality": with_default_personality({}, multi_country.sector_ids(cfg)),
    }}
    contexts = controller.build_contexts(state, cfg, composition, actors=[actor])
    return controller.collect_actions(
        contexts, composition, controller.make_rngs(cfg, 1, actors=[actor]))[actor]


class TestClassicalV3Branches(unittest.TestCase):
    def test_tit_for_tat_prefers_mirror_bundle_when_snapshot_exists(self):
        # Why: schema v3 tit-for-tat prefers the one-slot mirror bundle
        # when the retaliate mask is legal (incoming snapshot present);
        # cell-by-cell raises are the fallback (next test).
        cfg = _cfg()
        state = multi_country.initial_state(cfg)
        state["tariffs"]["CHN"]["USA"]["electronics"] = 0.25
        state["incoming_raises"] = {"CHN": {"USA": {"electronics": 0.15}}}
        actions = _actions(state, cfg, "USA", "tit_for_tat")
        self.assertTrue(any(
            a.get("type") == "retaliate" and a.get("sector") == "mirror"
            and a.get("partner") == "CHN" for a in actions), actions)

    def test_tit_for_tat_falls_back_to_cell_raises_without_snapshot(self):
        cfg = _cfg()
        state = multi_country.initial_state(cfg)
        state["tariffs"]["CHN"]["USA"]["electronics"] = 0.25
        actions = _actions(state, cfg, "USA", "tit_for_tat")
        self.assertFalse(any(a.get("type") == "retaliate" for a in actions), actions)
        self.assertTrue(any(
            a.get("type") == "raise_tariff" and a.get("partner") == "CHN"
            and a.get("sector") == "electronics" for a in actions), actions)

    def test_hawk_imposes_export_controls_when_raises_blocked_by_own_levels(self):
        # Why: hawk export branch (aggression >= 0.5) is scored below the
        # import-raise cells; with every own tariff at 0.5 the raise loop
        # skips (own >= 0.5) and the export-control action must surface.
        cfg = _cfg()
        state = multi_country.initial_state(cfg)
        for partner in multi_country.country_ids(cfg):
            if partner != "USA":
                state["tariffs"]["USA"][partner] = {
                    s: 0.5 for s in multi_country.sector_ids(cfg)}
        actions = _actions(state, cfg, "USA", "hawk")
        self.assertTrue(any(a.get("type") == "impose_export_control" for a in actions), actions)

    def test_dove_joins_bloc_when_no_concession_scored(self):
        # Why: dove bloc branch joins only with an empty scored list and
        # no heavy incoming provocation - the conciliation-signal path.
        cfg = _cfg()
        state = multi_country.initial_state(cfg)
        actions = _actions(state, cfg, "MEX", "dove")
        self.assertTrue(any(
            a.get("type") == "join_bloc" and a.get("partner") == "americas"
            for a in actions), actions)

    def test_dove_lifts_export_controls(self):
        cfg = _cfg()
        state = multi_country.initial_state(cfg)
        state["export_restrictions"] = {"USA": {"CHN": {"electronics": 0.25}}}
        actions = _actions(state, cfg, "USA", "dove")
        self.assertTrue(any(a.get("type") == "lift_export_control" for a in actions), actions)

    def test_utility_applies_remedy_when_unlocked_and_capital_tight(self):
        # Why: utility remedy branch needs worst incoming >= 0.4 plus an
        # unlocked remedy; capital 5 (= half medium cost) masks out the
        # competing raises/proposals, isolating the remedy branch.
        cfg = _cfg()
        state = multi_country.initial_state(cfg)
        state["tariffs"]["CHN"]["USA"]["energy"] = 0.5
        state["incoming_raises"] = {"CHN": {"USA": {"energy": 0.15}}}
        state["dispute_filings"] = [
            {"actor": "USA", "partner": "CHN", "sector": "energy", "turn": 1}]
        state["dispute_pressure"]["CHN"]["energy"] = 1.0
        state["turn"] = 5
        state["political_capital"]["USA"] = 5.0
        actions = _actions(state, cfg, "USA", "utility")
        self.assertTrue(any(a.get("type") == "apply_remedy" for a in actions), actions)

    def test_opportunist_shelters_in_bloc_without_diversion(self):
        # Why: opportunist fallback branch - no third-party war to capture
        # diversion from, so it joins an eligible bloc instead of idling.
        cfg = _cfg()
        state = multi_country.initial_state(cfg)
        actions = _actions(state, cfg, "MEX", "opportunist")
        self.assertTrue(any(
            a.get("type") == "join_bloc" and a.get("partner") == "americas"
            for a in actions), actions)


class TestControllerContracts(unittest.TestCase):
    def setUp(self):
        self.cfg = _cfg()
        self.composition = build_composition(
            multi_country.country_ids(self.cfg), load_roster())

    def test_make_rngs_seed_determinism_per_actor(self):
        first = controller.make_rngs(self.cfg, 7, actors=["USA", "CHN"])
        second = controller.make_rngs(self.cfg, 7, actors=["USA", "CHN"])
        self.assertEqual(first["USA"].random(), second["USA"].random())
        self.assertEqual(first["CHN"].random(), second["CHN"].random())

    def test_build_contexts_missing_composition_entry_raises(self):
        state = multi_country.initial_state(self.cfg)
        with self.assertRaises(ValueError):
            controller.build_contexts(state, self.cfg, {}, actors=["USA"])

    def test_collect_actions_rejects_malformed_core_output(self):
        # Why: validate_action is the contract gate between cores and the
        # engine filter; a core emitting garbage must fail loudly here,
        # not be silently filtered downstream.
        state = multi_country.initial_state(self.cfg)
        composition = {"USA": {"core": "broken", "personality": {}}}
        contexts = controller.build_contexts(state, self.cfg, composition, actors=["USA"])

        def broken_core(group, rngs):
            return {"USA": [{"type": "explode"}]}

        with mock.patch.object(controller, "get_core", return_value=broken_core):
            with self.assertRaises(ValueError):
                controller.collect_actions(
                    contexts, composition, controller.make_rngs(self.cfg, 1, actors=["USA"]))

    def test_load_game_schema_mismatch_fails_loudly(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "save.json"
            path.write_text(json.dumps({"schema_version": 999, "state": {}}))
            with self.assertRaises(ValueError):
                controller.load_game(path)
            with self.assertRaises(FileNotFoundError):
                controller.load_game(Path(tmp) / "missing.json")

    def test_replay_bounds_and_first_turn_is_initial(self):
        episode = controller.run_episode(self.cfg, self.composition, turns=2, seed=3)
        record = {
            "actions_by_turn": episode["actions_by_turn"],
            "state": episode["final_state"],
        }
        with self.assertRaises(ValueError):
            controller.replay_to_turn(record, self.cfg, 0)
        with self.assertRaises(ValueError):
            controller.replay_to_turn(record, self.cfg, 4)  # len+2
        initial = controller.replay_to_turn(record, self.cfg, 1)
        fresh = multi_country.initial_state(self.cfg)
        self.assertEqual(initial["tariffs"], fresh["tariffs"])
        self.assertEqual(initial["turn"], 1)

    def test_what_if_does_not_mutate_record(self):
        # Why: what-if branches a saved game; the saved record is the
        # ground truth for replay and must survive intact.
        episode = controller.run_episode(self.cfg, self.composition, turns=3, seed=7)
        record = controller.save_game(
            Path(tempfile.mkdtemp()) / "save.json", episode["final_state"],
            self.cfg, self.composition, seed=7,
            actions_by_turn=episode["actions_by_turn"])
        before = copy.deepcopy(record)
        controller.what_if(record, self.cfg, 2, {
            "USA": [{"type": "raise_tariff", "partner": "CHN",
                     "sector": "energy", "tier": "high"}]})
        self.assertEqual(record, before)

    def test_trajectory_turn_numbering_and_average_tariff(self):
        episode = controller.run_episode(self.cfg, self.composition, turns=3, seed=5)
        self.assertEqual([row["turn"] for row in episode["trajectory"]], [1, 2, 3])
        final = episode["final_state"]
        expected_avg = sum(
            final["tariffs"]["USA"][p][s]
            for p in multi_country.country_ids(self.cfg) if p != "USA"
            for s in multi_country.sector_ids(self.cfg)) / (7 * 5)
        self.assertAlmostEqual(
            episode["trajectory"][-1]["average_tariff"]["USA"], expected_avg, places=12)
        self.assertEqual(len(episode["actions_by_turn"]), 3)


class TestAdvisorBranches(unittest.TestCase):
    def setUp(self):
        self.cfg = _cfg()
        self.state = multi_country.initial_state(self.cfg)
        self.state["metrics"]["USA"]["trade_balance_bn"] = 0.0

    def test_fallback_line_at_baseline(self):
        self.assertEqual(
            advise(self.state, self.cfg, "USA"),
            ["No urgent pressure: trade is near baseline this turn."])

    def test_shock_dispute_proposal_lines(self):
        self.state["shock"] = {"kind": "currency_swing", "actor": "USA", "remaining": 2}
        self.state["dispute_pressure"]["USA"]["energy"] = 1.5
        self.state["proposals"].append({
            "proposer": "CHN", "partner": "USA", "sector": "energy",
            "turn": 1, "expires_turn": 3})
        lines = advise(self.state, self.cfg, "USA")
        self.assertTrue(any(line.startswith("Active shock: currency_swing affecting USA") for line in lines), lines)
        self.assertTrue(any("Dispute pressure on your energy" in line for line in lines), lines)
        self.assertTrue(any("Deal proposal from CHN on energy" in line for line in lines), lines)

    def test_welfare_approval_and_index_lines(self):
        self.state["approval"]["USA"] = 20.0
        self.state["outcomes"]["countries"]["USA"]["welfare_pct_gdp"] = -2.0
        self.state["outcomes"]["world_trade_index"] = 80.0
        lines = advise(self.state, self.cfg, "USA")
        self.assertTrue(any("below baseline" in line for line in lines), lines)
        self.assertTrue(any("Approval is low (20)" in line for line in lines), lines)
        self.assertTrue(any("World trade index is 80" in line for line in lines), lines)

    def test_unknown_actor_rejected(self):
        with self.assertRaises(ValueError):
            advise(self.state, self.cfg, "XXX")

    def test_news_limit_and_event_markers(self):
        self.state["action_log"] = [
            {"actor": "USA", "type": "raise_tariff", "partner": "CHN",
             "sector": "energy", "level": 0.1}] * 4 + [
            {"actor": "EU", "type": "cut_tariff", "partner": "USA",
             "sector": "services", "level": 0.05}] * 3
        self.state["events"] = [
            "USA proposed a deal to CHN (marker kept).",
            "A generic tariff event (not kept).",
        ]
        headlines = news_headlines(self.state, self.cfg, limit=2)
        action_lines = [h for h in headlines if "tariffs on" in h]
        self.assertEqual(len(action_lines), 2)
        self.assertTrue(all(h.startswith("EU cut tariffs") for h in action_lines))
        self.assertTrue(any("proposed a deal" in h for h in headlines))
        self.assertFalse(any("generic tariff event" in h for h in headlines))
        self.assertTrue(any(h.startswith("World trade index at") for h in headlines))

    def test_heat_matrix_average_and_unknown_sector(self):
        self.state["tariffs"]["USA"]["CHN"]["energy"] = 0.5
        matrix = heat_matrix(self.state, self.cfg)
        self.assertAlmostEqual(matrix["USA"]["CHN"], 0.5 / 5, places=12)
        with self.assertRaises(ValueError):
            heat_matrix(self.state, self.cfg, sector="nope")


class TestScenarioValidationAndOutcome(unittest.TestCase):
    def setUp(self):
        self.cfg = _cfg()
        self.state = multi_country.initial_state(self.cfg)

    def test_validate_missing_field_unknown_metric_and_operator(self):
        with self.assertRaises(ValueError):
            scenario_mod.validate_scenario({"id": "x"})
        base = {"id": "x", "name": "X", "human_actor": "USA",
                "win": [], "lose": []}
        bad_metric = copy.deepcopy(base)
        bad_metric["win"] = [{"metric": "moon_phase", "op": ">=", "threshold": 1}]
        with self.assertRaises(ValueError):
            scenario_mod.validate_scenario(bad_metric)
        bad_op = copy.deepcopy(base)
        bad_op["lose"] = [{"metric": "turn", "op": "==", "threshold": 1}]
        with self.assertRaises(ValueError):
            scenario_mod.validate_scenario(bad_op)

    def test_load_needs_id_and_missing_file_is_loud(self):
        with self.assertRaises(ValueError):
            scenario_mod.load_scenario()
        with self.assertRaises(FileNotFoundError):
            scenario_mod.load_scenario("no_such_scenario_xyz")

    def test_apply_unknown_cells_rejected_and_level_clamped(self):
        base = {"id": "x", "name": "X", "human_actor": "USA", "win": [], "lose": []}
        for label, cells in {
            "actor": {"XXX": {"CHN": {"energy": 0.1}}},
            "partner": {"USA": {"XXX": {"energy": 0.1}}},
            "self": {"USA": {"USA": {"energy": 0.1}}},
            "sector": {"USA": {"CHN": {"nope": 0.1}}},
        }.items():
            scenario = dict(base, initial_tariffs=cells)
            with self.subTest(label=label), self.assertRaises(ValueError):
                scenario_mod.apply_scenario(self.cfg, scenario)
        scenario = dict(base, initial_tariffs={"USA": {"CHN": {"energy": 5.0}}})
        state = scenario_mod.apply_scenario(self.cfg, scenario)
        self.assertEqual(state["tariffs"]["USA"]["CHN"]["energy"],
                         float(self.cfg["tariff_ceiling"]))

    def test_operator_boundaries_and_win_lose_precedence(self):
        def outcome(win, lose):
            scenario = {"win": win, "lose": lose}
            return scenario_mod.check_outcome(self.state, self.cfg, scenario)["status"]

        turn3 = {"metric": "turn", "op": ">=", "threshold": 1}  # state turn is 1
        self.assertEqual(outcome([turn3], []), "won")
        self.assertEqual(outcome([dict(turn3, op=">")], []), "ongoing")  # 1 > 1 false
        self.assertEqual(outcome([dict(turn3, op="<=")], []), "won")
        self.assertEqual(outcome([dict(turn3, op="<")], []), "ongoing")
        two_wins = [turn3, {"metric": "turn", "op": ">=", "threshold": 2}]
        self.assertEqual(outcome(two_wins, []), "ongoing")  # ALL required
        self.assertEqual(outcome([turn3], [turn3]), "lost")  # lose precedence
        self.assertEqual(outcome([], []), "ongoing")


class TestFileProtocolFailures(unittest.TestCase):
    def _paths(self, tmp):
        tmp = Path(tmp)
        return tmp / "request.json", tmp / "response.json", tmp / "state.json"

    def test_malformed_request_json_propagates(self):
        # Why: only handler ValueError/KeyError become handled responses;
        # malformed JSON is a bridge bug and must crash loudly, not be
        # dressed up as an engine error response.
        with tempfile.TemporaryDirectory() as tmp:
            req, resp, state_path = self._paths(tmp)
            req.write_text("{ not json")
            with self.assertRaises(json.JSONDecodeError):
                file_protocol.run([str(req), str(resp), str(state_path)],
                                  lambda s, p, c: s, lambda cfg: {}, lambda p=None: {})

    def test_corrupt_state_propagates_but_reset_ignores_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            req, resp, state_path = self._paths(tmp)
            state_path.write_text("{ corrupt")
            req.write_text(json.dumps({"type": "get_state"}))
            with self.assertRaises(json.JSONDecodeError):
                file_protocol.run([str(req), str(resp), str(state_path)],
                                  lambda s, p, c: s, lambda cfg: {"turn": 1}, lambda p=None: {})
            req.write_text(json.dumps({"type": "reset"}))
            code = file_protocol.run(
                [str(req), str(resp), str(state_path)],
                lambda s, p, c: {"turn": 99}, lambda cfg: {"turn": 1}, lambda p=None: {})
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(state_path.read_text()), {"turn": 99})

    def test_unknown_request_type_is_handled_error_preserving_state(self):
        cfg = _cfg()
        state = multi_country.initial_state(cfg)
        with tempfile.TemporaryDirectory() as tmp:
            req, resp, state_path = self._paths(tmp)
            req.write_text(json.dumps({"type": "bogus"}))
            state_path.write_text(json.dumps(state))
            code = file_protocol.run(
                [str(req), str(resp), str(state_path)],
                multi_country.handle, lambda c: multi_country.initial_state(c),
                lambda p=None: cfg)
            self.assertEqual(code, 1)
            response = json.loads(resp.read_text())
            self.assertEqual(response["type"], "error")
            self.assertIn("unknown request type", response["message"])
            self.assertEqual(json.loads(state_path.read_text()), state)

    def test_config_path_threaded_to_loader(self):
        seen = {}

        def load_cfg(path=None):
            seen["path"] = path
            return {}

        with tempfile.TemporaryDirectory() as tmp:
            req, resp, state_path = self._paths(tmp)
            req.write_text(json.dumps({"type": "get_state"}))
            code = file_protocol.run(
                [str(req), str(resp), str(state_path), "custom.json"],
                lambda s, p, c: s, lambda cfg: {"turn": 1}, load_cfg)
            self.assertEqual(code, 0)
            self.assertEqual(seen["path"], "custom.json")


class TestTrainsAggregationAndValidatorNegatives(unittest.TestCase):
    def _write_trains(self, path, rows, header):
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)

    def test_trade_weighted_percent_and_code_aggregation(self):
        import build_baseline

        header = ["importer", "exporter", "sector", "applied_rate",
                  "mfn_rate", "pref_rate", "weight"]
        rows = [
            ["USA", "CHN", "electronics", 0.1, 0.2, 0.05, 1],
            ["USA", "CHN", "electronics", 25, 30, 10, 3],   # percents > 2
            ["EU", "JPN", "energy", 0.3, "", "", 0],          # zero-weight fallback
            ["EU", "JPN", "energy", 0.5, "", "", 0],
            [842, 156, "steel_metals", 0.2, "", "", 1],       # BACI codes
            ["USA", "USA", "energy", 0.9, "", "", 1],         # self: skipped
            ["USA", "CHN", "nope", 0.9, "", "", 1],           # unknown sector: skipped
            ["XXX", "CHN", "energy", 0.9, "", "", 1],         # unknown actor: skipped
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trains.csv"
            self._write_trains(path, rows, header)
            matrices = build_baseline.load_trains_matrices(
                path, ["USA", "CHN", "EU", "JPN", "IND", "MEX", "CAN", "BRA"],
                ["electronics", "energy", "steel_metals", "agri_food", "services"])
        applied = matrices["baseline_tariffs"]
        self.assertAlmostEqual(applied["USA"]["CHN"]["electronics"], (0.1 + 3 * 0.25) / 4)
        self.assertAlmostEqual(matrices["mfn_ceiling"]["USA"]["CHN"]["electronics"], (0.2 + 3 * 0.3) / 4)
        self.assertAlmostEqual(matrices["pref_floor"]["USA"]["CHN"]["electronics"], (0.05 + 3 * 0.1) / 4)
        self.assertAlmostEqual(applied["EU"]["JPN"]["energy"], 0.4)  # plain mean fallback
        self.assertAlmostEqual(applied["USA"]["CHN"]["steel_metals"], 0.2)
        self.assertNotIn("USA", applied.get("USA", {}).get("USA", {}))

    def test_trains_missing_columns_rejected(self):
        import build_baseline

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trains.csv"
            self._write_trains(path, [["USA", "CHN"]], ["importer", "exporter"])
            with self.assertRaises(ValueError):
                build_baseline.load_trains_matrices(path, ["USA", "CHN"], ["energy"])

    def test_load_concordance_ranges(self):
        import build_baseline

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "concordance.csv"
            with open(path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["chapter_from", "chapter_to", "sector"])
                writer.writerow([1, 5, "agri_food"])
                writer.writerow([27, 27, "energy"])
            mapping = build_baseline.load_concordance(path)
        self.assertEqual(mapping, {1: "agri_food", 2: "agri_food", 3: "agri_food",
                                   4: "agri_food", 5: "agri_food", 27: "energy"})

    def test_validator_reports_missing_actor_and_negative_flow(self):
        import validate_baseline

        actors = ["USA", "CHN", "EU", "JPN", "IND", "MEX", "CAN"]  # BRA missing
        with tempfile.TemporaryDirectory() as tmp:
            wdi = Path(tmp) / "wdi.csv"
            with open(wdi, "w", newline="") as f:
                writer = csv.DictWriter(
                    f, fieldnames=["actor", "wdi_code", "year", "gdp_usd", "trade_pct_gdp"])
                writer.writeheader()
                for actor in actors:
                    writer.writerow({"actor": actor, "wdi_code": actor, "year": 2023,
                                     "gdp_usd": 1_000_000_000_000, "trade_pct_gdp": 50.0})
            baci = Path(tmp) / "baci.csv"
            with open(baci, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["t", "i", "j", "k", "v"])
                writer.writerow([2023, 156, 842, 851712, -5.0])  # negative flow
            results = validate_baseline.validate(wdi, baci, year=2023)
        self.assertFalse(all(results), results)
        self.assertGreaterEqual(results.count(False), 2)  # actor coverage + non-negative


if __name__ == "__main__":
    unittest.main()
