"""M6 tests: advisor templates, scenario presets, save/load/replay, bridge."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from tradewar.advisor.advisor import advise, heat_matrix, news_headlines
from tradewar.agents.registry import build_composition, load_roster
from tradewar.engine import multi_country
from tradewar.game.controller import (
    load_game, replay_game, replay_to_turn, run_episode, save_game, what_if,
)
from tradewar.game.scenarios import apply_scenario, check_outcome, load_scenario


class TestAdvisor(unittest.TestCase):
    def setUp(self):
        self.cfg = multi_country.load_config()
        self.state = multi_country.initial_state(self.cfg)
        self.state = multi_country.handle(
            self.state,
            {"type": "set_tariff", "actor": "CHN", "partner": "USA",
             "sector": "electronics", "level": 0.25},
            self.cfg,
        )
        self.state = multi_country.end_turn(self.state, {}, self.cfg)

    def test_advise_names_threat(self):
        lines = advise(self.state, self.cfg, "USA")
        self.assertTrue(any("CHN" in line and "electronics" in line for line in lines))

    def test_news_and_heat(self):
        headlines = news_headlines(self.state, self.cfg)
        self.assertTrue(any("CHN" in h for h in headlines))
        matrix = heat_matrix(self.state, self.cfg, sector="electronics")
        self.assertGreater(matrix["CHN"]["USA"], 0.0)
        self.assertEqual(matrix["USA"]["USA"], 0.0)

    def test_handle_attaches_advisor_and_news(self):
        state = multi_country.handle(
            multi_country.initial_state(self.cfg), {"type": "get_state"}, self.cfg
        )
        self.assertIn("news", state)
        self.assertIn("advisor", state)


class TestScenarios(unittest.TestCase):
    def setUp(self):
        self.cfg = multi_country.load_config()

    def test_presets_load_and_apply(self):
        for preset_id in ("bilateral_escalation", "single_sector_tariff", "multi_front_war"):
            scenario = load_scenario(preset_id)
            state = apply_scenario(self.cfg, scenario)
            self.assertEqual(scenario["human_actor"], "USA")
            outcome = check_outcome(state, self.cfg, scenario)
            self.assertEqual(outcome["status"], "ongoing")

    def test_single_sector_only_touches_one_cell(self):
        scenario = load_scenario("single_sector_tariff")
        state = apply_scenario(self.cfg, scenario)
        nonzero = [
            (a, p, s)
            for a in multi_country.country_ids(self.cfg)
            for p in multi_country.country_ids(self.cfg)
            for s in multi_country.sector_ids(self.cfg)
            if state["tariffs"][a][p][s] > 0
        ]
        self.assertEqual(nonzero, [("USA", "CHN", "electronics")])

    def test_lose_condition_fires(self):
        scenario = load_scenario("bilateral_escalation")
        state = apply_scenario(self.cfg, scenario)
        state["approval"]["USA"] = 10.0
        self.assertEqual(check_outcome(state, self.cfg, scenario)["status"], "lost")


class TestSaveLoadReplay(unittest.TestCase):
    def setUp(self):
        self.cfg = multi_country.load_config()
        self.composition = build_composition(
            multi_country.country_ids(self.cfg), load_roster()
        )

    def test_roundtrip_and_replay(self):
        episode = run_episode(self.cfg, self.composition, turns=3, seed=7)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "save.json"
            record = save_game(
                path, episode["final_state"], self.cfg, self.composition,
                seed=7, actions_by_turn=episode["actions_by_turn"],
            )
            loaded = load_game(path)
            self.assertEqual(loaded["state"]["turn"], record["state"]["turn"])
            replayed = replay_game(loaded, self.cfg)
            self.assertEqual(replayed["tariffs"], loaded["state"]["tariffs"])
            self.assertEqual(replayed["turn"], loaded["state"]["turn"])

    def test_what_if_diverges(self):
        episode = run_episode(self.cfg, self.composition, turns=3, seed=7)
        record = save_game(
            Path(tempfile.mkdtemp()) / "save.json", episode["final_state"],
            self.cfg, self.composition, seed=7,
            actions_by_turn=episode["actions_by_turn"],
        )
        alt = replay_to_turn(record, self.cfg, 2)
        alt_actions = {
            actor: [{"type": "raise_tariff", "partner": "CHN" if actor != "CHN" else "USA",
                     "sector": "electronics", "tier": "high"}]
            for actor in multi_country.country_ids(self.cfg)
        }
        changed = what_if(record, self.cfg, 2, alt_actions)
        self.assertNotEqual(
            changed["tariffs"]["USA"]["CHN"]["electronics"],
            alt["tariffs"]["USA"]["CHN"]["electronics"],
        )


class TestBridgeSpectator(unittest.TestCase):
    def setUp(self):
        self.cfg = multi_country.load_config()

    def test_spectator_end_turn_advances_all_actors(self):
        state = multi_country.initial_state(self.cfg)
        state = multi_country.handle(state, {"type": "end_turn", "spectator": True}, self.cfg)
        self.assertEqual(state["turn"], 2)

    def test_learned_opponent_requires_checkpoint(self):
        state = multi_country.initial_state(self.cfg)
        with self.assertRaises(ValueError):
            multi_country.handle(
                state,
                {"type": "end_turn", "actor": "USA", "opponent_core": "learned"},
                self.cfg,
            )

    def test_difficulty_preset_end_turn_advances(self):
        state = multi_country.initial_state(self.cfg)
        state = multi_country.handle(
            state,
            {"type": "end_turn", "actor": "USA", "difficulty": "easy"},
            self.cfg,
        )
        self.assertEqual(state["turn"], 2)

    def test_unknown_difficulty_fails_loudly(self):
        state = multi_country.initial_state(self.cfg)
        with self.assertRaises(ValueError):
            multi_country.handle(
                state,
                {"type": "end_turn", "actor": "USA", "difficulty": "impossible"},
                self.cfg,
            )


if __name__ == "__main__":
    unittest.main()
