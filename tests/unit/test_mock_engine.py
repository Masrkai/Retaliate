"""Unit tests for the M0 bridge-spike mock engine (stdlib unittest)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from tradewar.engine import mock_engine

CFG = mock_engine.load_config()


class TestMockEngine(unittest.TestCase):
    def test_initial_state_shape(self):
        state = mock_engine.initial_state(CFG)
        self.assertEqual(len(state["actors"]), 8)
        self.assertEqual(len(state["sectors"]), 5)
        self.assertEqual(state["turn"], 1)
        for actor in state["actors"]:
            self.assertEqual(state["metrics"][actor]["approval"], 50.0)
            self.assertEqual(state["tariffs"][actor]["USA"], state["tariffs"][actor]["USA"])

    def test_set_tariff_queues_pending_not_effective(self):
        state = mock_engine.initial_state(CFG)
        mock_engine.apply_set_tariff(
            state,
            {"actor": "USA", "partner": "CHN", "sector": "steel_metals", "level": 0.25},
            CFG,
        )
        self.assertEqual(state["pending"]["USA"]["CHN"]["steel_metals"], 0.25)
        self.assertEqual(state["tariffs"]["USA"]["CHN"]["steel_metals"], 0.0)

    def test_end_turn_applies_and_ai_retaliates(self):
        state = mock_engine.initial_state(CFG)
        mock_engine.apply_set_tariff(
            state,
            {"actor": "USA", "partner": "CHN", "sector": "steel_metals", "level": 0.25},
            CFG,
        )
        # Turn 1 end: queued tariff becomes effective (1-turn lag);
        # simultaneous AI cannot react to the same turn's move yet.
        mock_engine.end_turn(state, {"actor": "USA"}, CFG)
        self.assertEqual(state["turn"], 2)
        self.assertEqual(state["tariffs"]["USA"]["CHN"]["steel_metals"], 0.25)
        self.assertEqual(state["tariffs"]["CHN"]["USA"]["steel_metals"], 0.0)
        # Turn 2 end: tit-for-tat retaliation lands.
        mock_engine.end_turn(state, {"actor": "USA"}, CFG)
        self.assertEqual(state["tariffs"]["CHN"]["USA"]["steel_metals"], 0.25)
        self.assertTrue(any("retaliates" in e for e in state["events"]))
        self.assertNotEqual(state["metrics"]["USA"]["gdp_index"], 100.0)

    def test_level_clamped_to_ceiling(self):
        state = mock_engine.initial_state(CFG)
        mock_engine.apply_set_tariff(
            state,
            {"actor": "USA", "partner": "CHN", "sector": "energy", "level": 5.0},
            CFG,
        )
        self.assertEqual(state["pending"]["USA"]["CHN"]["energy"], CFG["tariff_ceiling"])

    def test_main_roundtrip_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            req = tmp / "request.json"
            resp = tmp / "response.json"
            state_path = tmp / "state.json"
            req.write_text(json.dumps(
                {"type": "set_tariff", "actor": "USA", "partner": "CHN",
                 "sector": "energy", "level": 0.1}
            ))
            code = mock_engine.main([str(req), str(resp), str(state_path)])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(resp.read_text())["pending"]["USA"]["CHN"]["energy"], 0.1)
            self.assertTrue(state_path.exists())


if __name__ == "__main__":
    unittest.main()
