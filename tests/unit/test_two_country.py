"""Unit tests for the M1 two-country/one-sector engine (stdlib unittest)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from tradewar.engine import two_country

CFG = two_country.load_config()


def tariffs(a_on_b=0.0, b_on_a=0.0):
    return {"A": {"B": a_on_b}, "B": {"A": b_on_a}}


class TestTwoCountryEngine(unittest.TestCase):
    def test_initial_state_is_free_trade(self):
        state = two_country.initial_state(CFG)
        self.assertEqual(state["engine"], "two_country_one_sector")
        self.assertEqual(state["turn"], 1)
        self.assertEqual(state["tariffs"], tariffs())
        for cid in ("A", "B"):
            self.assertEqual(state["outcomes"]["countries"][cid]["welfare_change"], 0.0)
        self.assertEqual(state["outcomes"]["world_trade_index"], 100.0)
        self.assertEqual(state["outcomes"]["baseline_world_trade_volume"], 130.0)

    def test_set_tariff_queues_until_end_turn(self):
        state = two_country.initial_state(CFG)
        two_country.apply_set_tariff(
            state, {"actor": "A", "partner": "B", "level": 0.25}, CFG
        )
        self.assertEqual(state["pending"]["A"]["B"], 0.25)
        self.assertEqual(state["tariffs"]["A"]["B"], 0.0)
        two_country.end_turn(state, {}, CFG)
        self.assertEqual(state["turn"], 2)
        self.assertEqual(state["tariffs"]["A"]["B"], 0.25)
        self.assertEqual(state["pending"], {})
        self.assertGreater(
            state["outcomes"]["countries"]["A"]["tariff_revenue"], 0.0
        )
        self.assertLess(state["outcomes"]["world_trade_index"], 100.0)

    def test_level_clamped_and_validated(self):
        state = two_country.initial_state(CFG)
        two_country.apply_set_tariff(
            state, {"actor": "A", "partner": "B", "level": 5.0}, CFG
        )
        self.assertEqual(state["pending"]["A"]["B"], CFG["tariff_ceiling"])
        with self.assertRaises(ValueError):
            two_country.apply_set_tariff(
                state, {"actor": "A", "partner": "A", "level": 0.1}, CFG
            )
        with self.assertRaises(ValueError):
            two_country.apply_set_tariff(
                state, {"actor": "A", "partner": "ZZ", "level": 0.1}, CFG
            )

    def test_volume_falls_and_stays_nonnegative(self):
        free = two_country.compute_outcomes(tariffs(), CFG)
        war = two_country.compute_outcomes(tariffs(1.0, 1.0), CFG)
        self.assertLess(war["world_trade_volume"], free["world_trade_volume"])
        self.assertGreaterEqual(war["world_trade_volume"], 0.0)
        self.assertLess(war["countries"]["A"]["welfare_change"], 0.0)
        self.assertLess(war["countries"]["B"]["welfare_change"], 0.0)

    def test_deterministic(self):
        first = two_country.compute_outcomes(tariffs(0.1, 0.2), CFG)
        second = two_country.compute_outcomes(tariffs(0.1, 0.2), CFG)
        self.assertEqual(first, second)

    def test_main_roundtrip_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            req, resp, state_path = tmp / "r.json", tmp / "o.json", tmp / "s.json"
            req.write_text(json.dumps(
                {"type": "set_tariff", "actor": "B", "partner": "A", "level": 0.1}
            ))
            self.assertEqual(two_country.main([str(req), str(resp), str(state_path)]), 0)
            self.assertEqual(json.loads(resp.read_text())["pending"]["B"]["A"], 0.1)
            req.write_text(json.dumps({"type": "end_turn"}))
            self.assertEqual(two_country.main([str(req), str(resp), str(state_path)]), 0)
            state = json.loads(resp.read_text())
            self.assertEqual(state["tariffs"]["B"]["A"], 0.1)
            self.assertEqual(state["turn"], 2)


if __name__ == "__main__":
    unittest.main()
