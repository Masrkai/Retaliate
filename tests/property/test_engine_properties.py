"""PROPERTY tier (hard): seeded-random invariant sweeps (docs/testing.md).

Stdlib unittest + a fixed-seed RNG instead of a property library (no new
dependency; matches the existing seeded random-revision test in
test_multi_country_engine.py). The seed is part of the test: a failure
reproduces exactly, and the sequence that broke an invariant can be read
off the subTest label. Every assertion here is a HARD invariant from
tests/unit/test_engine_invariants.py, checked at points no hand-written
case enumerates - random tariff matrices and random multi-turn games.
"""
import copy
import math
import os
import random
import sys
import unittest
from pathlib import Path

# Long seeded sweeps are opt-in (round 2 decision): the default run executes
# everything except these; RETALIATE_LONG_TESTS=1 enables them locally/CI-nightly.
LONG_TESTS = os.environ.get("RETALIATE_LONG_TESTS") == "1"
skip_unless_long = unittest.skipUnless(
    LONG_TESTS, "long property sweep; set RETALIATE_LONG_TESTS=1 to run")

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from tradewar.engine import multi_country

CFG = multi_country.load_config()
ACTORS = multi_country.country_ids(CFG)
SECTORS = multi_country.sector_ids(CFG)
NONNEGATIVE_KEYS = (
    "consumer_loss", "producer_gain", "diverted_producer_gain",
    "imported_input_cost", "export_producer_loss", "tariff_revenue",
    "diverted_volume", "domestic_diverted_volume", "unmet_demand",
    "export_restricted_volume", "transshipped_volume", "seized_volume",
)
LEVELS = (0.0, 0.05, 0.10, 0.25, 0.40, 0.50, 0.75, 1.0)
TIERS = ("low", "medium", "high")


def random_tariffs(rng):
    return {
        i: {j: {s: rng.choice(LEVELS) for s in SECTORS} for j in ACTORS}
        for i in ACTORS
    }


def assert_outcome_bounds(case, out, label):
    case.assertTrue(math.isfinite(out["world_trade_index"]), label)
    case.assertGreaterEqual(out["world_trade_index"], 0.0, label)
    case.assertLessEqual(out["world_trade_index"], 100.0 + 1e-6, label)
    case.assertGreaterEqual(out["world_trade_volume"], 0.0, label)
    for i, by_j in out["trade_flows"].items():
        for j, by_s in by_j.items():
            for s, value in by_s.items():
                case.assertTrue(math.isfinite(value), f"{label}: {i}->{j} {s}")
                case.assertGreaterEqual(value, 0.0, f"{label}: {i}->{j} {s}")
    for cid, c in out["countries"].items():
        case.assertTrue(math.isfinite(c["welfare_change"]), f"{label}: {cid}")
        for key in NONNEGATIVE_KEYS:
            case.assertGreaterEqual(c[key], 0.0, f"{label}: {cid}.{key}")


class TestRandomOutcomeProperties(unittest.TestCase):
    def test_random_tariff_matrices_keep_outcome_bounds(self):
        # Why: compute_outcomes is pure and stateless (Mechanics 5.8) and is
        # the shared oracle for the Nash benchmark and the JAX env - its
        # bounds must hold for EVERY tariff matrix, not just the written
        # cases. 25 seeded matrices sample the corners unit tests miss.
        rng = random.Random(20270102)
        for trial in range(25):
            out = multi_country.compute_outcomes(random_tariffs(rng), CFG)
            assert_outcome_bounds(self, out, f"matrix trial {trial}")

    def test_random_matrices_keep_welfare_identity(self):
        # Why: the 5.8 decomposition identity must hold at arbitrary points,
        # including where capacity/transshipment terms bind - a term added
        # to consumer_loss without the welfare side (or vice versa) breaks
        # it here even if the written cases pass.
        rng = random.Random(777)
        for trial in range(10):
            out = multi_country.compute_outcomes(random_tariffs(rng), CFG)
            for cid, c in out["countries"].items():
                expected = (
                    -c["consumer_loss"] + c["producer_gain"] + c["diverted_producer_gain"]
                    - c["imported_input_cost"] - c["export_producer_loss"] + c["tariff_revenue"]
                )
                self.assertAlmostEqual(
                    c["welfare_change"], expected, places=6, msg=f"trial {trial} {cid}"
                )


class TestRandomGameProperties(unittest.TestCase):
    def _play_random_game(self, seed, turns=15):
        cfg = copy.deepcopy(CFG)
        cfg["shocks"] = dict(cfg.get("shocks") or {}, enabled=False)
        rng = random.Random(seed)
        state = multi_country.initial_state(cfg)
        cap = float(cfg["political_capital"]["cap"])
        for turn in range(turns):
            actions = {}
            for _ in range(rng.randrange(0, 9)):
                actor = rng.choice(ACTORS)
                actions.setdefault(actor, []).append({
                    "type": rng.choice(("raise_tariff", "cut_tariff")),
                    "partner": rng.choice([a for a in ACTORS if a != actor]),
                    "sector": rng.choice(SECTORS),
                    "tier": rng.choice(TIERS),
                })
            multi_country.end_turn(state, {}, cfg, agent_actions=actions)
            with self.subTest(seed=seed, turn=turn):
                for cid in ACTORS:
                    self.assertGreaterEqual(state["approval"][cid], 0.0, cid)
                    self.assertLessEqual(state["approval"][cid], 100.0, cid)
                    self.assertGreaterEqual(state["political_capital"][cid], 0.0, cid)
                    self.assertLessEqual(state["political_capital"][cid], cap, cid)
                for i in ACTORS:
                    for j in ACTORS:
                        if i == j:
                            continue
                        for s in SECTORS:
                            level = state["tariffs"][i][j][s]
                            self.assertGreaterEqual(level, 0.0, f"{i}->{j} {s}")
                            self.assertLessEqual(
                                level, float(cfg["tariff_ceiling"]), f"{i}->{j} {s}"
                            )
                assert_outcome_bounds(self, state["outcomes"], f"seed {seed} turn {turn}")
        return state

    def test_random_games_keep_meter_and_tariff_bounds(self):
        # Why: end_turn is the only stateful path (meters, capital, deals,
        # shocks-off here) - illegal/over-budget random actions must be
        # filtered by the mask/capital rules, never corrupting bounds.
        # Three seeded games x 15 turns cover recovery from approval
        # collapses and capital exhaustion that one written case cannot.
        for seed in (1, 42, 2027):
            self._play_random_game(seed)

    def test_random_game_is_deterministic_per_seed(self):
        # Why: seeded shocks/action RNG are the only randomness sources;
        # the same seed must replay bit-identical tariffs and meters, or
        # save/load/replay (M6) and paired-seed evaluation (M4) are void.
        first = self._play_random_game(99, turns=8)
        second = self._play_random_game(99, turns=8)
        self.assertEqual(first["tariffs"], second["tariffs"])
        self.assertEqual(first["approval"], second["approval"])
        self.assertEqual(first["political_capital"], second["political_capital"])


if __name__ == "__main__":
    unittest.main()
