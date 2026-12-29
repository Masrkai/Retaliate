"""M5 league tests: Elo math, round-robin shape, exploiter check (fast config)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from tradewar.engine import multi_country
from tradewar.envs.jax_env import make_env
from tradewar.training import league


class TestElo(unittest.TestCase):
    def test_expected_even_and_favourite(self):
        self.assertAlmostEqual(league.elo_expected(1500, 1500), 0.5)
        self.assertGreater(league.elo_expected(1700, 1500), 0.5)

    def test_update_win_moves_ratings_and_conserves_sum(self):
        new_a, new_b = league.elo_update(1500, 1500, 1.0)
        self.assertEqual((new_a, new_b), (1516.0, 1484.0))
        self.assertAlmostEqual(new_a + new_b, 3000.0)


class TestLeague(unittest.TestCase):
    def setUp(self):
        self.cfg = multi_country.load_config()
        self.env = make_env()
        self.members = [
            {"name": "h", "core": "hawk"},
            {"name": "d", "core": "dove"},
            {"name": "u", "core": "utility"},
        ]

    def test_round_robin_shape(self):
        result = league.run_league(
            self.cfg, self.members, self.env, seeds=(0,), turns=3
        )
        self.assertEqual(len(result["matches"]), 3)
        self.assertEqual(
            {r["name"] for r in result["ranking"]}, {"h", "d", "u"}
        )
        for row in result["dashboard"].values():
            self.assertEqual(row["games_as_focal"], 2)
            self.assertIn("focal_reward_mean", row)
            self.assertIn("world_trade_index_mean", row)
        # Elo pair updates conserve the total rating pool.
        self.assertAlmostEqual(sum(result["ratings"].values()), 4500.0)

    def test_exploiter_finds_best_response(self):
        result = league.exploiter_test(
            self.cfg, self.members[0], ("hawk", "dove", "utility"),
            self.env, seeds=(0,), turns=3,
        )
        self.assertEqual(result["frozen_member"], "h")
        self.assertEqual(len(result["candidates"]), 3)
        self.assertIsNotNone(result["best_response"])
        if result["brittle"]:
            self.assertGreater(
                result["best_response"]["focal_reward_mean"],
                result["self_seat_mean"] + result["margin"],
            )

    def test_default_members_learned_only_when_checkpoint_exists(self):
        members = league.default_members()
        classical = [m for m in members if m["core"] != "learned"]
        self.assertEqual(len(classical), 5)
        for member in members:
            if member["core"] == "learned":
                self.assertTrue(
                    (league.REPO_ROOT / member["checkpoint"]).exists()
                )


if __name__ == "__main__":
    unittest.main()
