"""Unit tests for the interactive Experiments Lab modules and runner."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from tradewar.experiments import active_learning, concept_drift, q_and_tree
from tradewar.experiments.runner import execute_request, main as runner_main


class TestExperimentsLab(unittest.TestCase):
    def test_q_and_tree_returns_valid_schema(self):
        res = q_and_tree.run({"episodes": 40, "horizon": 6, "tree_depth": 3, "opponent_policy": "tit_for_tat"})
        self.assertEqual(res["experiment"], "q_and_tree")
        self.assertTrue(res["nash"]["converged"])
        self.assertGreater(res["spne"]["nodes_visited"], 0)
        self.assertEqual(res["q_learning"]["total_states_2p"], 121)
        self.assertEqual(res["q_learning"]["total_states_8p"], 11 ** 8)
        self.assertGreaterEqual(len(res["chart"]["series"][0]["values"]), 2)

    def test_active_learning_strategies(self):
        for strat in ("entropy", "margin", "committee", "random"):
            res = active_learning.run({"strategy": strat, "pool_size": 120, "query_budget": 30, "init_size": 12, "batch_size": 6})
            self.assertEqual(res["experiment"], "active_learning")
            self.assertEqual(len(res["chart"]["series"]), 2)
            self.assertGreaterEqual(res["metrics"]["final_strategy_acc_pct"], 0.0)
            self.assertLessEqual(res["metrics"]["final_strategy_acc_pct"], 100.0)

    def test_concept_drift_detects_or_reports_shift(self):
        res = concept_drift.run({
            "focal_actor": "USA",
            "focal_policy": "band_keeper",
            "opponent_before": "band_keeper",
            "opponent_after": "beggar_thy_neighbor",
            "turns": 18,
            "drift_turn": 9,
            "shock_enabled": True,
        })
        self.assertEqual(res["experiment"], "concept_drift")
        self.assertEqual(len(res["chart"]["series"][0]["values"]), 18)
        self.assertEqual(res["chart"]["vline_index"], 8)

    def test_runner_request_response_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            req = Path(td) / "req.json"
            resp = Path(td) / "resp.json"
            req.write_text(json.dumps({"experiment": "q_and_tree", "params": {"episodes": 30, "tree_depth": 2}}))
            rc = runner_main(["--request", str(req), "--response", str(resp), "--no-save"])
            self.assertEqual(rc, 0)
            data = json.loads(resp.read_text())
            self.assertTrue(data["ok"])
            self.assertIn("elapsed_ms", data)

    def test_runner_unknown_experiment_returns_error(self):
        res = execute_request({"experiment": "nonexistent"}, save_run=False)
        self.assertFalse(res["ok"])
        self.assertIn("Unknown experiment", res["error"])


if __name__ == "__main__":
    unittest.main()
