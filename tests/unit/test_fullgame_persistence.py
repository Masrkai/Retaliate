"""HARD tier (round 3): full-length scenario playthroughs + persistence.

Rounds 1-2 exercised scenarios as spot checks (apply + one
check_outcome) and controller episodes of 2-3 turns. This file plays
the shipped path at full length:

- every preset in configs/scenarios/ is played to a terminal outcome
  by scripted policies: do-nothing reaches the win conditions at
  turn 20, and a maximally hawkish script reaches the approval lose
  condition - both paths reachable, neither vacuous;
- save/load/continue equals uninterrupted play: a state saved at a
  turn boundary, JSON round-tripped and re-normalized (the file
  protocol load path, including the round-3 reputation preservation),
  then continued with the recorded actions, lands exactly on the
  uninterrupted final state - shocks included, since Python draws
  are seeded by (cfg seed, turn) and therefore replay-deterministic;
- replay equals the original episode at full length.

Round-3 finding pinned as KNOWN-13: at one turn boundary (split 6
of the seed-7 episode below) the loaded outcomes differ from the
saved ones - a modifier active during that turn (shock/subsidy
window) has already expired in the stored post-turn state, so
recompute-on-load drops it. Tariffs and meters are identical and
the game reconverges after the next end_turn; only the loaded
dashboard outcome for that single boundary turn is affected.
"""
import copy
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from tradewar.agents.registry import build_composition, load_roster
from tradewar.engine import multi_country
from tradewar.game.controller import replay_game, replay_to_turn, run_episode, save_game
from tradewar.game.scenarios import apply_scenario, check_outcome, load_scenario

PRESETS = ("bilateral_escalation", "single_sector_tariff", "multi_front_war")


def _play(cfg, scenario, actions_for, max_turns=30):
    state = apply_scenario(cfg, scenario)
    outcome = check_outcome(state, cfg, scenario)
    played = 0
    while outcome["status"] == "ongoing" and played < max_turns:
        multi_country.end_turn(state, {}, cfg, agent_actions=actions_for(state))
        played += 1
        outcome = check_outcome(state, cfg, scenario)
    return state, outcome, played


def _do_nothing(state):
    return {}


def _hawk_all(cfg):
    ids = multi_country.country_ids(cfg)

    def actions_for(state):
        actions = {}
        for actor in ids:
            acts = []
            for partner in ids:
                if partner == actor:
                    continue
                for sector in ("electronics", "steel_metals", "agri_food"):
                    acts.append({"type": "raise_tariff", "partner": partner,
                                 "sector": sector, "tier": "high"})
            actions[actor] = acts[:4]  # action_budget slots, deterministic script
        return actions

    return actions_for


class TestScenarioPlaythroughs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = multi_country.load_config()

    def test_do_nothing_wins_every_preset_at_turn_20(self):
        # Why: a preset whose win is unreachable (or reached at a
        # different turn than its conditions say) is broken data, not
        # difficulty. Baseline (round-3 dry-run): all three presets
        # win at state turn 20 with only the seeded initial tariffs.
        for preset_id in PRESETS:
            with self.subTest(preset=preset_id):
                scenario = load_scenario(preset_id)
                state, outcome, _played = _play(self.cfg, scenario, _do_nothing)
                self.assertEqual(outcome["status"], "won")
                self.assertEqual(state["turn"], 20)

    def test_hawk_all_loses_every_preset_by_approval(self):
        # Why: the lose path must be reachable by play, not only by
        # hand-editing state["approval"] as in the round-1/2 spot
        # checks. Maximal raises from every actor collapse USA
        # approval through the price/employment signals.
        for preset_id in PRESETS:
            with self.subTest(preset=preset_id):
                scenario = load_scenario(preset_id)
                state, outcome, played = _play(self.cfg, scenario, _hawk_all(self.cfg))
                self.assertEqual(outcome["status"], "lost")
                self.assertLessEqual(played, 20)
                approval_mets = [row for row in outcome["lose_checks"]
                                 if row["metric"] == "approval" and row["met"]]
                self.assertTrue(approval_mets, "lose must fire on the approval condition")
                self.assertLessEqual(state["approval"]["USA"], 20.0)


class TestPersistenceEquivalence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = multi_country.load_config()
        cls.composition = build_composition(
            multi_country.country_ids(cls.cfg), load_roster())
        cls.episode = run_episode(cls.cfg, cls.composition, turns=10, seed=7)
        cls.record = {
            "actions_by_turn": cls.episode["actions_by_turn"],
        }

    def _assert_same_meters(self, got, want, label):
        for field in ("turn", "tariffs", "political_capital", "approval", "reserves"):
            self.assertEqual(got[field], want[field], f"{label}: {field}")

    def _assert_same_outcomes(self, got, want, label):
        for cid, row in want["outcomes"]["countries"].items():
            for key in ("welfare_pct_gdp", "reward_equal_weight"):
                self.assertAlmostEqual(
                    got["outcomes"]["countries"][cid][key], row[key],
                    places=9, msg=f"{label}: {cid}.{key}")
            for component, value in row["reward_components"].items():
                self.assertAlmostEqual(
                    got["outcomes"]["countries"][cid]["reward_components"][component],
                    value, places=9, msg=f"{label}: {cid}.reward_components.{component}")
        self.assertAlmostEqual(
            got["outcomes"]["world_trade_index"],
            want["outcomes"]["world_trade_index"], places=9, msg=f"{label}: world index")

    def _assert_same_game(self, got, want, label):
        self._assert_same_meters(got, want, label)
        self._assert_same_outcomes(got, want, label)

    def test_replay_equals_uninterrupted_episode(self):
        replayed = replay_game(self.record, self.cfg)
        self._assert_same_game(replayed, self.episode["final_state"], "replay")

    def test_save_load_continue_equals_uninterrupted(self):
        final = self.episode["final_state"]
        for split in (3, 6, 9):
            with self.subTest(split_turns=split):
                # State after `split` turns == replay_to_turn(split+1).
                boundary = replay_to_turn(self.record, self.cfg, split + 1)
                loaded = multi_country._normalize_state(
                    json.loads(json.dumps(boundary)), self.cfg)
                # Meters/tariffs always survive load exactly. Outcomes
                # survive too except at the KNOWN-13 boundary (split 6),
                # where the modifier active during that turn expired
                # before the state was stored.
                self._assert_same_meters(loaded, boundary, f"load@{split}")
                for cid, row in boundary["outcomes"]["countries"].items():
                    self.assertAlmostEqual(
                        loaded["outcomes"]["countries"][cid]["reward_components"]["reputation"],
                        row["reward_components"]["reputation"], places=9,
                        msg=f"load@{split}: {cid}.reputation preserved")
                if split == 6:
                    self.assertNotAlmostEqual(
                        loaded["outcomes"]["countries"]["USA"]["welfare_pct_gdp"],
                        boundary["outcomes"]["countries"]["USA"]["welfare_pct_gdp"],
                        places=9, msg="KNOWN-13: expiring modifier dropped on load")
                else:
                    self._assert_same_outcomes(loaded, boundary, f"load@{split}")
                for actions in self.episode["actions_by_turn"][split:]:
                    multi_country.end_turn(loaded, {}, self.cfg, agent_actions=actions)
                self._assert_same_game(loaded, final, f"continue@{split}")

    def test_save_game_file_roundtrip_preserves_game(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "save.json"
            record = save_game(
                path, self.episode["final_state"], self.cfg, self.composition,
                seed=7, actions_by_turn=self.episode["actions_by_turn"])
            replayed = replay_game(record, self.cfg)
        self._assert_same_game(replayed, self.episode["final_state"], "file-roundtrip")


if __name__ == "__main__":
    unittest.main()
