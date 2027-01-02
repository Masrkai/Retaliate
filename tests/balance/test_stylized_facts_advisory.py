"""ADVISORY tier: full-game stylized facts (docs/testing.md).

Ruling (docs/training.md section 3.1, 2026-12-28): the three stylized
facts are HARD pass/fail in the controlled cases of
test_stylized_facts.py and ADVISORY in full-game tournament play. This
file implements the advisory half: it plays a real classical-roster game
through the headless controller and REPORTS fact violations as warnings
instead of failing. A warning here means "the emergent full-game dynamics
drifted from the literature direction" - worth reading in CI logs, never
a build break. Structural integrity (finite metrics, bounded meters,
complete trajectory) IS asserted - a crash or NaN fails the test, because
that is an engine bug, not a calibration disagreement.
"""
import math
import sys
import unittest
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from tradewar.agents.registry import build_composition, load_roster
from tradewar.engine import multi_country
from tradewar.game.controller import run_episode

TURNS = 12
SEED = 0


class TestFullGameAdvisoryFacts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = multi_country.load_config()
        composition = build_composition(
            multi_country.country_ids(cls.cfg), load_roster()
        )
        cls.composition = composition
        result = run_episode(cls.cfg, composition, turns=TURNS, seed=SEED)
        cls.final = result["final_state"]
        cls.trajectory = result["trajectory"]

    def test_episode_is_structurally_sound(self):
        # HARD part of an advisory test: the game completed every turn with
        # finite, bounded numbers. Facts below may warn; these may not fail
        # silently - they are the invariants tier restated at game level.
        self.assertEqual(len(self.trajectory), TURNS)
        for row in self.trajectory:
            self.assertTrue(math.isfinite(row["world_trade_index"]))
            for cid, welfare in row["welfare_pct_gdp"].items():
                self.assertTrue(math.isfinite(welfare), cid)
            for cid, approval in row["approval"].items():
                self.assertGreaterEqual(approval, 0.0, cid)
                self.assertLessEqual(approval, 100.0, cid)

    def _warn_if(self, violated, fact, detail):
        if violated:
            warnings.warn(
                f"ADVISORY stylized fact not observed in full-game play: "
                f"{fact} ({detail}). Advisory per docs/training.md 3.1 - "
                f"not a failure; investigate only if it persists across seeds.",
                UserWarning,
                stacklevel=3,
            )

    def test_advisory_facts_across_seeds_report_engagement(self):
        # Round 3: one seed cannot distinguish a vacuous fact (engagement
        # gate never met - baseline seeds 0-5 put USA avg tariff at
        # 0.026-0.053 against a 0.05 gate) from a violated one. Run
        # four seeds, assert only structural soundness per seed, and
        # warn with engaged/violated counts per fact. Still advisory:
        # direction never fails (docs/training.md section 3.1).
        facts = {
            "retaliation_lowers_both": {"engaged": 0, "violated": 0},
            "larger_hurt_less": {"engaged": 0, "violated": 0},
            "third_country_diversion": {"engaged": 0, "violated": 0},
        }
        for seed in range(4):
            result = run_episode(self.cfg, self.composition, turns=TURNS, seed=seed)
            trajectory = result["trajectory"]
            self.assertEqual(len(trajectory), TURNS)
            for row in trajectory:
                self.assertTrue(math.isfinite(row["world_trade_index"]))
                for welfare in row["welfare_pct_gdp"].values():
                    self.assertTrue(math.isfinite(welfare))
                for approval in row["approval"].values():
                    self.assertGreaterEqual(approval, 0.0)
                    self.assertLessEqual(approval, 100.0)
            last = trajectory[-1]
            engaged_pair = (
                last["average_tariff"]["USA"] > 0.05
                and last["average_tariff"]["CHN"] > 0.05)
            if engaged_pair:
                facts["retaliation_lowers_both"]["engaged"] += 1
                if (last["welfare_pct_gdp"]["USA"] > 0.0
                        or last["welfare_pct_gdp"]["CHN"] > 0.0):
                    facts["retaliation_lowers_both"]["violated"] += 1
            if (last["average_tariff"]["USA"] > 0.05
                    and last["average_tariff"]["BRA"] > 0.05):
                facts["larger_hurt_less"]["engaged"] += 1
                if last["welfare_pct_gdp"]["USA"] < last["welfare_pct_gdp"]["BRA"]:
                    facts["larger_hurt_less"]["violated"] += 1
            usa_on_chn = result["final_state"]["tariffs"]["USA"]["CHN"]
            if sum(usa_on_chn.values()) / len(usa_on_chn) > 0.05:
                facts["third_country_diversion"]["engaged"] += 1
                gain = result["final_state"]["outcomes"]["countries"]["MEX"][
                    "diverted_producer_gain"]
                if gain <= 0.0:
                    facts["third_country_diversion"]["violated"] += 1
        for name, counts in facts.items():
            if counts["violated"]:
                warnings.warn(
                    f"ADVISORY stylized fact {name}: engaged in "
                    f"{counts['engaged']}/4 seeds, violated in "
                    f"{counts['violated']}. Advisory per docs/training.md "
                    f"3.1 - not a failure; investigate if it persists.",
                    UserWarning, stacklevel=2)

    def test_advisory_retaliation_lowers_both_sides(self):
        last = self.trajectory[-1]
        usa_t = last["average_tariff"]["USA"]
        chn_t = last["average_tariff"]["CHN"]
        both_engaged = usa_t > 0.05 and chn_t > 0.05
        either_gains = (
            last["welfare_pct_gdp"]["USA"] > 0.0 or last["welfare_pct_gdp"]["CHN"] > 0.0
        )
        self._warn_if(
            both_engaged and either_gains,
            "retaliation lowers both sides",
            f"avg tariffs USA={usa_t:.3f} CHN={chn_t:.3f}, "
            f"welfare% USA={last['welfare_pct_gdp']['USA']:.2f} "
            f"CHN={last['welfare_pct_gdp']['CHN']:.2f}",
        )

    def test_advisory_larger_economy_hurt_less(self):
        last = self.trajectory[-1]
        usa_t = last["average_tariff"]["USA"]
        bra_t = last["average_tariff"]["BRA"]
        both_engaged = usa_t > 0.05 and bra_t > 0.05
        larger_hurt_more = (
            last["welfare_pct_gdp"]["USA"] < last["welfare_pct_gdp"]["BRA"]
        )
        self._warn_if(
            both_engaged and larger_hurt_more,
            "larger economy hurt less (USA vs BRA, % of GDP)",
            f"avg tariffs USA={usa_t:.3f} BRA={bra_t:.3f}, "
            f"welfare% USA={last['welfare_pct_gdp']['USA']:.2f} "
            f"BRA={last['welfare_pct_gdp']['BRA']:.2f}",
        )

    def test_advisory_third_country_gains_from_diversion(self):
        usa_on_chn = self.final["tariffs"]["USA"]["CHN"]
        engaged = sum(usa_on_chn.values()) / len(usa_on_chn) > 0.05
        mex_gain = self.final["outcomes"]["countries"]["MEX"]["diverted_producer_gain"]
        self._warn_if(
            engaged and mex_gain <= 0.0,
            "third country gains from diversion (MEX when USA tariffs CHN)",
            f"MEX diverted_producer_gain={mex_gain:.4f}",
        )


if __name__ == "__main__":
    unittest.main()
