"""Hard stylized-fact gates (docs/training.md section 3.1, questions 6.4).

Controlled cases isolate each fact; full-game magnitudes stay
advisory. These mirror the engine-level checks in
tests/unit/test_multi_country_engine.py at the balance-test layer
so the hard/advisory ruling has its own runnable home.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from tradewar.engine import multi_country


def _zero_tariffs(cfg):
    return {
        i: {j: {s: 0.0 for s in multi_country.sector_ids(cfg)}
            for j in multi_country.country_ids(cfg)}
        for i in multi_country.country_ids(cfg)
    }


class TestStylizedFactsHardGates(unittest.TestCase):
    def setUp(self):
        self.cfg = multi_country.load_config()

    def test_retaliation_lowers_both_sides(self):
        free = multi_country.compute_outcomes(_zero_tariffs(self.cfg), self.cfg)
        war = _zero_tariffs(self.cfg)
        for sector in multi_country.sector_ids(self.cfg):
            war["USA"]["CHN"][sector] = 0.25
            war["CHN"]["USA"][sector] = 0.25
        war_out = multi_country.compute_outcomes(war, self.cfg)
        for cid in ("USA", "CHN"):
            self.assertLess(
                war_out["countries"][cid]["welfare_pct_gdp"],
                free["countries"][cid]["welfare_pct_gdp"],
            )
        self.assertLess(war_out["world_trade_index"], 100.0)

    def test_third_country_gains_from_diversion(self):
        base = multi_country.compute_outcomes(_zero_tariffs(self.cfg), self.cfg)
        tariffs = _zero_tariffs(self.cfg)
        for sector in multi_country.sector_ids(self.cfg):
            tariffs["USA"]["CHN"][sector] = 0.25
        out = multi_country.compute_outcomes(tariffs, self.cfg)
        self.assertGreater(
            out["countries"]["MEX"]["diverted_producer_gain"],
            base["countries"]["MEX"]["diverted_producer_gain"],
        )

    def test_larger_economy_hurt_less_symmetric_case(self):
        free = multi_country.compute_outcomes(_zero_tariffs(self.cfg), self.cfg)
        tariffs = _zero_tariffs(self.cfg)
        for sector in multi_country.sector_ids(self.cfg):
            tariffs["USA"]["BRA"][sector] = 0.25
            tariffs["BRA"]["USA"][sector] = 0.25
        out = multi_country.compute_outcomes(tariffs, self.cfg)
        usa_loss = free["countries"]["USA"]["welfare_pct_gdp"] - out["countries"]["USA"]["welfare_pct_gdp"]
        bra_loss = free["countries"]["BRA"]["welfare_pct_gdp"] - out["countries"]["BRA"]["welfare_pct_gdp"]
        self.assertLess(usa_loss, bra_loss)


if __name__ == "__main__":
    unittest.main()
