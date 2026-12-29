"""M7 tools tests: Polars validation + baseline build on synthetic fixtures."""
import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

from tradewar.engine import multi_country  # noqa: E402
import build_baseline  # noqa: E402
import validate_baseline  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
ACTORS = ["USA", "CHN", "EU", "JPN", "IND", "MEX", "CAN", "BRA"]


def _write_wdi(path):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["actor", "wdi_code", "year", "gdp_usd", "trade_pct_gdp"]
        )
        writer.writeheader()
        for actor in ACTORS:
            writer.writerow({
                "actor": actor, "wdi_code": actor, "year": 2023,
                "gdp_usd": 1_000_000_000_000, "trade_pct_gdp": 50.0,
            })


def _write_baci(path):
    rows = [
        # BACI columns t=year, i=exporter, j=importer, k=HS6, v=value
        # (codes are BACI's own: USA=842, DEU=280): USA imports from CHN
        # (electronics HS85) and DEU->EU (steel HS72);
        # CHN imports from USA (agri HS12) and from DEU->EU (electronics).
        (2023, 156, 842, 851712, 300.0),
        (2023, 280, 842, 720851, 100.0),
        (2023, 999, 842, 270900, 100.0),  # ROW energy
        (2023, 842, 156, 120100, 200.0),
        (2023, 280, 156, 847130, 50.0),
    ]
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["t", "i", "j", "k", "v"])
        writer.writerows(rows)


class TestM7Tools(unittest.TestCase):
    def test_validator_passes_on_fixtures(self):
        with tempfile.TemporaryDirectory() as tmp:
            wdi = Path(tmp) / "wdi.csv"
            baci = Path(tmp) / "baci.csv"
            _write_wdi(wdi)
            _write_baci(baci)
            results = validate_baseline.validate(wdi, baci, year=2023)
            self.assertTrue(all(results), results)

    def test_builder_config_valid_and_shares_sum(self):
        with tempfile.TemporaryDirectory() as tmp:
            wdi = Path(tmp) / "wdi.csv"
            baci = Path(tmp) / "baci.csv"
            _write_wdi(wdi)
            _write_baci(baci)
            cfg = build_baseline.build_config(
                wdi, baci,
                REPO / "data" / "concordances" / "hs_chapter_to_sector.csv",
                REPO / "configs" / "world" / "stylized_world.json",
            )
            multi_country.validate_config(cfg)
            usa = next(c for c in cfg["countries"] if c["id"] == "USA")
            self.assertAlmostEqual(sum(usa["import_shares"].values()), 1.0)
            self.assertGreater(usa["import_shares"]["CHN"], 0.0)
            self.assertGreater(usa["import_shares"]["EU"], 0.0)
            self.assertGreater(usa["import_shares"]["ROW"], 0.0)
            eu = next(c for c in cfg["countries"] if c["id"] == "EU")
            self.assertGreater(eu["export_mix"]["electronics"], 0.0)

    def test_builder_emits_measured_joint_flows(self):
        with tempfile.TemporaryDirectory() as tmp:
            wdi = Path(tmp) / "wdi.csv"
            baci = Path(tmp) / "baci.csv"
            _write_wdi(wdi)
            _write_baci(baci)
            cfg = build_baseline.build_config(
                wdi, baci,
                REPO / "data" / "concordances" / "hs_chapter_to_sector.csv",
                REPO / "configs" / "world" / "stylized_world.json",
            )
            flows = cfg["baseline_flows_bn"]
            # BACI v is thousand USD; bn USD = v / 1e6. Joint cells:
            # CHN(156) -> USA(842) HS85 electronics 300; USA -> CHN HS12
            # agri 200; ROW(999) -> USA HS27 energy 100; DEU/EU -> USA
            # HS72 steel 100 (and no EU electronics to USA in fixtures).
            self.assertAlmostEqual(flows["USA"]["CHN"]["electronics"], 300.0 / 1e6)
            self.assertAlmostEqual(flows["CHN"]["USA"]["agri_food"], 200.0 / 1e6)
            self.assertAlmostEqual(flows["USA"]["ROW"]["energy"], 100.0 / 1e6)
            self.assertAlmostEqual(flows["USA"]["EU"]["steel_metals"], 100.0 / 1e6)
            self.assertEqual(flows["USA"]["EU"]["electronics"], 0.0)
            # The engine consumes the measured matrix directly.
            engine_flows = multi_country.baseline_flows(cfg)
            self.assertAlmostEqual(
                engine_flows["USA"]["CHN"]["electronics"], 300.0 / 1e6
            )

    def test_real_concordances_cover_their_ranges(self):
        hs = build_baseline.load_concordance(
            REPO / "data" / "concordances" / "hs_chapter_to_sector.csv"
        )
        self.assertEqual(set(hs), set(range(1, 98)))


if __name__ == "__main__":
    unittest.main()
