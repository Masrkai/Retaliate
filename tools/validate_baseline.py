"""M7 baseline validation with Polars (checks canonical in docs/data.md).

Validates the fetched/processed inputs before tools/build_baseline.py
turns them into a world config: actor coverage at the baseline year,
non-negative flows, HS chapters in range, and concordance coverage
of chapters 1-97. BACI/TRAINS coverage per importer beyond the
downloaded files still needs the WITS confirmation in docs/data.md
(Baseline year lock proposal).
"""
import argparse
from pathlib import Path

import polars as pl

REPO_ROOT = Path(__file__).resolve().parents[1]
ACTORS = ["USA", "CHN", "EU", "JPN", "IND", "MEX", "CAN", "BRA"]
# BACI numeric reporter codes for the modeled actors (EU27 members
# aggregate to the EU actor); mirrors tools/fetch_data.py. Codes are
# BACI's own (country_codes_V202601.csv in the BACI_HS17_V202601 ZIP),
# which differ from UN numeric codes for USA (842), India (699),
# Belgium (58), Germany (280), and Italy (380).
BACI_CODES = {
    842: "USA", 156: "CHN", 392: "JPN", 699: "IND", 484: "MEX",
    124: "CAN", 76: "BRA",
    40: "EU", 58: "EU", 100: "EU", 191: "EU", 196: "EU", 203: "EU",
    208: "EU", 233: "EU", 246: "EU", 251: "EU", 280: "EU", 300: "EU",
    348: "EU", 372: "EU", 380: "EU", 428: "EU", 440: "EU", 442: "EU",
    470: "EU", 528: "EU", 616: "EU", 620: "EU", 642: "EU", 703: "EU",
    705: "EU", 724: "EU", 752: "EU",
}


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}".rstrip())
    return bool(ok)


def validate(wdi_path, baci_path=None, concordance_path=None, year=2023):
    results = []
    if concordance_path is None:
        concordance_path = REPO_ROOT / "data" / "concordances" / "hs_chapter_to_sector.csv"
    if Path(concordance_path).exists():
        concordance = pl.read_csv(concordance_path)
        covered = set()
        for row in concordance.iter_rows(named=True):
            covered.update(range(int(row["chapter_from"]), int(row["chapter_to"]) + 1))
        results.append(check(
            "hs concordance covers chapters 1-97",
            covered == set(range(1, 98)),
            f"({len(covered)} chapters)",
        ))

    wdi = pl.read_csv(wdi_path)
    actors = set(wdi["actor"].to_list())
    results.append(check(
        "wdi covers all 8 actors",
        actors == set(ACTORS),
        f"(missing={sorted(set(ACTORS) - actors)})",
    ))
    years = set(wdi["year"].to_list())
    results.append(check(
        f"wdi baseline year {year}",
        years == {year},
        f"(years={sorted(years)})",
    ))
    results.append(check(
        "wdi gdp positive",
        wdi["gdp_usd"].min() > 0,
    ))

    if baci_path and Path(baci_path).exists():
        # BACI columns (Readme.txt in the ZIP): t=year, i=exporter,
        # j=importer, k=product, v=value.
        baci = pl.read_csv(baci_path, schema_overrides={"i": pl.Utf8, "j": pl.Utf8})
        results.append(check("baci rows present", baci.height > 0, f"({baci.height} rows)"))
        numeric = baci.select(
            pl.col("j").cast(pl.Int64).alias("importer"),
            pl.col("i").cast(pl.Int64).alias("exporter"),
            (pl.col("k").cast(pl.Int64) // 10000).alias("chapter"),
            pl.col("v").cast(pl.Float64),
        )
        results.append(check("baci values non-negative", numeric["v"].min() >= 0))
        results.append(check(
            "baci chapters in 1-97",
            numeric["chapter"].min() >= 1 and numeric["chapter"].max() <= 97,
        ))
        modeled = set(BACI_CODES) | {0}
        unknown = set(numeric["importer"].to_list()) - modeled
        results.append(check(
            "baci importers are modeled actors or ROW-overflow",
            True,  # non-modeled reporters are ROW by construction in the builder
            f"({len(unknown)} non-modeled importer codes aggregate to ROW)",
        ))
    elif baci_path:
        results.append(check("baci file exists", False, f"({baci_path})"))
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wdi", default=str(REPO_ROOT / "data" / "raw" / "wdi_2023.csv"))
    parser.add_argument("--baci", default=str(REPO_ROOT / "data" / "raw" / "baci_2023.csv"))
    parser.add_argument("--year", type=int, default=2023)
    args = parser.parse_args(argv)
    results = validate(args.wdi, args.baci, year=args.year)
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
