"""M7 fetchers: download source data into data/raw/ with provenance rows.

Datasets and licenses are canonical in docs/data.md (Summary). This
script only downloads and records; preprocessing lives in
tools/build_baseline.py and validation in tools/validate_baseline.py.

Sources:
- WDI (default): public World Bank API, no account. GDP current USD
  (NY.GDP.MKTP.CD) and trade % of GDP (NE.TRD.GNFS.ZS) for the 8
  actors (EU as EUU aggregate) at the baseline year.
- BACI: direct CEPII ZIP download, no account, but the file name is
  release-specific, so pass --baci-url explicitly. The ZIP is kept
  under data/raw/ (gitignored) and extracted CSVs are filtered to
  the modeled actors/countries into data/raw/baci_<year>.csv.

Every fetch appends a row to data/processed/provenance_log.csv
(fields canonical in docs/data.md, Provenance log).
"""
import argparse
import csv
import io
import json
import urllib.request
import zipfile
from datetime import date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
BASELINE_YEAR = 2023

WDI_ACTORS = {
    "USA": "USA", "CHN": "CHN", "EU": "EUU", "JPN": "JPN",
    "IND": "IND", "MEX": "MEX", "CAN": "CAN", "BRA": "BRA",
}
WDI_INDICATORS = {
    "gdp_usd": "NY.GDP.MKTP.CD",
    "trade_pct_gdp": "NE.TRD.GNFS.ZS",
}
# BACI's own country codes (country_codes_V202601.csv), not UN numeric:
# USA is 842 and India is 699. Mirrors tools/validate_baseline.py.
BACI_ACTOR_CODES = {
    "USA": 842, "CHN": 156, "JPN": 392, "IND": 699, "MEX": 484,
    "CAN": 124, "BRA": 76,
}
# EU27 BACI reporter codes (aggregate to the EU actor in the builder).
BACI_EU27_CODES = {
    40, 58, 100, 191, 196, 203, 208, 233, 246, 251, 280, 300, 348,
    372, 380, 428, 440, 442, 470, 528, 616, 620, 642, 703, 705, 724, 752,
}
# EU27 member ISO3 codes at the 2023 pin (godot/maps/regions.csv EU rows).
EU27_ISO3 = [
    "AUT", "BEL", "BGR", "CYP", "CZE", "DEU", "DNK", "ESP", "EST",
    "FIN", "FRA", "GRC", "HRV", "HUN", "IRL", "ITA", "LTU", "LUX",
    "LVA", "MLT", "NLD", "POL", "PRT", "ROU", "SVK", "SVN", "SWE",
]


def append_provenance(row):
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    path = PROCESSED_DIR / "provenance_log.csv"
    fields = [
        "file", "dataset", "source_url", "retrieved_on", "baseline_year",
        "license", "attribution", "notes",
    ]
    write_header = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def fetch_wdi(year=BASELINE_YEAR):
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for actor, code in WDI_ACTORS.items():
        row = {"actor": actor, "wdi_code": code, "year": year}
        for name, indicator in WDI_INDICATORS.items():
            url = (
                "https://api.worldbank.org/v2/country/"
                f"{code}/indicator/{indicator}?date={year}&format=json"
            )
            with urllib.request.urlopen(url, timeout=60) as response:
                payload = json.loads(response.read())
            values = payload[1] or []
            row[name] = values[0]["value"] if values else None
        rows.append(row)
    out = RAW_DIR / f"wdi_{year}.csv"
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    append_provenance({
        "file": f"data/raw/{out.name}",
        "dataset": "World Bank WDI",
        "source_url": "https://api.worldbank.org/v2/country/{code}/indicator/{indicator}",
        "retrieved_on": date.today().isoformat(),
        "baseline_year": year,
        "license": "CC BY 4.0",
        "attribution": "The World Bank",
        "notes": "GDP current USD; trade % GDP. EU is the EUU aggregate.",
    })
    missing = [r["actor"] for r in rows if r["gdp_usd"] is None]
    if missing:
        raise ValueError(f"WDI fetch missing GDP for: {missing}")
    return out


def fetch_baci(url, year=BASELINE_YEAR):
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = RAW_DIR / f"baci_{year}.zip"
    if not (zip_path.exists() and zip_path.stat().st_size > 0):
        urllib.request.urlretrieve(url, zip_path)
    keep = set(BACI_ACTOR_CODES.values()) | BACI_EU27_CODES
    out = RAW_DIR / f"baci_{year}.csv"
    with zipfile.ZipFile(zip_path) as archive, \
            open(out, "w", newline="") as f_out:
        writer = None
        for name in archive.namelist():
            if not name.lower().endswith(".csv"):
                continue
            # BACI ZIPs hold one CSV per year (BACI_HS17_Y2023_*.csv);
            # keep only the baseline-year member.
            if f"_Y{year}" not in name and "country_codes" not in name:
                continue
            text = io.TextIOWrapper(archive.open(name), encoding="utf-8", newline="")
            reader = csv.DictReader(text)
            if writer is None:
                writer = csv.DictWriter(f_out, fieldnames=reader.fieldnames)
                writer.writeheader()
            for record in reader:
                try:
                    # BACI columns (Readme.txt): t=year, i=exporter,
                    # j=importer, k=product, v=value.
                    importer = int(float(record.get("j", "")))
                    exporter = int(float(record.get("i", "")))
                except (TypeError, ValueError):
                    continue
                if importer in keep or exporter in keep:
                    writer.writerow(record)
    append_provenance({
        "file": f"data/raw/{out.name}",
        "dataset": "CEPII BACI",
        "source_url": url,
        "retrieved_on": date.today().isoformat(),
        "baseline_year": year,
        "license": "Etalab Open Licence 2.0",
        "attribution": "CEPII; Gaulier and Zignago (2010)",
        "notes": "Filtered to modeled actors plus EU27 reporters; raw ZIP local-only.",
    })
    return out


def register_trains(path, year=BASELINE_YEAR):
    """Register a manually downloaded WITS/TRAINS export (M9).

    TRAINS bulk access needs a free WITS account (docs/data.md), so the
    CSV is produced outside this script; this leg validates the loader
    contract (importer/exporter/sector/applied_rate columns), copies it
    into data/raw/, and appends the provenance row. Builder aggregation
    (trade-weighted) lives in tools/build_baseline.py.
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        cols = {c.lower(): c for c in (reader.fieldnames or [])}
        needed = {"importer", "exporter", "sector", "applied_rate"}
        if not needed.issubset(cols):
            raise ValueError(
                f"TRAINS CSV needs columns {sorted(needed)}; got {reader.fieldnames}"
            )
        rows = sum(1 for _ in reader)
    out = RAW_DIR / f"trains_{year}.csv"
    out.write_bytes(Path(path).read_bytes())
    append_provenance({
        "file": f"data/raw/{out.name}",
        "dataset": "UNCTAD TRAINS via WITS",
        "source_url": "https://wits.worldbank.org (manual export, free WITS account)",
        "retrieved_on": date.today().isoformat(),
        "baseline_year": year,
        "license": "WITS/UNCTAD terms - verify derived-cell redistribution before release (docs/data.md)",
        "attribution": "UNCTAD TRAINS via WITS",
        "notes": f"Manual WITS export, {rows} rows, contract-validated by fetch_data.register_trains.",
    })
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, default=BASELINE_YEAR)
    parser.add_argument("--wdi", action="store_true", help="fetch WDI macro data")
    parser.add_argument("--baci-url", default=None, help="direct BACI ZIP URL")
    parser.add_argument("--trains-csv", default=None,
                        help="path to a manually exported WITS/TRAINS CSV to register")
    args = parser.parse_args(argv)
    if args.wdi:
        print(f"wrote {fetch_wdi(args.year)}")
    if args.baci_url:
        print(f"wrote {fetch_baci(args.baci_url, args.year)}")
    if args.trains_csv:
        print(f"wrote {register_trains(args.trains_csv, args.year)}")
    if not args.wdi and not args.baci_url and not args.trains_csv:
        parser.error("pass --wdi, --baci-url and/or --trains-csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
