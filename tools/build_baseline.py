"""M7 baseline builder: WDI + BACI (+ concordance) -> versioned world config.

Outputs configs/world/real_world_2023.json in the stylized schema
(docs/components/game_mechanics.md shapes), superseding
configs/world/stylized_world.json for the calibrated baseline once
BACI flows are present. Derived from data:
- gdp (bn USD) and openness (trade % GDP / 100) from WDI
- baseline_flows_bn: measured BACI value by (importer, exporter,
  sector), bn USD, via the HS chapter concordance
  (data/concordances/hs_chapter_to_sector.csv) - the joint matrix
  F[i,j,s] the engine consumes directly when present
- import_shares and export_mix (incl. ROW) from BACI aggregated by
  the same concordance (kept as derived marginals for compat)
Still interim (labelled in the output comment and docs/data.md):
output_share and lobbying carry over from the stylized config until
ICIO/output calibration, and global elasticities stay at the
interim stylized values until the sector lock.

Simplifications: EU openness uses the EUU aggregate (intra-EU trade
included, inflating openness); services shares are the goods-data
residual in the concordance; non-modeled reporters wash into ROW.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import polars as pl

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

_spec = importlib.util.spec_from_file_location(
    "validate_baseline", REPO_ROOT / "tools" / "validate_baseline.py"
)
_validate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_validate)
BACI_CODES = _validate.BACI_CODES
ACTORS = _validate.ACTORS


def _actor_of(code):
    return BACI_CODES.get(int(code), "ROW")


def load_concordance(path):
    frame = pl.read_csv(path)
    mapping = {}
    for row in frame.iter_rows(named=True):
        for chapter in range(int(row["chapter_from"]), int(row["chapter_to"]) + 1):
            mapping[chapter] = row["sector"]
    return mapping


def load_trains_matrices(path, actor_ids, sector_ids_list, weights=None):
    """Optional TRAINS CSV -> baseline_tariffs / mfn_ceiling / pref_floor.

    CSV contract (documented in docs/data.md): columns importer, exporter,
    sector (actor ids and engine sector ids), applied_rate, and optional
    mfn_rate / pref_rate. Rates are fractions; values > 2 are read as
    percents. Cells are trade-weighted means over rows: a per-row
    ``weight`` column wins, else ``weights`` maps
    (importer, exporter, sector) -> BACI bn USD (pass `flows_bn` from
    `build_config`), else rows count equally (pre-aggregated sector
    cells). Importer/exporter may also be BACI numeric codes. Returns
    {} when no usable rows exist.
    """
    frame = pl.read_csv(path, schema_overrides={"importer": pl.Utf8, "exporter": pl.Utf8, "sector": pl.Utf8})
    cols = {c.lower(): c for c in frame.columns}
    needed = {"importer": "importer", "exporter": "exporter", "sector": "sector", "applied_rate": "applied_rate"}
    if not all(k in cols for k in needed):
        raise ValueError(
            "TRAINS CSV needs importer, exporter, sector, applied_rate columns; "
            f"got {frame.columns}"
        )
    frame = frame.rename(
        {cols["importer"]: "importer", cols["exporter"]: "exporter", cols["sector"]: "sector", cols["applied_rate"]: "applied_rate"}
    )
    if "mfn_rate" in cols:
        frame = frame.rename({cols["mfn_rate"]: "mfn_rate"})
    if "pref_rate" in cols:
        frame = frame.rename({cols["pref_rate"]: "pref_rate"})

    def _actor_of(value):
        text = str(value).strip()
        if text in actor_ids:
            return text
        try:
            return BACI_CODES.get(int(float(text)))
        except (TypeError, ValueError):
            return None

    def _rate(value):
        rate = float(value)
        return rate / 100.0 if rate > 2.0 else rate

    matrices = {"baseline_tariffs": {}, "mfn_ceiling": {}, "pref_floor": {}}
    grouped = {}
    for row in frame.iter_rows(named=True):
        importer = _actor_of(row["importer"])
        exporter = _actor_of(row["exporter"])
        sector = str(row["sector"]).strip()
        if importer is None or exporter is None or importer == exporter or sector not in sector_ids_list:
            continue
        if row.get("weight") is not None:
            weight = float(row["weight"])
        elif weights:
            weight = float(weights.get((importer, exporter, sector), 0.0) or 0.0)
        else:
            weight = 1.0
        acc = grouped.setdefault(
            (importer, exporter, sector),
            {key: [0.0, 0.0, 0, 0.0] for key in ("applied_rate", "mfn_rate", "pref_rate")},
        )
        for key in acc:
            if row.get(key) is not None:
                rate = _rate(row[key])
                acc[key][0] += weight * rate
                acc[key][1] += weight
                acc[key][2] += 1
                acc[key][3] += rate
    for (importer, exporter, sector), acc in grouped.items():
        for key, matrix_key in (
            ("applied_rate", "baseline_tariffs"),
            ("mfn_rate", "mfn_ceiling"),
            ("pref_rate", "pref_floor"),
        ):
            weighted_sum, weight_total, count, plain_sum = acc[key]
            if weight_total > 0:
                value = weighted_sum / weight_total
            elif count > 0:
                # All rows zero-weighted (no BACI flow): plain mean.
                value = plain_sum / count
            else:
                continue
            matrices[matrix_key].setdefault(importer, {}).setdefault(exporter, {})[sector] = float(value)
    return {k: v for k, v in matrices.items() if v}


def build_config(wdi_path, baci_path, concordance_path, stylized_path, trains_path=None):
    from tradewar.engine import multi_country

    with open(stylized_path) as f:
        stylized = json.load(f)
    stylized_by_id = {c["id"]: c for c in stylized["countries"]}
    sectors = multi_country.sector_ids(stylized)

    wdi = pl.read_csv(wdi_path)
    macro = {row["actor"]: row for row in wdi.iter_rows(named=True)}

    chapter_to_sector = load_concordance(concordance_path)
    # BACI columns (Readme.txt in the ZIP): t=year, i=exporter,
    # j=importer, k=product, v=value.
    baci = pl.read_csv(
        baci_path, schema_overrides={"i": pl.Utf8, "j": pl.Utf8}
    ).select(
        pl.col("j").cast(pl.Int64).alias("importer_code"),
        pl.col("i").cast(pl.Int64).alias("exporter_code"),
        (pl.col("k").cast(pl.Int64) // 10000).alias("chapter"),
        pl.col("v").cast(pl.Float64),
    )
    baci = baci.with_columns(
        pl.col("importer_code").map_elements(
            lambda c: BACI_CODES.get(c, "ROW"), return_dtype=pl.Utf8
        ).alias("importer"),
        pl.col("exporter_code").map_elements(
            lambda c: BACI_CODES.get(c, "ROW"), return_dtype=pl.Utf8
        ).alias("exporter"),
        pl.col("chapter").map_elements(
            lambda c: chapter_to_sector.get(c, "services"), return_dtype=pl.Utf8
        ).alias("sector"),
    ).filter(pl.col("importer") != pl.col("exporter"))

    # import_shares[i][j]: share of i's imports sourced from j (incl. ROW)
    totals = baci.group_by("importer").agg(pl.col("v").sum().alias("total"))
    total_by_importer = dict(zip(totals["importer"].to_list(), totals["total"].to_list()))
    by_pair = baci.group_by(["importer", "exporter"]).agg(pl.col("v").sum().alias("value"))
    # export_mix[j][s]: sector share of j's exports (j incl. ROW)
    exports = baci.group_by(["exporter", "sector"]).agg(pl.col("v").sum().alias("value"))
    export_totals = exports.group_by("exporter").agg(pl.col("value").sum().alias("total"))
    export_total_by = dict(zip(export_totals["exporter"].to_list(), export_totals["total"].to_list()))
    mix = {}
    for row in exports.iter_rows(named=True):
        total = export_total_by.get(row["exporter"], 0.0)
        mix.setdefault(row["exporter"], {s: 0.0 for s in sectors})
        if total > 0:
            mix[row["exporter"]][row["sector"]] = row["value"] / total

    # baseline_flows_bn[i][j][s]: measured BACI value, exporter j to
    # importer i, sector s, in bn USD (BACI v is thousand USD, so
    # /1e6). Dense over the 8 importers x (7 actors + ROW) x sectors;
    # cells absent from BACI stay 0.0.
    by_cell = baci.group_by(["importer", "exporter", "sector"]).agg(
        pl.col("v").sum().alias("value")
    )
    flows_bn = {
        actor: {
            exporter: {s: 0.0 for s in sectors}
            for exporter in [a for a in ACTORS if a != actor] + ["ROW"]
        }
        for actor in ACTORS
    }
    for row in by_cell.iter_rows(named=True):
        importers = flows_bn.get(row["importer"])
        if importers is not None and row["exporter"] in importers:
            importers[row["exporter"]][row["sector"]] = row["value"] / 1e6

    countries = []
    for actor in ACTORS:
        row = macro[actor]
        shares = {partner: 0.0 for partner in ACTORS if partner != actor}
        shares["ROW"] = 0.0
        total = total_by_importer.get(actor, 0.0)
        if total > 0:
            for pair in by_pair.filter(pl.col("importer") == actor).iter_rows(named=True):
                shares[pair["exporter"]] = pair["value"] / total
        # Actors with no BACI flows in the input fall back to the
        # stylized shares/mix (interim, labelled in the config comment).
        if total <= 0:
            shares = dict(stylized_by_id[actor]["import_shares"])
        export_mix = mix.get(actor)
        if not export_mix or sum(export_mix.values()) <= 0:
            export_mix = dict(stylized_by_id[actor]["export_mix"])
        countries.append({
            "id": actor,
            "name": stylized_by_id[actor]["name"],
            "gdp": float(row["gdp_usd"]) / 1e9,
            "openness": float(row["trade_pct_gdp"]) / 100.0,
            "output_share": stylized_by_id[actor]["output_share"],
            "export_mix": export_mix,
            "lobbying": stylized_by_id[actor]["lobbying"],
            "import_shares": shares,
        })

    cfg = {key: stylized[key] for key in stylized if key not in ("countries", "comment", "row_export_mix")}
    cfg["baseline_flows_bn"] = flows_bn
    cfg["comment"] = (
        "M7 real-data world config (baseline 2023): GDP/openness from WDI, "
        "measured baseline_flows_bn[i][j][s] (importer i, exporter j, "
        "sector s, bn USD) and derived import-share/export-mix marginals "
        "from BACI via data/concordances/hs_chapter_to_sector.csv "
        "(builder: tools/build_baseline.py). Interim until sector-lock calibration: "
        "output_share, lobbying, and global elasticity/pass-through values "
        "carried over from stylized_world.json. EU openness is the EUU "
        "aggregate (intra-EU trade included)."
    )
    row_mix = mix.get("ROW")
    cfg["row_export_mix"] = row_mix if row_mix and sum(row_mix.values()) > 0 else dict(stylized["row_export_mix"])
    cfg["countries"] = countries
    if trains_path:
        # Optional TRAINS matrices (Phase 5): absent file = no-op, the
        # engine then starts from zero tariffs with the global ceiling.
        flow_weights = {
            (imp, exp, sec): float(value)
            for imp, by_exp in flows_bn.items()
            for exp, by_sec in by_exp.items()
            for sec, value in by_sec.items()
        }
        matrices = load_trains_matrices(trains_path, ACTORS, sectors, weights=flow_weights)
        cfg.update(matrices)
        cfg["comment"] = cfg["comment"] + (
            " TRAINS matrices included: " + ", ".join(sorted(matrices)) + "."
            if matrices
            else " TRAINS CSV supplied but contained no usable actor cells."
        )
    multi_country.validate_config(cfg)
    return cfg


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wdi", default=str(REPO_ROOT / "data" / "raw" / "wdi_2023.csv"))
    parser.add_argument("--baci", default=str(REPO_ROOT / "data" / "raw" / "baci_2023.csv"))
    parser.add_argument("--concordance", default=str(REPO_ROOT / "data" / "concordances" / "hs_chapter_to_sector.csv"))
    parser.add_argument("--stylized", default=str(REPO_ROOT / "configs" / "world" / "stylized_world.json"))
    parser.add_argument("--out", default=str(REPO_ROOT / "configs" / "world" / "real_world_2023.json"))
    parser.add_argument("--trains-csv", default="", help="Optional TRAINS-derived CSV (see load_trains_matrices); empty skips TRAINS")
    args = parser.parse_args(argv)
    if not Path(args.baci).exists():
        parser.error(f"BACI file missing: {args.baci} (fetch with tools/fetch_data.py --baci-url)")
    cfg = build_config(args.wdi, args.baci, args.concordance, args.stylized, trains_path=args.trains_csv or None)
    out = Path(args.out)
    out.write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"wrote {out} ({len(cfg['countries'])} actors)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
