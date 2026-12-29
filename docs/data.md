# Dataset access and licensing

Last checked: 2026-12-20 (licensing and pricing). TRAINS availability
checked: 2026-12-21 (see Baseline year lock proposal).

Purpose: record which external datasets can be used to calibrate the
trade-war simulator described in `docs/setting1.md`, and under what access
terms. This file is the canonical home for dataset needs, access,
licensing, preprocessing, and provenance; other docs link here instead
of restating dataset verdicts. These datasets do not train the agent
directly - the learned agents are trained by reinforcement learning on
rollouts from the project's own trade engine (`docs/training.md`). The
datasets below only provide the baseline world: tariff matrix, trade-flow
matrix, macro statistics, and optionally input-output structure.

License and pricing terms change over time. Re-verify every entry before
a public or commercial release, and before changing the baseline year
or dataset version. Every file used needs a provenance-log entry
(Provenance log, below).

## Summary

| Dataset | Role | Sign-in | Cost | License / redistribution |
|---|---|---|---|---|
| CEPII BACI | Bilateral trade flows | None, direct ZIP download | Free | Etalab Open Licence 2.0; commercial use allowed, CEPII attribution required |
| World Bank WDI | GDP, openness, macro basics | None, public API and bulk files | Free | CC BY 4.0; commercial use and redistribution allowed, World Bank attribution required |
| OECD ICIO | Input-output structure (optional) | None for the CSV ZIP files | Free | OECD general terms permit extract, copy, adapt and distribute, with citation; check for dataset-specific or third-party restrictions before redistributing raw files |
| UNCTAD TRAINS via WITS | Applied tariffs | Free WITS account; registration is automatic | Free | World Bank states access is free of charge and unlimited after registration. Redistribution terms of derived cells not yet verified (see Open verification items) |
| ITC MacMap portal | Applied tariffs (alternative) | Free registration for basic queries; bulk, historical and API access increasingly behind MAT Pro subscription plans | Free tier; paid tiers vary by country | Portal/subscription terms; do not assume bulk data is freely redistributable |
| CEPII MAcMap-HS6 | Harmonized applied tariffs (research) | Public replication files download directly; newer years on request for academic use | Free for the public files | CC BY-NC-SA on the public files: non-commercial and share-alike. Avoid in a public or commercial build |
| GTAP | Full CGE calibration (optional, advanced) | Purchased Purdue account | Paid; GTAP 12 listed from USD 1,500 (single academic) to USD 10,000 (private sector), tiered by country income and user type | No redistribution of the database; sharing aggregations of 10 or more countries or commodities needs Purdue permission; academic/non-profit tiers require proof of status |
| Natural Earth Admin-0 Countries | World map boundaries for the presentation layer (`docs/components/visuals.md`) | None, direct download | Free | Public domain; use, modification, and redistribution allowed, including commercially; attribution not required |

## Details

### CEPII BACI - trade flows

- Access: direct ZIP download from CEPII, no account.
  https://www.cepii.fr/CEPII/en/bdd_modele/bdd_modele_item.asp?id=37
- License: Etalab Open Licence 2.0. Any use is authorized provided the
  source is mentioned. Commercial use is allowed.
  https://www.cepii.fr/DATA_DOWNLOAD/baci/doc/FAQ_BACI.html
- Citation: Gaulier and Zignago (2010), BACI: International Trade
  Database at the Product-Level, CEPII Working Paper 2010-23.
- Notes: BACI is built from UN Comtrade with mirror-flow reconciliation
  and CIF/FOB adjustment. Only download/filter the countries modeled;
  the full HS6 files are very large.
- Current release at check time: V202601, HS17 through 2024. The 2024
  year is incomplete for some reporters, so 2023 is the preferred
  baseline year unless coverage is re-verified.

### World Bank WDI - macro basics

- Access: public API and bulk downloads, no account or key required for
  normal use.
  https://datacatalog.worldbank.org/search/dataset/0037712/world-development-indicators
- License: CC BY 4.0 unless an indicator is labeled otherwise.
  Attribution to The World Bank and its data providers is required; do
  not imply World Bank endorsement, and do not use the World Bank name
  or logo.
  https://data.worldbank.org/summary-terms-of-use
- Notes: check per-indicator metadata - a small number of indicators are
  third-party data with different terms. GDP and openness series needed
  here are CC BY 4.0.

### OECD ICIO - input-output structure

- Access: CSV ZIP files linked directly from the dataset page, no
  account.
  https://www.oecd.org/en/data/datasets/inter-country-input-output-tables.html
- License: OECD general terms allow users to extract, download, copy,
  adapt, print, distribute, share and embed the data for any purpose,
  including commercial use, except where additional restrictions or
  third-party ownership apply. No ICIO-specific license is stated on
  the dataset page, so re-check the terms before redistributing raw
  files.
  https://www.oecd.org/en/about/terms-conditions.html
- Citation: "OECD (year), OECD Inter-Country Input-Output Database",
  https://oe.cd/icio
- Notes: some TiVA indicator sets and RData/full-range extracts are
  provided on request by email (icio-tiva.contact@oecd.org). The CSV
  ZIP tables themselves do not require a request. Optional for this
  project: only needed to calibrate the imported-input share per
  sector; a stylized value is acceptable for v1 (recommendation in
  Recommendations for the kickoff, below).

### UNCTAD TRAINS via WITS - applied tariffs

- Access: WITS portal and bulk download require a free WITS account.
  The World Bank data catalog states: "Access to TRAINS database is
  free of charge and unlimited. Users need simply to register with
  WITS and the access is provided automatically." No fee and no manual
  approval.
  https://datacatalog.worldbank.org/search/dataset/0040255/world-integrated-trade-solution-unctad-trains
- Provides preferential and MFN tariff rates harmonized at HS6 level,
  by reporter, partner, product and year, via web interface and API.
- Known limitations:
  - Country-year coverage is patchy; not every reporter reports every
    year, so take the latest available year on or before the baseline
    year per importer and document the gap.
  - TRAINS omits tariffs imposed through trade disputes, so bilateral
    dispute tariffs (for example US Section 232/301 measures) may be
    missing from the baseline.
  - The WITS availability catalog states that a marked year does not
    guarantee complete coverage: some countries report MFN lines only
    and their preferential lines are missing.
  - Where preferential lines are missing but MFN lines are reported,
    WITS-derived bilateral series can show spikes because the MFN rate
    stands in for the missing preferential rate (reported in the CEPR
    VoxEU column linked in `docs/setting1.md`, Sources consulted). Treat
    any bilateral cell for a year without preferential lines as MFN
    only, and flag it in the provenance log.
  - Tariff data are reported in HS vintages that can differ from the
    BACI vintage (HS17 in V202601). Convert through the official
    correspondence tables before applying the concordance below, or
    use the chapter-level rules, which are stable across vintages.

### ITC MacMap portal - applied tariffs (alternative)

- Access: free analytical portal at https://macmap.org/ after email
  registration with ITC Market Analysis Tools. Basic query and search
  use is free.
- Paid tier: bulk download of historical/detailed data, advanced
  features and API access are sold through MAT Pro subscription plans,
  with pricing varying by user country. At check time EU users were
  listed as free until 2028-11-30 under EU support; verify current
  pricing before relying on bulk access.
  https://www.macmap.org/en/pricingsolutions
- Verdict: acceptable for spot checks and small queries under a free
  account; do not build the baseline pipeline on bulk downloads whose
  terms may require a subscription.

### CEPII MAcMap-HS6 - harmonized tariffs (do not use for release)

- Access: the Fontagne/Guimbard/Orefice replication package provides
  MAcMap-HS6 for 2001, 2004, 2007, 2010, 2013 and 2016, plus a 2019
  file, by direct download. Other versions are available on request
  for academic use.
  https://www.cepii.fr/CEPII/en/bdd_modele/bdd_modele_item.asp?id=12
- License: CC BY-NC-SA. The non-commercial clause blocks use in a
  commercial product, and share-alike attaches to redistributed
  derivatives.
- Verdict: research/cross-check use only. Do not ship a baseline
  derived from MAcMap-HS6 in a public or commercial build without
  separate permission.

### GTAP - CGE calibration (do not use without a licence)

- Access: purchase from Purdue University's Center for Global Trade
  Analysis. GTAP 12 list prices at check time ran from USD 1,500
  (single academic user, standard tier) and USD 5,800 (library
  academic) to USD 10,000 (private sector, for profit), with lower
  tiers for lower-income economies. Academic and non-profit tiers
  require proof of status (official academic email or documentation).
  https://www.gtap.agecon.purdue.edu/databases/pricing.asp
- Terms: the database may not be redistributed; only small
  aggregations (fewer than 10 countries and fewer than 10 commodities)
  may be shared, and larger aggregations need Purdue permission.
  License is limited to the purchased user count and organization.
  https://www.gtap.agecon.purdue.edu/databases/documents/GTAP12DataBase_TermsConditions.pdf
- Notes: older GTAP versions are free in the GTAP archive (except the
  preceding version), but they are stale. Contributors of an accepted
  input-output table receive a free copy.
- Verdict: skip for this project. The reduced-form elasticity model
  (`docs/components/game_mechanics.md`, World model) does not need GTAP.

### Natural Earth - world map boundaries

- Access: direct download, no account.
  https://www.naturalearthdata.com/
- License: public domain. All raster and vector versions may be used
  in any manner, including modification and commercial use; no
  permission is needed and crediting the authors is unnecessary.
  https://www.naturalearthdata.com/about/terms-of-use/
- Notes: the Admin-0 Countries file is the decided boundary source
  for the Godot world map (`docs/components/visuals.md`, SVG
  pipeline). Scale is a *starting point*: 1:50m, validated against
  1:10m in that spike. Pin the exact version, download date, final
  scale/simplification tolerance, and projection in the provenance
  log at download. Boundaries follow Natural Earth's default de
  facto treatment; record that choice there rather than mixing
  point-of-view variants silently.
- Committed exception and provenance: `godot/maps/countries-50m.json`
  is the one derived dataset committed to the repo, because the Godot
  presentation layer loads it at runtime (`res://maps/countries-50m.json`).
  It is byte-identical to `data/natural-earth-spike/countries-50m.json`,
  produced by `data/natural-earth-spike/export_json.py` from the 1:50m
  Admin-0 shapefile. The raw shapefiles, ZIP downloads, PNG spike
  renders, and spike JSON copies under `data/natural-earth-spike/` stay
  local-only (gitignored); only their conversion scripts and SVGs are
  committed, with the 50m runtime copy above as the sole exception.

## Recommended stack for a public build

1. BACI - baseline trade flows (no account).
2. WDI - GDP and openness (no account).
3. TRAINS via WITS - baseline tariffs (free account, no fee).
4. OECD ICIO - optional, only for imported-input shares (no account).

The processed baseline matrices derived from BACI, WDI and ICIO may be
committed to the repository with attribution notices, because those
licenses permit redistribution, subject to the repository data-file
policy below. TRAINS-derived baseline cells should carry the
WITS/UNCTAD attribution and provenance record. GTAP-derived data and
MAcMap-HS6 (CC BY-NC-SA) data must not be committed or shipped without
explicit permission.

## Dataset needs map (canonical)

Real data initializes and calibrates the game and does not need to be
exact. A first version can run on stylized, fictional numbers and load
real data afterward. Which source may ship is decided by the Summary
table and per-dataset verdicts above; this table only maps need to
source:

| Need | Source |
|---|---|
| Applied tariffs by partner and sector | WITS / TRAINS (UNCTAD) |
| More detailed bilateral tariffs (research alternatives) | CEPII MAcMap-HS6 or ITC MacMap |
| Bilateral trade flows | CEPII BACI or UN Comtrade (BACI is a harmonized version of Comtrade data) |
| Input-output structure (optional) | OECD ICIO / TiVA tables, to calibrate the imported-input share |
| Full CGE calibration (optional, advanced) | GTAP |
| Macro basics | World Bank WDI (GDP, openness) |
| World map boundaries (presentation layer) | Natural Earth Admin-0 Countries |

Per-actor extraction for the selected actors is in `docs/selected.md`
(Data needed per actor); derived baseline objects are in
`docs/components/game_mechanics.md` (Derived baseline objects).

## Preprocessing and provenance (canonical)

Preprocessing rules:

1. Aggregate product-level data to the selected sectors (count in
   `docs/parameters.md`) using a documented concordance table (draft in
   Sector list and concordances, below). The final sector list is a
   joint decision with Person 1, tracked in `docs/questions.md`.
2. Harmonize country codes across sources; group countries into blocs
   where needed (for example EU as one actor). Code systems and warnings
   are canonical in `docs/selected.md`.
3. Choose one baseline year and align everything to it; document gaps.
   The proposal is in Baseline year lock proposal, below.
4. Normalize variables and store scaling parameters in config. The rules
   are in Normalization table, below.
5. Provenance log (canonical field list): for every file used, record
   the fields in Provenance log, below. Other docs reference this log;
   they do not redefine its fields.
6. Check licenses for each dataset before public or commercial release
   (Summary table above).

## Baseline year lock proposal

Status: 2023 adopted for the M7 calibrated build (2026-12-28);
TRAINS per-importer confirmation below remains open before an
official lock.

Proposed baseline year: 2023.

- BACI V202601 covers HS17 through 2024, but 2024 is incomplete for
  some reporters (BACI notes above).
- The WITS TRAINS tariff availability catalog (checked 2026-12-21)
  lists 2023 as its latest year column, so 2023 is the latest year
  with any chance of tariff coverage. Published studies using TRAINS
  also state that TRAINS tariff data end at 2023.
- WDI GDP and openness series exist for 2023.

TRAINS availability for the 8 actors (catalog check, 2026-12-21):

| Actor | WITS reporter (catalog code) | 2023 cell | Status |
|---|---|---|---|
| United States | USA (840) | Row has long MFN plus preferential history | Year alignment not confirmed from the text extract; confirm 2023 in the WITS UI or API |
| China | CHN (156) | Row has long MFN plus preferential history | Same: confirm 2023 |
| European Union | EUN (918) | Row complete for all 36 year columns; 2023 shows MFN plus preferential lines | Confirmed |
| Japan | JPN (392) | Row has long MFN plus preferential history | Confirm 2023 |
| India | IND (356) | Row has MFN plus preferential history, with gaps | Confirm 2023 |
| Mexico | MEX (484) | Row has gaps; some recent years show MFN lines only, without preferential lines | Confirm 2023 and whether preferential lines exist (matters for US/Canada bilateral cells) |
| Canada | CAN (124) | Row has long MFN plus preferential history | Confirm 2023 |
| Brazil | BRA (076) | 2023 present with preferential lines; aligned with the other Mercosur rows | Confirmed (indirect alignment check) |

Why "confirm" and not "confirmed": the catalog's plain-text form omits
empty cells, so for rows with gaps a cell cannot be mapped to a year
with certainty. Only the EU row is complete. The remaining rows must be
confirmed in the WITS data availability catalog or through the WITS API
before the year is locked.

Lock procedure (no production code in this phase; verdict only):

1. For each importer, confirm that 2023 has all-tariff-lines (T), MFN
   (M) and preferential (P) entries in the catalog.
2. For each importer-partner pair among the 8 actors, confirm that
   preferential lines cover the partner (a P count above zero does not
   prove that a given partner is covered). Pay attention to the
   USMCA trio and to the EU.
3. Record the code mapping and the year actually used per importer in
   the provenance log.

Decision rule:

- All 8 confirmed for 2023: lock 2023.
- An importer lacks 2023: use its latest year on or before 2023, record
  it in the provenance log, and flag the gap. Do not mix years silently.
- A gap larger than the tolerance (value proposed to Person 1 for
  `docs/parameters.md`, see the PR description) is a reason to revisit
  the baseline year or the actor list, per `docs/selected.md`.
- An importer has MFN lines only in 2023: use MFN for its bilateral
  cells, flag the cell as `mfn_only`, and decide with Person 1 whether
  a documented stylized override is needed for the affected pairs.

## M7 pipeline implementation (2026-12-28)

Baseline year 2023 is used for the calibrated build below (TRAINS
per-importer confirmation in the lock procedure above is still
open; BACI/WDI 2023 are complete for all 8 actors). EU membership
is pinned as the EU27 rows of `godot/maps/regions.csv`.

Pipeline (Polars, `tools/`):

1. `tools/fetch_data.py --wdi` fetches WDI GDP/trade-% (EU = EUU
   aggregate) into `data/raw/wdi_2023.csv`; `--baci-url <CEPII ZIP>`
   derives `data/raw/baci_2023.csv` (2023 member, rows touching a
   modeled actor). Both append to `data/processed/provenance_log.csv`.
   BACI column order is `t`=year, `i`=exporter, `j`=importer (ZIP
   Readme), and BACI country codes are its own (USA 842, India 699;
   mapping in `tools/validate_baseline.py`, from
   `country_codes_V202601.csv`).
2. `tools/validate_baseline.py` checks actor/year coverage,
   non-negative values, HS chapter range, and concordance coverage.
3. `tools/build_baseline.py` aggregates BACI by the HS chapter
   concordance (`data/concordances/hs_chapter_to_sector.csv`) into
   `configs/world/real_world_2023.json` (WDI GDP/openness, BACI
   import shares and export mixes incl. ROW), validated against the
   engine schema before writing. Update (2026-12-29): the builder also
   emits the measured joint matrix `baseline_flows_bn[i][j][s]`
   (importer i, exporter j, sector s, bn USD; BACI values are thousand
   USD, so divided by 1e6), and `baseline_flows` in the engine and JAX
   env consume it directly when present. Configs without the matrix
   keep the legacy separable derivation from the marginals. This also
   removes the old GDP-times-openness import scaling for the real
   config: cell totals are now measured BACI goods imports (for
   example USA total imports about 2977 bn USD in 2023).
4. `tools/sensitivity_sweep.py` re-solves the Nash benchmark over
   the ranges in `docs/parameters.md` section 5; finding at
   2026-12-28: validation holds across the swept ranges except
   pass-through 0.9-1.0, where the unilateral gain (and hence the
   positive Nash tariffs) vanish - the terms-of-trade absorption
   term goes to zero as pass-through approaches 1.

Labelled simplifications in the calibrated config: EU openness is
the EUU aggregate including intra-EU trade (inflated), while EU
import shares are extra-EU only (intra-EU flows wash into the EU
actor itself and are dropped); services sector shares are the
goods-data residual of the concordance (BACI carries no services);
`output_share`, lobbying, and the global elasticity/pass-through
values are still the interim stylized ones pending the sector lock
and ICIO calibration. A 3-iteration PPO fine-tune smoke on the
calibrated env runs (`models/m7_ppo_smoke.npz`, local only); a full
retrain is required before the calibrated config replaces the
stylized default.

## Sector list and concordances (draft v0.1.0)

Status: proposal for the joint kickoff with Person 1. The sector count
stays in `docs/parameters.md`; the list below fits the 5-sector
starting point and uses the example sectors from `docs/setting1.md`.

Proposed sectors:

| ID | Sector | Intent |
|---|---|---|
| S1 | Agriculture and food | Farm goods, food, beverages, tobacco, and raw agricultural fibres |
| S2 | Energy and extractives | Mineral fuels, ores, and basic raw minerals |
| S3 | Autos and transport equipment | Vehicles, aircraft, ships, rail equipment |
| S4 | Electronics | Electrical machinery, computers, instruments |
| S5 | General manufacturing | All other manufactured goods |

Option for a sixth sector (within the 4 to 6 range): split S5 into
"Metals and materials" (HS 72 to 76) and the rest, because steel and
aluminium tariffs are a central trade-war case. This is a kickoff
decision with Person 1; the concordance below is built so the split is a
one-row change.

### HS to sector (chapter rules, HS2017 vintage)

Chapter-level rules are used because the chapter structure is stable
across HS vintages; HS6 overrides are listed after the table and must be
re-checked if the vintage changes.

| HS chapters | Sector |
|---|---|
| 01 to 24 | S1 Agriculture and food |
| 25, 26, 27 | S2 Energy and extractives |
| 86, 87, 88, 89 | S3 Autos and transport equipment |
| 85, 90 | S4 Electronics |
| 28 to 84 (this includes chapters 50 to 53, textiles, by default) and 91 to 97 | S5 General manufacturing, except the overrides below |
| 98, 99 | Excluded (special classification) |

HS6 overrides:

| HS6 range | Sector | Reason |
|---|---|---|
| 8470 to 8473 (computers and office machine parts) | S4 | Electronics belong together; the rest of chapter 84 is S5 |
| 5001 to 5003, 5101 to 5105, 5201 to 5203, 5301 to 5305 | S1 | Raw fibre lines only: silk cocoons, raw silk and silk waste; wool and animal hair (including carded or combed wool); cotton (including waste and carded or combed cotton); raw vegetable fibres. Yarns and fabrics (from 5004, 5106, 5204 and 5306 onward, and chapters 54 to 63) stay in S5 by the chapter default. Confirm the exact line list against the HS vintage in use when the HS6 file is processed |
| 7108 (non-monetary gold) | Excluded | Gold flows distort bilateral totals and are not tariff-relevant |

All other HS6 lines follow their chapter rule. Every HS6 line must map to
exactly one sector or to Excluded; a coverage test (sum of mapped plus
excluded trade equals total trade) is part of the baseline build.

### ISIC to sector (ICIO industries, ISIC Rev.4 groupings)

Status: draft. Verify industry codes against the edition of ICIO that
is actually downloaded; the industry list differs between editions.

| ICIO industry (ISIC Rev.4 group) | Sector |
|---|---|
| D01T02 crop and animal production, D03 fishing, D10T12 food, beverages, tobacco | S1 |
| D05T06 and D07T08 mining, D09 mining support, D19 coke and refined petroleum | S2 |
| D29 motor vehicles, D30 other transport equipment | S3 |
| D26 computer, electronic, optical, D27 electrical equipment | S4 |
| D13T15 textiles and apparel, D16 wood, D17T18 paper and printing, D20 chemicals, D21 pharmaceuticals, D22 rubber and plastics, D23 non-metallic minerals, D24 basic metals, D25 fabricated metals, D28 machinery n.e.c., D31T33 other manufacturing | S5 |
| D35 and service industries | Not mapped (non-tradable residual in v1) |

Consistency check (part of the baseline build): for each actor, the
sector shares of exports computed from BACI through the HS concordance
and from ICIO through the ISIC concordance should agree within a
tolerance. The tolerance is a numeric value, so it is proposed to Person
1 for `docs/parameters.md` (PR description). Large gaps mean the two
concordances disagree and one needs revision.

### Versioning and pinning

- The machine-readable concordances are generated at the M0 scaffold
  into `configs/world/` (layout in `docs/setting1.md`, Proposed project
  layout), as text CSV files named with a version suffix, for example
  `hs_to_sector_v0.1.0.csv` and `isic_to_sector_v0.1.0.csv`.
- Any change to a row bumps the version; the version in use is recorded
  in the provenance log for every derived matrix.
- The HS vintage a concordance was built for is part of its name or
  header. Changing the BACI release or the tariff HS vintage means
  re-running the coverage test.

## Normalization table

Status: proposal. The variable list below is built from the variables
visible in `docs/parameters.md` and `docs/selected.md`. It must be
reconciled with the World model variable groups in
`docs/components/game_mechanics.md` before it is treated as the data
dictionary.

Rules:

- Scaling constants are fixed reference constants chosen once at
  baseline build, stored in config, and recorded in the provenance log.
  They are not recomputed per rollout, so observations stay comparable
  across games.
- A constant is a rounded upper bound of the 8-actor values for that
  variable (or a documented fixed ceiling from `docs/parameters.md`),
  so normalized values stay in range for the selected actors.
- Values above the range are clipped to the range, and the number of
  clipped values is logged at build time.
- Changing any constant bumps the world-config version.
- Signed variables (growth, deviations from baseline, welfare deltas)
  are normalized to -1 to 1 by dividing by a fixed reference bound and
  clipping. Unsigned variables use 0 to 1.
- Index variables with a baseline value of 1.0 (price level, commodity
  price index, world demand index) use the log ratio to baseline, then
  the signed rule. The reference bound must cover the largest shock
  magnitude at the top of the shock sweep range in `docs/parameters.md`
  (section 5), so shock-scaling sweeps do not clip.
- Constants are per variable. For per-sector variables they are per
  variable and per sector, because one constant set for total trade
  would squash the smaller sectors toward zero.

| Variable | Raw unit | Source | Transform | Normalized range |
|---|---|---|---|---|
| Market size | Current USD GDP | WDI (EU: sum of members) | Actor GDP divided by the sum of GDP over the selected actors | 0 to 1 (shares sum to 1) |
| Openness | Goods exports plus imports divided by GDP | BACI, WDI (EU: extra-EU flows only, per `docs/selected.md`) | Divide by a fixed reference constant, clip | 0 to 1 |
| Export dependence on partner j (all sectors) | Share of actor exports going to partner j | BACI | None (already a share) | 0 to 1 |
| Import dependence on partner j (all sectors) | Share of actor imports coming from partner j | BACI | None (already a share) | 0 to 1 |
| Export dependence on partner j, by sector s | Share of the actor's sector-s exports going to partner j | BACI through HS concordance | None (already a share; sums to 1 over partners including rest of world) | 0 to 1 |
| Import dependence on partner j, by sector s | Share of the actor's sector-s imports coming from partner j | BACI through HS concordance | None (already a share; sums to 1 over partners including rest of world) | 0 to 1 |
| Bilateral exposure | Bilateral goods trade divided by own GDP | BACI, WDI | Divide by a fixed reference constant, clip | 0 to 1 |
| Sector output share | Share of goods output by sector | ICIO if adopted, otherwise stylized | None | 0 to 1 (shares sum to 1) |
| Sector export share | Share of actor exports by sector | BACI through HS concordance | None | 0 to 1 (shares sum to 1) |
| Sector import share | Share of actor imports by sector | BACI through HS concordance | None | 0 to 1 (shares sum to 1) |
| Net trade position by sector | Sector exports X and imports M of the actor | BACI through HS concordance | (X - M) / (X + M); a zero denominator gives 0 | -1 to 1 (positive: net exporter) |
| Imported-input share | Foreign share of intermediate inputs | ICIO if adopted, otherwise stylized global value in `docs/parameters.md` | None | 0 to 1 |
| Applied tariff by importer, partner, sector | Percent ad valorem, trade-weighted to the sector | TRAINS | Divide by the tariff ceiling in `docs/parameters.md` | 0 to 1 |
| Approval | 0 to 100 scale | Design variable | Divide by 100 | 0 to 1 |
| Political capital | 0 to cap | Design variable | Divide by the cap in `docs/parameters.md` | 0 to 1 |
| Reserves | Fraction of GDP | Design variable | Divide by a fixed reference constant, clip | 0 to 1 |
| Lobbying multiplier per sector | 0.5 to 2.0 | Design variable (Person 3 values) | Min-max over the range in `docs/parameters.md` | 0 to 1 |
| Personality vector | 0 to 1 | Design variable | None | 0 to 1 |
| Leader hawkishness | 0 to 1 | Design variable (Layer 2, `docs/selected.md`) | None | 0 to 1 |
| GDP growth | Percent change per turn (one quarter) | WDI for the baseline; engine output afterward | Divide by a fixed reference bound, clip | -1 to 1 |
| Price level | Index, baseline = 1.0 | Engine (baseline set at build) | Log ratio to baseline, divided by a fixed reference bound, clip | -1 to 1 |
| Tariff revenue | Fraction of GDP per turn | Engine, from baseline tariffs and flows | Divide by a fixed reference constant, clip | 0 to 1 |
| Employment share by sector | Share of actor employment by sector | WDI (coarse) or stylized | None (already a share) | 0 to 1 (shares sum to 1) |
| Employment change by sector | Change versus baseline, as a fraction | Engine | Divide by a fixed reference bound, clip | -1 to 1 |
| Commodity price index | Index, baseline = 1.0 | Engine (shock state) | Log ratio to baseline, divided by a fixed reference bound, clip | -1 to 1 |
| World demand index | Index, baseline = 1.0 | Engine (shock state) | Log ratio to baseline, divided by a fixed reference bound, clip | -1 to 1 |
| Offer welfare delta | Welfare change for the receiving actor if it accepts a deal offer, as a fraction of baseline GDP | Engine signal | Divide by a fixed reference bound, clip | -1 to 1 |

Provisional status of the last block: I did not have the Mechanics
definitions of growth, price level, tariff revenue, employment, the two
indices and the offer welfare delta. The units above are assumptions
chosen to match what `docs/parameters.md` shows (turn length of one
quarter, indices around 1.0, welfare as an accounting identity). Person 1
must confirm each unit, and Person 3 must confirm each against the
observation schema before the rules are final.

Open point for Person 1: `docs/parameters.md` is the single home for
numeric values, while the rule here says scaling constants live in
config. The PR description asks Person 1 to decide whether the
constants are recorded in `docs/parameters.md` or only in config with a
pointer.

### Per-sector trade-flow matrices

Review question: the agent schema reuses the bilateral exposure rule
(flow divided by own GDP, one fixed constant, clipped). Answer: keep the
form, change two details. Not confirmed as written.

1. One constant is not enough. Bilateral exposure is for total trade.
   Per-sector cells are much smaller, so with that constant they would
   sit near zero and carry no signal. Use one constant per sector,
   chosen as a rounded upper bound of the baseline values of that
   sector's cells.
2. Define the denominator as the exporting actor's GDP, not the
   "own" GDP of whoever is observing. The cell then has one value that
   does not depend on the observer, which suits the shared feature
   cache and batch invariance in `docs/components/agent.md`. Person 3
   must confirm what "own" means in the schema (I have not seen it).

Rule: cell value for exports from actor i to actor j in sector s =
flow(i, j, s) divided by GDP of i, divided by the constant for sector
s, clipped to 0 to 1. Flows to and from the rest-of-world aggregate use
the same rule.

Optional channel, not proposed as default: flow relative to the
baseline flow (log ratio, signed rule) shows change over time even when
a cell is small. Adding it changes the observation schema, so it is
Person 3's decision.

## Country-size encoding

Question: how is size asymmetry encoded so the stylized-fact check
"larger economies are hurt less by a bilateral war"
(`docs/training.md`, Stylized-fact checks) can pass?

Proposal: do not add a separate "size" variable. Derive size asymmetry
from four baseline quantities that already exist in the normalization
table:

1. Market size share (GDP over the sum of selected-actor GDP).
2. Openness (goods trade over GDP).
3. Directional dependence: export dependence and import dependence on
   each partner (the asymmetric shares).
4. Bilateral exposure: bilateral goods trade divided by own GDP.

Caveat: total bilateral trade is the same number from either side, so
bilateral exposure ranks two actors exactly by the inverse of their GDP
ratio. That is true by construction and is not an independent test.
The directional dependence shares are the part that carries real
asymmetry (for example a small neighbour sending most of its exports to
one large partner, while the partner sends a small share back), and
the check should be defined on them.

Data-level precondition (before any engine run): from the baseline
matrices, confirm that the intended asymmetric pairs show the expected
ordering on directional dependence (US-Mexico, US-Canada, US-China,
EU-China). Pass thresholds for the engine-level check belong to Person 4
in `docs/training.md`.

## Recommendations for the kickoff

These are Person 2 recommendations for the joint kickoff with Person 1.
The decisions themselves are recorded by Person 1 and Person 5 in their
files.

### ICIO in the v1 core, or deferred to M7

Recommendation: defer ICIO to M7 and use the stylized imported-input
share (global value in `docs/parameters.md`) in v1.

- The roadmap treats M0 to M2 as a complete mini-project; M1 is a
  two-country, one-sector engine, where a per-sector imported-input
  table has no use.
- ICIO adds a second concordance (ISIC) and a second baseline year
  question: ICIO editions usually end earlier than BACI, so a 2023
  baseline may not be covered. Verify the last year of the edition that
  is downloaded; if it is earlier than the baseline, the mismatch must
  be documented.
- The engine's input structure (`D[i,k,j,s]` in Mechanics) accepts
  either source, so deferring costs no rework. The ISIC concordance
  draft above keeps M7 ready.

### Stylized numbers for v1, or real baseline data for v1

Recommendation: stylized-first for M1 to M3, with real data at M7, as
the roadmap already says, with two conditions.

- The world config schema is data-source agnostic: the stylized world
  and the real world load through the same files and the same
  normalization rules.
- Stylized values are not arbitrary. Set them from the Layer 1 tiers in
  `docs/selected.md` (size order, openness tier, directional dependence)
  so the size asymmetry that the stylized-fact checks need exists from
  the first run.
- Person 2 prototypes the BACI plus WDI baseline build in parallel as a
  non-blocking branch, so real data can replace stylized values without
  waiting for M7 if the team decides so.

## Provenance log

Canonical required fields for every file used:

| Field | Content |
|---|---|
| `file_id` | Short stable identifier used by other files |
| `source` | Dataset and publisher |
| `version` | Release or vintage (for example BACI V202601, HS17) |
| `download_date` | Date downloaded (ISO 8601) |
| `license_url` | URL of the license or terms in force on the download date |
| `transformations` | Ordered list of steps applied (filter, concordance version, aggregation, normalization constants version; for Natural Earth also final scale/simplification tolerance and projection) |

Fields required where applicable:

| Field | Content |
|---|---|
| `code_mapping` | Code system mapping actually used (see `docs/selected.md`, code verification note) |
| `year_used` | Actual year per importer or reporter when it differs from the baseline year |
| `flags` | For example `mfn_only`, `gap_filled`, `clipped` |
| `sha256` | Hash of the raw file, so a rebuild can be checked even though raw files are not committed |

Template (text CSV; one row per file, kept in the repo as text):

```text
file_id,source,version,download_date,license_url,transformations,code_mapping,year_used,flags,sha256
<id>,<dataset and publisher>,<release/vintage>,<YYYY-MM-DD>,<license url>,"<step 1; step 2; ...>",<mapping or n/a>,<year or per-importer list>,<flags or none>,<hash>
```

Rule: a derived matrix without a provenance row for every input file is
not accepted into `configs/world/`.

## Credits and attribution (draft)

Draft text for the credits list that the project README links to. Each
line names the source, the required attribution, and the restriction.

- CEPII BACI: Gaulier, G. and Zignago, S. (2010), BACI: International
  Trade Database at the Product-Level. CEPII Working Paper 2010-23.
  Licensed under the Etalab Open Licence 2.0; CEPII is the source.
- World Bank World Development Indicators: data from The World Bank and
  its data providers, licensed CC BY 4.0. This project is not endorsed by
  the World Bank, and the World Bank name and logo are not used.
- UNCTAD TRAINS via the World Bank WITS: tariff data from the UNCTAD
  TRAINS database, accessed through the World Integrated Trade Solution
  (WITS) provided by the World Bank and UNCTAD.
- OECD Inter-Country Input-Output Database (only if adopted): OECD
  (year), OECD Inter-Country Input-Output Database, https://oe.cd/icio.
- Natural Earth Admin-0 Countries: public domain; no attribution is
  required (see Natural Earth above).
- Statement: the processed baseline matrices in this repository are
  transformations of the sources above, produced by the pipeline recorded
  in the provenance log. They are not the original datasets.

## Repository data-file policy (needs a team decision)

`CONTRIBUTING.md` forbids uploading binary files and redistributing
datasets. This file says processed baselines "may be committed". The two
need to be reconciled, so this proposal is flagged in the PR description:

- Raw downloads (`data/raw/`) are never committed; they are ignored by
  version control and rebuilt from the provenance log.
- Processed baselines, if committed, are small text CSV files (Polars
  reads and writes CSV). Parquet is a binary format and falls under the
  binary-file rule.
- Exception: `godot/maps/countries-50m.json` (Natural Earth, see details
  above) is committed because the Godot presentation layer loads it at
  runtime. The raw shapefiles, ZIP downloads, PNG spike renders, and
  spike JSON copies under `data/natural-earth-spike/` stay local-only;
  only their conversion scripts and SVGs are committed.
- TRAINS-derived cells are committed only after the WITS redistribution
  terms for derived data are verified (Open verification items).

## Open verification items

1. Confirm 2023 TRAINS cells for the 6 actors marked "confirm" in the
   baseline proposal (WITS catalog UI or API).
2. Verify WITS/UNCTAD terms for redistributing derived tariff cells.
3. Verify the last year of the ICIO edition on the download page.
4. Verify BACI `country_codes` against the code table in
   `docs/selected.md`.

## Project policy

- Prefer no-account, open-licensed sources first.
- A free, automatic registration is acceptable; a fee, manual approval,
  or academic-status clearance is not acceptable for data that ships
  with the project.
- Non-commercial or share-alike dataset licenses need an explicit
  decision before use, even for free releases.
- For every dataset file used, keep a provenance-log entry (field list in
  Provenance log above).
- Keep a credits/attribution list in the repo naming BACI/CEPII, the
  World Bank (WDI and WITS/TRAINS), and the OECD where their data is
  used, and state that derived matrices are transformations of those
  sources (draft in Credits and attribution above).
- Re-check this page whenever a dataset version or baseline year
  changes; access models in this space are actively changing (for
  example the ITC MAT Pro subscription rollout).
