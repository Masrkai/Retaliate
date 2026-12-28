# Dataset access and licensing

Last checked: 2026-12-20

Purpose: record which external datasets can be used to calibrate the
trade-war simulator described in `docs/idea.md`, and under what access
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
| UNCTAD TRAINS via WITS | Applied tariffs | Free WITS account; registration is automatic | Free | World Bank states access is free of charge and unlimited after registration |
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
  sector; a stylized value is acceptable for v1.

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
licenses permit redistribution. TRAINS-derived baseline cells should
carry the WITS/UNCTAD attribution and provenance record. GTAP-derived
data and MAcMap-HS6 (CC BY-NC-SA) data must not be committed or shipped
without explicit permission.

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

Per-actor extraction for the selected actors is in `docs/selected.md`
(Data needed per actor); derived baseline objects are in
`docs/components/game_mechanics.md` (Derived baseline objects).

## Preprocessing and provenance (canonical)

Preprocessing rules:

1. Aggregate product-level data to the selected sectors (count in
   `docs/parameters.md`) using a documented concordance table. The final
   sector list and concordances are tracked in `docs/questions.md`.
2. Harmonize country codes across sources; group countries into blocs
   where needed (for example EU as one actor). Code systems and warnings
   are canonical in `docs/selected.md`.
3. Choose one baseline year and align everything to it; document gaps.
   The current candidate and pending checks are in `docs/selected.md`,
   tracked in `docs/questions.md`.
4. Normalize variables and store scaling parameters in config. Exact
   units/ranges/scaling constants are tracked in `docs/questions.md`.
5. Provenance log (canonical field list): for every file used, record
   source, version, download date, license URL, and transformations.
   Other docs reference this log; they do not redefine its fields.
6. Check licenses for each dataset before public or commercial release
   (Summary table above).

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
  sources.
- Re-check this page whenever a dataset version or baseline year
  changes; access models in this space are actively changing (for
  example the ITC MAT Pro subscription rollout).
