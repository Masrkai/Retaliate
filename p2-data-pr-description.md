# PR: docs/p2-data - Person 2 (Data) M0 design closure

Branch: `docs/p2-data`. Files changed: `docs/data.md`, `docs/selected.md`
(the two files Person 2 owns). Nothing else is edited.

Status: proposals, not decisions. Per `CONTRIBUTING.md`, each decision
needs discussion with at least 2 peers before merging. The sector list
and the stylized-vs-real call are joint decisions at the kickoff with
Person 1.

## Task checklist (Person 2)

| Task | Where | State |
|---|---|---|
| Verify TRAINS coverage, lock baseline year | `data.md`, Baseline year lock proposal | Partly done: EU and Brazil confirmed for 2023; 6 actors still need a manual confirm in WITS. Year not locked |
| Sector list and HS/ISIC concordance drafts | `data.md`, Sector list and concordances | Draft v0.1.0, for kickoff |
| Pin EU membership | `selected.md`, Pinned EU membership list | Proposed: EU27 at baseline year 2023 |
| Normalization table | `data.md`, Normalization table | Proposed; needs reconciling with Mechanics World model |
| Country-size encoding | `data.md`, Country-size encoding | Proposed |
| ICIO recommendation | `data.md`, Recommendations for the kickoff | Defer to M7 |
| Stylized vs real recommendation | `data.md`, Recommendations for the kickoff | Stylized-first, real data at M7 |
| Provenance template and credits draft | `data.md`, Provenance log; Credits and attribution | Done (draft) |
| Layer 1 profiles for Person 3 | `selected.md`, Layer 1 profile input | Interim qualitative tiers only; no computed values |

## What could not be done here

- No BACI, WDI or ICIO download was possible, so there are no computed
  Layer 1 numbers, no real normalization constants, and no code check
  against `country_codes` files.
- The TRAINS catalog text drops empty cells, so only the EU row (36 of
  36 years) and Brazil (aligned with the other Mercosur rows) could be
  tied to 2023. The rest must be confirmed in the WITS catalog or API.
- I did not have `docs/components/game_mechanics.md`,
  `docs/components/agent.md`, `docs/components/visuals.md` or
  `docs/tasks.md` open while writing. The normalization variable list
  comes from `parameters.md` and `selected.md` only.

## For Person 1 (`docs/parameters.md`, single editor)

Proposed values, as starting points (not in my files, per DRY):

1. Maximum tolerated gap between an importer's TRAINS year and the
   baseline year: 2 years. Beyond it, revisit the year or the actor.
2. Concordance consistency tolerance (HS-based vs ICIO-based sector
   export share per actor): 10 percentage points per sector.
3. Decide where normalization scaling constants live: in
   `parameters.md`, or only in config with a pointer from
   `parameters.md`. My rule in `data.md` says config.
4. Kickoff decisions: final sector list (5 proposed, optional 6th
   "Metals and materials"), and stylized-first vs real-data-first.

Please also confirm that the variable list in the Normalization table
matches the World model groups in Mechanics.

## For Person 5 (`docs/questions.md`, `docs/idea.md`, integration pass)

Wording proposals for graduating items, once reviewed:

- Section 3.1: sector list proposed in `data.md` (open until the
  kickoff); concordance drafts v0.1.0 exist.
- Section 3.2: baseline year 2023 proposed; ICIO deferred to M7
  proposed; stylized-first with real data at M7 proposed. Lock waits on
  the TRAINS confirmation.
- Section 3.3: normalization rules proposed in `data.md`.
- Section 3.4: size encoding proposed in `data.md`.
- EU pin: proposed list in `selected.md`.
- New open items to add:
  - Repository data-file policy (below).
  - WITS/UNCTAD redistribution terms for derived tariff cells.

Seams I found for the DRY/link audit:

1. The canonical map in `idea.md` says `selected.md` holds the
   "baseline-year candidate", but `selected.md` says the year is in
   `data.md`. I put the proposal in `data.md`. The map should be
   aligned.
2. `CONTRIBUTING.md` forbids binary files and redistributing datasets,
   while `data.md` says processed baselines may be committed. I propose:
   raw files never committed, processed baselines as text CSV only
   (Parquet is binary), and TRAINS-derived cells only after the
   redistribution terms are verified. This needs a team decision.
3. `data.md` said the provenance log has 5 canonical fields. I kept
   those as required and added `file_id` plus applicable fields
   (`code_mapping`, `year_used`, `flags`, `sha256`), because
   `selected.md` already asks for code mapping and per-importer year to
   be logged.

## Review needed

- Cross-review by at least 2 peers on every proposal above.
- Person 1: sector list, concordance rows, normalization rules.
- Person 3: the Layer 1 record fields and interim tiers.
- Person 4: the directional-dependence precondition for the size check.

## Review round 1 (Person 3 review, Ahmed Mohamed Fathy Essa)

| # | Review point | Response |
|---|---|---|
| 1 | 5004 to 5006 are silk yarns | Fixed. Raw silk is 5001 to 5003 |
| 2 | Chapter 53 had no override | Fixed. Raw vegetable fibres are 5301 to 5305 |
| 3 | Chapters 50 to 53 fell into S1 | Fixed. Chapters 50 to 53 default to S5, with 5001-5003, 5101-5105, 5201-5203 and 5301-5305 overridden to S1 |
| 4 | Add sector import share | Added to the Layer 1 record (`selected.md`) and the Normalization table (`data.md`), plus net trade position by sector |
| 5 | Partner shares not split by sector | Split added (export and import dependence by sector). The Layer 1 wording is now accurate |
| 6 | Tiers say nothing about sector composition | Interim net exporter, net importer and mixed table added in `selected.md` |
| 7 | No rules for growth, price level, tariff revenue, employment share, hawkishness, commodity price index, world demand index, offer welfare delta | Rules added, with a signed -1 to 1 convention. The units are assumptions, because I did not have the Mechanics definitions. Person 1 and Person 3 must confirm each |
| 8 | Per-sector trade-flow matrices | Not confirmed as written. Keep flow over GDP, but use one constant per sector, and divide by the exporter's GDP so the value does not depend on the observer. Person 3 to confirm what "own GDP" means in the schema |

Open questions for Person 3:

1. Does "own GDP" in the observation schema mean the observer or the
   exporter of the cell?
2. Do you want the optional relative-to-baseline flow channel? It
   changes the schema.

The sector composition table is from general knowledge and several rows
are close calls, so it supports plausibility checks only.
