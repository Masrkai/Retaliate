# Selected countries and blocs

Recorded: 2026-12-20. Updated: 2026-12-21 (Person 2 proposals: EU
membership pin, code check status, Layer 1 profile input).

> **Note:** The actor codes in the "Selected actors" table must be
> checked against the metadata of each dataset as actually downloaded,
> before filtering or building the baseline. Code systems differ per
> source (for example BACI exporter/importer codes are numeric codes
> inherited from UN Comtrade, WDI and TRAINS use ISO3 reporter codes,
> and the EU bloc code is not the same in every source). Do not assume
> the table codes match the downloaded files; verify them against the
> country/code list shipped with each download, and record the code
> mapping actually used in the provenance log (see `docs/data.md`).

This file records the countries and blocs that participate in the
simulator, the data each one needs, and how behaviour profiles will be
built from that data. It resolves the country-list question formerly in
`docs/questions.md` Section 3 (now tracked there as resolved). Dataset
access and licensing terms are in `docs/data.md`. Counts are in
`docs/parameters.md`; variables and mechanics are in
`docs/components/game_mechanics.md` (World model).

## Selected actors

8 actors: 7 countries and 1 bloc. This is the example list from
`docs/setting1.md` (Scope), confirmed unchanged. This table is the canonical
actor list.

| # | Actor | Codes for data filtering | Type | Why included |
|---|---|---|---|---|
| 1 | United States | USA / 840 | Country | One side of the central rivalry; largest economy in the set |
| 2 | China | CHN / 156 | Country | Other side of the central rivalry; major exporter to all others |
| 3 | European Union | EU bloc (see below) | Bloc, single actor | Exercises the bloc-membership mechanics; large third pole |
| 4 | Japan | JPN / 392 | Country | Advanced-economy exporter, deeply integrated in Asian supply chains |
| 5 | India | IND / 356 | Country | Large developing economy, mostly a third party in a US-China war |
| 6 | Mexico | MEX / 484 | Country | Highly US-dependent neighbour; prime trade-diversion beneficiary |
| 7 | Canada | CAN / 124 | Country | Highly US-dependent neighbour; resource exporter |
| 8 | Brazil | BRA / 076 | Country | Large developing commodity exporter, third-party/diversion case |

Numeric codes are UN M49 codes, which match the exporter/importer codes
used in BACI. ISO3 codes match WDI and TRAINS reporter codes.

Code check status (2026-12-21): the WITS tariff availability catalog
lists the 7 countries with the same numeric codes as the table (840,
156, 392, 356, 484, 124, 076) and lists the EU as one reporter with
numeric code 918 and reporter code EUN. BACI and WDI codes are not yet
checked against their downloaded files (tracked in `docs/data.md`, Open
verification items).

Why this set:

- It contains a plausible central rivalry (US-China), a bloc actor
  (EU), two US neighbours with strongly asymmetric dependence, and
  large third parties (India, Brazil, Japan) that can gain from trade
  diversion when the principals fight
  (`docs/components/game_mechanics.md`, Substitution and trade diversion).
- Sizes, openness and dependence vary widely, which the stylized-fact
  checks in `docs/training.md` (Stylized-fact checks) require.
- Actor/sector counts keep the matrices small and training within the
  hardware target in `docs/parameters.md` (Performance targets).
- The set is inside the padded maximum shapes required by the
  observation schema (`docs/components/agent.md`, Contracts), so no
  schema change is implied by this list.

## EU handling rule

The EU participates as **one actor**, not as member states.

- BACI reports EU member states individually. EU flows are the sum of
  member-state flows with partners outside the EU. Intra-EU flows are
  excluded (set to zero/not applicable), because inside the bloc they
  are domestic trade, not international trade between actors.
- TRAINS treats the EU as a single reporter, which matches this
  aggregation.
- Openness for the EU actor is computed from extra-EU trade flows
  divided by EU GDP, rather than taken from a WDI aggregate blindly,
  so that it is comparable with the country actors.
- The exact EU membership list is the member states at the baseline
  year. The list is pinned below for the proposed baseline year; do not
  change it silently between baseline builds.

### Pinned EU membership list (proposal, baseline year 2023)

Status: proposal, tied to the proposed baseline year in `docs/data.md`
(Baseline year lock proposal). If the baseline year changes, re-check
this list.

Membership at the baseline year: the 27 member states below. The United
Kingdom left in 2020 and is not part of the EU actor; it falls into the
rest-of-world aggregate. Croatia (member since 2013) is included.

| ISO3 | Member state | Expected numeric code |
|---|---|---|
| AUT | Austria | 040 |
| BEL | Belgium | 056 |
| BGR | Bulgaria | 100 |
| HRV | Croatia | 191 |
| CYP | Cyprus | 196 |
| CZE | Czechia | 203 |
| DNK | Denmark | 208 |
| EST | Estonia | 233 |
| FIN | Finland | 246 |
| FRA | France | 251 |
| DEU | Germany | 276 |
| GRC | Greece | 300 |
| HUN | Hungary | 348 |
| IRL | Ireland | 372 |
| ITA | Italy | 380 |
| LVA | Latvia | 428 |
| LTU | Lithuania | 440 |
| LUX | Luxembourg | 442 |
| MLT | Malta | 470 |
| NLD | Netherlands | 528 |
| POL | Poland | 616 |
| PRT | Portugal | 620 |
| ROU | Romania | 642 |
| SVK | Slovakia | 703 |
| SVN | Slovenia | 705 |
| ESP | Spain | 724 |
| SWE | Sweden | 752 |

The numeric codes are expected values only. Several sources use
special codes for a few members (for example Italy, France, or Belgium
and Luxembourg may appear under different or combined codes depending on
the source and release). Verify each against the `country_codes` file
that ships with the BACI download, and record the mapping actually used
in the provenance log.

## Data needed per actor

Access and licensing for every source below are recorded in
`docs/data.md`. Downloads are filtered to the codes in the table
above; the full global files are not needed.

| Need | Source | Per-actor extraction |
|---|---|---|
| Baseline trade flows | CEPII BACI | Flows between every pair of selected actors, plus flows to/from the rest of the world in aggregate, aggregated from HS6 to the selected sectors via the concordance |
| Baseline applied tariffs | UNCTAD TRAINS via WITS | Tariff schedule of each actor as importer, over the other 7 actors, aggregated to sectors (trade-weighted). Latest available year on or before the baseline year per importer |
| GDP, growth, openness | World Bank WDI | One row per actor for the baseline year; EU GDP is the sum/aggregate of members, EU openness computed as above |
| Sector output shares and imported-input shares (optional) | OECD ICIO | Output/value added by industry per actor, mapped to the selected sectors; foreign value-added share per sector |
| Sector employment shares | WDI (coarse) or stylized | WDI sector employment is only agriculture/industry/services; finer splits are stylized design values, documented as such |

Baseline year: the proposal and its rationale are recorded in
`docs/data.md` (Baseline year lock proposal; this file does not restate
the year). The TRAINS availability check per actor, and the decision
rule when an importer lacks the baseline year, are recorded there too.
If an actor has no tariff data near the baseline year, that is a reason
to revisit either the baseline year or the actor list - not to silently
mix years. Locking the baseline year is tracked in `docs/questions.md`.

## From data to behaviour sketches

Per-country behaviour is built in two layers. Only the first layer
comes from the datasets; the second is authored design.

Layer 1 - quantitative profile (derived from data):

- Market size (GDP) and openness.
- Bilateral dependence: each actor's import/export shares with each
  partner, by sector, from BACI. This captures asymmetries such as
  Mexico's dependence on the US market versus the reverse.
- Export/import composition by sector, which sectors the actor is a
  net exporter or importer in.
- Imported-input share per sector (OECD ICIO, or stylized), which
  determines how much its own producers are hurt by its own tariffs.

Layer 2 - personality sketch (authored, not in any dataset):

- The parameter vector is canonical in `docs/parameters.md`
  (Personality parameters) and is not restated here.
- Leader hawkishness and sector lobbying weights (country variables in
  `docs/components/game_mechanics.md`, World model).
- These values are informed by Layer 1 (for example, a small, highly
  dependent economy gets lower plausible aggression; an actor whose
  exports concentrate in one sector gets a high sector-priority
  weight for that sector) but are then fixed as documented design
  choices in config. They feed the classical agents directly and the
  learned agents as personality-vector and country-embedding inputs
  (`docs/components/agent.md`, Learned).
- Personalities are intentionally stylized. They are not inferred
  from real leaders' records, and the game must not present them as
  judgements about real governments (`docs/setting1.md`, Scope and Risks).

### Layer 1 profile input for Person 3 (interim)

Status: interim, qualitative. The BACI, WDI and ICIO downloads were not
available when this was written, so no computed values are given here.
The tiers below are orders of magnitude from general knowledge, and
exist only so Person 3 can start personality and schema work. They are
replaced by computed values at baseline build and must not be used as
numbers.

Profile record per actor (fields and normalization in `docs/data.md`,
Normalization table; the same record is the stylized-world source until
real data replaces it):

| Field | Meaning |
|---|---|
| Market size share | Actor GDP over the sum of selected-actor GDP |
| Openness | Goods trade over GDP (EU: extra-EU) |
| Export dependence on partner j | Share of exports going to partner j, all sectors and by sector |
| Import dependence on partner j | Share of imports from partner j, all sectors and by sector |
| Sector export share | Share of exports by sector |
| Sector import share | Share of imports by sector |
| Net trade position by sector | (exports - imports) / (exports + imports); positive means net exporter |
| Imported-input share | Global stylized value until ICIO is decided |

The by-sector partner shares make the "by sector" wording in the Layer
1 list above accurate. The matrices are 8 actors by 7 partners plus rest
of world by the sector count, per direction, which stays small.

Interim qualitative tiers:

| Actor | Size tier | Openness tier | Directional dependence note |
|---|---|---|---|
| United States | A (largest) | Low | Large market that others depend on; imports concentrated on Canada, Mexico, China |
| China | B | Low to medium | Diversified destinations; the US is a large but not dominant destination |
| European Union | B | Low to medium (extra-EU only) | Spread across partners; US and China are the largest single partners |
| Japan | C | Medium | Mid-sized dependence on the US and China |
| India | C | Low to medium | Mostly a third party; the US is its largest single destination, without dominating |
| Brazil | D | Low | Commodity exports; China is the largest single partner |
| Canada | D | High | Very high export dependence on the US |
| Mexico | D | Very high | Very high export dependence on the US |

Interim sector composition (sector IDs from `docs/data.md`: S1 agriculture
and food, S2 energy and extractives, S3 autos and transport, S4
electronics, S5 general manufacturing). Likely net position by sector,
from general knowledge only; several are close calls and are marked
"mixed". Replace with computed net trade position at baseline build.

| Actor | Likely net exporter | Likely net importer | Mixed or unclear |
|---|---|---|---|
| United States | S1 | S3, S4, S5 | S2 (recently a net exporter of energy overall; verify) |
| China | S4, S5 | S1, S2 | S3 (growing exports) |
| European Union | S3, S5 | S2 | S1, S4 |
| Japan | S3 | S1, S2 | S4, S5 |
| India | S1 | S2, S4 | S3, S5 |
| Mexico | S3 | S5 | S1, S2, S4 |
| Canada | S1, S2 | S3, S4, S5 | none |
| Brazil | S1, S2 | S3, S4, S5 | none |

How to use it for lobbying checks (Person 3): a sector in the net
exporter column is a candidate for a high lobbying weight on export
protection and retaliation exposure; a sector in the net importer
column is a candidate for high weight on import-competing producers and
for the hawk agent's import-side targeting. The table is a plausibility
check only. It cannot confirm exact weights, and it must not be read as
data.

Size tiers: A is the largest economy in the set; B is a group of two
economies of broadly similar size; C and D are smaller, with D the
smallest (Brazil, Canada and Mexico are close to one another, so their
order within D is not meaningful here).

## Still open

Not decided by this file and not listed here: sector list and
concordances (draft in `docs/data.md`), baseline-year lock (proposal in
`docs/data.md`), per-actor personality/lobbying values, and
normalization constants are tracked only in `docs/questions.md`, the
single open-decision tracker.

## Changing this list later

Adding, removing or swapping an actor is a world-config change, not a
code change (`docs/components/agent.md`, Extension recipes), but it
requires, in order:

1. Update this file and the actor's row in the data checklist above.
2. Re-run the TRAINS availability check for the new actor.
3. Rebuild the baseline matrices and provenance log (`docs/data.md`).
4. Re-author Layer 2 personality values for the changed actor(s).
5. Re-run the stylized-fact and balance tests (`docs/training.md`,
   Evaluation), because country-size asymmetry and diversion results
   depend on the participant set.
6. Retrain or fine-tune learned agents; classical agents only need
   composition entries in config.
