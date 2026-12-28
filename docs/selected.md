# Selected countries and blocs

Recorded: 2026-12-20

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
  year. Pin the list in the world config when the baseline is built
  (milestone M7 in `docs/setting1.md`, Roadmap) and record it there; do not
  change it silently between baseline builds. Pinning it is tracked in
  `docs/questions.md`.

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

Baseline year: the current candidate and its BACI rationale are recorded
in `docs/data.md` (CEPII BACI notes; this file does not restate the year).
A spot check of the WITS tariff availability catalog shows Brazil and
India reporting TRAINS tariffs through the candidate year. Before the
baseline is locked, verify TRAINS availability for all selected actors
for the baseline year using the WITS data-availability catalog/API, and
record the year actually used per importer in the provenance log
(`docs/data.md`, Provenance log). If an actor has no tariff data near the
baseline year, that is a reason to revisit either the baseline year or
the actor list - not to silently mix years. Locking the baseline year is
tracked in `docs/questions.md`.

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

## Still open

Not decided by this file and not listed here: sector list and
concordances, baseline-year lock, pinned EU membership list, per-actor
personality/lobbying values, and normalization constants are tracked
only in `docs/questions.md`, the single open-decision tracker.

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
