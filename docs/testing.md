# Testing: tiers, engine status, and known limitations

This file is the registry for what the test suite promises. It does not
restate design claims - those stay canonical in
`docs/components/game_mechanics.md`, `docs/parameters.md`,
`docs/questions.md`, and `docs/training.md`. It maps each claim to the
tests that pin it and states what should happen when a test fails.

## Tiers

| Tier | Location | Failure means |
|------|----------|---------------|
| Hard | `tests/unit/` (invariants, validation), `tests/property/` | Engine bug. Always blocks. |
| Hard (controlled) | `tests/balance/test_stylized_facts.py` | Engine bug in an isolated case. Always blocks. |
| Known-limitation | `tests/unit/test_known_limitations.py` | The documented limitation changed. Update the test, the docs claim, and this registry together - deliberately, never by deleting the test. |
| Advisory | `tests/balance/test_stylized_facts_advisory.py` | Full-game emergent dynamics drifted from the literature direction. Reported as a warning in CI logs; never blocks. Ruling: `docs/training.md` section 3.1. |

Hard invariants cover bounds (approval 0-100, capital in [0, cap],
non-negative finite flows/components), accounting identities (welfare
decomposition Mechanics 5.8, sector-to-country sums, reward component
sums, baseline-flow conservation), determinism, and load-time config
validation. Property tests repeat the hard invariants over seeded-random
matrices and games (fixed seeds in `tests/property/` - a failure
reproduces exactly; no property library dependency).

## Run

```sh
uv run python -m unittest discover -s tests/unit -v
uv run python -m unittest discover -s tests/balance -v
uv run python -m unittest discover -s tests/property -v
```

CI (`.github/workflows/tests.yml`) runs all three directories.
JAX-dependent tests skip only when JAX is not installed; a skip in CI
(where `uv sync --locked` installs it) is a failure to investigate.

## Known-limitations registry

| ID | Limitation | Pinned by | Documented in | Removed when |
|----|------------|-----------|---------------|--------------|
| KNOWN-1 | Nash validation predicates break at pass-through >= 0.9 (holds at shipped 0.8) | `test_known_limitations.TestNashPassThroughBoundary` | `docs/tasks.md` M7 status; `docs/parameters.md` section 5 ranges | Mechanics 5.8 revised so predicates hold at high pass-through |
| KNOWN-2 | `real_world_2023.json` has measured flows but zero starting tariffs; stylized config remains the playable default | `test_known_limitations.TestDeferredCalibration`, `test_engine_invariants.TestShippedConfigs.test_default_config_is_the_stylized_one` | `docs/tasks.md` M9 status (TRAINS deferred, D8 gate not met) | TRAINS data lands and the default-config decision is revisited |
| KNOWN-3 | Persistent-flows spike is Python-only; the JAX env rejects the flag | `test_known_limitations.TestJaxPersistentFlowsRejection` | `docs/tasks.md` M8 status (gate D6) | Persistent dynamics ported to JAX |
| KNOWN-4 | Old-schema checkpoints are rejected (by design); a checkpoint with a deleted `.card.json` bypasses the check (quirk, not endorsed) | `test_known_limitations.TestSchemaAndCheckpointLimitation` | `docs/training.md` section 1 (M8/M9) | (a) never - breaking bumps stay loud; (b) card required at load |
| KNOWN-5 | Global pass-through/elasticity/input-share/diversion are interim starting points, not sector-locked literature values | `test_known_limitations.TestDeferredCalibration.test_interim_global_parameters_are_pinned_starting_points` | `docs/parameters.md` section 1 | Sector lock replaces globals with per-sector values |
| KNOWN-6 | World-config `schema_version: 1` is a different field from agent/checkpoint schema v3 | `test_known_limitations.TestSchemaAndCheckpointLimitation.test_world_config_schema_is_not_the_agent_schema` | `src/tradewar/engine/multi_country.py` header | Either schema bumps - update both numbers here deliberately |
| KNOWN-7 | v3 learned policy ships as Hard without a rerun league/exploiter check; passive/do-nothing cores remain near-optimal baselines | `test_known_limitations.TestLearnedPresetDisclosure` (roster-note disclosure) | `docs/training.md` section 1 (M9); `configs/agents/classical_roster.json` hard note | v3 league/exploiter rerun done and roster note updated |


Measured training numbers (Elo rankings, paired-seed margins, the -0.535
max-tariff baseline) are report artifacts (`models/*_report.json`,
gitignored), not unit-test assertions: the tests pin orderings,
disclosures, and mechanisms, so recalibration does not churn the suite.

## Rules for new tests

- New documented limitation, deferred item, or interim value lands with
  its characterization test and a registry row in the same change.
- A hard test may assert bounds, identities, orderings, and determinism;
  exact measured magnitudes belong in reports or the known-limitation tier.
- Advisory checks warn, never fail, on direction - but always fail on
  structural damage (non-finite values, broken bounds, incomplete runs).
- Bugs exposed by a new test are fixed with a regression test that stays
  (round 2 fixes are listed above; earlier rounds filed them separately).
