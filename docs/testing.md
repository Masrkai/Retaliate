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

Long tests are opt-in (round 2): the default run executes everything
except the gated sweeps, which skip unless `RETALIATE_LONG_TESTS=1`:

```sh
RETALIATE_LONG_TESTS=1 uv run python -m unittest discover -s tests/property -v
RETALIATE_LONG_TESTS=1 uv run python -m unittest tests.unit.test_jax_parity_matrix -v
```

Gated today: property long all-kinds games + long random-matrix sweep,
and the JAX long random step-parity sequence. Everything else runs by
default.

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
| KNOWN-10 | Metrics `trade_balance_bn` counts ROW-sourced imports but only modeled-actor exports (asymmetric by construction) | `test_engine_legality_lifecycle.TestMetricsAndTerminal.test_metrics_identities_and_history_cap` | `src/tradewar/engine/multi_country.py` `_sync_metrics` | Definition changed deliberately in engine, JAX obs, and UI together |
| KNOWN-11 | Generated shock draw sequences differ between Python and JAX by construction (round-3 taxonomy): Python draws from a fresh `Random(cfg seed, turn)` over the cfg kinds keys (actor drawn only for `currency_swing`); JAX draws from a threaded PRNG key over the fixed four `SHOCK_KINDS` (actor always drawn). Lifecycle structure (spell starts at probability 1, duration+cooldown spacing, magnitudes, finiteness) is common contract; exact sequences are not. Parity covers forced shocks only | `test_differential_fuzz.TestRandomDifferentialPythonJax.test_generated_shock_spell_structure_both_engines`; `test_jax_parity_matrix` generated-shock validity; forced equivalence in `test_v2_mechanics.TestJaxV2` | `src/tradewar/engine/multi_country.py` `_advance_shock`; `src/tradewar/envs/jax_env.py` shock draw | Unified per-turn hash draw implemented in both engines |
| KNOWN-13 | Save/load recomputes outcomes from the stored post-turn state, dropping a modifier (shock/subsidy window) that was active during the boundary turn but already expired when stored; loaded outcomes differ for that one boundary turn (seed-7 episode split 6: USA welfare off by 0.024) and reconverge after the next `end_turn`. Tariffs/meters/reputation always survive load exactly | `test_fullgame_persistence.TestPersistenceEquivalence.test_save_load_continue_equals_uninterrupted` split-6 pin | `src/tradewar/engine/multi_country.py` `_normalize_state`; shocks/subsidies countdown in `end_turn` | Last-turn active modifier values stored in state (or outcomes preserved on load when present) |

Removed in round 3: KNOWN-8 (validator semantic ranges now enforced at
load; `TestSemanticRangesEnforced` in
`test_engine_validation_characterization.py`), KNOWN-9
(`reputation_current` preserved on load), KNOWN-12
(`docs/parameters.md` lobbying/history rows corrected to shipped
values).

Measured training numbers (Elo rankings, paired-seed margins, the -0.535
max-tariff baseline) are report artifacts (`models/*_report.json`,
gitignored), not unit-test assertions: the tests pin orderings,
disclosures, and mechanisms, so recalibration does not churn the suite.

## Round 2 pinning map (2027-01-02 expansion)

| File | Pins |
|------|------|
| `tests/unit/test_engine_outcome_identities.py` (15) | Mechanics 5.2-5.8 formulas recomputed independently: revenue, price/volume/border terms, diversion accounting incl. capacity conservation, derived signals, reward components, collapse boundary, all-key sector sums |
| `tests/unit/test_engine_legality_lifecycle.py` (20) | Mask-vs-apply equivalence, tier/budget/capital boundaries, mask approximation pins, observation contract, approval/reserves/credibility updates, metrics identities, collapse terminance, `_normalize_state` |
| `tests/unit/test_mechanics_edges.py` (26) | Exact deal/expiry/credibility arithmetic, subsidy window, dispute stacking, each shock kind + lifecycle, retaliate modes + bundle slot budget, bloc clamp precedence table, export caps, remedy window, waterfill corners |
| `tests/unit/test_engine_validation_characterization.py` (16) | Remaining structural rejections, boundary exception types, unvalidated-semantics pins (KNOWN-8) |
| `tests/unit/test_status_oracles.py` (10) | Two-country/multi parity (ROW zeroed), Nash pass-through sweep refinement of KNOWN-1 (holds 0.85, breaks 0.9+ in named groups), mock spike status, parameters-to-config sync |
| `tests/unit/test_jax_parity_matrix.py` (10, 1 long-gated) | Step parity: remedy/dispute, subsidy window, bloc/exit/export, retaliate modes + bundle budget, both-side breach, v3 mask kinds, generated-shock status (KNOWN-11) |
| `tests/unit/test_platform_completion.py` (32) | Classical v3 branches, controller contracts, advisor branches, scenario validation/outcome rules, file-protocol failures, TRAINS aggregation + validator negatives |
| `tests/property/test_engine_properties.py` (+5, 2 long-gated) | All-action-kind random games with shocks on, real-world config, shocks-on determinism; long 60-turn games + 300-matrix sweep under `RETALIATE_LONG_TESTS=1` |

Regression fixes landed with round 2 (each with its failing-first test):
non-dict agent actions crashing `apply_actions`; propose mask ignoring
reverse-direction proposals; retaliate bundles consuming cell budget
instead of one slot; Python retaliate mask legality (capital/ceiling)
diverging from the JAX mask; `load_trains_matrices` always rejecting
valid CSVs (wrong column key). Test names live in the files above.

## Round 3 pinning map (2027-01-02 retire / cross-check / ship)

| File | Pins |
|------|------|
| `tests/unit/test_differential_fuzz.py` (3) | Default-run short multi-seed randomized Python/JAX differential sequences (shocks off, tariffs/approval/capital/reserves/reward per turn); generated-shock spell structure in both engines (KNOWN-11 taxonomy); two-country oracle over seeded-random tariff pairs |
| `tests/unit/test_fullgame_persistence.py` (5) | All three scenario presets played to terminal: do-nothing wins at turn 20, scripted hawk-all loses by approval; save/load/continue equals uninterrupted at splits 3/6/9 (KNOWN-13 pin at split 6); replay and `save_game` file round-trip equality at full length |
| `tests/balance/test_stylized_facts_advisory.py` (+1) | Multi-seed (0-3) advisory reporting with engaged/violated counts per fact; direction warns only, structural soundness hard |
| `test_engine_validation_characterization.py` (flipped) | KNOWN-8 removal: round-2 acceptances are now load-time rejections (`TestSemanticRangesEnforced`) |
| `test_engine_legality_lifecycle.py` (flipped) | KNOWN-9 removal: `test_normalize_preserves_reputation_current` |

Src changes landed with round 3 (each with its flipped/pinning test):
`validate_config` semantic ranges in `multi_country.py`;
`_normalize_state` preserves `reputation_current`. KNOWN-11 shock
unification deliberately not attempted: sequences classified and
pinned (above), forced-shock parity unchanged.

## Rules for new tests

- New documented limitation, deferred item, or interim value lands with
  its characterization test and a registry row in the same change.
- A hard test may assert bounds, identities, orderings, and determinism;
  exact measured magnitudes belong in reports or the known-limitation tier.
- Advisory checks warn, never fail, on direction - but always fail on
  structural damage (non-finite values, broken bounds, incomplete runs).
- Bugs exposed by a new test are fixed with a regression test that stays
  (round 2 fixes are listed above; earlier rounds filed them separately).
