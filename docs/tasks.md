# Tasks: M0 design closure and scaffolding

Status: task tracker for closing the pre-implementation decisions and
starting milestone M0 (`docs/setting1.md`, Roadmap). This file tracks who
does what. It is not a second open-decision list: open decisions stay
only in `docs/questions.md`, numeric values stay only in
`docs/parameters.md`, and the stack mandate stays only in
`CONTRIBUTING.md`. Tasks below reference those files by section
instead of restating them.

Names are placeholders. Replace Person 1 to Person 5 with real names
once assigned, matching skills (JAX, data, Godot) to the roles.

## Rules for all tasks

- One standalone branch per person and topic, per `CONTRIBUTING.md`.
- Discuss every decision with at least 2 peers before merging, and
  put the doc change before any code that depends on it.
- Single-editor rule to avoid merge collisions:
  - `docs/parameters.md`: Person 1 only. Others propose values in
    their PR description.
  - `docs/questions.md` and `docs/setting1.md`: Person 5 (integrator)
    only. Others propose wording in their PR description.
- Each person edits only the canonical file(s) they own (see
  assignment below). Cross-file changes go through the owner.
- Parked items in `docs/questions.md` section 7 (corruption, military
  power, sanctions and similar) are assigned to nobody. Do not design
  them in this phase.

## Assignment summary

| Person | Role | Owns (canonical home) | Branch prefix |
|---|---|---|---|
| Person 1 | Mechanics | `docs/components/game_mechanics.md`, `docs/parameters.md` | `docs/p1-mechanics` |
| Person 2 | Data | `docs/data.md`, `docs/selected.md` | `docs/p2-data` |
| Person 3 | Agents | `docs/components/agent.md` | `docs/p3-agents` |
| Person 4 | Training and evaluation | `docs/training.md` | `docs/p4-training` |
| Person 5 | Presentation and integration | `docs/components/visuals.md`, `docs/setting1.md`, `docs/questions.md`, `README.md` (new) | `docs/p5-visuals` |

## Blockers and critical path

Snapshot: the repo is docs-only so far (no code, `README.md`,
`configs/`, schemas, or CI yet). Per-person sections below:
Person 1 has 2 of 15 items still unchecked (per-sector elasticity
values, final reward weights - see its status note), Persons 2 to 5
are fully unchecked (9, 7, 9, 10 items). The full task detail for each person
stays in those sections; this section only indexes what blocks whom,
so it does not restate them. Parked items (`docs/questions.md`
section 7) are not blockers - they are assigned to nobody.

| # | Blocker | Blocks | Owner(s) |
|---|---|---|---|
| 0 | No real assignees yet: Person 1 to Person 5 are placeholders, to be matched to JAX, data, and Godot skills before step 2 in Sequence below | Everything | Team |
| 1 | Joint kickoff (step 1 below): final sector list, and stylized-first vs real-data-first | Concordances, elasticity granularity, all schema shapes | Persons 1 and 2 jointly |
| 2 | Core economics shapes decided by Person 1 (global pass-through, literature elasticities per sector, proportional diversion, terms-of-trade gains allowed); per-sector values pending blocker 1 | Person 2 concordance granularity, Person 4 Nash benchmark, Person 3 schemas | Persons 1 and 2 (kickoff) |
| 3 | Welfare, revenue, approval, lobbying shape, political capital, and reward definitions decided by Person 1; final reward weights and tuned collapse threshold pending | Person 3 personalities and lobbying values, Person 4 reward weights, Nash, and degenerate-strategy tests | Person 4, with Person 1 |
| 4 | Baseline data unverified: TRAINS coverage and baseline-year lock, EU membership pin, normalization, country-size encoding, ICIO-in-v1 vs deferred (`docs/questions.md` sections 3.2 to 3.4) | Person 3 Layer 1 profiles, schemas, normalization constants | Person 2 |
| 5 | Spikes not run (time-boxed, verdicts only): Person 4 library spike, Person 5 bridge, SVG pipeline, and label spikes (`docs/questions.md` sections 8.1, 8.3, 8.4, 9.1 to 9.3) | Production code for training and presentation; SVG/label results may force a late design change | Persons 4 and 5 |
| 6 | Process gates: cross-review by at least 2 peers, integration pass, single-editor rule (`docs/parameters.md`: Person 1; `docs/questions.md` and `docs/setting1.md`: Person 5) | Mergeable docs; M0 scaffold only after steps 1 to 4 in Sequence below exit | All; integration by Person 5 with Person 1 |

- [ ] Assign real names to Person 1 to Person 5, matched to skills
  (JAX, data, Godot), before starting step 2 in Sequence below.
- [ ] Hold the joint kickoff (Persons 1 and 2) and record both
  decisions in their canonical homes per the assignments below.

Dependency chain:

```text
[P1+P2 kickoff: sectors + stylized/real] -> P1 economics + P2 concordances/baseline
  -> P3 schemas/personalities (needs P2 Layer 1 + normalization, P1 lobbying/reward)
  -> P4 Nash/reward/eval (needs P1 terms-of-trade, P3 difficulty/contract tests)
  -> P5 bridge (needs P3 human-agent handoff; actor list from P2)
  -> Cross-review -> Integration (P5/P1) -> M0 scaffold -> M1+
```

Per-person `Depends on` notes below are the detailed form of this
chain; update both places together when a dependency changes.

## Person 1 - Mechanics

Owns: `docs/components/game_mechanics.md`, `docs/parameters.md`.

- [x] Pass-through: global vs per-sector, and source (questions
  section 1.1). Record the choice and rationale in Mechanics 5.2.
  Decided: one global fraction, design-parameter source.
- [ ] Elasticity: literature values per sector or one stylized value
  for v1, with published ranges (questions section 1.2, Mechanics 5.3).
  Decided: literature per sector; per-sector values land at the sector
  lock, interim global starting value in `docs/parameters.md`.
- [x] Substitution and diversion split: domestic vs third-country
  shares, per sector or uniform; rest-of-world treatment
  (questions sections 1.3, 4.5, 4.6; Mechanics 5.4).
  Decided: uniform domestic share, remainder by baseline shares,
  rest of world passive aggregate.
- [x] Terms of trade: can a large importer gain at the partner's
  expense, or do tariffs always lose for the imposer in v1
  (questions section 1.5). This decides the Nash benchmark shape
  owned by Person 4. Decided: unilateral gain possible, mutual Nash
  worse for both (Mechanics 5.8).
- [x] Welfare decomposition, weights shape, and double-counting
  rules between consumer, producer, and revenue terms (questions
  section 2.1; Mechanics 5.8 and Reward design).
- [x] Revenue use, reserves floor or borrowing limit (questions
  section 2.2; Mechanics 5.7). Decided: no borrowing, zero floor.
- [x] Approval: scale, starting value, weights, drift-back rate
  (questions section 2.3; Mechanics 5.8). Decided: no win term in v1.
- [x] Lobbying weight shape per sector/country (questions section
  2.4). Final per-actor values are authored with Person 3.
- [x] Political capital: cost per action type/tier, regeneration,
  blocking rules (questions section 2.5; Mechanics 5.1).
- [x] Retaliation guardrails beyond the ceiling and action costs;
  confirm retaliation stays emergent (questions section 4.2).
- [x] Deal terms shape, acceptance input, credibility update/decay;
  subsidy and dispute effect shapes (questions sections 4.3, 4.4;
  Mechanics 5.9, 5.10). Decided: acceptance is the partner agent's
  decision on engine signals; dispute has no automatic tariff effect.
- [x] Implementation lag: uniform or per-sector (questions
  section 4.1). Decided: uniform.
- [x] v1 shock list with trigger, cooldown, magnitude, duration
  (questions section 5; Mechanics 5.11). Decided: 4 stylized shocks,
  fixed values, historical-volatility scaling deferred.
- [ ] Reward component definitions and world-trade-collapse penalty
  shape (questions section 6.1; Mechanics Reward design). Final
  weights are set with Person 4. Definitions, normalization, and
  penalty shape are decided; final weights and tuned threshold wait
  on Person 4.
- [x] Add every resulting numeric value to `docs/parameters.md`
  only, marked as target/starting point where unvalidated.

Exit deliverable: decisions above written into Mechanics and
Parameters, plus a sensitivity-sweep list (questions section 6.5).
Status: shape decisions written into Mechanics sections 5.1 to 5.11
and Reward design, starting-point values in `docs/parameters.md`
sections 1 and 5. Pending portions are only the unchecked items:
per-sector elasticity values, final reward weights, and the values
gated below. `docs/questions.md` graduation is Person 5's integration
pass, not done here.

Depends on: Person 2 for the final sector list (joint decision,
step 1 below), the ICIO-vs-stylized imported-input recommendation,
and TRAINS preferential headroom for deal magnitudes; Person 3 for
final per-actor lobbying values; Person 4 for final reward weights.

## Person 2 - Data

Owns: `docs/data.md`, `docs/selected.md`.

- [ ] Verify TRAINS coverage for all 8 selected actors at the
  candidate baseline year; lock the year, or record the actual year
  per importer in the provenance log (questions section 3.2;
  `selected.md`, Data needed per actor).
- [ ] Final sector list (joint with Person 1) and draft
  HS-to-sector and ISIC-to-sector concordances, pinned and
  versioned (questions section 3.1; Mechanics, Derived baseline
  objects).
- [x] Pin the EU membership list at the baseline year for world
  config (`selected.md`, EU handling rule). Pinned at M7 start
  (2026-12-28): EU27 rows of `godot/maps/regions.csv`, baseline
  2023 (docs/data.md, M7 pipeline implementation).
- [ ] Normalization: unit, range, and scaling constant per country
  variable for the data dictionary (questions section 3.3).
- [x] Country-size encoding so the size stylized-fact check can
  pass (questions section 3.4; checks in `docs/training.md`).
  Stylized encoding (GDP, openness, bilateral import shares) in
  `configs/world/stylized_world.json`; symmetric-case test passes.
  Real-data normalization constants remain with the M7 baseline lock.
- [x] Recommendation: ICIO in the v1 core vs deferred to M7 with a
  stylized imported-input share (questions section 3.2; Mechanics 5.5).
  Decided for M2 (2026-12-24): deferred to M7, stylized share in use.
- [x] Recommendation: stylized numbers for v1 with real data at M7,
  vs real baseline data for v1 (questions section 3.2).
  Decided for M2 (2026-12-24): stylized numbers, real data at M7.
- [x] Provenance-log template (field list already canonical in
  `data.md`, Preprocessing and provenance) and credits/attribution
  draft (BACI/CEPII, World Bank WDI and WITS/TRAINS, OECD).
  Implemented at M7 (2026-12-28): `data/processed/provenance_log.csv`
  written by `tools/fetch_data.py`; TRAINS credits join it once the
  WITS confirmation lands.
- [ ] Layer 1 per-actor profiles input for Person 3: GDP, openness,
  bilateral dependence, sector composition, imported-input shares
  (`selected.md`, From data to behaviour sketches).

Exit deliverable: baseline-lock proposal, concordance drafts, EU
list, normalization table, provenance template.

Depends on: Person 1 for sector granularity and elasticity shape.

## Person 3 - Agents

Owns: `docs/components/agent.md`.

- [x] Machine-readable drafts of the observation, mask, and action
  schemas (contracts canonical in agent.md section 7.3): fields,
  shapes, padding to maximum counts, normalization constants by
  reference to Person 2, schema versions.
  Implemented v1 as JSON-shaped dicts (engine builds observation/mask;
  mismatched versions fail loudly). Real-data normalization constants
  arrive with the M7 baseline lock.
- [x] Specs for the 5 classical decision cores (tit-for-tat, hawk,
  dove, utility, opportunist; taxonomy in agent.md section 4.1):
  inputs, personality-vector use, outputs per core.
  Implemented in `src/tradewar/agents/classical.py`.
- [x] Layer 2 personality and lobbying values per actor, informed
  by Person 2 Layer 1 profiles (questions section 9.6;
  `selected.md`, Layer 2). Vector definition stays in
  `docs/parameters.md` via Person 1.
  Authored in `configs/agents/classical_roster.json` (personalities)
  and `configs/world/stylized_world.json` (lobbying, mean-normalized).
- [x] Difficulty presets mapped to the levers in agent.md
  section 5.1, without changing any schema.
  Easy (dove) and normal (utility) presets in the roster; hard/expert
  need learned policies (M4).
- [x] Contract-test list turned into test specifications from the
  table in agent.md section 7.6 (mask respect, determinism, batch
  invariance, shape/schema, swap, latency, no-leak, constraint),
  ready for the `tests/` layout in `docs/setting1.md` section 4.
  Implemented in `tests/unit/test_classical_agents.py`; the latency
  test is deferred to M3 JAX measurement.
- [x] Registry and config composition example: one scenario with
  per-country composition entries, policy groups, and a model-card
  example (agent.md sections 7.3, 7.4).
  Registry plus roster composition implemented; model cards arrive
  with learned checkpoints at M4.
- [x] Human-agent handoff spec for Person 5: what Godot sends and
  receives per turn (questions section 8.1).
  Implemented: Godot sends set_tariff/end_turn payloads; the engine
  returns the full state and runs the roster for non-player actors.

Exit deliverable: schema drafts, 5 classical specs, personality
table draft, contract-test specifications, composition example.

Depends on: Person 2 (Layer 1, normalization); Person 1 (lobbying
and reward shapes).

## Person 4 - Training and evaluation

Owns: `docs/training.md`. Numeric learning values go through
Person 1 into `docs/parameters.md`.

- [x] Library spike and decision: custom pure-JAX PPO loop vs
  JaxMARL, PettingZoo interop vs JAX-native wrapper only, NN and
  optimizer library defaults, supported Python version pin
  (questions sections 9.1 to 9.3; training.md section 5).
  Decided at M3 (2026-12-25): custom pure-JAX env/PPO path, JAX-native
  parallel wrapper only (no JaxMARL, no PettingZoo library), Python
  >=3.11 with CPU JAX pinned in `uv.lock`; NN/optimizer libraries
  deferred to the M4 PPO loop. Recorded in `docs/training.md`
  (Training pipeline, M3 implementation) and `docs/questions.md`
  section 9.
- [x] Nash/optimal-tariff benchmark design for the 2-country,
  1-sector case: computation method and pass tolerance
  (questions section 6.3; needs Person 1 section 1.5 decision).
  Implemented at M1 (2026-12-23): dense-grid best responses on the
  shared engine payoff, iterated to a fixed point; method and
  validation predicates in `docs/training.md` section 2, solver in
  `src/tradewar/benchmark/nash.py`. Learned-agent pass tolerance
  remains with the M4 training work.
- [x] Stylized-fact checks: which are hard pass/fail vs advisory
  (questions section 6.4; canonical list in training.md 3.1).
  Ruled at M5 start (2026-12-28): hard in controlled cases
  (`tests/balance/`), advisory in full-game play.
- [x] Degenerate-strategy tests: prove max-tariffs-everywhere and
  do-nothing-forever are not optimal (questions section 6.2).
  Implemented at M4 in `src/tradewar/training/evaluate.py`: max-tariff
  scores -0.526 (not optimal); do-nothing is near-optimal in free-trade
  self-play and disclosed as such (learned greedy within 0.013).
- [x] Reward weights proposal per component, with the
  world-trade-collapse threshold and penalty size (questions
  section 6.1; components in Mechanics Reward design).
  Frozen at M4 in `docs/parameters.md` section 1 (sector protection
  0.25; equal weights failed the degenerate test).
- [x] Evaluation design: round-robin, rating, exploiter test, and
  behavior dashboard contents (training.md section 3).
  Focal paired-seed evaluation plus fixed-policy rollouts implemented
  at M4 (`evaluate.py`, `models/m4_report2.json`); rating and exploiter
  tests remain M5 league work.
- [x] Behavior-cloning and league pipeline details: checkpoint
  handling, registry names/versions, ablation harness inputs
  (training.md sections 1, 4).
  BC and PPO implemented at M4 with checkpoint plus model-card
  save/load and the registered `learned` core; league and ablation
  harness remain M5.
- [x] Inference decision: in-process JAX only vs also ONNX export,
  with a benchmark-before-committing note (questions section 9.4).
  Decided at M6 start (2026-12-28): in-process JAX only for v1;
  ONNX deferred until latency profiling breaks the budget.
- [x] Hard/Expert checkpoint selection criteria after league and
  exploiter tests (questions section 9.5; difficulty in agent.md
  section 5). Criteria set at M5 start (2026-12-28): Hard is the
  highest-Elo league checkpoint passing the exploiter check;
  Expert is Hard plus top sandbox aggressiveness levers. Concrete
  checkpoint names follow the M5 league run.

Exit deliverable: library decision, Nash benchmark design,
evaluation and tournament plan, reward-weight proposal.

Depends on: Person 1 (terms of trade, reward components); Person 3
(difficulty presets, contract tests).

## Person 5 - Presentation and integration

Owns: `docs/components/visuals.md`, `docs/setting1.md`,
`docs/questions.md`, and the new `README.md`.

- [x] Bridge spike: Godot-to-Python protocol and process model for
  observations and player actions; Godot never computes outcomes
  (questions section 8.1). Verdict recorded in visuals.md.
- [x] SVG pipeline spike on the 3 hard cases in visuals.md
  section 7 (concave region, hole/enclave, multi-island): boundary
  source, conversion tooling, hit-testing mechanism, zoom
  crispness check (questions section 8.4).
- [ ] Boundary dataset pick: source, license, simplification
  tolerance, recorded in the provenance log per `data.md`
  (questions section 8.2).
- [x] Label approach spike: world-space counter-scaled vs
  screen-space reprojected, plus the small-region level-of-detail
  rule (questions section 8.3; visuals.md section 5).
- [x] Cinzel font packaging under the binary-file rule in
  `CONTRIBUTING.md`: committed vs fetched at setup vs system
  fallback (questions section 8.5; visuals.md section 8).
  Decided at M6 start (2026-12-28): default-font fallback in v1;
  Cinzel packaging deferred.
- [x] Actor mapping entries for `regions.csv`: which real regions
  map to which engine actors, decided in world config data, not
  scene code (questions section 8.6; actor list in `selected.md`).
  Draft in `godot/maps/regions.csv` (EU27 at the 2023 candidate
  baseline, pending Person 2 pin).
- [x] Spectator mode scope: full league or classical agents only
  (questions section 8.7). Decided at M5 start (2026-12-28):
  classical-only in v1.
- [x] `README.md` draft: what the project is, doc map link to
  `docs/setting1.md`, stack link to `CONTRIBUTING.md`, how to read the
  docs. No restated detail.
- [x] M0 scaffold proposal based on `docs/setting1.md` section 4:
  directory layout, config layout, CI skeleton idea. Proposal
  only in this phase; implementation after the sequence below.
  Implemented slice (2026-12-23): `README.md`,
  `configs/world/mock_world.json`, `src/tradewar/engine/` mock
  engine, `tests/unit/`, `.github/workflows/tests.yml`, `.gitignore`.
  Full M0 exit (data dictionary, config/agent schemas, baseline
  locks) remains tracked in the Person 1 to 4 sections above.
- [ ] Integration pass (after cross-review): move resolved items
  out of `docs/questions.md`, update `docs/setting1.md` links if
  ownership changed, run a DRY/link audit across all docs, and
  tick off tasks in this file.

Exit deliverable: 3 spike verdicts (bridge, SVG, labels), dataset
and font decisions, `README.md` draft, scaffold proposal, updated
`questions.md`.

Depends on: Person 2 (actor list); Person 3 (human-agent handoff).

## Sequence

1. Joint kickoff (Persons 1 and 2): final sector list, and
   stylized-first vs real-data-first. Blocks concordances,
   elasticity granularity, and all schema shapes.
2. Parallel work: Persons 1 to 5 close their sections above in
   their own files. Spikes (Person 4 library, Person 5 bridge,
   SVG, labels) are time-boxed; verdicts only, no production code.
3. Cross-review: each decision reviewed by at least 2 peers.
   Check the known seams: Person 3 personalities vs Person 2
   Layer 1, Person 4 reward/Nash vs Person 1 welfare and terms of
   trade, Person 5 bridge vs Person 3 human-agent spec.
4. Integration (Person 5, with Person 1 for parameters): apply
   agreed values to `docs/parameters.md`, graduate resolved items
   in `docs/questions.md`, DRY/link audit.
5. M0 scaffold: create `README.md` final, `configs/`, schema
   files, and CI skeleton from the `docs/setting1.md` section 4
   layout. Only after steps 1 to 4 exit.
6. Milestones M1 onward follow `docs/setting1.md` section 6; new tasks
   are added to this file by the integrator, with owners.

## Milestone M2 status (2026-12-24)

Implemented: stylized selected-actor engine (8 actors x 5 interim
sectors, tariff actions only) in `src/tradewar/engine/multi_country.py`
with `configs/world/stylized_world.json`; versioned observation/mask/
action contracts, registry, and all 5 classical cores in
`src/tradewar/agents/` with `configs/agents/classical_roster.json`;
headless turn controller and tournament runner in
`src/tradewar/game/controller.py`; Godot bridge switched to the M2
engine (mock engine kept as spike fallback). Decisions taken: stylized
baseline for M2 with real data at M7, ICIO deferred to M7, interim
global elasticity/input-share values until the sector lock.

Exit criterion (setting1.md Roadmap): met by unit tests - varied
classical dynamics headlessly, contract suite passing (latency test
deferred to M3), stylized facts checked in controlled cases
(retaliation lowers both sides, third country gains from diversion,
larger economy hurt less in the symmetric case), and M1 Nash/mock
regressions unchanged.

Deferred past M2, still tracked in `docs/questions.md`: per-sector
elasticity and input-share values at the sector lock, final reward
weights and collapse-threshold tuning (Person 4, M4), hard-vs-advisory
ruling for stylized facts in tournament play, deals/subsidies/disputes/
blocs/shocks actions, JAX vectorized engine (M3), learned agents (M4),
real-data calibration (M7). Next milestone: M3.

## Milestone M3 status (2026-12-25)

Implemented: custom pure-JAX parallel environment in
`src/tradewar/envs/jax_env.py` (fixed-shape state/actions, x64,
`vmap`/`jit` batching over parallel envs), mirroring the M2 engine's
outcome algebra, mask, constraint filter, and meter updates;
`configs/training/jax_env.json`; throughput benchmark
`tradewar.envs.benchmark`. Decisions taken: no JaxMARL and no
PettingZoo library (JAX-native parallel wrapper only), Python >=3.11
with CPU JAX pinned in `uv.lock`, `action_budget` factored action
slots per actor, interim equal-weight reward (final weights M4).

Exit criterion (setting1.md Roadmap): met - equivalence tests against
the M2 oracle pass in `tests/unit/test_jax_env.py` (outcome algebra,
multi-turn steps, mask, determinism, batch invariance), latency
contract deferred from M2 is covered by the measured throughput
smoke test, and the benchmark measured about 200,000 warm
country-steps/sec at 256 envs on the development CPU (floor in
`docs/parameters.md` section 4.2).

Deferred past M3: behavior cloning and PPO self-play (M4), small
league and exploiter checks (M5), deals/subsidies/disputes/blocs/
shocks actions, final reward weights, NN/optimizer library defaults
(with M4), real-data calibration (M7). Next milestone: M4.

## Milestone M4 status (2026-12-25)

Implemented: hand-rolled pure-JAX policy, behavior cloning, and PPO
self-play in `src/tradewar/training/` (`policy.py`, `behavior_cloning.py`,
`ppo.py`, `evaluate.py`, `train_m4.py`), with the learned core registered
behind the M2 contracts in `src/tradewar/agents/learned.py`;
checkpoint plus model-card save/load (schema mismatch fails loudly);
explicit reward weights in the JAX env (default equal, M4 weights in
`configs/training/ppo.json` and `docs/parameters.md` section 1).
Decisions taken: no NN/optimizer library, equal weights replaced by
sector protection 0.25 after the max-tariff degenerate test failed,
independent factored masked slot heads, pure self-play with a dense
finishing phase continued from checkpoint, headless controller use
only (Godot wiring is M6).

Exit criterion (setting1.md Roadmap): met on the development machine -
BC held-out slot match 0.825; PPO self-play episode reward -0.263 to
-0.020 sampled (-0.013 greedy); paired-seed focal evaluation (20 seeds)
beats utility (+0.214), hawk (+1.773), and the mixed roster (+0.221),
is within 0.005 of the passive cores, and beats the classical focal
for every actor against utility; max-tariff baseline -0.526 (no reward
exploit). Contract tests for the learned core pass in
`tests/unit/test_learned_agents.py` and `tests/unit/test_ppo_bc_training.py`.

Deferred past M4: small league, exploiter checks, and Hard/Expert
preset selection (M5), Godot wiring of the learned core and ONNX
decision (M6), deals/subsidies/disputes/blocs/shocks actions, real-data
calibration (M7). Next milestone: M5.

## Milestone M5 status (2026-12-28)

Implemented: small league in `src/tradewar/training/league.py`
(population of classical cores + M4 checkpoints as registry
entries, paired-seed focal matches, Elo round-robin, behavior
dashboard, best-response exploiter check) with report in
`models/m5_league_report.json` (gitignored) and Hard/Expert
presets (`m4_ppo_long2`) in `configs/agents/classical_roster.json`.
Decisions taken at M5 start: deals/subsidies/disputes/blocs/shocks
deferred post-v1 (schema v1 kept), stylized facts hard in
controlled cases (`tests/balance/`) and advisory in full play,
spectator mode classical-only in v1. Method and measured ranking
in `docs/training.md` section 1 (M5 implementation).

Deferred past M5: PPO-trained exploiter against frozen opponents,
ablation harness runs, Godot wiring and ONNX decision (M6),
real-data calibration (M7).

## Milestone M6 status (2026-12-28)

Implemented: learned core wired into the Godot bridge
(`opponent_core`/`learned_checkpoint` payload fields,
`engine/multi_country.py`); in-process JAX only for v1;
templated advisor/news module (`src/tradewar/advisor/`); Godot
decision panel opponent selector + spectator toggle, metrics
panel heat readout and advisor/news labels; scenario presets in
`configs/scenarios/` with engine-side win/lose checks
(`src/tradewar/game/scenarios.py`); game save/load, replay, and
what-if in `src/tradewar/game/controller.py`. Production transport
stays the one-shot file protocol pending latency profiling.
Verified headless: Godot 4.6.3 builds the map; unit tests in
`tests/unit/test_m6_playable.py`.

Deferred past M6: ONNX export, persistent-process transport,
Cinzel packaging (default font in v1), full retrain/fine-tune on
the calibrated baseline (M7 smoke only).

## Milestone M7 status (2026-12-28)

Implemented: Polars dependency; `tools/fetch_data.py` (real WDI
2023 fetched; BACI_HS17_V202601 ZIP 2023 member filtered to
7.8M modeled-actor rows), `tools/validate_baseline.py` (all checks
pass on real data), `tools/build_baseline.py` producing
`configs/world/real_world_2023.json` (WDI GDP/openness, BACI
import shares/export mixes at baseline 2023, EU27 pinned);
HS/ISIC concordance drafts in `data/concordances/`;
`tools/sensitivity_sweep.py` Nash sensitivity over the published
ranges (validation holds except pass-through >= 0.9); provenance
log at `data/processed/provenance_log.csv`. Simplifications are
labelled in `docs/data.md` (M7 pipeline implementation): EU
openness includes intra-EU trade, services is the goods residual,
output shares/lobbying/global elasticities still interim. A
3-iteration PPO fine-tune smoke on the calibrated env runs
(`models/m7_ppo_smoke.npz`, local only).

Deferred past M7: TRAINS per-importer 2023 confirmation (needs
WITS account), per-sector elasticities and imported-input shares
at the sector lock, full retrain on the calibrated baseline
before it replaces the stylized default, computed Layer 1 profiles
replacing interim tiers in `selected.md`.

## Milestone M8 status (2026-12-29, tariff-war-gaps plan)

Implemented: schema v2 in one bump - deals (propose/accept, reciprocal
tier cuts, 8-turn expiry, credibility, broken-deal detection),
exemptions to the preferential floor, disputes (decaying pressure),
subsidies (reserve debits, output boost, expiry), seeded shocks in both
engines (opt-in, on in shipped configs), real reputation reward
(broken deal -0.15, erratic reversal -0.02), per-sector parameter
overrides and optional baseline-tariff/MFN/Pref matrices in the engine
plus optional TRAINS CSV support in `tools/build_baseline.py`,
flag-gated persistent-flows spike (Python only; JAX rejects the flag),
scenario presets and terminal status (approval 0 / sustained collapse /
scenario win-lose) wired through the bridge and Godot, sandbox
personality overrides, extended metrics (trade balance, employment,
price pain) with per-turn metrics history, and advisor/news lines for
jobs, shocks, deals, and disputes. Classical cores gained deal/subsidy/
dispute behavior; BC + PPO + finishing retrained on v2
(`models/v2_ppo_long.npz`, Hard preset; league in
`models/v2_league_report.json` - exploiter check flagged all learned
members brittle, disclosed in the roster note). Tests:
`tests/unit/test_v2_mechanics.py` plus the full unit/balance suites.

Deferred past M8: TRAINS data itself (WITS account + licensing check)
and per-sector parameter values at the sector lock, ICIO coefficients,
blocs, export controls/sanctions (parked, gates D3/D4), persistent
dynamics beyond the Python spike (gate D6), full retrain on the
calibrated real-world baseline before it replaces the stylized default.

## Milestone M9 status (2026-12-30, blocs/calibration/export-controls plan)

Implemented: schema v3 in one bump - blocs (join/leave at capital 15,
rejoin cooldown 4 turns, intra-bloc tariff clamp to the bloc internal
rate, Americas/Pacific seeded eligibility in both world configs),
export controls (exporter-side restriction matrix, tier steps
0.25/0.50/1.00 stacking to embargo, persists until lifted), retaliate
bundle (mirror/sector-matched/broad, one slot, capital per cell) plus a
dispute-to-remedy pathway (aged dispute unlocks a provisional duty at
half capital for 4 turns), and capacity-limited diversion with
one-hop transshipment (water-filling against headroom, deterministic
seizure fraction, unmet demand; opt-in via the config `capacity`
block, legacy proportional allocation otherwise). All mechanics are
mirrored in the JAX env (kind codes 8-15; retaliate splits into three
JAX kinds by mode) with Python/JAX equivalence tests in
`tests/unit/test_v3_mechanics.py`. Classical cores gained bundle/
bloc/export/remedy behaviour; Godot gained a v3 action row; advisor/
news lines cover the new events. Calibration: TRAINS aggregation in
`tools/build_baseline.py` is now trade-weighted by BACI flows (per-row
`weight` column wins), `tools/fetch_data.py` registers manual WITS
exports with provenance, and `real_world_2023.json` carries per-sector
parameters (interim literature-range values). Learned policy retrained
on v3 (`models/v3_bc.npz` BC on 25 episodes, heldout slot-match 0.843;
`models/v3_ppo.npz` after 30 PPO iterations, best-by-eval): paired-seed
eval beats utility (+0.44) and hawk (+1.52); max-tariff degenerate
baseline scores -0.535 in the JAX env (not optimal).

Deferred past M9: TRAINS data itself (still needs WITS account +
licensing check, so the real-world config still starts from zero
tariffs and the stylized config remains the playable default - the D8
switch gate was not met), ICIO coefficients (per-sector input shares
are interim stylized values), sanctions/investment screening (still
parked), persistent flows beyond the Python spike (gate D6, untouched),
league/exploiter rerun on v3 (Hard preset ships with disclosure), and
full BC/PPO budgets (25-episode BC + 30-iteration PPO used; the
100-episode/80-iteration schedule is the follow-up).

## Engine-status test tiers (2027-01-02)

Implemented: hard invariant + config-validation tests
(`tests/unit/test_engine_invariants.py`, `test_engine_validation.py`),
characterization tests pinning the documented limitations KNOWN-1 to
KNOWN-7 (`tests/unit/test_known_limitations.py`), seeded-random property
sweeps (`tests/property/`), and the advisory full-game tier
(`tests/balance/test_stylized_facts_advisory.py`, warns only). Registry,
tier definitions, and removal conditions: `docs/testing.md`. CI now also
runs `tests/property/`. No src changes.

## Engine-status tests round 2 (2027-01-02, expansion)

Implemented: outcome-formula identities (`test_engine_outcome_identities.py`),
legality/mask/observation/lifecycle (`test_engine_legality_lifecycle.py`),
v2/v3 boundary edges (`test_mechanics_edges.py`), validation
characterization (`test_engine_validation_characterization.py`, KNOWN-8 to
KNOWN-12 in `docs/testing.md`), oracle parity + Nash boundary + mock status
+ parameter sync (`test_status_oracles.py`), JAX parity matrix
(`test_jax_parity_matrix.py`), platform completion (agents/controller/
advisor/scenarios/file protocol/tools, `test_platform_completion.py`), and
all-action-kind property games with shocks on. Long sweeps are opt-in via
`RETALIATE_LONG_TESTS=1`; the default run executes everything else.
Verified (system python3): unit 280 OK (1 long skipped), balance 7 OK,
property 9 OK (2 long skipped); long subsets pass when enabled. Five bugs
found by the new tests were fixed with regression tests:
`multi_country.py` (non-dict action crash, reverse-proposal mask, retaliate
bundle slot accounting, retaliate mask legality) and
`tools/build_baseline.py` (TRAINS column key always rejecting valid CSVs).

## Engine-status tests round 3 (2027-01-02, retire / cross-check / ship)

Implemented: KNOWN removals - `validate_config` semantic ranges
enforced at load (KNOWN-8, pins flipped in
`test_engine_validation_characterization.py`), `_normalize_state`
preserves `reputation_current` (KNOWN-9), `docs/parameters.md`
lobbying/history rows corrected (KNOWN-12). Cross-checks:
default-run short multi-seed randomized Python/JAX differential
sequences, generated-shock spell structure in both engines with the
KNOWN-11 divergence classified (per-turn fresh Random over cfg kinds
vs threaded PRNG over fixed kinds; unification deferred), and
two-country oracle over seeded-random tariff pairs
(`test_differential_fuzz.py`). Ship path: all three scenario presets
played to terminal win and lose paths, save/load/continue equals
uninterrupted play (one boundary pinned as KNOWN-13: an expiring
modifier is dropped on load recompute), replay/file round-trip at
full length (`test_fullgame_persistence.py`), and multi-seed advisory
reporting with engagement counts (warns only). Registry in
`docs/testing.md` shrinks from 12 KNOWN rows to 10 (8/9/12 removed,
13 added). Long tests remain opt-in via `RETALIATE_LONG_TESTS=1`.

## Definition of done for this phase

- Every non-parked item in `docs/questions.md` sections 1 to 6,
  8, and 9 is either resolved in its canonical home or explicitly
  deferred to a named milestone in `docs/setting1.md` section 6.
- No numeric value exists outside `docs/parameters.md`; no open
  list exists outside `docs/questions.md`.
- Spike verdicts for library choice, Nash method, Godot bridge,
  SVG pipeline, and labels are recorded in their owning files.
- `README.md` exists and links to the canonical homes instead of
  restating them.

## Risks

- Merge collisions on `parameters.md`, `questions.md`, and
  `setting1.md` if the single-editor rule is ignored.
- Coding before concordances and pass-through/elasticity decisions
  are locked; see Risks in `docs/setting1.md` section 7 and Mechanics
  section 11.
- SVG and label spikes forcing a late design change: `Polygon2D`
  has no built-in hit-testing and a ThorVG texture import is not
  zoom-crisp (visuals.md sections 2, 7).
- Licensing drift: TRAINS coverage is patchy and dispute tariffs
  are missing; re-verify at baseline lock, do not rely only on
  the check recorded in `docs/data.md`.
- Skill mismatch: if nobody on the team is JAX-strong or
  Godot-strong, reassign Persons 3, 4, and 5 before step 2
  rather than mid-flight.
- Scope creep toward the parked items; deferred features stay in
  `docs/setting1.md` section 9 behind new milestones.
