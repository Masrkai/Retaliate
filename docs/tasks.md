# Tasks: M0 design closure and scaffolding

Status: task tracker for closing the pre-implementation decisions and
starting milestone M0 (`docs/idea.md`, Roadmap). This file tracks who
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
  - `docs/questions.md` and `docs/idea.md`: Person 5 (integrator)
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
| Person 5 | Presentation and integration | `docs/components/visuals.md`, `docs/idea.md`, `docs/questions.md`, `README.md` (new) | `docs/p5-visuals` |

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
| 6 | Process gates: cross-review by at least 2 peers, integration pass, single-editor rule (`docs/parameters.md`: Person 1; `docs/questions.md` and `docs/idea.md`: Person 5) | Mergeable docs; M0 scaffold only after steps 1 to 4 in Sequence below exit | All; integration by Person 5 with Person 1 |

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
- [ ] Pin the EU membership list at the baseline year for world
  config (`selected.md`, EU handling rule).
- [ ] Normalization: unit, range, and scaling constant per country
  variable for the data dictionary (questions section 3.3).
- [ ] Country-size encoding so the size stylized-fact check can
  pass (questions section 3.4; checks in `docs/training.md`).
- [ ] Recommendation: ICIO in the v1 core vs deferred to M7 with a
  stylized imported-input share (questions section 3.2; Mechanics 5.5).
- [ ] Recommendation: stylized numbers for v1 with real data at M7,
  vs real baseline data for v1 (questions section 3.2).
- [ ] Provenance-log template (field list already canonical in
  `data.md`, Preprocessing and provenance) and credits/attribution
  draft (BACI/CEPII, World Bank WDI and WITS/TRAINS, OECD).
- [ ] Layer 1 per-actor profiles input for Person 3: GDP, openness,
  bilateral dependence, sector composition, imported-input shares
  (`selected.md`, From data to behaviour sketches).

Exit deliverable: baseline-lock proposal, concordance drafts, EU
list, normalization table, provenance template.

Depends on: Person 1 for sector granularity and elasticity shape.

## Person 3 - Agents

Owns: `docs/components/agent.md`.

- [ ] Machine-readable drafts of the observation, mask, and action
  schemas (contracts canonical in agent.md section 7.3): fields,
  shapes, padding to maximum counts, normalization constants by
  reference to Person 2, schema versions.
- [ ] Specs for the 5 classical decision cores (tit-for-tat, hawk,
  dove, utility, opportunist; taxonomy in agent.md section 4.1):
  inputs, personality-vector use, outputs per core.
- [ ] Layer 2 personality and lobbying values per actor, informed
  by Person 2 Layer 1 profiles (questions section 9.6;
  `selected.md`, Layer 2). Vector definition stays in
  `docs/parameters.md` via Person 1.
- [ ] Difficulty presets mapped to the levers in agent.md
  section 5.1, without changing any schema.
- [ ] Contract-test list turned into test specifications from the
  table in agent.md section 7.6 (mask respect, determinism, batch
  invariance, shape/schema, swap, latency, no-leak, constraint),
  ready for the `tests/` layout in `docs/idea.md` section 4.
- [ ] Registry and config composition example: one scenario with
  per-country composition entries, policy groups, and a model-card
  example (agent.md sections 7.3, 7.4).
- [ ] Human-agent handoff spec for Person 5: what Godot sends and
  receives per turn (questions section 8.1).

Exit deliverable: schema drafts, 5 classical specs, personality
table draft, contract-test specifications, composition example.

Depends on: Person 2 (Layer 1, normalization); Person 1 (lobbying
and reward shapes).

## Person 4 - Training and evaluation

Owns: `docs/training.md`. Numeric learning values go through
Person 1 into `docs/parameters.md`.

- [ ] Library spike and decision: custom pure-JAX PPO loop vs
  JaxMARL, PettingZoo interop vs JAX-native wrapper only, NN and
  optimizer library defaults, supported Python version pin
  (questions sections 9.1 to 9.3; training.md section 5).
- [ ] Nash/optimal-tariff benchmark design for the 2-country,
  1-sector case: computation method and pass tolerance
  (questions section 6.3; needs Person 1 section 1.5 decision).
- [ ] Stylized-fact checks: which are hard pass/fail vs advisory
  (questions section 6.4; canonical list in training.md 3.1).
- [ ] Degenerate-strategy tests: prove max-tariffs-everywhere and
  do-nothing-forever are not optimal (questions section 6.2).
- [ ] Reward weights proposal per component, with the
  world-trade-collapse threshold and penalty size (questions
  section 6.1; components in Mechanics Reward design).
- [ ] Evaluation design: round-robin, rating, exploiter test, and
  behavior dashboard contents (training.md section 3).
- [ ] Behavior-cloning and league pipeline details: checkpoint
  handling, registry names/versions, ablation harness inputs
  (training.md sections 1, 4).
- [ ] Inference decision: in-process JAX only vs also ONNX export,
  with a benchmark-before-committing note (questions section 9.4).
- [ ] Hard/Expert checkpoint selection criteria after league and
  exploiter tests (questions section 9.5; difficulty in agent.md
  section 5).

Exit deliverable: library decision, Nash benchmark design,
evaluation and tournament plan, reward-weight proposal.

Depends on: Person 1 (terms of trade, reward components); Person 3
(difficulty presets, contract tests).

## Person 5 - Presentation and integration

Owns: `docs/components/visuals.md`, `docs/idea.md`,
`docs/questions.md`, and the new `README.md`.

- [ ] Bridge spike: Godot-to-Python protocol and process model for
  observations and player actions; Godot never computes outcomes
  (questions section 8.1). Verdict recorded in visuals.md.
- [ ] SVG pipeline spike on the 3 hard cases in visuals.md
  section 7 (concave region, hole/enclave, multi-island): boundary
  source, conversion tooling, hit-testing mechanism, zoom
  crispness check (questions section 8.4).
- [ ] Boundary dataset pick: source, license, simplification
  tolerance, recorded in the provenance log per `data.md`
  (questions section 8.2).
- [ ] Label approach spike: world-space counter-scaled vs
  screen-space reprojected, plus the small-region level-of-detail
  rule (questions section 8.3; visuals.md section 5).
- [ ] Cinzel font packaging under the binary-file rule in
  `CONTRIBUTING.md`: committed vs fetched at setup vs system
  fallback (questions section 8.5; visuals.md section 8).
- [ ] Actor mapping entries for `regions.csv`: which real regions
  map to which engine actors, decided in world config data, not
  scene code (questions section 8.6; actor list in `selected.md`).
- [ ] Spectator mode scope: full league or classical agents only
  (questions section 8.7).
- [ ] `README.md` draft: what the project is, doc map link to
  `docs/idea.md`, stack link to `CONTRIBUTING.md`, how to read the
  docs. No restated detail.
- [ ] M0 scaffold proposal based on `docs/idea.md` section 4:
  directory layout, config layout, CI skeleton idea. Proposal
  only in this phase; implementation after the sequence below.
- [ ] Integration pass (after cross-review): move resolved items
  out of `docs/questions.md`, update `docs/idea.md` links if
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
   files, and CI skeleton from the `docs/idea.md` section 4
   layout. Only after steps 1 to 4 exit.
6. Milestones M1 onward follow `docs/idea.md` section 6; new tasks
   are added to this file by the integrator, with owners.

## Definition of done for this phase

- Every non-parked item in `docs/questions.md` sections 1 to 6,
  8, and 9 is either resolved in its canonical home or explicitly
  deferred to a named milestone in `docs/idea.md` section 6.
- No numeric value exists outside `docs/parameters.md`; no open
  list exists outside `docs/questions.md`.
- Spike verdicts for library choice, Nash method, Godot bridge,
  SVG pipeline, and labels are recorded in their owning files.
- `README.md` exists and links to the canonical homes instead of
  restating them.

## Risks

- Merge collisions on `parameters.md`, `questions.md`, and
  `idea.md` if the single-editor rule is ignored.
- Coding before concordances and pass-through/elasticity decisions
  are locked; see Risks in `docs/idea.md` section 7 and Mechanics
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
  `docs/idea.md` section 9 behind new milestones.
