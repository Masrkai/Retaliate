# Open questions (single tracker)

This is the only open-decision tracker in the docs. Other files link
here instead of keeping their own "still open" lists. Each item states
only the unresolved sub-question and references the file that answers
the rest; copied premises and numeric ranges are not restated here
(ranges: `docs/parameters.md`).

Already answered elsewhere - do not re-ask here:

- Actor list, EU-as-one-actor rule, baseline-year candidate:
  `docs/selected.md`
- Dataset needs, access, licensing, recommended stack, preprocessing,
  provenance: `docs/data.md`
- All numeric parameters and performance targets: `docs/parameters.md`
- World model, action vocabulary, reward definitions, mechanics and
  their dataset endorsement: `docs/components/game_mechanics.md`
- Agent anatomy, contracts, difficulty levels, contract tests:
  `docs/components/agent.md`
- Training pipeline, Nash benchmark, evaluation, stylized-fact list:
  `docs/training.md`
- Screens, modes, map and visual rules: `docs/components/visuals.md`
- Mandatory stack (JAX/Polars): `CONTRIBUTING.md`

## 1. Core trade response (see `docs/components/game_mechanics.md` World model and Price/Volume/Input-cost mechanics; ranges in `docs/parameters.md`)

1. Pass-through: one global value or one per sector, and from what source?
2. Elasticity: literature value per sector, or a single stylized value for v1?
3. Substitution and diversion: what share of displaced demand switches to
   domestic production vs each third country, and is the split tailored
   per sector/country?
4. Imported inputs: calibrated from input-output data (source decision in
   `docs/data.md`), or stylized for v1? How much does a tariff on
   intermediate goods raise downstream producers' costs?
5. Terms of trade / optimal tariff: can a large importer gain welfare at
   the partner's expense by raising tariffs, or should tariffs always lose
   for the imposing country in v1? This decides the Nash benchmark in
   `docs/training.md`.

## 2. Welfare, revenue and approval (see `docs/components/game_mechanics.md` Welfare and approval, Tariff revenue, Reward design)

1. Welfare: exact decomposition and weights, and what double counting must
   be avoided between consumer, producer, and revenue terms?
2. Revenue and reserves: what does tariff revenue fund, and is there a
   reserves floor or borrowing limit that constrains actions?
3. Approval: scale, starting value, weights for price change, employment
   change weighted by lobbying power, and any nationalism/"win" effect?
   How fast does approval drift back toward a baseline each turn?
4. Lobbying: which sectors carry high lobbying weight in which countries,
   and what are the weights? (Lobbying replaces unrest/regime modeling per
   `docs/setting1.md` Scope.)
5. Political capital: cost per action type and tier, regeneration per
   turn, and which actions are blocked when political capital or revenue
   is low?

## 3. Countries, sectors and baseline data (see `docs/selected.md`, `docs/data.md`, `docs/parameters.md`)

1. Resolved: country/bloc list and EU-as-one-actor (`docs/selected.md`).
   Open: final sector list, and the concordances from product-level
   trade/tariff data and from industries to those sectors
   (`docs/data.md`, Preprocessing; `docs/components/game_mechanics.md`,
   Derived baseline objects).
2. Baseline: source stack resolved in `docs/data.md` (Recommended stack).
   Open: lock the baseline year after the TRAINS availability check for
   all selected actors (`docs/selected.md`); real data for v1 vs stylized
   numbers with real data at milestone M7 (`docs/setting1.md`, Roadmap); ICIO
   in the v1 core vs deferred to M7 with a stylized imported-input share.
3. Normalization: exact unit, range, and scaling constant per country
   variable for the data dictionary (variable groups in
   `docs/components/game_mechanics.md`, World model).
4. Country size: how is size asymmetry encoded (market size, openness,
   dependence on one partner) so the stylized-fact check in
   `docs/training.md` (Stylized-fact checks) can pass?

## 4. Dynamics: retaliation, deals, blocs, subsidies (see `docs/components/game_mechanics.md` Core turn mechanics; `docs/setting1.md` System architecture)

1. Timing: is the implementation lag (value in `docs/parameters.md`)
   enough for all sectors, or do some sectors need a longer lag before
   volumes respond?
2. Retaliation: confirm emergent from agent choices only, nothing
   hard-coded. What stops an infinite spiral besides the tariff ceiling
   and per-action costs?
3. Deals and blocs: tariff cut size per sector/partner, partner utility
   threshold for acceptance, deal duration, and how deal credibility is
   updated and decayed when a deal is broken?
4. Subsidies, disputes and exemptions: effect size per tier on sector
   output, approval, and partner relations; revenue/political-capital
   cost; probability that a subsidy provokes a dispute?
5. Third-country gain: must the engine guarantee a neutral third country
   can gain exports from trade diversion, and is that a pass/fail test
   (see `docs/training.md`, Stylized-fact checks) or an emergent outcome?
6. Rest of world: passive aggregate actor, or a diversion percentage sink?
   (Aggregate object defined in `docs/components/game_mechanics.md`,
   Derived baseline objects.)

## 5. Shocks (see `docs/components/game_mechanics.md` Shocks; frequency in `docs/parameters.md`)

1. Which exact shocks for v1: trigger probability, cooldown, magnitude,
   duration, and state-dependent trigger conditions? Fixed stylized
   values vs historical-volatility scaling?
2. Currency swing: confirm it is only an external shock to import prices,
   not a player action (currency actions deferred in `docs/setting1.md`,
   Deferred features), and define its effect size.

## 6. Reward, balance and validation (see `docs/components/game_mechanics.md` Reward design; `docs/training.md` Evaluation; `docs/setting1.md` Risks)

1. Resolved at M4 (2026-12-25): reward weights welfare 1.0, approval 1.0,
   sector protection 0.25, world-trade collapse 1.0, reputation 1.0
   (values canonical in `docs/parameters.md` section 1; components in
   `docs/components/game_mechanics.md`, Reward design). Equal weights
   failed the degenerate test below, so sector protection was
   downweighted for double-counting the employment signal.
2. Resolved at M4 (2026-12-25): degenerate baselines implemented in
   `src/tradewar/training/evaluate.py` (max-tariff greedy and
   do-nothing rollouts plus head-to-head focal evaluation). Under the
   frozen weights, max-tariffs-everywhere scores -0.526 episode reward
   per actor (not optimal), and do-nothing remains near-optimal in
   free-trade self-play, which the learned policy matches within 0.013
   greedy while beating active classical cores.
3. Benchmark: how are Nash/optimal tariffs computed in the two-country,
   one-sector case (`docs/training.md`, Benchmark agents), and within what
   tolerance must engine and learned agents match?
4. Stylized facts: canonical list in `docs/training.md` (Stylized-fact
   checks). Which are hard pass/fail requirements, which advisory?
5. Sensitivity: which parameters (elasticity, pass-through, imported-input
   share, approval weights - ranges in `docs/parameters.md`) get published
   ranges and sweeps before defaults are locked?

## 7. Parked - explicitly out of scope for v1 (see `docs/setting1.md` Scope and Deferred features)

Do not design these now; revisit only behind a new milestone.

1. Corruption: not modeled in v1; approval, lobbying pressure, and deal
   credibility are the political proxies (definitions in
   `docs/components/game_mechanics.md`). If added later: would it leak
   tariff revenue, skew sector protection, or lower welfare, by how much,
   and would partners react differently?
2. Foreign (military/coercive) power vs economic power: military leverage
   excluded in v1. Is in-model economic leverage (market size times
   dependence per sector) sufficient for v1, with sanctions/export
   controls deferred?
3. Sanctions, export controls, investment screening, exchange-rate
   actions: deferred. Confirm none are needed to make the tariff game
   playable.

## 8. Presentation and tooling (see `docs/components/visuals.md`, `docs/components/agent.md`)

1. Godot-to-Python bridge: protocol and process model for observations
   and player actions (engine/Godot separation in `docs/setting1.md`,
   System architecture). Godot never computes trade outcomes.
2. Boundary dataset for the world map: resolved - Natural
   Earth Admin-0 Countries, public domain (canonical record in
   `docs/data.md`, Natural Earth; pipeline in
   `docs/components/visuals.md`, SVG pipeline). Remaining as
   spike validation only: final scale/simplification tolerance
   (1:50m *starting point*) and the pinned version/download
   date for the provenance log.
3. Label approach: world-space counter-scaled vs screen-space
   reprojected (options in `docs/components/visuals.md`, Labels and
   camera), plus the small-region level-of-detail rule.
4. SVG conversion tooling and hit-testing mechanism, per the spike in
   `docs/components/visuals.md` (SVG pipeline).
5. Font packaging under the binary-file rule (`CONTRIBUTING.md`):
   committed file vs fetched at setup vs system fallback.
6. Actor mapping entries: which real-world regions map to which engine
   actors (actor list in `docs/selected.md`), decided in world config,
   not in visuals code.
7. Spectator mode scope: full league or classical agents only
   (modes in `docs/components/visuals.md`, Screens and modes).

## 9. Library choices under the mandatory stack (see `CONTRIBUTING.md`; `docs/training.md` Training libraries and tooling)

1. Resolved at M3 (2026-12-25): small custom pure-JAX environment and
   (at M4) custom PPO loop; JaxMARL not adopted (`docs/training.md`,
   Training pipeline, M3 implementation).
2. Resolved at M3: JAX-native parallel wrapper only; PettingZoo is a
   conventions reference, not a dependency.
3. Resolved at M3: Python >=3.11 (JAX requirement; developed on 3.13),
   CPU JAX pinned via `uv.lock`. Resolved at M4: no neural-network or
   optimizer library - the policy MLP and Adam are hand-rolled pure JAX
   in `src/tradewar/training/policy.py`.
4. Default inference: in-process JAX only, or also ship an ONNX export
   (options in `docs/components/agent.md`, Inference-time optimization)?
5. Which learned checkpoint ships as the Hard/Expert difficulty preset
   (`docs/components/agent.md`, Difficulty), after league and exploiter
   tests in `docs/training.md`?
6. Final personality values and lobbying weights per actor, setting the
   default difficulty sliders (Layer 2 in `docs/selected.md`; vector in
   `docs/parameters.md`).
