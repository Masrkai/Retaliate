# AI Currency War Simulator: Parallel Blueprint (Setting 2)

Status: parallel design companion to the trade-war blueprint in
`docs/setting1.md`. This file does not replace or fork the canonical homes
listed there. It promotes one parked item - currency and exchange-rate
actions, parked in `docs/setting1.md` (Deferred features) and
`docs/questions.md` (Parked) - into a second playable variant that runs
on the same base engine, agents, Godot presentation layer, and training
stack. Shared mechanics, stack rules, and numeric values stay in their
existing canonical homes per `CONTRIBUTING.md` (Documentation DRY
rule); this file owns only the currency-specific deltas and the
execution plan.

## 1. Concept

In the main game the lever is a tariff matrix and the strategic trap is
mutual retaliation. In this variant the lever is the exchange rate and
the trap is the competitive-devaluation spiral: one country devalues to
gain export competitiveness, partners devalue in reply, relative prices
end where they started, and every side keeps the inflation, imported-input,
and foreign-debt costs of having moved. The human plays a finance
minister / central bank governor against AI-controlled counterparts, one
simultaneous turn (one quarter, value in `docs/parameters.md`) at a time.

No free-text diplomacy, no LLMs, and no forecasting claims - the same
scope rules as `docs/setting1.md` (Scope) apply unchanged.

## 2. What is reused unchanged

| Piece | Reuse |
|---|---|
| Engine/agent separation | Agents see an observation plus legality mask and return an action; the engine never decides (`docs/setting1.md`, System architecture). Classical and learned agents stay interchangeable. |
| Turn lifecycle | Simultaneous actions, 1-turn implementation lag, validate, apply, compute, update meter, fire shocks, log (`docs/setting1.md`, Turn lifecycle). The lag value stays canonical in `docs/parameters.md`. |
| Flow core | Baseline flow matrix `F[i,j,s]`, constant-elasticity volume response, proportional diversion to third suppliers and rest of world, one-step imported-input cost, component-logged welfare with no double counting (`docs/components/game_mechanics.md`, sections 5.2 to 5.8). Only the price-change driver changes (see section 4). |
| Political layer | One approval meter driven by price pain and employment, political capital gating actions, lobbying multipliers per sector (`docs/components/game_mechanics.md`, sections 5.1, 5.6, 5.8). |
| Benchmark method | Dense-grid best responses iterated to a fixed point on the shared engine payoff (`docs/training.md`, Benchmark; solver pattern in `src/tradewar/benchmark/nash.py`). |
| Presentation | Godot 2D map, file-protocol bridge, engine computes all outcomes (`docs/components/visuals.md`). Only panel labels and metrics change (section 7). |
| Training | Behavior cloning then PPO-family self-play in JAX, league and evaluation (`docs/training.md`). No new learner is introduced. |
| Actors, sectors, stack | Selected set in `docs/selected.md`, counts in `docs/parameters.md`, stack mandate in `CONTRIBUTING.md` (Mandatory stack). |

## 3. Currency-specific state (delta)

New per-country variables, alongside the shared country stats in
`docs/components/game_mechanics.md` (World model):

| Variable | Meaning |
|---|---|
| FX index `E[i]` | Value of country `i` currency against a common basket numeraire. One scalar per country keeps bilateral rates consistent by construction (the rate between `i` and `j` is the ratio of their indices); a full bilateral rate matrix is deferred (section 9). |
| Inflation / price level | Domestic price level that absorbs FX pass-through over turns; drives consumer pain and approval. |
| FX reserves stock | Spendable stock for intervention, floored at zero with no borrowing, mirroring the reserves-floor decision in `docs/components/game_mechanics.md` section 5.1. Distinct from fiscal tariff reserves; schemas must name the two stocks separately if both engines are loaded in one build. |
| Foreign-currency debt share | Config-level exposure: the share of domestic debt whose service cost rises when the currency depreciates. Baseline values are Layer 1 data or stylized config until the data pass (section 6). |
| Policy rate stance | Optional v2 variable (section 9); the MVP uses FX moves and intervention only. |

Global state adds the basket definition and any active currency accord
(the deal analogue, section 5).

## 4. Actions and engine steps (delta)

Action vocabulary for this variant, discrete/factored/masked exactly as
in `docs/components/game_mechanics.md` (Action vocabulary):

1. Devalue / appreciate: move `E[i]` by one tier step against the basket.
2. Intervene: buy or sell reserves to move `E[i]` by one tier step; masked when reserves cannot pay (MVP and v1), or partial when reserves run out mid-move (later variant).
3. Propose currency accord: partner freezes its FX index inside a band for a fixed duration; acceptance is the partner agent decision on engine signals (estimated welfare and approval change, proposer credibility), mirroring deal acceptance in section 5.9 there.
4. Do nothing: always legal, including at zero reserves and zero political capital.

Capital controls and policy-rate actions are deliberately not in the
MVP action set; they are sequenced in section 9 so the first playable
slice stays comparable to the M1 engine slice.

Turn resolution replaces only the price driver of the shared flow core:

1. Relative FX change per directed pair comes from the two countries
   FX index changes (own depreciation makes own exports cheaper abroad
   and imports dearer at home; appreciation does the reverse).
2. Price effect: the landed-price change is FX pass-through fraction
   times the relative FX change - the same global-design-parameter
   shape as pass-through in `docs/components/game_mechanics.md`
   section 5.2, with its own value once added to
   `docs/parameters.md` (no value is stated here, per the DRY rule).
3. Volume response: constant elasticity per sector, floored at zero
   volume, using the same form as section 5.3 there.
4. Competitiveness diversion: demand lost by a country whose currency
   appreciated is redirected to domestic production and to third-country
   suppliers in proportion to baseline shares, as in section 5.4 there
   (depreciation runs this in reverse: the depreciator gains share).
5. Input-cost and debt-service terms: imported inputs are charged once
   in the producer term (section 5.5 there); foreign-currency debt
   service is a separate logged term so it cannot be double-counted
   into consumer prices.
6. Inflation update: a fraction of the import-price change feeds the
   domestic price level each turn; the fraction is a new design
   parameter for `docs/parameters.md`.
7. Reserves update: intervention debits/credits the FX reserves stock;
   trade-balance feedback into reserves is deferred (section 9) so the
   MVP stock is driven by player/agent action only.
8. Welfare and approval: consumer purchasing-power loss, producer and
   export-producer gains/losses, input costs, and debt service are
   logged as separate components and summed per the accounting rule in
   section 5.8 there. Approval reuses the price-pain plus employment
   form; price pain here is inflation-weighted. No approval bonus for
   devaluing itself (same no-win-term decision as the main game).

## 5. Reward delta and degenerate-strategy guardrails

Reward components are the five canonical ones in
`docs/components/game_mechanics.md` (Reward design), with currency
readings: welfare (consumer inflation loss, producer/export gains,
minus input and debt-service costs), approval, sector protection,
shared world-trade-collapse penalty, and reputation (broken accords and
erratic FX reversals, tracked as a per-pair credibility stock like
section 5.9 there).

Known degenerate strategy to design against from day one:
devalue every turn. Guardrails, in order of preference:

1. Inflation and debt-service costs enter welfare directly, so repeated
   devaluation pays rising domestic costs.
2. Intervention is masked at zero reserves; appreciation defense fails
   loudly instead of silently.
3. Political-capital cost per FX move (value to `docs/parameters.md`),
   so spamming is priced.
4. Balance-tournament check, same form as the main game degenerate
   tests: always-devalue and never-move must both be non-optimal
   against the classical field before learned training starts.

## 6. Benchmark and validation delta

Two-country, one-sector benchmark first, mirroring M1: grid each
player devaluation/appreciation levels on the shared currency-engine
payoff, iterate best responses to a fixed point, and check by
computation (not by assumption):

1. A unilateral devaluation can pay when export gains outweigh
   inflation, input, and debt-service costs - the terms-of-trade gain
   question of `docs/components/game_mechanics.md` section 5.8, restated
   for FX.
2. Symmetric mutual devaluation leaves bilateral competitiveness
   unchanged while both sides keep the inflation and debt costs, so
   mutual Nash rates should leave both worse off than the no-move
   baseline. This is the validation target; the benchmark run decides
   whether interior Nash rates exist under the chosen parameters or
   corner solutions result, and that outcome is recorded rather than
   tuned away by hand.

Stylized-fact checks here are additive to `docs/training.md`
(Stylized-fact checks) at the C2 gate: depreciation improves the trade
balance only when elasticity is high enough (export gain outweighs the
import-price bill), and higher imported-input share weakens the gain.
Which checks are hard pass/fail is registered in `docs/questions.md`,
the single open-decision tracker; no second list is kept in this file.

## 7. Agents, data, and presentation deltas

Agents: same modular registry and contracts (`docs/components/agent.md`).
First classical cores for this variant: beggar-thy-neighbor (matches or
amplifies partner devaluation), inflation-averse (appreciates/defends
when inflation rises), reserve guardian (never spends below a floor
share), tit-for-tat band keeper, and opportunist (devalues only into
partner appreciation). Personality vectors reuse section 3 of
`docs/parameters.md` plus currency-specific attitudes registered there
at C0.

Data: baseline flows and elasticities reuse the main-game sources.
New needs, canonical once executed in `docs/data.md` (dataset access,
licensing, and provenance live only there; nothing here asserts a
license): effective exchange rates for index construction, inflation
and price levels, reserve stocks, and foreign-currency debt shares.
Until that pass, the C1 engine runs on a synthetic calibration in
config, exactly as the M1 two-country config does.

Presentation: reuse the Godot map and bridge unchanged. Deltas are
labels and panels only: map tint by FX index change, decision panel
with the four actions above, dashboard series for FX index, inflation,
reserves, and world trade volume, and templated advisor sentences
citing exposure shares (for example the partner share of imports whose
prices just moved). Replay/what-if from `docs/components/visuals.md`
works across both variants because it replays recorded actions.

## 8. Execution plan (parallel milestones)

Work proceeds on its own standalone branch and is discussed with at
least 2 peers before code, per `CONTRIBUTING.md`. The main-engine
milestones in `docs/setting1.md` (Roadmap) are not blocked; shared schemas
are touched only at the C3 gate below.

| Step | Deliverable | Exit criterion |
|---|---|---|
| C0 - design closure | This blueprint reviewed; FX open items registered in `docs/questions.md`; FX parameter shapes (pass-through fraction, inflation feed fraction, tier steps, intervention cost) proposed into `docs/parameters.md` by its owner; synthetic two-country calibration config drafted mirroring `configs/world/two_country_one_sector.json` | Shapes decided and recorded in their canonical homes; no numeric value lives in this file. |
| C1 - engine plus benchmark (MVP) | `src/tradewar/engine/currency_two_country.py` following the structure and file protocol of `src/tradewar/engine/two_country.py` (stdlib only, same request types plus the section 4 actions); `src/tradewar/benchmark/currency_nash.py` reusing the grid best-response pattern in `src/tradewar/benchmark/nash.py`; unit tests for mask, reserves floor, zero-volume floor, determinism, and the section 6 checks | Benchmark runs and its validation outcomes are recorded in `docs/training.md`; engine and benchmark share one payoff source. |
| C2 - playable Godot slice | Mock/generalized FX state through the existing bridge (pattern of `src/tradewar/engine/mock_engine.py`): map tint, decision panel, dashboard series, scenario switch selects engine id `currency_two_country_one_sector` vs the main engine | A human can play devalue/intervene/accord turns against a tit-for-tat stand-in in the existing Godot scene shell. |
| C3 - multi-actor classical agents | Generalize the currency engine to the selected actor/sector counts in `docs/parameters.md`; register the section 7 classical cores in the agent registry | Contract tests pass (`docs/components/agent.md`, Contract tests) and a balance tournament shows always-devalue and never-move are non-optimal. Decision gate: extract helpers shared identically with the main engine (volume response, diversion, component logging) into one place; keep FX-specific code separate. |
| C4 - JAX vectorization and learning | JAX environment wrapper and behavior cloning/PPO self-play reusing the main pipeline order (`docs/setting1.md`, Roadmap M3 to M5) | Throughput target in `docs/parameters.md` met for the currency env; learned agents pass the degenerate-strategy audits. |
| C5 - playable build | Scenario presets (competitive-devaluation spiral, one-sided devaluation vs basket, reserve-defense crisis, accord negotiation), spectator mode, save/load and replay via the shared controller | End-to-end play within the latency budgets in `docs/parameters.md`. |
| C6 - data calibration | Real baseline pass per section 7 data needs; sensitivity sweeps published with ranges | Baseline roughly matches observed FX pass-through and flow patterns; simplifications labelled in `docs/data.md`. |

First playable slice, if only one step is funded: C1 plus the C2 mock
slice. That is the currency analogue of the current M0+M1 state - a
headless engine with a Nash oracle, playable on the existing map,
before any multi-actor generalization or learning.

## 9. Deferred within this variant

Bilateral target rates and pegs (basket index only in v1); policy-rate
and capital-control actions; reserve accumulation from trade balance;
carry-trade and hot-flow dynamics; speculative attack events beyond
the shared shock list; graph encoder and opponent models (already
deferred for the main game in `docs/setting1.md`, Deferred features). Each
is added behind its own milestone after C3, one at a time.

## 10. Risks

1. Reward hacking by permanent devaluation - mitigated in section 5;
   treated as a C1/C3 exit test, not tuned after the fact.
2. Parameter uncertainty in FX pass-through and inflation feed -
   published ranges and sweeps before defaults lock, same rule as
   `docs/setting1.md` (Risks).
3. Schema drift between the two variants - mitigated by the C3
   extraction gate and by keeping observation/action contracts shared.
4. Scope creep toward full macroeconomics (monetary policy, fiscal
   policy, banking crises) - the variant stays a re-skin of the trade
   game; anything needing a new state variable beyond section 3 waits
   for a milestone decision.
