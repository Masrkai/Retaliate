# Game mechanics: data-backed design

Status: design reference for the trade-war simulator in `docs/setting1.md`. This
file explains each mechanic, how it is used during play, and which dataset
from `docs/data.md` endorses it. This file is also the canonical home for
the world model, the action vocabulary, and reward design. Values marked
*(design parameter)* are authored choices, not measured facts from a
dataset. Dataset access and licensing live only in `docs/data.md`.

## 1. Scope and rule

This document only uses datasets that can ship for free with redistribution
allowed. Which datasets those are, and which are restricted, is canonical
in `docs/data.md` (Summary and Recommended stack) and is not restated here.

**The rule that governs this file:** a dataset can establish the *baseline
state* and the *exposure structure* of the world - who trades how much with
whom, at what tariff, with what domestic input dependence. It cannot supply
political preferences (approval, hawkishness, lobbying weights, political
capital) or causal behavioural coefficients (price elasticities, pass-through,
subsidy effectiveness). Where a dataset cannot endorse a number, the mechanic
says so and marks the value as a design parameter, per the Layer 1 / Layer 2
split in `docs/selected.md`.

## 2. World model

Core data structures (conceptual shapes; numeric counts are in
`docs/parameters.md`, Simulation parameters):

| Structure | Shape (conceptually) | Meaning |
|---|---|---|
| Tariff matrix | importer x exporter x sector | Current applied tariff rate |
| Trade-flow matrix | importer x exporter x sector | Bilateral trade value |
| Country stats | country x variable | See country variables below |
| Bloc membership | country x bloc | Preferential-tariff groups |
| Global state | few scalars | Commodity price index, world demand index, active shocks |

Country variables (groups; count, units, and scaling are in
`docs/parameters.md` and tracked in `docs/questions.md`):

| Group | Variables | Notes |
|---|---|---|
| Economy | GDP, growth rate, price level, trade openness | Normalized |
| Sectors | Output share and employment share per sector | Drives winners and losers |
| Fiscal | Tariff revenue, reserves | Revenue is a tariff payoff |
| Politics | Approval, sector lobbying pressure, leader hawkishness | Approval is the single political meter |
| Reputation | Deal credibility | Slow-moving; hurt by broken deals |

Economic engine steps, each detailed with its dataset endorsement in
Section 5 (Core turn mechanics):

1. Price effect (5.2): pass-through is a tunable design parameter.
2. Trade response (5.3): import volumes fall in proportion to the price
   rise, scaled by a sector-specific trade elasticity; some demand shifts
   to other suppliers or domestic production.
3. Input-cost effect (5.5): tariffs on intermediate goods raise downstream
   producers' costs; each sector has an imported-input share.
4. Welfare (5.8 and Reward design): consumer purchasing power, producer
   gains/losses by sector, plus tariff revenue.
5. Approval (5.8): consumer price change, employment change weighted by
   lobbying power, optionally nationalism/"win" effects.
6. Retaliation dynamics (5.10): nothing is hard-coded; retaliation emerges
   from agent decisions.
7. Third-country effects (5.4): trade diversion.

Modeling approach: published trade-war studies commonly use computable
general-equilibrium or structural-gravity models, and many solve them *in
changes* relative to a baseline to reduce data needs. The in-game version
is a reduced-form simplification of that idea: start from baseline flows
and tariffs, apply elasticity-driven changes, and keep every formula
inspectable. Do not attempt a full CGE model in version 1.

Shocks are defined in 5.11 (Shocks); frequency values are in
`docs/parameters.md`.

## 3. Action vocabulary (canonical)

Actions are discrete, factored, and masked. Every agent, human included,
uses exactly this vocabulary:

| Action | Parameters | Notes |
|---|---|---|
| Raise tariff | Partner, sector, tier | Tiers like +5, +15, +25 points *(starting point)* |
| Cut tariff | Partner, sector, tier | |
| Retaliate | Partner, sector choice mode (mirror / sector-matched / broad) | Convenience action that bundles tariffs |
| Propose trade deal | Partner, preset terms | Accepted or rejected by the partner agent |
| Grant exemption / waiver | Sector or product group | Costs political capital, eases pain |
| Subsidize sector | Sector, tier | Costs revenue; boosts output; may provoke disputes |
| File trade dispute | Partner | Slow, low-cost pressure; small effect |
| Join / leave bloc | Bloc | Preferential tariffs within bloc |
| Do nothing | None | Always legal |

Rules:

- Action budget per turn: see `docs/parameters.md` (Simulation parameters).
- Legality mask every turn: for example you cannot raise a tariff above a ceiling, cannot cut below zero, cannot retaliate against a partner who did not act, cannot join a bloc you are not eligible for.
- Costs: every action costs political capital and/or revenue, and has reputational side effects.
- Tier-based magnitudes keep the action count small and balance simple.

## 4. Derived baseline objects

Before a turn is played, the downloads are reduced to these objects. These
are the inputs every mechanic below reads.

| Object | Meaning | Source | Derivation |
|---|---|---|---|
| `F[i,j,s]` | Baseline trade value, exporter `j` to importer `i`, sector `s` | BACI | Sum HS6 flows inside each sector via the HS-to-sector concordance |
| `Q[i,j,s]` | Baseline traded quantity, same dimensions | BACI | Sum HS6 quantities alongside values; used for unit-value price proxies |
| `T[i,j,s]` | Baseline applied tariff rate | TRAINS via WITS | Trade-weighted mean of product tariff rates inside each sector, weighted by BACI flows |
| `MFN[i,j,s]` | Most-favoured-nation ceiling | TRAINS via WITS | The MFN column, where available |
| `Pref[i,j,s]` | Applied preferential floor | TRAINS via WITS | The preferential rate, where available |
| `GDP[i]`, `g[i]`, `Open[i]` | Size, growth, openness | WDI | One baseline-year row per actor; EU openness from extra-EU flows per `docs/selected.md` |
| `EmpShare[i,group]` | Coarse employment share, group = agriculture/industry/services | WDI | Baseline-year employment series |
| `O[i,s]` | Sector output share | OECD ICIO | Industry value added mapped to sectors via an ISIC-to-sector concordance |
| `D[i,k,j,s]` | Imported-input content: how much industry `k` in `i` buys from sector `s` in `j` | OECD ICIO | Inter-country input-output coefficients, intermediate-use table |
| `RoW[i,s]`, `RoW[j,s]` | Rest-of-world supply and demand | BACI | All non-selected partners aggregated (see 5.4) |

Notes on derivation:

- All codes must be verified against each download's own country list before
  filtering. The warning and the code systems are canonical in
  `docs/selected.md` (note at the top). Record the mapping actually used in
  the provenance log (`docs/data.md`, Provenance log).
- The HS-to-sector and ISIC-to-sector concordances are authored artifacts and
  must be pinned and versioned, not assumed. They are a prerequisite, since
  BACI and TRAINS carry goods only and ICIO carries industries only.
- Baseline year candidate and the pending availability check are recorded
  in `docs/selected.md` and tracked in `docs/questions.md`; not restated
  here.

## 5. Core turn mechanics

All actors act simultaneously, and tariff changes apply from the following
turn. Timing and action-budget values are in `docs/parameters.md`
(Simulation parameters). The engine resolves a turn in this order.

### 5.1 Action application and legality

How used: each actor submits a structured action from the canonical
vocabulary in Section 3 (Action vocabulary). The engine masks illegal
moves (ceiling, floor, eligibility, action budget) and charges political
capital and/or revenue.

Dataset endorsement:

- Tariff ceiling and floor can be anchored to observed rates: `MFN` and
  `Pref` bound the plausible corridor for a sector, instead of a single
  invented ceiling. The configurable absolute ceiling in
  `docs/parameters.md` (Simulation parameters) still applies as a hard
  safety cap.
- Action costs, cooldowns and political capital have **no dataset source**;
  they are design parameters in `docs/questions.md` Section 2.5.

Decision (v1), Person 1:

- Implementation lag is uniform for all sectors: changes chosen this turn
  apply next turn (value in `docs/parameters.md`, Simulation parameters).
  Per-sector lag is deferred until the sector list is locked and is not
  needed to make the game playable.
- Political capital is a per-country stock with a cap and per-turn
  regeneration (values in `docs/parameters.md`). An action is masked when
  political capital is below its cost; `do nothing` is always legal, even
  at zero capital. Retaliate pays the tariff-action cost per targeted
  cell, so broad retaliation is priced, not free.
- Tariff revenue accrues to a reserves stock. Subsidies debit reserves;
  there is no borrowing in v1 (reserves floor at zero), so revenue-funded
  actions are masked when reserves cannot pay. An exemption's revenue
  cost is the forgone revenue from the lower rate, not a second debit.

### 5.2 Price effect

How used: a tariff change raises the landed price of the imported good. Part
is passed to the importer's buyers and part is absorbed by the exporter.

Dataset endorsement:

- `Q` and `F` from BACI give an implicit unit value (`F / Q`) per importer,
  exporter and sector. Changes in this unit value across years can proxy how
  past price shifts were shared between partners - a *proxy, not a causal
  pass-through estimate*.
- The pass-through fraction itself remains a design parameter
  (`docs/questions.md` Section 1.1). A data-informed variant is dependence-
  based absorption: an exporter whose share of that importer's market is
  large, visible in BACI partner shares, absorbs more of the tariff to protect
  the flow. This makes large markets more leveraged, but it is a stylized
  assumption and must be labelled as such.

Decision (v1), Person 1:

- Pass-through is one global fraction for v1, applied to every
  importer-exporter-sector cell, with the exporter absorbing the
  remainder (value and sweep range in `docs/parameters.md`). One global
  value keeps the price mechanic inspectable and testable; dependence-
  based absorption above is a named later variant, not v1, and must be
  labelled a stylized assumption if adopted.
- Source: design parameter. BACI unit values bound and sanity-check the
  plausible range (proxy only, per Dataset endorsement above); they do
  not identify the v1 value.
- Because the exporter absorbs the remainder, a large importer can gain
  welfare at the partner's expense from a unilateral tariff (terms of
  trade; see the welfare decision in 5.8). Whether it does in a given
  case depends on elasticity (5.3) and imported-input costs (5.5).

### 5.3 Volume and elasticity response

How used: import volumes fall as landed prices rise, scaled by a
sector-specific trade elasticity.

Dataset endorsement:

- The baseline volumes `F` are from BACI. The *elasticity* is not identified
  by a single baseline year; `docs/questions.md` Section 1.2 leaves the source
  open. The defensible v1 choice is literature values per sector, published
  as ranges and swept for sensitivity per `docs/setting1.md` (Risks, parameter
  uncertainty).
- A game-like alternative is a supplier-concentration proxy from BACI: an
  importer with few alternative suppliers is less responsive to price. If
  used, label it a design proxy, not a measured elasticity.

Decision (v1), Person 1:

- Source decision: literature trade elasticities per sector, published as
  ranges and swept (see `docs/parameters.md`, Sensitivity sweeps), not one
  stylized value for all sectors. Until the final sector list is locked
  jointly with Person 2, one interim global starting value applies; it is
  replaced by per-sector literature values at that lock, not tuned by
  hand to make outcomes look right.
- Form: constant-elasticity volume response to the landed-price change
  from 5.2, floored at zero volume so no cell can go negative. The same
  elasticity scales the response in both directions (raise and cut).
- The supplier-concentration proxy above is not v1; it stays a possible
  later variant, labelled as a design proxy if used.

### 5.4 Substitution and trade diversion

How used: demand lost from partner `j` is redirected to domestic production
and to third-country suppliers in the same sector. This is what lets Mexico,
Canada, India or Brazil gain when the US and China fight - see the
stylized-fact checks in `docs/training.md` (Stylized-fact checks).

Dataset endorsement:

- Strongly endorsed by BACI. Third suppliers' baseline shares in `F[i,:,s]`
  give a principled split: a displaced unit goes to each alternative supplier
  roughly in proportion to its existing share.
- The `RoW` aggregate from BACI absorbs or supplies the remainder, so trade
  does not disappear when selected actors fight.
- The domestic-versus-foreign split is a design parameter
  (`docs/questions.md` Section 1.3); BACI cannot observe what did not happen.

Decision (v1), Person 1:

- Two-step split of demand displaced from the targeted partner. First,
  a domestic-diversion share (one global starting value in
  `docs/parameters.md`) goes to domestic production in the same sector.
  The remainder goes to third-country suppliers, including the rest-of-
  world aggregate, in proportion to their baseline shares in `F[i,:,s]`
  excluding the targeted partner.
- Rest of world is a passive aggregate supplier/demand sink in this
  split (its baseline share is in the proportional allocation), not an
  acting country. It gains or loses diverted volume mechanically.
- Per-sector domestic-diversion shares replace the global value only
  after the sector list and baseline lock (Person 2); the proportional
  third-country rule does not change. A neutral third country with a
  positive baseline share therefore gains exports from diversion by
  construction of the allocation, subject to the stylized-fact ruling
  in `docs/training.md` (Stylized-fact checks).

### 5.5 Input-cost propagation

How used: a tariff on an intermediate good raises downstream producers'
costs, so a country can hurt its own producers with its own tariff. This is
the supply-chain mechanic highlighted in Section 2 (World model).

Dataset endorsement:

- Directly endorsed by OECD ICIO. The coefficient `D[i,k,j,s]` says how much
  industry `k` in country `i` buys from sector `s` in origin `j`. A tariff on
  that origin-sector flows into industry `k`'s costs in proportion to its
  input content.
- v1 uses one propagation step (direct inputs) to keep formulas inspectable.
- If ICIO is deferred to the M7 calibration pass, the fallback is a stylized
  imported-input share per sector (range in `docs/parameters.md`,
  Simulation parameters) - but then this mechanic is only approximately
  data-backed. Whether ICIO is in the v1 core is tracked in
  `docs/questions.md`.

Decision (v1), Person 1:

- Form, whichever source Person 2's kickoff recommendation selects: one
  propagation step, labelled below the Dataset endorsement. Downstream
  cost change in industry `k` is its imported-input exposure to the
  tariffed origin-sector times that cell's landed-price change from
  5.2. With ICIO, exposure is the `D[i,k,j,s]` coefficient; without it,
  exposure is the imported-input share parameter for the sector
  (one global starting value until per-sector values are locked).
- The input-cost increase is charged once, inside the producer term of
  welfare (5.8). It is not charged again to consumers, even though part
  may eventually reach prices in reality - v1 has no second-round
  price pass-through from producers to consumers.

### 5.6 Output and employment

How used: export demand changes plus input-cost changes move sector output;
employment moves with each sector's employment exposure, scaled by that
sector's lobbying weight, and feeds the approval meter.

Dataset endorsement:

- Output shares `O[i,s]` from ICIO and coarse employment `EmpShare[i,group]`
  from WDI set the exposure structure. A finer sector employment split must
  combine the two with a documented rule, or be a documented stylized value
  (`docs/selected.md` notes WDI employment is only agriculture/industry/
  services).
- Lobbying weights themselves have no dataset source; they are Layer 2
  authored values in `docs/selected.md` and `docs/questions.md` Section 2.4.

Decision (v1), Person 1:

- Lobbying enters as a multiplier on a sector's employment change when
  that change feeds approval (5.8) and the sector-protection reward
  component. Shape: per-country, per-sector multipliers around a neutral
  middle, mean-normalized within each country so no country is globally
  more lobbyable than another by construction (range and normalization
  in `docs/parameters.md`).
- Final per-actor values are authored with Person 3 from Person 2's
  Layer 1 profiles. Person 1 owns this shape; Person 3 owns the table.

### 5.7 Tariff revenue

How used: tariff revenue accrues each turn as the applicable rate times the
post-change import value, cell by cell, and funds subsidies and exemptions.

Dataset endorsement:

- Fully data-backed: `T` (or the changed rate) multiplied by `F` from BACI,
  summed over partners and sectors. This is arithmetic on observed baseline
  flows, not a behavioural assumption.
- WDI GDP (`GDP[i]`) normalizes revenue into a comparable share of the
  economy.
- Whether revenue has a floor or borrowing limit is a design parameter
  (`docs/questions.md` Section 2.2).

Decision (v1), Person 1: revenue accrues cell by cell as in Dataset
endorsement above, normalized for reporting by GDP. There is no
borrowing in v1: reserves cannot go below their zero floor (5.1), and
revenue funds subsidies and is the budget the floor constrains. No
other revenue use is modelled in v1.

### 5.8 Welfare and approval

How used: the engine reports consumer purchasing-power loss, producer gains
and losses per sector, and tariff revenue as separate components. Approval
moves with consumer price pain (weighted by import penetration) and sector
employment changes (weighted by lobbying power).

Dataset endorsement:

- Import penetration and exposure come from BACI and ICIO/WDI; revenue comes
  from the previous mechanic. The *weights* that combine these into welfare
  and approval, the approval scale and its drift-back rate are design
  parameters in `docs/questions.md` Section 2.1-2.3.
- Keeping the components logged separately is required regardless, to avoid
  double counting and to support reward design (Section 7, Reward design).

Decision (v1), Person 1 - welfare:

- Decomposition: national welfare change is the sum of three separately
  logged terms, each with weight one (accounting identity, not a tuned
  weighting): consumer purchasing-power change, producer
  gains/losses by sector net of imported-input costs (5.5), and tariff
  revenue (5.7). Terms-of-trade gains from exporter absorption (5.2)
  enter only through revenue. There is no separate terms-of-trade term.
- Double-counting rules: revenue is counted once, as the government
  term, and is not also added to the consumer or producer terms that
  financed it; imported-input cost increases are charged only in the
  producer term; approval is a separate political meter below and is
  never added into welfare.
- Consequence for terms of trade (`docs/questions.md` Section 1.5): a
  large importer *can* gain from a unilateral tariff in v1 when
  exporter absorption and revenue outweigh consumer and input-cost
  losses, with the outcome governed by elasticity (5.3) and input
  exposure (5.5). This decides the Nash benchmark shape for Person 4:
  interior optimal/Nash tariffs are computable, and the v1 validation
  target is that mutual Nash tariffs leave both sides worse off than
  no tariffs, even though the unilateral move can pay.

Decision (v1), Person 1 - approval:

- One meter on a bounded scale with a defined starting value and a
  baseline it drifts back toward (values in `docs/parameters.md`).
  Each turn it moves by a weighted sum of: consumer price pain,
  weighted by import penetration; and employment change, weighted by
  sector lobbying multipliers (5.6). Relative weights are starting
  points in `docs/parameters.md`, swept before defaults lock.
- No nationalism/"win" term in v1: a tariff earns no approval by
  existing. Approval only records pain and jobs, and drifts back toward
  baseline by a fixed fraction of the remaining gap each turn (value in
  `docs/parameters.md`). Adding a win term later is a balance variant,
  not a v1 mechanic.

### 5.9 Deals, exemptions and credibility

How used: a trade deal cuts tariffs toward a preset term and is accepted or
rejected by the partner; an exemption moves one partner-sector cell toward a
floor; credibility rises or falls when deals are kept or broken.

Dataset endorsement:

- Preferential headroom observed in TRAINS - `MFN - Pref` by sector - bounds
  the plausible size of a deal cut and sets the exemption floor. A deal
  template can use the median observed preferential margin by sector rather
  than an invented percentage.
- The partner's acceptance threshold and the credibility decay rate have no
  dataset source; they are design parameters in `docs/questions.md` Section
  4.3.

Decision (v1), Person 1:

- Deal terms shape: partner, sector(s), a tariff cut of one tier step
  toward the preferential floor (never through it; headroom per 5.9
  Dataset endorsement, magnitudes supplied by Person 2 at baseline
  lock), and a fixed duration in turns (value in `docs/parameters.md`).
  Acceptance is the partner agent's decision, not an engine formula;
  the engine supplies the signals an agent needs - estimated welfare
  and approval change from the deal and the proposer's credibility
  stock. There is no engine-side acceptance threshold to tune.
- Credibility is a stock per country pair (values in
  `docs/parameters.md`): it rises when a deal reaches its duration
  intact, falls by a larger step when a party raises a covered tariff
  above its deal level while the deal is active (broken deal), and
  otherwise drifts back toward its baseline. Credibility is reported
  in observations and in the reputation reward component (Section 7);
  it never alters tariff arithmetic directly.
- Exemption: moves one partner-sector cell one tier step toward its
  preferential floor, paid for in political capital (5.1); the revenue
  effect is the lower rate itself, with no second debit.
- Subsidy: pays political capital plus a revenue debit scaled to the
  subsidized sector (tier values in `docs/parameters.md`) and boosts
  that sector's output by the tier amount for a fixed number of turns,
  after which the boost ends. Any dispute provoked by a subsidy is
  handled by the dispute action below, not by a separate engine roll.

Implementation (M8, 2026-12-29): deals are reciprocal one-medium-tier
cuts on the agreed sector, proposed turn t and accepted/rejected by the
partner agent at t+1 (proposal lapses after 2 turns); agreed levels,
8-turn expiry, broken-deal detection, and pair credibility (start/kept/
broken/drift) live in engine state. Exemptions queue one medium step
toward the preferential floor. Subsidies debit reserves (zero floor,
masked when unaffordable) and boost producer output while active.
Reputation reward events: broken deal -0.15, erratic reversal -0.02
(values in `docs/parameters.md`).

### 5.10 Retaliation and disputes

How used: retaliation is emergent from agents' choices, not hard-coded. A
dispute is a slow, low-cost pressure action.

Dataset endorsement:

- No dataset supplies a retaliation rule. What data *can* do is make targets
  legible: BACI partner shares show how exposed a partner is to your market,
  and ICIO `D` shows how much you depend on its intermediates. The advisor
  panel can explain these numbers without inventing a rule.
- The dispute's effect size and the chance it provokes a response are design
  parameters (`docs/questions.md` Section 4.4).

Decision (v1), Person 1:

- Retaliation is emergent only: the engine contains no retaliation rule,
  trigger, or scripted response. What stops a spiral in v1 is the
  combination already priced into the mechanics: the hard tariff
  ceiling, per-cell political-capital costs with regeneration (5.1),
  consumer-price and input-cost harm to the retaliator itself (5.5,
  5.8), approval loss (5.8), and the shared world-trade-collapse
  penalty in reward (Section 7). No additional engine guardrail is
  added; if tournaments show spirals still dominate, the fix is
  rebalancing those prices, not a scripted brake.
- Dispute: filing adds a decaying relations-pressure signal on the
  target (value and decay in `docs/parameters.md`), visible in the
  target's observation. It changes no tariff by itself. Whether the
  target concedes (for example by cutting a tariff next turn) is the
  target agent's decision, so dispute response probability is a
  property of the agent population (Person 3 personalities), not an
  engine dice roll. Seeded RNG governs shocks only.

### 5.11 Shocks

How used: seeded shocks - commodity price spike, supply-chain disruption,
currency swing, demand slump - fire at the frequency in
`docs/parameters.md` (Simulation parameters).

Dataset endorsement:

- v1 shocks are stylized, with trigger odds and magnitudes as design
  parameters (`docs/questions.md` Section 5). No dataset in the free stack
  supplies a shock-generating process.
- A later, data-informed option is scaling shock magnitude by the historical
  volatility of trade flows (multi-year BACI) and growth (multi-year WDI).
  This requires downloading several years, not just the baseline year.

Decision (v1), Person 1:

- The v1 shock list is exactly the four stylized shocks in Dataset
  endorsement above (commodity price spike, supply-chain disruption,
  currency swing, demand slump), with fixed trigger, cooldown,
  magnitude, and duration per shock (values in `docs/parameters.md`).
  Shocks are seeded, fire one at a time at the shared frequency already
  in `docs/parameters.md`, and are drawn from the list, not stacked.
- Currency swing is an external shock to the affected country's import
  prices only. It is not a player or agent action in v1 (currency
  actions are deferred in `docs/setting1.md`, Deferred features).
- Historical-volatility scaling is deferred: it needs multi-year data
  (Person 2) and is not required for v1 balance.
- Implementation (M8, 2026-12-29): seeded per-turn draw in both engines
  (Python sequence is turn-derived; the JAX sequence is PRNG-key based -
  same distribution, different draws), one shock at a time with
  cooldown, opt-in via world-config `shocks.enabled` (on in shipped
  configs). Effects enter `compute_outcomes` through the optional
  shock/subsidies/reputation parameters; defaults reproduce v1.

### 5.12 Blocs (M9, schema v3)

A bloc is a config-declared group (`blocs` in the world config: id,
eligible actor ids, internal rate). Membership is per actor (at most
one bloc), stateful in the engine. `join_bloc` / `leave_bloc` cost 15
political capital each (parameters section 1); leaving starts a rejoin
cooldown (parameter) during which joining is masked. Between members
of the same bloc, tariffs clamp to the internal rate (0.0 starting
point, or the `pref_floor` matrix when present) - implemented as an
effective ceiling in the clamp path, so masks, pending raises and
`initial_tariffs` all agree. Joining is unilateral when eligible (the
M9 decision, gate E2 of the M9 plan); the EU actor is pre-aggregated
and is not joinable. Export controls are not softened by bloc
membership.

### 5.13 Export controls (M9, schema v3)

An exporter-side restriction matrix (exporter, importer, sector) in
[0, 1] is the share of that flow that may not ship.
`impose_export_control` steps it by tier (+0.25/+0.50/+1.00, stacking
to the 1.0 embargo cap); `lift_export_control` steps it down.
Restrictions persist until lifted and cost political capital per tier
(tariff tier costs). In outcomes, the cap applies after the elasticity
response: banned volume earns no tariff revenue, the exporter bears
producer loss on the banned share, the importer bears consumer and
input-cost pain on the shortfall, and banned volume joins displaced
demand for diversion. Sanctions and investment screening remain
parked (questions section 7).

### 5.14 Retaliate bundle and remedy pathway (M9, schema v3)

`retaliate` (partner, mode, tier) expands against a partner who raised
tariffs on you last turn: `mirror` repeats the incoming sectors/steps,
`sector_matched` raises one chosen incoming sector, `broad` raises all
sectors. Expansion writes normal pending raises (lag, clamps and
capital per targeted cell apply; one action slot total) and is masked
when the partner did not raise. Separately, an aged dispute unlocks a
remedy: once your dispute against a partner is at least the remedy
delay old with pressure at threshold, `apply_remedy` imposes a
provisional duty at discounted capital that expires after the remedy
duration unless renewed by a fresh dispute. Remedy levels overlay the
base tariff matrix for outcomes and revert on expiry.

### 5.15 Capacity-limited diversion and transshipment (M9, schema v3)

When the world config carries a `capacity` block, diverted demand is
allocated by water-filling against per-recipient headroom (parameter,
times the recipient baseline flow; domestic diversion against domestic
output). Excess cascades to uncapped suppliers by baseline weights;
what nobody can absorb is unmet demand (lost trade, no producer gain).
Unmet demand may then route one hop via a transshipment intermediary
(positive baseline cells on both legs): the origin tariff still
applies, the importer pays a premium (intermediary producer gain), and
a deterministic fraction is seized and lost. Conservation identity per
cell: displaced = placed + transshipped + seized + unmet. Without a
`capacity` block the v2 proportional allocation is reproduced exactly.

## 6. Action-to-mechanic map

For quick reference, which mechanic each action in Section 3 (Action
vocabulary) primarily drives:

| Action | Primary mechanics it triggers | Data that bounds or explains it |
|---|---|---|
| Raise / cut tariff | 5.2 price, 5.3 volume, 5.4 diversion, 5.5 inputs, 5.7 revenue | BACI `F`,`Q`; TRAINS `MFN`,`Pref`; ICIO `D` |
| Retaliate | Same as tariff change, on multiple partner-sector cells | BACI partner shares; ICIO `D` |
| Propose trade deal | 5.9 deals, then 5.2-5.7 downstream | TRAINS `MFN - Pref` headroom |
| Grant exemption | 5.9 floor move, 5.7 revenue cost | TRAINS `Pref` floor, BACI `F` |
| Subsidize sector | 5.6 output, funded by 5.7 revenue; may provoke 5.10 | ICIO `O`; WDI `GDP` for scale |
| File dispute | 5.10 pressure, small effect | None; design parameter, advisor can cite BACI exposure |
| Join / leave bloc | 5.9 preferential tariffs within bloc | TRAINS `Pref` rates for bloc members |
| Do nothing | 5.8 drift, 5.11 shocks | WDI `g` for baseline drift |

## 7. Reward design (canonical)

Reward is the highest-risk design element because agents will exploit
whatever it measures. Component signals come from the mechanics in
Section 5 (output, revenue, welfare/approval); the data establishes these
signals, the weights are design parameters (Section 1 rule).

| Component | Signal |
|---|---|
| Welfare | Consumer purchasing power, producer gains, tariff revenue |
| Approval | Political survivability of the leader |
| Sector protection | Employment change in lobbying-weighted sectors |
| Penalty: world trade collapse | Shared negative reward if global trade volume falls below a threshold |
| Penalty: reputation | Broken deals and erratic tariff reversals |

Guardrails:

- Log reward by component; investigate any agent whose score comes from one component only.
- A very high discount factor is not needed here; episodes are short (length in `docs/parameters.md`).
- Include the shared world-trade penalty so agents do not treat total trade collapse as acceptable.
- Check for degenerate strategies: maximum tariffs on everything, or zero action forever. If either is optimal, the engine's costs or elasticities need rebalancing.
- Evaluate behavior, not just score: average tariff levels, retaliation frequency, deal counts, trade volume over time (evaluation detail in `docs/training.md`).

Decision (v1), Person 1:

- Components are exactly the five in the table above, each logged
  separately and normalized before weighting (welfare relative to GDP,
  approval relative to its scale, and so on per component), so no
  component dominates merely by units. The reputation component is
  driven by broken deals and erratic tariff reversals (5.9 credibility
  events), not by tariff levels.
- The world-trade-collapse penalty is shared by all actors and fires
  when world trade volume falls below a fraction of its baseline
  (threshold and penalty size in `docs/parameters.md`). It is a reward
  penalty only; it is not subtracted from welfare (5.8), so the two
  never double-count the same collapse.
- Final per-component weights are set with Person 4 (`docs/tasks.md`,
  Person 4; `docs/questions.md` Section 6.1). Person 1 owns the
  definitions and normalization here; Person 4 owns the weight proposal
  and the degenerate-strategy tests that validate them.

Open reward items (weights, collapse threshold) are tracked in
`docs/questions.md`.

## 8. How these mechanics are used by the agent layer

The mechanics above are the environment. The agent layer in
`docs/components/agent.md` consumes them as follows:

- Observation: each actor sees its own WDI/derived stats, its row and column
  of the tariff and trade matrices (`T`, `F`), a short history of partner
  actions, the personality vector and global state. All are the derived
  objects in Section 4.
- Reward: components are defined in Section 7 (Reward design) above.
- Learning: the environment is the deterministic engine applying these
  mechanics, so agents are trained by RL on engine rollouts, not on the
  datasets directly (`docs/training.md`).
- Advisor: templated sentences read the same data-backed numbers, for example
  "this partner sends 22 percent of its exports of this sector to you"
  (BACI) or "your producers buy 18 percent of this input from that partner"
  (ICIO).

## 9. Coverage summary

| Mechanic | Data endorsement | Status |
|---|---|---|
| Tariff corridor (ceiling/floor) | TRAINS `MFN`, `Pref` | Data-backed, with absolute hard cap |
| Price effect | BACI unit values, proxy only | Partly data-backed; fraction is a design parameter |
| Volume response | BACI `F`, elasticities external | Baseline data-backed; elasticity external or proxy |
| Substitution / diversion | BACI `F`, `RoW` | Data-backed; domestic split is a design parameter |
| Input-cost propagation | ICIO `D` | Data-backed if ICIO in v1; stylized otherwise |
| Output / employment | ICIO `O`, WDI `EmpShare` | Data-backed coarse; fine split is design |
| Tariff revenue | BACI `F` x tariff rate | Fully data-backed |
| Welfare / approval | BACI, ICIO, WDI exposure; weights external | Partly data-backed; weights are design parameters |
| Deals / exemptions | TRAINS `MFN - Pref` | Headroom data-backed; thresholds are design parameters |
| Retaliation / disputes | Exposure legible via BACI and ICIO; no rule | Emergent / design parameters |
| Shocks | Stylized in v1; multi-year volatility later | Design parameters; optional later data link |

## 10. Open decisions

Remaining open mechanic items (final sector list and concordances, ICIO
in v1 vs stylized imported-input share, per-sector values that depend on
them, and calibrated deal magnitudes from TRAINS headroom) are tracked
only in `docs/questions.md`, the single open-decision tracker. The v1
shape decisions in sections 5 and 7 above close the pass-through,
elasticity-source, substitution/diversion, rest-of-world, welfare,
approval, retaliation, dispute, and shock-scaling questions as design
choices; their sector-indexed values land at the Persons 1-2 kickoff.
Do not keep a second open list here.

## 11. Risks

- Classification mismatch between HS products (BACI, TRAINS) and ICIO
  industries can misalign sectors; concordances must be reviewed, not assumed.
- EU aggregation differs across sources; extra-EU openness and intra-EU flows
  must be handled per `docs/selected.md`.
- Known dataset limitations (including TRAINS coverage gaps) are canonical
  in `docs/data.md`; scenario overlays for understated contested rates must
  be labelled as assumptions.
- ICIO tables lag in years and may use different country codes; verify the
  year and codes against the download.
- Any "design parameter" promoted to a published default should first get a
  sensitivity sweep, per the parameter-uncertainty risk in `docs/setting1.md`
  (Risks).
