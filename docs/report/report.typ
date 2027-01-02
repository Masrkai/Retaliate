// retaliate - game and mechanics report
// Canonical detail lives in docs/components/game_mechanics.md (mechanics),
// docs/parameters.md (all numeric values), docs/selected.md (actors),
// docs/components/agent.md (agents) and docs/setting1.md / setting2.md.
// This report summarises those files for a standalone reader; where a value
// is quoted it is a starting point in docs/parameters.md, not a locked fact.

#set page(paper: "a4", margin: (x: 2.2cm, y: 2.4cm),
  footer: context align(center)[#counter(page).display()]
)
#set text(font: ("DejaVu Serif", "Liberation Serif"), size: 11pt, lang: "en")
#set par(justify: true, leading: 0.65em, spacing: 0.75em)
#set heading(numbering: "1.")
#show heading.where(level: 1): text.with(size: 15pt, weight: "bold")
#show heading.where(level: 2): text.with(size: 12.5pt, weight: "bold")
#show heading.where(level: 3): text.with(size: 11.5pt, weight: "bold")

#align(center)[
  #text(size: 22pt, weight: "bold")[Retaliate: Pick a Fight. Watch the World Answer.]
  #v(0.4em)
  #text(size: 13pt)[The game and its mechanics]
  #v(0.8em)
  #text(size: 11pt)[A playable multi-agent economic game of trade wars, retaliation, and escalation]
  #v(0.3em)
  #text(size: 10pt)[Explains the implemented Setting 1 (tariff war). Setting 2 (currency war) is summarised as an outlook section.]
]

#v(1em)
#block(fill: luma(245), inset: 12pt, radius: 4pt)[
  *Abstract.* `retaliate` puts one human leader in charge of one of eight
  countries or blocs. Each turn - one quarter - the player picks a partner, a
  sector, and a trade move, while every other leader moves at the same time.
  There is no chat and no free-text diplomacy: a tariff hike, a subsidy, a
  deal proposal, or an export control is itself the message. A transparent,
  elasticity-based engine then recomputes prices, trade volumes, jobs,
  tariff revenue, welfare, and political approval. The design trap is built
  in: a tariff can pay for the country that raises it alone, because foreign
  exporters absorb part of the cost, yet when every country answers in kind
  the same spiral leaves all sides worse off. Third countries that did not
  fight can gain from diverted trade. This report explains the actors, the
  turn, every action, the exact order in which the engine resolves a turn,
  how retaliation emerges without being scripted, who the AI opponents are,
  and where the numbers come from. It is a game and exploration tool, not a
  forecasting model.
]

#outline(title: [Contents], depth: 2)

#block(above: 1.2em, below: 0.6em)[#text(size: 15pt, weight: "bold")[Key terms and notation]]

The table below defines the vocabulary used in the rest of the report.
Notation such as `T[i,j,s]` follows `docs/components/game_mechanics.md`
(World model and Derived baseline objects): `i` is the importer, `j` the
exporter, and `s` the sector. Numeric values are not defined here - they
live only in `docs/parameters.md`.

#table(
  columns: (1.55fr, 3.45fr),
  align: (left, left),
  table.header([Term], [Meaning]),
  [Actor], [One of the eight playable countries or blocs. You control one; the other seven are AI leaders.],
  [Sector], [A broad group of traded goods (for example agriculture, energy, electronics). All trade matrices are split by sector.],
  [Turn / episode], [One simultaneous round of play (one quarter in game time). An episode is a whole game of roughly 20 to 40 turns.],
  [Baseline], [The starting trade flows, tariff rates, and country stats before any move is played, from the stylized world or the real-data 2023 world.],
  [`T[i,j,s]` (tariff matrix)], [The tariff rate importer `i` charges exporter `j` in sector `s`.],
  [`F[i,j,s]` (flow matrix)], [The value of trade from exporter `j` to importer `i` in sector `s`. It shows who depends on whom, and how much.],
  [Tariff tier], [One of three move sizes (low, medium, high) for raising, cutting, subsidizing, or restricting a cell.],
  [Ceiling and floor], [The highest and lowest legal tariff for a cell. The corridor is bounded by observed MFN (most-favoured-nation) rates above and preferential rates below, plus a hard safety cap.],
  [Pending change / lag], [A tariff change chosen this turn. It is queued and takes effect next turn, so nobody can react to a same-turn move.],
  [Legality mask], [The set of moves currently allowed for a leader. Illegal moves (over a ceiling, below a floor, unaffordable, or ineligible) are masked out before they can be submitted.],
  [Political capital], [A per-country stock that pays for actions. It regenerates each turn; broad moves cost more because they are charged per targeted cell.],
  [Reserves], [A country's money stock, fed by tariff revenue and spent on subsidies. In version 1 reserves cannot go below zero (no borrowing).],
  [Landed price], [What a buyer actually pays for an imported good after the tariff is applied.],
  [Pass-through], [The share of a tariff change that shows up in the landed price paid by the importer. The exporter absorbs the remainder by accepting a lower net price.],
  [Elasticity], [How strongly trade volume responds to a price change. A higher sector elasticity means volumes fall further when prices rise.],
  [Diversion (substitution)], [When demand lost from one supplier shifts elsewhere: partly to domestic production, partly to third-country suppliers in proportion to their baseline shares.],
  [Third country / bystander], [An actor that did not start a fight but gains or loses diverted trade because two others are fighting.],
  [Rest of world], [A passive aggregate standing in for all non-selected partners. It never acts, but it can supply or absorb diverted demand.],
  [Imported-input share], [How much a sector's producers depend on imported intermediates. A tariff on those inputs raises their costs - a country can hurt itself with its own tariff.],
  [Input-cost propagation], [That self-harm mechanism: exposure to a tariffed origin-sector times its landed-price change becomes a downstream cost increase (one step only).],
  [Lobbying multiplier], [A per-country, per-sector weight that amplifies how much a sector's job changes matter for approval. It is an authored design value, not data.],
  [Tariff revenue], [Money collected by a government: the tariff rate times the post-change import value, summed over cells.],
  [Terms of trade], [The gain an importer gets when foreign exporters absorb part of its tariff instead of passing it all on. In this game it arrives only through revenue.],
  [Welfare], [The economic score of a move: consumer purchasing power, plus producer gains/losses net of input costs, plus tariff revenue. Each part is logged separately so nothing is double-counted.],
  [Consumer purchasing power], [How much households can buy; it falls as import prices rise. One of the three welfare terms.],
  [Producer gains/losses], [How much domestic firms gain from protection or lose from higher input costs and lost exports, by sector. The second welfare term.],
  [Approval], [The single political meter (0 to 100). It responds to price pain and lobbying-weighted job changes, then drifts back toward its baseline. It is survivability, not welfare, and never counts inside welfare.],
  [Credibility], [A per-pair reputation stock for deals between two actors. Keeping a deal raises it; breaking one lowers it by more. It guides agents' choices but never changes tariff arithmetic.],
  [Bloc], [A config-declared group whose members charge each other an internal (usually preferential) tariff rate instead of the normal matrix rates.],
  [Deal], [A proposed reciprocal tariff cut on an agreed sector for a fixed number of turns. The partner agent, not the engine, decides whether to accept.],
  [Exemption], [A one-step easing of a single partner-sector tariff toward its preferential floor, paid for in political capital.],
  [Subsidy], [A paid boost to one domestic sector's output for a fixed number of turns, funded from reserves.],
  [Dispute pressure], [A decaying signal filed against a partner. It changes no tariff by itself; the target decides whether to concede. An aged dispute can unlock a remedy duty.],
  [Remedy], [A provisional duty imposed after a qualifying dispute, at discounted cost, expiring unless renewed by a fresh dispute.],
  [Export control], [An exporter-side restriction: a share of a flow may not ship at all (up to a full embargo), until lifted. Unlike a tariff it collects no revenue on the banned share.],
  [Retaliate bundle], [A convenience action against a partner who raised tariffs on you last turn: `mirror` repeats their sectors and steps, `sector_matched` hits one incoming sector, `broad` hits all sectors.],
  [Capacity / headroom], [The maximum extra diverted demand a recipient can absorb, relative to its baseline flow. Demand beyond all headroom becomes unmet.],
  [Unmet demand], [Displaced demand that no domestic producer, third supplier, or transshipment route can serve. It is lost trade with no offsetting gain.],
  [Transshipment], [Unmet demand routed one hop through an intermediary that already trades with both sides. The origin tariff still applies, a premium is paid, and a fixed share is seized and lost.],
  [Shock], [A one-at-a-time seeded event (commodity spike, supply disruption, currency swing, demand slump) that shifts prices or volumes for a few turns.],
  [Observation / action], [What an agent sees (its stats, matrix rows and columns, recent partner actions, pressure) and what it returns (one structured move from the shared vocabulary). The engine never decides moves.],
  [Classical agent], [A hand-written decision core: `tit_for_tat`, `hawk`, `dove`, `utility`, or `opportunist`. Believable, inspectable, no training needed.],
  [Learned agent], [A neural policy trained in JAX: first by behavior cloning its classical teachers, then by PPO self-play, then kept honest by a small league of varied opponents. Same observation/action contract as a classical agent.],
  [Nash / optimal tariff], [A benchmark computed for the two-country case: the best tariff each side would choose given the other's. It checks whether behaviour is sensible - mutual Nash tariffs leave both worse off than no tariffs.],
  [Unilateral vs mutual], [Unilateral: only one country moves, so it can gain. Mutual: all answer at once, which is the game's trap - the same move then leaves everyone worse off.],
  [Reward], [The numeric score a learning agent is trained to maximise, built from welfare, approval, sector protection, a shared trade-collapse penalty, and reputation. Logged by component.],
  [Advisor], [Templated sentences filled with engine numbers (exposure shares, input dependence). It explains; it does not chat, decide, or use a language model.],
  [Design parameter], [A value chosen by the designers (pass-through, elasticities, approval weights, costs) because no dataset can supply it. Starting points live in `docs/parameters.md` and are swept before they lock.],
  [Data-backed], [A quantity taken from a dataset: baseline flows and shares (BACI), tariff corridors (TRAINS), macro stats (WDI), input-output exposure (ICIO).],
  [Setting 1 / Setting 2], [Setting 1 is this tariff-war game (implemented). Setting 2 is the parallel currency-war variant on the same platform (blueprint only): the lever is an exchange-rate index `E[i]` instead of a tariff matrix, with devalue, intervene, and currency-accord actions.],
)

= Overview: a trade-war game with a built-in trap

You lead one country or bloc in a small world economy. The other seven
actors are AI leaders with distinct personalities. Every turn all eight
leaders act simultaneously, so nobody can react to a move made in the same
turn. Tariff changes chosen this turn take effect next turn. That one-turn
lag is the rhythm of escalation: you see a partner's previous move, answer
it, and only then learn how the whole world answered you.

Three consequences follow, and they structure the whole game:

- *Unilateral gain, mutual loss.* If only you raise a tariff, part of it is
  absorbed by the foreign exporter, your government collects revenue, and
  your protected producers gain. If everyone raises tariffs on everyone,
  trade volumes fall, consumers pay more, firms pay more for imported
  inputs, and approval drops almost everywhere. The engine is calibrated so
  that this mutual outcome is computable and checkable: a two-country Nash
  benchmark verifies that mutual Nash tariffs leave both sides worse off
  than no tariffs, even though the unilateral move can pay.

- *Bystanders profit.* When two countries fight, demand they lose from
  each other does not vanish. Part shifts to domestic production and part
  to third-country suppliers in proportion to their existing trade shares.
  A neutral country with a large baseline share in the sector gains exports
  mechanically. Mexico, Canada, India, or Brazil can therefore gain from a
  US-China fight they did not start.

- *Self-harm is priced in.* A tariff on intermediate goods raises your own
  producers' input costs. Retaliation is expensive in political capital and
  hurts the retaliator through consumer prices and approval. Nothing in the
  engine forces a spiral; spirals happen because leaders choose them, and
  they stop when the price of continuing exceeds the gain.

Scope is deliberately narrow. There are no military, covert, alliance, or
regime-stability mechanics, no fog of war, and no language model anywhere -
not in the opponents and not in the advisor. Politics is compressed into a
single approval meter. The full blueprint index is `docs/setting1.md`.

= The world: actors, sectors, and state

== Actors

The world has eight actors: seven countries and one bloc treated as a
single actor. The list below is canonical in `docs/selected.md`.

#table(
  columns: (0.4cm, 1fr, 1fr, 3fr),
  align: (center, left, center, left),
  table.header([No.], [Actor], [Type], [Why it is in the game]),
  [1], [United States], [Country], [Largest economy in the set; one side of the central rivalry.],
  [2], [China], [Country], [Other side of the central rivalry; major exporter to all others.],
  [3], [European Union], [Bloc], [Single large third pole; exercises the bloc mechanics. Intra-EU trade is excluded because inside the bloc it is domestic trade.],
  [4], [Japan], [Country], [Advanced exporter deeply integrated in Asian supply chains.],
  [5], [India], [Country], [Large developing economy; mostly a third party in a US-China war.],
  [6], [Mexico], [Country], [Highly US-dependent neighbour; a prime diversion beneficiary.],
  [7], [Canada], [Country], [Highly US-dependent neighbour; resource exporter.],
  [8], [Brazil], [Country], [Large commodity exporter; third-party and diversion case.],
)

A passive rest-of-world aggregate also exists. It is not an actor: it never
chooses actions, but it supplies and absorbs diverted demand so trade does
not disappear when the eight actors fight.

== Sectors and state variables

Trade is organised by sector - five starting sectors in
`docs/parameters.md` (for example agriculture, energy, autos and transport,
electronics, and general manufacturing in the blueprint). The state the
engine carries is intentionally small, a few hundred numbers:

#table(
  columns: (1fr, 2.4fr),
  align: (left, left),
  table.header([Structure], [Meaning]),
  [Tariff matrix `T[i,j,s]`], [Applied tariff rate charged by importer `i` on exporter `j` in sector `s`.],
  [Flow matrix `F[i,j,s]`], [Bilateral trade value from `j` to `i` in sector `s`; the baseline exposure structure.],
  [Country stats], [GDP, growth, price level, openness; output and employment shares per sector; tariff revenue and reserves; approval; lobbying pressure; reputation and deal credibility.],
  [Bloc membership], [Which bloc, if any, each actor belongs to, and the internal bloc tariff rate.],
  [Global state], [Commodity price index, world demand index, and any active shock.],
)

Two baselines ship in config: a stylized world used for development, and a
real-data world calibrated to 2023 (`configs/world/real_world_2023.json`).
Changing the actor list or sectors is a config change, not a code change,
but it requires rebuilding the baseline and re-running balance checks.

== What the data does and does not decide

A dataset can establish the baseline state and exposure structure: who
trades how much with whom, at what tariff, with what dependence on imported
inputs. It cannot supply political preferences (approval, hawkishness,
lobbying weights) or causal coefficients (elasticities, pass-through). Where
no dataset can endorse a number, the mechanic labels it a *design
parameter*. Section 11 returns to this split; every numeric starting point
quoted in this report is canonical in `docs/parameters.md` and remains a
proposal to validate by sensitivity sweeps, not a measured fact.

= One turn, step by step

An episode lasts roughly 20 to 40 quarterly turns. Each actor may submit
3 to 4 actions per turn (starting values). Every turn resolves in the same
order:

+ *Build observations.* Each leader sees its own stats, its rows and columns
  of the tariff and flow matrices, recent partner actions, dispute pressure
  against it, and global state. It does not see other leaders' intentions.
+ *Collect actions simultaneously.* The human player and all AI leaders
  submit structured actions from the same vocabulary (section 4).
+ *Validate and mask.* Illegal moves are masked out before they can be
  chosen where possible, and checked again here: tariff ceilings and
  floors, political capital, reserves, bloc eligibility, action budget.
+ *Apply changes, effective next turn.* Deal proposals, disputes,
  subsidies, bloc moves, export controls, and remedy duties are handled by
  their own rules; tariff changes become pending and apply next turn.
+ *Compute the trade response.* Prices, volumes, diversion, input costs,
  output, and revenue are recomputed (section 5).
+ *Update welfare and approval.* The three welfare components and the
  approval meter move (section 5.8).
+ *Fire shocks.* At most one seeded shock, if due (section 6).
+ *Reward, metrics, replay log.* Scores are logged by component and the
  turn is recorded so the game can be saved, loaded, and replayed exactly.

Two resources gate everything. *Political capital* is a per-country stock
(cap and start 100, regenerating 20 per turn as a starting point); an action
that costs more than the available stock is masked, and `do nothing` is
always legal, even at zero capital. *Reserves* are the money stock fed by
tariff revenue; there is no borrowing in version 1, so a subsidy that the
reserves cannot pay for is masked. Broad retaliation is therefore priced,
not free: it pays the tariff-action cost per targeted cell.

= The action vocabulary

Actions are discrete, factored (partner, sector, tier), and masked. Every
leader - human included - uses exactly this vocabulary. Tariff moves come
in three tiers (low, medium, high); stacked pending moves are clamped to a
hard ceiling (100 percent as a starting point) and to sector floors derived
from preferential rates, and never through a bloc internal rate.

#table(
  columns: (1.35fr, 1fr, 2.6fr),
  align: (left, left, left),
  table.header([Action], [Parameters], [What it does]),
  [Raise / cut tariff], [Partner, sector, tier], [Moves one importer-exporter-sector cell by one tier step; the core price, volume, diversion, input-cost, and revenue mechanics follow.],
  [Retaliate], [Partner, mode, tier], [Convenience bundle against a partner who raised tariffs on you last turn: `mirror` repeats the incoming sectors and steps, `sector_matched` hits one chosen incoming sector, `broad` hits all sectors. One action slot, but capital is charged per targeted cell. Masked if the partner did not raise.],
  [Propose trade deal], [Partner, sector], [Offers a reciprocal one-medium-tier cut on one sector. The partner agent accepts or rejects a turn later; a proposal lapses after 2 turns. Agreed cuts run 8 turns; breaking one damages pair credibility.],
  [Grant exemption], [Partner, sector], [Moves one cell one medium step toward its preferential floor, paid in political capital; the revenue effect is simply the lower rate.],
  [Subsidize sector], [Sector, tier], [Pays political capital plus a revenue debit (a fraction of GDP by tier) and boosts that sector's output for 4 turns. Masked when reserves cannot pay.],
  [File trade dispute], [Partner], [Adds a decaying relations-pressure signal (+1.0, half-life 1 turn as starting points) to the target's observation. It changes no tariff by itself; conceding is the target's own decision. An aged dispute at sufficient pressure unlocks the remedy below.],
  [Apply remedy], [Partner, sector, tier], [After a dispute has aged at least 3 turns at pressure 0.1 or more: imposes a provisional duty at half the usual capital cost, expiring after 4 turns unless renewed by a fresh dispute.],
  [Join / leave bloc], [Bloc], [Joining is unilateral when eligible (15 capital; the EU actor itself is pre-aggregated and not joinable). Between members, tariffs clamp to the bloc internal rate (0.0 as a starting point). Leaving starts a 4-turn rejoin cooldown. Export controls are not softened by membership.],
  [Impose / lift export control], [Partner, sector, tier], [Exporter-side restriction: a share of the flow may not ship, stepped by +0.25/+0.50/+1.00 per tier up to a full embargo, persisting until lifted. Banned volume earns no revenue, hurts the exporter's producers, hurts the importer's consumers and input users, and joins displaced demand for diversion.],
  [Do nothing], [None], [Always legal. Approval drifts back toward baseline and shocks may still fire.],
)

= How the engine resolves a turn

The engine is a reduced-form simplification of the computable
general-equilibrium and structural-gravity models used in published
trade-war studies: start from baseline flows and tariffs, apply
elasticity-driven changes, and keep every formula inspectable. It is
deliberately not a full CGE model. Canonical detail: sections 5.1-5.15 of
`docs/components/game_mechanics.md`.

== Legality, ceilings, and floors

A tariff corridor replaces a single invented ceiling. Observed most-favoured-
nation (MFN) rates bound plausible high rates and preferential rates bound
plausible low rates, by sector; a configurable absolute cap still applies as
a hard safety limit. Bloc membership adds its own ceiling in the same clamp
path, so masks, pending raises, and starting tariffs all agree.

== Price effect: who absorbs a tariff

A tariff change raises the landed price of the imported good, but only part
is passed on. In version 1 one global fraction (0.8 as a starting point,
swept between 0.5 and 1.0) is passed to the importer's buyers; the exporter
absorbs the remainder. The exporter share is what makes a large importer's
unilateral tariff potentially profitable: it is a terms-of-trade gain,
collected through revenue. Whether it materialises depends on the volume
response and on imported-input costs below. (Real BACI unit values can
proxy how past price shifts were shared, but they do not identify a causal
pass-through estimate; the fraction remains a design parameter.)

== Volume response: elasticities

Import volumes fall as landed prices rise, scaled by a sector-specific
trade elasticity (one interim global starting value, 3.0, until the sector
list is locked; literature values per sector then replace it). In
constant-elasticity form, for a landed-price ratio `r`:

#align(center)[$ F' = F dot.op r^(-epsilon) $]

floored at zero so no cell can go negative. The same elasticity scales
response to cuts and raises. A supplier-concentration proxy (few
alternative suppliers means less price response) exists as a named later
variant, not version 1.

== Substitution and trade diversion

Demand displaced from a targeted partner is redirected in two steps. First,
a domestic-diversion share (0.4 of displaced demand as a starting point,
swept 0.2 to 0.6) goes to domestic production in the same sector. The
remainder goes to third-country suppliers including the rest-of-world
aggregate, in proportion to their baseline shares excluding the targeted
partner. When the world config carries supplier capacity limits, diverted
demand instead fills recipients by water-filling against per-recipient
headroom (3.0 times the recipient baseline flow as a starting point);
excess cascades to uncapped suppliers or becomes unmet demand. Unmet demand
may then route one hop through a transshipment intermediary that has
positive baseline trade on both legs: the origin tariff still applies, the
importer pays a premium, and a deterministic fraction (0.25 as a starting
point) is seized and lost. Per cell the identity is preserved: displaced
equals placed plus transshipped plus seized plus unmet.

== Input-cost propagation: hurting your own producers

Tariffs on intermediate goods raise downstream producers' costs, so a
country can hurt itself with its own tariff. Each sector has an imported-
input exposure to each origin (from OECD ICIO input-output coefficients
when available, otherwise a stylized imported-input share, 0.3 as a
starting point). One propagation step only: downstream cost change equals
exposure times the landed-price change of section 5.2. The increase is
charged once, inside the producer term of welfare; there is no second-round
pass-through from producers to consumers in version 1.

== Output, employment, and lobbying

Export demand changes and input-cost changes move sector output.
Employment moves with each sector's employment exposure, and lobbying
enters as a per-country, per-sector multiplier (mean-normalised within each
country, so no country is globally more lobbyable than another by
construction) on the employment change that feeds approval and the
sector-protection reward component. Lobbying weights are authored Layer 2
design values; no dataset supplies them.

== Tariff revenue

Revenue accrues cell by cell as the applied rate times the post-change
import value, summed over partners and sectors and normalised by GDP for
reporting. This step is plain arithmetic on observed baseline flows. There
is no borrowing: reserves floor at zero, revenue funds subsidies, and that
floor is what constrains revenue-funded actions.

== Welfare and approval: two different meters

National welfare change is an accounting identity with weight one on each
of three separately logged terms:

#align(center)[$ Delta W = "consumer purchasing power" + "producer gains/losses (net of input costs)" + "tariff revenue" $]

Double counting is ruled out explicitly: revenue is counted once, as the
government term, and is never also added to the consumer or producer terms
that financed it; input-cost increases are charged only in the producer
term; terms-of-trade gains from exporter absorption enter only through
revenue (there is no separate terms-of-trade term); and approval is never
added into welfare. This decomposition sets the Nash benchmark shape: a
large importer can gain from a unilateral tariff when exporter absorption
plus revenue outweigh consumer and input-cost losses, while mutual Nash
tariffs leave both sides worse off than no tariffs.

Approval is the single political meter, on a 0 to 100 scale starting and
baselined at 50. Each turn it moves by a weighted sum of consumer price
pain (weighted by import penetration) and lobbying-weighted employment
change - starting weights 0.6 and 0.4, with no nationalism or "win" term in
version 1: a tariff earns no approval merely for existing. It then drifts
back toward baseline, closing 10 percent of the remaining gap per turn as a
starting point. Approval records pain and jobs; it is survivability, not
welfare.

= Diplomacy without chat: deals, disputes, blocs, shocks

*Deals and credibility.* A deal is a reciprocal one-medium-tier cut on an
agreed sector, proposed in turn `t` and accepted or rejected by the partner
agent in turn `t+1`. Acceptance is the partner's decision on engine
signals - estimated welfare and approval change, and the proposer's
credibility - not an engine formula. Credibility is a per-pair stock
(starting 0.5): it rises when a deal survives to expiry, falls by a larger
step when a party raises a covered tariff above its deal level while the
deal is active, and otherwise drifts back toward baseline. Credibility
influences agents' decisions and the reputation reward; it never alters
tariff arithmetic directly. Exemptions move one cell toward its preferential
floor for political capital, with no second revenue debit.

*Retaliation is emergent, not scripted.* The engine contains no retaliation
rule, trigger, or scripted response. What stops a spiral is the priced
combination already described: the hard ceiling, per-cell capital costs
with slow regeneration, consumer and input-cost self-harm, approval loss,
and the shared collapse penalty in the reward (section 7). The `retaliate`
action is a convenience bundle that expands into ordinary pending raises;
the choice to use it is the leader's. Likewise a dispute only adds pressure
to the target's observation: whether the target concedes is a property of
its personality, not an engine dice roll.

*Blocs.* A bloc is a config-declared group with an internal rate. Joining
is unilateral when eligible; between members tariffs clamp to the internal
rate, which makes bloc policy a real strategic alternative to fighting:
preferential access inside, fights outside.

*Shocks.* One seeded shock at a time, roughly every 8 to 12 turns with a
minimum gap, drawn from four stylized events: a commodity price spike, a
supply-chain disruption, a currency swing (an external import-price shock,
not a player action in Setting 1), and a demand slump (magnitudes and
durations in `docs/parameters.md`). Shocks are the only place seeded chance
enters play; scaling them by historical trade volatility is deferred future
work requiring multi-year data.

= The opponents: personalities first, then learned agents

== Classical personalities

Five hand-written decision cores are registered and composed per actor in
config. They are the believable baselines, the training opponents, and the
fallback if no learned model is loaded (`docs/components/agent.md`,
`src/tradewar/agents/classical.py`).

#table(
  columns: (1fr, 3fr),
  align: (left, left),
  table.header([Core], [Behaviour]),
  [`tit_for_tat`], [Answers a partner's raise in kind, otherwise cooperates; the spiral made playable.],
  [`hawk`], [Raises tariffs when it can, presses advantages, escalates under pressure.],
  [`dove`], [Concedes and cuts under pressure, protects approval and trade volume.],
  [`utility`], [Greedily estimates the welfare/approval payoff of candidate moves and picks the best.],
  [`opportunist`], [Exploits openings - raises when unopposed, folds when the answer looks costly.],
)

Each actor also carries a personality vector (aggression, retaliation
proportion, patience, deal-seeking, risk tolerance, sector priorities,
trust decay; `docs/parameters.md` section 3). These values are authored,
informed by each actor's data profile (size, openness, dependence) but not
inferred from real leaders, and the game never presents them as judgments
about real governments.

== Learned agents

Learned agents use the same observation, mask, and action contract as the
classical cores, so any opponent can be swapped without touching the
engine. Training is pure JAX, in three stages: behavior cloning from the
classical agents, then PPO self-play in a vectorised parallel environment
that mirrors the Python engine, then a small league (Elo round-robin plus
exploiter checks) over classical and learned members, from which the
Hard and Expert difficulty presets are taken. There is no language model in
the loop at any stage. A computed two-country Nash benchmark serves as the
oracle: learned behaviour is audited against average tariff levels,
retaliation frequency, deal counts, and trade volume over time, not score
alone.

== Advisor and presentation

A templated advisor turns engine outputs into plain sentences - for
example, that a partner sends a given share of its sector exports to you
(BACI exposure), or that your producers buy a given imported input from
that partner (ICIO dependence). It cites numbers; it does not invent rules,
and it uses no LLM. The Godot map is presentation only: it renders state,
collects the human's clicks, and computes no game outcome. Scenario presets
(bilateral escalation, single-sector tariff, multi-front war) and
save/load/replay live in the headless controller, so a recorded game
replays identically.

= Scoring: what the reward measures

Reward is the highest-risk design element, because agents exploit whatever
it measures. Five components are logged separately, normalised before
weighting:

#table(
  columns: (1.3fr, 0.9fr, 2.8fr),
  align: (left, center, left),
  table.header([Component], [Weight], [Signal]),
  [Welfare], [1.0], [Consumer purchasing power, producer gains/losses, tariff revenue (the section 5.8 decomposition), relative to GDP.],
  [Approval], [1.0], [Political survivability of the leader.],
  [Sector protection], [0.25], [Employment change in lobbying-weighted sectors. Downweighted after a degenerate-test finding: at equal weight a greedy max-tariff policy farmed this component, double-counting a signal already inside welfare and approval. Targeted unilateral tariffs can still pay.],
  [World-trade collapse], [1.0], [Shared penalty to all actors if world trade volume falls below 0.5 of baseline. Reward only; never subtracted from welfare, so the collapse is not double-counted.],
  [Reputation], [1.0], [Broken deals (-0.15) and erratic tariff reversals (-0.02) as events. Never positive: there is no credit for farming deals.],
)

Guardrails are tested, not assumed: neither maximum tariffs on everything
nor permanent inaction may be optimal against the classical field, and any
agent whose score comes from a single component is investigated.

= A worked example: one tariff hike, three answers

Suppose, with the starting-point values, the United States raises its
tariff on Chinese electronics by one tier.

+ *Prices.* The landed price of Chinese electronics rises by roughly 80
  percent of the tariff increase; Chinese exporters absorb the rest. US
  electronics buyers lose purchasing power; the US government gains revenue
  on the surviving imports.
+ *Volumes and diversion.* US imports of Chinese electronics fall with the
  higher price, scaled by the sector elasticity. About 40 percent of the
  displaced demand shifts to US domestic electronics production; the rest
  flows to other suppliers - Japan, Mexico, the EU, and the rest-of-world
  aggregate - in proportion to their baseline shares. A bystander with a
  large existing share in the sector gains exports without lifting a finger.
+ *Self-harm.* US electronics firms that buy Chinese intermediate inputs
  pay more. That cost is charged once, in the producer term, and it eats
  into the revenue and protected-producer gains. Whether the move nets
  positive for the US depends on elasticity and input exposure - the same
  condition that decides whether a unilateral optimum exists.
+ *The answers.* China, seeing the raise next turn, may retaliate (hawks
  almost surely, doves maybe not), file a dispute, propose a deal, or do
  nothing and let approval drift. Every other leader answers on its own
  logic at the same time. If several answer with raises, the dispute
  becomes the spiral of section 1: volumes down, prices up, revenues
  collected on a shrinking base, approval falling in the fighting countries
  and rising export income in the bystanders.

No dice were rolled. The same actions under the same config always produce
the same turn, which is what makes tournaments, benchmarks, and replays
meaningful.

= Setting 2 outlook: the currency-war variant

`docs/setting2.md` is a parallel blueprint, not a second shipped game. It
reuses the engine core, agents, training, and Godot layer, and changes only
the price driver: instead of a tariff matrix, each country has an exchange-
rate index against a common basket, and the lever is devalue, appreciate,
intervene with reserves, propose a currency accord, or do nothing. The trap
is the mirror image of Setting 1: a unilateral devaluation can win export
share, but mutual devaluation restores relative prices while every side
keeps the inflation, imported-input, and foreign-currency debt-service
costs. Its classical cores (beggar-thy-neighbour, inflation-averse, reserve
guardian, tit-for-tat band keeper, opportunist) and its two-country Nash
benchmark are designed but not yet implemented (milestones C0-C6). Read
Setting 1 as the game that exists and Setting 2 as the next scenario on the
same platform.

= Limitations: data-backed, designed, and deferred

*Data-backed.* Baseline flows, partner shares, and quantities (BACI);
applied MFN and preferential tariff corridors (TRAINS via WITS); GDP,
growth, openness, and coarse employment (WDI); sector output and
imported-input coefficients (OECD ICIO), with a stylized imported-input
share as the fallback where ICIO is deferred. Dataset access, licensing,
and provenance live in `docs/data.md`; the 2023 real-world calibration
alongside the stylized default is milestone M7.

*Design parameters, labelled as such.* The pass-through fraction,
elasticities until the sector lock, the domestic-diversion share, welfare
and approval weights and drift, lobbying multipliers, political-capital
costs and regeneration, deal and credibility constants, shock magnitudes,
and every reward weight. These are starting points with published sweep
ranges (`docs/parameters.md` section 5); promoting any of them to a locked
default requires a sensitivity sweep first.

*Known simplifications and deferrals.* One propagation step for input
costs; one global pass-through; no second-round producer-to-consumer price
pass-through; no borrowing; sector employment finer than agriculture,
industry, and services is stylized; TRAINS coverage gaps and ICIO lag are
documented in `docs/data.md`; graph encoders, opponent modelling,
diplomatic signals, fog of war, and full CGE calibration are parked behind
their own milestones. Open decisions are tracked in exactly one place,
`docs/questions.md`, and are not re-listed here.

Finally, the framing rule from the blueprint: this is a simulation for
exploration and teaching, and the interface says so. Outcomes are
mechanically correct given the model; they are not forecasts of what any
real government will or should do.

= Running the game

The map prototype needs Godot 4.6 and Python 3 on the path (the bridge
launches `python3` per request):

#block(fill: luma(248), inset: 10pt)[
  `godot --path godot`
]

Choose your actor, partner, and sector in the decision panel, set a tariff
move, and end the turn to watch every leader answer at once; the right
panel shows the engine metrics, and Reset game restarts the state. Headless
use - engine tests, the Nash benchmark, throughput checks, and training -
runs from Python/uv as listed in `README.md`. Saves store the seed, config
hash, and action history, so any game can be replayed exactly.

= Source notes

This report is a summary. The canonical home of each topic is:

#table(
  columns: (1fr, 1.6fr),
  align: (left, left),
  table.header([Topic], [Canonical file]),
  [Mechanics, action vocabulary, reward design], [`docs/components/game_mechanics.md`],
  [All numeric parameters and targets], [`docs/parameters.md`],
  [Blueprint index, architecture, turn lifecycle], [`docs/setting1.md`],
  [Currency-war variant (Setting 2)], [`docs/setting2.md`],
  [Selected actors, EU rule, behaviour layers], [`docs/selected.md`],
  [Agent anatomy, classical and learned cores], [`docs/components/agent.md`],
  [Training, Nash benchmark, evaluation], [`docs/training.md`],
  [Godot presentation layer], [`docs/components/visuals.md`],
  [Datasets, licensing, provenance], [`docs/data.md`],
  [Open decisions (single tracker)], [`docs/questions.md`],
  [Milestone status (M0-M9), task assignments], [`docs/tasks.md`],
  [Stack mandate and documentation rules], [`CONTRIBUTING.md`],
)

External references consulted by the blueprints (multi-agent RL tooling,
optimal and Nash tariff models, trade-war scenario studies) are listed in
section 10 of `docs/setting1.md` and are not restated here.
