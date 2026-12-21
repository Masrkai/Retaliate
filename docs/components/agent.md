# Agents: human player and AI opponents

Owner: Person 3, Ahmed Mohamed Fathy Essa (223106563)

Status: design reference for the trade-war simulator in `docs/idea.md` and
the data-backed mechanics in `docs/components/game_mechanics.md`. This file
explains what an agent is in this project, the human and AI variants, which
architectures fit, and how difficulty is raised or lowered.

## 1. What counts as an agent

An agent is anything that maps an **observation** plus a **legality mask** to
an **action**, without the engine knowing how the choice was made. This is the
separation in `docs/idea.md` (System architecture): the engine knows nothing about how
agents decide, and a classical agent and a neural agent are interchangeable.

The same contracts apply to every agent, human included. The contract
tables (observation, mask, action, capabilities, model card) are canonical
in Section 7 (Contracts) of this file; they are not restated here.

Two consequences matter for the rest of this file:

1. The human and the AI see the **same** observation and the **same** mask.
   The no-leak test in Section 7 (Contract tests) forbids reading engine
   state outside the observation, so neither side can cheat.
2. The action is always the structured vocabulary canonical in
   `docs/components/game_mechanics.md` (Action vocabulary). There is no
   free-text diplomacy and no LLM of any kind (`docs/idea.md`, Scope).

In multi-agent RL terms, this is a parallel (simultaneous-action)
environment: every actor acts on the same turn, and tariff changes land
one turn later. Actor count and timing values: `docs/parameters.md`.

## 2. The human agent

The human is an agent whose decision core is the user interface, not code.

| Aspect | How it works |
|---|---|
| Decision core | The Godot presentation layer (screens canonical in `docs/components/visuals.md`, Screens and modes) |
| Observation delivery | Engine state is sent to Godot over the API/event stream sketched in `docs/idea.md` (System architecture); message contents are in Section 9, the transport protocol is an open decision tracked in `docs/questions.md` |
| Action return | The player picks an action, partner, sector and tier in the decision panel; Godot sends it back to the game controller, which forwards it to the engine |
| Explainer | The advisor panel fills templated sentences from model outputs, for example retaliation odds and estimated export hit, with no language model (`docs/components/visuals.md`, Screens and modes) |
| Learner | None. The human does not update weights |
| Mode | Scenario, sandbox, or spectator mode (`docs/components/visuals.md`, Screens and modes) |

Design intent: the human must be able to make the same moves as an AI, with
the same legality constraints, so a fair match is possible and so replay and
what-if work from the saved seed (`docs/components/visuals.md`, Screens and
modes).

## 3. The AI agent anatomy

Every AI actor is assembled from swappable components rather than a single
class. The full anatomy - pipeline diagram, component table, design
principles, contracts, registry, optimization rules, contract tests,
extension recipes, and anti-patterns - is canonical in Section 7 of this
file and is not restated here.

## 4. Architectures that fit

### 4.1 Classical (no training required)

These are built first in the roadmap - playable at milestone M2, before any
learning (Roadmap in `docs/idea.md`). This table is the canonical classical
taxonomy. The personality parameter vector layered on any type is canonical
in `docs/parameters.md` (Personality parameters).

| Architecture | Behaviour | Strength | Weakness |
|---|---|---|---|
| Tit-for-tat | Mirrors the partner's last tariff action, with a forgiveness rate | Believable retaliation rhythm; cheap; explains the benchmark | No adaptation to novel opponents |
| Hawk / protectionist | Raises tariffs preemptively on high-import sectors, reluctant to deal | Aggressive baseline; good sparring partner | Predictable, exploitable |
| Dove / free-trader | Cuts tariffs, accepts deals, retaliates only under heavy provocation | Easy difficulty opponent | Too passive to challenge a competent player |
| Utility-based | Scores legal actions by weighted goals (welfare, approval, revenue, sector protection) plus noise | Tunable via weights; foundation for difficulty sliders | Only as good as its hand-set weights |
| Opportunist | Stays neutral until trade diversion offers a clear gain | Exercises third-country diversion logic | Narrow situation coverage |

These double as training opponents and evaluation baselines.

#### 4.1.1 Classical core specifications

**Common interface.** Every core is a batched pure function:

```text
score(features, personality, mask, rng_key) -> scores for every action choice
                                             + deal_response
```

All cores share one selector, so only the scoring differs:

1. Flatten all choices of all action types into one score array.
2. Add noise scaled by the difficulty noise level; set illegal choices to
   minus infinity; give `do_nothing` the score `CORE_SCORE_MIN`.
3. For each action slot (`lax.scan`), take the argmax (ties go to the lowest
   index). Then disable choices that are now unaffordable (mask `costs`) or
   that touch an already changed partner-sector cell. A retaliation also
   disables raise and cut on that partner.
4. Once `do_nothing` wins, the remaining slots are `do_nothing`.

The selector only removes legality. It never makes an illegal choice legal.

**Randomness.** Each actor's key is derived with `jax.random.fold_in` from
(seed, game, turn, actor). This keeps results identical whether actors are
decided one at a time or in a batch.

**Shared signals** (partner `j`, sector `s`, computed in perception):

| Signal | Definition |
|---|---|
| `hit[j,s]` | Positive part of `tariff_on_me_delta` at history slot 0 |
| `relief[j,s]` | Positive part of minus that delta |
| `x[j,s]` | Decoded exports to `j` in `s` / my total exports, rest of world included |
| `m[j,s]` | Decoded imports from `j` in `s` / my total imports, rest of world included |
| `prov[j]` | Sum over `s` of `hit[j,s] * x[j,s]` |

A partner "acted" (retaliation is legal) if any `hit[j,s]` is positive.
UPPER_CASE names are constants whose values belong in `docs/parameters.md`.

**Tit-for-tat** (`decision.tit_for_tat`)

- Inputs: `hit`, `relief`, `x`, `broken_deal`, `credibility`, deal offers.
- Personality: `retaliation_proportion` is the chance of answering a raise
  (forgiveness is one minus it); `trust_decay` is the chance of rejecting an
  offer from a partner with a broken deal in the history window.
- Outputs: `retaliate(j, mirror)` when `j` raised and the draw passes, ranked
  by `1 + prov[j]`; `cut_tariff` by the nearest tier when `j` cut.
- Deals: accept if the welfare delta is not negative and credibility is at
  least `DEAL_CRED_MIN`. Never proposes.

**Hawk** (`decision.hawk`)

- Inputs: `hit`, `m`, deal offers.
- Personality: `aggression` scales pre-emptive raises and sets the tier
  (`round(aggression * (number of tiers - 1))`); `sector_priority` picks
  sectors; high `risk_tolerance` (above one half) selects broad retaliation,
  otherwise sector-matched.
- Outputs: pre-emptive `raise_tariff(j, s)` where `m[j,s]` is at least
  `HAWK_SECTOR_IMPORT_MIN`, scored `aggression * sector_priority[s] * m[j,s]`;
  retaliation scored `1 + prov[j]` on any hit. No cuts.
- Deals: accept only if the welfare delta is at least
  `HAWK_DEAL_WELFARE_MIN`. Never proposes.

**Dove** (`decision.dove`)

- Inputs: `hit`, `x`, `m`, deal offers.
- Personality: `deal_seeking` scales cuts and proposals; `patience` raises the
  provocation threshold `DOVE_PROVOCATION_BASE * (1 + patience)`.
- Outputs: `cut_tariff(j, s)` scored `deal_seeking * m[j,s]`;
  `propose_deal(j, s)` scored `deal_seeking * x[j,s]`; sector-matched
  retaliation only when `prov[j]` exceeds the threshold; `file_dispute(j)` for
  a smaller hit.
- Scores and tiers: cuts use tier index
  `round(deal_seeking * (number of tiers - 1))`; retaliation scores
  `1 + prov[j]`; a dispute scores `prov[j]`.
- Deals: accept if the welfare delta is not negative.

**Utility** (`decision.utility`)

- Inputs: the full perception features, including `input_exposure`,
  `lobbying`, `reserves` and `political_capital`.
- Score per legal choice:

  ```text
  W_WELFARE*dWelfare + W_APPROVAL*dApproval + W_REVENUE*dRevenue
  + W_SECTOR*(sector_priority . dEmployment)
  - (1 - risk_tolerance) * p_retaliate(j) * export_exposure(j)
  - normalized capital cost
  ```

- Personality: every raise gets `+ W_PERSONA * aggression` and every deal
  proposal `+ W_PERSONA * deal_seeking`. For deals and disputes, a negative
  `dWelfare` is multiplied by `(1 - patience)`. `risk_tolerance` enters the
  score above.
- Capital cost: the choice's capital cost divided by the capital cap.
- Estimator: a one-step, first-order use of the public rules in
  `game_mechanics.md` 5.2 to 5.7 applied to observation fields only. It never
  calls the engine.
- `p_retaliate(j)`: smoothed share of my past raises that `j` answered within
  the history window, starting from `UTIL_RETAL_PRIOR`.
- Deals: accept if the weighted welfare and approval deltas are not negative.

**Opportunist** (`decision.opportunist`)

- Inputs: `tariff`, `baseline_tariff`, `exports`, `baseline_exports`, `hit`.
- Signal for `(j,s)`: `j` currently taxes some third country `k` above
  baseline, `j` has not hit me, and `gain = exports/baseline_exports - 1`
  exceeds `OPPORTUNIST_GAIN_MIN`. A zero baseline gives gain zero.
- Personality: `deal_seeking` scales proposals; `sector_priority` scales
  subsidies; `retaliation_proportion` is the chance of answering a heavy hit
  (the dove threshold).
- Outputs: without a signal or hit, `do_nothing`. With a signal,
  `propose_deal(j, s)` and `subsidize(s, tier)`. With a small hit,
  `file_dispute(j)`; with a heavy one, sector-matched retaliation.
- Scores and tiers: a proposal scores `deal_seeking * gain`; a subsidy scores
  `sector_priority[s] * gain` at the low tier; a dispute scores `prov[j]`;
  retaliation scores `1 + prov[j]`.
- Deals: accept if the welfare delta is not negative.

### 4.2 Learned (trained, non-LLM)

The recommended path is canonical in `docs/training.md`; numeric ranges
are in `docs/parameters.md` (Learning parameters). Learned-agent inputs
are the country's own stats, its row and column of the tariff and trade
matrices, a short history of partners' recent actions, the personality
vector, and global state. Parameter sharing uses one network with a
country-identity embedding and the personality vector as inputs. An
optional auxiliary target is predicting partners' next action to speed
learning. All learned training and inference is in JAX (`CONTRIBUTING.md`).

| Architecture | How it is trained | Fit |
|---|---|---|
| Small MLP policy (width in `docs/parameters.md`) with factored, masked heads plus a value head | Multi-agent PPO in JAX with parameter sharing, warm-started by behavior cloning from classical agents | **Best fit.** One network per policy group with country-embedding and personality inputs; handles the discrete factored action space and mask cleanly |
| Light attention over partner countries | Same PPO pipeline | Good fit when partner count varies; still not an LLM (no autoregression, no text) |
| Behavior-cloning MLP classifier | Supervised imitation of classical agents | Warm-start stage, not the final agent (`docs/training.md`, Training pipeline) |
| Evolution strategies / CMA-ES over utility weights or a small network | Black-box optimization on engine rollouts | Viable CPU-friendly alternative for tuning classical weights |
| Decision trees / gradient boosting | Imitation of classical agents | Cheap, interpretable baseline for the BC stage; weak at long-horizon reward |
| SAC / TD3 / DDPG | Continuous control | Poor fit unless the action space is redesigned from tariff tiers to continuous levels - the docs deliberately chose tiers (`docs/components/game_mechanics.md`, Action vocabulary) |
| DQN-family | Value-based discrete control | Poor fit: the factored action space explodes combinatorially, and multi-agent non-stationarity hurts value methods more than PPO |

Training pipeline and evaluation are canonical in `docs/training.md` and
are not restated here.

### 4.3 Architectures that do not fit as the decision core

| Architecture | Why it does not fit | Legitimate secondary use |
|---|---|---|
| VAE | Learns a distribution over data samples; state is already small, so compression buys little | Offline latent opponent/personality embedding - but opponent modelling is deferred (`docs/idea.md`, Deferred features) |
| GAN | Needs a generator/discriminator game; adds instability over direct behavior cloning | GAIL-style adversarial imitation offline, if BC proves too brittle |
| Diffusion policy | Multiple denoising steps to emit a small discrete action, against the decision-core latency budget and model-size target in `docs/parameters.md` | Offline scenario/shock generation to diversify the league |
| LLM / any language model | Excluded by scope (`docs/idea.md`, Scope); game has no free text, and templated advisor sentences replace it | None in this version |

### 4.4 Benchmark agents (validation only)

Canonical in `docs/training.md` (Benchmark agents). This is a test
oracle, not a player opponent.

## 5. Difficulty: how it is toggled up or down

Difficulty is not a separate code path. It is a **composition entry in config**
selected at scenario start, so changing difficulty never touches the engine,
controller or UI (Section 7, Registry and configuration; Extension recipes).
This table is the canonical difficulty-level table:

| Level | Composition | Expected experience |
|---|---|---|
| Easy | Free-trader decision core, no memory, no hybrid | Player can win by learning the mechanics; opponents do not retaliate hard |
| Normal | Utility decision core with personality noise | Varied, believable opponents; retaliation is present but forgiving |
| Hard | Learned policy from the league, memory on | Adaptive opponents that punish naive strategies |
| Expert | Learned policy blended with a tit-for-tat fallback | Strongest; robust even if the player finds and exploits one pattern |

### 5.1 Independent difficulty levers

Each named level is a preset over the following levers. Exposing them as
sandbox sliders matches "sandbox with adjustable AI aggressiveness" in
`docs/components/visuals.md` (Screens and modes). Raising difficulty means
moving a lever toward the right column.

| Lever | Lower difficulty | Higher difficulty | Where it lives |
|---|---|---|---|
| Decision core | Dove / free-trader | Utility, then learned policy, then learned + tit-for-tat hybrid | 4.1 / 4.2 above |
| Memory window | None or 1 turn | Long partner history (window in `docs/parameters.md`) | Memory component |
| Decision noise | High (explores, makes mistakes) | Low (exploits consistently) | Utility scorer / policy temperature |
| Aggression | Low hawkishness, few pre-emptive tariffs | High aggression, early targeted tariffs | Personality vector (`docs/parameters.md`, Personality parameters) |
| Retaliation proportion | Partial, forgiving mirror | Full mirror or sector-matched escalation | Personality vector |
| Deal-seeking | High, accepts generously | Low, holds out for better terms | Personality vector |
| Patience | Short horizon, gives up quickly | Long horizon, waits for divergence payoff | Personality vector |
| Opponent pool | Single fixed policy | Full league of checkpoints plus exploiters | League manager (`docs/training.md`) |
| Explanation | Advisor on, showing retaliation odds | Advisor reduced or off in competitive play | Explainer hook |
| Personality stability | Fixed, identical each game | Randomized per episode, harder to memorize | Personality component |

Two levers work in the opposite direction and are worth calling out:

- **Turning the advisor off** makes the game harder to play but does not make
  the AI smarter. It removes information from the human, not capability from
  the opponent. Keep it as a separate "assistance" setting.
- **Randomizing personality** raises difficulty for a human who memorized one
  opponent, but for a *learned* opponent it can also reduce performance because
  it faces unfamiliar configurations. Test this lever in the balance
  tournaments rather than assuming a direction.

### 5.2 Rules for safe difficulty changes

- Difficulty changes swap config compositions, not schemas. The observation,
  mask and action contracts stay identical across all levels, which is what
  makes agents interchangeable (Section 7, Contracts; swap test in Contract
  tests).
- Every level's agents still pass the same contract tests (Section 7,
  Contract tests). A "hard" agent may not break the rules.
- Classical agents opt in explicitly to new action schemas; old agents keep
  working until migrated (Section 7, Extension recipes). So raising
  difficulty by enabling a newer learned policy must not invalidate saved
  games made with older agents - save contents are in
  `docs/parameters.md` (Performance targets).
- Log ratings and behaviour dashboards for each level, so "hard" means
  measurably stronger in round-robin play, not just a different label
  (`docs/training.md`, Evaluation).

### 5.3 Difficulty presets

The lever settings for each level are in `configs/agents/difficulty.yaml`.
How each lever in 5.1 is delivered:

| Lever | Easy | Normal | Hard and Expert |
|---|---|---|---|
| Decision core | Dove | Utility | Learned; Expert adds tit-for-tat |
| Memory window | 1 turn | Full | Full |
| Decision noise | High | Normal | Low |
| Aggression, retaliation proportion | From the dove core (offsets apply to other cores) | Actor values | Actor values |
| Deal-seeking | Raised by offset | Actor values | Actor values |
| Patience | Actor values | Actor values | Actor values |
| Opponent pool | Single | Single | League |
| Explanation | Advisor setting | Advisor setting | Advisor setting |
| Personality stability | Fixed | Fixed | Fixed |

- **Precedence:** the preset supplies the default core. A `core` set for an
  actor in a scenario overrides it. Memory, noise, offsets and pool still come
  from the preset for every AI actor.
- Easy has no patience offset: in the dove core, lower patience lowers the
  provocation threshold, which would make Easy harder.

- Personality offsets are added to the actor's values, then clipped to 0..1.
- Hard and Expert need a learned checkpoint. Until one is configured, the
  level is unavailable and loading it fails with a clear message. There is
  no silent fallback to a weaker core.
- Expert draws once per actor per turn: with probability `EXPERT_TFT_SHARE`
  the whole turn comes from tit-for-tat, otherwise from the learned policy.
  Choosing per turn avoids conflicting slots from two cores.
- The advisor is an assistance setting, independent of the level.

## 6. Relationship to the mechanics

The agent layer does not create game mechanics; it consumes the data-backed
objects from `docs/components/game_mechanics.md`:

- Observations are the derived matrices and stats (tariff matrix, trade-flow
  matrix, WDI/ICIO profiles, rest-of-world flows).
- Reward components are defined in `docs/components/game_mechanics.md`
  (Reward design); their weights are design parameters, not dataset facts.
- The legality mask comes from the tariff corridor and action rules in
  `docs/components/game_mechanics.md` (Action application and legality;
  Deals, exemptions and credibility).
- The advisor's templated explanations quote the same BACI and ICIO numbers
  that bound the mechanics.

This keeps agents swappable: changing an agent's architecture or difficulty
never changes the economic engine, and changing the engine's data calibration
never requires retraining a classical agent.

## 7. Modular agent architecture and optimization

Goal: any country's decision-maker can be swapped, upgraded, or recombined
without touching the trade engine, the UI, or the training loop, and the
whole agent layer stays fast enough for the latency budgets in
`docs/parameters.md` (Per-component latency budget).

These two goals pull against each other (more abstraction usually means
more overhead), so the rule is: make interfaces coarse and batch-level,
make internals swappable and configuration-driven, and keep the hot path
as plain array math. Training-time modularity (league manager, learner
placement, ablation harness) is canonical in `docs/training.md`
(Training-time modularity) and is not restated here.

### 7.1 Design principles

1. Composition over inheritance. An agent is a small assembly of replaceable components, not a deep class hierarchy.
2. Contracts between components. Components talk through fixed, versioned data schemas (observation, mask, action). If two components honor the same schema, they are interchangeable.
3. Batch-first. Every component processes *all countries in all parallel games at once*. No per-country function calls inside the hot loop.
4. Configuration-driven assembly. Which components make up a given country's agent is declared in config files, not code.
5. One engine, many agents. The engine never branches on agent type. It only sees observations out and actions in.
6. Pay for explanation only when used. Explanations and logging are optional hooks that cost nothing when switched off.
7. Everything seeded and versioned. Each agent has its own random stream and every artifact carries a schema version.

### 7.2 Anatomy of an agent

```mermaid
flowchart LR
    OBS["Observation<br/>(versioned schema)"] --> PER["Perception<br/>feature extraction"]
    PER --> MEM["Memory<br/>recent history summary"]
    MEM --> DEC["Decision core<br/>rule, utility, or neural"]
    PERS["Personality<br/>parameter vector"] --> DEC
    MASK["Legality mask"] --> DEC
    DEC --> DECODE["Action decoder<br/>factored to concrete action"]
    DECODE --> FILT["Constraint filter<br/>hard safety rules"]
    FILT --> ACT["Action<br/>(versioned schema)"]
    DEC -.-> EXP["Explainer<br/>optional hook"]
    DEC -.-> LRN["Learner<br/>training only"]
```

| Component | Responsibility | Swappable implementations | Notes |
|---|---|---|---|
| Perception | Turn the raw observation into features (own stats, tariff row/column, partner summaries) | Identity pass-through; hand-built features; learned encoder | Shared across agents where possible (see 7.5) |
| Memory | Summarize recent turns (partners' last actions, trend flags) | Fixed history window; exponential averages; small recurrent unit | Keep state as arrays so it batches |
| Personality | Supply the personality vector (`docs/parameters.md`, Personality parameters) | Static config values; randomized per episode; learned embedding | One vector format for classical and neural agents |
| Decision core | Choose an action preference given features, personality and mask | Tit-for-tat; hawk; dove; utility scorer; opportunist; neural policy; blended hybrid | The main swap point |
| Action decoder | Convert factored outputs (type, partner, sector, tier) into a concrete action | One decoder per action schema version | Same decoder serves every decision core |
| Constraint filter | Enforce hard rules after the decision (tariff ceilings, action budget, cooldowns) | Rule set from config | Final safety net; keeps learned agents inside the game's rules |
| Explainer | Produce data for the advisor panel (top factors, estimated retaliation odds) | None; feature-attribution summaries; rule traces | Off by default in training; on for the player's trading partners |
| Learner | Update parameters from experience | PPO; behavior cloning; none (classical agents) | Lives outside the inference path, so exported agents never carry training code |

### 7.3 Contracts (schemas) every component must honor

| Contract | Contents | Rules |
|---|---|---|
| Observation schema | Named fields, fixed shapes, data types, normalization constants, schema version | Fixed maximum number of countries and sectors; smaller scenarios are padded and masked so shapes never change |
| Mask schema | One legality flag per factored action choice | Produced by the engine only; agents may never override it |
| Action schema | Action type, partner, sector, tier, retaliation mode, bloc, per-turn action slots, deal responses | Same shape for classical and neural agents |
| Agent capabilities | Initialize for an episode; decide for a whole batch; explain a decision (optional); save and load state; report schema versions it supports | Coarse, batch-level operations only |
| Model card | Observation and action schema versions, training config hash, seeds, evaluation ratings, creation date | Required for every saved model; checked when loading |

Compatibility rule: loading a model whose schema version does not match
the engine's must fail loudly with a clear message. Never silently reshape
or truncate inputs.

#### 7.3.1 Schema drafts (version 1)

Field-level definitions are in machine-readable form and are not repeated
here:

- `configs/agents/schemas/observation.v1.yaml`
- `configs/agents/schemas/mask.v1.yaml`
- `configs/agents/schemas/action.v1.yaml`

Rules that apply to all three:

- Shapes use named dimensions. Maximum sizes are the upper ends of the
  ranges in `docs/parameters.md`.
- Normalization rules are canonical in `docs/data.md` (Normalization table).
  Classical thresholds are in raw
  units, so perception undoes the scaling before applying them.
- Trade flows are divided by the exporter's baseline GDP, so a cell has one
  value whoever observes it. Imports from rest of world use the importer's.
- Shares cannot be taken from normalized cells directly, because the constant
  differs by sector and the GDP by exporter. Perception first decodes each
  cell into units of my baseline GDP: `flow * sector_constant *
  share[exporter] / share[me]`, where `share` is `market_size_share`. For
  imports from rest of world the GDP ratio is one. Clipped cells decode low.
- No relative-to-baseline flow channel is added: both current and baseline
  flows are observed, so perception can compute the ratio.
- While ICIO is deferred, `input_exposure` is filled from the stylized
  imported-input share; its shape does not change.
- The applied-tariff matrix is public to every actor, matching the tariff
  heat-map the human sees. Learned perception still uses its own row and
  column (4.2).
- The personality vector is not part of the engine observation. The
  Personality component supplies it and perception joins it.
- Deal timing: an offer made on turn t is visible on turn t+1, answered in
  that turn's `deal_response`, and takes effect the following turn.
- `deal_response` and the extra exemption `partner` field are proposals
  until the action vocabulary owner confirms them.

### 7.4 Registry and configuration

- Agent registry: every agent type and component registers itself under a unique name. Config files refer only to names, so adding a new type never requires editing the engine or the controller.
- Layered configuration: base defaults, then scenario overrides, then per-country overrides, then personality overrides. Later layers win; every layer is validated against a schema.
- Composition table in config: for each country, list which perception, memory, decision core, decoder, filter and explainer to use, plus personality values and an optional checkpoint reference.
- Policy groups: countries that share the same decision core and checkpoint form a *policy group* (see 7.5).
- Hot swap in the game: difficulty levels and "AI personality" choices are just alternative composition entries, selectable at scenario start without code changes. The named levels are canonical in Section 5 of this file and are not restated here.

#### 7.4.1 Composition and model card examples

Registry names used in version 1:

| Component | Names |
|---|---|
| Perception, memory, personality | `perception.features_v1`, `memory.window`, `personality.static` |
| Decision core | `decision.tit_for_tat`, `decision.hawk`, `decision.dove`, `decision.utility`, `decision.opportunist`, `decision.learned`, `decision.hybrid`, `decision.human` |
| Decoder, filter, explainer | `decoder.v1`, `filter.rules_v1`, `explainer.none`, `explainer.rule_trace` |

A full scenario with per-actor entries and policy groups is in
`configs/scenarios/example_mixed.yaml`. An unknown name, a missing actor or
a schema version mismatch fails at scenario load.

Model card format (placeholders only; no model has been trained):

```yaml
name: decision.learned
version: 0
schemas: {observation: 1, mask: 1, action: 1}
training_config_hash: null
seeds: []
ratings: {method: null, value: null}
created: null
```

### 7.5 Making it fast while staying modular

```mermaid
flowchart TB
    OBS["Observations for all countries<br/>in all parallel games"] --> SHARED["Shared feature cache<br/>computed once per turn"]
    SHARED --> GROUPA["Policy group A<br/>(e.g. learned policy v3)"]
    SHARED --> GROUPB["Policy group B<br/>(e.g. tit-for-tat)"]
    SHARED --> GROUPC["Policy group C<br/>(e.g. utility agent)"]
    GROUPA --> SCATTER["Scatter results back<br/>to country order"]
    GROUPB --> SCATTER
    GROUPC --> SCATTER
    SCATTER --> FILTER["Constraint filter<br/>(one batched pass)"]
    FILTER --> OUT["Actions for all countries"]
```

Optimization rules:

1. Group by policy, not by country. Sort countries by the decision core they use, run each group's computation once on a batch, then put results back in country order. A mixed league (learned and classical agents together) then costs one pass per distinct policy, not one call per country.
2. Compute shared features once. Dyad features (pairwise tariffs, trade shares, recent actions) are calculated once per turn into a cache that every agent reads. Do not let each agent recompute them.
3. Fixed shapes everywhere. Pad to the maximum country and sector counts and rely on masks. Fixed shapes avoid reallocation and run cleanly under JAX `jit`/`vmap`.
4. Preallocate buffers. Reuse arrays for observations, masks, and actions across turns. Avoid creating new objects in the hot loop.
5. Classical agents as array math. Implement tit-for-tat, hawk, dove, utility and opportunist agents with array operations over the whole batch (compare, score, argmax with mask), never loops over countries.
6. Small networks, shared weights. One network per policy group with country-identity and personality inputs, rather than one network per country. This is more modular and faster.
7. Lazy explanations. Only compute explainer output for the countries the player is currently looking at, and only when the advisor panel requests it.
8. Constraint filter last and vectorized. One batched pass over all proposed actions.
9. Keep interfaces coarse. A call crosses an interface once per turn per policy group, not once per country per action slot.
10. Avoid deep indirection in the hot path. A thin registry lookup at startup is fine; dynamic dispatch inside the inner loop is not. Resolve every component at scenario load, then run a fixed pipeline.

Inference-time optimization options (adopt only after profiling shows a need):

| Technique | When it helps | Caution |
|---|---|---|
| In-process JAX inference (default) | No export step; `jit`/`vmap` batching matches training | Keep the compiled policy tied to a schema version |
| Optional ONNX export, run with ONNX Runtime | Portable CPU inference without the JAX runtime in the game build | Keep the export tied to a schema version; benchmark before committing |
| Int8 quantization | Reduces model size; typical speedups for small models are reported around 1.5x to 3x | For very small networks on CPUs without int8 dot-product instructions, the gain can be minimal, so benchmark on target hardware before committing. Static quantization needs calibration data; dynamic quantization is simpler but adds some runtime overhead |
| Thread tuning in the inference runtime | Tiny networks often run best with few threads | Benchmark single-thread vs multi-thread; threading overhead can exceed the work |
| JAX compilation (`jit`/XLA) | Faster training loops and batched inference | Verify masking logic under `jit`/`vmap` |
| Compiled numeric loops for any remaining non-JAX engine code (for example Numba) | Hot loops that cannot be expressed as array operations | Use only after profiling; keep a plain reference implementation for correctness tests |
| Policy distillation | Shrinks a large trained policy or a league ensemble into one small network | Re-run the evaluation suite on the distilled model |

### 7.6 Contract tests for every agent

Any new agent or component must pass the same automated suite before it
enters the registry:

| Test | Checks |
|---|---|
| Mask respect | Over many random states, the agent never outputs an action the mask forbids |
| Determinism | Same seed and inputs give identical actions |
| Batch invariance | Deciding for a batch gives the same results as deciding one country at a time |
| Shape and schema check | Handles maximum and minimum country counts with padding; rejects mismatched schema versions |
| Swap test | Replacing it with another agent type requires no engine, controller, or UI change |
| Latency test | Meets its share of the budget in `docs/parameters.md` (Per-component latency budget) on reference hardware |
| No-leak test | Does not read engine state outside its observation (guards against accidental cheating) |
| Constraint test | After the filter, every action satisfies the game's hard rules |

#### 7.6.1 Test specifications

Every test is parametrized over all registered AI decision cores.
`decision.learned` and `decision.hybrid` join once a checkpoint exists.

| ID | File under `tests/` | Setup | Action | Pass condition |
|---|---|---|---|---|
| AG-01 Mask respect | `property/test_agent_mask.py` | `PROPERTY_STATES` random states and masks, including all-illegal except `do_nothing` | Decide | Every non-`do_nothing` slot and every accept maps to a true mask flag |
| AG-02 Determinism | `regression/test_agent_determinism.py` | Fixed seed and stored observations | Decide twice, in two processes | Byte-identical actions |
| AG-03 Batch invariance | `property/test_agent_batch.py` | A batch of games and actors | Decide batched, then one actor at a time with the same keys | Equal actions |
| AG-04 Shape and schema | `unit/test_agent_schema.py` | Fewest and most actors and sectors allowed; one wrong schema version | Load and decide | Output shapes match action v1; padded entries never targeted; wrong version raises a clear error |
| AG-05 Swap | `unit/test_agent_swap.py` | The example scenario | Replace one actor's core by config only; run an episode | Episode completes with no code change |
| AG-06 Latency | `unit/test_agent_latency.py` (marker `perf`) | Full-size game, warm `jit` | Time decision, decode and filter | Each stage within its budget in `parameters.md` 4.3 |
| AG-07 No-leak | `property/test_agent_noleak.py` | Two engine states with identical observations and different hidden state (other actors' reserves, political capital, personality, RNG) | Decide on both | Identical actions; agent modules import nothing from the engine |
| AG-08 Constraint | `property/test_agent_constraints.py` | Low political capital and reserves, random raw scores | Filter | Slot count within budget, total cost affordable, no cell changed twice, no tariff above ceiling or below zero |

| AG-09 Flow decoding | `unit/test_agent_flows.py` | Known raw flows with rest of world and unequal GDPs | Encode, then decode in perception | Raw flows and `x`, `m` shares recovered for unclipped cells |

Extra behaviour checks per classical core (`unit/test_classical_cores.py`,
noise off):

| Core | Scenario | Expected |
|---|---|---|
| Tit-for-tat | Partner raises; `retaliation_proportion` 1 | Mirror retaliation against that partner |
| Tit-for-tat | Partner raises; `retaliation_proportion` 0 | No retaliation |
| Hawk | No provocation, one large import share, high aggression | Pre-emptive raise on that cell |
| Dove | Hit below the provocation threshold | No retaliation |
| Utility | Every option scores below `CORE_SCORE_MIN` | All slots `do_nothing` |
| Opportunist | No third-country tariff above baseline and no hit | All slots `do_nothing` |
| Opportunist | Third-country tariff and export gain above the minimum | Deal proposal or subsidy in that sector |

### 7.7 Extension recipes

| To add... | Steps | What must not change |
|---|---|---|
| A new agent personality or strategy | 1) Define its parameters. 2) Register a decision core. 3) Add a composition entry in config. 4) Run the contract tests. 5) Add it to the league and evaluation suite | Engine, controller, UI |
| A new component (for example a better memory) | 1) Implement to the component contract. 2) Register it. 3) Select it in config for one test country. 4) Run ablation against the old one | Other components, schemas |
| A new action type | 1) Bump the action schema version. 2) Add the action to the engine's validator and mask builder. 3) Update decoders. 4) Retrain or fine-tune learned agents; classical agents opt in explicitly | Old agents keep working on the old schema until migrated |
| A new country or sector | 1) Add to world config within the maximum shapes. 2) Provide baseline data. 3) Rerun calibration checks | Agent code (shapes already padded) |
| A new reward term | 1) Register a named term with a weight. 2) Log it separately. 3) Re-evaluate behavior dashboards | Agent interfaces |
| A new data source | 1) Add a loader and a concordance table. 2) Update `docs/data.md` (provenance). 3) Rebuild baseline config | Engine logic |

### 7.8 Anti-patterns to avoid

- One giant agent class with `if agent_type == ...` branches.
- Per-country Python objects holding state that the engine also needs.
- Components reaching into engine internals "just this once".
- Hidden global randomness (breaks reproducibility and batch invariance).
- Network architectures that bake in a fixed country count with no padding strategy.
- Explanation code mixed into the decision path.
- Saving models without a model card.

## 8. Open decisions

Open decisions for agents (bridge protocol, Hard/Expert checkpoint,
spectator scope, per-actor personality values) are tracked only in
`docs/questions.md`, the single open-decision tracker. Do not keep a
second list here.

## 9. Human-agent handoff

This defines message contents only. Transport and process model belong to
the presentation owner. Messages are JSON and carry the same observation and
mask an AI actor gets: this actor's row of `own`, `relations` and `history`,
plus `public`, `global` and `validity`. Godot never computes outcomes.

**Controller to Godot, once per turn (`turn_state`)**

| Field | Contents |
|---|---|
| `type`, `schemas`, `turn`, `actor_id` | Message type, schema versions, turn number, the human's actor |
| `legend` | Ordered actor ids, sector ids, action types, tiers, modes, blocs (maps array indices to names) |
| `observation` | Fields of observation v1 as nested arrays, raw units plus normalization constants |
| `mask` | Flags, costs and action limit from mask v1 |
| `advisor` | Explainer output when the advisor is on, else null: per partner, estimated retaliation odds and export hit, from observable data only |
| `news` | Rule-generated events: `{event, actor_id, partner_id, sector_id, value}` |

The dashboard builds its time series from successive messages.

**Godot to controller (`submit_actions`)**

```json
{
  "type": "submit_actions",
  "schemas": {"observation": 1, "mask": 1, "action": 1},
  "turn": 3,
  "actor_id": "MEX",
  "slots": [
    {"type": "propose_deal", "partner": "CAN", "sector": "S1"}
  ],
  "deal_responses": [
    {"partner": "USA", "sector": "S3", "accept": true}
  ]
}
```

- Omitted slots are `do_nothing`; fields a type does not read are omitted.
- Unanswered offers are rejected when the turn closes.

**Controller reply:** `{"type": "ack", "turn": 3}` or
`{"type": "reject", "turn": 3, "slot": 0, "reason": "..."}`. A wrong turn,
wrong schema version, illegal choice or unaffordable set rejects the whole
submission. Unlike AI output, human actions are never silently replaced.

In spectator mode, `turn_state` is sent and no submission is expected.

## 10. Layer 2 personality and lobbying values

Per-actor values are in `configs/agents/personalities.yaml` (the config home
named by `docs/parameters.md`, Personality parameters).

- Inputs: the interim tiers and sector composition in `docs/selected.md`
  (Layer 1 profile input). Sector composition is a plausibility check only.
- Method: `aggression` and `risk_tolerance` follow market size and fall with
  dependence on one partner. `deal_seeking` rises with dependence; the EU's is
  authored higher than that rule gives. `patience`, `retaliation_proportion`
  and `trust_decay` are authored judgement.
- Lobbying follows the shape in `game_mechanics.md` 5.6.
- `sector_priority` is derived from lobbying, so it is not authored twice.
- Version 1 treats leader hawkishness and personality `aggression` as one
  value.
- Values are **provisional** until computed Layer 1 profiles replace the
  interim tiers. A sixth sector would need a new lobbying entry and
  renormalization.
- These are stylized game settings, not judgements about real governments
  (`docs/selected.md`).
