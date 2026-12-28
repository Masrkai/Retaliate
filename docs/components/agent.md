# Agents: human player and AI opponents

Status: design reference for the trade-war simulator in `docs/setting1.md` and
the data-backed mechanics in `docs/components/game_mechanics.md`. This file
explains what an agent is in this project, the human and AI variants, which
architectures fit, and how difficulty is raised or lowered.

## 1. What counts as an agent

An agent is anything that maps an **observation** plus a **legality mask** to
an **action**, without the engine knowing how the choice was made. This is the
separation in `docs/setting1.md` (System architecture): the engine knows nothing about how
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
   free-text diplomacy and no LLM of any kind (`docs/setting1.md`, Scope).

In multi-agent RL terms, this is a parallel (simultaneous-action)
environment: every actor acts on the same turn, and tariff changes land
one turn later. Actor count and timing values: `docs/parameters.md`.

## 2. The human agent

The human is an agent whose decision core is the user interface, not code.

| Aspect | How it works |
|---|---|
| Decision core | The Godot presentation layer (screens canonical in `docs/components/visuals.md`, Screens and modes) |
| Observation delivery | Engine state is sent to Godot over the API/event stream sketched in `docs/setting1.md` (System architecture); the protocol itself is an open decision tracked in `docs/questions.md` |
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
learning (Roadmap in `docs/setting1.md`). This table is the canonical classical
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

M2 implementation (2026-12-24): all five cores are implemented as
batch-first registered functions in `src/tradewar/agents/classical.py`
(tit-for-tat mirrors incoming tariffs scaled by
`retaliation_proportion`; dove cuts and retaliates low only above a
heavy provocation threshold; opportunist acts only on a third-party war
in a sector it exports). Contracts (section 7.3) are implemented as
JSON-shaped dicts in `src/tradewar/agents/schemas.py` with the engine
as the only mask producer; personalities per actor are authored in
`configs/agents/classical_roster.json`. Difficulty presets defined so
far: easy (dove) and normal (utility); hard/expert need learned
policies and arrive at M4. Contract tests from section 7.6 are in
`tests/unit/test_classical_agents.py` (latency test deferred to the M3
JAX measurement). Deals are deferred past M2, so dove/utility
deal-seeking currently expresses as tariff cuts.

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
| VAE | Learns a distribution over data samples; state is already small, so compression buys little | Offline latent opponent/personality embedding - but opponent modelling is deferred (`docs/setting1.md`, Deferred features) |
| GAN | Needs a generator/discriminator game; adds instability over direct behavior cloning | GAIL-style adversarial imitation offline, if BC proves too brittle |
| Diffusion policy | Multiple denoising steps to emit a small discrete action, against the decision-core latency budget and model-size target in `docs/parameters.md` | Offline scenario/shock generation to diversify the league |
| LLM / any language model | Excluded by scope (`docs/setting1.md`, Scope); game has no free text, and templated advisor sentences replace it | None in this version |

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
| Decision core | Choose an action preference given features, personality and mask | Tit-for-tat; hawk; dove; utility scorer; neural policy; blended hybrid | The main swap point |
| Action decoder | Convert factored outputs (type, partner, sector, tier) into a concrete action | One decoder per action schema version | Same decoder serves every decision core |
| Constraint filter | Enforce hard rules after the decision (tariff ceilings, action budget, cooldowns) | Rule set from config | Final safety net; keeps learned agents inside the game's rules |
| Explainer | Produce data for the advisor panel (top factors, estimated retaliation odds) | None; feature-attribution summaries; rule traces | Off by default in training; on for the player's trading partners |
| Learner | Update parameters from experience | PPO; behavior cloning; none (classical agents) | Lives outside the inference path, so exported agents never carry training code |

### 7.3 Contracts (schemas) every component must honor

| Contract | Contents | Rules |
|---|---|---|
| Observation schema | Named fields, fixed shapes, data types, normalization constants, schema version | Fixed maximum number of countries and sectors; smaller scenarios are padded and masked so shapes never change |
| Mask schema | One legality flag per factored action choice | Produced by the engine only; agents may never override it |
| Action schema | Action type, partner, sector, tier, per-turn action slots | Same shape for classical and neural agents |
| Agent capabilities | Initialize for an episode; decide for a whole batch; explain a decision (optional); save and load state; report schema versions it supports | Coarse, batch-level operations only |
| Model card | Observation and action schema versions, training config hash, seeds, evaluation ratings, creation date | Required for every saved model; checked when loading |

Compatibility rule: loading a model whose schema version does not match
the engine's must fail loudly with a clear message. Never silently reshape
or truncate inputs.

### 7.4 Registry and configuration

- Agent registry: every agent type and component registers itself under a unique name. Config files refer only to names, so adding a new type never requires editing the engine or the controller.
- Layered configuration: base defaults, then scenario overrides, then per-country overrides, then personality overrides. Later layers win; every layer is validated against a schema.
- Composition table in config: for each country, list which perception, memory, decision core, decoder, filter and explainer to use, plus personality values and an optional checkpoint reference.
- Policy groups: countries that share the same decision core and checkpoint form a *policy group* (see 7.5).
- Hot swap in the game: difficulty levels and "AI personality" choices are just alternative composition entries, selectable at scenario start without code changes. The named levels are canonical in Section 5 of this file and are not restated here.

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
5. Classical agents as array math. Implement tit-for-tat, hawk, dove and utility agents with array operations over the whole batch (compare, score, argmax with mask), never loops over countries.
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
