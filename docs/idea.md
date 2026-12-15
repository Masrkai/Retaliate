# AI Geopolitical Strategy Simulator: Project Blueprint

Subject: AI based programming (classical agents, neural networks, training; no LLMs)

Description: An interactive game or tool where you act as a world leader and use artificial intelligence to test how countries react to your decisions.

Focus: Trade wars. As world leader, you set tariffs, retaliate, negotiate deals and subsidize industries, and AI-controlled trading partners react.

Document status: Planning and design reference. Contains no code by design. Values marked *(target)* or *(starting point)* are proposals to validate, not measured facts.

## 1. Executive summary

The project is a small, focused, multi-agent economic game. One human player controls a country (or bloc). The other countries are AI agents. Each turn, every agent sets tariffs, retaliates, offers deals, or subsidizes industries. A simplified trade-economics engine then computes how trade flows, prices, jobs, tariff revenue, and political approval change.

There is no free-text diplomacy. The only "communication" is the set of structured trade actions themselves (a tariff hike is the message). This keeps the system cheap to run and deterministic to test, and it can be trained entirely with reinforcement learning.

The recommended build is a hybrid:

| Layer | Technique | Purpose |
|---|---|---|
| Economic engine | Elasticity-based trade model with tariff matrices | Turns tariff decisions into trade, price, welfare, and approval changes |
| Classical agents | Tit-for-tat, hawk, dove, protectionist, free-trader, utility-based | Believable baselines; training opponents; fallback behavior |
| Learned agents | Multi-agent RL (PPO-family, shared parameters) | Adaptive, non-scripted tariff strategies |
| Benchmark | Closed-form or numerically computed Nash/optimal tariffs for 2-country cases | Ground truth to test whether learned agents behave sensibly |
| Advisor | Templated sentences filled with model outputs | Makes the AI's reasoning visible without any language model |

Trade wars are a well-studied retaliation game with public data and published models, so results can be checked against the economics literature. The state is small (hundreds of numbers, not thousands) and the action space is bounded.

## 2. Scope

### 2.1 In scope

- 6 to 10 countries or blocs (for example US, China, EU, Japan, India, Mexico, Canada, Brazil).
- 4 to 6 sectors (for example agriculture, energy, autos/transport, electronics, general manufacturing).
- One turn = one quarter. Tariffs take effect with a one-turn lag; episodes run 20 to 40 turns (5 to 10 years).
- Single player vs AI, plus a headless mode for training and batch experiments.
- Scenario presets (for example "bilateral escalation", "tariff on one sector", "multi-front trade war") and a sandbox mode.

### 2.2 Out of scope (this version)

- Military, covert, and nuclear actions; alliances and security treaties.
- Regime stability, unrest, and refugee modeling (replaced by a single approval meter).
- Large event catalog (replaced by three or four trade shocks).
- Fog of war and diplomatic signals.
- Conflict datasets (COW, UCDP, ACLED, GDELT, SIPRI).
- LLMs of any kind.
- Claims of real-world forecasting accuracy. This is a game and exploration tool; the UI should say so.

### 2.3 Scope compared with the full geopolitical simulator

| Area | Full geopolitical version | Trade-war focus |
|---|---|---|
| Countries | 12 to 20, expandable to ~40 | 6 to 10 |
| State variables | 25 to 40 per country | About 10 to 12 per country plus tariff/trade matrices |
| Actions | Economic, military, diplomatic, covert, domestic, signals | Tariffs, retaliation, deals, exemptions, subsidies, disputes, bloc membership |
| World engine | Rules and event resolution | Compact elasticity-based trade-economics model |
| Neural encoder | Graph neural network (PyG) | Small MLP or light attention over countries; GNN optional later |
| Data | COW, UCDP, ACLED, GDELT, SIPRI, World Bank, Polity | Tariff data, bilateral trade flows, optional input-output tables |
| Supervised predictors | Neural outcome predictors on conflict data | Replaced by the elasticity model (neural predictor deferred) |
| Opponent-style model | Included | Deferred |
| Training | Self-play plus league (8 to 32 policies) | Self-play plus small league (8 to 16 policies) |
| Hardware | GPU plus many CPU cores | Laptop CPU is enough for most work |

## 3. System architecture

```mermaid
flowchart TB
    subgraph PRES["Presentation Layer"]
        direction LR
        P1["Tariff heat-map"]
        P2["Decision panel"]
        P3["Advisor panel"]
        P4["News feed"]
        P5["Stats dashboard"]
    end

    subgraph CTRL["Game Controller"]
        direction LR
        C1["Turn manager"]
        C2["Save / load"]
        C3["Scenario loader"]
        C4["Replay recorder"]
    end

    subgraph ENGINE["Trade Engine"]
        direction TB
        W1["State store: tariff matrix, trade-flow matrix, country stats"]
        W2["Action validator and masks"]
        W3["Tariff pass-through and trade response"]
        W4["Welfare, revenue, approval update"]
        W5["Shock generator (seeded RNG)"]
        W6["Reward and metrics"]
        W1 --> W2 --> W3 --> W4 --> W5 --> W6
        W6 -. "next turn state" .-> W1
    end

    subgraph AGENTS["Agent Layer"]
        direction TB
        A1["Classical agents<br/>tit-for-tat, hawk, dove, utility"]
        A2["Learned policy agents<br/>MLP or light attention, policy + value heads"]
        A3["Advisor<br/>templated sentences from model outputs"]
        A4["Inference runtime<br/>ONNX / TorchScript"]
        A2 --> A4
        A4 --> A3
    end

    subgraph OFFLINE["Data and Training Pipeline (offline)"]
        direction LR
        D1["Tariff and trade data ingest"] --> D2["Cleaning and harmonization"]
        D2 --> D3["Baseline calibration"]
        D3 --> D4["Behavior cloning from classical agents"]
        D4 --> D5["MARL self-play"]
        D5 --> D6["League and evaluation"]
        D6 --> D7["Export"]
    end

    PRES -->|"player actions"| CTRL
    PRES <-->|"API / event stream"| CTRL
    CTRL -->|"orchestrates turn"| ENGINE
    ENGINE -->|"observations + legality masks"| AGENTS
    AGENTS -->|"chosen actions"| ENGINE

    D7 -->|"exported models"| A4
    ENGINE -.->|"headless rollouts"| D5
    A1 -.->|"baseline opponents"| D6
```

Key separation: the Trade Engine knows nothing about how agents decide. Agents see an observation and a legality mask and return an action. A classical agent and a neural agent are interchangeable. Section 8 covers how agents are assembled from swappable components.

### 3.1 Turn lifecycle

```mermaid
flowchart LR
    T1["1. Build observations"] --> T2["2. Collect actions<br/>(AI + player, simultaneous)"]
    T2 --> T3["3. Validate and mask"]
    T3 --> T4["4. Apply tariff changes<br/>(effective next turn)"]
    T4 --> T5["5. Compute trade response,<br/>prices, revenue"]
    T5 --> T6["6. Update welfare<br/>and approval"]
    T6 --> T7["7. Fire shocks"]
    T7 --> T8["8. Reward, metrics,<br/>replay log"]
    T8 --> T1
```

All agents act simultaneously so no one can react to a move made the same quarter. Tariff changes chosen this turn apply next turn, which models implementation lag and gives retaliation a natural rhythm.

## 4. Proposed project layout

```text
tradewar/
├── README.md
├── docs/
│   ├── design/            # this blueprint, architecture decision records
│   ├── data_dictionary/   # every variable: unit, range, source
│   └── balance_notes/
├── configs/
│   ├── world/             # countries, sectors, baseline tariffs and flows
│   ├── scenarios/
│   ├── agents/            # personalities, network sizes
│   └── training/
├── data/
│   ├── raw/               # untouched downloads
│   ├── processed/
│   └── features/
├── src/tradewar/
│   ├── engine/            # state, trade response, welfare, shocks, rewards
│   ├── actions/           # action vocabulary, validators, masks
│   ├── agents/
│   │   ├── interfaces/    # observation, mask, action, agent contracts and schema versions
│   │   ├── components/    # perception, memory, personality, decoders, constraint filters, explainers
│   │   ├── classical/     # decision cores: tit-for-tat, hawk, dove, utility
│   │   ├── learned/       # decision cores: neural policies, inference wrappers
│   │   └── registry/      # name-to-builder lookup, config composition, model cards
│   ├── envs/              # multi-agent environment wrapper
│   ├── training/          # RL loops, league manager, evaluation
│   ├── benchmark/         # two-country Nash / optimal-tariff checks
│   ├── game/              # turn controller, save/load, replay
│   ├── advisor/           # templated explanations
│   ├── api/
│   └── ui/
├── tests/
│   ├── unit/
│   ├── property/          # invariants
│   ├── regression/        # fixed-seed replays
│   └── balance/           # automated tournaments
├── experiments/
├── models/
└── tools/                 # data fetchers, config validators, profilers
```

## 5. World model

### 5.1 Core data structures

| Structure | Shape (conceptually) | Meaning |
|---|---|---|
| Tariff matrix | importer × exporter × sector | Current applied tariff rate |
| Trade-flow matrix | importer × exporter × sector | Bilateral trade value |
| Country stats | country × variable | See 5.2 |
| Bloc membership | country × bloc | Preferential-tariff groups |
| Global state | few scalars | Commodity price index, world demand index, active shocks |

With 8 countries and 5 sectors, each matrix has about 280 cells (8 × 7 × 5). The whole world fits comfortably in small arrays.

### 5.2 Country variables (about 10 to 12)

| Group | Variables | Notes |
|---|---|---|
| Economy | GDP, growth rate, price level, trade openness | Normalized |
| Sectors | Output share and employment share per sector | Drives winners and losers |
| Fiscal | Tariff revenue, reserves | Revenue is a tariff payoff |
| Politics | Approval, sector lobbying pressure, leader hawkishness | Approval is the single political meter |
| Reputation | Deal credibility | Slow-moving; hurt by broken deals |

### 5.3 Economic engine (conceptual, no formulas needed to start)

1. Price effect: a tariff raises the landed price of the imported good by roughly the tariff rate, partly absorbed by the exporter and partly passed to the importer's buyers (pass-through is a tunable parameter).
2. Trade response: import volumes fall in proportion to the price rise, scaled by a sector-specific trade elasticity. Some demand shifts to other suppliers or to domestic production (substitution).
3. Input-cost effect: tariffs on intermediate goods raise producers' costs downstream. Research on trade wars and global value chains shows these supply-chain links can make protection hurt the protecting country's own producers. Include a simple version: each sector has an "imported input share".
4. Welfare: change in consumer purchasing power, plus producer gains or losses by sector, plus tariff revenue.
5. Approval: a function of consumer price change, employment change in each sector (weighted by that sector's lobbying power), and optionally nationalism or "win" effects from retaliation.
6. Retaliation dynamics: nothing is hard-coded; retaliation emerges from agent decisions.
7. Third-country effects: trade diversion. When country A and B fight, C may gain exports to both.

Modeling approach: published trade-war studies commonly use computable general-equilibrium or structural-gravity models, and many solve them *in changes* relative to a baseline to reduce data needs. Your in-game version should be a reduced-form simplification of that idea: start from baseline flows and tariffs, apply elasticity-driven changes, and keep every formula inspectable. Do not attempt a full CGE model in version 1.

### 5.4 Shocks (keep to three or four)

Commodity price spike, supply-chain disruption in one sector, currency swing that changes import prices, and a demand slump. Each has trigger odds that depend on state, an effect size, and a cooldown. Roughly one shock every 8 to 12 turns *(starting point)*.

## 6. Action space

Actions are discrete, factored, and masked.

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

- 3 to 4 actions per country per turn. Bounds compute and models limited attention.
- Legality mask every turn: for example you cannot raise a tariff above a ceiling, cannot cut below zero, cannot retaliate against a partner who did not act, cannot join a bloc you are not eligible for.
- Costs: every action costs political capital and/or revenue, and has reputational side effects.
- Tier-based magnitudes keep the action count small and balance simple.

## 7. Agent design

### 7.1 Classical agents (build first)

| Agent | Behavior |
|---|---|
| Tit-for-tat | Mirrors the partner's last tariff action, with an optional forgiveness rate |
| Hawk / protectionist | Raises tariffs preemptively on sectors with high imports; reluctant to deal |
| Dove / free-trader | Cuts tariffs, accepts deals, retaliates only under heavy provocation |
| Utility-based | Scores legal actions by weighted goals (welfare, approval, revenue, sector protection) with noise |
| Opportunist | Exploits trade diversion; stays neutral until a clear gain appears |
| Personality parameters | Aggression, patience, retaliation proportion, deal-seeking, sector priorities layered on any type |

These make the game playable before any training and serve as training opponents and evaluation baselines.

### 7.2 Learned agents

- Inputs: the country's own stats, its row and column of the tariff and trade matrices, a short history of partners' recent actions, the personality vector, global state.
- Network: a small MLP (about 128 to 256 hidden units) or a light attention layer over partner countries so the model handles varying partners cleanly. A graph network is unnecessary at this size; revisit if you expand to many countries.
- Outputs: a factored policy (action type, then partner, then sector, then tier) with masking, plus a value estimate.
- Parameter sharing: one network, with a country-identity embedding and personality vector as inputs.
- Optional auxiliary target: predict partners' next action to speed learning.

### 7.3 Benchmark agents (for validation only)

For a two-country, one-sector version of the game, compute the optimal or Nash-equilibrium tariff combination using standard methods. Trade-war research does exactly this: it calibrates a model to observed flows and tariffs and then solves for optimal unilateral and Nash tariffs. Use these results to test that learned agents (a) discover the retaliation spiral, (b) converge near the benchmark, and (c) respond correctly when you change elasticities or country size.

### 7.4 Deferred

- Opponent-style model of the human player.
- Supervised neural predictors on historical data.
- Graph neural network encoder.
- Diplomatic signals and negotiation channel.

## 8. Modular agent architecture and optimization

Goal: any country's decision-maker can be swapped, upgraded, or recombined without touching the trade engine, the UI, or the training loop, and the whole agent layer stays fast enough for the latency budgets in Section 13.

These two goals pull against each other (more abstraction usually means more overhead), so the rule is: make interfaces coarse and batch-level, make internals swappable and configuration-driven, and keep the hot path as plain array math.

### 8.1 Design principles

1. Composition over inheritance. An agent is a small assembly of replaceable components, not a deep class hierarchy.
2. Contracts between components. Components talk through fixed, versioned data schemas (observation, mask, action). If two components honor the same schema, they are interchangeable.
3. Batch-first. Every component processes *all countries in all parallel games at once*. No per-country function calls inside the hot loop.
4. Configuration-driven assembly. Which components make up a given country's agent is declared in config files, not code.
5. One engine, many agents. The engine never branches on agent type. It only sees observations out and actions in.
6. Pay for explanation only when used. Explanations and logging are optional hooks that cost nothing when switched off.
7. Everything seeded and versioned. Each agent has its own random stream and every artifact carries a schema version.

### 8.2 Anatomy of an agent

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
| Perception | Turn the raw observation into features (own stats, tariff row/column, partner summaries) | Identity pass-through; hand-built features; learned encoder | Shared across agents where possible (see 8.5) |
| Memory | Summarize recent turns (partners' last actions, trend flags) | Fixed history window; exponential averages; small recurrent unit | Keep state as arrays so it batches |
| Personality | Supply the aggression, patience, retaliation and sector-priority vector | Static config values; randomized per episode; learned embedding | One vector format for classical and neural agents |
| Decision core | Choose an action preference given features, personality and mask | Tit-for-tat; hawk; dove; utility scorer; neural policy; blended hybrid | The main swap point |
| Action decoder | Convert factored outputs (type, partner, sector, tier) into a concrete action | One decoder per action schema version | Same decoder serves every decision core |
| Constraint filter | Enforce hard rules after the decision (tariff ceilings, action budget, cooldowns) | Rule set from config | Final safety net; keeps learned agents inside the game's rules |
| Explainer | Produce data for the advisor panel (top factors, estimated retaliation odds) | None; feature-attribution summaries; rule traces | Off by default in training; on for the player's trading partners |
| Learner | Update parameters from experience | PPO; behavior cloning; none (classical agents) | Lives outside the inference path, so exported agents never carry training code |

### 8.3 Contracts (schemas) every component must honor

| Contract | Contents | Rules |
|---|---|---|
| Observation schema | Named fields, fixed shapes, data types, normalization constants, schema version | Fixed maximum number of countries and sectors; smaller scenarios are padded and masked so shapes never change |
| Mask schema | One legality flag per factored action choice | Produced by the engine only; agents may never override it |
| Action schema | Action type, partner, sector, tier, per-turn action slots | Same shape for classical and neural agents |
| Agent capabilities | Initialize for an episode; decide for a whole batch; explain a decision (optional); save and load state; report schema versions it supports | Coarse, batch-level operations only |
| Model card | Observation and action schema versions, training config hash, seeds, evaluation ratings, creation date | Required for every saved model; checked when loading |

Compatibility rule: loading a model whose schema version does not match the engine's must fail loudly with a clear message. Never silently reshape or truncate inputs.

### 8.4 Registry and configuration

- Agent registry: every agent type and component registers itself under a unique name. Config files refer only to names, so adding a new type never requires editing the engine or the controller.
- Layered configuration: base defaults, then scenario overrides, then per-country overrides, then personality overrides. Later layers win; every layer is validated against a schema.
- Composition table in config: for each country, list which perception, memory, decision core, decoder, filter and explainer to use, plus personality values and an optional checkpoint reference.
- Policy groups: countries that share the same decision core and checkpoint form a *policy group* (see 8.5).
- Hot swap in the game: difficulty levels and "AI personality" choices are just alternative composition entries, selectable at scenario start without code changes.

| Level | Example composition |
|---|---|
| Easy | Free-trader decision core, no memory, no hybrid |
| Normal | Utility decision core with personality noise |
| Hard | Learned policy from the league, memory on |
| Expert | Learned policy blended with tit-for-tat fallback |

### 8.5 Making it fast while staying modular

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
3. Fixed shapes everywhere. Pad to the maximum country and sector counts and rely on masks. Fixed shapes avoid reallocation and make export to inference runtimes straightforward.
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
| Export to ONNX and run with ONNX Runtime | Fast, portable CPU inference; removes training dependencies from the game build | Keep the export tied to a schema version |
| Int8 quantization | Reduces model size; typical speedups for small models are reported around 1.5x to 3x | For very small networks on CPUs without int8 dot-product instructions, the gain can be minimal, so benchmark on target hardware before committing. Static quantization needs calibration data; dynamic quantization is simpler but adds some runtime overhead |
| Thread tuning in the inference runtime | Tiny networks often run best with few threads | Benchmark single-thread vs multi-thread; threading overhead can exceed the work |
| Graph compilation of the training model (for example PyTorch compilation features) | Faster training loops | Verify support for your library version and for masking logic |
| Compiled numeric loops (for example Numba) for any remaining non-vectorizable engine code | Hot loops that cannot be expressed as array operations | Use only after profiling; keep a plain reference implementation for correctness tests |
| Policy distillation | Shrinks a large trained policy or a league ensemble into one small network | Re-run the evaluation suite on the distilled model |

### 8.6 Per-component latency budget *(target, interactive play)*

Budgets sum to the 100 ms typical turn target in Section 13. Measure and revise.

| Stage | Budget |
|---|---|
| Observation build and shared feature cache | 10 ms |
| Memory update | 5 ms |
| Decision cores (all policy groups) | 25 ms |
| Action decode and constraint filter | 5 ms |
| Trade engine update | 30 ms |
| Explainer (only on request) | 10 ms |
| Reward, metrics, replay logging | 10 ms |
| Reserve | 5 ms |

Each stage reports its own timing in a debug mode so regressions are traceable to a single component.

### 8.7 Training-time modularity

- The league manager treats every opponent as a registry entry: a classical agent, a checkpoint, or an exploiter. It never needs to know the internals.
- Learner components attach only in training builds. Exported agents contain perception, memory, decision core, decoder and filter only.
- Reward components are modular too: each is a named, individually weighted term, logged separately, so adding or removing a term never changes agent code.
- Experiment configs reference agents by registry name and version, so any run can be reproduced exactly.
- Ablation harness: swap one component (for example memory off, or personality fixed) and rerun the evaluation suite to measure its contribution.

### 8.8 Contract tests for every agent

Any new agent or component must pass the same automated suite before it enters the registry:

| Test | Checks |
|---|---|
| Mask respect | Over many random states, the agent never outputs an action the mask forbids |
| Determinism | Same seed and inputs give identical actions |
| Batch invariance | Deciding for a batch gives the same results as deciding one country at a time |
| Shape and schema check | Handles maximum and minimum country counts with padding; rejects mismatched schema versions |
| Swap test | Replacing it with another agent type requires no engine, controller, or UI change |
| Latency test | Meets its share of the budget in 8.6 on reference hardware |
| No-leak test | Does not read engine state outside its observation (guards against accidental cheating) |
| Constraint test | After the filter, every action satisfies the game's hard rules |

### 8.9 Extension recipes

| To add... | Steps | What must not change |
|---|---|---|
| A new agent personality or strategy | 1) Define its parameters. 2) Register a decision core. 3) Add a composition entry in config. 4) Run the contract tests. 5) Add it to the league and evaluation suite | Engine, controller, UI |
| A new component (for example a better memory) | 1) Implement to the component contract. 2) Register it. 3) Select it in config for one test country. 4) Run ablation against the old one | Other components, schemas |
| A new action type | 1) Bump the action schema version. 2) Add the action to the engine's validator and mask builder. 3) Update decoders. 4) Retrain or fine-tune learned agents; classical agents opt in explicitly | Old agents keep working on the old schema until migrated |
| A new country or sector | 1) Add to world config within the maximum shapes. 2) Provide baseline data. 3) Rerun calibration checks | Agent code (shapes already padded) |
| A new reward term | 1) Register a named term with a weight. 2) Log it separately. 3) Re-evaluate behavior dashboards | Agent interfaces |
| A new data source | 1) Add a loader and a concordance table. 2) Update the data dictionary. 3) Rebuild baseline config | Engine logic |

### 8.10 Anti-patterns to avoid

- One giant agent class with `if agent_type == ...` branches.
- Per-country Python objects holding state that the engine also needs.
- Components reaching into engine internals "just this once".
- Hidden global randomness (breaks reproducibility and batch invariance).
- Network architectures that bake in a fixed country count with no padding strategy.
- Explanation code mixed into the decision path.
- Saving models without a model card.

## 9. Reward design

Reward is the highest-risk design element because agents will exploit whatever it measures.

| Component | Signal |
|---|---|
| Welfare | Consumer purchasing power, producer gains, tariff revenue |
| Approval | Political survivability of the leader |
| Sector protection | Employment change in lobbying-weighted sectors |
| Penalty: world trade collapse | Shared negative reward if global trade volume falls below a threshold |
| Penalty: reputation | Broken deals and erratic tariff reversals |

Guardrails:

- Log reward by component; investigate any agent whose score comes from one component only.
- A very high discount factor is not needed here; episodes are short (20 to 40 turns).
- Include the shared world-trade penalty so agents do not treat total trade collapse as acceptable.
- Check for degenerate strategies: maximum tariffs on everything, or zero action forever. If either is optimal, the engine's costs or elasticities need rebalancing.
- Evaluate behavior, not just score: average tariff levels, retaliation frequency, deal counts, trade volume over time.

## 10. Training pipeline

| Phase | Goal | Method |
|---|---|---|
| 0. Engine validation | Dynamics look sensible | Classical vs classical; compare against literature qualitatively |
| 1. Benchmark check | Engine and agents agree with theory | Two-country Nash comparison |
| 2. Behavior cloning | Warm start | Imitate classical agents |
| 3. Self-play RL | Improve beyond scripts | PPO-family, shared parameters, action masking |
| 4. Small league | Robustness | Population of past checkpoints plus classical agents plus one or two exploiter agents |
| 5. Export | Fast inference | Distill or export to ONNX |

Research shows that agents trained only against themselves can get stuck in local optima and generalize poorly, while robustness tends to grow with the size of the opponent population. Even a small league (8 to 16 policies mixing classical agents, old checkpoints and exploiters) is worthwhile.

Evaluation:

- Round-robin of learned vs each classical agent, averaged over many seeds.
- Rating system across the population (Elo or TrueSkill style).
- Periodic exploiter test: train a new agent against a frozen one; if it wins easily, the frozen agent is brittle.
- Behavior dashboard (see Section 9).
- Qualitative literature checks, for example: does adding retaliation reduce world income and the retaliating country's exports in your engine, as published studies find?

## 11. Data sources and preprocessing

Real data initializes and calibrates the game and does not need to be exact. A first version can run on stylized, fictional numbers and load real data afterward.

| Need | Source | Notes |
|---|---|---|
| Applied tariffs by partner and sector | WITS / TRAINS (UNCTAD) | Coverage and recency are limited; one 2025 study notes TRAINS tariff data end at 2023 and that WITS omits tariffs imposed through trade disputes |
| More detailed bilateral tariffs | CEPII MAcMap-HS6 or ITC MacMap | Used in recent trade-war studies as a more complete alternative |
| Bilateral trade flows | CEPII BACI or UN Comtrade | BACI is a harmonized version of Comtrade data |
| Input-output structure (optional) | OECD ICIO / TiVA tables | For supply-chain linkages; calibrate the "imported input share" |
| Full CGE calibration (optional, advanced) | GTAP | Standard in the field but licensed; check access and terms |
| Macro basics | World Bank WDI | GDP, openness |

Preprocessing rules:

1. Aggregate product-level data to your 4 to 6 sectors using a documented concordance table.
2. Harmonize country codes across sources; group countries into blocs where needed (for example EU as one actor).
3. Choose one baseline year and align everything to it; document gaps.
4. Normalize variables and store scaling parameters in config.
5. Provenance log: source, version, download date, and transformation for every file.
6. Check licenses for each dataset before public or commercial release.

## 12. Libraries and tooling

Pin versions at project start. Confirm supported Python versions per library; a recent stable Python (3.11 or 3.12) is a safe target.

| Purpose | Recommended | Notes |
|---|---|---|
| Deep learning | PyTorch | Standard |
| Multi-agent environment API | PettingZoo (Gymnasium conventions) | Standard multi-agent API; supports sequential and parallel stepping. Use parallel style because actions are simultaneous |
| Wrappers | SuperSuit | Normalization, stacking |
| MARL training | TorchRL / BenchMARL, or a small custom PPO loop | At this scale a compact custom loop is also reasonable |
| Numerics / data | NumPy, pandas (optionally Polars) | Array-based state |
| Experiment tracking | Weights & Biases, MLflow, or TensorBoard | |
| Config | Hydra or YAML plus schema validation | |
| Inference | ONNX Runtime | Fast CPU inference; benchmark quantization and thread settings on target hardware |
| Hot-path acceleration (optional) | PyTorch compilation features for training; Numba for numeric loops that cannot be vectorized | Adopt only after profiling; verify version support |
| Testing | pytest, Hypothesis | Property-based tests for invariants |
| Profiling | py-spy, cProfile | |
| Analysis plots | matplotlib / Plotly | |
| Front end | (a) Pygame or similar for a simple desktop UI, or (b) local web service plus browser front end for richer heat-maps | (b) suits tariff matrices and charts better |
| Packaging | uv or Poetry, optionally Docker | |

Optional / deferred: PyTorch Geometric (only if you later scale to many countries), JaxMARL (only if training speed becomes the bottleneck), Mesa (only for quick rule prototyping).

Hardware: a laptop CPU is sufficient for development, play, and most training. A single consumer GPU helps once you scale the league or network size, but is not required for version 1.

## 13. Performance requirements

All figures here are proposals; measure early and revise.

### 13.1 Interactive game

| Metric | Target |
|---|---|
| Full turn (AI decisions plus economic update) | Under 100 ms typical, under 300 ms worst case |
| UI responsiveness | Never blocked; compute in a background worker |
| Exported model size | A few MB total |
| Scenario load | Under 2 s |
| Save/load | Under 1 s; saves store seed, config hash, and action history for exact replay |

### 13.2 Training and headless simulation

| Metric | Target |
|---|---|
| Environment throughput | Hundreds of thousands of country-steps per second per machine when vectorized |
| Episode length | 20 to 40 turns |
| Self-play training run | Minutes to a few hours on a laptop or workstation CPU |
| Reproducibility | Same seed and config gives identical trajectories |

### 13.3 Engineering practices

1. Store state as contiguous arrays (matrices), not per-country objects.
2. Vectorize across many parallel games.
3. Compute legality masks with array operations.
4. Keep the action budget at 3 to 4 per turn.
5. Profile first; add a CI test that fails on large throughput drops.
6. Train larger models, then export small ones for play.
7. Run agents per policy group on whole batches, and compute shared features once per turn (Section 8.5).

## 14. Parameters reference

### 14.1 Simulation

| Parameter | Starting point | Notes |
|---|---|---|
| Countries | 8 | 6 to 10 |
| Sectors | 5 | 4 to 6 |
| Turn length | 1 quarter | Fixed |
| Episode length | 20 to 40 turns | |
| Actions per turn | 3 to 4 | |
| Tariff tiers | 3 tiers (low / medium / high) | Define point increments in config |
| Tariff ceiling | Configurable (for example 100 percent) | Prevents absurd values |
| Implementation lag | 1 turn | |
| Tariff pass-through to prices | 0.5 to 1.0 | Calibrate; sector dependent |
| Trade elasticity per sector | Wide range from roughly 2 to 8 | Calibrate from literature; treat as *starting points only* |
| Imported-input share per sector | From input-output data or 0.1 to 0.5 | Drives supply-chain pain |
| Shock frequency | One per 8 to 12 turns | |
| History window for observations | 3 to 6 turns | |

### 14.2 Learning *(starting points; tune empirically)*

| Parameter | Range |
|---|---|
| Algorithm | PPO-family with parameter sharing |
| Learning rate | 1e-4 to 3e-4 |
| Discount (gamma) | 0.95 to 0.99 |
| GAE lambda | 0.9 to 0.97 |
| Clip range | 0.1 to 0.2 |
| Entropy bonus | 0.005 to 0.02, decayed |
| Update epochs | 3 to 6 |
| Parallel environments | 64 to 256 |
| Network width | 128 to 256 |
| League size | 8 to 16 policies |
| Evaluation seeds | 20 to 50 per reported result |

### 14.3 Personality parameters (per country, 0 to 1)

Aggression, retaliation proportion, patience, deal-seeking, risk tolerance, sector priorities (which sector the leader protects most), and trust decay. These feed classical agents as weights and learned agents as inputs.

## 15. Player experience

Screens:

1. Tariff heat-map: matrix view (importers by exporters) with sector filter; color by tariff level or by change.
2. Decision panel: choose action, partner, sector, tier; shows cost and expected effects.
3. Advisor panel: templated sentences filled with model outputs, such as "Retaliation from this partner is likely (estimated 70 percent); expected hit to your auto exports: moderate."
4. News feed: rule-generated headlines.
5. Dashboard: GDP, prices, tariff revenue, approval, sector employment, trade volume over time.
6. Replay and what-if: rewind to a turn and try a different tariff using the saved seed.

Modes:

- Scenario mode with win and lose conditions (for example "keep approval above X while reducing the trade deficit").
- Sandbox with adjustable AI aggressiveness.
- Spectator mode (AI vs AI), useful for demos and debugging.
- Difficulty by AI type (classical, learned, league-trained).

## 16. Testing and validation

| Test | Checks |
|---|---|
| Unit | Each formula, cost, and reward component |
| Property-based | Non-negative trade values, valid mask, tariffs within bounds, conservation checks |
| Determinism | Same seed, same trajectory |
| Regression replays | Stored games replay identically after refactors |
| Benchmark | Two-country game agrees with computed Nash/optimal tariffs within tolerance |
| Stylized-fact checks | Retaliation lowers trade and welfare for both sides; larger economies are hurt less by a bilateral war; third countries gain from diversion |
| Balance tournaments | Flag dominant or useless strategies |
| Performance | Throughput and latency budgets enforced in CI |
| Playtests | Human sessions to tune approval and difficulty |

## 17. Roadmap

| Milestone | Deliverable | Exit criterion |
|---|---|---|
| M0 | Data dictionary, config schema, agent interface contracts (Section 8), repo, CI | Variables, actions and schemas specified and versioned |
| M1 | Two-country, one-sector engine plus Nash benchmark | Engine matches benchmark behavior |
| M2 | 8-country, 5-sector engine with classical agents built as registered, batch-first components | Plausible, varied tariff-war dynamics without training; all agents pass the contract tests |
| M3 | Multi-agent environment wrapper with vectorization | Throughput target met |
| M4 | Behavior cloning and PPO self-play | Beats classical agents; no reward exploits |
| M5 | Small league and exploiter checks | Robust against varied opponents |
| M6 | Playable build: UI, advisor, scenarios, save/load | End-to-end play within latency budgets |
| M7 | Real-data calibration and balance pass | Baseline roughly matches real tariff and trade patterns |

A solo developer should treat M0 to M2 as a complete, shippable mini-project before adding learning.

## 18. Risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Reward exploitation | Degenerate strategies (all-max tariffs, or inaction) | Component logging, world-trade penalty, behavior audits |
| Oversimplified economics | Unrealistic outcomes | Stylized-fact tests; document simplifications; keep formulas inspectable |
| Parameter uncertainty (elasticities, pass-through) | Misleading results | Use ranges from the literature; run sensitivity sweeps; expose as adjustable difficulty parameters |
| Data gaps and recency | Stale baselines | Start with stylized worlds; document baseline year and limits |
| Dataset licensing (GTAP, others) | Blocks release | Check terms early; prefer open sources for public builds |
| Multi-agent training instability | Non-reproducible results | Many seeds, small league, fixed evaluation suite |
| Modularity overhead slows the hot path | Missed latency budgets | Batch-level interfaces, composition over inheritance, policy-group batching, per-component latency budgets and CI timing checks (Section 8) |
| Scope creep back to full geopolitics | Never ships | Keep deferred items on a separate list; require a milestone exit to add anything |
| Real-world sensitivity | Misread as a forecast or endorsement | Frame as a simulation; consider fictionalized country names for public release |

## 19. Technology decisions (summary)

1. Python + PyTorch; small MLP or light attention policy.
2. PettingZoo-style parallel environment with array-based state.
3. Classical agents first, then behavior cloning, then PPO-family MARL with parameter sharing, then a small league.
4. Elasticity-based reduced-form economic engine, validated against a two-country Nash benchmark.
5. Factored, masked, discrete actions with 3 to 4 actions per turn.
6. No free text: templated advisor sentences and rule-generated news.
7. ONNX Runtime for in-game inference.
8. Modular, batch-first agents: components (perception, memory, decision core, decoder, constraint filter, explainer) registered by name, composed in config, bound by versioned schemas, and run per policy group on whole batches (Section 8).
9. Expansion path: more countries, then a GNN encoder, then JAX acceleration, then richer data.

## 20. Deferred features (parking lot)

Opponent-style model; supervised neural predictors; GNN encoder; diplomatic signals; fog of war; currency and exchange-rate actions; financial sanctions; export controls; investment screening; full CGE calibration; non-trade geopolitics. Add one at a time, each behind its own milestone.

## 21. Sources consulted

Multi-agent learning and tooling:

- PettingZoo: <https://arxiv.org/abs/2009.14471> and <https://github.com/Farama-Foundation/PettingZoo>
- BenchMARL: <https://arxiv.org/abs/2312.01472>
- JaxMARL: <https://arxiv.org/abs/2311.10090>
- Reducing Exploitability with Population Based Training: <https://arxiv.org/abs/2208.05083>
- League training and PSRO in practice: <https://arxiv.org/abs/2305.09458>
- Population diversity in self-play: <https://arxiv.org/abs/2305.11476>
- No-Press Diplomacy (reference for structured multi-agent play without language): <https://arxiv.org/abs/1909.02128>

Trade-war modeling and data:

- IMF working paper on tariffs, retaliation and subsidies (model solved in changes; tit-for-tat results): <https://www.imf.org/-/media/files/publications/wp/2025/english/wpiea2025147.pdf.md>
- IMF working paper on a 2019 tariff scenario with sector-level retaliation: <https://www.imf.org/-/media/files/publications/wp/2019/wpiea2019143.pdf.md>
- VoxEU/CEPR column on the 2025 US trade war (MAcMap-HS6, BACI, WITS limits): <https://cepr.org/index.php/voxeu/columns/roaring-tariffs-global-impact-2025-us-trade-war>
- SMU analysis using TRAINS tariff data via WITS: <https://economics.smu.edu.sg/sites/economics.smu.edu.sg/files/trade-dashboard/TrumpII-tariff5feb25.pdf>
- Optimal and Nash tariffs in a calibrated US-China model: <https://arxiv.org/html/2411.15092v1>
- CEPII study on trade war and global value chains: <https://ageconsearch.umn.edu/record/333047/files/9677.pdf>
- CGE analysis of the 2025 trade war (GTAP 11, CEPII scenario): <https://link.springer.com/article/10.1007/s44282-026-00626-w>
- Gravity-model trade-war scenarios using WITS/Comtrade (ILO): <https://www.ilo.org/publications/advancing-green-trade-and-employment-under-global-uncertainty>

Inference optimization:

- Quantization behavior in small ONNX models (RTen documentation; speedups depend on hardware support): <https://docs.rs/crate/rten/latest/source/docs/quantization.md>
- Selective quantization tuning for ONNX models: <https://arxiv.org/abs/2507.12196>

*Library versions, dataset terms, and hardware figures change over time. Re-verify each before committing to a dependency.*
