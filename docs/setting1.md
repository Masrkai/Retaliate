# AI Geopolitical Strategy Simulator: Project Blueprint (index)

Subject: AI based programming (classical agents, neural networks, training; no LLMs)

Description: An interactive game or tool where you act as a world leader and use artificial intelligence to test how countries react to your decisions.

Focus: Trade wars. As world leader, you set tariffs, retaliate, negotiate deals and subsidize industries, and AI-controlled trading partners react.

Document status: Planning and design index. Contains no code by design. This file keeps only the overview, headline decisions, and links. Detail lives in exactly one owning file (map below); when a specialized file goes deep on a topic, the detail is removed here and replaced by a summary plus link. Numeric values marked *(target)* or *(starting point)* live in `docs/parameters.md`.

Mandatory stack: JAX and Polars from start to finish. The mandate is canonical in `CONTRIBUTING.md` (Mandatory stack) and is not restated here.

## Canonical home map

| Topic | Owning file |
|---|---|
| Numeric parameters, performance and latency targets | `docs/parameters.md` |
| World model, action vocabulary, reward design, data-backed mechanics | `docs/components/game_mechanics.md` |
| Agent anatomy, contracts, registry, difficulty, classical/learned fit | `docs/components/agent.md` |
| Training pipeline, Nash benchmark, evaluation, stylized-fact checks | `docs/training.md` |
| Dataset needs, access, licensing, preprocessing, provenance | `docs/data.md` |
| Selected actors, EU rule, baseline-year candidate, Layer 1/2 behaviours | `docs/selected.md` |
| Screens, modes, map, art direction, Godot presentation layer | `docs/components/visuals.md` |
| Open decisions (single tracker) | `docs/questions.md` |
| Stack mandate, repo and documentation rules | `CONTRIBUTING.md` |

## 1. Executive summary

The project is a small, focused, multi-agent economic game. One human player controls a country (or bloc). The other countries are AI agents. Each turn, every agent sets tariffs, retaliates, offers deals, or subsidizes industries. A simplified trade-economics engine then computes how trade flows, prices, jobs, tariff revenue, and political approval change.

There is no free-text diplomacy. The only "communication" is the set of structured trade actions themselves (a tariff hike is the message). This keeps the system cheap to run and deterministic to test, and it can be trained entirely with reinforcement learning.

The recommended build is a hybrid (detail in the owning files):

| Layer | Technique | Purpose | Detail |
|---|---|---|---|
| Economic engine | Elasticity-based trade model with tariff matrices | Turns tariff decisions into trade, price, welfare, and approval changes | `docs/components/game_mechanics.md` |
| Classical agents | Built first; see canonical taxonomy | Believable baselines; training opponents; fallback behavior | `docs/components/agent.md` |
| Learned agents | Multi-agent RL in JAX (PPO-family, shared parameters) | Adaptive, non-scripted tariff strategies | `docs/training.md`, `docs/components/agent.md` |
| Benchmark | Computed Nash/optimal tariffs for 2-country cases | Ground truth to test whether learned agents behave sensibly | `docs/training.md` |
| Advisor | Templated sentences filled with model outputs | Makes the AI's reasoning visible without any language model | `docs/components/visuals.md` |

Trade wars are a well-studied retaliation game with public data and published models, so results can be checked against the economics literature. The state is small (hundreds of numbers, not thousands) and the action space is bounded.

## 2. Scope

### 2.1 In scope

- Selected countries/blocs and sectors: counts and values in `docs/parameters.md` (Simulation parameters); the confirmed actor list and EU handling in `docs/selected.md`. Example actors: US, China, EU, Japan, India, Mexico, Canada, Brazil. Example sectors: agriculture, energy, autos/transport, electronics, general manufacturing.
- Turn structure: timing values in `docs/parameters.md`; simultaneous action and implementation lag in System architecture below.
- Single player vs AI, plus a headless mode for training and batch experiments (`docs/training.md`).
- Scenario presets (for example "bilateral escalation", "tariff on one sector", "multi-front trade war") and a sandbox mode (`docs/components/visuals.md`, Screens and modes).

### 2.2 Out of scope (this version)

- Military, covert, and nuclear actions; alliances and security treaties.
- Regime stability, unrest, and refugee modeling (replaced by a single approval meter, defined in `docs/components/game_mechanics.md`, World model).
- Large event catalog (replaced by the trade shocks in `docs/components/game_mechanics.md`, Shocks).
- Fog of war and diplomatic signals.
- Conflict datasets (COW, UCDP, ACLED, GDELT, SIPRI).
- LLMs of any kind.
- Claims of real-world forecasting accuracy. This is a game and exploration tool; the UI should say so.

### 2.3 Scope compared with the full geopolitical simulator

The trade-war focus is a deliberate narrowing of a fuller geopolitical simulator. Where the trade-war column duplicates an owning file, it links instead of restating:

| Area | Full geopolitical version | Trade-war focus |
|---|---|---|
| Countries / state variables | Much larger world | Counts in `docs/parameters.md`; variables in `docs/components/game_mechanics.md` (World model) |
| Actions | Economic, military, diplomatic, covert, domestic, signals | Trade actions only: `docs/components/game_mechanics.md` (Action vocabulary) |
| World engine | Rules and event resolution | Compact elasticity-based trade-economics model (same file) |
| Neural encoder | Graph neural network | Small MLP or light attention; GNN deferred (Deferred features) |
| Data | Conflict and polity datasets | Trade/tariff/macro data only: `docs/data.md` |
| Supervised predictors | Neural outcome predictors on conflict data | Replaced by the elasticity model (neural predictor deferred) |
| Opponent-style model | Included | Deferred |
| Training | Self-play plus league | Self-play plus small league: `docs/training.md`, sizes in `docs/parameters.md` |
| Hardware | GPU plus many CPU cores | Laptop CPU target: `docs/parameters.md` (Performance targets) |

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
        A4["Inference runtime<br/>JAX policy (optional ONNX export)"]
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

Key separation: the Trade Engine knows nothing about how agents decide. Agents see an observation and a legality mask and return an action. A classical agent and a neural agent are interchangeable. How agents are assembled from swappable components is canonical in `docs/components/agent.md` (Modular agent architecture and optimization).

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

All agents act simultaneously so no one can react to a move made the same quarter. Tariff changes chosen this turn apply next turn, which models implementation lag and gives retaliation a natural rhythm. Timing values: `docs/parameters.md`.

## 4. Proposed project layout

```text
tradewar/
+-- README.md
+-- CONTRIBUTING.md          # stack mandate, repo and docs rules (canonical)
+-- docs/
|   +-- setting1.md          # this blueprint index (Setting 1)
|   +-- parameters.md        # all numeric parameters and performance targets
|   +-- training.md          # pipeline, Nash benchmark, evaluation
|   +-- data.md              # dataset needs, licensing, provenance
|   +-- selected.md          # actors, EU rule, baseline candidate
|   +-- questions.md         # single open-decision tracker
|   +-- components/
|       +-- agent.md         # agents, modular architecture, difficulty
|       +-- game_mechanics.md # world model, actions, reward, mechanics
|       +-- visuals.md       # Godot presentation layer (sole frontend), screens
+-- configs/
|   +-- world/               # countries, sectors, baseline tariffs and flows
|   +-- scenarios/
|   +-- agents/              # personalities, network sizes
|   +-- training/
+-- data/
|   +-- raw/                 # untouched downloads
|   +-- processed/
|   +-- features/
+-- src/tradewar/
|   +-- engine/              # state, trade response, welfare, shocks, rewards
|   +-- actions/             # action vocabulary, validators, masks
|   +-- agents/
|   |   +-- interfaces/      # observation, mask, action, agent contracts and schema versions
|   |   +-- components/      # perception, memory, personality, decoders, constraint filters, explainers
|   |   +-- classical/       # decision cores: tit-for-tat, hawk, dove, utility
|   |   +-- learned/         # decision cores: JAX neural policies, inference wrappers
|   |   +-- registry/        # name-to-builder lookup, config composition, model cards
|   +-- envs/                # JAX multi-agent environment (parallel wrapper)
|   +-- training/            # JAX RL loops, league manager, evaluation
|   +-- benchmark/           # two-country Nash / optimal-tariff checks
|   +-- game/                # turn controller, save/load, replay
|   +-- advisor/             # templated explanations
|   +-- api/
+-- godot/                   # presentation layer only (Godot, all 2D); see docs/components/visuals.md
+-- tests/
|   +-- unit/
|   +-- property/            # invariants
|   +-- regression/          # fixed-seed replays
|   +-- balance/             # automated tournaments
+-- experiments/
+-- models/
+-- tools/                   # Polars data fetchers, config validators, profilers
```

## 5. Testing and validation

Detail: agent contract tests in `docs/components/agent.md` (Contract
tests), evaluation and stylized-fact checks in `docs/training.md`,
performance targets in `docs/parameters.md`. Summary:

| Test | Checks |
|---|---|
| Unit | Each formula, cost, and reward component |
| Property-based | Non-negative trade values, valid mask, tariffs within bounds, conservation checks |
| Determinism | Same seed, same trajectory |
| Regression replays | Stored games replay identically after refactors |
| Benchmark | Two-country game agrees with computed Nash/optimal tariffs within tolerance (`docs/training.md`) |
| Stylized-fact checks | Canonical list in `docs/training.md` (Stylized-fact checks) |
| Balance tournaments | Flag dominant or useless strategies |
| Performance | Throughput and latency budgets enforced in CI (`docs/parameters.md`) |
| Playtests | Human sessions to tune approval and difficulty |

## 6. Roadmap

| Milestone | Deliverable | Exit criterion |
|---|---|---|
| M0 | Data dictionary, config schema, agent interface contracts (`docs/components/agent.md`), repo, CI | Variables, actions and schemas specified and versioned |
| M1 | Two-country, one-sector engine plus Nash benchmark (`docs/training.md`) | Engine matches benchmark behavior |
| M2 | Selected-actor engine with classical agents built as registered, batch-first components | Plausible, varied tariff-war dynamics without training; all agents pass the contract tests |
| M3 | JAX multi-agent environment wrapper with vectorization | Throughput target met (`docs/parameters.md`) |
| M4 | Behavior cloning and PPO self-play in JAX | Beats classical agents; no reward exploits |
| M5 | Small league and exploiter checks | Robust against varied opponents |
| M6 | Playable build: UI, advisor, scenarios, save/load | End-to-end play within latency budgets |
| M7 | Real-data calibration and balance pass (`docs/data.md`) | Baseline roughly matches real tariff and trade patterns |

A solo developer should treat M0 to M2 as a complete, shippable
mini-project before adding learning. Status (2026-12-25): M0 slice, M1,
M2, M3, and M4 are implemented; M2/M3/M4 detail and deferred items are
recorded in `docs/tasks.md` (Milestone M2/M3/M4 status). Next milestone: M5.

## 7. Risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Reward exploitation | Degenerate strategies (all-max tariffs, or inaction) | Component logging, world-trade penalty, behavior audits (`docs/components/game_mechanics.md`, Reward design) |
| Oversimplified economics | Unrealistic outcomes | Stylized-fact tests (`docs/training.md`); document simplifications; keep formulas inspectable |
| Parameter uncertainty (elasticities, pass-through) | Misleading results | Use ranges from the literature (`docs/parameters.md`); run sensitivity sweeps; expose as adjustable difficulty parameters |
| Data gaps and recency | Stale baselines | Start with stylized worlds; document baseline year and limits (`docs/data.md`) |
| Dataset licensing | Blocks release | Check terms early; prefer open sources for public builds (`docs/data.md`) |
| Multi-agent training instability | Non-reproducible results | Many seeds, small league, fixed evaluation suite (`docs/training.md`, `docs/parameters.md`) |
| Modularity overhead slows the hot path | Missed latency budgets | Batch-level interfaces, policy-group batching, latency budgets and CI timing checks (`docs/components/agent.md`, `docs/parameters.md`) |
| Scope creep back to full geopolitics | Never ships | Keep deferred items on a separate list; require a milestone exit to add anything |
| Real-world sensitivity | Misread as a forecast or endorsement | Frame as a simulation; consider fictionalized country names for public release |

## 8. Technology decisions (summary)

Headline decisions only; detail and rationale live in the owning files,
and the stack mandate itself is canonical in `CONTRIBUTING.md`.

1. JAX and Polars from start to finish; small MLP or light attention policy (`CONTRIBUTING.md`, `docs/training.md`).
2. JAX-native parallel environment with PettingZoo-style conventions and array-based state (`docs/training.md`).
3. Classical agents first, then behavior cloning, then PPO-family MARL with parameter sharing, then a small league (`docs/training.md`).
4. Elasticity-based reduced-form economic engine, validated against a two-country Nash benchmark (`docs/components/game_mechanics.md`, `docs/training.md`).
5. Factored, masked, discrete actions (budget in `docs/parameters.md`).
6. No free text: templated advisor sentences and rule-generated news (`docs/components/visuals.md`).
7. In-process JAX inference by default; optional ONNX export (`docs/components/agent.md`, Inference-time optimization).
8. Modular, batch-first agents registered by name, composed in config, bound by versioned schemas, run per policy group (`docs/components/agent.md`).
9. Presentation: Godot (all 2D) is the only frontend; the engine and agents never render (`docs/components/visuals.md`).
10. Expansion path: more countries, then a graph encoder, then richer data (Deferred features).

## 9. Deferred features (parking lot)

Opponent-style model; supervised neural predictors; graph neural network
encoder; diplomatic signals; fog of war; currency and exchange-rate
actions; financial sanctions; export controls; investment screening; full
CGE calibration; non-trade geopolitics. Add one at a time, each behind its
own milestone. Open questions about the parked items are tracked in
`docs/questions.md` (Parked). Exception: currency and exchange-rate
actions are promoted to a parallel blueprint in `docs/setting2.md`, which
reuses this base engine with currency-specific deltas.

## 10. Sources consulted

Consulted references only, not stack recommendations; the mandatory stack
is in `CONTRIBUTING.md`.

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

*Library versions, dataset terms, and hardware figures change over time. Re-verify each before committing to a dependency. Dataset terms: `docs/data.md`.*
