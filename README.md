# retaliate

Pick a fight. Watch the world answer.

`retaliate` is a playable multi-agent economic game. You lead one of
8 countries/blocs: each turn, pick a partner, a sector, and a move -
then every other leader moves at the same time. Watch tit-for-tat
retaliation, hawks escalate, doves concede, and third countries profit
from diverted trade, while prices, jobs, revenue, and your approval
move with every decision. The trap is built into both settings: the
move that pays when you make it alone leaves everyone worse off when
the whole world answers at once - a tariff spiral in Setting 1, a
competitive-devaluation spiral in Setting 2, where relative prices end
unchanged but the inflation bill remains.

Your opponents are real agents, not one fixed script: classical
personalities (tit-for-tat, hawk, dove, utility, opportunist) first,
then learned agents trained by behavior cloning and PPO self-play in
JAX - with no LLM chat in between, because a tariff hike or a
devaluation is itself the message. A transparent Godot map shows the
moves, and a computed Nash benchmark checks whether the agents behave
sensibly.

Two settings, one platform, one modular architecture: shared engine,
agent contracts, training stack, turn lifecycle, and presentation
layer, with only setting-specific deltas changed (the price driver -
tariff matrix vs. exchange-rate index - action vocabulary, reward
readings, and classical cores). Shared language (actor, sector, turn,
observation, mask, action, welfare, approval) stays setting-neutral;
setting terms (tariff tier, devalue, and so on) stay inside their own
setting. Setting 1 (`docs/setting1.md`) is built through M4: a playable
Godot prototype on the M2 engine plus headless learned agents.
Setting 2 (`docs/setting2.md`) is the parallel currency-war blueprint
(C0-C6) on the same platform. Start with the blueprint index in
`docs/setting1.md`; it links the canonical home of every topic (actors,
mechanics, data, agents, visuals, training, parameters, open
questions). The stack mandate (JAX, Polars, docs and repo rules) is
canonical in `CONTRIBUTING.md`. Task tracking is in `docs/tasks.md`.

Current state: M0 scaffolding slice (playable Godot map prototype
through the bridge spike), the M1 headless two-country/one-sector
engine with its Nash benchmark (`src/tradewar/engine/two_country.py`,
`src/tradewar/benchmark/nash.py`; method in `docs/training.md`
section 2), M2: the stylized selected-actor engine with registered
classical agents (`src/tradewar/engine/multi_country.py`,
`src/tradewar/agents/`, `src/tradewar/game/controller.py`), M3:
the JAX vectorized parallel env mirroring the M2 engine
(`src/tradewar/envs/jax_env.py`; method and measured throughput in
`docs/training.md` section 1), and M4: behavior cloning plus PPO
self-play learned agents (`src/tradewar/training/`,
`src/tradewar/agents/learned.py`; measured results in
`docs/training.md` section 1 and `docs/tasks.md` Milestone M4 status).
M5 adds the small league (Elo round-robin + exploiter checks over
classical and learned members, `src/tradewar/training/league.py`;
Hard/Expert presets from the winning learned checkpoint). M6 wires
the learned core into the Godot bridge, adds the templated advisor
(`src/tradewar/advisor/`), scenario presets
(`configs/scenarios/`), and save/load/replay in the headless
controller. M7 adds the Polars data pipeline (`tools/`) that builds
a real-data calibrated world config
(`configs/world/real_world_2023.json`, baseline 2023) alongside the
stylized default. M8 (schema v2) adds deals, exemptions, disputes,
subsidies, seeded shocks, scenario/terminal wiring in Godot, and a
retrained learned policy (`models/v2_ppo_long.npz`). M9 (schema v3) adds
blocs with join/leave, export controls, a retaliate bundle with a
dispute-to-remedy pathway, capacity-limited diversion with
transshipment, per-sector parameters in the real-world config, and a
retrained v3 learned policy (`models/v3_ppo.npz`); TRAINS/ICIO data
remain deferred (see `docs/tasks.md` M9 status). The Godot
prototype now runs on the M2 engine
through the same bridge; the M0 mock engine remains as a spike
fallback with its tests. See the spike verdicts in
`docs/components/visuals.md` section 7 and the milestone status
sections in `docs/tasks.md`.

## Run the map prototype

Requires Godot 4.6 on PATH and Python 3 on PATH (the bridge launches
`python3` per request).

```sh
cd retaliate   # adjust to your clone path
godot --path godot
```

Controls: mouse wheel zooms toward the pointer, right/middle-drag
pans, hover highlights a region, click selects it. The left panel is
the decision panel (choose actor/partner/sector, set a tariff, end
the turn to watch the classical agents react); the right panel shows
engine metrics. "Reset game" restarts the engine state.

## Run the engine tests and the M1 benchmark

```sh
uv run python -m unittest discover -s tests/unit -v
uv run python -m unittest discover -s tests/balance -v
uv run python -m unittest discover -s tests/property -v
RETALIATE_LONG_TESTS=1 uv run python -m unittest discover -s tests/property -v  # long opt-in sweeps
PYTHONPATH=src uv run python -m tradewar.benchmark.nash
PYTHONPATH=src uv run python -m tradewar.envs.benchmark
```

The benchmark prints unilateral-optimal and Nash tariffs for the
two-country/one-sector calibration with its validation checks.

## Layout (proposed in `docs/setting1.md` section 4)

- `docs/` - design documentation (source of truth, see `CONTRIBUTING.md`)
- `godot/` - presentation layer only; no game outcomes computed there
- `src/tradewar/engine/` - engine code (mock spike, M1 two-country engine, M2 multi-country engine)
- `src/tradewar/envs/` - M3 JAX vectorized parallel env + throughput benchmark
- `src/tradewar/agents/` - versioned agent contracts, registry, classical cores (M2), learned core (M4)
- `src/tradewar/training/` - M4 pure-JAX policy, behavior cloning, PPO self-play, evaluation
- `src/tradewar/game/` - headless turn controller (M2), scenario presets (M6), save/load/replay/what-if (M6)
- `src/tradewar/advisor/` - templated advisor and news lines from engine outputs (M6; no LLM)
- `src/tradewar/training/league.py` - M5 small league: Elo round-robin, exploiter checks, dashboard
- `tools/` - M7 data pipeline: fetchers, Polars validation, baseline builder, sensitivity sweep
- `data/` - raw/processed/features pipeline dirs (local-only data) + committed concordances and provenance log
- `src/tradewar/benchmark/` - Nash/optimal-tariff test oracle (M1)
- `configs/world/` - world configs (spike, M1 benchmark, M2 stylized)
- `configs/agents/` - classical roster composition (M2)
- `data/natural-earth-spike/` - boundary-data spike scripts/provenance
- `tests/unit/`, `tests/balance/`, `tests/property/` - stdlib test suites in hard / known-limitation / advisory tiers (registry: `docs/testing.md`)
- `configs/training/` - JAX env settings (M3), BC/PPO settings (M4)
