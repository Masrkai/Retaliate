# Training pipeline, benchmark, and evaluation

Status: design reference for learned agents in the trade-war simulator.
This file is the canonical home for the training pipeline, the
two-country Nash benchmark, and evaluation. Agent architecture and
difficulty live in `docs/components/agent.md`; numeric parameters live in
`docs/parameters.md`; reward definition lives in
`docs/components/game_mechanics.md` (Reward design).

Stack rule: JAX and Polars are mandatory (`CONTRIBUTING.md`). Training,
environment stepping, and in-game inference are implemented in JAX
(vectorized with `vmap` over parallel environments and policy groups);
data preparation uses Polars. Pin library versions at project start and
confirm supported Python versions per library; a recent stable Python
(3.11 or 3.12) is a safe target.

## 1. Training pipeline

| Phase | Goal | Method |
|---|---|---|
| 0. Engine validation | Dynamics look sensible | Classical vs classical; compare against literature qualitatively |
| 1. Benchmark check | Engine and agents agree with theory | Two-country Nash comparison (Section 2) |
| 2. Behavior cloning | Warm start | Imitate classical agents |
| 3. Self-play RL | Improve beyond scripts | PPO-family in JAX, shared parameters, action masking |
| 4. Small league | Robustness | Population of past checkpoints plus classical agents plus one or two exploiter agents |
| 5. Export | Fast inference | Distill or export a small policy; default in-process JAX inference, optional ONNX export (see `docs/components/agent.md`, Inference-time optimization) |

Research shows that agents trained only against themselves can get stuck
in local optima and generalize poorly, while robustness tends to grow
with the size of the opponent population. Even a small league (size in
`docs/parameters.md`, Learning parameters, mixing classical agents, old
checkpoints and exploiters) is worthwhile.

Environment API: a JAX-native environment following PettingZoo parallel
(simultaneous-action) conventions, vectorized over parallel games. The
PettingZoo library itself is an interop reference only, not the core
JAX dependency; the wrapper decision is tracked in `docs/questions.md`.

M3 implementation (2026-12-25): the environment is a small custom
pure-JAX parallel env in `src/tradewar/envs/jax_env.py` - no JaxMARL and
no PettingZoo library dependency (conventions copied, libraries not
imported). It mirrors the M2 engine (`multi_country.py`, kept as the
oracle and the Godot path) in fixed-shape arrays with x64 enabled:
state is tariffs [actors, actors, sectors] plus approval, political
capital, and reserves per actor; actions are `action_budget` factored
slots per actor (kind, partner, sector, tier); step applies the same
batched constraint filter (mask, budget, capital, dedup), then the same
outcome algebra, approval/reserves/capital updates, and the interim
equal-weight reward (`reward_equal_weight`; final weights remain M4).
Episodes end after the configured length in
`configs/training/jax_env.json`; `vmap`/`jit` batching over parallel
envs is provided by `batched_step`. Equivalence to M2 is tested in
`tests/unit/test_jax_env.py`; throughput is measured by
`tradewar.envs.benchmark` against the floor in `docs/parameters.md`
section 4.2. Measured on the development machine (2026-12-25, JAX
0.12.2, CPU, 256 envs x 8 actors, warm): about 200,000
country-steps/sec, above the M3 floor.

M4 implementation (2026-12-25): learned agents are a small
hand-rolled pure-JAX MLP (no new neural-network or optimizer library;
see Section 5) with parameter sharing across actors, an actor-identity
one-hot and the personality vector in the per-actor features, and
independent factored masked heads per action slot (kind, then partner,
sector, and tier masked by the engine mask, hierarchical log-prob) plus
a value head, in `src/tradewar/training/policy.py` (one forward pass
feeds sampling, log-prob, entropy, and value). Training is behavior
cloning from the classical roster through the M2 controller
(`behavior_cloning.py`), then PPO self-play on the M3 env (`ppo.py`,
components logged separately); episodes are the rollout, so no
truncation bootstrap is needed. The learned core is registered behind
the M2 dict contracts (`docs/components/agent.md` section 7) for
headless evaluation via the controller; Godot wiring and ONNX export
are not M4. Settings live in `configs/training/bc.json` and
`configs/training/ppo.json`, within the ranges in
`docs/parameters.md` section 2 (consolidated lean budget there, plus a
dense finishing phase continued from checkpoint with
`--init-checkpoint`, 6 epochs, minibatch 1024, entropy 0.003 to 0.0005,
best checkpoint kept by periodic evaluation). Measured on the
development machine: BC held-out slot match 0.825; PPO self-play
episode reward improved from -0.263 to -0.020 sampled (-0.013 greedy)
after the finishing phase; paired-seed focal evaluation beats utility
(+0.214), hawk (+1.773), and the mixed roster (+0.221), is within 0.005
of the passive cores (tit-for-tat, dove, opportunist), and the
max-tariff degenerate baseline scores -0.526 under the frozen reward
weights in `docs/parameters.md` section 1. Full numbers in
`models/m4_report2.json` (gitignored).

M5 implementation (2026-12-28): the small league lives in
`src/tradewar/training/league.py` - population of the 5 classical
cores plus local M4 checkpoints (contract: registry entries only),
paired-seed focal matches (A focal vs B uniform and swapped), Elo
ratings, a behavior dashboard (focal reward, world trade index,
mean tariff, action-type counts, escalation turns), and a
best-response exploiter check against each frozen member (a PPO
exploiter against frozen opponents remains a follow-up, since the
self-play PPO loop shares parameters). Full run (seeds 0-1, 20
turns, report in `models/m5_league_report.json`, gitignored):
classical_dove 1561, m4_ppo_long2 1533, opportunist 1528,
tit_for_tat 1500, m4_bc 1496, utility 1467, hawk 1415. Brittle
under the 0.05-margin best-response check: hawk, utility, m4_bc.
Hard/Expert preset: m4_ppo_long2 (highest-Elo learned member
passing the check; rule in `docs/questions.md` section 9.5),
recorded in `configs/agents/classical_roster.json`. Ablation
harness inputs (component swaps) remain future work; evaluation
through the league seat machinery is the reusable seam.

M8 implementation (2026-12-29, schema v2): the action space gained
propose/accept deal, exemption, dispute, and subsidy kinds (policy kind
head sized from the checkpoint, mask kind axis 0..6 in the same order);
observations gained proposals, credibility, dispute pressure, subsidy
boosts, and shock features. BC + PPO + dense finishing retrained
(`models/v2_ppo_long.npz`; greedy self-play episode reward -0.077,
beats utility +0.38 and hawk +1.58 paired, still behind passive cores -
the disclosed do-nothing near-optimality from M4 persists). Max-tariff
degenerate baseline -0.535 (not optimal); deal-farming is bounded by
construction (reputation is never positive) and covered in
`tests/unit/test_v2_mechanics.py`. V2 league
(`models/v2_league_report.json`): ranking dove, opportunist,
v2_ppo_long, tit_for_tat, v2_ppo, utility, v2_bc, hawk; the exploiter
check flagged every learned member brittle, so no preset passed the
section 9.5 rule - v2_ppo_long ships as Hard with that disclosed in the
roster note. V1 checkpoints fail to load under schema v2 by design.

M9 implementation (2026-12-30, schema v3): the action space gained
join/leave bloc, impose/lift export control, retaliate (three JAX kinds
by mode), and apply_remedy kinds (mask kind axis 0..14); observations
gained bloc membership/same-bloc features and imposed/received export
restriction rows. BC on a reduced 25-episode classical dataset
(heldout slot-match 0.843; kind histogram included blocs, export
controls, and retaliate-mirror usage) plus 30 PPO iterations with
best-by-eval selection retrained (`models/v3_ppo.npz`; paired-seed
eval beats utility +0.44 and hawk +1.52, behind tit_for_tat/dove focal
baselines). Max-tariff degenerate baseline -0.535 (not optimal,
unchanged). The v3 league/exploiter rerun is not yet done - v3_ppo
ships as Hard with that disclosed in the roster note, and the full
100-episode/80-iteration budget remains the follow-up. V2 checkpoints
fail to load under schema v3 by design. JAX throughput with the
capacity tensor path measured above the CI smoke floor (20k
country-steps/s at 32 envs) after switching the water-fill to an
early-exit `while_loop`.

## 2. Benchmark agents (validation only)

For a two-country, one-sector version of the game, compute the optimal
or Nash-equilibrium tariff combination using standard methods. Trade-war
research does exactly this: it calibrates a model to observed flows and
tariffs and then solves for optimal unilateral and Nash tariffs. Use
these results to test that learned agents (a) discover the retaliation
spiral, (b) converge near the benchmark, and (c) respond correctly when
you change elasticities or country size. This is a test oracle, not a
player opponent; the architecture-fit discussion is in
`docs/components/agent.md`.

M1 implementation (2026-12-23): the benchmark lives in
`src/tradewar/benchmark/nash.py` and reads the shared engine payoff in
`src/tradewar/engine/two_country.py` - one payoff source, so engine
and benchmark cannot drift apart. Method: dense-grid best responses
with deterministic smallest-tariff tie-breaking; each side's
unilateral optimum is its best response to a zero partner tariff, and
the Nash equilibrium is the fixed point of simultaneous iterated best
responses from free trade. Grid resolution, convergence tolerance,
and iteration cap are solver settings in
`configs/benchmark/two_country_nash.json`; the stylized calibration
is in `configs/world/two_country_one_sector.json`. Validation
predicates, checked in `tests/unit/test_nash_benchmark.py`: unilateral
optima are positive and pay against a passive partner; mutual Nash
tariffs leave both sides worse off than free trade (the Mechanics 5.8
target); neither side gains by deviating at Nash; mutual ceiling
tariffs are worse than Nash; the larger economy loses less as a share
of GDP. Run with `PYTHONPATH=src uv run python -m
tradewar.benchmark.nash`. The JAX library decision (Person 4 spike)
and the pass tolerance for learned agents remain open; this grid
method is the stdlib oracle for M1 only.

## 3. Evaluation

- Round-robin of learned vs each classical agent, averaged over many seeds.
- Rating system across the population (Elo or TrueSkill style).
- Periodic exploiter test: train a new agent against a frozen one; if it
  wins easily, the frozen agent is brittle.
- Behavior dashboard (see Reward design in
  `docs/components/game_mechanics.md`: evaluate behavior, not just score).
- Qualitative literature checks, for example: does adding retaliation
  reduce world income and the retaliating country's exports in your
  engine, as published studies find?

### 3.1 Stylized-fact checks (canonical list)

These checks are referenced by `docs/selected.md`,
`docs/components/game_mechanics.md`, and the testing table in
`docs/setting1.md`:

1. Retaliation lowers trade and welfare for both sides.
2. Larger economies are hurt less by a bilateral war.
3. Third countries gain from diversion.

Ruled 2026-12-28 (`docs/questions.md` section 6.4): hard pass/fail
in the controlled cases that isolate them (`tests/balance/`),
advisory in full-game tournament play.

## 4. Training-time modularity

- The league manager treats every opponent as a registry entry: a
  classical agent, a checkpoint, or an exploiter. It never needs to know
  the internals. Registry mechanics: `docs/components/agent.md`.
- Learner components attach only in training builds. Exported agents
  contain perception, memory, decision core, decoder and filter only.
- Reward components are modular too: each is a named, individually
  weighted term, logged separately, so adding or removing a term never
  changes agent code. Reward definition:
  `docs/components/game_mechanics.md` (Reward design).
- Experiment configs reference agents by registry name and version, so
  any run can be reproduced exactly.
- Ablation harness: swap one component (for example memory off, or
  personality fixed) and rerun the evaluation suite to measure its
  contribution.

## 5. Training libraries and tooling

The stack mandate itself (JAX/Polars, no PyTorch/TensorFlow/pandas) is
canonical in `CONTRIBUTING.md`. Training-relevant choices:

| Purpose | Choice | Notes |
|---|---|---|
| Deep learning / RL compute | JAX | Mandatory. Small custom PPO loop in pure JAX (decided at M3, see Section 1 M3 implementation); JaxMARL not adopted |
| Multi-agent environment API | PettingZoo-style parallel API, JAX-native implementation | Parallel style because actions are simultaneous; no PettingZoo library dependency (decided at M3) |
| Numerics / data | JAX arrays; Polars for tabular data preparation | Mandatory per `CONTRIBUTING.md` |
| Experiment tracking | Weights & Biases, MLflow, or TensorBoard | |
| Config | Hydra or YAML plus schema validation | |
| Inference | In-process JAX by default; optional ONNX export | Benchmark quantization and thread settings on target hardware (`docs/components/agent.md`) |
| Profiling | JAX profiler, py-spy, cProfile | |
| Analysis plots | matplotlib / Plotly | |

Optional / deferred: a graph encoder only if you later scale to many
countries (see Deferred in `docs/setting1.md`); Mesa only for quick rule
prototyping.
