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
`docs/idea.md`:

1. Retaliation lowers trade and welfare for both sides.
2. Larger economies are hurt less by a bilateral war.
3. Third countries gain from diversion.

Which of these are hard pass/fail requirements vs advisory is an open
item in `docs/questions.md`.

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
| Deep learning / RL compute | JAX | Mandatory. Small custom PPO loop in pure JAX is the default shape at this scale; JaxMARL may be adopted where its environments/APIs fit - decision tracked in `docs/questions.md` |
| Multi-agent environment API | PettingZoo-style parallel API, JAX-native implementation | Parallel style because actions are simultaneous; see Section 1 |
| Numerics / data | JAX arrays; Polars for tabular data preparation | Mandatory per `CONTRIBUTING.md` |
| Experiment tracking | Weights & Biases, MLflow, or TensorBoard | |
| Config | Hydra or YAML plus schema validation | |
| Inference | In-process JAX by default; optional ONNX export | Benchmark quantization and thread settings on target hardware (`docs/components/agent.md`) |
| Profiling | JAX profiler, py-spy, cProfile | |
| Analysis plots | matplotlib / Plotly | |

Optional / deferred: a graph encoder only if you later scale to many
countries (see Deferred in `docs/idea.md`); Mesa only for quick rule
prototyping.
