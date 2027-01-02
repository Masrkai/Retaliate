# Parameters and performance targets

Status: single home for numeric parameters and performance targets for the
trade-war simulator. Other docs link here instead of restating values.
Values marked *(target)* or *(starting point)* are proposals to validate,
not measured facts. Measure early and revise.

## 1. Simulation parameters

| Parameter | Starting point | Notes |
|---|---|---|
| Countries | 8 | 6 to 10. Selected set and EU handling: `docs/selected.md` |
| Sectors | 5 | 4 to 6. Final list still open: `docs/questions.md` |
| Turn length | 1 quarter | Fixed |
| Episode length | 20 to 40 turns | |
| Actions per turn | 3 to 4 | Per country |
| Tariff tiers | 3 tiers (low / medium / high) | Define point increments in config |
| Tariff ceiling | 100 percent *(starting point)* | Hard cap; observed MFN ceiling in `docs/components/game_mechanics.md` bounds plausibility below it |
| Implementation lag | 1 turn, uniform all sectors *(decision)* | Tariff changes chosen this turn apply next turn; per-sector lag deferred |
| Tariff pass-through to prices | 0.8 global *(starting point)* | One global fraction for v1 (Mechanics 5.2); sweep 0.5 to 1.0 (section 5 below) |
| Trade elasticity | 3.0 interim global *(starting point)* | Literature values per sector replace it at the sector-list lock; sweep roughly 2 to 8 (section 5) |
| Imported-input share | 0.3 global *(starting point)* | Stylized for M2 (ICIO deferred to M7 calibration, 2026-12-24), then per-sector from `D[i,k,j,s]` or stylized shares; sweep 0.1 to 0.5 |
| Domestic output base | 0.3 of GDP, split by output_share *(M2 stylized calibration)* | Keeps the imported-input base (share times domestic output, Mechanics 5.5) below total imports for low-openness actors; comparable to the output/GDP ratio in the M1 two-country calibration. World-config calibration, not a measured fact |
| Domestic diversion share | 0.4 of displaced demand *(starting point)* | Remainder allocated by baseline shares incl. rest of world (Mechanics 5.4); sweep 0.2 to 0.6 |
| Welfare weights (consumer/producer/revenue) | 1 / 1 / 1 *(decision)* | Accounting identity, not tuned weights; approval never enters welfare (Mechanics 5.8) |
| Approval scale, start, baseline | 0 to 100 scale; start 50; baseline 50 *(starting points)* | One political meter (Mechanics 5.8) |
| Approval weights (price / employment / win) | 0.6 / 0.4 / 0 *(starting points)* | No nationalism/"win" term in v1; sweep price weight (section 5) |
| Approval drift-back | 0.10 of gap to baseline per turn *(starting point)* | Closes 10 percent of remaining gap each turn; sweep 0.05 to 0.20 |
| Lobbying multiplier per sector | Positive weights (shipped raw values 0.2 to 1.6), country mean normalized to 1.0 *(starting point)* | Shape in Mechanics 5.6; per-actor values authored with Person 3; validator rejects negative entries and an all-zero vector at load |
| Political capital stock and regeneration | Cap 100, start 100, regenerate 20 per turn *(starting points)* | Action masked when stock is below cost; `do nothing` always legal |
| Political capital costs | Tariff per cell low/med/high 5/10/15; retaliate pays per targeted cell; deal 10; exemption 10; subsidize 10/15/20; dispute 5; join/leave bloc 15; do nothing 0 *(starting points)* | Retaliate cost sums over targeted cells (Mechanics 5.1, 5.10) |
| Reserves floor | 0, no borrowing *(decision)* | Subsidies debit reserves and are masked when reserves cannot pay (Mechanics 5.7) |
| Subsidy output boost | +2 / +5 / +10 percent of sector output for 4 turns (low/med/high tier) *(starting points)* | Boost ends after duration; no renewal roll (Mechanics 5.9) |
| Subsidy revenue debit | 0.005 / 0.01 / 0.02 of GDP (low/med/high tier) *(starting points)* | Debited from reserves at application (Mechanics 5.9) |
| Deal duration | 8 turns *(starting point)* | One tier-step cut toward preferential floor, never through it (Mechanics 5.9) |
| Deal credibility start, kept, broken, drift | Start 0.5; kept deal +0.05; broken deal -0.15; drift closes 0.05 of gap to 0.5 per turn *(starting points)* | Engine supplies signals; acceptance is the partner agent's decision (Mechanics 5.9) |
| Dispute relations pressure | +1.0 unit on filing; half-life 1 turn (retains 0.5 per turn) *(starting points)* | Signal in target observation only; no automatic tariff change (Mechanics 5.10) |
| Bloc internal rate | 0.0 fraction *(starting point)* | Tariffs between bloc members clamp to this rate (Mechanics 5.12); join/leave cost 15 capital (rows above) |
| Bloc rejoin cooldown | 4 turns *(starting point)* | After leaving, rejoin is masked for this many turns (anti-flicker) |
| Export control steps | low/med/high +0.25/+0.50/+1.00 restricted fraction *(starting points)* | Exporter-side restriction matrix, persists until lifted (Mechanics 5.13); capital cost = tariff tier cost |
| Remedy pathway | Unlock after dispute aged 3 turns at pressure >= 0.1; provisional duty expires after 4 turns *(starting points)* | Discounted capital (half tier cost), renewal needs a fresh dispute (Mechanics 5.14) |
| Retaliate bundle | One action slot; capital per targeted cell *(decision)* | Modes mirror/sector-matched/broad expand to normal pending raises (Mechanics 5.14) |
| Supplier capacity headroom | 3.0 x baseline recipient flow *(starting point)* | Diversion caps per recipient; excess cascades or becomes unmet demand (Mechanics 5.15) |
| Transshipment premium / seizure | Premium 0.10 of value; seized fraction 0.25 *(starting points)* | One hop, origin tariff applies, seized share lost deterministically (Mechanics 5.15) |
| Reward weights (per component) | welfare 1.0, approval 1.0, sector protection 0.25, world-trade collapse 1.0, reputation 1.0 *(M4 decision, 2026-12-25)* | Equal weights failed the M4 degenerate test: a greedy max-tariff policy earned positive mean reward by farming sector protection, which double-counts the employment signal already in welfare (producer term) and approval. Sector protection is downweighted to 0.25; targeted unilateral tariffs still pay. Components and normalization in Mechanics Reward design. Reputation events (M8): broken deal -0.15, erratic tariff reversal within 2 turns -0.02, never positive (no deal-farming credit) |
| World-trade-collapse penalty | Fires below 0.5 of baseline world trade volume; penalty 1.0 normalized reward units, shared by all actors *(starting points)* | Reward only, never subtracted from welfare (Mechanics Reward design) |
| Shock frequency | One per 8 to 12 turns, one at a time, uniform draw from the 4-shock list, minimum 4 turns between shocks *(starting points)* | Shock list and forms: `docs/components/game_mechanics.md` (Shocks, 5.11) |
| Shock: commodity price spike | +0.10 commodity price index, 2 turns *(starting point)* | Stylized; sweep with section 5 |
| Shock: supply-chain disruption | -0.10 world trade volume, 3 turns *(starting point)* | Stylized; sweep with section 5 |
| Shock: currency swing | +0.08 import prices for affected country, 2 turns *(starting point)* | External shock only, not an action (Mechanics 5.11) |
| Shock: demand slump | -0.05 world demand index, 3 turns *(starting point)* | Stylized; sweep with section 5 |
| History window for observations | Up to 20 own/employer action-log entries (observation `history` cap in `multi_country.build_observation`) | Earlier 3-to-6-turn design target superseded by the shipped cap of 20 (round 3 KNOWN-12 fix) |
| Country variables per actor | About 10 to 12 | Groups defined in `docs/components/game_mechanics.md` (World model); units/scaling tracked in `docs/questions.md` |

## 2. Learning parameters *(starting points; tune empirically)*

Detail: `docs/training.md`. Architecture fit: `docs/components/agent.md`.

| Parameter | Range |
|---|---|
| Algorithm | PPO-family with parameter sharing, implemented in JAX (see `CONTRIBUTING.md` for the mandatory stack) |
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
| M4 chosen settings *(consolidated 2026-12-25)* | 2-layer tanh MLP, width 128, hand-rolled pure-JAX Adam (no NN/optimizer library). BC: 100 episodes, 800 steps, batch 512, lr 0.001. PPO: 64 envs, 80 iterations, 4 epochs, minibatch 1024, lr 0.0003, gamma 0.99, GAE lambda 0.95, clip 0.2, entropy 0.01 decaying to 0.002, value coef 0.5, grad clip 0.5 (`configs/training/bc.json`, `configs/training/ppo.json`) | Within the ranges above. Lean budget frozen after exploration: dense small minibatches beat long schedules, and BC loss was flat well before 2000 steps. Finishing phase continued from checkpoint: 80 iterations, 6 epochs, minibatch 1024, entropy 0.003 decaying to 0.0005, best checkpoint kept by periodic evaluation (CLI overrides in `tradewar.training.train_m4`). Reward weights per section 1 (sector protection 0.25) |

## 3. Personality parameters (per country, 0 to 1)

Aggression, retaliation proportion, patience, deal-seeking, risk tolerance,
sector priorities (which sector the leader protects most), and trust decay.
These feed classical agents as weights and learned agents as inputs.
Per-actor values are authored in config (Layer 2 in `docs/selected.md`);
the open item is tracked in `docs/questions.md`.

## 4. Performance targets

All figures here are proposals; measure early and revise.

### 4.1 Interactive game

| Metric | Target |
|---|---|
| Full turn (AI decisions plus economic update) | Under 100 ms typical, under 300 ms worst case |
| UI responsiveness | Never blocked; compute in a background worker |
| Exported model size | A few MB total |
| Scenario load | Under 2 s |
| Save/load | Under 1 s; saves store seed, config hash, and action history for exact replay |

### 4.2 Training and headless simulation

| Metric | Target |
|---|---|
| Environment throughput | At least 100,000 country-steps per second warm (after JIT compile), 256 parallel envs x 8 actors, laptop CPU (M3 floor; design target remains hundreds of thousands) |
| Episode length | See Simulation parameters above |
| Self-play training run | Minutes to a few hours on a laptop or workstation CPU |
| Reproducibility | Same seed and config gives identical trajectories |
| Hardware | A laptop CPU is sufficient for development, play, and most training. A single consumer GPU helps once you scale the league or network size, but is not required for version 1 |

### 4.3 Per-component latency budget *(target, interactive play)*

Budgets sum to the typical-turn target in 4.1. Measure and revise. Each
stage reports its own timing in a debug mode so regressions are traceable
to a single component. The agent contract "latency test" refers to this
table (`docs/components/agent.md`, Contract tests).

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

### 4.4 Engineering practices

1. Store state as contiguous arrays (matrices), not per-country objects.
2. Vectorize across many parallel games.
3. Compute legality masks with array operations.
4. Keep the action budget at the Simulation parameters value.
5. Profile first; add a CI test that fails on large throughput drops.
6. Train larger models, then export small ones for play.
7. Run agents per policy group on whole batches, and compute shared
   features once per turn (`docs/components/agent.md`, Making it fast
   while staying modular).

## 5. Sensitivity sweeps before defaults lock

Person 1 exit deliverable (`docs/tasks.md`, Person 1; decision tracked
in `docs/questions.md` Section 6.5). Sweep each parameter below across
its range before promoting its starting point in section 1 to a locked
default; report outcomes on the stylized-fact checks and balance
tournaments (`docs/training.md`), not on score alone.

| Parameter | Sweep range (starting point in section 1) |
|---|---|
| Tariff pass-through (global) | 0.5 to 1.0 |
| Trade elasticity (per sector once locked; interim global) | Roughly 2 to 8 |
| Imported-input share | 0.1 to 0.5 |
| Domestic diversion share | 0.2 to 0.6 |
| Approval price weight (employment weight is the remainder; win stays 0 in v1) | 0.3 to 0.8 |
| Approval drift-back (fraction of gap per turn) | 0.05 to 0.20 |
| Political capital regeneration (cost table fixed) | 10 to 30 per turn |
| World-trade-collapse threshold (fraction of baseline) | 0.3 to 0.7 |
| Shock magnitudes (section 1 shock rows, scaled together) | 0.5x to 2x starting values |

Lobbying multipliers are swept at country level only after Person 3's
per-actor table exists; until then the 0.5 to 2.0 range in section 1 is
the bound, not a tuned distribution.
