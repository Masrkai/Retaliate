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
| Tariff ceiling | Configurable (for example 100 percent) | Prevents absurd values; observed MFN ceiling in `docs/components/game_mechanics.md` |
| Implementation lag | 1 turn | Tariff changes chosen this turn apply next turn |
| Tariff pass-through to prices | 0.5 to 1.0 | Calibrate; sector dependent |
| Trade elasticity per sector | Wide range from roughly 2 to 8 | Calibrate from literature; treat as *starting points only* |
| Imported-input share per sector | From input-output data or 0.1 to 0.5 | Drives supply-chain pain |
| Shock frequency | One per 8 to 12 turns | Shock list: `docs/components/game_mechanics.md` (Shocks) |
| History window for observations | 3 to 6 turns | |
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
| Environment throughput | Hundreds of thousands of country-steps per second per machine when vectorized |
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
