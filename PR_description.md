# Person 3 (Agents): M0 schemas, classical cores, personalities, tests, handoff

**Author:** Ahmed Mohamed Fathy Essa (223106563)
**Branch:** `docs/p3-agents-m0`
**Reviewers:** at least 2 peers (required before merge)

## Deliverables

| Task in `docs/tasks.md` | Where |
|---|---|
| Observation, mask, action schemas | `configs/agents/schemas/*.v1.yaml`, agent.md 7.3.1 |
| 5 classical core specs | agent.md 4.1.1 |
| Personality and lobbying values (provisional) | `configs/agents/personalities.yaml`, agent.md 10 |
| Difficulty presets | `configs/agents/difficulty.yaml`, agent.md 5.3 |
| Contract-test specifications | agent.md 7.6.1 |
| Composition and model card examples | `configs/scenarios/example_mixed.yaml`, agent.md 7.4.1 |
| Human-agent handoff | agent.md 9 |

This PR adds draft config files under `configs/` ahead of the M0 scaffold.
They contain no code.

## Dependencies (Person 2)

**Merge `docs/p2-data` first.** This PR refers to its normalization table,
sector list and interim tiers, which are still proposals.

- Aligned: sector IDs S1-S5, normalization rules, personality ordering against
  the interim size and dependence tiers.
- Flows use the exporter's baseline GDP (answer to Person 2's question). No
  relative-to-baseline channel.
- Added: rest-of-world flow fields, which the first draft was missing, and
  `employment_change`.
- Every observation field now has a normalization rule. Units for the
  provisional rows still need Person 1 to confirm them.
- Added test AG-09 (flow decoding).
- Personality and lobbying values stay provisional until computed profiles exist.

## Proposed values for `docs/parameters.md` (Person 1)

All are unvalidated starting points.

| Constant | Value | Meaning |
|---|---|---|
| `CORE_SCORE_MIN` | 0.0 | Score of `do_nothing` |
| `DEAL_CRED_MIN` | 0.4 | Tit-for-tat minimum credibility |
| `HAWK_SECTOR_IMPORT_MIN` | 0.05 | Import share for a pre-emptive raise |
| `HAWK_DEAL_WELFARE_MIN` | 0.01 of GDP | Hawk deal threshold |
| `DOVE_PROVOCATION_BASE` | 0.02 | Export-weighted tariff hit |
| `OPPORTUNIST_GAIN_MIN` | 0.05 | Relative export gain |
| `W_WELFARE`, `W_APPROVAL`, `W_REVENUE`, `W_SECTOR` | 1.0, 1.0, 0.25, 0.5 | Utility weights on normalized terms |
| `W_PERSONA` | 0.1 | Utility bonus scale for aggression and deal-seeking |
| `UTIL_RETAL_PRIOR` | 0.5 | Retaliation odds before any history |
| `NOISE_HIGH`, `NOISE_NORMAL`, `NOISE_LOW` | 1.0, 0.3, 0.05 | Noise relative to score units |
| `EASY_AGGRESSION_OFFSET`, `EASY_RETALIATION_OFFSET`, `EASY_DEAL_OFFSET` | -0.2, -0.2, +0.2 | Easy personality offsets |
| `EXPERT_TFT_SHARE` | 0.2 | Share of Expert turns using tit-for-tat |
| `PROPERTY_STATES` | 1000 | Random states per property test |

## Proposed entries for `docs/questions.md` (Person 5; rulings from Person 1)

1. **Deal acceptance has no action.** Mechanics 5.9 says the partner decides,
   but the vocabulary has no accept or reject. Proposed: a `deal_response`
   field that uses no slot; the proposer alone pays the deal cost.
2. **Retaliation modes are undefined.** Proposed: mirror = same cells and point
   change as the partner's last raise; sector-matched = same sectors, lowest
   tier; broad = all sectors, lowest tier.
3. **Exemption parameters disagree.** The vocabulary lists a sector; mechanics
   5.9 moves a partner-sector cell. Proposed: partner and sector.
4. **Bloc actions look unused in v1.** The only bloc (EU) is a single actor, so
   join/leave would always be masked. Confirm, or name the eligible blocs.
5. **Tariff visibility.** The heat-map shows the full matrix; agent and
   mechanics docs give each actor its row and column. Proposed: tariffs public.
6. **Hawkishness and aggression overlap.** Proposed: one value in v1.
7. **Personality in the observation.** Mechanics section 8 lists it there;
   the schema supplies it through the Personality component instead.
8. **Maximum padded sizes are not named.** Proposed: the upper ends of the
   Countries, Sectors, history and actions ranges.
