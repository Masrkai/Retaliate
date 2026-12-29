"""Headless turn controller (M2): observations -> grouped cores -> engine step.

Batch-first per docs/components/agent.md 7.5: contexts for a whole policy
group are built once, each registered core is called once per group per
turn, and the engine applies one batched constraint-filter pass. The same
controller serves the Godot file protocol (engine excludes the human
player there) and headless tournaments.
"""
import random
import zlib

from tradewar.agents.registry import get_core
from tradewar.agents.schemas import make_context, validate_action
from tradewar.engine import multi_country


def make_rngs(cfg, seed, actors=None):
    """One seeded RNG stream per actor (agent.md 7.1: everything seeded)."""
    base = int(seed) + int(cfg.get("seed", 0))
    return {
        actor: random.Random(base * 1000003 + zlib.crc32(actor.encode()))
        for actor in (actors or multi_country.country_ids(cfg))
    }


def build_contexts(state, cfg, composition, actors=None):
    sectors = multi_country.sector_ids(cfg)
    contexts = []
    for actor in (actors or multi_country.country_ids(cfg)):
        if actor not in composition:
            raise ValueError(f"no composition entry for {actor}")
        contexts.append(
            make_context(
                actor,
                multi_country.build_observation(state, cfg, actor),
                multi_country.build_mask(state, cfg, actor),
                composition[actor].get("personality", {}),
                sectors,
            )
        )
    return contexts


def collect_actions(contexts, composition, rngs):
    """Call each policy group's core once; validate every returned action."""
    groups = {}
    for ctx in contexts:
        core = composition[ctx["actor"]]["core"]
        groups.setdefault(core, []).append(ctx)
    actions_by_actor = {}
    for core_name, group in groups.items():
        decided = get_core(core_name)(group, rngs)
        for ctx in group:
            actor = ctx["actor"]
            actions = decided.get(actor) or [{"type": "do_nothing"}]
            for action in actions:
                validate_action(
                    action,
                    actor,
                    ctx["observation"]["actors"],
                    ctx["observation"]["sectors"],
                )
            actions_by_actor[actor] = actions
    return actions_by_actor


def run_turn(state, cfg, composition, rngs):
    """One simultaneous-agent turn. Returns (state, actions_by_actor)."""
    contexts = build_contexts(state, cfg, composition)
    actions = collect_actions(contexts, composition, rngs)
    multi_country.end_turn(state, {}, cfg, agent_actions=actions)
    return state, actions


def run_episode(cfg, composition, turns=20, seed=0, state=None):
    """Headless classical-vs-classical episode with a per-turn trajectory log."""
    state = state if state is not None else multi_country.initial_state(cfg)
    rngs = make_rngs(cfg, seed)
    trajectory = []
    actions_by_turn = []
    for _ in range(int(turns)):
        state, actions = run_turn(state, cfg, composition, rngs)
        actions_by_turn.append(actions)
        outcomes = state["outcomes"]
        trajectory.append({
            "turn": state["turn"] - 1,
            "world_trade_index": outcomes["world_trade_index"],
            "welfare_pct_gdp": {
                cid: outcomes["countries"][cid]["welfare_pct_gdp"]
                for cid in multi_country.country_ids(cfg)
            },
            "approval": dict(state["approval"]),
            "average_tariff": {
                cid: _average_tariff(state, cfg, cid)
                for cid in multi_country.country_ids(cfg)
            },
        })
    return {"final_state": state, "trajectory": trajectory, "actions_by_turn": actions_by_turn}


def save_game(path, state, cfg, composition, seed=0, actions_by_turn=None):
    """Persist a game as JSON: state plus the recorded actions for replay."""
    import copy
    import json
    from pathlib import Path

    record = {
        "schema_version": multi_country.SCHEMA_VERSION,
        "engine": multi_country.ENGINE_ID,
        "seed": int(seed),
        "composition": copy.deepcopy(composition),
        "actions_by_turn": copy.deepcopy(actions_by_turn or []),
        "state": json.loads(json.dumps(state)),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n")
    return record


def load_game(path):
    """Load a save_game record; schema mismatch fails loudly."""
    import json
    from pathlib import Path

    record = json.loads(Path(path).read_text())
    if record.get("schema_version") != multi_country.SCHEMA_VERSION:
        raise ValueError(
            f"save schema version {record.get('schema_version')!r} "
            f"!= supported {multi_country.SCHEMA_VERSION}"
        )
    return record


def replay_to_turn(record, cfg, turn):
    """Rebuild the state at `turn` by re-applying recorded actions.

    Recorded actions (not RNG streams) drive the replay, so the
    reconstruction is deterministic even for stochastic cores.
    """
    actions_by_turn = record.get("actions_by_turn", [])
    turn = int(turn)
    if turn < 1 or turn > len(actions_by_turn) + 1:
        raise ValueError(f"turn {turn} outside recorded replay range")
    state = multi_country.initial_state(cfg)
    for actions in actions_by_turn[: turn - 1]:
        multi_country.end_turn(state, {}, cfg, agent_actions=actions)
    return state


def replay_game(record, cfg):
    """Replay every recorded turn; returns the reconstructed final state."""
    return replay_to_turn(record, cfg, len(record.get("actions_by_turn", [])) + 1)


def what_if(record, cfg, turn, alternative_actions):
    """Rewind to `turn`, apply different actions for that one turn."""
    state = replay_to_turn(record, cfg, turn)
    multi_country.end_turn(state, {}, cfg, agent_actions=alternative_actions)
    return state


def _average_tariff(state, cfg, actor):
    values = [
        state["tariffs"][actor][partner][sector]
        for partner in multi_country.country_ids(cfg)
        if partner != actor
        for sector in multi_country.sector_ids(cfg)
    ]
    return sum(values) / len(values) if values else 0.0
