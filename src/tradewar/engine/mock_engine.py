"""M0 bridge-spike engine: a deterministic, stdlib-only mock world.

Godot never computes outcomes (docs/components/visuals.md): it writes a
JSON request file, this process loads/saves a JSON state file, computes
the turn, and writes a JSON response. One-shot process per request is
the spike protocol; see the bridge spike verdict in visuals.md.

This is NOT the production economy of docs/components/game_mechanics.md.
Trade shares and coefficients are stylized placeholders from
configs/world/mock_world.json, pending the Persons 1+2 kickoff, the
baseline lock, and Person 4's library/JAX spike. AI actors use a simple
tit-for-tat classical core as a stand-in (docs/components/agent.md).
"""
import json
import sys
from pathlib import Path

try:
    from tradewar.engine.file_protocol import run as _run_file_protocol
except ImportError:  # run as a script file by the Godot bridge (sys.path[0] is this dir)
    from file_protocol import run as _run_file_protocol

DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "world" / "mock_world.json"
APPROVAL_START = 50.0  # starting point in docs/parameters.md section 1


def load_config(path=None):
    with open(path or DEFAULT_CONFIG) as f:
        return json.load(f)


def _empty_matrix(cfg):
    actors = [a["id"] for a in cfg["actors"]]
    sectors = [s["id"] for s in cfg["sectors"]]
    return {
        i: {j: {s: 0.0 for s in sectors} for j in actors}
        for i in actors
    }


def compute_metrics(state, cfg):
    """Stylized placeholder metrics from effective tariffs only."""
    actors = cfg["actors"]
    ids = [a["id"] for a in actors]
    weights = {a["id"]: a["weight"] for a in actors}
    total_weight = sum(weights.values())
    coef = cfg["coefficients"]
    tariffs = state["tariffs"]

    def avg(i, j):
        vals = tariffs[i][j].values()
        return sum(vals) / len(vals)

    metrics = {}
    weighted_tariff_sum = 0.0
    for a in ids:
        own_cost = sum((weights[j] / total_weight) * avg(a, j) for j in ids if j != a)
        foreign_pressure = sum(
            (weights[j] / total_weight) * avg(j, a) for j in ids if j != a
        )
        gdp_index = (
            100.0
            - coef["consumer_loss"] * own_cost * 100.0
            + coef["terms_of_trade_gain"] * foreign_pressure * 100.0
        )
        revenue = coef["revenue_per_weighted_tariff"] * sum(
            weights[j] * avg(a, j) for j in ids if j != a
        )
        approval = (
            APPROVAL_START
            + coef["approval_revenue_weight"] * revenue
            - coef["approval_gdp_weight"] * (100.0 - gdp_index)
        )
        metrics[a] = {
            "gdp_index": round(gdp_index, 2),
            "approval": round(max(0.0, min(100.0, approval)), 2),
            "revenue_bn_mock": round(revenue, 2),
        }
        weighted_tariff_sum += sum(weights[j] * avg(a, j) for j in ids if j != a)
    state["metrics"] = metrics
    state["world_trade_index"] = round(
        100.0 * (1.0 - 0.5 * weighted_tariff_sum / total_weight), 2
    )
    return state


def initial_state(cfg):
    state = {
        "type": "state",
        "turn": 1,
        "actors": [a["id"] for a in cfg["actors"]],
        "sectors": [s["id"] for s in cfg["sectors"]],
        "tariffs": _empty_matrix(cfg),
        "pending": {},
        "events": [],
    }
    return compute_metrics(state, cfg)


def _set_pending(state, actor, partner, sector, level):
    state["pending"].setdefault(actor, {}).setdefault(partner, {})[sector] = level


def apply_set_tariff(state, payload, cfg):
    actor = payload["actor"]
    partner = payload["partner"]
    sector = payload["sector"]
    ids = [a["id"] for a in cfg["actors"]]
    sectors = [s["id"] for s in cfg["sectors"]]
    if actor not in ids or partner not in ids:
        raise ValueError(f"unknown actor/partner: {actor}/{partner}")
    if actor == partner:
        raise ValueError("an actor cannot tariff itself in the spike")
    if sector not in sectors:
        raise ValueError(f"unknown sector: {sector}")
    level = max(0.0, min(float(cfg["tariff_ceiling"]), float(payload["level"])))
    _set_pending(state, actor, partner, sector, level)
    state["events"] = [
        f"Turn {state['turn']}: {actor} queued {level:.0%} on {partner} ({sector}); applies at end of turn."
    ]
    return state


def end_turn(state, payload, cfg):
    player = payload.get("actor", "USA")
    ids = [a["id"] for a in cfg["actors"]]
    sectors = [s["id"] for s in cfg["sectors"]]
    events = []
    # Classical tit-for-tat stand-in: every non-player actor matches the
    # effective tariffs aimed at it, sector for sector.
    for a in ids:
        if a == player:
            continue
        for b in ids:
            if b == a:
                continue
            for s in sectors:
                incoming = state["tariffs"][b][a][s]
                if incoming <= 0:
                    continue
                queued = state["pending"].get(a, {}).get(b, {}).get(s)
                current = queued if queued is not None else state["tariffs"][a][b][s]
                if current < incoming:
                    _set_pending(state, a, b, s, incoming)
                    events.append(
                        f"{a} retaliates: {incoming:.0%} on {b} ({s})."
                    )
    # Apply everything queued this turn (implementation lag: 1 turn).
    for a, partners in state["pending"].items():
        for b, sector_map in partners.items():
            state["tariffs"][a][b].update(sector_map)
    state["pending"] = {}
    state["turn"] += 1
    state["events"] = events or ["No retaliation this turn."]
    return compute_metrics(state, cfg)


def handle(state, payload, cfg):
    kind = payload.get("type")
    if kind == "reset":
        return initial_state(cfg)
    if kind == "get_state":
        return state
    if kind == "set_tariff":
        return apply_set_tariff(state, payload, cfg)
    if kind == "end_turn":
        return end_turn(state, payload, cfg)
    raise ValueError(f"unknown request type: {kind}")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    return _run_file_protocol(argv, handle, initial_state, load_config)


if __name__ == "__main__":
    raise SystemExit(main())
