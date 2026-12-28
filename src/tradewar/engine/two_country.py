"""M1 engine: two-country, one-sector reduced-form trade model.

Implements the shape decisions canonical in
docs/components/game_mechanics.md: global pass-through with exporter
absorption (5.2), constant-elasticity volume response floored at zero
(5.3), domestic diversion of displaced demand (5.4), one-step
imported-input cost charged in the producer term (5.5), revenue as
rate times post-change border value (5.7), and welfare as consumer +
producer + revenue with no separate terms-of-trade term and no
approval term (5.8). Numeric starting points live in
docs/parameters.md section 1 and are mirrored in
configs/world/two_country_one_sector.json; country/flow values there
are a synthetic calibration, not measured data.

This module is the single payoff source for the Nash benchmark in
tradewar/benchmark/nash.py, so the engine and the benchmark cannot
drift apart. Agents are external (docs/components/agent.md): this
engine only validates, queues (1-turn implementation lag), applies,
and computes outcomes. It is stdlib-only for now; the JAX/vectorized
production engine is M3 in docs/setting1.md (Roadmap).
"""
import json
import sys
from pathlib import Path

try:
    from tradewar.engine.file_protocol import run as _run_file_protocol
except ImportError:  # run as a script file (sys.path[0] is this dir)
    from file_protocol import run as _run_file_protocol

DEFAULT_CONFIG = (
    Path(__file__).resolve().parents[3]
    / "configs" / "world" / "two_country_one_sector.json"
)
ENGINE_ID = "two_country_one_sector"


def load_config(path=None):
    with open(path or DEFAULT_CONFIG) as f:
        return json.load(f)


def country_ids(cfg):
    return [c["id"] for c in cfg["countries"]]


def _clamp_level(level, cfg):
    return max(0.0, min(float(cfg["tariff_ceiling"]), float(level)))


def _empty_tariffs(cfg):
    ids = country_ids(cfg)
    return {i: {j: 0.0 for j in ids if j != i} for i in ids}


def compute_outcomes(tariffs, cfg):
    """Static outcomes for an effective tariff matrix (importer -> exporter).

    For each directed flow (exporter j sells to importer i, baseline
    value F): the landed price rises by pass-through * t, the exporter
    absorbs the rest, and volume responds with constant elasticity.
    Components are logged separately per country (Mechanics 5.8);
    welfare_change sums them with input costs and export-producer
    losses included in the producer term. The imported-input base of
    a country is its imported-input share of domestic output; with
    exactly two countries it is sourced from the single partner.
    """
    phi = float(cfg["pass_through"])
    elasticity = float(cfg["trade_elasticity"])
    input_share = float(cfg["imported_input_share"])
    diversion = float(cfg["domestic_diversion_share"])
    by_id = {c["id"]: c for c in cfg["countries"]}

    components = {
        cid: {
            "consumer_loss": 0.0,
            "producer_gain": 0.0,
            "imported_input_cost": 0.0,
            "export_producer_loss": 0.0,
            "tariff_revenue": 0.0,
        }
        for cid in by_id
    }
    baseline_volume = 0.0
    volume = 0.0
    for importer in cfg["countries"]:
        i = importer["id"]
        input_base = input_share * float(importer["domestic_output"])
        for exporter_id, flow in importer["imports_from"].items():
            flow = float(flow)
            t = _clamp_level(tariffs.get(i, {}).get(exporter_id, 0.0), cfg)
            multiplier = (1.0 + phi * t) ** -elasticity
            quantity = multiplier * flow
            border_factor = max(0.0, 1.0 - (1.0 - phi) * t)
            displaced = flow - quantity

            components[i]["tariff_revenue"] += t * border_factor * quantity
            components[i]["consumer_loss"] += (
                phi * t * quantity + 0.5 * phi * t * displaced
            )
            components[i]["producer_gain"] += (
                0.5 * phi * t * diversion * displaced
            )
            components[i]["imported_input_cost"] += phi * t * input_base * multiplier
            components[exporter_id]["export_producer_loss"] += (
                (1.0 - phi) * t * quantity
                + 0.5 * (1.0 - phi) * t * displaced
            )
            baseline_volume += flow
            volume += quantity

    countries = {}
    for cid, comp in components.items():
        welfare = (
            -comp["consumer_loss"]
            + comp["producer_gain"]
            - comp["imported_input_cost"]
            - comp["export_producer_loss"]
            + comp["tariff_revenue"]
        )
        countries[cid] = {
            **comp,
            "welfare_change": welfare,
            "welfare_pct_gdp": 100.0 * welfare / float(by_id[cid]["gdp"]),
        }
    return {
        "countries": countries,
        "baseline_world_trade_volume": baseline_volume,
        "world_trade_volume": volume,
        "world_trade_index": (
            100.0 * volume / baseline_volume if baseline_volume else 100.0
        ),
    }


def initial_state(cfg):
    tariffs = _empty_tariffs(cfg)
    return {
        "type": "state",
        "engine": ENGINE_ID,
        "version": 1,
        "turn": 1,
        "sector": cfg["sector"]["id"],
        "countries": country_ids(cfg),
        "tariffs": tariffs,
        "pending": {},
        "events": [],
        "outcomes": compute_outcomes(tariffs, cfg),
    }


def apply_set_tariff(state, payload, cfg):
    actor = payload["actor"]
    partner = payload["partner"]
    ids = country_ids(cfg)
    if actor not in ids or partner not in ids:
        raise ValueError(f"unknown actor/partner: {actor}/{partner}")
    if actor == partner:
        raise ValueError("an actor cannot tariff itself")
    level = _clamp_level(payload["level"], cfg)
    state["pending"].setdefault(actor, {})[partner] = level
    state["events"] = [
        f"Turn {state['turn']}: {actor} queued {level:.0%} on {partner}; "
        "applies at end of turn."
    ]
    return state


def end_turn(state, payload, cfg):
    events = []
    for actor, partners in state["pending"].items():
        for partner, level in partners.items():
            level = _clamp_level(level, cfg)
            state["tariffs"][actor][partner] = level
            events.append(f"{actor} tariff on {partner} now {level:.0%}.")
    state["pending"] = {}
    state["turn"] += 1
    state["events"] = events or ["No tariff changes this turn."]
    state["outcomes"] = compute_outcomes(state["tariffs"], cfg)
    return state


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
