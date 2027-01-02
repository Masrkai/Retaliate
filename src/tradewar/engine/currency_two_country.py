"""C1 engine: two-country, one-sector reduced-form Currency War model.

Mirrors the structure and file protocol of tradewar/engine/two_country.py
while promoting exchange-rate index E[i] to the price driver per
docs/setting2.md sections 3, 4, and 6:
  - Lower E[i] = weaker currency (devaluation).
  - Bilateral relative FX ratio for importer i buying from exporter j is
    rel_fx = E[j] / E[i] (when i devalues, imports get dearer in i and
    i's exports get cheaper in j).
  - Mutual symmetric devaluation cancels rel_fx back to 1.0, leaving
    both countries with their domestic inflation and foreign-currency
    debt-service costs.

This module is the single payoff source for the C1 Nash benchmark in
tradewar/benchmark/currency_nash.py. Stdlib-only.
"""
import json
import sys
from pathlib import Path

try:
    from tradewar.engine.file_protocol import run as _run_file_protocol
except ImportError:  # run as a script file by the Godot bridge
    from file_protocol import run as _run_file_protocol

DEFAULT_CONFIG = (
    Path(__file__).resolve().parents[3]
    / "configs" / "world" / "currency_two_country.json"
)
ENGINE_ID = "currency_two_country_one_sector"


def load_config(path=None):
    with open(path or DEFAULT_CONFIG) as f:
        return json.load(f)


def country_ids(cfg):
    return [c["id"] for c in cfg["countries"]]


def _clamp_fx(level, cfg):
    lo = float(cfg.get("fx_min", 0.5))
    hi = float(cfg.get("fx_max", 1.5))
    return max(lo, min(hi, float(level)))


def compute_outcomes(fx_index, cfg):
    """Static outcomes for a per-country FX index dict {country_id: E[i]}.

    Components are logged separately per country (Setting 2 section 4.8):
      - consumer_loss: import-price pain from higher relative import price
      - producer_gain: domestic diversion gain when imports shrink
      - export_producer_gain: net gain/loss for exporters from competitiveness shift
      - imported_input_cost: one-step intermediate input cost in producer term
      - inflation_cost: domestic inflation bill from depreciation vs basket
      - debt_service_cost: foreign-currency debt service increase when E[i] < 1
    """
    phi = float(cfg["fx_pass_through"])
    elasticity = float(cfg["trade_elasticity"])
    input_share = float(cfg["imported_input_share"])
    diversion = float(cfg["domestic_diversion_share"])
    inflation_feed = float(cfg.get("inflation_feed", 0.35))
    debt_scale = float(cfg.get("debt_cost_scale", 1.0))
    by_id = {c["id"]: c for c in cfg["countries"]}
    fx = {cid: _clamp_fx(fx_index.get(cid, 1.0), cfg) for cid in by_id}

    components = {
        cid: {
            "consumer_loss": 0.0,
            "producer_gain": 0.0,
            "export_producer_gain": 0.0,
            "imported_input_cost": 0.0,
            "inflation_cost": 0.0,
            "debt_service_cost": 0.0,
            "import_price_change": 0.0,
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
            rel_fx = fx[exporter_id] / fx[i]
            price_delta = phi * (rel_fx - 1.0)
            price_factor = max(0.05, 1.0 + price_delta)
            multiplier = price_factor ** -elasticity
            quantity = max(0.0, multiplier * flow)
            displaced = flow - quantity  # >0 imports fell; <0 imports surged

            components[i]["import_price_change"] += price_delta
            if price_delta > 0.0:
                components[i]["consumer_loss"] += (
                    price_delta * quantity + 0.5 * price_delta * max(displaced, 0.0)
                )
                components[i]["producer_gain"] += (
                    0.5 * price_delta * diversion * max(displaced, 0.0)
                )
                components[i]["imported_input_cost"] += (
                    price_delta * input_base * multiplier
                )
                components[exporter_id]["export_producer_gain"] -= (
                    0.5 * price_delta * max(displaced, 0.0)
                )
            elif price_delta < 0.0:
                gain = -price_delta
                components[i]["consumer_loss"] -= (
                    gain * flow + 0.5 * gain * max(-displaced, 0.0)
                )
                components[i]["producer_gain"] -= (
                    0.5 * gain * diversion * max(-displaced, 0.0)
                )
                components[i]["imported_input_cost"] -= gain * input_base
                components[exporter_id]["export_producer_gain"] += (
                    0.5 * gain * max(-displaced, 0.0)
                    + gain * max(quantity - flow, 0.0) * 0.25
                )

            baseline_volume += flow
            volume += quantity

    countries = {}
    for cid, comp in components.items():
        c = by_id[cid]
        gdp = float(c["gdp"])
        depreciation = max(0.0, 1.0 / fx[cid] - 1.0)
        debt_share = float(c.get("foreign_debt_share", 0.0))
        # Basket depreciation creates domestic inflation & debt-service bills
        # even when partners match the devaluation (rel_fx == 1.0).
        comp["inflation_cost"] = inflation_feed * depreciation * float(c["domestic_output"])
        comp["debt_service_cost"] = debt_scale * debt_share * depreciation * gdp

        welfare = (
            -comp["consumer_loss"]
            + comp["producer_gain"]
            + comp["export_producer_gain"]
            - comp["imported_input_cost"]
            - comp["inflation_cost"]
            - comp["debt_service_cost"]
        )
        countries[cid] = {
            **comp,
            "fx_index": fx[cid],
            "depreciation": depreciation,
            "welfare_change": welfare,
            "welfare_pct_gdp": 100.0 * welfare / gdp if gdp else 0.0,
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
    ids = country_ids(cfg)
    by_id = {c["id"]: c for c in cfg["countries"]}
    fx = {cid: 1.0 for cid in ids}
    return {
        "type": "state",
        "engine": ENGINE_ID,
        "setting": "currency_war",
        "version": 1,
        "turn": 1,
        "sector": cfg["sector"]["id"],
        "countries": ids,
        "fx_index": fx,
        "fx_reserves": {cid: float(by_id[cid].get("fx_reserves_start", 100.0)) for cid in ids},
        "pending": {},
        "events": [],
        "outcomes": compute_outcomes(fx, cfg),
    }


def apply_action(state, payload, cfg):
    actor = payload["actor"]
    ids = country_ids(cfg)
    if actor not in ids:
        raise ValueError(f"unknown actor: {actor}")
    kind = payload.get("type")
    if kind == "do_nothing":
        state["events"] = [f"Turn {state['turn']}: {actor} holds steady."]
        return state
    tier = payload.get("tier", "medium")
    steps = cfg.get("fx_step_tiers", {"low": 0.05, "medium": 0.10, "high": 0.15})
    if tier not in steps:
        raise ValueError(f"unknown tier: {tier}")
    step = float(steps[tier])
    cur = float(state["pending"].get(actor, state["fx_index"][actor]))
    if kind == "devalue":
        target = _clamp_fx(cur - step, cfg)
    elif kind == "appreciate":
        target = _clamp_fx(cur + step, cfg)
    elif kind in ("intervene_sell", "intervene_buy"):
        by_id = {c["id"]: c for c in cfg["countries"]}
        frac = float(cfg.get("intervention_cost_gdp_fraction", {}).get(tier, 0.02))
        cost = frac * float(by_id[actor]["gdp"])
        if kind == "intervene_sell":
            if float(state["fx_reserves"][actor]) + 1e-12 < cost:
                raise ValueError(f"{actor} lacks FX reserves for intervention")
            state["fx_reserves"][actor] = max(0.0, float(state["fx_reserves"][actor]) - cost)
            target = _clamp_fx(cur + step, cfg)
        else:
            state["fx_reserves"][actor] = float(state["fx_reserves"][actor]) + cost
            target = _clamp_fx(cur - step, cfg)
    else:
        raise ValueError(f"unknown action type: {kind}")
    state["pending"][actor] = target
    state["events"] = [
        f"Turn {state['turn']}: {actor} queued {kind} ({tier}) -> E={target:.3f}."
    ]
    return state


def end_turn(state, _payload, cfg):
    events = []
    for actor, target in state.get("pending", {}).items():
        level = _clamp_fx(target, cfg)
        state["fx_index"][actor] = level
        events.append(f"{actor} FX index now {level:.3f}.")
    state["pending"] = {}
    state["turn"] += 1
    state["events"] = events or ["No FX changes this turn."]
    state["outcomes"] = compute_outcomes(state["fx_index"], cfg)
    return state


def handle(state, payload, cfg):
    kind = payload.get("type")
    if kind == "reset":
        return initial_state(cfg)
    if kind == "get_state":
        return state
    if kind in ("devalue", "appreciate", "intervene_buy", "intervene_sell", "do_nothing"):
        return apply_action(state, payload, cfg)
    if kind == "end_turn":
        return end_turn(state, payload, cfg)
    raise ValueError(f"unknown request type: {kind}")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    return _run_file_protocol(argv, handle, initial_state, load_config)


if __name__ == "__main__":
    raise SystemExit(main())
