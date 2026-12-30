"""M6 scenario presets (configs/scenarios/): initial tariffs + win/lose.

A preset is data only: seeded initial tariff cells plus win/lose
conditions over engine metrics (approval, world trade index,
welfare, turn). ``check_outcome`` evaluates conditions against a
live state; all win conditions met -> won, any lose condition met
-> lost (lose checked first), otherwise ongoing.
"""
import json
from pathlib import Path

from tradewar.engine import multi_country

SCENARIOS_DIR = Path(__file__).resolve().parents[3] / "configs" / "scenarios"
OPERATORS = {
    ">=": lambda a, b: a >= b,
    "<=": lambda a, b: a <= b,
    ">": lambda a, b: a > b,
    "<": lambda a, b: a < b,
}


def load_scenario(scenario_id=None, path=None):
    if path is None:
        if not scenario_id:
            raise ValueError("load_scenario needs an id or a path")
        path = SCENARIOS_DIR / f"{scenario_id}.json"
    with open(path) as f:
        scenario = json.load(f)
    validate_scenario(scenario)
    return scenario


def validate_scenario(scenario):
    for field in ("id", "name", "human_actor", "win", "lose"):
        if field not in scenario:
            raise ValueError(f"scenario missing field: {field}")
    for bucket in ("win", "lose"):
        for condition in scenario[bucket]:
            if condition.get("metric") not in (
                "approval", "world_trade_index", "welfare_pct_gdp",
                "average_tariff", "turn",
            ):
                raise ValueError(f"unknown scenario metric: {condition.get('metric')}")
            if condition.get("op") not in OPERATORS:
                raise ValueError(f"unknown scenario operator: {condition.get('op')}")
    return scenario


def apply_scenario(cfg, scenario):
    """Fresh initial state with the preset's tariff cells applied."""
    state = multi_country.initial_state(cfg)
    state["scenario"] = scenario
    ceiling = float(cfg["tariff_ceiling"])
    for actor, partners in scenario.get("initial_tariffs", {}).items():
        for partner, sectors in partners.items():
            for sector, level in sectors.items():
                if actor not in multi_country.country_ids(cfg):
                    raise ValueError(f"unknown initial actor: {actor}")
                if partner not in multi_country.country_ids(cfg) or partner == actor:
                    raise ValueError(f"unknown initial partner: {partner}")
                if sector not in multi_country.sector_ids(cfg):
                    raise ValueError(f"unknown initial sector: {sector}")
                state["tariffs"][actor][partner][sector] = max(
                    0.0, min(ceiling, float(level))
                )
    return multi_country._normalize_state(state, cfg)


def _metric_value(state, cfg, condition):
    metric = condition["metric"]
    actor = condition.get("actor")
    if metric == "turn":
        return float(state["turn"])
    if metric == "world_trade_index":
        return float(state["outcomes"]["world_trade_index"])
    if metric == "approval":
        return float(state["approval"][actor])
    if metric == "welfare_pct_gdp":
        return float(state["outcomes"]["countries"][actor]["welfare_pct_gdp"])
    if metric == "average_tariff":
        partners = [p for p in multi_country.country_ids(cfg) if p != actor]
        cells = [
            state["tariffs"][actor][p][s]
            for p in partners for s in multi_country.sector_ids(cfg)
        ]
        return sum(cells) / len(cells) if cells else 0.0
    raise ValueError(f"unknown scenario metric: {metric}")


def check_outcome(state, cfg, scenario):
    """Evaluate win/lose conditions. Lose conditions take precedence."""
    def evaluate(bucket):
        rows = []
        for condition in scenario[bucket]:
            value = _metric_value(state, cfg, condition)
            met = OPERATORS[condition["op"]](value, float(condition["threshold"]))
            rows.append({**condition, "value": value, "met": met})
        return rows

    lose_checks = evaluate("lose")
    win_checks = evaluate("win")
    if any(row["met"] for row in lose_checks):
        status = "lost"
    elif win_checks and all(row["met"] for row in win_checks):
        status = "won"
    else:
        status = "ongoing"
    return {"status": status, "win_checks": win_checks, "lose_checks": lose_checks}
