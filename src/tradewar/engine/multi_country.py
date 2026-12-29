"""M2 engine: selected-actor (8) by sector (5) reduced-form trade model.

Generalizes the M1 two-country payoff (tradewar/engine/two_country.py,
the Nash oracle, left untouched) to the actor set in docs/selected.md
and the interim sectors in configs/world/mock_world.json. Shapes follow
docs/components/game_mechanics.md: global pass-through with exporter
absorption (5.2), constant-elasticity volume response floored at zero
(5.3), domestic diversion then proportional third-country/RoW diversion
(5.4), one-step imported-input cost in the producer term (5.5), revenue
as rate times post-change border value (5.7), welfare as consumer +
producer + revenue with no separate terms-of-trade term (5.8), and
political-capital costs, action budget, and 1-turn implementation lag
(5.1). Approval is a stateful meter updated in end_turn (5.8); the pure
compute_outcomes payoff stays stateless so it can be reused and tested
like the M1 oracle. Numeric starting points live in
docs/parameters.md section 1 and are mirrored in
configs/world/stylized_world.json; country/flow values there are a
synthetic stylized calibration, not measured data (real calibration is
M7). Baseline flows come from baseline_flows below: the measured
baseline_flows_bn matrix when the config carries one (real_world_2023),
else the legacy separable derivation from import shares and export mixes.

Retaliation is emergent from agent choices only (Mechanics 5.10): this
engine contains no retaliation rule. In file-protocol mode end_turn runs
the registered classical roster for every actor except the human player
(see tradewar/game/controller.py); headless callers pass agent actions
explicitly. Deals, subsidies, disputes, blocs, and shocks are deferred
past M2. Stdlib-only here; the JAX vectorized engine is M3.
"""
import copy
import json
import random
import sys
import zlib
from pathlib import Path

try:
    from tradewar.engine.file_protocol import run as _run_file_protocol
except ImportError:  # run as a script file (sys.path[0] is this dir)
    from file_protocol import run as _run_file_protocol

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "world" / "stylized_world.json"
DEFAULT_ROSTER = REPO_ROOT / "configs" / "agents" / "classical_roster.json"
ENGINE_ID = "multi_country_stylized"
ROW_ID = "ROW"
SCHEMA_VERSION = 1


def load_config(path=None):
    with open(path or DEFAULT_CONFIG) as f:
        cfg = json.load(f)
    validate_config(cfg)
    return cfg


def validate_config(cfg):
    ids = [c["id"] for c in cfg["countries"]]
    if len(ids) != len(set(ids)) or not ids:
        raise ValueError("country ids must be unique and non-empty")
    sectors = [s["id"] for s in cfg["sectors"]]
    if len(sectors) != len(set(sectors)) or not sectors:
        raise ValueError("sector ids must be unique and non-empty")
    for country in cfg["countries"]:
        for field in ("output_share", "export_mix", "lobbying"):
            values = country[field]
            for sector in sectors:
                if sector not in values:
                    raise ValueError(f"{country['id']} missing {field}[{sector}]")
        if abs(sum(country["output_share"].values()) - 1.0) > 1e-6:
            raise ValueError(f"{country['id']} output_share must sum to 1")
        if abs(sum(country["export_mix"].values()) - 1.0) > 1e-6:
            raise ValueError(f"{country['id']} export_mix must sum to 1")
        share_sum = sum(country["import_shares"].values())
        if abs(share_sum - 1.0) > 1e-6:
            raise ValueError(f"{country['id']} import_shares must sum to 1 (incl. ROW)")
        for exporter in country["import_shares"]:
            if exporter != ROW_ID and exporter not in ids:
                raise ValueError(f"{country['id']} imports from unknown actor {exporter}")
    if abs(sum(cfg["row_export_mix"].values()) - 1.0) > 1e-6:
        raise ValueError("row_export_mix must sum to 1")
    flows_bn = cfg.get("baseline_flows_bn")
    if flows_bn is not None:
        if not isinstance(flows_bn, dict):
            raise ValueError("baseline_flows_bn must be a dict importer->exporter->sector")
        known_exporters = set(ids) | {ROW_ID}
        for importer, by_exporter in flows_bn.items():
            if importer not in ids:
                raise ValueError(f"baseline_flows_bn unknown importer {importer}")
            if not isinstance(by_exporter, dict):
                raise ValueError(f"baseline_flows_bn[{importer}] must be a dict by exporter")
            for exporter, by_sector in by_exporter.items():
                if exporter not in known_exporters:
                    raise ValueError(f"baseline_flows_bn unknown exporter {exporter}")
                if exporter == importer:
                    raise ValueError(f"baseline_flows_bn self-flow for {importer}")
                if not isinstance(by_sector, dict):
                    raise ValueError(
                        f"baseline_flows_bn[{importer}][{exporter}] must be a dict by sector"
                    )
                for sector, value in by_sector.items():
                    if sector not in sectors:
                        raise ValueError(f"baseline_flows_bn unknown sector {sector}")
                    amount = float(value)
                    if amount < 0 or amount != amount or amount in (float("inf"), float("-inf")):
                        raise ValueError(
                            f"baseline_flows_bn[{importer}][{exporter}][{sector}] "
                            "must be finite and non-negative"
                        )


def country_ids(cfg):
    return [c["id"] for c in cfg["countries"]]


def sector_ids(cfg):
    return [s["id"] for s in cfg["sectors"]]


def _by_id(cfg):
    return {c["id"]: c for c in cfg["countries"]}


def domestic_output(cfg, country_id, sector_id):
    country = _by_id(cfg)[country_id]
    scale = float(cfg.get("domestic_output_share_of_gdp", 1.0))
    return float(country["gdp"]) * scale * float(country["output_share"][sector_id])


def lobbying_weights(cfg, country_id):
    """Per-sector lobbying multipliers, mean-normalized to 1 (Mechanics 5.6)."""
    raw = _by_id(cfg)[country_id]["lobbying"]
    mean = sum(float(v) for v in raw.values()) / len(raw)
    if mean <= 0:
        raise ValueError(f"{country_id} lobbying weights must be positive on average")
    return {s: float(v) / mean for s, v in raw.items()}


def baseline_flows(cfg):
    """Baseline F[i,j,s] in bn USD: importer -> exporter -> sector.

    Measured configs carry baseline_flows_bn (same indexing, bn USD,
    from BACI - see tools/build_baseline.py); it is returned dense
    (every actor plus ROW for every importer, zero-filled). Configs
    without it keep the legacy separable derivation
    GDP[i] * openness[i] * share[i,j] * mix[j,s]. Exporters include ROW.
    """
    sectors = sector_ids(cfg)
    flows_bn = cfg.get("baseline_flows_bn")
    if flows_bn is not None:
        exporters = country_ids(cfg) + [ROW_ID]
        return {
            importer["id"]: {
                exporter: {
                    s: float(
                        flows_bn.get(importer["id"], {}).get(exporter, {}).get(s, 0.0)
                    )
                    for s in sectors
                }
                for exporter in exporters
            }
            for importer in cfg["countries"]
        }
    by_id = _by_id(cfg)
    mixes = {cid: c["export_mix"] for cid, c in by_id.items()}
    mixes[ROW_ID] = cfg["row_export_mix"]
    flows = {}
    for importer in cfg["countries"]:
        i = importer["id"]
        total_imports = float(importer["gdp"]) * float(importer["openness"])
        flows[i] = {}
        for exporter, share in importer["import_shares"].items():
            flows[i][exporter] = {
                s: total_imports * float(share) * float(mixes[exporter][s])
                for s in sectors
            }
    return flows


def _clamp_level(level, cfg):
    return max(0.0, min(float(cfg["tariff_ceiling"]), float(level)))


def _empty_tariffs(cfg):
    ids = country_ids(cfg)
    sectors = sector_ids(cfg)
    return {
        i: {j: {s: 0.0 for s in sectors} for j in ids}
        for i in ids
    }


def compute_outcomes(tariffs, cfg):
    """Static outcomes for an effective tariff tensor (importer->exporter->sector).

    Exporters include ROW as a passive supplier (Mechanics 5.4). Diversion:
    a domestic share of displaced demand goes to domestic production; the
    remainder is allocated to alternative suppliers in that sector in
    proportion to baseline shares excluding the targeted partner. Recipient
    producers (domestic or third-country) gain the same surplus-triangle
    term as the M1 domestic producer gain, split across recipients; the
    targeted exporter loses the absorption term exactly as in M1. The
    imported-input cost for (i, s) weights partner tariffs by baseline
    origin shares, reducing to the M1 formula for a single partner.
    """
    phi = float(cfg["pass_through"])
    elasticity = float(cfg["trade_elasticity"])
    input_share = float(cfg["imported_input_share"])
    diversion = float(cfg["domestic_diversion_share"])
    ids = country_ids(cfg)
    sectors = sector_ids(cfg)
    by_id = _by_id(cfg)
    flows = baseline_flows(cfg)

    def level(i, j, s):
        return _clamp_level(tariffs.get(i, {}).get(j, {}).get(s, 0.0), cfg)

    components = {
        cid: {
            "consumer_loss": 0.0,
            "producer_gain": 0.0,
            "diverted_producer_gain": 0.0,
            "imported_input_cost": 0.0,
            "export_producer_loss": 0.0,
            "tariff_revenue": 0.0,
            "diverted_volume": 0.0,
            "domestic_diverted_volume": 0.0,
            "baseline_imports": 0.0,
            "baseline_exports": 0.0,
        }
        for cid in ids
    }
    sector_components = {
        cid: {
            s: {
                "consumer_loss": 0.0,
                "producer_gain": 0.0,
                "diverted_producer_gain": 0.0,
                "imported_input_cost": 0.0,
                "export_producer_loss": 0.0,
                "tariff_revenue": 0.0,
                "baseline_imports": 0.0,
                "baseline_exports": 0.0,
                "domestic_output": domestic_output(cfg, cid, s),
            }
            for s in sectors
        }
        for cid in ids
    }
    post_flows = {i: {j: {s: 0.0 for s in sectors} for j in flows[i]} for i in ids}
    baseline_volume = 0.0

    for importer in cfg["countries"]:
        i = importer["id"]
        for s in sectors:
            total_sector = sum(flows[i][j][s] for j in flows[i])
            components[i]["baseline_imports"] += total_sector
            sector_components[i][s]["baseline_imports"] = total_sector
            cells = []
            for j in flows[i]:
                if j in by_id:
                    components[j]["baseline_exports"] += flows[i][j][s]
                    sector_components[j][s]["baseline_exports"] += flows[i][j][s]
            for j in flows[i]:
                flow = flows[i][j][s]
                baseline_volume += flow
                t = level(i, j, s)
                multiplier = (1.0 + phi * t) ** -elasticity
                quantity = multiplier * flow
                border_factor = max(0.0, 1.0 - (1.0 - phi) * t)
                displaced = max(flow - quantity, 0.0)
                post_flows[i][j][s] = quantity
                cells.append((j, flow, t, multiplier, displaced))
                comp_i = components[i]
                comp_i["tariff_revenue"] += t * border_factor * quantity
                comp_i["consumer_loss"] += phi * t * quantity + 0.5 * phi * t * displaced
                sector_components[i][s]["tariff_revenue"] += t * border_factor * quantity
                sector_components[i][s]["consumer_loss"] += (
                    phi * t * quantity + 0.5 * phi * t * displaced
                )
                if j in by_id:
                    loss = (1.0 - phi) * t * quantity + 0.5 * (1.0 - phi) * t * displaced
                    components[j]["export_producer_loss"] += loss
                    sector_components[j][s]["export_producer_loss"] += loss
            # One-step imported-input cost, origin-share weighted (5.5).
            if total_sector > 0:
                weighted = sum(
                    (flow / total_sector) * phi * t * multiplier
                    for _, flow, t, multiplier, _ in cells
                )
                input_cost = input_share * domestic_output(cfg, i, s) * weighted
                components[i]["imported_input_cost"] += input_cost
                sector_components[i][s]["imported_input_cost"] = input_cost
            # Diversion of displaced demand (5.4).
            for j, flow, t, _multiplier, displaced in cells:
                if displaced <= 0 or t <= 0:
                    continue
                domestic_qty = diversion * displaced
                components[i]["domestic_diverted_volume"] += domestic_qty
                gain = 0.5 * phi * t * domestic_qty
                components[i]["producer_gain"] += gain
                sector_components[i][s]["producer_gain"] += gain
                remainder = (1.0 - diversion) * displaced
                alt_total = total_sector - flow
                if remainder <= 0 or alt_total <= 0:
                    continue
                for k in flows[i]:
                    if k == j:
                        continue
                    qty = remainder * flows[i][k][s] / alt_total
                    post_flows[i][k][s] += qty
                    if k in by_id:
                        recipient_gain = 0.5 * phi * t * qty
                        components[k]["diverted_producer_gain"] += recipient_gain
                        components[k]["diverted_volume"] += qty
                        sector_components[k][s]["diverted_producer_gain"] += recipient_gain

    world_volume = sum(
        post_flows[i][j][s] for i in ids for j in post_flows[i] for s in sectors
    )
    world_index = 100.0 * world_volume / baseline_volume if baseline_volume else 100.0
    approval_cfg = cfg["approval"]
    reward_cfg = cfg["reward"]
    lobby = {cid: lobbying_weights(cfg, cid) for cid in ids}

    countries = {}
    for cid in ids:
        comp = components[cid]
        welfare = (
            -comp["consumer_loss"]
            + comp["producer_gain"]
            + comp["diverted_producer_gain"]
            - comp["imported_input_cost"]
            - comp["export_producer_loss"]
            + comp["tariff_revenue"]
        )
        gdp = float(by_id[cid]["gdp"])
        employment_signal = 0.0
        for s in sectors:
            sec = sector_components[cid][s]
            net = (
                sec["producer_gain"]
                + sec["diverted_producer_gain"]
                - sec["export_producer_loss"]
                - sec["imported_input_cost"]
            )
            sec["producer_net"] = net
            if sec["domestic_output"] > 0:
                employment_signal += lobby[cid][s] * net / sec["domestic_output"]
        employment_signal /= len(sectors)
        price_pain = comp["consumer_loss"] / comp["baseline_imports"] if comp["baseline_imports"] else 0.0
        approval_signal = (
            -float(approval_cfg["price_weight"]) * price_pain
            + float(approval_cfg["employment_weight"]) * employment_signal
        )
        collapse = (
            -float(reward_cfg["collapse_penalty"])
            if world_index < 100.0 * float(reward_cfg["collapse_threshold"])
            else 0.0
        )
        welfare_norm = welfare / gdp if gdp else 0.0
        countries[cid] = {
            **comp,
            "welfare_change": welfare,
            "welfare_pct_gdp": 100.0 * welfare_norm,
            "price_pain_fraction": price_pain,
            "employment_signal": employment_signal,
            "approval_signal": approval_signal,
            "sectors": sector_components[cid],
            "reward_components": {
                "welfare": welfare_norm,
                "approval": approval_signal,
                "sector_protection": employment_signal,
                "world_trade_collapse": collapse,
                "reputation": 0.0,
            },
        }
        countries[cid]["reward_equal_weight"] = sum(
            countries[cid]["reward_components"].values()
        )
    return {
        "countries": countries,
        "baseline_world_trade_volume": baseline_volume,
        "world_trade_volume": world_volume,
        "world_trade_index": world_index,
        "trade_flows": post_flows,
    }


def _approval_update(state, outcomes, cfg):
    approval_cfg = cfg["approval"]
    baseline = float(approval_cfg["baseline"])
    drift = float(approval_cfg["drift_back"])
    changes = {}
    for cid in country_ids(cfg):
        signal = outcomes["countries"][cid]["approval_signal"]
        current = float(state["approval"][cid])
        updated = current + drift * (baseline - current) + 100.0 * signal
        updated = max(0.0, min(100.0, updated))
        changes[cid] = updated - current
        state["approval"][cid] = updated
    return changes


def _sync_metrics(state, cfg):
    outcomes = state["outcomes"]
    metrics = {}
    for cid in country_ids(cfg):
        data = outcomes["countries"][cid]
        metrics[cid] = {
            "gdp_index": round(100.0 + data["welfare_pct_gdp"], 4),
            "approval": round(float(state["approval"][cid]), 4),
            "tariff_revenue": round(data["tariff_revenue"], 4),
            "revenue_bn_mock": round(data["tariff_revenue"], 4),
            "welfare_pct_gdp": round(data["welfare_pct_gdp"], 4),
            "reserves": round(float(state["reserves"][cid]), 4),
        }
    state["metrics"] = metrics
    state["world_trade_index"] = outcomes["world_trade_index"]
    # Pairwise baseline flows (bn USD) for the presentation layer: the
    # decision panel shows the selected partner/sector cell from this.
    state["baseline_flows"] = baseline_flows(cfg)
    return state


def _normalize_state(state, cfg):
    """Fill M2 fields on a fresh or legacy (M0 mock) persisted state."""
    ids = country_ids(cfg)
    sectors = sector_ids(cfg)
    state.update({
        "type": "state",
        "engine": ENGINE_ID,
        "version": 1,
        "schema_version": SCHEMA_VERSION,
        "actors": ids,
        "sectors": sectors,
        "row_id": ROW_ID,
    })
    state.setdefault("turn", 1)
    tariffs = _empty_tariffs(cfg)
    old_tariffs = state.get("tariffs", {})
    for i in ids:
        for j in ids:
            for s in sectors:
                tariffs[i][j][s] = _clamp_level(
                    old_tariffs.get(i, {}).get(j, {}).get(s, 0.0), cfg
                )
    state["tariffs"] = tariffs
    if not isinstance(state.get("pending"), dict):
        state["pending"] = {}
    if not isinstance(state.get("pending_costs"), dict):
        state["pending_costs"] = {}
    for cid in ids:
        _recompute_pending_costs(state, cid, cfg)
    capital_cfg = cfg["political_capital"]
    capital = state.get("political_capital", {})
    state["political_capital"] = {
        cid: float(capital.get(cid, capital_cfg["start"])) for cid in ids
    }
    reserves = state.get("reserves", {})
    state["reserves"] = {cid: float(reserves.get(cid, 0.0)) for cid in ids}
    approval = state.get("approval", {})
    state["approval"] = {
        cid: float(approval.get(cid, cfg["approval"]["start"])) for cid in ids
    }
    if not isinstance(state.get("action_log"), list):
        state["action_log"] = []
    state.setdefault("events", [])
    state["outcomes"] = compute_outcomes(state["tariffs"], cfg)
    return _sync_metrics(state, cfg)


def initial_state(cfg):
    state = {
        "turn": 1,
        "tariffs": _empty_tariffs(cfg),
        "pending": {},
        "pending_costs": {},
        "action_log": [],
        "events": [],
    }
    capital_cfg = cfg["political_capital"]
    ids = country_ids(cfg)
    state["political_capital"] = {cid: float(capital_cfg["start"]) for cid in ids}
    state["reserves"] = {cid: 0.0 for cid in ids}
    state["approval"] = {cid: float(cfg["approval"]["start"]) for cid in ids}
    return _normalize_state(state, cfg)


def _tier_for_delta(delta, cfg):
    steps = cfg["tier_steps"]
    if delta <= float(steps["low"]) + 1e-12:
        return "low"
    if delta <= float(steps["medium"]) + 1e-12:
        return "medium"
    return "high"


def _pending_level(state, actor, partner, sector):
    return state["pending"].get(actor, {}).get(partner, {}).get(sector)


def _base_level(state, actor, partner, sector):
    pending = _pending_level(state, actor, partner, sector)
    if pending is not None:
        return float(pending)
    return float(state["tariffs"][actor][partner][sector])


def _available_capital(state, actor):
    spent = float(state.get("pending_costs", {}).get(actor, 0.0))
    return float(state["political_capital"][actor]) - spent


def _cell_cost(state, actor, partner, sector, level, cfg):
    """Net capital cost of one pending cell versus its effective tariff."""
    delta = abs(float(level) - float(state["tariffs"][actor][partner][sector]))
    if delta <= 1e-12:
        return 0.0
    tier = _tier_for_delta(delta, cfg)
    return float(cfg["political_capital"]["costs"][tier])


def _recompute_pending_costs(state, actor, cfg):
    """Rebuild one actor's pending total from its pending cells (invariant)."""
    total = 0.0
    for partner, cells in state.get("pending", {}).get(actor, {}).items():
        for sector, level in cells.items():
            total += _cell_cost(state, actor, partner, sector, level, cfg)
    costs = state.setdefault("pending_costs", {})
    if total > 0 or actor in costs:
        costs[actor] = total
    return total


def _queue_level(state, actor, partner, sector, level, cfg):
    """Queue an absolute level, charging the net cost of this pending cell.

    Revising an already-pending cell replaces its previous charge: the
    affordability check uses (new cell cost - old cell cost), so lowering
    a pending level refunds capital instead of charging again.
    """
    level = _clamp_level(level, cfg)
    _recompute_pending_costs(state, actor, cfg)
    pending_level = _pending_level(state, actor, partner, sector)
    old_cost = (
        _cell_cost(state, actor, partner, sector, pending_level, cfg)
        if pending_level is not None
        else 0.0
    )
    new_cost = _cell_cost(state, actor, partner, sector, level, cfg)
    if new_cost - old_cost > _available_capital(state, actor) + 1e-12:
        raise ValueError(f"{actor} lacks political capital for this action")
    pending_actor = state["pending"].setdefault(actor, {})
    is_new_cell = sector not in pending_actor.get(partner, {})
    count = sum(len(cell) for cell in pending_actor.values())
    if is_new_cell and count >= int(cfg["action_budget"]):
        raise ValueError(f"{actor} action budget exhausted this turn")
    pending_actor.setdefault(partner, {})[sector] = level
    _recompute_pending_costs(state, actor, cfg)
    return new_cost


def apply_set_tariff(state, payload, cfg):
    """Human/legacy absolute-level action (Godot bridge payload)."""
    actor = payload["actor"]
    partner = payload["partner"]
    sector = payload["sector"]
    ids = country_ids(cfg)
    if actor not in ids or partner not in ids:
        raise ValueError(f"unknown actor/partner: {actor}/{partner}")
    if actor == partner:
        raise ValueError("an actor cannot tariff itself")
    if sector not in sector_ids(cfg):
        raise ValueError(f"unknown sector: {sector}")
    cost = _queue_level(state, actor, partner, sector, payload["level"], cfg)
    level = _pending_level(state, actor, partner, sector)
    state["events"] = [
        f"Turn {state['turn']}: {actor} queued {level:.0%} on {partner} ({sector}); "
        f"applies at end of turn (capital cost {cost:.0f})."
    ]
    return state


def build_mask(state, cfg, actor):
    """Engine-produced legality mask for one actor (Mechanics 5.1, agent.md 7.3)."""
    if actor not in country_ids(cfg):
        raise ValueError(f"unknown actor: {actor}")
    ceiling = float(cfg["tariff_ceiling"])
    costs = cfg["political_capital"]["costs"]
    available = _available_capital(state, actor)
    raise_mask = {}
    cut_mask = {}
    for partner in country_ids(cfg):
        if partner == actor:
            continue
        raise_mask[partner] = {}
        cut_mask[partner] = {}
        for sector in sector_ids(cfg):
            base = _base_level(state, actor, partner, sector)
            raise_mask[partner][sector] = {
                tier: base < ceiling - 1e-12 and float(costs[tier]) <= available + 1e-12
                for tier in ("low", "medium", "high")
            }
            cut_mask[partner][sector] = {
                tier: base > 1e-12 and float(costs[tier]) <= available + 1e-12
                for tier in ("low", "medium", "high")
            }
    pending_count = sum(
        len(cell) for cell in state["pending"].get(actor, {}).values()
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "actor": actor,
        "raise": raise_mask,
        "cut": cut_mask,
        "do_nothing": True,
        "action_budget_remaining": max(0, int(cfg["action_budget"]) - pending_count),
        "political_capital_available": available,
    }


def build_observation(state, cfg, actor):
    """Per-actor observation: own row/column, derived flows, outcomes, history."""
    if actor not in country_ids(cfg):
        raise ValueError(f"unknown actor: {actor}")
    ids = country_ids(cfg)
    sectors = sector_ids(cfg)
    flows = baseline_flows(cfg)
    outcomes = state["outcomes"]["countries"][actor]
    partners = []
    for partner in ids:
        if partner == actor:
            continue
        partners.append({
            "id": partner,
            "gdp": _by_id(cfg)[partner]["gdp"],
            "openness": _by_id(cfg)[partner]["openness"],
            "own_tariffs_by_sector": dict(state["tariffs"][actor][partner]),
            "incoming_tariffs_by_sector": dict(state["tariffs"][partner][actor]),
            "imports_from_actor_by_sector": dict(flows[partner][actor]),
            "imports_to_actor_by_sector": dict(flows[actor][partner]),
            "exports_to_partner_total": sum(flows[partner][actor].values()),
            "imports_from_partner_total": sum(flows[actor][partner].values()),
        })
    sector_features = {}
    lobby = lobbying_weights(cfg, actor)
    for s in sectors:
        sector_features[s] = {
            "domestic_output": domestic_output(cfg, actor, s),
            "lobbying": lobby[s],
            "baseline_imports": outcomes["sectors"][s]["baseline_imports"],
            "baseline_exports": outcomes["sectors"][s]["baseline_exports"],
            "outcome": outcomes["sectors"][s],
        }
    history = [
        copy.deepcopy(entry)
        for entry in state.get("action_log", [])
        if entry.get("actor") == actor or entry.get("partner") == actor
    ][-20:]
    return {
        "schema_version": SCHEMA_VERSION,
        "actor": actor,
        "actors": list(ids),
        "sectors": list(sectors),
        "row_id": ROW_ID,
        "turn": state["turn"],
        "own_stats": {
            "gdp": _by_id(cfg)[actor]["gdp"],
            "openness": _by_id(cfg)[actor]["openness"],
            "approval": state["approval"][actor],
            "political_capital": state["political_capital"][actor],
            "reserves": state["reserves"][actor],
        },
        "own_outcome": {
            key: outcomes[key]
            for key in (
                "consumer_loss", "producer_gain", "diverted_producer_gain",
                "imported_input_cost", "export_producer_loss", "tariff_revenue",
                "welfare_change", "welfare_pct_gdp", "diverted_volume",
                "reward_components", "reward_equal_weight",
            )
        },
        "sector_features": sector_features,
        "partners": partners,
        "tariff_matrix": copy.deepcopy(state["tariffs"]),
        "baseline_imports_by_actor": copy.deepcopy(flows[actor]),
        "baseline_exports_by_actor": {
            importer: dict(flows[importer][actor]) for importer in ids if importer != actor
        },
        "history": history,
        "global": {
            "world_trade_index": state["outcomes"]["world_trade_index"],
            "baseline_world_trade_volume": state["outcomes"]["baseline_world_trade_volume"],
            "tariff_ceiling": cfg["tariff_ceiling"],
            "tier_steps": dict(cfg["tier_steps"]),
            "action_budget": cfg["action_budget"],
        },
    }


def _decode_action(state, cfg, actor, action):
    """Factored agent action -> (partner, sector, absolute level, cost)."""
    kind = action.get("type")
    if kind == "do_nothing":
        return None
    if kind not in ("raise_tariff", "cut_tariff"):
        raise ValueError(f"unknown action type: {kind}")
    partner = action["partner"]
    sector = action["sector"]
    if partner == actor or partner not in country_ids(cfg):
        raise ValueError(f"invalid partner for {actor}: {partner}")
    if sector not in sector_ids(cfg):
        raise ValueError(f"invalid sector: {sector}")
    tier = action.get("tier", "medium")
    if tier not in cfg["tier_steps"]:
        raise ValueError(f"invalid tier: {tier}")
    step = float(cfg["tier_steps"][tier])
    base = _base_level(state, actor, partner, sector)
    level = base + step if kind == "raise_tariff" else base - step
    return partner, sector, _clamp_level(level, cfg)


def apply_actions(state, actions_by_actor, cfg):
    """Constraint filter (last batched pass): queue only legal agent actions.

    Actions violating the mask/budget/capital rules are skipped here; agents
    are expected to respect the mask, so a skip indicates a contract failure
    that the contract tests catch on the agent side.
    """
    costs = cfg["political_capital"]["costs"]
    for actor in country_ids(cfg):
        actions = actions_by_actor.get(actor, [])
        seen = set()
        for action in actions:
            try:
                decoded = _decode_action(state, cfg, actor, action)
            except (ValueError, KeyError, TypeError):
                continue
            if decoded is None:
                continue
            partner, sector, level = decoded
            if (partner, sector) in seen:
                continue
            seen.add((partner, sector))
            base = _base_level(state, actor, partner, sector)
            if level == base:
                continue
            tier = _tier_for_delta(abs(level - base), cfg)
            if float(costs[tier]) > _available_capital(state, actor) + 1e-12:
                continue
            pending_actor = state["pending"].get(actor, {})
            is_new_cell = sector not in pending_actor.get(partner, {})
            count = sum(len(cell) for cell in pending_actor.values())
            if is_new_cell and count >= int(cfg["action_budget"]):
                continue
            try:
                _queue_level(state, actor, partner, sector, level, cfg)
            except ValueError:
                continue
    return state


def _default_agent_actions(state, cfg, exclude, opponent_core=None,
                           learned_checkpoint=None, difficulty=None):
    """Registered agents decide for all actors except `exclude` (None = spectator).

    Default is the classical roster. ``difficulty`` names a preset in
    ``configs/agents/classical_roster.json`` (easy/normal/hard/expert;
    canonical table in docs/components/agent.md section 5) and takes
    precedence over ``opponent_core``. A learned preset loads its
    roster checkpoint unless ``learned_checkpoint`` overrides it.
    ``opponent_core="learned"`` with a checkpoint path seats the
    learned core (M6 bridge wiring) behind the same contracts; the
    checkpoint is loaded lazily here so the stdlib file protocol
    stays importable without JAX installed.
    """
    src = str(REPO_ROOT / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    from tradewar.agents.registry import build_composition, load_roster
    from tradewar.game.controller import build_contexts, collect_actions

    roster = load_roster(DEFAULT_ROSTER)
    if difficulty is not None:
        preset = roster.get("difficulty_presets", {}).get(difficulty)
        if preset is None:
            raise ValueError(f"unknown difficulty preset: {difficulty}")
        composition = build_composition(country_ids(cfg), roster, preset=difficulty)
        if preset.get("core") == "learned":
            checkpoint = learned_checkpoint or preset.get("checkpoint", "")
            if not checkpoint:
                raise ValueError("learned opponent requires learned_checkpoint")
            from tradewar.agents.learned import set_policy
            from tradewar.training.policy import load_checkpoint

            set_policy(
                load_checkpoint(REPO_ROOT / checkpoint,
                                expected_schema_version=SCHEMA_VERSION)
            )
    else:
        composition = build_composition(country_ids(cfg), roster)
    if difficulty is None and opponent_core == "learned":
        if not learned_checkpoint:
            raise ValueError("learned opponent requires learned_checkpoint")
        from tradewar.agents.learned import set_policy
        from tradewar.training.policy import load_checkpoint

        set_policy(
            load_checkpoint(REPO_ROOT / learned_checkpoint,
                            expected_schema_version=SCHEMA_VERSION)
        )
        for entry in composition.values():
            entry["core"] = "learned"
    elif difficulty is None and opponent_core is not None:
        for entry in composition.values():
            entry["core"] = opponent_core
    rngs = {
        cid: random.Random(
            int(cfg.get("seed", 0)) + int(state["turn"]) * 10007 + zlib.crc32(cid.encode())
        )
        for cid in country_ids(cfg)
    }
    actors = [cid for cid in country_ids(cfg) if cid != exclude]
    contexts = build_contexts(state, cfg, composition, actors=actors)
    return collect_actions(contexts, composition, rngs)


def end_turn(state, payload, cfg, agent_actions=None):
    """Apply queued/agent actions simultaneously, then update stateful meters."""
    payload = payload or {}
    events = []
    if agent_actions is not None:
        apply_actions(state, agent_actions, cfg)
    elif payload.get("actor") is not None or payload.get("spectator"):
        ai_actions = _default_agent_actions(
            state, cfg, exclude=payload.get("actor"),
            opponent_core=payload.get("opponent_core"),
            learned_checkpoint=payload.get("learned_checkpoint"),
            difficulty=payload.get("difficulty"),
        )
        apply_actions(state, ai_actions, cfg)

    applied = []
    for actor in country_ids(cfg):
        for partner in country_ids(cfg):
            for sector in sector_ids(cfg):
                level = state["pending"].get(actor, {}).get(partner, {}).get(sector)
                if level is None:
                    continue
                old = float(state["tariffs"][actor][partner][sector])
                level = _clamp_level(level, cfg)
                if level != old:
                    applied.append({
                        "turn": state["turn"],
                        "actor": actor,
                        "partner": partner,
                        "sector": sector,
                        "previous": old,
                        "level": level,
                        "type": "raise_tariff" if level > old else "cut_tariff",
                    })
                    events.append(f"{actor} tariff on {partner} ({sector}) now {level:.0%}.")
                state["tariffs"][actor][partner][sector] = level
    state["pending"] = {}
    pending_costs = state.get("pending_costs", {})
    state["pending_costs"] = {}
    state["action_log"] = list(state.get("action_log", [])) + applied

    capital_cfg = cfg["political_capital"]
    for cid in country_ids(cfg):
        spent = float(pending_costs.get(cid, 0.0))
        updated = float(state["political_capital"][cid]) - spent + float(capital_cfg["regen_per_turn"])
        state["political_capital"][cid] = max(0.0, min(float(capital_cfg["cap"]), updated))

    state["outcomes"] = compute_outcomes(state["tariffs"], cfg)
    for cid in country_ids(cfg):
        state["reserves"][cid] = float(state["reserves"][cid]) + state["outcomes"]["countries"][cid]["tariff_revenue"]
    _approval_update(state, state["outcomes"], cfg)
    state["events"] = events or ["No tariff changes this turn."]
    state["turn"] = int(state["turn"]) + 1
    return _sync_metrics(state, cfg)


def _attach_advisor(state, cfg, actor):
    """Add templated advisor/news lines for the presentation layer (M6).

    Lazy import: the advisor module imports this engine, so it cannot
    be imported at module top. Failures here are real bugs and must
    surface, not be swallowed.
    """
    src = str(REPO_ROOT / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    from tradewar.advisor.advisor import advise, news_headlines

    state["advisor"] = advise(state, cfg, actor) if actor in country_ids(cfg) else []
    state["news"] = news_headlines(state, cfg)
    return state


def handle(state, payload, cfg):
    state = _normalize_state(state, cfg)
    kind = payload.get("type")
    actor = payload.get("actor")
    if kind == "reset":
        return _attach_advisor(initial_state(cfg), cfg, actor)
    if kind == "get_state":
        return _attach_advisor(state, cfg, actor)
    if kind == "set_tariff":
        return _attach_advisor(apply_set_tariff(state, payload, cfg), cfg, actor)
    if kind == "end_turn":
        return _attach_advisor(end_turn(state, payload, cfg), cfg, actor or cfg["countries"][0]["id"])
    raise ValueError(f"unknown request type: {kind}")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    return _run_file_protocol(argv, handle, initial_state, load_config)


if __name__ == "__main__":
    raise SystemExit(main())
