"""C3 engine: 8-actor, 5-sector Currency War model (docs/setting2.md).

Shares the exact actor set, sector set, baseline flow derivation,
diversion mechanics, approval meter, political-capital budget, and
file-protocol bridge contract of tradewar/engine/multi_country.py,
while replacing the tariff matrix price driver with a per-country
FX index E[i] against a common basket numeraire:
  - bilateral relative FX ratio for importer i buying from exporter j:
    rel_fx = E[j] / E[i]
  - FX reserves stock (distinct from fiscal tariff reserves), floored
    at 0 with no borrowing.
  - Domestic inflation level driven by depreciation pass-through and
    decaying back toward baseline each turn.
  - Foreign-currency debt service cost logged separately so it cannot be
    double-counted into consumer prices.
  - Bilateral currency accords (freeze partner FX inside a band) with
    per-pair credibility tracking.

Stdlib-only; the vectorized JAX env is tradewar/envs/currency_jax_env.py.
"""
import copy
import json
import random
import sys
import zlib
from pathlib import Path

try:
    from tradewar.engine.file_protocol import run as _run_file_protocol
except ImportError:  # run as a script file by the Godot bridge
    from file_protocol import run as _run_file_protocol

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "world" / "currency_world.json"
DEFAULT_ROSTER = REPO_ROOT / "configs" / "agents" / "currency_roster.json"
ENGINE_ID = "currency_multi_country"
SETTING = "currency_war"
ROW_ID = "ROW"
SCHEMA_VERSION = 2

CURRENCY_ACTION_KINDS = (
    "devalue",
    "appreciate",
    "intervene_buy",
    "intervene_sell",
    "hike_rate",
    "cut_rate",
    "propose_accord",
    "accept_accord",
)
CURRENCY_ACTION_TYPES = CURRENCY_ACTION_KINDS + ("do_nothing",)
TIERS = ("low", "medium", "high")


def load_config(path=None):
    with open(path or DEFAULT_CONFIG) as f:
        cfg = json.load(f)
    validate_config(cfg)
    return cfg


def validate_config(cfg):
    ids = [c["id"] for c in cfg["countries"]]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("country ids must be unique and non-empty")
    sectors = [s["id"] for s in cfg["sectors"]]
    if not sectors or len(sectors) != len(set(sectors)):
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
        if abs(sum(country["import_shares"].values()) - 1.0) > 1e-6:
            raise ValueError(f"{country['id']} import_shares must sum to 1 (incl. ROW)")
    if abs(sum(cfg["row_export_mix"].values()) - 1.0) > 1e-6:
        raise ValueError("row_export_mix must sum to 1")


def country_ids(cfg):
    return [c["id"] for c in cfg["countries"]]


def sector_ids(cfg):
    return [s["id"] for s in cfg["sectors"]]


def _by_id(cfg):
    return {c["id"]: c for c in cfg["countries"]}


def _pair_key(a, b):
    return "|".join(sorted((a, b)))


def _clamp_fx(level, cfg):
    lo = float(cfg.get("fx_min", 0.5))
    hi = float(cfg.get("fx_max", 1.5))
    return max(lo, min(hi, float(level)))


def domestic_output(cfg, country_id, sector_id):
    country = _by_id(cfg)[country_id]
    scale = float(cfg.get("domestic_output_share_of_gdp", 0.3))
    return float(country["gdp"]) * scale * float(country["output_share"][sector_id])


def lobbying_weights(cfg, country_id):
    raw = _by_id(cfg)[country_id]["lobbying"]
    mean = sum(float(v) for v in raw.values()) / len(raw)
    if mean <= 0:
        raise ValueError(f"{country_id} lobbying weights must be positive on average")
    return {s: float(v) / mean for s, v in raw.items()}


def baseline_flows(cfg):
    """Baseline F[i,j,s] in bn USD: importer -> exporter -> sector (incl. ROW)."""
    sectors = sector_ids(cfg)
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


def _mech_cfg(cfg):
    interv = cfg.get("intervention") or {}
    accord = cfg.get("accord") or {}
    prate = cfg.get("policy_rate") or {}
    cred = accord.get("credibility") or {}
    shocks = cfg.get("shocks") or {}
    return {
        "fx_step": {
            t: float((cfg.get("fx_step_tiers") or {}).get(t, d))
            for t, d in (("low", 0.05), ("medium", 0.10), ("high", 0.15))
        },
        "fx_cap_cost": {
            t: float(((cfg.get("political_capital") or {}).get("costs") or {}).get(t, d))
            for t, d in (("low", 5.0), ("medium", 10.0), ("high", 15.0))
        },
        "interv_reserve_frac": {
            t: float((interv.get("reserve_gdp_fraction") or {}).get(t, d))
            for t, d in (("low", 0.005), ("medium", 0.01), ("high", 0.015))
        },
        "interv_cap_cost": {
            t: float((interv.get("capital_cost") or {}).get(t, d))
            for t, d in (("low", 5.0), ("medium", 8.0), ("high", 12.0))
        },
        "accord_duration": int(accord.get("duration_turns", 8)),
        "accord_propose_cost": float(accord.get("propose_cost", 10.0)),
        "accord_band": float(accord.get("band_half_width", 0.05)),
        "cred_start": float(cred.get("start", 0.5)),
        "cred_kept": float(cred.get("kept", 0.05)),
        "cred_broken": float(cred.get("broken", 0.15)),
        "cred_drift": float(cred.get("drift", 0.05)),
        "inflation_feed": float(cfg.get("inflation_feed", 0.35)),
        "inflation_decay": float(cfg.get("inflation_decay", 0.15)),
        "inflation_welfare_weight": float(cfg.get("inflation_welfare_weight", 0.35)),
        "debt_cost_scale": float(cfg.get("debt_cost_scale", 0.25)),
        "reserve_tb_pass": float(cfg.get("reserve_trade_balance_pass_through", 0.0)),
        "rate_start": float(prate.get("start", 0.04)),
        "rate_min": float(prate.get("min", 0.0)),
        "rate_max": float(prate.get("max", 0.15)),
        "rate_step": {
            t: float((prate.get("step") or {}).get(t, d))
            for t, d in (("low", 0.005), ("medium", 0.01), ("high", 0.02))
        },
        "rate_fx_sens": float(prate.get("fx_sensitivity", 2.5)),
        "rate_inf_cool": float(prate.get("inflation_cooling", 0.6)),
        "rate_output_drag": float(prate.get("output_drag", 0.4)),
        "rate_cap_cost": {
            t: float((prate.get("capital_cost") or {}).get(t, d))
            for t, d in (("low", 5.0), ("medium", 8.0), ("high", 12.0))
        },
        "shocks_enabled": bool(shocks.get("enabled", False)),
        "shock_probability": float(shocks.get("probability_per_turn", 0.1)),
        "shock_cooldown": int(shocks.get("cooldown_turns", 4)),
        "shock_specs": shocks.get("kinds") or {
            "capital_outflow": {"magnitude": 0.08, "duration_turns": 2},
            "commodity_price_spike": {"magnitude": 0.10, "duration_turns": 2},
            "global_risk_off": {"magnitude": 0.06, "duration_turns": 3},
            "demand_slump": {"magnitude": 0.05, "duration_turns": 3},
        },
    }


def _credibility(state, cfg, a, b):
    cred = state.setdefault("credibility", {})
    key = _pair_key(a, b)
    if key not in cred:
        cred[key] = _mech_cfg(cfg)["cred_start"]
    return float(cred[key])


def compute_outcomes(fx_index, cfg, inflation=None, shock=None, reputation=None):
    """Static Currency War outcomes for per-country FX index E[i].

    ROW keeps an effective FX index of 1.0 (the basket numeraire).
    All components are logged separately with no double counting:
      welfare = -consumer_loss + producer_gain + diverted_producer_gain
                + export_producer_gain - imported_input_cost
                - inflation_cost - debt_service_cost
    """
    ids = country_ids(cfg)
    sectors = sector_ids(cfg)
    by_id = _by_id(cfg)
    flows = baseline_flows(cfg)
    mech = _mech_cfg(cfg)

    phi = float(cfg["fx_pass_through"])
    elasticity = float(cfg["trade_elasticity"])
    input_share = float(cfg["imported_input_share"])
    diversion = float(cfg["domestic_diversion_share"])
    fx = {cid: _clamp_fx(fx_index.get(cid, 1.0), cfg) for cid in ids}
    fx[ROW_ID] = 1.0
    infl = inflation or {}

    vol_factor = 1.0
    shock_kind = (shock or {}).get("kind")
    shock_mag = float((shock or {}).get("magnitude", 0.0))
    shock_actor = (shock or {}).get("actor")
    if shock_kind in ("global_risk_off", "demand_slump"):
        vol_factor = max(0.0, 1.0 - shock_mag)

    components = {
        cid: {
            "consumer_loss": 0.0,
            "producer_gain": 0.0,
            "diverted_producer_gain": 0.0,
            "export_producer_gain": 0.0,
            "imported_input_cost": 0.0,
            "inflation_cost": 0.0,
            "debt_service_cost": 0.0,
            "diverted_volume": 0.0,
            "baseline_imports": 0.0,
            "baseline_exports": 0.0,
            "import_price_shock": 0.0,
        }
        for cid in ids
    }
    sector_comp = {
        cid: {
            s: {
                "producer_gain": 0.0,
                "diverted_producer_gain": 0.0,
                "export_producer_gain": 0.0,
                "imported_input_cost": 0.0,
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
            cells = []
            for j in flows[i]:
                flow = flows[i][j][s]
                baseline_volume += flow
                if j in by_id:
                    components[j]["baseline_exports"] += flow
                rel_fx = fx[j] / fx[i]
                shock_delta = 0.0
                if shock_kind == "commodity_price_spike" and s == "energy":
                    shock_delta = shock_mag
                if shock_kind == "capital_outflow" and shock_actor == i:
                    shock_delta += shock_mag
                price_delta = phi * (rel_fx - 1.0) + shock_delta
                price_factor = max(0.05, 1.0 + price_delta)
                multiplier = price_factor ** -elasticity
                quantity = max(0.0, multiplier * flow * vol_factor)
                displaced = flow - quantity
                post_flows[i][j][s] = quantity
                cells.append((j, flow, price_delta, multiplier, displaced))

                comp_i = components[i]
                if price_delta > 0.0:
                    comp_i["consumer_loss"] += (
                        price_delta * quantity + 0.5 * price_delta * max(displaced, 0.0)
                    )
                    if j in by_id:
                        loss = 0.5 * price_delta * max(displaced, 0.0)
                        components[j]["export_producer_gain"] -= loss
                        sector_comp[j][s]["export_producer_gain"] -= loss
                elif price_delta < 0.0:
                    gain = -price_delta
                    comp_i["consumer_loss"] -= (
                        gain * flow + 0.5 * gain * max(-displaced, 0.0)
                    )
                    if j in by_id:
                        boost = 0.5 * gain * max(-displaced, 0.0) + 0.25 * gain * max(quantity - flow, 0.0)
                        components[j]["export_producer_gain"] += boost
                        sector_comp[j][s]["export_producer_gain"] += boost

            # One-step imported-input cost (origin-share weighted).
            if total_sector > 0:
                weighted_delta = sum(
                    (flow / total_sector) * pd * mult
                    for _, flow, pd, mult, _ in cells
                )
                input_cost = input_share * domestic_output(cfg, i, s) * weighted_delta
                components[i]["imported_input_cost"] += input_cost
                sector_comp[i][s]["imported_input_cost"] = input_cost
                components[i]["import_price_shock"] += weighted_delta / len(sectors)

            # Competitiveness diversion when price rises displace imports.
            for j, flow, pd, _mult, displaced in cells:
                if pd <= 0.0 or displaced <= 0.0:
                    continue
                dom_qty = diversion * displaced
                dom_gain = 0.5 * pd * dom_qty
                components[i]["producer_gain"] += dom_gain
                sector_comp[i][s]["producer_gain"] += dom_gain
                rem = (1.0 - diversion) * displaced
                alt_total = total_sector - flow
                if rem <= 0.0 or alt_total <= 0.0:
                    continue
                for k in flows[i]:
                    if k == j:
                        continue
                    qty = rem * flows[i][k][s] / alt_total
                    post_flows[i][k][s] += qty
                    if k in by_id:
                        rgain = 0.5 * pd * qty
                        components[k]["diverted_producer_gain"] += rgain
                        components[k]["diverted_volume"] += qty
                        sector_comp[k][s]["diverted_producer_gain"] += rgain

    world_volume = sum(
        post_flows[i][j][s] for i in ids for j in post_flows[i] for s in sectors
    )
    world_index = 100.0 * world_volume / baseline_volume if baseline_volume else 100.0
    approval_cfg = cfg["approval"]
    reward_cfg = cfg["reward"]
    reward_weights = reward_cfg.get("weights") or {}
    lobby = {cid: lobbying_weights(cfg, cid) for cid in ids}

    countries = {}
    for cid in ids:
        comp = components[cid]
        c = by_id[cid]
        gdp = float(c["gdp"])
        depreciation = max(0.0, 1.0 / fx[cid] - 1.0)
        debt_share = float(c.get("foreign_debt_share", 0.0))
        infl_level = max(0.0, float(infl.get(cid, 0.0)))
        comp["inflation_cost"] = (
            mech["inflation_welfare_weight"]
            * (infl_level + mech["inflation_feed"] * depreciation)
            * float(c["openness"]) * gdp
        )
        comp["debt_service_cost"] = mech["debt_cost_scale"] * debt_share * depreciation * gdp

        welfare = (
            -comp["consumer_loss"]
            + comp["producer_gain"]
            + comp["diverted_producer_gain"]
            + comp["export_producer_gain"]
            - comp["imported_input_cost"]
            - comp["inflation_cost"]
            - comp["debt_service_cost"]
        )
        employment_signal = 0.0
        for s in sectors:
            sec = sector_comp[cid][s]
            net = (
                sec["producer_gain"]
                + sec["diverted_producer_gain"]
                + sec["export_producer_gain"]
                - sec["imported_input_cost"]
            )
            if sec["domestic_output"] > 0:
                employment_signal += lobby[cid][s] * net / sec["domestic_output"]
        employment_signal /= len(sectors)

        price_pain = (
            (comp["consumer_loss"] / comp["baseline_imports"] if comp["baseline_imports"] else 0.0)
            + 0.5 * infl_level
        )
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
        r_comp = {
            "welfare": welfare_norm,
            "approval": approval_signal,
            "sector_protection": employment_signal,
            "world_trade_collapse": collapse,
            "reputation": float((reputation or {}).get(cid, 0.0)),
        }
        r_weighted = sum(r_comp[k] * float(reward_weights.get(k, 1.0)) for k in r_comp)
        countries[cid] = {
            **comp,
            "fx_index": fx[cid],
            "inflation": infl_level,
            "depreciation": depreciation,
            "welfare_change": welfare,
            "welfare_pct_gdp": 100.0 * welfare_norm,
            "price_pain_fraction": price_pain,
            "employment_signal": employment_signal,
            "approval_signal": approval_signal,
            "reward_components": r_comp,
            "reward_weighted": r_weighted,
            "reward_equal_weight": sum(r_comp.values()),
        }
    return {
        "countries": countries,
        "baseline_world_trade_volume": baseline_volume,
        "world_trade_volume": world_volume,
        "world_trade_index": world_index,
        "trade_flows": post_flows,
    }


def _sync_metrics(state, cfg):
    outcomes = state["outcomes"]
    flows_post = outcomes.get("trade_flows") or {}
    ids = country_ids(cfg)
    sectors = sector_ids(cfg)
    metrics = {}
    for cid in ids:
        data = outcomes["countries"][cid]
        exports_bn = sum(
            flows_post.get(i, {}).get(cid, {}).get(s, 0.0)
            for i in ids if i != cid for s in sectors
        )
        imports_bn = sum(
            sum(flows_post.get(cid, {}).get(j, {}).values())
            for j in flows_post.get(cid, {})
        )
        metrics[cid] = {
            "fx_index": round(float(state["fx_index"][cid]), 4),
            "inflation": round(float(state["inflation"][cid]), 4),
            "fx_reserves": round(float(state["fx_reserves"][cid]), 4),
            "policy_rate": round(float(state["policy_rate"][cid]), 4),
            "debt_service_cost": round(float(data["debt_service_cost"]), 4),
            "gdp_index": round(100.0 + data["welfare_pct_gdp"], 4),
            "welfare_pct_gdp": round(data["welfare_pct_gdp"], 4),
            "approval": round(float(state["approval"][cid]), 4),
            "political_capital": round(float(state["political_capital"][cid]), 2),
            "employment_signal": round(data["employment_signal"], 6),
            "price_pain_fraction": round(data["price_pain_fraction"], 6),
            "trade_balance_bn": round(exports_bn - imports_bn, 4),
        }
    state["metrics"] = metrics
    state["world_trade_index"] = outcomes["world_trade_index"]
    state["terminal"] = _terminal_status(state, cfg)
    return state


def _terminal_status(state, cfg):
    scenario = state.get("scenario")
    if isinstance(scenario, dict) and scenario:
        result = check_scenario_outcome(state, cfg, scenario)
        if result["status"] != "ongoing":
            return {"status": result["status"], "reason": "scenario", "checks": result}
    for cid in country_ids(cfg):
        if float(state["approval"][cid]) <= 0.0:
            return {"status": "lost", "actor": cid, "reason": "approval_collapsed"}
    if int(state.get("collapse_turns", 0)) >= 3:
        return {"status": "lost", "actor": None, "reason": "world_trade_collapse"}
    return {"status": "ongoing"}


def _normalize_state(state, cfg):
    ids = country_ids(cfg)
    by_id = _by_id(cfg)
    state.update({
        "type": "state",
        "engine": ENGINE_ID,
        "setting": SETTING,
        "version": 1,
        "schema_version": SCHEMA_VERSION,
        "actors": ids,
        "sectors": sector_ids(cfg),
        "row_id": ROW_ID,
    })
    state.setdefault("turn", 1)
    fx = state.get("fx_index") or {}
    state["fx_index"] = {cid: _clamp_fx(fx.get(cid, 1.0), cfg) for cid in ids}
    infl = state.get("inflation") or {}
    state["inflation"] = {cid: max(0.0, float(infl.get(cid, 0.0))) for cid in ids}
    res = state.get("fx_reserves") or {}
    state["fx_reserves"] = {
        cid: max(0.0, float(res.get(cid, by_id[cid].get("fx_reserves_start", 100.0))))
        for cid in ids
    }
    mech_n = _mech_cfg(cfg)
    pr = state.get("policy_rate") or {}
    state["policy_rate"] = {
        cid: max(mech_n["rate_min"], min(mech_n["rate_max"], float(pr.get(cid, mech_n["rate_start"]))))
        for cid in ids
    }
    cap_cfg = cfg["political_capital"]
    cap = state.get("political_capital") or {}
    state["political_capital"] = {cid: float(cap.get(cid, cap_cfg["start"])) for cid in ids}
    app = state.get("approval") or {}
    state["approval"] = {cid: float(app.get(cid, cfg["approval"]["start"])) for cid in ids}
    for key, default in (
        ("pending_actions", []),
        ("accords", []),
        ("proposals", []),
        ("credibility", {}),
        ("action_log", []),
        ("events", []),
        ("metrics_history", []),
        ("last_direction", {}),
        ("reputation_current", {}),
    ):
        if not isinstance(state.get(key), type(default)):
            state[key] = copy.deepcopy(default)
    state.setdefault("shock", None)
    state.setdefault("shock_cooldown", 0)
    state.setdefault("collapse_turns", 0)
    state["outcomes"] = compute_outcomes(
        state["fx_index"], cfg, inflation=state["inflation"],
        shock=state.get("shock"), reputation=state.get("reputation_current"),
    )
    return _sync_metrics(state, cfg)


def initial_state(cfg):
    return _normalize_state({"turn": 1}, cfg)


def _available_capital(state, actor):
    return float(state["political_capital"][actor])


def build_mask(state, cfg, actor):
    ids = country_ids(cfg)
    if actor not in ids:
        raise ValueError(f"unknown actor: {actor}")
    mech = _mech_cfg(cfg)
    by_id = _by_id(cfg)
    fx = float(state["fx_index"][actor])
    res = float(state["fx_reserves"][actor])
    cap = _available_capital(state, actor)
    gdp = float(by_id[actor]["gdp"])
    lo = float(cfg.get("fx_min", 0.5))
    hi = float(cfg.get("fx_max", 1.5))

    active_pairs = {_pair_key(a["proposer"], a["partner"]) for a in state.get("accords", [])}
    prop_pairs = {_pair_key(p["proposer"], p["partner"]) for p in state.get("proposals", [])}
    incoming_from = {p["proposer"] for p in state.get("proposals", []) if p.get("partner") == actor}

    return {
        "schema_version": SCHEMA_VERSION,
        "setting": SETTING,
        "actor": actor,
        "devalue": {
            t: fx > lo + 1e-12 and mech["fx_cap_cost"][t] <= cap + 1e-12
            for t in TIERS
        },
        "appreciate": {
            t: fx < hi - 1e-12 and mech["fx_cap_cost"][t] <= cap + 1e-12
            for t in TIERS
        },
        "intervene_buy": {
            t: fx > lo + 1e-12 and mech["interv_cap_cost"][t] <= cap + 1e-12
            for t in TIERS
        },
        "hike_rate": {
            t: float(state["policy_rate"][actor]) < mech["rate_max"] - 1e-12
            and mech["rate_cap_cost"][t] <= cap + 1e-12
            for t in TIERS
        },
        "cut_rate": {
            t: float(state["policy_rate"][actor]) > mech["rate_min"] + 1e-12
            and mech["rate_cap_cost"][t] <= cap + 1e-12
            for t in TIERS
        },
        "intervene_sell": {
            t: (
                fx < hi - 1e-12
                and mech["interv_cap_cost"][t] <= cap + 1e-12
                and res + 1e-12 >= mech["interv_reserve_frac"][t] * gdp
            )
            for t in TIERS
        },
        "propose_accord": {
            p: cap + 1e-12 >= mech["accord_propose_cost"]
            and _pair_key(actor, p) not in active_pairs
            and _pair_key(actor, p) not in prop_pairs
            for p in ids if p != actor
        },
        "accept_accord": {
            p: p in incoming_from
            for p in ids if p != actor
        },
        "do_nothing": True,
        "action_budget_remaining": int(cfg.get("action_budget", 3)),
        "political_capital_available": cap,
        "fx_reserves_available": res,
    }


def build_observation(state, cfg, actor):
    ids = country_ids(cfg)
    if actor not in ids:
        raise ValueError(f"unknown actor: {actor}")
    outcomes = state["outcomes"]["countries"][actor]
    by_id = _by_id(cfg)
    return {
        "schema_version": SCHEMA_VERSION,
        "setting": SETTING,
        "actor": actor,
        "actors": list(ids),
        "sectors": sector_ids(cfg),
        "turn": int(state["turn"]),
        "own_stats": {
            "gdp": float(by_id[actor]["gdp"]),
            "openness": float(by_id[actor]["openness"]),
            "fx_index": float(state["fx_index"][actor]),
            "inflation": float(state["inflation"][actor]),
            "fx_reserves": float(state["fx_reserves"][actor]),
            "policy_rate": float(state["policy_rate"][actor]),
            "foreign_debt_share": float(by_id[actor].get("foreign_debt_share", 0.0)),
            "approval": float(state["approval"][actor]),
            "political_capital": float(state["political_capital"][actor]),
        },
        "own_outcome": {
            k: outcomes[k]
            for k in (
                "consumer_loss", "producer_gain", "diverted_producer_gain",
                "export_producer_gain", "imported_input_cost", "inflation_cost",
                "debt_service_cost", "welfare_change", "welfare_pct_gdp",
                "reward_components", "reward_weighted",
            )
        },
        "fx_index": dict(state["fx_index"]),
        "inflation": dict(state["inflation"]),
        "credibility": {
            p: _credibility(state, cfg, actor, p)
            for p in ids if p != actor
        },
        "accords": [
            copy.deepcopy(a)
            for a in state.get("accords", [])
            if a["proposer"] == actor or a["partner"] == actor
        ],
        "incoming_proposals": [
            copy.deepcopy(p)
            for p in state.get("proposals", [])
            if p["partner"] == actor
        ],
        "global": {
            "world_trade_index": float(state["outcomes"]["world_trade_index"]),
            "fx_min": float(cfg.get("fx_min", 0.5)),
            "fx_max": float(cfg.get("fx_max", 1.5)),
            "action_budget": int(cfg.get("action_budget", 3)),
            "active_shock": copy.deepcopy(state.get("shock")),
            "terminal": copy.deepcopy(state.get("terminal") or {"status": "ongoing"}),
        },
    }


def _apply_one_action(state, cfg, actor, action, events, applied, erratic_events):
    mech = _mech_cfg(cfg)
    by_id = _by_id(cfg)
    kind = action.get("type")
    if not kind or kind == "do_nothing":
        return False
    tier = action.get("tier", "medium")
    if tier not in TIERS:
        return False
    gdp = float(by_id[actor]["gdp"])
    cap = float(state["political_capital"][actor])
    cur_fx = float(state["fx_index"][actor])
    step = mech["fx_step"][tier]

    if kind in ("devalue", "appreciate"):
        cost = mech["fx_cap_cost"][tier]
        if cost > cap + 1e-12:
            return False
        target = _clamp_fx(cur_fx - step if kind == "devalue" else cur_fx + step, cfg)
        if abs(target - cur_fx) <= 1e-12:
            return False
        state["political_capital"][actor] = cap - cost
        state["fx_index"][actor] = target
        _record_fx_move(state, actor, kind, cur_fx, target, applied, events, erratic_events)
        return True

    if kind in ("intervene_buy", "intervene_sell"):
        cost = mech["interv_cap_cost"][tier]
        res_delta = mech["interv_reserve_frac"][tier] * gdp
        if cost > cap + 1e-12:
            return False
        if kind == "intervene_sell":
            if float(state["fx_reserves"][actor]) + 1e-12 < res_delta:
                return False
            target = _clamp_fx(cur_fx + step, cfg)
            if abs(target - cur_fx) <= 1e-12:
                return False
            state["fx_reserves"][actor] = max(0.0, float(state["fx_reserves"][actor]) - res_delta)
        else:
            target = _clamp_fx(cur_fx - step, cfg)
            if abs(target - cur_fx) <= 1e-12:
                return False
            state["fx_reserves"][actor] = float(state["fx_reserves"][actor]) + res_delta
        state["political_capital"][actor] = cap - cost
        state["fx_index"][actor] = target
        _record_fx_move(state, actor, kind, cur_fx, target, applied, events, erratic_events)
        return True

    if kind in ("hike_rate", "cut_rate"):
        cost = mech["rate_cap_cost"][tier]
        if cost > cap + 1e-12:
            return False
        r_step = mech["rate_step"][tier]
        cur_r = float(state["policy_rate"][actor])
        new_r = max(mech["rate_min"], min(mech["rate_max"], cur_r + r_step if kind == "hike_rate" else cur_r - r_step))
        delta_r = new_r - cur_r
        if abs(delta_r) <= 1e-12:
            return False
        state["political_capital"][actor] = cap - cost
        state["policy_rate"][actor] = new_r
        new_fx = _clamp_fx(cur_fx + mech["rate_fx_sens"] * delta_r, cfg)
        state["fx_index"][actor] = new_fx
        cur_inf = float(state["inflation"][actor])
        state["inflation"][actor] = max(0.0, cur_inf - mech["rate_inf_cool"] * delta_r)
        cur_app = float(state["approval"][actor])
        state["approval"][actor] = max(0.0, min(100.0, cur_app - 100.0 * mech["rate_output_drag"] * delta_r))
        events.append(
            f"{actor} executed {kind}: rate {cur_r*100:.2f}% -> {new_r*100:.2f}%, FX {cur_fx:.3f} -> {new_fx:.3f}."
        )
        applied.append({
            "turn": int(state["turn"]),
            "actor": actor,
            "type": kind,
            "previous_fx": round(cur_fx, 4),
            "fx_index": round(new_fx, 4),
        })
        return True

    partner = action.get("partner")
    if partner not in by_id or partner == actor:
        return False

    if kind == "propose_accord":
        cost = mech["accord_propose_cost"]
        if cost > cap + 1e-12:
            return False
        pair = _pair_key(actor, partner)
        if any(_pair_key(a["proposer"], a["partner"]) == pair for a in state["accords"] + state["proposals"]):
            return False
        state["political_capital"][actor] = cap - cost
        state["proposals"].append({
            "proposer": actor,
            "partner": partner,
            "turn": int(state["turn"]),
            "expires_turn": int(state["turn"]) + 2,
        })
        events.append(f"{actor} proposed a currency accord to {partner}.")
        return True

    if kind == "accept_accord":
        match_idx = None
        for idx, prop in enumerate(state["proposals"]):
            if prop["proposer"] == partner and prop["partner"] == actor and int(state["turn"]) <= int(prop["expires_turn"]):
                match_idx = idx
                break
        if match_idx is None:
            return False
        state["proposals"].pop(match_idx)
        state["accords"].append({
            "proposer": partner,
            "partner": actor,
            "proposer_center": float(state["fx_index"][partner]),
            "partner_center": float(state["fx_index"][actor]),
            "band": mech["accord_band"],
            "expires_turn": int(state["turn"]) + mech["accord_duration"],
        })
        events.append(f"{partner} and {actor} concluded a currency accord.")
        return True
    return False


def _record_fx_move(state, actor, kind, old_fx, new_fx, applied, events, erratic_events):
    direction = 1 if new_fx > old_fx else -1
    prev = state.setdefault("last_direction", {}).get(actor)
    if prev and int(prev[0]) == -direction and int(state["turn"]) - int(prev[1]) <= 2:
        erratic_events[actor] = erratic_events.get(actor, 0) + 1
    state["last_direction"][actor] = [direction, int(state["turn"])]
    applied.append({
        "turn": int(state["turn"]),
        "actor": actor,
        "type": kind,
        "previous_fx": round(old_fx, 4),
        "fx_index": round(new_fx, 4),
    })
    events.append(f"{actor} executed {kind}: FX {old_fx:.3f} -> {new_fx:.3f}.")


def _advance_accords(state, cfg, events, broken_events):
    mech = _mech_cfg(cfg)
    turn = int(state["turn"])
    broken_pairs, kept_pairs, remaining = set(), set(), []
    for acc in state.get("accords", []):
        pair = _pair_key(acc["proposer"], acc["partner"])
        if turn > int(acc["expires_turn"]):
            kept_pairs.add(pair)
            events.append(f"Currency accord between {acc['proposer']} and {acc['partner']} expired intact.")
            continue
        band = float(acc["band"])
        violated = []
        if abs(float(state["fx_index"][acc["proposer"]]) - float(acc["proposer_center"])) > band + 1e-9:
            violated.append(acc["proposer"])
        if abs(float(state["fx_index"][acc["partner"]]) - float(acc["partner_center"])) > band + 1e-9:
            violated.append(acc["partner"])
        if violated:
            broken_pairs.add(pair)
            for actor in violated:
                broken_events[actor] = broken_events.get(actor, 0) + 1
                events.append(f"{actor} broke the currency accord band.")
        else:
            remaining.append(acc)
    state["accords"] = remaining
    cred = state.setdefault("credibility", {})
    for pair in broken_pairs:
        cred[pair] = max(0.0, float(cred.get(pair, mech["cred_start"])) - mech["cred_broken"])
    for pair in kept_pairs - broken_pairs:
        cred[pair] = min(1.0, float(cred.get(pair, mech["cred_start"])) + mech["cred_kept"])
    for pair in list(cred):
        cred[pair] = float(cred[pair]) + mech["cred_drift"] * (mech["cred_start"] - float(cred[pair]))
    state["proposals"] = [p for p in state.get("proposals", []) if turn <= int(p.get("expires_turn", 0))]


def _advance_shock(state, cfg):
    mech = _mech_cfg(cfg)
    shock = state.get("shock")
    if shock and int(shock.get("remaining", 0)) > 0:
        return shock
    if shock:
        state["shock"] = None
    if not mech["shocks_enabled"]:
        return None
    if int(state.get("shock_cooldown", 0)) > 0:
        state["shock_cooldown"] = int(state["shock_cooldown"]) - 1
        return None
    turn = int(state["turn"])
    rng = random.Random(int(cfg.get("seed", 0)) * 1000003 + turn * 7919)
    if rng.random() >= mech["shock_probability"]:
        return None
    kind = rng.choice(list(mech["shock_specs"].keys()))
    spec = mech["shock_specs"][kind] or {}
    actor = rng.choice(country_ids(cfg)) if kind == "capital_outflow" else None
    shock = {
        "kind": kind,
        "actor": actor,
        "magnitude": float(spec.get("magnitude", 0.08)),
        "remaining": int(spec.get("duration_turns", 2)),
        "started_turn": turn,
    }
    state["shock"] = shock
    return shock



_LEARNED_CACHE = {}
_LEARNED_ACTIONS = (
    ("do_nothing", None),
    ("devalue", "medium"),
    ("appreciate", "medium"),
    ("intervene_buy", "low"),
    ("intervene_sell", "low"),
    ("hike_rate", "medium"),
    ("cut_rate", "medium"),
)


def _load_currency_checkpoint(rel_path):
    """Lazy-load a Setting 2 .npz checkpoint with a strict setting tag check."""
    ckpt = Path(rel_path)
    if not ckpt.is_absolute():
        ckpt = REPO_ROOT / ckpt
    key = str(ckpt)
    if key in _LEARNED_CACHE:
        return _LEARNED_CACHE[key]
    card_path = ckpt.with_suffix(".card.json")
    if not card_path.exists():
        raise ValueError(f"currency checkpoint missing model card: {card_path}")
    card = json.loads(card_path.read_text())
    if card.get("setting") != SETTING:
        raise ValueError(
            f"checkpoint setting mismatch: got {card.get('setting')!r}, expected {SETTING!r}"
        )
    try:
        import numpy as np
    except ImportError as exc:
        raise ValueError("numpy is required to run learned currency checkpoints") from exc
    if not ckpt.exists():
        raise ValueError(f"currency checkpoint not found: {ckpt}")
    with np.load(ckpt) as data:
        params = {k: data[k] for k in data.files}
    _LEARNED_CACHE[key] = (params, card)
    return params, card


def _learned_feature_vec(state, cfg, actor):
    """NumPy mirror of train_currency feature builder for Godot inference."""
    import numpy as np

    ids = country_ids(cfg)
    by_id = _by_id(cfg)
    n = len(ids)
    i = ids.index(actor)
    gdp_map = {c["id"]: float(c["gdp"]) for c in cfg["countries"]}
    gdp_max = max(gdp_map.values()) or 1.0
    gdp = gdp_map[actor] or 1.0
    own = [
        float(state["fx_index"][actor]),
        float(state["inflation"][actor]),
        float(state["fx_reserves"][actor]) / gdp,
        float(state["policy_rate"][actor]),
        float(state["approval"][actor]) / 100.0,
        float(state["political_capital"][actor]) / max(float(cfg["political_capital"]["cap"]), 1.0),
        float(by_id[actor]["openness"]),
        float(by_id[actor].get("foreign_debt_share", 0.0)),
        gdp / gdp_max,
    ]
    fx_all = [float(state["fx_index"][c]) for c in ids]
    inf_all = [float(state["inflation"][c]) for c in ids]
    turn_feat = [float(state["turn"]) / 21.0]
    one_hot = [1.0 if idx == i else 0.0 for idx in range(n)]
    return np.clip(np.asarray(own + fx_all + inf_all + turn_feat + one_hot, dtype=np.float64), -10.0, 10.0)


def _learned_action(state, cfg, actor, checkpoint_rel):
    """Greedy masked inference for a saved currency_ppo.npz checkpoint."""
    import numpy as np

    params, card = _load_currency_checkpoint(checkpoint_rel)
    x = _learned_feature_vec(state, cfg, actor)
    if x.shape[0] != int(params["w1"].shape[0]):
        raise ValueError(
            f"checkpoint feature_dim mismatch: model expects {params['w1'].shape[0]}, got {x.shape[0]}"
        )
    h = np.tanh(x @ params["w1"] + params["b1"])
    h = np.tanh(h @ params["w2"] + params["b2"])
    logits = h @ params["pi_w"] + params["pi_b"]
    mask = build_mask(state, cfg, actor)
    allowed = []
    for idx, (kind, tier) in enumerate(_LEARNED_ACTIONS[: logits.shape[0]]):
        if kind == "do_nothing":
            allowed.append(True)
        else:
            allowed.append(bool(mask.get(kind, {}).get(tier, False)))
    masked = np.where(np.asarray(allowed, dtype=bool), logits, -1e30)
    pick = int(np.argmax(masked))
    kind, tier = _LEARNED_ACTIONS[pick]
    return [{"type": kind}] if kind == "do_nothing" else [{"type": kind, "tier": tier}]


def _default_agent_actions(state, cfg, exclude=None, difficulty=None):
    src = str(REPO_ROOT / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    from tradewar.agents import currency_classical

    roster_path = DEFAULT_ROSTER
    with open(roster_path) as f:
        roster = json.load(f)
    override_core = None
    learned_ckpt = None
    if difficulty and difficulty in roster.get("difficulty_presets", {}):
        preset = roster["difficulty_presets"][difficulty]
        override_core = preset.get("core")
        if override_core == "learned":
            learned_ckpt = preset.get("checkpoint", "models/currency_ppo.npz")
    actions_by_actor = {}
    for cid in country_ids(cfg):
        if cid == exclude:
            continue
        entry = roster.get("composition", {}).get(cid, {})
        core_name = override_core or entry.get("core", "band_keeper")
        if core_name == "learned":
            actions_by_actor[cid] = _learned_action(
                state, cfg, cid, learned_ckpt or "models/currency_ppo.npz"
            )
            continue
        personality = entry.get("personality", {})
        obs = build_observation(state, cfg, cid)
        mask = build_mask(state, cfg, cid)
        ctx = {"actor": cid, "observation": obs, "mask": mask, "personality": personality}
        rng = random.Random(int(cfg.get("seed", 0)) + int(state["turn"]) * 10007 + zlib.crc32(cid.encode()))
        actions_by_actor[cid] = currency_classical.decide(core_name, ctx, rng)
    return actions_by_actor


def end_turn(state, payload, cfg, agent_actions=None):
    payload = payload or {}
    if state.get("setting") != SETTING:
        state = _normalize_state(state, cfg)
    if _terminal_status(state, cfg)["status"] != "ongoing":
        term = state.get("terminal") or {}
        state["events"] = [f"Game over ({term.get('reason', 'finished')}). Reset to play again."]
        return _sync_metrics(state, cfg)

    human_actions = {}
    for entry in state.pop("pending_actions", []) or []:
        human_actions.setdefault(entry.get("actor"), []).append(
            {k: v for k, v in entry.items() if k != "actor"}
        )

    if agent_actions is not None:
        merged = {a: list(agent_actions.get(a, [])) + human_actions.get(a, []) for a in country_ids(cfg)}
    elif payload.get("actor") is not None or payload.get("spectator"):
        ai = _default_agent_actions(state, cfg, exclude=payload.get("actor"), difficulty=payload.get("difficulty"))
        merged = {a: list(ai.get(a, [])) + human_actions.get(a, []) for a in country_ids(cfg)}
    else:
        merged = human_actions

    events, applied, erratic_events, broken_events = [], [], {}, {}
    budget = int(cfg.get("action_budget", 3))
    for cid in country_ids(cfg):
        used = 0
        for action in merged.get(cid, []):
            if used >= budget:
                break
            if isinstance(action, dict) and _apply_one_action(state, cfg, cid, action, events, applied, erratic_events):
                used += 1

    state["action_log"] = list(state.get("action_log", [])) + applied
    mech = _mech_cfg(cfg)
    _advance_accords(state, cfg, events, broken_events)
    state["reputation_current"] = {
        cid: -0.15 * float(broken_events.get(cid, 0)) - 0.02 * float(erratic_events.get(cid, 0))
        for cid in country_ids(cfg)
    }
    _advance_shock(state, cfg)
    state["outcomes"] = compute_outcomes(
        state["fx_index"], cfg, inflation=state["inflation"],
        shock=state.get("shock"), reputation=state.get("reputation_current"),
    )

    # Update inflation, approval, political capital.
    cap_cfg = cfg["political_capital"]
    app_cfg = cfg["approval"]
    for cid in country_ids(cfg):
        depreciation = max(0.0, 1.0 / float(state["fx_index"][cid]) - 1.0)
        cur_inf = float(state["inflation"][cid])
        new_inf = max(0.0, cur_inf * (1.0 - mech["inflation_decay"]) + mech["inflation_feed"] * depreciation)
        state["inflation"][cid] = new_inf

        cur_app = float(state["approval"][cid])
        sig = state["outcomes"]["countries"][cid]["approval_signal"]
        new_app = cur_app + float(app_cfg["drift_back"]) * (float(app_cfg["baseline"]) - cur_app) + 100.0 * sig
        state["approval"][cid] = max(0.0, min(100.0, new_app))

        new_cap = float(state["political_capital"][cid]) + float(cap_cfg["regen_per_turn"])
        state["political_capital"][cid] = max(0.0, min(float(cap_cfg["cap"]), new_cap))

        if mech["reserve_tb_pass"] > 0.0:
            flows_post = state["outcomes"].get("trade_flows") or {}
            exports_bn = sum(
                flows_post.get(i, {}).get(cid, {}).get(s, 0.0)
                for i in country_ids(cfg) if i != cid for s in sector_ids(cfg)
            )
            imports_bn = sum(
                sum(flows_post.get(cid, {}).get(j, {}).values())
                for j in flows_post.get(cid, {})
            )
            tb_bn = exports_bn - imports_bn
            state["fx_reserves"][cid] = max(
                0.0, float(state["fx_reserves"][cid]) + mech["reserve_tb_pass"] * tb_bn
            )

    shock_now = state.get("shock")
    if shock_now:
        shock_now["remaining"] = int(shock_now.get("remaining", 0)) - 1
        if shock_now["remaining"] <= 0:
            state["shock"] = None
            state["shock_cooldown"] = mech["shock_cooldown"]

    threshold = 100.0 * float(cfg["reward"]["collapse_threshold"])
    if state["outcomes"]["world_trade_index"] < threshold:
        state["collapse_turns"] = int(state.get("collapse_turns", 0)) + 1
    else:
        state["collapse_turns"] = 0

    completed = int(state["turn"])
    state["events"] = events or ["No FX changes this turn."]
    state["turn"] = completed + 1
    _sync_metrics(state, cfg)
    snapshot = {
        "turn": completed,
        "world_trade_index": round(float(state["outcomes"]["world_trade_index"]), 4),
        "metrics": copy.deepcopy(state["metrics"]),
    }
    state["metrics_history"] = (list(state.get("metrics_history", [])) + [snapshot])[-200:]
    return state


_OPS = {
    ">=": lambda a, b: a >= b,
    "<=": lambda a, b: a <= b,
    ">": lambda a, b: a > b,
    "<": lambda a, b: a < b,
}


def load_scenario(scenario_id):
    path = REPO_ROOT / "configs" / "scenarios" / f"{scenario_id}.json"
    with open(path) as f:
        return json.load(f)


def apply_scenario(cfg, scenario):
    state = initial_state(cfg)
    state["scenario"] = scenario
    for cid, val in (scenario.get("initial_fx") or {}).items():
        state["fx_index"][cid] = _clamp_fx(val, cfg)
    for cid, val in (scenario.get("initial_inflation") or {}).items():
        state["inflation"][cid] = max(0.0, float(val))
    for cid, val in (scenario.get("initial_fx_reserves") or {}).items():
        state["fx_reserves"][cid] = max(0.0, float(val))
    return _normalize_state(state, cfg)


def check_scenario_outcome(state, cfg, scenario):
    def metric_val(cond):
        m = cond["metric"]
        actor = cond.get("actor")
        if m == "turn":
            return float(state["turn"])
        if m == "world_trade_index":
            return float(state["outcomes"]["world_trade_index"])
        if m == "approval":
            return float(state["approval"][actor])
        if m == "inflation":
            return float(state["inflation"][actor])
        if m == "fx_reserves":
            return float(state["fx_reserves"][actor])
        if m == "fx_index":
            return float(state["fx_index"][actor])
        if m == "welfare_pct_gdp":
            return float(state["outcomes"]["countries"][actor]["welfare_pct_gdp"])
        raise ValueError(f"unknown currency scenario metric: {m}")

    lose_checks = [
        {**c, "value": metric_val(c), "met": _OPS[c["op"]](metric_val(c), float(c["threshold"]))}
        for c in scenario.get("lose", [])
    ]
    win_checks = [
        {**c, "value": metric_val(c), "met": _OPS[c["op"]](metric_val(c), float(c["threshold"]))}
        for c in scenario.get("win", [])
    ]
    if any(r["met"] for r in lose_checks):
        status = "lost"
    elif win_checks and all(r["met"] for r in win_checks):
        status = "won"
    else:
        status = "ongoing"
    return {"status": status, "win_checks": win_checks, "lose_checks": lose_checks}


def _attach_advisor(state, cfg, actor):
    src = str(REPO_ROOT / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    from tradewar.advisor.currency_advisor import advise, news_headlines

    state["advisor"] = advise(state, cfg, actor) if actor in country_ids(cfg) else []
    state["news"] = news_headlines(state, cfg)
    return state


def handle(state, payload, cfg):
    state = _normalize_state(state, cfg)
    kind = payload.get("type")
    actor = payload.get("actor") or cfg["countries"][0]["id"]
    if kind == "reset":
        if payload.get("scenario_id"):
            return _attach_advisor(apply_scenario(cfg, load_scenario(payload["scenario_id"])), cfg, actor)
        return _attach_advisor(initial_state(cfg), cfg, actor)
    if kind == "scenario":
        return _attach_advisor(apply_scenario(cfg, load_scenario(payload["scenario_id"])), cfg, actor)
    if kind == "get_state":
        return _attach_advisor(state, cfg, actor)
    if kind in CURRENCY_ACTION_KINDS:
        entry = {
            "actor": actor,
            "type": kind,
            "partner": payload.get("partner"),
            "tier": payload.get("tier", "medium"),
        }
        state.setdefault("pending_actions", []).append(entry)
        state["events"] = [f"Turn {state['turn']}: {actor} queued {kind} (applies at end of turn)."]
        return _attach_advisor(state, cfg, actor)
    if kind == "clear_queue":
        state["pending_actions"] = [
            a for a in state.get("pending_actions", []) if a.get("actor") != actor
        ]
        state["events"] = [f"Turn {state['turn']}: {actor} cleared queued actions."]
        return _attach_advisor(state, cfg, actor)
    if kind == "end_turn":
        return _attach_advisor(end_turn(state, payload, cfg), cfg, actor)
    raise ValueError(f"unknown currency request type: {kind}")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    return _run_file_protocol(argv, handle, initial_state, load_config)


if __name__ == "__main__":
    raise SystemExit(main())
