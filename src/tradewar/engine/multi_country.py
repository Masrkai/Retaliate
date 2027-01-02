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
explicitly. Schema v2 adds deals, exemptions, disputes, subsidies
(Mechanics 5.9/5.10, Phase 1/2 of the tariff-war-gaps plan), seeded
shocks (5.11, opt-in via cfg["shocks"]["enabled"]), per-sector parameter
overrides and optional baseline-tariff / MFN / preferential matrices
(Phase 5), and an opt-in persistent-flows spike (Phase 4, cfg flag
"persistent_flows"; the JAX env stays static). Schema v3 (M9, Mechanics
5.12-5.15) adds blocs, export controls, a retaliate bundle with a
dispute-to-remedy pathway, and capacity-limited diversion with
transshipment (capacity opt-in via cfg["capacity"]).
Stdlib-only here; the JAX vectorized engine is M3.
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
SCHEMA_VERSION = 3


def load_config(path=None):
    with open(path or DEFAULT_CONFIG) as f:
        cfg = json.load(f)
    validate_config(cfg)
    return cfg


def validate_config(cfg):
    def _number(value, label, lo=None, hi=None, lo_exclusive=False):
        # Round 3 (KNOWN-8 removal): semantic ranges are load-time
        # contract. Bool/str numerics are rejected, not coerced, so a
        # typo'd override fails loudly instead of silently doing nothing.
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{label} must be a number")
        amount = float(value)
        if amount != amount or amount in (float("inf"), float("-inf")):
            raise ValueError(f"{label} must be finite")
        if lo is not None and (amount <= lo if lo_exclusive else amount < lo):
            raise ValueError(f"{label} out of range: {amount}")
        if hi is not None and amount > hi:
            raise ValueError(f"{label} out of range: {amount}")
        return amount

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
        # Semantic ranges (KNOWN-8): signs and share entries. Openness
        # has no upper bound (gross trade/GDP can exceed 1), but GDP must
        # be positive and every share/lobbying entry non-negative.
        _number(country.get("gdp"), f"{country['id']} gdp", lo=0.0, lo_exclusive=True)
        _number(country.get("openness"), f"{country['id']} openness", lo=0.0)
        for field in ("output_share", "export_mix", "lobbying", "import_shares"):
            for key, value in country[field].items():
                _number(value, f"{country['id']} {field}[{key}]", lo=0.0)
        if sum(float(v) for v in country["lobbying"].values()) <= 0:
            raise ValueError(f"{country['id']} lobbying weights must be positive on average")
        if country["id"] in country["import_shares"]:
            raise ValueError(f"{country['id']} import_shares must not name itself")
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
    for sector in sectors:
        if sector not in cfg["row_export_mix"]:
            raise ValueError(f"row_export_mix missing [{sector}]")
    for sector, value in cfg["row_export_mix"].items():
        _number(value, f"row_export_mix[{sector}]", lo=0.0)
    if abs(sum(cfg["row_export_mix"].values()) - 1.0) > 1e-6:
        raise ValueError("row_export_mix must sum to 1")
    # Global physics and meter ranges (docs/parameters.md section 1).
    _number(cfg.get("pass_through"), "pass_through", lo=0.0, hi=1.0)
    _number(cfg.get("trade_elasticity"), "trade_elasticity", lo=0.0, lo_exclusive=True)
    _number(cfg.get("imported_input_share"), "imported_input_share", lo=0.0, hi=1.0)
    _number(cfg.get("domestic_diversion_share"), "domestic_diversion_share", lo=0.0, hi=1.0)
    _number(cfg.get("domestic_output_share_of_gdp"), "domestic_output_share_of_gdp", lo=0.0, hi=1.0)
    ceiling = _number(cfg.get("tariff_ceiling"), "tariff_ceiling", lo=0.0, lo_exclusive=True)
    budget = _number(cfg.get("action_budget"), "action_budget", lo=1.0)
    if budget != int(budget):
        raise ValueError("action_budget must be a positive integer")
    tier_steps = cfg.get("tier_steps")
    if not isinstance(tier_steps, dict):
        raise ValueError("tier_steps must be a dict low/medium/high")
    steps = [
        _number(tier_steps.get(tier), f"tier_steps.{tier}", lo=0.0, lo_exclusive=True)
        for tier in ("low", "medium", "high")
    ]
    if not steps[0] <= steps[1] <= steps[2]:
        raise ValueError("tier_steps must be non-decreasing (low <= medium <= high)")
    capital_cfg = cfg.get("political_capital")
    if not isinstance(capital_cfg, dict):
        raise ValueError("political_capital must be a dict cap/start/regen_per_turn/costs")
    cap = _number(capital_cfg.get("cap"), "political_capital.cap", lo=0.0, lo_exclusive=True)
    _number(capital_cfg.get("start"), "political_capital.start", lo=0.0, hi=cap)
    _number(capital_cfg.get("regen_per_turn"), "political_capital.regen_per_turn", lo=0.0)
    capital_costs = capital_cfg.get("costs")
    if not isinstance(capital_costs, dict):
        raise ValueError("political_capital.costs must be a dict low/medium/high")
    for tier in ("low", "medium", "high"):
        _number(capital_costs.get(tier), f"political_capital.costs.{tier}", lo=0.0)
    approval_cfg = cfg.get("approval")
    if not isinstance(approval_cfg, dict):
        raise ValueError("approval must be a dict start/baseline/weights")
    for field in ("start", "baseline"):
        _number(approval_cfg.get(field), f"approval.{field}", lo=0.0, hi=100.0)
    _number(approval_cfg.get("drift_back"), "approval.drift_back", lo=0.0, hi=1.0)
    for field in ("price_weight", "employment_weight"):
        _number(approval_cfg.get(field), f"approval.{field}", lo=0.0)
    reward_cfg = cfg.get("reward")
    if not isinstance(reward_cfg, dict):
        raise ValueError("reward must be a dict collapse_threshold/collapse_penalty")
    _number(reward_cfg.get("collapse_threshold"), "reward.collapse_threshold", lo=0.0, hi=1.0)
    _number(reward_cfg.get("collapse_penalty"), "reward.collapse_penalty", lo=0.0)
    shocks_cfg = cfg.get("shocks")
    if shocks_cfg is not None:
        if not isinstance(shocks_cfg, dict):
            raise ValueError("shocks must be a dict")
        if "probability_per_turn" in shocks_cfg:
            _number(shocks_cfg["probability_per_turn"], "shocks.probability_per_turn", lo=0.0, hi=1.0)
        if "cooldown_turns" in shocks_cfg:
            cooldown = _number(shocks_cfg["cooldown_turns"], "shocks.cooldown_turns", lo=0.0)
            if cooldown != int(cooldown):
                raise ValueError("shocks.cooldown_turns must be a non-negative integer")
        shock_kinds = shocks_cfg.get("kinds") or {}
        if not isinstance(shock_kinds, dict):
            raise ValueError("shocks.kinds must be a dict")
        known_kinds = {"commodity_price_spike", "supply_chain_disruption",
                       "currency_swing", "demand_slump"}
        for kind, spec in shock_kinds.items():
            if kind not in known_kinds:
                raise ValueError(f"shocks.kinds unknown kind {kind}")
            if not isinstance(spec, dict):
                raise ValueError(f"shocks.kinds[{kind}] must be a dict")
            if "magnitude" in spec:
                _number(spec["magnitude"], f"shocks.kinds[{kind}].magnitude", lo=0.0)
            if "duration_turns" in spec:
                duration = _number(spec["duration_turns"], f"shocks.kinds[{kind}].duration_turns",
                                   lo=0.0, lo_exclusive=True)
                if duration != int(duration):
                    raise ValueError(f"shocks.kinds[{kind}].duration_turns must be a positive integer")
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
    # Optional Phase 5 tariff matrices: same nesting, rates instead of flows.
    for matrix_key in ("baseline_tariffs", "mfn_ceiling", "pref_floor"):
        matrix = cfg.get(matrix_key)
        if matrix is None:
            continue
        if not isinstance(matrix, dict):
            raise ValueError(f"{matrix_key} must be a dict importer->exporter->sector")
        for importer, by_exporter in matrix.items():
            if importer not in ids:
                raise ValueError(f"{matrix_key} unknown importer {importer}")
            if not isinstance(by_exporter, dict):
                raise ValueError(f"{matrix_key}[{importer}] must be a dict by exporter")
            for exporter, by_sector in by_exporter.items():
                if exporter not in ids:
                    raise ValueError(f"{matrix_key} unknown exporter {exporter}")
                if exporter == importer:
                    raise ValueError(f"{matrix_key} self-cell for {importer}")
                if not isinstance(by_sector, dict):
                    raise ValueError(f"{matrix_key}[{importer}][{exporter}] must be a dict by sector")
                for sector, value in by_sector.items():
                    if sector not in sectors:
                        raise ValueError(f"{matrix_key} unknown sector {sector}")
                    amount = float(value)
                    if amount < 0 or amount != amount or amount in (float("inf"), float("-inf")):
                        raise ValueError(f"{matrix_key}[{importer}][{exporter}][{sector}] must be finite and non-negative")
    # Tariff-matrix orderings (KNOWN-8): a pref floor above the MFN
    # ceiling, or an MFN ceiling above the global ceiling, is a config
    # contradiction resolved silently at clamp time before round 3.
    mfn = cfg.get("mfn_ceiling") or {}
    pref = cfg.get("pref_floor") or {}
    for importer, by_exporter in mfn.items():
        for exporter, by_sector in by_exporter.items():
            for sector, value in by_sector.items():
                if float(value) > ceiling:
                    raise ValueError(
                        f"mfn_ceiling[{importer}][{exporter}][{sector}] exceeds tariff_ceiling")
                pref_value = pref.get(importer, {}).get(exporter, {}).get(sector)
                if pref_value is not None and float(pref_value) > float(value):
                    raise ValueError(
                        f"pref_floor[{importer}][{exporter}][{sector}] exceeds mfn_ceiling")
    sector_params = cfg.get("sector_params") or {}
    if not isinstance(sector_params, dict):
        raise ValueError("sector_params must be a dict sector->param->value")
    allowed_params = {"pass_through", "trade_elasticity", "imported_input_share",
                      "domestic_diversion_share"}
    for sector, params in sector_params.items():
        if sector not in sectors:
            raise ValueError(f"sector_params unknown sector {sector}")
        if not isinstance(params, dict):
            raise ValueError(f"sector_params[{sector}] must be a dict")
        for param, value in params.items():
            if param not in allowed_params:
                raise ValueError(f"sector_params[{sector}] unknown param {param}")
            label = f"sector_params[{sector}][{param}]"
            if param == "trade_elasticity":
                _number(value, label, lo=0.0, lo_exclusive=True)
            elif param in ("pass_through", "imported_input_share", "domestic_diversion_share"):
                _number(value, label, lo=0.0, hi=1.0)
            else:
                _number(value, label, lo=0.0)


    # M9 blocs + capacity/transshipment blocks (optional; absent = v2 behaviour).
    seen_bloc_ids = set()
    for bloc in cfg.get("blocs") or []:
        if not isinstance(bloc, dict) or not bloc.get("id"):
            raise ValueError("each bloc needs an id")
        if bloc["id"] in seen_bloc_ids:
            raise ValueError(f"duplicate bloc id: {bloc['id']}")
        seen_bloc_ids.add(bloc["id"])
        eligible = bloc.get("eligible") or []
        if len(eligible) != len(set(eligible)):
            raise ValueError(f"bloc {bloc['id']} has duplicate eligible actors")
        for member in eligible:
            if member not in ids:
                raise ValueError(f"bloc {bloc['id']} has unknown eligible actor {member}")
        rate = bloc.get("internal_rate", 0.0)
        if rate != "pref":
            _number(rate, f"bloc {bloc['id']} internal_rate", lo=0.0, hi=1.0)
    for block_key in ("capacity", "transshipment"):
        block = cfg.get(block_key)
        if block is not None and not isinstance(block, dict):
            raise ValueError(f"{block_key} must be a dict")
    capacity_cfg = cfg.get("capacity")
    if isinstance(capacity_cfg, dict) and "headroom_fraction" in capacity_cfg:
        _number(capacity_cfg["headroom_fraction"], "capacity.headroom_fraction", lo=0.0)
    transshipment_cfg = cfg.get("transshipment")
    if isinstance(transshipment_cfg, dict):
        if "premium" in transshipment_cfg:
            _number(transshipment_cfg["premium"], "transshipment.premium", lo=0.0)
        if "seizure_fraction" in transshipment_cfg:
            _number(transshipment_cfg["seizure_fraction"], "transshipment.seizure_fraction",
                    lo=0.0, hi=1.0)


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


def _cell_matrix(cfg, key, importer, exporter, sector):
    """Optional per-cell matrix value (baseline tariffs / MFN / Pref)."""
    matrix = cfg.get(key) or {}
    try:
        return float(matrix[importer][exporter][sector])
    except (KeyError, TypeError, ValueError):
        return None


def _cell_floor(cfg, importer, exporter, sector):
    value = _cell_matrix(cfg, "pref_floor", importer, exporter, sector)
    return 0.0 if value is None else max(0.0, value)


def _blocs(cfg):
    return list(cfg.get("blocs") or [])


def _bloc_by_id(cfg, bloc_id):
    for bloc in _blocs(cfg):
        if bloc.get("id") == bloc_id:
            return bloc
    return None


def _bloc_internal_ceiling(cfg, importer, exporter, sector, membership=None):
    """Effective ceiling for an intra-bloc cell, else None (Mechanics 5.12)."""
    if not membership:
        return None
    bloc_id = membership.get(importer)
    if not bloc_id or bloc_id != membership.get(exporter):
        return None
    bloc = _bloc_by_id(cfg, bloc_id)
    if bloc is None:
        return None
    rate = bloc.get("internal_rate", 0.0)
    if rate == "pref":
        pref = _cell_matrix(cfg, "pref_floor", importer, exporter, sector)
        return 0.0 if pref is None else float(pref)
    return float(rate)


def _cell_ceiling(cfg, importer, exporter, sector, membership=None):
    value = _cell_matrix(cfg, "mfn_ceiling", importer, exporter, sector)
    ceiling = float(cfg["tariff_ceiling"]) if value is None else value
    ceiling = min(float(cfg["tariff_ceiling"]), ceiling)
    internal = _bloc_internal_ceiling(cfg, importer, exporter, sector, membership)
    if internal is not None:
        ceiling = min(ceiling, internal)
    return max(_cell_floor(cfg, importer, exporter, sector), ceiling)


def _clamp_level(level, cfg, importer=None, exporter=None, sector=None, membership=None):
    if importer is None or exporter is None or sector is None:
        return max(0.0, min(float(cfg["tariff_ceiling"]), float(level)))
    return max(
        _cell_floor(cfg, importer, exporter, sector),
        min(_cell_ceiling(cfg, importer, exporter, sector, membership), float(level)),
    )


def _capacity_cfg(cfg):
    """Capacity/transshipment settings; None capacity = legacy v2 diversion."""
    cap = cfg.get("capacity")
    if not isinstance(cap, dict):
        return None
    trans = cfg.get("transshipment") or {}
    return {
        "headroom": float(cap.get("headroom_fraction", 3.0)),
        "premium": float(trans.get("premium", 0.10)),
        "seizure": float(trans.get("seizure_fraction", 0.25)),
        "enabled": bool(trans.get("enabled", True)),
    }


def _sector_param(cfg, key, sector):
    """Per-sector parameter with scalar legacy fallback (Phase 5)."""
    overrides = (cfg.get("sector_params") or {}).get(sector) or {}
    if key in overrides:
        return float(overrides[key])
    return float(cfg[key])


def _mech_cfg(cfg):
    """Deal/subsidy/dispute/shock settings (defaults mirror parameters.md)."""
    deal = cfg.get("deal") or {}
    credibility = deal.get("credibility") or {}
    subsidy = cfg.get("subsidy") or {}
    dispute = cfg.get("dispute") or {}
    shocks = cfg.get("shocks") or {}
    return {
        "deal_duration": int(deal.get("duration_turns", 8)),
        "deal_propose_cost": float(deal.get("propose_cost", 10.0)),
        "exemption_cost": float(deal.get("exemption_cost", 10.0)),
        "credibility_start": float(credibility.get("start", 0.5)),
        "credibility_kept": float(credibility.get("kept", 0.05)),
        "credibility_broken": float(credibility.get("broken", 0.15)),
        "credibility_drift": float(credibility.get("drift", 0.05)),
        "subsidy_duration": int(subsidy.get("duration_turns", 4)),
        "subsidy_boost": {
            t: float((subsidy.get("boost") or {}).get(t, d))
            for t, d in (("low", 0.02), ("medium", 0.05), ("high", 0.10))
        },
        "subsidy_debit": {
            t: float((subsidy.get("debit_gdp_fraction") or {}).get(t, d))
            for t, d in (("low", 0.005), ("medium", 0.01), ("high", 0.02))
        },
        "subsidy_cost": {
            t: float((subsidy.get("costs") or {}).get(t, d))
            for t, d in (("low", 10.0), ("medium", 15.0), ("high", 20.0))
        },
        "dispute_cost": float(dispute.get("cost", 5.0)),
        "dispute_pressure": float(dispute.get("pressure", 1.0)),
        "dispute_decay": float(dispute.get("decay", 0.5)),
        # M9 schema v3 (Mechanics 5.12-5.15; values mirror parameters.md).
        "bloc_join_cost": float((cfg.get("bloc") or {}).get("join_cost", 15.0)),
        "bloc_leave_cost": float((cfg.get("bloc") or {}).get("leave_cost", 15.0)),
        "bloc_cooldown": int((cfg.get("bloc") or {}).get("rejoin_cooldown_turns", 4)),
        "export_steps": {
            t: float(((cfg.get("export_control") or {}).get("steps") or {}).get(t, d))
            for t, d in (("low", 0.25), ("medium", 0.50), ("high", 1.00))
        },
        "remedy_delay": int((cfg.get("remedy") or {}).get("delay_turns", 3)),
        "remedy_threshold": float((cfg.get("remedy") or {}).get("pressure_threshold", 0.1)),
        "remedy_duration": int((cfg.get("remedy") or {}).get("duration_turns", 4)),
        "remedy_cost_factor": float((cfg.get("remedy") or {}).get("cost_factor", 0.5)),
        "shocks_enabled": bool(shocks.get("enabled", False)),
        "shock_probability": float(shocks.get("probability_per_turn", 0.1)),
        "shock_cooldown": int(shocks.get("cooldown_turns", 4)),
        "shock_specs": shocks.get("kinds") or {
            "commodity_price_spike": {"magnitude": 0.10, "duration_turns": 2},
            "supply_chain_disruption": {"magnitude": 0.10, "duration_turns": 3},
            "currency_swing": {"magnitude": 0.08, "duration_turns": 2},
            "demand_slump": {"magnitude": 0.05, "duration_turns": 3},
        },
    }


def _pair_key(a, b):
    return "|".join(sorted((a, b)))


def _credibility(state, cfg, a, b):
    cred = state.setdefault("credibility", {})
    key = _pair_key(a, b)
    if key not in cred:
        cred[key] = _mech_cfg(cfg)["credibility_start"]
    return float(cred[key])


def _shock_price_factor(shock, importer, sector):
    if not shock:
        return 1.0
    kind = shock.get("kind")
    mag = float(shock.get("magnitude", 0.0))
    if kind == "commodity_price_spike" and sector == "energy":
        return 1.0 + mag
    if kind == "currency_swing" and shock.get("actor") == importer:
        return 1.0 + mag
    return 1.0


def _shock_volume_factor(shock):
    if shock and shock.get("kind") in ("supply_chain_disruption", "demand_slump"):
        return max(0.0, 1.0 - float(shock.get("magnitude", 0.0)))
    return 1.0


def _empty_tariffs(cfg):
    ids = country_ids(cfg)
    sectors = sector_ids(cfg)
    return {
        i: {j: {s: 0.0 for s in sectors} for j in ids}
        for i in ids
    }


def initial_tariffs(cfg):
    """Starting tariff matrix: cfg baseline_tariffs when present, else zeros."""
    tariffs = _empty_tariffs(cfg)
    matrix = cfg.get("baseline_tariffs") or {}
    for i in country_ids(cfg):
        for j in country_ids(cfg):
            if i == j:
                continue
            for s in sector_ids(cfg):
                value = _cell_matrix(cfg, "baseline_tariffs", i, j, s)
                if value is not None:
                    tariffs[i][j][s] = _clamp_level(value, cfg, i, j, s)
    return tariffs


def _waterfill(pool, weights, caps):
    """Proportional allocation with per-recipient caps (Mechanics 5.15).

    Returns (placed dict, remaining). Recipients are processed in
    weight-proportional shares; capped recipients hand their excess
    back into the pool for redistribution among the uncapped.
    """
    placed = {k: 0.0 for k in weights}
    remaining = float(pool)
    active = {k for k in weights if weights[k] > 0 and caps.get(k, 0.0) > 0}
    cap_rem = {k: float(caps.get(k, 0.0)) for k in active}
    for _ in range(len(weights) + 1):
        if remaining <= 1e-12 or not active:
            break
        total_w = sum(weights[k] for k in active)
        if total_w <= 0:
            break
        capped = [
            k for k in active
            if remaining * weights[k] / total_w > cap_rem[k] + 1e-12
        ]
        if not capped:
            for k in active:
                placed[k] += remaining * weights[k] / total_w
            remaining = 0.0
            break
        for k in capped:
            placed[k] += cap_rem[k]
            remaining -= cap_rem[k]
            active.discard(k)
    return placed, max(0.0, remaining)


def compute_outcomes(tariffs, cfg, shock=None, subsidies=None, reputation=None, flows_override=None,
                     export_restrictions=None, membership=None):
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

    Optional stateful inputs (schema v2): per-sector parameters come from
    cfg["sector_params"] with scalar fallbacks; ``shock`` is the active
    seeded shock dict or None; ``subsidies`` maps actor->sector->output
    boost fraction; ``reputation`` maps actor->reward component value
    (default 0); ``flows_override`` replaces the baseline flow matrix
    (persistent-flows spike, Phase 4). Schema v3: ``export_restrictions``
    maps exporter->importer->sector->restricted fraction (Mechanics
    5.13); ``membership`` maps actor->bloc id for intra-bloc ceilings
    (5.12). A ``capacity`` block in cfg switches diversion to the
    capped/transshipment allocation (5.15). All defaults reproduce v2.
    """
    ids = country_ids(cfg)
    sectors = sector_ids(cfg)
    by_id = _by_id(cfg)
    flows = flows_override if flows_override is not None else baseline_flows(cfg)
    vol_factor = _shock_volume_factor(shock)

    def level(i, j, s):
        return _clamp_level(tariffs.get(i, {}).get(j, {}).get(s, 0.0), cfg, i, j, s, membership)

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
            "export_restricted_volume": 0.0,
            "unmet_demand": 0.0,
            "transshipped_volume": 0.0,
            "seized_volume": 0.0,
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
                "export_restricted_volume": 0.0,
                "unmet_demand": 0.0,
                "transshipped_volume": 0.0,
                "seized_volume": 0.0,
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
            phi = _sector_param(cfg, "pass_through", s)
            elasticity = _sector_param(cfg, "trade_elasticity", s)
            input_share = _sector_param(cfg, "imported_input_share", s)
            diversion = _sector_param(cfg, "domestic_diversion_share", s)
            shock_factor = _shock_price_factor(shock, i, s)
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
                price_factor = (1.0 + phi * t) * shock_factor
                multiplier = price_factor ** -elasticity
                quantity = multiplier * flow * vol_factor
                border_factor = max(0.0, 1.0 - (1.0 - phi) * t)
                displaced = max(flow - quantity, 0.0)
                # Export controls (5.13): banned share does not ship.
                restrict = 0.0
                if export_restrictions and j in by_id:
                    restrict = float(
                        ((export_restrictions.get(j) or {}).get(i) or {}).get(s, 0.0) or 0.0
                    )
                    restrict = min(1.0, max(0.0, restrict))
                allowed_qty = quantity * (1.0 - restrict)
                banned = quantity - allowed_qty
                displaced_eff = displaced + banned
                post_flows[i][j][s] = allowed_qty
                cells.append((j, flow, t, multiplier, displaced_eff, banned, restrict))
                comp_i = components[i]
                # Shock price pain beyond the tariff-driven phi*t term.
                extra_rate = max(price_factor - 1.0 - phi * t, 0.0)
                comp_i["tariff_revenue"] += t * border_factor * allowed_qty
                comp_i["consumer_loss"] += (
                    phi * t * allowed_qty + 0.5 * phi * t * displaced
                    + phi * t * banned + 0.5 * phi * t * banned
                    + extra_rate * allowed_qty + 0.5 * extra_rate * displaced
                    + extra_rate * banned
                )
                sector_components[i][s]["tariff_revenue"] += t * border_factor * allowed_qty
                sector_components[i][s]["consumer_loss"] += (
                    phi * t * allowed_qty + 0.5 * phi * t * displaced
                    + phi * t * banned + 0.5 * phi * t * banned
                    + extra_rate * allowed_qty + 0.5 * extra_rate * displaced
                    + extra_rate * banned
                )
                if j in by_id:
                    loss = (
                        (1.0 - phi) * t * allowed_qty + 0.5 * (1.0 - phi) * t * displaced
                        + (1.0 - phi) * t * banned + 0.5 * (1.0 - phi) * t * banned
                    )
                    components[j]["export_producer_loss"] += loss
                    sector_components[j][s]["export_producer_loss"] += loss
                    if banned > 0:
                        components[j]["export_restricted_volume"] += banned
                        sector_components[j][s]["export_restricted_volume"] += banned
            # One-step imported-input cost, origin-share weighted (5.5).
            if total_sector > 0:
                weighted = sum(
                    (flow / total_sector) * (phi * t * multiplier + restrict * phi * 0.5)
                    for _, flow, t, multiplier, _, _, restrict in cells
                )
                input_cost = input_share * domestic_output(cfg, i, s) * weighted
                if shock and shock.get("kind") == "supply_chain_disruption":
                    input_cost *= 1.0 + float(shock.get("magnitude", 0.0))
                components[i]["imported_input_cost"] += input_cost
                sector_components[i][s]["imported_input_cost"] = input_cost
            # Subsidy output boost (Phase 2): extra output value in the
            # producer term; the reserve debit is a transfer, not welfare.
            boost = float((subsidies or {}).get(i, {}).get(s, 0.0))
            if boost:
                gain = boost * domestic_output(cfg, i, s)
                components[i]["producer_gain"] += gain
                sector_components[i][s]["producer_gain"] += gain
            # Diversion of displaced demand (5.4; capacity variant 5.15).
            cap_cfg = _capacity_cfg(cfg)
            for j, flow, t, _multiplier, displaced, banned, _restrict in cells:
                if displaced <= 0 or (t <= 0 and banned <= 0):
                    continue
                if cap_cfg is None:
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
                    continue
                # Capacity path: domestic attempt capped, foreign
                # recipients water-filled against headroom, leftover
                # transshipped or unmet (Mechanics 5.15).
                headroom = cap_cfg["headroom"]
                domestic_attempt = diversion * displaced
                domestic_cap = headroom * domestic_output(cfg, i, s)
                domestic_qty = min(domestic_attempt, domestic_cap)
                components[i]["domestic_diverted_volume"] += domestic_qty
                gain = 0.5 * phi * t * domestic_qty
                components[i]["producer_gain"] += gain
                sector_components[i][s]["producer_gain"] += gain
                pool = displaced - domestic_qty
                weights = {
                    k: flows[i][k][s]
                    for k in flows[i]
                    if k != j and flows[i][k][s] > 0
                }
                caps = {k: headroom * w for k, w in weights.items()}
                placed, unmet = _waterfill(pool, weights, caps)
                for k, qty in placed.items():
                    if qty <= 0:
                        continue
                    post_flows[i][k][s] += qty
                    if k in by_id:
                        recipient_gain = 0.5 * phi * t * qty
                        components[k]["diverted_producer_gain"] += recipient_gain
                        components[k]["diverted_volume"] += qty
                        sector_components[k][s]["diverted_producer_gain"] += recipient_gain
                if cap_cfg["enabled"] and unmet > 1e-12:
                    inters = {
                        k: flows[i][k][s]
                        for k in flows[i]
                        if k not in (i, j)
                        and flows[i][k][s] > 0
                        and k in flows
                        and flows[k].get(j, {}).get(s, 0.0) > 0
                    }
                    icaps = {k: headroom * w for k, w in inters.items()}
                    attempts, unmet_after = _waterfill(unmet, inters, icaps)
                    attempt_total = sum(attempts.values())
                    if attempt_total > 0:
                        seized = cap_cfg["seizure"] * attempt_total
                        delivered_total = attempt_total - seized
                        for k, attempted in attempts.items():
                            if attempted <= 0:
                                continue
                            delivered = attempted * (1.0 - cap_cfg["seizure"])
                            post_flows[i][k][s] += delivered
                            components[i]["transshipped_volume"] += delivered
                            sector_components[i][s]["transshipped_volume"] += delivered
                            if k in by_id:
                                margin = cap_cfg["premium"] * delivered
                                components[k]["diverted_producer_gain"] += margin
                                sector_components[k][s]["diverted_producer_gain"] += margin
                        components[i]["seized_volume"] += seized
                        sector_components[i][s]["seized_volume"] += seized
                        components[i]["consumer_loss"] += (
                            cap_cfg["premium"] * delivered_total
                            + phi * max(t, 0.1) * seized
                        )
                        sector_components[i][s]["consumer_loss"] += (
                            cap_cfg["premium"] * delivered_total
                            + phi * max(t, 0.1) * seized
                        )
                        unmet = unmet_after
                if unmet > 1e-12:
                    components[i]["unmet_demand"] += unmet
                    sector_components[i][s]["unmet_demand"] += unmet
                    shortage_loss = 0.5 * phi * max(t, 0.1) * unmet
                    components[i]["consumer_loss"] += shortage_loss
                    sector_components[i][s]["consumer_loss"] += shortage_loss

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
                "reputation": float((reputation or {}).get(cid, 0.0)),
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


def _terminal_status(state, cfg):
    """Free-play/scenario terminal status (Phase 6, gate D7).

    Approval at zero or three consecutive sub-threshold world-trade
    turns ends the game; an active scenario's win/lose takes precedence
    when its conditions are met.
    """
    scenario = state.get("scenario")
    if isinstance(scenario, dict) and scenario:
        src = str(REPO_ROOT / "src")
        if src not in sys.path:
            sys.path.insert(0, src)
        from tradewar.game.scenarios import check_outcome

        result = check_outcome(state, cfg, scenario)
        if result["status"] != "ongoing":
            return {
                "status": result["status"],
                "reason": "scenario",
                "checks": result,
            }
    for cid in country_ids(cfg):
        if float(state["approval"][cid]) <= 0.0:
            return {"status": "lost", "actor": cid, "reason": "approval_collapsed"}
    if int(state.get("collapse_turns", 0)) >= 3:
        return {"status": "lost", "actor": None, "reason": "world_trade_collapse"}
    return {"status": "ongoing"}


def _sync_metrics(state, cfg):
    outcomes = state["outcomes"]
    flows_post = outcomes.get("trade_flows") or {}
    metrics = {}
    for cid in country_ids(cfg):
        data = outcomes["countries"][cid]
        exports_bn = sum(
            flows_post.get(i, {}).get(cid, {}).get(s, 0.0)
            for i in country_ids(cfg)
            if i != cid
            for s in sector_ids(cfg)
        )
        imports_bn = sum(
            sum(flows_post.get(cid, {}).get(j, {}).values())
            for j in flows_post.get(cid, {})
        )
        lobby = lobbying_weights(cfg, cid)
        sector_employment = {}
        for s in sector_ids(cfg):
            sec = data["sectors"][s]
            if sec["domestic_output"] > 0:
                net = (
                    sec["producer_gain"] + sec["diverted_producer_gain"]
                    - sec["export_producer_loss"] - sec["imported_input_cost"]
                )
                sector_employment[s] = round(lobby[s] * net / sec["domestic_output"], 6)
            else:
                sector_employment[s] = 0.0
        metrics[cid] = {
            "gdp_index": round(100.0 + data["welfare_pct_gdp"], 4),
            "approval": round(float(state["approval"][cid]), 4),
            "tariff_revenue": round(data["tariff_revenue"], 4),
            "revenue_bn_mock": round(data["tariff_revenue"], 4),
            "welfare_pct_gdp": round(data["welfare_pct_gdp"], 4),
            "reserves": round(float(state["reserves"][cid]), 4),
            "employment_signal": round(data["employment_signal"], 6),
            "price_pain_fraction": round(data["price_pain_fraction"], 6),
            "diverted_volume": round(data["diverted_volume"], 4),
            "export_restricted_volume": round(data.get("export_restricted_volume", 0.0), 4),
            "unmet_demand": round(data.get("unmet_demand", 0.0), 4),
            "transshipped_volume": round(data.get("transshipped_volume", 0.0), 4),
            "seized_volume": round(data.get("seized_volume", 0.0), 4),
            "trade_balance_bn": round(exports_bn - imports_bn, 4),
            "sector_employment": sector_employment,
        }
    state["metrics"] = metrics
    state["world_trade_index"] = outcomes["world_trade_index"]
    state["terminal"] = _terminal_status(state, cfg)
    # Pairwise baseline flows (bn USD) for the presentation layer: the
    # decision panel shows the selected partner/sector cell from this.
    state["baseline_flows"] = baseline_flows(cfg)
    return state


def _subsidy_boosts(state):
    boosts = {}
    for actor, sectors in (state.get("subsidies") or {}).items():
        boosts[actor] = {
            s: float(entry.get("boost", 0.0)) for s, entry in sectors.items()
        }
    return boosts


def _effective_tariffs(state, cfg):
    """Base tariffs overlaid with active remedy duties (Mechanics 5.14)."""
    tariffs = state["tariffs"]
    remedies = state.get("remedies") or {}
    if not remedies:
        return tariffs
    effective = copy.deepcopy(tariffs)
    for actor, by_partner in remedies.items():
        for partner, by_sector in (by_partner or {}).items():
            for sector, entry in (by_sector or {}).items():
                if int(entry.get("remaining", 0)) > 0:
                    effective[actor][partner][sector] = _clamp_level(
                        float(entry["level"]), cfg, actor, partner, sector,
                        state.get("membership"),
                    )
    return effective


def _outcome_kwargs(state, cfg):
    kwargs = {
        "shock": state.get("shock"),
        "subsidies": _subsidy_boosts(state),
        "reputation": state.get("reputation_current") or {},
        "export_restrictions": state.get("export_restrictions") or {},
        "membership": state.get("membership") or {},
    }
    if cfg.get("persistent_flows"):
        kwargs["flows_override"] = state.get("flow_baseline")
    return kwargs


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
    # Schema v3 state defaults (membership must exist before clamping).
    membership = state.get("membership") if isinstance(state.get("membership"), dict) else {}
    state["membership"] = {cid: membership.get(cid) for cid in ids}
    if not isinstance(state.get("bloc_since"), dict):
        state["bloc_since"] = {}
    if not isinstance(state.get("bloc_cooldown_until"), dict):
        state["bloc_cooldown_until"] = {}
    if not isinstance(state.get("export_restrictions"), dict):
        state["export_restrictions"] = {}
    if not isinstance(state.get("remedies"), dict):
        state["remedies"] = {}
    if not isinstance(state.get("dispute_filings"), list):
        state["dispute_filings"] = []
    if not isinstance(state.get("incoming_raises"), dict):
        state["incoming_raises"] = {}
    tariffs = _empty_tariffs(cfg)
    old_tariffs = state.get("tariffs", {})
    for i in ids:
        for j in ids:
            for s in sectors:
                tariffs[i][j][s] = _clamp_level(
                    old_tariffs.get(i, {}).get(j, {}).get(s, 0.0), cfg, i, j, s,
                    state["membership"],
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
    # Schema v2 state (deals/subsidies/disputes/shocks/history).
    if not isinstance(state.get("deals"), list):
        state["deals"] = []
    if not isinstance(state.get("proposals"), list):
        state["proposals"] = []
    if not isinstance(state.get("credibility"), dict):
        state["credibility"] = {}
    if not isinstance(state.get("dispute_pressure"), dict):
        state["dispute_pressure"] = {
            cid: {s: 0.0 for s in sectors} for cid in ids
        }
    if not isinstance(state.get("subsidies"), dict):
        state["subsidies"] = {}
    if not isinstance(state.get("pending_actions"), list):
        state["pending_actions"] = []
    if not isinstance(state.get("metrics_history"), list):
        state["metrics_history"] = []
    if not isinstance(state.get("last_direction"), dict):
        state["last_direction"] = {}
    state.setdefault("shock", None)
    state.setdefault("shock_cooldown", 0)
    state.setdefault("collapse_turns", 0)
    # KNOWN-9 removal (round 3): preserve a persisted reputation_current
    # so load recomputes the same last-turn reputation reward instead of
    # zeroing it until the next end_turn.
    if not isinstance(state.get("reputation_current"), dict):
        state["reputation_current"] = {}
    if not isinstance(state.get("flow_baseline"), dict) or not state["flow_baseline"]:
        state["flow_baseline"] = baseline_flows(cfg)
    state["outcomes"] = compute_outcomes(_effective_tariffs(state, cfg), cfg, **_outcome_kwargs(state, cfg))
    return _sync_metrics(state, cfg)


def initial_state(cfg):
    state = {
        "turn": 1,
        "tariffs": initial_tariffs(cfg),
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


def _bundle_cell_count(state, actor):
    """Bundle cells beyond the first per retaliate bundle (Mechanics 5.14).

    A bundle consumes ONE action slot regardless of how many cells it
    queues, so slot accounting subtracts (cells - 1) per bundle from the
    pending cell count. Cleared when pending cells are applied in end_turn.
    """
    return int((state.get("bundle_cell_counts") or {}).get(actor, 0))


def _queue_level(state, actor, partner, sector, level, cfg, enforce_budget=True):
    """Queue an absolute level, charging the net cost of this pending cell.

    Revising an already-pending cell replaces its previous charge: the
    affordability check uses (new cell cost - old cell cost), so lowering
    a pending level refunds capital instead of charging again.
    Retaliate expansion passes enforce_budget=False (one slot total for
    the bundle, capital still charged per cell; Mechanics 5.14).
    """
    level = _clamp_level(level, cfg, actor, partner, sector, state.get("membership"))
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
    count = sum(len(cell) for cell in pending_actor.values()) - _bundle_cell_count(state, actor)
    if enforce_budget and is_new_cell and count >= int(cfg["action_budget"]):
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


def _restriction(state, exporter, importer, sector):
    return float(
        ((state.get("export_restrictions") or {}).get(exporter, {}).get(importer, {}) or {}).get(sector, 0.0) or 0.0
    )


def _remedy_unlocked(state, cfg, actor, partner, sector):
    """Mechanics 5.14: aged dispute + residual pressure on the partner."""
    mech = _mech_cfg(cfg)
    turn = int(state["turn"])
    pressure = float(
        ((state.get("dispute_pressure") or {}).get(partner, {}) or {}).get(sector, 0.0)
    )
    if pressure < mech["remedy_threshold"] - 1e-12:
        return False
    for filing in state.get("dispute_filings", []):
        if (
            filing.get("actor") == actor
            and filing.get("partner") == partner
            and filing.get("sector") == sector
            and turn - int(filing.get("turn", 0)) >= mech["remedy_delay"]
        ):
            return True
    return False


def build_mask(state, cfg, actor):
    """Engine-produced legality mask for one actor (Mechanics 5.1, agent.md 7.3)."""
    if actor not in country_ids(cfg):
        raise ValueError(f"unknown actor: {actor}")
    costs = cfg["political_capital"]["costs"]
    mech = _mech_cfg(cfg)
    available = _available_capital(state, actor)
    raise_mask = {}
    cut_mask = {}
    propose_mask = {}
    accept_mask = {}
    exemption_mask = {}
    dispute_mask = {}
    export_impose_mask = {}
    export_lift_mask = {}
    remedy_mask = {}
    membership = state.get("membership") or {}
    active_deal_cells = {
        (d["proposer"], d["partner"], d["sector"]) for d in state.get("deals", [])
    }
    proposal_cells = {
        (p["proposer"], p["partner"], p["sector"]) for p in state.get("proposals", [])
    }
    for partner in country_ids(cfg):
        if partner == actor:
            continue
        raise_mask[partner] = {}
        cut_mask[partner] = {}
        propose_mask[partner] = {}
        accept_mask[partner] = {}
        exemption_mask[partner] = {}
        dispute_mask[partner] = {}
        export_impose_mask[partner] = {}
        export_lift_mask[partner] = {}
        remedy_mask[partner] = {}
        for sector in sector_ids(cfg):
            base = _base_level(state, actor, partner, sector)
            floor = _cell_floor(cfg, actor, partner, sector)
            ceiling = _cell_ceiling(cfg, actor, partner, sector, membership)
            raise_mask[partner][sector] = {
                tier: base < ceiling - 1e-12 and float(costs[tier]) <= available + 1e-12
                for tier in ("low", "medium", "high")
            }
            cut_mask[partner][sector] = {
                tier: base > floor + 1e-12 and float(costs[tier]) <= available + 1e-12
                for tier in ("low", "medium", "high")
            }
            deal_busy = (
                (actor, partner, sector) in active_deal_cells
                or (partner, actor, sector) in active_deal_cells
                or (actor, partner, sector) in proposal_cells
                or (partner, actor, sector) in proposal_cells
            )
            propose_mask[partner][sector] = {
                tier: available + 1e-12 >= mech["deal_propose_cost"] and not deal_busy
                for tier in ("low", "medium", "high")
            }
            accept_mask[partner][sector] = {
                tier: (partner, actor, sector) in proposal_cells
                for tier in ("low", "medium", "high")
            }
            exemption_mask[partner][sector] = {
                tier: base > floor + 1e-12
                and float(costs["medium"]) <= available + 1e-12
                for tier in ("low", "medium", "high")
            }
            dispute_mask[partner][sector] = {
                tier: mech["dispute_cost"] <= available + 1e-12
                for tier in ("low", "medium", "high")
            }
            current_restrict = _restriction(state, actor, partner, sector)
            export_impose_mask[partner][sector] = {
                tier: current_restrict < 1.0 - 1e-9
                and float(costs[tier]) <= available + 1e-12
                for tier in ("low", "medium", "high")
            }
            export_lift_mask[partner][sector] = {
                tier: current_restrict > 1e-9
                and float(costs[tier]) <= available + 1e-12
                for tier in ("low", "medium", "high")
            }
            remedy_open = _remedy_unlocked(state, cfg, actor, partner, sector)
            remedy_mask[partner][sector] = {
                tier: remedy_open
                and base < ceiling - 1e-12
                and float(costs[tier]) * mech["remedy_cost_factor"] <= available + 1e-12
                for tier in ("low", "medium", "high")
            }
    gdp = float(_by_id(cfg)[actor]["gdp"])
    subsidize_mask = {}
    for sector in sector_ids(cfg):
        active = sector in (state.get("subsidies") or {}).get(actor, {})
        subsidize_mask[sector] = {
            tier: not active
            and mech["subsidy_cost"][tier] <= available + 1e-12
            and float(state["reserves"][actor]) + 1e-12 >= mech["subsidy_debit"][tier] * gdp
            for tier in ("low", "medium", "high")
        }
    # M9 masks: blocs, retaliate bundles (Mechanics 5.12/5.14).
    turn_now = int(state["turn"])
    own_bloc = membership.get(actor)
    cooldown_until = int((state.get("bloc_cooldown_until") or {}).get(actor, 0))
    join_mask = {}
    for bloc in _blocs(cfg):
        join_mask[bloc["id"]] = bool(
            own_bloc != bloc["id"]
            and own_bloc is None
            and actor in (bloc.get("eligible") or [])
            and turn_now > cooldown_until
            and mech["bloc_join_cost"] <= available + 1e-12
        )
    leave_mask = bool(
        own_bloc is not None and mech["bloc_leave_cost"] <= available + 1e-12
    )
    retaliate_mask = {}
    incoming_all = state.get("incoming_raises") or {}
    for partner in country_ids(cfg):
        if partner == actor:
            continue
        incoming = (incoming_all.get(partner, {}) or {}).get(actor, {}) or {}
        # Retaliate legality mirrors the JAX env mask: at least the low
        # tier cost must be affordable, and a sector can only queue when
        # its base level is below the cell ceiling (Mechanics 5.1/5.14).
        ret_affordable = available + 1e-12 >= float(costs["low"])
        below_ceiling = {
            s: _base_level(state, actor, partner, s)
            < _cell_ceiling(cfg, actor, partner, s, membership) - 1e-12
            for s in sector_ids(cfg)
        }
        retaliate_mask[partner] = {
            "mirror": bool(ret_affordable and any(
                s in incoming and below_ceiling[s] for s in sector_ids(cfg))),
            "broad": bool(ret_affordable and incoming and any(below_ceiling.values())),
            "sector_matched": {
                s: bool(ret_affordable and s in incoming and below_ceiling[s])
                for s in sector_ids(cfg)
            },
        }
    pending_count = sum(
        len(cell) for cell in state["pending"].get(actor, {}).values()
    )
    pending_actions = sum(
        1 for a in state.get("pending_actions", []) if a.get("actor") == actor
    )
    slots_used = pending_count + pending_actions - _bundle_cell_count(state, actor)
    return {
        "schema_version": SCHEMA_VERSION,
        "actor": actor,
        "raise": raise_mask,
        "cut": cut_mask,
        "propose_deal": propose_mask,
        "accept_deal": accept_mask,
        "exemption": exemption_mask,
        "dispute": dispute_mask,
        "subsidize": subsidize_mask,
        "join_bloc": join_mask,
        "leave_bloc": leave_mask,
        "export_impose": export_impose_mask,
        "export_lift": export_lift_mask,
        "retaliate": retaliate_mask,
        "remedy": remedy_mask,
        "do_nothing": True,
        "action_budget_remaining": max(0, int(cfg["action_budget"]) - slots_used),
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
        "deals": [
            copy.deepcopy(d)
            for d in state.get("deals", [])
            if d.get("proposer") == actor or d.get("partner") == actor
        ],
        "incoming_proposals": [
            copy.deepcopy(p)
            for p in state.get("proposals", [])
            if p.get("partner") == actor
        ],
        "credibility": {
            partner: _credibility(state, cfg, actor, partner)
            for partner in ids
            if partner != actor
        },
        "dispute_pressure": dict(state.get("dispute_pressure", {}).get(actor, {})),
        "subsidies": copy.deepcopy((state.get("subsidies") or {}).get(actor, {})),
        "membership": copy.deepcopy(state.get("membership") or {}),
        "own_bloc": (state.get("membership") or {}).get(actor),
        "export_restrictions": copy.deepcopy(state.get("export_restrictions") or {}),
        "export_restrictions_imposed": copy.deepcopy(
            (state.get("export_restrictions") or {}).get(actor, {})
        ),
        "export_restrictions_received": {
            partner: copy.deepcopy((state.get("export_restrictions") or {}).get(partner, {}).get(actor, {}))
            for partner in ids if partner != actor
        },
        "incoming_raises_last_turn": copy.deepcopy(
            {p: ((state.get("incoming_raises") or {}).get(p, {}) or {}).get(actor, {})
             for p in ids if p != actor}
        ),
        "remedies": copy.deepcopy((state.get("remedies") or {}).get(actor, {})),
        "global": {
            "world_trade_index": state["outcomes"]["world_trade_index"],
            "baseline_world_trade_volume": state["outcomes"]["baseline_world_trade_volume"],
            "tariff_ceiling": cfg["tariff_ceiling"],
            "tier_steps": dict(cfg["tier_steps"]),
            "action_budget": cfg["action_budget"],
            "active_shock": copy.deepcopy(state.get("shock")),
            "terminal": copy.deepcopy(state.get("terminal") or {"status": "ongoing"}),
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
    return partner, sector, _clamp_level(level, cfg, actor, partner, sector, state.get("membership"))


def _charge_capital(state, actor, amount):
    """Deduct a non-pending-cell capital cost immediately (v2 actions)."""
    state["political_capital"][actor] = float(state["political_capital"][actor]) - float(amount)


def _note(state, text):
    state.setdefault("_turn_notes", []).append(text)


def _apply_special(state, cfg, actor, action, slots_used):
    """Apply one v2 non-tariff action. Returns True when it consumed a slot."""
    mech = _mech_cfg(cfg)
    kind = action.get("type")
    sector = action.get("sector")
    ids = country_ids(cfg)
    # M9 bloc actions carry no sector (join partner = bloc id).
    if kind == "join_bloc":
        bloc_id = action.get("partner")
        bloc = _bloc_by_id(cfg, bloc_id)
        membership = state.setdefault("membership", {})
        if bloc is None or membership.get(actor) is not None:
            return False
        if actor not in (bloc.get("eligible") or []):
            return False
        if int(state["turn"]) <= int((state.get("bloc_cooldown_until") or {}).get(actor, 0)):
            return False
        if mech["bloc_join_cost"] > _available_capital(state, actor) + 1e-12:
            return False
        _charge_capital(state, actor, mech["bloc_join_cost"])
        membership[actor] = bloc_id
        state.setdefault("bloc_since", {})[actor] = int(state["turn"])
        _note(state, f"{actor} joined the {bloc_id} bloc.")
        return True
    if kind == "leave_bloc":
        membership = state.setdefault("membership", {})
        if membership.get(actor) is None:
            return False
        if mech["bloc_leave_cost"] > _available_capital(state, actor) + 1e-12:
            return False
        _charge_capital(state, actor, mech["bloc_leave_cost"])
        left = membership[actor]
        membership[actor] = None
        state.setdefault("bloc_cooldown_until", {})[actor] = (
            int(state["turn"]) + mech["bloc_cooldown"]
        )
        _note(state, f"{actor} left the {left} bloc.")
        return True
    if sector not in sector_ids(cfg):
        return False
    if kind == "subsidize":
        tier = action.get("tier", "medium")
        if tier not in mech["subsidy_cost"]:
            return False
        if sector in (state.get("subsidies") or {}).get(actor, {}):
            return False
        cost = mech["subsidy_cost"][tier]
        debit = mech["subsidy_debit"][tier] * float(_by_id(cfg)[actor]["gdp"])
        if cost > _available_capital(state, actor) + 1e-12:
            return False
        if float(state["reserves"][actor]) + 1e-12 < debit:
            return False
        _charge_capital(state, actor, cost)
        state["reserves"][actor] = float(state["reserves"][actor]) - debit
        state.setdefault("subsidies", {}).setdefault(actor, {})[sector] = {
            "tier": tier,
            "boost": mech["subsidy_boost"][tier],
            "remaining": mech["subsidy_duration"],
        }
        _note(state, f"{actor} subsidized {sector} ({tier}) for {mech['subsidy_duration']} turns.")
        return True
    partner = action.get("partner")
    if partner not in ids or partner == actor:
        return False
    if kind in ("impose_export_control", "lift_export_control"):
        tier = action.get("tier", "medium")
        if tier not in mech["export_steps"]:
            return False
        cost = float(costs.get(tier, 10.0)) if (costs := cfg["political_capital"]["costs"]) else 10.0
        if cost > _available_capital(state, actor) + 1e-12:
            return False
        current = _restriction(state, actor, partner, sector)
        step = mech["export_steps"][tier]
        new_value = current + step if kind == "impose_export_control" else current - step
        new_value = min(1.0, max(0.0, new_value))
        if abs(new_value - current) <= 1e-12:
            return False
        _charge_capital(state, actor, cost)
        cell = (
            state.setdefault("export_restrictions", {})
            .setdefault(actor, {})
            .setdefault(partner, {})
        )
        cell[sector] = new_value
        verb = "imposed export controls" if kind == "impose_export_control" else "lifted export controls"
        _note(state, f"{actor} {verb} on {partner} ({sector}): {new_value:.0%} restricted.")
        return True
    if kind == "apply_remedy":
        tier = action.get("tier", "medium")
        if tier not in cfg["tier_steps"]:
            return False
        if not _remedy_unlocked(state, cfg, actor, partner, sector):
            return False
        cost = float(cfg["political_capital"]["costs"][tier]) * mech["remedy_cost_factor"]
        if cost > _available_capital(state, actor) + 1e-12:
            return False
        base = _base_level(state, actor, partner, sector)
        level = _clamp_level(
            base + float(cfg["tier_steps"][tier]), cfg, actor, partner, sector,
            state.get("membership"),
        )
        if level <= base + 1e-12:
            return False
        _charge_capital(state, actor, cost)
        state.setdefault("remedies", {}).setdefault(actor, {}).setdefault(partner, {})[sector] = {
            "level": level,
            "remaining": mech["remedy_duration"],
        }
        _note(state, f"{actor} imposed a provisional remedy duty on {partner} ({sector}).")
        return True
    if kind == "propose_deal":
        if mech["deal_propose_cost"] > _available_capital(state, actor) + 1e-12:
            return False
        deals = state.setdefault("deals", [])
        proposals = state.setdefault("proposals", [])
        busy = any(
            {d["proposer"], d["partner"]} == {actor, partner} and d["sector"] == sector
            for d in deals + proposals
        )
        if busy:
            return False
        _charge_capital(state, actor, mech["deal_propose_cost"])
        proposals.append({
            "proposer": actor,
            "partner": partner,
            "sector": sector,
            "turn": int(state["turn"]),
            "expires_turn": int(state["turn"]) + 2,
        })
        _note(state, f"{actor} proposed a deal to {partner} on {sector}.")
        return True
    if kind == "accept_deal":
        proposals = state.setdefault("proposals", [])
        match = None
        for idx, prop in enumerate(proposals):
            if (
                prop.get("proposer") == partner
                and prop.get("partner") == actor
                and prop.get("sector") == sector
                and int(state["turn"]) <= int(prop.get("expires_turn", 0))
            ):
                match = idx
                break
        if match is None:
            return False
        proposals.pop(match)
        step = float(cfg["tier_steps"]["medium"])
        agreed = {}
        for importer, exporter in ((partner, actor), (actor, partner)):
            base = _base_level(state, importer, exporter, sector)
            level = _clamp_level(base - step, cfg, importer, exporter, sector, state.get("membership"))
            state["tariffs"][importer][exporter][sector] = level
            agreed[(importer, exporter)] = level
            pending_side = state.get("pending", {}).get(importer, {})
            if exporter in pending_side and sector in pending_side[exporter]:
                del pending_side[exporter][sector]
                _recompute_pending_costs(state, importer, cfg)
        state.setdefault("deals", []).append({
            "proposer": partner,
            "partner": actor,
            "sector": sector,
            "proposer_level": agreed[(partner, actor)],
            "partner_level": agreed[(actor, partner)],
            "expires_turn": int(state["turn"]) + mech["deal_duration"],
        })
        _note(state, f"{partner} and {actor} concluded a deal on {sector}.")
        return True
    if kind == "file_dispute":
        if mech["dispute_cost"] > _available_capital(state, actor) + 1e-12:
            return False
        _charge_capital(state, actor, mech["dispute_cost"])
        pressure = state.setdefault("dispute_pressure", {})
        target = pressure.setdefault(partner, {s: 0.0 for s in sector_ids(cfg)})
        target[sector] = float(target.get(sector, 0.0)) + mech["dispute_pressure"]
        state.setdefault("dispute_filings", []).append({
            "actor": actor, "partner": partner, "sector": sector,
            "turn": int(state["turn"]),
        })
        _note(state, f"{actor} filed a trade dispute against {partner} ({sector}).")
        return True
    return False


def _apply_retaliate(state, cfg, actor, action, slots_used, budget, seen):
    """Expand a retaliate bundle into pending raises (Mechanics 5.14).

    One action slot total; capital is charged per targeted cell by
    `_queue_level`. Returns True when at least one cell was queued.
    """
    if slots_used >= budget:
        return False
    partner = action.get("partner")
    if partner == actor or partner not in country_ids(cfg):
        return False
    incoming = ((state.get("incoming_raises") or {}).get(partner, {}) or {}).get(actor, {}) or {}
    if not incoming:
        return False
    mode = action.get("sector")
    tier = action.get("tier", "medium")
    if tier not in cfg["tier_steps"]:
        return False
    if mode == "mirror":
        cells = [(s, float(incoming[s])) for s in sector_ids(cfg) if s in incoming]
    elif mode == "broad":
        cells = [(s, float(cfg["tier_steps"][tier])) for s in sector_ids(cfg)]
    elif mode in sector_ids(cfg):
        if mode not in incoming:
            return False
        cells = [(mode, float(cfg["tier_steps"][tier]))]
    else:
        return False
    accepted = 0
    for sector, step in cells:
        if (partner, sector) in seen:
            continue
        base = _base_level(state, actor, partner, sector)
        level = _clamp_level(
            base + step, cfg, actor, partner, sector, state.get("membership")
        )
        if level <= base + 1e-12:
            continue
        seen.add((partner, sector))
        try:
            _queue_level(state, actor, partner, sector, level, cfg, enforce_budget=False)
        except ValueError:
            continue
        accepted += 1
    if accepted:
        counts = state.setdefault("bundle_cell_counts", {})
        counts[actor] = int(counts.get(actor, 0)) + accepted - 1
        _note(state, f"{actor} retaliated against {partner} across {accepted} sector(s).")
    return accepted > 0


def apply_actions(state, actions_by_actor, cfg):
    """Constraint filter (last batched pass): queue only legal agent actions.

    Actions violating the mask/budget/capital rules are skipped here; agents
    are expected to respect the mask, so a skip indicates a contract failure
    that the contract tests catch on the agent side. Schema v2 kinds
    (propose/accept deal, exemption, dispute, subsidy) apply immediately
    except exemptions, which queue like tariff cuts.
    """
    mech = _mech_cfg(cfg)
    costs = cfg["political_capital"]["costs"]
    budget = int(cfg["action_budget"])
    for actor in country_ids(cfg):
        actions = actions_by_actor.get(actor, [])
        seen = set()
        slots_used = sum(
            len(cell) for cell in state.get("pending", {}).get(actor, {}).values()
        ) - _bundle_cell_count(state, actor)
        for action in actions:
            if not isinstance(action, dict):
                continue
            kind = action.get("type")
            if kind == "retaliate":
                try:
                    if _apply_retaliate(state, cfg, actor, action, slots_used, budget, seen):
                        slots_used += 1
                except (ValueError, KeyError, TypeError):
                    continue
                continue
            if kind in ("propose_deal", "accept_deal", "file_dispute", "subsidize",
                        "join_bloc", "leave_bloc", "impose_export_control",
                        "lift_export_control", "apply_remedy"):
                if slots_used >= budget:
                    continue
                try:
                    if _apply_special(state, cfg, actor, action, slots_used):
                        slots_used += 1
                except (ValueError, KeyError, TypeError):
                    continue
                continue
            try:
                if kind == "grant_exemption":
                    partner = action["partner"]
                    sector = action["sector"]
                    if partner == actor or partner not in country_ids(cfg):
                        raise ValueError("invalid partner")
                    if sector not in sector_ids(cfg):
                        raise ValueError("invalid sector")
                    if (partner, sector) in seen:
                        continue
                    seen.add((partner, sector))
                    base = _base_level(state, actor, partner, sector)
                    level = _clamp_level(
                        base - float(cfg["tier_steps"]["medium"]), cfg, actor, partner, sector,
                        state.get("membership"),
                    )
                    decoded = (partner, sector, level)
                else:
                    decoded = _decode_action(state, cfg, actor, action)
            except (ValueError, KeyError, TypeError):
                continue
            if decoded is None:
                continue
            partner, sector, level = decoded
            if kind != "grant_exemption":
                if (partner, sector) in seen:
                    continue
                seen.add((partner, sector))
            base = _base_level(state, actor, partner, sector)
            if level == base:
                continue
            tier = _tier_for_delta(abs(level - base), cfg)
            charge = mech["exemption_cost"] if kind == "grant_exemption" else float(costs[tier])
            if charge > _available_capital(state, actor) + 1e-12:
                continue
            pending_actor = state.get("pending", {}).get(actor, {})
            is_new_cell = sector not in pending_actor.get(partner, {})
            if is_new_cell and slots_used >= budget:
                continue
            try:
                before = _available_capital(state, actor)
                _queue_level(state, actor, partner, sector, level, cfg)
            except ValueError:
                continue
            if is_new_cell:
                slots_used += 1
            if kind == "grant_exemption":
                # _queue_level charged the tier cost; align to exemption cost.
                spent_now = before - _available_capital(state, actor)
                delta = charge - spent_now
                if abs(delta) > 1e-12:
                    _charge_capital(state, actor, delta)
    return state


def _default_agent_actions(state, cfg, exclude, opponent_core=None,
                           learned_checkpoint=None, difficulty=None,
                           personality_overrides=None):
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
    # Sandbox levers (Phase 6): per-actor personality field overrides.
    for actor, fields in (personality_overrides or {}).items():
        if actor in composition and isinstance(fields, dict):
            composition[actor].setdefault("personality", {}).update(fields)
    rngs = {
        cid: random.Random(
            int(cfg.get("seed", 0)) + int(state["turn"]) * 10007 + zlib.crc32(cid.encode())
        )
        for cid in country_ids(cfg)
    }
    actors = [cid for cid in country_ids(cfg) if cid != exclude]
    contexts = build_contexts(state, cfg, composition, actors=actors)
    return collect_actions(contexts, composition, rngs)


def _advance_deals(state, cfg, events, broken_events):
    """Deal expiry/breach handling, credibility drift, proposal lapse."""
    mech = _mech_cfg(cfg)
    turn = int(state["turn"])
    broken_pairs = set()
    kept_pairs = set()
    remaining = []
    for deal in state.get("deals", []):
        pair = _pair_key(deal["proposer"], deal["partner"])
        if turn > int(deal["expires_turn"]):
            kept_pairs.add(pair)
            events.append(
                f"Deal between {deal['proposer']} and {deal['partner']} on "
                f"{deal['sector']} expired intact."
            )
            continue
        broken_by = []
        if float(state["tariffs"][deal["proposer"]][deal["partner"]][deal["sector"]]) > float(deal["proposer_level"]) + 1e-9:
            broken_by.append(deal["proposer"])
        if float(state["tariffs"][deal["partner"]][deal["proposer"]][deal["sector"]]) > float(deal["partner_level"]) + 1e-9:
            broken_by.append(deal["partner"])
        if broken_by:
            broken_pairs.add(pair)
            for actor in broken_by:
                broken_events[actor] = broken_events.get(actor, 0) + 1
                events.append(f"{actor} broke the deal with their partner on {deal['sector']}.")
        else:
            remaining.append(deal)
    state["deals"] = remaining
    cred = state.setdefault("credibility", {})
    for entry in list(state.get("proposals", [])):
        _credibility(state, cfg, entry["proposer"], entry["partner"])
    for pair in broken_pairs:
        cred[pair] = max(0.0, float(cred.get(pair, mech["credibility_start"])) - mech["credibility_broken"])
    for pair in kept_pairs - broken_pairs:
        cred[pair] = min(1.0, float(cred.get(pair, mech["credibility_start"])) + mech["credibility_kept"])
    for pair in list(cred):
        start = mech["credibility_start"]
        cred[pair] = float(cred[pair]) + mech["credibility_drift"] * (start - float(cred[pair]))
    state["proposals"] = [
        p for p in state.get("proposals", []) if turn <= int(p.get("expires_turn", 0))
    ]


def _advance_shock(state, cfg):
    """Return the shock active for this turn, drawing a new one if due."""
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
    kinds = list(mech["shock_specs"].keys())
    kind = rng.choice(kinds)
    spec = mech["shock_specs"][kind] or {}
    actor = rng.choice(country_ids(cfg)) if kind == "currency_swing" else None
    shock = {
        "kind": kind,
        "actor": actor,
        "magnitude": float(spec.get("magnitude", 0.1)),
        "remaining": int(spec.get("duration_turns", 2)),
        "started_turn": turn,
    }
    state["shock"] = shock
    return shock


def end_turn(state, payload, cfg, agent_actions=None):
    """Apply queued/agent actions simultaneously, then update stateful meters."""
    payload = payload or {}
    events = []
    if "deals" not in state:
        state = _normalize_state(state, cfg)
    if _terminal_status(state, cfg)["status"] != "ongoing":
        term = state.get("terminal") or {}
        state["events"] = [f"Game over ({term.get('reason', 'finished')}). Start a new game to keep playing."]
        return _sync_metrics(state, cfg)
    # Human v2 actions queued through the bridge ride the same pass.
    human_actions = {}
    for entry in state.pop("pending_actions", []) or []:
        human_actions.setdefault(entry.get("actor"), []).append(
            {k: v for k, v in entry.items() if k != "actor"}
        )
    if agent_actions is not None:
        merged = {
            a: list(agent_actions.get(a, [])) + human_actions.get(a, [])
            for a in country_ids(cfg)
        }
        apply_actions(state, merged, cfg)
    elif payload.get("actor") is not None or payload.get("spectator"):
        ai_actions = _default_agent_actions(
            state, cfg, exclude=payload.get("actor"),
            opponent_core=payload.get("opponent_core"),
            learned_checkpoint=payload.get("learned_checkpoint"),
            difficulty=payload.get("difficulty"),
            personality_overrides=payload.get("personality_overrides"),
        )
        merged = {
            a: list(ai_actions.get(a, [])) + human_actions.get(a, [])
            for a in country_ids(cfg)
        }
        apply_actions(state, merged, cfg)
    elif human_actions:
        apply_actions(state, human_actions, cfg)
    reputation_events = {}

    applied = []
    for actor in country_ids(cfg):
        for partner in country_ids(cfg):
            for sector in sector_ids(cfg):
                level = state["pending"].get(actor, {}).get(partner, {}).get(sector)
                if level is None:
                    continue
                old = float(state["tariffs"][actor][partner][sector])
                level = _clamp_level(level, cfg, actor, partner, sector, state.get("membership"))
                if level != old:
                    direction = 1 if level > old else -1
                    dir_key = f"{actor}|{partner}|{sector}"
                    last_dir = state.setdefault("last_direction", {})
                    prev = last_dir.get(dir_key)
                    if prev and int(prev[0]) == -direction and int(state["turn"]) - int(prev[1]) <= 2:
                        reputation_events[actor] = reputation_events.get(actor, 0) + 1
                    last_dir[dir_key] = [direction, int(state["turn"])]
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
    state["bundle_cell_counts"] = {}
    pending_costs = state.get("pending_costs", {})
    state["pending_costs"] = {}
    state["action_log"] = list(state.get("action_log", [])) + applied
    # Retaliate source data (Mechanics 5.14): only this turn's raises.
    incoming_raises = {}
    for entry in applied:
        if entry["type"] == "raise_tariff":
            step = float(entry["level"]) - float(entry["previous"])
            if step > 0:
                incoming_raises.setdefault(entry["actor"], {}).setdefault(
                    entry["partner"], {}
                )[entry["sector"]] = step
    state["incoming_raises"] = incoming_raises

    capital_cfg = cfg["political_capital"]
    for cid in country_ids(cfg):
        spent = float(pending_costs.get(cid, 0.0))
        updated = float(state["political_capital"][cid]) - spent + float(capital_cfg["regen_per_turn"])
        state["political_capital"][cid] = max(0.0, min(float(capital_cfg["cap"]), updated))

    events.extend(state.pop("_turn_notes", []))
    broken_events = {}
    _advance_deals(state, cfg, events, broken_events)
    state["reputation_current"] = {
        cid: -0.15 * float(broken_events.get(cid, 0)) - 0.02 * float(reputation_events.get(cid, 0))
        for cid in country_ids(cfg)
    }
    _advance_shock(state, cfg)
    state["outcomes"] = compute_outcomes(_effective_tariffs(state, cfg), cfg, **_outcome_kwargs(state, cfg))
    for cid in country_ids(cfg):
        state["reserves"][cid] = float(state["reserves"][cid]) + state["outcomes"]["countries"][cid]["tariff_revenue"]
    _approval_update(state, state["outcomes"], cfg)
    # Decay disputes, count down subsidies and the active shock.
    mech = _mech_cfg(cfg)
    decay = mech["dispute_decay"]
    for target in state.get("dispute_pressure", {}):
        for sector in state["dispute_pressure"][target]:
            state["dispute_pressure"][target][sector] = float(state["dispute_pressure"][target][sector]) * decay
    for actor in list((state.get("subsidies") or {}).keys()):
        for sector in list(state["subsidies"][actor].keys()):
            entry = state["subsidies"][actor][sector]
            entry["remaining"] = int(entry.get("remaining", 0)) - 1
            if entry["remaining"] <= 0:
                del state["subsidies"][actor][sector]
        if not state["subsidies"][actor]:
            del state["subsidies"][actor]
    # Remedy duties count down like subsidies (Mechanics 5.14).
    for actor in list((state.get("remedies") or {}).keys()):
        for partner in list(state["remedies"][actor].keys()):
            for sector in list(state["remedies"][actor][partner].keys()):
                entry = state["remedies"][actor][partner][sector]
                entry["remaining"] = int(entry.get("remaining", 0)) - 1
                if entry["remaining"] <= 0:
                    del state["remedies"][actor][partner][sector]
            if not state["remedies"][actor][partner]:
                del state["remedies"][actor][partner]
        if not state["remedies"][actor]:
            del state["remedies"][actor]
    shock_now = state.get("shock")
    if shock_now:
        shock_now["remaining"] = int(shock_now.get("remaining", 0)) - 1
        if shock_now["remaining"] <= 0:
            state["shock"] = None
            state["shock_cooldown"] = mech["shock_cooldown"]
    if cfg.get("persistent_flows"):
        blend = float(cfg.get("flow_persistence", 0.5))
        new_baseline = {}
        post = state["outcomes"].get("trade_flows") or {}
        for importer, by_exporter in state["flow_baseline"].items():
            new_baseline[importer] = {}
            for exporter, by_sector in by_exporter.items():
                new_baseline[importer][exporter] = {
                    s: (1.0 - blend) * float(v) + blend * float(post.get(importer, {}).get(exporter, {}).get(s, 0.0))
                    for s, v in by_sector.items()
                }
        state["flow_baseline"] = new_baseline
    threshold = 100.0 * float(cfg["reward"]["collapse_threshold"])
    if state["outcomes"]["world_trade_index"] < threshold:
        state["collapse_turns"] = int(state.get("collapse_turns", 0)) + 1
    else:
        state["collapse_turns"] = 0
    completed_turn = int(state["turn"])
    state["events"] = events or ["No tariff changes this turn."]
    state["turn"] = int(state["turn"]) + 1
    _sync_metrics(state, cfg)
    snapshot = {
        "turn": completed_turn,
        "world_trade_index": round(float(state["outcomes"]["world_trade_index"]), 4),
        "metrics": {
            cid: {
                key: state["metrics"][cid][key]
                for key in (
                    "welfare_pct_gdp", "approval", "tariff_revenue", "reserves",
                    "employment_signal", "price_pain_fraction", "trade_balance_bn",
                )
            }
            for cid in country_ids(cfg)
        },
    }
    state["metrics_history"] = (list(state.get("metrics_history", [])) + [snapshot])[-200:]
    return state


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


def _apply_scenario_payload(cfg, payload):
    src = str(REPO_ROOT / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    from tradewar.game.scenarios import apply_scenario, load_scenario

    scenario = load_scenario(payload.get("scenario_id"))
    return apply_scenario(cfg, scenario)


def handle(state, payload, cfg):
    state = _normalize_state(state, cfg)
    kind = payload.get("type")
    actor = payload.get("actor") or cfg["countries"][0]["id"]
    if kind == "reset":
        if payload.get("scenario_id"):
            return _attach_advisor(_apply_scenario_payload(cfg, payload), cfg, actor)
        return _attach_advisor(initial_state(cfg), cfg, actor)
    if kind == "scenario":
        return _attach_advisor(_apply_scenario_payload(cfg, payload), cfg, actor)
    if kind == "get_state":
        return _attach_advisor(state, cfg, actor)
    if kind == "set_tariff":
        return _attach_advisor(apply_set_tariff(state, payload, cfg), cfg, actor)
    if kind in ("propose_deal", "accept_deal", "grant_exemption", "file_dispute", "subsidize",
                "join_bloc", "leave_bloc", "impose_export_control", "lift_export_control",
                "retaliate", "apply_remedy"):
        entry = {
            "actor": actor,
            "type": kind,
            "partner": payload.get("partner"),
            "sector": payload.get("sector"),
            "tier": payload.get("tier", "medium"),
        }
        state.setdefault("pending_actions", []).append(entry)
        state["events"] = [f"Turn {state['turn']}: {actor} queued {kind} (applies at end of turn)."]
        return _attach_advisor(state, cfg, actor)
    if kind == "end_turn":
        return _attach_advisor(end_turn(state, payload, cfg), cfg, actor or cfg["countries"][0]["id"])
    raise ValueError(f"unknown request type: {kind}")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    return _run_file_protocol(argv, handle, initial_state, load_config)


if __name__ == "__main__":
    raise SystemExit(main())
