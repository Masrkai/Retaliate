"""Templated advisor and news headlines for Currency War (Setting 2).

No LLM: every sentence is filled strictly from engine state/outcomes.
"""
from tradewar.engine import currency_multi_country as cmc


def advise(state, cfg, actor):
    ids = cmc.country_ids(cfg)
    if actor not in ids:
        raise ValueError(f"unknown actor: {actor}")
    lines = []
    fx = float(state["fx_index"][actor])
    infl = float(state["inflation"][actor])
    res = float(state["fx_reserves"][actor])
    app = float(state["approval"][actor])
    out = state["outcomes"]["countries"][actor]
    gdp = float({c["id"]: c["gdp"] for c in cfg["countries"]}[actor])

    if fx < 0.90:
        lines.append(
            f"Currency is {(1.0 - fx) * 100:.0f}% below basket (E={fx:.2f}); "
            f"exports gain edge, but inflation and debt service are climbing."
        )
    elif fx > 1.10:
        lines.append(
            f"Currency is {(fx - 1.0) * 100:.0f}% above basket (E={fx:.2f}); "
            f"imports are cheaper, but exporters face headwinds."
        )

    if infl >= 0.08:
        lines.append(
            f"Inflation is elevated at {infl * 100:.1f}%; defending the currency "
            f"or securing an accord will ease price pain."
        )

    if res / max(gdp, 1.0) < 0.03:
        lines.append(
            f"FX reserves are tight ({res:.0f} bn); further sell-interventions "
            f"risk hitting the zero floor."
        )

    if float(out["debt_service_cost"]) > 0.005 * gdp:
        lines.append(
            f"Foreign-currency debt service costs {float(out['debt_service_cost']):.0f} bn "
            f"this turn due to depreciation."
        )

    if app < 35.0:
        lines.append(
            f"Approval is low ({app:.0f}); avoid aggressive devaluation until "
            f"inflation cools."
        )

    weakest = min(((k, float(v)) for k, v in state["fx_index"].items() if k != actor), key=lambda kv: kv[1], default=(None, 1.0))
    if weakest[0] and weakest[1] < 0.92:
        lines.append(
            f"Sharpest rival depreciation: {weakest[0]} at E={weakest[1]:.2f}."
        )

    for prop in state.get("proposals", []):
        if prop.get("partner") == actor:
            lines.append(
                f"Accord proposal from {prop['proposer']}: accept to freeze both "
                f"currencies inside a narrow band."
            )
            break

    shock = state.get("shock")
    if shock:
        target = f" affecting {shock['actor']}" if shock.get("actor") else ""
        lines.append(
            f"Active shock: {shock['kind']}{target} ({int(shock.get('remaining', 0))} turns left)."
        )

    if not lines:
        lines.append("FX markets are calm near the basket baseline (E=1.00).")
    return lines


def news_headlines(state, _cfg, limit=5):
    headlines = []
    for entry in list(state.get("action_log", []))[-limit:]:
        headlines.append(
            f"{entry['actor']} {entry['type']} (FX {entry['previous_fx']:.2f} -> {entry['fx_index']:.2f})."
        )
    idx = float(state["outcomes"]["world_trade_index"])
    headlines.append(f"World trade index at {idx:.0f} (baseline 100).")
    for ev in list(state.get("events", []))[-limit:]:
        text = str(ev)
        if any(m in text for m in ("accord", "broke", "Shock")):
            headlines.append(text)
    shock = state.get("shock")
    if shock:
        headlines.append(f"Shock: {shock['kind']} ({int(shock.get('remaining', 0))} turns left).")
    return headlines
