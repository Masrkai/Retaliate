"""M6 advisor and news: templated sentences from engine outputs.

No LLM (docs/setting1.md section 1): every sentence is a fixed
template filled with values from the engine state/outcomes, so the
Godot advisor panel and news feed (docs/components/visuals.md,
Screens and modes) render exactly what the engine computed.
"""
from tradewar.engine import multi_country


def _fmt_pct(value):
    return f"{100.0 * float(value):.0f}%"


def advise(state, cfg, actor):
    """Templated advice lines for one actor from its current outcomes."""
    if actor not in multi_country.country_ids(cfg):
        raise ValueError(f"unknown actor: {actor}")
    outcomes = state["outcomes"]["countries"][actor]
    sectors = multi_country.sector_ids(cfg)
    lines = []

    # Largest incoming tariff threat (partner x sector cell).
    worst = (0.0, None, None)
    for partner in multi_country.country_ids(cfg):
        if partner == actor:
            continue
        for sector in sectors:
            level = float(state["tariffs"][partner][actor][sector])
            if level > worst[0]:
                worst = (level, partner, sector)
    if worst[1] is not None and worst[0] > 0:
        lines.append(
            f"Heaviest incoming tariff: {worst[1]} on your {worst[2]} "
            f"exports at {_fmt_pct(worst[0])}; retaliation is likely "
            f"to escalate the spiral."
        )

    welfare = float(outcomes["welfare_pct_gdp"])
    if welfare < -0.5:
        lines.append(
            f"Your welfare is {welfare:.2f}% of GDP below baseline; "
            f"price pain is {_fmt_pct(outcomes['price_pain_fraction'])} of imports."
        )
    elif welfare > 0:
        lines.append(
            f"Your welfare is {welfare:.2f}% of GDP above baseline; "
            f"check that partners are not about to answer."
        )

    approval = float(state["approval"][actor])
    if approval < 35.0:
        lines.append(
            f"Approval is low ({approval:.0f}); further tariff hikes "
            f"will deepen the price hit before jobs respond."
        )

    if float(outcomes["tariff_revenue"]) > 0:
        lines.append(
            f"Tariff revenue this turn: {float(outcomes['tariff_revenue']):.0f} (bn, stylized)."
        )

    index = float(state["outcomes"]["world_trade_index"])
    if index < 90.0:
        lines.append(
            f"World trade index is {index:.0f} (baseline 100); "
            f"the collapse threshold approaches."
        )

    # Jobs: worst-hit sector by lobbying-weighted employment signal.
    lobby = multi_country.lobbying_weights(cfg, actor)
    worst_job = (0.0, None)
    for sector in sectors:
        sec = outcomes["sectors"][sector]
        if sec["domestic_output"] > 0:
            net = (
                sec["producer_gain"] + sec["diverted_producer_gain"]
                - sec["export_producer_loss"] - sec["imported_input_cost"]
            )
            signal = lobby[sector] * net / sec["domestic_output"]
            if signal < worst_job[0]:
                worst_job = (signal, sector)
    if worst_job[1] is not None and worst_job[0] < -0.001:
        lines.append(
            f"Jobs hit hardest in {worst_job[1]} "
            f"(employment signal {worst_job[0]:.3f}); a subsidy or deal "
            f"destined for that sector would cushion approval."
        )

    balance = float(state.get("metrics", {}).get(actor, {}).get("trade_balance_bn", 0.0))
    if balance < -100.0:
        lines.append(
            f"Trade deficit is {abs(balance):.0f} bn; import tariffs "
            f"raise revenue but deepen consumer price pain."
        )

    shock = state.get("shock")
    if shock:
        target = f" affecting {shock['actor']}" if shock.get("actor") else ""
        lines.append(
            f"Active shock: {shock['kind']}{target} "
            f"({int(shock.get('remaining', 0))} turns left)."
        )

    for prop in state.get("proposals", []):
        if prop.get("partner") == actor:
            cred = multi_country._credibility(state, cfg, actor, prop["proposer"])
            lines.append(
                f"Deal proposal from {prop['proposer']} on {prop['sector']} "
                f"(credibility {cred:.2f}); accepting cuts both tariffs "
                f"one tier for {multi_country._mech_cfg(cfg)['deal_duration']} turns."
            )
            break

    pressure = state.get("dispute_pressure", {}).get(actor, {})
    hot = max(pressure.items(), key=lambda kv: kv[1], default=(None, 0.0))
    if hot[0] is not None and hot[1] >= 1.0:
        lines.append(
            f"Dispute pressure on your {hot[0]} exports is high "
            f"({hot[1]:.1f}); cutting that tariff may defuse it."
        )

    if not lines:
        lines.append("No urgent pressure: trade is near baseline this turn.")
    return lines


def news_headlines(state, cfg, limit=5):
    """Rule-generated headlines from the latest action log entries."""
    headlines = []
    for entry in list(state.get("action_log", []))[-limit:]:
        kind = "raised" if entry["type"] == "raise_tariff" else "cut"
        headlines.append(
            f"{entry['actor']} {kind} tariffs on {entry['partner']} "
            f"({entry['sector']}) to {_fmt_pct(entry['level'])}."
        )
    index = float(state["outcomes"]["world_trade_index"])
    headlines.append(f"World trade index at {index:.0f} (baseline 100).")
    for event in list(state.get("events", []))[-limit:]:
        text = str(event)
        markers = ("proposed a deal", "concluded a deal", "broke the deal", "subsidized", "filed a trade dispute", "expired intact",
                   "joined the", "left the", "export controls", "retaliated against", "remedy duty")
        if any(marker in text for marker in markers):
            headlines.append(text)
    shock = state.get("shock")
    if shock:
        headlines.append(
            f"Shock: {shock['kind']} ({int(shock.get('remaining', 0))} turns left)."
        )
    return headlines


def heat_matrix(state, cfg, sector=None):
    """Importer x exporter tariff matrix (all sectors averaged or one sector)."""
    ids = multi_country.country_ids(cfg)
    sectors = [sector] if sector else multi_country.sector_ids(cfg)
    if sector and sector not in multi_country.sector_ids(cfg):
        raise ValueError(f"unknown sector: {sector}")
    matrix = {}
    for importer in ids:
        matrix[importer] = {}
        for exporter in ids:
            values = [float(state["tariffs"][importer][exporter][s]) for s in sectors]
            matrix[importer][exporter] = sum(values) / len(values) if values else 0.0
    return matrix
