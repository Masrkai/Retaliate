"""Classical decision cores (docs/components/agent.md section 4.1), M2.

Every core is batch-first: it takes a list of decision contexts (one per
actor in its policy group) plus per-actor seeded RNGs, and returns
{actor: [factored actions]}. Cores read only their context observation,
mask, and personality - never engine state (no-leak contract, agent.md
7.6). Retaliation is emergent: tit-for-tat mirrors incoming tariffs
because the agent chose to, not because the engine does (Mechanics 5.10).
"""
from tradewar.agents.registry import register_core

TIER_ORDER = ("low", "medium", "high")

# Utility-core starting weights (agent tuning constants, not simulation
# parameters): protection/revenue pull toward raising, input-cost and
# consumer-pain proxies pull away. Final reward weights are Person 4's
# M4 item (docs/questions.md section 6.1) and are not used here.
W_PROTECTION = 1.2
W_REVENUE = 0.8
W_INPUT_COST = 1.0
W_CONSUMER_PAIN = 1.2
UTILITY_THRESHOLD = 0.05


def _partners(ctx):
    return {p["id"]: p for p in ctx["observation"]["partners"]}


def _budget(ctx):
    remaining = ctx["mask"].get("action_budget_remaining")
    if remaining is None:
        remaining = ctx["observation"]["global"]["action_budget"]
    return int(remaining)


def _pick_tier(mask_entry, preferred):
    """Preferred tier if legal, else the next lower legal tier, else None."""
    index = TIER_ORDER.index(preferred)
    for tier in reversed(TIER_ORDER[: index + 1]):
        if mask_entry.get(tier):
            return tier
    return None


def _tier_for_gap(gap, ctx):
    steps = ctx["observation"]["global"]["tier_steps"]
    for tier in TIER_ORDER:
        if float(steps[tier]) >= gap - 1e-12:
            return tier
    return "high"


_MASK_KEYS = {
    "raise_tariff": "raise",
    "cut_tariff": "cut",
    "propose_deal": "propose_deal",
    "accept_deal": "accept_deal",
    "grant_exemption": "exemption",
    "file_dispute": "dispute",
    "impose_export_control": "export_impose",
    "lift_export_control": "export_lift",
    "apply_remedy": "remedy",
}


def _legal_retaliate(ctx, partner, mode_sector, tier="medium"):
    entry = (ctx["mask"].get("retaliate") or {}).get(partner, {})
    if mode_sector in ("mirror", "broad"):
        if entry.get(mode_sector):
            return {"type": "retaliate", "partner": partner, "sector": mode_sector, "tier": tier}
        return None
    if (entry.get("sector_matched") or {}).get(mode_sector):
        return {"type": "retaliate", "partner": partner, "sector": mode_sector, "tier": tier}
    return None


def _legal_join(ctx):
    join_mask = ctx["mask"].get("join_bloc") or {}
    dummy_sector = ctx["observation"]["sectors"][0]
    for bloc_id, ok in join_mask.items():
        if ok:
            return {"type": "join_bloc", "partner": bloc_id, "sector": dummy_sector}
    return None


def _legal_leave(ctx):
    if ctx["mask"].get("leave_bloc"):
        return {"type": "leave_bloc", "sector": ctx["observation"]["sectors"][0]}
    return None


def _legal_action(ctx, kind, partner, sector, preferred_tier):
    mask_key = _MASK_KEYS.get(kind, "cut")
    entry = ctx["mask"].get(mask_key, {}).get(partner, {}).get(sector, {})
    tier = _pick_tier(entry, preferred_tier)
    if tier is None:
        return None
    return {"type": kind, "partner": partner, "sector": sector, "tier": tier}


def _legal_subsidy(ctx, sector, preferred_tier="medium"):
    entry = ctx["mask"].get("subsidize", {}).get(sector, {})
    tier = _pick_tier(entry, preferred_tier)
    if tier is None:
        return None
    return {"type": "subsidize", "sector": sector, "tier": tier}


def _credibility(ctx, partner):
    cred = ctx["observation"].get("credibility") or {}
    return float(cred.get(partner, 0.5))


def _accept_proposals(ctx, scored, min_credibility, score=5.0):
    """Score accept_deal for each incoming proposal above a trust floor."""
    partners = _partners(ctx)
    for prop in ctx["observation"].get("incoming_proposals", []):
        proposer = prop.get("proposer")
        sector = prop.get("sector")
        if proposer not in partners or _credibility(ctx, proposer) < min_credibility:
            continue
        action = _legal_action(ctx, "accept_deal", proposer, sector, "low")
        if action is not None:
            scored.append((score, action))


def _finish(ctx, scored_actions):
    """scored_actions: [(score, action)] -> top-budget actions or do-nothing."""
    budget = _budget(ctx)
    if budget <= 0 or not scored_actions:
        return [{"type": "do_nothing"}]
    ordered = sorted(
        scored_actions,
        key=lambda item: (-item[0], item[1].get("partner", ""), item[1]["sector"]),
    )
    actions = []
    seen = set()
    for _score, action in ordered:
        cell = (action.get("partner", ""), action["sector"])
        if cell in seen:
            continue
        seen.add(cell)
        actions.append(action)
        if len(actions) >= budget:
            break
    return actions or [{"type": "do_nothing"}]


def _all_contexts(contexts, rngs):
    return contexts, (rngs or {})


@register_core("tit_for_tat")
def tit_for_tat(contexts, rngs=None):
    """Mirror each partner's incoming tariff, scaled by retaliation proportion."""
    contexts, _rngs = _all_contexts(contexts, rngs)
    out = {}
    for ctx in contexts:
        proportion = float(ctx["personality"]["retaliation_proportion"])
        scored = []
        worst = (0.0, None, None)
        for partner, feat in _partners(ctx).items():
            # Schema v3: prefer the one-slot retaliate bundle (mirror)
            # over cell-by-cell raises when it is legal (Mechanics 5.14).
            bundle = _legal_retaliate(ctx, partner, "mirror")
            max_incoming = max(
                (float(feat["incoming_tariffs_by_sector"][s]) for s in ctx["observation"]["sectors"]),
                default=0.0,
            )
            if bundle is not None and max_incoming > 0:
                scored.append((max_incoming, bundle))
                if max_incoming > worst[0]:
                    worst_sector = max(
                        ctx["observation"]["sectors"],
                        key=lambda s: float(feat["incoming_tariffs_by_sector"][s]),
                    )
                    worst = (max_incoming, partner, worst_sector)
                continue
            for sector in ctx["observation"]["sectors"]:
                incoming = float(feat["incoming_tariffs_by_sector"][sector])
                own = float(feat["own_tariffs_by_sector"][sector])
                if incoming > worst[0]:
                    worst = (incoming, partner, sector)
                target = incoming * proportion
                if incoming <= 0 or target <= own + 1e-12:
                    continue
                action = _legal_action(ctx, "raise_tariff", partner, sector, _tier_for_gap(target - own, ctx))
                if action is not None:
                    scored.append((incoming, action))
        _accept_proposals(ctx, scored, 0.45)
        if worst[0] > 0.3 and worst[1] is not None and _credibility(ctx, worst[1]) < 0.6:
            action = _legal_action(ctx, "file_dispute", worst[1], worst[2], "low")
            if action is not None:
                scored.append((worst[0] * 0.5, action))
        out[ctx["actor"]] = _finish(ctx, scored)
    return out


@register_core("hawk")
def hawk(contexts, rngs=None):
    """Preemptively raise tariffs on the largest import cells."""
    contexts, _rngs = _all_contexts(contexts, rngs)
    out = {}
    for ctx in contexts:
        aggression = float(ctx["personality"]["aggression"])
        priorities = ctx["personality"]["sector_priority"]
        scored = []
        for partner, feat in _partners(ctx).items():
            for sector in ctx["observation"]["sectors"]:
                own = float(feat["own_tariffs_by_sector"][sector])
                if own >= 0.5:
                    continue
                flow = float(feat["imports_to_actor_by_sector"][sector])
                if flow <= 0:
                    continue
                score = flow * (0.25 + aggression) * (0.5 + float(priorities.get(sector, 0.5)))
                preferred = "high" if aggression >= 0.7 else "medium"
                action = _legal_action(ctx, "raise_tariff", partner, sector, preferred)
                if action is not None:
                    scored.append((score, action))
        # Schema v3: a hawk also reaches for export controls on the
        # partner market where its exporters are most exposed.
        if aggression >= 0.5:
            best_exp = (0.0, None, None)
            for partner, feat in _partners(ctx).items():
                for sector in ctx["observation"]["sectors"]:
                    flow = float(feat.get("imports_from_actor_by_sector", {}).get(sector, 0.0))
                    if flow > best_exp[0]:
                        best_exp = (flow, partner, sector)
            if best_exp[1] is not None:
                action = _legal_action(
                    ctx, "impose_export_control", best_exp[1], best_exp[2],
                    "high" if aggression >= 0.7 else "medium",
                )
                if action is not None:
                    scored.append((best_exp[0] * 0.5, action))
        _accept_proposals(ctx, scored, 0.8)
        lobby = ctx["observation"]["sector_features"]
        best_sector = max(
            ctx["observation"]["sectors"],
            key=lambda s: float(priorities.get(s, 0.5)) * float(lobby[s]["lobbying"]),
        )
        subsidy = _legal_subsidy(ctx, best_sector, "high" if aggression >= 0.7 else "medium")
        if subsidy is not None:
            top = max((s for s, _a in scored), default=0.0)
            scored.append((top * 0.5, subsidy))
        scored.sort(key=lambda item: -item[0])
        if scored and aggression >= 0.7 and _budget(ctx) > 0:
            top_score, top_action = scored[0]
            legal = _legal_action(ctx, "raise_tariff", top_action["partner"], top_action["sector"], "high")
            if legal is not None:
                scored[0] = (top_score, legal)
        out[ctx["actor"]] = _finish(ctx, scored)
    return out


@register_core("dove")
def dove(contexts, rngs=None):
    """Cut own tariffs; retaliate low only under heavy provocation (>50%)."""
    contexts, _rngs = _all_contexts(contexts, rngs)
    out = {}
    for ctx in contexts:
        scored = []
        worst_incoming = (0.0, None)
        for partner, feat in _partners(ctx).items():
            for sector in ctx["observation"]["sectors"]:
                own = float(feat["own_tariffs_by_sector"][sector])
                incoming = float(feat["incoming_tariffs_by_sector"][sector])
                if incoming > worst_incoming[0]:
                    worst_incoming = (incoming, (partner, sector))
                if own <= 0:
                    continue
                lobby = float(ctx["observation"]["sector_features"][sector]["lobbying"])
                preferred = "medium" if own >= 0.3 else "low"
                action = _legal_action(ctx, "cut_tariff", partner, sector, preferred)
                if action is not None:
                    scored.append((own * (0.5 + lobby), action))
        _accept_proposals(ctx, scored, 0.25)
        # Schema v3: doves join blocs and lift export controls as
        # conciliation signals when the mask allows.
        join = _legal_join(ctx)
        if join is not None and not scored and worst_incoming[0] <= 0.5:
            # Only when there is no cut/concession already scored and
            # the dove is not in heavy-retaliation territory.
            scored.append((0.15, join))
        lift_mask = ctx["mask"].get("export_lift") or {}
        for partner, by_sector in lift_mask.items():
            lifted = False
            for sector, tiers in by_sector.items():
                if any(tiers.values()):
                    action = _legal_action(ctx, "lift_export_control", partner, sector, "low")
                    if action is not None:
                        scored.append((0.6, action))
                        lifted = True
                        break
            if lifted:
                break
        if 0.25 <= worst_incoming[0] < 0.5 and worst_incoming[1] is not None:
            prop_partner, prop_sector = worst_incoming[1]
            if _credibility(ctx, prop_partner) >= 0.3:
                action = _legal_action(ctx, "propose_deal", prop_partner, prop_sector, "low")
                if action is not None:
                    scored.append((1.0, action))
        if scored:
            out[ctx["actor"]] = _finish(ctx, scored)
        elif worst_incoming[0] > 0.5 and worst_incoming[1] is not None:
            partner, sector = worst_incoming[1]
            action = _legal_action(ctx, "raise_tariff", partner, sector, "low")
            out[ctx["actor"]] = [action] if action is not None else [{"type": "do_nothing"}]
        else:
            out[ctx["actor"]] = [{"type": "do_nothing"}]
    return out


@register_core("utility")
def utility(contexts, rngs=None):
    """Score legal raise/cut cells with weighted observation proxies plus noise."""
    contexts, rngs = _all_contexts(contexts, rngs)
    out = {}
    for ctx in contexts:
        actor = ctx["actor"]
        rng = rngs.get(actor)
        personality = ctx["personality"]
        priorities = personality["sector_priority"]
        noise_scale = (1.0 - float(personality["patience"])) * 0.25
        approval = float(ctx["observation"]["own_stats"]["approval"])
        scored = []
        for partner, feat in _partners(ctx).items():
            for sector in ctx["observation"]["sectors"]:
                own = float(feat["own_tariffs_by_sector"][sector])
                sector_feat = ctx["observation"]["sector_features"][sector]
                output = max(float(sector_feat["domestic_output"]), 1e-12)
                sector_imports = max(float(sector_feat["baseline_imports"]), 1e-12)
                flow_in = float(feat["imports_to_actor_by_sector"][sector])
                import_share = flow_in / sector_imports
                if import_share <= 0:
                    continue
                lobby = float(sector_feat["lobbying"])
                priority = float(priorities.get(sector, 0.5))
                penetration = sector_imports / (output + sector_imports)
                input_cost = (sector_imports / output) * import_share
                revenue_proxy = flow_in / output
                protection = priority * lobby * import_share
                noise = rng.uniform(0.0, noise_scale) if rng is not None and noise_scale > 0 else 0.0

                raise_score = (
                    W_PROTECTION * protection
                    + W_REVENUE * revenue_proxy
                    - W_INPUT_COST * input_cost
                    - W_CONSUMER_PAIN * penetration * import_share
                    + noise
                )
                if approval < 35.0:
                    raise_score -= 0.2
                if own < 0.5:
                    action = _legal_action(ctx, "raise_tariff", partner, sector, "medium")
                    if action is not None and raise_score > UTILITY_THRESHOLD:
                        scored.append((raise_score, action))

                if own > 0:
                    cut_score = (
                        W_CONSUMER_PAIN * penetration * import_share
                        + float(personality["deal_seeking"]) * 0.1 * own
                        - W_PROTECTION * protection * own
                        + noise
                    )
                    if approval < 35.0:
                        cut_score += 0.2
                    preferred = "medium" if own >= 0.3 else "low"
                    action = _legal_action(ctx, "cut_tariff", partner, sector, preferred)
                    if action is not None and cut_score > UTILITY_THRESHOLD:
                        scored.append((cut_score, action))
        partners = _partners(ctx)
        for prop in ctx["observation"].get("incoming_proposals", []):
            proposer = prop.get("proposer")
            sector = prop.get("sector")
            if proposer not in partners or _credibility(ctx, proposer) < 0.35:
                continue
            incoming = float(partners[proposer]["incoming_tariffs_by_sector"][sector])
            if incoming <= 0:
                continue
            action = _legal_action(ctx, "accept_deal", proposer, sector, "low")
            if action is not None:
                scored.append((5.0, action))
        worst_incoming = (0.0, None, None)
        for partner, feat in partners.items():
            for sector in ctx["observation"]["sectors"]:
                incoming = float(feat["incoming_tariffs_by_sector"][sector])
                if incoming > worst_incoming[0]:
                    worst_incoming = (incoming, partner, sector)
        if (
            worst_incoming[0] >= 0.25 and worst_incoming[1] is not None
            and float(personality["deal_seeking"]) >= 0.4
            and _credibility(ctx, worst_incoming[1]) >= 0.4
        ):
            action = _legal_action(ctx, "propose_deal", worst_incoming[1], worst_incoming[2], "low")
            if action is not None:
                scored.append((1.0, action))
        if worst_incoming[0] >= 0.4 and worst_incoming[1] is not None and _credibility(ctx, worst_incoming[1]) < 0.5:
            action = _legal_action(ctx, "file_dispute", worst_incoming[1], worst_incoming[2], "low")
            if action is not None:
                scored.append((0.4, action))
        lobby_sector = max(
            ctx["observation"]["sectors"],
            key=lambda s: float(ctx["observation"]["sector_features"][s]["lobbying"]),
        )
        if float(ctx["observation"]["sector_features"][lobby_sector]["lobbying"]) >= 1.3:
            subsidy = _legal_subsidy(ctx, lobby_sector, "medium")
            if subsidy is not None:
                scored.append((0.3, subsidy))
        # Schema v3: remedy when unlocked, bloc entry for deal-seekers,
        # retaliate bundle under heavy incoming tariffs (Mechanics 5.14).
        if worst_incoming[0] >= 0.4 and worst_incoming[1] is not None:
            bundle = _legal_retaliate(ctx, worst_incoming[1], "mirror")
            if bundle is not None:
                scored.append((0.45, bundle))
            remedy = _legal_action(ctx, "apply_remedy", worst_incoming[1], worst_incoming[2], "medium")
            if remedy is not None:
                scored.append((0.5, remedy))
        if float(personality["deal_seeking"]) >= 0.5:
            join = _legal_join(ctx)
            if join is not None:
                scored.append((0.35, join))
        out[actor] = _finish(ctx, scored)
    return out


@register_core("opportunist")
def opportunist(contexts, rngs=None):
    """Neutral until a third-party war diverts demand it can capture.

    Trigger: two other actors tariff each other in a sector the actor
    exports. Action: a low raise on the warring exporter into the actors
    own market, capturing the domestic-diversion share for its producers.
    """
    contexts, _rngs = _all_contexts(contexts, rngs)
    out = {}
    for ctx in contexts:
        actor = ctx["actor"]
        obs = ctx["observation"]
        best = (0.0, None)
        for market in obs["actors"]:
            if market == actor:
                continue
            for exporter in obs["actors"]:
                if exporter in (actor, market):
                    continue
                for sector in obs["sectors"]:
                    level = float(obs["tariff_matrix"][market][exporter][sector])
                    if level < 0.15:
                        continue
                    exports = obs["baseline_exports_by_actor"].get(market, {}).get(sector, 0.0)
                    output = float(obs["sector_features"][sector]["domestic_output"])
                    if exports <= 0 or output <= 0:
                        continue
                    score = level * exports / output
                    if score > best[0]:
                        best = (score, (exporter, sector))
        accepted = None
        for prop in obs.get("incoming_proposals", []):
            proposer = prop.get("proposer")
            sector = prop.get("sector")
            exports = obs["baseline_exports_by_actor"].get(proposer, {}).get(sector, 0.0)
            if exports > 0 and _credibility(ctx, proposer) >= 0.4:
                accepted = _legal_action(ctx, "accept_deal", proposer, sector, "low")
                if accepted is not None:
                    break
        if accepted is not None:
            out[actor] = [accepted]
        elif best[1] is not None and best[0] > 0.001:
            exporter, sector = best[1]
            action = _legal_action(ctx, "raise_tariff", exporter, sector, "low")
            out[actor] = [action] if action is not None else [{"type": "do_nothing"}]
        else:
            # Schema v3: with no diversion to capture, shelter in a bloc.
            join = _legal_join(ctx)
            out[actor] = [join] if join is not None else [{"type": "do_nothing"}]
    return out
