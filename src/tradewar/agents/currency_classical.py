"""C3 Currency War classical decision cores (docs/setting2.md section 7).

Cores read only their observation, mask, and personality (no-leak rule):
  - beggar_thy_neighbor: matches/amplifies partner devaluation; uses cut_rate
    for cheap weakening before spending FX capital; hikes if inflation spirals.
  - inflation_averse: prefers hike_rate first when inflation rises, then
    intervene_sell / appreciate to protect purchasing power.
  - reserve_guardian: avoids spending reserves below a floor share; hikes
    rates to defend FX instead of draining scarce reserves.
  - band_keeper: tit-for-tat around E=1.0; seeks accords only with credible
    partners (credibility >= 0.35).
  - fx_opportunist: devalues or cuts rates into partner appreciation while
    checking accord-partner credibility.
"""

TIER_ORDER = ("low", "medium", "high")


def _pick_tier(mask_map, preferred="medium"):
    if not isinstance(mask_map, dict):
        return None
    idx = TIER_ORDER.index(preferred) if preferred in TIER_ORDER else 1
    for tier in reversed(TIER_ORDER[: idx + 1]):
        if mask_map.get(tier):
            return tier
    return None


def _accept_if_trusted(ctx, min_cred=0.4):
    obs = ctx["observation"]
    mask = ctx["mask"]
    cred = obs.get("credibility") or {}
    for prop in obs.get("incoming_proposals", []):
        proposer = prop.get("proposer")
        if proposer and mask.get("accept_accord", {}).get(proposer):
            if float(cred.get(proposer, 0.5)) >= min_cred:
                return {"type": "accept_accord", "partner": proposer}
    return None


def beggar_thy_neighbor(ctx, _rng=None):
    obs = ctx["observation"]
    mask = ctx["mask"]
    actor = ctx["actor"]
    own = obs["own_stats"]
    own_fx = float(own["fx_index"])
    infl = float(own["inflation"])
    other_fx = [float(v) for k, v in obs["fx_index"].items() if k != actor]
    min_partner = min(other_fx) if other_fx else 1.0
    aggression = float(ctx["personality"].get("aggression", 0.5))

    if infl > 0.14:
        tier = _pick_tier(mask.get("hike_rate"), "medium")
        if tier:
            return [{"type": "hike_rate", "tier": tier}]
        tier = _pick_tier(mask.get("intervene_sell"), "low") or _pick_tier(mask.get("appreciate"), "low")
        if tier:
            kind = "intervene_sell" if mask.get("intervene_sell", {}).get(tier) else "appreciate"
            return [{"type": kind, "tier": tier}]

    if min_partner < own_fx - 0.02 or (aggression >= 0.65 and own_fx > 0.85):
        if float(own.get("policy_rate", 0.04)) > 0.02 and infl < 0.08:
            tier = _pick_tier(mask.get("cut_rate"), "low")
            if tier:
                return [{"type": "cut_rate", "tier": tier}]
        tier = _pick_tier(mask.get("devalue"), "medium" if aggression >= 0.6 else "low")
        if tier:
            return [{"type": "devalue", "tier": tier}]
    return [{"type": "do_nothing"}]


def inflation_averse(ctx, _rng=None):
    obs = ctx["observation"]
    mask = ctx["mask"]
    acc = _accept_if_trusted(ctx, 0.35)
    if acc:
        return [acc]
    infl = float(obs["own_stats"]["inflation"])
    own_fx = float(obs["own_stats"]["fx_index"])
    if infl > 0.05 or own_fx < 0.90:
        tier = _pick_tier(mask.get("hike_rate"), "high" if infl > 0.12 else "medium")
        if tier:
            return [{"type": "hike_rate", "tier": tier}]
        tier = _pick_tier(mask.get("intervene_sell"), "medium" if infl > 0.10 else "low")
        if tier:
            return [{"type": "intervene_sell", "tier": tier}]
        tier = _pick_tier(mask.get("appreciate"), "low")
        if tier:
            return [{"type": "appreciate", "tier": tier}]
    return [{"type": "do_nothing"}]


def reserve_guardian(ctx, _rng=None):
    obs = ctx["observation"]
    mask = ctx["mask"]
    own = obs["own_stats"]
    res_ratio = float(own["fx_reserves"]) / max(float(own["gdp"]), 1.0)
    infl = float(own["inflation"])
    if res_ratio < 0.04:
        # Prefer rebuilding reserves, or hiking rates to defend FX without spending reserves.
        if infl > 0.08:
            tier = _pick_tier(mask.get("hike_rate"), "medium")
            if tier:
                return [{"type": "hike_rate", "tier": tier}]
        tier = _pick_tier(mask.get("intervene_buy"), "low")
        if tier:
            return [{"type": "intervene_buy", "tier": tier}]
    acc = _accept_if_trusted(ctx, 0.4)
    if acc:
        return [acc]
    if infl > 0.09:
        if res_ratio > 0.06:
            tier = _pick_tier(mask.get("intervene_sell"), "low")
            if tier:
                return [{"type": "intervene_sell", "tier": tier}]
        tier = _pick_tier(mask.get("hike_rate"), "low")
        if tier:
            return [{"type": "hike_rate", "tier": tier}]
    if float(own["fx_index"]) < 0.90:
        tier = _pick_tier(mask.get("appreciate"), "low")
        if tier:
            return [{"type": "appreciate", "tier": tier}]
    return [{"type": "do_nothing"}]


def band_keeper(ctx, _rng=None):
    obs = ctx["observation"]
    mask = ctx["mask"]
    actor = ctx["actor"]
    cred = obs.get("credibility") or {}
    acc = _accept_if_trusted(ctx, 0.35)
    if acc:
        return [acc]
    own_fx = float(obs["own_stats"]["fx_index"])
    candidates = [
        (k, float(v))
        for k, v in obs["fx_index"].items()
        if k != actor and float(cred.get(k, 0.5)) >= 0.35
    ]
    worst_partner = min(candidates, key=lambda kv: kv[1], default=(None, 1.0))
    if worst_partner[0] and worst_partner[1] <= 0.90 and mask.get("propose_accord", {}).get(worst_partner[0]):
        if float(ctx["personality"].get("deal_seeking", 0.5)) >= 0.45:
            return [{"type": "propose_accord", "partner": worst_partner[0]}]
    if own_fx < 0.93:
        tier = _pick_tier(mask.get("appreciate"), "low") or _pick_tier(mask.get("hike_rate"), "low")
        if tier:
            kind = "appreciate" if mask.get("appreciate", {}).get(tier) else "hike_rate"
            return [{"type": kind, "tier": tier}]
    if own_fx > 1.07:
        tier = _pick_tier(mask.get("devalue"), "low") or _pick_tier(mask.get("cut_rate"), "low")
        if tier:
            kind = "devalue" if mask.get("devalue", {}).get(tier) else "cut_rate"
            return [{"type": kind, "tier": tier}]
    return [{"type": "do_nothing"}]


def fx_opportunist(ctx, _rng=None):
    obs = ctx["observation"]
    mask = ctx["mask"]
    actor = ctx["actor"]
    acc = _accept_if_trusted(ctx, 0.45)
    if acc:
        return [acc]
    avg_other = sum(float(v) for k, v in obs["fx_index"].items() if k != actor) / max(1, len(obs["fx_index"]) - 1)
    own = obs["own_stats"]
    own_fx = float(own["fx_index"])
    if avg_other > 1.02 and own_fx > 0.88 and float(own["inflation"]) < 0.08:
        if float(own.get("policy_rate", 0.04)) > 0.025:
            tier = _pick_tier(mask.get("cut_rate"), "low")
            if tier:
                return [{"type": "cut_rate", "tier": tier}]
        tier = _pick_tier(mask.get("devalue"), "low")
        if tier:
            return [{"type": "devalue", "tier": tier}]
    return [{"type": "do_nothing"}]


CORES = {
    "beggar_thy_neighbor": beggar_thy_neighbor,
    "inflation_averse": inflation_averse,
    "reserve_guardian": reserve_guardian,
    "band_keeper": band_keeper,
    "fx_opportunist": fx_opportunist,
}


def decide(core_name, ctx, rng=None):
    fn = CORES.get(core_name, band_keeper)
    actions = fn(ctx, rng)
    return actions or [{"type": "do_nothing"}]
