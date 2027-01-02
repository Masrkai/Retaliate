"""HARD tier (round 2): outcome formulas and accounting identities.

Round 1 (test_engine_invariants.py) pinned bounds and the welfare identity.
This file pins the individual Mechanics 5.2-5.8 formulas against independent
recomputation from baseline flows, so a changed term fails with the exact
component named instead of surfacing as a vague bound violation:

- 5.2/5.3: price factor (1 + phi*t), quantity = flow * price_factor^-elasticity.
- 5.7: revenue = t * border_factor * post-change allowed quantity, summed.
- 5.4: domestic share of displaced demand goes domestic; the remainder is
  allocated to other suppliers (incl. ROW) in baseline-share proportion.
- 5.8: welfare_pct_gdp, price pain, employment/approval signals, collapse
  penalty boundary, and the five named reward components.

A failure here is an engine bug, not a calibration disagreement: every
assertion recomputes its expectation from cfg values and baseline flows,
never from a measured magnitude.
"""
import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from tradewar.engine import multi_country

CFG = multi_country.load_config()
GDP = {c["id"]: float(c["gdp"]) for c in CFG["countries"]}
SECTOR_SUM_KEYS = (
    "consumer_loss", "producer_gain", "diverted_producer_gain",
    "imported_input_cost", "export_producer_loss", "tariff_revenue",
    "export_restricted_volume", "unmet_demand", "transshipped_volume",
    "seized_volume",
)


def zero_tariffs(cfg=CFG):
    return {
        i: {j: {s: 0.0 for s in multi_country.sector_ids(cfg)}
            for j in multi_country.country_ids(cfg)}
        for i in multi_country.country_ids(cfg)
    }


def one_cell(importer, exporter, sector, level):
    tariffs = zero_tariffs()
    tariffs[importer][exporter][sector] = level
    return tariffs


def allowed_qty(flow, t, sector, cfg=CFG):
    """Mechanics 5.2/5.3 quantity before diversion (no shock, no restriction)."""
    phi = multi_country._sector_param(cfg, "pass_through", sector)
    elasticity = multi_country._sector_param(cfg, "trade_elasticity", sector)
    return flow * (1.0 + phi * t) ** -elasticity


class TestRevenueAndLossFormulas(unittest.TestCase):
    def test_revenue_is_rate_times_border_times_allowed_quantity(self):
        # Why: Mechanics 5.7 - revenue is charged on the post-change border
        # value (border_factor * allowed_qty), not on the baseline flow and
        # not on the post-diversion flow. Recomputed cell by cell from
        # baseline flows; a regression to baseline-flow revenue fails here
        # even though total revenue stays positive and bounds hold.
        tariffs = zero_tariffs()
        tariffs["USA"]["CHN"]["electronics"] = 0.25
        tariffs["USA"]["MEX"]["energy"] = 0.5
        tariffs["EU"]["CHN"]["steel_metals"] = 1.0
        out = multi_country.compute_outcomes(tariffs, CFG)
        flows = multi_country.baseline_flows(CFG)
        for cid, country in out["countries"].items():
            expected = 0.0
            for j in multi_country.country_ids(CFG):
                if j == cid:
                    continue
                for s in multi_country.sector_ids(CFG):
                    t = tariffs[cid][j][s]
                    if t == 0.0:
                        continue
                    phi = multi_country._sector_param(CFG, "pass_through", s)
                    border = max(0.0, 1.0 - (1.0 - phi) * t)
                    expected += t * border * allowed_qty(flows[cid][j][s], t, s)
            self.assertAlmostEqual(country["tariff_revenue"], expected, places=6, msg=cid)

    def test_consumer_loss_and_export_loss_match_cell_formulas(self):
        # Why: Mechanics 5.2/5.8 - the importer loses phi*t on surviving
        # quantity plus half of phi*t on displaced quantity (the triangle);
        # the exporter absorbs the (1-phi) share symmetrically. Pinning both
        # sides in one controlled cell guards the pass-through split: if phi
        # handling changes on one side only, welfare identity still holds
        # but the split is wrong and this test names it.
        t = 0.4
        sector = "electronics"
        out = multi_country.compute_outcomes(one_cell("USA", "CHN", sector, t), CFG)
        flows = multi_country.baseline_flows(CFG)
        phi = float(CFG["pass_through"])
        flow = flows["USA"]["CHN"][sector]
        qty = allowed_qty(flow, t, sector)
        displaced = flow - qty
        self.assertAlmostEqual(
            out["countries"]["USA"]["consumer_loss"],
            phi * t * qty + 0.5 * phi * t * displaced, places=6)
        self.assertAlmostEqual(
            out["countries"]["CHN"]["export_producer_loss"],
            (1.0 - phi) * t * qty + 0.5 * (1.0 - phi) * t * displaced, places=6)

    def test_tariffed_cell_post_flow_is_allowed_quantity_exactly(self):
        # Why: diversion (5.4) may add flow to OTHER cells but never back
        # into the tariffed cell (recipients exclude the targeted partner).
        # So post_flow[target] must equal the 5.3 quantity bit-for-bit at
        # every tier, per sector parameter set. This is the anchor the
        # revenue and loss recomputations above rely on.
        flows = multi_country.baseline_flows(CFG)
        for level in (0.05, 0.25, 0.5, 1.0):
            out = multi_country.compute_outcomes(
                one_cell("USA", "CHN", "energy", level), CFG)
            self.assertAlmostEqual(
                out["trade_flows"]["USA"]["CHN"]["energy"],
                allowed_qty(flows["USA"]["CHN"]["energy"], level, "energy"),
                places=9, msg=f"level={level}")

    def test_per_sector_overrides_drive_the_formula(self):
        # Why: per-sector params are the sector-lock mechanism; an override
        # must change the exact quantity through phi and elasticity, not
        # just move a world index in the right direction (round 1 checks
        # direction only). Unknown override keys are a validation gap
        # pinned in test_engine_validation.py, not here.
        cfg = copy.deepcopy(CFG)
        cfg["sector_params"] = {"electronics": {"trade_elasticity": 6.0, "pass_through": 0.5}}
        tariffs = one_cell("USA", "CHN", "electronics", 0.25)
        flows = multi_country.baseline_flows(cfg)
        out = multi_country.compute_outcomes(tariffs, cfg)
        expected_qty = flows["USA"]["CHN"]["electronics"] * (1.0 + 0.5 * 0.25) ** -6.0
        self.assertAlmostEqual(
            out["trade_flows"]["USA"]["CHN"]["electronics"], expected_qty, places=9)


class TestDiversionAccounting(unittest.TestCase):
    def test_legacy_diversion_split_conserves_displaced_demand(self):
        # Why: Mechanics 5.4 - displaced demand splits into the domestic
        # share (config diversion share) and a remainder spread over all
        # other suppliers incl. ROW in baseline proportion. The split must
        # conserve: domestic + sum of recipient increases = displaced.
        # ROW receives flow but no producer gain (passive aggregate), which
        # this also pins.
        t, sector = 0.5, "electronics"
        out = multi_country.compute_outcomes(one_cell("USA", "CHN", sector, t), CFG)
        flows = multi_country.baseline_flows(CFG)
        phi = float(CFG["pass_through"])
        diversion = float(CFG["domestic_diversion_share"])
        flow = flows["USA"]["CHN"][sector]
        displaced = flow - allowed_qty(flow, t, sector)
        usa = out["countries"]["USA"]
        self.assertAlmostEqual(
            usa["domestic_diverted_volume"], diversion * displaced, places=6)
        recipient_increase = 0.0
        for k in flows["USA"]:
            if k == "CHN":
                continue
            increase = out["trade_flows"]["USA"][k][sector] - flows["USA"][k][sector]
            # Only this sector was tariffed; other sectors must be untouched.
            self.assertAlmostEqual(
                out["trade_flows"]["USA"][k]["energy"], flows["USA"][k]["energy"], places=9)
            recipient_increase += increase
            if k in GDP:  # modeled recipient: surplus-triangle gain on its share
                self.assertAlmostEqual(
                    out["countries"][k]["diverted_producer_gain"],
                    0.5 * phi * t * increase, places=6, msg=k)
                self.assertAlmostEqual(
                    out["countries"][k]["diverted_volume"], increase, places=6, msg=k)
        self.assertAlmostEqual(
            recipient_increase, (1.0 - diversion) * displaced, places=6)
        # Domestic recipients gain the same triangle term inside producer_gain.
        self.assertAlmostEqual(
            usa["producer_gain"], 0.5 * phi * t * diversion * displaced, places=6)

    def test_export_ban_diverts_without_any_tariff(self):
        # Why: Mechanics 5.13/5.4 - a banned share enters displaced demand
        # even at t=0, with restriction clamped to [0, 1] inside
        # compute_outcomes. Pin: embargo zeroes the cell, exporter records
        # the full banned quantity, importer diverts the same share
        # domestically, and no revenue or triangle gain arises at t=0.
        flows = multi_country.baseline_flows(CFG)
        base = flows["USA"]["CHN"]["electronics"]
        out = multi_country.compute_outcomes(
            zero_tariffs(), CFG,
            export_restrictions={"CHN": {"USA": {"electronics": 2.0}}})  # clamped to 1.0
        self.assertEqual(out["trade_flows"]["USA"]["CHN"]["electronics"], 0.0)
        chn = out["countries"]["CHN"]
        self.assertAlmostEqual(chn["export_restricted_volume"], base, places=6)
        diversion = float(CFG["domestic_diversion_share"])
        self.assertAlmostEqual(
            out["countries"]["USA"]["domestic_diverted_volume"], diversion * base, places=6)
        self.assertEqual(out["countries"]["USA"]["tariff_revenue"], 0.0)
        self.assertEqual(chn["diverted_producer_gain"], 0.0)

    def test_capacity_displacement_conservation(self):
        # Why: Mechanics 5.15 - under capacity limits every displaced unit
        # is domestic absorption, placed with a capped recipient,
        # transshipped (delivered or seized), or unmet. The accounting
        # identity must close exactly; the legacy path above is the
        # uncapped special case.
        cfg = copy.deepcopy(CFG)
        cfg["capacity"] = {"headroom_fraction": 0.05}
        cfg.setdefault("transshipment", {})
        tariffs = one_cell("USA", "CHN", "electronics", 1.0)
        out = multi_country.compute_outcomes(tariffs, cfg)
        flows = multi_country.baseline_flows(cfg)
        flow = flows["USA"]["CHN"]["electronics"]
        displaced = flow - allowed_qty(flow, 1.0, "electronics", cfg)
        usa = out["countries"]["USA"]
        placed_increase = sum(
            out["trade_flows"]["USA"][k]["electronics"] - flows["USA"][k]["electronics"]
            for k in flows["USA"] if k != "CHN")
        accounted = (usa["domestic_diverted_volume"] + placed_increase
                     + usa["seized_volume"] + usa["unmet_demand"])
        self.assertAlmostEqual(accounted, displaced, places=6)
        self.assertGreater(usa["unmet_demand"], 0.0)  # headroom 5% cannot absorb a ban-level shock


class TestDerivedSignalsAndRewards(unittest.TestCase):
    def test_world_index_and_welfare_pct_identities(self):
        # Why: world_trade_index and welfare_pct_gdp are derived displays of
        # the same volumes/welfare the Godot panel shows; if either stops
        # being the stated ratio, UI percentages silently lie while every
        # underlying component test still passes.
        out = multi_country.compute_outcomes(one_cell("USA", "CHN", "energy", 0.5), CFG)
        self.assertAlmostEqual(
            out["world_trade_index"],
            100.0 * out["world_trade_volume"] / out["baseline_world_trade_volume"],
            places=9)
        for cid, country in out["countries"].items():
            self.assertAlmostEqual(
                country["welfare_pct_gdp"], 100.0 * country["welfare_change"] / GDP[cid],
                places=9, msg=cid)

    def test_price_pain_employment_and_approval_signal_formulas(self):
        # Why: Mechanics 5.6/5.8 - approval_signal = -price_weight*price_pain
        # + employment_weight*employment_signal, where employment is the
        # lobbying-weighted mean sector net over domestic output. Approval
        # drift (end_turn) consumes this signal, so a formula change here
        # moves approval even when welfare itself is unchanged.
        out = multi_country.compute_outcomes(one_cell("USA", "CHN", "electronics", 0.5), CFG)
        flows = multi_country.baseline_flows(CFG)
        for cid, country in out["countries"].items():
            baseline_imports = sum(
                v for by_j in flows[cid].values() for v in by_j.values())
            self.assertAlmostEqual(country["baseline_imports"], baseline_imports, places=6, msg=cid)
            self.assertAlmostEqual(
                country["price_pain_fraction"],
                country["consumer_loss"] / baseline_imports, places=9, msg=cid)
            lobby = multi_country.lobbying_weights(CFG, cid)
            expected_employment = 0.0
            for s, sec in country["sectors"].items():
                net = (sec["producer_gain"] + sec["diverted_producer_gain"]
                       - sec["export_producer_loss"] - sec["imported_input_cost"])
                if sec["domestic_output"] > 0:
                    expected_employment += lobby[s] * net / sec["domestic_output"]
            expected_employment /= len(country["sectors"])
            self.assertAlmostEqual(
                country["employment_signal"], expected_employment, places=9, msg=cid)
            self.assertAlmostEqual(
                country["approval_signal"],
                -float(CFG["approval"]["price_weight"]) * country["price_pain_fraction"]
                + float(CFG["approval"]["employment_weight"]) * country["employment_signal"],
                places=9, msg=cid)

    def test_baseline_exports_sum_over_importers(self):
        # Why: baseline_exports is the mirror of baseline_imports (5.4 data
        # objects); agents and the advisor read sector exports from it. The
        # world totals must agree: sum of imports (incl. ROW-sourced) minus
        # ROW-sourced flows equals sum of modeled exports.
        out = multi_country.compute_outcomes(zero_tariffs(), CFG)
        flows = multi_country.baseline_flows(CFG)
        for cid, country in out["countries"].items():
            expected = sum(
                flows[i].get(cid, {}).get(s, 0.0)
                for i in GDP for s in country["sectors"])
            self.assertAlmostEqual(country["baseline_exports"], expected, places=6, msg=cid)

    def test_reward_components_are_the_named_quantities(self):
        # Why: Reward design - the five components are welfare/GDP,
        # approval signal, employment signal (sector protection), collapse
        # penalty, and reputation passed through from state. Agents log and
        # weight these separately (M4 weights); mislabeling two components
        # keeps the equal-weight sum correct but breaks weighted rewards.
        out = multi_country.compute_outcomes(
            one_cell("USA", "CHN", "energy", 0.5), CFG, reputation={"USA": -0.15})
        for cid, country in out["countries"].items():
            comp = country["reward_components"]
            self.assertAlmostEqual(comp["welfare"], country["welfare_change"] / GDP[cid], places=12, msg=cid)
            self.assertAlmostEqual(comp["approval"], country["approval_signal"], places=12, msg=cid)
            self.assertAlmostEqual(comp["sector_protection"], country["employment_signal"], places=12, msg=cid)
        self.assertEqual(out["countries"]["USA"]["reward_components"]["reputation"], -0.15)
        self.assertEqual(out["countries"]["EU"]["reward_components"]["reputation"], 0.0)

    def test_collapse_penalty_boundary_is_strict(self):
        # Why: Reward design - the penalty applies when the world index is
        # strictly below 100*threshold. At exactly the threshold there is
        # no penalty; one epsilon above flips every actor's component.
        # Pins the boundary so a >= change is a deliberate reward change.
        war = multi_country.compute_outcomes(one_cell("USA", "CHN", "energy", 1.0), CFG)
        idx = war["world_trade_index"]
        penalty = float(CFG["reward"]["collapse_penalty"])
        cfg = copy.deepcopy(CFG)
        cfg["reward"]["collapse_threshold"] = idx / 100.0
        at = multi_country.compute_outcomes(one_cell("USA", "CHN", "energy", 1.0), cfg)
        for country in at["countries"].values():
            self.assertEqual(country["reward_components"]["world_trade_collapse"], 0.0)
        cfg["reward"]["collapse_threshold"] = idx / 100.0 + 1e-9
        above = multi_country.compute_outcomes(one_cell("USA", "CHN", "energy", 1.0), cfg)
        for country in above["countries"].values():
            self.assertEqual(country["reward_components"]["world_trade_collapse"], -penalty)


class TestSectorSumCompleteness(unittest.TestCase):
    def test_all_tracked_components_sum_sector_to_country(self):
        # Why: round 1 checked sector sums for five keys. The sector panel
        # and advisor read the rest (input costs, restricted/transshipped/
        # seized/unmet volumes); drift in any of them makes sector detail
        # disagree with country totals. Exercised under restrictions +
        # capacity so the v3 keys are non-zero, not vacuously equal.
        cfg = copy.deepcopy(CFG)
        cfg["capacity"] = {"headroom_fraction": 0.1}
        tariffs = one_cell("USA", "CHN", "electronics", 1.0)
        out = multi_country.compute_outcomes(
            tariffs, cfg, export_restrictions={"CHN": {"USA": {"energy": 0.5}}})
        # Sanity: the v3 keys really are exercised somewhere.
        self.assertTrue(any(
            c["export_restricted_volume"] > 0 or c["unmet_demand"] > 0
            or c["transshipped_volume"] > 0 for c in out["countries"].values()))
        for cid, country in out["countries"].items():
            for key in SECTOR_SUM_KEYS:
                self.assertAlmostEqual(
                    sum(sec[key] for sec in country["sectors"].values()),
                    country[key], places=6, msg=f"{cid}.{key}")

    def test_sector_component_key_set_is_the_documented_one(self):
        # Why: diverted_volume and domestic_diverted_volume exist only at
        # country level today; sector dicts carry baseline_* and
        # domestic_output instead. Pinning the key set makes adding a
        # sector-level volume a deliberate schema change (observation and
        # JAX parity read sector dicts), not a silent extra field.
        out = multi_country.compute_outcomes(zero_tariffs(), CFG)
        expected = set(SECTOR_SUM_KEYS) | {
            "baseline_imports", "baseline_exports", "domestic_output", "producer_net"}
        for country in out["countries"].values():
            for sector in country["sectors"].values():
                self.assertEqual(set(sector), expected)

    def test_zero_baseline_volume_is_a_safe_degenerate(self):
        # Why: real_world or a sparse TRAINS matrix can carry zero cells;
        # with every baseline flow zero the index definition falls back to
        # 100 (no division by zero) and every component stays zero. Guards
        # the calibration pipeline against NaN worlds.
        flows = multi_country.baseline_flows(CFG)
        zero_flows = {
            i: {j: {s: 0.0 for s in by_j} for j, by_j in by_i.items()}
            for i, by_i in flows.items()}
        out = multi_country.compute_outcomes(zero_tariffs(), CFG, flows_override=zero_flows)
        self.assertEqual(out["baseline_world_trade_volume"], 0.0)
        self.assertEqual(out["world_trade_index"], 100.0)
        for country in out["countries"].values():
            self.assertEqual(country["welfare_change"], 0.0)
            self.assertEqual(country["price_pain_fraction"], 0.0)


if __name__ == "__main__":
    unittest.main()
