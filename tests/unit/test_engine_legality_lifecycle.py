"""HARD tier (round 2): legality filter, mask/observation contract, lifecycle.

Mechanics 5.1 promises simultaneous moves filtered by mask, capital, and
action budget; the engine-only docstring on apply_actions states the filter
is the last pass and a skip there means the agent broke its contract. These
tests pin that contract from the engine side:

- masked-out or malformed agent actions never change tariffs or capital;
- masked-in tariff actions queue at the tier step (1-turn lag via pending);
- tier and budget boundaries are exact, not approximate;
- mask entries for special actions are documented approximations - the
  apply filter, not the mask, is authoritative where they differ;
- approval, reserves, credibility, metrics, terminal status, and legacy
  state normalization follow their stated update rules turn by turn.

Failures are engine bugs unless a comment marks the behaviour as a pinned
quirk (then docs/testing.md carries the KNOWN entry).
"""
import copy
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from tradewar.engine import multi_country


def _cfg():
    cfg = copy.deepcopy(multi_country.load_config())
    cfg["shocks"] = dict(cfg.get("shocks") or {}, enabled=False)
    return cfg


def _state(cfg=None):
    cfg = cfg or _cfg()
    return multi_country.initial_state(cfg), cfg


def _raise(partner, sector, tier="low", actor="USA"):
    return {"type": "raise_tariff", "partner": partner, "sector": sector, "tier": tier}


class TestMaskApplyEquivalence(unittest.TestCase):
    def test_masked_in_raise_queues_at_tier_step(self):
        # Why: mask True must mean the constraint filter accepts the action
        # (Mechanics 5.1). From free trade a low raise queues exactly one
        # low tier step, and tariffs do not move until end_turn (lag).
        state, cfg = _state()
        mask = multi_country.build_mask(state, cfg, "USA")
        self.assertTrue(mask["raise"]["CHN"]["electronics"]["low"])
        multi_country.apply_actions(state, {"USA": [_raise("CHN", "electronics")]}, cfg)
        step = float(cfg["tier_steps"]["low"])
        self.assertEqual(state["pending"]["USA"]["CHN"]["electronics"], step)
        self.assertEqual(state["tariffs"]["USA"]["CHN"]["electronics"], 0.0)

    def test_masked_out_by_capital_actions_are_skipped_without_charge(self):
        # Why: with capital below the medium cost, medium/high raises are
        # masked out and the filter must skip them without touching capital
        # or pending costs - a charge here would tax illegal moves.
        state, cfg = _state()
        costs = cfg["political_capital"]["costs"]
        state["political_capital"]["USA"] = float(costs["low"]) + 1.0
        mask = multi_country.build_mask(state, cfg, "USA")
        self.assertTrue(mask["raise"]["CHN"]["electronics"]["low"])
        self.assertFalse(mask["raise"]["CHN"]["electronics"]["medium"])
        self.assertFalse(mask["raise"]["CHN"]["electronics"]["high"])
        for tier in ("medium", "high"):
            multi_country.apply_actions(
                state, {"USA": [_raise("CHN", "electronics", tier)]}, cfg)
            self.assertEqual(state.get("pending", {}), {})
            self.assertEqual(state.get("pending_costs", {}).get("USA", 0.0), 0.0)

    def test_at_ceiling_raise_and_at_floor_cut_are_noops(self):
        # Why: clamp-to-boundary actions decode to level == base and are
        # skipped by the filter; charging for them would burn capital on
        # actions the mask already forbids.
        state, cfg = _state()
        ceiling = float(cfg["tariff_ceiling"])
        state["tariffs"]["USA"]["CHN"]["electronics"] = ceiling
        mask = multi_country.build_mask(state, cfg, "USA")
        self.assertFalse(any(mask["raise"]["CHN"]["electronics"].values()))
        self.assertFalse(any(mask["cut"]["EU"]["energy"].values()))  # still at 0 floor
        multi_country.apply_actions(state, {"USA": [
            _raise("CHN", "electronics", "high"),
            {"type": "cut_tariff", "partner": "EU", "sector": "energy", "tier": "low"},
        ]}, cfg)
        self.assertEqual(state.get("pending", {}), {})

    def test_duplicate_self_unknown_and_malformed_actions_skipped(self):
        # Why: the filter is the trust boundary for agent output (contract
        # tests on the agent side, filter tests here). Duplicates consume
        # one slot only; self/unknown/bad-tier/malformed-dict actions are
        # skipped silently. Non-dict actions are the exception, pinned in
        # the next test.
        state, cfg = _state()
        multi_country.apply_actions(state, {"USA": [
            _raise("CHN", "electronics", "low"),
            _raise("CHN", "electronics", "high"),   # duplicate cell: skipped
            _raise("USA", "electronics"),            # self: skipped
            _raise("XXX", "electronics"),            # unknown partner
            _raise("EU", "no_such_sector"),          # unknown sector
            {"type": "raise_tariff", "partner": "EU", "sector": "energy", "tier": "extreme"},
            {"type": "explode", "partner": "EU", "sector": "energy"},
            {"partner": "EU"},                       # missing type
        ]}, cfg)
        self.assertEqual(
            state["pending"], {"USA": {"CHN": {"electronics": float(cfg["tier_steps"]["low"])}}})

    def test_non_dict_action_skipped_by_filter_regression(self):
        # Regression: apply_actions once fell through to _decode_action on
        # non-dict actions and crashed with AttributeError (not in the
        # caught exception set), aborting the whole turn. The filter is
        # the trust boundary for agent output, so non-dict garbage must be
        # skipped like dict garbage (previous test).
        state, cfg = _state()
        multi_country.apply_actions(state, {"USA": [
            "not-a-dict", 42, None,
            _raise("CHN", "electronics", "low"),
        ]}, cfg)
        self.assertEqual(
            state["pending"], {"USA": {"CHN": {"electronics": float(cfg["tier_steps"]["low"])}}})

    def test_action_budget_caps_distinct_cells_but_not_revisions(self):
        # Why: Mechanics 5.1 budget counts distinct pending cells per turn;
        # revising an already-queued cell is not a new cell. Agents get
        # exactly `action_budget` new cells, further new cells are skipped.
        state, cfg = _state()
        budget = int(cfg["action_budget"])
        actors = [a for a in multi_country.country_ids(cfg) if a != "USA"]
        actions = [
            _raise(p, s, "low")
            for p in actors for s in multi_country.sector_ids(cfg)
        ][:budget + 2]
        multi_country.apply_actions(state, {"USA": actions}, cfg)
        pending_cells = sum(len(c) for c in state["pending"]["USA"].values())
        self.assertEqual(pending_cells, budget)
        mask = multi_country.build_mask(state, cfg, "USA")
        self.assertEqual(mask["action_budget_remaining"], 0)

    def test_tier_for_delta_boundaries(self):
        # Why: capital cost is priced by the delta tier (_tier_for_delta);
        # exact-boundary deltas must land in the cheaper tier consistently
        # for pending costs, masks, and the JAX mirror.
        _, cfg = _state()
        steps = cfg["tier_steps"]
        self.assertEqual(multi_country._tier_for_delta(float(steps["low"]), cfg), "low")
        self.assertEqual(
            multi_country._tier_for_delta(float(steps["low"]) + 1e-6, cfg), "medium")
        self.assertEqual(multi_country._tier_for_delta(float(steps["medium"]), cfg), "medium")
        self.assertEqual(
            multi_country._tier_for_delta(float(steps["medium"]) + 1e-6, cfg), "high")

    def test_capital_spent_then_regen_capped_at_end_turn(self):
        # Why: end_turn deducts queued pending costs, adds regen, and
        # clamps to [0, cap]. Both the deduction and the cap are part of
        # the budget promise agents plan against.
        state, cfg = _state()
        cap_cfg = cfg["political_capital"]
        state["political_capital"]["USA"] = 50.0
        multi_country.apply_set_tariff(state, {
            "actor": "USA", "partner": "CHN", "sector": "electronics",
            "level": float(cfg["tier_steps"]["high"]) + 0.01}, cfg)
        spent = float(cap_cfg["costs"]["high"])
        multi_country.end_turn(state, {}, cfg, agent_actions={})
        self.assertEqual(
            state["political_capital"]["USA"],
            min(float(cap_cfg["cap"]), 50.0 - spent + float(cap_cfg["regen_per_turn"])))
        state["political_capital"]["USA"] = float(cap_cfg["cap"]) - 1.0
        multi_country.end_turn(state, {}, cfg, agent_actions={})
        self.assertEqual(state["political_capital"]["USA"], float(cap_cfg["cap"]))


class TestMaskApproximationsPinned(unittest.TestCase):
    def test_special_action_masks_are_tier_insensitive(self):
        # Why: propose/accept/exemption masks deliberately do not vary by
        # tier (propose cost is flat; acceptance is free; exemption charges
        # the flat exemption cost). Pinning the coarse mask stops a future
        # "tiered mask" change from silently diverging from the filter,
        # which prices exemption at the flat medium-equivalent cost.
        state, cfg = _state()
        mask = multi_country.build_mask(state, cfg, "USA")
        for key in ("propose_deal", "exemption"):
            for tier_values in mask[key]["CHN"].values():
                self.assertEqual(len(set(tier_values.values())), 1, key)
        # Acceptance needs no capital at all in the mask.
        state["political_capital"]["USA"] = 0.0
        state["proposals"].append({
            "proposer": "CHN", "partner": "USA", "sector": "energy",
            "turn": 1, "expires_turn": 3})
        mask = multi_country.build_mask(state, cfg, "USA")
        self.assertTrue(mask["accept_deal"]["CHN"]["energy"]["low"])

    def test_retaliate_mask_requires_low_tier_capital_regression(self):
        # Regression: the mask once offered retaliate bundles with any
        # available > 0, even when no cell was affordable - diverging from
        # the JAX env mask (capital >= low tier cost). With 1 capital the
        # mirror/sector masks must now be False, and the filter still
        # queues nothing as the safety net.
        state, cfg = _state()
        state["incoming_raises"] = {"CHN": {"USA": {"electronics": 0.15}}}
        state["political_capital"]["USA"] = 1.0
        mask = multi_country.build_mask(state, cfg, "USA")
        self.assertFalse(mask["retaliate"]["CHN"]["mirror"])
        self.assertFalse(mask["retaliate"]["CHN"]["broad"])
        self.assertFalse(mask["retaliate"]["CHN"]["sector_matched"]["electronics"])
        multi_country.apply_actions(state, {"USA": [
            {"type": "retaliate", "partner": "CHN", "sector": "mirror", "tier": "medium"},
        ]}, cfg)
        self.assertEqual(state.get("pending", {}), {})

    def test_retaliate_mask_false_when_only_incoming_sector_at_ceiling(self):
        # Regression (JAX parity): mirror/sector masks require a
        # below-ceiling incoming sector; at the ceiling the bundle would
        # queue nothing, so the mask must not offer it.
        state, cfg = _state()
        ceiling = float(cfg["tariff_ceiling"])
        state["tariffs"]["USA"]["CHN"]["electronics"] = ceiling
        state["incoming_raises"] = {"CHN": {"USA": {"electronics": 0.15}}}
        mask = multi_country.build_mask(state, cfg, "USA")
        self.assertFalse(mask["retaliate"]["CHN"]["mirror"])
        self.assertFalse(mask["retaliate"]["CHN"]["sector_matched"]["electronics"])
        # Broad can still queue other below-ceiling sectors.
        self.assertTrue(mask["retaliate"]["CHN"]["broad"])


class TestObservationContract(unittest.TestCase):
    def test_unknown_actor_rejected_by_mask_and_observation(self):
        state, cfg = _state()
        with self.assertRaises(ValueError):
            multi_country.build_mask(state, cfg, "XXX")
        with self.assertRaises(ValueError):
            multi_country.build_observation(state, cfg, "XXX")

    def test_observation_shape_history_filter_and_snapshot_isolation(self):
        # Why: agents receive deep copies (no-leak contract, agent.md 7.6):
        # mutating an observation must not mutate engine state. History is
        # filtered to rows involving the actor and capped at the last 20.
        state, cfg = _state()
        state["action_log"] = [
            {"actor": "EU", "partner": "JPN", "sector": "energy"},
            {"actor": "USA", "partner": "CHN", "sector": "energy"},
            {"actor": "MEX", "partner": "USA", "sector": "energy"},
        ] + [{"actor": "USA", "partner": "CHN", "sector": "energy"}] * 25
        obs = multi_country.build_observation(state, cfg, "USA")
        self.assertEqual(obs["schema_version"], multi_country.SCHEMA_VERSION)
        self.assertEqual(len(obs["partners"]), 7)
        self.assertNotIn("USA", [p["id"] for p in obs["partners"]])
        self.assertEqual(len(obs["history"]), 20)
        self.assertTrue(all(
            h["actor"] == "USA" or h["partner"] == "USA" for h in obs["history"]))
        self.assertEqual(obs["global"]["tier_steps"], cfg["tier_steps"])
        obs["tariff_matrix"]["USA"]["CHN"]["energy"] = 9.9
        obs["partners"][0]["own_tariffs_by_sector"]["energy"] = 9.9
        self.assertNotEqual(state["tariffs"]["USA"]["CHN"]["energy"], 9.9)


class TestMetersReservesCredibility(unittest.TestCase):
    def test_approval_update_formula_and_drift_back(self):
        # Why: approval = clamp(prev + drift*(baseline-prev) + 100*signal)
        # (Mechanics 5.8). At free trade the signal is 0, so approval purely
        # drifts toward baseline - pin the drift term separately from the
        # signal term so a formula edit names which half moved.
        cfg = _cfg()
        state = multi_country.initial_state(cfg)
        state["approval"]["USA"] = 80.0
        drift = float(cfg["approval"]["drift_back"])
        baseline = float(cfg["approval"]["baseline"])
        multi_country.end_turn(state, {}, cfg, agent_actions={})
        self.assertAlmostEqual(
            state["approval"]["USA"], 80.0 + drift * (baseline - 80.0), places=9)
        # With pain: next approval is the formula over the new signal.
        prev = state["approval"]["USA"]
        for partner in multi_country.country_ids(cfg):
            if partner != "USA":
                state["tariffs"]["USA"][partner] = {
                    s: 0.5 for s in multi_country.sector_ids(cfg)}
        multi_country.end_turn(state, {}, cfg, agent_actions={})
        signal = state["outcomes"]["countries"]["USA"]["approval_signal"]
        expected = max(0.0, min(100.0, prev + drift * (baseline - prev) + 100.0 * signal))
        self.assertAlmostEqual(state["approval"]["USA"], expected, places=9)
        self.assertLess(state["approval"]["USA"], prev)

    def test_reserves_credited_with_revenue_and_subsidy_blocked_when_empty(self):
        # Why: reserves are the no-borrowing constraint (Mechanics 5.7):
        # revenue credits every turn, subsidies debit GDP fractions, and a
        # subsidy the actor cannot fund is masked out and filtered out.
        state, cfg = _state()
        self.assertEqual(state["reserves"]["USA"], 0.0)
        mask = multi_country.build_mask(state, cfg, "USA")
        self.assertFalse(any(mask["subsidize"]["energy"].values()))
        multi_country.apply_actions(state, {"USA": [
            {"type": "subsidize", "sector": "energy", "tier": "low"}]}, cfg)
        self.assertNotIn("USA", state.get("subsidies", {}))
        multi_country.end_turn(state, {}, cfg, agent_actions={
            "USA": [_raise("CHN", "electronics", "high")]})
        revenue = state["outcomes"]["countries"]["USA"]["tariff_revenue"]
        self.assertGreater(revenue, 0.0)
        self.assertAlmostEqual(state["reserves"]["USA"], revenue, places=9)

    def test_credibility_symmetric_bounded_and_drifting(self):
        # Why: credibility is per unordered pair (sorted key), clamped to
        # [0, 1], and drifts toward the start value each turn with no deal
        # events. Asymmetric storage would let USA trust CHN differently
        # than CHN trusts USA on the same pair history.
        state, cfg = _state()
        mech = multi_country._mech_cfg(cfg)
        self.assertAlmostEqual(
            multi_country._credibility(state, cfg, "USA", "CHN"),
            multi_country._credibility(state, cfg, "CHN", "USA"), places=12)
        key = multi_country._pair_key("USA", "CHN")
        state["credibility"][key] = 0.9
        multi_country.end_turn(state, {}, cfg, agent_actions={})
        expected = 0.9 + mech["credibility_drift"] * (mech["credibility_start"] - 0.9)
        self.assertAlmostEqual(state["credibility"][key], expected, places=9)
        for value in state["credibility"].values():
            self.assertGreaterEqual(value, 0.0)
            self.assertLessEqual(value, 1.0)


class TestMetricsAndTerminal(unittest.TestCase):
    def test_metrics_identities_and_history_cap(self):
        # Why: presentation layer reads metrics, not raw outcomes. Pin the
        # derivations - including the known asymmetry that trade_balance
        # counts ROW-sourced imports but only modeled-actor exports - and
        # the 200-row history cap, so UI numbers stay explainable.
        state, cfg = _state()
        multi_country.end_turn(state, {}, cfg, agent_actions={
            "USA": [_raise("CHN", "electronics", "medium")]})
        flows = state["outcomes"]["trade_flows"]
        for cid, metrics in state["metrics"].items():
            data = state["outcomes"]["countries"][cid]
            self.assertEqual(metrics["gdp_index"], round(100.0 + data["welfare_pct_gdp"], 4))
            self.assertEqual(metrics["reserves"], round(state["reserves"][cid], 4))
            exports = sum(flows[i][cid][s] for i in flows if i != cid
                          for s in multi_country.sector_ids(cfg))
            imports = sum(sum(by_s.values()) for by_s in flows[cid].values())
            self.assertAlmostEqual(
                metrics["trade_balance_bn"], round(exports - imports, 4), places=9, msg=cid)
            self.assertEqual(set(metrics["sector_employment"]),
                             set(multi_country.sector_ids(cfg)))
        self.assertEqual(len(state["metrics_history"]), 1)
        self.assertEqual(state["metrics_history"][0]["turn"], 1)
        state["metrics_history"] = [
            {"turn": -i, "world_trade_index": 100.0, "metrics": {}} for i in range(200)]
        multi_country.end_turn(state, {}, cfg, agent_actions={})
        self.assertEqual(len(state["metrics_history"]), 200)
        self.assertEqual(state["metrics_history"][-1]["turn"], 2)

    def test_sustained_collapse_terminates_after_three_turns_and_freezes(self):
        # Why: Mechanics Phase 6 terminal - three consecutive sub-threshold
        # world-trade turns end the game, and end_turn then refuses to
        # advance. Forcing the threshold above 100 makes even free trade
        # sub-threshold, isolating the counter from tariff choices.
        cfg = _cfg()
        cfg["reward"]["collapse_threshold"] = 1.01
        state = multi_country.initial_state(cfg)
        for _ in range(2):
            multi_country.end_turn(state, {}, cfg, agent_actions={})
            self.assertEqual(state["terminal"]["status"], "ongoing")
        multi_country.end_turn(state, {}, cfg, agent_actions={})
        self.assertEqual(state["terminal"]["status"], "lost")
        self.assertEqual(state["terminal"]["reason"], "world_trade_collapse")
        turn_before = state["turn"]
        tariffs_before = copy.deepcopy(state["tariffs"])
        multi_country.end_turn(state, {}, cfg, agent_actions={"USA": [_raise("CHN", "energy")]})
        self.assertEqual(state["turn"], turn_before)
        self.assertEqual(state["tariffs"], tariffs_before)


class TestNormalizeAndPersistence(unittest.TestCase):
    def test_normalize_fills_legacy_state_and_clamps(self):
        # Why: saved/legacy states (M0 mock shape) must load into a full v3
        # state: missing blocks default, existing meters survive, tariffs
        # are clamped per cell. This is the load path for the file protocol.
        _, cfg = _state()
        legacy = {
            "tariffs": {"USA": {"CHN": {"electronics": 5.0}}},
            "approval": {"USA": 33.0},
            "membership": "not-a-dict",
            "deals": "not-a-list",
            "custom_extra": 123,
        }
        normalized = multi_country._normalize_state(copy.deepcopy(legacy), cfg)
        self.assertEqual(normalized["schema_version"], multi_country.SCHEMA_VERSION)
        self.assertEqual(normalized["actors"], multi_country.country_ids(cfg))
        self.assertEqual(normalized["approval"]["USA"], 33.0)
        self.assertEqual(
            normalized["tariffs"]["USA"]["CHN"]["electronics"], float(cfg["tariff_ceiling"]))
        self.assertEqual(normalized["membership"],
                         {cid: None for cid in multi_country.country_ids(cfg)})
        self.assertEqual(normalized["deals"], [])
        self.assertEqual(normalized["custom_extra"], 123)
        self.assertIn("outcomes", normalized)
        self.assertIn("metrics", normalized)

    def test_normalize_preserves_reputation_current(self):
        # Why (round 3, KNOWN-9 removal): _normalize_state used to clear
        # reputation_current before recomputing outcomes, so a loaded
        # state's last-turn reputation reward read 0 until the next
        # end_turn. Load must now preserve it, matching save/load
        # continuity (see the round-3 persistence equivalence tests).
        state, cfg = _state()
        state["reputation_current"] = {"USA": -0.15}
        normalized = multi_country._normalize_state(state, cfg)
        self.assertEqual(normalized["reputation_current"], {"USA": -0.15})
        self.assertEqual(
            normalized["outcomes"]["countries"]["USA"]["reward_components"]["reputation"], -0.15)

    def test_json_round_trip_preserves_v2_v3_state(self):
        # Why: the file protocol persists state as JSON between Godot
        # requests; deals, blocs, restrictions, subsidies, credibility and
        # meters must survive exactly or save/load changes the game.
        state, cfg = _state()
        multi_country.end_turn(state, {}, cfg, agent_actions={
            "USA": [
                _raise("CHN", "electronics", "medium"),
                {"type": "join_bloc", "partner": "americas"},
                {"type": "impose_export_control", "partner": "CHN",
                 "sector": "energy", "tier": "low"},
            ],
            "CHN": [_raise("USA", "electronics", "medium")],
        })
        state["reserves"]["USA"] = 5000.0
        multi_country.end_turn(state, {}, cfg, agent_actions={
            "USA": [{"type": "subsidize", "sector": "energy", "tier": "low"},
                    {"type": "propose_deal", "partner": "CHN",
                     "sector": "steel_metals", "tier": "low"}],
        })
        blob = json.loads(json.dumps(state))
        loaded = multi_country._normalize_state(blob, cfg)
        for key in ("tariffs", "approval", "political_capital", "reserves",
                    "membership", "export_restrictions", "proposals", "subsidies"):
            self.assertEqual(loaded[key], state[key], key)
        self.assertEqual(loaded["turn"], state["turn"])


if __name__ == "__main__":
    unittest.main()
