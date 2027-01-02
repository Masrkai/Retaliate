"""HARD tier (round 2): v2/v3 mechanics edges and exact boundaries.

test_v2_mechanics.py and test_v3_mechanics.py cover the happy paths. This
file pins the boundaries those tests do not: exact deal expiry turns and
credibility arithmetic, proposal-lapse divergence between mask and filter,
subsidy effective windows, each shock kind separately, retaliate modes
broad/sector-matched (mirror is covered in v3), bloc clamp precedence among
global/MFN/internal/pref values, export stacking caps, the remedy duty
window, and capacity/transshipment accounting corners.

Exact-turn assertions are deliberate: Mechanics 5.9-5.15 durations are
turn-counted promises to players and agents, so an off-by-one is a bug,
not a calibration change.
"""
import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from tradewar.engine import multi_country


def _cfg(shocks=False):
    cfg = copy.deepcopy(multi_country.load_config())
    cfg["shocks"] = dict(cfg.get("shocks") or {}, enabled=shocks)
    return cfg


def _state(cfg=None):
    cfg = cfg or _cfg()
    return multi_country.initial_state(cfg), cfg


def _end(state, cfg, actions=None):
    return multi_country.end_turn(state, {}, cfg, agent_actions=actions or {})


def _pair_tariffs(state, cfg, level=0.3, sector="electronics"):
    state["tariffs"]["USA"]["CHN"][sector] = level
    state["tariffs"]["CHN"]["USA"][sector] = level
    state["outcomes"] = multi_country.compute_outcomes(state["tariffs"], cfg)


def _propose_accept(state, cfg, sector="electronics"):
    _end(state, cfg, {"USA": [{"type": "propose_deal", "partner": "CHN",
                               "sector": sector, "tier": "low"}]})
    _end(state, cfg, {"CHN": [{"type": "accept_deal", "partner": "USA",
                               "sector": sector, "tier": "low"}]})


class TestDealBoundaries(unittest.TestCase):
    def test_accept_on_last_valid_turn_and_expiry_turn(self):
        # Why: proposals live for the propose turn + 2 (accept checks
        # turn <= expires_turn); deals live through expires_turn and are
        # retired intact only when a later turn processes past it. Pin
        # both boundaries so a < vs <= flip fails loudly.
        cfg = _cfg()
        state, _ = _state(cfg)
        _pair_tariffs(state, cfg)
        _end(state, cfg, {"USA": [{"type": "propose_deal", "partner": "CHN",
                                   "sector": "electronics", "tier": "low"}]})
        _end(state, cfg)  # turn 2 processing; proposal still valid at turn 3
        self.assertEqual(state["turn"], 3)
        _end(state, cfg, {"CHN": [{"type": "accept_deal", "partner": "USA",
                                   "sector": "electronics", "tier": "low"}]})
        self.assertEqual(len(state["deals"]), 1)
        deal = state["deals"][0]
        mech = multi_country._mech_cfg(cfg)
        self.assertEqual(deal["expires_turn"], 3 + mech["deal_duration"])
        # Advances through expires_turn keep the deal; one more retires it.
        for _ in range(mech["deal_duration"]):
            _end(state, cfg)
        self.assertEqual(len(state["deals"]), 1)
        _end(state, cfg)
        self.assertEqual(state["deals"], [])
        # Credibility: kept bonus then drift toward start, exact arithmetic.
        start, kept, drift = (mech["credibility_start"], mech["credibility_kept"],
                              mech["credibility_drift"])
        after_kept = min(1.0, start + kept)
        expected = after_kept + drift * (start - after_kept)
        key = multi_country._pair_key("USA", "CHN")
        self.assertAlmostEqual(state["credibility"][key], expected, places=9)

    def test_expired_proposal_masked_but_filtered(self):
        # Why: proposal_cells in the mask are not expiry-filtered, so an
        # expired proposal still masks accept=True for one turn while the
        # filter rejects it (turn <= expires_turn fails). Pin the
        # divergence: mask is advisory here, filter is authoritative.
        cfg = _cfg()
        state, _ = _state(cfg)
        _pair_tariffs(state, cfg)
        _end(state, cfg, {"USA": [{"type": "propose_deal", "partner": "CHN",
                                   "sector": "electronics", "tier": "low"}]})
        _end(state, cfg)
        _end(state, cfg)  # now turn 4; proposal expired at turn 3 boundary
        mask = multi_country.build_mask(state, cfg, "CHN")
        self.assertTrue(mask["accept_deal"]["USA"]["electronics"]["low"])
        _end(state, cfg, {"CHN": [{"type": "accept_deal", "partner": "USA",
                                   "sector": "electronics", "tier": "low"}]})
        self.assertEqual(state["deals"], [])
        self.assertEqual(state["proposals"], [])  # lapsed in the same advance

    def test_cutting_below_agreed_level_is_not_a_breach(self):
        # Why: breach detection in _advance_deals triggers only on raising
        # above the agreed level. Liberalising further keeps the deal and
        # earns no reputation penalty - pinning guards a symmetry bug
        # where any deviation would count as breaking.
        cfg = _cfg()
        state, _ = _state(cfg)
        _pair_tariffs(state, cfg)
        _propose_accept(state, cfg)
        _end(state, cfg, {"USA": [{"type": "cut_tariff", "partner": "CHN",
                                   "sector": "electronics", "tier": "high"}]})
        self.assertEqual(len(state["deals"]), 1)
        rep = state["outcomes"]["countries"]["USA"]["reward_components"]["reputation"]
        self.assertEqual(rep, 0.0)

    def test_both_sides_breaching_same_turn_both_penalised(self):
        # Why: broken_pairs is a set but broken_events counts per actor;
        # both breakers get -0.15 reputation and the pair credibility takes
        # the broken penalty once, then drifts toward start.
        cfg = _cfg()
        state, _ = _state(cfg)
        _pair_tariffs(state, cfg)
        _propose_accept(state, cfg)
        _end(state, cfg, {
            "USA": [{"type": "raise_tariff", "partner": "CHN",
                     "sector": "electronics", "tier": "high"}],
            "CHN": [{"type": "raise_tariff", "partner": "USA",
                     "sector": "electronics", "tier": "high"}],
        })
        self.assertEqual(state["deals"], [])
        for cid in ("USA", "CHN"):
            rep = state["outcomes"]["countries"][cid]["reward_components"]["reputation"]
            self.assertAlmostEqual(rep, -0.15, places=9, msg=cid)
        mech = multi_country._mech_cfg(cfg)
        start, broken, drift = (mech["credibility_start"],
                                mech["credibility_broken"], mech["credibility_drift"])
        after_broken = max(0.0, start - broken)
        expected = after_broken + drift * (start - after_broken)
        key = multi_country._pair_key("USA", "CHN")
        self.assertAlmostEqual(state["credibility"][key], expected, places=9)

    def test_pending_proposal_blocks_reverse_proposal(self):
        # Why: busy-check is on the unordered pair+sector, so a standing
        # proposal blocks proposals in both directions (mask and filter),
        # and a blocked proposal charges no capital.
        cfg = _cfg()
        state, _ = _state(cfg)
        _pair_tariffs(state, cfg)
        _end(state, cfg, {"USA": [{"type": "propose_deal", "partner": "CHN",
                                   "sector": "electronics", "tier": "low"}]})
        mask = multi_country.build_mask(state, cfg, "CHN")
        self.assertFalse(mask["propose_deal"]["USA"]["electronics"]["low"])
        capital_before = state["political_capital"]["CHN"]
        multi_country.apply_actions(state, {"CHN": [
            {"type": "propose_deal", "partner": "USA",
             "sector": "electronics", "tier": "low"}]}, cfg)
        self.assertEqual(len(state["proposals"]), 1)
        self.assertEqual(state["political_capital"]["CHN"], capital_before)


class TestSubsidyDisputeExemptionEdges(unittest.TestCase):
    def test_subsidy_window_is_exactly_duration_turns(self):
        # Why: subsidy set with remaining=duration in apply_actions, the
        # boost feeds that same turn's outcomes, and the countdown deletes
        # it after `duration` outcome turns. Pin the producer-gain boost
        # present for exactly that window, absent after.
        cfg = _cfg()
        state, _ = _state(cfg)
        state["reserves"]["USA"] = 10_000.0
        mech = multi_country._mech_cfg(cfg)
        duration = mech["subsidy_duration"]
        boost_gain = mech["subsidy_boost"]["low"] * multi_country.domestic_output(
            cfg, "USA", "energy")
        _end(state, cfg, {"USA": [{"type": "subsidize", "sector": "energy", "tier": "low"}]})
        for turn in range(duration):
            gain = state["outcomes"]["countries"]["USA"]["sectors"]["energy"]["producer_gain"]
            self.assertAlmostEqual(gain, boost_gain, places=6, msg=f"boost turn {turn}")
            _end(state, cfg)
        gain = state["outcomes"]["countries"]["USA"]["sectors"]["energy"]["producer_gain"]
        self.assertEqual(gain, 0.0)

    def test_second_subsidy_same_sector_blocked_without_charge(self):
        # Why: one active subsidy per actor+sector (mask + filter agree).
        # A repeat attempt must not refresh the duration, stack the boost,
        # or charge capital/reserves again.
        cfg = _cfg()
        state, _ = _state(cfg)
        state["reserves"]["USA"] = 10_000.0
        _end(state, cfg, {"USA": [{"type": "subsidize", "sector": "energy", "tier": "low"}]})
        mask = multi_country.build_mask(state, cfg, "USA")
        self.assertFalse(any(mask["subsidize"]["energy"].values()))
        reserves_before = state["reserves"]["USA"]
        remaining_before = state["subsidies"]["USA"]["energy"]["remaining"]
        multi_country.apply_actions(state, {"USA": [
            {"type": "subsidize", "sector": "energy", "tier": "high"}]}, cfg)
        self.assertEqual(state["reserves"]["USA"], reserves_before)
        self.assertEqual(state["subsidies"]["USA"]["energy"]["remaining"], remaining_before)

    def test_dispute_pressure_stacks_and_decays_geometrically(self):
        # Why: each filing adds the configured pressure before that turn's
        # decay, so two filings in one turn read 2*decay afterwards and
        # then halve per empty turn. Remedy unlock depends on this exact
        # residue (Mechanics 5.14), not just monotonic decay.
        cfg = _cfg()
        state, _ = _state(cfg)
        mech = multi_country._mech_cfg(cfg)
        _end(state, cfg, {"USA": [
            {"type": "file_dispute", "partner": "CHN", "sector": "energy", "tier": "low"},
            {"type": "file_dispute", "partner": "CHN", "sector": "energy", "tier": "low"},
        ]})
        expected = 2.0 * mech["dispute_pressure"] * mech["dispute_decay"]
        self.assertAlmostEqual(state["dispute_pressure"]["CHN"]["energy"], expected, places=12)
        self.assertEqual(len(state["dispute_filings"]), 2)
        _end(state, cfg)
        self.assertAlmostEqual(
            state["dispute_pressure"]["CHN"]["energy"], expected * mech["dispute_decay"], places=12)

    def test_exemption_at_floor_is_free_noop(self):
        # Why: exemption decodes to a medium cut clamped at the pref floor;
        # already at the floor it decodes to level == base and is skipped
        # before charging - granting a no-op exemption must not burn the
        # flat exemption cost or consume the narrative of a concession.
        cfg = _cfg()
        state, _ = _state(cfg)
        capital_before = state["political_capital"]["USA"]
        multi_country.apply_actions(state, {"USA": [
            {"type": "grant_exemption", "partner": "CHN",
             "sector": "electronics", "tier": "low"}]}, cfg)
        self.assertEqual(state.get("pending", {}), {})
        self.assertEqual(state["political_capital"]["USA"], capital_before)


class TestShockKinds(unittest.TestCase):
    def _zero_outcomes(self, shock, cfg):
        tariffs = multi_country.initial_tariffs(cfg)
        return multi_country.compute_outcomes(tariffs, cfg, shock=shock)

    def test_commodity_spike_hits_energy_only(self):
        # Why: _shock_price_factor scopes the commodity spike to the energy
        # sector for every importer; all other flows at free trade must be
        # byte-identical to baseline (no volume factor, no diversion at t=0).
        cfg = _cfg()
        flows = multi_country.baseline_flows(cfg)
        out = self._zero_outcomes(
            {"kind": "commodity_price_spike", "actor": None, "magnitude": 0.1}, cfg)
        elasticity = float(cfg["trade_elasticity"])
        for i in flows:
            for j in flows[i]:
                self.assertAlmostEqual(
                    out["trade_flows"][i][j]["energy"],
                    flows[i][j]["energy"] * 1.1 ** -elasticity, places=9)
                for s in flows[i][j]:
                    if s != "energy":
                        self.assertAlmostEqual(
                            out["trade_flows"][i][j][s], flows[i][j][s], places=9)

    def test_supply_and_demand_shocks_scale_all_volume(self):
        # Why: supply_chain_disruption and demand_slump share the volume
        # factor (1 - magnitude) on every cell, but only supply also
        # inflates imported-input cost (once, in 5.5). Pin both the shared
        # volume effect and the input-cost difference between the kinds.
        cfg = _cfg()
        flows = multi_country.baseline_flows(cfg)
        # Volume identity at free trade: no diversion (t=0), so every cell
        # is exactly flow * (1 - magnitude). With a tariff present the
        # displaced pool grows by the volume cut and diversion adds back
        # part of it - that interaction is for the input-cost check below.
        tariffs = multi_country.initial_tariffs(cfg)
        base = multi_country.compute_outcomes(tariffs, cfg)
        for kind in ("supply_chain_disruption", "demand_slump"):
            out = multi_country.compute_outcomes(
                tariffs, cfg, shock={"kind": kind, "actor": None, "magnitude": 0.1})
            self.assertAlmostEqual(
                out["world_trade_volume"], 0.9 * base["world_trade_volume"], places=6, msg=kind)
            self.assertAlmostEqual(
                out["trade_flows"]["USA"]["ROW"]["energy"],
                0.9 * flows["USA"]["ROW"]["energy"], places=9, msg=kind)
        tariffs["USA"]["CHN"]["electronics"] = 0.25
        supply = multi_country.compute_outcomes(
            tariffs, cfg, shock={"kind": "supply_chain_disruption", "actor": None, "magnitude": 0.1})
        slump = multi_country.compute_outcomes(
            tariffs, cfg, shock={"kind": "demand_slump", "actor": None, "magnitude": 0.1})
        self.assertGreater(
            supply["countries"]["USA"]["imported_input_cost"],
            slump["countries"]["USA"]["imported_input_cost"])

    def test_currency_swing_hits_only_named_importer_and_unknown_kind_noop(self):
        # Why: currency_swing is importer-scoped (shock actor = importer);
        # an unknown kind must be a silent no-op in both factors, so a typo
        # in a scenario config degrades to free trade rather than a crash
        # or a wrong-signed price - pinned here as current contract.
        cfg = _cfg()
        flows = multi_country.baseline_flows(cfg)
        out = self._zero_outcomes(
            {"kind": "currency_swing", "actor": "USA", "magnitude": 0.08}, cfg)
        elasticity = float(cfg["trade_elasticity"])
        for s in flows["USA"]["CHN"]:
            self.assertAlmostEqual(
                out["trade_flows"]["USA"]["CHN"][s],
                flows["USA"]["CHN"][s] * 1.08 ** -elasticity, places=9)
            self.assertAlmostEqual(
                out["trade_flows"]["EU"]["CHN"][s], flows["EU"]["CHN"][s], places=9)
        noop = self._zero_outcomes({"kind": "mystery_kind", "actor": None, "magnitude": 0.5}, cfg)
        self.assertAlmostEqual(noop["world_trade_index"], 100.0, places=9)
        # Volume factor is floored at zero for magnitude > 1.
        floored = self._zero_outcomes(
            {"kind": "demand_slump", "actor": None, "magnitude": 1.5}, cfg)
        self.assertEqual(floored["world_trade_volume"], 0.0)

    def test_shock_lifecycle_duration_cooldown_and_seeded_replay(self):
        # Why: _advance_shock draws with a turn-seeded RNG, applies the
        # shock to that turn's outcomes, decrements after, then waits out
        # the cooldown before any redraw. With prob=1 and duration 2 /
        # cooldown 4 the shocked outcome turns are exactly turns 1-2,
        # quiet turns 3-6, next possible turn 7 - and the whole sequence
        # replays identically per seed (paired evaluation depends on it).
        cfg = _cfg(shocks=True)
        cfg["shocks"] = {
            "enabled": True, "probability_per_turn": 1.0, "cooldown_turns": 4,
            "kinds": {"commodity_price_spike": {"magnitude": 0.10, "duration_turns": 2}},
        }
        runs = []
        for _ in range(2):
            state = multi_country.initial_state(cfg)
            seen = []
            for _turn in range(7):
                _end(state, cfg)
                # 99.9 threshold: free-trade index is 100 up to float noise.
                seen.append(state["outcomes"]["world_trade_index"] < 99.9)
            runs.append(seen)
        self.assertEqual(runs[0], runs[1])
        self.assertEqual(runs[0], [True, True, False, False, False, False, True])


class TestRetaliateModes(unittest.TestCase):
    def _incoming(self, state, cfg):
        _end(state, cfg, {"CHN": [
            {"type": "raise_tariff", "partner": "USA", "sector": "electronics", "tier": "medium"},
            {"type": "raise_tariff", "partner": "USA", "sector": "energy", "tier": "medium"},
        ]})
        self.assertTrue(state["incoming_raises"]["CHN"]["USA"])

    def test_sector_matched_uses_tier_step_not_incoming_step(self):
        # Why: sector_matched retaliation raises only the chosen sector by
        # the chosen tier step (not the incoming step, unlike mirror).
        # Pinning the step source distinguishes the modes in outcomes even
        # when levels coincide at medium tier.
        cfg = _cfg()
        state, _ = _state(cfg)
        self._incoming(state, cfg)
        multi_country.apply_actions(state, {"USA": [
            {"type": "retaliate", "partner": "CHN", "sector": "electronics", "tier": "low"}]}, cfg)
        self.assertEqual(
            state["pending"]["USA"]["CHN"],
            {"electronics": float(cfg["tier_steps"]["low"])})

    def test_sector_matched_without_incoming_sector_queues_nothing(self):
        cfg = _cfg()
        state, _ = _state(cfg)
        self._incoming(state, cfg)
        multi_country.apply_actions(state, {"USA": [
            {"type": "retaliate", "partner": "CHN", "sector": "agri_food", "tier": "low"}]}, cfg)
        self.assertEqual(state.get("pending", {}), {})

    def test_broad_bundle_one_slot_many_cells_ceiling_cells_skipped(self):
        # Why: broad retaliate consumes ONE action slot but charges capital
        # per queued cell, skipping cells already at the ceiling. The slot
        # accounting lets an actor bundle + 3 singles under budget 4;
        # pinning both halves stops the bundle being priced as 5 slots or
        # as free.
        cfg = _cfg()
        state, _ = _state(cfg)
        self._incoming(state, cfg)
        ceiling = float(cfg["tariff_ceiling"])
        state["tariffs"]["USA"]["CHN"]["agri_food"] = ceiling
        mech_step = float(cfg["tier_steps"]["medium"])
        state["political_capital"]["USA"] = 100.0
        multi_country.apply_actions(state, {"USA": [
            {"type": "retaliate", "partner": "CHN", "sector": "broad", "tier": "medium"},
            {"type": "raise_tariff", "partner": "EU", "sector": "energy", "tier": "low"},
            {"type": "raise_tariff", "partner": "EU", "sector": "steel_metals", "tier": "low"},
            {"type": "raise_tariff", "partner": "JPN", "sector": "energy", "tier": "low"},
            {"type": "raise_tariff", "partner": "JPN", "sector": "steel_metals", "tier": "low"},
        ]}, cfg)
        pending = state["pending"]["USA"]
        broad_cells = {s: v for s, v in pending["CHN"].items()}
        self.assertEqual(len(broad_cells), 4)  # agri_food at ceiling skipped
        self.assertTrue(all(v == mech_step for v in broad_cells.values()))
        singles = sum(len(c) for p, c in pending.items() if p != "CHN")
        self.assertEqual(singles, 3)  # bundle used 1 of 4 slots; 4th single skipped
        mask = multi_country.build_mask(state, cfg, "USA")
        self.assertEqual(mask["action_budget_remaining"], 0)

    def test_incoming_raises_persist_until_next_end_turn_recompute(self):
        # Why: incoming_raises is snapshot data from the last completed
        # turn; queueing a retaliate does not consume it (mask stays true
        # within the turn), and a quiet next turn clears it. Agents that
        # retaliate twice in one turn hit the filter's seen-set, not a
        # cleared snapshot.
        cfg = _cfg()
        state, _ = _state(cfg)
        self._incoming(state, cfg)
        multi_country.apply_actions(state, {"USA": [
            {"type": "retaliate", "partner": "CHN", "sector": "mirror", "tier": "medium"},
            {"type": "retaliate", "partner": "CHN", "sector": "mirror", "tier": "medium"},
        ]}, cfg)
        self.assertEqual(len(state["pending"]["USA"]["CHN"]), 2)  # second bundle: seen-set no-op
        mask = multi_country.build_mask(state, cfg, "USA")
        self.assertTrue(mask["retaliate"]["CHN"]["mirror"])
        _end(state, cfg)  # applies retaliate raises; CHN raised nothing this turn
        mask = multi_country.build_mask(state, cfg, "USA")
        self.assertFalse(mask["retaliate"]["CHN"]["mirror"])


class TestBlocClampPrecedence(unittest.TestCase):
    def _clamp(self, cfg, level, membership=None):
        return multi_country._clamp_level(
            level, cfg, "USA", "CAN", "electronics", membership)

    def test_clamp_precedence_table(self):
        # Why: effective ceiling = max(pref_floor, min(global, MFN, bloc
        # internal)) - floor wins over every ceiling. Table-pin each
        # precedence step so a reordering (e.g. internal overriding MFN)
        # fails with the exact case named.
        membership = {"USA": "americas", "CAN": "americas"}
        cases = []
        cfg = _cfg()
        cases.append(("global only", cfg, None, 2.0, float(cfg["tariff_ceiling"])))
        cfg = _cfg(); cfg["mfn_ceiling"] = {"USA": {"CAN": {"electronics": 0.3}}}
        cases.append(("mfn below global", cfg, None, 2.0, 0.3))
        cfg = _cfg()
        cases.append(("bloc internal 0 both members", cfg, membership, 2.0, 0.0))
        cases.append(("single member: no internal", cfg, {"USA": "americas"}, 2.0,
                      float(cfg["tariff_ceiling"])))
        cfg = _cfg()
        for bloc in cfg["blocs"]:
            if bloc["id"] == "americas":
                bloc["internal_rate"] = "pref"
        cfg["pref_floor"] = {"USA": {"CAN": {"electronics": 0.1}}}
        cases.append(("internal pref uses floor", cfg, membership, 2.0, 0.1))
        cfg2 = copy.deepcopy(cfg); cfg2.pop("pref_floor")
        cases.append(("internal pref without floor is 0", cfg2, membership, 2.0, 0.0))
        cfg = _cfg()
        for bloc in cfg["blocs"]:
            if bloc["id"] == "americas":
                bloc["internal_rate"] = 0.2
        cfg["mfn_ceiling"] = {"USA": {"CAN": {"electronics": 0.05}}}
        cases.append(("mfn beats internal", cfg, membership, 2.0, 0.05))
        cfg = _cfg()
        cfg["mfn_ceiling"] = {"USA": {"CAN": {"electronics": 0.05}}}
        cfg["pref_floor"] = {"USA": {"CAN": {"electronics": 0.15}}}
        cases.append(("floor beats mfn ceiling", cfg, None, 2.0, 0.15))
        cases.append(("level below floor raised to floor", cfg, None, 0.0, 0.15))
        for label, c, mem, level, expected in cases:
            with self.subTest(label=label):
                self.assertAlmostEqual(self._clamp(c, level, mem), expected, places=12)

    def test_join_leave_capital_and_eligibility_filter(self):
        # Why: bloc actions charge immediately in the filter (not via
        # pending), and ineligible/unfunded joins are silent no-ops with
        # no charge - membership drives clamp ceilings, so a phantom join
        # would corrupt every intra-bloc cell that turn.
        cfg = _cfg()
        state, _ = _state(cfg)
        mech = multi_country._mech_cfg(cfg)
        state["political_capital"]["EU"] = 100.0  # EU not eligible for americas
        multi_country.apply_actions(state, {"EU": [
            {"type": "join_bloc", "partner": "americas"}]}, cfg)
        self.assertIsNone(state["membership"]["EU"])
        self.assertEqual(state["political_capital"]["EU"], 100.0)
        state["political_capital"]["USA"] = mech["bloc_join_cost"] - 1.0
        multi_country.apply_actions(state, {"USA": [
            {"type": "join_bloc", "partner": "americas"}]}, cfg)
        self.assertIsNone(state["membership"]["USA"])
        state["political_capital"]["USA"] = 100.0
        multi_country.apply_actions(state, {"USA": [
            {"type": "join_bloc", "partner": "americas"}]}, cfg)
        self.assertEqual(state["membership"]["USA"], "americas")
        self.assertEqual(state["bloc_since"]["USA"], state["turn"])
        self.assertAlmostEqual(
            state["political_capital"]["USA"], 100.0 - mech["bloc_join_cost"], places=9)
        # Leave by a non-member is a free no-op.
        multi_country.apply_actions(state, {"EU": [{"type": "leave_bloc"}]}, cfg)
        self.assertEqual(state["political_capital"]["EU"], 100.0)


class TestExportAndRemedyEdges(unittest.TestCase):
    def test_export_stacking_caps_at_embargo_and_lift_floors_at_zero(self):
        # Why: restrictions clamp to [0, 1] in the filter; imposing at the
        # cap or lifting at zero decodes to no change and is filtered
        # without charge. Revenue on an embargoed cell is exactly zero.
        cfg = _cfg()
        state, _ = _state(cfg)
        mech = multi_country._mech_cfg(cfg)
        steps = mech["export_steps"]
        for _ in range(4):
            multi_country.apply_actions(state, {"USA": [
                {"type": "impose_export_control", "partner": "CHN",
                 "sector": "electronics", "tier": "low"}]}, cfg)
        self.assertAlmostEqual(
            state["export_restrictions"]["USA"]["CHN"]["electronics"],
            min(1.0, 4 * steps["low"]), places=12)
        capital = state["political_capital"]["USA"]
        multi_country.apply_actions(state, {"USA": [
            {"type": "impose_export_control", "partner": "CHN",
             "sector": "electronics", "tier": "low"}]}, cfg)
        self.assertEqual(state["political_capital"]["USA"], capital)  # at cap: free no-op
        mask = multi_country.build_mask(state, cfg, "USA")
        self.assertFalse(mask["export_impose"]["CHN"]["electronics"]["low"])
        # Restrictions are exporter->importer: USA's controls bind CHN's
        # imports from USA, so the embargoed cell is CHN<-USA electronics.
        tariffs = multi_country.initial_tariffs(cfg)
        tariffs["CHN"]["USA"]["electronics"] = 0.5
        out = multi_country.compute_outcomes(
            tariffs, cfg, export_restrictions=state["export_restrictions"])
        self.assertEqual(out["countries"]["CHN"]["tariff_revenue"], 0.0)
        self.assertEqual(out["trade_flows"]["CHN"]["USA"]["electronics"], 0.0)

    def test_remedy_unlock_window_and_duty_lifetime(self):
        # Why: remedy unlocks at filing age >= delay AND residual pressure
        # >= threshold at action time; the duty then overlays effective
        # tariffs (base tariffs untouched) for exactly `duration` outcome
        # turns at half the tier cost. Trace pinned in findings: filed
        # turn 1, pressure decays 0.5/0.25/0.125, unlocks at turn 4.
        cfg = _cfg()
        state, _ = _state(cfg)
        mech = multi_country._mech_cfg(cfg)
        _end(state, cfg, {"USA": [
            {"type": "file_dispute", "partner": "CHN", "sector": "energy", "tier": "low"}]})
        _end(state, cfg)
        _end(state, cfg)
        self.assertEqual(state["turn"], 4)
        self.assertAlmostEqual(state["dispute_pressure"]["CHN"]["energy"],
                               mech["dispute_pressure"] * mech["dispute_decay"] ** 3, places=12)
        mask = multi_country.build_mask(state, cfg, "USA")
        self.assertTrue(mask["remedy"]["CHN"]["energy"]["medium"])
        capital = state["political_capital"]["USA"]
        _end(state, cfg, {"USA": [
            {"type": "apply_remedy", "partner": "CHN", "sector": "energy", "tier": "medium"}]})
        half_cost = float(cfg["political_capital"]["costs"]["medium"]) * mech["remedy_cost_factor"]
        # Capital: half cost charged in filter, then end_turn regen,
        # clamped at the cap (capital is at cap before the remedy).
        cap = float(cfg["political_capital"]["cap"])
        self.assertAlmostEqual(
            state["political_capital"]["USA"],
            min(cap, capital - half_cost + float(cfg["political_capital"]["regen_per_turn"])),
            places=9)
        self.assertEqual(state["tariffs"]["USA"]["CHN"]["energy"], 0.0)  # overlay only
        self.assertGreater(state["outcomes"]["countries"]["USA"]["tariff_revenue"], 0.0)
        for _ in range(mech["remedy_duration"] - 1):
            _end(state, cfg)
            self.assertGreater(
                state["outcomes"]["countries"]["USA"]["tariff_revenue"], 0.0)
        _end(state, cfg)
        self.assertEqual(state["outcomes"]["countries"]["USA"]["tariff_revenue"], 0.0)
        self.assertEqual(state.get("remedies"), {})

    def test_remedy_threshold_is_inclusive_and_age_required(self):
        # Why: _remedy_unlocked uses pressure >= threshold - 1e-12 and
        # filing age >= delay. Both halves pinned independently with
        # hand-built state so the (pressure AND age) conjunction cannot
        # silently become OR.
        cfg = _cfg()
        state, _ = _state(cfg)
        mech = multi_country._mech_cfg(cfg)
        state["turn"] = 10
        state["dispute_filings"] = [
            {"actor": "USA", "partner": "CHN", "sector": "energy", "turn": 1}]
        state["dispute_pressure"]["CHN"]["energy"] = mech["remedy_threshold"]
        mask = multi_country.build_mask(state, cfg, "USA")
        self.assertTrue(mask["remedy"]["CHN"]["energy"]["medium"])
        state["dispute_pressure"]["CHN"]["energy"] = mech["remedy_threshold"] - 0.01
        mask = multi_country.build_mask(state, cfg, "USA")
        self.assertFalse(mask["remedy"]["CHN"]["energy"]["medium"])
        state["dispute_pressure"]["CHN"]["energy"] = 1.0
        state["dispute_filings"][0]["turn"] = 9  # age 1 < delay 3
        mask = multi_country.build_mask(state, cfg, "USA")
        self.assertFalse(mask["remedy"]["CHN"]["energy"]["medium"])


class TestCapacityEdges(unittest.TestCase):
    def test_waterfill_corners(self):
        # Why: _waterfill is the 5.15 allocator; zero pool, zero weights,
        # and zero caps must conserve (placed + remaining == pool) without
        # division by zero, since sparse TRAINS matrices produce all three.
        placed, remaining = multi_country._waterfill(0.0, {"a": 1.0}, {"a": 1.0})
        self.assertEqual((placed, remaining), ({"a": 0.0}, 0.0))
        placed, remaining = multi_country._waterfill(10.0, {"a": 0.0, "b": 0.0}, {"a": 5.0, "b": 5.0})
        self.assertAlmostEqual(sum(placed.values()) + remaining, 10.0, places=12)
        self.assertTrue(all(v == 0.0 for v in placed.values()))
        placed, remaining = multi_country._waterfill(10.0, {"a": 1.0}, {"a": 0.0})
        self.assertEqual(placed["a"], 0.0)
        self.assertAlmostEqual(remaining, 10.0, places=12)
        # Capped recipient hands excess back to the uncapped one.
        placed, remaining = multi_country._waterfill(
            100.0, {"a": 1.0, "b": 1.0}, {"a": 10.0, "b": 1000.0})
        self.assertAlmostEqual(placed["a"], 10.0, places=9)
        self.assertAlmostEqual(placed["b"], 90.0, places=9)
        self.assertAlmostEqual(remaining, 0.0, places=9)

    def test_transshipment_disabled_means_unmet_not_delivered(self):
        # Why: transshipment.enabled=False in _capacity_cfg skips the
        # one-hop attempt entirely; leftover demand is unmet and nothing
        # is seized. Toggling the flag must not change placed volumes.
        cfg = _cfg()
        cfg["capacity"] = {"headroom_fraction": 0.01}
        cfg["transshipment"] = {"enabled": False, "premium": 0.1, "seizure_fraction": 0.25}
        tariffs = multi_country.initial_tariffs(cfg)
        tariffs["USA"]["CHN"]["electronics"] = 1.0
        out = multi_country.compute_outcomes(tariffs, cfg)
        usa = out["countries"]["USA"]
        self.assertGreater(usa["unmet_demand"], 0.0)
        self.assertEqual(usa["transshipped_volume"], 0.0)
        self.assertEqual(usa["seized_volume"], 0.0)

    def test_seizure_ratio_matches_configured_fraction(self):
        # Why: seized = seizure_fraction * attempted and delivered =
        # (1 - seizure) * attempted, so seized/transshipped must equal
        # s/(1-s) whenever transshipment actually runs. Pins the split
        # arithmetic independently of which recipients were chosen.
        cfg = _cfg()
        cfg["capacity"] = {"headroom_fraction": 0.01}
        cfg["transshipment"] = {"enabled": True, "premium": 0.1, "seizure_fraction": 0.25}
        tariffs = multi_country.initial_tariffs(cfg)
        tariffs["USA"]["CHN"]["electronics"] = 1.0
        out = multi_country.compute_outcomes(tariffs, cfg)
        usa = out["countries"]["USA"]
        self.assertGreater(usa["transshipped_volume"], 0.0)
        self.assertGreater(usa["seized_volume"], 0.0)
        s = 0.25
        self.assertAlmostEqual(usa["seized_volume"] / usa["transshipped_volume"],
                               s / (1.0 - s), places=9)

    def test_empty_capacity_block_matches_legacy_outcomes(self):
        # Why: cfg["capacity"] present-but-empty activates the capacity
        # path with default headroom 3.0 (no caps bind at shipped scale),
        # which must reproduce legacy outcomes - the v2->v3 migration
        # promise. A divergence here means the new path changed prices
        # even where nothing is capped.
        tariffs = multi_country.initial_tariffs(CFGstylized())
        tariffs["USA"]["CHN"]["electronics"] = 0.5
        legacy_cfg = _cfg()
        legacy_cfg.pop("capacity", None)
        legacy_cfg.pop("transshipment", None)
        legacy = multi_country.compute_outcomes(tariffs, legacy_cfg)
        capped_cfg = _cfg()
        capped_cfg["capacity"] = {}
        capped = multi_country.compute_outcomes(tariffs, capped_cfg)
        self.assertAlmostEqual(
            capped["world_trade_index"], legacy["world_trade_index"], places=9)
        for cid in legacy["countries"]:
            self.assertAlmostEqual(
                capped["countries"][cid]["welfare_change"],
                legacy["countries"][cid]["welfare_change"], places=6, msg=cid)


def CFGstylized():
    return _cfg()


if __name__ == "__main__":
    unittest.main()
