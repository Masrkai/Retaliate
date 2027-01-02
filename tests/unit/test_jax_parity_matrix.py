"""HARD tier (round 2): Python/JAX parity matrix for v2/v3 mechanics.

test_jax_env.py pins outcome algebra, tariff multiturn steps, and mask
kinds 0-6; test_v2_mechanics/test_v3_mechanics pin forced shocks, deal
steps, bloc/export/retaliate-mirror steps, and capacity outcomes. This
file extends the matrix to the sequences and mask kinds not yet compared:

- remedy unlock/duty lifetime and dispute-pressure decay as step sequences;
- subsidy boost/remaining/reserves over its full window;
- bloc join/leave/cooldown and export impose/lift as step sequences;
- retaliate sector-matched and broad modes, including bundle slot budget
  interaction (broad + singles under budget 4);
- both-sides deal breach credibility;
- v3 mask kinds (join/leave, export impose/lift, retaliate modes, remedy)
  against the Python oracle mask, incl. the retaliate capital/ceiling
  legality both engines now share;
- generated-shock status: draw sequences are env-specific by design
  (forced-shock equivalence lives in test_v2_mechanics), so here only
  validity/one-at-a-time/finiteness are asserted;
- one long gated all-kinds random sequence (RETALIATE_LONG_TESTS=1).

Any divergence found here is a parity bug: the JAX env is the training
mirror of the Python oracle, so state fields must agree turn by turn.
"""
import copy
import os
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

try:
    import jax
    import numpy as np
except ImportError:  # pragma: no cover - JAX is a declared dependency
    jax = None
    np = None

from tradewar.engine import multi_country

LONG_TESTS = os.environ.get("RETALIATE_LONG_TESTS") == "1"


def _cfg():
    cfg = copy.deepcopy(multi_country.load_config())
    cfg["shocks"] = dict(cfg.get("shocks") or {}, enabled=False)
    return cfg


@unittest.skipUnless(jax is not None, "JAX not installed")
class TestJaxParityMatrix(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tradewar.envs.jax_env import JaxTradeWarEnv

        cls.cfg = _cfg()
        cls.env = JaxTradeWarEnv(cls.cfg, episode_length=40)
        cls.key = jax.random.PRNGKey(3)

    def assert_close(self, got, want, msg=""):
        np.testing.assert_allclose(
            np.asarray(got, dtype=float), np.asarray(want, dtype=float),
            rtol=1e-9, atol=1e-7, err_msg=msg)

    def _oracle_tariffs(self, oracle):
        return np.array([
            [[oracle["tariffs"][i][j][s] for s in self.env.sector_ids]
             for j in self.env.actor_ids]
            for i in self.env.actor_ids])

    def _run_both(self, turns, jax_state=None, oracle=None):
        """Step both engines through dict-action turns, comparing core state."""
        if jax_state is None:
            jax_state = self.env.reset(self.key)
        if oracle is None:
            oracle = multi_country.initial_state(self.cfg)
        rewards = []
        for turn_no, actions in enumerate(turns, start=1):
            with self.subTest(turn=turn_no):
                jax_state, _obs, reward, _done, _info = self.env.step(
                    jax_state, self.env.actions_from_dicts(actions))
                multi_country.end_turn(oracle, {}, self.cfg, agent_actions=actions)
                rewards.append(np.asarray(reward, dtype=float))
                self.assert_close(jax_state.tariffs, self._oracle_tariffs(oracle), "tariffs")
                for idx, cid in enumerate(self.env.actor_ids):
                    self.assert_close(jax_state.approval[idx], oracle["approval"][cid], f"{cid}.approval")
                    self.assert_close(jax_state.capital[idx],
                                      oracle["political_capital"][cid], f"{cid}.capital")
                    self.assert_close(jax_state.reserves[idx], oracle["reserves"][cid], f"{cid}.reserves")
                    self.assert_close(
                        reward[idx],
                        oracle["outcomes"]["countries"][cid]["reward_equal_weight"],
                        f"{cid}.reward")
        return jax_state, oracle, rewards

    def _idx(self, cid):
        return self.env.actor_ids.index(cid)

    def _sidx(self, sector):
        return self.env.sector_ids.index(sector)

    def test_remedy_and_dispute_decay_sequence(self):
        turns = [
            {"USA": [{"type": "file_dispute", "partner": "CHN", "sector": "energy", "tier": "low"}]},
            {},
            {},
            {"USA": [{"type": "apply_remedy", "partner": "CHN", "sector": "energy", "tier": "medium"}]},
            {}, {}, {}, {},
        ]
        jax_state, oracle, _rewards = self._run_both(turns)
        ui, ci, si = self._idx("USA"), self._idx("CHN"), self._sidx("energy")
        self.assert_close(jax_state.dispute_pressure[ci, si],
                          oracle["dispute_pressure"]["CHN"]["energy"])
        self.assert_close(jax_state.remedy_level[ui, ci, si], -1.0)  # expired by now
        self.assertEqual(int(jax_state.remedy_remaining[ui, ci, si]), 0)
        self.assertEqual(oracle.get("remedies"), {})

    def test_remedy_state_mid_window_matches(self):
        turns = [
            {"USA": [{"type": "file_dispute", "partner": "CHN", "sector": "energy", "tier": "low"}]},
            {}, {},
            {"USA": [{"type": "apply_remedy", "partner": "CHN", "sector": "energy", "tier": "medium"}]},
        ]
        jax_state, oracle, rewards = self._run_both(turns)
        ui, ci, si = self._idx("USA"), self._idx("CHN"), self._sidx("energy")
        entry = oracle["remedies"]["USA"]["CHN"]["energy"]
        self.assert_close(jax_state.remedy_level[ui, ci, si], entry["level"])
        self.assertEqual(int(jax_state.remedy_remaining[ui, ci, si]), entry["remaining"])
        # Duty revenue is in both rewards this turn (overlay, tariffs still 0).
        self.assertEqual(oracle["tariffs"]["USA"]["CHN"]["energy"], 0.0)
        self.assertGreater(rewards[-1][ui], -10.0)  # sanity: finite, computed

    def test_subsidy_window_and_reserves_parity(self):
        jax_state = self.env.reset(self.key)._replace(
            reserves=np.full((8,), 20_000.0, dtype=np.float64))
        oracle = multi_country.initial_state(self.cfg)
        for cid in oracle["reserves"]:
            oracle["reserves"][cid] = 20_000.0
        turns = [{"USA": [{"type": "subsidize", "sector": "energy", "tier": "low"}]}]
        turns += [{} for _ in range(5)]
        ui, si = self._idx("USA"), self._sidx("energy")
        mech = multi_country._mech_cfg(self.cfg)
        for turn_no, actions in enumerate(turns, start=1):
            jax_state, oracle, _ = self._run_both(
                [actions], jax_state=jax_state, oracle=oracle)
            entry = (oracle.get("subsidies") or {}).get("USA", {}).get("energy")
            want_remaining = entry["remaining"] if entry else 0
            want_boost = entry["boost"] if entry else 0.0
            with self.subTest(turn=turn_no):
                self.assertEqual(int(jax_state.subsidy_remaining[ui, si]), want_remaining)
                self.assert_close(jax_state.subsidy_boost[ui, si], want_boost)
        self.assertEqual(want_remaining, 0)  # window fully expired in both

    def test_bloc_leave_cooldown_and_export_lift_sequence(self):
        turns = [
            {"USA": [{"type": "join_bloc", "partner": "americas"}],
             "CAN": [{"type": "join_bloc", "partner": "americas"}]},
            {"USA": [{"type": "impose_export_control", "partner": "CHN",
                      "sector": "electronics", "tier": "medium"}]},
            {"USA": [{"type": "lift_export_control", "partner": "CHN",
                      "sector": "electronics", "tier": "low"}]},
            {"USA": [{"type": "leave_bloc"}]},
            {"USA": [{"type": "join_bloc", "partner": "americas"}]},  # cooldown: blocked
        ]
        jax_state, oracle, _ = self._run_both(turns)
        ui, ci, si = self._idx("USA"), self._idx("CHN"), self._sidx("electronics")
        self.assertEqual(int(jax_state.bloc_id[ui]), -1)
        self.assertIsNone(oracle["membership"]["USA"])
        self.assertEqual(int(jax_state.bloc_cooldown_until[ui]),
                         int(oracle["bloc_cooldown_until"]["USA"]))
        want_restrict = oracle["export_restrictions"]["USA"]["CHN"]["electronics"]
        self.assert_close(jax_state.export_restrict[ui, ci, si], want_restrict)

    def test_retaliate_modes_match_oracle(self):
        base_turns = [{"CHN": [
            {"type": "raise_tariff", "partner": "USA", "sector": "electronics", "tier": "medium"},
            {"type": "raise_tariff", "partner": "USA", "sector": "energy", "tier": "medium"},
        ]}]
        for mode, sector in (("mirror", "mirror"), ("broad", "broad"),
                             ("sector_matched", "electronics")):
            with self.subTest(mode=mode):
                turns = base_turns + [{"USA": [
                    {"type": "retaliate", "partner": "CHN", "sector": sector, "tier": "medium"}]}]
                self._run_both(turns)

    def test_broad_bundle_slot_budget_matches_oracle(self):
        # Why: bundle = 1 slot + per-cell capital in BOTH engines (Python
        # BUG-3 fix). Dict lists are truncated to K=4 slots by
        # actions_from_dicts, so broad + 4 singles keeps broad + 3 singles
        # in both engines.
        turns = [
            {"CHN": [{"type": "raise_tariff", "partner": "USA",
                      "sector": "electronics", "tier": "medium"}]},
            {"USA": [
                {"type": "retaliate", "partner": "CHN", "sector": "broad", "tier": "low"},
                {"type": "raise_tariff", "partner": "EU", "sector": "energy", "tier": "low"},
                {"type": "raise_tariff", "partner": "EU", "sector": "steel_metals", "tier": "low"},
                {"type": "raise_tariff", "partner": "JPN", "sector": "energy", "tier": "low"},
                {"type": "raise_tariff", "partner": "JPN", "sector": "steel_metals", "tier": "low"},
            ]},
        ]
        _jax_state, oracle, _ = self._run_both(turns)
        usa_pending_applied = oracle["tariffs"]["USA"]
        self.assertGreater(usa_pending_applied["CHN"]["electronics"], 0.0)  # bundle queued low step
        self.assertGreater(usa_pending_applied["EU"]["energy"], 0.0)
        self.assertEqual(usa_pending_applied["JPN"]["steel_metals"], 0.0)  # 4th single over budget

    def test_both_sides_breach_credibility_parity(self):
        for cid in list(multi_country.country_ids(self.cfg)):
            pass  # initial credibility defaults come from _mech_cfg in both
        turns = [
            {"USA": [{"type": "raise_tariff", "partner": "CHN", "sector": "electronics", "tier": "high"}],
             "CHN": [{"type": "raise_tariff", "partner": "USA", "sector": "electronics", "tier": "high"}]},
            {"USA": [{"type": "propose_deal", "partner": "CHN", "sector": "electronics", "tier": "low"}]},
            {"CHN": [{"type": "accept_deal", "partner": "USA", "sector": "electronics", "tier": "low"}]},
            {"USA": [{"type": "raise_tariff", "partner": "CHN", "sector": "electronics", "tier": "high"}],
             "CHN": [{"type": "raise_tariff", "partner": "USA", "sector": "electronics", "tier": "high"}]},
        ]
        jax_state, oracle, _ = self._run_both(turns)
        ui, ci = self._idx("USA"), self._idx("CHN")
        want = multi_country._credibility(oracle, self.cfg, "USA", "CHN")
        self.assert_close(jax_state.credibility[ui, ci], want)
        self.assert_close(jax_state.credibility[ci, ui], want)
        self.assertEqual(oracle["deals"], [])

    def test_v3_mask_kinds_match_oracle(self):
        # Non-trivial v3 state in both engines: USA in americas, export
        # restriction USA->CHN electronics, CHN incoming raise on USA
        # electronics last turn, aged USA dispute on CHN energy.
        jax_state = self.env.reset(self.key)
        oracle = multi_country.initial_state(self.cfg)
        bloc = np.asarray(jax_state.bloc_id).copy(); bloc[0] = 0
        restrict = np.asarray(jax_state.export_restrict).copy()
        restrict[0, 1, self._sidx("electronics")] = 0.5
        last_dir = np.asarray(jax_state.last_dir).copy()
        last_turn = np.asarray(jax_state.last_dir_turn).copy()
        last_dir[1, 0, self._sidx("electronics")] = 1
        last_turn[1, 0, self._sidx("electronics")] = 9
        filed = np.asarray(jax_state.dispute_filed_turn).copy()
        filed[0, 1, self._sidx("energy")] = 1
        pressure = np.asarray(jax_state.dispute_pressure).copy()
        pressure[1, self._sidx("energy")] = 1.0
        jax_state = jax_state._replace(
            bloc_id=bloc, export_restrict=restrict, last_dir=last_dir,
            last_dir_turn=last_turn, dispute_filed_turn=filed,
            dispute_pressure=pressure, turn=np.array(10))
        oracle["membership"]["USA"] = "americas"
        oracle["export_restrictions"] = {"USA": {"CHN": {"electronics": 0.5}}}
        oracle["incoming_raises"] = {"CHN": {"USA": {"electronics": 0.15}}}
        oracle["dispute_filings"] = [
            {"actor": "USA", "partner": "CHN", "sector": "energy", "turn": 1}]
        oracle["dispute_pressure"]["CHN"]["energy"] = 1.0
        oracle["turn"] = 10

        got = np.asarray(self.env.build_mask(jax_state)["mask"])
        tiers = ("low", "medium", "high")
        for actor in ("USA", "MEX"):
            i = self._idx(actor)
            want = multi_country.build_mask(oracle, self.cfg, actor)
            with self.subTest(actor=actor):
                self.assertEqual(bool(got[i, 8, i, 0, 0]), want["leave_bloc"], "leave")
                for b_idx, bloc_id in enumerate(self.env.bloc_ids):
                    for t_idx in range(3):
                        self.assertEqual(
                            bool(got[i, 7, b_idx, 0, t_idx]),
                            want["join_bloc"][bloc_id], f"join {bloc_id}")
                for j, partner in enumerate(self.env.actor_ids):
                    if partner == actor:
                        continue
                    for k, sector in enumerate(self.env.sector_ids):
                        for t_idx, tier in enumerate(tiers):
                            self.assertEqual(
                                bool(got[i, 9, j, k, t_idx]),
                                want["export_impose"][partner][sector][tier],
                                f"impose {partner} {sector} {tier}")
                            self.assertEqual(
                                bool(got[i, 10, j, k, t_idx]),
                                want["export_lift"][partner][sector][tier],
                                f"lift {partner} {sector} {tier}")
                            self.assertEqual(
                                bool(got[i, 14, j, k, t_idx]),
                                want["remedy"][partner][sector][tier],
                                f"remedy {partner} {sector} {tier}")
                            self.assertEqual(
                                bool(got[i, 12, j, k, t_idx]),
                                want["retaliate"][partner]["sector_matched"][sector],
                                f"ret_sector {partner} {sector} {tier}")
                    # Mirror/broad are per-partner booleans in the Python
                    # mask, per-sector in JAX: compare the any-sector view.
                    self.assertEqual(
                        bool(got[i, 11, j].any()), want["retaliate"][partner]["mirror"],
                        f"mirror any {partner}")
                    self.assertEqual(
                        bool(got[i, 13, j].any()), want["retaliate"][partner]["broad"],
                        f"broad any {partner}")

    def test_generated_shocks_are_valid_and_finite(self):
        # Status pin: generated shock sequences are env-specific by design
        # (Python draws by cfg seed + turn; JAX draws from its PRNG key),
        # so parity covers FORCED shocks (test_v2_mechanics) while here we
        # assert the generated lifecycle stays valid: kinds in range,
        # configured magnitude when active, finite rewards.
        from tradewar.envs.jax_env import JaxTradeWarEnv

        cfg = _cfg()
        cfg["shocks"] = {
            "enabled": True, "probability_per_turn": 1.0, "cooldown_turns": 4,
            "kinds": {"commodity_price_spike": {"magnitude": 0.10, "duration_turns": 2}},
        }
        env = JaxTradeWarEnv(cfg, episode_length=12)
        state = env.reset(jax.random.PRNGKey(5))
        active_turns = 0
        for _ in range(10):
            state, _obs, reward, _done, _info = env.step(state, env.zero_actions())
            self.assertTrue(np.all(np.isfinite(np.asarray(reward, dtype=float))))
            kind = int(state.shock_kind)
            self.assertGreaterEqual(kind, 0)
            self.assertLessEqual(kind, 4)
            if kind != 0:
                active_turns += 1
                self.assert_close(state.shock_magnitude, 0.10)
                self.assertGreaterEqual(int(state.shock_remaining), 0)
        self.assertGreater(active_turns, 0)  # prob=1 must draw within 10 turns

    @unittest.skipUnless(LONG_TESTS, "long JAX parity sequence; set RETALIATE_LONG_TESTS=1")
    def test_long_random_all_kinds_step_parity(self):
        # Long gated sequence: 30 turns of seeded random dict actions
        # (<=4 slots/actor, the actions_from_dicts contract) across all
        # kinds, comparing core state every turn. Catches drift in the
        # less-used kind paths (accept/remedy/lift/leave) that short
        # sequences miss.
        rng = random.Random(2027)
        actors = self.env.actor_ids
        sectors = self.env.sector_ids
        kinds = ("raise_tariff", "cut_tariff", "propose_deal", "accept_deal",
                 "grant_exemption", "file_dispute", "subsidize", "join_bloc",
                 "leave_bloc", "impose_export_control", "lift_export_control",
                 "apply_remedy", "retaliate")

        def rand_action(actor):
            kind = rng.choice(kinds)
            partner = rng.choice([a for a in actors if a != actor])
            sector = rng.choice(sectors)
            tier = rng.choice(("low", "medium", "high"))
            if kind == "join_bloc":
                return {"type": kind, "partner": rng.choice(list(self.env.bloc_ids))}
            if kind == "leave_bloc":
                return {"type": kind}
            if kind == "subsidize":
                return {"type": kind, "sector": sector, "tier": tier}
            if kind == "retaliate":
                return {"type": kind, "partner": partner,
                        "sector": rng.choice(["mirror", "broad"] + list(sectors)), "tier": tier}
            return {"type": kind, "partner": partner, "sector": sector, "tier": tier}

        turns = []
        for _ in range(30):
            turn = {}
            for actor in actors:
                chosen = [rand_action(actor) for _ in range(rng.randrange(0, 5))]
                if chosen:
                    turn[actor] = chosen
            turns.append(turn)
        # Fund reserves identically in both engines so subsidies can fire.
        jax_state = self.env.reset(self.key)._replace(
            reserves=np.full((8,), 20_000.0, dtype=np.float64))
        oracle = multi_country.initial_state(self.cfg)
        for cid in oracle["reserves"]:
            oracle["reserves"][cid] = 20_000.0
        self._run_both(turns, jax_state=jax_state, oracle=oracle)


if __name__ == "__main__":
    unittest.main()
