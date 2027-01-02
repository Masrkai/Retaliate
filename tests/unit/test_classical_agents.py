"""Contract and behaviour tests for M2 classical agents (agent.md 7.6)."""
import copy
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from tradewar.agents import registry
from tradewar.agents.classical import dove, hawk, opportunist, tit_for_tat, utility
from tradewar.agents.registry import build_composition, load_roster
from tradewar.agents.schemas import make_context
from tradewar.engine import multi_country
from tradewar.game.controller import collect_actions, run_episode, build_contexts, make_rngs

CFG = multi_country.load_config()
ACTORS = multi_country.country_ids(CFG)
SECTORS = multi_country.sector_ids(CFG)
ROSTER = load_roster()
CORES = {
    "tit_for_tat": tit_for_tat,
    "hawk": hawk,
    "dove": dove,
    "utility": utility,
    "opportunist": opportunist,
}


def context_for(state, actor, core="utility", personality=None):
    composition = build_composition(ACTORS, ROSTER)
    entry = dict(composition[actor])
    entry["core"] = core
    if personality:
        entry["personality"] = {**entry["personality"], **personality}
    return make_context(
        actor,
        multi_country.build_observation(state, CFG, actor),
        multi_country.build_mask(state, CFG, actor),
        entry["personality"],
        SECTORS,
    )


def decide(core_fn, ctx, rng=None):
    rngs = {ctx["actor"]: rng} if rng is not None else {}
    return core_fn([ctx], rngs)[ctx["actor"]]


class TestRegistry(unittest.TestCase):
    def test_all_cores_registered_and_roster_valid(self):
        # The 5 classical cores must always be registered; the learned
        # core (M4) joins the registry whenever its module is imported,
        # so membership is asserted rather than exact equality.
        self.assertTrue(
            {"dove", "hawk", "opportunist", "tit_for_tat", "utility"}
            <= set(registry.core_names())
        )
        composition = build_composition(ACTORS, ROSTER)
        self.assertEqual(set(composition), set(ACTORS))
        for name in registry.core_names():
            registry.get_core(name)

    def test_difficulty_presets_swap_core_only(self):
        easy = build_composition(ACTORS, ROSTER, preset="easy")
        normal = build_composition(ACTORS, ROSTER, preset="normal")
        self.assertTrue(all(e["core"] == "dove" for e in easy.values()))
        self.assertTrue(all(e["core"] == "utility" for e in normal.values()))
        with self.assertRaises(ValueError):
            build_composition(ACTORS, ROSTER, preset="impossible")
        with self.assertRaises(ValueError):
            registry.get_core("neural")

    def test_schema_mismatch_fails_loudly(self):
        state = multi_country.initial_state(CFG)
        ctx = context_for(state, "USA")
        bad_mask = copy.deepcopy(ctx["mask"])
        bad_mask["schema_version"] = 999
        with self.assertRaises(ValueError):
            make_context("USA", ctx["observation"], bad_mask, {}, SECTORS)


class TestClassicalCores(unittest.TestCase):
    def test_tit_for_tat_mirrors_incoming(self):
        state = multi_country.initial_state(CFG)
        state["tariffs"]["CHN"]["USA"]["steel_metals"] = 0.2
        state["tariffs"]["USA"]["CHN"]["steel_metals"] = 0.15
        state["outcomes"] = multi_country.compute_outcomes(state["tariffs"], CFG)
        ctx = context_for(state, "USA", "tit_for_tat", {"retaliation_proportion": 0.9})
        actions = decide(tit_for_tat, ctx)
        self.assertEqual(len(actions), 1)
        self.assertEqual(actions[0]["type"], "raise_tariff")
        self.assertEqual(actions[0]["partner"], "CHN")
        self.assertEqual(actions[0]["sector"], "steel_metals")
        self.assertEqual(actions[0]["tier"], "low")

    def test_hawk_raises_on_imports(self):
        state = multi_country.initial_state(CFG)
        ctx = context_for(state, "USA", "hawk", {"aggression": 0.75})
        actions = decide(hawk, ctx)
        self.assertTrue(actions)
        self.assertTrue(all(a["type"] == "raise_tariff" for a in actions))
        self.assertTrue(any(a["partner"] == "CHN" for a in actions))

    def test_dove_cuts_and_only_heavily_retaliates(self):
        state = multi_country.initial_state(CFG)
        state["tariffs"]["USA"]["CHN"]["steel_metals"] = 0.3
        state["outcomes"] = multi_country.compute_outcomes(state["tariffs"], CFG)
        ctx = context_for(state, "USA", "dove")
        actions = decide(dove, ctx)
        self.assertTrue(actions)
        self.assertTrue(all(a["type"] == "cut_tariff" for a in actions))

        state2 = multi_country.initial_state(CFG)
        state2["tariffs"]["CHN"]["USA"]["electronics"] = 0.6
        state2["outcomes"] = multi_country.compute_outcomes(state2["tariffs"], CFG)
        ctx2 = context_for(state2, "USA", "dove")
        actions2 = decide(dove, ctx2)
        self.assertEqual(actions2[0]["type"], "raise_tariff")
        self.assertEqual(actions2[0]["tier"], "low")

    def test_utility_deterministic_with_seed(self):
        state = multi_country.initial_state(CFG)
        ctx = context_for(state, "USA", "utility")
        first = decide(utility, ctx, rng=random.Random(7))
        ctx2 = context_for(multi_country.initial_state(CFG), "USA", "utility")
        second = decide(utility, ctx2, rng=random.Random(7))
        self.assertEqual(first, second)

    def test_opportunist_only_on_third_party_war(self):
        state = multi_country.initial_state(CFG)
        ctx = context_for(state, "USA", "opportunist")
        # M9: with no diversion to capture, the opportunist shelters in
        # the first eligible bloc instead of doing nothing.
        idle = decide(opportunist, ctx)
        self.assertEqual(len(idle), 1)
        self.assertEqual(idle[0]["type"], "join_bloc")
        self.assertEqual(idle[0]["partner"], "americas")

        state["tariffs"]["EU"]["CHN"]["steel_metals"] = 0.3
        state["outcomes"] = multi_country.compute_outcomes(state["tariffs"], CFG)
        ctx2 = context_for(state, "USA", "opportunist")
        actions = decide(opportunist, ctx2)
        self.assertEqual(len(actions), 1)
        self.assertEqual(actions[0]["type"], "raise_tariff")
        self.assertEqual(actions[0]["partner"], "CHN")
        self.assertEqual(actions[0]["sector"], "steel_metals")

    def test_batch_invariance(self):
        state = multi_country.initial_state(CFG)
        state["tariffs"]["CHN"]["USA"]["energy"] = 0.3
        state["tariffs"]["USA"]["CHN"]["energy"] = 0.3
        state["outcomes"] = multi_country.compute_outcomes(state["tariffs"], CFG)
        ctx_usa = context_for(state, "USA", "tit_for_tat")
        ctx_chn = context_for(state, "CHN", "tit_for_tat")
        batched = tit_for_tat([ctx_usa, ctx_chn], {})
        self.assertEqual(batched["USA"], decide(tit_for_tat, ctx_usa))
        self.assertEqual(batched["CHN"], decide(tit_for_tat, ctx_chn))

    def test_no_leak_snapshot_isolation(self):
        state = multi_country.initial_state(CFG)
        state["tariffs"]["CHN"]["USA"]["steel_metals"] = 0.2
        state["outcomes"] = multi_country.compute_outcomes(state["tariffs"], CFG)
        ctx = context_for(state, "USA", "tit_for_tat", {"retaliation_proportion": 0.9})
        before = decide(tit_for_tat, ctx)
        # Mutating engine state after the observation was built must not
        # change the decision: the core saw only its observation snapshot.
        state["tariffs"]["CHN"]["USA"]["steel_metals"] = 0.0
        state["tariffs"]["USA"]["CHN"]["steel_metals"] = 0.9
        after = decide(tit_for_tat, ctx)
        self.assertEqual(before, after)
        self.assertTrue(before)

    def test_mask_respect_for_all_cores(self):
        states = []
        free = multi_country.initial_state(CFG)
        states.append(free)
        war = multi_country.initial_state(CFG)
        war["tariffs"]["USA"]["CHN"] = {s: 0.4 for s in SECTORS}
        war["tariffs"]["CHN"]["USA"] = {s: 0.4 for s in SECTORS}
        war["tariffs"]["EU"]["JPN"] = {s: 0.2 for s in SECTORS}
        war["outcomes"] = multi_country.compute_outcomes(war["tariffs"], CFG)
        states.append(war)
        for state in states:
            for core_name, core_fn in CORES.items():
                for actor in ACTORS:
                    ctx = context_for(state, actor, core_name)
                    actions = decide(core_fn, ctx, rng=random.Random(3))
                    self.assertLessEqual(
                        len([a for a in actions if a["type"] != "do_nothing"]),
                        ctx["mask"]["action_budget_remaining"],
                    )
                    for action in actions:
                        if action["type"] == "do_nothing":
                            continue
                        atype = action["type"]
                        if atype == "join_bloc":
                            self.assertTrue(
                                ctx["mask"]["join_bloc"][action["partner"]],
                                f"{core_name}/{actor} violated mask: {action}",
                            )
                            continue
                        if atype == "leave_bloc":
                            self.assertTrue(
                                ctx["mask"]["leave_bloc"],
                                f"{core_name}/{actor} violated mask: {action}",
                            )
                            continue
                        if atype == "retaliate":
                            entry = ctx["mask"]["retaliate"][action["partner"]]
                            if action["sector"] in ("mirror", "broad"):
                                ok = entry[action["sector"]]
                            else:
                                ok = entry["sector_matched"][action["sector"]]
                            self.assertTrue(ok, f"{core_name}/{actor} violated mask: {action}")
                            continue
                        if atype == "subsidize":
                            self.assertTrue(
                                ctx["mask"]["subsidize"][action["sector"]][action["tier"]],
                                f"{core_name}/{actor} violated mask: {action}",
                            )
                            continue
                        key = {
                            "raise_tariff": "raise",
                            "cut_tariff": "cut",
                            "propose_deal": "propose_deal",
                            "accept_deal": "accept_deal",
                            "grant_exemption": "exemption",
                            "file_dispute": "dispute",
                            "impose_export_control": "export_impose",
                            "lift_export_control": "export_lift",
                            "apply_remedy": "remedy",
                        }[atype]
                        entry = ctx["mask"][key][action["partner"]][action["sector"]]
                        self.assertTrue(
                            entry[action["tier"]],
                            f"{core_name}/{actor} violated mask: {action}",
                        )

    def test_swap_core_via_controller(self):
        state = multi_country.initial_state(CFG)
        for core_name in CORES:
            composition = {
                actor: {"core": core_name, "personality": {}}
                for actor in ACTORS
            }
            contexts = build_contexts(state, CFG, composition)
            actions = collect_actions(
                contexts, composition, make_rngs(CFG, 5, actors=ACTORS)
            )
            self.assertEqual(set(actions), set(ACTORS))


class TestTournament(unittest.TestCase):
    def test_default_roster_episode_deterministic_and_active(self):
        composition = build_composition(ACTORS, ROSTER)
        first = run_episode(CFG, composition, turns=8, seed=11)
        second = run_episode(CFG, composition, turns=8, seed=11)
        self.assertEqual(
            [t["world_trade_index"] for t in first["trajectory"]],
            [t["world_trade_index"] for t in second["trajectory"]],
        )
        self.assertEqual(len(first["trajectory"]), 8)
        self.assertLess(first["trajectory"][-1]["world_trade_index"], 100.0)
        self.assertGreater(
            max(t["average_tariff"]["CHN"] for t in first["trajectory"]), 0.0
        )
        for cid in ACTORS:
            self.assertGreaterEqual(first["final_state"]["approval"][cid], 0.0)
            self.assertLessEqual(first["final_state"]["approval"][cid], 100.0)


if __name__ == "__main__":
    unittest.main()
