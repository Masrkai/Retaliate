"""KNOWN-LIMITATION tier: characterization tests (docs/testing.md).

These pin behaviour that is currently DOCUMENTED as limited, deferred, or
known-weak - they pass today on purpose. Each test states why the limited
behaviour is expected, where it is documented, and what milestone removes
it (registry IDs KNOWN-1.. in docs/testing.md). If one starts failing
because the limitation was fixed, update the roster note/docs and this
file together - that failure is the intended tripwire, not a regression.

Not endorsed, only pinned: where current behaviour looks wrong rather
than merely limited (KNOWN-4 missing-card bypass), the docstring says so.
"""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from tradewar.engine import multi_country

REPO = Path(__file__).resolve().parents[2]
REAL = REPO / "configs" / "world" / "real_world_2023.json"


def _validation_ok(result):
    return all(
        all(checks.values()) if isinstance(checks, dict) else checks
        for checks in result["validation"].values()
    )


class TestNashPassThroughBoundary(unittest.TestCase):
    def test_validation_holds_at_0_8_and_breaks_at_1_0(self):
        # KNOWN-1. Why expected: docs/tasks.md M7 - the sensitivity sweep
        # over docs/parameters.md section 5 ranges found Nash validation
        # predicates hold except at pass-through >= 0.9 (exporter absorption
        # vanishes, unilateral gains change shape). This pins the boundary
        # corners of that finding (0.8 shipped value vs 1.0 sweep extreme),
        # not the interior points. Removal: a Mechanics 5.8 revision that
        # restores the predicates at high pass-through, then docs update.
        from tradewar.benchmark import nash

        bench = nash.load_benchmark_config()
        base = nash.load_engine_config(bench)
        ok_at_shipped = {}
        for value in (0.8, 1.0):
            cfg = copy.deepcopy(base)
            cfg["pass_through"] = value
            ok_at_shipped[value] = _validation_ok(nash.solve(cfg, bench))
        self.assertTrue(ok_at_shipped[0.8], "validation must hold at shipped 0.8")
        self.assertFalse(ok_at_shipped[1.0], "KNOWN-1: expected to break at 1.0")


class TestDeferredCalibration(unittest.TestCase):
    def test_real_world_has_measured_flows_but_zero_starting_tariffs(self):
        # KNOWN-2. Why expected: M7 shipped BACI-measured baseline flows in
        # real_world_2023.json, but TRAINS tariff data is still deferred
        # (WITS account + licensing, docs/tasks.md M9), so the config
        # carries no baseline_tariffs matrix and initial_tariffs is all
        # zero - the stylized config stays the playable default (D8 gate
        # not met). Removal: TRAINS lands, matrix appears, D8 re-evaluated.
        cfg = multi_country.load_config(REAL)
        self.assertIn("baseline_flows_bn", cfg)
        tariffs = multi_country.initial_tariffs(cfg)
        for by_partner in tariffs.values():
            for by_sector in by_partner.values():
                self.assertTrue(all(v == 0.0 for v in by_sector.values()))

    def test_interim_global_parameters_are_pinned_starting_points(self):
        # KNOWN-5. Why expected: docs/parameters.md section 1 labels the
        # global pass-through/elasticity/input-share/diversion values as
        # interim starting points until the sector lock replaces them with
        # per-sector literature values. Pinning them here makes any drift
        # a deliberate parameters.md change, not a silent calibration edit.
        cfg = multi_country.load_config()
        self.assertEqual(cfg["pass_through"], 0.8)
        self.assertEqual(cfg["trade_elasticity"], 3.0)
        self.assertEqual(cfg["imported_input_share"], 0.3)
        self.assertEqual(cfg["domestic_diversion_share"], 0.4)


class TestSchemaAndCheckpointLimitation(unittest.TestCase):
    def test_world_config_schema_is_not_the_agent_schema(self):
        # KNOWN-6. Why expected: configs/world/*.json carry their own
        # "schema_version": 1 (world-config shape), while the agent/obs/
        # checkpoint schema is v3 (multi_country.SCHEMA_VERSION). Two
        # version fields, two meanings - pinned so a future bump of either
        # forces a docs/testing.md update instead of confusing readers.
        self.assertEqual(multi_country.SCHEMA_VERSION, 3)
        for name in ("stylized_world.json", "real_world_2023.json"):
            cfg = multi_country.load_config(REPO / "configs" / "world" / name)
            self.assertEqual(cfg["schema_version"], 1, name)

    def test_old_schema_checkpoint_rejected_under_current_schema(self):
        # KNOWN-4a. Why expected: schema bumps are breaking by design
        # (docs/training.md M8/M9: v1 checkpoints fail under v2, v2 under
        # v3) because action/obs shapes changed. A stale checkpoint must
        # fail loudly here, never load with silently mis-shaped heads.
        try:
            import numpy as np
        except ImportError:  # pragma: no cover - JAX/numpy is a declared dep
            self.skipTest("numpy not installed")
        from tradewar.training.policy import load_checkpoint, save_checkpoint

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ckpt.npz"
            save_checkpoint(path, {"w": np.asarray([1.0])}, {"schema_version": 2})
            with self.assertRaises(ValueError):
                load_checkpoint(path, expected_schema_version=multi_country.SCHEMA_VERSION)

    def test_missing_card_bypasses_schema_check_known_quirk(self):
        # KNOWN-4b. NOT endorsed - pinned current behaviour: load_checkpoint
        # only checks the card when a .card.json sidecar exists, so a
        # checkpoint whose card was deleted loads under any expected
        # version. Pinned so tightening this (requiring the card) becomes
        # a deliberate, visible change. Removal: require card + update here.
        try:
            import numpy as np
        except ImportError:  # pragma: no cover
            self.skipTest("numpy not installed")
        from tradewar.training.policy import load_checkpoint, save_checkpoint

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ckpt.npz"
            _, card_path = save_checkpoint(
                path, {"w": np.asarray([1.0])}, {"schema_version": 2}
            )
            card_path.unlink()
            loaded = load_checkpoint(path, expected_schema_version=999)
            self.assertIn("w", loaded)


class TestJaxPersistentFlowsRejection(unittest.TestCase):
    def test_jax_env_rejects_persistent_flows_flag(self):
        # KNOWN-3. Why expected: persistent flows are a Python-only opt-in
        # spike (cfg flag, docs/tasks.md M8, gate D6); the JAX env mirrors
        # the static oracle for training throughput and rejects the flag
        # at construction rather than silently training on static flows.
        # Removal: persistent dynamics ported to JAX (gate D6 revisited).
        try:
            from tradewar.envs.jax_env import JaxTradeWarEnv
        except ImportError:  # pragma: no cover
            self.skipTest("JAX not installed")
        cfg = multi_country.load_config()
        cfg["persistent_flows"] = True
        with self.assertRaises(ValueError):
            JaxTradeWarEnv(cfg, episode_length=5)


class TestLearnedPresetDisclosure(unittest.TestCase):
    def test_hard_preset_note_discloses_unrerun_league(self):
        # KNOWN-7. Why expected: the v3 league/exploiter rerun has not been
        # done (docs/training.md M9), yet v3_ppo ships as the Hard preset.
        # The roster note is required to say so (plus the measured numbers:
        # beats utility/hawk, loses to tit_for_tat/dove, max-tariff -0.535
        # not optimal - the do-nothing/passive near-optimality disclosure).
        # When the rerun happens, this test fails and forces a note update.
        roster = json.loads(
            (REPO / "configs" / "agents" / "classical_roster.json").read_text()
        )
        hard = roster["difficulty_presets"]["hard"]
        self.assertEqual(hard["core"], "learned")
        note = hard["note"]
        self.assertIn("League/exploiter rerun not yet done", note)
        self.assertIn("-0.535", note)
        self.assertIn("not optimal", note)


if __name__ == "__main__":
    unittest.main()
