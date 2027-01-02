"""HARD tier: config validation must fail loudly at load (docs/testing.md).

validate_config is the engine's contract boundary: the Godot bridge,
the JAX env, and the training stack all trust a loaded config without
re-checking. Every malformed matrix/block below must raise ValueError
before any game state exists. Covers the optional v2/v3 blocks whose
validation (multi_country.validate_config, tariff matrices, sector_params,
blocs, capacity) has no dedicated rejection tests yet; baseline_flows_bn
rejections live in test_multi_country_engine.py.
"""
import copy
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from tradewar.engine import multi_country

CFG = multi_country.load_config()


def mutated(**changes):
    cfg = copy.deepcopy(CFG)
    cfg.update(changes)
    return cfg


class TestTariffMatrixValidation(unittest.TestCase):
    """baseline_tariffs / mfn_ceiling / pref_floor share one validator."""

    def assertRejected(self, cfg, label):
        with self.subTest(label=label):
            with self.assertRaises(ValueError):
                multi_country.validate_config(cfg)

    def test_bad_cells_rejected_in_every_tariff_matrix(self):
        bad_matrices = {
            "unknown importer": {"XXX": {"CHN": {"energy": 0.1}}},
            "unknown exporter": {"USA": {"XXX": {"energy": 0.1}}},
            "self cell": {"USA": {"USA": {"energy": 0.1}}},
            "unknown sector": {"USA": {"CHN": {"unknown_sector": 0.1}}},
            "negative rate": {"USA": {"CHN": {"energy": -0.1}}},
            "NaN rate": {"USA": {"CHN": {"energy": float("nan")}}},
            "infinite rate": {"USA": {"CHN": {"energy": float("inf")}}},
        }
        for matrix_key in ("baseline_tariffs", "mfn_ceiling", "pref_floor"):
            for label, matrix in bad_matrices.items():
                self.assertRejected(mutated(**{matrix_key: matrix}), f"{matrix_key}: {label}")

    def test_non_dict_matrix_and_layers_rejected(self):
        self.assertRejected(mutated(baseline_tariffs=[0.1]), "matrix is a list")
        self.assertRejected(mutated(baseline_tariffs={"USA": 0.1}), "importer layer not a dict")
        self.assertRejected(
            mutated(baseline_tariffs={"USA": {"CHN": 0.1}}), "exporter layer not a dict"
        )

    def test_row_is_not_a_valid_tariff_matrix_exporter(self):
        # Why: tariff matrices index only the 8 modeled actors (ROW is a
        # passive aggregate with no tariff policy, Mechanics 5.4). ROW in
        # baseline_flows_bn is valid; ROW in a tariff matrix is a modelling
        # error and must be rejected, not silently zeroed.
        self.assertRejected(
            mutated(baseline_tariffs={"USA": {"ROW": {"energy": 0.1}}}), "ROW exporter"
        )

    def test_valid_sparse_matrix_accepted(self):
        cfg = mutated(baseline_tariffs={"USA": {"CHN": {"energy": 0.2}}})
        multi_country.validate_config(cfg)  # must not raise


class TestSectorParamsValidation(unittest.TestCase):
    def test_bad_sector_params_rejected(self):
        bad = {
            "unknown sector": {"unknown_sector": {"trade_elasticity": 3.0}},
            "negative value": {"energy": {"trade_elasticity": -1.0}},
            "NaN value": {"energy": {"pass_through": float("nan")}},
            "infinite value": {"energy": {"imported_input_share": math.inf}},
            "params not a dict": {"energy": 3.0},
        }
        for label, params in bad.items():
            with self.subTest(label=label):
                with self.assertRaises(ValueError):
                    multi_country.validate_config(mutated(sector_params=params))
        with self.assertRaises(ValueError):
            multi_country.validate_config(mutated(sector_params=[("energy", {})]))

    def test_per_sector_override_accepted_and_used(self):
        # Why: per-sector params are the sector-lock mechanism (Phase 5);
        # a valid override must validate AND change outcomes vs the global
        # value, otherwise the lock would silently do nothing.
        cfg = mutated(sector_params={"electronics": {"trade_elasticity": 8.0}})
        multi_country.validate_config(cfg)
        tariffs = multi_country.initial_tariffs(cfg)
        tariffs["USA"]["CHN"]["electronics"] = 0.25
        steep = multi_country.compute_outcomes(tariffs, cfg)
        flat = multi_country.compute_outcomes(tariffs, mutated())
        self.assertLess(steep["world_trade_index"], flat["world_trade_index"])


class TestBlocAndCapacityValidation(unittest.TestCase):
    def test_bad_blocs_rejected(self):
        bad_blocs = {
            "missing id": [{"name": "No id", "eligible": ["USA"]}],
            "duplicate id": [
                {"id": "b1", "eligible": ["USA"]},
                {"id": "b1", "eligible": ["CHN"]},
            ],
            "unknown eligible actor": [{"id": "b1", "eligible": ["XXX"]}],
            "negative internal rate": [{"id": "b1", "eligible": ["USA"], "internal_rate": -0.1}],
            "NaN internal rate": [
                {"id": "b1", "eligible": ["USA"], "internal_rate": float("nan")}
            ],
        }
        for label, blocs in bad_blocs.items():
            with self.subTest(label=label):
                with self.assertRaises(ValueError):
                    multi_country.validate_config(mutated(blocs=blocs))

    def test_pref_internal_rate_accepted(self):
        # Why: "pref" is the documented sentinel meaning the bloc internal
        # rate follows each cell's pref_floor - the one non-numeric rate
        # the validator must accept.
        cfg = mutated(blocs=[{"id": "b1", "eligible": ["USA", "CAN"], "internal_rate": "pref"}])
        multi_country.validate_config(cfg)

    def test_non_dict_capacity_blocks_rejected(self):
        for key in ("capacity", "transshipment"):
            with self.subTest(block=key):
                with self.assertRaises(ValueError):
                    multi_country.validate_config(mutated(**{key: 3.0}))


class TestCountryShapeValidation(unittest.TestCase):
    def test_duplicate_country_ids_rejected(self):
        cfg = copy.deepcopy(CFG)
        cfg["countries"].append(copy.deepcopy(cfg["countries"][0]))
        with self.assertRaises(ValueError):
            multi_country.validate_config(cfg)

    def test_share_sums_must_be_one(self):
        # Why: output_share/export_mix/import_shares are probability-like
        # weights over sectors/origins; a sum != 1 silently rescales GDP or
        # openness. USA is checked in test_engine_invariants for the legacy
        # derivation; here the validator itself must reject every drift.
        for field in ("output_share", "export_mix"):
            cfg = copy.deepcopy(CFG)
            sector = next(iter(cfg["countries"][0][field]))
            cfg["countries"][0][field][sector] += 0.05
            with self.subTest(field=field), self.assertRaises(ValueError):
                multi_country.validate_config(cfg)
        cfg = copy.deepcopy(CFG)
        cfg["countries"][0]["import_shares"]["ROW"] += 0.05
        with self.assertRaises(ValueError):
            multi_country.validate_config(cfg)

    def test_missing_sector_and_unknown_importer_rejected(self):
        cfg = copy.deepcopy(CFG)
        del cfg["countries"][0]["output_share"]["energy"]
        with self.assertRaises(ValueError):
            multi_country.validate_config(cfg)
        cfg = copy.deepcopy(CFG)
        cfg["countries"][0]["import_shares"] = {"XXX": 0.5, "ROW": 0.5}
        with self.assertRaises(ValueError):
            multi_country.validate_config(cfg)

    def test_optional_blocks_absent_is_valid_v2_behaviour(self):
        # Why: capacity/transshipment/blocs/tariff matrices are opt-in
        # (their absence must reproduce pre-v3 behaviour, Mechanics 5.15
        # legacy path) - guards against a validator that accidentally
        # requires v3 blocks in every config.
        cfg = copy.deepcopy(CFG)
        for key in ("capacity", "transshipment", "blocs", "baseline_tariffs",
                    "mfn_ceiling", "pref_floor", "sector_params", "baseline_flows_bn"):
            cfg.pop(key, None)
        multi_country.validate_config(cfg)


if __name__ == "__main__":
    unittest.main()
