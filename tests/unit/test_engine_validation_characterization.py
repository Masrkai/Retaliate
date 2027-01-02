"""HARD tier (rounds 2-3): validation boundary and exception types.

test_engine_validation.py pins the structural rejections validate_config
performs on tariff matrices, sector params, blocs, and country shapes.
This file pins the rest of the contract:

- structural rejections (duplicate/empty ids, missing sectors, NaN
  flows, row_export_mix sum and sector coverage);
- exception TYPES at the boundary (KeyError for missing top-level
  structural keys, ValueError for malformed semantic values,
  JSONDecodeError/FileNotFoundError from load_config);
- semantic ranges (round 3, KNOWN-8 removal): GDP/openness signs,
  share/lobbying entries, pass-through in [0, 1], positive elasticity,
  tier-step shape, capital/approval/reward ranges, shock/capacity/
  transshipment numbers, bloc eligible duplicates and rate range,
  tariff-matrix orderings, self import shares, unknown sector_params
  keys, and bool/string numerics. Round 2 pinned these as acceptances;
  round 3 flips them to rejections after dry-running shipped configs.
"""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from tradewar.engine import multi_country

BASE = multi_country.load_config()


def mutated(**changes):
    cfg = copy.deepcopy(BASE)
    cfg.update(changes)
    return cfg


class TestRemainingRejections(unittest.TestCase):
    def assertRejected(self, cfg, label):
        with self.subTest(label=label):
            with self.assertRaises(ValueError):
                multi_country.validate_config(cfg)

    def test_duplicate_and_empty_id_lists_rejected(self):
        cfg = copy.deepcopy(BASE)
        cfg["sectors"].append(dict(cfg["sectors"][0]))
        self.assertRejected(cfg, "duplicate sector id")
        self.assertRejected(mutated(countries=[]), "empty countries")
        self.assertRejected(mutated(sectors=[]), "empty sectors")

    def test_missing_lobbying_or_export_mix_sector_rejected(self):
        # Why: the missing-sector loop covers output_share, export_mix AND
        # lobbying; round 1 checked output_share only. Lobbying drives the
        # employment signal, so a missing sector there must fail at load.
        for field in ("export_mix", "lobbying"):
            cfg = copy.deepcopy(BASE)
            del cfg["countries"][0][field]["energy"]
            self.assertRejected(cfg, f"missing {field}[energy]")

    def test_row_export_mix_sum_enforced(self):
        cfg = copy.deepcopy(BASE)
        sector = next(iter(cfg["row_export_mix"]))
        cfg["row_export_mix"][sector] += 0.05
        self.assertRejected(cfg, "row_export_mix sum != 1")

    def test_baseline_flows_bn_nonfinite_and_layer_shapes_rejected(self):
        bad = {
            "NaN value": {"USA": {"CAN": {"energy": float("nan")}}},
            "infinite value": {"USA": {"CAN": {"energy": float("inf")}}},
            "importer not dict": {"USA": 1.0},
            "sector layer not dict": {"USA": {"CAN": 1.0}},
            "ROW as importer": {"ROW": {"CAN": {"energy": 1.0}}},
            "matrix not dict": [("USA", {})],
        }
        for label, matrix in bad.items():
            self.assertRejected(mutated(baseline_flows_bn=matrix), label)

    def test_missing_top_level_keys_raise_keyerror_not_valueerror(self):
        # Why: callers (file protocol) translate ValueError into handled
        # error responses; a missing top-level key currently escapes as
        # KeyError. Pinning the type makes any future wrapping (or a new
        # required key) a deliberate contract change.
        for key in ("countries", "sectors", "row_export_mix"):
            cfg = copy.deepcopy(BASE)
            del cfg[key]
            with self.subTest(key=key), self.assertRaises(KeyError):
                multi_country.validate_config(cfg)
        # tariff_ceiling (round 3, KNOWN-8): now a required global -
        # its absence is a ValueError at load, not a deferred KeyError
        # at first clamp.
        cfg = copy.deepcopy(BASE)
        del cfg["tariff_ceiling"]
        with self.assertRaises(ValueError):
            multi_country.validate_config(cfg)

    def test_load_config_io_errors_keep_their_types(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.json"
            bad.write_text("{ not json")
            with self.assertRaises(json.JSONDecodeError):
                multi_country.load_config(bad)
            with self.assertRaises(FileNotFoundError):
                multi_country.load_config(Path(tmp) / "missing.json")


class TestSemanticRangesEnforced(unittest.TestCase):
    # Round 3 (KNOWN-8 removal): the acceptances pinned here in round 2
    # are now rejections at load. Each flip is deliberate and the shipped
    # configs were dry-run against every range before landing.
    def assertRejected(self, cfg, label):
        with self.subTest(label=label):
            with self.assertRaises(ValueError):
                multi_country.validate_config(cfg)

    def assertAccepted(self, cfg, label):
        with self.subTest(label=label):
            multi_country.validate_config(cfg)  # must not raise

    def test_country_numeric_ranges_enforced(self):
        # GDP must be positive, openness non-negative, share entries
        # non-negative even when they sum to 1.
        cfg = copy.deepcopy(BASE)
        cfg["countries"][0]["gdp"] = -5.0
        self.assertRejected(cfg, "negative gdp")
        cfg = copy.deepcopy(BASE)
        cfg["countries"][0]["openness"] = -0.1
        self.assertRejected(cfg, "negative openness")
        cfg = copy.deepcopy(BASE)
        sector = next(iter(cfg["countries"][0]["output_share"]))
        other = [s for s in cfg["countries"][0]["output_share"] if s != sector][0]
        cfg["countries"][0]["output_share"][sector] += 0.1
        cfg["countries"][0]["output_share"][other] -= 0.1  # negative entry, sum still 1
        self.assertLess(cfg["countries"][0]["output_share"][other], 0.0)
        self.assertRejected(cfg, "negative output_share entry")
        # Gross openness above 1 stays legal: openness is trade/GDP, not
        # a share, so no upper bound is imposed.
        cfg = copy.deepcopy(BASE)
        cfg["countries"][0]["openness"] = 5.0
        self.assertAccepted(cfg, "openness > 1 (gross, unbounded)")

    def test_global_physics_ranges_enforced(self):
        # Pass-through is a fraction in [0, 1]; elasticity must be
        # positive (the >= 0.9 Nash break is KNOWN-1 at the benchmark
        # layer, unaffected: 0.9 and 1.0 remain valid engine values).
        self.assertRejected(mutated(pass_through=5.0), "pass_through > 1")
        self.assertRejected(mutated(trade_elasticity=0.0), "zero elasticity")
        cfg = copy.deepcopy(BASE)
        del cfg["tier_steps"]["high"]
        self.assertRejected(cfg, "tier_steps missing high")
        cfg = copy.deepcopy(BASE)
        cfg["tier_steps"]["low"] = -0.05
        self.assertRejected(cfg, "negative tier step")
        cfg = copy.deepcopy(BASE)
        cfg["political_capital"]["costs"]["low"] = -5.0
        self.assertRejected(cfg, "negative capital cost")
        cfg = copy.deepcopy(BASE)
        cfg["approval"]["price_weight"] = -1.0
        self.assertRejected(cfg, "negative approval weight")
        cfg = copy.deepcopy(BASE)
        cfg["reward"]["collapse_threshold"] = 99.0
        self.assertRejected(cfg, "collapse threshold >> 1")

    def test_zero_elasticity_means_tariffs_do_not_move_quantities(self):
        # Why: multiplier price^0 == 1, so a tariff changes only
        # prices/revenue terms, never volumes. Round 3: validate_config
        # rejects zero elasticity at load; compute_outcomes stays a pure
        # function, so the formula pin remains reachable by direct calls
        # with an unvalidated cfg and documents why the load gate matters.
        cfg = mutated(trade_elasticity=0.0)
        tariffs = multi_country.initial_tariffs(cfg)
        tariffs["USA"]["CHN"]["electronics"] = 0.5
        out = multi_country.compute_outcomes(tariffs, cfg)
        flows = multi_country.baseline_flows(cfg)
        self.assertAlmostEqual(
            out["trade_flows"]["USA"]["CHN"]["electronics"],
            flows["USA"]["CHN"]["electronics"], places=9)

    def test_mechanism_block_numbers_enforced(self):
        # Capacity/transshipment/shock/bloc numbers are range-checked at
        # load when the optional blocks are present (absent stays valid).
        cfg = copy.deepcopy(BASE)
        cfg["capacity"] = {"headroom_fraction": -1.0}
        self.assertRejected(cfg, "negative headroom")
        cfg = copy.deepcopy(BASE)
        cfg["transshipment"] = {"enabled": True, "premium": -0.5, "seizure_fraction": 2.0}
        self.assertRejected(cfg, "negative premium, seizure > 1")
        cfg = copy.deepcopy(BASE)
        cfg["shocks"] = {"enabled": True, "probability_per_turn": 7.0,
                         "kinds": {"mystery": {"magnitude": -3.0, "duration_turns": -1}}}
        self.assertRejected(cfg, "absurd shock spec")
        cfg = copy.deepcopy(BASE)
        cfg["blocs"] = [{"id": "b1", "eligible": ["USA", "USA"], "internal_rate": 5.0}]
        self.assertRejected(cfg, "duplicate eligible member, internal_rate > ceiling")

    def test_tariff_matrix_orderings_enforced(self):
        # pref_floor above mfn_ceiling, and mfn above the global ceiling,
        # are config contradictions now rejected at load (round 3)
        # instead of resolved silently at clamp time.
        cfg = copy.deepcopy(BASE)
        cfg["pref_floor"] = {"USA": {"CAN": {"energy": 0.4}}}
        cfg["mfn_ceiling"] = {"USA": {"CAN": {"energy": 0.1}}}
        self.assertRejected(cfg, "pref_floor > mfn_ceiling")
        cfg = copy.deepcopy(BASE)
        cfg["mfn_ceiling"] = {"USA": {"CAN": {"energy": 3.0}}}
        self.assertRejected(cfg, "mfn_ceiling > global ceiling")

    def test_self_import_share_rejected_by_validator(self):
        # Why: import_shares naming the importer itself carries a bogus
        # self flow in baseline_flows; shipped configs have none.
        cfg = copy.deepcopy(BASE)
        country = cfg["countries"][0]
        me = country["id"]
        row = country["import_shares"]["ROW"]
        country["import_shares"][me] = row
        country["import_shares"]["ROW"] = 0.0
        self.assertRejected(cfg, "self import share")

    def test_sector_params_unknown_keys_and_coercions_rejected(self):
        # Why: unknown param names were stored but ignored by
        # _sector_param, and bool/string numerics coerced via float() -
        # a typo'd override silently did nothing. All three are now
        # load-time ValueErrors.
        cfg = copy.deepcopy(BASE)
        cfg["sector_params"] = {"energy": {"elasticity_typo": 9.0}}
        self.assertRejected(cfg, "unknown sector_param key")
        cfg = copy.deepcopy(BASE)
        cfg["sector_params"] = {"energy": {"trade_elasticity": True}}
        self.assertRejected(cfg, "bool elasticity no longer coerces")
        cfg = copy.deepcopy(BASE)
        cfg["sector_params"] = {"energy": {"trade_elasticity": "4.5"}}
        self.assertRejected(cfg, "string elasticity no longer coerces")

    def test_sparse_row_export_mix_rejected_at_load(self):
        # Why: a mix missing a sector used to pass load and KeyError in
        # baseline_flows at first use; the failure now surfaces at load.
        cfg = copy.deepcopy(BASE)
        cfg["row_export_mix"] = {next(iter(cfg["row_export_mix"])): 1.0}
        self.assertRejected(cfg, "sparse row_export_mix")

    def test_zero_lobbying_rejected_at_load(self):
        # Why: an all-zero lobbying vector used to pass load and fail in
        # lobbying_weights at first use; now rejected at load.
        cfg = copy.deepcopy(BASE)
        for sector in cfg["countries"][0]["lobbying"]:
            cfg["countries"][0]["lobbying"][sector] = 0.0
        self.assertRejected(cfg, "all-zero lobbying")


if __name__ == "__main__":
    unittest.main()
