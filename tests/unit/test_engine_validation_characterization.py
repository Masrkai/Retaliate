"""HARD + characterization tier (round 2): what validate_config does NOT check.

test_engine_validation.py pins the rejections validate_config (multi_country
lines 65-176) actually performs on tariff matrices, sector params, blocs,
and country shapes. This file pins the other half of the contract, which is
equally load-bearing for engine status:

- structural rejections not yet covered (duplicate/empty ids, missing
  lobbying/export_mix sectors, NaN flows, row_export_mix sum);
- exception TYPES at the boundary (KeyError for missing top-level keys,
  JSONDecodeError/FileNotFoundError from load_config) - callers catch
  ValueError for handled errors, so the type is part of the contract;
- semantic ranges the validator deliberately or accidentally does not
  check (GDP/openness signs, pass-through > 1, zero elasticity, tier-step
  shape, shock/capacity numbers, unknown sector_params keys). Each pinned
  acceptance names the downstream behaviour so tightening validation later
  is a deliberate, visible change (candidate KNOWN entries in
  docs/testing.md), never a silent break of shipped configs.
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
        # tariff_ceiling is the exception: the validator never reads it,
        # so its absence passes load and fails later at first clamp.
        cfg = copy.deepcopy(BASE)
        del cfg["tariff_ceiling"]
        multi_country.validate_config(cfg)
        with self.assertRaises(KeyError):
            multi_country._clamp_level(0.1, cfg)

    def test_load_config_io_errors_keep_their_types(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.json"
            bad.write_text("{ not json")
            with self.assertRaises(json.JSONDecodeError):
                multi_country.load_config(bad)
            with self.assertRaises(FileNotFoundError):
                multi_country.load_config(Path(tmp) / "missing.json")


class TestUnvalidatedSemanticsPinned(unittest.TestCase):
    def assertAccepted(self, cfg, label):
        with self.subTest(label=label):
            multi_country.validate_config(cfg)  # must not raise

    def test_country_numeric_ranges_unchecked(self):
        # Why: validator checks share sums and ids only; GDP/openness signs
        # and negative share entries summing to 1 pass load and distort
        # outcomes downstream. Pinned so adding range checks is deliberate.
        cfg = copy.deepcopy(BASE)
        cfg["countries"][0]["gdp"] = -5.0
        self.assertAccepted(cfg, "negative gdp")
        cfg = copy.deepcopy(BASE)
        cfg["countries"][0]["openness"] = 5.0
        self.assertAccepted(cfg, "openness > 1")
        cfg = copy.deepcopy(BASE)
        sector = next(iter(cfg["countries"][0]["output_share"]))
        other = [s for s in cfg["countries"][0]["output_share"] if s != sector][0]
        cfg["countries"][0]["output_share"][sector] += 0.1
        cfg["countries"][0]["output_share"][other] -= 0.1  # negative entry, sum still 1
        self.assertLess(cfg["countries"][0]["output_share"][other], 0.0)
        self.assertAccepted(cfg, "negative output_share entry")

    def test_global_physics_ranges_unchecked(self):
        # Why: pass-through above 1 (exporter amplifies instead of
        # absorbing), zero/negative-free elasticity, and malformed tier
        # steps all pass validation; KNOWN-1 already documents the
        # pass-through >= 0.9 Nash break at the benchmark layer. The
        # engine itself imposes no range - pinned as status, not endorsed.
        self.assertAccepted(mutated(pass_through=5.0), "pass_through > 1")
        self.assertAccepted(mutated(trade_elasticity=0.0), "zero elasticity")
        cfg = copy.deepcopy(BASE)
        del cfg["tier_steps"]["high"]
        self.assertAccepted(cfg, "tier_steps missing high")
        cfg = copy.deepcopy(BASE)
        cfg["tier_steps"]["low"] = -0.05
        self.assertAccepted(cfg, "negative tier step")
        cfg = copy.deepcopy(BASE)
        cfg["political_capital"]["costs"]["low"] = -5.0
        self.assertAccepted(cfg, "negative capital cost")
        cfg = copy.deepcopy(BASE)
        cfg["approval"]["price_weight"] = -1.0
        self.assertAccepted(cfg, "negative approval weight")
        cfg = copy.deepcopy(BASE)
        cfg["reward"]["collapse_threshold"] = 99.0
        self.assertAccepted(cfg, "collapse threshold >> 1")

    def test_zero_elasticity_means_tariffs_do_not_move_quantities(self):
        # Why: the downstream meaning of the unvalidated zero above -
        # multiplier price^0 == 1, so a tariff changes only prices/revenue
        # terms, never volumes. If a future validator rejects 0, this
        # outcome pin becomes unreachable and should be deleted with it.
        cfg = mutated(trade_elasticity=0.0)
        tariffs = multi_country.initial_tariffs(cfg)
        tariffs["USA"]["CHN"]["electronics"] = 0.5
        out = multi_country.compute_outcomes(tariffs, cfg)
        flows = multi_country.baseline_flows(cfg)
        self.assertAlmostEqual(
            out["trade_flows"]["USA"]["CHN"]["electronics"],
            flows["USA"]["CHN"]["electronics"], places=9)

    def test_mechanism_block_numbers_unchecked(self):
        # Why: shocks/deal/subsidy/dispute/bloc/capacity numeric blocks are
        # read through _mech_cfg/_capacity_cfg with float() casts and no
        # range validation; only dict shape is checked for capacity.
        cfg = copy.deepcopy(BASE)
        cfg["capacity"] = {"headroom_fraction": -1.0}
        self.assertAccepted(cfg, "negative headroom")
        cfg = copy.deepcopy(BASE)
        cfg["transshipment"] = {"enabled": True, "premium": -0.5, "seizure_fraction": 2.0}
        self.assertAccepted(cfg, "negative premium, seizure > 1")
        cfg = copy.deepcopy(BASE)
        cfg["shocks"] = {"enabled": True, "probability_per_turn": 7.0,
                         "kinds": {"mystery": {"magnitude": -3.0, "duration_turns": -1}}}
        self.assertAccepted(cfg, "absurd shock spec")
        cfg = copy.deepcopy(BASE)
        cfg["blocs"] = [{"id": "b1", "eligible": ["USA", "USA"], "internal_rate": 5.0}]
        self.assertAccepted(cfg, "duplicate eligible member, internal_rate > ceiling")

    def test_tariff_matrix_orderings_unchecked(self):
        # Why: pref_floor above mfn_ceiling, and mfn above the global
        # ceiling, pass validation; _cell_ceiling/_cell_floor resolve the
        # conflict at clamp time (floor wins - pinned in mechanics edges).
        cfg = copy.deepcopy(BASE)
        cfg["pref_floor"] = {"USA": {"CAN": {"energy": 0.4}}}
        cfg["mfn_ceiling"] = {"USA": {"CAN": {"energy": 0.1}}}
        self.assertAccepted(cfg, "pref_floor > mfn_ceiling")
        cfg = copy.deepcopy(BASE)
        cfg["mfn_ceiling"] = {"USA": {"CAN": {"energy": 3.0}}}
        self.assertAccepted(cfg, "mfn_ceiling > global ceiling")

    def test_self_import_share_accepted_by_validator(self):
        # Why: import_shares may name the importer itself (only unknown
        # exporters are rejected); baseline_flows then carries a self
        # flow. Shipped configs have none - pinning the acceptance keeps
        # a future self-share ban deliberate.
        cfg = copy.deepcopy(BASE)
        country = cfg["countries"][0]
        me = country["id"]
        row = country["import_shares"]["ROW"]
        country["import_shares"][me] = row
        country["import_shares"]["ROW"] = 0.0
        self.assertAccepted(cfg, "self import share")

    def test_sector_params_unknown_keys_and_coercions_accepted(self):
        # Why: sector_params validation checks values are finite and
        # non-negative after float(); unknown param names are stored but
        # ignored by _sector_param, and bool/string numerics coerce.
        # A typo'd override therefore silently does nothing - pinned here
        # and in the outcome check below.
        cfg = copy.deepcopy(BASE)
        cfg["sector_params"] = {"energy": {"elasticity_typo": 9.0}}
        self.assertAccepted(cfg, "unknown sector_param key")
        cfg = copy.deepcopy(BASE)
        cfg["sector_params"] = {"energy": {"trade_elasticity": True}}
        self.assertAccepted(cfg, "bool elasticity coerces to 1.0")
        cfg = copy.deepcopy(BASE)
        cfg["sector_params"] = {"energy": {"trade_elasticity": "4.5"}}
        self.assertAccepted(cfg, "string elasticity coerces")

    def test_unknown_sector_param_key_has_no_outcome_effect(self):
        cfg = copy.deepcopy(BASE)
        cfg["sector_params"] = {"energy": {"elasticity_typo": 9.0}}
        tariffs = multi_country.initial_tariffs(cfg)
        tariffs["USA"]["CHN"]["energy"] = 0.5
        with_typo = multi_country.compute_outcomes(tariffs, cfg)
        without = multi_country.compute_outcomes(tariffs, BASE)
        self.assertAlmostEqual(
            with_typo["world_trade_index"], without["world_trade_index"], places=12)

    def test_sparse_row_export_mix_passes_validation_fails_at_flows(self):
        # Why: row_export_mix is sum-checked only; a mix missing a sector
        # passes load but baseline_flows KeyErrors on the missing sector
        # when the first outcome is computed. Pin both halves: the failure
        # is deferred from load to first use.
        cfg = copy.deepcopy(BASE)
        cfg["row_export_mix"] = {next(iter(cfg["row_export_mix"])): 1.0}
        self.assertAccepted(cfg, "sparse row_export_mix")
        with self.assertRaises(KeyError):
            multi_country.baseline_flows(cfg)

    def test_zero_lobbying_passes_validation_fails_at_weights(self):
        # Why: lobbying presence is checked, positivity is not; the
        # mean-normalization in lobbying_weights raises ValueError for an
        # all-zero vector at first use. Same deferred-failure pattern as
        # the sparse row mix above.
        cfg = copy.deepcopy(BASE)
        for sector in cfg["countries"][0]["lobbying"]:
            cfg["countries"][0]["lobbying"][sector] = 0.0
        self.assertAccepted(cfg, "all-zero lobbying")
        with self.assertRaises(ValueError):
            multi_country.lobbying_weights(cfg, cfg["countries"][0]["id"])

if __name__ == "__main__":
    unittest.main()
