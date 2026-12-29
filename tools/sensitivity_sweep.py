"""M7 sensitivity sweep over the Nash benchmark (ranges: docs/parameters.md section 5).

Re-solves the two-country/one-sector Nash benchmark across the
published ranges for pass-through, trade elasticity, imported-input
share, and domestic diversion share, recording unilateral/Nash
tariffs and whether the validation predicates still hold. Writes
data/processed/sensitivity_2023.json (local/derived artifact;
ranges stay canonical in docs/parameters.md).
"""
import argparse
import copy
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tradewar.benchmark.nash import load_benchmark_config, load_engine_config, solve  # noqa: E402

SWEEPS = {
    "pass_through": [0.5, 0.65, 0.8, 0.9, 1.0],
    "trade_elasticity": [2.0, 3.0, 5.0, 8.0],
    "imported_input_share": [0.1, 0.3, 0.5],
    "domestic_diversion_share": [0.2, 0.4, 0.6],
}


def run_sweep():
    bench_cfg = load_benchmark_config()
    base_cfg = load_engine_config(bench_cfg)
    rows = []
    for parameter, values in SWEEPS.items():
        for value in values:
            cfg = copy.deepcopy(base_cfg)
            cfg[parameter] = value
            result = solve(cfg, bench_cfg)
            validation_ok = all(
                all(checks.values()) if isinstance(checks, dict) else checks
                for checks in result["validation"].values()
            )
            rows.append({
                "parameter": parameter,
                "value": value,
                "converged": result["converged"],
                "unilateral_optimal_tariffs": result["unilateral_optimal_tariffs"],
                "nash_tariffs": result["nash_tariffs"],
                "validation_ok": validation_ok,
            })
    return {"sweeps": SWEEPS, "rows": rows}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        default=str(REPO_ROOT / "data" / "processed" / "sensitivity_2023.json"),
    )
    args = parser.parse_args(argv)
    report = run_sweep()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    bad = [r for r in report["rows"] if not r["validation_ok"]]
    print(f"sweep rows: {len(report['rows'])}, validation failures: {len(bad)} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
