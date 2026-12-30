"""One-shot CLI / file-protocol runner for Retaliate Experiments Lab.

Designed to be called either from Godot (via engine_bridge / OS.execute)
or directly from the terminal:

  PYTHONPATH=src python3 -m tradewar.experiments.runner \\
      --request req.json --response resp.json

  PYTHONPATH=src python3 -m tradewar.experiments.runner \\
      --experiment q_and_tree --save-plot
"""
import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parents[2])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from tradewar.experiments import active_learning, concept_drift, q_and_tree

REPO_ROOT = Path(__file__).resolve().parents[3]
RUNS_DIR = REPO_ROOT / "runs" / "experiments"

EXPERIMENTS = {
    "q_and_tree": q_and_tree.run,
    "active_learning": active_learning.run,
    "concept_drift": concept_drift.run,
}


def _maybe_save_plot(result: dict, out_png: Path) -> str:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return ""

    chart = result.get("chart") or {}
    series = chart.get("series") or []
    x_labels = chart.get("x_labels") or []
    if not series:
        return ""

    fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=130)
    xs = list(range(len(series[0]["values"])))
    for s in series:
        ax.plot(xs, s["values"], label=s["name"], color=s.get("color", "#1c7ed6"), linewidth=2.0)
    vline = int(chart.get("vline_index", -1))
    if 0 <= vline < len(xs):
        ax.axvline(vline, color="#f08c00", linestyle="--", linewidth=1.4, label="Drift Point")
    ax.set_title(chart.get("title", result.get("experiment", "Experiment")))
    if x_labels and len(x_labels) == len(xs):
        step = max(1, len(xs) // 8)
        ax.set_xticks(xs[::step])
        ax.set_xticklabels(x_labels[::step])
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    return str(out_png.relative_to(REPO_ROOT))


def execute_request(req: dict, save_run: bool = True, save_plot: bool = False) -> dict:
    exp_name = str(req.get("experiment", "q_and_tree"))
    if exp_name not in EXPERIMENTS:
        return {"ok": False, "error": f"Unknown experiment: {exp_name}"}
    params = req.get("params") if isinstance(req.get("params"), dict) else {}
    t0 = time.perf_counter()
    try:
        result = EXPERIMENTS[exp_name](params)
    except Exception as exc:
        return {"ok": False, "error": str(exc), "experiment": exp_name}
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    result["ok"] = True
    result["elapsed_ms"] = elapsed_ms

    if save_run:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        out_json = RUNS_DIR / f"{exp_name}_{ts}.json"
        plot_rel = ""
        if save_plot:
            plot_rel = _maybe_save_plot(result, RUNS_DIR / f"{exp_name}_{ts}.png")
        result["saved_json"] = str(out_json.relative_to(REPO_ROOT))
        if plot_rel:
            result["saved_plot"] = plot_rel
        out_json.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", help="Path to input request JSON")
    parser.add_argument("--response", help="Path to output response JSON")
    parser.add_argument("--experiment", default="q_and_tree", choices=list(EXPERIMENTS.keys()))
    parser.add_argument("--params", default="{}", help="Inline JSON params dict")
    parser.add_argument("--no-save", action="store_true", help="Do not write run artifact to runs/experiments/")
    parser.add_argument("--save-plot", action="store_true", help="Save PNG plot if matplotlib is installed")
    args = parser.parse_args(argv)

    if args.request:
        req = json.loads(Path(args.request).read_text())
    else:
        req = {"experiment": args.experiment, "params": json.loads(args.params)}

    save_plot = bool(args.save_plot or req.get("save_plot", False))
    result = execute_request(req, save_run=not args.no_save, save_plot=save_plot)

    text = json.dumps(result, indent=2) + "\n"
    if args.response:
        out_path = Path(args.response)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(".tmp")
        tmp.write_text(text)
        tmp.replace(out_path)
    else:
        sys.stdout.write(text)
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
