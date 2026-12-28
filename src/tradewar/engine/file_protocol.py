"""One-shot JSON file protocol shared by the Godot bridge engines.

Godot writes a request file; the engine process loads it, loads or
initializes the state file, applies the handler, then writes the state
and response files. This replaces the per-engine copies of the M0 spike
loop so mock_engine and two_country share one implementation. Engine
handlers own all outcomes; Godot never computes any (see the bridge
spike verdict in docs/components/visuals.md section 7).
"""
import json
from pathlib import Path


def run(argv, handle, initial_state, load_config):
    """Run one request: argv = [request, response, state, config?]."""
    request_path, response_path, state_path = argv[0], argv[1], argv[2]
    config_path = argv[3] if len(argv) > 3 else None
    cfg = load_config(config_path)
    with open(request_path) as f:
        payload = json.load(f)
    state_file = Path(state_path)
    if state_file.exists() and payload.get("type") != "reset":
        with open(state_file) as f:
            state = json.load(f)
    else:
        state = initial_state(cfg)
    try:
        state = handle(state, payload, cfg)
    except (ValueError, KeyError) as exc:
        with open(response_path, "w") as f:
            json.dump({"type": "error", "message": str(exc)}, f)
        return 1
    with open(state_path, "w") as f:
        json.dump(state, f, indent=2)
    with open(response_path, "w") as f:
        json.dump(state, f)
    return 0
