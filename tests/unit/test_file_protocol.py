"""File-protocol contract tests for the Godot engine bridge (stdlib unittest).

Regression context: a handled political-capital rejection exits 1 with the
real message only in response.json. The Godot bridge must surface that
structured error instead of reporting a blank fatal engine exit.
"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from tradewar.engine import file_protocol, multi_country

ENGINE_SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "src" / "tradewar" / "engine" / "multi_country.py"
)


class TestFileProtocol(unittest.TestCase):
    def test_handled_error_writes_response_and_preserves_state(self):
        original = {"turn": 4, "pending": {"EU": {"CHN": {"electronics": 0.4}}}}
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            request_path = tmp / "request.json"
            response_path = tmp / "response.json"
            state_path = tmp / "state.json"
            request_path.write_text(json.dumps({"type": "set_tariff"}))
            state_path.write_text(json.dumps(original))

            def handle(state, payload, cfg):
                raise ValueError("EU lacks political capital for this action")

            code = file_protocol.run(
                [str(request_path), str(response_path), str(state_path)],
                handle,
                lambda cfg: {"turn": 1},
                lambda path=None: {},
            )
            self.assertEqual(code, 1)
            self.assertEqual(
                json.loads(response_path.read_text()),
                {
                    "type": "error",
                    "message": "EU lacks political capital for this action",
                },
            )
            self.assertEqual(json.loads(state_path.read_text()), original)

    def test_success_writes_state_and_response(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            request_path = tmp / "request.json"
            response_path = tmp / "response.json"
            state_path = tmp / "state.json"
            request_path.write_text(json.dumps({"type": "get_state"}))

            def handle(state, payload, cfg):
                self.assertEqual(state, {"turn": 1})
                self.assertEqual(payload, {"type": "get_state"})
                return {"turn": 2}

            code = file_protocol.run(
                [str(request_path), str(response_path), str(state_path)],
                handle,
                lambda cfg: {"turn": 1},
                lambda path=None: {},
            )
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(state_path.read_text()), {"turn": 2})
            self.assertEqual(json.loads(response_path.read_text()), {"turn": 2})

    def test_real_engine_cli_handled_error_preserves_state(self):
        cfg = multi_country.load_config()
        state = multi_country.initial_state(cfg)
        state["political_capital"]["EU"] = 0.0
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            request_path = tmp / "request.json"
            response_path = tmp / "response.json"
            state_path = tmp / "state.json"
            request_path.write_text(json.dumps({
                "type": "set_tariff",
                "actor": "EU",
                "partner": "IND",
                "sector": "services",
                "level": 1.0,
            }))
            state_path.write_text(json.dumps(state))
            proc = subprocess.run(
                [
                    sys.executable,
                    str(ENGINE_SCRIPT),
                    str(request_path),
                    str(response_path),
                    str(state_path),
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(proc.returncode, 1, proc.stderr)
            self.assertEqual(
                json.loads(response_path.read_text()),
                {
                    "type": "error",
                    "message": "EU lacks political capital for this action",
                },
            )
            self.assertEqual(json.loads(state_path.read_text()), state)


if __name__ == "__main__":
    unittest.main()
