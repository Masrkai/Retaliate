extends Node
## One-shot Python process per request (M2 engine, was the M0 spike).
## Godot writes a JSON request, runs src/tradewar/engine/multi_country.py
## with request/response/state file paths, then reads the JSON response.
## Godot sends player actions only; the engine owns all outcomes and the
## registered classical agents decide for the other actors.
## See docs/components/visuals.md section 7.

const REQUEST_PATH := "res://engine_bridge/request.json"
const RESPONSE_PATH := "res://engine_bridge/response.json"
const STATE_PATH := "res://engine_bridge/state.json"
const CURRENCY_STATE_PATH := "res://engine_bridge/currency_state.json"
const TRADE_ENGINE_SCRIPT := "res://../src/tradewar/engine/multi_country.py"
const CURRENCY_ENGINE_SCRIPT := "res://../src/tradewar/engine/currency_multi_country.py"
var setting_mode := "trade_war"  # or "currency_war"


## Optional M6 opponent wiring: set before a request to seat the
## learned core (checkpoint path relative to repo root) or a named
## classical core for every AI actor. Empty = classical roster.
var opponent_core := ""
var learned_checkpoint := ""
## Difficulty preset name (easy/normal/hard; see
## configs/agents/classical_roster.json). When set it takes
## precedence over opponent_core in the engine.
var difficulty := ""


func request(payload: Dictionary) -> Dictionary:
	if difficulty != "" or opponent_core != "":
		payload = payload.duplicate()
		if difficulty != "":
			payload["difficulty"] = difficulty
		elif opponent_core != "":
			payload["opponent_core"] = opponent_core
		if learned_checkpoint != "":
			payload["learned_checkpoint"] = learned_checkpoint
	var file := FileAccess.open(REQUEST_PATH, FileAccess.WRITE)
	if file == null:
		push_error("EngineBridge: cannot write request file")
		return {}
	file.store_string(JSON.stringify(payload))
	file.close()

	# Clear any stale response so a crashed engine cannot return an old result.
	if FileAccess.file_exists(RESPONSE_PATH):
		DirAccess.remove_absolute(ProjectSettings.globalize_path(RESPONSE_PATH))

	var active_script := CURRENCY_ENGINE_SCRIPT if setting_mode == "currency_war" else TRADE_ENGINE_SCRIPT
	var active_state := CURRENCY_STATE_PATH if setting_mode == "currency_war" else STATE_PATH

	var output: Array = []
	var code := OS.execute("python3", [
		ProjectSettings.globalize_path(active_script),
		ProjectSettings.globalize_path(REQUEST_PATH),
		ProjectSettings.globalize_path(RESPONSE_PATH),
		ProjectSettings.globalize_path(active_state),
	], output, true)
	if code != 0:
		# Handled engine rejections exit 1 with the real message only in the
		# response file (see file_protocol.py); surface it instead of a blank fatal.
		var err_resp: Variant = null
		if FileAccess.file_exists(RESPONSE_PATH):
			err_resp = JSON.parse_string(FileAccess.get_file_as_string(RESPONSE_PATH))
		if err_resp is Dictionary:
			if String(err_resp.get("type", "")) == "error":
				return err_resp
		push_error("EngineBridge: engine exited %d: %s" % [code, "".join(output)])
		return {}

	var parsed: Variant = JSON.parse_string(FileAccess.get_file_as_string(RESPONSE_PATH))
	if parsed is Dictionary:
		return parsed
	push_error("EngineBridge: invalid engine response")
	return {}
