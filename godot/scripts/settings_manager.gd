extends Node
## Persistent player settings (autoload "Settings"): single defaults
## table at user://settings.cfg, loaded before the main scene builds
## its UI. Missing keys fall back to DEFAULTS, so older save files
## keep working when new settings are added. Also registers the
## game's InputMap actions in one place so the help guide can list
## the real bindings instead of duplicating strings.

signal value_changed(section: String, key: String, value: Variant)

const SAVE_PATH := "user://settings.cfg"
const GUIDE_VERSION := 1

const DEFAULTS := {
	"camera": {"pan_speed": 1.0, "zoom_speed": 1.0, "smoothing": true, "edge_pan": false},
	"display": {"ui_scale": 1.0, "window_mode": "borderless"},
	"gameplay": {"difficulty": "normal", "confirm_reset": true, "spectator": false},
	"assistance": {"advisor_hints": true},
	"guide": {"seen_version": 0},
}

const ACTION_LABELS := {
	"pan_left": "Pan map left",
	"pan_right": "Pan map right",
	"pan_up": "Pan map up",
	"pan_down": "Pan map down",
	"zoom_in": "Zoom in",
	"zoom_out": "Zoom out",
	"reset_view": "Reset camera view",
	"end_turn": "End turn",
	"deselect": "Deselect / close panel",
	"toggle_help": "Toggle help guide",
}

var _data: Dictionary = {}


func _ready() -> void:
	_ensure_input_actions()
	_data = DEFAULTS.duplicate(true)
	var cfg := ConfigFile.new()
	if cfg.load(SAVE_PATH) == OK:
		for section in _data.keys():
			for key in _data[section].keys():
				if cfg.has_section_key(section, key):
					_data[section][key] = cfg.get_value(section, key, _data[section][key])
	# Godot 4.6.3 exposes no display/window/size/min_* ProjectSetting,
	# so enforce the project.godot minimum at runtime here (the one
	# place that already owns display settings).
	get_window().min_size = Vector2i(960, 540)
	_apply_window_mode.call_deferred()


func get_value(section: String, key: String, fallback: Variant = null) -> Variant:
	if _data.has(section) and (_data[section] as Dictionary).has(key):
		return _data[section][key]
	if fallback != null:
		return fallback
	if DEFAULTS.has(section) and (DEFAULTS[section] as Dictionary).has(key):
		return DEFAULTS[section][key]
	return null


func set_value(section: String, key: String, value: Variant) -> void:
	if not _data.has(section):
		_data[section] = {}
	_data[section][key] = value
	_save()
	value_changed.emit(section, key, value)
	if section == "display" and key == "window_mode":
		_apply_window_mode.call_deferred()


func _apply_window_mode() -> void:
	# Borderless fullscreen (WINDOW_MODE_FULLSCREEN) fills the current
	# screen at native resolution without exclusive-fullscreen mode
	# switching; never read monitor sizes here - the OS window manager
	# supplies the size and the game only reacts to viewport changes.
	match String(get_value("display", "window_mode", "borderless")):
		"windowed":
			DisplayServer.window_set_mode(DisplayServer.WINDOW_MODE_WINDOWED)
		"maximized":
			DisplayServer.window_set_mode(DisplayServer.WINDOW_MODE_MAXIMIZED)
		_:
			DisplayServer.window_set_mode(DisplayServer.WINDOW_MODE_FULLSCREEN)


func reset_defaults() -> void:
	_data = DEFAULTS.duplicate(true)
	_save()
	_apply_window_mode.call_deferred()
	for section in _data.keys():
		for key in _data[section].keys():
			value_changed.emit(section, key, _data[section][key])


func _save() -> void:
	var cfg := ConfigFile.new()
	for section in _data.keys():
		for key in _data[section].keys():
			cfg.set_value(section, key, _data[section][key])
	var err := cfg.save(SAVE_PATH)
	if err != OK:
		push_warning("Settings: could not save %s (error %d)" % [SAVE_PATH, err])


func _ensure_input_actions() -> void:
	var bindings := {
		"pan_left": [KEY_A, KEY_LEFT],
		"pan_right": [KEY_D, KEY_RIGHT],
		"pan_up": [KEY_W, KEY_UP],
		"pan_down": [KEY_S, KEY_DOWN],
		"zoom_in": [KEY_EQUAL, KEY_KP_ADD],
		"zoom_out": [KEY_MINUS, KEY_KP_SUBTRACT],
		"reset_view": [KEY_HOME, KEY_R],
		"end_turn": [KEY_ENTER, KEY_KP_ENTER],
		"deselect": [KEY_ESCAPE],
		"toggle_help": [KEY_H],
	}
	for action in bindings.keys():
		if not InputMap.has_action(action):
			InputMap.add_action(action, 0.2)
		for code in bindings[action]:
			var ev := InputEventKey.new()
			ev.physical_keycode = code
			if not InputMap.action_has_event(action, ev):
				InputMap.action_add_event(action, ev)


## "Pan map left: A / Left" lines for the help guide, generated from
## the live InputMap so guide text cannot drift from real bindings.
func controls_lines() -> Array:
	var lines: Array = []
	for action in ACTION_LABELS.keys():
		if not InputMap.has_action(action):
			continue
		var keys := PackedStringArray()
		for ev in InputMap.action_get_events(action):
			if ev is InputEventKey:
				keys.append(OS.get_keycode_string((ev as InputEventKey).physical_keycode))
		if not keys.is_empty():
			lines.append("%s: %s" % [ACTION_LABELS[action], " / ".join(keys)])
	return lines
