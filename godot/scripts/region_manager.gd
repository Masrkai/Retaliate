extends Node2D
## Map builder/hover/labels/HUD: builds Polygon2D + Line2D pieces from
## the offline-converted Natural Earth JSON (data/natural-earth-spike/)
## and maps/regions.csv, hit-tests with bbox rejection plus
## Geometry2D.is_point_in_polygon (even-odd across a region's rings),
## counter-scales actor labels, and hosts the decision/metrics panels.
## Presentation only: outcomes come from the Python engine via
## EngineBridge (engine_bridge.gd); nothing is computed here.
## See docs/components/visuals.md sections 2, 3, 5, 6, 7.

const REGIONS_CSV := "res://maps/regions.csv"
const COUNTRIES_JSON := "res://maps/countries-50m.json"

const ACTOR_COLORS := {
	"USA": Color(0.30, 0.45, 0.75),
	"CHN": Color(0.78, 0.32, 0.25),
	"EU": Color(0.30, 0.55, 0.70),
	"JPN": Color(0.80, 0.60, 0.25),
	"IND": Color(0.85, 0.55, 0.20),
	"MEX": Color(0.35, 0.65, 0.40),
	"CAN": Color(0.75, 0.35, 0.40),
	"BRA": Color(0.40, 0.70, 0.30),
}
const NEUTRAL := Color(0.58, 0.55, 0.49)
const BORDER := Color(0.16, 0.13, 0.10, 0.9)
const BORDER_HOT := Color(1.0, 0.85, 0.35, 1.0)
# Display merge (2026-12-29): ISR has no regions.csv row (removed by
# make_regions_csv.py REMOVED_CODES); its geometry is identified as
# Palestine (PSX). Display only - actor/engine unaffected (both blank).
const DISPLAY_ALIASES := {"ISR": {"code": "PSX", "name": "Palestine"}}

const ACTOR_NAMES := {
	"USA": "United States", "CHN": "China", "EU": "European Union",
	"JPN": "Japan", "IND": "India", "MEX": "Mexico", "CAN": "Canada",
	"BRA": "Brazil",
}
const SECTOR_NAMES := {
	"agri_food": "Agri-food", "energy": "Energy",
	"steel_metals": "Steel and metals", "electronics": "Electronics",
	"services": "Services",
}
const HOT := Color(0.88, 0.16, 0.10)

var _regions := {}  # code -> {rings, boxes, polys, lines, actor, base}
var _members_by_actor := {}  # actor -> [codes] derived from regions.csv actor_id
var _display_group_members := {}  # code -> [codes sharing its DISPLAY_ALIASES canonical code]
var _hovered := ""
var _selected := ""
var _hovered_actor := ""
var _selected_actor := ""
var _press_screen := Vector2.ZERO
var _pressing := false
var _settings: Node = null
var _theme: Theme = null
var _heading_font: Font = null  # set in _make_theme(); title label only
var _ui_panels: Array = []  # PanelContainers that block map hover picking
var _tooltip: Label = null
var _help_panel: PanelContainer = null
var _help_controls_grid: GridContainer = null
var _guide_dont_show: CheckBox = null
var _settings_panel: PanelContainer = null
var _metrics_panel: PanelContainer = null
var _confirm_reset: ConfirmationDialog = null
var _difficulty_opt: OptionButton = null
var _advisor_heading: Label = null
var _news_heading: Label = null
var _cursor_hand := false
var _last_pick_mouse := Vector2(-1, -1)
var _last_pick_cam_pos := Vector2.INF
var _last_pick_zoom := -1.0
# Settings panel controls (kept so the panel can re-sync on external changes).
var _set_pan_slider: HSlider = null
var _set_zoom_slider: HSlider = null
var _set_smoothing_check: CheckBox = null
var _set_edge_pan_check: CheckBox = null
var _set_ui_scale_slider: HSlider = null
var _set_confirm_reset_check: CheckBox = null
var _set_window_mode_opt: OptionButton = null
var _set_advisor_check: CheckBox = null
const GUIDE_VERSION := 1  # Keep in sync with settings_manager.gd.
const DIFFICULTIES: Array = ["easy", "normal", "hard"]
const DIFFICULTY_LABELS := {
	"easy": "Easy - free-trader opponents, forgiving",
	"normal": "Normal - utility opponents, varied retaliation",
	"hard": "Hard - learned league policy (applies next turn)",
}
const WINDOW_MODES: Array = ["windowed", "borderless", "maximized"]
const WINDOW_MODE_LABELS := {
	"windowed": "Windowed", "borderless": "Borderless fullscreen",
	"maximized": "Maximized",
}
var _actor_labels := {}  # actor -> Node2D (counter-scaled each frame)
var _actor_display := {}  # actor -> heat-tinted base color from engine state
var _state := {}
var _actors: Array = ["USA", "CHN", "EU", "JPN", "IND", "MEX", "CAN", "BRA"]
var _sectors: Array = ["agri_food", "energy", "steel_metals", "electronics", "services"]
var _bridge = null
var _you_opt: OptionButton = null
var _partner_opt: OptionButton = null
var _sector_opt: OptionButton = null
var _tariff_slider: HSlider = null
var _tariff_value_label: Label = null
var _flow_label: Label = null
var _status_label: Label = null
var _info_label: Label = null
var _metric_labels := {}  # actor -> Label
var _spectator_check: CheckBox = null
var _advisor_label: Label = null
var _news_label: Label = null
var _heat_label: Label = null
const CurrencyPanel := preload("res://scripts/currency_panel.gd")
var _currency_panel: PanelContainer = null
var _trade_panel: PanelContainer = null
const ExperimentsPanel := preload("res://scripts/experiments_panel.gd")
var _experiments_panel: PanelContainer = null
var _exp_btn: Button = null
var _mode_btn: Button = null
# Schema v2 learned opponent checkpoint (Hard preset; see
# configs/agents/classical_roster.json difficulty_presets.hard).
# Empty-safe: the engine errors loudly if the checkpoint is missing.
const LEARNED_CHECKPOINT := "models/v2_ppo_long.npz"


func _ring_area(ring: PackedVector2Array) -> float:
	var total := 0.0
	for i in ring.size():
		var a := ring[i]
		var b := ring[(i + 1) % ring.size()]
		total += a.x * b.y - b.x * a.y
	return absf(total) * 0.5


func _parse_csv(text: String) -> Array:
	var rows: Array = []
	var cells: Array = []
	var cell := ""
	var quoted := false
	var chars := text.split("")
	for i in chars.size():
		var ch: String = chars[i]
		if quoted:
			if ch == "\"":
				if i + 1 < chars.size() and chars[i + 1] == "\"":
					cell += "\""
				else:
					quoted = false
			else:
				cell += ch
			continue
		if ch == "\"" and cell == "":
			quoted = true
		elif ch == ",":
			cells.append(cell)
			cell = ""
		elif ch == "\n" or ch == "\r":
			if ch == "\n" and cells.size() == 0 and cell == "":
				continue
			cells.append(cell)
			cell = ""
			if cells.size() > 1:
				rows.append(cells)
			cells = []
		else:
			cell += ch
	if cell != "" or cells.size() > 0:
		cells.append(cell)
		rows.append(cells)
	return rows


func _ready() -> void:
	var csv_rows := _parse_csv(FileAccess.get_file_as_string(REGIONS_CSV))
	var meta := {}
	for r in range(1, csv_rows.size()):
		var c: Array = csv_rows[r]
		if c.size() >= 5:
			meta[c[0]] = {
				"actor_id": c[1], "name": c[2],
				"label_pos": Vector2(float(c[3]), float(c[4])),
			}

	var data: Dictionary = JSON.parse_string(FileAccess.get_file_as_string(COUNTRIES_JSON))
	var codes: Array = data.keys()
	var areas := {}
	for code in codes:
		var total := 0.0
		for ring_data in data[code]:
			var ring := PackedVector2Array()
			for pt in ring_data:
				ring.append(Vector2(pt[0], pt[1]))
			total += _ring_area(ring)
		areas[code] = total
	# Largest areas first, so enclaves/small regions draw on top of holes.
	codes.sort_custom(func(a, b): return areas[a] > areas[b])

	var world: Node2D = $World
	var label_sums := {}  # actor -> [Vector2 sum, count] over member regions
	for code in codes:
		var actor := String(meta.get(code, {}).get("actor_id", ""))
		var base: Color = ACTOR_COLORS.get(actor, NEUTRAL)
		if actor != "":
			var entry: Array = label_sums.get(actor, [Vector2.ZERO, 0])
			entry[0] += meta.get(code, {}).get("label_pos", Vector2.ZERO)
			entry[1] = int(entry[1]) + 1
			label_sums[actor] = entry
		var region_node := Node2D.new()
		region_node.name = code
		world.add_child(region_node)
		var rings: Array = []
		var boxes: Array = []
		var polys: Array = []
		var lines: Array = []
		for ring_data in data[code]:
			var ring := PackedVector2Array()
			for pt in ring_data:
				ring.append(Vector2(pt[0], pt[1]))
			rings.append(ring)
			var lo := ring[0]
			var hi := ring[0]
			for p in ring:
				lo.x = minf(lo.x, p.x)
				lo.y = minf(lo.y, p.y)
				hi.x = maxf(hi.x, p.x)
				hi.y = maxf(hi.y, p.y)
			boxes.append(Rect2(lo, hi - lo))
			var poly := Polygon2D.new()
			poly.polygon = ring
			poly.color = base
			region_node.add_child(poly)
			polys.append(poly)
			var line := Line2D.new()
			var outline := ring.duplicate()
			outline.append(ring[0])
			line.points = outline
			line.width = 0.12
			line.default_color = BORDER
			region_node.add_child(line)
			lines.append(line)
		_regions[code] = {
			"rings": rings, "boxes": boxes, "polys": polys, "lines": lines,
			"actor": actor, "base": base,
			"name": String(DISPLAY_ALIASES.get(code, {}).get("name", meta.get(code, {}).get("name", code))),
		}
	# Bloc membership derived from regions.csv actor_id (single source;
	# e.g. 27 region codes map to the one EU engine actor).
	for code in _regions.keys():
		var member_actor := String(_regions[code]["actor"])
		if member_actor != "":
			if not _members_by_actor.has(member_actor):
				_members_by_actor[member_actor] = []
			(_members_by_actor[member_actor] as Array).append(code)
	# Aliased display groups (ISR/PSX) are one landmass: drop the outline
	# segments they share so no internal border is drawn between them.
	var display_groups := {}
	for alias_code in DISPLAY_ALIASES.keys():
		var canonical := _display_code(String(alias_code))
		if not display_groups.has(canonical):
			display_groups[canonical] = []
		(display_groups[canonical] as Array).append(String(alias_code))
		if String(alias_code) != canonical and not (display_groups[canonical] as Array).has(canonical):
			(display_groups[canonical] as Array).append(canonical)
	for canonical in display_groups.keys():
		_merge_display_group_borders(display_groups[canonical])
		for group_code in display_groups[canonical]:
			_display_group_members[String(group_code)] = display_groups[canonical]
	print("MapView: built ", _regions.size(), " regions")
	_build_actor_labels(world, label_sums)

	_settings = get_node_or_null("/root/Settings")
	if _settings != null and _settings.has_signal("value_changed"):
		_settings.value_changed.connect(_on_setting_changed)
	_apply_ui_scale()

	var layer := CanvasLayer.new()
	layer.layer = 10
	add_child(layer)
	_bridge = $EngineBridge
	_build_ui(layer)
	get_viewport().size_changed.connect(_on_viewport_size_changed)
	_on_viewport_size_changed()
	_apply_state(_send({"type": "get_state"}))
	if int(_get_setting("guide", "seen_version", 0)) < GUIDE_VERSION:
		_show_guide()


func _get_setting(section: String, key: String, fallback: Variant) -> Variant:
	if _settings != null and _settings.has_method("get_value"):
		return _settings.get_value(section, key, fallback)
	return fallback


func _set_setting(section: String, key: String, value: Variant) -> void:
	if _settings != null and _settings.has_method("set_value"):
		_settings.set_value(section, key, value)


func _display_code(code: String) -> String:
	return String(DISPLAY_ALIASES.get(code, {}).get("code", code))


func _segment_key(a: Vector2, b: Vector2) -> String:
	# Undirected segment key at the JSON export precision (5 decimals).
	var ka := "%d,%d" % [roundi(a.x * 100000.0), roundi(a.y * 100000.0)]
	var kb := "%d,%d" % [roundi(b.x * 100000.0), roundi(b.y * 100000.0)]
	return ka + "->" + kb if ka < kb else kb + "->" + ka


func _add_outline_run(parent: Node, run: PackedVector2Array, out_lines: Array) -> void:
	if run.size() < 2:
		return
	var line := Line2D.new()
	line.points = run
	line.width = 0.12
	line.default_color = BORDER
	parent.add_child(line)
	out_lines.append(line)


func _merge_display_group_borders(codes: Array) -> void:
	# Segments owned by two different codes in the group are the internal
	# border between merged polygons; omit them and redraw each ring's
	# remaining segments as open outline runs (the union boundary).
	var owner := {}
	var shared := {}
	for code_value in codes:
		var code := String(code_value)
		if not _regions.has(code):
			continue
		for ring in _regions[code]["rings"]:
			var pts: PackedVector2Array = ring
			for i in pts.size():
				var a := pts[i]
				var b := pts[(i + 1) % pts.size()]
				if a == b:
					continue
				var key := _segment_key(a, b)
				if owner.has(key) and String(owner[key]) != code:
					shared[key] = true
				elif not owner.has(key):
					owner[key] = code
	if shared.is_empty():
		return
	for code_value in codes:
		var code := String(code_value)
		if not _regions.has(code):
			continue
		var reg: Dictionary = _regions[code]
		if (reg["polys"] as Array).is_empty():
			continue
		var parent := (reg["polys"][0] as Node).get_parent()
		for line_value in reg["lines"]:
			var old_line := line_value as Node
			parent.remove_child(old_line)
			old_line.free()
		var new_lines: Array = []
		for ring in reg["rings"]:
			var pts: PackedVector2Array = ring
			var run := PackedVector2Array()
			for i in pts.size():
				var a := pts[i]
				var b := pts[(i + 1) % pts.size()]
				if a == b:
					continue
				if shared.has(_segment_key(a, b)):
					_add_outline_run(parent, run, new_lines)
					run = PackedVector2Array()
				else:
					if run.is_empty():
						run.append(a)
					run.append(b)
			_add_outline_run(parent, run, new_lines)
		reg["lines"] = new_lines


func _actor_of(code: String) -> String:
	if code == "" or not _regions.has(code):
		return ""
	return String(_regions[code]["actor"])


func _apply_ui_scale() -> void:
	var scale := float(_get_setting("display", "ui_scale", 1.0))
	if scale > 0.0:
		get_window().content_scale_factor = scale


func _apply(code: String) -> void:
	if code == "" or not _regions.has(code):
		return
	var reg: Dictionary = _regions[code]
	var base: Color = reg["base"]
	var actor := String(reg["actor"])
	if actor != "" and _actor_display.has(actor):
		base = _actor_display[actor]
	var fill := base
	var border := BORDER
	# Actor blocs (EU = 27 regions) highlight as one fill; the hot
	# border stays on the single picked member ring so the exact
	# region under the cursor remains readable. Neutral regions
	# (actor == "") use plain region-level state, except aliased
	# display groups (ISR/PSX), which highlight as one area.
	if actor != "" and actor == _selected_actor:
		fill = base.lightened(0.45)
		if code == _selected:
			border = BORDER_HOT
	elif actor != "" and actor == _hovered_actor:
		fill = base.lightened(0.25)
		if code == _hovered:
			border = BORDER_HOT
	elif _same_display_group(code, _selected):
		fill = base.lightened(0.45)
		border = BORDER_HOT
	elif _same_display_group(code, _hovered):
		fill = base.lightened(0.25)
		border = BORDER_HOT
	for poly in reg["polys"]:
		(poly as Polygon2D).color = fill
	for line in reg["lines"]:
		(line as Line2D).default_color = border


func _apply_actor(actor: String) -> void:
	if actor == "" or not _members_by_actor.has(actor):
		return
	for code in _members_by_actor[actor]:
		_apply(code)


func _same_display_group(code: String, other: String) -> bool:
	if code == other:
		return true
	if code == "" or other == "":
		return false
	return (_display_group_members.get(code, []) as Array).has(other)


func _apply_group(code: String) -> void:
	# Re-apply the picked region plus every member of its actor bloc and
	# of its aliased display group (ISR/PSX highlight as one area).
	_apply(code)
	_apply_actor(_actor_of(code))
	for group_code in _display_group_members.get(code, []):
		_apply(String(group_code))


func _pick(point: Vector2) -> String:
	for code in _regions:
		var reg: Dictionary = _regions[code]
		var count := 0
		var rings: Array = reg["rings"]
		var boxes: Array = reg["boxes"]
		for i in rings.size():
			if boxes[i].has_point(point) and Geometry2D.is_point_in_polygon(point, rings[i]):
				count += 1
		if count % 2 == 1:
			return code
	return ""


func _pointer_over_ui() -> bool:
	var screen_pos := get_viewport().get_mouse_position()
	for panel in _ui_panels:
		var ctrl := panel as Control
		if ctrl != null and ctrl.visible and ctrl.get_global_rect().has_point(screen_pos):
			return true
	return false


func _camera_dragging() -> bool:
	var cam := get_viewport().get_camera_2d()
	return cam != null and cam.has_method("is_dragging") and bool(cam.is_dragging())


func _update_tooltip() -> void:
	if _tooltip == null:
		return
	var show_tip := _hovered != "" and not _pointer_over_ui() and not _camera_dragging()
	_tooltip.visible = show_tip
	if not show_tip:
		return
	var mouse := get_viewport().get_mouse_position()
	var pos := mouse + Vector2(16, 18)
	var view_size := get_viewport_rect().size
	if pos.x + _tooltip.size.x > view_size.x:
		pos.x = mouse.x - _tooltip.size.x - 12.0
	if pos.y + _tooltip.size.y > view_size.y:
		pos.y = mouse.y - _tooltip.size.y - 12.0
	_tooltip.position = pos


func _refresh_tooltip_text() -> void:
	if _tooltip == null or _hovered == "" or not _regions.has(_hovered):
		return
	var reg: Dictionary = _regions[_hovered]
	var txt := "%s (%s)" % [String(reg["name"]), _display_code(_hovered)]
	if _hovered_actor != "":
		txt += "\n%s" % ACTOR_NAMES.get(_hovered_actor, _hovered_actor)
		var members: Array = _members_by_actor.get(_hovered_actor, [])
		if members.size() > 1:
			txt += " - %d regions, click to select bloc" % members.size()
	_tooltip.text = txt


func _process(_delta: float) -> void:
	var cam := get_viewport().get_camera_2d()
	var cam_pos := cam.position if cam != null else Vector2.ZERO
	var cam_zoom := cam.zoom.x if cam != null else 1.0
	var mouse_screen := get_viewport().get_mouse_position()
	var pick_stale := (
		mouse_screen != _last_pick_mouse
		or cam_pos != _last_pick_cam_pos
		or cam_zoom != _last_pick_zoom)
	if pick_stale:
		_last_pick_mouse = mouse_screen
		_last_pick_cam_pos = cam_pos
		_last_pick_zoom = cam_zoom
		var hit := "" if _pointer_over_ui() else _pick(get_global_mouse_position())
		if hit != _hovered:
			var old := _hovered
			var old_actor := _hovered_actor
			_hovered = hit
			_hovered_actor = _actor_of(hit)
			_apply_group(old)
			_apply_actor(old_actor)
			_apply_group(_hovered)
			_apply_actor(_hovered_actor)
			_refresh_tooltip_text()
			_refresh_info()
	if not _pressing and not _camera_dragging():
		var want_hand := _hovered_actor != ""
		if want_hand != _cursor_hand:
			_cursor_hand = want_hand
			Input.set_default_cursor_shape(
				Input.CURSOR_POINTING_HAND if want_hand else Input.CURSOR_ARROW)
	_update_tooltip()
	# World-space labels: counter-scale so text stays constant screen size.
	if cam != null:
		var s := 1.0 / cam.zoom.x
		for node in _actor_labels.values():
			(node as Node2D).scale = Vector2(s, s)


func _clear_selection() -> void:
	var old := _selected
	var old_actor := _selected_actor
	_selected = ""
	_selected_actor = ""
	_apply_group(old)
	_apply_actor(old_actor)
	_refresh_info()


func _select_partner(actor: String) -> void:
	if actor == "" or actor == _you() or _partner_opt == null:
		return
	var opts: Array = []
	for a in _actors:
		if a != _you():
			opts.append(a)
	var idx := opts.find(actor)
	if idx >= 0:
		_partner_opt.select(idx)
		_sync_slider_to_state()
		_refresh_heat_matrix_label()


func _on_actor_chosen(actor: String) -> void:
	if _bridge != null and String(_bridge.setting_mode) == "currency_war" and _currency_panel != null:
		_currency_panel.set_partner(actor)
	else:
		_select_partner(actor)


func _unhandled_input(event: InputEvent) -> void:
	if event.is_action_pressed("toggle_help"):
		_toggle_guide()
		get_viewport().set_input_as_handled()
		return
	if event.is_action_pressed("deselect"):
		if _settings_panel != null and _settings_panel.visible:
			_settings_panel.hide()
		elif _help_panel != null and _help_panel.visible:
			_help_panel.hide()
		else:
			_clear_selection()
		get_viewport().set_input_as_handled()
		return
	if event.is_action_pressed("end_turn"):
		_on_end_turn_pressed()
		get_viewport().set_input_as_handled()
		return
	if event is InputEventMouseButton:
		var mb := event as InputEventMouseButton
		if mb.button_index == MOUSE_BUTTON_LEFT:
			if mb.pressed:
				_pressing = true
				_press_screen = mb.position
			elif _pressing:
				_pressing = false
				if mb.position.distance_to(_press_screen) < 6.0 and not _pointer_over_ui():
					var old := _selected
					var old_actor := _selected_actor
					_selected = _pick(get_global_mouse_position())
					_selected_actor = _actor_of(_selected)
					_apply_group(old)
					_apply_actor(old_actor)
					_apply_group(_selected)
					_apply_actor(_selected_actor)
					if _selected != "":
						var reg: Dictionary = _regions[_selected]
						print("selected: ", _selected, " (", reg["name"], ") actor=", reg["actor"] if reg["actor"] != "" else "-")
						_on_actor_chosen(_selected_actor)
					_refresh_info()
					_refresh_tooltip_text()


func _build_actor_labels(world: Node2D, sums: Dictionary) -> void:
	for actor in sums:
		var entry: Array = sums[actor]
		var node := Node2D.new()
		node.name = "Label_" + actor
		node.position = (entry[0] as Vector2) / float(maxi(1, int(entry[1])))
		world.add_child(node)
		_actor_labels[actor] = node
		# World labels deliberately exclude the UI theme (Phase 13):
		# they are counter-scaled in world space and keep their own
		# 15px white-with-outline treatment below.
		var label := Label.new()
		label.text = ACTOR_NAMES.get(actor, actor)
		label.position = Vector2(-110, -12)
		label.size = Vector2(220, 24)
		label.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
		label.add_theme_font_size_override("font_size", 15)
		label.add_theme_color_override("font_color", Color.WHITE)
		label.add_theme_color_override("font_outline_color", Color(0, 0, 0, 0.85))
		label.add_theme_constant_override("outline_size", 6)
		node.add_child(label)


func _mk_label(text: String) -> Label:
	var label := Label.new()
	label.text = text
	if _theme != null:
		label.theme = _theme
	return label


func _make_theme() -> Theme:
	# Density tokens (single place): font 13, quiet gold borders at
	# about half alpha, slim button padding. End Turn keeps the only
	# strong gold accent (its own override in _build_ui).
	# Fonts (Phase 13): no font file is committed (binary-asset rule in
	# CONTRIBUTING.md; packaging decision in docs/questions.md section
	# 8.5 item 5), so both faces are runtime SystemFont chains resolved
	# by the OS. Body text is a semibold sans - weight, not size, is
	# what made 13px legible without growing the Phase 10/11 panels.
	# The heading chain is Cinzel-first per visuals.md sections 2/5 and
	# falls back to a system serif; it is used only for the title.
	var body_font := SystemFont.new()
	body_font.font_names = PackedStringArray(["Inter", "Noto Sans", "Liberation Sans", "DejaVu Sans", "sans-serif"])
	body_font.font_weight = 600
	_heading_font = SystemFont.new()
	(_heading_font as SystemFont).font_names = PackedStringArray(["Cinzel", "Playfair Display", "Georgia", "Liberation Serif", "DejaVu Serif", "serif"])
	(_heading_font as SystemFont).font_weight = 700
	var theme := Theme.new()
	var gold_quiet := Color(0.72, 0.58, 0.28, 0.5)
	var panel_bg := StyleBoxFlat.new()
	panel_bg.bg_color = Color(0.09, 0.07, 0.05, 0.97)
	panel_bg.border_color = gold_quiet
	panel_bg.set_border_width_all(1)
	panel_bg.set_corner_radius_all(6)
	theme.set_stylebox("panel", "PanelContainer", panel_bg)
	theme.set_stylebox("panel", "TabContainer", panel_bg)
	for state in ["normal", "hover", "pressed", "focus"]:
		var btn := StyleBoxFlat.new()
		btn.bg_color = Color(0.16, 0.12, 0.08, 1.0) if state == "normal" else Color(0.24, 0.18, 0.11, 1.0)
		btn.border_color = gold_quiet
		btn.set_border_width_all(1)
		btn.set_corner_radius_all(4)
		btn.content_margin_left = 8
		btn.content_margin_right = 8
		btn.content_margin_top = 2
		btn.content_margin_bottom = 2
		theme.set_stylebox(state, "Button", btn)
		theme.set_stylebox(state, "OptionButton", btn)
	var ink := Color(0.97, 0.96, 0.93)
	var ink_disabled := Color(0.60, 0.58, 0.53)
	for type in ["Label", "Button", "OptionButton", "CheckBox"]:
		theme.set_font("font", type, body_font)
		theme.set_font_size("font_size", type, 13)
		theme.set_color("font_color", type, ink)
		theme.set_color("font_disabled_color", type, ink_disabled)
	theme.set_font("font", "TabBar", body_font)
	theme.set_font_size("font_size", "TabBar", 13)
	theme.set_color("font_selected_color", "TabBar", Color.WHITE)
	theme.set_color("font_unselected_color", "TabBar", Color(0.80, 0.78, 0.72))
	theme.set_color("font_hovered_color", "TabBar", Color.WHITE)
	theme.set_color("font_disabled_color", "TabBar", Color(0.55, 0.53, 0.48))
	return theme


func _themed(ctrl: Control) -> Control:
	if _theme != null:
		ctrl.theme = _theme
	return ctrl


func _margin_panel(layer: CanvasLayer, min_width: float) -> Array:
	var panel := PanelContainer.new()
	_themed(panel)
	panel.custom_minimum_size = Vector2(min_width, 0)
	var margin := MarginContainer.new()
	for side in ["left", "right", "top", "bottom"]:
		margin.add_theme_constant_override("margin_" + side, 6)
	var vbox := VBoxContainer.new()
	vbox.add_theme_constant_override("separation", 3)
	margin.add_child(vbox)
	panel.add_child(margin)
	layer.add_child(panel)
	_ui_panels.append(panel)
	return [panel, vbox]


func _anchor_panel(panel: PanelContainer, preset: Control.LayoutPreset,
		offset_left: float, offset_top: float, offset_right: float, offset_bottom: float) -> void:
	panel.set_anchors_preset(preset)
	panel.offset_left = offset_left
	panel.offset_top = offset_top
	panel.offset_right = offset_right
	panel.offset_bottom = offset_bottom
	panel.reset_size()


## One compact row: small fixed label plus an expanding control.
func _field_row(parent: Container, text: String, control: Control) -> HBoxContainer:
	var row := HBoxContainer.new()
	row.add_theme_constant_override("separation", 6)
	var label := _mk_label(text)
	label.custom_minimum_size = Vector2(52, 0)
	row.add_child(label)
	control.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	row.add_child(control)
	parent.add_child(row)
	return row


func _build_ui(layer: CanvasLayer) -> void:
	_theme = _make_theme()

	var top_data := _margin_panel(layer, 0)
	var top_panel := top_data[0] as PanelContainer
	top_panel.set_anchors_preset(Control.PRESET_TOP_WIDE)
	top_panel.offset_left = 0
	top_panel.offset_top = 0
	top_panel.offset_right = 0
	top_panel.offset_bottom = 34
	var top_style := StyleBoxFlat.new()
	top_style.bg_color = Color(0.09, 0.07, 0.05, 0.97)
	top_panel.add_theme_stylebox_override("panel", top_style)
	var top_margin := top_panel.get_child(0) as MarginContainer
	top_margin.add_theme_constant_override("margin_top", 3)
	top_margin.add_theme_constant_override("margin_bottom", 3)
	var top_hbox := HBoxContainer.new()
	top_hbox.add_theme_constant_override("separation", 8)
	(top_panel.get_child(0).get_child(0) as Container).add_child(top_hbox)
	var title := _mk_label("RETAILIATE")
	if _heading_font != null:
		title.add_theme_font_override("font", _heading_font)
		title.add_theme_font_size_override("font_size", 15)
	top_hbox.add_child(title)
	# Rarely-changed controls live on the slim top bar instead of
	# taking permanent rows in the decision panel.
	_difficulty_opt = OptionButton.new()
	_themed(_difficulty_opt)
	for d in DIFFICULTIES:
		_difficulty_opt.add_item(String(DIFFICULTY_LABELS[d]).split(" - ")[0])
	var saved_difficulty := String(_get_setting("gameplay", "difficulty", "normal"))
	var diff_idx := DIFFICULTIES.find(saved_difficulty)
	_difficulty_opt.select(diff_idx if diff_idx >= 0 else 1)
	_difficulty_opt.item_selected.connect(_on_difficulty_changed)
	top_hbox.add_child(_difficulty_opt)
	_spectator_check = CheckBox.new()
	_themed(_spectator_check)
	_spectator_check.text = "Spectator"
	_spectator_check.tooltip_text = "Spectator mode (AI vs AI) - classical roster only in v1; disables difficulty"
	_spectator_check.button_pressed = bool(_get_setting("gameplay", "spectator", false))
	_spectator_check.toggled.connect(_on_spectator_toggled)
	top_hbox.add_child(_spectator_check)
	_difficulty_opt.disabled = _spectator_check.button_pressed
	_update_difficulty_tooltip()
	var top_reset_btn := Button.new()
	_themed(top_reset_btn)
	top_reset_btn.text = "Reset"
	top_reset_btn.tooltip_text = "Restart the game from turn 1 (asks first unless disabled in Settings)"
	top_reset_btn.pressed.connect(_on_reset_pressed)
	top_reset_btn.add_theme_color_override("font_color", Color(0.95, 0.55, 0.45))
	top_hbox.add_child(top_reset_btn)
	_mode_btn = Button.new()
	_themed(_mode_btn)
	_mode_btn.text = "Currency War"
	_mode_btn.tooltip_text = "Switch between Trade War and Currency War (Setting 2)"
	_mode_btn.pressed.connect(_on_toggle_setting_mode)
	top_hbox.add_child(_mode_btn)
	_exp_btn = Button.new()
	_themed(_exp_btn)
	_exp_btn.text = "Experiments"
	_exp_btn.tooltip_text = "Open Experiments Lab (Q-Learning, Game Tree, Active Learning, Concept Drift)"
	_exp_btn.pressed.connect(func() -> void:
		if _experiments_panel != null:
			_experiments_panel.visible = not _experiments_panel.visible
	)
	top_hbox.add_child(_exp_btn)
	_status_label = _mk_label("Waiting for engine...")
	_status_label.clip_text = true
	_status_label.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_status_label.tooltip_text = "Waiting for engine..."
	top_hbox.add_child(_status_label)
	var help_btn := Button.new()
	_themed(help_btn)
	help_btn.text = "Help (H)"
	help_btn.tooltip_text = "Open the introductory guide and controls list"
	help_btn.pressed.connect(_toggle_guide)
	top_hbox.add_child(help_btn)
	var settings_btn := Button.new()
	_themed(settings_btn)
	settings_btn.text = "Settings"
	settings_btn.tooltip_text = "Camera, display, gameplay and assistance settings"
	settings_btn.pressed.connect(func() -> void:
		_sync_settings_panel()
		if _settings_panel != null:
			_settings_panel.visible = not _settings_panel.visible)
	top_hbox.add_child(settings_btn)
	var exit_btn := Button.new()
	_themed(exit_btn)
	exit_btn.text = "Exit"
	exit_btn.tooltip_text = "Exit the game"
	exit_btn.pressed.connect(func() -> void: get_tree().quit())
	top_hbox.add_child(exit_btn)

	var panel_data := _margin_panel(layer, 230)
	var panel := panel_data[0] as PanelContainer
	_trade_panel = panel
	var vbox := panel_data[1] as VBoxContainer

	_you_opt = OptionButton.new()
	_themed(_you_opt)
	for a in _actors:
		_you_opt.add_item(String(a))
		_you_opt.set_item_tooltip(_you_opt.item_count - 1, "%s (%s)" % [String(ACTOR_NAMES.get(a, a)), String(a)])
	_you_opt.item_selected.connect(_on_you_changed)
	_you_opt.tooltip_text = "Actor you control this game (full names in the dropdown list)"
	_field_row(vbox, "You", _you_opt)

	_partner_opt = OptionButton.new()
	_themed(_partner_opt)
	_rebuild_partner_options()
	_partner_opt.tooltip_text = "Actor your tariff targets - or click that actor on the map"
	_partner_opt.item_selected.connect(_on_partner_changed)
	_field_row(vbox, "Partner", _partner_opt)

	_sector_opt = OptionButton.new()
	_themed(_sector_opt)
	_rebuild_sector_options()
	_sector_opt.tooltip_text = "Trade sector the tariff applies to"
	_sector_opt.item_selected.connect(_on_sector_changed)
	_field_row(vbox, "Sector", _sector_opt)

	_tariff_slider = HSlider.new()
	_tariff_slider.min_value = 0.0
	_tariff_slider.max_value = 1.0
	_tariff_slider.step = 0.05
	_tariff_slider.value = 0.1
	_tariff_slider.value_changed.connect(_on_tariff_value_changed)
	_tariff_slider.tooltip_text = "Tariff level for the selected partner and sector"
	_tariff_value_label = _mk_label("10%")
	_flow_label = _mk_label("")
	_flow_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_flow_label.custom_minimum_size = Vector2(200, 0)
	_flow_label.tooltip_text = "Baseline trade for the selected partner and sector (bn USD): your imports from them, your exports to them, and the bilateral balance"
	_tariff_value_label.custom_minimum_size = Vector2(36, 0)
	var tariff_row := HBoxContainer.new()
	tariff_row.add_theme_constant_override("separation", 6)
	var tariff_label := _mk_label("Tariff")
	tariff_label.custom_minimum_size = Vector2(52, 0)
	tariff_row.add_child(tariff_label)
	_tariff_slider.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	tariff_row.add_child(_tariff_slider)
	tariff_row.add_child(_tariff_value_label)
	vbox.add_child(tariff_row)
	vbox.add_child(_flow_label)

	var set_btn := Button.new()
	_themed(set_btn)
	set_btn.text = "Set tariff (queued)"
	set_btn.tooltip_text = "Queue this tariff - it applies when the turn ends"
	set_btn.pressed.connect(_on_set_tariff_pressed)
	vbox.add_child(set_btn)
	var end_btn := Button.new()
	_themed(end_btn)
	end_btn.text = "End turn"
	end_btn.tooltip_text = "End the turn: AI actors react to all queued tariffs (Enter)"
	end_btn.pressed.connect(_on_end_turn_pressed)
	var end_style := StyleBoxFlat.new()
	end_style.bg_color = Color(0.45, 0.32, 0.10, 1.0)
	end_style.border_color = Color(0.95, 0.78, 0.35, 1.0)
	end_style.set_border_width_all(2)
	end_style.set_corner_radius_all(4)
	end_style.content_margin_left = 8
	end_style.content_margin_right = 8
	end_style.content_margin_top = 2
	end_style.content_margin_bottom = 2
	end_btn.add_theme_stylebox_override("normal", end_style)
	vbox.add_child(end_btn)

	# Schema v2 actions (queued like tariffs; apply at end of turn).
	var v2_row := HBoxContainer.new()
	v2_row.add_theme_constant_override("separation", 4)
	var v2_defs := [
		["Deal", "propose_deal", "Propose a reciprocal one-tier tariff cut deal to the selected partner (8 turns)"],
		["Accept", "accept_deal", "Accept a pending deal proposal from the selected partner"],
		["Exempt", "grant_exemption", "Exempt one tier toward the preferential floor for this cell"],
		["Dispute", "file_dispute", "File a trade dispute: pressure signal only, no automatic tariff change"],
		["Subsidize", "subsidize", "Subsidize the selected sector (medium tier, paid from reserves)"],
	]
	for entry in v2_defs:
		var btn := Button.new()
		_themed(btn)
		btn.text = String(entry[0])
		btn.tooltip_text = String(entry[2])
		btn.pressed.connect(_on_v2_action.bind(String(entry[1])))
		v2_row.add_child(btn)
	vbox.add_child(v2_row)

	# Schema v3 actions (M9): export controls, retaliate, remedy, blocs.
	var v3_row := HBoxContainer.new()
	v3_row.add_theme_constant_override("separation", 4)
	var v3_defs := [
		["Export", "impose_export_control", "", "", "Impose export controls (medium) on the selected partner/sector"],
		["LiftExp", "lift_export_control", "", "", "Lift export controls (medium) on the selected partner/sector"],
		["Retaliate", "retaliate", "", "mirror", "Retaliate: mirror the partner's last-turn tariff raises"],
		["Remedy", "apply_remedy", "", "", "Apply a provisional remedy duty (needs an aged dispute)"],
		["JoinAm", "join_bloc", "americas", "", "Join the Americas bloc (USA/CAN/MEX)"],
		["JoinPac", "join_bloc", "pacific", "", "Join the Pacific bloc (CHN/JPN/IND)"],
		["LeaveBloc", "leave_bloc", "", "", "Leave your current bloc (4-turn rejoin cooldown)"],
	]
	for entry in v3_defs:
		var btn := Button.new()
		_themed(btn)
		btn.text = String(entry[0])
		btn.tooltip_text = String(entry[4])
		btn.pressed.connect(_on_v3_action.bind(String(entry[1]), String(entry[2]), String(entry[3])))
		v3_row.add_child(btn)
	vbox.add_child(v3_row)

	var scenario_row := HBoxContainer.new()
	scenario_row.add_theme_constant_override("separation", 6)
	var scenario_label := _mk_label("Scenario")
	scenario_label.custom_minimum_size = Vector2(52, 0)
	scenario_row.add_child(scenario_label)
	var scenario_opt := OptionButton.new()
	_themed(scenario_opt)
	scenario_opt.tooltip_text = "Load a scenario preset with seeded tariffs and win/lose conditions"
	for scenario_name in ["Free play", "Bilateral escalation", "Single sector tariff", "Multi-front war"]:
		scenario_opt.add_item(scenario_name)
	scenario_opt.item_selected.connect(_on_scenario_selected)
	scenario_row.add_child(scenario_opt)
	vbox.add_child(scenario_row)

	_currency_panel = CurrencyPanel.new()
	_themed(_currency_panel)
	_currency_panel.visible = false
	_currency_panel.set_anchors_preset(Control.PRESET_TOP_LEFT)
	_currency_panel.offset_left = 12
	_currency_panel.offset_top = 46
	layer.add_child(_currency_panel)
	_ui_panels.append(_currency_panel)
	_currency_panel.action_requested.connect(func(payload: Dictionary) -> void:
		var st: Dictionary = _bridge.request(payload)
		_currency_panel.apply_state(st)
		_apply_currency_map_tint(st))
	_currency_panel.end_turn_requested.connect(func() -> void:
		var st: Dictionary = _bridge.request({"type": "end_turn", "actor": _you()})
		_currency_panel.apply_state(st)
		_apply_currency_map_tint(st))
	_currency_panel.scenario_requested.connect(func(id: String) -> void:
		var st: Dictionary = _bridge.request({"type": "scenario", "scenario_id": id, "actor": _you()})
		_currency_panel.apply_state(st)
		_apply_currency_map_tint(st))
	_currency_panel.reset_requested.connect(func() -> void:
		var st: Dictionary = _bridge.request({"type": "reset", "actor": _you()})
		_currency_panel.apply_state(st)
		_apply_currency_map_tint(st))

	_experiments_panel = ExperimentsPanel.new()
	_themed(_experiments_panel)
	_experiments_panel.visible = false
	_experiments_panel.set_anchors_preset(Control.PRESET_CENTER)
	_experiments_panel.offset_left = -280
	_experiments_panel.offset_top = -250
	_experiments_panel.offset_right = 280
	_experiments_panel.offset_bottom = 250
	layer.add_child(_experiments_panel)
	_ui_panels.append(_experiments_panel)

	var metrics_data := _margin_panel(layer, 230)
	_metrics_panel = metrics_data[0] as PanelContainer
	var m_vbox := metrics_data[1] as VBoxContainer
	var metrics_tabs := TabContainer.new()
	_themed(metrics_tabs)
	metrics_tabs.size_flags_vertical = Control.SIZE_EXPAND_FILL
	m_vbox.add_child(metrics_tabs)

	var metrics_tab := VBoxContainer.new()
	metrics_tab.name = "Metrics"
	metrics_tab.add_theme_constant_override("separation", 3)
	for a in _actors:
		var row := _mk_label(String(a))
		row.clip_text = true
		row.size_flags_horizontal = Control.SIZE_EXPAND_FILL
		row.tooltip_text = "Heat tint = your tariffs vs each actor."
		_metric_labels[a] = row
		metrics_tab.add_child(row)
	metrics_tabs.add_child(metrics_tab)

	var heat_tab := VBoxContainer.new()
	heat_tab.name = "Heat"
	_heat_label = _mk_label("")
	_heat_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_heat_label.tooltip_text = "Tariff heat matrix (selected sector). Heat tint = your tariffs vs each actor."
	heat_tab.add_child(_heat_label)
	metrics_tabs.add_child(heat_tab)

	var wire_tab := VBoxContainer.new()
	wire_tab.name = "Wire"
	wire_tab.add_theme_constant_override("separation", 3)
	_advisor_heading = _mk_label("Advisor:")
	wire_tab.add_child(_advisor_heading)
	_advisor_label = _mk_label("")
	_advisor_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_advisor_label.custom_minimum_size = Vector2(200, 0)
	wire_tab.add_child(_advisor_label)
	_news_heading = _mk_label("News:")
	wire_tab.add_child(_news_heading)
	_news_label = _mk_label("")
	_news_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_news_label.custom_minimum_size = Vector2(200, 0)
	wire_tab.add_child(_news_label)
	metrics_tabs.add_child(wire_tab)

	_info_label = _mk_label("")
	_info_label.set_anchors_preset(Control.PRESET_BOTTOM_LEFT)
	_info_label.offset_left = 12
	_info_label.offset_top = -30
	_info_label.offset_right = 900
	_info_label.offset_bottom = -8
	layer.add_child(_info_label)

	_tooltip = _mk_label("")
	_tooltip.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_tooltip.visible = false
	var tip_bg := StyleBoxFlat.new()
	tip_bg.bg_color = Color(0.07, 0.06, 0.04, 0.92)
	tip_bg.border_color = Color(0.72, 0.58, 0.28, 0.5)
	tip_bg.set_border_width_all(1)
	tip_bg.set_corner_radius_all(4)
	tip_bg.content_margin_left = 6
	tip_bg.content_margin_right = 6
	tip_bg.content_margin_top = 4
	tip_bg.content_margin_bottom = 4
	_tooltip.add_theme_stylebox_override("normal", tip_bg)
	layer.add_child(_tooltip)

	_confirm_reset = ConfirmationDialog.new()
	_confirm_reset.title = "Reset game?"
	_confirm_reset.dialog_text = "Restart from turn 1? Queued tariffs and progress will be lost."
	_confirm_reset.ok_button_text = "Reset"
	_confirm_reset.cancel_button_text = "Cancel"
	_confirm_reset.confirmed.connect(_do_reset)
	layer.add_child(_confirm_reset)

	_build_settings_panel(layer)
	_build_help_panel(layer)
	_apply_advisor_visibility()
	_apply_opponent_selection()
	_anchor_panel(panel, Control.PRESET_TOP_LEFT, 12, 40, 12, 40)
	_anchor_panel(_metrics_panel, Control.PRESET_TOP_RIGHT, -242, 40, -12, 40)
	_refresh_info()


func _slider_row(parent: Container, text: String, min_v: float, max_v: float,
		step: float, value: float, tooltip: String) -> HSlider:
	var row := HBoxContainer.new()
	row.add_theme_constant_override("separation", 8)
	var label := _mk_label(text)
	label.custom_minimum_size = Vector2(105, 0)
	row.add_child(label)
	var slider := HSlider.new()
	slider.min_value = min_v
	slider.max_value = max_v
	slider.step = step
	slider.value = value
	slider.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	slider.tooltip_text = tooltip
	row.add_child(slider)
	parent.add_child(row)
	return slider


func _check_row(parent: Container, text: String, pressed: bool, tooltip: String) -> CheckBox:
	var check := CheckBox.new()
	_themed(check)
	check.text = text
	check.button_pressed = pressed
	check.tooltip_text = tooltip
	parent.add_child(check)
	return check


func _build_settings_panel(layer: CanvasLayer) -> void:
	var data := _margin_panel(layer, 360)
	_settings_panel = data[0] as PanelContainer
	var vbox := data[1] as VBoxContainer
	_settings_panel.visible = false
	vbox.add_child(_mk_label("Settings (saved automatically)"))
	vbox.add_child(_mk_label("Camera"))
	_set_pan_slider = _slider_row(vbox, "Pan speed", 0.2, 2.5, 0.1,
		float(_get_setting("camera", "pan_speed", 1.0)), "Keyboard and edge pan speed")
	_set_pan_slider.value_changed.connect(_on_set_pan_speed)
	_set_zoom_slider = _slider_row(vbox, "Zoom speed", 0.2, 2.5, 0.1,
		float(_get_setting("camera", "zoom_speed", 1.0)), "Wheel zoom step and + / - zoom rate")
	_set_zoom_slider.value_changed.connect(_on_set_zoom_speed)
	_set_smoothing_check = _check_row(vbox, "Smooth camera motion",
		bool(_get_setting("camera", "smoothing", true)), "Ease pan/zoom instead of snapping (off = reduce motion)")
	_set_smoothing_check.toggled.connect(func(pressed: bool) -> void:
		_set_setting("camera", "smoothing", pressed))
	_set_edge_pan_check = _check_row(vbox, "Edge pan (mouse at screen edge)",
		bool(_get_setting("camera", "edge_pan", false)), "Pan when the cursor touches a screen edge")
	_set_edge_pan_check.toggled.connect(func(pressed: bool) -> void:
		_set_setting("camera", "edge_pan", pressed))
	vbox.add_child(_mk_label("Display"))
	_set_ui_scale_slider = _slider_row(vbox, "UI scale", 0.8, 1.6, 0.05,
		float(_get_setting("display", "ui_scale", 1.0)), "Scales the whole interface text and panels")
	_set_ui_scale_slider.value_changed.connect(_on_set_ui_scale)
	_set_window_mode_opt = OptionButton.new()
	_themed(_set_window_mode_opt)
	for mode in WINDOW_MODES:
		_set_window_mode_opt.add_item(String(WINDOW_MODE_LABELS[mode]))
	var mode_idx := WINDOW_MODES.find(String(_get_setting("display", "window_mode", "borderless")))
	_set_window_mode_opt.select(mode_idx if mode_idx >= 0 else 1)
	_set_window_mode_opt.tooltip_text = "Borderless fullscreen fills your screen without exclusive mode switching; applies immediately and is saved"
	_set_window_mode_opt.item_selected.connect(func(index: int) -> void:
		_set_setting("display", "window_mode", String(WINDOW_MODES[clampi(index, 0, WINDOW_MODES.size() - 1)])))
	var window_row := HBoxContainer.new()
	window_row.add_theme_constant_override("separation", 8)
	var window_label := _mk_label("Window mode")
	window_label.custom_minimum_size = Vector2(105, 0)
	window_row.add_child(window_label)
	_set_window_mode_opt.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	window_row.add_child(_set_window_mode_opt)
	vbox.add_child(window_row)
	vbox.add_child(_mk_label("Gameplay"))
	_set_confirm_reset_check = _check_row(vbox, "Confirm before resetting the game",
		bool(_get_setting("gameplay", "confirm_reset", true)), "Ask before discarding the current game")
	_set_confirm_reset_check.toggled.connect(func(pressed: bool) -> void:
		_set_setting("gameplay", "confirm_reset", pressed))
	vbox.add_child(_mk_label("Assistance"))
	_set_advisor_check = _check_row(vbox, "Advisor hints and news",
		bool(_get_setting("assistance", "advisor_hints", true)),
		"Assistance only - hiding hints does not change AI strength")
	_set_advisor_check.toggled.connect(func(pressed: bool) -> void:
		_set_setting("assistance", "advisor_hints", pressed))
	var reset_btn := Button.new()
	_themed(reset_btn)
	reset_btn.text = "Reset all settings to defaults"
	reset_btn.pressed.connect(func() -> void:
		if _settings != null and _settings.has_method("reset_defaults"):
			_settings.reset_defaults())
	vbox.add_child(reset_btn)
	var close_btn := Button.new()
	_themed(close_btn)
	close_btn.text = "Close"
	close_btn.pressed.connect(func() -> void: _settings_panel.hide())
	vbox.add_child(close_btn)
	_anchor_panel(_settings_panel, Control.PRESET_CENTER, -190, -200, 190, 200)


func _on_set_pan_speed(value: float) -> void:
	_set_setting("camera", "pan_speed", value)


func _on_set_zoom_speed(value: float) -> void:
	_set_setting("camera", "zoom_speed", value)


func _on_set_ui_scale(value: float) -> void:
	_set_setting("display", "ui_scale", value)


func _sync_settings_panel() -> void:
	if _set_pan_slider != null:
		_set_pan_slider.set_value_no_signal(float(_get_setting("camera", "pan_speed", 1.0)))
	if _set_zoom_slider != null:
		_set_zoom_slider.set_value_no_signal(float(_get_setting("camera", "zoom_speed", 1.0)))
	if _set_ui_scale_slider != null:
		_set_ui_scale_slider.set_value_no_signal(float(_get_setting("display", "ui_scale", 1.0)))
	if _set_smoothing_check != null:
		_set_smoothing_check.set_pressed_no_signal(bool(_get_setting("camera", "smoothing", true)))
	if _set_edge_pan_check != null:
		_set_edge_pan_check.set_pressed_no_signal(bool(_get_setting("camera", "edge_pan", false)))
	if _set_advisor_check != null:
		_set_advisor_check.set_pressed_no_signal(bool(_get_setting("assistance", "advisor_hints", true)))
	if _set_confirm_reset_check != null:
		_set_confirm_reset_check.set_pressed_no_signal(bool(_get_setting("gameplay", "confirm_reset", true)))
	if _set_window_mode_opt != null:
		var idx := WINDOW_MODES.find(String(_get_setting("display", "window_mode", "borderless")))
		_set_window_mode_opt.select(idx if idx >= 0 else 1)


func _build_help_panel(layer: CanvasLayer) -> void:
	var data := _margin_panel(layer, 440)
	_help_panel = data[0] as PanelContainer
	var vbox := data[1] as VBoxContainer
	_help_panel.visible = false
	vbox.add_child(_mk_label("Getting started"))
	var body := _mk_label("1. Pick You, Partner, and Sector.\n2. Set the tariff, press \"Set tariff (queued)\", then \"End turn\" (Enter).\n\nClicking an actor selects its whole bloc (EU = all 27 members) and sets it as Partner. Drag to pan, wheel to zoom.")
	body.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	body.custom_minimum_size = Vector2(400, 0)
	vbox.add_child(body)
	_help_controls_grid = GridContainer.new()
	_help_controls_grid.columns = 2
	_help_controls_grid.add_theme_constant_override("h_separation", 12)
	_help_controls_grid.add_theme_constant_override("v_separation", 3)
	vbox.add_child(_help_controls_grid)
	_guide_dont_show = _check_row(vbox, "Don't show this again", false, "Hide this guide on the next launches")
	var close_btn := Button.new()
	_themed(close_btn)
	close_btn.text = "Close"
	close_btn.tooltip_text = "Close this guide (Esc)"
	close_btn.pressed.connect(_on_guide_closed)
	vbox.add_child(close_btn)
	_anchor_panel(_help_panel, Control.PRESET_CENTER, -220, -200, 220, 200)


func _show_guide() -> void:
	if _help_panel == null:
		return
	if _help_controls_grid != null:
		for child in _help_controls_grid.get_children():
			_help_controls_grid.remove_child(child)
			child.free()
		var lines: Array = [
			"Drag pan, wheel zoom, click select: Mouse",
		]
		if _settings != null and _settings.has_method("controls_lines"):
			lines.append_array(_settings.controls_lines())
		_help_controls_grid.add_child(_mk_label("Keys"))
		_help_controls_grid.add_child(_mk_label("Action"))
		for line in lines:
			var text := String(line)
			var cut := text.find(": ")
			var action := text if cut < 0 else text.left(cut)
			var keys := "" if cut < 0 else text.substr(cut + 2)
			_help_controls_grid.add_child(_mk_label(keys if keys != "" else "-"))
			_help_controls_grid.add_child(_mk_label(action))
	_help_panel.visible = true


func _toggle_guide() -> void:
	if _help_panel == null:
		return
	if _help_panel.visible:
		_help_panel.hide()
	else:
		_show_guide()


func _on_guide_closed() -> void:
	if _guide_dont_show != null and _guide_dont_show.button_pressed:
		_set_setting("guide", "seen_version", GUIDE_VERSION)
	if _help_panel != null:
		_help_panel.hide()


func _you() -> String:
	if _you_opt == null:
		return "USA"
	return String(_actors[clampi(_you_opt.selected, 0, _actors.size() - 1)])


func _partner() -> String:
	var opts: Array = []
	for a in _actors:
		if a != _you():
			opts.append(a)
	if _partner_opt == null or opts.is_empty():
		return "CHN"
	return String(opts[clampi(_partner_opt.selected, 0, opts.size() - 1)])


func _sector() -> String:
	if _sector_opt == null:
		return "steel_metals"
	return String(_sectors[clampi(_sector_opt.selected, 0, _sectors.size() - 1)])


func _rebuild_partner_options() -> void:
	if _partner_opt == null:
		return
	var prev := ""
	if _partner_opt.item_count > 0 and _partner_opt.selected >= 0:
		prev = _partner_opt.get_item_text(_partner_opt.selected).split(" - ")[0]
	_partner_opt.clear()
	var sel := 0
	var idx := 0
	for a in _actors:
		if a == _you():
			continue
		_partner_opt.add_item(String(a))
		_partner_opt.set_item_tooltip(idx, "%s (%s)" % [String(ACTOR_NAMES.get(a, a)), String(a)])
		if a == prev:
			sel = idx
		idx += 1
	_partner_opt.select(sel)


func _rebuild_sector_options() -> void:
	if _sector_opt == null:
		return
	# Items show display names only (keeps the 230px panel width);
	# the sector code stays in the item tooltip. Selection is kept
	# by index because the list is rebuilt in _sectors order.
	var prev_idx := 0
	if _sector_opt.item_count > 0 and _sector_opt.selected >= 0:
		prev_idx = _sector_opt.selected
	_sector_opt.clear()
	for i in _sectors.size():
		var s: String = _sectors[i]
		_sector_opt.add_item(String(SECTOR_NAMES.get(s, s)))
		_sector_opt.set_item_tooltip(i, "%s (%s)" % [String(SECTOR_NAMES.get(s, s)), s])
	_sector_opt.select(clampi(prev_idx, 0, maxi(0, _sectors.size() - 1)))


func _set_status(text: String) -> void:
	if _status_label == null:
		return
	var prefix := ""
	if not _state.is_empty():
		prefix = "Turn %d\n" % int(_state.get("turn", 1))
	var full := prefix + text
	# One clipped line on the top bar; the full text lives in the tooltip.
	_status_label.text = full.strip_edges().replace("\n", " - ")
	_status_label.tooltip_text = full.strip_edges() if full.strip_edges() != "" else full


func _send(payload: Dictionary) -> Dictionary:
	if _bridge == null:
		return {}
	var resp: Dictionary = _bridge.request(payload)
	if resp.is_empty():
		_set_status("Engine offline (see terminal errors). Map still browsable.")
	return resp


func _merged_tariff(you: String, partner: String, sector: String) -> float:
	var value := 0.0
	if _state.has("tariffs"):
		value = float(_state["tariffs"].get(you, {}).get(partner, {}).get(sector, 0.0))
	if _state.has("pending"):
		var queued: Dictionary = _state["pending"].get(you, {}).get(partner, {})
		if queued.has(sector):
			value = float(queued[sector])
	return value


func _refresh_heat() -> void:
	_actor_display.clear()
	var you := _you()
	for partner in _actors:
		var base: Color = ACTOR_COLORS.get(partner, NEUTRAL)
		if partner != you and not _state.is_empty():
			var total := 0.0
			for s in _sectors:
				total += _merged_tariff(you, partner, s)
			var avg := total / float(maxi(1, _sectors.size()))
			base = base.lerp(HOT, clampf(avg / 0.5, 0.0, 1.0))
		_actor_display[partner] = base
	for code in _regions:
		_apply(code)


func _refresh_metrics() -> void:
	if _metric_labels.is_empty():
		return
	var metrics: Dictionary = _state.get("metrics", {})
	for a in _actors:
		var row := _metric_labels.get(a) as Label
		if row == null:
			continue
		if metrics.has(a):
			var m: Dictionary = metrics[a]
			row.text = "%s GDP %s Appr %s Rev %s Bal %s Emp %s" % [
				a, str(m.get("gdp_index", "-")), str(m.get("approval", "-")),
				str(m.get("tariff_revenue", "-")), str(m.get("trade_balance_bn", "-")),
				str(m.get("employment_signal", "-")),
			]
			row.add_theme_color_override(
				"font_color", Color(1.0, 0.85, 0.35) if a == _you() else Color(0.92, 0.92, 0.92)
			)
		else:
			row.text = String(a)


func _sync_slider_to_state() -> void:
	if _tariff_slider == null or _tariff_value_label == null:
		return
	var v := _merged_tariff(_you(), _partner(), _sector())
	_tariff_slider.set_value_no_signal(v)
	_tariff_value_label.text = "%d%%" % int(round(v * 100.0))
	_refresh_flow_label()


func _refresh_flow_label() -> void:
	if _flow_label == null:
		return
	var flows: Dictionary = _state.get("baseline_flows", {})
	var you := _you()
	var partner := _partner()
	var sector := _sector()
	var imports_from: Dictionary = flows.get(you, {}).get(partner, {})
	var exports_to: Dictionary = flows.get(partner, {}).get(you, {})
	var imp := float(imports_from.get(sector, 0.0))
	var exp := float(exports_to.get(sector, 0.0))
	var imp_total := 0.0
	for exporter in flows.get(you, {}):
		imp_total += float(flows[you][exporter].get(sector, 0.0))
	var exp_total := 0.0
	for importer in flows:
		exp_total += float(flows[importer].get(you, {}).get(sector, 0.0))
	var imp_share := 100.0 * imp / imp_total if imp_total > 0.0 else 0.0
	var exp_share := 100.0 * exp / exp_total if exp_total > 0.0 else 0.0
	_flow_label.text = "Baseline %s trade with %s:\nImports from %s $%.1fbn (%.1f%% of your sector imports)\nExports to %s $%.1fbn (%.1f%% of your sector exports)\nBalance $%.1fbn" % [
		String(SECTOR_NAMES.get(sector, sector)), partner,
		partner, imp, imp_share,
		partner, exp, exp_share,
		exp - imp,
	]


func _apply_state(state: Dictionary) -> void:
	if state.is_empty():
		return
	if String(state.get("type", "")) == "error":
		_set_status("Engine error: " + String(state.get("message", "?")))
		return
	_state = state
	if state.has("actors"):
		_actors = Array(state["actors"])
	if state.has("sectors"):
		_sectors = Array(state["sectors"])
	_rebuild_partner_options()
	_rebuild_sector_options()
	_refresh_heat()
	_refresh_metrics()
	_refresh_heat_matrix_label()
	_refresh_advisor_news()
	_sync_slider_to_state()
	if state.has("events"):
		var lines := ""
		for e in state["events"]:
			lines += String(e) + "\n"
		_set_status(lines.strip_edges())
	var terminal: Dictionary = state.get("terminal", {})
	if String(terminal.get("status", "ongoing")) != "ongoing":
		_set_status("GAME OVER (%s): %s - press Reset game to play again." % [
			String(terminal.get("status", "")), String(terminal.get("reason", "")),
		])
	print("EngineBridge: turn ", _state.get("turn", 1), " state applied")


func _refresh_info() -> void:
	if _info_label == null:
		return
	if _selected_actor != "":
		var members: Array = _members_by_actor.get(_selected_actor, [])
		var txt := "Selected: %s (%s)" % [ACTOR_NAMES.get(_selected_actor, _selected_actor), _selected_actor]
		if members.size() > 1:
			txt += " - %d regions" % members.size()
		if _selected != "" and members.size() > 1:
			txt += " - clicked %s (%s)" % [String(_regions[_selected]["name"]), _display_code(_selected)]
		if _selected_actor != _you():
			txt += " - set as Partner"
		_info_label.text = txt
		return
	if _selected != "":
		var reg: Dictionary = _regions.get(_selected, {})
		_info_label.text = "Selected: %s (%s)" % [String(reg.get("name", _selected)), _display_code(_selected)]
		return
	if _hovered == "":
		_info_label.text = "Drag to pan - wheel or + / - to zoom - hover a region, click to select its actor (EU selects the whole bloc)."
		return
	var hover_reg: Dictionary = _regions.get(_hovered, {})
	var txt := "%s (%s)" % [String(hover_reg.get("name", _hovered)), _display_code(_hovered)]
	if _hovered_actor != "":
		txt += " - %s (%s)" % [ACTOR_NAMES.get(_hovered_actor, _hovered_actor), _hovered_actor]
		var members: Array = _members_by_actor.get(_hovered_actor, [])
		if members.size() > 1:
			txt += " - click to select the %d-region bloc" % members.size()
	_info_label.text = "Hover: " + txt


func _on_you_changed(_index: int) -> void:
	_rebuild_partner_options()
	_refresh_heat()
	_refresh_metrics()
	_sync_slider_to_state()


func _on_partner_changed(_index: int) -> void:
	_sync_slider_to_state()


func _on_sector_changed(_index: int) -> void:
	_sync_slider_to_state()
	_refresh_heat_matrix_label()


func _on_tariff_value_changed(value: float) -> void:
	if _tariff_value_label != null:
		_tariff_value_label.text = "%d%%" % int(round(value * 100.0))


func _on_set_tariff_pressed() -> void:
	var resp := _send({
		"type": "set_tariff", "actor": _you(), "partner": _partner(),
		"sector": _sector(), "level": _tariff_slider.value,
	})
	if not resp.is_empty():
		_apply_state(resp)


func _on_v2_action(kind_name: String) -> void:
	# Queued engine-side; outcomes are never computed in Godot.
	var resp := _send({
		"type": kind_name, "actor": _you(), "partner": _partner(),
		"sector": _sector(), "tier": "medium",
	})
	if not resp.is_empty():
		_apply_state(resp)


func _on_v3_action(kind_name: String, partner_override: String, sector_override: String) -> void:
	# Queued engine-side (schema v3 kinds); outcomes never computed here.
	var payload := {
		"type": kind_name, "actor": _you(),
		"partner": _partner() if partner_override == "" else partner_override,
		"sector": _sector() if sector_override == "" else sector_override,
		"tier": "medium",
	}
	var resp := _send(payload)
	if not resp.is_empty():
		_apply_state(resp)


func _on_scenario_selected(index: int) -> void:
	var scenario_ids := ["", "bilateral_escalation", "single_sector_tariff", "multi_front_war"]
	var scenario_id := String(scenario_ids[clampi(index, 0, scenario_ids.size() - 1)])
	if scenario_id == "":
		var resp := _send({"type": "reset", "actor": _you()})
		if not resp.is_empty():
			_apply_state(resp)
		return
	var resp := _send({"type": "scenario", "scenario_id": scenario_id, "actor": _you()})
	if not resp.is_empty():
		_apply_state(resp)


func _refresh_heat_matrix_label() -> void:
	if _heat_label == null or _state.is_empty():
		return
	var sector := _sector()
	var you := _you()
	var lines := "%s tariffs (%s):" % [you, sector]
	for partner in _actors:
		if partner != you:
			lines += "\n  -> %s %d%%" % [partner, int(round(_merged_tariff(you, partner, sector) * 100.0))]
	_heat_label.text = lines


func _refresh_advisor_news() -> void:
	# Display only: sentences are templated by the Python advisor
	# (src/tradewar/advisor/) and arrive in the engine state.
	if _advisor_label != null:
		var lines := ""
		for line in _state.get("advisor", []):
			lines += String(line) + "\n"
		_advisor_label.text = lines.strip_edges()
	if _news_label != null:
		var lines := ""
		for line in _state.get("news", []):
			lines += String(line) + "\n"
		_news_label.text = lines.strip_edges()


func _difficulty() -> String:
	if _difficulty_opt == null:
		return String(_get_setting("gameplay", "difficulty", "normal"))
	var idx := clampi(_difficulty_opt.selected, 0, DIFFICULTIES.size() - 1)
	return String(DIFFICULTIES[idx])


func _apply_opponent_selection() -> void:
	if _bridge == null:
		return
	_bridge.set("opponent_core", "")
	if _spectator_check != null and _spectator_check.button_pressed:
		# Spectator mode is classical-only in v1 (questions.md 8.7):
		# empty difficulty keeps the per-actor classical roster.
		_bridge.set("difficulty", "")
		_bridge.set("learned_checkpoint", "")
		return
	var difficulty := _difficulty()
	_bridge.set("difficulty", difficulty)
	_bridge.set("learned_checkpoint", LEARNED_CHECKPOINT if difficulty == "hard" else "")


func _update_difficulty_tooltip() -> void:
	# The always-visible description was deleted; its text now lives
	# only in this tooltip, kept in sync with the selection.
	if _difficulty_opt == null:
		return
	if _spectator_check != null and _spectator_check.button_pressed:
		_difficulty_opt.tooltip_text = "Spectator uses the classical roster (v1). Difficulty disabled."
	else:
		_difficulty_opt.tooltip_text = "%s Applies from your next End Turn." % String(DIFFICULTY_LABELS.get(_difficulty(), ""))


func _on_difficulty_changed(index: int) -> void:
	var difficulty := String(DIFFICULTIES[clampi(index, 0, DIFFICULTIES.size() - 1)])
	_update_difficulty_tooltip()
	_set_setting("gameplay", "difficulty", difficulty)
	_apply_opponent_selection()


func _on_spectator_toggled(pressed: bool) -> void:
	_set_setting("gameplay", "spectator", pressed)
	if _difficulty_opt != null:
		_difficulty_opt.disabled = pressed
	_update_difficulty_tooltip()
	_apply_opponent_selection()


func _on_setting_changed(section: String, key: String, _value: Variant) -> void:
	if section == "display" and key == "ui_scale":
		_apply_ui_scale()
	elif section == "assistance" and key == "advisor_hints":
		_apply_advisor_visibility()
	elif section == "gameplay" and key == "difficulty" and _difficulty_opt != null:
		var idx := DIFFICULTIES.find(String(_value))
		if idx >= 0 and _difficulty_opt.selected != idx:
			_difficulty_opt.select(idx)
			_update_difficulty_tooltip()
		_apply_opponent_selection()
	elif section == "gameplay" and key == "spectator" and _spectator_check != null:
		if _spectator_check.button_pressed != bool(_value):
			_spectator_check.set_pressed_no_signal(bool(_value))
			_on_spectator_toggled(bool(_value))
	_sync_settings_panel()


func _on_viewport_size_changed() -> void:
	# Below about 1150px wide the metrics panel starts hidden so the
	# map stays usable at the 960x540 minimum window size. Resizing
	# only toggles this panel; it never moves the camera (the camera
	# refits only on an explicit reset-view press).
	if _metrics_panel != null:
		_metrics_panel.visible = get_viewport_rect().size.x >= 1150.0


func _apply_advisor_visibility() -> void:
	var show := bool(_get_setting("assistance", "advisor_hints", true))
	for node in [_advisor_heading, _advisor_label, _news_heading, _news_label]:
		if node != null:
			(node as Control).visible = show


func _on_end_turn_pressed() -> void:
	_apply_opponent_selection()
	var resp := {}
	if _spectator_check != null and _spectator_check.button_pressed:
		resp = _send({"type": "end_turn", "spectator": true})
	else:
		resp = _send({"type": "end_turn", "actor": _you()})
	if not resp.is_empty():
		_apply_state(resp)


func _on_reset_pressed() -> void:
	if bool(_get_setting("gameplay", "confirm_reset", true)) and _confirm_reset != null:
		_confirm_reset.popup_centered()
	else:
		_do_reset()


func _do_reset() -> void:
	var resp := _send({"type": "reset", "actor": _you()})
	if not resp.is_empty():
		_apply_state(resp)


func _on_toggle_setting_mode() -> void:
	var to_currency: bool = (String(_bridge.setting_mode) != "currency_war")
	_bridge.setting_mode = "currency_war" if to_currency else "trade_war"
	if _mode_btn != null:
		_mode_btn.text = "Trade War" if to_currency else "Currency War"
	if _trade_panel != null:
		_trade_panel.visible = not to_currency
	if _metrics_panel != null:
		_metrics_panel.visible = not to_currency
	if _currency_panel != null:
		_currency_panel.visible = to_currency
	if to_currency:
		var st: Dictionary = _bridge.request({"type": "get_state", "actor": _you()})
		_currency_panel.apply_state(st)
		_apply_currency_map_tint(st)
	else:
		_actor_display.clear()
		for a in _actors:
			_apply_actor(String(a))
		_apply_state(_send({"type": "get_state"}))


func _apply_currency_map_tint(state: Dictionary) -> void:
	if state.is_empty():
		return
	var fx_map: Dictionary = state.get("fx_index", {})
	var weak_color := Color(0.86, 0.28, 0.18)
	var strong_color := Color(0.20, 0.56, 0.88)
	for a in _actors:
		var aid: String = String(a)
		var base: Color = ACTOR_COLORS.get(aid, NEUTRAL)
		var fx: float = float(fx_map.get(aid, 1.0))
		var diff: float = clampf((fx - 1.0) / 0.30, -1.0, 1.0)
		if diff < 0.0:
			_actor_display[aid] = base.lerp(weak_color, -diff * 0.65)
		else:
			_actor_display[aid] = base.lerp(strong_color, diff * 0.65)
		_apply_actor(aid)
