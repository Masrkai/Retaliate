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
var _hovered := ""
var _selected := ""
var _press_screen := Vector2.ZERO
var _pressing := false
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
var _status_label: Label = null
var _info_label: Label = null
var _metric_labels := {}  # actor -> Label
var _spectator_check: CheckBox = null
var _opponent_opt: OptionButton = null
var _advisor_label: Label = null
var _news_label: Label = null
var _heat_label: Label = null
# M6 learned opponent checkpoint (Hard preset from the M5 league;
# selection rule in docs/questions.md section 9.5). Empty-safe: the
# engine errors loudly if the checkpoint is missing.
const LEARNED_CHECKPOINT := "models/m4_ppo_long2.npz"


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
			"name": String(meta.get(code, {}).get("name", code)),
		}
	print("MapView: built ", _regions.size(), " regions")
	_build_actor_labels(world, label_sums)

	var layer := CanvasLayer.new()
	layer.layer = 10
	add_child(layer)
	_bridge = $EngineBridge
	_build_ui(layer)
	_apply_state(_send({"type": "get_state"}))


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
	if code == _selected:
		fill = base.lightened(0.45)
		border = BORDER_HOT
	elif code == _hovered:
		fill = base.lightened(0.25)
		border = BORDER_HOT
	for poly in reg["polys"]:
		(poly as Polygon2D).color = fill
	for line in reg["lines"]:
		(line as Line2D).default_color = border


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


func _process(_delta: float) -> void:
	var hit := _pick(get_global_mouse_position())
	if hit != _hovered:
		var old := _hovered
		_hovered = hit
		_apply(old)
		_apply(_hovered)
		_refresh_info()
	# World-space labels: counter-scale so text stays constant screen size.
	var cam := get_viewport().get_camera_2d()
	if cam != null:
		var s := 1.0 / cam.zoom.x
		for node in _actor_labels.values():
			(node as Node2D).scale = Vector2(s, s)


func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventMouseButton:
		var mb := event as InputEventMouseButton
		if mb.button_index == MOUSE_BUTTON_LEFT:
			if mb.pressed:
				_pressing = true
				_press_screen = mb.position
			elif _pressing:
				_pressing = false
				if mb.position.distance_to(_press_screen) < 6.0:
					var old := _selected
					_selected = _pick(get_global_mouse_position())
					_apply(old)
					_apply(_selected)
					if _selected != "":
						var reg: Dictionary = _regions[_selected]
						print("selected: ", _selected, " (", reg["name"], ") actor=", reg["actor"] if reg["actor"] != "" else "-")
					_refresh_info()


func _build_actor_labels(world: Node2D, sums: Dictionary) -> void:
	for actor in sums:
		var entry: Array = sums[actor]
		var node := Node2D.new()
		node.name = "Label_" + actor
		node.position = (entry[0] as Vector2) / float(maxi(1, int(entry[1])))
		world.add_child(node)
		_actor_labels[actor] = node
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
	return label


func _build_ui(layer: CanvasLayer) -> void:
	var help := _mk_label("Right/middle-drag pan - wheel zoom - hover highlights, click selects")
	help.position = Vector2(12, 6)
	layer.add_child(help)

	var panel := PanelContainer.new()
	panel.position = Vector2(12, 34)
	panel.custom_minimum_size = Vector2(252, 0)
	var margin := MarginContainer.new()
	for side in ["left", "right", "top", "bottom"]:
		margin.add_theme_constant_override("margin_" + side, 10)
	var vbox := VBoxContainer.new()
	vbox.add_theme_constant_override("separation", 6)
	margin.add_child(vbox)
	panel.add_child(margin)
	layer.add_child(panel)

	vbox.add_child(_mk_label("Decision panel (M2 engine)"))
	vbox.add_child(_mk_label("You control:"))
	_you_opt = OptionButton.new()
	for a in _actors:
		_you_opt.add_item("%s - %s" % [a, ACTOR_NAMES.get(a, a)])
	_you_opt.item_selected.connect(_on_you_changed)
	vbox.add_child(_you_opt)

	vbox.add_child(_mk_label("Partner:"))
	_partner_opt = OptionButton.new()
	_rebuild_partner_options()
	vbox.add_child(_partner_opt)

	vbox.add_child(_mk_label("Sector:"))
	_sector_opt = OptionButton.new()
	_rebuild_sector_options()
	vbox.add_child(_sector_opt)

	vbox.add_child(_mk_label("Tariff level:"))
	_tariff_slider = HSlider.new()
	_tariff_slider.min_value = 0.0
	_tariff_slider.max_value = 1.0
	_tariff_slider.step = 0.05
	_tariff_slider.value = 0.1
	_tariff_slider.value_changed.connect(_on_tariff_value_changed)
	vbox.add_child(_tariff_slider)
	_tariff_value_label = _mk_label("10%")
	vbox.add_child(_tariff_value_label)

	var set_btn := Button.new()
	set_btn.text = "Set tariff (queued)"
	set_btn.pressed.connect(_on_set_tariff_pressed)
	vbox.add_child(set_btn)
	var end_btn := Button.new()
	end_btn.text = "End turn"
	end_btn.pressed.connect(_on_end_turn_pressed)
	vbox.add_child(end_btn)
	var reset_btn := Button.new()
	reset_btn.text = "Reset game"
	reset_btn.pressed.connect(_on_reset_pressed)
	vbox.add_child(reset_btn)

	vbox.add_child(_mk_label("Opponents:"))
	_opponent_opt = OptionButton.new()
	_opponent_opt.add_item("Classical roster")
	_opponent_opt.add_item("Learned (Hard checkpoint)")
	vbox.add_child(_opponent_opt)
	_spectator_check = CheckBox.new()
	_spectator_check.text = "Spectator mode (AI vs AI, classical only in v1)"
	vbox.add_child(_spectator_check)

	_status_label = _mk_label("Waiting for engine...")
	_status_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_status_label.custom_minimum_size = Vector2(232, 0)
	vbox.add_child(_status_label)

	var metrics_panel := PanelContainer.new()
	metrics_panel.position = Vector2(860, 34)
	metrics_panel.custom_minimum_size = Vector2(280, 0)
	var m_margin := MarginContainer.new()
	for side in ["left", "right", "top", "bottom"]:
		m_margin.add_theme_constant_override("margin_" + side, 10)
	var m_vbox := VBoxContainer.new()
	m_vbox.add_theme_constant_override("separation", 4)
	m_margin.add_child(m_vbox)
	metrics_panel.add_child(m_margin)
	layer.add_child(metrics_panel)
	m_vbox.add_child(_mk_label("Metrics"))
	m_vbox.add_child(_mk_label("Heat tint = your tariffs vs each actor."))
	for a in _actors:
		var row := _mk_label(String(a))
		_metric_labels[a] = row
		m_vbox.add_child(row)

	m_vbox.add_child(_mk_label("Tariff heat matrix (selected sector):"))
	_heat_label = _mk_label("")
	_heat_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	m_vbox.add_child(_heat_label)
	m_vbox.add_child(_mk_label("Advisor:"))
	_advisor_label = _mk_label("")
	_advisor_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_advisor_label.custom_minimum_size = Vector2(260, 0)
	m_vbox.add_child(_advisor_label)
	m_vbox.add_child(_mk_label("News:"))
	_news_label = _mk_label("")
	_news_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_news_label.custom_minimum_size = Vector2(260, 0)
	m_vbox.add_child(_news_label)

	_info_label = _mk_label("")
	_info_label.position = Vector2(12, 612)
	layer.add_child(_info_label)
	_refresh_info()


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
		_partner_opt.add_item("%s - %s" % [a, ACTOR_NAMES.get(a, a)])
		if a == prev:
			sel = idx
		idx += 1
	_partner_opt.select(sel)


func _rebuild_sector_options() -> void:
	if _sector_opt == null:
		return
	var prev := ""
	if _sector_opt.item_count > 0 and _sector_opt.selected >= 0:
		prev = _sector_opt.get_item_text(_sector_opt.selected).split(" - ")[0]
	_sector_opt.clear()
	var sel := 0
	for i in _sectors.size():
		var s: String = _sectors[i]
		_sector_opt.add_item("%s - %s" % [s, SECTOR_NAMES.get(s, s)])
		if s == prev:
			sel = i
	_sector_opt.select(sel)


func _set_status(text: String) -> void:
	if _status_label == null:
		return
	var prefix := ""
	if not _state.is_empty():
		prefix = "Turn %d\n" % int(_state.get("turn", 1))
	_status_label.text = prefix + text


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
			row.text = "%s GDP %s Appr %s Rev %s" % [
				a, str(m.get("gdp_index", "-")), str(m.get("approval", "-")),
				str(m.get("tariff_revenue", "-")),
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
	print("EngineBridge: turn ", _state.get("turn", 1), " state applied")


func _refresh_info() -> void:
	if _info_label == null:
		return
	var code := _selected if _selected != "" else _hovered
	if code == "":
		_info_label.text = "Hover a region for its name - click to select."
		return
	var reg: Dictionary = _regions.get(code, {})
	var actor := String(reg.get("actor", ""))
	var txt := "%s (%s)" % [String(reg.get("name", code)), code]
	if actor != "":
		txt += " - actor %s (%s)" % [actor, ACTOR_NAMES.get(actor, actor)]
	_info_label.text = ("Selected: " if _selected != "" else "Hover: ") + txt


func _on_you_changed(_index: int) -> void:
	_rebuild_partner_options()
	_refresh_heat()
	_refresh_metrics()
	_sync_slider_to_state()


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


func _apply_opponent_selection() -> void:
	if _bridge == null:
		return
	if _opponent_opt != null and _opponent_opt.selected == 1 and not (_spectator_check != null and _spectator_check.button_pressed):
		_bridge.set("opponent_core", "learned")
		_bridge.set("learned_checkpoint", LEARNED_CHECKPOINT)
	else:
		# Spectator mode is classical-only in v1 (questions.md 8.7).
		_bridge.set("opponent_core", "")
		_bridge.set("learned_checkpoint", "")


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
	var resp := _send({"type": "reset", "actor": _you()})
	if not resp.is_empty():
		_apply_state(resp)
