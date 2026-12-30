class_name ExperimentsPanel
extends PanelContainer
## Interactive Experiments Lab panel for live strategy and ML experiments.
##
## Runs zero ML logic in GDScript: every "Run" click invokes
## `src/tradewar/experiments/runner.py` via one-shot JSON request/response
## files (same protocol philosophy as engine_bridge.gd).

const RUNNER_REL_PATH: String = "src/tradewar/experiments/runner.py"
const REQ_FILENAME: String = "retaliate_exp_req.json"
const RESP_FILENAME: String = "retaliate_exp_resp.json"

var _tabs: TabContainer = null
var _status_lbl: Label = null
var _save_plot_chk: CheckButton = null
var _run_btn: Button = null
var _summary_box: RichTextLabel = null
var _chart: ExperimentChart = null

# Tab 0: Q-Learning & Game Tree
var _q_episodes: SpinBox = null
var _q_horizon: SpinBox = null
var _q_alpha: SpinBox = null
var _q_gamma: SpinBox = null
var _q_depth: SpinBox = null
var _q_opp: OptionButton = null

# Tab 1: Active Learning
var _al_strategy: OptionButton = null
var _al_oracle: OptionButton = null
var _al_pool: SpinBox = null
var _al_budget: SpinBox = null
var _al_batch: SpinBox = null

# Tab 2: Concept Drift
var _cd_actor: OptionButton = null
var _cd_focal: OptionButton = null
var _cd_before: OptionButton = null
var _cd_after: OptionButton = null
var _cd_turns: SpinBox = null
var _cd_drift_turn: SpinBox = null
var _cd_shock: CheckButton = null

var _python_exe: String = ""
var _repo_root: String = ""


func _init() -> void:
	custom_minimum_size = Vector2(560, 500)
	clip_contents = true
	_detect_paths()
	_build_ui()


func _detect_paths() -> void:
	var res_dir: String = ProjectSettings.globalize_path("res://")
	var dir_path: String = res_dir.trim_suffix("/")
	# godot/ lives inside repo root
	if dir_path.ends_with("/godot") or dir_path.ends_with("\\godot"):
		_repo_root = dir_path.get_base_dir()
	else:
		_repo_root = dir_path
	_python_exe = _find_python()


func _find_python() -> String:
	var candidates: PackedStringArray = PackedStringArray(["python3", "python"])
	var out: Array = []
	for cand in candidates:
		out.clear()
		var code: int = OS.execute(cand, PackedStringArray(["--version"]), out, true)
		if code == 0:
			return cand
	return "python3"


func _build_ui() -> void:
	var outer := MarginContainer.new()
	outer.add_theme_constant_override("margin_left", 10)
	outer.add_theme_constant_override("margin_right", 10)
	outer.add_theme_constant_override("margin_top", 8)
	outer.add_theme_constant_override("margin_bottom", 8)
	add_child(outer)

	var vbox := VBoxContainer.new()
	vbox.add_theme_constant_override("separation", 6)
	outer.add_child(vbox)

	# Header
	var hdr := HBoxContainer.new()
	vbox.add_child(hdr)
	var title := Label.new()
	title.text = "Experiments Lab"
	title.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	title.add_theme_font_size_override("font_size", 15)
	hdr.add_child(title)

	var close_btn := Button.new()
	close_btn.text = "✕"
	close_btn.tooltip_text = "Close Experiments Lab"
	close_btn.pressed.connect(func() -> void: visible = false)
	hdr.add_child(close_btn)

	# Tabs
	_tabs = TabContainer.new()
	_tabs.custom_minimum_size = Vector2(540, 128)
	vbox.add_child(_tabs)
	_build_q_tab()
	_build_al_tab()
	_build_cd_tab()

	# Controls bar
	var bar := HBoxContainer.new()
	bar.add_theme_constant_override("separation", 10)
	vbox.add_child(bar)

	_run_btn = Button.new()
	_run_btn.text = "▶ Run Experiment"
	_run_btn.custom_minimum_size = Vector2(150, 30)
	_run_btn.pressed.connect(_on_run_pressed)
	bar.add_child(_run_btn)

	_save_plot_chk = CheckButton.new()
	_save_plot_chk.text = "Save PNG"
	_save_plot_chk.button_pressed = true
	_save_plot_chk.tooltip_text = "Save report-ready PNG chart to runs/experiments/ (requires matplotlib)"
	bar.add_child(_save_plot_chk)

	_status_lbl = Label.new()
	_status_lbl.text = "Ready."
	_status_lbl.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_status_lbl.clip_text = true
	_status_lbl.add_theme_font_size_override("font_size", 12)
	bar.add_child(_status_lbl)

	# Chart
	_chart = ExperimentChart.new()
	_chart.custom_minimum_size = Vector2(536, 170)
	vbox.add_child(_chart)

	# Summary text
	_summary_box = RichTextLabel.new()
	_summary_box.custom_minimum_size = Vector2(536, 108)
	_summary_box.fit_content = false
	_summary_box.scroll_active = true
	_summary_box.add_theme_font_size_override("normal_font_size", 12)
	_summary_box.text = "Choose parameters above and click Run Experiment."
	vbox.add_child(_summary_box)


func _make_spin(min_v: float, max_v: float, step_v: float, val: float, w: float = 82.0) -> SpinBox:
	var s := SpinBox.new()
	s.min_value = min_v
	s.max_value = max_v
	s.step = step_v
	s.value = val
	s.custom_minimum_size = Vector2(w, 0)
	return s


func _make_opt(items: PackedStringArray, selected: int = 0) -> OptionButton:
	var o := OptionButton.new()
	for it in items:
		o.add_item(it)
	if items.size() > 0:
		o.select(clampi(selected, 0, items.size() - 1))
	return o


func _labeled(grid: GridContainer, text: String, ctrl: Control) -> void:
	var l := Label.new()
	l.text = text
	l.add_theme_font_size_override("font_size", 12)
	grid.add_child(l)
	grid.add_child(ctrl)


func _build_q_tab() -> void:
	var pad := MarginContainer.new()
	pad.name = "Q-Learn & Tree"
	pad.add_theme_constant_override("margin_left", 8)
	pad.add_theme_constant_override("margin_top", 8)
	_tabs.add_child(pad)

	var grid := GridContainer.new()
	grid.columns = 6
	grid.add_theme_constant_override("h_separation", 8)
	grid.add_theme_constant_override("v_separation", 6)
	pad.add_child(grid)

	_q_episodes = _make_spin(20, 1500, 10, 250)
	_q_horizon = _make_spin(4, 24, 1, 10)
	_q_depth = _make_spin(1, 6, 1, 4)
	_q_alpha = _make_spin(0.01, 0.9, 0.05, 0.20)
	_q_gamma = _make_spin(0.1, 0.99, 0.05, 0.90)
	_q_opp = _make_opt(PackedStringArray(["tit_for_tat", "hold", "always_devalue", "random"]), 0)

	_labeled(grid, "Episodes:", _q_episodes)
	_labeled(grid, "Horizon:", _q_horizon)
	_labeled(grid, "Tree Depth:", _q_depth)
	_labeled(grid, "Alpha (α):", _q_alpha)
	_labeled(grid, "Gamma (γ):", _q_gamma)
	_labeled(grid, "Opponent:", _q_opp)


func _build_al_tab() -> void:
	var pad := MarginContainer.new()
	pad.name = "Active Learn"
	pad.add_theme_constant_override("margin_left", 8)
	pad.add_theme_constant_override("margin_top", 8)
	_tabs.add_child(pad)

	var grid := GridContainer.new()
	grid.columns = 4
	grid.add_theme_constant_override("h_separation", 10)
	grid.add_theme_constant_override("v_separation", 6)
	pad.add_child(grid)

	_al_strategy = _make_opt(PackedStringArray(["entropy", "margin", "least_confidence", "committee", "random"]), 0)
	_al_oracle = _make_opt(PackedStringArray(["inflation_averse", "band_keeper", "beggar_thy_neighbor", "reserve_guardian", "fx_opportunist"]), 0)
	_al_pool = _make_spin(100, 600, 20, 240)
	_al_budget = _make_spin(20, 200, 10, 80)
	_al_batch = _make_spin(2, 25, 1, 8)

	_labeled(grid, "Query Strategy:", _al_strategy)
	_labeled(grid, "Oracle Core:", _al_oracle)
	_labeled(grid, "Pool Size:", _al_pool)
	_labeled(grid, "Query Budget:", _al_budget)
	_labeled(grid, "Batch Size:", _al_batch)


func _build_cd_tab() -> void:
	var pad := MarginContainer.new()
	pad.name = "Concept Drift"
	pad.add_theme_constant_override("margin_left", 8)
	pad.add_theme_constant_override("margin_top", 8)
	_tabs.add_child(pad)

	var grid := GridContainer.new()
	grid.columns = 6
	grid.add_theme_constant_override("h_separation", 8)
	grid.add_theme_constant_override("v_separation", 6)
	pad.add_child(grid)

	var pols := PackedStringArray(["band_keeper", "beggar_thy_neighbor", "inflation_averse", "reserve_guardian", "fx_opportunist", "do_nothing", "always_devalue"])
	var actors := PackedStringArray(["USA", "CHN", "EU", "JPN", "IND", "MEX", "CAN", "BRA"])

	_cd_actor = _make_opt(actors, 0)
	_cd_focal = _make_opt(pols, 0)
	_cd_before = _make_opt(pols, 0)
	_cd_after = _make_opt(pols, 1)
	_cd_turns = _make_spin(8, 50, 2, 24)
	_cd_drift_turn = _make_spin(3, 48, 1, 12)
	_cd_shock = CheckButton.new()
	_cd_shock.text = "FX Shock"
	_cd_shock.button_pressed = true

	_labeled(grid, "Actor:", _cd_actor)
	_labeled(grid, "Focal:", _cd_focal)
	_labeled(grid, "Turns:", _cd_turns)
	_labeled(grid, "Opp Before:", _cd_before)
	_labeled(grid, "Opp After:", _cd_after)
	_labeled(grid, "Drift Turn:", _cd_drift_turn)
	grid.add_child(_cd_shock)


func _build_request() -> Dictionary:
	var idx: int = _tabs.current_tab
	if idx == 0:
		return {
			"experiment": "q_and_tree",
			"save_plot": _save_plot_chk.button_pressed,
			"params": {
				"episodes": int(_q_episodes.value),
				"horizon": int(_q_horizon.value),
				"alpha": float(_q_alpha.value),
				"gamma": float(_q_gamma.value),
				"tree_depth": int(_q_depth.value),
				"opponent_policy": _q_opp.get_item_text(_q_opp.selected),
			},
		}
	if idx == 1:
		return {
			"experiment": "active_learning",
			"save_plot": _save_plot_chk.button_pressed,
			"params": {
				"strategy": _al_strategy.get_item_text(_al_strategy.selected),
				"oracle_core": _al_oracle.get_item_text(_al_oracle.selected),
				"pool_size": int(_al_pool.value),
				"query_budget": int(_al_budget.value),
				"batch_size": int(_al_batch.value),
			},
		}
	return {
		"experiment": "concept_drift",
		"save_plot": _save_plot_chk.button_pressed,
		"params": {
			"focal_actor": _cd_actor.get_item_text(_cd_actor.selected),
			"focal_policy": _cd_focal.get_item_text(_cd_focal.selected),
			"opponent_before": _cd_before.get_item_text(_cd_before.selected),
			"opponent_after": _cd_after.get_item_text(_cd_after.selected),
			"turns": int(_cd_turns.value),
			"drift_turn": int(_cd_drift_turn.value),
			"shock_enabled": _cd_shock.button_pressed,
		},
	}


func _on_run_pressed() -> void:
	var req: Dictionary = _build_request()
	var req_path: String = ProjectSettings.globalize_path("user://" + REQ_FILENAME)
	var resp_path: String = ProjectSettings.globalize_path("user://" + RESP_FILENAME)

	var wf := FileAccess.open(req_path, FileAccess.WRITE)
	if wf == null:
		_status_lbl.text = "Failed to write request JSON."
		return
	wf.store_string(JSON.stringify(req))
	wf.close()

	var runner_path: String = _repo_root.path_join(RUNNER_REL_PATH)
	_status_lbl.text = "Running..."
	_run_btn.disabled = true

	var args: PackedStringArray = PackedStringArray([
		runner_path,
		"--request", req_path,
		"--response", resp_path,
	])
	var out: Array = []
	var code: int = OS.execute(_python_exe, args, out, true)
	_run_btn.disabled = false

	if not FileAccess.file_exists(resp_path):
		_status_lbl.text = "Runner failed (exit %d)." % code
		_summary_box.text = "Output:\n" + "\n".join(PackedStringArray(out))
		return

	var rf := FileAccess.open(resp_path, FileAccess.READ)
	var raw: String = rf.get_as_text()
	rf.close()

	var parsed: Variant = JSON.parse_string(raw)
	if typeof(parsed) != TYPE_DICTIONARY:
		_status_lbl.text = "Invalid JSON response."
		return
	var data: Dictionary = parsed
	if not bool(data.get("ok", false)):
		_status_lbl.text = "Error"
		_summary_box.text = String(data.get("error", "Unknown error"))
		return

	var ms: float = float(data.get("elapsed_ms", 0.0))
	_status_lbl.text = "Done in %.0f ms" % ms
	_chart.set_chart_data(data.get("chart", {}))

	var lines: Array = data.get("summary_lines", [])
	var txt: String = ""
	for line in lines:
		txt += "• " + String(line) + "\n"
	var saved_json: String = String(data.get("saved_json", ""))
	if saved_json != "":
		txt += "\nSaved: " + saved_json
	var saved_plot: String = String(data.get("saved_plot", ""))
	if saved_plot != "":
		txt += " | Plot: " + saved_plot
	_summary_box.text = txt.strip_edges()


class ExperimentChart extends Control:
	var _data: Dictionary = {}

	func set_chart_data(d: Dictionary) -> void:
		_data = d
		queue_redraw()

	func _draw() -> void:
		var w: float = size.x
		var h: float = size.y
		draw_rect(Rect2(Vector2.ZERO, size), Color(0.09, 0.11, 0.14, 0.92), true)
		draw_rect(Rect2(Vector2.ZERO, size), Color(0.28, 0.33, 0.40, 0.8), false, 1.0)

		var series: Array = _data.get("series", [])
		if series.is_empty():
			draw_string(ThemeDB.fallback_font, Vector2(16, h * 0.5), "No chart data yet.", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Color(0.65, 0.70, 0.78))
			return

		var pad_l: float = 48.0
		var pad_r: float = 14.0
		var pad_t: float = 28.0
		var pad_b: float = 24.0
		var pw: float = maxf(10.0, w - pad_l - pad_r)
		var ph: float = maxf(10.0, h - pad_t - pad_b)

		var min_y: float = INF
		var max_y: float = -INF
		var max_len: int = 0
		for s in series:
			var vals: Array = s.get("values", [])
			max_len = maxi(max_len, vals.size())
			for v in vals:
				var fv: float = float(v)
				if fv < min_y:
					min_y = fv
				if fv > max_y:
					max_y = fv
		if max_len < 2 or min_y == INF:
			return
		if absf(max_y - min_y) < 1e-6:
			min_y -= 1.0
			max_y += 1.0

		# Title
		var title: String = String(_data.get("title", ""))
		draw_string(ThemeDB.fallback_font, Vector2(10, 17), title, HORIZONTAL_ALIGNMENT_LEFT, int(w - 20), 12, Color(0.92, 0.95, 0.98))

		# Horizontal grid + min/max labels
		for i in range(3):
			var frac: float = float(i) / 2.0
			var gy: float = pad_t + ph * (1.0 - frac)
			draw_line(Vector2(pad_l, gy), Vector2(w - pad_r, gy), Color(0.24, 0.28, 0.34, 0.6), 1.0)
			var yv: float = min_y + (max_y - min_y) * frac
			draw_string(ThemeDB.fallback_font, Vector2(4, gy + 4), "%.2f" % yv, HORIZONTAL_ALIGNMENT_LEFT, int(pad_l - 6), 10, Color(0.70, 0.75, 0.82))

		# Optional vertical drift line
		var vline: int = int(_data.get("vline_index", -1))
		if vline >= 0 and vline < max_len:
			var vx: float = pad_l + pw * (float(vline) / float(max_len - 1))
			draw_line(Vector2(vx, pad_t), Vector2(vx, pad_t + ph), Color(0.94, 0.55, 0.0, 0.85), 1.5)

		# Series polylines + legend
		var leg_x: float = pad_l
		for s in series:
			var vals: Array = s.get("values", [])
			var col := Color.from_string(String(s.get("color", "#1c7ed6")), Color(0.11, 0.49, 0.84))
			var pts := PackedVector2Array()
			for i in range(vals.size()):
				var px: float = pad_l + pw * (float(i) / float(max_len - 1))
				var py: float = pad_t + ph * (1.0 - (float(vals[i]) - min_y) / (max_y - min_y))
				pts.append(Vector2(px, py))
			if pts.size() >= 2:
				draw_polyline(pts, col, 2.0, true)
			draw_rect(Rect2(Vector2(leg_x, h - 14), Vector2(10, 8)), col, true)
			var sname: String = String(s.get("name", ""))
			draw_string(ThemeDB.fallback_font, Vector2(leg_x + 14, h - 6), sname, HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Color(0.84, 0.88, 0.94))
			leg_x += 28.0 + float(sname.length() * 7)
