extends PanelContainer
## Self-contained Currency War (Setting 2) decision & metrics panel.
## Presentation only: sends player actions to the Python engine via
## EngineBridge and displays returned FX state. Nothing is computed here.

signal action_requested(payload: Dictionary)
signal end_turn_requested
signal scenario_requested(scenario_id: String)
signal reset_requested

var _actors: Array = ["USA", "CHN", "EU", "JPN", "IND", "MEX", "CAN", "BRA"]
var _you_opt: OptionButton = null
var _partner_opt: OptionButton = null
var _tier_opt: OptionButton = null
var _banner_label: Label = null
var _queued_label: Label = null
var _stats_label: Label = null
var _world_grid: GridContainer = null
var _world_cells: Dictionary = {}  # actor -> Array[Label]
var _advisor_label: Label = null
var _news_label: Label = null
var _action_btns: Dictionary = {}  # kind -> Button
var _prev_fx: Dictionary = {}  # actor -> last seen fx_index for ▲/▼ arrows

const FX_WEAK := Color(0.95, 0.48, 0.36)
const FX_STRONG := Color(0.42, 0.76, 0.98)
const FX_NEUTRAL := Color(0.95, 0.94, 0.90)
const INF_WARN := Color(0.96, 0.74, 0.30)
const INF_HIGH := Color(0.96, 0.38, 0.32)
const OK_COLOR := Color(0.55, 0.88, 0.55)


func _ready() -> void:
	custom_minimum_size = Vector2(284, 0)
	var margin := MarginContainer.new()
	for side in ["left", "right", "top", "bottom"]:
		margin.add_theme_constant_override("margin_" + side, 6)
	var vbox := VBoxContainer.new()
	vbox.add_theme_constant_override("separation", 3)
	margin.add_child(vbox)
	add_child(margin)

	var header := HBoxContainer.new()
	var title := Label.new()
	title.text = "CURRENCY WAR"
	title.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	header.add_child(title)
	var reset_btn := _btn("Reset", func() -> void: reset_requested.emit(), "Restart Currency War from turn 1")
	reset_btn.custom_minimum_size = Vector2(54, 0)
	reset_btn.size_flags_horizontal = Control.SIZE_SHRINK_END
	header.add_child(reset_btn)
	vbox.add_child(header)

	# Shock / win-lose banner (hidden when calm and ongoing).
	_banner_label = Label.new()
	_banner_label.visible = false
	_banner_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_banner_label.custom_minimum_size = Vector2(264, 0)
	_banner_label.add_theme_font_size_override("font_size", 11)
	vbox.add_child(_banner_label)

	_you_opt = OptionButton.new()
	for a in _actors:
		_you_opt.add_item(String(a))
	_you_opt.item_selected.connect(func(_i: int) -> void: _rebuild_partners())
	vbox.add_child(_row("You", _you_opt))

	_partner_opt = OptionButton.new()
	_rebuild_partners()
	vbox.add_child(_row("Partner", _partner_opt))

	_tier_opt = OptionButton.new()
	for t in ["low", "medium", "high"]:
		_tier_opt.add_item(t)
	_tier_opt.select(1)
	_tier_opt.tooltip_text = "Step magnitude for FX, intervention, and policy-rate moves"
	vbox.add_child(_row("Tier", _tier_opt))

	var row1 := HBoxContainer.new()
	row1.add_theme_constant_override("separation", 3)
	var b_dev := _btn("Devalue", func() -> void: _emit_action("devalue"), "Weaken currency: boosts exports, raises inflation & FX debt service")
	var b_app := _btn("Appreciate", func() -> void: _emit_action("appreciate"), "Strengthen currency: lowers import inflation, hurts export edge")
	_action_btns["devalue"] = b_dev
	_action_btns["appreciate"] = b_app
	row1.add_child(b_dev)
	row1.add_child(b_app)
	vbox.add_child(row1)

	var row2 := HBoxContainer.new()
	row2.add_theme_constant_override("separation", 3)
	var b_buy := _btn("Buy FX", func() -> void: _emit_action("intervene_buy"), "Accumulate FX reserves by weakening your currency")
	var b_sell := _btn("Sell FX", func() -> void: _emit_action("intervene_sell"), "Spend FX reserves to defend/strengthen currency (blocked at 0 reserves)")
	_action_btns["intervene_buy"] = b_buy
	_action_btns["intervene_sell"] = b_sell
	row2.add_child(b_buy)
	row2.add_child(b_sell)
	vbox.add_child(row2)

	var row_rate := HBoxContainer.new()
	row_rate.add_theme_constant_override("separation", 3)
	var b_hike := _btn("Hike Rate", func() -> void: _emit_action("hike_rate"), "Raise policy rate: strengthens FX & cools inflation, mild approval drag")
	var b_cut := _btn("Cut Rate", func() -> void: _emit_action("cut_rate"), "Cut policy rate: weakens FX & eases output, raises inflation slightly")
	_action_btns["hike_rate"] = b_hike
	_action_btns["cut_rate"] = b_cut
	row_rate.add_child(b_hike)
	row_rate.add_child(b_cut)
	vbox.add_child(row_rate)

	var row3 := HBoxContainer.new()
	row3.add_theme_constant_override("separation", 3)
	var b_prop := _btn("Accord", func() -> void: _emit_accord("propose_accord"), "Propose an 8-turn FX band freeze with selected Partner")
	var b_acc := _btn("Accept", func() -> void: _emit_accord("accept_accord"), "Accept an incoming currency accord proposal from selected Partner")
	_action_btns["propose_accord"] = b_prop
	_action_btns["accept_accord"] = b_acc
	row3.add_child(b_prop)
	row3.add_child(b_acc)
	vbox.add_child(row3)

	var scen_row := HBoxContainer.new()
	scen_row.add_theme_constant_override("separation", 3)
	scen_row.add_child(_btn("Spiral", func() -> void: scenario_requested.emit("competitive_devaluation"), "Load Competitive Devaluation Spiral preset"))
	scen_row.add_child(_btn("Reserves", func() -> void: scenario_requested.emit("reserve_defense"), "Load Reserve Defense Crisis preset (BRA)"))
	scen_row.add_child(_btn("Flight", func() -> void: scenario_requested.emit("capital_flight"), "Load Capital Flight Shock preset (MEX)"))
	vbox.add_child(scen_row)

	# Queued-action preview line + Clear button right above End Turn.
	var q_row := HBoxContainer.new()
	q_row.add_theme_constant_override("separation", 4)
	_queued_label = Label.new()
	_queued_label.autowrap_mode = TextServer.AUTOWRAP_OFF
	_queued_label.clip_text = true
	_queued_label.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_queued_label.add_theme_font_size_override("font_size", 11)
	_queued_label.add_theme_color_override("font_color", Color(0.88, 0.78, 0.50))
	_queued_label.text = "Queued: none"
	q_row.add_child(_queued_label)
	var clear_btn := _btn("Clear", func() -> void: action_requested.emit({"type": "clear_queue", "actor": _you()}), "Cancel your queued Currency War actions")
	clear_btn.custom_minimum_size = Vector2(48, 0)
	clear_btn.size_flags_horizontal = Control.SIZE_SHRINK_END
	q_row.add_child(clear_btn)
	vbox.add_child(q_row)

	var end_btn := _btn("End Currency Turn", func() -> void: end_turn_requested.emit(), "Resolve queued actions and advance the turn")
	vbox.add_child(end_btn)

	# Compact tabbed readout keeps the panel short and prevents text overlap.
	var tabs := TabContainer.new()
	tabs.custom_minimum_size = Vector2(268, 152)
	tabs.clip_contents = true
	vbox.add_child(tabs)

	var stats_pad := MarginContainer.new()
	stats_pad.name = "Stats"
	for side in ["left", "right", "top", "bottom"]:
		stats_pad.add_theme_constant_override("margin_" + side, 6)
	_stats_label = Label.new()
	_stats_label.autowrap_mode = TextServer.AUTOWRAP_OFF
	_stats_label.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_stats_label.custom_minimum_size = Vector2(244, 0)
	_stats_label.text = "FX: 1.00 | Inf: 0.0%\nRate: 4.00% | App: 50.0\nReserves: -\nDebt svc: -"
	stats_pad.add_child(_stats_label)
	tabs.add_child(stats_pad)

	var world_scroll := _make_scroll_tab("World")
	var world_pad := MarginContainer.new()
	for side in ["left", "right", "top", "bottom"]:
		world_pad.add_theme_constant_override("margin_" + side, 4)
	_world_grid = GridContainer.new()
	_world_grid.columns = 5
	_world_grid.add_theme_constant_override("h_separation", 8)
	_world_grid.add_theme_constant_override("v_separation", 2)
	for hdr in ["ID", "FX", "Inf", "Rate", "Res"]:
		var hl := Label.new()
		hl.text = String(hdr)
		hl.add_theme_font_size_override("font_size", 11)
		_world_grid.add_child(hl)
	for a in _actors:
		var aid: String = String(a)
		var row_labels: Array = []
		for col in range(5):
			var cl := Label.new()
			cl.add_theme_font_size_override("font_size", 11)
			cl.text = aid if col == 0 else "-"
			_world_grid.add_child(cl)
			row_labels.append(cl)
		_world_cells[aid] = row_labels
	world_pad.add_child(_world_grid)
	world_scroll.add_child(world_pad)
	tabs.add_child(world_scroll)

	var wire_scroll := _make_scroll_tab("Wire")
	var wire_box := VBoxContainer.new()
	wire_box.add_theme_constant_override("separation", 4)
	wire_box.custom_minimum_size = Vector2(244, 0)
	wire_box.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_advisor_label = Label.new()
	_advisor_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_advisor_label.custom_minimum_size = Vector2(240, 0)
	_advisor_label.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	wire_box.add_child(_advisor_label)
	_news_label = Label.new()
	_news_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_news_label.custom_minimum_size = Vector2(240, 0)
	_news_label.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	wire_box.add_child(_news_label)
	wire_scroll.add_child(wire_box)
	tabs.add_child(wire_scroll)

	# Compact color legend for the FX map tint.
	var legend := HBoxContainer.new()
	legend.add_theme_constant_override("separation", 6)
	var l_weak := Label.new()
	l_weak.text = "● Weak (<1.0)"
	l_weak.add_theme_font_size_override("font_size", 10)
	l_weak.add_theme_color_override("font_color", FX_WEAK)
	var l_mid := Label.new()
	l_mid.text = "1.00"
	l_mid.add_theme_font_size_override("font_size", 10)
	l_mid.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	l_mid.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	var l_strong := Label.new()
	l_strong.text = "Strong (>1.0) ●"
	l_strong.add_theme_font_size_override("font_size", 10)
	l_strong.add_theme_color_override("font_color", FX_STRONG)
	legend.add_child(l_weak)
	legend.add_child(l_mid)
	legend.add_child(l_strong)
	vbox.add_child(legend)


func set_partner(actor: String) -> void:
	if _partner_opt == null or actor == "" or actor == _you():
		return
	for i in range(_partner_opt.item_count):
		if _partner_opt.get_item_text(i) == actor:
			_partner_opt.select(i)
			return


func _make_scroll_tab(tab_name: String) -> ScrollContainer:
	var scroll := ScrollContainer.new()
	scroll.name = tab_name
	scroll.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_AUTO
	scroll.vertical_scroll_mode = ScrollContainer.SCROLL_MODE_AUTO
	scroll.custom_minimum_size = Vector2(260, 120)
	return scroll


func _row(label_text: String, ctrl: Control) -> HBoxContainer:
	var h := HBoxContainer.new()
	var l := Label.new()
	l.text = label_text
	l.custom_minimum_size = Vector2(54, 0)
	ctrl.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	h.add_child(l)
	h.add_child(ctrl)
	return h


func _btn(text: String, cb: Callable, tooltip: String = "") -> Button:
	var b := Button.new()
	b.text = text
	if tooltip != "":
		b.tooltip_text = tooltip
	b.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	b.pressed.connect(cb)
	return b


func _you() -> String:
	return _you_opt.get_item_text(_you_opt.selected) if _you_opt != null else "USA"


func _partner() -> String:
	return _partner_opt.get_item_text(_partner_opt.selected) if _partner_opt != null and _partner_opt.item_count > 0 else "CHN"


func _tier() -> String:
	return _tier_opt.get_item_text(_tier_opt.selected) if _tier_opt != null else "medium"


func _rebuild_partners() -> void:
	if _partner_opt == null:
		return
	var you: String = _you()
	_partner_opt.clear()
	for a in _actors:
		if String(a) != you:
			_partner_opt.add_item(String(a))


func _emit_action(kind: String) -> void:
	action_requested.emit({"type": kind, "actor": _you(), "tier": _tier()})


func _emit_accord(kind: String) -> void:
	action_requested.emit({"type": kind, "actor": _you(), "partner": _partner()})


func _update_legality_buttons(state: Dictionary, you: String, metrics: Dictionary) -> void:
	var res: float = float(metrics.get("fx_reserves", 0.0))
	var fx: float = float(metrics.get("fx_index", 1.0))
	var rate: float = float(metrics.get("policy_rate", 0.04))
	var props: Array = state.get("proposals", [])
	var partner: String = _partner()
	var has_incoming: bool = false
	for p in props:
		if p is Dictionary and String(p.get("partner", "")) == you and String(p.get("proposer", "")) == partner:
			has_incoming = true
			break
	if _action_btns.has("intervene_sell"):
		(_action_btns["intervene_sell"] as Button).disabled = (res <= 0.0 or fx >= 1.5)
	if _action_btns.has("devalue"):
		(_action_btns["devalue"] as Button).disabled = (fx <= 0.5)
	if _action_btns.has("appreciate"):
		(_action_btns["appreciate"] as Button).disabled = (fx >= 1.5)
	if _action_btns.has("intervene_buy"):
		(_action_btns["intervene_buy"] as Button).disabled = (fx <= 0.5)
	if _action_btns.has("hike_rate"):
		(_action_btns["hike_rate"] as Button).disabled = (rate >= 0.15)
	if _action_btns.has("cut_rate"):
		(_action_btns["cut_rate"] as Button).disabled = (rate <= 0.0)
	if _action_btns.has("accept_accord"):
		(_action_btns["accept_accord"] as Button).disabled = not has_incoming


func apply_state(state: Dictionary) -> void:
	if state.is_empty():
		return
	var you: String = _you()
	var all_metrics: Dictionary = state.get("metrics", {})
	var metrics: Dictionary = all_metrics.get(you, {})

	# Banner: terminal status takes priority over active shock.
	var term: Dictionary = state.get("terminal", {})
	var status: String = String(term.get("status", "ongoing"))
	var shock_v: Variant = state.get("shock", null)
	if status == "won":
		_banner_label.visible = true
		_banner_label.text = "SCENARIO WON — press Reset to replay"
		_banner_label.add_theme_color_override("font_color", OK_COLOR)
	elif status == "lost":
		_banner_label.visible = true
		_banner_label.text = "GAME OVER (%s) — press Reset" % String(term.get("reason", "lost"))
		_banner_label.add_theme_color_override("font_color", INF_HIGH)
	elif shock_v is Dictionary and not (shock_v as Dictionary).is_empty():
		var sd: Dictionary = shock_v as Dictionary
		_banner_label.visible = true
		_banner_label.text = "SHOCK: %s (%d turns left)" % [String(sd.get("kind", "")), int(sd.get("remaining", 0))]
		_banner_label.add_theme_color_override("font_color", INF_WARN)
	else:
		_banner_label.visible = false

	# Queued actions preview.
	var pending: Array = state.get("pending_actions", [])
	if pending.is_empty():
		_queued_label.text = "Queued: none"
	else:
		var parts: Array = []
		for item in pending:
			if item is Dictionary:
				var d: Dictionary = item as Dictionary
				parts.append("%s(%s)" % [String(d.get("type", "")), String(d.get("tier", d.get("partner", "")))])
		_queued_label.text = "Queued: " + ", ".join(parts)

	if not metrics.is_empty():
		_update_legality_buttons(state, you, metrics)
		_stats_label.text = (
			"Turn %d  |  %s  |  WTI: %.1f\nFX: %.3f  |  Inf: %.1f%%\nRate: %.2f%%  |  App: %.1f\nReserves: %.0f bn\nDebt svc: %.1f bn"
			% [
				int(state.get("turn", 1)),
				you,
				float(state.get("world_trade_index", 100.0)),
				float(metrics.get("fx_index", 1.0)),
				float(metrics.get("inflation", 0.0)) * 100.0,
				float(metrics.get("policy_rate", 0.04)) * 100.0,
				float(metrics.get("approval", 50.0)),
				float(metrics.get("fx_reserves", 0.0)),
				float(metrics.get("debt_service_cost", 0.0)),
			]
		)

	for a in _actors:
		var aid: String = String(a)
		var m: Dictionary = all_metrics.get(aid, {})
		var cells: Array = _world_cells.get(aid, [])
		if cells.size() == 5 and not m.is_empty():
			var fx: float = float(m.get("fx_index", 1.0))
			var inf: float = float(m.get("inflation", 0.0)) * 100.0
			var arrow: String = ""
			if _prev_fx.has(aid):
				var prev: float = float(_prev_fx[aid])
				if fx > prev + 0.001:
					arrow = " ▲"
				elif fx < prev - 0.001:
					arrow = " ▼"
			_prev_fx[aid] = fx

			var fx_lbl := cells[1] as Label
			fx_lbl.text = "%.2f%s" % [fx, arrow]
			fx_lbl.add_theme_color_override("font_color", FX_WEAK if fx < 0.98 else (FX_STRONG if fx > 1.02 else FX_NEUTRAL))

			var inf_lbl := cells[2] as Label
			inf_lbl.text = "%.1f%%" % inf
			inf_lbl.add_theme_color_override("font_color", INF_HIGH if inf >= 12.0 else (INF_WARN if inf >= 8.0 else FX_NEUTRAL))

			(cells[0] as Label).text = aid
			(cells[3] as Label).text = "%.1f%%" % (float(m.get("policy_rate", 0.04)) * 100.0)
			(cells[4] as Label).text = "%.0f" % float(m.get("fx_reserves", 0.0))

	var adv: Array = state.get("advisor", [])
	_advisor_label.text = "Advisor:\n- " + "\n- ".join(adv) if not adv.is_empty() else ""
	var news: Array = state.get("news", [])
	_news_label.text = "News:\n" + "\n".join(news) if not news.is_empty() else ""
