extends Camera2D
## Pan/zoom camera: left/right/middle-drag pan, wheel zoom-to-cursor,
## keyboard pan/zoom and reset view (InputMap actions registered by
## the Settings autoload), optional smoothing toward a target
## position/zoom, clamped to the world extent (180 x 90 degrees).
## See docs/components/visuals.md section 5.

const MIN_ZOOM := 1.2
const MAX_ZOOM := 120.0
const WORLD_HALF := Vector2(180.0, 90.0)
const SMOOTH_RATE := 12.0
const EDGE_PAN_MARGIN := 24.0

var _dragging := false
var _drag_button := MOUSE_BUTTON_NONE
var _drag_start_screen := Vector2.ZERO
var _drag_start_pos := Vector2.ZERO
var _target_pos := Vector2.ZERO
var _target_zoom := 1.0
var _reset_pos := Vector2.ZERO
var _reset_zoom := 1.0
var _settings: Node = null


## Zoom that fits the whole world (360 x 180 degrees) in the actual
## viewport, clamped to the usual range. Recomputed from the live
## viewport on every reset-view press, so it tracks fullscreen,
## windowed, and multi-monitor sizes without reading monitor sizes.
func fit_zoom() -> float:
	var size := get_viewport_rect().size
	return clampf(minf(size.x / 360.0, size.y / 180.0), MIN_ZOOM, MAX_ZOOM)


func _ready() -> void:
	_settings = get_node_or_null("/root/Settings")
	_reset_pos = position
	_reset_zoom = fit_zoom()
	zoom = Vector2(_reset_zoom, _reset_zoom)
	_target_pos = position
	_target_zoom = _reset_zoom
	_clamp_targets()


func is_dragging() -> bool:
	return _dragging


func _setting(key: String, fallback: Variant) -> Variant:
	if _settings != null and _settings.has_method("get_value"):
		return _settings.get_value("camera", key, fallback)
	return fallback


func _clamp_targets() -> void:
	var half_view := get_viewport_rect().size * 0.5 / maxf(_target_zoom, 0.001)
	var limit := Vector2(
		maxf(WORLD_HALF.x - half_view.x, 0.0),
		maxf(WORLD_HALF.y - half_view.y, 0.0))
	_target_pos.x = clampf(_target_pos.x, -limit.x, limit.x)
	_target_pos.y = clampf(_target_pos.y, -limit.y, limit.y)


func _process(delta: float) -> void:
	var pan_mult := float(_setting("pan_speed", 1.0))
	var view_world := get_viewport_rect().size / maxf(_target_zoom, 0.001)
	var dir := Input.get_vector("pan_left", "pan_right", "pan_up", "pan_down")
	if dir != Vector2.ZERO:
		_target_pos += dir * view_world * 0.9 * pan_mult * delta
	elif bool(_setting("edge_pan", false)) and not _dragging:
		var mouse := get_viewport().get_mouse_position()
		var size := get_viewport_rect().size
		var edge := Vector2.ZERO
		if mouse.x < EDGE_PAN_MARGIN:
			edge.x -= 1.0
		elif mouse.x > size.x - EDGE_PAN_MARGIN:
			edge.x += 1.0
		if mouse.y < EDGE_PAN_MARGIN:
			edge.y -= 1.0
		elif mouse.y > size.y - EDGE_PAN_MARGIN:
			edge.y += 1.0
		if edge != Vector2.ZERO:
			_target_pos += edge.normalized() * view_world * 0.9 * pan_mult * delta
	var zoom_mult := float(_setting("zoom_speed", 1.0))
	if Input.is_action_pressed("zoom_in"):
		_target_zoom = clampf(_target_zoom * exp(1.2 * zoom_mult * delta), MIN_ZOOM, MAX_ZOOM)
	elif Input.is_action_pressed("zoom_out"):
		_target_zoom = clampf(_target_zoom * exp(-1.2 * zoom_mult * delta), MIN_ZOOM, MAX_ZOOM)
	if Input.is_action_just_pressed("reset_view"):
		_target_pos = _reset_pos
		_reset_zoom = fit_zoom()
		_target_zoom = _reset_zoom
	_clamp_targets()
	if bool(_setting("smoothing", true)) and delta > 0.0:
		var t := 1.0 - exp(-SMOOTH_RATE * delta)
		position = position.lerp(_target_pos, t)
		var z := lerpf(zoom.x, _target_zoom, t)
		zoom = Vector2(z, z)
	else:
		position = _target_pos
		zoom = Vector2(_target_zoom, _target_zoom)


func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventMouseButton:
		var mb := event as InputEventMouseButton
		var is_pan_button := (
			mb.button_index == MOUSE_BUTTON_LEFT
			or mb.button_index == MOUSE_BUTTON_MIDDLE
			or mb.button_index == MOUSE_BUTTON_RIGHT)
		if is_pan_button and (not _dragging or mb.button_index == _drag_button):
			_dragging = mb.pressed
			_drag_button = mb.button_index if mb.pressed else MOUSE_BUTTON_NONE
			if mb.pressed:
				_drag_start_screen = mb.position
				_drag_start_pos = _target_pos
				Input.set_default_cursor_shape(Input.CURSOR_DRAG)
			else:
				Input.set_default_cursor_shape(Input.CURSOR_ARROW)
		elif mb.pressed and (mb.button_index == MOUSE_BUTTON_WHEEL_UP or mb.button_index == MOUSE_BUTTON_WHEEL_DOWN):
			var zoom_mult := float(_setting("zoom_speed", 1.0))
			var step := pow(1.15, zoom_mult)
			var factor := step if mb.button_index == MOUSE_BUTTON_WHEEL_UP else 1.0 / step
			var before := get_global_mouse_position()
			var old_zoom := _target_zoom
			var new_zoom := clampf(old_zoom * factor, MIN_ZOOM, MAX_ZOOM)
			_target_pos = before - (before - _target_pos) * (old_zoom / new_zoom)
			_target_zoom = new_zoom
			_clamp_targets()
			if not bool(_setting("smoothing", true)):
				position = _target_pos
				zoom = Vector2(_target_zoom, _target_zoom)
	elif event is InputEventMouseMotion and _dragging:
		var mm := event as InputEventMouseMotion
		_target_pos = _drag_start_pos - (mm.position - _drag_start_screen) / maxf(_target_zoom, 0.001)
		_clamp_targets()
