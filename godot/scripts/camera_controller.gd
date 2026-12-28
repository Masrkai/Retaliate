extends Camera2D
## Spike camera: right/middle-drag pan, wheel zoom-to-cursor, clamped
## to the world extent (180 x 90 degrees). See docs/components/visuals.md section 5.

const MIN_ZOOM := 1.2
const MAX_ZOOM := 120.0
const WORLD_HALF := Vector2(180.0, 90.0)

var _dragging := false
var _drag_start_screen := Vector2.ZERO
var _drag_start_pos := Vector2.ZERO


func _clamp_pos() -> void:
	position.x = clampf(position.x, -WORLD_HALF.x, WORLD_HALF.x)
	position.y = clampf(position.y, -WORLD_HALF.y, WORLD_HALF.y)


func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventMouseButton:
		var mb := event as InputEventMouseButton
		if mb.button_index == MOUSE_BUTTON_MIDDLE or mb.button_index == MOUSE_BUTTON_RIGHT:
			_dragging = mb.pressed
			if mb.pressed:
				_drag_start_screen = mb.position
				_drag_start_pos = position
		elif mb.pressed and (mb.button_index == MOUSE_BUTTON_WHEEL_UP or mb.button_index == MOUSE_BUTTON_WHEEL_DOWN):
			var factor := 1.15 if mb.button_index == MOUSE_BUTTON_WHEEL_UP else 1.0 / 1.15
			var before := get_global_mouse_position()
			var old_zoom := zoom.x
			var new_zoom := clampf(old_zoom * factor, MIN_ZOOM, MAX_ZOOM)
			position = before - (before - position) * (old_zoom / new_zoom)
			zoom = Vector2(new_zoom, new_zoom)
			_clamp_pos()
	elif event is InputEventMouseMotion and _dragging:
		var mm := event as InputEventMouseMotion
		position = _drag_start_pos - (mm.position - _drag_start_screen) / zoom.x
		_clamp_pos()
