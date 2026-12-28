extends SceneTree


func load_regions(path: String) -> Dictionary:
	var data = JSON.parse_string(FileAccess.get_file_as_string(path))
	var regions := {}
	for code in data:
		var rings: Array = []
		var boxes: Array = []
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
		regions[code] = {"rings": rings, "boxes": boxes}
	return regions


func pick(regions: Dictionary, point: Vector2) -> String:
	for code in regions:
		var rings: Array = regions[code]["rings"]
		var boxes: Array = regions[code]["boxes"]
		var count := 0
		for i in rings.size():
			if boxes[i].has_point(point) and Geometry2D.is_point_in_polygon(point, rings[i]):
				count += 1
		if count % 2 == 1:
			return code
	return ""


func _init() -> void:
	# x = longitude, y = -latitude (matches export)
	var tests := {
		"Japan mainland": Vector2(138.25, -37.0),
		"Lesotho center": Vector2(28.23, 29.61),
		"South Africa": Vector2(25.0, 29.0),
		"Hanoi, Vietnam": Vector2(105.85, -21.03),
		"Pacific ocean": Vector2(150.0, 20.0),
		"Alberta, Canada": Vector2(-115.0, -53.5),
	}
	for scale in ["50m", "10m"]:
		var path := "data/natural-earth-spike/countries-%s.json" % scale
		var regions := load_regions(path)
		print("== ", scale, " regions=", regions.size())
		for label in tests:
			var point: Vector2 = tests[label]
			var t0 := Time.get_ticks_usec()
			var hit := pick(regions, point)
			var t1 := Time.get_ticks_usec()
			print("  ", label, " -> ", hit if hit != "" else "(ocean)", "  scan_us=", t1 - t0)
		var ocean := Vector2(-20.0, -15.0)
		var reps := 20
		var t0 := Time.get_ticks_usec()
		for i in reps:
			pick(regions, ocean)
		var t1 := Time.get_ticks_usec()
		print("  ocean full-scan avg_us=", (t1 - t0) / reps)
	quit()
