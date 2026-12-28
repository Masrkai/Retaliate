extends SceneTree


func regions_from_json(path: String) -> Dictionary:
	var data = JSON.parse_string(FileAccess.get_file_as_string(path))
	var regions := {}
	for code in data:
		var rings: Array = []
		for ring_data in data[code]:
			var ring := PackedVector2Array()
			for pt in ring_data:
				ring.append(Vector2(pt[0], pt[1]))
			rings.append(ring)
		regions[code] = rings
	return regions


func region_contains(rings: Array, point: Vector2) -> bool:
	# Even-odd rule across all rings: inside an outer ring counts 1,
	# a hole ring containing the point adds a second count -> outside.
	var count := 0
	for ring in rings:
		if Geometry2D.is_point_in_polygon(point, ring):
			count += 1
	return count % 2 == 1


func pick(regions: Dictionary, point: Vector2) -> String:
	for code in regions:
		if region_contains(regions[code], point):
			return code
	return ""


func _init() -> void:
	# x = longitude, y = -latitude (matches export)
	var tests := {
		"Japan mainland": Vector2(138.25, -37.0),
		"Lesotho center": Vector2(28.23, 29.61),
		"South Africa": Vector2(25.0, 29.0),
		"Vietnam": Vector2(106.0, -16.5),
		"Pacific ocean": Vector2(150.0, 20.0),
		"Canada": Vector2(-100.0, 56.0),
	}
	for scale in ["50m", "10m"]:
		var path := "data/natural-earth-spike/countries-%s.json" % scale
		var regions := regions_from_json(path)
		print("== ", scale, " regions=", regions.size())
		for label in tests:
			var point: Vector2 = tests[label]
			var t0 := Time.get_ticks_usec()
			var hit := pick(regions, point)
			var t1 := Time.get_ticks_usec()
			print("  ", label, " -> ", hit if hit != "" else "(ocean)", "  scan_us=", t1 - t0)
		# Worst case: ocean point forces a full scan of every ring.
		var ocean := Vector2(-20.0, -15.0)
		var reps := 20
		var t0 := Time.get_ticks_usec()
		for i in reps:
			pick(regions, ocean)
		var t1 := Time.get_ticks_usec()
		print("  ocean full-scan avg_us=", (t1 - t0) / reps)
	quit()
