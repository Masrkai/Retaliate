import shapefile

TARGETS = {"VNM": "vietnam-concave", "ZAF": "south-africa-hole", "LSO": "lesotho-enclave", "JPN": "japan-multi-island"}
SCALES = ("50m", "10m")


def signed_area(ring):
    total = 0.0
    for (x1, y1), (x2, y2) in zip(ring, ring[1:]):
        total += x1 * y2 - x2 * y1
    return total / 2.0


def rings_of(shape):
    parts = list(shape.parts) + [len(shape.points)]
    return [shape.points[parts[i]:parts[i + 1]] for i in range(len(parts) - 1)]


def write_svg(path, code, rings):
    pts = [p for ring in rings for p in ring]
    minx = min(p[0] for p in pts); maxx = max(p[0] for p in pts)
    miny = min(p[1] for p in pts); maxy = max(p[1] for p in pts)
    pad = 0.05 * max(maxx - minx, maxy - miny, 0.1)
    minx -= pad; maxx += pad; miny -= pad; maxy += pad
    d_parts = []
    for ring in rings:
        coords = " L".join(f"{x:.5f} {-y:.5f}" for x, y in ring)
        d_parts.append("M" + coords + " Z")
    svg = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{minx:.5f} {-maxy:.5f} '
        f'{maxx - minx:.5f} {maxy - miny:.5f}">\n'
        f'<path id="{code}" fill-rule="evenodd" fill="#888" stroke="#000" '
        f'stroke-width="0.02" d="{" ".join(d_parts)}"/>\n</svg>\n'
    )
    with open(path, "w") as f:
        f.write(svg)


for scale in SCALES:
    reader = shapefile.Reader(f"data/natural-earth-spike/{scale}/ne_{scale}_admin_0_countries.shp")
    fields = [f[0] for f in reader.fields[1:]]
    i_code = fields.index("ADM0_A3")
    total_points = 0
    total_rings = 0
    biggest = []
    for shape, record in zip(reader.iterShapes(), reader.iterRecords()):
        rings = rings_of(shape)
        n_points = sum(len(r) for r in rings)
        total_points += n_points
        total_rings += len(rings)
        biggest.append((n_points, record[i_code]))
        code = record[i_code]
        if code in TARGETS:
            areas = [round(signed_area(r), 3) for r in rings]
            print(f"{scale} {code} ({TARGETS[code]}): rings={len(rings)} points={n_points} ring_signed_areas={areas}")
            write_svg(f"data/natural-earth-spike/{TARGETS[code]}-{scale}.svg", code, rings)
    biggest.sort(reverse=True)
    print(f"{scale} TOTAL: features={len(biggest)} rings={total_rings} points={total_points} top5={biggest[:5]}")
