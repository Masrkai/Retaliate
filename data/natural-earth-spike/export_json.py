import json
import shapefile


def rings_of(shape):
    parts = list(shape.parts) + [len(shape.points)]
    return [shape.points[parts[i]:parts[i + 1]] for i in range(len(parts) - 1)]


for scale in ("50m", "10m"):
    reader = shapefile.Reader(f"data/natural-earth-spike/{scale}/ne_{scale}_admin_0_countries.shp")
    fields = [f[0] for f in reader.fields[1:]]
    i_code = fields.index("ADM0_A3")
    data = {}
    for shape, record in zip(reader.iterShapes(), reader.iterRecords()):
        data[record[i_code]] = [[[round(x, 5), round(-y, 5)] for x, y in ring] for ring in rings_of(shape)]
    with open(f"data/natural-earth-spike/countries-{scale}.json", "w") as f:
        json.dump(data, f)
    print(scale, "features:", len(data))
