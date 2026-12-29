# Draft regions.csv generator (2026-12-22), per docs/components/visuals.md section 3.
# id = ADM0_A3 cross-check code (never raw ISO_A3), label anchors from LABEL_X/LABEL_Y
# with label_y negated into the exported map space (y = -latitude, same as the JSON).
# actor_id: the 7 country actors from docs/selected.md, plus EU27 members -> EU.
# EU membership is a draft pin at the 2023 baseline candidate; Person 2 owns the final pin.
import csv
import os

import shapefile

EU27 = {
    "AUT", "BEL", "BGR", "HRV", "CYP", "CZE", "DNK", "EST", "FIN", "FRA",
    "DEU", "GRC", "HUN", "IRL", "ITA", "LVA", "LTU", "LUX", "MLT", "NLD",
    "POL", "PRT", "ROU", "SVK", "SVN", "ESP", "SWE",
}
ACTORS = {"USA", "CHN", "JPN", "IND", "MEX", "CAN", "BRA"}
# Project display merge (2026-12-29): ISR is omitted from regions.csv on
# every regeneration, so the area is identified only as Palestine (PSX).
# The Godot layer aliases the ISR geometry code to Palestine/PSX for
# display; geometry rings themselves are unchanged.
REMOVED_CODES = {"ISR"}

reader = shapefile.Reader("data/natural-earth-spike/50m/ne_50m_admin_0_countries.shp")
fields = [f[0] for f in reader.fields[1:]]
i_code = fields.index("ADM0_A3")
i_name = fields.index("NAME")
i_lx = fields.index("LABEL_X")
i_ly = fields.index("LABEL_Y")
i_ne = fields.index("NE_ID")

rows = []
seen = set()
dupes = []
for record in reader.iterRecords():
    code = record[i_code]
    if not code or code == "-99" or code in seen:
        dupes.append((code, record[i_name], record[i_ne]))
        code = f"NE-{record[i_ne]}"
    seen.add(code)
    if code in REMOVED_CODES:
        continue
    if code in EU27:
        actor = "EU"
    elif code in ACTORS:
        actor = code
    else:
        actor = ""
    rows.append({
        "id": code,
        "actor_id": actor,
        "name": record[i_name],
        "label_x": record[i_lx],
        "label_y": -record[i_ly],
    })

rows.sort(key=lambda r: r["id"])
os.makedirs("godot/maps", exist_ok=True)
with open("godot/maps/regions.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["id", "actor_id", "name", "label_x", "label_y"])
    writer.writeheader()
    writer.writerows(rows)

mapped = sum(1 for r in rows if r["actor_id"])
eu = sum(1 for r in rows if r["actor_id"] == "EU")
print(f"rows={len(rows)} mapped={mapped} eu_members={eu} dupes_or_missing_code={dupes}")
