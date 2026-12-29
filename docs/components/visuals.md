# Visuals: Strategic World Map (Godot Presentation Layer)

Status: Decision and design reference for the presentation layer. Godot is the only presentation layer (`docs/setting1.md`, Technology decisions). This file is the canonical home for presentation: screens, map, art direction, and visual rules. Values or choices marked *(target)* or *(starting point)* are proposals to validate, not measured facts.

## 1. Scope

In scope (v1):

- All-2D world map built from real-world countries/regions.
- Pan, zoom, hover, select, and tooltip over map regions.
- Region borders, labels, terrain fills, and map shaders.
- Dark UI for every Godot screen. Screen requirements are canonical in
  Screens and modes below; this document also specifies the map and the
  visual rules the screens share.

Out of scope (v1) and deferred:

- Any 3D terrain or globe rendering. The map is `Node2D`-based.
- Fog of war / unexplored grey-out. Deferred (`docs/setting1.md`, Scope and
  Deferred features); add only behind a later milestone, as a shader if ever.
- Game, engine, or agent logic in Godot. Godot displays state and sends player actions; the Python engine computes outcomes (see `docs/setting1.md`, System architecture).

### Screens and modes (canonical)

All screens are implemented in the Godot presentation layer:

1. Tariff heat-map: matrix view (importers by exporters) with sector filter; color by tariff level or by change.
2. Decision panel: choose action, partner, sector, tier; shows cost and expected effects.
3. Advisor panel: templated sentences filled with model outputs, such as "Retaliation from this partner is likely (estimated 70 percent); expected hit to your auto exports: moderate."
4. News feed: rule-generated headlines.
5. Dashboard: GDP, prices, tariff revenue, approval, sector employment, trade volume over time.
6. Replay and what-if: rewind to a turn and try a different tariff using the saved seed.

Modes:

- Scenario mode with win and lose conditions (for example "keep approval above X while reducing the trade deficit").
- Sandbox with adjustable AI aggressiveness (difficulty levers: `docs/components/agent.md`, Difficulty).
- Spectator mode (AI vs AI), useful for demos and debugging.
- Difficulty by AI type (classical, learned, league-trained).
- Provinces or subdivisions smaller than real-world countries/regions.
- Flags as region markers; labels are text (Section 5).

## 2. Core stack

| Layer | Tool | Why / caveats |
|---|---|---|
| Engine | Godot 4.6 (pinned exact version) | Fast 2D iteration and hot-reload GDScript for the presentation layer only |
| Terrain source | Inkscape-authored SVG, committed as SVG | Vector source of truth. Boundary data must come from a recorded source with a checked license (Section 8) |
| Map structure | `Node2D` tree, one region node per real-world country/region, one or more `Polygon2D` pieces under it | Per-region tint, shader uniforms, and selection. Multi-piece regions are normal: islands and exclaves get several polygons under one region node |
| Borders | `Line2D` strokes from the same SVG paths, with a border shader | Paradox-style outlines; glow/brighten on hover/select |
| Labels | `Label` nodes, Cinzel font | Serif, strategic feel. Cinzel only; Trajan Pro is proprietary and is not used |
| Camera | `Camera2D` plus a custom pan/zoom controller | Smooth pan, clamped zoom range and world bounds, optional edge-pan |

SVG import caveat: Godot's ThorVG import rasterizes an SVG texture at the import resolution. A texture import is therefore *not* crisp at any zoom. Zoom-independent rendering requires the vector geometry itself (`Polygon2D`/`Line2D`), which is why geometry, not a terrain texture, is the source of truth (Section 7).

## 3. Regions, actors, and data contracts

A map region is a real-world country or region. An engine actor is a country or bloc in the trade model (`docs/components/game_mechanics.md`, World model). These are not assumed to be one-to-one:

- `regions.csv` carries a stable map `id` and an `actor_id` naming the engine actor the region belongs to.
- Many regions may map to one actor (for example, several European regions mapping to the EU bloc actor - the EU is one engine actor per `docs/selected.md`). The mapping lives in data, not in scene code.
- One region may consist of several polygon pieces (Section 2). Selection acts on the region node, so all pieces highlight together.

Proposed `maps/regions.csv` columns:

| Column | Meaning |
|---|---|
| `id` | Stable map region identifier, independent of display name |
| `actor_id` | Engine country/bloc actor this region belongs to |
| `name` | Display label text |
| `label_x`, `label_y` | Label anchor in map (SVG) coordinates |

Rules:

- Label coordinates are in the same map space as the geometry. The map origin and scale calibration are recorded with the region data and versioned together with the SVG.
- Adjacency, if needed for visuals (for example neighbour highlighting), is derived from shared borders or stored as a separate `adjacency.csv` (`from_id,to_id`). It is visual data only; the tariff and trade-flow matrices in the engine remain authoritative.
- Data-driving the region list, names, and actor mapping lets the map be rebalanced without touching scenes.

## 4. Art direction

Goal: strategic, not cartoonish, and not washed out. Territory colors must be distinct enough to tell countries apart at world zoom, with detail carried by linework rather than flat fills.

- Palette: medium-saturation territory fills over muted land/water separation. Reference feel: EU4 / Victoria 3 maps, without copying their assets. Avoid both extremes: flat single-color cartoon fills, and desaturated tones that make neighbouring regions indistinguishable.
- Terrain detail: topographic / hand-etched linework and subtle cross-hatching drawn into the SVG itself.
- Dark UI is mandatory on every screen: near-black to dark-brown panels, light text, thin gold borders. Parchment is an overlay effect on the map (below), never a light panel theme.
- State legibility: hover and selection must not rely on color alone. Combine fill brighten/tint with border glow and, for selection, a stronger outline. Exact tariff values stay in the tariff heat-map view (Screens and modes, above); the map shows who is selected and broad state, it is not a replacement for numeric data.
- Accessibility *(target)*: do not encode the only distinction between important states by hue alone; pair color with outline, brightness, or text.

Shaders (Godot `.gdshader`):

- `parchment_overlay.gdshader`: full-screen aged-paper overlay. Implemented as a screen-space layer with low-opacity, procedurally generated noise. Do not commit a raster noise texture (see `CONTRIBUTING.md` binary rules, Section 8).
- `border_highlight.gdshader`: hover/select glow on border strokes.
- `terrain_blend.gdshader`: smoothstep mask blending terrain texture/detail at region borders so fills do not meet with a hard cartoon edge.
- Vignette and slight film grain in the same screen-space pass.

## 5. Labels and camera

Requirement: labels stay attached to their region at every pan and zoom, and stay readable. A plain `CanvasLayer` does not satisfy this by itself: screen-space labels lose their world anchor unless the canvas follows the camera transform or positions are reprojected every frame. One approach must be chosen and spiked before the full label set is built:

1. World-space labels under the map, counter-scaled by the current zoom so text size on screen stays constant; or
2. Screen-space labels repositioned each frame by projecting map coordinates through the camera.

Whichever is chosen:

- Small regions (for example dense parts of Europe) need a level-of-detail rule *(target)*: shrink, hide, or abbreviate labels below a zoom threshold, rather than overlapping at world zoom.
- Camera zoom is clamped between a world-view minimum and a readable maximum; pan is clamped to the map bounds. Edge-pan, if kept, uses the same bounds.

Shipped controls (2026-12-29): left/right/middle-drag pans, wheel zooms
to cursor, and InputMap actions (registered once by the Settings
autoload in `godot/scripts/settings_manager.gd`) cover keyboard pan,
zoom, reset view, end turn, deselect, and the help guide. Hovering a
region shows a cursor-following tooltip; clicking an actor region
selects the whole engine actor bloc - all regions sharing one
`actor_id` in `maps/regions.csv`, so any EU member country selects
the EU - and sets it as Partner. Settings persist inside the
`user://` save area; difficulty presets resolve in the engine bridge
payload (section 7 below) using the levels in
`docs/components/agent.md` section 5.

Window and compact HUD (2026-12-29): the game launches borderless
fullscreen (`window/size/mode=3`, `DisplayServer.WINDOW_MODE_FULLSCREEN`)
at the current screen's native resolution with a 960x540 minimum
window size; the window mode is the persisted `display.window_mode`
setting (windowed / borderless / maximized, applied deferred by the
Settings autoload - no exclusive fullscreen, no manual monitor-size
reads in game code). Reset view recomputes the fit zoom from the
live viewport, `min(viewport_w / 360, viewport_h / 180)` clamped to
the zoom range, so it refits at any window or monitor size; resizing
alone never moves the camera. The HUD is density-token compact
(font 13, panel margins 6, separation 3, button padding 2, quiet
gold borders at half alpha except the End Turn accent): a slim
top bar carries difficulty, spectator, reset, and the one-line
status (full text in its tooltip), the decision panel holds only
the every-turn loop, and metrics sit in a Metrics / Heat / Wire
tab column that starts hidden below about 1150px viewport width.
UI text is a semibold system sans at 13px from the shared theme,
with a Cinzel-first serif chain for the title; no font file is
committed (`docs/questions.md` Presentation and tooling, item 5).

## 6. Proposed Godot layout

Presentation lives in the Godot project, outside the Python package. Layout is a starting point *(proposed)*:

```text
res://
+-- maps/
|   +-- world_terrain.svg       # full map geometry, layered by region
|   +-- borders.svg             # border strokes (or derived from terrain paths, Section 7)
|   +-- regions.csv             # id, actor_id, name, label_x, label_y (Section 3)
+-- shaders/
|   +-- parchment_overlay.gdshader
|   +-- border_highlight.gdshader
|   +-- terrain_blend.gdshader
+-- scenes/
|   +-- MapView.tscn            # Camera2D + terrain + borders + labels
|   +-- RegionLabel.tscn        # reusable label node
|   +-- Main.tscn
+-- scripts/
|   +-- camera_controller.gd    # pan/zoom clamps (Section 5)
|   +-- region_manager.gd       # hover/select/tooltip; emits actor_id to UI panels
+-- fonts/
    +-- Cinzel (see Section 8 on packaging)
```

There is deliberately no runtime "parse SVG into polygons on load" script. Conversion from SVG source to `Polygon2D`/`Line2D` geometry happens at build/import time (Section 7). GDScript is sufficient for this presentation layer; move to C# only if profiling later shows a need.

## 7. SVG pipeline (spike required before the full map)

Do not build the whole map pipeline on assumption. Validate it first on three hard cases: one concave-border region, one region containing a hole/enclave, and one multi-island region.

Pipeline:

1. Obtain real-world boundary data from Natural Earth Admin-0 Countries (public domain; canonical license record in `docs/data.md`, Natural Earth). Record source, version, and any simplification tolerance in the project provenance log (canonical fields in `docs/data.md`, Provenance log). Check terms before release (`docs/setting1.md`, Risks). Scale is a *starting point* (1:50m, compared against 1:10m in this spike); pin the exact version, download date, final scale/simplification tolerance, and projection in the provenance log at download.
2. Author/clean the SVG in Inkscape: region paths keyed by the stable `id` from `regions.csv`, plus border strokes.
3. Convert at build/import time to `Polygon2D` pieces and `Line2D` borders, preserving holes, winding, and multi-polygon regions. The conversion tooling (editor import, editor plugin, or offline script) is chosen by the spike; a simple runtime GDScript SVG parser is *not* assumed to exist.
4. Verify crispness at minimum and maximum zoom from geometry, not from a raster texture. A ThorVG texture import may be used for prototypes or static backdrops only.
5. Hit-testing: `Polygon2D` has no built-in hover signal. The spike must also pick the mechanism (point-in-polygon tests against region pieces, or physics areas) and confirm it stays fast with the full region count.

Spike verdict so far (2026-12-22; Natural Earth 5.1.1; scripts
in `data/natural-earth-spike/`): offline-script conversion
works and preserves the hard cases - Vietnam (concave), South
Africa with its Lesotho hole (opposite-winding inner ring, area
matching Lesotho), and Japan (34 rings at 1:50m, 109 at 1:10m);
Inkscape opened and rendered the generated 1:50m SVGs. Totals:
242 features / 1,632 rings / 99,613 points at 1:50m versus
258 / 4,293 / 548,471 at 1:10m. Hit-testing verdict: per-ring
bounding-box rejection plus `Geometry2D.is_point_in_polygon`,
even-odd across a region's rings (Godot 4.6.3 headless) -
worst-case ocean scan about 0.7 ms at 1:50m and 1.3 ms at 1:10m,
versus 4.6 ms and 22.9 ms without the bbox reject. The spike
scene in `godot/` builds all 242 regions as `Polygon2D`/`Line2D`
pieces with actor colors from `godot/maps/regions.csv` (verified
headless 2026-12-23). Still open: the visual zoom-crispness
editor check and the final scale lock.

Bridge spike verdict (2026-12-23): one-shot stdlib Python process
per request - Godot writes `request.json`, runs
`src/tradewar/engine/mock_engine.py` with request/response/state
paths (`godot/scripts/engine_bridge.gd`, files in
`godot/engine_bridge/`, gitignored), and reads the JSON state back.
Godot sends player actions only; the engine owns outcomes, applies
queued tariffs at end of turn (1-turn lag), and runs a tit-for-tat
classical stand-in for AI actors. Decision panel, tariff heat tint,
and mock metrics panel are live against this bridge. This closes
the spike half of `docs/questions.md` section 8.1; the production
human-agent handoff schema (Person 3, `docs/components/agent.md`
section 7.3) and any persistent-process transport remain open. The
M1 two-country/one-sector engine (`src/tradewar/engine/two_country.py`)
exists headless with its Nash benchmark. M2 update (2026-12-24): the
live bridge now runs the selected-actor engine
(`src/tradewar/engine/multi_country.py`); on end turn the registered
classical roster decides for every actor except the human player, so
retaliation is emergent from agents, not an engine rule. The mock
engine and its coefficients in `configs/world/mock_world.json` remain
as the spike fallback with their unit tests. Verified headless:
Godot 4.6.3 builds the map and applies the M2 state.

M6 update (2026-12-28): the bridge payload may now carry
`opponent_core`/`learned_checkpoint` (learned opponents behind the
same contracts, Hard checkpoint `models/m4_ppo_long2.npz`) and
`spectator: true` (classical roster plays every actor; scope ruled
in `docs/questions.md` section 8.7). The engine attaches templated
`advisor` and `news` lines to every state (module
`src/tradewar/advisor/`, no LLM); the decision panel gained an
opponent selector and spectator toggle, and the metrics panel
gained the selected-sector tariff heat readout plus advisor/news
labels. Scenario presets live in `configs/scenarios/` (win/lose
conditions evaluated engine-side in `game/scenarios.py`). Transport
stays one-shot file protocol for v1; persistent-process transport
awaits latency profiling (Section 7 spike verdict stands).

Label spike verdict (2026-12-23): world-space actor labels (`Label`
under per-actor `Node2D`s at `regions.csv` label anchors, EU at the
member-anchor average) counter-scaled by `1 / camera zoom` each
frame, so text stays constant screen size at any zoom. Small-region
level of detail: only the 8 actors get map labels; every other
region is named in the hover/selection HUD line instead. Default
font fallback is used in the spike; Cinzel packaging stays open in
`docs/questions.md` section 8.5.

## 8. Asset and repository rules

Repository binary rules are canonical in `CONTRIBUTING.md`. For this layer:

- Map sources are committed as SVG, which fits the exception.
- Shader noise is procedural; do not commit PNG noise/parchment textures.
- Cinzel is an open-font (OFL) choice, but a committed `.ttf` is still a binary file. Packaging is tracked in `docs/questions.md` and must be decided before adding it under `fonts/`. Trajan Pro is not an option at any packaging route.

## 9. Open decisions

Presentation open decisions (Godot bridge protocol,
label approach, SVG conversion/hit-testing spike, font packaging, actor
mapping entries) are tracked only in `docs/questions.md` (Presentation
and tooling), the single open-decision tracker. Do not keep a second
list here.

## 10. Deferred

- Fog of war shader, if a later milestone lifts the exclusion in `docs/setting1.md` (Scope).
- 3D terrain/globe presentation.
- C# scripts, unless profiling shows GDScript is a bottleneck.
- Flags or icon markers on regions; text labels only in v1.
