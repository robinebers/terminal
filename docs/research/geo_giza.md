# Geodata pack `giza`

**Target** 29.9727 N, 31.1229 E, ground **89.0 m** (pack datum, EGM2008). Bare flat of gravel and sand 520 m west of Menkaure; a smooth plane falling 7.4 % (4.2 deg) to the south.
Nearest obstacles: sand track 90 m north, asphalt road 140 m north, faint footpath 55 m south, panorama viewpoint 215 m west.
Why here and not 29.9693, 31.1226: seen from the south-west the pyramids stand in one line and Khufu hides behind Khafre. From the target they stand side by side:
Menkaure bearing 92 deg (0.5 km), Khafre 64 deg (0.84 km, casing cap on top), Khufu 57 deg (1.3 km, right half of the base behind Khafre, apex free), Cairo behind.

## Rebuild (repo root, `tools/py.sh`, heavy steps under `tools/lock.sh cpu:2`)
1. `giza_fetch.py dem s2 overture`, Geofabrik Egypt extract to `assets_src/geo_giza/osm/egypt.osm.pbf`, `giza_s2.py fetch`, `giza_osm.py`; New Capital towers: Overture query for bbox 31.66,29.95,31.80,30.06 to `overture_nac.parquet`
2. `palm_dem.mosaic(67200, 30.)` / `(268288, 128.)` with F, SRC, CACHE set to giza -> `dsm30.npy`, `dsm128.npy`; `giza_water.py build`; `giza_s2.py near`; `giza_s2.py far 10 9 8`
3. `palm_summer.py giza search fetch merge`, `giza_base.py density plateau ground levels`; `giza_vec.py buildings`; `giza_clean.py`; `giza_paint.py roads`; `giza_aux.py`; `giza_vec.py roads areas points`; `giza_monuments.py`
4. `giza_paint.py paint 0 .. 7`, `giza_paint.py far`, `giza_pack.py`
5. Checks: `giza_check.py`, `giza_sheet.py height|aux|color [levels]`, `giza_look.py giza out.jpg level:x:z:half ...`, `giza_light.py`

## Colour
Tone from 10 m upwards is Sentinel-2: May-June scenes (sun 72-75 deg high), February for the fields; pyramids and their shadows are filled in from the ground around them. Everything finer is painted (`palm_brush.py`, `giza_paint.py`):
gravel lag and drifted sand follow the real brightness pattern plus wind-stretched noise (north-north-west wind), ledges follow the contour lines where the terrain is steep, tombs, causeways, roads, golf course, canals and field lanes are mapped.
Asphalt or sand on the plateau roads is measured: median summer brightness on the road against 28 m to both sides (below 0.925 = asphalt). OSM has only seven surface tags there: a mapped `sand` always wins; the one `asphalt` tag the test overrules is the track 90 m north of the target (0.999).
**Invented but plausible**: single tracks and short cuts, stones, tomb shafts, spoil heaps, cars, field strips. No sun shadows (`aux.A` = 255). The colours are final: `sandMix` in the terrain shader should be 0 to 0.15.

**City.** Painted from the city builder's final list (`.cache/city/giza_houses_final.json.gz`, 419,024 of 425,702 houses): roofs in their own colours with clutter, shaded lanes between them, roads and cars only where no house stands. `aux.G` and the canopy use the same list.
From 6.2 to 8 km from the target the roofs turn paler and mix in facade colours, with block-scale contrast, because few houses are modelled out there and flat ground gets only a fifth of the light a wall gets at this sun height. Beyond 12.45 km: all open footprints (centroid and area), fading into plain Sentinel-2 at 23-31 km.
`giza_house_check.py` lists drawn houses that contradict the open data; the 272 clear cases are in `tools/geo/giza_drop.json`, which `city_giza_fabric.py` applies (`drop` for finished lists). Rerun `giza_paint.py paint 0..7`, `far` and `giza_aux.py` when the house list changes.

**Tracks** (`giza_tracks.py`): mapped sand ways are joined through their OSM splits and curve into the track they meet; each vehicle pass is a pair of wheel lines (0.35-0.6 m, 1.8 m apart) with its own wandering line, width, strength and fading ends.
To change colour while others use the pack: `GIZA_OUT=<folder> giza_paint.py paint 0..7`, `far`, then `publish` renames all files in one go.

**aux.G in levels 6-10** (`far_built.py`) is a housing weight, not plain paving: 0.6 (sparse, about 13 % roofs) to 1.0 (50 % roofs) for housing including its lanes, at most 0.35 for main roads, car parks and aprons, 0 for desert, fields and airports.
Test with G > 0.5. Footprints where the lists are complete, ESA WorldCover built-up class beyond (capped at 0.8, it cannot tell dense from very dense). Levels 0-5 are unchanged: 1 on every roof, road and paved area.

## Height
- GLO-30 with monuments, tombs and buildings removed, scarps steepened, terraces at Khufu 60.0, Khafre 70.1, Menkaure 72.7 m, Sphinx enclosure floor 20 m. Checked against the site altitudes in Nell & Ruggles (Table 12): within 3 m everywhere compared.
- The rock step west and north of Khafre (9 m) is in the terrain. Ripples, hummocks and stones below 30 m are invented; they fade out at the target.
- **Nile**: 13.6 m near Giza, not 17 m. That is the river surface of the elevation model; the flood plain beside it lies at 15-18 m in the same datum, so 17 m would flood the fields. It follows the measured profile, with the 6 m step at the Delta Barrage. All water is flat at its surface level (no river bed).

## Buildings
405,856 footprints in the window, 192,685 published: all above 18 m2 within 6.5 km, above 85 m2 out to 13 km, tagged towers beyond, the New Capital towers 55 km east. Heights: 1 % tagged, the rest estimated from
the roof bulge in the elevation model, building density and size (1-15 storeys). They are plausible per district, not true per house. Cairo Tower is modelled as five stacked parts.

## monuments.json
Main bases are survey values (relative error centimetres, absolute position about 1 m). Small pyramids: published sizes on mapped centres; their present heights are estimates. Walls and mastabas: OSM outlines, heights estimated by type.
Khafre's casing: top quarter (Lehner), from about 104 m, +-6 m. Menkaure's breach: 22.4 m high between steps 15 and 44 (2024 paper).
Unverified: the exact boat pit rectangles on the south side.

## Light (20 February, UTC+2)
16:45 is az 250, el 12. Target lit; its horizon toward the sun is 2.3 deg, so it stays lit until about 17:25. West faces get 0.85, south faces 0.39 of full sun; north and east faces are dark.
Shadow tips: Khufu 845 m (in Nazlet el-Samman), Khafre 740 m (in the eastern cemetery), Menkaure 340 m, all toward az 70. The Sphinx and the valley temple stay lit.
