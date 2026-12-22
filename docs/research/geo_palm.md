# Geodata pack `palm`: how it was made

Target 25.0897, 55.1348 (x = z = 0): open grass; swoop pond centre at (88, -65), i.e. NE; runway 06/24 to the W-NW-N, pier end at about (-540, 90).

## Rebuild (repo root, `tools/py.sh`, extra packages: duckdb osmium rasterio)
1. `palm_fetch.py` (GLO-30 tiles, Sentinel scene list), `palm_s2.py` (bands), Geofabrik GCC extract into `assets_src/geo_palm/osm/gcc.osm.pbf`, `palm_overture.py`
2. `palm_osm.py`, `palm_water.py`, `palm_near.py`, `palm_far.py 10 9 8`, `palm_dem.py dsm30`, `palm_dem.py dsm128`
3. `palm_vectors.py footprints` before step 2's DEM is used, then `palm_vectors.py [buildings roads areas points]` (buildings before aux: the rasters use the same solids).
4. `palm_summer.py palm search fetch merge` (June scenes), `palm_beach.py`, `palm_height.py water fields ground levels`, `palm_aux.py [levels]`, `palm_paint.py paint <levels>`, `palm_paint.py inset`, `palm_paint.py far`, `palm_pack.py`
5. Checks: `palm_check.py`, `palm_sheet.py height aux color`, `giza_look.py palm out.jpg level:x:z:half ...` (crops)

## Colour
Tone from 10 m upwards is Sentinel-2: June scenes (sun 72-77 deg high, hardly any cast shadow), February for the greens. Everything finer is painted from vectors in world coordinates with `palm_brush.py`,
then pulled back to the satellite's average, so levels agree; each level's inner quarter is the finer level itself. There are no sun shadows in it (`aux.A` = 255).
Mapped: roads, crossings, stop lines, car parks, pools, courts, golf, paths, beaches, construction plots, runway, helipads. **Invented but plausible**: car positions, bay lines, lane lines, sunbeds, tyre tracks, wear in the lawn, villa plots, drives and terraces,
and most villa pools: OSM maps 156 on the Palm, about 1,390 more are added behind villas that have none mapped nearby (80 % of them, never on roads, houses or water).

**aux.G in levels 6-10** (`far_built.py`) is a housing weight, not plain paving: 0.6 (sparse, about 13 % roofs) to 1.0 (50 % roofs) for housing including its lanes, at most 0.35 for main roads, car parks and aprons, 0 for desert, fields and airports.
Test with G > 0.5. Footprints where the lists are complete, ESA WorldCover built-up class beyond (capped at 0.8, it cannot tell dense from very dense). Levels 0-5 are unchanged: 1 on every roof, road and paved area.

## Facts worth knowing
- **Heights below 0 are seabed** in *every* level (0 at the shoreline, down to -8 m), so that levels agree; the sea surface is 0. Lakes and the pond store their *surface* (pond 2.4 m), `aux.R` marks them as water. Shore types: beach, riprap (steep, stones 0.2-0.3 m in levels 0-1), quay wall.
- **Ground**: GLO-30 is a surface model from 2011-15. In built-up land it is opened (450 m), masked and capped by distance from the sea; dunes and mountains keep their true height. The Jebel Ali hill (about 45 m) is real.
- **Coast**: OSM, except the JBR beach next to the drop zone, where OSM is up to 35 m off: that line is the zero crossing of the Sentinel-2 water index (`palm_beach.py`, winter and summer mean, +-3 m). The swoop pond is the OSM polygon there. 62 mapped lakes that are dry in all scenes are dropped. Iran and mid-Gulf islands come from the DEM. New reclamation at about (7900, -9900) is not in OSM, so it is left out.
- **Buildings**: tagged height > levels x 3.3 > roof bulge in the DEM (older untagged towers) > type default. Most villas and low-rise have no tag, so their heights are defaults. Outlines described by `building:part` are removed. 54 "podium + tower" outlines were split into a low podium and an estimated shaft: `part: true`, shaft footprint is an estimate. Microsoft footprints on lawns, fairways, pitches, beaches and aprons were dropped as false positives. Known heights override OSM for 36 landmark names. Ciel is 377 m (OSM), not the 365 m planned earlier.
- Ain Dubai is not a block: building height is limited to its base, the wheel is a point (`ferris_wheel`, 250 m).
- Objects at the drop zone come from OSM. The boarding pavilion, windsock and wind indicator of the first version were read from imagery and are gone.
