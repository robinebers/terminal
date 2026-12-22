# Geodata: canyon and everest

## Canyon

**Rebuild** (python = `tools/py.sh`, all in `tools/geo/`): `canyon_src.py dem 0..10`, `canyon_src.py naip 2023 0..6`, `canyon_src.py naip 2021 0..5`,
`canyon_s2.py 4..10 [2048|4096]`, `canyon_s2.py nir 4..10`, `canyon_osm.py canyon 0.2 0.24`, `canyon_albedo.py fit`, `canyon_queue.py`, `canyon_vec.py vectors|trees|strata`,
`canyon_check.py numbers|sheet canyon`. `s2q.json` in the cache is the raw STAC search (sentinel-2-l2a, bbox -115.1,33.6,-109.1,38.5, 25 May to 12 July, cloud < 3 %).

**Height.** 1 m lidar covers the target and 99 % of everything out to 16 km, so no 10 m super-resolution was needed. L0-L2 add zero-mean sub-metre bedding ledges, schist fractures
and gravel. The river is levelled from the lidar water surface. Each level equals the box average of the finer one (12-texel feather at the seam).

**Colour.** June Sentinel-2 (sun 71 deg high, almost no shadow, calibrated) sets the colour at 10 m. NAIP supplies everything finer: sunlit 2023 pixels (sun az 92 el 41, solved from terrain),
then sunlit 2021 pixels (az 196 el 43), then the shadows' own texture mixed with detail borrowed from nearby sunlit ground. So most shadowed areas are measured, not invented.
The strata table fills only the NW faces the June sun misses. One grade is applied to all levels. The river colour is set to monsoon brown; rapids come from NAIP 2023.
The 2025 Dragon Bravo fire scar on the North Rim is deliberately absent (all sources predate it).

**Dip.** e = y - 0.019 x + 0.021 z gives the elevation of a layer at the target; valid to about 9 km. See `strata.json`.

**trees.bin** 226,644 records. Shrubs within 256-505 m are real plants detected in the 30 cm image; forests and cottonwoods are sampled from canopy density.

| check | result |
|---|---|
| level k against box average of k-1 | mean within 0.01 m; rms 0.01-0.4 m to L9, 1.4 m at L10 |
| colour step between levels | at most 1 of 255 |
| peaks against tagged elevations | median +0.6 m, 10-90 % -7.6..+11.2 m |
| target | 1,143.8 m, open; tilt 4.5 % and 1.0 m deviation from a plane within 25 m |
| pack size | 108.5 MB (without `veg.bin.gz` and `city.bin.gz`, which other modules add) |

**Sun** (28 August, local time UTC-7). Contract moment az 279 el 10: the target is lit, but only just.

| time | az / el | target | walls |
|---|---|---|---|
| 17:30 | 269 / 17.6 | lit | Isis, Buddha, Deva, Zoroaster 93-100 % of sun-facing slopes lit |
| 18:00 | 273 / 11.5 | lit | same, Dana Butte better |
| 18:15 | 276 / 8.5 | **in shadow** (ridge 2.3 km west) | still lit |
| 18:45 | 280 / 2.7 | in shadow | mostly dark |

Real sun at 18:20 is az 276 el 7.5, which puts the target in shadow. Recommended: **18:00, az 273, el 11.5**. For more lit wall area in the exit view use 17:30, az 269, el 17.6.

Images: `img/canyon_before_after.jpg`, `img/canyon_levels.jpg`, `img/canyon_300m.jpg`, `img/canyon_exit.jpg`.
Set by hand, not measured: stratum names, boundaries and ledge thicknesses (published stratigraphy fitted to the colour profile), the `rock` colours of Hermit and Vishnu, the Zoroaster dike colour, the river colour.
The dip fit is weak (36 % of variance explained); check band positions before relying on them far from the target.
Known gaps: the shadow filler is plausible rather than measured where neither NAIP year was sunlit; `canyon_check.py` shows ladder marks on cliffs that belong to its ray-marcher.

## Everest

**Rebuild**: `canyon_osm.py everest 0.13 0.15`; `everest_src.py dem 0..10`, `s2 4..10`, `nir 4..10`; then `everest_queue.sh` (heights, colour, aux, vectors, trees, fallbacks, checks).
`s2q.json` / `s2q_far.json` in the cache are raw STAC searches (sentinel-2-l2a, Oct-Dec, cloud < 12 % near, < 4 % far).

**Colour.** Open data only since 22 December: no Esri imagery, not for tracing, matching or statistics. `sun` and `gain` are gone from the pack and every level is `type: "file"`.
- L4-L10, `everest_tint.py`: one Sentinel-2 scene (17 Nov 2025; far cloud gaps from other autumn dates). Shadows are removed with the measured terrain; on L4-L7 the photo's own rib texture on steep faces
  is replaced by one that follows the eroded ribs, gullies, ledges and aprons. The grade is hand-set.
- L0-L3, `everest_paint.py`, 4096 px: grass, tussocks, cattle terraces, bare soil and gully heads, scree and rock from slope and drainage of the pack's heights; soft undergrowth patches under the plants of `veg.bin.gz`;
  fields, walls, yards, paths, doorstep paths and roofs from OpenStreetMap; the strip with wheel tracks and drains. An 8 m average is tied to Sentinel-2, with the share of the modelled bushes taken out near the target.
  Run it again after any change to heights, plants, roads or buildings: `everest_paint.py .cache/geo_everest/new/pub .cache/geo_everest/paint 0 1 2 3`.

**Height (first generation, replaced; see below).** GLO-30, then one octave of relief per level traced along the fall lines (snow flutes, gullies), crest sharpening, glacier hummocks, field terraces.
Below 30 m the relief is invented, not measured. The 30 m averages are kept only approximately: L3-L7 differ from GLO-30 by 1.9-3.0 m rms away from summits
(95 % within 4-6 m), and by up to 290 m under the raised summit cones. Summits are raised to published heights with a cone.
GLO-30 is far below some of them: Khumbila +300 m (DEM 5,457, brief 5,761), Kangtega +270, Cholatse +165, Ama Dablam +150, Everest +114. Khumbila's gap is too large for DEM
smoothing alone; if it looks too spiky, 5,761 is the number to question.
Airstrip (first generation): 426 m x 48 m gravel through the target with 72 m blended shoulders (GLO-30 shows a 10 m cross slope here, so the shelf is cut into it), 7.7 % grade at the north-west end easing to 2 %, centre line measured from the imagery.

**Sun** (5 November, UTC+5:45). The contract moment works.

| time | az / el | target | peaks |
|---|---|---|---|
| 07:30 | 117 / 15.2 | **in shadow** (ridge 4 km east-south-east) | lit |
| 07:45 | 120 / 18.2 | lit, first minutes of sun | Everest, Lhotse, Nuptse, Ama Dablam, Khumbila 95-100 % of sun-facing slopes |
| 08:15 | 124 / 23.8 | lit | same |

Do not go earlier than 07:45.

| check | result |
|---|---|
| level k against box average of k-1 | mean within 0.03 m, rms at most 0.84 m |
| colour step between levels | at most 2 of 255 |
| summits against published heights | within 3 m, except Nangkartshang +31 m and Sunder Peak +10 m |
| target | 3,746.8 m; tilt 4.8 %, deviation from a plane 0.15 m within 25 m |

Known gaps: straight snow edges between Sentinel dates in Tibet at L10 (about 200 km north); faint scene edges on the Indian plain; roof colours are sampled, none are tagged in OSM.
Images: `img/everest_before_after.jpg`, `img/everest_levels.jpg`, `img/everest_300m.jpg`, `img/everest_exit.jpg`.

## Cache

The resampled source rasters (`.cache/geo_canyon/*.npy`, `.cache/geo_everest/*.npy`, 5.8 GB) were deleted on 22 December after both packs were final. A full rebuild downloads the sources again: run the scripts in the order given above.

## Everest heights, second generation (22 Dec 2026)

Replaces the "one octave of relief per level" heights described above. L0 is unchanged; L1-L10 are new. `tools/geo/everest_erode.py` + `everest_erode.c`:
GLO-30 (summits stretched to surveyed heights) -> L7 ... L2, each level = upsampled parent, then 16-30 rounds of priority flood, jittered D8 flow, implicit stream power (area exponent 0.52),
slope limit by mass transfer, creep, and a pull back to the measured low frequencies. Rock hardness comes in dipping bands with fractures and bedding; glaciers barely erode; gullies start on mapped streams.
Everything below about 100-150 m wavelength is modelled, not measured.

    clang -O3 -ffast-math -shared -fPIC -o .cache/geo_everest/new/erode.dylib tools/geo/everest_erode.c
    python tools/geo/everest_erode.py level 7 6 5 4 3 2 ; python tools/geo/everest_erode.py assemble ; python tools/geo/everest_verify.py
    tools/lock.sh gpu -- python tools/geo/everest_swap.py new        # roll back with: v1

Do not run `everest_height.py` or `everest_queue.sh` any more: they write the first-generation heights straight into the pack.
Held to the old heights: 450 m around the target, the airstrip, 60 m around buildings and fields, rivers and lakes. Small streams keep their course, not their bed height.
Delete cached masks in `.cache/geo_everest/new/` (keep_, watr_, stream_, ice_, tgt_, old_) after changing OSM data or the protected zones.
Known gaps: ribs are more evenly spaced than in real lidar, horizontal cliff bands are weak, protected zones still show the old softer ground.

## Everest heights, third generation (22 Dec 2026, second erosion pass)

Same tools. New: erodibility varying over 60-600 m, intact plates between gullied zones, two joint sets with tilted blocks, unequal rainfall, cliff bands that gullies cut through,
wider hand-over to protected ground (60-200 m from walls and fields, 450-700 m from the target), and at most 0.35 m of small relief inside it (none on the strip, none within 2 m of walls).
The second generation had two faults: pits up to 196 m deep on some high faces, and a point near Kangtega 236 m above its surveyed height, because raises of neighbouring peaks added up.
Now each level may cut or build only a bounded amount (`LIM`), raises do not add up, and `everest_verify.py` prints the deepest hole and highest excess at L6 and L7.
Backups: `.cache/geo_everest/heights_v1` and `heights_v2`; `everest_swap.py v1|v2|new`.
The airstrip was moved afterwards (`everest_strip.py`, run it after `everest_erode.py assemble`): axis at 40.1 deg from (-172.6, -121.8) to (153.2, 152.7), 60 m wide, measured on Sentinel-2; the target is 18 m from the axis, 12 m inside the edge. `heights_v3` is the set before that move.

## Everest colour, published 22 Dec 2026, 07:51

L0-L3 14.4 MB, all levels 38.7 MB. `everest_publish_color.py new|old` (under the GPU lock) publishes or rolls back; `old` brings back the previous colours, whose L4-L10 tone was matched to Esri, so do not ship it.
Colour step between neighbouring levels L4-L10: at most 4 of 255. Images: `img/everest_v4_game.jpg`, `img/everest_v4_canopy1100.png`, `img/everest_v4_canopy60.png`.
Known gaps: field plots, yards and doorstep paths are plausible, not surveyed; the straight snow edge between Sentinel dates in Tibet at L10 remains.
