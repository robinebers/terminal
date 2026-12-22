# Geodata pack `alps` — how it is made and what is in it

Target 46.5832 N, 7.9114 E = LV95 2636235.8 / 1159212.1, terrain 808.46 m. Everything lies in `public/data/alps/`, format as in `docs/CONTRACTS.md` §3; extra fields are listed below.

## Rebuild
Run from `tools/geo` (`./alps_run.sh <script>` = one job at a time, two threads, niced). About 9 GB of downloads, 10 GB of scratch in `.cache/geo_alps`.

1. `alps_fetch.py img|dem|dem16|dsm`, `alps_tlm.py <members>`, `alps_bfetch.py`, `alps_far.py glo 7 8 9 10`, `alps_far.py s2list`, `alps_far.py s2 LEVEL SCENES`; DHM25 zip into `.cache/geo_alps/dhm25/d.zip`
2. `alps_height.py`, `alps_pack.py height`
3. `alps_sun.py`, `alps_sun2.py` (sun of each flight), `alps_vec.py buildings`, `alps_chm.py surf chm`
4. `alps_color.py ref`, `alps_color.py level 0 … 6`, `alps_color.py far 7 8 9 10`, `alps_pack.py color`
5. `alps_aux.py`, `alps_trees.py`, `alps_vec.py roofs_json|roads_json|areas_json|points_json`
6. `alps_check.py` (numeric checks), `alps_sunlit.py` (sun on the target)

## Colour
- SWISSIMAGE exists in three epochs whose flights had different suns. Fitted near the target: 2018 az 203° el 40°, 2021 az 187° el 40°, 2024 az 126° el 44°. Their shadows fall on opposite valley walls, so most ground is sunlit in at least one.
- Tone reference: median of clear July–September Sentinel-2 L2A scenes (already terrain corrected). Slopes it lights badly are refilled from well-lit ground of the same swissTLM3D land cover.
- Per epoch: light field = cast shadow (0.5 m / 2 m / 7.5–10 m surface models) × n·l, checked against the photo (the photo wins where they disagree), edge refined by guided filter; then a local regression of log(reference / photo) on log(light) gives a gain that follows the shadow edge.
- Being the least dark epoch is not enough to count as sunlit; ground that no flight saw in the sun is lifted with the physical sun / sky ratio (about 7:1) and flagged in aux A.
- The 2024 flight has 25 cm ground resolution, so at levels 0–1 its fine texture is sensor grain: it is evened out with an edge-keeping filter.
- Merge by how well each epoch was lit. One grading curve for all levels: neutral limestone, blue-dark forest (weight from the canopy model), fresher meadows, white snow.
- `imagerySun` in pack.json is the 2021 flight, which dominates the valley floor. It is a mixture, so do not use it to undo shading.
- Levels 7–10 are Sentinel-2 with the finer level feathered into the centre.

## Height
swissALTI3D 0.5 m (levels 0–2), 2 m (3–5), 2 m averaged (6–7); DHM25 for Switzerland and GLO-30 abroad from level 8, blended over about 3 km. Every level carries the box average of the finer one in its centre. Lakes are flat at their median level (Thun 557.65 m, Brienz 563.74 m). No smoothing. GLO-30 is a surface model, so forests abroad stand about one canopy height too high. Heights are rounded to 2 cm (level 0) … 3 m (level 10, more than 130 km away) to save download; largest error 1 cm … 1.5 m.

## Aux
A is non-255 only where no epoch saw direct sun (deep north faces, gorges, inside groves). G beyond ±17 km is empty (no built-up data there). Canopy above 2,200 m and on glaciers is forced to 0: surface model and terrain are from different years and the ice has sunk.

## Vectors: fields beyond the contract
- buildings: `h` = ridge height and `eave` = eave height, both above `g`; `g` = lowest terrain altitude along the footprint; `roofh` = h − eave; `ridge` = unit [dx, dz]; `roofcol` = measured from the relit photo. `p` is the **roof outline**, so it includes the eaves overhang: inset walls by 0.5–1 m on chalets. `roof` ∈ gabled, hipped, pyramidal, skillion, flat.
- roads: `surface` paved/gravel, `y` (altitude per vertex) on bridges and railways. Cable ways are here too: `kind` ∈ cablecar, gondola, chairlift, skilift, goods with `y` = altitude of the rope line and `name`. Railways: `kind: "rail"`, `rack: true` for cog sections.
- areas: forest, open_forest, scrub, grove, rock, scree, glacier, firn, river, lake (`y` = level), wetland, meadow (±2 km), camping, camping_pitch, pool, pitch, golf, parking, heliport, airfield.
- points: peak / pass / hill / place / station / heliport with `p: [x, y, z]`; waterfall with `top`, `foot`, `drop`. Lip and foot are the ends of the steepest run on the source terrain along the mapped fall line.
- trees.bin: 6 × float32 LE per tree `[x, z, groundAlt, height, crownRadius, type]`, sorted by distance. Within 3 km every tree is a detected crown; 3–10 km are drawn from canopy cover with density falling with distance. `veg_place.py` turns this file into `veg.bin.gz`; the game does not download it. **Species are estimated** (altitude + brightness), not mapped.

## Sun at the landing target (5 October 2026, CEST, `alps_sunlit.py`)
| time | az / el | target | lane 250 m north | lane 250 m south |
|---|---|---|---|---|
| 10:45 | 135.7° / 28.7° | shade (east wall stands 42.3° high) | shade | shade |
| 11:40 | 150.4° / 34.3° | edge of the shadow is crossing | 35 % | 70 % |
| 11:50 | 153.2° / 35.2° | sun | sun | sun |
| **11:55** | **154.7° / 35.5°** | **sun, 7.7° clear of the wall** | sun, at least 3.3° clear | sun |
| 12:10 | 159.1° / 36.5° | sun, 10.7° clear | at least 8.6° clear | sun |

Lane = x ±30 m, z ±250 m, terrain only. Trees and huts shade about 1 % of the north and 12 % of the south lane at any time around noon (only the grove at x −30…0, z > 165 m). Direct sun on the target ends at 15:13.
