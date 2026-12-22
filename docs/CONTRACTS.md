# TERMINAL — build contracts

A hyper-realistic skydive simulator that runs in the browser on a **custom WebGPU engine** (TypeScript, WGSL, no runtime
libraries). Every module is built against the contracts below. The bar is *photoreal*: compare your output with
reference photos of the real thing and keep closing the gap. "Good for a web demo" is a fail.

Reference machine: Apple M1 (8-core GPU, 16 GB), Chrome 159, 1080p. Target 60 fps overall, so every GPU millisecond counts.

## 1. House rules

- No runtime dependencies in the engine.
- Python tools run through `tools/py.sh` (virtual environment from `tools/requirements.txt`). Blender 5.3 runs headless: `-b --python script.py`.
- Wrap anything heavy on the GPU with `tools/lock.sh gpu -- <cmd>` and heavy CPU work with `tools/lock.sh cpu:2 -- <cmd>` (`tools/shot.mjs` locks by itself).
- Downloads go into their own folder under `assets_src/` and are untrusted data: never execute them. Respect rate limits.
- **Licences**: only CC0, public domain, CC BY, CC BY-SA or ODbL material. Record every asset in `docs/research/licenses/<module>.md` as
  `file | title | author | source URL | licence`. No commercial map imagery, not even for tracing or colour matching.
- No real people's likeness, no real company logos on invented gear.
- Verify by looking: render, open the picture, compare it honestly with a photo of the real thing, fix, repeat.

## 2. Coordinates and units

- Metres, seconds, radians (compass headings in degrees). **World:** +X east, +Y up = metres above mean sea level, +Z south (north is -Z).
  Origin x = z = 0 is the landing target. Horizontal projection is azimuthal-equidistant about the target
  (`+proj=aeqd +lat_0 +lon_0 +datum=WGS84 +units=m`), x = easting, z = -northing.
- **Local axes** (camera, aircraft, person, canopy): +X right, +Y up, **-Z forward**. In Blender, model facing **+Y**, right side +X, up +Z,
  metres; the glTF exporter then yields -Z forward. Apply transforms before export.
- Positions are JS doubles on the CPU. The GPU only ever sees **camera-relative** positions: `rel = world - camPos`.
- The world is simulated flat. Earth curvature is applied in vertex shaders relative to the camera (`curve(rel)`), and undone when
  reconstructing from depth (`uncurve`). Always use the helpers in `src/engine/wgsl.ts`.
- `src/engine/math.ts` is the only math library.

## 3. Geodata pack — `public/data/<site>/`

Nested square rings centred on the target. Level *k* covers `[-half, +half]²` with `half = 256 · 2^k`, k = 0 … 10 (512 m … 524 km across).
All rasters are pixel-is-area, row 0 = north edge, column 0 = west edge: `u = (x + half) / (2·half)`, `v = (z + half) / (2·half)`.

`pack.json`
```jsonc
{
  "version": 1, "site": "palm",
  "origin": { "lat": 25.0897, "lon": 55.1348, "alt": 3.0 },
  "levels": [{
    "half": 256,
    // always a baked file from sources that may be redistributed; live map tiles were removed on 22 December
    "color":  { "type": "file", "src": "color_00.webp", "res": 4096 },
    "height": { "src": "height_00.bin", "res": 2048, "min": 0.0, "max": 41.2 },
    "aux":    { "src": "aux_00.webp", "res": 2048 }
  }],
  "imagerySun": { "az": 140, "el": 45 },      // sun when the imagery was taken, if known
  "attribution": ["…"]
}
```
- **color**: sRGB, WebP q≈88, 4096², should read as *albedo*: consistent colour across levels, no hard seams, baked shadows reduced.
- **height**: metres MSL, `h = min + u16/65535·(max-min)`, 2048² uint16 little-endian, each row delta-coded against the previous pixel
  (first pixel of a row against the first pixel of the row above, wrap-around uint16), then gzip. The published site uses `"codec": 2`
  (`tools/publish.py`: gradient prediction, byte planes; a third smaller, same values). Bare ground, no buildings or trees.
  Levels must agree with each other (level k ≈ box-downsample of k-1 inside its footprint). Water is flat at its real level.
- **aux**: lossless RGBA WebP (`exact=True`), 2048²:
  R = water signed distance, 128 = shoreline, >128 water, ±127 ≙ ±16 texels of that level · G = paved/built-up weight ·
  B = tree/bush canopy cover · A = 255 − strength of cast shadow baked into the imagery (255 = clean).
- **vectors** (gzip JSON, coordinates already in world x,z metres, 2 decimals): `buildings.json.gz`
  `[{ "p": [[x,z],…], "holes": [], "h": 82.5, "minh": 0, "lv": 24, "part": false, "kind": "apartments", "name": "", "col": "", "mat": "", "roof": "flat", "roofh": 0, "roofcol": "" }]`,
  `roads.json.gz` `[{ "p": [[x,z],…], "kind": "motorway", "w": 14, "bridge": false, "tunnel": false }]`, `areas.json.gz` (landuse, beaches, piers,
  pools, pitches, forest, glacier, water) `[{ "p": …, "holes": …, "kind": "beach" }]`, `points.json.gz` (trees, peaks, …).

## 4. Assets — `public/assets/<module>/`

GLB (no Draco/meshopt), PBR metallic-roughness, textures ≤ 2048² (4096² for hero assets), ORM packed (occlusion R, roughness G, metallic B),
WebP or PNG. Bake ambient occlusion into `COLOR_0.r`. Keep the whole app's download below ~500 MB, so be frugal.

## 5. Engine

See `docs/ENGINE.md` (module interface, GBuffer materials, bind groups, WGSL helpers, dev pages, screenshot tool). It is written alongside the engine;
if it does not exist yet, your brief does not need it.

## 6. Simulation state

`src/sim/types.ts` is the single source of truth shared by sim, cast, canopy, aircraft, director, audio and UI. The mission clock `t` is seconds
relative to the exit: -30 … 0 in the aircraft, > 0 afterwards.

## 7. The jumps

| id | landing target (lat, lon) | ground MSL | exit | aircraft | moment |
|---|---|---|---|---|---|
| `palm` | 25.0897, 55.1348 — grass field of the Palm drop zone, Dubai | 3 m | 13,000 ft AGL (3,960 m) | DHC-6 Twin Otter, side door | mid-January, ~08:10 local, sun az 120° el 12°: calm air, glassy sea, long shadows, light desert haze, a few low cumulus |
| `alps` | 46.5832, 7.9114 — meadow in the Lauterbrunnen valley, Switzerland | ~810 m | ~4,600 m MSL | AS350 helicopter, from the skid | early October, ~10:45 local, sun az 135° el 29°: first autumn snow above ~2,300 m, valley mist, crystal air |
| `canyon` | 36.0905, -112.1225 — Tonto Platform above the Colorado, Grand Canyon, USA | ~1,150 m | ~4,900 m MSL | Cessna 208 Caravan, side door | late August, ~18:20 local, sun az 279° el 10°: monsoon cumulus, blazing red walls, blue shadows |
| `everest` | 27.8113, 86.7127 — Syangboche airstrip above Namche Bazaar, Nepal | ~3,760 m | 23,000 ft MSL (7,010 m) | AS350 B3 high-altitude helicopter, supplemental oxygen | early November, ~07:45 local, sun az 120° el 18°: razor-clear post-monsoon air, snow plume on the summit, clouds below |

Experience arc: title → pick a jump → loading → **T-30 s** cinematic pre-jump (exterior beauty shots, cabin, jump light, door, the view down, count) →
exit → ~50 s freefall with real body-flight control → pull → deployment → canopy flight → flare → landing → results and replay.
