# Licences: geodata pack `palm`

file | title | author | source URL | licence
---|---|---|---|---
`color_00..10.webp`, vegetation part of `aux_*.webp` | Sentinel-2 L2A Collection 1, winter 2025-26 and June 2025/2026 | European Union, Copernicus / ESA; COGs by Element 84 on AWS | https://earth-search.aws.element84.com/v1 (`sentinel-2-c1-l2a`) | Copernicus Sentinel data licence (free, full, open). Notice: "Contains modified Copernicus Sentinel data 2024-2026"
housing weight (G) of `aux_06..10.webp` outside the footprint lists | ESA WorldCover 10 m 2021 v200 | ESA WorldCover consortium (Zanaga et al. 2022) | https://esa-worldcover.org | CC BY 4.0
`height_00..10.bin` | Copernicus DEM GLO-30 | DLR e.V. / Airbus Defence and Space GmbH, provided under COPERNICUS by the EU and ESA | https://registry.opendata.aws/copernicus-dem/ | Copernicus DEM licence (free use and distribution with the notice in `pack.json`)
`buildings`, `roads`, `areas`, `points.json.gz`, shapes in `height`, `aux`, `color` | OpenStreetMap, Geofabrik GCC extract of 2026-12-20 | OpenStreetMap contributors | https://download.geofabrik.de/asia/gcc-states.html | ODbL 1.0
`buildings.json.gz` (footprints OSM lacks) | Overture Maps buildings 2026-12-16.0 (Microsoft ML Buildings) | Overture Maps Foundation, Microsoft | https://docs.overturemaps.org/ | ODbL 1.0

The vector files and the rasters derived from OSM are a derivative database: they stay under ODbL, attribution is in `pack.json`.

No Esri, Google, Bing or Maxar imagery is used anywhere: not in the pack, not as a template, colour reference or statistic (since 22 December 2026). Everything finer than 10 m is painted from the vectors above by `tools/geo/palm_paint.py`.
