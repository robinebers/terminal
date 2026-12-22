# Licences: geodata pack `giza`

file | title | author | source URL | licence
---|---|---|---|---
`color_00..10.webp`, vegetation part of `aux_*.webp` | Sentinel-2 L2A Collection 1, Jan-Mar and May-July 2025 and 2026 | European Union, Copernicus / ESA; COGs by Element 84 on AWS | https://earth-search.aws.element84.com/v1 | Copernicus Sentinel data licence. "Contains modified Copernicus Sentinel data 2025-2026"
housing weight (G) of `aux_06..10.webp` outside the footprint lists | ESA WorldCover 10 m 2021 v200 | ESA WorldCover consortium (Zanaga et al. 2022) | https://esa-worldcover.org | CC BY 4.0
`height_00..10.bin` | Copernicus DEM GLO-30 | DLR e.V. / Airbus Defence and Space GmbH, under COPERNICUS by the EU and ESA | https://registry.opendata.aws/copernicus-dem/ | Copernicus DEM licence, notice in `pack.json`
`buildings`, `roads`, `areas`, `points.json.gz`, outlines in `monuments.json`, shapes in the rasters | OpenStreetMap, Geofabrik Egypt extract, December 2026 | OpenStreetMap contributors | https://download.geofabrik.de/africa/egypt.html | ODbL 1.0
`buildings.json.gz` (most footprints) | Overture Maps buildings 2026-12-16.0: Microsoft ML Buildings, Google Open Buildings | Overture Maps Foundation, Microsoft, Google | https://docs.overturemaps.org/ | ODbL 1.0 (Google Open Buildings also CC BY 4.0)
`monuments.json` numbers | The Pyramids and Temples of Gizeh, 1883 | W. M. Flinders Petrie | https://www.ronaldbirdsall.com/gizeh/petrie/ | public domain
`monuments.json` numbers | The Great Pyramid's Footprint, AERAGRAM 16-2, 2015 | Glen Dash | https://www.academia.edu/26043685/ | facts cited
`monuments.json` numbers | The Orientations of the Giza pyramids and associated structures | Erin Nell, Clive Ruggles | https://arxiv.org/abs/1302.5622 | facts cited
`monuments.json` numbers (Khafre's casing, Wall of the Crow) | The Complete Pyramids, 1997 | Mark Lehner | - | facts cited
`monuments.json` numbers (Menkaure's breach) | The Indonesia Journal of Social Studies 7(2), 2024, 238-244 | - | https://journal.unesa.ac.id/index.php/jpips/article/download/31997 | facts cited
`monuments.json` numbers (small pyramids) | Liste der aegyptischen Pyramiden | German Wikipedia authors | https://de.wikipedia.org/wiki/Liste_der_%C3%A4gyptischen_Pyramiden | CC BY-SA 4.0

No Esri, Google, Bing or Maxar imagery is used anywhere: not in the pack, not as a template, colour reference or statistic (since 22 December 2026). Everything finer than 10 m is painted from the vectors above by `tools/geo/giza_paint.py`.
