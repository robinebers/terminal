# City module — sources and licences

| file | title | author | source URL | licence |
|---|---|---|---|---|
| public/data/palm/city.bin.gz (footprints, heights, pools, roads, rail, cranes) | OpenStreetMap, Geofabrik GCC extract | OpenStreetMap contributors | https://www.openstreetmap.org/copyright | ODbL 1.0 |
| public/data/palm/city.bin.gz (footprints missing in OSM) | Global ML Building Footprints, via Overture Maps | Microsoft | https://github.com/microsoft/GlobalMLBuildingFootprints | ODbL 1.0 |
| public/data/everest/city.bin.gz, public/data/canyon/city.bin.gz | OpenStreetMap (footprints, fields, paths, stupas) and the sources named in geo_canyon_everest.md | OpenStreetMap contributors | https://www.openstreetmap.org/copyright | ODbL 1.0 |
| public/data/alps/city.bin.gz | swissBUILDINGS3D 3.0, swissTLM3D | swisstopo | https://www.swisstopo.admin.ch | open data, attribution "© swisstopo" (see geo_alps.md) |
| public/data/giza/city.bin.gz (footprints, ruins, streets, mosques) | OpenStreetMap, Geofabrik Egypt extract, December 2026 | OpenStreetMap contributors | https://www.openstreetmap.org/copyright | ODbL 1.0 |
| public/data/giza/city.bin.gz (footprints) | Overture Maps buildings 2026-12-16.0 (Microsoft ML Buildings, Google Open Buildings) | Overture Maps Foundation, Microsoft, Google | https://docs.overturemaps.org/attribution/ | ODbL 1.0 |
| public/data/giza/city.bin.gz (further footprints) | Open Buildings v3 polygons, tile 145 | Google Research | https://sites.research.google/gr/open-buildings/ | CC BY 4.0 or ODbL 1.0; used under ODbL 1.0 |
| public/data/giza/city.bin.gz (where houses stand, storeys) | Open Buildings 2.5D Temporal, June 2023 | Google Research | https://sites.research.google/gr/open-buildings/temporal/ | CC BY 4.0 or ODbL 1.0; used under ODbL 1.0 |
| public/data/giza/city.bin.gz (party-wall houses between mapped ones) | generated, tools/geo/city_giza_fabric.py | this project | — | derived from the four sources above, ODbL 1.0 |
| public/data/giza/city.bin.gz (head of the Great Sphinx; beard, cobra and nose removed, stretched, weathered, simplified) | Crystal Palace Sphinx | artfletch (https://sketchfab.com/artfletch), via Objaverse 1.0 | https://sketchfab.com/3d-models/crystal-palace-sphinx-d8993c32fab9429ab76a0ece0c16d3ed | CC BY 4.0, checked live 22 December 2026 |
| public/data/giza/city.bin.gz (body of the Sphinx, enclosure, temples, tombs, sand banks, fallen blocks) and city_pyramids.bin.gz | procedural, tools/geo/city_sphinx.py, city_giza.py, city_pyramids.py | this project | — | own work; dimensions from the surveys listed in geo_giza.md |
| sand on the banks | assets/ground/2_a.webp, 2_n.webp | see ground.md | see ground.md | see ground.md |
| landmark meshes in city.bin.gz | procedural, tools/geo/city_landmarks.py | this project | — | own work (dimensions from public figures) |
| façade and roof materials | procedural, src/render/city/shaders.ts | this project | — | own work |

`city.bin.gz` is a derived database of OSM and must stay under ODbL with the attribution above; the attribution strings are in its header (`meta.attribution`).
The Objaverse models of Burj Al Arab and Burj Khalifa were looked at but are not used. Photos in `assets_src/city_refs/` (Wikimedia Commons) served
for visual comparison only and are not shipped.

Credits that must be visible in the game for Giza: "© OpenStreetMap contributors (ODbL)", "Overture Maps Foundation, Microsoft", "Google Open Buildings (CC BY 4.0 / ODbL)", "Crystal Palace Sphinx by artfletch, CC BY 4.0, modified".
No openly licensed scan of the Great Sphinx itself was found (Objaverse, Zenodo, web search, December 2026).
