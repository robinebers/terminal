# Interface assets

file | title | author | source URL | licence
---|---|---|---|---
public/assets/ui/fonts/jost-var.woff2 | Jost* (variable, subset, weights 300-600) | The Jost Project Authors (Owen Earl, indestructible type) | https://github.com/google/fonts/tree/main/ofl/jost | SIL OFL 1.1, text in Jost-OFL.txt
public/assets/ui/fonts/b612.woff2, b612-bold.woff2 | B612 Regular and Bold (subset) | The B612 Project Authors | https://github.com/google/fonts/tree/main/ofl/b612 | SIL OFL 1.1, text in B612-OFL.txt
public/assets/ui/hero/palm, alps, canyon, everest, giza (.mp4 and .jpg) | Title backdrops, filmed in the game's own engine with tools/herofilm.sh | this project | - | Own work; the map data in them is credited per jump
public/film.mp4, public/share.jpg | Film of the five jumps and preview picture, filmed with tools/trailer.py | this project; music by Scott Buckley, credited in audio.md | - | Own work with CC BY 4.0 music
shots/film/trailer_30s.mp4 (not on the site) | 30 second trailer, filmed and cut with tools/trailer30.py | this project; music "Uprising" by Scott Buckley, credited on the end card | - | Own work with CC BY 4.0 music; no CC BY-SA sounds or models in it
public/assets/ui/plan/palm.json | Coastline, breakwaters, runway, monorail | OpenStreetMap contributors | https://www.openstreetmap.org/copyright (Gulf states extract already in assets_src/geo_palm) | ODbL 1.0
public/assets/ui/plan/alps.json, canyon.json, everest.json, giza.json | Contours from Terrain Tiles (terrarium, z13) | Mapzen / AWS Open Data; USGS 3DEP, SRTM, GMTED2010; EU-DEM (Copernicus) | https://github.com/tilezen/joerd/blob/master/docs/attribution.md | Attribution, shown in the credits panel

Plans are rebuilt with src/ui/tools/bake_contours.py and src/ui/tools/bake_coast.py.
