# Licences: canyon and everest geodata packs

| file | title | author | source URL | licence |
|---|---|---|---|---|
| canyon/height_00..06 | 3DEP 1 m lidar DEMs (AZ_NWGrandCanyonNP_D25, AZ_GrandCanyonNP_2019_B19, AZ_NorthCentral_B23, AZ_NorthEast_D23 and neighbours) | U.S. Geological Survey | https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/1m/Projects/ | public domain |
| canyon/height_05..10 | 3DEP seamless 1/3 arc-second DEM | U.S. Geological Survey | https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/13/TIFF/current/ | public domain |
| canyon/color_00..06, trees.bin | NAIP 2023 (30 cm) and 2021 (60 cm) | USDA Farm Production and Conservation | https://planetarycomputer.microsoft.com/dataset/naip | public domain |
| canyon/color_*, aux_* | Sentinel-2 L2A, June 2023-2025 | European Union / ESA / Copernicus | https://earth-search.aws.element84.com/v1 | Copernicus open licence; credit "Contains modified Copernicus Sentinel data 2023-2025" |
| canyon/*.json.gz, aux_* | OpenStreetMap extract | OpenStreetMap contributors | https://www.openstreetmap.org/copyright | ODbL 1.0 (the derived vector files stay ODbL) |
| everest/height_* | Copernicus DEM GLO-30 (AWS open data), super-resolved by us | © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018, provided under COPERNICUS by the European Union and ESA | https://copernicus-dem-30m.s3.amazonaws.com/ | Copernicus DEM free licence, redistribution of derived work allowed with this credit |
| everest/color_00..03 | Ground painting by us (tools/geo/everest_paint.py), toned to Sentinel-2 L2A of 17 Nov 2025; paths, fields, houses from OpenStreetMap | this project; European Union / ESA / Copernicus; OpenStreetMap contributors | https://earth-search.aws.element84.com/v1, https://www.openstreetmap.org/copyright | Copernicus open licence with the credit below; OSM-derived parts are a produced work under ODbL, credit "© OpenStreetMap contributors" |
| everest/color_04..10, aux_* | Sentinel-2 L2A, 17 Nov 2025 (far cloud gaps: Oct-Dec 2021-2025) | European Union / ESA / Copernicus | https://earth-search.aws.element84.com/v1 | Copernicus open licence; credit "Contains modified Copernicus Sentinel data 2021-2025" |
| everest/*.json.gz, aux_* | OpenStreetMap extract | OpenStreetMap contributors | https://www.openstreetmap.org/copyright | ODbL 1.0 |

Everest summit elevations: commonly published survey values, entered by hand. trees.bin of both sites, `strata.json`, the shadow filler and the terrain detail are our own work.

**No Esri or other commercial imagery, in either pack (rule of 22 December 2026).**
- Everest: until that day L0-L3 were streamed from Esri World Imagery and three things were derived from it: the tone of L4-L10, a shadow mask in aux_00..03, and the airstrip position.
  All three were replaced from open data and the code that read the tiles was deleted. The airstrip is now measured on Sentinel-2.
- Canyon: never used it. Its sources are public domain (USGS 3DEP, USDA NAIP) except two that need a credit and are not public domain: Copernicus Sentinel-2 and OpenStreetMap (ODbL).
